"""Inserted-prompt collection: prepend a query-independent insert to single questions and save hidden states.

The insert (``DEFAULT_INSERTED_PROMPT_TEMPLATE`` in ``src/proverqa.py``) holds one logical (ProverQA) and one
factual (trivia) few-shot example answered as ``{"reasoning": ..., "answer": ...}``. The same insert and
system prompt are used for every dataset; only the query formatting and the answer scoring differ.
"""

import json
import pickle
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
from tqdm import tqdm

from .artifacts import generate_with_template, get_generated_embeddings
from .proverqa import (
    DEFAULT_INSERTED_PROMPT_TAIL,
    DEFAULT_INSERTED_PROMPT_TEMPLATE,
    DEFAULT_INSERTED_SYSTEM_PROMPT,
    extract_answer,
)

ANSWER_RE = re.compile(r'"answer"\s*:\s*"((?:[^"\\]|\\.)*)"')


def build_inserted_prompt(query, insert=DEFAULT_INSERTED_PROMPT_TEMPLATE, tail=DEFAULT_INSERTED_PROMPT_TAIL):
    """``insert`` + newline + query + ``tail``."""
    return insert + "\n" + query + tail


def parse_json_answer(trace):
    """Last ``"answer": "..."`` field of a trace, or None."""
    matches = ANSWER_RE.findall(trace)
    return matches[-1].strip() if matches else None


# ---------------------------------------------------------------------------
# Dataset adapters: each yields records {"index", "query", "gold"} and scores a trace -> (pred, correct).
# ---------------------------------------------------------------------------

def proverqa_records(data, start=0, end=None):
    """ProverQA items: the instruction already contains context, question and options."""
    end = len(data) if end is None else min(end, len(data))
    return [
        {"index": i, "query": data[i]["instruction"], "gold": data[i]["output"][-4]}
        for i in range(start, end)
    ]


def score_proverqa(trace, gold):
    pred = extract_answer(trace)
    return pred, pred == gold


def triviaqa_records(dataset, start=0):
    """TriviaQA (question, aliases) pairs, formatted like the factual example in the insert."""
    return [
        {"index": start + i, "query": f"Question: {question}", "gold": aliases}
        for i, (question, aliases) in enumerate(dataset)
    ]


def score_triviaqa(trace, aliases):
    """Repo convention (answer_trivia): any alias is a case-insensitive substring of the parsed answer."""
    pred = parse_json_answer(trace)
    correct = pred is not None and any(alias.lower() in pred.lower() for alias in aliases if alias)
    return pred, correct


DATASETS = {
    "prover_qa": {"score": score_proverqa, "max_new_tokens": 1024, "json_prefix": "logical_result"},
    "trivia_qa": {"score": score_triviaqa, "max_new_tokens": 512, "json_prefix": "factual_result"},
}


def collect_inserted(
    model,
    tokenizer,
    records,
    score_fn,
    save_dir,
    max_new_tokens,
    json_prefix="result",
    file_suffix="",
    system_prompt=DEFAULT_INSERTED_SYSTEM_PROMPT,
    insert=DEFAULT_INSERTED_PROMPT_TEMPLATE,
    tail=DEFAULT_INSERTED_PROMPT_TAIL,
):
    """Generate answers with the inserted prompt and save responses plus hidden states.

    Writes ``<json_prefix>_inserted<suffix>.json`` (one record per question) and
    ``contextual_embs_inserted<suffix>_all_gen_tokens.pkl`` with ``generated_embeddings`` (last-layer hidden
    state per generated token), ``index`` and ``correct`` for questions whose answer could be parsed,
    the same format as ``collect_proverqa``.
    """
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    results = defaultdict(list)
    response_results = []
    for record in tqdm(records):
        user_prompt = build_inserted_prompt(record["query"], insert=insert, tail=tail)
        outputs, prompt_length, trace = generate_with_template(
            model, tokenizer, system_prompt, user_prompt, max_new_tokens=max_new_tokens
        )
        pred, correct = score_fn(trace, record["gold"])
        response_results.append({
            "index": record["index"],
            "query": record["query"],
            "model_trace": trace,
            "pred_label": pred,
            "gold_label": record["gold"],
            "correct_prediction": correct,
        })
        if pred is None:
            continue
        embeddings = get_generated_embeddings(model, outputs, prompt_length)
        results["generated_embeddings"].append(np.stack(embeddings))
        results["index"].append(record["index"])
        results["correct"].append(correct)

    json_out = save_dir / f"{json_prefix}_inserted{file_suffix}.json"
    pickle_out = save_dir / f"contextual_embs_inserted{file_suffix}_all_gen_tokens.pkl"
    with json_out.open("w", encoding="utf-8") as file:
        json.dump(response_results, file, indent=2)
    with pickle_out.open("wb") as file:
        pickle.dump(results, file)
    return results, response_results, pickle_out
