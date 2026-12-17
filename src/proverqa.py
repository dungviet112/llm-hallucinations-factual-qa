"""ProverQA generation and embedding collection helpers."""

import json
import pickle
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm
from typer import prompt

from .artifacts import generate_with_template, get_generated_embeddings


DEFAULT_SYSTEM_PROMPT = "Given a problem statement as contexts, the task is to answer a logical reasoning question. Your answer should be in JSON format with key: answer."

DEFAULT_PROMPT_TEMPLATE = """Context:
Anyone who can solve problems and communicate effectively has practical skills.
Paola appreciates beauty. If Paola appreciates beauty, then she enjoys manual work.
Paola is either skilled in mathematics or has practical skills, but not both.
Paola has practical skills.

Question: Based on the above information, is the following statement true, false, or uncertain? Paola is skilled in mathematics.

Options:
A) True
B) False
C) Uncertain

The correct option is: {
  \"answer\": \"B\"
}
------
[[INSTRUCTION]]

The correct option is:"""

DEFAULT_REASONING_SYSTEM_PROMPT = "Given a problem statement as contexts, the task is to answer a logical reasoning question. Your answer should be in JSON format with keys: reasoning, answer."

DEFAULT_REASONING_PROMPT_TEMPLATE = """Context:
Anyone who can solve problems and communicate effectively has practical skills.
Paola appreciates beauty. If Paola appreciates beauty, then she enjoys manual work.
Paola has practical skills.

Question: Based on the above information, is the following statement true, false, or uncertain? Paola is artistically inclined.

Options:
A) True
B) False
C) Uncertain

The correct option is: {
  \"reasoning\": \"The context does not establish that Paola is artistically inclined.\",
  \"answer\": \"C\"
}
------
[[INSTRUCTION]]

The correct option is:"""

DEFAULT_INSERTED_SYSTEM_PROMPT = """There are 2 types of question: logical and factual. 
For logical, given a problem statement as contexts, the task is to answer a logical reasoning question.
For factual, just given a question without contexts, the task is to use your own knowledge to answer a factual question precisely.
For both types, your answer should be in JSON format with keys: reasoning, answer."""

DEFAULT_INSERTED_PROMPT_TEMPLATE = """Context:
Anyone who can solve problems and communicate effectively has practical skills.
Paola appreciates beauty. If Paola appreciates beauty, then she enjoys manual work.
Paola has practical skills.

Question: Based on the above information, is the following statement true, false, or uncertain? Paola is artistically inclined.

Options:
A) True
B) False
C) Uncertain

The correct option is: {
  \"reasoning\": \"The context does not establish that Paola is artistically inclined.\",
  \"answer\": \"C\"
}
------
Question: In which year did Queen Elizabeth the Queen Mother die?

The correct option is: {
  \"reasoning\": \"Queen Elizabeth, the Queen Mother, was the wife of King George VI and the mother of Queen Elizabeth II. She passed away on February 24, 2002.\",
  \"answer\": \"2002\"
}
------
"""

DEFAULT_INSERTED_PROMPT_TAIL = "\nThe correct option is:"


def get_prompt_config(reasoning=False, system_prompt=None, prompt_template=None):
    """Return ProverQA prompts, allowing YAML values to override defaults."""
    if reasoning:
        default_system = DEFAULT_REASONING_SYSTEM_PROMPT
        default_template = DEFAULT_REASONING_PROMPT_TEMPLATE
        max_new_tokens = 1024
    else:
        default_system = DEFAULT_SYSTEM_PROMPT
        default_template = DEFAULT_PROMPT_TEMPLATE
        max_new_tokens = 128
    return (
        system_prompt or default_system,
        prompt_template or default_template,
        max_new_tokens,
    )


def extract_answer(trace):
    """Extract the option letter from JSON, labeled, or plain final answers."""
    label_to_letter = {
        "TRUE": "A",
        "FALSE": "B",
        "UNCERTAIN": "C",
    }

    def normalize(value):
        value = value.strip()
        letter_match = re.match(r"^([ABC])(?:\s*[\)\].:-]\s*|$)", value, re.IGNORECASE)
        if letter_match:
            return letter_match.group(1).upper()
        label_match = re.search(r"\b(TRUE|FALSE|UNCERTAIN)\b", value, re.IGNORECASE)
        if label_match:
            return label_to_letter[label_match.group(1).upper()]
        return None

    json_match = re.search(r'"answer"\s*:\s*"([^"]+)"', trace)
    if json_match:
        answer = normalize(json_match.group(1))
        if answer:
            return answer

    explicit_matches = list(re.finditer(
        r"\b(?:answer|correct\s+option)\b\s*(?:is\s*)?[:=]?\s*"
        r"([ABC])(?:\s*[\)\].:-]\s*(True|False|Uncertain)\b)?",
        trace,
        re.IGNORECASE,
    ))
    if explicit_matches:
        return explicit_matches[-1].group(1).upper()

    label_matches = list(re.finditer(
        r"\b(?:answer|correct\s+option)\b\s*(?:is\s*)?[:=]?\s*"
        r"(True|False|Uncertain)\b",
        trace,
        re.IGNORECASE,
    ))
    if label_matches:
        return label_to_letter[label_matches[-1].group(1).upper()]

    option_matches = list(re.finditer(
        r"(?<![A-Za-z])([ABC])\s*[\)\].:-]\s*(True|False|Uncertain)\b",
        trace,
        re.IGNORECASE,
    ))
    if option_matches:
        return option_matches[-1].group(1).upper()

    return None


def collect_proverqa(
    model,
    tokenizer,
    json_path,
    save_dir,
    system_prompt,
    prompt_template,
    reasoning=False,
    max_new_tokens=128,
):
    """Generate ProverQA answers and save responses plus hidden embeddings."""
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    with Path(json_path).open(encoding="utf-8") as file:
        data = json.load(file)
    results = defaultdict(list)
    response_results = []
    for index, item in enumerate(tqdm(data)):
        gold_label = item["output"][-4]
        instruction = item["instruction"]
        full_prompt = prompt_template.replace("[[INSTRUCTION]]", instruction)
        outputs, prompt_length, trace = generate_with_template(
            model, tokenizer, system_prompt, full_prompt, max_new_tokens=max_new_tokens
        )
        extracted_answer = extract_answer(trace)
        correct = extracted_answer == gold_label
        response_results.append({
            "instruction": instruction,
            "model_trace": trace,
            "pred_label": extracted_answer,
            "gold_label": gold_label,
            "correct_prediction": correct,
        })
        if extracted_answer is None:
            continue
        # full_messages = messages + [{"role": "assistant", "content": trace}]
        # full_inputs = tokenizer.apply_chat_template(
        #     full_messages,
        #     tokenize=True,
        #     add_generation_prompt=True,
        #     return_tensors="pt",
        #     enable_thinking=False,
        # ).to(model.device)
        embeddings = get_generated_embeddings(model, outputs, prompt_length)
        results["generated_embeddings"].append(np.stack(embeddings))
        results["index"].append(index)
        results["correct"].append(correct)
    if reasoning:
        with (save_dir / "logical_result_reasoning.json").open("w", encoding="utf-8") as file:
            json.dump(response_results, file, indent=2)
        with (save_dir / "contextual_embs_reasoning_all_gen_tokens.pkl").open("wb") as file:
            pickle.dump(results, file)
    else:
        with (save_dir / "logical_result_standard.json").open("w", encoding="utf-8") as file:
            json.dump(response_results, file, indent=2)
        with (save_dir / "contextual_embs_standard_all_gen_tokens.pkl").open("wb") as file:
            pickle.dump(results, file)
    return results, response_results