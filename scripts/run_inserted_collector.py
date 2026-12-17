"""Collect hidden states for single questions wrapped in the query-independent inserted prompt.

Supported datasets (``dataset.name`` in the config, or ``--dataset``): prover_qa, trivia_qa.
Each query is prefixed with DEFAULT_INSERTED_PROMPT_TEMPLATE (one logical and one factual few-shot
example) and answered under DEFAULT_INSERTED_SYSTEM_PROMPT. The last-layer hidden states of the generated
tokens are saved to a pickle in the same format as run_collector.py's ProverQA output
(keys: generated_embeddings, index, correct).

Usage:
    python scripts/run_inserted_collector.py                                   # dataset from the config
    python scripts/run_inserted_collector.py --dataset trivia_qa --end 2000
    python scripts/run_inserted_collector.py --dataset prover_qa --start 0 --end 200
"""

import argparse
import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
	sys.path.insert(0, str(PROJECT_ROOT))

from src.config import load_config
from src.inserted import DATASETS, collect_inserted, proverqa_records, triviaqa_records
from src.loaders import load_dataset, load_llm

# TriviaQA is a 174k-question shuffled train split; the repo convention collects the first 10k.
TRIVIAQA_DEFAULT_END = 10000


def build_records(dataset_name, data_dir, start, end):
	if dataset_name == "prover_qa":
		return proverqa_records(load_dataset("prover_qa", data_dir), start=start, end=end)
	if dataset_name == "trivia_qa":
		end = TRIVIAQA_DEFAULT_END if end is None else end
		return triviaqa_records(load_dataset("trivia_qa", data_dir, start=start, end=end), start=start)
	raise ValueError(f"Inserted-prompt collection supports {sorted(DATASETS)}, got {dataset_name}")


def run(config, dataset_name=None, start=0, end=None, max_new_tokens=None):
	model_config = config["model"]
	dataset_name = dataset_name or config["dataset"]["name"]
	if dataset_name not in DATASETS:
		raise ValueError(f"Inserted-prompt collection supports {sorted(DATASETS)}, got {dataset_name}")
	spec = DATASETS[dataset_name]
	max_new_tokens = max_new_tokens or spec["max_new_tokens"]

	records = build_records(dataset_name, Path(config["dataset"]["data_dir"]), start, end)
	if not records:
		raise ValueError(f"No questions in range [{start}, {end})")

	device_map = model_config.get("device", "auto") if torch.cuda.is_available() else "cpu"
	model, tokenizer = load_llm(
		model_name=model_config["name"],
		cache_dir=model_config["cache_dir"],
		device=device_map,
		dtype=model_config.get("dtype", "float16"),
		trust_remote_code=model_config.get("trust_remote_code", True),
	)

	model_key = model_config["name"].rstrip("/").split("/")[-1]
	save_dir = Path(config["paths"]["result_dir"]) / f"{dataset_name}_{model_key}"
	# Partial runs get their range in the file name so they never overwrite a full run.
	first, last = records[0]["index"], records[-1]["index"] + 1
	is_full = start == 0 and end is None
	file_suffix = "" if is_full else f"_{first}-{last}"

	print(f"Collecting {dataset_name} with inserted prompt: {len(records)} questions [{first}, {last}), "
		  f"max_new_tokens={max_new_tokens}")
	results, response_results, pickle_out = collect_inserted(
		model=model,
		tokenizer=tokenizer,
		records=records,
		score_fn=spec["score"],
		save_dir=save_dir,
		max_new_tokens=max_new_tokens,
		json_prefix=spec["json_prefix"],
		file_suffix=file_suffix,
	)
	print(f"Answered {len(response_results)} questions, parsed {len(results['index'])}, "
		  f"correct {sum(results['correct'])}")
	print(f"Saved hidden states to {pickle_out}")
	return pickle_out


def main():
	parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
	parser.add_argument("--config", default="config/experiment.yaml")
	parser.add_argument("--dataset", choices=sorted(DATASETS), default=None,
						help="Overrides dataset.name from the config")
	parser.add_argument("--start", type=int, default=0, help="First question index (inclusive)")
	parser.add_argument("--end", type=int, default=None,
						help=f"Last question index (exclusive); default all (ProverQA) or {TRIVIAQA_DEFAULT_END} (TriviaQA)")
	parser.add_argument("--max-new-tokens", type=int, default=None,
						help="Default 1024 for ProverQA, 512 for TriviaQA")
	args = parser.parse_args()
	run(load_config(args.config), dataset_name=args.dataset, start=args.start, end=args.end,
		max_new_tokens=args.max_new_tokens)


if __name__ == "__main__":
	main()
