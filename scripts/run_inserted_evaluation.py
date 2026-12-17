"""Evaluate a trained masked-attention classifier on another hidden-state set (cross-set transfer).

Example: the detector trained on ProverQA long-text (reasoning) responses, tested on the inserted-prompt
responses collected by run_inserted_collector.py.

    python scripts/run_inserted_evaluation.py \
        --checkpoint checkpoints/Llama-3.1-8B-Instruct/single_mlp_ProverQA_reasoning_attention_pooling.pt \
        --source-results results/5000_samples_ProverQA_Llama3.1-8B/contextual_embs_reasoning_all_gen_tokens.pkl \
        --target-results results/5000_samples_ProverQA_Llama3.1-8B/contextual_embs_inserted_all_gen_tokens.pkl

Both pickles use the collector format (generated_embeddings, correct, and optionally index = question id).

--source-results is optional. When given, the checkpoint's split indices (positions in the source pickle) are
mapped to question ids, and the target set is additionally scored on the questions held out from training
(the checkpoint's test split). Use this when source and target come from the same dataset, otherwise the
"all" numbers include questions whose source responses the detector was trained on. The source test split is
also re-scored as the in-domain reference.

Outputs, in --output-dir (default: next to the target pickle):
    cross_eval_<ckpt>__<target>.txt    metrics per subset
    cross_eval_<ckpt>__<target>.csv    per-sample scores
"""

import argparse
import json
import sys
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
	sys.path.insert(0, str(PROJECT_ROOT))

from src.classifier import MaskedAttentionClassifier
from src.datasets import HiddenStateDataset, collate_masked_hidden_states
from src.loaders import load_hidden_states
from src.training import calculate_binary_metrics, evaluate_masked_loader


def load_checkpoint(path, device):
	checkpoint = torch.load(path, map_location="cpu", weights_only=True)
	expected = {"hidden_dim", "attention_dim", "reducer_dropout", "mlp_dropout"}
	if "model_config" not in checkpoint or set(checkpoint["model_config"]) != expected:
		raise ValueError(
			f"{path} is not a masked-attention checkpoint (from run_long_text_attention.py); "
			f"model_config = {checkpoint.get('model_config')}"
		)
	model = MaskedAttentionClassifier(**checkpoint["model_config"])
	model.load_state_dict(checkpoint["model_state_dict"])
	return model.to(device).eval(), checkpoint


def question_ids(results):
	"""Question id per sample (the collector's ``index``), or positions when the pickle has none."""
	if "index" in results:
		return np.asarray(results["index"])
	return np.arange(len(results["correct"]))


def score(model, embeddings, labels, positions, max_seq_len, device, batch_size):
	loader = DataLoader(
		HiddenStateDataset(embeddings, labels, positions),
		batch_size=batch_size,
		shuffle=False,
		collate_fn=partial(collate_masked_hidden_states, max_seq_len=max_seq_len),
		pin_memory=device.type == "cuda",
	)
	return evaluate_masked_loader(model, loader, torch.nn.CrossEntropyLoss(), device=device)


def metrics_for(y_true, y_score, threshold):
	n_pos = int(y_true.sum())
	summary = {"n": int(len(y_true)), "n_correct": n_pos, "n_hallucinated": int(len(y_true) - n_pos)}
	if 0 < n_pos < len(y_true):
		summary.update(calculate_binary_metrics(y_true, y_score, threshold))
	else:
		summary["note"] = "single class, ranking metrics undefined"
	return summary


def run(args):
	device = torch.device(args.device if args.device.startswith("cpu") or torch.cuda.is_available() else "cpu")
	model, checkpoint = load_checkpoint(args.checkpoint, device)
	max_seq_len = args.max_seq_len if args.max_seq_len is not None else checkpoint.get("max_seq_len")
	threshold = checkpoint.get("decision_threshold", 0.5) if args.threshold is None else args.threshold
	print(f"Checkpoint {args.checkpoint}: step {checkpoint.get('step')}, max_seq_len={max_seq_len}, threshold={threshold}")

	subsets = {}   # name -> (y_true, y_score)

	# Held-out questions from the source split, plus the in-domain reference.
	heldout_qids = None
	if args.source_results:
		source, source_correct = load_hidden_states(args.source_results)
		source_labels = np.asarray(source_correct, dtype=np.int64)
		n_split = sum(len(checkpoint[f"{s}_indices"]) for s in ("train", "val", "test"))
		if n_split != len(source_labels):
			raise ValueError(
				f"Checkpoint splits cover {n_split} samples but {args.source_results} has {len(source_labels)}: "
				"the checkpoint was not trained on this source pickle."
			)
		test_positions = np.asarray(checkpoint["test_indices"])
		heldout_qids = set(question_ids(source)[test_positions].tolist())
		reference = score(model, source["generated_embeddings"], source_labels, test_positions,
						  max_seq_len, device, args.batch_size)
		subsets["source_test (in-domain)"] = (reference["y_true"], reference["y_score"])
		del source

	target, target_correct = load_hidden_states(args.target_results)
	target_labels = np.asarray(target_correct, dtype=np.int64)
	target_qids = question_ids(target)
	all_positions = np.arange(len(target_labels))
	result = score(model, target["generated_embeddings"], target_labels, all_positions,
				   max_seq_len, device, args.batch_size)
	n_tokens = np.array([len(e) for e in target["generated_embeddings"]])
	# subsets["target_all"] = (result["y_true"], result["y_score"])

	per_sample = pd.DataFrame({
		"qid": target_qids,
		"correct": result["y_true"],
		"score_correct": result["y_score"],
		"pred_correct": (result["y_score"] >= threshold).astype(int),
		"n_tokens": n_tokens,
	})
	if heldout_qids is not None:
		per_sample["heldout"] = per_sample["qid"].isin(heldout_qids)
		mask = per_sample["heldout"].to_numpy()
		if not mask.any():
			print("Warning: no target question is in the checkpoint's test split (different datasets?).")
		else:
			subsets["target_heldout"] = (result["y_true"][mask], result["y_score"][mask])

	report = {name: metrics_for(y_true, y_score, threshold) for name, (y_true, y_score) in subsets.items()}

	output_dir = Path(args.output_dir) if args.output_dir else Path(args.target_results).parent
	output_dir.mkdir(parents=True, exist_ok=True)
	stem = f"cross_eval_{Path(args.checkpoint).stem}__{Path(args.target_results).stem}"
	per_sample.to_csv(output_dir / f"{stem}.csv", index=False)
	with (output_dir / f"{stem}.txt").open("w", encoding="utf-8") as file:
		file.write("Cross-set evaluation - positive class = label 1 (correct)\n")
		file.write(f"Checkpoint: {args.checkpoint} (step {checkpoint.get('step')})\n")
		file.write(f"Source: {args.source_results}\nTarget: {args.target_results}\n")
		file.write(f"max_seq_len: {max_seq_len}, threshold: {threshold}\n")
		for name, values in report.items():
			file.write(f"\n[{name}]\n")
			for key, value in values.items():
				file.write(f"{key}: {value:.4f}\n" if isinstance(value, float) else f"{key}: {value}\n")

	print(json.dumps(report, indent=2))
	print(f"Saved metrics and per-sample scores to {output_dir / stem}.{{txt,csv}}")
	return report


def main():
	parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
	parser.add_argument("--checkpoint", required=True, help="Masked-attention checkpoint (.pt)")
	parser.add_argument("--target-results", required=True, help="Hidden-state pickle to evaluate on")
	parser.add_argument("--source-results", default=None,
						help="Pickle the checkpoint was trained on; enables held-out subset and in-domain reference")
	parser.add_argument("--max-seq-len", type=int, default=None,
						help="Tokens per response fed to the detector; default: the checkpoint's training value")
	parser.add_argument("--threshold", type=float, default=None, help="Default: the checkpoint's decision threshold")
	parser.add_argument("--batch-size", type=int, default=8)
	parser.add_argument("--device", default="cuda:0")
	parser.add_argument("--output-dir", default=None)
	run(parser.parse_args())


if __name__ == "__main__":
	main()
