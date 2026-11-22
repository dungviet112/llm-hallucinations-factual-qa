"""Config-driven long-text classifier combining the sequence reducer and
masked-attention pooling.

Both reducers see the same hidden-state sequence in parallel:

    hidden_states [B, T, D] ──┬─> SequenceLengthReducer (fixed T = max_seq_len) ─> [B, D]
                              └─> MaskedAttentionReducer (token mask)          ─> [B, D]
    concat [B, 2D] ─> LayerNorm ─> SingleMLP_Classifier ─> logits [B, 2]
"""

import argparse
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.model_selection import train_test_split
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.classifier import (
    MaskedAttentionReducer,
    SequenceLengthReducer,
    SingleMLP_Classifier,
)
from src.config import load_config
from src.datasets import build_masked_hidden_state_loaders
from src.loaders import load_hidden_states
from src.training import calculate_binary_metrics, evaluate_masked_loader


class CombinedReducerClassifier(torch.nn.Module):
    """Sequence reducer + masked-attention pooling, fused into one MLP classifier."""

    def __init__(
        self,
        hidden_dim,
        max_seq_len,
        reduced_len_1,
        reduced_len_2,
        attention_dim=128,
        reducer_dropout=0.2,
        attention_dropout=0.1,
        mlp_dropout=0.25,
    ):
        super().__init__()
        self.max_seq_len = max_seq_len
        self.sequence_reducer = SequenceLengthReducer(
            max_seq_len=max_seq_len,
            reduced_len_1=reduced_len_1,
            reduced_len_2=reduced_len_2,
            dropout=reducer_dropout,
        )
        self.attention_reducer = MaskedAttentionReducer(
            hidden_dim=hidden_dim,
            attention_dim=attention_dim,
            dropout=attention_dropout,
        )
        self.output_norm = torch.nn.LayerNorm(2 * hidden_dim)
        self.classifier = SingleMLP_Classifier(
            input_shape=2 * hidden_dim,
            dropout=mlp_dropout,
        )

    def _pad_to_max_len(self, hidden_states, token_mask):
        """The linear sequence reducer needs a fixed length; masked loaders pad dynamically."""
        sequence_length = hidden_states.shape[1]
        if sequence_length > self.max_seq_len:
            raise ValueError(
                f"Sequence length {sequence_length} exceeds max_seq_len {self.max_seq_len}."
            )
        padding = self.max_seq_len - sequence_length
        if padding:
            hidden_states = F.pad(hidden_states, (0, 0, 0, padding))
            token_mask = F.pad(token_mask, (0, padding), value=False)
        return hidden_states, token_mask

    def encode(self, hidden_states, token_mask):
        token_mask = token_mask.to(hidden_states.device, dtype=torch.bool)
        attention_features = self.attention_reducer(hidden_states, token_mask)
        padded_states, padded_mask = self._pad_to_max_len(hidden_states, token_mask)
        padded_states = padded_states * padded_mask.unsqueeze(-1).to(padded_states.dtype)
        sequence_features = self.sequence_reducer(padded_states)
        combined = torch.cat([sequence_features, attention_features], dim=-1)
        return self.output_norm(combined)

    def forward(self, hidden_states, token_mask):
        return self.classifier(self.encode(hidden_states, token_mask))


def resolve_device(config):
    configured_device = config["model"].get("device", "cpu")
    if str(configured_device).startswith("cuda") and not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device(configured_device)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def repeat_loader(data_loader):
    while True:
        yield from data_loader


def train(config):
    experiment = config["long_text_combined"]
    training = config["training"]
    device = resolve_device(config)
    seed = experiment.get("seed", 123)
    set_seed(seed)

    results, correct = load_hidden_states(experiment["results_file"])
    generated_embeddings = results["generated_embeddings"]
    labels = np.asarray(correct, dtype=np.int64)
    if len(generated_embeddings) != len(labels):
        raise ValueError("The number of embedding sequences and labels must match.")
    if not np.array_equal(np.unique(labels), np.array([0, 1])):
        raise ValueError("The dataset must contain both labels 0 and 1.")

    all_indices = np.arange(len(labels))
    train_val_indices, test_indices = train_test_split(
        all_indices,
        test_size=experiment.get("test_size", 0.2),
        random_state=seed,
        stratify=labels,
    )
    train_indices, val_indices = train_test_split(
        train_val_indices,
        test_size=experiment.get("validation_size", 0.2),
        random_state=seed,
        stratify=labels[train_val_indices],
    )
    first_sample = torch.as_tensor(generated_embeddings[0])
    if first_sample.ndim != 2:
        raise ValueError("Each embedding must have shape [sequence_length, hidden_dim].")
    hidden_dim = int(first_sample.shape[-1])

    # The sequence reducer requires a fixed length, so truncation is mandatory here.
    max_seq_len = experiment["max_sequence_length"]
    batch_size = min(experiment.get("micro_batch_size", 8), len(train_indices))
    train_loader, val_loader, test_loader = build_masked_hidden_state_loaders(
        generated_embeddings,
        labels,
        train_indices,
        val_indices,
        test_indices,
        max_seq_len=max_seq_len,
        batch_size=batch_size,
        device=device,
    )
    model_config = {
        "hidden_dim": hidden_dim,
        "max_seq_len": max_seq_len,
        "reduced_len_1": experiment.get("reduced_length_1", 256),
        "reduced_len_2": experiment.get("reduced_length_2", 64),
        "attention_dim": experiment.get("attention_dim", 128),
        "reducer_dropout": experiment.get("reducer_dropout", 0.2),
        "attention_dropout": experiment.get("attention_dropout", 0.1),
        "mlp_dropout": experiment.get("mlp_dropout", 0.25),
    }
    model = CombinedReducerClassifier(**model_config).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=training["learning_rate"],
        weight_decay=training["weight_decay"],
    )
    criterion = torch.nn.CrossEntropyLoss()
    use_amp = device.type == "cuda"
    amp_dtype = torch.float16 if use_amp else torch.bfloat16
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)
    train_iterator = repeat_loader(train_loader)
    best_val_loss = float("inf")
    evaluations_without_improvement = 0
    checkpoint_path = Path(experiment["checkpoint_path"])
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    total_steps = experiment.get("steps", 1001)
    accumulation_steps = experiment.get("gradient_accumulation_steps", 16)
    evaluate_every = experiment.get("evaluate_every", 50)
    decision_threshold = experiment.get("decision_threshold", 0.5)

    for step in tqdm(range(1, total_steps + 1), desc="Training"):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        accumulated_loss = 0.0
        for _ in range(accumulation_steps):
            hidden_states, token_mask, batch_labels = next(train_iterator)
            hidden_states = hidden_states.to(device, non_blocking=True)
            token_mask = token_mask.to(device, non_blocking=True)
            batch_labels = batch_labels.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                loss = criterion(model(hidden_states, token_mask), batch_labels)
                normalized_loss = loss / accumulation_steps
            scaler.scale(normalized_loss).backward()
            accumulated_loss += loss.detach().item()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), experiment.get("max_grad_norm", 1.0))
        scaler.step(optimizer)
        scaler.update()

        if step % evaluate_every and step != total_steps:
            continue
        validation = evaluate_masked_loader(
            model, val_loader, criterion, device=device, amp_dtype=amp_dtype
        )
        val_metrics = calculate_binary_metrics(
            validation["y_true"], validation["y_score"], decision_threshold
        )
        tqdm.write(
            f"Step {step} | Train loss: {accumulated_loss / accumulation_steps:.4f} | "
            f"Val loss: {validation['loss']:.4f} | Val AUROC: {val_metrics['roc_auc']:.4f}"
        )
        if validation["loss"] < best_val_loss - experiment.get("min_delta", 1e-4):
            best_val_loss = validation["loss"]
            evaluations_without_improvement = 0
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "model_config": model_config,
                    "decision_threshold": decision_threshold,
                    "step": step,
                    "best_val_loss": best_val_loss,
                    "validation_metrics": val_metrics,
                    "seed": seed,
                    "train_indices": train_indices.tolist(),
                    "val_indices": val_indices.tolist(),
                    "test_indices": test_indices.tolist(),
                },
                checkpoint_path,
            )
        else:
            evaluations_without_improvement += 1
            if evaluations_without_improvement >= experiment.get("early_stopping_patience", 6):
                tqdm.write(f"Early stopping at step {step}.")
                break

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"])
    test_results = evaluate_masked_loader(
        model, test_loader, criterion, device=device, amp_dtype=amp_dtype
    )
    test_metrics = calculate_binary_metrics(
        test_results["y_true"], test_results["y_score"], checkpoint["decision_threshold"]
    )
    result_path = Path(experiment["result_path"])
    result_path.parent.mkdir(parents=True, exist_ok=True)
    with result_path.open("w", encoding="utf-8") as file:
        file.write("Test results (sequence reducer + masked attention) - positive class = label 1\n")
        file.write(f"Best training step: {checkpoint['step']}\n")
        file.write(f"Test loss: {test_results['loss']:.4f}\n")
        for name, value in test_metrics.items():
            file.write(f"{name}: {value:.4f}\n")
        file.write(f"Checkpoint: {checkpoint_path}\n")
    print(f"Device: {device}")
    print(f"Saved checkpoint to {checkpoint_path}")
    print(f"Test metrics: {test_metrics}")
    return model, test_metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config/experiment.yaml")
    args = parser.parse_args()
    train(load_config(args.config))


if __name__ == "__main__":
    main()
