# Copyright (c) 2025 Roman Ellerbrock
# All rights reserved.

"""Evaluation logic for peptide function prediction."""

import numpy as np
import torch
from sklearn.metrics import (
    f1_score,
    hamming_loss,
    precision_score,
    recall_score,
)
from torch import nn
from tqdm import tqdm

from .data import FUNCTION_LABELS
from .postprocess import LabelPostProcessor, create_probs_dict

__all__ = [
    "evaluate_model",
    "print_metrics",
]


def evaluate_model(
    model: nn.Module,
    test_loader,
    device: torch.device,
    threshold: float = 0.5,
    postprocessor: LabelPostProcessor = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Get predictions and true labels.

    Args:
        model: The model to evaluate
        test_loader: DataLoader for test data
        device: Device to run on
        threshold: Classification threshold (ignored if postprocessor is provided)
        postprocessor: Optional LabelPostProcessor for hierarchical filtering

    Returns:
        Tuple of (predictions, true_labels) as numpy arrays
    """
    model.eval()
    all_predictions = []
    all_labels = []

    with torch.no_grad():
        for sequences, labels in tqdm(test_loader, desc="Evaluating"):
            sequences = sequences.to(device)
            outputs = model(sequences)
            probs = torch.sigmoid(outputs).cpu().numpy()  # model returns logits

            if postprocessor:
                # Apply hierarchical postprocessing per sample
                batch_preds = []
                for prob_row in probs:
                    probs_dict = create_probs_dict(prob_row)
                    kept_labels = postprocessor.filter_labels(probs_dict)
                    # Convert to binary vector
                    pred_row = np.zeros(len(FUNCTION_LABELS), dtype=np.float32)
                    for label in kept_labels:
                        if label in FUNCTION_LABELS:
                            pred_row[FUNCTION_LABELS.index(label)] = 1.0
                    batch_preds.append(pred_row)
                predictions = np.array(batch_preds)
            else:
                # Simple threshold
                predictions = (probs > threshold).astype(np.float32)

            all_predictions.append(predictions)
            all_labels.append(labels.numpy())

    return np.vstack(all_predictions), np.vstack(all_labels)


def print_metrics(y_true: np.ndarray, y_pred: np.ndarray):
    """Print evaluation metrics."""
    print("\n" + "=" * 60)
    print("EVALUATION METRICS")
    print("=" * 60)

    # Overall metrics
    print("\n--- Overall Metrics ---")
    print(f"Hamming Loss: {hamming_loss(y_true, y_pred):.4f}")
    print(f"Micro F1: {f1_score(y_true, y_pred, average='micro', zero_division=0):.4f}")
    print(f"Macro F1: {f1_score(y_true, y_pred, average='macro', zero_division=0):.4f}")
    print(f"Weighted F1: {f1_score(y_true, y_pred, average='weighted', zero_division=0):.4f}")
    print(f"Micro Precision: {precision_score(y_true, y_pred, average='micro', zero_division=0):.4f}")
    print(f"Micro Recall: {recall_score(y_true, y_pred, average='micro', zero_division=0):.4f}")

    # Per-class metrics
    print("\n--- Per-Class Metrics (top 20 by support) ---")

    # Calculate per-class metrics
    support = y_true.sum(axis=0)
    f1_per_class = f1_score(y_true, y_pred, average=None, zero_division=0)
    precision_per_class = precision_score(y_true, y_pred, average=None, zero_division=0)
    recall_per_class = recall_score(y_true, y_pred, average=None, zero_division=0)

    # Sort by support
    sorted_indices = np.argsort(support)[::-1]

    print(f"{'Label':<40} {'Support':>8} {'Precision':>10} {'Recall':>8} {'F1':>8}")
    print("-" * 74)

    for i, idx in enumerate(sorted_indices[:20]):
        label_name = FUNCTION_LABELS[idx] if idx < len(FUNCTION_LABELS) else f"Label_{idx}"
        print(
            f"{label_name:<40} {int(support[idx]):>8} "
            f"{precision_per_class[idx]:>10.3f} {recall_per_class[idx]:>8.3f} "
            f"{f1_per_class[idx]:>8.3f}"
        )
