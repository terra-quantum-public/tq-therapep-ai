# Copyright (c) 2025 Roman Ellerbrock
# All rights reserved.

"""Evaluation script for peptide function prediction."""

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (
    classification_report,
    f1_score,
    precision_score,
    recall_score,
    hamming_loss,
)
from tqdm import tqdm

from .data import load_data, create_dataloaders, FUNCTION_LABELS, get_encoding_dim
from .model import get_model, MultiModel
from .postprocess import LabelPostProcessor, PostProcessConfig, create_probs_dict


def evaluate_model(
    model: nn.Module,
    test_loader,
    device: torch.device,
    threshold: float = 0.5,
    postprocessor: LabelPostProcessor = None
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


def main():
    parser = argparse.ArgumentParser(description="Evaluate peptide function predictor")
    parser.add_argument("--data", type=str, default="data/combined_dataset.csv", help="Path to data file")
    parser.add_argument("--model-path", type=str, default="outputs/model.pt", help="Path to trained model")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--split", type=str, default="test", choices=["val", "test"],
                        help="Which split to evaluate on: 'val' for validation, 'test' for test (default: test)")
    parser.add_argument("--threshold", type=float, default=0.5, help="Classification threshold")
    parser.add_argument("--postprocess", action="store_true",
                        help="Apply hierarchical label filtering with context-dependent thresholds")
    parser.add_argument("--core-thresh", type=float, default=0.50,
                        help="Threshold for core/broad labels (default: 0.50)")
    parser.add_argument("--rare-thresh", type=float, default=0.60,
                        help="Threshold for rare/specific labels (default: 0.60)")
    args = parser.parse_args()

    # Device
    if torch.backends.mps.is_available():
        device = torch.device("mps")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
    print(f"Using device: {device}")

    # Load model
    print(f"Loading model from {args.model_path}...")
    checkpoint = torch.load(args.model_path, weights_only=False, map_location=device)
    model_type = checkpoint.get("model_type", "cnn")
    model_hparams = checkpoint.get("model_hparams", {}).copy()
    enhanced = checkpoint.get("enhanced", False)
    n_models = checkpoint.get("n_models", 1)

    # Filter out parameters not supported by the model type
    if model_type != "cnn-dilated" and "dilations" in model_hparams:
        del model_hparams["dilations"]

    # Create model with correct parameters
    if n_models > 1:
        model = MultiModel(model_type=model_type, n_models=n_models, **model_hparams).to(device)
        print(f"MultiModel: {n_models}x {model_type}")
    else:
        model = get_model(model_type, **model_hparams).to(device)
        if model_hparams:
            print(f"Model hyperparameters: {model_hparams}")

    model.load_state_dict(checkpoint["model_state_dict"])
    print(f"Model type: {model_type}")
    print(f"Trained for {checkpoint['epoch'] + 1} epochs")
    print(f"Best validation loss: {checkpoint['val_loss']:.4f}")

    # Load data
    print("\nLoading data...")
    train_df, val_df, test_df = load_data(args.data)

    # Select which split to evaluate on
    if args.split == "val":
        eval_df = val_df
        print(f"Validation set size: {len(eval_df)}")
    else:
        eval_df = test_df
        print(f"Test set size: {len(eval_df)}")

    # Create dataloaders
    if enhanced:
        print(f"Using enhanced encoding (input_dim={get_encoding_dim(enhanced=True)})")
    _, val_loader, test_loader = create_dataloaders(
        train_df, val_df, test_df, batch_size=args.batch_size, enhanced=enhanced
    )
    eval_loader = val_loader if args.split == "val" else test_loader

    # Create postprocessor if requested
    postprocessor = None
    if args.postprocess:
        config = PostProcessConfig(
            core_thresh=args.core_thresh,
            rare_thresh=args.rare_thresh
        )
        postprocessor = LabelPostProcessor(config)
        print(f"\nUsing hierarchical postprocessing (core_thresh={args.core_thresh}, rare_thresh={args.rare_thresh})")

    # Evaluate
    y_pred, y_true = evaluate_model(model, eval_loader, device, args.threshold, postprocessor)
    print_metrics(y_true, y_pred)


if __name__ == "__main__":
    main()
