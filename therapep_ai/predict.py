# Copyright (c) 2025 Roman Ellerbrock
# All rights reserved.

"""Inference script for predicting peptide functions from sequences."""

import argparse
import csv
import sys
from pathlib import Path

import torch

from .data import encode_sequence, encode_sequence_enhanced, FUNCTION_LABELS
from .model import get_model, MultiModel
from .postprocess import LabelPostProcessor, PostProcessConfig, create_probs_dict


def parse_fasta(file_path: str) -> list[tuple[str, str]]:
    """Parse a FASTA file.

    Args:
        file_path: Path to FASTA file

    Returns:
        List of (header, sequence) tuples
    """
    sequences = []
    header = None
    seq_lines = []

    with open(file_path) as f:
        for line in f:
            line = line.strip()
            if line.startswith(">"):
                if header is not None:
                    sequences.append((header, "".join(seq_lines)))
                header = line[1:]
                seq_lines = []
            elif line:
                seq_lines.append(line.upper())

        if header is not None:
            sequences.append((header, "".join(seq_lines)))

    return sequences


def predict_sequences(
    model: torch.nn.Module,
    sequences: list[str],
    device: torch.device,
    threshold: float = 0.5,
    max_length: int = 50,
    postprocessor: LabelPostProcessor = None,
    enhanced: bool = False
) -> list[tuple[list[str], list[float]]]:
    """Predict functions for sequences.

    Args:
        model: Trained model
        sequences: List of amino acid sequences
        device: Device to run inference on
        threshold: Classification threshold (ignored if postprocessor is provided)
        max_length: Maximum sequence length
        postprocessor: Optional LabelPostProcessor for hierarchical filtering
        enhanced: Whether to use enhanced encoding with physicochemical properties

    Returns:
        List of (predicted_labels, probabilities) for each sequence
    """
    model.eval()
    results = []
    encode_fn = encode_sequence_enhanced if enhanced else encode_sequence

    with torch.no_grad():
        for seq in sequences:
            # Center sequences for optimal performance with models trained using random_position
            encoded = encode_fn(seq, max_length, center=True)
            x = torch.tensor(encoded).unsqueeze(0).to(device)
            logits = model(x).squeeze(0)
            probs = torch.sigmoid(logits).cpu().numpy()

            if postprocessor:
                # Use hierarchical postprocessing
                probs_dict = create_probs_dict(probs)
                labels, label_probs = postprocessor.filter_labels(probs_dict, return_all_probs=True)
                predicted_labels = labels
                predicted_probs = [label_probs[l] for l in labels]
            else:
                # Use simple threshold
                predicted_labels = []
                predicted_probs = []
                for i, (label, prob) in enumerate(zip(FUNCTION_LABELS, probs)):
                    if prob >= threshold:
                        predicted_labels.append(label)
                        predicted_probs.append(float(prob))

            results.append((predicted_labels, predicted_probs))

    return results


def main():
    parser = argparse.ArgumentParser(description="Predict peptide functions")
    parser.add_argument("input", type=str, help="Input FASTA file")
    parser.add_argument("--model-path", type=str, default="models/finetuned_v10.pt", help="Path to trained model")
    parser.add_argument("--threshold", type=float, default=0.5, help="Classification threshold")
    parser.add_argument("--output", type=str, default=None, help="Output CSV file (default: stdout)")
    parser.add_argument("--top-k", type=int, default=None, help="Show top K predictions per sequence (ignores threshold)")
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

    # Load model
    checkpoint = torch.load(args.model_path, weights_only=False, map_location=device)
    model_type = checkpoint.get("model_type", "cnn")
    model_hparams = checkpoint.get("model_hparams", {}).copy()
    enhanced = checkpoint.get("enhanced", False)
    n_models = checkpoint.get("n_models", 1)

    # Filter out parameters not supported by the model constructor
    non_model_keys = {"data_seed", "seed", "dilations"} if model_type != "cnn-dilated" else {"data_seed", "seed"}
    for key in non_model_keys:
        model_hparams.pop(key, None)

    if n_models > 1:
        model = MultiModel(model_type=model_type, n_models=n_models, **model_hparams).to(device)
        print(f"MultiModel: {n_models}x {model_type}", file=sys.stderr)
    else:
        model = get_model(model_type, **model_hparams).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])

    if enhanced:
        print(f"Using enhanced encoding with physicochemical properties", file=sys.stderr)

    # Parse input
    sequences = parse_fasta(args.input)
    if not sequences:
        print("Error: No sequences found in input file", file=sys.stderr)
        sys.exit(1)

    # Create postprocessor if requested
    postprocessor = None
    if args.postprocess:
        config = PostProcessConfig(
            core_thresh=args.core_thresh,
            rare_thresh=args.rare_thresh
        )
        postprocessor = LabelPostProcessor(config)
        print(f"Using hierarchical postprocessing (core_thresh={args.core_thresh}, rare_thresh={args.rare_thresh})", file=sys.stderr)

    # Predict
    seq_list = [seq for _, seq in sequences]

    encode_fn = encode_sequence_enhanced if enhanced else encode_sequence
    if args.top_k:
        # Top-K mode: get all probabilities and sort
        model.eval()
        results = []
        with torch.no_grad():
            for seq in seq_list:
                # Center sequences for optimal performance with models trained using random_position
                encoded = encode_fn(seq, 50, center=True)
                x = torch.tensor(encoded).unsqueeze(0).to(device)
                logits = model(x).squeeze(0)
                probs = torch.sigmoid(logits).cpu().numpy()

                # Sort by probability
                sorted_indices = probs.argsort()[::-1][:args.top_k]
                labels = [FUNCTION_LABELS[i] for i in sorted_indices]
                scores = [float(probs[i]) for i in sorted_indices]
                results.append((labels, scores))
    else:
        results = predict_sequences(
            model, seq_list, device, args.threshold,
            postprocessor=postprocessor, enhanced=enhanced
        )

    # Output
    if args.output:
        out_file = open(args.output, "w", newline="")
    else:
        out_file = sys.stdout

    writer = csv.writer(out_file)
    writer.writerow(["id", "sequence", "predictions", "probabilities"])

    for (header, seq), (labels, probs) in zip(sequences, results):
        pred_str = ";".join(labels) if labels else "None"
        prob_str = ";".join(f"{p:.3f}" for p in probs) if probs else ""
        writer.writerow([header, seq, pred_str, prob_str])

    if args.output:
        out_file.close()
        print(f"Results saved to {args.output}", file=sys.stderr)


if __name__ == "__main__":
    main()
