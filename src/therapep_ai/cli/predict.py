# Copyright (c) 2025 Roman Ellerbrock
# All rights reserved.

"""CLI entrypoint for predicting peptide functions from sequences."""

import argparse
import csv
import sys

import torch

from ..data import FUNCTION_LABELS, encode_sequence, encode_sequence_enhanced
from ..model import MultiModel, get_model
from ..postprocess import LabelPostProcessor, PostProcessConfig
from ..predict import parse_fasta, predict_sequences


def add_arguments(parser: argparse.ArgumentParser):
    parser.add_argument("input", type=str, help="Input FASTA file")
    parser.add_argument(
        "--model-path",
        type=str,
        default="models/finetuned_v10.pt",
        help="Path to trained model",
    )
    parser.add_argument("--threshold", type=float, default=0.5, help="Classification threshold")
    parser.add_argument("--output", type=str, default=None, help="Output CSV file (default: stdout)")
    parser.add_argument(
        "--top-k",
        type=int,
        default=None,
        help="Show top K predictions per sequence (ignores threshold)",
    )
    parser.add_argument(
        "--postprocess",
        action="store_true",
        help="Apply hierarchical label filtering with context-dependent thresholds",
    )
    parser.add_argument(
        "--core-thresh",
        type=float,
        default=0.50,
        help="Threshold for core/broad labels (default: 0.50)",
    )
    parser.add_argument(
        "--rare-thresh",
        type=float,
        default=0.60,
        help="Threshold for rare/specific labels (default: 0.60)",
    )


def run(args: argparse.Namespace):  # noqa: PLR0912 PLR0915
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
        print("Using enhanced encoding with physicochemical properties", file=sys.stderr)

    # Parse input
    sequences = parse_fasta(args.input)
    if not sequences:
        print("Error: No sequences found in input file", file=sys.stderr)
        sys.exit(1)

    # Create postprocessor if requested
    postprocessor = None
    if args.postprocess:
        config = PostProcessConfig(core_thresh=args.core_thresh, rare_thresh=args.rare_thresh)
        postprocessor = LabelPostProcessor(config)
        print(
            f"Using hierarchical postprocessing (core_thresh={args.core_thresh}, rare_thresh={args.rare_thresh})",
            file=sys.stderr,
        )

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
                sorted_indices = probs.argsort()[::-1][: args.top_k]
                labels = [FUNCTION_LABELS[i] for i in sorted_indices]
                scores = [float(probs[i]) for i in sorted_indices]
                results.append((labels, scores))
    else:
        results = predict_sequences(
            model,
            seq_list,
            device,
            args.threshold,
            postprocessor=postprocessor,
            enhanced=enhanced,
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


def main():
    parser = argparse.ArgumentParser(description="Predict peptide functions")
    add_arguments(parser)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
