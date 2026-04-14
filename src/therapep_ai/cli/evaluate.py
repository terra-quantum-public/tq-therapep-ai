# Copyright (c) 2025 Roman Ellerbrock
# All rights reserved.

"""CLI entrypoint for evaluating the peptide function predictor."""

import argparse

import torch

from ..data import create_dataloaders, get_encoding_dim, load_data
from ..evaluate import evaluate_model, print_metrics
from ..model import MultiModel, get_model
from ..postprocess import LabelPostProcessor, PostProcessConfig


def add_arguments(parser: argparse.ArgumentParser):
    parser.add_argument("--data", type=str, default="data/test.csv", help="Path to data file")
    parser.add_argument(
        "--model-path",
        type=str,
        default="models/finetuned_v10.pt",
        help="Path to trained model",
    )
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument(
        "--split",
        type=str,
        default="test",
        choices=["val", "test"],
        help="Which split to evaluate on: 'val' for validation, 'test' for test (default: test)",
    )
    parser.add_argument("--threshold", type=float, default=0.5, help="Classification threshold")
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


def run(args: argparse.Namespace):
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
        config = PostProcessConfig(core_thresh=args.core_thresh, rare_thresh=args.rare_thresh)
        postprocessor = LabelPostProcessor(config)
        print(f"\nUsing hierarchical postprocessing (core_thresh={args.core_thresh}, rare_thresh={args.rare_thresh})")

    # Evaluate
    y_pred, y_true = evaluate_model(model, eval_loader, device, args.threshold, postprocessor)
    print_metrics(y_true, y_pred)


def main():
    parser = argparse.ArgumentParser(description="Evaluate peptide function predictor")
    add_arguments(parser)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
