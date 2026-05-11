# Copyright (c) 2025 Roman Ellerbrock
# All rights reserved.

"""Top-level CLI dispatcher for the therapep-ai command."""

import argparse

from .download import add_arguments as add_download_args
from .download import run as run_download
from .evaluate import add_arguments as add_evaluate_args
from .evaluate import run as run_evaluate
from .gen_negatives import (
    add_arguments as add_gen_negatives_args,
)
from .gen_negatives import (
    run as run_gen_negatives,
)
from .predict import add_arguments as add_predict_args
from .predict import run as run_predict
from .train import add_arguments as add_train_args
from .train import run as run_train

_COMMANDS = {
    "download": (add_download_args, run_download),
    "predict": (add_predict_args, run_predict),
    "train": (add_train_args, run_train),
    "evaluate": (add_evaluate_args, run_evaluate),
    "gen-negatives": (add_gen_negatives_args, run_gen_negatives),
}


def main():
    parser = argparse.ArgumentParser(
        prog="therapep-ai",
        description="TheraPep-AI: therapeutic peptide function prediction",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("download", help="Download required model and data files from GitHub releases")
    subparsers.add_parser("predict", help="Predict peptide functions from a FASTA file")
    subparsers.add_parser("train", help="Train a peptide function predictor")
    subparsers.add_parser("evaluate", help="Evaluate a trained model")
    subparsers.add_parser("gen-negatives", help="Generate negative training sequences")

    for name, (add_args, _) in _COMMANDS.items():
        add_args(subparsers._name_parser_map[name])

    args = parser.parse_args()
    _, run = _COMMANDS[args.command]
    run(args)


if __name__ == "__main__":
    main()
