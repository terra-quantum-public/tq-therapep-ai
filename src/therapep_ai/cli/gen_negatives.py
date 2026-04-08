#!/usr/bin/env python
"""Configurable negative dataset generation.

Generate negative sequences with configurable types and ratios.
Used for ablation studies and dataset experiments.

Usage:
    therapep-ai gen-negatives --types uniform,markov --ratio 2.0 --output data/experiments/test/

Available types: uniform, markov, position_markov, class_frequency, perturbed
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

from .. import PeptideStatistics, generate_mixed_negative_set


VALID_TYPES = ["uniform", "markov", "position_markov", "class_frequency", "perturbed"]


def add_arguments(parser: argparse.ArgumentParser):
    parser.add_argument(
        "--types",
        type=str,
        required=True,
        help=f"Comma-separated list of negative types: {','.join(VALID_TYPES)}"
    )
    parser.add_argument(
        "--ratio",
        type=float,
        default=2.0,
        help="Negative-to-positive ratio (default: 2.0 for 1:2)"
    )
    parser.add_argument(
        "--output",
        type=str,
        required=True,
        help="Output directory for negative_sequences.csv"
    )
    parser.add_argument(
        "--mutation-rate",
        type=float,
        default=0.5,
        help="Mutation rate for perturbed type (default: 0.5)"
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility"
    )
    parser.add_argument(
        "--statistics",
        type=str,
        default="data/peptide_statistics.json",
        help="Path to peptide statistics JSON (default: data/peptide_statistics.json)"
    )
    parser.add_argument(
        "--positive-data",
        type=str,
        default="data/main.xlsx",
        help="Path to positive sequences Excel file (default: data/main.xlsx)"
    )


def run(args: argparse.Namespace):
    # Parse and validate types
    types = [t.strip() for t in args.types.split(",")]
    for t in types:
        if t not in VALID_TYPES:
            print(f"Error: Invalid type '{t}'. Valid types: {VALID_TYPES}")
            sys.exit(1)

    # Create output directory
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "negative_sequences.csv"

    # Load statistics
    print("Loading peptide statistics...")
    stats = PeptideStatistics.load(args.statistics)
    n_positive = stats.cumulative.sample_count
    print(f"  Positive samples: {n_positive}")

    # Load positive sequences for collision checking and perturbation
    print("Loading positive sequences...")
    pos_df = pd.read_excel(args.positive_data)
    pos_df = pos_df[pos_df["Is_natural_peptide"] == True]
    positive_sequences = set(pos_df["Sequence"].values)
    positive_list = list(positive_sequences)
    print(f"  Loaded {len(positive_sequences)} unique positive sequences")

    # Calculate number per type
    total_negatives = int(n_positive * args.ratio)
    n_types = len(types)
    n_per_type = total_negatives // n_types

    print(f"\nGenerating negatives...")
    print(f"  Ratio: 1:{args.ratio}")
    print(f"  Total negatives: ~{n_per_type * n_types}")
    print(f"  Types: {types}")
    for t in types:
        print(f"    {t}: {n_per_type}")

    # Build kwargs for generate_mixed_negative_set
    gen_kwargs = {
        "n_uniform": n_per_type if "uniform" in types else 0,
        "n_markov": n_per_type if "markov" in types else 0,
        "n_position_markov": n_per_type if "position_markov" in types else 0,
        "n_class_frequency": n_per_type if "class_frequency" in types else 0,
        "n_perturbed": n_per_type if "perturbed" in types else 0,
        "output_path": output_path,
        "random_seed": args.seed,
        "min_length": 4,
        "positive_sequences": positive_sequences,
    }

    # Add perturbed-specific args if needed
    if "perturbed" in types:
        gen_kwargs["source_sequences"] = positive_list
        gen_kwargs["mutation_rate"] = args.mutation_rate
        gen_kwargs["min_mutations"] = 3

    # Generate
    df = generate_mixed_negative_set(stats, **gen_kwargs)

    print(f"\nGenerated {len(df)} negatives")
    print("\nSource distribution:")
    print(df["source"].value_counts().to_string())
    print(f"\nLength: min={df['Length'].min()}, max={df['Length'].max()}, mean={df['Length'].mean():.1f}")
    print(f"\nOutput: {output_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Generate negative dataset with configurable types and ratios"
    )
    add_arguments(parser)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
