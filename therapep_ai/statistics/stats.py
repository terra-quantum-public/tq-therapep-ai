# Copyright (c) 2025 Roman Ellerbrock
# All rights reserved.

"""Peptide sequence statistics computation.

This module provides dataclasses and functions for computing statistical
properties of peptide datasets, including:
- Length distribution
- Amino acid frequency
- Dipeptide (bigram) transition probabilities
"""

from dataclasses import dataclass, field
from pathlib import Path
import json
from datetime import datetime

import numpy as np
import pandas as pd
from collections import Counter

from ..data import AMINO_ACIDS, FUNCTION_LABELS, AA_TO_IDX

# Constants
NUM_AMINO_ACIDS = len(AMINO_ACIDS)
LAPLACE_PSEUDOCOUNT = 1.0  # For smoothing dipeptide probabilities


@dataclass
class LengthStats:
    """Statistics about sequence length distribution."""
    min_length: int
    max_length: int
    mean_length: float
    median_length: float
    std_length: float
    length_counts: dict[int, int]  # Raw counts per length

    def to_dict(self) -> dict:
        return {
            "min_length": self.min_length,
            "max_length": self.max_length,
            "mean_length": self.mean_length,
            "median_length": self.median_length,
            "std_length": self.std_length,
            "length_counts": {str(k): v for k, v in self.length_counts.items()},
        }

    @classmethod
    def from_dict(cls, d: dict) -> "LengthStats":
        return cls(
            min_length=d["min_length"],
            max_length=d["max_length"],
            mean_length=d["mean_length"],
            median_length=d["median_length"],
            std_length=d["std_length"],
            length_counts={int(k): v for k, v in d["length_counts"].items()},
        )


@dataclass
class AAFrequencyStats:
    """Amino acid frequency statistics."""
    frequencies: np.ndarray  # Shape (20,) - normalized frequencies
    counts: np.ndarray       # Shape (20,) - raw counts
    total_count: int         # Total amino acids counted

    def to_dict(self) -> dict:
        return {
            "frequencies": self.frequencies.tolist(),
            "counts": self.counts.tolist(),
            "total_count": self.total_count,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "AAFrequencyStats":
        return cls(
            frequencies=np.array(d["frequencies"]),
            counts=np.array(d["counts"]),
            total_count=d["total_count"],
        )


@dataclass
class DipeptideStats:
    """Dipeptide (bigram) transition statistics."""
    transition_matrix: np.ndarray  # Shape (20, 20) - P(AA_j | AA_i)
    raw_counts: np.ndarray         # Shape (20, 20) - raw bigram counts
    total_transitions: int
    start_frequencies: np.ndarray  # Shape (20,) - P(first AA)
    start_counts: np.ndarray       # Shape (20,) - counts of first AA

    def to_dict(self) -> dict:
        return {
            "transition_matrix": self.transition_matrix.tolist(),
            "raw_counts": self.raw_counts.tolist(),
            "total_transitions": self.total_transitions,
            "start_frequencies": self.start_frequencies.tolist(),
            "start_counts": self.start_counts.tolist(),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "DipeptideStats":
        return cls(
            transition_matrix=np.array(d["transition_matrix"]),
            raw_counts=np.array(d["raw_counts"]),
            total_transitions=d["total_transitions"],
            start_frequencies=np.array(d["start_frequencies"]),
            start_counts=np.array(d["start_counts"]),
        )


@dataclass
class PositionAAStats:
    """Position-specific amino acid frequency statistics."""
    frequency_matrix: np.ndarray   # Shape (20, max_pos) - P(AA | position)
    raw_counts: np.ndarray         # Shape (20, max_pos) - raw counts
    counts_per_position: np.ndarray  # Shape (max_pos,) - total AAs at each position
    max_positions: int

    def to_dict(self) -> dict:
        return {
            "frequency_matrix": self.frequency_matrix.tolist(),
            "raw_counts": self.raw_counts.tolist(),
            "counts_per_position": self.counts_per_position.tolist(),
            "max_positions": self.max_positions,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "PositionAAStats":
        return cls(
            frequency_matrix=np.array(d["frequency_matrix"]),
            raw_counts=np.array(d["raw_counts"]),
            counts_per_position=np.array(d["counts_per_position"]),
            max_positions=d["max_positions"],
        )


@dataclass
class PositionDipeptideStats:
    """Position-dependent dipeptide (bigram) transition statistics.

    This captures P(AA_j | AA_i, position=p) - the probability of transitioning
    from amino acid i to amino acid j at a specific position in the sequence.
    This is a 3rd order statistic combining both position and Markov effects.
    """
    transition_matrices: np.ndarray  # Shape (max_pos-1, 20, 20) - P(AA_j | AA_i, pos)
    raw_counts: np.ndarray           # Shape (max_pos-1, 20, 20) - raw counts
    start_frequencies: np.ndarray    # Shape (20,) - P(first AA)
    start_counts: np.ndarray         # Shape (20,) - counts of first AA
    max_positions: int
    total_transitions: int

    def to_dict(self) -> dict:
        return {
            "transition_matrices": self.transition_matrices.tolist(),
            "raw_counts": self.raw_counts.tolist(),
            "start_frequencies": self.start_frequencies.tolist(),
            "start_counts": self.start_counts.tolist(),
            "max_positions": self.max_positions,
            "total_transitions": self.total_transitions,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "PositionDipeptideStats":
        return cls(
            transition_matrices=np.array(d["transition_matrices"]),
            raw_counts=np.array(d["raw_counts"]),
            start_frequencies=np.array(d["start_frequencies"]),
            start_counts=np.array(d["start_counts"]),
            max_positions=d["max_positions"],
            total_transitions=d["total_transitions"],
        )


@dataclass
class SkipGramStats:
    """Skip-gram transition statistics for multiple step sizes.

    Captures P(AA_{i+k} | AA_i) for various skip distances k.
    This is useful for matching dilated convolution receptive fields.

    For example, with dilations [2, 4]:
    - step=2: P(AA_{i+2} | AA_i) matches dilation=2
    - step=4: P(AA_{i+4} | AA_i) matches dilation=4
    """
    step_sizes: list[int]  # e.g., [2, 4]
    transition_matrices: dict[int, np.ndarray]  # step -> (20, 20) transition matrix
    raw_counts: dict[int, np.ndarray]  # step -> (20, 20) raw counts
    total_transitions: dict[int, int]  # step -> total count

    def to_dict(self) -> dict:
        return {
            "step_sizes": self.step_sizes,
            "transition_matrices": {str(k): v.tolist() for k, v in self.transition_matrices.items()},
            "raw_counts": {str(k): v.tolist() for k, v in self.raw_counts.items()},
            "total_transitions": {str(k): v for k, v in self.total_transitions.items()},
        }

    @classmethod
    def from_dict(cls, d: dict) -> "SkipGramStats":
        return cls(
            step_sizes=d["step_sizes"],
            transition_matrices={int(k): np.array(v) for k, v in d["transition_matrices"].items()},
            raw_counts={int(k): np.array(v) for k, v in d["raw_counts"].items()},
            total_transitions={int(k): v for k, v in d["total_transitions"].items()},
        )


@dataclass
class ClassStatistics:
    """Statistics for a single function class or cumulative."""
    label: str
    sample_count: int
    length_stats: LengthStats
    aa_frequency: AAFrequencyStats
    dipeptide_stats: DipeptideStats
    position_aa_stats: PositionAAStats = None  # Optional for backward compatibility
    position_dipeptide_stats: PositionDipeptideStats = None  # Position-dependent Markov
    skipgram_stats: SkipGramStats = None  # Skip-gram statistics for dilated convolutions

    def to_dict(self) -> dict:
        d = {
            "label": self.label,
            "sample_count": self.sample_count,
            "length_stats": self.length_stats.to_dict(),
            "aa_frequency": self.aa_frequency.to_dict(),
            "dipeptide_stats": self.dipeptide_stats.to_dict(),
        }
        if self.position_aa_stats is not None:
            d["position_aa_stats"] = self.position_aa_stats.to_dict()
        if self.position_dipeptide_stats is not None:
            d["position_dipeptide_stats"] = self.position_dipeptide_stats.to_dict()
        if self.skipgram_stats is not None:
            d["skipgram_stats"] = self.skipgram_stats.to_dict()
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "ClassStatistics":
        position_aa_stats = None
        if "position_aa_stats" in d:
            position_aa_stats = PositionAAStats.from_dict(d["position_aa_stats"])
        position_dipeptide_stats = None
        if "position_dipeptide_stats" in d:
            position_dipeptide_stats = PositionDipeptideStats.from_dict(d["position_dipeptide_stats"])
        skipgram_stats = None
        if "skipgram_stats" in d:
            skipgram_stats = SkipGramStats.from_dict(d["skipgram_stats"])
        return cls(
            label=d["label"],
            sample_count=d["sample_count"],
            length_stats=LengthStats.from_dict(d["length_stats"]),
            aa_frequency=AAFrequencyStats.from_dict(d["aa_frequency"]),
            dipeptide_stats=DipeptideStats.from_dict(d["dipeptide_stats"]),
            position_aa_stats=position_aa_stats,
            position_dipeptide_stats=position_dipeptide_stats,
            skipgram_stats=skipgram_stats,
        )


@dataclass
class PeptideStatistics:
    """Complete statistics for the peptide dataset."""
    cumulative: ClassStatistics
    per_class: dict[str, ClassStatistics]
    generated_at: str = field(default_factory=lambda: datetime.now().isoformat())
    dataset_path: str = ""
    version: str = "1.0"

    def to_dict(self) -> dict:
        return {
            "version": self.version,
            "generated_at": self.generated_at,
            "dataset_path": self.dataset_path,
            "total_sequences": self.cumulative.sample_count,
            "cumulative": self.cumulative.to_dict(),
            "per_class": {k: v.to_dict() for k, v in self.per_class.items()},
        }

    @classmethod
    def from_dict(cls, d: dict) -> "PeptideStatistics":
        return cls(
            cumulative=ClassStatistics.from_dict(d["cumulative"]),
            per_class={k: ClassStatistics.from_dict(v) for k, v in d["per_class"].items()},
            generated_at=d.get("generated_at", ""),
            dataset_path=d.get("dataset_path", ""),
            version=d.get("version", "1.0"),
        )

    def save(self, path: str | Path) -> None:
        """Save statistics to JSON file."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def load(cls, path: str | Path) -> "PeptideStatistics":
        """Load statistics from JSON file."""
        with open(path) as f:
            return cls.from_dict(json.load(f))

    @classmethod
    def from_dataframe(
        cls,
        df: pd.DataFrame,
        sequence_col: str = "Sequence",
        compute_per_class: bool = True,
        dataset_path: str = "",
    ) -> "PeptideStatistics":
        """Compute statistics from a DataFrame.

        Args:
            df: DataFrame with sequences and labels
            sequence_col: Column name for sequences
            compute_per_class: Whether to compute per-class statistics
            dataset_path: Path to source dataset (for metadata)

        Returns:
            PeptideStatistics object with computed statistics
        """
        sequences = df[sequence_col].tolist()

        # Compute cumulative statistics
        cumulative = compute_class_statistics(sequences, label="all")

        # Compute per-class statistics
        per_class = {}
        if compute_per_class:
            # Check if labels column exists
            if "labels" in df.columns:
                labels_array = np.stack(df["labels"].values)
                num_labels = labels_array.shape[1]
                # Use min of actual labels in data and FUNCTION_LABELS
                num_to_check = min(num_labels, len(FUNCTION_LABELS))
                for i in range(num_to_check):
                    label = FUNCTION_LABELS[i] if i < len(FUNCTION_LABELS) else f"label_{i}"
                    mask = labels_array[:, i] == 1
                    if mask.sum() > 0:
                        class_sequences = df.loc[mask, sequence_col].tolist()
                        per_class[label] = compute_class_statistics(
                            class_sequences, label=label
                        )

        return cls(
            cumulative=cumulative,
            per_class=per_class,
            dataset_path=dataset_path,
        )


def compute_length_stats(sequences: list[str]) -> LengthStats:
    """Compute length distribution statistics.

    Args:
        sequences: List of peptide sequences

    Returns:
        LengthStats object with distribution statistics
    """
    lengths = [len(s) for s in sequences]
    length_counts = dict(Counter(lengths))

    return LengthStats(
        min_length=min(lengths) if lengths else 0,
        max_length=max(lengths) if lengths else 0,
        mean_length=float(np.mean(lengths)) if lengths else 0.0,
        median_length=float(np.median(lengths)) if lengths else 0.0,
        std_length=float(np.std(lengths)) if lengths else 0.0,
        length_counts=length_counts,
    )


def compute_aa_frequency(sequences: list[str]) -> AAFrequencyStats:
    """Compute single amino acid frequency.

    Args:
        sequences: List of peptide sequences

    Returns:
        AAFrequencyStats object with frequency data
    """
    counts = np.zeros(NUM_AMINO_ACIDS, dtype=np.int64)

    for seq in sequences:
        for aa in seq:
            if aa in AA_TO_IDX:
                counts[AA_TO_IDX[aa]] += 1

    total_count = int(counts.sum())
    frequencies = counts / total_count if total_count > 0 else counts.astype(float)

    return AAFrequencyStats(
        frequencies=frequencies,
        counts=counts,
        total_count=total_count,
    )


def compute_dipeptide_stats(
    sequences: list[str],
    smoothing: float = LAPLACE_PSEUDOCOUNT,
) -> DipeptideStats:
    """Compute dipeptide transition probabilities.

    Uses Laplace smoothing to handle unseen transitions.

    Args:
        sequences: List of peptide sequences
        smoothing: Pseudocount for Laplace smoothing (default: 1.0)

    Returns:
        DipeptideStats object with transition matrix
    """
    raw_counts = np.zeros((NUM_AMINO_ACIDS, NUM_AMINO_ACIDS), dtype=np.int64)
    start_counts = np.zeros(NUM_AMINO_ACIDS, dtype=np.int64)

    for seq in sequences:
        if len(seq) == 0:
            continue

        # Count first amino acid
        first_aa = seq[0]
        if first_aa in AA_TO_IDX:
            start_counts[AA_TO_IDX[first_aa]] += 1

        # Count transitions
        for i in range(len(seq) - 1):
            aa1, aa2 = seq[i], seq[i + 1]
            if aa1 in AA_TO_IDX and aa2 in AA_TO_IDX:
                raw_counts[AA_TO_IDX[aa1], AA_TO_IDX[aa2]] += 1

    total_transitions = int(raw_counts.sum())

    # Apply Laplace smoothing and compute transition probabilities
    smoothed_counts = raw_counts.astype(float) + smoothing
    row_sums = smoothed_counts.sum(axis=1, keepdims=True)
    transition_matrix = smoothed_counts / row_sums

    # Compute start frequencies (with smoothing)
    smoothed_starts = start_counts.astype(float) + smoothing
    start_frequencies = smoothed_starts / smoothed_starts.sum()

    return DipeptideStats(
        transition_matrix=transition_matrix,
        raw_counts=raw_counts,
        total_transitions=total_transitions,
        start_frequencies=start_frequencies,
        start_counts=start_counts,
    )


def compute_position_aa_stats(
    sequences: list[str],
    max_positions: int = 50,
) -> PositionAAStats:
    """Compute position-specific amino acid frequencies.

    Args:
        sequences: List of peptide sequences
        max_positions: Maximum number of positions to track

    Returns:
        PositionAAStats object with position-specific frequencies
    """
    raw_counts = np.zeros((NUM_AMINO_ACIDS, max_positions), dtype=np.int64)

    for seq in sequences:
        for pos, aa in enumerate(seq[:max_positions]):
            if aa in AA_TO_IDX:
                raw_counts[AA_TO_IDX[aa], pos] += 1

    counts_per_position = raw_counts.sum(axis=0)

    # Normalize each column (position) to get P(AA | position)
    # Use small epsilon to avoid division by zero
    col_sums = counts_per_position.copy().astype(float)
    col_sums[col_sums == 0] = 1  # Avoid division by zero
    frequency_matrix = raw_counts.astype(float) / col_sums[np.newaxis, :]

    return PositionAAStats(
        frequency_matrix=frequency_matrix,
        raw_counts=raw_counts,
        counts_per_position=counts_per_position,
        max_positions=max_positions,
    )


def compute_position_dipeptide_stats(
    sequences: list[str],
    max_positions: int = 50,
    smoothing: float = LAPLACE_PSEUDOCOUNT,
) -> PositionDipeptideStats:
    """Compute position-dependent dipeptide transition probabilities.

    This captures P(AA_j | AA_i, position=p) - the probability of transitioning
    from amino acid i to amino acid j at position p in the sequence. This is a
    3rd order statistic that combines positional and Markov effects.

    Args:
        sequences: List of peptide sequences
        max_positions: Maximum number of positions to track
        smoothing: Pseudocount for Laplace smoothing (default: 1.0)

    Returns:
        PositionDipeptideStats object with position-dependent transition matrices
    """
    # Shape: (max_positions-1, 20, 20) - transition at each position
    raw_counts = np.zeros((max_positions - 1, NUM_AMINO_ACIDS, NUM_AMINO_ACIDS), dtype=np.int64)
    start_counts = np.zeros(NUM_AMINO_ACIDS, dtype=np.int64)

    for seq in sequences:
        if len(seq) == 0:
            continue

        # Count first amino acid
        first_aa = seq[0]
        if first_aa in AA_TO_IDX:
            start_counts[AA_TO_IDX[first_aa]] += 1

        # Count position-dependent transitions
        for pos in range(min(len(seq) - 1, max_positions - 1)):
            aa1, aa2 = seq[pos], seq[pos + 1]
            if aa1 in AA_TO_IDX and aa2 in AA_TO_IDX:
                raw_counts[pos, AA_TO_IDX[aa1], AA_TO_IDX[aa2]] += 1

    total_transitions = int(raw_counts.sum())

    # Apply Laplace smoothing and compute transition probabilities for each position
    transition_matrices = np.zeros((max_positions - 1, NUM_AMINO_ACIDS, NUM_AMINO_ACIDS))
    for pos in range(max_positions - 1):
        smoothed_counts = raw_counts[pos].astype(float) + smoothing
        row_sums = smoothed_counts.sum(axis=1, keepdims=True)
        transition_matrices[pos] = smoothed_counts / row_sums

    # Compute start frequencies (with smoothing)
    smoothed_starts = start_counts.astype(float) + smoothing
    start_frequencies = smoothed_starts / smoothed_starts.sum()

    return PositionDipeptideStats(
        transition_matrices=transition_matrices,
        raw_counts=raw_counts,
        start_frequencies=start_frequencies,
        start_counts=start_counts,
        max_positions=max_positions,
        total_transitions=total_transitions,
    )


def compute_skipgram_stats(
    sequences: list[str],
    step_sizes: list[int] = [2, 4],
    smoothing: float = LAPLACE_PSEUDOCOUNT,
) -> SkipGramStats:
    """Compute skip-gram transition probabilities for multiple step sizes.

    Computes P(AA_{i+k} | AA_i) for each step size k. This captures correlations
    at distances matching dilated convolution receptive fields.

    Args:
        sequences: List of peptide sequences
        step_sizes: List of step sizes to compute (default: [2, 4] for dilations)
        smoothing: Pseudocount for Laplace smoothing (default: 1.0)

    Returns:
        SkipGramStats object with transition matrices for each step size
    """
    transition_matrices = {}
    raw_counts_dict = {}
    total_transitions = {}

    for step in step_sizes:
        raw_counts = np.zeros((NUM_AMINO_ACIDS, NUM_AMINO_ACIDS), dtype=np.int64)

        for seq in sequences:
            # Count transitions at distance 'step'
            for i in range(len(seq) - step):
                aa1, aa2 = seq[i], seq[i + step]
                if aa1 in AA_TO_IDX and aa2 in AA_TO_IDX:
                    raw_counts[AA_TO_IDX[aa1], AA_TO_IDX[aa2]] += 1

        total = int(raw_counts.sum())
        total_transitions[step] = total

        # Apply Laplace smoothing and compute transition probabilities
        smoothed_counts = raw_counts.astype(float) + smoothing
        row_sums = smoothed_counts.sum(axis=1, keepdims=True)
        transition_matrix = smoothed_counts / row_sums

        transition_matrices[step] = transition_matrix
        raw_counts_dict[step] = raw_counts

    return SkipGramStats(
        step_sizes=step_sizes,
        transition_matrices=transition_matrices,
        raw_counts=raw_counts_dict,
        total_transitions=total_transitions,
    )


def compute_class_statistics(
    sequences: list[str],
    label: str,
    max_positions: int = 50,
    skipgram_steps: list[int] = [2, 4],
) -> ClassStatistics:
    """Compute all statistics for a set of sequences.

    Args:
        sequences: List of peptide sequences
        label: Label for this class (or "all" for cumulative)
        max_positions: Maximum positions for position-specific stats
        skipgram_steps: Step sizes for skip-gram statistics (default: [2, 4])

    Returns:
        ClassStatistics object with all computed statistics
    """
    return ClassStatistics(
        label=label,
        sample_count=len(sequences),
        length_stats=compute_length_stats(sequences),
        aa_frequency=compute_aa_frequency(sequences),
        dipeptide_stats=compute_dipeptide_stats(sequences),
        position_aa_stats=compute_position_aa_stats(sequences, max_positions),
        position_dipeptide_stats=compute_position_dipeptide_stats(sequences, max_positions),
        skipgram_stats=compute_skipgram_stats(sequences, skipgram_steps),
    )
