# Copyright (c) 2025 Roman Ellerbrock
# All rights reserved.

"""Synthetic peptide sequence generation.

This module provides functions for generating synthetic peptide sequences
matching statistical properties of the positive therapeutic dataset. This is
useful for creating negative examples for training classifiers.

Generation modes (organized by Markov order):

0th order (independent AA sampling):
- uniform: Uniform AA sampling (1/20 each) with matched length distribution
- frequency: Global AA frequency sampling P(AA)
- position: Position-specific AA sampling P(AA|position)
- class_shuffle: Shuffle real sequences (preserves exact composition)

1st order (Markov transitions):
- markov: Global Markov chain P(AA₂|AA₁)
- position_markov: Position-dependent Markov P(AA₂|AA₁|position)
- class_markov: Class-dependent Markov P(AA₂|AA₁|class) with hierarchical fallback
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Optional

import numpy as np
import pandas as pd

from ..data import AMINO_ACIDS, CLASS_MARKOV_MIN_SAMPLES, get_markov_fallback_class
from .stats import PeptideStatistics

# Number of function labels (excluding is_therapeutic which is added during combination)
NUM_FUNCTION_LABELS = 48


GenerationMode = Literal[
    "uniform", "frequency", "position", "class_shuffle", "class_frequency",  # 0th order
    "markov", "position_markov", "class_markov",  # 1st order
    "skipgram",  # Skip-gram Markov for dilated convolutions
    "perturbed",  # Hard negatives from mutated positives
]

# Amino acid groups for non-conservative mutations
AA_GROUPS = {
    "cationic": set("KRH"),
    "anionic": set("DE"),
    "hydrophobic": set("LIVAMFWY"),
    "polar": set("STNQ"),
    "special": set("GPC"),
}

# Map each AA to its group
AA_TO_GROUP = {}
for group_name, aas in AA_GROUPS.items():
    for aa in aas:
        AA_TO_GROUP[aa] = group_name


@dataclass
class GeneratorConfig:
    """Configuration for sequence generation."""
    mode: GenerationMode = "frequency"
    n_sequences: int = 10000
    random_seed: int = 42
    min_length: int = 4  # Minimum sequence length (avoids collisions with short peptides)
    class_name: Optional[str] = None  # Use class-specific stats if provided
    source_sequences: Optional[list[str]] = None  # Required for class_shuffle and perturbed modes
    mutation_rate: float = 0.20  # Fraction of AAs to mutate (for perturbed mode)
    min_mutations: int = 3  # Minimum mutations per sequence (for perturbed mode)
    prefer_non_conservative: bool = True  # Prefer mutations that change AA properties
    skipgram_steps: list[int] = None  # Step sizes for skipgram mode (default: [2, 4])


class NegativeSequenceGenerator:
    """Generate synthetic peptide sequences matching statistical properties.

    The generator samples from the empirical distributions of the positive
    dataset to create realistic-looking but presumably non-therapeutic sequences.

    Attributes:
        stats: PeptideStatistics object with computed distributions
        config: GeneratorConfig with generation parameters
    """

    def __init__(
        self,
        stats: PeptideStatistics,
        config: GeneratorConfig,
    ):
        """Initialize the generator.

        Args:
            stats: PeptideStatistics object with computed distributions
            config: GeneratorConfig with generation parameters
        """
        self.stats = stats
        self.config = config
        self._rng = np.random.default_rng(config.random_seed)

        # Select cumulative or per-class stats
        if config.class_name and config.class_name in stats.per_class:
            self._active_stats = stats.per_class[config.class_name]
        else:
            self._active_stats = stats.cumulative

    def generate(self) -> list[str]:
        """Generate sequences based on configured mode.

        Returns:
            List of generated peptide sequences
        """
        if self.config.mode == "uniform":
            return self._generate_uniform()
        elif self.config.mode == "frequency":
            return self._generate_frequency()
        elif self.config.mode == "position":
            return self._generate_position()
        elif self.config.mode == "markov":
            return self._generate_markov()
        elif self.config.mode == "position_markov":
            return self._generate_position_markov()
        elif self.config.mode == "class_shuffle":
            return self._generate_class_shuffle()
        elif self.config.mode == "class_frequency":
            return self._generate_class_frequency()
        elif self.config.mode == "class_markov":
            return self._generate_class_markov()
        elif self.config.mode == "skipgram":
            return self._generate_skipgram()
        elif self.config.mode == "perturbed":
            return self._generate_perturbed()
        else:
            raise ValueError(f"Unknown mode: {self.config.mode}")

    def _sample_length(self) -> int:
        """Sample a sequence length from the empirical distribution.

        Respects min_length constraint by filtering out shorter lengths
        and renormalizing the distribution.

        Returns:
            Sampled length (>= min_length)
        """
        length_stats = self._active_stats.length_stats
        min_len = self.config.min_length

        # Filter lengths to only include those >= min_length
        lengths = []
        counts = []
        for length, count in length_stats.length_counts.items():
            if length >= min_len:
                lengths.append(length)
                counts.append(count)

        if not lengths:
            # Fallback if no lengths meet the minimum
            return min_len

        probs = np.array(counts, dtype=float)
        probs = probs / probs.sum()
        return int(self._rng.choice(lengths, p=probs))

    def _generate_uniform(self) -> list[str]:
        """Generate with uniform AA sampling, matched length distribution.

        Each amino acid has equal probability (1/20 = 5%).

        Returns:
            List of generated sequences
        """
        aa_list = list(AMINO_ACIDS)
        sequences = []

        for _ in range(self.config.n_sequences):
            length = self._sample_length()
            seq = ''.join(self._rng.choice(aa_list, size=length))
            sequences.append(seq)

        return sequences

    def _generate_frequency(self) -> list[str]:
        """Generate with AA sampling matching cumulative frequency.

        Uses the observed amino acid frequencies from the positive dataset.
        This is 1D (position-independent) sampling.

        Returns:
            List of generated sequences
        """
        aa_list = list(AMINO_ACIDS)
        aa_probs = self._active_stats.aa_frequency.frequencies
        sequences = []

        for _ in range(self.config.n_sequences):
            length = self._sample_length()
            indices = self._rng.choice(20, size=length, p=aa_probs)
            seq = ''.join(aa_list[i] for i in indices)
            sequences.append(seq)

        return sequences

    def _generate_position(self) -> list[str]:
        """Generate with position-specific AA sampling.

        Uses P(AA | position) - each position samples independently
        from its observed frequency distribution. This preserves
        positional biases but destroys neighbor correlations.

        Returns:
            List of generated sequences
        """
        aa_list = list(AMINO_ACIDS)
        pos_stats = self._active_stats.position_aa_stats

        if pos_stats is None:
            raise ValueError(
                "Position statistics not available. "
                "Regenerate statistics with compute_class_statistics()."
            )

        freq_matrix = pos_stats.frequency_matrix  # (20, max_pos)
        max_pos = pos_stats.max_positions
        sequences = []

        # Fallback to overall frequency for positions beyond max_pos
        fallback_probs = self._active_stats.aa_frequency.frequencies

        for _ in range(self.config.n_sequences):
            length = self._sample_length()
            seq_indices = []

            for pos in range(length):
                if pos < max_pos:
                    probs = freq_matrix[:, pos]
                    # Handle positions with no data (all zeros)
                    if probs.sum() == 0:
                        probs = fallback_probs
                else:
                    probs = fallback_probs

                aa_idx = self._rng.choice(20, p=probs)
                seq_indices.append(aa_idx)

            seq = ''.join(aa_list[i] for i in seq_indices)
            sequences.append(seq)

        return sequences

    def _generate_markov(self) -> list[str]:
        """Generate using first-order Markov chain on dipeptides.

        Uses the observed transition probabilities P(AA_j | AA_i) and
        start frequencies P(first AA).

        Returns:
            List of generated sequences
        """
        aa_list = list(AMINO_ACIDS)
        dipep_stats = self._active_stats.dipeptide_stats
        start_probs = dipep_stats.start_frequencies
        trans_matrix = dipep_stats.transition_matrix
        sequences = []

        for _ in range(self.config.n_sequences):
            length = self._sample_length()
            if length == 0:
                sequences.append("")
                continue

            # Sample first AA
            first_idx = self._rng.choice(20, p=start_probs)
            seq_indices = [first_idx]

            # Sample subsequent AAs using transition probabilities
            for _ in range(length - 1):
                prev_idx = seq_indices[-1]
                trans_probs = trans_matrix[prev_idx]
                next_idx = self._rng.choice(20, p=trans_probs)
                seq_indices.append(next_idx)

            seq = ''.join(aa_list[i] for i in seq_indices)
            sequences.append(seq)

        return sequences

    def _generate_position_markov(self) -> list[str]:
        """Generate using position-dependent Markov chain.

        Uses P(AA_j | AA_i, position) - a different transition matrix at each
        position in the sequence. This captures both positional biases and
        neighbor correlations simultaneously (3rd order statistic).

        For positions beyond max_positions, falls back to global Markov transitions.

        Returns:
            List of generated sequences
        """
        aa_list = list(AMINO_ACIDS)
        pos_dipep_stats = self._active_stats.position_dipeptide_stats

        if pos_dipep_stats is None:
            raise ValueError(
                "Position-dependent dipeptide statistics not available. "
                "Regenerate statistics with compute_class_statistics()."
            )

        trans_matrices = pos_dipep_stats.transition_matrices  # (max_pos-1, 20, 20)
        start_probs = pos_dipep_stats.start_frequencies
        max_pos = pos_dipep_stats.max_positions

        # Fallback to global Markov for positions beyond max_pos
        fallback_trans = self._active_stats.dipeptide_stats.transition_matrix
        sequences = []

        for _ in range(self.config.n_sequences):
            length = self._sample_length()
            if length == 0:
                sequences.append("")
                continue

            # Sample first AA
            first_idx = self._rng.choice(20, p=start_probs)
            seq_indices = [first_idx]

            # Sample subsequent AAs using position-dependent transition probabilities
            for pos in range(length - 1):
                prev_idx = seq_indices[-1]
                if pos < max_pos - 1:
                    trans_probs = trans_matrices[pos, prev_idx]
                else:
                    trans_probs = fallback_trans[prev_idx]
                next_idx = self._rng.choice(20, p=trans_probs)
                seq_indices.append(next_idx)

            seq = ''.join(aa_list[i] for i in seq_indices)
            sequences.append(seq)

        return sequences

    def _generate_class_shuffle(self) -> list[str]:
        """Generate by shuffling amino acids within real sequences.

        This preserves the exact amino acid composition of each source sequence
        while destroying sequential patterns. Creates very hard negatives that
        match class-specific composition perfectly.

        Requires source_sequences to be set in config.

        Returns:
            List of shuffled sequences
        """
        if self.config.source_sequences is None:
            raise ValueError(
                "class_shuffle mode requires source_sequences in config. "
                "Provide real sequences from the target class."
            )

        source = self.config.source_sequences
        n_source = len(source)
        sequences = []

        for i in range(self.config.n_sequences):
            # Sample a source sequence (with replacement if n_sequences > n_source)
            src_seq = source[i % n_source] if i < n_source else self._rng.choice(source)
            # Shuffle the amino acids
            aa_list = list(src_seq)
            self._rng.shuffle(aa_list)
            sequences.append(''.join(aa_list))

        return sequences

    def _generate_class_frequency(self) -> list[str]:
        """Generate using class-dependent AA frequencies P(AA|class).

        For each sequence:
        1. Sample a class from P(class)
        2. Use that class's AA frequency distribution
        3. Sample each position independently from P(AA|class)

        This is 0th order (no neighbor correlations) but class-specific.

        Returns:
            List of generated sequences
        """
        aa_list = list(AMINO_ACIDS)

        # Build class sampling distribution from per-class sample counts
        if not self.stats.per_class:
            raise ValueError(
                "class_frequency mode requires per-class statistics. "
                "Regenerate statistics with compute_class_statistics()."
            )

        class_names = list(self.stats.per_class.keys())
        class_counts = {name: self.stats.per_class[name].sample_count for name in class_names}
        total_samples = sum(class_counts.values())
        class_probs = np.array([class_counts[c] / total_samples for c in class_names])

        # Fallback to cumulative for global stats
        cumulative_freq = self.stats.cumulative.aa_frequency.frequencies

        sequences = []
        for _ in range(self.config.n_sequences):
            # Sample a class
            class_idx = self._rng.choice(len(class_names), p=class_probs)
            class_name = class_names[class_idx]
            class_stats = self.stats.per_class[class_name]

            # Get AA frequencies for this class
            aa_probs = class_stats.aa_frequency.frequencies

            # Sample length from the target class's distribution
            length_stats = class_stats.length_stats
            min_len = self.config.min_length

            # Filter lengths
            lengths = []
            counts = []
            for length, count in length_stats.length_counts.items():
                if length >= min_len:
                    lengths.append(length)
                    counts.append(count)

            if not lengths:
                length = min_len
            else:
                probs = np.array(counts, dtype=float)
                probs = probs / probs.sum()
                length = int(self._rng.choice(lengths, p=probs))

            # Sample each position independently from P(AA|class)
            indices = self._rng.choice(20, size=length, p=aa_probs)
            seq = ''.join(aa_list[i] for i in indices)
            sequences.append(seq)

        return sequences

    def _generate_class_markov(self) -> list[str]:
        """Generate using class-dependent Markov chains with hierarchical fallback.

        For each sequence:
        1. Sample a class from P(class)
        2. Use hierarchical fallback to find a class with sufficient samples
        3. Generate sequence using that class's Markov chain P(AA₂|AA₁|class)

        This creates negatives that match class-specific dipeptide patterns,
        requiring the model to learn beyond class-dependent Markov statistics.

        Returns:
            List of generated sequences
        """
        aa_list = list(AMINO_ACIDS)

        # Build class sampling distribution from per-class sample counts
        if not self.stats.per_class:
            raise ValueError(
                "class_markov mode requires per-class statistics. "
                "Regenerate statistics with compute_class_statistics()."
            )

        class_names = list(self.stats.per_class.keys())
        class_counts = {name: self.stats.per_class[name].sample_count for name in class_names}
        total_samples = sum(class_counts.values())
        class_probs = np.array([class_counts[c] / total_samples for c in class_names])

        # Precompute fallback mapping for each class
        fallback_map = {}
        for class_name in class_names:
            fallback = get_markov_fallback_class(class_name, class_counts)
            fallback_map[class_name] = fallback

        # Fallback to cumulative for global stats
        cumulative_trans = self.stats.cumulative.dipeptide_stats.transition_matrix
        cumulative_start = self.stats.cumulative.dipeptide_stats.start_frequencies

        sequences = []
        for _ in range(self.config.n_sequences):
            # Sample a class
            class_idx = self._rng.choice(len(class_names), p=class_probs)
            class_name = class_names[class_idx]
            fallback_class = fallback_map[class_name]

            # Get transition matrix and start probs
            if fallback_class == "cumulative":
                trans_matrix = cumulative_trans
                start_probs = cumulative_start
            else:
                class_stats = self.stats.per_class[fallback_class]
                trans_matrix = class_stats.dipeptide_stats.transition_matrix
                start_probs = class_stats.dipeptide_stats.start_frequencies

            # Sample length from the target class's distribution
            class_stats = self.stats.per_class[class_name]
            length_stats = class_stats.length_stats
            min_len = self.config.min_length

            # Filter lengths
            lengths = []
            counts = []
            for length, count in length_stats.length_counts.items():
                if length >= min_len:
                    lengths.append(length)
                    counts.append(count)

            if not lengths:
                length = min_len
            else:
                probs = np.array(counts, dtype=float)
                probs = probs / probs.sum()
                length = int(self._rng.choice(lengths, p=probs))

            if length == 0:
                sequences.append("")
                continue

            # Generate sequence using Markov chain
            first_idx = self._rng.choice(20, p=start_probs)
            seq_indices = [first_idx]

            for _ in range(length - 1):
                prev_idx = seq_indices[-1]
                trans_probs = trans_matrix[prev_idx]
                next_idx = self._rng.choice(20, p=trans_probs)
                seq_indices.append(next_idx)

            seq = ''.join(aa_list[i] for i in seq_indices)
            sequences.append(seq)

        return sequences

    def _generate_skipgram(self) -> list[str]:
        """Generate sequences matching skip-gram statistics for dilated convolutions.

        Uses skip-gram transition matrices P(AA_{i+k}|AA_i) to generate sequences
        that match correlations at distances matching dilated convolution receptive
        fields (e.g., dilation=2, dilation=4).

        Strategy:
        1. Generate "skeleton" at positions 0, step, 2*step, ... using skip-gram stats
        2. Fill intermediate positions using step-1 Markov transitions
        3. Alternate between step sizes for diversity

        Returns:
            List of generated sequences
        """
        aa_list = list(AMINO_ACIDS)
        skipgram_stats = self._active_stats.skipgram_stats

        if skipgram_stats is None:
            raise ValueError(
                "Skip-gram statistics not available. "
                "Regenerate statistics with compute_class_statistics()."
            )

        step_sizes = self.config.skipgram_steps or skipgram_stats.step_sizes
        step1_trans = self._active_stats.dipeptide_stats.transition_matrix
        start_probs = self._active_stats.dipeptide_stats.start_frequencies

        sequences = []
        for seq_idx in range(self.config.n_sequences):
            length = self._sample_length()
            if length == 0:
                sequences.append("")
                continue

            # Alternate between step sizes for diversity
            step = step_sizes[seq_idx % len(step_sizes)]
            skip_trans = skipgram_stats.transition_matrices[step]

            # Initialize sequence
            seq_indices = [None] * length

            # Sample first AA
            seq_indices[0] = self._rng.choice(20, p=start_probs)

            # Generate skeleton at positions 0, step, 2*step, ...
            skeleton_positions = list(range(0, length, step))
            for i in range(1, len(skeleton_positions)):
                prev_pos = skeleton_positions[i - 1]
                curr_pos = skeleton_positions[i]
                prev_idx = seq_indices[prev_pos]
                # Use skip-gram transition
                seq_indices[curr_pos] = self._rng.choice(20, p=skip_trans[prev_idx])

            # Fill intermediate positions using step-1 Markov
            for pos in range(1, length):
                if seq_indices[pos] is None:
                    prev_idx = seq_indices[pos - 1]
                    seq_indices[pos] = self._rng.choice(20, p=step1_trans[prev_idx])

            seq = ''.join(aa_list[i] for i in seq_indices)
            sequences.append(seq)

        return sequences

    def _generate_perturbed(self) -> list[str]:
        """Generate hard negatives by mutating real positive sequences.

        Applies random mutations to real therapeutic peptides. Uses a mutation
        rate of ~20% with a minimum of 3 mutations to ensure the sequence is
        likely non-functional while remaining similar to real peptides.

        Prefers non-conservative mutations (changing AA physicochemical properties)
        to increase the likelihood of disrupting function.

        Requires source_sequences to be set in config.

        Returns:
            List of perturbed sequences
        """
        if self.config.source_sequences is None:
            raise ValueError(
                "perturbed mode requires source_sequences in config. "
                "Provide real sequences to mutate."
            )

        source = self.config.source_sequences
        n_source = len(source)
        aa_list = list(AMINO_ACIDS)
        sequences = []

        for i in range(self.config.n_sequences):
            # Sample a source sequence
            src_seq = source[i % n_source] if i < n_source else self._rng.choice(source)
            seq_list = list(src_seq)
            seq_len = len(seq_list)

            # Calculate number of mutations
            n_mutations = max(
                self.config.min_mutations,
                int(seq_len * self.config.mutation_rate)
            )
            # Don't mutate more than 50% of the sequence
            n_mutations = min(n_mutations, seq_len // 2)

            # Select positions to mutate (without replacement)
            positions = self._rng.choice(seq_len, size=n_mutations, replace=False)

            for pos in positions:
                original_aa = seq_list[pos]
                original_group = AA_TO_GROUP.get(original_aa, "special")

                if self.config.prefer_non_conservative:
                    # Get AAs from different groups
                    other_aas = [
                        aa for aa in aa_list
                        if AA_TO_GROUP.get(aa, "special") != original_group
                    ]
                    if other_aas:
                        seq_list[pos] = self._rng.choice(other_aas)
                    else:
                        # Fallback to any different AA
                        other_aas = [aa for aa in aa_list if aa != original_aa]
                        seq_list[pos] = self._rng.choice(other_aas)
                else:
                    # Random mutation to any other AA
                    other_aas = [aa for aa in aa_list if aa != original_aa]
                    seq_list[pos] = self._rng.choice(other_aas)

            sequences.append(''.join(seq_list))

        return sequences

    def to_dataframe(self, sequences: list[str]) -> pd.DataFrame:
        """Convert generated sequences to DataFrame matching positive set format.

        Args:
            sequences: List of generated sequences

        Returns:
            DataFrame with columns: Sequence, Length, is_therapeutic, source, Label encoding
        """
        return pd.DataFrame({
            "Sequence": sequences,
            "Length": [len(s) for s in sequences],
            "is_therapeutic": False,
            "source": f"synthetic_{self.config.mode}",
            "Label encoding": [str([0] * NUM_FUNCTION_LABELS) for _ in sequences],
        })


def generate_negative_set(
    stats: PeptideStatistics,
    mode: GenerationMode,
    n_sequences: int,
    output_path: Path,
    random_seed: int = 42,
    class_name: Optional[str] = None,
) -> pd.DataFrame:
    """Convenience function to generate and save negative peptide set.

    Args:
        stats: PeptideStatistics object
        mode: Generation mode ("uniform", "frequency", or "markov")
        n_sequences: Number of sequences to generate
        output_path: Path to save the CSV output
        random_seed: Random seed for reproducibility
        class_name: Optional class name to use class-specific statistics

    Returns:
        DataFrame with generated sequences
    """
    config = GeneratorConfig(
        mode=mode,
        n_sequences=n_sequences,
        random_seed=random_seed,
        class_name=class_name,
    )
    generator = NegativeSequenceGenerator(stats, config)
    sequences = generator.generate()
    df = generator.to_dataframe(sequences)

    # Save to CSV
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)

    return df


def generate_mixed_negative_set(
    stats: PeptideStatistics,
    n_uniform: int = 0,
    n_frequency: int = 0,
    n_position: int = 0,
    n_class_shuffle: int = 0,
    n_class_frequency: int = 0,
    n_markov: int = 0,
    n_position_markov: int = 0,
    n_class_markov: int = 0,
    n_skipgram: int = 0,
    n_perturbed: int = 0,
    output_path: Path = None,
    random_seed: int = 42,
    min_length: int = 4,
    positive_sequences: Optional[set[str]] = None,
    source_sequences: Optional[list[str]] = None,
    mutation_rate: float = 0.20,
    min_mutations: int = 3,
    skipgram_steps: list[int] = None,
) -> pd.DataFrame:
    """Generate a mixed negative set using multiple generation modes.

    This creates a diverse negative set by combining sequences from
    different generation strategies organized by Markov order.

    0th order (independent AA sampling):
        n_uniform: Random AA sampling (1/20 each)
        n_frequency: Global AA frequency P(AA)
        n_position: Position-specific P(AA|pos)
        n_class_shuffle: Exact composition via shuffling (requires source_sequences)
        n_class_frequency: Class-dependent AA frequency P(AA|class)

    1st order (Markov transitions):
        n_markov: Global Markov P(AA₂|AA₁)
        n_position_markov: Position-dependent P(AA₂|AA₁|pos)
        n_class_markov: Class-dependent P(AA₂|AA₁|class) with hierarchical fallback
        n_skipgram: Skip-gram Markov for dilated convolutions P(AA_{i+k}|AA_i)

    Hard negatives:
        n_perturbed: Mutated positive sequences (requires source_sequences)

    Args:
        stats: PeptideStatistics object
        n_uniform: Number of uniform-sampled sequences
        n_frequency: Number of frequency-matched sequences
        n_position: Number of position-specific sequences
        n_class_shuffle: Number of shuffled sequences (requires source_sequences)
        n_class_frequency: Number of class-dependent frequency sequences P(AA|class)
        n_markov: Number of Markov-chain sequences
        n_position_markov: Number of position-dependent Markov sequences
        n_class_markov: Number of class-dependent Markov sequences
        n_skipgram: Number of skip-gram Markov sequences (for dilated convolutions)
        n_perturbed: Number of perturbed positive sequences (hard negatives)
        output_path: Path to save the CSV output (optional)
        random_seed: Random seed for reproducibility
        min_length: Minimum sequence length (default: 4)
        positive_sequences: Set of positive sequences to filter out (collision check)
        source_sequences: Real sequences for class_shuffle and perturbed modes
        mutation_rate: Fraction of AAs to mutate in perturbed mode (default: 0.20)
        min_mutations: Minimum mutations per sequence in perturbed mode (default: 3)
        skipgram_steps: Step sizes for skipgram mode (default: [2, 4])

    Returns:
        DataFrame with all generated sequences (collisions removed if positive_sequences provided)
    """
    dfs = []
    seed_offset = 0

    if n_uniform > 0:
        config = GeneratorConfig(
            mode="uniform",
            n_sequences=n_uniform,
            random_seed=random_seed + seed_offset,
            min_length=min_length,
        )
        gen = NegativeSequenceGenerator(stats, config)
        dfs.append(gen.to_dataframe(gen.generate()))
        seed_offset += 1

    if n_frequency > 0:
        config = GeneratorConfig(
            mode="frequency",
            n_sequences=n_frequency,
            random_seed=random_seed + seed_offset,
            min_length=min_length,
        )
        gen = NegativeSequenceGenerator(stats, config)
        dfs.append(gen.to_dataframe(gen.generate()))
        seed_offset += 1

    if n_position > 0:
        config = GeneratorConfig(
            mode="position",
            n_sequences=n_position,
            random_seed=random_seed + seed_offset,
            min_length=min_length,
        )
        gen = NegativeSequenceGenerator(stats, config)
        dfs.append(gen.to_dataframe(gen.generate()))
        seed_offset += 1

    if n_markov > 0:
        config = GeneratorConfig(
            mode="markov",
            n_sequences=n_markov,
            random_seed=random_seed + seed_offset,
            min_length=min_length,
        )
        gen = NegativeSequenceGenerator(stats, config)
        dfs.append(gen.to_dataframe(gen.generate()))
        seed_offset += 1

    if n_position_markov > 0:
        config = GeneratorConfig(
            mode="position_markov",
            n_sequences=n_position_markov,
            random_seed=random_seed + seed_offset,
            min_length=min_length,
        )
        gen = NegativeSequenceGenerator(stats, config)
        dfs.append(gen.to_dataframe(gen.generate()))
        seed_offset += 1

    if n_class_shuffle > 0:
        if source_sequences is None:
            raise ValueError("class_shuffle mode requires source_sequences parameter")
        config = GeneratorConfig(
            mode="class_shuffle",
            n_sequences=n_class_shuffle,
            random_seed=random_seed + seed_offset,
            min_length=min_length,
            source_sequences=source_sequences,
        )
        gen = NegativeSequenceGenerator(stats, config)
        dfs.append(gen.to_dataframe(gen.generate()))
        seed_offset += 1

    if n_class_frequency > 0:
        config = GeneratorConfig(
            mode="class_frequency",
            n_sequences=n_class_frequency,
            random_seed=random_seed + seed_offset,
            min_length=min_length,
        )
        gen = NegativeSequenceGenerator(stats, config)
        dfs.append(gen.to_dataframe(gen.generate()))
        seed_offset += 1

    if n_class_markov > 0:
        config = GeneratorConfig(
            mode="class_markov",
            n_sequences=n_class_markov,
            random_seed=random_seed + seed_offset,
            min_length=min_length,
        )
        gen = NegativeSequenceGenerator(stats, config)
        dfs.append(gen.to_dataframe(gen.generate()))
        seed_offset += 1

    if n_skipgram > 0:
        config = GeneratorConfig(
            mode="skipgram",
            n_sequences=n_skipgram,
            random_seed=random_seed + seed_offset,
            min_length=min_length,
            skipgram_steps=skipgram_steps or [2, 4],
        )
        gen = NegativeSequenceGenerator(stats, config)
        dfs.append(gen.to_dataframe(gen.generate()))
        seed_offset += 1

    if n_perturbed > 0:
        if source_sequences is None:
            raise ValueError("perturbed mode requires source_sequences parameter")
        config = GeneratorConfig(
            mode="perturbed",
            n_sequences=n_perturbed,
            random_seed=random_seed + seed_offset,
            min_length=min_length,
            source_sequences=source_sequences,
            mutation_rate=mutation_rate,
            min_mutations=min_mutations,
        )
        gen = NegativeSequenceGenerator(stats, config)
        dfs.append(gen.to_dataframe(gen.generate()))

    if not dfs:
        raise ValueError("At least one n_* parameter must be > 0")

    df = pd.concat(dfs, ignore_index=True)

    # Filter out collisions with positive sequences
    if positive_sequences is not None:
        n_before = len(df)
        df = df[~df["Sequence"].isin(positive_sequences)]
        n_removed = n_before - len(df)
        if n_removed > 0:
            print(f"Removed {n_removed} sequences that collided with positive set")

    # Shuffle the combined dataset
    df = df.sample(frac=1, random_state=random_seed).reset_index(drop=True)

    # Save to CSV if path provided
    if output_path is not None:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(output_path, index=False)

    return df
