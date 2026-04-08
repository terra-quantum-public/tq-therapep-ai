# Copyright (c) 2025 Roman Ellerbrock
# All rights reserved.

"""Peptide statistics and synthetic sequence generation."""

from .stats import (
    LengthStats,
    AAFrequencyStats,
    DipeptideStats,
    PositionAAStats,
    PositionDipeptideStats,
    SkipGramStats,
    ClassStatistics,
    PeptideStatistics,
    compute_length_stats,
    compute_aa_frequency,
    compute_dipeptide_stats,
    compute_position_aa_stats,
    compute_position_dipeptide_stats,
    compute_skipgram_stats,
    compute_class_statistics,
)

from .generator import (
    GeneratorConfig,
    NegativeSequenceGenerator,
    generate_negative_set,
    generate_mixed_negative_set,
)

__all__ = [
    # Dataclasses
    "LengthStats",
    "AAFrequencyStats",
    "DipeptideStats",
    "PositionAAStats",
    "PositionDipeptideStats",
    "SkipGramStats",
    "ClassStatistics",
    "PeptideStatistics",
    # Statistics functions
    "compute_length_stats",
    "compute_aa_frequency",
    "compute_dipeptide_stats",
    "compute_position_aa_stats",
    "compute_position_dipeptide_stats",
    "compute_skipgram_stats",
    "compute_class_statistics",
    # Generator classes and functions
    "GeneratorConfig",
    "NegativeSequenceGenerator",
    "generate_negative_set",
    "generate_mixed_negative_set",
]
