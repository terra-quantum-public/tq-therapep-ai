# Copyright (c) 2025 Roman Ellerbrock
# All rights reserved.

"""Peptide statistics and synthetic sequence generation."""

from .generator import (
    GeneratorConfig,
    NegativeSequenceGenerator,
    generate_mixed_negative_set,
    generate_negative_set,
)
from .stats import (
    AAFrequencyStats,
    ClassStatistics,
    DipeptideStats,
    LengthStats,
    PeptideStatistics,
    PositionAAStats,
    PositionDipeptideStats,
    SkipGramStats,
    compute_aa_frequency,
    compute_class_statistics,
    compute_dipeptide_stats,
    compute_length_stats,
    compute_position_aa_stats,
    compute_position_dipeptide_stats,
    compute_skipgram_stats,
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
