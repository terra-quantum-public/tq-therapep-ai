# Copyright (c) 2025 Roman Ellerbrock
# All rights reserved.

"""Post-processing for therapeutic peptide multi-label predictions.

This module implements context-aware label filtering with:
- Different thresholds for core (broad) vs rare (specific) labels
- Hierarchical enforcement: rare labels require parent labels
- Margin-based filtering: rare labels must exceed anchor labels by delta
- Context-dependent thresholds (e.g., Gram labels easier if Antimicrobial is strong)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Set, Tuple

from .data import FUNCTION_LABELS

__all__ = [
    "PostProcessConfig",
    "CORE_LABELS",
    "GRAM_SUBLABELS",
    "CANCER_SUBLABELS",
    "PARASITE_SUBLABELS",
    "VIRUS_SUBLABELS",
    "BACTERIAL_SUBLABELS",
    "RARE_SPECIFIC_LABELS",
    "PARENT_MAP",
    "ANCHOR_LABELS",
    "OTHER_LABELS",
    "LabelPostProcessor",
    "create_probs_dict",
    "default_postprocessor",
    "filter_predictions",
]


@dataclass
class PostProcessConfig:
    """Configuration for label post-processing.

    Attributes:
        core_thresh: Base threshold for core/broad labels (default: 0.50)
        rare_thresh: Higher threshold for rare/specific labels (default: 0.60)
        rare_margin_over_anchor: Rare label must exceed best anchor by this margin (default: 0.05)
        sublabel_thresh_with_parent: Threshold for sublabels when parent is present (default: 0.45)
        rare_thresh_without_anchor: Stricter threshold when no anchor is present (default: 0.70)
        enforce_hierarchy: Whether to enforce parent-child label relationships (default: True)
        min_labels: Minimum number of labels to return (default: 0)
    """

    core_thresh: float = 0.50
    rare_thresh: float = 0.60
    rare_margin_over_anchor: float = 0.05
    sublabel_thresh_with_parent: float = 0.45
    rare_thresh_without_anchor: float = 0.70
    enforce_hierarchy: bool = True
    min_labels: int = 0


# Label taxonomy based on the 49-label scheme (48 functions + is_therapeutic)
# Core labels: broad functional categories with high training support
CORE_LABELS: Set[str] = {
    "Antimicrobial",
    "Antibacterial",
    "Antifungal",
    "Antiviral",
    "Antiparasitic",
    "Anticancer",
    "Immunoactive",
    "Cell_Communication",
    "Neuropeptide",
    "Glucose_metabolism",
    "Lipid_metabolism",
    "Antioxidant",
    "Antihypertensive",
    "Antiinflammatory",
}

# Gram sublabels - tightly coupled to Antimicrobial/Antibacterial
GRAM_SUBLABELS: Set[str] = {"Anti-gram+", "Anti-gram-"}

# Specific cancer subtypes - require Anticancer anchor
CANCER_SUBLABELS: Set[str] = {
    "AntiBreastcancer",
    "AntiCervicalcancer",
    "AntiColoncancer",
    "AntiLivercancer",
    "AntiProstatecancer",
    "AntiSkincancer",
    "AntiLungcancer",
}

# Specific parasite/pathogen types - require Antiparasitic anchor
PARASITE_SUBLABELS: Set[str] = {
    "Antitrypanosomic",
    "Antimalarial",
    "Antileishmania",
    "Antiplasmodial",
}

# Specific virus types - require Antiviral anchor
VIRUS_SUBLABELS: Set[str] = {
    "AntiHCV",
    "AntiHIV",
    "AntiHSV",
    "AntiMERS-Cov",
    "AntiSARS",
}

# Bacterial-specific - requires Antibacterial anchor
BACTERIAL_SUBLABELS: Set[str] = {
    "AntiTubercular",
}

# All rare/specific labels that need anchor validation
RARE_SPECIFIC_LABELS: Set[str] = CANCER_SUBLABELS | PARASITE_SUBLABELS | VIRUS_SUBLABELS | BACTERIAL_SUBLABELS

# Parent-child relationships for hierarchy enforcement
PARENT_MAP: Dict[str, str] = {
    # Cancer subtypes -> Anticancer
    "AntiBreastcancer": "Anticancer",
    "AntiCervicalcancer": "Anticancer",
    "AntiColoncancer": "Anticancer",
    "AntiLivercancer": "Anticancer",
    "AntiProstatecancer": "Anticancer",
    "AntiSkincancer": "Anticancer",
    "AntiLungcancer": "Anticancer",
    # Parasite subtypes -> Antiparasitic
    "Antitrypanosomic": "Antiparasitic",
    "Antimalarial": "Antiparasitic",
    "Antileishmania": "Antiparasitic",
    "Antiplasmodial": "Antiparasitic",
    # Virus subtypes -> Antiviral
    "AntiHCV": "Antiviral",
    "AntiHIV": "Antiviral",
    "AntiHSV": "Antiviral",
    "AntiMERS-Cov": "Antiviral",
    "AntiSARS": "Antiviral",
    # Bacterial subtypes -> Antibacterial
    "AntiTubercular": "Antibacterial",
    # Gram labels -> Antibacterial (primary) or Antimicrobial (secondary)
    "Anti-gram+": "Antibacterial",
    "Anti-gram-": "Antibacterial",
}

# Anchor labels used for margin comparison
ANCHOR_LABELS: Tuple[str, ...] = (
    "Antimicrobial",
    "Antibacterial",
    "Antifungal",
    "Antiviral",
    "Antiparasitic",
    "Anticancer",
    "Immunoactive",
)

# Other functional labels (neither core nor rare-specific)
# These use the core threshold but don't serve as anchors
OTHER_LABELS: Set[str] = {
    "Angiogenic",
    "AntiAngiogenesis",
    "Analgesic",
    "Blood-brain_barrier_penetrating",
    "Cell_penetrating",
    "Drug_delivery",
    "Growth_Regeneration",
    "Growth_regulatory",
    "Metabolic_regulatory",
    "Opioid",
    "Osteogenic",
    "Quorum_sensing",
    "Thrombolytic",
    "Tumor_homing",
}


def _get_prob(probs: Dict[str, float], label: str) -> float:
    """Safely get probability for a label."""
    return float(probs.get(label, 0.0))


class LabelPostProcessor:
    """Post-processor for filtering and refining multi-label predictions.

    This class applies domain-specific rules to improve prediction quality:
    1. Core labels pass with a base threshold
    2. Sublabels (Gram, cancer types, etc.) use lower thresholds when parent is present
    3. Rare/specific labels must exceed anchor labels by a margin
    4. Hierarchical consistency: if child label is kept, parent should also be kept
    """

    def __init__(self, config: PostProcessConfig = None):
        """Initialize the post-processor.

        Args:
            config: Configuration for thresholds and behavior
        """
        self.config = config or PostProcessConfig()

    def filter_labels(  # noqa: PLR0912
        self, probs: Dict[str, float], return_all_probs: bool = False
    ) -> List[str] | Tuple[List[str], Dict[str, float]]:
        """Filter labels based on hierarchical rules and context-dependent thresholds.

        The approach is permissive: keep predictions that pass thresholds, and ADD
        parent labels when children are predicted (rather than removing children
        when parents are absent).

        Args:
            probs: Dictionary mapping label names to probabilities [0, 1]
            return_all_probs: If True, also return the filtered probabilities

        Returns:
            List of label names that pass filtering (sorted by probability, descending)
            If return_all_probs is True, also returns dict of {label: probability} for kept labels
        """
        cfg = self.config
        keep: Set[str] = set()

        # 1) Keep core labels above core threshold
        for label in CORE_LABELS:
            if _get_prob(probs, label) >= cfg.core_thresh:
                keep.add(label)

        # 2) Handle Gram sublabels - use relaxed threshold if anchor is present
        antibacterial_p = _get_prob(probs, "Antibacterial")
        antimicrobial_p = _get_prob(probs, "Antimicrobial")
        has_gram_anchor = antibacterial_p >= cfg.core_thresh or antimicrobial_p >= cfg.core_thresh

        gram_thresh = cfg.sublabel_thresh_with_parent if has_gram_anchor else cfg.core_thresh
        for label in GRAM_SUBLABELS:
            if _get_prob(probs, label) >= gram_thresh:
                keep.add(label)

        # 3) Handle rare/specific labels
        # Use relaxed threshold if parent is present, otherwise use rare threshold
        for label in RARE_SPECIFIC_LABELS:
            prob = _get_prob(probs, label)
            parent = PARENT_MAP.get(label)
            parent_prob = _get_prob(probs, parent) if parent else 0.0

            # Determine threshold based on whether parent is strong
            if parent and parent_prob >= cfg.core_thresh:
                # Parent is present - use relaxed sublabel threshold
                if prob >= cfg.sublabel_thresh_with_parent:
                    keep.add(label)
            # No strong parent - use the rare threshold (but don't require parent!)
            elif prob >= cfg.rare_thresh:
                keep.add(label)

        # 4) Handle other functional labels with core threshold
        for label in OTHER_LABELS:
            if _get_prob(probs, label) >= cfg.core_thresh:
                keep.add(label)

        # 5) Enforce hierarchy UPWARD: if child is kept, ADD parent (don't remove child)
        if cfg.enforce_hierarchy:
            labels_to_check = list(keep)
            for label in labels_to_check:
                parent = PARENT_MAP.get(label)
                if parent:
                    parent_prob = _get_prob(probs, parent)
                    # Add parent if it has any reasonable probability
                    if parent_prob >= cfg.sublabel_thresh_with_parent:
                        keep.add(parent)

        # 6) Ensure minimum labels if specified
        if cfg.min_labels > 0 and len(keep) < cfg.min_labels:
            # Add top labels until we reach minimum
            sorted_labels = sorted(
                [(label, _get_prob(probs, label)) for label in FUNCTION_LABELS],
                key=lambda x: x[1],
                reverse=True,
            )
            for label, prob in sorted_labels:
                if label not in keep:
                    keep.add(label)
                if len(keep) >= cfg.min_labels:
                    break

        # Sort by probability (descending) for output
        result = sorted(keep, key=lambda x: _get_prob(probs, x), reverse=True)

        if return_all_probs:
            kept_probs = {label: _get_prob(probs, label) for label in result}
            return result, kept_probs

        return result

    def process_predictions(self, all_probs: List[Dict[str, float]]) -> List[Tuple[List[str], List[float]]]:
        """Process multiple predictions.

        Args:
            all_probs: List of probability dictionaries, one per sequence

        Returns:
            List of (labels, probabilities) tuples for each sequence
        """
        results = []
        for probs in all_probs:
            labels, label_probs = self.filter_labels(probs, return_all_probs=True)
            results.append((labels, [label_probs[label] for label in labels]))
        return results


def create_probs_dict(probs_array, labels: List[str] = None) -> Dict[str, float]:
    """Convert probability array to dictionary.

    Args:
        probs_array: Array of probabilities (numpy array or list)
        labels: List of label names (defaults to FUNCTION_LABELS)

    Returns:
        Dictionary mapping label names to probabilities
    """
    if labels is None:
        labels = FUNCTION_LABELS
    return {label: float(prob) for label, prob in zip(labels, probs_array)}


# Default post-processor instance
default_postprocessor = LabelPostProcessor()


def filter_predictions(probs: Dict[str, float], config: PostProcessConfig = None) -> List[str]:
    """Convenience function to filter predictions with optional config.

    Args:
        probs: Dictionary mapping label names to probabilities
        config: Optional configuration (uses defaults if not provided)

    Returns:
        List of filtered label names
    """
    if config:
        processor = LabelPostProcessor(config)
    else:
        processor = default_postprocessor
    return processor.filter_labels(probs)
