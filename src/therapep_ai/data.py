# Copyright (c) 2025 Roman Ellerbrock
# All rights reserved.

"""Data loading and preprocessing for peptide sequences."""

import ast
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset

__all__ = [
    "compute_file_hash",
    "get_dataset_info",
    "AMINO_ACIDS",
    "AA_TO_IDX",
    "IDX_TO_AA",
    "NUM_AMINO_ACIDS",
    "MASK_TOKEN_ID",
    "PAD_TOKEN_ID",
    "EOS_TOKEN_ID",
    "DIFFUSION_VOCAB_SIZE",
    "AA_CHARGE",
    "AA_HYDROPHOBICITY",
    "AA_POLARITY",
    "AA_AROMATIC",
    "AA_HBOND_DONOR",
    "AA_HBOND_ACCEPTOR",
    "AA_VOLUME",
    "AA_GLYCINE",
    "AA_PROLINE",
    "AA_CYSTEINE",
    "AA_SIZE_CATEGORY",
    "AA_HELIX_PROPENSITY",
    "AA_SHEET_PROPENSITY",
    "AA_TURN_PROPENSITY",
    "NUM_AA_PROPERTIES",
    "AA_PROPERTY_VECTORS",
    "FUNCTION_LABELS",
    "NUM_LABELS",
    "CLASS_HIERARCHY",
    "LABEL_HIERARCHY",
    "CLASS_MARKOV_MIN_SAMPLES",
    "propagate_hierarchical_labels",
    "get_markov_fallback_class",
    "encode_sequence",
    "encode_sequence_enhanced",
    "get_encoding_dim",
    "sequence_to_tokens",
    "tokens_to_sequence",
    "parse_label_encoding",
    "encode_sequence_tokens",
    "PeptideDataset",
    "load_data",
    "load_split_data",
    "create_dataloaders",
]


def compute_file_hash(file_path: str | Path, algorithm: str = "sha256") -> str:
    """Compute hash of a file for tracking dataset versions.

    Args:
        file_path: Path to the file to hash
        algorithm: Hash algorithm to use ('sha256' or 'md5')

    Returns:
        Hex digest of the file hash, or empty string if file doesn't exist
    """
    path = Path(file_path)
    if not path.exists():
        return ""

    if algorithm == "sha256":
        hasher = hashlib.sha256()
    elif algorithm == "md5":
        hasher = hashlib.md5()
    else:
        raise ValueError(f"Unsupported hash algorithm: {algorithm}")

    # Read file in chunks to handle large files
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            hasher.update(chunk)

    return hasher.hexdigest()


def get_dataset_info(
    data_path: str | Path = None,
    train_path: str | Path = None,
    val_path: str | Path = None,
    test_path: str | Path = None,
) -> dict:
    """Get dataset metadata including paths and hashes.

    Args:
        data_path: Path to combined dataset (if using single file)
        train_path: Path to training data (if using pre-split)
        val_path: Path to validation data (if using pre-split)
        test_path: Path to test data (if using pre-split)

    Returns:
        Dictionary with dataset info including paths and sha256 hashes
    """
    info = {}

    if data_path:
        path = Path(data_path)
        info["combined"] = {
            "path": str(path),
            "name": path.name,
            "hash": compute_file_hash(path),
        }
    else:
        if train_path:
            path = Path(train_path)
            info["train"] = {
                "path": str(path),
                "name": path.name,
                "hash": compute_file_hash(path),
            }
        if val_path:
            path = Path(val_path)
            info["val"] = {
                "path": str(path),
                "name": path.name,
                "hash": compute_file_hash(path),
            }
        if test_path:
            path = Path(test_path)
            info["test"] = {
                "path": str(path),
                "name": path.name,
                "hash": compute_file_hash(path),
            }

    return info


# Standard amino acid alphabet
AMINO_ACIDS = "ARNDCQEGHILKMFPSTWYV"
AA_TO_IDX = {aa: i for i, aa in enumerate(AMINO_ACIDS)}
IDX_TO_AA = {i: aa for i, aa in enumerate(AMINO_ACIDS)}
NUM_AMINO_ACIDS = len(AMINO_ACIDS)

# =============================================================================
# Diffusion Model Constants
# =============================================================================
# Vocabulary: 20 amino acids + [MASK] + [PAD] + [EOS]
MASK_TOKEN_ID = 20  # Absorbing state for D3PM
PAD_TOKEN_ID = 21  # Padding token
EOS_TOKEN_ID = 22  # End of sequence token
DIFFUSION_VOCAB_SIZE = 23

# =============================================================================
# Amino Acid Physicochemical Properties
# =============================================================================

# Charge at pH 7 (+1 for K/R, -1 for D/E, +0.1 for H, 0 else)
AA_CHARGE = {
    "A": 0.0,
    "R": 1.0,
    "N": 0.0,
    "D": -1.0,
    "C": 0.0,
    "Q": 0.0,
    "E": -1.0,
    "G": 0.0,
    "H": 0.1,
    "I": 0.0,
    "L": 0.0,
    "K": 1.0,
    "M": 0.0,
    "F": 0.0,
    "P": 0.0,
    "S": 0.0,
    "T": 0.0,
    "W": 0.0,
    "Y": 0.0,
    "V": 0.0,
}

# Kyte-Doolittle Hydrophobicity scale (range: -4.5 to 4.5)
AA_HYDROPHOBICITY = {
    "A": 1.8,
    "R": -4.5,
    "N": -3.5,
    "D": -3.5,
    "C": 2.5,
    "Q": -3.5,
    "E": -3.5,
    "G": -0.4,
    "H": -3.2,
    "I": 4.5,
    "L": 3.8,
    "K": -3.9,
    "M": 1.9,
    "F": 2.8,
    "P": -1.6,
    "S": -0.8,
    "T": -0.7,
    "W": -0.9,
    "Y": -1.3,
    "V": 4.2,
}

# Polarity (0 = nonpolar, 1 = polar)
AA_POLARITY = {
    "A": 0,
    "R": 1,
    "N": 1,
    "D": 1,
    "C": 0,
    "Q": 1,
    "E": 1,
    "G": 0,
    "H": 1,
    "I": 0,
    "L": 0,
    "K": 1,
    "M": 0,
    "F": 0,
    "P": 0,
    "S": 1,
    "T": 1,
    "W": 0,
    "Y": 1,
    "V": 0,
}

# Aromatic (F, Y, W = 1, else 0)
AA_AROMATIC = {
    "A": 0,
    "R": 0,
    "N": 0,
    "D": 0,
    "C": 0,
    "Q": 0,
    "E": 0,
    "G": 0,
    "H": 0,
    "I": 0,
    "L": 0,
    "K": 0,
    "M": 0,
    "F": 1,
    "P": 0,
    "S": 0,
    "T": 0,
    "W": 1,
    "Y": 1,
    "V": 0,
}

# H-bond donor (has NH or OH that can donate)
AA_HBOND_DONOR = {
    "A": 0,
    "R": 1,
    "N": 1,
    "D": 0,
    "C": 0,
    "Q": 1,
    "E": 0,
    "G": 0,
    "H": 1,
    "I": 0,
    "L": 0,
    "K": 1,
    "M": 0,
    "F": 0,
    "P": 0,
    "S": 1,
    "T": 1,
    "W": 1,
    "Y": 1,
    "V": 0,
}

# H-bond acceptor (has C=O or N that can accept)
AA_HBOND_ACCEPTOR = {
    "A": 0,
    "R": 0,
    "N": 1,
    "D": 1,
    "C": 0,
    "Q": 1,
    "E": 1,
    "G": 0,
    "H": 1,
    "I": 0,
    "L": 0,
    "K": 0,
    "M": 0,
    "F": 0,
    "P": 0,
    "S": 1,
    "T": 1,
    "W": 0,
    "Y": 1,
    "V": 0,
}

# Molecular volume (Å³) - normalized later
AA_VOLUME = {
    "A": 88.6,
    "R": 173.4,
    "N": 114.1,
    "D": 111.1,
    "C": 108.5,
    "Q": 143.8,
    "E": 138.4,
    "G": 60.1,
    "H": 153.2,
    "I": 166.7,
    "L": 166.7,
    "K": 168.6,
    "M": 162.9,
    "F": 189.9,
    "P": 112.7,
    "S": 89.0,
    "T": 116.1,
    "W": 227.8,
    "Y": 193.6,
    "V": 140.0,
}

# Special flags: Glycine (flexibility), Proline (helix breaker), Cysteine (disulfide)
AA_GLYCINE = {aa: (1 if aa == "G" else 0) for aa in AMINO_ACIDS}
AA_PROLINE = {aa: (1 if aa == "P" else 0) for aa in AMINO_ACIDS}
AA_CYSTEINE = {aa: (1 if aa == "C" else 0) for aa in AMINO_ACIDS}

# Size category: 0=small (G,A,S), 0.5=medium, 1=bulky (F,Y,W,R,K)
AA_SIZE_CATEGORY = {
    "A": 0.0,
    "R": 1.0,
    "N": 0.5,
    "D": 0.5,
    "C": 0.3,
    "Q": 0.6,
    "E": 0.6,
    "G": 0.0,
    "H": 0.7,
    "I": 0.7,
    "L": 0.7,
    "K": 1.0,
    "M": 0.7,
    "F": 1.0,
    "P": 0.4,
    "S": 0.0,
    "T": 0.4,
    "W": 1.0,
    "Y": 1.0,
    "V": 0.6,
}

# =============================================================================
# Chou-Fasman Secondary Structure Propensity Scores
# =============================================================================
# From Chou & Fasman (1978). Values >1.0 favor the structure, <1.0 disfavor.
# Range: ~0.37-1.70, normalized to [0,1] in property vectors.

# Helix propensity (Pα)
AA_HELIX_PROPENSITY = {
    "A": 1.42,
    "R": 0.98,
    "N": 0.67,
    "D": 1.01,
    "C": 0.70,
    "Q": 1.11,
    "E": 1.51,
    "G": 0.57,
    "H": 1.00,
    "I": 1.08,
    "L": 1.21,
    "K": 1.16,
    "M": 1.45,
    "F": 1.13,
    "P": 0.57,
    "S": 0.77,
    "T": 0.83,
    "W": 1.08,
    "Y": 0.69,
    "V": 1.06,
}

# Sheet propensity (Pβ)
AA_SHEET_PROPENSITY = {
    "A": 0.83,
    "R": 0.93,
    "N": 0.89,
    "D": 0.54,
    "C": 1.19,
    "Q": 1.10,
    "E": 0.37,
    "G": 0.75,
    "H": 0.87,
    "I": 1.60,
    "L": 1.30,
    "K": 0.74,
    "M": 1.05,
    "F": 1.38,
    "P": 0.55,
    "S": 0.75,
    "T": 1.19,
    "W": 1.37,
    "Y": 1.47,
    "V": 1.70,
}

# Turn propensity (Pt)
AA_TURN_PROPENSITY = {
    "A": 0.66,
    "R": 0.95,
    "N": 1.56,
    "D": 1.46,
    "C": 1.19,
    "Q": 0.98,
    "E": 0.74,
    "G": 1.56,
    "H": 0.95,
    "I": 0.47,
    "L": 0.59,
    "K": 1.01,
    "M": 0.60,
    "F": 0.60,
    "P": 1.52,
    "S": 1.43,
    "T": 0.96,
    "W": 0.96,
    "Y": 1.14,
    "V": 0.50,
}

# Number of property features
NUM_AA_PROPERTIES = 14  # charge, hydrophobicity, polarity, aromatic, hbond_donor,
# hbond_acceptor, volume, glycine, proline, cysteine, size_category,
# helix_propensity, sheet_propensity, turn_propensity


# Pre-computed normalized property vectors for each amino acid
def _compute_aa_property_vectors():
    """Compute normalized property vectors for all amino acids."""
    # Normalization constants
    hydro_min, hydro_max = -4.5, 4.5
    vol_min, vol_max = min(AA_VOLUME.values()), max(AA_VOLUME.values())

    # Chou-Fasman propensity normalization (range ~0.37-1.70)
    helix_min, helix_max = (
        min(AA_HELIX_PROPENSITY.values()),
        max(AA_HELIX_PROPENSITY.values()),
    )
    sheet_min, sheet_max = (
        min(AA_SHEET_PROPENSITY.values()),
        max(AA_SHEET_PROPENSITY.values()),
    )
    turn_min, turn_max = (
        min(AA_TURN_PROPENSITY.values()),
        max(AA_TURN_PROPENSITY.values()),
    )

    vectors = {}
    for aa in AMINO_ACIDS:
        props = [
            AA_CHARGE[aa],  # Already in [-1, 1] range
            (AA_HYDROPHOBICITY[aa] - hydro_min) / (hydro_max - hydro_min),  # Normalize to [0, 1]
            float(AA_POLARITY[aa]),
            float(AA_AROMATIC[aa]),
            float(AA_HBOND_DONOR[aa]),
            float(AA_HBOND_ACCEPTOR[aa]),
            (AA_VOLUME[aa] - vol_min) / (vol_max - vol_min),  # Normalize to [0, 1]
            float(AA_GLYCINE[aa]),
            float(AA_PROLINE[aa]),
            float(AA_CYSTEINE[aa]),
            AA_SIZE_CATEGORY[aa],
            # Chou-Fasman propensities (normalized to [0, 1])
            (AA_HELIX_PROPENSITY[aa] - helix_min) / (helix_max - helix_min),
            (AA_SHEET_PROPENSITY[aa] - sheet_min) / (sheet_max - sheet_min),
            (AA_TURN_PROPENSITY[aa] - turn_min) / (turn_max - turn_min),
        ]
        vectors[aa] = np.array(props, dtype=np.float32)
    return vectors


AA_PROPERTY_VECTORS = _compute_aa_property_vectors()

# Function labels (48 therapeutic categories + 1 binary is_therapeutic label = 49 total)
# IMPORTANT: The first 48 labels must be in alphabetical order to match sklearn's MultiLabelBinarizer
FUNCTION_LABELS = [
    "Analgesic",
    "Angiogenic",
    "Anti-gram+",
    "Anti-gram-",
    "AntiAngiogenesis",
    "AntiBreastcancer",
    "AntiCervicalcancer",
    "AntiColoncancer",
    "AntiHCV",
    "AntiHIV",
    "AntiHSV",
    "AntiLivercancer",
    "AntiLungcancer",
    "AntiMERS-Cov",
    "AntiProstatecancer",
    "AntiSARS",
    "AntiSkincancer",
    "AntiTubercular",
    "Antibacterial",
    "Anticancer",
    "Antifungal",
    "Antihypertensive",
    "Antiinflammatory",
    "Antileishmania",
    "Antimalarial",
    "Antimicrobial",
    "Antioxidant",
    "Antiparasitic",
    "Antiplasmodial",
    "Antitrypanosomic",
    "Antiviral",
    "Blood-brain_barrier_penetrating",
    "Cell_Communication",
    "Cell_penetrating",
    "Drug_delivery",
    "Glucose_metabolism",
    "Growth_Regeneration",
    "Growth_regeneration",  # Note: duplicate with different case in dataset
    "Growth_regulatory",
    "Immunoactive",
    "Lipid_metabolism",
    "Metabolic_regulatory",
    "Neuropeptide",
    "Opioid",
    "Osteogenic",
    "Quorum_sensing",
    "Thrombolytic",
    "Tumor_homing",
    "is_therapeutic",  # Binary label: 1 for therapeutic, 0 for synthetic negatives
]

NUM_LABELS = len(FUNCTION_LABELS)  # 49 labels total

# =============================================================================
# Class Hierarchy for Hierarchical Fallback
# =============================================================================
# Maps child classes to their parent for statistical fallback when sample size
# is too small for reliable estimation. Used for P(AA₂|AA₁|class) computation.

CLASS_HIERARCHY = {
    # Antimicrobial hierarchy
    "Anti-gram+": "Antibacterial",
    "Anti-gram-": "Antibacterial",
    "AntiTubercular": "Antibacterial",
    "Antibacterial": "Antimicrobial",
    "Antifungal": "Antimicrobial",
    "Antiviral": "Antimicrobial",
    "Antiparasitic": "Antimicrobial",
    # Antiviral sub-hierarchy
    "AntiHIV": "Antiviral",
    "AntiHCV": "Antiviral",
    "AntiHSV": "Antiviral",
    "AntiSARS": "Antiviral",
    "AntiMERS-Cov": "Antiviral",
    # Antiparasitic sub-hierarchy
    "Antimalarial": "Antiparasitic",
    "Antileishmania": "Antiparasitic",
    "Antiplasmodial": "Antiparasitic",
    "Antitrypanosomic": "Antiparasitic",
    # Anticancer hierarchy
    "AntiBreastcancer": "Anticancer",
    "AntiCervicalcancer": "Anticancer",
    "AntiColoncancer": "Anticancer",
    "AntiLivercancer": "Anticancer",
    "AntiLungcancer": "Anticancer",
    "AntiProstatecancer": "Anticancer",
    "AntiSkincancer": "Anticancer",
}

# Extended hierarchy including Tumor_homing -> Anticancer
LABEL_HIERARCHY = {
    **CLASS_HIERARCHY,
    "Tumor_homing": "Anticancer",
}

# Minimum sample count for reliable class-specific Markov estimation
# Below this threshold, fall back to parent class statistics
CLASS_MARKOV_MIN_SAMPLES = 1000


def propagate_hierarchical_labels(label_encoding: list[int]) -> list[int]:
    """Propagate child labels to their parent labels.

    For example, if Antibacterial=1, then Antimicrobial should also be 1.
    This ensures hierarchical consistency in the label encoding.

    Args:
        label_encoding: List of 49 binary labels

    Returns:
        Updated label encoding with parent labels propagated
    """
    result = list(label_encoding)  # Make a copy

    # Process each child-parent relationship
    for child, parent in LABEL_HIERARCHY.items():
        if child in FUNCTION_LABELS and parent in FUNCTION_LABELS:
            child_idx = FUNCTION_LABELS.index(child)
            parent_idx = FUNCTION_LABELS.index(parent)

            # If child is active, activate parent
            if result[child_idx] == 1:
                result[parent_idx] = 1

    # Need to run multiple passes for multi-level hierarchy
    # e.g., Anti-gram+ -> Antibacterial -> Antimicrobial
    changed = True
    while changed:
        changed = False
        for child, parent in LABEL_HIERARCHY.items():
            if child in FUNCTION_LABELS and parent in FUNCTION_LABELS:
                child_idx = FUNCTION_LABELS.index(child)
                parent_idx = FUNCTION_LABELS.index(parent)
                if result[child_idx] == 1 and result[parent_idx] == 0:
                    result[parent_idx] = 1
                    changed = True

    return result


def get_markov_fallback_class(class_name: str, class_counts: dict[str, int]) -> str:
    """Get the appropriate class for Markov statistics, using hierarchical fallback.

    If a class has fewer samples than CLASS_MARKOV_MIN_SAMPLES, recursively
    falls back to parent classes until finding one with sufficient data.

    Args:
        class_name: The target class name
        class_counts: Dict mapping class names to sample counts

    Returns:
        The class name to use for Markov statistics (may be parent or "cumulative")
    """
    current = class_name
    while current is not None:
        count = class_counts.get(current, 0)
        if count >= CLASS_MARKOV_MIN_SAMPLES:
            return current
        # Try parent
        current = CLASS_HIERARCHY.get(current)
    # No parent has enough samples, use cumulative (global) statistics
    return "cumulative"


def encode_sequence(
    sequence: str,
    max_length: int = 50,
    offset: int = 0,
    center: bool = False,
    periodic: bool = False,
) -> np.ndarray:
    """One-hot encode a peptide sequence.

    Args:
        sequence: Amino acid sequence string
        max_length: Maximum sequence length (shorter sequences are padded)
        offset: Starting position for the sequence (0 = left-aligned)
        center: If True, center the sequence in the window (overrides offset)
        periodic: If True, wrap sequence around when it exceeds max_length.
                  Offset can be any value [0, max_length) and sequence wraps circularly.

    Returns:
        One-hot encoded array of shape (max_length, NUM_AMINO_ACIDS)
    """
    if center:
        seq_len = min(len(sequence), max_length)
        offset = (max_length - seq_len) // 2

    encoded = np.zeros((max_length, NUM_AMINO_ACIDS), dtype=np.float32)

    if periodic:
        # Periodic/circular placement: sequence wraps around
        seq_len = min(len(sequence), max_length)  # Can't exceed window size
        for i, aa in enumerate(sequence[:seq_len]):
            if aa in AA_TO_IDX:
                pos = (offset + i) % max_length  # Wrap around
                encoded[pos, AA_TO_IDX[aa]] = 1.0
    else:
        # Standard placement: truncate at boundary
        seq_len = min(len(sequence), max_length - offset)
        for i, aa in enumerate(sequence[:seq_len]):
            if aa in AA_TO_IDX:
                encoded[offset + i, AA_TO_IDX[aa]] = 1.0
    return encoded


def encode_sequence_enhanced(
    sequence: str,
    max_length: int = 50,
    offset: int = 0,
    center: bool = False,
    periodic: bool = False,
) -> np.ndarray:
    """Encode a peptide sequence with one-hot + physicochemical properties.

    Concatenates one-hot encoding (20 dim) with amino acid properties (14 dim):
    - Charge at pH 7 (normalized)
    - Hydrophobicity (Kyte-Doolittle, normalized to [0,1])
    - Polarity (binary)
    - Aromatic (binary)
    - H-bond donor (binary)
    - H-bond acceptor (binary)
    - Volume (normalized to [0,1])
    - Glycine flag (structure flexibility)
    - Proline flag (helix breaker)
    - Cysteine flag (disulfide potential)
    - Size category (0=small, 0.5=medium, 1=bulky)
    - Helix propensity (Chou-Fasman, normalized to [0,1])
    - Sheet propensity (Chou-Fasman, normalized to [0,1])
    - Turn propensity (Chou-Fasman, normalized to [0,1])

    Args:
        sequence: Amino acid sequence string
        max_length: Maximum sequence length (shorter sequences are padded)
        offset: Starting position for the sequence (0 = left-aligned)
        center: If True, center the sequence in the window (overrides offset)
        periodic: If True, wrap sequence around when it exceeds max_length.
                  Offset can be any value [0, max_length) and sequence wraps circularly.

    Returns:
        Enhanced encoded array of shape (max_length, NUM_AMINO_ACIDS + NUM_AA_PROPERTIES)
        i.e., (max_length, 34)
    """
    if center:
        seq_len = min(len(sequence), max_length)
        offset = (max_length - seq_len) // 2

    feature_dim = NUM_AMINO_ACIDS + NUM_AA_PROPERTIES
    encoded = np.zeros((max_length, feature_dim), dtype=np.float32)

    if periodic:
        # Periodic/circular placement: sequence wraps around
        seq_len = min(len(sequence), max_length)  # Can't exceed window size
        for i, aa in enumerate(sequence[:seq_len]):
            if aa in AA_TO_IDX:
                pos = (offset + i) % max_length  # Wrap around
                # One-hot encoding (first 20 dimensions)
                encoded[pos, AA_TO_IDX[aa]] = 1.0
                # Property features (next 14 dimensions)
                encoded[pos, NUM_AMINO_ACIDS:] = AA_PROPERTY_VECTORS[aa]
    else:
        # Standard placement: truncate at boundary
        seq_len = min(len(sequence), max_length - offset)
        for i, aa in enumerate(sequence[:seq_len]):
            if aa in AA_TO_IDX:
                # One-hot encoding (first 20 dimensions)
                encoded[offset + i, AA_TO_IDX[aa]] = 1.0
                # Property features (next 14 dimensions)
                encoded[offset + i, NUM_AMINO_ACIDS:] = AA_PROPERTY_VECTORS[aa]

    return encoded


def get_encoding_dim(enhanced: bool = False) -> int:
    """Get the encoding dimension.

    Args:
        enhanced: If True, return dimension for enhanced encoding

    Returns:
        Encoding dimension (20 for basic, 34 for enhanced)
    """
    if enhanced:
        return NUM_AMINO_ACIDS + NUM_AA_PROPERTIES
    return NUM_AMINO_ACIDS


# =============================================================================
# Diffusion Model Helper Functions
# =============================================================================


def sequence_to_tokens(sequence: str, max_length: int = 50) -> list[int]:
    """Convert amino acid sequence to token indices for diffusion model.

    Args:
        sequence: Amino acid sequence string
        max_length: Maximum sequence length including EOS (shorter sequences are padded)

    Returns:
        List of token indices (0-19 for AAs, 22 for EOS, 21 for padding)
    """
    tokens = []
    # Leave room for EOS token
    for aa in sequence[: max_length - 1]:
        if aa in AA_TO_IDX:
            tokens.append(AA_TO_IDX[aa])
    # Add EOS token
    tokens.append(EOS_TOKEN_ID)
    # Pad to max_length
    tokens.extend([PAD_TOKEN_ID] * (max_length - len(tokens)))
    return tokens


def tokens_to_sequence(tokens: list[int]) -> str:
    """Convert token indices back to amino acid sequence.

    Args:
        tokens: List of token indices

    Returns:
        Amino acid sequence string (stops at EOS, excludes MASK and PAD tokens)
    """
    sequence = []
    for t in tokens:
        if t == EOS_TOKEN_ID:
            # Stop at end of sequence
            break
        if 0 <= t < NUM_AMINO_ACIDS:
            sequence.append(IDX_TO_AA[t])
        # Skip MASK (20) and PAD (21) tokens
    return "".join(sequence)


def parse_label_encoding(label_str: str, num_labels: int = None) -> np.ndarray:
    """Parse the label encoding string from the dataset.

    Args:
        label_str: String representation of label list, e.g., "[0, 1, 0, ...]"
        num_labels: Expected number of labels (defaults to NUM_LABELS)

    Returns:
        numpy array of labels
    """
    if num_labels is None:
        num_labels = NUM_LABELS
    try:
        labels = ast.literal_eval(label_str)
        return np.array(labels, dtype=np.float32)
    except (ValueError, SyntaxError):
        return np.zeros(num_labels, dtype=np.float32)


def encode_sequence_tokens(
    sequence: str,
    max_length: int = 50,
    offset: int = 0,
    center: bool = False,
    periodic: bool = False,
) -> np.ndarray:
    """Encode a peptide sequence as token indices for nn.Embedding.

    Args:
        sequence: Amino acid sequence string
        max_length: Maximum sequence length (shorter sequences are zero-padded)
        offset: Starting position for the sequence (0 = left-aligned)
        center: If True, center the sequence in the window (overrides offset)
        periodic: If True, wrap sequence around when it exceeds max_length.
                  Offset can be any value [0, max_length) and sequence wraps circularly.

    Returns:
        Array of token indices, shape (max_length,), dtype int64
        Unknown amino acids map to 0 (same as 'A')
    """
    if center:
        seq_len = min(len(sequence), max_length)
        offset = (max_length - seq_len) // 2

    tokens = np.zeros(max_length, dtype=np.int64)

    if periodic:
        # Periodic/circular placement: sequence wraps around
        seq_len = min(len(sequence), max_length)  # Can't exceed window size
        for i, aa in enumerate(sequence[:seq_len]):
            if aa in AA_TO_IDX:
                pos = (offset + i) % max_length  # Wrap around
                tokens[pos] = AA_TO_IDX[aa]
    else:
        # Standard placement: truncate at boundary
        seq_len = min(len(sequence), max_length - offset)
        for i, aa in enumerate(sequence[:seq_len]):
            if aa in AA_TO_IDX:
                tokens[offset + i] = AA_TO_IDX[aa]
    return tokens


class PeptideDataset(Dataset):
    """PyTorch Dataset for peptide sequences and function labels."""

    def __init__(
        self,
        sequences: list[str],
        labels: np.ndarray,
        max_length: int = 50,
        enhanced: bool = False,
        learned_embedding: bool = False,
        random_position: bool = False,
        center: bool = False,
        periodic: bool = False,
    ):
        """
        Args:
            sequences: List of amino acid sequences
            labels: Label array
            max_length: Maximum sequence length
            enhanced: If True, use enhanced encoding with physicochemical properties
            learned_embedding: If True, return token indices for nn.Embedding
            random_position: If True, randomly place sequence at offset in [0, max_length - len(seq)]
                           This improves position invariance during training.
            center: If True, center sequences in the window for evaluation.
                   Models trained with random_position should use center=True at inference.
            periodic: If True, use periodic/circular placement where sequences wrap around.
                     When combined with random_position, offset can be any value [0, max_length).
                     This should be paired with circular convolutions in the model.
        """
        self.sequences = sequences
        self.labels = labels
        self.max_length = max_length
        self.enhanced = enhanced
        self.learned_embedding = learned_embedding
        self.random_position = random_position
        self.center = center
        self.periodic = periodic

        if learned_embedding:
            self._encode_fn = encode_sequence_tokens
        elif enhanced:
            self._encode_fn = encode_sequence_enhanced
        else:
            self._encode_fn = encode_sequence

    def __len__(self) -> int:
        return len(self.sequences)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        sequence = self.sequences[idx]

        # Compute offset based on positioning mode
        if self.random_position:
            if self.periodic:
                # Periodic: offset can be anywhere in [0, max_length)
                offset = np.random.randint(0, self.max_length)
                encoded_seq = self._encode_fn(sequence, self.max_length, offset, periodic=True)
            else:
                # Non-periodic: offset limited to [0, max_length - len(seq)]
                max_offset = max(0, self.max_length - len(sequence))
                offset = np.random.randint(0, max_offset + 1) if max_offset > 0 else 0
                encoded_seq = self._encode_fn(sequence, self.max_length, offset)
        elif self.center:
            # Center positioning for evaluation (best for models trained with random_position)
            encoded_seq = self._encode_fn(sequence, self.max_length, center=True)
        else:
            # Left-aligned (offset=0) - legacy behavior
            encoded_seq = self._encode_fn(sequence, self.max_length, 0)
        label = self.labels[idx]
        return torch.tensor(encoded_seq), torch.tensor(label)


def load_data(
    data_path: str | Path = "data/train.csv",
    test_size: float = 0.1,
    val_size: float = 0.1,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load and split the peptide dataset.

    Args:
        data_path: Path to CSV data file (default: data/combined_dataset.csv)
        test_size: Fraction for test set
        val_size: Fraction for validation set (from remaining after test split)
        random_state: Random seed for reproducibility

    Returns:
        Tuple of (train_df, val_df, test_df)
    """
    data_path = Path(data_path)

    # Load CSV dataset
    df = pd.read_csv(data_path)
    df = df.dropna(subset=["Sequence"])

    # Parse labels
    df["labels"] = df["Label encoding"].apply(parse_label_encoding)

    # Split into train/test
    train_val_df, test_df = train_test_split(df, test_size=test_size, random_state=random_state)

    # Split train into train/val
    val_fraction = val_size / (1 - test_size)
    train_df, val_df = train_test_split(train_val_df, test_size=val_fraction, random_state=random_state)

    return train_df, val_df, test_df


def load_split_data(
    train_path: str | Path,
    val_path: str | Path,
    test_path: str | Path = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame | None]:
    """Load pre-split data from separate files.

    Args:
        train_path: Path to training CSV
        val_path: Path to validation CSV
        test_path: Path to test CSV (optional)

    Returns:
        Tuple of (train_df, val_df, test_df) where test_df may be None
    """

    def load_and_parse(path: str | Path) -> pd.DataFrame:
        df = pd.read_csv(path)
        df = df.dropna(subset=["Sequence"])
        df["labels"] = df["Label encoding"].apply(parse_label_encoding)
        return df

    train_df = load_and_parse(train_path)
    val_df = load_and_parse(val_path)
    test_df = load_and_parse(test_path) if test_path else None

    return train_df, val_df, test_df


def create_dataloaders(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame | None = None,
    batch_size: int = 64,
    max_length: int = 50,
    num_workers: int = 0,
    enhanced: bool = False,
    learned_embedding: bool = False,
    random_position: bool = False,
    periodic: bool = False,
) -> tuple[DataLoader, DataLoader, DataLoader | None]:
    """Create PyTorch DataLoaders from dataframes.

    Args:
        train_df: Training dataframe
        val_df: Validation dataframe
        test_df: Test dataframe (optional, can be None)
        batch_size: Batch size for training
        max_length: Maximum sequence length
        num_workers: Number of workers for data loading
        enhanced: If True, use enhanced encoding with physicochemical properties
        learned_embedding: If True, return token indices for nn.Embedding
        random_position: If True, randomly place sequences at different offsets during
                        training. This improves position invariance. Validation and test
                        sets use center positioning when random_position is enabled.
        periodic: If True, use periodic/circular placement where sequences can wrap around.
                 When combined with random_position, offset can be any value [0, max_length).
                 Should be paired with circular convolutions in the model.

    Returns:
        Tuple of (train_loader, val_loader, test_loader) where test_loader may be None
    """
    # When random_position is used for training, use center for eval (best expected position)
    eval_center = random_position and not periodic  # Don't center for periodic (use offset=0)

    train_dataset = PeptideDataset(
        train_df["Sequence"].tolist(),
        np.stack(train_df["labels"].values),
        max_length,
        enhanced=enhanced,
        learned_embedding=learned_embedding,
        random_position=random_position,  # Only training gets random positioning
        periodic=periodic,
    )
    val_dataset = PeptideDataset(
        val_df["Sequence"].tolist(),
        np.stack(val_df["labels"].values),
        max_length,
        enhanced=enhanced,
        learned_embedding=learned_embedding,
        random_position=False,
        center=eval_center,  # Center sequences for models trained with random_position (non-periodic)
    )

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    # Test loader is optional
    test_loader = None
    if test_df is not None:
        test_dataset = PeptideDataset(
            test_df["Sequence"].tolist(),
            np.stack(test_df["labels"].values),
            max_length,
            enhanced=enhanced,
            learned_embedding=learned_embedding,
            random_position=False,
            center=eval_center,  # Center sequences for models trained with random_position
        )
        test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    return train_loader, val_loader, test_loader
