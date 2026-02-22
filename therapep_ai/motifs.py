# Copyright (c) 2025 Roman Ellerbrock
# All rights reserved.

"""
Motif-based tokenization and encoding for peptide sequences.

This module discovers common motifs from training data using frequency analysis
and provides a tokenizer that replaces motifs with special tokens, enabling
learned embeddings at the motif level rather than just amino acid level.
"""

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from .data import AMINO_ACIDS, AA_TO_IDX, NUM_AMINO_ACIDS


def find_common_motifs(
    sequences: list[str],
    min_length: int = 4,
    max_length: int = 10,
    min_support: float = 0.01,
    max_motifs: int = 100
) -> dict[str, int]:
    """
    Find common motifs in sequences using frequency analysis.

    Args:
        sequences: List of peptide sequences
        min_length: Minimum motif length
        max_length: Maximum motif length
        min_support: Minimum fraction of sequences containing motif
        max_motifs: Maximum number of motifs to return

    Returns:
        Dict mapping motif string to count, sorted by frequency
    """
    n_seqs = len(sequences)
    min_count = max(2, int(n_seqs * min_support))

    # Count motifs (each motif counted once per sequence)
    motif_counts = defaultdict(int)

    for seq in sequences:
        seen_in_seq = set()
        for length in range(min_length, min(len(seq) + 1, max_length + 1)):
            for i in range(len(seq) - length + 1):
                motif = seq[i:i + length]
                if motif not in seen_in_seq:
                    motif_counts[motif] += 1
                    seen_in_seq.add(motif)

    # Filter by minimum support
    common = {m: c for m, c in motif_counts.items() if c >= min_count}

    # Remove redundant motifs (substring of longer motif with same or similar support)
    # Sort by length descending to check longer motifs first
    sorted_by_length = sorted(common.keys(), key=len, reverse=True)

    filtered = {}
    for motif in sorted_by_length:
        is_redundant = False
        for longer in filtered:
            # If motif is substring of a longer motif with similar support, skip it
            if motif in longer and common[motif] <= common[longer] * 1.2:
                is_redundant = True
                break
        if not is_redundant:
            filtered[motif] = common[motif]

    # Sort by frequency and take top max_motifs
    sorted_motifs = sorted(filtered.items(), key=lambda x: (-x[1], -len(x[0])))
    return dict(sorted_motifs[:max_motifs])


class MotifVocabulary:
    """
    Vocabulary for motif-based tokenization.

    Token IDs:
    - 0-19: Standard amino acids (A, R, N, D, C, Q, E, G, H, I, L, K, M, F, P, S, T, W, Y, V)
    - 20: Padding token
    - 21+: Motif tokens
    """

    PAD_TOKEN_ID = 20
    MOTIF_START_ID = 21

    def __init__(self, motifs: dict[str, int] | None = None):
        """
        Args:
            motifs: Dict mapping motif string to count (from find_common_motifs)
        """
        self.motifs = motifs or {}

        # Sort motifs by length descending for greedy matching
        self._sorted_motifs = sorted(self.motifs.keys(), key=len, reverse=True)

        # Create motif to token ID mapping
        self._motif_to_id = {
            motif: self.MOTIF_START_ID + i
            for i, motif in enumerate(self._sorted_motifs)
        }
        self._id_to_motif = {v: k for k, v in self._motif_to_id.items()}

    @property
    def vocab_size(self) -> int:
        """Total vocabulary size: 20 AAs + 1 PAD + N motifs"""
        return NUM_AMINO_ACIDS + 1 + len(self.motifs)

    @property
    def num_motifs(self) -> int:
        return len(self.motifs)

    def motif_to_id(self, motif: str) -> int | None:
        """Get token ID for a motif, or None if not in vocabulary."""
        return self._motif_to_id.get(motif)

    def id_to_token(self, token_id: int) -> str:
        """Convert token ID back to string (AA or motif)."""
        if token_id < NUM_AMINO_ACIDS:
            return AMINO_ACIDS[token_id]
        elif token_id == self.PAD_TOKEN_ID:
            return "<PAD>"
        else:
            return self._id_to_motif.get(token_id, "<UNK>")

    def tokenize(self, sequence: str) -> list[int]:
        """
        Tokenize a sequence using greedy longest-first matching.

        Args:
            sequence: Peptide sequence string

        Returns:
            List of token IDs
        """
        tokens = []
        i = 0

        while i < len(sequence):
            matched = False

            # Try to match longest motif first
            for motif in self._sorted_motifs:
                if sequence[i:].startswith(motif):
                    tokens.append(self._motif_to_id[motif])
                    i += len(motif)
                    matched = True
                    break

            # Fall back to single amino acid
            if not matched:
                aa = sequence[i]
                if aa in AA_TO_IDX:
                    tokens.append(AA_TO_IDX[aa])
                # Skip unknown characters
                i += 1

        return tokens

    def decode(self, tokens: list[int]) -> str:
        """Convert token IDs back to sequence string."""
        parts = []
        for t in tokens:
            if t == self.PAD_TOKEN_ID:
                break
            parts.append(self.id_to_token(t))
        return ''.join(parts)

    def save(self, path: str | Path):
        """Save vocabulary to JSON file."""
        data = {
            "motifs": self.motifs,
            "version": 1
        }
        with open(path, 'w') as f:
            json.dump(data, f, indent=2)

    @classmethod
    def load(cls, path: str | Path) -> "MotifVocabulary":
        """Load vocabulary from JSON file."""
        with open(path) as f:
            data = json.load(f)
        return cls(motifs=data["motifs"])

    @classmethod
    def from_sequences(
        cls,
        sequences: list[str],
        min_length: int = 4,
        max_length: int = 10,
        min_support: float = 0.01,
        max_motifs: int = 100
    ) -> "MotifVocabulary":
        """Create vocabulary by discovering motifs from sequences."""
        motifs = find_common_motifs(
            sequences,
            min_length=min_length,
            max_length=max_length,
            min_support=min_support,
            max_motifs=max_motifs
        )
        return cls(motifs=motifs)

    def summary(self) -> str:
        """Return a summary of the vocabulary."""
        lines = [
            f"MotifVocabulary: {self.vocab_size} tokens",
            f"  - {NUM_AMINO_ACIDS} amino acids",
            f"  - 1 padding token",
            f"  - {self.num_motifs} motifs",
            "",
            "Top 10 motifs by frequency:"
        ]
        for i, (motif, count) in enumerate(list(self.motifs.items())[:10]):
            lines.append(f"  {i+1}. {motif} (n={count})")
        return '\n'.join(lines)


def encode_sequence_motifs(
    sequence: str,
    vocab: MotifVocabulary,
    max_length: int = 50,
    offset: int = 0
) -> np.ndarray:
    """
    Encode a sequence using motif tokenization.

    Args:
        sequence: Peptide sequence string
        vocab: MotifVocabulary instance
        max_length: Maximum number of tokens (shorter = padded, longer = truncated)
        offset: Starting position for the sequence (for random position augmentation)

    Returns:
        Array of token indices, shape (max_length,), dtype int64
    """
    tokens = vocab.tokenize(sequence)

    # Create output array filled with padding
    result = np.full(max_length, vocab.PAD_TOKEN_ID, dtype=np.int64)

    # Calculate how many tokens we can fit
    available_space = max_length - offset
    n_tokens = min(len(tokens), available_space)

    # Place tokens at offset
    result[offset:offset + n_tokens] = tokens[:n_tokens]

    return result


class MotifDataset(Dataset):
    """PyTorch Dataset using motif-based tokenization."""

    def __init__(
        self,
        sequences: list[str],
        labels: np.ndarray,
        vocab: MotifVocabulary,
        max_length: int = 50,
        random_position: bool = False
    ):
        """
        Args:
            sequences: List of amino acid sequences
            labels: Label array
            vocab: MotifVocabulary for tokenization
            max_length: Maximum sequence length in tokens
            random_position: If True, randomly place sequence at different offsets
        """
        self.sequences = sequences
        self.labels = labels
        self.vocab = vocab
        self.max_length = max_length
        self.random_position = random_position

        # Pre-tokenize all sequences to know their token lengths
        self._tokenized = [vocab.tokenize(seq) for seq in sequences]

    def __len__(self) -> int:
        return len(self.sequences)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        tokens = self._tokenized[idx]

        # Compute random offset for position augmentation
        if self.random_position:
            max_offset = max(0, self.max_length - len(tokens))
            offset = np.random.randint(0, max_offset + 1) if max_offset > 0 else 0
        else:
            offset = 0

        # Create padded token array
        result = np.full(self.max_length, self.vocab.PAD_TOKEN_ID, dtype=np.int64)
        n_tokens = min(len(tokens), self.max_length - offset)
        result[offset:offset + n_tokens] = tokens[:n_tokens]

        label = self.labels[idx]
        return torch.tensor(result), torch.tensor(label)


def create_motif_dataloaders(
    train_df,
    val_df,
    test_df,
    vocab: MotifVocabulary,
    batch_size: int = 64,
    max_length: int = 50,
    num_workers: int = 0,
    random_position: bool = False
):
    """Create DataLoaders using motif-based tokenization."""
    from torch.utils.data import DataLoader

    train_dataset = MotifDataset(
        train_df["Sequence"].tolist(),
        np.stack(train_df["labels"].values),
        vocab,
        max_length,
        random_position=random_position
    )
    val_dataset = MotifDataset(
        val_df["Sequence"].tolist(),
        np.stack(val_df["labels"].values),
        vocab,
        max_length,
        random_position=False
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers
    )

    # Test loader is optional
    test_loader = None
    if test_df is not None:
        test_dataset = MotifDataset(
            test_df["Sequence"].tolist(),
            np.stack(test_df["labels"].values),
            vocab,
            max_length,
            random_position=False
        )
        test_loader = DataLoader(
            test_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers
        )

    return train_loader, val_loader, test_loader
