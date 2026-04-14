# Copyright (c) 2025 Roman Ellerbrock
# All rights reserved.

"""Inference logic for predicting peptide functions from sequences."""

import torch

from .data import FUNCTION_LABELS, encode_sequence, encode_sequence_enhanced
from .postprocess import LabelPostProcessor, create_probs_dict

__all__ = [
    "parse_fasta",
    "predict_sequences",
]


def parse_fasta(file_path: str) -> list[tuple[str, str]]:
    """Parse a FASTA file.

    Args:
        file_path: Path to FASTA file

    Returns:
        List of (header, sequence) tuples
    """
    sequences = []
    header = None
    seq_lines = []

    with open(file_path) as f:
        for line in f:
            line = line.strip()
            if line.startswith(">"):
                if header is not None:
                    sequences.append((header, "".join(seq_lines)))
                header = line[1:]
                seq_lines = []
            elif line:
                seq_lines.append(line.upper())

        if header is not None:
            sequences.append((header, "".join(seq_lines)))

    return sequences


def predict_sequences(
    model: torch.nn.Module,
    sequences: list[str],
    device: torch.device,
    threshold: float = 0.5,
    max_length: int = 50,
    postprocessor: LabelPostProcessor = None,
    enhanced: bool = False,
) -> list[tuple[list[str], list[float]]]:
    """Predict functions for sequences.

    Args:
        model: Trained model
        sequences: List of amino acid sequences
        device: Device to run inference on
        threshold: Classification threshold (ignored if postprocessor is provided)
        max_length: Maximum sequence length
        postprocessor: Optional LabelPostProcessor for hierarchical filtering
        enhanced: Whether to use enhanced encoding with physicochemical properties

    Returns:
        List of (predicted_labels, probabilities) for each sequence
    """
    model.eval()
    results = []
    encode_fn = encode_sequence_enhanced if enhanced else encode_sequence

    with torch.no_grad():
        for seq in sequences:
            # Center sequences for optimal performance with models trained using random_position
            encoded = encode_fn(seq, max_length, center=True)
            x = torch.tensor(encoded).unsqueeze(0).to(device)
            logits = model(x).squeeze(0)
            probs = torch.sigmoid(logits).cpu().numpy()

            if postprocessor:
                # Use hierarchical postprocessing
                probs_dict = create_probs_dict(probs)
                labels, label_probs = postprocessor.filter_labels(probs_dict, return_all_probs=True)
                predicted_labels = labels
                predicted_probs = [label_probs[label] for label in labels]
            else:
                # Use simple threshold
                predicted_labels = []
                predicted_probs = []
                for i, (label, prob) in enumerate(zip(FUNCTION_LABELS, probs)):
                    if prob >= threshold:
                        predicted_labels.append(label)
                        predicted_probs.append(float(prob))

            results.append((predicted_labels, predicted_probs))

    return results
