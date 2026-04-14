# Copyright (c) 2025 Roman Ellerbrock
# All rights reserved.

"""Training logic for peptide function prediction."""

import numpy as np
import torch
from rich.progress import Progress
from sklearn.metrics import f1_score
from torch import nn

__all__ = [
    "train_epoch",
    "validate",
]


def train_epoch(
    model: nn.Module,
    train_loader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    is_multimodel: bool = False,
    progress: Progress = None,
    task_id: int = None,
) -> float:
    """Train for one epoch."""
    model.train()
    total_loss = 0.0

    for i, (sequences, labels) in enumerate(train_loader):
        sequences = sequences.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        if is_multimodel:
            # Use compute_loss for MultiModel to get independent losses per model
            loss = model.compute_loss(sequences, labels, criterion)
        else:
            outputs = model(sequences)
            loss = criterion(outputs, labels)

        # Add L1 regularization if model supports it (e.g., PeptideCNNSparse)
        if hasattr(model, "get_l1_loss"):
            loss = loss + model.get_l1_loss()

        loss.backward()
        optimizer.step()

        total_loss += loss.item()

        if progress and task_id is not None:
            progress.update(task_id, advance=1)

    return total_loss / len(train_loader)


def validate(
    model: nn.Module, val_loader, criterion: nn.Module, device: torch.device
) -> tuple[float, float, float, float]:
    """Validate the model.

    Returns:
        Tuple of (loss, accuracy, micro_f1, macro_f1)
    """
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    all_predictions = []
    all_labels = []

    with torch.no_grad():
        for sequences, labels in val_loader:
            sequences = sequences.to(device)
            labels = labels.to(device)

            outputs = model(sequences)
            loss = criterion(outputs, labels)
            total_loss += loss.item()

            # Calculate accuracy (threshold at 0.5, apply sigmoid first)
            probs = torch.sigmoid(outputs)
            predictions = (probs > 0.5).float()
            correct += (predictions == labels).sum().item()
            total += labels.numel()

            # Collect for F1 computation
            all_predictions.append(predictions.cpu().numpy())
            all_labels.append(labels.cpu().numpy())

    avg_loss = total_loss / len(val_loader)
    accuracy = correct / total

    # Compute F1 scores
    y_pred = np.vstack(all_predictions)
    y_true = np.vstack(all_labels)
    micro_f1 = f1_score(y_true, y_pred, average="micro", zero_division=0)
    macro_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)

    return avg_loss, accuracy, micro_f1, macro_f1
