# Copyright (c) 2025 Roman Ellerbrock
# All rights reserved.

"""Neural network models for peptide function prediction."""

import math

import torch
import torch.nn.functional as F
from torch import nn

from .data import NUM_AMINO_ACIDS, NUM_LABELS

__all__ = [
    "PeptideCNN",
    "PeptideCNNSparse",
    "PeptideCNNStreams",
    "SqueezeExcitation",
    "PeptideCNNSequential",
    "PeptideCNNDilated",
    "PeptideCNN2D",
    "PeptideCNN2DPairwise",
    "PeptideCNNAttention",
    "PeptideMLP",
    "PeptideTransformerEncoder",
    "PeptideTransformer",
    "TPpredLECopy",
    "PeptideResNet",
    "get_model",
    "MultiModel",
    "LabelEmbeddingHead",
    "LabelEmbeddingCNN",
    "LabelEmbeddingWrapper",
]


class PeptideCNN(nn.Module):
    """1D CNN for peptide sequence classification.

    Architecture:
        - Multiple 1D conv layers with different kernel sizes to capture motifs
        - Global max pooling
        - Fully connected layers with dropout
        - Sigmoid output for multi-label classification
    """

    def __init__(
        self,
        num_labels: int = NUM_LABELS,
        embedding_dim: int = 64,
        num_filters: int = 128,
        num_filters2: int = None,
        kernel_sizes: tuple[int, ...] = (3, 5, 7),
        fc_dims: tuple[int, ...] = (256, 128),
        dropout: float = 0.3,
        max_length: int = 50,
        input_dim: int = None,
        learned_embedding: bool = False,
        pooling: str = "max",
        vocab_size: int = None,
        circular_padding: bool = False,
    ):
        super().__init__()

        self.num_labels = num_labels
        self.max_length = max_length
        self.learned_embedding = learned_embedding
        self.pooling = pooling  # "max", "mean", or "max+mean"
        self.circular_padding = circular_padding  # Use circular/periodic padding for convolutions
        # Default to NUM_AMINO_ACIDS for backward compatibility
        self.input_dim = input_dim if input_dim is not None else NUM_AMINO_ACIDS
        # Vocabulary size for learned embedding (defaults to NUM_AMINO_ACIDS)
        self.vocab_size = vocab_size if vocab_size is not None else NUM_AMINO_ACIDS
        # Layer 2 filters default to same as layer 1 for backward compatibility
        self.num_filters = num_filters
        self.num_filters2 = num_filters2 if num_filters2 is not None else num_filters
        self.kernel_sizes = kernel_sizes

        # Padding mode for convolutions
        padding_mode = "circular" if circular_padding else "zeros"

        # Embedding layer: either learned per-AA/motif or linear projection
        if learned_embedding:
            self.embedding = nn.Embedding(self.vocab_size, embedding_dim, padding_idx=None)
        else:
            self.embedding = nn.Linear(self.input_dim, embedding_dim)

        # First conv layer: multiple kernels with different sizes (motif detectors)
        self.convs1 = nn.ModuleList(
            [
                nn.Conv1d(
                    embedding_dim,
                    num_filters,
                    kernel_size=k,
                    padding=k // 2,
                    padding_mode=padding_mode,
                )
                for k in kernel_sizes
            ]
        )
        self.batch_norms1 = nn.ModuleList([nn.BatchNorm1d(num_filters) for _ in kernel_sizes])

        # Second conv layer: operates on concatenated first layer output (motif combiners)
        conv1_out_dim = num_filters * len(kernel_sizes)
        self.convs2 = nn.ModuleList(
            [
                nn.Conv1d(
                    conv1_out_dim,
                    self.num_filters2,
                    kernel_size=k,
                    padding=k // 2,
                    padding_mode=padding_mode,
                )
                for k in kernel_sizes
            ]
        )
        self.batch_norms2 = nn.ModuleList([nn.BatchNorm1d(self.num_filters2) for _ in kernel_sizes])

        # Fully connected layers (configurable)
        # FC input doubles if using max+mean pooling
        fc_input_dim = self.num_filters2 * len(kernel_sizes)
        if pooling == "max+mean":
            fc_input_dim *= 2
        fc_layers = []
        in_dim = fc_input_dim
        for fc_dim in fc_dims:
            fc_layers.append(nn.Linear(in_dim, fc_dim))
            fc_layers.append(nn.ReLU())
            fc_layers.append(nn.Dropout(dropout))
            in_dim = fc_dim
        fc_layers.append(nn.Linear(in_dim, num_labels))
        self.fc = nn.Sequential(*fc_layers)

        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            x: Input tensor. Shape depends on embedding type:
               - learned_embedding=True: (batch, seq_len) LongTensor of token indices
               - learned_embedding=False: (batch, seq_len, input_dim) FloatTensor

        Returns:
            Output tensor of shape (batch, num_labels) with raw logits
        """
        # Embed: (batch, seq_len, embedding_dim)
        x = self.embedding(x)

        # Transpose for conv1d: (batch, embedding_dim, seq_len)
        x = x.transpose(1, 2)

        # First conv layer: apply convolutions with different kernel sizes
        conv1_outputs = []
        for conv, bn in zip(self.convs1, self.batch_norms1):
            h = conv(x)
            h = bn(h)
            h = F.relu(h)
            conv1_outputs.append(h)

        # Concatenate first layer outputs: (batch, num_filters * num_kernels, seq_len)
        x = torch.cat(conv1_outputs, dim=1)
        x = self.dropout(x)

        # Second conv layer: apply convolutions on concatenated features
        conv2_outputs = []
        for conv, bn in zip(self.convs2, self.batch_norms2):
            h = conv(x)
            h = bn(h)
            h = F.relu(h)
            # Global pooling over sequence dimension
            if self.pooling == "max":
                h = F.adaptive_max_pool1d(h, 1).squeeze(-1)
            elif self.pooling == "mean":
                h = F.adaptive_avg_pool1d(h, 1).squeeze(-1)
            elif self.pooling == "max+mean":
                h_max = F.adaptive_max_pool1d(h, 1).squeeze(-1)
                h_mean = F.adaptive_avg_pool1d(h, 1).squeeze(-1)
                h = torch.cat([h_max, h_mean], dim=1)
            conv2_outputs.append(h)

        # Concatenate second layer outputs
        x = torch.cat(conv2_outputs, dim=1)
        x = self.dropout(x)

        # Fully connected layers
        x = self.fc(x)

        return x  # raw logits, apply sigmoid externally


class PeptideCNNSparse(PeptideCNN):
    """PeptideCNN with L1 regularization on activations for sparse, interpretable neurons.

    Adds L1 penalty on post-ReLU activations to encourage sparse firing patterns.
    This helps with visualization by making individual neurons more specialized.

    Also supports input masking (cutout) to encourage learning redundant features.

    Usage:
        model = PeptideCNNSparse(l1_lambda=1e-4, l1_target='activations')
        ...
        loss = criterion(outputs, labels) + model.get_l1_loss()

    Args:
        l1_lambda: L1 regularization strength (default: 1e-4)
        l1_target: What to regularize - 'activations' (neuron outputs) or 'weights'
        input_mask_prob: Probability of applying input masking (default: 0.0 = disabled)
        input_mask_size: Size of contiguous regions to mask (default: 2)
        input_mask_count: Number of regions to mask per sequence (default: 3)
        **kwargs: All PeptideCNN arguments
    """

    def __init__(
        self,
        l1_lambda: float = 1e-4,
        l1_target: str = "activations",
        input_mask_prob: float = 0.0,
        input_mask_size: int = 2,
        input_mask_count: int = 3,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.l1_lambda = l1_lambda
        self.l1_target = l1_target
        self.input_mask_prob = input_mask_prob
        self.input_mask_size = input_mask_size
        self.input_mask_count = input_mask_count
        self._activations = []  # Store activations during forward pass

    def _apply_input_mask(self, x: torch.Tensor) -> torch.Tensor:
        """Apply contiguous masking to input during training.

        Args:
            x: Input tensor of shape (batch, seq_len, input_dim)

        Returns:
            Masked tensor with contiguous regions set to zero
        """
        if not self.training or self.input_mask_prob <= 0:
            return x

        batch_size, seq_len, input_dim = x.shape
        x = x.clone()  # Don't modify input in-place

        for b in range(batch_size):
            if torch.rand(1).item() < self.input_mask_prob:
                # Mask multiple contiguous regions
                for _ in range(self.input_mask_count):
                    # Random start position
                    max_start = seq_len - self.input_mask_size
                    if max_start > 0:
                        start = torch.randint(0, max_start, (1,)).item()
                        end = start + self.input_mask_size
                        x[b, start:end, :] = 0.0

        return x

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass with activation tracking and optional input masking."""
        self._activations = []  # Reset

        # Apply input masking during training (before embedding)
        if self.input_mask_prob > 0 and self.training:
            x = self._apply_input_mask(x)

        # Embed: (batch, seq_len, embedding_dim)
        x = self.embedding(x)

        # Transpose for conv1d: (batch, embedding_dim, seq_len)
        x = x.transpose(1, 2)

        # First conv layer: apply convolutions with different kernel sizes
        conv1_outputs = []
        for conv, bn in zip(self.convs1, self.batch_norms1):
            h = conv(x)
            h = bn(h)
            h = F.relu(h)
            self._activations.append(h)  # Track post-ReLU activations
            conv1_outputs.append(h)

        # Concatenate first layer outputs: (batch, num_filters * num_kernels, seq_len)
        x = torch.cat(conv1_outputs, dim=1)
        x = self.dropout(x)

        # Second conv layer: apply convolutions on concatenated features
        conv2_outputs = []
        for conv, bn in zip(self.convs2, self.batch_norms2):
            h = conv(x)
            h = bn(h)
            h = F.relu(h)
            self._activations.append(h)  # Track post-ReLU activations
            # Global pooling over sequence dimension
            if self.pooling == "max":
                h = F.adaptive_max_pool1d(h, 1).squeeze(-1)
            elif self.pooling == "mean":
                h = F.adaptive_avg_pool1d(h, 1).squeeze(-1)
            elif self.pooling == "max+mean":
                h_max = F.adaptive_max_pool1d(h, 1).squeeze(-1)
                h_mean = F.adaptive_avg_pool1d(h, 1).squeeze(-1)
                h = torch.cat([h_max, h_mean], dim=1)
            conv2_outputs.append(h)

        # Concatenate second layer outputs
        x = torch.cat(conv2_outputs, dim=1)
        self._activations.append(x)  # FC input activations
        x = self.dropout(x)

        # Fully connected layers (track FC activations)
        for i, layer in enumerate(self.fc):
            x = layer(x)
            if isinstance(layer, nn.ReLU):
                self._activations.append(x)

        return x  # raw logits

    def get_l1_loss(self) -> torch.Tensor:
        """Compute L1 regularization loss.

        Returns:
            Scalar tensor with L1 penalty (already scaled by l1_lambda)
        """
        if self.l1_target == "activations":
            if not self._activations:
                return torch.tensor(0.0, device=next(self.parameters()).device)
            # L1 on all tracked activations (mean over batch, sum over neurons)
            l1_loss = sum(act.abs().mean() for act in self._activations)
            return self.l1_lambda * l1_loss

        elif self.l1_target == "weights":
            # L1 on conv and linear weights
            l1_loss = torch.tensor(0.0, device=next(self.parameters()).device)
            for module in self.modules():
                if isinstance(module, (nn.Conv1d, nn.Linear)):
                    l1_loss = l1_loss + module.weight.abs().sum()
            return self.l1_lambda * l1_loss

        else:
            raise ValueError(f"Unknown l1_target: {self.l1_target}")

    def get_activation_sparsity(self) -> dict:
        """Get sparsity statistics for activations (fraction of zeros/near-zeros).

        Returns:
            Dict with sparsity stats per layer
        """
        stats = {}
        threshold = 1e-3  # Consider values below this as "zero"
        for i, act in enumerate(self._activations):
            sparsity = (act.abs() < threshold).float().mean().item()
            stats[f"layer_{i}"] = {
                "sparsity": sparsity,
                "mean_activation": act.abs().mean().item(),
                "max_activation": act.abs().max().item(),
            }
        return stats


class PeptideCNNStreams(nn.Module):
    """Multi-stream CNN with cross-kernel pooling.

    Each kernel size has its own independent stream through both layers:
        - Stream k=3: Conv1D(k=3) → BN → ReLU → Conv1D(k=3) → BN → ReLU → (128 × seq)
        - Stream k=5: Conv1D(k=5) → BN → ReLU → Conv1D(k=5) → BN → ReLU → (128 × seq)
        - ...
        - Stack → (n_kernels, 128, seq)
        - Transpose → (128, n_kernels, seq)
        - GlobalMax per kernel → (128, n_kernels)
        - Flatten → 512

    Cross-kernel pooling: filter positions are aligned across kernels before pooling,
    so filter[i] from k=3 is grouped with filter[i] from k=5, etc.
    """

    def __init__(
        self,
        num_labels: int = NUM_LABELS,
        embedding_dim: int = 64,
        num_filters: int = 128,
        kernel_sizes: tuple[int, ...] = (3, 5, 7, 9),
        fc_dims: tuple[int, ...] = (256, 128),
        dropout: float = 0.3,
        max_length: int = 50,
        input_dim: int = None,
        learned_embedding: bool = False,
        vocab_size: int = None,
        **kwargs,
    ):
        super().__init__()

        self.num_labels = num_labels
        self.max_length = max_length
        self.learned_embedding = learned_embedding
        self.input_dim = input_dim if input_dim is not None else NUM_AMINO_ACIDS
        self.vocab_size = vocab_size if vocab_size is not None else NUM_AMINO_ACIDS
        self.kernel_sizes = kernel_sizes
        self.num_filters = num_filters
        self.n_streams = len(kernel_sizes)

        # Embedding layer
        if learned_embedding:
            self.embedding = nn.Embedding(self.vocab_size, embedding_dim, padding_idx=None)
        else:
            self.embedding = nn.Linear(self.input_dim, embedding_dim)

        # Layer 1: one Conv1D per kernel size (independent streams)
        self.conv1_layers = nn.ModuleList(
            [nn.Conv1d(embedding_dim, num_filters, kernel_size=k, padding=k // 2) for k in kernel_sizes]
        )
        self.bn1_layers = nn.ModuleList([nn.BatchNorm1d(num_filters) for _ in kernel_sizes])
        # No intermediate pooling - keep full sequence like standard CNN

        # Layer 2: one Conv1D per kernel size (same kernel as layer 1 for that stream)
        self.conv2_layers = nn.ModuleList(
            [nn.Conv1d(num_filters, num_filters, kernel_size=k, padding=k // 2) for k in kernel_sizes]
        )
        self.bn2_layers = nn.ModuleList([nn.BatchNorm1d(num_filters) for _ in kernel_sizes])

        # Cross-kernel pooling: FC input is num_filters * n_kernels
        fc_input_dim = num_filters * len(kernel_sizes)
        fc_layers = []
        in_dim = fc_input_dim
        for fc_dim in fc_dims:
            fc_layers.append(nn.Linear(in_dim, fc_dim))
            fc_layers.append(nn.ReLU())
            fc_layers.append(nn.Dropout(dropout))
            in_dim = fc_dim
        fc_layers.append(nn.Linear(in_dim, num_labels))
        self.fc = nn.Sequential(*fc_layers)

        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Embed: (batch, seq_len, embedding_dim)
        x = self.embedding(x)

        # Transpose for conv1d: (batch, embedding_dim, seq_len)
        x = x.transpose(1, 2)

        # Process each kernel size in its own independent stream
        stream_outputs = []
        for conv1, bn1, conv2, bn2 in zip(self.conv1_layers, self.bn1_layers, self.conv2_layers, self.bn2_layers):
            # Layer 1 (no intermediate pooling)
            h = conv1(x)
            h = bn1(h)
            h = F.relu(h)

            # Layer 2 (same stream, same kernel size)
            h = conv2(h)
            h = bn2(h)
            h = F.relu(h)
            # Keep sequence dimension: (batch, num_filters, seq)
            stream_outputs.append(h)

        # Cross-kernel pooling: stack, transpose, unstack, GlobalMax each
        # Stack: (batch, n_kernels, num_filters, seq)
        x = torch.stack(stream_outputs, dim=1)
        # Transpose: (batch, num_filters, n_kernels, seq)
        x = x.transpose(1, 2)
        # GlobalMax per kernel slice: (batch, num_filters, n_kernels)
        x = x.max(dim=-1)[0]
        # Flatten: (batch, num_filters * n_kernels)
        x = x.flatten(1)
        x = self.dropout(x)

        # FC layers
        x = self.fc(x)

        return x


class SqueezeExcitation(nn.Module):
    """Squeeze-and-Excitation block for channel attention.

    Learns to recalibrate channel-wise feature responses by explicitly
    modelling interdependencies between channels.

    Reference: Hu et al., "Squeeze-and-Excitation Networks", CVPR 2018
    """

    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        self.squeeze = nn.AdaptiveAvgPool1d(1)
        self.excitation = nn.Sequential(
            nn.Linear(channels, channels // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply SE attention.

        Args:
            x: Input tensor of shape (batch, channels, seq_len)

        Returns:
            Recalibrated tensor of same shape
        """
        b, c, _ = x.size()
        # Squeeze: global average pool -> (batch, channels, 1) -> (batch, channels)
        y = self.squeeze(x).view(b, c)
        # Excitation: learn channel weights -> (batch, channels)
        y = self.excitation(y)
        # Recalibrate: multiply original by channel weights
        return x * y.view(b, c, 1)


class PeptideCNNSequential(nn.Module):
    """Multi-stream 2-layer CNN with 2D convolution in layer 2.

    Architecture with n_streams parallel processing streams:
        - Embedding layer (linear projection or learned)
        - Layer 1: n_streams × Conv1D(kernel=9, filters=96) → BatchNorm → ReLU → MaxPool
          Each stream outputs (96, seq_len') - treated as a 2D feature map
        - Layer 2: n_streams × Conv2D(kernel=(96, k)) → BatchNorm → ReLU → MaxPool
          Each Conv2D reads ALL 96 filter values at once and slides along sequence
          Kernel size (96 × k) combines filter outputs while streams stay independent
        - Concatenate all streams
        - Global max pooling
        - Fully connected layers with dropout

    The Conv2D in layer 2 allows combining information across all 96 filter outputs
    while keeping the streams independent (like parallel feature extractors).
    """

    def __init__(
        self,
        num_labels: int = NUM_LABELS,
        embedding_dim: int = 64,
        num_filters: int = 96,
        n_streams: int = 12,
        kernel_sizes: tuple[int, ...] = (9, 7),
        pool_size: int = 2,
        fc_dims: tuple[int, ...] = (256, 128),
        dropout: float = 0.3,
        max_length: int = 50,
        input_dim: int = None,
        learned_embedding: bool = False,
        vocab_size: int = None,
        **kwargs,  # Accept extra kwargs for compatibility
    ):
        super().__init__()

        self.num_labels = num_labels
        self.max_length = max_length
        self.learned_embedding = learned_embedding
        self.input_dim = input_dim if input_dim is not None else NUM_AMINO_ACIDS
        self.vocab_size = vocab_size if vocab_size is not None else NUM_AMINO_ACIDS
        self.kernel_sizes = kernel_sizes
        self.pool_size = pool_size
        self.n_streams = n_streams
        self.num_filters = num_filters

        # Embedding layer: either learned per-AA/motif or linear projection
        if learned_embedding:
            self.embedding = nn.Embedding(self.vocab_size, embedding_dim, padding_idx=None)
        else:
            self.embedding = nn.Linear(self.input_dim, embedding_dim)

        # Layer 1: n_streams parallel Conv1D with kernel_sizes[0]
        # Each stream takes embedding as input and outputs (num_filters, seq_len)
        self.conv1_layers = nn.ModuleList(
            [
                nn.Conv1d(
                    embedding_dim,
                    num_filters,
                    kernel_size=kernel_sizes[0],
                    stride=1,
                    padding=kernel_sizes[0] // 2,
                )
                for _ in range(n_streams)
            ]
        )
        self.bn1_layers = nn.ModuleList([nn.BatchNorm1d(num_filters) for _ in range(n_streams)])
        # AlexNet-style overlapping pooling: kernel > stride
        self.pool1 = nn.MaxPool1d(kernel_size=3, stride=2)

        # Layer 2: n_streams parallel Conv2D with kernel (num_filters, kernel_sizes[1])
        # Each Conv2D reads ALL num_filters values and a window of kernel_sizes[1] along sequence
        # Input shape per stream: (batch, 1, num_filters, seq_len') - 1 channel, height=96, width=seq_len
        # Kernel: (num_filters, kernel_sizes[1]) = (96, 5) - spans full filter dim
        # Output: (batch, num_filters, 1, seq_len'') -> squeeze to (batch, num_filters, seq_len'')
        self.conv2_layers = nn.ModuleList(
            [
                nn.Conv2d(
                    in_channels=1,
                    out_channels=num_filters,
                    kernel_size=(num_filters, kernel_sizes[1]),
                    stride=1,
                    padding=(0, kernel_sizes[1] // 2),
                )
                for _ in range(n_streams)
            ]
        )
        self.bn2_layers = nn.ModuleList([nn.BatchNorm1d(num_filters) for _ in range(n_streams)])
        # AlexNet-style overlapping pooling: kernel > stride
        self.pool2 = nn.MaxPool1d(kernel_size=3, stride=2)

        # Fully connected layers
        # After concatenating all streams: n_streams * num_filters features
        fc_input_dim = n_streams * num_filters
        fc_layers = []
        in_dim = fc_input_dim
        for fc_dim in fc_dims:
            fc_layers.append(nn.Linear(in_dim, fc_dim))
            fc_layers.append(nn.ReLU())
            fc_layers.append(nn.Dropout(dropout))
            in_dim = fc_dim
        fc_layers.append(nn.Linear(in_dim, num_labels))
        self.fc = nn.Sequential(*fc_layers)

        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            x: Input tensor. Shape depends on embedding type:
               - learned_embedding=True: (batch, seq_len) LongTensor of token indices
               - learned_embedding=False: (batch, seq_len, input_dim) FloatTensor

        Returns:
            Output tensor of shape (batch, num_labels) with raw logits
        """
        # Embed: (batch, seq_len, embedding_dim)
        x = self.embedding(x)

        # Transpose for conv1d: (batch, embedding_dim, seq_len)
        x = x.transpose(1, 2)

        # Layer 1: Process through n_streams parallel 1D convolutions
        stream_outputs = []
        for conv1, bn1 in zip(self.conv1_layers, self.bn1_layers):
            h = conv1(x)  # (batch, num_filters, seq_len)
            h = bn1(h)
            h = F.relu(h)
            h = self.pool1(h)  # (batch, num_filters, seq_len')
            stream_outputs.append(h)

        # Layer 2: Each stream processes with Conv2D(kernel=(96, k))
        # This combines all 96 filter outputs at once
        final_outputs = []
        for i, (conv2, bn2) in enumerate(zip(self.conv2_layers, self.bn2_layers)):
            h = stream_outputs[i]
            # Reshape for Conv2D: (batch, 1, num_filters, seq_len')
            h = h.unsqueeze(1)
            # Conv2D with kernel (96, k): reads all 96 filters, slides along sequence
            h = conv2(h)  # (batch, num_filters, 1, seq_len')
            h = h.squeeze(2)  # (batch, num_filters, seq_len')
            h = bn2(h)
            h = F.relu(h)
            h = self.pool2(h)  # (batch, num_filters, seq_len'')
            # Global max pooling over sequence
            h = F.adaptive_max_pool1d(h, 1).squeeze(-1)  # (batch, num_filters)
            final_outputs.append(h)

        # Concatenate all streams: (batch, n_streams * num_filters)
        x = torch.cat(final_outputs, dim=1)
        x = self.dropout(x)

        # Fully connected layers
        x = self.fc(x)

        return x  # raw logits, apply sigmoid externally


class PeptideCNNDilated(nn.Module):
    """1D CNN with dilated convolutions for peptide sequence classification.

    Architecture:
        - Normal convolutions with different kernel sizes (3, 5, 7)
        - Dilated convolutions with kernel size 3 and dilations (2, 4)
        - Global max pooling
        - Fully connected layers with dropout
    """

    def __init__(
        self,
        num_labels: int = NUM_LABELS,
        embedding_dim: int = 64,
        num_filters: int = 128,
        kernel_sizes: tuple[int, ...] = (3, 5, 7),
        dilations: tuple[int, ...] = (2, 4),
        fc_dims: tuple[int, ...] = (256, 128),
        dropout: float = 0.3,
        max_length: int = 50,
        input_dim: int = None,
        learned_embedding: bool = False,
        vocab_size: int = None,
    ):
        super().__init__()

        self.num_labels = num_labels
        self.max_length = max_length
        self.learned_embedding = learned_embedding
        self.input_dim = input_dim if input_dim is not None else NUM_AMINO_ACIDS
        self.vocab_size = vocab_size if vocab_size is not None else NUM_AMINO_ACIDS

        # Embedding layer: either learned per-AA/motif or linear projection
        if learned_embedding:
            self.embedding = nn.Embedding(self.vocab_size, embedding_dim, padding_idx=None)
        else:
            self.embedding = nn.Linear(self.input_dim, embedding_dim)

        # Normal conv layers with different kernel sizes (dilation=1)
        self.convs = nn.ModuleList(
            [nn.Conv1d(embedding_dim, num_filters, kernel_size=k, padding=k // 2) for k in kernel_sizes]
        )

        # Dilated conv layers with kernel size 3
        # Padding formula for same output: ((k-1) * dilation) // 2
        self.dilated_convs = nn.ModuleList(
            [
                nn.Conv1d(
                    embedding_dim,
                    num_filters,
                    kernel_size=3,
                    padding=(2 * d) // 2,
                    dilation=d,
                )
                for d in dilations
            ]
        )

        # Batch normalization for each conv
        num_branches = len(kernel_sizes) + len(dilations)
        self.batch_norms = nn.ModuleList([nn.BatchNorm1d(num_filters) for _ in range(num_branches)])

        # Fully connected layers (configurable)
        fc_input_dim = num_filters * num_branches
        fc_layers = []
        in_dim = fc_input_dim
        for fc_dim in fc_dims:
            fc_layers.append(nn.Linear(in_dim, fc_dim))
            fc_layers.append(nn.ReLU())
            fc_layers.append(nn.Dropout(dropout))
            in_dim = fc_dim
        fc_layers.append(nn.Linear(in_dim, num_labels))
        self.fc = nn.Sequential(*fc_layers)

        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            x: Input tensor. Shape depends on embedding type:
               - learned_embedding=True: (batch, seq_len) LongTensor of token indices
               - learned_embedding=False: (batch, seq_len, input_dim) FloatTensor

        Returns:
            Output tensor of shape (batch, num_labels) with raw logits
        """
        # Embed: (batch, seq_len, embedding_dim)
        x = self.embedding(x)

        # Transpose for conv1d: (batch, embedding_dim, seq_len)
        x = x.transpose(1, 2)

        # Apply all convolutions
        conv_outputs = []
        bn_idx = 0

        # Normal convolutions
        for conv in self.convs:
            h = conv(x)
            h = self.batch_norms[bn_idx](h)
            h = F.relu(h)
            h = F.adaptive_max_pool1d(h, 1).squeeze(-1)
            conv_outputs.append(h)
            bn_idx += 1

        # Dilated convolutions
        for conv in self.dilated_convs:
            h = conv(x)
            h = self.batch_norms[bn_idx](h)
            h = F.relu(h)
            h = F.adaptive_max_pool1d(h, 1).squeeze(-1)
            conv_outputs.append(h)
            bn_idx += 1

        # Concatenate conv outputs
        x = torch.cat(conv_outputs, dim=1)
        x = self.dropout(x)

        # Fully connected layers
        x = self.fc(x)

        return x  # raw logits, apply sigmoid externally


class PeptideCNN2D(nn.Module):
    """2D CNN for peptide sequence classification.

    Architecture:
        - Multiple copies of 1D convolutions with different kernel sizes
        - Stack outputs in interleaved order to create 2D feature map
        - 2D convolutions to learn cross-kernel patterns
        - Global max pooling
        - Fully connected layers with dropout

    The interleaving places different kernel sizes in adjacent rows, allowing
    2D convolutions to naturally combine information from different receptive fields.

    Feature map structure (n_copies=4, kernels=[3,5,7]):
        Row 0: kernel=3, copy 0
        Row 1: kernel=5, copy 0
        Row 2: kernel=7, copy 0
        Row 3: kernel=3, copy 1
        Row 4: kernel=5, copy 1
        ... (12 rows total)
    """

    def __init__(
        self,
        num_labels: int = NUM_LABELS,
        embedding_dim: int = 64,
        num_filters: int = 64,  # Filters per 1D conv branch
        kernel_sizes: tuple[int, ...] = (3, 5, 7),
        n_copies: int = 4,  # Number of copies per kernel size
        conv2d_channels: tuple[int, ...] = (128, 256),  # 2D conv channel progression
        conv2d_kernels: tuple[int, ...] = (3, 3),  # 2D conv kernel sizes
        fc_dims: tuple[int, ...] = (512, 256),
        dropout: float = 0.3,
        max_length: int = 50,
        input_dim: int = None,
        learned_embedding: bool = False,
        vocab_size: int = None,
    ):
        super().__init__()

        self.num_labels = num_labels
        self.max_length = max_length
        self.learned_embedding = learned_embedding
        self.input_dim = input_dim if input_dim is not None else NUM_AMINO_ACIDS
        self.vocab_size = vocab_size if vocab_size is not None else NUM_AMINO_ACIDS
        self.kernel_sizes = kernel_sizes
        self.n_copies = n_copies
        self.num_rows = len(kernel_sizes) * n_copies

        # Embedding layer: either learned per-AA/motif or linear projection
        if learned_embedding:
            self.embedding = nn.Embedding(self.vocab_size, embedding_dim, padding_idx=None)
        else:
            self.embedding = nn.Linear(self.input_dim, embedding_dim)

        # Create n_copies of each kernel size (stored as flat list, interleaved later)
        # Structure: [k3_0, k3_1, ..., k3_n, k5_0, k5_1, ..., k5_n, k7_0, ...]
        self.conv1d_layers = nn.ModuleList()
        self.batch_norms_1d = nn.ModuleList()
        for k in kernel_sizes:
            for _ in range(n_copies):
                self.conv1d_layers.append(nn.Conv1d(embedding_dim, num_filters, kernel_size=k, padding=k // 2))
                self.batch_norms_1d.append(nn.BatchNorm1d(num_filters))

        # 2D convolution layers
        # Input: (batch, num_filters, num_rows, seq_len)
        self.conv2d_layers = nn.ModuleList()
        self.batch_norms_2d = nn.ModuleList()
        in_channels = num_filters
        for out_channels, k2d in zip(conv2d_channels, conv2d_kernels):
            self.conv2d_layers.append(nn.Conv2d(in_channels, out_channels, kernel_size=k2d, padding=k2d // 2))
            self.batch_norms_2d.append(nn.BatchNorm2d(out_channels))
            in_channels = out_channels

        # Fully connected layers
        fc_input_dim = conv2d_channels[-1] if conv2d_channels else num_filters
        fc_layers = []
        in_dim = fc_input_dim
        for fc_dim in fc_dims:
            fc_layers.append(nn.Linear(in_dim, fc_dim))
            fc_layers.append(nn.ReLU())
            fc_layers.append(nn.Dropout(dropout))
            in_dim = fc_dim
        fc_layers.append(nn.Linear(in_dim, num_labels))
        self.fc = nn.Sequential(*fc_layers)

        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            x: Input tensor. Shape depends on embedding type:
               - learned_embedding=True: (batch, seq_len) LongTensor of token indices
               - learned_embedding=False: (batch, seq_len, input_dim) FloatTensor

        Returns:
            Output tensor of shape (batch, num_labels) with raw logits
        """
        # Embed: (batch, seq_len, embedding_dim)
        x = self.embedding(x)

        # Transpose for conv1d: (batch, embedding_dim, seq_len)
        x = x.transpose(1, 2)

        # Apply all 1D convolutions
        # Stored order: [k3_0, k3_1, ..., k5_0, k5_1, ..., k7_0, k7_1, ...]
        conv_outputs = []
        for conv, bn in zip(self.conv1d_layers, self.batch_norms_1d):
            h = conv(x)
            h = bn(h)
            h = F.relu(h)
            conv_outputs.append(h)  # (batch, num_filters, seq_len)

        # Reorganize into interleaved order: [k3_0, k5_0, k7_0, k3_1, k5_1, k7_1, ...]
        # Current order groups by kernel: [k3_0..k3_n, k5_0..k5_n, k7_0..k7_n]
        n_kernels = len(self.kernel_sizes)
        interleaved = []
        for copy_idx in range(self.n_copies):
            for kernel_idx in range(n_kernels):
                # Index in flat list: kernel_idx * n_copies + copy_idx
                flat_idx = kernel_idx * self.n_copies + copy_idx
                interleaved.append(conv_outputs[flat_idx])

        # Stack to create 2D feature map: (batch, num_filters, num_rows, seq_len)
        x = torch.stack(interleaved, dim=2)  # (batch, num_filters, num_rows, seq_len)

        # Apply 2D convolutions
        for conv2d, bn2d in zip(self.conv2d_layers, self.batch_norms_2d):
            x = conv2d(x)
            x = bn2d(x)
            x = F.relu(x)

        x = self.dropout(x)

        # Global max pooling over spatial dimensions (rows and seq_len)
        x = F.adaptive_max_pool2d(x, 1).squeeze(-1).squeeze(-1)  # (batch, channels)

        # Fully connected layers
        x = self.fc(x)

        return x  # raw logits, apply sigmoid externally


class PeptideCNN2DPairwise(nn.Module):
    """2D CNN using pairwise position interactions.

    Creates a 2D feature map by computing pairwise interactions between
    all sequence positions, then applies 2D convolutions.

    The pairwise interaction creates a (seq_len, seq_len) "image" where
    each pixel (i,j) represents the relationship between positions i and j.
    This is similar to contact maps in protein structure prediction.

    Interaction modes:
        - "outer": Outer product x[i] ⊗ x[j] → (embed_dim, embed_dim) per pair
        - "add": x[i] + x[j] → embed_dim channels
        - "mult": x[i] * x[j] (Hadamard) → embed_dim channels
        - "diff": x[i] - x[j] → embed_dim channels
        - "dot": x[i] · x[j] → 1 channel (scalar similarity)
        - "all": concat of add + mult + diff → 3 * embed_dim channels
    """

    def __init__(
        self,
        num_labels: int = NUM_LABELS,
        embedding_dim: int = 64,
        interaction: str = "mult",  # "add", "mult", "diff", "dot", "all"
        conv2d_channels: tuple[int, ...] = (128, 256),
        conv2d_kernels: tuple[int, ...] = (5, 5),  # Larger kernels for 50x50
        fc_dims: tuple[int, ...] = (512, 256),
        dropout: float = 0.3,
        max_length: int = 50,
        input_dim: int = None,
        learned_embedding: bool = False,
        vocab_size: int = None,
        **kwargs,  # Accept extra kwargs for compatibility
    ):
        super().__init__()

        self.num_labels = num_labels
        self.max_length = max_length
        self.learned_embedding = learned_embedding
        self.input_dim = input_dim if input_dim is not None else NUM_AMINO_ACIDS
        self.vocab_size = vocab_size if vocab_size is not None else NUM_AMINO_ACIDS
        self.interaction = interaction
        self.embedding_dim = embedding_dim

        # Embedding layer
        if learned_embedding:
            self.embedding = nn.Embedding(self.vocab_size, embedding_dim, padding_idx=None)
        else:
            self.embedding = nn.Linear(self.input_dim, embedding_dim)

        # Determine number of channels after pairwise interaction
        if interaction == "dot":
            pairwise_channels = 1
        elif interaction == "all":
            pairwise_channels = 3 * embedding_dim
        else:  # add, mult, diff
            pairwise_channels = embedding_dim

        # 2D convolution layers on the pairwise map
        self.conv2d_layers = nn.ModuleList()
        self.batch_norms_2d = nn.ModuleList()
        in_channels = pairwise_channels
        for out_channels, k2d in zip(conv2d_channels, conv2d_kernels):
            self.conv2d_layers.append(nn.Conv2d(in_channels, out_channels, kernel_size=k2d, padding=k2d // 2))
            self.batch_norms_2d.append(nn.BatchNorm2d(out_channels))
            in_channels = out_channels

        # Fully connected layers
        fc_input_dim = conv2d_channels[-1] if conv2d_channels else pairwise_channels
        fc_layers = []
        in_dim = fc_input_dim
        for fc_dim in fc_dims:
            fc_layers.append(nn.Linear(in_dim, fc_dim))
            fc_layers.append(nn.ReLU())
            fc_layers.append(nn.Dropout(dropout))
            in_dim = fc_dim
        fc_layers.append(nn.Linear(in_dim, num_labels))
        self.fc = nn.Sequential(*fc_layers)

        self.dropout = nn.Dropout(dropout)

    def _compute_pairwise(self, x: torch.Tensor) -> torch.Tensor:
        """Compute pairwise interaction map.

        Args:
            x: Embedded sequence (batch, seq_len, embed_dim)

        Returns:
            Pairwise map (batch, channels, seq_len, seq_len)
        """
        batch_size, seq_len, embed_dim = x.shape

        if self.interaction == "dot":
            # Dot product: (batch, seq_len, seq_len)
            pairwise = torch.bmm(x, x.transpose(1, 2))
            pairwise = pairwise.unsqueeze(1)  # (batch, 1, seq_len, seq_len)

        elif self.interaction == "add":
            # x[i] + x[j]: broadcast addition
            x_i = x.unsqueeze(2)  # (batch, seq_len, 1, embed_dim)
            x_j = x.unsqueeze(1)  # (batch, 1, seq_len, embed_dim)
            pairwise = x_i + x_j  # (batch, seq_len, seq_len, embed_dim)
            pairwise = pairwise.permute(0, 3, 1, 2)  # (batch, embed_dim, seq_len, seq_len)

        elif self.interaction == "mult":
            # x[i] * x[j]: Hadamard product
            x_i = x.unsqueeze(2)  # (batch, seq_len, 1, embed_dim)
            x_j = x.unsqueeze(1)  # (batch, 1, seq_len, embed_dim)
            pairwise = x_i * x_j  # (batch, seq_len, seq_len, embed_dim)
            pairwise = pairwise.permute(0, 3, 1, 2)  # (batch, embed_dim, seq_len, seq_len)

        elif self.interaction == "diff":
            # x[i] - x[j]: difference (asymmetric)
            x_i = x.unsqueeze(2)  # (batch, seq_len, 1, embed_dim)
            x_j = x.unsqueeze(1)  # (batch, 1, seq_len, embed_dim)
            pairwise = x_i - x_j  # (batch, seq_len, seq_len, embed_dim)
            pairwise = pairwise.permute(0, 3, 1, 2)  # (batch, embed_dim, seq_len, seq_len)

        elif self.interaction == "all":
            # Concatenate add + mult + diff
            x_i = x.unsqueeze(2)  # (batch, seq_len, 1, embed_dim)
            x_j = x.unsqueeze(1)  # (batch, 1, seq_len, embed_dim)
            add = x_i + x_j
            mult = x_i * x_j
            diff = x_i - x_j
            pairwise = torch.cat([add, mult, diff], dim=-1)  # (batch, seq_len, seq_len, 3*embed_dim)
            pairwise = pairwise.permute(0, 3, 1, 2)  # (batch, 3*embed_dim, seq_len, seq_len)

        else:
            raise ValueError(f"Unknown interaction type: {self.interaction}")

        return pairwise

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            x: Input tensor (batch, seq_len, input_dim) or (batch, seq_len) for learned embedding

        Returns:
            Output tensor of shape (batch, num_labels) with raw logits
        """
        # Embed: (batch, seq_len, embedding_dim)
        x = self.embedding(x)

        # Compute pairwise interaction map: (batch, channels, seq_len, seq_len)
        x = self._compute_pairwise(x)

        # Apply 2D convolutions
        for conv2d, bn2d in zip(self.conv2d_layers, self.batch_norms_2d):
            x = conv2d(x)
            x = bn2d(x)
            x = F.relu(x)

        x = self.dropout(x)

        # Global max pooling over both spatial dimensions
        x = F.adaptive_max_pool2d(x, 1).squeeze(-1).squeeze(-1)  # (batch, channels)

        # Fully connected layers
        x = self.fc(x)

        return x  # raw logits


class PeptideCNNAttention(nn.Module):
    """CNN with self-attention for peptide sequence classification.

    Architecture:
        - Multiple 1D conv layers with different kernel sizes to capture motifs
        - Self-attention layer to capture positional relationships
        - Attention-weighted pooling
        - Fully connected layers with dropout
    """

    def __init__(
        self,
        num_labels: int = NUM_LABELS,
        embedding_dim: int = 64,
        num_filters: int = 128,
        kernel_sizes: tuple[int, ...] = (3, 5, 7),
        fc_dims: tuple[int, ...] = (256, 128),
        num_heads: int = 4,
        dropout: float = 0.3,
        max_length: int = 50,
        input_dim: int = None,
        learned_embedding: bool = False,
        vocab_size: int = None,
    ):
        super().__init__()

        self.num_labels = num_labels
        self.max_length = max_length
        self.learned_embedding = learned_embedding
        self.input_dim = input_dim if input_dim is not None else NUM_AMINO_ACIDS
        self.vocab_size = vocab_size if vocab_size is not None else NUM_AMINO_ACIDS

        # Embedding layer: either learned per-AA/motif or linear projection
        if learned_embedding:
            self.embedding = nn.Embedding(self.vocab_size, embedding_dim, padding_idx=None)
        else:
            self.embedding = nn.Linear(self.input_dim, embedding_dim)

        # Multiple conv layers with different kernel sizes
        self.convs = nn.ModuleList(
            [nn.Conv1d(embedding_dim, num_filters, kernel_size=k, padding=k // 2) for k in kernel_sizes]
        )

        # Batch normalization for each conv
        self.batch_norms = nn.ModuleList([nn.BatchNorm1d(num_filters) for _ in kernel_sizes])

        # Combined conv output dimension
        conv_out_dim = num_filters * len(kernel_sizes)

        # Self-attention layer
        self.attention = nn.MultiheadAttention(
            embed_dim=conv_out_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.attention_norm = nn.LayerNorm(conv_out_dim)

        # Attention pooling: learn which positions to attend to
        self.pool_attention = nn.Linear(conv_out_dim, 1)

        # Fully connected layers (configurable)
        fc_layers = []
        in_dim = conv_out_dim
        for fc_dim in fc_dims:
            fc_layers.append(nn.Linear(in_dim, fc_dim))
            fc_layers.append(nn.ReLU())
            fc_layers.append(nn.Dropout(dropout))
            in_dim = fc_dim
        fc_layers.append(nn.Linear(in_dim, num_labels))
        self.fc = nn.Sequential(*fc_layers)

        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            x: Input tensor of shape (batch, seq_len, num_amino_acids)

        Returns:
            Output tensor of shape (batch, num_labels)
        """
        # Embed: (batch, seq_len, embedding_dim)
        x = self.embedding(x)

        # Transpose for conv1d: (batch, embedding_dim, seq_len)
        x = x.transpose(1, 2)

        # Apply convolutions with different kernel sizes (no pooling yet)
        conv_outputs = []
        for conv, bn in zip(self.convs, self.batch_norms):
            h = conv(x)
            h = bn(h)
            h = F.relu(h)
            conv_outputs.append(h)

        # Concatenate along channel dimension: (batch, num_filters * num_kernels, seq_len)
        x = torch.cat(conv_outputs, dim=1)

        # Transpose for attention: (batch, seq_len, channels)
        x = x.transpose(1, 2)

        # Self-attention with residual connection
        attn_out, _ = self.attention(x, x, x)
        x = self.attention_norm(x + attn_out)
        x = self.dropout(x)

        # Attention-weighted pooling
        # Compute attention weights for each position
        attn_weights = self.pool_attention(x).squeeze(-1)  # (batch, seq_len)
        attn_weights = F.softmax(attn_weights, dim=-1)

        # Weighted sum over sequence
        x = torch.bmm(attn_weights.unsqueeze(1), x).squeeze(1)  # (batch, channels)

        # Fully connected layers
        x = self.fc(x)

        return x  # raw logits, apply sigmoid externally


class PeptideMLP(nn.Module):
    """Simple MLP baseline for peptide classification.

    Uses global average pooling over sequence positions (bag-of-embeddings).
    This loses all sequential/positional information and serves as a baseline
    to measure what CNN convolutions contribute.

    Architecture:
        - Embedding layer (linear projection or learned)
        - Global average pooling over sequence
        - Fully connected layers with dropout
    """

    def __init__(
        self,
        num_labels: int = NUM_LABELS,
        embedding_dim: int = 64,
        fc_dims: tuple[int, ...] = (256, 128),
        dropout: float = 0.3,
        input_dim: int = None,
        learned_embedding: bool = False,
        vocab_size: int = None,
        **kwargs,  # Accept and ignore CNN-specific args like kernel_sizes, num_filters
    ):
        super().__init__()

        self.num_labels = num_labels
        self.learned_embedding = learned_embedding
        self.input_dim = input_dim if input_dim is not None else NUM_AMINO_ACIDS
        self.vocab_size = vocab_size if vocab_size is not None else NUM_AMINO_ACIDS

        # Embedding layer: either learned per-AA/motif or linear projection
        if learned_embedding:
            self.embedding = nn.Embedding(self.vocab_size, embedding_dim, padding_idx=None)
        else:
            self.embedding = nn.Linear(self.input_dim, embedding_dim)

        # Fully connected layers
        fc_layers = []
        in_dim = embedding_dim
        for fc_dim in fc_dims:
            fc_layers.append(nn.Linear(in_dim, fc_dim))
            fc_layers.append(nn.ReLU())
            fc_layers.append(nn.Dropout(dropout))
            in_dim = fc_dim
        fc_layers.append(nn.Linear(in_dim, num_labels))
        self.fc = nn.Sequential(*fc_layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            x: Input tensor. Shape depends on embedding type:
               - learned_embedding=True: (batch, seq_len) LongTensor of token indices
               - learned_embedding=False: (batch, seq_len, input_dim) FloatTensor

        Returns:
            Output tensor of shape (batch, num_labels) with raw logits
        """
        # Embed: (batch, seq_len, embedding_dim)
        x = self.embedding(x)

        # Global average pooling over sequence: (batch, embedding_dim)
        # Mask out padding (zeros) for proper averaging
        if self.learned_embedding:
            # For token input, non-zero tokens are valid
            # But token 0 is 'A', so we can't easily mask. Just average all.
            x = x.mean(dim=1)
        else:
            # For encoded input, sum along input_dim > 0 indicates valid position
            mask = (x.abs().sum(dim=-1) > 0).float().unsqueeze(-1)  # (batch, seq_len, 1)
            x = (x * mask).sum(dim=1) / (mask.sum(dim=1) + 1e-8)

        # Fully connected layers
        x = self.fc(x)

        return x  # raw logits


class PeptideTransformerEncoder(nn.Module):
    """Transformer encoder for peptide sequence classification.

    Based on the sequence embedding module from TPpred-LE (Lv et al., 2023).
    Uses residue-residue self-attention to capture relationships between
    amino acid positions.

    Architecture:
        - Embedding layer (linear projection or learned)
        - Positional encoding (sinusoidal)
        - N transformer encoder layers, each containing:
            - Multi-head self-attention (residue-residue attention)
            - Add & Norm (residual connection + LayerNorm)
            - Feed-forward network (2 linear layers with ReLU)
            - Add & Norm (residual connection + LayerNorm)
        - Global pooling (mean or attention-weighted)
        - Classification head
    """

    def __init__(
        self,
        num_labels: int = NUM_LABELS,
        embedding_dim: int = 256,  # TPpred-LE optimal: 256
        num_heads: int = 4,  # TPpred-LE optimal: 4
        num_layers: int = 2,  # TPpred-LE optimal: 2
        dim_feedforward: int = 2048,  # TPpred-LE hardcodes 2048
        dropout: float = 0.1,  # TPpred-LE optimal: 0.1
        max_length: int = 50,
        input_dim: int = None,
        learned_embedding: bool = False,
        pooling: str = "mean",
        vocab_size: int = None,
        **kwargs,  # Accept extra args for compatibility
    ):
        """Initialize Transformer encoder.

        Args:
            num_labels: Number of output labels
            embedding_dim: Dimension of embeddings (d_model), TPpred-LE uses 256
            num_heads: Number of attention heads
            num_layers: Number of transformer encoder layers
            dim_feedforward: Dimension of feed-forward network
            dropout: Dropout rate
            max_length: Maximum sequence length (for positional encoding)
            input_dim: Input feature dimension
            learned_embedding: Use learned nn.Embedding instead of linear
            pooling: Pooling strategy - "mean" or "attention"
            vocab_size: Vocabulary size for learned embedding (default: NUM_AMINO_ACIDS)
        """
        super().__init__()

        self.num_labels = num_labels
        self.embedding_dim = embedding_dim
        self.max_length = max_length
        self.learned_embedding = learned_embedding
        self.pooling = pooling
        self.input_dim = input_dim if input_dim is not None else NUM_AMINO_ACIDS
        self.vocab_size = vocab_size if vocab_size is not None else NUM_AMINO_ACIDS

        # Embedding layer: either learned per-AA/motif or linear projection
        if learned_embedding:
            self.embedding = nn.Embedding(self.vocab_size, embedding_dim, padding_idx=None)
        else:
            self.embedding = nn.Linear(self.input_dim, embedding_dim)

        # Positional encoding (sinusoidal, as in original Transformer)
        self.register_buffer("pos_encoding", self._create_positional_encoding(max_length, embedding_dim))

        # Transformer encoder layers
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embedding_dim,
            nhead=num_heads,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="relu",
            batch_first=True,
            norm_first=False,  # Post-norm (standard Transformer)
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        # Attention pooling (if using attention pooling)
        if pooling == "attention":
            self.pool_attention = nn.Linear(embedding_dim, 1)

        # Classification head
        self.classifier = nn.Sequential(
            nn.Linear(embedding_dim, embedding_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(embedding_dim, num_labels),
        )

        self.dropout = nn.Dropout(dropout)

    def _create_positional_encoding(self, max_length: int, embedding_dim: int) -> torch.Tensor:
        """Create sinusoidal positional encoding as in Vaswani et al. (2017).

        PE(pos, 2i) = sin(pos / 10000^(2i/d_model))
        PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))
        """
        pe = torch.zeros(max_length, embedding_dim)
        position = torch.arange(0, max_length, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, embedding_dim, 2).float() * (-math.log(10000.0) / embedding_dim))

        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)

        return pe.unsqueeze(0)  # (1, max_length, embedding_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            x: Input tensor. Shape depends on embedding type:
               - learned_embedding=True: (batch, seq_len) LongTensor
               - learned_embedding=False: (batch, seq_len, input_dim) FloatTensor

        Returns:
            Output tensor of shape (batch, num_labels) with raw logits
        """
        seq_len = x.size(1)

        # Embed: (batch, seq_len, embedding_dim)
        x = self.embedding(x)

        # Add positional encoding
        x = x + self.pos_encoding[:, :seq_len, :]
        x = self.dropout(x)

        # Transformer encoder: residue-residue attention + FFN
        x = self.transformer_encoder(x)  # (batch, seq_len, embedding_dim)

        # Pooling over sequence dimension
        if self.pooling == "attention":
            # Attention-weighted pooling
            attn_weights = self.pool_attention(x).squeeze(-1)  # (batch, seq_len)
            attn_weights = F.softmax(attn_weights, dim=-1)
            x = torch.bmm(attn_weights.unsqueeze(1), x).squeeze(1)  # (batch, embedding_dim)
        else:
            # Mean pooling
            x = x.mean(dim=1)  # (batch, embedding_dim)

        # Classification
        x = self.classifier(x)

        return x  # raw logits


class PeptideTransformer(nn.Module):
    """Full Transformer encoder-decoder for peptide classification.

    Based on TPpred-LE (Lv et al., 2023). Uses:
        1. Sequence embedding module (Transformer encoder):
           - Residue-residue self-attention
        2. Label embedding module (Transformer decoder):
           - Function-function self-attention
           - Function-residue cross-attention
        3. Function-specific classifiers (one per label)

    This architecture explicitly captures:
        - Correlation information among labels (via function-function attention)
        - Specificity information (via function-specific classifiers)
    """

    def __init__(
        self,
        num_labels: int = NUM_LABELS,
        embedding_dim: int = 256,  # TPpred-LE optimal: 256
        num_heads: int = 4,  # TPpred-LE optimal: 4
        num_encoder_layers: int = 2,  # TPpred-LE optimal: 2
        num_decoder_layers: int = 2,
        dim_feedforward: int = 2048,  # TPpred-LE hardcodes 2048
        dropout: float = 0.1,  # TPpred-LE optimal: 0.1
        max_length: int = 50,
        input_dim: int = None,
        learned_embedding: bool = False,
        vocab_size: int = None,
        **kwargs,  # Accept extra args for compatibility
    ):
        """Initialize Transformer encoder-decoder.

        Args:
            num_labels: Number of output labels (C in paper)
            embedding_dim: Dimension of embeddings (d_model), TPpred-LE uses 256
            num_heads: Number of attention heads
            num_encoder_layers: Number of transformer encoder layers
            num_decoder_layers: Number of transformer decoder layers
            dim_feedforward: Dimension of feed-forward network
            dropout: Dropout rate
            max_length: Maximum sequence length
            input_dim: Input feature dimension
            learned_embedding: Use learned nn.Embedding instead of linear
            vocab_size: Vocabulary size for learned embedding (default: NUM_AMINO_ACIDS)
        """
        super().__init__()

        self.num_labels = num_labels
        self.embedding_dim = embedding_dim
        self.max_length = max_length
        self.learned_embedding = learned_embedding
        self.input_dim = input_dim if input_dim is not None else NUM_AMINO_ACIDS
        self.vocab_size = vocab_size if vocab_size is not None else NUM_AMINO_ACIDS

        # ============== Sequence Embedding Module (Encoder) ==============
        # Embedding layer for amino acids
        if learned_embedding:
            self.seq_embedding = nn.Embedding(self.vocab_size, embedding_dim, padding_idx=None)
        else:
            self.seq_embedding = nn.Linear(self.input_dim, embedding_dim)

        # Positional encoding for sequences
        self.register_buffer("pos_encoding", self._create_positional_encoding(max_length, embedding_dim))

        # Transformer encoder (residue-residue attention)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embedding_dim,
            nhead=num_heads,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="relu",
            batch_first=True,
            norm_first=False,
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_encoder_layers)

        # ============== Label Embedding Module (Decoder) ==============
        # Learnable label embeddings (one vector per function)
        self.label_embeddings = nn.Parameter(torch.randn(num_labels, embedding_dim))
        nn.init.xavier_uniform_(self.label_embeddings)

        # Transformer decoder (function-function + function-residue attention)
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=embedding_dim,
            nhead=num_heads,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="relu",
            batch_first=True,
            norm_first=False,
        )
        self.transformer_decoder = nn.TransformerDecoder(decoder_layer, num_layers=num_decoder_layers)

        # ============== Function-Specific Classifiers ==============
        # Each label has its own classifier (as in TPpred-LE)
        self.classifiers = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(embedding_dim, embedding_dim // 2),
                    nn.ReLU(),
                    nn.Dropout(dropout),
                    nn.Linear(embedding_dim // 2, 1),
                )
                for _ in range(num_labels)
            ]
        )

        self.dropout = nn.Dropout(dropout)

    def _create_positional_encoding(self, max_length: int, embedding_dim: int) -> torch.Tensor:
        """Create sinusoidal positional encoding."""
        pe = torch.zeros(max_length, embedding_dim)
        position = torch.arange(0, max_length, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, embedding_dim, 2).float() * (-math.log(10000.0) / embedding_dim))

        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)

        return pe.unsqueeze(0)  # (1, max_length, embedding_dim)

    def forward(self, x: torch.Tensor, return_attention: bool = False) -> torch.Tensor:
        """Forward pass.

        Args:
            x: Input tensor. Shape depends on embedding type:
               - learned_embedding=True: (batch, seq_len) LongTensor
               - learned_embedding=False: (batch, seq_len, input_dim) FloatTensor
            return_attention: If True, return attention weights (not implemented yet)

        Returns:
            Output tensor of shape (batch, num_labels) with raw logits
        """
        batch_size = x.size(0)
        seq_len = x.size(1)

        # ============== Sequence Embedding (Encoder) ==============
        # Embed amino acids: (batch, seq_len, embedding_dim)
        seq_emb = self.seq_embedding(x)

        # Add positional encoding
        seq_emb = seq_emb + self.pos_encoding[:, :seq_len, :]
        seq_emb = self.dropout(seq_emb)

        # Transformer encoder: residue-residue self-attention
        # Output: (batch, seq_len, embedding_dim)
        encoder_output = self.transformer_encoder(seq_emb)

        # ============== Label Embedding (Decoder) ==============
        # Expand label embeddings for batch: (batch, num_labels, embedding_dim)
        label_emb = self.label_embeddings.unsqueeze(0).expand(batch_size, -1, -1)

        # Transformer decoder:
        #   - Self-attention: function-function attention
        #   - Cross-attention: function-residue attention (labels query sequence)
        # Output: (batch, num_labels, embedding_dim)
        decoder_output = self.transformer_decoder(tgt=label_emb, memory=encoder_output)

        # ============== Function-Specific Classification ==============
        # Each label has its own classifier
        outputs = []
        for i, classifier in enumerate(self.classifiers):
            # Get representation for label i: (batch, embedding_dim)
            label_repr = decoder_output[:, i, :]
            # Classify: (batch, 1)
            out = classifier(label_repr)
            outputs.append(out)

        # Concatenate: (batch, num_labels)
        logits = torch.cat(outputs, dim=1)

        return logits

    def get_label_embeddings(self) -> torch.Tensor:
        """Get the learned label embeddings."""
        return self.label_embeddings.detach()

    def get_label_correlations(self) -> torch.Tensor:
        """Compute correlation matrix between label embeddings.

        Useful for visualizing learned relationships between functions.
        """
        with torch.no_grad():
            embeddings = self.label_embeddings
            norm_emb = embeddings / embeddings.norm(dim=1, keepdim=True)
            correlation = torch.mm(norm_emb, norm_emb.t())
        return correlation


class TPpredLECopy(nn.Module):
    """Exact reproduction of TPpred-LE architecture from Lv et al., 2023.

    This is a faithful copy of the original implementation to enable fair
    architecture comparison. Key differences from our PeptideTransformer:
        - Uses nn.Embedding for label embeddings (not nn.Parameter)
        - Simple Linear(d_model, 1) + Sigmoid classifiers (not 2-layer MLP)
        - Supports padding mask for variable-length sequences
        - Manual transformer layer iteration (returns attention weights)

    Default hyperparameters from their paper/code:
        - d_model: 256
        - nhead: 4
        - n_encoder_layers: 2
        - n_decoder_layers: 2
        - dim_feedforward: 2048
        - dropout: 0.1
        - max_len: 50
        - input feature dim (d_fea): 40 (BLOSUM62 + PSSM, but 20 for BLOSUM only)
    """

    def __init__(
        self,
        num_labels: int = NUM_LABELS,
        d_model: int = 256,
        nhead: int = 4,
        n_encoder_layers: int = 2,
        n_decoder_layers: int = 2,
        dim_feedforward: int = 2048,
        dropout: float = 0.1,
        max_len: int = 50,
        input_dim: int = None,  # d_fea in their code
        learned_embedding: bool = False,
        vocab_size: int = None,
        **kwargs,
    ):
        super().__init__()

        self.d_model = d_model
        self.n_encoder_layers = n_encoder_layers
        self.n_decoder_layers = n_decoder_layers
        self.num_labels = num_labels
        self.max_len = max_len
        self.learned_embedding = learned_embedding
        self.input_dim = input_dim if input_dim is not None else NUM_AMINO_ACIDS
        self.vocab_size = vocab_size if vocab_size is not None else NUM_AMINO_ACIDS

        # Input projection (their: self.lin = nn.Linear(in_dim, d_model))
        if learned_embedding:
            # Their: self.input_embedding = nn.Embedding(20, d_model)
            self.input_embedding = nn.Embedding(self.vocab_size, d_model)
            self.lin = None
        else:
            self.input_embedding = None
            self.lin = nn.Linear(self.input_dim, d_model)

        # Label embedding - exact match: nn.Embedding(15, d_model)
        # They pass label indices [0, 1, ..., n_class-1] at runtime
        self.label_embedding = nn.Embedding(num_labels, d_model)

        # Positional encoding - exact match
        self.position_encoding = self._create_positional_encoding_module(d_model, dropout, max_len)

        # Encoder layers - exact match (manual ModuleList, not nn.TransformerEncoder)
        self.encoder_layers = nn.ModuleList(
            [self._create_encoder_layer(d_model, nhead, dim_feedforward, dropout) for _ in range(n_encoder_layers)]
        )

        # Decoder layers - exact match
        self.decoder_layers = nn.ModuleList(
            [self._create_decoder_layer(d_model, nhead, dim_feedforward, dropout) for _ in range(n_decoder_layers)]
        )

        # Function-specific classifiers - exact match: Linear(d_model, 1) + Sigmoid
        # Note: We don't apply sigmoid here, return logits for BCEWithLogitsLoss
        self.classifiers = nn.ModuleList([nn.Linear(d_model, 1) for _ in range(num_labels)])

        self._reset_parameters()

    def _reset_parameters(self):
        """Initialize parameters with xavier_uniform (exact match)."""
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def _create_positional_encoding_module(self, d_model: int, dropout: float, max_len: int):
        """Create positional encoding exactly as in TPpred-LE."""
        # They use: position / div_term with div_term = 10000^(2i/d_model)
        position = torch.arange(max_len).unsqueeze(1).float()
        div_term = torch.pow(10000.0, torch.arange(0, d_model, 2).float() / d_model)

        pe = torch.zeros(1, max_len, d_model)
        pe[0, :, 0::2] = torch.sin(position / div_term)
        pe[0, :, 1::2] = torch.cos(position / div_term)

        # Return as a module with dropout
        class PositionalEncoding(nn.Module):
            def __init__(self, pe_buffer, dropout_rate):
                super().__init__()
                self.register_buffer("pe", pe_buffer)
                self.dropout = nn.Dropout(p=dropout_rate)

            def forward(self, x):
                # x: (batch, seq_len, d_model)
                seq_len = x.size(1)
                x = x + self.pe[:, :seq_len, :]
                return self.dropout(x)

        return PositionalEncoding(pe, dropout)

    def _create_encoder_layer(self, d_model, nhead, dim_feedforward, dropout):
        """Create encoder layer matching TPpred-LE's custom implementation."""
        # Their TransformerEncoderLayer returns attention weights
        # We use PyTorch's but wrap to match interface
        return nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="relu",
            batch_first=True,
            norm_first=False,  # Post-norm (standard)
        )

    def _create_decoder_layer(self, d_model, nhead, dim_feedforward, dropout):
        """Create decoder layer matching TPpred-LE's custom implementation."""
        return nn.TransformerDecoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="relu",
            batch_first=True,
            norm_first=False,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass matching TPpred-LE exactly.

        Args:
            x: Input tensor
               - If learned_embedding: (batch, seq_len) LongTensor
               - Else: (batch, seq_len, input_dim) FloatTensor

        Returns:
            Logits of shape (batch, num_labels)
        """
        batch_size = x.size(0)

        # Create padding mask (True = masked/padded position)
        # For now, assume no padding (all False) - can be extended
        key_mask = None

        # ============== Sequence Embedding ==============
        if self.learned_embedding or (x.dim() == 2 and x.size(-1) != self.input_dim):
            # Their: if x.size(-1) == 1: x = self.input_embedding(x.squeeze(-1).long())
            if x.dim() == 3 and x.size(-1) == 1:
                x = x.squeeze(-1).long()
            x = self.input_embedding(x)
            x = self.position_encoding(x)
        else:
            # Their: x = self.lin(x); x = self.position_encoding(x)
            x = self.lin(x)
            x = self.position_encoding(x)

        # ============== Encoder (residue-residue attention) ==============
        for encoder in self.encoder_layers:
            x = encoder(x, src_key_padding_mask=key_mask)

        # ============== Label Embedding ==============
        # Their: labels = torch.arange(n_class).to(device), then label_embedding(labels)
        # Creates (num_labels,) -> (num_labels, d_model) -> expand to (batch, num_labels, d_model)
        label_indices = torch.arange(self.num_labels, device=x.device)
        y = self.label_embedding(label_indices)  # (num_labels, d_model)
        y = y.unsqueeze(0).expand(batch_size, -1, -1)  # (batch, num_labels, d_model)

        # ============== Decoder (label-label + label-residue attention) ==============
        for decoder in self.decoder_layers:
            y = decoder(y, x)  # tgt=y, memory=x

        # ============== Function-Specific Classification ==============
        # Their: for i, fc in enumerate(self.fcs): output = fc(y[:, i, :])
        outputs = []
        for i, fc in enumerate(self.classifiers):
            output = fc(y[:, i, :])  # (batch, d_model) -> (batch, 1)
            outputs.append(output)

        # Concatenate: (batch, num_labels)
        logits = torch.cat(outputs, dim=-1)

        return logits


class PeptideResNet(nn.Module):
    """Residual CNN for peptide sequence classification.

    Architecture designed for peptide structure:
        - Embedding layer (64 dim)
        - Multi-scale first block: parallel Conv (k=3,5,7) → concat → BN → ReLU
        - Projection residual to match dimensions (64 → 384)
        - 2 residual refinement blocks with skip connections
        - Global pooling: max + avg concatenated (for both salient features and context)
        - Fully connected layers with dropout

    Design rationale:
        - Multi-scale captures different motif lengths (dipeptides to heptapeptides)
        - Shallow depth (3 effective layers) appropriate for short sequences (5-50 AA)
        - Residual connections for better gradient flow
        - Max+Avg pooling captures both strongest signals and overall composition
    """

    def __init__(
        self,
        num_labels: int = NUM_LABELS,
        embedding_dim: int = 64,
        num_filters: int = 128,
        kernel_sizes: tuple[int, ...] = (3, 5, 7),
        num_res_blocks: int = 2,
        fc_dims: tuple[int, ...] = (256, 128),
        dropout: float = 0.3,
        input_dim: int = None,
        learned_embedding: bool = False,
        vocab_size: int = None,
        **kwargs,  # Accept and ignore extra args
    ):
        super().__init__()

        self.num_labels = num_labels
        self.learned_embedding = learned_embedding
        self.input_dim = input_dim if input_dim is not None else NUM_AMINO_ACIDS
        self.vocab_size = vocab_size if vocab_size is not None else NUM_AMINO_ACIDS

        # Hidden dimension after multi-scale concat
        hidden_dim = num_filters * len(kernel_sizes)

        # Embedding layer: either learned per-AA/motif or linear projection
        if learned_embedding:
            self.embedding = nn.Embedding(self.vocab_size, embedding_dim, padding_idx=None)
        else:
            self.embedding = nn.Linear(self.input_dim, embedding_dim)

        # Multi-scale first block: parallel convolutions with different kernel sizes
        self.multi_scale_convs = nn.ModuleList(
            [nn.Conv1d(embedding_dim, num_filters, kernel_size=k, padding=k // 2) for k in kernel_sizes]
        )
        self.multi_scale_bn = nn.BatchNorm1d(hidden_dim)

        # Projection residual: 1x1 conv to match dimensions from embedding to hidden
        self.proj_residual = nn.Conv1d(embedding_dim, hidden_dim, kernel_size=1)

        # Residual refinement blocks
        self.res_blocks = nn.ModuleList()
        self.res_bns = nn.ModuleList()
        for _ in range(num_res_blocks):
            block = nn.Sequential(
                nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=1),
                nn.BatchNorm1d(hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=1),
                nn.BatchNorm1d(hidden_dim),
            )
            self.res_blocks.append(block)

        # FC layers: input is 2*hidden_dim due to max+avg pooling concat
        fc_input_dim = hidden_dim * 2
        fc_layers = []
        in_dim = fc_input_dim
        for fc_dim in fc_dims:
            fc_layers.append(nn.Linear(in_dim, fc_dim))
            fc_layers.append(nn.ReLU())
            fc_layers.append(nn.Dropout(dropout))
            in_dim = fc_dim
        fc_layers.append(nn.Linear(in_dim, num_labels))
        self.fc = nn.Sequential(*fc_layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            x: Input tensor. Shape depends on embedding type:
               - learned_embedding=True: (batch, seq_len) LongTensor of token indices
               - learned_embedding=False: (batch, seq_len, input_dim) FloatTensor

        Returns:
            Output tensor of shape (batch, num_labels) with raw logits
        """
        # Embed: (batch, seq_len, embedding_dim)
        x = self.embedding(x)

        # Transpose for conv1d: (batch, embedding_dim, seq_len)
        x = x.transpose(1, 2)

        # Multi-scale convolutions in parallel
        multi_scale_out = [conv(x) for conv in self.multi_scale_convs]
        x_multi = torch.cat(multi_scale_out, dim=1)  # (batch, hidden_dim, seq_len)
        x_multi = self.multi_scale_bn(x_multi)
        x_multi = F.relu(x_multi)

        # Projection residual connection from embedding
        x_proj = self.proj_residual(x)  # (batch, hidden_dim, seq_len)
        x = x_multi + x_proj

        # Residual refinement blocks
        for res_block in self.res_blocks:
            residual = x
            x = res_block(x)
            x = x + residual
            x = F.relu(x)

        # Global pooling: max + avg concatenated
        x_max = F.adaptive_max_pool1d(x, 1).squeeze(-1)  # (batch, hidden_dim)
        x_avg = F.adaptive_avg_pool1d(x, 1).squeeze(-1)  # (batch, hidden_dim)
        x = torch.cat([x_max, x_avg], dim=1)  # (batch, hidden_dim * 2)

        # FC layers
        x = self.fc(x)

        return x  # raw logits


def get_model(model_type: str = "cnn", label_embedding: bool = False, **kwargs) -> nn.Module:
    """Factory function to create models.

    Args:
        model_type: Type of model ("cnn", "cnn-dilated", "cnn-attn", "lstm", "mlp", or "resnet")
        label_embedding: If True, use label embedding variant (adds "-le" suffix to model type)
        **kwargs: Model-specific arguments including:
            - label_embed_dim: Dimension of label embeddings (default: 128)
            - num_heads: Number of attention heads for label embedding (default: 4)
            - use_label_self_attention: Whether to use label self-attention (default: True)

    Returns:
        Instantiated model
    """
    # Base models without label embedding
    base_models = {
        "cnn": PeptideCNN,
        "cnn-sparse": PeptideCNNSparse,  # L1-regularized for interpretability
        "cnn-streams": PeptideCNNStreams,
        "cnn-seq": PeptideCNNSequential,
        "cnn-dilated": PeptideCNNDilated,
        "cnn-2d": PeptideCNN2D,
        "cnn-2d-pairwise": PeptideCNN2DPairwise,
        "cnn-attn": PeptideCNNAttention,
        "mlp": PeptideMLP,
        "resnet": PeptideResNet,
        "transformer": PeptideTransformerEncoder,
        "transformer-le": PeptideTransformer,  # Full encoder-decoder (TPpred-LE style)
        "tppred-copy": TPpredLECopy,  # Exact reproduction of TPpred-LE for fair comparison
    }

    # Label embedding models (native implementation)
    label_embedding_models = {
        "cnn-le": LabelEmbeddingCNN,
    }

    # Combined model registry
    all_models = {**base_models, **label_embedding_models}

    # Filter out non-model kwargs like 'seed'
    model_kwargs = {k: v for k, v in kwargs.items() if k != "seed"}

    # Handle label embedding request
    if label_embedding:
        # Check if there's a native label embedding variant
        le_model_type = f"{model_type}-le"
        if le_model_type in label_embedding_models:
            return label_embedding_models[le_model_type](**model_kwargs)

        # Otherwise, wrap the base model with LabelEmbeddingWrapper
        if model_type not in base_models:
            raise ValueError(f"Unknown model type: {model_type}. Choose from {list(base_models.keys())}")

        # Extract label embedding specific kwargs
        label_embed_dim = model_kwargs.pop("label_embed_dim", 128)
        num_heads = model_kwargs.pop("num_heads", 4)
        use_label_self_attention = model_kwargs.pop("use_label_self_attention", True)
        num_labels = model_kwargs.get("num_labels", NUM_LABELS)

        # Create base model
        backbone = base_models[model_type](**model_kwargs)

        # Determine feature dimension based on model type
        feature_dim = _get_backbone_feature_dim(model_type, model_kwargs)

        # Wrap with label embedding
        return LabelEmbeddingWrapper(
            backbone=backbone,
            feature_dim=feature_dim,
            num_labels=num_labels,
            label_embed_dim=label_embed_dim,
            num_heads=num_heads,
            dropout=model_kwargs.get("dropout", 0.3),
            use_label_self_attention=use_label_self_attention,
        )

    # Standard model without label embedding
    if model_type not in all_models:
        raise ValueError(f"Unknown model type: {model_type}. Choose from {list(all_models.keys())}")

    # Remove label embedding kwargs if they exist (not used for base models)
    for key in ["label_embed_dim", "num_heads", "use_label_self_attention"]:
        model_kwargs.pop(key, None)

    # Remove model-specific kwargs not supported by certain models
    if model_type in ["cnn-2d", "cnn-2d-pairwise"]:
        # These models use 2D global max pooling, not configurable 1D pooling
        model_kwargs.pop("pooling", None)
        # Remove 1D CNN specific kwargs
        model_kwargs.pop("kernel_sizes", None)
        model_kwargs.pop("num_filters", None)

    return all_models[model_type](**model_kwargs)


def _get_backbone_feature_dim(model_type: str, kwargs: dict) -> int:
    """Get the feature dimension of a backbone model before classification.

    Args:
        model_type: Type of backbone model
        kwargs: Model kwargs

    Returns:
        Feature dimension
    """
    num_filters = kwargs.get("num_filters", 128)
    kernel_sizes = kwargs.get("kernel_sizes", (3, 5, 7))
    embedding_dim = kwargs.get("embedding_dim", 64)
    dilations = kwargs.get("dilations", (2, 4))

    if model_type in ["cnn", "cnn-attn", "cnn-streams"]:
        return num_filters * len(kernel_sizes)
    elif model_type == "cnn-seq":
        n_streams = kwargs.get("n_streams", 8)
        return num_filters * n_streams  # Multi-stream CNN: n_streams * num_filters
    elif model_type == "cnn-dilated":
        return num_filters * (len(kernel_sizes) + len(dilations))
    elif model_type == "mlp":
        return embedding_dim
    elif model_type == "resnet":
        return num_filters * len(kernel_sizes)
    elif model_type in ["transformer", "transformer-le"]:
        return kwargs.get("embedding_dim", 256)
    else:
        raise ValueError(f"Unknown model type for feature dim: {model_type}")


class MultiModel(nn.Module):
    """Ensemble of multiple models trained jointly.

    Creates N copies of a base model with different random initializations
    and trains them together. This enables efficient GPU utilization while
    maintaining ensemble diversity.

    During training, returns individual outputs for per-model loss computation.
    During inference, averages predictions across all models.
    """

    def __init__(self, model_type: str = "cnn-dilated", n_models: int = 5, **model_kwargs):
        """Initialize multi-model ensemble.

        Args:
            model_type: Type of base model to use
            n_models: Number of model copies to create
            **model_kwargs: Arguments passed to base model constructor
        """
        super().__init__()

        self.n_models = n_models
        self.model_type = model_type
        self.model_kwargs = model_kwargs

        # Create N independent model copies with different random initializations
        self.models = nn.ModuleList([get_model(model_type, **model_kwargs) for _ in range(n_models)])

    def forward(self, x: torch.Tensor, return_individual: bool = False) -> torch.Tensor:
        """Forward pass through all models.

        Args:
            x: Input tensor of shape (batch, seq_len, input_dim)
            return_individual: If True, return outputs from each model separately.
                             If False, return averaged output.

        Returns:
            If return_individual=True: tensor of shape (n_models, batch, num_labels)
            If return_individual=False: tensor of shape (batch, num_labels)
        """
        outputs = torch.stack([model(x) for model in self.models], dim=0)

        if return_individual:
            return outputs  # (n_models, batch, num_labels)
        else:
            return outputs.mean(dim=0)  # (batch, num_labels)

    def compute_loss(self, x: torch.Tensor, labels: torch.Tensor, criterion: nn.Module) -> torch.Tensor:
        """Compute combined loss for all models.

        Each model's loss is computed independently and summed.
        This preserves diversity while enabling joint training.

        Args:
            x: Input tensor
            labels: Target labels
            criterion: Loss function (e.g., BCEWithLogitsLoss)

        Returns:
            Combined loss (sum of individual model losses)
        """
        individual_outputs = self.forward(x, return_individual=True)
        total_loss = 0.0

        for i in range(self.n_models):
            model_output = individual_outputs[i]  # (batch, num_labels)
            loss = criterion(model_output, labels)
            total_loss = total_loss + loss

        return total_loss / self.n_models  # Average loss

    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        """Get averaged probability predictions.

        Args:
            x: Input tensor

        Returns:
            Averaged sigmoid probabilities from all models
        """
        with torch.no_grad():
            individual_outputs = self.forward(x, return_individual=True)
            # Apply sigmoid to each model's output, then average
            probs = torch.sigmoid(individual_outputs)  # (n_models, batch, num_labels)
            return probs.mean(dim=0)  # (batch, num_labels)


class LabelEmbeddingHead(nn.Module):
    """Label embedding head with cross-attention (inspired by TPpred-LE).

    This module implements the label embedding approach where each label is
    represented as a learnable embedding that queries the sequence features
    via cross-attention. This allows:
    1. Each label to attend to different parts of the sequence
    2. Labels to learn correlations through self-attention
    3. Function-specific classifiers for each label

    Architecture:
        - Learnable label embeddings (one per class)
        - Optional label self-attention (function-function attention)
        - Cross-attention: labels query sequence features
        - Function-specific classifiers (one linear layer per label)
    """

    def __init__(
        self,
        feature_dim: int,
        num_labels: int = NUM_LABELS,
        embed_dim: int = 128,
        num_heads: int = 4,
        dropout: float = 0.3,
        use_label_self_attention: bool = True,
    ):
        """Initialize label embedding head.

        Args:
            feature_dim: Dimension of input features from backbone
            num_labels: Number of output labels/classes
            embed_dim: Dimension of label embeddings
            num_heads: Number of attention heads
            dropout: Dropout rate
            use_label_self_attention: Whether to use self-attention among labels
                (captures label correlations like AMP <-> ABP)
        """
        super().__init__()

        self.num_labels = num_labels
        self.embed_dim = embed_dim
        self.use_label_self_attention = use_label_self_attention

        # Learnable embedding for each label (like TPpred-LE's label embedding)
        self.label_embeddings = nn.Parameter(torch.randn(num_labels, embed_dim))
        nn.init.xavier_uniform_(self.label_embeddings)

        # Project sequence features to embed_dim
        self.feature_proj = nn.Linear(feature_dim, embed_dim)

        # Optional: Label self-attention (function-function attention in TPpred-LE)
        if use_label_self_attention:
            self.label_self_attention = nn.MultiheadAttention(
                embed_dim=embed_dim,
                num_heads=num_heads,
                dropout=dropout,
                batch_first=True,
            )
            self.label_norm = nn.LayerNorm(embed_dim)

        # Cross-attention: labels query sequence features (function-residue attention)
        self.cross_attention = nn.MultiheadAttention(
            embed_dim=embed_dim, num_heads=num_heads, dropout=dropout, batch_first=True
        )
        self.cross_norm = nn.LayerNorm(embed_dim)

        # Function-specific classifiers (one per label, as in TPpred-LE)
        self.classifiers = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(embed_dim, embed_dim // 2),
                    nn.ReLU(),
                    nn.Dropout(dropout),
                    nn.Linear(embed_dim // 2, 1),
                )
                for _ in range(num_labels)
            ]
        )

        self.dropout = nn.Dropout(dropout)

    def forward(
        self, features: torch.Tensor, return_attention: bool = False
    ) -> torch.Tensor | tuple[torch.Tensor, dict]:
        """Forward pass with label embedding.

        Args:
            features: Sequence features from backbone.
                Shape: (batch, feature_dim) for pooled features
                    or (batch, seq_len, feature_dim) for sequence features
            return_attention: If True, also return attention weights for interpretability

        Returns:
            logits: Raw logits of shape (batch, num_labels)
            attention_dict: (optional) Dictionary with attention weights
        """
        batch_size = features.size(0)

        # Ensure features are 3D (batch, seq_len, feature_dim)
        if features.dim() == 2:
            features = features.unsqueeze(1)  # (batch, 1, feature_dim)

        # Project features to embed_dim
        features_proj = self.feature_proj(features)  # (batch, seq_len, embed_dim)

        # Expand label embeddings for batch
        labels = self.label_embeddings.unsqueeze(0).expand(batch_size, -1, -1)  # (batch, num_labels, embed_dim)

        attention_dict = {}

        # Optional: Label self-attention (function-function attention)
        if self.use_label_self_attention:
            labels_attn, label_weights = self.label_self_attention(labels, labels, labels, need_weights=True)
            labels = self.label_norm(labels + labels_attn)
            labels = self.dropout(labels)
            if return_attention:
                attention_dict["label_self_attention"] = label_weights

        # Cross-attention: labels query the sequence features
        label_repr, cross_weights = self.cross_attention(
            query=labels, key=features_proj, value=features_proj, need_weights=True
        )  # (batch, num_labels, embed_dim)
        label_repr = self.cross_norm(labels + label_repr)
        label_repr = self.dropout(label_repr)

        if return_attention:
            attention_dict["cross_attention"] = cross_weights

        # Function-specific predictions (each label has its own classifier)
        outputs = []
        for i, classifier in enumerate(self.classifiers):
            out = classifier(label_repr[:, i, :])  # (batch, 1)
            outputs.append(out)

        logits = torch.cat(outputs, dim=1)  # (batch, num_labels)

        if return_attention:
            return logits, attention_dict
        return logits

    def get_label_correlations(self) -> torch.Tensor:
        """Compute correlation matrix between label embeddings.

        Useful for visualizing what relationships the model has learned
        between different therapeutic peptide functions.

        Returns:
            Correlation matrix of shape (num_labels, num_labels)
        """
        with torch.no_grad():
            # Normalize embeddings
            embeddings = self.label_embeddings
            norm_emb = embeddings / embeddings.norm(dim=1, keepdim=True)
            # Compute cosine similarity
            correlation = torch.mm(norm_emb, norm_emb.t())
        return correlation


class LabelEmbeddingCNN(nn.Module):
    """CNN with label embedding for therapeutic peptide prediction.

    This model combines a CNN backbone with label embedding, implementing
    an approach similar to TPpred-LE. The CNN extracts sequence features,
    and the label embedding head uses attention to let each label query
    relevant parts of the sequence.

    Key features:
        - Multi-scale CNN feature extraction (different kernel sizes)
        - Label embeddings that learn label-specific representations
        - Cross-attention between labels and sequence positions
        - Optional label self-attention for capturing label correlations
        - Function-specific classifiers for each label
    """

    def __init__(
        self,
        num_labels: int = NUM_LABELS,
        embedding_dim: int = 64,
        num_filters: int = 128,
        kernel_sizes: tuple[int, ...] = (3, 5, 7),
        label_embed_dim: int = 128,
        num_heads: int = 4,
        dropout: float = 0.3,
        max_length: int = 50,
        input_dim: int = None,
        learned_embedding: bool = False,
        use_label_self_attention: bool = True,
        vocab_size: int = None,
        **kwargs,  # Accept extra args for compatibility
    ):
        """Initialize label embedding CNN.

        Args:
            num_labels: Number of output labels
            embedding_dim: Dimension of amino acid embeddings
            num_filters: Number of CNN filters per kernel size
            kernel_sizes: Tuple of kernel sizes for multi-scale convolution
            label_embed_dim: Dimension of label embeddings
            num_heads: Number of attention heads in label embedding
            dropout: Dropout rate
            max_length: Maximum sequence length
            input_dim: Input feature dimension (None for NUM_AMINO_ACIDS)
            learned_embedding: Use learned nn.Embedding instead of linear projection
            use_label_self_attention: Use self-attention among labels
            vocab_size: Vocabulary size for learned embedding (default: NUM_AMINO_ACIDS)
        """
        super().__init__()

        self.num_labels = num_labels
        self.max_length = max_length
        self.learned_embedding = learned_embedding
        self.input_dim = input_dim if input_dim is not None else NUM_AMINO_ACIDS
        self.vocab_size = vocab_size if vocab_size is not None else NUM_AMINO_ACIDS

        # Amino acid embedding layer
        if learned_embedding:
            self.embedding = nn.Embedding(self.vocab_size, embedding_dim, padding_idx=None)
        else:
            self.embedding = nn.Linear(self.input_dim, embedding_dim)

        # Multi-scale CNN layers (extract features at different scales)
        self.convs = nn.ModuleList(
            [nn.Conv1d(embedding_dim, num_filters, kernel_size=k, padding=k // 2) for k in kernel_sizes]
        )

        # Batch normalization for each conv
        self.batch_norms = nn.ModuleList([nn.BatchNorm1d(num_filters) for _ in kernel_sizes])

        # Feature dimension after concatenating all conv outputs
        self.feature_dim = num_filters * len(kernel_sizes)

        # Label embedding head (replaces traditional FC layers)
        self.label_head = LabelEmbeddingHead(
            feature_dim=self.feature_dim,
            num_labels=num_labels,
            embed_dim=label_embed_dim,
            num_heads=num_heads,
            dropout=dropout,
            use_label_self_attention=use_label_self_attention,
        )

        self.dropout = nn.Dropout(dropout)

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        """Extract CNN features without classification.

        Args:
            x: Input tensor (batch, seq_len, input_dim) or (batch, seq_len) for learned embedding

        Returns:
            Sequence features of shape (batch, seq_len, feature_dim)
        """
        # Embed amino acids
        x = self.embedding(x)  # (batch, seq_len, embedding_dim)

        # Transpose for conv1d: (batch, embedding_dim, seq_len)
        x = x.transpose(1, 2)

        # Apply multi-scale convolutions (keep sequence dimension)
        conv_outputs = []
        for conv, bn in zip(self.convs, self.batch_norms):
            h = conv(x)  # (batch, num_filters, seq_len)
            h = bn(h)
            h = F.relu(h)
            conv_outputs.append(h)

        # Concatenate along channel dimension: (batch, feature_dim, seq_len)
        x = torch.cat(conv_outputs, dim=1)
        x = self.dropout(x)

        # Transpose back: (batch, seq_len, feature_dim)
        x = x.transpose(1, 2)

        return x

    def forward(self, x: torch.Tensor, return_attention: bool = False) -> torch.Tensor | tuple[torch.Tensor, dict]:
        """Forward pass.

        Args:
            x: Input tensor (batch, seq_len, input_dim) or (batch, seq_len)
            return_attention: If True, return attention weights for interpretability

        Returns:
            logits: Raw logits of shape (batch, num_labels)
            attention_dict: (optional) Attention weights dictionary
        """
        # Extract sequence features
        features = self.extract_features(x)  # (batch, seq_len, feature_dim)

        # Apply label embedding head
        return self.label_head(features, return_attention=return_attention)

    def get_label_correlations(self) -> torch.Tensor:
        """Get learned correlations between labels."""
        return self.label_head.get_label_correlations()

    def get_position_importance(self, x: torch.Tensor, label_idx: int = None) -> torch.Tensor:
        """Get position importance scores via attention weights.

        Args:
            x: Input sequence tensor
            label_idx: Specific label index, or None for all labels

        Returns:
            Attention weights showing position importance per label
            Shape: (batch, num_labels, seq_len) or (batch, seq_len) if label_idx given
        """
        _, attention_dict = self.forward(x, return_attention=True)
        cross_attn = attention_dict["cross_attention"]  # (batch, num_labels, seq_len)

        if label_idx is not None:
            return cross_attn[:, label_idx, :]
        return cross_attn


class LabelEmbeddingWrapper(nn.Module):
    """Wrapper to add label embedding to any existing backbone model.

    This wrapper takes an existing model (CNN, LSTM, etc.) and replaces
    its classification head with a label embedding head. Useful for
    comparing the same backbone with and without label embedding.

    The backbone must have a way to extract features before the final
    classification layer. This wrapper handles different backbone types.
    """

    def __init__(
        self,
        backbone: nn.Module,
        feature_dim: int,
        num_labels: int = NUM_LABELS,
        label_embed_dim: int = 128,
        num_heads: int = 4,
        dropout: float = 0.3,
        use_label_self_attention: bool = True,
    ):
        """Initialize wrapper.

        Args:
            backbone: Base model (feature extractor)
            feature_dim: Dimension of features from backbone
            num_labels: Number of output labels
            label_embed_dim: Dimension of label embeddings
            num_heads: Number of attention heads
            dropout: Dropout rate
            use_label_self_attention: Use self-attention among labels
        """
        super().__init__()

        self.backbone = backbone
        self.num_labels = num_labels

        # Label embedding head
        self.label_head = LabelEmbeddingHead(
            feature_dim=feature_dim,
            num_labels=num_labels,
            embed_dim=label_embed_dim,
            num_heads=num_heads,
            dropout=dropout,
            use_label_self_attention=use_label_self_attention,
        )

    def forward(self, x: torch.Tensor, return_attention: bool = False) -> torch.Tensor | tuple[torch.Tensor, dict]:
        """Forward pass using backbone features + label embedding.

        Args:
            x: Input tensor
            return_attention: Whether to return attention weights

        Returns:
            logits and optionally attention weights
        """
        # Extract features from backbone (we need to modify this per backbone type)
        features = self._extract_backbone_features(x)

        # Apply label embedding head
        return self.label_head(features, return_attention=return_attention)

    def _extract_backbone_features(self, x: torch.Tensor) -> torch.Tensor:
        """Extract features from backbone before final classification.

        This method handles different backbone architectures.
        """
        backbone = self.backbone

        # Handle different backbone types
        if isinstance(backbone, PeptideCNNDilated):
            return self._extract_cnn_dilated_features(x)
        elif isinstance(backbone, PeptideCNN):
            return self._extract_cnn_features(x)
        elif isinstance(backbone, PeptideCNNAttention):
            return self._extract_cnn_attn_features(x)
        elif isinstance(backbone, PeptideResNet):
            return self._extract_resnet_features(x)
        elif isinstance(backbone, PeptideMLP):
            return self._extract_mlp_features(x)
        elif isinstance(backbone, PeptideTransformerEncoder):
            return self._extract_transformer_features(x)
        else:
            raise ValueError(f"Unsupported backbone type: {type(backbone)}")

    def _extract_cnn_features(self, x: torch.Tensor) -> torch.Tensor:
        """Extract features from CNN backbone (sequence-level)."""
        backbone = self.backbone

        # Embed
        x = backbone.embedding(x)
        x = x.transpose(1, 2)

        # First conv layer
        conv1_outputs = []
        for conv, bn in zip(backbone.convs1, backbone.batch_norms1):
            h = conv(x)
            h = bn(h)
            h = F.relu(h)
            conv1_outputs.append(h)

        x = torch.cat(conv1_outputs, dim=1)
        x = backbone.dropout(x)

        # Second conv layer (keep sequence dimension for attention)
        conv2_outputs = []
        for conv, bn in zip(backbone.convs2, backbone.batch_norms2):
            h = conv(x)
            h = bn(h)
            h = F.relu(h)
            conv2_outputs.append(h)

        # Concatenate: (batch, total_filters, seq_len)
        x = torch.cat(conv2_outputs, dim=1)
        x = backbone.dropout(x)

        # Transpose to (batch, seq_len, features)
        return x.transpose(1, 2)

    def _extract_cnn_dilated_features(self, x: torch.Tensor) -> torch.Tensor:
        """Extract features from CNN-Dilated backbone (sequence-level)."""
        backbone = self.backbone

        # Embed
        x = backbone.embedding(x)
        x = x.transpose(1, 2)

        # Apply all convolutions (normal + dilated)
        conv_outputs = []
        bn_idx = 0

        # Normal convolutions
        for conv in backbone.convs:
            h = conv(x)
            h = backbone.batch_norms[bn_idx](h)
            h = F.relu(h)
            conv_outputs.append(h)
            bn_idx += 1

        # Dilated convolutions
        for conv in backbone.dilated_convs:
            h = conv(x)
            h = backbone.batch_norms[bn_idx](h)
            h = F.relu(h)
            conv_outputs.append(h)
            bn_idx += 1

        # Concatenate: (batch, total_filters, seq_len)
        x = torch.cat(conv_outputs, dim=1)
        x = backbone.dropout(x)

        # Transpose to (batch, seq_len, features)
        return x.transpose(1, 2)

    def _extract_cnn_attn_features(self, x: torch.Tensor) -> torch.Tensor:
        """Extract features from CNN-Attention backbone."""
        backbone = self.backbone

        x = backbone.embedding(x)
        x = x.transpose(1, 2)

        conv_outputs = []
        for conv, bn in zip(backbone.convs, backbone.batch_norms):
            h = conv(x)
            h = bn(h)
            h = F.relu(h)
            conv_outputs.append(h)

        x = torch.cat(conv_outputs, dim=1)
        x = x.transpose(1, 2)

        # Apply self-attention
        attn_out, _ = backbone.attention(x, x, x)
        x = backbone.attention_norm(x + attn_out)
        x = backbone.dropout(x)

        return x  # (batch, seq_len, features)

    def _extract_resnet_features(self, x: torch.Tensor) -> torch.Tensor:
        """Extract features from ResNet backbone."""
        backbone = self.backbone

        x = backbone.embedding(x)
        x = x.transpose(1, 2)

        # Multi-scale convolutions
        multi_scale_out = [conv(x) for conv in backbone.multi_scale_convs]
        x_multi = torch.cat(multi_scale_out, dim=1)
        x_multi = backbone.multi_scale_bn(x_multi)
        x_multi = F.relu(x_multi)

        # Projection residual
        x_proj = backbone.proj_residual(x)
        x = x_multi + x_proj

        # Residual blocks
        for res_block in backbone.res_blocks:
            residual = x
            x = res_block(x)
            x = x + residual
            x = F.relu(x)

        return x.transpose(1, 2)  # (batch, seq_len, features)

    def _extract_mlp_features(self, x: torch.Tensor) -> torch.Tensor:
        """Extract features from MLP backbone (pooled)."""
        backbone = self.backbone

        x = backbone.embedding(x)

        # Global average pooling (loses sequence info)
        if backbone.learned_embedding:
            x = x.mean(dim=1)
        else:
            mask = (x.abs().sum(dim=-1) > 0).float().unsqueeze(-1)
            x = (x * mask).sum(dim=1) / (mask.sum(dim=1) + 1e-8)

        return x  # (batch, embedding_dim) - will be expanded by head

    def _extract_transformer_features(self, x: torch.Tensor) -> torch.Tensor:
        """Extract features from Transformer backbone (sequence-level)."""
        backbone = self.backbone

        seq_len = x.size(1)

        # Embed
        x = backbone.embedding(x)

        # Add positional encoding
        x = x + backbone.pos_encoding[:, :seq_len, :]
        x = backbone.dropout(x)

        # Transformer encoder (returns sequence-level features)
        x = backbone.transformer_encoder(x)  # (batch, seq_len, embedding_dim)

        return x  # (batch, seq_len, embedding_dim)

    def get_label_correlations(self) -> torch.Tensor:
        """Get learned correlations between labels."""
        return self.label_head.get_label_correlations()
