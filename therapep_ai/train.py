# Copyright (c) 2025 Roman Ellerbrock
# All rights reserved.

"""Training script for peptide function prediction."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
from sklearn.metrics import f1_score
from rich.progress import Progress, SpinnerColumn, BarColumn, TextColumn, TimeElapsedColumn, MofNCompleteColumn
from rich.table import Table
from rich.console import Console
from rich.panel import Panel

console = Console()

from .data import load_data, load_split_data, create_dataloaders, get_encoding_dim, get_dataset_info
from .model import get_model, MultiModel
from .motifs import MotifVocabulary, create_motif_dataloaders


def train_epoch(
    model: nn.Module,
    train_loader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    is_multimodel: bool = False,
    progress: Progress = None,
    task_id: int = None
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
        if hasattr(model, 'get_l1_loss'):
            loss = loss + model.get_l1_loss()

        loss.backward()
        optimizer.step()

        total_loss += loss.item()

        if progress and task_id is not None:
            progress.update(task_id, advance=1)

    return total_loss / len(train_loader)


def validate(
    model: nn.Module,
    val_loader,
    criterion: nn.Module,
    device: torch.device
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
    micro_f1 = f1_score(y_true, y_pred, average='micro', zero_division=0)
    macro_f1 = f1_score(y_true, y_pred, average='macro', zero_division=0)

    return avg_loss, accuracy, micro_f1, macro_f1


def main():
    parser = argparse.ArgumentParser(description="Train peptide function predictor")
    parser.add_argument("--data", type=str, default=None, help="Path to combined data file (will be split using --data-seed)")
    parser.add_argument("--train-data", type=str, default=None, help="Path to pre-split training data CSV")
    parser.add_argument("--val-data", type=str, default=None, help="Path to pre-split validation data CSV")
    parser.add_argument("--test-data", type=str, default=None, help="Path to pre-split test data CSV (optional)")
    parser.add_argument("--model", type=str, default="cnn", choices=["cnn", "cnn-sparse", "cnn-streams", "cnn-seq", "cnn-dilated", "cnn-2d", "cnn-2d-pairwise", "cnn-attn", "mlp", "resnet", "transformer", "transformer-le", "tppred-copy"])
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--output", type=str, default="outputs/model.pt", help="Output model path")
    parser.add_argument("--checkpoint-every", type=int, default=5, help="Save checkpoint every N epochs")
    parser.add_argument("--metrics-file", type=str, default="outputs/metrics.json", help="Output metrics JSON file")
    parser.add_argument("--resume", type=str, default=None, help="Resume training from checkpoint path")
    # CNN architecture hyperparameters
    parser.add_argument("--embedding-dim", type=int, default=64, help="Embedding dimension")
    parser.add_argument("--num-filters", type=int, default=128, help="Number of CNN filters per kernel size (layer 1)")
    parser.add_argument("--num-filters2", type=int, default=None, help="Number of CNN filters for layer 2 (defaults to --num-filters)")
    parser.add_argument("--kernel-sizes", type=str, default="3,5,7", help="Comma-separated kernel sizes")
    parser.add_argument("--fc-dims", type=str, default="256,128", help="Comma-separated FC layer dimensions")
    parser.add_argument("--dropout", type=float, default=0.3, help="Dropout rate")
    parser.add_argument("--pooling", type=str, default="max", choices=["max", "mean", "max+mean"],
                        help="Pooling strategy: max (default), mean, or max+mean (concatenated)")
    parser.add_argument("--dilations", type=str, default="2,4", help="Comma-separated dilation rates for cnn-dilated model")
    # L1 regularization for sparse CNN (cnn-sparse)
    parser.add_argument("--l1-lambda", type=float, default=1e-4, help="L1 regularization strength for cnn-sparse model")
    parser.add_argument("--l1-target", type=str, default="activations", choices=["activations", "weights"],
                        help="L1 regularization target: 'activations' (neuron outputs) or 'weights'")
    # Input masking for sparse CNN (cnn-sparse) - hides contiguous input regions
    parser.add_argument("--input-mask-prob", type=float, default=0.0,
                        help="Probability of applying input masking during training (0=disabled, default)")
    parser.add_argument("--input-mask-size", type=int, default=2,
                        help="Size of contiguous regions to mask in input sequence (default: 2)")
    parser.add_argument("--input-mask-count", type=int, default=3,
                        help="Number of regions to mask per sequence when masking is applied (default: 3)")
    # CNN-2D specific hyperparameters
    parser.add_argument("--n-copies", type=int, default=4, help="Number of copies per kernel size for cnn-2d model")
    parser.add_argument("--conv2d-channels", type=str, default="128,256", help="Comma-separated 2D conv channel sizes for cnn-2d models")
    parser.add_argument("--conv2d-kernels", type=str, default="3,3", help="Comma-separated 2D conv kernel sizes for cnn-2d models")
    parser.add_argument("--interaction", type=str, default="mult", choices=["add", "mult", "diff", "dot", "all"],
                        help="Pairwise interaction type for cnn-2d-pairwise: add, mult, diff, dot, or all")
    parser.add_argument("--patience", type=int, default=10, help="Early stopping patience (epochs without improvement)")
    parser.add_argument("--early-stop-metric", type=str, default="f1", choices=["f1", "loss"],
                        help="Metric for early stopping: 'f1' (micro F1, higher=better) or 'loss' (lower=better)")
    parser.add_argument("--seed", type=int, default=None, help="Random seed for model initialization")
    parser.add_argument("--data-seed", type=int, default=42, help="Random seed for train/val/test split (default: 42)")
    parser.add_argument("--enhanced", action="store_true",
                        help="Use enhanced encoding with physicochemical properties (34 dim instead of 20)")
    parser.add_argument("--learned-embedding", action="store_true",
                        help="Use learned nn.Embedding instead of fixed encoding (mutually exclusive with --enhanced)")
    parser.add_argument("--n-models", type=int, default=1,
                        help="Number of models to train jointly (MultiModel ensemble, default: 1 = single model)")
    # Label embedding arguments (TPpred-LE inspired)
    parser.add_argument("--label-embedding", action="store_true",
                        help="Use label embedding with cross-attention (inspired by TPpred-LE)")
    parser.add_argument("--label-embed-dim", type=int, default=128,
                        help="Dimension of label embeddings (default: 128)")
    parser.add_argument("--label-num-heads", type=int, default=4,
                        help="Number of attention heads for label embedding (default: 4)")
    parser.add_argument("--no-label-self-attention", action="store_true",
                        help="Disable self-attention among labels (function-function attention)")
    parser.add_argument("--class-weights", type=str, default="medium",
                        choices=["no", "very_low", "low", "low_medium", "medium", "strong"],
                        help="Class weighting for BCE loss: "
                             "no=equal weights, "
                             "very_low=sqrt+cap2, "
                             "low=sqrt+cap5, "
                             "low_medium=sqrt+cap7, "
                             "medium=sqrt+cap10 (default), "
                             "strong=sqrt+cap15")
    parser.add_argument("--random-position", action="store_true",
                        help="Randomly place sequences at different positions during training "
                             "to improve position invariance (eliminates N-terminal bias)")
    parser.add_argument("--periodic", action="store_true",
                        help="Use periodic/circular positioning and convolutions. "
                             "When combined with --random-position, sequences can start at any position "
                             "and wrap around. CNN uses circular padding to read motifs across boundaries.")
    # Motif embedding arguments
    parser.add_argument("--motif-embedding", action="store_true",
                        help="Use motif-based tokenization with learned embeddings. "
                             "Discovers common motifs from training data and uses them as tokens.")
    parser.add_argument("--motif-vocab", type=str, default=None,
                        help="Path to pre-computed motif vocabulary JSON. If not provided, "
                             "vocabulary will be discovered from training data.")
    parser.add_argument("--motif-min-support", type=float, default=0.01,
                        help="Minimum fraction of sequences containing a motif (default: 0.01 = 1%%)")
    parser.add_argument("--motif-max-motifs", type=int, default=100,
                        help="Maximum number of motifs to include in vocabulary (default: 100)")
    parser.add_argument("--motif-min-length", type=int, default=4,
                        help="Minimum motif length (default: 4)")
    parser.add_argument("--motif-max-length", type=int, default=10,
                        help="Maximum motif length (default: 10)")
    args = parser.parse_args()

    # Parse kernel sizes, FC dims, and dilations
    args.kernel_sizes = tuple(int(k) for k in args.kernel_sizes.split(","))
    args.fc_dims = tuple(int(d) for d in args.fc_dims.split(","))
    args.dilations = tuple(int(d) for d in args.dilations.split(","))

    # Generate model seed if not provided (data seed has default of 42)
    import random
    if args.seed is None:
        args.seed = random.randint(0, 2**32 - 1)
        console.print(f"[dim]Generated model seed: {args.seed}[/dim]")

    # Load checkpoint if resuming
    resume_checkpoint = None
    start_epoch = 0
    if args.resume:
        console.print(f"[dim]Resuming from checkpoint: {args.resume}[/dim]")
        resume_checkpoint = torch.load(args.resume, weights_only=False)
        # Override model type and hyperparameters from checkpoint
        args.model = resume_checkpoint.get("model_type", args.model)
        if "model_hparams" in resume_checkpoint:
            hparams = resume_checkpoint["model_hparams"]
            args.embedding_dim = hparams.get("embedding_dim", args.embedding_dim)
            args.num_filters = hparams.get("num_filters", args.num_filters)
            args.kernel_sizes = hparams.get("kernel_sizes", args.kernel_sizes)
            args.fc_dims = hparams.get("fc_dims", args.fc_dims)
            args.dropout = hparams.get("dropout", args.dropout)
            args.dilations = hparams.get("dilations", args.dilations)
            # input_dim is derived from enhanced flag, which is restored below
        if "enhanced" in resume_checkpoint:
            args.enhanced = resume_checkpoint["enhanced"]
        if "n_models" in resume_checkpoint:
            args.n_models = resume_checkpoint["n_models"]
        if "random_position" in resume_checkpoint:
            args.random_position = resume_checkpoint["random_position"]
        if "periodic" in resume_checkpoint:
            args.periodic = resume_checkpoint["periodic"]
        start_epoch = resume_checkpoint["epoch"] + 1
        console.print(f"[dim]Resuming from epoch {start_epoch}[/dim]")

    # Device
    if torch.backends.mps.is_available():
        device = torch.device("mps")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")

    # Load data - either from pre-split files or combined file with splitting
    with console.status("[bold blue]Loading data..."):
        if args.train_data and args.val_data:
            # Use pre-split data files
            train_df, val_df, test_df = load_split_data(
                args.train_data, args.val_data, test_path=args.test_data
            )
            console.print(f"[dim]Using pre-split data: train={args.train_data}, val={args.val_data}[/dim]")
            if args.test_data:
                console.print(f"[dim]Test data: {args.test_data}[/dim]")
        elif args.data:
            # Use combined file with splitting
            train_df, val_df, test_df = load_data(args.data, random_state=args.data_seed)
            console.print(f"[dim]Data split seed: {args.data_seed}[/dim]")
        else:
            # Default to combined dataset
            train_df, val_df, test_df = load_data("data/combined_dataset.csv", random_state=args.data_seed)
            console.print(f"[dim]Using default data with split seed: {args.data_seed}[/dim]")

    # Compute dataset info (paths and hashes) for reproducibility tracking
    if args.train_data and args.val_data:
        dataset_info = get_dataset_info(
            train_path=args.train_data,
            val_path=args.val_data,
            test_path=args.test_data
        )
    elif args.data:
        dataset_info = get_dataset_info(data_path=args.data)
    else:
        dataset_info = get_dataset_info(data_path="data/combined_dataset.csv")

    # Now set model initialization seed (after data loading to keep seeds independent)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    console.print(f"[dim]Model seed: {args.seed}[/dim]")

    # Handle learned embedding (mutually exclusive with enhanced)
    learned_embedding = getattr(args, 'learned_embedding', False)
    motif_embedding = getattr(args, 'motif_embedding', False)

    if motif_embedding:
        # Motif embedding takes precedence
        if learned_embedding:
            console.print("[yellow]Warning: --motif-embedding overrides --learned-embedding[/yellow]")
        if args.enhanced:
            console.print("[yellow]Warning: --motif-embedding overrides --enhanced[/yellow]")
        learned_embedding = True  # Motif embedding uses learned embeddings
        args.enhanced = False
    elif learned_embedding and args.enhanced:
        console.print("[yellow]Warning: --learned-embedding and --enhanced are mutually exclusive. Using learned embedding.[/yellow]")
        args.enhanced = False

    # Get input dimension based on encoding type (not used for learned embedding)
    input_dim = None if learned_embedding else get_encoding_dim(enhanced=args.enhanced)

    # Infer number of labels from the dataset
    sample_labels = train_df["labels"].iloc[0]
    num_labels = len(sample_labels)
    console.print(f"[dim]Number of labels: {num_labels}[/dim]")

    # Handle motif vocabulary
    motif_vocab = None
    vocab_size = None
    if motif_embedding:
        if args.motif_vocab:
            # Load pre-computed vocabulary
            console.print(f"[dim]Loading motif vocabulary from {args.motif_vocab}[/dim]")
            motif_vocab = MotifVocabulary.load(args.motif_vocab)
        else:
            # Discover motifs from training data
            with console.status("[bold blue]Discovering motifs from training data..."):
                motif_vocab = MotifVocabulary.from_sequences(
                    train_df["Sequence"].tolist(),
                    min_length=args.motif_min_length,
                    max_length=args.motif_max_length,
                    min_support=args.motif_min_support,
                    max_motifs=args.motif_max_motifs
                )
            # Save vocabulary alongside model
            vocab_path = Path(args.output).with_suffix(".vocab.json")
            motif_vocab.save(vocab_path)
            console.print(f"[dim]Saved motif vocabulary to {vocab_path}[/dim]")

        vocab_size = motif_vocab.vocab_size
        console.print(f"[dim]Motif vocabulary: {motif_vocab.num_motifs} motifs, {vocab_size} total tokens[/dim]")

    # Create dataloaders
    random_position = getattr(args, 'random_position', False)
    periodic = getattr(args, 'periodic', False)
    if motif_embedding:
        train_loader, val_loader, test_loader = create_motif_dataloaders(
            train_df, val_df, test_df,
            vocab=motif_vocab,
            batch_size=args.batch_size,
            random_position=random_position
        )
    else:
        train_loader, val_loader, test_loader = create_dataloaders(
            train_df, val_df, test_df, batch_size=args.batch_size,
            enhanced=args.enhanced, learned_embedding=learned_embedding,
            random_position=random_position,
            periodic=periodic
        )

    # Model hyperparameters
    model_kwargs = {
        "embedding_dim": args.embedding_dim,
        "num_filters": args.num_filters,
        "num_filters2": args.num_filters2,
        "kernel_sizes": args.kernel_sizes,
        "fc_dims": args.fc_dims,
        "dropout": args.dropout,
        "input_dim": input_dim,
        "num_labels": num_labels,
        "learned_embedding": learned_embedding,
        "pooling": args.pooling,
        "circular_padding": periodic,  # Use circular padding when periodic mode is enabled
    }
    if vocab_size is not None:
        model_kwargs["vocab_size"] = vocab_size
    # Single-layer models that don't support num_filters2/pooling
    single_layer_models = ["cnn-dilated", "cnn-2d", "cnn-attn", "cnn-stream"]
    if args.model in single_layer_models:
        model_kwargs.pop("num_filters2", None)
        model_kwargs.pop("pooling", None)
    if args.model == "cnn-dilated":
        model_kwargs["dilations"] = args.dilations
    if args.model == "cnn-2d":
        model_kwargs["n_copies"] = args.n_copies
        model_kwargs["conv2d_channels"] = tuple(int(x) for x in args.conv2d_channels.split(","))
        model_kwargs["conv2d_kernels"] = tuple(int(x) for x in args.conv2d_kernels.split(","))
    if args.model == "cnn-2d-pairwise":
        model_kwargs["interaction"] = args.interaction
        model_kwargs["conv2d_channels"] = tuple(int(x) for x in args.conv2d_channels.split(","))
        model_kwargs["conv2d_kernels"] = tuple(int(x) for x in args.conv2d_kernels.split(","))
    if args.model == "cnn-sparse":
        model_kwargs["l1_lambda"] = args.l1_lambda
        model_kwargs["l1_target"] = args.l1_target
        model_kwargs["input_mask_prob"] = args.input_mask_prob
        model_kwargs["input_mask_size"] = args.input_mask_size
        model_kwargs["input_mask_count"] = args.input_mask_count

    # Add label embedding parameters if enabled
    label_embedding = getattr(args, 'label_embedding', False)
    if label_embedding:
        model_kwargs["label_embed_dim"] = args.label_embed_dim
        model_kwargs["num_heads"] = args.label_num_heads
        model_kwargs["use_label_self_attention"] = not args.no_label_self_attention

    # Create single model or MultiModel ensemble
    if args.n_models > 1:
        model = MultiModel(
            model_type=args.model,
            n_models=args.n_models,
            **model_kwargs
        ).to(device)
    else:
        model = get_model(args.model, label_embedding=label_embedding, **model_kwargs).to(device)

    is_multimodel = args.n_models > 1

    # Compute class weights based on selected mode
    class_weight_mode = getattr(args, 'class_weights', 'low')
    if class_weight_mode == "no":
        pos_weight = None
    else:
        train_labels = np.stack(train_df["labels"].values)
        pos_counts = train_labels.sum(axis=0)
        neg_counts = len(train_labels) - pos_counts
        ratio = neg_counts / (pos_counts + 1e-6)  # avoid div by zero

        if class_weight_mode == "very_low":
            # Sqrt dampening + very mild cap at 2
            pos_weight = np.sqrt(ratio)
            pos_weight = np.clip(pos_weight, 1.0, 2.0)
        elif class_weight_mode == "low":
            # Sqrt dampening + mild cap at 5
            pos_weight = np.sqrt(ratio)
            pos_weight = np.clip(pos_weight, 1.0, 5.0)
        elif class_weight_mode == "low_medium":
            # Sqrt dampening + cap at 7
            pos_weight = np.sqrt(ratio)
            pos_weight = np.clip(pos_weight, 1.0, 7.0)
        elif class_weight_mode == "medium":
            # Sqrt dampening + cap at 10 (original default)
            pos_weight = np.sqrt(ratio)
            pos_weight = np.clip(pos_weight, 1.0, 10.0)
        elif class_weight_mode == "strong":
            # Sqrt dampening + higher cap at 15
            pos_weight = np.sqrt(ratio)
            pos_weight = np.clip(pos_weight, 1.0, 15.0)
        else:
            raise ValueError(f"Unknown class weight mode: {class_weight_mode}")

        pos_weight = torch.tensor(pos_weight, dtype=torch.float32).to(device)

    # Display configuration panel
    config_table = Table(show_header=False, box=None)
    config_table.add_column("Key", style="dim")
    config_table.add_column("Value")
    model_name = f"{args.n_models}x {args.model}" if args.n_models > 1 else args.model
    if label_embedding:
        model_name = f"{model_name} + LE"
    config_table.add_row("Model", f"[bold]{model_name}[/bold]")
    config_table.add_row("Device", str(device))
    config_table.add_row("Parameters", f"{sum(p.numel() for p in model.parameters()):,}")
    test_info = f" | Test: {len(test_df)}" if test_df is not None else ""
    config_table.add_row("Data", f"Train: {len(train_df)} | Val: {len(val_df)}{test_info}")
    config_table.add_row("Batch size", str(args.batch_size))
    config_table.add_row("Learning rate", f"{args.lr:.0e}")
    config_table.add_row("Epochs", f"{args.epochs} (patience: {args.patience})")
    early_stop_desc = "micro F1 (higher=better)" if args.early_stop_metric == "f1" else "loss (lower=better)"
    config_table.add_row("Early stop", early_stop_desc)
    if motif_embedding:
        config_table.add_row("Encoding", f"Motif embedding ({motif_vocab.num_motifs} motifs, {vocab_size} tokens)")
    elif learned_embedding:
        config_table.add_row("Encoding", "Learned embedding (nn.Embedding)")
    elif args.enhanced:
        config_table.add_row("Encoding", f"Enhanced (dim={input_dim})")
    if label_embedding:
        le_desc = f"dim={args.label_embed_dim}, heads={args.label_num_heads}"
        if not args.no_label_self_attention:
            le_desc += ", self-attn"
        config_table.add_row("Label Embed", le_desc)
    config_table.add_row("Data Seed", str(args.data_seed))
    if args.seed is not None:
        config_table.add_row("Model Seed", str(args.seed))
    weight_desc = {"no": "BCE (equal)", "very_low": "wBCE (sqrt, cap=2)", "low": "wBCE (sqrt, cap=5)", "low_medium": "wBCE (sqrt, cap=7)", "medium": "wBCE (sqrt, cap=10)", "strong": "wBCE (sqrt, cap=15)"}
    config_table.add_row("Loss", weight_desc[class_weight_mode])
    if random_position:
        config_table.add_row("Augmentation", "Random position (position invariance)")
    if args.model == "cnn-sparse":
        sparse_desc = f"L1={args.l1_lambda} ({args.l1_target})"
        if args.input_mask_prob > 0:
            sparse_desc += f", mask={args.input_mask_prob:.0%} (size={args.input_mask_size}, count={args.input_mask_count})"
        config_table.add_row("Sparsity", sparse_desc)
    console.print(Panel(config_table, title="[bold]Training Configuration[/bold]", border_style="blue"))

    # Loss and optimizer
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=1e-5)

    # Early stopping metric configuration
    use_f1_stopping = args.early_stop_metric == "f1"
    scheduler_mode = "max" if use_f1_stopping else "min"
    scheduler = ReduceLROnPlateau(optimizer, mode=scheduler_mode, factor=0.5, patience=5)

    # Load model and optimizer state if resuming
    # For F1: higher is better, so start at -inf; for loss: lower is better, start at +inf
    best_val_metric = float("-inf") if use_f1_stopping else float("inf")
    if resume_checkpoint:
        model.load_state_dict(resume_checkpoint["model_state_dict"])
        optimizer.load_state_dict(resume_checkpoint["optimizer_state_dict"])
        if use_f1_stopping:
            best_val_metric = resume_checkpoint.get("val_micro_f1", float("-inf"))
            console.print(f"[dim]Loaded checkpoint (best val F1: {best_val_metric:.4f})[/dim]")
        else:
            best_val_metric = resume_checkpoint.get("val_loss", float("inf"))
            console.print(f"[dim]Loaded checkpoint (best val loss: {best_val_metric:.4f})[/dim]")

    # Training loop
    patience_counter = 0
    max_patience = args.patience

    # History tracking - load existing if resuming
    metrics_path = Path(args.metrics_file)
    if resume_checkpoint and metrics_path.exists():
        with open(metrics_path) as f:
            history = json.load(f)
        # Update max_epochs in config
        history["config"]["max_epochs"] = args.epochs
        console.print(f"[dim]Loaded existing metrics ({len(history['train_loss'])} epochs)[/dim]")
    else:
        history = {
            "train_loss": [],
            "train_acc": [],
            "train_micro_f1": [],
            "train_macro_f1": [],
            "val_loss": [],
            "val_acc": [],
            "val_micro_f1": [],
            "val_macro_f1": [],
            "lr": [],
            "config": {
                "model": args.model,
                "batch_size": args.batch_size,
                "initial_lr": args.lr,
                "max_epochs": args.epochs,
                "seed": args.seed,
                "data_seed": args.data_seed,
                "class_weights": class_weight_mode,
                "random_position": random_position,
                "periodic": periodic,
                "motif_embedding": motif_embedding,
            }
        }

    # Create checkpoints directory
    checkpoint_dir = Path("outputs/checkpoints")
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    for epoch in range(start_epoch, args.epochs):
        # Training step with progress bar
        with Progress(
            SpinnerColumn(),
            TextColumn("[bold blue]Epoch {task.fields[epoch]}/{task.fields[epochs]}"),
            BarColumn(bar_width=40),
            MofNCompleteColumn(),
            TextColumn("•"),
            TimeElapsedColumn(),
            console=console,
            transient=True
        ) as progress:
            task = progress.add_task(
                "Training",
                total=len(train_loader),
                epoch=epoch + 1,
                epochs=args.epochs
            )
            train_epoch(model, train_loader, criterion, optimizer, device, is_multimodel, progress, task)

        # Evaluate on train and val sets (with dropout disabled for fair comparison)
        with console.status("[bold green]Evaluating..."):
            train_loss, train_acc, train_micro_f1, train_macro_f1 = validate(model, train_loader, criterion, device)
            val_loss, val_acc, val_micro_f1, val_macro_f1 = validate(model, val_loader, criterion, device)

        # Step scheduler based on the chosen metric
        scheduler_metric = val_micro_f1 if use_f1_stopping else val_loss
        scheduler.step(scheduler_metric)
        current_lr = optimizer.param_groups[0]["lr"]

        # Track metrics
        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["train_micro_f1"].append(train_micro_f1)
        history["train_macro_f1"].append(train_macro_f1)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)
        history["val_micro_f1"].append(val_micro_f1)
        history["val_macro_f1"].append(val_macro_f1)
        history["lr"].append(current_lr)

        # Display compact epoch summary
        # Determine if this is the best epoch based on the chosen metric
        if use_f1_stopping:
            is_best = val_micro_f1 > best_val_metric
            val_f1_str = f"[bold green]{val_micro_f1:.3f}[/bold green]" if is_best else f"{val_micro_f1:.3f}"
            console.print(
                f"[dim]Epoch {epoch + 1:3d}/{args.epochs}[/dim] │ "
                f"Train: loss={train_loss:.4f} F1={train_micro_f1:.3f}/{train_macro_f1:.3f} │ "
                f"Val: loss={val_loss:.4f} F1={val_f1_str}/{val_macro_f1:.3f} │ "
                f"LR={current_lr:.1e}"
            )
        else:
            is_best = val_loss < best_val_metric
            val_loss_str = f"[bold green]{val_loss:.4f}[/bold green]" if is_best else f"{val_loss:.4f}"
            console.print(
                f"[dim]Epoch {epoch + 1:3d}/{args.epochs}[/dim] │ "
                f"Train: loss={train_loss:.4f} F1={train_micro_f1:.3f}/{train_macro_f1:.3f} │ "
                f"Val: loss={val_loss_str} F1={val_micro_f1:.3f}/{val_macro_f1:.3f} │ "
                f"LR={current_lr:.1e}"
            )

        # Model hyperparameters to save
        model_hparams = {
            "embedding_dim": args.embedding_dim,
            "num_filters": args.num_filters,
            "kernel_sizes": args.kernel_sizes,
            "fc_dims": args.fc_dims,
            "dropout": args.dropout,
            "seed": args.seed,
            "data_seed": args.data_seed,
            "input_dim": get_encoding_dim(enhanced=args.enhanced),
            "num_labels": num_labels,
            "circular_padding": periodic,  # For circular/periodic convolutions
        }
        # Only include dilations for cnn-dilated model
        if args.model == "cnn-dilated":
            model_hparams["dilations"] = args.dilations
        # Include CNN-2D specific parameters
        if args.model == "cnn-2d":
            model_hparams["n_copies"] = args.n_copies
            model_hparams["conv2d_channels"] = tuple(int(x) for x in args.conv2d_channels.split(","))
            model_hparams["conv2d_kernels"] = tuple(int(x) for x in args.conv2d_kernels.split(","))
        if args.model == "cnn-2d-pairwise":
            model_hparams["interaction"] = args.interaction
            model_hparams["conv2d_channels"] = tuple(int(x) for x in args.conv2d_channels.split(","))
            model_hparams["conv2d_kernels"] = tuple(int(x) for x in args.conv2d_kernels.split(","))
        # Include L1 regularization and input masking parameters for sparse model
        if args.model == "cnn-sparse":
            model_hparams["l1_lambda"] = args.l1_lambda
            model_hparams["l1_target"] = args.l1_target
            model_hparams["input_mask_prob"] = args.input_mask_prob
            model_hparams["input_mask_size"] = args.input_mask_size
            model_hparams["input_mask_count"] = args.input_mask_count
        # Include label embedding parameters if enabled
        if label_embedding:
            model_hparams["label_embed_dim"] = args.label_embed_dim
            model_hparams["num_heads"] = args.label_num_heads
            model_hparams["use_label_self_attention"] = not args.no_label_self_attention
        # Include motif embedding parameters if enabled
        if motif_embedding:
            model_hparams["vocab_size"] = vocab_size

        # Save checkpoint every N epochs
        if (epoch + 1) % args.checkpoint_every == 0:
            checkpoint_path = checkpoint_dir / f"checkpoint_epoch_{epoch + 1}.pt"
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_loss": val_loss,
                "model_type": args.model,
                "model_hparams": model_hparams,
                "enhanced": args.enhanced,
                "learned_embedding": learned_embedding,
                "label_embedding": label_embedding,
                "n_models": args.n_models,
                "random_position": random_position,
                "periodic": periodic,
                "motif_embedding": motif_embedding,
                "dataset_info": dataset_info,
            }, checkpoint_path)
            console.print(f"  [dim]Saved checkpoint: {checkpoint_path}[/dim]")

        # Checkpoint data (reused for best and latest)
        checkpoint_data = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "val_loss": val_loss,
            "val_micro_f1": val_micro_f1,
            "model_type": args.model,
            "model_hparams": model_hparams,
            "enhanced": args.enhanced,
            "learned_embedding": learned_embedding,
            "label_embedding": label_embedding,
            "n_models": args.n_models,
            "early_stop_metric": args.early_stop_metric,
            "random_position": random_position,
            "periodic": periodic,
            "motif_embedding": motif_embedding,
            "dataset_info": dataset_info,
        }

        # Always save latest checkpoint (for resuming from last epoch)
        latest_path = Path(args.output).with_suffix(".latest.pt")
        torch.save(checkpoint_data, latest_path)

        # Save best model (for inference) - is_best was already computed above
        if is_best:
            best_val_metric = val_micro_f1 if use_f1_stopping else val_loss
            torch.save(checkpoint_data, args.output)
            metric_name = "F1" if use_f1_stopping else "loss"
            console.print(f"  [bold green]★ New best model saved! (val {metric_name}: {best_val_metric:.4f})[/bold green]")
            patience_counter = 0
        else:
            patience_counter += 1

        # Early stopping
        if patience_counter >= max_patience:
            console.print(f"\n[yellow]Early stopping after {epoch + 1} epochs[/yellow]")
            break

    # Final evaluation with best model
    console.print("\n[bold]Final evaluation with best model...[/bold]")
    checkpoint = torch.load(args.output, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])

    # Add metadata to history
    history["best_epoch"] = checkpoint["epoch"] + 1
    history["total_epochs"] = len(history["train_loss"])

    if test_loader is not None:
        with console.status("[bold green]Running test evaluation..."):
            best_test_loss, best_test_acc, best_test_micro_f1, best_test_macro_f1 = validate(model, test_loader, criterion, device)

        # Display final results
        final_table = Table(title="Final Test Results", show_header=True, header_style="bold magenta")
        final_table.add_column("Metric", style="dim")
        final_table.add_column("Value", justify="right")
        final_table.add_row("Loss", f"{best_test_loss:.4f}")
        final_table.add_row("Micro F1", f"[bold]{best_test_micro_f1:.4f}[/bold]")
        final_table.add_row("Macro F1", f"[bold]{best_test_macro_f1:.4f}[/bold]")
        final_table.add_row("Accuracy", f"{best_test_acc:.4f}")
        console.print(final_table)

        history["best_model_test_loss"] = best_test_loss
        history["best_model_test_acc"] = best_test_acc
        history["best_model_test_micro_f1"] = best_test_micro_f1
        history["best_model_test_macro_f1"] = best_test_macro_f1
    else:
        console.print("[dim]No test data provided - skipping test evaluation[/dim]")
        console.print("[dim]Use comprehensive_eval.py for evaluation on test sets[/dim]")

    # Save metrics to JSON
    with open(args.metrics_file, "w") as f:
        json.dump(history, f, indent=2)
    console.print(f"\n[dim]Metrics saved to: {args.metrics_file}[/dim]")


if __name__ == "__main__":
    main()
