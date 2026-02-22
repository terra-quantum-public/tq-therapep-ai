# TheraPep-AI

Multi-label classification of therapeutic peptide functions from amino acid sequences. Trained on the [TheraPepDB](https://github.com/dahuilangda/TheraPepDB) dataset (54,655 therapeutic peptides, 49 functional categories).

## Setup

Requires [Pixi](https://pixi.sh) (conda-based package manager).

```bash
pixi install                    # CPU only
pixi install -e cuda            # With GPU support (CUDA 12)
```

## Inference

Predict therapeutic functions for peptide sequences in a FASTA file:

```bash
pixi run predict input.fasta --model-path models/model.pt
```

Options:
- `--threshold 0.5` - Classification threshold (default: 0.5)
- `--top-k 5` - Show top K predictions per sequence
- `--output results.csv` - Write to CSV instead of stdout
- `--postprocess` - Apply hierarchical label filtering

Example FASTA input:
```
>peptide_1
GIGKFLHSAKKFGKAFVGEIMNS
>peptide_2
KWKLFKKIEKVGQNIRDGIIKAGPAVAVVGQATQIAK
```

## Training

Train a new model from a CSV dataset with columns `Sequence` and `Label encoding` (binary vector of length 49):

```bash
# Single CSV (auto-split into train/val/test)
pixi run -e cuda train \
    --data data/combined_dataset.csv \
    --model cnn --enhanced \
    --kernel-sizes 3,5,7,9 --fc-dims 1024,512 \
    --dropout 0.1 --class-weights very_low \
    --random-position --n-models 5 \
    --data-seed 42 --epochs 80 --patience 10 \
    --output outputs/model.pt

# Pre-split data
pixi run -e cuda train \
    --train-data data/train.csv \
    --val-data data/val.csv \
    --test-data data/test.csv \
    --model cnn --enhanced \
    --kernel-sizes 3,5,7,9 --fc-dims 1024,512 \
    --dropout 0.1 --class-weights very_low \
    --random-position --n-models 5 \
    --epochs 80 --patience 10 \
    --output outputs/model.pt
```

Key flags:
- `--enhanced` - Use 34-dim encoding (one-hot + physicochemical properties)
- `--kernel-sizes 3,5,7,9` - Multi-scale CNN kernels
- `--fc-dims 1024,512` - Fully connected layer dimensions
- `--n-models 5` - Train a 5-model ensemble
- `--class-weights very_low` - Balance Micro/Macro F1
- `--random-position` - Data augmentation for position invariance

## Evaluation

Evaluate a trained model:

```bash
pixi run evaluate --model outputs/model.pt --data data/combined_dataset.csv
```

## Model Architecture

The default model is a parallel multi-kernel CNN (`PeptideCNN`) with an ensemble wrapper (`MultiModel`). Input sequences are zero-padded/truncated to length 50 and encoded as 34-dimensional vectors (20 amino acid one-hot + 14 physicochemical properties).

Available architectures: `cnn`, `cnn-seq`, `cnn-dilated`, `cnn-attn`, `cnn-2d`, `cnn-stream`, `resnet`, `transformer`.

## Project Structure

```
therapep_ai/
    __init__.py       # Package metadata
    data.py           # Amino acid encoding, data loading, dataloaders
    model.py          # All model architectures
    train.py          # Training loop with CLI
    predict.py        # FASTA inference with CLI
    evaluate.py       # Model evaluation with CLI
    postprocess.py    # Hierarchical label filtering
    motifs.py         # Motif vocabulary (optional, for motif-aware training)
pixi.toml             # Dependencies and tasks
```

## License

Copyright (c) 2025 Roman Ellerbrock. All rights reserved.
