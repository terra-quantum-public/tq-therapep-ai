# TheraPep-AI

Multi-label classification of therapeutic peptide functions from amino acid sequences. Trained on the [TheraPepDB](https://github.com/dahuilangda/TheraPepDB) dataset (54,655 therapeutic peptides, 49 functional categories).

## Installation

### CPU

```bash
pip install therapep-ai --extra-index-url https://europe-python.pkg.dev/bright-primacy-486519-b9/tq-public/simple
```

### GPU (CUDA 12.4)

**pip**
```bash
pip install torch --index-url https://download.pytorch.org/whl/cu124
pip install therapep-ai --extra-index-url https://europe-python.pkg.dev/bright-primacy-486519-b9/tq-public/simple
```

**uv**
```bash
uv pip install therapep-ai \
    --extra-index-url https://europe-python.pkg.dev/bright-primacy-486519-b9/tq-public/simple \
    --extra-index-url https://download.pytorch.org/whl/cu124
```

**poetry**
```bash
poetry source add tq-public https://europe-python.pkg.dev/bright-primacy-486519-b9/tq-public/simple
poetry source add pytorch-cu124 https://download.pytorch.org/whl/cu124
poetry add therapep-ai torch
```

## Assets

Download the following files from the [GitHub releases page](https://github.com/terra-quantum-public/therapep-ai/releases/tag/assets) and place them at the suggested paths:

| File | Description | Suggested path |
|------|-------------|----------------|
| `train.csv` | Training split (131,947 sequences) | `data/train.csv` |
| `val.csv` | Validation split (16,457 sequences) | `data/val.csv` |
| `test.csv` | Test split (16,537 sequences) | `data/test.csv` |
| `positive-sequences.xlsx` | TheraPepDB positive sequences | `data/positive-sequences.xlsx` |
| `peptide_statistics.json` | Precomputed sequence statistics for negative generation | `data/peptide_statistics.json` |
| `finetuned_v10_sparse.pt` | Pretrained model checkpoint | `models/finetuned_v10_sparse.pt` |

## Data

Each CSV (`train.csv`, `val.csv`, `test.csv`) has the following columns:

| Column | Description |
|--------|-------------|
| `Sequence` | Amino acid sequence (e.g., `GIGKFLHSAKKFGK`) |
| `Label encoding` | Binary vector of length 49 as a Python list string (e.g., `[1, 0, 0, ..., 1]`) |
| `is_therapeutic` | `True` for positive (TheraPepDB) sequences, `False` for synthetic negatives |
| `source` | Origin of the sequence (`TheraPepDB`, `synthetic_uniform`, `synthetic_markov`, etc.) |
| `Length` | Sequence length |
| `negative_type` | Type of negative generation method (empty for positives) |

The dataset contains positive therapeutic peptides from TheraPepDB and synthetic negative sequences generated using several strategies (uniform random, Markov chain, position-dependent Markov, class-frequency sampling). Negatives are non-shuffled to better approximate real non-therapeutic sequences.

### Generating Custom Negatives

To generate a new set of negative sequences with different types or ratios:

```bash
therapep-ai gen-negatives \
    --types uniform,markov,position_markov,class_frequency \
    --ratio 2.0 \
    --output data/custom_negatives/ \
    --statistics data/peptide_statistics.json \
    --positive-data data/positive-sequences.xlsx
```

## Inference

Predict therapeutic functions for peptide sequences in a FASTA file:

```bash
therapep-ai predict input.fasta --model-path models/finetuned_v10_sparse.pt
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

### Reproducing finetuned_v10

This is the exact command used to train the `finetuned_v10` model:

```bash
therapep-ai train \
    --train-data data/train.csv \
    --val-data data/val.csv \
    --test-data data/test.csv \
    --model cnn --enhanced --periodic \
    --kernel-sizes 3,5,7,9 --fc-dims 1024,512 \
    --dropout 0.1 --class-weights very_low \
    --random-position --n-models 5 \
    --data-seed 42 --epochs 80 --patience 10 \
    --output outputs/finetuned_v10.pt
```

The model converged at epoch 49 with early stopping on validation F1.

### Key training flags

| Flag | Value | Description |
|------|-------|-------------|
| `--enhanced` | | 34-dim encoding: 20 amino acid one-hot + 14 physicochemical properties |
| `--periodic` | | Circular padding (treats sequence as periodic) |
| `--kernel-sizes` | `3,5,7,9` | Multi-scale CNN kernels for pattern detection |
| `--fc-dims` | `1024,512` | Fully connected layer dimensions |
| `--dropout` | `0.1` | Dropout rate |
| `--n-models` | `5` | 5-model ensemble (jointly trained) |
| `--class-weights` | `very_low` | sqrt(neg/pos) dampening with cap=2, balances Micro/Macro F1 |
| `--random-position` | | Data augmentation: random circular shift of input position |
| `--data-seed` | `42` | Reproducible data split |

## Evaluation

Evaluate a trained model on the test set:

```bash
therapep-ai evaluate \
    --model-path models/finetuned_v10_sparse.pt \
    --data data/test.csv \
    --split test
```

## Model Architecture

The default model is a parallel multi-kernel CNN (`PeptideCNN`) with an ensemble wrapper (`MultiModel`). Input sequences are zero-padded/truncated to length 50 and encoded as 34-dimensional vectors (20 amino acid one-hot + 14 physicochemical properties).

Available architectures: `cnn`, `cnn-seq`, `cnn-dilated`, `cnn-attn`, `cnn-2d`, `cnn-stream`, `resnet`, `transformer`.

## Project Structure

```
src/
    therapep_ai/
        __init__.py       # Package exports
        data.py           # Amino acid encoding, data loading, dataloaders
        model.py          # All model architectures
        train.py          # Training loop
        predict.py        # FASTA inference
        evaluate.py       # Model evaluation
        postprocess.py    # Hierarchical label filtering
        motifs.py         # Motif vocabulary (optional, for motif-aware training)
        statistics/       # Peptide statistics and negative sequence generation
        cli/
            train.py          # CLI entrypoint: train
            predict.py        # CLI entrypoint: predict
            evaluate.py       # CLI entrypoint: evaluate
            gen_negatives.py  # CLI entrypoint: gen-negatives
```

## License

Copyright (c) 2025 Roman Ellerbrock. All rights reserved.
