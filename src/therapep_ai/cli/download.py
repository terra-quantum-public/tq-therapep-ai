# Copyright (c) 2025 Roman Ellerbrock
# All rights reserved.

"""CLI entrypoint for downloading required asset files from GitHub releases."""

import argparse
import hashlib
import sys
import urllib.request
from pathlib import Path

from rich.console import Console
from rich.progress import BarColumn, DownloadColumn, Progress, TextColumn, TimeRemainingColumn, TransferSpeedColumn

console = Console(stderr=True)

_RELEASE_BASE = "https://github.com/terra-quantum-public/therapep-ai/releases/download/assets"

_MODEL_FILES = {
    "finetuned_v10.pt": "fb363f5a1c7245eb892c6a7532a5de0824bfd6e7e53273a5ea3e3d13a711c82c",
}

_DATA_FILES = {
    "peptide_statistics.json": "8bcba7122024ae7942073f7b5d449f8d778f7797989df1e8d154effe0ecb5980",
    "positive-sequences.xlsx": "b721ef90e791a5178dac07ec774a88a0c8e96a34c25c18086af353460d3b4d1c",
    "test.csv": "7e9c269e7f6ab94d7f08c392e385fd92e9c956c8ade89c6e855897713b65e14d",
    "train.csv": "4b1461934be8de246d3b0b8a0f27940ffec5832e5d1577c81365e230f79afca8",
    "val.csv": "87b10dd40fc093be152da0037d34a75d724d92c0d5c3962c1795c14b87a37f1b",
}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _download_file(filename: str, dest: Path, expected_sha256: str, force: bool) -> bool:
    if dest.exists() and not force:
        if _sha256(dest) == expected_sha256:
            console.print(f"  [dim]{filename}: already up-to-date, skipping[/dim]")
            return True
        console.print(f"  [yellow]{filename}: hash mismatch, re-downloading[/yellow]")

    url = f"{_RELEASE_BASE}/{filename}"
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".tmp")

    try:
        with urllib.request.urlopen(url) as response:
            total = int(response.headers.get("Content-Length", 0)) or None
            with Progress(
                TextColumn(f"  [blue]{filename}"),
                BarColumn(),
                DownloadColumn(),
                TransferSpeedColumn(),
                TimeRemainingColumn(),
                console=console,
            ) as progress:
                task = progress.add_task("download", total=total)
                with tmp.open("wb") as f:
                    while chunk := response.read(65536):
                        f.write(chunk)
                        progress.update(task, advance=len(chunk))

        actual = _sha256(tmp)
        if actual != expected_sha256:
            tmp.unlink(missing_ok=True)
            console.print(f"  [red]ERROR: {filename}: sha256 mismatch (got {actual[:16]}...)[/red]")
            return False

        tmp.rename(dest)
        return True
    except Exception as exc:
        tmp.unlink(missing_ok=True)
        console.print(f"  [red]ERROR: {filename}: {exc}[/red]")
        return False


def add_arguments(parser: argparse.ArgumentParser):
    parser.add_argument(
        "--models-dir",
        type=str,
        default="models",
        help="Directory for model weight files (default: models/)",
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default="data",
        help="Directory for data files (default: data/)",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download files even if they already exist with the correct hash",
    )


def run(args: argparse.Namespace):
    models_dir = Path(args.models_dir)
    data_dir = Path(args.data_dir)
    failed = []

    console.print("[bold]Downloading model files...[/bold]")
    for filename, sha256 in _MODEL_FILES.items():
        if not _download_file(filename, models_dir / filename, sha256, args.force):
            failed.append(filename)

    console.print("[bold]Downloading data files...[/bold]")
    for filename, sha256 in _DATA_FILES.items():
        if not _download_file(filename, data_dir / filename, sha256, args.force):
            failed.append(filename)

    if failed:
        console.print(f"\n[red]Failed to download: {', '.join(failed)}[/red]")
        sys.exit(1)

    console.print("\n[bold green]All files downloaded successfully.[/bold green]")
