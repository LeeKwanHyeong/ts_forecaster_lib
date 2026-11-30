"""Allocate readable, non-overwriting output directories for model notebooks."""

from datetime import datetime
from itertools import count
from pathlib import Path


def create_run_directory(checkpoint_root: Path, *, started_at: datetime | None = None) -> Path:
    """Reserve an unused run directory using the local start time to the second."""
    stamp = (started_at or datetime.now()).strftime("%Y-%m-%d_%H-%M-%S")
    checkpoint_root.mkdir(parents=True, exist_ok=True)
    for number in count(1):
        name = stamp if number == 1 else f"{stamp}_{number:02d}"
        run_dir = checkpoint_root / name
        try:
            run_dir.mkdir()
        except FileExistsError:
            continue
        return run_dir
