"""Atomic checkpoint saving with retention, and loading of the newest valid checkpoint."""

import logging
import os
import re
from pathlib import Path
from typing import Any

import torch

log = logging.getLogger(__name__)

CHECKPOINT_PATTERN = re.compile(r"^step_(\d{8})\.pt$")
REQUIRED_KEYS = {"model", "optimizer", "epoch", "step_in_epoch", "global_step", "format_version"}
FORMAT_VERSION = 1


def checkpoint_path(directory: Path, global_step: int) -> Path:
    return directory / f"step_{global_step:08d}.pt"


def save_checkpoint(state: dict[str, Any], directory: Path, keep_last: int = 3) -> Path:
    """Write to a temp file, then rename atomically, so a crash never leaves a partial file."""
    directory.mkdir(parents=True, exist_ok=True)
    path = checkpoint_path(directory, state["global_step"])
    tmp = path.with_name(path.name + ".tmp")
    torch.save({**state, "format_version": FORMAT_VERSION}, tmp)
    with open(tmp, "rb+") as f:
        os.fsync(f.fileno())
    os.replace(tmp, path)
    prune_checkpoints(directory, keep_last)
    return path


def list_checkpoints(directory: Path) -> list[Path]:
    if not directory.is_dir():
        return []
    found = [p for p in directory.iterdir() if CHECKPOINT_PATTERN.match(p.name)]
    return sorted(found, key=lambda p: int(CHECKPOINT_PATTERN.match(p.name).group(1)))


def prune_checkpoints(directory: Path, keep_last: int) -> None:
    if keep_last <= 0:
        return
    for stale in list_checkpoints(directory)[:-keep_last]:
        stale.unlink(missing_ok=True)


def load_checkpoint(path: Path) -> dict[str, Any]:
    state = torch.load(path, map_location="cpu", weights_only=True)
    missing = REQUIRED_KEYS - state.keys()
    if missing:
        raise ValueError(f"{path.name} is missing keys {sorted(missing)}")
    return state


def load_latest_valid(directory: Path) -> tuple[Path, dict[str, Any]] | None:
    """Return the newest checkpoint that loads cleanly, skipping corrupt or partial files."""
    for path in reversed(list_checkpoints(directory)):
        try:
            return path, load_checkpoint(path)
        except Exception as exc:
            log.warning("Skipping invalid checkpoint %s: %s", path.name, exc)
    return None
