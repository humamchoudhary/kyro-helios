"""Checkpoints: one folder per save, the newest ``keep_last`` kept.

    <checkpoint.dir>/<run name>/
        step_00001000/
            model.safetensors      model weights (tied LM head stored once)
            training_state.pt      optimizer, scheduler, grad scaler, RNG, counters
            model_config.yaml      architecture used (resume / inference rebuild the model from this)
            train_config.yaml      training settings at save time
            info.json              step, losses, parameter count, tokenizer, timestamp
            history.json, train_metrics.csv, eval_metrics.csv, samples.jsonl
            plots/                 loss, lr, grad norm, throughput, overview
        best/                      same layout, lowest eval loss so far (not rotated)
        latest                     text file holding the newest checkpoint folder name

Each save is written to a temporary folder and renamed into place, so a crash
mid-save never leaves a half-written checkpoint.

This module avoids training-only imports so inference can use the lookup helpers.
"""

import json
import logging
import os
import shutil
from datetime import datetime, timezone
from pathlib import Path

import torch

from helios.model.weights import MODEL_FILE, load_weights, save_weights
from helios.utils.config import write_yaml

log = logging.getLogger(__name__)

STATE_FILE = "training_state.pt"
MODEL_CONFIG_FILE = "model_config.yaml"
TRAIN_CONFIG_FILE = "train_config.yaml"
INFO_FILE = "info.json"
LATEST_FILE = "latest"
STEP_PREFIX = "step_"
BEST_NAME = "best"


class CheckpointManager:
    def __init__(self, run_dir, keep_last=3):
        self.run_dir = Path(run_dir)
        self.keep_last = keep_last

    def step_checkpoints(self):
        return sorted(p for p in self.run_dir.glob(f"{STEP_PREFIX}*") if p.is_dir())

    def save(self, name, *, model, training_state, model_config, train_config, info, metrics):
        """Write checkpoint folder ``name`` atomically. Returns its path."""
        self.run_dir.mkdir(parents=True, exist_ok=True)
        final = self.run_dir / name
        tmp = self.run_dir / f".tmp-{name}"
        if tmp.exists():
            shutil.rmtree(tmp)
        tmp.mkdir()

        save_weights(model, tmp / MODEL_FILE)
        torch.save(training_state, tmp / STATE_FILE)
        write_yaml(model_config, tmp / MODEL_CONFIG_FILE)
        write_yaml(train_config, tmp / TRAIN_CONFIG_FILE)
        info = {**info, "saved_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
        (tmp / INFO_FILE).write_text(json.dumps(info, indent=2))
        metrics.write(tmp)

        if final.exists():
            shutil.rmtree(final)
        tmp.rename(final)

        if name.startswith(STEP_PREFIX):
            (self.run_dir / LATEST_FILE).write_text(name)
            self._rotate()

        log.info("saved checkpoint %s", final)
        return final

    def _rotate(self):
        for old in self.step_checkpoints()[: -self.keep_last]:
            shutil.rmtree(old)
            log.info("removed old checkpoint %s", old)


def step_name(step):
    return f"{STEP_PREFIX}{step:08d}"


def export_model(ckpt_dir, export_dir):
    """Copy a checkpoint's weights + model config + info to a fixed folder (hardlinks when possible)."""
    ckpt_dir, export_dir = Path(ckpt_dir), Path(export_dir)
    tmp = export_dir.with_name(f".tmp-{export_dir.name}")
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)

    for name in (MODEL_FILE, MODEL_CONFIG_FILE, INFO_FILE):
        src = ckpt_dir / name
        try:
            os.link(src, tmp / name)  # same file system: no extra disk space
        except OSError:
            shutil.copy2(src, tmp / name)

    if export_dir.exists():
        shutil.rmtree(export_dir)
    tmp.rename(export_dir)
    return export_dir


def resolve_checkpoint(path, require_state=True):
    """Accept a checkpoint folder, any file inside one, or a run folder (uses its latest).

    With ``require_state=False`` (inference) a folder only needs the weights and
    model config, so an exported model folder works too.
    """
    path = Path(path).expanduser()
    if not path.exists():
        raise FileNotFoundError(f"checkpoint path {path} does not exist")

    if path.is_file():
        path = path.parent

    def complete(p):
        ok = (p / MODEL_FILE).exists() and (p / MODEL_CONFIG_FILE).exists()
        return ok and (not require_state or (p / STATE_FILE).exists())

    if complete(path):
        return path

    latest = path / LATEST_FILE
    if latest.exists():
        candidate = path / latest.read_text().strip()
        if complete(candidate):
            return candidate

    steps = sorted(p for p in path.glob(f"{STEP_PREFIX}*") if complete(p))
    if steps:
        return steps[-1]

    raise FileNotFoundError(f"no checkpoint found at {path}")


def load_model_weights(model, ckpt_dir):
    load_weights(model, Path(ckpt_dir) / MODEL_FILE)


def load_training_state(ckpt_dir, device="cpu"):
    # Written by this trainer. weights_only=False because torchao's 8-bit
    # optimizer state is stored as tensor subclasses the safe loader rejects.
    return torch.load(Path(ckpt_dir) / STATE_FILE, map_location=device, weights_only=False)


def read_info(ckpt_dir):
    path = Path(ckpt_dir) / INFO_FILE
    return json.loads(path.read_text()) if path.exists() else {}
