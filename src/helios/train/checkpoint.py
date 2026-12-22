"""Checkpoints: one folder per save, the newest ``keep_last`` kept.

    <checkpoint.dir>/<run name>/
        step_00001000/
            model.safetensors      model weights
            training_state.pt      optimizer, scheduler, grad scaler, RNG, counters
            model_config.yaml      architecture used (resume rebuilds the model from this)
            train_config.yaml      training settings at save time
            info.json              step, losses, parameter count, tokenizer, timestamp
            history.json, train_metrics.csv, eval_metrics.csv, samples.jsonl
            plots/                 loss, lr, grad norm, throughput, overview
        best/                      same layout, lowest eval loss so far (not rotated)
        latest                     text file holding the newest checkpoint folder name

Each save is written to a temporary folder and renamed into place, so a crash
mid-save never leaves a half-written checkpoint.
"""

import json
import logging
import shutil
from datetime import datetime, timezone
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from helios.utils.config import write_yaml

log = logging.getLogger(__name__)

MODEL_FILE = "model.safetensors"
STATE_FILE = "training_state.pt"
MODEL_CONFIG_FILE = "model_config.yaml"
TRAIN_CONFIG_FILE = "train_config.yaml"
INFO_FILE = "info.json"
LATEST_FILE = "latest"
STEP_PREFIX = "step_"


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

        state_dict = {k: v.detach().contiguous().cpu() for k, v in model.state_dict().items()}
        save_file(state_dict, tmp / MODEL_FILE)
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


def resolve_checkpoint(path):
    """Accept a checkpoint folder, any file inside one, or a run folder (uses its latest)."""
    path = Path(path).expanduser()
    if not path.exists():
        raise FileNotFoundError(f"checkpoint path {path} does not exist")

    if path.is_file():
        path = path.parent

    if (path / MODEL_FILE).exists() and (path / STATE_FILE).exists():
        return path

    latest = path / LATEST_FILE
    if latest.exists():
        candidate = path / latest.read_text().strip()
        if (candidate / MODEL_FILE).exists():
            return candidate

    steps = sorted(p for p in path.glob(f"{STEP_PREFIX}*") if (p / MODEL_FILE).exists())
    if steps:
        return steps[-1]

    raise FileNotFoundError(f"no checkpoint found at {path}")


def load_model_weights(model, ckpt_dir, device="cpu"):
    state_dict = load_file(Path(ckpt_dir) / MODEL_FILE, device=str(device))
    model.load_state_dict(state_dict, strict=True)


def load_training_state(ckpt_dir, device="cpu"):
    return torch.load(Path(ckpt_dir) / STATE_FILE, map_location=device, weights_only=True)


def read_info(ckpt_dir):
    return json.loads((Path(ckpt_dir) / INFO_FILE).read_text())
