import json
import math

import numpy as np
import pytest
import torch

from helios.data.config import DataConfig, load_data_config
from helios.data.dataset import TokenDataset
from helios.data.prepare import prepare_dataset, read_meta
from helios.models.config import HeliosConfig
from helios.train.checkpoint import resolve_checkpoint, step_name
from helios.train.config import TrainConfig, load_train_config
from helios.train.optim import lr_multiplier, param_groups

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="KDA uses fla Triton kernels (CUDA only)")


class ByteTokenizer:
    """Offline stand-in for the HF tokenizer: bytes 0-255, plus eos = 256."""

    unk_token_id = None
    EOS = "<|endoftext|>"

    def __len__(self):
        return 257

    def convert_tokens_to_ids(self, token):
        return 256 if token == self.EOS else None

    def __call__(self, text, add_special_tokens=False, return_tensors=None):
        if isinstance(text, str):
            ids = list(text.encode())
            return {"input_ids": torch.tensor([ids]) if return_tensors == "pt" else ids}
        return {"input_ids": [list(t.encode()) for t in text]}

    def decode(self, ids, skip_special_tokens=False):
        return bytes(i for i in ids if i < 256).decode(errors="replace")


def tiny_model_config():
    return HeliosConfig.from_dict(
        {
            "tokenizer": {"name": "byte-test", "pad_vocab_to_multiple_of": 64},
            "architecture": {"dim": 64, "n_stages": 1, "hybrid_layers_per_stage": 1},
            "attention": {"num_heads": 2, "sliding_window": {"window_size": 16}},
            "moe": {"num_experts": 4, "top_k": 2, "latent_dim": 32, "expert_hidden_dim": 64},
        }
    )


def make_dataset(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    rng = np.random.default_rng(0)
    words = ["alpha", "beta", "gamma", "delta", "helios", "solar", "kernel", "token"]
    with open(raw / "docs.jsonl", "w") as f:
        for _ in range(400):
            f.write(json.dumps({"text": " ".join(rng.choice(words, size=40))}) + "\n")

    data_cfg = DataConfig.from_dict(
        {
            "source": "local",
            "local": {"path": str(raw), "patterns": ["*.jsonl"]},
            "output_dir": str(tmp_path / "processed"),
            "max_documents": None,
            "eval_fraction": 0.1,
            "tokenize_batch_size": 64,
        }
    )
    prepare_dataset(data_cfg, ByteTokenizer(), tiny_model_config().tokenizer)
    return tmp_path / "processed"


def train_config(tmp_path, processed, **overrides):
    cfg = {
        "run": {"name": "test-run", "seed": 0},
        "data": {"processed_dir": str(processed), "seq_len": 32},
        "train": {"max_steps": 6, "batch_size": 2, "grad_accum_steps": 2, "log_every": 1},
        "eval": {"every": 3, "batches": 2, "batch_size": 2, "sample_prompts": ["alpha"], "sample_max_new_tokens": 4},
        "optimizer": {"learning_rate": 1e-3},
        "scheduler": {"name": "constant", "warmup_steps": 2},
        "checkpoint": {"dir": str(tmp_path / "ckpt"), "save_every": 1, "keep_last": 3},
        "runs": {"path": str(tmp_path / "runs")},
        "exports": {"path": str(tmp_path / "exports")},
    }
    for section, values in overrides.items():
        cfg[section] = {**cfg.get(section, {}), **values}
    return TrainConfig.from_dict(cfg)


# Configs


def test_repo_configs_load():
    tc = load_train_config()
    assert tc.optimizer.betas == (0.9, 0.95)
    assert isinstance(tc.optimizer.learning_rate, float)
    assert tc.checkpoint.keep_last == 3
    assert load_data_config().source in ("hf", "local")


def test_train_config_rejects_typos_and_bad_values():
    with pytest.raises(KeyError, match="btach_size"):
        TrainConfig.from_dict({"train": {"btach_size": 64}})
    with pytest.raises(ValueError, match="precision"):
        TrainConfig.from_dict({"run": {"precision": "fp8"}})
    with pytest.raises(TypeError, match="2 items"):
        TrainConfig.from_dict({"optimizer": {"betas": [0.9]}})


def test_scientific_notation_strings_become_floats():
    # PyYAML reads "1e-3" (no dot) as a string; the loader must still give a float
    tc = TrainConfig.from_dict({"optimizer": {"learning_rate": "1e-3"}})
    assert tc.optimizer.learning_rate == pytest.approx(1e-3)


# Optimizer / schedule


def test_lr_schedule_shape():
    tc = TrainConfig.from_dict({"train": {"max_steps": 100}, "scheduler": {"warmup_steps": 10, "min_lr_ratio": 0.1}})
    lrs = [lr_multiplier(s, tc.scheduler, 100) for s in range(100)]
    assert lrs[0] == pytest.approx(0.1)
    assert lrs[9] == pytest.approx(1.0)
    assert all(a >= b for a, b in zip(lrs[10:], lrs[11:]))
    assert lrs[-1] == pytest.approx(0.1, abs=1e-3)


def test_no_weight_decay_on_norms_biases_and_tagged_params():
    layer = torch.nn.Linear(4, 4)
    norm = torch.nn.RMSNorm(4)
    tagged = torch.nn.Parameter(torch.zeros(3, 3))
    tagged._no_weight_decay = True
    module = torch.nn.Module()
    module.layer, module.norm, module.tagged = layer, norm, tagged

    decay, no_decay = param_groups(module, 0.1)
    assert decay["weight_decay"] == 0.1 and no_decay["weight_decay"] == 0.0
    assert [p is layer.weight for p in decay["params"]] == [True]
    assert {id(p) for p in no_decay["params"]} == {id(layer.bias), id(norm.weight), id(tagged)}


# Data


def test_prepare_and_dataset(tmp_path):
    processed = make_dataset(tmp_path)
    meta = read_meta(processed)
    assert meta["tokenizer"] == "byte-test"
    assert meta["model_vocab_size"] == 320
    assert meta["splits"]["train"]["tokens"] > 0 and meta["splits"]["eval"]["tokens"] > 0

    ds = TokenDataset(processed / "train", seq_len=32)
    x1, y1 = ds.train_batch(4, seed=0, step=5, micro_step=1)
    x2, _ = ds.train_batch(4, seed=0, step=5, micro_step=1)
    x3, _ = ds.train_batch(4, seed=0, step=6, micro_step=1)
    assert x1.shape == (4, 32) and x1.dtype == torch.int64
    assert torch.equal(x1, x2) and not torch.equal(x1, x3)
    assert torch.equal(x1[:, 1:], y1[:, :-1])

    with pytest.raises(FileExistsError):
        prepare_dataset(
            DataConfig.from_dict({"source": "local", "output_dir": str(processed)}),
            ByteTokenizer(),
            tiny_model_config().tokenizer,
        )


# End to end


@cuda
def test_train_rotate_and_outputs(tmp_path):
    from helios.train.trainer import Trainer

    processed = make_dataset(tmp_path)
    trainer = Trainer(tiny_model_config(), train_config(tmp_path, processed), ByteTokenizer())
    trainer.train()

    run_ckpts = tmp_path / "ckpt" / "test-run"
    steps = sorted(p.name for p in run_ckpts.glob("step_*"))
    assert steps == [step_name(4), step_name(5), step_name(6)]  # keep_last = 3
    assert (run_ckpts / "latest").read_text() == step_name(6)
    assert (run_ckpts / "best" / "model.safetensors").exists()

    last = run_ckpts / step_name(6)
    for name in [
        "model.safetensors",
        "training_state.pt",
        "model_config.yaml",
        "train_config.yaml",
        "info.json",
        "history.json",
        "train_metrics.csv",
        "eval_metrics.csv",
        "samples.jsonl",
        "plots/loss.png",
        "plots/lr.png",
        "plots/grad_norm.png",
        "plots/overview.png",
    ]:
        assert (last / name).exists(), name

    info = json.loads((last / "info.json").read_text())
    assert info["step"] == 6 and info["vocab_size"] == 320

    run_dir = tmp_path / "runs" / "test-run"
    assert (run_dir / "train.log").exists() and (run_dir / "plots" / "loss.png").exists()
    history = json.loads((run_dir / "history.json").read_text())
    assert [r["step"] for r in history["train"]] == [1, 2, 3, 4, 5, 6]
    assert [r["step"] for r in history["eval"]] == [3, 6]
    assert all(math.isfinite(r["loss"]) for r in history["train"])

    # Path resolution: folder, file inside it, run folder (-> latest)
    assert resolve_checkpoint(last) == last
    assert resolve_checkpoint(last / "model.safetensors") == last
    assert resolve_checkpoint(run_ckpts) == last


@cuda
def test_resume_matches_uninterrupted_run(tmp_path):
    from helios.train.trainer import Trainer

    processed = make_dataset(tmp_path)
    model_cfg = tiny_model_config()

    # Reference: 6 steps without stopping
    ref = Trainer(model_cfg, train_config(tmp_path, processed, run={"name": "ref"}), ByteTokenizer())
    ref.train()
    ref_losses = [r["loss"] for r in ref.metrics.history["train"]]

    # Stop after 3 steps, then resume to 6 from the saved checkpoint path
    first = Trainer(
        model_cfg, train_config(tmp_path, processed, run={"name": "split"}, train={"max_steps": 3}), ByteTokenizer()
    )
    first.train()

    ckpt = tmp_path / "ckpt" / "split" / step_name(3)
    resumed = Trainer(model_cfg, train_config(tmp_path, processed, run={"name": "ignored"}), ByteTokenizer(), resume_from=str(ckpt))
    assert resumed.step == 3 and resumed.run_name == "split"
    resumed.train()

    losses = [r["loss"] for r in resumed.metrics.history["train"]]
    assert [r["step"] for r in resumed.metrics.history["train"]] == [1, 2, 3, 4, 5, 6]
    np.testing.assert_allclose(losses, ref_losses, rtol=2e-3)
