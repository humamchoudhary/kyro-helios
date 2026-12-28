"""Step-based training loop for Helios.

One step = ``grad_accum_steps`` micro-batches, one optimizer update, one LR
scheduler update. ``self.step`` always counts completed optimizer steps, so a
checkpoint saved at step N resumes exactly at step N + 1.

Training never offloads: the model is built fully on the GPU whatever the
model config's (inference-only) offload section says.
"""

import contextlib
import json
import logging
import math
import random
import time
from datetime import datetime

import numpy as np
import torch

from helios.data.dataset import TokenDataset
from helios.data.prepare import read_meta
from helios.data.tokenizer import check_vocab, eos_token_id
from helios.inference.generate import generate
from helios.model.config import HeliosConfig
from helios.model.model import Helios, count_parameters
from helios.train.checkpoint import (
    BEST_NAME,
    MODEL_CONFIG_FILE,
    CheckpointManager,
    export_model,
    load_model_weights,
    load_training_state,
    resolve_checkpoint,
    step_name,
)
from helios.train.config import TrainConfig
from helios.train.loss import chunked_cross_entropy
from helios.train.metrics import MetricsTracker
from helios.train.optim import build_optimizer, build_scheduler
from helios.train.progress import TrainProgress, format_tokens
from helios.train.tracking import Tracker
from helios.utils.config import read_yaml, resolve_path, write_yaml
from helios.utils.logging import setup_logging

log = logging.getLogger(__name__)

AUTOCAST_DTYPES = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": None}


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _item(t):
    return t.item() if torch.is_tensor(t) else float(t)


class Trainer:
    def __init__(self, model_config: HeliosConfig, train_config: TrainConfig, tokenizer, resume_from=None):
        self.cfg = tc = train_config

        # Device
        self.device = torch.device(tc.run.device)
        if self.device.type != "cuda":
            raise ValueError("run.device must be cuda: the KDA layers use flash-linear-attention's CUDA kernels")
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is not available")
        if self.device.index is not None:
            torch.cuda.set_device(self.device)

        # Resume: the architecture comes from the checkpoint, not the current YAML
        resume_from = resume_from or tc.checkpoint.resume_from
        self.resume_dir = resolve_checkpoint(resolve_path(resume_from)) if resume_from else None
        state = None
        if self.resume_dir is not None:
            saved = HeliosConfig.from_dict(read_yaml(self.resume_dir / MODEL_CONFIG_FILE))
            if saved != model_config:
                log.warning("model config differs from the checkpoint's; using the checkpoint's architecture")
            model_config = saved
            state = load_training_state(self.resume_dir)
        self.model_config = model_config

        # Run folders and logging
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        self.run_name = state["run_name"] if state else (tc.run.name or f"{model_config.model.full_name}-{stamp}")
        self.run_dir = resolve_path(tc.runs.path) / self.run_name
        self.run_dir.mkdir(parents=True, exist_ok=True)
        setup_logging(self.run_dir / "train.log", tqdm_console=True)
        self.checkpoints = CheckpointManager(resolve_path(tc.checkpoint.dir) / self.run_name, tc.checkpoint.keep_last)
        self.export_dir = resolve_path(tc.checkpoint.export_dir) if tc.checkpoint.export_dir else None
        # dvc.yaml declares these as outputs; saving the DVC experiment fails if one is
        # missing (e.g. a run that ends before its first checkpoint / best export)
        resolve_path(tc.checkpoint.dir).mkdir(parents=True, exist_ok=True)
        if self.export_dir is not None:
            self.export_dir.mkdir(parents=True, exist_ok=True)

        set_seed(tc.run.seed)

        # Tokenizer and data
        self.tokenizer = tokenizer
        self.eos_id = eos_token_id(tokenizer, model_config.tokenizer)
        self.vocab_size = check_vocab(tokenizer, model_config)

        processed = resolve_path(tc.data.processed_dir)
        meta = read_meta(processed)
        if meta["tokenizer"] != model_config.tokenizer.name:
            raise ValueError(
                f"{processed} was tokenized with {meta['tokenizer']!r} but the model uses "
                f"{model_config.tokenizer.name!r}; re-run scripts/prepare_data.py"
            )
        if meta["tokenizer_size"] > self.vocab_size:
            raise ValueError(f"data uses {meta['tokenizer_size']} token ids but the model vocab is {self.vocab_size}")

        self.train_data = TokenDataset(processed / "train", tc.data.seq_len)
        self.eval_data = TokenDataset(processed / "eval", tc.data.seq_len)

        # Model (never offloaded in training), optimizer, scheduler, grad scaler
        if model_config.offload.enabled:
            log.info("model config has offload enabled; that is inference-only, training keeps every stage on the GPU")
        self.model = Helios(model_config, device=self.device, offload=False)
        self.model.gradient_checkpointing = tc.train.activation_checkpointing

        self.optimizer = build_optimizer(self.model, tc.optimizer, self.device)
        self.scheduler = build_scheduler(self.optimizer, tc.scheduler, tc.train.max_steps)
        self.scaler = torch.amp.GradScaler("cuda", enabled=tc.run.precision == "fp16")
        self.autocast_dtype = AUTOCAST_DTYPES[tc.run.precision]

        # Counters
        self.step = 0
        self.tokens_seen = 0
        self.best_eval_loss = float("inf")
        self.evals_without_improvement = 0
        self.metrics = MetricsTracker()

        if state is not None:
            self._restore(state)

        # The trunk runs on its own; the LM head + loss run in chunks (see _loss)
        # so the full [tokens, vocab] logits are never stored.
        forward = self.model.hidden_states
        self.forward_model = torch.compile(forward) if tc.run.compile else forward
        self.num_params, self.param_bytes = count_parameters(self.model)

        # Experiment tracking (DVCLive)
        self.tracker = Tracker(tc.dvclive, resume=self.resume_dir is not None)
        self.tracker.log_params(
            {
                "run_name": self.run_name,
                "num_params": self.num_params,
                "tokens_per_step": tc.tokens_per_step,
                "model": self.model_config.to_dict(),
                "train": tc.to_dict(),
            }
        )

        write_yaml(self.model_config.to_dict(), self.run_dir / "model_config.yaml")
        write_yaml(tc.to_dict(), self.run_dir / "train_config.yaml")

    # Setup helpers

    def _restore(self, state):
        load_model_weights(self.model, self.resume_dir)

        saved_optimizer = state.get("optimizer_name", "adamw")
        if saved_optimizer != self.cfg.optimizer.name:
            raise ValueError(
                f"checkpoint was trained with optimizer {saved_optimizer!r} but optimizer.name is "
                f"{self.cfg.optimizer.name!r}; their states are not interchangeable"
            )
        self.optimizer.load_state_dict(state["optimizer"])
        self.scheduler.load_state_dict(state["scheduler"])
        self.scaler.load_state_dict(state["scaler"])

        self.step = state["step"]
        self.tokens_seen = state["tokens_seen"]
        self.best_eval_loss = state["best_eval_loss"]
        self.evals_without_improvement = state["evals_without_improvement"]

        history_file = self.resume_dir / "history.json"
        if history_file.exists():
            self.metrics = MetricsTracker(json.loads(history_file.read_text()))

        torch.set_rng_state(state["rng"]["torch"])
        if state["rng"]["cuda"]:
            torch.cuda.set_rng_state_all(state["rng"]["cuda"])

        log.info("resumed from %s at step %d", self.resume_dir, self.step)

    def autocast(self):
        if self.autocast_dtype is None:
            return contextlib.nullcontext()
        return torch.autocast(self.device.type, dtype=self.autocast_dtype)

    def _to_device(self, *tensors):
        return [t.pin_memory().to(self.device, non_blocking=True) for t in tensors]

    def _loss(self, inputs, targets):
        """Mean next-token cross-entropy of one micro-batch."""
        with self.autocast():
            hidden = self.forward_model(inputs)
            return chunked_cross_entropy(hidden, self.model.head.weight, targets, self.cfg.train.loss_chunk_size)

    # Training

    def train(self):
        tc = self.cfg
        max_steps = tc.train.max_steps

        log.info("run %s | model %s", self.run_name, self.model_config.model.full_name)
        log.info(
            "params %s (%.2f GB) | vocab %d | tokens/step %s | max steps %d | precision %s | optimizer %s",
            f"{self.num_params:,}",
            self.param_bytes / 1e9,
            self.vocab_size,
            f"{tc.tokens_per_step:,}",
            max_steps,
            tc.run.precision,
            tc.optimizer.name,
        )
        log.info("train tokens %s | eval tokens %s", f"{len(self.train_data):,}", f"{len(self.eval_data):,}")
        log.info("outputs: %s | checkpoints: %s", self.run_dir, self.checkpoints.run_dir)

        try:
            if self.step >= max_steps:
                log.info("already at step %d (max_steps %d); nothing to do", self.step, max_steps)
                return

            torch.cuda.reset_peak_memory_stats(self.device)
            with TrainProgress(tc.train.progress_bar, max_steps, self.step, self.run_name) as self.progress:
                self._show_last_eval()
                self._train_loop(max_steps)

            log.info("done at step %d | best eval loss %.4f", self.step, self.best_eval_loss)
        finally:
            self.tracker.end()

    def _show_last_eval(self):
        if self.metrics.history["eval"]:  # resumed: show the last eval right away
            last = self.metrics.history["eval"][-1]
            self.progress.metrics(eval=f"{last['loss']:.4f}", best=f"{self.best_eval_loss:.4f}")

    def _train_loop(self, max_steps):
        tc = self.cfg
        last_saved = self.step
        window_start, window_tokens = time.perf_counter(), 0
        try:
            while self.step < max_steps:
                loss, grad_norm, lr = self._train_step()
                self.step += 1
                self.tokens_seen += tc.tokens_per_step
                window_tokens += tc.tokens_per_step
                self.progress.advance()

                if self.step % tc.train.log_every == 0 or self.step == max_steps:
                    # Only sync GPU -> CPU on log steps
                    loss, grad_norm = _item(loss), _item(grad_norm)
                    if not math.isfinite(loss):
                        raise FloatingPointError(f"loss is {loss} at step {self.step}")
                    torch.cuda.synchronize(self.device)
                    tokens_per_sec = window_tokens / (time.perf_counter() - window_start)
                    memory_gb = torch.cuda.max_memory_allocated(self.device) / 1e9
                    self._log_train(loss, lr, grad_norm, tokens_per_sec, memory_gb)
                    window_start, window_tokens = time.perf_counter(), 0

                evaluated = self.step % tc.eval.every == 0 or self.step == max_steps
                stop = self.evaluate() if evaluated else False

                saving = tc.checkpoint.enabled and (
                    self.step % tc.checkpoint.save_every == 0 or self.step == max_steps or stop
                )
                if saving:
                    self.save(step_name(self.step))
                    last_saved = self.step

                if stop:
                    log.info("early stopping: eval loss has not improved for %d evals", self.evals_without_improvement)
                    break

                if evaluated or saving:
                    # Keep eval / checkpoint time out of the throughput numbers
                    window_start, window_tokens = time.perf_counter(), 0

        except KeyboardInterrupt:
            log.warning("interrupted at step %d", self.step)
            if tc.checkpoint.enabled and self.step > last_saved:
                self.save(step_name(self.step))
        finally:
            self.metrics.write(self.run_dir)

    def _log_train(self, loss, lr, grad_norm, tokens_per_sec, memory_gb):
        self.metrics.log_train(
            step=self.step,
            loss=loss,
            lr=lr,
            grad_norm=grad_norm,
            tokens_seen=self.tokens_seen,
            tokens_per_sec=tokens_per_sec,
            max_memory_gb=memory_gb,
        )
        self.tracker.log_metrics(
            self.step,
            {
                "train/loss": loss,
                "train/lr": lr,
                "train/grad_norm": grad_norm,
                "train/tokens_per_sec": tokens_per_sec,
                "train/tokens_seen": self.tokens_seen,
                "train/max_memory_gb": memory_gb,
            },
        )
        self.progress.metrics(
            loss=f"{loss:.4f}",
            lr=f"{lr:.2e}",
            gnorm=f"{grad_norm:.3f}",
            tok_s=format_tokens(tokens_per_sec),
            mem=f"{memory_gb:.1f}G",
            seen=format_tokens(self.tokens_seen),
        )
        log.info(
            "step %d/%d | loss %.4f | lr %.2e | grad norm %.3f | %s tok/s | mem %.2f GB",
            self.step, self.cfg.train.max_steps, loss, lr, grad_norm, f"{tokens_per_sec:,.0f}", memory_gb,
        )

    def _train_step(self):
        tc = self.cfg
        accum = tc.train.grad_accum_steps
        self.model.train()
        self.progress.phase("micro-batch", accum)

        total = torch.zeros((), device=self.device)
        for micro in range(accum):
            inputs, targets = self._to_device(
                *self.train_data.train_batch(tc.train.batch_size, tc.run.seed, self.step, micro)
            )
            loss = self._loss(inputs, targets)
            total += loss.detach()
            self.scaler.scale(loss / accum).backward()
            self.progress.tick()

        self.scaler.unscale_(self.optimizer)
        max_norm = tc.train.grad_clip if tc.train.grad_clip > 0 else float("inf")
        grad_norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm)

        # float(): torchao's 8-bit AdamW keeps lr as a CPU tensor that the scheduler
        # updates in place; read the value now, before scheduler.step() changes it
        lr = float(self.optimizer.param_groups[0]["lr"])
        self.scaler.step(self.optimizer)
        self.scaler.update()
        self.optimizer.zero_grad(set_to_none=True)
        self.scheduler.step()

        # Returned as GPU tensors; the train loop calls .item() only on log steps
        return total / accum, grad_norm, lr

    # Evaluation

    @torch.no_grad()
    def evaluate(self):
        """Eval loss on fixed batches, generate samples, track the best model. Returns True to stop early."""
        tc = self.cfg
        self.model.eval()

        self.progress.phase("eval", tc.eval.batches)
        losses = []
        for inputs, targets in self.eval_data.eval_batches(tc.eval.batch_size, tc.eval.batches, tc.run.seed):
            losses.append(self._loss(*self._to_device(inputs, targets)).item())
            self.progress.tick()
        eval_loss = sum(losses) / len(losses)
        row = self.metrics.log_eval(self.step, eval_loss, self.tokens_seen)
        improved = eval_loss < self.best_eval_loss
        best = min(eval_loss, self.best_eval_loss)

        self.tracker.log_metrics(
            self.step, {"eval/loss": eval_loss, "eval/perplexity": row["perplexity"], "eval/best_loss": best}
        )
        self.progress.metrics(eval=f"{eval_loss:.4f}", best=f"{best:.4f}")
        log.info("eval step %d | loss %.4f | perplexity %.2f%s", self.step, eval_loss, row["perplexity"],
                 " | new best" if improved else "")

        samples = self.sample()
        self.metrics.log_samples(self.step, samples)
        for prompt, output in samples:
            log.info("sample | %r -> %r", prompt, output)

        if improved:
            self.best_eval_loss = eval_loss
            self.evals_without_improvement = 0
            if tc.checkpoint.enabled and tc.checkpoint.save_best:
                best_dir = self.save(BEST_NAME)
                if self.export_dir is not None:
                    export_model(best_dir, self.export_dir)
                    log.info("exported best model to %s", self.export_dir)
        else:
            self.evals_without_improvement += 1

        self.metrics.write(self.run_dir)
        self.model.train()

        patience = tc.train.early_stopping_patience
        return patience > 0 and self.evals_without_improvement >= patience

    @torch.no_grad()
    def sample(self):
        ec = self.cfg.eval
        if not ec.sample_prompts:
            return []
        generator = torch.Generator(self.device).manual_seed(self.cfg.run.seed + self.step)
        self.progress.phase("sampling", len(ec.sample_prompts))
        samples = []
        for prompt in ec.sample_prompts:
            ids = self.tokenizer(prompt, add_special_tokens=False, return_tensors="pt")["input_ids"].to(self.device)
            out = generate(
                self.model,
                ids,
                max_new_tokens=ec.sample_max_new_tokens,
                temperature=ec.sample_temperature,
                top_k=ec.sample_top_k,
                eos_token_id=self.eos_id,
                valid_vocab_size=len(self.tokenizer),
                max_context=self.cfg.data.seq_len,
                generator=generator,
                autocast=self.autocast,
            )
            text = self.tokenizer.decode(out[0, ids.size(1):].tolist(), skip_special_tokens=False)
            samples.append((prompt, text))
            self.progress.tick()
        return samples

    # Checkpointing

    def training_state(self):
        return {
            "run_name": self.run_name,
            "step": self.step,
            "tokens_seen": self.tokens_seen,
            "best_eval_loss": self.best_eval_loss,
            "evals_without_improvement": self.evals_without_improvement,
            "optimizer_name": self.cfg.optimizer.name,
            "optimizer": self.optimizer.state_dict(),
            "scheduler": self.scheduler.state_dict(),
            "scaler": self.scaler.state_dict(),
            "rng": {"torch": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state_all()},
        }

    def save(self, name):
        self.progress.phase(f"saving {name}", 1)
        train_rows, eval_rows = self.metrics.history["train"], self.metrics.history["eval"]
        info = {
            "model": self.model_config.model.full_name,
            "run_name": self.run_name,
            "checkpoint": name,
            "step": self.step,
            "tokens_seen": self.tokens_seen,
            "train_loss": train_rows[-1]["loss"] if train_rows else None,
            "eval_loss": eval_rows[-1]["loss"] if eval_rows else None,
            "best_eval_loss": self.best_eval_loss if math.isfinite(self.best_eval_loss) else None,
            "parameters": self.num_params,
            "tokenizer": self.model_config.tokenizer.name,
            "vocab_size": self.vocab_size,
            "seq_len": self.cfg.data.seq_len,
        }
        path = self.checkpoints.save(
            name,
            model=self.model,
            training_state=self.training_state(),
            model_config=self.model_config.to_dict(),
            train_config=self.cfg.to_dict(),
            info=info,
            metrics=self.metrics,
        )
        self.progress.tick()
        if name != BEST_NAME:
            self.progress.metrics(ckpt=name)
        return path
