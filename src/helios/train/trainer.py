"""Step-based training loop for HybridTransformer.

One step = ``grad_accum_steps`` micro-batches, one optimizer update, one LR
scheduler update. ``self.step`` always counts completed optimizer steps, so a
checkpoint saved at step N resumes exactly at step N + 1.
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
import torch.nn.functional as F

from helios.data.dataset import TokenDataset
from helios.data.prepare import read_meta
from helios.data.tokenizer import eos_token_id, model_vocab_size
from helios.models.config import HeliosConfig
from helios.models.generate import generate
from helios.models.model import build_model, setup_distributed
from helios.train.checkpoint import (
    MODEL_CONFIG_FILE,
    CheckpointManager,
    load_model_weights,
    load_training_state,
    resolve_checkpoint,
    step_name,
)
from helios.train.display import CONSOLE, TrainingDisplay
from helios.train.loss import chunked_cross_entropy
from helios.train.metrics import MetricsTracker
from helios.train.optim import build_optimizer, build_scheduler
from helios.utils.config import read_yaml, resolve_path, write_yaml
from helios.utils.logging import setup_logging

log = logging.getLogger(__name__)

AUTOCAST_DTYPES = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": None}


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class Trainer:
    def __init__(self, model_config: HeliosConfig, train_config, tokenizer, resume_from=None):
        self.cfg = train_config
        tc = train_config

        # Device
        self.device = torch.device(tc.run.device)
        if self.device.type != "cuda":
            raise ValueError("run.device must be cuda: the KDA layers use flash-linear-attention's CUDA kernels")
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is not available")
        # One GPU per torchrun process; mesh is None for a single-process run
        self.device, self.mesh = setup_distributed()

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

        # Run folders
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        self.run_name = state["run_name"] if state else (tc.run.name or f"{model_config.model.full_name}-{stamp}")
        self.run_dir = resolve_path(tc.runs.path) / self.run_name
        self.run_dir.mkdir(parents=True, exist_ok=True)

        # Live dashboard only on a real terminal; redirected output gets plain log lines
        self.use_dashboard = tc.train.display == "rich" and CONSOLE.is_terminal
        setup_logging(self.run_dir / "train.log", rich_console=CONSOLE if self.use_dashboard else None)
        self.checkpoints = CheckpointManager(resolve_path(tc.checkpoint.dir) / self.run_name, tc.checkpoint.keep_last)

        set_seed(tc.run.seed)

        # Tokenizer and data
        self.tokenizer = tokenizer
        self.eos_id = eos_token_id(tokenizer, model_config.tokenizer)
        self.vocab_size = model_vocab_size(tokenizer, model_config.tokenizer)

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

        # Model, optimizer, scheduler, grad scaler
        # Built on the GPU and, under torchrun with sharding.shard, split across all GPUs
        self.model = build_model(self.vocab_size, model_config, self.device, self.mesh)

        # sharding.cpu_offload: with FSDP2 (multi-GPU + shard) build_model already
        # offloads params, grads and optimizer state; on one GPU offload the optimizer here
        self.fsdp = self.mesh is not None and model_config.sharding.shard
        offload = model_config.sharding.cpu_offload and not self.fsdp
        if offload and tc.run.precision == "fp16":
            raise ValueError("sharding.cpu_offload on one GPU needs run.precision bf16 or fp32 (no fp16 grad scaler)")
        self.optimizer = build_optimizer(self.model, tc.optimizer, self.device, cpu_offload=offload)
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

        # Single GPU: run the trunk only; the LM head + loss run in chunks (see _loss)
        # so the full [tokens, vocab] logits are never stored. FSDP2 gathers params in
        # the root module's forward hooks, so the sharded path goes through model(...)
        forward = self.model if self.fsdp else self.model.hidden_states

        torch._dynamo.config.recompile_limit = 128
        self.forward_model = torch.compile(forward) if tc.run.compile else forward
        self.num_params = sum(p.numel() for p in self.model.parameters())

        self.display = TrainingDisplay(
            self.use_dashboard,
            run_name=self.run_name,
            model_name=self.model_config.model.full_name,
            start_step=self.step,
            cfg=tc,
            num_params=self.num_params,
            train_tokens=len(self.train_data),
            eval_tokens=len(self.eval_data),
        )
        if self.metrics.history["eval"]:  # resumed: show the last eval right away
            last = self.metrics.history["eval"][-1]
            self.display.update_eval(last["step"], last["loss"], last["perplexity"], self.best_eval_loss)
        if self.metrics.history["samples"]:
            last = self.metrics.history["samples"][-1]
            self.display.update_sample(last["prompt"], last["output"])

        write_yaml(self.model_config.to_dict(), self.run_dir / "model_config.yaml")
        write_yaml(tc.to_dict(), self.run_dir / "train_config.yaml")

    # Setup helpers

    def _restore(self, state):
        load_model_weights(self.model, self.resume_dir, self.device)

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
        return [t.to(self.device) for t in tensors]

    def _loss(self, inputs, targets):
        """Return (cross-entropy, weighted MoE aux term). aux is None on no-grad forwards (eval)."""
        with self.autocast():
            out = self.forward_model(inputs)
            if self.fsdp:
                ce = F.cross_entropy(out.float().view(-1, out.size(-1)), targets.reshape(-1))
            else:
                ce = chunked_cross_entropy(out, self.model.lm_head.weight, targets, self.cfg.train.loss_chunk_size)

        # MoE load-balancing term; the model resets aux_loss to None on no-grad
        # forwards, so eval loss stays pure cross-entropy.
        aux = self.model.aux_loss
        if aux is not None:
            aux = self.model_config.moe.aux_weight * aux.float()
        return ce, aux

    # Training

    def train(self):
        tc = self.cfg
        max_steps = tc.train.max_steps

        log.info("run %s | model %s", self.run_name, self.model_config.model.full_name)
        log.info(
            "params %s | vocab %d | tokens/step %s | max steps %d | precision %s",
            f"{self.num_params:,}",
            self.vocab_size,
            f"{tc.tokens_per_step:,}",
            max_steps,
            tc.run.precision,
        )
        log.info("train tokens %s | eval tokens %s", f"{len(self.train_data):,}", f"{len(self.eval_data):,}")
        log.info("outputs: %s | checkpoints: %s", self.run_dir, self.checkpoints.run_dir)

        if self.step >= max_steps:
            log.info("already at step %d (max_steps %d); nothing to do", self.step, max_steps)
            return

        torch.cuda.reset_peak_memory_stats(self.device)

        with self.display:
            self._train_loop(max_steps)

        log.info("done at step %d | best eval loss %.4f", self.step, self.best_eval_loss)

    def _train_loop(self, max_steps):
        tc = self.cfg
        last_saved = self.step
        window_start, window_tokens = time.perf_counter(), 0
        try:
            while self.step < max_steps:
                self.display.set_phase("TRAINING")
                step_start = time.perf_counter()
                loss, aux, grad_norm, lr = self._train_step()
                step_time = time.perf_counter() - step_start
                self.step += 1
                self.tokens_seen += tc.tokens_per_step
                window_tokens += tc.tokens_per_step
                if self.step % tc.train.log_every == 0 or self.step == max_steps:
                    # Only sync GPU -> CPU on log steps
                    loss = (loss.full_tensor() if hasattr(loss, "full_tensor") else loss).item()
                    aux = (aux.full_tensor() if hasattr(aux, "full_tensor") else aux).item()
                    grad_norm = (grad_norm.full_tensor() if hasattr(grad_norm, "full_tensor") else grad_norm).item()
                    if not math.isfinite(loss):
                        raise FloatingPointError(f"loss is {loss} at step {self.step}")
                    self.display.update_step(self.step, loss, lr, grad_norm, step_time, self.tokens_seen)
                    torch.cuda.synchronize(self.device)
                    elapsed = time.perf_counter() - window_start
                    tokens_per_sec = window_tokens / elapsed
                    memory_gb = torch.cuda.max_memory_allocated(self.device) / 1e9
                    self.metrics.log_train(
                        step=self.step,
                        loss=loss,
                        aux_loss=aux,
                        lr=lr,
                        grad_norm=grad_norm,
                        tokens_seen=self.tokens_seen,
                        tokens_per_sec=tokens_per_sec,
                        max_memory_gb=memory_gb,
                    )
                    log.info(
                        "step %d/%d | loss %.4f | aux %.4f | lr %.2e | grad norm %.3f | %s tok/s | mem %.2f GB",
                        self.step, max_steps, loss, aux, lr, grad_norm, f"{tokens_per_sec:,.0f}", memory_gb,
                    )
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
                    log.info(
                        "early stopping: eval loss has not improved for %d evals", self.evals_without_improvement
                    )
                    break

                if evaluated or saving:
                    # Keep eval / checkpoint time out of the throughput numbers
                    window_start, window_tokens = time.perf_counter(), 0

            self.display.set_phase("DONE")

        except KeyboardInterrupt:
            log.warning("interrupted at step %d", self.step)
            self.display.set_phase("INTERRUPTED")
            if tc.checkpoint.enabled and self.step > last_saved:
                self.save(step_name(self.step))
                self.display.set_phase("INTERRUPTED", f"saved {step_name(self.step)}")
        finally:
            self.metrics.write(self.run_dir)

    def _train_step(self):
        tc = self.cfg
        accum = tc.train.grad_accum_steps
        self.model.train()

        total_ce = torch.zeros((), device=self.device)
        total_aux = torch.zeros((), device=self.device)
        for micro in range(accum):
            inputs, targets = self._to_device(
                *self.train_data.train_batch(tc.train.batch_size, tc.run.seed, self.step, micro)
            )
            ce, aux = self._loss(inputs, targets)
            loss = ce if aux is None else ce + aux
            total_ce += ce.detach()
            if aux is not None:
                total_aux += aux.detach()
            self.scaler.scale(loss / accum).backward()
            self.display.update_micro(micro + 1)

        self.scaler.unscale_(self.optimizer)
        max_norm = tc.train.grad_clip if tc.train.grad_clip > 0 else float("inf")
        grad_norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm)

        lr = self.optimizer.param_groups[0]["lr"]
        self.scaler.step(self.optimizer)
        self.scaler.update()
        self.optimizer.zero_grad(set_to_none=True)
        self.scheduler.step()

        # Returned as GPU tensors; the train loop calls .item() only on log steps.
        # loss is pure cross-entropy (comparable with eval); aux is logged on its own.
        return total_ce / accum, total_aux / accum, grad_norm, lr

    # Evaluation

    @torch.no_grad()
    def evaluate(self):
        """Eval loss on fixed batches, generate samples, track the best model. Returns True to stop early."""
        tc = self.cfg
        self.model.eval()

        losses = []
        batches = self.eval_data.eval_batches(tc.eval.batch_size, tc.eval.batches, tc.run.seed)
        for i, (inputs, targets) in enumerate(batches, 1):
            self.display.set_phase("EVALUATING", f"{i}/{tc.eval.batches}")
            ce, _ = self._loss(*self._to_device(inputs, targets))
            losses.append(ce.item())
        eval_loss = sum(losses) / len(losses)
        row = self.metrics.log_eval(self.step, eval_loss, self.tokens_seen)
        log.info("eval step %d | loss %.4f | perplexity %.2f", self.step, eval_loss, row["perplexity"])
        self.display.update_eval(self.step, eval_loss, row["perplexity"], min(eval_loss, self.best_eval_loss))

        self.display.set_phase("SAMPLING")
        samples = self.sample()
        self.metrics.log_samples(self.step, samples)
        for prompt, output in samples:
            log.info("sample | %r -> %r", prompt, output)
            self.display.update_sample(prompt, output)

        if eval_loss < self.best_eval_loss:
            self.best_eval_loss = eval_loss
            self.evals_without_improvement = 0
            if tc.checkpoint.enabled and tc.checkpoint.save_best:
                self.save("best")
        else:
            self.evals_without_improvement += 1

        self.metrics.write(self.run_dir)
        self.model.train()

        patience = tc.train.early_stopping_patience
        return patience > 0 and self.evals_without_improvement >= patience

    @torch.no_grad()
    def sample(self):
        ec = self.cfg.eval
        generator = torch.Generator(self.device).manual_seed(self.cfg.run.seed + self.step)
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
                generator=generator,
                autocast=self.autocast,
            )
            text = self.tokenizer.decode(out[0, ids.size(1):].tolist(), skip_special_tokens=False)
            samples.append((prompt, text))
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
        previous_phase = (self.display.phase, self.display.phase_detail)
        self.display.set_phase("SAVING", name)
        path = self._save(name)
        if name != "best":
            self.display.update_checkpoint(name)
        self.display.set_phase(*previous_phase)
        return path

    def _save(self, name):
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
        }
        return self.checkpoints.save(
            name,
            model=self.model,
            training_state=self.training_state(),
            model_config=self.model_config.to_dict(),
            train_config=self.cfg.to_dict(),
            info=info,
            metrics=self.metrics,
        )
