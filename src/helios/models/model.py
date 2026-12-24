import logging
import os
import time

import torch
import torch.distributed as dist
import torch.nn as nn
from torch.cuda import graph_pool_handle
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import (
    CPUOffloadPolicy,
    fully_shard,
)

from helios.models.blocks import (
    DepthMixer,
    GatedMLA,
    HybridAttention,
    ResSublayer,
    StableLatentMoE,
    rms_unit,
)
from helios.models.config import HeliosConfig, load_config

log = logging.getLogger(__name__)


def setup_distributed():
    """Pick this process's GPU and, under torchrun with >1 process, start NCCL.

    Returns ``(device, mesh)``. ``mesh`` is None for a plain single-process run.
    """
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)

    if int(os.environ.get("WORLD_SIZE", 1)) > 1:
        if not dist.is_initialized():
            dist.init_process_group("nccl", device_id=device)
        return device, init_device_mesh("cuda", (dist.get_world_size(),))
    return device, None


def shard_model(model, mesh, cpu_offload=False):
    """Split the model's parameters across every GPU in ``mesh`` (FSDP2)."""
    kwargs = {"mesh": mesh}
    if cpu_offload:
        kwargs["offload_policy"] = CPUOffloadPolicy(pin_memory=True)

    # One FSDP unit per stage group; the root unit holds embedding, out_mixer, norm, lm_head
    for group in model.stages:
        fully_shard(group, **kwargs)
    fully_shard(model, **kwargs)
    return model


def build_model(vocab_size, config: HeliosConfig, device, mesh=None):
    """Build the model directly on ``device``, then shard it if a mesh is given.

    ``sharding.cpu_offload`` is handled here only for the multi-GPU FSDP2 case.
    On a single GPU (mesh is None) the trainer offloads the optimizer instead
    (see helios.train.optim.CPUOffloadAdamW).
    """
    with torch.device(device):
        model = HybridTransformer(vocab_size=vocab_size, config=config)
    if mesh is not None and config.sharding.shard:
        shard_model(model, mesh, config.sharding.cpu_offload)
    return model


class Stage(nn.Module):
    """N x (HybridAttention + MoE) then 1 x (Gated MLA + MoE). One Block AttnRes block.

    The residual state is the AttnRes pair ``(outs, keys)`` of finished block
    summaries. Every sublayer reads from those plus this stage's running sum;
    at the end the stage's sum is appended as a new summary.
    """

    def __init__(self, config: HeliosConfig):
        super().__init__()

        arch, attn, moe_cfg = config.architecture, config.attention, config.moe
        dim = arch.dim

        def moe():
            return StableLatentMoE(
                dim=dim,
                latent_dim=moe_cfg.latent_dim,
                hidden_dim=moe_cfg.expert_hidden_dim,
                num_experts=moe_cfg.num_experts,
                top_k=moe_cfg.top_k,
                capacity_factor=moe_cfg.capacity_factor,
            )

        layers = []

        # Hybrid Attention + MoE layers
        for _ in range(arch.hybrid_layers_per_stage):
            layers.append(
                HybridAttention(
                    dim=dim,
                    num_heads=attn.num_heads,
                    window_size=attn.sliding_window.window_size,
                    kda_mode=attn.kda.mode,
                    kda_safe_gate=attn.kda.safe_gate,
                    kda_lower_bound=attn.kda.lower_bound,
                    rope_base=attn.sliding_window.rope_base,
                )
            )
            layers.append(moe())

        # One global Gated MLA + MoE layer
        layers.append(
            GatedMLA(
                dim=dim,
                num_heads=attn.num_heads,
                head_dim=dim // attn.num_heads,
                kv_latent_dim=attn.mla.kv_latent_dim,
                dropout=attn.mla.dropout,
                rope=attn.mla.rope,
                rope_base=attn.mla.rope_base,
            )
        )
        layers.append(moe())

        self.sublayers = nn.ModuleList(
            [
                ResSublayer(
                    dim,
                    fn,
                    use_checkpoint=config.attn_res.checkpoint,
                    checkpoint_fn=config.attn_res.checkpoint_sublayers,
                )
                for fn in layers
            ]
        )

    def forward(self, outs, keys):
        partial = None
        for sublayer in self.sublayers:
            partial = sublayer(outs, keys, partial)

        # This stage's sum becomes one new depth source for every later stage
        return outs + [partial], keys + [rms_unit(partial)]


class StageGroup(nn.Module):
    def __init__(self, stages):
        super().__init__()
        self.stages = nn.ModuleList(stages)

    def forward(self, outs, keys):
        for stage in self.stages:
            outs, keys = stage(outs, keys)
        return outs, keys


class HybridTransformer(nn.Module):
    def __init__(self, vocab_size, config: HeliosConfig | None = None):
        # vocab_size comes from the tokenizer: helios.data.tokenizer.model_vocab_size
        super().__init__()

        # All hyperparameters come from configs/model/config.yaml unless a config is passed
        self.config = config if config is not None else load_config()
        dim = self.config.architecture.dim

        # Token embedding
        self.embedding = nn.Embedding(vocab_size, dim)

        # N stages, grouped into FSDP units of ``stage_group`` stages
        stages = [Stage(self.config) for _ in range(self.config.architecture.n_stages)]
        group_size = self.config.sharding.stage_group
        self.stages = nn.ModuleList(
            [StageGroup(stages[i : i + group_size]) for i in range(0, len(stages), group_size)]
        )

        # Final depth mix: the LM head also picks across all stage summaries
        self.out_mixer = DepthMixer(dim, use_checkpoint=self.config.attn_res.checkpoint)

        # Final normalization
        self.norm = nn.RMSNorm(dim)

        # Language model head
        self.lm_head = nn.Linear(dim, vocab_size, bias=False)
        if self.config.architecture.tie_embeddings:
            # Shared matrix: small init so the initial logits are not huge
            nn.init.normal_(self.embedding.weight, std=0.02)
            self.lm_head.weight = self.embedding.weight

        # Plain list (not registered as submodules): used to collect the aux loss
        self.moe_layers = [m for m in self.modules() if isinstance(m, StableLatentMoE)]

        # MoE load-balancing loss, summed over all MoE layers during a training
        # forward (grad-enabled); None otherwise. Added to CE by the trainer.
        self.aux_loss = None

        # Sharding across GPUs is done after construction: see build_model / shard_model

    def forward(self, input_ids):
        # [B, T, dim] -> [B, T, vocab_size]
        return self.lm_head(self.hidden_states(input_ids))

    def hidden_states(self, input_ids):
        """Final normalized hidden states [B, T, dim], before the LM head.

        Training uses this with a chunked loss so the full logits are never built.
        """
        # [B, T] -> [B, T, dim]
        x = self.embedding(input_ids)

        # AttnRes residual state: raw outputs and their unit-RMS keys
        outs, keys = [x], [rms_unit(x)]

        # Pass through all stages
        for stage in self.stages:
            outs, keys = stage(outs, keys)

        # Sum every MoE layer's load-balancing loss (training forwards only).
        # Reset to None otherwise so eval never picks up a stale training value.
        self.aux_loss = sum(m.last_aux for m in self.moe_layers) if torch.is_grad_enabled() else None

        x = self.out_mixer(outs, keys)

        return self.norm(x)


def model_size(model):
    total_params = 0

    for param in model.parameters():
        total_params += param.numel()

    total_bytes = sum(
        param.numel() * param.element_size() for param in model.parameters()
    )

    print(f"Parameters: {total_params:,}")
    print(f"Parameter memory: {total_bytes / 1024**3:.3f} GB")
    print(f"Parameter memory: {total_bytes / 1024**2:.2f} MB")


# Forward profiling (model.py only): HELIOS_VERBOSE=1 python src/helios/models/model.py

VERBOSE_ENV = "HELIOS_VERBOSE"
GB = 1024**3
_SHORT_NAMES = {"HybridAttention": "HybridAttention", "StableLatentMoE": "MoE", "GatedMLA": "GatedMLA"}


def verbose_enabled():
    """True when HELIOS_VERBOSE is 1 / true / yes / on (any case)."""
    return os.environ.get(VERBOSE_ENV, "").strip().lower() in ("1", "true", "yes", "on")


def _fmt_bytes(n):
    sign = "-" if n < 0 else "+"
    n = abs(n)
    return f"{sign}{n / GB:.2f} GB" if n >= GB else f"{sign}{n / 1024**2:.1f} MB"


def _weights_location(module):
    """Where a module's weights are stored at rest: resident on the GPU, or offloaded to CPU (FSDP2)."""
    devices = set()
    for p in module.parameters():
        local = p.to_local() if hasattr(p, "to_local") else p  # FSDP2 params are DTensors
        devices.add(local.device.type)
    if not devices:
        return "no weights"
    if "cpu" in devices:
        return "weights offloaded to cpu -> streamed to GPU"
    return "weights resident on " + "/".join(sorted(devices))


class ForwardLogger:
    """Forward hooks that log time and memory for every forward step.

    Steps: embedding, each stage's sublayers and the stage total, out_mixer,
    norm, lm_head. Each line has the step's time (GPU-synced), the memory it
    keeps (allocated delta: activations held for backward + its output), the
    peak inside it (sublayer-level steps), total allocated, and where its weights
    are stored at rest. The pre-hook runs before FSDP2's own load hook, so under
    FSDP2 CPU offload the time includes streaming the weights in. Hooks do
    nothing until ``active`` is set.
    """

    def __init__(self, model, emit=print):
        self.emit = emit
        self.active = False
        self.peak = 0
        self._starts = {}
        self._handles = []

        steps = [("embedding", model.embedding, True)]
        stage_idx = 0
        for group in model.stages:
            for stage in group.stages:
                stage_idx += 1
                for i, sub in enumerate(stage.sublayers, 1):
                    kind = type(sub.fn).__name__
                    steps.append((f"stage {stage_idx}.{i} {_SHORT_NAMES.get(kind, kind)}", sub, True))
                steps.append((f"stage {stage_idx} total", stage, False))
        steps += [("out_mixer", model.out_mixer, True), ("norm", model.norm, True), ("lm_head", model.lm_head, True)]

        # Snapshot weight locations now, at rest (FSDP2 swaps in GPU copies during forward)
        self.any_offloaded = False
        for name, module, leaf in steps:
            where = _weights_location(module)
            self.any_offloaded |= "offloaded" in where
            self._handles.append(module.register_forward_pre_hook(self._pre(module, leaf), prepend=True))
            self._handles.append(module.register_forward_hook(self._post(module, name, leaf, where)))

    def _pre(self, module, leaf):
        def hook(mod, args):
            if not self.active:
                return
            torch.cuda.synchronize()
            if leaf:
                # Keep the overall peak, then measure this step's own peak from here
                self.peak = max(self.peak, torch.cuda.max_memory_allocated())
                torch.cuda.reset_peak_memory_stats()
            self._starts[module] = (time.perf_counter(), torch.cuda.memory_allocated())

        return hook

    def _post(self, module, name, leaf, where):
        def hook(mod, args, output):
            if not self.active:
                return
            torch.cuda.synchronize()
            t0, m0 = self._starts.pop(module)
            ms = (time.perf_counter() - t0) * 1e3
            alloc = torch.cuda.memory_allocated()
            mem = _fmt_bytes(alloc - m0)
            if leaf:
                peak = torch.cuda.max_memory_allocated()
                self.peak = max(self.peak, peak)
                mem += f", peak {_fmt_bytes(peak - m0)}"
            self.emit(f"[fwd] {name:<26} {ms:9.1f} ms | {mem} (alloc {alloc / GB:.2f} GB) | {where}")

        return hook

    def remove(self):
        for handle in self._handles:
            handle.remove()
        self._handles.clear()


def profile_forward(model, tokens, emit=print):
    """One warm-up forward, then one logged forward in training mode (bf16 autocast, grads on).

    Every rank must call this under FSDP (same forwards); pass a no-op ``emit`` off rank 0.
    """
    B, T = tokens.shape
    tracker = ForwardLogger(model, emit)

    # Warm-up: the first forward compiles fla's Triton kernels, which would swamp the timings
    with torch.autocast("cuda", dtype=torch.bfloat16):
        model(tokens)
    torch.cuda.synchronize()
    emit(f"[fwd] warm-up done | profiling one training-mode forward: batch {B} x seq {T}, bf16 autocast, grads on")

    tracker.active = True
    torch.cuda.reset_peak_memory_stats()
    t0, m0 = time.perf_counter(), torch.cuda.memory_allocated()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        logits = model(tokens)
    torch.cuda.synchronize()
    tracker.active = False

    ms = (time.perf_counter() - t0) * 1e3
    alloc = torch.cuda.memory_allocated()
    peak = max(tracker.peak, torch.cuda.max_memory_allocated())
    emit(
        f"[fwd] {'TOTAL':<26} {ms:9.1f} ms | {_fmt_bytes(alloc - m0)} (alloc {alloc / GB:.2f} GB) "
        f"| peak {peak / GB:.2f} GB | {B * T / (ms / 1e3):,.0f} tok/s (forward only)"
    )
    if not tracker.any_offloaded:
        emit(
            "[fwd] all weights resident on GPU: nothing is loaded/offloaded during forward "
            "(single-GPU cpu_offload only moves optimizer state, at the optimizer step)"
        )

    tracker.remove()
    del logits


# Example (CUDA only: KDA runs on flash-linear-attention's Triton kernels)
if __name__ == "__main__":
    import argparse

    from torchinfo import summary

    from helios.data.tokenizer import load_tokenizer, model_vocab_size
    from helios.utils.logging import setup_logging

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        default=None,
        help="model config YAML (default: configs/model/config.yaml)",
    )
    parser.add_argument("--batch-size", type=int, default=2, help="sequences per forward (training uses 4)")
    parser.add_argument("--seq-len", type=int, default=128, help="tokens per sequence (training uses 1024)")
    args = parser.parse_args()

    # Plain `python model.py` -> one GPU; `torchrun --nproc-per-node=N model.py` -> sharded over N GPUs
    device, mesh = setup_distributed()
    is_main = not dist.is_initialized() or dist.get_rank() == 0

    config = load_config(args.config)
    tokenizer = load_tokenizer(config.tokenizer)
    vocab_size = model_vocab_size(tokenizer, config.tokenizer)
    if is_main:
        print(
            f"Model: {config.model.full_name} | tokenizer {config.tokenizer.name} | vocab {vocab_size}"
        )

    model = build_model(vocab_size, config, device, mesh)
    print("Model Loaded")

    tokens = torch.randint(0, len(tokenizer), (args.batch_size, args.seq_len), device=device)
    print(f"Tokens Loaded {tokens}")


    # HELIOS_VERBOSE=1: per-step forward timing / memory / weight location
    if verbose_enabled():
        setup_logging()
        profile_forward(model, tokens, emit=log.info if is_main else (lambda *a: None))
    print("Forwards Pass")
    # with torch.autocast(device.type, dtype=torch.bfloat16):
    logits = model(tokens)

    if is_main:
        summary(
            model,
            input_data=tokens,
            depth=4,
            col_names=["input_size", "output_size", "num_params", "trainable"],
            verbose=1,
        )
        print(logits.shape)
        # [batch_size, seq_len, vocab_size]
    else:
        # FSDP collectives: every rank must run the same forward passes as rank 0's summary
        model(tokens)

    if dist.is_initialized():
        dist.destroy_process_group()
