import os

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


# Example (CUDA only: KDA runs on flash-linear-attention's Triton kernels)
if __name__ == "__main__":
    import argparse

    from torchinfo import summary

    from helios.data.tokenizer import load_tokenizer, model_vocab_size

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        default=None,
        help="model config YAML (default: configs/model/config.yaml)",
    )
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

    tokens = torch.randint(0, len(tokenizer), (2, 128), device=device)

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
        # [2, 128, vocab_size]
    else:
        # FSDP collectives: every rank must run the same forward passes as rank 0's summary
        model(tokens)

    if dist.is_initialized():
        dist.destroy_process_group()
