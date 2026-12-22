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



class Stage(nn.Module):
    """N x (HybridAttention + MoE) then 1 x (Gated MLA + MoE).

    The residual state is the AttnRes pair ``(outs, keys)``. Every sublayer reads
    from all earlier outputs and appends its own.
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
            )
        )
        layers.append(moe())

        self.sublayers = nn.ModuleList(
            [
                ResSublayer(dim, fn, use_checkpoint=config.attn_res.checkpoint)
                for fn in layers
            ]
        )

    def forward(self, outs, keys):
        for sublayer in self.sublayers:
            outs, keys = sublayer(outs, keys)

        return outs, keys


class StageGroup(nn.Module):
    def __init__(self, stages):
        super().__init__()
        self.stages = nn.ModuleList(stages)

    def forward(self, outs, keys):
        for stage in self.stages:
            out, keys = stage(outs, keys)
        return outs, keys


class HybridTransformer(nn.Module):
    def __init__(self, vocab_size, config: HeliosConfig | None = None):
        # vocab_size comes from the tokenizer: helios.data.tokenizer.model_vocab_size
        super().__init__()

        # All hyperparameters come from configs/model/config.yaml unless a config is passed
        print(config)
        self.config = config if config is not None else load_config()
        dim = self.config.architecture.dim

        offload = CPUOffloadPolicy(pin_memory=False)

        # Token embedding
        self.embedding = nn.Embedding(vocab_size, dim)

        # N stages
        stages = [Stage(self.config) for _ in range(self.config.architecture.n_stages)]
        group_size = self.config.sharding.stage_group
        if self.config.sharding.shard:
            self.stages = nn.ModuleList(
                [
                    StageGroup(stages[i : i + group_size])
                    for i in range(0, len(stages), group_size)
                ]
            )
        else:
            self.stages = nn.ModuleList(
                [
                    StageGroup(stages[i : i + group_size])
                    for i in range(0, len(stages), group_size)
                ]
            )

        # Final depth mix: the LM head also picks across all layer outputs
        self.out_mixer = DepthMixer(dim, use_checkpoint=self.config.attn_res.checkpoint)

        # Final normalization
        self.norm = nn.RMSNorm(dim)

        # Language model head
        self.lm_head = nn.Linear(dim, vocab_size, bias=False)

        if self.config.sharding.shard:
            # Initialize distributed environment
            local_rank = int(os.environ["LOCAL_RANK"])
            torch.cuda.set_device(local_rank)

            dist.init_process_group("nccl")

            mesh = init_device_mesh("cuda", (dist.get_world_size(),))

            # Shard each top-level component.
            fully_shard(self.embedding, mesh=mesh, offload_policy=offload)

            for stage in self.stages:
                fully_shard(stage, mesh=mesh, offload_policy=offload)

            fully_shard(self.out_mixer, mesh=mesh, offload_policy=offload)

            fully_shard(self.norm, mesh=mesh, offload_policy=offload)

            fully_shard(self.lm_head, mesh=mesh, offload_policy=offload)

            # Shard any remaining parameters.
            fully_shard(self, mesh=mesh, offload_policy=offload)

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

    config = load_config(args.config)
    tokenizer = load_tokenizer(config.tokenizer)
    vocab_size = model_vocab_size(tokenizer, config.tokenizer)
    print(
        f"Model: {config.model.full_name} | tokenizer {config.tokenizer.name} | vocab {vocab_size}"
    )

    device = "cuda"

    model = HybridTransformer(vocab_size=vocab_size, config=config).to(device)

    tokens = torch.randint(0, len(tokenizer), (2, 128), device=device)

    # with torch.autocast(device, dtype=torch.bfloat16):
    logits = model(tokens)

    summary(
        model,
        input_data=tokens,
        depth=4,
        col_names=["input_size", "output_size", "num_params", "trainable"],
        verbose=1,
    )

    print(logits.shape)
    # model_size(model)
    # [2, 128, vocab_size]
