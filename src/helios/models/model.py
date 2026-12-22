import torch
import torch.nn as nn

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
            [ResSublayer(dim, fn, use_checkpoint=config.attn_res.checkpoint) for fn in layers]
        )

    def forward(self, outs, keys):
        for sublayer in self.sublayers:
            outs, keys = sublayer(outs, keys)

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

        # N stages
        self.stages = nn.ModuleList(
            [Stage(self.config) for _ in range(self.config.architecture.n_stages)]
        )

        # Final depth mix: the LM head also picks across all layer outputs
        self.out_mixer = DepthMixer(dim, use_checkpoint=self.config.attn_res.checkpoint)

        # Final normalization
        self.norm = nn.RMSNorm(dim)

        # Language model head
        self.lm_head = nn.Linear(dim, vocab_size, bias=False)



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


# Example (CUDA only: KDA runs on flash-linear-attention's Triton kernels)
if __name__ == "__main__":
    import argparse

    from torchinfo import summary

    from helios.data.tokenizer import load_tokenizer, model_vocab_size

    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=None, help="model config YAML (default: configs/model/config.yaml)")
    args = parser.parse_args()

    config = load_config(args.config)
    tokenizer = load_tokenizer(config.tokenizer)
    vocab_size = model_vocab_size(tokenizer, config.tokenizer)
    print(f"Model: {config.model.full_name} | tokenizer {config.tokenizer.name} | vocab {vocab_size}")

    device = "cuda"

    model = HybridTransformer(vocab_size=vocab_size, config=config).to(device)

    tokens = torch.randint(0, len(tokenizer), (2, 128), device=device)

    with torch.autocast(device, dtype=torch.bfloat16):
        logits = model(tokens)

        summary(
            model,
            input_data=tokens,
            depth=4,
            col_names=["input_size", "output_size", "num_params", "trainable"],
            verbose=1,
        )

    print(logits.shape)
    # [2, 128, vocab_size]
