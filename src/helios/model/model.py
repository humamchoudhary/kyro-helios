"""
Helios (Kimi-K3 Style) Top-Level Backbone Model.

What it is:
    The full end-to-end causal sequence architecture assembling embeddings, the
    initial dense warmup block, stacked hybrid KDA / Gated-MLA + Stable
    LatentMoE stages connected by Block Attention Residuals, and the final
    untied language-modeling projection head.

Basic Idea & Math (End-to-End Forward Dataflow):
    Given input token indices t in {0..V-1}^{B x S} (and optional projected
    multimodal patch tokens from the vision encoder):

    1. Input Embedding:
           B_0 = EmbedTokens(t)                        in R^{B x S x d}

    2. Layer 0 — Initial Dense Warmup (`dense_inital`):
           Runs KDA + Dense SiTU-GLU FFN (d -> d_ffn -> d) so initial token
           features stabilize before entering sparse expert routers.

    3. Layers 1 .. L-1 — Stacked Hybrid Stages (`stage`):
           Interleaves Kimi Delta Attention (`kdattn`) and Gated Multi-Head
           Latent Attention (`gated_mha`) in a 3:1 ratio (ending on a final
           global Gated MLA layer), paired at every layer with `StableLatentMoE`
           (always-on full-width shared experts + top-k routed half-width latent
           experts) and routed across depth via `Block AttnRes`:

               { B_0, B_1, ..., B_N } = HybridStages(B_0)

    4. Final Depth Aggregation, Normalization & Output Logits:
           h_final = sum_{j=0}^{N} Softmax_j( w_out^T RMSNorm(B_j) ) * B_j
           logits  = RMSNorm(h_final) W_head           in R^{B x S x V}
"""

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

from helios.model.blocks.stage import Stage
from helios.model.config import HeliosConfig


class Helios(nn.Module):
    """Every size comes from ``cfg`` (configs/model/config.yaml).

    ``device``  where the embedding, final norm and LM head live (and the stages
                when not offloading).
    ``offload`` stream stages CPU <-> GPU during forward. Inference only; ``None``
                means ``cfg.offload.enabled``. The trainer always passes ``False``.
    """

    def __init__(self, cfg: HeliosConfig, device="cuda", offload=None):
        super().__init__()
        self.config = cfg
        arch = cfg.architecture

        self.offload = cfg.offload.enabled if offload is None else offload
        self.prefetch_stages = max(1, cfg.offload.prefetch_stages)
        self.gradient_checkpointing = False  # set by the trainer (train.activation_checkpointing)

        device = torch.device(device)
        if self.offload and device.type != "cuda":
            raise ValueError("offload streams stages to a CUDA device; pass device='cuda'")
        initial_device = torch.device("cpu") if self.offload else device

        self.embed = nn.Embedding(arch.vocab_size, arch.dim, device=device)
        with initial_device:
            self.stages = nn.ModuleList(Stage(cfg, i) for i in range(arch.num_stages))
        self.norm = nn.RMSNorm(arch.dim, eps=arch.norm_eps, device=device)
        self.head = nn.Linear(arch.dim, arch.vocab_size, bias=False, device=device)

        # Share embedding and output projection weights
        self.tie_weights()

        self.copy_stream = torch.cuda.Stream(device) if self.offload else None

    def tie_weights(self):
        """Point the LM head at the embedding matrix (call again after loading weights with assign=True)."""
        if self.config.architecture.tie_embeddings:
            self.head.weight = self.embed.weight

    def place(self, device, offload, prefetch_stages=None):
        """Move the weights for inference.

        embed / norm / head go to ``device``; the stages stay in CPU RAM when
        ``offload`` (forward streams them in) or go to ``device`` otherwise.
        """
        device = torch.device(device)
        if offload and device.type != "cuda":
            raise ValueError("offload streams stages to a CUDA device")
        self.offload = offload
        if prefetch_stages is not None:
            self.prefetch_stages = max(1, prefetch_stages)

        self.embed.to(device)
        self.norm.to(device)
        self.head.to(device)
        self.stages.to("cpu" if offload else device)
        self.copy_stream = torch.cuda.Stream(device) if offload else None
        return self

    def _is_on_cpu(self, module: nn.Module) -> bool:
        p = next(module.parameters(), None)
        return p is not None and p.device.type == "cpu"

    def hidden_states(self, tokens):
        """Final-normed hidden states (B, T, dim): ``forward`` without the LM head.

        The trainer uses this so the LM head + loss can run in chunks without
        materializing the full (B, T, vocab) logits.
        """
        x = self.embed(tokens)  # (B, T, dim)

        # Fast path: full model stays on GPU
        if not self.offload:
            use_checkpoint = self.gradient_checkpointing and self.training and torch.is_grad_enabled()
            for stage in self.stages:
                x = checkpoint(stage, x, use_reentrant=False) if use_checkpoint else stage(x)
            return self.norm(x)

        if torch.is_grad_enabled():
            raise RuntimeError(
                "offload is inference-only: run under torch.no_grad(), or build the model with offload=False"
            )

        # Offload path: preload initial window [0 .. prefetch_stages] onto GPU
        initial_window = min(len(self.stages), self.prefetch_stages + 1)
        with torch.cuda.stream(self.copy_stream):
            for j in range(initial_window):
                if self._is_on_cpu(self.stages[j]):
                    self.stages[j].to("cuda", non_blocking=True)

        for i, stage in enumerate(self.stages):
            # Ensure current stage's copy has completed before running forward
            torch.cuda.current_stream().wait_stream(self.copy_stream)
            if self._is_on_cpu(stage):
                stage.to("cuda")

            # Queue the stage at the leading edge of the prefetch window
            next_prefetch_idx = i + self.prefetch_stages
            if next_prefetch_idx < len(self.stages):
                with torch.cuda.stream(self.copy_stream):
                    if self._is_on_cpu(self.stages[next_prefetch_idx]):
                        self.stages[next_prefetch_idx].to("cuda", non_blocking=True)

            x = stage(x)

            # Wait for compute on current stage before offloading it back to CPU
            torch.cuda.current_stream().synchronize()
            stage.to("cpu")

        return self.norm(x)

    def forward(self, tokens):
        return self.head(self.hidden_states(tokens))  # (B, T, vocab)


def count_parameters(model):
    """Unique parameters (tied embedding / head counted once) and their size in bytes."""
    params = {id(p): p for p in model.parameters()}.values()
    return sum(p.numel() for p in params), sum(p.numel() * p.element_size() for p in params)


if __name__ == "__main__":
    import argparse
    import time

    from helios.model.config import load_model_config

    parser = argparse.ArgumentParser(description="Build Helios from the model config and time a forward pass")
    parser.add_argument("--config", default=None, help="default: configs/model/config.yaml")
    parser.add_argument("--tokens", type=int, default=3, help="sequence length of the random input")
    parser.add_argument("--runs", type=int, default=5)
    args = parser.parse_args()

    cfg = load_model_config(args.config)
    layer = Helios(cfg)

    params, size = count_parameters(layer)
    print(f"{params:,} weights, {size / 1e6} MB | offload {layer.offload} (prefetch {layer.prefetch_stages})")

    device = "cuda"
    x = torch.randint(0, cfg.architecture.vocab_size, (1, args.tokens), device=device)  # (B, T) token IDs

    with torch.no_grad():
        torch.cuda.synchronize()
        start = time.perf_counter()
        for _ in range(args.runs):
            layer(x)
        torch.cuda.synchronize()

    elapsed = time.perf_counter() - start
    print(f"{device}: total {elapsed * 1000:.3f} ms | avg {(elapsed * 1000) / args.runs:.3f} ms per run")
