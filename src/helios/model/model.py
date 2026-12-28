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

from helios.model.blocks.moe import MoE
from helios.model.blocks.sdpa import SDPA
from helios.model.blocks.stage import Stage

from torchao.optim import AdamW8bit

# Global configuration toggles
OFFLOAD_TO_CPU = (
    True  # True: stream stages between CPU & GPU | False: keep full model on GPU
)
PREFETCH_STAGES = (
    24  # Number of future stages to preload onto GPU ahead of the active stage
)


class Helios(nn.Module):
    def __init__(self, vocab, num_stages, num_experts, dim, hidden_dim, top_k=2):
        super().__init__()
        self.offload = OFFLOAD_TO_CPU
        self.prefetch_stages = max(1, PREFETCH_STAGES)
        initial_device = "cpu" if self.offload else "cuda"

        self.embed = nn.Embedding(vocab, dim, device="cuda")
        self.stages = nn.ModuleList(
            Stage(num_experts, dim, hidden_dim, i, top_k=top_k).to(initial_device)
            for i in range(num_stages)
        )
        self.norm = nn.RMSNorm(dim, eps=1e-6, device="cuda")
        self.head = nn.Linear(dim, vocab, bias=False, device="cuda")

        # Share embedding and output projection weights
        self.head.weight = self.embed.weight

        if self.offload:
            self.copy_stream = torch.cuda.Stream()
            self._register_backward_hooks()

    def _is_on_cpu(self, module: nn.Module) -> bool:
        p = next(module.parameters(), None)
        return p is not None and p.device.type == "cpu"

    def _register_backward_hooks(self):
        for i, stage in enumerate(self.stages):

            def make_pre_hook(idx):
                def pre_hook(module, grad_output):
                    if not self.offload:
                        return
                    # Wait for any in-flight H2D transfers on copy_stream
                    torch.cuda.current_stream().wait_stream(self.copy_stream)

                    # Fallback if current stage wasn't prefetched yet (e.g., last stage)
                    if self._is_on_cpu(module):
                        module.to("cuda")

                    # Prefetch up to `prefetch_stages` previous stages in reverse order
                    with torch.cuda.stream(self.copy_stream):
                        for offset in range(1, self.prefetch_stages + 1):
                            prev_idx = idx - offset
                            if prev_idx >= 0 and self._is_on_cpu(self.stages[prev_idx]):
                                self.stages[prev_idx].to("cuda", non_blocking=True)

                return pre_hook

            def make_post_hook(idx):
                def post_hook(module, grad_input, grad_output):
                    if not self.offload:
                        return
                    # Wait for backward compute to finish before moving weights/grads back to CPU
                    torch.cuda.current_stream().synchronize()
                    module.to("cpu")

                return post_hook

            stage.register_full_backward_pre_hook(make_pre_hook(i))
            stage.register_full_backward_hook(make_post_hook(i))

    def forward(self, tokens):
        x = self.embed(tokens)  # (B, T, dim)

        # Fast path: full model stays on GPU
        if not self.offload:
            for stage in self.stages:
                x = stage(x)
            return self.head(self.norm(x))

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

            # Save activations to CPU during forward; unpack back to CUDA during backward
            with torch.autograd.graph.save_on_cpu(pin_memory=True):
                x = stage(x)

            # Wait for compute on current stage before offloading it back to CPU
            torch.cuda.current_stream().synchronize()
            stage.to("cpu")

        return self.head(self.norm(x))  # (B, T, vocab)


if __name__ == "__main__":
    import time

    dim_size = 512
    vocab = 49152
    num_experts = 32
    hidden_size = 1024
    no_stage = 80
    layer = Helios(vocab, no_stage, num_experts, dim_size, hidden_size)

    # optimizer = AdamW8bit(
    #     layer.parameters(),
    #     lr=3e-4,
    #     weight_decay=0.1,
    # )
    #
    params = sum(p.numel() for p in layer.parameters())
    size = sum(p.numel() * p.element_size() for p in layer.parameters())
    print(f"{params:,} weights, {size / 1e6} MB")

    for device in ["cuda"]:
        # if device == "cuda" and not torch.cuda.is_available():
        #     continue
        x = torch.randint(0, vocab, (1, 3), device=device)  # (B, T) token IDs
        # optimizer.zero_grad(set_to_none=True)
        # y = layer(x)
        # y.pow(2).mean().backward()
        # optimizer.step()
        #
        # print(x.shape)
        # print(y.shape)
        # assert y.shape == (1, 3, vocab)
        # assert y.isfinite().all()

        # num_runs = 5
        # optimizer.zero_grad(set_to_none=True)
        # if device == "cuda":
        #     torch.cuda.synchronize()
        # start = time.perf_counter()
        # for _ in range(num_runs):
        #     y =layer(x)
        #     y.pow(2).mean().backward()
        #     optimizer.step()
        # if device == "cuda":
        #     torch.cuda.synchronize()
        #
        # elapsed = time.perf_counter() - start
        # print(
        #     f"Full train loop {device}: total {elapsed * 1000:.3f} ms | avg {(elapsed * 1000) / num_runs:.3f} ms per run"
        # )

        num_runs = 5
        with torch.no_grad():
            if device == "cuda":
                torch.cuda.synchronize()
            start = time.perf_counter()
            for _ in range(num_runs):
                layer(x)
            if device == "cuda":
                torch.cuda.synchronize()

        elapsed = time.perf_counter() - start
        print(
            f"{device}: total {elapsed * 1000:.3f} ms | avg {(elapsed * 1000) / num_runs:.3f} ms per run"
        )
