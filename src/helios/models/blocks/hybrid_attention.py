import torch
import torch.nn as nn

from helios.models.blocks.delta_attention import KimiDeltaAttention
from helios.models.blocks.sliding_attention import SlidingWindowAttention


class HybridAttention(nn.Module):
    """KDA (long-range memory) and sliding-window attention (local detail) in parallel.

    Each branch already ends in its own output projection, so their outputs are
    summed: a Linear over the concatenation would just be a second linear map
    stacked on those projections.
    """

    def __init__(
        self,
        dim,
        num_heads=4,
        window_size=128,
        kda_mode="chunk",
        kda_safe_gate=False,
        kda_lower_bound=None,
        rope_base=10000.0,
    ):
        super().__init__()

        self.kda = KimiDeltaAttention(
            dim=dim, num_heads=num_heads, mode=kda_mode, safe_gate=kda_safe_gate, lower_bound=kda_lower_bound
        )

        self.sliding = SlidingWindowAttention(
            dim=dim, num_heads=num_heads, window_size=window_size, rope_base=rope_base
        )

    def forward(self, x):
        return self.kda(x) + self.sliding(x)


if __name__ == "__main__":

    def test_model(model, name):
        x = torch.randn(2, 128, 256, requires_grad=True)

        # Forward pass
        y = model(x)

        assert y.shape == x.shape, "Wrong output shape"
        assert torch.isfinite(y).all(), "NaN or Inf detected"

        # Backward pass
        loss = y.mean()
        loss.backward()

        assert x.grad is not None, "No input gradients"

        print(f"{name}: PASS")

    test_model(KimiDeltaAttention(256, 4), "KDA")

    test_model(SlidingWindowAttention(256, 4, 128), "Sliding")

    test_model(HybridAttention(256, 4, 128), "Hybrid")
