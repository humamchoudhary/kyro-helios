import torch
import torch.nn as nn

from helios.models.blocks.delta_attention import KimiDeltaAttention
from helios.models.blocks.sliding_attention import SlidingWindowAttention


class HybridAttention(nn.Module):
    def __init__(self, dim, num_heads=4, window_size=128, kda_mode="chunk"):
        super().__init__()

        self.kda = KimiDeltaAttention(dim=dim, num_heads=num_heads, mode=kda_mode)

        self.sliding = SlidingWindowAttention(
            dim=dim, num_heads=num_heads, window_size=window_size
        )

        self.combine = nn.Linear(dim * 2, dim)

    def forward(self, x):

        # Long-term memory
        delta_out = self.kda(x)

        # Local token retrieval
        sliding_out = self.sliding(x)

        # Combine both branches
        out = torch.cat([delta_out, sliding_out], dim=-1)

        return self.combine(out)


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
