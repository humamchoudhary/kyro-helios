
import torch
import torch.nn as nn
import torch.nn.functional as F


class SlidingWindowAttention(nn.Module):

    def __init__(
        self,
        dim,
        num_heads=4,
        window_size=128
    ):
        super().__init__()

        assert dim % num_heads == 0

        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.window_size = window_size

        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)

        self.out_proj = nn.Linear(dim, dim)

    def forward(self, x):

        B, T, D = x.shape

        H = self.num_heads
        K = self.head_dim

        # Project Q, K, V
        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)

        # Split into heads
        q = q.view(B, T, H, K).transpose(1, 2)
        k = k.view(B, T, H, K).transpose(1, 2)
        v = v.view(B, T, H, K).transpose(1, 2)

        # Create causal sliding window mask
        positions = torch.arange(T, device=x.device)

        distance = positions[:, None] - positions[None, :]

        mask = (
            (distance >= 0) &
            (distance < self.window_size)
        )

        # Attention
        out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=mask
        )

        # Merge heads
        out = out.transpose(1, 2).reshape(B, T, D)

        return self.out_proj(out)
if __name__ == "__main__":
    model = SlidingWindowAttention(
        dim=256,
        num_heads=4,
        window_size=128
    )

    x = torch.randn(2, 512, 256)

    y = model(x)

    print(y.shape)

# torch.Size([2, 512, 256])
