
import torch
import torch.nn as nn
import torch.nn.functional as F


class GatedMLA(nn.Module):
    def __init__(
        self,
        dim=128,
        num_heads=4,
        head_dim=32,
        kv_latent_dim=64,
        dropout=0.0
    ):
        super().__init__()

        assert num_heads * head_dim > 0

        self.num_heads = num_heads
        self.head_dim = head_dim
        self.inner_dim = num_heads * head_dim
        self.dropout = dropout

        # Query projection
        self.q_proj = nn.Linear(dim, self.inner_dim, bias=False)

        # Shared compressed KV latent
        self.kv_down = nn.Linear(
            dim, kv_latent_dim, bias=False
        )
        self.kv_norm = nn.RMSNorm(kv_latent_dim)

        # Reconstruct keys and values from latent
        self.k_up = nn.Linear(
            kv_latent_dim, self.inner_dim, bias=False
        )
        self.v_up = nn.Linear(
            kv_latent_dim, self.inner_dim, bias=False
        )

        # Learned channel-wise output gate
        self.gate = nn.Linear(dim, self.inner_dim)

        # Final output projection
        self.out_proj = nn.Linear(self.inner_dim, dim, bias=False)

    def forward(self, x):
        B, T, C = x.shape

        # Q: [B, H, T, D]
        q = self.q_proj(x)
        q = q.view(B, T, self.num_heads, self.head_dim)
        q = q.transpose(1, 2)

        # Compress K and V into shared latent space
        z = self.kv_down(x)
        z = self.kv_norm(z)

        # Reconstruct K and V
        k = self.k_up(z)
        v = self.v_up(z)

        k = k.view(B, T, self.num_heads, self.head_dim)
        v = v.view(B, T, self.num_heads, self.head_dim)

        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        # Causal attention
        attn = F.scaled_dot_product_attention(
            q, k, v,
            is_causal=True,
            dropout_p=self.dropout if self.training else 0.0
        )

        # Merge heads
        attn = attn.transpose(1, 2).contiguous()
        attn = attn.view(B, T, self.inner_dim)

        # Output gate
        g = torch.sigmoid(self.gate(x))
        attn = attn * g

        # Final projection
        return self.out_proj(attn)


# Test
if __name__ == "__main__":
    model = GatedMLA(
        dim=128,
        num_heads=4,
        head_dim=32,
        kv_latent_dim=64
    )

    x = torch.randn(2, 128, 128)

    y = model(x)

    print("Output:", y.shape)

    y.mean().backward()

    print("Gradients OK")
