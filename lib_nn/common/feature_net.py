import torch
import torch.nn as nn
import numpy as np


def get_activation(name="relu"):
    if name == "gelu":
        return nn.GELU
    elif name == "silu":
        return nn.SiLU
    elif name == "relu":
        return nn.ReLU
    else:
        raise NotImplementedError(f"{name}")


class GaussianFourierProjection(nn.Module):
    """Gaussian random features for encoding time steps."""

    def __init__(self, embed_dim, scale=30.0):
        super().__init__()
        # Randomly sample weights during initialization. These weights are fixed
        # during optimization and are not trainable.
        assert embed_dim % 2 == 0, "Embed dimension must be even."
        self.W = nn.Parameter(torch.randn(embed_dim // 2) * scale, requires_grad=False)

    def forward(self, x):
        x_proj = torch.einsum("...,b->...b", x, self.W) * 2 * np.pi
        return torch.cat([torch.sin(x_proj), torch.cos(x_proj)], dim=-1)
