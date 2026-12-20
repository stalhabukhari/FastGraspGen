# Adapted from https://github.com/robotgradient/grasp_diffusion (MIT License,
# Copyright (c) 2022 Julen Urain), itself based on https://github.com/FlyingGiraffe/vnn
# (MIT License, Copyright (c) 2021 Congyue Deng). License texts: THIRD_PARTY_LICENSES.

import torch
import torch.nn as nn
from .equiv_layers import (
    VNLinearLeakyReLU,
    VNLinear,
    VNResnetBlockFC,
    VNLeakyReLU,
    get_graph_feature_cross,
)


def meanpool(x, dim=-1, keepdim=False):
    out = x.mean(dim=dim, keepdim=keepdim)
    return out


class VNNPointnet2(nn.Module):
    """SO(3)-equivariant point-cloud encoder: VNN_ResnetPointnet with the [B, C, 3]
    latent flattened to [B, out_features] (Vector Neurons, Deng et al. ICCV 2021).
    """

    def __init__(self, out_features=510, device="cpu"):
        super().__init__()
        assert (
            out_features % 3 == 0
        ), f"out_features must be a multiple of 3: {out_features}"

        self.vnn_resnet = VNN_ResnetPointnet(c_dim=int(out_features / 3), device=device)

    def forward(self, pc):

        xyz_feats = self.vnn_resnet(pc)
        return xyz_feats.reshape(pc.shape[0], -1)


class VNN_ResnetPointnet(nn.Module):
    """DGCNN-based VNN vision_encoder network with ResNet blocks.

    Args:
        c_dim (int): dimension of latent code c
        hidden_dim (int): hidden dimension of the network
    """

    def __init__(self, c_dim=128, hidden_dim=128, k=20, device="cpu"):
        super().__init__()
        self.c_dim = c_dim
        self.k = k

        self.conv_pos = VNLinearLeakyReLU(
            3, 128, negative_slope=0.0, share_nonlinearity=False
        )
        self.fc_pos = VNLinear(128, 2 * hidden_dim)
        self.block_0 = VNResnetBlockFC(2 * hidden_dim, hidden_dim)
        self.block_1 = VNResnetBlockFC(2 * hidden_dim, hidden_dim)
        self.block_2 = VNResnetBlockFC(2 * hidden_dim, hidden_dim)
        self.block_3 = VNResnetBlockFC(2 * hidden_dim, hidden_dim)
        self.block_4 = VNResnetBlockFC(2 * hidden_dim, hidden_dim)
        self.fc_c = VNLinear(hidden_dim, c_dim)

        self.actvn_c = VNLeakyReLU(
            hidden_dim, negative_slope=0.0, share_nonlinearity=False
        )
        self.pool = meanpool

        self.device = device

    def forward(self, p):
        # xyz only: extra point channels would be stacked onto the vector axis
        assert p.shape[-1] == 3, f"Expected xyz points [B, N, 3], got {tuple(p.shape)}"
        p = p.unsqueeze(1).transpose(2, 3)
        feat = get_graph_feature_cross(p, k=self.k, device=self.device)
        net = self.conv_pos(feat)
        net = self.pool(net, dim=-1)

        net = self.fc_pos(net)

        net = self.block_0(net)
        pooled = self.pool(net, dim=-1, keepdim=True).expand(net.size())
        net = torch.cat([net, pooled], dim=1)

        net = self.block_1(net)
        pooled = self.pool(net, dim=-1, keepdim=True).expand(net.size())
        net = torch.cat([net, pooled], dim=1)

        net = self.block_2(net)
        pooled = self.pool(net, dim=-1, keepdim=True).expand(net.size())
        net = torch.cat([net, pooled], dim=1)

        net = self.block_3(net)
        pooled = self.pool(net, dim=-1, keepdim=True).expand(net.size())
        net = torch.cat([net, pooled], dim=1)

        net = self.block_4(net)

        # Recude to  B x F
        net = self.pool(net, dim=-1)

        c = self.fc_c(self.actvn_c(net))
        return c
