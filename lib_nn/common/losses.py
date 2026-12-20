import torch
import torch.nn.functional as F


def loss_sdf(sdf_pred, sdf_gt, clip_delta=0.6):
    """SDF reconstruction loss: L1 between predicted and gt SDF values, both clipped
    to [-10, clip_delta]."""
    pred_clip_sdf = torch.clip(sdf_pred, -10.0, clip_delta)
    target_clip_sdf = torch.clip(sdf_gt, -10.0, clip_delta)
    l_rec = F.l1_loss(pred_clip_sdf, target_clip_sdf, reduction="mean")
    return l_rec
