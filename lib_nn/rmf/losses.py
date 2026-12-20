import torch

from lib_nn.common import math_utils as mutils


def interpolate_so3r3(H_0, H_1, t):
    """Geodesic interpolation on SO(3) × R³ at time t ∈ [0, 1].

    R_t = R_0 @ exp_SO3(t * log_SO3(R_0^T R_1))
    p_t = (1 - t) * p_0 + t * p_1

    Args:
        H_0: [..., 4, 4] source pose (noise; mutils.sample_so3_r3)
        H_1: [..., 4, 4] target pose (ground-truth grasp)
        t:   [...] interpolation time
    Returns:
        H_t: [..., 4, 4] interpolated pose
    """
    R_0, p_0 = H_0[..., :3, :3], H_0[..., :3, 3]
    R_1, p_1 = H_1[..., :3, :3], H_1[..., :3, 3]
    t = t[..., None]
    # interpolate translation
    p_t = (1.0 - t) * p_0 + t * p_1
    # interpolate rotation
    omega = mutils.r_diff(R_0, R_1)  # Log_{R_0}(R_1)
    R_t = mutils.R_update(R_0, t * omega)
    # construct H
    H_t = torch.zeros_like(H_0)
    H_t[..., :3, :3] = R_t
    H_t[..., :3, 3] = p_t
    H_t[..., 3, 3] = 1.0
    return H_t


def _loss_fm_so3r3(
    H_t,
    H_1_pred,
    H_1_gt,
    loss_scale,
    scale_t=1.0,
    norm_type="l1",
):
    R_t = H_t[..., :3, :3]
    R_gt, p_gt = H_1_gt[..., :3, :3], H_1_gt[..., :3, 3]
    R_pred, p_pred = H_1_pred[..., :3, :3], H_1_pred[..., :3, 3]
    loss_scale = loss_scale[..., None]

    # translation loss
    loss_p = (p_pred - p_gt) / loss_scale * scale_t

    # rotation loss
    R_t_T = R_t.transpose(-2, -1)
    phi_gt = mutils.so3_log_th(torch.matmul(R_t_T, R_gt))  # Log_{R_t}(R₁)
    phi_pred = mutils.so3_log_th(torch.matmul(R_t_T, R_pred))  # Log_{R_t}(R̂₁)
    loss_R = (phi_pred - phi_gt) / loss_scale

    if norm_type == "l1":
        loss_p = loss_p.abs()
        loss_R = loss_R.abs()
    elif norm_type == "l2":
        loss_p = loss_p.pow(2)
        loss_R = loss_R.pow(2)
    else:
        raise ValueError(f"Unsupported norm_type: {norm_type}")
    loss_p = loss_p.sum(-1).mean()
    loss_R = loss_R.sum(-1).mean()
    return loss_p, loss_R


def loss_fm_so3r3(
    model,
    H_1,
    t,
    t_clip: float = 0.01,
    weight_t: float = 1.0,
    weight_R: float = 1.0,
    scale_t=1.0,
    clamp_max=None,
    norm_type="l1",
):
    B = H_1.shape[0]
    device = H_1.device
    # sample
    with torch.no_grad():
        H_0 = mutils.sample_so3_r3(B).to(device, torch.float32)
        H_t = interpolate_so3r3(H_0, H_1, t)
    # predict
    H_1_pred = model.forward_with_svd(H_t, t, t)  # B x 4 x 4
    # loss
    loss_scale = torch.clamp(1 - t, min=t_clip)
    loss_t, loss_R = _loss_fm_so3r3(H_t, H_1_pred, H_1, loss_scale, scale_t, norm_type)
    # weight and clamp
    loss_tw = loss_t * weight_t
    loss_Rw = loss_R * weight_R
    if clamp_max is not None:
        loss_tw = torch.clamp(loss_tw, max=clamp_max)
        loss_Rw = torch.clamp(loss_Rw, max=clamp_max)
    loss_fm = loss_tw + loss_Rw
    assert not torch.isnan(loss_fm).any(), "NaN detected in loss_fm"
    # collect
    loss_dict = {
        "loss_fm_t": loss_t.detach().item(),
        "loss_fm_R": loss_R.detach().item(),
    }
    return loss_fm, loss_dict


def loss_sg_so3r3(
    model,
    H_1,
    t,
    s,
    r,
    t_clip=0.1,
    weight_t: float = 1.0,
    weight_R: float = 1.0,
    scale_t=1.0,
    clamp_max=None,
    norm_type="l1",
):
    """SplitMeanFlow semigroup consistency on SO(3) × R³."""
    B = H_1.shape[0]
    device = H_1.device

    H_0 = mutils.sample_so3_r3(B).to(device, torch.float32)
    H_t = interpolate_so3r3(H_0, H_1, t)

    # Two-step flow map t→s→r (frozen target; no gradient through network)
    with torch.no_grad():
        H_s = model.forward_flow(H_t, t, s)
        H_r = model.forward_flow(H_s, s, r)

    R_t, p_t = H_t[..., :3, :3], H_t[..., :3, 3]
    R_r, p_r = H_r[..., :3, :3], H_r[..., :3, 3]
    # loss on velocity
    loss_scale = ((1 - s) / (1 - s).clamp(min=t_clip))[..., None]
    dt = (r - t).clamp(min=1e-4)[..., None]
    v_p = (p_r - p_t) / dt
    v_omega = mutils.r_diff(R_t, R_r) / dt
    v_pred = model.average_velocity(H_t, t, r)
    v_p_pred, v_omega_pred = v_pred[..., :3], v_pred[..., 3:]
    loss_p = (v_p_pred - v_p) * loss_scale * scale_t
    loss_R = (v_omega_pred - v_omega) * loss_scale
    if norm_type == "l1":
        loss_p = loss_p.abs()
        loss_R = loss_R.abs()
    elif norm_type == "l2":
        loss_p = loss_p.pow(2)
        loss_R = loss_R.pow(2)
    else:
        raise ValueError(f"Unsupported norm_type: {norm_type}")
    loss_p = loss_p.sum(-1).mean()
    loss_R = loss_R.sum(-1).mean()
    # weight and clamp
    loss_pw = loss_p * weight_t
    loss_Rw = loss_R * weight_R
    if clamp_max is not None:
        loss_pw = torch.clamp(loss_pw, max=clamp_max)
        loss_Rw = torch.clamp(loss_Rw, max=clamp_max)
    loss_sg = loss_pw + loss_Rw
    assert not torch.isnan(loss_sg).any(), "NaN detected in loss_sg"
    # collect
    loss_dict = {
        "loss_sg_t": loss_p.detach().item(),
        "loss_sg_R": loss_R.detach().item(),
    }
    return loss_sg, loss_dict
