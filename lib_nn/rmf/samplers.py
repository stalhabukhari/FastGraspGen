import math

import torch

from lib_nn.common import math_utils as mutils


def _flow_map_rollout(model, H_0, ts, refine_step=False):
    """Advance H_0 through the time grid `ts` ([K+1]) with flow-map steps
    (model.forward_flow) from node to node. Optionally append a final 1-step
    refinement.
    """
    B = H_0.shape[0]
    H_t = H_0.clone()
    for k in range(ts.shape[0] - 1):
        H_t = model.forward_flow(H_t, ts[k].expand(B), ts[k + 1].expand(B))
    if refine_step:
        H_t = _refine_1step(model, H_t)
    return H_t


def sample_multiflow(
    model,
    H_0,
    nsteps=20,
    t_min=0.0,
    t_max=1.0,
):
    """Multi-step flow-map sampling: iterate ``forward_flow`` over sub-intervals.

    Splits [t_min, t_max] into ``nsteps`` equal intervals and advances the state
    with each sub-interval's average velocity u(H_t, t_k, t_{k+1}) — the exact
    flow-map step (not an Euler step on the instantaneous velocity). This is the
    multi-step generalization of the ``one-pass`` scheme: for ``nsteps=1`` it
    reduces to a single ``forward_flow(H_0, t_min, t_max)``.
    """
    ts = torch.linspace(t_min, t_max, nsteps + 1, device=H_0.device)
    return _flow_map_rollout(model, H_0, ts)


def sample_one_pass(model, H_0, nsteps=1, t_min=0.0, t_max=1.0):
    """Single flow-map jump from t_min to t_max; ``nsteps`` is accepted for the common
    sampler signature and ignored."""
    return sample_multiflow(model, H_0, nsteps=1, t_min=t_min, t_max=t_max)


def _euler_step(H_t, v_t, d_t):
    R_t, p_t = H_t[..., :3, :3], H_t[..., :3, 3]
    v_t_p, v_t_omega = v_t[..., :3], v_t[..., 3:]
    p_t = p_t + v_t_p * d_t
    R_t = mutils.R_update(R_t, v_t_omega * d_t)
    # construct H
    H_tt = torch.zeros_like(H_t)
    H_tt[..., :3, :3] = R_t
    H_tt[..., :3, 3] = p_t
    H_tt[..., 3, 3] = 1.0
    return H_tt


def _refine_1step(model, H_t):
    B = H_t.shape[0]
    device = H_t.device
    r = t = torch.ones((B), device=device)
    H_1_pred = model.forward_with_svd(H_t, t, r)
    return H_1_pred


@torch.no_grad()
def sample_eulerint(
    model,
    H_0,
    nsteps=20,
    t_min=0.0,
    t_max=1.0,
    refine_step=False,
):
    """Euler integration of the instantaneous velocity u(H_t, t, r=t) on a uniform
    time grid; with ``refine_step``, the last of ``nsteps`` steps is a 1-step endpoint
    prediction."""
    if refine_step:
        nsteps = nsteps - 1
    B = H_0.shape[0]
    device = H_0.device

    H_t = H_0.clone()
    if nsteps > 0:
        # Set-up time
        ts = torch.linspace(t_min, t_max, nsteps + 1)
        t_1 = ts[0]
        for t_2 in ts[1:]:
            r = t = torch.ones((B), device=device) * t_1
            d_t = t_2 - t_1

            # step
            v_t = model.average_velocity(H_t, t, r)
            H_t = _euler_step(H_t, v_t, d_t)

            t_1 = t_2
        H_last = H_t

    if refine_step:
        H_last = _refine_1step(model, H_t)

    return H_last


@torch.no_grad()
def sample_ddim(
    model,
    H_0,
    nsteps=20,
    t_min=0.0,
    t_max=1.0,
    t_schedule="uniform",  # "uniform", "exp"
    refine_step=False,
):
    """DDIM-like deterministic endpoint iteration (no re-noising): from each node
    t_k < t_max of the time grid, the flow map jumps to t_max, and the predicted
    endpoint is the state at the next node (nsteps network evaluations).
    ``refine_step`` appends a 1-step endpoint prediction."""
    B = H_0.shape[0]
    device = H_0.device

    H_t = H_0.clone()
    if nsteps > 0:
        # Set-up time
        if t_schedule == "uniform":
            ts = torch.linspace(t_min, t_max, nsteps + 1, device=device)
        elif t_schedule == "exp":
            ts = [t_min] + [1 - (0.5 ** (i + 1)) for i in range(nsteps - 1)] + [t_max]
            ts = torch.tensor(ts, device=device)
        else:
            raise ValueError(f"Unknown t_schedule: {t_schedule}")
        t_2 = torch.ones((B), device=device) * t_max
        # the last node is t_max itself, from which the jump to t_max is the identity
        for t in ts[:-1]:
            t_1 = torch.ones((B), device=device) * t
            H_t = model.forward_flow(H_t, t_1, t_2)
        H_last = H_t

    if refine_step:
        H_last = _refine_1step(model, H_t)

    return H_last


def sample_ddim_auto_refine(
    model, H_0, nsteps=20, t_min=0.0, t_max=1.0, t_schedule="uniform"
):
    """``sample_ddim`` whose last of ``nsteps`` steps is a 1-step refinement
    whenever nsteps > 1."""
    refine_step = nsteps > 1
    return sample_ddim(
        model,
        H_0,
        nsteps=nsteps - 1 if refine_step else nsteps,
        t_min=t_min,
        t_max=t_max,
        t_schedule=t_schedule,
        refine_step=refine_step,
    )


# ---------------------------------------------------------------------------
# Flow-map samplers with non-uniform step schedules.
#
# annealed-flow:  larger steps early, smaller steps near t_max (quadratic or
#                 exponential annealing of the time grid).
# predict-refine: one large prediction step toward the endpoint, then a few
#                 refinement steps whose size shrinks exponentially.
# Both advance the pose with flow-map steps (`model.forward_flow`, the forward
# flow of the predicted endpoint) from time node to time node (`_flow_map_rollout`).
# ---------------------------------------------------------------------------


def _annealed_time_schedule(
    nsteps, t_min=0.0, t_max=1.0, schedule="quadratic", rate=3.0, device=None
):
    """Front-loaded time grid on [t_min, t_max]: large steps early, small late.

    `frac(u)` remaps uniform progress u in [0, 1] with a derivative that is large
    at u=0 and decays toward u=1, so consecutive time gaps shrink monotonically.
    Returns ts of shape [nsteps + 1], strictly increasing from t_min to t_max.
    """
    u = torch.linspace(0.0, 1.0, nsteps + 1, device=device)
    if schedule == "quadratic":
        frac = 1.0 - (1.0 - u) ** 2  # frac'(u) = 2(1-u): linear decay to 0
    elif schedule == "exponential":
        frac = (1.0 - torch.exp(-rate * u)) / (1.0 - math.exp(-rate))  # frac'~e^{-ru}
    else:
        raise ValueError(f"Unknown schedule: {schedule}")
    return t_min + (t_max - t_min) * frac


def _predict_refine_schedule(nsteps, t_min=0.0, t_max=1.0, decay=0.5, device=None):
    """Time grid with one large initial step and exponentially shrinking steps.

    The remaining gap to t_max contracts by `decay` each step,
        t_k = t_max - decay**k * (t_max - t_min),
    with the final node pinned exactly to t_max. The first (largest) gap is the
    1-step prediction; the rest are the refinement steps.
    Returns ts of shape [nsteps + 1], strictly increasing.
    """
    k = torch.arange(1, nsteps, device=device, dtype=torch.float32)
    mid = t_max - decay**k * (t_max - t_min)  # [nsteps - 1]
    return torch.cat(
        [
            torch.full((1,), float(t_min), device=device),
            mid,
            torch.full((1,), float(t_max), device=device),
        ]
    )


@torch.no_grad()
def sample_annealed_flow(
    model,
    H_0,
    nsteps=20,
    t_min=0.0,
    t_max=1.0,
    schedule="quadratic",  # "quadratic" or "exponential"
    rate=3.0,
    refine_step=False,
):
    """Annealed flow-map sampler: large steps early, small steps near t_max."""
    if refine_step:
        nsteps -= 1
    ts = (
        _annealed_time_schedule(nsteps, t_min, t_max, schedule, rate, H_0.device)
        if nsteps > 0
        else H_0.new_empty(0)
    )
    return _flow_map_rollout(model, H_0, ts, refine_step)


@torch.no_grad()
def sample_predict_refine(
    model,
    H_0,
    nsteps=20,
    t_min=0.0,
    t_max=1.0,
    decay=0.5,  # remaining-gap contraction per refinement step, in (0, 1)
    refine_step=False,
):
    """Predict-refine sampler: one large prediction step + exp-shrinking refinements."""
    if refine_step:
        nsteps -= 1
    ts = (
        _predict_refine_schedule(nsteps, t_min, t_max, decay, H_0.device)
        if nsteps > 0
        else H_0.new_empty(0)
    )
    return _flow_map_rollout(model, H_0, ts, refine_step)
