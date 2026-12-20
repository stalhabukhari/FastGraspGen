from functools import partial
from typing import Callable

import torch
from torch import Tensor


def rescale(t: Tensor, min_t: float = 0.0, max_t: float = 1.0) -> Tensor:
    return t * (max_t - min_t) + min_t


def mixture_sample(
    batch_size: int,
    device: torch.device,
    alpha: float = 1.9,
    beta: float = 1.0,
    eps_prob: float = 0.02,
):
    uniform_t = torch.rand(batch_size, device=device)
    beta_dist = torch.distributions.beta.Beta(alpha, beta)
    beta_t = beta_dist.sample((batch_size,)).squeeze().to(device)

    # 2% probability of uniform_t, 98% probability of beta_t
    flip_coin = torch.rand(batch_size, device=device) < eps_prob
    t = torch.where(flip_coin, uniform_t, beta_t)
    return t


def length_first_three_point_sample(
    batch_size: int,
    device: torch.device,
    length_sampler: Callable[[int, torch.device], Tensor],
    is_mid_point: bool = False,
    bias_with_mixture: bool = False,
) -> tuple[Tensor, Tensor, Tensor]:

    t, r = length_first_interval_sample(
        batch_size, device, length_sampler, bias_with_mixture
    )

    if is_mid_point:
        s = 0.5 * r + 0.5 * t
    else:
        w = torch.rand(batch_size, device=device) * 0.98 + 0.01  # [0.01, 0.99]
        s = w * r + (1 - w) * t

    return t, s, r


def length_first_interval_sample(
    batch_size: int,
    device: torch.device,
    length_sampler: Callable[[int, torch.device], Tensor],
    bias_with_mixture: bool = False,
) -> tuple[Tensor, Tensor]:
    length = length_sampler(batch_size, device)

    if bias_with_mixture:
        t = mixture_sample(batch_size, device) * (1 - length)
        r = t + length
    else:
        t = torch.rand(batch_size, device=device) * (1 - length)
        r = t + length

    return t, r


def beta_length_sampler(
    batch_size: int,
    device: torch.device,
    alpha: float = 0.5,
    beta: float = 0.5,
    min_length: float = 0.01,
    max_length: float = 1.0,
) -> Tensor:
    alpha = torch.tensor([alpha], device=device)
    beta = torch.tensor([beta], device=device)
    length = torch.distributions.beta.Beta(alpha, beta).sample((batch_size,)).squeeze()
    return rescale(length, min_length, max_length)


def create_single_t_sampler(
    fn_type="mixture", min_t=0.0, max_t=1.0
) -> Callable[[int, torch.device], Tensor]:
    assert fn_type in ["mixture"], "Unsupported fn_type for single t sampler"
    fn = mixture_sample

    def sample_fn(batch_size: int, device: torch.device) -> Tensor:
        return rescale(fn(batch_size, device), min_t=min_t, max_t=max_t)

    return sample_fn


def three_point_sample(
    batch_size: int,
    device: torch.device,
    single_t_sampler: Callable[[int, torch.device], Tensor],
) -> tuple[Tensor, Tensor, Tensor]:
    """
    Sample three time points t, s, r such that t <= s <= r.
    The time points are sampled from the single time point sampler.
    """
    t_raw = single_t_sampler(batch_size, device)
    r_raw = single_t_sampler(batch_size, device)

    t = torch.minimum(t_raw, r_raw)
    r = torch.maximum(t_raw, r_raw)

    w = torch.rand(batch_size, device=device)
    s = w * r + (1 - w) * t

    return t, s, r


def create_three_point_sampler(
    fn_type="interval_length_first_midpoint",
    alpha=1.5,
    beta=1.5,
    min_length=0.01,
    bias_with_mixture=False,
    min_t=0.01,
    max_t=1.0,
) -> Callable[[int, torch.device], Tensor]:
    if fn_type == "interval_length_first_midpoint":
        length_sampler = partial(
            beta_length_sampler,
            alpha=alpha,
            beta=beta,
            min_length=min_length,
        )
        return partial(
            length_first_three_point_sample,
            length_sampler=length_sampler,
            is_mid_point=True,
            bias_with_mixture=bias_with_mixture,
        )
    elif fn_type == "ordered":
        single_t_sampler = create_single_t_sampler(
            fn_type="mixture", min_t=min_t, max_t=max_t
        )
        return partial(three_point_sample, single_t_sampler=single_t_sampler)
    else:
        raise ValueError(f"Unsupported fn_type: {fn_type}")
