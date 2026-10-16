"""KL-budgeted interpolation between no-PI and PI teacher distributions (vocabulary-parallel).

For each response position the target is log q_alpha = log_softmax(log q0 + alpha * (log q+ - log q0)).
KL(q_alpha || q0) is nondecreasing in alpha >= 0 (its derivative is alpha * Var_{q_alpha}[log q+ - log q0]),
so the largest alpha in [0, alpha_max] within the budget is found by bisection. Inputs are normalized
log-probabilities over this rank's real vocabulary columns; ``group`` reduces over vocabulary shards.
"""

import torch
import torch.distributed as dist


def _reduce(value: torch.Tensor, group, op=dist.ReduceOp.SUM) -> torch.Tensor:
    if group is not None:
        dist.all_reduce(value, op=op, group=group)
    return value


def log_normalize(logits: torch.Tensor, *, group=None) -> torch.Tensor:
    maximum = logits.amax(-1, keepdim=True)
    _reduce(maximum, group, dist.ReduceOp.MAX)
    denominator = (logits - maximum).exp().sum(-1, keepdim=True)
    _reduce(denominator, group)
    return logits - maximum - denominator.log()


def kl_divergence(log_p: torch.Tensor, log_q: torch.Tensor, *, group=None) -> torch.Tensor:
    """Row-wise KL(p || q) over the full (sharded) vocabulary."""
    return _reduce((log_p.exp() * (log_p - log_q)).sum(-1), group)


def interpolate(log_zero: torch.Tensor, delta: torch.Tensor, alpha: torch.Tensor, *, group=None) -> torch.Tensor:
    return log_normalize(log_zero + alpha[:, None] * delta, group=group)


@torch.no_grad()
def solve_alpha(log_plus, log_zero, *, epsilon: float, alpha_max: float, iterations: int = 10, group=None):
    """Return (alpha, log q_alpha, KL(q_alpha || q0)) with the largest feasible alpha per row."""
    delta = log_plus - log_zero
    top = torch.full(log_zero.shape[:1], alpha_max, dtype=log_zero.dtype, device=log_zero.device)
    full_kl = kl_divergence(interpolate(log_zero, delta, top, group=group), log_zero, group=group)
    low, high = torch.zeros_like(top), top.clone()
    for _ in range(iterations):
        middle = (low + high) / 2
        feasible = kl_divergence(interpolate(log_zero, delta, middle, group=group), log_zero, group=group) <= epsilon
        low, high = torch.where(feasible, middle, low), torch.where(feasible, high, middle)
    alpha = torch.where(full_kl <= epsilon, top, low)
    log_target = interpolate(log_zero, delta, alpha, group=group)
    return alpha, log_target, kl_divergence(log_target, log_zero, group=group)


@torch.no_grad()
def anchor_stop_tokens(log_target, log_zero, eos_columns: torch.Tensor, *, group=None):
    """Give stop tokens their no-PI probabilities and rescale the rest to the remaining mass.

    ``eos_columns`` holds this shard's local column indices of the stop-token IDs (possibly empty).
    Returns the anchored log target and the per-row stop mass under the input target.
    """
    mask = torch.zeros(log_target.size(-1), dtype=torch.bool, device=log_target.device)
    mask[eos_columns] = True
    target_stop = _reduce(log_target[:, mask].exp().sum(-1), group)
    zero_stop = _reduce(log_zero[:, mask].exp().sum(-1), group)
    scale = (1 - zero_stop).clamp_min(1e-12).log() - (1 - target_stop).clamp_min(1e-12).log()
    anchored = log_target + scale[:, None]
    anchored[:, mask] = log_zero[:, mask]
    return anchored, target_stop
