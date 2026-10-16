"""Olmo-3 query/key RMSNorm over the full projection width under tensor parallelism.

HF Olmo-3 normalizes ``q_proj(x)`` over all ``num_heads * head_dim`` features (and
``k_proj(x)`` over all KV features) before splitting heads. Megatron's ``qk_layernorm``
normalizes each head separately, and under TP each rank only holds a slice of the heads.
Each rank therefore sums the squares of its slice, the sums are all-reduced over the TP
group, and the rank scales its slice by its shard of the norm weight. The weight is a
dim-0 tensor-parallel parameter: every rank owns the gradient of its own shard, so it
needs no TP gradient reduction, and gradient-norm accounting counts each shard once.
"""

import torch
import torch.distributed as dist
from torch import nn


class _AllReduceSum(torch.autograd.Function):
    """All-reduce in forward and backward: every rank's output depends on every rank's input."""

    @staticmethod
    def forward(ctx, tensor, group):
        ctx.group = group
        tensor = tensor.clone()
        dist.all_reduce(tensor, group=group)
        return tensor

    @staticmethod
    def backward(ctx, grad):
        grad = grad.clone()
        dist.all_reduce(grad, group=ctx.group)
        return grad, None


def full_width_rms_norm(x, weight, *, eps: float, full_width: int, group=None) -> torch.Tensor:
    """RMSNorm of ``x`` (``[..., local_heads, head_dim]``) over the full head set split across ``group``.

    ``group=None`` means this rank holds every head (TP=1).

    Matches HF ``Olmo3RMSNorm``: fp32 statistics, the weight applied in fp32, then the input dtype.
    """
    shape = x.shape
    local = x.reshape(*shape[:-2], shape[-2] * shape[-1]).float()
    sum_of_squares = local.pow(2).sum(-1, keepdim=True)
    if group is not None:
        sum_of_squares = _AllReduceSum.apply(sum_of_squares, group)
    normalized = local * torch.rsqrt(sum_of_squares / full_width + eps)
    return (weight.float() * normalized).to(x.dtype).view(shape)


class FullWidthRMSNorm(nn.Module):
    """Megatron q_layernorm/k_layernorm builder target: ``cls(hidden_size=head_dim, config=..., eps=...)``.

    Subclasses pick the head count (query heads or KV groups) the HF norm spans.
    """

    heads_field: str

    def __init__(self, hidden_size: int, config, eps: float = 1e-6):
        super().__init__()
        # Imported here so the norm math stays importable (and CPU-testable) without Megatron.
        from megatron.core import parallel_state
        from megatron.core.tensor_parallel.layers import set_tensor_model_parallel_attributes

        heads = getattr(config, self.heads_field)
        tp_size = config.tensor_model_parallel_size
        if heads % tp_size:
            raise ValueError(f"Olmo-3 full-width QK norm needs {self.heads_field} divisible by the TP size")
        self.eps = eps
        self.full_width = heads * hidden_size
        self.tp_size = tp_size
        device = "cpu" if config.use_cpu_initialization else torch.cuda.current_device()
        self.weight = nn.Parameter(
            torch.ones(heads // tp_size * hidden_size, dtype=config.params_dtype, device=device)
        )
        set_tensor_model_parallel_attributes(self.weight, is_parallel=True, dim=0, stride=1)
        self.group = parallel_state.get_tensor_model_parallel_group() if tp_size > 1 else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return full_width_rms_norm(x, self.weight, eps=self.eps, full_width=self.full_width, group=self.group)

    def sharded_state_dict(self, prefix: str = "", sharded_offsets: tuple = (), metadata: dict | None = None):
        from megatron.core.transformer.utils import make_sharded_tensors_for_checkpoint

        state_dict = self.state_dict(prefix="", keep_vars=True)
        return make_sharded_tensors_for_checkpoint(state_dict, prefix, {"weight": 0}, sharded_offsets)


class Olmo3QueryNorm(FullWidthRMSNorm):
    heads_field = "num_attention_heads"


class Olmo3KeyNorm(FullWidthRMSNorm):
    heads_field = "num_query_groups"
