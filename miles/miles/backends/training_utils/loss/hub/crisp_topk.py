"""CRISP reverse KL over the teacher's top-k tokens plus one bucket for the rest of the vocabulary.

The KL over the partition {each teacher top-k token, everything else} lower-bounds the full-vocabulary
KL(student || teacher) and equals it once k reaches the vocabulary. The student side is exact and
differentiable (its own logits); only the teacher is truncated, to what an SGLang server returns
(``miles.rollout.crisp``).
"""

import math

import torch
import torch.distributed as dist
import torch.nn.functional as F

from miles.backends.training_utils.loss.hub.losses import policy_loss_function
from miles.backends.training_utils.loss.hub.response_layout import response_layout
from miles.backends.training_utils.parallel import get_parallel_state

# Floors both rest-of-vocabulary masses: a float32 teacher top-k can sum to one or slightly above.
_REST_FLOOR = 1e-8


def _group_size(group: dist.ProcessGroup | None) -> int:
    # None explicitly means an unsharded vocabulary, not the default world group.
    return 1 if group is None else dist.get_world_size(group)


class _VocabLogSoftmax(torch.autograd.Function):
    """log-softmax over a vocabulary split across the ranks of ``group``."""

    @staticmethod
    def forward(ctx, logits, group):
        maximum = (
            logits.amax(-1, keepdim=True) if logits.size(-1) else logits.new_full((*logits.shape[:-1], 1), -math.inf)
        )
        dist.all_reduce(maximum, op=dist.ReduceOp.MAX, group=group)
        shifted = logits - maximum
        denominator = shifted.exp().sum(-1, keepdim=True)
        dist.all_reduce(denominator, group=group)
        result = shifted - denominator.log()
        ctx.group = group
        ctx.save_for_backward(result)
        return result

    @staticmethod
    def backward(ctx, grad_output):
        (log_probs,) = ctx.saved_tensors
        total_grad = grad_output.sum(-1, keepdim=True)
        dist.all_reduce(total_grad, group=ctx.group)
        return grad_output - log_probs.exp() * total_grad, None


class _SumVocab(torch.autograd.Function):
    @staticmethod
    def forward(ctx, value, group):
        result = value.clone()
        dist.all_reduce(result, group=group)
        return result

    @staticmethod
    def backward(ctx, grad_output):
        # The scalar loss is replicated across TP. Reducing backward again would multiply its gradient by TP size.
        return grad_output, None


def vocab_log_softmax(logits: torch.Tensor, *, vocab_size: int, group: dist.ProcessGroup | None = None) -> torch.Tensor:
    """Normalize [positions, local padded vocabulary] over the real IDs; the local padding columns are dropped.

    FP64 is kept for oracle tests; FP16/BF16 inputs use FP32 for the distribution calculation.
    """
    size, width = _group_size(group), logits.size(-1)
    if not 0 < vocab_size <= width * size:
        raise ValueError("Real vocabulary must fit the padded vocabulary shards")
    rank = 0 if size == 1 else dist.get_rank(group)
    values = logits[:, : min(width, max(0, vocab_size - rank * width))]
    if values.dtype != torch.float64:
        values = values.float()
    return F.log_softmax(values, dim=-1) if size == 1 else _VocabLogSoftmax.apply(values, group)


def topk_reverse_kl(student_logits, teacher_ids, teacher_log_probs, *, vocab_size, vocab_start=0, group=None):
    """One KL per response position: logits [positions, local vocab], teacher arrays [positions, k].

    Under vocabulary parallelism each rank contributes the teacher tokens of its own shard.
    """
    log_p = vocab_log_softmax(student_logits, vocab_size=vocab_size, group=group)
    width = log_p.size(-1)
    local_ids = teacher_ids.to(log_p.device).long() - vocab_start
    local = (local_ids >= 0) & (local_ids < width)
    log_q = teacher_log_probs.to(device=log_p.device, dtype=log_p.dtype)
    picked = log_p.gather(-1, local_ids.clamp(0, width - 1))
    head = (picked.exp() * local * (picked - log_q)).sum(-1)
    # Student mass outside the teacher's top-k, summed directly: 1 - (top-k mass) cancels when that mass is near one.
    rest = torch.cat((log_p.exp(), log_p.new_zeros(log_p.size(0), 1)), dim=-1)
    rest = rest.scatter(-1, torch.where(local, local_ids, width), 0.0).sum(-1)
    if _group_size(group) > 1:
        head, rest = _SumVocab.apply(head, group), _SumVocab.apply(rest, group)
    teacher_rest = -torch.expm1(torch.logsumexp(log_q.double(), dim=-1)).to(log_p.dtype)
    rest, teacher_rest = rest.clamp_min(_REST_FLOOR), teacher_rest.clamp_min(_REST_FLOOR)
    return head + rest * (rest.log() - teacher_rest.log())


def crisp_topk_loss_function(args, batch, logits, sum_of_sample_mean):
    """Custom loss (--loss-type custom_loss): per-response token mean, averaged over responses by the caller."""
    tp = get_parallel_state().tp
    vocab_start, group = tp.rank * logits.size(-1), tp.group if tp.size > 1 else None
    teacher_ids, teacher_log_probs = batch["teacher_topk_token_ids"], batch["teacher_topk_log_probs"]

    def teacher_rows(sample_index: int, positions: torch.Tensor) -> torch.Tensor:
        # One side tensor per row: [k, 2] of (token id, log-prob). Vocabulary ids are exact in float64.
        ids = torch.as_tensor(teacher_ids[sample_index]).to(dtype=torch.float64, device="cpu")
        log_probs = torch.as_tensor(teacher_log_probs[sample_index]).to(dtype=torch.float64, device="cpu")
        return torch.stack((ids, log_probs), dim=-1)[positions]

    def reverse_kl_rows(chunk_logits, targets, teacher):
        return {
            "reverse_kl": topk_reverse_kl(
                chunk_logits, teacher[..., 0], teacher[..., 1], vocab_size=args.vocab_size,
                vocab_start=vocab_start, group=group,
            )
        }

    layout = response_layout(args, batch, logits, sum_of_sample_mean)
    reverse_kl = layout.map_logit_rows(logits, reverse_kl_rows, side=teacher_rows)["reverse_kl"]
    loss = layout.sum_of_sample_mean(reverse_kl)
    return loss, {"opsd_reverse_kl": loss.detach()}


def crisp_grpo_loss_function(args, batch, logits, sum_of_sample_mean):
    """GRPO policy loss on the task reward plus --opd-kl-coef times the top-k reverse KL to the teacher."""
    policy_loss, policy_log = policy_loss_function(args, batch, logits, sum_of_sample_mean)
    reverse_kl, kl_log = crisp_topk_loss_function(args, batch, logits, sum_of_sample_mean)
    return policy_loss + args.opd_kl_coef * reverse_kl, policy_log | kl_log
