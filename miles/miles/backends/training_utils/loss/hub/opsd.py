"""Worker-local dense targets and reference OPSD reduction (PP1, CP1, THD)."""

from dataclasses import dataclass

import torch

from miles.backends.training_utils.loss.hub.opsd_math import OPSDLossConfig, opsd_per_token_loss
from miles.utils.opsd_cyclic import cyclic_divergence_beta, cyclic_token_clip


@dataclass(frozen=True)
class OPSDTarget:
    sample_index: int
    rollout_id: int
    response_ids: tuple[int, ...]
    temperature: float
    vocab_size: int
    vocab_start: int
    log_probs: torch.Tensor  # Detached CPU [response positions, real local vocab].


def response_logits(logits, total_lengths, response_lengths):
    """Yield prediction rows for response IDs, never across a packed boundary."""
    if logits.ndim != 3 or logits.size(0) != 1:
        raise ValueError("OPSD expects THD logits shaped [1, packed_tokens, local_vocab]")
    offset = 0
    for total, response in zip(total_lengths, response_lengths, strict=True):
        if not 0 <= response < total:
            raise ValueError("OPSD requires a nonempty prefix and a valid response length")
        end = offset + total
        if end > logits.size(1):
            raise ValueError("OPSD packed lengths exceed the model output")
        yield logits[0, end - response - 1 : end - 1]
        offset = end


def reference_loss(logits, batch, *, config, vocab_size, vocab_start=0, group=None, reduction="reference"):
    """Mean over valid tokens in this microbatch, matching the author function.

    Megatron subsequently averages microbatches and DP ranks. Do not apply Miles'
    usual sum-of-sequence-means scaling or call this a global valid-token mean.
    """
    chunks = response_logits(logits, batch["total_lengths"], batch["response_lengths"])
    rows = zip(
        chunks,
        batch["opsd_targets"],
        batch["sample_indices"],
        batch["unconcat_tokens"],
        batch["loss_masks"],
        batch["opsd_rollout_ids"],
        strict=True,
    )
    losses, masks = [], []
    for student, target, sample_index, tokens, mask, rollout_id in rows:
        response = student.size(0)
        actual_ids = tuple(tokens[-response:].tolist()) if response else ()
        if (target.sample_index, target.rollout_id, target.response_ids) != (sample_index, rollout_id, actual_ids):
            raise ValueError("OPSD target sample/response alignment mismatch")
        if (target.temperature, target.vocab_size, target.vocab_start) != (config.temperature, vocab_size, vocab_start):
            raise ValueError("OPSD teacher/student distribution contract mismatch")
        if target.log_probs.device.type != "cpu" or target.log_probs.requires_grad:
            raise ValueError("OPSD cached targets must be detached CPU tensors")
        mask = torch.as_tensor(mask, device=logits.device)
        if mask.shape != (response,) or not torch.all((mask == 0) | (mask == 1)):
            raise ValueError("OPSD requires one binary loss mask per response token")
        losses.append(opsd_per_token_loss(student, target.log_probs, vocab_size=vocab_size, config=config, group=group))
        masks.append(mask.bool())
    mask = torch.cat(masks)
    count = mask.sum()
    if count.item() == 0:
        raise ValueError("OPSD reference reduction is undefined for a microbatch with zero valid tokens")
    if reduction == "sample_mean":
        if any(not sample_mask.any().item() for sample_mask in masks):
            raise ValueError("OPSD sample mean requires valid tokens in every response")
        return torch.stack([loss[sample_mask].mean() for loss, sample_mask in zip(losses, masks, strict=True)]).mean(), count
    if reduction != "reference":
        raise ValueError(f"Unknown OPSD reduction: {reduction}")
    return torch.cat(losses)[mask].sum() / count, count


def opsd_loss_function(args, batch, logits):
    # Imported at the framework boundary; the numerical contract remains CPU-testable.
    from miles.backends.training_utils.parallel import get_parallel_state

    tp = get_parallel_state().tp
    pi_clip = getattr(args, "opsd_cyclic_pi_token_clip", None) is not None
    token_clip = _pi_only_token_clip(args, batch) if pi_clip else args.opsd_token_clip or None
    divergence = getattr(args, "opsd_cyclic_opd_divergence", "forward") != "forward"
    beta = cyclic_divergence_beta(args, _single_rollout_id(batch)) if divergence else args.opsd_beta
    config = OPSDLossConfig(beta=beta, temperature=args.opsd_temperature, token_clip=token_clip)
    loss_kwargs = dict(
        vocab_size=args.vocab_size,
        vocab_start=tp.rank * logits.size(-1),
        group=tp.group if tp.size > 1 else None,
        reduction=getattr(args, "opsd_reduction", "reference"),
    )
    loss, count = reference_loss(logits, batch, config=config, **loss_kwargs)
    # The trainer aggregates metric sums over the rollout count. Fixed-size
    # microbatches need sample weighting here; this does not scale autograd.
    samples = len(batch["response_lengths"])
    values = torch.stack((loss.detach().new_tensor(samples), loss.detach() * samples, count.to(loss.dtype)))
    keys = ["opsd_loss", "opsd_valid_tokens"]
    if pi_clip:
        # Diagnostic only: the same objective without the clip shows how much divergence the clip removes.
        with torch.no_grad():
            unclipped, _ = reference_loss(
                logits.detach(), batch, config=OPSDLossConfig(beta=args.opsd_beta, temperature=args.opsd_temperature,
                                                              token_clip=None), **loss_kwargs)
        values = torch.cat((values, torch.stack((unclipped.to(loss.dtype) * samples,
                                                 loss.detach().new_tensor(token_clip or 0.0) * samples))))
        keys += ["opsd_unclipped_loss", "opsd_token_clip"]
    if divergence:
        # Diagnostic only: both directions on the same batch, so the logged objective's direction is checkable.
        with torch.no_grad():
            both = [reference_loss(logits.detach(), batch, config=OPSDLossConfig(
                beta=direction, temperature=args.opsd_temperature, token_clip=None), **loss_kwargs)[0]
                for direction in (0.0, 1.0)]
        values = torch.cat((values, torch.stack([kl.to(loss.dtype) * samples for kl in both])))
        keys += ["opsd_forward_kl", "opsd_reverse_kl"]
    return (
        loss,
        torch.ones((), dtype=torch.int64, device=logits.device),
        {"keys": keys, "values": values},
    )


def _single_rollout_id(batch):
    rollout_ids = set(batch["opsd_rollout_ids"])
    if len(rollout_ids) != 1:
        raise ValueError("Phase-specific OPSD losses require one rollout per microbatch")
    return rollout_ids.pop()


def _pi_only_token_clip(args, batch):
    """Every sample in a microbatch comes from one rollout; its scheduled context selects the clip."""
    if args.opsd_token_clip:
        raise ValueError("The PI-only token clip cannot combine with a static --opsd-token-clip")
    return cyclic_token_clip(args, _single_rollout_id(batch))
