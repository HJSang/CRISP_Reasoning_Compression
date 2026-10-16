"""KL-budgeted alpha targets with stop-token anchoring and outcome-gated annealing/refresh (actor side)."""

from dataclasses import replace
from functools import cache

import torch
import torch.distributed as dist

from miles.backends.training_utils.loss.hub.opsd_alpha import (
    anchor_stop_tokens, interpolate, kl_divergence, solve_alpha,
)
from miles.backends.training_utils.parallel import get_parallel_state
from miles.utils.opsd_alpha import advance, initial_state

SECTION_ROWS = 128


@cache
def stop_token_ids(hf_checkpoint: str, tokenizer_eos: int | None) -> tuple[int, ...]:
    """The model's real end-of-turn/EOS IDs: generation-config EOS IDs plus the tokenizer EOS."""
    from transformers import GenerationConfig

    configured = GenerationConfig.from_pretrained(hf_checkpoint, local_files_only=True).eos_token_id
    ids = set(configured if isinstance(configured, list) else [configured] if configured is not None else [])
    if tokenizer_eos is not None:
        ids.add(tokenizer_eos)
    if not ids:
        raise ValueError("Stop-token anchoring requires at least one EOS token ID")
    return tuple(sorted(ids))


def initialize_alpha(actor):
    args = actor.args
    actor.opsd_alpha_state = None
    actor.opsd_alpha_step_stats = None
    if getattr(args, "opsd_alpha_schedule", None) is None:
        return
    state = get_parallel_state()
    if dist.get_world_size() != state.tp.size:
        raise ValueError("The alpha schedule's train accuracy and statistics assume a single TP group (DP=PP=1)")
    if args.opsd_alpha_schedule == "per_update":
        return
    actor.opsd_alpha_state = initial_state(epsilon0=args.opsd_alpha_kl_budget, window=args.opsd_alpha_window)
    actor.opsd_alpha_stop_ids = stop_token_ids(args.hf_checkpoint, getattr(actor.tokenizer, "eos_token_id", None))
    actor.opsd_alpha_step_stats = None


@torch.no_grad()
def alpha_targets(actor, privileged, reference, *, device, rollout_id):
    """Combine PI and no-PI teacher distributions under the current KL budget; record step statistics."""
    if actor.args.opsd_alpha_schedule == "per_update":
        return per_update_targets(actor, privileged, reference, device=device, rollout_id=rollout_id)
    args, tp = actor.args, get_parallel_state().tp
    group = tp.group if tp.size > 1 else None
    epsilon = actor.opsd_alpha_state.epsilon
    collected = {name: [] for name in ("alpha", "kl_target", "kl_privileged", "stop_target", "stop_privileged",
                                       "final_stop_target", "final_stop_privileged")}
    result = []
    for q, r in zip(privileged, reference, strict=True):
        if (q.sample_index, q.rollout_id, q.response_ids) != (r.sample_index, r.rollout_id, r.response_ids):
            raise ValueError("Alpha targets require aligned PI and no-PI teacher distributions")
        width = q.log_probs.size(-1)
        local = torch.tensor([i - q.vocab_start for i in actor.opsd_alpha_stop_ids if 0 <= i - q.vocab_start < width],
                             dtype=torch.long, device=device)
        output = torch.empty_like(q.log_probs)
        sample = {name: [] for name in collected}
        for start in range(0, len(output), SECTION_ROWS):
            section = slice(start, start + SECTION_ROWS)
            log_plus, log_zero = q.log_probs[section].to(device), r.log_probs[section].to(device)
            alpha, log_target, kl_target = solve_alpha(
                log_plus, log_zero, epsilon=epsilon, alpha_max=args.opsd_alpha_max, group=group
            )
            if args.opsd_alpha_eos_anchor:
                log_target, _ = anchor_stop_tokens(log_target, log_zero, local, group=group)
            stop_target = _stop_mass(log_target, local, group)
            stop_privileged = _stop_mass(log_plus, local, group)
            sample["alpha"].append(alpha.float().cpu())
            sample["kl_target"].append(kl_target.float().cpu())
            sample["kl_privileged"].append(kl_divergence(log_plus, log_zero, group=group).float().cpu())
            sample["stop_target"].append(stop_target.float().cpu())
            sample["stop_privileged"].append(stop_privileged.float().cpu())
            output[section] = log_target.cpu()
        for name in ("alpha", "kl_target", "kl_privileged", "stop_target", "stop_privileged"):
            collected[name].append(torch.cat(sample[name]))
        if len(output):
            collected["final_stop_target"].append(collected["stop_target"][-1][-1:])
            collected["final_stop_privileged"].append(collected["stop_privileged"][-1][-1:])
        result.append(replace(q, log_probs=output))
    actor.opsd_alpha_step_stats = _step_statistics(collected, alpha_max=args.opsd_alpha_max, epsilon=epsilon)
    return result


@torch.no_grad()
def per_update_targets(actor, privileged, reference, *, device, rollout_id):
    """Fixed alpha for this update: log q_alpha = log_softmax(log q0 + alpha (log q+ - log q0)).

    alpha 1 and 0 return the PI and no-PI teacher tensors themselves, so those updates use exactly
    the targets of the 9/2 PI and OPD phases.
    """
    tp = get_parallel_state().tp
    group = tp.group if tp.size > 1 else None
    alpha = float(actor.args.opsd_alpha_values[rollout_id])
    kl_privileged, kl_target, result = [], [], []
    for q, r in zip(privileged, reference, strict=True):
        if (q.sample_index, q.rollout_id, q.response_ids) != (r.sample_index, r.rollout_id, r.response_ids):
            raise ValueError("Alpha targets require aligned PI and no-PI teacher distributions")
        output = q.log_probs if alpha == 1.0 else r.log_probs if alpha == 0.0 else torch.empty_like(q.log_probs)
        for start in range(0, len(q.log_probs), SECTION_ROWS):
            section = slice(start, start + SECTION_ROWS)
            log_plus, log_zero = q.log_probs[section].to(device), r.log_probs[section].to(device)
            privileged_kl = kl_divergence(log_plus, log_zero, group=group)
            kl_privileged.append(privileged_kl.float().cpu())
            if alpha in (0.0, 1.0):
                kl_target.append((privileged_kl * alpha).float().cpu())
                continue
            weights = torch.full(log_zero.shape[:1], alpha, dtype=log_zero.dtype, device=device)
            log_target = interpolate(log_zero, log_plus - log_zero, weights, group=group)
            kl_target.append(kl_divergence(log_target, log_zero, group=group).float().cpu())
            output[section] = log_target.cpu()
        result.append(replace(q, log_probs=output))
    mean = lambda parts: torch.cat(parts).mean().item() if parts else 0.0  # noqa: E731
    actor.opsd_alpha_step_stats = {"train/alpha_value": alpha, "train/alpha_kl_target_reference": mean(kl_target),
                                   "train/alpha_kl_privileged_reference": mean(kl_privileged)}
    return result


def complete_per_update_step(actor, *, rollout_id, rollout_data):
    rewards = [float(value) for value in rollout_data["raw_reward"]]
    metrics = {"train/step": rollout_id, **(actor.opsd_alpha_step_stats or {}),
               "train/alpha_train_accuracy": sum(rewards) / len(rewards) if rewards else 0.0}
    actor.opsd_alpha_step_stats = None
    return metrics


def _stop_mass(log_probs, local_columns, group):
    mass = log_probs[:, local_columns].exp().sum(-1)
    if group is not None:
        dist.all_reduce(mass, group=group)
    return mass


def _step_statistics(collected, *, alpha_max, epsilon):
    values = {name: torch.cat(parts) if parts else torch.empty(0) for name, parts in collected.items()}
    alpha = values["alpha"]
    quantiles = torch.quantile(alpha, torch.tensor([0.1, 0.5, 0.9])) if len(alpha) else torch.zeros(3)
    mean = lambda name: values[name].mean().item() if len(values[name]) else 0.0  # noqa: E731
    return {
        "train/alpha_epsilon": epsilon, "train/alpha_mean": mean("alpha"),
        "train/alpha_p10": quantiles[0].item(), "train/alpha_p50": quantiles[1].item(), "train/alpha_p90": quantiles[2].item(),
        "train/alpha_below_max_share": (alpha < alpha_max).float().mean().item() if len(alpha) else 0.0,
        "train/alpha_kl_target_reference": mean("kl_target"), "train/alpha_kl_privileged_reference": mean("kl_privileged"),
        "train/alpha_eos_target_prob": mean("stop_target"), "train/alpha_eos_privileged_prob": mean("stop_privileged"),
        "train/alpha_eos_target_prob_final": mean("final_stop_target"),
        "train/alpha_eos_privileged_prob_final": mean("final_stop_privileged"),
    }


def complete_alpha_step(actor, *, rollout_id, rollout_data):
    """Called after a successful update and the actor weight backup; may refresh the teacher slot."""
    rewards = [float(value) for value in rollout_data["raw_reward"]]
    if not rewards or any(value not in (0.0, 1.0) for value in rewards):
        raise ValueError("The alpha schedule requires binary graded train rewards for every rollout")
    accuracy = sum(rewards) / len(rewards)
    state, decision = advance(actor.opsd_alpha_state, train_accuracy=accuracy)
    if state.completed_updates != rollout_id + 1:
        raise ValueError("The alpha schedule cannot skip or repeat an update")
    if decision is not None and decision.refreshed:
        actor.weights_backuper.copy(src_tag="actor", dst_tag="teacher")
    actor.opsd_alpha_state = state
    metrics = {"train/step": rollout_id, **(actor.opsd_alpha_step_stats or {}), "train/alpha_train_accuracy": accuracy,
               "train/alpha_next_epsilon": state.epsilon, "train/alpha_teacher_source_update": state.teacher_source_update,
               "train/alpha_window_end": int(decision is not None)}
    if decision is not None:
        metrics |= {"train/alpha_window_accuracy": decision.window_accuracy,
                    "train/alpha_annealed": int(decision.annealed), "train/alpha_refreshed": int(decision.refreshed)}
    actor.opsd_alpha_step_stats = None
    return metrics
