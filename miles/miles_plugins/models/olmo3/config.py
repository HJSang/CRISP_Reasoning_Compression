"""Olmo-3 attention layout and RoPE read from a Hugging Face config (pure; no Megatron imports).

Olmo-3 alternates three sliding-window layers with one full-attention layer. Only the
full-attention layers use YaRN; the sliding layers keep plain RoPE with the same base
(OLMo-core, transformers 4.57 and >= 5.13, vLLM and SGLang agree). transformers 5.12
applies YaRN to every layer, so its Olmo-3 forward is not a reference for this model.

Three config layouts reach this module: transformers 4.x attributes (``rope_theta`` plus
``rope_scaling``), the flat transformers 5.x ``rope_parameters`` dict, and the per
layer-type ``rope_parameters`` of transformers >= 5.13.
"""

import math
from dataclasses import dataclass

import torch

SLIDING = "sliding_attention"
FULL = "full_attention"


# Not frozen: Megatron-Bridge's export copies the provider config and setattr()s every nested
# field (remove_non_pickleables). Treat instances as read-only.
@dataclass
class YarnParams:
    factor: float
    original_max_position_embeddings: int
    beta_fast: float
    beta_slow: float
    # Multiplies cos/sin (HF "attention_factor", Megatron "concentration factor").
    attention_factor: float
    truncate: bool = True


@dataclass
class Olmo3Layout:
    layer_types: tuple[str, ...]
    sliding_window: int
    sliding_rope_theta: float
    full_rope_theta: float
    full_yarn: YarnParams | None

    def is_sliding(self, layer_number: int) -> bool:
        """``layer_number`` is Megatron's 1-based global layer number."""
        return self.layer_types[layer_number - 1] == SLIDING

    @property
    def megatron_window_size(self) -> tuple[int, int]:
        # HF and SGLang attend to the last `sliding_window` keys including the query itself;
        # Megatron/TE count only the keys to the left of the query.
        return (self.sliding_window - 1, 0)

    @property
    def megatron_window_pattern(self) -> list[int]:
        """``window_attn_skip_freq`` list form: 1 marks a sliding-window layer."""
        return [int(layer_type == SLIDING) for layer_type in self.layer_types]

    def attention_factor(self, layer_number: int) -> float:
        if self.is_sliding(layer_number) or self.full_yarn is None:
            return 1.0
        return self.full_yarn.attention_factor


def olmo3_layout(hf_config) -> Olmo3Layout:
    layer_types = tuple(hf_config.layer_types)
    if len(layer_types) != hf_config.num_hidden_layers or not set(layer_types) <= {SLIDING, FULL}:
        raise ValueError("Olmo-3 needs one sliding/full attention type per layer")
    sliding, full = _rope_parameters(hf_config)
    if sliding.get("rope_type", "default") != "default":
        raise ValueError("Olmo-3 sliding-window layers use plain RoPE")
    return Olmo3Layout(
        layer_types=layer_types,
        sliding_window=int(hf_config.sliding_window),
        sliding_rope_theta=float(sliding["rope_theta"]),
        full_rope_theta=float(full["rope_theta"]),
        full_yarn=_yarn_params(full),
    )


def _rope_parameters(hf_config) -> tuple[dict, dict]:
    """(sliding, full) RoPE parameter dicts, each with its ``rope_theta``."""
    parameters = getattr(hf_config, "rope_parameters", None)
    if isinstance(parameters, dict) and FULL in parameters:
        return parameters[SLIDING], parameters[FULL]
    if isinstance(parameters, dict) and "rope_theta" in parameters:
        full = dict(parameters)
    else:
        full = {**(getattr(hf_config, "rope_scaling", None) or {}), "rope_theta": hf_config.rope_theta}
    # Flat layouts describe the full-attention layers; sliding layers keep plain RoPE at the same base.
    return {"rope_type": "default", "rope_theta": full["rope_theta"]}, full


def _yarn_params(full: dict) -> YarnParams | None:
    rope_type = full.get("rope_type", full.get("type", "default"))
    if rope_type == "default":
        return None
    if rope_type != "yarn" or "mscale" in full or "mscale_all_dim" in full:
        raise ValueError(f"Unsupported Olmo-3 full-attention RoPE: {rope_type}")
    factor = float(full["factor"])
    attention_factor = full.get("attention_factor")
    return YarnParams(
        factor=factor,
        original_max_position_embeddings=int(full["original_max_position_embeddings"]),
        beta_fast=float(full.get("beta_fast", 32.0)),
        beta_slow=float(full.get("beta_slow", 1.0)),
        attention_factor=float(attention_factor) if attention_factor is not None else 0.1 * math.log(factor) + 1.0,
        truncate=bool(full.get("truncate", True)),
    )


def yarn_inv_freq(dim: int, base: float, yarn: YarnParams, device=None) -> torch.Tensor:
    """YaRN inverse frequencies, as transformers' ``_compute_yarn_parameters`` computes them."""
    pos_freqs = base ** (torch.arange(0, dim, 2, dtype=torch.float32, device=device) / dim)
    extrapolation = 1.0 / pos_freqs
    interpolation = 1.0 / (yarn.factor * pos_freqs)
    low = _correction_dim(yarn.beta_fast, dim, base, yarn.original_max_position_embeddings)
    high = _correction_dim(yarn.beta_slow, dim, base, yarn.original_max_position_embeddings)
    if yarn.truncate:
        low, high = math.floor(low), math.ceil(high)
    low, high = max(low, 0), min(high, dim - 1)
    if low == high:
        high += 0.001
    ramp = torch.clamp((torch.arange(dim // 2, dtype=torch.float32, device=device) - low) / (high - low), 0, 1)
    extrapolation_weight = 1 - ramp
    return interpolation * (1 - extrapolation_weight) + extrapolation * extrapolation_weight


def _correction_dim(num_rotations: float, dim: int, base: float, max_position_embeddings: int) -> float:
    return (dim * math.log(max_position_embeddings / (num_rotations * 2 * math.pi))) / (2 * math.log(base))
