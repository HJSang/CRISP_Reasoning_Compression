"""Megatron-Core building blocks for Olmo-3 (Olmo3ForCausalLM).

An Olmo-3 block has no input norm: ``h = h + norm_attn(attn(h))`` then
``h = h + norm_mlp(mlp(h))``. Queries and keys go through a full-width RMSNorm before
RoPE. Sliding layers use plain RoPE; full-attention layers use YaRN, whose attention
factor scales cos/sin. GPTModel computes one rotary embedding per forward, so the
model-level embedding returns the stacked (sliding, full) pair and each attention
layer selects its own entry, as the Megatron-Bridge Gemma 3 provider does.
"""

from functools import partial

import torch
from megatron.core.extensions.transformer_engine import (
    TEColumnParallelLinear,
    TEDotProductAttention,
    TENorm,
    TERowParallelLinear,
)
from megatron.core.fusions.fused_bias_dropout import get_bias_dropout_add
from megatron.core.models.common.embeddings.rotary_pos_embedding import RotaryEmbedding
from megatron.core.transformer.attention import SelfAttention, SelfAttentionSubmodules
from megatron.core.transformer.enums import AttnMaskType
from megatron.core.transformer.mlp import MLP, MLPSubmodules
from megatron.core.transformer.spec_utils import ModuleSpec
from megatron.core.transformer.transformer_layer import TransformerLayer, TransformerLayerSubmodules

from miles_plugins.models.olmo3.config import Olmo3Layout, yarn_inv_freq
from miles_plugins.models.olmo3.qk_norm import Olmo3KeyNorm, Olmo3QueryNorm


def olmo3_layer_spec(config) -> ModuleSpec:
    """Post-norm block; the per-layer sliding window comes from config.window_attn_skip_freq."""
    return ModuleSpec(
        module=TransformerLayer,
        submodules=TransformerLayerSubmodules(
            self_attention=ModuleSpec(
                module=Olmo3SelfAttention,
                params={"attn_mask_type": AttnMaskType.causal},
                submodules=SelfAttentionSubmodules(
                    linear_qkv=TEColumnParallelLinear,
                    core_attention=TEDotProductAttention,
                    linear_proj=TERowParallelLinear,
                    q_layernorm=Olmo3QueryNorm,
                    k_layernorm=Olmo3KeyNorm,
                ),
            ),
            self_attn_bda=get_bias_dropout_add,
            post_self_attn_layernorm=TENorm,
            mlp=partial(
                MLP.as_mlp_submodule,
                submodules=MLPSubmodules(linear_fc1=TEColumnParallelLinear, linear_fc2=TERowParallelLinear),
            ),
            mlp_bda=get_bias_dropout_add,
            post_mlp_layernorm=TENorm,
        ),
    )


class Olmo3SelfAttention(SelfAttention):
    """Picks the sliding or full-attention RoPE and its attention factor for this layer."""

    def __init__(self, config, *args, layer_number: int, **kwargs):
        super().__init__(config, *args, layer_number=layer_number, **kwargs)
        layout: Olmo3Layout = config.olmo3_layout
        self._rope_index = 0 if layout.is_sliding(layer_number) else 1
        # Replaces the config-wide YaRN factor: sliding layers rotate without scaling.
        self._yarn_concentration_factor = layout.attention_factor(layer_number)

    def forward(self, hidden_states, attention_mask, *args, rotary_pos_emb=None, **kwargs):
        if rotary_pos_emb is not None:
            rotary_pos_emb = rotary_pos_emb[self._rope_index]
        return super().forward(hidden_states, attention_mask, *args, rotary_pos_emb=rotary_pos_emb, **kwargs)


class Olmo3RotaryEmbedding(RotaryEmbedding):
    """Stacked [sliding, full] rotary embeddings, shape ``[2, seq, 1, 1, head_dim]``."""

    def __init__(self, *, layout: Olmo3Layout, kv_channels: int, use_cpu_initialization: bool, **kwargs):
        super().__init__(
            kv_channels=kv_channels, rotary_percent=1.0, rotary_base=layout.full_rope_theta,
            use_cpu_initialization=use_cpu_initialization, **kwargs,
        )
        if layout.full_yarn is not None:
            self.inv_freq = yarn_inv_freq(
                kv_channels, layout.full_rope_theta, layout.full_yarn, device=self.inv_freq.device
            )
        self.rope_sliding = RotaryEmbedding(
            kv_channels=kv_channels, rotary_percent=1.0, rotary_base=layout.sliding_rope_theta,
            use_cpu_initialization=use_cpu_initialization, **kwargs,
        )

    def forward(self, max_seq_len: int, offset: int = 0, packed_seq: bool = False, cp_group=None) -> torch.Tensor:
        full = super().forward(max_seq_len, offset, packed_seq, cp_group)
        sliding = self.rope_sliding.forward(max_seq_len, offset, packed_seq, cp_group)
        return torch.stack([sliding, full], dim=0)
