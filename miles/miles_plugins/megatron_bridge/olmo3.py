"""Megatron-Bridge support for Olmo-3 (``Olmo3ForCausalLM``, e.g. allenai/Olmo-3-7B-Instruct).

Megatron-Bridge ships no Olmo2/Olmo3 bridge. Importing this module registers one, so
``AutoBridge`` builds the Megatron model, loads HF weights and exports them back (HF
saves and SGLang weight sync) without changes to the installed package. The layer
modules live in :mod:`miles_plugins.models.olmo3.model`.
"""

from dataclasses import dataclass, field

from megatron.bridge.models.conversion.mapping_registry import MegatronMappingRegistry
from megatron.bridge.models.conversion.model_bridge import MegatronModelBridge
from megatron.bridge.models.conversion.param_mapping import (
    AutoMapping,
    ColumnParallelMapping,
    GatedMLPMapping,
    QKVMapping,
)
from megatron.bridge.models.gpt_provider import GPTModelProvider
from megatron.core.models.gpt.gpt_model import GPTModel
from transformers import Olmo3ForCausalLM

from miles_plugins.models.olmo3.config import Olmo3Layout, olmo3_layout
from miles_plugins.models.olmo3.model import Olmo3RotaryEmbedding, olmo3_layer_spec

# Megatron name -> HF name for the one-to-one tensors.
_DIRECT_MAPPINGS = {
    "embedding.word_embeddings.weight": "model.embed_tokens.weight",
    "output_layer.weight": "lm_head.weight",
    "decoder.final_layernorm.weight": "model.norm.weight",
    "decoder.layers.*.self_attention.linear_proj.weight": "model.layers.*.self_attn.o_proj.weight",
    "decoder.layers.*.post_self_attn_layernorm.weight": "model.layers.*.post_attention_layernorm.weight",
    "decoder.layers.*.mlp.linear_fc2.weight": "model.layers.*.mlp.down_proj.weight",
    "decoder.layers.*.post_mlp_layernorm.weight": "model.layers.*.post_feedforward_layernorm.weight",
}
# The full-width QK norm weights are TP-sharded along their only dim with the heads.
_QK_NORM_MAPPINGS = {
    "decoder.layers.*.self_attention.q_layernorm.weight": "model.layers.*.self_attn.q_norm.weight",
    "decoder.layers.*.self_attention.k_layernorm.weight": "model.layers.*.self_attn.k_norm.weight",
}


@dataclass
class Olmo3ModelProvider(GPTModelProvider):
    olmo3_layout: Olmo3Layout | None = None
    transformer_layer_spec: object = field(default_factory=lambda: olmo3_layer_spec)

    def provide(self, pre_process=None, post_process=None, vp_stage=None) -> GPTModel:
        model = super().provide(pre_process=pre_process, post_process=post_process, vp_stage=vp_stage)
        model.rotary_pos_emb = Olmo3RotaryEmbedding(
            layout=self.olmo3_layout,
            kv_channels=self.kv_channels,
            use_cpu_initialization=self.use_cpu_initialization,
            rotary_interleaved=self.rotary_interleaved,
            seq_len_interpolation_factor=self.seq_len_interpolation_factor,
        )
        return model


@MegatronModelBridge.register_bridge(
    source=Olmo3ForCausalLM, target=GPTModel, provider=Olmo3ModelProvider, model_type="olmo3"
)
class Olmo3Bridge(MegatronModelBridge):
    def provider_bridge(self, hf_pretrained) -> Olmo3ModelProvider:
        provider = super().provider_bridge(hf_pretrained)
        hf_config = hf_pretrained.config
        layout = olmo3_layout(hf_config)
        provider.olmo3_layout = layout
        provider.transformer_layer_spec = olmo3_layer_spec
        provider.normalization = "RMSNorm"
        provider.gated_linear_unit = True
        provider.add_bias_linear = False
        provider.qk_layernorm = True
        provider.hidden_dropout = 0.0
        provider.kv_channels = getattr(hf_config, "head_dim", None) or (
            hf_config.hidden_size // hf_config.num_attention_heads
        )
        # Olmo3RotaryEmbedding replaces GPTModel's rotary embedding with the (sliding, full) pair.
        provider.position_embedding_type = "rope"
        provider.rotary_base = layout.full_rope_theta
        has_sliding_layers = any(layout.megatron_window_pattern)
        provider.window_size = layout.megatron_window_size if has_sliding_layers else None
        provider.window_attn_skip_freq = layout.megatron_window_pattern if has_sliding_layers else None
        _set_yarn_fields(provider, layout)
        return provider

    @classmethod
    def megatron_to_hf_config(cls, provider) -> dict:
        hf_config = super().megatron_to_hf_config(provider)
        layout = provider.olmo3_layout
        hf_config["layer_types"] = list(layout.layer_types)
        hf_config["sliding_window"] = layout.sliding_window
        if layout.full_yarn is not None:
            hf_config["rope_scaling"]["attention_factor"] = layout.full_yarn.attention_factor
        return hf_config

    def mapping_registry(self) -> MegatronMappingRegistry:
        return MegatronMappingRegistry(
            *(AutoMapping(megatron_param=m, hf_param=h) for m, h in _DIRECT_MAPPINGS.items()),
            *(ColumnParallelMapping(megatron_param=m, hf_param=h) for m, h in _QK_NORM_MAPPINGS.items()),
            QKVMapping(
                megatron_param="decoder.layers.*.self_attention.linear_qkv.weight",
                q="model.layers.*.self_attn.q_proj.weight",
                k="model.layers.*.self_attn.k_proj.weight",
                v="model.layers.*.self_attn.v_proj.weight",
            ),
            GatedMLPMapping(
                megatron_param="decoder.layers.*.mlp.linear_fc1.weight",
                gate="model.layers.*.mlp.gate_proj.weight",
                up="model.layers.*.mlp.up_proj.weight",
            ),
        )


def _set_yarn_fields(provider, layout: Olmo3Layout) -> None:
    """Describe the full-attention YaRN on the provider (exported HF config only).

    Olmo3SelfAttention applies the attention factor per layer, so these fields never
    scale the sliding layers; the base bridge's flat-config guess is overwritten here.
    """
    yarn = layout.full_yarn
    provider.yarn_rotary_scaling_factor = None if yarn is None else yarn.factor
    provider.yarn_original_max_position_embeddings = None if yarn is None else yarn.original_max_position_embeddings
    provider.yarn_beta_fast = None if yarn is None else yarn.beta_fast
    provider.yarn_beta_slow = None if yarn is None else yarn.beta_slow
    provider.yarn_mscale = None
    provider.yarn_mscale_all_dim = None
    provider.yarn_correction_range_round_to_int = None if yarn is None else yarn.truncate
