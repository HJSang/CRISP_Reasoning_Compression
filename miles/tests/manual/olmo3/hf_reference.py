"""HF Olmo-3 reference forward with plain RoPE on the sliding layers (shared by the manual checks)."""

import torch

from miles_plugins.models.olmo3.config import olmo3_layout


def hf_reference_logits(model, input_ids: torch.Tensor) -> torch.Tensor:
    """HF logits with plain RoPE on the sliding layers.

    transformers 5.12 applies the full-attention YaRN to every Olmo-3 layer. Versions that keep
    per-layer-type RoPE (4.57, >= 5.13) need no patch; otherwise the sliding layers' position
    embeddings are replaced by plain RoPE at the same base.
    """
    rotary = model.model.rotary_emb if hasattr(model.model, "rotary_emb") else None
    if rotary is None or hasattr(rotary, "layer_types"):
        return model(input_ids=input_ids).logits.float()
    layout = olmo3_layout(model.config)
    head_dim = model.config.hidden_size // model.config.num_attention_heads
    inv_freq = 1.0 / layout.sliding_rope_theta ** (
        torch.arange(0, head_dim, 2, dtype=torch.float32, device=input_ids.device) / head_dim
    )
    freqs = torch.outer(torch.arange(input_ids.shape[1], device=input_ids.device, dtype=torch.float32), inv_freq)
    emb = torch.cat((freqs, freqs), dim=-1)[None]
    dtype = model.dtype
    plain = (emb.cos().to(dtype), emb.sin().to(dtype))

    def use_plain_rope(_module, args, kwargs):
        return args, kwargs | {"position_embeddings": plain}

    handles = [
        layer.self_attn.register_forward_pre_hook(use_plain_rope, with_kwargs=True)
        for i, layer in enumerate(model.model.layers)
        if layout.layer_types[i] == "sliding_attention"
    ]
    try:
        return model(input_ids=input_ids).logits.float()
    finally:
        for handle in handles:
            handle.remove()
