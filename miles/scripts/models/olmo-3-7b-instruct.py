def model_args() -> str:
    # allenai/Olmo-3-7B-Instruct (Olmo3ForCausalLM). Bridge mode builds the model from the HF
    # config through miles_plugins.megatron_bridge.olmo3 (post-norm blocks, full-width QK norm,
    # 3:1 sliding/full attention, YaRN on full-attention layers only); these flags carry the
    # dimensions checked against that config. Megatron's own spec cannot express this model,
    # so it requires --megatron-to-hf-mode bridge.
    return (
        "--swiglu "
        "--disable-bias-linear "
        "--num-layers 32 "
        "--hidden-size 4096 "
        "--ffn-hidden-size 11008 "
        "--num-attention-heads 32 "
        "--group-query-attention "
        "--num-query-groups 32 "
        "--kv-channels 128 "
        "--normalization RMSNorm "
        "--norm-epsilon 1e-06 "
        "--position-embedding-type rope "
        # base of both RoPE variants; YaRN (factor 8 over 8192) comes from the HF config
        "--rotary-base 500000 "
        "--vocab-size 100278 "
        # matches the bridge's choice: the largest power of two up to 128 dividing the vocabulary
        "--make-vocab-size-divisible-by 2 "
        "--max-position-embeddings 65536 "
        "--untie-embeddings-and-output-weights "
    )
