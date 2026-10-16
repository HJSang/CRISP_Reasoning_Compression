def model_args() -> str:
    # Language model of google/gemma-3-4b-it. Bridge mode builds the model from a
    # text-only Gemma3ForCausalLM HF config (GeGLU, sandwich norms, 1+w RMSNorm,
    # embedding scaling, 5:1 sliding/global attention, local rope base 10000);
    # these flags carry the dimensions checked against that config.
    return (
        "--disable-bias-linear "
        "--group-query-attention "
        "--num-attention-heads 8 "
        "--num-query-groups 4 "
        "--kv-channels 256 "
        "--num-layers 34 "
        "--hidden-size 2560 "
        "--ffn-hidden-size 10240 "
        "--normalization RMSNorm "
        "--norm-epsilon 1e-06 "
        "--position-embedding-type rope "
        # global (full-attention) base; the sliding layers' local base comes from the HF config
        "--rotary-base 1000000 "
        "--vocab-size 262208 "
        # matches the bridge's choice: the largest power of two up to 128 dividing the vocabulary
        "--make-vocab-size-divisible-by 64 "
        "--max-position-embeddings 131072 "
        # tied embeddings: do not pass --untie-embeddings-and-output-weights
    )
