"""scripts/models/olmo-3-7b-instruct.py agrees with the published Olmo-3-7B-Instruct config."""

import copy
from types import SimpleNamespace

import pytest
from tests.ci.ci_register import register_cpu_ci
from tests.fast.fixtures.olmo3_fixtures import OLMO3_7B

from miles.utils.external_utils.model_args_utils import load_model_args

register_cpu_ci(est_time=10, suite="stage-a-cpu", labels=[])

transformers = pytest.importorskip("transformers")


def _flags() -> dict[str, str | bool]:
    tokens = load_model_args("olmo-3-7b-instruct").split()
    flags = {}
    for i, token in enumerate(tokens):
        if token.startswith("--"):
            value = tokens[i + 1] if i + 1 < len(tokens) and not tokens[i + 1].startswith("--") else True
            flags[token[2:].replace("-", "_")] = value
    return flags


def test_model_args_pass_the_hf_validation():
    pytest.importorskip("sglang_router")
    from miles.utils.arguments import hf_validate_args

    flags = _flags()
    args = SimpleNamespace(
        hidden_size=int(flags["hidden_size"]), num_attention_heads=int(flags["num_attention_heads"]),
        num_layers=int(flags["num_layers"]), ffn_hidden_size=int(flags["ffn_hidden_size"]), moe_ffn_hidden_size=None,
        untie_embeddings_and_output_weights=flags.get("untie_embeddings_and_output_weights", False),
        layernorm_epsilon=float(flags["norm_epsilon"]), norm_epsilon=float(flags["norm_epsilon"]),
        rotary_base=int(flags["rotary_base"]), model_name=None, context_parallel_size=1,
    )
    hf_validate_args(args, transformers.Olmo3Config.from_dict(copy.deepcopy(OLMO3_7B)))


def test_remaining_dimensions_and_vocab_padding_match_the_bridge():
    flags = _flags()
    assert int(flags["num_query_groups"]) == OLMO3_7B["num_key_value_heads"]
    assert int(flags["kv_channels"]) == OLMO3_7B["hidden_size"] // OLMO3_7B["num_attention_heads"]
    assert int(flags["vocab_size"]) == OLMO3_7B["vocab_size"]
    assert int(flags["max_position_embeddings"]) == OLMO3_7B["max_position_embeddings"]
    # Megatron-Bridge pads by the largest power of two up to 128 that divides the vocabulary.
    divisor = max(d for d in (1, 2, 4, 8, 16, 32, 64, 128) if OLMO3_7B["vocab_size"] % d == 0)
    assert int(flags["make_vocab_size_divisible_by"]) == divisor
