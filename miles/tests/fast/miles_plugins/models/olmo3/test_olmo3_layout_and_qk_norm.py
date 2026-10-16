"""Olmo-3 attention layout, YaRN frequencies and the TP-split full-width QK norm (CPU)."""

import copy
from functools import partial
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
from tests.ci.ci_register import register_cpu_ci
from tests.fast.dist_utils import init_gloo, run_multiprocess
from tests.fast.fixtures.olmo3_fixtures import OLMO3_7B

from miles_plugins.models.olmo3.config import YarnParams, olmo3_layout, yarn_inv_freq
from miles_plugins.models.olmo3.qk_norm import full_width_rms_norm

register_cpu_ci(est_time=20, suite="stage-a-cpu", labels=[])

transformers = pytest.importorskip("transformers")

EXPECTED_YARN = YarnParams(
    factor=8.0, original_max_position_embeddings=8192, beta_fast=32.0, beta_slow=1.0,
    attention_factor=1.2079441541679836,
)


def _config_layouts():
    """The three layouts a loaded config can take across transformers versions."""
    legacy = SimpleNamespace(**copy.deepcopy(OLMO3_7B))
    flat = SimpleNamespace(**copy.deepcopy(OLMO3_7B), rope_parameters={**OLMO3_7B["rope_scaling"], "rope_theta": 500000})
    nested = SimpleNamespace(**copy.deepcopy(OLMO3_7B), rope_parameters={
        "sliding_attention": {"rope_type": "default", "rope_theta": 500000.0},
        "full_attention": {**OLMO3_7B["rope_scaling"], "rope_theta": 500000.0},
    })
    return {"transformers-4": legacy, "flat-rope-parameters": flat, "per-layer-type": nested,
            "installed": transformers.Olmo3Config.from_dict(copy.deepcopy(OLMO3_7B))}


@pytest.mark.parametrize("name", list(_config_layouts()))
def test_layout_is_the_same_for_every_config_format(name):
    layout = olmo3_layout(_config_layouts()[name])
    assert layout.sliding_rope_theta == layout.full_rope_theta == 500000.0
    assert layout.full_yarn == EXPECTED_YARN
    assert layout.megatron_window_size == (4095, 0)
    assert layout.megatron_window_pattern == [1, 1, 1, 0] * 8
    # Megatron layer numbers are 1-based: every fourth layer is full attention with the YaRN factor.
    yarn = EXPECTED_YARN.attention_factor
    assert [layout.attention_factor(n) for n in (1, 3, 4, 5, 8, 32)] == [1.0, 1.0, yarn, 1.0, yarn, yarn]


def test_missing_attention_factor_uses_the_yarn_default():
    config = SimpleNamespace(**copy.deepcopy(OLMO3_7B))
    del config.rope_scaling["attention_factor"]
    assert olmo3_layout(config).full_yarn.attention_factor == pytest.approx(EXPECTED_YARN.attention_factor)


@pytest.mark.parametrize(
    "change", [{"rope_scaling": {"rope_type": "linear", "factor": 2.0}}, {"layer_types": ["full_attention"] * 31}]
)
def test_unsupported_layouts_fail(change):
    with pytest.raises(ValueError):
        olmo3_layout(SimpleNamespace(**(copy.deepcopy(OLMO3_7B) | change)))


def test_yarn_frequencies_match_transformers():
    from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS

    config = transformers.Olmo3Config.from_dict(copy.deepcopy(OLMO3_7B))
    per_layer_type = "full_attention" in getattr(config, "rope_parameters", {})  # transformers >= 5.13
    kwargs = {"layer_type": "full_attention"} if per_layer_type else {}
    expected, factor = ROPE_INIT_FUNCTIONS["yarn"](config, "cpu", **kwargs)
    actual = yarn_inv_freq(128, 500000.0, EXPECTED_YARN)
    torch.testing.assert_close(actual, expected.float(), rtol=1e-6, atol=0)
    assert factor == pytest.approx(EXPECTED_YARN.attention_factor)


def _hf_rms_norm(x, weight, eps):
    """transformers' Olmo3RMSNorm over the last dim."""
    variance = x.float().pow(2).mean(-1, keepdim=True)
    return (weight * (x.float() * torch.rsqrt(variance + eps))).to(x.dtype)


def _inputs(heads=4, head_dim=8):
    generator = torch.Generator().manual_seed(3)
    x = torch.randn(5, 2, heads, head_dim, generator=generator, dtype=torch.float64)
    weight = torch.rand(heads * head_dim, generator=generator, dtype=torch.float64) + 0.5
    probe = torch.randn(5, 2, heads, head_dim, generator=generator, dtype=torch.float64)
    return x, weight, probe


def _reference(x, weight, probe):
    x, weight = x.clone().requires_grad_(), weight.clone().requires_grad_()
    out = _hf_rms_norm(x.flatten(-2), weight, 1e-6).view_as(x)
    (out * probe).sum().backward()
    return out.detach(), x.grad, weight.grad


def test_single_rank_matches_the_full_width_hf_norm():
    """Megatron's per-head norm would differ: the statistic spans every head."""
    x, weight, probe = _inputs()
    out = full_width_rms_norm(x, weight, eps=1e-6, full_width=x.shape[-2] * x.shape[-1])
    expected, _, _ = _reference(x, weight, probe)
    torch.testing.assert_close(out, expected)
    per_head = _hf_rms_norm(x, weight.view(x.shape[-2], x.shape[-1]), 1e-6)
    assert not torch.allclose(out, per_head)


def _tp_worker(rank, world_size, port):
    init_gloo(rank, world_size, port=port)
    try:
        x, weight, probe = _inputs()
        expected, x_grad, weight_grad = _reference(x, weight, probe)
        heads = x.shape[-2] // world_size
        local_x = x[..., rank * heads : (rank + 1) * heads, :].clone().requires_grad_()
        local_weight = weight.view(world_size, -1)[rank].clone().requires_grad_()
        out = full_width_rms_norm(local_x, local_weight, eps=1e-6, full_width=x.shape[-2] * x.shape[-1],
                                  group=dist.group.WORLD)
        (out * probe[..., rank * heads : (rank + 1) * heads, :]).sum().backward()
        close = partial(torch.testing.assert_close, rtol=1e-5, atol=1e-6)  # the norm computes in fp32
        close(out, expected[..., rank * heads : (rank + 1) * heads, :])
        # The all-reduced statistic couples ranks, so the input gradient needs the backward all-reduce.
        close(local_x.grad, x_grad[..., rank * heads : (rank + 1) * heads, :])
        close(local_weight.grad, weight_grad.view(world_size, -1)[rank])
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("world_size", [2, 4])
def test_tensor_parallel_shards_match_the_unsharded_norm_and_gradients(world_size):
    run_multiprocess(_tp_worker, world_size=world_size)
