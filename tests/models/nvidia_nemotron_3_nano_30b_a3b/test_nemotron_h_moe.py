# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""NemotronH's non-gated relu2 experts on the unquantized GMM MoE path.

Covers `adapter/moe.py`.

Each test installs its patch over a monkeypatched original, so the shared
objects are restored afterwards.
"""

import dataclasses
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import torch
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.megablox import gmm_v2 as gmm_v2_module
from vllm_torchtpu.kernels.megablox.gmm_v2 import apply_act_fn
from vllm_torchtpu.layers.adapter import fused_moe as fused_moe_module
from vllm_torchtpu.layers.adapter.quantization.unquantized import (
    VllmUnquantizedFusedMoEMethod,
)
from vllm_torchtpu.layers.core import fused_moe_gmm
from vllm_torchtpu.layers.core.fused_moe_gmm import (
    fused_moe_func,
    moe_gmm,
    prepare_routed_gmm_inputs,
)
from vllm_torchtpu.models.nvidia_nemotron_3_nano_30b_a3b.adapter import moe
from vllm_torchtpu.models.nvidia_nemotron_3_nano_30b_a3b.kernels import (
    ragged_gather_reduce_v2 as rgr_v2,
)


def _require_tpu() -> None:
    try:
        backend = jax.default_backend()
    except Exception as exc:
        pytest.fail(f"JAX TPU backend failed to initialize: {exc}")
    if backend != "tpu":
        pytest.fail(f"Expected JAX TPU backend, got {backend}.")


def _moe_config(activation):
    from vllm.model_executor.layers.fused_moe.config import (
        FusedMoEConfig,
        FusedMoEParallelConfig,
        RoutingMethodType,
    )

    parallel = FusedMoEParallelConfig(
        tp_size=1,
        pcp_size=1,
        dp_size=1,
        ep_size=1,
        tp_rank=0,
        pcp_rank=0,
        dp_rank=0,
        ep_rank=0,
        sp_size=1,
        use_ep=False,
        all2all_backend="allgather_reducescatter",
        enable_eplb=False,
    )
    return FusedMoEConfig(
        num_experts=2,
        experts_per_token=1,
        hidden_dim=256,
        intermediate_size=128,
        num_local_experts=2,
        num_logical_experts=2,
        activation=activation,
        device=torch.device("cpu"),
        routing_method=RoutingMethodType.Renormalize,
        moe_parallel_config=parallel,
        in_dtype=torch.bfloat16,
    )


def test_fused_moe_non_gated_activation(monkeypatch):
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    from vllm.model_executor.layers.fused_moe.config import FusedMoEConfig

    monkeypatch.setattr(FusedMoEConfig, "__post_init__", FusedMoEConfig.__post_init__)
    monkeypatch.setattr(FusedMoEConfig, "_tpu_non_gated_patch", False, raising=False)
    # Another test may have run the patch already, so vLLM's own refusal of
    # the unpatched config is not asserted here.
    moe.patch_fused_moe_non_gated_activation()

    config = _moe_config(MoEActivation.RELU2_NO_MUL)
    assert config.activation is MoEActivation.RELU2_NO_MUL
    assert not config.is_act_and_mul
    assert _moe_config(MoEActivation.SILU).is_act_and_mul
    with pytest.raises(NotImplementedError, match="not supported on TPU"):
        _moe_config(MoEActivation.SILU_NO_MUL)

    quantized = SimpleNamespace(model_config=SimpleNamespace(quantization="fp8"))
    monkeypatch.setattr(
        "vllm.config.get_current_vllm_config_or_none", lambda: quantized
    )
    with pytest.raises(NotImplementedError, match="unquantized TPU MoE path"):
        _moe_config(MoEActivation.RELU2_NO_MUL)


def _unquantized_method(is_act_and_mul: bool) -> VllmUnquantizedFusedMoEMethod:
    method = VllmUnquantizedFusedMoEMethod.__new__(VllmUnquantizedFusedMoEMethod)
    method._tpu_activation_str = "silu" if is_act_and_mul else "relu2_no_mul"
    method._skip_padded_tokens = False
    method.moe = SimpleNamespace(has_bias=False, is_act_and_mul=is_act_and_mul)
    return method


def test_gated_w13_keeps_the_shared_method(monkeypatch):
    calls = []
    monkeypatch.setattr(
        VllmUnquantizedFusedMoEMethod,
        "process_weights_after_loading",
        lambda self, layer: calls.append(layer),
    )
    moe.patch_unquantized_non_gated_w13()

    layer = object()
    _unquantized_method(is_act_and_mul=True).process_weights_after_loading(layer)
    assert calls == [layer]


def test_process_weights_after_loading_pads_non_gated_w13_as_one_half(monkeypatch):
    """A non-gated w13 is the up projection alone: its intermediate pads to a
    multiple of 128 once, and w2 pads the same rows."""
    monkeypatch.setattr(fused_moe_module, "_fused_moe_kernel_cache", {})

    class _Experts(SimpleNamespace):
        pass

    monkeypatch.setattr(moe, "RoutedExperts", _Experts)
    monkeypatch.setattr(
        moe.moe_routing, "register_experts_start_buffer", lambda *a, **k: None
    )
    monkeypatch.setattr(
        VllmUnquantizedFusedMoEMethod,
        "process_weights_after_loading",
        VllmUnquantizedFusedMoEMethod.process_weights_after_loading,
    )
    moe.patch_unquantized_non_gated_w13()
    method = _unquantized_method(is_act_and_mul=False)
    method._set_tpu_activation = lambda layer: "relu2_no_mul"
    experts, inter, hidden = 2, 100, 256
    w13 = torch.randn(experts, inter, hidden).to(torch.bfloat16)
    w2 = torch.randn(experts, hidden, inter).to(torch.bfloat16)
    layer = _Experts(
        w13_weight=torch.nn.Parameter(w13.clone(), requires_grad=False),
        w2_weight=torch.nn.Parameter(w2.clone(), requires_grad=False),
        moe_config=SimpleNamespace(
            experts_per_token=2,
            has_bias=False,
            is_sequence_parallel=False,
            moe_parallel_config=SimpleNamespace(use_ep=False),
        ),
    )
    method.process_weights_after_loading(layer)

    assert layer.w13_weight.shape == (experts, hidden, 128)
    assert layer.w2_weight.shape == (experts, 128, hidden)
    torch.testing.assert_close(layer.w13_weight[..., :inter], w13.transpose(1, 2))
    torch.testing.assert_close(layer.w2_weight[:, :inter], w2.transpose(1, 2))
    assert not layer.w13_weight[..., inter:].any()
    assert not layer.w2_weight[:, inter:].any()


def _grouped_matmul(lhs, rhs, group_sizes):
    """Dense stand-in for gmm_v2: rows of group g times rhs[g]."""
    group_ids = jnp.repeat(
        jnp.arange(rhs.shape[0]), group_sizes, total_repeat_length=lhs.shape[0]
    )
    return jnp.einsum(
        "mk,mkn->mn", lhs.astype(jnp.float32), rhs[group_ids].astype(jnp.float32)
    ).astype(lhs.dtype)


def _reference_non_gated_moe(hidden_states, w1, w2, topk_weights, topk_ids):
    """Per-token float32 MoE with non-gated relu2 experts: down(relu(up x)^2)."""
    x = hidden_states.astype(jnp.float32)
    up = jnp.einsum("th,tkhi->tki", x, w1[topk_ids].astype(jnp.float32))
    act = jnp.square(jax.nn.relu(up))
    down = jnp.einsum("tki,tkih->tkh", act, w2[topk_ids].astype(jnp.float32))
    return jnp.einsum("tk,tkh->th", topk_weights.astype(jnp.float32), down)


def _tpu7x_info():
    return pltpu.get_tpu_info_for_chip(pltpu.ChipVersion.TPU_7X, 1)


def _v5e_info():
    return pltpu.get_tpu_info_for_chip(pltpu.ChipVersion.TPU_V5E, 1)


@pytest.mark.parametrize(
    ("tpu_info", "hidden", "rows", "width"),
    [
        (_tpu7x_info, 2688, 6 * 8192, 2816),
        (_tpu7x_info, 2048, 6 * 8192, 2048),
        (_tpu7x_info, 2688, 6 * 32, 2816),
        (_v5e_info, 2688, 6 * 8192, 2688),
    ],
    ids=["padded", "aligned", "decode_batch", "no_sparse_core"],
)
def test_unpadded_input_width_is_a_width_the_combine_takes_as_is(
    monkeypatch, tpu_info, hidden, rows, width
):
    monkeypatch.setattr(rgr_v2.pltpu, "get_tpu_info", tpu_info)

    assert rgr_v2.unpadded_input_width(hidden, rows, jnp.bfloat16) == width


@pytest.mark.parametrize(
    ("size_m", "size_k", "size_n", "bucket_rows"),
    [
        (6 * 8192, 2688, 1920, (128, 256, 384, 448, 512)),
        (6 * 8192, 1920, 2688, (128, 256, 384, 448, 512)),
        (6 * 64, 2688, 1920, None),
        (6 * 16, 2688, 1920, None),
    ],
    ids=["mixed_up", "mixed_down", "three_buckets", "one_bucket"],
)
def test_routed_gmm_tiling_adds_a_448_row_bucket(
    monkeypatch, size_m, size_k, size_n, bucket_rows
):
    monkeypatch.setattr(gmm_v2_module.pltpu, "get_tpu_info", _tpu7x_info)
    dims = gmm_v2_module.Dimensions(
        size_m=size_m,
        size_k=size_k,
        size_n=size_n,
        size_group=16,
        size_lhs_group=16,
        size_lhs_sublane=16,
    )
    cfgs = gmm_v2_module.InputConfigs(None, size_k, jnp.bfloat16)
    vmem = int(_tpu7x_info().vmem_capacity_bytes * 0.9)
    stock = gmm_v2_module.calculate_tiling(dims, cfgs, cfgs, vmem)

    tiles = moe.routed_gmm_tiling(dims, cfgs, cfgs, vmem)

    assert tiles.bucket_rows == bucket_rows
    assert dataclasses.replace(tiles, bucket_rows=None) == stock


def test_patch_gmm_row_buckets_tiles_every_routed_gemm(monkeypatch):
    calls = []

    def fake_gmm(*args, **kwargs):
        calls.append(kwargs.get("tile_info"))

    monkeypatch.setattr(fused_moe_gmm, "gmm_wrapper", fake_gmm)
    monkeypatch.setattr(
        fused_moe_gmm, "ragged_gather_reduce", rgr_v2.ragged_gather_reduce_v2
    )
    # patch.py's order: the combine-width wrapper first, then the row buckets.
    moe.patch_gmm_combine_width()
    moe.patch_gmm_row_buckets()
    moe.patch_gmm_combine_width()  # repeat calls install nothing more
    moe.patch_gmm_row_buckets()
    lhs = jnp.zeros((8, 256), jnp.bfloat16)
    fused_moe_gmm.gmm_wrapper(lhs, lhs, fuse_act="relu2_no_mul")
    fused_moe_gmm.gmm_wrapper(lhs, lhs, fuse_act="relu2_no_mul", tile_info="mine")

    assert calls == [moe.routed_gmm_tiling, "mine"]


@pytest.mark.parametrize("use_ep", [False, True])
def test_moe_gmm_down_projection_writes_the_combine_width(monkeypatch, use_ep):
    """With the combine copy installed, the down projection is allocated at the
    combine's width and its extra columns, never written (NaN here), stay out of
    the result once fused_moe_func's slice to hidden drops them. The activation
    reaches gmm_v2, which fuses it."""
    num_tokens, hidden, inter, experts, topk = 6, 2688, 8, 4, 2
    key = jax.random.key(3)
    k_x, k_w1, k_w2, k_ids = jax.random.split(key, 4)
    hidden_states = jax.random.normal(k_x, (num_tokens, hidden), jnp.float32)
    w1 = jax.random.normal(k_w1, (experts, hidden, inter), jnp.float32) / 50
    w2 = jax.random.normal(k_w2, (experts, inter, hidden), jnp.float32) / 4
    topk_ids = jax.random.permutation(k_ids, experts)[:topk][None, :].repeat(
        num_tokens, axis=0
    )
    topk_weights = jnp.full((num_tokens, topk), 0.5, jnp.float32)

    calls = []

    def fake_gmm(lhs, rhs, _scale, _bias, group_sizes, _offset, **kwargs):
        calls.append((kwargs.get("fuse_act"), kwargs.get("padded_out_size_n")))
        out = _grouped_matmul(lhs, rhs, group_sizes)
        out = apply_act_fn(out, kwargs.get("fuse_act"))
        width = kwargs.get("padded_out_size_n") or out.shape[-1]
        return jnp.pad(
            out, ((0, 0), (0, width - out.shape[-1])), constant_values=jnp.nan
        )

    monkeypatch.setattr(fused_moe_gmm, "gmm_wrapper", fake_gmm)
    monkeypatch.setattr(
        fused_moe_gmm, "ragged_gather_reduce", rgr_v2.ragged_gather_reduce_v2
    )
    monkeypatch.setattr(rgr_v2.pltpu, "get_tpu_info", _tpu7x_info)
    moe.patch_gmm_combine_width()
    # The EP case runs the one-hot combine (every routed row under the
    # threshold), the other the plain gather: both read the padded rows.
    threshold = num_tokens * topk if use_ep else 0
    x, group_sizes, revert, weights_flat, valid, token_indices = (
        prepare_routed_gmm_inputs(
            hidden_states,
            topk_ids,
            topk_weights,
            local_num_experts=experts,
            topk=topk,
            use_ep=use_ep,
            use_sparse_core=use_ep,
            onehot_moe_permute_threshold=threshold,
            skip_padded_tokens=False,
        )
    )
    actual = moe_gmm(
        x,
        w1,
        None,
        None,
        w2,
        None,
        None,
        group_sizes,
        revert,
        weights_flat,
        valid,
        token_indices,
        activation="relu2_no_mul",
        num_tokens=num_tokens,
        topk=topk,
        use_ep=use_ep,
        use_sparse_core=use_ep,
        onehot_moe_permute_threshold=threshold,
    )

    assert calls == [("relu2_no_mul", None), (None, 2816)]
    assert actual.shape == (num_tokens, 2816)
    np.testing.assert_allclose(
        np.asarray(actual[:, :hidden]),
        np.asarray(
            _reference_non_gated_moe(hidden_states, w1, w2, topk_weights, topk_ids)
        ),
        rtol=1e-4,
        atol=1e-4,
    )


@pytest.mark.tpu_test
@pytest.mark.parametrize("use_ep", [False, True])
@pytest.mark.parametrize("num_tokens", [8, 300])
def test_fused_moe_non_gated_relu2_matches_reference(monkeypatch, use_ep, num_tokens):
    """Nemotron-3-Nano's experts on one EP shard: hidden 2688, intermediate 1856
    padded to 1920 with zeros, 128 experts over 8 shards (16 local), top-6."""
    _require_tpu()
    monkeypatch.setattr(fused_moe_gmm, "gmm_wrapper", fused_moe_gmm.gmm_wrapper)
    monkeypatch.setattr(
        fused_moe_gmm, "ragged_gather_reduce", fused_moe_gmm.ragged_gather_reduce
    )
    moe.patch_gmm_combine_width()
    moe.patch_ragged_gather_reduce_v2()
    hidden, inter, padded_inter, local_experts, topk = 2688, 1856, 1920, 16, 6
    global_experts = local_experts * (8 if use_ep else 1)
    key = jax.random.key(7)
    k_x, k_w1, k_w2, k_ids, k_w = jax.random.split(key, 5)
    hidden_states = (jax.random.normal(k_x, (num_tokens, hidden), jnp.float32)).astype(
        jnp.bfloat16
    )
    w1 = jax.random.normal(k_w1, (local_experts, hidden, inter), jnp.float32) / 50
    w2 = jax.random.normal(k_w2, (local_experts, inter, hidden), jnp.float32) / 30
    w1 = jnp.pad(w1, ((0, 0), (0, 0), (0, padded_inter - inter))).astype(jnp.bfloat16)
    w2 = jnp.pad(w2, ((0, 0), (0, padded_inter - inter), (0, 0))).astype(jnp.bfloat16)
    topk_ids = jax.vmap(lambda k: jax.random.permutation(k, global_experts)[:topk])(
        jax.random.split(k_ids, num_tokens)
    ).astype(jnp.int32)
    topk_weights = jax.random.uniform(k_w, (num_tokens, topk), jnp.float32)
    experts_start = jnp.array(local_experts * 3 if use_ep else 0, jnp.int32)

    actual = fused_moe_func(
        hidden_states=hidden_states,
        w1=w1,
        w2=w2,
        w1_scale=None,
        w2_scale=None,
        w1_bias=None,
        w2_bias=None,
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        experts_start=experts_start if use_ep else None,
        topk=topk,
        activation="relu2_no_mul",
        use_ep=use_ep,
    )

    local_ids = topk_ids - experts_start
    is_local = (local_ids >= 0) & (local_ids < local_experts)
    expected = _reference_non_gated_moe(
        hidden_states,
        w1,
        w2,
        jnp.where(is_local, topk_weights, 0.0),
        jnp.where(is_local, local_ids, 0),
    )
    assert actual.dtype == jnp.bfloat16
    actual_f32 = np.asarray(actual.astype(jnp.float32))
    expected_f32 = np.asarray(expected)
    cos = np.sum(actual_f32 * expected_f32) / (
        np.linalg.norm(actual_f32) * np.linalg.norm(expected_f32)
    )
    assert cos > 0.9999, cos
    # bf16 rounds the expert intermediate and the output, so bound the error by
    # the output's scale rather than elementwise near zero.
    max_err = np.max(np.abs(actual_f32 - expected_f32))
    assert max_err < 1e-2 * np.max(np.abs(expected_f32)), max_err
