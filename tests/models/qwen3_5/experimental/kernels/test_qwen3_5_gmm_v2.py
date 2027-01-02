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
# Copied from tests/kernels/test_gmm_v2.py at main f65982e8d with the Qwen3.8-2.4T
# decode tests; runs against models/qwen3_5/experimental/kernels/gmm_v2.py.
"""Tests for gmm_v2.

Most helper logic in this file is copied from
../tpu-inference/tests/kernels/gmm_test.py and adapted to this repo's pytest
test runner.
"""

import collections
import functools
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import torch
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from jax.sharding import AbstractDevice, AbstractMesh, use_abstract_mesh
from vllm.config import DeviceConfig, VllmConfig, set_current_vllm_config
from vllm.model_executor.layers.activation import SwigluStepAndMul

from vllm_torchtpu.models.qwen3_5.experimental.kernels.gmm_v2 import (
    Dimensions,
    InputConfigs,
    ScatterStage,
    TileSizes,
    apply_act_fn,
    calculate_tiling,
    default_mlp_parts,
    generate_block_specs,
    get_scope_name,
    gmm_v2,
    gmm_v2_mlp,
    interleave_lane,
    make_gmm_configs,
    make_mlp_configs,
    mlp_unsupported_reason,
    mlp_vmem_bytes,
    scatter_smem_table_bytes,
    silu_and_mul_bf16,
    situ_and_mul,
)

_GroupConfig = collections.namedtuple(
    "_GroupConfig", ["num_groups", "group_offset", "num_local_groups"]
)


def _require_tpu() -> None:
    try:
        backend = jax.default_backend()
    except Exception as exc:
        pytest.fail(f"JAX TPU backend failed to initialize: {exc}")
    if backend != "tpu":
        pytest.fail(f"Expected JAX TPU backend, got {backend}.")


def _assert_allclose(actual, expected, atol=1e-5, rtol=1e-5) -> None:
    np.testing.assert_allclose(
        np.asarray(actual), np.asarray(expected), atol=atol, rtol=rtol
    )


@pytest.mark.parametrize("linear_beta", [None, 25.0])
def test_situ_and_mul(linear_beta):
    gate = jnp.asarray([-3.0, 0.5, 7.0])
    up = jnp.asarray([-30.0, 2.0, 40.0])
    expected_gate = 4.0 * jnp.tanh(gate / 4.0) * jax.nn.sigmoid(gate)
    expected_up = (
        up if linear_beta is None else linear_beta * jnp.tanh(up / linear_beta)
    )

    _assert_allclose(
        situ_and_mul(gate, up, 4.0, linear_beta), expected_gate * expected_up
    )


@pytest.mark.parametrize("linear_beta", ["none", "25.0"])
def test_apply_act_fn_dispatches_situ(monkeypatch, linear_beta):
    monkeypatch.setattr(
        "vllm_torchtpu.models.qwen3_5.experimental.kernels.gmm_v2.pltpu.get_tpu_info",
        lambda: SimpleNamespace(num_lanes=1),
    )
    gate = jnp.asarray([-3.0, 0.5, 7.0])
    up = jnp.asarray([-30.0, 2.0, 40.0])
    expected = situ_and_mul(
        gate,
        up,
        beta=4.0,
        linear_beta=None if linear_beta == "none" else float(linear_beta),
    )

    actual = apply_act_fn(interleave_lane(gate, up), f"situ:4.0:{linear_beta}")
    _assert_allclose(actual, expected)


@pytest.fixture
def swiglustep():
    with set_current_vllm_config(VllmConfig(device_config=DeviceConfig("cpu"))):
        yield SwigluStepAndMul


@pytest.mark.parametrize("limit", [4.0, 5.0, 7.0, 10.0])
def test_apply_act_fn_swiglustep_matches_vllm(monkeypatch, limit, swiglustep):
    monkeypatch.setattr(
        "vllm_torchtpu.models.qwen3_5.experimental.kernels.gmm_v2.pltpu.get_tpu_info",
        lambda: SimpleNamespace(num_lanes=1),
    )
    gate = torch.tensor([-20.0, -1.0, 0.0, limit, limit + 1, 20.0])
    up = torch.tensor([-20.0, -limit, 2.0, limit, 20.0, -20.0])
    expected = swiglustep(limit).forward_native(torch.cat((gate, up)))
    actual = apply_act_fn(
        interleave_lane(jnp.asarray(gate.numpy()), jnp.asarray(up.numpy())),
        f"swiglustep:{limit}",
    )
    _assert_allclose(actual, expected.numpy())


def test_apply_act_fn_silu_bf16_rounds_intermediates_to_bfloat16(monkeypatch):
    monkeypatch.setattr(
        "vllm_torchtpu.models.qwen3_5.experimental.kernels.gmm_v2.pltpu.get_tpu_info",
        lambda: SimpleNamespace(num_lanes=1),
    )
    gate = jnp.asarray([-3.86777902], dtype=jnp.float32)
    up = jnp.asarray([2.9283731], dtype=jnp.float32)
    interleaved = interleave_lane(gate, up)

    actual = apply_act_fn(interleaved, "silu_bf16")

    # bf16(bf16(silu(bf16(gate))) * bf16(up)). Dropping any one of the three
    # intermediate casts changes the value (checked below), so the test fails
    # if the kernel skips one.
    expected = np.asarray([-0.2294921875], dtype=np.float32)
    assert actual.dtype == jnp.float32
    np.testing.assert_array_equal(np.asarray(actual), expected)
    np.testing.assert_array_equal(
        np.asarray(silu_and_mul_bf16(gate, up).astype(jnp.float32)), expected
    )
    bf16, f32 = jnp.bfloat16, jnp.float32
    silu_of_bf16_gate = jax.nn.silu(gate.astype(bf16).astype(f32))
    without_one_cast = {
        "gate": jax.nn.silu(gate).astype(bf16) * up.astype(bf16),
        "up": silu_of_bf16_gate.astype(bf16).astype(f32) * up,
        "silu": silu_of_bf16_gate * up.astype(bf16).astype(f32),
        "all": jax.nn.silu(gate) * up,
    }
    for name, value in without_one_cast.items():
        value = np.asarray(value.astype(bf16).astype(f32))
        assert not np.array_equal(value, expected), name


def get_group_sizes(batch_size: int, num_groups: int) -> jax.Array:
    distribution = jax.random.uniform(
        jax.random.key(0), (num_groups - 1,), dtype=jnp.float32
    )
    distribution = distribution / jnp.sum(distribution)
    group_sizes = jnp.floor(distribution * batch_size).astype(jnp.int32)
    return jnp.append(group_sizes, batch_size - jnp.sum(group_sizes))


def quantize_tensor(
    x: jax.Array, dtype: jnp.dtype, axis: int = -1, block_size: int = 256
):
    if jnp.issubdtype(dtype, jnp.integer):
        dtype_info = jnp.iinfo(dtype)
        max_val = int(dtype_info.max)
        min_val = int(dtype_info.min)
    else:
        dtype_info = jnp.finfo(dtype)
        max_val = float(dtype_info.max)
        min_val = float(dtype_info.min)

    orig_shape = x.shape
    blocked_shape = orig_shape[:axis] + (-1, block_size) + orig_shape[axis + 1 :]
    x_blocked = x.reshape(blocked_shape)

    x_blocked_abs_max = jnp.max(jnp.abs(x_blocked), axis=axis + 1, keepdims=True)
    scale = x_blocked_abs_max / max_val
    x_blocked_q = jnp.clip(x_blocked / scale, min_val, max_val).astype(dtype)

    x_q = x_blocked_q.reshape(orig_shape)
    x_q = jnp.nan_to_num(x_q)
    scale = scale.squeeze(axis=axis + 1).astype(jnp.float32)
    return x_q, scale


def reference_gmm(
    lhs: jax.Array,
    rhs: jax.Array,
    group_sizes: jax.Array,
    rhs_scale: jax.Array | None = None,
    rhs_bias: jax.Array | None = None,
    group_offset: jax.Array | None = None,
):
    num_tokens = lhs.shape[0]
    num_groups, in_size, out_size = rhs.shape
    assert lhs.shape[1] == in_size

    if group_offset is None:
        group_offset = jnp.array([0], dtype=jnp.int32)
    elif jnp.isscalar(group_offset):
        group_offset = group_offset[None]

    num_blocks = rhs_scale.shape[1] if rhs_scale is not None else 1
    block_size = in_size // num_blocks

    start = 0
    gmm_out = []
    for global_group in range(group_sizes.size):
        group_size = group_sizes[global_group]

        group = global_group - group_offset[0]
        end = min(start + group_size, num_tokens)
        group_size = end - start
        if 0 <= group < num_groups:
            lhs_slice = lhs[start:end]
            rhs_slice = rhs[group]

            out = 0
            for block in range(num_blocks):
                block_start = block * block_size
                block_end = block_start + block_size
                lhs_block = lhs_slice[:, block_start:block_end].astype(jnp.float32)
                rhs_block = rhs_slice[block_start:block_end, :].astype(jnp.float32)

                acc = jnp.einsum("bd,dh->bh", lhs_block, rhs_block)
                if rhs_scale is not None:
                    acc *= rhs_scale[group][block]
                out += acc
            if rhs_bias is not None:
                out = out + rhs_bias[group]
        else:
            out = jnp.zeros((group_size, out_size), dtype=lhs.dtype)

        gmm_out.append(out.astype(lhs.dtype))
        start = end

    return jnp.concat(gmm_out, axis=0)


@pytest.mark.tpu_test
@pytest.mark.parametrize("limit", [4.0, 10.0])
@pytest.mark.parametrize("weight_dtype", [jnp.bfloat16, jnp.float8_e4m3fn])
def test_gmm_swiglustep_matches_vllm(limit, weight_dtype, swiglustep):
    _require_tpu()
    lhs = jnp.eye(128, 512, dtype=jnp.bfloat16)
    gate = np.resize(np.array([-20, -1, 0, limit, limit + 1, 20]), (512, 256))
    up = np.resize(np.array([-20, -limit, 2, limit, 20]), (512, 256))
    weights = np.stack([np.concatenate((gate, up), axis=-1)] * 2)
    rhs = jnp.asarray(weights, dtype=weight_dtype)
    scales = (
        jnp.ones((2, 4, 1, 512), jnp.float32)
        if weight_dtype == jnp.float8_e4m3fn
        else None
    )
    actual = gmm_v2(
        lhs,
        rhs,
        jnp.array([64, 64], jnp.int32),
        rhs_scale=scales,
        maybe_quantize_lhs=False,
        fuse_act=f"swiglustep:{limit}",
    )
    projections = torch.from_numpy(weights[0, :128].astype(np.float32))
    expected = swiglustep(limit).forward_native(projections)
    expected = expected.to(torch.bfloat16).float().numpy()
    assert actual.shape == (128, 256)
    _assert_allclose(actual.astype(jnp.float32), expected, atol=0.01, rtol=0.01)


@pytest.mark.tpu_test
@pytest.mark.parametrize("has_bias", [True, False])
@pytest.mark.parametrize("group_offset", [0, 2])
def test_gmm_matches_reference(has_bias, group_offset):
    _require_tpu()

    batch_size = 128
    in_size = 512
    out_size = 512
    num_groups = 16
    num_local_groups = num_groups - group_offset
    key = jax.random.key(0)

    lhs = jax.random.normal(key, (batch_size, in_size), dtype=jnp.bfloat16)
    rhs = jax.random.normal(
        key, (num_local_groups, in_size, out_size), dtype=jnp.bfloat16
    )
    rhs_bias = None
    if has_bias:
        rhs_bias = jax.random.normal(
            key, (num_local_groups, 1, out_size), dtype=jnp.bfloat16
        )

    group_sizes = get_group_sizes(batch_size, num_groups)
    group_offset = jnp.array(group_offset, dtype=jnp.int32)

    expected = reference_gmm(
        lhs, rhs, group_sizes, rhs_bias=rhs_bias, group_offset=group_offset
    )

    actual = gmm_v2(
        lhs,
        rhs,
        group_sizes,
        rhs_bias=rhs_bias,
        group_offset=group_offset,
    )

    _assert_allclose(actual, expected)


@pytest.mark.tpu_test
@pytest.mark.parametrize("weight_dtype", [jnp.int8, jnp.float8_e4m3fn])
@pytest.mark.parametrize("block_size", [256, 512])
def test_gmm_weight_quantized_matches_reference(weight_dtype, block_size):
    _require_tpu()

    batch_size = 128
    in_size = 1024
    out_size = 512
    num_groups = 16
    group_offset = jnp.array(0, dtype=jnp.int32)
    key = jax.random.key(0)

    lhs = jax.random.uniform(key, (batch_size, in_size), jnp.bfloat16, -1, 1)
    rhs = jax.random.uniform(key, (num_groups, in_size, out_size), jnp.bfloat16, -1, 1)
    rhs_q, rhs_scale = quantize_tensor(rhs, weight_dtype, axis=1, block_size=block_size)
    rhs_scale = jnp.expand_dims(rhs_scale, axis=2)

    expected = reference_gmm(
        lhs,
        rhs_q,
        get_group_sizes(batch_size, num_groups),
        rhs_scale=rhs_scale,
        group_offset=group_offset,
    )

    actual = gmm_v2(
        lhs,
        rhs_q,
        get_group_sizes(batch_size, num_groups),
        rhs_scale=rhs_scale,
        group_offset=group_offset,
        maybe_quantize_lhs=False,
    ).astype(lhs.dtype)

    _assert_allclose(actual, expected, atol=3e-1, rtol=3e-1)


def _traced_weight_lookahead(*args, **kwargs):
    """The weight_lookahead that gmm_v2's traced kernel records in its metadata."""
    (eqn,) = [
        eqn
        for eqn in gmm_v2.trace(*args, **kwargs).jaxpr.eqns
        if "pallas" in eqn.primitive.name
    ]
    return eqn.params["metadata"]["weight_lookahead"]


@pytest.mark.tpu_test
@pytest.mark.parametrize(
    "tile_info, fuse_act",
    [
        pytest.param(None, None, id="calculated"),
        # Groups span several row tiles with K in one tile: the lookahead
        # skips the steps that keep their group's weights.
        pytest.param(
            TileSizes(tile_m=64, bucket_base=64, tile_k=1024, tile_n=512),
            None,
            id="row_tiles",
        ),
        # K split into four tiles: the weight block changes every step.
        pytest.param(
            TileSizes(tile_m=128, bucket_base=128, tile_k=256, tile_n=512),
            None,
            id="split_k",
        ),
        # Two column tiles: after the last group of the first column tile, the
        # lookahead loads the first group's weights for the second.
        pytest.param(
            TileSizes(tile_m=64, bucket_base=64, tile_k=1024, tile_n=256),
            None,
            id="split_n",
        ),
        # Gate and up weights, as the MoE gate/up projection runs: two weight
        # specs with lookahead.
        pytest.param(
            TileSizes(tile_m=64, bucket_base=64, tile_k=1024, tile_n=256),
            "silu",
            id="silu_split_n",
        ),
    ],
)
@pytest.mark.parametrize(
    "sizes, group_offset",
    [
        ([300, 0, 17, 129, 31, 35], 0),
        ([4, 6, 90, 3, 0, 140, 1, 268], 2),
        # No rows in any local group: the grid has no group steps.
        ([512, 0, 0, 0], 1),
    ],
)
def test_gmm_v2_weight_lookahead_matches_reference(
    tile_info, fuse_act, sizes, group_offset
):
    """Two weight buffers with lookahead only change when the weights are
    copied: the same bits as three buffers, and the reference's values."""
    _require_tpu()

    batch_size, in_size = 512, 1024
    # Gate and up weights side by side, so every case has 512 output columns.
    out_size = 1024 if fuse_act else 512
    num_local_groups = len(sizes) - group_offset
    key_lhs, key_rhs = jax.random.split(jax.random.key(7))
    lhs = jax.random.uniform(key_lhs, (batch_size, in_size), jnp.bfloat16, -1, 1)
    rhs = jax.random.uniform(
        key_rhs, (num_local_groups, in_size, out_size), jnp.bfloat16, -1, 1
    )
    rhs_q, rhs_scale = quantize_tensor(rhs, jnp.float8_e4m3fn, axis=1)
    rhs_scale = jnp.expand_dims(rhs_scale, axis=2)
    group_sizes = jnp.asarray(sizes, jnp.int32)
    offset = jnp.array(group_offset, dtype=jnp.int32)
    kwargs = dict(
        rhs_scale=rhs_scale,
        group_offset=offset,
        maybe_quantize_lhs=False,
        fuse_act=fuse_act,
    )
    if tile_info is not None:
        kwargs["tile_info"] = tile_info

    expected = reference_gmm(
        lhs, rhs_q, group_sizes, rhs_scale=rhs_scale, group_offset=offset
    )
    if fuse_act is not None:
        gate, up = jnp.split(expected, 2, axis=-1)
        expected = apply_act_fn(
            interleave_lane(gate, up).astype(jnp.float32), fuse_act
        ).astype(lhs.dtype)
    assert _traced_weight_lookahead(lhs, rhs_q, group_sizes, **kwargs) is False
    buffered = gmm_v2(lhs, rhs_q, group_sizes, **kwargs)
    kwargs["weight_lookahead"] = True
    assert _traced_weight_lookahead(lhs, rhs_q, group_sizes, **kwargs) is True
    actual = gmm_v2(lhs, rhs_q, group_sizes, **kwargs)

    if sum(sizes[group_offset:]):
        assert np.abs(np.asarray(expected, np.float32)).max() > 0
    _assert_allclose(
        actual.astype(jnp.float32), expected.astype(jnp.float32), atol=3e-1, rtol=3e-1
    )
    np.testing.assert_array_equal(
        np.asarray(jax.lax.bitcast_convert_type(actual, jnp.uint16)),
        np.asarray(jax.lax.bitcast_convert_type(buffered, jnp.uint16)),
    )


@pytest.mark.parametrize(
    "weight_lookahead, pipeline_mode",
    [
        (False, pl.Buffered(buffer_count=3)),
        (True, pl.Buffered(buffer_count=2, use_lookahead=True)),
    ],
)
def test_gmm_v2_weight_lookahead_selects_the_weight_buffering(
    monkeypatch, weight_lookahead, pipeline_mode
):
    _validation_tpu_info(monkeypatch)
    cfgs = make_gmm_configs(
        jnp.zeros((64, 512), jnp.bfloat16),
        jnp.zeros((2, 512, 256), jnp.bfloat16),
        None,
        None,
        jnp.zeros((2,), jnp.int32),
        jnp.zeros((1,), jnp.int32),
        tile_info=TileSizes(tile_m=64, tile_k=512, tile_n=256, bucket_base=64),
        vmem_limit_bytes=64 * 1024 * 1024,
        out_dtype=None,
        acc_dtype=None,
        maybe_quantize_lhs=False,
        zero_initialize=True,
        weight_lookahead=weight_lookahead,
    )
    # Building the specs does not call their index maps, which read the
    # metadata.
    (_, rhs_spec), _ = generate_block_specs(None, cfgs)
    assert rhs_spec.weight.pipeline_mode == pipeline_mode
    # The two bufferings are told apart by kernel name in profiles.
    assert ("-wl-" in get_scope_name(cfgs)) is weight_lookahead


@pytest.mark.tpu_test
@pytest.mark.parametrize("fuse_act", ["silu", "silu_bf16", "swigluoai"])
def test_gmm_fused_activation_matches_reference(fuse_act):
    _require_tpu()

    batch_size = 128
    in_size = 512
    out_size = 512
    final_out_size = out_size // 2
    num_groups = 16
    block_size = 512
    key = jax.random.key(0)

    lhs = jax.random.uniform(key, (batch_size, in_size), jnp.bfloat16, -1, 1)
    rhs = jax.random.uniform(key, (num_groups, in_size, out_size), jnp.bfloat16, -1, 1)
    rhs_q, rhs_scale = quantize_tensor(rhs, jnp.int8, axis=1, block_size=block_size)
    rhs_scale = jnp.expand_dims(rhs_scale, axis=2)
    rhs_bias = jax.random.normal(key, (num_groups, 1, out_size), dtype=jnp.bfloat16)
    group_sizes = get_group_sizes(batch_size, num_groups)
    group_offset = jnp.array([0], dtype=jnp.int32)

    lhs_block_size = min(512, in_size)
    lhs_q, lhs_scale_factor = quantize_tensor(
        lhs, jnp.int8, axis=1, block_size=lhs_block_size
    )
    lhs_q_blocked = lhs_q.reshape(batch_size, -1, lhs_block_size).astype(jnp.float32)
    lhs_scale_expanded = jnp.expand_dims(lhs_scale_factor, axis=2)
    lhs_simulated = (
        (lhs_q_blocked * lhs_scale_expanded).reshape(lhs.shape).astype(lhs.dtype)
    )

    raw_expected = reference_gmm(
        lhs_simulated,
        rhs_q,
        group_sizes,
        rhs_scale=rhs_scale,
        rhs_bias=rhs_bias,
        group_offset=group_offset,
    )
    raw_gate, raw_up = jnp.split(raw_expected, 2, axis=-1)
    raw_expected = interleave_lane(raw_gate, raw_up)
    expected = apply_act_fn(raw_expected.astype(jnp.float32), fuse_act).astype(
        lhs.dtype
    )

    actual = gmm_v2(
        lhs,
        rhs_q,
        group_sizes,
        rhs_scale=rhs_scale,
        rhs_bias=rhs_bias,
        group_offset=group_offset,
        maybe_quantize_lhs=True,
        fuse_act=fuse_act,
    ).astype(lhs.dtype)

    assert actual.shape == (batch_size, final_out_size)
    _assert_allclose(actual, expected, atol=4.0, rtol=2.0)


@pytest.mark.tpu_test
@pytest.mark.parametrize(
    "weight_dtype,maybe_quantize_lhs",
    [(None, False), (jnp.int8, False), (jnp.int8, True)],
)
def test_gmm_fused_silu_bf16_matches_unfused_silu_and_mul(
    weight_dtype, maybe_quantize_lhs
):
    _require_tpu()

    batch_size = 128
    in_size = 512
    out_size = 512
    num_groups = 16
    key = jax.random.key(0)
    lhs_key, rhs_key, bias_key = jax.random.split(key, 3)

    lhs = jax.random.uniform(lhs_key, (batch_size, in_size), jnp.bfloat16, -1.0, 1.0)
    rhs = jax.random.uniform(
        rhs_key, (num_groups, in_size, out_size), jnp.bfloat16, -0.1, 0.1
    )
    rhs_bias = jax.random.uniform(
        bias_key, (num_groups, 1, out_size), jnp.bfloat16, -0.1, 0.1
    )
    rhs_scale = None
    if weight_dtype is not None:
        rhs, rhs_scale = quantize_tensor(rhs, weight_dtype, axis=1, block_size=512)
        rhs_scale = jnp.expand_dims(rhs_scale, axis=2)
    group_sizes = get_group_sizes(batch_size, num_groups)

    def run(fuse_act):
        return gmm_v2(
            lhs,
            rhs,
            group_sizes,
            rhs_scale=rhs_scale,
            rhs_bias=rhs_bias,
            maybe_quantize_lhs=maybe_quantize_lhs,
            fuse_act=fuse_act,
        )

    # Unfused reference: the same GEMM writes bfloat16 gate/up, then a
    # standalone bfloat16 SiluAndMul.
    gate, up = jnp.split(run(None).astype(jnp.bfloat16), 2, axis=-1)
    expected = np.asarray(
        jax.nn.silu(gate.astype(jnp.float32)).astype(jnp.bfloat16) * up
    )
    actual_silu_bf16 = run("silu_bf16")
    actual_silu = np.asarray(run("silu").astype(jnp.bfloat16))

    assert actual_silu_bf16.dtype == jnp.bfloat16
    actual = np.asarray(actual_silu_bf16).astype(np.float32)
    # Every element within 2 bfloat16 ULPs; most are bit-equal.
    assert np.isfinite(actual).all()
    np.testing.assert_allclose(
        actual, expected.astype(np.float32), rtol=2**-6, atol=2**-10
    )
    bf16_equal = np.mean(np.asarray(actual_silu_bf16) == expected)
    fp32_equal = np.mean(actual_silu == expected)
    assert bf16_equal > 0.99, (bf16_equal, fp32_equal)
    # Reverting to float32 intermediates must fail the check above.
    assert fp32_equal < 0.9, (bf16_equal, fp32_equal)


@pytest.mark.tpu_test
def test_gmm_weight_quantized_block_larger_than_tile_k():
    _require_tpu()

    batch_size = 128
    in_size = 1024
    out_size = 512
    num_groups = 16
    block_size = 1024
    tile_info = TileSizes(tile_m=128, bucket_base=128, tile_k=256, tile_n=out_size)
    key = jax.random.key(0)

    lhs = jax.random.uniform(key, (batch_size, in_size), jnp.bfloat16, -1, 1)
    rhs = jax.random.uniform(key, (num_groups, in_size, out_size), jnp.bfloat16, -1, 1)
    rhs_q, rhs_scale = quantize_tensor(
        rhs, jnp.float8_e4m3fn, axis=1, block_size=block_size
    )
    rhs_scale = jnp.expand_dims(rhs_scale, axis=2)
    group_sizes = get_group_sizes(batch_size, num_groups)
    group_offset = jnp.array(0, dtype=jnp.int32)

    expected = reference_gmm(
        lhs, rhs_q, group_sizes, rhs_scale=rhs_scale, group_offset=group_offset
    )

    actual = gmm_v2(
        lhs,
        rhs_q,
        group_sizes,
        rhs_scale=rhs_scale,
        group_offset=group_offset,
        tile_info=tile_info,
        maybe_quantize_lhs=False,
    ).astype(lhs.dtype)

    _assert_allclose(actual, expected, atol=3e-1, rtol=3e-1)


@pytest.mark.tpu_test
@pytest.mark.parametrize(
    "group_config",
    [
        _GroupConfig(num_groups=16, group_offset=2, num_local_groups=4),
        _GroupConfig(num_groups=16, group_offset=0, num_local_groups=8),
    ],
)
def test_gmm_nonlocal_groups_produce_zeros(group_config):
    _require_tpu()

    batch_size = 128
    in_size = 512
    out_size = 512
    num_groups, group_offset, num_local_groups = group_config
    lhs_key, rhs_key, bias_key = jax.random.split(jax.random.key(0), 3)

    lhs = jax.random.normal(lhs_key, (batch_size, in_size), dtype=jnp.bfloat16)
    rhs = jax.random.normal(
        rhs_key, (num_local_groups, in_size, out_size), dtype=jnp.bfloat16
    )
    rhs_bias = jax.random.normal(
        bias_key, (num_local_groups, 1, out_size), dtype=jnp.bfloat16
    )
    group_sizes = get_group_sizes(batch_size, num_groups)
    group_offset = jnp.array(group_offset, dtype=jnp.int32)

    expected = reference_gmm(
        lhs, rhs, group_sizes, rhs_bias=rhs_bias, group_offset=group_offset
    )

    actual = gmm_v2(
        lhs,
        rhs,
        group_sizes,
        rhs_bias=rhs_bias,
        group_offset=group_offset,
    )

    assert actual.shape == (batch_size, out_size)
    _assert_allclose(actual, expected)


@pytest.mark.tpu_test
def test_gmm_v2_int4_packed_matches_reference():
    _require_tpu()

    batch_size = 128
    logical_k = 512
    storage_k = logical_k // 8
    out_size = 256
    num_groups = 4
    key = jax.random.key(0)

    lhs = jax.random.uniform(key, (batch_size, logical_k), jnp.bfloat16, -1, 1)

    weight_key, scale_key = jax.random.split(key)
    rhs_int4 = jax.random.randint(
        weight_key,
        (num_groups, logical_k, out_size),
        minval=-8,
        maxval=8,
        dtype=jnp.int32,
    )

    group_size = 64
    num_blocks = logical_k // group_size
    rhs_scale = jax.random.uniform(
        scale_key,
        (num_groups, num_blocks, 1, out_size),
        minval=0.5,
        maxval=1.5,
        dtype=jnp.bfloat16,
    )

    scale_tiled = jnp.repeat(rhs_scale, group_size, axis=1)
    scale_tiled = jnp.squeeze(scale_tiled, axis=2)

    rhs_dequantized = rhs_int4.astype(jnp.bfloat16) * scale_tiled

    group_sizes = get_group_sizes(batch_size, num_groups)

    expected = reference_gmm(
        lhs,
        rhs_dequantized,
        group_sizes,
    )

    rhs_uint4 = (rhs_int4 + 8) & 0x0F

    rhs_reshaped = rhs_uint4.reshape(num_groups, storage_k, 8, out_size)

    shifts = jnp.arange(8, dtype=jnp.int32) * 4
    shifted = rhs_reshaped << shifts[None, None, :, None]
    rhs_packed_int32 = jnp.sum(shifted, axis=2).astype(jnp.int32)

    INT4_SIGN_XOR = -2004318072
    rhs_packed_int32_xor = rhs_packed_int32 ^ INT4_SIGN_XOR

    actual = gmm_v2(
        lhs,
        rhs_packed_int32_xor,
        group_sizes,
        rhs_scale=rhs_scale,
        rhs_quant_dtype=jnp.int4,
    )

    assert actual.shape == (batch_size, out_size)
    _assert_allclose(actual, expected, atol=3e-1, rtol=3e-1)


_E2M1_VALUES = (0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6)


def make_nvfp4_rhs(key, num_groups: int, size_k: int, size_n: int):
    """K-major uint8 [G, K/2, N] E2M1 pairs and E4M3 [G, K/16, N] block scales.

    Block scales are raw codes over the whole finite E4M3 range (0x7F is NaN),
    as real checkpoints put most block scales near the 448 maximum.
    """
    weight_key, scale_key = jax.random.split(key)
    packed = jax.random.randint(
        weight_key, (num_groups, size_k // 2, size_n), 0, 256, dtype=jnp.int32
    ).astype(jnp.uint8)
    codes = jax.random.randint(
        scale_key, (num_groups, size_k // 16, size_n), 0, 0x7F, dtype=jnp.int32
    ).astype(jnp.uint8)
    return packed, jax.lax.bitcast_convert_type(codes, jnp.float8_e4m3fn)


def make_global_scale(key, num_groups: int, size_n: int) -> jax.Array:
    """FP32 [G, 1, N] with a different multiplier on every output lane."""
    return jax.random.uniform(key, (num_groups, 1, size_n), minval=1e-3, maxval=5e-2)


def dequantize_nvfp4_kmajor(
    packed: jax.Array,
    block_scale: jax.Array,
    global_scale: jax.Array,
    dtype: jnp.dtype,
) -> jax.Array:
    """Row 2j is the low nibble of byte row j. The block-scaled weights are exact
    in FP32, and the global scale multiplies them before the one rounding."""
    lut = jnp.asarray(_E2M1_VALUES, dtype=jnp.float32)
    values = jnp.stack((lut[packed & 15], lut[packed >> 4]), axis=2)
    values = values.reshape(packed.shape[0], -1, packed.shape[-1])
    weights = values * jnp.repeat(block_scale.astype(jnp.float32), 16, axis=1)
    return (weights * global_scale).astype(dtype)


def read_back_nvfp4_rhs(packed, rhs_scale, **kwargs) -> jax.Array:
    """One-hot lhs rows make the output each group's dequantized rhs, exactly."""
    num_groups, size_k = packed.shape[0], packed.shape[1] * 2
    lhs = jnp.tile(jnp.eye(size_k, dtype=jnp.bfloat16), (num_groups, 1))
    out = gmm_v2(
        lhs,
        packed,
        jnp.full((num_groups,), size_k, dtype=jnp.int32),
        rhs_scale=rhs_scale,
        rhs_quant_dtype=jnp.float4_e2m1fn,
        maybe_quantize_lhs=False,
        **kwargs,
    )
    return out.reshape(num_groups, size_k, -1)


def _assert_bitwise_equal(actual, expected) -> None:
    np.testing.assert_array_equal(
        np.asarray(actual, dtype=np.float32), np.asarray(expected, dtype=np.float32)
    )


@pytest.mark.tpu_test
@pytest.mark.parametrize(
    "tile_info",
    [
        calculate_tiling,
        TileSizes(tile_m=128, tile_k=512, tile_n=128, bucket_base=128),
    ],
    ids=["auto_tiles", "split_k_and_n"],
)
def test_gmm_v2_nvfp4_global_scale_decodes_every_weight(tile_info):
    _require_tpu()

    num_groups, size_k, size_n = 4, 1024, 512
    packed, scale = make_nvfp4_rhs(jax.random.key(0), num_groups, size_k, size_n)
    global_scale = make_global_scale(jax.random.key(1), num_groups, size_n)
    expected = dequantize_nvfp4_kmajor(packed, scale, global_scale, jnp.bfloat16)
    rhs_scale = jax.lax.bitcast_convert_type(scale, jnp.uint8)

    actual = read_back_nvfp4_rhs(
        packed,
        rhs_scale,
        rhs_global_scale=global_scale,
        tile_info=tile_info,
    )

    _assert_bitwise_equal(actual, expected)


@pytest.mark.tpu_test
def test_gmm_v2_nvfp4_global_scale_matches_dequantized_reference():
    _require_tpu()

    batch_size, num_groups, size_k, size_n = 512, 8, 1024, 512
    rhs_key, lhs_key = jax.random.split(jax.random.key(2))
    packed, scale = make_nvfp4_rhs(rhs_key, num_groups, size_k, size_n)
    global_scale = make_global_scale(jax.random.key(3), num_groups, size_n)
    rhs = dequantize_nvfp4_kmajor(packed, scale, global_scale, jnp.float32)
    lhs = jax.random.uniform(lhs_key, (batch_size, size_k), jnp.bfloat16, -1, 1)
    group_sizes = get_group_sizes(batch_size, num_groups)
    with jax.default_matmul_precision("highest"):
        expected = reference_gmm(lhs, rhs, group_sizes)
    rhs_scale = jax.lax.bitcast_convert_type(scale, jnp.uint8)

    actual = gmm_v2(
        lhs,
        packed,
        group_sizes,
        rhs_scale=rhs_scale,
        rhs_global_scale=global_scale,
        rhs_quant_dtype=jnp.float4_e2m1fn,
        maybe_quantize_lhs=False,
        preferred_element_type=jnp.bfloat16,
        acc_dtype=jnp.float32,
    )

    _assert_allclose(actual, expected, atol=2e-2, rtol=1e-2)


@pytest.mark.tpu_test
@pytest.mark.parametrize(
    ("size_k", "tile_info"),
    [
        (640, TileSizes(tile_m=128, tile_k=640, tile_n=256, bucket_base=128)),
        (2880, calculate_tiling),
    ],
    ids=["tile_k_640_all_blocks", "size_k_2880_auto_tiles"],
)
def test_gmm_v2_compact_scales_with_k_off_512(size_k, tile_info):
    """Compact scale tiles that hold all of K's blocks, or a K that auto tiling
    must split on a 512-row boundary, decode every weight exactly."""
    _require_tpu()

    num_groups, size_n = 2, 256
    packed, scale = make_nvfp4_rhs(jax.random.key(11), num_groups, size_k, size_n)
    global_scale = make_global_scale(jax.random.key(12), num_groups, size_n)
    expected = dequantize_nvfp4_kmajor(packed, scale, global_scale, jnp.bfloat16)

    actual = read_back_nvfp4_rhs(
        packed,
        jax.lax.bitcast_convert_type(scale, jnp.uint8),
        rhs_global_scale=global_scale,
        tile_info=tile_info,
    )

    _assert_bitwise_equal(actual, expected)


@pytest.mark.tpu_test
def test_gmm_v2_nvfp4_global_scale_fused_silu_matches_reference():
    """The fused gate/up path slices a per-lane global scale for each half."""
    _require_tpu()

    batch_size, num_groups, size_k, size_n = 512, 8, 1024, 512
    rhs_key, lhs_key = jax.random.split(jax.random.key(13))
    packed, scale = make_nvfp4_rhs(rhs_key, num_groups, size_k, size_n)
    global_scale = make_global_scale(jax.random.key(14), num_groups, size_n)
    rhs = dequantize_nvfp4_kmajor(packed, scale, global_scale, jnp.float32)
    lhs = jax.random.uniform(lhs_key, (batch_size, size_k), jnp.bfloat16, -1, 1)
    group_sizes = get_group_sizes(batch_size, num_groups)
    with jax.default_matmul_precision("highest"):
        reference = reference_gmm(lhs.astype(jnp.float32), rhs, group_sizes)
    gate, up = jnp.split(reference, 2, axis=-1)
    expected = apply_act_fn(interleave_lane(gate, up), "silu").astype(jnp.bfloat16)
    rhs_scale = jax.lax.bitcast_convert_type(scale, jnp.uint8)

    actual = gmm_v2(
        lhs,
        packed,
        group_sizes,
        rhs_scale=rhs_scale,
        rhs_global_scale=global_scale,
        rhs_quant_dtype=jnp.float4_e2m1fn,
        maybe_quantize_lhs=False,
        fuse_act="silu",
    )

    assert actual.shape == (batch_size, size_n // 2)
    scale_of_outputs = float(jnp.max(jnp.abs(expected.astype(jnp.float32))))
    _assert_allclose(
        actual.astype(jnp.float32),
        expected.astype(jnp.float32),
        atol=1e-3 * scale_of_outputs,
        rtol=2e-2,
    )


def _validation_tpu_info(monkeypatch, mxu_column_size: int = 256) -> None:
    monkeypatch.setattr(
        "vllm_torchtpu.models.qwen3_5.experimental.kernels.gmm_v2.pltpu.get_tpu_info",
        lambda: SimpleNamespace(
            mxu_column_size=mxu_column_size,
            num_lanes=128,
            vmem_capacity_bytes=64 * 1024 * 1024,
            smem_capacity_bytes=1024 * 1024,
            fp8_ops_per_second=0,
            int8_ops_per_second=0,
            get_sublane_tiling=lambda dtype: 8
            * (32 // jax.dtypes.itemsize_bits(dtype)),
        ),
    )


def _nvfp4_validation_call(rhs_scale, rhs_global_scale, size_k=512, tile_k=512):
    num_groups, size_n = 2, 256
    packed, _ = make_nvfp4_rhs(jax.random.key(6), num_groups, size_k, size_n)
    return gmm_v2(
        jnp.zeros((num_groups * 8, size_k), jnp.bfloat16),
        packed,
        jnp.full((num_groups,), 8, dtype=jnp.int32),
        rhs_scale=rhs_scale,
        rhs_global_scale=rhs_global_scale,
        rhs_quant_dtype=jnp.float4_e2m1fn,
        maybe_quantize_lhs=False,
        tile_info=TileSizes(tile_m=16, tile_k=tile_k, tile_n=256, bucket_base=16),
    )


def test_gmm_v2_rejects_compact_scale_tiles_off_the_sublane_tiling(monkeypatch):
    _validation_tpu_info(monkeypatch)
    _, scale = make_nvfp4_rhs(jax.random.key(15), 2, 1024, 256)
    with pytest.raises(ValueError, match="got tile_k=384, quant block size 16"):
        _nvfp4_validation_call(
            jax.lax.bitcast_convert_type(scale, jnp.uint8),
            make_global_scale(jax.random.key(16), 2, 256),
            size_k=1024,
            tile_k=384,
        )


def _compact_tiling(
    monkeypatch, size_m, size_k, size_n, quant_block_size=16, vmem_mib=48
):
    """calculate_tiling for packed NVFP4 weights with compact E4M3 scales."""
    _validation_tpu_info(monkeypatch)
    dims = Dimensions(
        size_m=size_m,
        size_k=size_k,
        size_n=size_n,
        size_group=8,
        size_lhs_group=8,
        size_lhs_sublane=16,
    )
    rhs_cfgs = InputConfigs(
        quant_dtype=jnp.float4_e2m1fn,
        quant_block_size=quant_block_size,
        dtype=jnp.uint8,
        has_scale=True,
        has_global_scale=True,
        has_compact_scale=True,
    )
    lhs_cfgs = InputConfigs(quant_dtype=None, quant_block_size=512, dtype=jnp.bfloat16)
    return calculate_tiling(dims, lhs_cfgs, rhs_cfgs, vmem_mib * 1024 * 1024)


@pytest.mark.parametrize(
    ("quant_block_size", "size_k", "tile_k"),
    [(16, 640, 640), (16, 2880, 1536), (64, 2880, 2048)],
    ids=["one_tile_holds_all_blocks", "block_16", "block_64"],
)
def test_calculate_tiling_aligns_compact_scale_tiles(
    monkeypatch, quant_block_size, size_k, tile_k
):
    """A K tile holds all of K's blocks or a multiple of 32 blocks (the uint8
    sublane tiling), with K split evenly."""
    tiles = _compact_tiling(monkeypatch, 1024, size_k, 4096, quant_block_size)
    assert tiles.tile_k == tile_k, tiles


def test_calculate_tiling_splits_k_when_tile_n_stops_at_its_limit(monkeypatch):
    """With N=512, tile_n starts at its limit (twice the MXU columns), so only
    a smaller tile_k can bring the estimate under the VMEM limit."""
    tiles = _compact_tiling(monkeypatch, 128, 65536, 512, vmem_mib=58)
    assert tiles.tile_n == 512 and tiles.tile_k < 65536, tiles


def test_gmm_v2_rejects_malformed_global_scale(monkeypatch):
    _validation_tpu_info(monkeypatch)
    _, scale = make_nvfp4_rhs(jax.random.key(8), 2, 512, 256)
    with pytest.raises(ValueError, match="rhs_global_scale must be FP32"):
        _nvfp4_validation_call(
            jax.lax.bitcast_convert_type(scale, jnp.uint8),
            jnp.ones((2, 1, 256), jnp.bfloat16),
        )


def test_gmm_v2_rejects_compact_scales_on_dequant_after_matmul(monkeypatch):
    _validation_tpu_info(monkeypatch, mxu_column_size=16)
    _, scale = make_nvfp4_rhs(jax.random.key(9), 2, 512, 256)
    with pytest.raises(NotImplementedError, match="not below the MXU column size 16"):
        _nvfp4_validation_call(jax.lax.bitcast_convert_type(scale, jnp.uint8), None)


def test_gmm_v2_rejects_partial_m_buckets_with_split_k(monkeypatch):
    _validation_tpu_info(monkeypatch)
    with pytest.raises(NotImplementedError, match="need a single K step"):
        gmm_v2(
            jnp.zeros((512, 2048), jnp.bfloat16),
            jnp.zeros((2, 2048, 256), jnp.bfloat16),
            jnp.full((2,), 256, dtype=jnp.int32),
            maybe_quantize_lhs=False,
            tile_info=TileSizes(tile_m=256, tile_k=1024, tile_n=256, bucket_base=64),
        )


def test_calculate_tiling_keeps_one_bucket_when_k_is_split(monkeypatch):
    """Partial-M buckets finalize after the first K step, so a K that compact
    scale tiles split (2880 rows) keeps one bucket."""
    tiles = _compact_tiling(monkeypatch, 5760, 2880, 256)
    assert tiles.tile_k < 2880 and tiles.tile_m == tiles.bucket_base, tiles


def _num_blocks(size_k, block_size):
    """Scale blocks along K; block_size None means per-channel (one block)."""
    return 1 if block_size is None else size_k // block_size


def _mlp_inputs(
    num_groups,
    size_k,
    size_inter,
    size_n,
    seed=0,
    block_size=256,
    weight_dtype=jnp.float4_e2m1fn,
):
    keys = jax.random.split(jax.random.key(seed), 4)
    # Weights span the dtype's range; scales keep the products alike.
    limit = 127 if weight_dtype == jnp.int8 else 6
    w1 = jax.random.uniform(
        keys[0], (num_groups, size_k, 2 * size_inter), jnp.float32, -limit, limit
    ).astype(weight_dtype)
    w2 = jax.random.uniform(
        keys[1], (num_groups, size_inter, size_n), jnp.float32, -limit, limit
    ).astype(weight_dtype)
    s1 = jax.random.uniform(
        keys[2],
        (num_groups, _num_blocks(size_k, block_size), 1, 2 * size_inter),
        jnp.float32,
        0.03 / limit,
        0.12 / limit,
    )
    s2 = jax.random.uniform(
        keys[3],
        (num_groups, _num_blocks(size_inter, block_size), 1, size_n),
        jnp.float32,
        0.03 / limit,
        0.12 / limit,
    )
    return w1, s1, w2, s2


def _two_call_mlp(lhs, w1, s1, w2, s2, group_sizes, group_offset, fuse_act, gmm=gmm_v2):
    inter = gmm(
        lhs,
        w1,
        group_sizes,
        rhs_scale=s1,
        group_offset=group_offset,
        fuse_act=fuse_act,
        maybe_quantize_lhs=False,
        zero_initialize=False,
    )
    return gmm(
        inter[:, : w2.shape[1]],
        w2,
        group_sizes,
        rhs_scale=s2,
        group_offset=group_offset,
        maybe_quantize_lhs=False,
        zero_initialize=False,
        preferred_element_type=lhs.dtype,
    )


def _assert_mlp_bitwise(
    lhs,
    w1,
    s1,
    w2,
    s2,
    sizes,
    group_offset,
    num_parts,
    down_parts=1,
    buckets=None,
    tile_rows=None,
    fuse_act="silu",
    kernels=(gmm_v2_mlp, gmm_v2),
):
    mlp, gmm = kernels
    group_sizes = jnp.asarray(sizes, jnp.int32)
    offset = jnp.asarray([group_offset], jnp.int32)
    kwargs = dict(
        num_parts=num_parts,
        down_parts=down_parts,
        buckets=buckets,
        tile_rows=tile_rows,
    )
    reason = mlp_unsupported_reason(
        lhs, w1, s1, w2, s2, group_sizes, fuse_act=fuse_act, **kwargs
    )
    assert reason is None, reason
    expected = _two_call_mlp(lhs, w1, s1, w2, s2, group_sizes, offset, fuse_act, gmm)
    actual = mlp(
        lhs,
        w1,
        w2,
        group_sizes,
        s1,
        s2,
        offset,
        fuse_act=fuse_act,
        maybe_quantize_lhs=False,
        **kwargs,
    )
    assert actual.shape == expected.shape
    # Rows of other ranks' groups (before group_offset, or past this rank's
    # w1.shape[0] groups) are not written by either path.
    start = sum(sizes[:group_offset])
    stop = start + sum(sizes[group_offset : group_offset + w1.shape[0]])
    if stop > start:
        assert np.abs(np.asarray(expected[start:stop], np.float32)).max() > 0
    expected_bits = jax.lax.bitcast_convert_type(expected[start:stop], jnp.uint16)
    actual_bits = jax.lax.bitcast_convert_type(actual[start:stop], jnp.uint16)
    np.testing.assert_array_equal(np.asarray(actual_bits), np.asarray(expected_bits))


_MLP_ROW_LAYOUTS = [
    (128, [9, 0, 21, 3, 0, 14, 1, 30], 0),  # empty and uneven groups
    (128, [1] * 8, 0),  # one row per group
    (120, [0, 0, 0, 37, 0, 0, 0, 5], 0),  # empty leading groups, padded rows
    (128, [0] * 8, 0),  # no rows
    (640, [15, 1, 300, 17, 0, 129, 31, 2], 0),  # groups spanning tiles
    (128, [4, 6, 9, 3, 0, 14, 1, 30, 2, 5], 2),  # group offset
]

# Groups that fill whole row tiles (64 rows with these fp4 weights, 32 with
# tile_rows=32), so that a tile's load of its last partial rows sits at its end.
_MLP_FULL_TILE_LAYOUTS = [
    (64, [64], 0),  # one full tile, the last grid step
    (192, [64, 0, 128], 0),  # three full tiles of two groups
    (640, [15, 1, 300, 17, 0, 129, 31, 2], 0),  # four full tiles from row 16
]


def _bounds_checked(monkeypatch):
    """gmm_v2_mlp and gmm_v2 compiling their kernels with Mosaic's bounds
    checks on (both kernels turn them off); unjitted, so that no executable
    compiled without the checks is reused."""
    compiler_params = pltpu.CompilerParams
    monkeypatch.setattr(
        pltpu,
        "CompilerParams",
        lambda **kw: compiler_params(**{**kw, "disable_bounds_checks": False}),
    )
    return gmm_v2_mlp.__wrapped__, gmm_v2.__wrapped__


@pytest.mark.tpu_test
@pytest.mark.parametrize(
    "num_parts, down_parts, buckets, tile_rows",
    [
        (1, 1, None, None),
        (2, 1, None, None),
        (4, 1, None, None),
        (2, 2, None, None),
        # Row tiles as large as the gate/up kernel's.
        (2, 1, (64, 128, 192, 256), 256),
        (4, 2, (16, 32, 256), 256),
        (2, 1, (16, 256), 256),
        (2, 1, (16, 32), 32),
    ],
)
@pytest.mark.parametrize("size_m, sizes, group_offset", _MLP_ROW_LAYOUTS)
def test_gmm_v2_mlp_matches_two_calls_bitwise(
    size_m, sizes, group_offset, num_parts, down_parts, buckets, tile_rows
):
    _require_tpu()

    w1, s1, w2, s2 = _mlp_inputs(len(sizes) - group_offset, 1024, 512, 1024)
    lhs = jax.random.uniform(jax.random.key(1), (size_m, 1024), jnp.bfloat16, -1, 1)
    _assert_mlp_bitwise(
        lhs,
        w1,
        s1,
        w2,
        s2,
        sizes,
        group_offset,
        num_parts,
        down_parts,
        buckets,
        tile_rows,
    )


@pytest.mark.tpu_test
@pytest.mark.parametrize("buckets, tile_rows", [(None, None), ((16, 32), 32)])
@pytest.mark.parametrize("size_m, sizes, group_offset", _MLP_FULL_TILE_LAYOUTS)
def test_gmm_v2_mlp_full_row_tiles_stay_in_bounds(
    monkeypatch, size_m, sizes, group_offset, buckets, tile_rows
):
    """Groups that fill whole row tiles, with Mosaic's bounds checks on in
    the fused kernel and in the two gmm_v2 calls: each tile's load of its
    last partial rows stays in the tile, and the results match bit for bit."""
    _require_tpu()

    kernels = _bounds_checked(monkeypatch)
    w1, s1, w2, s2 = _mlp_inputs(len(sizes) - group_offset, 1024, 512, 1024)
    lhs = jax.random.uniform(jax.random.key(7), (size_m, 1024), jnp.bfloat16, -1, 1)
    _assert_mlp_bitwise(
        lhs,
        w1,
        s1,
        w2,
        s2,
        sizes,
        group_offset,
        2,
        buckets=buckets,
        tile_rows=tile_rows,
        kernels=kernels,
    )


@pytest.mark.parametrize("checked", [False, True])
def test_bounds_checked_kernels_lower_with_the_checks(monkeypatch, checked):
    """`_bounds_checked`'s kernels lower with Mosaic's bounds checks (their
    config leaves disable_bounds_checks out), the kernels themselves
    without them; lowered on the host for a TPU7x."""
    kernels = _bounds_checked(monkeypatch) if checked else (gmm_v2_mlp, gmm_v2)
    mlp, gmm = kernels
    w1, s1, w2, s2 = _mlp_shapes(num_groups=2)
    lhs = jax.ShapeDtypeStruct((64, 1024), jnp.bfloat16)
    sizes = jax.ShapeDtypeStruct((2,), jnp.int32)
    calls = (
        (functools.partial(mlp, fuse_act="silu"), (lhs, w1, w2, sizes, s1, s2)),
        (functools.partial(gmm, maybe_quantize_lhs=False), (lhs, w1, sizes, s1)),
    )
    mesh = AbstractMesh((), (), (), abstract_device=AbstractDevice("TPU7x", 1, "tpu"))
    with use_abstract_mesh(mesh):
        for fn, args in calls:
            lowered = jax.jit(fn).trace(*args).lower(lowering_platforms=("tpu",))
            assert ("disable_bounds_checks" in lowered.as_text()) is not checked


@pytest.mark.tpu_test
@pytest.mark.parametrize("size_m, sizes, group_offset", _MLP_ROW_LAYOUTS)
def test_gmm_v2_mlp_silu_bf16_matches_two_calls_bitwise(size_m, sizes, group_offset):
    _require_tpu()

    w1, s1, w2, s2 = _mlp_inputs(len(sizes) - group_offset, 1024, 512, 1024)
    lhs = jax.random.uniform(jax.random.key(3), (size_m, 1024), jnp.bfloat16, -4, 4)
    _assert_mlp_bitwise(
        lhs, w1, s1, w2, s2, sizes, group_offset, 2, fuse_act="silu_bf16"
    )


# Groups spanning tiles, and a group offset.
_MLP_DTYPE_LAYOUTS = [_MLP_ROW_LAYOUTS[4], _MLP_ROW_LAYOUTS[5]]


@pytest.mark.tpu_test
@pytest.mark.parametrize(
    "sizes",
    [
        [4, 6, 9, 3, 0, 14, 1, 30, 2, 5],
        # No rows for this rank's groups while a later rank's group has rows.
        [4, 6, 0, 0, 0, 0, 1, 30, 2, 5],
    ],
)
def test_gmm_v2_mlp_leaves_later_ranks_groups_alone(sizes):
    """An EP rank holds groups 2..5 of 10, followed by later ranks' groups: its
    rows match the two gmm_v2 calls, and with no rows of its own (while a later
    rank's group has rows) the kernel still completes, which it does only if it
    starts no weight copy past its own groups."""
    _require_tpu()

    w1, s1, w2, s2 = _mlp_inputs(4, 1024, 512, 1024)
    lhs = jax.random.uniform(jax.random.key(6), (128, 1024), jnp.bfloat16, -1, 1)
    _assert_mlp_bitwise(lhs, w1, s1, w2, s2, sizes, 2, 2)


@pytest.mark.tpu_test
@pytest.mark.parametrize(
    "weight_dtype, block_size",
    [
        (jnp.float4_e2m1fn, 512),
        (jnp.float4_e2m1fn, None),  # per-channel
        (jnp.float8_e4m3fn, 256),
        (jnp.float8_e4m3fn, None),
        (jnp.int8, 256),
        (jnp.int8, 512),
    ],
)
@pytest.mark.parametrize("size_m, sizes, group_offset", _MLP_DTYPE_LAYOUTS)
def test_gmm_v2_mlp_weight_dtypes_match_two_calls_bitwise(
    size_m, sizes, group_offset, weight_dtype, block_size
):
    """Every weight dtype and scale block the kernel admits, with the
    activations unquantized as on chips without fp8 or int8 MXU support."""
    _require_tpu()

    w1, s1, w2, s2 = _mlp_inputs(
        len(sizes) - group_offset,
        1024,
        512,
        1024,
        block_size=block_size,
        weight_dtype=weight_dtype,
    )
    lhs = jax.random.uniform(jax.random.key(4), (size_m, 1024), jnp.bfloat16, -1, 1)
    _assert_mlp_bitwise(lhs, w1, s1, w2, s2, sizes, group_offset, 2)


@pytest.mark.tpu_test
@pytest.mark.parametrize(
    "fuse_act",
    [
        "gelu",
        "gelu_tanh",
        "swigluoai",
        "silu_and_mul_with_clamp",
        "situ:4.0:none",
        "situ:4.0:25.0",
        "swiglustep:7.0",
    ],
)
@pytest.mark.parametrize("size_m, sizes, group_offset", _MLP_DTYPE_LAYOUTS)
def test_gmm_v2_mlp_activations_match_two_calls_bitwise(
    size_m, sizes, group_offset, fuse_act
):
    _require_tpu()

    w1, s1, w2, s2 = _mlp_inputs(len(sizes) - group_offset, 1024, 512, 1024)
    lhs = jax.random.uniform(jax.random.key(5), (size_m, 1024), jnp.bfloat16, -4, 4)
    _assert_mlp_bitwise(lhs, w1, s1, w2, s2, sizes, group_offset, 2, fuse_act=fuse_act)


@pytest.mark.tpu_test
@pytest.mark.parametrize("fuse_act", ["silu", "silu_bf16"])
@pytest.mark.parametrize(
    "size_m, sizes, group_offset", [_MLP_ROW_LAYOUTS[0], _MLP_ROW_LAYOUTS[5]]
)
def test_gmm_v2_mlp_matches_dequantized_reference(
    size_m, sizes, group_offset, fuse_act
):
    """Against a float32 reference on dequantized weights that shares no code
    with gmm_v2: gate/up, the activation rounded to bfloat16 as the kernel
    keeps it, then down."""
    _require_tpu()

    size_inter = 512
    w1, s1, w2, s2 = _mlp_inputs(len(sizes) - group_offset, 1024, size_inter, 1024)
    lhs = jax.random.uniform(jax.random.key(6), (size_m, 1024), jnp.bfloat16, -1, 1)
    group_sizes = jnp.asarray(sizes, jnp.int32)
    offset = jnp.asarray([group_offset], jnp.int32)

    up = reference_gmm(
        lhs.astype(jnp.float32), w1, group_sizes, rhs_scale=s1, group_offset=offset
    )
    gate, up = up[:, :size_inter], up[:, size_inter:]
    if fuse_act == "silu":
        inter = jax.nn.silu(gate) * up
    else:
        inter = silu_and_mul_bf16(gate, up)
    inter = inter.astype(jnp.bfloat16).astype(jnp.float32)
    expected = reference_gmm(inter, w2, group_sizes, rhs_scale=s2, group_offset=offset)
    actual = gmm_v2_mlp(
        lhs,
        w1,
        w2,
        group_sizes,
        s1,
        s2,
        offset,
        fuse_act=fuse_act,
        maybe_quantize_lhs=False,
    )

    start = sum(sizes[:group_offset])
    stop = start + sum(sizes[group_offset:])
    expected = np.asarray(expected[start:stop])
    assert np.abs(expected).max() > 0
    np.testing.assert_allclose(
        np.asarray(actual[start:stop], np.float32), expected, rtol=2**-6, atol=2**-8
    )


@pytest.mark.tpu_test
@pytest.mark.parametrize(
    "buckets, tile_rows", [(None, None), (None, 128), (16, 128), (64, 128)]
)
@pytest.mark.parametrize(
    "size_m, num_groups, num_rows",
    [(256, 16, 120), (960, 64, 120), (240, 64, 30)],
)
def test_gmm_v2_mlp_matches_two_calls_bitwise_served_shapes(
    size_m, num_groups, num_rows, buckets, tile_rows
):
    _require_tpu()

    w1, s1, w2, s2 = _mlp_inputs(num_groups, 8192, 2048, 8192)
    rng = np.random.RandomState(num_groups + num_rows)
    sizes = [
        int(v) for v in rng.multinomial(num_rows, np.ones(num_groups) / num_groups)
    ]
    # Large activations drive some gate pre-activations below the sigmoid's
    # underflow, so the activation holds signed zeros.
    lhs = jax.random.uniform(jax.random.key(2), (size_m, 8192), jnp.bfloat16, -50, 50)
    buckets = (buckets,) if buckets else None
    _assert_mlp_bitwise(
        lhs, w1, s1, w2, s2, sizes, 0, 2, buckets=buckets, tile_rows=tile_rows
    )


def _align_rows(rows: int) -> int:
    return -(-rows // 16) * 16


# The Qwen3.8 decode shape per TensorCore with fp8 experts: rows per local
# expert around 16 (16 experts) and 32 (8 experts), with empty experts, odd
# counts and an expert spanning three 64-row tiles.
_FP8_DECODE_SIZES = [
    [16, 0, 17, 15, 1, 31, 16, 0, 14, 18, 16, 33, 2, 16, 15, 16],
    [32, 29, 0, 150, 35, 1, 32, 31],
]


@pytest.mark.tpu_test
@pytest.mark.parametrize("block_size", [256, None])
@pytest.mark.parametrize(
    "buckets, tile_rows", [(None, None), ((16,), None), (None, 32)]
)
@pytest.mark.parametrize("sizes", _FP8_DECODE_SIZES)
def test_gmm_v2_mlp_fp8_experts_match_two_calls_bitwise_decode_shape(
    sizes, buckets, tile_rows, block_size
):
    """fp8 experts at the decode shape, which gmm_v2 splits into n tiles in
    v7's VMEM: bitwise the two gmm_v2 calls on bf16 activations."""
    _require_tpu()

    w1, s1, w2, s2 = _mlp_inputs(
        len(sizes),
        8192,
        2048,
        8192,
        seed=len(sizes),
        block_size=block_size,
        weight_dtype=jnp.float8_e4m3fn,
    )
    size_m = _align_rows(sum(sizes) + 5)
    lhs = jax.random.uniform(jax.random.key(7), (size_m, 8192), jnp.bfloat16, -4, 4)
    _assert_mlp_bitwise(
        lhs, w1, s1, w2, s2, sizes, 0, 2, buckets=buckets, tile_rows=tile_rows
    )


@pytest.mark.tpu_test
@pytest.mark.parametrize("block_size", [256, None])
@pytest.mark.parametrize("group_offset", [0, 3])
def test_gmm_v2_mlp_fp8_experts_match_dequantized_reference_decode_shape(
    group_offset, block_size
):
    """fp8 experts at the decode shape against a float32 reference on the
    dequantized weights (no gmm_v2 code): gate/up, the activation rounded to
    bfloat16 as the kernel keeps it, then down."""
    _require_tpu()

    sizes = [5, 3, 0, 32, 17, 1, 0, 70, 9, 31, 2]
    inter = 2048
    w1, s1, w2, s2 = _mlp_inputs(
        8,
        8192,
        inter,
        8192,
        seed=11,
        block_size=block_size,
        weight_dtype=jnp.float8_e4m3fn,
    )
    lhs = jax.random.uniform(
        jax.random.key(8), (_align_rows(sum(sizes)), 8192), jnp.bfloat16, -1, 1
    )
    group_sizes = jnp.asarray(sizes, jnp.int32)
    offset = jnp.asarray([group_offset], jnp.int32)
    up = reference_gmm(
        lhs.astype(jnp.float32), w1, group_sizes, rhs_scale=s1, group_offset=offset
    )
    inter_rows = jax.nn.silu(up[:, :inter]) * up[:, inter:]
    inter_rows = inter_rows.astype(jnp.bfloat16).astype(jnp.float32)
    expected = reference_gmm(
        inter_rows, w2, group_sizes, rhs_scale=s2, group_offset=offset
    )
    actual = gmm_v2_mlp(
        lhs,
        w1,
        w2,
        group_sizes,
        s1,
        s2,
        offset,
        fuse_act="silu",
        maybe_quantize_lhs=False,
    )
    start = sum(sizes[:group_offset])
    stop = start + sum(sizes[group_offset : group_offset + 8])
    expected = np.asarray(expected[start:stop])
    peak = np.abs(expected).max()
    assert peak > 0
    # Near-zero outputs carry the bf16 roundings of the activation at the
    # scale of the largest outputs, which grow with K.
    np.testing.assert_allclose(
        np.asarray(actual[start:stop], np.float32),
        expected,
        rtol=2**-6,
        atol=2**-10 * peak,
    )


def _mlp_shapes(
    num_groups=8,
    size_k=1024,
    size_inter=512,
    size_n=1024,
    weight_dtype=jnp.float4_e2m1fn,
    block_size=256,
):
    def struct(shape, dtype):
        return jax.ShapeDtypeStruct(shape, dtype)

    return (
        struct((num_groups, size_k, 2 * size_inter), weight_dtype),
        struct(
            (num_groups, _num_blocks(size_k, block_size), 1, 2 * size_inter),
            jnp.float32,
        ),
        struct((num_groups, size_inter, size_n), weight_dtype),
        struct(
            (num_groups, _num_blocks(size_inter, block_size), 1, size_n), jnp.float32
        ),
    )


def _mlp_reason(w1, s1, w2, s2, fuse_act="silu", **kwargs):
    lhs = jax.ShapeDtypeStruct((128, w1.shape[1]), jnp.bfloat16)
    sizes = jax.ShapeDtypeStruct((w1.shape[0],), jnp.int32)
    return mlp_unsupported_reason(
        lhs, w1, s1, w2, s2, sizes, fuse_act=fuse_act, **kwargs
    )


@pytest.mark.parametrize("fuse_act", ["silu", "silu_bf16"])
def test_gmm_v2_mlp_admits_block_scaled_fp4(monkeypatch, fuse_act):
    _validation_tpu_info(monkeypatch)
    assert _mlp_reason(*_mlp_shapes(), fuse_act=fuse_act) is None


@pytest.mark.parametrize(
    "weight_dtype", [jnp.float4_e2m1fn, jnp.float8_e4m3fn, jnp.int8]
)
@pytest.mark.parametrize("block_size", [256, 512, None])
def test_gmm_v2_mlp_admits_the_tested_weight_dtypes(
    monkeypatch, weight_dtype, block_size
):
    # The TPU bitwise tests cover each of these.
    _validation_tpu_info(monkeypatch)
    shapes = _mlp_shapes(weight_dtype=weight_dtype, block_size=block_size)
    assert _mlp_reason(*shapes) is None


def test_gmm_v2_mlp_refusals_name_the_input(monkeypatch):
    _validation_tpu_info(monkeypatch)
    w1, s1, w2, s2 = _mlp_shapes()
    assert _mlp_reason(w1, s1, w2, s2, fuse_act=None) == "no fused activation"
    assert _mlp_reason(w1, None, w2, s2) == "w1_scale is None"
    # Compact E4M3 block scales are block-16, applied before the matmul.
    compact = jax.ShapeDtypeStruct((8, 1024 // 16, 1024), jnp.uint8)
    assert _mlp_reason(w1, compact, w2, s2) == (
        "w1_scale holds compact E4M3 block scales"
    )
    w1, s1, w2, s2 = _mlp_shapes(block_size=16)
    assert _mlp_reason(w1, s1, w2, s2) == (
        "gate/up quant block size 16 is below the MXU column size 256"
    )
    w1, s1, w2, s2 = _mlp_shapes()
    assert _mlp_reason(w1, s1, w2, s2, num_parts=3) == (
        "intermediate size 512 splits unevenly in 3"
    )
    assert _mlp_reason(w1, s1, w2, s2, buckets=(24,)) == (
        "row bucket 24 is not a positive multiple of 16 rows"
    )
    assert _mlp_reason(w1, s1, w2, s2, tile_rows=0) == (
        "row bucket 0 is not a positive multiple of 16 rows"
    )
    three_d = jax.ShapeDtypeStruct((8, 4, 1024), jnp.float32)
    assert _mlp_reason(w1, three_d, w2, s2) == (
        "w1_scale has shape (8, 4, 1024), not [size_group, num_blocks, 1, n]"
    )
    assert _mlp_reason(w1, s1, w2, s2, down_parts=3) == (
        "output size 1024 splits unevenly in 3"
    )
    assert _mlp_reason(w1, s1, w2, s2, down_parts=8) == (
        "down part of 128 columns is not a multiple of the MXU column size 256"
    )
    assert _mlp_reason(w1, s1, w2, s2, num_parts=8) == (
        "gate/up part of 64 columns holds partial 256-wide interleaved blocks "
        "or 128-lane tiles"
    )
    # 128 rows of fp4 weights at these sizes give the gate/up kernel 128-row
    # tiles.
    assert _mlp_reason(w1, s1, w2, s2, tile_rows=48) == (
        "row tile 48 does not divide the gate/up row tile 128"
    )
    assert _mlp_reason(*_mlp_shapes(weight_dtype=jnp.float8_e5m2)) == (
        "gate/up weight dtype float8_e5m2 is not one of float4_e2m1fn, "
        "float8_e4m3fn, int8"
    )


def test_gmm_v2_mlp_row_tile_and_vmem_fit_both_projections(monkeypatch):
    """gmm_v2 tiles this gate/up projection in 256 rows but the down
    projection, whose 66560-wide tiles fill gmm_v2's VMEM budget, in 64: the
    fused kernel holds both projections' row tiles, so it takes 64 rows, and
    it refuses a VMEM limit below what it holds."""
    _validation_tpu_info(monkeypatch)
    w1, s1, w2, s2 = _mlp_shapes(size_k=256, size_inter=256, size_n=66560)
    lhs = jax.ShapeDtypeStruct((256, 256), jnp.bfloat16)
    sizes = jax.ShapeDtypeStruct((8,), jnp.int32)
    tiling = dict(fuse_act="silu", num_parts=1, down_parts=1, tile_rows=256)

    def configs(**kwargs):
        offset = jax.ShapeDtypeStruct((1,), jnp.int32)
        return make_mlp_configs(lhs, w1, s1, w2, s2, sizes, offset, **tiling, **kwargs)

    cfgs = configs()
    assert not isinstance(cfgs, str), cfgs
    assert (cfgs.up.tiles.tile_m, cfgs.down.tiles.tile_m) == (256, 64)
    assert cfgs.tile_m == 64
    # What gmm_v2_mlp allocates at these sizes (bf16 rows, fp4 weights, one
    # scale block along each K, one column part per projection, 64-row tiles of
    # 16 sublanes), plus the f32 accumulators of a full tile.
    tile_m, sub, size_k, inter, size_n = 64, 16, 256, 256, 66560
    allocated = {
        "w1 gate and up slots": 2 * size_k * inter // 2,
        "w1 scale slots": 2 * inter * 4,
        "w2 slots": inter * size_n // 2,
        "w2 scale slots": size_n * 4,
        "inter": tile_m * inter * 2,
        "partial_out": sub * size_n * 2,
        "lhs tiles": 2 * tile_m * size_k * 2,
        "out tiles": 2 * tile_m * size_n * 2,
        "accumulators": tile_m * (2 * inter + size_n) * 4,
    }
    need = mlp_vmem_bytes(cfgs)
    assert need == sum(allocated.values()) == 45_291_520
    assert not isinstance(configs(vmem_limit_bytes=need), str)
    refusal = f"the kernel holds {need} bytes in VMEM, over the limit of {need - 1}"
    assert configs(vmem_limit_bytes=need - 1) == refusal
    reason = mlp_unsupported_reason(
        lhs, w1, s1, w2, s2, sizes, **tiling, vmem_limit_bytes=need - 1
    )
    assert reason == refusal


def test_gmm_v2_mlp_scatter_vmem_counts_its_row_stages(monkeypatch):
    """gmm_v2_mlp_scatter holds `stage_slots` slots of output rows in place of
    gmm_v2_mlp's two output tiles (with the owner tail, slots of whole tokens'
    rows; with fp8 combine, fp8 route rows plus two slots of shared partials
    and sums), and with landing rows a tile of fp8 words, its bf16 rows and
    their scales in place of the two lhs tiles. A VMEM limit that fits 3
    slots refuses 4."""
    _validation_tpu_info(monkeypatch)
    size_k, inter, size_n = 4096, 512, 4096
    w1, s1, w2, s2 = _mlp_shapes(size_k=size_k, size_inter=inter, size_n=size_n)
    lhs = jax.ShapeDtypeStruct((256, size_k), jnp.bfloat16)
    sizes = jax.ShapeDtypeStruct((8,), jnp.int32)
    tiling = dict(fuse_act="silu", num_parts=2, down_parts=1, tile_rows=64)

    def configs(**kwargs):
        offset = jax.ShapeDtypeStruct((1,), jnp.int32)
        return make_mlp_configs(lhs, w1, s1, w2, s2, sizes, offset, **tiling, **kwargs)

    cfgs = configs()
    assert not isinstance(cfgs, str), cfgs
    assert cfgs.tile_m == 64
    plain, row = mlp_vmem_bytes(cfgs), size_n * 2
    out_tiles, lhs_tiles = 2 * 64 * row, 2 * 64 * size_k * 2
    assert mlp_vmem_bytes(cfgs, ScatterStage(2)) == plain
    assert mlp_vmem_bytes(cfgs, ScatterStage(5)) == plain + 3 * 64 * row
    # Top-10 owner tail with 4 shared rows per token: 15 rows per token, in
    # chunks of 4 tokens; past a tile, a slot holds one token's rows.
    tail = ScatterStage(3, (10, 4))
    assert tail.rows(64) == (4, 64, 20)
    assert ScatterStage(2, (40, 30)).rows(64) == (1, 71, 31)
    assert mlp_vmem_bytes(cfgs, tail) == plain - out_tiles + 3 * 64 * row
    fp8 = ScatterStage(3, (10, 4), fp8_combine=True)
    # With fp8 combine a slot holds only the route rows.
    assert ScatterStage(2, (40, 30), fp8_combine=True).rows(64) == (1, 64, 31)
    fp8_rows = 3 * 64 * 9 * size_n // 8 + 2 * 20 * row
    assert mlp_vmem_bytes(cfgs, fp8) == plain - out_tiles + fp8_rows
    wave = ScatterStage(3, wave=True)
    landing = 64 * size_k + 64 * size_k * 2 + 64 * 128 * 4
    assert mlp_vmem_bytes(cfgs, wave) == (
        plain - out_tiles + 3 * 64 * row - lhs_tiles + landing
    )
    need = mlp_vmem_bytes(cfgs, ScatterStage(3))
    refusal = (
        f"the kernel holds {need + 64 * row} bytes in VMEM, over the limit of {need}"
    )
    assert not isinstance(configs(vmem_limit_bytes=need, stage=ScatterStage(3)), str)
    assert configs(vmem_limit_bytes=need, stage=ScatterStage(4)) == refusal
    reason = mlp_unsupported_reason(
        lhs,
        w1,
        s1,
        w2,
        s2,
        sizes,
        **tiling,
        vmem_limit_bytes=need,
        stage=ScatterStage(4),
    )
    assert reason == refusal


def test_scatter_admission_counts_the_per_row_smem_tables(monkeypatch):
    """The scattering kernel keeps each row's destination member and row (and,
    on landing rows, its scale) in SMEM, which its VMEM count does not see:
    admission refuses rows whose tables pass half of a 1 MiB SMEM. The SC
    dispatch, the one caller without a row cap, takes at most 16 members x
    128 tokens x top-15 routes, whose tables fit."""
    _validation_tpu_info(monkeypatch)
    budget = 1024 * 1024 // 2
    assert scatter_smem_table_bytes(17, wave=False) == 2 * 4 * 32
    assert scatter_smem_table_bytes(16 * 128 * 15, wave=True) == 3 * 4 * 30720
    assert scatter_smem_table_bytes(16 * 128 * 15, wave=True) <= budget
    w1, s1, w2, s2 = _mlp_shapes()
    sizes = jax.ShapeDtypeStruct((w1.shape[0],), jnp.int32)

    def reason(rows):
        lhs = jax.ShapeDtypeStruct((rows, w1.shape[1]), jnp.bfloat16)
        return mlp_unsupported_reason(
            lhs, w1, s1, w2, s2, sizes, fuse_act="silu", stage=ScatterStage(3)
        )

    fits = budget // 8
    assert reason(fits) is None
    assert reason(fits + 16) == (
        f"gmm_v2_mlp_scatter's per-row tables take {(fits + 16) * 8} bytes of "
        f"SMEM for {fits + 16} rows, over {budget}"
    )
    # Without a stage (gmm_v2_mlp) the rows keep no SMEM tables.
    lhs = jax.ShapeDtypeStruct((fits + 16, w1.shape[1]), jnp.bfloat16)
    assert mlp_unsupported_reason(lhs, w1, s1, w2, s2, sizes, fuse_act="silu") is None


@pytest.mark.parametrize("w2_rows", [256, 768])
def test_gmm_v2_mlp_refuses_w2_rows_other_than_the_activation_width(
    monkeypatch, w2_rows
):
    # The kernel feeds the whole 512-column gate/up output to the down
    # projection, so it refuses a w2 with fewer rows (which the two calls take
    # by slicing that output) or more, and must not fail in gmm_v2's input
    # checks.
    _validation_tpu_info(monkeypatch)
    w1, s1, _, _ = _mlp_shapes()
    _, _, w2, s2 = _mlp_shapes(size_inter=w2_rows)
    assert _mlp_reason(w1, s1, w2, s2) == (
        f"w2 size_k={w2_rows} differs from the gate/up output size 512"
    )


def test_gmm_v2_mlp_refuses_weights_gmm_v2_splits_along_k(monkeypatch):
    """Experts whose K gmm_v2 splits into tiles, whose k sums the two calls
    add in another order."""
    _validation_tpu_info(monkeypatch)
    # Long K with a narrow intermediate: K splits once N is at its floor.
    assert _mlp_reason(*_mlp_shapes(size_k=65536, size_inter=256)) == (
        "gate/up tile_k=32768 splits size_k=65536"
    )


def test_gmm_v2_mlp_refuses_fp4_weights_gmm_v2_splits_along_n(monkeypatch):
    """fp4 experts whose gate/up N gmm_v2 splits into tiles, whose VMEM count
    takes 4 bits per weight; fp8 experts of the same shape pass that check and
    meet only the VMEM limit."""
    _validation_tpu_info(monkeypatch)
    wide = dict(size_k=8192, size_inter=4096)
    assert _mlp_reason(*_mlp_shapes(**wide)) == (
        "gate/up tile_n=2048 splits size_n=8192 of float4_e2m1fn weights"
    )
    fp8 = _mlp_shapes(**wide, weight_dtype=jnp.float8_e4m3fn)
    reason = _mlp_reason(*fp8)
    assert reason is not None and reason.startswith("the kernel holds ")
    assert _mlp_reason(*fp8, vmem_limit_bytes=1 << 30) is None


def test_gmm_v2_mlp_default_parts_hold_8_mib_of_weights(monkeypatch):
    """Without a part count the gate/up weights split into the fewest parts
    of at most 8 MiB that hold whole 128-lane tiles: 2 for fp4 experts at
    the decode shape, 4 for fp8 and int8, 1 for small experts; past every
    such count, the most parts that hold whole tiles."""
    _validation_tpu_info(monkeypatch)

    def parts(**kwargs):
        shapes = _mlp_shapes(**kwargs)
        num_groups, size_k, _ = shapes[0].shape
        cfgs = make_mlp_configs(
            jax.ShapeDtypeStruct((128, size_k), jnp.bfloat16),
            *shapes,
            jax.ShapeDtypeStruct((num_groups,), jnp.int32),
            jax.ShapeDtypeStruct((1,), jnp.int32),
            fuse_act="silu",
            num_parts=None,
            down_parts=1,
        )
        assert not isinstance(cfgs, str), cfgs
        return cfgs.num_parts

    decode = dict(num_groups=16, size_k=8192, size_inter=2048, size_n=8192)
    assert parts(**decode) == 2
    assert parts(**decode, weight_dtype=jnp.float8_e4m3fn) == 4
    assert parts(**decode, weight_dtype=jnp.int8) == 4
    assert parts() == 1
    # 12 MiB over 384 columns: 2 parts would hold half lane tiles.
    assert parts(size_k=16384, size_inter=384, weight_dtype=jnp.float8_e4m3fn) == 3

    def up(size_k, size_inter):
        return SimpleNamespace(
            out_size_n=size_inter,
            dims=SimpleNamespace(size_k=size_k, size_n=2 * size_inter),
            rhs_cfgs=SimpleNamespace(quant_dtype=None, dtype=jnp.float8_e4m3fn),
        )

    # 48 MiB over 384 columns: 6 parts of 8 MiB, but at most 3 whole tiles.
    assert default_mlp_parts(up(65536, 384)) == 3


def test_gmm_v2_mlp_takes_fp8_experts_at_the_decode_shape(monkeypatch):
    """At the Qwen3.8 decode shape gmm_v2 splits fp8 gate/up weights into
    1024-column tiles in 64 MiB of VMEM. The fused kernel takes the columns
    in its own parts, so it admits them while one expert's weights fit next
    to its row tiles, and its VMEM count refuses wider ones."""
    _validation_tpu_info(monkeypatch)
    fp8 = jnp.float8_e4m3fn
    size_k, inter, size_n = 8192, 2048, 8192
    shapes = _mlp_shapes(16, size_k, inter, size_n, weight_dtype=fp8)
    lhs = jax.ShapeDtypeStruct((3840, size_k), jnp.bfloat16)
    sizes = jax.ShapeDtypeStruct((16,), jnp.int32)
    offset = jax.ShapeDtypeStruct((1,), jnp.int32)
    cfgs = make_mlp_configs(
        lhs, *shapes, sizes, offset, fuse_act="silu", num_parts=2, down_parts=1
    )
    assert not isinstance(cfgs, str), cfgs
    assert cfgs.up.tiles.tile_n == 1024 and cfgs.up.tiles.tile_k == size_k
    assert cfgs.tile_m == 64 and cfgs.bucket_ms == (32, 64)
    tile_m, sub, part = 64, 16, inter // 2
    allocated = {
        "w1 gate and up slots": size_k * 2 * inter,
        "w1 scale slots": size_k // 256 * 2 * inter * 4,
        "w2 slots": inter * size_n,
        "w2 scale slots": inter // 256 * size_n * 4,
        "lhs tiles": 2 * tile_m * size_k * 2,
        "out tiles": 2 * tile_m * size_n * 2,
        "inter": tile_m * inter * 2,
        "partial_out": sub * size_n * 2,
        "accumulators": tile_m * (2 * part + size_n) * 4,
    }
    assert mlp_vmem_bytes(cfgs) == sum(allocated.values()) == 58_458_112
    # The served scatter form: 4 stage slots of fp8 combine rows with the
    # owner tail (top-10, 4 shared rows per token) on landing rows.
    served = ScatterStage(4, (10, 4), fp8_combine=True, wave=True)
    assert mlp_vmem_bytes(cfgs, served) == 58_884_096
    assert _mlp_reason(*shapes, stage=served) is None
    assert _mlp_reason(*shapes, maybe_quantize_lhs=False) is None
    # The default 4 parts hold half the gate/up accumulator columns.
    default = make_mlp_configs(
        lhs, *shapes, sizes, offset, fuse_act="silu", num_parts=None, down_parts=1
    )
    assert not isinstance(default, str) and default.num_parts == 4
    assert mlp_vmem_bytes(default) == 58_458_112 - tile_m * part * 4
    # Twice the intermediate: 64 MiB of gate/up weights per expert.
    wide = _mlp_shapes(16, size_k, 2 * inter, size_n, weight_dtype=fp8)
    reason = _mlp_reason(*wide)
    assert reason is not None and reason.startswith("the kernel holds ")
    assert reason.endswith(f"over the limit of {int(0.96 * 64 * 1024 * 1024)}")


def test_gmm_v2_mlp_refuses_packed_weights(monkeypatch):
    _validation_tpu_info(monkeypatch)
    struct = jax.ShapeDtypeStruct
    reason = mlp_unsupported_reason(
        struct((128, 1024), jnp.bfloat16),
        struct((8, 512, 1024), jnp.uint8),
        struct((8, 4, 1, 1024), jnp.float32),
        struct((8, 256, 1024), jnp.uint8),
        struct((8, 2, 1, 1024), jnp.float32),
        struct((8,), jnp.int32),
        fuse_act="silu",
        rhs_quant_dtype=jnp.dtype(jnp.float4_e2m1fn),
    )
    assert reason == "gate/up weights pack float4_e2m1fn in uint8"


def test_gmm_v2_mlp_argument_refusals_need_no_tpu_info(monkeypatch):
    # CPU callers of the MoE layer with unscaled weights must get an answer.
    def no_tpu_info():
        raise ValueError("Unsupported TPU device kind: cpu")

    monkeypatch.setattr(
        "vllm_torchtpu.models.qwen3_5.experimental.kernels.gmm_v2.pltpu.get_tpu_info",
        no_tpu_info,
    )
    w1, s1, w2, s2 = _mlp_shapes(weight_dtype=jnp.bfloat16)
    assert _mlp_reason(w1, None, w2, None) == "w1_scale is None"
    assert _mlp_reason(w1, s1, w2, None) == "w2_scale is None"
    assert _mlp_reason(w1, s1, w2, s2, fuse_act=None) == "no fused activation"


def test_gmm_v2_mlp_refuses_quantized_activations(monkeypatch):
    monkeypatch.setattr(
        "vllm_torchtpu.models.qwen3_5.experimental.kernels.gmm_v2.pltpu.get_tpu_info",
        lambda: SimpleNamespace(
            mxu_column_size=256,
            num_lanes=128,
            vmem_capacity_bytes=64 * 1024 * 1024,
            smem_capacity_bytes=1024 * 1024,
            fp8_ops_per_second=1,
            int8_ops_per_second=0,
            get_sublane_tiling=lambda dtype: 8
            * (32 // jax.dtypes.itemsize_bits(dtype)),
        ),
    )
    shapes = _mlp_shapes(weight_dtype=jnp.float8_e4m3fn)
    assert _mlp_reason(*shapes, maybe_quantize_lhs=True) == (
        "gate/up activations quantize to float8_e4m3fn"
    )
    assert _mlp_reason(*shapes, maybe_quantize_lhs=False) is None


def test_gmm_v2_mlp_raises_with_the_reason(monkeypatch):
    _validation_tpu_info(monkeypatch)
    w1, _, w2, s2 = (jnp.zeros(s.shape, s.dtype) for s in _mlp_shapes())
    compact = jnp.zeros((8, 1024 // 16, 1024), jnp.uint8)
    with pytest.raises(ValueError, match="w1_scale holds compact E4M3 block scales"):
        gmm_v2_mlp(
            jnp.zeros((128, 1024), jnp.bfloat16),
            w1,
            w2,
            jnp.zeros((8,), jnp.int32),
            compact,
            s2,
            fuse_act="silu",
            maybe_quantize_lhs=False,
        )
