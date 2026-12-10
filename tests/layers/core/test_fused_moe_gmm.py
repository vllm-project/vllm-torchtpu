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
"""Tests for the local-routing fused MoE GMM wrapper."""

import contextlib
import ctypes
import dataclasses
import functools
import gc
import types
from collections.abc import Iterator
from typing import NamedTuple
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental.pallas import tpu as pltpu
from jax.sharding import AbstractDevice, AbstractMesh, Mesh, use_abstract_mesh
from jax.sharding import PartitionSpec as P

import vllm_torchtpu.envs as envs
from vllm_torchtpu.kernels.megablox.gmm_v2 import apply_act_fn, gmm_v2, interleave_lane
from vllm_torchtpu.kernels.megablox.gmm_v2_mlp import (
    MlpOptions,
    MlpWeights,
    _mlp_vmem_bytes,
)
from vllm_torchtpu.kernels.megablox.gmm_v2_scatter import (
    SCATTER_FULL_COLLECTIVE_ID,
    SCATTER_ROW_SUBLANES,
    OwnerRouteTable,
    OwnerTailInputs,
    ScatterExtraInputs,
    ScatterOptions,
    _make_scatter_launch_plan,
)
from vllm_torchtpu.layers.core import fused_moe_gmm
from vllm_torchtpu.layers.core.fused_moe_gmm import (
    _MLP_KERNEL_MAX_ROWS,
    _ONEHOT_DECODE_CAP,
    ExpertMlpOptions,
    ExpertMlpWeights,
    LocalRoutesInputs,
    LocalRoutesOptions,
    PlannedScatterInputs,
    PlannedScatterOptions,
    ScatterMoESupportConfig,
    ScatterMoEWeights,
    ScatterRoutePlan,
    _onehot_local_routes_allowed,
    expert_mlp,
    fused_moe_func,
    fused_moe_scatter_planned,
    is_fp4_weight,
    moe_gmm,
    normalize_scale_4d,
    onehot_moe_local_routes,
    onehot_permute,
    prepare_routed_gmm_inputs,
    resolve_owner_output_mode,
    scatter_moe_supported,
)


@pytest.fixture(autouse=True, scope="module")
def _reclaim_cpu_lowering_cache() -> Iterator[None]:
    """Release JAX CPU lowering caches and glibc heap pages on module teardown."""
    yield
    if jax.default_backend() == "cpu":
        jax.clear_caches()
        gc.collect()
        with contextlib.suppress(OSError, AttributeError):
            ctypes.CDLL("libc.so.6").malloc_trim(0)


@pytest.mark.parametrize("version", ["v1", "v2", "v3"])
def test_select_ragged_gather_reduce(version):
    selected = fused_moe_gmm._select_ragged_gather_reduce(version)
    expected = getattr(fused_moe_gmm, f"ragged_gather_reduce_{version}")
    assert selected is expected


def test_ragged_gather_reduce_version_defaults_to_v2(monkeypatch):
    monkeypatch.delenv("RAGGED_GATHER_REDUCE_VERSION", raising=False)
    getter = envs.environment_variables["RAGGED_GATHER_REDUCE_VERSION"]
    assert getter() == "v2"


def test_ragged_gather_reduce_version_accepts_v3(monkeypatch):
    monkeypatch.setenv("RAGGED_GATHER_REDUCE_VERSION", "v3")
    getter = envs.environment_variables["RAGGED_GATHER_REDUCE_VERSION"]
    assert getter() == "v3"


def test_ragged_gather_reduce_uses_configured_version():
    expected = fused_moe_gmm._select_ragged_gather_reduce(
        envs.RAGGED_GATHER_REDUCE_VERSION
    )
    assert fused_moe_gmm.ragged_gather_reduce is expected


def test_owner_output_mode_defaults_to_off(monkeypatch):
    monkeypatch.delenv("TPU_MOE_OWNER_OUTPUT_MODE", raising=False)
    getter = envs.environment_variables["TPU_MOE_OWNER_OUTPUT_MODE"]
    assert getter() == "off"


@pytest.mark.parametrize("value", ["off", "on", "OFF", "ON"])
def test_owner_output_mode_accepts_off_and_on(monkeypatch, value):
    monkeypatch.setenv("TPU_MOE_OWNER_OUTPUT_MODE", value)
    getter = envs.environment_variables["TPU_MOE_OWNER_OUTPUT_MODE"]
    assert getter().lower() == value.lower()


def test_owner_output_mode_rejects_invalid_value(monkeypatch):
    monkeypatch.setenv("TPU_MOE_OWNER_OUTPUT_MODE", "auto")
    getter = envs.environment_variables["TPU_MOE_OWNER_OUTPUT_MODE"]
    with pytest.raises(ValueError, match="TPU_MOE_OWNER_OUTPUT_MODE"):
        getter()


@pytest.mark.parametrize("configured_version", ["v1", "v2", "v3"])
@pytest.mark.parametrize(
    "use_ep,use_sparse_core,threshold,dtype,hidden,topk,num_tokens,source_rows,sc_lanes,expected_path",
    [
        (True, True, 0, jnp.bfloat16, 4, 2, 2, None, 16, "ep"),
        (False, True, 0, jnp.bfloat16, 4096, 10, 2048, None, 16, "v3"),
        (False, True, 0, jnp.bfloat16, 4096, 10, 2047, None, 16, "v3"),
        (False, True, 0, jnp.bfloat16, 4096, 10, 64, None, 16, None),
        (False, True, 0, jnp.bfloat16, 4096, 10, 256, None, 16, None),
        (False, True, 0, jnp.bfloat16, 4096, 10, 511, None, 16, None),
        (False, True, 0, jnp.bfloat16, 4096, 10, 512, None, 16, "v3"),
        (False, True, 0, jnp.bfloat16, 4096, 10, 544, None, 16, None),
        (False, True, 0, jnp.bfloat16, 4096, 10, 682, None, 16, None),
        (False, True, 0, jnp.bfloat16, 4096, 10, 683, None, 16, "v3"),
        (False, True, 0, jnp.bfloat16, 4096, 10, 1025, None, 16, "v3"),
        (False, True, 0, jnp.bfloat16, 4096, 3, 512, 4096, 16, "v3"),
        (False, True, 0, jnp.bfloat16, 4096, 2, 1024, None, 16, None),
        (False, True, 0, jnp.bfloat16, 4096, 2, 1024, 2457, 16, None),
        (False, True, 0, jnp.bfloat16, 4096, 2, 1024, 2458, 16, "v3"),
        (False, True, 0, jnp.float32, 4096, 10, 2048, None, 16, None),
        (False, True, 20480, jnp.bfloat16, 4096, 10, 2048, None, 16, None),
        (False, True, 20481, jnp.bfloat16, 4096, 10, 2048, None, 16, None),
        (False, False, 0, jnp.bfloat16, 4096, 10, 2048, None, 16, None),
        (True, False, 0, jnp.bfloat16, 4, 2, 2, None, 16, None),
        (False, True, 0, jnp.float16, 4096, 10, 2048, None, 16, None),
        (False, True, 0, jnp.bfloat16, 512, 10, 1024, None, 16, None),
        (False, True, 0, jnp.bfloat16, 2048, 10, 1023, None, 16, None),
        (False, True, 0, jnp.bfloat16, 2048, 10, 1024, None, 16, "v3"),
        (False, True, 0, jnp.bfloat16, 2048, 10, 1100, None, 16, None),
        (False, True, 0, jnp.bfloat16, 2880, 4, 2048, None, 16, None),
        (False, True, 0, jnp.bfloat16, 4608, 10, 2048, None, 16, "v3"),
        (False, True, 0, jnp.bfloat16, 5120, 10, 255, None, 16, None),
        (False, True, 0, jnp.bfloat16, 5120, 10, 256, None, 16, "v3"),
        (False, True, 0, jnp.bfloat16, 5120, 10, 300, None, 16, None),
        (False, True, 0, jnp.bfloat16, 7168, 10, 2048, None, 16, "v3"),
        (False, True, 0, jnp.bfloat16, 4096, 1, 2048, None, 16, None),
        (False, True, 0, jnp.bfloat16, 4096, 1, 4096, None, 16, None),
        (False, True, 0, jnp.bfloat16, 4096, 2, 2048, None, 16, "v3"),
        (False, True, 0, jnp.bfloat16, 4096, 3, 2048, None, 16, "v3"),
        (False, True, 0, jnp.bfloat16, 4096, 4, 2048, None, 16, "v3"),
        (False, True, 0, jnp.bfloat16, 4096, 8, 2048, None, 16, None),
        (False, True, 0, jnp.bfloat16, 4096, 10, 2048, None, None, None),
        (False, True, 0, jnp.bfloat16, 4096, 10, 2048, None, 8, None),
        (False, True, 0, jnp.bfloat16, 4096, 10, 2048, None, "no-tpu-info", None),
        (False, True, 0, jnp.bfloat16, 4096, 10, 2048, 1 << 20, 16, "v3"),
        (False, True, 0, jnp.bfloat16, 4096, 10, 2048, (1 << 20) + 1, 16, None),
    ],
    ids=[
        "ep-selected",
        "tokens-2048",
        "tokens-2047",
        "tokens-64",
        "tokens-256",
        "tokens-511",
        "tokens-512",
        "tokens-544-half-padded",
        "tokens-682-half-padded",
        "tokens-683",
        "tokens-1025",
        "topk-3-tokens-512-padded",
        "topk-2-tensorcore-fallback",
        "source-below-vmem-cutoff",
        "source-above-vmem-cutoff",
        "fp32",
        "threshold-equal",
        "threshold-above",
        "sc-disabled",
        "ep-sc-disabled",
        "fp16",
        "width-512-below-alignment",
        "width-2048-tokens-1023",
        "width-2048-tokens-1024",
        "width-2048-tokens-1100-padded",
        "width-2880-unaligned",
        "width-4608",
        "width-5120-tokens-255",
        "width-5120-tokens-256",
        "width-5120-tokens-300-padded",
        "width-7168",
        "topk-1",
        "topk-1-large",
        "topk-2",
        "topk-3",
        "topk-4",
        "topk-8",
        "no-sc",
        "sc-lanes-8",
        "no-tpu-info",
        "source-limit",
        "source-over-limit",
    ],
)
def test_moe_gmm_uses_selected_ragged_gather_reduce(
    monkeypatch,
    configured_version,
    use_ep,
    use_sparse_core,
    threshold,
    dtype,
    hidden,
    topk,
    num_tokens,
    source_rows,
    sc_lanes,
    expected_path,
):
    routes = num_tokens * topk
    source_rows = routes if source_rows is None else source_rows
    indices = jnp.arange(routes, dtype=jnp.int32)
    weights = jnp.full((routes,), 0.125, dtype=jnp.bfloat16)
    valid = jnp.ones((routes,), dtype=jnp.bool_)
    sc_info = (
        None
        if sc_lanes in (None, "no-tpu-info")
        else types.SimpleNamespace(num_lanes=sc_lanes, num_cores=2, num_subcores=16)
    )

    def get_tpu_info():
        if sc_lanes == "no-tpu-info":
            raise ValueError("unsupported device kind")
        return types.SimpleNamespace(
            chip_version=pltpu.ChipVersion.TPU_7X,
            sparse_core=sc_info,
            num_lanes=128,
            vmem_capacity_bytes=64 << 20,
        )

    monkeypatch.setattr(fused_moe_gmm.pltpu, "get_tpu_info", get_tpu_info)
    monkeypatch.setattr(fused_moe_gmm, "get_packing_factor", lambda *args, **kwargs: 1)
    calls = []

    def fake_combine(path, *args, **kwargs):
        calls.append((path, args, kwargs))
        return jnp.full((num_tokens, hidden), 7, dtype=dtype)

    monkeypatch.setattr(
        fused_moe_gmm,
        f"ragged_gather_reduce_{configured_version}",
        lambda *args, **kwargs: fake_combine("ep", *args, **kwargs),
    )
    monkeypatch.setattr(
        fused_moe_gmm,
        "ragged_gather_reduce",
        fused_moe_gmm._select_ragged_gather_reduce(configured_version),
    )
    monkeypatch.setattr(
        fused_moe_gmm,
        "ragged_gather_reduce_v3",
        lambda *args, **kwargs: fake_combine("v3", *args, **kwargs),
    )

    def run(source):
        gmm_outputs = iter([jnp.ones((routes, 4), dtype=dtype), source])
        monkeypatch.setattr(
            fused_moe_gmm, "gmm_wrapper", lambda *args, **kwargs: next(gmm_outputs)
        )
        return fused_moe_gmm.moe_gmm(
            x=jnp.ones((routes, 4), dtype=dtype),
            w1=jnp.ones((1, 4, 4), dtype=dtype),
            w1_scale=None,
            w1_bias=None,
            w2=jnp.ones((1, 4, hidden), dtype=dtype),
            w2_scale=None,
            w2_bias=None,
            group_sizes=jnp.array([routes], dtype=jnp.int32),
            argsort_revert_indices=indices,
            topk_weights_flat=weights,
            valid_mask_flat=valid,
            token_indices_sorted=indices // topk,
            activation="silu",
            num_tokens=num_tokens,
            topk=topk,
            use_ep=use_ep,
            use_sparse_core=use_sparse_core,
            onehot_moe_permute_threshold=threshold,
        )

    # Abstract source shapes exercise the 20-bit boundary without allocating
    # a multi-gigabyte route tensor.
    actual = jax.eval_shape(run, jax.ShapeDtypeStruct((source_rows, hidden), dtype))
    assert actual.shape == (num_tokens, hidden)
    assert actual.dtype == dtype
    if expected_path is None:
        assert not calls
    else:
        assert len(calls) == 1
        path, args, kwargs = calls[0]
        assert path == expected_path
        assert kwargs["reduce_group_size"] == topk
        assert args[0].shape == (source_rows, hidden)
        np.testing.assert_array_equal(args[1], indices)
        np.testing.assert_array_equal(args[2], weights)
        np.testing.assert_array_equal(args[3], valid)


def _require_tpu() -> None:
    try:
        backend = jax.default_backend()
    except Exception as exc:
        pytest.fail(f"JAX TPU backend failed to initialize: {exc}")
    if backend != "tpu":
        pytest.fail(f"Expected JAX TPU backend, got {backend}.")


@pytest.mark.tpu_test
@pytest.mark.parametrize("masked", [False, True])
@pytest.mark.parametrize(
    "num_tokens,topk,hidden,uses_v3",
    [
        (64, 10, 4096, False),
        (256, 3, 4096, False),
        (512, 8, 4096, False),
        (511, 10, 4096, False),
        (512, 10, 4096, True),
        (544, 10, 4096, False),
        (704, 10, 4096, True),
        (1024, 2, 4096, False),
        (1024, 3, 4096, True),
        (2047, 2, 4096, True),
        (2047, 3, 4096, True),
        (2048, 10, 4096, True),
        (1023, 10, 2048, False),
        (1024, 10, 2048, True),
        (256, 10, 5120, True),
        (300, 10, 5120, False),
    ],
    ids=[
        "t64-k10",
        "t256-k3",
        "t512-k8",
        "t511-k10",
        "t512-k10",
        "t544-k10",
        "t704-k10",
        "t1024-k2",
        "t1024-k3",
        "t2047-k2",
        "t2047-k3",
        "t2048-k10",
        "t1023-k10-h2048",
        "t1024-k10-h2048",
        "t256-k10-h5120",
        "t300-k10-h5120",
    ],
)
def test_moe_gmm_non_ep_prefill_ragged_combine_matches_reference(
    monkeypatch, masked, num_tokens, topk, hidden, uses_v3
):
    _require_tpu()
    num_routes = num_tokens * topk
    # These route counts are coprime with 37, so the mapping is a permutation.
    rows = jnp.arange(num_routes, dtype=jnp.int32)
    indices = (rows * 37 + 11) % num_routes
    weights = jnp.full((num_routes,), 0.125, dtype=jnp.bfloat16)
    valid = jnp.ones((num_routes,), dtype=jnp.bool_)
    if masked:
        valid = (rows % 17 != 0) & (rows < num_routes - topk)
    source_valid = valid[jnp.argsort(indices)]
    source = ((rows[:, None] % 17) + (jnp.arange(hidden)[None, :] % 7) - 11).astype(
        jnp.bfloat16
    )
    source = jnp.where(source_valid[:, None], source, jnp.nan)
    gathered = source[indices]
    weighted = jnp.where(valid[:, None], gathered * weights[:, None], 0)
    expected = weighted.reshape(num_tokens, topk, hidden).sum(axis=1)

    gmm_outputs = iter([jnp.zeros((num_routes, 1), jnp.bfloat16), source])
    monkeypatch.setattr(
        fused_moe_gmm, "gmm_wrapper", lambda *args, **kwargs: next(gmm_outputs)
    )
    monkeypatch.setattr(fused_moe_gmm, "get_packing_factor", lambda *args, **kwargs: 1)
    calls = []

    combine_v3 = fused_moe_gmm.ragged_gather_reduce_v3

    def checked_combine(*args, **kwargs):
        calls.append(kwargs["reduce_group_size"])
        return combine_v3(*args, **kwargs)

    def unexpected_ep_combine(*args, **kwargs):
        pytest.fail("Non-EP prefill used the EP-configured combine")

    monkeypatch.setattr(fused_moe_gmm, "ragged_gather_reduce_v3", checked_combine)
    monkeypatch.setattr(fused_moe_gmm, "ragged_gather_reduce", unexpected_ep_combine)
    actual = moe_gmm(
        x=jnp.zeros((num_routes, 1), jnp.bfloat16),
        w1=jnp.zeros((1, 1, 1), jnp.bfloat16),
        w1_scale=None,
        w1_bias=None,
        w2=jnp.zeros((1, 1, hidden), jnp.bfloat16),
        w2_scale=None,
        w2_bias=None,
        group_sizes=jnp.array([num_routes], dtype=jnp.int32),
        argsort_revert_indices=indices,
        topk_weights_flat=weights,
        valid_mask_flat=valid,
        token_indices_sorted=jnp.argsort(indices) // topk,
        activation="silu",
        num_tokens=num_tokens,
        topk=topk,
        use_ep=False,
        use_sparse_core=True,
        onehot_moe_permute_threshold=512,
    )
    assert calls == ([topk] if uses_v3 else [])
    assert actual.dtype == jnp.bfloat16
    assert np.isfinite(np.asarray(actual)).all()
    np.testing.assert_array_equal(actual, expected)


def _reference_fused_moe(
    hidden_states, w1, w2, w1_bias, w2_bias, topk_weights, topk_ids, activation
):
    num_tokens, hidden_size = hidden_states.shape
    padded_hidden_size = w1.shape[1]

    hidden_states = jnp.pad(
        hidden_states, ((0, 0), (0, padded_hidden_size - hidden_size))
    )
    out = jnp.zeros((num_tokens, padded_hidden_size), dtype=jnp.float32)

    for token_id in range(num_tokens):
        token_out = jnp.zeros((padded_hidden_size,), dtype=jnp.float32)
        for expert_slot in range(topk_ids.shape[1]):
            expert_id = int(topk_ids[token_id, expert_slot])
            if expert_id < 0:
                continue

            gate_up = jnp.matmul(
                hidden_states[token_id].astype(jnp.float32),
                w1[expert_id].astype(jnp.float32),
            )
            if w1_bias is not None:
                gate_up = gate_up + w1_bias[expert_id, 0].astype(jnp.float32)

            gate, up = jnp.split(gate_up, 2, axis=-1)
            interleaved = interleave_lane(gate, up)
            activated = apply_act_fn(interleaved, activation)
            proj = jnp.matmul(
                activated.astype(jnp.float32), w2[expert_id].astype(jnp.float32)
            )
            if w2_bias is not None:
                proj = proj + w2_bias[expert_id, 0].astype(jnp.float32)

            token_out = (
                token_out
                + topk_weights[token_id, expert_slot].astype(jnp.float32) * proj
            )
        out = out.at[token_id].set(token_out)

    return out[:, :hidden_size].astype(hidden_states.dtype)


def test_prepare_routed_gmm_inputs_keeps_original_combine_metadata():
    hidden_states = jnp.arange(6, dtype=jnp.bfloat16).reshape(3, 2)
    topk_indices = jnp.array([[1, 0], [0, -1], [1, 0]], dtype=jnp.int32)
    topk_weights = jnp.array([[0.1, 0.2], [0.3, 0.0], [0.4, 0.5]], dtype=jnp.bfloat16)
    flat_indices = np.asarray(topk_indices).reshape(-1)
    valid = flat_indices >= 0
    sorted_indices_expected = np.argsort(
        np.where(valid, flat_indices, 2), kind="stable"
    )

    (
        _,
        group_sizes,
        argsort_revert_indices,
        topk_weights_flat,
        valid_mask,
        token_indices_sorted,
    ) = prepare_routed_gmm_inputs(
        hidden_states,
        topk_indices,
        topk_weights,
        local_num_experts=2,
        topk=2,
        use_ep=True,
        use_sparse_core=True,
        onehot_moe_permute_threshold=6,
    )

    np.testing.assert_array_equal(
        argsort_revert_indices,
        np.argsort(sorted_indices_expected, kind="stable"),
    )
    np.testing.assert_array_equal(
        topk_weights_flat, np.asarray(topk_weights).reshape(-1)
    )
    np.testing.assert_array_equal(valid_mask, valid)
    np.testing.assert_array_equal(token_indices_sorted, sorted_indices_expected // 2)
    np.testing.assert_array_equal(group_sizes, np.array([3, 2]))


@pytest.mark.parametrize(("mode", "owner_called"), [("on", True), ("off", False)])
def test_output_onehot_owner_kernel_respects_mode(mode, owner_called):
    x = jnp.zeros((4, 2), dtype=jnp.bfloat16)
    w1 = jnp.zeros((2, 2, 4), dtype=jnp.bfloat16)
    w2 = jnp.zeros((2, 2, 2), dtype=jnp.bfloat16)
    group_sizes = jnp.array([2, 2], dtype=jnp.int32)
    argsort_revert_indices = jnp.array([2, 0, 1, 3], dtype=jnp.int32)
    topk_weights_flat = jnp.array([0.1, 0.2, 0.3, 0.4], dtype=jnp.bfloat16)
    valid_mask = jnp.ones((4,), dtype=jnp.bool_)
    sorted_indices = jnp.array([1, 2, 0, 3], dtype=jnp.int32)
    token_indices_sorted = sorted_indices // 2
    gmm1_res = jnp.zeros((4, 2), dtype=jnp.bfloat16)
    gmm2_res = jnp.zeros((4, 2), dtype=jnp.bfloat16)
    expected = jnp.ones((2, 2), dtype=jnp.bfloat16)

    with (
        patch.object(
            envs,
            "TPU_MOE_OWNER_OUTPUT_MODE",
            mode,
        ),
        patch.object(
            fused_moe_gmm,
            "gmm_wrapper",
            side_effect=[gmm1_res, gmm2_res],
        ),
        patch.object(
            fused_moe_gmm,
            "can_use_blockwise_onehot_unpermute",
            return_value=True,
        ) as support_check,
        patch.object(
            fused_moe_gmm,
            "blockwise_onehot_unpermute",
            return_value=expected,
        ) as owner_kernel,
    ):
        actual = moe_gmm(
            x,
            w1,
            None,
            None,
            w2,
            None,
            None,
            group_sizes,
            argsort_revert_indices,
            topk_weights_flat,
            valid_mask,
            token_indices_sorted,
            activation="silu",
            num_tokens=2,
            topk=2,
            use_ep=True,
            use_sparse_core=True,
            onehot_moe_permute_threshold=4,
        )

    if not owner_called:
        np.testing.assert_array_equal(actual, jnp.zeros_like(expected))
        support_check.assert_not_called()
        owner_kernel.assert_not_called()
        return

    np.testing.assert_array_equal(actual, expected)
    support_check.assert_called_once()
    owner_kernel.assert_called_once()
    call = owner_kernel.call_args
    np.testing.assert_array_equal(call.args[0], gmm2_res)
    np.testing.assert_array_equal(call.args[1], sorted_indices // 2)
    np.testing.assert_array_equal(call.args[2], topk_weights_flat[sorted_indices])
    np.testing.assert_array_equal(call.args[3], np.array([4], dtype=np.int32))
    assert call.kwargs == {"num_tokens": 2}


@pytest.mark.tpu_test
def test_fused_moe_local_routing_matches_reference():
    _require_tpu()

    # Match the local EP shard contract used by Qwen3-Coder-30B-A3B:
    # hidden_size=2048, moe_intermediate_size=768, hidden_act=silu,
    # num_experts_per_tok=8. This wrapper consumes already-local expert ids, so
    # use the per-shard expert count (128 global experts / 8 EP shards = 16).
    num_tokens = 4
    hidden_size = 2048
    padded_hidden_size = 2048
    intermediate_size = 768
    num_experts = 16
    topk = 8
    key = jax.random.key(0)
    hidden_key, w1_key, w2_key, w1_bias_key, w2_bias_key = jax.random.split(key, 5)

    hidden_states = (
        jax.random.normal(hidden_key, (num_tokens, hidden_size), dtype=jnp.float32) / 10
    ).astype(jnp.bfloat16)
    w1 = (
        jax.random.normal(
            w1_key,
            (num_experts, padded_hidden_size, intermediate_size * 2),
            dtype=jnp.float32,
        )
        / 10
    ).astype(jnp.bfloat16)
    w2 = (
        jax.random.normal(
            w2_key,
            (num_experts, intermediate_size, padded_hidden_size),
            dtype=jnp.float32,
        )
        / 10
    ).astype(jnp.bfloat16)
    w1_bias = (
        jax.random.normal(
            w1_bias_key, (num_experts, 1, intermediate_size * 2), dtype=jnp.float32
        )
        / 10
    ).astype(jnp.bfloat16)
    w2_bias = (
        jax.random.normal(
            w2_bias_key, (num_experts, 1, padded_hidden_size), dtype=jnp.float32
        )
        / 10
    ).astype(jnp.bfloat16)

    topk_weights = jnp.array(
        [
            [0.30, 0.18, 0.14, 0.12, 0.10, 0.07, 0.05, 0.04],
            [0.22, 0.18, 0.16, 0.14, 0.11, 0.08, 0.06, 0.05],
            [0.25, 0.20, 0.15, 0.12, 0.10, 0.08, 0.06, 0.04],
            [0.28, 0.19, 0.15, 0.11, 0.09, 0.07, 0.06, 0.05],
        ],
        dtype=jnp.float32,
    )
    topk_ids = jnp.array(
        [
            [0, 2, 4, 6, 8, 10, 12, 14],
            [1, 3, 5, 7, 9, 11, 13, 15],
            [15, 13, 11, 9, 7, 5, 3, 1],
            [14, 12, 10, 8, 6, 4, 2, 0],
        ],
        dtype=jnp.int32,
    )

    expected = _reference_fused_moe(
        hidden_states, w1, w2, w1_bias, w2_bias, topk_weights, topk_ids, "silu"
    )
    actual = fused_moe_func(
        hidden_states=hidden_states,
        w1=w1,
        w2=w2,
        w1_scale=None,
        w2_scale=None,
        w1_bias=w1_bias,
        w2_bias=w2_bias,
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        topk=topk,
        activation="silu",
    )

    assert actual.dtype == hidden_states.dtype
    np.testing.assert_allclose(
        np.asarray(actual), np.asarray(expected), atol=1e-1, rtol=1e-1
    )


def _make_ep_inputs(num_local_experts, seed=0):
    """Synthesize one local shard's weights + per-token local topk_ids.

    Matches the megablox-friendly shapes used by
    test_fused_moe_local_routing_matches_reference so the kernel does not
    return NaN on tile-misaligned inputs.
    """
    num_tokens = 4
    hidden_size = 2048
    intermediate_size = 768
    topk = 8
    key = jax.random.key(seed)
    hk, w1k, w2k, b1k, b2k = jax.random.split(key, 5)
    hidden_states = (
        jax.random.normal(hk, (num_tokens, hidden_size), dtype=jnp.float32) / 10
    ).astype(jnp.bfloat16)
    w1 = (
        jax.random.normal(
            w1k,
            (num_local_experts, hidden_size, intermediate_size * 2),
            dtype=jnp.float32,
        )
        / 10
    ).astype(jnp.bfloat16)
    w2 = (
        jax.random.normal(
            w2k, (num_local_experts, intermediate_size, hidden_size), dtype=jnp.float32
        )
        / 10
    ).astype(jnp.bfloat16)
    w1_bias = (
        jax.random.normal(
            b1k, (num_local_experts, 1, intermediate_size * 2), dtype=jnp.float32
        )
        / 10
    ).astype(jnp.bfloat16)
    w2_bias = (
        jax.random.normal(b2k, (num_local_experts, 1, hidden_size), dtype=jnp.float32)
        / 10
    ).astype(jnp.bfloat16)
    topk_weights = jnp.array(
        [
            [0.30, 0.18, 0.14, 0.12, 0.10, 0.07, 0.05, 0.04],
            [0.22, 0.18, 0.16, 0.14, 0.11, 0.08, 0.06, 0.05],
            [0.25, 0.20, 0.15, 0.12, 0.10, 0.08, 0.06, 0.04],
            [0.28, 0.19, 0.15, 0.11, 0.09, 0.07, 0.06, 0.05],
        ],
        dtype=jnp.float32,
    )
    # Local ids stay in [0, num_local_experts); distinct per slot to exercise
    # the full local shard.
    base = jnp.array([0, 2, 4, 6, 8, 10, 12, 14], dtype=jnp.int32)
    local_ids = (
        jnp.stack(
            [
                base,
                base + 1,
                (base + 1)[::-1],
                base[::-1],
            ]
        )
        % num_local_experts
    )
    return (hidden_states, w1, w2, w1_bias, w2_bias, topk_weights, local_ids, topk)


@pytest.mark.tpu_test
@pytest.mark.parametrize(
    "num_local_experts,experts_start",
    [
        (16, 0),  # rank 0: experts_start == 0 must behave like the legacy path
        (16, 32),  # rank 2 of 8-way EP (Qwen3-30B shape: 128 / 8 = 16 local)
        (20, 60),  # rank 3 of 8-way EP (Qwen3-480B-FP8 shape: 160 / 8 = 20 local)
    ],
)
def test_fused_moe_global_id_remap_matches_local(num_local_experts, experts_start):
    """Global ids + experts_start must produce the same output as local ids."""
    _require_tpu()
    (hidden_states, w1, w2, w1_bias, w2_bias, topk_weights, local_ids, topk) = (
        _make_ep_inputs(num_local_experts)
    )
    global_ids = local_ids + experts_start
    expected = fused_moe_func(
        hidden_states=hidden_states,
        w1=w1,
        w2=w2,
        w1_scale=None,
        w2_scale=None,
        w1_bias=w1_bias,
        w2_bias=w2_bias,
        topk_weights=topk_weights,
        topk_ids=local_ids,
        topk=topk,
        activation="silu",
        use_ep=True,
    )
    actual = fused_moe_func(
        hidden_states=hidden_states,
        w1=w1,
        w2=w2,
        w1_scale=None,
        w2_scale=None,
        w1_bias=w1_bias,
        w2_bias=w2_bias,
        topk_weights=topk_weights,
        topk_ids=global_ids,
        experts_start=experts_start,
        topk=topk,
        activation="silu",
        use_ep=True,
    )
    np.testing.assert_allclose(
        np.asarray(actual), np.asarray(expected), atol=1e-1, rtol=1e-1
    )


@pytest.mark.tpu_test
def test_fused_moe_global_id_remap_masks_out_of_range():
    """Non-local global ids must contribute zero (range check + jnp.where)."""
    _require_tpu()
    num_local_experts, experts_start = 16, 32
    (hidden_states, w1, w2, w1_bias, w2_bias, topk_weights, local_ids, topk) = (
        _make_ep_inputs(num_local_experts)
    )
    global_ids = local_ids + experts_start
    # Token 0 slot 0: below shard (-> masked). Token 1 slot 1: above shard.
    global_ids = global_ids.at[0, 0].set(experts_start - 1)
    global_ids = global_ids.at[1, 1].set(experts_start + num_local_experts)
    # Reference: same call but with the offending weights pre-zeroed.
    masked_weights = topk_weights.at[0, 0].set(0.0).at[1, 1].set(0.0)
    expected = fused_moe_func(
        hidden_states=hidden_states,
        w1=w1,
        w2=w2,
        w1_scale=None,
        w2_scale=None,
        w1_bias=w1_bias,
        w2_bias=w2_bias,
        topk_weights=masked_weights,
        topk_ids=local_ids,
        topk=topk,
        activation="silu",
        use_ep=True,
    )
    actual = fused_moe_func(
        hidden_states=hidden_states,
        w1=w1,
        w2=w2,
        w1_scale=None,
        w2_scale=None,
        w1_bias=w1_bias,
        w2_bias=w2_bias,
        topk_weights=topk_weights,
        topk_ids=global_ids,
        experts_start=experts_start,
        topk=topk,
        activation="silu",
        use_ep=True,
    )
    np.testing.assert_allclose(
        np.asarray(actual), np.asarray(expected), atol=1e-1, rtol=1e-1
    )


def _row_mask_inputs(num_tokens, num_valid, seed=0):
    """Local MoE inputs (16 experts, hidden 2048, top-8) with padded rows.

    Rows ``[num_valid, num_tokens)`` are padding: their hidden states are
    perturbed and their routing weights stay non-zero, so only the boolean
    padding mask can exclude them. Real row 0 carries a zero gate, which stock
    dispatch keeps.
    """
    num_experts, hidden_size, intermediate_size, topk = 16, 2048, 768, 8
    hk, pk, w1k, w2k, gk = jax.random.split(jax.random.key(seed), 5)
    real = jax.random.normal(hk, (num_tokens, hidden_size), dtype=jnp.float32) / 10
    perturbed = jax.random.normal(pk, (num_tokens, hidden_size), dtype=jnp.float32) * 5
    is_padding = jnp.arange(num_tokens)[:, None] >= num_valid
    hidden_states = jnp.where(is_padding, perturbed, real).astype(jnp.bfloat16)
    w1 = (
        jax.random.normal(
            w1k, (num_experts, hidden_size, intermediate_size * 2), dtype=jnp.float32
        )
        / 10
    ).astype(jnp.bfloat16)
    w2 = (
        jax.random.normal(
            w2k, (num_experts, intermediate_size, hidden_size), dtype=jnp.float32
        )
        / 10
    ).astype(jnp.bfloat16)
    # Distinct experts per row: (row + 2 * slot) % 16 over the 8 slots.
    rows = jnp.arange(num_tokens, dtype=jnp.int32)[:, None]
    topk_ids = (rows + 2 * jnp.arange(topk, dtype=jnp.int32)[None, :]) % num_experts
    topk_weights = jax.random.uniform(gk, (num_tokens, topk), minval=0.05, maxval=0.3)
    if num_valid > 0:
        topk_weights = topk_weights.at[0, 0].set(0.0)
    return hidden_states, w1, w2, topk_weights, topk_ids, topk


def _run_row_mask(hidden_states, w1, w2, topk_weights, topk_ids, topk, num_valid):
    # row_info goes in positionally after experts_start, as the custom op
    # passes it.
    is_padding = jnp.arange(hidden_states.shape[0], dtype=jnp.int32) >= num_valid
    return fused_moe_func(
        hidden_states,
        w1,
        w2,
        None,
        None,
        None,
        None,
        topk_weights,
        topk_ids,
        None,
        is_padding,
        topk=topk,
        activation="silu",
        skip_padded_tokens=True,
    )


def _check_row_mask_output(row_mask, stock, num_valid):
    row_mask, stock = np.asarray(row_mask), np.asarray(stock)
    np.testing.assert_array_equal(row_mask[:num_valid], stock[:num_valid])
    np.testing.assert_array_equal(
        row_mask[num_valid:], np.zeros_like(row_mask[num_valid:])
    )
    if num_valid < stock.shape[0]:
        # The padded rows produce output on the stock path, so a filter that
        # kept them would fail the check above.
        assert np.abs(stock[num_valid:].astype(np.float32)).max() > 0


@pytest.mark.tpu_test
@pytest.mark.parametrize(
    "num_tokens,num_valid", [(16, 0), (16, 1), (16, 9), (16, 16), (32, 17)]
)
def test_fused_moe_row_mask_matches_stock_on_real_rows(num_tokens, num_valid):
    """The row-mask filter leaves real rows bit-identical to stock and drops
    the padded rows, whose gates are non-zero."""
    _require_tpu()
    hidden_states, w1, w2, topk_weights, topk_ids, topk = _row_mask_inputs(
        num_tokens, num_valid
    )
    stock = fused_moe_func(
        hidden_states,
        w1,
        w2,
        None,
        None,
        None,
        None,
        topk_weights,
        topk_ids,
        topk=topk,
        activation="silu",
    )
    row_mask = _run_row_mask(
        hidden_states, w1, w2, topk_weights, topk_ids, topk, num_valid
    )
    _check_row_mask_output(row_mask, stock, num_valid)


@pytest.mark.tpu_test
def test_fused_moe_row_mask_skips_dense_expert_path(monkeypatch):
    """With the dense-expert decode path admitted, the row-mask filter still
    takes the routed path, the only one that applies it."""
    _require_tpu()
    num_tokens, num_valid = 8, 5
    hidden_states, w1, w2, topk_weights, topk_ids, topk = _row_mask_inputs(
        num_tokens, num_valid
    )
    stock = fused_moe_func(
        hidden_states,
        w1,
        w2,
        None,
        None,
        None,
        None,
        topk_weights,
        topk_ids,
        topk=topk,
        activation="silu",
    )

    def forbidden(*args, **kwargs):
        pytest.fail("the row-mask filter took the dense-expert path")

    monkeypatch.setattr(fused_moe_gmm, "_DENSE_EXPERT_THRESHOLD", 1024)
    monkeypatch.setattr(fused_moe_gmm, "can_use_dense_expert", lambda *a, **k: True)
    monkeypatch.setattr(fused_moe_gmm, "dense_expert_moe", forbidden)
    # The path is chosen at trace time; drop traces cached without the patch.
    jax.clear_caches()
    row_mask = _run_row_mask(
        hidden_states, w1, w2, topk_weights, topk_ids, topk, num_valid
    )
    _check_row_mask_output(row_mask, stock, num_valid)


@pytest.mark.tpu_test
@pytest.mark.parametrize("owner_output_mode", ["off", "on"])
def test_fused_moe_onehot_path_keeps_nan_token_local(owner_output_mode):
    """A NaN token must not reach other tokens through the one-hot permute and
    unpermute matmuls (0 * NaN == NaN)."""
    _require_tpu()
    (hidden_states, w1, w2, w1_bias, w2_bias, topk_weights, local_ids, topk) = (
        _make_ep_inputs(16)
    )
    kwargs = dict(
        w1=w1,
        w2=w2,
        w1_scale=None,
        w2_scale=None,
        w1_bias=w1_bias,
        w2_bias=w2_bias,
        topk_ids=local_ids,
        topk=topk,
        activation="silu",
        use_ep=True,
        use_sparse_core=True,
        # 4 tokens x top-8 routes stay under this, so both matmuls are one-hot.
        onehot_moe_permute_threshold=1024,
    )
    # The mode is read at trace time; drop traces cached under the other mode.
    jax.clear_caches()
    with patch.object(envs, "TPU_MOE_OWNER_OUTPUT_MODE", owner_output_mode):
        expected = fused_moe_func(
            hidden_states=hidden_states, topk_weights=topk_weights, **kwargs
        )
        # A NaN hidden state also makes that token's router weights NaN.
        actual = fused_moe_func(
            hidden_states=hidden_states.at[1].set(jnp.nan),
            topk_weights=topk_weights.at[1].set(jnp.nan),
            **kwargs,
        )

    others = np.array([0, 2, 3])
    np.testing.assert_allclose(
        np.asarray(actual)[others], np.asarray(expected)[others], atol=1e-1, rtol=1e-1
    )


@pytest.mark.tpu_test
def test_fused_moe_func_int4_packed_matches_reference():
    _require_tpu()

    num_tokens = 4
    hidden_size = 512
    logical_k = 512
    storage_k = logical_k // 8
    intermediate_size = 256
    intermediate_size_storage = intermediate_size // 8
    num_experts = 4
    topk = 2
    key = jax.random.key(0)

    hidden_states = jax.random.uniform(
        key, (num_tokens, hidden_size), dtype=jnp.bfloat16, minval=-1, maxval=1
    )
    topk_weights = jax.random.uniform(
        key, (num_tokens, topk), dtype=jnp.float32, minval=0.1, maxval=0.9
    )
    topk_weights = topk_weights / topk_weights.sum(axis=-1, keepdims=True)
    topk_ids = jax.random.randint(key, (num_tokens, topk), minval=0, maxval=num_experts)

    w1_key, w2_key = jax.random.split(key)
    w1_raw = jax.random.uniform(
        w1_key,
        (num_experts, logical_k, intermediate_size * 2),
        dtype=jnp.bfloat16,
        minval=-1,
        maxval=1,
    )
    w2_raw = jax.random.uniform(
        w2_key,
        (num_experts, intermediate_size, hidden_size),
        dtype=jnp.bfloat16,
        minval=-1,
        maxval=1,
    )

    def quantize_to_int4(x, axis, block_size):
        max_val = 7
        min_val = -8
        orig_shape = x.shape
        blocked_shape = orig_shape[:axis] + (-1, block_size) + orig_shape[axis + 1 :]
        x_blocked = x.reshape(blocked_shape)
        x_blocked_abs_max = jnp.max(jnp.abs(x_blocked), axis=axis + 1, keepdims=True)
        scale = x_blocked_abs_max / max_val
        x_blocked_q = jnp.clip(x_blocked / scale, min_val, max_val).astype(jnp.int32)
        x_q = x_blocked_q.reshape(orig_shape)
        scale = scale.squeeze(axis=axis + 1).astype(jnp.bfloat16)
        return x_q, scale

    w1_int4, w1_scale = quantize_to_int4(w1_raw, axis=1, block_size=64)
    w2_int4, w2_scale = quantize_to_int4(w2_raw, axis=1, block_size=64)

    w1_scale = jnp.expand_dims(w1_scale, axis=2)
    w2_scale = jnp.expand_dims(w2_scale, axis=2)

    w1_scale_tiled = jnp.repeat(w1_scale, 64, axis=1).squeeze(axis=2)
    w1_dequantized = w1_int4.astype(jnp.bfloat16) * w1_scale_tiled

    w2_scale_tiled = jnp.repeat(w2_scale, 64, axis=1).squeeze(axis=2)
    w2_dequantized = w2_int4.astype(jnp.bfloat16) * w2_scale_tiled

    expected = _reference_fused_moe(
        hidden_states,
        w1_dequantized,
        w2_dequantized,
        w1_bias=None,
        w2_bias=None,
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        activation="silu",
    )

    def pack_int4(x_int4, num_exp, storage_dim, out_dim):
        x_uint4 = (x_int4 + 8) & 0x0F
        x_reshaped = x_uint4.reshape(num_exp, storage_dim, 8, out_dim)
        shifts = jnp.arange(8, dtype=jnp.int32) * 4
        shifted = x_reshaped << shifts[None, None, :, None]
        x_packed = jnp.sum(shifted, axis=2).astype(jnp.int32)
        INT4_SIGN_XOR = -2004318072
        return x_packed ^ INT4_SIGN_XOR

    w1_packed = pack_int4(w1_int4, num_experts, storage_k, intermediate_size * 2)
    w2_packed = pack_int4(w2_int4, num_experts, intermediate_size_storage, hidden_size)

    actual = fused_moe_func(
        hidden_states=hidden_states,
        w1=w1_packed,
        w2=w2_packed,
        w1_scale=w1_scale,
        w2_scale=w2_scale,
        w1_bias=None,
        w2_bias=None,
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        topk=topk,
        activation="silu",
        rhs_quant_dtype=jnp.int4,
    )

    np.testing.assert_allclose(
        np.asarray(actual), np.asarray(expected), atol=8.0, rtol=3e-1
    )


def _unfused_silu_and_mul_moe(hidden_states, w1, w2, topk_weights, topk_ids):
    """Unfused bfloat16 MoE: w13 GEMM -> bfloat16 -> SiluAndMul -> w2 GEMM ->
    bfloat16, then the float32 top-k combine."""
    num_tokens, topk = topk_ids.shape
    ids = topk_ids.reshape(-1)
    x = jnp.repeat(hidden_states, topk, axis=0).astype(jnp.float32)
    gate_up = jnp.einsum(
        "rk,rkn->rn",
        x,
        w1[ids].astype(jnp.float32),
        precision=jax.lax.Precision.HIGHEST,
    ).astype(jnp.bfloat16)
    gate, up = jnp.split(gate_up, 2, axis=-1)
    act = jax.nn.silu(gate.astype(jnp.float32)).astype(jnp.bfloat16) * up
    down = jnp.einsum(
        "rk,rkn->rn",
        act.astype(jnp.float32),
        w2[ids].astype(jnp.float32),
        precision=jax.lax.Precision.HIGHEST,
    ).astype(jnp.bfloat16)
    weighted = down.astype(jnp.float32) * topk_weights.reshape(-1, 1)
    return weighted.reshape(num_tokens, topk, -1).sum(axis=1).astype(jnp.bfloat16)


@pytest.mark.tpu_test
def test_fused_moe_func_silu_bf16_matches_unfused_silu_and_mul():
    """With float32 top-k weights, activation="silu_bf16" reproduces the
    unfused bfloat16 SiluAndMul MoE, and "silu_bf16" reaches gmm_v2."""
    _require_tpu()

    num_tokens, hidden, inter, num_experts, topk = 64, 512, 256, 8, 2
    k_h, k_r, k_w1, k_w2 = jax.random.split(jax.random.key(1100), 4)
    hidden_states = jax.random.normal(k_h, (num_tokens, hidden), jnp.bfloat16)
    w1 = (
        jax.random.normal(k_w1, (num_experts, hidden, 2 * inter)) * hidden**-0.5
    ).astype(jnp.bfloat16)
    w2 = (jax.random.normal(k_w2, (num_experts, inter, hidden)) * inter**-0.5).astype(
        jnp.bfloat16
    )
    scores = jax.nn.softmax(jax.random.normal(k_r, (num_tokens, num_experts)))
    topk_weights, topk_ids = jax.lax.top_k(scores, topk)
    topk_weights = topk_weights / topk_weights.sum(axis=-1, keepdims=True)
    topk_ids = topk_ids.astype(jnp.int32)
    expected = np.asarray(
        _unfused_silu_and_mul_moe(hidden_states, w1, w2, topk_weights, topk_ids)
    )

    args = (hidden_states, w1, w2, None, None, None, None, topk_weights, topk_ids)
    kwargs = dict(
        topk=topk, use_ep=False, use_sparse_core=False, topk_weights_float32=True
    )
    fused_moe_func.clear_cache()
    try:
        hlo = fused_moe_func.lower(*args, activation="silu_bf16", **kwargs).as_text()
        assert "act_silu_bf16" in hlo
        silu_bf16 = np.asarray(fused_moe_func(*args, activation="silu_bf16", **kwargs))
        silu = np.asarray(fused_moe_func(*args, activation="silu", **kwargs))
    finally:
        fused_moe_func.clear_cache()

    # Every element within 2 bfloat16 ULPs; most are bit-equal.
    assert np.isfinite(silu_bf16.astype(np.float32)).all()
    np.testing.assert_allclose(
        silu_bf16.astype(np.float32),
        expected.astype(np.float32),
        rtol=2**-6,
        atol=2**-10,
    )
    bf16_equal = np.mean(silu_bf16 == expected)
    fp32_equal = np.mean(silu == expected)
    assert bf16_equal > 0.99, (bf16_equal, fp32_equal)
    # Reverting to float32 intermediates must fail the check above.
    assert fp32_equal < 0.9, (bf16_equal, fp32_equal)


@pytest.mark.tpu_test
def test_fused_moe_func_topk_weights_dtype_follows_the_setting():
    """The setting, not the incoming dtype, picks the combine dtype: float32
    weights from a custom routing function are rounded to the activation dtype
    when it is off, and bfloat16 weights are combined in float32 when on."""
    _require_tpu()

    num_tokens, hidden, inter, num_experts, topk = 64, 512, 256, 8, 2
    k_h, k_r, k_w1, k_w2 = jax.random.split(jax.random.key(7), 4)
    hidden_states = jax.random.normal(k_h, (num_tokens, hidden), jnp.bfloat16)
    w1 = (jax.random.normal(k_w1, (num_experts, hidden, 2 * inter)) * 0.05).astype(
        jnp.bfloat16
    )
    w2 = (jax.random.normal(k_w2, (num_experts, inter, hidden)) * 0.05).astype(
        jnp.bfloat16
    )
    scores = jax.nn.softmax(jax.random.normal(k_r, (num_tokens, num_experts)))
    weights_f32, topk_ids = jax.lax.top_k(scores, topk)
    topk_ids = topk_ids.astype(jnp.int32)
    weights_bf16 = weights_f32.astype(jnp.bfloat16)

    def run(weights, topk_weights_float32):
        return np.asarray(
            fused_moe_func(
                hidden_states,
                w1,
                w2,
                None,
                None,
                None,
                None,
                weights,
                topk_ids,
                topk=topk,
                use_ep=False,
                use_sparse_core=False,
                topk_weights_float32=topk_weights_float32,
            )
        )

    np.testing.assert_array_equal(run(weights_f32, False), run(weights_bf16, False))
    np.testing.assert_array_equal(
        run(weights_bf16, True), run(weights_bf16.astype(jnp.float32), True)
    )


def _fake_tpu_info(sparse_core):
    # A chip the SparseCore kernels are validated on; only the SparseCore
    # geometry varies across these tests.
    return types.SimpleNamespace(
        chip_version=pltpu.ChipVersion.TPU_7X, sparse_core=sparse_core
    )


def _fake_sc_info(num_lanes, num_cores, num_subcores):
    return types.SimpleNamespace(
        num_lanes=num_lanes, num_cores=num_cores, num_subcores=num_subcores
    )


def test_onehot_threshold_env_parsing(monkeypatch):
    getter = envs.environment_variables["ONEHOT_MOE_PERMUTE_THRESHOLD"]
    monkeypatch.delenv("ONEHOT_MOE_PERMUTE_THRESHOLD", raising=False)
    assert getter() is None
    monkeypatch.setenv("ONEHOT_MOE_PERMUTE_THRESHOLD", "")
    assert getter() is None
    monkeypatch.setenv("ONEHOT_MOE_PERMUTE_THRESHOLD", "-1")
    assert getter() == -1


def test_onehot_threshold_explicit_env_skips_tpu_info(monkeypatch):
    def _fail():
        raise AssertionError("get_tpu_info must not be called")

    monkeypatch.setattr(fused_moe_gmm.pltpu, "get_tpu_info", _fail)
    monkeypatch.setattr(envs, "ONEHOT_MOE_PERMUTE_THRESHOLD", 0, raising=False)
    assert fused_moe_gmm.resolve_onehot_permute_threshold() == 0


@pytest.mark.parametrize("explicit", [None, -1])
def test_onehot_threshold_auto_is_one_below_real_blocks(monkeypatch, explicit):
    monkeypatch.setattr(envs, "ONEHOT_MOE_PERMUTE_THRESHOLD", explicit, raising=False)
    # 16 lanes x 2 cores x 16 subcores = 512-row block (v7x geometry) and a
    # 256-row block (v6e) both sit at or below the cap, so block - 1 wins:
    # a full block stays on the SparseCore path. None and -1 both select
    # auto.
    for sc_info, expected in (
        (_fake_sc_info(16, 2, 16), 511),
        (_fake_sc_info(8, 2, 16), 255),
    ):
        monkeypatch.setattr(
            fused_moe_gmm.pltpu,
            "get_tpu_info",
            lambda info=sc_info: _fake_tpu_info(info),
        )
        assert fused_moe_gmm.resolve_onehot_permute_threshold() == expected


def test_onehot_threshold_auto_caps_oversized_block(monkeypatch):
    monkeypatch.setattr(envs, "ONEHOT_MOE_PERMUTE_THRESHOLD", None, raising=False)
    # A hypothetical 1024-row block exceeds the cap, so the cap wins.
    monkeypatch.setattr(
        fused_moe_gmm.pltpu,
        "get_tpu_info",
        lambda: _fake_tpu_info(_fake_sc_info(32, 2, 16)),
    )
    assert fused_moe_gmm.resolve_onehot_permute_threshold() == 512


def test_onehot_threshold_auto_zero_without_sparse_core(monkeypatch):
    monkeypatch.setattr(envs, "ONEHOT_MOE_PERMUTE_THRESHOLD", None, raising=False)
    monkeypatch.setattr(
        fused_moe_gmm.pltpu, "get_tpu_info", lambda: _fake_tpu_info(None)
    )
    assert fused_moe_gmm.resolve_onehot_permute_threshold() == 0


def test_onehot_threshold_auto_zero_for_unvalidated_sparse_core_chip(monkeypatch):
    monkeypatch.setattr(envs, "ONEHOT_MOE_PERMUTE_THRESHOLD", None, raising=False)
    # TPU8i reports a SparseCore, but the SparseCore gather/reduce kernels are
    # not validated on it, so the one-hot path is off.
    info = pltpu.get_tpu_info_for_chip(pltpu.ChipVersion.TPU_8I, 1)
    assert info.sparse_core is not None
    monkeypatch.setattr(fused_moe_gmm.pltpu, "get_tpu_info", lambda: info)
    assert fused_moe_gmm.resolve_onehot_permute_threshold() == 0


def test_onehot_threshold_auto_zero_on_non_tpu_host(monkeypatch):
    monkeypatch.setattr(envs, "ONEHOT_MOE_PERMUTE_THRESHOLD", None, raising=False)

    def _raise():
        raise ValueError("Unsupported TPU device kind: cpu")

    monkeypatch.setattr(fused_moe_gmm.pltpu, "get_tpu_info", _raise)
    assert fused_moe_gmm.resolve_onehot_permute_threshold() == 0


def test_prepare_routed_onehot_permute_matches_plain_gather():
    num_tokens, topk, hidden = 4, 2, 8
    hidden_states = (
        (jnp.arange(num_tokens * hidden, dtype=jnp.float32) / 7)
        .reshape(num_tokens, hidden)
        .astype(jnp.bfloat16)
    )
    # -1 marks non-local experts (EP mask path).
    topk_indices = jnp.array([[0, 1], [1, -1], [2, 0], [-1, 3]], dtype=jnp.int32)
    topk_weights = jnp.full((num_tokens, topk), 0.5, dtype=jnp.float32)

    common = dict(local_num_experts=4, topk=topk, use_ep=True)
    onehot_out = fused_moe_gmm.prepare_routed_gmm_inputs(
        hidden_states,
        topk_indices,
        topk_weights,
        use_sparse_core=True,
        onehot_moe_permute_threshold=num_tokens * topk,
        **common,
    )
    plain_out = fused_moe_gmm.prepare_routed_gmm_inputs(
        hidden_states,
        topk_indices,
        topk_weights,
        use_sparse_core=False,
        onehot_moe_permute_threshold=0,
        **common,
    )

    # Each one-hot row selects exactly one token, so the permuted activations
    # match the plain gather bit-for-bit and the routing metadata is shared.
    for got, want in zip(onehot_out, plain_out):
        np.testing.assert_array_equal(np.asarray(got), np.asarray(want))


@pytest.fixture
def plain_ragged_gather(monkeypatch):
    """Swap the SparseCore `ragged_gather_v2` for the plain gather it falls
    back to on a host without SparseCore, so the EP ragged permute gives the
    same rows on any host."""
    monkeypatch.setattr(
        fused_moe_gmm,
        "ragged_gather_v2",
        lambda x, indices, _starts, _counts: x[indices],
    )


@pytest.mark.usefixtures("plain_ragged_gather")
def test_prepare_routed_ragged_permute_falls_back_past_the_counting_sort_block(
    monkeypatch,
):
    """Every expert local to one rank (EP under a tp=1 pipeline stage) gives
    513 sort buckets. Past 512 routed rows the counting sort's block is the
    full `_COUNTING_SORT_BLOCK` (512) rows, fewer than the buckets, so it
    declines; the ragged permute must then take the comparison sort rather
    than read bucket counts the counting sort did not produce."""
    # 514 rows: at or above the bucket count, so the block limit is what
    # declines, not a block cut to fewer rows than buckets.
    num_tokens, topk, hidden, experts = 257, 2, 8, 512
    rows = num_tokens * topk
    hidden_states = jax.random.normal(
        jax.random.key(0), (num_tokens, hidden), dtype=jnp.bfloat16
    )
    # Unsorted expert ids that wrap and repeat (64 distinct, 8 or 9 rows
    # each): the stable order is neither the identity nor its own inverse,
    # so a fallback that skips the sort or its inverse changes the outputs.
    topk_indices = (jnp.arange(rows, dtype=jnp.int32) * 40 % experts).reshape(
        num_tokens, topk
    )
    topk_weights = jnp.full((num_tokens, topk), 0.5, dtype=jnp.float32)
    keys = np.asarray(topk_indices).reshape(-1)
    order = np.argsort(keys, kind="stable")
    assert not np.array_equal(order, np.arange(rows))
    assert not np.array_equal(np.argsort(order), order)

    real_counting_sort = fused_moe_gmm._counting_sort_positions
    calls = []

    def counting_sort_spy(sort_keys, num_buckets):
        positions, counts = real_counting_sort(sort_keys, num_buckets)
        declined = positions is None and counts is None
        calls.append((sort_keys.shape[0], num_buckets, declined))
        return positions, counts

    monkeypatch.setattr(fused_moe_gmm, "_counting_sort_positions", counting_sort_spy)
    common = dict(
        local_num_experts=experts,
        topk=topk,
        use_ep=True,
        onehot_moe_permute_threshold=0,
    )

    def ragged(h, idx, w):
        return prepare_routed_gmm_inputs(h, idx, w, use_sparse_core=True, **common)

    ragged_out = ragged(hidden_states, topk_indices, topk_weights)
    # The fallback ran: the ragged permute asked the counting sort, which
    # declined, for the block limit.
    assert calls == [(rows, experts + 1, True)]
    assert fused_moe_gmm._COUNTING_SORT_BLOCK < experts + 1 <= rows
    # Its comparison sorts (the order and its inverse) run beside the packed
    # (expert, token) sort the ragged permute always has.
    jaxpr = jax.make_jaxpr(ragged)(hidden_states, topk_indices, topk_weights)
    assert _count_primitive(jaxpr.jaxpr, "sort") == 3

    plain_out = prepare_routed_gmm_inputs(
        hidden_states, topk_indices, topk_weights, use_sparse_core=False, **common
    )
    for got, want in zip(ragged_out, plain_out):
        np.testing.assert_array_equal(np.asarray(got), np.asarray(want))
    np.testing.assert_array_equal(np.asarray(ragged_out[2]), np.argsort(order))
    np.testing.assert_array_equal(np.asarray(ragged_out[5]), order // topk)
    np.testing.assert_array_equal(
        np.asarray(ragged_out[1]), np.bincount(keys, minlength=experts)
    )


def test_moe_gmm_onehot_combine_matches_plain_reduce(monkeypatch):
    num_tokens, topk, hidden = 4, 2, 8
    rows = num_tokens * topk
    k1, k2 = jax.random.split(jax.random.key(1))
    gmm1 = (jax.random.normal(k1, (rows, hidden), dtype=jnp.float32) / 10).astype(
        jnp.bfloat16
    )
    gmm2 = (jax.random.normal(k2, (rows, hidden), dtype=jnp.float32) / 10).astype(
        jnp.bfloat16
    )
    monkeypatch.setattr(fused_moe_gmm, "get_packing_factor", lambda *args, **kwargs: 1)

    def run(**overrides):
        outputs = iter([gmm1, gmm2])
        monkeypatch.setattr(
            fused_moe_gmm, "gmm_wrapper", lambda *args, **kwargs: next(outputs)
        )
        kwargs = dict(
            x=jnp.ones((rows, hidden), dtype=jnp.bfloat16),
            w1=jnp.ones((1, hidden, hidden), dtype=jnp.bfloat16),
            w1_scale=None,
            w1_bias=None,
            w2=jnp.ones((1, hidden, hidden), dtype=jnp.bfloat16),
            w2_scale=None,
            w2_bias=None,
            group_sizes=jnp.array([rows], dtype=jnp.int32),
            argsort_revert_indices=jnp.array([3, 6, 1, 7, 0, 5, 2, 4], dtype=jnp.int32),
            token_indices_sorted=jnp.array([4, 2, 6, 0, 7, 5, 1, 3], dtype=jnp.int32)
            // topk,
            topk_weights_flat=jnp.linspace(0.1, 0.8, rows, dtype=jnp.float32),
            valid_mask_flat=jnp.array(
                [True, True, False, True, True, False, True, True]
            ),
            activation="silu",
            num_tokens=num_tokens,
            topk=topk,
            use_ep=True,
            use_sparse_core=True,
            onehot_moe_permute_threshold=rows,
        )
        kwargs.update(overrides)
        return fused_moe_gmm.moe_gmm(**kwargs)

    onehot_res = run()
    plain_res = run(use_ep=False)

    assert onehot_res.dtype == jnp.bfloat16
    # Path equivalence only: with these inputs both paths compute the same
    # weighted sums up to reduction order, so the bf16 results agree to
    # final-rounding tolerance. The dot's output dtype is asserted
    # separately in test_moe_gmm_onehot_combine_keeps_operand_dtype.
    np.testing.assert_allclose(
        np.asarray(onehot_res, dtype=np.float32),
        np.asarray(plain_res, dtype=np.float32),
        rtol=2e-2,
        atol=1e-3,
    )


def _small_moe_gmm_kwargs(num_tokens=4, topk=2, hidden=8):
    """Kwargs for a moe_gmm call whose gmm stages are monkeypatched away."""
    rows = num_tokens * topk
    return dict(
        x=jnp.ones((rows, hidden), dtype=jnp.bfloat16),
        w1=jnp.ones((1, hidden, hidden), dtype=jnp.bfloat16),
        w1_scale=None,
        w1_bias=None,
        w2=jnp.ones((1, hidden, hidden), dtype=jnp.bfloat16),
        w2_scale=None,
        w2_bias=None,
        group_sizes=jnp.array([rows], dtype=jnp.int32),
        argsort_revert_indices=jnp.array([3, 6, 1, 7, 0, 5, 2, 4], dtype=jnp.int32),
        token_indices_sorted=jnp.array([4, 2, 6, 0, 7, 5, 1, 3], dtype=jnp.int32)
        // topk,
        topk_weights_flat=jnp.full((rows,), 0.5, dtype=jnp.bfloat16),
        valid_mask_flat=jnp.ones((rows,), dtype=bool),
        activation="silu",
        num_tokens=num_tokens,
        topk=topk,
        use_ep=True,
        use_sparse_core=True,
    )


def test_moe_gmm_onehot_combine_keeps_operand_dtype(monkeypatch):
    # With production dtypes (bf16 weights, bf16 gmm output) the combine
    # matmul must NOT request f32 output: the MXU accumulates bf16 dots in
    # f32 either way, and a widened f32 output costs bandwidth at large row
    # counts (#485). Assert at the jaxpr level because backends that
    # accumulate bf16 matmuls in f32 make the widening invisible to output
    # comparison.
    kwargs = _small_moe_gmm_kwargs()
    rows = kwargs["argsort_revert_indices"].size
    monkeypatch.setattr(fused_moe_gmm, "get_packing_factor", lambda *args, **kwargs: 1)
    # Identity gmm keeps the combine matmul a function of the traced input,
    # so it cannot constant-fold out of the jaxpr.
    monkeypatch.setattr(fused_moe_gmm, "gmm_wrapper", lambda lhs, *args, **kwargs: lhs)

    def run(x):
        return fused_moe_gmm.moe_gmm(
            **{**kwargs, "x": x, "onehot_moe_permute_threshold": rows}
        )

    jaxpr = jax.make_jaxpr(run)(kwargs["x"])
    dots = [eqn for eqn in jaxpr.jaxpr.eqns if eqn.primitive.name == "dot_general"]
    assert dots, "one-hot combine must lower to a dot_general"
    assert all(eqn.params.get("preferred_element_type") != jnp.float32 for eqn in dots)


def test_moe_gmm_onehot_combine_zeroes_uncomputed_rows(monkeypatch):
    # gmm output rows past the valid prefix (non-local experts under EP, or
    # skipped padded tokens) are never written and may hold NaN; the one-hot
    # combine must zero them before the matmul, without any flag, or they
    # would spread to every token in the batch.
    kwargs = _small_moe_gmm_kwargs()
    rows = kwargs["argsort_revert_indices"].size
    valid_rows = rows - 2
    monkeypatch.setattr(fused_moe_gmm, "get_packing_factor", lambda *args, **kwargs: 1)
    gmm2 = jnp.ones((rows, 8), dtype=jnp.bfloat16)
    gmm2 = gmm2.at[valid_rows:].set(jnp.nan)
    outputs = iter([jnp.ones((rows, 8), dtype=jnp.bfloat16), gmm2])
    monkeypatch.setattr(
        fused_moe_gmm, "gmm_wrapper", lambda *args, **kwargs: next(outputs)
    )
    # Mark the slots whose routed rows fall in the NaN tail as invalid, as
    # prepare_routed_gmm_inputs does for padded tokens.
    revert = kwargs["argsort_revert_indices"]
    kwargs["valid_mask_flat"] = revert < valid_rows
    kwargs["group_sizes"] = jnp.array([valid_rows], dtype=jnp.int32)

    out = fused_moe_gmm.moe_gmm(
        **{
            **kwargs,
            "onehot_moe_permute_threshold": rows,
        }
    )

    assert bool(jnp.all(jnp.isfinite(out.astype(jnp.float32))))


def _count_primitive(jaxpr, name: str) -> int:
    """Occurrences of primitive `name` in `jaxpr`, including nested jaxprs
    (jnp.argsort is jit-wrapped, so its sort sits one level down)."""
    count = 0
    for eqn in jaxpr.eqns:
        count += eqn.primitive.name == name
        for param in eqn.params.values():
            inner = getattr(param, "jaxpr", param)
            if hasattr(inner, "eqns"):
                count += _count_primitive(inner, name)
    return count


@pytest.mark.parametrize("routing", ["uniform", "skewed"])
@pytest.mark.parametrize("skip_padded_tokens", [False, True])
@pytest.mark.parametrize(
    ("num_tokens", "use_ep", "use_sparse_core", "threshold", "expected_sorts"),
    [
        # Ragged permute keeps its single packed sort so SparseCore gather
        # async overlap is preserved.
        (32, True, True, 511, 1),
        (32, True, True, 512, 0),
        (32, False, False, 0, 0),
        # 2,048 rows: last shape inside the single-sort envelope, so the
        # counting sort still replaces it; only the packed value sort remains.
        (128, False, False, 0, 1),
        # 2,560 rows: outside it, the three-sort form is untouched.
        (160, False, False, 0, 3),
    ],
)
@pytest.mark.usefixtures("plain_ragged_gather")
def test_prepare_routed_counting_sort_eliminates_redundant_sorts(
    monkeypatch,
    num_tokens,
    use_ep,
    use_sparse_core,
    threshold,
    expected_sorts,
    skip_padded_tokens,
    routing,
):
    topk, hidden, local_num_experts = 16, 16, 56
    k_h, k_idx, k_mask = jax.random.split(jax.random.key(42), 3)
    hidden_states = jax.random.normal(k_h, (num_tokens, hidden), dtype=jnp.bfloat16)
    if routing == "skewed":
        # Every route lands on one expert, so a single bucket holds all M
        # rows (512 at 32 tokens, 2,048 at 128): the f32 rank prefixes exceed
        # 256, where a precision downgrade of the counting sort's einsums
        # would round them and the positions would stop being a permutation.
        raw_idx = jnp.full((num_tokens, topk), 3, dtype=jnp.int32)
    else:
        raw_idx = jax.random.randint(
            k_idx,
            (num_tokens, topk),
            minval=0,
            maxval=local_num_experts,
            dtype=jnp.int32,
        )
        # Include duplicate (token, expert) routes (MTP-style) and masked EP routes.
        raw_idx = raw_idx.at[:, 1].set(raw_idx[:, 0])
    is_local = jax.random.bernoulli(k_mask, p=0.25, shape=(num_tokens, topk))
    topk_indices = jnp.where(is_local, raw_idx, -1) if use_ep else raw_idx
    topk_weights = jnp.linspace(
        0.01, 0.2, num_tokens * topk, dtype=jnp.bfloat16
    ).reshape(num_tokens, topk)
    if skip_padded_tokens:
        # The last two tokens are padding: zero routing weight drops them.
        topk_weights = topk_weights.at[-2:].set(0.0)

    common = dict(
        local_num_experts=local_num_experts,
        topk=topk,
        use_ep=use_ep,
        use_sparse_core=use_sparse_core,
        onehot_moe_permute_threshold=threshold,
        skip_padded_tokens=skip_padded_tokens,
    )
    cs_out = prepare_routed_gmm_inputs(
        hidden_states, topk_indices, topk_weights, **common
    )

    with monkeypatch.context() as m:
        m.setattr(fused_moe_gmm, "_COUNTING_SORT_SCATTER_MAX_ROWS", 0)
        m.setattr(
            fused_moe_gmm, "_counting_sort_positions", lambda *a, **kw: (None, None)
        )
        ref_out = prepare_routed_gmm_inputs(
            hidden_states, topk_indices, topk_weights, **common
        )

    for got, want in zip(cs_out, ref_out):
        np.testing.assert_array_equal(np.asarray(got), np.asarray(want))

    if routing == "skewed":
        # Pin the permutation property directly on the rank contraction, not
        # just through the end-to-end comparison above.
        flat = topk_indices.reshape(-1)
        sort_keys = jnp.where(flat >= 0, flat, local_num_experts)
        positions, counts = fused_moe_gmm._counting_sort_positions(
            sort_keys, local_num_experts + 1
        )
        assert positions is not None and counts is not None
        np.testing.assert_array_equal(
            np.sort(np.asarray(positions)), np.arange(sort_keys.shape[0])
        )
        assert int(np.asarray(counts).sum()) == sort_keys.shape[0]
        assert int(np.asarray(counts).max()) > fused_moe_gmm._COUNTING_SORT_BLOCK // 2

    jaxpr = jax.make_jaxpr(
        lambda h, idx, w: prepare_routed_gmm_inputs(h, idx, w, **common)
    )(hidden_states, topk_indices, topk_weights)
    num_sorts = _count_primitive(jaxpr.jaxpr, "sort")
    assert num_sorts == expected_sorts, (
        f"Expected {expected_sorts} comparison sort ops, got {num_sorts}"
    )
    assert _count_primitive(jaxpr.jaxpr, "cumsum") == 0


@pytest.mark.parametrize(
    ("num_tokens", "use_ep", "use_sparse_core", "threshold", "expected_sorts"),
    [
        # Non-EP TP and EP one-hot inside the single-sort envelope: with the
        # counting sort stood down they return to the packed single sort.
        (32, False, False, 0, 1),
        (32, True, True, 512, 1),
        # Ragged permute keeps the counting sort regardless of the knob.
        (32, True, True, 511, 1),
    ],
)
@pytest.mark.usefixtures("plain_ragged_gather")
def test_prepare_routed_counting_sort_env_gate_restores_sorts(
    monkeypatch, num_tokens, use_ep, use_sparse_core, threshold, expected_sorts
):
    topk, hidden, local_num_experts = 16, 16, 56
    k_h, k_idx, k_mask = jax.random.split(jax.random.key(7), 3)
    hidden_states = jax.random.normal(k_h, (num_tokens, hidden), dtype=jnp.bfloat16)
    raw_idx = jax.random.randint(
        k_idx, (num_tokens, topk), minval=0, maxval=local_num_experts, dtype=jnp.int32
    )
    is_local = jax.random.bernoulli(k_mask, p=0.25, shape=(num_tokens, topk))
    topk_indices = jnp.where(is_local, raw_idx, -1) if use_ep else raw_idx
    topk_weights = jnp.linspace(
        0.01, 0.2, num_tokens * topk, dtype=jnp.bfloat16
    ).reshape(num_tokens, topk)
    common = dict(
        local_num_experts=local_num_experts,
        topk=topk,
        use_ep=use_ep,
        use_sparse_core=use_sparse_core,
        onehot_moe_permute_threshold=threshold,
        skip_padded_tokens=False,
    )
    on_out = prepare_routed_gmm_inputs(
        hidden_states, topk_indices, topk_weights, **common
    )

    with monkeypatch.context() as m:
        m.setattr(fused_moe_gmm, "_COUNTING_SORT", False)
        m.setattr(fused_moe_gmm, "_SINGLE_SORT", True)
        off_out = prepare_routed_gmm_inputs(
            hidden_states, topk_indices, topk_weights, **common
        )
        jaxpr = jax.make_jaxpr(
            lambda h, idx, w: prepare_routed_gmm_inputs(h, idx, w, **common)
        )(hidden_states, topk_indices, topk_weights)

    for got, want in zip(off_out, on_out):
        np.testing.assert_array_equal(np.asarray(got), np.asarray(want))
    num_sorts = _count_primitive(jaxpr.jaxpr, "sort")
    assert num_sorts == expected_sorts, (
        f"Expected {expected_sorts} comparison sort ops, got {num_sorts}"
    )


def _padding_mask_inputs(num_tokens: int, num_experts: int, topk: int, seed: int):
    rng = np.random.default_rng(seed)
    ids = np.stack(
        [rng.choice(num_experts, topk, replace=False) for _ in range(num_tokens)]
    ).astype(np.int32)
    weights = rng.random((num_tokens, topk)).astype(np.float32) + 0.1
    hidden = rng.standard_normal((num_tokens, 32)).astype(np.float32)
    return jnp.asarray(hidden), jnp.asarray(ids), jnp.asarray(weights)


def _prep_with_padding_mask(
    x,
    ids,
    weights,
    *,
    local_num_experts: int,
    topk: int = 8,
    use_ep: bool = False,
    use_sparse_core: bool = False,
    **kwargs,
):
    out = prepare_routed_gmm_inputs(
        x,
        ids,
        weights,
        local_num_experts=local_num_experts,
        topk=topk,
        use_ep=use_ep,
        use_sparse_core=use_sparse_core,
        **kwargs,
    )
    return tuple(np.asarray(arr) for arr in out)


@pytest.mark.parametrize(
    "t, pad_mask",
    [
        (16, [True] * 16),
        (16, [False] * 9 + [True] * 7),
        (16, [False] * 16),
        # Interleaved DP-gathered layout across 4 segments: [6, 0, 8, 3] valid of 8
        (
            32,
            ([False] * 6 + [True] * 2)
            + ([True] * 8)
            + ([False] * 8)
            + ([False] * 3 + [True] * 5),
        ),
    ],
    ids=["all_padded", "prefix_padded", "full", "dp_interleaved"],
)
@pytest.mark.parametrize(
    "use_ep, local_experts, use_sparse_core, threshold",
    [
        (False, 64, False, 0),
        (True, 32, True, 1024),
        (True, 32, True, 0),
    ],
    ids=["tp_plain", "ep_onehot", "ep_ragged"],
)
def test_prepare_routed_row_info_mask_matches_zeroed_weights(
    monkeypatch,
    t,
    pad_mask,
    use_ep,
    local_experts,
    use_sparse_core,
    threshold,
):
    """Boolean row_info padding mask matches zeroing padded routing weights
    across TP, EP one-hot, and EP SparseCore ragged paths, including
    interleaved DP-gathered masks, without modifying padded weights."""
    global_experts, topk = 64, 8
    x, ids, weights = _padding_mask_inputs(t, global_experts, topk, seed=0)
    if use_ep:
        ids = jnp.where(
            (ids >= local_experts) & (ids < 2 * local_experts),
            ids - local_experts,
            -1,
        )
    is_padding = jnp.asarray(pad_mask, dtype=jnp.bool_)
    if use_ep and use_sparse_core and threshold == 0:
        monkeypatch.setattr(
            fused_moe_gmm, "ragged_gather_v2", lambda hs, idx, _off, _cnt: hs[idx]
        )

    common = dict(
        local_num_experts=local_experts,
        topk=topk,
        use_ep=use_ep,
        use_sparse_core=use_sparse_core,
        onehot_moe_permute_threshold=threshold,
    )
    zeroed = jnp.where(is_padding[:, None], jnp.zeros_like(weights), weights)
    by_zero = _prep_with_padding_mask(x, ids, zeroed, skip_padded_tokens=True, **common)
    by_mask = _prep_with_padding_mask(
        x, ids, weights, skip_padded_tokens=True, row_info=is_padding, **common
    )

    x_m, gs_m, rev_m, w_m, vm_m, tok_m = by_mask
    x_z, gs_z, rev_z, _, vm_z, tok_z = by_zero
    np.testing.assert_array_equal(x_m, x_z)
    np.testing.assert_array_equal(gs_m, gs_z)
    np.testing.assert_array_equal(rev_m, rev_z)
    np.testing.assert_array_equal(vm_m, vm_z)
    np.testing.assert_array_equal(tok_m, tok_z)
    # Padded rows keep their untouched input weights under row_info.
    np.testing.assert_array_equal(w_m, np.asarray(weights).reshape(-1))


@pytest.mark.parametrize("use_ep", [False, True], ids=["tp", "ep"])
def test_prepare_routed_row_info_mask_preserves_real_zero_gate(use_ep):
    """A real row with a 0.0 routing weight stays dispatched under row_info."""
    local_experts, topk = (32, 8) if use_ep else (64, 8)
    x, ids, weights = _padding_mask_inputs(16, 64, topk, seed=3)
    if use_ep:
        ids = jnp.where(ids < local_experts, ids, -1)
        ids = ids.at[0, 0].set(0)
    weights = weights.at[0, 0].set(0.0)
    is_padding = jnp.asarray([False] * 8 + [True] * 8, dtype=jnp.bool_)

    common = dict(local_num_experts=local_experts, topk=topk, use_ep=use_ep)
    _, gs_mask, _, _, vm_mask, _ = _prep_with_padding_mask(
        x, ids, weights, skip_padded_tokens=True, row_info=is_padding, **common
    )
    # Count only valid local routes on real rows (0..7), including (0, 0).
    ids_np = np.asarray(ids[:8])
    expected_active = int((ids_np >= 0).sum())
    assert int(gs_mask.sum()) == expected_active
    assert bool(vm_mask[0]) is True

    # Without skip_padded_tokens, row_info is ignored and matches stock.
    stock = _prep_with_padding_mask(x, ids, weights, skip_padded_tokens=False, **common)
    ignored = _prep_with_padding_mask(
        x, ids, weights, skip_padded_tokens=False, row_info=is_padding, **common
    )
    for got, want in zip(ignored, stock):
        np.testing.assert_array_equal(got, want)


def test_prepare_routed_row_info_rejects_mismatched_length():
    x, ids, weights = _padding_mask_inputs(16, 64, 8, seed=0)
    with pytest.raises(AssertionError, match="row_info length"):
        prepare_routed_gmm_inputs(
            x,
            ids,
            weights,
            local_num_experts=64,
            topk=8,
            use_ep=False,
            use_sparse_core=False,
            skip_padded_tokens=True,
            row_info=jnp.zeros((8,), dtype=jnp.bool_),
        )


@pytest.mark.parametrize(
    ("explicit", "sc_block_rows", "step_routed_rows", "expected"),
    [
        (None, 512, 0, 511),
        (None, 512, 240, 511),
        (None, 512, 512, 512),
        (None, 512, 960, 960),
        (None, 512, _ONEHOT_DECODE_CAP, _ONEHOT_DECODE_CAP),
        (None, 512, 8192, _ONEHOT_DECODE_CAP),
        (None, 256, 960, 960),
        (None, 1024, 240, 512),
        (None, None, 960, 0),
        (None, 0, 960, 0),
        (None, 0, -10, 0),
        (-1, 0, -10, 0),
        (-2, 0, -10, 0),
        (None, -4, 960, 0),
        (None, 1, -10, 0),
        (None, 512, -10, 511),
        (0, 512, 960, 0),
        (128, 512, 960, 128),
    ],
)
def test_compute_onehot_permute_threshold_decode_cap(
    explicit: int | None,
    sc_block_rows: int | None,
    step_routed_rows: int,
    expected: int,
) -> None:
    """Verify pure one-hot threshold calculation covers decode steps up to cap.

    Args:
        explicit: Explicit env override or None for auto mode.
        sc_block_rows: SparseCore block row count or None when absent.
        step_routed_rows: Routed rows in one decode step.
        expected: Expected threshold.
    """
    actual = fused_moe_gmm.compute_onehot_permute_threshold(
        explicit=explicit,
        sc_block_rows=sc_block_rows,
        step_routed_rows=step_routed_rows,
    )
    assert actual == expected


@pytest.mark.parametrize(
    ("explicit", "device_kind", "step_routed_rows", "expected"),
    [
        (0, "TPU7x", 960, 0),
        (128, "TPU7x", 960, 128),
        (None, "TPU7x", 0, 511),
        (None, "TPU7x", 960, 960),
        (-1, "TPU7x", 8192, _ONEHOT_DECODE_CAP),
        (None, "TPU v6 lite", 0, 255),
        (-1, "TPU v6 lite", 960, 960),
        (None, "TPU v5 lite", 960, 0),
    ],
)
def test_resolve_onehot_permute_threshold_with_step_routed_rows(
    monkeypatch: pytest.MonkeyPatch,
    explicit: int | None,
    device_kind: str,
    step_routed_rows: int,
    expected: int,
) -> None:
    """Verify resolve_onehot_permute_threshold integrates step_routed_rows per chip.

    Args:
        monkeypatch: Pytest monkeypatch fixture for env override.
        explicit: Configured ``ONEHOT_MOE_PERMUTE_THRESHOLD`` value.
        device_kind: Abstract TPU device kind string.
        step_routed_rows: Decode-step routed row count.
        expected: Expected resolved threshold.
    """
    monkeypatch.setattr(envs, "ONEHOT_MOE_PERMUTE_THRESHOLD", explicit, raising=False)
    mesh = AbstractMesh(
        (), (), (), abstract_device=AbstractDevice(device_kind, 1, "tpu")
    )
    with use_abstract_mesh(mesh):
        actual = fused_moe_gmm.resolve_onehot_permute_threshold(
            step_routed_rows=step_routed_rows
        )
    assert actual == expected


class _ExpertMlpDispatchCase(NamedTuple):
    """Parameter bundle for CPU HLO dispatch tests of ``expert_mlp``."""

    device_kind: str
    num_rows: int
    w1_dtype: jnp.dtype
    w2_dtype: jnp.dtype
    expect_fused: bool
    w1_bias: bool = False
    w2_bias: bool = False
    padded_inter: bool = False


@pytest.mark.parametrize(
    "case",
    [
        _ExpertMlpDispatchCase(
            "TPU7x", 64, jnp.float4_e2m1fn, jnp.float4_e2m1fn, expect_fused=True
        ),
        _ExpertMlpDispatchCase(
            "TPU7x",
            _MLP_KERNEL_MAX_ROWS,
            jnp.float4_e2m1fn,
            jnp.float4_e2m1fn,
            expect_fused=True,
        ),
        _ExpertMlpDispatchCase(
            "TPU7x",
            _MLP_KERNEL_MAX_ROWS + 1,
            jnp.float4_e2m1fn,
            jnp.float4_e2m1fn,
            expect_fused=False,
        ),
        _ExpertMlpDispatchCase("TPU7x", 64, jnp.int8, jnp.int8, expect_fused=False),
        _ExpertMlpDispatchCase(
            "TPU7x",
            64,
            jnp.float8_e4m3fn,
            jnp.float8_e4m3fn,
            expect_fused=False,
        ),
        _ExpertMlpDispatchCase(
            "TPU7x", 64, jnp.bfloat16, jnp.bfloat16, expect_fused=False
        ),
        _ExpertMlpDispatchCase(
            "TPU v5 lite",
            64,
            jnp.float4_e2m1fn,
            jnp.float4_e2m1fn,
            expect_fused=True,
        ),
        _ExpertMlpDispatchCase(
            "TPU v5 lite",
            64,
            jnp.float8_e4m3fn,
            jnp.float8_e4m3fn,
            expect_fused=False,
        ),
        _ExpertMlpDispatchCase(
            "TPU v5 lite", 64, jnp.bfloat16, jnp.bfloat16, expect_fused=False
        ),
        _ExpertMlpDispatchCase(
            "TPU7x",
            64,
            jnp.float4_e2m1fn,
            jnp.float8_e4m3fn,
            expect_fused=False,
        ),
        _ExpertMlpDispatchCase(
            "TPU7x",
            64,
            jnp.float4_e2m1fn,
            jnp.float4_e2m1fn,
            expect_fused=False,
            w1_bias=True,
        ),
        _ExpertMlpDispatchCase(
            "TPU7x",
            64,
            jnp.float4_e2m1fn,
            jnp.float4_e2m1fn,
            expect_fused=False,
            w2_bias=True,
        ),
        _ExpertMlpDispatchCase(
            "TPU7x",
            64,
            jnp.float4_e2m1fn,
            jnp.float4_e2m1fn,
            expect_fused=False,
            padded_inter=True,
        ),
    ],
)
def test_expert_mlp_dispatch_on_cpu(case: _ExpertMlpDispatchCase) -> None:
    """Verify expert_mlp lowers to gmm_v2_mlp only for eligible FP4 weights on CPU.

    Args:
        case: Parametrized chip, shape, dtype, bias, and expected dispatch mode.
    """
    num_groups = 4
    hidden_size = 1024
    inter_size = 512
    w1_inter = 768 if case.padded_inter else inter_size
    block_size = 256
    x_spec = jax.ShapeDtypeStruct((case.num_rows, hidden_size), jnp.bfloat16)
    w1_spec = jax.ShapeDtypeStruct(
        (num_groups, hidden_size, 2 * w1_inter), case.w1_dtype
    )
    w2_spec = jax.ShapeDtypeStruct((num_groups, inter_size, hidden_size), case.w2_dtype)
    w1_scale_spec = jax.ShapeDtypeStruct(
        (num_groups, hidden_size // block_size, 1, 2 * w1_inter), jnp.float32
    )
    w2_scale_spec = jax.ShapeDtypeStruct(
        (num_groups, inter_size // block_size, 1, hidden_size), jnp.float32
    )
    w1_bias_spec = (
        jax.ShapeDtypeStruct((num_groups, 1, 2 * w1_inter), jnp.float32)
        if case.w1_bias
        else None
    )
    w2_bias_spec = (
        jax.ShapeDtypeStruct((num_groups, 1, hidden_size), jnp.float32)
        if case.w2_bias
        else None
    )
    sizes_spec = jax.ShapeDtypeStruct((num_groups,), jnp.int32)
    offset_spec = jax.ShapeDtypeStruct((1,), jnp.int32)
    weights_spec = ExpertMlpWeights(
        w1_spec, w1_scale_spec, w1_bias_spec, w2_spec, w2_scale_spec, w2_bias_spec
    )
    options = ExpertMlpOptions(activation="silu")
    mesh = AbstractMesh(
        (), (), (), abstract_device=AbstractDevice(case.device_kind, 1, "tpu")
    )
    with use_abstract_mesh(mesh):
        hlo = (
            jax.jit(
                lambda x_in, w1, w1_s, w1_b, w2, w2_s, w2_b, sz, off: expert_mlp(
                    x_in,
                    ExpertMlpWeights(w1, w1_s, w1_b, w2, w2_s, w2_b),
                    sz,
                    off,
                    options,
                )
            )
            .trace(
                x_spec,
                weights_spec.w1,
                weights_spec.w1_scale,
                weights_spec.w1_bias,
                weights_spec.w2,
                weights_spec.w2_scale,
                weights_spec.w2_bias,
                sizes_spec,
                offset_spec,
            )
            .lower(lowering_platforms=("tpu",))
            .as_text()
        )
    assert ("gmm_v2_mlp" in hlo) is case.expect_fused


@pytest.mark.parametrize(
    ("explicit", "step_routed_rows", "expected"),
    [
        (-1, _ONEHOT_DECODE_CAP - 1, _ONEHOT_DECODE_CAP - 1),
        (-1, _ONEHOT_DECODE_CAP, _ONEHOT_DECODE_CAP),
        (-1, _ONEHOT_DECODE_CAP + 1, _ONEHOT_DECODE_CAP),
    ],
)
def test_compute_onehot_permute_threshold_decode_cap_edges(
    explicit: int,
    step_routed_rows: int,
    expected: int,
) -> None:
    """Verify explicit=-1 and exact boundary values around _ONEHOT_DECODE_CAP."""
    actual = fused_moe_gmm.compute_onehot_permute_threshold(
        explicit=explicit,
        sc_block_rows=512,
        step_routed_rows=step_routed_rows,
    )
    assert actual == expected


def _assert_expert_mlp_dispatch(
    x: jax.Array,
    weights: ExpertMlpWeights,
    sizes: jax.Array,
    *,
    expect_fused: bool,
    maybe_quantize_lhs: bool,
) -> None:
    """Assert expert_mlp HLO dispatch choice and bitwise parity vs two-call gmm_v2."""
    group_offset = jnp.array([0], dtype=jnp.int32)
    options = ExpertMlpOptions(activation="silu")
    hlo = (
        jax.jit(lambda x_in: expert_mlp(x_in, weights, sizes, group_offset, options))
        .lower(x)
        .as_text()
    )
    if expect_fused:
        assert "gmm_v2_mlp" in hlo
    else:
        assert "gmm_v2_mlp" not in hlo
    inter_ref = gmm_v2(
        x,
        weights.w1,
        sizes,
        rhs_scale=weights.w1_scale,
        rhs_bias=weights.w1_bias,
        group_offset=group_offset[0],
        zero_initialize=False,
        fuse_act=options.activation,
        maybe_quantize_lhs=maybe_quantize_lhs,
    )
    inter_ref = inter_ref[:, : weights.w2.shape[1]]
    expected = gmm_v2(
        inter_ref,
        weights.w2,
        sizes,
        rhs_scale=weights.w2_scale,
        rhs_bias=weights.w2_bias,
        group_offset=group_offset[0],
        zero_initialize=False,
        preferred_element_type=x.dtype,
        maybe_quantize_lhs=maybe_quantize_lhs,
    )
    actual = expert_mlp(x, weights, sizes, group_offset, options)
    np.testing.assert_array_equal(np.asarray(actual), np.asarray(expected))


@pytest.mark.tpu_test
def test_expert_mlp_fallback_and_fused_dispatch_match_two_call_gmm() -> None:
    """Verify expert_mlp covers unscaled, padded-inter, over-cap, biased, and fused."""
    _require_tpu()
    num_groups = 4
    hidden_size = 1024
    inter_size = 512
    padded_inter_size = 768
    block_size = 256
    key = jax.random.key(31)
    k_x, k_w1, k_w2, k_s1, k_s2 = jax.random.split(key, 5)

    # 1. Unscaled BF16 falls back cleanly to two-call gmm_wrapper.
    rows_bf16 = 64
    x_bf16 = jax.random.uniform(k_x, (rows_bf16, hidden_size), jnp.bfloat16, -1.0, 1.0)
    w1_bf16 = jax.random.uniform(
        k_w1, (num_groups, hidden_size, 2 * inter_size), jnp.bfloat16, -0.5, 0.5
    )
    w2_bf16 = jax.random.uniform(
        k_w2, (num_groups, inter_size, hidden_size), jnp.bfloat16, -0.5, 0.5
    )
    sizes_bf16 = jnp.array([16, 16, 16, 16], dtype=jnp.int32)
    bf16_weights = ExpertMlpWeights(w1_bf16, None, None, w2_bf16, None, None)
    _assert_expert_mlp_dispatch(
        x_bf16,
        bf16_weights,
        sizes_bf16,
        expect_fused=False,
        maybe_quantize_lhs=True,
    )

    # 2. Padded intermediate dim (w1 out_size_n > w2.shape[1]) falls back cleanly.
    w1_pad = jax.random.uniform(
        k_w1, (num_groups, hidden_size, 2 * padded_inter_size), jnp.float32, -6.0, 6.0
    ).astype(jnp.float4_e2m1fn)
    w1_pad_scale = jax.random.uniform(
        k_s1,
        (num_groups, hidden_size // block_size, 1, 2 * padded_inter_size),
        jnp.float32,
        0.005,
        0.02,
    )
    w2_fp4 = jax.random.uniform(
        k_w2, (num_groups, inter_size, hidden_size), jnp.float32, -6.0, 6.0
    ).astype(jnp.float4_e2m1fn)
    w2_fp4_scale = jax.random.uniform(
        k_s2,
        (num_groups, inter_size // block_size, 1, hidden_size),
        jnp.float32,
        0.005,
        0.02,
    )
    pad_weights = ExpertMlpWeights(
        w1_pad, w1_pad_scale, None, w2_fp4, w2_fp4_scale, None
    )
    _assert_expert_mlp_dispatch(
        x_bf16,
        pad_weights,
        sizes_bf16,
        expect_fused=False,
        maybe_quantize_lhs=False,
    )

    # 3. Rows exceeding the 4096-row fused MLP cap fall back to two-call GMM.
    over_cap_rows = _MLP_KERNEL_MAX_ROWS + 16
    x_over = jax.random.uniform(
        k_x, (over_cap_rows, hidden_size), jnp.bfloat16, -1.0, 1.0
    )
    w1_fp4 = w1_pad[:, :, : 2 * inter_size]
    w1_fp4_scale = w1_pad_scale[:, :, :, : 2 * inter_size]
    sizes_over = jnp.array(
        [1024, 1024, 1024, over_cap_rows - 3 * 1024], dtype=jnp.int32
    )
    fp4_weights = ExpertMlpWeights(
        w1_fp4, w1_fp4_scale, None, w2_fp4, w2_fp4_scale, None
    )
    _assert_expert_mlp_dispatch(
        x_over,
        fp4_weights,
        sizes_over,
        expect_fused=False,
        maybe_quantize_lhs=False,
    )

    # 4. Biased FP4 with fused-eligible shapes falls back so biases are kept.
    w1_bias = jnp.full((num_groups, 1, 2 * inter_size), 0.125, dtype=jnp.float32)
    w2_bias = jnp.full((num_groups, 1, hidden_size), -0.0625, dtype=jnp.float32)
    biased_weights = ExpertMlpWeights(
        w1_fp4, w1_fp4_scale, w1_bias, w2_fp4, w2_fp4_scale, w2_bias
    )
    _assert_expert_mlp_dispatch(
        x_bf16,
        biased_weights,
        sizes_bf16,
        expect_fused=False,
        maybe_quantize_lhs=False,
    )

    # 5. Eligible decode-sized FP4 dispatches to fused gmm_v2_mlp.
    _assert_expert_mlp_dispatch(
        x_bf16,
        fp4_weights,
        sizes_bf16,
        expect_fused=True,
        maybe_quantize_lhs=False,
    )


def test_is_fp4_weight_and_normalize_scale_4d() -> None:
    """Verify FP4 dtype classification and 3-D to 4-D block-scale normalization."""
    assert is_fp4_weight(jax.ShapeDtypeStruct((2, 16, 16), jnp.float4_e2m1fn))
    assert not is_fp4_weight(jax.ShapeDtypeStruct((2, 16, 16), jnp.float8_e4m3fn))
    assert not is_fp4_weight(jax.ShapeDtypeStruct((2, 16, 16), jnp.int4))
    assert not is_fp4_weight(jax.ShapeDtypeStruct((2, 16, 16), jnp.bfloat16))

    assert normalize_scale_4d(None) is None

    scale_3d_arr = jnp.ones((4, 8, 128), dtype=jnp.float32)
    norm_arr = normalize_scale_4d(scale_3d_arr)
    assert isinstance(norm_arr, jax.Array)
    assert norm_arr.shape == (4, 8, 1, 128)

    scale_4d_arr = jnp.ones((4, 8, 1, 128), dtype=jnp.float32)
    assert normalize_scale_4d(scale_4d_arr) is scale_4d_arr

    scale_3d_spec = jax.ShapeDtypeStruct((4, 8, 128), jnp.float32)
    norm_spec = normalize_scale_4d(scale_3d_spec)
    assert isinstance(norm_spec, jax.ShapeDtypeStruct)
    assert norm_spec == jax.ShapeDtypeStruct((4, 8, 1, 128), jnp.float32)

    scale_4d_spec = jax.ShapeDtypeStruct((4, 8, 1, 128), jnp.float32)
    assert normalize_scale_4d(scale_4d_spec) is scale_4d_spec

    scale_3d_u8_arr = jnp.ones((4, 8, 128), dtype=jnp.uint8)
    assert normalize_scale_4d(scale_3d_u8_arr) is scale_3d_u8_arr

    scale_3d_u8_spec = jax.ShapeDtypeStruct((4, 8, 128), jnp.uint8)
    assert normalize_scale_4d(scale_3d_u8_spec) is scale_3d_u8_spec


@pytest.mark.parametrize(
    ("use_w1_global_scale", "use_w2_global_scale"),
    [(True, False), (False, True)],
)
def test_expert_mlp_single_global_scale_bypasses_fused_mlp(
    *,
    use_w1_global_scale: bool,
    use_w2_global_scale: bool,
) -> None:
    """Verify either global scale bypasses gmm_v2_mlp on fused-eligible inputs.

    Args:
        use_w1_global_scale: Whether to pass a ``w1_global_scale`` tensor.
        use_w2_global_scale: Whether to pass a ``w2_global_scale`` tensor.
    """
    num_groups, rows, hidden_size, inter_size, block_size = 4, 64, 1024, 512, 256
    x = jnp.zeros((rows, hidden_size), dtype=jnp.bfloat16)
    w1 = jnp.zeros((num_groups, hidden_size, 2 * inter_size), dtype=jnp.float4_e2m1fn)
    w2 = jnp.zeros((num_groups, inter_size, hidden_size), dtype=jnp.float4_e2m1fn)
    w1_scale = jnp.ones(
        (num_groups, hidden_size // block_size, 1, 2 * inter_size), dtype=jnp.float32
    )
    w2_scale = jnp.ones(
        (num_groups, inter_size // block_size, 1, hidden_size), dtype=jnp.float32
    )
    group_sizes = jnp.array([16, 16, 16, 16], dtype=jnp.int32)
    group_offset = jnp.array([0], dtype=jnp.int32)
    options = ExpertMlpOptions(activation="silu")
    mesh = AbstractMesh((), (), (), abstract_device=AbstractDevice("TPU7x", 1, "tpu"))
    with use_abstract_mesh(mesh):
        assert fused_moe_gmm.mlp_supported(
            x,
            fused_moe_gmm.MlpWeights(
                w1=w1, w2=w2, w1_scale=w1_scale, w2_scale=w2_scale
            ),
            group_sizes,
            fused_moe_gmm.MlpOptions(
                fuse_act=options.activation, maybe_quantize_lhs=False
            ),
        )
        w1_gs = (
            jnp.ones((num_groups, 1, 2 * inter_size), dtype=jnp.float32)
            if use_w1_global_scale
            else None
        )
        w2_gs = (
            jnp.ones((num_groups, 1, hidden_size), dtype=jnp.float32)
            if use_w2_global_scale
            else None
        )
        weights = ExpertMlpWeights(
            w1,
            w1_scale,
            None,
            w2,
            w2_scale,
            None,
            w1_global_scale=w1_gs,
            w2_global_scale=w2_gs,
        )
        expected_w1_out = jnp.zeros((rows, 2 * inter_size), dtype=jnp.bfloat16)
        expected_w2_out = jnp.ones((rows, hidden_size), dtype=jnp.bfloat16)
        with (
            patch.object(
                fused_moe_gmm,
                "mlp_supported",
                side_effect=AssertionError(
                    "mlp_supported should not run with global scale"
                ),
            ),
            patch.object(
                fused_moe_gmm,
                "gmm_v2_mlp",
                side_effect=AssertionError(
                    "gmm_v2_mlp should not run with global scale"
                ),
            ),
            patch.object(
                fused_moe_gmm,
                "gmm_wrapper",
                side_effect=[expected_w1_out, expected_w2_out],
            ) as mock_gmm,
        ):
            out = expert_mlp(x, weights, group_sizes, group_offset, options)

    expected_gmm_calls = 2
    assert out is expected_w2_out
    assert mock_gmm.call_count == expected_gmm_calls
    assert mock_gmm.call_args_list[0].kwargs["rhs_global_scale"] is w1_gs
    assert mock_gmm.call_args_list[1].kwargs["rhs_global_scale"] is w2_gs


def test_expert_mlp_global_scale_falls_back_to_two_call_gmm() -> None:
    """Global-scale callers bypass gmm_v2_mlp and forward rhs_global_scale."""
    num_groups, rows, hidden_size, inter_size, block_size = 2, 16, 64, 32, 16
    x = jnp.zeros((rows, hidden_size), dtype=jnp.bfloat16)
    w1 = jnp.zeros((num_groups, hidden_size, 2 * inter_size), dtype=jnp.float4_e2m1fn)
    w2 = jnp.zeros((num_groups, inter_size, hidden_size), dtype=jnp.float4_e2m1fn)
    w1_scale = jnp.zeros(
        (num_groups, hidden_size // block_size, 2 * inter_size), dtype=jnp.uint8
    )
    w2_scale = jnp.zeros(
        (num_groups, inter_size // block_size, hidden_size), dtype=jnp.uint8
    )
    w1_gs = jnp.ones((num_groups, 1, 2 * inter_size), dtype=jnp.float32)
    w2_gs = jnp.ones((num_groups, 1, hidden_size), dtype=jnp.float32)
    weights = ExpertMlpWeights(
        w1,
        w1_scale,
        None,
        w2,
        w2_scale,
        None,
        w1_global_scale=w1_gs,
        w2_global_scale=w2_gs,
    )
    group_sizes = jnp.array([8, 8], dtype=jnp.int32)
    group_offset = jnp.array([0], dtype=jnp.int32)
    options = ExpertMlpOptions(activation="swigluoai")

    expected_w1_out = jnp.zeros((rows, 2 * inter_size), dtype=jnp.bfloat16)
    expected_w2_out = jnp.ones((rows, hidden_size), dtype=jnp.bfloat16)
    with (
        patch.object(
            fused_moe_gmm,
            "mlp_supported",
            side_effect=AssertionError(
                "mlp_supported should not run with global scale"
            ),
        ),
        patch.object(
            fused_moe_gmm,
            "gmm_v2_mlp",
            side_effect=AssertionError("gmm_v2_mlp should not run with global scale"),
        ),
        patch.object(
            fused_moe_gmm,
            "gmm_wrapper",
            side_effect=[expected_w1_out, expected_w2_out],
        ) as mock_gmm,
    ):
        out = expert_mlp(x, weights, group_sizes, group_offset, options)

    expected_gmm_calls = 2
    assert out is expected_w2_out
    assert mock_gmm.call_count == expected_gmm_calls
    assert mock_gmm.call_args_list[0].kwargs["rhs_global_scale"] is w1_gs
    assert mock_gmm.call_args_list[1].kwargs["rhs_global_scale"] is w2_gs


def _make_scatter_weight_specs(
    num_groups: int,
    hidden_size: int,
    inter_size: int,
    *,
    dtype: jnp.dtype = jnp.float4_e2m1fn,
    block_size: int = 256,
) -> ScatterMoEWeights:
    """Build abstract 4-D ``ScatterMoEWeights`` specs for boundary checks.

    Args:
        num_groups: Number of local experts.
        hidden_size: Model hidden width.
        inter_size: Intermediate MLP width.
        dtype: Weight storage dtype.
        block_size: Contracting-axis scale block size.

    Returns:
        ``ScatterMoEWeights`` backed by ``ShapeDtypeStruct`` leaves.
    """
    return ScatterMoEWeights(
        w1=jax.ShapeDtypeStruct((num_groups, hidden_size, 2 * inter_size), dtype),
        w2=jax.ShapeDtypeStruct((num_groups, inter_size, hidden_size), dtype),
        w1_scale=jax.ShapeDtypeStruct(
            (num_groups, hidden_size // block_size, 1, 2 * inter_size), jnp.float32
        ),
        w2_scale=jax.ShapeDtypeStruct(
            (num_groups, inter_size // block_size, 1, hidden_size), jnp.float32
        ),
    )


def _make_fp4_scatter_weights(
    num_groups: int,
    hidden_size: int,
    inter_size: int,
    *,
    block_size: int = 256,
    seed: int = 19,
) -> MlpWeights:
    """Create concrete block-scaled FP4 weights for planned scatter parity tests.

    Args:
        num_groups: Number of local experts.
        hidden_size: Model hidden width.
        inter_size: Intermediate MLP width.
        block_size: Contracting-axis scale block size.
        seed: PRNG seed.

    Returns:
        ``MlpWeights`` with FP4 weights and FP32 4-D block scales.
    """
    k_w1, k_w2, k_s1, k_s2 = jax.random.split(jax.random.key(seed), 4)
    w1 = jax.random.uniform(
        k_w1, (num_groups, hidden_size, 2 * inter_size), jnp.float32, -6.0, 6.0
    ).astype(jnp.float4_e2m1fn)
    w2 = jax.random.uniform(
        k_w2, (num_groups, inter_size, hidden_size), jnp.float32, -6.0, 6.0
    ).astype(jnp.float4_e2m1fn)
    w1_scale = jax.random.uniform(
        k_s1,
        (num_groups, hidden_size // block_size, 1, 2 * inter_size),
        jnp.float32,
        0.005,
        0.02,
    )
    w2_scale = jax.random.uniform(
        k_s2,
        (num_groups, inter_size // block_size, 1, hidden_size),
        jnp.float32,
        0.005,
        0.02,
    )
    return MlpWeights(w1=w1, w2=w2, w1_scale=w1_scale, w2_scale=w2_scale)


def test_scatter_moe_supported_positive_and_vmem_parity_on_cpu() -> None:
    """Verify positive admission, VMEM parity, num_tokens==0, and FP8 rejection."""
    hidden_size = 2048
    inter_size = 512
    num_groups = 4
    num_tokens = 64
    num_routes = 256
    block_size = 256
    hidden_spec = jax.ShapeDtypeStruct((num_tokens, hidden_size), jnp.bfloat16)
    base_weights = _make_scatter_weight_specs(num_groups, hidden_size, inter_size)
    base_weights_3d = dataclasses.replace(
        base_weights,
        w1_scale=jax.ShapeDtypeStruct(
            (num_groups, hidden_size // block_size, 2 * inter_size), jnp.float32
        ),
        w2_scale=jax.ShapeDtypeStruct(
            (num_groups, inter_size // block_size, hidden_size), jnp.float32
        ),
    )
    base_cfg = ScatterMoESupportConfig(
        num_routes=num_routes,
        max_local_routes=num_routes,
        activation="silu",
        use_sparse_core=True,
        onehot_moe_permute_threshold=512,
    )
    mesh = AbstractMesh((), (), (), abstract_device=AbstractDevice("TPU7x", 1, "tpu"))
    with use_abstract_mesh(mesh):
        assert scatter_moe_supported(hidden_spec, base_weights, base_cfg)
        assert scatter_moe_supported(hidden_spec, base_weights_3d, base_cfg)

        tail_opts = ScatterOptions(
            num_recv_rows=64,
            num_extra_recv_rows=64,
            axes=("dp", "tp"),
            axis_sizes=(2, 4),
            mlp=MlpOptions(fuse_act="silu", down_parts=1, maybe_quantize_lhs=False),
            tail_topk=4,
            tail_extra_rows_per_token=4,
        )
        assert scatter_moe_supported(
            hidden_spec,
            base_weights,
            dataclasses.replace(base_cfg, scatter_options=tail_opts),
        )

        # VMEM parity with mlp_scatter_supported (exact required passes; -1 fails).
        rows_spec = jax.ShapeDtypeStruct((num_routes, hidden_size), jnp.bfloat16)
        sizes_spec = jax.ShapeDtypeStruct((num_groups,), jnp.int32)
        mlp_w = MlpWeights(
            w1=base_weights.w1,
            w2=base_weights.w2,
            w1_scale=base_weights.w1_scale,
            w2_scale=base_weights.w2_scale,
        )
        plan = _make_scatter_launch_plan(
            rows_spec,
            mlp_w,
            sizes_spec,
            jax.ShapeDtypeStruct((1,), jnp.int32),
            tail_opts,
        )
        assert plan is not None
        assert base_weights.w1_scale is not None
        assert base_weights.w2_scale is not None
        required = _mlp_vmem_bytes(
            plan.cfgs,
            base_weights.w1_scale.shape[1],
            base_weights.w2_scale.shape[1],
            scale_sublane_tiling=pltpu.get_tpu_info().get_sublane_tiling(jnp.float32),
            stage_rows=plan.stage_rows,
        )
        exact_tail = dataclasses.replace(
            tail_opts,
            mlp=dataclasses.replace(tail_opts.mlp, vmem_limit_bytes=required),
        )
        under_tail = dataclasses.replace(
            tail_opts,
            mlp=dataclasses.replace(tail_opts.mlp, vmem_limit_bytes=required - 1),
        )
        assert scatter_moe_supported(
            hidden_spec,
            base_weights,
            dataclasses.replace(base_cfg, scatter_options=exact_tail),
        )
        assert not scatter_moe_supported(
            hidden_spec,
            base_weights,
            dataclasses.replace(base_cfg, scatter_options=under_tail),
        )

        # Zero tokens must be rejected even when num_routes > 0.
        zero_tokens_hidden = jax.ShapeDtypeStruct((0, hidden_size), jnp.bfloat16)
        assert not scatter_moe_supported(zero_tokens_hidden, base_weights, base_cfg)

        # FP8 weights require LHS quantization on TPU7x and are rejected.
        fp8_weights = _make_scatter_weight_specs(
            num_groups, hidden_size, inter_size, dtype=jnp.float8_e4m3fn
        )
        assert not scatter_moe_supported(hidden_spec, fp8_weights, base_cfg)

        # owner_output_mode_enabled=True disables scatter admission explicitly.
        assert not scatter_moe_supported(
            hidden_spec,
            base_weights,
            dataclasses.replace(base_cfg, owner_output_mode_enabled=True),
        )

        # Block-16 (< mxu_column_size=256 on TPU7x) must be rejected.
        block16_weights = _make_scatter_weight_specs(
            num_groups, hidden_size, inter_size, block_size=16
        )
        assert not scatter_moe_supported(hidden_spec, block16_weights, base_cfg)


def test_scatter_moe_supported_negative_boundaries_on_cpu() -> None:
    """Verify CPU prechecks in scatter_moe_supported reject invalid configs."""
    hidden_size = 2048
    inter_size = 512
    num_groups = 4
    num_tokens = 64
    num_routes = 256
    hidden_spec = jax.ShapeDtypeStruct((num_tokens, hidden_size), jnp.bfloat16)
    base_weights = _make_scatter_weight_specs(num_groups, hidden_size, inter_size)
    base_cfg = ScatterMoESupportConfig(
        num_routes=num_routes,
        max_local_routes=num_routes,
        activation="silu",
        use_sparse_core=True,
        onehot_moe_permute_threshold=512,
    )

    bf16_weights = ScatterMoEWeights(
        w1=jax.ShapeDtypeStruct(
            (num_groups, hidden_size, 2 * inter_size), jnp.bfloat16
        ),
        w2=jax.ShapeDtypeStruct((num_groups, inter_size, hidden_size), jnp.bfloat16),
    )
    assert not scatter_moe_supported(hidden_spec, bf16_weights, base_cfg)

    bias_w1 = jax.ShapeDtypeStruct((num_groups, 1, 2 * inter_size), jnp.bfloat16)
    bias_w2 = jax.ShapeDtypeStruct((num_groups, 1, hidden_size), jnp.bfloat16)
    assert not scatter_moe_supported(
        hidden_spec, dataclasses.replace(base_weights, w1_bias=bias_w1), base_cfg
    )
    assert not scatter_moe_supported(
        hidden_spec, dataclasses.replace(base_weights, w2_bias=bias_w2), base_cfg
    )

    over_cap = 4097
    assert not scatter_moe_supported(
        hidden_spec,
        base_weights,
        dataclasses.replace(
            base_cfg,
            num_routes=over_cap,
            max_local_routes=over_cap,
            onehot_moe_permute_threshold=over_cap,
        ),
    )
    assert not scatter_moe_supported(
        hidden_spec,
        base_weights,
        dataclasses.replace(base_cfg, onehot_moe_permute_threshold=num_routes - 1),
    )
    assert not scatter_moe_supported(
        hidden_spec, base_weights, dataclasses.replace(base_cfg, use_sparse_core=False)
    )
    misaligned_hidden = jax.ShapeDtypeStruct((num_tokens, 1024), jnp.bfloat16)
    misaligned_weights = _make_scatter_weight_specs(num_groups, 1024, inter_size)
    assert not scatter_moe_supported(misaligned_hidden, misaligned_weights, base_cfg)
    mixed_w2 = jax.ShapeDtypeStruct(
        (num_groups, inter_size, hidden_size), jnp.float8_e4m3fn
    )
    assert not scatter_moe_supported(
        hidden_spec, dataclasses.replace(base_weights, w2=mixed_w2), base_cfg
    )
    fp32_hidden = jax.ShapeDtypeStruct((num_tokens, hidden_size), jnp.float32)
    assert not scatter_moe_supported(fp32_hidden, base_weights, base_cfg)

    w1_2d = jax.ShapeDtypeStruct((hidden_size, 2 * inter_size), jnp.float4_e2m1fn)
    w2_2d = jax.ShapeDtypeStruct((inter_size, hidden_size), jnp.float4_e2m1fn)
    w1_4d = jax.ShapeDtypeStruct(
        (1, num_groups, hidden_size, 2 * inter_size), jnp.float4_e2m1fn
    )
    w2_4d = jax.ShapeDtypeStruct(
        (1, num_groups, inter_size, hidden_size), jnp.float4_e2m1fn
    )
    block_size = 256
    w1_scale_u8_3d = jax.ShapeDtypeStruct(
        (num_groups, hidden_size // block_size, 2 * inter_size), jnp.uint8
    )
    w2_scale_u8_3d = jax.ShapeDtypeStruct(
        (num_groups, inter_size // block_size, hidden_size), jnp.uint8
    )
    for bad_weights in (
        dataclasses.replace(base_weights, w1=w1_2d),
        dataclasses.replace(base_weights, w2=w2_2d),
        dataclasses.replace(base_weights, w1=w1_4d),
        dataclasses.replace(base_weights, w2=w2_4d),
        dataclasses.replace(
            base_weights, w1_scale=w1_scale_u8_3d, w2_scale=w2_scale_u8_3d
        ),
    ):
        assert not scatter_moe_supported(hidden_spec, bad_weights, base_cfg)


def _build_test_scatter_route_plan(
    route_arrays: tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array],
    local_num_experts: int,
    max_local_routes: int,
    *,
    skip_padded_tokens: bool = False,
) -> ScatterRoutePlan:
    """Build a real ``ScatterRoutePlan`` in tests by sorting local routes in JAX.

    Args:
        route_arrays: ``(topk_weights, topk_ids, experts_start, row_member,
            row_dest)`` arrays for one rank.
        local_num_experts: Number of experts hosted locally.
        max_local_routes: Maximum local routes materialized.
        skip_padded_tokens: Whether zero-weight routes are dropped.

    Returns:
        Expert-ordered ``ScatterRoutePlan`` with bounded ``group_sizes``.
    """
    topk_weights, topk_ids, experts_start, row_member, row_dest = route_arrays
    topk = topk_ids.shape[1]
    num_routes = topk_ids.shape[0] * topk
    finite_w = jnp.where(jnp.isfinite(topk_weights), topk_weights, 0)
    local_ids = topk_ids.astype(jnp.int32) - experts_start.astype(jnp.int32).reshape(())
    in_shard = (local_ids >= 0) & (local_ids < local_num_experts)
    ids = jnp.where(in_shard, local_ids, -1).reshape(-1)
    valid = (ids >= 0) & (finite_w.reshape(-1) != 0) if skip_padded_tokens else ids >= 0
    route_bits = max(1, (num_routes - 1).bit_length())
    keys = jnp.where(valid, ids, local_num_experts)
    packed = jax.lax.sort(
        jnp.left_shift(keys, route_bits) | jnp.arange(num_routes, dtype=jnp.int32)
    )[:max_local_routes]
    route_sorted = jnp.bitwise_and(packed, (1 << route_bits) - 1)
    kept_experts = jnp.right_shift(packed, route_bits)
    token_sorted = route_sorted // topk
    group_sizes = jnp.bincount(kept_experts, length=local_num_experts + 1)[
        :local_num_experts
    ].astype(jnp.int32)
    return ScatterRoutePlan(
        token_sorted=token_sorted,
        group_sizes=group_sizes,
        dest_member=row_member[token_sorted],
        dest_row=row_dest.reshape(-1)[route_sorted],
    )


def test_onehot_permute_on_cpu() -> None:
    """Verify onehot_permute gathers valid rows, zeros out-of-range, isolates NaN."""
    hidden = jnp.array(
        [[1.0, 2.0], [3.0, 4.0], [jnp.nan, 5.0], [7.0, 8.0]], dtype=jnp.bfloat16
    )
    permuted = onehot_permute(hidden, jnp.array([0, 1, 3, 99], dtype=jnp.int32))
    assert bool(jnp.all(jnp.isfinite(permuted.astype(jnp.float32))))
    np.testing.assert_array_equal(
        np.asarray(permuted[:3]), np.asarray(hidden[jnp.array([0, 1, 3])])
    )
    np.testing.assert_array_equal(
        np.asarray(permuted[3]), np.zeros((2,), dtype=np.float32)
    )


def test_onehot_moe_local_routes_nan_isolation_and_id_overflow_on_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify onehot_moe_local_routes isolates NaNs and rejects shift-overflow IDs."""
    recorded_group_sizes: list[np.ndarray] = []

    def _cpu_identity_expert_mlp(
        x: jax.Array,
        _weights: ExpertMlpWeights,
        group_sizes: jax.Array,
        _group_offset: jax.Array,
        _options: ExpertMlpOptions,
    ) -> jax.Array:
        """Pure-JAX CPU substitute returning x for computed prefix and NaN past it."""
        recorded_group_sizes.append(np.asarray(group_sizes, dtype=np.int32))
        active = jnp.sum(group_sizes, dtype=jnp.int32)
        computed = jnp.arange(x.shape[0], dtype=jnp.int32) < active
        return jnp.where(computed[:, None], x, jnp.nan)

    monkeypatch.setattr(fused_moe_gmm, "expert_mlp", _cpu_identity_expert_mlp)
    num_experts = 4
    hidden_size = 4
    # Token 0 valid (experts 0, 1); token 1 has unused NaN activation; token 2
    # has valid expert 1 + invalid -1 with NaN weight; token 3 has 1 << 29
    # which overflows left_shift into 0 unless gated by ids < local_num_experts;
    # token 4 has valid expert 0 with NaN weight, which must be zeroed so
    # 0 * NaN in the combine matmul cannot poison unrelated tokens.
    hidden = jnp.array(
        [
            [1.0, 2.0, 3.0, 4.0],
            [jnp.nan, jnp.nan, jnp.nan, jnp.nan],
            [5.0, 6.0, 7.0, 8.0],
            [9.0, 10.0, 11.0, 12.0],
            [13.0, 14.0, 15.0, 16.0],
        ],
        dtype=jnp.bfloat16,
    )
    topk_ids = jnp.array(
        [[0, 1], [-1, -1], [1, -1], [1 << 29, 1 << 29], [0, -1]], dtype=jnp.int32
    )
    topk_weights = jnp.array(
        [
            [0.5, 0.25],
            [jnp.nan, 0.0],
            [1.0, jnp.nan],
            [0.5, 0.5],
            [jnp.nan, 0.0],
        ],
        dtype=jnp.bfloat16,
    )
    dummy_weights = ExpertMlpWeights(
        w1=jnp.zeros((num_experts, hidden_size, 8), dtype=jnp.bfloat16),
        w1_scale=None,
        w1_bias=None,
        w2=jnp.zeros((num_experts, 4, hidden_size), dtype=jnp.bfloat16),
        w2_scale=None,
        w2_bias=None,
    )
    out = onehot_moe_local_routes(
        LocalRoutesInputs(
            hidden_states=hidden,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
        ),
        dummy_weights,
        LocalRoutesOptions(
            max_local_routes=6,
            padded_hidden_size=hidden_size,
            activation="silu",
            skip_padded_tokens=True,
        ),
    )
    assert len(recorded_group_sizes) == 1
    assert recorded_group_sizes[0].tolist() == [1, 2, 0, 0]
    out_f32 = np.asarray(out, dtype=np.float32)
    assert bool(np.all(np.isfinite(out_f32)))
    np.testing.assert_allclose(out_f32[0], np.array([0.75, 1.5, 2.25, 3.0]), atol=1e-2)
    np.testing.assert_array_equal(
        out_f32[1], np.zeros((hidden_size,), dtype=np.float32)
    )
    np.testing.assert_allclose(out_f32[2], np.array([5.0, 6.0, 7.0, 8.0]), atol=1e-2)
    np.testing.assert_array_equal(
        out_f32[3], np.zeros((hidden_size,), dtype=np.float32)
    )
    np.testing.assert_array_equal(
        out_f32[4], np.zeros((hidden_size,), dtype=np.float32)
    )


def test_onehot_moe_local_routes_over_cap_truncation_and_int32_overflow_on_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify group_sizes counts only kept prefix past cap and int32 overflow raises."""
    recorded_group_sizes: list[np.ndarray] = []

    def _cpu_identity_expert_mlp(
        x: jax.Array,
        _weights: ExpertMlpWeights,
        group_sizes: jax.Array,
        _group_offset: jax.Array,
        _options: ExpertMlpOptions,
    ) -> jax.Array:
        """Pure-JAX CPU substitute returning x for computed prefix and NaN past it."""
        recorded_group_sizes.append(np.asarray(group_sizes, dtype=np.int32))
        active = jnp.sum(group_sizes, dtype=jnp.int32)
        computed = jnp.arange(x.shape[0], dtype=jnp.int32) < active
        return jnp.where(computed[:, None], x, jnp.nan)

    monkeypatch.setattr(fused_moe_gmm, "expert_mlp", _cpu_identity_expert_mlp)
    num_experts = 4
    hidden_size = 4
    # 6 valid local routes (2 for expert 0, 2 for expert 1, 2 for expert 2),
    # capped to max_local_routes=3: kept prefix holds expert 0 (2) and expert 1 (1).
    hidden = jnp.array(
        [[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0], [9.0, 10.0, 11.0, 12.0]],
        dtype=jnp.bfloat16,
    )
    topk_ids = jnp.array([[0, 2], [1, 0], [2, 1]], dtype=jnp.int32)
    topk_weights = jnp.array(
        [[0.5, 0.25], [0.5, 0.25], [0.5, 0.25]], dtype=jnp.bfloat16
    )
    dummy_weights = ExpertMlpWeights(
        w1=jnp.zeros((num_experts, hidden_size, 8), dtype=jnp.bfloat16),
        w1_scale=None,
        w1_bias=None,
        w2=jnp.zeros((num_experts, 4, hidden_size), dtype=jnp.bfloat16),
        w2_scale=None,
        w2_bias=None,
    )
    out = onehot_moe_local_routes(
        LocalRoutesInputs(
            hidden_states=hidden,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
        ),
        dummy_weights,
        LocalRoutesOptions(
            max_local_routes=3,
            padded_hidden_size=hidden_size,
            activation="silu",
            skip_padded_tokens=True,
        ),
    )
    assert len(recorded_group_sizes) == 1
    assert recorded_group_sizes[0].tolist() == [2, 1, 0, 0]
    out_f32 = np.asarray(out, dtype=np.float32)
    assert bool(np.all(np.isfinite(out_f32)))
    np.testing.assert_allclose(out_f32[0], np.array([0.5, 1.0, 1.5, 2.0]), atol=1e-2)
    np.testing.assert_allclose(out_f32[1], np.array([3.75, 4.5, 5.25, 6.0]), atol=1e-2)
    np.testing.assert_array_equal(
        out_f32[2], np.zeros((hidden_size,), dtype=np.float32)
    )

    # Packed key bit-width overflow: local_num_experts=(1 << 27) (28 bits) +
    # route_bits=3 (num_routes=8) == 31 == _INT32_VALUE_BITS must raise ValueError.
    huge_experts = 1 << 27
    huge_inputs = LocalRoutesInputs(
        hidden_states=jax.ShapeDtypeStruct((4, hidden_size), jnp.bfloat16),
        topk_weights=jax.ShapeDtypeStruct((4, 2), jnp.bfloat16),
        topk_ids=jax.ShapeDtypeStruct((4, 2), jnp.int32),
    )
    huge_weights = ExpertMlpWeights(
        w1=jax.ShapeDtypeStruct((huge_experts, hidden_size, 8), jnp.bfloat16),
        w1_scale=None,
        w1_bias=None,
        w2=jax.ShapeDtypeStruct((huge_experts, 4, hidden_size), jnp.bfloat16),
        w2_scale=None,
        w2_bias=None,
    )
    with pytest.raises(ValueError, match="exceeds int32 range"):
        jax.eval_shape(
            functools.partial(
                onehot_moe_local_routes,
                options=LocalRoutesOptions(
                    max_local_routes=4,
                    padded_hidden_size=hidden_size,
                    activation="silu",
                ),
            ),
            huge_inputs,
            huge_weights,
        )


def _make_owner_mode_trace_inputs() -> tuple[tuple[object, ...], dict[str, object]]:
    """Build abstract inputs and static kwargs for owner-mode trace tests."""
    num_tokens = 8
    topk = 2
    num_experts = 4
    hidden_size = 1024
    inter_size = 512
    block_size = 256
    args: tuple[object, ...] = (
        jax.ShapeDtypeStruct((num_tokens, hidden_size), jnp.bfloat16),
        jax.ShapeDtypeStruct(
            (num_experts, hidden_size, 2 * inter_size), jnp.float4_e2m1fn
        ),
        jax.ShapeDtypeStruct((num_experts, inter_size, hidden_size), jnp.float4_e2m1fn),
        jax.ShapeDtypeStruct(
            (num_experts, hidden_size // block_size, 1, 2 * inter_size), jnp.float32
        ),
        jax.ShapeDtypeStruct(
            (num_experts, inter_size // block_size, 1, hidden_size), jnp.float32
        ),
        None,
        None,
        jax.ShapeDtypeStruct((num_tokens, topk), jnp.bfloat16),
        jax.ShapeDtypeStruct((num_tokens, topk), jnp.int32),
    )
    kwargs: dict[str, object] = {
        "experts_start": jax.ShapeDtypeStruct((), jnp.int32),
        "topk": topk,
        "activation": "silu",
        "use_ep": True,
        "use_sparse_core": True,
        "onehot_moe_permute_threshold": 64,
        "max_local_routes": 12,
    }
    return args, kwargs


def test_fused_moe_func_retraces_on_owner_output_mode_toggle_on_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify toggling TPU_MOE_OWNER_OUTPUT_MODE retraces fused_moe_func cleanly."""
    local_route_traces: list[int] = []
    routed_prepare_traces: list[int] = []
    orig_local_routes = fused_moe_gmm.onehot_moe_local_routes
    orig_prepare = fused_moe_gmm.prepare_routed_gmm_inputs

    def _counting_local_routes(
        inputs: LocalRoutesInputs,
        weights: ExpertMlpWeights,
        options: LocalRoutesOptions,
    ) -> jax.Array:
        """Record each trace entry into onehot_moe_local_routes."""
        local_route_traces.append(options.max_local_routes)
        return orig_local_routes(inputs, weights, options)

    def _counting_prepare(*args: object, **kwargs: object) -> object:
        """Record each trace entry into prepare_routed_gmm_inputs."""
        routed_prepare_traces.append(1)
        return orig_prepare(*args, **kwargs)

    monkeypatch.setattr(
        fused_moe_gmm, "onehot_moe_local_routes", _counting_local_routes
    )
    monkeypatch.setattr(fused_moe_gmm, "prepare_routed_gmm_inputs", _counting_prepare)
    fused_moe_func.clear_cache()

    args, kwargs = _make_owner_mode_trace_inputs()
    mesh = AbstractMesh((), (), (), abstract_device=AbstractDevice("TPU7x", 1, "tpu"))
    try:
        with use_abstract_mesh(mesh):
            monkeypatch.setattr(envs, "TPU_MOE_OWNER_OUTPUT_MODE", "off")
            assert not resolve_owner_output_mode()
            assert resolve_owner_output_mode(owner_output_mode_enabled=True)
            traced_off = fused_moe_func.trace(
                *args,
                owner_output_mode_enabled=resolve_owner_output_mode(),
                **kwargs,
            )
            assert local_route_traces == [12]
            assert routed_prepare_traces == []

            # Flipping env to "on" retraces via resolve_owner_output_mode.
            monkeypatch.setattr(envs, "TPU_MOE_OWNER_OUTPUT_MODE", "on")
            assert resolve_owner_output_mode()
            assert not resolve_owner_output_mode(owner_output_mode_enabled=False)
            traced_on = fused_moe_func.trace(
                *args,
                owner_output_mode_enabled=resolve_owner_output_mode(),
                **kwargs,
            )
            assert local_route_traces == [12]
            assert routed_prepare_traces == [1]
            assert str(traced_off.jaxpr) != str(traced_on.jaxpr)

            # Explicit owner_output_mode_enabled=False overrides env="on".
            traced_explicit = fused_moe_func.trace(
                *args, owner_output_mode_enabled=False, **kwargs
            )
            assert str(traced_explicit.jaxpr) == str(traced_off.jaxpr)

            # Default owner_output_mode_enabled=None resolves env at trace time
            # once the JIT cache is cleared.
            fused_moe_func.clear_cache()
            monkeypatch.setattr(envs, "TPU_MOE_OWNER_OUTPUT_MODE", "on")
            traced_default_on = fused_moe_func.trace(*args, **kwargs)
            assert local_route_traces == [12]
            assert routed_prepare_traces == [1, 1]
            assert str(traced_default_on.jaxpr) == str(traced_on.jaxpr)

            fused_moe_func.clear_cache()
            monkeypatch.setattr(envs, "TPU_MOE_OWNER_OUTPUT_MODE", "off")
            traced_default_off = fused_moe_func.trace(*args, **kwargs)
            assert local_route_traces == [12, 12]
            assert routed_prepare_traces == [1, 1]
            assert str(traced_default_off.jaxpr) == str(traced_off.jaxpr)
    finally:
        fused_moe_func.clear_cache()


def test_fused_moe_func_eval_shape_with_static_topk() -> None:
    """Verify jax.eval_shape(fused_moe_func, ..., topk=...) keeps static args static."""
    num_tokens = 8
    topk = 2
    num_experts = 4
    hidden_size = 1024
    inter_size = 512
    block_size = 256
    args = (
        jax.ShapeDtypeStruct((num_tokens, hidden_size), jnp.bfloat16),
        jax.ShapeDtypeStruct(
            (num_experts, hidden_size, 2 * inter_size), jnp.float4_e2m1fn
        ),
        jax.ShapeDtypeStruct((num_experts, inter_size, hidden_size), jnp.float4_e2m1fn),
        jax.ShapeDtypeStruct(
            (num_experts, hidden_size // block_size, 1, 2 * inter_size), jnp.float32
        ),
        jax.ShapeDtypeStruct(
            (num_experts, inter_size // block_size, 1, hidden_size), jnp.float32
        ),
        None,
        None,
        jax.ShapeDtypeStruct((num_tokens, topk), jnp.bfloat16),
        jax.ShapeDtypeStruct((num_tokens, topk), jnp.int32),
    )
    mesh = AbstractMesh((), (), (), abstract_device=AbstractDevice("TPU7x", 1, "tpu"))
    with use_abstract_mesh(mesh):
        # Minimal static-topk eval_shape pattern (used by dense-expert shape tests).
        out_minimal = jax.eval_shape(fused_moe_func, *args, topk=topk)
        assert out_minimal.shape == (num_tokens, hidden_size)
        assert out_minimal.dtype == jnp.bfloat16

        for owner_mode in (False, True):
            out = jax.eval_shape(
                fused_moe_func,
                *args,
                experts_start=jax.ShapeDtypeStruct((), jnp.int32),
                topk=topk,
                activation="silu",
                use_ep=True,
                use_sparse_core=True,
                onehot_moe_permute_threshold=64,
                max_local_routes=12,
                owner_output_mode_enabled=owner_mode,
            )
            assert out.shape == (num_tokens, hidden_size)
            assert out.dtype == jnp.bfloat16


def test_onehot_local_routes_allowed_flags() -> None:
    """Verify _onehot_local_routes_allowed respects explicit static flags."""
    assert not _onehot_local_routes_allowed(
        local_routes=64,
        use_sparse_core=True,
        onehot_moe_permute_threshold=512,
        owner_output_mode_enabled=True,
    )
    assert _onehot_local_routes_allowed(
        local_routes=64,
        use_sparse_core=True,
        onehot_moe_permute_threshold=512,
        owner_output_mode_enabled=False,
    )
    assert not _onehot_local_routes_allowed(
        local_routes=0,
        use_sparse_core=True,
        onehot_moe_permute_threshold=512,
        owner_output_mode_enabled=False,
    )


def _make_planned_scatter_eval_case(
    mode: str,
) -> tuple[
    PlannedScatterInputs,
    MlpWeights,
    PlannedScatterOptions,
    tuple[tuple[int, ...], ...] | None,
]:
    """Build abstract inputs, weights, options, and expected shapes for eval_shape.

    Args:
        mode: Case selector (``missing_w1_scale``, ``missing_w2_scale``,
            ``extra_only``, ``tail_only``, or ``tail_with_extra``).

    Returns:
        Tuple ``(inputs, weights, options, expected_shapes)``, where
        ``expected_shapes`` is ``None`` for error cases, a 1-tuple for a single
        output array, or a 2-tuple for ``(recv, extra_recv)``.
    """
    hidden_size = 2048
    inter_size = 512
    num_experts = 4
    max_routes = 16
    row_lanes = hidden_size // SCATTER_ROW_SUBLANES
    topk, tp_size, tokens_per_tp = 3, 4, 5
    extra_recv_only, extra_rows_only = 24, 12

    scale_spec = _make_scatter_weight_specs(num_experts, hidden_size, inter_size)
    weights = MlpWeights(
        w1=scale_spec.w1,
        w2=scale_spec.w2,
        w1_scale=None if mode == "missing_w1_scale" else scale_spec.w1_scale,
        w2_scale=None if mode == "missing_w2_scale" else scale_spec.w2_scale,
    )
    use_extra = mode in ("extra_only", "tail_with_extra")
    use_tail = mode in ("tail_only", "tail_with_extra")
    extra_rows = extra_rows_only if mode == "extra_only" else tp_size * tokens_per_tp
    extra = (
        ScatterExtraInputs(
            rows=jax.ShapeDtypeStruct(
                (extra_rows, SCATTER_ROW_SUBLANES, row_lanes), jnp.bfloat16
            ),
            dest_member=jax.ShapeDtypeStruct((extra_rows,), jnp.int32),
            dest_row=jax.ShapeDtypeStruct((extra_rows,), jnp.int32),
            expected_counts=jax.ShapeDtypeStruct((2,), jnp.int32),
        )
        if use_extra
        else None
    )
    tail = (
        OwnerTailInputs(
            routes=OwnerRouteTable(
                tp_rank=jax.ShapeDtypeStruct((topk, tokens_per_tp), jnp.int32),
                dp_pos=jax.ShapeDtypeStruct((topk, tokens_per_tp), jnp.int32),
                sent=jax.ShapeDtypeStruct((topk, tokens_per_tp), jnp.int32),
                weight=jax.ShapeDtypeStruct((topk, tokens_per_tp), jnp.float32),
            ),
            fits=jax.ShapeDtypeStruct((1,), jnp.int32),
        )
        if use_tail
        else None
    )
    inputs = PlannedScatterInputs(
        hidden_states=jax.ShapeDtypeStruct((8, hidden_size), jnp.bfloat16),
        route_plan=ScatterRoutePlan(
            token_sorted=jax.ShapeDtypeStruct((max_routes,), jnp.int32),
            group_sizes=jax.ShapeDtypeStruct((num_experts,), jnp.int32),
            dest_member=jax.ShapeDtypeStruct((max_routes,), jnp.int32),
            dest_row=jax.ShapeDtypeStruct((max_routes,), jnp.int32),
        ),
        member_id=jax.ShapeDtypeStruct((1,), jnp.int32),
        expected_recv=jax.ShapeDtypeStruct((1,), jnp.int32),
        extra=extra,
        tail=tail,
    )
    options = PlannedScatterOptions(
        activation="silu",
        num_recv_rows=topk * tokens_per_tp if use_tail else extra_recv_only,
        num_extra_recv_rows=extra_rows if use_extra else 0,
        axes=("dp", "tp"),
        axis_sizes=(2, tp_size),
    )
    if mode.startswith("missing_"):
        return inputs, weights, options, None
    if mode == "extra_only":
        return (
            inputs,
            weights,
            options,
            (
                (extra_recv_only, SCATTER_ROW_SUBLANES, row_lanes),
                (extra_rows_only, SCATTER_ROW_SUBLANES, row_lanes),
            ),
        )
    return (
        inputs,
        weights,
        options,
        ((tp_size * tokens_per_tp, SCATTER_ROW_SUBLANES, row_lanes),),
    )


@pytest.mark.parametrize(
    "mode",
    [
        "missing_w1_scale",
        "missing_w2_scale",
        "extra_only",
        "tail_only",
        "tail_with_extra",
    ],
)
def test_fused_moe_scatter_planned_eval_shape_on_cpu(mode: str) -> None:
    """Verify fused_moe_scatter_planned scale validation and return shapes on CPU."""
    inputs, weights, options, expected_shapes = _make_planned_scatter_eval_case(mode)
    mesh = AbstractMesh((), (), (), abstract_device=AbstractDevice("TPU7x", 1, "tpu"))
    with use_abstract_mesh(mesh):
        if expected_shapes is None:
            with pytest.raises(ValueError, match="requires block-scaled"):
                jax.eval_shape(
                    functools.partial(fused_moe_scatter_planned, options=options),
                    inputs,
                    weights,
                )
            return
        result = jax.eval_shape(
            functools.partial(fused_moe_scatter_planned, options=options),
            inputs,
            weights,
        )
    if mode == "extra_only":
        assert isinstance(result, tuple)
        out, extra_out = result
        assert out.shape == expected_shapes[0]
        assert extra_out.shape == expected_shapes[1]
        assert out.dtype == jnp.bfloat16
        assert extra_out.dtype == jnp.bfloat16
    else:
        assert isinstance(result, jax.ShapeDtypeStruct)
        assert result.shape == expected_shapes[0]
        assert result.dtype == jnp.bfloat16


def _reference_bounded_local_routes(
    hidden: jax.Array,
    weights: ExpertMlpWeights,
    local_ids: jax.Array,
    topk_weights: jax.Array,
    max_local_routes: int,
) -> np.ndarray:
    """Compute reference output for bounded local routes using two-call gmm_v2."""
    num_tokens, hidden_size = hidden.shape
    num_experts, topk = weights.w1.shape[0], local_ids.shape[1]
    ids_np = np.asarray(local_ids, dtype=np.int32)
    weights_np = np.asarray(topk_weights, dtype=np.float32)
    kept: list[tuple[int, int, int, float]] = []
    for tok_idx in range(num_tokens):
        for k_idx in range(topk):
            exp_id = int(ids_np[tok_idx, k_idx])
            w_val = float(weights_np[tok_idx, k_idx])
            if 0 <= exp_id < num_experts and w_val != 0.0:
                kept.append((exp_id, tok_idx * topk + k_idx, tok_idx, w_val))
    kept.sort(key=lambda entry: (entry[0], entry[1]))
    kept = kept[:max_local_routes]
    token_order = [entry[2] for entry in kept]
    if len(token_order) < max_local_routes:
        token_order.extend([0] * (max_local_routes - len(token_order)))
    group_counts = np.zeros((num_experts,), dtype=np.int32)
    for exp_id, _, _, _ in kept:
        group_counts[exp_id] += 1
    permuted = hidden[jnp.asarray(token_order, dtype=jnp.int32)]
    mlp_out = np.asarray(
        expert_mlp(
            permuted,
            weights,
            jnp.asarray(group_counts, dtype=jnp.int32),
            jnp.array([0], dtype=jnp.int32),
            ExpertMlpOptions(activation="silu"),
        ),
        dtype=np.float32,
    )
    expected = np.zeros((num_tokens, hidden_size), dtype=np.float32)
    for out_idx, (_, _, tok_idx, w_val) in enumerate(kept):
        expected[tok_idx] += w_val * mlp_out[out_idx]
    return expected


@pytest.mark.tpu_test
def test_onehot_moe_local_routes_and_fused_moe_func_bounded_routes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify bounded local routes cap group_sizes and row_info bypasses fast path."""
    _require_tpu()
    num_tokens = 8
    topk = 2
    num_experts = 4
    hidden_size = 2048
    inter_size = 512
    rng = np.random.default_rng(29)
    hidden = jnp.asarray(
        rng.standard_normal((num_tokens, hidden_size)) * 0.2, dtype=jnp.bfloat16
    )
    mlp_w = _make_fp4_scatter_weights(num_experts, hidden_size, inter_size, seed=31)
    expert_w = ExpertMlpWeights(
        w1=mlp_w.w1,
        w1_scale=mlp_w.w1_scale,
        w1_bias=None,
        w2=mlp_w.w2,
        w2_scale=mlp_w.w2_scale,
        w2_bias=None,
    )
    topk_ids = jnp.array(
        [[0, 1], [1, 2], [2, 3], [3, 0], [0, 2], [1, 3], [5, 6], [6, 7]],
        dtype=jnp.int32,
    )
    local_ids = jnp.where(topk_ids < num_experts, topk_ids, -1)
    topk_weights = jnp.full((num_tokens, topk), 0.5, dtype=jnp.bfloat16)

    capped_routes = 8
    capped_out = onehot_moe_local_routes(
        LocalRoutesInputs(
            hidden_states=hidden,
            topk_weights=topk_weights,
            topk_ids=local_ids,
        ),
        expert_w,
        LocalRoutesOptions(
            max_local_routes=capped_routes,
            padded_hidden_size=hidden_size,
            activation="silu",
            skip_padded_tokens=True,
        ),
    )
    expected_capped = _reference_bounded_local_routes(
        hidden, expert_w, local_ids, topk_weights, capped_routes
    )
    np.testing.assert_allclose(
        np.asarray(capped_out, dtype=np.float32),
        expected_capped,
        rtol=2e-2,
        atol=1e-2,
    )

    experts_start = jnp.array(0, dtype=jnp.int32)
    bounded_cap = 12
    common = {
        "experts_start": experts_start,
        "topk": topk,
        "activation": "silu",
        "use_ep": True,
        "use_sparse_core": True,
        "onehot_moe_permute_threshold": 64,
        "skip_padded_tokens": True,
    }
    observed_caps: list[int] = []
    orig_local = fused_moe_gmm.onehot_moe_local_routes

    def _recording_local(
        inputs: LocalRoutesInputs,
        weights: ExpertMlpWeights,
        options: LocalRoutesOptions,
    ) -> jax.Array:
        """Record max_local_routes passed to onehot_moe_local_routes."""
        observed_caps.append(options.max_local_routes)
        return orig_local(inputs, weights, options)

    monkeypatch.setattr(fused_moe_gmm, "onehot_moe_local_routes", _recording_local)
    fused_moe_func.clear_cache()
    try:
        bounded_out = fused_moe_func(
            hidden,
            mlp_w.w1,
            mlp_w.w2,
            mlp_w.w1_scale,
            mlp_w.w2_scale,
            None,
            None,
            topk_weights,
            topk_ids,
            max_local_routes=bounded_cap,
            **common,
        )
        assert observed_caps == [bounded_cap]
        baseline_out = fused_moe_func(
            hidden,
            mlp_w.w1,
            mlp_w.w2,
            mlp_w.w1_scale,
            mlp_w.w2_scale,
            None,
            None,
            topk_weights,
            topk_ids,
            max_local_routes=0,
            **common,
        )
        np.testing.assert_allclose(
            np.asarray(bounded_out, dtype=np.float32),
            np.asarray(baseline_out, dtype=np.float32),
            rtol=2e-2,
            atol=1e-2,
        )

        tight_common = {**common, "onehot_moe_permute_threshold": bounded_cap}
        tight_out = fused_moe_func(
            hidden,
            mlp_w.w1,
            mlp_w.w2,
            mlp_w.w1_scale,
            mlp_w.w2_scale,
            None,
            None,
            topk_weights,
            topk_ids,
            max_local_routes=bounded_cap,
            **tight_common,
        )
        assert observed_caps == [bounded_cap, bounded_cap]
        expected_tight = _reference_bounded_local_routes(
            hidden, expert_w, local_ids, topk_weights, bounded_cap
        )
        np.testing.assert_allclose(
            np.asarray(tight_out, dtype=np.float32),
            expected_tight,
            rtol=2e-2,
            atol=1e-2,
        )
    finally:
        fused_moe_func.clear_cache()

    valid_rows = 3
    row_info = jnp.arange(hidden.shape[0]) >= valid_rows
    masked_bounded = fused_moe_func(
        hidden,
        mlp_w.w1,
        mlp_w.w2,
        mlp_w.w1_scale,
        mlp_w.w2_scale,
        None,
        None,
        topk_weights,
        topk_ids,
        row_info=row_info,
        max_local_routes=12,
        **common,
    )
    masked_baseline = fused_moe_func(
        hidden,
        mlp_w.w1,
        mlp_w.w2,
        mlp_w.w1_scale,
        mlp_w.w2_scale,
        None,
        None,
        topk_weights,
        topk_ids,
        row_info=row_info,
        max_local_routes=0,
        **common,
    )
    np.testing.assert_array_equal(
        np.asarray(masked_bounded), np.asarray(masked_baseline)
    )
    assert (
        float(jnp.max(jnp.abs(masked_bounded[valid_rows:].astype(jnp.float32)))) == 0.0
    )
    assert (
        float(jnp.max(jnp.abs(masked_bounded[:valid_rows].astype(jnp.float32)))) > 0.0
    )


@pytest.mark.tpu_test
def test_scatter_moe_supported_tpu_boundaries() -> None:
    """Verify scatter_moe_supported accepts block-256 FP4 and rejects block-16."""
    _require_tpu()
    hidden_size = 2048
    inter_size = 512
    num_groups = 4
    hidden_spec = jax.ShapeDtypeStruct((64, hidden_size), jnp.bfloat16)
    cfg = ScatterMoESupportConfig(
        num_routes=256,
        max_local_routes=256,
        activation="silu",
        use_sparse_core=True,
        onehot_moe_permute_threshold=512,
    )
    valid_weights = _make_scatter_weight_specs(
        num_groups, hidden_size, inter_size, block_size=256
    )
    assert scatter_moe_supported(hidden_spec, valid_weights, cfg)
    block16_weights = _make_scatter_weight_specs(
        num_groups, hidden_size, inter_size, block_size=16
    )
    assert not scatter_moe_supported(hidden_spec, block16_weights, cfg)


@dataclasses.dataclass(frozen=True, slots=True)
class _PlannedScatterCase:
    """Workload case for ``test_fused_moe_scatter_planned_parity``."""

    num_tokens: int
    topk: int
    skip_padded: bool = False
    zero_expert_mask: bool = False
    max_local_routes: int | None = None


def _build_planned_scatter_fixture(
    case: _PlannedScatterCase,
    num_ranks: int,
    local_num_experts: int,
    hidden_size: int,
) -> tuple[tuple[jax.Array, ...], list[ScatterRoutePlan]]:
    """Build per-rank inputs, expected remote counts, and host route plans.

    Args:
        case: Workload geometry and padding flags.
        num_ranks: Active mesh rank count.
        local_num_experts: Local expert count per rank.
        hidden_size: Model hidden dimension.

    Returns:
        Pair ``(shard_inputs_tuple, plans_host)``.
    """
    total_experts = local_num_experts * num_ranks
    num_routes = case.num_tokens * case.topk
    max_local_routes = case.max_local_routes or num_routes
    rng = np.random.default_rng(13 + case.num_tokens)
    hidden_all = jnp.asarray(
        rng.standard_normal((num_ranks, case.num_tokens, hidden_size)) * 0.25,
        dtype=jnp.bfloat16,
    )
    ids_np = np.zeros((num_ranks, case.num_tokens, case.topk), dtype=np.int32)
    weights_np = np.full((num_ranks, case.num_tokens, case.topk), 0.5, dtype=np.float32)
    for rank_id in range(num_ranks):
        for tok_idx in range(case.num_tokens):
            for k_idx in range(case.topk):
                exp_id = (rank_id + tok_idx + k_idx) % total_experts
                if case.zero_expert_mask and (exp_id % local_num_experts) == 1:
                    exp_id = (exp_id // local_num_experts) * local_num_experts
                ids_np[rank_id, tok_idx, k_idx] = exp_id
        if case.skip_padded and case.num_tokens > 1:
            weights_np[rank_id, -1, :] = 0.0
    ids_all = jnp.asarray(ids_np, dtype=jnp.int32)
    weights_all = jnp.asarray(weights_np, dtype=jnp.bfloat16)
    row_member_all = jnp.asarray(
        np.broadcast_to(
            np.arange(case.num_tokens, dtype=np.int32)[None, :] % num_ranks,
            (num_ranks, case.num_tokens),
        )
    )
    row_dest_all = jnp.asarray(
        np.stack(
            [
                (r * num_routes + np.arange(num_routes, dtype=np.int32)).reshape(
                    case.num_tokens, case.topk
                )
                for r in range(num_ranks)
            ],
            axis=0,
        )
    )
    experts_start_all = jnp.arange(num_ranks, dtype=jnp.int32) * local_num_experts
    expected_recv_np = np.zeros((num_ranks, 1), dtype=np.int32)
    plans_host: list[ScatterRoutePlan] = []
    for rank_id in range(num_ranks):
        plan_r = _build_test_scatter_route_plan(
            (
                weights_all[rank_id],
                ids_all[rank_id],
                experts_start_all[rank_id],
                row_member_all[rank_id],
                row_dest_all[rank_id],
            ),
            local_num_experts,
            max_local_routes,
            skip_padded_tokens=case.skip_padded,
        )
        plans_host.append(plan_r)
        active = int(jnp.sum(plan_r.group_sizes))
        for idx in range(active):
            target = int(plan_r.dest_member[idx])
            if target != rank_id:
                expected_recv_np[target, 0] += 1
    bundle = (
        hidden_all,
        weights_all,
        ids_all,
        experts_start_all,
        row_member_all,
        row_dest_all,
        jnp.arange(num_ranks, dtype=jnp.int32)[:, None],
        jnp.asarray(expected_recv_np, dtype=jnp.int32),
    )
    return bundle, plans_host


def _verify_planned_scatter_outputs(
    actual_2d: np.ndarray,
    hidden_all: jax.Array,
    per_rank_weights: list[MlpWeights],
    plans_host: list[ScatterRoutePlan],
) -> None:
    """Assert every scattered output row matches two-call ``gmm_v2`` bitwise.

    Args:
        actual_2d: Received outputs ``[num_ranks, num_recv_rows, hidden_size]``.
        hidden_all: Per-rank input activations ``[num_ranks, tokens, hidden]``.
        per_rank_weights: Per-rank block-scaled FP4 weights.
        plans_host: Expected expert-ordered route plans per rank.
    """
    checked = 0
    for rank_id, plan_r in enumerate(plans_host):
        active = int(jnp.sum(plan_r.group_sizes))
        if active == 0:
            continue
        x_perm = onehot_permute(hidden_all[rank_id], plan_r.token_sorted)
        inter_ref = gmm_v2(
            x_perm,
            per_rank_weights[rank_id].w1,
            plan_r.group_sizes,
            rhs_scale=per_rank_weights[rank_id].w1_scale,
            group_offset=jnp.int32(0),
            fuse_act="silu",
            maybe_quantize_lhs=False,
            zero_initialize=False,
        )
        ref_out = np.asarray(
            gmm_v2(
                inter_ref,
                per_rank_weights[rank_id].w2,
                plan_r.group_sizes,
                rhs_scale=per_rank_weights[rank_id].w2_scale,
                group_offset=jnp.int32(0),
                maybe_quantize_lhs=False,
                zero_initialize=False,
                preferred_element_type=jnp.bfloat16,
            )
        )
        assert np.abs(ref_out[:active].astype(np.float32)).max() > 0
        for row_idx in range(active):
            target_rank = int(plan_r.dest_member[row_idx])
            target_row = int(plan_r.dest_row[row_idx])
            np.testing.assert_array_equal(
                actual_2d[target_rank, target_row].view(np.uint16),
                ref_out[row_idx].view(np.uint16),
            )
            checked += 1
    assert checked > 0


@pytest.mark.multichip
@pytest.mark.parametrize(
    "case",
    [
        _PlannedScatterCase(1, 2, skip_padded=False, zero_expert_mask=False),
        _PlannedScatterCase(16, 2, skip_padded=False, zero_expert_mask=False),
        _PlannedScatterCase(
            16, 2, skip_padded=False, zero_expert_mask=False, max_local_routes=12
        ),
        _PlannedScatterCase(33, 2, skip_padded=True, zero_expert_mask=True),
    ],
    ids=[
        "m1_single_token",
        "m32_routes",
        "m32_capped_max_local_routes",
        "m66_skip_padded_zero_expert",
    ],
)
def test_fused_moe_scatter_planned_parity(case: _PlannedScatterCase) -> None:
    """Verify fused_moe_scatter_planned matches two-call gmm_v2 bitwise.

    Args:
        case: Token count, top-k, route cap, padded-skip, and zero-expert flags.
    """
    _require_tpu()
    devices = jax.devices()
    min_ranks = 2
    if len(devices) < min_ranks:
        pytest.fail(f"Expected at least {min_ranks} TPU devices, got {len(devices)}.")
    num_ranks = min_ranks
    mesh = Mesh(np.asarray(devices[:num_ranks]), ("ep",))
    hidden_size = 2048
    inter_size = 512
    local_num_experts = 3
    num_routes = case.num_tokens * case.topk
    max_local_routes = case.max_local_routes or num_routes
    num_recv_rows = num_ranks * num_routes

    per_rank_weights = [
        _make_fp4_scatter_weights(
            local_num_experts, hidden_size, inter_size, seed=7 + r
        )
        for r in range(num_ranks)
    ]
    stacked_weights = jax.tree_util.tree_map(
        lambda *arrs: jnp.stack(arrs, axis=0), *per_rank_weights
    )
    inputs_bundle, plans_host = _build_planned_scatter_fixture(
        case, num_ranks, local_num_experts, hidden_size
    )
    if case.max_local_routes is not None:
        assert all(
            int(jnp.sum(plan_r.group_sizes)) == max_local_routes
            for plan_r in plans_host
        )
    scatter_opts = PlannedScatterOptions(
        activation="silu",
        num_recv_rows=num_recv_rows,
        axes=("ep",),
        axis_sizes=(num_ranks,),
        collective_id=SCATTER_FULL_COLLECTIVE_ID,
    )

    def _run_planned(
        shard_bundle: tuple[jax.Array, ...],
        weights_shard: MlpWeights,
    ) -> jax.Array:
        """Build route plan and invoke ``fused_moe_scatter_planned`` on one shard."""
        hs, tw, tid, es, rm, rd, me, exp = (arr[0] for arr in shard_bundle)
        unbatched_w = jax.tree_util.tree_map(lambda arr: arr[0], weights_shard)
        plan = _build_test_scatter_route_plan(
            (tw, tid, es, rm, rd),
            local_num_experts,
            max_local_routes,
            skip_padded_tokens=case.skip_padded,
        )
        out = fused_moe_scatter_planned(
            PlannedScatterInputs(
                hidden_states=hs,
                route_plan=plan,
                member_id=me,
                expected_recv=exp,
            ),
            unbatched_w,
            options=scatter_opts,
        )
        assert isinstance(out, jax.Array)
        return out[None]

    spec = P("ep")
    actual = jax.jit(
        jax.shard_map(
            _run_planned,
            mesh=mesh,
            in_specs=(spec, spec),
            out_specs=spec,
            check_vma=False,
        )
    )(inputs_bundle, stacked_weights)
    expected_shape = (
        num_ranks,
        num_recv_rows,
        SCATTER_ROW_SUBLANES,
        hidden_size // SCATTER_ROW_SUBLANES,
    )
    assert actual.shape == expected_shape
    actual_2d = np.asarray(actual).reshape(num_ranks, num_recv_rows, hidden_size)
    _verify_planned_scatter_outputs(
        actual_2d, inputs_bundle[0], per_rank_weights, plans_host
    )
