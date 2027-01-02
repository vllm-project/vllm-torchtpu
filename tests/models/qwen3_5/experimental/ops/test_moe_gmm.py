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
"""The ragged all-to-all exchange's MoE expert GMMs (`ops/gmm.py`, which the
fused-MoE copy `ops/fused_moe.py` runs) and the exchange's step-sized one-hot
threshold (`ops/exchange_gmm.py`)."""

import types

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental.pallas import tpu as pltpu

import vllm_torchtpu.envs as envs
from vllm_torchtpu.layers.core.fused_moe_gmm import quantize_to_native_fp4_kmajor
from vllm_torchtpu.models.qwen3_5.experimental.ops import exchange_gmm, gmm
from vllm_torchtpu.models.qwen3_5.experimental.ops.fused_moe import fused_moe_func
from vllm_torchtpu.models.qwen3_5.experimental.ops.gmm import expert_mlp


def _require_tpu() -> None:
    try:
        backend = jax.default_backend()
    except Exception as exc:
        pytest.fail(f"JAX TPU backend failed to initialize: {exc}")
    if backend != "tpu":
        pytest.fail(f"Expected JAX TPU backend, got {backend}.")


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


def test_onehot_threshold_auto_covers_the_decode_step(monkeypatch):
    # Main's variable does not reach the exchange's threshold.
    monkeypatch.setattr(envs, "ONEHOT_MOE_PERMUTE_THRESHOLD", 0, raising=False)
    monkeypatch.setattr(
        pltpu,
        "get_tpu_info",
        lambda: _fake_tpu_info(_fake_sc_info(16, 2, 16)),
    )
    resolve = exchange_gmm.resolve_onehot_permute_threshold
    # A 96-token top-10 decode step (960 rows) lies above the 511-row block
    # cutoff, so the threshold rises to it; a smaller step keeps the block
    # cutoff, and a step beyond the decode cap stops at the cap.
    assert resolve(960) == 960
    assert resolve(240) == 511
    assert resolve(10**6) == exchange_gmm._ONEHOT_DECODE_CAP


def test_onehot_threshold_decode_rows_keep_explicit_and_no_sc_values(monkeypatch):
    # On a SparseCore chip the auto threshold for this step would be 960, so
    # only an explicit value that wins gives the values below.
    monkeypatch.setattr(
        pltpu,
        "get_tpu_info",
        lambda: _fake_tpu_info(_fake_sc_info(16, 2, 16)),
    )
    resolve = exchange_gmm.resolve_onehot_permute_threshold
    assert resolve(960, explicit=0) == 0
    assert resolve(960, explicit=100) == 100
    assert resolve(960, explicit=-1) == 960
    assert resolve(960) == 960
    monkeypatch.setattr(pltpu, "get_tpu_info", lambda: _fake_tpu_info(None))
    assert resolve(960) == 0


@pytest.mark.parametrize("lookahead", [False, True])
def test_gmm_wrapper_passes_the_weight_lookahead(monkeypatch, lookahead):
    """``weight_lookahead`` (decode path a2a_weight_lookahead) reaches every
    expert gmm_v2 call."""
    seen = []
    monkeypatch.setattr(
        gmm,
        "gmm_v2",
        lambda **kwargs: seen.append(kwargs["weight_lookahead"]),
    )
    gmm.gmm_wrapper(
        jnp.zeros((8, 256), jnp.bfloat16),
        jnp.zeros((2, 256, 256), jnp.bfloat16),
        None,
        None,
        jnp.zeros((2,), jnp.int32),
        jnp.zeros((1,), jnp.int32),
        weight_lookahead=lookahead,
    )
    assert seen == [lookahead]


def _record_expert_mlp_kernels(monkeypatch, reason=None, real_admission=False):
    """Replaces both kernels of `expert_mlp`, and its admission check unless
    `real_admission`."""
    calls, logs = [], []

    def gmm_wrapper(lhs, rhs, *args, fuse_act=None, **kwargs):
        calls.append(("gmm_v2", lhs.shape, fuse_act))
        cols = rhs.shape[-1] // 2 if fuse_act else rhs.shape[-1]
        return jnp.zeros((lhs.shape[0], cols), lhs.dtype)

    def gmm_v2_mlp(x, w1, w2, group_sizes, w1_scale, w2_scale, offset, **kwargs):
        calls.append(("gmm_v2_mlp", x.shape, kwargs["fuse_act"], offset.shape))
        assert kwargs["maybe_quantize_lhs"] is False  # fp4 weights
        return jnp.zeros((x.shape[0], w2.shape[-1]), x.dtype)

    monkeypatch.setattr(gmm, "gmm_wrapper", gmm_wrapper)
    monkeypatch.setattr(gmm, "gmm_v2_mlp", gmm_v2_mlp)
    if not real_admission:
        monkeypatch.setattr(gmm, "mlp_unsupported_reason", lambda *a, **k: reason)
    monkeypatch.setattr(gmm.logger, "info_once", lambda msg, *a: logs.append(msg % a))
    return calls, logs


def _expert_mlp_call(
    num_rows,
    w2_dtype=jnp.float4_e2m1fn,
    w1_dtype=jnp.float4_e2m1fn,
    rhs_quant_dtype=None,
    fused_mlp=True,
):
    hidden, inter, experts = 256, 256, 4
    # Packed weights hold several values per stored element along K.
    packing = gmm.get_packing_factor(jnp.dtype(w1_dtype), rhs_quant_dtype)
    w1 = jnp.zeros((experts, hidden // packing, 2 * inter), w1_dtype)
    w2 = jnp.zeros((experts, inter // packing, hidden), w2_dtype)
    s1 = jnp.ones((experts, 1, 1, 2 * inter), jnp.float32)
    s2 = jnp.ones((experts, 1, 1, hidden), jnp.float32)
    return expert_mlp(
        jnp.zeros((num_rows, hidden), jnp.bfloat16),
        w1,
        s1,
        w2,
        s2,
        jnp.zeros((experts,), jnp.int32),
        activation="silu",
        rhs_quant_dtype=rhs_quant_dtype,
        fused_mlp=fused_mlp,
    )


def test_expert_mlp_runs_one_kernel_up_to_the_row_cap(monkeypatch):
    calls, logs = _record_expert_mlp_kernels(monkeypatch)
    cap = gmm._MLP_KERNEL_MAX_ROWS
    assert _expert_mlp_call(cap).shape == (cap, 256)
    assert calls == [("gmm_v2_mlp", (cap, 256), "silu", ())]
    assert logs == []
    calls.clear()
    assert _expert_mlp_call(cap + 1).shape == (cap + 1, 256)
    assert calls == [
        ("gmm_v2", (cap + 1, 256), "silu"),
        ("gmm_v2", (cap + 1, 256), None),
    ]
    assert logs == [
        f"MoE expert MLP runs as two gmm_v2 kernels: {cap + 1} routed rows exceed {cap}"
    ]


def test_expert_mlp_keeps_two_kernels_without_fused_mlp(monkeypatch):
    # Read by nothing: the switch is the decode path a2a_fused_expert_mlp.
    monkeypatch.setenv("TPU_MOE_FUSED_EXPERT_MLP", "1")
    calls, logs = _record_expert_mlp_kernels(monkeypatch)

    def no_admission(*args, **kwargs):
        raise AssertionError("admission checked with the fused kernel off")

    monkeypatch.setattr(gmm, "mlp_unsupported_reason", no_admission)
    _expert_mlp_call(64, fused_mlp=False)
    assert [c[0] for c in calls] == ["gmm_v2", "gmm_v2"]
    assert logs == []


def test_expert_mlp_logs_why_it_keeps_two_kernels(monkeypatch):
    calls, logs = _record_expert_mlp_kernels(monkeypatch, reason="w1_scale is None")
    _expert_mlp_call(64)
    assert [c[0] for c in calls] == ["gmm_v2", "gmm_v2"]
    assert logs == ["MoE expert MLP runs as two gmm_v2 kernels: w1_scale is None"]

    calls, logs = _record_expert_mlp_kernels(monkeypatch)
    _expert_mlp_call(64, w2_dtype=jnp.float8_e4m3fn)
    assert [c[0] for c in calls] == ["gmm_v2", "gmm_v2"]
    assert logs == [
        "MoE expert MLP runs as two gmm_v2 kernels: w1 dtype float4_e2m1fn "
        "differs from w2 dtype float8_e4m3fn"
    ]


def _fp8_capable_tpu_info(monkeypatch):
    """A chip with fp8 MXU support, as gmm_v2's tiling and admission read it."""
    monkeypatch.setattr(
        pltpu,
        "get_tpu_info",
        lambda: types.SimpleNamespace(
            mxu_column_size=256,
            num_lanes=128,
            vmem_capacity_bytes=64 * 1024 * 1024,
            smem_capacity_bytes=1024 * 1024,
            fp8_ops_per_second=1,
            int8_ops_per_second=0,
            get_sublane_tiling=lambda dtype: (
                8 * (32 // jax.dtypes.itemsize_bits(dtype))
            ),
        ),
    )


@pytest.mark.parametrize(
    "inputs, reason",
    [
        pytest.param({}, None, id="fp4"),
        # The two calls quantize fp8 weights' activations to fp8 on this chip.
        pytest.param(
            dict(w1_dtype=jnp.float8_e4m3fn, w2_dtype=jnp.float8_e4m3fn),
            "gate/up activations quantize to float8_e4m3fn",
            id="fp8",
        ),
        # Two fp4 values per float8_e4m3fn element, as compressed-tensors W4A16
        # stores fp4 experts.
        pytest.param(
            dict(
                w1_dtype=jnp.float8_e4m3fn,
                w2_dtype=jnp.float8_e4m3fn,
                rhs_quant_dtype=jnp.float4_e2m1fn,
            ),
            "gate/up weights pack float4_e2m1fn in float8_e4m3fn",
            id="packed_fp4",
        ),
    ],
)
def test_expert_mlp_admission_on_an_fp8_chip(monkeypatch, inputs, reason):
    """`expert_mlp` with the real `mlp_unsupported_reason`: it passes the
    activation quantization of the two calls and the packed dtype."""
    _fp8_capable_tpu_info(monkeypatch)
    calls, logs = _record_expert_mlp_kernels(monkeypatch, real_admission=True)
    assert _expert_mlp_call(64, **inputs).shape == (64, 256)
    if reason is None:
        assert [c[0] for c in calls] == ["gmm_v2_mlp"]
        assert logs == []
    else:
        assert [c[0] for c in calls] == ["gmm_v2", "gmm_v2"]
        assert logs == [f"MoE expert MLP runs as two gmm_v2 kernels: {reason}"]


@pytest.mark.tpu_test
def test_fused_moe_func_one_mlp_kernel_matches_two_bitwise():
    """With ``fused_expert_mlp``, a decode-sized step of the fused-MoE copy
    runs gate/up and down as one kernel, bit for bit the output of the two
    gmm_v2 kernels."""
    _require_tpu()

    num_tokens, hidden, inter, num_experts, topk = 32, 1024, 512, 16, 4
    local = num_experts // 2
    k_h, k_r, k_w1, k_w2 = jax.random.split(jax.random.key(3), 4)
    hidden_states = jax.random.normal(k_h, (num_tokens, hidden), jnp.bfloat16)
    w1, s1 = quantize_to_native_fp4_kmajor(
        jax.random.normal(k_w1, (local, hidden, 2 * inter)) / 8, 256, pack=False
    )
    w2, s2 = quantize_to_native_fp4_kmajor(
        jax.random.normal(k_w2, (local, inter, hidden)) / 8, 256, pack=False
    )
    scores = jax.nn.softmax(jax.random.normal(k_r, (num_tokens, num_experts)))
    topk_weights, topk_ids = jax.lax.top_k(scores, topk)
    args = (
        hidden_states,
        w1,
        w2,
        s1,
        s2,
        topk_weights.astype(jnp.bfloat16),
        topk_ids.astype(jnp.int32),
        jnp.int32(local),
    )
    kwargs = dict(topk=topk, activation="silu", use_sparse_core=False)

    fused_moe_func.clear_cache()
    try:
        one_hlo = fused_moe_func.lower(*args, **kwargs, fused_expert_mlp=True).as_text()
        one = fused_moe_func(*args, **kwargs, fused_expert_mlp=True)
        fused_moe_func.clear_cache()
        two_hlo = fused_moe_func.lower(*args, **kwargs).as_text()
        two = fused_moe_func(*args, **kwargs)
    finally:
        fused_moe_func.clear_cache()

    assert "gmm_v2_mlp" in one_hlo
    assert "gmm_v2_mlp" not in two_hlo
    assert np.abs(np.asarray(two, np.float32)).max() > 0
    np.testing.assert_array_equal(
        np.asarray(jax.lax.bitcast_convert_type(one, jnp.uint16)),
        np.asarray(jax.lax.bitcast_convert_type(two, jnp.uint16)),
    )
