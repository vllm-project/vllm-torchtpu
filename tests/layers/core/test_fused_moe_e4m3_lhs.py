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
"""CPU tests of the e4m3 hidden rows in fused_moe_func (TPU_MOE_SP_E4M3_LHS):
the routed rows are gathered as e4m3 (int8 on the SparseCore gather) with an
XLA take of their scales, handed to gmm_v2_mlp as its pre-quantized lhs, and
every other path takes the rows dequantized; plus the env gate."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import vllm_torchtpu.envs as envs
from vllm_torchtpu.kernels.megablox import gmm_v2 as G
from vllm_torchtpu.layers.core import fused_moe_gmm
from vllm_torchtpu.layers.core.fused_moe_gmm import (
    fused_moe_func,
    prepare_routed_gmm_inputs,
)

F4, F8 = jnp.float4_e2m1fn, jnp.float8_e4m3fn
T, HID, FF, E, TOPK = 64, 256, 128, 4, 2


def test_env_flag_default_off(monkeypatch):
    monkeypatch.delenv("TPU_MOE_SP_E4M3_LHS", raising=False)
    assert envs.TPU_MOE_SP_E4M3_LHS is False
    monkeypatch.setenv("TPU_MOE_SP_E4M3_LHS", "1")
    assert envs.TPU_MOE_SP_E4M3_LHS is True


def _rows(key, t=T):
    x = jax.random.normal(key, (t, HID), jnp.float32)
    return G.quantize_rows_fp8(x)


def _routing(key, t=T):
    ids = jax.random.randint(key, (t, TOPK), 0, 2 * E, jnp.int32)  # half non-local
    ids = jnp.where(ids >= E, -1, ids)
    w = jnp.linspace(0.1, 0.9, t * TOPK, dtype=jnp.float32).reshape(t, TOPK)
    return ids, w.astype(jnp.bfloat16)


def _fake_gather(calls):
    def gather(hs, idx, _off, _cnt):
        calls.append(hs.dtype)
        return hs[idx]

    return gather


def test_prepare_routed_gathers_e4m3_and_scales_on_sc(monkeypatch):
    calls = []
    monkeypatch.setattr(fused_moe_gmm, "ragged_gather_v2", _fake_gather(calls))
    x8, rs = _rows(jax.random.key(0))
    ids, w = _routing(jax.random.key(1))
    common = dict(
        local_num_experts=E,
        topk=TOPK,
        use_ep=True,
        use_sparse_core=True,
        onehot_moe_permute_threshold=0,
        with_valid_count=True,
    )
    ref = prepare_routed_gmm_inputs(G.dequantize_rows_fp8(x8, rs), ids, w, **common)
    got = prepare_routed_gmm_inputs(x8, ids, w, hidden_row_scale=rs, **common)
    # The SparseCore gather took the e4m3 rows as they are (no XLA bitcast)
    # and the lane-broadcast f32 scales (no XLA take).
    assert calls == [jnp.bfloat16, F8, jnp.float32]
    assert len(got) == len(ref) + 1
    x, scale = got[0], got[-1]
    assert x.dtype == F8 and scale.shape == (T * TOPK, 128)
    idx = got[5]  # token_indices_sorted
    np.testing.assert_array_equal(
        np.asarray(jax.lax.bitcast_convert_type(x, jnp.int8)),
        np.asarray(jax.lax.bitcast_convert_type(x8[idx], jnp.int8)),
    )
    np.testing.assert_array_equal(
        np.asarray(scale), np.broadcast_to(np.asarray(rs[idx]), (T * TOPK, 128))
    )
    # Dequantizing the routed rows gives the bf16 path's routed rows.
    np.testing.assert_array_equal(
        np.asarray(G.dequantize_rows_fp8(x, scale)), np.asarray(ref[0])
    )
    for a, b in zip(got[1:-1], ref[1:]):
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b))


def _weights(key):
    k1, k2 = jax.random.split(key)
    w1 = (jax.random.randint(k1, (E, HID, 2 * FF), -6, 7) * 0.5).astype(F4)
    w2 = (jax.random.randint(k2, (E, FF, HID), -6, 7) * 0.5).astype(F4)
    s1 = jnp.full((E, HID // 128, 1, 2 * FF), 0.01, jnp.float32)
    s2 = jnp.full((E, FF // 128, 1, HID), 0.01, jnp.float32)
    return w1, w2, s1, s2


def _install_fakes(monkeypatch, seen):
    """gmm_v2_mlp / ragged_gather_reduce as jnp references (no TPU)."""
    monkeypatch.setattr(fused_moe_gmm, "ragged_gather_v2", _fake_gather([]))

    def fake_mlp(
        x,
        w1,
        w2,
        gs,
        rhs1_scale=None,
        rhs2_scale=None,
        group_offset=None,
        *,
        preferred_element_type=None,
        lhs_row_scale=None,
        **kw,
    ):
        seen.append((x.dtype, lhs_row_scale is not None, preferred_element_type))
        lhs = x if lhs_row_scale is None else G.dequantize_rows_fp8(x, lhs_row_scale)
        m = x.shape[0]
        gid = jnp.minimum(
            jnp.searchsorted(jnp.cumsum(gs), jnp.arange(m), side="right"), E - 1
        )
        h = jnp.einsum(
            "mk,mkn->mn", lhs.astype(jnp.float32), w1[gid].astype(jnp.float32)
        )
        a = jax.nn.silu(h[:, :FF]) * h[:, FF:]
        out = jnp.einsum("mk,mkn->mn", a, w2[gid].astype(jnp.float32))
        return out.astype(preferred_element_type)

    monkeypatch.setattr(fused_moe_gmm, "gmm_v2_mlp", fake_mlp)

    def fake_reduce(rows, revert, w, valid, reduce_group_size):
        r = rows[revert].reshape(-1, reduce_group_size, rows.shape[-1])
        wv = jnp.where(valid, w, 0).astype(jnp.float32).reshape(-1, reduce_group_size)
        return (r.astype(jnp.float32) * wv[..., None]).sum(1).astype(rows.dtype)

    monkeypatch.setattr(fused_moe_gmm, "ragged_gather_reduce", fake_reduce)
    monkeypatch.setattr(fused_moe_gmm, "_TC_COMBINE_MIN_TOKENS", 0)
    monkeypatch.setattr(envs, "TPU_MOE_TC_COMBINE", False, raising=False)


@pytest.mark.parametrize("threshold,expect_e4m3", [(0, True), (T * TOPK, False)])
def test_fused_moe_func_e4m3_rows_match_bf16(monkeypatch, threshold, expect_e4m3):
    """Same result as the dequantized rows (the fake GMM dequantizes too);
    only the SparseCore-gathered fp4 path hands e4m3 rows to gmm_v2_mlp."""
    seen = []
    _install_fakes(monkeypatch, seen)
    x8, rs = _rows(jax.random.key(2))
    ids, w = _routing(jax.random.key(3))
    w1, w2, s1, s2 = _weights(jax.random.key(4))
    kw = dict(
        topk=TOPK,
        activation="silu",
        use_ep=True,
        use_sparse_core=True,
        onehot_moe_permute_threshold=threshold,
    )
    es = jnp.zeros((), jnp.int32)
    ref = fused_moe_func.__wrapped__(
        G.dequantize_rows_fp8(x8, rs), w1, w2, s1, s2, None, None, w, ids, es, **kw
    )
    got = fused_moe_func.__wrapped__(
        x8, w1, w2, s1, s2, None, None, w, ids, es, hidden_row_scale=rs, **kw
    )
    assert got.dtype == jnp.bfloat16 and got.shape == (T, HID)
    np.testing.assert_array_equal(np.asarray(got), np.asarray(ref))
    if expect_e4m3:
        assert seen == [(jnp.bfloat16, False, jnp.bfloat16), (F8, True, jnp.bfloat16)]
    else:
        # One-hot permute step: the rows were dequantized up front.
        assert all(not s[1] for s in seen)


def test_e4m3_lhs_applies_gate():
    w1, w2, _, _ = _weights(jax.random.key(5))
    sds = jax.ShapeDtypeStruct
    common = dict(
        topk=4,
        use_ep=True,
        use_sparse_core=True,
        onehot_moe_permute_threshold=2048,
        rhs_quant_dtype=None,
        dual=False,
    )
    ok = fused_moe_gmm._e4m3_lhs_applies
    assert ok(sds((8192, HID), F8), w1, w2, None, None, **common)
    # bf16 rows, one-hot sized steps, non-EP, no SparseCore, padded hidden.
    assert not ok(sds((8192, HID), jnp.bfloat16), w1, w2, None, None, **common)
    assert not ok(sds((512, HID), F8), w1, w2, None, None, **common)
    assert not ok(
        sds((8192, HID), F8), w1, w2, None, None, **{**common, "use_ep": False}
    )
    assert not ok(
        sds((8192, HID), F8), w1, w2, None, None, **{**common, "use_sparse_core": False}
    )
    assert not ok(sds((8192, HID - 128), F8), w1, w2, None, None, **common)
    # Non-fp4 experts take bf16 rows.
    assert not ok(
        sds((8192, HID), F8), w1.astype(jnp.bfloat16), w2, None, None, **common
    )


def _words(x8):
    """The int32 words [T / 4, H] of e4m3 rows (row 4i + j in byte j of word
    row i: `sp_norm.add_norm_quant`'s ``words``)."""
    u8 = jax.lax.bitcast_convert_type(x8, jnp.uint8)
    return jax.lax.bitcast_convert_type(
        u8.reshape(x8.shape[0] // 4, 4, x8.shape[1]).swapaxes(1, 2), jnp.int32
    )


def test_fused_moe_func_row_words_match_e4m3(monkeypatch):
    """TPU_MINIMAX_M3_SP_FFN_WORDS: int32 row words take the same path and give
    the e4m3 rows' result bit for bit (the permute reads them with
    ``rows_dtype``); a step off the SparseCore e4m3 permute raises."""
    from vllm_torchtpu.kernels.sparse_core import ragged_gather_v2 as rg

    seen = []
    _install_fakes(monkeypatch, seen)
    dtypes = []

    def gather(hs, idx, off, cnt, rows_dtype=None):
        dtypes.append((hs.dtype, rows_dtype))
        return rg.ragged_gather_v2(hs, idx, off, cnt, rows_dtype=rows_dtype)

    monkeypatch.setattr(fused_moe_gmm, "ragged_gather_v2", gather)
    x8, rs = _rows(jax.random.key(6))
    ids, w = _routing(jax.random.key(7))
    w1, w2, s1, s2 = _weights(jax.random.key(8))
    kw = dict(
        topk=TOPK,
        activation="silu",
        use_ep=True,
        use_sparse_core=True,
        onehot_moe_permute_threshold=0,
    )
    es = jnp.zeros((), jnp.int32)
    f = fused_moe_func.__wrapped__
    want = f(x8, w1, w2, s1, s2, None, None, w, ids, es, hidden_row_scale=rs, **kw)
    got = f(
        _words(x8), w1, w2, s1, s2, None, None, w, ids, es, hidden_row_scale=rs, **kw
    )
    np.testing.assert_array_equal(np.asarray(got), np.asarray(want))
    assert (jnp.int32, jnp.float8_e4m3fn) in dtypes
    with pytest.raises(ValueError, match="TPU_MINIMAX_M3_SP_FFN_WORDS"):
        f(
            _words(x8),
            w1,
            w2,
            s1,
            s2,
            None,
            None,
            w,
            ids,
            es,
            hidden_row_scale=rs,
            **{**kw, "onehot_moe_permute_threshold": T * TOPK},
        )
