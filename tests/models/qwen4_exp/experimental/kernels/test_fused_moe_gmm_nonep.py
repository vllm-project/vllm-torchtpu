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
"""Bitwise identity and tracing tests for the model-owned non-EP MoE kernels.

The CPU tests cover pure-JAX routing (packed-sort permutation, chunked dispatch,
presorted combine metadata), packed FP8 LHS encoding, tiling/validation guards,
Pallas tracing with TPU v7x metadata, and the Torch/JAX ``pallas.jax_op``
bridge; the TPU tests run ``fused_moe_func``, ``gmm_v2``, ``gmm_mlp_v2``, and
``ragged_gather_reduce_v3`` end to end at the Qwen3.8 PP8xTP1 prefill shape
(512 experts, top-10, hidden 2560, intermediate 640, per-channel FP8 weights).
"""

import types

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.models.qwen4_exp.experimental.kernels.nonep_moe import (
    fused_moe_gmm,
    gmm_v2,
    ragged_gather_reduce_v3,
    ragged_gather_v2,
    vllm_adapter,
)

prepare_routed_gmm_inputs = fused_moe_gmm.prepare_routed_gmm_inputs

HIDDEN = 2560
EXPERTS = 512
TOPK = 10
INTER = 640


def _bits(x: jax.Array) -> np.ndarray:
    """Raw bit pattern, so NaN payloads and signed zeros compare exactly."""
    a = np.asarray(x)
    return a.view(np.uint16) if a.dtype.itemsize == 2 else a.view(np.uint32)


def _hidden(rows: int, cols: int, seed: int = 0) -> jax.Array:
    x = np.asarray(
        jax.random.normal(jax.random.key(seed), (rows, cols), jnp.float32).astype(
            jnp.bfloat16
        )
    ).copy()
    # A gather must copy bits, special values included.
    x[0, 0], x[1, 1], x[2, 2] = np.nan, -0.0, np.inf
    return jnp.asarray(x)


def _routing(tokens: int, seed: int = 1) -> tuple[jax.Array, jax.Array]:
    """Distinct top-k expert ids per token and softmax-like weights."""
    rng = np.random.default_rng(seed)
    ids = np.stack([rng.choice(EXPERTS, TOPK, replace=False) for _ in range(tokens)])
    w = rng.random((tokens, TOPK)).astype(np.float32)
    w /= w.sum(axis=1, keepdims=True)
    return jnp.asarray(ids, jnp.int32), jnp.asarray(w, jnp.bfloat16)


def _fp8_per_channel(key, shape):
    """Per-output-channel fp8 weight [E, K, N] and its f32 scale [E, 1, 1, N]."""
    w = jax.random.normal(key, shape, jnp.float32) / 16
    amax = jnp.max(jnp.abs(w), axis=1, keepdims=True)
    scale = amax / float(jnp.finfo(jnp.float8_e4m3fn).max)
    q = (w / scale).astype(jnp.float8_e4m3fn)
    return q, scale[:, :, None, :].astype(jnp.float32)


def _pin_tpu_7x(monkeypatch):
    from jax._src import tpu_info as ti
    from jax._src.pallas.mosaic import tpu_info as pti
    from jax.experimental.pallas import tpu as pltpu

    info = ti.get_tpu_info_for_chip(ti.ChipVersion.TPU_7X, 1)
    for mod in (pltpu, ti, pti):
        monkeypatch.setattr(mod, "get_tpu_info", lambda: info, raising=False)
    return info


def _ref_gmm(epvs=None, packs=None, buckets=None, lhs_packed_dtypes=None):
    """Pure-JAX stand-in for gmm_wrapper that records forwarded static knobs."""
    epvs = [] if epvs is None else epvs
    packs = [] if packs is None else packs
    buckets = [] if buckets is None else buckets
    lhs_packed_dtypes = [] if lhs_packed_dtypes is None else lhs_packed_dtypes

    def gmm(
        lhs,
        rhs,
        rhs_scale,
        rhs_bias,
        group_sizes,
        group_offset,
        zero_initialize=False,
        fuse_act=None,
        preferred_element_type=None,
        rhs_quant_dtype=None,
        experts_per_visit=1,
        pack_out=False,
        bucket=0,
        lhs_packed_dtype=None,
    ):
        buckets.append(bucket)
        epvs.append(experts_per_visit)
        packs.append(pack_out)
        lhs_packed_dtypes.append(lhs_packed_dtype)
        r = (rhs.astype(jnp.float32) * rhs_scale[:, 0]).astype(jnp.bfloat16)
        out = jax.lax.ragged_dot(
            lhs, r, group_sizes, preferred_element_type=jnp.float32
        )
        if fuse_act == "silu":
            h = out.shape[1] // 2
            out = jax.nn.silu(out[:, :h]) * out[:, h:]
        out = out.astype(preferred_element_type or lhs.dtype)
        if pack_out:
            out = gmm_v2.pack_halves(out)
        return out

    return gmm


def _ref_combine(rows, revert, weights, valid, reduce_group_size):
    """Destination-major weighted sum in f32, per column."""
    t = revert.shape[0] // reduce_group_size
    picked = rows[revert].astype(jnp.float32).reshape(t, reduce_group_size, -1)
    w = (weights.astype(jnp.float32) * valid).reshape(t, reduce_group_size, 1)
    return (picked * w).sum(axis=1)


# ----------------------------------------------------------------- Permute


def test_packed_sorts_fit_bounds():
    assert fused_moe_gmm.packed_sorts_fit(64000, 513) is True
    assert fused_moe_gmm.packed_sorts_fit(65536, 513) is True
    assert fused_moe_gmm.packed_sorts_fit(65537, 513) is False
    # 16 flat bits + 16 key bits > 31
    assert fused_moe_gmm.packed_sorts_fit(32769, 32769) is False


@pytest.mark.parametrize("skip_padded", [False, True])
@pytest.mark.parametrize("tokens", [640, 1001])
def test_nonep_permute_packed_onehot_matches_served_path(tokens, skip_padded):
    """nonep_permute='packed_onehot' matches 'sorts' bitwise across all outputs."""
    x = _hidden(tokens, HIDDEN)
    ids, w = _routing(tokens)
    if skip_padded:
        w = w.at[tokens - 7 :].set(0)

    def run(permute):
        return prepare_routed_gmm_inputs(
            x,
            ids,
            w,
            local_num_experts=EXPERTS,
            topk=TOPK,
            use_ep=False,
            use_sparse_core=True,
            skip_padded_tokens=skip_padded,
            nonep_permute=permute,
        )

    ref = run("sorts")
    got = run("packed_onehot")
    assert ref[0] is not None and ref[0].shape == (tokens * TOPK, HIDDEN)
    for name, a, b in zip(
        ("x", "group_sizes", "revert", "weights", "valid", "token_ids"), got, ref
    ):
        assert a is not None and b is not None
        np.testing.assert_array_equal(
            _bits(a) if a.dtype == jnp.bfloat16 else np.asarray(a),
            _bits(b) if b.dtype == jnp.bfloat16 else np.asarray(b),
            err_msg=name,
        )


def test_packed_sorts_permutation_signed_int32_32bit_boundary():
    """2 * flat_bits == 32 (32769..65536 routes) uses signed offset."""
    m, topk = 32769, 10
    rng = np.random.default_rng(42)
    keys = jnp.asarray(rng.integers(0, EXPERTS + 1, size=(m,)), jnp.int32)
    assert fused_moe_gmm.packed_sorts_fit(m, EXPERTS + 1)

    sorted_idx, revert, tok_ids = fused_moe_gmm._packed_sorts_permutation(keys, topk)
    ref_sorted = jnp.argsort(keys)
    ref_revert = jnp.argsort(ref_sorted)
    np.testing.assert_array_equal(np.asarray(sorted_idx), np.asarray(ref_sorted))
    np.testing.assert_array_equal(np.asarray(revert), np.asarray(ref_revert))
    np.testing.assert_array_equal(np.asarray(tok_ids), np.asarray(ref_sorted // topk))


def test_nonep_permute_changes_only_the_non_ep_program():
    """packed_onehot rewrites the non-EP jaxpr and leaves EP untouched."""
    tokens = 640
    x = _hidden(tokens, HIDDEN)
    ids, w = _routing(tokens)

    def jaxpr(use_ep, **kw):
        fn = lambda a, b, c: prepare_routed_gmm_inputs(  # noqa: E731
            a,
            b,
            c,
            local_num_experts=EXPERTS,
            topk=TOPK,
            use_ep=use_ep,
            use_sparse_core=False,
            **kw,
        )
        return str(jax.make_jaxpr(fn)(x, ids, w))

    assert jaxpr(True, nonep_permute="packed_onehot") == jaxpr(True)
    assert jaxpr(False, nonep_permute="packed_onehot") != jaxpr(False)


def test_prepare_routed_gmm_inputs_rejects_unknown_modes():
    x = _hidden(64, 128)
    ids = jnp.zeros((64, 2), jnp.int32)
    w = jnp.ones((64, 2), jnp.bfloat16)
    with pytest.raises(ValueError, match="nonep_permute"):
        prepare_routed_gmm_inputs(
            x,
            ids,
            w,
            local_num_experts=8,
            topk=2,
            use_ep=False,
            use_sparse_core=False,
            nonep_permute="two_sorts",
        )
    with pytest.raises(ValueError, match="nonep_gather"):
        prepare_routed_gmm_inputs(
            x,
            ids,
            w,
            local_num_experts=8,
            topk=2,
            use_ep=False,
            use_sparse_core=False,
            nonep_gather="sc_pad",
        )


# ------------------------------------------------------------------ Gather


@pytest.mark.parametrize(
    "trim_rows,copy_mode,dtype",
    [
        (True, "vector", jnp.bfloat16),
        (False, "vector", jnp.bfloat16),
        (True, "dma", jnp.float32),
        (False, "dma", jnp.float32),
    ],
)
def test_ragged_gather_v2_traces_trim_and_copy_modes(
    monkeypatch, trim_rows, copy_mode, dtype
):
    """SparseCore ragged_gather_v2 traces with static trim_rows and copy_mode."""
    _pin_tpu_7x(monkeypatch)
    rows, hidden, n = 1000, 256, 3000
    x = jax.ShapeDtypeStruct((rows, hidden), dtype)
    idx = jax.ShapeDtypeStruct((n,), jnp.int32)
    se = jax.ShapeDtypeStruct((1,), jnp.int32)
    out = jax.eval_shape(
        lambda x_, i_, s_, e_: ragged_gather_v2.ragged_gather_v2(
            x_, i_, s_, e_, trim_rows=trim_rows, copy_mode=copy_mode
        ),
        x,
        idx,
        se,
        se,
    )
    assert out.shape[1] == hidden and out.dtype == dtype
    assert (out.shape[0] == n) if trim_rows else (out.shape[0] >= n)


def test_ragged_gather_v2_rejects_invalid_copy_mode():
    x_bf = jnp.zeros((16, 128), jnp.bfloat16)
    idx = jnp.arange(16, dtype=jnp.int32)
    se = jnp.array([0], jnp.int32)
    with pytest.raises(ValueError, match="copy_mode"):
        ragged_gather_v2.ragged_gather_v2(x_bf, idx, se, se, copy_mode="bogus")
    with pytest.raises(ValueError, match="float32"):
        ragged_gather_v2.ragged_gather_v2(x_bf, idx, se, se, copy_mode="dma")


def test_sc_padded_gather_matches_xla_and_keeps_padded_rows(monkeypatch):
    """nonep_gather='sc_padded' keeps untrimmed blocks and matches 'xla' bitwise."""
    experts, hidden, inter, topk, tokens = 16, 512, 128, 4, 640
    k1, k2, k3 = jax.random.split(jax.random.key(9), 3)
    w1, s1 = _fp8_per_channel(k1, (experts, hidden, 2 * inter))
    w2, s2 = _fp8_per_channel(k2, (experts, inter, hidden))
    x = (jax.random.normal(k3, (tokens, hidden), jnp.float32) / 4).astype(jnp.bfloat16)
    rng = np.random.default_rng(8)
    ids = jnp.asarray(
        np.stack([rng.choice(experts, topk, replace=False) for _ in range(tokens)]),
        jnp.int32,
    )
    w = jnp.asarray(rng.random((tokens, topk)), jnp.bfloat16)

    def fake_sc_gather(src, idx, start, end, trim_rows=True, *, copy_mode="vector"):
        pad = -idx.shape[0] % 2048
        out = src[jnp.pad(idx, (0, pad))]
        return out[: idx.shape[0]] if trim_rows else out

    monkeypatch.setattr(fused_moe_gmm, "ragged_gather_v2", fake_sc_gather)
    monkeypatch.setattr(fused_moe_gmm, "gmm_wrapper", _ref_gmm())

    padded = prepare_routed_gmm_inputs(
        x,
        ids,
        w,
        local_num_experts=experts,
        topk=topk,
        use_ep=False,
        use_sparse_core=True,
        nonep_gather="sc_padded",
    )[0]
    assert padded is not None and padded.shape[0] == 4096 and tokens * topk == 2560

    unpadded = prepare_routed_gmm_inputs(
        x,
        ids,
        w,
        local_num_experts=experts,
        topk=topk,
        use_ep=False,
        use_sparse_core=False,
        nonep_gather="sc_padded",
    )[0]
    assert unpadded is not None and unpadded.shape[0] == tokens * topk

    def run(gather):
        return fused_moe_gmm.fused_moe_func.__wrapped__(
            x,
            w1,
            w2,
            s1,
            s2,
            None,
            None,
            w,
            ids,
            topk=topk,
            activation="silu",
            use_ep=False,
            use_sparse_core=True,
            nonep_gather=gather,
        )

    np.testing.assert_array_equal(_bits(run("sc_padded")), _bits(run("xla")))


def test_nonep_fp8_dispatch_ok_and_cpu_fallback(monkeypatch):
    """nonep_fp8_dispatch_ok gates sc_fp8 on FP8 TPU hardware & exact shapes."""
    x = jax.ShapeDtypeStruct((64, HIDDEN), jnp.bfloat16)
    w1 = jax.ShapeDtypeStruct((EXPERTS, HIDDEN, 2 * INTER), jnp.float8_e4m3fn)
    s1 = jax.ShapeDtypeStruct((EXPERTS, 1, 1, 2 * INTER), jnp.float32)
    kw = dict(
        activation="silu",
        use_sparse_core=True,
        rhs_quant_dtype=None,
        padded_hidden_size=HIDDEN,
    )
    # On CPU (get_tpu_info raises ValueError), returns False cleanly.
    assert fused_moe_gmm.nonep_fp8_dispatch_ok(x, w1, s1, None, None, **kw) is False

    _pin_tpu_7x(monkeypatch)
    assert fused_moe_gmm.nonep_fp8_dispatch_ok(x, w1, s1, None, None, **kw) is True
    assert (
        fused_moe_gmm.nonep_fp8_dispatch_ok(
            x, w1, s1, None, None, **{**kw, "use_sparse_core": False}
        )
        is False
    )
    assert (
        fused_moe_gmm.nonep_fp8_dispatch_ok(
            x, w1, s1, None, None, **{**kw, "padded_hidden_size": HIDDEN + 128}
        )
        is False
    )
    w1_bf = jax.ShapeDtypeStruct((EXPERTS, HIDDEN, 2 * INTER), jnp.bfloat16)
    assert fused_moe_gmm.nonep_fp8_dispatch_ok(x, w1_bf, s1, None, None, **kw) is False


# -------------------------------------------- Packed FP8 LHS & GMM tracing


def test_pack_fp8_words_and_unpack_fp8_rows_round_trip():
    """pack_fp8_words / unpack_fp8_rows recover exact FP8 bits and block scales."""
    rows, k = 32, HIDDEN
    nblk = k // gmm_v2.LHS_QUANT_BLOCK
    x = (
        jax.random.normal(jax.random.key(17), (rows, k), jnp.float32).astype(
            jnp.bfloat16
        )
        / 3
    )
    # Include an all-zero row to exercise zero-scale handling.
    x = x.at[0].set(0)

    qs, ss = [], []
    for b in range(nblk):
        q, s = gmm_v2.quantize_lhs_block(
            x[:, b * gmm_v2.LHS_QUANT_BLOCK : (b + 1) * gmm_v2.LHS_QUANT_BLOCK],
            jnp.float8_e4m3fn,
        )
        qs.append(q)
        ss.append(s.astype(jnp.float32))
    q_all = jnp.concatenate(qs, axis=1)
    s_all = jnp.concatenate(ss, axis=1)

    packed_u32 = gmm_v2.pack_fp8_words(q_all)
    assert packed_u32.shape == (rows, k // 4) and packed_u32.dtype == jnp.uint32
    unpacked_q = gmm_v2.unpack_fp8_words(packed_u32, jnp.float8_e4m3fn)
    np.testing.assert_array_equal(
        np.asarray(jax.lax.bitcast_convert_type(unpacked_q, jnp.uint8)),
        np.asarray(jax.lax.bitcast_convert_type(q_all, jnp.uint8)),
    )

    carrier = jnp.concatenate(
        [
            jax.lax.bitcast_convert_type(packed_u32, jnp.float32),
            s_all,
            jnp.zeros((rows, gmm_v2.LHS_PACK_PAD_WORDS - nblk), jnp.float32),
        ],
        axis=1,
    )
    assert carrier.shape == (rows, gmm_v2.lhs_packed_width(k))
    got_q, got_s = gmm_v2.unpack_fp8_rows(carrier, k, jnp.float8_e4m3fn)
    np.testing.assert_array_equal(
        np.asarray(jax.lax.bitcast_convert_type(got_q, jnp.uint8)),
        np.asarray(jax.lax.bitcast_convert_type(q_all, jnp.uint8)),
    )
    np.testing.assert_array_equal(np.asarray(got_s), np.asarray(s_all))
    assert np.all(np.asarray(got_s[0]) == 0)


def test_gmm_v2_and_gmm_mlp_v2_trace_packed_fp8_and_out_buffer(monkeypatch):
    """Pallas tracing (TPU v7x) succeeds for pack_fp8_rows, packed FP8 LHS,
    fused MLP without acc scratch, and aliased out_buffer/out_row_offset."""
    _pin_tpu_7x(monkeypatch)
    rows = 32000
    x_bf = jax.ShapeDtypeStruct((3200, HIDDEN), jnp.bfloat16)
    carrier_in = jax.eval_shape(gmm_v2.pack_fp8_rows, x_bf)
    assert carrier_in.shape == (3200, gmm_v2.lhs_packed_width(HIDDEN))
    assert carrier_in.dtype == jnp.float32

    x_packed = jax.ShapeDtypeStruct(
        (rows, gmm_v2.lhs_packed_width(HIDDEN)), jnp.float32
    )
    w1 = jax.ShapeDtypeStruct((EXPERTS, HIDDEN, 2 * INTER), jnp.float8_e4m3fn)
    w2 = jax.ShapeDtypeStruct((EXPERTS, INTER, HIDDEN), jnp.float8_e4m3fn)
    s1 = jax.ShapeDtypeStruct((EXPERTS, 1, 1, 2 * INTER), jnp.float32)
    s2 = jax.ShapeDtypeStruct((EXPERTS, 1, 1, HIDDEN), jnp.float32)
    gs = jax.ShapeDtypeStruct((EXPERTS,), jnp.int32)

    out_gmm1 = jax.eval_shape(
        lambda a, b, c, d: gmm_v2.gmm_v2(
            a,
            b,
            c,
            rhs_scale=d,
            fuse_act="silu",
            zero_initialize=False,
            experts_per_visit=2,
            lhs_packed_dtype=jnp.bfloat16,
        ),
        x_packed,
        w1,
        gs,
        s1,
    )
    assert out_gmm1.shape == (rows, INTER) and out_gmm1.dtype == jnp.bfloat16

    tile_fn = fused_moe_gmm.tiling_with_bucket(64)
    out_mlp = jax.eval_shape(
        lambda a, b, c, d, e, f: gmm_v2.gmm_mlp_v2(
            a,
            b,
            c,
            d,
            e,
            f,
            fuse_act="silu",
            tile_info1=tile_fn,
            tile_info2=tile_fn,
            experts_per_visit=2,
            pack_out=True,
            lhs_packed_dtype=jnp.bfloat16,
        ),
        x_packed,
        w1,
        w2,
        gs,
        s1,
        s2,
    )
    assert out_mlp.shape == (rows, HIDDEN // 2) and out_mlp.dtype == jnp.uint32

    off = jax.ShapeDtypeStruct((), jnp.int32)
    out_alias = jax.eval_shape(
        lambda a, b, c, d, e, f, buf, o: gmm_v2.gmm_mlp_v2(
            a,
            b,
            c,
            d,
            e,
            f,
            fuse_act="silu",
            tile_info1=tile_fn,
            tile_info2=tile_fn,
            experts_per_visit=2,
            pack_out=True,
            lhs_packed_dtype=jnp.bfloat16,
            out_buffer=buf,
            out_row_offset=o,
        ),
        x_packed,
        w1,
        w2,
        gs,
        s1,
        s2,
        out_mlp,
        off,
    )
    assert out_alias.shape == out_mlp.shape and out_alias.dtype == out_mlp.dtype

    # Validation errors on out_buffer / out_row_offset.
    with pytest.raises(ValueError, match="go together"):
        jax.eval_shape(
            lambda a, b, c, d, e, f, buf: gmm_v2.gmm_mlp_v2(
                a,
                b,
                c,
                d,
                e,
                f,
                fuse_act="silu",
                pack_out=True,
                lhs_packed_dtype=jnp.bfloat16,
                out_buffer=buf,
            ),
            x_packed,
            w1,
            w2,
            gs,
            s1,
            s2,
            out_mlp,
        )
    with pytest.raises(ValueError, match="multiple of"):
        jax.eval_shape(
            lambda a, b, c, d, e, f, buf: gmm_v2.gmm_mlp_v2(
                a,
                b,
                c,
                d,
                e,
                f,
                fuse_act="silu",
                pack_out=True,
                lhs_packed_dtype=jnp.bfloat16,
                out_buffer=buf,
                out_row_offset=3,
            ),
            x_packed,
            w1,
            w2,
            gs,
            s1,
            s2,
            out_mlp,
        )


# -------------------------------------------------------- Chunked dispatch


@pytest.mark.parametrize("chunks", [2, 4])
@pytest.mark.parametrize("skip_padded", [False, True])
def test_nonep_chunked_mlp_matches_unchunked_and_falls_back(
    monkeypatch, chunks, skip_padded
):
    """nonep_chunked_mlp produces bitwise identical MoE output across chunks
    (including empty chunks and padded tokens) and moe_gmm falls back cleanly."""
    experts, hidden, inter, topk, tokens = 16, 512, 128, 4, 640
    k1, k2, k3 = jax.random.split(jax.random.key(31), 3)
    w1, s1 = _fp8_per_channel(k1, (experts, hidden, 2 * inter))
    w2, s2 = _fp8_per_channel(k2, (experts, inter, hidden))
    x = (jax.random.normal(k3, (tokens, hidden), jnp.float32) / 4).astype(jnp.bfloat16)
    rng = np.random.default_rng(32)
    # Leave experts 4..7 unused to exercise an empty chunk when chunks=4.
    active = [e for e in range(experts) if not (4 <= e < 8)]
    ids = jnp.asarray(
        np.stack([rng.choice(active, topk, replace=False) for _ in range(tokens)]),
        jnp.int32,
    )
    w = jnp.asarray(rng.random((tokens, topk)), jnp.bfloat16)
    if skip_padded:
        w = w.at[tokens - 5 :].set(0)

    def fake_sc_gather(src, idx, start, end, trim_rows=True, *, copy_mode="vector"):
        pad = -idx.shape[0] % 64
        out = src[jnp.pad(idx, (0, pad))]
        return out[: idx.shape[0]] if trim_rows else out

    inner = _ref_gmm()
    mlp_calls = []
    should_fail = {"flag": False}

    def fake_mlp(
        x_,
        w1_,
        s1_,
        w2_,
        s2_,
        gs_,
        *,
        fuse_act,
        rhs_quant_dtype=None,
        bucket=0,
        experts_per_visit=1,
        pack_out=False,
        lhs_packed_dtype=None,
        out_buffer=None,
        out_row_offset=None,
    ):
        mlp_calls.append(out_row_offset is not None)
        if should_fail["flag"]:
            raise ValueError("forced chunk failure")
        h = inner(
            x_, w1_, s1_, None, gs_, jnp.array([0], jnp.int32), fuse_act=fuse_act
        )[:, : w2_.shape[1]]
        res = inner(
            h,
            w2_,
            s2_,
            None,
            gs_,
            jnp.array([0], jnp.int32),
            preferred_element_type=x_.dtype,
            pack_out=pack_out,
        )
        if out_buffer is None:
            return res
        n = int(gs_.sum())
        off = int(out_row_offset)
        return out_buffer.at[off : off + n].set(res[:n])

    monkeypatch.setattr(fused_moe_gmm, "ragged_gather_v2", fake_sc_gather)
    monkeypatch.setattr(fused_moe_gmm, "gmm_wrapper", _ref_gmm())
    monkeypatch.setattr(fused_moe_gmm, "mlp_wrapper", fake_mlp)

    def run(**kw):
        return fused_moe_gmm.fused_moe_func.__wrapped__(
            x,
            w1,
            w2,
            s1,
            s2,
            None,
            None,
            w,
            ids,
            topk=topk,
            activation="silu",
            use_ep=False,
            use_sparse_core=True,
            skip_padded_tokens=skip_padded,
            **kw,
        )

    ref = run(nonep_gather="sc_padded", nonep_fused_mlp=True, nonep_dispatch_chunks=1)
    mlp_calls.clear()
    got = run(
        nonep_gather="sc_padded",
        nonep_fused_mlp=True,
        nonep_dispatch_chunks=chunks,
    )
    assert mlp_calls == [False] + [True] * (chunks - 1)
    np.testing.assert_array_equal(_bits(got), _bits(ref))

    # Route bounds from the top-k and a smaller first chunk move no output bit.
    for c0 in (0, 4):
        got = run(
            nonep_gather="sc_padded",
            nonep_fused_mlp=True,
            nonep_dispatch_chunks=chunks,
            nonep_route_bounds=True,
            nonep_chunk0_experts=c0,
        )
        np.testing.assert_array_equal(_bits(got), _bits(ref))

    # When chunked MLP raises ValueError, moe_gmm falls back cleanly.
    should_fail["flag"] = True
    fallback = run(
        nonep_gather="sc_padded",
        nonep_fused_mlp=True,
        nonep_dispatch_chunks=chunks,
    )
    np.testing.assert_array_equal(_bits(fallback), _bits(ref))


def test_nonep_chunk_bounds_and_route_bounds():
    bounds = fused_moe_gmm.nonep_chunk_bounds
    assert bounds(512, 2) == (0, 256, 512)
    assert bounds(512, 2, 64) == (0, 64, 512)
    assert bounds(512, 3, 64) == (0, 64, 288, 512)
    assert bounds(512, 1, 64) == (0, 512)
    with pytest.raises(ValueError):
        bounds(512, 2, 512)
    rng = np.random.default_rng(5)
    ids = rng.integers(0, 512, size=4000).astype(np.int32)
    valid = rng.random(4000) > 0.1
    gs = np.bincount(ids[valid], minlength=512)
    for b in (bounds(512, 2), bounds(512, 2, 64), bounds(512, 4, 96)):
        got = fused_moe_gmm.nonep_chunk_route_bounds(
            jnp.asarray(ids), jnp.asarray(valid), b
        )
        np.testing.assert_array_equal(
            np.asarray(got), np.cumsum(gs)[[e - 1 for e in b[1:]]]
        )


def test_gmm_mlp_v2_rejects_wide_visits_that_overflow_vmem(monkeypatch):
    _pin_tpu_7x(monkeypatch)
    x = jax.ShapeDtypeStruct((6400, 4096), jnp.bfloat16)
    w1 = jax.ShapeDtypeStruct((512, 4096, 2048), jnp.float8_e4m3fn)
    w2 = jax.ShapeDtypeStruct((512, 1024, 4096), jnp.float8_e4m3fn)
    s1 = jax.ShapeDtypeStruct((512, 1, 1, 2048), jnp.float32)
    s2 = jax.ShapeDtypeStruct((512, 1, 1, 4096), jnp.float32)
    gs = jax.ShapeDtypeStruct((512,), jnp.int32)
    with pytest.raises(ValueError, match="VMEM"):
        jax.eval_shape(
            lambda a, b, c, d, e, f: gmm_v2.gmm_mlp_v2(
                a, b, c, d, e, f, fuse_act="silu", experts_per_visit=4
            ),
            x,
            w1,
            w2,
            gs,
            s1,
            s2,
        )


def test_unfused_gmm_visits_at_most_two_experts(monkeypatch):
    seen = []
    monkeypatch.setattr(
        fused_moe_gmm, "gmm_v2", lambda **kw: seen.append(kw.get("experts_per_visit"))
    )
    w = jax.ShapeDtypeStruct((8, 256, 256), jnp.float8_e4m3fn)
    for e in (2, 4):
        fused_moe_gmm.gmm_wrapper(
            None, w, None, None, None, jnp.zeros((1,), jnp.int32), experts_per_visit=e
        )
    assert seen == [2, 2]


def test_chunk_bounds_round_inner_bounds_to_whole_visits():
    assert fused_moe_gmm.nonep_chunk_bounds(512, 4, 64, align=2) == (
        0,
        64,
        212,
        362,
        512,
    )
    assert fused_moe_gmm.nonep_chunk_bounds(512, 2, 64, align=2) == (0, 64, 512)
    assert fused_moe_gmm.nonep_chunk_bounds(512, 4, 64, align=4) == (
        0,
        64,
        212,
        360,
        512,
    )


def test_tc_share_tokens_leave_the_sparsecore_an_aligned_tail(monkeypatch):
    _pin_tpu_7x(monkeypatch)
    align = ragged_gather_reduce_v3.token_block_alignment(
        HIDDEN, fused_moe_gmm.pltpu.get_tpu_info(), packed=True
    )
    for tokens in (6400, 8192, 3200):
        n = fused_moe_gmm.tc_share_tokens(tokens, HIDDEN, TOPK, 0.45)
        assert n > 0 and n % fused_moe_gmm.tc_combine.TOKEN_BLOCK == 0
        assert (tokens - n) % align == 0 and tokens - n >= tokens * 0.55
    assert fused_moe_gmm.tc_share_tokens(6400, HIDDEN, TOPK, 0.0) == 0
    # Past MAX_ROUTES the SparseCore keeps every token.
    assert fused_moe_gmm.tc_share_tokens(1 << 16, HIDDEN, TOPK, 0.45) == 0
    # A row width the TensorCore kernel cannot tile stays on the SparseCore.
    assert fused_moe_gmm.tc_share_tokens(6400, HIDDEN + 64, TOPK, 0.45) == 0


def test_chunk_row_align_and_padded_gather_rows_derive_from_tpu_info(monkeypatch):
    fake_sc = types.SimpleNamespace(num_lanes=16, num_cores=2, num_subcores=16)
    fake_tpu = types.SimpleNamespace(
        get_sublane_tiling=lambda dt: 32 if jnp.dtype(dt) == jnp.bfloat16 else 16
    )
    monkeypatch.setattr(fused_moe_gmm.pltpu, "get_tpu_info", lambda: fake_tpu)
    monkeypatch.setattr(ragged_gather_v2, "get_sparse_core_info", lambda: fake_sc)

    assert fused_moe_gmm._chunk_row_align(jnp.bfloat16) == 32
    assert ragged_gather_v2.padded_gather_rows(100) == 512
    assert ragged_gather_v2.padded_gather_rows(2050) == 4096

    # nonep_chunked_mlp aligns out_row_offset to the derived sublane block (32).
    seen_offsets: list[int] = []

    def fake_gather(src, indices, start, end, trim_rows=True, copy_mode="vector"):
        del start, end, trim_rows, copy_mode
        return src[indices]

    def fake_mlp(
        x_k,
        w1,
        w1_scale,
        w2,
        w2_scale,
        sizes_k,
        *,
        out_buffer=None,
        out_row_offset=None,
        **kw,
    ):
        del w1, w1_scale, w2, w2_scale, sizes_k, kw
        if out_row_offset is not None:
            seen_offsets.append(int(out_row_offset))
        return x_k if out_buffer is None else out_buffer

    monkeypatch.setattr(fused_moe_gmm, "ragged_gather_v2", fake_gather)
    monkeypatch.setattr(fused_moe_gmm, "mlp_wrapper", fake_mlp)

    src = jnp.zeros((16, 16), jnp.bfloat16)
    token_indices_sorted = jnp.zeros((35,), jnp.int32)
    # Chunk 0 has 17 rows -> padded to 32 (not 16) under 32-row sublane tiling.
    group_sizes = jnp.array([17, 0, 18, 0], jnp.int32)
    revert = jnp.arange(35, dtype=jnp.int32)
    w = jnp.zeros((4, 16, 16), jnp.bfloat16)
    fused_moe_gmm.nonep_chunked_mlp(
        src,
        token_indices_sorted,
        group_sizes,
        revert,
        w,
        None,
        w,
        None,
        chunks=2,
        copy_mode="vector",
        mlp_kw=dict(fuse_act="silu"),
    )
    assert seen_offsets == [32]


# ------------------------------------ Tiling, EPV, Fused MLP, Pack Halves


def test_tiling_with_bucket_only_refines_the_row_buckets(monkeypatch):
    from vllm_torchtpu.models.qwen4_exp.experimental.kernels.nonep_moe.gmm_v2 import (
        Dimensions,
        TileSizes,
    )

    fused_moe_gmm.tiling_with_bucket.cache_clear()
    t0 = TileSizes(tile_m=512, tile_k=2560, tile_n=640, bucket_base=128)
    monkeypatch.setattr(fused_moe_gmm, "calculate_tiling", lambda *a, **k: t0)
    dims = Dimensions(
        size_m=1 << 20,
        size_k=2560,
        size_n=1280,
        size_group=512,
        size_lhs_group=512,
        size_lhs_sublane=16,
    )
    for bucket, base in (
        (0, 128),
        (32, 32),
        (64, 64),
        (128, 128),
        (256, 128),
        (48, 128),
    ):
        t = fused_moe_gmm.tiling_with_bucket(bucket)(dims, None, None, 0)
        assert (t.tile_m, t.tile_k, t.tile_n, t.bucket_base) == (
            512,
            2560,
            640,
            base,
        ), (bucket, t)
    # Split-K must keep single-bucket tiling untouched (partial-M needs 1 K step).
    split_k = TileSizes(tile_m=128, tile_k=1280, tile_n=640, bucket_base=128)
    monkeypatch.setattr(fused_moe_gmm, "calculate_tiling", lambda *a, **k: split_k)
    fused_moe_gmm.tiling_with_bucket.cache_clear()
    assert fused_moe_gmm.tiling_with_bucket(64)(dims, None, None, 0) == split_k
    assert fused_moe_gmm.tiling_with_bucket(64) is fused_moe_gmm.tiling_with_bucket(64)
    fused_moe_gmm.tiling_with_bucket.cache_clear()


@pytest.mark.parametrize("use_ep", [False, True])
def test_gmm_bucket_and_epv_reach_both_gmms_on_non_ep_only(monkeypatch, use_ep):
    experts, hidden, inter, topk, tokens = 16, 512, 128, 4, 640
    k1, k2, k3 = jax.random.split(jax.random.key(10), 3)
    w1, s1 = _fp8_per_channel(k1, (experts, hidden, 2 * inter))
    w2, s2 = _fp8_per_channel(k2, (experts, inter, hidden))
    x = (jax.random.normal(k3, (tokens, hidden), jnp.float32) / 4).astype(jnp.bfloat16)
    rng = np.random.default_rng(11)
    ids = jnp.asarray(
        np.stack([rng.choice(experts, topk, replace=False) for _ in range(tokens)]),
        jnp.int32,
    )
    w = jnp.asarray(rng.random((tokens, topk)), jnp.bfloat16)
    epvs, buckets = [], []
    monkeypatch.setattr(
        fused_moe_gmm, "gmm_wrapper", _ref_gmm(epvs=epvs, buckets=buckets)
    )
    xs, gs, rev, wf, valid, tok = prepare_routed_gmm_inputs(
        x,
        ids,
        w,
        local_num_experts=experts,
        topk=topk,
        use_ep=False,
        use_sparse_core=False,
    )
    fused_moe_gmm.moe_gmm(
        xs,
        w1,
        s1,
        None,
        w2,
        s2,
        None,
        gs,
        rev,
        wf,
        valid,
        tok,
        activation="silu",
        num_tokens=tokens,
        topk=topk,
        use_ep=use_ep,
        use_sparse_core=False,
        nonep_gmm_bucket=64,
        nonep_gmm_experts_per_visit=2,
    )
    assert buckets == ([0, 0] if use_ep else [64, 64])
    assert epvs == ([1, 1] if use_ep else [2, 2])


def _fused_mlp_case(
    monkeypatch,
    *,
    use_ep=False,
    e1=2,
    fused=True,
    raise_value_error=False,
    pad_w1=False,
    bf16_w2=False,
):
    experts, hidden, inter, topk, tokens = 16, 512, 128, 4, 640
    k1, k2, k3 = jax.random.split(jax.random.key(5), 3)
    w1_inter = inter + 64 if pad_w1 else inter
    w1, s1 = _fp8_per_channel(k1, (experts, hidden, 2 * w1_inter))
    if bf16_w2:
        w2 = (jax.random.normal(k2, (experts, inter, hidden), jnp.float32) / 16).astype(
            jnp.bfloat16
        )
        s2 = jnp.ones((experts, 1, 1, hidden), jnp.float32)
    else:
        w2, s2 = _fp8_per_channel(k2, (experts, inter, hidden))
    x = (jax.random.normal(k3, (tokens, hidden), jnp.float32) / 4).astype(jnp.bfloat16)
    rng = np.random.default_rng(7)
    ids = jnp.asarray(
        np.stack([rng.choice(experts, topk, replace=False) for _ in range(tokens)]),
        jnp.int32,
    )
    w = jnp.asarray(rng.random((tokens, topk)), jnp.bfloat16)
    epvs = []
    monkeypatch.setattr(fused_moe_gmm, "gmm_wrapper", _ref_gmm(epvs=epvs))
    mlp_calls = []

    def mlp(
        x_,
        w1_,
        s1_,
        w2_,
        s2_,
        gs_,
        *,
        fuse_act,
        rhs_quant_dtype=None,
        bucket=0,
        experts_per_visit=1,
        pack_out=False,
        lhs_packed_dtype=None,
        out_buffer=None,
        out_row_offset=None,
    ):
        mlp_calls.append(dict(e=experts_per_visit, pack=pack_out, act=fuse_act))
        if raise_value_error:
            raise ValueError("tilings differ")
        inner = _ref_gmm()
        h = inner(
            x_, w1_, s1_, None, gs_, jnp.array([0], jnp.int32), fuse_act=fuse_act
        )[:, : w2_.shape[1]]
        return inner(
            h,
            w2_,
            s2_,
            None,
            gs_,
            jnp.array([0], jnp.int32),
            preferred_element_type=x_.dtype,
            pack_out=pack_out,
        )

    monkeypatch.setattr(fused_moe_gmm, "mlp_wrapper", mlp)
    monkeypatch.setattr(
        fused_moe_gmm, "_local_ragged_combine_eligible", lambda *a, **k: True
    )
    monkeypatch.setattr(
        fused_moe_gmm,
        "ragged_gather_reduce_v3",
        lambda rows, rev, wts, valid, reduce_group_size: _ref_combine(
            rows, rev, wts, valid, reduce_group_size
        ),
    )
    xs, gs, rev, wf, valid, tok = prepare_routed_gmm_inputs(
        x,
        ids,
        w,
        local_num_experts=experts,
        topk=topk,
        use_ep=False,
        use_sparse_core=False,
    )
    out = fused_moe_gmm.moe_gmm(
        xs,
        w1,
        s1,
        None,
        w2,
        s2,
        None,
        gs,
        rev,
        wf,
        valid,
        tok,
        activation="silu",
        num_tokens=tokens,
        topk=topk,
        use_ep=use_ep,
        use_sparse_core=False,
        nonep_gmm_experts_per_visit=e1,
        nonep_fused_mlp=fused,
    )
    return out, mlp_calls, epvs


def test_fused_mlp_replaces_both_gmms_when_eligible(monkeypatch):
    out_f, mlp_calls, epvs = _fused_mlp_case(monkeypatch, fused=True)
    assert mlp_calls == [dict(e=2, pack=False, act="silu")] and epvs == []
    out_t, mlp_calls2, epvs2 = _fused_mlp_case(monkeypatch, fused=False)
    assert mlp_calls2 == [] and epvs2 == [2, 2]
    assert jnp.array_equal(out_f, out_t)


@pytest.mark.parametrize(
    "kw", [dict(use_ep=True), dict(pad_w1=True), dict(bf16_w2=True)]
)
def test_fused_mlp_stays_off_where_it_does_not_apply(monkeypatch, kw):
    _, mlp_calls, epvs = _fused_mlp_case(monkeypatch, fused=True, **kw)
    assert mlp_calls == [] and len(epvs) == 2


def test_fused_mlp_falls_back_to_two_kernels_on_value_error(monkeypatch):
    out_f, mlp_calls, epvs = _fused_mlp_case(
        monkeypatch, fused=True, raise_value_error=True
    )
    assert len(mlp_calls) == 1 and epvs == [2, 2]
    out_t, _, _ = _fused_mlp_case(monkeypatch, fused=False)
    assert jnp.array_equal(out_f, out_t)


class _FakeRef:
    def __init__(self, a):
        self.a = a

    @property
    def at(self):
        return _FakeAt(self.a)


class _FakeAt:
    def __init__(self, a):
        self.a = a

    def __getitem__(self, idx):
        return _FakeRef(self.a[idx])


def test_weights_ref_select_takes_one_expert_of_the_block():
    e, k, n = 2, 8, 6
    w = np.arange(e * k * 2 * n).reshape(e, k, 2 * n)
    sc = np.arange(e * 2 * 2 * n).reshape(e, 2, 1, 2 * n)
    b = np.arange(e * 2 * n).reshape(e, 1, 2 * n)
    gate = gmm_v2.WeightsRef(
        weight=_FakeRef(w[..., :n]),
        scale=_FakeRef(sc[..., :n]),
        bias=_FakeRef(b[..., :n]),
    )
    up = gmm_v2.WeightsRef(
        weight=_FakeRef(w[..., n:]), scale=_FakeRef(sc[..., n:]), bias=None
    )
    for i in range(e):
        one = gmm_v2.WeightsRef(weight=_FakeRef(w), scale=None, bias=None).select(i)
        np.testing.assert_array_equal(one.weight.a, w[i])
        f = gmm_v2.FusedWeightsRef(gate=gate, up=up).select(i)
        np.testing.assert_array_equal(f.gate.weight.a, w[i, :, :n])
        np.testing.assert_array_equal(f.up.weight.a, w[i, :, n:])
        np.testing.assert_array_equal(f.gate.scale.a, sc[i, ..., :n])
        np.testing.assert_array_equal(f.gate.bias.a, b[i, ..., :n])
        assert f.up.bias is None


@pytest.mark.parametrize("tile_m,bucket_base", [(512, 128), (256, 64), (128, 32)])
def test_sub_expert_window_covers_the_rows_inside_the_tile(tile_m, bucket_base):
    sub = 16
    for lo in range(0, tile_m):
        for hi in range(lo + 1, tile_m + 1, 3):
            idx, start = gmm_v2.sub_expert_window(
                lo, hi, sublane=sub, bucket_base=bucket_base, tile_m=tile_m
            )
            bucket = bucket_base * (idx + 1)
            assert 0 <= idx < tile_m // bucket_base
            assert start % sub == 0 and 0 <= start <= lo
            assert start + bucket >= hi and start + bucket <= tile_m
            assert bucket - bucket_base < hi - (lo // sub) * sub
    idx, start = gmm_v2.sub_expert_window(
        jnp.int32(130),
        jnp.int32(260),
        sublane=sub,
        bucket_base=bucket_base,
        tile_m=tile_m,
    )
    assert (int(idx), int(start)) == gmm_v2.sub_expert_window(
        130, 260, sublane=sub, bucket_base=bucket_base, tile_m=tile_m
    )


def test_check_experts_per_visit_accepts_only_epv2_and_epv4():
    ok = dict(size_group=512, size_lhs_group=512, size_k=640, tile_k=640)
    gmm_v2.check_experts_per_visit(2, **ok)
    gmm_v2.check_experts_per_visit(4, **ok)
    for e, bad in (
        (3, {}),
        (8, {}),
        (4, dict(size_group=510, size_lhs_group=510)),
        (2, dict(size_group=511, size_lhs_group=511)),
        (2, dict(size_lhs_group=1024)),
        (2, dict(tile_k=320)),
    ):
        with pytest.raises(ValueError):
            gmm_v2.check_experts_per_visit(e, **{**ok, **bad})


def test_gmm_mlp_v2_rejects_unsupported_inputs(monkeypatch):
    """gmm_mlp_v2 raises ValueError (triggering fallback) for E=3, compact
    uint8 scales, packed sub-byte weights, padded w1, and mismatched tiles."""
    _pin_tpu_7x(monkeypatch)
    x = jax.ShapeDtypeStruct((640, 256), jnp.bfloat16)
    w1 = jax.ShapeDtypeStruct((8, 256, 512), jnp.float8_e4m3fn)
    w2 = jax.ShapeDtypeStruct((8, 256, 256), jnp.float8_e4m3fn)
    s1 = jax.ShapeDtypeStruct((8, 1, 1, 512), jnp.float32)
    s2 = jax.ShapeDtypeStruct((8, 1, 1, 256), jnp.float32)
    gs = jax.ShapeDtypeStruct((8,), jnp.int32)

    with pytest.raises(ValueError, match="experts_per_visit"):
        jax.eval_shape(
            lambda a, b, c, d, e, f: gmm_v2.gmm_mlp_v2(
                a, b, c, d, e, f, fuse_act="silu", experts_per_visit=3
            ),
            x,
            w1,
            w2,
            gs,
            s1,
            s2,
        )

    cs1 = jax.ShapeDtypeStruct((8, 8, 512), jnp.uint8)
    cs2 = jax.ShapeDtypeStruct((8, 8, 256), jnp.uint8)
    with pytest.raises(ValueError, match="compact"):
        jax.eval_shape(
            lambda a, b, c, d, e, f: gmm_v2.gmm_mlp_v2(
                a, b, c, d, e, f, fuse_act="silu"
            ),
            x,
            w1,
            w2,
            gs,
            cs1,
            cs2,
        )

    x_p = jax.ShapeDtypeStruct((640, 512), jnp.bfloat16)
    w1_p = jax.ShapeDtypeStruct((4, 512 // 8, 512), jnp.int32)
    w2_p = jax.ShapeDtypeStruct((4, 256 // 8, 512), jnp.int32)
    s1_p = jax.ShapeDtypeStruct((4, 2, 1, 512), jnp.float32)
    s2_p = jax.ShapeDtypeStruct((4, 1, 1, 512), jnp.float32)
    gs_p = jax.ShapeDtypeStruct((4,), jnp.int32)
    with pytest.raises(ValueError, match="packed sub-byte"):
        jax.eval_shape(
            lambda a, b, c, d, e, f: gmm_v2.gmm_mlp_v2(
                a, b, c, d, e, f, fuse_act="silu", rhs_quant_dtype=jnp.int4
            ),
            x_p,
            w1_p,
            w2_p,
            gs_p,
            s1_p,
            s2_p,
        )

    w1_pad = jax.ShapeDtypeStruct((8, 256, 768), jnp.float8_e4m3fn)
    s1_pad = jax.ShapeDtypeStruct((8, 1, 1, 768), jnp.float32)
    with pytest.raises(ValueError, match="w1.shape"):
        jax.eval_shape(
            lambda a, b, c, d, e, f: gmm_v2.gmm_mlp_v2(
                a, b, c, d, e, f, fuse_act="silu"
            ),
            x,
            w1_pad,
            w2,
            gs,
            s1_pad,
            s2,
        )

    t_ok = gmm_v2.TileSizes(tile_m=128, tile_k=256, tile_n=256, bucket_base=128)
    t_wide = gmm_v2.TileSizes(tile_m=128, tile_k=256, tile_n=512, bucket_base=128)
    with pytest.raises(ValueError, match="single k/n tiles"):
        jax.eval_shape(
            lambda a, b, c, d, e, f: gmm_v2.gmm_mlp_v2(
                a, b, c, d, e, f, fuse_act="silu", tile_info1=t_ok, tile_info2=t_wide
            ),
            x,
            w1,
            w2,
            gs,
            s1,
            s2,
        )


def test_pack_halves_round_trips_every_non_nan_bf16_value():
    bits = np.arange(1 << 16, dtype=np.uint32).astype(np.uint16)
    vals = bits.view(jnp.bfloat16)
    vals = vals[~np.isnan(vals.astype(jnp.float32))]
    n = len(vals) // 256 * 256
    v = jnp.asarray(vals[:n].reshape(-1, 256))
    packed = gmm_v2.pack_halves(v)
    assert packed.dtype == jnp.uint32 and packed.shape == (v.shape[0], 128)
    pb = np.asarray(packed)
    vb = np.asarray(v).view(np.uint16).astype(np.uint32)
    np.testing.assert_array_equal(pb, (vb[:, :128] << 16) | vb[:, 128:])
    np.testing.assert_array_equal(
        np.asarray(gmm_v2.unpack_halves(packed)).view(np.uint16),
        np.asarray(v).view(np.uint16),
    )


@pytest.mark.parametrize(
    "value,expected", [(None, 0), ("0", 0), ("1", 1), ("2", 2), ("3", 3)]
)
def test_chunk_epilogue_env_reaches_gmm_mlp_v2(monkeypatch, value, expected):
    """mlp_wrapper passes TPU_MOE_NONEP_GMM_CHUNK_EPILOGUE to gmm_mlp_v2 as
    chunk_epilogue (omitted when 0), and an explicit argument wins."""
    from vllm_torchtpu.models.qwen4_exp.experimental import envs

    assert "TPU_MOE_NONEP_GMM_CHUNK_EPILOGUE" in envs.environment_variables
    if value is None:
        monkeypatch.delenv("TPU_MOE_NONEP_GMM_CHUNK_EPILOGUE", raising=False)
    else:
        monkeypatch.setenv("TPU_MOE_NONEP_GMM_CHUNK_EPILOGUE", value)
    seen = []
    monkeypatch.setattr(
        fused_moe_gmm,
        "gmm_mlp_v2",
        lambda *a, **kw: seen.append(
            ("chunk_epilogue" in kw, kw.get("chunk_epilogue", 0))
        ),
    )
    got = envs.TPU_MOE_NONEP_GMM_CHUNK_EPILOGUE
    assert got == (value or "0")
    fused_moe_gmm.mlp_wrapper(None, None, None, None, None, None, fuse_act="silu")
    fused_moe_gmm.mlp_wrapper(
        None, None, None, None, None, None, fuse_act="silu", chunk_epilogue=0
    )
    assert seen == [(expected != 0, expected), (False, 0)]


@pytest.mark.parametrize(
    "value,expected", [(None, 0), ("0", 0), ("128", 128), ("256", 256)]
)
def test_window_rows_env_reaches_gmm_mlp_v2(monkeypatch, value, expected):
    """mlp_wrapper passes TPU_MOE_NONEP_GMM_WINDOW_ROWS to gmm_mlp_v2 as
    window_rows (omitted when 0), and an explicit argument wins."""
    from vllm_torchtpu.models.qwen4_exp.experimental import envs

    assert "TPU_MOE_NONEP_GMM_WINDOW_ROWS" in envs.environment_variables
    if value is None:
        monkeypatch.delenv("TPU_MOE_NONEP_GMM_WINDOW_ROWS", raising=False)
    else:
        monkeypatch.setenv("TPU_MOE_NONEP_GMM_WINDOW_ROWS", value)
    seen = []
    monkeypatch.setattr(
        fused_moe_gmm,
        "gmm_mlp_v2",
        lambda *a, **kw: seen.append(("window_rows" in kw, kw.get("window_rows", 0))),
    )
    got = envs.TPU_MOE_NONEP_GMM_WINDOW_ROWS
    assert got == (value or "0")
    fused_moe_gmm.mlp_wrapper(None, None, None, None, None, None, fuse_act="silu")
    fused_moe_gmm.mlp_wrapper(
        None, None, None, None, None, None, fuse_act="silu", window_rows=0
    )
    assert seen == [(expected != 0, expected), (False, 0)]


@pytest.mark.parametrize("value,expected", [(None, False), ("0", False), ("1", True)])
def test_lookahead_env_reaches_gmm_mlp_v2(monkeypatch, value, expected):
    """mlp_wrapper passes TPU_MOE_NONEP_GMM_LOOKAHEAD to gmm_mlp_v2 as
    rhs_lookahead (omitted when off), and an explicit argument wins."""
    if value is None:
        monkeypatch.delenv("TPU_MOE_NONEP_GMM_LOOKAHEAD", raising=False)
    else:
        monkeypatch.setenv("TPU_MOE_NONEP_GMM_LOOKAHEAD", value)
    seen = []
    monkeypatch.setattr(
        fused_moe_gmm,
        "gmm_mlp_v2",
        lambda *a, **kw: seen.append(kw.get("rhs_lookahead", False)),
    )
    fused_moe_gmm.mlp_wrapper(None, None, None, None, None, None, fuse_act="silu")
    fused_moe_gmm.mlp_wrapper(
        None, None, None, None, None, None, fuse_act="silu", rhs_lookahead=False
    )
    assert seen == [expected, False]


def test_chunk_epilogue_applies_to_the_served_fused_stages_only(monkeypatch):
    """GmmConfigs.chunk_epilogue is set on both served stages (gmm1 fused SiLU
    on packed fp8 rows, gmm2 packed output) with two experts a visit, and left
    off where the chunked body does not apply (one expert a visit, a bias, a
    global scale, an unquantized lhs)."""
    from jax.experimental.pallas import tpu as pltpu

    info = pltpu.get_tpu_info_for_chip(pltpu.ChipVersion.TPU_7X, 1)
    monkeypatch.setattr(pltpu, "get_tpu_info", lambda: info)
    m = 65536
    gs = jax.ShapeDtypeStruct((EXPERTS,), jnp.int32)
    lhs1 = jax.ShapeDtypeStruct((m, HIDDEN), jnp.bfloat16)
    lhs2 = jax.ShapeDtypeStruct((m, INTER), jnp.bfloat16)
    w1 = jax.ShapeDtypeStruct((EXPERTS, HIDDEN, 2 * INTER), jnp.float8_e4m3fn)
    w2 = jax.ShapeDtypeStruct((EXPERTS, INTER, HIDDEN), jnp.float8_e4m3fn)
    s1 = jax.ShapeDtypeStruct((EXPERTS, 1, 1, 2 * INTER), jnp.float32)
    s2 = jax.ShapeDtypeStruct((EXPERTS, 1, 1, HIDDEN), jnp.float32)
    off = jnp.array([0], jnp.int32)
    tiling = fused_moe_gmm.tiling_with_bucket(64)
    common = dict(
        tile_info=tiling,
        vmem_limit_bytes=60 << 20,
        acc_dtype=None,
        maybe_quantize_lhs=True,
        zero_initialize=False,
        chunk_epilogue=True,
    )

    def cfgs(lhs, w, s, **kw):
        return gmm_v2.make_gmm_configs(
            lhs, w, s, kw.pop("bias", None), gs, off, **{**common, **kw}
        )

    c1 = cfgs(
        lhs1,
        w1,
        s1,
        out_dtype=jnp.bfloat16,
        fuse_act="silu",
        experts_per_visit=2,
        lhs_packed_fp8=True,
    )
    c2 = cfgs(lhs2, w2, s2, out_dtype=jnp.bfloat16, experts_per_visit=2, pack_out=True)
    assert c1.chunk_epilogue and c2.chunk_epilogue
    assert "-ce-" in gmm_v2.get_scope_name(c1) and "-ce-" in gmm_v2.get_scope_name(c2)
    assert not cfgs(
        lhs2, w2, s2, out_dtype=jnp.bfloat16, experts_per_visit=1
    ).chunk_epilogue
    assert not cfgs(
        lhs2,
        w2,
        s2,
        out_dtype=jnp.bfloat16,
        experts_per_visit=2,
        bias=jax.ShapeDtypeStruct((EXPERTS, 1, HIDDEN), jnp.float32),
    ).chunk_epilogue
    assert not cfgs(
        lhs2,
        w2,
        s2,
        out_dtype=jnp.bfloat16,
        experts_per_visit=2,
        rhs_global_scale=jax.ShapeDtypeStruct((EXPERTS,), jnp.float32),
    ).chunk_epilogue
    assert not cfgs(
        lhs2,
        w2,
        s2,
        out_dtype=jnp.bfloat16,
        experts_per_visit=2,
        maybe_quantize_lhs=False,
    ).chunk_epilogue
    off_cfg = cfgs(
        lhs2, w2, s2, out_dtype=jnp.bfloat16, experts_per_visit=2, chunk_epilogue=False
    )
    assert not off_cfg.chunk_epilogue and "-ce-" not in gmm_v2.get_scope_name(off_cfg)


def test_pack_pair_is_pack_halves_of_the_two_halves():
    bits = (
        np.random.default_rng(3)
        .integers(0, 1 << 16, (32, 512), dtype=np.uint32)
        .astype(np.uint16)
    )
    v = jnp.asarray(bits.view(jnp.bfloat16))
    np.testing.assert_array_equal(
        np.asarray(gmm_v2.pack_pair(v[:, :256], v[:, 256:])),
        np.asarray(gmm_v2.pack_halves(v)),
    )


def test_gmm_mlp_v2_chunk_epilogue_and_window_rows_kernel_names(monkeypatch):
    """Kernel name suffixes -ce, +vf/+vfz, and -w{window_rows} appear only when on."""
    from jax.experimental.pallas import tpu as pltpu

    info = pltpu.get_tpu_info_for_chip(pltpu.ChipVersion.TPU_7X, 1)
    monkeypatch.setattr(pltpu, "get_tpu_info", lambda: info)
    names = []
    monkeypatch.setattr(
        gmm_v2.pl,
        "pallas_call",
        lambda *a, **kw: names.append(kw["name"])
        or (lambda *args: jnp.zeros(kw["out_shape"].shape, kw["out_shape"].dtype)),
    )
    m = 512
    gs = jnp.zeros((EXPERTS,), jnp.int32)
    lhs = jnp.zeros((m, HIDDEN), jnp.bfloat16)
    w1 = jnp.zeros((EXPERTS, HIDDEN, 2 * INTER), jnp.float8_e4m3fn)
    w2 = jnp.zeros((EXPERTS, INTER, HIDDEN), jnp.float8_e4m3fn)
    s1 = jnp.zeros((EXPERTS, 1, 1, 2 * INTER), jnp.float32)
    s2 = jnp.zeros((EXPERTS, 1, 1, HIDDEN), jnp.float32)
    common = dict(fuse_act="silu", experts_per_visit=2, pack_out=True, bucket=32)
    fused_moe_gmm.mlp_wrapper(lhs, w1, s1, w2, s2, gs, **common)
    fused_moe_gmm.mlp_wrapper(lhs, w1, s1, w2, s2, gs, chunk_epilogue=1, **common)
    fused_moe_gmm.mlp_wrapper(
        lhs, w1, s1, w2, s2, gs, chunk_epilogue=2, window_rows=256, **common
    )
    fused_moe_gmm.mlp_wrapper(
        lhs, w1, s1, w2, s2, gs, chunk_epilogue=3, window_rows=128, **common
    )
    assert "-ce-" not in names[0] and "+vf" not in names[0] and "-w" not in names[0]
    assert "-ce-" in names[1] and "+vf" not in names[1] and "-w" not in names[1]
    assert "-ce-" in names[2] and names[2].endswith("+vf-w256")
    assert "-ce-" in names[3] and names[3].endswith("+vfz-w128")


# ------------------------------------------------------ SparseCore combine


@pytest.mark.parametrize("topk", [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 16, 20])
def test_dense_runs_reproduce_the_all_valid_route_to_token_map(topk):
    n_phase, tok_per_period, table = ragged_gather_reduce_v3.dense_runs(topk)
    assert n_phase * 16 == tok_per_period * topk
    assert len(table) == n_phase
    for chunk in range(64 * topk // 16):
        period, phase = divmod(chunk, n_phase)
        lanes = []
        for tok, first, length in table[phase]:
            assert length >= 1
            for lane in range(first, first + length):
                lanes.append(lane)
                assert period * tok_per_period + tok == (chunk * 16 + lane) // topk
        assert lanes == list(range(16))
        toks = [t for t, _, _ in table[phase]]
        assert toks == sorted(set(toks))
    if topk == 10:
        assert table == (
            ((0, 0, 10), (1, 10, 6)),
            ((1, 0, 4), (2, 4, 10), (3, 14, 2)),
            ((3, 0, 8), (4, 8, 8)),
            ((4, 0, 2), (5, 2, 10), (6, 12, 4)),
            ((6, 0, 6), (7, 6, 10)),
        )


def test_dense_combine_mode_and_presorted_validation():
    assert ragged_gather_reduce_v3.normalize_dense_mode() == ""
    assert ragged_gather_reduce_v3.normalize_dense_mode(" reg ") == "reg"
    for bad in ("addupdate", "registers"):
        with pytest.raises(ValueError):
            ragged_gather_reduce_v3.normalize_dense_mode(bad)

    x = jnp.zeros((8, 128), jnp.bfloat16)
    idx = jnp.arange(8, dtype=jnp.int32)
    w = jnp.ones((8,), jnp.float32)
    valid = jnp.ones((8,), jnp.bool_)
    with pytest.raises(ValueError, match="dense_mode"):
        ragged_gather_reduce_v3.ragged_gather_reduce(
            x, idx, w, valid, reduce_group_size=2, dense_mode="bogus"
        )
    with pytest.raises(ValueError, match="presorted"):
        ragged_gather_reduce_v3.ragged_gather_reduce(
            x, idx, w, valid, reduce_group_size=2, presorted="bogus"
        )


def test_blocks_presorted_and_build_route_metadata_match_partition():
    """presorted='check' matches presorted='' bitwise for both prefix-valid and
    non-prefix-valid masks; 'static' matches on prefix-valid masks."""
    v3 = ragged_gather_reduce_v3
    assert bool(v3.blocks_presorted(jnp.ones((4, 32), jnp.bool_))) is True
    assert bool(
        v3.blocks_presorted(
            jnp.array([[True, True, False, False], [True, False, False, False]])
        )
    )
    assert (
        bool(
            v3.blocks_presorted(
                jnp.array([[True, True, False, False], [False, True, True, False]])
            )
        )
        is False
    )

    tokens, topk = 130, 10
    rng = np.random.default_rng(77)
    idx = jnp.asarray(rng.permutation(tokens * topk), jnp.int32)
    w = jnp.asarray(rng.random(tokens * topk), jnp.float32)

    # Case 1: trailing padded tokens -> every block's valid routes form a prefix.
    valid_prefix = jnp.ones((tokens * topk,), jnp.bool_).at[-37:].set(False)
    ref_p = v3.build_route_metadata(idx, w, valid_prefix, topk, 4, presorted="")
    for mode in ("check", "static"):
        got = v3.build_route_metadata(idx, w, valid_prefix, topk, 4, presorted=mode)
        for a, b in zip(got[:3], ref_p[:3]):
            np.testing.assert_array_equal(np.asarray(a), np.asarray(b))
        assert got[3:] == ref_p[3:]

    # Case 2: scattered invalid routes -> check takes partition branch, bitwise equal.
    valid_gap = valid_prefix.at[5].set(False)
    ref_g = v3.build_route_metadata(idx, w, valid_gap, topk, 4, presorted="")
    got_g = v3.build_route_metadata(idx, w, valid_gap, topk, 4, presorted="check")
    for a, b in zip(got_g[:3], ref_g[:3]):
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b))


def test_packed_combine_uses_half_the_column_partitions():
    from jax._src import tpu_info as ti

    v3 = ragged_gather_reduce_v3
    info = ti.get_tpu_info_for_chip(ti.ChipVersion.TPU_7X, 1)
    assert v3.partition_counts(2560, info) == (4, 8)
    assert v3.partition_counts(2560, info, packed=True) == (2, 16)
    assert v3.packed_gather_words(2560, info) == 640
    assert v3.packed_gather_words(2560, info) % info.num_lanes == 0
    assert v3.token_block_alignment(
        2560, info, packed=True
    ) == 2 * v3.token_block_alignment(2560, info)


def test_packed_combine_fallback_equals_the_unpacked_combine(monkeypatch):
    import dataclasses as dc

    from jax._src import tpu_info as ti
    from jax._src.pallas.mosaic import tpu_info as pti
    from jax.experimental.pallas import tpu as pltpu

    info = dc.replace(
        ti.get_tpu_info_for_chip(ti.ChipVersion.TPU_7X, 1), sparse_core=None
    )
    for mod in (pltpu, ti, pti):
        monkeypatch.setattr(mod, "get_tpu_info", lambda: info, raising=False)
    rng = np.random.default_rng(3)
    t, k, h = 64, 10, 512
    rows = jnp.asarray(rng.standard_normal((t * k, h)), jnp.bfloat16)
    idx = jnp.asarray(rng.permutation(t * k), jnp.int32)
    w = jnp.asarray(rng.random(t * k), jnp.float32)
    valid = jnp.ones((t * k,), bool)
    a = ragged_gather_reduce_v3.ragged_gather_reduce(
        rows, idx, w, valid, reduce_group_size=k
    )
    b = ragged_gather_reduce_v3.ragged_gather_reduce(
        gmm_v2.pack_halves(rows), idx, w, valid, reduce_group_size=k, x_packed=True
    )
    np.testing.assert_array_equal(_bits(a), _bits(b))


def test_ragged_gather_reduce_v3_traces_packed_dense_presorted(monkeypatch):
    _pin_tpu_7x(monkeypatch)
    x_p = jax.ShapeDtypeStruct((64000, HIDDEN // 2), jnp.uint32)
    idx_p = jax.ShapeDtypeStruct((64000,), jnp.int32)
    w_p = jax.ShapeDtypeStruct((64000,), jnp.float32)
    valid_p = jax.ShapeDtypeStruct((64000,), jnp.bool_)
    out = jax.eval_shape(
        lambda a, b, c, d: ragged_gather_reduce_v3.ragged_gather_reduce(
            a,
            b,
            c,
            d,
            reduce_group_size=TOPK,
            x_packed=True,
            dense_mode="reg",
            presorted="check",
        ),
        x_p,
        idx_p,
        w_p,
        valid_p,
    )
    assert out.shape == (6400, HIDDEN) and out.dtype == jnp.bfloat16


@pytest.mark.parametrize("use_ep", [False, True])
def test_packed_combine_reaches_gmm2_and_combine_on_non_ep_only(monkeypatch, use_ep):
    experts, hidden, inter, topk, tokens = 16, 512, 128, 4, 640
    k1, k2, k3 = jax.random.split(jax.random.key(8), 3)
    w1, s1 = _fp8_per_channel(k1, (experts, hidden, 2 * inter))
    w2, s2 = _fp8_per_channel(k2, (experts, inter, hidden))
    x = (jax.random.normal(k3, (tokens, hidden), jnp.float32) / 4).astype(jnp.bfloat16)
    rng = np.random.default_rng(9)
    ids = jnp.asarray(
        np.stack([rng.choice(experts, topk, replace=False) for _ in range(tokens)]),
        jnp.int32,
    )
    w = jnp.asarray(rng.random((tokens, topk)), jnp.bfloat16)
    seen = []

    def fake_combine(rows, rev, wts, valid, reduce_group_size, x_packed=False, **kw):
        seen.append((x_packed, kw))
        return _ref_combine(
            gmm_v2.unpack_halves(rows) if x_packed else rows,
            rev,
            wts,
            valid,
            reduce_group_size,
        )

    monkeypatch.setattr(
        fused_moe_gmm, "_local_ragged_combine_eligible", lambda *a, **k: True
    )
    monkeypatch.setattr(fused_moe_gmm, "ragged_gather_reduce_v3", fake_combine)
    xs, gs, rev, wf, valid, tok = prepare_routed_gmm_inputs(
        x,
        ids,
        w,
        local_num_experts=experts,
        topk=topk,
        use_ep=False,
        use_sparse_core=False,
    )
    outs = []
    for packed in (False, True):
        packs = []
        seen.clear()
        monkeypatch.setattr(fused_moe_gmm, "gmm_wrapper", _ref_gmm(packs=packs))
        outs.append(
            fused_moe_gmm.moe_gmm(
                xs,
                w1,
                s1,
                None,
                w2,
                s2,
                None,
                gs,
                rev,
                wf,
                valid,
                tok,
                activation="silu",
                num_tokens=tokens,
                topk=topk,
                use_ep=use_ep,
                use_sparse_core=False,
                nonep_combine_packed=packed,
                combine_presorted=True,
                sc_combine_dense="reg",
            )
        )
        engaged = packed and not use_ep
        assert packs == [False, engaged]
        if not use_ep:
            assert seen == [(engaged, {"dense_mode": "reg", "presorted": "check"})]
    np.testing.assert_array_equal(_bits(outs[0]), _bits(outs[1]))


# ----------------------------------------------------------- vLLM adapter


def test_nonep_moe_config_hashable_enabled_and_validation():
    cfg_cls = vllm_adapter.NonepMoEConfig

    base = cfg_cls()
    assert not base.enabled
    variants = [
        cfg_cls(permute="packed_onehot"),
        cfg_cls(gather="sc_padded"),
        cfg_cls(gather="sc_fp8"),
        cfg_cls(dispatch_chunks=2),
        cfg_cls(gmm_bucket=64),
        cfg_cls(gmm_experts_per_visit=2),
        cfg_cls(fused_mlp=True),
        cfg_cls(combine_packed=True),
        cfg_cls(combine_presorted=True),
        cfg_cls(sc_combine_dense="reg"),
    ]
    assert len({base, *variants}) == 1 + len(variants)
    assert all(cfg.enabled for cfg in variants)

    for bad_kw in (
        dict(permute="two_sorts"),
        dict(gather="xla_colchunk"),
        dict(dispatch_chunks=0),
        dict(gmm_bucket=-1),
        dict(gmm_experts_per_visit=3),
        dict(gmm_experts_per_visit=4, chunk0_experts=66),
        dict(sc_combine_dense="addupdate"),
        dict(dense_expert_threshold=-1),
    ):
        with pytest.raises(ValueError):
            cfg_cls(**bad_kw)


def test_vllm_adapter_caches_distinct_ops_per_config(monkeypatch):
    built = []

    def fake_jax_op(name, fn):
        built.append((name, fn.keywords))

        class _Op:
            def register_fake(self, _fn):
                return None

        return _Op()

    monkeypatch.setattr(vllm_adapter.pallas, "jax_op", fake_jax_op)
    monkeypatch.setattr(vllm_adapter, "_fused_moe_kernel_cache", {})
    cfg_a = vllm_adapter.NonepMoEConfig(
        gather="sc_padded",
        fused_mlp=True,
        gmm_bucket=64,
        gmm_experts_per_visit=2,
        combine_packed=True,
        sc_combine_dense="reg",
    )
    cfg_b = vllm_adapter.NonepMoEConfig(
        permute="packed_onehot",
        gather="sc_fp8",
        dispatch_chunks=2,
        fused_mlp=True,
        gmm_bucket=64,
        gmm_experts_per_visit=2,
        combine_packed=True,
        combine_presorted=True,
        sc_combine_dense="reg",
    )

    vllm_adapter.prebuild_fused_moe_kernel(topk=10, activation="silu", config=cfg_a)
    vllm_adapter.prebuild_fused_moe_kernel(topk=10, activation="silu", config=cfg_a)
    vllm_adapter.prebuild_fused_moe_kernel(topk=10, activation="silu", config=cfg_b)

    assert len(built) == 2
    assert all(
        name.startswith("pallas::qwen4_exp_nonep_fused_moe_") for name, _ in built
    )
    assert built[0][1]["nonep_gather"] == "sc_padded"
    assert built[0][1]["nonep_dispatch_chunks"] == 1
    assert built[1][1]["nonep_permute"] == "packed_onehot"
    assert built[1][1]["nonep_gather"] == "sc_fp8"
    assert built[1][1]["nonep_dispatch_chunks"] == 2
    assert built[1][1]["combine_presorted"] is True


@pytest.mark.parametrize("return_rows", [False, True])
@pytest.mark.parametrize("with_row_info", [False, True])
def test_vllm_adapter_fused_moe_gmm_real_jax_op_meta(
    monkeypatch, return_rows, with_row_info
):
    import torch

    monkeypatch.setattr(vllm_adapter, "_fused_moe_kernel_cache", {})

    tokens, hidden, inter, experts, topk = 8, 128, 128, 4, 2
    hidden_states = torch.empty((tokens, hidden), dtype=torch.bfloat16, device="meta")
    w1 = torch.empty(
        (experts, hidden, 2 * inter), dtype=torch.float8_e4m3fn, device="meta"
    )
    w2 = torch.empty((experts, inter, hidden), dtype=torch.float8_e4m3fn, device="meta")
    s1 = torch.empty((experts, 1, 1, 2 * inter), dtype=torch.float32, device="meta")
    s2 = torch.empty((experts, 1, 1, hidden), dtype=torch.float32, device="meta")
    tw = torch.empty((tokens, topk), dtype=torch.bfloat16, device="meta")
    ti = torch.empty((tokens, topk), dtype=torch.int32, device="meta")
    row_info = (
        torch.empty((1,), dtype=torch.int32, device="meta") if with_row_info else None
    )
    cfg = vllm_adapter.NonepMoEConfig(gather="sc_padded", sc_combine_dense="reg")

    out = vllm_adapter.fused_moe_gmm(
        hidden_states,
        w1,
        w2,
        s1,
        s2,
        None,
        None,
        tw,
        ti,
        None,
        topk=topk,
        activation="silu",
        row_info=row_info,
        return_rows=return_rows,
        config=cfg,
    )
    expected = (tokens, topk, hidden) if return_rows else (tokens, hidden)
    assert out.shape == expected and out.dtype == torch.bfloat16


# --------------------------------------------------------------------------- TPU


def _require_tpu() -> None:
    try:
        backend = jax.default_backend()
    except Exception as exc:
        pytest.fail(f"JAX TPU backend failed to initialize: {exc}")
    if backend != "tpu":
        pytest.fail(f"Expected JAX TPU backend, got {backend}.")


@pytest.mark.tpu_test
@pytest.mark.parametrize("tokens", [3200, 6400])
def test_fused_moe_func_nonep_choices_bitwise_on_tpu(tokens, monkeypatch):
    _require_tpu()
    k1, k2, k3 = jax.random.split(jax.random.key(7), 3)
    w1, s1 = _fp8_per_channel(k1, (EXPERTS, HIDDEN, 2 * INTER))
    w2, s2 = _fp8_per_channel(k2, (EXPERTS, INTER, HIDDEN))
    x = (jax.random.normal(k3, (tokens, HIDDEN), jnp.float32) / 4).astype(jnp.bfloat16)
    ids, w = _routing(tokens)
    threshold = fused_moe_gmm.resolve_onehot_permute_threshold()

    orig_mlp = fused_moe_gmm.mlp_wrapper
    mlp_succeeded = 0

    def spy_mlp(*args, **kwargs):
        nonlocal mlp_succeeded
        res = orig_mlp(*args, **kwargs)
        mlp_succeeded += 1
        return res

    monkeypatch.setattr(fused_moe_gmm, "mlp_wrapper", spy_mlp)

    def run(route_ids=ids, **kw):
        return fused_moe_gmm.fused_moe_func(
            x,
            w1,
            w2,
            s1,
            s2,
            None,
            None,
            w,
            route_ids,
            topk=TOPK,
            activation="silu",
            use_ep=False,
            use_sparse_core=True,
            onehot_moe_permute_threshold=threshold,
            **kw,
        )

    out = run()
    ref = _bits(out)
    assert np.isfinite(np.asarray(out, np.float32)).all()
    for kw in (
        dict(nonep_gather="sc_padded"),
        dict(nonep_gather="sc_fp8"),
        dict(nonep_permute="packed_onehot"),
        dict(nonep_gmm_bucket=64),
        dict(nonep_gmm_experts_per_visit=2),
        dict(nonep_combine_packed=True),
        dict(combine_presorted=True),
        dict(sc_combine_dense="reg"),
        dict(nonep_fused_mlp=True),
        dict(
            nonep_gather="sc_padded",
            nonep_fused_mlp=True,
            nonep_gmm_bucket=64,
            nonep_gmm_experts_per_visit=2,
            nonep_combine_packed=True,
            sc_combine_dense="reg",
        ),
        dict(
            nonep_permute="packed_onehot",
            nonep_gather="sc_fp8",
            nonep_dispatch_chunks=2,
            nonep_fused_mlp=True,
            nonep_gmm_bucket=64,
            nonep_gmm_experts_per_visit=2,
            nonep_combine_packed=True,
            combine_presorted=True,
            sc_combine_dense="reg",
        ),
        dict(
            nonep_permute="packed_onehot",
            nonep_gather="sc_fp8",
            nonep_dispatch_chunks=2,
            nonep_fused_mlp=True,
            nonep_gmm_bucket=64,
            nonep_gmm_experts_per_visit=2,
            nonep_combine_packed=True,
            combine_presorted=True,
            sc_combine_dense="reg",
            nonep_combine_tc_share=0.45,
            nonep_route_bounds=True,
            nonep_chunk0_experts=64,
        ),
        dict(
            nonep_permute="packed_onehot",
            nonep_gather="sc_fp8",
            nonep_dispatch_chunks=2,
            nonep_fused_mlp=True,
            nonep_gmm_bucket=64,
            nonep_gmm_experts_per_visit=4,
            nonep_combine_packed=True,
            combine_presorted=True,
            sc_combine_dense="reg",
            nonep_combine_tc_share=0.45,
            nonep_route_bounds=True,
            nonep_chunk0_experts=64,
        ),
    ):
        before = mlp_succeeded
        np.testing.assert_array_equal(_bits(run(**kw)), ref, err_msg=str(kw))
        if kw.get("nonep_fused_mlp"):
            expected = kw.get("nonep_dispatch_chunks", 1)
            assert mlp_succeeded - before == expected, (
                f"fused_mlp expected {expected} calls, got {mlp_succeeded - before} "
                f"for {kw}"
            )

    unused = int(np.setdiff1d(np.arange(EXPERTS), np.asarray(ids[0]))[0])
    assert (_bits(run(route_ids=ids.at[0, 0].set(unused))) != ref).any()


@pytest.mark.tpu_test
def test_gmm_v2_and_gmm_mlp_v2_features_bitwise_on_tpu():
    """gmm_v2 (epv=2, pack_out, packed fp8 lhs) and gmm_mlp_v2 (epv in 1/2,
    pack_out, packed fp8 lhs) match plain two-call gmm_v2 bitwise at the served
    Qwen3.8 shape."""
    _require_tpu()
    tokens = 3200
    rows = tokens * TOPK
    k1, k2, k3, k4 = jax.random.split(jax.random.key(21), 4)
    w1, s1 = _fp8_per_channel(k1, (EXPERTS, HIDDEN, 2 * INTER))
    w2, s2 = _fp8_per_channel(k2, (EXPERTS, INTER, HIDDEN))
    x = (jax.random.normal(k3, (rows, HIDDEN), jnp.float32) / 4).astype(jnp.bfloat16)
    gscale2 = jax.random.uniform(k4, (EXPERTS, 1, HIDDEN), jnp.float32) + 0.5
    ids, _ = _routing(tokens)
    gs = jnp.bincount(ids.reshape(-1), length=EXPERTS).astype(jnp.int32)

    h = gmm_v2.gmm_v2(
        x,
        w1,
        gs,
        rhs_scale=s1,
        zero_initialize=False,
        fuse_act="silu",
        preferred_element_type=jnp.bfloat16,
    )
    x_packed = gmm_v2.pack_fp8_rows(x)
    h_packed = gmm_v2.gmm_v2(
        x_packed,
        w1,
        gs,
        rhs_scale=s1,
        zero_initialize=False,
        fuse_act="silu",
        preferred_element_type=jnp.bfloat16,
        lhs_packed_dtype=jnp.bfloat16,
    )
    np.testing.assert_array_equal(_bits(h_packed), _bits(h))

    # epv=2 with rhs_global_scale
    ref_gs = _bits(
        gmm_v2.gmm_v2(
            h,
            w2,
            gs,
            rhs_scale=s2,
            rhs_global_scale=gscale2,
            zero_initialize=False,
            preferred_element_type=jnp.bfloat16,
        )
    )
    got_gs = _bits(
        gmm_v2.gmm_v2(
            h,
            w2,
            gs,
            rhs_scale=s2,
            rhs_global_scale=gscale2,
            zero_initialize=False,
            preferred_element_type=jnp.bfloat16,
            experts_per_visit=2,
        )
    )
    np.testing.assert_array_equal(got_gs, ref_gs)

    ref = _bits(
        gmm_v2.gmm_v2(
            h,
            w2,
            gs,
            rhs_scale=s2,
            zero_initialize=False,
            preferred_element_type=jnp.bfloat16,
        )
    )
    packed_out = gmm_v2.gmm_v2(
        h,
        w2,
        gs,
        rhs_scale=s2,
        zero_initialize=False,
        preferred_element_type=jnp.bfloat16,
        pack_out=True,
    )
    np.testing.assert_array_equal(_bits(gmm_v2.unpack_halves(packed_out)), ref)

    for epv in (1, 2):
        for pack in (False, True):
            got = gmm_v2.gmm_mlp_v2(
                x_packed,
                w1,
                w2,
                gs,
                s1,
                s2,
                fuse_act="silu",
                experts_per_visit=epv,
                pack_out=pack,
                lhs_packed_dtype=jnp.bfloat16,
            )
            if pack:
                got = gmm_v2.unpack_halves(got)
            np.testing.assert_array_equal(
                _bits(got), ref, err_msg=f"gmm_mlp_v2 epv={epv} pack={pack}"
            )


@pytest.mark.tpu_test
def test_ragged_gather_reduce_v3_dense_packed_presorted_bitwise_on_tpu():
    """SparseCore combine dense_mode='reg', x_packed, and presorted='check'
    match the default kernel bitwise on partial destination blocks."""
    _require_tpu()
    from vllm_torchtpu.kernels.sparse_core.support import get_sparse_core_info

    sc_info = get_sparse_core_info()
    if sc_info is None or sc_info.num_lanes != 16:
        pytest.skip("ragged_gather_reduce_v3 requires a 16-lane SparseCore")

    tokens = 6400
    rows_n = tokens * TOPK
    rng = np.random.default_rng(23)
    x = jnp.asarray(
        jax.random.normal(jax.random.key(24), (rows_n, HIDDEN), jnp.float32) / 4,
        jnp.bfloat16,
    )
    idx = jnp.asarray(rng.permutation(rows_n), jnp.int32)
    w = jnp.asarray(rng.random(rows_n), jnp.float32)
    valid = jnp.ones((rows_n,), jnp.bool_).at[-17:].set(False)
    x_packed = gmm_v2.pack_halves(x)

    ref = _bits(
        ragged_gather_reduce_v3.ragged_gather_reduce(
            x, idx, w, valid, reduce_group_size=TOPK
        )
    )
    for dense in ("", "reg"):
        for packed in (False, True):
            for presorted in ("", "check"):
                if not dense and not packed and not presorted:
                    continue
                got = _bits(
                    ragged_gather_reduce_v3.ragged_gather_reduce(
                        x_packed if packed else x,
                        idx,
                        w,
                        valid,
                        reduce_group_size=TOPK,
                        x_packed=packed,
                        dense_mode=dense,
                        presorted=presorted,
                    )
                )
                np.testing.assert_array_equal(
                    got,
                    ref,
                    err_msg=f"dense={dense!r} packed={packed} presorted={presorted!r}",
                )
