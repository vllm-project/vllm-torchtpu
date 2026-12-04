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
"""CPU (Pallas interpret) tests: the folded decode MoE kernel (permute +
streamed expert MLP + combine in one call) against the three steps run apart."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.kernels.megablox import gmm_decode_stream as S

K, F, G, CHUNK = 1024, 512, 6, 256


def _weights():
    keys = jax.random.split(jax.random.key(1), 4)
    w1 = (jax.random.normal(keys[0], (G, K, 2 * F)) * 2).astype(jnp.float4_e2m1fn)
    w2 = (jax.random.normal(keys[1], (G, F, K)) * 2).astype(jnp.float4_e2m1fn)
    s1 = jax.random.uniform(keys[2], (G, K // 128, 1, 2 * F), jnp.float32, 0.01, 0.03)
    s2 = jax.random.uniform(keys[3], (G, F // 128, 1, K), jnp.float32, 0.01, 0.03)
    return w1, w2, s1, s2


def _routing(num_tokens, topk, seed, local_share, hot=None):
    """EP routing of one rank: local expert ids in [0, G) or -1, the
    expert-sorted routed row of each (token, k), group sizes, valid rows."""
    rng = np.random.default_rng(seed)
    ids = np.full((num_tokens, topk), -1, np.int32)
    for t in range(num_tokens):
        for k in range(topk):
            if rng.random() < local_share:
                ids[t, k] = hot if hot is not None else rng.integers(0, G)
        loc = [e for e in ids[t] if e >= 0]
        if len(set(loc)) != len(loc):  # an expert at most once per token
            seen = set()
            for k in range(topk):
                if ids[t, k] >= 0:
                    if ids[t, k] in seen:
                        ids[t, k] = -1
                    seen.add(ids[t, k])
    keys = np.where(ids >= 0, ids, G).reshape(-1)
    order = np.argsort(keys, kind="stable")
    revert = np.empty_like(order)
    revert[order] = np.arange(order.size)
    gs = np.bincount(keys, minlength=G + 1)[:G].astype(np.int32)
    w = rng.uniform(0.05, 0.5, (num_tokens, topk)).astype(np.float32)
    w = np.where(ids >= 0, w, 0).astype(jnp.bfloat16)
    return revert.astype(np.int32), gs, int(gs.sum()), w, order


def _unfolded(hidden, revert, w, gs, valid, order, wts, slots):
    """bounded permute -> gmm_decode_stream_mlp -> bounded combine, apart."""
    num_tokens, topk = w.shape
    w1, w2, s1, s2 = wts
    tok = order // topk  # token of each expert-sorted routed row
    h = np.asarray(hidden.astype(jnp.float32))
    h = np.where(np.isfinite(h), h, 0)
    x = jnp.asarray(h[tok]).astype(jnp.bfloat16)
    rows = S.gmm_decode_stream_mlp(
        x, w1, w2, jnp.asarray(gs), s1, s2, jnp.zeros((1,), jnp.int32),
        fuse_act="swigluoai", out_dtype=jnp.bfloat16, chunk_rows=CHUNK,
        slots=slots, max_group_size=num_tokens, interpret=True,
    )
    rows = jnp.where(jnp.arange(rows.shape[0])[:, None] < valid, rows, 0)
    comb = np.zeros((num_tokens, rows.shape[0]), np.float32)
    for t in range(num_tokens):
        for k in range(topk):
            comb[t, revert[t * topk + k]] += float(w[t, k])
    out = jnp.dot(
        jnp.asarray(comb).astype(jnp.bfloat16), rows,
        preferred_element_type=jnp.float32,
    )
    return np.asarray(out.astype(jnp.bfloat16).astype(jnp.float32))


@pytest.mark.parametrize(
    "num_tokens,topk,share,slots,rcap,hot,nan_row",
    [
        (128, 4, 0.2, 3, 512, None, None),  # small-m buckets, all rows in VMEM
        (128, 4, 0.2, 3, 128, None, 5),  # one 128-row cap; a NaN token
        (256, 4, 0.15, 2, 512, None, None),  # > 512 routed rows: 2 token blocks
        (256, 4, 0.15, 3, 512, 2, None),  # one hot expert: bf16 128-row tiles
        (128, 4, 0.0, 3, 256, None, None),  # no local route: zeros
        (384, 4, 0.12, 3, 256, None, 300),  # 3 token blocks, cap < routed rows
    ],
)
@pytest.mark.parametrize("overlap", ["", "comb+hid+mask"])
def test_fold_matches_unfolded(
    num_tokens, topk, share, slots, rcap, hot, nan_row, overlap
):
    wts = _weights()
    revert, gs, valid, w, order = _routing(num_tokens, topk, 7, share, hot)
    assert valid <= rcap
    hidden = jax.random.uniform(
        jax.random.key(3), (num_tokens, K), jnp.float32, -1, 1
    ).astype(jnp.bfloat16)
    if nan_row is not None:
        hidden = hidden.at[nan_row, 3].set(jnp.nan)
    ref = _unfolded(hidden, revert, w, gs, valid, order, wts, slots)
    w1, w2, s1, s2 = wts
    out = S.gmm_decode_stream_fold(
        hidden, jnp.asarray(revert), jnp.asarray(w), jnp.asarray([valid], jnp.int32),
        w1, w2, jnp.asarray(gs), s1, s2, jnp.zeros((1,), jnp.int32),
        fuse_act="swigluoai", chunk_rows=CHUNK, slots=slots, rcap=rcap,
        interpret=True, overlap=overlap,
    )
    out = np.asarray(out.astype(jnp.float32))
    if nan_row is not None:
        # The NaN element is zeroed before the permute, as the bounded permute does.
        assert np.isfinite(out).all()
    np.testing.assert_array_equal(out, ref)
    if share == 0:
        assert not out.any()


# TPU_MOE_DECODE_STREAM_FOLD_ANY_T: served c32/c48/c64 decode buckets that are
# not multiples of 128 (partial last hidden block; slot cap rounded up to 128).
_ANY_T = [40, 48, 96, 160, 192, 224, 288, 320, 352, 448, 480]


@pytest.mark.parametrize("num_tokens", _ANY_T)
@pytest.mark.parametrize("overlap", ["", "comb+hid+mask"])
def test_fold_any_t_matches_unfolded(num_tokens, overlap):
    if overlap and num_tokens not in (48, 160, 480):
        pytest.skip("overlap items covered at one small, mid and large bucket")
    topk, slots = 4, 3
    rcap = S.fold_rcap(num_tokens, topk, K, F, K, CHUNK, slots, 512, any_t=True)
    assert rcap is not None and rcap % 128 == 0
    # EP8-like local share; a NaN token in the partial last block.
    share = min(0.2, 0.8 * rcap / (num_tokens * topk))
    wts = _weights()
    revert, gs, valid, w, order = _routing(num_tokens, topk, 11, share)
    assert valid <= rcap
    hidden = jax.random.uniform(
        jax.random.key(9), (num_tokens, K), jnp.float32, -1, 1
    ).astype(jnp.bfloat16)
    hidden = hidden.at[num_tokens - 3, 7].set(jnp.nan)
    ref = _unfolded(hidden, revert, w, gs, valid, order, wts, slots)
    w1, w2, s1, s2 = wts
    out = S.gmm_decode_stream_fold(
        hidden, jnp.asarray(revert), jnp.asarray(w), jnp.asarray([valid], jnp.int32),
        w1, w2, jnp.asarray(gs), s1, s2, jnp.zeros((1,), jnp.int32),
        fuse_act="swigluoai", chunk_rows=CHUNK, slots=slots, rcap=rcap,
        interpret=True, overlap=overlap,
    )
    out = np.asarray(out.astype(jnp.float32))
    assert np.isfinite(out).all()
    np.testing.assert_array_equal(out, ref)


def test_fold_rcap_any_t():
    # Off: only whole stream tiles; on: any multiple of 8, caps of 128 rows.
    assert S.fold_rcap(96, 4, K, F, K, CHUNK, 3) is None
    assert S.fold_rcap(96, 4, K, F, K, CHUNK, 3, any_t=True) == 384
    assert S.fold_rcap(48, 4, K, F, K, CHUNK, 3, any_t=True) == 256
    assert S.fold_rcap(44, 4, K, F, K, CHUNK, 3, any_t=True) is None
    assert S.fold_rcap(160, 4, K, F, K, CHUNK, 3, 512, any_t=True) == 512
    # Whole-tile buckets are unchanged.
    for t in (128, 256):
        assert S.fold_rcap(t, 4, K, F, K, CHUNK, 3, any_t=True) == S.fold_rcap(
            t, 4, K, F, K, CHUNK, 3
        )
    # Served shape: every c32-c64 bucket fits at the 512-row cap.
    for t in _ANY_T:
        if t >= 48:
            r = S.fold_rcap(t, 4, 6144, 3072, 6144, 1536, 3, 512, any_t=True)
            assert r is not None and r <= 512, t


def test_fold_rcap():
    # All routed rows when they fit, else a power-of-two cap of 128 rows.
    assert S.fold_rcap(128, 4, K, F, K, CHUNK, 3) == 512
    assert S.fold_rcap(128, 4, K, F, K, CHUNK, 3, max_rcap=256) == 256
    assert S.fold_rcap(96, 4, K, F, K, CHUNK, 3) is None  # T % 128 tiles
    # Served shape (MiniMax M3 EP8 decode, T=256): fits with 3 and 4 slots.
    r3 = S.fold_rcap(256, 4, 6144, 3072, 6144, 1536, 3)
    r4 = S.fold_rcap(256, 4, 6144, 3072, 6144, 1536, 4)
    assert r3 is not None and r4 is not None and r4 <= r3


def test_fused_moe_func_fold_wiring(monkeypatch):
    """fused_moe_func with TPU_MOE_DECODE_STREAM_FOLD_COMBINE on an EP one-hot
    step routes through the folded kernel (CPU: interpret, TPU-only gates
    patched) and returns each token's weighted local expert outputs."""
    import functools

    from vllm_torchtpu.layers.core import fused_moe_gmm as M

    monkeypatch.setenv("TPU_MOE_DECODE_STREAM_FOLD_COMBINE", "1")
    monkeypatch.setenv("TPU_GMM_V2_DECODE_STREAM", f"{CHUNK}:3@2048")
    monkeypatch.setattr(M, "_use_bounded_onehot", lambda *a: True)
    monkeypatch.setattr(S, "eligible", lambda *a: None)
    calls = []
    fold = functools.partial(S.gmm_decode_stream_fold, interpret=True)
    monkeypatch.setattr(
        S, "gmm_decode_stream_fold", lambda *a, **k: calls.append(1) or fold(*a, **k)
    )
    num_tokens, topk, ep = 128, 4, 4
    w1, w2, s1, s2 = _weights()
    rng = np.random.default_rng(5)
    ids = np.stack([rng.choice(G * ep, topk, replace=False) for _ in range(num_tokens)])
    w = rng.uniform(0.05, 0.5, (num_tokens, topk)).astype(np.float32)
    hidden = jax.random.uniform(
        jax.random.key(4), (num_tokens, K), jnp.float32, -1, 1
    ).astype(jnp.bfloat16)
    start = G  # this rank owns global experts [G, 2G)
    out = M.fused_moe_func(
        hidden, w1, w2, s1, s2, None, None,
        jnp.asarray(w).astype(jnp.bfloat16), jnp.asarray(ids, jnp.int32),
        experts_start=jnp.asarray(start, jnp.int32), topk=topk,
        activation="swigluoai", use_ep=True, use_sparse_core=True,
        onehot_moe_permute_threshold=2048,
    )
    assert calls, "the folded kernel did not run"
    # Dequantized reference per (token, local route).
    from vllm_torchtpu.kernels.megablox.gmm_v2 import gate_up_act

    h = np.asarray(hidden.astype(jnp.float32))
    w1f = np.asarray(w1.astype(jnp.float32)) * np.repeat(np.asarray(s1)[:, :, 0], 128, 1)
    w2f = np.asarray(w2.astype(jnp.float32)) * np.repeat(np.asarray(s2)[:, :, 0], 128, 1)
    wb = np.asarray(jnp.asarray(w).astype(jnp.bfloat16).astype(jnp.float32))
    ref = np.zeros((num_tokens, K), np.float32)
    for t in range(num_tokens):
        for k in range(topk):
            e = ids[t, k] - start
            if 0 <= e < G:
                a = h[t : t + 1] @ w1f[e]
                y = gate_up_act(jnp.asarray(a[:, :F]), jnp.asarray(a[:, F:]), "swigluoai")
                y = np.asarray(y.astype(jnp.bfloat16).astype(jnp.float32)) @ w2f[e]
                ref[t] += wb[t, k] * y[0]
    out = np.asarray(out.astype(jnp.float32))
    assert np.abs(out - ref).max() <= 2e-2 * np.abs(ref).max()


def test_fold_plan_token_gate(monkeypatch):
    """The fold serves decode buckets up to _FOLD_MAX_TOKENS (T=384 overflows
    scoped VMEM at compile time); larger steps keep the unfolded path."""
    from vllm_torchtpu.layers.core import fused_moe_gmm as M

    monkeypatch.setenv("TPU_MOE_DECODE_STREAM_FOLD_COMBINE", "1")
    monkeypatch.setenv("TPU_GMM_V2_DECODE_STREAM", "1536:3@2048")
    monkeypatch.setattr(M, "_use_bounded_onehot", lambda *a: True)
    monkeypatch.setattr(S, "eligible", lambda *a: None)
    fp4, k, f, g = jnp.float4_e2m1fn, 6144, 3072, 16
    w1 = jax.ShapeDtypeStruct((g, k, 2 * f), fp4)
    w2 = jax.ShapeDtypeStruct((g, f, k), fp4)
    s1 = jax.ShapeDtypeStruct((g, k // 128, 1, 2 * f), jnp.float32)
    s2 = jax.ShapeDtypeStruct((g, f // 128, 1, k), jnp.float32)

    def plan(t):
        return M._stream_fold_plan(
            jax.ShapeDtypeStruct((t, k), jnp.bfloat16), w1, w2, s1, s2,
            jax.ShapeDtypeStruct((t, 4), jnp.bfloat16), topk=4,
            activation="swigluoai", rhs_quant_dtype=None, padded_hidden_size=k,
            onehot_moe_permute_threshold=2048, tc_shared=False,
        )

    assert plan(128) == (1536, 3, 512)
    assert plan(256) == (1536, 3, 1024)
    assert plan(384) is None and plan(512) is None
    # Opt-in larger buckets keep a 512-row cap (2-branch cond above it);
    # the default buckets are unchanged.
    monkeypatch.setenv("TPU_MOE_DECODE_STREAM_FOLD_MAX_TOKENS", "512")
    assert plan(128) == (1536, 3, 512)
    assert plan(256) == (1536, 3, 1024)
    assert plan(384) == (1536, 3, 512) and plan(512) == (1536, 3, 512)
    assert plan(640) is None
    monkeypatch.setenv("TPU_MOE_DECODE_STREAM_FOLD_LARGE_RCAP", "256")
    assert plan(384) == (1536, 3, 256) and plan(256) == (1536, 3, 1024)
    monkeypatch.setenv("TPU_MOE_DECODE_STREAM_FOLD_MAX_TOKENS", "384")
    assert plan(384) == (1536, 3, 256) and plan(512) is None


def test_fold_plan_any_t_gate(monkeypatch):
    """TPU_MOE_DECODE_STREAM_FOLD_ANY_T folds buckets the bounded one-hot
    kernels cannot lay out, from TPU_MOE_DECODE_STREAM_FOLD_MIN_TOKENS up."""
    from vllm_torchtpu.layers.core import fused_moe_gmm as M

    monkeypatch.setenv("TPU_MOE_DECODE_STREAM_FOLD_COMBINE", "512")
    monkeypatch.setenv("TPU_MOE_DECODE_STREAM_FOLD_MAX_TOKENS", "512")
    monkeypatch.setenv("TPU_GMM_V2_DECODE_STREAM", "1536:3@2048")
    monkeypatch.setattr(
        M, "_use_bounded_onehot", lambda t, *a: t % 128 == 0 or t > 256
    )
    monkeypatch.setattr(S, "eligible", lambda *a: None)
    fp4, k, f, g = jnp.float4_e2m1fn, 6144, 3072, 16
    w1 = jax.ShapeDtypeStruct((g, k, 2 * f), fp4)
    w2 = jax.ShapeDtypeStruct((g, f, k), fp4)
    s1 = jax.ShapeDtypeStruct((g, k // 128, 1, 2 * f), jnp.float32)
    s2 = jax.ShapeDtypeStruct((g, f // 128, 1, k), jnp.float32)

    def plan(t):
        return M._stream_fold_plan(
            jax.ShapeDtypeStruct((t, k), jnp.bfloat16), w1, w2, s1, s2,
            jax.ShapeDtypeStruct((t, 4), jnp.bfloat16), topk=4,
            activation="swigluoai", rhs_quant_dtype=None, padded_hidden_size=k,
            onehot_moe_permute_threshold=2048, tc_shared=False,
        )

    off = {t: plan(t) for t in (40, 48, 96, 128, 160, 256, 288, 384, 480)}
    assert off[128] == off[256] == off[384] == (1536, 3, 512)
    assert all(off[t] is None for t in (40, 48, 96, 160, 288, 480))
    monkeypatch.setenv("TPU_MOE_DECODE_STREAM_FOLD_ANY_T", "1")
    assert plan(40) is None  # below FOLD_MIN_TOKENS (48)
    assert plan(48) == (1536, 3, 256)
    assert plan(96) == (1536, 3, 384)
    # Capped (cond) buckets: dense fallback from COND_MIN_TOKENS (288) only;
    # never over the bounded kernels (here T > 256 lays out bounded).
    for t in (160, 192, 224, 288, 320, 352, 448, 480):
        assert plan(t) is None, t
    for t in (128, 256, 384):
        assert plan(t) == off[t]
    monkeypatch.setattr(M, "_use_bounded_onehot", lambda t, *a: t % 128 == 0)
    for t in (288, 320, 352, 448, 480):
        assert plan(t) == (1536, 3, 512), t
    assert plan(224) is None
    monkeypatch.setenv("TPU_MOE_DECODE_STREAM_FOLD_ANY_T_COND_MIN_TOKENS", "0")
    for t in (160, 192, 224):
        assert plan(t) == (1536, 3, 512), t
    monkeypatch.setenv("TPU_MOE_DECODE_STREAM_FOLD_MIN_TOKENS", "100")
    assert plan(96) is None and plan(160) == (1536, 3, 512)


def test_fused_moe_func_fold_any_t_bitwise(monkeypatch):
    """fused_moe_func at a T=96 bucket (dense one-hot permute/combine
    unfolded, CPU interpret): TPU_MOE_DECODE_STREAM_FOLD_ANY_T folds it with
    the same values, through the fold and through its capped fallback."""
    import functools

    from vllm_torchtpu.layers.core import fused_moe_gmm as M

    monkeypatch.setenv("TPU_GMM_V2_DECODE_STREAM", f"{CHUNK}:3@2048")
    monkeypatch.setattr(S, "eligible", lambda *a: None)
    calls = []
    fold = functools.partial(S.gmm_decode_stream_fold, interpret=True)
    monkeypatch.setattr(
        S, "gmm_decode_stream_fold", lambda *a, **k: calls.append(1) or fold(*a, **k)
    )
    mlp = functools.partial(S.gmm_decode_stream_mlp, interpret=True)
    monkeypatch.setattr(S, "gmm_decode_stream_mlp", mlp)
    from vllm_torchtpu.kernels.megablox import gmm_v2

    # CPU: the unfolded GMM's lhs sublane query (bf16 tiles are 16 rows).
    monkeypatch.setattr(gmm_v2, "_get_lhs_sublane_size", lambda d, m: min(16, m))
    num_tokens, topk, ep = 96, 4, 2
    w1, w2, s1, s2 = _weights()
    rng = np.random.default_rng(6)
    ids = np.stack([rng.choice(G * ep, topk, replace=False) for _ in range(num_tokens)])
    w = rng.uniform(0.05, 0.5, (num_tokens, topk)).astype(np.float32)
    hidden = jax.random.uniform(
        jax.random.key(8), (num_tokens, K), jnp.float32, -1, 1
    ).astype(jnp.bfloat16)

    def run():
        jax.clear_caches()
        return np.asarray(
            M.fused_moe_func(
                hidden, w1, w2, s1, s2, None, None,
                jnp.asarray(w).astype(jnp.bfloat16), jnp.asarray(ids, jnp.int32),
                experts_start=jnp.asarray(G, jnp.int32), topk=topk,
                activation="swigluoai", use_ep=True, use_sparse_core=True,
                onehot_moe_permute_threshold=2048,
            ).astype(jnp.float32)
        )

    monkeypatch.setenv("TPU_MOE_DECODE_STREAM_FOLD_COMBINE", "512")
    ref = run()
    assert not calls
    monkeypatch.setenv("TPU_MOE_DECODE_STREAM_FOLD_ANY_T", "1")
    out = run()
    assert calls, "the folded kernel did not run"
    np.testing.assert_array_equal(out, ref)
    # 128-row cap < valid rows (~192 at EP2): the step takes the dense
    # fallback branch, same values.
    monkeypatch.setenv("TPU_MOE_DECODE_STREAM_FOLD_COMBINE", "128")
    monkeypatch.setenv("TPU_MOE_DECODE_STREAM_FOLD_ANY_T_COND_MIN_TOKENS", "0")
    np.testing.assert_array_equal(run(), ref)


def test_fold_overlap_env(monkeypatch):
    """TPU_MOE_DECODE_STREAM_FOLD_OVERLAP items, applied from
    TPU_MOE_DECODE_STREAM_FOLD_OVERLAP_MIN_TOKENS (384) up: T=256 unchanged."""
    from vllm_torchtpu.layers.core import fused_moe_gmm as M

    monkeypatch.delenv("TPU_MOE_DECODE_STREAM_FOLD_OVERLAP_MIN_TOKENS", raising=False)
    monkeypatch.setenv("TPU_MOE_DECODE_STREAM_FOLD_OVERLAP", "")
    assert M._fold_overlap(512) == ""
    monkeypatch.setenv("TPU_MOE_DECODE_STREAM_FOLD_OVERLAP", "1")
    assert M._fold_overlap(256) == ""
    assert M._fold_overlap(384) == "comb+hid+mask"
    assert M._fold_overlap(512) == "comb+hid+mask"
    monkeypatch.setenv("TPU_MOE_DECODE_STREAM_FOLD_OVERLAP", "comb+mask")
    monkeypatch.setenv("TPU_MOE_DECODE_STREAM_FOLD_OVERLAP_MIN_TOKENS", "128")
    assert M._fold_overlap(128) == "comb+mask"
    monkeypatch.setenv("TPU_MOE_DECODE_STREAM_FOLD_OVERLAP", "comb+bogus")
    with pytest.raises(ValueError):
        M._fold_overlap(512)


def test_fold_overlap_keeps_placeholders(monkeypatch):
    """The flag is read inside the fused MoE op's JAX body, so the Dynamo
    fullgraph trace of the op call keeps its placeholder lists."""
    pytest.importorskip("torch_tpu")
    import torch

    from tests.utils.placeholder_signature import assert_flag_keeps_placeholders
    from vllm_torchtpu.layers.adapter import fused_moe as A

    meta = dict(dtype=torch.bfloat16, device="meta")
    g, k, f = 16, 256, 128
    w1 = torch.empty((g, k, 2 * f), **meta)
    w2 = torch.empty((g, f, k), **meta)
    s1 = torch.empty((g, k // 128, 1, 2 * f), dtype=torch.float32, device="meta")
    s2 = torch.empty((g, f // 128, 1, k), dtype=torch.float32, device="meta")
    start = torch.zeros((), dtype=torch.int32, device="meta")
    # Built outside the trace, as prebuild_fused_moe_kernel does when serving.
    op = A._get_fused_moe_custom_op(topk=4, activation="swigluoai", use_ep=True)
    assert_flag_keeps_placeholders(
        lambda x, w, ids: op(x, w1, w2, s1, s2, None, None, w, ids, start),
        lambda t: (
            torch.empty((t, k), **meta),
            torch.empty((t, 4), **meta),
            torch.empty((t, 4), dtype=torch.int32, device="meta"),
        ),
        flag="TPU_MOE_DECODE_STREAM_FOLD_OVERLAP",
        monkeypatch=monkeypatch,
        num_tokens=(384, 512),
        values=("", "1"),
    )


def _zero_tail_moe(
    monkeypatch, zero_tail: bool, drop_zero_tail: bool = False,
    row_mask: bool = False, bad_mask: bool = False,
):
    """fused_moe_func on a c16-like EP one-hot decode step (24 tokens, top-4,
    the dense one-hot permute and combine) through the streamed kernel in
    interpret mode, with TPU_MOE_DECODE_STREAM_ZERO_TAIL as given.
    drop_zero_tail: the kernel ignores zero_tail (the fault)."""
    import functools

    from vllm_torchtpu.layers.core import fused_moe_gmm as M

    jax.clear_caches()
    monkeypatch.setenv("TPU_MOE_DECODE_STREAM_ZERO_TAIL", "1" if zero_tail else "0")
    monkeypatch.setenv("TPU_MOE_DECODE_STREAM_ROW_MASK", "1" if row_mask else "0")
    monkeypatch.setenv("TPU_GMM_V2_DECODE_STREAM", f"{CHUNK}:3@2048")
    monkeypatch.setattr(S, "eligible", lambda *a: None)
    # CPU: the bf16 sublane tile gmm_v2_mlp pads lhs rows to asks the TPU.
    from vllm_torchtpu.kernels.megablox import gmm_v2 as G2

    monkeypatch.setattr(G2, "_get_lhs_sublane_size", lambda *a: 16)
    seen = []
    stream = functools.partial(S.gmm_decode_stream_mlp, interpret=True)

    def run(*a, **k):
        seen.append(k.get("zero_tail"))
        if drop_zero_tail:
            k["zero_tail"] = False
        out = stream(*a, **k)
        if bad_mask:  # the fault: a mask that keeps every row
            out = (out[0], jnp.ones_like(out[1]))
        return out

    monkeypatch.setattr(S, "gmm_decode_stream_mlp", run)
    num_tokens, topk, ep = 24, 4, 8
    w1, w2, s1, s2 = _weights()
    rng = np.random.default_rng(7)
    ids = np.stack([rng.choice(G * ep, topk, replace=False) for _ in range(num_tokens)])
    w = rng.uniform(0.05, 0.5, (num_tokens, topk)).astype(np.float32)
    hidden = jax.random.uniform(
        jax.random.key(6), (num_tokens, K), jnp.float32, -1, 1
    ).astype(jnp.bfloat16)
    out = M.fused_moe_func(
        hidden, w1, w2, s1, s2, None, None,
        jnp.asarray(w).astype(jnp.bfloat16), jnp.asarray(ids, jnp.int32),
        experts_start=jnp.asarray(G, jnp.int32), topk=topk,
        activation="swigluoai", use_ep=True, use_sparse_core=True,
        onehot_moe_permute_threshold=2048,
    )
    assert seen == [zero_tail], seen
    return np.asarray(out.astype(jnp.float32))


def test_fused_moe_func_zero_tail_same_values(monkeypatch):
    """TPU_MOE_DECODE_STREAM_ZERO_TAIL drops the combine's row mask; the
    kernel's zeroed tail gives the same bits. A kernel that leaves the tail
    unwritten (interpret mode: NaN) would spread NaN through the combine."""
    base = _zero_tail_moe(monkeypatch, False)
    got = _zero_tail_moe(monkeypatch, True)
    assert np.isfinite(base).all()
    assert np.array_equal(got, base)
    bad = _zero_tail_moe(monkeypatch, True, drop_zero_tail=True)
    assert not np.array_equal(bad, base)


def test_fused_moe_func_row_mask_same_values(monkeypatch):
    """TPU_MOE_DECODE_STREAM_ROW_MASK: the kernel's mask gives the same bits
    as the XLA iota mask; a mask that keeps the unwritten rows does not."""
    base = _zero_tail_moe(monkeypatch, False)
    got = _zero_tail_moe(monkeypatch, False, row_mask=True)
    assert np.array_equal(got, base)
    bad = _zero_tail_moe(monkeypatch, False, row_mask=True, bad_mask=True)
    assert not np.array_equal(bad, base)


def _weights_g(g):
    keys = jax.random.split(jax.random.key(3), 4)
    w1 = (jax.random.normal(keys[0], (g, K, 2 * F)) * 2).astype(jnp.float4_e2m1fn)
    w2 = (jax.random.normal(keys[1], (g, F, K)) * 2).astype(jnp.float4_e2m1fn)
    s1 = jax.random.uniform(keys[2], (g, K // 128, 1, 2 * F), jnp.float32, 0.01, 0.03)
    s2 = jax.random.uniform(keys[3], (g, F // 128, 1, K), jnp.float32, 0.01, 0.03)
    return w1, w2, s1, s2


@pytest.mark.parametrize("num_tokens", [48, 96])
@pytest.mark.parametrize("local_slots", [G, G + 3])
def test_fused_moe_func_fold_any_t_row_mask_bitwise(monkeypatch, num_tokens, local_slots):
    """c32 served set: TPU_MOE_DECODE_STREAM_ROW_MASK=1 on the unfolded path and
    redundant-expert slots (rx2 + replica moves give each rank extra local
    slots; local_slots=G+3 stands in for that). FOLD_ANY_T takes the folded
    kernel at T48/T96 with the same bits as the row-masked unfolded path, and
    its capped fallback (which runs the row-masked kernel) also matches."""
    import functools

    from vllm_torchtpu.kernels.megablox import gmm_v2
    from vllm_torchtpu.layers.core import fused_moe_gmm as M

    monkeypatch.setenv("TPU_GMM_V2_DECODE_STREAM", f"{CHUNK}:3@2048")
    monkeypatch.setenv("TPU_MOE_DECODE_STREAM_ZERO_TAIL", "0")
    monkeypatch.setattr(S, "eligible", lambda *a: None)
    folds, masks = [], []
    fold = functools.partial(S.gmm_decode_stream_fold, interpret=True)
    monkeypatch.setattr(
        S, "gmm_decode_stream_fold", lambda *a, **k: folds.append(1) or fold(*a, **k)
    )
    mlp = functools.partial(S.gmm_decode_stream_mlp, interpret=True)
    monkeypatch.setattr(
        S, "gmm_decode_stream_mlp",
        lambda *a, **k: masks.append(bool(k.get("row_mask"))) or mlp(*a, **k),
    )
    monkeypatch.setattr(gmm_v2, "_get_lhs_sublane_size", lambda d, m: min(16, m))
    topk, ep = 4, 2
    w1, w2, s1, s2 = _weights_g(local_slots)
    rng = np.random.default_rng(num_tokens + local_slots)
    ids = np.stack(
        [rng.choice(local_slots * ep, topk, replace=False) for _ in range(num_tokens)]
    )
    w = rng.uniform(0.05, 0.5, (num_tokens, topk)).astype(np.float32)
    hidden = jax.random.uniform(
        jax.random.key(num_tokens), (num_tokens, K), jnp.float32, -1, 1
    ).astype(jnp.bfloat16)

    def run():
        jax.clear_caches()
        folds.clear()
        masks.clear()
        return np.asarray(
            M.fused_moe_func(
                hidden, w1, w2, s1, s2, None, None,
                jnp.asarray(w).astype(jnp.bfloat16), jnp.asarray(ids, jnp.int32),
                experts_start=jnp.asarray(local_slots, jnp.int32), topk=topk,
                activation="swigluoai", use_ep=True, use_sparse_core=True,
                onehot_moe_permute_threshold=2048,
            ).astype(jnp.float32)
        )

    monkeypatch.setenv("TPU_MOE_DECODE_STREAM_ROW_MASK", "0")
    plain = run()
    monkeypatch.setenv("TPU_MOE_DECODE_STREAM_ROW_MASK", "1")
    ref = run()  # served c32 v1c path: row-masked streamed kernel, no fold
    assert not folds and masks == [True], (folds, masks)
    np.testing.assert_array_equal(ref, plain)
    monkeypatch.setenv("TPU_MOE_DECODE_STREAM_FOLD_COMBINE", "512")
    monkeypatch.setenv("TPU_MOE_DECODE_STREAM_FOLD_MAX_TOKENS", "512")
    monkeypatch.setenv("TPU_MOE_DECODE_STREAM_FOLD_ANY_T", "1")
    monkeypatch.setenv("TPU_MOE_DECODE_STREAM_FOLD_MIN_TOKENS", "48")
    out = run()
    assert folds and not masks, (folds, masks)
    np.testing.assert_array_equal(out, ref)
    # Capped (128 rows < valid rows): the cond's unfolded branch keeps ROW_MASK.
    monkeypatch.setenv("TPU_MOE_DECODE_STREAM_FOLD_COMBINE", "128")
    monkeypatch.setenv("TPU_MOE_DECODE_STREAM_FOLD_ANY_T_COND_MIN_TOKENS", "0")
    out = run()
    assert folds and masks == [True], (folds, masks)
    np.testing.assert_array_equal(out, ref)


def test_fold_plan_skip_bounded_cond(monkeypatch):
    """TPU_MOE_DECODE_STREAM_FOLD_SKIP_BOUNDED_COND: capped (cond) buckets over
    the bounded kernels keep the unfolded path, whole-tile ones included;
    buckets whose rows all fit and capped buckets over the dense path fold."""
    from vllm_torchtpu.layers.core import fused_moe_gmm as M

    monkeypatch.setenv("TPU_MOE_DECODE_STREAM_FOLD_COMBINE", "512")
    monkeypatch.setenv("TPU_MOE_DECODE_STREAM_FOLD_MAX_TOKENS", "512")
    monkeypatch.setenv("TPU_MOE_DECODE_STREAM_FOLD_ANY_T", "1")
    monkeypatch.setenv("TPU_GMM_V2_DECODE_STREAM", "1536:3@2048")
    monkeypatch.setattr(M, "_use_bounded_onehot", lambda t, *a: t <= 256)
    monkeypatch.setattr(S, "eligible", lambda *a: None)
    fp4, k, f, g = jnp.float4_e2m1fn, 6144, 3072, 18
    w1 = jax.ShapeDtypeStruct((g, k, 2 * f), fp4)
    w2 = jax.ShapeDtypeStruct((g, f, k), fp4)
    s1 = jax.ShapeDtypeStruct((g, k // 128, 1, 2 * f), jnp.float32)
    s2 = jax.ShapeDtypeStruct((g, f // 128, 1, k), jnp.float32)

    def plan(t):
        return M._stream_fold_plan(
            jax.ShapeDtypeStruct((t, k), jnp.bfloat16), w1, w2, s1, s2,
            jax.ShapeDtypeStruct((t, 4), jnp.bfloat16), topk=4,
            activation="swigluoai", rhs_quant_dtype=None, padded_hidden_size=k,
            onehot_moe_permute_threshold=2048, tc_shared=False,
        )

    cells = (48, 64, 96, 128, 256, 288, 384, 512)
    off = {t: plan(t) for t in cells}
    assert off[256] == (1536, 3, 512)  # whole-tile, capped: cond over bounded
    monkeypatch.setenv("TPU_MOE_DECODE_STREAM_FOLD_SKIP_BOUNDED_COND", "1")
    on = {t: plan(t) for t in cells}
    assert on[256] is None
    for t in cells:
        if t != 256:
            assert on[t] == off[t], (t, on[t], off[t])
    assert on[96] == (1536, 3, 384) and on[128] == (1536, 3, 512)
    assert on[384] == (1536, 3, 512)  # capped over the dense path still folds
