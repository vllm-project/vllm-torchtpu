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


def _routing(num_tokens, topk, seed, local_share, hot=None, lo=0):
    """EP routing of one rank: local expert ids in [lo, G) or -1, the
    expert-sorted routed row of each (token, k), group sizes, valid rows."""
    rng = np.random.default_rng(seed)
    ids = np.full((num_tokens, topk), -1, np.int32)
    for t in range(num_tokens):
        for k in range(topk):
            if rng.random() < local_share:
                ids[t, k] = hot if hot is not None else rng.integers(lo, G)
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
        x,
        w1,
        w2,
        jnp.asarray(gs),
        s1,
        s2,
        jnp.zeros((1,), jnp.int32),
        fuse_act="swigluoai",
        out_dtype=jnp.bfloat16,
        chunk_rows=CHUNK,
        slots=slots,
        max_group_size=num_tokens,
        interpret=True,
    )
    rows = jnp.where(jnp.arange(rows.shape[0])[:, None] < valid, rows, 0)
    comb = np.zeros((num_tokens, rows.shape[0]), np.float32)
    for t in range(num_tokens):
        for k in range(topk):
            comb[t, revert[t * topk + k]] += float(w[t, k])
    out = jnp.dot(
        jnp.asarray(comb).astype(jnp.bfloat16),
        rows,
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
        (128, 4, 0.2, 3, 512, 2, None),  # a hot expert's ~100 rows: two 64-row tiles
        (384, 4, 0.12, 3, 256, None, 300),  # 3 token blocks, cap < routed rows
        (192, 4, 0.12, 3, 512, None, 150),  # T % 128 != 0: a 64-token last block
        (288, 4, 0.1, 3, 256, 3, None),  # 32-token last block, a hot expert
        (480, 4, 0.06, 2, 256, None, 470),  # 96-token last block
        (448, 4, 0.08, 3, 512, 1, None),  # 64-token last block, a hot expert
        (16, 4, 0.3, 3, 128, None, 9),  # 64 routed rows in one 128-row block
        (48, 4, 0.4, 3, 256, 1, None),  # 192 routed rows rounded up to 256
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
        hidden,
        jnp.asarray(revert),
        jnp.asarray(w),
        jnp.asarray([valid], jnp.int32),
        w1,
        w2,
        jnp.asarray(gs),
        s1,
        s2,
        jnp.zeros((1,), jnp.int32),
        fuse_act="swigluoai",
        chunk_rows=CHUNK,
        slots=slots,
        rcap=rcap,
        interpret=True,
        overlap=overlap,
    )
    out = np.asarray(out.astype(jnp.float32))
    if nan_row is not None:
        # The NaN element is zeroed before the permute, as the bounded permute does.
        assert np.isfinite(out).all()
    np.testing.assert_array_equal(out, ref)
    if share == 0:
        assert not out.any()


@pytest.mark.parametrize(
    "num_tokens,rcap,lo",
    [
        (128, 512, 3),  # groups 0-2 empty: the chunk issued ahead is group 3's
        (128, 128, 4),  # the same, over windows of 128 rows
        (32, 128, G - 1),  # only the last group is hit
    ],
)
@pytest.mark.parametrize("overlap", ["", "comb+hid+mask"])
def test_fold_first_hit_group_past_zero(num_tokens, rcap, lo, overlap):
    wts = _weights()
    revert, gs, valid, w, order = _routing(num_tokens, 4, 11, 0.5, lo=lo)
    assert gs[:lo].sum() == 0 and gs[lo] > 0
    hidden = jax.random.uniform(
        jax.random.key(5), (num_tokens, K), jnp.float32, -1, 1
    ).astype(jnp.bfloat16)
    ref = _unfolded(hidden, revert, w, gs, valid, order, wts, 3)
    w1, w2, s1, s2 = wts
    out = S.gmm_decode_stream_fold(
        hidden,
        jnp.asarray(revert),
        jnp.asarray(w),
        jnp.asarray([valid], jnp.int32),
        w1,
        w2,
        jnp.asarray(gs),
        s1,
        s2,
        jnp.zeros((1,), jnp.int32),
        fuse_act="swigluoai",
        chunk_rows=CHUNK,
        slots=3,
        rcap=rcap,
        interpret=True,
        overlap=overlap,
    )
    out = np.asarray(out.astype(jnp.float32))
    if valid <= rcap:
        np.testing.assert_array_equal(out, ref)
        return
    # Windowed: rounded once per window (test_fold_windows_past_rcap).
    np.testing.assert_allclose(out, ref, rtol=0, atol=2e-2 * np.abs(ref).max())
    local = np.asarray(w, np.float32) != 0
    first = np.all(~local | (revert.reshape(num_tokens, 4) < rcap), axis=1)
    assert first.any()
    np.testing.assert_array_equal(out[first], ref[first])


@pytest.mark.parametrize(
    "num_tokens,topk,share,slots,rcap,hot",
    [
        (128, 4, 0.6, 3, 128, None),  # ~307 valid rows: 3 windows
        (192, 4, 0.9, 2, 256, None),  # ~690 of 768 rows: 3 windows, a short last one
        (256, 4, 0.3, 3, 128, 2),  # a hot expert's 256 rows split over windows
        (384, 4, 0.3, 3, 256, None),  # every hidden row staged, again per window
    ],
)
@pytest.mark.parametrize("overlap", ["", "comb+hid+mask"])
def test_fold_windows_past_rcap(num_tokens, topk, share, slots, rcap, hot, overlap):
    """More valid rows than the routed buffer holds: the kernel runs the rest
    in further rcap-row windows. Values agree with the three steps run apart
    up to the extra bf16 rounding of each later window's sum (and the bf16 /
    fp8 feed of an expert tile split at a window edge)."""
    wts = _weights()
    revert, gs, valid, w, order = _routing(num_tokens, topk, 11, share, hot)
    assert valid > rcap
    hidden = jax.random.uniform(
        jax.random.key(5), (num_tokens, K), jnp.float32, -1, 1
    ).astype(jnp.bfloat16)
    ref = _unfolded(hidden, revert, w, gs, valid, order, wts, slots)
    w1, w2, s1, s2 = wts
    out = S.gmm_decode_stream_fold(
        hidden,
        jnp.asarray(revert),
        jnp.asarray(w),
        jnp.asarray([valid], jnp.int32),
        w1,
        w2,
        jnp.asarray(gs),
        s1,
        s2,
        jnp.zeros((1,), jnp.int32),
        fuse_act="swigluoai",
        chunk_rows=CHUNK,
        slots=slots,
        rcap=rcap,
        interpret=True,
        overlap=overlap,
    )
    out = np.asarray(out.astype(jnp.float32))
    scale = np.abs(ref).max()
    assert scale > 0
    np.testing.assert_allclose(out, ref, rtol=0, atol=2e-2 * scale)
    # Tokens with every local route in the first window are untouched by the
    # later ones: bit for bit.
    local = np.asarray(w, np.float32) != 0
    first = np.all(~local | (revert.reshape(num_tokens, topk) < rcap), axis=1)
    assert first.any()
    np.testing.assert_array_equal(out[first], ref[first])


def test_fold_rcap():
    # All routed rows when they fit, else a power-of-two cap of 128 rows.
    assert S.fold_rcap(128, 4, K, F, K, CHUNK, 3) == 512
    assert S.fold_rcap(128, 4, K, F, K, CHUNK, 3, max_rcap=256) == 256
    assert S.fold_rcap(96, 4, K, F, K, CHUNK, 3) == 384  # any T in 16-row tiles
    assert S.fold_rcap(24, 4, K, F, K, CHUNK, 3) is None  # T % 16
    # T * topk off 128-row blocks: only with pad_rows (the route-plan fold)
    assert S.fold_rcap(48, 4, K, F, K, CHUNK, 3) is None
    assert S.fold_rcap(48, 4, K, F, K, CHUNK, 3, pad_rows=True) == 256
    # Served shape (MiniMax M3 EP8 decode, T=256): fits with 3 and 4 slots.
    r3 = S.fold_rcap(256, 4, 6144, 3072, 6144, 1536, 3)
    r4 = S.fold_rcap(256, 4, 6144, 3072, 6144, 1536, 4)
    assert r3 is not None and r4 is not None and r4 <= r3


@pytest.mark.parametrize("num_tokens", [128, 192])
def test_fused_moe_func_fold_wiring(monkeypatch, num_tokens):
    """fused_moe_func with TPU_MOE_DECODE_STREAM_FOLD_COMBINE on an EP one-hot
    step routes through the folded kernel (CPU: interpret, TPU-only gates
    patched) and returns each token's weighted local expert outputs. T=192
    (off whole 128-token tiles) folds through moe_route_plan.fold_plan."""
    import functools

    from vllm_torchtpu.kernels.megablox import moe_route_plan as mrp
    from vllm_torchtpu.layers.core import fused_moe_gmm as M

    monkeypatch.setenv("TPU_MOE_DECODE_STREAM_FOLD_COMBINE", "1")
    monkeypatch.setenv("TPU_GMM_V2_DECODE_STREAM", f"{CHUNK}:3@2048")
    monkeypatch.setattr(M, "_use_bounded_onehot", lambda *a: True)
    monkeypatch.setattr(S, "eligible", lambda *a: None)
    interpret = jax.default_backend() != "tpu"
    if num_tokens % 128:
        monkeypatch.setattr(M, "_ROUTE_PLAN_KERNEL", True)
        plan = functools.partial(mrp.fold_plan, interpret=interpret)
        monkeypatch.setattr(mrp, "fold_plan", plan)
    M.fused_moe_func.clear_cache()  # the flags are read at trace time
    calls = []
    fold = functools.partial(S.gmm_decode_stream_fold, interpret=interpret)
    monkeypatch.setattr(
        S, "gmm_decode_stream_fold", lambda *a, **k: calls.append(1) or fold(*a, **k)
    )
    topk, ep = 4, 4
    w1, w2, s1, s2 = _weights()
    rng = np.random.default_rng(5)
    ids = np.stack([rng.choice(G * ep, topk, replace=False) for _ in range(num_tokens)])
    w = rng.uniform(0.05, 0.5, (num_tokens, topk)).astype(np.float32)
    hidden = jax.random.uniform(
        jax.random.key(4), (num_tokens, K), jnp.float32, -1, 1
    ).astype(jnp.bfloat16)
    start = G  # this rank owns global experts [G, 2G)
    out = M.fused_moe_func(
        hidden,
        w1,
        w2,
        s1,
        s2,
        None,
        None,
        jnp.asarray(w).astype(jnp.bfloat16),
        jnp.asarray(ids, jnp.int32),
        experts_start=jnp.asarray(start, jnp.int32),
        topk=topk,
        activation="swigluoai",
        use_ep=True,
        use_sparse_core=True,
        onehot_moe_permute_threshold=2048,
    )
    assert calls, "the folded kernel did not run"
    # Dequantized reference per (token, local route).
    from vllm_torchtpu.kernels.megablox.gmm_v2 import gate_up_act

    h = np.asarray(hidden.astype(jnp.float32))
    w1f = np.asarray(w1.astype(jnp.float32)) * np.repeat(
        np.asarray(s1)[:, :, 0], 128, 1
    )
    w2f = np.asarray(w2.astype(jnp.float32)) * np.repeat(
        np.asarray(s2)[:, :, 0], 128, 1
    )
    wb = np.asarray(jnp.asarray(w).astype(jnp.bfloat16).astype(jnp.float32))
    ref = np.zeros((num_tokens, K), np.float32)
    for t in range(num_tokens):
        for k in range(topk):
            e = ids[t, k] - start
            if 0 <= e < G:
                a = h[t : t + 1] @ w1f[e]
                y = gate_up_act(
                    jnp.asarray(a[:, :F]), jnp.asarray(a[:, F:]), "swigluoai"
                )
                y = np.asarray(y.astype(jnp.bfloat16).astype(jnp.float32)) @ w2f[e]
                ref[t] += wb[t, k] * y[0]
    out = np.asarray(out.astype(jnp.float32))
    assert np.abs(out - ref).max() <= 2e-2 * np.abs(ref).max()


@pytest.mark.parametrize("skip_padded", [True, False])
@pytest.mark.parametrize("fold_spec,ep", [("1", 4), ("128", 4), ("128", 2)])
def test_fused_moe_func_route_plan_fold_bitwise(
    monkeypatch, skip_padded, fold_spec, ep
):
    """TPU_MOE_ROUTE_PLAN_KERNEL with the fold: moe_route_plan.fold_plan's
    metadata gives the folded kernel's output bit for bit, with padded
    (zero-weight) tokens and other ranks' routes. Under a 128-row VMEM cap,
    a quarter of the routes local (~96 valid rows of 512) fit one window and
    half of them (~192) take two."""
    import functools

    from vllm_torchtpu.kernels.megablox import moe_route_plan as mrp
    from vllm_torchtpu.layers.core import fused_moe_gmm as M

    monkeypatch.setenv("TPU_MOE_DECODE_STREAM_FOLD_COMBINE", fold_spec)
    monkeypatch.setenv("TPU_GMM_V2_DECODE_STREAM", f"{CHUNK}:3@2048")
    monkeypatch.setattr(M, "_use_bounded_onehot", lambda *a: True)
    monkeypatch.setattr(S, "eligible", lambda *a: None)
    interpret = jax.default_backend() != "tpu"
    monkeypatch.setattr(
        S,
        "gmm_decode_stream_fold",
        functools.partial(S.gmm_decode_stream_fold, interpret=interpret),
    )
    plans = []
    plan = functools.partial(mrp.fold_plan, interpret=interpret)
    monkeypatch.setattr(
        mrp, "fold_plan", lambda *a, **k: plans.append(1) or plan(*a, **k)
    )
    num_tokens, topk = 128, 4
    w1, w2, s1, s2 = _weights()
    rng = np.random.default_rng(7)
    ids = np.stack([rng.choice(G * ep, topk, replace=False) for _ in range(num_tokens)])
    w = rng.uniform(0.05, 0.5, (num_tokens, topk)).astype(np.float32)
    w[-num_tokens // 4 :] = 0  # padded tokens
    hidden = jax.random.uniform(
        jax.random.key(6), (num_tokens, K), jnp.float32, -1, 1
    ).astype(jnp.bfloat16)

    def run(route_plan):
        monkeypatch.setattr(M, "_ROUTE_PLAN_KERNEL", route_plan)
        M.fused_moe_func.clear_cache()  # the flag is read at trace time
        return M.fused_moe_func(
            hidden,
            w1,
            w2,
            s1,
            s2,
            None,
            None,
            jnp.asarray(w).astype(jnp.bfloat16),
            jnp.asarray(ids, jnp.int32),
            experts_start=jnp.asarray(G, jnp.int32),
            topk=topk,
            activation="swigluoai",
            use_ep=True,
            use_sparse_core=True,
            onehot_moe_permute_threshold=2048,
            skip_padded_tokens=skip_padded,
        )

    want = np.asarray(run(False).astype(jnp.float32))
    assert not plans
    got = np.asarray(run(True).astype(jnp.float32))
    assert plans, "fold_plan did not run"
    np.testing.assert_array_equal(got, want)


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

    def plan(t, route_plan_fold=False):
        return M._stream_fold_plan(
            jax.ShapeDtypeStruct((t, k), jnp.bfloat16),
            w1,
            w2,
            s1,
            s2,
            jax.ShapeDtypeStruct((t, 4), jnp.bfloat16),
            topk=4,
            activation="swigluoai",
            rhs_quant_dtype=None,
            padded_hidden_size=k,
            onehot_moe_permute_threshold=2048,
            tc_shared=False,
            route_plan_fold=route_plan_fold,
        )

    assert plan(128) == (1536, 3, 512)
    assert plan(192) == (1536, 3, 768)  # T % 128 != 0 buckets fold too
    assert plan(256) == (1536, 3, 1024)
    assert plan(384) is None and plan(512) is None
    assert plan(96) is None and plan(64) is None  # below _FOLD_MIN_TOKENS
    # Small buckets fold through the route plan up to the knob (default 96),
    # routed rows rounded up to 128-row blocks.
    assert plan(96, route_plan_fold=True) == (1536, 3, 384)
    monkeypatch.setenv("TPU_MOE_DECODE_STREAM_FOLD_SMALL_MAX_TOKENS", "0")
    assert plan(32, route_plan_fold=True) is None
    monkeypatch.setenv("TPU_MOE_DECODE_STREAM_FOLD_SMALL_MAX_TOKENS", "48")
    assert plan(16, route_plan_fold=True) == (1536, 3, 128)
    assert plan(32, route_plan_fold=True) == (1536, 3, 128)
    assert plan(48, route_plan_fold=True) == (1536, 3, 256)
    assert plan(64, route_plan_fold=True) is None and plan(48) is None
    assert plan(128, route_plan_fold=True) == (1536, 3, 512)
    monkeypatch.delenv("TPU_MOE_DECODE_STREAM_FOLD_SMALL_MAX_TOKENS")
    # Opt-in larger buckets keep a 512-row cap (further windows above it);
    # the default buckets are unchanged.
    monkeypatch.setenv("TPU_MOE_DECODE_STREAM_FOLD_MAX_TOKENS", "512")
    assert plan(128) == (1536, 3, 512)
    assert plan(256) == (1536, 3, 1024)
    assert plan(384) == (1536, 3, 512) and plan(512) == (1536, 3, 512)
    assert plan(288) == (1536, 3, 512) and plan(352) == (1536, 3, 512)
    assert plan(448) == (1536, 3, 512) and plan(480) == (1536, 3, 512)
    assert plan(640) is None
    monkeypatch.setenv("TPU_MOE_DECODE_STREAM_FOLD_LARGE_RCAP", "256")
    assert plan(384) == (1536, 3, 256) and plan(256) == (1536, 3, 1024)
    monkeypatch.setenv("TPU_MOE_DECODE_STREAM_FOLD_MAX_TOKENS", "384")
    assert plan(384) == (1536, 3, 256) and plan(512) is None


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


def _half_units(w1, w2, s1, s2, chunk):
    """Each expert as two units of half its intermediate columns, gate_up in
    `merge_gate_up`'s layout (layers/adapter/moe_half_experts.py)."""
    g, f = w2.shape[0], w2.shape[1]
    h = f // 2

    def split13(x):  # [G, ., 2F] [gate | up] -> [2G, ., F]
        gate, up = x[..., :f], x[..., f:]
        a = jnp.concatenate([gate[..., :h], up[..., :h]], -1)
        b = jnp.concatenate([gate[..., h:], up[..., h:]], -1)
        return jnp.stack([a, b], 1).reshape(2 * g, *x.shape[1:-1], f)

    def split2(x):  # [G, F(/128), ...] -> [2G, F / 2, ...]
        return x.reshape(2 * g, x.shape[1] // 2, *x.shape[2:])

    w1u, s1u = split13(w1), split13(s1)
    return (
        S.merge_gate_up(w1u, chunk),
        split2(w2),
        S.merge_gate_up(s1u, chunk // 128),
        split2(s2),
    )


@pytest.mark.parametrize("num_tokens", [32, 160])
def test_fold_half_units_match_whole(num_tokens):
    """Half units (2F = K1 / 2, merged gate_up) give the whole experts' result
    up to one more bf16 rounding of each half's output rows."""
    k, f, g, chunk = 2048, 1024, 4, 256
    keys = jax.random.split(jax.random.key(1), 4)
    w1 = (jax.random.normal(keys[0], (g, k, 2 * f)) * 2).astype(jnp.float4_e2m1fn)
    w2 = (jax.random.normal(keys[1], (g, f, k)) * 2).astype(jnp.float4_e2m1fn)
    s1 = jax.random.uniform(keys[2], (g, k // 128, 1, 2 * f), jnp.float32, 0.01, 0.03)
    s2 = jax.random.uniform(keys[3], (g, f // 128, 1, k), jnp.float32, 0.01, 0.03)
    rng = np.random.default_rng(0)
    topk = 2
    ids = np.full((num_tokens, topk), -1, np.int32)
    for t in range(num_tokens):
        e = rng.permutation(g)[:topk]
        ids[t] = np.where(rng.random(topk) < 0.7, e, -1)
    w = np.where(ids >= 0, rng.uniform(0.05, 0.5, ids.shape), 0).astype(jnp.bfloat16)
    hidden = jax.random.uniform(
        jax.random.key(3), (num_tokens, k), jnp.float32, -1, 1
    ).astype(jnp.bfloat16)

    def run(ids, w, w1, w2, s1, s2, rcap=None):
        groups = w1.shape[0]
        keys = np.where(ids >= 0, ids, groups).reshape(-1)
        order = np.argsort(keys, kind="stable")
        rev = np.empty_like(order)
        rev[order] = np.arange(order.size)
        gs = np.bincount(keys, minlength=groups + 1)[:groups].astype(np.int32)
        out = S.gmm_decode_stream_fold(
            hidden,
            jnp.asarray(rev.astype(np.int32)),
            jnp.asarray(w),
            jnp.asarray([int(gs.sum())], jnp.int32),
            w1,
            w2,
            jnp.asarray(gs),
            s1,
            s2,
            jnp.zeros((1,), jnp.int32),
            fuse_act="swigluoai",
            chunk_rows=chunk,
            slots=3,
            rcap=rcap or -(-ids.size // 128) * 128,
            interpret=True,
        )
        return np.asarray(out.astype(jnp.float32))

    ref = run(ids, w, w1, w2, s1, s2)
    units = np.stack(
        [np.where(ids >= 0, 2 * ids, -1), np.where(ids >= 0, 2 * ids + 1, -1)], -1
    )
    out = run(
        units.reshape(num_tokens, 2 * topk),
        np.repeat(np.asarray(w), 2, 1),
        *_half_units(w1, w2, s1, s2, chunk),
    )
    assert np.isfinite(out).all()
    np.testing.assert_allclose(out, ref, atol=1e-2 * np.abs(ref).max())
    # The picks-sized buffer (fold_rcap's sub=2): the unit routes past it run in
    # further windows (each window rounds its combine to bf16 once more).
    rcap = S.fold_rcap(
        num_tokens, 2 * topk, k, f // 2, k, chunk, 3, pad_rows=True, sub=2
    )
    assert rcap == -(-num_tokens * topk // 128) * 128
    windows = run(
        units.reshape(num_tokens, 2 * topk),
        np.repeat(np.asarray(w), 2, 1),
        *_half_units(w1, w2, s1, s2, chunk),
        rcap=rcap,
    )
    np.testing.assert_allclose(windows, ref, atol=1e-2 * np.abs(ref).max())
