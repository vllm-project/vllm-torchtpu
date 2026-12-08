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


@pytest.mark.parametrize(
    "num_tokens,share,rcap,nan_row",
    [
        (96, 0.2, 384, 7),  # one token block shorter than the stage (mcap 112)
        (48, 0.3, 256, None),  # routed rows rounded up to a 128-row block
        (32, 0.2, 128, None),
        (160, 0.15, 640, 150),  # a full token block (128) and a 32-token one
    ],
)
def test_fold_sublane_tokens_match_unfolded(num_tokens, share, rcap, nan_row):
    """TPU_MOE_DECODE_STREAM_FOLD_SUBLANE: token counts that are multiples of
    16 but not of 128 (and not of the entry cap) give the unfolded values,
    with the row table as moe_route_plan.fold_plan pads it (whole lanes, -1)."""
    topk = 4
    wts = _weights()
    revert, gs, valid, w, order = _routing(num_tokens, topk, 11, share)
    hidden = jax.random.uniform(
        jax.random.key(5), (num_tokens, K), jnp.float32, -1, 1
    ).astype(jnp.bfloat16)
    if nan_row is not None:
        hidden = hidden.at[nan_row, 3].set(jnp.nan)
    ref = _unfolded(hidden, revert, w, gs, valid, order, wts, 3)
    lanes = -(-num_tokens // 128) * 128
    rev_t = np.full((topk, lanes), -1, np.int32)
    rev_t[:, :num_tokens] = revert.reshape(num_tokens, topk).T
    assert S.fold_rcap(num_tokens, topk, K, F, K, CHUNK, 3, sublane=True) == rcap
    w1, w2, s1, s2 = wts
    for rt in (jnp.asarray(rev_t), jnp.asarray(revert)):  # padded, and flat
        out = S.gmm_decode_stream_fold(
            hidden, rt, jnp.asarray(w), jnp.asarray([valid], jnp.int32),
            w1, w2, jnp.asarray(gs), s1, s2, jnp.zeros((1,), jnp.int32),
            fuse_act="swigluoai", chunk_rows=CHUNK, slots=3, rcap=rcap,
            interpret=True,
        )
        np.testing.assert_array_equal(np.asarray(out.astype(jnp.float32)), ref)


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


@pytest.mark.parametrize("skip_padded", [True, False])
@pytest.mark.parametrize("fold_spec,ep", [("1", 4), ("128", 4), ("128", 2)])
def test_fused_moe_func_route_plan_fold_bitwise(
    monkeypatch, skip_padded, fold_spec, ep
):
    """TPU_MOE_ROUTE_PLAN_KERNEL with the fold: moe_route_plan.fold_plan's
    metadata gives the folded kernel's output bit for bit, with padded
    (zero-weight) tokens and other ranks' routes. Under a 128-row VMEM cap,
    a quarter of the routes local (~96 valid rows of 512) take the folded
    branch and half of them (~192) the unfolded one."""
    import functools

    from vllm_torchtpu.kernels.megablox import moe_route_plan as mrp
    from vllm_torchtpu.layers.core import fused_moe_gmm as M

    monkeypatch.setenv("TPU_MOE_DECODE_STREAM_FOLD_COMBINE", fold_spec)
    monkeypatch.setenv("TPU_GMM_V2_DECODE_STREAM", f"{CHUNK}:3@2048")
    monkeypatch.setattr(M, "_use_bounded_onehot", lambda *a: True)
    monkeypatch.setattr(S, "eligible", lambda *a: None)
    interpret = jax.default_backend() != "tpu"
    monkeypatch.setattr(
        S, "gmm_decode_stream_fold",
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
            hidden, w1, w2, s1, s2, None, None,
            jnp.asarray(w).astype(jnp.bfloat16), jnp.asarray(ids, jnp.int32),
            experts_start=jnp.asarray(G, jnp.int32), topk=topk,
            activation="swigluoai", use_ep=True, use_sparse_core=True,
            onehot_moe_permute_threshold=2048, skip_padded_tokens=skip_padded,
        )

    want = np.asarray(run(False).astype(jnp.float32))
    assert not plans
    got = np.asarray(run(True).astype(jnp.float32))
    assert plans, "fold_plan did not run"
    np.testing.assert_array_equal(got, want)


@pytest.mark.parametrize("num_tokens,listed", [(192, (192,)), (192, (96, 192)), (96, (192,))])
def test_fused_moe_func_fold_ragged_list(monkeypatch, num_tokens, listed):
    """TPU_MOE_DECODE_STREAM_FOLD_RAGGED: the listed sublane-tiled buckets
    take the route-plan fold (same values as the route plan's one-hot path)
    with no FOLD_SUBLANE bound; unlisted ones stay unfolded."""
    import functools

    from vllm_torchtpu.kernels.megablox import moe_route_plan as mrp
    from vllm_torchtpu.layers.core import fused_moe_gmm as M

    monkeypatch.setenv("TPU_MOE_DECODE_STREAM_FOLD_COMBINE", "768")
    monkeypatch.setenv("TPU_GMM_V2_DECODE_STREAM", f"{CHUNK}:3@2048")
    monkeypatch.setattr(S, "eligible", lambda *a: None)
    monkeypatch.setattr(M, "_ROUTE_PLAN_KERNEL", True)
    monkeypatch.setattr(M, "_FOLD_SUBLANE", 0)
    interpret = jax.default_backend() != "tpu"
    folds = []
    fold = functools.partial(S.gmm_decode_stream_fold, interpret=interpret)
    monkeypatch.setattr(
        S, "gmm_decode_stream_fold", lambda *a, **k: folds.append(1) or fold(*a, **k)
    )
    monkeypatch.setattr(
        S, "gmm_decode_stream_mlp",
        functools.partial(S.gmm_decode_stream_mlp, interpret=interpret),
    )
    for name in ("fold_plan", "route_plan"):
        monkeypatch.setattr(
            mrp, name, functools.partial(getattr(mrp, name), interpret=interpret)
        )
    topk, ep = 4, 4
    w1, w2, s1, s2 = _weights()
    rng = np.random.default_rng(10)
    ids = np.stack([rng.choice(G * ep, topk, replace=False) for _ in range(num_tokens)])
    w = rng.uniform(0.05, 0.5, (num_tokens, topk)).astype(np.float32)
    w[-num_tokens // 4 :] = 0  # padded tokens
    hidden = jax.random.uniform(
        jax.random.key(11), (num_tokens, K), jnp.float32, -1, 1
    ).astype(jnp.bfloat16)

    def run(ragged):
        monkeypatch.setattr(M, "_FOLD_RAGGED", frozenset(ragged))
        M.fused_moe_func.clear_cache()  # the flags are read at trace time
        return M.fused_moe_func(
            hidden, w1, w2, s1, s2, None, None,
            jnp.asarray(w).astype(jnp.bfloat16), jnp.asarray(ids, jnp.int32),
            experts_start=jnp.asarray(G, jnp.int32), topk=topk,
            activation="swigluoai", use_ep=True, use_sparse_core=True,
            onehot_moe_permute_threshold=2048, skip_padded_tokens=True,
        )

    want = np.asarray(run(()).astype(jnp.float32))
    assert not folds
    got = np.asarray(run(listed).astype(jnp.float32))
    assert bool(folds) == (num_tokens in listed)
    np.testing.assert_array_equal(got, want)


def test_fold_ragged_env_parse():
    from vllm_torchtpu.layers.core import fused_moe_gmm as M

    assert M._parse_fold_ragged("") == frozenset()
    assert M._parse_fold_ragged(None) == frozenset()
    assert M._parse_fold_ragged("192") == {192}
    assert M._parse_fold_ragged("96/192, 288") == {96, 192, 288}


@pytest.mark.parametrize("num_tokens", [32, 96])
def test_fused_moe_func_fold_sublane_matches_route_plan(monkeypatch, num_tokens):
    """TPU_MOE_DECODE_STREAM_FOLD_SUBLANE: a sublane-tiled bucket that the
    route plan's dense one-hot path serves (permute, grouped MLP, combine over
    every routed slot) gets the same values from the route-plan fold."""
    import functools

    from vllm_torchtpu.kernels.megablox import moe_route_plan as mrp
    from vllm_torchtpu.layers.core import fused_moe_gmm as M

    monkeypatch.setenv("TPU_MOE_DECODE_STREAM_FOLD_COMBINE", "512")
    monkeypatch.setenv("TPU_GMM_V2_DECODE_STREAM", f"{CHUNK}:3@2048")
    monkeypatch.setattr(S, "eligible", lambda *a: None)
    monkeypatch.setattr(M, "_ROUTE_PLAN_KERNEL", True)
    interpret = jax.default_backend() != "tpu"
    folds = []
    fold = functools.partial(S.gmm_decode_stream_fold, interpret=interpret)
    monkeypatch.setattr(
        S, "gmm_decode_stream_fold", lambda *a, **k: folds.append(1) or fold(*a, **k)
    )
    monkeypatch.setattr(
        S, "gmm_decode_stream_mlp",
        functools.partial(S.gmm_decode_stream_mlp, interpret=interpret),
    )
    for name in ("fold_plan", "route_plan"):
        monkeypatch.setattr(
            mrp, name, functools.partial(getattr(mrp, name), interpret=interpret)
        )
    topk, ep = 4, 4
    w1, w2, s1, s2 = _weights()
    rng = np.random.default_rng(9)
    ids = np.stack([rng.choice(G * ep, topk, replace=False) for _ in range(num_tokens)])
    w = rng.uniform(0.05, 0.5, (num_tokens, topk)).astype(np.float32)
    w[-num_tokens // 4 :] = 0  # padded tokens
    hidden = jax.random.uniform(
        jax.random.key(8), (num_tokens, K), jnp.float32, -1, 1
    ).astype(jnp.bfloat16)

    def run(sublane):
        monkeypatch.setattr(M, "_FOLD_SUBLANE", num_tokens if sublane else 0)
        M.fused_moe_func.clear_cache()  # the flags are read at trace time
        return M.fused_moe_func(
            hidden, w1, w2, s1, s2, None, None,
            jnp.asarray(w).astype(jnp.bfloat16), jnp.asarray(ids, jnp.int32),
            experts_start=jnp.asarray(G, jnp.int32), topk=topk,
            activation="swigluoai", use_ep=True, use_sparse_core=True,
            onehot_moe_permute_threshold=2048, skip_padded_tokens=True,
        )

    want = np.asarray(run(False).astype(jnp.float32))
    assert not folds
    got = np.asarray(run(True).astype(jnp.float32))
    assert folds, "the folded kernel did not run"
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
