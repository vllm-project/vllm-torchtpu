"""moe_tp_only.decode_jax (interpret): routing sort + moe_tp_stream + combine == an f32 reference MoE; the small
entry table == moe_tp_stream.entries."""
import numpy as np
import pytest
import jax
import jax.numpy as jnp

from vllm_torchtpu.kernels.experimental.moe_tp_stream import to_wide, entries
from vllm_torchtpu.kernels.megablox import gmm_v2 as G

E, K, FS, N, TOPK = 8, 512, 128, 512, 2
_VALS = (0, .5, 1, 1.5, 2, 3, 4, 6, -.5, -1, -1.5, -2, -3, -4, -6)


def _weights():
    k = jax.random.split(jax.random.PRNGKey(1), 4)
    vals = jnp.array(_VALS, jnp.float32)
    fp4 = lambda s, kk: vals[jax.random.randint(kk, s, 0, 15)].astype(jnp.float4_e2m1fn)
    w1, w2 = fp4((E, K, 2 * FS), k[0]), fp4((E, FS, N), k[1])
    s1 = jax.random.uniform(k[2], (E, K // 128, 1, 2 * FS), jnp.float32, .005, .02)
    s2 = jax.random.uniform(k[3], (E, FS // 128, 1, N), jnp.float32, .005, .02)
    return w1, w2, s1, s2


@pytest.mark.parametrize("t,v3max,fold,pair", [(8, 512, False, False), (16, 512, False, False), (16, 0, False, False),
                                              (8, 512, True, False), (16, 512, True, False), (24, 512, True, False),
                                              (8, 512, True, True), (16, 512, True, True), (24, 512, True, True)])
def test_decode_matches_reference(t, v3max, fold, pair):
    from vllm_torchtpu.layers.adapter.moe_tp_only import decode_jax
    w1, w2, s1, s2 = _weights()
    rng = np.random.default_rng(t)
    ids = np.stack([rng.choice(E, TOPK, replace=False) for _ in range(t)]).astype(np.int32)
    wts = rng.uniform(.1, .9, (t, TOPK)).astype(np.float32)
    x = jax.random.normal(jax.random.PRNGKey(t), (t, K), jnp.bfloat16)
    ww, sw = to_wide(w1, s1)
    out = decode_jax(x, jnp.asarray(wts), jnp.asarray(ids), ww, sw, w2, s2, activation="swigluoai", ahead=2,
                     v3_max_rows=v3max, interpret=True, fold=fold, pair=pair)
    W1 = np.asarray(w1.astype(jnp.float32)) * np.repeat(np.asarray(s1[:, :, 0]), 128, axis=1)
    W2 = np.asarray(w2.astype(jnp.float32)) * np.repeat(np.asarray(s2[:, :, 0]), 128, axis=1)
    X = np.asarray(x.astype(jnp.float32))
    ref = np.zeros((t, N), np.float32)
    for i in range(t):
        for kk in range(TOPK):
            e = ids[i, kk]
            a = X[i:i + 1] @ W1[e]
            h = G.gate_up_act(jnp.asarray(a[:, :FS]), jnp.asarray(a[:, FS:]), "swigluoai")
            y = np.asarray(h.astype(jnp.bfloat16).astype(jnp.float32)) @ W2[e]
            ref[i] += float(jnp.asarray(wts[i, kk]).astype(jnp.bfloat16).astype(jnp.float32)) * \
                np.asarray(jnp.asarray(y).astype(jnp.bfloat16).astype(jnp.float32))[0]
    o = np.asarray(out.astype(jnp.float32))
    assert np.abs(o - ref).max() / np.abs(ref).max() < 2e-2


def test_entries_small_equals_entries():
    from vllm_torchtpu.layers.adapter.moe_tp_only import _entries_small
    rng = np.random.default_rng(0)
    for _ in range(5):
        sizes = jnp.asarray(rng.integers(0, 40, 128).astype(np.int32))
        a = _entries_small(sizes, 128, 128 + 64)
        b = entries(sizes, 128, 128 + 64)
        assert int(a[1][0]) == int(b[1][0])
        n = int(a[1][0])
        ea, eb = np.asarray(a[0]).reshape(3, -1)[:, :n], np.asarray(b[0]).reshape(3, -1)[:, :n]
        assert (ea == eb).all()


@pytest.mark.parametrize("t", [8, 16, 24])
def test_v5_pair_bitwise(t):
    from vllm_torchtpu.kernels.experimental.moe_tp_stream import tp_stream_v5
    w1, w2, s1, s2 = _weights()
    rng = np.random.default_rng(t + 7)
    ids = jnp.asarray(np.stack([rng.choice(E, TOPK, replace=False) for _ in range(t)]).astype(np.int32))
    wts = jnp.asarray(rng.uniform(.1, .9, (t, TOPK)).astype(np.float32))
    x = jax.random.normal(jax.random.PRNGKey(t), (t, K), jnp.bfloat16)
    ww, sw = to_wide(w1, s1)
    a = tp_stream_v5(x, ids, wts, ww, sw, w2, s2, fuse_act="swigluoai", ahead=2, interpret=True)
    b = tp_stream_v5(x, ids, wts, ww, sw, w2, s2, fuse_act="swigluoai", ahead=2, interpret=True, pair=True)
    assert (np.asarray(a.astype(jnp.float32)) == np.asarray(b.astype(jnp.float32))).all()


def test_v5_layer_operand_reads_the_stack_row_bitwise():
    """dual: tp_stream_v5 over [L, E, ...] stacks with the layer operand == the per-layer call on that layer."""
    from vllm_torchtpu.kernels.experimental import moe_tp_stream as tps

    e, k, f, nl, t = 16, 1024, 256, 3, 16
    ks = jax.random.split(jax.random.PRNGKey(7), 4 * nl + 3)
    vals = jnp.array([0, .5, 1, 1.5, 2, 3, 4, 6, -.5, -1, -1.5, -2, -3, -4, -6], jnp.float32)
    fp4 = lambda shape, key: vals[jax.random.randint(key, shape, 0, 15)].astype(jnp.float4_e2m1fn)
    per = []
    for l in range(nl):
        w1 = fp4((e, k, 2 * f), ks[4 * l]); w2 = fp4((e, f, k), ks[4 * l + 1])
        s1 = jax.random.uniform(ks[4 * l + 2], (e, k // 128, 1, 2 * f), jnp.float32, .005, .02)
        s2 = jax.random.uniform(ks[4 * l + 3], (e, f // 128, 1, k), jnp.float32, .005, .02)
        w1w, s1w = tps.to_wide(w1, s1)
        per.append((w1w, s1w, w2, s2))
    st = [jnp.stack([p[i] for p in per]) for i in range(4)]
    x = jax.random.normal(ks[-3], (t, k), jnp.bfloat16)
    ids = jax.random.randint(ks[-2], (t, 4), 0, e).astype(jnp.int32)
    wt = jax.random.uniform(ks[-1], (t, 4), jnp.float32)
    for l in (0, 2):
        got = tps.tp_stream_v5(x, ids, wt, *st, fuse_act="swigluoai", interpret=True, layer=jnp.array([l], jnp.int32))
        ref = tps.tp_stream_v5(x, ids, wt, *per[l], fuse_act="swigluoai", interpret=True)
        assert float(jnp.mean(ref != 0)) > 0.9
        np.testing.assert_array_equal(np.asarray(got.astype(jnp.float32)), np.asarray(ref.astype(jnp.float32)))
