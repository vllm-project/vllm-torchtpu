"""Why fast-vs-reference QSA error is large in the sparse regime: selection conditioning.

Shares one set of projections and caches, swaps only the group selection:
  ref  : lax.top_k on reference-order f32 scores
  rev  : lax.top_k on the same scores with the 4 indexer heads summed in reverse (rounding-level change)
  fast : qsa_select.select_groups
Prints selection mismatch, boundary-tie statistics and the output error each causes.
"""
import os, sys
os.environ.setdefault("JAX_PLATFORMS", "cpu")
_HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(_HERE, "../../src")); sys.path.insert(0, _HERE)
import jax, jax.numpy as jnp, numpy as np
from functools import partial
from q38jax import layout, reference as R, fast as Fz, config as C, qsa_select as S
from q38jax.config import F32, FP8, BF16
from synth import synth

T, ML = 2048, int(os.environ.get("ML", 16384))
c0 = ML - T
mesh1 = jax.sharding.Mesh(np.array(jax.devices()[:1]), ("x",))
w = jax.tree.map(lambda a: a[0], synth(layout.weight_specs(mesh1, 4, 16), jax.random.key(0))["qsa"])


def pattern(shape, dtype, salt, scale=0.05):
    i = jax.lax.iota(jnp.float32, int(np.prod(shape))).reshape(shape)
    return (jnp.sin(i * 0.61803 + salt) * scale).astype(dtype)


def caches(pat: bool):
    shp = [((ML, C.NKV, C.HD), FP8), ((ML, C.NKV, C.HD), FP8), ((ML // 4, C.DIDX), BF16)]
    if pat:
        return [pattern(s, d, i) for i, (s, d) in enumerate(shp)]
    return [(jax.random.normal(jax.random.key(3 + i), s) * 0.05).astype(d) for i, (s, d) in enumerate(shp)]


@jax.jit
def parts(a_in, kv_k, kv_v, kc):
    pos = c0 + jnp.arange(T, dtype=jnp.int32)
    q_all = R.mm(a_in, w["wq"]).reshape(T, C.NQ, 2, C.HD)
    q = R.rope(R._bf(R.gemma_rms(R._bf(q_all[:, :, 0]), w["q_norm"])), pos)
    gate = R._bf(q_all[:, :, 1])
    k = R.rope(R._bf(R.gemma_rms(R._bf(R.mm(a_in, w["wk"]).reshape(T, C.NKV, C.HD)), w["k_norm"])), pos)
    v = R._bf(R.mm(a_in, w["wv"]).reshape(T, C.NKV, C.HD))
    kv_k = jax.lax.dynamic_update_slice(kv_k, k.astype(FP8), (c0, 0, 0))
    kv_v = jax.lax.dynamic_update_slice(kv_v, v.astype(FP8), (c0, 0, 0))
    idx = R.mm(a_in, w["widx"])
    qi = R._bf(R.rope(R._bf(R.gemma_rms(R._bf(idx[:, :512].reshape(T, 4, 128)), w["iq_norm"])), pos))
    pooled = R._bf(jnp.mean(R._bf(idx[:, 512:]).astype(F32).reshape(T // 4, 4, 128), 1))
    gpos = c0 + jnp.arange(T // 4, dtype=jnp.int32) * 4
    kc = jax.lax.dynamic_update_slice(kc, R._bf(R.rope(R._bf(R.gemma_rms(pooled, w["ik_norm"])), gpos)), (c0 // 4, 0))
    return q.astype(FP8).astype(F32), qi, gate, kv_k, kv_v, kc, pos


def scores(qi, kc, vis, rev):
    sc = jnp.einsum("bhd,gd->bhg", qi.astype(F32), kc.astype(F32))
    r = jax.nn.relu(sc)
    s = (r[:, 3] + r[:, 2]) + (r[:, 1] + r[:, 0]) if rev else jnp.sum(r, 1)
    return jnp.where(jnp.arange(kc.shape[0])[None] < vis[:, None], s, -jnp.inf)


@partial(jax.jit, static_argnames="mode")
def select(qi, kc, pos, mode: int):
    vis = (pos + 1) // 4
    if mode == 2:
        return S.select_groups(qi, pos, kc, kc.shape[0])[:2]
    ts, tg = jax.lax.top_k(scores(qi, kc, vis, mode == 1), C.TOPK_BLOCKS)
    return tg, ts > -jnp.inf


@jax.jit
def attend(q8, gate, kv_k, kv_v, pos, g, ok):
    vis = (pos + 1) // 4
    toks = (g[:, :, None] * 4 + jnp.arange(4)).reshape(T, -1)
    tail = vis[:, None] * 4 + jnp.arange(3)
    toks = jnp.concatenate([toks, tail], 1)
    valid = jnp.concatenate([jnp.repeat(ok, 4, 1), tail <= pos[:, None]], 1)
    toks = jnp.where(valid, toks, 0)
    s = jnp.einsum("bjhd,bsjd->bjhs", q8.reshape(T, 2, 12, 256), kv_k[toks].astype(F32)) * C.HD ** -0.5
    s = jnp.where(valid[:, None, None], s, -jnp.inf)
    o = R._bf(jnp.einsum("bjhs,bsjd->bjhd", jax.nn.softmax(s, -1), kv_v[toks].astype(F32)).reshape(T, 24, 256))
    return R._bf(R._bf(o.astype(F32) * jax.nn.sigmoid(gate.astype(F32))).reshape(T, -1) @ w["wo"])


def sets(g, ok, n):
    m = np.zeros((T, n), bool)
    gg, oo = np.asarray(g), np.asarray(ok)
    for i in range(T):
        m[i, gg[i][oo[i]]] = True
    return m


a_in = (jax.random.normal(jax.random.key(7), (T, C.H))).astype(BF16)
for pat in (False, True):
    q8, qi, gate, kv_k, kv_v, kc, pos = parts(a_in, *caches(pat))
    sc = np.asarray(scores(qi, kc, (pos + 1) // 4, False))
    top = -np.sort(-sc, 1)[:, : C.TOPK_BLOCKS + 1]
    k512, k513 = top[:, -2], top[:, -1]
    gap = (k512 - k513) / np.maximum(np.abs(k512), 1e-30)
    near = np.sum(np.abs(sc - k512[:, None]) <= 1e-6 * np.abs(k512[:, None]), 1)
    print(f"pattern={pat}: rel gap(512th,513th) median={np.median(gap):.1e} "
          f"exact ties at 512th={np.mean(gap == 0):.2f} of rows, groups within 1e-6 of 512th: median={np.median(near):.0f}")
    out, m = {}, {}
    for name, mode in (("ref", 0), ("rev", 1), ("fast", 2)):
        g, ok = select(qi, kc, pos, mode)
        out[name], m[name] = attend(q8, gate, kv_k, kv_v, pos, g, ok), sets(g, ok, kc.shape[0])
    for name in ("rev", "fast"):
        diff = np.any(m[name] != m["ref"], 1)
        e = np.max(np.abs(np.asarray(out[name], np.float32) - np.asarray(out["ref"], np.float32)), 1)
        mx = float(np.max(np.abs(np.asarray(out["ref"], np.float32))))
        print(f"  {name} vs ref: rows with different selection {diff.mean():.2f}, "
              f"out rel all={e.max() / mx:.2e}, same-selection rows={e[~diff].max(initial=0) / mx:.2e}")


@jax.jit
def proj(a, pos):
    """Indexer queries for rows a; called on all T rows (reference) or per 256-row device slice (fast)."""
    idx = R.mm(a, w["widx"])
    return R._bf(R.rope(R._bf(R.gemma_rms(R._bf(idx[:, :512].reshape(-1, 4, 128)), w["iq_norm"])), pos))


print("-- indexer queries computed per 256-row slice (as each device does) vs all rows --")
for pat in (False, True):
    q8, qi, gate, kv_k, kv_v, kc, pos = parts(a_in, *caches(pat))
    qi_s = jnp.concatenate([proj(a_in[i:i + 256], pos[i:i + 256]) for i in range(0, T, 256)])
    print(f"pattern={pat}: qi elements differing {float(jnp.mean(qi_s != qi)):.4f}")
    g0, ok0 = select(qi, kc, pos, 0)
    g1, ok1 = select(qi_s, kc, pos, 0)
    o0, o1 = attend(q8, gate, kv_k, kv_v, pos, g0, ok0), attend(q8, gate, kv_k, kv_v, pos, g1, ok1)
    diff = np.any(sets(g0, ok0, kc.shape[0]) != sets(g1, ok1, kc.shape[0]), 1)
    e = np.max(np.abs(np.asarray(o0, np.float32) - np.asarray(o1, np.float32)), 1)
    mx = float(np.max(np.abs(np.asarray(o0, np.float32))))
    print(f"  rows with different selection {diff.mean():.2f}, out rel all={e.max() / mx:.2e}, "
          f"same-selection rows={e[~diff].max(initial=0) / mx:.2e}")
