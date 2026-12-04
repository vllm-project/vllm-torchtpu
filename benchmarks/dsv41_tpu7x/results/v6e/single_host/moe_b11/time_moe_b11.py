"""Fused MoE fp4 kernel on v6e: e4m3fn vs e4m3b11fnuz widening/activations.

Modes (VLLM_TPU_MOE_FP4_B11, read at build time and part of the build cache
keys, so one process builds all):
  fn : 0  (baseline, e4m3fn; Mosaic emulates it on v6e)
  b11: 1  (e4m3b11fnuz weights widening + activations; raw weights, which
           carry e2m1 -0 nibbles)
  b11c: 1 on weights with the -0 nibbles cleared (control: must be bit-exact
           with b11)

Per-rank work as in the engine: 12 experts/rank, hidden 5120, inter 2560,
top-6, qb 512. EP = number of local devices (4 on a v6e-256 node).
ms/layer = (t[N_HI] - t[N_LO]) / (N_HI - N_LO) of a jitted fori_loop of layers.
Numerics: each mode vs a dense f32 reference over the DECODED fp4 weights
(silu act), plus fn vs b11.
"""
import logging
import os
import time

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

from vllm_torchtpu.kernels.fused_moe.v2 import AXIS, WeightFormat, fused_ep_moe_v2, host, kernel

logging.basicConfig(level=logging.WARNING)
HID, INTER, G_LOCAL, TOPK, QB = 5120, int(os.environ.get("INTER", 2560)), 12, 6, 512
EP = int(os.environ.get("EP", len(jax.devices())))
E = EP * G_LOCAL
ACT = os.environ.get("ACT", "silu_and_mul_with_clamp")
CAPS = [int(c) for c in os.environ.get("CAPS", "256,512").split(",")]
TOKENS = [int(c) for c in os.environ.get("TOKENS", "192,384,768").split(",") if c]
ROUTING = os.environ.get("ROUTING", "uniform,skew").split(",")
MODES = os.environ.get("MODES", "fn,b11").split(",")
NUM_TOKENS = [int(c) for c in os.environ.get("NUM_TOKENS", "192").split(",") if c]
N_LO, N_HI, REPS = (int(os.environ.get(k, d)) for k, d in (("N_LO", 3), ("N_HI", 23), ("REPS", 7)))
HOT = [int(c) for c in os.environ.get("HOT", f"0,5,{G_LOCAL + 8},{2 * G_LOCAL + 9}").split(",")]
HOT_X = float(os.environ.get("HOT_X", "3"))
MODE_ENV = {"fn": "0", "b11": "1", "b11c": "1"}
mesh = Mesh(np.asarray(jax.devices()[:EP]), axis_names=(AXIS,))
shard = NamedSharding(mesh, P(AXIS))
print(
    f"device={jax.devices()[0].device_kind} EP={EP} hidden={HID} inter={INTER} act={ACT} experts={E} ({G_LOCAL}/rank) "
    f"topk={TOPK} max_tile_rows={host.max_tile_rows()} modes={MODES} N_LO={N_LO} N_HI={N_HI} REPS={REPS} "
    f"jax={jax.__version__}",
    flush=True,
)


@jax.jit
def make_w(key):
    """Realistic fp4: normal weights, one scale per 512 contraction rows = block amax / 6."""

    def one(k, shape):
        raw = jax.random.normal(k, shape, jnp.float32) * 0.02
        raw = lax.with_sharding_constraint(raw, shard)
        g = raw.reshape(shape[0], shape[1] // QB, QB, shape[2])
        s = jnp.maximum(jnp.max(jnp.abs(g), axis=2) / 6, 1e-12)
        w = (g / s[:, :, None, :]).reshape(shape).astype(jnp.float4_e2m1fn)
        return lax.with_sharding_constraint(w, shard), lax.with_sharding_constraint(s, shard)

    k1, k2 = jax.random.split(key)
    w1, s1 = one(k1, (E, HID, 2 * INTER))
    w2, s2 = one(k2, (E, INTER, HID))
    return w1, w2, s1, s2


@jax.jit
def sanitize(w):
    u = lax.bitcast_convert_type(w, jnp.uint4)
    u = jnp.where(u == jnp.uint4(8), jnp.uint4(0), u)
    return lax.bitcast_convert_type(u, jnp.float4_e2m1fn)


@jax.jit
def negzero_frac(w):
    u = lax.bitcast_convert_type(w, jnp.uint4).astype(jnp.int32)
    return jnp.mean((u == 8).astype(jnp.float32))


W = make_w(jax.random.key(0))
WS = (sanitize(W[0]), sanitize(W[1]), W[2], W[3])
for a in (*W, *WS):
    a.block_until_ready()
print(f"weights: -0 nibble fraction w1={float(negzero_frac(W[0])):.4f} w2={float(negzero_frac(W[1])):.4f}", flush=True)


def weights_for(mode):
    return WS if mode == "b11c" else W


def expert_rows(g):
    top = np.argpartition(-g, TOPK - 1, axis=1)[:, :TOPK]
    return np.bincount(top.reshape(-1), minlength=E)


def make_inputs(t_rank, routing, outliers=False):
    T = t_rank * EP
    rng = np.random.default_rng(7 + t_rank)
    x = rng.standard_normal((T, HID), dtype=np.float32) / 10
    if outliers:  # a few large channels, as real hidden states have
        ch = rng.choice(HID, 32, replace=False)
        x[:, ch] *= 30
    x = x.astype(jnp.bfloat16)
    g = rng.standard_normal((T, E), dtype=np.float32)
    if routing == "skew":
        mean = T * TOPK / E
        lo, hi = 0.0, 6.0
        for _ in range(30):
            b = (lo + hi) / 2
            gb = g.copy()
            gb[:, HOT] += b
            if expert_rows(gb)[HOT].mean() < HOT_X * mean:
                lo = b
            else:
                hi = b
        g[:, HOT] += hi
    rows = expert_rows(g)
    per_rank = rows.reshape(EP, G_LOCAL)
    tiles = {c: int((-(-per_rank // c)).sum(1).max()) for c in (128, 256, 512)}
    desc = (
        f"rows/expert mean={rows.mean():.0f} max={rows.max()} hot={rows[HOT].tolist() if routing == 'skew' else '-'} "
        f"rows/rank={per_rank.sum(1).tolist()} max-rank tiles@128/256/512={tiles[128]}/{tiles[256]}/{tiles[512]}"
    )
    return jax.device_put(x, shard), jax.device_put(g, shard), desc


def layer_fn(cap, act):
    def layer(x, g, w1, w2, s1, s2):
        return fused_ep_moe_v2(
            x, w1, w2, s1, s2, g, sharded_plan=True, topk=TOPK, renormalize=True, mesh=mesh,
            capacity=cap, weight_format=WeightFormat.FP4, rhs_qb=QB, act_fn=act,
        )

    return layer


def build(cap, mode, act):
    """Built (traced+compiled) under this mode's env; returns run_n."""
    os.environ["VLLM_TPU_MOE_FP4_B11"] = MODE_ENV[mode]
    layer = layer_fn(cap, act)

    @jax.jit
    def run_n(n, x, g, w1, w2, s1, s2):
        def body(_, c):
            xi, _y = c
            y = layer(xi, g, w1, w2, s1, s2)
            return xi + (y * 0).astype(xi.dtype), y.astype(x.dtype)

        return lax.fori_loop(0, n, body, (x, jnp.zeros_like(x)))[1]

    return run_n


def compile_now(f, args):
    """Compile under the current env (lowering reads the env at trace time)."""
    t = time.perf_counter()
    c = f.lower(jnp.int32(1), *args).compile()
    return c, time.perf_counter() - t


def dense_reference(x, g, w1, w2, s1, s2):
    """softmax, top-k, renormalize, f32 FFN on decoded fp4 weights (silu)."""
    inter = INTER

    def local(x_g, g_g, w1_l, w2_l, s1_l, s2_l):
        scores = jax.nn.softmax(g_g.astype(jnp.float32), axis=-1)
        tw, ti = lax.top_k(scores, TOPK)
        tw = tw / tw.sum(-1, keepdims=True)
        first = lax.axis_index(AXIS) * G_LOCAL
        x32 = x_g.astype(jnp.float32)

        def expert(e, acc):
            def dec(w, s):
                we = lax.dynamic_index_in_dim(w, e, 0, keepdims=False).astype(jnp.float32)
                se = lax.dynamic_index_in_dim(s, e, 0, keepdims=False)
                k, n = we.shape
                return (we.reshape(k // QB, QB, n) * se[:, None, :]).reshape(k, n)

            w1e, w2e = dec(w1_l, s1_l), dec(w2_l, s2_l)
            wt = jnp.sum(jnp.where(ti == first + e, tw, 0.0), -1)[:, None]
            a1 = jnp.dot(x32, w1e, precision=lax.Precision.HIGHEST)
            row = jnp.dot(jax.nn.silu(a1[:, :inter]) * a1[:, inter:], w2e, precision=lax.Precision.HIGHEST)
            return acc + wt * row

        return lax.psum(lax.fori_loop(0, G_LOCAL, expert, jnp.zeros_like(x32)), AXIS)

    f = jax.jit(jax.shard_map(local, mesh=mesh, in_specs=(P(), P(), P(AXIS), P(AXIS), P(AXIS), P(AXIS)),
                              out_specs=P(), check_vma=False))
    return np.asarray(f(x, g, w1, w2, s1, s2), np.float64)


def errs(y, ref):
    y = np.asarray(y, np.float64)
    d = y - ref
    per_tok = np.linalg.norm(d, axis=-1) / np.maximum(np.linalg.norm(ref, axis=-1), 1e-30)
    cos = float((y * ref).sum() / (np.linalg.norm(y) * np.linalg.norm(ref)))
    tok_cos = (y * ref).sum(-1) / np.maximum(np.linalg.norm(y, axis=-1) * np.linalg.norm(ref, axis=-1), 1e-30)
    return (
        f"max|d|={np.abs(d).max():.4g} (|ref|max={np.abs(ref).max():.3g}) rel_l2={np.linalg.norm(d) / np.linalg.norm(ref):.5f} "
        f"worst_tok_rel_l2={per_tok.max():.4f} cos={cos:.6f} min_tok_cos={tok_cos.min():.5f} finite={bool(np.isfinite(y).all())}"
    )


def timed(f, n, args):
    ts = []
    for _ in range(REPS):
        t = time.perf_counter()
        f(n, *args).block_until_ready()
        ts.append(time.perf_counter() - t)
    return min(ts), sorted(ts)[len(ts) // 2]


# ---------------------------------------------------------------- numerics
for t_rank in NUM_TOKENS:
    for outl in (False, True):
        x, g, desc = make_inputs(t_rank, "uniform", outliers=outl)
        ref = dense_reference(x, g, *W)  # sanitized weights decode identically (-0 == +0)
        ys = {}
        for mode in MODES:
            try:
                f = build(CAPS[0], mode, "silu")
                c, _ = compile_now(f, (x, g, *weights_for(mode)))
                ys[mode] = np.asarray(c(jnp.int32(1), x, g, *weights_for(mode)).astype(jnp.float32))
                print(f"NUM tokens/rank={t_rank} outliers={outl} cap={CAPS[0]} {mode:6s}: {errs(ys[mode], ref)}", flush=True)
            except Exception as e:  # noqa: BLE001
                m = " ".join(str(e).split())
                print(f"NUMFAIL {mode} tokens/rank={t_rank}: {type(e).__name__}: {m[:1500]}", flush=True)
                if "alt" in m:
                    raise SystemExit(3)
        if "fn" in ys:
            for mode in ys:
                if mode != "fn":
                    print(f"NUM   {mode} vs fn: {errs(ys[mode], np.asarray(ys['fn'], np.float64))}", flush=True)
        if "b11" in ys and "b11c" in ys:
            print(f"NUM   b11 vs b11c bitexact={np.array_equal(ys['b11'], ys['b11c'])}", flush=True)

# ---------------------------------------------------------------- timing
for t_rank in TOKENS:
    data = {r: make_inputs(t_rank, r) for r in ROUTING}
    for r in ROUTING:
        print(f"INPUT tokens/rank={t_rank} routing={r}: {data[r][2]}", flush=True)
    for cap in CAPS:
        s = host.fit_weight_slots(G_LOCAL, cap, HID, INTER, weight_format=WeightFormat.FP4, rhs_qb=QB)
        print(f"BUILD cap={cap} tokens/rank={t_rank}: prefetch_distance={s.distance} vmem_est={s.vmem_bytes / 2**20:.1f}MiB "
              f"limit={s.limit / 2**20:.1f}MiB fits={s.fits}", flush=True)
        res = {}
        for mode in MODES + ([MODES[0]] if len(MODES) > 1 else []):
            tag = mode if not any(mode in d for d in res.values()) else mode + "(again)"
            try:
                f = build(cap, mode, ACT)
                w = weights_for(mode)
                x0, g0, _ = data[ROUTING[0]]
                t0 = time.perf_counter()
                f(1, x0, g0, *w).block_until_ready()
                ct = time.perf_counter() - t0
                for r in ROUTING:
                    x, g, _ = data[r]
                    args = (x, g, *w)
                    y = f(1, *args).block_until_ready()
                    lo_min, lo_med = timed(f, N_LO, args)
                    hi_min, hi_med = timed(f, N_HI, args)
                    d = N_HI - N_LO
                    ms = (hi_min - lo_min) / d * 1e3
                    res.setdefault(r, {})[tag] = ms
                    print(f"OK   cap={cap:3d} tokens/rank={t_rank:3d} routing={r:7s} {tag:13s}: {ms:7.3f} ms/layer "
                          f"(medians {(hi_med - lo_med) / d * 1e3:7.3f}; compile {ct:.0f}s) finite={bool(jnp.isfinite(y.astype(jnp.float32)).all())}",
                          flush=True)
            except Exception as e:  # noqa: BLE001
                m = " ".join(str(e).split())
                print(f"FAIL cap={cap} tokens/rank={t_rank} {tag}: {type(e).__name__}: {m[:1500]}", flush=True)
                if "alt" in m:
                    raise SystemExit(3)
        for r, d in res.items():
            if "fn" in d:
                base = (d["fn"] + d.get("fn(again)", d["fn"])) / 2
                print(f"SUMMARY cap={cap} tokens/rank={t_rank} routing={r}: fn={base:.3f} " +
                      " ".join(f"{k}={v:.3f} ({v - base:+.3f})" for k, v in d.items() if not k.startswith("fn")), flush=True)
