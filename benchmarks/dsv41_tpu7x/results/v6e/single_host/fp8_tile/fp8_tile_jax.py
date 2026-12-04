"""v6e, plain jax: the tiled fp8_dot kernel vs XLA dot_general, exactness + block_n sweep.

Exactness: util.fp8_dot (tiled plan) vs jax.lax.dot_general (f32 out), bitwise, Gaussian-quantized data
and random e4m3fn bytes. Timing: loop-slope, NW distinct weights, activation changes per pass.
Run with XLA_FLAGS=--xla_allow_excess_precision=false for the XLA column to match torch_tpu.
"""
import os
import sys
import time

import jax
import jax.numpy as jnp
import numpy as np

from vllm_torchtpu.kernels.quantized_matmul import util

FP8 = jnp.float8_e4m3fn
SHAPES = [(6144, 25600), (15360, 5120)]
ROWS = [64, 192, 384, 768]
MODE = sys.argv[1] if len(sys.argv) > 1 else "all"
print("jax", jax.__version__, "gen", util._tpu_generation(), "XLA_FLAGS", os.environ.get("XLA_FLAGS"), flush=True)


def gauss_q(rng, shape, axis):
    f = rng.standard_normal(shape, dtype=np.float32)
    s = np.abs(f).max(axis=axis, keepdims=True) / 448.0
    return jnp.asarray((f / s).clip(-448, 448)).astype(FP8)


def rand_bytes(rng, shape):
    b = rng.integers(0, 256, size=shape, dtype=np.uint8)
    b = np.where((b & 0x7F) == 0x7F, b & 0xF0, b).astype(np.uint8)  # no NaN
    return jax.lax.bitcast_convert_type(jnp.asarray(b), FP8)


def xla_dot(x, w):
    return jax.lax.dot_general(x, w, (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32)


def tiled(block_n):
    def f(x, w):
        saved = util._fp8_dot_tiled_block_n
        util._fp8_dot_tiled_block_n = lambda m, k, n: block_n
        try:
            return util.fp8_dot(x, w)
        finally:
            util._fp8_dot_tiled_block_n = saved
    return f


if MODE in ("all", "exact"):
    bad = 0
    for k, n in SHAPES:
        rng = np.random.default_rng(k + n)
        wg = gauss_q(rng, (k, n), 0)
        wb = rand_bytes(rng, (k, n))
        for m in ROWS + [8, 16, 1024]:
            plan = util.fp8_dot_plan(jax.ShapeDtypeStruct((m, k), FP8), jax.ShapeDtypeStruct((k, n), FP8))
            for tag, x, w in (("gauss", gauss_q(rng, (m, k), 1), wg), ("bytes", rand_bytes(rng, (m, k)), wb)):
                ref = np.asarray(jax.jit(xla_dot)(x, w))
                got = np.asarray(jax.jit(util.fp8_dot)(x, w))
                same = np.array_equal(ref.view(np.uint32), got.view(np.uint32))
                d = np.abs(ref - got)
                rel = float(d.max() / max(np.abs(ref).max(), 1e-30))
                bad += not same
                print(f"EXACT k={k} n={n} m={m:4d} {tag} plan={plan} {'BITEXACT' if same else 'DIFFERS'} "
                      f"n_diff={int((ref.view(np.uint32) != got.view(np.uint32)).sum())}/{ref.size} "
                      f"max|d|={float(d.max()):.4g} max|d|/max|ref|={rel:.3g} finite={bool(np.isfinite(got).all())}",
                      flush=True)
    print(f"EXACT differing={bad}", flush=True)


def slope(fn, ws, xs, l1, l2, reps=7):
    nw = len(ws)

    def body(length):
        def g(xs, ws):
            s = jnp.zeros((), jnp.float32)
            for i in range(length):
                y = fn(xs[i // nw], ws[i % nw])
                s = s + y[0:8, 0:128].sum()
            return s
        return jax.jit(g)

    ts = {}
    for length in (l1, l2):
        g = body(length)
        g(xs, ws).block_until_ready(); g(xs, ws).block_until_ready()
        tt = []
        for _ in range(reps):
            t0 = time.perf_counter(); g(xs, ws).block_until_ready(); tt.append(time.perf_counter() - t0)
        ts[length] = (min(tt), sorted(tt)[len(tt) // 2])
    d = l2 - l1
    return (ts[l2][0] - ts[l1][0]) / d * 1e6, (ts[l2][1] - ts[l1][1]) / d * 1e6


if MODE in ("all", "time", "tune"):
    nw, l1, l2 = 8, 16, 48
    for k, n in SHAPES:
        rng = np.random.default_rng(1)
        ws = [rand_bytes(rng, (k, n)) for _ in range(nw)]
        for m in ROWS:
            xs = [rand_bytes(rng, (m, k)) for _ in range((l2 + nw - 1) // nw)]
            plan = util.fp8_dot_plan(xs[0], ws[0])
            cands = [plan[1]]
            if MODE == "tune":
                cands = sorted({b for b in range(256, n + 1, 128) if n % b == 0 and k * b <= (24 << 20)} | {plan[1]})
            for b in cands:
                try:
                    mn, md = slope(tiled(b), ws, xs, l1, l2)
                    print(f"TIME k={k} n={n} m={m:4d} tiled block_n={b:5d}{'*' if b == plan[1] else ' '} "
                          f"w_block={k * b / 2**20:5.1f}MiB: {mn:8.1f} us/call (median {md:8.1f})", flush=True)
                except Exception as e:  # noqa: BLE001
                    print(f"TIME k={k} n={n} m={m:4d} tiled block_n={b:5d} FAILED {type(e).__name__}: {str(e)[:300]}",
                          flush=True)
            if MODE != "tune":
                mn, md = slope(xla_dot, ws, xs, l1, l2)
                print(f"TIME k={k} n={n} m={m:4d} xla dot_general: {mn:8.1f} us/call (median {md:8.1f})", flush=True)
            hbm = k * n / 1.64e12 * 1e6
            print(f"     (weight {k * n / 2**20:.0f} MiB = {hbm:.0f} us at 1.64 TB/s)", flush=True)
