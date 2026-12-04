"""Where the 1-ulp bf16 differences at M=64 on [6144,25600] come from (engine compare, off vs on).

Plain jax, --xla_allow_excess_precision=false. Same function the engine wraps (_prequant_matmul_jax):
  off   = env 0: XLA dot fused with the scale epilogue (what the engine ran before)
  on    = env 1: tiled Pallas dot, then the same XLA epilogue
  split = XLA dot whose f32 result is materialized (optimization_barrier), then the same epilogue
"""
import os

import jax
import jax.numpy as jnp
import numpy as np

from vllm_torchtpu.kernels.quantized_matmul import util
from vllm_torchtpu.layers.adapter import linear_common as lc

FP8 = jnp.float8_e4m3fn


def data(rng, m, k, n):
    wf = rng.standard_normal((k, n), dtype=np.float32) * 0.02
    ws = (np.abs(wf).max(axis=0) / 448.0).astype(np.float32)
    w = jnp.asarray(wf / ws[None, :]).astype(FP8)
    xf = rng.standard_normal((m, k), dtype=np.float32)
    xs = (np.abs(xf).max(axis=1, keepdims=True) / 448.0).astype(np.float32)
    x = jnp.asarray((xf / xs).clip(-448, 448)).astype(FP8)
    return x, jnp.asarray(xs), w, jnp.asarray(ws)


def split(x_q, x_scale, w_q, w_s):
    acc = jax.lax.dot_general(x_q, w_q, (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32)
    acc = jax.lax.optimization_barrier(acc)
    out = acc * x_scale
    out = out * jnp.expand_dims(w_s, 0)
    return out.astype(jnp.bfloat16)


def run(env, fn, *a):
    os.environ[util.FP8_PALLAS_DOT_ENV] = env
    return np.asarray(jax.jit(fn)(*a).astype(jnp.float32))


for k, n in ((6144, 25600), (15360, 5120)):
    for m in (16, 64, 192):
        rng = np.random.default_rng(m * 31 + k)
        a = data(rng, m, k, n)
        off = run("0", lc._prequant_matmul_jax, *a)
        on = run("1", lc._prequant_matmul_jax, *a)
        sp = run("0", split, *a)
        nd = lambda p, q: int((p.view(np.uint32) != q.view(np.uint32)).sum())  # noqa: E731
        print(f"EPI k={k} n={n} m={m:3d}: off-vs-on {nd(off, on)}  split-vs-on {nd(sp, on)}  off-vs-split {nd(off, sp)}"
              f"  of {on.size}", flush=True)
