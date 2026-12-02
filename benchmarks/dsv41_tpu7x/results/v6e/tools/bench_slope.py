"""v6e: per-iteration cost of MoE inner-loop pieces, by differencing two loop lengths (removes the per-call overhead)."""
import time
import numpy as np, jax, jax.numpy as jnp, ml_dtypes
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

FP8 = jnp.float8_e4m3fn; f8 = np.dtype(ml_dtypes.float8_e4m3fn)
print("device:", jax.devices()[0].device_kind, flush=True)
rng = np.random.default_rng(0)
QB, NSLOT, L1, L2 = 512, 4, 2000, 10000


def w_f32(words):
    t = pltpu.bitcast(words, jnp.int4).astype(jnp.float32)
    k = jnp.where(t < 0, t + 8.0, t)
    mag = 0.5 * (k + jnp.maximum(k - 4.0, 0.0)) + jnp.maximum(k - 6.0, 0.0)
    return jnp.where(t < 0, -mag, mag).astype(FP8)


def w_i32(words):
    t = pltpu.bitcast(words, jnp.int4).astype(jnp.int32)
    k = t & 7
    mag = jnp.where(k >= 2, 48 + 4 * k, 48 * k)
    return pltpu.bitcast((mag | (t & 128)).astype(jnp.int8), FP8)


def w_i16(words):
    t = pltpu.bitcast(words, jnp.int4).astype(jnp.int16)
    k = t & 7
    mag = jnp.where(k >= 2, 48 + 4 * k, 48 * k)
    return pltpu.bitcast((mag | (t & 128)).astype(jnp.int8), FP8)


def w_i32b(words):                      # fewer ops: unsigned nibble u in 0..15, sign = u & 8
    u = pltpu.bitcast(words, jnp.uint4).astype(jnp.int32)
    k = u & 7
    return pltpu.bitcast((jnp.where(k >= 2, 48 + 4 * k, 48 * k) + ((u & 8) << 4)).astype(jnp.int8), FP8)


def timed(make, args):
    out = []
    for L in (L1, L2):
        f = make(L); f(*args).block_until_ready(); ts = []
        for _ in range(5):
            t = time.perf_counter(); f(*args).block_until_ready(); ts.append(time.perf_counter() - t)
        out.append(min(ts))
    return (out[1] - out[0]) / (L2 - L1) * 1e6, out[0] * 1e3 - (out[1] - out[0]) / (L2 - L1) * L1 * 1e3


def run(name, C, NC, piece, src):
    a = jnp.asarray(rng.standard_normal((C, QB)).astype(np.float32).astype(f8))
    s = jnp.asarray(rng.uniform(0.5, 2.0, size=(1, NC)).astype(np.float32))
    if src == "fp8":
        x = jnp.asarray(rng.standard_normal((NSLOT, QB, NC)).astype(np.float32).astype(f8)); widen = lambda v: v
    else:
        x = jnp.asarray(rng.integers(0, 2**32, size=(NSLOT, QB // 8, NC), dtype=np.uint32)); widen = {"f32": w_f32, "i32": w_i32, "i16": w_i16, "i32b": w_i32b}[src]

    def make(L):
        def kern(x_ref, a_ref, s_ref, o_ref):
            o_ref[...] = jnp.zeros_like(o_ref)
            def body(i, _):
                w = widen(x_ref[i % NSLOT])
                if piece == "widen":
                    o_ref[...] += w[:8, :].astype(jnp.float32).sum(axis=0, keepdims=True)
                else:
                    part = jnp.dot(a_ref[...], w, preferred_element_type=jnp.float32)
                    if piece == "full":
                        part = part * s_ref[...]
                    o_ref[...] += part
                return ()
            jax.lax.fori_loop(0, L, body, ())
        return jax.jit(pl.pallas_call(kern, out_shape=jax.ShapeDtypeStruct((C, NC), jnp.float32)))
    try:
        us, call_ms = timed(make, (x, a, s))
        wbytes = QB * NC / 2      # packed 4-bit bytes this step covers
        print(f"OK   {name:44s} {us:7.3f} us/step  = {wbytes / us / 1e3:7.1f} GB/s of 4-bit weights   (per-call overhead {call_ms:.3f} ms)", flush=True)
    except Exception as e:  # noqa: BLE001
        m = str(e).replace("\n", " "); i = max(m.find("Unsupported"), m.find("Not implemented"), 0)
        print(f"FAIL {name}: {m[i:i + 200]}", flush=True)


res = {}
for C, NC in ((64, 256), (64, 1024), (128, 1024)):
    for src in ("fp8", "f32", "i32", "i32b", "i16"):
        run(f"C={C:3d} NC={NC:4d} weights={src:4s} piece=full", C, NC, "full", src)
