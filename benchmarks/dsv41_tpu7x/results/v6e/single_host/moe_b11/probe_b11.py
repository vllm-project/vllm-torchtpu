"""Component checks for e4m3b11fnuz on v6e: XLA convert, Mosaic convert, Mosaic dot, widening."""
import jax
import jax.numpy as jnp
import ml_dtypes
import numpy as np
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.fused_moe.v2.kernel import _widen_fp4

B11, FN = jnp.float8_e4m3b11fnuz, jnp.float8_e4m3fn
rng = np.random.default_rng(0)
x = (rng.standard_normal((256, 512)) * 8).astype(np.float32)
x = np.clip(x, -29, 29)
xb = jnp.asarray(x, jnp.bfloat16)
want = {d: np.asarray(xb).astype(np.float32).astype(d) for d in (ml_dtypes.float8_e4m3b11fnuz, ml_dtypes.float8_e4m3fn)}


def bits(a):
    return np.asarray(a).view(np.uint8)


# 1. XLA convert
for name, d, md in (("b11", B11, ml_dtypes.float8_e4m3b11fnuz), ("fn", FN, ml_dtypes.float8_e4m3fn)):
    got = jax.jit(lambda v: v.astype(d))(xb)
    print(f"XLA   convert bf16->{name}: mismatching bytes {int((bits(got) != bits(want[md])).sum())}/{x.size}", flush=True)


# 2. Mosaic convert
def conv_kernel(d):
    def k(x_ref, o_ref):
        o_ref[...] = x_ref[...].astype(d)

    return pl.pallas_call(k, out_shape=jax.ShapeDtypeStruct(x.shape, d))


for name, d, md in (("b11", B11, ml_dtypes.float8_e4m3b11fnuz), ("fn", FN, ml_dtypes.float8_e4m3fn)):
    try:
        got = jax.jit(conv_kernel(d))(xb)
        g, w = bits(got), bits(want[md])
        bad = g != w
        print(f"MOSAIC convert bf16->{name}: mismatching bytes {int(bad.sum())}/{x.size}", flush=True)
        if bad.any():
            idx = np.argwhere(bad)[:6]
            for i, j in idx:
                print(f"   x={float(np.asarray(xb)[i, j]):.6g} got=0x{g[i, j]:02x}({float(np.asarray(got)[i, j].astype(np.float32)):.6g}) "
                      f"want=0x{w[i, j]:02x}({float(want[md][i, j].astype(np.float32)):.6g})", flush=True)
    except Exception as e:  # noqa: BLE001
        print(f"MOSAIC convert bf16->{name}: FAIL {type(e).__name__}: {' '.join(str(e).split())[:600]}", flush=True)


# 3. Mosaic dot b11 x b11 and fn x fn
def dot_kernel(a_ref, b_ref, o_ref):
    o_ref[...] = jax.lax.dot_general(a_ref[...], b_ref[...], (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32)


a = (rng.standard_normal((256, 512)) * 4).clip(-28, 28)
b = (rng.standard_normal((512, 256)) * 4).clip(-28, 28)
for name, d in (("b11", B11), ("fn", FN)):
    aq, bq = jnp.asarray(a, jnp.float32).astype(d), jnp.asarray(b, jnp.float32).astype(d)
    ref = np.asarray(aq.astype(jnp.float32), np.float64) @ np.asarray(bq.astype(jnp.float32), np.float64)
    try:
        got = np.asarray(jax.jit(pl.pallas_call(dot_kernel, out_shape=jax.ShapeDtypeStruct((256, 256), jnp.float32)))(aq, bq))
        print(f"MOSAIC dot {name}x{name}: rel err vs exact decoded = {np.linalg.norm(got - ref) / np.linalg.norm(ref):.3g} max|d|={np.abs(got - ref).max():.3g}", flush=True)
    except Exception as e:  # noqa: BLE001
        print(f"MOSAIC dot {name}: FAIL {type(e).__name__}: {' '.join(str(e).split())[:600]}", flush=True)

# 3b. subnormal handling in the dot: tiny values
for name, d in (("b11", B11), ("fn", FN)):
    tiny = 2.0 ** (-12 if name == "b11" else -8)  # subnormal in each format
    aq = jnp.full((256, 512), tiny, jnp.float32).astype(d)
    bq = jnp.ones((512, 256), jnp.float32).astype(d)
    got = np.asarray(jax.jit(pl.pallas_call(dot_kernel, out_shape=jax.ShapeDtypeStruct((256, 256), jnp.float32)))(aq, bq))
    print(f"MOSAIC dot {name} subnormal {tiny:.3g}: decoded={float(aq[0,0].astype(jnp.float32)):.3g} got={got[0,0]/512:.3g} (per element)", flush=True)


# 4. widening
def widen_kernel(target):
    def k(w_ref, o_ref):
        o_ref[...] = _widen_fp4(w_ref[...], False, target)

    return k


words = jnp.asarray(rng.integers(0, 2**32, (64, 256), dtype=np.uint64).astype(np.uint32))
outs = {}
for name, d in (("fn", FN), ("b11", B11)):
    try:
        got = jax.jit(pl.pallas_call(widen_kernel(d), out_shape=jax.ShapeDtypeStruct((512, 256), d)))(words)
        outs[name] = (np.asarray(got.astype(jnp.float32)), bits(got))
    except Exception as e:  # noqa: BLE001
        print(f"WIDEN {name}: FAIL {type(e).__name__}: {' '.join(str(e).split())[:600]}", flush=True)
ref, refb = outs["fn"]
print(f"WIDEN fn: distinct values {sorted(set(np.unique(ref).tolist()))}, -0 bytes={int((refb == 0x80).sum())}", flush=True)
for name in ("b11",):
    if name in outs:
        g, gb = outs[name]
        nan = np.isnan(g)
        same = np.array_equal(g[~nan], ref[~nan])
        print(f"WIDEN {name}: non-NaN values equal fn = {same}; NaNs={int(nan.sum())} (fn -0 count {int((refb == 0x80).sum())}); max|d|={np.abs(g[~nan]-ref[~nan]).max():.3g}", flush=True)
