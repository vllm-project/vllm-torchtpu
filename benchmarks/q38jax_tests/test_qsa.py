"""QSA-only check: fast.qsa_local (shard_map, 8 CPU devices) vs reference.qsa_layer, sparse regime.

PATTERN=1 fills caches like the anvil recipe (sin of the flat index) instead of random normal.
"""
import os, sys
os.environ["XLA_FLAGS"] = "--xla_force_host_platform_device_count=8"
os.environ["Q38JAX_PALLAS_INTERPRET"] = "1"
os.environ.setdefault("JAX_PLATFORMS", "cpu")
_HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(_HERE, "../../src")); sys.path.insert(0, _HERE)
import jax, jax.numpy as jnp, numpy as np
from jax.sharding import Mesh, PartitionSpec as P
from q38jax import layout, reference as R, fast as Fz, config as C
from q38jax.layout import AX
from synth import synth

T = int(os.environ.get("T", 2048))
ML = int(os.environ.get("ML", 16384))
PATTERN = os.environ.get("PATTERN", "0") == "1"
mesh = Mesh(np.array(jax.devices()), ("x",))
w = jax.tree.map(lambda a: a[0], synth(layout.weight_specs(mesh, 4, 16), jax.random.key(0))["qsa"])
specs = layout.state_specs(None, ML, 4)


def pattern(shape, dtype, salt, scale=0.05):
    i = jax.lax.iota(jnp.float32, int(np.prod(shape))).reshape(shape)
    return (jnp.sin(i * 0.61803 + salt) * scale).astype(dtype)


shapes = {"kv_k": ((1, ML // 4, C.KV_ROW), C.FP8), "kv_v": ((1, ML // 4, C.KV_ROW), C.FP8),
          "kc": ((1, ML // 4, C.DIDX), C.BF16)}
if PATTERN:
    st = {k: pattern(s, d, i) for i, (k, (s, d)) in enumerate(shapes.items())}
else:
    st = {k: (jax.random.normal(jax.random.key(3 + i), s) * 0.05).astype(d)
          for i, (k, (s, d)) in enumerate(shapes.items())}
a_in = (jax.random.normal(jax.random.key(7), (T, C.H)) * 1.0).astype(C.BF16)


def rel(a, b):
    a, b = jnp.asarray(a, jnp.float32), jnp.asarray(b, jnp.float32)
    return float(jnp.max(jnp.abs(a - b)) / (jnp.max(jnp.abs(b)) + 1e-30))


def fast_fn(a_in, kv_k, kv_v, kc, c0):
    def body(a, kk, vv, cc, c0):
        tl = a.shape[0]
        pos = c0 + jax.lax.axis_index(AX) * tl + jnp.arange(tl, dtype=jnp.int32)
        return Fz.qsa_local(a, w, kk, vv, cc, 0, c0, pos)
    return jax.shard_map(body, mesh=mesh, in_specs=(P(AX), P(), P(), P(), P()),
                         out_specs=(P(AX), P(), P(), P()), check_vma=False)(a_in, kv_k, kv_v, kc, c0)


def ref_fn(a_in, kv_k, kv_v, kc, c0):
    pos = c0 + jnp.arange(T, dtype=jnp.int32)
    tok = (-1, C.NKV, C.HD)
    o, k, v, c = R.qsa_layer(a_in, w, kv_k[0].reshape(tok), kv_v[0].reshape(tok), kc[0], c0, pos)
    return o, k.reshape(-1, C.KV_ROW), v.reshape(-1, C.KV_ROW), c


# Selection exactness: test_qsa_select.py.
with jax.set_mesh(mesh):
    ff, fr = jax.jit(fast_fn), jax.jit(ref_fn)
    for c0 in (0, 1024, ML - T):
        of, kf, vf, cf = ff(a_in, st["kv_k"], st["kv_v"], st["kc"], jnp.int32(c0))
        orf, kr, vr, cr = fr(a_in, st["kv_k"], st["kv_v"], st["kc"], jnp.int32(c0))
        rows = jnp.max(jnp.abs(of.astype(jnp.float32) - orf.astype(jnp.float32)), -1)
        print(f"c0={c0} out rel={rel(of, orf):.3e} worst row={int(jnp.argmax(rows))} "
              f"k={rel(kf[0], kr):.1e} v={rel(vf[0], vr):.1e} kc={rel(cf[0], cr):.1e}")
