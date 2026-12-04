import jax, jax.numpy as jnp, numpy as np, ml_dtypes
from jax.experimental import pallas as pl
B11, FN = jnp.float8_e4m3b11fnuz, jnp.float8_e4m3fn
for name, d, top in (("b11", B11, 30.0), ("fn", FN, 448.0)):
    v = np.linspace(top * 0.97, top * 1.08, 8 * 128).astype(np.float32)
    v = np.concatenate([v, -v]).reshape(16, 128)
    xb = jnp.asarray(v, jnp.bfloat16)
    want = np.asarray(xb).astype(np.float32).astype(ml_dtypes.float8_e4m3b11fnuz if name == "b11" else ml_dtypes.float8_e4m3fn)
    def k(x_ref, o_ref):
        o_ref[...] = x_ref[...].astype(d)
    mos = jax.jit(pl.pallas_call(k, out_shape=jax.ShapeDtypeStruct(v.shape, d)))(xb)
    xla = jax.jit(lambda a: a.astype(d))(xb)
    xs = np.asarray(xb).astype(np.float32).ravel()
    for tag, got in (("XLA", xla), ("MOSAIC", mos)):
        g = np.asarray(got.astype(jnp.float32)).ravel()
        uniq = {}
        for xi, gi in zip(xs, g):
            uniq.setdefault(round(float(xi), 4), float(gi))
        sample = sorted(uniq.items())
        print(f"{tag} {name}: x->q near max: " + ", ".join(f"{a:g}->{b:g}" for a, b in sample[len(sample)//2::max(1, len(sample)//24)]), flush=True)
    print(f"ml_dtypes {name}: " + ", ".join(f"{a:g}->{float(b):g}" for a, b in list(zip(xs, want.astype(np.float32).ravel()))[::64][:16]), flush=True)
