"""FFN body (expert_ffn_blockscale) in Mosaic and in XLA: e4m3fn vs e4m3b11fnuz vs f32."""
import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental import pallas as pl

from vllm_torchtpu.kernels.fused_moe.v2.kernel import _widen_fp4, expert_ffn_blockscale, rowquant_fp8

B11, FN = jnp.float8_e4m3b11fnuz, jnp.float8_e4m3fn
H, I, R, QB = 1024, 1024, 256, 512
rng = np.random.default_rng(1)
w1w = jnp.asarray(rng.integers(0, 2**32, (H // 8, 2 * I), dtype=np.uint64).astype(np.uint32))
w2w = jnp.asarray(rng.integers(0, 2**32, (I // 8, H), dtype=np.uint64).astype(np.uint32))
s1 = jnp.asarray(rng.uniform(0.002, 0.004, (H // QB, 2 * I)).astype(np.float32))
s2 = jnp.asarray(rng.uniform(0.002, 0.004, (I // QB, H)).astype(np.float32))


def widen_call(words, d):
    def k(w_ref, o_ref):
        o_ref[...] = _widen_fp4(w_ref[...], False, d)

    return pl.pallas_call(k, out_shape=jax.ShapeDtypeStruct((words.shape[0] * 8, words.shape[1]), d))(words)


W1 = {d: widen_call(w1w, d) for d in (FN, B11)}
W2 = {d: widen_call(w2w, d) for d in (FN, B11)}
w1f = np.asarray(W1[FN].astype(jnp.float32))
w2f = np.asarray(W2[FN].astype(jnp.float32))
assert np.array_equal(w1f, np.asarray(W1[B11].astype(jnp.float32))), "widen mismatch"
w1d = (w1f.reshape(H // QB, QB, 2 * I) * np.asarray(s1)[:, None, :]).reshape(H, 2 * I)
w2d = (w2f.reshape(I // QB, QB, H) * np.asarray(s2)[:, None, :]).reshape(I, H)

for outl in (False, True):
    x = rng.standard_normal((R, H)).astype(np.float32) / 10
    if outl:
        x[:, rng.choice(H, 8, replace=False)] *= 30
    xb = jnp.asarray(x, jnp.bfloat16)
    x32 = np.asarray(xb).astype(np.float64)
    a1 = x32 @ w1d
    silu = a1[:, :I] / (1 + np.exp(-a1[:, :I]))
    ref = (silu * a1[:, I:]) @ w2d

    for name, d in (("fn", FN), ("b11", B11)):
        xq, xs = rowquant_fp8(xb, dtype=d)
        xs = xs.reshape(R, 1)

        def body(xq_v, xs_v, w1_get, w2_get, s1_v, s2_v):
            acc2, ms = expert_ffn_blockscale(xq_v, xs_v, w1_get, w2_get, s1_v, s2_v, qb=QB, act_fn="silu")
            return acc2 if ms is None else acc2 * ms

        def k(xq_ref, xs_ref, w1_ref, w2_ref, s1_ref, s2_ref, o_ref):
            def w1b(b, n0, n1):
                return _widen_fp4(w1_ref[pl.ds(b * QB // 8, QB // 8), pl.ds(n0, n1 - n0)], False, d)

            def w2b(b, n0, n1):
                return _widen_fp4(w2_ref[pl.ds(b * QB // 8, QB // 8), pl.ds(n0, n1 - n0)], False, d)

            o_ref[...] = body(xq_ref[...], xs_ref[...], w1b, w2b, s1_ref[...], s2_ref[...])

        mos = np.asarray(jax.jit(pl.pallas_call(k, out_shape=jax.ShapeDtypeStruct((R, H), jnp.float32)))(xq, xs, w1w, w2w, s1, s2), np.float64)

        W1d, W2d = W1[d], W2[d]

        @jax.jit
        def xla(xq_v, xs_v, s1_v, s2_v):
            return body(xq_v, xs_v, lambda b, n0, n1: W1d[b * QB:(b + 1) * QB, n0:n1],
                        lambda b, n0, n1: W2d[b * QB:(b + 1) * QB, n0:n1], s1_v, s2_v)

        xl = np.asarray(xla(xq, xs, s1, s2), np.float64)
        for tag, y in (("MOSAIC", mos), ("XLA", xl)):
            print(f"FFN outliers={outl} {tag:6s} {name:3s}: rel_l2 vs f32 = {np.linalg.norm(y - ref) / np.linalg.norm(ref):.5f} "
                  f"worst_row = {np.max(np.linalg.norm(y - ref, axis=1) / np.linalg.norm(ref, axis=1)):.4f}", flush=True)
        # input quant error alone
        xqd = np.asarray(xq.astype(jnp.float32), np.float64) * np.asarray(xs, np.float64)
        print(f"FFN outliers={outl} xquant {name}: rel_l2 = {np.linalg.norm(xqd - x32) / np.linalg.norm(x32):.5f}", flush=True)
