"""ws_moe_tp: the program-side MoE pieces in a 4-layer loop (stacked weights, run_scoped scratch) are bitwise equal to
chained standalone tp_stream_v5 calls."""
import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.experimental import moe_tp_stream as tps
from vllm_torchtpu.kernels.experimental.mkb import ws_moe_tp as wm

E, K, F, L = 16, 1024, 256, 4


def _fp4(shape, key):
    vals = jnp.array([0, .5, 1, 1.5, 2, 3, 4, 6, -.5, -1, -1.5, -2, -3, -4, -6], jnp.float32)
    return vals[jax.random.randint(key, shape, 0, 15)].astype(jnp.float4_e2m1fn)


def _weights():
    ks = jax.random.split(jax.random.PRNGKey(11), 4 * L)
    w1w, s1w, w2, s2 = [], [], [], []
    for l in range(L):
        a = _fp4((E, K, 2 * F), ks[4 * l])
        sa = jax.random.uniform(ks[4 * l + 1], (E, K // 128, 1, 2 * F), jnp.float32, .005, .02)
        ww, sw = tps.to_wide(a, sa)
        w1w.append(ww); s1w.append(sw)
        w2.append(_fp4((E, F, K), ks[4 * l + 2]))
        s2.append(jax.random.uniform(ks[4 * l + 3], (E, F // 128, 1, K), jnp.float32, .005, .02))
    return [jnp.stack(v) for v in (w1w, s1w, w2, s2)]


def _program(cfg, x, idc, idr, wr, w1, s1, w2, s2, borrow=False):
    t, k = x.shape
    hbm = pl.BlockSpec(memory_space=pltpu.HBM)

    def kernel(x_hbm, idc_hbm, idr_hbm, wr_hbm, w1_h, s1_h, w2_h, s2_h, o_hbm, xv, ic, ir, wv, sem, xb):
        refs = wm.MoeRefs(w1_h, s1_h, w2_h, s2_h)
        c = pltpu.make_async_copy(x_hbm, xv, sem.at[0]); c.start(); c.wait()

        def layer(l, carry):
            for src, dst in ((idc_hbm.at[l], ic), (idr_hbm.at[l], ir), (wr_hbm.at[l], wv)):
                c = pltpu.make_async_copy(src, dst, sem.at[1]); c.start(); c.wait()

            def scope(*scr_refs):
                scr = wm.MoeScr(cfg, scr_refs, x_buf=xb if borrow else None)
                num = wm.route(refs, scr, l, xv, ic, ir, wv)
                wm.prime(refs, scr, l, num)
                wm.run(refs, scr, l, num)
                wm.combine(refs, scr, l, xv, ic, wv)

            pl.run_scoped(scope, *wm.moe_scratch(cfg, borrow))
            return carry

        lax.fori_loop(0, L, layer, 0)
        c = pltpu.make_async_copy(xv, o_hbm, sem.at[0]); c.start(); c.wait()

    r = t * cfg.topk
    return pl.pallas_call(
        kernel, interpret=pltpu.InterpretParams(),
        out_shape=jax.ShapeDtypeStruct((t, k), x.dtype), in_specs=[hbm] * 8, out_specs=hbm,
        scratch_shapes=[pltpu.VMEM((t, k), x.dtype), pltpu.VMEM((r, 1), jnp.int32), pltpu.VMEM((1, r), jnp.int32),
                        pltpu.VMEM((1, r), jnp.float32), pltpu.SemaphoreType.DMA((2,)),
                        pltpu.VMEM((wm.x_rows(cfg), k), x.dtype)],
    )(x, idc, idr, wr, w1, s1, w2, s2)


@pytest.mark.parametrize("t,borrow", [(8, False), (32, False), (32, True)])
def test_period_bitwise_vs_v5(t, borrow):
    w1, s1, w2, s2 = _weights()
    ks = jax.random.split(jax.random.PRNGKey(t), 3)
    x = jax.random.normal(ks[0], (t, K), jnp.bfloat16)
    ids = jax.random.randint(ks[1], (L, t, 4), 0, E).astype(jnp.int32)
    wts = jax.random.uniform(ks[2], (L, t, 4), jnp.float32)
    cfg = wm.MoeCfg(t=t, topk=4, e=E, k=K, f=F)
    r = t * 4
    got = _program(cfg, x, ids.reshape(L, r, 1), ids.reshape(L, 1, r), wts.reshape(L, 1, r), w1, s1, w2, s2, borrow)
    ref = x
    for l in range(L):
        ref = tps.tp_stream_v5(ref, ids[l], wts[l], w1[l], s1[l], w2[l], s2[l], fuse_act="swigluoai",
                               interpret=True)
    assert float(jnp.mean(ref != 0)) > 0.9
    np.testing.assert_array_equal(np.asarray(got.astype(jnp.float32)), np.asarray(ref.astype(jnp.float32)))


def test_scratch_bytes():
    cfg = wm.MoeCfg(t=64)
    assert len(wm.moe_scratch(cfg)) == len(wm.SCRATCH_FIELDS)
    assert len(wm.moe_scratch(cfg, True)) == len(wm.SCRATCH_FIELDS) - 1
    b = wm.moe_bytes(cfg)
    assert 20 << 20 < b["total"] < 28 << 20, b
    assert wm.moe_bytes(cfg, True)["total"] == b["total"] - b["x_all"]
