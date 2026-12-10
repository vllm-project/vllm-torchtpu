# SPDX-License-Identifier: Apache-2.0
"""MKB stage machinery: L Kernel A layers in one call over stacked operands (mkb.ka_loop, fori_loop + stage.run)
vs L sequential served mega_moe calls, Pallas TPU interpret mode over 8 CPU devices. Bitwise.
Run with XLA_FLAGS=--xla_force_host_platform_device_count=8."""

import numpy as np
import pytest

jax = pytest.importorskip("jax")

import jax.numpy as jnp  # noqa: E402
from jax.sharding import Mesh  # noqa: E402
from jax.sharding import PartitionSpec as P  # noqa: E402

from vllm_torchtpu.kernels.experimental.mega_moe import kernel as mk  # noqa: E402
from vllm_torchtpu.kernels.experimental.mkb import ka_loop as kl  # noqa: E402
from vllm_torchtpu.kernels.experimental.moe_tp_dense_fp4 import pack  # noqa: E402

N, H, E, FS, IS = 8, 1024, 16, 256, 128
F32, BF16 = jnp.float32, jnp.bfloat16
NAMES = ("norm_w", "gate_w", "bias", "sh_w1", "sh_s1", "sh_w2", "sh_s2", "tw", "ts")
REP = ("norm_w", "gate_w", "bias")


@pytest.fixture(autouse=True)
def _small(monkeypatch):
    monkeypatch.setattr(mk, "SHARED_CN", 512)
    mk._build.cache_clear()
    yield
    mk._build.cache_clear()


def _layer(rng):
    g = lambda *s: rng.standard_normal(s).astype(np.float32)  # noqa: E731
    w1 = jnp.asarray(g(N, E, H, 2 * FS) * 2).astype(jnp.float4_e2m1fn)
    s1 = jnp.asarray(rng.uniform(0.002, 0.01, (N, E, H // 128, 2 * FS)), F32)
    w2 = jnp.asarray(g(N, E, FS, H) * 2).astype(jnp.float4_e2m1fn)
    s2 = jnp.asarray(rng.uniform(0.002, 0.01, (N, E, FS // 128, H)), F32)
    tw, ts = zip(*[pack(w1[r], s1[r], w2[r], s2[r]) for r in range(N)])
    return dict(norm_w=jnp.asarray(1 + 0.1 * g(H), F32), gate_w=jnp.asarray(g(E, H) * 0.05),
                bias=jnp.asarray(g(E) * 0.01),
                sh_w1=jnp.asarray(g(N, H, 2 * IS) * 64).astype(jnp.float8_e4m3fn),
                sh_s1=jnp.asarray(2.0 ** rng.integers(-12, -9, (N, 2 * IS)), BF16),
                sh_w2=jnp.asarray(g(N, IS, H) * 64).astype(jnp.float8_e4m3fn),
                sh_s2=jnp.asarray(2.0 ** rng.integers(-12, -9, (N, H)), BF16),
                tw=jnp.stack(tw), ts=jnp.stack(ts))


def _run(t, nl, seed=0, perturb=None):
    rng = np.random.default_rng(seed)
    layers = [_layer(rng) for _ in range(nl)]
    xa = jnp.asarray(rng.standard_normal((N, nl, t, H)) * 0.3, BF16)
    res = jnp.broadcast_to(jnp.asarray(rng.standard_normal((1, t, H)), BF16), (N, t, H))
    stk = {nm: jnp.stack([ly[nm] for ly in layers], axis=0 if nm in REP else 1) for nm in NAMES}
    if perturb is not None:  # negative control: one weight of the last layer changed in the stacked copy only
        stk["norm_w"] = stk["norm_w"].at[nl - 1, 0].multiply(1.5)
    mesh = Mesh(np.array(jax.devices()[:N]), ("x",))
    kw = dict(n=N, rank_axis="x", interpret=True)

    def ref_body(xa, res, *w):
        outs = []
        for li in range(nl):
            args = [w[i][li] if NAMES[i] in REP else w[i][0, li] for i in range(len(NAMES))]
            o, res = mk.mega_moe(xa[0, li], res[0], *args, None, wdma=True, gate_pre=True, **kw)
            res = res[None]
            outs.append(o)
        return jnp.stack(outs)[None], res

    def mkb_body(xa, res, *w):
        args = [w[i] if NAMES[i] in REP else w[i][0] for i in range(len(NAMES))]
        o, r = kl.ka_loop(xa[0], res[0], *args, **kw)
        return o[None], r[None]

    specs = [P("x"), P("x")] + [P() if nm in REP else P("x") for nm in NAMES]
    run = lambda body: [np.asarray(a.astype(F32)) for a in jax.jit(jax.shard_map(  # noqa: E731
        body, mesh=mesh, in_specs=tuple(specs), out_specs=(P("x"), P("x")), check_vma=False))(
            xa, res, *[stk[nm] for nm in NAMES])]
    ref_stk = {nm: jnp.stack([ly[nm] for ly in layers], axis=0 if nm in REP else 1) for nm in NAMES}
    want = [np.asarray(a.astype(F32)) for a in jax.jit(jax.shard_map(
        ref_body, mesh=mesh, in_specs=tuple(specs), out_specs=(P("x"), P("x")), check_vma=False))(
            xa, res, *[ref_stk[nm] for nm in NAMES])]
    return run(mkb_body), want


@pytest.mark.parametrize("t", [8, 16])
def test_ka_loop_bitwise(t):
    got, want = _run(t, nl=2)
    for g, w in zip(got, want):
        np.testing.assert_array_equal(g, w)


def test_ka_loop_perturbed_layer_is_caught():
    got, want = _run(8, nl=2, perturb=True)
    assert not np.array_equal(got[0][:, 1], want[0][:, 1])
    np.testing.assert_array_equal(got[0][:, 0], want[0][:, 0])
