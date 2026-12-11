# SPDX-License-Identifier: Apache-2.0
"""MKB dense segment: L dense layers (AR -> add + norm -> split-e4m3 MLP -> AR) in one call over stacked operands
(dense_stage.dense_loop) vs the served composition per layer (tp_all_reduce / tp_all_reduce_hier calls + the served
norm and MLP math), Pallas TPU interpret over 8 CPU devices. Bitwise.
Run with XLA_FLAGS=--xla_force_host_platform_device_count=8."""

import dataclasses
import functools

import numpy as np
import pytest

jax = pytest.importorskip("jax")

import jax.numpy as jnp  # noqa: E402
from jax.experimental import pallas as pl  # noqa: E402
from jax.experimental.pallas import tpu as pltpu  # noqa: E402
from jax.sharding import Mesh  # noqa: E402
from jax.sharding import PartitionSpec as P  # noqa: E402

from vllm_torchtpu.kernels.collectives import tp_all_reduce as flat  # noqa: E402
from vllm_torchtpu.kernels.collectives import tp_all_reduce_hier as hier  # noqa: E402
from vllm_torchtpu.kernels.experimental.mkb import dense_stage as D  # noqa: E402

N, H, I = 8, 1024, 256
LIM, ALPHA, BETA, EPS = 7.0, 1.702, 1.0, 1e-6
F32, BF16 = jnp.float32, jnp.bfloat16


@dataclasses.dataclass(frozen=True)
class _Dev:
    id: int
    coords: tuple
    core_on_chip: int


TAB = hier.layout_table([_Dev(i, ((i // 2) % 2, (i // 2) // 2, 0), i % 2) for i in range(N)])


@pytest.fixture(autouse=True)
def _interp(monkeypatch):
    if len(jax.devices()) < N:
        pytest.skip("needs XLA_FLAGS=--xla_force_host_platform_device_count=8")
    for m in (hier, flat):
        monkeypatch.setattr(m.pl, "pallas_call", functools.partial(pl.pallas_call, interpret=pltpu.InterpretParams()))
    hier._call.cache_clear()
    flat._call.cache_clear()
    yield
    hier._call.cache_clear()
    flat._call.cache_clear()


def _served_ar(x, r, mode):
    if mode == "flat":
        return flat.all_reduce(x, r, N, 16)
    return hier.all_reduce(x, r, TAB, 16, "full" if mode == "hier_full" else "ag")


def _stacks(rng, nl):
    g = lambda *s: rng.standard_normal(s).astype(np.float32)  # noqa: E731
    return dict(
        nw=jnp.asarray(1 + 0.1 * g(nl, H), F32),
        w1=jnp.asarray(g(N, nl, H, 2 * I) * 8).astype(jnp.float8_e4m3fn),
        s1=jnp.asarray(2.0 ** rng.integers(-10, -6, (N, nl, 2 * I)), BF16),
        w2=jnp.asarray(g(N, nl, I, H) * 8).astype(jnp.float8_e4m3fn),
        s2=jnp.asarray(2.0 ** rng.integers(-10, -6, (N, nl, H)), BF16))


def _run(t, nl, mode, seed=0, perturb=False, xp=(False, True)):
    rng = np.random.default_rng(seed)
    w = _stacks(rng, nl)
    xa = jnp.asarray(rng.standard_normal((N, nl, t, H)) * 0.3, BF16)
    res = jnp.broadcast_to(jnp.asarray(rng.standard_normal((1, t, H)), BF16), (N, t, H))
    ranks = jnp.arange(N, dtype=jnp.int32).reshape(N, 1)
    mesh = Mesh(np.array(jax.devices()[:N]), ("x",))
    nw_mk = w["nw"].at[nl - 1, 0].multiply(1.5) if perturb else w["nw"]

    def ref_body(xa, res, r, nw, w1, s1, w2, s2):
        outs, res = [], res[0]
        for li in range(nl):
            x = _served_ar(xa[0, li], r[0], mode)
            normed, res = D.ref_add_norm(x, res, nw[li], EPS)
            m = D.ref_mlp(normed, w1[0, li], s1[0, li], w2[0, li], s2[0, li], LIM, ALPHA, BETA)
            outs.append(_served_ar(m, r[0], mode))
        return jnp.stack(outs)[None], res[None]

    def mkb_body(xa, res, r, nw, w1, s1, w2, s2):
        o, rr = D.dense_loop(xa[0], res[0], nw, w1[0], s1[0], w2[0], s2[0], r[0], TAB, n=N, ar=mode, eps=EPS,
                             limit=LIM, alpha=ALPHA, beta=BETA, tn1=128, tn2=256, xp_norm=xp[0],
                             xp_act=xp[1], interpret=True)
        return o[None], rr[None]

    specs = (P("x"), P("x"), P("x"), P(), P("x"), P("x"), P("x"), P("x"))
    run = lambda body, nw: [np.asarray(jax.lax.bitcast_convert_type(a, jnp.uint16)) for a in jax.jit(  # noqa: E731
        jax.shard_map(body, mesh=mesh, in_specs=specs, out_specs=(P("x"), P("x")), check_vma=False))(
            xa, res, ranks, nw, w["w1"], w["s1"], w["w2"], w["s2"])]
    return run(mkb_body, nw_mk), run(ref_body, w["nw"])


@pytest.mark.parametrize("t,mode", [(16, "flat"), (8, "flat"), (32, "hier_full"), (24, "hier_ag")])
def test_dense_loop_same_bits(t, mode):
    got, want = _run(t, 3, mode)
    for g, w_ in zip(got, want):
        np.testing.assert_array_equal(g, w_)


@pytest.mark.parametrize("xp", [(False, False), (True, True)])
def test_dense_loop_xp_boundaries_matter(xp):
    """The reference composes the served ops under one jit: XLA (CPU) keeps the norm's bf16 rounding but drops the
    activation's last rounding into the down split's f32 upcast, so only xp=(False, True) matches; the other arms
    differ (the boundary choice is visible, not a no-op). Which one serving takes on TPU is the dense probe's call."""
    got, want = _run(16, 1, "flat", xp=xp)
    assert not np.array_equal(got[0], want[0])
    np.testing.assert_array_equal(got[1], want[1])


def test_dense_loop_negctl():
    """A changed norm weight of the last layer (stacked copy only) changes its output: the loop indexes layers."""
    got, want = _run(16, 3, "flat", perturb=True)
    np.testing.assert_array_equal(got[0][:, :2], want[0][:, :2])
    assert not np.array_equal(got[0][:, 2], want[0][:, 2])
