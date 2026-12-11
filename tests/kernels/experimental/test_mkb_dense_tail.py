# SPDX-License-Identifier: Apache-2.0
"""MKB dense layer step 7 (layers_call(moe=DENSE)'s _dense_tail + its per-tile weight region, via
layer.dense_tail_standalone) vs the served composition per rank: the served tp_all_reduce / tp_all_reduce_hier kernels,
ir_ops fused_add_rms_norm (dense_stage.ref_add_norm), fp8_split.split_e4m3_matmul (the served jax_op body) around
the activation, and the served XLA front of the next layer (ep_chain.xla_front_fn). Pallas TPU interpret over 8 CPU
devices; bitwise, plus negative controls. (The whole dense layers_call cannot run in a CPU interpreter: the old one
lacks remote semaphore signals, the TPU one lacks the attention stages' ref bitcasts; it is AOT- and TPU-checked.)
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
from vllm_torchtpu.kernels.experimental.mkb import ep_chain, layer as ly, oproj_stage  # noqa: E402
from vllm_torchtpu.models.minimax_m3 import fp8_split  # noqa: E402

N, H, I, NQ = 8, 1024, 256, 384
SW, EPS = (7.0, 1.702, 1.0), 1e-6
F32, BF16, E4M3 = jnp.float32, jnp.bfloat16, jnp.float8_e4m3fn


@dataclasses.dataclass(frozen=True)
class _Dev:
    id: int
    coords: tuple
    core_on_chip: int


TAB = np.asarray(hier.layout_table([_Dev(i, ((i // 2) % 2, (i // 2) // 2, 0), i % 2) for i in range(N)]), np.int32)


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
        return flat.all_reduce(x, r, N, 16, 8)
    return hier.all_reduce(x, r, TAB, 16, "full" if mode == "hier_full" else "ag")


def _run(t, mode, act="logistic", seed=0, perturb=None, **gkw):
    rng = np.random.default_rng(seed)
    g = lambda *s: rng.standard_normal(s).astype(np.float32)  # noqa: E731
    xa = jnp.asarray(g(N, t, H) * 0.3, BF16)
    res = jnp.broadcast_to(jnp.asarray(g(1, t, H), BF16), (N, t, H))
    nw = jnp.asarray(1 + 0.1 * g(1, H), F32)
    n2 = jnp.asarray(1 + 0.1 * g(1, H), F32)
    w1 = jnp.asarray(g(N, H, 2 * I) * 8).astype(E4M3)
    w2 = jnp.asarray(g(N, I, H) * 8).astype(E4M3)
    wq = jnp.asarray(g(N, H, NQ) * 8).astype(E4M3)
    s1 = jnp.asarray(2.0 ** rng.integers(-10, -6, (N, 2 * I)), BF16)
    s2 = jnp.asarray(2.0 ** rng.integers(-10, -6, (N, H)), BF16)
    sq = jnp.asarray(2.0 ** rng.integers(-10, -6, (N, NQ)), BF16)
    ranks = jnp.arange(N, dtype=jnp.int32).reshape(N, 1)
    mesh = Mesh(np.array(jax.devices()[:N]), ("x",))
    geom = ly.LayerGeom(t=t, h=H, nq=NQ, dense_i=I, dense_ar=mode, dense_act=act, swiglu=SW, eps=EPS,
                        dense_tn1=128, dense_tn2=256, dense_tnq=128, **gkw)
    call = ly.dense_tail_standalone(geom, interpret=True)
    stab = jnp.asarray(np.asarray(oproj_stage.scale_table()))  # the served row scale per exponent (eager)
    w1_mk = jnp.roll(w1, 1, axis=2) if perturb == "w1" else w1

    def mkb(r, xa, res, w1, s1, w2, s2, wq, sq):
        q, rr = call(r[0], jnp.asarray(TAB), xa[0], res[0], nw, s1[0].reshape(1, -1).astype(F32),
                     s2[0].reshape(1, -1).astype(F32), n2, sq[0].reshape(1, -1).astype(F32), stab, w1[0], w2[0],
                     wq[0])
        return q[None], rr[None]

    def ref(r, xa, res, w1, s1, w2, s2, wq, sq):
        x = _served_ar(xa[0], r[0], mode)
        xn, rr = D.ref_add_norm(x, res[0], nw, EPS)
        y = fp8_split.split_e4m3_matmul(xn, w1[0], s1[0])
        m = fp8_split.split_e4m3_matmul(D.ACTS[act](y, *SW), w2[0], s2[0])
        x = _served_ar(m, r[0], mode)
        q, rr = ep_chain.xla_front_fn(x, rr, n2, wq[0], sq[0], EPS)
        return q[None], rr[None]

    def run(body, w1_):
        f = jax.jit(jax.shard_map(body, mesh=mesh, in_specs=(P("x"),) * 9, out_specs=(P("x"), P("x")),
                                  check_vma=False))
        return [np.asarray(jax.lax.bitcast_convert_type(a, jnp.uint16))
                for a in f(ranks, xa, res, w1_, s1, w2, s2, wq, sq)]
    return run(mkb, w1_mk), run(ref, w1)


@pytest.mark.parametrize("t,mode", [(16, "flat"), (8, "flat"), (24, "hier_full"), (32, "hier_full"),
                                    (32, "hier_ag")])
def test_dense_tail_same_bits(t, mode):
    got, want = _run(t, mode)
    for g_, w_ in zip(got, want):
        np.testing.assert_array_equal(g_, w_)


@pytest.mark.parametrize("kw", [dict(dense_wq="reuse"), dict(act="bf16")])
def test_dense_tail_variants_same_bits(kw):
    got, want = _run(16, "flat", **kw)
    for g_, w_ in zip(got, want):
        np.testing.assert_array_equal(g_, w_)


def test_dense_tail_negctl():
    """Rolled gate_up columns on the MKB side only: qkv differs, the residual after the attention add does not
    (the post-MLP residual does)."""
    got, want = _run(16, "flat", perturb="w1")
    assert not np.array_equal(got[0], want[0])
    assert not np.array_equal(got[1], want[1])


def test_dense_tail_act_forms_differ():
    """The activation form is visible (the CPU reference with another form differs): the TPU item is real."""
    a = D.ACTS["logistic"](jnp.asarray(np.random.default_rng(1).standard_normal((16, 512)) * 3, BF16), *SW)
    b = D.ACTS["bf16"](jnp.asarray(np.random.default_rng(1).standard_normal((16, 512)) * 3, BF16), *SW)
    assert not np.array_equal(np.asarray(a, np.float32), np.asarray(b, np.float32))
