# SPDX-License-Identifier: Apache-2.0
"""MKB drafter stage: the DSpark draft layers' TP all-reduce (tp_all_reduce / tp_all_reduce_hier body) as a stage
with its own REGULAR barrier semaphore, vs the served draft op (pallas_all_reduce._body at the served c16 env).
Pallas TPU interpreter (InterpretParams, remote DMA) over 8 CPU devices; bitwise."""

import os

os.environ.setdefault("XLA_FLAGS", "--xla_force_host_platform_device_count=8")

import dataclasses  # noqa: E402
import functools  # noqa: E402

import numpy as np  # noqa: E402
import pytest  # noqa: E402

jax = pytest.importorskip("jax")
import jax.numpy as jnp  # noqa: E402
from jax.experimental import pallas as pl  # noqa: E402
from jax.experimental.pallas import tpu as pltpu  # noqa: E402
from jax.sharding import Mesh  # noqa: E402
from jax.sharding import PartitionSpec as P  # noqa: E402

from vllm_torchtpu.kernels.collectives import tp_all_reduce as flat  # noqa: E402
from vllm_torchtpu.kernels.collectives import tp_all_reduce_hier as hier  # noqa: E402
from vllm_torchtpu.kernels.experimental.mkb import draft_stage_ar as dar  # noqa: E402

N, H = 8, 6144
ENV = dar.SERVED
# Mesh orders: identity, and a permuted one (the hier table follows the mesh).
ORDERS = [tuple(range(N)), (3, 6, 0, 5, 1, 7, 2, 4)]


@dataclasses.dataclass(frozen=True)
class _Dev:
    id: int
    coords: tuple
    core_on_chip: int


def _table(order):
    return hier.layout_table([_Dev(i, ((i // 2) % 2, (i // 2) // 2, 0), i % 2) for i in order])


@pytest.fixture
def tpu7x(monkeypatch):
    from jax._src import tpu_info
    monkeypatch.setattr(tpu_info, "get_device_kind", lambda: "TPU7x")
    monkeypatch.setattr(tpu_info, "get_num_device_cores", lambda: 1)


@pytest.fixture
def interpret(monkeypatch, tpu7x):
    if len(jax.devices()) < N:
        pytest.skip("needs 8 devices")
    monkeypatch.setattr(pl, "pallas_call", functools.partial(pl.pallas_call, interpret=pltpu.InterpretParams()))
    monkeypatch.setenv("TPU_TP_PALLAS_ALL_REDUCE_COST_MIN_ROWS", str(ENV["cost_min_rows"]))
    for m in (flat, hier):
        m._call.cache_clear()
    yield
    for m in (flat, hier):
        m._call.cache_clear()


def _served_body(tab):
    """The served draft op's per-rank body (pallas_all_reduce._make_draft_op: no qar / qdq, RH bf16)."""
    par = pytest.importorskip("vllm_torchtpu.distributed.pallas_all_reduce")
    return par._body(N, ENV["max_bytes"], "x", ENV["direct_rows"], 0, 0, None, ENV["hier_rows"], tab,
                     ENV["hier_mode"], ENV["hier_min_rows"], tab, ENV["rh_min_rows"], ENV["rh_mode"], 2, 0)


def _parts(rounds, t, seed):
    rng = np.random.default_rng(seed)
    # per-element exponents over 2^+-16: the f32 sum of 8 partials is inexact, so the summation order shows in the bits
    x = rng.standard_normal((N, rounds, t, H)) * np.exp2(rng.integers(-16, 17, (N, rounds, t, H)))
    return jnp.asarray(x, jnp.bfloat16)


def _shard(fn, mesh, n_in):
    return jax.jit(jax.shard_map(fn, mesh=mesh, in_specs=(P("x"),) * n_in, out_specs=P("x"), check_vma=False))


def _mesh(order):
    devs = jax.devices()
    return Mesh(np.array([devs[i] for i in order]), ("x",))


def _bits(a):
    return np.asarray(jax.lax.bitcast_convert_type(a, jnp.uint16))


def _served(x, order):
    """[N, L, t, H] partials -> [N, L, t, H] served draft-op sums (one served call per round)."""
    tab = _table(order)
    body = _served_body(tab)
    ranks = np.arange(N, dtype=np.int32).reshape(N, 1)
    rounds, t = x.shape[1], x.shape[2]

    def f(xr, r):
        return jnp.stack([body(xr[l], r) for l in range(rounds)])

    out = _shard(f, _mesh(order), 2)(x.reshape(N * rounds, t, H), ranks)
    return _bits(out).reshape(N, rounds, t, H)


def _staged(x, order, variant=None):
    tab = jnp.asarray(_table(order))
    rounds, t = x.shape[1], x.shape[2]
    st = dar.ar_parts(t, H, N, variant)
    ranks = np.arange(N, dtype=np.int32).reshape(N, 1)

    def f(xr, r):
        return dar.ar_standalone(st, xr, r, tab, interpret=pltpu.InterpretParams())

    out = _shard(f, _mesh(order), 2)(x.reshape(N * rounds, t, H), ranks)
    return _bits(out).reshape(N, rounds, t, H)


SERVED_VARIANT = {8: "flat", 16: "flat", 24: "hier_full", 32: "hier_full", 48: "hier_full", 64: "rh"}


@pytest.mark.parametrize("rows,want", sorted(SERVED_VARIANT.items()))
def test_served_variant(rows, want):
    assert dar.served_variant(rows, H, N, **ENV) == want


@pytest.mark.parametrize("rows", [8, 16, 24, 32, 40, 48, 56, 64, 96])
def test_served_variant_matches_dispatch(monkeypatch, rows):
    """served_variant follows pallas_all_reduce._body's routing of the draft op (the kernels stubbed)."""
    par = pytest.importorskip("vllm_torchtpu.distributed.pallas_all_reduce")
    calls = []
    monkeypatch.setattr(par.kernel, "all_reduce", lambda x, r, n, d=0, c=0: calls.append(("flat", d)) or x)
    monkeypatch.setattr(par.hier_ar, "all_reduce", lambda x, r, t, d, m: calls.append((f"hier_{m}", d)) or x)
    monkeypatch.setattr(par.rh_ar, "all_reduce", lambda x, r, t, m, p: calls.append(("rh", m)) or x)
    monkeypatch.setattr(par.lax, "psum", lambda x, a: calls.append(("psum", 0)) or x)
    monkeypatch.setenv("TPU_TP_PALLAS_ALL_REDUCE_COST_MIN_ROWS", str(ENV["cost_min_rows"]))
    _served_body(object())(np.zeros((rows, H), np.float32), None)
    assert [c[0] for c in calls] == [dar.served_variant(rows, H, N, **ENV)]


@pytest.mark.parametrize("order", ORDERS)
@pytest.mark.parametrize("t", [8, 16, 24])
def test_ar_stage_bitwise(interpret, t, order):
    """3 back-to-back rounds on the stage's one barrier semaphore, each bitwise to its served call on every rank;
    every rank holds the same bits."""
    x = _parts(3, t, seed=t)
    try:
        want = _served(x, order)
    except NotImplementedError as e:
        pytest.skip(f"interpreter without remote DMA: {e}")
    got = _staged(x, order)
    np.testing.assert_array_equal(got, want)
    assert (want == want[:1]).all()


@pytest.mark.parametrize("t", [8, 16, 24])
def test_ar_stage_fault_controls(interpret, t):
    """The bitwise test can fail: (1) partials moved between ranks (another summation order) change the bits;
    (2) at T24 the flat body (not the served two-level full) changes the bits."""
    order = ORDERS[0]
    x = _parts(2, t, seed=100 + t)
    want = _served(x, order)
    assert (_staged(x[::-1], order) != want).any()
    if t == 24:
        assert (_staged(x, order, "flat") != want).any()


def test_parts_are_served_bodies():
    for t, mp in [(8, 8), (16, 16), (24, 24), (20, 24)]:
        st = dar.ar_parts(t)
        assert st.mp == mp
        if st.variant == "flat":
            assert st.parts is flat.parts(N, mp, H)
        else:
            assert st.parts is hier.parts(mp, H, True)
    assert dar.ar_parts(16).variant == "flat" and dar.ar_parts(24).variant == "hier_full"
    with pytest.raises(NotImplementedError):
        dar.ar_parts(64)
    assert flat.BARRIER_OVERRIDE == [None]


@pytest.mark.parametrize("t", [8, 16, 24])
def test_stage_parent_has_no_barrier_semaphore(tpu7x, t):
    """The parent traces with the override: no get_barrier_semaphore in its jaxpr (else it would need a collective
    id and share the call's barrier with other stages); the served call keeps it (the check can fail)."""
    st = dar.ar_parts(t)
    tab = jnp.asarray(_table(ORDERS[0]))
    x = jax.ShapeDtypeStruct((2, t, H), jnp.bfloat16)
    text = str(jax.make_jaxpr(lambda a: dar.ar_standalone(st, a, jnp.zeros((1,), jnp.int32), tab))(x))
    assert "get_barrier_semaphore" not in text, text[:2000]
    assert "semaphore_signal" in text
    assert flat.BARRIER_OVERRIDE == [None]
    if st.hier:
        served = jax.make_jaxpr(lambda a: hier._call(st.mp, H, True)(jnp.zeros((1,), jnp.int32), tab, a))
    else:
        served = jax.make_jaxpr(lambda a: flat._call(N, st.mp, H)(jnp.zeros((1,), jnp.int32), a))
    assert "get_barrier_semaphore" in str(served(jax.ShapeDtypeStruct((st.mp, H), jnp.bfloat16)))


@pytest.mark.parametrize("t", [16, 24])
def test_harness_cases(interpret, t):
    """draft_ar_cases: the served and stage cases agree bitwise (10 rounds), and the served case is the served
    draft op."""
    from vllm_torchtpu.kernels.experimental.mkb.tools import cases as cs
    from vllm_torchtpu.kernels.experimental.mkb.tools import draft_ar_cases as dac

    cfg = cs.served(interpret=True)
    x = _parts(dac.ROUNDS, t, seed=5)
    tab = jnp.asarray(dac.id_layout_table())
    outs = []
    for make in (dac.draft_ar_served, dac.draft_ar_stage):
        case = make(t, cfg)
        assert [o.name for o in case.operands] == ["x", "tab"]
        f = jax.jit(jax.shard_map(lambda xr, tb, c=case: c.fn({"x": xr, "tab": tb})["ar"], mesh=_mesh(ORDERS[0]),
                                  in_specs=(P("x"), P()), out_specs=P("x"), check_vma=False))
        outs.append(_bits(f(x.reshape(N * dac.ROUNDS, t, H), tab)).reshape(N, dac.ROUNDS, t, H))
    np.testing.assert_array_equal(outs[0], outs[1])
    np.testing.assert_array_equal(outs[0][:, :2], _served(x[:, :2], ORDERS[0]))
