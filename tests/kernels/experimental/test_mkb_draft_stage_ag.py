# SPDX-License-Identifier: Apache-2.0
"""MKB drafter stage: the DSpark drafter's small TP all-gather (tp_all_reduce.all_gather_small, served under
TPU_TP_PALLAS_SMALL_ALL_GATHER by dspark._column_parallel) as a stage with its own REGULAR barrier semaphore, vs
the served call. Pallas TPU interpreter (InterpretParams, remote DMA) over 8 CPU devices; bitwise."""

import os

os.environ.setdefault("XLA_FLAGS", "--xla_force_host_platform_device_count=8")

import numpy as np  # noqa: E402
import pytest  # noqa: E402

jax = pytest.importorskip("jax")
import jax.numpy as jnp  # noqa: E402
from jax.experimental import pallas as pl  # noqa: E402
from jax.experimental.pallas import tpu as pltpu  # noqa: E402
from jax.sharding import Mesh  # noqa: E402
from jax.sharding import PartitionSpec as P  # noqa: E402

from vllm_torchtpu.kernels.collectives import tp_all_reduce as tar  # noqa: E402
from vllm_torchtpu.kernels.experimental.mkb import draft_stage_ag as dsa  # noqa: E402

N = 8
COLS = 6144 // N  # the drafter fc's column block per rank (hidden 6144 at TP8)


def _mesh():
    if len(jax.devices()) < N:
        pytest.skip("needs 8 devices")
    return Mesh(np.array(jax.devices()[:N]), ("x",))


def _ranks(shift=0):
    return jnp.asarray((np.arange(N, dtype=np.int32) + shift) % N).reshape(N, 1)


def _run(body, x, ranks, n_out=1):
    f = jax.jit(jax.shard_map(body, mesh=_mesh(), in_specs=(P("x"), P("x")), out_specs=(P("x"),) * n_out,
                              check_vma=False))
    got = f(x, ranks)
    return [np.asarray(g).view(np.uint8) for g in got]


def _x(rows, shape, dtype, seed):
    rng = np.random.default_rng(seed)
    return jnp.asarray(rng.standard_normal((N * rows, *shape)) * 3, dtype)


def _served(ip):
    return lambda x, r: (tar.all_gather_small(x, r, N, interpret=ip),)


def _staged(ip):
    return lambda x, r: (dsa.gather_rows(x, r, N, interpret=ip),)


@pytest.mark.parametrize("rows,shape,dtype", [(8, (COLS,), jnp.bfloat16), (16, (COLS,), jnp.bfloat16),
                                              (24, (COLS,), jnp.bfloat16), (32, (COLS,), jnp.bfloat16),
                                              (5, (3,), jnp.float32), (24, (1,), jnp.float32)])
def test_all_gather_stage_bitwise(rows, shape, dtype):
    x = _x(rows, shape, dtype, rows)
    ip = pltpu.InterpretParams()
    try:
        want = _run(_served(ip), x, _ranks())[0]
    except NotImplementedError as e:
        pytest.skip(f"interpreter without remote DMA: {e}")
    got = _run(_staged(ip), x, _ranks())[0]
    np.testing.assert_array_equal(got, want)
    # the served call is the concatenation in rank order on every rank (the test's own oracle)
    xs = np.asarray(x).view(np.uint8)
    np.testing.assert_array_equal(want.reshape(N, -1), np.tile(xs.reshape(1, -1), (N, 1)))


@pytest.mark.parametrize("t", [8, 24])
def test_drafter_column_join_bitwise(t):
    """The drafter's whole fc join (`tp_all_gather(part, dim=-1)`): stage + column join == served + column join,
    and == the column concatenation of the ranks' blocks."""
    x = _x(t, (COLS,), jnp.bfloat16, 100 + t)
    ip = pltpu.InterpretParams()

    def served(p, r):
        return (dsa.column_join(tar.all_gather_small(p, r, N, interpret=ip), p.shape, N),)

    def staged(p, r):
        return (dsa.column_join(dsa.gather_rows(p, r, N, interpret=ip), p.shape, N),)

    want = _run(served, x, _ranks())[0]
    got = _run(staged, x, _ranks())[0]
    np.testing.assert_array_equal(got, want)
    blocks = np.asarray(x).reshape(N, t, COLS)
    joined = np.concatenate(list(blocks), axis=-1).view(np.uint8)
    np.testing.assert_array_equal(want.reshape(N, -1), np.tile(joined.reshape(1, -1), (N, 1)))


def _drop_first_tile(parts):
    """A faulty stage body: the served body, then the first sublane tile of rank 0's block in out lost (zeroed).
    (A wrong rank scalar is not a usable fault: the copies then miss their peers and the waits never return.)"""
    kern, rows = parts["kern"], 32 // (8 * parts["out_shape"].dtype.itemsize) * 8

    def faulty(rank_ref, x_ref, out_ref, *scratch):
        kern(rank_ref, x_ref, out_ref, *scratch)
        out_ref[pl.ds(0, rows)] = jnp.zeros((rows, out_ref.shape[1]), out_ref.dtype)
    return dict(parts, kern=faulty)


def test_all_gather_stage_fault_control():
    """The comparison can fail: a stage body that loses one tile of the gathered rows differs from the served
    call; so does the stage on an input perturbed on one rank."""
    x = _x(8, (COLS,), jnp.bfloat16, 7)
    ip = pltpu.InterpretParams()
    want = _run(_served(ip), x, _ranks())[0]

    def faulty(p, r):
        out = dsa.ag_standalone(_drop_first_tile(dsa.ag_parts(p, r, N)), interpret=ip)
        return (tar.gather_unview(out, p.shape, N),)
    assert (_run(faulty, x, _ranks())[0] != want).any()
    bad = x.at[3 * 8].add(1.0)
    assert (_run(_staged(ip), bad, _ranks())[0] != want).any()


def test_two_gather_stages_in_one_parent():
    """Two gather stages back to back in one parent, each with its own REGULAR barrier: both bitwise to two served
    calls (the barrier counts of one stage cannot complete the other's)."""
    xa = _x(8, (COLS,), jnp.bfloat16, 11)
    ip = pltpu.InterpretParams()
    mesh = _mesh()

    def served(a, r):
        b = a * 2 + 1
        return tar.all_gather_small(a, r, N, interpret=ip), tar.all_gather_small(b, r, N, interpret=ip)

    def staged(a, r):
        b = a * 2 + 1
        pa, pb = dsa.ag_parts(a, r, N), dsa.ag_parts(b, r, N)
        vmem = pl.BlockSpec(memory_space=pltpu.VMEM)

        def parent(rank_ref, xa_ref, xb_ref, oa_ref, ob_ref, sem_a, sem_b):
            dsa.ag_run(pa, rank_ref, xa_ref, oa_ref, sem_a)
            dsa.ag_run(pb, rank_ref, xb_ref, ob_ref, sem_b)

        oa, ob = pl.pallas_call(
            parent,
            grid_spec=pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=1, in_specs=[vmem, vmem], out_specs=[vmem, vmem],
                scratch_shapes=[pltpu.SemaphoreType.REGULAR(()), pltpu.SemaphoreType.REGULAR(())]),
            out_shape=[pa["out_shape"], pb["out_shape"]],
            compiler_params=pltpu.CompilerParams(collective_id=None),
            interpret=ip,
        )(*pa["scalars"], *pa["inputs"], *pb["inputs"])
        return tar.gather_unview(oa, a.shape, N), tar.gather_unview(ob, b.shape, N)

    del mesh
    want = _run(served, xa, _ranks(), n_out=2)
    got = _run(staged, xa, _ranks(), n_out=2)
    for g, w in zip(got, want):
        np.testing.assert_array_equal(g, w)


_CASES = "vllm_torchtpu.kernels.experimental.mkb.tools.draft_cases_ag"


def _mb_pair(capsys):
    import json

    from vllm_torchtpu.kernels.experimental.mkb.tools import mb
    mb.main(["--smoke", "--tokens", "8", "--arms", f"{_CASES}:draft_ag_served,{_CASES}:draft_ag_stage",
             "--pairs", "draft_ag_served:draft_ag_stage"])
    recs = [json.loads(ln[3:]) for ln in capsys.readouterr().out.splitlines() if ln.startswith("MB {")]
    assert all("err" not in r for r in recs), recs
    return [r for r in recs if "pair" in r][0]


def test_harness_cases_smoke_bitwise(capsys):
    """The harness plug-ins (mb --smoke: 2 CPU devices, interpret): served vs stage case, bitwise."""
    pair = _mb_pair(capsys)
    assert pair["bitwise"], pair


def test_harness_cases_negctl(capsys, monkeypatch):
    """The harness pair can fail: the stage case with a body that loses one tile of the gathered rows differs."""
    orig = dsa.ag_parts
    monkeypatch.setattr(dsa, "ag_parts", lambda x, rank, n: _drop_first_tile(orig(x, rank, n)))
    pair = _mb_pair(capsys)
    assert not pair["bitwise"], pair


def test_ag_parts_is_served_body():
    x = jnp.zeros((24, COLS), jnp.bfloat16)
    parts = dsa.ag_parts(x, jnp.zeros((1, 1), jnp.int32), N)
    m, w = tar.gather_view(x.size, 2)
    assert parts["kern"] is tar._gather_parts(N, m)[0]
    assert parts["inputs"][0].shape == (m, w) and parts["out_shape"].shape == (N * m, w)
    assert parts["scalars"][0].shape == (1,) and parts["scalars"][0].dtype == jnp.int32
    assert tar.GATHER_BARRIER_OVERRIDE == [None]


def _jaxpr(fn, x):
    f = jax.shard_map(fn, mesh=_mesh(), in_specs=(P("x"), P("x")), out_specs=P("x"), check_vma=False)
    return str(jax.make_jaxpr(f)(x, _ranks()))


def test_stage_parent_has_no_barrier_semaphore():
    """The parent traces with the override: no get_barrier_semaphore in its jaxpr (else it would need a collective
    id and share the call's barrier with other stages), while the served call (positive control for the check)
    has it."""
    x = jnp.zeros((N * 16, COLS), jnp.bfloat16)
    staged = _jaxpr(lambda p, r: dsa.gather_rows(p, r, N), x)
    served = _jaxpr(lambda p, r: tar.all_gather_small(p, r, N), x)
    assert "get_barrier_semaphore" not in staged
    assert "get_barrier_semaphore" in served
    assert tar.GATHER_BARRIER_OVERRIDE == [None]
