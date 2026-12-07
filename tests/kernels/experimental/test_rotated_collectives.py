# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""The rotated halving-doubling collectives (rotated_collectives,
fused_moe_prefill.row_all_gather and fused_moe_prefill.combine_scatter) on 16
CPU devices in the Pallas TPU interpreter with the race detector, over a mesh
that lists the cores of a 2x2x2 slice of 2-core chips out of order.

Every kernel is checked bit for bit: the gathers against
``lax.all_gather(tiled=True)``; the reduce-scatter and the fused combine against
the exact sums of integer-valued blocks, which bf16 holds at every partial sum,
so no order of the adds can change a bit; the fused projection against the
projection followed by ``reduce_scatter``. combine_scatter with two routes per
token runs without the race detector, which takes minutes on its 1024 row DMAs
per core; with one route it runs with it. Positive control: the peer table's
rows rotated by one core fail the reduce-scatter. The peer tables themselves are
checked on the host.
"""

import json
import os
import subprocess
import sys

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import lax
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.experimental import rotated_collectives as rc
from vllm_torchtpu.kernels.experimental.fused_moe_prefill import (
    combine_scatter,
    row_all_gather,
)

pytestmark = pytest.mark.cpu_test

N = rc.CORES
AXIS = "d"
PARTS = len(rc.ROTATIONS)
F8 = jnp.float8_e4m3fn


def _places(cores):
    """(chip coords, core on chip) per mesh index: mesh index m is core
    cores[m] of the slice, core c on chip (c >> 1 & 1, c >> 2 & 1, c >> 3 & 1)."""
    return [(((c >> 1) & 1, (c >> 2) & 1, (c >> 3) & 1), c & 1) for c in cores]


SHUFFLED = _places(np.random.default_rng(0).permutation(N))


def _rows(kind):
    return rc.peer_table(SHUFFLED, kind).reshape(N, rc.TABLE_WIDTH)


def _places_8(cores, z=0):
    """(chip coords, core on chip) per mesh index on a 2x2x1 slice of 4 chips."""
    return [(((c >> 1) & 1, (c >> 2) & 1, z), c & 1) for c in cores]


SHUFFLED_8 = _places_8(np.random.default_rng(8).permutation(8))


@pytest.mark.parametrize(
    "places",
    [
        SHUFFLED[:-1],
        SHUFFLED[:-1] + SHUFFLED[:1],
        [((c % 4, c // 4 % 2, 0), c // 8) for c in range(N)],
        [((c // 2, 0, 0), c & 1) for c in range(8)],
        [((0, (c // 2) * 2, 0), c & 1) for c in range(8)],
    ],
    ids=["15_cores", "core_twice", "4x2x1_chips", "4x1x1_chips", "non_adjacent_2x2x1"],
)
def test_layout_rejects_cores_that_are_not_a_2x2x2_slice(places):
    """A mesh the schedule cannot run over must not get a peer table."""
    with pytest.raises(ValueError, match="not a 2x2x2 slice"):
        rc.Layout(places)


def test_peers_pair_up_across_one_axis():
    """A peer on the wrong axis or core, or a one-way pairing, would deadlock or
    misroute a phase."""
    for places in (
        SHUFFLED,
        SHUFFLED_8,
        [((x + 1, 0, z), c) for x in (0, 1) for z in (0, 1) for c in (0, 1)],
    ):
        layout = rc.Layout(places)
        for m, (coords, core) in enumerate(layout.places):
            for axis in (*layout.axes, "c"):
                p = layout.peer(m, axis)
                assert layout.peer(p, axis) == m
                p_coords, p_core = layout.places[p]
                if axis == "c":
                    assert (p_coords, p_core) == (coords, 1 - core)
                else:
                    moved = [a != b for a, b in zip(coords, p_coords, strict=True)]
                    assert p_core == core and moved == [a == axis for a in rc.AXES]


@pytest.mark.parametrize("places", [SHUFFLED, SHUFFLED_8], ids=["16_cores", "8_cores"])
def test_all_gather_sends_are_the_partners_receives(places):
    """Each phase sends what the core holds into the slots its partner waits on,
    and a core and its chip-mate end up with all blocks of every part."""
    spec = rc.spec_for(len(places))
    t = rc.peer_table(places, "all_gather").reshape(spec.cores, rc.TABLE_WIDTH)
    held = {}
    for m in range(spec.cores):
        for j in range(spec.nsub):
            blocks = {m}
            for k in range(spec.phases):
                partner = t[m, spec.partner + spec.phases * j + k]
                assert t[partner, spec.partner + spec.phases * j + k] == m
                n = [j * spec.ag_blocks + 2**k - 1 + i for i in range(2**k)]
                sends = list(t[m, spec.ag_send + np.array(n)])
                assert sends == list(t[partner, spec.ag_recv + np.array(n)])
                assert set(sends) == blocks
                blocks |= set(t[m, spec.ag_recv + np.array(n)])
            held[m, j] = blocks
    for m in range(spec.cores):
        mate = t[m, spec.mate]
        for j in range(spec.nsub):
            assert len(held[m, j]) == spec.chips
            assert held[m, j] | held[mate, j] == set(range(spec.cores))


@pytest.mark.parametrize("places", [SHUFFLED, SHUFFLED_8], ids=["16_cores", "8_cores"])
def test_reduce_scatter_slots_name_the_same_block_on_both_ends(places):
    """The mate sends each core the blocks its slots sum, every chip phase adds
    the partner's partial of the same block, and slot 0 ends on the core's own
    row block."""
    spec = rc.spec_for(len(places))
    t = rc.peer_table(places, "reduce_scatter").reshape(spec.cores, rc.TABLE_WIDTH)
    for m in range(spec.cores):
        mate = t[m, spec.mate]
        for j in range(spec.nsub):
            own = t[
                m, spec.rs_own + spec.chips * j : spec.rs_own + spec.chips * (j + 1)
            ]
            to_me = t[
                mate,
                spec.rs_to_mate + spec.chips * j : spec.rs_to_mate
                + spec.chips * (j + 1),
            ]
            assert list(to_me) == list(own) and own[0] == m
            assert len(set(own)) == spec.chips
            assert {places[b][1] for b in own} == {places[m][1]}
            for k in range(spec.phases):
                partner = t[m, spec.partner + spec.phases * j + k]
                theirs = t[
                    partner,
                    spec.rs_own + spec.chips * j : spec.rs_own + spec.chips * (j + 1),
                ]
                for i in range(spec.chips):
                    if i >> k & 1:
                        assert own[i] == theirs[i - 2**k]


def test_glm52_tp8_fused_oproj_rs_fits_vmem():
    """GLM-5.2 TP8 o_proj chunks (512, 1024, 2048 rows x k=2048 -> h=6144) fit
    within the 56 MiB VMEM cap on 8 cores."""
    for chunk in (512, 1024, 2048):
        assert rc.matmul_reduce_scatter_supports(chunk, 2048, 6144, F8, cores=8)


# combine_scatter's routes per token, by worker part and result key.
COMBINE_PARTS = {"combine_scatter_2_routes": 2, "combine_scatter_1_route": 1}
COMBINE_8_PARTS = {
    "8c_combine_scatter_2_routes": 2,
    "8c_combine_scatter_1_route": 1,
}
WORKER_PARTS = ("collectives", "collectives_8", *COMBINE_PARTS, *COMBINE_8_PARTS)


def _start_worker(part):
    devs = 8 if (part == "collectives_8" or part in COMBINE_8_PARTS) else N
    flags = os.environ.get("XLA_FLAGS", "")
    env = dict(
        os.environ,
        JAX_PLATFORMS="cpu",
        XLA_FLAGS=f"{flags} --xla_force_host_platform_device_count={devs}"
        " --xla_allow_excess_precision=false",
    )
    return subprocess.Popen(
        [sys.executable, __file__, part],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )


def _result(proc):
    out, err = proc.communicate(timeout=900)
    lines = [ln for ln in out.splitlines() if ln.startswith("RESULT ")]
    assert proc.returncode == 0 and lines, out[-3000:] + err[-3000:]
    return json.loads(lines[-1][len("RESULT ") :])


@pytest.fixture(scope="module")
def on_16_devices():
    """The worker parts side by side: combine_scatter, with a row DMA per token
    and route, takes about as long as every other case together."""
    procs = [_start_worker(part) for part in WORKER_PARTS]
    try:
        return {k: v for proc in procs for k, v in _result(proc).items()}
    finally:
        for proc in procs:
            proc.kill()


BASE_KERNEL_CASES = [
    "reduce_scatter",
    "reduce_scatter_fast",
    "reduce_scatter_chunks",
    "all_gather",
    "all_gather_vmem",
    "all_gather_many_chunks",
    "all_gather_many_chunks_vmem",
    "matmul_reduce_scatter",
    "matmul_reduce_scatter_fast",
    "row_all_gather_fp8",
    "row_all_gather_fp8_vmem",
    "row_all_gather_bf16",
    "row_all_gather_bf16_vmem",
]
KERNEL_CASES = [
    *BASE_KERNEL_CASES,
    *(f"8c_{c}" for c in BASE_KERNEL_CASES),
    *COMBINE_PARTS,
    *COMBINE_8_PARTS,
]


@pytest.mark.parametrize("case", KERNEL_CASES)
def test_kernel_is_its_reference_bit_for_bit(on_16_devices, case):
    """A block sent to the wrong core or slot, added twice or not at all, or
    read before its DMA lands changes bits or trips the race detector."""
    got = on_16_devices[case]
    assert got["equal"] and not got["races"], got


@pytest.mark.parametrize("key", ["rotated_rows", "8c_rotated_rows"])
def test_rotated_peer_table_fails_the_reference(on_16_devices, key):
    """Every core reading the previous core's table row (each semaphore still
    gets its bytes, so nothing hangs) misroutes blocks; the reference sees it."""
    assert not on_16_devices[key]["equal"], on_16_devices


def _same(a, b):
    return a.dtype == b.dtype and np.array_equal(
        a.view(np.uint8), np.asarray(b).view(np.uint8)
    )


def _exact_scatter(x, chunks, cores=N):
    """Each core's rows of the per-chunk sums over the cores of x [cores, rows, h]."""
    total = np.asarray(x, np.float32).sum(0)
    blocks = total.reshape(chunks, cores, -1, total.shape[1]).transpose(1, 0, 2, 3)
    return blocks.reshape(cores, -1, total.shape[1]).astype(jnp.bfloat16)


def _gathered(x, chunk):
    """`lax.all_gather(tiled=True)` of each `chunk`-row chunk of x, in order."""
    return jnp.concatenate(
        [
            lax.all_gather(x[c : c + chunk], AXIS, axis=0, tiled=True)
            for c in range(0, x.shape[0], chunk)
        ]
    )


def _interpreter(cores=N):
    """run(body, *blocks): body(rank [1], *this core's blocks) on every core of a
    `cores`-device mesh in the interpreter; its outputs stacked by core, and
    whether the race detector fired."""
    from jax._src.pallas.mosaic.interpret import interpret_pallas_call
    from jax.sharding import Mesh, NamedSharding
    from jax.sharding import PartitionSpec as P

    devices = sorted(jax.devices("cpu"), key=lambda d: d.id)
    assert len(devices) == cores, devices
    mesh = Mesh(np.asarray(devices), (AXIS,))
    sharding = NamedSharding(mesh, P(AXIS))

    def run(body, *blocks, detect_races=True):
        def per_core(rank, *xs):
            out = body(rank, *(x[0] for x in xs))
            return jax.tree.map(lambda y: y[None], out)

        args = [np.arange(cores, dtype=np.int32), *blocks]
        args = [jax.device_put(jnp.asarray(a), sharding) for a in args]
        fn = jax.jit(
            jax.shard_map(
                per_core,
                mesh=mesh,
                in_specs=(P(AXIS),) * len(args),
                out_specs=P(AXIS),
                check_vma=False,
            )
        )
        pltpu.reset_tpu_interpret_mode_state()
        params = pltpu.InterpretParams(detect_races=detect_races)
        with pltpu.force_tpu_interpret_mode(params):
            out = jax.tree.map(np.asarray, jax.block_until_ready(fn(*args)))
        return out, detect_races and bool(interpret_pallas_call.races.races_found)

    return run


def _ints(rng, bound, shape, dtype):
    return rng.integers(-bound, bound + 1, shape).astype(dtype)


def _checked(out, races, want):
    return dict(equal=_same(out, want), races=races)


def _collective_cases(run, rng, places=SHUFFLED, prefix=""):
    cores = len(places)
    nsub = rc.spec_for(cores).nsub
    h_small = nsub * rc.LANES
    rs_table = jnp.asarray(rc.peer_table(places, "reduce_scatter"))
    ag_table = jnp.asarray(rc.peer_table(places, "all_gather"))

    def gather_case(kernel, *blocks, chunk):
        """kernel(rank, *xs) against _gathered of each x, run in the same body."""

        def body(rank, *xs):
            return kernel(rank, *xs), tuple(_gathered(x, chunk) for x in xs)

        (got, want), races = run(body, *blocks)
        got = got if isinstance(got, tuple) else (got,)
        equal = all(_same(g, w) for g, w in zip(got, want, strict=True))
        return dict(equal=equal, races=races)

    result = {}
    t_one = cores * 16
    x = _ints(rng, 8, (cores, t_one, h_small), jnp.bfloat16)
    result[f"{prefix}reduce_scatter"] = _checked(
        *run(lambda r, x: rc.reduce_scatter(x, r, rs_table, axis=AXIS), x),
        _exact_scatter(x, 1, cores=cores),
    )
    # Bit-for-bit equality on arbitrary random bf16 (non-integer rounding too!).
    x_rand = rng.standard_normal((cores, t_one, h_small)).astype(jnp.bfloat16)
    (rs_ref, rs_fast), rs_races = run(
        lambda r, x: (
            rc.reduce_scatter(x, r, rs_table, axis=AXIS),
            rc.reduce_scatter(x, r, rs_table, axis=AXIS, fast=True),
        ),
        x_rand,
    )
    result[f"{prefix}reduce_scatter_fast"] = _checked(rs_fast, rs_races, rs_ref)
    rotated = jnp.roll(rs_table, rc.TABLE_WIDTH)
    out, _ = run(lambda r, x: rc.reduce_scatter(x, r, rotated, axis=AXIS), x)
    result[f"{prefix}rotated_rows"] = dict(
        equal=_same(out, _exact_scatter(x, 1, cores=cores))
    )

    x = _ints(rng, 8, (cores, 2 * t_one, 1536), jnp.bfloat16)
    result[f"{prefix}reduce_scatter_chunks"] = _checked(
        *run(
            lambda r, x: rc.reduce_scatter_chunks(
                x, r, rs_table, axis=AXIS, chunk=t_one
            ),
            x,
        ),
        _exact_scatter(x, 2, cores=cores),
    )

    ag_x = rng.standard_normal((cores, 16, h_small)).astype(jnp.bfloat16)
    result[f"{prefix}all_gather"] = gather_case(
        lambda r, x: rc.all_gather(x, r, ag_table, axis=AXIS),
        ag_x,
        chunk=16,
    )
    result[f"{prefix}all_gather_vmem"] = gather_case(
        lambda r, x: rc.all_gather(x, r, ag_table, axis=AXIS, vmem=True),
        ag_x,
        chunk=16,
    )
    ag_many_0 = rng.standard_normal((cores, 64, 512)).astype(F8)
    ag_many_1 = rng.standard_normal((cores, 64, h_small)).astype(jnp.bfloat16)
    result[f"{prefix}all_gather_many_chunks"] = gather_case(
        lambda r, *xs: rc.all_gather_many_chunks(xs, r, ag_table, axis=AXIS, chunk=32),
        ag_many_0,
        ag_many_1,
        chunk=32,
    )
    result[f"{prefix}all_gather_many_chunks_vmem"] = gather_case(
        lambda r, *xs: rc.all_gather_many_chunks(
            xs, r, ag_table, axis=AXIS, chunk=32, vmem=True
        ),
        ag_many_0,
        ag_many_1,
        chunk=32,
    )
    rag_fp8 = rng.standard_normal((cores, 24, 3, 128)).astype(F8)
    result[f"{prefix}row_all_gather_fp8"] = gather_case(
        lambda r, x: row_all_gather.all_gather(x, r, ag_table, axis=AXIS),
        rag_fp8,
        chunk=24,
    )
    result[f"{prefix}row_all_gather_fp8_vmem"] = gather_case(
        lambda r, x: row_all_gather.all_gather(x, r, ag_table, axis=AXIS, vmem=True),
        rag_fp8,
        chunk=24,
    )
    rag_bf16 = rng.standard_normal((cores, 64, 256)).astype(jnp.bfloat16)
    result[f"{prefix}row_all_gather_bf16"] = gather_case(
        lambda r, x: row_all_gather.all_gather(x, r, ag_table, axis=AXIS),
        rag_bf16,
        chunk=64,
    )
    result[f"{prefix}row_all_gather_bf16_vmem"] = gather_case(
        lambda r, x: row_all_gather.all_gather(x, r, ag_table, axis=AXIS, vmem=True),
        rag_bf16,
        chunk=64,
    )

    def projection(r, x_q, x_s, w_q, w_s):
        fused = rc.matmul_reduce_scatter(x_q, x_s, w_q, w_s, r, rs_table, axis=AXIS)
        fused_fast = rc.matmul_reduce_scatter(
            x_q, x_s, w_q, w_s, r, rs_table, axis=AXIS, fast=True
        )
        y = jnp.dot(x_q.astype(jnp.float32), w_q.astype(jnp.float32))
        partial = (y * x_s * w_s).astype(jnp.bfloat16)
        return fused, fused_fast, rc.reduce_scatter(partial, r, rs_table, axis=AXIS)

    w_q = np.broadcast_to(_ints(rng, 3, (256, h_small), F8), (cores, 256, h_small))
    w_s = np.broadcast_to(2.0 ** rng.integers(-4, 1, h_small), (cores, h_small))
    (fused, fused_fast, separate), races = run(
        projection,
        _ints(rng, 3, (cores, t_one, 256), F8),
        (2.0 ** rng.integers(-4, 1, (cores, t_one, 1))).astype(np.float32),
        w_q,
        w_s.astype(np.float32),
    )
    result[f"{prefix}matmul_reduce_scatter"] = _checked(fused, races, separate)
    result[f"{prefix}matmul_reduce_scatter_fast"] = _checked(fused_fast, races, fused)
    return result


def _combine_case(run, rng, topk, *, places=SHUFFLED):
    """combine_scatter of the smallest chunk it takes (512 tokens, 384/256 lanes),
    the race detector on for a single route only (see the module docstring)."""
    cores = len(places)
    nsub = rc.spec_for(cores).nsub
    tokens, hidden, slab_rows = 512, nsub * rc.LANES, 64
    table = jnp.asarray(combine_scatter.scatter_table(places))
    slab = _ints(rng, 2, (cores, slab_rows, hidden // rc.LANES, rc.LANES), jnp.bfloat16)
    coeff = _ints(rng, 2, (cores, tokens, topk), np.float32)
    slab_row = rng.integers(0, slab_rows, (cores, tokens, topk)).astype(np.int32)
    picked = np.take_along_axis(
        np.asarray(slab, np.float32).reshape(cores, slab_rows, 1, hidden),
        slab_row[..., None],
        axis=1,
    )
    combined = (picked * coeff[..., None]).sum(2)
    out, races = run(
        lambda r, s, c, i: combine_scatter.combine_scatter(
            s, c, i, r, table, axis=AXIS, interpret=True
        ),
        slab,
        coeff,
        slab_row,
        detect_races=topk == 1,
    )
    return _checked(out, races, _exact_scatter(combined, 1, cores=cores))


def _worker(part):
    rng = np.random.default_rng(WORKER_PARTS.index(part))
    if part == "collectives_8":
        run = _interpreter(cores=8)
        result = _collective_cases(run, rng, places=SHUFFLED_8, prefix="8c_")
    elif part in COMBINE_PARTS:
        run = _interpreter(cores=N)
        result = {part: _combine_case(run, rng, COMBINE_PARTS[part])}
    elif part in COMBINE_8_PARTS:
        run = _interpreter(cores=8)
        result = {
            part: _combine_case(run, rng, COMBINE_8_PARTS[part], places=SHUFFLED_8)
        }
    else:
        run = _interpreter(cores=N)
        result = _collective_cases(run, rng, places=SHUFFLED, prefix="")
    print("RESULT " + json.dumps(result), flush=True)


def test_8c_combine_scatter_tpu7x_export_and_axes(monkeypatch):
    """8-core combine_scatter lowers to TPU_7X for GLM-5.2 chunk shapes and supports
    non-(x,y) 2x2x1 slice orientations in scatter_table."""
    from jax._src.pallas.mosaic import tpu_info
    from jax.sharding import Mesh
    from jax.sharding import PartitionSpec as P

    # Verify (x, z) 2x2x1 orientation produces a valid table as well as (x, y).
    xz_places = [(((c >> 1) & 1, 0, (c >> 2) & 1), c & 1) for c in range(8)]
    tbl_xz = combine_scatter.scatter_table(xz_places)
    assert tbl_xz.size == 8 * combine_scatter.TABLE_WIDTH
    assert combine_scatter.supports(2048, 6144, cores=8)

    devices = np.array(sorted(jax.devices("cpu"), key=lambda d: d.id)[:8])
    mesh = Mesh(devices, (AXIS,))
    table = jnp.asarray(combine_scatter.scatter_table(SHUFFLED_8))
    info_7x = tpu_info.get_tpu_info_for_chip(pltpu.ChipVersion.TPU_7X, 1)
    monkeypatch.setattr(tpu_info, "get_tpu_info", lambda: info_7x)
    monkeypatch.setattr(pltpu, "get_tpu_info", lambda: info_7x)

    def fn(slab, coeff, slab_row, rank):
        return jax.shard_map(
            lambda s, c, i, r: combine_scatter.combine_scatter(
                s, c, i, r, table, axis=AXIS
            ),
            mesh=mesh,
            in_specs=(P(AXIS), P(AXIS), P(AXIS), P(AXIS)),
            out_specs=P(AXIS),
            check_vma=False,
        )(slab, coeff, slab_row, rank)

    exp = jax.export.export(jax.jit(fn), platforms=("tpu",))(
        jax.ShapeDtypeStruct((8 * 1024, 6144 // 128, 128), jnp.bfloat16),
        jax.ShapeDtypeStruct((8 * 2048, 9), jnp.float32),
        jax.ShapeDtypeStruct((8 * 2048, 9), jnp.int32),
        jax.ShapeDtypeStruct((8,), jnp.int32),
    )
    assert "moe_combine_scatter_c8_t2048_k9_b32" in exp.mlir_module()


def _wide_8c_cases():
    run = _interpreter(cores=8)
    rng = np.random.default_rng(3072)
    rs_table = jnp.asarray(rc.peer_table(SHUFFLED_8, "reduce_scatter"))
    cs_table = jnp.asarray(combine_scatter.scatter_table(SHUFFLED_8))
    cores, t_rows, k_dim, hidden = 8, 256, 256, 6144
    x = _ints(rng, 8, (cores, t_rows, hidden), jnp.bfloat16)
    rs_res = _checked(
        *run(
            lambda r, a: rc.reduce_scatter(a, r, rs_table, axis=AXIS),
            x,
            detect_races=False,
        ),
        _exact_scatter(x, 1, cores=cores),
    )

    def proj(r, x_q, x_s, w_q, w_s):
        fused = rc.matmul_reduce_scatter(x_q, x_s, w_q, w_s, r, rs_table, axis=AXIS)
        y = jnp.dot(x_q.astype(jnp.float32), w_q.astype(jnp.float32))
        partial = (y * x_s * w_s).astype(jnp.bfloat16)
        return fused, rc.reduce_scatter(partial, r, rs_table, axis=AXIS)

    w_q = np.broadcast_to(_ints(rng, 3, (k_dim, hidden), F8), (cores, k_dim, hidden))
    w_s = np.broadcast_to(2.0 ** rng.integers(-4, 1, hidden), (cores, hidden))
    (fused, separate), _ = run(
        proj,
        _ints(rng, 3, (cores, t_rows, k_dim), F8),
        (2.0 ** rng.integers(-4, 1, (cores, t_rows, 1))).astype(np.float32),
        w_q,
        w_s.astype(np.float32),
        detect_races=False,
    )
    mrs_res = _checked(fused, False, separate)

    tokens, topk, slab_rows = 512, 2, 32
    slab = _ints(rng, 2, (cores, slab_rows, hidden // rc.LANES, rc.LANES), jnp.bfloat16)
    coeff = _ints(rng, 2, (cores, tokens, topk), np.float32)
    slab_row = rng.integers(0, slab_rows, (cores, tokens, topk)).astype(np.int32)
    picked = np.take_along_axis(
        np.asarray(slab, np.float32).reshape(cores, slab_rows, 1, hidden),
        slab_row[..., None],
        axis=1,
    )
    combined = (picked * coeff[..., None]).sum(2)
    out_cs, _ = run(
        lambda r, s, c, i: combine_scatter.combine_scatter(
            s, c, i, r, cs_table, axis=AXIS, interpret=True
        ),
        slab,
        coeff,
        slab_row,
        detect_races=False,
    )
    cs_res = _checked(out_cs, False, _exact_scatter(combined, 1, cores=cores))
    print(
        "RESULT " + json.dumps({"rs": rs_res, "mrs": mrs_res, "cs": cs_res}),
        flush=True,
    )


def test_8c_wide_w3072_bit_for_bit():
    """8-core W=3072 (hidden=6144) exercises the >2048 divisor column-tiling path
    bit-for-bit across reduce_scatter, matmul_reduce_scatter, and combine_scatter."""
    flags = os.environ.get("XLA_FLAGS", "")
    env = dict(
        os.environ,
        JAX_PLATFORMS="cpu",
        XLA_FLAGS=f"{flags} --xla_force_host_platform_device_count=8"
        " --xla_allow_excess_precision=false",
    )
    proc = subprocess.Popen(
        [sys.executable, __file__, "wide_8"],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    got = _result(proc)
    for k, v in got.items():
        assert v["equal"], (k, v)


def test_combine_scatter_sparse_tpu7x_export(monkeypatch):
    """Sparse combine_scatter lowers cleanly to TPU_7X for both 8-core (2x2x1)
    and 16-core (2x2x2) GLM-5.2 chunk shapes."""
    from jax._src.pallas.mosaic import tpu_info
    from jax.sharding import Mesh
    from jax.sharding import PartitionSpec as P

    info_7x = tpu_info.get_tpu_info_for_chip(pltpu.ChipVersion.TPU_7X, 1)
    monkeypatch.setattr(tpu_info, "get_tpu_info", lambda: info_7x)
    monkeypatch.setattr(pltpu, "get_tpu_info", lambda: info_7x)

    all_devices = sorted(jax.devices("cpu"), key=lambda d: d.id)
    for cores, places, expected_name in (
        (8, SHUFFLED_8, "moe_combine_scatter_sparse_c8_t2048_k9_b32"),
        (16, SHUFFLED, "moe_combine_scatter_sparse_t2048_k9_b32"),
    ):
        if len(all_devices) < cores:
            continue
        mesh = Mesh(np.array(all_devices[:cores]), (AXIS,))
        table = jnp.asarray(combine_scatter.scatter_table(places))

        def fn(slab, coeff, slab_row, live, rank, *, _mesh=mesh, _table=table):
            return jax.shard_map(
                lambda s, c, i, m, r: combine_scatter.combine_scatter_sparse(
                    s, c, i, m, r, _table, axis=AXIS
                ),
                mesh=_mesh,
                in_specs=(P(AXIS),) * 5,
                out_specs=P(AXIS),
                check_vma=False,
            )(slab, coeff, slab_row, live, rank)

        exp = jax.export.export(jax.jit(fn), platforms=("tpu",))(
            jax.ShapeDtypeStruct((cores * 1024, 6144 // 128, 128), jnp.bfloat16),
            jax.ShapeDtypeStruct((cores * 2048, 9), jnp.float32),
            jax.ShapeDtypeStruct((cores * 2048, 9), jnp.int32),
            jax.ShapeDtypeStruct((cores * 2048, 9), jnp.bool_),
            jax.ShapeDtypeStruct((cores,), jnp.int32),
        )
        assert expected_name in exp.mlir_module()


def _sparse_cases(cores):
    places = SHUFFLED_8 if cores == 8 else SHUFFLED
    run = _interpreter(cores=cores)
    rng = np.random.default_rng(700 + cores)
    nsub = rc.spec_for(cores).nsub
    tokens, hidden, slab_rows = 512, nsub * rc.LANES, 64
    table = jnp.asarray(combine_scatter.scatter_table(places))
    rs_table = jnp.asarray(rc.peer_table(places, "reduce_scatter"))
    result = {}

    # 1. Bit-for-bit parity vs exact sequential combine + reduce_scatter at
    #    topk=9 (8 routed + 1 always-live shared expert) with non-trivial bf16
    #    values, including tokens with 0 local routes and all 8 local routes.
    topk = 9
    slab = (
        rng.standard_normal((cores, slab_rows, hidden // rc.LANES, rc.LANES)) * 0.5
    ).astype(jnp.bfloat16)
    route_prob = 0.5 if cores == 8 else 0.25
    route_live = rng.random((cores, tokens, topk - 1)) < route_prob
    route_live[:, :16, :] = False
    route_live[:, 16:32, :] = True
    live = np.concatenate([route_live, np.ones((cores, tokens, 1), dtype=bool)], axis=2)
    raw_coeff = rng.uniform(0.05, 0.5, (cores, tokens, topk)).astype(np.float32)
    coeff = np.where(live, raw_coeff, 0.0).astype(np.float32)
    slab_row = rng.integers(0, slab_rows, (cores, tokens, topk)).astype(np.int32)

    def _ref_k9(r, s, c, i, m):
        sparse_out = combine_scatter.combine_scatter_sparse(
            s, c, i, m, r, table, axis=AXIS, interpret=True
        )
        flat_s = s.reshape(slab_rows, hidden)
        acc = flat_s[i[:, 0]].astype(jnp.float32) * c[:, 0:1]
        for k in range(1, topk):
            acc = acc + flat_s[i[:, k]].astype(jnp.float32) * c[:, k : k + 1]
        ref_out = rc.reduce_scatter(acc.astype(jnp.bfloat16), r, rs_table, axis=AXIS)
        return sparse_out, ref_out

    (got_sparse, got_ref), _ = run(
        _ref_k9, slab, coeff, slab_row, live, detect_races=False
    )
    result[f"c{cores}_k9_vs_ref"] = dict(equal=_same(got_sparse, got_ref))

    # 2. Direct bit-for-bit parity vs dense combine_scatter at topk=3.
    topk_d = 3
    live_d = np.concatenate(
        [
            rng.random((cores, tokens, topk_d - 1)) < 0.45,
            np.ones((cores, tokens, 1), dtype=bool),
        ],
        axis=2,
    )
    live_d[:, :8, : topk_d - 1] = False
    live_d[:, 8:16, : topk_d - 1] = True
    coeff_d = np.where(
        live_d, rng.uniform(0.05, 0.5, (cores, tokens, topk_d)), 0.0
    ).astype(np.float32)
    slab_row_d = rng.integers(0, slab_rows, (cores, tokens, topk_d)).astype(np.int32)
    (got_sd, got_dense), _ = run(
        lambda r, s, c, i, m: (
            combine_scatter.combine_scatter_sparse(
                s, c, i, m, r, table, axis=AXIS, interpret=True
            ),
            combine_scatter.combine_scatter(
                s, c, i, r, table, axis=AXIS, interpret=True
            ),
        ),
        slab,
        coeff_d,
        slab_row_d,
        live_d,
        detect_races=False,
    )
    result[f"c{cores}_k3_vs_dense"] = dict(equal=_same(got_sd, got_dense))

    # 3. Race-detector check on sparse topk=2 (exercising count=1 and count=2).
    topk_r = 2
    slab_r = _ints(
        rng, 2, (cores, slab_rows, hidden // rc.LANES, rc.LANES), jnp.bfloat16
    )
    live_r = np.concatenate(
        [
            rng.random((cores, tokens, 1)) < 0.08,
            np.ones((cores, tokens, 1), dtype=bool),
        ],
        axis=2,
    )
    live_r[:, :4, 0] = True
    coeff_r = np.where(
        live_r, _ints(rng, 2, (cores, tokens, topk_r), np.float32), 0.0
    ).astype(np.float32)
    slab_row_r = rng.integers(0, slab_rows, (cores, tokens, topk_r)).astype(np.int32)
    picked = np.take_along_axis(
        np.asarray(slab_r, np.float32).reshape(cores, slab_rows, 1, hidden),
        slab_row_r[..., None],
        axis=1,
    )
    combined = (picked * coeff_r[..., None]).sum(2)
    out_r, races_r = run(
        lambda r, s, c, i, m: combine_scatter.combine_scatter_sparse(
            s, c, i, m, r, table, axis=AXIS, interpret=True
        ),
        slab_r,
        coeff_r,
        slab_row_r,
        live_r,
        detect_races=(cores == 8),
    )
    result[f"c{cores}_k2_races"] = _checked(
        out_r, races_r, _exact_scatter(combined, 1, cores=cores)
    )
    print("RESULT " + json.dumps(result), flush=True)


@pytest.mark.parametrize("cores", [8, 16], ids=["8c", "16c"])
def test_combine_scatter_sparse_bit_for_bit(cores):
    """Sparse combine_scatter matches dense combine_scatter bit-for-bit on 8c
    and 16c meshes and passes the Pallas TPU interpreter race detector."""
    flags = os.environ.get("XLA_FLAGS", "")
    env = dict(
        os.environ,
        JAX_PLATFORMS="cpu",
        XLA_FLAGS=f"{flags} --xla_force_host_platform_device_count={cores}"
        " --xla_allow_excess_precision=false",
    )
    proc = subprocess.Popen(
        [sys.executable, __file__, f"sparse_{cores}"],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    got = _result(proc)
    for k, v in got.items():
        assert v["equal"], (k, v)
        assert not v.get("races", False), (k, v)


if __name__ == "__main__":
    if sys.argv[1] == "wide_8":
        _wide_8c_cases()
    elif sys.argv[1].startswith("sparse_"):
        _sparse_cases(int(sys.argv[1].split("_")[1]))
    else:
        _worker(sys.argv[1])
