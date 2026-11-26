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
that lists the cores of a 2x2x2 slice of 2-core chips out of order; and
rotated_collectives' kernels on 8 CPU devices over the 8 cores of a 2x2 plane
of the slice (a pipeline stage: z = 1), out of order.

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
N8 = 8
# The 8 cores of the slice's z = 1 plane, out of order.
PLANE = [
    (((c >> 1) & 1, (c >> 2) & 1, 1), c & 1)
    for c in np.random.default_rng(1).permutation(N8)
]
# The same on the y-z plane of x = 0.
PLANE_YZ = [((0, y, z), k) for (y, z, _), k in PLANE]
GROUPS = {"slice": SHUFFLED, "plane_xy": PLANE, "plane_yz": PLANE_YZ}


def _rows(kind, places=SHUFFLED):
    return rc.peer_table(places, kind).reshape(len(places), rc.TABLE_WIDTH)


@pytest.mark.parametrize(
    "places",
    [
        SHUFFLED[:-1],
        SHUFFLED[:-1] + SHUFFLED[:1],
        [((c % 4, c // 4 % 2, 0), c // 8) for c in range(N)],
        PLANE[:-1],
        [((c % 4, 0, 0), c // 4) for c in range(N8)],
        [(((c >> 1) & 1, (c >> 1) & 1, (c >> 2) & 1), c & 1) for c in range(N8)],
        [(((c >> 1) & 1, 0, 0), c & 1) for c in range(4)],
    ],
    ids=[
        "15_cores",
        "core_twice",
        "4x2x1_chips",
        "7_cores",
        "4x1x1_chips",
        "plane_not_a_product",
        "2x1x1_chips",
    ],
)
def test_layout_rejects_cores_that_are_not_a_2x2x2_slice(places):
    """A mesh the schedule cannot run over must not get a peer table."""
    with pytest.raises(ValueError, match="not a 2x2x2 slice"):
        rc.Layout(places)


@pytest.mark.parametrize("group", GROUPS)
def test_peers_pair_up_across_one_axis(group):
    """A peer on the wrong axis or core, or a one-way pairing, would deadlock or
    misroute a phase."""
    places = GROUPS[group]
    layout = rc.Layout(places)
    assert layout.cores == len(places)
    for m, (coords, core) in enumerate(places):
        for axis in (*layout.axes, "c"):
            p = layout.peer(m, axis)
            assert layout.peer(p, axis) == m
            p_coords, p_core = places[p]
            if axis == "c":
                assert (p_coords, p_core) == (coords, 1 - core)
            else:
                moved = [a != b for a, b in zip(coords, p_coords, strict=True)]
                assert p_core == core and moved == [a == axis for a in rc.AXES]


def test_the_slice_schedule_is_the_one_the_kernels_import():
    """The 16-core names other kernels import are the 2x2x2 schedule's."""
    s = rc.schedule(16)
    assert (s.parts, s.slots, s.mate, s.chip) == (3, 15, 8, 7)
    assert s.base == {2: 8, 1: 12, 0: 14} and s.mate_order == (6, 7, 5, 4, 2, 3, 1, 0)
    assert (rc._MATE, rc._RS_TO_MATE, rc._RS_OWN, rc._AG_RECV) == (9, 10, 34, 31)
    p = rc.schedule(8)
    assert (p.parts, p.slots, p.mate, p.chip, p.base) == (2, 7, 4, 3, {1: 4, 0: 6})
    assert p.mate_order == (3, 2, 1, 0)


@pytest.mark.parametrize("group", GROUPS)
def test_all_gather_sends_are_the_partners_receives(group):
    """Each phase sends what the core holds into the slots its partner waits on,
    and a core and its chip-mate end up with every block of every part."""
    places = GROUPS[group]
    n_cores = len(places)
    s = rc.schedule(n_cores)
    t = _rows("all_gather", places)
    held = {}
    for m in range(n_cores):
        for j in range(s.parts):
            blocks = {m}
            for k in range(s.n):
                partner = t[m, s.partner + s.n * j + k]
                assert t[partner, s.partner + s.n * j + k] == m
                n = [j * s.chip + 2**k - 1 + i for i in range(2**k)]
                sends = list(t[m, s.ag_send + np.array(n)])
                assert sends == list(t[partner, s.ag_recv + np.array(n)])
                assert set(sends) == blocks
                blocks |= set(t[m, s.ag_recv + np.array(n)])
            held[m, j] = blocks
    for m in range(n_cores):
        mate = t[m, s.mate_col]
        for j in range(s.parts):
            assert len(held[m, j]) == s.mate
            assert held[m, j] | held[mate, j] == set(range(n_cores))


@pytest.mark.parametrize("group", GROUPS)
def test_reduce_scatter_slots_name_the_same_block_on_both_ends(group):
    """The mate sends each core the blocks its slots sum, every chip phase adds
    the partner's partial of the same block, and slot 0 ends on the core's own
    row block."""
    places = GROUPS[group]
    n_cores = len(places)
    s = rc.schedule(n_cores)
    t = _rows("reduce_scatter", places)
    M = s.mate
    for m in range(n_cores):
        mate = t[m, s.mate_col]
        for j in range(s.parts):
            own = t[m, s.rs_own + M * j : s.rs_own + M * j + M]
            to_me = t[mate, s.rs_to_mate + M * j : s.rs_to_mate + M * j + M]
            assert list(to_me) == list(own) and own[0] == m
            assert len(set(own)) == M
            assert {places[b][1] for b in own} == {places[m][1]}
            for k in range(s.n):
                partner = t[m, s.partner + s.n * j + k]
                theirs = t[partner, s.rs_own + M * j : s.rs_own + M * j + M]
                for i in range(M):
                    if i >> k & 1:
                        assert own[i] == theirs[i - 2**k]


def test_the_slice_only_kernels_refuse_a_plane():
    """row_all_gather and combine_scatter are written for 16 cores only."""
    with pytest.raises(ValueError, match="16 cores"):
        combine_scatter.scatter_table(PLANE)
    table = jnp.asarray(rc.peer_table(PLANE, "all_gather"))
    with pytest.raises(ValueError, match="16 cores"):
        row_all_gather.all_gather(
            jnp.zeros((64, 256), jnp.bfloat16),
            jnp.zeros((1,), jnp.int32),
            table,
            axis=AXIS,
        )


# combine_scatter's routes per token, by worker part and result key.
COMBINE_PARTS = {"combine_scatter_2_routes": 2, "combine_scatter_1_route": 1}
WORKER_PARTS = ("collectives", "collectives_8", *COMBINE_PARTS)


def _start_worker(part):
    flags = os.environ.get("XLA_FLAGS", "")
    n = N8 if part == "collectives_8" else N
    env = dict(
        os.environ,
        JAX_PLATFORMS="cpu",
        XLA_FLAGS=f"{flags} --xla_force_host_platform_device_count={n}"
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


KERNEL_CASES = [
    "reduce_scatter",
    "reduce_scatter_chunks",
    "all_gather",
    "all_gather_many_chunks",
    "matmul_reduce_scatter",
    "row_all_gather_fp8",
    "row_all_gather_bf16",
    *COMBINE_PARTS,
    *(
        f"{case}_8"
        for case in (
            "reduce_scatter",
            "reduce_scatter_chunks",
            "all_gather",
            "all_gather_many_chunks",
            "matmul_reduce_scatter",
        )
    ),
]


@pytest.mark.parametrize("case", KERNEL_CASES)
def test_kernel_is_its_reference_bit_for_bit(on_16_devices, case):
    """A block sent to the wrong core or slot, added twice or not at all, or
    read before its DMA lands changes bits or trips the race detector."""
    got = on_16_devices[case]
    assert got["equal"] and not got["races"], got


@pytest.mark.parametrize("suffix", ["", "_8"])
def test_rotated_peer_table_fails_the_reference(on_16_devices, suffix):
    """Every core reading the previous core's table row (each semaphore still
    gets its bytes, so nothing hangs) misroutes blocks; the reference sees it."""
    assert not on_16_devices["rotated_rows" + suffix]["equal"], on_16_devices


def _same(a, b):
    return a.dtype == b.dtype and np.array_equal(
        a.view(np.uint8), np.asarray(b).view(np.uint8)
    )


def _exact_scatter(x, chunks):
    """Each core's rows of the per-chunk sums over the cores of x [n, rows, h]."""
    n = x.shape[0]
    total = np.asarray(x, np.float32).sum(0)
    blocks = total.reshape(chunks, n, -1, total.shape[1]).transpose(1, 0, 2, 3)
    return blocks.reshape(n, -1, total.shape[1]).astype(jnp.bfloat16)


def _gathered(x, chunk):
    """`lax.all_gather(tiled=True)` of each `chunk`-row chunk of x, in order."""
    return jnp.concatenate(
        [
            lax.all_gather(x[c : c + chunk], AXIS, axis=0, tiled=True)
            for c in range(0, x.shape[0], chunk)
        ]
    )


def _interpreter(n=N):
    """run(body, *blocks): body(rank [1], *this core's blocks) on every core of an
    n-device mesh in the interpreter; its outputs stacked by core, and whether
    the race detector fired."""
    from jax._src.pallas.mosaic.interpret import interpret_pallas_call
    from jax.sharding import Mesh, NamedSharding
    from jax.sharding import PartitionSpec as P

    devices = sorted(jax.devices("cpu"), key=lambda d: d.id)
    assert len(devices) == n, devices
    mesh = Mesh(np.asarray(devices), (AXIS,))
    sharding = NamedSharding(mesh, P(AXIS))

    def run(body, *blocks, detect_races=True):
        def per_core(rank, *xs):
            out = body(rank, *(x[0] for x in xs))
            return jax.tree.map(lambda y: y[None], out)

        args = [np.arange(n, dtype=np.int32), *blocks]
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


def _collective_cases(run, rng, places=SHUFFLED):
    """Every case on the cores of `places` (16, or 8 with keys suffixed _8;
    the 8-core run skips the 16-core-only row gathers)."""
    N = len(places)
    sfx = "" if N == 16 else "_8"
    parts = rc.schedule(N).parts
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
    x = _ints(rng, 8, (N, 16 * N, 128 * parts), jnp.bfloat16)
    result["reduce_scatter" + sfx] = _checked(
        *run(lambda r, x: rc.reduce_scatter(x, r, rs_table, axis=AXIS), x),
        _exact_scatter(x, 1),
    )
    rotated = jnp.roll(rs_table, rc.TABLE_WIDTH)
    out, _ = run(lambda r, x: rc.reduce_scatter(x, r, rotated, axis=AXIS), x)
    result["rotated_rows" + sfx] = dict(equal=_same(out, _exact_scatter(x, 1)))

    x = _ints(rng, 8, (N, 32 * N, 1536), jnp.bfloat16)
    result["reduce_scatter_chunks" + sfx] = _checked(
        *run(
            lambda r, x: rc.reduce_scatter_chunks(
                x, r, rs_table, axis=AXIS, chunk=16 * N
            ),
            x,
        ),
        _exact_scatter(x, 2),
    )

    result["all_gather" + sfx] = gather_case(
        lambda r, x: rc.all_gather(x, r, ag_table, axis=AXIS),
        rng.standard_normal((N, 16, 128 * parts)).astype(jnp.bfloat16),
        chunk=16,
    )
    result["all_gather_many_chunks" + sfx] = gather_case(
        lambda r, *xs: rc.all_gather_many_chunks(xs, r, ag_table, axis=AXIS, chunk=32),
        rng.standard_normal((N, 64, 512)).astype(F8),
        rng.standard_normal((N, 64, 128 * parts)).astype(jnp.bfloat16),
        chunk=32,
    )
    if N == 16:  # the row gathers are 16-core only
        result["row_all_gather_fp8"] = gather_case(
            lambda r, x: row_all_gather.all_gather(x, r, ag_table, axis=AXIS),
            rng.standard_normal((N, 24, 3, 128)).astype(F8),
            chunk=24,
        )
        result["row_all_gather_bf16"] = gather_case(
            lambda r, x: row_all_gather.all_gather(x, r, ag_table, axis=AXIS),
            rng.standard_normal((N, 64, 256)).astype(jnp.bfloat16),
            chunk=64,
        )

    def projection(r, x_q, x_s, w_q, w_s):
        fused = rc.matmul_reduce_scatter(x_q, x_s, w_q, w_s, r, rs_table, axis=AXIS)
        y = jnp.dot(x_q.astype(jnp.float32), w_q.astype(jnp.float32))
        partial = (y * x_s * w_s).astype(jnp.bfloat16)
        return fused, rc.reduce_scatter(partial, r, rs_table, axis=AXIS)

    h = 128 * parts
    w_q = np.broadcast_to(_ints(rng, 3, (256, h), F8), (N, 256, h))
    w_s = np.broadcast_to(2.0 ** rng.integers(-4, 1, h), (N, h))
    (fused, separate), races = run(
        projection,
        _ints(rng, 3, (N, 16 * N, 256), F8),
        (2.0 ** rng.integers(-4, 1, (N, 16 * N, 1))).astype(np.float32),
        w_q,
        w_s.astype(np.float32),
    )
    result["matmul_reduce_scatter" + sfx] = _checked(fused, races, separate)
    return result


def _combine_case(run, rng, topk):
    """combine_scatter of the smallest chunk it takes (512 tokens, 384 lanes),
    the race detector on for a single route only (see the module docstring)."""
    tokens, hidden, slab_rows = 512, 384, 64
    table = jnp.asarray(combine_scatter.scatter_table(SHUFFLED))
    slab = _ints(rng, 2, (N, slab_rows, hidden // rc.LANES, rc.LANES), jnp.bfloat16)
    coeff = _ints(rng, 2, (N, tokens, topk), np.float32)
    slab_row = rng.integers(0, slab_rows, (N, tokens, topk)).astype(np.int32)
    picked = np.take_along_axis(
        np.asarray(slab, np.float32).reshape(N, slab_rows, 1, hidden),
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
    return _checked(out, races, _exact_scatter(combined, 1))


def _worker(part):
    rng = np.random.default_rng(WORKER_PARTS.index(part))
    if part == "collectives_8":
        result = _collective_cases(_interpreter(N8), rng, PLANE)
    elif part in COMBINE_PARTS:
        result = {part: _combine_case(_interpreter(), rng, COMBINE_PARTS[part])}
    else:
        result = _collective_cases(_interpreter(), rng)
    print("RESULT " + json.dumps(result), flush=True)


if __name__ == "__main__":
    _worker(sys.argv[1])
