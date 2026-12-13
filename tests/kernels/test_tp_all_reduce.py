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
"""tp_all_reduce: level tables, admission, and the kernel on 32 CPU devices.

The 32-device checks run this file as a script in a subprocess, because the
host device count (XLA_FLAGS) must be set before JAX starts. They use TPU
interpret mode with the race detector, so they check the DMA and semaphore
protocol and the sums (exact on integer partials, and against an f32
reference and XLA's psum on random partials), not Mosaic lowering, VMEM
limits or TPU timing.
"""

import json
import os
import subprocess
import sys

import numpy as np
import pytest

from vllm_torchtpu.kernels.collectives import tp_all_reduce as k

N_RANKS = 32
H = 8192
# Groups of 8 in a shuffled mesh order, so a table that assumed contiguous
# groups would send to the wrong peers.
GROUP_SEED = 0
# (form, rows): both forms at a decode bucket, the grouped form at a larger
# one, and a row count the kernel does not take (the body's psum).
CASES = [
    ("direct", 16),
    ("grouped", 16),
    ("grouped", 128),
    ("nested", 32),
    ("direct", 8),
]
LEVELS = {"direct": 1, "grouped": 2, "nested": 3}


def _groups(n=N_RANKS, size=8, seed=GROUP_SEED):
    perm = np.random.default_rng(seed).permutation(n)
    return [perm[i : i + size].tolist() for i in range(0, n, size)]


def _nested(sizes=(2, 4, 4), seed=GROUP_SEED):
    """Three levels over a shuffled mesh order."""
    cells = list(np.ndindex(*sizes))
    order = np.random.default_rng(seed + 1).permutation(len(cells))
    return k.indexed_levels([cells[i] for i in order], sizes)


def test_direct_levels_address_every_rank():
    lv = k.direct_levels(4)
    assert lv.sizes == (4,) and lv.n == 4
    peer = np.asarray(lv.peer).reshape(4, 1, 4)
    assert (peer == np.arange(4)).all()
    assert lv.pos == (0, 1, 2, 3)


def test_grouped_levels_tables():
    groups = _groups()
    lv = k.grouped_levels(groups)
    assert lv.sizes == (8, 4)
    peer = np.asarray(lv.peer).reshape(N_RANKS, 2, 8)
    pos = np.asarray(lv.pos).reshape(N_RANKS, 2)
    for r in range(N_RANKS):
        b = next(i for i, g in enumerate(groups) if r in g)
        assert peer[r, 0, pos[r, 0]] == r and peer[r, 1, pos[r, 1]] == r
        assert peer[r, 0].tolist() == groups[b]
        assert pos[r, 1] == b
        across = peer[r, 1, :4].tolist()
        assert [groups[i].index(q) for i, q in enumerate(across)] == [pos[r, 0]] * 4


def test_indexed_levels_tables():
    lv = _nested()
    peer = np.asarray(lv.peer).reshape(N_RANKS, 3, 4)
    pos = np.asarray(lv.pos).reshape(N_RANKS, 3)
    for r in range(N_RANKS):
        for level, g in enumerate(lv.sizes):
            members = peer[r, level, :g]
            assert members[pos[r, level]] == r
            for p, q in enumerate(members):
                want = pos[r].copy()
                want[level] = p
                assert (pos[q] == want).all()
    with pytest.raises(ValueError):
        k.indexed_levels([(0, 0), (0, 0), (1, 0), (1, 1)], (2, 2))


def test_grouped_levels_refuses_a_bad_partition():
    with pytest.raises(ValueError):
        k.grouped_levels([[0, 1], [2]])
    with pytest.raises(ValueError):
        k.grouped_levels([[0, 1], [1, 2]])


@pytest.mark.parametrize(
    "m, h, levels, ok",
    [
        (16, H, k.direct_levels(N_RANKS), True),
        (256, H, k.direct_levels(N_RANKS), True),
        (16, H, k.grouped_levels(_groups()), True),
        (8, H, k.direct_levels(N_RANKS), False),
        (24, H, k.direct_levels(N_RANKS), False),
        (16, H + 128, k.direct_levels(N_RANKS), False),
        (16, 2048, k.direct_levels(N_RANKS), False),
        (16, H, k.direct_levels(1), False),
        (512, H, k.grouped_levels(_groups()), True),
        (1024, H, k.grouped_levels(_groups()), False),
        (4096, H, k.direct_levels(N_RANKS), False),
        (4096, H, k.grouped_levels(_groups()), False),
    ],
)
def test_supported(m, h, levels, ok):
    assert k.supported(m, h, levels) is ok


def test_selftest_inputs_sum_exactly_in_bf16():
    import jax.numpy as jnp

    x = k.selftest_inputs(N_RANKS, 16, H)
    total = x.sum(0)
    as_bf16 = np.asarray(jnp.asarray(total, jnp.bfloat16).astype(jnp.float32))
    assert np.array_equal(as_bf16, total)
    parts = x[:8].sum(0)
    assert np.array_equal(
        np.asarray(jnp.asarray(parts, jnp.bfloat16).astype(jnp.float32)), parts
    )
    # A block moved by one 128-lane block changes the sum.
    assert not np.array_equal(np.roll(total, k.LANES, axis=1), total)


def test_vmem_bytes_fit_at_the_decode_buckets():
    for m in (16, 128, 256):
        for lv in (k.direct_levels(N_RANKS), k.grouped_levels(_groups()), _nested()):
            assert k.vmem_bytes(k.make_plan(m, H, lv)) < 16 << 20


@pytest.fixture(scope="module")
def on_32_devices():
    flags = os.environ.get("XLA_FLAGS", "")
    env = dict(
        os.environ,
        JAX_PLATFORMS="cpu",
        XLA_FLAGS=f"{flags} --xla_force_host_platform_device_count={N_RANKS}"
        " --xla_allow_excess_precision=false",
    )
    proc = subprocess.run(
        [sys.executable, __file__, "worker"],
        env=env,
        capture_output=True,
        text=True,
        timeout=900,
    )
    lines = [ln for ln in proc.stdout.splitlines() if ln.startswith("RESULT ")]
    assert proc.returncode == 0 and lines, proc.stdout[-3000:] + proc.stderr[-3000:]
    return json.loads(lines[-1][len("RESULT ") :])


def test_race_detector_is_live(on_32_devices):
    assert on_32_devices["race_control"]


@pytest.mark.parametrize("form, rows", CASES)
def test_kernel_on_32_devices(on_32_devices, form, rows):
    case = on_32_devices["cases"][f"{form}:{rows}"]
    assert not case["races"], case
    assert case["exact"], case
    assert case["ranks_identical"], case
    # One bf16 rounding a level (each level's sum is rounded), so at most one
    # ulp of the largest sum a level against the f32 sum; XLA's psum rounds
    # twice (its two phases), hence two more against it.
    ulp = 2.0 ** (np.floor(np.log2(case["max_abs_sum"])) - 7)
    assert case["max_err_f32"] <= LEVELS[form] * ulp, case
    assert case["max_err_psum"] <= (LEVELS[form] + 2) * ulp, case


def _worker():
    import jax
    import jax.numpy as jnp
    from jax import lax
    from jax._src.pallas.mosaic.interpret import interpret_pallas_call
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh
    from jax.sharding import PartitionSpec as P

    mesh = Mesh(np.array(jax.devices()[:N_RANKS]), ("tp",))
    ranks = jnp.arange(N_RANKS, dtype=jnp.int32)
    forms = {
        "direct": k.direct_levels(N_RANKS),
        "grouped": k.grouped_levels(_groups()),
        "nested": _nested(),
    }

    def interpret(fn, *args):
        pltpu.reset_tpu_interpret_mode_state()
        out = np.asarray(jax.block_until_ready(fn(*args)))
        # No interpreter state where the body ran no Pallas call (the psum).
        races = interpret_pallas_call.races
        return out, bool(races is not None and races.races_found)

    def run(levels):
        body = lambda x, rank: k.all_reduce(x, rank, levels, "tp")  # noqa: E731
        return jax.jit(
            jax.shard_map(
                body,
                mesh=mesh,
                in_specs=(P("tp"), P("tp")),
                out_specs=P("tp"),
                check_vma=False,
            )
        )

    psum = jax.jit(
        jax.shard_map(
            lambda x: lax.psum(x, "tp"),
            mesh=mesh,
            in_specs=P("tp"),
            out_specs=P("tp"),
            check_vma=False,
        )
    )

    # Race-detector control: ranks 1 and 2 write one region of rank 0's
    # output, unordered.
    def racy(x_ref, o_ref, sem):
        me = lax.axis_index("tp")
        copy = pltpu.make_async_remote_copy(
            x_ref,
            o_ref,
            sem.at[0],
            sem.at[1],
            device_id=(0,),
            device_id_type=pl.DeviceIdType.MESH,
        )

        @pl.when((me == 1) | (me == 2))
        def _():
            copy.start()
            copy.wait_send()

        @pl.when(me == 0)
        def _():
            copy.wait_recv()
            copy.wait_recv()

    control = pl.pallas_call(
        racy,
        out_shape=jax.ShapeDtypeStruct((8, 128), jnp.float32),
        in_specs=[pl.BlockSpec(memory_space=pltpu.HBM)],
        out_specs=pl.BlockSpec(memory_space=pltpu.HBM),
        scratch_shapes=[pltpu.SemaphoreType.DMA((2,))],
    )
    racy_run = jax.jit(
        jax.shard_map(
            control, mesh=mesh, in_specs=P("tp"), out_specs=P("tp"), check_vma=False
        )
    )
    _, race_found = interpret(racy_run, jnp.ones((N_RANKS * 8, 128), jnp.float32))
    result = {"race_control": race_found, "cases": {}}

    rng = np.random.default_rng(1)
    for form, rows in CASES:
        fn = run(forms[form])
        x = k.selftest_inputs(N_RANKS, rows, H)
        out, races = interpret(
            fn, jnp.asarray(x.reshape(N_RANKS * rows, H), jnp.bfloat16), ranks
        )
        out = out.astype(np.float32).reshape(N_RANKS, rows, H)
        exact = all(np.array_equal(out[r], x.sum(0)) for r in range(N_RANKS))
        y = rng.standard_normal((N_RANKS, rows, H)).astype(np.float32)
        yb = jnp.asarray(y.reshape(N_RANKS * rows, H), jnp.bfloat16)
        got, races2 = interpret(fn, yb, ranks)
        got = got.astype(np.float32).reshape(N_RANKS, rows, H)
        ref = np.asarray(yb, np.float32).reshape(N_RANKS, rows, H).sum(0)
        xla = np.asarray(psum(yb)).astype(np.float32).reshape(N_RANKS, rows, H)
        result["cases"][f"{form}:{rows}"] = {
            "races": races or races2,
            "exact": exact,
            "ranks_identical": bool((got == got[0]).all()),
            "max_err_f32": float(np.abs(got[0] - ref).max()),
            "max_abs_sum": float(np.abs(ref).max()),
            "psum_err_f32": float(np.abs(xla[0] - ref).max()),
            "max_err_psum": float(np.abs(got - xla).max()),
        }
    print("RESULT " + json.dumps(result))


if __name__ == "__main__":
    from jax.experimental.pallas import tpu as pltpu

    with pltpu.force_tpu_interpret_mode(pltpu.InterpretParams(detect_races=True)):
        _worker()
