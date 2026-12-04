# Copyright 2026 Google LLC
# SPDX-License-Identifier: Apache-2.0
"""moe_tp_decode's in-kernel all-reduce schedules on 8 CPU devices.

The checks run this file as a script in a subprocess, because the host device
count (XLA_FLAGS) must be set before JAX starts. They use TPU interpret mode
with the race detector: each schedule against the flat all-reduce on every row
path, bit for bit, on the self-test inputs (exact sums) and on random
partials. They check the DMA and semaphore protocols and the arithmetic, not
Mosaic lowering, VMEM limits or TPU timing.
"""

import contextlib
import io
import json
import os
import subprocess
import sys

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.experimental.moe_tp_decode import all_reduce

N_RANKS = 8
# GLM-5.2's hidden size: 6 lane groups per chunk over 8 ranks (the fold path
# exists, at 2 rows).
H = 6144
# name: (rows, make_spec kwargs, staged). staged: the partial is stored in
# out_ref first and handed to epilogue_staged.
CASES = {
    "staged": (32, {}, True),
}


def _staged_standalone(spec):
    """all_reduce.standalone with the partial staged by the caller."""

    def kernel(meta_ref, x_ref, out_ref, *scr):
        all_reduce.prologue(spec)
        nv = jnp.minimum(jnp.maximum(meta_ref[0], 0), spec.m)
        row = lax.broadcasted_iota(jnp.int32, out_ref.shape, 0)
        out_ref[...] = jnp.where(row < nv, x_ref[...].astype(jnp.float32), 0.0).astype(
            out_ref.dtype
        )
        all_reduce.epilogue_staged(spec, meta_ref[1], meta_ref[0], out_ref, scr)

    vmem = pl.BlockSpec(memory_space=pltpu.VMEM)
    return pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((spec.m, spec.h), jnp.bfloat16),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            in_specs=[vmem],
            out_specs=vmem,
            scratch_shapes=all_reduce.scratch_shapes(spec),
        ),
        compiler_params=pltpu.CompilerParams(collective_id=all_reduce.COLLECTIVE_ID),
    )


def _interpret(fn, *args):
    """fn(*args) with fresh interpreter state; (out, whether races were found)."""
    from jax._src.pallas.mosaic.interpret import interpret_pallas_call

    pltpu.reset_tpu_interpret_mode_state()
    with contextlib.redirect_stdout(io.StringIO()):
        out = np.asarray(jax.block_until_ready(fn(*args)))
    return out, bool(interpret_pallas_call.races.races_found)


def _tpu7x():
    return pltpu.get_tpu_info_for_chip(pltpu.ChipVersion.TPU_7X, 1)


def _worker():
    from jax._src.pallas.mosaic import tpu_info
    from jax.sharding import Mesh
    from jax.sharding import PartitionSpec as P

    pltpu.get_tpu_info = _tpu7x
    tpu_info.get_tpu_info = _tpu7x
    devices = sorted(jax.devices("cpu"), key=lambda d: d.id)
    assert len(devices) == N_RANKS, devices
    mesh = Mesh(np.asarray(devices), ("d",))
    rank_ids = jnp.arange(N_RANKS, dtype=jnp.int32).reshape(N_RANKS, 1)

    def run(call):
        def body(x, rank, n_valid):
            return call(jnp.stack([n_valid.reshape(()), rank.reshape(())]), x)

        fn = jax.jit(
            jax.shard_map(
                body,
                mesh=mesh,
                in_specs=(P("d"), P("d"), P()),
                out_specs=P("d"),
                check_vma=False,
            )
        )
        return lambda *operands: _interpret(fn, *operands)

    result = {}
    key = jax.random.key(0)
    for name, (m, kwargs, staged) in CASES.items():
        flat = all_reduce.make_spec(N_RANKS, m, H)
        spec = all_reduce.make_spec(N_RANKS, m, H, **kwargs)
        flat_run = run(all_reduce.standalone(flat))
        run_case = run(
            _staged_standalone(spec) if staged else all_reduce.standalone(spec)
        )
        partials = all_reduce.selftest_inputs(spec)
        noise = jax.random.normal(key, partials.shape).astype(jnp.bfloat16)
        counts = sorted(
            set(all_reduce.selftest_row_counts(spec))
            | set(all_reduce.selftest_row_counts(flat))
        )
        case = dict(exact=True, bitwise=True, races_found=False, counts=counts)
        for n_valid in counts:
            for x in (jnp.asarray(partials, jnp.bfloat16), noise):
                operands = (
                    x.reshape(N_RANKS * m, -1),
                    rank_ids,
                    jnp.asarray([n_valid], jnp.int32),
                )
                want, _ = flat_run(*operands)
                got, races = run_case(*operands)
                want = want.reshape(N_RANKS, m, -1)
                got = got.reshape(N_RANKS, m, -1)
                case["bitwise"] &= bool(
                    np.array_equal(want.view(np.uint16), got.view(np.uint16))
                )
                case["races_found"] |= races
                if x is not noise:
                    case["exact"] &= all(
                        all_reduce.selftest_ok(spec, partials, got[r], n_valid)
                        for r in range(N_RANKS)
                    )
        result[name] = case
    print("RESULT " + json.dumps(result))


@pytest.fixture(scope="module")
def on_8_devices():
    flags = os.environ.get("XLA_FLAGS", "")
    env = dict(
        os.environ,
        JAX_PLATFORMS="cpu",
        XLA_FLAGS=f"{flags} --xla_force_host_platform_device_count={N_RANKS}",
    )
    proc = subprocess.run(
        [sys.executable, __file__],
        env=env,
        capture_output=True,
        text=True,
        timeout=1800,
    )
    lines = [ln for ln in proc.stdout.splitlines() if ln.startswith("RESULT ")]
    assert proc.returncode == 0 and lines, proc.stdout[-3000:] + proc.stderr[-3000:]
    return json.loads(lines[-1][len("RESULT ") :])


@pytest.mark.parametrize("name", list(CASES))
def test_schedule_is_bitwise_on_8_devices(on_8_devices, name):
    case = on_8_devices[name]
    assert case["exact"], case
    assert case["bitwise"], case
    assert not case["races_found"], case


if __name__ == "__main__":
    # Around everything: pallas_call reads the mode when it is built.
    with pltpu.force_tpu_interpret_mode(pltpu.InterpretParams(detect_races=True)):
        _worker()
