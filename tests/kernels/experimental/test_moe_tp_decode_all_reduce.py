# Copyright 2026 Google LLC
# SPDX-License-Identifier: Apache-2.0
"""moe_tp_decode's in-kernel all-reduce schedules on 8 CPU devices.

The checks run this file as a script in a subprocess, because the host device
count (XLA_FLAGS) must be set before JAX starts. They use TPU interpret mode
with the race detector: each schedule on every row path, bit for bit, against
the flat all-reduce or, where it rounds differently (chip-paired
reduce-scatter), a numpy model of its roundings, on the self-test inputs
(exact sums) and on random partials. They check the DMA and semaphore
protocols and the arithmetic, not Mosaic lowering, VMEM limits or TPU timing.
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
# name: (rows, make_spec kwargs, how the partial reaches the epilogue):
# "epilogue" (epilogue), "staged" (stored in out_ref, then epilogue_staged) or
# "lazy" (epilogue_staged's stage_all / stage_chunk callbacks).
CASES = {
    "staged": (32, {}, "staged"),
    # Chip pairs from 16 rows: the trim and full paths; the fold path flat.
    "rs_pairs": (32, {"rs_pair_rows": 16}, "epilogue"),
    # Chip pairs on the full path only, staged chunk by chunk; trim flat.
    "rs_pairs_full_lazy": (32, {"rs_pair_rows": 32}, "lazy"),
    "rs_pairs_16_rows_lazy": (16, {"rs_pair_rows": 16}, "lazy"),
    # Chip pairs on the trim path too, staged chunk by chunk.
    "rs_pairs_trim_lazy": (32, {"rs_pair_rows": 16}, "lazy"),
}


def _bf16(a):
    return np.asarray(jnp.asarray(a, jnp.bfloat16).astype(jnp.float32))


def _rs_pairs_sum(x):
    """The chip-paired all-reduce's arithmetic on x [n, m, h] (f32 holding
    bf16 values): per owner chunk, its chip's sum, rounded to bf16, plus the
    other chips' rounded sums in chip-slot order, rounded to bf16."""
    n, _, h = x.shape
    chips, cw = n // 2, h // n
    out = np.zeros(x.shape[1:], np.float32)
    for r in range(n):
        parity, chip, cols = r % 2, r // 2, slice(r * cw, (r + 1) * cw)
        acc = _bf16(x[r][:, cols] + x[r ^ 1][:, cols])
        slices = None
        for slot in range(chips - 1):
            c = (chip - slot - 1) % chips
            v = _bf16(x[2 * c + parity][:, cols] + x[2 * c + 1 - parity][:, cols])
            slices = v if slices is None else slices + v
        out[:, cols] = _bf16(acc if slices is None else acc + slices)
    return out


def _path_rows(spec, nv):
    """The rows the row path for nv exchanges, None on the fold or zero path."""
    if nv == 0 or (spec.fold and nv <= spec.fold_rows):
        return None
    return spec.tile_rows if nv <= spec.tile_rows < spec.m else spec.m


def _expected(spec, x, nv, flat_out):
    """What every rank's output must equal: the flat all-reduce's output, or
    on a chip-paired path the chip-paired arithmetic."""
    rows = _path_rows(spec, nv)
    if rows is None or not spec.rs_pairs(rows):
        return flat_out
    want = _rs_pairs_sum(np.asarray(x, np.float32))
    want[nv:] = 0
    return want.astype(jnp.bfloat16)


def _staged_standalone(spec, lazy):
    """all_reduce.standalone with the partial staged by the caller: up front,
    or (lazy) through epilogue_staged's callbacks."""
    cw = spec.chunk

    def kernel(meta_ref, x_ref, out_ref, *scr):
        all_reduce.prologue(spec)
        nv = jnp.minimum(jnp.maximum(meta_ref[0], 0), spec.m)

        def stage(rows, cols, n_valid):
            row = lax.broadcasted_iota(jnp.int32, (rows, cols.size), 0)
            x = x_ref[pl.ds(0, rows), cols].astype(jnp.float32)
            out_ref[pl.ds(0, rows), cols] = jnp.where(row < n_valid, x, 0.0).astype(
                out_ref.dtype
            )

        def stage_all():
            stage(spec.m, pl.ds(0, spec.h), nv)

        def stage_chunk(t, rows, n_valid):
            stage(rows, pl.ds(pl.multiple_of(t * cw, cw), cw), n_valid)

        if lazy:
            all_reduce.epilogue_staged(
                spec,
                meta_ref[1],
                meta_ref[0],
                out_ref,
                scr,
                stage_all=stage_all,
                stage_chunk=stage_chunk,
            )
        else:
            stage_all()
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
    for name, (m, kwargs, how) in CASES.items():
        flat = all_reduce.make_spec(N_RANKS, m, H)
        spec = all_reduce.make_spec(N_RANKS, m, H, **kwargs)
        flat_run = run(all_reduce.standalone(flat))
        run_case = run(
            all_reduce.standalone(spec)
            if how == "epilogue"
            else _staged_standalone(spec, lazy=how == "lazy")
        )
        partials = all_reduce.selftest_inputs(spec)
        noise = jax.random.normal(key, partials.shape).astype(jnp.bfloat16)
        # Plus one count with padding rows on the trim path.
        counts = sorted(
            set(all_reduce.selftest_row_counts(spec))
            | set(all_reduce.selftest_row_counts(flat))
            | {spec.fold_rows + 1}
        )
        case = dict(exact=True, bitwise=True, races_found=False, counts=counts)
        for n_valid in counts:
            for x in (jnp.asarray(partials, jnp.bfloat16), noise):
                operands = (
                    x.reshape(N_RANKS * m, -1),
                    rank_ids,
                    jnp.asarray([n_valid], jnp.int32),
                )
                flat_out, _ = flat_run(*operands)
                got, races = run_case(*operands)
                got = got.reshape(N_RANKS, m, -1)
                want = _expected(spec, x, n_valid, flat_out.reshape(N_RANKS, m, -1)[0])
                case["bitwise"] &= all(
                    np.array_equal(np.asarray(want).view(np.uint16), g.view(np.uint16))
                    for g in got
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


def test_rs_pairs_spec(monkeypatch):
    monkeypatch.setattr(pltpu, "get_tpu_info", _tpu7x)
    # The rows round up to the paths that exist: trim (16) or full (m).
    rounded = [
        all_reduce.make_spec(N_RANKS, 32, H, rs_pair_rows=r).rs_pair_rows
        for r in (0, 1, 16, 17, 33)
    ]
    assert rounded == [0, 16, 16, 32, 0]
    spec = all_reduce.make_spec(N_RANKS, 32, H, rs_pair_rows=32)
    assert all_reduce.kernel_name(spec).endswith("-rspairs_32")
    assert not spec.rs_pairs(16) and spec.rs_pairs(32)
    with pytest.raises(ValueError, match="even n"):
        all_reduce.make_spec(3, 32, 3 * 128, rs_pair_rows=16)
    # Every path chip-paired and no fold: no flat receive slots.
    no_fold = all_reduce.make_spec(N_RANKS, 16, 1024, rs_pair_rows=16)
    assert "recv" not in all_reduce._scratch_names(no_fold)
    assert len(all_reduce.scratch_shapes(no_fold)) == len(
        all_reduce._scratch_names(no_fold)
    )
