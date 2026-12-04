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
import dataclasses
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
# "epilogue" (epilogue), "staged" (stored in out_ref, then epilogue_staged),
# "lazy" (epilogue_staged's stage_all / stage_chunk callbacks) or "by_piece"
# (stage_all / stage_piece).
CASES = {
    "staged": (32, {}, "staged"),
    # Chip pairs from 16 rows: the trim and full paths; the fold path flat.
    "rs_pairs": (32, {"rs_pair_rows": 16}, "epilogue"),
    # Chip pairs on the full path only, staged chunk by chunk; trim flat.
    "rs_pairs_full_lazy": (32, {"rs_pair_rows": 32}, "lazy"),
    "rs_pairs_16_rows_lazy": (16, {"rs_pair_rows": 16}, "lazy"),
    # Chip pairs on the trim path too, staged chunk by chunk.
    "rs_pairs_trim_lazy": (32, {"rs_pair_rows": 16}, "lazy"),
    # The flat exchange in place, in rank or hop order (every path, fold too).
    "flat_opt": (32, {"flat_opt": True}, "epilogue"),
    "flat_opt_hop": (32, {"flat_opt": True, "hop_xor": 3}, "staged"),
    # Chip pairs in hop order on the full path; trim and fold flat in place.
    "rs_pairs_flat_opt_hop": (
        32,
        {"rs_pair_rows": 32, "flat_opt": True, "hop_xor": 2},
        "lazy",
    ),
    # The third (5 rows) and half (8 rows) in-place folds; the measured mix.
    "small_fold": (32, {"small_fold": True}, "epilogue"),
    "small_fold_staged_16_rows": (16, {"small_fold": True}, "staged"),
    "measured_mix": (
        48,
        {
            "pair_rows": 32,
            "rs_pair_rows": 32,
            "flat_opt": True,
            "hop_xor": 3,
            "small_fold": True,
        },
        "lazy",
    ),
    # Chip pairs in 3 / 2 pieces: whole-chunk staging, staging by piece, hop.
    "rs_pairs_pieces3": (32, {"rs_pair_rows": 16, "fp_pieces": 3}, "epilogue"),
    "rs_pairs_pieces2_lazy": (32, {"rs_pair_rows": 32, "fp_pieces": 2}, "lazy"),
    "rs_pairs_pieces3_by_piece": (
        32,
        {"rs_pair_rows": 16, "fp_pieces": 3},
        "by_piece",
    ),
    # Pieces in hop order with the partial given whole (the dense schedule).
    "rs_pairs_pieces3_hop": (
        32,
        {"rs_pair_rows": 16, "flat_opt": True, "hop_xor": 3, "fp_pieces": 3},
        "epilogue",
    ),
    "measured_mix_pieces": (
        48,
        {
            "pair_rows": 32,
            "rs_pair_rows": 32,
            "flat_opt": True,
            "hop_xor": 3,
            "small_fold": True,
            "fp_pieces": 3,
        },
        "by_piece",
    ),
}


def _bf16(a):
    return np.asarray(jnp.asarray(a, jnp.bfloat16).astype(jnp.float32))


def _near(spec):
    return [d for d in (1, 2, 3) if d != spec.hop_xor]


def _rs_pairs_sum(spec, x):
    """The chip-paired all-reduce's arithmetic on x [n, m, h] (f32 holding
    bf16 values): per owner chunk, its chip's sum, rounded to bf16, plus the
    other chips' rounded sums (in chip-slot order, or with hop_xor one at a
    time, the neighbour chips first), rounded to bf16."""
    n, _, h = x.shape
    chips, cw = n // 2, h // n
    out = np.zeros(x.shape[1:], np.float32)
    for r in range(n):
        parity, chip, cols = r % 2, r // 2, slice(r * cw, (r + 1) * cw)

        def chip_sum(c, cols=cols, parity=parity):
            return _bf16(x[2 * c + parity][:, cols] + x[2 * c + 1 - parity][:, cols])

        acc = chip_sum(chip)
        if spec.hop_xor:
            for d in _near(spec) + [spec.hop_xor]:
                acc = acc + chip_sum(chip ^ d)
        else:
            others = [chip_sum((chip - k) % chips) for k in range(1, chips)]
            if others:
                total = others[0]
                for v in others[1:]:
                    total = total + v
                acc = acc + total
        out[:, cols] = _bf16(acc)
    return out


def _in_place_sum(spec, x, hk):
    """_exchange_in_place's arithmetic: per owner, its own value plus the
    other ranks' in receive order, rounded to bf16. hk: the width of the
    matrix the path exchanges (h, or h / k on a fold path, whose chunk r
    holds column block r of each of the k column blocks)."""
    n, _, h = x.shape
    owner = (np.arange(h) % hk) // (hk // n)
    out = np.zeros(x.shape[1:], np.float32)
    for r in range(n):
        if spec.hop_xor:
            masks = [
                mask
                for d in (spec.hop_xor, *_near(spec))
                for mask in (2 * d ^ 1, 2 * d)
            ] + [1]
            order = [r ^ mask for mask in reversed(masks)]
        else:
            order = [(r - step) % n for step in range(1, n)]
        cols = owner == r
        acc = x[r][:, cols]
        for q in order:
            acc = acc + x[q][:, cols]
        out[:, cols] = _bf16(acc)
    return out


def _path(spec, nv):
    """(kind, rows exchanged, columns exchanged) of the row path for nv."""
    h, tr = spec.h, spec.tile_rows
    if nv == 0:
        return "zero", 0, 0
    if spec.fold and nv <= spec.fold_rows:
        return "fold", tr, h // spec.lane_groups
    if nv <= spec.third_fold_rows:
        return "third", tr, h // 3
    if nv <= spec.half_fold_rows:
        return "half", tr, h // 2
    rows = tr if nv <= tr < spec.m else spec.m
    return ("trim" if rows < spec.m else "full"), rows, h


def _expected(spec, x, nv, flat_out):
    """What every rank's output must equal: the flat all-reduce's output, or
    the arithmetic of the chip-paired or in-place exchange the path runs."""
    kind, rows, cols = _path(spec, nv)
    whole = kind in ("trim", "full")
    x = np.asarray(x, np.float32).copy()
    x[:, nv:] = 0
    if whole and spec.rs_pairs(rows):
        want = _rs_pairs_sum(spec, x)
    elif (
        spec.flat_opt
        and kind != "zero"
        and not (whole and (spec.pairs(rows) or spec.pieced(rows)))
    ):
        want = _in_place_sum(spec, x, cols)
    else:
        return flat_out
    want[nv:] = 0
    return want.astype(jnp.bfloat16)


def _staged_standalone(spec, how):
    """all_reduce.standalone with the partial staged by the caller: up front
    ("staged"), or through epilogue_staged's callbacks ("lazy", "by_piece")."""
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

        def stage_piece(t, off, width, rows, n_valid):
            stage(rows, pl.ds(pl.multiple_of(t * cw + off, 128), width), n_valid)

        if how != "staged":
            all_reduce.epilogue_staged(
                spec,
                meta_ref[1],
                meta_ref[0],
                out_ref,
                scr,
                stage_all=stage_all,
                stage_chunk=stage_chunk if how == "lazy" else None,
                stage_piece=stage_piece if how == "by_piece" else None,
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
            else _staged_standalone(spec, how)
        )
        partials = all_reduce.selftest_inputs(spec)
        # Chip c's noise is scaled by 2 ** (8 * c), so that the f32 sums, of
        # the 8 values and of the 4 chip sums, depend on their order.
        scale = 2.0 ** (8 * (np.arange(N_RANKS) // 2))
        noise = jax.random.normal(key, partials.shape) * scale[:, None, None]
        noise = noise.astype(jnp.bfloat16)
        # The same spec without the order under test, whose expected output
        # must differ somewhere for the case to check that order.
        plain = (
            dataclasses.replace(spec, hop_xor=0)
            if spec.hop_xor
            else dataclasses.replace(spec, flat_opt=False)
            if spec.flat_opt
            else None
        )
        # Plus the lowest count of each path above the fold path, so that its
        # padding rows are masked.
        counts = sorted(
            set(all_reduce.selftest_row_counts(spec))
            | set(all_reduce.selftest_row_counts(flat))
            | {spec.fold_rows + 1}
            | ({spec.third_fold_rows + 1} if spec.third_fold_rows else set())
        )
        case = dict(
            exact=True,
            bitwise=True,
            races_found=False,
            counts=counts,
            order_matters=plain is None,
        )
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
                flat0 = flat_out.reshape(N_RANKS, m, -1)[0]
                want = _expected(spec, x, n_valid, flat0)
                if plain is not None and x is noise:
                    case["order_matters"] |= not np.array_equal(
                        np.asarray(want),
                        np.asarray(_expected(plain, x, n_valid, flat0)),
                    )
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
    # A case for a summation order has inputs on which that order matters.
    assert case["order_matters"], case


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


def test_detect_2x2_diag_xor():
    def places(chip_coords):
        return [(chip_coords[d // 2], d % 2) for d in range(2 * len(chip_coords))]

    # Chips c at (c % 2, c // 2): c and c ^ 3 are diagonal.
    assert all_reduce.detect_2x2_diag_xor(places([(0, 0), (1, 0), (0, 1), (1, 1)])) == 3
    assert all_reduce.detect_2x2_diag_xor(places([(0, 0), (1, 1), (0, 1), (1, 0)])) == 1
    # A row of 4 chips, 16 cores, or no chip pairs: none.
    assert all_reduce.detect_2x2_diag_xor(places([(0, 0), (1, 0), (2, 0), (3, 0)])) == 0
    assert all_reduce.detect_2x2_diag_xor(places([(0, 0), (1, 0)] * 4)) == 0
    swapped = places([(0, 0), (1, 0), (0, 1), (1, 1)])
    swapped[1], swapped[2] = swapped[2], swapped[1]
    assert all_reduce.detect_2x2_diag_xor(swapped) == 0
    # Mesh indices 1 and 3 on each other's chips: a 2x2 torus of chips, but
    # 2i and 2i + 1 are not one chip's cores.
    crossed = places([(0, 0), (1, 0), (0, 1), (1, 1)])
    crossed[1], crossed[3] = crossed[3], crossed[1]
    assert all_reduce.detect_2x2_diag_xor(crossed) == 0


def test_hop_order_needs_8_ranks_and_a_flat_or_paired_exchange(monkeypatch):
    monkeypatch.setattr(pltpu, "get_tpu_info", _tpu7x)
    spec = all_reduce.make_spec(N_RANKS, 32, H, flat_opt=True, hop_xor=3)
    assert all_reduce.kernel_name(spec).endswith("-flo-hop3")
    assert all_reduce.make_spec(N_RANKS, 32, H, hop_xor=3).hop_xor == 0
    assert all_reduce.make_spec(16, 32, H, flat_opt=True, hop_xor=3).hop_xor == 0


def test_small_fold_paths(monkeypatch):
    monkeypatch.setattr(pltpu, "get_tpu_info", _tpu7x)
    # 6 lane groups per chunk: fold 2 rows, third 5, half 8, then trim 16.
    spec = all_reduce.make_spec(N_RANKS, 32, H, small_fold=True)
    assert (spec.fold_rows, spec.third_fold_rows, spec.half_fold_rows) == (2, 5, 8)
    assert all_reduce.selftest_row_counts(spec) == [32, 2, 5, 8, 16, 0]
    assert all_reduce.kernel_name(spec).endswith("-sfold")
    # 2 lane groups: the fold path already covers half a tile.
    narrow = all_reduce.make_spec(N_RANKS, 32, 2048, small_fold=True)
    assert (narrow.third_fold_rows, narrow.half_fold_rows) == (0, 0)
    assert all_reduce.make_spec(N_RANKS, 32, H).half_fold_rows == 0


def test_fp_pieces_spec(monkeypatch):
    monkeypatch.setattr(pltpu, "get_tpu_info", _tpu7x)
    spec = all_reduce.make_spec(N_RANKS, 32, H, rs_pair_rows=16, fp_pieces=3)
    assert spec.fp_pieces == 3
    assert all_reduce.kernel_name(spec).endswith("-p3")
    # Pieces need chip pairs and must divide the 6 lane groups per chunk.
    assert all_reduce.make_spec(N_RANKS, 32, H, fp_pieces=3).fp_pieces == 1
    assert (
        all_reduce.make_spec(N_RANKS, 32, H, rs_pair_rows=16, fp_pieces=4).fp_pieces
        == 1
    )
    names = all_reduce._scratch_names(spec)
    shapes = dict(zip(names, all_reduce.scratch_shapes(spec), strict=True))
    # 3 pieces x 3 remote chips; 4 own + 3 rest-of-chunk mate semaphores.
    assert shapes["rs_recv"].shape == (9,)
    assert shapes["mate_recv"].shape == (7,)
    assert shapes["ag_recv"].shape == (3 * N_RANKS,)
