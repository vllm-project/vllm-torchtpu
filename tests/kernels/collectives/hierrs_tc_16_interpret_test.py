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
"""CPU Pallas-interpreter parity and race-detection tests for kernel_stream_16.

Runs `reduce_scatter_stream_16_local` (directly and through
`dispatch.make_reduce_scatter_fn`) across 16 host CPU devices under
`pltpu.InterpretParams(detect_races=True)`, covering `bf16` and `fp8`, identity
and TPU v7x `ep_rank_order` permutations, and `num_blocks` in 1..7 (all drain
branches, slot reuse with 5 slots and, forced, with 4) plus non-16-aligned
`block_rows=24`.
"""

import contextlib
import os
import subprocess
import sys
from unittest import mock

import jax
import jax.numpy as jnp
import numpy as np
from jax._src.pallas.mosaic.interpret import interpret_pallas_call as ipc
from jax.experimental.pallas import tpu as pltpu
from jax.sharding import Mesh, NamedSharding
from jax.sharding import PartitionSpec as P

from vllm_torchtpu.kernels.collectives.hierrs_tc import (
    dispatch,
    kernel_stream_16,
)

_NUM_DEVICES = 16
# 512 = 4 * 128 -> uneven column strips (256, 128, 128) with small CPU runtime.
_HIDDEN = 512
_IDENTITY_ORDER = tuple(range(_NUM_DEVICES))
_EP_ORDER = (8, 9, 14, 15, 10, 11, 12, 13, 0, 1, 6, 7, 2, 3, 4, 5)
_DEVICE_COUNT_FLAG = "--xla_force_host_platform_device_count"
_CHILD_TIMEOUT_S = 600
# Wires: (fp8_comm, fp8_static_scale); "fp8row" scales each row by itself.
_WIRES = {"bf16": (False, None), "fp8": (True, 16.0), "fp8row": (True, None)}


def _numpy_ref(x_bf16_np: np.ndarray, order: tuple[int, ...]) -> np.ndarray:
    """Independent float64 reduce-scatter matching `order[m]` at mesh index m."""
    rows, hidden = x_bf16_np.shape[1], x_bf16_np.shape[2]
    chunk = rows // _NUM_DEVICES
    total = (
        x_bf16_np.astype(np.float64).sum(axis=0).reshape(_NUM_DEVICES, chunk, hidden)
    )
    return total[np.asarray(order)]


def _assert_close_snr(got: np.ndarray, ref: np.ndarray, *, fp8: bool, ctx: str) -> None:
    assert np.all(np.isfinite(got)), f"non-finite output for {ctx}"
    diff = got.astype(np.float64) - ref
    ref_sq = float(np.sum(ref * ref))
    diff_sq = float(np.sum(diff * diff))
    snr_db = 10.0 * np.log10(ref_sq / max(diff_sq, 1e-30))
    min_snr = 25.0 if fp8 else 42.0
    max_abs = float(np.max(np.abs(diff)))
    assert snr_db >= min_snr, (
        f"{ctx}: SNR={snr_db:.2f} dB < {min_snr:.1f} dB (max_abs={max_abs:.4e})"
    )
    if fp8:
        # BF16 gives ~49 dB on these inputs; < 40 dB proves the FP8 wire ran.
        assert snr_db < 40.0, f"{ctx}: SNR={snr_db:.2f} dB unexpectedly matches BF16"


def _assert_rows_close(got: np.ndarray, ref: np.ndarray, *, ctx: str) -> None:
    """Every output row within FP8 rounding of its own magnitude: a scale
    shared across rows would clip the large rows or flush the small ones."""
    assert np.all(np.isfinite(got)), f"non-finite output for {ctx}"
    ref2 = ref.reshape(-1, ref.shape[-1])
    diff = got.reshape(ref2.shape).astype(np.float64) - ref2
    rel = np.sqrt((diff * diff).mean(1) / np.maximum((ref2 * ref2).mean(1), 1e-300))
    assert rel.max() < 0.08, f"{ctx}: worst row relative RMS error {rel.max():.3f}"


def _row_spread_input(rng, rows: int) -> np.ndarray:
    """N(0, 0.25) rows times a per-row magnitude from 1e-3 to 2e3."""
    x = rng.standard_normal((_NUM_DEVICES, rows, _HIDDEN)) * 0.25
    mag = 10.0 ** rng.uniform(-3.0, 3.3, size=(1, rows, 1))
    return (x * mag).astype(np.float32)


def _run_in_process() -> None:
    devs = jax.devices("cpu")
    assert len(devs) >= _NUM_DEVICES, (
        f"Expected >= {_NUM_DEVICES} CPU devices, found {len(devs)}"
    )
    mesh = Mesh(np.array(devs[:_NUM_DEVICES]), ("x",))
    spec = P("x", None)
    sharding = NamedSharding(mesh, spec)
    interpret = pltpu.InterpretParams(detect_races=True)

    # Through dispatch.make_reduce_scatter_fn:
    # rows = 128 (nb=1), 256 (nb=2), 384 (nb=3), 640 (nb=5, exercises slot reuse).
    cases = [
        (128, "bf16", _IDENTITY_ORDER, 0),
        (256, "bf16", _EP_ORDER, 1),
        (384, "bf16", _EP_ORDER, 2),
        (640, "bf16", _EP_ORDER, 3),
        (128, "fp8", _EP_ORDER, 4),
        (384, "fp8", _IDENTITY_ORDER, 5),
        (640, "fp8", _EP_ORDER, 6),
        (256, "fp8row", _EP_ORDER, 7),
        (640, "fp8row", _IDENTITY_ORDER, 8),
    ]
    with (
        mock.patch.object(dispatch, "FP8_MIN_BYTES", 0),
        mock.patch.object(dispatch, "FP8_MIN_BYTES_16", 0),
    ):
        for rows, wire, order, seed in cases:
            fp8, static_scale = _WIRES[wire]
            rng = np.random.default_rng(seed)
            if wire == "fp8row":
                x_host = _row_spread_input(rng, rows)
            else:
                x_host = (
                    rng.standard_normal((_NUM_DEVICES, rows, _HIDDEN)) * 0.25
                ).astype(np.float32)
            x_bf16 = jnp.asarray(x_host, dtype=jnp.bfloat16)
            x_bf16_np = np.asarray(x_bf16, dtype=np.float32)
            x_global = jax.device_put(
                x_bf16.reshape(_NUM_DEVICES * rows, _HIDDEN), sharding
            )
            rs_fn = dispatch.make_reduce_scatter_fn(
                mesh,
                order,
                axis_name="x",
                fp8_comm=fp8,
                fp8_static_scale=static_scale,
                interpret=interpret,
            )
            got = np.asarray(jax.device_get(jax.jit(rs_fn)(x_global)), dtype=np.float32)
            got = got.reshape(_NUM_DEVICES, rows // _NUM_DEVICES, _HIDDEN)
            ref = _numpy_ref(x_bf16_np, order)
            ctx = f"dispatch rows={rows} wire={wire}"
            if wire == "fp8row":
                _assert_rows_close(got, ref, ctx=ctx)
            else:
                _assert_close_snr(got, ref, fp8=fp8, ctx=ctx)
            assert ipc.races is not None and not ipc.races.races_found, (
                f"DMA race detected for rows={rows} wire={wire}"
            )

    # Explicit block_rows=8 at rows=512 (num_blocks=4 drain branch),
    # block_rows=24 at rows=384 (non-16-aligned gcd(24, 16) = 8 sub-tile), and
    # num_blocks=7 with 5 slots and forced to 4 (slot reuse on both schedules).
    for rows, block_rows, wire, seed, slots in [
        (512, 8, "bf16", 10, None),
        (512, 8, "fp8", 11, None),
        (384, 24, "bf16", 12, None),
        (384, 24, "fp8", 13, None),
        (384, 24, "fp8row", 14, None),
        (896, 8, "fp8row", 15, None),
        (896, 8, "fp8row", 16, 4),
        (896, 8, "bf16", 17, 4),
    ]:
        fp8, static_scale = _WIRES[wire]
        rng = np.random.default_rng(seed)
        if wire == "fp8row":
            x_host = _row_spread_input(rng, rows)
        else:
            x_host = (rng.standard_normal((_NUM_DEVICES, rows, _HIDDEN)) * 0.25).astype(
                np.float32
            )
        x_bf16 = jnp.asarray(x_host, dtype=jnp.bfloat16)
        x_bf16_np = np.asarray(x_bf16, dtype=np.float32)
        x_global = jax.device_put(
            x_bf16.reshape(_NUM_DEVICES * rows, _HIDDEN), sharding
        )

        @jax.jit
        def _run(z, br=block_rows, use_fp8=fp8, scale=static_scale):
            @jax.shard_map(mesh=mesh, in_specs=spec, out_specs=spec, check_vma=False)
            def _local(part):
                return kernel_stream_16.reduce_scatter_stream_16_local(
                    part,
                    axis_name="x",
                    fp8_comm=use_fp8,
                    fp8_static_scale=scale,
                    order=_EP_ORDER,
                    block_rows=br,
                    interpret=interpret,
                )

            return _local(z)

        forced = (
            mock.patch.object(kernel_stream_16, "_slots_16", lambda *_, n=slots: n)
            if slots is not None
            else contextlib.nullcontext()
        )
        with forced:
            got = np.asarray(jax.device_get(_run(x_global)), dtype=np.float32)
        got = got.reshape(_NUM_DEVICES, rows // _NUM_DEVICES, _HIDDEN)
        ref = _numpy_ref(x_bf16_np, _EP_ORDER)
        ctx = f"explicit rows={rows} br={block_rows} wire={wire} slots={slots}"
        if wire == "fp8row":
            _assert_rows_close(got, ref, ctx=ctx)
        else:
            _assert_close_snr(got, ref, fp8=fp8, ctx=ctx)
        assert ipc.races is not None and not ipc.races.races_found, (
            f"DMA race detected for rows={rows} br={block_rows} wire={wire}"
        )


def test_16_device_stream_interpret_parity_and_race_free() -> None:
    """Verify 16-device kernel parity and absence of DMA races on CPU."""
    if len(jax.devices("cpu")) >= _NUM_DEVICES:
        _run_in_process()
        return
    flags = [
        f
        for f in os.environ.get("XLA_FLAGS", "").split()
        if not f.startswith(_DEVICE_COUNT_FLAG)
    ]
    env = dict(
        os.environ,
        JAX_PLATFORMS="cpu",
        MALLOC_ARENA_MAX="2",
        XLA_FLAGS=" ".join([*flags, f"{_DEVICE_COUNT_FLAG}={_NUM_DEVICES}"]),
    )
    out = subprocess.run(
        [sys.executable or "python3", __file__],
        env=env,
        capture_output=True,
        text=True,
        timeout=_CHILD_TIMEOUT_S,
    )
    assert out.returncode == 0, out.stdout[-2000:] + out.stderr[-4000:]


if __name__ == "__main__":
    _run_in_process()
