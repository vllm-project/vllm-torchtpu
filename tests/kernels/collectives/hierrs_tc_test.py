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
"""Tests for the hierrs_tc reduce-scatter kernels."""

import math
from unittest import mock

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from absl.testing import absltest, parameterized
from jax._src import test_util as jtu

from vllm_torchtpu.kernels.collectives.hierrs_tc import config as hrs_config
from vllm_torchtpu.kernels.collectives.hierrs_tc import (
    dispatch,
    kernel_oneshot_rs_ag,
    kernel_stream,
    kernel_stream_16,
    topology,
)
from vllm_torchtpu.kernels.collectives.hierrs_tc import wrapper as hrs
from vllm_torchtpu.kernels.fp8_wire import FP8_E4M3_MAX
from vllm_torchtpu.kernels.quantized_matmul.util import quantize_block

jax.config.parse_flags_with_absl()

P = jax.sharding.PartitionSpec

# EP rank at each mesh index of a tpu7x host's ascending-device-id EP mesh.
_TPU7X_RANK_AT_MESH_INDEX = (0, 1, 6, 7, 2, 3, 4, 5)


def _make_mesh(num_devices: int, axis_name: str) -> jax.sharding.Mesh:
    # Not jax.make_mesh: given devices, it reorders them into a ring and
    # chip ^ 2 becomes the diagonal chip.
    devices = sorted(jax.devices(), key=lambda d: d.id)[:num_devices]
    return jax.sharding.Mesh(np.asarray(devices), (axis_name,))


def _hierarchical_reduce_scatter(
    x, *, mesh, in_specs, num_micro_batches=None, **fp8_kwargs
):
    return jax.shard_map(
        lambda local_x: hrs.hierarchical_reduce_scatter_local(
            local_x,
            num_devices=mesh.devices.size,
            num_micro_batches=num_micro_batches,
            **fp8_kwargs,
        ),
        mesh=mesh,
        in_specs=in_specs,
        out_specs=in_specs,
        check_vma=False,
    )(x)


def _reduce_scatter_stream(x, *, mesh, order=None, **fp8_kwargs):
    axis = mesh.axis_names[0]
    spec = P(axis, None)
    return jax.shard_map(
        lambda local_x: kernel_stream.reduce_scatter_stream_local(
            local_x, axis_name=axis, order=order, **fp8_kwargs
        ),
        mesh=mesh,
        in_specs=spec,
        out_specs=spec,
        check_vma=False,
    )(x)


# The kernel and psum sum in different orders, so near-zero outputs defeat
# an elementwise rtol; measured agreement is ~48 dB.
_MIN_BF16_SNR_DB = 40.0
# One e4m3 rounding is ~32 dB, and the wire rounds at both hypercube steps
# (~31.5 dB modelled). Less than this is a kernel bug, not FP8.
_MIN_FP8_SNR_DB = 28.0

_BF16_TRUTH_SLACK = 1.5

_EPS = 1e-6


def _reduce_scatter_epilogue(
    x, residual, post_norm_weight, scale, next_norm_weight, *, mesh, order, fp8_wire
):
    """Outputs are stacked by mesh index."""
    axis = mesh.axis_names[0]
    sharded, replicated = P(axis, None), P()

    def local(x, residual, post_norm_weight, scale, next_norm_weight):
        out = kernel_stream.reduce_scatter_epilogue_stream_local(
            x,
            residual,
            post_norm_weight=post_norm_weight,
            scale=scale,
            next_norm_weight=next_norm_weight,
            eps=_EPS,
            axis_name=axis,
            order=order,
            fp8_wire=fp8_wire,
        )
        return out[0] if next_norm_weight is None else out

    return jax.shard_map(
        local,
        mesh=mesh,
        in_specs=(sharded, sharded, replicated, replicated, replicated),
        out_specs=sharded if next_norm_weight is None else (sharded,) * 3,
        check_vma=False,
    )(x, residual, post_norm_weight, scale, next_norm_weight)


def _reduce_scatter_epilogue_oneshot(
    x, residual, post_norm_weight, scale, next_norm_weight, *, mesh, order
):
    """Outputs are stacked by mesh index so every rank's gather is checked."""
    axis = mesh.axis_names[0]
    sharded, replicated = P(axis, None), P()

    def local(x, residual, post_norm_weight, scale, next_norm_weight):
        res_out, gathered_out, xs_out = (
            kernel_oneshot_rs_ag.reduce_scatter_epilogue_oneshot_local(
                x,
                residual,
                post_norm_weight=post_norm_weight,
                scale=scale,
                next_norm_weight=next_norm_weight,
                eps=_EPS,
                axis_name=axis,
                order=order,
            )
        )
        return (
            (res_out, gathered_out)
            if next_norm_weight is None
            else (res_out, gathered_out, xs_out)
        )

    return jax.shard_map(
        local,
        mesh=mesh,
        in_specs=(sharded, sharded, replicated, replicated, replicated),
        out_specs=(sharded, sharded) if next_norm_weight is None else (sharded,) * 3,
        check_vma=False,
    )(x, residual, post_norm_weight, scale, next_norm_weight)


def _rms_norm(x: np.ndarray, weight: np.ndarray) -> np.ndarray:
    return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + _EPS) * weight


def _snr_db(signal: jax.Array, noise: jax.Array) -> float:
    signal_power = float(jnp.sum(signal.astype(jnp.float32) ** 2))
    noise_power = float(jnp.sum(noise.astype(jnp.float32) ** 2))
    if noise_power == 0.0:
        return float("inf")
    return 10.0 * jnp.log10(signal_power / noise_power).item()


def _fp8_snr_db(ref: jax.Array, out: jax.Array) -> float:
    ref_f32 = ref.astype(jnp.float32)
    snr = _snr_db(ref_f32, out.astype(jnp.float32) - ref_f32)
    # Infinite means the output is bit-exact, i.e. the FP8 wire never ran.
    assert math.isfinite(snr), "FP8 output is bit-identical to the reference"
    return snr


def _reference_reduce_scatter(
    x: jax.Array, mesh: jax.sharding.Mesh, in_specs: P
) -> jax.Array:
    axis_name = mesh.axis_names[0]
    num_devices = mesh.devices.size

    def inner(local_x):
        reduced = jax.lax.psum(local_x, axis_name=axis_name)
        idx = jax.lax.axis_index(axis_name)
        chunk = local_x.shape[0] // num_devices
        return jax.lax.dynamic_slice_in_dim(reduced, idx * chunk, chunk, axis=0)

    return jax.shard_map(
        inner,
        mesh=mesh,
        in_specs=in_specs,
        out_specs=in_specs,
        check_vma=False,
    )(x)


@jtu.with_config(jax_numpy_dtype_promotion="standard")
@pytest.mark.tpu_test
@pytest.mark.multichip
class HierarchicalReduceScatterTest(jtu.JaxTestCase):
    def _requires_devices(self, n: int):
        if jax.device_count() < n:
            self.skipTest(f"Need {n} devices, got {jax.device_count()}")

    @parameterized.product(
        num_micro_batches=[1, 2, 4],
        hidden=[4096, 5120],
    )
    def test_correctness_bf16(self, num_micro_batches, hidden):
        self._requires_devices(8)
        axis_name = "x"
        num_devices = jax.device_count()
        mesh = _make_mesh(num_devices, axis_name)

        seq_len = 1024
        in_specs = P(axis_name, None)

        for seed in range(3):
            x = jax.random.normal(
                jax.random.key(seed), (seq_len, hidden), dtype=jnp.bfloat16
            )
            x_sharded = jax.device_put(x, jax.sharding.NamedSharding(mesh, in_specs))

            ref = _reference_reduce_scatter(x_sharded, mesh, in_specs)
            out = _hierarchical_reduce_scatter(
                x_sharded,
                mesh=mesh,
                in_specs=in_specs,
                num_micro_batches=num_micro_batches,
            )

            ref_f32 = jnp.asarray(ref, jnp.float32)
            out_f32 = jnp.asarray(out, jnp.float32)

            snr = _snr_db(ref_f32, out_f32 - ref_f32)
            self.assertGreater(
                snr,
                _MIN_BF16_SNR_DB,
                msg=f"bf16 hidden={hidden} mb={num_micro_batches} seed={seed}: "
                f"SNR {snr:.1f} dB "
                f"< {_MIN_BF16_SNR_DB} dB vs psum reference",
            )

            truth = (
                jnp.asarray(x, jnp.float32)
                .reshape(num_devices, seq_len // num_devices, hidden)
                .sum(axis=0)
            )
            scale = float(jnp.max(jnp.abs(truth))) or 1.0
            err_kernel = float(jnp.max(jnp.abs(out_f32 - truth))) / scale
            err_ref = float(jnp.max(jnp.abs(ref_f32 - truth))) / scale
            self.assertLess(
                err_kernel,
                max(err_ref * _BF16_TRUTH_SLACK, 1e-3),
                msg=f"bf16 hidden={hidden} mb={num_micro_batches} seed={seed}: "
                f"kernel error "
                f"{err_kernel:.4g} vs f32 truth exceeds reference "
                f"{err_ref:.4g} by more than {_BF16_TRUTH_SLACK}x",
            )

            again = _hierarchical_reduce_scatter(
                x_sharded,
                mesh=mesh,
                in_specs=in_specs,
                num_micro_batches=num_micro_batches,
            )
            self.assertTrue(
                bool(jnp.array_equal(jnp.asarray(again, jnp.float32), out_f32)),
                msg=f"bf16 hidden={hidden} mb={num_micro_batches} seed={seed}: "
                f"two runs on "
                f"identical input disagree -- race, not precision",
            )

    @parameterized.product(
        num_micro_batches=[2, 4],
        wire=["bf16", "fp8_static", "fp8_dynamic"],
    )
    def test_no_race_multi_micro_batch(self, num_micro_batches, wire):
        # The write-after-read races showed at 512 local rows, not at 128.
        self._requires_devices(8)
        axis_name = "x"
        num_devices = jax.device_count()
        mesh = _make_mesh(num_devices, axis_name)

        seq_len, hidden = 4096, 4096
        in_specs = P(axis_name, None)
        runs = 12

        x = jax.random.normal(jax.random.key(0), (seq_len, hidden), dtype=jnp.bfloat16)
        x_sharded = jax.device_put(x, jax.sharding.NamedSharding(mesh, in_specs))
        truth = (
            jnp.asarray(x, jnp.float32)
            .reshape(num_devices, seq_len // num_devices, hidden)
            .sum(axis=0)
        )
        scale = float(jnp.max(jnp.abs(truth))) or 1.0
        fp8_comm = wire != "bf16"
        fp8_kw = dict(fp8_static_scale=16.0) if wire == "fp8_static" else {}
        tol = 0.15 if fp8_comm else 0.05

        first, worst = None, 0.0
        for i in range(runs):
            out = jnp.asarray(
                _hierarchical_reduce_scatter(
                    x_sharded,
                    mesh=mesh,
                    in_specs=in_specs,
                    num_micro_batches=num_micro_batches,
                    fp8_comm=fp8_comm,
                    **fp8_kw,
                ),
                jnp.float32,
            )
            worst = max(worst, float(jnp.max(jnp.abs(out - truth))) / scale)
            if first is None:
                first = out
            else:
                self.assertTrue(
                    bool(jnp.array_equal(first, out)),
                    msg=f"mb={num_micro_batches} {wire}: run {i} "
                    f"differs from run 0 on identical input -- race",
                )

        self.assertLess(
            worst,
            tol,
            msg=f"mb={num_micro_batches} {wire}: max relative error "
            f"{worst:.4g} over {runs} runs exceeds {tol}",
        )

    def _shard_on_8_devices(self, x):
        self._requires_devices(8)
        mesh = _make_mesh(8, "x")
        in_specs = P("x", None)
        x_sharded = jax.device_put(x, jax.sharding.NamedSharding(mesh, in_specs))
        return x_sharded, dict(mesh=mesh, in_specs=in_specs)

    @parameterized.product(
        seq_len=[512, 1024, 2048],
        hidden=[2048, 4096, 8192],
    )
    def test_fp8_dynamic_scale_quality(self, seq_len, hidden):
        snr_values = []
        for seed in range(5):
            x_sharded, mesh_kw = self._shard_on_8_devices(
                jax.random.normal(
                    jax.random.key(seed), (seq_len, hidden), dtype=jnp.bfloat16
                )
            )
            ref = _reference_reduce_scatter(x_sharded, **mesh_kw)
            out_fp8 = _hierarchical_reduce_scatter(x_sharded, **mesh_kw, fp8_comm=True)
            snr_values.append(_fp8_snr_db(ref, out_fp8))
        avg_snr = sum(snr_values) / len(snr_values)
        self.assertGreater(
            avg_snr,
            _MIN_FP8_SNR_DB,
            msg=f"seq_len={seq_len} hidden={hidden}: SNR {avg_snr:.1f} dB",
        )

    def test_fp8_dynamic_scale_is_finite_on_wide_range_input(self):
        x_sharded, mesh_kw = self._shard_on_8_devices(
            jax.random.normal(jax.random.key(42), (1024, 4096), dtype=jnp.bfloat16)
            * 10.0
        )
        out = _hierarchical_reduce_scatter(x_sharded, **mesh_kw, fp8_comm=True)
        self.assertTrue(jnp.all(jnp.isfinite(out)))

    @parameterized.parameters(None, 0.0625)
    def test_fp8_zero_input_gives_zero(self, fp8_static_scale):
        x_sharded, mesh_kw = self._shard_on_8_devices(
            jnp.zeros((1024, 4096), dtype=jnp.bfloat16)
        )
        out = _hierarchical_reduce_scatter(
            x_sharded,
            **mesh_kw,
            fp8_comm=True,
            fp8_static_scale=fp8_static_scale,
        )
        self.assertAllClose(out, jnp.zeros_like(out), atol=0.0)

    def _static_scale_for(self, ref):
        # Half the FP8 range: partial sums can exceed the final value.
        max_abs = float(jnp.max(jnp.abs(ref.astype(jnp.float32))))
        return FP8_E4M3_MAX / (2.0 * max(max_abs, 1e-6))

    @parameterized.product(
        seq_len=[1024, 2048],
        hidden=[4096, 8192],
    )
    def test_fp8_static_scale_quality(self, seq_len, hidden):
        snr_values = []
        for seed in range(5):
            x_sharded, mesh_kw = self._shard_on_8_devices(
                jax.random.normal(
                    jax.random.key(seed), (seq_len, hidden), dtype=jnp.bfloat16
                )
            )
            ref = _reference_reduce_scatter(x_sharded, **mesh_kw)
            out_static = _hierarchical_reduce_scatter(
                x_sharded,
                **mesh_kw,
                fp8_comm=True,
                fp8_static_scale=self._static_scale_for(ref),
            )
            self.assertTrue(jnp.all(jnp.isfinite(out_static)))
            snr_values.append(_fp8_snr_db(ref, out_static))
        avg_snr = sum(snr_values) / len(snr_values)
        self.assertGreater(
            avg_snr,
            _MIN_FP8_SNR_DB,
            msg=f"seq_len={seq_len} hidden={hidden}: SNR {avg_snr:.1f} dB",
        )

    def test_fp8_static_scale_tracks_dynamic(self):
        x_sharded, mesh_kw = self._shard_on_8_devices(
            jax.random.normal(jax.random.key(7), (2048, 4096), dtype=jnp.bfloat16)
        )
        ref = _reference_reduce_scatter(x_sharded, **mesh_kw)
        dynamic = _fp8_snr_db(
            ref, _hierarchical_reduce_scatter(x_sharded, **mesh_kw, fp8_comm=True)
        )
        static = _fp8_snr_db(
            ref,
            _hierarchical_reduce_scatter(
                x_sharded,
                **mesh_kw,
                fp8_comm=True,
                fp8_static_scale=self._static_scale_for(ref),
            ),
        )
        self.assertGreater(min(dynamic, static), _MIN_FP8_SNR_DB)
        self.assertLess(abs(dynamic - static), 1.5, msg=f"{dynamic=:.1f} {static=:.1f}")

    @parameterized.parameters(
        # Two micro-batches is where step 1 used to overwrite a step-0 landing
        # slot under skew; four is the control. FP8 runs the static
        # scale, the path the race was reproduced on at 2048 rows.
        ("bf16", 256, 2),
        ("bf16", 512, 2),
        ("bf16", 1024, 4),
        ("fp8", 2048, 2),
        ("fp8", 2048, 4),
    )
    def test_no_race_under_inter_chip_skew(self, wire, local_rows, num_micro_batches):
        self._requires_devices(8)
        axis_name, hidden, n = "x", 4096, 8
        mesh = _make_mesh(n, axis_name)
        in_specs = P(axis_name, None)
        sharding = jax.sharding.NamedSharding(mesh, in_specs)
        wire_kwargs = (
            dict(fp8_comm=True, fp8_static_scale=16.0) if wire == "fp8" else {}
        )
        tol = 0.05
        reps = 4

        # The late chip is held at kernel entry by serial local DMAs, so every
        # other chip starts phase 2 first. Chip 1, then chip 2: the late chip is
        # a step-0 neighbour along each hypercube dim in turn. The copy counts
        # span tens of microseconds to milliseconds: larger shapes need more.
        for late_chip in (1, 2):
            for num_copies in (40, 400, 4000):
                for rep in range(reps):
                    # A fresh input per call: a stale buffer looks right on a
                    # repeat.
                    key = jax.random.key(local_rows + num_micro_batches)
                    for salt in (late_chip, num_copies, rep):
                        key = jax.random.fold_in(key, salt)
                    x = jax.random.normal(
                        key, (n * local_rows, hidden), dtype=jnp.bfloat16
                    )
                    truth = (
                        jnp.asarray(x, jnp.float32)
                        .reshape(n, local_rows, hidden)
                        .sum(axis=0)
                    )
                    out = jnp.asarray(
                        _hierarchical_reduce_scatter(
                            jax.device_put(x, sharding),
                            mesh=mesh,
                            in_specs=in_specs,
                            num_micro_batches=num_micro_batches,
                            _debug_entry_delay=(late_chip, num_copies),
                            **wire_kwargs,
                        ),
                        jnp.float32,
                    )
                    where = (
                        f"{wire} rows={local_rows} mb={num_micro_batches} "
                        f"late_chip={late_chip} copies={num_copies} rep={rep}"
                    )
                    if wire == "fp8":
                        # FP8 rounding is too coarse for a max-error bound, so
                        # score each device's block: one corrupted block fails.
                        worst = min(
                            _snr_db(t, o - t)
                            for t, o in zip(
                                jnp.split(truth, n), jnp.split(out, n), strict=True
                            )
                        )
                        self.assertGreater(
                            worst,
                            _MIN_FP8_SNR_DB,
                            msg=f"{where}: worst block SNR {worst:.1f} dB -- skew race",
                        )
                    else:
                        scale = float(jnp.max(jnp.abs(truth))) or 1.0
                        err = float(jnp.max(jnp.abs(out - truth))) / scale
                        self.assertLess(
                            err,
                            tol,
                            msg=f"{where}: relative error {err:.3g} -- skew race",
                        )

    @parameterized.product(
        fp8_comm=[False, True],
        rows_per_device=[1024, 4096, 16384],
        order=[tuple(range(8)), _TPU7X_RANK_AT_MESH_INDEX],
    )
    def test_stream_matches_reference(self, fp8_comm, rows_per_device, order):
        """Mesh index i gets the sum of row block order[i]."""
        self._requires_devices(8)
        axis_name, hidden, n = "x", 4096, 8
        mesh = _make_mesh(n, axis_name)
        in_specs = P(axis_name, None)
        block = rows_per_device // n
        # A fresh input per case: a stale-buffer bug looks right on a repeat.
        x = jax.random.normal(
            jax.random.key(rows_per_device + 7 * fp8_comm + order[2]),
            (n * rows_per_device, hidden),
            dtype=jnp.bfloat16,
        )
        x_ordered = x.reshape(n, n, block, hidden)[:, list(order)].reshape(x.shape)
        sharding = jax.sharding.NamedSharding(mesh, in_specs)
        ref = _reference_reduce_scatter(
            jax.device_put(x_ordered, sharding), mesh, in_specs
        )
        out = _reduce_scatter_stream(
            jax.device_put(x, sharding), mesh=mesh, fp8_comm=fp8_comm, order=order
        )
        snr = _snr_db(ref, out.astype(jnp.float32) - ref.astype(jnp.float32))
        min_snr = _MIN_FP8_SNR_DB if fp8_comm else _MIN_BF16_SNR_DB
        self.assertGreater(snr, min_snr, msg=f"SNR {snr:.1f} dB")

    @parameterized.product(
        # No caller selects one micro-batch (config.py _MIN_SAFE_MICRO_BATCHES).
        num_micro_batches=[2, 4],
        order=[(7, 6, 5, 4, 3, 2, 1, 0), _TPU7X_RANK_AT_MESH_INDEX],
    )
    def test_micro_batched_order_matches_reference(self, num_micro_batches, order):
        """Mesh index i gets the sum of row block order[i], with no input copy."""
        self._requires_devices(8)
        axis_name, rows, hidden, n = "x", 1024, 4096, 8
        mesh = _make_mesh(n, axis_name)
        in_specs = P(axis_name, None)
        block = rows // n
        sharding = jax.sharding.NamedSharding(mesh, in_specs)
        x = jax.random.normal(
            jax.random.key(num_micro_batches * 131 + order[1]),
            (n * rows, hidden),
            dtype=jnp.bfloat16,
        )
        x_ordered = x.reshape(n, n, block, hidden)[:, list(order)].reshape(x.shape)
        ref = _reference_reduce_scatter(
            jax.device_put(x_ordered, sharding), mesh, in_specs
        )
        out = _hierarchical_reduce_scatter(
            jax.device_put(x, sharding),
            mesh=mesh,
            in_specs=in_specs,
            num_micro_batches=num_micro_batches,
            order=order,
        )
        snr = _snr_db(ref, out.astype(jnp.float32) - ref.astype(jnp.float32))
        self.assertGreater(snr, _MIN_BF16_SNR_DB, msg=f"SNR {snr:.1f} dB")

    @parameterized.product(
        # Rows per rank x hidden at the default threshold: the micro-batched
        # kernel padded (64, 160) and not (1024, 2048, 16000), the
        # row-streaming one (3072, 16384), and a hidden too wide for its VMEM
        # (2048 x 7168).
        shape=[
            (64, 4096),
            (160, 4096),
            (1024, 4096),
            (16000, 4096),
            (2048, 4096),
            (3072, 4096),
            (16384, 4096),
            (2048, 7168),
        ],
        order=[tuple(range(8)), _TPU7X_RANK_AT_MESH_INDEX],
        wire=["bf16", "fp8"],
    )
    def test_dispatch_matches_rank_ordered_reduce_scatter(self, shape, order, wire):
        """Mesh index i holds rank order[i]'s input and gets its block's sum."""
        self._requires_devices(8)
        rows, hidden = shape
        n, axis_name = 8, "x"
        mesh = _make_mesh(n, axis_name)
        sharding = jax.sharding.NamedSharding(mesh, P(axis_name, None))
        fp8 = wire == "fp8"
        fn = jax.jit(
            dispatch.make_reduce_scatter_fn(
                mesh,
                order,
                axis_name=axis_name,
                fp8_comm=fp8,
                fp8_static_scale=16.0 if fp8 else None,
            )
        )
        # Smaller calls keep the bf16 wire.
        on_fp8 = fp8 and rows * hidden * 2 >= dispatch.FP8_MIN_BYTES
        min_snr = _MIN_FP8_SNR_DB if on_fp8 else _MIN_BF16_SNR_DB
        block = rows // n
        # Two calls with new data, as serving makes one per MoE layer.
        for call in range(2):
            rng = np.random.default_rng([rows, hidden, *order, int(fp8), call])
            per_rank = [
                rng.standard_normal((rows, hidden), dtype=np.float32) for _ in range(n)
            ]
            per_rank = [
                np.asarray(jnp.asarray(r, jnp.bfloat16), np.float32) for r in per_rank
            ]
            x = np.concatenate([per_rank[r] for r in order], axis=0)
            out = fn(jax.device_put(jnp.asarray(x, jnp.bfloat16), sharding))
            summed = sum(per_rank)
            want = np.concatenate(
                [summed[r * block : (r + 1) * block] for r in order], axis=0
            )
            snr = _snr_db(want, np.asarray(out, np.float32) - want)
            self.assertGreater(snr, min_snr, msg=f"call {call}: SNR {snr:.1f} dB")

    def test_stream_supported_shapes(self):
        self.assertTrue(kernel_stream.supports_stream(8 * 128, 4096, 2))
        self.assertTrue(kernel_stream.supports_stream(8 * 1024, 4096, 2))
        self.assertFalse(kernel_stream.supports_stream(8 * 64, 4096, 2))
        self.assertFalse(kernel_stream.supports_stream(8 * 192, 4096, 2))
        self.assertFalse(kernel_stream.supports_stream(8 * 128 + 8, 4096, 2))
        # Its scratch is 8448 bytes per bf16 hidden column: 53.6 MiB at 6656,
        # which compiles, and 57.75 MiB at 7168, which does not.
        self.assertTrue(kernel_stream.supports_stream(8 * 1024, 6656, 2))
        self.assertFalse(kernel_stream.supports_stream(8 * 1024, 7168, 2))

    @parameterized.product(
        order=[tuple(range(8)), _TPU7X_RANK_AT_MESH_INDEX],
        fp8_wire=[False, True],
        post_norm=[False, True],
        with_scale=[False, True],
        next_norm=[False, True],
    )
    def test_stream_epilogue_matches_reference(
        self, order, fp8_wire, post_norm, with_scale, next_norm
    ):
        """Every combination of optional epilogue operands on both wires."""
        self._requires_devices(8)
        # 4 blocks per device: one more than the kernel has slots.
        axis_name, hidden, n, rows_per_device = "x", 1024, 8, 4096
        chunk = rows_per_device // n
        mesh = _make_mesh(n, axis_name)
        sharding = jax.sharding.NamedSharding(mesh, P(axis_name, None))
        seed = order[2] + 2 * fp8_wire + 4 * post_norm + 8 * with_scale
        keys = jax.random.split(jax.random.key(seed), 4)
        x = jax.random.normal(
            keys[0], (n * rows_per_device, hidden), dtype=jnp.bfloat16
        )
        residual = jax.random.normal(keys[1], (n * chunk, hidden), dtype=jnp.bfloat16)

        def weight(key):
            return 1.0 + 0.1 * jax.random.normal(key, (hidden,), dtype=jnp.bfloat16)

        post_norm_weight = weight(keys[2]) if post_norm else None
        next_norm_weight = weight(keys[3]) if next_norm else None
        scale = jnp.asarray([0.75], jnp.bfloat16) if with_scale else None

        def run():
            out = _reduce_scatter_epilogue(
                jax.device_put(x, sharding),
                jax.device_put(residual, sharding),
                post_norm_weight,
                scale,
                next_norm_weight,
                mesh=mesh,
                order=order,
                fp8_wire=fp8_wire,
            )
            return [np.asarray(a) for a in (out if next_norm else (out,))]

        first = run()
        ref = np.asarray(x, np.float32).reshape(n, n, chunk, hidden).sum(axis=0)
        ref = ref[list(order)]
        if post_norm:
            ref = _rms_norm(ref, np.asarray(post_norm_weight, np.float32))
        ref = ref + np.asarray(residual, np.float32).reshape(n, chunk, hidden)
        if with_scale:
            ref = ref * 0.75
        got = first[0].astype(np.float32).reshape(n, chunk, hidden)
        min_snr = _MIN_FP8_SNR_DB if fp8_wire else _MIN_BF16_SNR_DB
        snr = _snr_db(jnp.asarray(ref), jnp.asarray(got - ref))
        self.assertGreater(snr, min_snr, msg=f"residual SNR {snr:.1f} dB")
        if fp8_wire:
            # Proves the lossy FP8 inter-chip wire ran rather than falling back to bf16.
            self.assertLess(snr, _MIN_BF16_SNR_DB, msg=f"residual SNR {snr:.1f} dB")

        if next_norm:
            _, x_q, x_scale = first
            self.assertEqual(x_q.shape, (rows_per_device, hidden))
            self.assertEqual(x_scale.shape, (rows_per_device, 1))
            expected = _rms_norm(got, np.asarray(next_norm_weight, np.float32))
            dequantized = (
                np.asarray(x_q.view(jnp.float8_e4m3fn), np.float32) * x_scale
            ).reshape(n, chunk, hidden)
            snr = _snr_db(jnp.asarray(expected), jnp.asarray(dequantized - expected))
            self.assertGreater(snr, _MIN_FP8_SNR_DB, msg=f"FP8 rows SNR {snr:.1f} dB")
            ref_scale = quantize_block(
                jnp.asarray(expected, jnp.bfloat16), -1, jnp.float8_e4m3fn
            )[1]
            np.testing.assert_allclose(
                x_scale,
                np.asarray(ref_scale, np.float32).reshape(rows_per_device, 1),
                rtol=2e-2,
            )

        for a, b in zip(first, run()):
            self.assertTrue(
                np.array_equal(a.view(np.uint8), b.view(np.uint8)),
                msg="two runs on identical input disagree -- race, not precision",
            )

    def test_stream_epilogue_fp8_wire_multi_scale_block(self):
        """Exercises `n_scale_blocks = 2` in `_pack_fp8_wire`/`_unpack_fp8_wire`
        at Gemma 4 31B width (`hidden = 5376 > 4096`)."""
        self._requires_devices(8)
        axis_name, hidden, n, rows_per_device = "x", 5376, 8, 1024
        chunk = rows_per_device // n
        mesh = _make_mesh(n, axis_name)
        sharding = jax.sharding.NamedSharding(mesh, P(axis_name, None))
        keys = jax.random.split(jax.random.key(5376), 4)
        x = jax.random.normal(
            keys[0], (n * rows_per_device, hidden), dtype=jnp.bfloat16
        )
        residual = jax.random.normal(keys[1], (n * chunk, hidden), dtype=jnp.bfloat16)
        post_norm_weight = 1.0 + 0.1 * jax.random.normal(
            keys[2], (hidden,), dtype=jnp.bfloat16
        )
        next_norm_weight = 1.0 + 0.1 * jax.random.normal(
            keys[3], (hidden,), dtype=jnp.bfloat16
        )
        scale = jnp.asarray([0.75], jnp.bfloat16)

        out = _reduce_scatter_epilogue(
            jax.device_put(x, sharding),
            jax.device_put(residual, sharding),
            post_norm_weight,
            scale,
            next_norm_weight,
            mesh=mesh,
            order=_TPU7X_RANK_AT_MESH_INDEX,
            fp8_wire=True,
        )
        first = [np.asarray(a) for a in out]
        ref = np.asarray(x, np.float32).reshape(n, n, chunk, hidden).sum(axis=0)
        ref = _rms_norm(
            ref[list(_TPU7X_RANK_AT_MESH_INDEX)],
            np.asarray(post_norm_weight, np.float32),
        )
        ref = (ref + np.asarray(residual, np.float32).reshape(n, chunk, hidden)) * 0.75
        got = first[0].astype(np.float32).reshape(n, chunk, hidden)
        snr = _snr_db(jnp.asarray(ref), jnp.asarray(got - ref))
        self.assertGreater(snr, _MIN_FP8_SNR_DB, msg=f"residual SNR {snr:.1f} dB")
        self.assertLess(snr, _MIN_BF16_SNR_DB, msg=f"residual SNR {snr:.1f} dB")

        _, x_q, x_scale = first
        self.assertEqual(x_q.shape, (rows_per_device, hidden))
        self.assertEqual(x_scale.shape, (rows_per_device, 1))
        expected = _rms_norm(got, np.asarray(next_norm_weight, np.float32))
        dequantized = (
            np.asarray(x_q.view(jnp.float8_e4m3fn), np.float32) * x_scale
        ).reshape(n, chunk, hidden)
        fp8_snr = _snr_db(jnp.asarray(expected), jnp.asarray(dequantized - expected))
        self.assertGreater(
            fp8_snr, _MIN_FP8_SNR_DB, msg=f"FP8 rows SNR {fp8_snr:.1f} dB"
        )

    @parameterized.product(
        order=[(0, 1, 2, 3), (2, 3, 0, 1)],
        fp8_wire=[False, True],
        rows_per_device=[4 * 128, 4 * 512],
    )
    def test_stream_epilogue_two_chips_matches_reference(
        self, order, fp8_wire, rows_per_device
    ):
        """Four devices (two chips, one inter-chip step), 1 and 4 blocks per device."""
        self._requires_devices(4)
        axis_name, hidden, n = "x", 1024, 4
        chunk = rows_per_device // n
        mesh = _make_mesh(n, axis_name)
        sharding = jax.sharding.NamedSharding(mesh, P(axis_name, None))
        keys = jax.random.split(jax.random.key(order[0] + 2 * fp8_wire), 4)
        x = jax.random.normal(
            keys[0], (n * rows_per_device, hidden), dtype=jnp.bfloat16
        )
        residual = jax.random.normal(keys[1], (n * chunk, hidden), dtype=jnp.bfloat16)
        post_norm_weight = 1.0 + 0.1 * jax.random.normal(
            keys[2], (hidden,), dtype=jnp.bfloat16
        )
        next_norm_weight = 1.0 + 0.1 * jax.random.normal(
            keys[3], (hidden,), dtype=jnp.bfloat16
        )
        scale = jnp.asarray([0.75], jnp.bfloat16)

        def run():
            out = _reduce_scatter_epilogue(
                jax.device_put(x, sharding),
                jax.device_put(residual, sharding),
                post_norm_weight,
                scale,
                next_norm_weight,
                mesh=mesh,
                order=order,
                fp8_wire=fp8_wire,
            )
            return [np.asarray(a) for a in out]

        first = run()
        ref = np.asarray(x, np.float32).reshape(n, n, chunk, hidden).sum(axis=0)
        ref = _rms_norm(ref[list(order)], np.asarray(post_norm_weight, np.float32))
        ref = (ref + np.asarray(residual, np.float32).reshape(n, chunk, hidden)) * 0.75
        got = first[0].astype(np.float32).reshape(n, chunk, hidden)
        min_snr = _MIN_FP8_SNR_DB if fp8_wire else _MIN_BF16_SNR_DB
        snr = _snr_db(jnp.asarray(ref), jnp.asarray(got - ref))
        self.assertGreater(snr, min_snr, msg=f"residual SNR {snr:.1f} dB")
        if fp8_wire:
            # Proves the lossy FP8 inter-chip wire ran rather than falling back to bf16.
            self.assertLess(snr, _MIN_BF16_SNR_DB, msg=f"residual SNR {snr:.1f} dB")

        _, x_q, x_scale = first
        self.assertEqual(x_q.shape, (rows_per_device, hidden))
        self.assertEqual(x_scale.shape, (rows_per_device, 1))
        expected = _rms_norm(got, np.asarray(next_norm_weight, np.float32))
        dequantized = (
            np.asarray(x_q.view(jnp.float8_e4m3fn), np.float32) * x_scale
        ).reshape(n, chunk, hidden)
        snr = _snr_db(jnp.asarray(expected), jnp.asarray(dequantized - expected))
        self.assertGreater(snr, _MIN_FP8_SNR_DB, msg=f"FP8 rows SNR {snr:.1f} dB")

        for a, b in zip(first, run()):
            self.assertTrue(
                np.array_equal(a.view(np.uint8), b.view(np.uint8)),
                msg="two runs on identical input disagree -- race, not precision",
            )

    def test_stream_epilogue_fp8_wire_isolates_non_finite_row(self):
        """An Inf/NaN row must not poison other rows in its 64-row half-block."""
        self._requires_devices(8)
        axis_name, hidden, n, rows_per_device = "x", 1024, 8, 8 * 128
        chunk = rows_per_device // n
        mesh = _make_mesh(n, axis_name)
        sharding = jax.sharding.NamedSharding(mesh, P(axis_name, None))
        keys = jax.random.split(jax.random.key(99), 4)
        x = jax.random.normal(
            keys[0], (n * rows_per_device, hidden), dtype=jnp.bfloat16
        )
        # Inject Inf and NaN into rank 0's local row `6 * chunk` (block
        # order[2] = 6 -> destination mesh index 2 on chip 1), so device 0
        # packs the poisoned half-block through `_pack_fp8_wire` before sending
        # across ICI.
        x_np = np.asarray(x).copy()
        poisoned_row = _TPU7X_RANK_AT_MESH_INDEX[2] * chunk
        x_np[poisoned_row, : hidden // 2] = np.float32(np.inf).astype(jnp.bfloat16)
        x_np[poisoned_row, hidden // 2 :] = np.float32(np.nan).astype(jnp.bfloat16)
        x_bad = jnp.asarray(x_np, dtype=jnp.bfloat16)
        residual = jax.random.normal(keys[1], (n * chunk, hidden), dtype=jnp.bfloat16)
        post_norm_weight = 1.0 + 0.1 * jax.random.normal(
            keys[2], (hidden,), dtype=jnp.bfloat16
        )
        next_norm_weight = 1.0 + 0.1 * jax.random.normal(
            keys[3], (hidden,), dtype=jnp.bfloat16
        )
        scale = jnp.asarray([0.75], jnp.bfloat16)

        out = _reduce_scatter_epilogue(
            jax.device_put(x_bad, sharding),
            jax.device_put(residual, sharding),
            post_norm_weight,
            scale,
            next_norm_weight,
            mesh=mesh,
            order=_TPU7X_RANK_AT_MESH_INDEX,
            fp8_wire=True,
        )
        got = np.asarray(out[0], np.float32).reshape(n, chunk, hidden)
        # Prove the poisoned row actually crossed the FP8 wire to mesh index 2, row 0.
        self.assertFalse(np.all(np.isfinite(got[2, 0, :])))
        # Every other row — including rows 1..63 of mesh index 2's poisoned half-block —
        # must stay finite and accurate.
        other_mask = np.ones((n, chunk), dtype=bool)
        other_mask[2, 0] = False
        other_rows = got[other_mask]
        self.assertTrue(np.all(np.isfinite(other_rows)))
        ref = np.asarray(x, np.float32).reshape(n, n, chunk, hidden).sum(axis=0)
        ref = _rms_norm(
            ref[list(_TPU7X_RANK_AT_MESH_INDEX)],
            np.asarray(post_norm_weight, np.float32),
        )
        ref = (ref + np.asarray(residual, np.float32).reshape(n, chunk, hidden)) * 0.75
        ref_other = ref[other_mask]
        snr = _snr_db(jnp.asarray(ref_other), jnp.asarray(other_rows - ref_other))
        self.assertGreater(
            snr, _MIN_FP8_SNR_DB, msg=f"non-poisoned rows SNR {snr:.1f} dB"
        )

    def _check_oneshot_epilogue(
        self,
        *,
        rows: int,
        hidden: int,
        order: tuple[int, ...],
        post_norm: bool,
        with_scale: bool,
        next_norm: bool,
    ) -> None:
        self._requires_devices(8)
        axis_name, n = "x", 8
        chunk = rows // n
        mesh = _make_mesh(n, axis_name)
        sharding = jax.sharding.NamedSharding(mesh, P(axis_name, None))
        seed = rows + hidden + order[2] + 2 * post_norm + 4 * with_scale + 8 * next_norm
        keys = jax.random.split(jax.random.key(seed), 4)
        x = jax.random.normal(keys[0], (n * rows, hidden), dtype=jnp.bfloat16)
        residual = jax.random.normal(keys[1], (rows, hidden), dtype=jnp.bfloat16)

        def weight(key):
            return 1.0 + 0.1 * jax.random.normal(key, (hidden,), dtype=jnp.bfloat16)

        post_norm_weight = weight(keys[2]) if post_norm else None
        next_norm_weight = weight(keys[3]) if next_norm else None
        scale = jnp.asarray([0.75], jnp.bfloat16) if with_scale else None

        def run():
            out = _reduce_scatter_epilogue_oneshot(
                jax.device_put(x, sharding),
                jax.device_put(residual, sharding),
                post_norm_weight,
                scale,
                next_norm_weight,
                mesh=mesh,
                order=order,
            )
            return [np.asarray(a) for a in out]

        first = run()
        ref = np.asarray(x, np.float32).reshape(n, n, chunk, hidden).sum(axis=0)
        ref_mesh = ref[list(order)]
        if post_norm:
            ref_mesh = _rms_norm(ref_mesh, np.asarray(post_norm_weight, np.float32))
        ref_mesh = ref_mesh + np.asarray(residual, np.float32).reshape(n, chunk, hidden)
        if with_scale:
            ref_mesh = ref_mesh * 0.75

        got_res = first[0].astype(np.float32).reshape(n, chunk, hidden)
        snr = _snr_db(jnp.asarray(ref_mesh), jnp.asarray(got_res - ref_mesh))
        self.assertGreater(snr, _MIN_BF16_SNR_DB, msg=f"residual SNR {snr:.1f} dB")

        inv_order = [order.index(r) for r in range(n)]
        expected_rank_res = got_res[inv_order].reshape(rows, hidden)

        if next_norm:
            _, x_q_all, x_scale_all = first
            x_q_by_dev = x_q_all.reshape(n, rows, hidden)
            x_scale_by_dev = x_scale_all.reshape(n, rows, 1)
            for dev in range(1, n):
                self.assertTrue(np.array_equal(x_q_by_dev[0], x_q_by_dev[dev]))
                self.assertTrue(
                    np.array_equal(
                        x_scale_by_dev[0].view(np.uint32),
                        x_scale_by_dev[dev].view(np.uint32),
                    )
                )
            expected_norm = _rms_norm(
                expected_rank_res, np.asarray(next_norm_weight, np.float32)
            )
            dequantized = (
                np.asarray(x_q_by_dev[0].view(jnp.float8_e4m3fn), np.float32)
                * x_scale_by_dev[0]
            )
            snr = _snr_db(
                jnp.asarray(expected_norm), jnp.asarray(dequantized - expected_norm)
            )
            self.assertGreater(snr, _MIN_FP8_SNR_DB, msg=f"FP8 gather SNR {snr:.1f} dB")
            ref_scale = quantize_block(
                jnp.asarray(expected_norm, jnp.bfloat16), -1, jnp.float8_e4m3fn
            )[1]
            np.testing.assert_allclose(
                x_scale_by_dev[0],
                np.asarray(ref_scale, np.float32).reshape(rows, 1),
                rtol=2e-2,
            )
        else:
            _, gathered_res = first
            gathered_by_dev = gathered_res.reshape(n, rows, hidden)
            for dev in range(1, n):
                self.assertTrue(
                    np.array_equal(
                        gathered_by_dev[0].view(np.uint16),
                        gathered_by_dev[dev].view(np.uint16),
                    )
                )
            np.testing.assert_array_equal(
                gathered_by_dev[0].astype(np.float32), expected_rank_res
            )

        for a, b in zip(first, run()):
            self.assertTrue(
                np.array_equal(a.view(np.uint8), b.view(np.uint8)),
                msg="two runs on identical input disagree -- race, not precision",
            )

    @parameterized.product(
        order=[tuple(range(8)), _TPU7X_RANK_AT_MESH_INDEX],
        post_norm=[False, True],
        with_scale=[False, True],
        next_norm=[False, True],
    )
    def test_oneshot_epilogue_optional_operands(
        self, order, post_norm, with_scale, next_norm
    ):
        """All optional operand combinations at rows=128 (16 rows/rank)."""
        self._check_oneshot_epilogue(
            rows=128,
            hidden=1024,
            order=order,
            post_norm=post_norm,
            with_scale=with_scale,
            next_norm=next_norm,
        )

    @parameterized.product(
        rows=[128, 256, 512, 1024],
        next_norm=[False, True],
    )
    def test_oneshot_epilogue_token_counts_odd_half_lanes(self, rows, next_norm):
        """Decode token buckets with odd `(hidden // 2) // 128` (`hidden=768`)."""
        self._check_oneshot_epilogue(
            rows=rows,
            hidden=768,
            order=_TPU7X_RANK_AT_MESH_INDEX,
            post_norm=True,
            with_scale=True,
            next_norm=next_norm,
        )


@jtu.with_config(jax_numpy_dtype_promotion="standard")
class HierarchicalReduceScatterPlanningTest(jtu.JaxTestCase):
    PRODUCTION_ROWS = (32, 64, 128, 256, 512, 1024, 2048)
    HIDDEN = 4096
    BF16_ITEMSIZE = 2

    def test_stream_epilogue_supported_shapes(self):
        self.assertTrue(kernel_stream.supports_stream_epilogue(8 * 128, 5376))
        self.assertTrue(kernel_stream.supports_stream_epilogue(8 * 128, 5760))
        self.assertTrue(kernel_stream.supports_stream_epilogue(8 * 2048, 5376))
        self.assertFalse(kernel_stream.supports_stream_epilogue(8 * 64, 5376))
        self.assertFalse(kernel_stream.supports_stream_epilogue(8 * 128, 5376 + 64))
        self.assertFalse(kernel_stream.supports_stream_epilogue(8 * 128, 6144))
        self.assertFalse(kernel_stream.supports_stream_epilogue(8 * 128, 8192))
        # Four devices: row counts align to 4 x 128 instead of 8 x 128.
        self.assertTrue(
            kernel_stream.supports_stream_epilogue(4 * 128, 5376, num_devices=4)
        )
        self.assertFalse(kernel_stream.supports_stream_epilogue(4 * 128, 5376))
        self.assertFalse(
            kernel_stream.supports_stream_epilogue(4 * 64, 5376, num_devices=4)
        )
        # Static FP8 wire halves the landing buffers and adds equal FP8 send buffers.
        self.assertEqual(
            kernel_stream.scratch_bytes(self.HIDDEN, self.BF16_ITEMSIZE, False),
            kernel_stream.scratch_bytes(self.HIDDEN, self.BF16_ITEMSIZE, True),
        )
        # Two chips skip hypercube step 0, so step-0 scratch slots stay unallocated.
        two_chip = kernel_stream._vmem_shapes(
            5376,
            jnp.bfloat16,
            lanes=128,
            wire=kernel_stream._WireMode.FP8_PACKET,
            num_chips=2,
            residual=True,
            rows_out=True,
        )
        self.assertIsNone(two_chip[2])
        self.assertIsNone(two_chip[4])
        assert two_chip[0] is not None
        self.assertEqual(two_chip[0][0][1], 2)

    def test_oneshot_supported_shapes(self):
        self.assertTrue(kernel_oneshot_rs_ag.supports_oneshot_rs_ag(128, 5376))
        self.assertTrue(kernel_oneshot_rs_ag.supports_oneshot_rs_ag(256, 5376))
        self.assertTrue(kernel_oneshot_rs_ag.supports_oneshot_rs_ag(512, 5376))
        self.assertTrue(kernel_oneshot_rs_ag.supports_oneshot_rs_ag(1024, 5376))
        self.assertTrue(kernel_oneshot_rs_ag.supports_oneshot_rs_ag(1024, 6144))
        self.assertFalse(kernel_oneshot_rs_ag.supports_oneshot_rs_ag(1024, 6400))
        self.assertTrue(kernel_oneshot_rs_ag.supports_oneshot_rs_ag(128, 768))
        # Single-shot RS + AG is 8-device only; TP=4 keeps XLA all-reduce below 512.
        self.assertFalse(
            kernel_oneshot_rs_ag.supports_oneshot_rs_ag(128, 5376, num_devices=4)
        )
        # Sub-128 or non-multiple-of-128 rows require call-time padding and are
        # left to native XLA all-reduce.
        self.assertFalse(kernel_oneshot_rs_ag.supports_oneshot_rs_ag(64, 5376))
        self.assertFalse(kernel_oneshot_rs_ag.supports_oneshot_rs_ag(192, 5376))
        self.assertFalse(kernel_oneshot_rs_ag.supports_oneshot_rs_ag(0, 5376))
        self.assertFalse(kernel_oneshot_rs_ag.supports_oneshot_rs_ag(1032, 5376))
        # Aligned row counts above the 1024-row cap exceed single-shot VMEM budget.
        self.assertFalse(kernel_oneshot_rs_ag.supports_oneshot_rs_ag(1152, 5376))
        self.assertFalse(kernel_oneshot_rs_ag.supports_oneshot_rs_ag(2048, 5376))
        self.assertFalse(kernel_oneshot_rs_ag.supports_oneshot_rs_ag(128, 128))
        self.assertFalse(kernel_oneshot_rs_ag.supports_oneshot_rs_ag(128, 257))
        self.assertFalse(kernel_oneshot_rs_ag.supports_oneshot_rs_ag(128, 5376 + 128))
        self.assertFalse(kernel_oneshot_rs_ag.supports_oneshot_rs_ag(128, 8192))

    @parameterized.parameters(False, True)
    def test_micro_batch_floor(self, fp8_comm):
        self.assertEqual(
            hrs_config._MIN_SAFE_MICRO_BATCHES,
            2,
            msg="the mb>=2 correctness floor is not in effect",
        )
        for rows in self.PRODUCTION_ROWS:
            mb = hrs_config.pick_num_micro_batches(
                rows, self.HIDDEN, self.BF16_ITEMSIZE, fp8_comm, num_devices=8
            )
            self.assertGreaterEqual(
                mb,
                2,
                msg=f"local_seq_len={rows} picked mb={mb}",
            )
            self.assertLessEqual(mb, hrs_config._MAX_MICRO_BATCHES)

    @parameterized.parameters(False, True)
    def test_micro_batches_split_hidden_evenly(self, fp8_comm):
        for hidden in (2048, 4096, 5120, 7168):
            for rows in self.PRODUCTION_ROWS + (8192, 16384):
                mb = hrs_config.pick_num_micro_batches(
                    rows, hidden, self.BF16_ITEMSIZE, fp8_comm, num_devices=8
                )
                self.assertTrue(
                    hrs_config.splits_hidden_evenly(hidden, mb, 8),
                    msg=f"hidden={hidden} rows={rows} picked mb={mb}",
                )

    def test_default_kernel_selection(self):
        for rows, hidden, stream in (
            (64, 4096, False),
            (1024, 4096, False),
            (16000, 4096, False),
            (2048, 4096, False),
            (3072, 4096, True),
            (16384, 4096, True),
            (2048, 7168, False),
        ):
            self.assertEqual(
                dispatch.uses_stream(rows, hidden, self.BF16_ITEMSIZE),
                stream,
                msg=f"{rows} x {hidden}",
            )

    def test_unsplittable_hidden_is_unsupported(self):
        self.assertTrue(hrs.is_supported_by_hierrs_tc(8, 1024, 4096))
        self.assertFalse(hrs.is_supported_by_hierrs_tc(8, 1024, 2816))

    def test_work_set_is_three_bytes_per_element_on_both_wires(self):
        scale_bytes = 2 * 8 * 8 * hrs_config.SCALE_LANE * 4
        for rows in self.PRODUCTION_ROWS:
            elems = rows * self.HIDDEN
            bf16 = hrs._work_set_bytes(
                rows, self.HIDDEN, self.BF16_ITEMSIZE, False, 8, 8
            )
            self.assertEqual(bf16, 3 * elems)
            fp8 = hrs._work_set_bytes(rows, self.HIDDEN, self.BF16_ITEMSIZE, True, 8, 8)
            self.assertEqual(fp8, 3 * elems + scale_bytes)

    @parameterized.parameters(False, True)
    def test_work_scratch_falls_back_when_it_cannot_fit(self, fp8_comm):
        fake_info = mock.Mock(vmem_capacity_bytes=64 * 2**20)
        with mock.patch.object(hrs.pltpu, "get_tpu_info", return_value=fake_info):
            for rows, mb, expected in (
                (256, 1, True),
                (512, 1, True),
                (1024, 1, True),
                (2048, 2, True),
                (4096, 4, False),
            ):
                enabled, frac = hrs._plan_work_scratch(
                    rows, self.HIDDEN, self.BF16_ITEMSIZE, fp8_comm, 8, 8 * mb, mb, 0.95
                )
                self.assertEqual(
                    enabled,
                    expected,
                    msg=f"local_seq_len={rows} mb={mb}: VMEM scratch "
                    f"enabled={enabled}, expected {expected}",
                )
                if enabled:
                    self.assertGreater(frac, 0.0)
                    self.assertLess(frac, 1.0)

    def test_16_device_stream_planning_and_vmem_budget(self):
        self.assertTrue(hrs.supports_num_devices(8))
        self.assertTrue(hrs.supports_num_devices(16))
        self.assertFalse(hrs.supports_num_devices(32))
        self.assertTrue(hrs.supports_chip_topology(4, 2))
        self.assertTrue(hrs.supports_chip_topology(8, 2))
        self.assertFalse(hrs.supports_chip_topology(8, 1))

        self.assertEqual(
            kernel_stream_16.col_splits_16(4096), ((0, 1408, 2816), (1408, 1408, 1280))
        )
        self.assertEqual(
            kernel_stream_16.col_splits_16(8192), ((0, 2816, 5504), (2816, 2688, 2688))
        )
        self.assertEqual(
            kernel_stream_16.col_splits_16(8448), ((0, 2816, 5632), (2816, 2816, 2816))
        )
        with self.assertRaises(ValueError):
            kernel_stream_16.col_splits_16(256)
        with self.assertRaises(ValueError):
            kernel_stream_16.col_splits_16(8190)

        budget = (
            kernel_stream_16._VMEM_LIMIT_BYTES - kernel_stream_16._VMEM_HEADROOM_BYTES
        )
        for br in (8, 16, 32):
            for fp8_comm in (False, True):
                self.assertLessEqual(
                    kernel_stream_16.scratch_bytes_16(8192, 2, br, fp8_comm=fp8_comm),
                    budget,
                )
        # Tile-padded FP8 scratch at hidden=16384 exceeds the 54 MiB budget
        # (32-row FP8 tile packing), while BF16 still fits.
        self.assertTrue(hrs.supports_hidden(16, 16384))
        self.assertTrue(
            kernel_stream_16.supports_stream_16_hidden(16384, 2, fp8_comm=False)
        )
        self.assertFalse(
            kernel_stream_16.supports_stream_16_hidden(16384, 2, fp8_comm=True)
        )
        # BF16 mode emits None for the 9 unused FP8 send scratch slots.
        bf16_bufs = kernel_stream_16._vmem_buffers_16(8192, 16, fp8_comm=False)
        fp8_bufs = kernel_stream_16._vmem_buffers_16(8192, 16, fp8_comm=True)
        self.assertEqual(sum(b is None for b in bf16_bufs), 9)
        self.assertEqual(sum(b is None for b in fp8_bufs), 0)

        self.assertEqual(kernel_stream_16.pick_block_rows_16(128, 8192, 2), 8)
        self.assertEqual(kernel_stream_16.pick_block_rows_16(256, 8192, 2), 8)
        self.assertEqual(kernel_stream_16.pick_block_rows_16(512, 8192, 2), 16)
        self.assertEqual(kernel_stream_16.pick_block_rows_16(1024, 8192, 2), 32)
        self.assertEqual(kernel_stream_16.pick_block_rows_16(4096, 8192, 2), 32)
        self.assertEqual(kernel_stream_16.pick_block_rows_16(2048, 4096, 2), 64)
        self.assertEqual(kernel_stream_16.pick_block_rows_16(4096, 16384, 2), 16)
        self.assertTrue(
            kernel_stream_16.supports_stream_16(16 * 24, 8192, 2, block_rows=24)
        )
        for br in (8, 16, 24, 32, 40, 48):
            st = kernel_stream_16._sub_tile_rows(br)
            self.assertIn(st, (8, 16))
            self.assertEqual(br % st, 0)
        for rows in (128, 512, 1024, 2048, 4096):
            self.assertTrue(hrs.is_supported_by_hierrs_tc(16, rows, 8192))
        self.assertFalse(hrs.is_supported_by_hierrs_tc(16, 64, 8192))
        self.assertFalse(hrs.is_supported_by_hierrs_tc(16, 144, 8192))
        self.assertFalse(hrs.is_supported_by_hierrs_tc(16, 1024, 256))
        self.assertFalse(hrs.is_supported_by_hierrs_tc(16, 1024, 8190))

    @parameterized.parameters(False, True)
    def test_16_device_stream_jaxpr_traces_without_pad(self, fp8_comm):
        ep_order = (8, 9, 14, 15, 10, 11, 12, 13, 0, 1, 6, 7, 2, 3, 4, 5)
        abs_dev = jax.sharding.AbstractDevice("TPU7x", 2, "tpu")
        abs_mesh = jax.sharding.AbstractMesh((16,), ("x",), abstract_device=abs_dev)
        spec = P("x", None)
        sharding = jax.sharding.NamedSharding(abs_mesh, spec)
        with jax.sharding.use_abstract_mesh(abs_mesh):
            for seq_len in (128, 512, 1024, 2048, 4096):
                x_spec = jax.ShapeDtypeStruct(
                    (seq_len * 16, 8192), jnp.bfloat16, sharding=sharding
                )
                rs_fn = dispatch.make_reduce_scatter_fn(
                    abs_mesh,
                    ep_order,
                    axis_name="x",
                    fp8_comm=fp8_comm,
                    fp8_static_scale=16.0 if fp8_comm else None,
                )
                jaxpr = jax.make_jaxpr(rs_fn)(x_spec)
                self.assertEqual(len(jaxpr.out_avals), 1)
                self.assertEqual(jaxpr.out_avals[0].shape, (seq_len, 8192))
                self.assertEqual(jaxpr.out_avals[0].dtype, jnp.bfloat16)
                jaxpr_str = str(jaxpr)
                self.assertNotIn("pad", jaxpr_str)
                want_fp8 = fp8_comm and seq_len * 8192 * 2 >= dispatch.FP8_MIN_BYTES
                br = kernel_stream_16.pick_block_rows_16(
                    seq_len, 8192, 2, fp8_comm=want_fp8
                )
                self.assertIsNotNone(br)
                self.assertEqual(f"hier_rs_stream16_r{br}_fp8" in jaxpr_str, want_fp8)
            if fp8_comm:
                # hidden=16384 exceeds the 54 MiB FP8 VMEM budget, so both below
                # (256x16384 = 8 MiB) and above (1024x16384 = 32 MiB) FP8_MIN_BYTES
                # stay on the BF16 wire.
                rs_fn = dispatch.make_reduce_scatter_fn(
                    abs_mesh,
                    ep_order,
                    axis_name="x",
                    fp8_comm=True,
                    fp8_static_scale=16.0,
                )
                for seq_len in (256, 1024):
                    wide_spec = jax.ShapeDtypeStruct(
                        (seq_len * 16, 16384), jnp.bfloat16, sharding=sharding
                    )
                    wide_jaxpr = jax.make_jaxpr(rs_fn)(wide_spec)
                    self.assertEqual(wide_jaxpr.out_avals[0].shape, (seq_len, 16384))
                    self.assertNotIn("_fp8", str(wide_jaxpr))

    def test_16_device_stream_fp8_static_scale_validation(self):
        abs_dev = jax.sharding.AbstractDevice("TPU7x", 2, "tpu")
        abs_mesh = jax.sharding.AbstractMesh((16,), ("x",), abstract_device=abs_dev)
        spec = P("x", None)
        x_local = jax.ShapeDtypeStruct((128, 512), jnp.bfloat16)
        x_global = jax.ShapeDtypeStruct(
            (128 * 16, 512),
            jnp.bfloat16,
            sharding=jax.sharding.NamedSharding(abs_mesh, spec),
        )
        reduce_scatter = kernel_stream_16.reduce_scatter_stream_16_local
        with jax.sharding.use_abstract_mesh(abs_mesh):
            for bad in (0.0, -1.0):
                with self.assertRaisesRegex(ValueError, "fp8_static_scale must be > 0"):
                    jax.make_jaxpr(
                        lambda x, s=bad: reduce_scatter(
                            x, fp8_comm=True, fp8_static_scale=s
                        )
                    )(x_local)
            # fp8_static_scale=0.0 is ignored when fp8_comm=False.
            jaxpr = jax.make_jaxpr(
                jax.shard_map(
                    lambda x: reduce_scatter(x, fp8_comm=False, fp8_static_scale=0.0),
                    mesh=abs_mesh,
                    in_specs=spec,
                    out_specs=spec,
                    check_vma=False,
                )
            )(x_global)
            self.assertEqual(jaxpr.out_avals[0].shape, (128, 512))

    def test_hcube_step_chips_matches_2d_and_3d(self):
        for chip in range(4):
            b0, b1 = chip & 1, (chip >> 1) & 1
            for h in range(2):
                self.assertEqual(
                    topology.step0_send_chips(b0, b1, h),
                    [
                        (1 - b0) + 2 * j if h == 0 else 2 * (1 - b1) + j
                        for j in range(2)
                    ],
                )
                self.assertEqual(
                    topology.step0_keep_chips(b0, b1, h),
                    [b0 + 2 * j if h == 0 else 2 * b1 + j for j in range(2)],
                )
                self.assertEqual(
                    topology.step1_send_chip(b0, b1, h),
                    b0 + 2 * (1 - b1) if h == 0 else 2 * b1 + (1 - b0),
                )
        for chip in range(8):
            bits = (chip & 1, (chip >> 1) & 1, (chip >> 2) & 1)
            for h in range(3):
                d0, d1, d2 = h, (h + 1) % 3, (h + 2) % 3
                self.assertEqual(
                    topology.hcube_step_chips(chip, 3, h, 0, send=True),
                    [
                        (1 - bits[d0]) * (1 << d0) + j1 * (1 << d1) + j2 * (1 << d2)
                        for j2 in range(2)
                        for j1 in range(2)
                    ],
                )
                self.assertEqual(
                    topology.hcube_step_chips(chip, 3, h, 0, send=False),
                    [
                        bits[d0] * (1 << d0) + j1 * (1 << d1) + j2 * (1 << d2)
                        for j2 in range(2)
                        for j1 in range(2)
                    ],
                )
                self.assertEqual(
                    topology.hcube_step_chips(chip, 3, h, 1, send=True),
                    [
                        bits[d0] * (1 << d0)
                        + (1 - bits[d1]) * (1 << d1)
                        + j * (1 << d2)
                        for j in range(2)
                    ],
                )
                self.assertEqual(
                    topology.hcube_step_chips(chip, 3, h, 1, send=False),
                    [
                        bits[d0] * (1 << d0) + bits[d1] * (1 << d1) + j * (1 << d2)
                        for j in range(2)
                    ],
                )
                self.assertEqual(
                    topology.hcube_step_chips(chip, 3, h, 2, send=True),
                    [
                        bits[d0] * (1 << d0)
                        + bits[d1] * (1 << d1)
                        + (1 - bits[d2]) * (1 << d2)
                    ],
                )


if __name__ == "__main__":
    absltest.main()
