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

import time

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from absl.testing import absltest, parameterized
from jax._src import test_util as jtu

from vllm_torchtpu.kernels.sparse_core.ragged_gather import ragged_gather
from vllm_torchtpu.kernels.sparse_core.ragged_gather_v2 import (
    calculate_col_size,
    gathers_extra,
    ragged_gather_v2,
    ring_slots,
)

pytestmark = pytest.mark.tpu_test

jax.config.parse_flags_with_absl()


@jtu.with_config(jax_numpy_dtype_promotion="standard")
class GatherTest(jtu.JaxTestCase):
    @parameterized.product(
        in_out_size=[(512, 400), (512, 1024)],
        start_end=[(3, 338), (10, 422)],
        hidden_size=[128, 512, 8192],
        dtype=[jnp.int4, jnp.int8, jnp.bfloat16, jnp.float32, jnp.int32],
        kernel_version=[2],
    )
    def test_sc_gather(
        self, in_out_size, hidden_size, start_end, dtype, kernel_version
    ):
        in_size, out_size = in_out_size
        start, end = start_end
        start = min(start, out_size)
        end = min(end, out_size)
        key = jax.random.key(0)
        x = jax.random.normal(key, (in_size, hidden_size), jnp.float32)
        x = x.astype(dtype)
        indices = jax.random.randint(key, (out_size,), 0, in_size, jnp.int32)

        start_arr = jnp.array([start], jnp.int32)
        end_arr = jnp.array([end], jnp.int32)

        kernel = ragged_gather if kernel_version == 1 else ragged_gather_v2

        actual = kernel(x, indices, start_arr, end_arr)
        actual.block_until_ready()

        # Correctness check.
        actual = actual[start:end]
        desired = x[indices][start:end]

        self.assertArraysEqual(actual, desired)

    @parameterized.product(
        in_out_size=[(512, 400), (512, 1024)],
        start_end=[(3, 338), (10, 422)],
        hidden_size=[128, 1536],
        extra_dtype=[jnp.float32, jnp.int32],
    )
    def test_sc_gather_extra(self, in_out_size, start_end, hidden_size, extra_dtype):
        """A second array of 32-bit rows gathered by the same indices."""
        in_size, out_size = in_out_size
        start, end = (min(v, out_size) for v in start_end)
        key_x, key_e, key_i = jax.random.split(jax.random.key(0), 3)
        x = jax.random.randint(key_x, (in_size, hidden_size), -(2**20), 2**20)
        extra = jax.random.normal(key_e, (in_size, 128), jnp.float32)
        extra = extra.astype(extra_dtype)
        indices = jax.random.randint(key_i, (out_size,), 0, in_size, jnp.int32)

        rows, extra_rows = ragged_gather_v2(
            x,
            indices,
            jnp.array([start], jnp.int32),
            jnp.array([end], jnp.int32),
            extra=extra,
        )

        self.assertArraysEqual(rows[start:end], x[indices][start:end])
        self.assertArraysEqual(extra_rows[start:end], extra[indices][start:end])

    @parameterized.product(
        start_end=[(5, 65531), (0, 17), (4100, 4100)],
        dtype=[jnp.int32, jnp.bfloat16],
    )
    def test_sc_gather_subcore_runs(self, start_end, dtype):
        """Runs longer than one staged index window, one sub-chunk, and none."""
        start, end = start_end
        in_size, out_size = 2048, 65536
        key_x, key_i = jax.random.split(jax.random.key(0))
        x = jax.random.normal(key_x, (in_size, 128), jnp.float32).astype(dtype)
        indices = jax.random.randint(key_i, (out_size,), 0, in_size, jnp.int32)

        actual = ragged_gather_v2(
            x, indices, jnp.array([start], jnp.int32), jnp.array([end], jnp.int32)
        )

        self.assertArraysEqual(actual[start:end], x[indices][start:end])

    @parameterized.parameters((3, 338), (0, 16))
    def test_sc_gather_two_slot_ring(self, start, end):
        """32-bit rows whose column chunk leaves room for two gather slots."""
        hidden_size = 3072
        col_size = calculate_col_size(hidden_size, 1)
        if col_size != hidden_size or ring_slots(col_size) != 2:
            self.skipTest("this chip's VMEM gives the row another ring")
        key_x, key_i = jax.random.split(jax.random.key(0))
        x = jax.random.normal(key_x, (512, hidden_size), jnp.float32)
        indices = jax.random.randint(key_i, (1024,), 0, 512, jnp.int32)

        actual = ragged_gather_v2(
            x, indices, jnp.array([start], jnp.int32), jnp.array([end], jnp.int32)
        )

        self.assertArraysEqual(actual[start:end], x[indices][start:end])

    def test_gathers_extra_needs_one_column_chunk(self):
        self.assertTrue(gathers_extra(1536, jnp.int32))
        self.assertFalse(gathers_extra(1536, jnp.bfloat16))
        self.assertTrue(gathers_extra(1792, jnp.int32))
        # 4096 words exceed the SparseCore's one-chunk budget for 32-bit rows.
        self.assertFalse(gathers_extra(4096, jnp.int32))

    def test_sc_gather_extra_rejects_packed_rows(self):
        with self.assertRaisesRegex(ValueError, "extra needs 32-bit rows"):
            ragged_gather_v2(
                jnp.zeros((64, 256), jnp.bfloat16),
                jnp.zeros((64,), jnp.int32),
                jnp.array([0], jnp.int32),
                jnp.array([64], jnp.int32),
                extra=jnp.zeros((64, 128), jnp.float32),
            )

    @pytest.mark.nightly
    def test_benchmark(self):
        benchmark_shapes = [
            # in_size, out_size, hidden_size
            (512, 1024, 8192),
            (1024, 2048, 8192),
            (2048, 4096, 8192),
        ]
        dtype = jnp.bfloat16

        def _time_function(fn, *args, n_repeats=100):
            # Warmup
            for _ in range(10):
                fn(*args).block_until_ready()

            # Asynchronous dispatch to hide Python overhead
            start = time.perf_counter()
            results = [fn(*args) for _ in range(n_repeats)]
            results[-1].block_until_ready()
            end = time.perf_counter()

            return (end - start) / n_repeats

        for in_size, out_size, hidden_size in benchmark_shapes:
            print(
                f"\n=== Running shape: in={in_size}, out={out_size},"
                f" hidden={hidden_size} ==="
            )

            key = jax.random.key(0)
            x = jax.random.normal(key, (in_size, hidden_size), jnp.float32).astype(
                dtype
            )
            indices = jax.random.randint(key, (out_size,), 0, in_size, jnp.int32)

            # For benchmark, use full coverage to test peak performance
            start = 0
            end = out_size
            start_arr = jnp.array([start], jnp.int32)
            end_arr = jnp.array([end], jnp.int32)

            @jax.jit
            def run_v1(x, indices, start_arr, end_arr):
                return ragged_gather(x, indices, start_arr, end_arr)

            @jax.jit
            def run_v2(x, indices, start_arr, end_arr):
                return ragged_gather_v2(x, indices, start_arr, end_arr)

            @jax.jit
            def run_jax(x, indices):
                return x[indices]

            # Run JAX baseline first
            t_jax = _time_function(run_jax, x, indices)
            res_jax = run_jax(x, indices)
            res_jax_sliced = res_jax[start:end]

            print(f"JAX:       {t_jax * 1000:.3f} ms")

            # V1 Kernel
            t_v1_str = "FAILED"
            err_v1_str = "FAILED"
            try:
                t_v1 = _time_function(run_v1, x, indices, start_arr, end_arr)
                t_v1_str = f"{t_v1 * 1000:.3f} ms"
                res_v1 = run_v1(x, indices, start_arr, end_arr)
                res_v1_sliced = res_v1[start:end]
                err_v1 = jnp.max(jnp.abs(res_v1_sliced - res_jax_sliced))
                err_v1_str = f"{float(err_v1):.6f}"
                np.testing.assert_allclose(
                    res_v1_sliced, res_jax_sliced, atol=1e-2, rtol=1e-2
                )
            except Exception:  # pylint: disable=broad-except
                print(
                    f"[Warning] V1 Kernel failed for shape ({in_size}, {out_size},"
                    f" {hidden_size})"
                )

            # V2 Kernel
            t_v2_str = "FAILED"
            err_v2_str = "FAILED"
            try:
                t_v2 = _time_function(run_v2, x, indices, start_arr, end_arr)
                t_v2_str = f"{t_v2 * 1000:.3f} ms"
                res_v2 = run_v2(x, indices, start_arr, end_arr)
                res_v2_sliced = res_v2[start:end]
                err_v2 = jnp.max(jnp.abs(res_v2_sliced - res_jax_sliced))
                err_v2_str = f"{float(err_v2):.6f}"
                np.testing.assert_allclose(
                    res_v2_sliced, res_jax_sliced, atol=1e-2, rtol=1e-2
                )
            except Exception:  # pylint: disable=broad-except
                print(
                    f"[Warning] V2 Kernel failed for shape ({in_size}, {out_size},"
                    f" {hidden_size})"
                )

            print(f"V1 Kernel: {t_v1_str}")
            print(f"V2 Kernel: {t_v2_str}")
            print(f"V1 Kernel vs JAX Max Err: {err_v1_str}")
            print(f"V2 Kernel vs JAX Max Err: {err_v2_str}")


if __name__ == "__main__":
    absltest.main(testLoader=jtu.JaxTestLoader())
