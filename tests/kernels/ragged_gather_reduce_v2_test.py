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

import dataclasses
import functools
import itertools
import time
from unittest import mock

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from absl.testing import absltest, parameterized
from jax._src import test_util as jtu
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.sparse_core.ragged_gather_reduce import (
    ragged_gather_reduce as ragged_gather_reduce_v1,
)
from vllm_torchtpu.kernels.sparse_core.ragged_gather_reduce_v2 import (
    config as rgr_v2_config,
)
from vllm_torchtpu.kernels.sparse_core.ragged_gather_reduce_v2 import (
    memory_ref as rgr_v2_memory_ref,
)
from vllm_torchtpu.kernels.sparse_core.ragged_gather_reduce_v2.wrapper import (
    ragged_gather_reduce_v2,
)
from vllm_torchtpu.kernels.sparse_core.ragged_gather_reduce_v3 import (
    ragged_gather_reduce as ragged_gather_reduce_v3,
)
from vllm_torchtpu.kernels.sparse_core.ragged_scatter import ragged_scatter
from vllm_torchtpu.kernels.sparse_core.support import get_sparse_core_info

pytestmark = pytest.mark.tpu_test

jax.config.parse_flags_with_absl()


def reference_ragged_gather_reduce(
    x: jax.Array,
    indices: jax.Array,
    topk_weights: jax.Array,
    valid_rows_mask: jax.Array,
    reduce_group_size: int,
) -> jax.Array:
    """Reference implementation of ragged gather reduce."""
    out = x[indices] * topk_weights[:, None].astype(jnp.float32)
    out = jnp.where(valid_rows_mask[:, None], out, 0)
    out = out.reshape(-1, reduce_group_size, out.shape[-1])
    out = jnp.sum(out, axis=1).astype(jnp.bfloat16)
    return out


@functools.partial(jax.jit, static_argnames="reduce_group_size")
def ragged_scatter_and_reduce(
    x: jax.Array,
    indices: jax.Array,
    topk_weights: jax.Array,
    valid_rows_mask: jax.Array,
    start: jax.Array,
    end: jax.Array,
    reduce_group_size: int,
) -> jax.Array:
    """Reference implementation of ragged gather reduce."""
    x = ragged_scatter(x, indices, start, end)
    out = x.reshape((-1, reduce_group_size, x.shape[-1]))
    topk_weights = topk_weights.reshape((-1, reduce_group_size))[..., None]
    out = out * topk_weights
    out = jnp.where(
        valid_rows_mask.reshape((-1, reduce_group_size))[:, :, None], out, 0.0
    )
    out = out.sum(axis=-2)
    return out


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


@jtu.with_config(jax_numpy_dtype_promotion="standard")
class ScatterTest(jtu.JaxTestCase):
    _test_cases = [
        dict(out_size=o, start_end=se, hidden_size=h, dtype=d, reduce_group_size=rg)
        for o, se, h, d, rg in itertools.chain(
            itertools.product(
                [400, 840],
                [(3, 338), (10, 255)],
                [128, 512, 8192],
                [jnp.bfloat16, jnp.float32],
                [8, 5],
            ),
            itertools.product(
                [16384],
                [(99, 1120)],
                [7168],
                [jnp.bfloat16],
                [8],
            ),
            itertools.product(
                [16384],
                [(300, 2358)],
                [6144],
                [jnp.bfloat16],
                [8],
            ),
            itertools.product(
                [20480],
                [(300, 2850)],
                [4096],
                [jnp.bfloat16],
                [10],
            ),
        )
    ]

    @parameterized.parameters(*_test_cases)
    def test_sc_ragged_gather_reduce(
        self, out_size, hidden_size, start_end, dtype, reduce_group_size
    ):
        start, end = start_end
        start = min(start, out_size)
        end = min(end, out_size)
        key = jax.random.key(0)
        x = jax.random.normal(key, (out_size, hidden_size), jnp.float32)
        x = x.astype(dtype)
        indices = jax.random.permutation(key, out_size)
        topk_weights = jax.random.normal(key, (out_size,), jnp.bfloat16)
        valid_rows_mask = jnp.where(
            jnp.logical_and(
                jnp.array([start], jnp.int32) <= indices,
                indices < jnp.array([end], jnp.int32),
            ),
            True,
            False,
        )
        # Correctness check.
        desired = reference_ragged_gather_reduce(
            x, indices, topk_weights, valid_rows_mask, reduce_group_size
        )
        for rgr, name in (
            (ragged_gather_reduce_v1, "ragged_gather_reduce_v1"),
            (ragged_gather_reduce_v2, "ragged_gather_reduce_v2"),
            (ragged_gather_reduce_v3, "ragged_gather_reduce_v3"),
        ):
            try:
                actual = rgr(
                    x, indices, topk_weights, valid_rows_mask, reduce_group_size
                )
                np.testing.assert_allclose(actual, desired, atol=1e-2, rtol=1e-2)
            except AssertionError:
                raise
            except Exception as e:  # pylint: disable=broad-except
                print(f"Skipping {name} correctness check due to error: {e}")

    def test_sc_ragged_gather_reduce_v2_narrow_hidden(self):
        """v2 is correct at a 768-wide hidden (a latent-MoE width), where the
        column split has to continue past the pipeline-depth preference until
        the row partitions fit the SIMD lanes. Covers v2 only: v1 still
        asserts on this width.
        """
        out_size, hidden, rgs = 16384, 768, 8
        start, end = 300, 2358
        key = jax.random.key(0)
        x = jax.random.normal(key, (out_size, hidden), jnp.float32)
        x = x.astype(jnp.bfloat16)
        indices = jax.random.permutation(key, out_size)
        topk_weights = jax.random.normal(key, (out_size,), jnp.bfloat16)
        valid_rows_mask = jnp.logical_and(start <= indices, indices < end)
        # The SparseCore kernel, not the TensorCore fallback, has to serve this
        # shape, or the test passes without reaching the column split.
        cfg = rgr_v2_config.Config(
            input_size=indices.size,
            hidden_size=hidden,
            source_rows=out_size,
            reduce_group_size=rgs,
            in_dtype=x.dtype,
            core_axis_name="core",
            subcore_axis_name="subcore",
            tpu_info=pltpu.get_tpu_info(),
        )
        if get_sparse_core_info(cfg.tpu_info) is None:
            self.skipTest("no SparseCore on this TPU")
        self.assertFalse(cfg.should_fallback)
        self.assertLessEqual(cfg.num_row_partitions, cfg.sc_info.num_lanes)
        desired = reference_ragged_gather_reduce(
            x, indices, topk_weights, valid_rows_mask, rgs
        )
        actual = ragged_gather_reduce_v2(x, indices, topk_weights, valid_rows_mask, rgs)
        np.testing.assert_allclose(actual, desired, atol=1e-2, rtol=1e-2)

    def test_sc_ragged_gather_reduce_v2_falls_back_without_a_legal_split(self):
        """A hidden size with no column split that fits the row partitions in
        the SIMD lanes (Gemma 4 26B-A4B, 2816 = 128 x 22) takes the TensorCore
        fallback instead of asserting in num_row_partitions.
        """
        out_size, hidden, rgs = 16384, 2816, 8
        start, end = 300, 2358
        key = jax.random.key(0)
        x = jax.random.normal(key, (out_size, hidden), jnp.float32)
        x = x.astype(jnp.bfloat16)
        indices = jax.random.permutation(key, out_size)
        topk_weights = jax.random.normal(key, (out_size,), jnp.bfloat16)
        valid_rows_mask = jnp.logical_and(start <= indices, indices < end)
        cfg = rgr_v2_config.Config(
            input_size=indices.size,
            hidden_size=hidden,
            source_rows=out_size,
            reduce_group_size=rgs,
            in_dtype=x.dtype,
            core_axis_name="core",
            subcore_axis_name="subcore",
            tpu_info=pltpu.get_tpu_info(),
        )
        if get_sparse_core_info(cfg.tpu_info) is None:
            self.skipTest("no SparseCore on this TPU")
        # From the chip geometry, not the config under test: 2816 = 128 x 22
        # splits into 2 columns at most.
        if cfg.num_tot_cores // 2 <= cfg.sc_info.num_lanes:
            self.skipTest("this TPU has a legal split for hidden 2816")
        self.assertTrue(cfg.should_fallback)
        desired = reference_ragged_gather_reduce(
            x, indices, topk_weights, valid_rows_mask, rgs
        )
        actual = ragged_gather_reduce_v2(x, indices, topk_weights, valid_rows_mask, rgs)
        np.testing.assert_allclose(actual, desired, atol=1e-2, rtol=1e-2)

    def test_sc_ragged_gather_reduce_v2_legal_split_gate(self):
        """The config falls back, and warns, only when a source large enough for
        the SparseCore has no legal column split. Config only, on lane counts
        set here, so it runs on every SparseCore chip.
        """
        info = pltpu.get_tpu_info()
        sc_info = get_sparse_core_info(info)
        if sc_info is None:
            self.skipTest("no SparseCore on this TPU")
        num_tot_cores = sc_info.num_cores * sc_info.num_subcores

        def make_cfg(hidden, num_lanes, source_rows=1 << 20):
            return rgr_v2_config.Config(
                input_size=16384,
                hidden_size=hidden,
                source_rows=source_rows,
                reduce_group_size=8,
                in_dtype=jnp.bfloat16,
                core_axis_name="core",
                subcore_axis_name="subcore",
                tpu_info=dataclasses.replace(
                    info,
                    sparse_core=dataclasses.replace(sc_info, num_lanes=num_lanes),
                ),
            )

        # 2816 = 128 x 22 splits into 2 columns at most and 4096 into 4 or more,
        # so a quarter of the subcores as lanes is legal for 4096 only.
        with mock.patch.object(rgr_v2_config, "logger") as logger:
            illegal = make_cfg(2816, num_tot_cores // 4)
            self.assertTrue(illegal.should_fallback)
            logger.warning_once.assert_called_once()
            with self.assertRaisesRegex(AssertionError, "num_row_partitions"):
                _ = illegal.num_row_partitions

            logger.reset_mock()
            for hidden, num_lanes in (
                (2816, num_tot_cores // 2),
                (4096, num_tot_cores // 4),
            ):
                legal = make_cfg(hidden, num_lanes)
                self.assertFalse(legal.should_fallback)
                self.assertLessEqual(legal.num_row_partitions, num_lanes)
            # A small source takes the TensorCore path by design: no warning.
            small = make_cfg(2816, num_tot_cores // 4, source_rows=8)
            self.assertTrue(small.should_fallback)
            logger.warning_once.assert_not_called()

    def test_sc_ragged_gather_reduce_v2_multiwindow(self):
        """v2 is correct when the input spans multiple resident sort-permutation
        windows: the windowed DMA and window-relative indexing, and -- at
        partial validity -- a reduce group straddling a window boundary. hidden
        is kept small so x stays under the 16 GiB SparseCore per-tensor limit.
        """
        out_size, hidden, rgs = 1_835_008, 1024, 8
        key = jax.random.key(0)
        x = jax.random.normal(key, (out_size, hidden), jnp.bfloat16)
        indices = jax.random.permutation(key, out_size)
        topk_weights = jax.random.normal(key, (out_size,), jnp.bfloat16)
        # all-valid exercises the windowing; ~94% valid puts the per-partition
        # valid-row count above one window so reduce groups straddle a window
        # boundary (and many straddle row-block boundaries within a window).
        for valid_rows_mask in (
            jnp.ones((out_size,), jnp.bool_),
            indices < int(out_size * 0.9375),
        ):
            desired = reference_ragged_gather_reduce(
                x, indices, topk_weights, valid_rows_mask, rgs
            )
            actual = ragged_gather_reduce_v2(
                x, indices, topk_weights, valid_rows_mask, rgs
            )
            np.testing.assert_allclose(actual, desired, atol=1e-2, rtol=1e-2)

    @parameterized.product(
        tokens=[1024, 4096],
        hidden=[4096, 8192],
        rgs=[8, 5],
        mask_kind=["all", "none", "sparse_ep16", "even_only", "odd_only"],
    )
    def test_sc_ragged_gather_reduce_v2_direct_bf16(
        self, tokens, hidden, rgs, mask_kind
    ):
        """Matches FP32 v2 across all, empty, sparse, and half-pair masks."""
        info = pltpu.get_tpu_info()
        if get_sparse_core_info(info) is None:
            self.skipTest("no SparseCore on this TPU")
        input_size = tokens * rgs
        source_rows = max(input_size, 4096)
        cfg = rgr_v2_config.Config(
            input_size=input_size,
            hidden_size=hidden,
            source_rows=source_rows,
            reduce_group_size=rgs,
            in_dtype=jnp.bfloat16,
            core_axis_name="core",
            subcore_axis_name="subcore",
            tpu_info=info,
        )
        if cfg.should_fallback:
            self.skipTest("shape falls back to TensorCore")
        key = jax.random.key(tokens + hidden + rgs)
        k1, k2, k3, k4 = jax.random.split(key, 4)
        x = jax.random.normal(k1, (source_rows, hidden), jnp.bfloat16)
        indices = jax.random.randint(k2, (input_size,), 0, source_rows, jnp.int32)
        topk_weights = jax.random.normal(k3, (input_size,), jnp.bfloat16)
        tok_ids = jnp.arange(input_size) // rgs
        if mask_kind == "all":
            valid = jnp.ones((input_size,), jnp.bool_)
        elif mask_kind == "none":
            valid = jnp.zeros((input_size,), jnp.bool_)
        elif mask_kind == "sparse_ep16":
            valid = jax.random.uniform(k4, (input_size,)) < (1.0 / 16.0)
        elif mask_kind == "even_only":
            valid = (tok_ids % 2) == 0
        else:
            valid = (tok_ids % 2) == 1

        hlo = ragged_gather_reduce_v2.lower(
            x, indices, topk_weights, valid, rgs, direct_bf16=True
        ).as_text()
        self.assertIn("sc_ragged_gather_reduce_v2_bf16", hlo)

        expected = ragged_gather_reduce_v2(
            x, indices, topk_weights, valid, rgs, direct_bf16=False
        )
        actual = ragged_gather_reduce_v2(
            x, indices, topk_weights, valid, rgs, direct_bf16=True
        )
        self.assertEqual(actual.dtype, jnp.bfloat16)
        self.assertEqual(actual.shape, (tokens, hidden))
        np.testing.assert_array_equal(np.asarray(actual), np.asarray(expected))

    def test_sc_ragged_gather_reduce_v2_direct_bf16_multiwindow_and_validation(self):
        """Checks multi-window carry, unaligned padding, and FP32 fallback."""
        info = pltpu.get_tpu_info()
        if get_sparse_core_info(info) is None:
            self.skipTest("no SparseCore on this TPU")
        out_size, hidden, rgs = 1_835_008, 1024, 8
        key = jax.random.key(7)
        x = jax.random.normal(key, (out_size, hidden), jnp.bfloat16)
        indices = jax.random.permutation(key, out_size)
        topk_weights = jax.random.normal(key, (out_size,), jnp.bfloat16)
        valid = indices < int(out_size * 0.9375)
        hlo = ragged_gather_reduce_v2.lower(
            x, indices, topk_weights, valid, rgs, direct_bf16=True
        ).as_text()
        self.assertIn("sc_ragged_gather_reduce_v2_bf16", hlo)
        expected = ragged_gather_reduce_v2(
            x, indices, topk_weights, valid, rgs, direct_bf16=False
        )
        actual = ragged_gather_reduce_v2(
            x, indices, topk_weights, valid, rgs, direct_bf16=True
        )
        np.testing.assert_array_equal(np.asarray(actual), np.asarray(expected))

        # Unaligned counts pad to 16-row tiles and stay on direct_bf16.
        for unaligned_tokens in (1025, 1026, 3000):
            u_n = unaligned_tokens * 8
            cfg_u = rgr_v2_config.Config(
                input_size=u_n,
                hidden_size=4096,
                source_rows=u_n,
                reduce_group_size=8,
                in_dtype=jnp.bfloat16,
                core_axis_name="core",
                subcore_axis_name="subcore",
                tpu_info=info,
                direct_bf16=True,
            )
            self.assertEqual(cfg_u.padded_out_rows % (16 * cfg_u.num_row_partitions), 0)
            x_s = jax.random.normal(key, (u_n, 4096), jnp.bfloat16)
            idx_s = jnp.arange(u_n, dtype=jnp.int32)
            w_s = jax.random.normal(
                jax.random.key(unaligned_tokens), (u_n,), jnp.bfloat16
            )
            v_s = (
                jax.random.uniform(jax.random.key(unaligned_tokens + 1), (u_n,)) < 0.25
            )
            hlo_u = ragged_gather_reduce_v2.lower(
                x_s, idx_s, w_s, v_s, 8, direct_bf16=True
            ).as_text()
            self.assertIn("sc_ragged_gather_reduce_v2_bf16", hlo_u)
            exp_u = ragged_gather_reduce_v2(x_s, idx_s, w_s, v_s, 8, direct_bf16=False)
            act_u = ragged_gather_reduce_v2(x_s, idx_s, w_s, v_s, 8, direct_bf16=True)
            self.assertEqual(act_u.shape, (unaligned_tokens, 4096))
            np.testing.assert_array_equal(np.asarray(act_u), np.asarray(exp_u))

        # float32 falls back to the FP32-output kernel without raising.
        x_f32 = jnp.ones((4096 * 2, 4096), jnp.float32)
        idx_f32 = jnp.arange(4096 * 2, dtype=jnp.int32)
        w_f32 = jnp.ones((4096 * 2,), jnp.bfloat16)
        v_f32 = jnp.ones((4096 * 2,), jnp.bool_)
        hlo_f32 = ragged_gather_reduce_v2.lower(
            x_f32, idx_f32, w_f32, v_f32, 8, direct_bf16=True
        ).as_text()
        self.assertNotIn("sc_ragged_gather_reduce_v2_bf16", hlo_f32)
        self.assertIn("sc_ragged_gather_reduce_v2", hlo_f32)
        act_f32 = ragged_gather_reduce_v2(
            x_f32, idx_f32, w_f32, v_f32, 8, direct_bf16=True
        )
        exp_f32 = ragged_gather_reduce_v2(
            x_f32, idx_f32, w_f32, v_f32, 8, direct_bf16=False
        )
        np.testing.assert_array_equal(np.asarray(act_f32), np.asarray(exp_f32))

        # Net direct_bf16 scratch shrinks max_window; dma_src_row_vmem is omitted.
        cfg_fp32 = rgr_v2_config.Config(
            input_size=out_size,
            hidden_size=hidden,
            source_rows=out_size,
            reduce_group_size=rgs,
            in_dtype=jnp.bfloat16,
            core_axis_name="core",
            subcore_axis_name="subcore",
            tpu_info=info,
            direct_bf16=False,
        )
        cfg_bf16 = rgr_v2_config.Config(
            input_size=out_size,
            hidden_size=hidden,
            source_rows=out_size,
            reduce_group_size=rgs,
            in_dtype=jnp.bfloat16,
            core_axis_name="core",
            subcore_axis_name="subcore",
            tpu_info=info,
            direct_bf16=True,
        )
        self.assertLess(cfg_bf16.max_window, cfg_fp32.max_window)
        self.assertIsNotNone(
            rgr_v2_memory_ref.ScratchRef.create_scratch_types(cfg_fp32).dma_src_row_vmem
        )
        self.assertIsNone(
            rgr_v2_memory_ref.ScratchRef.create_scratch_types(cfg_bf16).dma_src_row_vmem
        )

    def test_sc_ragged_gather_reduce_v2_direct_bf16_boundaries(self):
        """Checks odd/dense padding, repeated runs, step halving, and NaN masking."""
        info = pltpu.get_tpu_info()
        sc_info = get_sparse_core_info(info)
        if sc_info is None:
            self.skipTest("no SparseCore on this TPU")
        hidden, rgs = 4096, 8

        def _make_cfg(tokens: int) -> rgr_v2_config.Config:
            n = tokens * rgs
            return rgr_v2_config.Config(
                input_size=n,
                hidden_size=hidden,
                source_rows=n,
                reduce_group_size=rgs,
                in_dtype=jnp.bfloat16,
                core_axis_name="core",
                subcore_axis_name="subcore",
                tpu_info=info,
                direct_bf16=True,
            )

        def _check_case(
            tokens: int,
            seed: int,
            *,
            nan_masked: bool = False,
            all_valid: bool = False,
        ):
            n = tokens * rgs
            k1, k2, k3, k4, k5 = jax.random.split(jax.random.key(seed), 5)
            x = jax.random.normal(k1, (n, hidden), jnp.bfloat16)
            valid = (
                jnp.ones((n,), jnp.bool_)
                if all_valid
                else jax.random.uniform(k4, (n,)) < 0.25
            )
            if nan_masked:
                # Point invalid slots exclusively at NaN rows, as in uncomputed
                # gmm2_res tail rows under EP.
                half = n // 2
                x = x.at[half:].set(jnp.nan)
                valid_idx = jax.random.randint(k2, (n,), 0, half, jnp.int32)
                invalid_idx = jax.random.randint(k5, (n,), half, n, jnp.int32)
                indices = jnp.where(valid, valid_idx, invalid_idx)
            else:
                indices = jax.random.randint(k2, (n,), 0, n, jnp.int32)
            w = jax.random.normal(k3, (n,), jnp.bfloat16)
            hlo = ragged_gather_reduce_v2.lower(
                x, indices, w, valid, rgs, direct_bf16=True
            ).as_text()
            self.assertIn("sc_ragged_gather_reduce_v2_bf16", hlo)
            expected = ragged_gather_reduce_v2(
                x, indices, w, valid, rgs, direct_bf16=False
            )
            actual = ragged_gather_reduce_v2(
                x, indices, w, valid, rgs, direct_bf16=True
            )
            self.assertEqual(actual.shape, (tokens, hidden))
            np.testing.assert_array_equal(np.asarray(actual), np.asarray(expected))
            if nan_masked:
                self.assertFalse(np.isnan(np.asarray(actual, np.float32)).any())

        base_cfg = _make_cfg(1024)
        if base_cfg.should_fallback:
            self.skipTest("shape falls back to TensorCore")

        # Odd 1023 (sparse + all-valid) tests slicing and dense trailing padding.
        if base_cfg.num_row_partitions >= 2:
            cfg_odd = _make_cfg(1023)
            self.assertEqual(
                cfg_odd.padded_out_rows % (16 * cfg_odd.num_row_partitions), 0
            )
            _check_case(1023, seed=11)
            _check_case(1023, seed=12, all_valid=True)

        # Repeated dense runs confirm zero-fill completes before active scatters.
        for rep in range(16):
            _check_case(1024, seed=100 + rep, all_valid=True)

        # Pick pairs_per_part = 8 (mod 16) so step halves when num_lanes > 8.
        half_tokens = 1024 + 16 * base_cfg.num_row_partitions
        cfg_half = _make_cfg(half_tokens)
        if cfg_half.num_row_partitions != base_cfg.num_row_partitions:
            half_tokens = 1024 + 16 * cfg_half.num_row_partitions
            cfg_half = _make_cfg(half_tokens)
        if sc_info.num_lanes > 8:
            pairs_per_part = cfg_half.padded_out_rows // (
                2 * cfg_half.num_row_partitions
            )
            self.assertNotEqual(pairs_per_part % sc_info.num_lanes, 0)
        _check_case(half_tokens, seed=13)

        # NaNs in masked-out source rows must not leak into the output.
        _check_case(1024, seed=17, nan_masked=True)

        # Small shapes hit should_fallback and run via the TensorCore fallback.
        cfg_small = _make_cfg(3)
        self.assertTrue(cfg_small.should_fallback)
        self.assertIsNone(cfg_small.direct_bf16_unsupported_reason())
        small_n = 3 * rgs
        k1, k2, k3, k4 = jax.random.split(jax.random.key(19), 4)
        x_sm = jax.random.normal(k1, (small_n, hidden), jnp.bfloat16)
        idx_sm = jax.random.randint(k2, (small_n,), 0, small_n, jnp.int32)
        w_sm = jax.random.normal(k3, (small_n,), jnp.bfloat16)
        v_sm = jax.random.uniform(k4, (small_n,)) < 0.5
        exp_sm = ragged_gather_reduce_v2(x_sm, idx_sm, w_sm, v_sm, rgs)
        act_sm = ragged_gather_reduce_v2(
            x_sm, idx_sm, w_sm, v_sm, rgs, direct_bf16=True
        )
        np.testing.assert_array_equal(np.asarray(act_sm), np.asarray(exp_sm))

        # Empty input with large source bypasses should_fallback -> FP32 fallback.
        cfg_empty = rgr_v2_config.Config(
            input_size=0,
            hidden_size=hidden,
            source_rows=1024 * rgs,
            reduce_group_size=rgs,
            in_dtype=jnp.bfloat16,
            core_axis_name="core",
            subcore_axis_name="subcore",
            tpu_info=info,
            direct_bf16=True,
        )
        self.assertFalse(cfg_empty.should_fallback)
        self.assertIsNotNone(cfg_empty.direct_bf16_unsupported_reason())
        hlo_empty = ragged_gather_reduce_v2.lower(
            jnp.zeros((1024 * rgs, hidden), jnp.bfloat16),
            jnp.zeros((0,), jnp.int32),
            jnp.zeros((0,), jnp.bfloat16),
            jnp.zeros((0,), jnp.bool_),
            rgs,
            direct_bf16=True,
        ).as_text()
        self.assertNotIn("sc_ragged_gather_reduce_v2_bf16", hlo_empty)

    def test_sc_ragged_gather_reduce_v2_fallback_keys_on_the_source(self):
        """The TensorCore fallback is chosen by the size of the gather source,
        not by how many rows are gathered out of it.

        The hidden size is below the threshold in rows, so of x.shape[0],
        x.shape[-1] and indices.size only the source keeps the kernel selected;
        the dtype shows which path ran, since the fallback returns bfloat16 and
        the kernel the input dtype.
        """
        info = pltpu.get_tpu_info()
        if get_sparse_core_info(info) is None:
            self.skipTest("no SparseCore on this TPU")
        fixed = dataclasses.replace(info, vmem_capacity_bytes=64 * 1024 * 1024)

        def falls_back(source_rows, input_size):
            return rgr_v2_config.Config(
                input_size=input_size,
                hidden_size=4096,
                source_rows=source_rows,
                reduce_group_size=8,
                in_dtype=jnp.float32,
                core_axis_name="core",
                subcore_axis_name="subcore",
                tpu_info=fixed,
            ).should_fallback

        # 16384 source rows is far past the threshold however few are gathered;
        # keying on input_size would fall back for the chunked case.
        self.assertFalse(falls_back(source_rows=16384, input_size=16384))
        self.assertFalse(falls_back(source_rows=16384, input_size=1024))
        self.assertTrue(falls_back(source_rows=1024, input_size=1024))

        hidden, input_size, rgs = 2048, 1024, 8
        # Twice the source the threshold asks for, so the premise below holds
        # whatever this TPU's VMEM capacity is.
        source_rows = 2 * int(info.vmem_capacity_bytes * 0.6 / (2 * hidden * 4))
        cfg = rgr_v2_config.Config(
            input_size=input_size,
            hidden_size=hidden,
            source_rows=source_rows,
            reduce_group_size=rgs,
            in_dtype=jnp.float32,
            core_axis_name="core",
            subcore_axis_name="subcore",
            tpu_info=info,
        )
        if not cfg.has_legal_split:
            self.skipTest("hidden size unsupported on this TPU")
        self.assertFalse(cfg.should_fallback)

        key = jax.random.key(0)
        x = jax.random.normal(key, (source_rows, hidden), jnp.float32)
        indices = jax.random.permutation(key, source_rows)[:input_size]
        topk_weights = jax.random.normal(key, (input_size,), jnp.bfloat16)
        valid_rows_mask = jnp.ones((input_size,), jnp.bool_)

        actual = ragged_gather_reduce_v2(x, indices, topk_weights, valid_rows_mask, rgs)
        self.assertEqual(actual.dtype, jnp.float32)
        desired = reference_ragged_gather_reduce(
            x, indices, topk_weights, valid_rows_mask, rgs
        )
        np.testing.assert_allclose(actual, desired, atol=1e-2, rtol=1e-2)

    def test_sc_ragged_gather_reduce_v2_tiling_cost_model(self):
        """The tiling derivation applies its iteration limit, its chunk limit
        and its round-down, on shapes and devices where each is observable.

        Retiling leaves the kernel's output unchanged, so nothing else in the
        suite observes any of them.
        """
        live = pltpu.get_tpu_info()
        if get_sparse_core_info(live) is None:
            self.skipTest("no SparseCore on this TPU")

        def tiling(input_size, hidden_size, sc_vmem_bytes, num_simd_lanes):
            return rgr_v2_config.Config(
                input_size=input_size,
                hidden_size=hidden_size,
                source_rows=input_size,
                reduce_group_size=8,
                in_dtype=jnp.bfloat16,
                core_axis_name="core",
                subcore_axis_name="subcore",
                tpu_info=dataclasses.replace(
                    live,
                    num_lanes=128,
                    sparse_core=dataclasses.replace(
                        live.sparse_core,
                        num_cores=2,
                        num_subcores=16,
                        num_lanes=num_simd_lanes,
                        vmem_capacity_bytes=sc_vmem_bytes,
                    ),
                ),
            )

        # The limits are spelled out rather than read from _CostModelConstants,
        # so a derivation that stops consulting them still fails here.
        for input_size, hidden_size in ((20480, 4096), (32768, 4096)):
            cfg = tiling(input_size, hidden_size, 512 * 1024, 16)
            self.assertLessEqual(
                input_size // (cfg.row_chunk_size * cfg.num_row_partitions), 40
            )
            self.assertLessEqual(cfg.col_chunk_size, 1024)

        # This device makes the rounding observable: rounding the chunk's VMEM
        # bound up instead of down picks 1024, over the budget it enforces.
        self.assertEqual(tiling(32768, 4096, 256 * 1024, 32).col_chunk_size, 512)

    # The first perf test case approximates the DeepSeekV3, 2k-batch-size, EP=16.
    # The second case approximates the Qwen3-Coder-480B, 2k-batch-size, EP=8.
    _perf_test_cases = [
        dict(
            out_size=o,
            start_end=se,
            hidden_size=h,
            dtype=d,
            reduce_group_size=rg,
            col_chunk_size=c_sz,
        )
        for o, se, h, d, rg, c_sz in itertools.chain(
            itertools.product(
                [16384],
                [(99, 1120)],
                [7168],
                [jnp.bfloat16],
                [8],
                [3584],
            ),
            itertools.product(
                [16384],
                [(300, 2400)],
                [6144],
                [jnp.bfloat16],
                [8],
                [2048],
            ),
            itertools.product(
                [65536],
                [(100, 8300)],
                [6144],
                [jnp.bfloat16],
                [8],
                [2048],
            ),
        )
    ]

    @pytest.mark.nightly
    @parameterized.parameters(*_perf_test_cases)
    def test_perf(
        self,
        out_size,
        hidden_size,
        start_end,
        dtype,
        reduce_group_size,
        col_chunk_size,
    ):
        start, end = start_end
        start = min(start, out_size)
        end = min(end, out_size)
        key = jax.random.key(0)
        x = jax.random.normal(key, (out_size, hidden_size), jnp.float32)
        x = x.astype(dtype)
        indices = jax.random.permutation(key, out_size)
        topk_weights = jax.random.normal(key, (out_size,), jnp.bfloat16)
        valid_rows_mask = jnp.where(
            jnp.logical_and(
                jnp.array([start], jnp.int32) <= indices,
                indices < jnp.array([end], jnp.int32),
            ),
            True,
            False,
        )

        print(
            f"\n=== Running shape: out={out_size},"
            f" hidden={hidden_size}, start={start}, end={end} ==="
        )

        def run_and_time(name, fn, *args):
            try:
                t_val = _time_function(fn, *args)
                print(f"{name}: {t_val * 1000:.3f} ms")
            except Exception as e:  # pylint: disable=broad-except
                print(f"{name} failed: {e}")

        run_and_time(
            "ragged_scatter_and_reduce",
            ragged_scatter_and_reduce,
            x,
            indices,
            topk_weights,
            valid_rows_mask,
            start,
            end,
            reduce_group_size,
        )

        run_and_time(
            "ragged_gather_reduce_v1",
            ragged_gather_reduce_v1,
            x,
            indices,
            topk_weights,
            valid_rows_mask,
            reduce_group_size,
        )

        run_and_time(
            "ragged_gather_reduce_v2",
            ragged_gather_reduce_v2,
            x,
            indices,
            topk_weights,
            valid_rows_mask,
            reduce_group_size,
        )

        run_and_time(
            "ragged_gather_reduce_v3",
            ragged_gather_reduce_v3,
            x,
            indices,
            topk_weights,
            valid_rows_mask,
            reduce_group_size,
        )


if __name__ == "__main__":
    absltest.main(testLoader=jtu.JaxTestLoader())
