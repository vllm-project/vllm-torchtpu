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
"""CPU unit tests for GDN kernel configuration and VMEM pad helpers."""

from typing import cast
from unittest import mock

import jax
import jax.numpy as jnp
import numpy as np
from absl.testing import absltest, parameterized
from jax.experimental.pallas import tpu as pltpu
from jax.sharding import AbstractDevice, AbstractMesh, use_abstract_mesh

from vllm_torchtpu.kernels.gdn.v3 import (
    config,
    tiling,
    vmem_ldst,
    wrapper,
)
from vllm_torchtpu.kernels.gdn.v3 import (
    recurrent_state as recurrent_state_lib,
)

_64MIB_VMEM_LIMIT = int(
    config.GDNConfig.DEFAULT_VMEM_FRACTION
    * pltpu.get_tpu_info_for_chip(pltpu.ChipVersion.TPU_7X, 1).vmem_capacity_bytes
)
# Synthetic ample budget where VMEM never binds, testing headroom gating
# without encoding an unreleased hardware capacity.
_AMPLE_VMEM_LIMIT = 1 << 30


def _make_cfg(
    *, recurrent_state_dtype: jax.typing.DTypeLike = jnp.float32, **overrides
) -> config.GDNConfig:
    f32 = jnp.dtype(jnp.float32)
    kwargs = dict(
        mode=config.GDNMode.PER_SEQ,
        dtypes=config.Dtypes(
            act_in=f32,
            act_out=jnp.dtype(jnp.bfloat16),
            compute=f32,
            recurrent_state=jnp.dtype(recurrent_state_dtype),
            conv_state=f32,
        ),
        batch_size=128,
        dim_size=5120,
        kernel_size=4,
        tile_size=128,
        num_kq_heads=4,
        num_v_heads=32,
        kq_head_dim=128,
        v_head_dim=128,
    )
    kwargs.update(overrides)
    return config.GDNConfig(**kwargs)


class QkvPadScratchTest(parameterized.TestCase):
    @parameterized.named_parameters(
        dict(
            testcase_name="gdn_even_cols_40",
            overrides=dict(num_kq_heads=4, num_v_heads=32, dim_size=40 * 128),
            want=(1, 128, 1, 41 * 128),
        ),
        dict(
            testcase_name="gdn_even_cols_80",
            overrides=dict(num_kq_heads=8, num_v_heads=64, dim_size=80 * 128),
            want=(1, 128, 1, 81 * 128),
        ),
        dict(
            testcase_name="kda_excluded",
            overrides=dict(
                attention_mode=config.AttentionMode.KDA,
                num_kq_heads=32,
                num_v_heads=32,
                dim_size=96 * 128,
                tile_size=64,
            ),
            want=None,
        ),
        dict(
            testcase_name="odd_cols_already_conflict_free",
            overrides=dict(num_kq_heads=3, num_v_heads=3, dim_size=9 * 128),
            want=None,
        ),
        dict(
            testcase_name="batched_decode",
            overrides=dict(mode=config.GDNMode.BATCHED, tile_size=8),
            want=None,
        ),
        dict(
            testcase_name="single_token_chunk",
            overrides=dict(tile_size=1),
            want=None,
        ),
        dict(
            testcase_name="speculative_window",
            overrides=dict(window_size=2),
            want=None,
        ),
        dict(
            testcase_name="unaligned_head_dim",
            overrides=dict(
                num_kq_heads=4,
                num_v_heads=32,
                kq_head_dim=64,
                v_head_dim=64,
                dim_size=20 * 128,
            ),
            want=None,
        ),
    )
    def test_qkv_pad_scratch_shape(self, overrides, want):
        self.assertEqual(_make_cfg(**overrides).qkv_pad_scratch_shape(128), want)

    @parameterized.named_parameters(
        dict(
            testcase_name="kq16_v64_f32_c64_64mib_skips",
            n_kq=16,
            n_v=64,
            chunk_sz=64,
            rec_dtype=jnp.float32,
            vmem_limit=_64MIB_VMEM_LIMIT,
            want=False,
        ),
        dict(
            testcase_name="kq16_v64_bf16_c64_64mib_fits",
            n_kq=16,
            n_v=64,
            chunk_sz=64,
            rec_dtype=jnp.bfloat16,
            vmem_limit=_64MIB_VMEM_LIMIT,
            want=True,
        ),
        dict(
            testcase_name="kq16_v64_fp8_c64_64mib_fits",
            n_kq=16,
            n_v=64,
            chunk_sz=64,
            rec_dtype=jnp.uint32,
            state_fmt=config.RecurrentStateFormat.FP8,
            vmem_limit=_64MIB_VMEM_LIMIT,
            want=True,
        ),
        dict(
            testcase_name="kq16_v64_f32_c32_64mib_fits",
            n_kq=16,
            n_v=64,
            chunk_sz=32,
            rec_dtype=jnp.float32,
            vmem_limit=_64MIB_VMEM_LIMIT,
            want=True,
        ),
        dict(
            testcase_name="kq8_v64_f32_c128_ample_vmem_fits",
            n_kq=8,
            n_v=64,
            chunk_sz=128,
            rec_dtype=jnp.float32,
            vmem_limit=_AMPLE_VMEM_LIMIT,
            want=True,
        ),
        dict(
            testcase_name="kq4_v32_f32_c128_64mib_fits",
            n_kq=4,
            n_v=32,
            chunk_sz=128,
            rec_dtype=jnp.float32,
            vmem_limit=_64MIB_VMEM_LIMIT,
            want=True,
        ),
    )
    def test_fits_qkv_pad_scratch(
        self, n_kq, n_v, chunk_sz, rec_dtype, vmem_limit, want, state_fmt=None
    ):
        cfg = _make_cfg(
            recurrent_state_dtype=jnp.dtype(rec_dtype),
            recurrent_state_format=state_fmt,
            num_kq_heads=n_kq,
            num_v_heads=n_v,
            dim_size=(2 * n_kq + n_v) * 128,
            tile_size=chunk_sz,
        )
        qpad_shape = cfg.qkv_pad_scratch_shape(128)
        self.assertIsNotNone(qpad_shape)
        self.assertEqual(
            tiling.fits_qkv_pad_scratch(cfg, qpad_shape, vmem_limit, 128),
            want,
        )

    def test_odd_column_strided_load_is_bit_identical_with_nan_spacer(self):
        """Strided Q/K/V loads from an odd-padded ref ignore the spacer column."""
        rng = np.random.default_rng(5)
        chunk, num_lanes, n_kq, n_v, d = 16, 128, 2, 8, 128
        dim = (2 * n_kq + n_v) * d
        qkv = jnp.asarray(rng.standard_normal((chunk, 1, dim)), dtype=jnp.float32)
        nan_spacer = jnp.full((chunk, 1, num_lanes), jnp.nan, dtype=jnp.float32)
        qkv_padded = jnp.concat([qkv, nan_spacer], axis=-1)

        mesh = AbstractMesh(
            (), (), (), abstract_device=AbstractDevice("TPU7x", 1, "tpu")
        )
        with use_abstract_mesh(mesh):
            kq_lanes = n_kq * (d // num_lanes)
            for num_heads, offset in (
                (n_kq, 0),
                (n_kq, kq_lanes),
                (n_v, 2 * kq_lanes),
            ):
                unpadded = vmem_ldst.load_strided_heads(
                    cast(jax.Ref, qkv), num_heads, d, offset
                )
                padded = vmem_ldst.load_strided_heads(
                    cast(jax.Ref, qkv_padded), num_heads, d, offset
                )
                np.testing.assert_array_equal(np.asarray(padded), np.asarray(unpadded))

    @parameterized.named_parameters(
        dict(
            testcase_name="gdn_even_cols_allocates_spacer",
            n_kq=2,
            n_v=8,
            attention_mode=config.AttentionMode.GDN,
            mixed_tile_size=16,
            gdn_prefill_mode=None,
            want_shape="f32[1,16,1,1664]",
            expect_skip_log=False,
        ),
        dict(
            testcase_name="gdn_odd_cols_omits_spacer",
            n_kq=3,
            n_v=3,
            attention_mode=config.AttentionMode.GDN,
            mixed_tile_size=16,
            gdn_prefill_mode=None,
            want_shape=None,
            expect_skip_log=False,
        ),
        dict(
            testcase_name="kda_even_cols_omits_spacer",
            n_kq=2,
            n_v=8,
            attention_mode=config.AttentionMode.KDA,
            mixed_tile_size=16,
            gdn_prefill_mode=None,
            want_shape=None,
            expect_skip_log=False,
        ),
        dict(
            testcase_name="tight_vmem_sequential_skips_spacer",
            n_kq=16,
            n_v=64,
            attention_mode=config.AttentionMode.GDN,
            mixed_tile_size=64,
            gdn_prefill_mode="sequential",
            want_shape=None,
            expect_skip_log=True,
        ),
        dict(
            testcase_name="tight_vmem_default_block_doubling_allocates_spacer",
            n_kq=16,
            n_v=64,
            attention_mode=config.AttentionMode.GDN,
            mixed_tile_size=64,
            gdn_prefill_mode=None,
            want_shape="f32[1,64,1,12416]",
            expect_skip_log=False,
        ),
    )
    def test_wrapper_pallas_call_qkv_pad_scratch_allocation(
        self,
        n_kq,
        n_v,
        attention_mode,
        mixed_tile_size,
        gdn_prefill_mode,
        want_shape,
        expect_skip_log,
    ):
        """Verifies fused_conv1d_gdn allocates or omits qkv_pad_scratch_ref."""
        d, kernel_size = 128, 4
        tok = mixed_tile_size
        dim = (2 * n_kq + n_v) * d
        is_kda = attention_mode == config.AttentionMode.KDA
        a_dim = n_v * d if is_kda else n_v
        dt_shape = (n_v, d) if is_kda else (n_v,)
        mesh = AbstractMesh(
            (), (), (), abstract_device=AbstractDevice("TPU7x", 1, "tpu")
        )
        mock_logger = mock.MagicMock()
        with (
            use_abstract_mesh(mesh),
            mock.patch.object(wrapper.envs, "TPU_ENABLE_GDN_DYNAMIC_TILING", False),
            mock.patch.object(wrapper, "logger", new=mock_logger),
        ):
            jaxpr_str = str(
                jax.make_jaxpr(
                    lambda: wrapper.fused_conv1d_gdn(
                        qkv=jnp.zeros((tok, dim), jnp.float32),
                        b=jnp.zeros((tok, n_v), jnp.float32),
                        a=jnp.zeros((tok, a_dim), jnp.float32),
                        states=(
                            jnp.zeros((2, kernel_size - 1, dim), jnp.float32),
                            jnp.zeros((2, n_v, d, d), jnp.float32),
                        ),
                        conv_weight=jnp.zeros((dim, 1, kernel_size), jnp.float32),
                        conv_bias=jnp.zeros((dim,), jnp.float32),
                        a_log=jnp.zeros((n_v,), jnp.float32),
                        dt_bias=jnp.zeros(dt_shape, jnp.float32),
                        query_start_loc=jnp.array([0, tok], jnp.int32),
                        state_indices=jnp.array([1], jnp.int32),
                        distribution=jnp.array([0, 1, 1], jnp.int32),
                        seq_lens=jnp.array([tok], jnp.int32),
                        n_kq=n_kq,
                        n_v=n_v,
                        d_k=d,
                        d_v=d,
                        kernel_size=kernel_size,
                        attention_mode=attention_mode,
                        gdn_prefill_mode=gdn_prefill_mode,
                        mixed_tile_size=mixed_tile_size,
                    )
                )()
            )
        padded_dim = (2 * n_kq + n_v + 1) * d
        spacer_sig = f"f32[1,{mixed_tile_size},1,{padded_dim}]"
        if want_shape is not None:
            self.assertIn(want_shape, jaxpr_str)
        else:
            self.assertNotIn(spacer_sig, jaxpr_str)
        if expect_skip_log:
            mock_logger.info_once.assert_called_once()
        else:
            mock_logger.info_once.assert_not_called()


class GDNPrefillModeTest(parameterized.TestCase):
    @parameterized.parameters(
        ("sequential", None),
        ("block_doubling_bf16", None),
        ("block_doubling_fp8", jnp.float8_e4m3fn),
    )
    def test_mxu_operand_dtype(self, mode, want_dtype):
        got = config.GDNPrefillMode(mode).mxu_operand_dtype
        if want_dtype is None:
            self.assertIsNone(got)
        else:
            self.assertEqual(got, jnp.dtype(want_dtype))


class GDNConfigUseBlockDoublingTest(parameterized.TestCase):
    @parameterized.named_parameters(
        dict(testcase_name="bf16_chunk_32", overrides=dict(tile_size=32), want=True),
        dict(testcase_name="bf16_chunk_128", overrides=dict(), want=True),
        dict(
            testcase_name="fp8_chunk_128",
            overrides=dict(gdn_prefill_mode=config.GDNPrefillMode.BLOCK_DOUBLING_FP8),
            want=True,
        ),
        dict(
            testcase_name="sequential",
            overrides=dict(gdn_prefill_mode=config.GDNPrefillMode.SEQUENTIAL),
            want=False,
        ),
        dict(
            testcase_name="batched_decode",
            overrides=dict(mode=config.GDNMode.BATCHED, tile_size=8),
            want=False,
        ),
        dict(
            testcase_name="speculative_window",
            overrides=dict(window_size=2),
            want=False,
        ),
        dict(
            testcase_name="kda",
            overrides=dict(attention_mode=config.AttentionMode.KDA),
            want=False,
        ),
        dict(testcase_name="small_chunk", overrides=dict(tile_size=16), want=False),
        dict(
            testcase_name="non_multiple_of_32",
            overrides=dict(tile_size=48),
            want=False,
        ),
        dict(
            testcase_name="chunk_96_rejected",
            overrides=dict(tile_size=96),
            want=False,
        ),
        dict(
            testcase_name="chunk_192_rejected",
            overrides=dict(tile_size=192),
            want=False,
        ),
        dict(
            testcase_name="chunk_256_supported",
            overrides=dict(tile_size=256),
            want=True,
        ),
    )
    def test_use_block_doubling(self, overrides, want):
        params = dict(gdn_prefill_mode=config.GDNPrefillMode.BLOCK_DOUBLING_BF16)
        params.update(overrides)
        cfg = _make_cfg(**params)
        self.assertEqual(cfg.use_block_doubling, want)
        if want:
            self.assertIn(cfg.gdn_prefill_mode.value, cfg.get_kernel_name())

    def test_fits_qkv_pad_scratch_enforces_vmem_limit_for_block_doubling(self):
        cfg = _make_cfg(
            num_kq_heads=16,
            num_v_heads=64,
            dim_size=(2 * 16 + 64) * 128,
            tile_size=64,
            gdn_prefill_mode=config.GDNPrefillMode.BLOCK_DOUBLING_BF16,
        )
        qpad_shape = cfg.qkv_pad_scratch_shape(128)
        self.assertIsNotNone(qpad_shape)
        self.assertTrue(
            tiling.fits_qkv_pad_scratch(cfg, qpad_shape, _64MIB_VMEM_LIMIT, 128)
        )
        self.assertFalse(
            tiling.fits_qkv_pad_scratch(cfg, qpad_shape, 16 * 1024 * 1024, 128)
        )

    @parameterized.named_parameters(
        dict(testcase_name="fp8_chunk_8", tile_size=8, want_recurrent=True),
        dict(testcase_name="fp8_chunk_16", tile_size=16, want_recurrent=True),
        dict(testcase_name="fp8_chunk_48", tile_size=48, want_recurrent=True),
        dict(testcase_name="fp8_chunk_96", tile_size=96, want_recurrent=True),
        dict(testcase_name="fp8_chunk_192", tile_size=192, want_recurrent=True),
        dict(testcase_name="fp8_chunk_32", tile_size=32, want_recurrent=False),
        dict(testcase_name="fp8_chunk_64", tile_size=64, want_recurrent=False),
        dict(testcase_name="fp8_chunk_128", tile_size=128, want_recurrent=False),
        dict(testcase_name="fp8_chunk_256", tile_size=256, want_recurrent=False),
    )
    def test_fp8_small_chunks_route_to_recurrent_scan(self, tile_size, want_recurrent):
        cfg = _make_cfg(
            tile_size=tile_size,
            gdn_prefill_mode=config.GDNPrefillMode.BLOCK_DOUBLING_BF16,
            recurrent_state_format=config.RecurrentStateFormat.FP8,
            recurrent_state_dtype=jnp.dtype(jnp.uint32),
        )
        self.assertEqual(cfg.use_recurrent, want_recurrent)
        self.assertEqual(cfg.use_block_doubling, not want_recurrent)

    def test_shared_pool_conv_hbm_offset_and_kernel_name_for_fp8(self):
        # GDNConfig delegates conv_hbm_offset to slot_granules (wrapper still
        # rejects shared-pool FP8 until unified-pool layout consumers land).
        cfg = _make_cfg(
            is_shared=True,
            num_v_heads=16,
            kq_head_dim=128,
            v_head_dim=128,
            recurrent_state_format=config.RecurrentStateFormat.FP8,
            recurrent_state_dtype=jnp.dtype(jnp.uint32),
        )
        mesh = AbstractMesh(
            (), (), (), abstract_device=AbstractDevice("TPU7x", 1, "tpu")
        )
        with use_abstract_mesh(mesh):
            self.assertEqual(cfg.conv_hbm_offset, 528)
            self.assertEqual(
                cfg.conv_hbm_offset,
                recurrent_state_lib.slot_granules(
                    config.RecurrentStateFormat.FP8, 16, 128, 128, 128
                ),
            )
        self.assertEndsWith(cfg.get_kernel_name(), "_sfp8")


class BlockDoublingWrapperValidationTest(parameterized.TestCase):
    def _dummy_inputs(
        self, *, head_dim: int = 128, is_kda: bool = False, tok: int = 32
    ):
        n_kq, n_v, kernel_size = 2, 8, 4
        dim = (2 * n_kq + n_v) * head_dim
        a_dim = n_v * head_dim if is_kda else n_v
        dt_shape = (n_v, head_dim) if is_kda else (n_v,)
        return dict(
            qkv=jnp.zeros((tok, dim), jnp.bfloat16),
            b=jnp.zeros((tok, n_v), jnp.bfloat16),
            a=jnp.zeros((tok, a_dim), jnp.bfloat16),
            states=(
                jnp.zeros((2, kernel_size - 1, dim), jnp.float32),
                jnp.zeros((2, n_v, head_dim, head_dim), jnp.float32),
            ),
            conv_weight=jnp.zeros((dim, 1, kernel_size), jnp.float32),
            conv_bias=jnp.zeros((dim,), jnp.float32),
            a_log=jnp.zeros((n_v,), jnp.float32),
            dt_bias=jnp.zeros(dt_shape, jnp.float32),
            query_start_loc=jnp.array([0, tok], jnp.int32),
            state_indices=jnp.array([1], jnp.int32),
            distribution=jnp.array([0, 1, 1], jnp.int32),
            seq_lens=jnp.array([tok], jnp.int32),
            n_kq=n_kq,
            n_v=n_v,
            d_k=head_dim,
            d_v=head_dim,
            kernel_size=kernel_size,
        )

    def _trace(
        self,
        *,
        device: str = "TPU7x",
        head_dim: int = 128,
        is_kda: bool = False,
        tok: int = 32,
        input_overrides: dict | None = None,
        **kwargs,
    ) -> str:
        inputs = self._dummy_inputs(head_dim=head_dim, is_kda=is_kda, tok=tok)
        if input_overrides:
            inputs.update(input_overrides)
        mesh = AbstractMesh(
            (), (), (), abstract_device=AbstractDevice(device, 1, "tpu")
        )
        with use_abstract_mesh(mesh):
            return str(
                jax.make_jaxpr(lambda: wrapper.fused_conv1d_gdn(**inputs, **kwargs))()
            )

    @parameterized.named_parameters(
        dict(
            testcase_name="unknown_mode",
            err=ValueError,
            msg="not a valid GDNPrefillMode",
            kwargs=dict(gdn_prefill_mode="unknown_mode"),
        ),
        dict(
            testcase_name="kda_with_block_doubling",
            err=ValueError,
            msg="only applies to GDN",
            is_kda=True,
            kwargs=dict(
                attention_mode=config.AttentionMode.KDA,
                gdn_prefill_mode="block_doubling_bf16",
            ),
        ),
        dict(
            testcase_name="non_lane_head_dims",
            err=ValueError,
            msg="d_k and d_v",
            head_dim=64,
            kwargs=dict(gdn_prefill_mode="block_doubling_bf16"),
        ),
        dict(
            testcase_name="fp8_without_fp8_mxu",
            err=NotImplementedError,
            msg="TPU v5e.*float8_e4m3fn",
            device="TPU v5e",
            kwargs=dict(gdn_prefill_mode="block_doubling_fp8"),
        ),
    )
    def test_rejects_invalid_prefill_mode_configs(
        self, err, msg, kwargs, device="TPU7x", head_dim=128, is_kda=False
    ):
        with self.assertRaisesRegex(err, msg):
            self._trace(device=device, head_dim=head_dim, is_kda=is_kda, **kwargs)

    def test_prefill_mode_selection_and_fallbacks(self):
        # Default enables BF16 block doubling for eligible GDN; "sequential" opts out.
        self.assertIn("_block_doubling_bf16", self._trace(mixed_tile_size=64))
        self.assertNotIn(
            "_block_doubling",
            self._trace(gdn_prefill_mode="sequential", mixed_tile_size=64),
        )
        # Unsupported chunk sizes, KDA, and non-128 head dims fall back to sequential.
        mock_logger = mock.MagicMock()
        with mock.patch.object(wrapper, "logger", new=mock_logger):
            self.assertNotIn(
                "_block_doubling",
                self._trace(gdn_prefill_mode="block_doubling_bf16", mixed_tile_size=16),
            )
        mock_logger.warning_once.assert_called_once()
        mock_logger.reset_mock()
        with mock.patch.object(wrapper, "logger", new=mock_logger):
            self.assertNotIn(
                "_block_doubling",
                self._trace(mixed_tile_size=16),
            )
        mock_logger.warning_once.assert_not_called()
        self.assertNotIn(
            "_block_doubling",
            self._trace(
                is_kda=True,
                attention_mode=config.AttentionMode.KDA,
                mixed_tile_size=64,
            ),
        )
        # Non-lane-aligned head dims fall back to sequential in mode resolution.
        mesh = AbstractMesh(
            (), (), (), abstract_device=AbstractDevice("TPU7x", 1, "tpu")
        )
        with use_abstract_mesh(mesh):
            self.assertEqual(
                wrapper._resolve_gdn_prefill_mode(
                    None,
                    attention_mode=config.AttentionMode.GDN,
                    state_fmt=config.RecurrentStateFormat.F32,
                    d_k=64,
                    d_v=64,
                ),
                config.GDNPrefillMode.SEQUENTIAL,
            )
            self.assertEqual(
                wrapper._resolve_gdn_prefill_mode(
                    None,
                    attention_mode=config.AttentionMode.GDN,
                    state_fmt=config.RecurrentStateFormat.F32,
                    d_k=128,
                    d_v=128,
                ),
                config.GDNPrefillMode.BLOCK_DOUBLING_BF16,
            )

    def test_fp8_state_validation_errors(self):
        mesh = AbstractMesh(
            (), (), (), abstract_device=AbstractDevice("TPU7x", 1, "tpu")
        )
        packed_rows = recurrent_state_lib.packed_rows(
            config.RecurrentStateFormat.FP8, 8, 128
        )
        packed_rec = jnp.zeros((2, packed_rows, 128), jnp.uint32)

        gdn_inputs = self._dummy_inputs()
        gdn_inputs["states"] = (gdn_inputs["states"][0], packed_rec)

        bad_shape_inputs = self._dummy_inputs()
        bad_shape_inputs["states"] = (
            bad_shape_inputs["states"][0],
            jnp.zeros((2, packed_rows - 1, 128), jnp.uint32),
        )

        kda_inputs = self._dummy_inputs(is_kda=True)
        kda_inputs["states"] = (kda_inputs["states"][0], packed_rec)

        shared_inputs = self._dummy_inputs()
        shared_inputs["states"] = jnp.zeros((2, 4, 1, 128), jnp.float32)

        unaligned_shared = self._dummy_inputs()
        unaligned_shared["states"] = jnp.zeros((2, 1000, 1, 129), jnp.float32)

        valid_shared = self._dummy_inputs()
        valid_shared["states"] = jnp.zeros((2, 400, 1, 128), jnp.float32)

        d64_rows = recurrent_state_lib.packed_rows(
            config.RecurrentStateFormat.FP8, 8, 64
        )
        d64_inputs = self._dummy_inputs(head_dim=64)
        d64_inputs["states"] = (
            d64_inputs["states"][0],
            jnp.zeros((2, d64_rows, 64), jnp.uint32),
        )

        int32_inputs = self._dummy_inputs()
        int32_inputs["states"] = (
            int32_inputs["states"][0],
            packed_rec.view(jnp.int32),
        )

        cases = [
            (
                NotImplementedError,
                "not supported for KDA",
                kda_inputs,
                dict(
                    attention_mode=config.AttentionMode.KDA,
                    recurrent_state_format="fp8",
                ),
            ),
            (
                NotImplementedError,
                "block-doubling",
                gdn_inputs,
                dict(gdn_prefill_mode="sequential", recurrent_state_format="fp8"),
            ),
            (
                ValueError,
                "Expected uint32 or int32 recurrent_state",
                self._dummy_inputs(),
                dict(recurrent_state_format="fp8"),
            ),
            (
                ValueError,
                "Unified pool block of .* cannot hold packed fp8",
                shared_inputs,
                dict(conv_dtype=jnp.float32, recurrent_state_format="fp8"),
            ),
            (
                ValueError,
                "Unified pool block of .* cannot hold packed fp8",
                unaligned_shared,
                dict(conv_dtype=jnp.float32, recurrent_state_format="fp8"),
            ),
            (
                ValueError,
                "requires recurrent_dtype=uint32 or int32",
                valid_shared,
                dict(
                    conv_dtype=jnp.float32,
                    recurrent_dtype=jnp.float32,
                    recurrent_state_format="fp8",
                ),
            ),
            (
                ValueError,
                "recurrent_dtype or recurrent_state",
                shared_inputs,
                dict(conv_dtype=jnp.float32),
            ),
            (
                ValueError,
                "conflicts with recurrent state",
                gdn_inputs,
                dict(recurrent_dtype=jnp.float32, recurrent_state_format="fp8"),
            ),
            (
                ValueError,
                "recurrent_state_format='fp8'",
                gdn_inputs,
                dict(),
            ),
            (
                ValueError,
                "recurrent_state_format='fp8'",
                int32_inputs,
                dict(),
            ),
            (
                ValueError,
                "Expected uint32 or int32 recurrent_state",
                bad_shape_inputs,
                dict(recurrent_state_format="fp8"),
            ),
            (
                ValueError,
                "requires recurrent_dtype=bfloat16",
                self._dummy_inputs(),
                dict(recurrent_state_format="bf16"),
            ),
            (
                ValueError,
                "d_k and d_v",
                d64_inputs,
                dict(recurrent_state_format="fp8"),
            ),
        ]
        with use_abstract_mesh(mesh):
            for err, msg, inputs, kwargs in cases:
                with self.assertRaisesRegex(err, msg):
                    wrapper.fused_conv1d_gdn(**inputs, **kwargs)

    def test_fp8_state_int32_carrier_traces(self):
        rows = recurrent_state_lib.packed_rows(config.RecurrentStateFormat.FP8, 8, 128)
        inputs = self._dummy_inputs()
        int32_states = (inputs["states"][0], jnp.zeros((2, rows, 128), jnp.int32))
        jaxpr = self._trace(
            input_overrides={"states": int32_states},
            recurrent_state_format="fp8",
            mixed_tile_size=64,
        )
        self.assertIn("_sfp8", jaxpr)
        self.assertIn(f"i32[2,{rows},128] = pallas_call", jaxpr)
        # No outer XLA bitcast-convert copy before entering the Pallas kernel.
        self.assertNotIn("bitcast_convert_type", jaxpr.split("pallas_call")[0])

    @parameterized.named_parameters(
        dict(testcase_name="bf16_pool", pool_dtype=jnp.bfloat16, packing=2),
        dict(testcase_name="fp8_pool", pool_dtype=jnp.float8_e4m3fn, packing=4),
    )
    def test_fp8_state_unified_pool_traces(self, pool_dtype, packing):
        # n_v=8, d_k=d_v=128 -> packed FP8 = 264 granules (135,168 B);
        # conv = 3 * 1536 * 4 = 18,432 B (36 granules); total = 300 granules.
        # Pool block of 320 granules holds both regions cleanly.
        pool = jnp.zeros((2, 320, 1, packing, 128), pool_dtype)
        jaxpr = self._trace(
            input_overrides={"states": pool},
            conv_dtype=jnp.float32,
            recurrent_state_format="fp8",
            mixed_tile_size=64,
        )
        self.assertIn("_sfp8", jaxpr)
        self.assertIn("_block_doubling_bf16", jaxpr)

    @parameterized.parameters(False, True)
    def test_fp8_spec_decode_tile_sizing_in_wrapper(self, dynamic_tiling: bool):
        """Verifies both dynamic and static wrapper tiling size FP8 state smaller."""
        n_kq, n_v, d, kernel_size = 8, 64, 128, 4
        num_seqs, num_spec_tokens = 16, 3
        window = num_spec_tokens + 1
        tok = num_seqs * window
        dim = (2 * n_kq + n_v) * d
        num_blocks = num_seqs * window + 1
        rows = recurrent_state_lib.packed_rows(config.RecurrentStateFormat.FP8, n_v, d)
        common = dict(
            qkv=jnp.zeros((tok, dim), jnp.bfloat16),
            b=jnp.zeros((tok, n_v), jnp.bfloat16),
            a=jnp.zeros((tok, n_v), jnp.bfloat16),
            conv_weight=jnp.zeros((dim, 1, kernel_size), jnp.float32),
            conv_bias=jnp.zeros((dim,), jnp.float32),
            a_log=jnp.zeros((n_v,), jnp.float32),
            dt_bias=jnp.zeros((n_v,), jnp.float32),
            query_start_loc=jnp.arange(0, tok + 1, window, dtype=jnp.int32),
            state_indices=jnp.arange(0, num_seqs * window, window, dtype=jnp.int32),
            distribution=jnp.array([num_seqs, num_seqs, num_seqs], dtype=jnp.int32),
            seq_lens=jnp.full((num_seqs,), 64, dtype=jnp.int32),
            read_offsets=jnp.zeros((num_seqs,), dtype=jnp.int32),
            n_kq=n_kq,
            n_v=n_v,
            d_k=d,
            d_v=d,
            kernel_size=kernel_size,
            num_spec_tokens=num_spec_tokens,
            batched_only=True,
        )
        conv = jnp.zeros((num_blocks, kernel_size - 1, dim), jnp.float32)
        rec_f32 = jnp.zeros((num_blocks, n_v, d, d), jnp.float32)
        rec_fp8 = jnp.zeros((num_blocks, rows, d), jnp.uint32)
        mesh = AbstractMesh(
            (), (), (), abstract_device=AbstractDevice("TPU7x", 1, "tpu")
        )
        with (
            use_abstract_mesh(mesh),
            mock.patch.object(
                wrapper.envs, "TPU_ENABLE_GDN_DYNAMIC_TILING", dynamic_tiling
            ),
            mock.patch.object(wrapper, "logger", new=mock.MagicMock()),
        ):
            jaxpr_f32 = str(
                jax.make_jaxpr(
                    lambda: wrapper.fused_conv1d_gdn.__wrapped__(
                        **common, states=(conv, rec_f32)
                    )
                )()
            )
            jaxpr_fp8 = str(
                jax.make_jaxpr(
                    lambda: wrapper.fused_conv1d_gdn.__wrapped__(
                        **common,
                        states=(conv, rec_fp8),
                        recurrent_state_format="fp8",
                    )
                )()
            )
        self.assertIn("_b1_c4_w4", jaxpr_f32)
        self.assertIn("_b2_c4_w4_sfp8", jaxpr_fp8)

    @parameterized.named_parameters(
        dict(
            testcase_name="fp8_1tok_batched_decode_uses_bf16",
            use_fp8=True,
            tok=2,
            num_spec_tokens=0,
            batched_only=True,
            prefill_only=False,
            mixed_tile_size=128,
            want_load_dtype=jnp.bfloat16,
        ),
        dict(
            testcase_name="fp8_spec_verify_keeps_f32",
            use_fp8=True,
            tok=8,
            num_spec_tokens=3,
            batched_only=True,
            prefill_only=False,
            mixed_tile_size=128,
            want_load_dtype=jnp.float32,
        ),
        dict(
            testcase_name="fp8_per_seq_carry_keeps_f32",
            use_fp8=True,
            tok=16,
            num_spec_tokens=0,
            batched_only=False,
            prefill_only=True,
            mixed_tile_size=8,
            want_load_dtype=jnp.float32,
        ),
        dict(
            testcase_name="f32_1tok_batched_decode_keeps_f32",
            use_fp8=False,
            tok=2,
            num_spec_tokens=0,
            batched_only=True,
            prefill_only=False,
            mixed_tile_size=128,
            want_load_dtype=jnp.float32,
        ),
    )
    def test_wrapper_fp8_bf16_load_dtype_gate(
        self,
        *,
        use_fp8: bool,
        tok: int,
        num_spec_tokens: int,
        batched_only: bool,
        prefill_only: bool,
        mixed_tile_size: int,
        want_load_dtype: jnp.dtype,
    ):
        """Proves wrapper passes load_dtype=bfloat16 only for 1-token FP8 HBM decode."""
        n_kq, n_v, d, kernel_size = 2, 8, 128, 4
        window = num_spec_tokens + 1
        num_seqs = 1 if prefill_only else tok // window
        dim = (2 * n_kq + n_v) * d
        num_blocks = num_seqs * window + 2
        conv = jnp.zeros((num_blocks, kernel_size - 1, dim), jnp.float32)
        if use_fp8:
            rows = recurrent_state_lib.packed_rows(
                config.RecurrentStateFormat.FP8, n_v, d
            )
            rec = jnp.zeros((num_blocks, rows, d), jnp.uint32)
            fmt: str | None = "fp8"
        else:
            rec = jnp.zeros((num_blocks, n_v, d, d), jnp.float32)
            fmt = None
        if prefill_only:
            qsl = jnp.array([0, tok], jnp.int32)
            dist = jnp.array([0, 1, 1], jnp.int32)
        else:
            qsl = jnp.arange(0, tok + 1, window, dtype=jnp.int32)
            dist = jnp.array([num_seqs, num_seqs, num_seqs], jnp.int32)
        sidx = jnp.arange(1, 1 + num_seqs * window, window, dtype=jnp.int32)
        inputs = dict(
            qkv=jnp.zeros((tok, dim), jnp.bfloat16),
            b=jnp.zeros((tok, n_v), jnp.bfloat16),
            a=jnp.zeros((tok, n_v), jnp.bfloat16),
            states=(conv, rec),
            conv_weight=jnp.zeros((dim, 1, kernel_size), jnp.float32),
            conv_bias=jnp.zeros((dim,), jnp.float32),
            a_log=jnp.zeros((n_v,), jnp.float32),
            dt_bias=jnp.zeros((n_v,), jnp.float32),
            query_start_loc=qsl,
            state_indices=sidx,
            distribution=dist,
            seq_lens=jnp.full((num_seqs,), 64, jnp.int32),
            read_offsets=(
                jnp.zeros((num_seqs,), jnp.int32) if num_spec_tokens > 0 else None
            ),
            n_kq=n_kq,
            n_v=n_v,
            d_k=d,
            d_v=d,
            kernel_size=kernel_size,
            num_spec_tokens=num_spec_tokens,
            mixed_tile_size=mixed_tile_size,
            batched_only=batched_only,
            prefill_only=prefill_only,
            recurrent_state_format=fmt,
        )
        mesh = AbstractMesh(
            (), (), (), abstract_device=AbstractDevice("TPU7x", 1, "tpu")
        )
        with (
            use_abstract_mesh(mesh),
            mock.patch.object(wrapper.envs, "TPU_ENABLE_GDN_DYNAMIC_TILING", False),
            mock.patch.object(
                recurrent_state_lib,
                "RecurrentStateStream",
                wraps=recurrent_state_lib.RecurrentStateStream,
            ) as stream_spy,
        ):
            jax.make_jaxpr(lambda: wrapper.fused_conv1d_gdn.__wrapped__(**inputs))()
        stream_spy.assert_called_once()
        self.assertEqual(stream_spy.call_args.kwargs["load_dtype"], want_load_dtype)


if __name__ == "__main__":
    absltest.main()
