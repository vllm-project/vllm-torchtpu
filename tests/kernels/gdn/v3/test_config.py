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

import dataclasses
from typing import cast
from unittest import mock

import jax
import jax.numpy as jnp
import numpy as np
from absl.testing import absltest, parameterized
from jax.experimental.pallas import tpu as pltpu
from jax.sharding import AbstractDevice, AbstractMesh, use_abstract_mesh

from vllm_torchtpu.kernels.gdn.v3 import config, tiling, vmem_ldst, wrapper

_64MIB_VMEM_LIMIT = int(
    config.GDNConfig.DEFAULT_VMEM_FRACTION
    * pltpu.get_tpu_info_for_chip(pltpu.ChipVersion.TPU_7X, 1).vmem_capacity_bytes
)
# Synthetic ample budget where VMEM never binds, testing headroom gating
# without encoding an unreleased hardware capacity.
_AMPLE_VMEM_LIMIT = 1 << 30


def _tpu_info(num_sublanes: int = 8) -> pltpu.TpuInfo:
    """Returns a TPU7x chip table with the requested `num_sublanes`."""
    info = pltpu.get_tpu_info_for_chip(pltpu.ChipVersion.TPU_7X, 1)
    return dataclasses.replace(info, num_sublanes=num_sublanes)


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
            testcase_name="chunk_size_below_sublanes_2",
            overrides=dict(tile_size=2),
            want=None,
        ),
        dict(
            testcase_name="chunk_size_below_sublanes_4",
            overrides=dict(tile_size=4),
            want=None,
        ),
        dict(
            testcase_name="chunk_size_not_sublane_multiple_12",
            overrides=dict(tile_size=12),
            want=None,
        ),
        dict(
            testcase_name="chunk_size_exact_sublanes_8",
            overrides=dict(
                num_kq_heads=4, num_v_heads=32, dim_size=40 * 128, tile_size=8
            ),
            want=(1, 8, 1, 41 * 128),
        ),
        dict(
            testcase_name="chunk_size_8_below_16_sublanes",
            overrides=dict(
                num_kq_heads=4, num_v_heads=32, dim_size=40 * 128, tile_size=8
            ),
            num_sublanes=16,
            want=None,
        ),
        dict(
            testcase_name="chunk_size_16_exact_16_sublanes",
            overrides=dict(
                num_kq_heads=4, num_v_heads=32, dim_size=40 * 128, tile_size=16
            ),
            num_sublanes=16,
            want=(1, 16, 1, 41 * 128),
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
    def test_qkv_pad_scratch_shape(self, overrides, want, num_sublanes=8):
        self.assertEqual(
            _make_cfg(**overrides).qkv_pad_scratch_shape(_tpu_info(num_sublanes)),
            want,
        )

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
        self, n_kq, n_v, chunk_sz, rec_dtype, vmem_limit, want
    ):
        cfg = _make_cfg(
            recurrent_state_dtype=jnp.dtype(rec_dtype),
            num_kq_heads=n_kq,
            num_v_heads=n_v,
            dim_size=(2 * n_kq + n_v) * 128,
            tile_size=chunk_sz,
        )
        qpad_shape = cfg.qkv_pad_scratch_shape(_tpu_info())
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
            want_shape="f32[1,16,1,1664]",
            expect_skip_log=False,
        ),
        dict(
            testcase_name="gdn_odd_cols_omits_spacer",
            n_kq=3,
            n_v=3,
            attention_mode=config.AttentionMode.GDN,
            mixed_tile_size=16,
            want_shape=None,
            expect_skip_log=False,
        ),
        dict(
            testcase_name="kda_even_cols_omits_spacer",
            n_kq=2,
            n_v=8,
            attention_mode=config.AttentionMode.KDA,
            mixed_tile_size=16,
            want_shape=None,
            expect_skip_log=False,
        ),
        dict(
            testcase_name="small_chunk_below_sublanes_omits_spacer",
            n_kq=2,
            n_v=8,
            attention_mode=config.AttentionMode.GDN,
            mixed_tile_size=4,
            want_shape=None,
            expect_skip_log=False,
        ),
        dict(
            testcase_name="tight_vmem_skips_spacer",
            n_kq=16,
            n_v=64,
            attention_mode=config.AttentionMode.GDN,
            mixed_tile_size=64,
            want_shape=None,
            expect_skip_log=True,
        ),
    )
    def test_wrapper_pallas_call_qkv_pad_scratch_allocation(
        self,
        n_kq,
        n_v,
        attention_mode,
        mixed_tile_size,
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


if __name__ == "__main__":
    absltest.main()
