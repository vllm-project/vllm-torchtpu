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

"""CPU tests for tiling, config checks, and test helpers (via TpuInfo presets)."""

import contextlib
import dataclasses
from typing import NamedTuple
from unittest import mock

import jax
import jax.numpy as jnp
from absl.testing import absltest, parameterized
from jax.experimental.pallas import tpu as pltpu

from tests.kernels.fused_attn_proj import models, util
from vllm_torchtpu.kernels.experimental.batched_rpa import configs as rpa_configs
from vllm_torchtpu.kernels.fused_attn_proj.common import model_config, tiling
from vllm_torchtpu.kernels.fused_attn_proj.gdn import config as gdn_config
from vllm_torchtpu.kernels.fused_attn_proj.gdn import weights as gdn_weights
from vllm_torchtpu.kernels.fused_attn_proj.gqa import config as gqa_config
from vllm_torchtpu.kernels.fused_attn_proj.gqa import weights as gqa_weights
from vllm_torchtpu.kernels.fused_attn_proj.out_proj import config as out_proj_config

CHIPS = (pltpu.ChipVersion.TPU_7X, pltpu.ChipVersion.TPU_8T)
KV_LAYOUTS = (
    rpa_configs.KVLayout.SEQ_ALONG_LANE,
    rpa_configs.KVLayout.HEAD_ALONG_SUBLANE,
)


def _on_chip(
    chip: pltpu.ChipVersion,
) -> tuple[pltpu.TpuInfo, contextlib.AbstractContextManager[object]]:
    tpu_info = pltpu.get_tpu_info_for_chip(chip, 1)
    return tpu_info, mock.patch(
        "jax.experimental.pallas.tpu.get_tpu_info", return_value=tpu_info
    )


def gqa_cfg(
    model: models.Model,
    num_tokens: int,
    chip: pltpu.ChipVersion = pltpu.ChipVersion.TPU_7X,
    kv_layout: rpa_configs.KVLayout = rpa_configs.KVLayout.SEQ_ALONG_LANE,
    tile_size: int | None = None,
) -> tuple[pltpu.TpuInfo, gqa_config.FusedQkvConfig]:
    """fused_qkv's config on chip, with abstract prepared weights."""
    tpu_info, on_chip = _on_chip(chip)
    with on_chip:
        s = model.config
        weights = jax.eval_shape(
            lambda: models.prepare_gqa_weights(s, models.make_inputs(model, 128)[2])
        )
        x = jax.ShapeDtypeStruct((num_tokens, weights.w.shape[0]), jnp.bfloat16)
        residual = x if s.residual else None
        cfg = gqa_config.FusedQkvConfig.create(
            s,
            x,
            residual,
            weights,
            kv_layout=kv_layout,
            page_size=128,
            tile_size=tile_size,
        )
    return tpu_info, cfg


class TileConfigTest(parameterized.TestCase):
    def assert_fits(
        self,
        tpu_info: pltpu.TpuInfo,
        row_bytes: NamedTuple,
        t: tiling.TileConfig,
    ) -> None:
        """Asserts t's tiles fit in VMEM and divide evenly."""
        need = tiling.total_bytes(row_bytes) * t.tile_size
        self.assertLessEqual(
            need + t.policy.vmem_estimate_margin_bytes, t.vmem_limit_bytes
        )
        self.assertEqual(t.num_tokens % t.tile_size, 0)
        self.assertEqual(t.tile_size % t.matmul_rows, 0)
        self.assertEqual(t.matmul_rows % t.prep_rows, 0)
        del tpu_info

    @parameterized.product(
        name=[m.name for m in models.MODELS],
        num_tokens=(128, 1024, 16384),
        kv_layout=KV_LAYOUTS,
        chip=CHIPS,
    )
    def test_gqa_valid(self, name, num_tokens, kv_layout, chip):
        model = models.BY_NAME[name]
        tpu_info, cfg = gqa_cfg(model, num_tokens, chip, kv_layout)
        t = cfg.tile
        self.assertEqual(t.tile_size % tpu_info.num_lanes, 0)
        self.assertEqual(t.norm_cols % tpu_info.num_lanes, 0)
        with _on_chip(chip)[1]:
            bytes_per_row = gqa_config.bytes_per_row(
                model.config, kv_layout, cfg.hidden_size
            )
        self.assert_fits(tpu_info, bytes_per_row, t)

    @parameterized.parameters(
        (pltpu.ChipVersion.TPU_7X, 32, 512),
        (pltpu.ChipVersion.TPU_8T, 64, 512),
    )
    def test_hardware_tiles(self, chip, prep_rows, norm_cols):
        _, cfg = gqa_cfg(models.QWEN3_5_TP8, 1024, chip)
        self.assertEqual(cfg.tile.prep_rows, prep_rows)
        self.assertEqual(cfg.tile.norm_cols, norm_cols)

    # The "picked" column of the sweep table in kernel/common/tiling.py.
    @parameterized.parameters(
        ("qwen3_coder_tp8", 1024, 256),
        ("qwen3_coder_tp8", 16384, 256),
        ("qwen3_5_tp8", 1024, 256),
        ("qwen3_5_tp8", 16384, 512),
        ("qwen3_5_tp2", 1024, 128),
        ("qwen3_5_tp2", 16384, 128),
        ("gemma4_sliding_tp4", 1024, 256),
        ("gemma4_sliding_tp4", 16384, 512),
        ("gemma4_full_tp4", 1024, 256),
        ("gemma4_full_tp4", 16384, 512),
        ("gpt_oss_tp4", 1024, 256),
        ("gpt_oss_tp4", 16384, 512),
    )
    def test_matches_sweep(self, name, num_tokens, picked):
        _, cfg = gqa_cfg(models.BY_NAME[name], num_tokens)
        self.assertEqual(cfg.tile.tile_size, picked)

    def test_tile_size_override(self):
        _, cfg = gqa_cfg(models.GPT_OSS_TP4, 16384, tile_size=128)
        self.assertEqual(cfg.tile.tile_size, 128)
        self.assertEqual(cfg.tile.matmul_rows, 128)

    @parameterized.product(
        name=[m.name for m in models.MODELS],
        num_tokens=(64, 128, 1024, 16384),
        chip=CHIPS,
    )
    def test_out_proj_valid(self, name, num_tokens, chip):
        model = models.BY_NAME[name]
        tpu_info, on_chip = _on_chip(chip)
        with on_chip:
            s = model.config
            o, weights, gate = jax.eval_shape(
                lambda: models.make_out_proj_inputs(
                    model, num_tokens, t_rpa=max(num_tokens, 128)
                )
            )
            cfg = out_proj_config.FusedOutProjConfig.create(
                s, o, gate, weights, num_tokens=num_tokens
            )
            bytes_per_row = out_proj_config.bytes_per_row(s, cfg.hidden_size)
        self.assert_fits(tpu_info, bytes_per_row, cfg.tile)


class ConfigAndUtilTest(absltest.TestCase):
    def test_rms_noscale_input_norm_rejected_for_fp8_and_allowed_for_bf16(self):
        """fp8 fused_qkv/fused_gdn reject rms_noscale; bf16 fused_qkv allows it."""
        msg = "rms_noscale input_norm is not supported with fp8 weights"
        with _on_chip(pltpu.ChipVersion.TPU_7X)[1]:
            qkv_model = models.QWEN3_5_TP8
            qkv_cfg_model = dataclasses.replace(
                qkv_model.config,
                input_norm=model_config.Norm.RMS_NOSCALE,
            )
            with self.assertRaisesRegex(AssertionError, msg):
                gqa_weights.prepare_input_norm_w(
                    None,
                    fp8=True,
                    input_norm=model_config.Norm.RMS_NOSCALE,
                    act_quant_block=qkv_cfg_model.act_quant_block,
                )
            qkv_w = jax.ShapeDtypeStruct(
                (qkv_model.hidden_size, qkv_cfg_model.num_cols), jnp.float8_e4m3fn
            )
            qkv_w_scale = jax.ShapeDtypeStruct((1, qkv_cfg_model.num_cols), jnp.float32)
            qkv_weights = model_config.GqaWeights(
                qkv_w, qkv_w_scale, None, None, None, None
            )
            qkv_x = jax.ShapeDtypeStruct((128, qkv_model.hidden_size), jnp.bfloat16)
            with self.assertRaisesRegex(AssertionError, msg):
                gqa_config.FusedQkvConfig.create(
                    qkv_cfg_model,
                    qkv_x,
                    qkv_x if qkv_cfg_model.residual else None,
                    qkv_weights,
                    kv_layout=rpa_configs.KVLayout.SEQ_ALONG_LANE,
                    page_size=128,
                )

            bf16_model = models.GPT_OSS_TP4
            bf16_cfg_model = dataclasses.replace(
                bf16_model.config,
                input_norm=model_config.Norm.RMS_NOSCALE,
            )
            self.assertIsNone(
                gqa_weights.prepare_input_norm_w(
                    None,
                    fp8=False,
                    input_norm=model_config.Norm.RMS_NOSCALE,
                    act_quant_block=bf16_cfg_model.act_quant_block,
                )
            )
            bf16_w = jax.ShapeDtypeStruct(
                (bf16_model.hidden_size, bf16_cfg_model.num_cols), jnp.bfloat16
            )
            bf16_bias = jax.ShapeDtypeStruct((1, bf16_cfg_model.num_cols), jnp.bfloat16)
            bf16_weights = model_config.GqaWeights(
                bf16_w, None, bf16_bias, None, None, None
            )
            bf16_x = jax.ShapeDtypeStruct((128, bf16_model.hidden_size), jnp.bfloat16)
            bf16_cfg = gqa_config.FusedQkvConfig.create(
                bf16_cfg_model,
                bf16_x,
                bf16_x if bf16_cfg_model.residual else None,
                bf16_weights,
                kv_layout=rpa_configs.KVLayout.SEQ_ALONG_LANE,
                page_size=128,
            )
            self.assertEqual(bf16_cfg.model.input_norm, model_config.Norm.RMS_NOSCALE)

            gdn_model = models.GDN_MODELS[0]
            gdn_cfg_model = dataclasses.replace(
                gdn_model.config,
                input_norm=model_config.Norm.RMS_NOSCALE,
            )
            in_proj_ba = jnp.zeros(
                (gdn_cfg_model.act_quant_block, gdn_cfg_model.side_cols), jnp.bfloat16
            )
            with self.assertRaisesRegex(AssertionError, msg):
                gdn_weights.prepare_weights(
                    in_proj_ba,
                    None,
                    num_v_heads=gdn_cfg_model.num_v_heads,
                    input_norm=model_config.Norm.RMS_NOSCALE,
                    act_quant_block=gdn_cfg_model.act_quant_block,
                )
            w = jax.ShapeDtypeStruct(
                (gdn_model.hidden_size, gdn_cfg_model.num_cols), jnp.float8_e4m3fn
            )
            w_scale = jax.ShapeDtypeStruct((1, gdn_cfg_model.num_cols), jnp.float32)
            ba_w = jax.ShapeDtypeStruct((gdn_model.hidden_size, 128), jnp.bfloat16)
            weights = model_config.GdnWeights(w, w_scale, ba_w, None)
            x = jax.ShapeDtypeStruct((128, gdn_model.hidden_size), jnp.bfloat16)
            with self.assertRaisesRegex(AssertionError, msg):
                gdn_config.FusedGdnConfig.create(
                    gdn_cfg_model, x, x if gdn_cfg_model.residual else None, weights
                )

    def test_is_same_layout_copy_requires_two_shapes(self):
        # Async prefetch copy-start: only memory space S(1) vs S(0) differs.
        prefetch = (
            "  %copy-start.1 = (bf16[64,4096]{1,0:T(8,128)S(1)}, "
            "bf16[64,4096]{1,0:T(8,128)}, u32[]) copy-start(%p0)"
        )
        # Async copy-start with different tiling: relayout, not a prefetch.
        relayout_async = (
            "  %copy-start.2 = (bf16[64,4096]{1,0:T(8,128)(2,1)}, "
            "bf16[64,4096]{1,0:T(8,128)}, u32[]) copy-start(%p0)"
        )
        # Synchronous copy with only one shape printed: needs `lines` to check
        # the operand's layout, and must not false-pass without it.
        src_same = "  %p0 = bf16[64,4096]{1,0:T(16,128)(2,1)} parameter(0)"
        src_diff = "  %p1 = bf16[64,4096]{1,0:T(8,128)(2,1)} parameter(1)"
        sync_prefetch = "  %copy.1 = bf16[64,4096]{1,0:T(16,128)(2,1)S(1)} copy(%p0)"
        sync_relayout = "  %copy.2 = bf16[64,4096]{1,0:T(16,128)(2,1)} copy(%p1)"
        lines = {"p0": src_same, "p1": src_diff}
        self.assertTrue(util.is_same_layout_copy(prefetch))
        self.assertFalse(util.is_same_layout_copy(relayout_async))
        self.assertFalse(util.is_same_layout_copy(sync_prefetch))
        self.assertTrue(util.is_same_layout_copy(sync_prefetch, lines))
        self.assertFalse(util.is_same_layout_copy(sync_relayout, lines))

    def test_nodes_between_isolates_residual_path(self):
        hlo = "\n".join(
            [
                "  %inputs_x = bf16[1024,2880]{1,0:T(16,128)(2,1)} parameter(0)",
                "  %attn = bf16[1024,2880]{1,0:T(16,128)(2,1)} parameter(1)",
                "  %copy.x0 = bf16[1024,2880]{1,0:T(8,128)(2,1)} copy(%inputs_x)",
                "  %fused_qkv.1 = (bf16[1024,2880]{1,0:T(16,128)(2,1)})"
                " custom-call(%copy.x0)",
                "  %gte.1 = bf16[1024,2880]{1,0:T(16,128)(2,1)}"
                " get-tuple-element(%fused_qkv.1), index=0",
                "  %copy.attn = bf16[1024,2880]{1,0:T(16,128)(2,1)S(1)} copy(%attn)",
                "  %add.res = bf16[1024,2880]{1,0:T(16,128)(2,1)}"
                " add(%gte.1, %copy.attn)",
                "  %mlp = bf16[1024,2880]{1,0:T(16,128)(2,1)} fusion(%add.res)",
                "  %copy.x1 = bf16[1024,2880]{1,0:T(8,128)(2,1)} copy(%mlp)",
                "  %copy.res = bf16[1024,2880]{1,0:T(8,128)(2,1)} copy(%add.res)",
                "  %fused_qkv.2 = (bf16[1024,2880]{1,0:T(16,128)(2,1)})"
                " custom-call(%copy.x1, %copy.res)",
            ]
        )
        lines, users = util.hlo_graph(hlo)
        between = util.nodes_between(lines, users, "fused_qkv.1", "copy.res")
        self.assertEqual(between, {"gte.1", "add.res", "copy.res"})
        self.assertFalse(util.is_same_layout_copy(lines["copy.res"], lines))


if __name__ == "__main__":
    absltest.main()
