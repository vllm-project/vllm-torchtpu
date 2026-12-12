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
"""Tests for batched RPA config and block size calculations across TPU generations."""

import dataclasses
from types import SimpleNamespace
from typing import cast
from unittest.mock import MagicMock, patch

import jax.numpy as jnp
import pytest

from vllm_torchtpu import envs
from vllm_torchtpu.compilation import tpu_compiler
from vllm_torchtpu.kernels.experimental.batched_rpa import configs, schedule, wrapper


def _create_mock_tpu_info(
    generation: int,
    chip_version: str = "v8i",
    num_lanes: int = 128,
    num_sublanes: int = 8,
    mxu_column_size: int = 128,
    vmem_capacity_bytes: int = 64 * 1024 * 1024,
    fp8_ops_per_second: int = 2,
    bf16_ops_per_second: int = 1,
):
    mock = MagicMock()
    mock.generation = generation
    mock.chip_version = chip_version
    mock.num_lanes = num_lanes
    mock.num_sublanes = num_sublanes
    mock.mxu_column_size = mxu_column_size
    mock.vmem_capacity_bytes = vmem_capacity_bytes
    mock.fp8_ops_per_second = fp8_ops_per_second
    mock.bf16_ops_per_second = bf16_ops_per_second
    return mock


@pytest.mark.parametrize(
    "generation,chip_version,is_8bit,expected_bq_c_min",
    [
        (8, "v8i", True, 1),
        (8, "v8i", False, 1),
        (8, "v8t", True, 1),
        (8, "v8t", False, 1),
        (7, "v7x", True, 1),
        (7, "v7x", False, 1),
        (5, "v5p", False, 1),
    ],
)
def test_calculate_block_sizes_generation(
    generation, chip_version, is_8bit, expected_bq_c_min
):
    dtype = jnp.float8_e4m3fn if is_8bit else jnp.bfloat16
    model_cfg = configs.ModelConfigs(
        num_q_heads=32,
        num_kv_heads=8,
        head_dim=128,
        mask_value=-1e9,
    )
    serve_cfg = configs.ServingConfigs(
        num_seqs=8,
        page_size=16,
        total_q_tokens=8,
        num_page_indices=128,
        dtype_q=dtype,
        dtype_kv=dtype,
        dtype_out=jnp.bfloat16,
    )
    vmem_limit = 64 * 1024 * 1024
    with patch(
        "jax.experimental.pallas.tpu.get_tpu_info",
        return_value=_create_mock_tpu_info(generation, chip_version=chip_version),
    ):
        decode_blocks, prefill_blocks = wrapper.calculate_block_sizes(
            model_cfg, serve_cfg, vmem_limit
        )
        assert decode_blocks.bq_sz >= decode_blocks.bq_c_sz >= expected_bq_c_min
        assert prefill_blocks.bq_sz >= prefill_blocks.bq_c_sz >= expected_bq_c_min


@pytest.mark.parametrize("scale", ["dynamic_k_scale", "dynamic_v_scale"])
def test_prepared_inputs_rejects_dynamic_scales(scale):
    """Dynamic KV scales are applied by prepare_inputs, not alongside it."""
    q = jnp.zeros((8, 2, 128), jnp.bfloat16)
    kv = jnp.zeros((8, 1, 128), jnp.float8_e4m3fn)
    tpu_info = _create_mock_tpu_info(7, chip_version="v7x")
    tpu_info.num_sublanes = 8
    with patch("jax.experimental.pallas.tpu.get_tpu_info", return_value=tpu_info):
        prepared = wrapper.prepare_inputs(q, kv, kv, q.dtype, kv.dtype)
        cache = jnp.zeros(
            wrapper.get_kv_cache_shape(1, 128, 1, 128, kv.dtype), kv.dtype
        )
        with pytest.raises(ValueError, match=scale):
            wrapper.ragged_paged_attention(
                q,
                kv,
                kv,
                cache,
                jnp.array([8], jnp.int32),
                jnp.array([0], jnp.int32),
                jnp.array([0, 8], jnp.int32),
                jnp.array([0, 0, 1], jnp.int32),
                prepared_inputs=prepared,
                **{scale: jnp.ones((8, 1), jnp.float32)},
            )


def test_swa_decode_bkv_capped_at_half_window_prefill_uncapped():
    """Decode SWA caps bkv_sz at half the sliding window; prefill stays unchanged."""
    swa_cfg = configs.ModelConfigs(
        num_q_heads=16,
        num_kv_heads=1,
        head_dim=256,
        mask_value=-1e9,
        sliding_window=1024,
    )
    full_cfg = configs.ModelConfigs(
        num_q_heads=16,
        num_kv_heads=1,
        head_dim=256,
        mask_value=-1e9,
        sliding_window=None,
    )
    serve_cfg = configs.ServingConfigs(
        num_seqs=8,
        page_size=128,
        total_q_tokens=2048,
        num_page_indices=64 * 8,
        dtype_q=jnp.bfloat16,
        dtype_kv=jnp.float8_e4m3fn,
        dtype_out=jnp.bfloat16,
    )
    vmem_limit = 64 * 1024 * 1024
    with patch(
        "jax.experimental.pallas.tpu.get_tpu_info",
        return_value=_create_mock_tpu_info(7, chip_version="v7x", mxu_column_size=256),
    ):
        swa_dec, swa_pre = wrapper.calculate_block_sizes(swa_cfg, serve_cfg, vmem_limit)
        full_dec, full_pre = wrapper.calculate_block_sizes(
            full_cfg, serve_cfg, vmem_limit
        )
        # Window sizes without A/B data keep the VMEM-driven decode tile.
        other_w_dec, _ = wrapper.calculate_block_sizes(
            dataclasses.replace(swa_cfg, sliding_window=128), serve_cfg, vmem_limit
        )
    assert full_dec.bkv_sz > 512
    assert swa_dec.bkv_sz == 512
    assert swa_pre == full_pre
    assert other_w_dec == full_dec

    with patch(
        "jax.experimental.pallas.tpu.get_tpu_info",
        return_value=_create_mock_tpu_info(6, chip_version="v6e", mxu_column_size=256),
    ):
        v6e_swa_dec, _ = wrapper.calculate_block_sizes(swa_cfg, serve_cfg, vmem_limit)
        v6e_full_dec, _ = wrapper.calculate_block_sizes(full_cfg, serve_cfg, vmem_limit)
    assert v6e_swa_dec == v6e_full_dec


def test_head_along_sublane_large_page_size_aligns_bkv_default():
    """When page_size > mxu_column_size, bkv_default aligns up to page_size."""
    model_cfg = configs.ModelConfigs(
        num_q_heads=8,
        num_kv_heads=2,
        head_dim=256,
        mask_value=-1e9,
    )
    serve_cfg = configs.ServingConfigs(
        num_seqs=8,
        page_size=256,
        total_q_tokens=512,
        num_page_indices=32 * 8,
        dtype_q=jnp.bfloat16,
        dtype_kv=jnp.float8_e4m3fn,
        dtype_out=jnp.bfloat16,
    )
    vmem_limit = 16 * 1024 * 1024
    with patch(
        "jax.experimental.pallas.tpu.get_tpu_info",
        return_value=_create_mock_tpu_info(6, chip_version="v6e", mxu_column_size=128),
    ):
        decode_blocks, prefill_blocks = wrapper.calculate_block_sizes(
            model_cfg, serve_cfg, vmem_limit
        )
    assert decode_blocks.bkv_sz % 256 == 0 and decode_blocks.bkv_sz >= 256
    assert prefill_blocks.bkv_sz % 256 == 0 and prefill_blocks.bkv_sz >= 256


@pytest.mark.parametrize(
    "kv_layout",
    [configs.KVLayout.HEAD_ALONG_SUBLANE, configs.KVLayout.SEQ_ALONG_LANE],
)
def test_rpa_configs_rejects_unaligned_bkv_sz_both_layouts(kv_layout):
    """RpaConfigs rejects caller-supplied bkv_sz not divisible by page_size."""
    model_cfg = configs.ModelConfigs(
        num_q_heads=8,
        num_kv_heads=2,
        head_dim=128,
        mask_value=-1e9,
    )
    serve_cfg = configs.ServingConfigs(
        num_seqs=4,
        page_size=128,
        total_q_tokens=4,
        num_page_indices=32,
        dtype_q=jnp.bfloat16,
        dtype_kv=jnp.bfloat16,
        dtype_out=jnp.bfloat16,
        kv_layout=kv_layout,
    )
    unaligned_block = configs.BlockSizes(bq_sz=1, bq_c_sz=1, bkv_sz=320, batch_size=4)
    cfgs = configs.RpaConfigs(
        block=unaligned_block,
        model=model_cfg,
        serve=serve_cfg,
        mode=configs.RpaCase.DECODE,
        vmem_limit_bytes=64 * 1024 * 1024,
    )
    q = jnp.zeros((4, 8, 128), dtype=jnp.bfloat16)
    kv = jnp.zeros((4, 2, 128), dtype=jnp.bfloat16)
    with patch(
        "jax.experimental.pallas.tpu.get_tpu_info",
        return_value=_create_mock_tpu_info(7, chip_version="v7x", mxu_column_size=256),
    ):
        kv_cache_shape = wrapper.get_kv_cache_shape(
            8, 128, 2, 128, jnp.bfloat16, kv_layout=kv_layout
        )
        kv_cache = jnp.zeros(kv_cache_shape, dtype=jnp.bfloat16)
        with pytest.raises(NotImplementedError, match="aligned to page_size"):
            cfgs.validate_inputs(
                q,
                kv,
                kv,
                kv_cache,
                jnp.ones((4,), dtype=jnp.int32),
                jnp.arange(32, dtype=jnp.int32),
                jnp.arange(5, dtype=jnp.int32),
                jnp.array([4, 4, 4], dtype=jnp.int32),
            )


def test_ergo_batched_rpa_tuned_flag_default_off_and_compile_hashed(monkeypatch):
    """VLLM_TPU_ERGO_BATCHED_RPA_TUNED defaults off and enters compile factors."""
    assert envs.VLLM_TPU_ERGO_BATCHED_RPA_TUNED is False
    monkeypatch.setenv("VLLM_TPU_ERGO_BATCHED_RPA_TUNED", "0")
    factors_off = tpu_compiler._tpu_compile_env_factors()
    monkeypatch.setenv("VLLM_TPU_ERGO_BATCHED_RPA_TUNED", "1")
    factors_on = tpu_compiler._tpu_compile_env_factors()
    assert (
        "VLLM_TPU_ERGO_BATCHED_RPA_TUNED" not in tpu_compiler._TPU_COMPILE_ENV_IGNORED
    )
    assert factors_off["VLLM_TPU_ERGO_BATCHED_RPA_TUNED"] is False
    assert factors_on["VLLM_TPU_ERGO_BATCHED_RPA_TUNED"] is True
    assert factors_off != factors_on


def test_ergo_batched_rpa_tuned_block_sizes():
    """Verify VLLM_TPU_ERGO_BATCHED_RPA_TUNED across SWA-512, Global, and DSpark."""
    vmem_limit = 64 * 1024 * 1024
    v7x = _create_mock_tpu_info(
        7, chip_version="v7x", mxu_column_size=256, vmem_capacity_bytes=vmem_limit
    )

    def _serve(
        *,
        dtype_kv=jnp.float8_e4m3fn,
        pages_per_seq: int = 80,
        total_q_tokens: int = 2048,
        kv_layout: configs.KVLayout = configs.KVLayout.SEQ_ALONG_LANE,
    ):
        return configs.ServingConfigs(
            num_seqs=256,
            page_size=128,
            total_q_tokens=total_q_tokens,
            num_page_indices=256 * pages_per_seq,
            dtype_q=jnp.dtype(jnp.bfloat16),
            dtype_kv=jnp.dtype(dtype_kv),
            dtype_out=jnp.dtype(jnp.bfloat16),
            kv_layout=kv_layout,
        )

    swa_cfg = configs.ModelConfigs(
        num_q_heads=8, num_kv_heads=1, head_dim=128, mask_value=-1e9, sliding_window=512
    )
    gl_cfg = configs.ModelConfigs(
        num_q_heads=8,
        num_kv_heads=1,
        head_dim=128,
        mask_value=-1e9,
        sliding_window=None,
    )
    dspark_cfg = dataclasses.replace(gl_cfg, sliding_window=32768)

    with patch("jax.experimental.pallas.tpu.get_tpu_info", return_value=v7x):
        # Flag OFF preserves baseline defaults on Ergo SWA-512 and Global.
        with patch.object(envs, "VLLM_TPU_ERGO_BATCHED_RPA_TUNED", False):
            off_swa_dec, off_swa_pre = wrapper.calculate_block_sizes(
                swa_cfg, _serve(), vmem_limit
            )
            off_gl_dec, off_gl_pre = wrapper.calculate_block_sizes(
                gl_cfg, _serve(), vmem_limit
            )
        assert off_swa_dec == configs.BlockSizes(1, 1, 4096, 8)
        assert off_swa_pre == configs.BlockSizes(768, 32, 768, 2)
        assert off_gl_dec == configs.BlockSizes(1, 1, 4096, 8)
        assert off_gl_pre == configs.BlockSizes(768, 32, 768, 2)

        # Flag ON caps SWA-512 decode at bkv=512 and tightens prefill to batch_size=1.
        with patch.object(envs, "VLLM_TPU_ERGO_BATCHED_RPA_TUNED", True):
            swa_dec_k0, swa_pre = wrapper.calculate_block_sizes(
                swa_cfg, _serve(), vmem_limit, decode_query_size=1
            )
            swa_dec_k7, _ = wrapper.calculate_block_sizes(
                swa_cfg, _serve(), vmem_limit, decode_query_size=8
            )
            gl_dec_k0, gl_pre = wrapper.calculate_block_sizes(
                gl_cfg, _serve(), vmem_limit, decode_query_size=1
            )
            gl_dec_k7, _ = wrapper.calculate_block_sizes(
                gl_cfg, _serve(), vmem_limit, decode_query_size=8
            )
            ver256_dec, ver256_pre = wrapper.calculate_block_sizes(
                swa_cfg, _serve(total_q_tokens=256), vmem_limit, decode_query_size=8
            )
            short_dec, short_pre = wrapper.calculate_block_sizes(
                swa_cfg, _serve(pages_per_seq=2), vmem_limit
            )
            dsp_dec, dsp_pre = wrapper.calculate_block_sizes(
                dspark_cfg,
                _serve(dtype_kv=jnp.bfloat16),
                vmem_limit,
                decode_query_size=8,
            )
            # Ineligible head_dim=256 remains untouched even when flag is ON.
            non_ergo_cfg = dataclasses.replace(
                swa_cfg, head_dim=256, sliding_window=1024
            )
            ne_dec, ne_pre = wrapper.calculate_block_sizes(
                non_ergo_cfg, _serve(), vmem_limit
            )
        with patch.object(envs, "VLLM_TPU_ERGO_BATCHED_RPA_TUNED", False):
            ne_off_dec, ne_off_pre = wrapper.calculate_block_sizes(
                non_ergo_cfg, _serve(), vmem_limit
            )

    assert swa_dec_k0 == configs.BlockSizes(1, 1, 512, 8)
    assert swa_dec_k7 == configs.BlockSizes(8, 8, 512, 8)
    assert swa_pre == configs.BlockSizes(512, 128, 512, 1)
    assert gl_dec_k0 == configs.BlockSizes(1, 1, 4096, 8)
    assert gl_dec_k7 == configs.BlockSizes(8, 2, 4096, 8)
    assert gl_pre == configs.BlockSizes(512, 64, 1024, 1)
    assert ver256_dec == configs.BlockSizes(8, 8, 512, 8)
    assert ver256_pre.bq_sz == 256 and ver256_pre.batch_size == 1
    assert short_dec.bkv_sz == 256
    assert short_pre.bkv_sz == 256 and short_pre.batch_size == 1
    assert dsp_dec == configs.BlockSizes(8, 8, 1024, 8)
    assert dsp_pre == configs.BlockSizes(512, 128, 512, 1)
    assert (ne_dec, ne_pre) == (ne_off_dec, ne_off_pre)

    # Non-v7x generation remains untouched.
    v6e = _create_mock_tpu_info(
        6, chip_version="v6e", mxu_column_size=256, vmem_capacity_bytes=vmem_limit
    )
    with patch("jax.experimental.pallas.tpu.get_tpu_info", return_value=v6e):
        with patch.object(envs, "VLLM_TPU_ERGO_BATCHED_RPA_TUNED", True):
            v6e_on = wrapper.calculate_block_sizes(swa_cfg, _serve(), vmem_limit)
        with patch.object(envs, "VLLM_TPU_ERGO_BATCHED_RPA_TUNED", False):
            v6e_off = wrapper.calculate_block_sizes(swa_cfg, _serve(), vmem_limit)
    assert v6e_on == v6e_off


@pytest.mark.parametrize(
    "env_name",
    [
        "TPU_BATCHED_RPA_SKIP_EMPTY_INIT",
        "TPU_BATCHED_RPA_TRIM_SCHEDULE_FLUSH",
    ],
)
def test_batched_rpa_wave19_flags_default_off_and_compile_hashed(monkeypatch, env_name):
    """K-RPAM and R-8 flags default off and enter TPU compile cache factors."""
    assert getattr(envs, env_name) is False
    assert env_name not in tpu_compiler._TPU_COMPILE_ENV_IGNORED
    monkeypatch.setenv(env_name, "0")
    factors_off = tpu_compiler._tpu_compile_env_factors()
    monkeypatch.setenv(env_name, "1")
    factors_on = tpu_compiler._tpu_compile_env_factors()
    assert factors_off[env_name] is False
    assert factors_on[env_name] is True
    assert factors_off != factors_on


def test_ergo_batched_rpa_tuned_page_size_512():
    """VLLM_TPU_ERGO_BATCHED_RPA_TUNED applies on page_size=512 (AgentX HND)."""
    vmem_limit = 64 * 1024 * 1024
    v7x = _create_mock_tpu_info(
        7, chip_version="v7x", mxu_column_size=256, vmem_capacity_bytes=vmem_limit
    )

    def _serve(
        *,
        page_size: int = 512,
        dtype_kv=jnp.float8_e4m3fn,
        pages_per_seq: int = 20,
    ):
        return configs.ServingConfigs(
            num_seqs=256,
            page_size=page_size,
            total_q_tokens=2048,
            num_page_indices=256 * pages_per_seq,
            dtype_q=jnp.dtype(jnp.bfloat16),
            dtype_kv=jnp.dtype(dtype_kv),
            dtype_out=jnp.dtype(jnp.bfloat16),
            kv_layout=configs.KVLayout.HEAD_ALONG_SUBLANE,
        )

    swa_cfg = configs.ModelConfigs(
        num_q_heads=8, num_kv_heads=1, head_dim=128, mask_value=-1e9, sliding_window=512
    )
    gl_cfg = configs.ModelConfigs(
        num_q_heads=8,
        num_kv_heads=1,
        head_dim=128,
        mask_value=-1e9,
        sliding_window=None,
    )
    dspark_cfg = dataclasses.replace(gl_cfg, sliding_window=32768)

    with patch("jax.experimental.pallas.tpu.get_tpu_info", return_value=v7x):
        with patch.object(envs, "VLLM_TPU_ERGO_BATCHED_RPA_TUNED", True):
            swa_dec_k0, swa_pre = wrapper.calculate_block_sizes(
                swa_cfg, _serve(), vmem_limit, decode_query_size=1
            )
            swa_dec_k7, _ = wrapper.calculate_block_sizes(
                swa_cfg, _serve(), vmem_limit, decode_query_size=8
            )
            gl_dec_k0, gl_pre = wrapper.calculate_block_sizes(
                gl_cfg, _serve(), vmem_limit, decode_query_size=1
            )
            dsp_dec, dsp_pre = wrapper.calculate_block_sizes(
                dspark_cfg,
                _serve(dtype_kv=jnp.bfloat16),
                vmem_limit,
                decode_query_size=8,
            )
            short_dec, short_pre = wrapper.calculate_block_sizes(
                swa_cfg, _serve(pages_per_seq=1), vmem_limit, decode_query_size=8
            )
            ps256_on = wrapper.calculate_block_sizes(
                swa_cfg, _serve(page_size=256), vmem_limit
            )
        with patch.object(envs, "VLLM_TPU_ERGO_BATCHED_RPA_TUNED", False):
            ps256_off = wrapper.calculate_block_sizes(
                swa_cfg, _serve(page_size=256), vmem_limit
            )

    assert swa_dec_k0 == configs.BlockSizes(1, 1, 512, 8)
    assert swa_dec_k7 == configs.BlockSizes(8, 8, 512, 8)
    assert swa_pre == configs.BlockSizes(512, 128, 512, 1)
    assert gl_dec_k0 == configs.BlockSizes(1, 1, 3584, 8)
    assert gl_pre == configs.BlockSizes(512, 64, 1024, 1)
    assert dsp_dec == configs.BlockSizes(8, 8, 1024, 8)
    assert dsp_pre == configs.BlockSizes(512, 128, 512, 1)
    assert short_dec.bkv_sz == 512 and short_pre.bkv_sz == 512
    assert ps256_on == ps256_off


def test_flush_to_hbm_trim_schedule_flush():
    """R-8 trims schedule DMA write_steps to populated aligned steps (>= 1)."""
    cfgs = cast(configs.RpaConfigs, SimpleNamespace(batch_size=8, max_steps_ub=256))
    with (
        patch.object(schedule, "_compute_waits"),
        patch.object(schedule, "_write_schedule_to_hbm") as mock_write,
        patch.object(schedule.pl, "loop", side_effect=lambda *a: (lambda fn: fn)),
    ):
        with patch.object(envs, "TPU_BATCHED_RPA_TRIM_SCHEDULE_FLUSH", False):
            schedule.flush_to_hbm(
                jnp.int32(10),
                MagicMock(),
                MagicMock(),
                jnp.int32(0),
                MagicMock(),
                cfgs=cfgs,
            )
        assert mock_write.call_args.args[3] == 256

        with patch.object(envs, "TPU_BATCHED_RPA_TRIM_SCHEDULE_FLUSH", True):
            schedule.flush_to_hbm(
                jnp.int32(10),
                MagicMock(),
                MagicMock(),
                jnp.int32(0),
                MagicMock(),
                cfgs=cfgs,
            )
            assert int(mock_write.call_args.args[3]) == 2
            schedule.flush_to_hbm(
                jnp.int32(0),
                MagicMock(),
                MagicMock(),
                jnp.int32(0),
                MagicMock(),
                cfgs=cfgs,
            )
            assert int(mock_write.call_args.args[3]) == 1
            schedule.flush_to_hbm(
                jnp.int32(256 * 8),
                MagicMock(),
                MagicMock(),
                jnp.int32(0),
                MagicMock(),
                cfgs=cfgs,
            )
            assert int(mock_write.call_args.args[3]) == 256


@pytest.mark.parametrize(
    "env_name",
    [
        "TPU_BATCHED_RPA_SWA_DECODE_BKV_SZ",
        "TPU_BATCHED_RPA_SWA_DECODE_BATCH_SIZE",
        "TPU_BATCHED_RPA_DECODE_BKV_SZ",
        "TPU_BATCHED_RPA_DECODE_BATCH_SIZE",
    ],
)
def test_batched_rpa_decode_tile_knobs_default_and_compile_hashed(
    monkeypatch, env_name
):
    """R-7 SWA and global decode tile knobs default 0, reject <0, and compile-hash."""
    assert getattr(envs, env_name) == 0
    assert env_name not in tpu_compiler._TPU_COMPILE_ENV_IGNORED
    monkeypatch.setenv(env_name, "0")
    factors_off = tpu_compiler._tpu_compile_env_factors()
    monkeypatch.setenv(env_name, "16")
    factors_on = tpu_compiler._tpu_compile_env_factors()
    assert factors_off[env_name] == 0
    assert factors_on[env_name] == 16
    assert factors_off != factors_on
    monkeypatch.setenv(env_name, "-1")
    with pytest.raises(ValueError, match="must be >= 0"):
        getattr(envs, env_name)


def test_batched_rpa_swa_and_global_decode_tile_overrides():
    """Verify R-7 SWA and global decode tile knobs isolate cleanly on Ergo v7x."""
    vmem_limit = 64 * 1024 * 1024
    v7x = _create_mock_tpu_info(
        7, chip_version="v7x", mxu_column_size=256, vmem_capacity_bytes=vmem_limit
    )
    serve = configs.ServingConfigs(
        num_seqs=512,
        page_size=128,
        total_q_tokens=512,
        num_page_indices=512 * 80,
        dtype_q=jnp.dtype(jnp.bfloat16),
        dtype_kv=jnp.dtype(jnp.float8_e4m3fn),
        dtype_out=jnp.dtype(jnp.bfloat16),
        kv_layout=configs.KVLayout.SEQ_ALONG_LANE,
    )
    serve_bf16 = dataclasses.replace(serve, dtype_kv=jnp.dtype(jnp.bfloat16))
    swa_cfg = configs.ModelConfigs(
        num_q_heads=8, num_kv_heads=1, head_dim=128, mask_value=-1e9, sliding_window=512
    )
    gl_cfg = configs.ModelConfigs(
        num_q_heads=8,
        num_kv_heads=1,
        head_dim=128,
        mask_value=-1e9,
        sliding_window=None,
    )
    dspark_cfg = dataclasses.replace(gl_cfg, sliding_window=32768)

    with (
        patch("jax.experimental.pallas.tpu.get_tpu_info", return_value=v7x),
        patch.object(envs, "VLLM_TPU_ERGO_BATCHED_RPA_TUNED", True),
    ):
        base_swa = wrapper.calculate_block_sizes(swa_cfg, serve, vmem_limit)
        base_gl = wrapper.calculate_block_sizes(gl_cfg, serve, vmem_limit)
        base_dsp = wrapper.calculate_block_sizes(
            dspark_cfg, serve_bf16, vmem_limit, decode_query_size=8
        )
        base_gl_bf16 = wrapper.calculate_block_sizes(
            gl_cfg, serve_bf16, vmem_limit, decode_query_size=8
        )

        # SWA knobs override SWA-512 only (K=0 and K=7); prefill/GL/DSpark untouched.
        with (
            patch.object(envs, "TPU_BATCHED_RPA_SWA_DECODE_BATCH_SIZE", 16),
            patch.object(envs, "TPU_BATCHED_RPA_SWA_DECODE_BKV_SZ", 600),
        ):
            swa_16_1024_dec, swa_16_1024_pre = wrapper.calculate_block_sizes(
                swa_cfg, serve, vmem_limit, decode_query_size=1
            )
            swa_16_k7_dec, _ = wrapper.calculate_block_sizes(
                swa_cfg, serve, vmem_limit, decode_query_size=8
            )
            gl_under_swa = wrapper.calculate_block_sizes(gl_cfg, serve, vmem_limit)
            dsp_under_swa = wrapper.calculate_block_sizes(
                dspark_cfg, serve_bf16, vmem_limit, decode_query_size=8
            )

        with patch.object(envs, "TPU_BATCHED_RPA_SWA_DECODE_BATCH_SIZE", 32):
            swa_32_dec, _ = wrapper.calculate_block_sizes(swa_cfg, serve, vmem_limit)

        # Global knobs override sliding_window=None FP8 only.
        with (
            patch.object(envs, "TPU_BATCHED_RPA_DECODE_BATCH_SIZE", 16),
            patch.object(envs, "TPU_BATCHED_RPA_DECODE_BKV_SZ", 2048),
        ):
            gl_16_2048_dec, gl_16_2048_pre = wrapper.calculate_block_sizes(
                gl_cfg, serve, vmem_limit
            )
            swa_under_gl = wrapper.calculate_block_sizes(swa_cfg, serve, vmem_limit)
            dsp_under_gl = wrapper.calculate_block_sizes(
                dspark_cfg, serve_bf16, vmem_limit, decode_query_size=8
            )
            gl_bf16_under_gl = wrapper.calculate_block_sizes(
                gl_cfg, serve_bf16, vmem_limit, decode_query_size=8
            )

        with (
            patch.object(envs, "TPU_BATCHED_RPA_DECODE_BATCH_SIZE", 4),
            patch.object(envs, "TPU_BATCHED_RPA_DECODE_BKV_SZ", 8192),
        ):
            gl_4_8192_dec, _ = wrapper.calculate_block_sizes(gl_cfg, serve, vmem_limit)

    assert swa_16_1024_dec == configs.BlockSizes(1, 1, 768, 16)
    assert swa_16_k7_dec == configs.BlockSizes(8, 4, 768, 16)
    assert swa_16_1024_pre == base_swa[1]
    assert swa_32_dec == configs.BlockSizes(1, 1, 512, 32)
    assert gl_under_swa == base_gl
    assert dsp_under_swa == base_dsp

    assert gl_16_2048_dec == configs.BlockSizes(1, 1, 2048, 16)
    assert gl_16_2048_pre == base_gl[1]
    assert gl_4_8192_dec == configs.BlockSizes(1, 1, 8192, 4)
    assert swa_under_gl == base_swa
    assert dsp_under_gl == base_dsp
    assert gl_bf16_under_gl == base_gl_bf16
