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
from unittest.mock import MagicMock, patch

import jax.numpy as jnp
import pytest

from vllm_torchtpu.kernels.experimental.batched_rpa import configs, wrapper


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


@pytest.mark.parametrize(
    "scope", [configs.AttentionScope.CACHE_ONLY, configs.AttentionScope.NEW_TOKENS_ONLY]
)
def test_dcp_pass_tiles(scope):
    """Qwen3.8 TP32/DCP8 HND passes: the cache pass sees 16 gathered q heads, the
    new-token pass 2. Decode tiles run as one query chunk; new-token tiles stay
    small; a cache prefill that fits only minimum tiles for two sequences runs one."""
    heads = 16 if scope == configs.AttentionScope.CACHE_ONLY else 2
    model_cfg = configs.ModelConfigs(
        num_q_heads=heads, num_kv_heads=1, head_dim=256, mask_value=-1e9
    )
    serve_cfg = configs.ServingConfigs(
        num_seqs=16,
        page_size=128,
        total_q_tokens=2048,
        num_page_indices=16 * 260,
        dtype_q=jnp.bfloat16,
        dtype_kv=jnp.float8_e4m3fn,
        dtype_out=jnp.bfloat16,
        kv_layout=configs.KVLayout.SEQ_ALONG_LANE,
        decode_query_size=4,
        cp_group_size=8,
        attention_scope=scope,
        return_lse=True,
    )
    with patch(
        "jax.experimental.pallas.tpu.get_tpu_info",
        return_value=_create_mock_tpu_info(7, chip_version="v7x", mxu_column_size=256),
    ):
        decode, prefill = wrapper.calculate_block_sizes(
            model_cfg, serve_cfg, 64 * 1024 * 1024, decode_query_size=4
        )
    assert decode.bq_sz == decode.bq_c_sz == 4
    if scope == configs.AttentionScope.NEW_TOKENS_ONLY:
        assert decode.bkv_sz == 256
        assert prefill.bkv_sz == prefill.bq_sz == 512
        assert prefill.batch_size == 2
    else:
        assert decode.bkv_sz == 3072
        assert prefill.bkv_sz == prefill.bq_sz == 512
        assert prefill.batch_size == 1

        # The one-sequence prefill fallback is for the CACHE_ONLY pass only.
        full_cfg = dataclasses.replace(
            serve_cfg, attention_scope=configs.AttentionScope.FULL, cp_group_size=None
        )
        with patch(
            "jax.experimental.pallas.tpu.get_tpu_info",
            return_value=_create_mock_tpu_info(
                7, chip_version="v7x", mxu_column_size=256
            ),
        ):
            _, full_prefill = wrapper.calculate_block_sizes(
                model_cfg, full_cfg, 64 * 1024 * 1024, decode_query_size=4
            )
        assert full_prefill.batch_size == 2
        assert full_prefill.bkv_sz == 256


@pytest.mark.parametrize("tokens,bq_sz", [(64, 64), (100, 104), (128, 128), (512, 512)])
def test_dcp_cache_prefill_tile_capped_at_call_tokens(tokens, bq_sz):
    """The cache pass's prefill tile holds at most the call's tokens (rounded to
    sublanes); its KV tile and batch stay those of a large call."""
    model_cfg = configs.ModelConfigs(
        num_q_heads=16, num_kv_heads=1, head_dim=256, mask_value=-1e9
    )
    serve_cfg = configs.ServingConfigs(
        num_seqs=16,
        page_size=128,
        total_q_tokens=tokens,
        num_page_indices=16 * 260,
        dtype_q=jnp.bfloat16,
        dtype_kv=jnp.float8_e4m3fn,
        dtype_out=jnp.bfloat16,
        kv_layout=configs.KVLayout.SEQ_ALONG_LANE,
        decode_query_size=4,
        cp_group_size=8,
        attention_scope=configs.AttentionScope.CACHE_ONLY,
        return_lse=True,
    )
    with patch(
        "jax.experimental.pallas.tpu.get_tpu_info",
        return_value=_create_mock_tpu_info(7, chip_version="v7x", mxu_column_size=256),
    ):
        decode, prefill = wrapper.calculate_block_sizes(
            model_cfg, serve_cfg, 64 * 1024 * 1024, decode_query_size=4
        )
    assert decode == configs.BlockSizes(bq_sz=4, bq_c_sz=4, bkv_sz=3072, batch_size=8)
    assert (prefill.bq_sz, prefill.bkv_sz, prefill.batch_size) == (bq_sz, 512, 1)
    assert prefill.bq_c_sz <= prefill.bq_sz

    # Without the V mask a CACHE_ONLY call stitches, whose path depends on bq_sz.
    unmasked = dataclasses.replace(serve_cfg, mask_invalid_v=False)
    with patch(
        "jax.experimental.pallas.tpu.get_tpu_info",
        return_value=_create_mock_tpu_info(7, chip_version="v7x", mxu_column_size=256),
    ):
        _, unmasked_prefill = wrapper.calculate_block_sizes(
            model_cfg, unmasked, 64 * 1024 * 1024, decode_query_size=4
        )
    assert unmasked_prefill.bq_sz == 512


@pytest.mark.parametrize("scope", list(configs.AttentionScope))
def test_only_cache_only_scope_skips_new_kv(scope):
    """CACHE_ONLY calls get no new tokens (the wrapper passes zero per
    sequence), so their steps skip the new-token fetch and writeback, and the
    stitch and the KV window zero-init while the V mask zeroes the lanes past
    the cache; every other scope keeps them."""
    serve_cfg = configs.ServingConfigs(
        num_seqs=16,
        page_size=128,
        total_q_tokens=64,
        num_page_indices=16 * 256,
        dtype_q=jnp.bfloat16,
        dtype_kv=jnp.float8_e4m3fn,
        dtype_out=jnp.bfloat16,
        kv_layout=configs.KVLayout.SEQ_ALONG_LANE,
        decode_query_size=4,
        cp_group_size=8 if scope != configs.AttentionScope.FULL else None,
        attention_scope=scope,
    )
    cfgs = configs.RpaConfigs(
        block=configs.BlockSizes(bq_sz=4, bq_c_sz=4, bkv_sz=3072, batch_size=8),
        model=configs.ModelConfigs(
            num_q_heads=16, num_kv_heads=1, head_dim=256, mask_value=-1e9
        ),
        serve=serve_cfg,
        mode=configs.RpaCase.DECODE,
        vmem_limit_bytes=64 * 1024 * 1024,
    )
    cache_only = scope == configs.AttentionScope.CACHE_ONLY
    assert cfgs.reads_new_kv == (not cache_only)
    assert cfgs.stitches_new_kv == (not cache_only)
    assert cfgs.zeroes_kv_window == (not cache_only)
    unmasked = dataclasses.replace(
        cfgs, serve=dataclasses.replace(serve_cfg, mask_invalid_v=False)
    )
    assert unmasked.stitches_new_kv
    assert unmasked.zeroes_kv_window


def _dcp_cache_cfgs(mode=configs.RpaCase.DECODE, bkv_sz=3072, **serve_kw):
    serve_cfg = configs.ServingConfigs(
        num_seqs=16,
        page_size=128,
        total_q_tokens=128,
        num_page_indices=16 * 256,
        dtype_q=jnp.bfloat16,
        dtype_kv=jnp.float8_e4m3fn,
        dtype_out=jnp.bfloat16,
        kv_layout=configs.KVLayout.SEQ_ALONG_LANE,
        decode_query_size=4,
        cp_group_size=8,
        attention_scope=configs.AttentionScope.CACHE_ONLY,
        **serve_kw,
    )
    return configs.RpaConfigs(
        block=configs.BlockSizes(bq_sz=4, bq_c_sz=4, bkv_sz=bkv_sz, batch_size=8),
        model=configs.ModelConfigs(
            num_q_heads=16, num_kv_heads=1, head_dim=256, mask_value=-1e9
        ),
        serve=serve_cfg,
        mode=mode,
        vmem_limit_bytes=64 * 1024 * 1024,
    )


@pytest.mark.parametrize(
    "bkv_sz,run,dmas", [(3072, 1, 24), (3072, 5, 6), (2560, 5, 4), (3200, 5, 5)]
)
def test_kv_page_run_dmas_and_window(bkv_sz, run, dmas):
    """A CP CACHE_ONLY decode fetches one DMA per run of pages its 24-page
    window meets (a window starting mid-run meets one more), into a page-major
    window; runs of 1 keep today's per-page DMAs and lane-major window."""
    with patch(
        "jax.experimental.pallas.tpu.get_tpu_info",
        return_value=_create_mock_tpu_info(7, chip_version="v7x"),
    ):
        cfgs = _dcp_cache_cfgs(bkv_sz=bkv_sz, kv_page_run=run)
        assert cfgs.kv_page_run == run
        assert cfgs.kv_cache_dmas == dmas
        if run == 1:
            assert cfgs.kv_vmem_shape == (8, 2, 64, 4, bkv_sz + 256)
        else:
            assert cfgs.kv_vmem_shape == (8, bkv_sz // 128, 2, 64, 4, 128)
        # MIXED keeps per-page DMAs whatever the table promises.
        mixed = dataclasses.replace(cfgs, mode=configs.RpaCase.MIXED)
        assert mixed.kv_page_run == 1
        assert mixed.kv_cache_dmas == mixed.bkv_p_cache


@pytest.mark.parametrize(
    "serve_kw",
    [
        {"attention_scope": configs.AttentionScope.NEW_TOKENS_ONLY},
        {"mask_invalid_v": False},
        {"kv_layout": configs.KVLayout.HEAD_ALONG_SUBLANE, "page_size": 128},
    ],
)
def test_kv_page_run_refused_outside_cp_cache_only_lane_layout(serve_kw):
    """Runs fetch whole pages, so only a masked CP CACHE_ONLY SEQ_ALONG_LANE
    call takes them."""
    cfgs = _dcp_cache_cfgs(kv_page_run=5)
    cfgs = dataclasses.replace(cfgs, serve=dataclasses.replace(cfgs.serve, **serve_kw))
    with (
        patch(
            "jax.experimental.pallas.tpu.get_tpu_info",
            return_value=_create_mock_tpu_info(7, chip_version="v7x"),
        ),
        pytest.raises(NotImplementedError, match="kv_page_run > 1"),
    ):
        kv_cache_page = (
            (2, 64, 4, 128)
            if cfgs.serve.kv_layout == configs.KVLayout.SEQ_ALONG_LANE
            else (128, 1, 4, 256)
        )
        cfgs.validate_inputs(
            jnp.zeros((128, 16, 256), jnp.bfloat16),
            jnp.zeros((128, 1, 256), jnp.float8_e4m3fn),
            jnp.zeros((128, 1, 256), jnp.float8_e4m3fn),
            jnp.zeros((64, *kv_cache_page), jnp.float8_e4m3fn),
            jnp.zeros((16,), jnp.int32),
            jnp.zeros((16 * 256,), jnp.int32),
            jnp.zeros((17,), jnp.int32),
            jnp.zeros((3,), jnp.int32),
        )


@pytest.mark.parametrize(
    "min_batch_size,widths,splits",
    [(1, (8, 4, 2, 1), True), (2, (8, 4, 2), True), (4, (8, 4), False)],
)
def test_decode_widths_and_last_step_split(min_batch_size, widths, splits):
    """A decode step computes batch_size halved down to min_batch_size lanes;
    the schedule splits a last step only when a quarter-width step exists.
    MIXED computes its one lane and never splits."""
    with patch(
        "jax.experimental.pallas.tpu.get_tpu_info",
        return_value=_create_mock_tpu_info(7, chip_version="v7x"),
    ):
        cfgs = _dcp_cache_cfgs(bkv_sz=3072, kv_page_run=5)
        cfgs = dataclasses.replace(
            cfgs,
            block=dataclasses.replace(cfgs.block, min_batch_size=min_batch_size),
        )
        assert cfgs.decode_widths == widths
        assert cfgs.splits_last_step == splits
        mixed = dataclasses.replace(cfgs, mode=configs.RpaCase.MIXED)
        assert not mixed.splits_last_step


@pytest.mark.parametrize("min_batch_size", [0, -1])
def test_min_batch_size_bounds(min_batch_size):
    with pytest.raises(ValueError, match="min_batch_size"):
        configs.BlockSizes(
            bq_sz=4, bq_c_sz=4, bkv_sz=3072, batch_size=8, min_batch_size=min_batch_size
        )


def test_min_batch_size_past_batch_size_keeps_one_width():
    """A shared min_batch_size past a mixed tile's one lane leaves it whole."""
    with patch(
        "jax.experimental.pallas.tpu.get_tpu_info",
        return_value=_create_mock_tpu_info(7, chip_version="v7x"),
    ):
        cfgs = _dcp_cache_cfgs(mode=configs.RpaCase.MIXED, bkv_sz=512, kv_page_run=5)
        cfgs = dataclasses.replace(
            cfgs,
            block=configs.BlockSizes(
                bq_sz=64, bq_c_sz=64, bkv_sz=512, batch_size=1, min_batch_size=2
            ),
        )
        assert cfgs.decode_widths == (1,)
        assert not cfgs.splits_last_step
