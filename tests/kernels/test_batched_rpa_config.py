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
import itertools
import math
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tests.kernels.experimental.batched_rpa.batched_rpa_test_utils import (
    _TPU_7X_INFO,
    trace_ragged_paged_attention,
)
from vllm_torchtpu.kernels.experimental.batched_rpa import (
    configs,
    kernel,
    schedule,
    utils,
    wrapper,
)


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


# The caches the attention layer allocates for this kernel: bf16, and fp8 for
# --kv-cache-dtype fp8 / fp8_e4m3 (e4m3) and fp8_e5m2.
_CACHE_DTYPES = [jnp.bfloat16, jnp.float8_e4m3fn, jnp.float8_e5m2]


def _dtype_id(dtype) -> str:
    return jnp.dtype(dtype).name


@pytest.fixture
def kernel_calls():
    """Counts the wrapper's kernel calls."""
    with patch.object(kernel, "rpa_kernel", wraps=kernel.rpa_kernel) as calls:
        yield calls


@pytest.mark.parametrize("dtype", _CACHE_DTYPES, ids=_dtype_id)
@pytest.mark.parametrize("kv_layout", list(configs.KVLayout))
def test_kv_in_the_cache_dtype_traces(kv_layout, dtype, kernel_calls):
    trace_ragged_paged_attention(dtype, dtype, dtype, kv_layout)
    assert kernel_calls.call_count == 2  # The DECODE and the MIXED kernel.


@pytest.mark.parametrize(
    "kv_dtype,cache_dtype",
    list(itertools.permutations(_CACHE_DTYPES, 2)),
    ids=_dtype_id,
)
@pytest.mark.parametrize("kv_layout", list(configs.KVLayout))
def test_kv_not_in_the_cache_dtype_is_refused_before_the_kernel(
    kv_layout, kv_dtype, cache_dtype, kernel_calls
):
    """The kernel copies new K/V into the cache without a cast; Mosaic would
    refuse the copy only when lowering for the TPU, with a DMA error."""
    with pytest.raises(ValueError) as error:
        trace_ragged_paged_attention(kv_dtype, kv_dtype, cache_dtype, kv_layout)
    assert kernel_calls.call_count == 0
    kv, cache = _dtype_id(kv_dtype), _dtype_id(cache_dtype)
    message = str(error.value)
    assert message.startswith("Batched RPA kernel:"), message
    assert f"keys ({kv}) and values ({kv})" in message, message
    assert f"the KV cache's dtype ({cache})" in message, message


@pytest.mark.parametrize("other", [jnp.float8_e4m3fn, jnp.float32], ids=_dtype_id)
@pytest.mark.parametrize("mismatched", ["keys", "values"])
def test_keys_or_values_alone_not_in_the_cache_dtype_are_refused(
    mismatched, other, kernel_calls
):
    # Checked before prepare_inputs concatenates them, where JAX would refuse
    # fp8 next to bf16 with a type promotion error of its own.
    bf16 = jnp.bfloat16
    k_dtype, v_dtype = (other, bf16) if mismatched == "keys" else (bf16, other)
    with pytest.raises(ValueError, match=rf"{mismatched} \({_dtype_id(other)}\)"):
        trace_ragged_paged_attention(
            k_dtype, v_dtype, bf16, configs.KVLayout.SEQ_ALONG_LANE
        )
    assert kernel_calls.call_count == 0


def test_lse_wait_uses_output_packing_when_q_and_out_dtypes_differ():
    """LSE wait counts must use output packing, not query packing."""
    model_cfg = configs.ModelConfigs(
        num_q_heads=2,
        num_kv_heads=1,
        head_dim=128,
        mask_value=-1e9,
    )
    serve_cfg = configs.ServingConfigs(
        num_seqs=1,
        page_size=16,
        total_q_tokens=4,
        num_page_indices=4,
        dtype_q=jnp.float8_e4m3fn,
        dtype_kv=jnp.float8_e4m3fn,
        dtype_out=jnp.bfloat16,
        return_lse=True,
        compact_lse=False,
    )
    blk = configs.BlockSizes(bq_sz=1, bq_c_sz=1, bkv_sz=16, batch_size=1)
    rpa_cfg = configs.RpaConfigs(
        block=blk,
        model=model_cfg,
        serve=serve_cfg,
        vmem_limit_bytes=64 * 1024 * 1024,
        mode=configs.RpaCase.DECODE,
    )

    with patch(
        "jax.experimental.pallas.tpu.get_tpu_info",
        return_value=_create_mock_tpu_info(7, chip_version="v7x"),
    ):
        assert rpa_cfg.aligned_num_q_heads_per_kv_head == 4
        assert rpa_cfg.aligned_num_q_heads_per_kv_head_out == 2
        expected_lse_bytes = (
            math.prod(rpa_cfg.lse_vmem_shape[1:])
            // blk.bq_sz
            * jnp.dtype(serve_cfg.dtype_out).itemsize
        )
        assert rpa_cfg.lse_bytes_per_token == expected_lse_bytes == 512

        fake_sched = SimpleNamespace(
            get_dma_kv_cache=lambda step, b, i: (0, 0, 0),
            dma_kv_new={
                (0, 0, i): SimpleNamespace(fetch_val=0, wb_val=0)
                for i in range(rpa_cfg.bkv_p_new)
            },
            do_writeback=np.zeros((1, 1), dtype=np.int32),
            get_dma_q=lambda step, b: (0, 1),
            is_last_k=np.ones((1, 1), dtype=np.int32),
            total_wait_kv_in=np.zeros(1, dtype=np.int32),
            total_wait_kv_out=np.zeros(1, dtype=np.int32),
            total_wait_q_in=np.zeros(1, dtype=np.int32),
            total_wait_o_out=np.zeros(1, dtype=np.int32),
            total_wait_lse_out=np.zeros(1, dtype=np.int32),
        )
        with jax.disable_jit():
            schedule._compute_waits(fake_sched, 0, 1, cfgs=rpa_cfg)
        assert int(fake_sched.total_wait_lse_out[0]) == 1


def test_validate_inputs_rejects_query_wider_than_out_dtype():
    """Wider query packing than output packing must fail in validate_inputs."""
    model_cfg = configs.ModelConfigs(
        num_q_heads=3,
        num_kv_heads=1,
        head_dim=128,
        mask_value=-1e9,
    )
    serve_cfg = configs.ServingConfigs(
        num_seqs=1,
        page_size=16,
        total_q_tokens=4,
        num_page_indices=4,
        dtype_q=jnp.float32,
        dtype_kv=jnp.float8_e4m3fn,
        dtype_out=jnp.bfloat16,
        return_lse=True,
        compact_lse=False,
    )
    blk = configs.BlockSizes(bq_sz=1, bq_c_sz=1, bkv_sz=16, batch_size=1)
    rpa_cfg = configs.RpaConfigs(
        block=blk,
        model=model_cfg,
        serve=serve_cfg,
        vmem_limit_bytes=64 * 1024 * 1024,
        mode=configs.RpaCase.DECODE,
    )
    q = jnp.zeros((4, 3, 128), dtype=jnp.float32)
    kv = jnp.zeros((4, 1, 128), dtype=jnp.float8_e4m3fn)
    with patch(
        "jax.experimental.pallas.tpu.get_tpu_info",
        return_value=_TPU_7X_INFO,
    ):
        kv_cache = jnp.zeros(
            wrapper.get_kv_cache_shape(2, 16, 1, 128, jnp.float8_e4m3fn),
            dtype=jnp.float8_e4m3fn,
        )
        with pytest.raises(
            ValueError,
            match=r"dtype_q=float32.*dtype_out=bfloat16",
        ):
            rpa_cfg.validate_inputs(
                q,
                kv,
                kv,
                kv_cache,
                jnp.ones((1,), dtype=jnp.int32),
                jnp.arange(4, dtype=jnp.int32),
                jnp.array([0, 4], dtype=jnp.int32),
                jnp.array([1, 1, 1], dtype=jnp.int32),
            )


@pytest.mark.parametrize(
    ("return_lse", "compact_lse"),
    [
        (False, False),
        (True, False),
        (True, True),
    ],
)
def test_fp8_query_separate_out_dtype_traces_both_return_lse_modes(
    return_lse, compact_lse
):
    """Trace FP8 query + BF16 out_dtype for both return_lse modes and compact LSE."""
    tokens, kv_heads, q_heads, head_dim, seqs = 16, 1, 2, 128, 4
    cache_shape = wrapper.get_kv_cache_shape(
        8, 128, kv_heads, head_dim, jnp.float8_e4m3fn
    )
    args = [
        jax.ShapeDtypeStruct(shape, dtype)
        for shape, dtype in (
            ((tokens, q_heads, head_dim), jnp.float8_e4m3fn),
            ((tokens, kv_heads, head_dim), jnp.float8_e4m3fn),
            ((tokens, kv_heads, head_dim), jnp.float8_e4m3fn),
            (cache_shape, jnp.float8_e4m3fn),
            ((seqs,), jnp.int32),
            ((2 * seqs,), jnp.int32),
            ((seqs + 1,), jnp.int32),
            ((3,), jnp.int32),
        )
    ]

    def fn(*xs):
        return wrapper.ragged_paged_attention(
            *xs,
            out_dtype=jnp.bfloat16,
            attention_scope=configs.AttentionScope.CACHE_ONLY,
            return_lse=return_lse,
            compact_lse=compact_lse,
        )

    wrapper.ragged_paged_attention.clear_cache()
    try:
        with patch(
            "jax.experimental.pallas.tpu.get_tpu_info",
            return_value=_TPU_7X_INFO,
        ):
            jaxpr = jax.make_jaxpr(fn)(*args)
    finally:
        wrapper.ragged_paged_attention.clear_cache()

    expected_out_count = 3 if return_lse else 2
    assert len(jaxpr.out_avals) == expected_out_count
    assert jaxpr.out_avals[0].dtype == jnp.bfloat16
    if return_lse:
        assert jaxpr.out_avals[2].dtype == jnp.bfloat16


def _make_patterned_compact_lse(
    shape: tuple[int, int, int], dtype: jnp.dtype
) -> jax.Array:
    blks, rows, lanes = shape
    # Encode (blk, row, lane) uniquely so any block/lane/head transpose or
    # head-group slice error fails exact equality.
    blk_ids = jnp.arange(blks, dtype=jnp.int32)[:, None, None]
    row_ids = jnp.arange(rows, dtype=jnp.int32)[None, :, None]
    lane_ids = jnp.arange(lanes, dtype=jnp.int32)[None, None, :]
    if dtype == jnp.bfloat16:
        idx = (blk_ids * rows + row_ids) * lanes + lane_ids
        assert blks * rows * lanes < 0x4000
        return jax.lax.bitcast_convert_type(
            (0x3F80 + idx).astype(jnp.uint16), jnp.bfloat16
        )
    return (row_ids * 10000 + blk_ids * lanes + lane_ids).astype(dtype)


def _assert_compact_lse_unpacked(
    actual: jax.Array,
    pattern: jax.Array,
    *,
    total_q_tokens: int,
    num_kv_heads: int,
    q_per_kv: int,
    aq: int,
    num_lanes: int = 128,
) -> None:
    t = np.arange(total_q_tokens)
    blk = t // num_lanes
    lane = t % num_lanes
    rows = np.asarray(
        [kv * aq + qh for kv in range(num_kv_heads) for qh in range(q_per_kv)]
    )
    expected = np.asarray(pattern)[blk[:, None], rows[None, :], lane[:, None]]
    np.testing.assert_array_equal(np.asarray(actual), expected)


def test_lse_compact_shape_and_block_sizing():
    model_cfg = configs.ModelConfigs(
        num_q_heads=16,
        num_kv_heads=1,
        head_dim=128,
        mask_value=-1e9,
    )
    serve_cfg = configs.ServingConfigs(
        num_seqs=8,
        page_size=16,
        total_q_tokens=1025,
        num_page_indices=128,
        dtype_q=jnp.bfloat16,
        dtype_kv=jnp.float8_e4m3fn,
        dtype_out=jnp.bfloat16,
        return_lse=True,
        compact_lse=True,
    )
    tpu_64m = _create_mock_tpu_info(7, "v7x", vmem_capacity_bytes=64 * 1024 * 1024)
    with patch("jax.experimental.pallas.tpu.get_tpu_info", return_value=tpu_64m):
        decode_blk, prefill_blk = wrapper.calculate_block_sizes(
            model_cfg, serve_cfg, 64 * 1024 * 1024
        )
        rpa_cfg = configs.RpaConfigs(
            block=prefill_blk,
            model=model_cfg,
            serve=serve_cfg,
            vmem_limit_bytes=64 * 1024 * 1024,
            mode=configs.RpaCase.MIXED,
        )
        assert rpa_cfg.lse_compact_shape == (9, 16, 128)
        assert (
            configs.get_lse_compact_shape(
                serve_cfg.total_q_tokens,
                model_cfg.num_kv_heads,
                rpa_cfg.aligned_num_q_heads_per_kv_head_out,
                tpu_64m.num_lanes,
            )
            == rpa_cfg.lse_compact_shape
        )
        assert decode_blk == configs.BlockSizes(
            bq_sz=1, bq_c_sz=1, bkv_sz=256, batch_size=8
        )
        assert prefill_blk == configs.BlockSizes(
            bq_sz=256, bq_c_sz=32, bkv_sz=256, batch_size=2
        )

    # Compact LSE is one kernel-wide 2 MiB scratch (not scaled by batch_size).
    tight_model = configs.ModelConfigs(
        num_q_heads=32, num_kv_heads=4, head_dim=128, mask_value=-1e9
    )
    tight_serve = configs.ServingConfigs(
        num_seqs=8,
        page_size=16,
        total_q_tokens=32768,
        num_page_indices=128,
        dtype_q=jnp.bfloat16,
        dtype_kv=jnp.float8_e4m3fn,
        dtype_out=jnp.bfloat16,
        return_lse=True,
        compact_lse=True,
    )
    tpu_8m = _create_mock_tpu_info(7, "v7x", vmem_capacity_bytes=8 * 1024 * 1024)
    with patch("jax.experimental.pallas.tpu.get_tpu_info", return_value=tpu_8m):
        decode_tight, prefill_tight = wrapper.calculate_block_sizes(
            tight_model, tight_serve, 8 * 1024 * 1024
        )
        assert decode_tight == configs.BlockSizes(
            bq_sz=1, bq_c_sz=1, bkv_sz=128, batch_size=6
        )
        assert prefill_tight == configs.BlockSizes(
            bq_sz=128, bq_c_sz=64, bkv_sz=128, batch_size=1
        )


def test_compact_lse_gates_cap_and_unpack(monkeypatch):
    seen_compact: list[bool] = []
    last_compact_lse: list[jax.Array] = []

    def fake_rpa_kernel(*args, **kwargs):
        cfgs = kwargs["cfgs"]
        is_compact = bool(cfgs.serve.compact_lse)
        seen_compact.append(is_compact)
        q_hbm = args[5]
        kv_cache = args[7]
        lse_hbm = args[8]
        o_hbm = kwargs.get("o_hbm")
        out_buf = q_hbm if o_hbm is None else o_hbm
        if is_compact and lse_hbm is not None:
            lse_hbm = _make_patterned_compact_lse(lse_hbm.shape, lse_hbm.dtype)
            last_compact_lse.append(lse_hbm)
        if kwargs.get("alias_q_hbm"):
            return out_buf, kv_cache, lse_hbm, q_hbm
        return out_buf, kv_cache, lse_hbm

    monkeypatch.setattr(wrapper.kernel, "rpa_kernel", fake_rpa_kernel)
    monkeypatch.setattr(wrapper.schedule, "generate_rpa_metadata", lambda *a, **k: None)
    monkeypatch.setattr(
        "jax.experimental.pallas.tpu.get_tpu_info",
        lambda: _create_mock_tpu_info(7, "v7x", vmem_capacity_bytes=64 * 1024 * 1024),
    )

    def _run(
        total_q_tokens: int,
        compact_arg: bool | str = False,
        *,
        num_q_heads: int = 8,
        num_kv_heads: int = 1,
        out_dtype=None,
    ):
        q = jnp.zeros((total_q_tokens, num_q_heads, 128), jnp.bfloat16)
        k = jnp.zeros((total_q_tokens, num_kv_heads, 128), jnp.bfloat16)
        v = jnp.zeros((total_q_tokens, num_kv_heads, 128), jnp.bfloat16)
        kv_cache = jnp.zeros(
            wrapper.get_kv_cache_shape(4, 16, num_kv_heads, 128, jnp.bfloat16),
            jnp.bfloat16,
        )
        kv_lens = jnp.array([total_q_tokens], jnp.int32)
        page_indices = jnp.arange(16, dtype=jnp.int32)
        cu_q_lens = jnp.array([0, total_q_tokens], jnp.int32)
        dist = jnp.array([0, 0, 1], jnp.int32)
        return wrapper.ragged_paged_attention(
            q,
            k,
            v,
            kv_cache,
            kv_lens,
            page_indices,
            cu_q_lens,
            dist,
            out_dtype=out_dtype,
            return_lse=True,
            compact_lse=compact_arg,  # type: ignore[arg-type]
        )

    bf16_packing = utils.get_dtype_packing(jnp.bfloat16)
    f32_packing = utils.get_dtype_packing(jnp.float32)
    with wrapper.jax.disable_jit():
        seen_compact.clear()
        _, _, lse_512 = _run(512, "auto")
        assert lse_512.shape == (512, 8)
        assert seen_compact == [False, False]

        seen_compact.clear()
        last_compact_lse.clear()
        _, _, lse_1024 = _run(1024, "auto")
        assert lse_1024.shape == (1024, 8)
        assert seen_compact == [True, True]
        _assert_compact_lse_unpacked(
            lse_1024,
            last_compact_lse[-1],
            total_q_tokens=1024,
            num_kv_heads=1,
            q_per_kv=8,
            aq=utils.align_to(8, bf16_packing),
        )

        seen_compact.clear()
        last_compact_lse.clear()
        _, _, lse_explicit = _run(512, True)
        assert lse_explicit.shape == (512, 8)
        assert seen_compact == [True, True]
        _assert_compact_lse_unpacked(
            lse_explicit,
            last_compact_lse[-1],
            total_q_tokens=512,
            num_kv_heads=1,
            q_per_kv=8,
            aq=utils.align_to(8, bf16_packing),
        )

        # Multi-KV-head with partial last 128-lane block and padded head slot
        # (q_per_kv=3) checks block, lane, head order, and head-group slicing
        # across both bf16 (aq=4) and f32 (aq=3) output packing.
        for out_dtype, out_packing in (
            (jnp.bfloat16, bf16_packing),
            (jnp.float32, f32_packing),
        ):
            seen_compact.clear()
            last_compact_lse.clear()
            _, _, lse_multi = _run(
                200,
                True,
                num_q_heads=6,
                num_kv_heads=2,
                out_dtype=out_dtype,
            )
            assert lse_multi.shape == (200, 6)
            assert seen_compact == [True, True]
            _assert_compact_lse_unpacked(
                lse_multi,
                last_compact_lse[-1],
                total_q_tokens=200,
                num_kv_heads=2,
                q_per_kv=3,
                aq=utils.align_to(3, out_packing),
            )

        # Mismatched query packing (bf16 -> 2) vs out_dtype packing (f32 -> 1)
        # with non-multiple q_heads_per_kv=3 must unpack cleanly.
        seen_compact.clear()
        last_compact_lse.clear()
        _, _, lse_f32_out = _run(512, True, num_q_heads=3, out_dtype=jnp.float32)
        assert lse_f32_out.shape == (512, 3)
        assert seen_compact == [True, True]
        _assert_compact_lse_unpacked(
            lse_f32_out,
            last_compact_lse[-1],
            total_q_tokens=512,
            num_kv_heads=1,
            q_per_kv=3,
            aq=utils.align_to(3, f32_packing),
        )

        # Buffer > 2 MiB: "auto" falls back with warning_once, True raises.
        # 256 heads * 4096 tokens * 2 bytes = 2 MiB, so 4097 (padded 4224) exceeds cap.
        seen_compact.clear()
        with patch.object(wrapper.logger, "warning_once") as warn_once:
            _, _, lse_cap_auto = _run(4097, "auto", num_q_heads=256)
            assert lse_cap_auto.shape == (4097, 256)
            assert seen_compact == [False, False]
            warn_once.assert_called_once()

        with pytest.raises(ValueError, match="2097152-byte limit"):
            _run(4097, True, num_q_heads=256)

        with pytest.raises(ValueError, match="compact_lse must be bool or 'auto'"):
            _run(512, "invalid")
