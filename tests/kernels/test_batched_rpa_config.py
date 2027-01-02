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
from unittest.mock import MagicMock, patch

import jax.numpy as jnp
import pytest

from tests.kernels.experimental.batched_rpa.batched_rpa_test_utils import (
    trace_ragged_paged_attention,
)
from vllm_torchtpu.kernels.experimental.batched_rpa import configs, kernel, wrapper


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


def test_unified_packed_block_sizes_v7x_only():
    """Unified K4V4/K4V3 tile rules (8192 cap, pow2 snap, decode halving, K4V3
    4096->8192 upgrade within 80% VMEM) apply on TPU v7x and leave other
    generations on default block sizes."""
    vmem_limit = 64 * 1024 * 1024

    def _serve_cfg(*, packed_k4v3: bool, packed_k4v4: bool) -> configs.ServingConfigs:
        return configs.ServingConfigs(
            num_seqs=8,
            page_size=256,
            total_q_tokens=2048,
            num_page_indices=64 * 8,
            dtype_q=jnp.bfloat16,
            dtype_kv=jnp.uint8,
            dtype_out=jnp.bfloat16,
            kv_layout=configs.KVLayout.SEQ_ALONG_LANE,
            per_token_scale=True,
            per_token_scale_dtype=jnp.bfloat16,
            packed_k4v3=packed_k4v3,
            packed_k4v4=packed_k4v4,
        )

    k4v4_serve = _serve_cfg(packed_k4v3=False, packed_k4v4=True)
    k4v3_serve = _serve_cfg(packed_k4v3=True, packed_k4v4=False)
    v7x_info = _create_mock_tpu_info(7, chip_version="v7x", mxu_column_size=256)
    v6e_info = _create_mock_tpu_info(6, chip_version="v6e", mxu_column_size=256)

    # 1) 8192 decode cap and prefill power-of-2 snap (1280 -> 1024) on v7x only.
    small_model = configs.ModelConfigs(
        num_q_heads=4, num_kv_heads=1, head_dim=128, mask_value=-1e9
    )
    with patch("jax.experimental.pallas.tpu.get_tpu_info", return_value=v7x_info):
        v7_dec, v7_pre = wrapper.calculate_block_sizes(
            small_model, k4v4_serve, vmem_limit
        )
    with patch("jax.experimental.pallas.tpu.get_tpu_info", return_value=v6e_info):
        v6_dec, v6_pre = wrapper.calculate_block_sizes(
            small_model, k4v4_serve, vmem_limit
        )
    assert (v7_dec.batch_size, v7_dec.bkv_sz) == (8, 8192)
    assert (v7_pre.batch_size, v7_pre.bq_sz, v7_pre.bkv_sz) == (2, 1024, 1024)
    assert (v6_dec.batch_size, v6_dec.bkv_sz) == (8, 4096)
    assert (v6_pre.batch_size, v6_pre.bq_sz, v6_pre.bkv_sz) == (2, 1280, 1280)

    # 2) Decode batch halving: (8, 2304) snaps to 2048 then halves to (4, 4096).
    wide_model = configs.ModelConfigs(
        num_q_heads=32, num_kv_heads=4, head_dim=128, mask_value=-1e9
    )
    with patch("jax.experimental.pallas.tpu.get_tpu_info", return_value=v7x_info):
        v7_halved_dec, _ = wrapper.calculate_block_sizes(
            wide_model, k4v4_serve, vmem_limit
        )
    with patch("jax.experimental.pallas.tpu.get_tpu_info", return_value=v6e_info):
        v6_unhalved_dec, _ = wrapper.calculate_block_sizes(
            wide_model, k4v4_serve, vmem_limit
        )
    assert (v7_halved_dec.batch_size, v7_halved_dec.bkv_sz) == (4, 4096)
    assert (v6_unhalved_dec.batch_size, v6_unhalved_dec.bkv_sz) == (8, 2304)

    # 3) K4V3 4096 -> 8192 decode upgrade when it fits within the 80% VMEM cap.
    upgrade_model = configs.ModelConfigs(
        num_q_heads=32, num_kv_heads=2, head_dim=128, mask_value=-1e9
    )
    with patch("jax.experimental.pallas.tpu.get_tpu_info", return_value=v7x_info):
        k4v4_dec, _ = wrapper.calculate_block_sizes(
            upgrade_model, k4v4_serve, vmem_limit, decode_query_size=8
        )
        k4v3_dec, _ = wrapper.calculate_block_sizes(
            upgrade_model, k4v3_serve, vmem_limit, decode_query_size=8
        )
    assert (k4v4_dec.batch_size, k4v4_dec.bkv_sz) == (4, 4096)
    assert (k4v3_dec.batch_size, k4v3_dec.bkv_sz) == (4, 8192)


@pytest.mark.parametrize(
    ("packed_k4v3", "packed_k4v4"),
    [(False, True), (True, False)],
    ids=["k4v4", "k4v3"],
)
def test_prepared_inputs_accepts_unified_packed_layouts(packed_k4v3, packed_k4v4):
    """prepared_inputs shape validation forwards packed_k4v3/packed_k4v4."""
    q = jnp.zeros((8, 4, 128), jnp.bfloat16)
    k = jnp.zeros((8, 1, 64), jnp.uint8)
    v = jnp.zeros((8, 1, 48 if packed_k4v3 else 64), jnp.uint8)
    scale = jnp.ones((8, 1), jnp.bfloat16)
    tpu_info = _create_mock_tpu_info(7, chip_version="v7x", mxu_column_size=256)
    with patch("jax.experimental.pallas.tpu.get_tpu_info", return_value=tpu_info):
        prepared = wrapper.prepare_inputs(
            q,
            k,
            v,
            q.dtype,
            jnp.uint8,
            scale,
            scale,
            kv_layout=configs.KVLayout.SEQ_ALONG_LANE,
            page_size=128,
            packed_k4v3=packed_k4v3,
            packed_k4v4=packed_k4v4,
        )
        cache = jnp.zeros(
            wrapper.get_kv_cache_shape(
                1,
                128,
                1,
                128,
                jnp.uint8,
                kv_layout=configs.KVLayout.SEQ_ALONG_LANE,
                use_per_token_scale=True,
                scale_dtype=jnp.dtype(jnp.bfloat16),
                packed_k4v3=packed_k4v3,
                packed_k4v4=packed_k4v4,
            ),
            jnp.uint8,
        )
        with (
            patch.object(
                wrapper,
                "calculate_block_sizes",
                side_effect=RuntimeError("passed_prepared_inputs_validation"),
            ),
            pytest.raises(RuntimeError, match="passed_prepared_inputs_validation"),
        ):
            wrapper.ragged_paged_attention(
                q,
                k,
                v,
                cache,
                jnp.array([8], jnp.int32),
                jnp.array([0], jnp.int32),
                jnp.array([0, 8], jnp.int32),
                jnp.array([0, 0, 1], jnp.int32),
                use_per_token_scale=True,
                per_token_scale_dtype=jnp.dtype(jnp.bfloat16),
                kv_layout=configs.KVLayout.SEQ_ALONG_LANE,
                packed_k4v3=packed_k4v3,
                packed_k4v4=packed_k4v4,
                prepared_inputs=prepared,
            )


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


def test_swa_512_caps_decode_and_prefill_on_v7x_only():
    """On TPU v7x, sliding_window=512 caps decode bkv_sz to 256 and prefill to 512."""
    swa_cfg = configs.ModelConfigs(
        num_q_heads=8,
        num_kv_heads=1,
        head_dim=128,
        mask_value=-1e9,
        sliding_window=512,
    )
    full_cfg = dataclasses.replace(swa_cfg, sliding_window=None)
    serve_cfg = configs.ServingConfigs(
        num_seqs=8,
        page_size=256,
        total_q_tokens=2048,
        num_page_indices=64 * 8,
        dtype_q=jnp.bfloat16,
        dtype_kv=jnp.float8_e4m3fn,
        dtype_out=jnp.bfloat16,
        kv_layout=configs.KVLayout.SEQ_ALONG_LANE,
    )
    vmem_limit = 64 * 1024 * 1024
    with patch(
        "jax.experimental.pallas.tpu.get_tpu_info",
        return_value=_create_mock_tpu_info(7, chip_version="v7x", mxu_column_size=256),
    ):
        swa_dec, swa_pre = wrapper.calculate_block_sizes(
            swa_cfg, serve_cfg, vmem_limit, decode_query_size=9
        )
        full_dec, full_pre = wrapper.calculate_block_sizes(
            full_cfg, serve_cfg, vmem_limit, decode_query_size=9
        )
        # When page_size exceeds the 512 cap, align_to rounds the cap up to bkv_stride.
        # Use num_q_heads=2 so uncapped prefill also exceeds 1024 and the cap fires.
        large_page_size = 1024
        large_page_cfg = dataclasses.replace(serve_cfg, page_size=large_page_size)
        large_swa_cfg = dataclasses.replace(swa_cfg, num_q_heads=2)
        large_full_cfg = dataclasses.replace(full_cfg, num_q_heads=2)
        swa_dec_large, swa_pre_large = wrapper.calculate_block_sizes(
            large_swa_cfg, large_page_cfg, vmem_limit, decode_query_size=9
        )
        full_dec_large, full_pre_large = wrapper.calculate_block_sizes(
            large_full_cfg, large_page_cfg, vmem_limit, decode_query_size=9
        )
        # Ensure sliding_window=1024 prefill remains uncapped when full prefill > 1024.
        _, swa1024_pre_large = wrapper.calculate_block_sizes(
            dataclasses.replace(large_swa_cfg, sliding_window=1024),
            large_page_cfg,
            vmem_limit,
            decode_query_size=9,
        )
    assert full_dec.bkv_sz > 256 and full_pre.bkv_sz > 512
    assert swa_dec.bkv_sz == 256 and swa_dec.bq_sz == 9
    assert swa_pre.bkv_sz == 512 and swa_pre.bq_sz == 512
    assert full_dec_large.bkv_sz > large_page_size
    assert full_pre_large.bkv_sz > large_page_size
    assert swa_dec_large.bkv_sz == large_page_size
    assert swa_pre_large.bkv_sz == large_page_size
    assert swa_pre_large.bq_sz == large_page_size
    assert swa1024_pre_large == full_pre_large

    with patch(
        "jax.experimental.pallas.tpu.get_tpu_info",
        return_value=_create_mock_tpu_info(6, chip_version="v6e", mxu_column_size=256),
    ):
        assert wrapper.calculate_block_sizes(
            swa_cfg, serve_cfg, vmem_limit, decode_query_size=9
        ) == wrapper.calculate_block_sizes(
            full_cfg, serve_cfg, vmem_limit, decode_query_size=9
        )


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
