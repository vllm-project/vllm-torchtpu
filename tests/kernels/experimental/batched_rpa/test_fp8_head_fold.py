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
"""CPU tests for the folded (lane-slot) HEAD_ALONG_SUBLANE KV cache layout."""

import math
from unittest.mock import patch

import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.experimental.batched_rpa import configs, wrapper

_HAS = configs.KVLayout.HEAD_ALONG_SUBLANE
_SAL = configs.KVLayout.SEQ_ALONG_LANE
_CHIP = pltpu.ChipVersion.TPU_7X
_NUM_PAGES = 3
_PAGE_SIZE = 4


@pytest.fixture(autouse=True)
def _chip_info():
    info = pltpu.get_tpu_info_for_chip(_CHIP, 1)
    with patch.object(pltpu, "get_tpu_info", return_value=info):
        yield


def _shape(num_kv_heads, head_dim, dtype, fold):
    return wrapper.get_kv_cache_shape(
        _NUM_PAGES,
        _PAGE_SIZE,
        num_kv_heads,
        head_dim,
        dtype,
        kv_layout=_HAS,
        chip_version=_CHIP,
        fold_kv_head_dim=fold,
    )


def _bytes_per_token(shape, dtype):
    return math.prod(shape[2:]) * jnp.dtype(dtype).itemsize


@pytest.mark.parametrize(
    ("head_dim", "dtype", "layout", "expected"),
    [
        (256, jnp.float8_e4m3fn, _HAS, 2),
        (512, jnp.float8_e4m3fn, _HAS, 4),
        (384, jnp.float8_e4m3fn, _HAS, 3),
        (128, jnp.float8_e4m3fn, _HAS, 1),
        (64, jnp.float8_e4m3fn, _HAS, 1),
        # Not a whole number of lane tiles: no fold.
        (192, jnp.float8_e4m3fn, _HAS, 1),
        (256, jnp.bfloat16, _HAS, 1),
        (256, jnp.float32, _HAS, 1),
        # Packed fp4 has its own layout.
        (256, jnp.uint8, _HAS, 1),
        (256, jnp.float8_e4m3fn, _SAL, 1),
    ],
)
def test_num_lane_folds_in_head_dim(head_dim, dtype, layout, expected):
    assert configs.num_lane_folds_in_head_dim(head_dim, dtype, layout, 128) == expected


@pytest.mark.parametrize(
    ("num_kv_heads", "expected_page"),
    [(1, (_PAGE_SIZE, 1, 4, 128)), (2, (_PAGE_SIZE, 2, 4, 128))],
)
def test_folded_fp8_kv_cache_shape(num_kv_heads, expected_page):
    folded = _shape(num_kv_heads, 256, jnp.float8_e4m3fn, fold=True)
    assert folded == (_NUM_PAGES, *expected_page)
    # Folding drops the sublane-word padding, never adds bytes.
    payload = 2 * num_kv_heads * 256
    assert _bytes_per_token(folded, jnp.float8_e4m3fn) == payload


def test_one_fp8_kv_head_page_is_halved():
    unfolded = _shape(1, 256, jnp.float8_e4m3fn, fold=False)
    folded = _shape(1, 256, jnp.float8_e4m3fn, fold=True)
    assert unfolded == (_NUM_PAGES, _PAGE_SIZE, 1, 4, 256)
    assert folded == (_NUM_PAGES, _PAGE_SIZE, 1, 4, 128)
    assert _bytes_per_token(folded, jnp.float8_e4m3fn) == 512
    assert 2 * _bytes_per_token(folded, jnp.float8_e4m3fn) == _bytes_per_token(
        unfolded, jnp.float8_e4m3fn
    )


@pytest.mark.parametrize(
    ("num_kv_heads", "head_dim", "dtype"),
    [
        (1, 256, jnp.bfloat16),
        (2, 256, jnp.bfloat16),
        (1, 128, jnp.float8_e4m3fn),
        (8, 64, jnp.float8_e4m3fn),
    ],
)
def test_fold_flag_is_a_no_op_without_lane_folds(num_kv_heads, head_dim, dtype):
    assert _shape(num_kv_heads, head_dim, dtype, fold=True) == _shape(
        num_kv_heads, head_dim, dtype, fold=False
    )


def _random_unfolded_cache(num_kv_heads, head_dim, dtype, seed=0):
    """Unfolded cache with random live K/V and zero padding slots and lanes."""
    shape = _shape(num_kv_heads, head_dim, dtype, fold=False)
    rng = np.random.default_rng(seed)
    live = rng.standard_normal(
        (_NUM_PAGES, _PAGE_SIZE, 2 * num_kv_heads, head_dim), dtype=np.float32
    )
    slots = shape[2] * shape[3]
    padded = np.zeros((_NUM_PAGES, _PAGE_SIZE, slots, shape[4]), np.float32)
    padded[:, :, : 2 * num_kv_heads, :head_dim] = live
    return jnp.asarray(padded, dtype).reshape(shape)


@pytest.mark.parametrize("num_kv_heads", [1, 2])
def test_fold_unfold_round_trip_fp8(num_kv_heads):
    cache = _random_unfolded_cache(num_kv_heads, 256, jnp.float8_e4m3fn)
    folded = wrapper.fold_kv_cache_head_dim(cache, num_kv_heads, 256, _CHIP)
    assert folded.shape == _shape(num_kv_heads, 256, jnp.float8_e4m3fn, fold=True)
    restored = wrapper.unfold_kv_cache_head_dim(folded, num_kv_heads, 256, _CHIP)
    assert restored.shape == cache.shape
    np.testing.assert_array_equal(
        np.asarray(restored.view(jnp.uint8)), np.asarray(cache.view(jnp.uint8))
    )


def test_folded_slots_are_fold_major_k_v_pairs():
    num_kv_heads, head_dim = 2, 256
    cache = _random_unfolded_cache(num_kv_heads, head_dim, jnp.float8_e4m3fn, seed=1)
    folded = wrapper.fold_kv_cache_head_dim(cache, num_kv_heads, head_dim, _CHIP)
    unfolded_slots = np.asarray(cache.astype(jnp.float32)).reshape(
        _NUM_PAGES, _PAGE_SIZE, -1, head_dim
    )
    folded_slots = np.asarray(folded.astype(jnp.float32)).reshape(
        _NUM_PAGES, _PAGE_SIZE, -1, 128
    )
    for fold in range(2):
        for slot in range(2 * num_kv_heads):  # K0, V0, K1, V1
            np.testing.assert_array_equal(
                folded_slots[:, :, fold * 2 * num_kv_heads + slot],
                unfolded_slots[:, :, slot, fold * 128 : (fold + 1) * 128],
            )


def test_fold_helpers_return_bf16_cache_unchanged():
    cache = _random_unfolded_cache(1, 256, jnp.bfloat16)
    assert wrapper.fold_kv_cache_head_dim(cache, 1, 256, _CHIP) is cache
    assert wrapper.unfold_kv_cache_head_dim(cache, 1, 256, _CHIP) is cache


@pytest.mark.parametrize(
    ("num_kv_heads", "dtype"),
    [(1, jnp.float8_e4m3fn), (2, jnp.float8_e4m3fn), (1, jnp.bfloat16)],
)
def test_prepare_inputs_new_kv_matches_folded_cache_rows(num_kv_heads, dtype):
    """New-KV rows use the same slot layout as the cache rows they are written to."""
    num_tokens, num_q_heads, head_dim = 5, 12 * num_kv_heads, 256
    rng = np.random.default_rng(2)
    q = jnp.asarray(rng.standard_normal((num_tokens, num_q_heads, head_dim)))
    k = jnp.asarray(rng.standard_normal((num_tokens, num_kv_heads, head_dim)), dtype)
    v = jnp.asarray(rng.standard_normal((num_tokens, num_kv_heads, head_dim)), dtype)

    def new_kv(fold):
        _, kv = wrapper.prepare_inputs(
            q.astype(jnp.bfloat16), k, v, jnp.bfloat16, dtype, fold_kv_head_dim=fold
        )
        return kv

    unfolded, folded = new_kv(False), new_kv(True)
    # Token rows as one-token pages, folded the way the cache is.
    expected = wrapper.fold_kv_cache_head_dim(
        unfolded[:, None], num_kv_heads, head_dim, _CHIP
    )[:, 0]
    assert folded.shape == expected.shape
    np.testing.assert_array_equal(
        np.asarray(folded.view(jnp.uint8)), np.asarray(expected.view(jnp.uint8))
    )


def _rpa_configs(num_kv_heads, dtype, fold, head_dim=256):
    return configs.RpaConfigs(
        block=configs.BlockSizes(bq_sz=16, bq_c_sz=16, bkv_sz=512, batch_size=2),
        model=configs.ModelConfigs(
            num_q_heads=12 * num_kv_heads,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            mask_value=-1e30,
        ),
        serve=configs.ServingConfigs(
            num_seqs=4,
            page_size=_PAGE_SIZE,
            total_q_tokens=64,
            num_page_indices=4 * 2048,
            dtype_q=jnp.bfloat16,
            dtype_kv=dtype,
            dtype_out=jnp.bfloat16,
            fold_kv_head_dim=fold,
        ),
        mode=configs.RpaCase.MIXED,
        vmem_limit_bytes=1 << 26,
    )


@pytest.mark.parametrize("num_kv_heads", [1, 2])
def test_rpa_configs_follow_folded_layout(num_kv_heads):
    cfgs = _rpa_configs(num_kv_heads, jnp.float8_e4m3fn, fold=True)
    folded = _shape(num_kv_heads, 256, jnp.float8_e4m3fn, fold=True)
    assert cfgs.num_lane_folds_in_head_dim == 2
    assert cfgs.storage_kv_head_dim == cfgs.aligned_kv_head_dim == 128
    assert cfgs.compute_kv_head_dim == 256
    assert (cfgs.kv_hbm_stride, cfgs.serve.packing_kv) == folded[2:4]
    assert cfgs.kv_bytes_per_token == _bytes_per_token(folded, jnp.float8_e4m3fn)
    assert cfgs.kv_vmem_shape[0:2] == (2, 512)
    assert cfgs.kv_vmem_shape[3:] == (4, 128)


@pytest.mark.parametrize(
    ("num_kv_heads", "dtype"),
    [(1, jnp.float8_e4m3fn), (2, jnp.float8_e4m3fn), (1, jnp.bfloat16)],
)
def test_rpa_configs_unchanged_without_fold(num_kv_heads, dtype):
    cfgs = _rpa_configs(num_kv_heads, dtype, fold=False)
    unfolded = _shape(num_kv_heads, 256, dtype, fold=False)
    assert cfgs.num_lane_folds_in_head_dim == 1
    assert cfgs.aligned_kv_head_dim == 256
    assert (cfgs.kv_hbm_stride, cfgs.serve.packing_kv) == unfolded[2:4]
    assert cfgs.kv_bytes_per_token == _bytes_per_token(unfolded, dtype)
    # bf16 never folds, even when asked to.
    if dtype == jnp.bfloat16:
        folded_cfgs = _rpa_configs(num_kv_heads, dtype, fold=True)
        assert folded_cfgs.aligned_kv_head_dim == cfgs.aligned_kv_head_dim
        assert folded_cfgs.kv_hbm_stride == cfgs.kv_hbm_stride


def test_validate_inputs_accepts_only_the_folded_cache():
    cfgs = _rpa_configs(1, jnp.float8_e4m3fn, fold=True)
    num_tokens, num_seqs = 64, 4
    q = jnp.zeros((num_tokens, 12, 256), jnp.bfloat16)
    kv = jnp.zeros((num_tokens, 1, 256), jnp.float8_e4m3fn)
    kv_lens = jnp.zeros((num_seqs,), jnp.int32)
    page_indices = jnp.zeros((cfgs.serve.num_page_indices,), jnp.int32)
    cu_q_lens = jnp.zeros((num_seqs + 1,), jnp.int32)
    distribution = jnp.zeros((3,), jnp.int32)

    def validate(fold):
        cache = jnp.zeros(_shape(1, 256, jnp.float8_e4m3fn, fold), jnp.float8_e4m3fn)
        cfgs.validate_inputs(
            q, kv, kv, cache, kv_lens, page_indices, cu_q_lens, distribution
        )

    validate(fold=True)
    with pytest.raises(ValueError, match="kv_cache.shape"):
        validate(fold=False)
