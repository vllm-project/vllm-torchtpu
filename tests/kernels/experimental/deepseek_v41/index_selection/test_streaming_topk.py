# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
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
"""Full-row prefill streaming top-k: stable ties and finite padding contract."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.experimental.deepseek_v41.index_selection import (
    streaming_topk as _streaming_topk_mod,
)
from vllm_torchtpu.kernels.experimental.deepseek_v41.index_selection import (
    tuned_block_sizes,
)
from vllm_torchtpu.kernels.experimental.deepseek_v41.index_selection.fp8.tuned import (
    PACKED_FP8_MQA_CONFIG,
    paged_mqa_key_tile,
)

STREAMING_TOPK_CONFIG = tuned_block_sizes.STREAMING_TOPK_CONFIG
StreamingTopKConfig = tuned_block_sizes.StreamingTopKConfig
streaming_topk = _streaming_topk_mod.streaming_topk


def test_streaming_topk_config_matches_v7_capacities_and_warns_on_miss(monkeypatch):
    info = pltpu.get_tpu_info_for_chip(pltpu.ChipVersion.TPU_7X, 1)
    monkeypatch.setattr(pltpu, "get_tpu_info", lambda: info)
    for width, expected_capacity in (
        (16384, 16384),
        (32768, 32768),
        (49408, 50176),
        (98816, 100352),
    ):
        key_tile = paged_mqa_key_tile(width, 256, PACKED_FP8_MQA_CONFIG.key_tile)
        capacity = (width + key_tile - 1) // key_tile * key_tile
        assert capacity == expected_capacity
        assert (7, capacity, 512) in STREAMING_TOPK_CONFIG

    assert (7, 25600, 512) not in STREAMING_TOPK_CONFIG

    warnings = []

    class _FakeLogger:
        def warning_once(self, msg, *args):
            warnings.append(msg % args)

    monkeypatch.setattr(_streaming_topk_mod, "logger", _FakeLogger())
    assert _streaming_topk_mod._lookup_config(
        7, 50176, 512, warn=True
    ) == StreamingTopKConfig(4, 8, True)
    assert warnings == []

    assert (
        _streaming_topk_mod._lookup_config(7, 25600, 512, warn=False)
        == StreamingTopKConfig()
    )
    assert warnings == []

    assert (
        _streaming_topk_mod._lookup_config(7, 25600, 512, warn=True)
        == StreamingTopKConfig()
    )
    assert len(warnings) == 1
    assert "width=25600" in warnings[0]


@pytest.mark.tpu_test
@pytest.mark.parametrize("block,threshold", [(8192, 8192), (16384, 32768)])
@pytest.mark.parametrize("width", [16384, 25600, 50176])
@pytest.mark.parametrize("unordered,exclude_neg_inf", [(False, False), (True, True)])
@pytest.mark.parametrize(
    "distribution",
    [
        "random",
        "ascending",
        "descending",
        "equal",
        "cross_block_ties",
        "signed_zero",
        "masked",
    ],
)
def test_streaming_topk_contract(
    block, threshold, width, unordered, exclude_neg_inf, distribution
):
    if jax.default_backend() != "tpu":
        pytest.skip("SparseCore selection requires TPU")
    rng = np.random.default_rng(17)
    scores = rng.normal(size=(32, width)).astype(np.float32)
    if distribution == "ascending":
        scores[:] = np.arange(width, dtype=np.float32)
    elif distribution == "descending":
        scores[:] = -np.arange(width, dtype=np.float32)
    elif distribution == "equal":
        scores[:] = 1
    elif distribution == "cross_block_ties":
        # Equal Kth values survive repeated candidate compactions, with later
        # blocks also supplying larger winners that displace earlier ties.
        scores[:] = np.arange(width) // 4096 % 5
    elif distribution == "signed_zero":
        scores[:] = 0
        scores[:, ::2] = np.float32(-0.0)
    elif distribution == "masked":
        scores[:, ::3] = -np.inf
        scores[:4] = -np.inf
    lengths = np.resize(
        np.array([0, 1, 511, 512, 513, 8191, 8193, 16383, 50176, width], np.int32), 32
    )
    actual = np.asarray(
        streaming_topk(
            jnp.asarray(scores),
            valid_lengths=jnp.asarray(lengths),
            k=512,
            block_size=block,
            reconstruct_threshold=threshold,
            exclude_neg_inf=exclude_neg_inf,
            unordered=unordered,
        )
    )
    for row, length in enumerate(lengths):
        raw_ids = actual[row]
        valid_ids = raw_ids[raw_ids >= 0]
        if exclude_neg_inf:
            assert np.all(scores[row, valid_ids] > -np.inf)
        ids = valid_ids[scores[row, valid_ids] > -np.inf]
        eligible = np.flatnonzero((np.arange(width) < length) & (scores[row] > -np.inf))
        bits = scores[row, eligible].view(np.uint32)
        keys = bits ^ np.where(bits >> 31, np.uint32(0xFFFFFFFF), np.uint32(0x80000000))
        order = np.lexsort((eligible, ~keys))[:512]
        assert np.unique(ids).size == ids.size
        if unordered:
            assert np.all(ids < min(length, width))
            got_bits = scores[row, ids].view(np.uint32)
            got_keys = got_bits ^ np.where(
                got_bits >> 31, np.uint32(0xFFFFFFFF), np.uint32(0x80000000)
            )
            np.testing.assert_array_equal(np.sort(got_keys), np.sort(keys[order]))
        else:
            np.testing.assert_array_equal(ids, np.sort(eligible[order]))


@pytest.mark.tpu_test
def test_streaming_logical_blocks_with_request_offset():
    if jax.default_backend() != "tpu":
        pytest.skip("SparseCore selection requires TPU")
    width, k, block = 16384, 512, 128
    mapping = np.arange(5 * width // block, dtype=np.int32).reshape(5, -1) * 3 + 2
    lengths = np.array([[0, 129], [513, 8193], [width - 1, width]], np.int32)
    scores = jnp.broadcast_to(
        jnp.arange(width, dtype=jnp.float32), (lengths.size, width)
    )
    result = streaming_topk(
        scores,
        valid_lengths=jnp.asarray(lengths),
        k=k,
        logical_blocks=jnp.asarray(mapping),
        start_request=jnp.int32(1),
    )
    expected = np.full((lengths.size, k), -1, np.int32)
    for row, count in enumerate(lengths.flat):
        slots = np.arange(max(0, count - k), count)
        expected[row, : len(slots)] = (
            mapping[1 + row // 2, slots // block] * block + slots % block
        )
    np.testing.assert_array_equal(result, expected)
