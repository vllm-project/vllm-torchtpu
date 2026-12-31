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
"""Full-row prefill unordered streaming top-k and finite padding contract."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.models.deepseek_v41.experimental.kernels.index_selection import (
    publication,
    tuned_block_sizes,
)
from vllm_torchtpu.models.deepseek_v41.experimental.kernels.index_selection import (
    streaming_topk as _streaming_topk_mod,
)
from vllm_torchtpu.models.deepseek_v41.experimental.kernels.index_selection.fp8.tuned import (  # noqa: E501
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
    ) == StreamingTopKConfig(4, 8)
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


def test_streaming_topk_reuses_publication_ordered_bits():
    """streaming_topk imports its FP32 radix ordering definitions from publication."""
    assert _streaming_topk_mod._ordered_bits is publication._ordered_bits
    for name in (
        "FP32_BITS",
        "FP32_SIGN_BIT",
        "UINT32_MAX",
        "FP32_NEG_INF_BITS",
        "ORDERED_NEG_INF",
    ):
        assert getattr(_streaming_topk_mod, name) == getattr(publication, name)


def test_streaming_topk_tags_kernel_before_slice(monkeypatch):
    """set_xla_metadata tags the unsliced kernel output when k % 128 != 0."""
    info = pltpu.get_tpu_info_for_chip(pltpu.ChipVersion.TPU_7X, 1)
    monkeypatch.setattr(jax, "default_backend", lambda: "tpu")
    monkeypatch.setattr(pltpu, "get_tpu_info", lambda: info)
    monkeypatch.setattr(
        _streaming_topk_mod.plsc, "get_sparse_core_info", lambda: info.sparse_core
    )

    tagged_shapes: list[tuple[tuple[int, ...], int]] = []

    def fake_kernel(*args, **kwargs):
        out_type = kwargs["out_type"]
        return lambda fn: (lambda *call_args: jnp.zeros(out_type.shape, out_type.dtype))

    def fake_set_xla_metadata(val, *, _scheduling_group_id):
        tagged_shapes.append((val.shape, _scheduling_group_id))
        return val

    monkeypatch.setattr(_streaming_topk_mod.pl, "kernel", fake_kernel)
    monkeypatch.setattr(
        _streaming_topk_mod.plsc,
        "VectorSubcoreMesh",
        lambda **kw: kw,
    )
    monkeypatch.setattr(
        _streaming_topk_mod.xla_metadata, "set_xla_metadata", fake_set_xla_metadata
    )
    monkeypatch.setattr(
        _streaming_topk_mod,
        "logger",
        type("_FakeLogger", (), {"warning_once": staticmethod(lambda *a, **kw: None)}),
    )

    scores = jnp.zeros((4, 4096), jnp.float32)
    lengths = jnp.full((4,), 4096, jnp.int32)
    out = _streaming_topk_mod.streaming_topk.__wrapped__(
        scores,
        valid_lengths=lengths,
        k=16,
        scheduling_group_id=42,
    )
    assert out.shape == (4, 16)
    assert tagged_shapes == [((4, 128), 42)]


def test_streaming_topk_rejects_ordered_mode():
    """Ordered mode has no production callers and fails fast."""
    with pytest.raises(NotImplementedError, match="unordered=True"):
        streaming_topk(
            jnp.zeros((2, 128), jnp.float32),
            k=16,
            unordered=False,
        )


@pytest.mark.tpu_test
@pytest.mark.parametrize("block,threshold", [(8192, 8192), (16384, 32768)])
@pytest.mark.parametrize("width", [16384, 25600, 50176])
@pytest.mark.parametrize("exclude_neg_inf", [False, True])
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
    block, threshold, width, exclude_neg_inf, distribution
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
        # Mask past bootstrap_width on a long row (length=8191) while leaving
        # fewer than k=512 finite values in range so scan_chunk runs with
        # have_threshold=False over eligible -inf entries.
        scores[5, :8000] = -np.inf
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
            unordered=True,
        )
    )
    for row, length in enumerate(lengths):
        raw_ids = actual[row]
        assert np.all(raw_ids[raw_ids < 0] == -1)
        valid_ids = raw_ids[raw_ids >= 0]
        if exclude_neg_inf:
            assert np.all(scores[row, valid_ids] > -np.inf)
            eligible = np.flatnonzero(
                (np.arange(width) < length) & (scores[row] > -np.inf)
            )
        else:
            eligible = np.flatnonzero(np.arange(width) < length)
        bits = scores[row, eligible].view(np.uint32)
        keys = bits ^ np.where(bits >> 31, np.uint32(0xFFFFFFFF), np.uint32(0x80000000))
        order = np.lexsort((eligible, ~keys))[:512]
        assert np.unique(valid_ids).size == valid_ids.size
        assert np.all(valid_ids < min(length, width))
        got_bits = scores[row, valid_ids].view(np.uint32)
        got_keys = got_bits ^ np.where(
            got_bits >> 31, np.uint32(0xFFFFFFFF), np.uint32(0x80000000)
        )
        np.testing.assert_array_equal(np.sort(got_keys), np.sort(keys[order]))


@pytest.mark.tpu_test
def test_streaming_topk_multi_row_per_subcore():
    """96 rows (3 rows/subcore on v7x) at width 4096 exercise VMEM->HBM push wait."""
    if jax.default_backend() != "tpu":
        pytest.skip("SparseCore selection requires TPU")
    rows, width, k = 96, 4096, 512
    rng = np.random.default_rng(30)
    scores = rng.normal(size=(rows, width)).astype(np.float32)
    lengths = np.resize(
        np.array([0, 1, 17, 511, 512, 513, 1024, 2049, 4095, width], np.int32), rows
    )
    actual = np.asarray(
        streaming_topk(
            jnp.asarray(scores),
            valid_lengths=jnp.asarray(lengths),
            k=k,
            exclude_neg_inf=True,
            unordered=True,
        )
    )
    for row, length in enumerate(lengths):
        raw_ids = actual[row]
        valid_ids = raw_ids[raw_ids >= 0]
        eligible = np.flatnonzero((np.arange(width) < length) & (scores[row] > -np.inf))
        bits = scores[row, eligible].view(np.uint32)
        keys = bits ^ np.where(bits >> 31, np.uint32(0xFFFFFFFF), np.uint32(0x80000000))
        order = np.lexsort((eligible, ~keys))[:k]
        assert np.unique(valid_ids).size == valid_ids.size
        assert np.all(valid_ids < min(length, width))
        got_bits = scores[row, valid_ids].view(np.uint32)
        got_keys = got_bits ^ np.where(
            got_bits >> 31, np.uint32(0xFFFFFFFF), np.uint32(0x80000000)
        )
        np.testing.assert_array_equal(np.sort(got_keys), np.sort(keys[order]))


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
    actual = np.asarray(
        streaming_topk(
            scores,
            valid_lengths=jnp.asarray(lengths),
            k=k,
            logical_blocks=jnp.asarray(mapping),
            start_request=jnp.int32(1),
        )
    )
    for row, count in enumerate(lengths.flat):
        slots = np.arange(max(0, count - k), count)
        expected = mapping[1 + row // 2, slots // block] * block + slots % block
        valid = actual[row, actual[row] >= 0]
        np.testing.assert_array_equal(np.sort(valid), np.sort(expected))
        assert np.sum(actual[row] == -1) == k - len(expected)
