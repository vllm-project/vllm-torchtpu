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
"""SWA publication preserves the shared 128-word pool and unrelated records."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.kernels.mla.paged_swa import (
    _pack_adjacent,
    _pack_native,
    _padded_quarter_block,
    swa_word_pages,
    write_swa_word_pool,
)


def _apply_packed(
    pool: np.ndarray,
    ids: np.ndarray,
    words: np.ndarray,
    masks: np.ndarray,
    offset: int = 0,
) -> np.ndarray:
    """CPU reference for `_publish_packed`'s RMW with wrap-around masks."""
    out = pool.copy()
    mask_rows = masks.shape[0]
    for i, row in enumerate(ids):
        if row < 0:
            continue
        target = int(row) + offset
        if 0 <= target < out.shape[0]:
            mask = masks[i % mask_rows]
            out[target] = (out[target] & ~mask) | words[i]
    return out


@pytest.mark.parametrize("shift", [0, 128])
def test_pack_adjacent_matches_pack_native_cpu(shift):
    page_size, rows = 64, 16384
    capacity = rows // 2
    effective_capacity = capacity - shift
    rng = np.random.default_rng(29)
    original = rng.integers(-(1 << 31), 1 << 31, (rows, 128), dtype=np.int32)
    # Contiguous-request contract: paired (64,65) and (192,193), lonely even
    # (70), lonely odd (67), invalid (<page_size, -1, out-of-range after shift).
    records = np.array(
        [
            -1,
            0,
            63,
            64,
            65,
            67,
            70,
            192,
            193,
            effective_capacity - 1,
            effective_capacity,
        ],
        np.int32,
    )
    values = np.asarray(
        jnp.asarray(rng.standard_normal((len(records), 512)), jnp.bfloat16)
    )
    padded = _padded_quarter_block(len(records), lanes=16, cores=32)
    adj_ids, adj_words, adj_masks = _pack_adjacent(
        jnp.asarray(records),
        jnp.asarray(values),
        effective_capacity,
        page_size,
        padded,
    )
    nat_ids, nat_words, nat_masks = _pack_native(
        jnp.asarray(records),
        jnp.asarray(values),
        effective_capacity,
        page_size,
    )
    assert adj_ids.shape == (4 * padded,)
    assert adj_words.shape == (4 * padded, 128)
    assert adj_masks.shape == (padded, 128)
    got = _apply_packed(
        original,
        np.asarray(adj_ids),
        np.asarray(adj_words),
        np.asarray(adj_masks),
        offset=2 * shift,
    )
    ref = _apply_packed(
        original,
        np.asarray(nat_ids),
        np.asarray(nat_words),
        np.asarray(nat_masks),
        offset=2 * shift,
    )
    np.testing.assert_array_equal(got, ref)


def test_write_swa_word_pool_rejects_negative_shift():
    raw = jnp.zeros((256, 128), jnp.int32)
    records = jnp.array([64], jnp.int32)
    values = jnp.zeros((1, 512), jnp.bfloat16)
    with pytest.raises(ValueError, match="non-negative"):
        write_swa_word_pool(raw, records, values, page_size=64, shift=-64)


@pytest.mark.tpu_test
@pytest.mark.parametrize("adjacent", [False, True])
@pytest.mark.parametrize("shift", [0, 128])
@pytest.mark.parametrize("banked", [False, True])
def test_publish_shared_word_pool(banked, shift, adjacent):
    if jax.default_backend() != "tpu":
        pytest.skip("SparseCore publication requires TPU")
    page_size, rows = 64, 16384
    rng = np.random.default_rng(17)
    original = rng.integers(-(1 << 31), 1 << 31, (rows, 128), dtype=np.int32)
    last = rows // 2 - 1 - shift
    # Also csa2's contiguous-request contract (`adjacent`): pair 64/65 are
    # neighbours, every other record's partner is absent.
    records = np.array([-1, 0, 63, 64, 65, 67, 70, rows // 4, last], np.int32)
    values = np.asarray(
        jnp.asarray(rng.standard_normal((len(records), 512)), jnp.bfloat16)
    )
    bits = values.view(np.uint16).astype(np.uint32)
    expected = original.copy().view(np.uint32).reshape(-1, 512)
    for record, word in zip(records, bits):
        if record >= page_size:
            # A shift moves each valid record by whole pages.
            record += shift
            half = int(record % 2) * 16
            mask = np.uint32(65535 << half)
            expected[record // 2] = (expected[record // 2] & ~mask) | (word << half)
    expected = expected.view(np.int32).reshape(rows, 128)
    raw = jax.device_put(original)
    if banked:
        raw = (raw[: rows // 2], raw[rows // 2 :])
    compiled = write_swa_word_pool.lower(
        raw,
        jnp.asarray(records),
        jnp.asarray(values),
        page_size=page_size,
        shift=shift,
        adjacent=adjacent,
    ).compile()
    memory = compiled.memory_analysis()
    assert memory.alias_size_in_bytes == original.nbytes
    assert memory.temp_size_in_bytes < original.nbytes
    updated = compiled(raw, jnp.asarray(records), jnp.asarray(values))
    actual = np.concatenate(jax.device_get(updated)) if banked else np.asarray(updated)
    np.testing.assert_array_equal(actual, expected)
    # Adding the page axis must be a bitcast, without a pool-sized HBM copy.
    view = jax.jit(lambda x: swa_word_pages(x, page_size)).lower(updated).compile()
    assert view.memory_analysis().temp_size_in_bytes == 0
    pages = view(updated)
    for bank in pages if banked else (pages,):
        assert bank.shape[1:] == (2 * page_size, 128)
