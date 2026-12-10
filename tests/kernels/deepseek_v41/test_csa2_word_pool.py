# SPDX-License-Identifier: Apache-2.0
"""SWA publication preserves the shared 128-word pool and unrelated records."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.kernels.mla.paged_swa import swa_word_pages, write_swa_word_pool


@pytest.mark.parametrize("banked", [False, True])
@pytest.mark.parametrize("wide", [False, True])
def test_publish_shared_word_pool(banked, wide):
    """``wide`` publishes more records than the TensorCore writer takes, so
    the SparseCore writer runs."""
    if jax.default_backend() != "tpu":
        pytest.skip("SparseCore publication requires TPU")
    page_size, rows = 64, 16384
    rng = np.random.default_rng(17)
    original = rng.integers(-(1 << 31), 1 << 31, (rows, 128), dtype=np.int32)
    records = np.array([-1, 0, 63, 64, 65, 67, 70, rows // 4, rows // 2 - 1], np.int32)
    if wide:
        records = np.concatenate((records, 100 + np.arange(64, dtype=np.int32)))
    values = np.asarray(
        jnp.asarray(rng.standard_normal((len(records), 512)), jnp.bfloat16)
    )
    bits = values.view(np.uint16).astype(np.uint32)
    expected = original.copy().view(np.uint32).reshape(-1, 512)
    for record, word in zip(records, bits):
        if record >= page_size:
            shift = int(record % 2) * 16
            mask = np.uint32(65535 << shift)
            expected[record // 2] = (expected[record // 2] & ~mask) | (word << shift)
    expected = expected.view(np.int32).reshape(rows, 128)
    raw = jax.device_put(original)
    if banked:
        raw = (raw[: rows // 2], raw[rows // 2 :])
    compiled = write_swa_word_pool.lower(
        raw, jnp.asarray(records), jnp.asarray(values), page_size=page_size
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


_CASES = ["decode", "null_page", "bounds", "duplicates", "random"]


def _plan_records(case, capacity, rng):
    if case == "decode":  # one request's six consecutive rows, then padding
        return np.array([200, 201, 202, 203, 204, 205] + [-1] * 10, np.int32)
    if case == "null_page":  # rows of the null page are dropped at row offset 0 only
        return np.array(
            [3, 4, 5, 130, 131, -1, 64, 65, 2, 9, -1, 66, 1, 0, 70, 71], np.int32
        )
    if case == "bounds":  # rows a shift moves across the pool's end
        top = capacity - 64
        return np.array([top + 1, top, top + 63, 96, -1, 97, 1000, 1001] * 2, np.int32)
    if case == "duplicates":
        return np.array([300, 300, 301, 303, 303, -1, 64, 64] * 2, np.int32)
    records = 64 + rng.permutation(capacity - 128)[:44].astype(np.int32)  # not 8k
    records[::7] = -1
    return records


def _emulate_publish(pool, ids, words, masks):
    pool = pool.copy()
    for row, record in enumerate(np.asarray(ids)):
        if record >= 0:
            mask = np.asarray(masks)[row % len(masks)]
            pool[record] = (pool[record] & ~mask) | np.asarray(words)[row]
    return pool


def _emulate_planned(pool, plan, group, shift, values, page_size, capacity):
    """What the SparseCore planned writer does with ``plan``, slot by slot."""
    from vllm_torchtpu.kernels.mla import paged_swa

    pool = pool.copy()
    slots = paged_swa.swa_plan_slots(values.shape[0])
    rows = np.asarray(plan.rows).reshape(-1, 3, slots)[group]
    masks = np.asarray(plan.masks).reshape(-1, slots, 128)[group]
    bits = np.asarray(paged_swa._value_rows(values))
    # The writer skips a block of `lanes` slots on its first value row.
    lanes = paged_swa.pltpu.get_tpu_info().sparse_core.num_lanes
    skipped = np.repeat(rows[1, ::lanes] < 0, lanes)
    assert ((rows[1:] < 0) == skipped).all()
    for (row, low, high), mask, skip in zip(rows.T, masks, skipped):
        for segment in range(4):
            moved = row + segment + 2 * shift
            if skip or row < 0 or not 2 * page_size <= moved < 2 * capacity:
                continue
            word = bits[low + 8 * segment] | (bits[high + 8 * segment] << 16)
            pool[moved] = (pool[moved] & ~mask) | (word & mask)
    return pool


@pytest.mark.parametrize(
    "case", ["decode", "null_page", "bounds", "duplicates", "random"]
)
@pytest.mark.parametrize("shift", [0, 64, 192, -64])
def test_publish_plan_matches_shifted_native(monkeypatch, case, shift):
    """A plan of base records publishes exactly what the native pack publishes
    for the same records shifted by whole pages, as attention shifts them."""
    from types import SimpleNamespace

    from vllm_torchtpu.kernels.mla import paged_swa

    sparse_core = SimpleNamespace(num_lanes=16, num_cores=2, num_subcores=16)
    monkeypatch.setattr(
        paged_swa.pltpu,
        "get_tpu_info",
        lambda: SimpleNamespace(sparse_core=sparse_core),
    )
    capacity, page_size = 4096, 64
    rng = np.random.default_rng([len(case), shift % 4096])
    records = _plan_records(case, capacity, rng)
    bits = rng.integers(0, 1 << 16, (records.size, 512), dtype=np.uint16)
    values = jnp.asarray(bits.view(jnp.bfloat16))
    pool = rng.integers(-(1 << 31), 1 << 31, (2 * capacity, 128), dtype=np.int32)

    shifted = jnp.asarray(np.where(records >= 0, records + shift, records))
    native = paged_swa._pack_native(shifted, values, capacity, page_size)
    # The plan's other group holds another table's records, as attention batches
    # every SWA group of a stage into one plan.
    other = np.where(records >= 0, (records + 640) % capacity, records)
    plan = paged_swa.swa_publish_plan(jnp.asarray(np.stack((other, records))))
    assert plan.masks.shape[0] % (2 * 128) == 0
    np.testing.assert_array_equal(
        _emulate_planned(pool, plan, 1, shift, values, page_size, capacity),
        _emulate_publish(pool, *native),
    )


@pytest.mark.parametrize("case", _CASES)
@pytest.mark.parametrize("banked", [False, True])
def test_tensorcore_publish_matches_native(case, banked):
    """The TensorCore writer of small unplanned publishes merges the packed
    rows exactly as the SparseCore writer does, across bank boundaries."""
    from vllm_torchtpu.kernels.mla import paged_swa

    capacity, page_size = 4096, 64
    rng = np.random.default_rng([_CASES.index(case), 7])
    records = _plan_records(case, capacity, rng)
    assert records.size <= paged_swa.TC_PUBLISH_MAX_RECORDS
    bits = rng.integers(0, 1 << 16, (records.size, 512), dtype=np.uint16)
    values = jnp.asarray(bits.view(jnp.bfloat16))
    pool = rng.integers(-(1 << 31), 1 << 31, (2 * capacity, 128), dtype=np.int32)
    native = paged_swa._pack_native(jnp.asarray(records), values, capacity, page_size)
    raw = jnp.asarray(pool)
    banks = (raw[:capacity], raw[capacity:]) if banked else (raw,)
    updated = paged_swa._publish_packed_tc(
        banks, *native, banks if banked else raw, interpret=True
    )
    actual = np.concatenate(updated) if banked else np.asarray(updated)
    np.testing.assert_array_equal(actual, _emulate_publish(pool, *native))


@pytest.mark.parametrize(
    "case", ["decode", "null_page", "bounds", "duplicates", "random"]
)
def test_rank_sort_matches_the_argsort(monkeypatch, case):
    """Up to rank_sort.RANK_SORT_MAX the native pack and the publish plan order
    records by their stable rank; every output equals the argsort path's,
    value bits (NaN and -0 patterns among them) included, and so does the
    pack built at the publish's padded size."""
    from types import SimpleNamespace

    from vllm_torchtpu.kernels import rank_sort
    from vllm_torchtpu.kernels.mla import paged_swa

    sparse_core = SimpleNamespace(num_lanes=16, num_cores=2, num_subcores=16)
    monkeypatch.setattr(
        paged_swa.pltpu,
        "get_tpu_info",
        lambda: SimpleNamespace(sparse_core=sparse_core),
    )
    capacity, page_size = 4096, 64
    rng = np.random.default_rng(len(case))
    records = _plan_records(case, capacity, rng)
    assert records.size <= rank_sort.RANK_SORT_MAX
    bits = rng.integers(0, 1 << 16, (records.size, 512), dtype=np.uint16)
    values = jnp.asarray(bits.view(jnp.bfloat16))
    groups = jnp.asarray(np.stack((records, np.roll(records, 3))))

    slots = 128  # the publish's 512-row padding (16 lanes x 32 workers) / 4

    def outputs():
        native = paged_swa._pack_native(
            jnp.asarray(records), values, capacity, page_size
        )
        padded = paged_swa._pack_native(
            jnp.asarray(records), values, capacity, page_size, slots=slots
        )
        rows = 4 * slots - padded[0].size
        padded = (
            jnp.pad(padded[0], (0, rows), constant_values=-1),
            *(jnp.pad(x, ((0, rows), (0, 0))) for x in padded[1:]),
        )
        plan = paged_swa.swa_publish_plan(groups)
        return [np.asarray(x) for x in (*native, *padded, *plan)]

    ranked = outputs()
    monkeypatch.setattr(rank_sort, "RANK_SORT_MAX", 0)
    for got, want in zip(ranked, outputs(), strict=True):
        np.testing.assert_array_equal(got, want)


@pytest.mark.parametrize("banked", [False, True])
@pytest.mark.parametrize("shift", [0, 128])
@pytest.mark.parametrize("every_pattern", [False, True])
@pytest.mark.parametrize("words", [False, True])
def test_planned_publish_matches_word_pool(banked, shift, every_pattern, words):
    if jax.default_backend() != "tpu":
        pytest.skip("SparseCore publication requires TPU")
    from vllm_torchtpu.kernels.mla.paged_swa import (
        swa_publish_plan,
        write_swa_word_pool_planned,
    )

    page_size, rows = 64, 16384
    rng = np.random.default_rng(23)
    original = rng.integers(-(1 << 31), 1 << 31, (rows, 128), dtype=np.int32)
    records = np.array(
        [-1, 0, 63, 64, 65, 67, 70, rows // 4, rows // 2 - 65, 5, -1, 300, 301, 302],
        np.int32,
    )
    values = jnp.asarray(rng.standard_normal((len(records), 512)), jnp.bfloat16)
    if every_pattern:  # all 2^16 BF16 bit patterns, NaNs and denormals included
        records = np.arange(64, 192, dtype=np.int32)
        bits = np.arange(1 << 16, dtype=np.uint32).astype(np.uint16)
        values = jnp.asarray(bits.reshape(128, 512).view(jnp.bfloat16))
    shifted = jnp.asarray(np.where(records >= 0, records + shift, records))

    def pool():
        raw = jax.device_put(original)
        return (raw[: rows // 2], raw[rows // 2 :]) if banked else raw

    expected = write_swa_word_pool(pool(), shifted, values, page_size=page_size)
    # Group 1 of a two-group plan, as attention plans a stage's SWA groups.
    other = np.where(records >= 0, rows // 2 - 1 - records, records)
    plan = jax.jit(swa_publish_plan)(jnp.asarray(np.stack((other, records))))
    if words:  # qa_rope's kv_words form of the same device values
        values = jax.lax.bitcast_convert_type(values, jnp.uint16).astype(jnp.int32)
    actual = write_swa_word_pool_planned(
        pool(), shifted, values, plan, group=1, shift=shift, page_size=page_size
    )
    if banked:
        expected, actual = np.concatenate(expected), np.concatenate(actual)
    np.testing.assert_array_equal(np.asarray(actual), np.asarray(expected))
