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
"""Delta uploads of staged block tables.

Every walk the stager serves must hand out exactly the buffer a full upload
would have produced, across decode appends, new and resumed requests, row
moves, swaps and clears, batch shrink and growth, active-column changes, chunk
offsets and group subsets.
"""

from __future__ import annotations

from collections import Counter
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from vllm.utils.math_utils import cdiv

from vllm_torchtpu.layers.core import block_table_delta as btd
from vllm_torchtpu.runner.kernel_block_table import install_kernel_block_tables
from vllm_torchtpu.runner.vllm_v1.worker.block_table import (
    BlockTable,
    MultiGroupBlockTable,
)

MAX_REQS = 8
MAX_BLOCKS = 64


def _tables(block_sizes=(4, 8, 16)) -> list[BlockTable]:
    tables = MultiGroupBlockTable(
        max_num_reqs=MAX_REQS,
        max_num_batched_tokens=64,
        pin_memory=False,
        device=torch.device("cpu"),
        block_sizes=list(block_sizes),
        max_num_blocks=[MAX_BLOCKS] * len(block_sizes),
    )
    return tables.block_tables


def _reference(entries, active_cols, start, num_reqs, padded) -> torch.Tensor:
    """The packed buffer of a full upload, built without the stager."""
    parts = []
    for (_, bt, tnb), cols in zip(entries, active_cols, strict=True):
        region = torch.zeros((padded, tnb), dtype=torch.int32)
        source = bt.get_cpu_tensor()
        region[:num_reqs, :cols] = source[start : start + num_reqs, :cols]
        parts.append(region.reshape(-1))
    return torch.cat(parts)


class _CountingStager(btd.BlockTableDeltaStager):
    """Counts what each walk got: a full upload, a reuse or a delta."""

    def __init__(self) -> None:
        super().__init__()
        self.counts: Counter[str] = Counter()

    def try_stage(self, key, *args):
        layout = self._layouts.get(key)
        before = layout.dev if layout is not None else None
        staged = super().try_stage(key, *args)
        kind = "full" if staged is None else "reuse" if staged is before else "delta"
        self.counts[kind] += 1
        return staged


def _walk(stager, entries, active_cols, start, num_reqs, padded, device="cpu"):
    """One staging walk: a delta when the stager can, else a full upload."""
    key = stager.layout_key(entries, padded, start)
    staged = stager.try_stage(key, entries, active_cols, start, num_reqs, padded)
    if staged is None:
        flat = _reference(entries, active_cols, start, num_reqs, padded)
        staged = flat.to(device)
        stager.record_full(
            key, entries, active_cols, start, num_reqs, padded, flat, staged
        )
    return key, staged


def _assert_walk(stager, entries, active_cols, start, num_reqs, padded, device="cpu"):
    key, staged = _walk(stager, entries, active_cols, start, num_reqs, padded, device)
    want = _reference(entries, active_cols, start, num_reqs, padded)
    assert torch.equal(staged.cpu(), want)
    np.testing.assert_array_equal(stager._layouts[key].mirror, want.numpy())
    return staged


def test_randomized_walks_match_full_upload():
    tables = _tables()
    entries = [(gid, bt, bt.max_num_blocks_per_req) for gid, bt in enumerate(tables)]
    stager = _CountingStager()
    rng = np.random.default_rng(0)
    next_block = [1000, 2000, 3000]
    lens = [0] * MAX_REQS
    num_reqs = 4

    def grow(row, tokens):
        old = lens[row]
        lens[row] = old + tokens
        for g, bt in enumerate(tables):
            new = cdiv(lens[row], bt.block_size) - cdiv(old, bt.block_size)
            bt.append_row(list(range(next_block[g], next_block[g] + new)), row)
            next_block[g] += new

    for row in range(num_reqs):
        grow(row, int(rng.integers(1, 120)))

    for step in range(400):
        op = rng.random()
        if op < 0.70:  # decode: every live request gains a token
            for row in range(num_reqs):
                grow(row, 1)
        elif op < 0.78 and num_reqs < MAX_REQS:  # new request
            row = num_reqs
            num_reqs += 1
            for bt in tables:
                bt.add_row([], row)
            grow(row, int(rng.integers(1, 200)))
        elif op < 0.84 and num_reqs > 1:  # finish the last request
            num_reqs -= 1
            for bt in tables:
                bt.clear_row(num_reqs)
            lens[num_reqs] = 0
        elif op < 0.89 and num_reqs > 1:  # condense: move the last into a hole
            src, dst = num_reqs - 1, int(rng.integers(0, num_reqs - 1))
            for bt in tables:
                bt.move_row(src, dst)
            lens[dst], lens[src] = lens[src], 0
            num_reqs -= 1
        elif op < 0.94 and num_reqs > 1:  # reorder
            a, c = rng.choice(num_reqs, 2, replace=False)
            for bt in tables:
                bt.swap_row(int(a), int(c))
            lens[a], lens[c] = lens[c], lens[a]
        elif num_reqs > 0:  # preempt and resume in place with fresh blocks
            row = int(rng.integers(0, num_reqs))
            for g, bt in enumerate(tables):
                n = cdiv(lens[row], bt.block_size)
                bt.add_row(list(range(next_block[g], next_block[g] + n)), row)
                next_block[g] += n

        padded = 8 if num_reqs > 4 else 4
        start = 1 if step % 7 == 3 and num_reqs > 2 else 0  # a second chunk
        walk = entries[::2] if step % 11 == 5 else entries  # a group subset
        n = num_reqs - start
        longest = max(lens[start : start + n], default=0)
        # Columns past the longest live row stay zeros, in steps of 16 blocks.
        active = [
            min(tnb, 16 * max(1, cdiv(cdiv(longest, bt.block_size), 16)))
            for _, bt, tnb in walk
        ]
        _assert_walk(stager, walk, active, start, n, padded)

    counts = stager.counts
    assert counts["full"] > 0 and counts["delta"] > 0 and counts["reuse"] > 0
    assert counts["delta"] + counts["reuse"] > 3 * counts["full"]


def test_kernel_block_table_appends_are_tracked():
    tables = MultiGroupBlockTable(
        max_num_reqs=MAX_REQS,
        max_num_batched_tokens=64,
        pin_memory=False,
        device=torch.device("cpu"),
        block_sizes=[1024, 256],
        max_num_blocks=[8, 8],
    )
    install_kernel_block_tables(tables, [256, 256])
    entries = [
        (gid, bt, bt.max_num_blocks_per_req)
        for gid, bt in enumerate(tables.block_tables)
    ]
    active = [tnb for _, _, tnb in entries]
    stager = _CountingStager()
    tables.append_row(([1], [5]), 0)
    _assert_walk(stager, entries, active, 0, 1, 2)
    tables.append_row(([2], [6]), 0)  # four kernel blocks per manager block
    _assert_walk(stager, entries, active, 0, 1, 2)
    assert stager.counts == {"full": 1, "delta": 1}


def test_untracked_host_write_is_not_seen():
    # The stager relies on the row mutators being the only writers.
    tables = _tables()
    entries = [(gid, bt, bt.max_num_blocks_per_req) for gid, bt in enumerate(tables)]
    active = [tnb for _, _, tnb in entries]
    stager = _CountingStager()
    for bt in tables:
        bt.append_row([1, 2], 0)
    _walk(stager, entries, active, 0, 1, 2)
    tables[1].get_cpu_tensor()[0, 0] = 77
    _, staged = _walk(stager, entries, active, 0, 1, 2)
    assert not torch.equal(staged, _reference(entries, active, 0, 1, 2))
    assert stager.counts["reuse"] == 1


def test_capacity_overflow_falls_back_to_full(monkeypatch):
    monkeypatch.setattr(btd, "DELTA_CAPACITY", 4)
    tables = _tables()
    entries = [(gid, bt, bt.max_num_blocks_per_req) for gid, bt in enumerate(tables)]
    active = [tnb for _, _, tnb in entries]
    stager = _CountingStager()
    _assert_walk(stager, entries, active, 0, 1, 2)
    for bt in tables:
        bt.append_row([10, 11, 12], 0)  # 9 changed entries > 4
    _assert_walk(stager, entries, active, 0, 1, 2)
    assert stager.counts == {"full": 2}
    for bt in tables:
        bt.append_row([20], 0)  # 3 entries <= 4: delta
    _assert_walk(stager, entries, active, 0, 1, 2)
    assert stager.counts["delta"] == 1


def test_delta_is_padded_to_the_smallest_bucket(monkeypatch):
    sizes = []
    apply = btd._apply_block_table_delta

    def record(staged, update):
        sizes.append(update.shape[1])
        return apply(staged, update)

    monkeypatch.setattr(btd, "_apply_block_table_delta", record)
    tables = _tables()
    entries = [(gid, bt, bt.max_num_blocks_per_req) for gid, bt in enumerate(tables)]
    active = [tnb for _, _, tnb in entries]
    stager = _CountingStager()
    for bt in tables:
        bt.append_row([1, 2], 0)
        bt.append_row([3], 1)
    _assert_walk(stager, entries, active, 0, 2, 2)
    for step, new_blocks in enumerate(([4], list(range(10, 50)), [60])):
        for bt in tables:
            bt.append_row([n + step for n in new_blocks], 0)
        _assert_walk(stager, entries, active, 0, 2, 2)
    assert sizes == [64, 512, 64]

    sizes.clear()
    stager.warm(torch.zeros((8,), dtype=torch.int32))
    assert sizes == list(btd.DELTA_BUCKETS)
    zero = dict(stager._zero_update)
    stager.warm(torch.zeros((8,), dtype=torch.int32))
    assert all(stager._zero_update[k] is v for k, v in zero.items())


def test_layout_lru_eviction_and_tracking_idempotent():
    tables = _tables()
    entries = [(gid, bt, bt.max_num_blocks_per_req) for gid, bt in enumerate(tables)]
    active = [tnb for _, _, tnb in entries]
    stager = _CountingStager()
    for bt in tables:
        bt.append_row([1, 2], 0)
    for padded in range(2, 2 + btd.MAX_LAYOUTS + 1):
        _walk(stager, entries, active, 0, 1, padded)
    assert len(stager._layouts) == btd.MAX_LAYOUTS
    bt = tables[0]
    token = bt._bt_delta_token
    assert btd._ensure_tracked(bt) == token
    assert type(bt).__name__ == "VersionedBlockTable"
    assert btd._versioned_subclass(BlockTable) is type(bt)
    bt.clear()
    assert (bt._row_version > 0).all()


def test_apply_block_table_delta_cpu_and_tpu_dispatch(monkeypatch):
    staged = torch.arange(6, dtype=torch.int32)
    update = torch.tensor([[1, 4, 1], [10, 40, 10]], dtype=torch.int32)
    assert btd._apply_block_table_delta(staged, update).tolist() == [0, 10, 2, 3, 40, 5]
    assert staged.tolist() == list(range(6))  # functional

    calls = []
    monkeypatch.setattr(
        btd, "_apply_block_table_delta_compiled", lambda s, u: calls.append(s) or s
    )
    tpu_like = SimpleNamespace(device=SimpleNamespace(type="tpu"))
    assert btd._apply_block_table_delta(tpu_like, update) is tpu_like
    assert calls == [tpu_like]


def test_record_full_keeps_a_device_copy_and_clones_a_host_copy():
    tables = _tables()
    entries = [(gid, bt, bt.max_num_blocks_per_req) for gid, bt in enumerate(tables)]
    active = [tnb for _, _, tnb in entries]
    stager = _CountingStager()
    key = stager.layout_key(entries, 1, 0)
    flat = torch.zeros((sum(t for _, _, t in entries),), dtype=torch.int32)
    dev = torch.empty_like(flat, device="meta")
    stager.record_full(key, entries, active, 0, 1, 1, flat, dev)
    assert stager._layouts[key].dev is dev
    # A CPU "upload" is the host scratch itself, which the next walk refills.
    stager.record_full(key, entries, active, 0, 1, 1, flat, flat)
    assert stager._layouts[key].dev is not flat


def test_a_walk_outside_its_layout_is_refused():
    tables = _tables()
    entries = [(gid, bt, bt.max_num_blocks_per_req) for gid, bt in enumerate(tables)]
    active = [tnb for _, _, tnb in entries]
    stager = _CountingStager()
    key = stager.layout_key(entries, 2, 0)
    with pytest.raises(AssertionError):
        stager.try_stage(key, entries, [MAX_BLOCKS + 1] * len(entries), 0, 1, 2)
    with pytest.raises(AssertionError):
        stager.try_stage(key, entries, active, 0, 3, 2)


@pytest.mark.tpu_test
def test_walks_on_tpu_match_full_upload(device):
    tables = _tables()
    entries = [(gid, bt, bt.max_num_blocks_per_req) for gid, bt in enumerate(tables)]
    active = [tnb for _, _, tnb in entries]
    stager = _CountingStager()
    for row in range(3):
        for bt in tables:
            bt.append_row([10 * row + 1], row)
    staged = _assert_walk(stager, entries, active, 0, 3, 4, device)
    stager.warm(staged)
    for step in range(3):  # 3, 90, then 3 entries: buckets 64, 512, 64
        count = 30 if step == 1 else 1
        for bt in tables:
            bt.append_row(list(range(100 * step, 100 * step + count)), 0)
        assert _assert_walk(stager, entries, active, 0, 3, 4, device) is not staged
    assert stager.counts["delta"] == 3
