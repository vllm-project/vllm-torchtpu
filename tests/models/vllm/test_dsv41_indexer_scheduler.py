# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Slot capacities, stale plans and the metadata fed to each indexer."""

import numpy as np
import pytest
import torch

from vllm_torchtpu.kernels.deepseek_v41.index_selection import grouped_decode
from vllm_torchtpu.models.vllm.deepseek_v41.v2 import indexer_scheduler as scheduler

CPU = torch.device("cpu")


def check_plans(plans, counts, bucket):
    _, slots = grouped_decode.slot_layout(bucket)
    original = np.r_[0, np.cumsum(counts)]
    for bounds in plans.numpy():
        assert bounds[0] == 0 and bounds[-1] == sum(counts)
        sizes = np.diff(bounds)
        assert len(sizes) == slots
        assert np.all((sizes >= 0) & (sizes <= bucket))
        assert set(bounds) <= set(original)


def test_previous_step_plan_and_projection():
    host = scheduler.IndexerScheduler()
    lengths = (1 << 20,) * 12 + (4096,) * 36
    bounds = tuple(range(0, 289, 6))
    first = host.advance(lengths, bounds, 288, CPU)
    assert first.tolist() == [[0, 96, 192, 288, 288]] * 2
    check_plans(first, [6] * 48, 288)
    second = host.advance(tuple(reversed(lengths)), bounds, 288, CPU)
    assert second[1].tolist() == [0, 48, 144, 240, 288]
    # L20 uses the reversed lengths on step three.
    third = host.advance(lengths, bounds, 288, CPU)
    assert third[0].tolist() == [0, 48, 144, 240, 288]
    assert third[1].tolist() == [0, 192, 216, 264, 288]
    assert host.replay(bounds, 288, CPU) is third
    for n in (16, 32, 48, 64):
        counts = [1 + i % 6 for i in range(n)]
        offsets = tuple(np.r_[0, np.cumsum(counts)]) + (sum(counts),)
        batch_lengths = tuple(np.resize(lengths, n))
        check_plans(host.replay(offsets, 6 * n, CPU), counts, 6 * n)
        check_plans(host.advance(batch_lengths, offsets, 6 * n, CPU), counts, 6 * n)
        compact = offsets[: n + 1]
        check_plans(host.replay(compact, 6 * n, CPU), counts, 6 * n)
        check_plans(host.advance(batch_lengths, compact, 6 * n, CPU), counts, 6 * n)
    assert host.advance(None, None, 288, CPU) is None
    assert host.advance(lengths, bounds, 288, CPU).equal(first)


def test_candidate_cuts_use_request_indices(monkeypatch):
    monkeypatch.setattr(scheduler, "_cut_profiles", lambda _: np.array([[0.5]]))
    host = scheduler.IndexerScheduler()
    counts = [1] * 8 + [5] * 8
    offsets = tuple(np.r_[0, np.cumsum(counts)])
    lengths = [4096] * len(counts)
    host.advance(lengths, offsets, 96, CPU)
    plans = host.advance(lengths, offsets, 96, CPU)
    assert plans.tolist() == [[0, 8, 48]] * 2


def test_candidates_can_schedule_two_chunks_as_one_group():
    _, slots = grouped_decode.slot_layout(288)
    cuts = scheduler._candidate_cuts(48, slots, 16)
    assert [0, 32, 40, 48, 48] in cuts.tolist()


def test_same_requests_use_new_slot_count_when_bucket_changes():
    host = scheduler.IndexerScheduler()
    counts = [6] * 16
    offsets = tuple(np.r_[0, np.cumsum(counts)])
    lengths = [4096] * len(counts)
    before = host.advance(lengths, offsets, 96, CPU)
    after = host.replay(offsets, 192, CPU)
    check_plans(before, counts, 96)
    check_plans(after, counts, 192)
    assert host.advance(lengths, offsets, 192, CPU).equal(after)


@pytest.mark.parametrize(
    "bounds,rows",
    [
        ((0, 7, 8), 96),
        ((0,) * 49, 288),
        (tuple(range(49)), 512),
        (tuple(range(0, 193, 6)), 96),
    ],
)
def test_skip_unsupported_decode(bounds, rows):
    host = scheduler.IndexerScheduler()
    assert host.advance((4096,) * 48, bounds, rows, CPU) is None
    assert host.pending is None


@pytest.mark.parametrize("publish", [0, 2048])
@pytest.mark.parametrize(
    "n,slots,rows",
    [(16, 16, 96), (16, 48, 192), (32, 48, 192), (48, 64, 288), (64, 64, 384)],
)
def test_indexer_uses_runner_bucket(monkeypatch, n, slots, rows, publish):
    from types import SimpleNamespace

    from vllm_torchtpu.models.vllm.deepseek_v41.v2 import sparse_mqa_indexer

    counts = [1 + i % 6 for i in range(n)]
    offsets = torch.tensor(
        (0, *np.cumsum(counts), *([sum(counts)] * (slots - n))), dtype=torch.int32
    )
    plans = scheduler.IndexerScheduler().advance(
        [4096] * n, offsets.tolist(), rows, CPU
    )
    assert plans is not None
    requests = torch.tensor(np.repeat(np.arange(n), counts), dtype=torch.int32)
    requests = torch.nn.functional.pad(requests, (0, rows - requests.numel()), value=-1)
    query = torch.arange(rows, dtype=torch.int32)
    page_table = torch.arange(slots, dtype=torch.int32)[:, None]
    lengths = query + 512
    candidates = torch.empty((rows, publish), dtype=torch.int32)

    def capture(
        q,
        banks,
        table,
        w,
        lens,
        candidates,
        r,
        bmax,
        bounds,
        layout,
        topk,
        block_size,
        write,
        sparse,
        unordered,
        width,
        plan,
    ):
        for value, original in (
            (q, query),
            (w, query),
            (lens, lengths),
            (r, requests),
            (table, page_table),
            (bounds, offsets),
        ):
            assert (
                value.shape == original.shape
                and value.data_ptr() == original.data_ptr()
            )
        assert torch.equal(plan, plans[int(bool(publish))])
        assert plan[-1].item() == sum(counts)
        return q[:, None].expand(-1, 512), torch.zeros_like(candidates)

    monkeypatch.setitem(sparse_mqa_indexer._ops, "select", capture)
    op = sparse_mqa_indexer.SparseMQAIndexer(
        SimpleNamespace(prefix=""),
        512,
        candidates if publish else None,
        8,
        candidate_source_layer=None,
        candidate_write=bool(publish),
    )
    selected, published = op(
        query,
        query,
        SimpleNamespace(banks=(), _layout_args=lambda: (48, 257, 0, 256)),
        page_table,
        lengths,
        requests,
        candidates=candidates,
        unordered=True,
        batch_max=torch.tensor(4096),
        score_width=(1 << 20) if publish else (1 << 19),
        stage_cache={"indexer_group_plans": plans},
        query_start_loc=offsets,
    )
    assert selected.shape == (rows, 512) and torch.equal(selected[:, 0], query)
    assert published.shape == candidates.shape
    if not publish:
        assert published is candidates
