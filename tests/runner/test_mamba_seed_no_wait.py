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
"""Mamba state seed copies at a column edge predicated on device
(TPU_MAMBA_SEED_NO_WAIT), on CPU.

Under async speculative decoding a request whose optimistic positions span a
state-block edge crosses it or not depending on the previous step's
acceptance. The default path waits for that step's sampled tokens; the flag
predicates the seed copy on the device-resident rejected count instead. Both
must leave the pools, the read offsets and the recorded state columns the
same, step after step.
"""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

import vllm_torchtpu.runner.tpu_runner as runner_mod
from vllm_torchtpu.runner.tpu_runner import TPUModelRunner
from vllm_torchtpu.runner.tpu_runner_async_output import (
    INVALID_TOKEN_ID,
    AsyncPreResults,
    AsyncTPUCopyState,
)

STRIDE = 8
WINDOW = 4
NUM_BLOCKS = 48
REQS = ["a", "b", "c", "d", "e"]
# One block-table row per request, 8 columns each.
ROWS = {r: list(range(1 + 8 * i, 9 + 8 * i)) for i, r in enumerate(REQS)}
# Step 1: optimistic last positions. a-d span the edge at 16 (column 2) with
# 3 drafts from the previous step; e was not in it and crosses outright.
END_1 = {"a": 17, "b": 18, "c": 16, "d": 17, "e": 20}
# Previous step's rejected drafts: a and d still cross, b and c do not.
REJECTED = {"a": 0, "b": 3, "c": 2, "d": 1}
END_2 = {r: 21 for r in REQS}


class _Event:
    def __init__(self):
        self.waits = 0

    def synchronize(self):
        self.waits += 1


def _previous() -> tuple[AsyncPreResults, _Event]:
    tokens = torch.full((4, 4), INVALID_TOKEN_ID, dtype=torch.int32)
    for i, r in enumerate(["a", "b", "c", "d"]):
        tokens[i, : 4 - REJECTED[r]] = 100 + i
    event = _Event()
    copy_state = AsyncTPUCopyState(
        chunks_cpu=[tokens], chunk_real_lens=[4], copy_ready_event=event
    )
    previous = AsyncPreResults(
        req_ids=["a", "b", "c", "d"],
        next_tokens_tpu=torch.zeros(16, dtype=torch.int32),
        request_seq_lens=[],
        discard_sampled_tokens_req_indices=[],
        req_id_to_index_copy={"a": 0, "b": 1, "c": 2, "d": 3},
        copy_state=copy_state,
        spec_decode_num_rejected_tokens=torch.tensor(
            [REJECTED[r] for r in ["a", "b", "c", "d"]], dtype=torch.int32
        ),
        num_draft_per_req={0: 3, 1: 3, 2: 3, 3: 3},
    )
    return previous, event


def _fake() -> SimpleNamespace:
    table = torch.zeros((16, 8), dtype=torch.int32)
    for i, r in enumerate(REQS):
        table[i] = torch.tensor(ROWS[r], dtype=torch.int32)
    pool = torch.arange(NUM_BLOCKS, dtype=torch.float32).unsqueeze(1).repeat(1, 4)
    # Nonzero everywhere but the null block, so a stray reset shows.
    read_offsets = torch.ones(NUM_BLOCKS, dtype=torch.int32)
    read_offsets[0] = 0
    for i, r in enumerate(REQS):
        read_offsets[ROWS[r][1]] = (i + 1) % WINDOW
    ns = SimpleNamespace(
        requests={r: object() for r in REQS},
        _mamba_copy_plan=[(1, [pool])],
        scheduler_config=SimpleNamespace(async_scheduling=True),
        speculative_config=SimpleNamespace(num_speculative_tokens=3),
        _pre_async_results=None,
        _mamba_state_pos={r: 1 for r in REQS},
        _mamba_pending_cols={},
        _mamba_offset_seeded=set(REQS),
        _mamba_state_block_size=STRIDE,
        _pool_block_split=1,
        bm_pool_layout=None,
        _mamba_ckpt_window=WINDOW,
        _adaptive_verification=None,
        device="cpu",
        mamba_slot_read_offsets=read_offsets,
        _pending_mamba_state_copies=[],
        _unfenced_h2d_sources=[],
        _registered_h2d_sources=set(),
        input_batch=SimpleNamespace(
            num_computed_tokens_cpu=np.zeros(16, dtype=np.int64),
            req_ids=list(REQS) + [None] * (16 - len(REQS)),
            block_table=[None, SimpleNamespace(get_cpu_tensor=lambda: table)],
        ),
    )
    ns._bucket_len = TPUModelRunner._bucket_len
    ns._pad_to_bucket = TPUModelRunner._pad_to_bucket
    for name in (
        "_pad_dev_to_bucket",
        "_expand_pool_split",
        "_spec_seed_sources",
        "_copy_mamba_state_blocks",
        "_flush_mamba_state_seed_copies",
        "_seed_crossings_on_device",
        "_seed_keep_mask",
    ):
        setattr(ns, name, getattr(TPUModelRunner, name).__get__(ns))
    return ns


def _step(fake, ends, previous):
    fake._pre_async_results = previous
    scheduled = 4
    for i, r in enumerate(REQS):
        fake.input_batch.num_computed_tokens_cpu[i] = ends[r] - scheduled + 1
    sched = SimpleNamespace(num_scheduled_tokens={r: scheduled for r in REQS})
    TPUModelRunner._collect_mamba_state_seed_copies(fake, sched, 0, len(REQS))
    fake._flush_mamba_state_seed_copies()


@pytest.fixture(autouse=True)
def _cpu_copy(monkeypatch):
    def copy(raws, src, dst):
        for raw in raws:
            raw[dst.long()] = raw[src.long()].clone()

    monkeypatch.setattr(runner_mod, "copy_mamba_state_blocks", copy)


def _snapshot(fake):
    return (
        fake._mamba_copy_plan[0][1][0].clone(),
        fake.mamba_slot_read_offsets.clone(),
    )


def _run(monkeypatch, no_wait: bool, invalidate: str | None = None):
    if no_wait:
        monkeypatch.setenv("TPU_MAMBA_SEED_NO_WAIT", "1")
    else:
        monkeypatch.delenv("TPU_MAMBA_SEED_NO_WAIT", raising=False)
    fake = _fake()
    previous, event = _previous()
    _step(fake, END_1, previous)
    step1 = SimpleNamespace(
        waits=event.waits,
        pending=sorted(fake._mamba_pending_cols),
        state=_snapshot(fake),
    )
    if invalidate is not None:
        # What _update_states does for a finished, preempted or resumed request.
        fake._mamba_state_pos.pop(invalidate)
    _step(fake, END_2, None)
    return fake, step1


def test_predicated_seed_copies_match_the_waiting_path(monkeypatch):
    ref, ref_1 = _run(monkeypatch, no_wait=False)
    got, got_1 = _run(monkeypatch, no_wait=True)
    assert ref_1.waits == 1 and ref_1.pending == []
    # The predicated step reads no host copy of the previous step's tokens.
    assert got_1.waits == 0 and got_1.pending == ["a", "b", "c", "d"]
    # Same pools and read offsets when each step's forward would read them.
    initial = _snapshot(_fake())
    for got_t, ref_t, init_t in zip(got_1.state, ref_1.state, initial):
        assert torch.equal(got_t, ref_t)
        assert not torch.equal(ref_t, init_t)
    for got_t, ref_t in zip(_snapshot(got), _snapshot(ref)):
        assert torch.equal(got_t, ref_t)
    assert got._mamba_pending_cols == {}
    assert got._mamba_state_pos == ref._mamba_state_pos == {r: 2 for r in REQS}


def test_step_one_columns_follow_the_device_decision(monkeypatch):
    monkeypatch.setenv("TPU_MAMBA_SEED_NO_WAIT", "1")
    fake = _fake()
    previous, _ = _previous()
    _step(fake, END_1, previous)
    resolved = {r: p.resolve() for r, p in fake._mamba_pending_cols.items()}
    assert resolved == {"a": 2, "b": 1, "c": 1, "d": 2}
    assert fake._mamba_state_pos["e"] == 2


def test_invalidated_request_drops_its_pending_column(monkeypatch):
    got, _ = _run(monkeypatch, no_wait=True, invalidate="b")
    ref, _ = _run(monkeypatch, no_wait=False, invalidate="b")
    assert got._mamba_pending_cols == {}
    assert got._mamba_state_pos == ref._mamba_state_pos


@pytest.mark.parametrize(
    "change",
    ["two_chunks", "adaptive", "no_offsets", "window_1"],
)
def test_waits_where_host_and_device_counts_may_differ(monkeypatch, change):
    monkeypatch.setenv("TPU_MAMBA_SEED_NO_WAIT", "1")
    fake = _fake()
    previous, event = _previous()
    if change == "two_chunks":
        previous.copy_state.chunk_real_lens = [2, 2]
        previous.copy_state.chunks_cpu = [
            previous.copy_state.chunks_cpu[0][:2],
            previous.copy_state.chunks_cpu[0][2:],
        ]
    elif change == "adaptive":
        fake._adaptive_verification = object()
    elif change == "no_offsets":
        fake.mamba_slot_read_offsets = None
    else:
        fake._mamba_ckpt_window = 1
    _step(fake, END_1, previous)
    assert event.waits == 1
    assert fake._mamba_pending_cols == {}
