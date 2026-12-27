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
"""Block verification under TPU_SPEC_VERIFY_ROW_SPLIT: each TP rank runs the
per-row vocabulary work on its block of the rows, and the all-gathered result
equals the unsplit one bit for bit, with and without a draft distribution.

Runs the eager impl on CPU, one thread per rank, with the TP all-gather
emulated by a barrier that returns every rank's block in rank order."""

import threading
from types import SimpleNamespace
from unittest import mock

import pytest
import torch

from vllm_torchtpu.distributed import pallas_all_reduce
from vllm_torchtpu.layers.adapter.sample import rejection_sampler as rs
from tests.spec_decode.test_verify_row_split import _batch


def _block_batch(seed, with_q, vocab=256):
    batch = _batch(seed, synthetic=False, vocab=vocab)
    del batch["synthetic_conditional_rates"], batch["synthetic_mode"]
    if with_q:
        g = torch.Generator().manual_seed(100 + seed)
        q = torch.softmax(torch.randn(batch["target_logits"].shape, generator=g) * 2, -1)
        # Put real mass on the drafted tokens, as a sampling drafter would.
        ids = batch["draft_token_ids"].clamp(min=0).to(torch.int64)
        q.scatter_(-1, ids.unsqueeze(-1), 0.5)
        batch["draft_probs"] = q / q.sum(-1, keepdim=True)
    return batch


def _split_run(batch, tp, shift=0):
    """Every rank's output under the split; ``shift`` != 0 makes each rank
    compute another rank's block (positive control)."""
    slots: dict[int, torch.Tensor] = {}
    barrier = threading.Barrier(tp)
    local = threading.local()

    def gather(x, dim=0):
        slots[local.rank] = x.clone()
        barrier.wait()
        out = torch.cat([slots[r] for r in range(tp)], dim=dim)
        barrier.wait()
        return out

    outs: list[torch.Tensor | None] = [None] * tp
    errors: list[BaseException] = []

    def run(r):
        local.rank = r
        try:
            outs[r] = rs._block_rejection_sample_with_segment_impl(
                **batch,
                row_split_rank=torch.tensor([(r + shift) % tp], dtype=torch.int32),
                row_split_tp=tp,
            )
        except BaseException as e:  # noqa: BLE001
            errors.append(e)
            barrier.abort()

    with mock.patch.object(pallas_all_reduce, "tp_all_gather", gather):
        threads = [threading.Thread(target=run, args=(r,)) for r in range(tp)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
    if errors:
        raise errors[0]
    return outs


@pytest.mark.parametrize("with_q", [False, True], ids=["onehot", "q"])
@pytest.mark.parametrize("tp", [2, 4])
@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_block_row_split_matches_unsplit(with_q, tp, seed):
    batch = _block_batch(seed, with_q)
    expected = rs._block_rejection_sample_with_segment_impl(**batch)
    for out in _split_run(batch, tp):
        assert torch.equal(out, expected)


def test_block_row_split_fault_is_caught():
    """Positive control: ranks computing the wrong blocks change the tokens."""
    changed = False
    for seed in range(4):
        batch = _block_batch(seed, True)
        expected = rs._block_rejection_sample_with_segment_impl(**batch)
        outs = _split_run(batch, 4, shift=1)
        changed |= not all(torch.equal(o, expected) for o in outs)
    assert changed


def test_block_mode_row_split_takes_q():
    """Both block and standard verify split with a draft distribution (q is
    split with the rows since the standard path carries it)."""
    sampler = rs.RejectionSampler(
        SimpleNamespace(
            rejection_sample_method="block",
            synthetic_acceptance_rates=None,
            num_speculative_tokens=3,
        )
    )
    assert sampler.block_mode
    rank = torch.tensor([1], dtype=torch.int32)
    sampler.verify_row_split = (rank, 4)
    logits = torch.zeros(12, 8)
    assert sampler._row_split_args(logits, torch.zeros(12, 8)) == (rank, 4)
    sampler.block_mode = False
    assert sampler._row_split_args(logits, torch.zeros(12, 8)) == (rank, 4)


def _split_run_local_q(batch, tp):
    """Like `_split_run`, but each rank receives only its row block of q
    (``draft_probs_split``), as the vocab-shard all-to-all delivers it."""
    slots: dict[int, torch.Tensor] = {}
    barrier = threading.Barrier(tp)
    local = threading.local()
    per_rank = batch["target_logits"].shape[0] // tp

    def gather(x, dim=0):
        slots[local.rank] = x.clone()
        barrier.wait()
        out = torch.cat([slots[r] for r in range(tp)], dim=dim)
        barrier.wait()
        return out

    outs: list[torch.Tensor | None] = [None] * tp
    errors: list[BaseException] = []

    def run(r):
        local.rank = r
        mine = dict(batch)
        mine["draft_probs"] = batch["draft_probs"][r * per_rank : (r + 1) * per_rank]
        try:
            outs[r] = rs._block_rejection_sample_with_segment_impl(
                **mine,
                row_split_rank=torch.tensor([r], dtype=torch.int32),
                row_split_tp=tp,
                draft_probs_split=True,
            )
        except BaseException as e:  # noqa: BLE001
            errors.append(e)
            barrier.abort()

    with mock.patch.object(pallas_all_reduce, "tp_all_gather", gather):
        threads = [threading.Thread(target=run, args=(r,)) for r in range(tp)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
    if errors:
        raise errors[0]
    return outs


@pytest.mark.parametrize("tp", [2, 4])
@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_block_row_split_with_local_q_matches_unsplit(tp, seed):
    batch = _block_batch(seed, True)
    expected = rs._block_rejection_sample_with_segment_impl(**batch)
    for out in _split_run_local_q(batch, tp):
        assert torch.equal(out, expected)


def test_forward_rejects_misshaped_split_q():
    sampler = rs.RejectionSampler(
        SimpleNamespace(
            rejection_sample_method="block",
            synthetic_acceptance_rates=None,
            num_speculative_tokens=3,
        )
    )
    batch = _block_batch(0, True)
    with pytest.raises(ValueError):
        sampler(
            draft_token_ids=batch["draft_token_ids"],
            num_draft_tokens=batch["num_draft_tokens"],
            target_logits=batch["target_logits"],
            bonus_token_ids=batch["bonus_token_ids"],
            segment_ids=batch["segment_ids"],
            group_indices=batch["group_indices"],
            max_draft_tokens=batch["max_draft_tokens"],
            temperatures=batch["temperatures"],
            top_k=batch["top_k"],
            top_p=batch["top_p"],
            accept_u=batch["accept_u"],
            recover_u=batch["recover_u"],
            do_sampling=True,
            draft_probs=batch["draft_probs"],
            draft_probs_split=True,  # no row split configured
        )


def _split_run_target_block(batch, tp, shift=0, q_block=False):
    """Block verify with each rank handed only its row block of the target
    logits (``target_logits_split``, spec_verify_logit_rows) and, with
    ``q_block``, of q; recover_u stays full. ``shift``: rank r gets logits
    block (r + shift) % tp (fault control)."""
    slots: dict[int, torch.Tensor] = {}
    barrier = threading.Barrier(tp)
    local = threading.local()
    per = batch["target_logits"].shape[0] // tp

    def gather(x, dim=0):
        slots[local.rank] = x.clone()
        barrier.wait()
        out = torch.cat([slots[r] for r in range(tp)], dim=dim)
        barrier.wait()
        return out

    outs: list[torch.Tensor | None] = [None] * tp
    errors: list[BaseException] = []

    def run(r):
        local.rank = r
        b = (r + shift) % tp
        mine = dict(batch, target_logits=batch["target_logits"][b * per : (b + 1) * per])
        if q_block:
            mine["draft_probs"] = batch["draft_probs"][r * per : (r + 1) * per]
        try:
            outs[r] = rs._block_rejection_sample_with_segment_impl(
                **mine,
                row_split_rank=torch.tensor([r], dtype=torch.int32),
                row_split_tp=tp,
                draft_probs_split=q_block,
                target_logits_split=True,
            )
        except BaseException as e:  # noqa: BLE001
            errors.append(e)
            barrier.abort()

    with mock.patch.object(pallas_all_reduce, "tp_all_gather", gather):
        threads = [threading.Thread(target=run, args=(r,)) for r in range(tp)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
    if errors:
        raise errors[0]
    return outs


@pytest.mark.parametrize("q", ["onehot", "full", "block"])
@pytest.mark.parametrize("tp", [2, 4])
@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_block_row_split_with_target_block_matches_unsplit(q, tp, seed):
    """Equivalence (fixed seed): block verify on per-rank target row blocks
    (spec_verify_logit_rows) returns the unsplit tokens on every rank."""
    batch = _block_batch(seed, q != "onehot")
    expected = rs._block_rejection_sample_with_segment_impl(**batch)
    for out in _split_run_target_block(batch, tp, q_block=q == "block"):
        assert torch.equal(out, expected)


def test_block_row_split_with_target_block_fault_is_caught():
    changed = False
    for seed in range(4):
        batch = _block_batch(seed, True)
        expected = rs._block_rejection_sample_with_segment_impl(**batch)
        outs = _split_run_target_block(batch, 4, shift=1)
        changed |= not all(torch.equal(o, expected) for o in outs)
    assert changed


def test_block_target_split_needs_row_split():
    with pytest.raises(ValueError, match="rows split"):
        rs._block_rejection_sample_with_segment_impl(
            **_block_batch(0, True), target_logits_split=True
        )
