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
"""Unit tests for VLLM_TPU_L6_DECODE_CARRY (runner/decode_carry.py)."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import torch

from vllm_torchtpu.core import l6_ab
from vllm_torchtpu.layers.core.sequence_layout import SequenceLayoutKind
from vllm_torchtpu.runner import decode_carry
from vllm_torchtpu.runner.tpu_runner_async_output import subtract_substitute_extract


def test_carry_subtract_substitute_extract_matches_reference():
    """carry_subtract_substitute_extract(step_delta, prev_corrected, ...) is
    bit-exact with subtract_substitute_extract(uploaded_optimistic, ...)."""
    step_delta = 4  # 1 + 3 drafts
    seq_lens_prev = torch.tensor([10, 20, 0, 0], dtype=torch.int32)
    positions_prev = torch.tensor(
        [6, 7, 8, 9, 16, 17, 18, 19, 0, 0, 0, 0], dtype=torch.int32
    )
    seq_idx = torch.tensor([0, 1, -1, -1], dtype=torch.int32)
    pos_idx = torch.tensor([0, 0, 0, 0, 1, 1, 1, 1, -1, -1, -1, -1], dtype=torch.int32)
    num_rejected = torch.tensor([1, 2], dtype=torch.int32)
    input_ids_prev = torch.tensor(
        [100, 101, 102, 103, 200, 201, 202, 203, 0, 0, 0, 0], dtype=torch.int32
    )
    cur_idx = torch.tensor([0, 1, 2, 3, 4, 5, 6, 7], dtype=torch.int32)
    pre_idx = torch.tensor([0, 1, 2, 3, 4, 5, 6, 7], dtype=torch.int32)
    next_tokens = torch.tensor([11, 12, 13, 14, 21, 22, 23, 24], dtype=torch.int32)
    logits_idx = torch.tensor([0, 1, 2, 3, 4, 5, 6, 7], dtype=torch.int32)
    target_idx = torch.tensor([0, 1, 2, 4, 5, 6], dtype=torch.int32)

    # Host's optimistic advance for the next step (+step_delta on real slots).
    seq_lens_opt = torch.tensor([14, 24, 0, 0], dtype=torch.int32)
    positions_opt = torch.tensor(
        [10, 11, 12, 13, 20, 21, 22, 23, 0, 0, 0, 0], dtype=torch.int32
    )
    input_ids_opt = torch.tensor(
        [999, 999, 999, 999, 888, 888, 888, 888, 0, 0, 0, 0], dtype=torch.int32
    )

    ref = subtract_substitute_extract(
        seq_lens_opt,
        positions_opt,
        num_rejected,
        seq_idx,
        pos_idx,
        input_ids_opt,
        cur_idx,
        pre_idx,
        next_tokens,
        logits_idx,
        target_idx,
    )
    got = decode_carry.carry_subtract_substitute_extract(
        step_delta,
        seq_lens_prev,
        positions_prev,
        num_rejected,
        seq_idx,
        pos_idx,
        input_ids_prev,
        cur_idx,
        pre_idx,
        next_tokens,
        logits_idx,
        target_idx,
    )
    for a, b in zip(got, ref, strict=True):
        assert torch.equal(a, b)


def test_decode_carry_check_steady_and_refusals(monkeypatch):
    """begin() accepts a matching steady step and refuses batch/seq/pos/pad drift."""
    monkeypatch.setenv("VLLM_TPU_L6_DECODE_CARRY", "1")
    monkeypatch.setenv("VLLM_TPU_POSTFWD_FUSED", "1")
    l6_ab._resolve()
    l6_ab.begin_step()

    pre1 = SimpleNamespace(
        spec_decode_num_rejected_tokens=torch.tensor([1, 0], dtype=torch.int32),
        req_id_to_index_copy={"r0": 0, "r1": 1},
        next_tokens_tpu=torch.zeros(8, dtype=torch.int32),
    )
    pre2 = SimpleNamespace(
        spec_decode_num_rejected_tokens=torch.tensor([0, 2], dtype=torch.int32),
        req_id_to_index_copy={"r0": 0, "r1": 1},
        next_tokens_tpu=torch.zeros(8, dtype=torch.int32),
    )
    layout = SimpleNamespace(
        kind=SequenceLayoutKind.ALL,
        token_slice=slice(0, 12),
    )
    nsched = np.array([4, 4], dtype=np.int32)
    runner = SimpleNamespace(
        device="cpu",
        scheduler_config=SimpleNamespace(async_scheduling=True),
        speculative_config=SimpleNamespace(num_speculative_tokens=3),
        input_batch=SimpleNamespace(num_reqs=2, req_ids=["r0", "r1"]),
        seq_lens_np=np.array([10, 20, 0, 0], dtype=np.int32),
        positions_np=np.array(
            [6, 7, 8, 9, 16, 17, 18, 19, 0, 0, 0, 0], dtype=np.int32
        ),
        _pre_async_results=pre1,
    )

    # First step: no state yet -> uploaded (why_nostate).
    ctx0 = decode_carry.begin(
        runner,
        start_index=0,
        num_reqs=2,
        nsched=nsched,
        total=8,
        padded_total=12,
        target=4,
        layout_plan=layout,
    )
    assert ctx0.carry is None
    assert l6_ab._state["counts"].get("carry.why_nostate") == 1

    # Record state from step 1 and rejected counts {r0: 1, r1: 0}.
    decode_carry._record(
        runner,
        ctx0,
        0,
        2,
        nsched,
        torch.tensor([9, 20, 0, 0], dtype=torch.int32),
        torch.tensor([5, 6, 7, 8, 16, 17, 18, 19, 0, 0, 0, 0], dtype=torch.int32),
        torch.zeros(12, dtype=torch.int32),
        (
            pre1.spec_decode_num_rejected_tokens,
            torch.tensor([0, 1, -1, -1], dtype=torch.int32),
            torch.tensor([0, 0, 0, 0, 1, 1, 1, 1, -1, -1, -1, -1], dtype=torch.int32),
        ),
        (np.arange(8), np.arange(8), torch.arange(8), torch.arange(8)),
    )
    decode_carry.record_rejected(runner, pre1, {"r0": 1, "r1": 0})

    # Step 2: advance host arrays by (step_delta - r_prev) = (3, 4).
    l6_ab.begin_step()
    runner._pre_async_results = pre2
    runner.seq_lens_np = np.array([13, 24, 0, 0], dtype=np.int32)
    runner.positions_np = np.array(
        [9, 10, 11, 12, 20, 21, 22, 23, 0, 0, 0, 0], dtype=np.int32
    )
    ctx1 = decode_carry.begin(
        runner,
        start_index=0,
        num_reqs=2,
        nsched=nsched,
        total=8,
        padded_total=12,
        target=4,
        layout_plan=layout,
    )
    assert ctx1.carry is not None
    assert ctx1.carry.map_same is True

    # Perturbing seq_lens breaks the steady invariant -> why_seq.
    good_seq = runner.seq_lens_np.copy()
    good_pos = runner.positions_np.copy()

    runner.seq_lens_np = np.array([14, 24, 0, 0], dtype=np.int32)
    ctx_bad = decode_carry.begin(
        runner,
        start_index=0,
        num_reqs=2,
        nsched=nsched,
        total=8,
        padded_total=12,
        target=4,
        layout_plan=layout,
    )
    assert ctx_bad.carry is None
    assert l6_ab._state["counts"].get("carry.why_seq") == 1
    runner.seq_lens_np = good_seq.copy()

    # Perturbing active positions -> why_pos.
    runner.positions_np = good_pos.copy()
    runner.positions_np[0] += 1
    ctx_pos = decode_carry.begin(
        runner,
        start_index=0,
        num_reqs=2,
        nsched=nsched,
        total=8,
        padded_total=12,
        target=4,
        layout_plan=layout,
    )
    assert ctx_pos.carry is None
    assert l6_ab._state["counts"].get("carry.why_pos") == 1
    runner.positions_np = good_pos.copy()

    # Perturbing padded tail of positions or seq_lens -> why_pad.
    runner.positions_np[8] = 7
    ctx_pad = decode_carry.begin(
        runner,
        start_index=0,
        num_reqs=2,
        nsched=nsched,
        total=8,
        padded_total=12,
        target=4,
        layout_plan=layout,
    )
    assert ctx_pad.carry is None
    assert l6_ab._state["counts"].get("carry.why_pad") == 1
    runner.positions_np = good_pos.copy()

    # Swapped request order -> why_batch.
    runner.input_batch.req_ids = ["r1", "r0"]
    ctx_batch = decode_carry.begin(
        runner,
        start_index=0,
        num_reqs=2,
        nsched=nsched,
        total=8,
        padded_total=12,
        target=4,
        layout_plan=layout,
    )
    assert ctx_batch.carry is None
    assert l6_ab._state["counts"].get("carry.why_batch") == 1
    runner.input_batch.req_ids = ["r0", "r1"]

    # Missing rejected counts -> why_rej.
    runner._l6_carry_rej = None
    ctx_rej = decode_carry.begin(
        runner,
        start_index=0,
        num_reqs=2,
        nsched=nsched,
        total=8,
        padded_total=12,
        target=4,
        layout_plan=layout,
    )
    assert ctx_rej.carry is None
    assert l6_ab._state["counts"].get("carry.why_rej") == 1

    monkeypatch.delenv("VLLM_TPU_L6_DECODE_CARRY")
    monkeypatch.delenv("VLLM_TPU_POSTFWD_FUSED")
    l6_ab._resolve()


def test_owned_args_static_shape_args_owned():
    """static_shape_args_owned strips mark_dynamic stamps, preserves identity
    and in-place writes for owned tensors, and clones views of larger buffers."""
    from vllm_torchtpu.runner import owned_args

    owned = torch.arange(8, dtype=torch.int32)
    backing = torch.arange(16, dtype=torch.int32)
    sliced = backing[4:12]
    assert owned_args.is_owned(owned) is True
    assert owned_args.is_owned(sliced) is False

    torch._dynamo.mark_dynamic(owned, 0)
    torch._dynamo.mark_dynamic(sliced, 0)
    assert owned_args.is_stamped(owned) is True
    assert owned_args.is_stamped(sliced) is True

    seen: list[tuple[bool, bool]] = []

    @owned_args.static_shape_args_owned
    def fn(a, b):
        seen.append((owned_args.is_stamped(a), owned_args.is_owned(a)))
        seen.append((owned_args.is_stamped(b), owned_args.is_owned(b)))
        a.add_(1)
        return a, b

    out_a, out_b = fn(owned, sliced)
    assert seen == [(False, True), (False, True)]
    assert out_a is owned
    assert torch.equal(owned, torch.arange(1, 9, dtype=torch.int32))
    assert out_b is not sliced
    assert owned_args.is_owned(out_b) is True
    assert torch.equal(out_b, sliced)
