# Copyright 2025 Google LLC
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

import numpy as np
import pytest
import torch
from vllm.v1.outputs import LogprobsTensors, ModelRunnerOutput

from vllm_torchtpu.runner.tpu_runner import (
    _get_padded_token_len,
    _pad_rejected_rows,
    _spec_logprob_row_tokens,
    _subtract_rejected_shapes,
)
from vllm_torchtpu.runner.tpu_runner_async_output import (
    INVALID_TOKEN_ID,
    AsyncTPUCopyState,
    AsyncTPUModelRunnerOutput,
    SpecLogprobsChunk,
    assemble_spec_next_tokens,
    compute_num_rejected,
    extract_draft_token_ids,
    spec_logprobs_lists,
    subtract_num_rejected_tokens,
)


@pytest.mark.tpu_test
def test_assemble_spec_next_tokens(device):
    # 2 requests, K=3. Rejection rows: req0 has 2 accepted drafts + bonus (3
    # valid cols), req1 has bonus only (1 valid). Bonus = last non-(-1) col.
    next_tokens = torch.tensor(
        [
            [11, 12, 99, INVALID_TOKEN_ID],
            [77, INVALID_TOKEN_ID, INVALID_TOKEN_ID, INVALID_TOKEN_ID],
        ],
        dtype=torch.int32,
        device=device,
    )
    drafts = torch.tensor(
        [[201, 202, 203], [211, 212, 213]], dtype=torch.int32, device=device
    )

    src = assemble_spec_next_tokens(next_tokens, drafts, num_reqs=2)

    # Per req: [bonus, draft_1..K], row-major flat. bonus = [99, 77].
    expected = torch.tensor(
        [99, 201, 202, 203, 77, 211, 212, 213], dtype=torch.int32, device=device
    )
    assert torch.equal(src, expected)


@pytest.mark.tpu_test
def test_assemble_spec_next_tokens_ignores_padded_rows(device):
    # next_tokens / drafts are bucket-padded to 3 rows; only 2 real requests.
    next_tokens = torch.tensor(
        [[5, INVALID_TOKEN_ID], [6, INVALID_TOKEN_ID], [0, INVALID_TOKEN_ID]],
        dtype=torch.int32,
        device=device,
    )
    drafts = torch.tensor([[1], [2], [9]], dtype=torch.int32, device=device)

    src = assemble_spec_next_tokens(next_tokens, drafts, num_reqs=2)

    # K=1; bonus = [5, 6]; padded 3rd row dropped.
    expected = torch.tensor([5, 1, 6, 2], dtype=torch.int32, device=device)
    assert torch.equal(src, expected)


@pytest.mark.tpu_test
def test_subtract_num_rejected_tokens(device):
    # 2 reqs, K=3, n_sched=4 each → positions flat length 8. req0 rejected 1
    # draft, req1 rejected none; seq_lens/positions advanced optimistically.
    seq_lens = torch.tensor([10, 20], dtype=torch.int32, device=device)
    positions = torch.tensor(
        [6, 7, 8, 9, 16, 17, 18, 19], dtype=torch.int32, device=device
    )
    num_rejected = torch.tensor([1, 0], dtype=torch.int32, device=device)
    seq_idx = torch.tensor([0, 1], dtype=torch.int32, device=device)
    pos_idx = torch.tensor([0, 0, 0, 0, 1, 1, 1, 1], dtype=torch.int32, device=device)

    new_seq, new_pos = subtract_num_rejected_tokens(
        seq_lens, positions, num_rejected, seq_idx, pos_idx
    )

    # req0 over-counted by 1 (corrected), req1 unchanged.
    assert new_seq.tolist() == [9, 20]
    assert new_pos.tolist() == [5, 6, 7, 8, 16, 17, 18, 19]


@pytest.mark.tpu_test
def test_subtract_num_rejected_tokens_skips_invalid(device):
    # A -1 index leaves the slot unchanged (e.g. a new request with no prior
    # spec step).
    seq_lens = torch.tensor([10, 20], dtype=torch.int32, device=device)
    positions = torch.tensor([5, 6], dtype=torch.int32, device=device)
    num_rejected = torch.tensor([2], dtype=torch.int32, device=device)
    seq_idx = torch.tensor([-1, 0], dtype=torch.int32, device=device)
    pos_idx = torch.tensor([-1, 0], dtype=torch.int32, device=device)

    new_seq, new_pos = subtract_num_rejected_tokens(
        seq_lens, positions, num_rejected, seq_idx, pos_idx
    )

    assert new_seq.tolist() == [10, 18]  # slot 0 unchanged, slot 1 -= 2
    assert new_pos.tolist() == [5, 4]


@pytest.mark.tpu_test
def test_subtract_num_rejected_tokens_padded_rows_bitwise(device):
    # VLLM_TPU_SUBTRACT_REJECTED_PAD_ROWS: zero-padding num_rejected to
    # max_num_reqs rows must not change either output, for any previous-step
    # row count (exact or bucketed), any -1 mix and any token bucket.
    gen = torch.Generator().manual_seed(0)
    max_num_reqs = 24
    for rows in (1, 2, 3, 7, 8, 16, 23, 24):
        for tokens, target in ((256, 24), (1024, 32), (8192, 24)):
            num_rejected = torch.randint(0, 4, (rows,), generator=gen).to(torch.int32)
            seq_lens = torch.randint(1, 1 << 20, (target,), generator=gen)
            positions = torch.randint(0, 1 << 20, (tokens,), generator=gen)
            seq_idx = torch.randint(-1, rows, (target,), generator=gen)
            pos_idx = torch.randint(-1, rows, (tokens,), generator=gen)
            args = [
                t.to(torch.int32).to(device)
                for t in (seq_lens, positions, num_rejected, seq_idx, pos_idx)
            ]
            ref_seq, ref_pos = subtract_num_rejected_tokens(*args)
            padded = _pad_rejected_rows(args[2], max_num_reqs)
            assert padded.shape == (max_num_reqs,)
            assert torch.equal(padded[:rows], args[2])
            assert not padded[rows:].any()
            got_seq, got_pos = subtract_num_rejected_tokens(
                args[0], args[1], padded, args[3], args[4]
            )
            assert got_seq.dtype == ref_seq.dtype
            assert got_pos.dtype == ref_pos.dtype
            assert torch.equal(got_seq, ref_seq)
            assert torch.equal(got_pos, ref_pos)


def test_subtract_rejected_packed_matches_two_inputs():
    """The packed correction (seq_lens and positions uploaded as one tensor)
    returns what the two-tensor correction returns, bitwise."""
    from vllm_torchtpu.runner.tpu_runner import _subtract_rejected_packed_impl

    gen = torch.Generator().manual_seed(1)
    for rows, tokens, target in ((1, 4, 16), (2, 8, 16), (4, 16, 32), (16, 64, 16)):
        num_rejected = torch.randint(0, 4, (rows,), generator=gen).to(torch.int32)
        seq_lens = torch.randint(1, 1 << 20, (target,), generator=gen).to(torch.int32)
        positions = torch.randint(0, 1 << 20, (tokens,), generator=gen).to(torch.int32)
        seq_idx = torch.randint(-1, rows, (target,), generator=gen).to(torch.int32)
        pos_idx = torch.randint(-1, rows, (tokens,), generator=gen).to(torch.int32)
        ref = subtract_num_rejected_tokens(
            seq_lens, positions, num_rejected, seq_idx, pos_idx
        )
        got = _subtract_rejected_packed_impl(
            torch.cat([seq_lens, positions]), target, num_rejected, seq_idx, pos_idx
        )
        for g, r in zip(got, ref):
            assert g.dtype == r.dtype and torch.equal(g, r)


def test_pad_rejected_rows_keeps_full_and_wider_inputs():
    full = torch.arange(24, dtype=torch.int32)
    assert _pad_rejected_rows(full, 24) is full
    wider = torch.arange(30, dtype=torch.int32)  # several chunks concatenated
    assert _pad_rejected_rows(wider, 24) is wider


def test_subtract_rejected_shapes_pad_rows_covers_every_bucket():
    paddings = [16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192]
    targets = {24, 32}
    base = _subtract_rejected_shapes(24, 4, paddings, targets, pad_rows=False)
    padded = _subtract_rejected_shapes(24, 4, paddings, targets, pad_rows=True)
    # Off: the steady-decode shapes only, each in the bucket holding its
    # verify tokens (exact rows: rows * (1 + K)).
    assert (3, _get_padded_token_len(paddings, 12), 24) in base
    assert (24, 8192, 24) not in base
    # On: the same plus max_num_reqs rows at every (token bucket, slots).
    pad_shapes = {(24, t, n) for t in paddings for n in targets}
    assert padded == base | pad_shapes


@pytest.mark.tpu_test
def test_extract_draft_token_ids(device):
    input_ids = torch.tensor(
        [10, 11, 12, 13, 14, 15, 16, 17], dtype=torch.int32, device=device
    )
    # logits_indices picks the sampled+draft positions; target+1 selects the
    # draft positions among them.
    logits_indices = torch.tensor([1, 2, 3, 5, 6], dtype=torch.int32, device=device)
    target_logits_indices = torch.tensor([0, 1, 3], dtype=torch.int32, device=device)

    out = extract_draft_token_ids(input_ids, logits_indices, target_logits_indices)

    # input_ids[logits_indices] = [11, 12, 13, 15, 16]; then index [1, 2, 4]
    # (target + 1) -> [12, 13, 16].
    expected = torch.tensor([12, 13, 16], dtype=torch.int32, device=device)
    assert torch.equal(out, expected)


@pytest.mark.tpu_test
def test_compute_num_rejected(device):
    # K=3. req0: 3 accepted + bonus (4 valid) -> 0 rejected; req1: 1 accepted +
    # bonus (2 valid) -> 2; req2: bonus only (1 valid) -> 3.
    next_tokens = torch.tensor(
        [[10, 11, 12, 99], [20, 21, -1, -1], [30, -1, -1, -1]],
        dtype=torch.int32,
        device=device,
    )
    num_draft = torch.tensor([3, 3, 3], dtype=torch.int32, device=device)

    out = compute_num_rejected(next_tokens, num_draft)

    assert out.tolist() == [0, 2, 3]


@pytest.mark.tpu_test
def test_compute_num_rejected_variable_draft(device):
    # Mixed scheduled draft counts (near max-model-len). req0 K=3 all accepted
    # -> 0; req1 K=1, draft rejected (1 valid = bonus only) -> 1.
    next_tokens = torch.tensor(
        [[10, 11, 12, 99], [20, -1, -1, -1]], dtype=torch.int32, device=device
    )
    num_draft = torch.tensor([3, 1], dtype=torch.int32, device=device)

    out = compute_num_rejected(next_tokens, num_draft)

    assert out.tolist() == [0, 1]


# Spec-decode logprobs. A verify chunk of 3 real requests padded to 4, K=3:
# drafts [3, 1, 0], so request 0 owns logits rows 0-3, request 1 rows 4-5 and
# request 2 row 6; row 7 is padding. Request 0 accepted 1 draft + bonus,
# request 1 both slots, request 2 its bonus. The padded request carries junk.
_VERIFY_NEXT_TOKENS = [
    [11, 12, INVALID_TOKEN_ID, INVALID_TOKEN_ID],
    [21, 22, INVALID_TOKEN_ID, INVALID_TOKEN_ID],
    [31, INVALID_TOKEN_ID, INVALID_TOKEN_ID, INVALID_TOKEN_ID],
    [99, 98, 97, 96],
]
_VERIFY_DRAFT_LENGTHS = [3, 1, 0, 0]
_VERIFY_BONUS_INDICES = [3, 5, 6, 0]


def test_spec_logprob_row_tokens_places_each_slot_on_its_row():
    row_tokens = _spec_logprob_row_tokens(
        torch.tensor(_VERIFY_NEXT_TOKENS, dtype=torch.int32),
        torch.tensor(_VERIFY_BONUS_INDICES, dtype=torch.int32),
        torch.tensor(_VERIFY_DRAFT_LENGTHS, dtype=torch.int32),
        torch.zeros(8, dtype=torch.int32),
    )
    assert row_tokens.shape == (8, 1)
    assert row_tokens.dtype == torch.int64
    # Rejected slots, the padded request and the padding row read token 0;
    # in particular the padded request's junk does not overwrite row 0.
    assert row_tokens.flatten().tolist() == [11, 12, 0, 0, 21, 22, 31, 0]


def _row_logprobs(num_rows, base=0):
    """Rows whose values encode their own index, max_num_logprobs=1."""
    rows = torch.arange(num_rows, dtype=torch.int32) + base
    return LogprobsTensors(
        logprob_token_ids=torch.stack([rows, rows + 1000], dim=1),
        logprobs=torch.stack([-rows.float(), -rows.float() - 0.5], dim=1),
        selected_token_ranks=rows.clone(),
    )


def test_spec_logprobs_lists_keeps_accepted_rows_in_request_order():
    verify = SpecLogprobsChunk(_row_logprobs(8), row_starts=np.array([0, 4, 6]))
    no_drafts = SpecLogprobsChunk(_row_logprobs(4, base=100), np.arange(2))
    out = spec_logprobs_lists([verify, no_drafts], gen_lens=[2, 2, 1, 1, 1])
    assert out.cu_num_generated_tokens == [0, 2, 4, 5, 6, 7]
    assert out.logprob_token_ids[:, 0].tolist() == [0, 1, 4, 5, 6, 100, 101]
    assert out.sampled_token_ranks.tolist() == [0, 1, 4, 5, 6, 100, 101]
    # The scheduler takes each request's rows with slice_request.
    assert out.slice_request(1, 2).logprob_token_ids[:, 0].tolist() == [4, 5]
    assert out.slice_request(3, 1).logprob_token_ids[:, 0].tolist() == [100]


def test_get_output_attaches_spec_logprobs():
    copy_state = AsyncTPUCopyState(
        chunks_cpu=[torch.tensor(_VERIFY_NEXT_TOKENS, dtype=torch.int32)],
        chunk_real_lens=[3],
        copy_ready_event=None,
        completed=True,
        spec_logprobs=[
            SpecLogprobsChunk(_row_logprobs(8), row_starts=np.array([0, 4, 6]))
        ],
    )
    out = AsyncTPUModelRunnerOutput(
        model_runner_output=ModelRunnerOutput(
            req_ids=["a", "b", "c"],
            req_id_to_index={"a": 0, "b": 1, "c": 2},
            sampled_token_ids=[],
            logprobs=None,
        ),
        copy_state=copy_state,
        # A discarded request keeps its rows in the layout, like vLLM's
        # rejection sampler; the scheduler never reads them.
        discard_sampled_tokens_req_indices=[1],
    ).get_output()
    assert out.sampled_token_ids == [[11, 12], [], [31]]
    assert out.logprobs.cu_num_generated_tokens == [0, 2, 4, 5]
    assert out.logprobs.slice_request(0, 2).logprob_token_ids[:, 0].tolist() == [
        0,
        1,
    ]
    assert out.logprobs.slice_request(2, 1).logprobs[:, 0].tolist() == [-6.0]


def test_advanced_seq_lens_positions_match_upload_and_correction():
    """VLLM_TPU_ADVANCE_STEP_INPUTS: over steady steps of 2 requests x 4
    tokens (16-row capacity), the verify program's advance of each step's
    corrected seq_lens and positions equals the next step's host values
    corrected by `subtract_num_rejected_tokens`, with the host moving each
    request by its count less the previous step's rejections."""
    from vllm_torchtpu.spec_decode.eagle3 import _advanced_seq_lens_positions

    rows, counts = 16, np.array([4, 4])
    qsl = torch.tensor([0, 4, 8] + [8] * (rows - 2), dtype=torch.int32)
    seq_idx = torch.tensor([0, 1] + [-1] * (rows - 2), dtype=torch.int32)
    pos_idx = torch.tensor([0] * 4 + [1] * 4, dtype=torch.int32)
    rng = np.random.default_rng(0)
    host_computed = np.array([1000, 70000])
    prev_rejected = np.zeros(2, dtype=np.int64)

    def host_inputs():
        seq = np.zeros(rows, dtype=np.int32)
        seq[:2] = host_computed + counts
        pos = np.concatenate([c + np.arange(4) for c in host_computed])
        return torch.from_numpy(seq), torch.from_numpy(pos.astype(np.int32))

    seq_lens, positions = subtract_num_rejected_tokens(
        *host_inputs(), torch.zeros(2, dtype=torch.int32), seq_idx, pos_idx
    )
    for _ in range(6):
        rejected = rng.integers(0, 4, size=2)
        rej_rows = torch.zeros(rows, dtype=torch.int32)
        rej_rows[:2] = torch.from_numpy(rejected.astype(np.int32))
        got = _advanced_seq_lens_positions(seq_lens, positions, qsl, rej_rows)
        # The host: this step's tokens computed, the previous step's
        # rejections taken back.
        host_computed = host_computed + counts - prev_rejected
        want = subtract_num_rejected_tokens(
            *host_inputs(), rej_rows[:2], seq_idx, pos_idx
        )
        assert torch.equal(got[0], want[0]) and torch.equal(got[1], want[1])
        assert got[0].dtype == got[1].dtype == torch.int32
        seq_lens, positions = got
        prev_rejected = rejected


def test_advanced_inputs_hold_checks_the_host_move(monkeypatch):
    """The advance is taken only when the previous step corrected the same
    requests with the same counts against the results whose host rejections
    are recorded, and each host seq_len moved by its count less them."""
    from types import SimpleNamespace

    from vllm_torchtpu.runner.tpu_runner import TPUModelRunner

    monkeypatch.setenv("VLLM_TPU_ZERO_PADDED_SEQ_LENS", "1")
    results = object()
    counts = np.array([4, 4], dtype=np.int32)
    runner = SimpleNamespace(
        seq_lens_np=np.array([110, 57, 0], dtype=np.int32),
        _host_rejected=(results, {"a": 1, "b": 3}),
    )
    prev = (("a", "b"), np.array([107, 56], dtype=np.int32), counts.copy(), results)

    def hold(prev=prev, req_ids=("a", "b"), counts=counts):
        return TPUModelRunner._advanced_inputs_hold(runner, prev, req_ids, counts)

    assert hold()
    assert not hold(prev=None)
    assert not hold(prev=(*prev[:3], object()))
    assert not hold(req_ids=("b", "a"))
    assert not hold(counts=np.array([4, 3], dtype=np.int32))
    runner._host_rejected = (results, {"a": 1, "b": 2})
    assert not hold()
    runner._host_rejected = (results, {"a": 1})
    assert not hold()
    runner._host_rejected = (results, {"a": 1, "b": 3})
    monkeypatch.setenv("VLLM_TPU_ZERO_PADDED_SEQ_LENS", "0")
    assert not hold()


def test_verify_ro_groups_stacked_once_and_same_scatter(monkeypatch):
    """VLLM_TPU_CANDIDATE_VERIFY_RO_STACKED: equal-shape slot groups go to the
    verify program as one [G, width] stack, rebuilt only for another group
    list, and the read-offset scatter on it equals the per-group one."""
    from types import SimpleNamespace

    from vllm_torchtpu.runner import tpu_runner as tr

    monkeypatch.setattr(tr, "_stack_slot_groups_compiled", tr._stack_slot_groups_impl)
    groups = [
        torch.tensor([3, 1, 0, 0], dtype=torch.int32),
        torch.tensor([6, 2, 0, 0], dtype=torch.int32),
        torch.tensor([5, 4, 0, 0], dtype=torch.int32),
    ]
    runner = SimpleNamespace()
    runner._check_ro_stack = lambda *a: tr.TPUModelRunner._check_ro_stack(runner, *a)

    def ro_groups(gs):
        return tr.TPUModelRunner._verify_ro_groups(runner, gs)

    monkeypatch.setenv("VLLM_TPU_CANDIDATE_VERIFY_RO_STACKED", "0")
    assert ro_groups(groups) == groups
    monkeypatch.setenv("VLLM_TPU_CANDIDATE_VERIFY_RO_STACKED", "1")
    (stack,) = ro_groups(groups)
    assert torch.equal(stack, torch.stack(groups))
    assert ro_groups(list(groups))[0] is stack
    # VLLM_TPU_VERIFY_FUSED_CHECK restacks on a reuse; the faulted first
    # check is caught, the clean one matches.
    monkeypatch.setenv("VLLM_TPU_VERIFY_FUSED_CHECK", "2")
    monkeypatch.setenv("VLLM_TPU_VERIFY_FUSED_CHECK_FAULT", "1")
    assert ro_groups(groups)[0] is stack and ro_groups(groups)[0] is stack
    assert runner._ro_stack_checks_done == 2
    assert runner._ro_stack_mismatches.tolist() == [0, 1]
    monkeypatch.setenv("VLLM_TPU_VERIFY_FUSED_CHECK", "0")
    other = [g.clone() for g in groups]
    assert ro_groups(other)[0] is not stack
    mixed = [groups[0], torch.zeros(8, dtype=torch.int32)]
    assert ro_groups(mixed) == mixed
    next_tokens = torch.tensor(
        [[5, 6, -1, -1], [7, 8, 9, -1]] + [[-1] * 4] * 2, dtype=torch.int32
    )
    num_reqs = torch.tensor(2)
    want = torch.full((10,), 9, dtype=torch.int32)
    got = want.clone()
    tr._update_read_offsets_impl(want, groups, next_tokens, num_reqs)
    tr._update_read_offsets_impl(got, [stack], next_tokens, num_reqs)
    assert torch.equal(got, want)
