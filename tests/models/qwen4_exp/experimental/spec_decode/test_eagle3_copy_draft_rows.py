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
"""Draft rows (MTP draft step 0 at each request's last token only) on the
model-owned EAGLE/MTP proposer."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from tests.models.qwen4_exp.experimental.spec_decode.eagle3_copy_utils import (
    make_chunk,
    make_proposer,
)


def _draft_rows_proposer(monkeypatch, **runner):
    proposer = make_proposer(draft_tp=1, method="mtp")
    proposer.draft_model = SimpleNamespace(supports_draft_rows=True)
    proposer.runner = SimpleNamespace(
        _pcp_enabled=runner.get("pcp", False),
        _dp_lockstep_enabled=lambda: runner.get("lockstep", False),
    )
    proposer._share_mtp_indices = runner.get("share", False)
    return proposer


@pytest.mark.parametrize(
    "supported,runner,expected",
    [
        (True, {}, True),
        (False, {}, False),
        (True, {"share": True}, False),
        (True, {"pcp": True}, False),
        (True, {"lockstep": True}, False),
    ],
)
def test_resolve_draft_rows(monkeypatch, supported, runner, expected):
    proposer = _draft_rows_proposer(monkeypatch, **runner)
    proposer.draft_model.supports_draft_rows = supported
    assert proposer._resolve_draft_rows() is expected


def test_propose_with_draft_rows_uses_row_outputs_as_carries():
    """Step 0 receives last_token_indices as draft_rows and its per-row
    outputs become the carries; positions are still gathered per token."""
    import torch._dynamo

    device = torch.device("cpu")
    torch._dynamo.reset()
    hidden_size, vocab = 8, 32
    proposer = make_proposer(draft_tp=1, method="mtp")
    proposer.speculative_config.num_speculative_tokens = 2
    proposer._draft_rows = True
    proposer.runner = SimpleNamespace(
        input_batch=SimpleNamespace(num_reqs=2),
        max_num_reqs=16,
        num_reqs_max_model_len=16,
        num_reqs_most_model_len=16,
        num_tokens_paddings=[16],
        device=device,
        uses_mrope=False,
        _dp_lockstep_enabled=lambda: False,
    )
    chunk = make_chunk(
        input_ids=torch.zeros(16, dtype=torch.int32, device=device),
        position_ids=torch.zeros(16, dtype=torch.int32, device=device),
        query_start_loc_np=np.array([0, 3, 7], dtype=np.int32),
        start_index=0,
        num_reqs=2,
        hidden=hidden_size,
        device=device,
        attn_ctx=SimpleNamespace(use_max_model_len=True),
        hidden_states=torch.zeros(16, hidden_size, device=device),
    )
    proposer.draft_chunks = [chunk]

    class _Draft:
        def compute_logits(self, hidden):
            # Token = the row's first hidden value.
            return torch.nn.functional.one_hot(
                hidden[:, 0].long() % vocab, vocab
            ).float()

    proposer.draft_model = _Draft()
    # The compiled helpers need the TPU backend; run their bodies eagerly.
    proposer._draft_gather_positions = lambda pos, idx: pos.index_select(0, idx)
    proposer._draft_propose_token = lambda hidden: (
        proposer.draft_model.compute_logits(hidden).argmax(-1).to(torch.int32)
    )
    last = torch.tensor([2, 6, 6, 6], device=device)
    positions = torch.arange(100, 116, dtype=torch.int32, device=device)

    def _prepare(chunk, *_args, **_kwargs):
        return (
            torch.zeros(16, dtype=torch.int32, device=device),
            positions,
            last,
            np.zeros(2, dtype=np.int32),
        )

    proposer._prepare_draft_inputs = _prepare
    calls = []

    def _forward_draft(*, input_ids, positions, step_idx, draft_rows=None, **_):
        calls.append((step_idx, draft_rows, positions.clone()))
        n = input_ids.shape[0] if draft_rows is None else len(draft_rows)
        if step_idx == 0:
            # Padded with -1 to the chunk's request capacity so the traced
            # program's shape does not depend on the padded request count.
            assert n == 16
            value = torch.zeros(16, device=device)
            value[:2] = torch.tensor([11.0, 22.0], device=device)
        else:
            value = torch.full((n,), 5.0 + step_idx, device=device)
        hidden = value[:, None].expand(n, hidden_size).contiguous()
        return hidden, hidden

    proposer._forward_draft = _forward_draft
    drafts = proposer.propose(
        sampled_token_ids=[[0], [0]],
        discard_sampled_tokens_req_indices=[],
        num_rejected_tokens_np=None,
        scheduler_output=SimpleNamespace(num_scheduled_tokens={}),
    )
    assert drafts == [[11, 6], [22, 6]]
    assert calls[0][0] == 0 and torch.equal(calls[0][1][:4], last)
    assert (calls[0][1][4:] == -1).all()
    # The loop step starts from the gathered step-0 positions, plus one.
    assert calls[1][1] is None
    assert calls[1][2][:2].tolist() == [103, 107]


@pytest.mark.parametrize(
    "use_max_model_len, capacity, p", [(True, 16, 4), (False, 8, 16), (True, 4, 4)]
)
def test_draft_rows_fixed_length_per_chunk(use_max_model_len, capacity, p):
    """draft_rows always has the chunk's request capacity as its length
    (whatever the padded request count p), so every token bucket's compiled
    draft program sees one static draft_rows shape; outputs go back to p."""
    proposer = make_proposer(draft_tp=1, method="mtp")
    proposer.runner = SimpleNamespace(
        max_num_reqs=32,
        num_reqs_max_model_len=capacity if use_max_model_len else 32,
        num_reqs_most_model_len=32 if use_max_model_len else capacity,
    )
    chunk = SimpleNamespace(
        attn_ctx=SimpleNamespace(use_max_model_len=use_max_model_len)
    )
    num_rows = proposer._draft_rows_len(chunk)
    assert num_rows == capacity
    last = torch.arange(p, dtype=torch.int64) * 3
    rows = proposer._padded_draft_rows(last, num_rows)
    assert rows.shape == (capacity,)
    n = min(p, capacity)
    assert torch.equal(rows[:n], last[:n])
    assert (rows[n:] == -1).all()
    out = torch.arange(capacity * 2, dtype=torch.float32).view(capacity, 2)
    fitted = proposer._fit_draft_rows_output(out, p)
    assert fitted.shape == (p, 2)
    assert torch.equal(fitted[:n], out[:n])
    assert (fitted[n:] == 0).all()


def test_decode_rows_step0_routes_small_decode_chunks_to_decode_program():
    """VLLM_TPU_MTP_DRAFT_DECODE_ROWS routes chunks fitting decode_rows_count(T, K+1)
    to the decode-rows step-0 program and larger chunks to capacity rows."""
    device = torch.device("cpu")
    proposer = make_proposer(draft_tp=1, method="mtp")
    proposer.speculative_config.num_speculative_tokens = 3
    proposer._draft_rows = True
    proposer.runner = SimpleNamespace(
        num_reqs_max_model_len=64,
        num_reqs_most_model_len=64,
        device=device,
    )
    decode_model = object()
    proposer._decode_rows_model = decode_model
    proposer._draft_step0_warm = False
    proposer._decode_rows_warm = False

    seen = []
    marked = []

    def fake_forward_draft(*, draft_rows=None, step0_model=None, serves=None, **_):
        seen.append((len(draft_rows), step0_model, serves is not None))
        return torch.zeros(1, 4), torch.zeros(1, 4)

    proposer._forward_draft = fake_forward_draft
    proposer._mark_draft_padding = lambda n_reqs, evaluated: marked.append(
        (n_reqs, evaluated)
    )

    # T=64, K=3 -> decode_rows_count(64, 4) = 16 < 64: cold start warms up
    # capacity-row (64, None), then decode-rows (64, decode_model), then runs
    # decode-rows with evaluated=16.
    chunk_small = SimpleNamespace(
        num_reqs=8, attn_ctx=SimpleNamespace(use_max_model_len=True)
    )
    proposer._forward_draft_step0(
        chunk=chunk_small,
        input_ids=torch.zeros(64, dtype=torch.int32),
        positions=torch.zeros(64, dtype=torch.int32),
        target_hidden_states=torch.zeros(64, 4),
        num_rejected_np=None,
        last_token_indices=torch.arange(8, dtype=torch.int32),
    )
    assert seen == [
        (64, None, False),
        (64, decode_model, True),
        (64, decode_model, True),
    ]
    assert marked == [(8, 64), (8, 16), (8, 16)]

    # Boundary num_reqs == 16 still routes to decode_model (uses > not >=).
    chunk_boundary = SimpleNamespace(
        num_reqs=16, attn_ctx=SimpleNamespace(use_max_model_len=True)
    )
    proposer._forward_draft_step0(
        chunk=chunk_boundary,
        input_ids=torch.zeros(64, dtype=torch.int32),
        positions=torch.zeros(64, dtype=torch.int32),
        target_hidden_states=torch.zeros(64, 4),
        num_rejected_np=None,
        last_token_indices=torch.arange(16, dtype=torch.int32),
    )
    assert seen[-1] == (64, decode_model, True)
    assert marked[-1] == (16, 16)

    # num_reqs=20 > 16 falls back to the capacity-row draft model
    chunk_many = SimpleNamespace(
        num_reqs=20, attn_ctx=SimpleNamespace(use_max_model_len=True)
    )
    proposer._forward_draft_step0(
        chunk=chunk_many,
        input_ids=torch.zeros(64, dtype=torch.int32),
        positions=torch.zeros(64, dtype=torch.int32),
        target_hidden_states=torch.zeros(64, 4),
        num_rejected_np=None,
        last_token_indices=torch.arange(20, dtype=torch.int32),
    )
    assert seen[-1] == (64, None, False)
    assert marked[-1] == (20, 64)


def test_carry_rows_fresh_trims_untrimmed_outputs_and_clones_carry(monkeypatch):
    """VLLM_TPU_DRAFT_CARRY_ROWS_FRESH passes untrimmed [capacity, .] step-0
    outputs to _draft_rows_carry_token_fresh and returns a fresh hidden carry."""
    from vllm_torchtpu.models.qwen4_exp.experimental import envs

    device = torch.device("cpu")
    hidden_size, carry_hidden_size, vocab = 8, 32, 64
    proposer = make_proposer(draft_tp=1, method="mtp")
    proposer.speculative_config.num_speculative_tokens = 2
    proposer._draft_rows = True
    proposer.runner = SimpleNamespace(
        input_batch=SimpleNamespace(num_reqs=2),
        max_num_reqs=16,
        num_reqs_max_model_len=16,
        num_reqs_most_model_len=16,
        num_tokens_paddings=[4, 16],
        device=device,
        uses_mrope=False,
        _dp_lockstep_enabled=lambda: False,
    )
    chunk = make_chunk(
        input_ids=torch.zeros(16, dtype=torch.int32, device=device),
        position_ids=torch.zeros(16, dtype=torch.int32, device=device),
        query_start_loc_np=np.array([0, 3, 7], dtype=np.int32),
        start_index=0,
        num_reqs=2,
        hidden=hidden_size,
        device=device,
        attn_ctx=SimpleNamespace(use_max_model_len=True),
        hidden_states=torch.zeros(16, hidden_size, device=device),
    )
    proposer.draft_chunks = [chunk]

    class _Draft:
        def compute_logits(self, hidden):
            return torch.nn.functional.one_hot(
                hidden[:, 0].long() % vocab, vocab
            ).float()

    proposer.draft_model = _Draft()
    proposer._draft_propose_token = lambda h: (
        proposer.draft_model.compute_logits(h).argmax(-1).to(torch.int32)
    )
    last = torch.tensor([2, 6, 6, 6], dtype=torch.int64, device=device)
    positions = torch.arange(100, 116, dtype=torch.int32, device=device)
    proposer._prepare_draft_inputs = lambda *a, **kw: (
        torch.zeros(16, dtype=torch.int32, device=device),
        positions,
        last,
        np.zeros(2, dtype=np.int32),
    )

    raw_last = torch.zeros((16, hidden_size), device=device)
    raw_last[:2, 0] = torch.tensor([13.0, 29.0])
    raw_hidden = torch.arange(16 * carry_hidden_size, dtype=torch.float32).view(
        16, carry_hidden_size
    )

    loop_hidden_seen = []

    def _forward_draft(
        *, input_ids, positions, target_hidden_states, step_idx, draft_rows=None, **_
    ):
        if step_idx == 0:
            return raw_last, raw_hidden
        loop_hidden_seen.append(target_hidden_states)
        n = input_ids.shape[0]
        out = torch.full((n, hidden_size), 7.0, device=device)
        return out, target_hidden_states

    proposer._forward_draft = _forward_draft

    fresh_calls = []
    fresh_carries = []
    real_fresh = proposer._draft_rows_carry_token_fresh

    def _spy_fresh(pos, idx, lh, h):
        fresh_calls.append((tuple(lh.shape), tuple(h.shape), len(idx)))
        res = real_fresh(pos, idx, lh, h)
        fresh_carries.append(res[2])
        return res

    proposer._draft_rows_carry_token_fresh = _spy_fresh
    monkeypatch.setattr(envs, "VLLM_TPU_DRAFT_CARRY_FUSED", True)
    monkeypatch.setattr(envs, "VLLM_TPU_DRAFT_CARRY_ROWS_FRESH", True)

    drafts = proposer.propose(
        sampled_token_ids=[[0], [0]],
        discard_sampled_tokens_req_indices=[],
        num_rejected_tokens_np=None,
        scheduler_output=SimpleNamespace(num_scheduled_tokens={}),
    )
    assert drafts == [[13, 7], [29, 7]]
    assert fresh_calls == [((16, hidden_size), (16, carry_hidden_size), 4)]
    assert len(fresh_carries) == 1
    assert fresh_carries[0].shape == (4, carry_hidden_size)
    assert fresh_carries[0].data_ptr() != raw_hidden.data_ptr()
    torch.testing.assert_close(fresh_carries[0], raw_hidden[:4], rtol=0, atol=0)
    assert len(loop_hidden_seen) == 1
    assert loop_hidden_seen[0].shape == (4, carry_hidden_size)
    torch.testing.assert_close(loop_hidden_seen[0], raw_hidden[:4], rtol=0, atol=0)


def test_precompile_carry_rows_fresh_uses_distinct_last_and_carry_widths(monkeypatch):
    """_precompile_draft_rows_carry_and_token warms _draft_rows_carry_token_fresh
    for p < cap using distinct (cap, hidden_size) and (cap, target_hidden_size)."""
    from contextlib import nullcontext

    from vllm_torchtpu.models.qwen4_exp.experimental import envs
    from vllm_torchtpu.models.qwen4_exp.experimental.spec_decode import eagle3

    proposer = make_proposer(draft_tp=1, method="mtp")
    proposer.draft_model = SimpleNamespace(
        config=SimpleNamespace(hidden_size=16),
        target_hidden_size=64,
    )
    proposer.runner = SimpleNamespace(
        device=torch.device("cpu"),
        max_num_reqs=16,
        num_reqs_max_model_len=16,
        num_reqs_most_model_len=16,
        num_reqs_paddings=[4, 8, 16],
        num_tokens_paddings=[8, 16],
        _hidden_states_dtype=torch.bfloat16,
        _precompile_timed=lambda _name: nullcontext(),
    )
    monkeypatch.setattr(eagle3, "synchronize_tensors", lambda *_a, **_kw: None)
    monkeypatch.setattr(envs, "VLLM_TPU_DRAFT_CARRY_ROWS_FRESH", True)

    plain_seen = []
    fresh_seen = []
    proposer._draft_rows_carry_and_token = lambda pos, idx, hid: (
        plain_seen.append((len(pos), len(idx), tuple(hid.shape))) or (pos, idx)
    )
    proposer._draft_rows_carry_token_fresh = lambda pos, idx, lh, h: (
        fresh_seen.append(
            (len(pos), len(idx), tuple(lh.shape), tuple(h.shape), lh is not h)
        )
        or (pos, idx, h)
    )
    proposer._precompile_draft_rows_carry_and_token()
    assert len(plain_seen) > 0
    assert fresh_seen == [
        (8, 4, (16, 16), (16, 64), True),
        (8, 8, (16, 16), (16, 64), True),
        (16, 4, (16, 16), (16, 64), True),
        (16, 8, (16, 16), (16, 64), True),
    ]


def test_draft_rows_fresh_trims_inside_propose_and_clones_carry(monkeypatch):
    """VLLM_TPU_DRAFT_ROWS_FRESH (VLLM_TPU_DRAFT_CARRY_FUSED off) passes the
    untrimmed [capacity, .] step-0 outputs to _draft_token_and_rows, whose
    token is the first draft and whose fresh [rows] carry feeds the loop."""
    from vllm_torchtpu.models.qwen4_exp.experimental import envs

    device = torch.device("cpu")
    hidden_size, carry_hidden_size, vocab = 8, 32, 64
    proposer = make_proposer(draft_tp=1, method="mtp")
    proposer.speculative_config.num_speculative_tokens = 2
    proposer._draft_rows = True
    proposer.runner = SimpleNamespace(
        input_batch=SimpleNamespace(num_reqs=2),
        max_num_reqs=16,
        num_reqs_max_model_len=16,
        num_reqs_most_model_len=16,
        num_tokens_paddings=[4, 16],
        device=device,
        uses_mrope=False,
        _dp_lockstep_enabled=lambda: False,
    )
    chunk = make_chunk(
        input_ids=torch.zeros(16, dtype=torch.int32, device=device),
        position_ids=torch.zeros(16, dtype=torch.int32, device=device),
        query_start_loc_np=np.array([0, 3, 7], dtype=np.int32),
        start_index=0,
        num_reqs=2,
        hidden=hidden_size,
        device=device,
        attn_ctx=SimpleNamespace(use_max_model_len=True),
        hidden_states=torch.zeros(16, hidden_size, device=device),
    )
    proposer.draft_chunks = [chunk]

    class _Draft:
        def compute_logits(self, hidden):
            return torch.nn.functional.one_hot(
                hidden[:, 0].long() % vocab, vocab
            ).float()

    proposer.draft_model = _Draft()
    # The compiled helpers need the TPU backend; run their bodies eagerly.
    proposer._draft_gather_positions = lambda pos, idx: pos.index_select(0, idx)
    propose_seen = []

    def _propose(h):
        propose_seen.append(tuple(h.shape))
        return proposer.draft_model.compute_logits(h).argmax(-1).to(torch.int32)

    proposer._draft_propose_token = _propose
    fresh_calls = []
    fresh_carries = []

    def _token_and_rows(lh, h, rows):
        fresh_calls.append((tuple(lh.shape), tuple(h.shape), rows))
        token = proposer.draft_model.compute_logits(lh[:rows]).argmax(-1)
        carry = h[:rows].clone()
        fresh_carries.append(carry)
        return token.to(torch.int32), carry

    proposer._draft_token_and_rows = _token_and_rows
    last = torch.tensor([2, 6, 6, 6], dtype=torch.int64, device=device)
    positions = torch.arange(100, 116, dtype=torch.int32, device=device)
    proposer._prepare_draft_inputs = lambda *a, **kw: (
        torch.zeros(16, dtype=torch.int32, device=device),
        positions,
        last,
        np.zeros(2, dtype=np.int32),
    )

    raw_last = torch.zeros((16, hidden_size), device=device)
    raw_last[:2, 0] = torch.tensor([13.0, 29.0])
    raw_hidden = torch.arange(16 * carry_hidden_size, dtype=torch.float32).view(
        16, carry_hidden_size
    )
    loop_hidden_seen = []

    def _forward_draft(
        *, input_ids, positions, target_hidden_states, step_idx, draft_rows=None, **_
    ):
        if step_idx == 0:
            return raw_last, raw_hidden
        loop_hidden_seen.append(target_hidden_states)
        n = input_ids.shape[0]
        out = torch.full((n, hidden_size), 7.0, device=device)
        return out, target_hidden_states

    proposer._forward_draft = _forward_draft
    monkeypatch.setattr(envs, "VLLM_TPU_DRAFT_CARRY_FUSED", False)
    monkeypatch.setattr(envs, "VLLM_TPU_DRAFT_CARRY_ROWS_FRESH", False)
    monkeypatch.setattr(envs, "VLLM_TPU_DRAFT_ROWS_FRESH", True, raising=False)

    drafts = proposer.propose(
        sampled_token_ids=[[0], [0]],
        discard_sampled_tokens_req_indices=[],
        num_rejected_tokens_np=None,
        scheduler_output=SimpleNamespace(num_scheduled_tokens={}),
    )
    assert drafts == [[13, 7], [29, 7]]
    assert fresh_calls == [((16, hidden_size), (16, carry_hidden_size), 4)]
    # Step 0's token came from _draft_token_and_rows, not the plain propose.
    assert (4, hidden_size) not in propose_seen
    assert fresh_carries[0].data_ptr() != raw_hidden.data_ptr()
    assert len(loop_hidden_seen) == 1
    torch.testing.assert_close(loop_hidden_seen[0], raw_hidden[:4], rtol=0, atol=0)


def test_precompile_draft_rows_fresh_warms_each_capacity_and_rows(monkeypatch):
    """_precompile_compute_logits warms _draft_token_and_rows for every
    num_reqs bucket below each capacity, with distinct (cap, hidden_size) and
    (cap, target_hidden_size) inputs; nothing when the flag is off."""
    from contextlib import nullcontext

    from vllm_torchtpu.models.qwen4_exp.experimental import envs
    from vllm_torchtpu.models.qwen4_exp.experimental.spec_decode import eagle3

    proposer = make_proposer(draft_tp=1, method="mtp")
    proposer._draft_rows = True
    proposer.draft_model = SimpleNamespace(
        config=SimpleNamespace(hidden_size=16),
        target_hidden_size=64,
    )
    proposer.runner = SimpleNamespace(
        device=torch.device("cpu"),
        max_num_reqs=16,
        num_reqs_max_model_len=16,
        num_reqs_most_model_len=8,
        num_reqs_paddings=[4, 8, 16],
        num_tokens_paddings=[8, 16],
        _hidden_states_dtype=torch.bfloat16,
        _precompile_timed=lambda _name: nullcontext(),
    )
    monkeypatch.setattr(eagle3, "synchronize_tensors", lambda *_a, **_kw: None)
    proposer._draft_propose_token = lambda h: h[:, 0]
    seen = []
    proposer._draft_token_and_rows = lambda lh, h, rows: (
        seen.append((tuple(lh.shape), tuple(h.shape), rows, lh is not h)) or (h, h)
    )

    monkeypatch.setattr(envs, "VLLM_TPU_DRAFT_ROWS_FRESH", False, raising=False)
    proposer._precompile_compute_logits()
    assert seen == []

    monkeypatch.setattr(envs, "VLLM_TPU_DRAFT_ROWS_FRESH", True, raising=False)
    proposer._precompile_compute_logits()
    assert seen == [
        ((8, 16), (8, 64), 4, True),
        ((16, 16), (16, 64), 4, True),
        ((16, 16), (16, 64), 8, True),
    ]
