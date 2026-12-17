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
"""CPU unit tests for Draft ASM (draft_asm, draft_one, draft_cap)."""

from types import SimpleNamespace

import pytest
import torch

from vllm_torchtpu import envs
from vllm_torchtpu.spec_decode import draft_asm, draft_cap, draft_one, eagle3


def _make_stub_proposer(
    *,
    max_num_reqs: int = 8,
    num_spec_tokens: int = 3,
    draft_rows: bool = True,
    fused_loop: bool = True,
) -> SimpleNamespace:
    runner = SimpleNamespace(
        max_num_reqs=max_num_reqs,
        uses_mrope=False,
        _fence_spec_kv_under_token_copy=False,
        _dp_lockstep_enabled=lambda: False,
    )
    return SimpleNamespace(
        runner=runner,
        speculative_config=SimpleNamespace(
            num_speculative_tokens=num_spec_tokens,
            draft_tensor_parallel_size=None,
        ),
        advance_draft_positions=True,
        bucketed_drafts=False,
        _draft_rows=draft_rows,
        _mtp_fused_loop=object() if fused_loop else None,
        _seed_extras={},
    )


def test_draft_asm_init_and_static(monkeypatch):
    monkeypatch.setenv("VLLM_TPU_DRAFT_ASM_FOLD", "1")
    monkeypatch.setenv("VLLM_TPU_DRAFT_SEED_FUSED", "0")
    monkeypatch.setenv("VLLM_TPU_SPEC_TAIL_REJ_PAD", "0")
    ctl = draft_asm.DraftAsm(_make_stub_proposer(draft_rows=True))
    assert ctl._static() == "seed_flags"

    monkeypatch.setenv("VLLM_TPU_DRAFT_SEED_FUSED", "1")
    ctl = draft_asm.DraftAsm(_make_stub_proposer(draft_rows=True))
    assert ctl._static() == "tail_flags"

    monkeypatch.setenv("VLLM_TPU_SPEC_TAIL_REJ_PAD", "1")
    ctl = draft_asm.DraftAsm(_make_stub_proposer(draft_rows=False))
    assert ctl._static() == "draft_rows"

    ctl = draft_asm.DraftAsm(_make_stub_proposer(draft_rows=True))
    assert ctl._static() == ""


@pytest.mark.parametrize(
    ("num_reqs", "width", "max_reqs", "k"),
    [
        (2, 4, 8, 3),
        (4, 4, 4, 2),
        (3, 6, 8, 4),
    ],
)
def test_tail_bonus_rejected_and_fold_source(num_reqs, width, max_reqs, k):
    inv = draft_asm.INVALID_TOKEN_ID
    next_tokens = torch.full((width, k + 1), inv, dtype=torch.int32)
    num_draft = torch.full((width,), k, dtype=torch.int32)
    for r in range(width):
        # Accept varying prefix lengths (1..k+1 valid tokens).
        n_valid = (r % (k + 1)) + 1
        for c in range(n_valid):
            next_tokens[r, c] = 100 + r * 10 + c

    bonus, rejected = draft_asm.tail_bonus_rejected(
        next_tokens, num_draft, torch.tensor(num_reqs, dtype=torch.int64), max_reqs
    )
    assert bonus.shape == (max_reqs,)
    assert rejected.shape == (max_reqs,)

    exp_bonus = torch.zeros(max_reqs, dtype=torch.int32)
    exp_rej = torch.zeros(max_reqs, dtype=torch.int32)
    for r in range(num_reqs):
        valid = [int(v) for v in next_tokens[r].tolist() if v != inv]
        exp_bonus[r] = valid[-1]
        exp_rej[r] = max(0, int(num_draft[r]) - len(valid) + 1)
    assert torch.equal(bonus, exp_bonus)
    assert torch.equal(rejected, exp_rej)

    p = width
    token0 = torch.arange(10, 10 + p, dtype=torch.int32)
    rest = tuple(
        torch.arange(20 + i * 10, 20 + i * 10 + p, dtype=torch.int32)
        for i in range(k - 1)
    )
    src = draft_asm.fold_source(
        token0, rest, bonus, torch.tensor(num_reqs, dtype=torch.int64), max_reqs
    )
    assert src.shape == (max_reqs * (1 + k),)
    src_2d = src.view(max_reqs, 1 + k)
    for r in range(max_reqs):
        if r < num_reqs:
            expected_row = [int(exp_bonus[r]), int(token0[r])] + [
                int(t[r]) for t in rest
            ]
        else:
            expected_row = [0] * (1 + k)
        assert src_2d[r].tolist() == expected_row


def test_draft_asm_apply_decisions():
    # All ranks wish fold, no disable, no mismatch, identical fingerprint.
    ctl = draft_asm.DraftAsm(_make_stub_proposer())
    ctl.apply([[1, 0, 0, 0, 42], [1, 0, 0, 0, 42]])
    assert ctl.agreed is True
    assert ctl.failed is False

    # Local disable on rank 1 -> permanently failed.
    ctl_dis = draft_asm.DraftAsm(_make_stub_proposer())
    ctl_dis.apply([[1, 0, 0, 0, 42], [1, 1, 0, 0, 42]])
    assert ctl_dis.agreed is False
    assert ctl_dis.failed is True

    # CHECK mismatch -> permanently failed.
    ctl_mm = draft_asm.DraftAsm(_make_stub_proposer())
    ctl_mm.check_steps = 2
    ctl_mm.check_pending = True
    ctl_mm.apply([[1, 0, 1, 0, 42], [1, 0, 1, 1, 42]])
    assert ctl_mm.agreed is False
    assert ctl_mm.failed is True

    # Unequal warm-key fingerprint -> permanently failed.
    ctl_fp = draft_asm.DraftAsm(_make_stub_proposer())
    ctl_fp.apply([[1, 0, 0, 0, 42], [1, 0, 0, 0, 99]])
    assert ctl_fp.agreed is False
    assert ctl_fp.failed is True


def test_draft_asm_assemble_tail(monkeypatch):
    ctl = draft_asm.DraftAsm(_make_stub_proposer(max_num_reqs=4, num_spec_tokens=2))
    nt = torch.zeros((4, 3), dtype=torch.int32)
    dl = torch.tensor([2, 2, 0, 0], dtype=torch.int32)
    src = torch.arange(12, dtype=torch.int32)
    rej = torch.tensor([1, 0, 0, 0], dtype=torch.int32)
    tokens = [
        torch.tensor([5, 6, 0, 0], dtype=torch.int32),
        torch.tensor([7, 8, 0, 0], dtype=torch.int32),
    ]
    res = draft_asm.DraftAsmResult(
        src=src,
        num_rejected=rej,
        next_tokens=nt,
        draft_lengths=dl,
        num_reqs=2,
        tokens=tokens,
    )
    runner = SimpleNamespace(drafter=SimpleNamespace(bucketed_drafts=False))
    state = SimpleNamespace(
        spec_decode_metadata_list=[
            SimpleNamespace(draft_lengths=dl, draft_lengths_cpu=[2, 2])
        ],
        num_reqs_list=[2],
    )

    monkeypatch.setenv("VLLM_TPU_SPEC_TAIL_COMPILED", "1")
    monkeypatch.setenv("VLLM_TPU_SPEC_TAIL_REJ_PAD", "1")
    out, returned = ctl.assemble_tail(runner, res, [nt], state)
    assert out is not None
    assert returned is res
    assert torch.equal(out[0][0], src)
    assert out[1] == {0: 0, 1: 1}
    assert torch.equal(out[2], rej)
    assert out[3] == {0: 2, 1: 2}

    # With tail flag off, falls back to eager drafts tensor.
    monkeypatch.setenv("VLLM_TPU_SPEC_TAIL_REJ_PAD", "0")
    out_miss, eager = ctl.assemble_tail(runner, res, [nt], state)
    assert out_miss is None
    assert torch.equal(eager, torch.tensor([[5, 7], [6, 8]], dtype=torch.int32))
    assert ctl.stats["tail_miss"] == 1


@pytest.mark.parametrize(("n", "rows"), [(6, 4), (4, 4), (4, 6)])
def test_carry_rows(n, rows):
    x = torch.arange(n * 3, dtype=torch.float32).view(n, 3) + 1.0
    got = draft_one.carry_rows(x, rows)
    assert got.shape == (rows, 3)
    if rows <= n:
        assert torch.equal(got, x[:rows])
    else:
        assert torch.equal(got[:n], x)
        assert torch.equal(got[n:], torch.zeros((rows - n, 3), dtype=x.dtype))


def test_async_seed_inputs_num_rows_and_seed_cl():
    inv = eagle3.INVALID_TOKEN_ID
    width, k, num_reqs, p, num_rows, max_reqs = 4, 3, 2, 4, 6, 8
    next_tokens = torch.full((width, k + 1), inv, dtype=torch.int32)
    # req 0: 2 valid tokens -> 2 rejected, bonus = 101
    next_tokens[0, :2] = torch.tensor([100, 101], dtype=torch.int32)
    # req 1: 4 valid tokens -> 0 rejected, bonus = 203
    next_tokens[1, :4] = torch.tensor([200, 201, 202, 203], dtype=torch.int32)
    num_draft = torch.tensor([3, 3, 0, 0], dtype=torch.int32)
    qsl = torch.tensor([0, 4, 8, 8, 8, 8, 8], dtype=torch.int32)
    input_ids = torch.arange(16, dtype=torch.int32)
    seq_lens = torch.tensor([10, 20, 0, 0, 0, 0], dtype=torch.int32)
    positions = torch.arange(100, 116, dtype=torch.int32)
    n_dev = torch.tensor(num_reqs, dtype=torch.int64)

    base = eagle3._async_seed_inputs_impl(
        next_tokens, num_draft, qsl, n_dev, input_ids, p, num_rows
    )
    assert len(base) == 5
    _, gather_indices, num_rejected, rows, rejected_pad = base
    assert rows.shape == (num_rows,)
    assert torch.equal(rows[:p], gather_indices)
    assert torch.equal(rows[p:], torch.full((num_rows - p,), -1, dtype=rows.dtype))
    assert rejected_pad.shape == (num_rows,)
    assert torch.equal(rejected_pad[:width], num_rejected)
    assert torch.equal(
        rejected_pad[width:], torch.zeros(num_rows - width, dtype=num_rejected.dtype)
    )

    cl_out = draft_one._seed_cl_impl(
        next_tokens,
        num_draft,
        qsl,
        n_dev,
        input_ids,
        seq_lens,
        positions,
        p,
        num_rows,
        max_reqs,
    )
    assert len(cl_out) == 10
    assert torch.equal(cl_out[draft_one.SEED_SEQ1], seq_lens + 1 - rejected_pad)
    exp_pos_carry = positions[gather_indices.clamp_min(0)]
    assert torch.equal(cl_out[draft_one.SEED_POSC], exp_pos_carry)
    assert torch.equal(cl_out[draft_one.SEED_POS1], exp_pos_carry + 1)


def test_draft_one_apply_stage_bits(monkeypatch):
    monkeypatch.setenv("VLLM_TPU_DRAFT_ASM_FOLD", "1")
    monkeypatch.setenv("VLLM_TPU_DRAFT_ASM_CARRY_LOOP", "1")
    monkeypatch.setenv("VLLM_TPU_DRAFT_ASM_ONE", "1")
    ctl = draft_one.DraftOne(_make_stub_proposer())

    all_bits = draft_one.BIT_FOLD | draft_one.BIT_CL | draft_one.BIT_ONE
    ctl.apply([[all_bits, 0, 0, 0, 7], [all_bits, 0, 0, 0, 7]])
    assert ctl.agreed is True
    assert ctl.cl_agreed is True
    assert ctl.one_agreed is True

    # Rank 1 drops BIT_ONE -> fold and carry-loop stay on, draft-one turns off.
    no_one = draft_one.BIT_FOLD | draft_one.BIT_CL
    ctl.apply([[all_bits, 0, 0, 0, 7], [no_one, 0, 0, 0, 7]])
    assert ctl.agreed is True
    assert ctl.cl_agreed is True
    assert ctl.one_agreed is False


def test_draft_one_carry_loop_runs_without_keep_rows(monkeypatch):
    monkeypatch.setenv("VLLM_TPU_DRAFT_ASM_FOLD", "1")
    monkeypatch.setenv("VLLM_TPU_DRAFT_ASM_CARRY_LOOP", "1")
    proposer = _make_stub_proposer(max_num_reqs=4, num_spec_tokens=2)
    ctl = draft_one.DraftOne(proposer)
    ctl.agreed = True
    ctl.cl_agreed = True

    chunk = SimpleNamespace(num_reqs=2)
    p_rows, cap, h = 4, 4, 8
    pos_carry = torch.arange(p_rows, dtype=torch.int32)
    pos1 = pos_carry + 1
    seq1 = torch.ones(cap, dtype=torch.int32)
    bonus = torch.zeros(4, dtype=torch.int32)
    rej = torch.zeros(4, dtype=torch.int32)
    n_dev = torch.tensor(2, dtype=torch.int64)
    seed_out = (
        None,
        None,
        None,
        None,
        rej,
        seq1,
        bonus,
        rej,
        pos_carry,
        pos1,
    )
    st = draft_one._Step1(
        mode="fold",
        chunk=chunk,
        next_tokens=torch.zeros((4, 3), dtype=torch.int32),
        num_reqs=2,
        seed=seed_out,
        num_reqs_dev=n_dev,
    )
    ctl.step = st
    last_hidden = torch.randn((cap, h))
    hidden = torch.randn((cap, h))
    # Pre-register the warm key matching _cl_args so _cl_ready succeeds.
    expected_args = ctl._cl_args(st, last_hidden, hidden)
    ctl.warm["carry_loop"].add(draft_asm._key(*expected_args))

    fake_cl_out = (
        torch.tensor([11, 12, 0, 0], dtype=torch.int32),
        torch.tensor([21, 22, 0, 0], dtype=torch.int32),
        torch.zeros(12, dtype=torch.int32),
    )
    monkeypatch.setattr(ctl, "_run_carry_loop", lambda _st, _args: fake_cl_out)

    # Note: keep_rows was NOT called, so st.raw starts as None.
    assert st.raw is None
    res = ctl.carry(
        chunk,
        torch.arange(8, dtype=torch.int32),
        torch.arange(p_rows, dtype=torch.int64),
        None,
        hidden,
        last_hidden,
    )
    assert st.raw == (last_hidden, hidden)
    assert st.used == "cl"
    assert res is not None
    assert torch.equal(res[0], pos_carry)
    assert torch.equal(res[1], fake_cl_out[0])


def test_check_mode_without_seed_extras_and_ov_i(monkeypatch):
    monkeypatch.setenv("VLLM_TPU_DRAFT_ASM_FOLD", "1")
    monkeypatch.setenv("VLLM_TPU_DRAFT_ASM_CARRY_LOOP", "1")
    proposer = _make_stub_proposer(max_num_reqs=4, num_spec_tokens=2)
    ctl = draft_one.DraftOne(proposer)

    seq_lens = torch.tensor([10, 12, 0, 0], dtype=torch.int32)
    rej_pad = torch.tensor([1, 0, 0, 0], dtype=torch.int32)
    seq1 = seq_lens + 1 - rej_pad
    pos_carry = torch.tensor([5, 6, 0, 0], dtype=torch.int32)
    pos1 = pos_carry + 1
    tok0 = torch.tensor([7, 8, 0, 0], dtype=torch.int32)
    tok1 = torch.tensor([9, 10, 0, 0], dtype=torch.int32)
    src = torch.zeros(12, dtype=torch.int32)
    chunk = SimpleNamespace(
        num_reqs=2,
        attn_ctx=SimpleNamespace(seq_lens=seq_lens),
    )
    nt = torch.zeros((4, 3), dtype=torch.int32)
    st = draft_one._Step1(
        mode="check",
        chunk=chunk,
        next_tokens=nt,
        num_reqs=2,
        seed=(None, None, None, None, rej_pad, seq1, src, rej_pad, pos_carry, pos1),
        cl=(tok0, tok1, src),
    )
    ctl.step = st
    # _seed_extras is empty (base seed path does not populate it).
    assert proposer._seed_extras == {}
    ctl._check_draft_side(st, [[tok0, tok1]], [pos_carry])
    assert ctl.check_mismatches == 0
    assert st.mismatches == []

    # ov_i != 0 in seed() clears self.step so partial-prefill chunks do not
    # trigger a false coverage mismatch.
    ctl.step = st
    assert ctl.seed(chunk, nt, torch.zeros(4, dtype=torch.int32), 2, ov_i=1) is None
    assert ctl.step is None


def test_draft_cap_rows_and_ab_choices(monkeypatch):
    assert draft_cap.cap_rows(16, 64) == 16
    assert draft_cap.cap_rows(64, 32) == 32

    monkeypatch.setenv("VLLM_TPU_DRAFT_ASM_AB", "1")
    assert envs.VLLM_TPU_DRAFT_ASM_AB == "1"
    monkeypatch.setenv("VLLM_TPU_DRAFT_ASM_AB", "invalid_choice")
    with pytest.raises(ValueError, match="VLLM_TPU_DRAFT_ASM_AB"):
        _ = envs.VLLM_TPU_DRAFT_ASM_AB
