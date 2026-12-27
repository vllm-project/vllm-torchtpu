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
"""TPU_SPEC_VERIFY_ROW_SPLIT: the non-greedy verify's per-row work on 1/tp of
the rows per rank, all-gathered, gives the unsplit tokens bit for bit.

Runs the eager impl on CPU with the TP all-gather emulated: every rank's
block is computed first, then the gather returns them in rank order."""

from types import SimpleNamespace
from unittest import mock

import pytest
import torch
import torch._dynamo

from vllm_torchtpu.distributed import pallas_all_reduce
from vllm_torchtpu.layers.adapter.sample import rejection_sampler as rs


def _segment_info(counts):
    segment_ids, group_indices = [], []
    for seq, n in enumerate(counts):
        segment_ids += [seq] * n
        group_indices += list(range(n))
    return (
        torch.tensor(segment_ids, dtype=torch.int64),
        torch.tensor(group_indices, dtype=torch.int32),
    )


def _batch(seed=0, synthetic=True, vocab=256):
    g = torch.Generator().manual_seed(seed)
    counts = [3, 4, 3, 2]  # 12 verify rows: 6 per rank at tp 2, 3 at tp 4
    total = sum(counts)
    segment_ids, group_indices = _segment_info(counts)
    draft = torch.randint(0, vocab, (total,), generator=g, dtype=torch.int32)
    draft[5] = -1  # a placeholder draft slot
    target = torch.randn(total, vocab, generator=g) * 3
    # Some drafts on the row's argmax, so the real path accepts a few.
    draft[0] = int(target[0].argmax())
    draft[7] = int(target[7].argmax())
    batch = dict(
        draft_token_ids=draft,
        target_logits=target.to(torch.bfloat16),
        num_draft_tokens=torch.tensor(counts, dtype=torch.int32),
        bonus_token_ids=torch.randint(0, vocab, (4,), generator=g, dtype=torch.int32),
        segment_ids=segment_ids,
        group_indices=group_indices,
        max_draft_tokens=max(counts),
        # Greedy, top-p 0.95 (the served config), top-k and plain rows.
        temperatures=torch.tensor(
            [0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 0.7, 0.7, 0.7, 1.3, 1.3]
        )
        .view(-1, 1)
        .to(torch.bfloat16),
        top_k=torch.tensor([0, 0, 0, 0, 0, 0, 0, 5, 5, 5, 0, 0], dtype=torch.int32).view(
            -1, 1
        ),
        top_p=torch.tensor(
            [1.0, 1.0, 1.0, 0.95, 0.95, 0.95, 0.95, 1.0, 1.0, 1.0, 0.8, 0.8]
        ).view(-1, 1),
        accept_u=torch.rand(total, generator=g),
        recover_u=torch.rand(total, vocab, generator=g),
        synthetic_conditional_rates=(
            torch.tensor([0.7, 0.5, 0.3, 0.2]) if synthetic else None
        ),
        synthetic_mode=synthetic,
    )
    return batch


def _split_run(batch, tp, fault=None):
    """Every rank's output under the split, the all-gather emulated: a first
    pass records each rank's per-row words, a second hands every rank their
    concatenation in rank order. ``fault``: "rank" makes each rank compute
    the next rank's block, "order" gathers the blocks in reverse order."""
    words = {}

    def record(x, dim=0):
        words[current["rank"]] = x.clone()
        return torch.cat([x] * tp, dim=dim)

    def gather(x, dim=0):
        order = range(tp - 1, -1, -1) if fault == "order" else range(tp)
        return torch.cat([words[r] for r in order], dim=dim)

    current = {}
    outs = []
    for stub in (record, gather):
        outs = []
        with mock.patch.object(pallas_all_reduce, "tp_all_gather", stub):
            for r in range(tp):
                current["rank"] = r
                block = (r + 1) % tp if fault == "rank" else r
                outs.append(
                    rs._random_rejection_sample_with_segment_impl(
                        **batch,
                        row_split_rank=torch.tensor([block], dtype=torch.int32),
                        row_split_tp=tp,
                    )
                )
    return outs, words


def _unsplit_rows(batch):
    """The unsplit path's per-row (argmax, recovered, p(draft)) on all rows."""
    draft = batch["draft_token_ids"].to(torch.int64)
    logits = batch["target_logits"]
    argmax = torch.argmax(logits, dim=-1).to(torch.int32)
    probs = rs._target_probs(
        logits, batch["temperatures"], batch["top_k"], batch["top_p"], 0, True, True
    )
    p = probs.gather(-1, draft.clamp(min=0).unsqueeze(-1)).squeeze(-1)
    recovered = rs._recover_tokens(
        logits,
        draft,
        batch["temperatures"],
        batch["top_k"],
        batch["top_p"],
        batch["recover_u"],
        0,
        True,
        None,
        target_probs=probs,
        target_logits_argmax=argmax,
    )
    return argmax, recovered.to(torch.int32), p


@pytest.mark.parametrize("synthetic", [True, False], ids=["synthetic", "real"])
@pytest.mark.parametrize("tp", [2, 4])
@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_row_split_matches_unsplit(monkeypatch, synthetic, tp, seed):
    monkeypatch.setenv("TPU_SPEC_SYNTHETIC_FULL_VERIFY_SAMPLER", "1")
    batch = _batch(seed, synthetic)
    expected = rs._random_rejection_sample_with_segment_impl(**batch)
    outs, words = _split_run(batch, tp)
    for out in outs:
        assert torch.equal(out, expected)
    # Per row, bit for bit: ids and probability bits.
    gathered = torch.cat([words[r] for r in range(tp)], dim=0)
    argmax, recovered, p = _unsplit_rows(batch)
    assert torch.equal(gathered[:, 0], argmax)
    assert torch.equal(gathered[:, 1], recovered)
    assert torch.equal(gathered[:, 2], p.view(torch.int32))


def _with_q(batch, seed):
    """`batch` plus a draft distribution q (probabilistic drafting): each
    valid row's draft is sampled from its q, so q(x) > 0; one row puts all
    of q on its draft (residual = p minus that entry)."""
    g = torch.Generator().manual_seed(100 + seed)
    rows, vocab = batch["target_logits"].shape
    q = torch.softmax(torch.randn(rows, vocab, generator=g) * 2, dim=-1)
    draft = torch.multinomial(q, 1, generator=g).view(-1).to(torch.int32)
    draft[5] = -1
    q[2] = 0.0
    q[2, int(draft[2])] = 1.0
    return dict(batch, draft_token_ids=draft, draft_probs=q)


@pytest.mark.parametrize("synthetic", [True, False], ids=["synthetic", "real"])
@pytest.mark.parametrize("tp", [2, 4])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_row_split_with_q_matches_unsplit(monkeypatch, synthetic, tp, seed):
    """Probabilistic drafting (q given): q's rows split with the logits, the
    recovery from max(0, p - q) and the ratio test's q(x) give the unsplit
    tokens; the fourth per-row word is q(x) bit for bit."""
    monkeypatch.setenv("TPU_SPEC_SYNTHETIC_FULL_VERIFY_SAMPLER", "1")
    batch = _with_q(_batch(seed, synthetic), seed)
    expected = rs._random_rejection_sample_with_segment_impl(**batch)
    outs, words = _split_run(batch, tp)
    for out in outs:
        assert torch.equal(out, expected)
    gathered = torch.cat([words[r] for r in range(tp)], dim=0)
    assert gathered.shape[1] == 4
    draft = batch["draft_token_ids"].to(torch.int64).clamp(min=0)
    q_x = batch["draft_probs"].gather(-1, draft.unsqueeze(-1)).squeeze(-1)
    assert torch.equal(gathered[:, 3], q_x.view(torch.int32))
    # Recovery reads q: the one-hot-q (greedy drafting) recovery differs on
    # some row, so the split is not silently dropping q.
    probs = rs._target_probs(
        batch["target_logits"], batch["temperatures"], batch["top_k"],
        batch["top_p"], 0, True, True,
    )
    with_q = rs._recover_tokens(
        batch["target_logits"], batch["draft_token_ids"].to(torch.int64),
        batch["temperatures"], batch["top_k"], batch["top_p"],
        batch["recover_u"], 0, True, batch["draft_probs"], target_probs=probs,
    )
    assert torch.equal(gathered[:, 1], with_q.to(torch.int32))


def _split_run_q_block(batch, tp, shift=0):
    """`_split_run` with each rank handed only its row block of q
    (``draft_probs_split``, what the vocab-parallel q all-to-all delivers).
    ``shift``: rank r gets block (r + shift) % tp (fault control)."""
    words = {}
    q = batch["draft_probs"]
    per = q.shape[0] // tp

    def record(x, dim=0):
        words[current["rank"]] = x.clone()
        return torch.cat([x] * tp, dim=dim)

    def gather(x, dim=0):
        return torch.cat([words[r] for r in range(tp)], dim=dim)

    current = {}
    outs = []
    for stub in (record, gather):
        outs = []
        with mock.patch.object(pallas_all_reduce, "tp_all_gather", stub):
            for r in range(tp):
                current["rank"] = r
                b = (r + shift) % tp
                outs.append(
                    rs._random_rejection_sample_with_segment_impl(
                        **dict(batch, draft_probs=q[b * per : (b + 1) * per]),
                        row_split_rank=torch.tensor([r], dtype=torch.int32),
                        row_split_tp=tp,
                        draft_probs_split=True,
                    )
                )
    return outs, words


@pytest.mark.parametrize("synthetic", [True, False], ids=["synthetic", "real"])
@pytest.mark.parametrize("tp", [2, 4])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_split_q_block_matches_unsplit(monkeypatch, synthetic, tp, seed):
    """Standard (non-block) verify with q already split by rows
    (``draft_probs_split``, the dspark_vp_q all-to-all): every rank returns
    the unsplit tokens, and the per-row words (incl. q(x)) are bit for bit
    those of the full-q split."""
    monkeypatch.setenv("TPU_SPEC_SYNTHETIC_FULL_VERIFY_SAMPLER", "1")
    batch = _with_q(_batch(seed, synthetic), seed)
    expected = rs._random_rejection_sample_with_segment_impl(**batch)
    outs, words = _split_run_q_block(batch, tp)
    for out in outs:
        assert torch.equal(out, expected)
    _, full_words = _split_run(batch, tp)
    for r in range(tp):
        assert torch.equal(words[r], full_words[r])


def test_split_q_block_fault_is_caught(monkeypatch):
    """Fault control: handing each rank another rank's q block changes the
    per-row q(x) words."""
    monkeypatch.setenv("TPU_SPEC_SYNTHETIC_FULL_VERIFY_SAMPLER", "1")
    batch = _with_q(_batch(0, True), 0)
    _, good = _split_run_q_block(batch, 2)
    _, bad = _split_run_q_block(batch, 2, shift=1)
    assert any(not torch.equal(good[r][:, 3], bad[r][:, 3]) for r in range(2))


def _forward(sampler, batch, **kw):
    return sampler(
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
        **kw,
    )


def test_forward_split_q_passes_flag_and_checks_shape(monkeypatch):
    """forward(draft_probs_split=True) on the standard verify hands the flag
    to the compiled sampler after the split; a full-row q or no row split is
    refused instead of verifying with the wrong rows of q."""
    monkeypatch.setenv("TPU_SPEC_SYNTHETIC_FULL_VERIFY_SAMPLER", "1")
    batch = _with_q(_batch(0, synthetic=False), 0)
    sampler = rs.RejectionSampler()
    rank = torch.tensor([1], dtype=torch.int32)
    sampler.verify_row_split = (rank, 2)
    seen = {}

    def fake(*args):
        seen["args"] = args
        return torch.zeros(1)

    q = batch["draft_probs"]
    with mock.patch.object(rs, "_random_rejection_sample_with_segment", fake):
        _forward(sampler, batch, draft_probs=q[6:], draft_probs_split=True)
        assert seen["args"][-3] is rank and seen["args"][-2] == 2
        assert seen["args"][-1] is True
        with pytest.raises(ValueError, match="row block"):
            _forward(sampler, batch, draft_probs=q, draft_probs_split=True)
        sampler.verify_row_split = None
        with pytest.raises(ValueError, match="split over"):
            _forward(sampler, batch, draft_probs=q[6:], draft_probs_split=True)


@pytest.mark.parametrize("fault", ["rank", "order"])
def test_row_split_fault_is_caught(monkeypatch, fault):
    """Positive control: a rank sampling the wrong block, or blocks gathered
    out of order, changes the per-row results the test compares."""
    monkeypatch.setenv("TPU_SPEC_SYNTHETIC_FULL_VERIFY_SAMPLER", "1")
    batch = _batch(0, synthetic=False)
    _, words = _split_run(batch, 4, fault=fault)
    order = range(3, -1, -1) if fault == "order" else range(4)
    gathered = torch.cat([words[r] for r in order], dim=0)
    argmax, _, p = _unsplit_rows(batch)
    assert not (
        torch.equal(gathered[:, 0], argmax)
        and torch.equal(gathered[:, 2], p.view(torch.int32))
    )


def test_row_split_args_gate(monkeypatch):
    """Off (the default): no extra arguments, so the sampler's graph is the
    one compiled today. On: (rank, tp) only when the rows divide by tp and
    not the synthetic one-row recovery (with or without a draft q)."""
    from vllm_torchtpu import envs

    monkeypatch.delenv("TPU_SPEC_VERIFY_ROW_SPLIT", raising=False)
    assert envs.TPU_SPEC_VERIFY_ROW_SPLIT is False
    sampler = rs.RejectionSampler()
    logits = torch.zeros(12, 8)
    assert sampler._row_split_args(logits, None) == ()
    rank = torch.tensor([1], dtype=torch.int32)
    sampler.verify_row_split = (rank, 4)
    assert sampler._row_split_args(logits, None) == (rank, 4)
    assert sampler._row_split_args(torch.zeros(10, 8), None) == ()
    # A draft distribution q is split with the rows (standard and block).
    assert sampler._row_split_args(logits, torch.zeros(12, 8)) == (rank, 4)
    sampler.synthetic_mode = True
    monkeypatch.setenv("TPU_SPEC_SYNTHETIC_FULL_VERIFY_SAMPLER", "0")
    assert sampler._row_split_args(logits, None) == ()
    monkeypatch.setenv("TPU_SPEC_SYNTHETIC_FULL_VERIFY_SAMPLER", "1")
    assert sampler._row_split_args(logits, None) == (rank, 4)


def test_row_split_forward_passes_split(monkeypatch):
    """RejectionSampler.forward hands the split to the compiled sampler."""
    monkeypatch.setenv("TPU_SPEC_SYNTHETIC_FULL_VERIFY_SAMPLER", "1")
    batch = _batch(0, synthetic=False)
    sampler = rs.RejectionSampler()
    rank = torch.tensor([0], dtype=torch.int32)
    sampler.verify_row_split = (rank, 2)
    seen = {}

    def fake(*args):
        seen["args"] = args
        return torch.zeros(1)

    with mock.patch.object(rs, "_random_rejection_sample_with_segment", fake):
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
        )
    assert seen["args"][-2] is rank and seen["args"][-1] == 2


@pytest.mark.parametrize("with_q", [False, True], ids=["noq", "q"])
@pytest.mark.parametrize("synthetic", [True, False], ids=["synthetic", "real"])
def test_row_split_dynamo_fullgraph(monkeypatch, synthetic, with_q):
    """The split traces in one Dynamo graph (the sampler is compiled with
    fullgraph=True); the gather stub stands in for the TP collective."""
    monkeypatch.setenv("TPU_SPEC_SYNTHETIC_FULL_VERIFY_SAMPLER", "1")
    batch = _batch(1, synthetic)
    if with_q:
        batch = _with_q(batch, 1)
    expected = rs._random_rejection_sample_with_segment_impl(**batch)
    tp = 2
    rank = torch.tensor([0], dtype=torch.int32)

    def gather(x, dim=0):
        # Rank 0's block, then rank 1's block recomputed: the eager split
        # values, so the compiled output must equal the unsplit tokens.
        return torch.cat([x, other], dim=dim)

    _, words = _split_run(batch, tp)
    other = words[1]
    torch._dynamo.reset()
    with mock.patch.object(pallas_all_reduce, "tp_all_gather", gather):
        fn = torch.compile(
            rs._random_rejection_sample_with_segment_impl,
            backend="eager",
            fullgraph=True,
        )
        out = fn(**batch, row_split_rank=rank, row_split_tp=tp)
    torch._dynamo.reset()
    assert torch.equal(out, expected)


@pytest.mark.parametrize("min_rows,split", [(16, False), (12, True), (0, True)])
def test_min_rows_gate(monkeypatch, min_rows, split):
    """TPU_SPEC_VERIFY_ROW_SPLIT_MIN_ROWS: a 12-row bucket below the minimum
    passes no split arguments (the flag-off graph, so bitwise the flag-off
    tokens); at or above it, the split, whose tokens equal the unsplit ones."""
    monkeypatch.setenv("TPU_SPEC_SYNTHETIC_FULL_VERIFY_SAMPLER", "1")
    monkeypatch.setenv("TPU_SPEC_VERIFY_ROW_SPLIT_MIN_ROWS", str(min_rows))
    batch = _batch(0, synthetic=True)
    sampler = rs.RejectionSampler()
    rank = torch.tensor([0], dtype=torch.int32)
    sampler.verify_row_split = (rank, 4)
    args = sampler._row_split_args(batch["target_logits"], None)
    assert (args == (rank, 4)) is split
    expected = rs._random_rejection_sample_with_segment_impl(**batch)
    if split:
        outs, _ = _split_run(batch, 4)
        assert all(torch.equal(o, expected) for o in outs)
    else:
        # Below the minimum the sampler gets exactly the flag-off call (no
        # extra arguments), so its tokens are the flag-off tokens bit for bit.
        sampler.verify_row_split = None
        assert sampler._row_split_args(batch["target_logits"], None) == args
        assert torch.equal(
            rs._random_rejection_sample_with_segment_impl(**batch), expected
        )


def test_min_rows_gate_fault(monkeypatch):
    """Positive control: a gate that split below the minimum would hand the
    sampler split arguments; the check above would see them."""
    monkeypatch.setenv("TPU_SPEC_VERIFY_ROW_SPLIT_MIN_ROWS", "32")
    sampler = rs.RejectionSampler()
    sampler.verify_row_split = (torch.tensor([0], dtype=torch.int32), 4)
    assert sampler._row_split_args(torch.zeros(12, 8), None) == ()
    monkeypatch.setenv("TPU_SPEC_VERIFY_ROW_SPLIT_MIN_ROWS", "8")
    assert sampler._row_split_args(torch.zeros(12, 8), None) != ()


def test_min_rows_keeps_placeholders(monkeypatch):
    """The new env leaves the sampler graph's inputs unchanged where it does
    not change the decision (both values split at 40/48 rows)."""
    from tests.utils.placeholder_signature import assert_flag_keeps_placeholders

    monkeypatch.setenv("TPU_SPEC_SYNTHETIC_FULL_VERIFY_SAMPLER", "1")
    vocab = 64

    def make_args(t):
        g = torch.Generator().manual_seed(t)
        n_req, per = 8, t // 8  # request-shaped inputs keep one shape
        return (
            torch.randint(0, vocab, (t,), generator=g, dtype=torch.int32),
            torch.randn(t, vocab, generator=g),
            torch.full((n_req,), per, dtype=torch.int32),
            torch.zeros(n_req, dtype=torch.int32),
            torch.arange(t, dtype=torch.int64) // per,
            (torch.arange(t) % per).to(torch.int32),
            torch.ones(t, 1),
            torch.zeros(t, 1, dtype=torch.int32),
            torch.full((t, 1), 0.95),
            torch.rand(t, generator=g),
            torch.rand(t, vocab, generator=g),
        )

    sampler = rs.RejectionSampler()
    sampler.verify_row_split = (torch.tensor([1], dtype=torch.int32), 4)

    def fn(draft, logits, nd, bonus, seg, grp, temps, tk, tpp, au, ru):
        return sampler(
            draft_token_ids=draft, num_draft_tokens=nd, target_logits=logits,
            bonus_token_ids=bonus, segment_ids=seg, group_indices=grp,
            max_draft_tokens=8, temperatures=temps, top_k=tk, top_p=tpp,
            accept_u=au, recover_u=ru, do_sampling=True,
        )

    def stub(x, dim=0):
        return torch.cat([x] * 4, dim=dim)

    with mock.patch.object(
        rs, "_random_rejection_sample_with_segment",
        rs._random_rejection_sample_with_segment_impl,
    ), mock.patch.object(pallas_all_reduce, "tp_all_gather", stub):
        assert_flag_keeps_placeholders(
            fn, make_args, flag="TPU_SPEC_VERIFY_ROW_SPLIT_MIN_ROWS",
            monkeypatch=monkeypatch, num_tokens=(40, 48), values=(0, 32),
        )


def _emulated_row_block_op(calls):
    """CPU stand-in for the dynamic-slice jax op of
    TPU_SPEC_VERIFY_ROW_SPLIT_SLICE: rows ``start`` onward."""

    def op(x, start, *, per_rank):
        calls.append((tuple(x.shape), per_rank))
        s = int(start.view(-1)[0])
        return x[s : s + per_rank].clone()

    return op


@pytest.mark.parametrize("rows,tp", [(96, 8), (128, 8), (24, 4)])
def test_row_block_slice_matches_reshape(monkeypatch, rows, tp):
    """TPU_SPEC_VERIFY_ROW_SPLIT_SLICE: every rank's block of the logits and
    the recovery uniforms, and so its (argmax, recovered, probability) rows,
    equal the reshape block slice bit for bit."""
    gen = torch.Generator().manual_seed(rows)
    vocab = 300
    logits = torch.randn(rows, vocab, generator=gen).to(torch.bfloat16)
    draft = torch.randint(0, vocab, (rows,), generator=gen)
    temps = torch.ones(rows, 1)
    top_k = torch.zeros(rows, 1, dtype=torch.int32)
    top_p = torch.full((rows, 1), 0.95)
    recover_u = torch.rand(rows, vocab, generator=gen)
    per_rank = rows // tp
    for r in range(tp):
        rank = torch.tensor([r], dtype=torch.int32)
        monkeypatch.setattr(rs, "_ROW_BLOCK_OP", None)
        want = rs._verify_rows_block(
            logits, draft, temps, top_k, top_p, recover_u, rank, tp, 0, True, False
        )
        calls = []
        monkeypatch.setattr(rs, "_ROW_BLOCK_OP", _emulated_row_block_op(calls))
        got = rs._verify_rows_block(
            logits, draft, temps, top_k, top_p, recover_u, rank, tp, 0, True, False
        )
        assert torch.equal(got, want)
        # Only the two [rows, vocab] tensors take the slice op.
        assert calls == [((rows, vocab), per_rank), ((rows, vocab), per_rank)]
        assert torch.equal(
            rs._rank_vocab_rows(recover_u, rank, per_rank),
            recover_u[r * per_rank : (r + 1) * per_rank],
        )


def test_row_block_slice_unarmed_is_reshape(monkeypatch):
    monkeypatch.setattr(rs, "_ROW_BLOCK_OP", None)
    x = torch.arange(96 * 5, dtype=torch.float32).view(96, 5)
    rank = torch.tensor([5], dtype=torch.int32)
    assert torch.equal(rs._rank_vocab_rows(x, rank, 12), rs._rank_rows(x, rank, 12))


def _split_run_target_block(batch, tp, shift=0, q_block=False):
    """`_split_run` with each rank handed only its row block of the target
    logits (``target_logits_split``, what the spec_verify_logit_rows
    all-to-all delivers); recover_u stays full. ``q_block``: q is split the
    same way (``draft_probs_split``). ``shift``: rank r gets block
    (r + shift) % tp (fault control)."""
    words = {}
    logits = batch["target_logits"]
    q = batch.get("draft_probs")
    per = logits.shape[0] // tp

    def record(x, dim=0):
        words[current["rank"]] = x.clone()
        return torch.cat([x] * tp, dim=dim)

    def gather(x, dim=0):
        return torch.cat([words[r] for r in range(tp)], dim=dim)

    current = {}
    outs = []
    for stub in (record, gather):
        outs = []
        with mock.patch.object(pallas_all_reduce, "tp_all_gather", stub):
            for r in range(tp):
                current["rank"] = r
                b = (r + shift) % tp
                kw = dict(batch, target_logits=logits[b * per : (b + 1) * per])
                if q_block:
                    kw["draft_probs"] = q[r * per : (r + 1) * per]
                outs.append(
                    rs._random_rejection_sample_with_segment_impl(
                        **kw,
                        row_split_rank=torch.tensor([r], dtype=torch.int32),
                        row_split_tp=tp,
                        draft_probs_split=q_block,
                        target_logits_split=True,
                    )
                )
    return outs, words


@pytest.mark.parametrize("synthetic", [True, False], ids=["synthetic", "real"])
@pytest.mark.parametrize("tp", [2, 4])
@pytest.mark.parametrize("seed", [0, 1, 2])
@pytest.mark.parametrize("with_q", ["none", "full", "block"])
def test_split_target_block_matches_unsplit(monkeypatch, synthetic, tp, seed, with_q):
    """Equivalence (fixed seed): the verify with each rank holding only its
    row block of the target logits (spec_verify_logit_rows) returns the
    unsplit path's tokens on every rank, and its per-row words (argmax,
    recovered token, p(x) and q(x) bits) are bit for bit those of the
    full-logits row split. With greedy drafts, full q, and q split too."""
    monkeypatch.setenv("TPU_SPEC_SYNTHETIC_FULL_VERIFY_SAMPLER", "1")
    batch = _batch(seed, synthetic)
    if with_q != "none":
        batch = _with_q(batch, seed)
    expected = rs._random_rejection_sample_with_segment_impl(**batch)
    outs, words = _split_run_target_block(batch, tp, q_block=with_q == "block")
    for out in outs:
        assert torch.equal(out, expected)
    _, full_words = _split_run(batch, tp)
    for r in range(tp):
        assert torch.equal(words[r], full_words[r])


def test_split_target_block_fault_is_caught(monkeypatch):
    """Fault control: handing each rank another rank's logits block changes
    the per-row words and the tokens."""
    monkeypatch.setenv("TPU_SPEC_SYNTHETIC_FULL_VERIFY_SAMPLER", "1")
    batch = _batch(0, synthetic=False)
    expected = rs._random_rejection_sample_with_segment_impl(**batch)
    good_outs, good = _split_run_target_block(batch, 2)
    bad_outs, bad = _split_run_target_block(batch, 2, shift=1)
    assert all(torch.equal(o, expected) for o in good_outs)
    assert any(not torch.equal(good[r], bad[r]) for r in range(2))


def test_split_target_needs_row_split():
    """The impl refuses a split target without the row split."""
    batch = _batch(0, synthetic=False)
    with pytest.raises(ValueError, match="rows split"):
        rs._random_rejection_sample_with_segment_impl(
            **batch, target_logits_split=True
        )


def test_forward_split_target_passes_flags_and_checks_shape(monkeypatch):
    """forward(target_logits_split=True) hands (draft_probs_split,
    target_logits_split) to the compiled sampler after the split args, takes
    the row count from the drafts, refuses a full-row block or no row split;
    with the flag off the argument list is unchanged."""
    monkeypatch.setenv("TPU_SPEC_SYNTHETIC_FULL_VERIFY_SAMPLER", "1")
    batch = _with_q(_batch(0, synthetic=False), 0)
    sampler = rs.RejectionSampler()
    rank = torch.tensor([1], dtype=torch.int32)
    sampler.verify_row_split = (rank, 2)
    seen = {}

    def fake(*args):
        seen["args"] = args
        return torch.zeros(1)

    logits = batch["target_logits"]
    q = batch["draft_probs"]
    half = logits.shape[0] // 2
    with mock.patch.object(rs, "_random_rejection_sample_with_segment", fake):
        _forward(
            sampler,
            dict(batch, target_logits=logits[half:]),
            draft_probs=q,
            target_logits_split=True,
        )
        assert seen["args"][-4] is rank and seen["args"][-3] == 2
        assert seen["args"][-2] is False and seen["args"][-1] is True
        _forward(
            sampler,
            dict(batch, target_logits=logits[half:]),
            draft_probs=q[half:],
            draft_probs_split=True,
            target_logits_split=True,
        )
        assert seen["args"][-2] is True and seen["args"][-1] is True
        _forward(sampler, batch, draft_probs=q)
        assert seen["args"][-2] is rank and seen["args"][-1] == 2
        with pytest.raises(ValueError, match="row block"):
            _forward(sampler, batch, draft_probs=q, target_logits_split=True)
        sampler.verify_row_split = None
        with pytest.raises(ValueError, match="split over"):
            _forward(
                sampler,
                dict(batch, target_logits=logits[half:]),
                draft_probs=q,
                target_logits_split=True,
            )


def test_forward_block_mode_takes_split_target(monkeypatch):
    """Block verify (the real-serving method) takes the split target too: the
    flag goes after draft_probs_split, only when set."""
    batch = _with_q(_batch(0, synthetic=False), 0)
    sampler = rs.RejectionSampler(
        SimpleNamespace(rejection_sample_method="block", synthetic_acceptance_rates=None)
    )
    rank = torch.tensor([0], dtype=torch.int32)
    sampler.verify_row_split = (rank, 2)
    seen = {}

    def fake(*args):
        seen["args"] = args
        return torch.zeros(1)

    logits = batch["target_logits"]
    half = logits.shape[0] // 2
    with mock.patch.object(rs, "_block_rejection_sample_with_segment", fake):
        _forward(sampler, dict(batch, target_logits=logits[:half]),
                 draft_probs=batch["draft_probs"], target_logits_split=True)
        assert seen["args"][-4] is rank and seen["args"][-3] == 2
        assert seen["args"][-2] is False and seen["args"][-1] is True
        _forward(sampler, batch, draft_probs=batch["draft_probs"])
        assert seen["args"][-3] is rank and seen["args"][-1] is False


@pytest.mark.parametrize("synthetic", [True, False], ids=["synthetic", "real"])
def test_split_target_dynamo_fullgraph(monkeypatch, synthetic):
    """The split-target verify (standard and block) traces in one Dynamo
    graph, as the compiled samplers require."""
    monkeypatch.setenv("TPU_SPEC_SYNTHETIC_FULL_VERIFY_SAMPLER", "1")
    batch = _with_q(_batch(1, synthetic), 1)
    expected = rs._random_rejection_sample_with_segment_impl(**batch)
    tp = 2
    per = batch["target_logits"].shape[0] // tp
    _, words = _split_run(batch, tp)
    other = words[1]

    def gather(x, dim=0):
        return torch.cat([x, other], dim=dim)

    rank = torch.tensor([0], dtype=torch.int32)
    torch._dynamo.reset()
    with mock.patch.object(pallas_all_reduce, "tp_all_gather", gather):
        fn = torch.compile(
            rs._random_rejection_sample_with_segment_impl, backend="eager", fullgraph=True
        )
        out = fn(
            **dict(batch, target_logits=batch["target_logits"][:per]),
            row_split_rank=rank, row_split_tp=tp, draft_probs_split=False,
            target_logits_split=True,
        )
    torch._dynamo.reset()
    assert torch.equal(out, expected)
    if synthetic:
        return
    block = {k: v for k, v in batch.items()
             if k not in ("synthetic_conditional_rates", "synthetic_mode")}
    want = rs._block_rejection_sample_with_segment_impl(**block)
    torch._dynamo.reset()
    fnb = torch.compile(
        rs._block_rejection_sample_with_segment_impl, backend="eager", fullgraph=True
    )
    # Trace check only (the block split's values are covered in
    # test_block_row_split): one graph with the split target.
    with mock.patch.object(pallas_all_reduce, "tp_all_gather",
                           lambda x, dim=0: torch.cat([x, x], dim=dim)):
        got = fnb(
            **dict(block, target_logits=block["target_logits"][:per]),
            row_split_rank=rank, row_split_tp=tp, draft_probs_split=False,
            target_logits_split=True,
        )
    torch._dynamo.reset()
    assert got.shape == want.shape
