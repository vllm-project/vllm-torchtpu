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


def _split_run(batch, tp, fault=None, presplit=False):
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
                args = dict(batch)
                if presplit:
                    # TPU_SPEC_VERIFY_ROW_SPLIT_HEAD: the head delivers only
                    # this rank's block of the target rows.
                    per = batch["target_logits"].shape[0] // tp
                    args["target_logits"] = batch["target_logits"][
                        block * per : (block + 1) * per
                    ]
                outs.append(
                    rs._random_rejection_sample_with_segment_impl(
                        **args,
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
    one compiled today. On: (rank, tp) only when the rows divide by tp, no
    draft distribution, and not the synthetic one-row recovery."""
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
    assert sampler._row_split_args(logits, torch.zeros(12, 8)) == ()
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


@pytest.mark.parametrize("synthetic", [True, False], ids=["synthetic", "real"])
def test_row_split_dynamo_fullgraph(monkeypatch, synthetic):
    """The split traces in one Dynamo graph (the sampler is compiled with
    fullgraph=True); the gather stub stands in for the TP collective."""
    monkeypatch.setenv("TPU_SPEC_SYNTHETIC_FULL_VERIFY_SAMPLER", "1")
    batch = _batch(1, synthetic)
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
@pytest.mark.parametrize("synthetic", [True, False], ids=["synthetic", "real"])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_presplit_block_matches_unsplit(monkeypatch, synthetic, seed):
    """TPU_SPEC_VERIFY_ROW_SPLIT_HEAD: target_logits holding only the rank's
    block gives the unsplit tokens too."""
    monkeypatch.setenv("TPU_SPEC_SYNTHETIC_FULL_VERIFY_SAMPLER", "1")
    batch = _batch(seed, synthetic)
    expected = rs._random_rejection_sample_with_segment_impl(**batch)
    outs, _ = _split_run(batch, 4, presplit=True)
    for out in outs:
        assert torch.equal(out, expected)


def test_presplit_without_split_raises():
    """A rank's block without the row split would sample the wrong rows."""
    sampler = rs.RejectionSampler()
    with pytest.raises(ValueError, match="block"):
        sampler._row_split_args(torch.zeros(3, 8), None, 12)


def _head_emulation(tp, rows, num_reqs, hidden=16, vocab=40, fault=None):
    """compute_verify_logits_split's body on CPU, the TP collectives
    emulated from every rank's LM head shard; returns each rank's
    (bonus, target_block) and the unsplit gathered head's rows."""
    from types import SimpleNamespace

    from vllm_torchtpu.runner import tpu_runner

    g = torch.Generator().manual_seed(rows)
    shard_vocab = -(-vocab // tp)
    weight = torch.randn(tp * shard_vocab, hidden, generator=g).to(torch.bfloat16)
    states = torch.randn(rows + 5, hidden, generator=g).to(torch.bfloat16)
    final_idx = torch.randperm(rows + 5, generator=g)[:rows].to(torch.int32)
    target_idx = torch.randint(0, rows, (rows,), generator=g, dtype=torch.int32)
    bonus_idx = torch.randint(0, rows, (num_reqs,), generator=g, dtype=torch.int32)

    def shard_of(r, x):
        return x @ weight[r * shard_vocab : (r + 1) * shard_vocab].T

    selected = states[final_idx.long()]
    full = (selected @ weight.T)[:, :vocab]
    fn = tpu_runner.TPUModelRunner.compute_verify_logits_split
    fn = getattr(fn, "_torchdynamo_orig_callable", fn)
    results = []
    for r in range(tp):
        model = SimpleNamespace(
            compute_logits_shard=lambda x, r=r: shard_of(r, x),
            logits_processor=SimpleNamespace(org_vocab_size=vocab),
        )
        group = SimpleNamespace(world_size=tp, device_group=None)

        def a2a(x, out_split, in_split, grp, r=r):
            sends = [
                shard_of(src, selected)[target_idx.long()].reshape(
                    tp, rows // tp, shard_vocab
                )
                for src in range(tp)
            ]
            order = list(range(tp))
            if fault == "a2a":
                order = order[::-1]
            return torch.stack([sends[src][r] for src in order])

        def gather(x, dim):
            return torch.cat(
                [shard_of(src, selected)[bonus_idx.long()] for src in range(tp)],
                dim=dim,
            )

        with mock.patch(
            "torch.distributed._functional_collectives.all_to_all_single", a2a
        ), mock.patch("vllm.distributed.get_tp_group", lambda: group), mock.patch(
            "vllm.distributed.tensor_model_parallel_all_gather", gather
        ):
            results.append(
                fn(SimpleNamespace(model=model), states, final_idx, bonus_idx, target_idx)
            )
    return results, full[target_idx.long()], full[bonus_idx.long()]


@pytest.mark.parametrize("tp,rows,num_reqs", [(2, 8, 2), (4, 16, 4), (4, 32, 8)])
def test_split_head_matches_gathered_head(tp, rows, num_reqs):
    """Each rank's target block and the bonus rows equal the gathered head's
    rows bit for bit (the head math is the same matmul; the rest is data
    movement)."""
    results, target, bonus = _head_emulation(tp, rows, num_reqs)
    per = rows // tp
    for r, (b, block) in enumerate(results):
        assert torch.equal(b, bonus)
        assert torch.equal(block, target[r * per : (r + 1) * per])


def test_split_head_fault_is_caught():
    results, target, _ = _head_emulation(4, 16, 4, fault="a2a")
    assert not all(
        torch.equal(block, target[r * 4 : (r + 1) * 4])
        for r, (_, block) in enumerate(results)
    )


@pytest.mark.parametrize("per_rank", [6, 16, 36])
def test_verify_block_rows_matches_block_slice(per_rank):
    """The row gather (blocks that are not whole 16-row tiles) and the block
    reshape (whole tiles) return the same rows as a plain slice."""
    tp = 4
    x = torch.randn(tp * per_rank, 40)
    for r in range(tp):
        rank = torch.tensor([r], dtype=torch.int32)
        got = rs._verify_block_rows(x, rank, per_rank)
        assert torch.equal(got, x[r * per_rank : (r + 1) * per_rank])


@pytest.mark.parametrize(
    "rows,min_rows,expected",
    [(16, 32, False), (32, 32, True), (288, 32, True), (12, 0, False), (16, 0, True)],
)
def test_split_head_follows_sampler_gate(monkeypatch, rows, min_rows, expected):
    """TPU_SPEC_VERIFY_ROW_SPLIT_HEAD delivers a block only where the sampler
    splits: a 16-row bucket under MIN_ROWS 32 keeps the gathered head (the
    c64 twin's boot failure: a 2-row block the sampler would not split)."""
    from vllm_torchtpu.runner import tpu_runner

    monkeypatch.setenv("TPU_SPEC_VERIFY_ROW_SPLIT_MIN_ROWS", str(min_rows))
    runner = object.__new__(tpu_runner.TPUModelRunner)
    runner.rejection_sampler = rs.RejectionSampler.__new__(rs.RejectionSampler)
    runner.rejection_sampler.verify_row_split = (torch.tensor([0]), 8)
    assert runner._verify_rows_split(rows) is expected


@pytest.mark.parametrize(
    "hidden_rows,logits_rows,target_rows,expected",
    [
        # Decode-only chunks: one bucket for hidden, logits and target rows,
        # the shape _precompile_split_verify warms.
        (32, 32, 32, True),
        (40, 40, 40, True),
        (128, 128, 128, True),
        # The c16 serving crash: 7 decodes x 8 rows + a 39-token prefill
        # tail = 95 tokens in the 96 bucket, 56 verify rows. The split head
        # at hidden 96 was never warmed -> recompilation under
        # skip_guard_eval. Keeps the gathered head.
        (96, 56, 56, False),
        (96, 64, 64, False),
        (16384, 40, 40, False),
        # Logits and target rows disagree: not a warmed shape either.
        (64, 64, 56, False),
        # Below MIN_ROWS stays unsplit whatever the shape.
        (16, 16, 16, False),
    ],
)
def test_split_head_only_at_warmed_shape(
    monkeypatch, hidden_rows, logits_rows, target_rows, expected
):
    """TPU_SPEC_VERIFY_ROW_SPLIT_HEAD fires only where the precompile warmed
    it (hidden rows == logits rows == target rows); mixed steps keep the
    gathered head (c16 perf crash, _verify_split_logits recompiled)."""
    from types import SimpleNamespace

    from vllm_torchtpu.runner import tpu_runner

    monkeypatch.setenv("TPU_SPEC_VERIFY_ROW_SPLIT_MIN_ROWS", "32")
    runner = object.__new__(tpu_runner.TPUModelRunner)
    runner.rejection_sampler = rs.RejectionSampler.__new__(rs.RejectionSampler)
    runner.rejection_sampler.verify_row_split = (torch.tensor([0]), 8)
    md = SimpleNamespace(target_logits_indices=torch.zeros(target_rows))
    got = runner._verify_split_head_applies(md, hidden_rows, logits_rows)
    assert got is expected


def test_split_head_gate_none_metadata():
    from vllm_torchtpu.runner import tpu_runner

    runner = object.__new__(tpu_runner.TPUModelRunner)
    runner.rejection_sampler = None
    assert runner._verify_split_head_applies(None, 32, 32) is False
