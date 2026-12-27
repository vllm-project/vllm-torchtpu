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
"""model_plan spec_verify_bonus_rows: on top of spec_verify_logit_rows each
rank takes its block of the bonus rows in the same all-to-all and samples
them inside the rejection sampler (standard and block verify), the tokens
riding the sampler's per-row all-gather. The tokens equal the current path's
(bonus rows all-gathered, `sample_from_logits` on all of them) for the same
uniforms, bit for bit, on every rank.

The TP collectives are emulated on CPU, one thread per rank."""

import inspect
import threading
from types import SimpleNamespace
from unittest import mock

import pytest
import torch
import torch._dynamo

from tests.spec_decode.test_spec_verify_coarse_pad import _Step, _verify_runner
from vllm_torchtpu.distributed import pallas_all_reduce
from vllm_torchtpu.layers.adapter.sample import rejection_sampler as rs
from vllm_torchtpu.runner import tpu_runner
from vllm_torchtpu.runner.tpu_runner import TPUModelRunner, VerifyLogitRows

K = 7


def _threaded(tp, fn):
    """``fn(r)`` on ``tp`` threads with `tp_all_gather` emulated across them
    (every rank's tensor, concatenated in rank order). Returns the results."""
    slots: dict[int, torch.Tensor] = {}
    barrier = threading.Barrier(tp)
    local = threading.local()

    def gather(x, dim=0):
        slots[local.rank] = x.clone()
        barrier.wait()
        out = torch.cat([slots[r] for r in range(tp)], dim=dim)
        barrier.wait()
        return out

    outs = [None] * tp
    errors: list[BaseException] = []

    def run(r):
        local.rank = r
        try:
            outs[r] = fn(r)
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


def _runner_sample(logits, temps, u, top_k, top_p, apply_topk_topp=True, apply_top_k=True):
    """The current bonus sampler: `TPUModelRunner.sample_from_logits` itself
    (eager)."""
    ns = SimpleNamespace()
    ns._apply_temperature = TPUModelRunner._apply_temperature.__get__(ns)
    with torch.compiler.set_stance("force_eager"):
        return TPUModelRunner.sample_from_logits(
            ns, logits, temps, u, top_k, top_p, all_greedy=False,
            topk_candidates=0, apply_topk_topp=apply_topk_topp,
            apply_top_k=apply_top_k,
        )


# --- sampler level ----------------------------------------------------------


def _verify_batch(seed, reqs, drafts, vocab=128, all_greedy_temps=False, with_q=False):
    """A verify chunk of ``reqs`` padded requests with ``drafts[i]`` draft
    rows each, plus the bonus rows' logits, per-request params and the
    bonus uniforms."""
    g = torch.Generator().manual_seed(seed)
    counts = torch.tensor(drafts, dtype=torch.int32)
    seg, grp = [], []
    for i, n in enumerate(drafts):
        seg += [i] * n
        grp += list(range(n))
    rows = len(seg)
    seg = torch.tensor(seg, dtype=torch.int64)
    target = (torch.randn(rows, vocab, generator=g) * 3).to(torch.bfloat16)
    draft = torch.randint(0, vocab, (rows,), generator=g, dtype=torch.int32)
    # Drafts on the argmax often, so some requests accept every draft and
    # take their bonus token.
    am = target.float().argmax(-1).to(torch.int32)
    hit = torch.rand(rows, generator=g) < 0.85
    draft = torch.where(hit, am, draft)
    choice = torch.randint(0, 4, (reqs,), generator=g)
    temps = torch.tensor([0.0, 0.7, 1.0, 1.3])[choice]
    if all_greedy_temps:
        temps = torch.zeros(reqs)
    temps = temps.view(-1, 1).to(torch.bfloat16)
    top_k = torch.where(choice == 1, 5, 0).to(torch.int32).view(-1, 1)
    top_p = torch.tensor([1.0, 1.0, 0.95, 0.8])[choice].view(-1, 1)
    batch = dict(
        draft_token_ids=draft,
        target_logits=target,
        num_draft_tokens=counts,
        segment_ids=seg,
        group_indices=torch.tensor(grp, dtype=torch.int32),
        max_draft_tokens=K,
        temperatures=temps[seg],
        top_k=top_k[seg],
        top_p=top_p[seg],
        accept_u=torch.rand(rows, generator=g),
        recover_u=torch.rand(rows, vocab, generator=g),
    )
    if with_q:
        q = torch.softmax(torch.randn(rows, vocab, generator=g) * 2, dim=-1)
        q.scatter_(-1, draft.long().clamp(min=0).unsqueeze(-1), 0.5)
        batch["draft_probs"] = q / q.sum(-1, keepdim=True)
    bonus = dict(
        logits=(torch.randn(reqs, vocab, generator=g) * 3).to(torch.bfloat16),
        u=torch.rand(reqs, vocab, generator=g),
        temps=temps,
        top_k=top_k,
        top_p=top_p,
    )
    return batch, bonus


# (reqs, drafts, tp): B=64 at TP8 (8 bonus rows per rank); B=60 in a
# 64-request bucket (4 padding requests, no drafts) at TP8; B=60 at TP4 (15
# bonus rows per rank, not tile-aligned); B=48 at TP8 (6 per rank).
GEOMS = {
    "b64_tp8": (64, [K] * 64, 8),
    "b60pad64_tp8": (64, [K] * 56 + [6] * 4 + [0] * 4, 8),
    "b60_tp4": (60, [K] * 60, 4),
    "b48_tp8": (48, [K] * 48, 8),
}


def _impl_kwargs(batch, mode):
    if mode == "block":
        return {}
    return dict(
        synthetic_conditional_rates=(
            # High rates: many requests accept every draft (bonus taken).
            torch.tensor([0.99, 0.98, 0.97, 0.96, 0.95, 0.94, 0.93])
            if mode == "synthetic"
            else None
        ),
        synthetic_mode=mode == "synthetic",
    )


def _impl(mode):
    return (
        rs._block_rejection_sample_with_segment_impl
        if mode == "block"
        else rs._random_rejection_sample_with_segment_impl
    )


def _current(batch, bonus, tp, mode, apply_topk_topp=True, apply_top_k=True):
    """The current path: `sample_from_logits` on every bonus row, then the
    row-split verify on each rank's target block."""
    bonus_ids = _runner_sample(
        bonus["logits"], bonus["temps"], bonus["u"], bonus["top_k"], bonus["top_p"],
        apply_topk_topp, apply_top_k,
    ).view(-1)
    rows = batch["target_logits"].shape[0]
    per = rows // tp
    q = batch.get("draft_probs")

    def run(r):
        kw = dict(batch, target_logits=batch["target_logits"][r * per : (r + 1) * per])
        if q is not None:
            kw["draft_probs"] = q[r * per : (r + 1) * per]
        return _impl(mode)(
            **kw,
            bonus_token_ids=bonus_ids,
            **_impl_kwargs(batch, mode),
            apply_topk_topp=apply_topk_topp,
            apply_top_k=apply_top_k,
            row_split_rank=torch.tensor([r], dtype=torch.int32),
            row_split_tp=tp,
            draft_probs_split=q is not None,
            target_logits_split=True,
        )

    return _threaded(tp, run)


def _bonus_split(batch, bonus, tp, mode, apply_topk_topp=True, apply_top_k=True, shift=0):
    """spec_verify_bonus_rows: each rank holds its bonus row block and
    samples it in the sampler; no bonus_token_ids. ``shift``: rank r gets
    bonus block r + shift (fault control)."""
    rows = batch["target_logits"].shape[0]
    reqs = bonus["logits"].shape[0]
    per, per_b = rows // tp, reqs // tp
    q = batch.get("draft_probs")

    def run(r):
        b = (r + shift) % tp
        kw = dict(batch, target_logits=batch["target_logits"][r * per : (r + 1) * per])
        if q is not None:
            kw["draft_probs"] = q[r * per : (r + 1) * per]
        return _impl(mode)(
            **kw,
            bonus_token_ids=None,
            **_impl_kwargs(batch, mode),
            apply_topk_topp=apply_topk_topp,
            apply_top_k=apply_top_k,
            row_split_rank=torch.tensor([r], dtype=torch.int32),
            row_split_tp=tp,
            draft_probs_split=q is not None,
            target_logits_split=True,
            bonus_rows=(
                bonus["logits"][b * per_b : (b + 1) * per_b],
                bonus["u"],
                bonus["temps"],
                bonus["top_k"],
                bonus["top_p"],
            ),
        )

    return _threaded(tp, run)


@pytest.mark.parametrize("geom", list(GEOMS))
@pytest.mark.parametrize("mode", ["real", "synthetic", "block"])
@pytest.mark.parametrize("with_q", [False, True], ids=["onehot", "q"])
def test_bonus_split_matches_current(monkeypatch, geom, mode, with_q):
    """Equivalence (fixed uniforms): the tokens of every rank equal the
    current path's, for standard (real and synthetic) and block verify."""
    monkeypatch.setenv("TPU_SPEC_SYNTHETIC_FULL_VERIFY_SAMPLER", "1")
    reqs, drafts, tp = GEOMS[geom]
    batch, bonus = _verify_batch(len(geom) + 7 * with_q, reqs, drafts, with_q=with_q)
    want = _current(batch, bonus, tp, mode)
    got = _bonus_split(batch, bonus, tp, mode)
    for w, g in zip(want, got):
        assert torch.equal(g, w)
    assert all(torch.equal(w, want[0]) for w in want)
    # Some requests took their bonus token, so the check bites.
    full = batch["num_draft_tokens"].long()
    bonus_col = want[0][torch.arange(reqs), full]
    assert int((bonus_col >= 0).sum()) > 0


@pytest.mark.parametrize("mode", ["real", "block"])
@pytest.mark.parametrize(
    "variant", [(True, True), (True, False), (False, True)], ids=["full", "topp", "none"]
)
def test_bonus_split_sampler_variants(monkeypatch, mode, variant):
    """The same in every unkeyed sampler variant (top-k/top-p on, top-p
    only, neither)."""
    reqs, drafts, tp = GEOMS["b64_tp8"]
    batch, bonus = _verify_batch(3, reqs, drafts)
    if not variant[1]:
        bonus["top_k"] = torch.zeros_like(bonus["top_k"])
        batch["top_k"] = torch.zeros_like(batch["top_k"])
    want = _current(batch, bonus, tp, mode, *variant)
    got = _bonus_split(batch, bonus, tp, mode, *variant)
    for w, g in zip(want, got):
        assert torch.equal(g, w)


@pytest.mark.parametrize("mode", ["real", "block"])
def test_bonus_split_greedy_rows_bitwise(monkeypatch, mode):
    """Every request at temperature 0 (greedy rows in a sampled step): the
    bonus is the argmax, bit for bit the current path's."""
    reqs, drafts, tp = GEOMS["b48_tp8"]
    batch, bonus = _verify_batch(5, reqs, drafts, all_greedy_temps=True)
    want = _current(batch, bonus, tp, mode)
    got = _bonus_split(batch, bonus, tp, mode)
    for w, g in zip(want, got):
        assert torch.equal(g, w)
    full = batch["num_draft_tokens"].long()
    took = want[0][torch.arange(reqs), full]
    am = bonus["logits"].float().argmax(-1).to(torch.int32)
    mask = took >= 0
    assert int(mask.sum()) > 0 and torch.equal(took[mask], am[mask])


@pytest.mark.parametrize("mode", ["real", "block"])
def test_bonus_split_fault_is_caught(monkeypatch, mode):
    """Fault control: every rank handed another rank's bonus block changes
    the tokens."""
    reqs, drafts, tp = GEOMS["b64_tp8"]
    batch, bonus = _verify_batch(1, reqs, drafts)
    want = _current(batch, bonus, tp, mode)
    bad = _bonus_split(batch, bonus, tp, mode, shift=1)
    assert any(not torch.equal(b, w) for b, w in zip(bad, want))


def test_sample_bonus_is_runner_sampler():
    """`sample_bonus` (the in-sampler bonus) is bit for bit
    `TPUModelRunner.sample_from_logits` on any row subset."""
    batch, bonus = _verify_batch(2, 64, [K] * 64)
    for variant in ((True, True), (True, False), (False, True)):
        want = _runner_sample(
            bonus["logits"], bonus["temps"], bonus["u"], bonus["top_k"],
            bonus["top_p"], *variant,
        )
        got = rs.sample_bonus(
            bonus["logits"][8:16], bonus["temps"][8:16], bonus["u"][8:16],
            bonus["top_k"][8:16], bonus["top_p"][8:16], 0, *variant,
        )
        assert torch.equal(got, want[8:16])


def test_bonus_split_needs_row_split():
    batch, bonus = _verify_batch(0, 8, [K] * 8)
    rows = (bonus["logits"], bonus["u"], bonus["temps"], bonus["top_k"], bonus["top_p"])
    with pytest.raises(ValueError, match="rows split"):
        rs._random_rejection_sample_with_segment_impl(
            **batch, bonus_token_ids=None, synthetic_conditional_rates=None,
            synthetic_mode=False, bonus_rows=rows,
        )
    with pytest.raises(ValueError, match="rows split"):
        rs._block_rejection_sample_with_segment_impl(
            **batch, bonus_token_ids=None, bonus_rows=rows
        )


def _forward(sampler, batch, bonus_ids, **kw):
    return sampler(
        draft_token_ids=batch["draft_token_ids"],
        num_draft_tokens=batch["num_draft_tokens"],
        target_logits=batch["target_logits"],
        bonus_token_ids=bonus_ids,
        segment_ids=batch["segment_ids"],
        group_indices=batch["group_indices"],
        max_draft_tokens=K,
        temperatures=batch["temperatures"],
        top_k=batch["top_k"],
        top_p=batch["top_p"],
        accept_u=batch["accept_u"],
        recover_u=batch["recover_u"],
        do_sampling=True,
        **kw,
    )


@pytest.mark.parametrize("block", [False, True], ids=["standard", "block"])
def test_forward_passes_bonus_rows_and_checks_shape(monkeypatch, block):
    """forward(bonus_rows=...) appends the tuple after target_logits_split;
    off, the argument list is unchanged; a full bonus block, an uneven bonus
    row count or no split target is refused."""
    batch, bonus = _verify_batch(0, 16, [K] * 16)
    sampler = rs.RejectionSampler(
        SimpleNamespace(rejection_sample_method="block", synthetic_acceptance_rates=None)
        if block
        else None
    )
    rank = torch.tensor([1], dtype=torch.int32)
    sampler.verify_row_split = (rank, 4)
    seen = {}

    def fake(*args):
        seen["args"] = args
        return torch.zeros(1)

    name = "_block_rejection_sample_with_segment" if block else (
        "_random_rejection_sample_with_segment"
    )
    rows = batch["target_logits"].shape[0]
    blk = dict(batch, target_logits=batch["target_logits"][rows // 4 : rows // 2])
    b_rows = (bonus["logits"][4:8], bonus["u"], bonus["temps"], bonus["top_k"],
              bonus["top_p"])
    with mock.patch.object(rs, name, fake):
        _forward(sampler, blk, None, target_logits_split=True, bonus_rows=b_rows)
        assert seen["args"][-1] is b_rows and seen["args"][-2] is True
        _forward(sampler, blk, torch.zeros(16, dtype=torch.int32),
                 target_logits_split=True)
        assert seen["args"][-1] is True
        with pytest.raises(ValueError, match="bonus row"):
            _forward(sampler, blk, None, target_logits_split=True,
                     bonus_rows=(bonus["logits"],) + b_rows[1:])
        with pytest.raises(ValueError, match="bonus row"):
            _forward(sampler, blk, None, target_logits_split=True,
                     bonus_rows=(bonus["logits"][:3], bonus["u"][:14],
                                 bonus["temps"][:14], bonus["top_k"][:14],
                                 bonus["top_p"][:14]))
        with pytest.raises(ValueError, match="target_logits_split"):
            _forward(sampler, batch, None, bonus_rows=b_rows)


@pytest.mark.parametrize("synthetic", [True, False], ids=["synthetic", "real"])
def test_bonus_split_dynamo_fullgraph(monkeypatch, synthetic):
    """The bonus-split standard and block verify trace in one Dynamo graph."""
    monkeypatch.setenv("TPU_SPEC_SYNTHETIC_FULL_VERIFY_SAMPLER", "1")
    batch, bonus = _verify_batch(4, 8, [K] * 8, with_q=True)
    tp = 2
    rows = batch["target_logits"].shape[0]
    per = rows // tp
    rank = torch.tensor([0], dtype=torch.int32)
    b_rows = (bonus["logits"][:4], bonus["u"], bonus["temps"], bonus["top_k"],
              bonus["top_p"])
    cases = [("block", rs._block_rejection_sample_with_segment_impl, {})]
    cases.append(
        ("std", rs._random_rejection_sample_with_segment_impl,
         dict(synthetic_conditional_rates=torch.full((K,), 0.6) if synthetic else None,
              synthetic_mode=synthetic))
    )
    for _, impl, extra in cases:
        torch._dynamo.reset()
        fn = torch.compile(impl, backend="eager", fullgraph=True)
        with mock.patch.object(pallas_all_reduce, "tp_all_gather",
                               lambda x, dim=0: torch.cat([x, x], dim=dim)):
            out = fn(
                **dict(batch, target_logits=batch["target_logits"][:per],
                       draft_probs=batch["draft_probs"][:per]),
                bonus_token_ids=None, **extra,
                row_split_rank=rank, row_split_tp=tp, draft_probs_split=True,
                target_logits_split=True, bonus_rows=b_rows,
            )
        torch._dynamo.reset()
        assert tuple(out.shape) == (8, K + 1)


# --- the head: bonus rows through the all-to-all --------------------------------


def _rank_heads(full, tp, bonus_idx, target_idx, vocab, split_bonus):
    """Every rank's `_verify_logit_rows_from_shards` on the vocab shards of
    ``full``, the collectives emulated on threads (the all-to-all delivers
    rank r block r of every rank's send, in rank order)."""
    shard_vocab = full.shape[1] // tp
    shards = [full[:, d * shard_vocab : (d + 1) * shard_vocab] for d in range(tp)]
    sends: dict[int, torch.Tensor] = {}
    barrier = threading.Barrier(tp)
    local = threading.local()

    def all_to_all(x):
        sends[local.rank] = x.clone()
        barrier.wait()
        out = torch.stack([sends[s][local.rank] for s in range(tp)])
        barrier.wait()
        return out

    def all_gather(x):
        sends[local.rank] = x.clone()
        barrier.wait()
        out = torch.cat([sends[s] for s in range(tp)], dim=-1)
        barrier.wait()
        return out

    outs = [None] * tp

    def run(r):
        local.rank = r
        outs[r] = tpu_runner._verify_logit_rows_from_shards(
            shards[r], bonus_idx, target_idx, vocab, tp, all_gather, all_to_all,
            **({"split_bonus": True} if split_bonus else {}),
        )

    threads = [threading.Thread(target=run, args=(r,)) for r in range(tp)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return outs


@pytest.mark.parametrize("reqs,tp", [(64, 8), (48, 8), (60, 4)])
@pytest.mark.parametrize("pad", [0, 5])
def test_head_bonus_blocks_hold_the_gathered_logits(reqs, tp, pad):
    """split_bonus: rank r's bonus block == rows [r * per_b, (r + 1) * per_b)
    of the gathered bonus logits, its target block unchanged."""
    g = torch.Generator().manual_seed(reqs + pad)
    rows, vocab = reqs * (K + 1), 32 * tp - pad
    full = torch.randn((rows, 32 * tp), generator=g).to(torch.bfloat16)
    perm = torch.randperm(rows, generator=g).to(torch.int32)
    target_idx, bonus_idx = perm[: reqs * K], perm[reqs * K :]
    per_b = reqs // tp
    base = _rank_heads(full, tp, bonus_idx, target_idx, vocab, False)
    got = _rank_heads(full, tp, bonus_idx, target_idx, vocab, True)
    gathered_bonus = full[bonus_idx.long(), :vocab]
    for r in range(tp):
        assert torch.equal(base[r][0], gathered_bonus)
        assert torch.equal(got[r][0], gathered_bonus[r * per_b : (r + 1) * per_b])
        assert torch.equal(got[r][1], base[r][1])


# --- the verify chunk ---------------------------------------------------------


def _chunk(step, tp, seed, logits_of, mode, monkeypatch):
    """`_sample_spec_verify_chunk` on every rank (threads), the row split on.
    Returns each rank's tokens and generator position."""
    monkeypatch.setenv("TPU_SPEC_SYNTHETIC_FULL_VERIFY_SAMPLER", "1")
    monkeypatch.setenv("TPU_SPEC_VERIFY_ROW_SPLIT_MIN_ROWS", "1")
    monkeypatch.setenv("TPU_SPEC_SYNTHETIC_INGRAPH_RNG", "0")
    md = step.mds[False]
    md.synthetic_verify = None
    md.synthetic_output = None
    md.synthetic_row_rank = None
    runners = []
    for r in range(tp):
        runner = _verify_runner(step, mode == "synthetic", step.table.shape[1])
        runner.rejection_sampler.verify_row_split = (
            torch.tensor([r], dtype=torch.int32), tp,
        )
        runner.rejection_sampler.block_mode = mode == "block"
        runner._keyed_real_verify = lambda: False
        calls = []
        real = runner.sample_from_logits_func
        runner.sample_from_logits_func = (
            lambda *a, _c=calls, _f=real, **k: _c.append(1) or _f(*a, **k)
        )
        runner.bonus_sampler_calls = calls
        runners.append(runner)

    def run(r):
        gen = torch.Generator().manual_seed(seed + 1000)
        out = TPUModelRunner._sample_spec_verify_chunk(
            runners[r], logits_of(r), md, grammar_output=None,
            scheduler_output=SimpleNamespace(), cur_start_idx=0,
            cur_end_idx=step.num_reqs, all_greedy=False, sampling_generator=gen,
        )
        return out, torch.rand(16, generator=gen), len(runners[r].bonus_sampler_calls)

    with torch.compiler.set_stance("force_eager"):
        return _threaded(tp, run)


# conc, verify rows (drafts + 1 per request), requests, tp. A completely
# full request bucket is left out: its padding rows' segment id is the bucket
# size, which CPU indexing rejects (TPU clamps) on the current path too.
STEPS = {
    "b64_tp8": ("c64", 63 + 440, 63, 8),
    "b60pad64_tp8": ("c64", 60 + 416, 60, 8),
    "b60_tp4": ("c64", 60 * (K + 1), 60, 4),
    "b48_tp8": ("c48", 47 + 328, 47, 8),
}


@pytest.mark.parametrize("geom", list(STEPS))
@pytest.mark.parametrize("mode", ["real", "synthetic", "block"])
def test_chunk_bonus_split_matches_current(geom, mode, monkeypatch):
    """Equivalence (fixed seed) through the runner: the chunk on (this rank's
    bonus block, this rank's target block) returns the gathered chunk's
    tokens on every rank, leaves the generator where it does (same bonus,
    accept and recover draws), and calls no separate bonus sampler."""
    conc, num_rows, num_reqs, tp = STEPS[geom]
    step = _Step(conc, num_rows, num_reqs, seed=len(geom), vocab=96)
    md = step.mds[False]
    logits = step.table[md.final_logits_indices]
    rows = int(md.target_logits_indices.shape[0])
    reqs = int(md.bonus_logits_indices.shape[0])
    assert rows % tp == 0 and reqs % tp == 0
    per, per_b = rows // tp, reqs // tp
    target = logits[md.target_logits_indices.long()]
    bonus = logits[md.bonus_logits_indices.long()]
    want = _chunk(step, tp, 3, lambda r: logits, mode, monkeypatch)
    dt3 = _chunk(
        step, tp, 3,
        lambda r: VerifyLogitRows(bonus, target[r * per : (r + 1) * per]),
        mode, monkeypatch,
    )
    got = _chunk(
        step, tp, 3,
        lambda r: VerifyLogitRows(
            bonus[r * per_b : (r + 1) * per_b],
            target[r * per : (r + 1) * per],
            bonus_split=True,
        ),
        mode, monkeypatch,
    )
    for w, d, g in zip(want, dt3, got):
        assert torch.equal(g[0], w[0]) and torch.equal(d[0], w[0])
        assert torch.equal(g[1], w[1])
        assert w[2] == 1 and d[2] == 1 and g[2] == 0
    assert all(torch.equal(w[0], want[0][0]) for w in want)


def test_chunk_bonus_split_fault_is_caught(monkeypatch):
    """Fault control: every rank handed bonus block 0 changes the tokens."""
    conc, num_rows, num_reqs, tp = STEPS["b64_tp8"]
    step = _Step(conc, num_rows, num_reqs, seed=0, vocab=96)
    md = step.mds[False]
    logits = step.table[md.final_logits_indices]
    target = logits[md.target_logits_indices.long()]
    bonus = logits[md.bonus_logits_indices.long()]
    per, per_b = target.shape[0] // tp, bonus.shape[0] // tp
    want = _chunk(step, tp, 0, lambda r: logits, "real", monkeypatch)
    bad = _chunk(
        step, tp, 0,
        lambda r: VerifyLogitRows(bonus[:per_b], target[r * per : (r + 1) * per],
                                  bonus_split=True),
        "real", monkeypatch,
    )
    assert any(not torch.equal(b[0], w[0]) for b, w in zip(bad, want))


# --- gating -------------------------------------------------------------------


@pytest.mark.parametrize(
    "bonus,logit_rows,on",
    [(True, True, True), (False, True, False), (True, False, False), (None, True, False)],
)
def test_bonus_opt_in_needs_logit_rows(bonus, logit_rows, on):
    model = SimpleNamespace()
    if bonus is not None:
        model.verify_bonus_rows = lambda: bonus
    runner = SimpleNamespace(model=model, _verify_logit_rows_on=logit_rows)
    assert TPUModelRunner._verify_bonus_rows_opt_in(runner) is on


@pytest.mark.parametrize("reqs,tp,fit", [(64, 8, True), (48, 8, True), (60, 8, False),
                                         (60, 4, True), (16, 8, True), (12, 8, False)])
def test_bonus_fit_needs_divisible_rows(reqs, tp, fit):
    runner = SimpleNamespace(
        rejection_sampler=SimpleNamespace(
            verify_row_split=(torch.tensor([0], dtype=torch.int32), tp)
        )
    )
    assert TPUModelRunner._verify_bonus_rows_fit(runner, reqs) is fit
    runner.rejection_sampler.verify_row_split = None
    assert TPUModelRunner._verify_bonus_rows_fit(runner, reqs) is False


def test_model_hook_reads_the_knob():
    from vllm_torchtpu.models.minimax_m3.experimental import model as m3
    from vllm_torchtpu.models.minimax_m3.experimental import variants

    assert variants.KNOBS["spec_verify_bonus_rows"].default is False
    with mock.patch.object(m3.model_plan, "value", lambda k: k == "spec_verify_bonus_rows"):
        assert m3.MiniMaxM3SparseForCausalLM.verify_bonus_rows(None) is True
    with mock.patch.object(m3.model_plan, "value", lambda k: False):
        assert m3.MiniMaxM3SparseForCausalLM.verify_bonus_rows(None) is False


# --- precompile -----------------------------------------------------------------


@pytest.mark.parametrize("bonus_on", [False, True], ids=["off", "on"])
@pytest.mark.parametrize("block", [False, True], ids=["standard", "block"])
def test_precompile_strict_signatures(monkeypatch, bonus_on, block):
    """`_precompile_verify_logit_rows` with spec_verify_bonus_rows warms the
    bonus-split head (split_bonus=True) and the sampler with bonus_rows in
    every unkeyed variant, through the real `RejectionSampler.forward` checks
    (shapes, dtypes the serving call builds) and with the real
    `synchronize_tensors`, `compute_verify_logit_rows` and sampler call
    signatures; off, the calls are unchanged (no split_bonus, no
    bonus_rows); a bonus row count that does not divide warms the target-
    only programs."""
    monkeypatch.setenv("TPU_SPEC_VERIFY_ROW_SPLIT_MIN_ROWS", "8")
    monkeypatch.setenv("TPU_SPEC_SYNTHETIC_FULL_VERIFY_SAMPLER", "1")
    synced = []
    sync_sig = inspect.signature(tpu_runner.synchronize_tensors)

    def strict_sync(*a, **kw):
        bound = sync_sig.bind(*a, **kw)
        bound.apply_defaults()
        assert isinstance(bound.arguments.get("wait", True), bool)
        synced.append(a[0] if a else kw)

    monkeypatch.setattr(tpu_runner, "synchronize_tensors", strict_sync)
    head_sig = inspect.signature(TPUModelRunner.compute_verify_logit_rows)
    call_sig = inspect.signature(rs.RejectionSampler.__call__)
    vocab = 32
    sampler = rs.RejectionSampler(
        SimpleNamespace(rejection_sample_method="block", synthetic_acceptance_rates=None)
        if block
        else None
    )
    sampler.verify_row_split = (torch.tensor([0], dtype=torch.int32), 8)
    seen = []

    def fake(*args):
        seen.append(args)
        return torch.zeros(1)

    real_call = rs.RejectionSampler.__call__

    def checked_call(self, *a, **kw):
        call_sig.bind(self, *a, **kw)
        return real_call(self, *a, **kw)

    heads = []

    def head(*a, **kw):
        bound = head_sig.bind(None, *a, **kw)
        bound.apply_defaults()
        args = bound.arguments
        heads.append((tuple(args["hidden_states"].shape), bool(args["split_bonus"]),
                      "split_bonus" in kw))
        reqs = args["bonus_logits_indices"].shape[0]
        target = torch.zeros(args["target_logits_indices"].shape[0] // 8, vocab,
                             dtype=torch.bfloat16)
        if args["split_bonus"]:
            return torch.zeros(reqs // 8, vocab, dtype=torch.bfloat16), target
        return torch.zeros(reqs, vocab, dtype=torch.bfloat16), target

    runner = SimpleNamespace(
        rejection_sampler=sampler,
        model_config=SimpleNamespace(get_hidden_size=lambda: 16),
        _hidden_states_dtype=torch.bfloat16,
        device="cpu",
        speculative_config=SimpleNamespace(num_speculative_tokens=K),
        compute_verify_logit_rows=head,
        _real_verify_variants=lambda unkeyed=False: [(0, True, True), (0, False, True)],
        _verify_bonus_rows_on=bonus_on,
    )
    runner._verify_bonus_rows_fit = TPUModelRunner._verify_bonus_rows_fit.__get__(runner)
    z = lambda n, dt=torch.int32: torch.zeros(n, dtype=dt)  # noqa: E731
    name = "_block_rejection_sample_with_segment" if block else (
        "_random_rejection_sample_with_segment"
    )

    def args_for(rows, reqs):
        seg = torch.arange(rows) % reqs
        return (z(rows), z(rows), seg.to(torch.int64), z(rows), z(reqs),
                z(reqs), z(reqs), torch.zeros(rows),
                torch.ones(rows, 1, dtype=torch.bfloat16), z(rows).view(-1, 1),
                torch.ones(rows, 1), torch.zeros(rows, vocab), None, False)

    with mock.patch.object(rs, name, fake), \
            mock.patch.object(rs.RejectionSampler, "__call__", checked_call):
        TPUModelRunner._precompile_verify_logit_rows(runner, 448, *args_for(448, 64))
    assert heads == [((448, 16), bonus_on, bonus_on)]
    assert len(seen) == 2
    assert isinstance(synced[0], (list, tuple)) and len(synced[0]) == 2
    for args in seen:
        if bonus_on:
            b_rows = args[-1]
            assert args[-2] is True and isinstance(b_rows, tuple) and len(b_rows) == 5
            assert args[3] is None  # bonus_token_ids: sampled in the program
            assert tuple(b_rows[0].shape) == (8, vocab)
            assert tuple(b_rows[1].shape) == (64, vocab)
            assert b_rows[1].dtype == torch.float32
            # The serving call's per-request params: temps in the logits
            # dtype, top_k int32, top_p f32, all [reqs, 1].
            assert b_rows[2].dtype == b_rows[0].dtype
            assert b_rows[3].dtype == torch.int32 and b_rows[4].dtype == torch.float32
            assert all(tuple(t.shape) == (64, 1) for t in b_rows[2:])
        else:
            assert args[-1] is True and not isinstance(args[-1], tuple)
            assert args[3] is not None
    # Bonus rows that do not divide over the ranks: the target-only programs.
    heads.clear()
    seen.clear()
    with mock.patch.object(rs, name, fake), \
            mock.patch.object(rs.RejectionSampler, "__call__", checked_call):
        TPUModelRunner._precompile_verify_logit_rows(runner, 448, *args_for(448, 60))
    assert heads == [((448, 16), False, False)]
    assert len(seen) == 2 and all(a[-1] is True for a in seen)


def test_dt4_profile_is_dt3_plus_bonus_rows():
    from vllm_torchtpu.models.minimax_m3.experimental.profiles import PROFILES

    dt3 = PROFILES["agentx-disagg-decode-r1-wide-c-dt3"]
    dt4 = PROFILES["agentx-disagg-decode-r1-wide-c-dt4"]
    assert dt3["spec_verify_bonus_rows"] == ("off",)
    assert dt4["spec_verify_bonus_rows"] == ("on",)
    assert dt4["spec_verify_logit_rows"] == ("on",)
    assert {k: v for k, v in dt4.items() if k != "spec_verify_bonus_rows"} == {
        k: v for k, v in dt3.items() if k != "spec_verify_bonus_rows"
    }
