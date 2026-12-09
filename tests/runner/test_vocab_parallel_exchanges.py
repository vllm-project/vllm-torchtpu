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
"""The vocabulary-parallel verify's two-exchange top-p
(`vocab_parallel_verify.sample_on_shard_exchanges`) against the threshold
search (`sample_on_shard`) on the same logits and uniforms.

Tensor parallelism is simulated on CPU as in test_vocab_parallel_target.py:
one thread per rank, the TP all-reduce a sum in rank order, the all-gather a
concatenation in rank order. The file imports no runner, so it runs on a
vLLM without the serving pin.

Checks:
1. Same tokens as the threshold search on every row the exchanges do not flag
   (peaked and flat rows, temperatures 0.6 / 1.0 / 1.5, top_p 0.5 / 0.95 / 1,
   drafts left out, greedy rows, padding columns), with one all-gather and one
   all-reduce; the threshold search takes 1 + ceil(30 / radix_bits) + 1.
2. Planted controls: a uniform that lifts the column just outside the top-p
   set changes neither pick; one that lifts the last column inside it changes
   both, to that column; a membership test at or above (>=) in place of
   strictly above picks other tokens on the same rows.
3. Under synthetic acceptance the verify's output equals the threshold path's
   (accept decisions, then every row sampled, then the rejection sampler's
   assembly) and samples one row a request.
"""

import threading

import pytest
import torch
import vllm.distributed as vd

from vllm_torchtpu.layers.adapter.sample import rejection_sampler as rs
from vllm_torchtpu.layers.adapter.sample import vocab_parallel_verify as vpv

F32 = torch.float32


class _ThreadTP:
    """One thread per simulated TP rank; the collectives as barrier exchanges.
    Records each collective's kind and input shape (rank 0)."""

    def __init__(self, tp: int):
        self.tp = tp
        self.calls: list[tuple[str, tuple[int, ...]]] = []
        self._barrier = threading.Barrier(tp, timeout=300)
        self._slots: list[torch.Tensor | None] = [None] * tp
        self._local = threading.local()

    def _exchange(self, kind: str, x: torch.Tensor) -> list[torch.Tensor]:
        rank = self._local.rank
        self._slots[rank] = x
        self._barrier.wait()
        parts = list(self._slots)
        if rank == 0:
            self.calls.append((kind, tuple(x.shape)))
        self._barrier.wait()
        return parts  # type: ignore[return-value]

    def all_reduce(self, x: torch.Tensor) -> torch.Tensor:
        acc = torch.zeros_like(x, dtype=F32)
        for part in self._exchange("all_reduce", x):
            acc = acc + part.to(F32)
        return acc.to(x.dtype)

    def all_gather(self, x: torch.Tensor, dim: int = 0) -> torch.Tensor:
        return torch.cat(self._exchange("all_gather", x), dim=dim)

    def run(self, fn):
        results: list = [None] * self.tp
        errors: list[BaseException] = []

        def target(rank):
            self._local.rank = rank
            try:
                results[rank] = fn(rank)
            except BaseException as exc:  # noqa: BLE001
                errors.append(exc)
                self._barrier.abort()

        threads = [threading.Thread(target=target, args=(r,)) for r in range(self.tp)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        if errors:
            raise errors[0]
        return results


@pytest.fixture
def tp_group(monkeypatch):
    def make(tp: int) -> _ThreadTP:
        sim = _ThreadTP(tp)
        monkeypatch.setattr(vd, "tensor_model_parallel_all_reduce", sim.all_reduce)
        monkeypatch.setattr(vd, "tensor_model_parallel_all_gather", sim.all_gather)
        return sim

    return make


@pytest.fixture(autouse=True)
def _one_thread():
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(threads)


def _layout(vocab: int, tp: int) -> tuple[int, list[int]]:
    """Shard width (padded) and each rank's real column count."""
    width = -(-vocab // tp)
    return width, [max(0, min(width, vocab - r * width)) for r in range(tp)]


def _split(full: torch.Tensor, tp: int, pad_value: float) -> list[torch.Tensor]:
    width, _ = _layout(full.shape[-1], tp)
    padded = torch.nn.functional.pad(
        full, (0, tp * width - full.shape[-1]), value=pad_value
    )
    return list(padded.split(width, dim=-1))


def _rows(rows: int, vocab: int, seed: int) -> dict:
    """Logits rows from peaked to flat, with their sampling parameters: a
    third peaked on one token (the draft, left out of the race), a third
    with a few strong tokens, a third flat; greedy rows and top_p 1 rows."""
    g = torch.Generator().manual_seed(seed)
    logits = torch.randn(rows, vocab, generator=g) * 2.0
    third = rows // 3
    top = torch.randint(0, vocab, (rows,), generator=g)
    logits[torch.arange(third), top[:third]] += 14.0
    for k in range(4):
        cols = torch.randint(0, vocab, (rows - third,), generator=g)
        logits[torch.arange(third, rows), cols] += 6.0 + k
    logits[2 * third :] *= 0.25
    temperature = torch.tensor([0.6, 1.0, 1.5])[torch.arange(rows) % 3]
    top_p = torch.tensor([0.95, 0.5, 0.95, 1.0])[torch.arange(rows) % 4]
    excluded = torch.full((rows,), -1, dtype=torch.int64)
    excluded[:third] = top[:third]
    excluded[third : 2 * third : 2] = torch.randint(
        0, vocab, (third // 2 + 1,), generator=g
    )[: len(range(third, 2 * third, 2))]
    is_greedy = torch.zeros(rows, dtype=torch.bool)
    is_greedy[5::17] = True
    u = torch.rand(rows, vocab, generator=g)
    return {
        "logits": logits.to(torch.bfloat16),
        "divisor": temperature,
        "top_p": top_p,
        "excluded": excluded,
        "is_greedy": is_greedy,
        "u": u,
    }


def _both(tp_group, tp: int, case: dict, radix_bits: int = 3):
    """(threshold tokens, exchange tokens, flags, threshold calls, exchange
    calls) on every rank's shard of ``case``."""
    vocab = case["logits"].shape[-1]
    width, real = _layout(vocab, tp)
    shards = _split(case["logits"], tp, 0.0)
    us = _split(case["u"], tp, 0.5)
    args = (case["divisor"], case["top_p"], case["excluded"], case["is_greedy"])

    sim = tp_group(tp)
    old = sim.run(
        lambda r: vpv.sample_on_shard(
            shards[r],
            *args,
            (us[r],),
            torch.tensor(r * width, dtype=torch.int32),
            real[r],
            tp,
            radix_bits,
            uniforms_on_shard=True,
        )[0]
    )
    old_calls = list(sim.calls)
    sim = tp_group(tp)
    new = sim.run(
        lambda r: vpv.sample_on_shard_exchanges(
            shards[r],
            *args,
            us[r],
            torch.tensor(r * width, dtype=torch.int32),
            real[r],
            tp,
        )
    )
    for tok, flag in new[1:]:
        assert torch.equal(tok, new[0][0]) and torch.equal(flag, new[0][1])
    for tok in old[1:]:
        assert torch.equal(tok, old[0])
    return old[0], new[0][0], new[0][1], old_calls, list(sim.calls)


# --- 1. same tokens, two exchanges ------------------------------------------


@pytest.mark.parametrize("tp,vocab", [(8, 8 * 300 - 7), (4, 4 * 512)])
def test_exchanges_pick_the_threshold_search_tokens(tp_group, tp, vocab):
    case = _rows(96, vocab, seed=vocab)
    old, new, flagged, old_calls, new_calls = _both(tp_group, tp, case)
    differ = (old != new).nonzero().flatten().tolist()
    assert set(differ) <= set(flagged.nonzero().flatten().tolist()), differ
    assert int(flagged.sum()) == 0
    assert torch.equal(old, new)
    # Greedy rows take the raw argmax.
    greedy = case["is_greedy"]
    assert torch.equal(
        new[greedy], case["logits"][greedy].float().argmax(dim=-1).to(torch.int32)
    )
    assert [k for k, _ in new_calls] == ["all_gather", "all_reduce"]
    n = vpv.TOPP_PROB_COLUMNS + vpv.TOPP_RACE_COLUMNS
    assert new_calls[0][1] == (96, 4 + 3 * n)
    assert new_calls[1][1] == (tp * n, 96)
    assert len(old_calls) == 2 + 10


def test_draft_only_top_p_set_takes_the_raw_argmax(tp_group):
    """A row whose top-p set is only its draft has no mass left for the race:
    both forms take the raw argmax, the draft."""
    tp, vocab = 4, 4 * 64
    case = _rows(12, vocab, seed=3)
    logits = case["logits"].float()
    logits[:4] = torch.randn(4, vocab) * 0.1
    logits[torch.arange(4), torch.tensor([3, 70, 140, 250])] = 30.0
    case["logits"] = logits.to(torch.bfloat16)
    case["excluded"][:4] = torch.tensor([3, 70, 140, 250])
    case["top_p"][:4] = 0.95
    case["is_greedy"][:4] = False
    old, new, flagged, _, _ = _both(tp_group, tp, case)
    assert torch.equal(new[:4], torch.tensor([3, 70, 140, 250], dtype=torch.int32))
    assert torch.equal(old, new) and int(flagged.sum()) == 0


# --- 2. planted controls ----------------------------------------------------


def _kept_and_probs(case: dict, row: int) -> tuple[torch.Tensor, torch.Tensor]:
    """The row's top-p set (sorted-cumsum rule on f64) and probabilities."""
    z = case["logits"][row].double() / float(case["divisor"][row])
    probs = torch.softmax(z, dim=-1)
    order = torch.argsort(probs, descending=True)
    csum = torch.cumsum(probs[order], dim=0)
    m = int((csum < float(case["top_p"][row])).sum()) + 1
    kept = torch.zeros_like(probs, dtype=torch.bool)
    kept[order[:m]] = True
    return kept, probs


def test_planted_uniforms_move_the_pick_across_the_top_p_boundary(tp_group):
    tp, vocab = 8, 8 * 128
    case = _rows(24, vocab, seed=11)
    case["is_greedy"][:] = False
    case["top_p"][:] = 0.9
    rows = [r for r in range(8, 16)]
    outside, inside = {}, {}
    for r in rows:
        kept, probs = _kept_and_probs(case, r)
        x = int(case["excluded"][r])
        open_ = torch.ones_like(kept)
        if x >= 0:
            open_[x] = False
        out_p = torch.where(~kept & open_, probs, -1.0)
        in_p = torch.where(kept & open_, probs, 2.0)
        outside[r] = int(out_p.argmax())
        inside[r] = int(in_p.argmin())
    base_old, base_new, _, _, _ = _both(tp_group, tp, case)
    assert torch.equal(base_old, base_new)

    lifted = dict(case, u=case["u"].clone())
    for r in rows:
        lifted["u"][r, outside[r]] = 1.0 - 1e-7
    old, new, _, _, _ = _both(tp_group, tp, lifted)
    assert torch.equal(old, new)
    assert torch.equal(new[rows], base_new[rows])

    lifted = dict(case, u=case["u"].clone())
    for r in rows:
        lifted["u"][r, inside[r]] = 1.0 - 1e-7
    old, new, _, _, _ = _both(tp_group, tp, lifted)
    assert torch.equal(old, new)
    assert new[rows].tolist() == [inside[r] for r in rows]


def test_membership_at_or_above_picks_other_tokens(tp_group, monkeypatch):
    """The membership test is strictly above the candidate's probability: at or
    above, the candidate's own mass counts, the last kept columns drop out and
    the picks move."""
    tp, vocab, rows = 8, 8 * 128, 16
    case = _rows(rows, vocab, seed=5)
    # Each row: its draft x at p ~0.6, one more token y at ~0.3, a tail of
    # ~0.08. At top_p 0.9 the set is {x, y} and the race takes y; at or
    # above, y's own mass reaches top_p, y drops out, the raw argmax x stays.
    g = torch.Generator().manual_seed(9)
    logits = torch.randn(rows, vocab, generator=g) * 0.05
    x = torch.randint(0, vocab, (rows,), generator=g)
    y = (x + 1 + torch.randint(0, vocab - 1, (rows,), generator=g)) % vocab
    logits[torch.arange(rows), x] = 9.0
    logits[torch.arange(rows), y] = 8.35
    case.update(
        logits=logits.to(torch.bfloat16),
        divisor=torch.ones(rows),
        top_p=torch.full((rows,), 0.9),
        excluded=x,
        is_greedy=torch.zeros(rows, dtype=torch.bool),
    )
    old, new, _, _, _ = _both(tp_group, tp, case)
    assert torch.equal(old, new)
    assert torch.equal(new, y.to(torch.int32))

    real_gt = torch.Tensor.__gt__
    calls = {"n": 0}

    def at_or_above(a, b):
        if isinstance(b, torch.Tensor) and a.dim() == 2 and b.dim() == 3:
            calls["n"] += 1
            return torch.ge(a, b)
        return real_gt(a, b)

    monkeypatch.setattr(torch.Tensor, "__gt__", at_or_above)
    _, broken, _, _, _ = _both(tp_group, tp, case)
    monkeypatch.undo()
    assert calls["n"] > 0
    assert torch.equal(broken, x.to(torch.int32))


# --- 3. the synthetic verify ------------------------------------------------


def _verify_case(batch: int, k: int, vocab: int, seed: int) -> dict:
    g = torch.Generator().manual_seed(seed)
    slots = batch * k
    case = _rows(slots + batch, vocab, seed)
    draft = torch.randint(0, vocab, (slots,), generator=g)
    draft[::5] = -1
    num_draft = torch.full((batch,), k, dtype=torch.int32)
    num_draft[1] = 0
    num_draft[2] = 1
    return {
        "logits": case["logits"],
        "draft": draft,
        "num_draft": num_draft,
        "segment": torch.arange(batch, dtype=torch.int32).repeat_interleave(k),
        "group": torch.arange(k, dtype=torch.int32).repeat(batch),
        "temperature": torch.tensor([1.0, 0.6, 1.5, 0.0, 1.0, 1.0, 0.8, 1.2])[
            torch.arange(batch) % 8
        ].unsqueeze(-1),
        "top_p": torch.tensor([0.95, 0.5, 1.0, 0.95])[
            torch.arange(batch) % 4
        ].unsqueeze(-1),
        "accept_u": torch.rand(slots, generator=g),
        "recover_u": torch.rand(slots, vocab, generator=g),
        "bonus_u": torch.rand(batch, vocab, generator=g),
        "rates": torch.tensor([0.8, 0.66, 0.53]),
    }


@pytest.mark.parametrize("uniform_slice", [False, True])
def test_synthetic_verify_matches_the_threshold_path(tp_group, uniform_slice):
    batch, k, tp, vocab = 8, 3, 8, 8 * 200 - 3
    c = _verify_case(batch, k, vocab, seed=21)
    slots = batch * k
    width, real = _layout(vocab, tp)
    shards = _split(c["logits"], tp, 0.0)
    target_idx = torch.arange(slots, dtype=torch.int64)
    bonus_idx = slots + torch.arange(batch, dtype=torch.int64)

    def verify(r):
        return vpv.vocab_parallel_spec_verify(
            shards[r],
            target_idx,
            bonus_idx,
            c["draft"],
            c["num_draft"],
            c["segment"],
            c["group"],
            c["temperature"],
            c["top_p"],
            c["accept_u"],
            c["recover_u"],
            c["bonus_u"],
            torch.tensor(r * width, dtype=torch.int32),
            real[r],
            tp,
            k,
            c["rates"],
            True,
            3,
            1e-5,
            uniform_slice=uniform_slice,
        )

    sim = tp_group(tp)
    out = sim.run(verify)
    calls = list(sim.calls)
    for o in out[1:]:
        assert torch.equal(o, out[0])
    assert [kind for kind, _ in calls] == ["all_gather", "all_reduce"]
    assert calls[0][1][0] == batch

    # The threshold path on every row, then the rejection sampler's assembly.
    temps = c["temperature"].squeeze(-1)
    seg = c["segment"].to(torch.int64)
    slot_t = temps[seg]
    divisor = torch.cat(
        [slot_t + rs.TEMPERATURE_EPS, torch.where(temps == 0, 1.0, temps)]
    )
    is_greedy = torch.cat([slot_t == 0, temps <= 1e-5])
    top_p = c["top_p"].squeeze(-1)
    excluded = torch.cat(
        [c["draft"].to(torch.int64).clamp(min=-1), torch.full((batch,), -1)]
    )
    us = _split(torch.cat([c["recover_u"], c["bonus_u"]]), tp, 0.5)
    sim = tp_group(tp)
    sampled = sim.run(
        lambda r: vpv.sample_on_shard(
            shards[r],
            divisor,
            torch.cat([top_p[seg], top_p]),
            excluded,
            is_greedy,
            (us[r],),
            torch.tensor(r * width, dtype=torch.int32),
            real[r],
            tp,
            3,
            uniforms_on_shard=True,
        )[0]
    )[0]
    accepted = rs.accepted_drafts(
        c["draft"].to(torch.int64),
        is_greedy[:slots],
        sampled[:slots],
        None,
        c["accept_u"],
        c["group"],
        c["rates"],
        True,
    )
    ref = rs.assemble_rejection_output(
        c["draft"].to(torch.int64),
        accepted,
        sampled[:slots],
        c["num_draft"],
        sampled[slots:],
        c["segment"],
        c["group"],
        k,
    )
    assert torch.equal(out[0], ref)


def test_output_rows_are_the_assembly_s_choice():
    """Each request's row: its first rejected declared slot, else its bonus row
    (no drafts, every draft accepted)."""
    segment = torch.tensor([0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3], dtype=torch.int32)
    group = torch.tensor([0, 1, 2] * 4, dtype=torch.int32)
    accepted = torch.tensor(
        [True, False, False, True, True, True, False, True, True, True, True, False]
    )
    num_draft = torch.tensor([3, 3, 0, 2], dtype=torch.int32)
    rows, at_slot = vpv.output_rows(accepted, num_draft, segment, group)
    assert rows.tolist() == [1, 12 + 1, 12 + 2, 12 + 3]
    assert at_slot.tolist() == [True, False, False, False]


# --- 4. statistics ----------------------------------------------------------


def test_draws_follow_the_exact_distribution(tp_group):
    """100,000 draws of one recovered row (its draft left out) on a 64-token
    vocabulary in 4 shards, at top_p 0.9: no token outside the top-p set, and
    a chi-square test against the renormalised set passes."""
    import numpy as np
    from scipy.stats import chisquare

    tp, vocab, draws, batch = 4, 64, 100_000, 25_000
    width, real = _layout(vocab, tp)
    g = torch.Generator().manual_seed(0)
    row = (torch.randn(vocab, generator=g) * 1.5).to(torch.bfloat16)
    draft = int(row.float().argmax())
    probs = torch.softmax(row.double(), dim=-1)
    order = probs.sort(descending=True)
    n_kept = int((order.values.cumsum(0) < 0.9).sum()) + 1
    target = torch.zeros(vocab, dtype=torch.float64)
    target[order.indices[:n_kept]] = probs[order.indices[:n_kept]]
    target[draft] = 0.0
    expected = (target / target.sum()).numpy() * draws
    shards = _split(row.unsqueeze(0), tp, 0.0)
    counts = np.zeros(vocab, dtype=np.int64)
    sim = tp_group(tp)
    for _ in range(draws // batch):
        us = _split(torch.rand((batch, vocab), generator=g), tp, 0.5)

        def rank_fn(r, us=us):
            return vpv.sample_on_shard_exchanges(
                shards[r].expand(batch, width),
                torch.ones(batch),
                torch.full((batch,), 0.9),
                torch.full((batch,), draft),
                torch.zeros(batch, dtype=torch.bool),
                us[r],
                torch.tensor(r * width, dtype=torch.int32),
                real[r],
                tp,
            )

        tokens, flagged = sim.run(rank_fn)[0]
        assert int(flagged.sum()) == 0
        counts += np.bincount(tokens.numpy(), minlength=vocab)
    assert counts[expected == 0].sum() == 0
    keep = expected >= 5
    obs = np.append(counts[keep], counts[~keep].sum())
    exp = np.append(expected[keep], expected[~keep].sum())
    if exp[-1] == 0:
        obs, exp = obs[:-1], exp[:-1]
    assert float(chisquare(obs, exp).pvalue) > 1e-3


def test_synthetic_verify_with_shard_rng_matches_the_threshold_path(tp_group):
    """Under TPU_SAMPLER_VP_SHARD_RNG (a shared Threefry key) each output row
    takes the uniforms it has in the full draw (`shard_uniforms_threefry` at
    its row id), so the verify's output equals the threshold path's on every
    row drawn from the same key."""
    batch, k, tp, vocab = 8, 3, 8, 8 * 200
    c = _verify_case(batch, k, vocab, seed=33)
    slots = batch * k
    width, real = _layout(vocab, tp)
    shards = _split(c["logits"], tp, 0.0)
    target_idx = torch.arange(slots, dtype=torch.int64)
    bonus_idx = slots + torch.arange(batch, dtype=torch.int64)
    key = torch.tensor([12345, -678, 91011, 1213], dtype=torch.int32)

    def verify(r):
        return vpv.vocab_parallel_spec_verify(
            shards[r],
            target_idx,
            bonus_idx,
            c["draft"],
            c["num_draft"],
            c["segment"],
            c["group"],
            c["temperature"],
            c["top_p"],
            c["accept_u"],
            None,
            None,
            torch.tensor(r * width, dtype=torch.int32),
            real[r],
            tp,
            k,
            c["rates"],
            True,
            3,
            1e-5,
            rng_key=key,
        )

    sim = tp_group(tp)
    out = sim.run(verify)
    assert [kind for kind, _ in sim.calls] == ["all_gather", "all_reduce"]

    temps = c["temperature"].squeeze(-1)
    seg = c["segment"].to(torch.int64)
    slot_t = temps[seg]
    divisor = torch.cat(
        [slot_t + rs.TEMPERATURE_EPS, torch.where(temps == 0, 1.0, temps)]
    )
    is_greedy = torch.cat([slot_t == 0, temps <= 1e-5])
    top_p = c["top_p"].squeeze(-1)
    excluded = torch.cat(
        [c["draft"].to(torch.int64).clamp(min=-1), torch.full((batch,), -1)]
    )

    def full_rows(r):
        u = vpv.shard_uniforms_threefry(
            slots + batch, width, torch.tensor(r * width, dtype=torch.int32), key
        )
        return vpv.sample_on_shard(
            shards[r],
            divisor,
            torch.cat([top_p[seg], top_p]),
            excluded,
            is_greedy,
            (u,),
            torch.tensor(r * width, dtype=torch.int32),
            real[r],
            tp,
            3,
            uniforms_on_shard=True,
        )[0]

    sim = tp_group(tp)
    sampled = sim.run(full_rows)[0]
    accepted = rs.accepted_drafts(
        c["draft"].to(torch.int64),
        is_greedy[:slots],
        sampled[:slots],
        None,
        c["accept_u"],
        c["group"],
        c["rates"],
        True,
    )
    ref = rs.assemble_rejection_output(
        c["draft"].to(torch.int64),
        accepted,
        sampled[:slots],
        c["num_draft"],
        sampled[slots:],
        c["segment"],
        c["group"],
        k,
    )
    for o in out:
        assert torch.equal(o, ref)


def test_threefry_rows_are_the_full_draws_rows():
    """`shard_uniforms_threefry` at chosen row ids gives those rows of the
    full draw, bit for bit."""
    key = torch.tensor([7, 8, 9, 10], dtype=torch.int32)
    start = torch.tensor(400, dtype=torch.int32)
    full = vpv.shard_uniforms_threefry(32, 200, start, key)
    rows = torch.tensor([5, 0, 31, 17], dtype=torch.int64)
    some = vpv.shard_uniforms_threefry(4, 200, start, key, row_ids=rows)
    assert torch.equal(some, full[rows])
