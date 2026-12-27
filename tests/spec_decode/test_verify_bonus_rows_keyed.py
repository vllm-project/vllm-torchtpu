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
"""spec_verify_bonus_rows (the model's `verify_bonus_rows` opt-in) under the
keyed row-split verify
(TPU_SAMPLER_KEYED_RNG + TPU_SAMPLER_KEYED_ROW_SPLIT) each rank samples only
its block of the bonus rows and the tokens ride the verify rows' all-gather.
The tokens equal the flag-off program's (every rank sampling every bonus row)
bit for bit for the same counter: greedy, temperature, top-k and top-p rows,
real and synthetic acceptance (length 4.04 over 7 drafts, the decode leg).

Runs the eager impls on CPU with the TP all-gather emulated: a first pass
records every rank's gathered block, a second hands every rank their
concatenation in rank order."""

from types import SimpleNamespace
from unittest import mock

import pytest
import torch
import torch._dynamo
from vllm.config.speculative import SpeculativeConfig
from vllm.v1.spec_decode.utils import unconditional_to_conditional_rates

from vllm_torchtpu.distributed import pallas_all_reduce
from vllm_torchtpu.layers.adapter.sample import rejection_sampler as rs

VOCAB = 5 * 128
K = 7


def _rates(length=4.04, k=K):
    rates = SpeculativeConfig._acceptance_length_to_rates(length, k)
    return torch.tensor(unconditional_to_conditional_rates(rates), dtype=torch.float32)


def _inputs(num_reqs=16, seed=0, synthetic=True, length=4.04):
    """``num_reqs`` requests, K slots each (``num_reqs * K`` verify rows);
    draft lengths 0..K (unused slots -1), so with synthetic acceptance some
    requests accept every draft and take the bonus token. Per request:
    greedy, temperature only, top-k and top-p rows."""
    g = torch.Generator().manual_seed(seed)
    rows = num_reqs * K
    target = torch.randn(rows, VOCAB, generator=g) * 3
    bonus = (torch.randn(num_reqs, VOCAB, generator=g) * 3).to(torch.bfloat16)
    lengths = torch.tensor(
        [(i * 3) % (K + 1) for i in range(num_reqs)], dtype=torch.int32
    )
    segment_ids = torch.arange(num_reqs).repeat_interleave(K)
    group_indices = torch.arange(K).repeat(num_reqs).to(torch.int32)
    draft = torch.where(
        torch.rand(rows, generator=g) < 0.7,
        target.argmax(-1),
        torch.randint(0, VOCAB, (rows,), generator=g),
    )
    draft = torch.where(group_indices < lengths[segment_ids], draft, -1)
    temps = torch.tensor([0.0, 1.0, 0.7, 1.3] * (num_reqs // 4)).view(-1, 1)
    top_k = torch.tensor([0, 0, 5, 0] * (num_reqs // 4), dtype=torch.int32).view(-1, 1)
    top_p = torch.tensor([1.0, 1.0, 1.0, 0.95] * (num_reqs // 4)).view(-1, 1)
    return dict(
        draft_token_ids=draft,
        target_logits=target.to(torch.bfloat16),
        bonus_logits=bonus,
        num_draft_tokens=lengths,
        segment_ids=segment_ids,
        group_indices=group_indices,
        max_draft_tokens=K,
        req_temperatures=temps.to(torch.bfloat16),
        req_top_k=top_k,
        req_top_p=top_p,
        rng_counter=torch.tensor(11, dtype=torch.int32),
        synthetic_conditional_rates=_rates(length) if synthetic else None,
        synthetic_mode=synthetic,
    )


def _keyed(batch, variant=(0, True, True), **extra):
    topk_candidates, apply_topk_topp, apply_top_k = variant
    return rs._random_rejection_sample_keyed_impl(
        **batch,
        topk_candidates=topk_candidates,
        apply_topk_topp=apply_topk_topp,
        apply_top_k=apply_top_k,
        **extra,
    )


def _split_run(batch, tp, bonus, variant=(0, True, True), fault=None):
    """Every rank's (tokens, counter) under the keyed row split, the
    all-gather emulated. ``fault``: "rank" makes each rank compute the next
    rank's blocks, "order" gathers the blocks in reverse order."""
    words = {}
    current = {}

    def record(x, dim=0):
        words[current["rank"]] = x.clone()
        return torch.cat([x] * tp, dim=dim)

    def gather(x, dim=0):
        order = range(tp - 1, -1, -1) if fault == "order" else range(tp)
        return torch.cat([words[r] for r in order], dim=dim)

    outs = []
    for stub in (record, gather):
        outs = []
        with mock.patch.object(pallas_all_reduce, "tp_all_gather", stub):
            for r in range(tp):
                current["rank"] = r
                block = (r + 1) % tp if fault == "rank" else r
                extra = {"bonus_rows_split": True} if bonus else {}
                outs.append(
                    _keyed(
                        batch,
                        variant,
                        row_split_rank=torch.tensor([block], dtype=torch.int32),
                        row_split_tp=tp,
                        **extra,
                    )
                )
    return outs, words


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.setenv("TPU_SPEC_SYNTHETIC_FULL_VERIFY_SAMPLER", "1")


@pytest.mark.parametrize("glue_trim", ["0", "1"])
@pytest.mark.parametrize(
    "variant", [(0, True, True), (0, False, True), (0, True, False)]
)
@pytest.mark.parametrize("synthetic", [True, False], ids=["synthetic", "real"])
@pytest.mark.parametrize("tp", [2, 4, 8])
def test_bonus_rows_split_equals_off(monkeypatch, tp, synthetic, variant, glue_trim):
    """On (each rank its bonus block) == off with the same row split ==
    the unsplit keyed program, on every rank, tokens and counter."""
    monkeypatch.setenv("TPU_SPEC_VERIFY_GLUE_TRIM", glue_trim)
    batch = _inputs(seed=tp, synthetic=synthetic)
    want, want_counter = _keyed(batch, variant)
    off, _ = _split_run(batch, tp, bonus=False, variant=variant)
    on, _ = _split_run(batch, tp, bonus=True, variant=variant)
    for (o, c_off), (n, c_on) in zip(off, on):
        assert torch.equal(o, want)
        assert torch.equal(n, want)
        assert int(c_off) == int(c_on) == int(want_counter)


@pytest.mark.parametrize("tp", [2, 8])
@pytest.mark.parametrize("synthetic", [True, False], ids=["synthetic", "real"])
def test_gathered_bonus_tokens_are_the_unsplit_samples(tp, synthetic):
    """The bonus tokens every rank ends with are `sample_bonus` on all rows
    with the unsplit keyed draw, bit for bit (whether or not the output
    uses them), and they contain greedy and sampled rows."""
    batch = _inputs(seed=3 + tp, synthetic=synthetic)
    keys = rs.stream_keys(
        batch["rng_counter"], batch["bonus_logits"].shape[0], rs.STREAM_BONUS
    )
    want = (
        rs.sample_bonus(
            batch["bonus_logits"],
            batch["req_temperatures"],
            rs.keyed_uniform(keys, VOCAB),
            batch["req_top_k"],
            batch["req_top_p"],
        )
        .view(-1)
        .to(torch.int32)
    )
    # Sampled rows are not all argmax (the draw matters), greedy rows are.
    argmax = batch["bonus_logits"].argmax(-1).to(torch.int32)
    greedy = batch["req_temperatures"].view(-1) == 0
    assert torch.equal(want[greedy], argmax[greedy])
    assert not torch.equal(want[~greedy], argmax[~greedy])
    _, words = _split_run(batch, tp, bonus=True)
    per_rank = batch["draft_token_ids"].shape[0] // tp
    got = torch.cat([words[r][per_rank:, 0] for r in range(tp)])
    assert torch.equal(got, want)


def test_bonus_tokens_reach_the_output():
    """Synthetic 4.04 over 7 drafts: requests with at most 3 drafts accept
    them all and take the bonus token, so the check above is not vacuous."""
    batch = _inputs(seed=1)
    out, _ = _keyed(batch)
    lengths = batch["num_draft_tokens"].to(torch.int64)
    take = lengths <= 3
    assert bool(take.any())
    keys = rs.stream_keys(batch["rng_counter"], lengths.shape[0], rs.STREAM_BONUS)
    bonus = (
        rs.sample_bonus(
            batch["bonus_logits"],
            batch["req_temperatures"],
            rs.keyed_uniform(keys, VOCAB),
            batch["req_top_k"],
            batch["req_top_p"],
        )
        .view(-1)
        .to(torch.int32)
    )
    picked = out[torch.arange(lengths.shape[0]), lengths]
    assert torch.equal(picked[take], bonus[take])


@pytest.mark.parametrize("fault", ["rank", "order"])
def test_fault_controls(fault):
    """A rank sampling another rank's bonus block, or the blocks gathered
    out of order, is caught."""
    batch = _inputs(seed=5, num_reqs=16, length=1.0)  # every row: bonus or recovery
    batch["num_draft_tokens"] = torch.zeros(16, dtype=torch.int32)
    batch["draft_token_ids"] = torch.full_like(batch["draft_token_ids"], -1)
    want, _ = _keyed(batch)
    outs, _ = _split_run(batch, 4, bonus=True, fault=fault)
    assert not torch.equal(outs[0][0], want)


def test_needs_the_row_split_and_divisible_rows():
    batch = _inputs()
    with pytest.raises(ValueError):
        _keyed(batch, bonus_rows_split=True)
    with pytest.raises(ValueError):
        _keyed(
            batch,
            row_split_rank=torch.tensor([0], dtype=torch.int32),
            row_split_tp=7,  # 112 verify rows divide over 7 ranks, 16 requests do not
            bonus_rows_split=True,
        )


def test_dynamo_fullgraph():
    """The flag-on program traces in one graph (the keyed program is
    compiled with fullgraph=True) and gives the unsplit tokens."""
    batch = _inputs(seed=2)
    want, _ = _keyed(batch)
    tp = 2
    _, words = _split_run(batch, tp, bonus=True)

    def gather(x, dim=0):
        return torch.cat([x, words[1]], dim=dim)

    torch._dynamo.reset()
    with mock.patch.object(pallas_all_reduce, "tp_all_gather", gather):
        fn = torch.compile(
            rs._random_rejection_sample_keyed_impl, backend="eager", fullgraph=True
        )
        out, _ = fn(
            **batch,
            row_split_rank=torch.tensor([0], dtype=torch.int32),
            row_split_tp=tp,
            bonus_rows_split=True,
        )
    torch._dynamo.reset()
    assert torch.equal(out, want)


def _runner_self(split, bonus_rows=False):
    logged = []
    sampler = SimpleNamespace(_row_split_args=lambda t, q: split)
    model = SimpleNamespace(verify_bonus_rows=lambda: bonus_rows)
    return SimpleNamespace(
        rejection_sampler=sampler, model=model, _log_spec_glue_once=logged.append
    ), logged


@pytest.mark.parametrize(
    "flag,num_reqs,split,expect_extra",
    [
        ("0", 16, True, False),  # off: the call is unchanged
        ("1", 16, True, True),
        ("1", 12, True, False),  # 12 bonus rows over 8 ranks: old path
        ("1", 16, False, False),  # no row split: no arguments at all
    ],
)
def test_runner_split_args(monkeypatch, flag, num_reqs, split, expect_extra):
    from vllm_torchtpu.runner.tpu_runner import TPUModelRunner

    monkeypatch.setenv("TPU_SAMPLER_KEYED_ROW_SPLIT", "1")
    rank = torch.tensor([3], dtype=torch.int32)
    split_args = (rank, 8) if split else ()
    fake, _ = _runner_self(split_args, bonus_rows=flag == "1")
    target = torch.empty(64, VOCAB)
    bonus = torch.empty(num_reqs, VOCAB)
    got = TPUModelRunner._keyed_row_split_args(fake, target, bonus)
    if not split:
        assert got == ()
    elif expect_extra:
        assert got == (rank, 8, True)
    else:
        assert got == (rank, 8) and got[0] is rank
