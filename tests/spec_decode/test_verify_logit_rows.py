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
"""model_plan spec_verify_logit_rows: the row-split verify takes its target
logits as this rank's row block (one all-to-all of the LM head shards) and
the bonus rows gathered. The blocks hold the gathered logits' values, and a
verify chunk run on them returns the gathered path's tokens with the same
random draws (fixed seed), on every rank."""

from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest
import torch

from tests.spec_decode.test_spec_verify_coarse_pad import (
    _Step,
    _verify_runner,
)
from vllm_torchtpu.distributed import pallas_all_reduce
from vllm_torchtpu.runner import tpu_runner
from vllm_torchtpu.runner.tpu_runner import TPUModelRunner, VerifyLogitRows


def _rank_heads(full: torch.Tensor, tp: int, bonus_idx, target_idx, vocab, shift=0):
    """Every rank's `_verify_logit_rows_from_shards` on the vocab shards of
    ``full`` ``[rows, tp * shard_vocab]``, the collectives emulated across
    ranks. ``shift``: the all-to-all delivers rank r the blocks meant for
    rank r + shift (fault control)."""
    shard_vocab = full.shape[1] // tp
    shards = [full[:, d * shard_vocab : (d + 1) * shard_vocab] for d in range(tp)]
    per = target_idx.shape[0] // tp
    outs = []
    for r in range(tp):

        def all_gather(x, r=r):
            # Every rank's same rows, concatenated along the vocab.
            return torch.cat(
                [torch.index_select(s, 0, bonus_idx) for s in shards], dim=-1
            )

        def all_to_all(x, r=r):
            # Block r of every rank's [tp, rows / tp, shard_vocab] send.
            b = (r + shift) % tp
            return torch.stack(
                [
                    torch.index_select(s, 0, target_idx)
                    .reshape(tp, per, shard_vocab)[b]
                    for s in shards
                ]
            )

        outs.append(
            tpu_runner._verify_logit_rows_from_shards(
                shards[r], bonus_idx, target_idx, vocab, tp, all_gather, all_to_all
            )
        )
    return outs


@pytest.mark.parametrize("tp", [2, 4, 8])
@pytest.mark.parametrize("pad", [0, 5])
def test_row_blocks_hold_the_gathered_logits(tp, pad):
    """Bonus rows == the gathered logits' bonus rows; rank r's block ==
    rows [r * per, (r + 1) * per) of the gathered target rows; vocab pad
    columns dropped."""
    g = torch.Generator().manual_seed(tp + pad)
    rows, vocab = 8 * tp, 64 * tp - pad
    full = torch.randn((rows, 64 * tp), generator=g).to(torch.bfloat16)
    target_idx = torch.randperm(rows, generator=g)[: 4 * tp].to(torch.int32)
    bonus_idx = torch.randint(0, rows, (3,), generator=g, dtype=torch.int32)
    per = target_idx.shape[0] // tp
    gathered_target = full[target_idx.long(), :vocab]
    for r, (bonus, block) in enumerate(_rank_heads(full, tp, bonus_idx, target_idx, vocab)):
        assert torch.equal(bonus, full[bonus_idx.long(), :vocab])
        assert torch.equal(block, gathered_target[r * per : (r + 1) * per])


def test_row_blocks_fault_is_caught():
    """Fault control: a misrouted all-to-all hands rank r another block."""
    g = torch.Generator().manual_seed(0)
    full = torch.randn((16, 128), generator=g)
    idx = torch.arange(16, dtype=torch.int32)
    good = _rank_heads(full, 2, idx[:2], idx, 128)
    bad = _rank_heads(full, 2, idx[:2], idx, 128, shift=1)
    assert not torch.equal(good[0][1], bad[0][1])


# --- the verify chunk on row blocks ------------------------------------------


def _chunk(step, synthetic, logits_of, tp, seed, monkeypatch):
    """`_sample_spec_verify_chunk` on every rank with the rows split over
    ``tp`` ranks (the per-row all-gather emulated by two passes, as
    test_verify_row_split._split_run). ``logits_of(r)`` is rank r's chunk
    logits. Returns each rank's tokens and generator position."""
    monkeypatch.setenv("TPU_SPEC_SYNTHETIC_FULL_VERIFY_SAMPLER", "1")
    monkeypatch.setenv("TPU_SPEC_VERIFY_ROW_SPLIT_MIN_ROWS", "1")
    monkeypatch.setenv("TPU_SPEC_SYNTHETIC_INGRAPH_RNG", "0")
    md = step.mds[False]
    md.synthetic_verify = None
    md.synthetic_output = None
    md.synthetic_row_rank = None
    words = {}
    current = {}

    def record(x, dim=0):
        words[current["rank"]] = x.clone()
        return torch.cat([x] * tp, dim=dim)

    def gather(x, dim=0):
        return torch.cat([words[r] for r in range(tp)], dim=dim)

    results = []
    for stub in (record, gather):
        results = []
        with mock.patch.object(pallas_all_reduce, "tp_all_gather", stub):
            for r in range(tp):
                current["rank"] = r
                runner = _verify_runner(step, synthetic, step.table.shape[1])
                runner.rejection_sampler.verify_row_split = (
                    torch.tensor([r], dtype=torch.int32),
                    tp,
                )
                runner._keyed_real_verify = lambda: False
                gen = torch.Generator().manual_seed(seed + 1000)
                with torch.compiler.set_stance("force_eager"):
                    out = TPUModelRunner._sample_spec_verify_chunk(
                        runner,
                        logits_of(r),
                        md,
                        grammar_output=None,
                        scheduler_output=SimpleNamespace(),
                        cur_start_idx=0,
                        cur_end_idx=step.num_reqs,
                        all_greedy=False,
                        sampling_generator=gen,
                    )
                results.append((out, torch.rand(16, generator=gen)))
    return results


@pytest.mark.parametrize("synthetic", [False, True], ids=["real", "synthetic"])
@pytest.mark.parametrize("tp", [2, 4])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_chunk_on_row_blocks_matches_gathered(synthetic, tp, seed, monkeypatch):
    """Equivalence (fixed seed): the chunk on (bonus rows, this rank's target
    block) returns the gathered chunk's tokens on every rank and leaves the
    generator where the gathered chunk does (same bonus, accept and recover
    draws)."""
    # 13 requests in a 16-request bucket: padded rows, and the row count
    # (the padded logits length) divides by tp.
    step = _Step("c48", 13 * 4, 13, seed=seed, vocab=96)
    md = step.mds[False]
    logits = step.table[md.final_logits_indices]
    rows = int(md.target_logits_indices.shape[0])
    assert rows % tp == 0
    per = rows // tp
    target = logits[md.target_logits_indices.long()]
    bonus = logits[md.bonus_logits_indices.long()]
    want = _chunk(step, synthetic, lambda r: logits, tp, seed, monkeypatch)
    got = _chunk(
        step,
        synthetic,
        lambda r: VerifyLogitRows(bonus, target[r * per : (r + 1) * per]),
        tp,
        seed,
        monkeypatch,
    )
    for (w_out, w_gen), (g_out, g_gen) in zip(want, got):
        assert torch.equal(g_out, w_out)
        assert torch.equal(g_gen, w_gen)
    # And the gathered chunk itself is the unsplit verify's.
    assert all(torch.equal(w[0], want[0][0]) for w in want)


def test_chunk_on_row_blocks_fault_is_caught(monkeypatch):
    """Fault control: every rank handed block 0 changes some rank's tokens."""
    step = _Step("c48", 13 * 4, 13, seed=0, vocab=96)
    md = step.mds[False]
    logits = step.table[md.final_logits_indices]
    target = logits[md.target_logits_indices.long()]
    bonus = logits[md.bonus_logits_indices.long()]
    per = target.shape[0] // 2
    want = _chunk(step, False, lambda r: logits, 2, 0, monkeypatch)
    bad = _chunk(
        step, False, lambda r: VerifyLogitRows(bonus, target[:per]), 2, 0, monkeypatch
    )
    assert any(not torch.equal(b[0], w[0]) for b, w in zip(bad, want))


def test_chunk_refuses_row_blocks_when_full_logits_are_needed(monkeypatch):
    """A greedy chunk, a grammar mask or min_tokens rows need every row's
    full logits: row blocks there fail loudly."""
    step = _Step("c48", 13 * 4, 13, seed=0, vocab=96)
    md = step.mds[False]
    runner = _verify_runner(step, False, 96)
    runner._keyed_real_verify = lambda: False
    blocks = VerifyLogitRows(torch.zeros(16, 96), torch.zeros(26, 96))
    kw = dict(
        scheduler_output=SimpleNamespace(),
        cur_start_idx=0,
        cur_end_idx=step.num_reqs,
        sampling_generator=None,
    )
    with pytest.raises(RuntimeError, match="row blocks"):
        TPUModelRunner._sample_spec_verify_chunk(
            runner, blocks, md, grammar_output=None, all_greedy=True, **kw
        )
    with pytest.raises(RuntimeError, match="row blocks"):
        TPUModelRunner._sample_spec_verify_chunk(
            runner, blocks, md, grammar_output=object(), all_greedy=False, **kw
        )
    with pytest.raises(RuntimeError, match="row blocks"):
        TPUModelRunner._sample_spec_verify_chunk(
            runner, blocks, md, grammar_output=None, all_greedy=False,
            min_toks={0: object()}, **kw,
        )


# --- gating -------------------------------------------------------------------


def _gate_runner(opt_in=True, split=True, block=False, shard=True):
    model = SimpleNamespace(verify_logit_rows=lambda: opt_in)
    if shard:
        model.compute_logits_shard = lambda h: h
    sampler = SimpleNamespace(
        verify_row_split=(torch.tensor([0]), 8) if split else None,
        block_mode=block,
    )
    return SimpleNamespace(model=model, rejection_sampler=sampler)


@pytest.mark.parametrize(
    "kw,on",
    [
        ({}, True),
        ({"opt_in": False}, False),
        ({"split": False}, False),
        ({"block": True}, True),
        ({"shard": False}, False),
    ],
)
def test_opt_in_needs_the_row_split(kw, on):
    runner = _gate_runner(**kw)
    assert TPUModelRunner._verify_logit_rows_opt_in(runner) is on


def test_opt_in_off_without_model_hook():
    runner = _gate_runner()
    runner.model = SimpleNamespace(compute_logits_shard=lambda h: h)
    assert TPUModelRunner._verify_logit_rows_opt_in(runner) is False


@pytest.mark.parametrize(
    "change,on",
    [
        ({}, True),
        ({"_verify_logit_rows_on": False}, False),
        ({"all_greedy": True}, False),
        ({"structured": True}, False),
        ({"logprobs": 5}, False),
        ({"min_tokens": True}, False),
    ],
)
def test_step_gate(change, on):
    """Per step: off for greedy batches and whenever a request needs every
    row's full logits (grammar, logprobs, min_tokens)."""
    runner = SimpleNamespace(
        _verify_logit_rows_on=change.get("_verify_logit_rows_on", True),
        input_batch=SimpleNamespace(
            all_greedy=change.get("all_greedy", False),
            max_num_logprobs=change.get("logprobs"),
            req_id_to_index={"a": 0},
        ),
        _min_tokens=SimpleNamespace(any_in=lambda ids: change.get("min_tokens", False)),
        _keyed_real_verify=lambda: False,
    )
    sched = SimpleNamespace(has_structured_output_requests=change.get("structured", False))
    assert TPUModelRunner._verify_logit_rows_this_step(runner, sched) is on


def test_fit_needs_a_decode_only_split_chunk(monkeypatch):
    monkeypatch.setenv("TPU_SPEC_SYNTHETIC_FULL_VERIFY_SAMPLER", "1")
    monkeypatch.setenv("TPU_SPEC_VERIFY_ROW_SPLIT_MIN_ROWS", "32")
    from vllm_torchtpu.layers.adapter.sample.rejection_sampler import (
        RejectionSampler,
    )

    sampler = RejectionSampler()
    sampler.verify_row_split = (torch.tensor([0], dtype=torch.int32), 8)
    runner = SimpleNamespace(rejection_sampler=sampler)
    md = SimpleNamespace(
        target_logits_indices=torch.zeros(64, dtype=torch.int32),
        fine_logits_indices=None,
    )
    fit = TPUModelRunner._verify_logit_rows_fit
    idx = torch.zeros(64, dtype=torch.int32)
    assert fit(runner, torch.zeros(64, 4), idx, md)
    # Mixed chunk: hidden rows beyond the logits rows.
    assert not fit(runner, torch.zeros(80, 4), idx, md)
    # Coarse-pad rows.
    md.fine_logits_indices = idx
    assert not fit(runner, torch.zeros(64, 4), idx, md)
    md.fine_logits_indices = None
    # Below the row split's minimum.
    md.target_logits_indices = torch.zeros(24, dtype=torch.int32)
    assert not fit(runner, torch.zeros(24, 4), idx[:24], md)
    # Not divisible by tp.
    md.target_logits_indices = torch.zeros(36, dtype=torch.int32)
    assert not fit(runner, torch.zeros(36, 4), idx[:36], md)


def test_precompile_warms_head_and_sampler(monkeypatch):
    """`_precompile_verify_logit_rows` runs the row-block head on a
    decode-only chunk and the sampler on its block (target_logits_split) in
    every unkeyed variant; skipped when the bucket is not split."""
    monkeypatch.setenv("TPU_SPEC_VERIFY_ROW_SPLIT_MIN_ROWS", "8")
    from vllm_torchtpu.layers.adapter.sample.rejection_sampler import (
        RejectionSampler,
    )

    synced = []

    def strict_sync(tensors=None, wait=True):
        # The real signature: one tensor or a sequence, then a bool.
        assert isinstance(wait, bool)
        synced.append(tensors)

    monkeypatch.setattr(tpu_runner, "synchronize_tensors", strict_sync)
    calls = []
    sampler = RejectionSampler()
    sampler.verify_row_split = (torch.tensor([0], dtype=torch.int32), 8)
    sampler.forward = lambda **kw: calls.append(kw) or torch.zeros(1)
    heads = []

    def head(hidden, logits_idx, bonus_idx, target_idx):
        heads.append((tuple(hidden.shape), tuple(logits_idx.shape), tuple(bonus_idx.shape)))
        return torch.zeros(bonus_idx.shape[0], 32), torch.zeros(target_idx.shape[0] // 8, 32)

    runner = SimpleNamespace(
        rejection_sampler=sampler,
        model_config=SimpleNamespace(get_hidden_size=lambda: 16),
        _hidden_states_dtype=torch.bfloat16,
        device="cpu",
        speculative_config=SimpleNamespace(num_speculative_tokens=7),
        compute_verify_logit_rows=head,
        _real_verify_variants=lambda unkeyed=False: [(0, True, True), (0, False, True)],
    )
    z = lambda n, dt=torch.int32: torch.zeros(n, dtype=dt)  # noqa: E731
    args = (z(64), z(64), z(64, torch.int64), z(64), z(8), z(8), z(8),
            torch.zeros(64), torch.zeros(64, 1), z(64), torch.ones(64, 1),
            torch.zeros(64, 32), None, False)
    TPUModelRunner._precompile_verify_logit_rows(runner, 64, *args)
    assert heads == [((64, 16), (64,), (8,))]
    assert len(calls) == 2 and all(c["target_logits_split"] for c in calls)
    assert all(tuple(c["target_logits"].shape) == (8, 32) for c in calls)
    assert isinstance(synced[0], (list, tuple)) and len(synced[0]) == 2
    # Buckets the row split leaves whole (not a multiple of tp, or below
    # its minimum row count) warm nothing.
    for rows in (60, 4):
        heads.clear()
        calls.clear()
        TPUModelRunner._precompile_verify_logit_rows(runner, rows, *args)
        assert heads == [] and calls == []
