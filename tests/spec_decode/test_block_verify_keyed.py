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
"""Block verification (`rejection_sample_method="block"`) and keyed verify
with probabilistic draft distributions `q` and row-scoped logits."""

from types import SimpleNamespace
from unittest import mock

import pytest
import torch

from vllm_torchtpu.distributed import pallas_all_reduce
from vllm_torchtpu.layers.adapter.sample import rejection_sampler as rs
from vllm_torchtpu.runner.tpu_runner import TPUModelRunner
from vllm_torchtpu.spec_decode.dspark import DSparkProposer

K = 7
VOCAB = 128


def _make_batch(seed: int = 0, reqs: int = 4, vocab: int = VOCAB):
    g = torch.Generator().manual_seed(seed)
    rows = reqs * K
    q = torch.softmax(torch.randn(rows, vocab, generator=g) * 1.5, dim=-1)
    draft = torch.multinomial(q, 1, generator=g).view(-1).to(torch.int32)
    # Include a placeholder slot to exercise early block cut.
    draft[K + 3] = -1
    target_logits = (torch.randn(rows, vocab, generator=g) * 2.0).to(torch.bfloat16)
    bonus_logits = (torch.randn(reqs, vocab, generator=g) * 2.0).to(torch.bfloat16)
    temps = torch.tensor([0.0, 1.0, 0.7, 1.2][:reqs], dtype=torch.bfloat16).view(-1, 1)
    top_k = torch.tensor([0, 0, 16, 0][:reqs], dtype=torch.int32).view(-1, 1)
    top_p = torch.tensor([1.0, 0.95, 1.0, 0.9][:reqs], dtype=torch.float32).view(-1, 1)
    return dict(
        draft_token_ids=draft,
        target_logits=target_logits,
        bonus_logits=bonus_logits,
        num_draft_tokens=torch.full((reqs,), K, dtype=torch.int32),
        segment_ids=torch.arange(reqs, dtype=torch.int64).repeat_interleave(K),
        group_indices=torch.arange(K, dtype=torch.int32).repeat(reqs),
        max_draft_tokens=K,
        req_temperatures=temps,
        req_top_k=top_k,
        req_top_p=top_p,
        rng_counter=torch.tensor(42 + seed, dtype=torch.int32),
        draft_probs=q,
    )


def _emulate_tp_all_gather(fn_per_rank, tp: int):
    """Run ``fn_per_rank(rank)`` across ``tp`` ranks with an emulated
    ``tp_all_gather`` barrier matching SPMD collective semantics."""
    stage_outputs: list[list[torch.Tensor]] = []

    def run_pass(collected_stages: list[list[torch.Tensor]]):
        results = []
        next_stage: list[torch.Tensor] = []
        for r in range(tp):
            call_idx = [0]

            def gather(x, dim=0, _r=r, _idx=call_idx):
                i = _idx[0]
                _idx[0] += 1
                if i < len(collected_stages):
                    return torch.cat(collected_stages[i], dim=dim)
                next_stage.append(x.clone())
                # First discovery pass: return placeholder matching shape so
                # subsequent stages can execute only after barrier fills.
                return torch.cat([x] * tp, dim=dim)

            with mock.patch.object(pallas_all_reduce, "tp_all_gather", gather):
                results.append(fn_per_rank(r))
        return results, next_stage

    # Block verify performs 2 all-gathers; standard performs 1. Run until
    # no new all-gather stage is discovered, then one final converged pass.
    for _ in range(4):
        results, next_stage = run_pass(stage_outputs)
        if not next_stage:
            return results
        stage_outputs.append(next_stage)
    results, _ = run_pass(stage_outputs)
    return results


@pytest.mark.parametrize("block_mode", [False, True], ids=["standard", "block"])
@pytest.mark.parametrize("rows_scoped", [False, True], ids=["full_logits", "scoped"])
@pytest.mark.parametrize("q_split", [False, True], ids=["q_full", "q_split"])
@pytest.mark.parametrize("tp", [2, 4])
def test_keyed_verify_with_q_and_block_matches_unsplit(
    block_mode, rows_scoped, q_split, tp
):
    """`random_rejection_sample_keyed` with probabilistic `q`, `block_mode`,
    row split, `draft_probs_split`, and `rows_scoped` matches unsplit keyed
    verify bit-for-bit on every TP rank."""
    batch = _make_batch(seed=3, reqs=4)
    want, want_counter = rs._random_rejection_sample_keyed_impl(
        batch["draft_token_ids"],
        batch["target_logits"],
        batch["bonus_logits"],
        batch["num_draft_tokens"],
        batch["segment_ids"],
        batch["group_indices"],
        batch["max_draft_tokens"],
        batch["req_temperatures"],
        batch["req_top_k"],
        batch["req_top_p"],
        batch["rng_counter"],
        None,
        False,
        draft_probs=batch["draft_probs"],
        block_mode=block_mode,
    )
    rows = batch["draft_token_ids"].shape[0]
    reqs = batch["num_draft_tokens"].shape[0]
    per_row = rows // tp
    per_req = reqs // tp

    def run_rank(r: int):
        rank = torch.tensor([r], dtype=torch.int32)
        t_logits = (
            batch["target_logits"][r * per_row : (r + 1) * per_row]
            if rows_scoped
            else batch["target_logits"]
        )
        b_logits = (
            batch["bonus_logits"][r * per_req : (r + 1) * per_req]
            if rows_scoped
            else batch["bonus_logits"]
        )
        q = (
            batch["draft_probs"][r * per_row : (r + 1) * per_row]
            if q_split
            else batch["draft_probs"]
        )
        out, nxt = rs._random_rejection_sample_keyed_impl(
            batch["draft_token_ids"],
            t_logits,
            b_logits,
            batch["num_draft_tokens"],
            batch["segment_ids"],
            batch["group_indices"],
            batch["max_draft_tokens"],
            batch["req_temperatures"],
            batch["req_top_k"],
            batch["req_top_p"],
            batch["rng_counter"],
            None,
            False,
            row_split_rank=rank,
            row_split_tp=tp,
            rows_scoped=rows_scoped,
            draft_probs=q,
            draft_probs_split=q_split,
            block_mode=block_mode,
        )
        assert torch.equal(nxt, want_counter)
        return out

    outs = _emulate_tp_all_gather(run_rank, tp)
    for out in outs:
        assert torch.equal(out, want)


def test_keyed_block_verify_positive_controls():
    """Positive controls: wrong q block or disabling block_mode changes outputs,
    and incompatible flags fail fast."""
    batch = _make_batch(seed=7, reqs=4)
    block_out, _ = rs._random_rejection_sample_keyed_impl(
        batch["draft_token_ids"],
        batch["target_logits"],
        batch["bonus_logits"],
        batch["num_draft_tokens"],
        batch["segment_ids"],
        batch["group_indices"],
        batch["max_draft_tokens"],
        batch["req_temperatures"],
        batch["req_top_k"],
        batch["req_top_p"],
        batch["rng_counter"],
        None,
        False,
        draft_probs=batch["draft_probs"],
        block_mode=True,
    )
    rolled_q = torch.roll(batch["draft_probs"], K, dims=0)
    wrong_q_out, _ = rs._random_rejection_sample_keyed_impl(
        batch["draft_token_ids"],
        batch["target_logits"],
        batch["bonus_logits"],
        batch["num_draft_tokens"],
        batch["segment_ids"],
        batch["group_indices"],
        batch["max_draft_tokens"],
        batch["req_temperatures"],
        batch["req_top_k"],
        batch["req_top_p"],
        batch["rng_counter"],
        None,
        False,
        draft_probs=rolled_q,
        block_mode=True,
    )
    assert not torch.equal(block_out, wrong_q_out)

    # Mutually exclusive block_mode + synthetic_mode must fail fast.
    with pytest.raises(ValueError, match="mutually exclusive"):
        rs._random_rejection_sample_keyed_impl(
            batch["draft_token_ids"],
            batch["target_logits"],
            batch["bonus_logits"],
            batch["num_draft_tokens"],
            batch["segment_ids"],
            batch["group_indices"],
            batch["max_draft_tokens"],
            batch["req_temperatures"],
            batch["req_top_k"],
            batch["req_top_p"],
            batch["rng_counter"],
            torch.full((K,), 0.5),
            True,
            block_mode=True,
        )

    # draft_probs_split without row split must fail fast.
    with pytest.raises(ValueError, match="draft_probs_split"):
        rs._random_rejection_sample_keyed_impl(
            batch["draft_token_ids"],
            batch["target_logits"],
            batch["bonus_logits"],
            batch["num_draft_tokens"],
            batch["segment_ids"],
            batch["group_indices"],
            batch["max_draft_tokens"],
            batch["req_temperatures"],
            batch["req_top_k"],
            batch["req_top_p"],
            batch["rng_counter"],
            None,
            False,
            draft_probs=batch["draft_probs"],
            draft_probs_split=True,
            block_mode=True,
        )


def test_block_verify_nonzero_temp_improves_al_and_preserves_target():
    """At non-zero temperature (T=1.0), block verification accepts at least as
    many tokens as standard verification and matches the target distribution
    when Q != P."""
    g = torch.Generator().manual_seed(123)
    reqs, vocab, k = 4000, 16, 4
    rows = reqs * k
    # Shared target logits P and perturbed draft distribution Q.
    base_logits = torch.randn(1, vocab, generator=g).expand(rows, vocab).clone()
    q_logits = base_logits + 0.6 * torch.randn(1, vocab, generator=g)
    q = torch.softmax(q_logits, dim=-1)
    draft = torch.multinomial(q, 1, generator=g).view(-1).to(torch.int32)
    bonus = torch.multinomial(
        torch.softmax(base_logits[:reqs], dim=-1), 1, generator=g
    ).view(-1).to(torch.int32)
    common = dict(
        draft_token_ids=draft,
        target_logits=base_logits,
        num_draft_tokens=torch.full((reqs,), k, dtype=torch.int32),
        bonus_token_ids=bonus,
        segment_ids=torch.arange(reqs, dtype=torch.int64).repeat_interleave(k),
        group_indices=torch.arange(k, dtype=torch.int32).repeat(reqs),
        max_draft_tokens=k,
        temperatures=torch.ones(rows, 1, dtype=torch.float32),
        top_k=torch.zeros(rows, 1, dtype=torch.int32),
        top_p=torch.ones(rows, 1, dtype=torch.float32),
        accept_u=torch.rand(rows, generator=g),
        recover_u=torch.rand(rows, vocab, generator=g),
        draft_probs=q,
    )
    std_out = rs._random_rejection_sample_with_segment_impl(
        synthetic_conditional_rates=None, synthetic_mode=False, **common
    )
    blk_out = rs._block_rejection_sample_with_segment_impl(**common)
    std_al = float((std_out >= 0).sum(dim=-1).float().mean())
    blk_al = float((blk_out >= 0).sum(dim=-1).float().mean())
    assert blk_al > std_al

    # First emitted token must match target distribution P within Monte Carlo error.
    p_true = torch.softmax(base_logits[0], dim=-1)
    emp = torch.bincount(blk_out[:, 0].to(torch.int64), minlength=vocab).float() / reqs
    assert float((emp - p_true).abs().max()) < 0.03


def test_verify_draft_probs_uses_global_rows_when_target_logits_row_scoped():
    """Under row-scoped verify, `target_logits` holds only `global_rows // tp`
    rows; `_verify_draft_probs` must still pass `global_rows` to
    `take_draft_probs` and forward `split_tp = tp`."""
    seen: dict[str, object] = {}

    class FakeDSpark(DSparkProposer):
        def __init__(self):
            self.probabilistic = True
            self._vocab_parallel_markov = True

        def take_draft_probs(self, req_ids, draft_lengths, num_rows, split_tp=0):
            seen["args"] = (req_ids, draft_lengths, num_rows, split_tp)
            return torch.zeros((num_rows // split_tp, 64), dtype=torch.float32)

    runner = SimpleNamespace(
        drafter=FakeDSpark(),
        rejection_sampler=rs.RejectionSampler(),
        input_batch=SimpleNamespace(req_ids=["r0", "r1", "r2", "r3"]),
    )
    md = SimpleNamespace(
        draft_token_ids=torch.zeros(32, dtype=torch.int32),
        draft_lengths_cpu=[7, 7, 7, 7],
    )
    # Row-scoped target_logits has only 32 // 4 = 8 rows.
    scoped_logits = torch.zeros((8, 64), dtype=torch.bfloat16)
    rank = torch.tensor([0], dtype=torch.int32)
    q, q_split = TPUModelRunner._verify_draft_probs(
        runner, md, scoped_logits, 0, 4, row_split=(rank, 4)
    )
    assert q_split is True
    assert q is not None and tuple(q.shape) == (8, 64)
    assert seen["args"] == (["r0", "r1", "r2", "r3"], [7, 7, 7, 7], 32, 4)
