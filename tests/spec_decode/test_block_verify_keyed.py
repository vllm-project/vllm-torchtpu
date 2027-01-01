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

import contextlib
import functools
import threading
from types import SimpleNamespace
from unittest import mock

import pytest
import torch

from vllm_torchtpu.distributed import pallas_all_reduce
from vllm_torchtpu.layers.adapter.sample import rejection_sampler as rs
from vllm_torchtpu.runner import tpu_runner
from vllm_torchtpu.runner.tpu_runner import TPUModelRunner
from vllm_torchtpu.spec_decode import dspark
from vllm_torchtpu.spec_decode.dspark import DSparkProposer

K = 7
VOCAB = 128


def _make_batch(seed: int = 0, reqs: int = 4, vocab: int = VOCAB):
    g = torch.Generator().manual_seed(seed)
    rows = reqs * K
    target_logits = (torch.randn(rows, vocab, generator=g) * 2.5).to(torch.bfloat16)
    q_logits = target_logits.float() + 0.5 * torch.randn(rows, vocab, generator=g)
    q = torch.softmax(q_logits, dim=-1)
    draft = torch.multinomial(q, 1, generator=g).view(-1).to(torch.int32)
    # Include a placeholder slot to exercise early block cut.
    draft[K + 3] = -1
    bonus_logits = (torch.randn(reqs, vocab, generator=g) * 2.5).to(torch.bfloat16)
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
    """Run ``fn_per_rank(rank)`` concurrently across ``tp`` threads with a
    synchronized ``tp_all_gather`` matching SPMD collective semantics."""
    slots: dict[int, torch.Tensor] = {}
    barrier = threading.Barrier(tp)
    local = threading.local()
    outs: list[torch.Tensor | None] = [None] * tp
    errors: list[BaseException] = []

    def gather(x, dim=0):
        slots[local.rank] = x.clone()
        barrier.wait()
        out = torch.cat([slots[r] for r in range(tp)], dim=dim)
        barrier.wait()
        return out

    def run(r: int):
        local.rank = r
        try:
            outs[r] = fn_per_rank(r)
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)
            barrier.abort()

    with mock.patch.object(pallas_all_reduce, "tp_all_gather", gather):
        threads = [threading.Thread(target=run, args=(r,)) for r in range(tp)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
    if errors:
        raise errors[0]
    return [o for o in outs if o is not None]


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

    # Textbook block-verify rescue: at T=1, position 0 has p0/q0 = 0.5 (rejected
    # half the time under token-wise standard verify) while position 1 has
    # p1/q1 = 3.0 so joint ratio p0*p1/(q0*q1) = 1.5 >= 1.0 (accepted with
    # probability 1 under block verify).
    n_reqs, k_res, v_res = 32, 2, 4
    rows_res = n_reqs * k_res
    t_logits = torch.zeros((rows_res, v_res), dtype=torch.float32)
    q_res = torch.full((rows_res, v_res), 1.0 / v_res, dtype=torch.float32)
    # Uniform target p = [0.25, 0.25, 0.25, 0.25].
    # Pos 0: q(tok=0) = 0.5 -> p0/q0 = 0.5; Pos 1: q(tok=0) = 1/12 -> p1/q1 = 3.0.
    q_res[0::2] = torch.tensor([0.5, 1.0 / 6, 1.0 / 6, 1.0 / 6])
    q_res[1::2] = torch.tensor([1.0 / 12, 11.0 / 36, 11.0 / 36, 11.0 / 36])
    res_args = (
        torch.zeros(rows_res, dtype=torch.int32),
        t_logits,
        torch.zeros((n_reqs, v_res), dtype=torch.float32),
        torch.full((n_reqs,), k_res, dtype=torch.int32),
        torch.arange(n_reqs, dtype=torch.int64).repeat_interleave(k_res),
        torch.arange(k_res, dtype=torch.int32).repeat(n_reqs),
        k_res,
        torch.ones((n_reqs, 1), dtype=torch.float32),
        torch.zeros((n_reqs, 1), dtype=torch.int32),
        torch.ones((n_reqs, 1), dtype=torch.float32),
        torch.tensor(17, dtype=torch.int32),
        None,
        False,
    )
    blk_res, _ = rs._random_rejection_sample_keyed_impl(
        *res_args, draft_probs=q_res, block_mode=True
    )
    std_res, _ = rs._random_rejection_sample_keyed_impl(
        *res_args, draft_probs=q_res, block_mode=False
    )
    assert int((blk_res >= 0).sum()) > int((std_res >= 0).sum())
    assert not torch.equal(blk_res, std_res)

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

        def take_draft_probs(
            self,
            req_ids,
            draft_lengths,
            num_rows,
            split_tp=0,
            scheduled_spec_decode_tokens=None,
        ):
            seen["args"] = (
                req_ids,
                draft_lengths,
                num_rows,
                split_tp,
                scheduled_spec_decode_tokens,
            )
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
    sched = {"r0": [1] * 7}
    q, q_split = TPUModelRunner._verify_draft_probs(
        runner,
        md,
        scoped_logits,
        0,
        4,
        split_tp=4,
        scheduled_spec_decode_tokens=sched,
    )
    assert q_split is True
    assert q is not None and tuple(q.shape) == (8, 64)
    assert seen["args"] == (
        ["r0", "r1", "r2", "r3"],
        [7, 7, 7, 7],
        32,
        4,
        sched,
    )


def test_take_draft_probs_preserves_q_on_pd_placeholder_admission(monkeypatch):
    """P0-1 regression: a newly admitted PD decode request with ``[-1] * K``
    placeholder drafts must not drop ``q`` for the active requests in the same
    verify chunk; a missing request with real drafts still falls back to None."""
    k, vocab = 4, 16
    q_chunk = torch.randn(2, k, vocab).to(torch.bfloat16)
    stub = SimpleNamespace(
        probabilistic=True,
        _vocab_parallel_markov=False,
        _draft_q=[(q_chunk, 0, ["active"])],
    )
    orig_from_logits = getattr(
        dspark._draft_probs_from_logits,
        "_torchdynamo_orig_callable",
        dspark._draft_probs_from_logits,
    )
    monkeypatch.setattr(dspark, "_draft_probs_from_logits", orig_from_logits)

    sched_pd = {"active": [3, 4, 5, 6], "pd_new": [-1, -1, -1, -1]}
    q = DSparkProposer.take_draft_probs(
        stub,
        ["active", "pd_new"],
        [k, k],
        num_rows=16,
        scheduled_spec_decode_tokens=sched_pd,
    )
    assert q is not None and tuple(q.shape) == (16, vocab)
    expect_active = torch.softmax(q_chunk[0].float(), dim=-1)
    assert torch.allclose(q[:k], expect_active)

    # Positive control: missing request carrying real (>= 0) drafts returns None.
    sched_real_missing = {"active": [3, 4, 5, 6], "stale": [1, 2, 3, 4]}
    assert (
        DSparkProposer.take_draft_probs(
            stub,
            ["active", "stale"],
            [k, k],
            num_rows=16,
            scheduled_spec_decode_tokens=sched_real_missing,
        )
        is None
    )


@pytest.mark.parametrize("vp_q,split_tp", [(False, 0), (True, 0), (True, 2)])
def test_take_draft_probs_cold_start_placeholder_admission(
    monkeypatch, vp_q, split_tp
):
    """P0-1 cold-start regression: before the first proposal (`_draft_q == []`),
    a pure PD admission batch (`[-1] * K`) runs the warmed q gather/a2a on a
    zero dummy tensor sized to the smallest draft bucket so verify keeps its
    warmed `draft_probs` signature."""
    k, vocab, tp = 4, 16, 2
    width = vocab // tp
    seen: list[tuple[str, tuple[int, ...], tuple[int, ...]]] = []

    def fake_from_logits(q_all, index):
        seen.append(("full", tuple(q_all.shape), tuple(index.shape)))
        return torch.softmax(q_all.index_select(0, index).float(), dim=-1)

    def fake_a2a(q_shard, index, tp_arg, vocab_arg):
        seen.append(("a2a", tuple(q_shard.shape), tuple(index.shape)))
        return torch.full(
            (index.shape[0] // tp_arg, vocab_arg), 1.0 / vocab_arg, dtype=torch.float32
        )

    def fake_gathered(q_shard, index, vocab_arg):
        seen.append(("gathered", tuple(q_shard.shape), tuple(index.shape)))
        return torch.full(
            (index.shape[0], vocab_arg), 1.0 / vocab_arg, dtype=torch.float32
        )

    monkeypatch.setattr(dspark, "_draft_probs_from_logits", fake_from_logits)
    monkeypatch.setattr(dspark, "_draft_probs_rows_a2a", fake_a2a)
    monkeypatch.setattr(dspark, "_draft_probs_rows_gathered", fake_gathered)

    stub = SimpleNamespace(
        probabilistic=True,
        _vocab_parallel_markov=vp_q,
        _keep_q=vp_q,
        _draft_q=[],
        _dummy_q_logits=None,
        block_size=k,
        sample_from_anchor=True,
        runner=SimpleNamespace(device="cpu"),
        draft_model=SimpleNamespace(
            lm_head=SimpleNamespace(
                org_vocab_size=vocab, num_embeddings_per_partition=width
            )
        ),
        _get_padded_len=lambda n: 8,  # 8 // 4 * 4 = 8 q_rows
    )
    stub._dummy_placeholder_q_logits = functools.partial(
        DSparkProposer._dummy_placeholder_q_logits, stub
    )

    q = DSparkProposer.take_draft_probs(
        stub,
        ["pd0", "pd1"],
        [k, k],
        num_rows=16,
        split_tp=split_tp,
        scheduled_spec_decode_tokens={"pd0": [-1] * k, "pd1": [-1] * k},
    )
    expected_rows = 16 // split_tp if (vp_q and split_tp > 0) else 16
    assert q is not None and tuple(q.shape) == (expected_rows, vocab)
    expect_mode = (
        "full" if not vp_q else ("a2a" if split_tp > 0 else "gathered")
    )
    expect_cols = width if vp_q else vocab
    assert seen == [(expect_mode, (8, expect_cols), (16,))]

    # Positive controls: real drafts or missing schedule still return None.
    assert (
        DSparkProposer.take_draft_probs(
            stub,
            ["pd0"],
            [k],
            num_rows=16,
            split_tp=split_tp,
            scheduled_spec_decode_tokens={"pd0": [1, 2, 3, 4]},
        )
        is None
    )
    assert (
        DSparkProposer.take_draft_probs(
            stub,
            ["pd0"],
            [k],
            num_rows=16,
            split_tp=split_tp,
            scheduled_spec_decode_tokens=None,
        )
        is None
    )


def test_keyed_verify_vp_q_without_keyed_row_split_does_not_crash(monkeypatch):
    """P0-2 regression: VP_Q=1 + SPEC_VERIFY_ROW_SPLIT=1 + KEYED_RNG=1 +
    KEYED_ROW_SPLIT=0 must pass `split_tp=0` to `_verify_draft_probs` so
    `random_rejection_sample_keyed` receives full (unsplit) `q` instead of
    crashing with `draft_probs_split needs the verify rows split`."""
    monkeypatch.setenv("TPU_SAMPLER_KEYED_RNG", "1")
    monkeypatch.setenv("TPU_SAMPLER_KEYED_ROW_SPLIT", "0")
    rows, reqs, vocab, k = 16, 4, 32, 4
    seen_split_tp: list[int] = []
    seen_call: dict[str, object] = {}

    class FakeDSpark(DSparkProposer):
        def __init__(self):
            self.probabilistic = True
            self._vocab_parallel_markov = True

        def take_draft_probs(
            self,
            req_ids,
            draft_lengths,
            num_rows,
            split_tp=0,
            scheduled_spec_decode_tokens=None,
        ):
            seen_split_tp.append(split_tp)
            out_rows = num_rows // split_tp if split_tp > 0 else num_rows
            return torch.full((out_rows, vocab), 1.0 / vocab, dtype=torch.float32)

    spec_cfg = SimpleNamespace(
        num_speculative_tokens=k,
        rejection_sample_method="block",
        synthetic_acceptance_rates=None,
    )
    sampler = rs.RejectionSampler(spec_cfg, torch.device("cpu"))
    # Simulate TPU_SPEC_VERIFY_ROW_SPLIT=1 active on the sampler (tp=2).
    sampler.verify_row_split = (torch.tensor([0], dtype=torch.int32), 2)

    def record_keyed(*args, **kwargs):
        seen_call["kwargs"] = kwargs
        # Execute real shape & split validation!
        return rs._random_rejection_sample_keyed_impl(*args, **kwargs)

    monkeypatch.setattr(tpu_runner, "random_rejection_sample_keyed", record_keyed)
    runner = SimpleNamespace(
        drafter=FakeDSpark(),
        rejection_sampler=sampler,
        speculative_config=spec_cfg,
        input_batch=SimpleNamespace(req_ids=[f"r{i}" for i in range(reqs)]),
        _log_spec_glue_once=lambda *a: None,
        _padded_sampling_params=lambda s, e, n, dt, dev: (
            torch.ones((n, 1), dtype=dt),
            torch.zeros((n, 1), dtype=torch.int32),
            torch.ones((n, 1), dtype=torch.float32),
        ),
        _sampler_topk_candidates=lambda *a: 0,
        _sampler_applies_topk_topp=lambda: True,
        _sampler_applies_top_k=lambda: True,
        _note_sampler_variant=lambda *a: None,
        _get_synthetic_rng_counter=lambda: torch.tensor(1, dtype=torch.int32),
    )
    for name in (
        "_verify_draft_probs",
        "_keyed_row_split_args",
        "_sample_real_verify_keyed",
    ):
        setattr(runner, name, getattr(TPUModelRunner, name).__get__(runner))

    md = SimpleNamespace(
        draft_token_ids=torch.zeros(rows, dtype=torch.int32),
        draft_lengths=torch.full((reqs,), k, dtype=torch.int32),
        draft_lengths_cpu=[k] * reqs,
        segment_ids=torch.arange(reqs, dtype=torch.int64).repeat_interleave(k),
        group_indices=torch.arange(k, dtype=torch.int32).repeat(reqs),
    )
    out = runner._sample_real_verify_keyed(
        torch.zeros((reqs, vocab), dtype=torch.bfloat16),
        torch.zeros((rows, vocab), dtype=torch.bfloat16),
        md,
        None,
        0,
        reqs,
        scheduled_spec_decode_tokens={f"r{i}": [0] * k for i in range(reqs)},
    )
    assert seen_split_tp == [0]
    assert "draft_probs_split" not in seen_call["kwargs"]
    assert tuple(seen_call["kwargs"]["draft_probs"].shape) == (rows, vocab)
    assert tuple(out.shape) == (reqs, k + 1)


@pytest.mark.parametrize("has_row_split", [False, True])
@pytest.mark.parametrize("keyed_row_split", ["0", "1"])
def test_precompile_draft_probs_runs_outside_rotated_sweep_in_rank_order(
    monkeypatch, has_row_split, keyed_row_split
):
    """P1-1 regression: under TPU_PARALLEL_PRECOMPILE=1, `precompile_draft_probs`
    (which runs TP collectives under VP_Q=1) must NEVER run inside the rotated
    sweep; every TP rank must execute it after the sweep in identical order,
    using the real `RejectionSampler.row_split_for` contract."""
    monkeypatch.setenv("TPU_PARALLEL_PRECOMPILE", "1")
    monkeypatch.setenv("TPU_SAMPLER_KEYED_RNG", "1")
    monkeypatch.setenv("TPU_SAMPLER_KEYED_ROW_SPLIT", keyed_row_split)
    monkeypatch.setenv("TPU_SPEC_VERIFY_ROW_SPLIT_MIN_ROWS", "32")
    monkeypatch.delenv("TPU_SPEC_PRECOMPILE_SAMPLER_VARIANTS", raising=False)
    monkeypatch.setattr(tpu_runner, "synchronize_tensors", lambda out: None)

    per_rank_events: list[list[tuple]] = []
    per_rank_q_orders: list[list[tuple]] = []

    def _run_rank(rank: int):
        monkeypatch.setenv("LOCAL_RANK", str(rank))
        events: list[tuple] = []
        q_calls: list[tuple] = []

        class FakeDSpark(DSparkProposer):
            def __init__(self):
                self.probabilistic = True
                self._vocab_parallel_markov = True
                self._keep_q = True

            def precompile_draft_probs(
                self, num_rows, min_reqs, max_reqs, split_tp=0
            ):
                entry = (num_rows, min_reqs, max_reqs, split_tp)
                events.append(("q", entry))
                q_calls.append(entry)
                return 1

        class FakeSampler:
            synthetic_mode = False

            def __init__(self):
                self.verify_row_split = (
                    (torch.tensor([rank], dtype=torch.int32), 4)
                    if has_row_split
                    else None
                )

            def __call__(self, *, draft_token_ids, num_draft_tokens, **kw):
                events.append(
                    ("sweep", draft_token_ids.shape[0], num_draft_tokens.shape[0])
                )
                return draft_token_ids

            row_split_for = rs.RejectionSampler.row_split_for

        runner = SimpleNamespace(
            _is_async_drafter=True,
            speculative_config=SimpleNamespace(num_speculative_tokens=3),
            rejection_sampler=FakeSampler(),
            num_tokens_paddings=[32, 64, 128, 256],
            num_reqs_paddings=[8, 16, 32, 64],
            max_num_reqs=64,
            vocab_size=64,
            _hidden_states_dtype=torch.float32,
            device="cpu",
            spec_bonus_and_target_logits=lambda x, b, t: (b, x),
            spec_gather_bonus_and_target_logits=lambda x, b, t: (b, x),
            _precompile_timed=lambda name: contextlib.nullcontext(),
            _greedy_head_owner=None,
            _topk_candidate_blocks=lambda: 0,
            _verify_row_scoped_armed=lambda: False,
            _precompile_verify_row_scoped=lambda *a: False,
            _precompile_real_verify_keyed=lambda *a: None,
            _precompile_synthetic_verify_heads=lambda pairs: None,
            drafter=FakeDSpark(),
        )
        for name in (
            "_spec_verify_bucket_reachable",
            "_precompile_draft_probs",
        ):
            setattr(runner, name, getattr(TPUModelRunner, name).__get__(runner))

        TPUModelRunner._precompile_rejection_sampler(runner)  # type: ignore[arg-type]
        # Every sweep call must precede every q-precompile call.
        kinds = [e[0] for e in events]
        first_q = kinds.index("q")
        assert all(k == "sweep" for k in kinds[:first_q])
        assert all(k == "q" for k in kinds[first_q:])
        return [e for e in events if e[0] == "sweep"], q_calls

    for rank in range(4):
        sweep_ev, q_calls = _run_rank(rank)
        per_rank_events.append(sweep_ev)
        per_rank_q_orders.append(q_calls)

    # Without row split, ranks rotate the sweep yet warm q in identical order.
    # With row split, neither rotates and keyed_row_split selects split_tp.
    if has_row_split:
        assert per_rank_events[0] == per_rank_events[1]
    else:
        assert per_rank_events[0] != per_rank_events[1]
    for r in range(1, 4):
        assert per_rank_q_orders[r] == per_rank_q_orders[0]
    expected_split_tp = 4 if (has_row_split and keyed_row_split == "1") else 0
    assert all(call[3] == expected_split_tp for call in per_rank_q_orders[0])
    assert all(call[1] == 1 and call[2] == 64 for call in per_rank_q_orders[0])


def test_precompile_draft_probs_covers_multi_chunk_shrink_with_pd_admission(
    monkeypatch,
):
    """Multi-chunk draft regression (single-cap and dual-cap `most_model_len`):
    1) Single-cap (cap=8, max_reqs=16): 8 + 8 -> 64 q rows, shrink to 2 reqs.
    2) Dual-cap (cap_max=8, cap_most=16, max_reqs=16): both 8 decode + 1 long
       prefill (8 + 1 -> 32 + 8 = 40 q rows) and 11 plain decode (56 q rows)
       followed by shrink to 1 active + 1 PD admission (`num_rows=16`) hit
       warmed shapes."""
    k, vocab = 4, 16
    buckets = (8, 16, 32, 56, 64, 128)
    warmed_shapes: set[tuple[int, int]] = set()
    served_shapes: list[tuple[int, int]] = []
    recording_phase = {"warm": True}

    def record_from_logits(q_all, index):
        shape = (q_all.shape[0], index.shape[0])
        if recording_phase["warm"]:
            warmed_shapes.add(shape)
        else:
            served_shapes.append(shape)
        return torch.softmax(q_all.index_select(0, index).float(), dim=-1)

    monkeypatch.setattr(dspark, "_draft_probs_from_logits", record_from_logits)
    monkeypatch.setattr(dspark, "synchronize_tensors", lambda x: None)

    def _make_stub(cap_max: int, cap_most: int):
        s = SimpleNamespace(
            probabilistic=True,
            _vocab_parallel_markov=False,
            _warmed_q_shapes=set(),
            block_size=k,
            sample_from_anchor=True,
            runner=SimpleNamespace(device="cpu", num_reqs_max_model_len=cap_max),
            draft_model=SimpleNamespace(lm_head=SimpleNamespace(org_vocab_size=vocab)),
            _max_chunk_reqs=lambda: cap_most,
            _get_padded_len=lambda n: next(b for b in buckets if b >= n),
        )
        s._chunk_req_caps = functools.partial(DSparkProposer._chunk_req_caps, s)
        return s

    # Case 1: single-cap 8 + 8 -> 64 q rows, then verify num_rows=16.
    stub_single = _make_stub(cap_max=8, cap_most=8)
    DSparkProposer.precompile_draft_probs(
        stub_single, num_rows=16, min_reqs=1, max_reqs=16
    )
    assert (64, 16) in warmed_shapes
    q_c0 = torch.randn(8, k, vocab).to(torch.bfloat16)
    q_c1 = torch.randn(8, k, vocab).to(torch.bfloat16)
    stub_single._draft_q = [
        (q_c0, 0, [f"r{i}" for i in range(8)]),
        (q_c1, 8, [f"r{i}" for i in range(8, 16)]),
    ]
    recording_phase["warm"] = False
    q = DSparkProposer.take_draft_probs(
        stub_single,
        ["r9", "pd_new"],
        [k, k],
        num_rows=16,
        scheduled_spec_decode_tokens={"r9": [1, 2, 3, 4], "pd_new": [-1] * k},
    )
    assert q is not None and tuple(q.shape) == (16, vocab)
    assert served_shapes[-1] == (64, 16) and served_shapes[-1] in warmed_shapes
    assert torch.allclose(q[:k], torch.softmax(q_c1[1].float(), dim=-1))

    # Case 2: dual-cap (cap_max=8, cap_most=16) covers BOTH 8+1 (40, 16) and
    # 11 plain decode (56, 16).
    warmed_shapes.clear()
    served_shapes.clear()
    recording_phase["warm"] = True
    stub_dual = _make_stub(cap_max=8, cap_most=16)
    DSparkProposer.precompile_draft_probs(
        stub_dual, num_rows=16, min_reqs=1, max_reqs=16
    )
    assert (40, 16) in warmed_shapes and (56, 16) in warmed_shapes
    recording_phase["warm"] = False
    # Prev step: 8 decode + 1 long prefill -> 2 chunks (32 + 8 = 40 q rows).
    q_tail = torch.randn(2, k, vocab).to(torch.bfloat16)
    stub_dual._draft_q = [
        (q_c0, 0, [f"r{i}" for i in range(8)]),
        (q_tail, 8, ["long_prefill"]),
    ]
    q_dual_split = DSparkProposer.take_draft_probs(
        stub_dual,
        ["long_prefill", "pd_new"],
        [k, k],
        num_rows=16,
        scheduled_spec_decode_tokens={
            "long_prefill": [2, 3, 4, 5],
            "pd_new": [-1] * k,
        },
    )
    assert q_dual_split is not None and served_shapes[-1] == (40, 16)
    assert served_shapes[-1] in warmed_shapes
    # Prev step: 11 plain decode -> 1 chunk padded to 56 q rows.
    q_11 = torch.randn(14, k, vocab).to(torch.bfloat16)
    stub_dual._draft_q = [(q_11, 0, [f"d{i}" for i in range(11)])]
    q_dual_plain = DSparkProposer.take_draft_probs(
        stub_dual,
        ["d3", "pd_new"],
        [k, k],
        num_rows=16,
        scheduled_spec_decode_tokens={"d3": [5, 6, 7, 8], "pd_new": [-1] * k},
    )
    assert q_dual_plain is not None and served_shapes[-1] == (56, 16)
    assert served_shapes[-1] in warmed_shapes


def test_keyed_verify_all_k_accepted_rows_scoped_matches_unsplit():
    """When every draft is accepted (`K` of `K`), `rows_scoped=True` must emit
    the exact same bonus token from the rank-scoped bonus logits as unsplit."""
    reqs, k, vocab, tp = 4, 4, 32, 2
    rows = reqs * k
    g = torch.Generator().manual_seed(99)
    draft = torch.randint(0, vocab, (rows,), dtype=torch.int32, generator=g)
    # Strongly peak target_logits at each drafted token so all K are accepted.
    target_logits = torch.full((rows, vocab), -10.0, dtype=torch.bfloat16)
    target_logits[torch.arange(rows), draft.long()] = 10.0
    q = torch.full((rows, vocab), 1.0 / vocab, dtype=torch.float32)
    bonus_logits = (torch.randn(reqs, vocab, generator=g) * 2.0).to(torch.bfloat16)
    args = (
        draft,
        torch.full((reqs,), k, dtype=torch.int32),
        torch.arange(reqs, dtype=torch.int64).repeat_interleave(k),
        torch.arange(k, dtype=torch.int32).repeat(reqs),
        k,
        torch.ones((reqs, 1), dtype=torch.bfloat16),
        torch.zeros((reqs, 1), dtype=torch.int32),
        torch.full((reqs, 1), 0.95, dtype=torch.float32),
        torch.tensor(55, dtype=torch.int32),
        None,
        False,
    )
    want, _ = rs._random_rejection_sample_keyed_impl(
        args[0],
        target_logits,
        bonus_logits,
        *args[1:],
        draft_probs=q,
        block_mode=True,
    )
    # Confirm every request accepted all K drafts and emitted a bonus token.
    assert bool((want >= 0).all())
    assert torch.equal(want[:, :k], draft.view(reqs, k))

    per_row, per_req = rows // tp, reqs // tp

    def run_rank(r: int):
        out, _ = rs._random_rejection_sample_keyed_impl(
            args[0],
            target_logits[r * per_row : (r + 1) * per_row],
            bonus_logits[r * per_req : (r + 1) * per_req],
            *args[1:],
            row_split_rank=torch.tensor([r], dtype=torch.int32),
            row_split_tp=tp,
            rows_scoped=True,
            draft_probs=q[r * per_row : (r + 1) * per_row],
            draft_probs_split=True,
            block_mode=True,
        )
        return out

    for out in _emulate_tp_all_gather(run_rank, tp):
        assert torch.equal(out, want)


def test_dspark_block_input_embeds_runs_in_draft_scope():
    """Draft embedding lookup must run inside `pallas_all_reduce` draft scope
    so its all-reduce stays bf16 at any `max_num_seqs`."""
    observed_scope: list[bool] = []

    def fake_embed(ids):
        observed_scope.append(pallas_all_reduce._DRAFT_SCOPE)
        return torch.zeros((ids.shape[0], 4), dtype=torch.bfloat16)

    stub = SimpleNamespace(
        mask_token_id=9,
        draft_model=SimpleNamespace(
            model=SimpleNamespace(embed_input_ids=fake_embed)
        ),
    )
    assert pallas_all_reduce._DRAFT_SCOPE is False
    out = DSparkProposer._block_input_embeds(
        stub, torch.arange(10, dtype=torch.int32), block_size=4
    )
    assert tuple(out.shape) == (10, 4)
    assert observed_scope == [True]
    assert pallas_all_reduce._DRAFT_SCOPE is False
