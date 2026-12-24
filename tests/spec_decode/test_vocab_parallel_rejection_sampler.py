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
"""CPU unit tests for vocab-parallel speculative verification & midpoint buckets."""

import math
import threading
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from vllm.model_executor.layers import logits_processor as lp_module
from vllm.model_executor.layers.logits_processor import LogitsProcessor

from vllm_torchtpu.layers.adapter.sample import (
    distributed_sampling as distributed_sampling_ops,
)
from vllm_torchtpu.layers.adapter.sample.rejection_sampler import (
    PLACEHOLDER_TOKEN_ID,
    RejectionSampler,
)
from vllm_torchtpu.layers.adapter.sample.top_k_top_p import apply_top_k_top_p
from vllm_torchtpu.platforms import tpu_platform

Mode = distributed_sampling_ops.DistributedSamplingMode


class _HeadShard(torch.nn.Module):
    def __init__(
        self,
        weight: torch.Tensor,
        start: int,
        tp_size: int,
        num_pad: int,
    ) -> None:
        super().__init__()
        self.num_embeddings_per_partition = weight.shape[0]
        self.tp_size = tp_size
        self.weight = weight
        self.bias = None
        self.shard_indices = SimpleNamespace(
            org_vocab_start_index=start,
            num_org_vocab_padding=num_pad,
            num_added_elements=0,
        )
        self.register_buffer(
            "org_vocab_start_index", torch.tensor(start), persistent=False
        )
        self.register_buffer(
            "num_org_vocab_padding", torch.tensor(num_pad), persistent=False
        )
        self.quant_method = SimpleNamespace(
            apply=lambda layer, x, bias=None: x @ layer.weight.T
        )


class _Owner(torch.nn.Module):
    def __init__(
        self,
        head: torch.nn.Module,
        vocab_size: int,
        *,
        scale: float = 1.0,
        soft_cap: float | None = None,
    ) -> None:
        super().__init__()
        self.lm_head = head
        with patch.object(
            lp_module,
            "get_current_vllm_config",
            return_value=SimpleNamespace(model_config=None),
        ):
            self.logits_processor = LogitsProcessor(
                vocab_size, scale=scale, soft_cap=soft_cap
            )


def _make_owners(
    weight: torch.Tensor,
    tp_size: int,
    *,
    min_shard_rows: int = 128,
    scale: float = 1.0,
    soft_cap: float | None = None,
) -> list[_Owner]:
    vocab, hidden = weight.shape
    per_rank = max(math.ceil(vocab / tp_size), min_shard_rows)
    pad_rows = torch.full(
        (per_rank * tp_size - vocab, hidden), 1e4, dtype=weight.dtype
    )
    padded = torch.cat([weight, pad_rows])
    owners = []
    for rank in range(tp_size):
        start = rank * per_rank
        num_pad = max(0, start + per_rank - vocab) if start < vocab else per_rank
        head = _HeadShard(padded[start : start + per_rank], start, tp_size, num_pad)
        owners.append(_Owner(head, vocab, scale=scale, soft_cap=soft_cap))
    return owners


def _run_across_ranks(fn_per_rank, tp_size: int, monkeypatch):
    tls = threading.local()
    barrier = threading.Barrier(tp_size)
    slots: list[torch.Tensor | None] = [None] * tp_size
    outputs: list[torch.Tensor | None] = [None] * tp_size
    errors: list[BaseException] = []

    def lockstep_gather(tensor: torch.Tensor, dim: int = -1) -> torch.Tensor:
        slots[tls.rank] = tensor
        barrier.wait()
        gathered = torch.cat([t for t in slots if t is not None], dim=dim)
        barrier.wait()
        return gathered

    monkeypatch.setattr(
        distributed_sampling_ops, "tensor_model_parallel_all_gather", lockstep_gather
    )

    def worker(rank: int) -> None:
        tls.rank = rank
        try:
            outputs[rank] = fn_per_rank(rank)
        except BaseException as exc:
            errors.append(exc)
            barrier.abort()

    threads = [threading.Thread(target=worker, args=(r,)) for r in range(tp_size)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    if errors:
        raise errors[0]
    return [out for out in outputs if out is not None]


def _full_logits(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    *,
    scale: float = 1.0,
    soft_cap: float | None = None,
) -> torch.Tensor:
    logits = hidden @ weight.T
    if soft_cap is not None:
        logits = torch.tanh(logits / soft_cap) * soft_cap
    return logits * scale


def test_safe_logsumexp_handles_all_neg_inf():
    x = torch.tensor(
        [
            [float("-inf"), float("-inf"), float("-inf")],
            [1.0, float("-inf"), 2.0],
        ],
        dtype=torch.float32,
    )
    out = distributed_sampling_ops._safe_logsumexp(x, dim=-1)
    assert out[0].item() == float("-inf")
    assert not torch.isnan(out).any()
    expected = torch.logsumexp(torch.tensor([1.0, 2.0]), dim=-1)
    assert torch.allclose(out[1], expected, atol=1e-6)


@pytest.mark.parametrize("tp_size", [2, 4, 8, 32])
@pytest.mark.parametrize("mode", [Mode.PURE_TEMP, Mode.TOPK_TOPP])
def test_verify_greedy_and_accept_decision_parity(monkeypatch, tp_size, mode):
    """Exact greedy tie-breaking and accept/reject parity against full-logits sampler."""
    gen = torch.Generator().manual_seed(77 + tp_size)
    vocab = 512 if tp_size <= 8 else 4096
    hidden = 16
    batch_size = 4
    k = 3
    total_tokens = batch_size * (k + 1)

    weight = (torch.randn(vocab, hidden, generator=gen) * 0.4).to(torch.float32)
    # Force an exact cross-shard tie on row 0: lowest token ID (5) must win.
    weight[:, 0] = 0.0
    weight[5, 0] = 6.0
    weight[vocab - 3, 0] = 6.0

    owners = _make_owners(
        weight, tp_size, min_shard_rows=64 if tp_size == 32 else 128, scale=0.9
    )
    shard_vocab = owners[0].lm_head.num_embeddings_per_partition

    h = torch.randn(total_tokens, hidden, generator=gen, dtype=torch.float32)
    h[0] = 0.0
    h[0, 0] = 1.0  # greedy row with cross-shard tie

    full_logits = _full_logits(h, weight, scale=0.9)
    bonus_idx = torch.tensor([3, 7, 11, 15], dtype=torch.int32)
    target_idx = torch.arange(total_tokens, dtype=torch.int32)
    draft_lengths = torch.tensor([3, 3, 2, 0], dtype=torch.int32)
    segment_ids = torch.tensor(
        [0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3], dtype=torch.int64
    )
    group_indices = torch.tensor(
        [0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3], dtype=torch.int32
    )
    # Row 0: draft[0]=5 matches greedy tie winner, draft[1]=0 mismatches.
    # Row 1: non-greedy, mix of high-prob and low-prob drafts.
    # Row 2: includes invalid -1 draft slot.
    # Row 3: 0 draft tokens -> takes bonus token immediately.
    argmax_ids = torch.argmax(full_logits, dim=-1).to(torch.int32)
    draft_token_ids = argmax_ids.clone()
    draft_token_ids[0] = 5
    draft_token_ids[1] = 0
    draft_token_ids[10] = -1

    bonus_temps = torch.tensor([[0.0], [1.0], [0.8], [0.0]], dtype=torch.float32)
    bonus_top_k = torch.tensor([[0], [32], [16], [0]], dtype=torch.int32)
    bonus_top_p = torch.tensor([[1.0], [0.9], [0.95], [1.0]], dtype=torch.float32)
    accept_u = torch.rand(total_tokens, generator=gen, dtype=torch.float32)

    u_width = distributed_sampling_ops.rng_width(mode, tp_size, shard_vocab)
    bonus_u = torch.rand((batch_size, u_width), generator=gen, dtype=torch.float32)
    recover_u = torch.rand((total_tokens, u_width), generator=gen, dtype=torch.float32)

    if mode is Mode.PURE_TEMP:
        outs = _run_across_ranks(
            lambda r: distributed_sampling_ops.verify_and_sample_pure_temp(
                owners[r],
                h,
                bonus_idx,
                target_idx,
                draft_token_ids,
                draft_lengths,
                segment_ids,
                group_indices,
                k,
                bonus_temps,
                accept_u,
                bonus_u,
                recover_u,
            ),
            tp_size,
            monkeypatch,
        )
    else:
        outs = _run_across_ranks(
            lambda r: distributed_sampling_ops.verify_and_sample_topk_topp(
                owners[r],
                h,
                bonus_idx,
                target_idx,
                draft_token_ids,
                draft_lengths,
                segment_ids,
                group_indices,
                k,
                bonus_temps,
                bonus_top_k,
                bonus_top_p,
                accept_u,
                bonus_u,
                recover_u,
            ),
            tp_size,
            monkeypatch,
        )

    # All TP ranks must agree identically.
    for r in range(1, tp_size):
        assert torch.equal(outs[0], outs[r])
    out = outs[0]
    assert out.shape == (batch_size, k + 1)
    assert out.dtype == torch.int32

    # Compare against replicated RejectionSampler with same accept_u (eager on CPU).
    from vllm_torchtpu.layers.adapter.sample import rejection_sampler as rs_mod

    monkeypatch.setattr(
        rs_mod,
        "_random_rejection_sample_with_segment",
        rs_mod._random_rejection_sample_with_segment.__wrapped__,
    )
    ref_sampler = RejectionSampler()
    ref_bonus = torch.argmax(full_logits[bonus_idx], dim=-1).to(torch.int32)
    ref_target_temps = bonus_temps[segment_ids]
    ref_top_k = (
        torch.zeros((total_tokens, 1), dtype=torch.int32)
        if mode is Mode.PURE_TEMP
        else bonus_top_k[segment_ids]
    )
    ref_top_p = (
        torch.ones((total_tokens, 1), dtype=torch.float32)
        if mode is Mode.PURE_TEMP
        else bonus_top_p[segment_ids]
    )
    ref_out = ref_sampler(
        draft_token_ids=draft_token_ids,
        num_draft_tokens=draft_lengths,
        target_logits=full_logits[target_idx],
        bonus_token_ids=ref_bonus,
        segment_ids=segment_ids,
        group_indices=group_indices,
        max_draft_tokens=k,
        temperatures=ref_target_temps,
        top_k=ref_top_k,
        top_p=ref_top_p,
        accept_u=accept_u,
        recover_u=torch.rand((total_tokens, vocab), generator=gen, dtype=torch.float32),
        do_sampling=True,
        apply_topk_topp=(mode is Mode.TOPK_TOPP),
    )

    # Row 0 (greedy): exact match on all positions, including tie winner 5.
    assert torch.equal(out[0], ref_out[0])
    assert int(out[0, 0].item()) == 5
    # Row 3 (0 draft tokens, greedy): exact bonus token match.
    assert torch.equal(out[3], ref_out[3])
    # All rows: exact same number of non-placeholder tokens (same first-rejection index!).
    out_valid = out != PLACEHOLDER_TOKEN_ID
    ref_valid = ref_out != PLACEHOLDER_TOKEN_ID
    assert torch.equal(out_valid, ref_valid)
    # Every sampled token must be in [0, vocab) or PLACEHOLDER_TOKEN_ID.
    assert bool(((out == PLACEHOLDER_TOKEN_ID) | ((out >= 0) & (out < vocab))).all())


@pytest.mark.parametrize(
    "tp_size, mode, top_k_val, top_p_val, max_tvd",
    [
        (4, Mode.PURE_TEMP, 0, 1.0, 0.060),
        (4, Mode.TOPK_TOPP, 32, 0.90, 0.025),
    ],
)
def test_verify_recovery_and_bonus_distribution_parity(
    monkeypatch, tp_size, mode, top_k_val, top_p_val, max_tvd
):
    """Empirical bonus and residual recovery distributions match full-vocab exact."""
    gen = torch.Generator().manual_seed(321 + tp_size)
    vocab, hidden = 1024, 16
    weight = torch.randn(vocab, hidden, generator=gen, dtype=torch.float32) * 1.3
    h_single = torch.randn(1, hidden, generator=gen, dtype=torch.float32)
    raw_logits = _full_logits(h_single, weight, scale=0.85, soft_cap=30.0)
    if mode is Mode.TOPK_TOPP:
        masked = apply_top_k_top_p(
            raw_logits.clone(),
            torch.tensor([[top_k_val]], dtype=torch.int32),
            torch.tensor([[top_p_val]], dtype=torch.float32),
        )
        p_target = masked.softmax(dim=-1).squeeze(0)
    else:
        p_target = raw_logits.softmax(dim=-1).squeeze(0)

    # Draft the top-1 token so residual recovery clearly zeroes it out and renormalizes.
    draft_tok = int(torch.argmax(p_target).item())
    p_residual = p_target.clone()
    p_residual[draft_tok] = 0.0
    p_residual = p_residual / p_residual.sum()

    owners = _make_owners(weight, tp_size, min_shard_rows=128, scale=0.85, soft_cap=30.0)
    shard_vocab = owners[0].lm_head.num_embeddings_per_partition
    u_width = distributed_sampling_ops.rng_width(mode, tp_size, shard_vocab)

    batch = 256
    n_draws = 16384
    h_rep = h_single.expand(batch, hidden).contiguous()
    bonus_idx = torch.arange(batch, dtype=torch.int32)
    target_idx = torch.arange(batch, dtype=torch.int32)
    draft_ids = torch.full((batch,), draft_tok, dtype=torch.int32)
    segment_ids = torch.arange(batch, dtype=torch.int64)
    group_indices = torch.zeros(batch, dtype=torch.int32)
    temps = torch.ones((batch, 1), dtype=torch.float32)
    top_k_t = torch.full((batch, 1), top_k_val, dtype=torch.int32)
    top_p_t = torch.full((batch, 1), top_p_val, dtype=torch.float32)

    rec_counts = torch.zeros(vocab, dtype=torch.float32)
    bonus_counts = torch.zeros(vocab, dtype=torch.float32)

    # Force rejection (accept_u = 1.0) to measure residual recovery distribution,
    # and draft_lengths = 0 to measure bonus distribution.
    ones_len = torch.ones(batch, dtype=torch.int32)
    zeros_len = torch.zeros(batch, dtype=torch.int32)
    force_reject_u = torch.ones(batch, dtype=torch.float32)

    for _ in range(n_draws // batch):
        bu = torch.rand((batch, u_width), generator=gen, dtype=torch.float32)
        ru = torch.rand((batch, u_width), generator=gen, dtype=torch.float32)
        if mode is Mode.PURE_TEMP:
            rec_outs = _run_across_ranks(
                lambda r, b=bu, rec=ru: distributed_sampling_ops.verify_and_sample_pure_temp(
                    owners[r],
                    h_rep,
                    bonus_idx,
                    target_idx,
                    draft_ids,
                    ones_len,
                    segment_ids,
                    group_indices,
                    1,
                    temps,
                    force_reject_u,
                    b,
                    rec,
                ),
                tp_size,
                monkeypatch,
            )
            bon_outs = _run_across_ranks(
                lambda r, b=bu, rec=ru: distributed_sampling_ops.verify_and_sample_pure_temp(
                    owners[r],
                    h_rep,
                    bonus_idx,
                    target_idx,
                    draft_ids,
                    zeros_len,
                    segment_ids,
                    group_indices,
                    1,
                    temps,
                    force_reject_u,
                    b,
                    rec,
                ),
                tp_size,
                monkeypatch,
            )
        else:
            rec_outs = _run_across_ranks(
                lambda r, b=bu, rec=ru: distributed_sampling_ops.verify_and_sample_topk_topp(
                    owners[r],
                    h_rep,
                    bonus_idx,
                    target_idx,
                    draft_ids,
                    ones_len,
                    segment_ids,
                    group_indices,
                    1,
                    temps,
                    top_k_t,
                    top_p_t,
                    force_reject_u,
                    b,
                    rec,
                ),
                tp_size,
                monkeypatch,
            )
            bon_outs = _run_across_ranks(
                lambda r, b=bu, rec=ru: distributed_sampling_ops.verify_and_sample_topk_topp(
                    owners[r],
                    h_rep,
                    bonus_idx,
                    target_idx,
                    draft_ids,
                    zeros_len,
                    segment_ids,
                    group_indices,
                    1,
                    temps,
                    top_k_t,
                    top_p_t,
                    force_reject_u,
                    b,
                    rec,
                ),
                tp_size,
                monkeypatch,
            )
        rec_counts.scatter_add_(0, rec_outs[0][:, 0].long(), torch.ones(batch))
        bonus_counts.scatter_add_(0, bon_outs[0][:, 0].long(), torch.ones(batch))

    assert rec_counts[draft_tok].item() == 0.0
    emp_rec = rec_counts / n_draws
    emp_bonus = bonus_counts / n_draws
    tvd_rec = float(0.5 * (emp_rec - p_residual).abs().sum().item())
    tvd_bonus = float(0.5 * (emp_bonus - p_target).abs().sum().item())
    assert tvd_rec < max_tvd
    assert tvd_bonus < max_tvd
    assert float((emp_rec - p_residual).abs().max().item()) < 0.010
    assert float((emp_bonus - p_target).abs().max().item()) < 0.010


@pytest.mark.parametrize("tp_size", [2, 8])
def test_verify_spmd_compile_graph_symmetry(monkeypatch, tp_size):
    """Compiled verify graphs must be identical across all TP ranks (no rank ints)."""
    monkeypatch.setattr(
        distributed_sampling_ops,
        "tensor_model_parallel_all_gather",
        lambda t, dim=-1: torch.cat([t] * tp_size, dim=dim),
    )
    vocab, hidden = 2048, 16
    owners = _make_owners(
        torch.zeros((vocab, hidden), dtype=torch.bfloat16),
        tp_size,
        min_shard_rows=256,
        scale=0.9,
    )
    shard_vocab = owners[0].lm_head.num_embeddings_per_partition
    batch, total, k = 4, 16, 3
    h = torch.zeros((total, hidden), dtype=torch.bfloat16)
    b_idx = torch.zeros(batch, dtype=torch.int32)
    t_idx = torch.zeros(total, dtype=torch.int32)
    draft_ids = torch.zeros(total, dtype=torch.int32)
    draft_lens = torch.zeros(batch, dtype=torch.int32)
    seg_ids = torch.zeros(total, dtype=torch.int64)
    grp_idx = torch.zeros(total, dtype=torch.int32)
    temps = torch.ones((batch, 1), dtype=torch.float32)
    top_k = torch.full((batch, 1), 16, dtype=torch.int32)
    top_p = torch.full((batch, 1), 0.9, dtype=torch.float32)
    accept_u = torch.full((total,), 0.5, dtype=torch.float32)

    w_pure = distributed_sampling_ops.rng_width(Mode.PURE_TEMP, tp_size, shard_vocab)
    w_topk = distributed_sampling_ops.rng_width(Mode.TOPK_TOPP, tp_size, shard_vocab)

    cases = [
        (
            distributed_sampling_ops.verify_and_sample_pure_temp,
            (
                h,
                b_idx,
                t_idx,
                draft_ids,
                draft_lens,
                seg_ids,
                grp_idx,
                k,
                temps,
                accept_u,
                torch.full((batch, w_pure), 0.5),
                torch.full((total, w_pure), 0.5),
            ),
        ),
        (
            distributed_sampling_ops.verify_and_sample_topk_topp,
            (
                h,
                b_idx,
                t_idx,
                draft_ids,
                draft_lens,
                seg_ids,
                grp_idx,
                k,
                temps,
                top_k,
                top_p,
                accept_u,
                torch.full((batch, w_topk), 0.5),
                torch.full((total, w_topk), 0.5),
            ),
        ),
    ]
    for fn, args in cases:
        codes: list[str] = []
        for r in range(tp_size):
            torch._dynamo.reset()

            def backend(gm, _example_inputs, bucket=codes):
                bucket.append(gm.code)
                return gm.forward

            compiled = torch.compile(fn, backend=backend, fullgraph=True, dynamic=False)
            compiled(owners[r], *args)
        assert len(codes) == tp_size
        for r in range(1, tp_size):
            assert codes[r] == codes[0]


def test_midpoint_token_buckets():
    assert tpu_platform._get_midpoint_token_paddings(512) == []
    assert tpu_platform._get_midpoint_token_paddings(1024) == [768]
    assert tpu_platform._get_midpoint_token_paddings(2048) == [768, 1536]
    assert tpu_platform._get_midpoint_token_paddings(4096) == [768, 1536, 3072]

    paddings = tpu_platform._get_token_paddings(
        min_token_size=16,
        max_token_size=2048,
        extra_bucket_sizes=[2, 4, 8] + tpu_platform._get_midpoint_token_paddings(2048),
    )
    assert paddings == [2, 4, 8, 16, 32, 64, 128, 256, 512, 768, 1024, 1536, 2048]


@pytest.mark.parametrize("tp_size", [2, 4, 8, 32])
@pytest.mark.parametrize("include_top1", [False, True])
def test_gather_logprobs_distributed_parity(monkeypatch, tp_size, include_top1):
    """Exact FP32 sampled-token (and optional top-1) logprob & rank parity."""
    from vllm_torchtpu.runner import token_id_logprobs

    gen = torch.Generator().manual_seed(99 + tp_size)
    vocab = 500 if tp_size <= 8 else 4001  # non-multiple to exercise vocab padding
    hidden = 16
    num_rows = 12
    weight = (torch.randn(vocab, hidden, generator=gen) * 0.5).to(torch.bfloat16)
    h = torch.randn(num_rows, hidden, generator=gen).to(torch.bfloat16)
    owners = _make_owners(
        weight,
        tp_size,
        min_shard_rows=64 if tp_size == 32 else 128,
        scale=0.9,
        soft_cap=30.0,
    )
    full_logits = _full_logits(h, weight, scale=0.9, soft_cap=30.0)
    sampled = torch.randint(0, vocab, (num_rows,), generator=gen, dtype=torch.int32)

    ref = token_id_logprobs.gather_logprobs(
        full_logits,
        sampled,
        max_logprobs=1 if include_top1 else 0,
        include_topk=include_top1,
    )
    outs = _run_across_ranks(
        lambda r: distributed_sampling_ops.gather_logprobs_distributed(
            owners[r], h, sampled, include_top1=include_top1
        ),
        tp_size,
        monkeypatch,
    )
    for r in range(1, tp_size):
        assert torch.equal(outs[0].logprob_token_ids, outs[r].logprob_token_ids)
        assert torch.equal(outs[0].logprobs, outs[r].logprobs)
        assert torch.equal(outs[0].selected_token_ranks, outs[r].selected_token_ranks)

    out = outs[0]
    expected_cols = 2 if include_top1 else 1
    assert out.logprob_token_ids.shape == (num_rows, expected_cols)
    assert out.logprobs.shape == (num_rows, expected_cols)
    assert torch.equal(out.logprob_token_ids, ref.logprob_token_ids)
    assert torch.allclose(out.logprobs, ref.logprobs, atol=1e-4, rtol=1e-4)
    assert torch.equal(out.selected_token_ranks, ref.selected_token_ranks)

