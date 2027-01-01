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
"""CPU unit tests for ``TPU_SHARDED_GREEDY_VERIFY`` (fused sharded greedy verify)."""

import contextlib
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch

from vllm_torchtpu.layers.adapter.sample.rejection_sampler import (
    _greedy_rejection_sample,
)
from vllm_torchtpu.runner import min_tokens
from vllm_torchtpu.runner import sharded_greedy_verify as sgv
from vllm_torchtpu.runner.model_adapters import ModelHooks
from vllm_torchtpu.runner.tpu_runner import TPUModelRunner


def _make_runner(
    *,
    dp: int = 1,
    pp: int = 1,
    pcp: int = 1,
    tp: int = 2,
    enable_ep: bool = False,
    speculative: bool = True,
    all_greedy: bool = True,
    max_num_logprobs: int | None = None,
    has_token_id_logprobs: bool = False,
    has_prompt_logprobs: bool = False,
    reads_full_logits: bool = False,
    has_structured: bool = False,
    hooks: ModelHooks | None = None,
) -> SimpleNamespace:
    from vllm_torchtpu import utils

    parallel = SimpleNamespace(
        data_parallel_size=dp,
        pipeline_parallel_size=pp,
        prefill_context_parallel_size=pcp,
        tensor_parallel_size=tp,
        enable_expert_parallel=enable_ep,
    )
    return SimpleNamespace(
        parallel_config=parallel,
        _dp_lockstep_enabled=lambda: utils.dp_engines_in_lockstep(parallel),
        speculative_config=(
            SimpleNamespace(num_speculative_tokens=3) if speculative else None
        ),
        model_hooks=hooks if hooks is not None else ModelHooks(),
        model=object(),
        input_batch=SimpleNamespace(
            all_greedy=all_greedy,
            max_num_logprobs=max_num_logprobs,
            logprob_token_ids=(object() if has_token_id_logprobs else None),
            req_id_to_index={"r0": 0},
        ),
        requests={"r0": SimpleNamespace(sampling_params=None)},
        num_prompt_logprobs=(1 if has_prompt_logprobs else 0),
        _repetition_penalty=SimpleNamespace(active=lambda _b: False),
        _thinking_budget=None,
        _trace_replay=None,
        _min_tokens=SimpleNamespace(any_in=lambda _m: False),
        _has_structured_flag=has_structured,
        _reads_full_flag=reads_full_logits,
    )


def test_resolve_rejects_ineligible_configs_and_accepts_valid(
    monkeypatch: pytest.MonkeyPatch,
):
    assert sgv.resolve(_make_runner(speculative=False)) is None
    assert sgv.resolve(_make_runner(dp=2)) is None
    assert sgv.resolve(_make_runner(pp=2)) is None
    assert sgv.resolve(_make_runner(pcp=2)) is None
    assert sgv.resolve(_make_runner(tp=1)) is None

    # EP-DP lockstep sets TORCH_TPU_DP_SIZE > 1 while data_parallel_size == 1.
    monkeypatch.setenv("TORCH_TPU_DP_SIZE", "2")
    assert sgv.resolve(_make_runner(dp=1, enable_ep=True, tp=2)) is None
    monkeypatch.delenv("TORCH_TPU_DP_SIZE", raising=False)

    class _VerifyHook(ModelHooks):
        def verify_logits(self, *args, **kwargs):
            return None

    assert sgv.resolve(_make_runner(hooks=_VerifyHook())) is None

    fake_head = SimpleNamespace(
        org_vocab_start_index=torch.tensor(0, dtype=torch.int32),
        org_vocab_size=200,
        num_embeddings=200,
        num_embeddings_per_partition=128,
        tp_size=2,
        tp_rank=0,
        shard_indices=SimpleNamespace(org_vocab_start_index=0),
    )
    fake_proc = SimpleNamespace(org_vocab_size=200)
    owner = SimpleNamespace(lm_head=fake_head, logits_processor=fake_proc)
    with patch.object(
        sgv.distributed_sampling, "vocab_shard_head_owner", return_value=(owner, None)
    ) as mock_owner:
        resolved = sgv.resolve(_make_runner(tp=2))
        assert resolved is not None
        assert mock_owner.call_args.kwargs["dp_lockstep"] is False
        assert resolved.vocab_size == 200
        assert resolved.tp_size == 2
        assert resolved.shard_width == 128

        # Empty trailing shard (vocab <= (tp-1)*width) must be rejected uniformly.
        fake_head.org_vocab_size = 128
        fake_head.num_embeddings = 128
        fake_proc.org_vocab_size = 128
        assert sgv.resolve(_make_runner(tp=2)) is None


def test_step_eligible_gates():
    with (
        patch.object(
            sgv.token_id_logprobs, "has_active", side_effect=lambda x: x is not None
        ),
        patch.object(
            sgv.distributed_sampling, "_has_structured_output", return_value=False
        ),
    ):
        assert sgv.step_eligible(
            _make_runner(), reads_full_logits=False, has_prompt_logprobs=False
        )
        assert not sgv.step_eligible(
            _make_runner(all_greedy=False),
            reads_full_logits=False,
            has_prompt_logprobs=False,
        )
        assert not sgv.step_eligible(
            _make_runner(max_num_logprobs=0),
            reads_full_logits=False,
            has_prompt_logprobs=False,
        )
        assert not sgv.step_eligible(
            _make_runner(has_token_id_logprobs=True),
            reads_full_logits=False,
            has_prompt_logprobs=False,
        )
        assert not sgv.step_eligible(
            _make_runner(), reads_full_logits=False, has_prompt_logprobs=True
        )
        assert not sgv.step_eligible(
            _make_runner(), reads_full_logits=True, has_prompt_logprobs=False
        )
    with (
        patch.object(sgv.token_id_logprobs, "has_active", return_value=False),
        patch.object(
            sgv.distributed_sampling, "_has_structured_output", return_value=True
        ),
    ):
        assert not sgv.step_eligible(
            _make_runner(), reads_full_logits=False, has_prompt_logprobs=False
        )


@pytest.mark.parametrize("tp_size", [2, 4])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize(
    "case", ["normal", "padding_max", "tie_across_shards", "stop_masked"]
)
def test_masked_shard_argmax_matches_full_vocab_reference(
    tp_size: int, dtype: torch.dtype, case: str
):
    shard_width = 16
    vocab_size = tp_size * shard_width - 5
    rows = 4
    gen = torch.Generator().manual_seed(13 + tp_size)
    full = torch.randn((rows, tp_size * shard_width), generator=gen, dtype=dtype)
    if case == "padding_max":
        full[:, vocab_size:] = 100.0
    elif case == "tie_across_shards":
        full[:, :] = -1.0
        full[:, 5] = 20.0
        full[:, shard_width + 3] = 20.0
    elif case == "stop_masked":
        full[:, :] = -2.0
        full[:, 4] = 30.0
        full[:, shard_width + 2] = 10.0

    stop_ids = torch.tensor([4, 9, -1, -1, -1, -1, -1, -1], dtype=torch.int32)
    active_rows = torch.tensor(
        [True, False, True, False] if case == "stop_masked" else [False] * rows,
        dtype=torch.bool,
    )

    ref_full = full[:, :vocab_size].clone()
    for r in range(rows):
        if active_rows[r]:
            ref_full[r, 4] = float("-inf")
            ref_full[r, 9] = float("-inf")
    want = torch.argmax(ref_full, dim=-1, keepdim=True)

    # Build every rank's pair with masked_shard_argmax_tokens itself (no copy
    # of the mask logic in the test fake), then feed the concatenated real
    # pairs into the final call.
    captured_pairs: list[torch.Tensor] = []

    def _capture_ag(pair: torch.Tensor, dim: int = -1) -> torch.Tensor:
        captured_pairs.append(pair.clone())
        return pair.repeat(1, tp_size)

    with patch.object(sgv, "tensor_model_parallel_all_gather", side_effect=_capture_ag):
        for r in range(tp_size):
            v_start = r * shard_width
            sgv.masked_shard_argmax_tokens(
                full[:, v_start : v_start + shard_width],
                torch.tensor(v_start, dtype=torch.int32),
                active_rows,
                stop_ids,
                vocab_size=vocab_size,
                tp_size=tp_size,
                shard_width=shard_width,
            )

    def _real_ag(_pair: torch.Tensor, dim: int = -1) -> torch.Tensor:
        return torch.cat(captured_pairs, dim=dim)

    with patch.object(sgv, "tensor_model_parallel_all_gather", side_effect=_real_ag):
        got = sgv.masked_shard_argmax_tokens(
            full[:, :shard_width],
            torch.tensor(0, dtype=torch.int32),
            active_rows,
            stop_ids,
            vocab_size=vocab_size,
            tp_size=tp_size,
            shard_width=shard_width,
        )
    assert torch.equal(got, want)


def test_sample_chunk_fast_and_late_fallback():
    vocab, tp, width, rows, hidden = 100, 2, 50, 4, 8
    selected_calls = []
    full_calls = []
    fused_calls = []
    upload_calls = []

    owner = SimpleNamespace(
        lm_head=SimpleNamespace(), logits_processor=SimpleNamespace()
    )
    head = sgv.ShardedGreedyVerifyHead(
        owner=owner,
        vocab_start=torch.tensor(0, dtype=torch.int32),
        vocab_size=vocab,
        tp_size=tp,
        shard_width=width,
    )

    def _fused(*args):
        fused_calls.append(args)
        return torch.full((2, 2), 7, dtype=torch.int32)

    runner = SimpleNamespace(
        _sharded_greedy_verify_head=head,
        rejection_sampler=SimpleNamespace(
            synthetic_mode=False, synthetic_conditional_rates=None
        ),
        speculative_config=SimpleNamespace(num_speculative_tokens=1),
        compute_selected_logits=lambda hs, idx: (
            selected_calls.append((hs.shape, idx.shape))
            or torch.zeros((idx.shape[0], vocab), dtype=hs.dtype)
        ),
        compute_logits_from_hidden_states=lambda hs: (
            full_calls.append(hs.shape)
            or torch.zeros((hs.shape[0], vocab), dtype=hs.dtype)
        ),
        sharded_greedy_verify_fused=_fused,
    )
    md = SimpleNamespace(
        draft_lengths_cpu=np.array([1, 1], dtype=np.int32),
        bonus_logits_indices=torch.tensor([1, 3]),
        target_logits_indices=torch.tensor([0, 2]),
        draft_token_ids=torch.tensor([5, 6], dtype=torch.int32),
        draft_lengths=torch.tensor([1, 1], dtype=torch.int32),
        segment_ids=torch.tensor([0, 1], dtype=torch.int64),
        group_indices=torch.tensor([0, 0], dtype=torch.int32),
    )
    hs = torch.zeros((rows, hidden), dtype=torch.bfloat16)
    lidx = torch.tensor([0, 1, 2, 3], dtype=torch.int32)

    def _fake_upload(_r, t):
        upload_calls.append(t.clone())
        return t

    with patch.object(min_tokens, "stage_h2d_upload", side_effect=_fake_upload):
        # Fast path without min_tokens: zero H2D uploads, cached zero tensors reused.
        toks, dense, tbl = sgv.sample_chunk_or_fallback(
            runner,
            sgv.GreedyVocabShardInputs(hs, lidx),
            md,
            cur_start_idx=0,
            cur_end_idx=2,
            all_greedy=True,
            grammar_output=None,
            processors=(),
            min_toks=None,
            sampling_generator=None,
        )
        assert toks is not None and dense is None and tbl is None
        assert selected_calls == [] and full_calls == []
        assert upload_calls == []
        assert len(fused_calls) == 1
        active_1, stop_1 = fused_calls[0][3], fused_calls[0][4]
        assert not active_1.any()

        # Second no-min_tokens call reuses the exact same cached zero tensors.
        sgv.sample_chunk_or_fallback(
            runner,
            sgv.GreedyVocabShardInputs(hs, lidx),
            md,
            cur_start_idx=0,
            cur_end_idx=2,
            all_greedy=True,
            grammar_output=None,
            processors=(),
            min_toks=None,
            sampling_generator=None,
        )
        assert upload_calls == []
        assert fused_calls[1][3] is active_1 and fused_calls[1][4] is stop_1

        # Late fallback with logits_indices uses compute_selected_logits.
        toks, dense, tbl = sgv.sample_chunk_or_fallback(
            runner,
            sgv.GreedyVocabShardInputs(hs, lidx),
            md,
            cur_start_idx=0,
            cur_end_idx=2,
            all_greedy=True,
            grammar_output=object(),
            processors=(),
            min_toks=None,
            sampling_generator=None,
        )
        assert (
            toks is None
            and dense is not None
            and dense.shape == (rows, vocab)
            and tbl is None
        )
        assert len(selected_calls) == 1 and full_calls == []

        # Late fallback with pre-selected hidden states uses
        # compute_logits_from_hidden_states.
        toks, dense, tbl = sgv.sample_chunk_or_fallback(
            runner,
            sgv.GreedyVocabShardInputs(hs, None),
            md,
            cur_start_idx=0,
            cur_end_idx=2,
            all_greedy=False,
            grammar_output=None,
            processors=(),
            min_toks=None,
            sampling_generator=None,
        )
        assert (
            toks is None
            and dense is not None
            and dense.shape == (rows, vocab)
            and tbl is None
        )
        assert len(selected_calls) == 1 and len(full_calls) == 1

        # Fast path with shared width-8 min_tokens stop set uploads the exact
        # row mask and padded stop IDs. Request 1 is at num_output=9 so only
        # its first verify row (row 2) is active; rows 0, 1 are active for req 0.
        shared_stop = {0: (10, 0, (10, 11), False), 1: (10, 9, (10, 11), False)}
        toks, dense, tbl = sgv.sample_chunk_or_fallback(
            runner,
            sgv.GreedyVocabShardInputs(hs, lidx),
            md,
            cur_start_idx=0,
            cur_end_idx=2,
            all_greedy=True,
            grammar_output=None,
            processors=(),
            min_toks=shared_stop,
            sampling_generator=None,
        )
        assert toks is not None and dense is None and tbl is None
        assert len(upload_calls) == 2
        assert torch.equal(
            upload_calls[0], torch.tensor([True, True, True, False], dtype=torch.bool)
        )
        assert torch.equal(
            upload_calls[1],
            torch.tensor([10, 11, 10, 10, 10, 10, 10, 10], dtype=torch.int32),
        )

        # restore_eos/restore_stop forces fallback with precomputed stop table.
        restore_stop = {0: (10, 0, (10, 11), True)}
        toks, dense, tbl = sgv.sample_chunk_or_fallback(
            runner,
            sgv.GreedyVocabShardInputs(hs, lidx),
            md,
            cur_start_idx=0,
            cur_end_idx=2,
            all_greedy=True,
            grammar_output=None,
            processors=(),
            min_toks=restore_stop,
            sampling_generator=None,
        )
        assert toks is None and dense is not None and tbl is not None
        assert tbl[1].any()
        assert len(selected_calls) == 2

        # Heterogeneous stop sets fall back to dense logits with precomputed table.
        het_stop = {0: (10, 0, (10, 11), False), 1: (10, 0, (12, 13), False)}
        toks, dense, tbl = sgv.sample_chunk_or_fallback(
            runner,
            sgv.GreedyVocabShardInputs(hs, lidx),
            md,
            cur_start_idx=0,
            cur_end_idx=2,
            all_greedy=True,
            grammar_output=None,
            processors=(),
            min_toks=het_stop,
            sampling_generator=None,
        )
        assert toks is None and dense is not None and tbl is not None
        assert len(selected_calls) == 3


@pytest.mark.parametrize("synthetic_mode", [False, True])
@pytest.mark.parametrize("active_flag", [False, True])
@pytest.mark.parametrize("preselected", [False, True])
def test_sharded_greedy_verify_fused_matches_unfused_4stage(
    synthetic_mode: bool, active_flag: bool, preselected: bool
) -> None:
    gen = torch.Generator().manual_seed(77)
    vocab, tp_size, shard_width = 32, 2, 16
    rows, hidden, max_draft = 6, 8, 2
    full_w = torch.randn((vocab, hidden), generator=gen, dtype=torch.float32)
    hs = torch.randn((rows, hidden), generator=gen, dtype=torch.float32)
    # Non-identity permutation ensures logits_indices is genuinely applied.
    logits_idx = torch.tensor([3, 0, 5, 2, 4, 1], dtype=torch.int32)
    bonus_idx = torch.tensor([2, 5], dtype=torch.int32)
    target_idx = torch.tensor([0, 1, 3, 4], dtype=torch.int32)
    draft_ids = torch.tensor([1, 2, 5, 3], dtype=torch.int32)
    draft_lens = torch.tensor([2, 2], dtype=torch.int32)
    seg_ids = torch.tensor([0, 0, 1, 1], dtype=torch.int64)
    group_idx = torch.tensor([0, 1, 0, 1], dtype=torch.int32)
    stop_ids = torch.tensor([0, 1, 2, 3, 4, 5, 6, 7], dtype=torch.int32)
    active = torch.full((rows,), active_flag, dtype=torch.bool)
    accept_u = (
        torch.rand((target_idx.shape[0],), generator=gen, dtype=torch.float32)
        if synthetic_mode
        else None
    )
    rates = torch.tensor([0.5, 0.5], dtype=torch.float32) if synthetic_mode else None

    full_selected = hs if preselected else torch.index_select(hs, 0, logits_idx)
    full_logits = full_selected @ full_w.T
    shard_logits = [
        full_logits[:, r * shard_width : (r + 1) * shard_width] for r in range(tp_size)
    ]

    def _fake_proc(head, sel, bias, skip_gather=True):
        assert skip_gather is True
        return sel @ full_w[:shard_width].T

    def _fake_all_gather(pair, dim=-1):
        # Compute rank 1's pair from shard 1 so simulated TP all-gather is exact.
        col_ids = torch.arange(shard_width, dtype=torch.int32) + shard_width
        is_stop = (col_ids.unsqueeze(1) == stop_ids.unsqueeze(0)).any(dim=1)
        masked = active.unsqueeze(1) & is_stop.unsqueeze(0)
        ml = torch.where(masked, torch.tensor(float("-inf")), shard_logits[1])
        lmax, lidx = torch.max(ml, dim=-1)
        pair1 = torch.stack(
            (
                lmax.to(torch.float32).contiguous().view(torch.int32),
                lidx.to(torch.int32) + shard_width,
            ),
            dim=-1,
        )
        return torch.cat([pair, pair1], dim=-1)

    head = sgv.ShardedGreedyVerifyHead(
        owner=SimpleNamespace(lm_head=SimpleNamespace(), logits_processor=_fake_proc),
        vocab_start=torch.tensor(0, dtype=torch.int32),
        vocab_size=vocab,
        tp_size=tp_size,
        shard_width=shard_width,
    )
    fake_runner = SimpleNamespace(_sharded_greedy_verify_head=head)

    with patch.object(
        sgv, "tensor_model_parallel_all_gather", side_effect=_fake_all_gather
    ):
        # Unfused 4-stage reference.
        ref_selected = hs if preselected else torch.index_select(hs, 0, logits_idx)
        ref_local = sgv.local_logits(head, ref_selected)
        ref_toks = sgv.masked_shard_argmax_tokens(
            ref_local,
            head.vocab_start,
            active,
            stop_ids,
            vocab_size=vocab,
            tp_size=tp_size,
            shard_width=shard_width,
        )
        ref_bonus = torch.index_select(ref_toks, 0, bonus_idx).view(-1)
        ref_target = (
            torch.index_select(ref_toks, 0, target_idx).view(-1).to(torch.int32)
        )
        want = _greedy_rejection_sample(
            draft_ids,
            ref_target,
            draft_lens,
            ref_bonus,
            seg_ids,
            group_idx,
            max_draft,
            accept_u,
            rates,
            synthetic_mode,
        )
        # Fused single-function body (unwrap @helper_compile).
        raw_fn = TPUModelRunner.sharded_greedy_verify_fused
        while hasattr(raw_fn, "__wrapped__"):
            raw_fn = raw_fn.__wrapped__
        got = raw_fn(
            fake_runner,
            hs,
            None if preselected else logits_idx,
            head.vocab_start,
            active,
            stop_ids,
            bonus_idx,
            target_idx,
            draft_ids,
            draft_lens,
            seg_ids,
            group_idx,
            max_draft,
            accept_u,
            rates,
            synthetic_mode,
        )
    assert torch.equal(got, want)


def test_precompile_verify_warms_fused_decode_and_preselected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sync_calls: list[tuple[object, bool]] = []
    idx_seen: list[bool] = []

    def strict_sync(tensors: object = None, wait: bool = False) -> None:
        assert isinstance(wait, bool), f"expected bool wait, got {type(wait)}"
        sync_calls.append((tensors, wait))

    monkeypatch.setattr(sgv, "synchronize_tensors", strict_sync)
    sgv_head = SimpleNamespace(
        shard_width=16,
        vocab_start=torch.tensor(0, dtype=torch.int32),
        processor=SimpleNamespace(head_dtype=torch.bfloat16),
        _zero_stop_cache={},
    )

    def _fused(_hs, lidx, *_rest):
        idx_seen.append(lidx is not None)
        return torch.zeros((2, 3), dtype=torch.int32)

    runner = SimpleNamespace(
        _sharded_greedy_verify_head=sgv_head,
        rejection_sampler=SimpleNamespace(
            synthetic_mode=False, synthetic_conditional_rates=None
        ),
        speculative_config=SimpleNamespace(num_speculative_tokens=2),
        model_config=SimpleNamespace(get_hidden_size=lambda: 8),
        device="cpu",
        _hidden_states_dtype=torch.bfloat16,
        _precompile_timed=lambda _name: contextlib.nullcontext(),
        _spec_verify_warm_pairs=lambda: [(8, 2)],
        sharded_greedy_verify_fused=_fused,
    )
    sgv.precompile_verify(runner)  # type: ignore[arg-type]
    assert len(sync_calls) == 2
    assert idx_seen == [True, False]
    assert ("cpu", 8) in sgv_head._zero_stop_cache
    for tensors, wait in sync_calls:
        assert isinstance(tensors, torch.Tensor)
        assert wait is False


@pytest.mark.parametrize("preselected", [False, True])
def test_sharded_greedy_verify_fused_torch_compile_fullgraph(
    monkeypatch: pytest.MonkeyPatch, preselected: bool
) -> None:
    vocab, tp_size, shard_width = 32, 2, 16
    rows, hidden, max_draft = 6, 8, 2
    gen = torch.Generator().manual_seed(19)
    full_w = torch.randn((vocab, hidden), generator=gen, dtype=torch.float32)
    hs = torch.randn((rows, hidden), generator=gen, dtype=torch.float32)
    logits_idx = torch.tensor([3, 0, 5, 2, 4, 1], dtype=torch.int32)
    bonus_idx = torch.tensor([2, 5], dtype=torch.int32)
    target_idx = torch.tensor([0, 1, 3, 4], dtype=torch.int32)
    draft_ids = torch.tensor([1, 2, 5, 3], dtype=torch.int32)
    draft_lens = torch.tensor([2, 2], dtype=torch.int32)
    seg_ids = torch.tensor([0, 0, 1, 1], dtype=torch.int64)
    group_idx = torch.tensor([0, 1, 0, 1], dtype=torch.int32)
    stop_ids = torch.tensor([0, 1, -1, -1, -1, -1, -1, -1], dtype=torch.int32)
    active = torch.tensor([True, False, True, False, False, False], dtype=torch.bool)

    def _fake_proc(lm_head, sel, _bias, skip_gather=True):
        assert skip_gather is True
        return sel @ lm_head.weight.T

    head = sgv.ShardedGreedyVerifyHead(
        owner=SimpleNamespace(
            lm_head=SimpleNamespace(weight=full_w[:shard_width], bias=None),
            logits_processor=_fake_proc,
        ),
        vocab_start=torch.tensor(0, dtype=torch.int32),
        vocab_size=vocab,
        tp_size=tp_size,
        shard_width=shard_width,
    )

    def _call(
        hs_t,
        lidx_t,
        v_start_t,
        active_t,
        stop_t,
        bonus_t,
        target_t,
        draft_t,
        dlens_t,
        seg_t,
        grp_t,
    ):
        return sgv.fused_verify(
            head,
            hs_t,
            lidx_t,
            v_start_t,
            active_t,
            stop_t,
            bonus_t,
            target_t,
            draft_t,
            dlens_t,
            seg_t,
            grp_t,
            max_draft,
            None,
            None,
            False,
        )

    compiled = torch.compile(_call, backend="eager", fullgraph=True, dynamic=False)
    args = (
        hs,
        None if preselected else logits_idx,
        head.vocab_start,
        active,
        stop_ids,
        bonus_idx,
        target_idx,
        draft_ids,
        draft_lens,
        seg_ids,
        group_idx,
    )

    # Use monkeypatch (not unittest.mock.patch) so Dynamo does not hit
    # unittest.mock's skipped CallableMixin.__call__.
    def _fake_ag(pair, dim=-1):
        return pair.repeat(1, tp_size)

    monkeypatch.setattr(sgv, "tensor_model_parallel_all_gather", _fake_ag)
    want = _call(*args)
    got = compiled(*args)
    assert torch.equal(got, want)


def test_sample_spec_verify_chunk_sgv_fast_and_late_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from vllm_torchtpu.runner import (
        min_tokens as min_tokens_mask,
    )
    from vllm_torchtpu.runner import (
        spec_verify_argmax,
        tpu_runner,
    )

    fast_out = torch.full((2, 2), 9, dtype=torch.int32)
    md = SimpleNamespace(
        draft_token_ids=torch.tensor([5, 6], dtype=torch.int32),
        draft_lengths=torch.tensor([1, 1], dtype=torch.int32),
        draft_lengths_cpu=np.array([1, 1], dtype=np.int32),
        bonus_logits_indices=torch.tensor([1, 3], dtype=torch.int32),
        target_logits_indices=torch.tensor([0, 2], dtype=torch.int32),
        segment_ids=torch.tensor([0, 1], dtype=torch.int64),
        group_indices=torch.tensor([0, 0], dtype=torch.int32),
    )
    rej_calls: list[int] = []
    runner = SimpleNamespace(
        model_hooks=ModelHooks(),
        rejection_sampler=lambda **_kw: (
            rej_calls.append(1) or torch.zeros((2, 2), dtype=torch.int32)
        ),
        speculative_config=SimpleNamespace(num_speculative_tokens=1),
        _min_tokens_shared_stop_where=False,
        _apply_min_tokens_stop_table=lambda logits, stop_ids, restore: logits,
        spec_apply_min_tokens_mask=lambda logits, *_a: logits,
    )
    inp = sgv.GreedyVocabShardInputs(
        torch.zeros((4, 8), dtype=torch.float32),
        torch.tensor([0, 1, 2, 3], dtype=torch.int32),
    )

    # Fast path returns immediately and skips rejection_sampler.
    monkeypatch.setattr(
        sgv, "sample_chunk_or_fallback", lambda *_a, **_kw: (fast_out, None, None)
    )
    got = TPUModelRunner._sample_spec_verify_chunk(
        runner,
        inp,
        md,
        grammar_output=None,
        scheduler_output=SimpleNamespace(),
        cur_start_idx=0,
        cur_end_idx=2,
        all_greedy=True,
        sampling_generator=None,
    )
    assert got is fast_out
    assert rej_calls == []

    # Late fallback applies precomputed stop table and clears min_toks before
    # spec_verify_argmax.spec_bonus_and_target_argmax.
    dense = torch.zeros((4, 16), dtype=torch.float32)
    stop_tbl = np.full((4, 8), -1, dtype=np.int32)
    stop_tbl[0, 0] = 3
    stop_tbl[2, 0] = 5
    restore_tbl = np.zeros((4, 8), dtype=np.bool_)
    seen_logits: list[torch.Tensor] = []

    def _capture_apply(_r, logits, s_tbl, r_tbl):
        assert s_tbl is stop_tbl and r_tbl is restore_tbl
        out = logits.clone()
        for row in range(out.shape[0]):
            for sid in s_tbl[row]:
                if sid >= 0:
                    out[row, sid] = float("-inf")
        return out

    def _capture_argmax(logits, bonus_idx, target_idx):
        seen_logits.append(logits.clone())
        return (
            torch.zeros((bonus_idx.shape[0],), dtype=torch.int64),
            torch.zeros((target_idx.shape[0],), dtype=torch.int64),
        )

    monkeypatch.setattr(
        sgv,
        "sample_chunk_or_fallback",
        lambda *_a, **_kw: (None, dense, (stop_tbl, restore_tbl)),
    )
    monkeypatch.setattr(min_tokens_mask, "apply_stop_table", _capture_apply)
    monkeypatch.setattr(
        min_tokens_mask,
        "prepare_verify_stop_mask",
        lambda *_a, **_kw: pytest.fail("min_toks should have been cleared"),
    )
    monkeypatch.setattr(
        spec_verify_argmax, "spec_bonus_and_target_argmax", _capture_argmax
    )
    monkeypatch.setattr(
        tpu_runner,
        "model_hooks",
        lambda _r: ModelHooks(),
    )

    class _FakeRej:
        synthetic_mode = False

        def __call__(self, **_kw):
            rej_calls.append(1)
            return torch.zeros((2, 2), dtype=torch.int32)

    runner.rejection_sampler = _FakeRej()
    TPUModelRunner._sample_spec_verify_chunk(
        runner,
        inp,
        md,
        grammar_output=None,
        scheduler_output=SimpleNamespace(),
        cur_start_idx=0,
        cur_end_idx=2,
        all_greedy=True,
        sampling_generator=None,
        min_toks={0: (10, 0, (3,), False)},
    )
    assert len(seen_logits) == 1
    assert seen_logits[0][0, 3] == float("-inf")
    assert seen_logits[0][2, 5] == float("-inf")
    assert seen_logits[0][0, 0] == 0.0
    assert rej_calls == [1]


@pytest.mark.parametrize(
    ("has_min_toks", "masks_min_tokens", "has_rep", "has_think", "has_trace", "want"),
    [
        (False, False, False, False, False, False),
        (True, False, False, False, False, True),
        (True, True, False, False, False, False),
        (False, True, True, False, False, True),
        (False, True, False, True, False, True),
        (False, True, False, False, True, True),
    ],
)
def test_step_reads_full_logits(
    has_min_toks: bool,
    masks_min_tokens: bool,
    has_rep: bool,
    has_think: bool,
    has_trace: bool,
    want: bool,
) -> None:
    from vllm_torchtpu.runner import tpu_runner

    runner = SimpleNamespace(
        input_batch=SimpleNamespace(req_id_to_index={"r0": 0}),
        _min_tokens=SimpleNamespace(any_in=lambda _m: has_min_toks),
        _repetition_penalty=SimpleNamespace(active=lambda _b: has_rep),
        _thinking_budget=(
            SimpleNamespace(requests={"r0": object()}) if has_think else None
        ),
        _trace_replay=(
            SimpleNamespace(active_in=lambda _m: has_trace) if has_trace else None
        ),
    )
    assert (
        tpu_runner._step_reads_full_logits(runner, masks_min_tokens=masks_min_tokens)
        is want
    )


def test_precompile_local_logits_warms_selection_and_fallback_dense_logits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(sgv, "synchronize_tensors", lambda *_a, **_kw: None)
    select_shapes: list[tuple[int, int]] = []
    dense_rows: list[int] = []

    runner = SimpleNamespace(
        _sharded_greedy_verify_head=SimpleNamespace(),
        model_config=SimpleNamespace(get_hidden_size=lambda: 8),
        device="cpu",
        _hidden_states_dtype=torch.bfloat16,
        _precompile_timed=lambda _name: contextlib.nullcontext(),
        num_tokens_paddings=[8, 16, 32],
        _spec_verify_warm_pairs=lambda: [(8, 2), (16, 4)],
        select_sample_hidden_states=lambda hs, idx: (
            select_shapes.append((hs.shape[0], idx.shape[0])),
            torch.zeros((idx.shape[0], 8), dtype=hs.dtype),
        )[1],
        compute_logits_from_hidden_states=lambda hs: (
            dense_rows.append(hs.shape[0]),
            torch.zeros((hs.shape[0], 32), dtype=hs.dtype),
        )[1],
    )
    sgv.precompile_local_logits(runner)  # type: ignore[arg-type]
    assert select_shapes == [(16, 8), (32, 8), (32, 16)]
    assert dense_rows == [8, 16]
