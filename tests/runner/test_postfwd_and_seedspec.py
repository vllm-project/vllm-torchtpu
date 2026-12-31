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
"""CPU unit tests for tpu_postfwd_fused and tpu_l6_seed_spec."""

from __future__ import annotations

from contextlib import nullcontext, suppress
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from runner_input_test_utils import _make_runner, _scheduler_output

from vllm_torchtpu.runner import l6_seedspec, postfwd_fused
from vllm_torchtpu.runner import tpu_runner as tr
from vllm_torchtpu.runner.tpu_runner import (
    TPUModelRunner,
    _pad_and_stage_substitution_indices,
)
from vllm_torchtpu.runner.tpu_runner_async_output import (
    INVALID_TOKEN_ID,
    AsyncPreResults,
    compiled_extract_draft_token_ids,
    compiled_subtract_num_rejected_tokens,
)


def _make_postfwd_runner(*, warmup_done: bool):
    input_ids = torch.tensor([10, -1, -1, 40], dtype=torch.int32)
    positions = torch.tensor([5, 6, 7, 8], dtype=torch.int32)
    next_tokens = torch.tensor([100, 101, 102, 103], dtype=torch.int32)
    return SimpleNamespace(
        device=torch.device("cpu"),
        input_ids=input_ids,
        position_ids=positions.clone(),
        warmup_done=warmup_done,
        _pre_async_results=SimpleNamespace(next_tokens_tpu=next_tokens),
        _postfwd_fused=True,
        _postfwd_warm_keys=set(),
        _postfwd_stats=[0, 0],
        _postfwd_subst_cache=None,
        _postfwd_fused_out=None,
        _registered_h2d_sources=set(),
        _unfenced_h2d_sources=[],
    )


class TestPostfwdFused:
    def test_fused_prepare_records_warm_key_and_matches_separate(self):
        runner = _make_postfwd_runner(warmup_done=False)
        seq_lens = torch.tensor([9, 10], dtype=torch.int32)
        num_rejected = torch.tensor([1, 0], dtype=torch.int32)
        seq_idx = torch.tensor([0, 1], dtype=torch.int32)
        pos_idx = torch.tensor([0, 0, 0, 1], dtype=torch.int32)
        cur_np = np.array([1, 2], dtype=np.int32)
        pre_np = np.array([0, 1], dtype=np.int32)
        spec_md = SimpleNamespace(
            final_logits_indices=torch.tensor([0, 1, 2, 3], dtype=torch.int32),
            target_logits_indices=torch.tensor([0, 1], dtype=torch.int32),
        )

        # Reference separate execution
        ref_seq, ref_pos = compiled_subtract_num_rejected_tokens(
            seq_lens.clone(),
            runner.position_ids.clone(),
            num_rejected,
            seq_idx,
            pos_idx,
        )
        ref_ids = runner.input_ids.clone()
        ref_ids[1] = 100
        ref_ids[2] = 101
        ref_drafts = compiled_extract_draft_token_ids(
            ref_ids, spec_md.final_logits_indices, spec_md.target_logits_indices
        )

        out_seq = postfwd_fused.prepare(
            runner,
            seq_lens.clone(),
            (num_rejected, seq_idx, pos_idx),
            start_index=0,
            spec_decode_metadata=spec_md,
            subst_indices_pair=(cur_np, pre_np),
            pad_and_stage=_pad_and_stage_substitution_indices,
        )

        assert runner._postfwd_stats == [1, 0]
        assert len(runner._postfwd_warm_keys) == 1
        assert torch.equal(out_seq, ref_seq)
        assert torch.equal(runner.position_ids, ref_pos)
        start_idx, fused_ids, fused_drafts = runner._postfwd_fused_out
        assert start_idx == 0
        assert torch.equal(fused_ids, ref_ids)
        assert torch.equal(fused_drafts, ref_drafts)

    def test_warmed_shape_fuses_after_warmup_done(self):
        runner = _make_postfwd_runner(warmup_done=False)
        seq_lens = torch.tensor([9, 10], dtype=torch.int32)
        num_rejected = torch.tensor([1, 0], dtype=torch.int32)
        seq_idx = torch.tensor([0, 1], dtype=torch.int32)
        pos_idx = torch.tensor([0, 0, 0, 1], dtype=torch.int32)
        cur_np = np.array([1, 2], dtype=np.int32)
        pre_np = np.array([0, 1], dtype=np.int32)
        spec_md = SimpleNamespace(
            final_logits_indices=torch.tensor([0, 1, 2, 3], dtype=torch.int32),
            target_logits_indices=torch.tensor([0, 1], dtype=torch.int32),
        )

        # Warmup call records the shape key.
        postfwd_fused.prepare(
            runner,
            seq_lens.clone(),
            (num_rejected, seq_idx, pos_idx),
            start_index=0,
            spec_decode_metadata=spec_md,
            subst_indices_pair=(cur_np, pre_np),
            pad_and_stage=_pad_and_stage_substitution_indices,
        )
        runner._postfwd_fused_out = None
        runner.warmup_done = True

        # Serving call with the same shapes but different (cur_np, pre_np)
        # must hit the fused path and recompute substitution indices.
        cur_np2 = np.array([1, 2], dtype=np.int32)
        pre_np2 = np.array([2, 3], dtype=np.int32)
        out_seq = postfwd_fused.prepare(
            runner,
            seq_lens.clone(),
            (num_rejected, seq_idx, pos_idx),
            start_index=0,
            spec_decode_metadata=spec_md,
            subst_indices_pair=(cur_np2, pre_np2),
            pad_and_stage=_pad_and_stage_substitution_indices,
        )

        assert runner._postfwd_stats == [2, 0]
        assert out_seq.tolist() == [8, 10]
        assert runner._postfwd_fused_out is not None
        start_idx, fused_ids, fused_drafts = runner._postfwd_fused_out
        assert start_idx == 0
        assert fused_ids.tolist() == [10, 102, 103, 40]
        assert fused_drafts.tolist() == [102, 103]

        # Repeat serving call with identical (cur_np2, pre_np2) must hit the
        # subst_indices cache without calling pad_and_stage and preserve outputs.
        runner._postfwd_fused_out = None
        cache_hit_spy = Mock(
            side_effect=AssertionError("must hit subst_indices cache on repeat indices")
        )
        repeat_seq = postfwd_fused.prepare(
            runner,
            seq_lens.clone(),
            (num_rejected, seq_idx, pos_idx),
            start_index=0,
            spec_decode_metadata=spec_md,
            subst_indices_pair=(cur_np2, pre_np2),
            pad_and_stage=cache_hit_spy,
        )
        cache_hit_spy.assert_not_called()
        assert runner._postfwd_stats == [3, 0]
        assert repeat_seq.tolist() == [8, 10]
        assert runner._postfwd_fused_out is not None
        repeat_start, repeat_ids, repeat_drafts = runner._postfwd_fused_out
        assert repeat_start == 0
        assert repeat_ids.tolist() == [10, 102, 103, 40]
        assert repeat_drafts.tolist() == [102, 103]

        # An unwarmed serving shape must still fall back to separate calls even
        # when _postfwd_warm_keys is non-empty, without staging subst indices.
        runner._postfwd_fused_out = None
        subst_spy = Mock(
            side_effect=AssertionError("must not stage subst indices on unwarmed shape")
        )
        unwarmed_seq = torch.tensor([9, 10, 11], dtype=torch.int32)
        unwarmed_seq_idx = torch.tensor([0, 1, 0], dtype=torch.int32)
        fallback_seq = postfwd_fused.prepare(
            runner,
            unwarmed_seq.clone(),
            (num_rejected, unwarmed_seq_idx, pos_idx),
            start_index=0,
            spec_decode_metadata=spec_md,
            subst_indices_pair=(cur_np2, pre_np2),
            pad_and_stage=subst_spy,
        )
        subst_spy.assert_not_called()
        assert runner._postfwd_stats == [3, 1]
        assert runner._postfwd_fused_out is None
        assert fallback_seq.tolist() == [8, 10, 10]

    @pytest.mark.parametrize("uses_mrope", [False, True])
    def test_prepare_inputs_runs_postfwd_fused_path(self, uses_mrope):
        runner = _make_runner(
            num_computed_tokens=[10, 20],
            prompt_tokens=[8, 16],
            scheduled_tokens=[2, 2],
            token_paddings=[4],
            uses_mrope=uses_mrope,
            pcp_size=1,
            max_num_reqs=2,
        )
        runner._postfwd_fused = True
        runner.scheduler_config.async_scheduling = True
        runner.speculative_config = SimpleNamespace(num_speculative_tokens=1)
        spec_md = SimpleNamespace(
            final_logits_indices=torch.tensor([0, 1, 2, 3], dtype=torch.int32),
            target_logits_indices=torch.tensor([0, 2], dtype=torch.int32),
            draft_token_ids=None,
        )
        runner.spec_decode_manager = SimpleNamespace(
            get_spec_decode_metadata=lambda *_a, **_k: spec_md
        )
        runner._pre_async_results = AsyncPreResults(
            req_ids=["req0", "req1"],
            next_tokens_tpu=torch.tensor([500, 501, 600, 601], dtype=torch.int32),
            request_seq_lens=[],
            discard_sampled_tokens_req_indices=[],
            req_id_to_index_copy={"req0": 0, "req1": 1},
            spec_decode_num_rejected_tokens=torch.tensor([1, 0], dtype=torch.int32),
        )
        runner._prepare_async_token_substitution_indices = lambda *_a, **_k: (
            np.array([1, 3], dtype=np.int32),
            np.array([1, 3], dtype=np.int32),
        )
        sched = _scheduler_output([2, 2])
        sched.scheduled_spec_decode_tokens = {"req0": [0], "req1": [0]}

        TPUModelRunner._prepare_inputs(runner, sched, 0, 2, 2)

        assert runner._attn_metadata_builder_ctx.seq_lens.tolist() == [11, 22]
        if uses_mrope:
            assert runner._postfwd_stats == [0, 0]
            assert runner._postfwd_fused_out is None
            assert runner.position_ids.shape == (3, 4)
            assert runner.position_ids.tolist() == [
                [-1, 0, 2, 3],
                [999, 1000, 1002, 1003],
                [1999, 2000, 2002, 2003],
            ]
        else:
            assert runner._postfwd_stats == [1, 0]
            assert runner.position_ids.tolist() == [9, 10, 20, 21]
            assert runner._postfwd_fused_out is not None
            start_idx, fused_ids, fused_drafts = runner._postfwd_fused_out
            assert start_idx == 0
            assert fused_ids.tolist() == [110, 501, 220, 601]
            assert fused_drafts.tolist() == [501, 601]

    def test_unwarmed_serving_shape_skips_subst_indices_staging(self):
        runner = _make_postfwd_runner(warmup_done=True)
        subst_spy = Mock(
            side_effect=AssertionError("must not stage subst indices on unwarmed shape")
        )

        seq_lens = torch.tensor([9, 10], dtype=torch.int32)
        num_rejected = torch.tensor([1, 0], dtype=torch.int32)
        seq_idx = torch.tensor([0, 1], dtype=torch.int32)
        pos_idx = torch.tensor([0, 0, 0, 1], dtype=torch.int32)
        cur_np = np.array([1, 2], dtype=np.int32)
        pre_np = np.array([0, 1], dtype=np.int32)
        spec_md = SimpleNamespace(
            final_logits_indices=torch.tensor([0, 1, 2, 3], dtype=torch.int32),
            target_logits_indices=torch.tensor([0, 1], dtype=torch.int32),
        )

        out_seq = postfwd_fused.prepare(
            runner,
            seq_lens.clone(),
            (num_rejected, seq_idx, pos_idx),
            start_index=0,
            spec_decode_metadata=spec_md,
            subst_indices_pair=(cur_np, pre_np),
            pad_and_stage=subst_spy,
        )

        subst_spy.assert_not_called()
        assert runner._postfwd_stats == [0, 1]
        assert len(runner._postfwd_warm_keys) == 0
        assert runner._postfwd_fused_out is None
        assert out_seq.tolist() == [8, 10]

    @pytest.mark.parametrize(
        "case",
        [
            "no_spec_metadata",
            "empty_subst_indices",
            "2d_next_tokens",
            "no_pre_async_results",
        ],
    )
    def test_ineligible_inputs_fall_back_to_separate_subtraction(self, case):
        runner = _make_postfwd_runner(warmup_done=False)
        seq_lens = torch.tensor([9, 10], dtype=torch.int32)
        num_rejected = torch.tensor([1, 0], dtype=torch.int32)
        seq_idx = torch.tensor([0, 1], dtype=torch.int32)
        pos_idx = torch.tensor([0, 0, 0, 1], dtype=torch.int32)
        cur_np = np.array([1, 2], dtype=np.int32)
        pre_np = np.array([0, 1], dtype=np.int32)
        spec_md: SimpleNamespace | None = SimpleNamespace(
            final_logits_indices=torch.tensor([0, 1, 2, 3], dtype=torch.int32),
            target_logits_indices=torch.tensor([0, 1], dtype=torch.int32),
        )
        if case == "no_spec_metadata":
            spec_md = None
        elif case == "empty_subst_indices":
            cur_np = np.array([], dtype=np.int32)
            pre_np = np.array([], dtype=np.int32)
        elif case == "2d_next_tokens":
            runner._pre_async_results = SimpleNamespace(
                next_tokens_tpu=torch.zeros((2, 2), dtype=torch.int32)
            )
        elif case == "no_pre_async_results":
            runner._pre_async_results = None

        ref_seq, ref_pos = compiled_subtract_num_rejected_tokens(
            seq_lens.clone(),
            runner.position_ids.clone(),
            num_rejected,
            seq_idx,
            pos_idx,
        )
        subst_spy = Mock(
            side_effect=AssertionError("must not stage subst indices when ineligible")
        )

        out_seq = postfwd_fused.prepare(
            runner,
            seq_lens.clone(),
            (num_rejected, seq_idx, pos_idx),
            start_index=0,
            spec_decode_metadata=spec_md,
            subst_indices_pair=(cur_np, pre_np),
            pad_and_stage=subst_spy,
        )

        subst_spy.assert_not_called()
        assert runner._postfwd_stats == [0, 1]
        assert len(runner._postfwd_warm_keys) == 0
        assert runner._postfwd_fused_out is None
        assert torch.equal(out_seq, ref_seq)
        assert torch.equal(runner.position_ids, ref_pos)

    def test_execute_model_consumes_postfwd_fused_out_handoff(self, monkeypatch):
        fused_ids = torch.tensor([10, 100, 101, 40], dtype=torch.int32)
        fused_drafts = torch.tensor([100, 101], dtype=torch.int32)
        spec_md = SimpleNamespace(
            draft_token_ids=None,
            final_logits_indices=torch.tensor([0, 1, 2, 3], dtype=torch.int32),
            target_logits_indices=torch.tensor([0, 1], dtype=torch.int32),
        )

        subst_spy = Mock(
            side_effect=AssertionError("must not re-run substitution when fused")
        )
        extract_spy = Mock(
            side_effect=AssertionError("must not re-run draft extract when fused")
        )
        monkeypatch.setattr(tr, "compiled_extract_draft_token_ids", extract_spy)
        monkeypatch.setattr(tr, "has_kv_transfer_group", lambda: False)
        monkeypatch.setattr(
            tr,
            "model_hooks",
            lambda _r: SimpleNamespace(
                try_forward=lambda _r, _inp: (
                    torch.zeros((2, 4)),
                    None,
                )
            ),
        )

        captured_input_ids: list[torch.Tensor] = []

        def fake_prepare_inputs(_so, start_idx, _nd, _nw):
            runner._postfwd_fused_out = (start_idx, fused_ids, fused_drafts)
            return (
                {},
                torch.tensor([0, 1], dtype=torch.int32),
                2,
                1,
                1,
                np.array([1, 2], dtype=np.int32),
                np.array([0, 1], dtype=np.int32),
                spec_md,
                None,
                None,
            )

        class _StopAfterForward(Exception):
            pass

        def fake_get_model_inputs(input_ids, *_a, **_k):
            captured_input_ids.append(input_ids)
            raise _StopAfterForward()

        monkeypatch.setattr(tr.moe_routing_counts, "write", lambda: None)
        monkeypatch.setattr(tr, "set_forward_context", lambda *_a, **_k: nullcontext())
        monkeypatch.setattr(tr.dist_utils, "get_raiden_inline_load", lambda: False)

        runner = SimpleNamespace(
            execute_model_state=None,
            _adaptive_verification=None,
            _update_states=Mock(),
            _mtp_prefill_only=False,
            pcp_manager=None,
            supports_mm_inputs=False,
            model_adapter=None,
            phase_based_profiler=False,
            _pp_handoff=None,
            _count_input_chunks=Mock(return_value=(1, 1)),
            _any_decode=Mock(return_value=True),
            _dp_local_prompt_logprob_rows=Mock(return_value=0),
            _dp_coordinated_step=Mock(return_value=(None, 1)),
            _readmit_trimmed_drafts=Mock(return_value=None),
            _greedy_top_tokens_this_step=Mock(return_value=False),
            _distributed_sampling_step_eligible=Mock(return_value=False),
            vllm_config=SimpleNamespace(),
            maybe_setup_kv_connector=Mock(),
            _maybe_log_step_buckets=Mock(),
            input_batch=SimpleNamespace(
                num_reqs=1,
                req_ids=["r0"],
            ),
            scheduler_config=SimpleNamespace(async_scheduling=True),
            speculative_config=SimpleNamespace(num_speculative_tokens=2),
            model_config=SimpleNamespace(is_multimodal_model=False),
            parallel_config=SimpleNamespace(
                data_parallel_size=1,
                pipeline_parallel_size=1,
            ),
            _pp_is_first=True,
            _pp_is_last=True,
            _stage_timing=SimpleNamespace(
                stage=lambda _name: nullcontext(),
                host_stage=lambda _name: nullcontext(),
            ),
            _reorder_batch_for_rpa=Mock(return_value=(1, 1)),
            _dp_target_bucket=None,
            _prepare_inputs=fake_prepare_inputs,
            _flush_mamba_state_seed_copies=Mock(),
            _reset_read_offsets_for_new_requests=Mock(),
            _apply_async_token_substitution=subst_spy,
            _get_model_inputs=fake_get_model_inputs,
            _record_input_staging_fence=Mock(),
            _wait_input_staging_fence=Mock(),
            _mamba_state_indices_this_chunk=None,
            _routed_experts=None,
            _token_lookback=None,
            _postfwd_fused=True,
            _postfwd_fused_out=None,
            _is_async_drafter=False,
            is_pooling_model=False,
            input_ids=torch.tensor([10, -1, -1, 40], dtype=torch.int32),
            position_ids=torch.tensor([5, 6, 7, 8], dtype=torch.int32),
            inputs_embeds=None,
            lora_config=None,
            _pre_async_results=None,
            _unmap_disjoint_async_results=Mock(),
        )
        sched_out = SimpleNamespace(
            total_num_scheduled_tokens=4,
            num_scheduled_tokens={"r0": 4},
            finished_req_ids=set(),
            scheduled_new_reqs=[],
            scheduled_cached_reqs=SimpleNamespace(req_ids=[]),
            scheduled_encoder_inputs={},
        )

        # Run execute_model through the _postfwd_fused_out handoff into forward.
        with suppress(_StopAfterForward):
            TPUModelRunner.execute_model(runner, sched_out, None)
        subst_spy.assert_not_called()
        extract_spy.assert_not_called()
        assert captured_input_ids == [fused_ids]
        assert spec_md.draft_token_ids is fused_drafts
        assert runner._postfwd_fused_out is None

    def test_precompile_async_spec_glue_respects_postfwd_fused(self, monkeypatch):
        unpacked_shapes: list[tuple[tuple[int, ...], tuple[int, ...]]] = []
        packed_calls: list[int] = []

        def fake_unpacked(seq_lens, positions, _nr, _si, _pi):
            unpacked_shapes.append((tuple(seq_lens.shape), tuple(positions.shape)))
            return seq_lens, positions

        def fake_packed(packed, num_seq, _nr, _si, _pi):
            packed_calls.append(num_seq)
            return packed[:num_seq], packed[num_seq:]

        monkeypatch.setattr(tr, "compiled_subtract_num_rejected_tokens", fake_unpacked)
        monkeypatch.setattr(tr, "compiled_subtract_rejected_packed", fake_packed)
        monkeypatch.setattr(
            tr,
            "compiled_extract_draft_token_ids",
            lambda inp, li, tli: inp[: li.shape[0]],
        )
        monkeypatch.setattr(tr, "synchronize_tensors", lambda _x: None)
        monkeypatch.setattr(tr, "_rotate_precompile_sweep", lambda items, _tag: items)

        def _make_runner(postfwd_fused: bool):
            return SimpleNamespace(
                scheduler_config=SimpleNamespace(async_scheduling=True),
                _is_async_drafter=True,
                _async_spec_glue_shapes=lambda: ([(16, 4)], [(16, 4)]),
                _async_spec_source_rows=lambda: 4,
                device=torch.device("cpu"),
                _precompile_timed=lambda _name: nullcontext(),
                uses_mrope=False,
                _postfwd_fused=postfwd_fused,
                _token_lookback=None,
            )

        TPUModelRunner._precompile_async_spec_glue(_make_runner(postfwd_fused=True))
        assert unpacked_shapes == [((4,), (16,))]
        assert packed_calls == []

        unpacked_shapes.clear()
        TPUModelRunner._precompile_async_spec_glue(_make_runner(postfwd_fused=False))
        assert unpacked_shapes == []
        assert packed_calls == [4]


class TestL6SeedSpec:
    def _make_mamba_runner(self, *, seed_spec: bool):
        bt = torch.tensor(
            [
                [10, 11, 12],  # r_cross: block 0->10, block 1->11, block 2->12
                [20, 21, 22],  # r_stay:  block 0->20, block 1->21, block 2->22
            ],
            dtype=torch.int32,
        )
        raw_buf = torch.zeros((32, 4), dtype=torch.float32)
        staged_pairs: list[list[tuple[int, int]]] = []

        runner = SimpleNamespace(
            _l6_seed_spec=seed_spec,
            _seedspec_pending={},
            _mamba_copy_plan=[(0, [raw_buf])],
            _mamba_state_pos={"r_cross": 0, "r_stay": 0},
            _mamba_ckpt_window=4,
            _mamba_offset_seeded={"r_cross", "r_stay"},
            mamba_slot_read_offsets=torch.zeros(32, dtype=torch.int32),
            _pool_block_split=1,
            _two_slot_ckpts=False,
            requests={"r_cross": object(), "r_stay": object()},
            _mamba_column_stride=lambda: 16,
            input_batch=SimpleNamespace(
                req_ids=["r_cross", "r_stay"],
                num_computed_tokens_cpu=np.array([15, 15], dtype=np.int32),
                block_table=[SimpleNamespace(get_cpu_tensor=lambda: bt)],
            ),
            scheduler_config=SimpleNamespace(async_scheduling=True),
            speculative_config=SimpleNamespace(num_speculative_tokens=3),
            _pre_async_results=None,
            _pending_mamba_state_copies=[],
            _pending_mamba_seed_copies=[],
            _pending_mamba_offset_copies=[],
            _pending_mamba_spec_dsts=[],
            _spec_seed_sources=lambda _s, _c, _n: (
                torch.zeros(len(_s), dtype=torch.int32),
                None,
            ),
            _expand_pool_split=lambda s, d: (s, d),
            _pad_to_bucket=lambda xs, pad=0: xs,
            _pad_dev_to_bucket=lambda t: t,
        )
        # Capture staged block pairs via monkeypatching or inspecting _pending_*
        runner._staged_pairs = staged_pairs
        return runner

    def test_collect_mamba_state_seed_copies_multistep_cross_and_stay_parity(
        self, monkeypatch
    ):
        l6_seedspec._reset_for_tests()
        monkeypatch.setattr(
            tr.model_features,
            "current",
            lambda: SimpleNamespace(spec_seed_rows_compiled=False),
        )
        monkeypatch.setattr(
            tr,
            "stage_h2d_upload",
            lambda _r, t: t,
        )

        # Step 1: drafts=3, computed=15, scheduled=4 => end_position=18 (col 1),
        # end_position - drafts = 15 (col 0).
        # r_cross: 4 valid tokens (0 rejected) => true end=18 (crosses 0 -> 1).
        # r_stay:  1 valid token  (3 rejected) => true end=15 (stays in 0).
        sampled_step1 = torch.tensor(
            [
                [1, 2, 3, 4],
                [5, INVALID_TOKEN_ID, INVALID_TOKEN_ID, INVALID_TOKEN_ID],
            ],
            dtype=torch.int32,
        )

        def make_prev(sampled_tensor):
            waits = [0]

            def wait_for_copy():
                waits[0] += 1
                return sampled_tensor

            return SimpleNamespace(
                req_id_to_index_copy={"r_cross": 0, "r_stay": 1},
                num_draft_per_req={0: 3, 1: 3},
                copy_state=SimpleNamespace(
                    chunks_cpu=[sampled_tensor], completed=False
                ),
                wait_for_copy=wait_for_copy,
                waits=waits,
            )

        stock = self._make_mamba_runner(seed_spec=False)
        spec = self._make_mamba_runner(seed_spec=True)

        prev1_stock = make_prev(sampled_step1)
        prev1_spec = make_prev(sampled_step1)
        stock._pre_async_results = prev1_stock
        spec._pre_async_results = prev1_spec

        sched1 = SimpleNamespace(num_scheduled_tokens={"r_cross": 4, "r_stay": 4})

        # Step 1: stock waits and seeds only r_cross (block 11);
        # spec does NOT wait on Step 1 and speculatively seeds both (11, 21).
        TPUModelRunner._collect_mamba_state_seed_copies(stock, sched1, 0, 2)
        TPUModelRunner._collect_mamba_state_seed_copies(spec, sched1, 0, 2)

        assert prev1_stock.waits[0] == 1
        assert prev1_spec.waits[0] == 0
        assert stock._mamba_state_pos == {"r_cross": 1, "r_stay": 0}
        assert spec._mamba_state_pos == {"r_cross": 1, "r_stay": 1}
        assert stock._pending_mamba_state_copies[0][2].tolist() == [11]
        assert spec._pending_mamba_state_copies[0][2].tolist() == [11, 21]

        # Step 2: new previous results object (Step 1 copy now resolved).
        # r_cross advances within col 1 (computed=19, scheduled=4 => end=22, col 1).
        # r_stay truly crosses 0 -> 1 (computed=16, scheduled=4 => end=19, col 1,
        # and no drafts in prev2 so deterministic crossing).
        stock._pending_mamba_state_copies.clear()
        spec._pending_mamba_state_copies.clear()
        stock.input_batch.num_computed_tokens_cpu = np.array([19, 16], dtype=np.int32)
        spec.input_batch.num_computed_tokens_cpu = np.array([19, 16], dtype=np.int32)
        prev2 = SimpleNamespace(
            req_id_to_index_copy={},
            num_draft_per_req={},
            copy_state=None,
            wait_for_copy=lambda: None,
        )
        stock._pre_async_results = prev2
        spec._pre_async_results = prev2
        sched2 = SimpleNamespace(num_scheduled_tokens={"r_cross": 4, "r_stay": 4})

        TPUModelRunner._collect_mamba_state_seed_copies(stock, sched2, 0, 2)
        TPUModelRunner._collect_mamba_state_seed_copies(spec, sched2, 0, 2)

        # After Step 2 resolution, both runners match identically on state pos
        # and on the real crossing seed copy for r_stay (dst block 21)!
        assert stock._mamba_state_pos == {"r_cross": 1, "r_stay": 1}
        assert spec._mamba_state_pos == {"r_cross": 1, "r_stay": 1}
        assert stock._pending_mamba_state_copies[0][2].tolist() == [21]
        assert spec._pending_mamba_state_copies[0][2].tolist() == [21]
        assert l6_seedspec.STATS["cross"] == 1
        assert l6_seedspec.STATS["stay"] == 1

        # Step 3: stage speculative crossings across col 1 -> 2 for both reqs.
        # Then exercise settle() by running a second collect with the same
        # previous object (before previous advances) on r_stay, and exercise
        # the drop branch by popping r_cross's _mamba_state_pos (as
        # _update_states does on preemption) and rescheduling r_cross with a
        # smaller computed position on the next step.
        stock._pending_mamba_state_copies.clear()
        spec._pending_mamba_state_copies.clear()
        stock.input_batch.num_computed_tokens_cpu = np.array([31, 31], dtype=np.int32)
        spec.input_batch.num_computed_tokens_cpu = np.array([31, 31], dtype=np.int32)
        prev3_stock = make_prev(sampled_step1)
        prev3_spec = make_prev(sampled_step1)
        stock._pre_async_results = prev3_stock
        spec._pre_async_results = prev3_spec
        sched3 = SimpleNamespace(num_scheduled_tokens={"r_cross": 4, "r_stay": 4})

        TPUModelRunner._collect_mamba_state_seed_copies(stock, sched3, 0, 2)
        TPUModelRunner._collect_mamba_state_seed_copies(spec, sched3, 0, 2)
        assert prev3_spec.waits[0] == 0
        assert set(spec._seedspec_pending) == {"r_cross", "r_stay"}

        # Second collect with the same previous object triggers settle() on r_stay.
        stock._pending_mamba_state_copies.clear()
        spec._pending_mamba_state_copies.clear()
        sched3_settle = SimpleNamespace(
            num_scheduled_tokens={"r_cross": 4, "r_stay": 1}
        )
        TPUModelRunner._collect_mamba_state_seed_copies(stock, sched3_settle, 1, 1)
        TPUModelRunner._collect_mamba_state_seed_copies(spec, sched3_settle, 1, 1)
        assert l6_seedspec.STATS["rsync"] == 1
        assert l6_seedspec.STATS["stay"] == 2
        assert prev3_spec.waits[0] == 1
        assert spec._mamba_state_pos["r_stay"] == stock._mamba_state_pos["r_stay"]
        assert (
            spec._pending_mamba_state_copies == stock._pending_mamba_state_copies == []
        )

        # Preempt r_cross (pop _mamba_state_pos) and resume it on Step 4 with a
        # smaller computed=16 (col 0 -> col 1 crossing). The stale pending entry
        # for r_cross must be dropped instead of overwriting _mamba_state_pos.
        stock._mamba_state_pos.pop("r_cross")
        spec._mamba_state_pos.pop("r_cross")
        stock._pending_mamba_state_copies.clear()
        spec._pending_mamba_state_copies.clear()
        stock.input_batch.num_computed_tokens_cpu = np.array([15, 32], dtype=np.int32)
        spec.input_batch.num_computed_tokens_cpu = np.array([15, 32], dtype=np.int32)
        prev4 = SimpleNamespace(
            req_id_to_index_copy={},
            num_draft_per_req={},
            copy_state=None,
            wait_for_copy=lambda: None,
        )
        stock._pre_async_results = prev4
        spec._pre_async_results = prev4
        sched4 = SimpleNamespace(num_scheduled_tokens={"r_cross": 4, "r_stay": 1})

        TPUModelRunner._collect_mamba_state_seed_copies(stock, sched4, 0, 2)
        TPUModelRunner._collect_mamba_state_seed_copies(spec, sched4, 0, 2)
        assert l6_seedspec.STATS["drop"] == 1
        assert spec._mamba_state_pos == stock._mamba_state_pos
        assert (
            spec._pending_mamba_state_copies[0][2].tolist()
            == stock._pending_mamba_state_copies[0][2].tolist()
        )
        assert l6_seedspec.STATS["cross"] == 1
        assert l6_seedspec.STATS["stay"] == 2

    @pytest.mark.parametrize(
        "case",
        [
            "multi_chunk_copy_state",
            "no_read_offsets",
            "non_windowed_ckpt",
            "multi_block_jump",
            "first_block_low_negative",
            "non_canonical_state_pos",
            "sampled_cpu_already_materialized",
        ],
    )
    def test_edge_rejection_guards_fall_back_to_wait_and_match_stock(
        self, monkeypatch, case
    ):
        l6_seedspec._reset_for_tests()
        monkeypatch.setattr(
            tr.model_features,
            "current",
            lambda: SimpleNamespace(spec_seed_rows_compiled=False),
        )
        monkeypatch.setattr(tr, "stage_h2d_upload", lambda _r, t: t)

        stock = self._make_mamba_runner(seed_spec=False)
        spec = self._make_mamba_runner(seed_spec=True)

        sampled = torch.tensor(
            [
                [1, 2, 3, 4],
                [5, INVALID_TOKEN_ID, INVALID_TOKEN_ID, INVALID_TOKEN_ID],
            ],
            dtype=torch.int32,
        )
        drafts = {0: 3, 1: 3}
        chunks_cpu = [sampled]
        sched = SimpleNamespace(num_scheduled_tokens={"r_cross": 4, "r_stay": 4})

        if case == "multi_chunk_copy_state":
            chunks_cpu = [sampled, sampled]
        elif case == "no_read_offsets":
            stock.mamba_slot_read_offsets = None
            spec.mamba_slot_read_offsets = None
        elif case == "non_windowed_ckpt":
            stock._mamba_ckpt_window = 1
            spec._mamba_ckpt_window = 1
        elif case == "multi_block_jump":
            # col_stride=4, computed=5, scheduled=4, drafts=5 => end=8 (high=2),
            # end - drafts = 3 (low=0), so high != low + 1.
            sampled = torch.tensor(
                [
                    [
                        1,
                        2,
                        INVALID_TOKEN_ID,
                        INVALID_TOKEN_ID,
                        INVALID_TOKEN_ID,
                        INVALID_TOKEN_ID,
                    ],
                    [
                        5,
                        INVALID_TOKEN_ID,
                        INVALID_TOKEN_ID,
                        INVALID_TOKEN_ID,
                        INVALID_TOKEN_ID,
                        INVALID_TOKEN_ID,
                    ],
                ],
                dtype=torch.int32,
            )
            chunks_cpu = [sampled]
            drafts = {0: 5, 1: 5}
            for r in (stock, spec):
                r._mamba_column_stride = lambda: 4
                r.input_batch.num_computed_tokens_cpu = np.array([5, 5], dtype=np.int32)
        elif case == "first_block_low_negative":
            # col_stride=16, computed=1, scheduled=2, drafts=3 => end=2 (high=0),
            # end - drafts = -1 (low=-1); set _mamba_state_pos == -1 so only
            # low < 0 rejects edge().
            sched = SimpleNamespace(num_scheduled_tokens={"r_cross": 2, "r_stay": 1})
            drafts = {0: 3}
            for r in (stock, spec):
                r._mamba_state_pos = {"r_cross": -1, "r_stay": 0}
                r.input_batch.num_computed_tokens_cpu = np.array([1, 1], dtype=np.int32)
        elif case == "non_canonical_state_pos":
            # Resumed request without _mamba_state_pos entry fails != low guard.
            sched = SimpleNamespace(num_scheduled_tokens={"r_cross": 4, "r_stay": 1})
            drafts = {0: 3}
            for r in (stock, spec):
                r._mamba_state_pos.pop("r_cross")
                r.input_batch.num_computed_tokens_cpu = np.array(
                    [15, 1], dtype=np.int32
                )
        elif case == "sampled_cpu_already_materialized":
            # Row 0 (r_cross) falls back to wait_for_copy() via non-canonical
            # state pos; row 1 (r_stay) is otherwise edge-eligible (0 -> 1) but
            # must NOT stage via edge() because sampled_cpu is already fetched.
            for r in (stock, spec):
                r._mamba_state_pos.pop("r_cross")

        def make_prev():
            waits = [0]

            def wait_for_copy():
                waits[0] += 1
                return sampled

            return SimpleNamespace(
                req_id_to_index_copy={"r_cross": 0, "r_stay": 1},
                num_draft_per_req=drafts,
                copy_state=SimpleNamespace(chunks_cpu=chunks_cpu, completed=False),
                wait_for_copy=wait_for_copy,
                waits=waits,
            )

        prev_stock = make_prev()
        prev_spec = make_prev()
        stock._pre_async_results = prev_stock
        spec._pre_async_results = prev_spec

        TPUModelRunner._collect_mamba_state_seed_copies(stock, sched, 0, 2)
        TPUModelRunner._collect_mamba_state_seed_copies(spec, sched, 0, 2)

        assert prev_stock.waits[0] == 1
        assert prev_spec.waits[0] == 1
        assert spec._seedspec_pending == {}
        assert l6_seedspec.STATS["spec"] == 0
        assert spec._mamba_state_pos == stock._mamba_state_pos
        assert len(spec._pending_mamba_state_copies) == len(
            stock._pending_mamba_state_copies
        )
        for (_, spec_src, spec_dst), (_, stock_src, stock_dst) in zip(
            spec._pending_mamba_state_copies, stock._pending_mamba_state_copies
        ):
            assert torch.equal(spec_src, stock_src)
            assert torch.equal(spec_dst, stock_dst)
