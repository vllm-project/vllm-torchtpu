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
"""CPU unit tests for high-concurrency runner optimizations."""

from __future__ import annotations

import gc
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from vllm.sampling_params import SamplingParams

from vllm_torchtpu.layers.core.sequence_layout import (
    SequenceLayoutDescriptor,
    SequenceLayoutKind,
    SequenceLayoutPlan,
)
from vllm_torchtpu.runner import (
    gc_worker,
    hostdiet,
    l6_seedspec,
    newreq_refresh,
    step_buckets,
)
from vllm_torchtpu.runner.stage_timing import RunnerStageTiming
from vllm_torchtpu.runner.tpu_runner import (
    TPUModelRunner,
    _pad_and_stage_substitution_indices,
    _reqvec_batched_arange,
    _substitute_placeholder_token,
)
from vllm_torchtpu.runner.tpu_runner_async_output import (
    INVALID_TOKEN_ID,
    extract_draft_token_ids,
    subtract_num_rejected_tokens,
    subtract_substitute_extract,
)
from vllm_torchtpu.runner.vllm_v1.sample.logits_processor import LogitsProcessors
from vllm_torchtpu.runner.vllm_v1.worker.gpu_input_batch import (
    CachedRequestState,
    InputBatch,
)


class TestGcWorker:
    def test_untrack_int_list_and_lockstep_policy(self, monkeypatch):
        saved_thresh = gc.get_threshold()
        gc_worker._reset_for_tests()
        try:
            ints = [1, 2, 3, 4]
            mixed = [1, "x"]
            assert gc_worker.untrack_int_list(ints) is True
            assert gc.is_tracked(ints) is False
            assert gc_worker.untrack_int_list(mixed) is False
            assert gc.is_tracked(mixed) is True

            # LOG-only mode installs counters without changing threshold.
            monkeypatch.setenv("VLLM_TPU_GC_WORKER", "0")
            monkeypatch.setenv("VLLM_TPU_GC_WORKER_LOG", "1")
            line = gc_worker.start(
                SimpleNamespace(
                    rank=2,
                    local_rank=2,
                    scheduler_config=SimpleNamespace(async_scheduling=True),
                )
            )
            assert line is not None and "policy=0" in line
            assert gc.get_threshold() == saved_thresh
            gc_worker._reset_for_tests()

            # Policy mode freezes, raises gen-2 threshold, untracks token lists,
            # and runs scheduled gen-2 GC every N steps.
            monkeypatch.setenv("VLLM_TPU_GC_WORKER", "3")
            monkeypatch.setenv("VLLM_TPU_GC_GEN2_THRESHOLD", "2500")
            line2 = gc_worker.start(
                SimpleNamespace(
                    rank=0,
                    local_rank=0,
                    scheduler_config=SimpleNamespace(async_scheduling=True),
                )
            )
            assert line2 is not None and "policy=1" in line2
            assert gc.get_threshold()[2] == 2500

            p_list = [10, 20, 30]
            o_list = [40, 50]
            reqs = {
                "r1": SimpleNamespace(prompt_token_ids=p_list, output_token_ids=o_list)
            }
            sched_out = SimpleNamespace(
                scheduled_new_reqs=[SimpleNamespace(req_id="r1")],
                scheduled_cached_reqs=SimpleNamespace(),
            )
            gc_worker.untrack_new(reqs, sched_out)
            assert gc.is_tracked(p_list) is False
            assert gc.is_tracked(o_list) is False
            assert gc_worker._W.untracked == 2

            gc_worker.step_wait()
            gc_worker.step_wait()
            assert gc_worker._W.scheduled == 0
            gc_worker.step_wait()
            assert gc_worker._W.scheduled == 1
        finally:
            gc_worker._reset_for_tests()
            gc.set_threshold(*saved_thresh)

    def test_sync_scheduling_leaves_gc_policy_off(self, monkeypatch):
        saved_thresh = gc.get_threshold()
        gc_worker._reset_for_tests()
        try:
            sync_worker = SimpleNamespace(
                rank=0,
                local_rank=0,
                scheduler_config=SimpleNamespace(async_scheduling=False),
            )
            monkeypatch.setenv("VLLM_TPU_GC_WORKER", "4")
            monkeypatch.setenv("VLLM_TPU_GC_WORKER_LOG", "0")
            assert gc_worker.start(sync_worker) is None
            assert gc.get_threshold() == saved_thresh
            assert gc_worker._callback not in gc.callbacks
            assert gc_worker._W.started is False

            monkeypatch.setenv("VLLM_TPU_GC_WORKER", "0")
            monkeypatch.setenv("VLLM_TPU_GC_WORKER_LOG", "1")
            assert gc_worker.start(sync_worker) is None
            assert gc.get_threshold() == saved_thresh
            assert gc_worker._callback not in gc.callbacks
            assert gc_worker._W.started is False
        finally:
            gc_worker._reset_for_tests()
            gc.set_threshold(*saved_thresh)


class TestHostdiet:
    def test_stage_cpu_skips_tpu_events(self, monkeypatch):
        hostdiet._reset_for_tests()
        monkeypatch.setenv("VLLM_TPU_HD_STAGE_CPU", "1")
        monkeypatch.setattr(
            "vllm_torchtpu.runner.stage_timing.TpuEvent",
            lambda *a, **kw: (_ for _ in ()).throw(AssertionError("TpuEvent called")),
        )
        st = RunnerStageTiming(rank=0)
        with st.stage("forward"):
            pass
        cpu, dev = st.take_samples()
        assert len(cpu) == 1 and cpu[0][1] == "forward"
        assert dev == []
        assert hostdiet._S.counts.get("stage_cpu") == 1
        hostdiet._reset_for_tests()

    @pytest.mark.parametrize("packed_sliced", [False, True])
    def test_reqvec_substitution_and_rejected_index_parity(
        self, monkeypatch, packed_sliced
    ):
        hostdiet._reset_for_tests()
        num_reqs = 56
        req_ids = [f"r{i}" for i in range(num_reqs)]
        copy_map = {f"r{i}": i * 2 for i in range(0, num_reqs, 2)}
        n_sched = np.array([(i % 4) + 1 for i in range(num_reqs)], dtype=np.int32)
        total_toks = int(n_sched.sum())

        if packed_sliced:
            perm = np.roll(np.arange(total_toks, dtype=np.int32)[::-1], 7)
            tok_slice = slice(13, total_toks - 17)
            local_toks = tok_slice.stop - tok_slice.start
        else:
            perm = None
            tok_slice = slice(0, total_toks)
            local_toks = total_toks

        plan = SequenceLayoutPlan(
            descriptor=SequenceLayoutDescriptor(kind=SequenceLayoutKind.ALL),
            global_num_tokens=total_toks,
            global_padded_num_tokens=total_toks + 8,
            local_num_tokens=local_toks,
            local_padded_num_tokens=local_toks + 8,
            token_slice=tok_slice,
            logits_indices_cpu=torch.zeros(num_reqs, dtype=torch.int32),
            _request_major_to_packed_token_indices=perm,
        )
        runner = object.__new__(TPUModelRunner)
        runner.input_batch = SimpleNamespace(req_ids=req_ids)
        runner.speculative_config = SimpleNamespace(num_speculative_tokens=3)
        runner.pcp_manager = None
        runner._last_sequence_layout_plan = plan
        runner._pre_async_results = SimpleNamespace(
            req_id_to_index_copy=copy_map,
            spec_decode_num_rejected_tokens=torch.zeros(1),
        )

        # Compare stock vs REQVEC for _prepare_async_token_substitution_indices.
        monkeypatch.setenv("VLLM_TPU_HD_REQVEC", "0")
        stock_cur, stock_src = runner._prepare_async_token_substitution_indices(
            0, num_reqs, n_sched
        )
        monkeypatch.setenv("VLLM_TPU_HD_REQVEC", "1")
        fast_cur, fast_src = runner._prepare_async_token_substitution_indices(
            0, num_reqs, n_sched
        )
        assert np.array_equal(fast_cur, stock_cur)
        assert np.array_equal(fast_src, stock_src)
        assert hostdiet._S.counts.get("reqvec_subst") == 1

        # Compare stock vs REQVEC for _hd_rejected_index.
        stock_seq = np.full(64, -1, dtype=np.int32)
        stock_pos = np.full(total_toks + 8, -1, dtype=np.int32)
        acc = 0
        for i in range(num_reqs):
            pos = copy_map.get(req_ids[i])
            if pos is not None:
                stock_seq[i] = pos
                stock_pos[acc : acc + int(n_sched[i])] = pos
            acc += int(n_sched[i])

        fast_seq = np.full(64, -1, dtype=np.int32)
        fast_pos = np.full(total_toks + 8, -1, dtype=np.int32)
        assert runner._hd_rejected_index(fast_seq, fast_pos, 0, num_reqs, n_sched)
        assert np.array_equal(fast_seq, stock_seq)
        assert np.array_equal(fast_pos, stock_pos)
        hostdiet._reset_for_tests()

    def test_reqvec_batched_arange_parity(self):
        num_reqs = hostdiet.REQVEC_MIN_REQS + 16
        # Mixed counts including zeros, single-token decode, and multi-token prefill.
        counts = np.array(
            [0 if i % 5 == 0 else (i % 7) + 1 for i in range(num_reqs)],
            dtype=np.int32,
        )
        arange_np = np.arange(32, dtype=np.int32)
        stock = np.concatenate([arange_np[:n] for n in counts])
        fast = _reqvec_batched_arange(counts, arange_np.dtype)
        assert fast.dtype == stock.dtype
        assert np.array_equal(fast, stock)

        zeros = np.zeros(num_reqs, dtype=np.int32)
        stock_zero = np.concatenate([arange_np[:n] for n in zeros])
        fast_zero = _reqvec_batched_arange(zeros, arange_np.dtype)
        assert fast_zero.dtype == stock_zero.dtype
        assert np.array_equal(fast_zero, stock_zero)

    def test_reqvec_modify_prev_results_parity(self, monkeypatch):
        hostdiet._reset_for_tests()
        num_reqs = 52
        max_len = 32
        max_gen = 4

        def _run(reqvec_val: str):
            monkeypatch.setenv("VLLM_TPU_HD_REQVEC", reqvec_val)
            sampled = torch.full(
                (num_reqs, max_gen), INVALID_TOKEN_ID, dtype=torch.int32
            )
            req_states = []
            req_id_to_idx = {}
            num_tokens_no_spec = np.zeros(num_reqs, dtype=np.int32)
            token_ids_cpu = np.zeros((num_reqs, max_len), dtype=np.int32)
            num_draft = {}
            for i in range(num_reqs):
                n_keep = (i % max_gen) + 1
                sampled[i, :n_keep] = torch.arange(100 + i * 10, 100 + i * 10 + n_keep)
                st = SimpleNamespace(output_token_ids=[1, 2, -1, -1, -1, -1])
                req_states.append((i, st, 10, f"r{i}"))
                req_id_to_idx[f"r{i}"] = i
                num_tokens_no_spec[i] = 10
                num_draft[i] = max_gen - 1

            runner = object.__new__(TPUModelRunner)
            runner.input_batch = SimpleNamespace(
                req_id_to_index=req_id_to_idx,
                num_tokens_no_spec=num_tokens_no_spec,
                token_ids_cpu=token_ids_cpu,
            )
            runner._pre_async_results = SimpleNamespace(
                req_ids=[f"r{i}" for i in range(num_reqs)],
                request_seq_lens=req_states,
                discard_sampled_tokens_req_indices=[3],
                num_draft_per_req=num_draft,
                wait_for_copy=lambda: sampled,
            )
            runner._modify_prev_results()
            return (
                [s.output_token_ids for _, s, _, _ in req_states],
                num_tokens_no_spec,
                token_ids_cpu,
            )

        out_stock = _run("0")
        out_fast = _run("1")
        assert out_fast[0] == out_stock[0]
        assert np.array_equal(out_fast[1], out_stock[1])
        assert np.array_equal(out_fast[2], out_stock[2])
        assert hostdiet._S.counts.get("reqvec_commit") == 1
        hostdiet._reset_for_tests()


class TestL6SeedSpec:
    def test_canonical_edge_defers_wait_and_resolves_cross_and_stay(self, monkeypatch):
        l6_seedspec._reset_for_tests()
        monkeypatch.setenv("VLLM_TPU_L6_SEED_SPEC", "1")
        wait_calls = []

        class _FakePrev:
            def __init__(self, sampled, chunks=1):
                self.copy_state = SimpleNamespace(
                    completed=True, chunks_cpu=[sampled] * chunks
                )
                self._sampled = sampled

            def wait_for_copy(self):
                wait_calls.append(1)
                return self._sampled

        # Row 0 accepts all 4 tokens (crosses into col 1); row 1 accepts 1 (stays 0).
        sampled = torch.tensor(
            [
                [10, 11, 12, 13],
                [20, INVALID_TOKEN_ID, INVALID_TOKEN_ID, INVALID_TOKEN_ID],
            ],
            dtype=torch.int32,
        )
        prev = _FakePrev(sampled)
        runner = SimpleNamespace(
            mamba_slot_read_offsets=torch.zeros(4, dtype=torch.int32),
            _mamba_ckpt_window=4,
            _mamba_state_pos={"r_cross": 0, "r_stay": 0, "r_drop": 0},
            requests={"r_cross": object(), "r_stay": object(), "r_drop": object()},
        )

        # Multi-chunk previous copy declines speculative path.
        multi_chunk = _FakePrev(sampled, chunks=2)
        assert l6_seedspec.edge(runner, "r_cross", multi_chunk, 0, 3, 17, 16) is False

        # Canonical edge: stride=16, drafts=3, end_position=17 -> low=0, high=1.
        assert l6_seedspec.edge(runner, "r_cross", prev, 0, 3, 17, 16) is True
        assert l6_seedspec.edge(runner, "r_stay", prev, 1, 3, 17, 16) is True
        assert l6_seedspec.edge(runner, "r_drop", prev, 0, 3, 17, 16) is True
        assert wait_calls == []
        assert l6_seedspec.STATS["spec"] == 3

        # Collector sets optimistic column 1; r_drop finishes before resolve.
        runner._mamba_state_pos["r_cross"] = 1
        runner._mamba_state_pos["r_stay"] = 1
        runner._mamba_state_pos["r_drop"] = 1
        del runner.requests["r_drop"]

        # settle with same previous triggers rsync path for r_stay.
        l6_seedspec.settle(runner, "r_stay", prev)
        assert runner._mamba_state_pos["r_stay"] == 0
        assert l6_seedspec.STATS["rsync"] == 1
        assert l6_seedspec.STATS["stay"] == 1

        # Next step has a new `previous`: resolve updates r_cross, drops r_drop.
        next_prev = _FakePrev(sampled)
        l6_seedspec.resolve(runner, next_prev)
        assert runner._mamba_state_pos["r_cross"] == 1
        assert l6_seedspec.STATS["cross"] == 1
        assert l6_seedspec.STATS["drop"] == 1
        assert len(wait_calls) == 2

        # Non-canonical cases decline cleanly (e.g. copy_state=None).
        no_copy = SimpleNamespace(copy_state=None)
        assert l6_seedspec.edge(runner, "r_stay", no_copy, 1, 3, 17, 16) is False
        l6_seedspec._reset_for_tests()


class TestPostfwdFused:
    def test_subtract_substitute_extract_matches_separate_ops(self):
        num_tokens = 12
        seq_lens = torch.tensor([10, 20, 30, 0], dtype=torch.int32)
        positions = torch.arange(num_tokens, dtype=torch.int32) + 5
        num_rejected = torch.tensor([2, 0, 1], dtype=torch.int32)
        seq_idx = torch.tensor([0, 1, 2, -1], dtype=torch.int32)
        pos_idx = torch.tensor(
            [0, 0, 0, 1, 1, 1, 2, 2, 2, -1, -1, -1], dtype=torch.int32
        )
        input_ids = torch.arange(100, 100 + num_tokens, dtype=torch.int32)
        next_tokens = torch.tensor([501, 502, 503, 504, 505, 506], dtype=torch.int32)
        logits_indices = torch.tensor([0, 1, 2, 3, 4, 5, 6, 7, 8], dtype=torch.int32)
        target_logits_indices = torch.tensor([0, 1, 3, 4, 6, 7], dtype=torch.int32)

        dummy_runner = SimpleNamespace(
            device=torch.device("cpu"),
            _unfenced_h2d_sources=[],
            _registered_h2d_sources=set(),
        )
        cur_dev, pre_dev = _pad_and_stage_substitution_indices(
            dummy_runner,
            num_tokens,
            np.array([0, 3, 6], dtype=np.int32),
            np.array([1, 3, 5], dtype=np.int32),
        )

        with torch.compiler.set_stance("force_eager"):
            ref_seq, ref_pos = subtract_num_rejected_tokens(
                seq_lens.clone(), positions.clone(), num_rejected, seq_idx, pos_idx
            )
            ref_in = _substitute_placeholder_token(
                input_ids.clone(), cur_dev, pre_dev, next_tokens
            )
            ref_draft = extract_draft_token_ids(
                ref_in, logits_indices, target_logits_indices
            )

            fused_seq, fused_pos, fused_in, fused_draft = subtract_substitute_extract(
                seq_lens.clone(),
                positions.clone(),
                num_rejected,
                seq_idx,
                pos_idx,
                input_ids.clone(),
                cur_dev,
                pre_dev,
                next_tokens,
                logits_indices,
                target_logits_indices,
            )
        assert torch.equal(fused_seq, ref_seq)
        assert torch.equal(fused_pos, ref_pos)
        assert torch.equal(fused_in, ref_in)
        assert torch.equal(fused_draft, ref_draft)

    @staticmethod
    def _make_postfwd_runner(*, warmup_done: bool):
        runner = object.__new__(TPUModelRunner)
        runner.device = torch.device("cpu")
        runner._unfenced_h2d_sources = []
        runner._registered_h2d_sources = set()
        runner.warmup_done = warmup_done
        runner.input_ids = torch.arange(8, dtype=torch.int32)
        runner.position_ids = torch.arange(8, dtype=torch.int32) + 4
        runner._pre_async_results = SimpleNamespace(
            next_tokens_tpu=torch.tensor([50, 60], dtype=torch.int32)
        )
        runner._prepare_async_token_substitution_indices = lambda *a: (
            np.array([0, 2], dtype=np.int32),
            np.array([0, 1], dtype=np.int32),
        )
        spec_meta = SimpleNamespace(
            final_logits_indices=torch.arange(4, dtype=torch.int32),
            target_logits_indices=torch.tensor([0, 2], dtype=torch.int32),
        )
        seq_lens = torch.tensor([10, 20], dtype=torch.int32)
        pending = (
            torch.tensor([1, 2], dtype=torch.int32),
            torch.tensor([0, 1], dtype=torch.int32),
            torch.tensor([0, 0, 1, 1, -1, -1, -1, -1], dtype=torch.int32),
        )
        return runner, seq_lens, pending, spec_meta

    def test_postfwd_fused_prepare_falls_back_when_unwarmed_after_warmup(self):
        runner, seq_lens, pending, spec_meta = self._make_postfwd_runner(
            warmup_done=True
        )
        with torch.compiler.set_stance("force_eager"):
            out_seq = runner._postfwd_fused_prepare(
                seq_lens, pending, 0, 2, np.array([2, 2], dtype=np.int32), spec_meta
            )
        assert out_seq.tolist() == [9, 18]
        assert "_postfwd_fused_out" not in runner.__dict__
        assert runner._postfwd_stats == [0, 1]

    def test_postfwd_fused_prepare_runs_fused_branch_during_warmup(self):
        runner, seq_lens, pending, spec_meta = self._make_postfwd_runner(
            warmup_done=False
        )
        with torch.compiler.set_stance("force_eager"):
            out_seq = runner._postfwd_fused_prepare(
                seq_lens, pending, 0, 2, np.array([2, 2], dtype=np.int32), spec_meta
            )
        assert out_seq.tolist() == [9, 18]
        assert "_postfwd_fused_out" in runner.__dict__
        start_idx, fused_in, fused_draft = runner._postfwd_fused_out
        assert start_idx == 0
        assert fused_in.tolist() == [50, 1, 60, 3, 4, 5, 6, 7]
        assert fused_draft.tolist() == [1, 3]
        assert runner._postfwd_stats == [1, 0]


class TestNewreqRefreshSkip:
    class _Proc:
        def __init__(self):
            self.updates = []

        def is_argmax_invariant(self):
            return True

        def update_state(self, batch_update):
            self.updates.append(batch_update)

    @staticmethod
    def _batch_with_requests(n, proc=None):
        batch = InputBatch(
            max_num_reqs=8,
            max_model_len=64,
            max_num_batched_tokens=64,
            device=torch.device("cpu"),
            vocab_size=128,
            block_sizes=[16],
            max_num_blocks_per_req=[4],
            logitsprocs=LogitsProcessors([proc] if proc else None),
        )
        for i in range(n):
            batch.add_request(
                CachedRequestState(
                    req_id=f"r{i}",
                    prompt_token_ids=[1, 2, 3],
                    mm_features=[],
                    sampling_params=SamplingParams(temperature=0.7, top_k=5),
                    generator=None,
                    block_ids=([],),
                    num_computed_tokens=0,
                    output_token_ids=[],
                )
            )
        return batch

    def test_sha256_matches_vendored_input_batch(self):
        assert (
            newreq_refresh.source_sha256(
                InputBatch.refresh_metadata, InputBatch._make_sampling_metadata
            )
            == newreq_refresh.REFRESH_SHA256
        )

    def test_runner_batch_skips_rebuild_and_keeps_logitsprocs_updates(
        self, monkeypatch
    ):
        monkeypatch.setattr(InputBatch, "refresh_metadata", InputBatch.refresh_metadata)
        monkeypatch.setenv("VLLM_TPU_NEWREQ_REFRESH_SKIP", "0")
        assert newreq_refresh.patch_refresh_skip() is False
        monkeypatch.setenv("VLLM_TPU_NEWREQ_REFRESH_SKIP", "1")

        batch = self._batch_with_requests(2, proc := self._Proc())
        runner = type("Runner", (), {})()
        runner.input_batch = batch
        assert newreq_refresh.patch_refresh_skip() is True
        newreq_refresh.register_runner(runner)
        before = batch.sampling_metadata
        batch.refresh_metadata()
        assert batch.sampling_metadata is before
        assert len(proc.updates) == 1 and proc.updates[0].batch_size == 2
        # The batch update was taken: the next refresh sees no change.
        batch.refresh_metadata()
        assert proc.updates[-1] is None

        # A batch no registered runner owns keeps the stock rebuild.
        other = self._batch_with_requests(1)
        before = other.sampling_metadata
        other.refresh_metadata()
        assert other.sampling_metadata is not before
        assert other.sampling_metadata.temperature is not None


class TestStepBuckets:
    def test_logs_cumulative_bucket_counts_every_n_steps(self, monkeypatch):
        lines = []
        monkeypatch.setattr(
            step_buckets.logger, "info", lambda fmt, *a: lines.append(fmt % a)
        )
        step_buckets._reset_for_tests()
        monkeypatch.setenv("VLLM_TPU_LOG_STEP_BUCKETS", "3")
        for n in (256, 16, 256, 32, 256, 256):
            step_buckets.count(n)
        assert lines == [
            "STEPBUCKETS steps=3 16:1 256:2",
            "STEPBUCKETS steps=6 16:1 32:1 256:4",
        ]
        step_buckets._reset_for_tests()
        monkeypatch.setenv("VLLM_TPU_LOG_STEP_BUCKETS", "0")
        step_buckets.count(256)
        assert len(lines) == 2 and step_buckets._State.steps == 0
        step_buckets._reset_for_tests()
