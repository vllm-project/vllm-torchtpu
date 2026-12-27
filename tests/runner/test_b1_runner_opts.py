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
"""CPU unit tests for worker GC, stage timing mode, copy wait serialization,
InputBatch.refresh_metadata, and unified numpy request indexing."""

from __future__ import annotations

import gc
import threading
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import numpy as np
import pytest
import torch

from vllm_torchtpu.runner import gc_worker
from vllm_torchtpu.runner.stage_timing import RunnerStageTiming
from vllm_torchtpu.runner.tpu_runner import TPUModelRunner, _reqvec_batched_arange
from vllm_torchtpu.runner.tpu_runner_async_output import (
    INVALID_TOKEN_ID,
    AsyncTPUCopyState,
)
from vllm_torchtpu.runner.vllm_v1.worker.gpu_input_batch import InputBatch
from vllm_torchtpu.worker.tpu_worker import TPUWorker


class TestGcWorker:
    def _worker(self, *, enabled: bool, async_scheduling: bool = True):
        return SimpleNamespace(
            rank=0,
            local_rank=0,
            vllm_config=SimpleNamespace(additional_config={"tpu_gc_worker": enabled}),
            scheduler_config=SimpleNamespace(async_scheduling=async_scheduling),
        )

    def test_disabled_by_default_and_requires_async_scheduling(self):
        saved_thresh = gc.get_threshold()
        gc_worker._reset_for_tests()
        try:
            assert gc_worker.start(self._worker(enabled=False)) is None
            assert not gc_worker.is_policy_on()

            assert (
                gc_worker.start(self._worker(enabled=True, async_scheduling=False))
                is None
            )
            assert not gc_worker.is_policy_on()
        finally:
            gc_worker._reset_for_tests()
            gc.set_threshold(*saved_thresh)

    def test_untrack_int_list_uses_vllm_gc_untrack(self):
        int_list = [1, 2, 3]
        assert gc.is_tracked(int_list)
        assert gc_worker.untrack_int_list(int_list) is True
        assert not gc.is_tracked(int_list)
        # Already untracked returns False.
        assert gc_worker.untrack_int_list(int_list) is False
        # Non-int list is never untracked.
        mixed = [1, "a"]
        assert gc_worker.untrack_int_list(mixed) is False
        assert gc.is_tracked(mixed)

    def test_untrack_new_and_scheduled_collection(self, monkeypatch):
        saved_thresh = gc.get_threshold()
        gc_worker._reset_for_tests()
        try:
            monkeypatch.setattr(gc_worker, "DEFAULT_PERIOD_STEPS", 3)
            line = gc_worker.start(self._worker(enabled=True))
            assert line is not None
            assert gc_worker.is_policy_on()
            assert gc.get_threshold()[2] == gc_worker.DEFAULT_GEN2_THRESHOLD

            req_state = SimpleNamespace(
                output_token_ids=[10, 11], prompt_token_ids=[1, 2, 3]
            )
            sched_out = SimpleNamespace(
                scheduled_new_reqs=[SimpleNamespace(req_id="r0")]
            )
            gc_worker.untrack_new({"r0": req_state}, sched_out)
            assert gc_worker._W.untracked == 2
            assert not gc.is_tracked(req_state.output_token_ids)
            assert not gc.is_tracked(req_state.prompt_token_ids)

            gc_worker.step_wait()
            gc_worker.step_wait()
            assert gc_worker._W.steps == 2
            assert gc_worker._W.scheduled == 0
            gc_worker.step_wait()
            assert gc_worker._W.steps == 3
            assert gc_worker._W.scheduled == 1
        finally:
            gc_worker._reset_for_tests()
            gc.set_threshold(*saved_thresh)

    @pytest.mark.parametrize(
        "dp_step, expected_branch",
        [
            ((None, 0), "_dummy_run"),
            ((8, 1), "_run_dp_idle_pairing"),
        ],
    )
    def test_execute_dummy_batch_advances_gc_worker_lockstep(
        self, monkeypatch, dp_step, expected_branch
    ):
        saved_thresh = gc.get_threshold()
        gc_worker._reset_for_tests()
        period = 4
        try:
            monkeypatch.setattr(gc_worker, "DEFAULT_PERIOD_STEPS", period)
            assert gc_worker.start(self._worker(enabled=True)) is not None

            dummy_runner = SimpleNamespace(
                num_tokens_paddings=[8],
                num_reqs_max_model_len=4,
                max_num_blocks_per_req=2,
                _dp_coordinated_step=Mock(return_value=dp_step),
                _dummy_run=Mock(),
                _run_dp_idle_pairing=Mock(),
            )
            worker = SimpleNamespace(model_runner=dummy_runner)
            for _ in range(period):
                TPUWorker.execute_dummy_batch(worker)

            assert gc_worker._W.steps == period
            assert gc_worker._W.scheduled == 1
            other_branch = (
                "_run_dp_idle_pairing"
                if expected_branch == "_dummy_run"
                else "_dummy_run"
            )
            assert getattr(dummy_runner, expected_branch).call_count == period
            assert getattr(dummy_runner, other_branch).call_count == 0
        finally:
            gc_worker._reset_for_tests()
            gc.set_threshold(*saved_thresh)


class TestStageTimingMode:
    def test_off_mode_skips_cpu_and_device_samples(self, monkeypatch):
        event_cls = Mock()
        monkeypatch.setattr("vllm_torchtpu.runner.stage_timing.TpuEvent", event_cls)
        timing = RunnerStageTiming(rank=0, mode="off")
        with timing.host_stage("h"):
            pass
        with timing.stage("s"):
            pass
        assert timing.take_samples() == ([], [])
        event_cls.assert_not_called()

    def test_cpu_mode_records_cpu_only_without_tpu_events(self, monkeypatch):
        event_cls = Mock()
        monkeypatch.setattr("vllm_torchtpu.runner.stage_timing.TpuEvent", event_cls)
        timing = RunnerStageTiming(rank=0, mode="cpu")
        with timing.stage("s"):
            pass
        cpu, dev = timing.take_samples()
        assert len(cpu) == 1 and cpu[0][1] == "s"
        assert dev == []
        event_cls.assert_not_called()

    def test_invalid_mode_raises(self):
        with pytest.raises(ValueError, match="Unsupported stage timing mode"):
            RunnerStageTiming(rank=0, mode="bogus")


class TestSerializeCopyWait:
    def test_concurrent_waits_synchronize_once(self):
        entered = threading.Event()
        release = threading.Event()
        sync_calls = 0

        class SlowEvent:
            def synchronize(self):
                nonlocal sync_calls
                sync_calls += 1
                entered.set()
                release.wait(timeout=5.0)

        state = AsyncTPUCopyState(
            chunks_cpu=[torch.zeros((2, 1), dtype=torch.int32)],
            chunk_real_lens=[2],
            copy_ready_event=SlowEvent(),
            serialize_wait=True,
        )

        t1 = threading.Thread(target=state.wait)
        t2 = threading.Thread(target=state.wait)
        t1.start()
        assert entered.wait(timeout=5.0)
        t2.start()
        release.set()
        t1.join(timeout=5.0)
        t2.join(timeout=5.0)

        assert sync_calls == 1
        assert state.completed is True


class TestUnifiedReqvec:
    def test_batched_arange_matches_concat(self):
        for counts in ([1], [2, 5, 3], [1] * 64, [4, 1, 2, 4] * 16):
            arr = np.array(counts, dtype=np.int32)
            got = _reqvec_batched_arange(arr, np.dtype(np.int32))
            want = np.concatenate([np.arange(n, dtype=np.int32) for n in counts])
            np.testing.assert_array_equal(got, want)

    def test_substitution_indices_non_pcp_and_pcp(self):
        runner = SimpleNamespace(
            _pre_async_results=SimpleNamespace(
                req_id_to_index_copy={"r0": 2, "r2": 0},
                spec_decode_num_rejected_tokens=torch.zeros(3, dtype=torch.int32),
            ),
            speculative_config=SimpleNamespace(num_speculative_tokens=3),
            input_batch=SimpleNamespace(req_ids=["r0", "r1", "r2"]),
            pcp_manager=None,
        )
        n_sched = np.array([2, 1, 3], dtype=np.int32)
        cur, pre = TPUModelRunner._prepare_async_token_substitution_indices(
            runner, 0, 3, n_sched
        )
        # r0: slots [0,1] -> src [2*4+0, 2*4+1] = [8,9]
        # r1: skipped (slot 2)
        # r2: slots [3,4,5] -> src [0*4+0, 0*4+1, 0*4+2] = [0,1,2]
        np.testing.assert_array_equal(cur, np.array([0, 1, 3, 4, 5], dtype=np.int32))
        np.testing.assert_array_equal(pre, np.array([8, 9, 0, 1, 2], dtype=np.int32))

        # Under PCP: map even request-major indices to idx // 2, drop odd ones.
        pcp_plan = SimpleNamespace(
            local_index_for_request_major_token=lambda idx: (
                idx // 2 if idx % 2 == 0 else None
            )
        )
        runner.pcp_manager = SimpleNamespace(sharding_plan=pcp_plan)
        cur_pcp, pre_pcp = TPUModelRunner._prepare_async_token_substitution_indices(
            runner, 0, 3, n_sched
        )
        # Kept request-major indices: 0 -> local 0 (src 8), 4 -> local 2 (src 1)
        np.testing.assert_array_equal(cur_pcp, np.array([0, 2], dtype=np.int32))
        np.testing.assert_array_equal(pre_pcp, np.array([8, 1], dtype=np.int32))

    def test_modify_prev_results_numpy_commit(self):
        req0 = SimpleNamespace(output_token_ids=[10, -1, -1, -1])
        req1 = SimpleNamespace(output_token_ids=[20, -1, -1, -1])
        tokens = torch.tensor(
            [[101, 102, INVALID_TOKEN_ID], [201, INVALID_TOKEN_ID, INVALID_TOKEN_ID]],
            dtype=torch.int32,
        )
        runner = SimpleNamespace(
            _pre_async_results=SimpleNamespace(
                req_ids=["r0", "r1"],
                request_seq_lens=[(0, req0, 4, "r0"), (1, req1, 4, "r1")],
                discard_sampled_tokens_req_indices=[],
                num_draft_per_req={0: 2, 1: 2},
                wait_for_copy=lambda: tokens,
            ),
            input_batch=SimpleNamespace(
                req_id_to_index={"r0": 0, "r1": 1},
                num_tokens_no_spec=np.array([4, 4], dtype=np.int32),
                token_ids_cpu=np.zeros((2, 8), dtype=np.int32),
            ),
        )
        TPUModelRunner._modify_prev_results(runner)
        assert req0.output_token_ids == [10, 101, 102]
        assert req1.output_token_ids == [20, 201]
        assert runner.input_batch.num_tokens_no_spec.tolist() == [3, 2]
        assert runner.input_batch.token_ids_cpu[0, 1:3].tolist() == [101, 102]
        assert runner.input_batch.token_ids_cpu[1, 1:2].tolist() == [201]


class TestInputBatchRefreshMetadata:
    def test_refresh_metadata_updates_logitsprocs_without_rebuilding_sampling(self):
        update_obj = object()
        proc = MagicMock()
        batch = SimpleNamespace(
            is_pooling_model=False,
            num_reqs=3,
            batch_update_builder=SimpleNamespace(
                get_and_reset=Mock(return_value=update_obj)
            ),
            logitsprocs=SimpleNamespace(all=[proc]),
            _make_sampling_metadata=Mock(
                side_effect=AssertionError("must not rebuild sampling_metadata")
            ),
        )
        InputBatch.refresh_metadata(batch)
        batch.batch_update_builder.get_and_reset.assert_called_once_with(3)
        proc.update_state.assert_called_once_with(update_obj)
        batch._make_sampling_metadata.assert_not_called()
