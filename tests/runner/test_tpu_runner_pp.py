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
"""Pipeline-parallel paths of TPUModelRunner."""

import itertools
from collections import Counter, deque
from contextlib import nullcontext
from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import torch
from vllm import SamplingParams
from vllm.distributed import parallel_state
from vllm.sequence import IntermediateTensors
from vllm.v1.core.sched.output import (
    CachedRequestData,
    NewRequestData,
    SchedulerOutput,
)
from vllm.v1.outputs import EMPTY_MODEL_RUNNER_OUTPUT, ModelRunnerOutput

from tests.runner.runner_output_test_utils import (
    _sample_tokens_runner,
    run_sample_tokens,
)
from tests.scheduler_test_utils import (
    _build_real_scheduler,
    _local_model_config,
    _make_real_request,
)
from vllm_torchtpu import utils
from vllm_torchtpu.core.pp_chunk_scheduler import (
    SCHEDULER_CLS,
    TpuPipelineChunkScheduler,
)
from vllm_torchtpu.core.pp_chunks import chunk_buckets, chunk_granularity
from vllm_torchtpu.distributed import pp_slices
from vllm_torchtpu.distributed.pp_buffered import PPBuffered, _flush, hbm_reserve_bytes
from vllm_torchtpu.layers.adapter.custom_ops.mla_attention_op import (
    _TOPK_ROWS_UPDATE_OP,
)
from vllm_torchtpu.runner import min_tokens, tpu_runner
from vllm_torchtpu.runner.pcp import PcpManager
from vllm_torchtpu.runner.pcp.interleaved_sharding_plan import (
    InterleavedPcpShardingPlan,
)
from vllm_torchtpu.runner.tpu_runner import TPUModelRunner
from vllm_torchtpu.runner.tpu_runner_async_output import AsyncTPUModelRunnerOutput
from vllm_torchtpu.runner.vllm_v1.sample.logits_processor import LogitsProcessors
from vllm_torchtpu.runner.vllm_v1.worker import gpu_model_runner
from vllm_torchtpu.runner.vllm_v1.worker.gpu_input_batch import InputBatch


def _runner(**attrs):
    runner = MagicMock(spec=TPUModelRunner)
    runner._stage_timing = MagicMock()
    runner.device = torch.device("cpu")
    runner.model_config = MagicMock()
    runner.model_config.dtype = torch.bfloat16
    runner._pp_intermediate_template = None
    runner._pp_topk_buffer = None
    runner._pp_pending_kv_save_nan_check = None
    runner._megakernel = None
    runner._token_lookback = None
    for name in (
        "forward_model",
        "_pp_intermediate_tensors",
        "_pp_take_topk_indices",
        "_pp_outgoing_tensors",
        "_sample_tokens_pp_intermediate_stage",
        "_build_kv_connector_output",
        "sample_tokens",
    ):
        setattr(runner, name, getattr(TPUModelRunner, name).__get__(runner))
    for name, value in attrs.items():
        setattr(runner, name, value)
    return runner


class TestForwardModel:
    def test_single_stage_call_is_unchanged(self):
        runner = _runner()
        runner.model = MagicMock(return_value=torch.zeros(4, 8))
        ids, pos = torch.zeros(4, dtype=torch.int32), torch.zeros(4)

        out, aux = runner.forward_model(ids, pos)

        runner.model.assert_called_once_with(
            input_ids=ids, positions=pos, inputs_embeds=None
        )
        assert out.shape == (4, 8) and aux is None

    def test_passes_intermediate_tensors_and_returns_them_unwrapped(self):
        runner = _runner()
        produced = IntermediateTensors({"hidden_states": torch.zeros(4, 8)})
        runner.model = MagicMock(return_value=produced)
        consumed = IntermediateTensors({"hidden_states": torch.ones(4, 8)})
        ids, pos = torch.zeros(4, dtype=torch.int32), torch.zeros(4)

        out, aux = runner.forward_model(ids, pos, intermediate_tensors=consumed)

        runner.model.assert_called_once_with(
            input_ids=ids,
            positions=pos,
            inputs_embeds=None,
            intermediate_tensors=consumed,
        )
        assert out is produced and aux is None


class TestIntermediateBuffers:
    def _model(self):
        model = MagicMock()
        model.make_empty_intermediate_tensors.return_value = IntermediateTensors(
            {
                "hidden_states": torch.zeros(1, 8, dtype=torch.bfloat16),
                "residual": torch.zeros(1, 8, dtype=torch.bfloat16),
            }
        )
        return model

    def test_buffers_take_the_token_count_and_cache_the_template(self):
        runner = _runner(model=self._model())

        zeros = runner._pp_intermediate_tensors(16, zeros=True)
        empties = runner._pp_intermediate_tensors(32, zeros=False)

        assert set(zeros.tensors) == {"hidden_states", "residual"}
        assert all(
            t.shape == (16, 8) and t.dtype == torch.bfloat16
            for t in zeros.tensors.values()
        )
        assert torch.equal(zeros["hidden_states"], torch.zeros(16, 8).bfloat16())
        assert all(t.shape == (32, 8) for t in empties.tensors.values())
        runner.model.make_empty_intermediate_tensors.assert_called_once_with(
            batch_size=1, dtype=torch.bfloat16, device=runner.device
        )


class TestTopkHandoff:
    def _runner_with_buffer(self):
        buffer = torch.zeros(64, 4, dtype=torch.int32)
        return _runner(_pp_topk_buffer=buffer), buffer

    def test_incoming_indices_land_in_the_buffer_and_leave_the_arguments(self):
        runner, buffer = self._runner_with_buffer()
        received = torch.full((16, 4), 7, dtype=torch.int32)
        tensors = IntermediateTensors(
            {
                "hidden_states": torch.zeros(16, 8),
                "residual": torch.zeros(16, 8),
                "topk_indices": received,
            }
        )

        runner._pp_take_topk_indices(tensors, 16)

        # the model's forward never sees it
        assert set(tensors.tensors) == {"hidden_states", "residual"}
        assert torch.equal(buffer[:16], received)
        # rows this forward does not cover are untouched
        assert torch.equal(buffer[16:], torch.zeros(48, 4, dtype=torch.int32))

    @pytest.mark.parametrize("rows", [64, 16])
    def test_handed_on_indices_survive_the_next_forward_writing_the_table(
        self, monkeypatch, aliasing_clone, rows
    ):
        # torch_tpu may satisfy a clone of a view by aliasing the source's
        # buffer, which the TPU test below shows for a full-table view; CPU
        # torch always copies, so mimic that for a view that covers its whole
        # base, and replace fresh_buffer by its TPU branch (`+ 0`). The
        # handed-on indices must still hold this step's rows after the next
        # forward rewrites (on TPU: donates) the table.
        runner, buffer = self._runner_with_buffer()
        buffer.copy_(torch.arange(buffer.numel(), dtype=torch.int32).view_as(buffer))
        want = buffer[:rows].clone()
        aliasing_clone()
        monkeypatch.setattr(tpu_runner, "fresh_buffer", lambda t: t + 0)

        out = runner._pp_outgoing_tensors({"hidden_states": torch.zeros(rows, 8)}, rows)
        buffer.fill_(-1)

        handed = out["topk_indices"]
        assert (
            handed.untyped_storage().data_ptr() != buffer.untyped_storage().data_ptr()
        )
        assert torch.equal(handed, want)

    @pytest.mark.tpu_test
    def test_handed_on_indices_survive_the_table_being_donated_on_tpu(self):
        # The hazard on real hardware: a full-table step hands on the whole
        # table, and the next forward's row update donates the table's buffer
        # before the queued send reads the handed-on indices.

        rows, width = 256, 128
        table = torch.full((rows, width), 3, dtype=torch.int32, device="tpu")
        runner = _runner(_pp_topk_buffer=table)
        hidden = torch.zeros(rows, 8, device="tpu")

        out = runner._pp_outgoing_tensors({"hidden_states": hidden}, rows)
        handed = out["topk_indices"]
        _flush((handed,))  # as PPBuffered.end_forward does before queueing
        update = torch.full((rows, width), 9, dtype=torch.int32, device="tpu")
        table.copy_(_TOPK_ROWS_UPDATE_OP(table, update))

        assert torch.equal(
            handed.cpu(), torch.full((rows, width), 3, dtype=torch.int32)
        )

    def test_a_stage_handed_no_indices_is_refused(self):
        runner, _ = self._runner_with_buffer()
        tensors = IntermediateTensors({"hidden_states": torch.zeros(16, 8)})

        with pytest.raises(RuntimeError, match="no top-k indices"):
            runner._pp_take_topk_indices(tensors, 16)


class TestIntermediateStageSampleTokens:
    def test_without_a_pending_step_returns_empty(self):
        runner = _runner(
            _pp_pending_scheduler_output=None,
            _pp_pending_kv_save_nan_check=object(),
        )

        assert (
            runner._sample_tokens_pp_intermediate_stage() is EMPTY_MODEL_RUNNER_OUTPUT
        )
        assert runner._pp_pending_kv_save_nan_check is None

    def test_reports_kv_connector_progress_for_the_pending_step(self):
        scheduler_output = object()
        nan_check = object()
        runner = _runner(
            _pp_pending_scheduler_output=scheduler_output,
            _pp_pending_kv_save_nan_check=nan_check,
        )
        runner.get_finished_kv_transfers.return_value = (
            {"r1"},
            None,
            set(),
            None,
            set(),
            None,
            None,
        )

        output = runner._sample_tokens_pp_intermediate_stage()

        runner.maybe_wait_for_kv_save.assert_called_once_with(nan_check)
        runner.get_finished_kv_transfers.assert_called_once_with(scheduler_output)
        assert output is not EMPTY_MODEL_RUNNER_OUTPUT
        assert output.kv_connector_output.finished_sending == {"r1"}
        assert runner._pp_pending_scheduler_output is None
        assert runner._pp_pending_kv_save_nan_check is None

    def test_quiet_connector_returns_empty(self):
        runner = _runner(_pp_pending_scheduler_output=object())
        runner.get_finished_kv_transfers.return_value = (
            None,
            None,
            set(),
            None,
            set(),
            None,
            None,
        )

        assert (
            runner._sample_tokens_pp_intermediate_stage() is EMPTY_MODEL_RUNNER_OUTPUT
        )

    def test_sample_tokens_on_an_intermediate_stage_takes_the_passthrough(self):
        runner = _runner(
            execute_model_state=None,
            _pp_is_last=False,
            _pp_pending_scheduler_output=None,
        )

        assert runner.sample_tokens(None) is EMPTY_MODEL_RUNNER_OUTPUT

    def test_sample_tokens_without_state_on_the_last_stage_is_a_noop(self):
        runner = _runner(execute_model_state=None, _pp_is_last=True)

        assert runner.sample_tokens(None) is None


TEMPLATE = {
    "hidden_states": ((8,), torch.bfloat16),
    "residual": ((8,), torch.bfloat16),
}


class TestHandOffConstruction:
    def _runner(self):
        runner = SimpleNamespace(
            _add_pipeline_chunk_buckets=lambda: None,
            _megakernel=None,
            parallel_config=SimpleNamespace(pipeline_parallel_size=4),
            _pp_handoff=None,
            _pp_intermediate_template=None,
            _pp_topk_buffer=None,
            max_num_tokens=64,
            num_tokens_paddings=[8, 16, 32, 64],
            cache_config=SimpleNamespace(block_size=16),
            vllm_config=None,
            device=torch.device("cpu"),
            enforce_eager=True,
        )

        def intermediate_tensors(num_tokens, zeros):
            runner._pp_intermediate_template = TEMPLATE

        runner._pp_intermediate_tensors = intermediate_tensors
        return runner

    @pytest.fixture
    def built(self, monkeypatch):
        built = []

        class Fake:
            def __init__(self, *args, **kwargs):
                built.append((type(self).__name__, args, kwargs))

            def warmup(self):
                built.append("warmup")

        monkeypatch.setattr(tpu_runner, "PPBuffered", type("PPBuffered", (Fake,), {}))
        return built

    def test_the_handoff_is_built_with_its_depth(self, monkeypatch, built):
        monkeypatch.setenv("TPU_PP_HANDOFF_DEPTH", "3")
        runner = self._runner()

        TPUModelRunner.capture_model(runner)

        device = torch.device("cpu")
        assert built == [("PPBuffered", (device, 64, TEMPLATE), {"depth": 3}), "warmup"]
        assert type(runner._pp_handoff).__name__ == "PPBuffered"

    def test_a_pipeline_reserves_the_handoff_memory(self, monkeypatch):
        monkeypatch.setenv("TPU_PP_HANDOFF_DEPTH", "3")
        runner = self._runner()

        reserve = TPUModelRunner.pp_handoff_hbm_reserve_bytes(runner)

        # sized before capture_model builds the hand-off, from the same template;
        # the zero residuals count every token bucket
        assert runner._pp_intermediate_template is TEMPLATE
        assert reserve == hbm_reserve_bytes(64, TEMPLATE, 3, 8 + 16 + 32 + 64) > 0
        # with dynamic chunks the chunk buckets join them, at the finest granule
        runner.vllm_config = SimpleNamespace(
            parallel_config=runner.parallel_config,
            scheduler_config=SimpleNamespace(scheduler_cls=SCHEDULER_CLS),
        )
        granule = chunk_granularity(16, 64, False)
        chunk_rows = sum(set(chunk_buckets(64, granule)) - {8, 16, 32, 64})
        assert TPUModelRunner.pp_handoff_hbm_reserve_bytes(runner) == (
            hbm_reserve_bytes(64, TEMPLATE, 3, 8 + 16 + 32 + 64 + chunk_rows)
        )
        runner.vllm_config = None
        runner.parallel_config.pipeline_parallel_size = 1
        assert TPUModelRunner.pp_handoff_hbm_reserve_bytes(runner) == 0


class TestBufferedForwardRows:
    def _runner(self, scheduled, *, max_reqs=8, most_model_len=None, most_reqs=None):
        req_ids = [f"r{i}" for i in range(len(scheduled))]
        runner = SimpleNamespace(
            input_batch=SimpleNamespace(
                num_reqs=len(scheduled),
                req_ids=req_ids,
                req_id_to_index={rid: i for i, rid in enumerate(req_ids)},
                num_computed_tokens_cpu=np.zeros(len(scheduled), dtype=np.int32),
                num_prompt_tokens=np.asarray(scheduled, dtype=np.int32),
            ),
            most_model_len=most_model_len,
            num_reqs_max_model_len=max_reqs,
            num_reqs_most_model_len=most_reqs,
            num_tokens_paddings=[16, 32, 64, 128],
            max_num_tokens=128,
            _dp_target_bucket=None,
            pcp_manager=None,
        )
        for name in ("_pp_forward_rows", "_count_input_chunks"):
            setattr(runner, name, getattr(TPUModelRunner, name).__get__(runner))
        scheduler_output = SimpleNamespace(
            num_scheduled_tokens=dict(zip(req_ids, scheduled)),
            total_num_scheduled_tokens=sum(scheduled),
            scheduled_encoder_inputs={},
        )
        return runner, scheduler_output

    def test_one_forward_pads_to_its_bucket(self):
        runner, scheduler_output = self._runner([20, 5])
        assert runner._pp_forward_rows(scheduler_output) == [32]

    def test_requests_beyond_a_forward_split_like_the_chunk_count(self):
        runner, scheduler_output = self._runner([1] * 5, max_reqs=2)
        assert runner._pp_forward_rows(scheduler_output) == [16, 16, 16]
        assert runner._count_input_chunks(scheduler_output)[0] == 3

    def test_a_long_request_takes_the_max_model_len_split(self):
        runner, scheduler_output = self._runner(
            [100, 1, 1], max_reqs=2, most_model_len=8, most_reqs=4
        )
        # [100, 1] in max-model-len chunks of two, then [1] in a short one
        assert runner._pp_forward_rows(scheduler_output) == [128, 16]
        assert runner._count_input_chunks(scheduler_output)[0] == 2

    def test_the_dp_bucket_raises_every_forward(self):
        runner, scheduler_output = self._runner([20, 5])
        runner._dp_target_bucket = 64
        assert runner._pp_forward_rows(scheduler_output) == [64]

    def test_pcp_interleaved_plan_sizes_local_padded_rows(self):
        runner, scheduler_output = self._runner([20, 5])
        runner.pcp_manager = PcpManager(
            InterleavedPcpShardingPlan(
                pcp_size=2,
                pcp_rank=0,
                interleave_size=16,
                max_num_batched_tokens=256,
            )
        )
        assert runner._pp_forward_rows(scheduler_output) == [16]
        runner._dp_target_bucket = 64
        assert runner._pp_forward_rows(scheduler_output) == [64]

        # Multi-chunk case: chunk 1 (40 tokens) exceeds r0's prompt length (20),
        # so passing start_index=0 for chunk 1 fails boundary validation.
        multi_runner, multi_scheduler_output = self._runner([20, 40], max_reqs=1)
        multi_runner.pcp_manager = PcpManager(
            InterleavedPcpShardingPlan(
                pcp_size=2,
                pcp_rank=0,
                interleave_size=16,
                max_num_batched_tokens=256,
            )
        )
        assert multi_runner._pp_forward_rows(multi_scheduler_output) == [16, 32]
        multi_runner._dp_target_bucket = 64
        assert multi_runner._pp_forward_rows(multi_scheduler_output) == [64, 64]


class _Stop(Exception):
    pass


class TestBufferedStepPosting:
    """execute_model posts a step's receives before preparing any forward."""

    def _run(self, handoff, *, first=False, tokens=37):
        def stop():
            raise _Stop

        runner = SimpleNamespace(
            execute_model_state=None,
            _update_states=lambda _so: None,
            scheduler_config=SimpleNamespace(async_scheduling=False),
            _mtp_prefill_only=False,
            _reorder_batch_for_rpa=lambda _so: (0, 0),
            _count_input_chunks=lambda _so: (2, 1),
            _any_decode=lambda _so: False,
            _dp_local_prompt_logprob_rows=lambda _so: 0,
            _dp_lockstep_enabled=lambda: False,
            _dp_coordinated_step=lambda *_a, **_kw: (None, 2),
            pcp_manager=None,
            _adaptive_verification=None,
            _routed_experts=None,
            _readmit_trimmed_drafts=lambda *_a: None,
            _pp_handoff=handoff,
            _pp_is_first=first,
            _pp_forward_rows=lambda _so: [32, 16],
            supports_mm_inputs=False,
            phase_based_profiler=None,
            _is_async_drafter=False,
            model_adapter=None,
            # the first call after the posting point
            _greedy_top_tokens_this_step=stop,
        )
        scheduler_output = SimpleNamespace(
            total_num_scheduled_tokens=tokens, scheduled_encoder_inputs={}
        )
        with patch.object(tpu_runner, "has_kv_transfer_group", return_value=False):
            if tokens == 0:
                return TPUModelRunner.execute_model(runner, scheduler_output)
            with pytest.raises(_Stop):
                TPUModelRunner.execute_model(runner, scheduler_output)
        return None

    def test_a_later_stage_posts_every_forward_of_the_step(self):
        handoff = MagicMock(spec=PPBuffered)
        self._run(handoff)
        handoff.begin_step.assert_called_once_with([32, 16])

    def test_the_first_stage_posts_nothing(self):
        handoff = MagicMock(spec=PPBuffered)
        self._run(handoff, first=True)
        handoff.begin_step.assert_not_called()

    def test_a_step_without_tokens_posts_nothing(self):
        handoff = MagicMock(spec=PPBuffered)
        assert self._run(handoff, tokens=0) is EMPTY_MODEL_RUNNER_OUTPUT
        handoff.begin_step.assert_not_called()


class TestWarmupBarrier:
    """Pipeline warmup barriers drain the device then synchronize all stages."""

    @pytest.fixture
    def barrier_events(self, monkeypatch):
        events: list[tuple] = []
        monkeypatch.setattr(
            tpu_runner, "synchronize_device", lambda: events.append(("sync",))
        )
        monkeypatch.setattr(
            tpu_runner.utils,
            "world_barrier",
            lambda what="world barrier": events.append(("barrier", what)),
        )
        monkeypatch.setattr(tpu_runner, "_suspend_kv_transfer_group", nullcontext)
        return events

    @staticmethod
    def _make_mtp_runner(events, pp=4, fail_at=None):
        def warmup_one(P, quiet=False):
            events.append(("warmup", P, quiet))
            return fail_at != P

        runner = object.__new__(TPUModelRunner)
        runner.enforce_eager = False
        runner.speculative_config = object()
        runner.parallel_config = SimpleNamespace(
            pipeline_parallel_size=pp, prefill_context_parallel_size=1
        )
        runner.max_model_len = 1024
        runner.scheduler_config = SimpleNamespace(max_num_batched_tokens=512)
        runner.num_tokens_paddings = [64, 128]
        runner.num_xla_graphs = 0
        runner._precompile_timed = lambda _name: nullcontext()
        runner._warmup_one_mtp_prefill = warmup_one
        return runner

    def test_handoff_warmup_runs_barrier_before_forwards(self, barrier_events):
        runner = object.__new__(TPUModelRunner)
        runner._pp_handoff = object()
        runner.num_tokens_paddings = [16, 32]
        runner.num_reqs_max_model_len = 1
        runner.max_num_blocks_per_req = 1
        runner.most_model_len = None
        runner._dummy_run = lambda num_tokens, *_a, through_handoff=False, **_kw: (
            barrier_events.append(("dummy", num_tokens, through_handoff))
        )

        runner._warmup_handoff_forwards()

        assert barrier_events == [
            ("sync",),
            ("barrier", "pipeline hand-off warmup"),
            ("dummy", 16, True),
            ("dummy", 32, True),
            ("sync",),
        ]

    def test_mtp_prefill_warmup_runs_barrier_per_prompt_length(
        self, monkeypatch, barrier_events
    ):
        monkeypatch.setenv("SPEC_WARMUP", "1")
        runner = self._make_mtp_runner(barrier_events)

        runner._warmup_mtp_prefill()

        assert barrier_events == [
            ("sync",),
            ("barrier", "pipeline MTP prefill warmup P=64"),
            ("warmup", 64, False),
            ("sync",),
            ("barrier", "pipeline MTP prefill warmup P=128"),
            ("warmup", 128, False),
        ]

    def test_mtp_prefill_warmup_skips_barrier_without_pipeline(
        self, monkeypatch, barrier_events
    ):
        monkeypatch.setenv("SPEC_WARMUP", "1")
        runner = self._make_mtp_runner(barrier_events, pp=1)

        runner._warmup_mtp_prefill()

        assert barrier_events == [("warmup", 64, True), ("warmup", 128, True)]

    def test_mtp_prefill_warmup_refuses_on_failed_prompt(
        self, monkeypatch, barrier_events
    ):
        monkeypatch.setenv("SPEC_WARMUP", "1")
        runner = self._make_mtp_runner(barrier_events, fail_at=128)

        with pytest.raises(RuntimeError, match="MTP prefill warmup failed at P=128"):
            runner._warmup_mtp_prefill()

        assert barrier_events == [
            ("sync",),
            ("barrier", "pipeline MTP prefill warmup P=64"),
            ("warmup", 64, False),
            ("sync",),
            ("barrier", "pipeline MTP prefill warmup P=128"),
            ("warmup", 128, False),
        ]

    def test_barrier_timer_starts_after_device_sync_and_logs(
        self, monkeypatch, barrier_events
    ):
        lines: list[str] = []
        ticks = iter([10.0, 12.5])
        monkeypatch.setattr(
            tpu_runner,
            "synchronize_device",
            lambda: barrier_events.append(("sync",)),
        )
        monkeypatch.setattr(
            tpu_runner.time,
            "perf_counter",
            lambda: (barrier_events.append(("tick",)), next(ticks))[1],
        )
        monkeypatch.setattr(
            tpu_runner,
            "logger",
            SimpleNamespace(info=lambda fmt, *args: lines.append(fmt % args)),
        )

        runner = object.__new__(TPUModelRunner)
        runner._pp_warmup_barrier("hand-off warmup")

        assert barrier_events == [
            ("sync",),
            ("tick",),
            ("barrier", "pipeline hand-off warmup"),
            ("tick",),
        ]
        assert lines == [
            "Pipeline hand-off warmup barrier: waited 2.5 s for the other stages"
        ]

    def test_world_barrier_uses_world_group_and_wraps_timeout(self, monkeypatch):
        monkeypatch.setattr(parallel_state, "_INNER_DP_WORLD", None)
        monkeypatch.setattr(torch.distributed, "is_available", lambda: True)
        monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
        monkeypatch.setattr(
            parallel_state, "model_parallel_is_initialized", lambda: True
        )

        calls: list[str] = []
        group = SimpleNamespace(
            world_size=4,
            cpu_timeout=timedelta(seconds=300),
            barrier=lambda: calls.append("barrier"),
        )
        monkeypatch.setattr(parallel_state, "get_world_group", lambda: group)

        utils.world_barrier("pipeline hand-off warmup")
        assert calls == ["barrier"]

        def _timeout():
            raise RuntimeError("gloo timeout")

        group.barrier = _timeout
        with pytest.raises(
            RuntimeError,
            match=(
                "pipeline hand-off warmup within 300 s"
                ".*--cpu-distributed-timeout-seconds"
            ),
        ):
            utils.world_barrier("pipeline hand-off warmup")

    def test_world_barrier_uses_sliced_engine_queues(self, monkeypatch):
        store = MagicMock()
        queues = pp_slices.EngineQueues(
            store,
            rank=0,
            world_size=4,
            local_world_size=2,
            timeout=timedelta(seconds=90),
        )
        calls: list[str] = []
        monkeypatch.setattr(queues, "barrier", lambda: calls.append("sliced"))
        monkeypatch.setattr(parallel_state, "_INNER_DP_WORLD", queues)
        monkeypatch.setattr(
            parallel_state,
            "get_world_group",
            lambda: pytest.fail("sliced pipeline must not use slice-local world group"),
        )

        utils.world_barrier("pipeline hand-off warmup")
        assert calls == ["sliced"]

        def _timeout():
            raise TimeoutError("store timeout")

        monkeypatch.setattr(queues, "barrier", _timeout)
        with pytest.raises(
            RuntimeError,
            match=(
                "pipeline hand-off warmup within 90 s"
                ".*--cpu-distributed-timeout-seconds"
            ),
        ):
            utils.world_barrier("pipeline hand-off warmup")

    @pytest.mark.parametrize(
        ("dist_available", "dist_initialized", "mp_initialized", "world_size"),
        [
            pytest.param(False, True, True, 4, id="dist-unavailable"),
            pytest.param(True, False, True, 4, id="dist-uninitialized"),
            pytest.param(True, True, False, 4, id="mp-uninitialized"),
            pytest.param(True, True, True, 1, id="single-rank"),
        ],
    )
    def test_world_barrier_returns_without_barrier_when_not_multi_rank(
        self,
        monkeypatch,
        dist_available,
        dist_initialized,
        mp_initialized,
        world_size,
    ):
        monkeypatch.setattr(parallel_state, "_INNER_DP_WORLD", None)
        monkeypatch.setattr(torch.distributed, "is_available", lambda: dist_available)
        monkeypatch.setattr(
            torch.distributed, "is_initialized", lambda: dist_initialized
        )
        monkeypatch.setattr(
            parallel_state, "model_parallel_is_initialized", lambda: mp_initialized
        )
        barrier_calls: list[str] = []
        monkeypatch.setattr(
            parallel_state,
            "get_world_group",
            lambda: SimpleNamespace(
                world_size=world_size,
                cpu_timeout=timedelta(seconds=300),
                barrier=lambda: barrier_calls.append("barrier"),
            ),
        )

        utils.world_barrier("pipeline hand-off warmup")
        assert barrier_calls == []


def _armed_runner(logits):
    """The state sample_tokens reads for a step of two greedy requests on an
    armed last stage that holds no earlier copy."""
    return _sample_tokens_runner(
        [logits], [2], _pp_last_async_output=True, _pp_copy_in_flight=None
    )


class TestLastStageAsyncOutput:
    """With TPU_PP_LAST_STAGE_ASYNC_OUTPUT armed, the last stage returns each
    step before its sampled tokens land, and its persistent batch takes them
    from the scheduler output that schedules each request next."""

    @staticmethod
    def _logits(seed):
        torch.manual_seed(seed)
        return torch.randn((4, 64), dtype=torch.bfloat16)

    def test_a_step_returns_before_its_tokens_land(self):
        logits = self._logits(3)
        waited = run_sample_tokens(_sample_tokens_runner([logits], [2]))
        runner = _armed_runner(logits)

        out = run_sample_tokens(runner)

        assert isinstance(out, AsyncTPUModelRunnerOutput)
        out.copy_state.copy_ready_event.synchronize.assert_not_called()
        assert runner._pp_copy_in_flight is out.copy_state
        assert not runner.input_batch.token_ids_cpu.any()
        assert runner.input_batch.num_tokens_no_spec == [1, 1]
        assert [r.output_token_ids for r in runner.requests.values()] == [[], []]
        assert out.get_output().sampled_token_ids == waited.sampled_token_ids

    def test_a_step_holds_the_previous_copy_until_its_tokens_land(self):
        first, second = self._logits(4), self._logits(5)
        runner = _armed_runner(first)
        out1 = run_sample_tokens(runner)
        runner.execute_model_state = _sample_tokens_runner(
            [second], [2]
        ).execute_model_state

        out2 = run_sample_tokens(runner)

        out1.copy_state.copy_ready_event.synchronize.assert_called_once_with()
        out2.copy_state.copy_ready_event.synchronize.assert_not_called()
        assert runner._pp_copy_in_flight is out2.copy_state
        assert [out.get_output().sampled_token_ids for out in (out1, out2)] == [
            run_sample_tokens(_sample_tokens_runner([x], [2])).sampled_token_ids
            for x in (first, second)
        ]


PROMPT = [1, 2, 3, 4]


def _last_stage_runner(monkeypatch, armed):
    """A last-stage runner without async scheduling whose _update_states runs
    vLLM's copied _update_states on a real persistent batch."""
    monkeypatch.setattr(
        gpu_model_runner, "get_pp_group", lambda: SimpleNamespace(is_last_rank=True)
    )
    runner = object.__new__(TPUModelRunner)
    runner._pp_last_async_output = armed
    runner.device = torch.device("cpu")
    runner.speculative_config = None
    runner.scheduler_config = SimpleNamespace(async_scheduling=False)
    runner.parallel_config = SimpleNamespace(
        data_parallel_size=1, enable_expert_parallel=False
    )
    runner.use_async_scheduling = False
    runner.use_async_spec_decode = False
    runner.requests, runner.num_prompt_logprobs = {}, {}
    runner._pre_async_results = None
    runner.pcp_manager = None
    runner._mamba_state_pos, runner._mamba_slot_by_req_id = {}, {}
    runner._free_mamba_slots, runner._mamba_offset_seeded = [], set()
    runner._install_spec_token_room_guard = lambda: None
    runner._min_tokens = min_tokens.MinTokensTracker()
    runner.input_batch = InputBatch(
        max_num_reqs=4,
        max_model_len=128,
        max_num_batched_tokens=32,
        device=torch.device("cpu"),
        vocab_size=160000,
        block_sizes=[16],
        max_num_blocks_per_req=[8],
        logitsprocs=LogitsProcessors(),
        logitsprocs_need_output_token_ids=False,
    )
    runner.late_interaction_runner = SimpleNamespace(
        on_requests_finished=lambda _ids: None,
        register_request=lambda _rid, _params: None,
    )
    runner.encoder_cache = {}
    runner.is_pooling_model = runner.uses_mrope = False
    runner.uses_xdrope_dim = 0
    runner._may_reorder_batch = lambda _output: None
    return runner


def _schedule_new(runner, prompt, num_tokens):
    """A step that schedules request p's first ``num_tokens`` prompt tokens."""
    output = SchedulerOutput.make_empty()
    output.num_scheduled_tokens = {"p": num_tokens}
    output.total_num_scheduled_tokens = num_tokens
    output.scheduled_new_reqs = [
        NewRequestData(
            req_id="p",
            prompt_token_ids=list(prompt),
            mm_features=[],
            sampling_params=SamplingParams(temperature=0.0),
            pooling_params=None,
            block_ids=([1],),
            num_computed_tokens=0,
            lora_request=None,
            prefill_token_ids=list(prompt),
        )
    ]
    runner._update_states(output)


def _schedule_running(runner, new_token_ids, num_computed, num_output):
    """A step that schedules running request p's ``new_token_ids``, the tokens
    vLLM's scheduler sends a pipeline without async scheduling."""
    output = SchedulerOutput.make_empty()
    output.scheduled_cached_reqs = CachedRequestData(
        req_ids=["p"],
        new_token_ids=[list(new_token_ids)],
        new_block_ids=[None],
        num_computed_tokens=[num_computed],
        num_output_tokens=[num_output],
    )
    output.num_scheduled_tokens = {"p": len(new_token_ids)}
    output.total_num_scheduled_tokens = len(new_token_ids)
    runner._update_states(output)


def _row(runner, width=8):
    """Request p's persistent-batch state: its first ``width`` token ids, its
    token and computed-token counts, and its outputs."""
    batch = runner.input_batch
    index = batch.req_id_to_index["p"]
    return (
        batch.token_ids_cpu[index, :width].tolist(),
        int(batch.num_tokens_no_spec[index]),
        int(batch.num_computed_tokens_cpu[index]),
        list(runner.requests["p"].output_token_ids),
    )


class TestLastStageStatesFromTheScheduler:
    def test_a_running_request_takes_its_sampled_token_from_the_scheduler(
        self, monkeypatch
    ):
        runner = _last_stage_runner(monkeypatch, armed=True)
        _schedule_new(runner, PROMPT, len(PROMPT))
        _schedule_running(runner, [7], num_computed=4, num_output=1)
        assert _row(runner) == ([1, 2, 3, 4, 7, 0, 0, 0], 5, 4, [7])

    def test_a_request_left_out_of_a_step_returns_with_its_token(self, monkeypatch):
        runner = _last_stage_runner(monkeypatch, armed=True)
        _schedule_new(runner, PROMPT, len(PROMPT))
        runner._update_states(SchedulerOutput.make_empty())
        assert "p" not in runner.input_batch.req_id_to_index
        _schedule_running(runner, [7], num_computed=4, num_output=1)
        assert _row(runner) == ([1, 2, 3, 4, 7, 0, 0, 0], 5, 4, [7])

    def test_a_prefill_chunk_adds_no_token(self, monkeypatch):
        runner = _last_stage_runner(monkeypatch, armed=True)
        prompt = [1, 2, 3, 4, 5, 6, 7, 8]
        _schedule_new(runner, prompt, 4)
        _schedule_running(runner, prompt[4:], num_computed=4, num_output=0)
        assert _row(runner, width=9) == ([*prompt, 0], 8, 4, [])

    def test_unarmed_the_last_stage_keeps_the_tokens_it_sampled(self, monkeypatch):
        runner = _last_stage_runner(monkeypatch, armed=False)
        _schedule_new(runner, PROMPT, len(PROMPT))
        _schedule_running(runner, [7], num_computed=4, num_output=1)
        assert _row(runner) == ([1, 2, 3, 4, 0, 0, 0, 0], 4, 4, [])

    def test_the_batch_matches_the_synchronous_sample_tokens_update(self, monkeypatch):
        """Armed, each step leaves p's persistent-batch row as the synchronous
        tail of sample_tokens, which writes the sampled token, followed by
        the unarmed _update_states does."""
        rows = {}
        for armed in (False, True):
            runner = _last_stage_runner(monkeypatch, armed)
            _schedule_new(runner, PROMPT, len(PROMPT))
            rows[armed] = []
            for token in (7, 8):
                if not armed:
                    batch = runner.input_batch
                    index = batch.req_id_to_index["p"]
                    end = batch.num_tokens_no_spec[index]
                    batch.token_ids_cpu[index, end] = token
                    batch.num_tokens_no_spec[index] = end + 1
                    runner.requests["p"].output_token_ids.append(token)
                num_output = token - 6
                _schedule_running(
                    runner,
                    [token],
                    num_computed=len(PROMPT) + num_output - 1,
                    num_output=num_output,
                )
                rows[armed].append(_row(runner))
        assert rows[True] == rows[False]
        assert rows[True][-1] == ([1, 2, 3, 4, 7, 8, 0, 0], 6, 5, [7, 8])

    @pytest.mark.parametrize(
        "new_token_ids", [[], [[]]], ids=["no_token_lists", "no_sampled_token"]
    )
    def test_an_armed_step_without_its_sampled_token_is_refused(
        self, monkeypatch, new_token_ids
    ):
        runner = _last_stage_runner(monkeypatch, armed=True)
        _schedule_new(runner, PROMPT, len(PROMPT))
        output = SchedulerOutput.make_empty()
        output.scheduled_cached_reqs = CachedRequestData(
            req_ids=["p"],
            new_token_ids=new_token_ids,
            new_block_ids=[None],
            num_computed_tokens=[4],
            num_output_tokens=[1],
        )
        output.num_scheduled_tokens = {"p": 1}
        output.total_num_scheduled_tokens = 1
        with pytest.raises(
            RuntimeError,
            match="TPU_PP_LAST_STAGE_ASYNC_OUTPUT: the scheduler sent request p "
            "without its sampled tokens",
        ):
            runner._update_states(output)


@pytest.fixture(scope="module")
def model_config(tmp_path_factory):
    return _local_model_config(tmp_path_factory)


def _sampling(runner, scheduler_output):
    """The step's requests in batch order, each with whether sample_tokens
    keeps its sampled token: a prefill chunk short of its prompt does not."""
    batch = runner.input_batch
    sampling = []
    for req_id in batch.req_ids[: batch.num_reqs]:
        req_state = runner.requests[req_id]
        end = req_state.num_computed_tokens
        end += scheduler_output.num_scheduled_tokens[req_id]
        sampling.append((req_id, end >= req_state.num_tokens))
    return sampling


def _write_sampled(runner, req_id, token):
    """Writes a sampled token as the synchronous tail of sample_tokens does."""
    batch = runner.input_batch
    index = batch.req_id_to_index[req_id]
    end = batch.num_tokens_no_spec[index]
    batch.token_ids_cpu[index, end] = token
    batch.num_tokens_no_spec[index] = end + 1
    runner.requests[req_id].output_token_ids.append(token)


def _request_row(runner, req_id):
    """A request's persistent-batch tokens, its computed-token count there,
    and the tokens of its cached state."""
    batch = runner.input_batch
    index = batch.req_id_to_index[req_id]
    req_state = runner.requests[req_id]
    return (
        batch.token_ids_cpu[index, : batch.num_tokens_no_spec[index]].tolist(),
        int(batch.num_computed_tokens_cpu[index]),
        [*req_state.prompt_token_ids, *req_state.output_token_ids],
    )


class TestLastStageStatesFromVllmsScheduler:
    def test_the_armed_last_stage_follows_a_two_stage_pipeline(
        self, monkeypatch, model_config
    ):
        """vLLM's scheduler without async scheduling, for a two-stage pipeline
        whose engine takes each step's output after it schedules the next
        step: a 20-token and two 12-token prompts in 8-token chunks, eight
        tokens each, in five KV cache blocks, too few for the three at once,
        so one request is preempted and resumes with its outputs. At
        every step the armed last stage holds each scheduled request's tokens
        as the scheduler has them, and the same persistent batch as an
        unarmed last stage that writes each sampled token at once."""
        scheduler, hasher = _build_real_scheduler(
            model_config,
            scheduler_cls=TpuPipelineChunkScheduler,
            num_blocks=6,
            max_num_seqs=4,
            max_num_batched_tokens=8,
            pipeline_parallel_size=2,
            async_scheduling=False,
        )
        requests = [
            _make_real_request(
                req_id, length, hasher, shared_prefix=list(range(first, first + length))
            )
            for req_id, length, first in (
                ("a", 20, 100),
                ("b", 12, 200),
                ("c", 12, 300),
            )
        ]
        for request in requests:
            scheduler.add_request(request)
        armed = _last_stage_runner(monkeypatch, armed=True)
        unarmed = _last_stage_runner(monkeypatch, armed=False)
        seen = Counter()
        in_flight = deque()
        for step in itertools.count(1):
            if not scheduler.has_unfinished_requests():
                break
            assert step < 200
            output = scheduler.schedule()
            batched = set(armed.input_batch.req_id_to_index)
            armed._update_states(output)
            unarmed._update_states(output)
            seen["preempted"] += bool(output.preempted_req_ids)
            for new_req in output.scheduled_new_reqs:
                seen["resumed"] += len(new_req.prefill_token_ids) > new_req.prompt_len
            for req_id in output.scheduled_cached_reqs.req_ids:
                req_state = armed.requests[req_id]
                computed = req_state.num_computed_tokens
                seen["left_out"] += req_id not in batched
                seen["decode"] += computed >= req_state.num_prompt_tokens
                seen["chunk"] += (
                    computed + output.num_scheduled_tokens[req_id]
                    < req_state.num_tokens
                )
            for req_id in output.num_scheduled_tokens:
                tokens = list(scheduler.requests[req_id].all_token_ids)
                row = _request_row(armed, req_id)
                assert row[0] == row[2] == tokens, (step, req_id)
                assert row == _request_row(unarmed, req_id), (step, req_id)
            sampling = _sampling(armed, output)
            sampled = []
            for index, (req_id, keeps) in enumerate(sampling):
                token = 1000 + 10 * step + index
                sampled.append([token] if keeps else [])
                if keeps:
                    _write_sampled(unarmed, req_id, token)
            req_ids = [req_id for req_id, _ in sampling]
            in_flight.append(
                (output, ModelRunnerOutput(req_ids=req_ids, sampled_token_ids=sampled))
            )
            if len(in_flight) == 2:
                scheduler.update_from_output(*in_flight.popleft())
        assert [len(request.output_token_ids) for request in requests] == [8, 8, 8]
        assert seen["chunk"] and seen["left_out"] and seen["decode"] >= 3, seen
        assert seen["preempted"] and seen["resumed"], seen
