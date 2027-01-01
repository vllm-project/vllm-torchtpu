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

from contextlib import nullcontext
from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import torch
from vllm.distributed import parallel_state
from vllm.sequence import IntermediateTensors
from vllm.v1.outputs import EMPTY_MODEL_RUNNER_OUTPUT

from vllm_torchtpu import utils
from vllm_torchtpu.core.pp_chunk_scheduler import SCHEDULER_CLS
from vllm_torchtpu.core.pp_chunks import chunk_buckets, chunk_granularity
from vllm_torchtpu.distributed import pp_slices
from vllm_torchtpu.distributed.pp_buffered import PPBuffered, _flush, hbm_reserve_bytes
from vllm_torchtpu.layers.adapter.custom_ops.mla_attention_op import (
    _TOPK_ROWS_UPDATE_OP,
)
from vllm_torchtpu.runner import tpu_runner
from vllm_torchtpu.runner.pcp import PcpManager
from vllm_torchtpu.runner.pcp.interleaved_sharding_plan import (
    InterleavedPcpShardingPlan,
)
from vllm_torchtpu.runner.tpu_runner import TPUModelRunner


def _runner(**attrs):
    runner = MagicMock(spec=TPUModelRunner)
    runner._stage_timing = MagicMock()
    runner.device = torch.device("cpu")
    runner.model_config = MagicMock()
    runner.model_config.dtype = torch.bfloat16
    runner._pp_intermediate_template = None
    runner._pp_handoff = None
    runner._pp_topk_buffer = None
    runner._pipeline_driver = None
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
            _pipeline_driver=None,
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
            max_num_reqs=8,
            speculative_config=None,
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
            _count_input_chunks=lambda _so: (2, 1, 1),
            _local_greedy_top_tokens_eligible=lambda: False,
            _local_dp_vocab_sample_eligible=lambda: False,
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


class TestGlmLoopPingPongLockstep:
    """DP ranks stay in strict (phase, bucket) lockstep under ping-pong."""

    def _make_pending(self, bucket: int, *, is_dummy: bool, gen: int | None, tag: str):
        from vllm_torchtpu.models.glm_loop.experimental.parallel.pp4_driver import (
            _PendingPhase1,
        )

        return _PendingPhase1(
            num_tokens_padded=bucket,
            is_dummy=is_dummy,
            generation=gen,
            positions=torch.tensor([bucket], dtype=torch.int32),
            attn_metadata={"tag": tag},  # type: ignore[dict-item]
            saved_topk=(),
            boundary_topk=None,
            cycle_input=None,
            beta=None,
            num_reqs=1,
            valid_tokens=0 if is_dummy else bucket,
            trace_kwargs={},
            dp_lockstep=is_dummy,
        )

    def test_multi_chunk_asymmetric_busy_vs_dummy_lockstep(self):
        """DP0 has 2 real chunks while DP1 has 1 real + 1 dummy chunk."""
        from vllm_torchtpu.models.glm_loop.experimental.parallel.pp4_driver import (
            FoldedPP4PhaseDriver,
        )

        logs: dict[int, list[tuple[str, int, bool, str]]] = {0: [], 1: []}

        def make_pair(rank: int):
            driver = FoldedPP4PhaseDriver()
            driver.set_next_step_probe(lambda: False)
            r = _runner(_pipeline_driver=driver)
            r._dp_lockstep_enabled = lambda: False

            def run_p1(_runner, pending):
                logs[rank].append(
                    (
                        "phase1",
                        pending.num_tokens_padded,
                        pending.is_dummy,
                        pending.attn_metadata["tag"],
                    )
                )

            driver._run_phase1 = run_p1  # type: ignore[method-assign]
            return r, driver

        r0, d0 = make_pair(0)
        r1, d1 = make_pair(1)
        # Chunk 0: both real, bucket=1024, more_chunks_in_step=True -> defer.
        logs[0].append(("phase0", 1024, False, "r0-c0"))
        d0._advance_phase(
            r0,
            self._make_pending(1024, is_dummy=False, gen=1, tag="r0-c0"),
            more_chunks_in_step=True,
        )
        logs[1].append(("phase0", 1024, False, "r1-c0"))
        d1._advance_phase(
            r1,
            self._make_pending(1024, is_dummy=False, gen=1, tag="r1-c0"),
            more_chunks_in_step=True,
        )
        assert d0._pending is not None and d1._pending is not None

        # Chunk 1: DP0 real bucket=16, DP1 dummy bucket=16, last chunk -> drain.
        logs[0].append(("phase0", 16, False, "r0-c1"))
        d0._advance_phase(
            r0,
            self._make_pending(16, is_dummy=False, gen=2, tag="r0-c1"),
            more_chunks_in_step=False,
        )
        logs[1].append(("phase0", 16, True, "r1-dummy"))
        d1._advance_phase(
            r1,
            self._make_pending(16, is_dummy=True, gen=None, tag="r1-dummy"),
            more_chunks_in_step=False,
        )
        assert d0._pending is None and d1._pending is None

        # Both DP ranks executed identical (phase, bucket) graphs in lockstep.
        seq0 = [(phase, b) for phase, b, _, _ in logs[0]]
        seq1 = [(phase, b) for phase, b, _, _ in logs[1]]
        assert (
            seq0
            == seq1
            == [
                ("phase0", 1024),
                ("phase0", 16),
                ("phase1", 1024),
                ("phase1", 16),
            ]
        )
        # Each rank bound the right chunk metadata to Phase 1.
        assert [tag for _, _, _, tag in logs[0]] == ["r0-c0", "r0-c1", "r0-c0", "r0-c1"]
        assert [tag for _, _, _, tag in logs[1]] == [
            "r1-c0",
            "r1-dummy",
            "r1-c0",
            "r1-dummy",
        ]

    def test_idle_pairing_zero_chunks_drains_deferred_phase1(self):
        from vllm_torchtpu.models.glm_loop.experimental.parallel.pp4_driver import (
            FoldedPP4PhaseDriver,
        )

        drained = []
        driver = FoldedPP4PhaseDriver()
        driver._handoff = SimpleNamespace(depth=2, stage=1, post_next=lambda: None)  # type: ignore[assignment]
        driver._pending = self._make_pending(1024, is_dummy=False, gen=7, tag="prev")
        driver._run_phase1 = lambda _r, p: drained.append(p)  # type: ignore[method-assign]
        r = _runner(
            _pipeline_driver=driver,
            _pp_is_last=False,
            _is_async_drafter=False,
        )
        r._execute_dp_mm_encoder = lambda: None
        TPUModelRunner._run_dp_idle_pairing(r, bucket=1024, num_chunks=0)
        assert len(drained) == 1 and drained[0].generation == 7
        assert driver._pending is None

    def test_simple_namespace_standin_skips_pingpong_without_attribute_error(self):
        """Bare SimpleNamespace runner stand-ins without _pipeline_driver work."""
        calls: list[object] = []
        stub = SimpleNamespace(
            _execute_dp_mm_encoder=lambda: calls.append("encoder"),
            _run_dp_dummy_chunk=lambda bucket, **_kw: calls.append(("dummy", bucket)),
            _pp_is_last=False,
            _is_async_drafter=False,
        )
        TPUModelRunner._run_dp_idle_pairing(stub, bucket=16, num_chunks=0)
        TPUModelRunner._run_dp_idle_pairing(stub, bucket=16, num_chunks=2)
        assert calls == ["encoder", "encoder", ("dummy", 16), ("dummy", 16)]

        # Bare SimpleNamespace in _dummy_run skips driver drain cleanly.
        dummy_stub = SimpleNamespace(
            _wait_input_staging_fence=lambda: calls.append("fence"),
            model_adapter=SimpleNamespace(
                dummy_run=lambda *_a, **_kw: calls.append("adapter") or 1.25
            ),
        )
        assert TPUModelRunner._dummy_run(dummy_stub, 16, 1, 1) == 1.25
        assert calls[-2:] == ["fence", "adapter"]

        # _pipeline_driver() ignores MagicMock auto-attrs and returns real drivers.
        from vllm_torchtpu.models.glm_loop.experimental.hooks import GlmLoopModelHooks
        from vllm_torchtpu.models.glm_loop.experimental.modeling_prefill_pp4 import (
            GlmLoopPrefillPP4Model,
        )
        from vllm_torchtpu.models.glm_loop.experimental.parallel.pp4_driver import (
            FoldedPP4PhaseDriver,
        )
        from vllm_torchtpu.models.glm_loop.experimental.parallel.pp4_handoff import (
            GlmLoopHandoff,
        )

        hooks = GlmLoopModelHooks()
        non_pp4 = SimpleNamespace(
            parallel_config=SimpleNamespace(pipeline_parallel_size=1),
            model=SimpleNamespace(model=MagicMock(spec=GlmLoopPrefillPP4Model)),
        )
        assert hooks.get_pipeline_driver(non_pp4) is None
        wrong_model = SimpleNamespace(
            parallel_config=SimpleNamespace(pipeline_parallel_size=4),
            model=SimpleNamespace(model=SimpleNamespace()),
        )
        assert hooks.get_pipeline_driver(wrong_model) is None
        pp4_runner = SimpleNamespace(
            parallel_config=SimpleNamespace(pipeline_parallel_size=4),
            model=SimpleNamespace(model=MagicMock(spec=GlmLoopPrefillPP4Model)),
        )
        driver = hooks.get_pipeline_driver(pp4_runner)
        assert isinstance(driver, FoldedPP4PhaseDriver)
        assert driver.is_active is False
        handoff = MagicMock(spec=GlmLoopHandoff)
        handoff.depth = 2
        handoff.stage = 1
        driver._handoff = handoff
        assert driver.is_active is True
        assert tpu_runner._pipeline_driver(stub) is None
        assert tpu_runner._pipeline_driver(MagicMock(spec=TPUModelRunner)) is None

    def test_dp_consensus_drains_when_one_rank_is_idle(self, monkeypatch):
        """Partial DP readiness must fall back to drain instead of deadlocking."""
        from vllm_torchtpu.models.glm_loop.experimental.parallel import (
            pp4_driver as pp4_driver_mod,
        )

        driver = pp4_driver_mod.FoldedPP4PhaseDriver()
        driver.set_next_step_probe(lambda: True)
        r = _runner(_pipeline_driver=driver)
        r._dp_lockstep_enabled = lambda: True
        monkeypatch.setattr(pp4_driver_mod.time, "sleep", lambda _: None)
        fake_dp = SimpleNamespace(world_size=2, cpu_group="dp-cpu")
        with (
            patch("vllm.distributed.parallel_state.get_dp_group", return_value=fake_dp),
            patch.object(
                torch.distributed,
                "all_reduce",
                # Simulate DP0=1, DP1=0 -> SUM=1 (< world_size=2).
                side_effect=lambda buf, **_kw: buf.fill_(1),
            ),
        ):
            assert driver._should_defer_phase1(r, more_chunks_in_step=False) is False
        with (
            patch("vllm.distributed.parallel_state.get_dp_group", return_value=fake_dp),
            patch.object(
                torch.distributed,
                "all_reduce",
                side_effect=lambda buf, **_kw: buf.fill_(2),
            ),
        ):
            assert driver._should_defer_phase1(r, more_chunks_in_step=False) is True

    def test_stage2_follows_stage1_defer_decision_not_local_probe(self):
        """Stage 2 ignores local probe skew and uses Stage 1's propagated bit."""
        from vllm_torchtpu.models.glm_loop.experimental.parallel.pp4_driver import (
            FoldedPP4PhaseDriver,
        )
        from vllm_torchtpu.models.glm_loop.experimental.parallel.pp4_handoff import (
            GlmLoopHandoff,
        )

        sent: list[bool] = []
        s1_handoff = MagicMock(spec=GlmLoopHandoff)
        s1_handoff.stage = 1
        s1_handoff.send_defer_decision.side_effect = sent.append

        d1 = FoldedPP4PhaseDriver()
        d1._handoff = s1_handoff
        d1.set_next_step_probe(lambda: False)
        r1 = _runner(_pipeline_driver=d1)
        r1._dp_lockstep_enabled = lambda: False
        assert d1._should_defer_phase1(r1, more_chunks_in_step=False) is False
        assert sent == [False]

        # Even if Stage 2's local probe would report True, Stage 2 reads Stage 1's bit.
        s2_handoff = MagicMock(spec=GlmLoopHandoff)
        s2_handoff.stage = 2
        s2_handoff.recv_defer_decision.return_value = sent[0]
        d2 = FoldedPP4PhaseDriver()
        d2._handoff = s2_handoff
        d2.set_next_step_probe(lambda: True)
        r2 = _runner(_pipeline_driver=d2)
        r2._dp_lockstep_enabled = lambda: False
        assert d2._should_defer_phase1(r2, more_chunks_in_step=False) is False
        s2_handoff.recv_defer_decision.assert_called_once()

    def test_pp_handoff_hbm_reserve_accounts_middle_stages_only(self, monkeypatch):
        """Folded PP4 gathered-KV HBM reserve applies only to PP1/PP2 and scales
        with TPU_PP_HANDOFF_DEPTH."""
        from vllm_torchtpu import envs
        from vllm_torchtpu.models.glm_loop.experimental.parallel.pp4_driver import (
            FoldedPP4PhaseDriver,
        )
        from vllm_torchtpu.models.glm_loop.experimental.parallel.pp4_gkv_pool import (
            GlmLoopPP4GkvPool,
        )

        hf_cfg = SimpleNamespace(
            kv_lora_rank=512,
            qk_rope_head_dim=64,
            index_topk=2048,
        )

        def make_stage_runner(num_loop_sources: int, *, enabled: bool = True):
            pool = GlmLoopPP4GkvPool(
                source_mlas=list(range(num_loop_sources)),
                target_mlas=[],
                index_topk=2048,
                enabled=enabled,
            )
            return _runner(
                parallel_config=SimpleNamespace(pipeline_parallel_size=4),
                vllm_config=SimpleNamespace(
                    parallel_config=SimpleNamespace(pipeline_parallel_size=4),
                    scheduler_config=SimpleNamespace(enable_chunked_prefill=False),
                ),
                cache_config=SimpleNamespace(block_size=1024, cache_dtype="fp8"),
                model_config=SimpleNamespace(hf_text_config=hf_cfg),
                max_num_tokens=1024,
                num_tokens_paddings=[16, 1024],
                _pp_intermediate_template=TEMPLATE,
                _pipeline_driver=FoldedPP4PhaseDriver(),
                model=SimpleNamespace(model=SimpleNamespace(gkv_pool=pool)),
            )

        monkeypatch.setattr(
            "vllm_torchtpu.core.pp_chunk_scheduler.uses_dynamic_chunks",
            lambda _cfg: False,
        )
        monkeypatch.setattr(envs, "TPU_GLM_LOOP_SHARE_GATHER_KV", True)
        monkeypatch.setattr(envs, "TPU_PP_HANDOFF_DEPTH", 2)

        outer_runner = make_stage_runner(0)  # PP0 or PP3
        middle_runner = make_stage_runner(14)  # PP1 or PP2 (full 78L model)

        base_bytes = TPUModelRunner.pp_handoff_hbm_reserve_bytes(outer_runner)
        mid_depth2 = TPUModelRunner.pp_handoff_hbm_reserve_bytes(middle_runner)
        expected_gkv_depth2 = 2 * 14 * 1024 * (2048 * 640 + 4)
        assert mid_depth2 - base_bytes == expected_gkv_depth2

        monkeypatch.setattr(envs, "TPU_PP_HANDOFF_DEPTH", 1)
        base_depth1 = TPUModelRunner.pp_handoff_hbm_reserve_bytes(outer_runner)
        mid_depth1 = TPUModelRunner.pp_handoff_hbm_reserve_bytes(middle_runner)
        assert mid_depth1 - base_depth1 == expected_gkv_depth2 // 2

        monkeypatch.setattr(envs, "TPU_GLM_LOOP_SHARE_GATHER_KV", False)
        assert TPUModelRunner.pp_handoff_hbm_reserve_bytes(middle_runner) == base_depth1

    def test_dp_num_tokens_across_dp_registers_persistent_cached_host_counts(self):
        from vllm_torchtpu.layers.core.attention_metadata import (
            is_persistent_h2d_source,
        )

        r = _runner(
            _dp_token_counts={},
            parallel_config=SimpleNamespace(
                data_parallel_size=4,
                use_sequence_parallel_moe=False,
            ),
        )
        r._dp_lockstep_enabled = lambda: True

        first = TPUModelRunner._dp_num_tokens_across_dp(r, 1024)
        second = TPUModelRunner._dp_num_tokens_across_dp(r, 1024)
        other = TPUModelRunner._dp_num_tokens_across_dp(r, 16)

        assert first is not None and first is second
        assert is_persistent_h2d_source(first) is True
        assert torch.equal(first, torch.full((4,), 1024, dtype=torch.int32))
        assert other is not None and other is not first
        assert is_persistent_h2d_source(other) is True

    def test_glm_loop_gkv_slot_alternates_across_real_and_dummy_phase0(self):
        from vllm_torchtpu.models.glm_loop.experimental.parallel.pp4_gkv_pool import (
            GlmLoopPP4GkvPool,
        )

        pool = GlmLoopPP4GkvPool(source_mlas=[], target_mlas=[], index_topk=32)
        slot0, slot1 = ("slot0",), ("slot1",)
        pool._slots = (slot0, slot1)  # type: ignore[assignment]
        seq = [pool.next_slot() for _ in range(4)]
        assert seq == [(0, slot0), (1, slot1), (0, slot0), (1, slot1)]

        empty_pool = GlmLoopPP4GkvPool(source_mlas=[], target_mlas=[], index_topk=32)
        assert empty_pool.next_slot() == (None, None)
