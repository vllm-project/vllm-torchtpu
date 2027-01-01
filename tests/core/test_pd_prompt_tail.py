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
"""CPU unit tests for additional_config.pd_prompt_tail (scheduler + worker)."""

from __future__ import annotations

import pickle
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from vllm.sampling_params import SamplingParams
from vllm.v1.core.sched.output import (
    CachedRequestData,
    NewRequestData,
    SchedulerOutput,
)

from vllm_torchtpu.additional_config_flags import (
    PD_PROMPT_TAIL_KEY,
    pd_prompt_tail_window,
)
from vllm_torchtpu.core import pd_prompt_tail
from vllm_torchtpu.distributed.kv_transfer.tpu_connector_stats import (
    TpuKVConnectorStats,
)
from vllm_torchtpu.runner import min_tokens
from vllm_torchtpu.runner.prompt_tail import (
    PromptTail,
    PromptTailError,
    check_admissible,
    prepare_prompt_tails,
)
from vllm_torchtpu.runner.tpu_runner import TPUModelRunner
from vllm_torchtpu.runner.utils import HASH_IGNORED_ADDITIONAL_CONFIG_KEYS
from vllm_torchtpu.runner.vllm_v1.sample.logits_processor import LogitsProcessors
from vllm_torchtpu.runner.vllm_v1.worker import gpu_model_runner
from vllm_torchtpu.runner.vllm_v1.worker.gpu_input_batch import InputBatch


def _make_nrd(
    prompt_len: int = 200,
    num_computed: int = 180,
    extra_output: int = 0,
    **sp_overrides,
) -> NewRequestData:
    prompt = list(range(1000, 1000 + prompt_len))
    sp = SamplingParams(**sp_overrides)
    return NewRequestData(
        req_id="req-1",
        prompt_token_ids=prompt,
        mm_features=[],
        sampling_params=sp,
        pooling_params=None,
        block_ids=([1, 2],),
        num_computed_tokens=num_computed,
        lora_request=None,
        prefill_token_ids=prompt + [999] * extra_output,
    )


def _make_cfg(
    *,
    window: int | bool | str | None = 64,
    kv_role: str = "kv_consumer",
    kv_load_failure_policy: str = "fail",
    logits_processors=None,
    spec_method: str | None = None,
) -> SimpleNamespace:
    extra = {} if window is None else {PD_PROMPT_TAIL_KEY: window}
    return SimpleNamespace(
        additional_config=extra,
        kv_transfer_config=SimpleNamespace(
            kv_role=kv_role,
            kv_load_failure_policy=kv_load_failure_policy,
        ),
        model_config=SimpleNamespace(logits_processors=logits_processors),
        speculative_config=(
            SimpleNamespace(method=spec_method) if spec_method is not None else None
        ),
    )


class TestAdditionalConfigValidation:
    def test_pd_prompt_tail_window_validation_and_hash_ignore(self):
        assert PD_PROMPT_TAIL_KEY in HASH_IGNORED_ADDITIONAL_CONFIG_KEYS
        assert pd_prompt_tail_window(None) == 0
        assert pd_prompt_tail_window(_make_cfg(window=None)) == 0
        assert pd_prompt_tail_window(_make_cfg(window=0)) == 0
        assert pd_prompt_tail_window(_make_cfg(window=16)) == 16
        assert pd_prompt_tail_window(_make_cfg(window=64)) == 64

        for bad in (True, False, "64", -1, 1, 8, 15):
            with pytest.raises(ValueError, match=PD_PROMPT_TAIL_KEY):
                pd_prompt_tail_window(_make_cfg(window=bad))


class TestPromptTailContainer:
    def test_indexing_slicing_pickle_and_zeros(self):
        full = list(range(100))
        tail = PromptTail(100, 60, full[60:])
        assert len(tail) == 100
        assert tail[60] == 60
        assert tail[-1] == 99
        assert tail[60:65] == [60, 61, 62, 63, 64]
        assert tail[100:] == []

        restored = pickle.loads(pickle.dumps(tail))
        assert isinstance(restored, PromptTail)
        assert restored.length == 100 and restored.start == 60
        assert restored[60:100] == full[60:]

        z = tail.zeros()
        assert (
            z.shape == (100,)
            and z.dtype == np.int32
            and z.strides == (0,)
            and int(z.sum()) == 0
        )

    def test_early_reads_fail_loudly(self):
        tail = PromptTail(100, 60, list(range(60, 100)))
        with pytest.raises(PromptTailError):
            _ = tail[59]
        with pytest.raises(PromptTailError):
            _ = tail[50:70]
        with pytest.raises(PromptTailError):
            _ = tail[60:80:2]
        with pytest.raises(PromptTailError):
            list(tail)
        with pytest.raises(PromptTailError):
            np.asarray(tail)
        with pytest.raises(IndexError):
            _ = tail[100]
        with pytest.raises(ValueError):
            PromptTail(100, 60, [1, 2, 3])


class TestSchedulerTrimming:
    def test_tail_new_request_data_trims_prompt_and_prefill(self):
        nrd = _make_nrd(prompt_len=200, num_computed=180)
        out = pd_prompt_tail.tail_new_request_data(nrd, window=64)
        assert isinstance(out.prompt_token_ids, PromptTail)
        assert out.prefill_token_ids is out.prompt_token_ids
        assert out.prompt_token_ids.start == 116
        assert len(out.prompt_token_ids) == 200
        assert out.prompt_token_ids[116:200] == list(range(1116, 1200))
        # vLLM v0.34.0 gpu_model_runner reads prefill_token_ids[prompt_len:].
        assert list(out.prefill_token_ids[out.prompt_len :]) == []

    def test_ineligible_requests_keep_full_prompt(self):
        nrd_no_sp = _make_nrd()
        nrd_no_sp.sampling_params = None
        for nrd in (
            _make_nrd(presence_penalty=0.5),
            _make_nrd(thinking_token_budget=64),
            _make_nrd(extra_output=3),
            nrd_no_sp,
        ):
            assert pd_prompt_tail.eligible(nrd) is False
            pd_prompt_tail.tail_new_request_data(nrd, window=64)
            assert isinstance(nrd.prompt_token_ids, list)

        nrd_no_prompt = _make_nrd()
        nrd_no_prompt.prompt_token_ids = None
        assert pd_prompt_tail.eligible(nrd_no_prompt) is False
        pd_prompt_tail.tail_new_request_data(nrd_no_prompt, window=64)
        assert nrd_no_prompt.prompt_token_ids is None

        nrd_short = _make_nrd(prompt_len=200, num_computed=40)
        pd_prompt_tail.tail_new_request_data(nrd_short, window=64)
        assert isinstance(nrd_short.prompt_token_ids, list)

    def test_refusal_reasons(self):
        assert pd_prompt_tail._refusal(None) == "no vllm_config"
        assert (
            pd_prompt_tail._refusal(_make_cfg(kv_role="kv_producer"))
            == "not a kv_consumer engine"
        )
        assert (
            pd_prompt_tail._refusal(_make_cfg(kv_load_failure_policy="recompute"))
            == "kv_load_failure_policy is recompute"
        )
        assert (
            pd_prompt_tail._refusal(_make_cfg(logits_processors=[object()]))
            == "custom logits processors are configured"
        )
        assert (
            pd_prompt_tail._refusal(_make_cfg(spec_method="ngram"))
            == "the ngram speculator reads the prompt"
        )
        assert pd_prompt_tail._refusal(_make_cfg()) is None

    def test_patch_scheduler_init_wraps_real_scheduler_and_is_idempotent(
        self, tmp_path_factory
    ):
        from vllm.config import KVTransferConfig
        from vllm.v1.core.sched.scheduler import Scheduler
        from vllm.v1.request import RequestStatus

        from tests.scheduler_test_utils import (
            _build_real_scheduler,
            _local_model_config,
            _make_real_request,
        )

        pd_prompt_tail.patch_scheduler_init()
        wrapped_init = Scheduler.__init__
        pd_prompt_tail.patch_scheduler_init()
        assert Scheduler.__init__ is wrapped_init

        model_config = _local_model_config(tmp_path_factory)
        shared_prefix = list(range(100, 148))  # 3 full 16-token blocks

        def _schedule_with_prefix_hit(
            window: int, kv_load_failure_policy: str = "fail"
        ):
            kv_cfg = KVTransferConfig(
                kv_connector="ExampleConnector",
                kv_role="kv_consumer",
                kv_connector_extra_config={"shared_storage_path": model_config.model},
                kv_load_failure_policy=kv_load_failure_policy,
            )
            sched, hasher = _build_real_scheduler(
                model_config,
                scheduler_cls=Scheduler,
                num_blocks=32,
                max_num_batched_tokens=64,
                kv_transfer_config=kv_cfg,
                additional_config={PD_PROMPT_TAIL_KEY: window},
            )
            sched.connector = None
            sched.requires_kv_delivery = False
            seed_req = _make_real_request(
                "seed", 64, hasher, seed=1, shared_prefix=shared_prefix
            )
            sched.add_request(seed_req)
            sched.schedule()
            sched.finish_requests(["seed"], RequestStatus.FINISHED_STOPPED)

            req = _make_real_request(
                "target", 64, hasher, seed=2, shared_prefix=shared_prefix
            )
            sched.add_request(req)
            out = sched.schedule()
            assert len(out.scheduled_new_reqs) == 1
            return out.scheduled_new_reqs[0]

        nrd_on = _schedule_with_prefix_hit(window=16)
        assert nrd_on.num_computed_tokens == 48
        assert isinstance(nrd_on.prompt_token_ids, PromptTail)
        assert nrd_on.prefill_token_ids is nrd_on.prompt_token_ids
        assert nrd_on.prompt_token_ids.start == 32
        assert len(nrd_on.prompt_token_ids) == 64

        # Refused engine (recompute policy) in the same process stays untrimmed.
        nrd_refused = _schedule_with_prefix_hit(
            window=16, kv_load_failure_policy="recompute"
        )
        assert nrd_refused.num_computed_tokens == 48
        assert not isinstance(nrd_refused.prompt_token_ids, PromptTail)
        assert list(nrd_refused.prompt_token_ids[:48]) == shared_prefix

        nrd_off = _schedule_with_prefix_hit(window=0)
        assert nrd_off.num_computed_tokens == 48
        assert not isinstance(nrd_off.prompt_token_ids, PromptTail)
        assert list(nrd_off.prompt_token_ids[:48]) == shared_prefix


class TestWorkerPreparationAndStaging:
    def test_check_admissible_margin_boundary_and_ngram(self):
        nrd_exact = _make_nrd(prompt_len=200, num_computed=180)
        nrd_exact.prompt_token_ids = PromptTail(200, 164, list(range(36)))
        check_admissible(nrd_exact, 180, "eagle3")

        nrd_narrow = _make_nrd(prompt_len=200, num_computed=180)
        nrd_narrow.prompt_token_ids = PromptTail(200, 165, list(range(35)))
        with pytest.raises(PromptTailError, match="within 16"):
            check_admissible(nrd_narrow, 180, None)

        with pytest.raises(PromptTailError, match="ngram"):
            check_admissible(nrd_exact, 180, "ngram")

    @pytest.mark.parametrize(
        ("field", "value", "match"),
        [
            ("prompt_embeds", object(), "prompt_embeds"),
            ("prompt_is_token_ids", True, "prompt_is_token_ids"),
            ("mm_features", [object()], "multimodal features"),
            ("replay_start", 4, "replay_start"),
            ("extra_output", 2, "resumed prefill_token_ids"),
            ("frequency_penalty", 0.5, "frequency_penalty"),
            ("presence_penalty", 0.5, "presence_penalty"),
            ("repetition_penalty", 1.1, "repetition_penalty"),
            ("prompt_logprobs", 1, "prompt_logprobs"),
            ("thinking_token_budget", 0, "thinking_token_budget"),
        ],
    )
    def test_check_admissible_rejects_early_prompt_readers(self, field, value, match):
        if field == "extra_output":
            nrd = _make_nrd(prompt_len=200, num_computed=180, extra_output=value)
        elif field in (
            "frequency_penalty",
            "presence_penalty",
            "repetition_penalty",
            "prompt_logprobs",
            "thinking_token_budget",
        ):
            nrd = _make_nrd(prompt_len=200, num_computed=180, **{field: value})
        else:
            nrd = _make_nrd(prompt_len=200, num_computed=180)
            setattr(nrd, field, value)
        nrd.prompt_token_ids = PromptTail(200, 120, list(range(80)))
        with pytest.raises(PromptTailError, match=match):
            check_admissible(nrd, 180, None)

    def test_token_lookback_margin_enforced(self):
        nrd = _make_nrd(prompt_len=200, num_computed=180)
        # Margin is 20 (> 16), but lookback needs depth=24 + extra_spec_cols=4 = 28.
        pd_prompt_tail.tail_new_request_data(nrd, window=20)
        batch = SimpleNamespace(req_id_to_index={}, add_request=lambda req: 0)
        runner = SimpleNamespace(
            vllm_config=_make_cfg(window=20),
            speculative_config=None,
            input_batch=batch,
            requests={},
            _token_lookback=SimpleNamespace(depth=24, extra_spec_cols=4),
            _pd_prompt_tail_accepted=0,
        )
        sched_out = SimpleNamespace(
            scheduled_new_reqs=[nrd],
            scheduled_cached_reqs=CachedRequestData.make_empty(),
        )
        with pytest.raises(PromptTailError, match="within 28"):
            prepare_prompt_tails(runner, sched_out)

        # Window >= 28 passes.
        nrd_ok = _make_nrd(prompt_len=200, num_computed=180)
        pd_prompt_tail.tail_new_request_data(nrd_ok, window=28)
        runner.vllm_config = _make_cfg(window=28)
        sched_out_ok = SimpleNamespace(
            scheduled_new_reqs=[nrd_ok],
            scheduled_cached_reqs=CachedRequestData.make_empty(),
        )
        prepare_prompt_tails(runner, sched_out_ok)
        assert runner._pd_prompt_tail_accepted == 1

    def test_init_token_lookback_rejects_narrow_pd_prompt_tail(self):
        from vllm_torchtpu import utils

        class _LookbackModel(utils.TokenLookbackModel):
            token_lookback_depth = 24

        runner = object.__new__(TPUModelRunner)
        runner.model = _LookbackModel()
        runner.max_num_reqs = 4
        runner.device = torch.device("cpu")
        runner.scheduler_config = SimpleNamespace(async_scheduling=True)
        runner.speculative_config = SimpleNamespace(num_speculative_tokens=4)
        runner._pcp_enabled = False
        runner.pcp_manager = None

        runner.vllm_config = _make_cfg(window=20)
        with pytest.raises(ValueError, match="20.*28"):
            TPUModelRunner._init_token_lookback(runner)

        runner.vllm_config = _make_cfg(window=28)
        TPUModelRunner._init_token_lookback(runner)
        assert runner._token_lookback is not None

    def test_update_states_with_real_input_batch(self, monkeypatch):
        """Drive a tailed NewRequestData through TPUModelRunner._update_states
        on a real InputBatch."""
        monkeypatch.setattr(
            gpu_model_runner,
            "get_pp_group",
            lambda: SimpleNamespace(is_last_rank=True),
        )
        runner = object.__new__(TPUModelRunner)
        runner.device = torch.device("cpu")
        runner.vllm_config = _make_cfg(window=64)
        runner.speculative_config = None
        runner.scheduler_config = SimpleNamespace(async_scheduling=True)
        runner.parallel_config = SimpleNamespace(
            data_parallel_size=1, enable_expert_parallel=False
        )
        runner.use_async_scheduling = True
        runner.use_async_spec_decode = False
        runner.requests, runner.num_prompt_logprobs = {}, {}
        runner._pre_async_results = None
        runner._last_sequence_layout_plan = None
        runner._mamba_state_pos, runner._mamba_slot_by_req_id = {}, {}
        runner._free_mamba_slots, runner._mamba_offset_seeded = [], set()
        runner._install_spec_token_room_guard = lambda: None
        runner._min_tokens = min_tokens.MinTokensTracker()

        class _RecordingLogitsProc:
            def __init__(self):
                self.added = []

            def is_argmax_invariant(self) -> bool:
                return True

            def update_state(self, batch_update) -> None:
                if batch_update is not None:
                    self.added.extend(batch_update.added)

        recorder = _RecordingLogitsProc()
        runner.input_batch = InputBatch(
            max_num_reqs=4,
            max_model_len=256,
            max_num_batched_tokens=64,
            device=torch.device("cpu"),
            vocab_size=160000,
            block_sizes=[16],
            max_num_blocks_per_req=[16],
            logitsprocs=LogitsProcessors([recorder]),
            logitsprocs_need_output_token_ids=False,
        )
        runner.input_batch.token_ids_cpu.fill(-1)
        runner.late_interaction_runner = SimpleNamespace(
            on_requests_finished=lambda _ids: None,
            register_request=lambda _rid, _params: None,
        )
        runner.encoder_cache = {}
        runner.is_pooling_model = runner.uses_mrope = False
        runner.uses_xdrope_dim = 0
        runner._may_reorder_batch = lambda _output: None

        nrd = _make_nrd(prompt_len=200, num_computed=180)
        pd_prompt_tail.tail_new_request_data(nrd, window=64)
        nrd_plain = _make_nrd(prompt_len=20, num_computed=10)
        nrd_plain.req_id = "req-2"
        pd_prompt_tail.tail_new_request_data(nrd_plain, window=64)
        assert isinstance(nrd_plain.prompt_token_ids, list)
        output = SchedulerOutput.make_empty()
        output.scheduled_new_reqs = [nrd, nrd_plain]
        output.num_scheduled_tokens = {"req-1": 20, "req-2": 10}
        output.total_num_scheduled_tokens = 30

        # Option off -> worker refuses incoming PromptTail.
        runner.vllm_config = _make_cfg(window=0)
        with pytest.raises(
            PromptTailError, match="additional_config.pd_prompt_tail is 0"
        ):
            runner._update_states(output)

        # Option on -> stages both PromptTail and untrimmed list requests.
        runner.vllm_config = _make_cfg(window=64)
        runner._update_states(output)

        idx = runner.input_batch.req_id_to_index["req-1"]
        assert isinstance(runner.requests["req-1"].prompt_token_ids, PromptTail)
        assert np.all(runner.input_batch.token_ids_cpu[idx, :116] == 0)
        assert runner.input_batch.token_ids_cpu[idx, 116:200].tolist() == list(
            range(1116, 1200)
        )
        idx_plain = runner.input_batch.req_id_to_index["req-2"]
        assert isinstance(runner.requests["req-2"].prompt_token_ids, list)
        assert runner.input_batch.token_ids_cpu[idx_plain, :20].tolist() == list(
            range(1000, 1020)
        )
        added_by_row = {row: prompt for row, _params, prompt, _out in recorder.added}
        assert added_by_row[idx] is nrd.prompt_token_ids
        assert runner._pd_prompt_tail_accepted == 1

    @pytest.mark.parametrize("in_batch", [True, False])
    def test_cached_request_below_margin_raises_with_pinned_fields(self, in_batch):
        full = list(range(1000, 1200))
        tail = PromptTail(200, 116, full[116:200])
        state = SimpleNamespace(req_id="req-cached", prompt_token_ids=tail)
        batch = SimpleNamespace(
            req_id_to_index={"req-cached": 0} if in_batch else {},
            add_request=lambda req: 0,
        )
        runner = SimpleNamespace(
            vllm_config=_make_cfg(window=64),
            speculative_config=None,
            input_batch=batch,
            requests={"req-cached": state},
            _token_lookback=None,
            _pd_prompt_tail_accepted=0,
        )
        # Pinned vLLM v0.34.0 CachedRequestData has exactly 5 fields.
        cached_bad = CachedRequestData(
            req_ids=["req-cached"],
            new_token_ids=[],
            new_block_ids=[None],
            num_computed_tokens=[131],  # 131 - 116 == 15 < 16
            num_output_tokens=[0],
        )
        sched_bad = SimpleNamespace(
            scheduled_new_reqs=[],
            scheduled_cached_reqs=cached_bad,
        )
        with pytest.raises(PromptTailError, match="within 16"):
            prepare_prompt_tails(runner, sched_bad)

        cached_ok = CachedRequestData(
            req_ids=["req-cached"],
            new_token_ids=[],
            new_block_ids=[None],
            num_computed_tokens=[132],  # 132 - 116 == 16 >= 16
            num_output_tokens=[0],
        )
        sched_ok = SimpleNamespace(
            scheduled_new_reqs=[],
            scheduled_cached_reqs=cached_ok,
        )
        prepare_prompt_tails(runner, sched_ok)

    def test_tpu_kv_connector_stats_records_prompt_tail_requests(self):
        stats = TpuKVConnectorStats()
        stats.record_prompt_tail_requests(3)
        stats.record_prompt_tail_requests(2)
        assert stats.reduce()["Prompt tail requests"] == 5
        other = TpuKVConnectorStats()
        other.record_prompt_tail_requests(4)
        stats.aggregate(other)
        assert stats.reduce()["Prompt tail requests"] == 9
