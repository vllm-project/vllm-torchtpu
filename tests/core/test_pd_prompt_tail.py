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
"""CPU unit tests for VLLM_TPU_PD_PROMPT_TAIL (engine-core + worker halves)."""

from __future__ import annotations

import pickle
from types import SimpleNamespace

import numpy as np
import pytest
from vllm.sampling_params import SamplingParams
from vllm.v1.core.sched.output import CachedRequestData, NewRequestData

from vllm_torchtpu.core import pd_prompt_tail
from vllm_torchtpu.runner.prompt_tail import (
    PromptTail,
    PromptTailError,
    check_admissible,
    prepare_prompt_tails,
)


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
        assert z.shape == (100,) and z.dtype == np.int32 and int(z.sum()) == 0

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


class TestEngineCoreTrimming:
    def test_tail_new_request_data_trims_prompt_and_prefill(self):
        nrd = _make_nrd(prompt_len=200, num_computed=180)
        out = pd_prompt_tail.tail_new_request_data(nrd, window=64)
        assert isinstance(out.prompt_token_ids, PromptTail)
        assert out.prefill_token_ids is out.prompt_token_ids
        assert out.prompt_token_ids.start == 116
        assert len(out.prompt_token_ids) == 200
        # vLLM v0.34.0 gpu_model_runner reads prefill_token_ids[prompt_len:].
        assert list(out.prefill_token_ids[out.prompt_len :]) == []

    def test_ineligible_requests_keep_full_prompt(self):
        # Penalty set
        nrd_pen = _make_nrd(presence_penalty=0.5)
        assert pd_prompt_tail.eligible(nrd_pen) is False
        # thinking_token_budget set
        nrd_think = _make_nrd(thinking_token_budget=64)
        assert pd_prompt_tail.eligible(nrd_think) is False
        # Resumed request with generated output tokens
        nrd_resumed = _make_nrd(extra_output=3)
        assert pd_prompt_tail.eligible(nrd_resumed) is False
        # Short computed prefix (start <= 0)
        nrd_short = _make_nrd(prompt_len=200, num_computed=40)
        pd_prompt_tail.tail_new_request_data(nrd_short, window=64)
        assert isinstance(nrd_short.prompt_token_ids, list)

    def test_patch_refusals(self, monkeypatch):
        cfg = SimpleNamespace(
            kv_transfer_config=SimpleNamespace(kv_role="kv_producer"),
            model_config=SimpleNamespace(logits_processors=None),
            speculative_config=None,
        )
        monkeypatch.setenv("VLLM_TPU_PD_PROMPT_TAIL", "0")
        assert pd_prompt_tail.patch_new_request_data_for_prompt_tail(cfg) is False
        monkeypatch.setenv("VLLM_TPU_PD_PROMPT_TAIL", "8")
        with pytest.raises(ValueError, match="VLLM_TPU_PD_PROMPT_TAIL"):
            pd_prompt_tail.patch_new_request_data_for_prompt_tail(cfg)
        monkeypatch.setenv("VLLM_TPU_PD_PROMPT_TAIL", "64")
        assert pd_prompt_tail.patch_new_request_data_for_prompt_tail(cfg) is False
        cfg.kv_transfer_config.kv_role = "kv_consumer"
        cfg.model_config.logits_processors = [object()]
        assert pd_prompt_tail.patch_new_request_data_for_prompt_tail(cfg) is False
        cfg.model_config.logits_processors = None
        cfg.speculative_config = SimpleNamespace(method="ngram")
        assert pd_prompt_tail.patch_new_request_data_for_prompt_tail(cfg) is False

    def test_patch_installs_wrapper_and_is_idempotent(self, monkeypatch):
        from vllm.v1.core.sched import output as sched_output

        cls = sched_output.NewRequestData
        orig_from_request = cls.__dict__["from_request"]
        monkeypatch.setattr(cls, "from_request", orig_from_request)
        monkeypatch.setattr(cls, "_tpu_prompt_tail_patch", False, raising=False)
        monkeypatch.setenv("VLLM_TPU_PD_PROMPT_TAIL", "64")

        cfg = SimpleNamespace(
            kv_transfer_config=SimpleNamespace(kv_role="kv_consumer"),
            model_config=SimpleNamespace(logits_processors=None),
            speculative_config=None,
        )
        assert pd_prompt_tail.patch_new_request_data_for_prompt_tail(cfg) is True
        assert getattr(cls, "_tpu_prompt_tail_patch", False) is True
        wrapped = cls.__dict__["from_request"]

        # Second call is idempotent and does not wrap again.
        assert pd_prompt_tail.patch_new_request_data_for_prompt_tail(cfg) is True
        assert cls.__dict__["from_request"] is wrapped

        # Driving NewRequestData.from_request returns a PromptTail for an
        # eligible request.
        req = SimpleNamespace(
            request_id="req-wrap",
            prompt_token_ids=list(range(1000, 1200)),
            mm_features=[],
            sampling_params=SamplingParams(max_tokens=16),
            pooling_params=None,
            lora_request=None,
            prompt_embeds=None,
            num_computed_tokens=180,
            prefill_token_ids=list(range(1000, 1200)),
            prompt_is_token_ids=None,
            replay_start=0,
        )
        nrd = cls.from_request(req, ([1, 2],), req.prefill_token_ids)
        assert isinstance(nrd.prompt_token_ids, PromptTail)
        assert nrd.prompt_token_ids.start == 116
        assert len(nrd.prompt_token_ids) == 200


class TestWorkerPreparationAndStaging:
    def test_check_admissible_margin_boundary_and_ngram(self):
        # Exact 16-token margin (180 - 164 == 16) is accepted; 15 is rejected.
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
    def test_check_admissible_rejects_narrow_window_or_penalty(
        self, field, value, match
    ):
        # Verify the exact 16-token margin (180 - 164 == 16) is accepted.
        nrd_exact = _make_nrd(prompt_len=200, num_computed=180)
        nrd_exact.prompt_token_ids = PromptTail(200, 164, list(range(36)))
        check_admissible(nrd_exact, 180, "eagle3")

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

    def test_runner_prepare_prompt_tails_and_add_request_wrapper(self, monkeypatch):
        class _FakeBatch:
            def __init__(self):
                self.req_id_to_index: dict[str, int] = {}
                self.token_ids_cpu = np.full((4, 200), -1, dtype=np.int32)
                self.batch_update_builder = SimpleNamespace(added=[])

            def add_request(self, request):
                idx = 0
                self.token_ids_cpu[idx, : len(request.prompt_token_ids)] = (
                    request.prompt_token_ids
                )
                self.batch_update_builder.added.append(
                    (idx, request.sampling_params, request.prompt_token_ids, [])
                )
                self.req_id_to_index[request.req_id] = idx
                return idx

        batch = _FakeBatch()
        runner = SimpleNamespace(
            speculative_config=SimpleNamespace(method="eagle3"),
            input_batch=batch,
            requests={},
        )

        nrd = _make_nrd(prompt_len=200, num_computed=180)
        pd_prompt_tail.tail_new_request_data(nrd, window=64)
        sched_out = SimpleNamespace(
            scheduled_new_reqs=[nrd],
            scheduled_cached_reqs=CachedRequestData.make_empty(),
        )

        # Flag off -> worker refuses incoming PromptTail.
        monkeypatch.setenv("VLLM_TPU_PD_PROMPT_TAIL", "0")
        with pytest.raises(PromptTailError, match="VLLM_TPU_PD_PROMPT_TAIL is 0"):
            prepare_prompt_tails(runner, sched_out)

        # Flag on -> accepts and wraps batch.add_request.
        monkeypatch.setenv("VLLM_TPU_PD_PROMPT_TAIL", "64")
        prepare_prompt_tails(runner, sched_out)

        req_state = SimpleNamespace(
            req_id="req-1",
            prompt_token_ids=nrd.prompt_token_ids,
            sampling_params=nrd.sampling_params,
        )
        idx = batch.add_request(req_state)
        assert idx == 0
        assert isinstance(req_state.prompt_token_ids, PromptTail)
        assert isinstance(batch.batch_update_builder.added[-1][2], PromptTail)
        assert np.all(batch.token_ids_cpu[0, :116] == 0)
        assert batch.token_ids_cpu[0, 116:200].tolist() == list(range(1116, 1200))

    @pytest.mark.parametrize("has_all_tokens", [True, False])
    def test_runner_reentry_recovery_or_error(self, monkeypatch, has_all_tokens):
        full = list(range(1000, 1205))
        tail = PromptTail(200, 116, full[116:200])
        state = SimpleNamespace(req_id="req-reenter", prompt_token_ids=tail)
        batch = SimpleNamespace(
            req_id_to_index={},
            add_request=lambda req: 0,
            batch_update_builder=SimpleNamespace(added=[]),
        )
        runner = SimpleNamespace(
            speculative_config=None,
            input_batch=batch,
            requests={"req-reenter": state},
        )
        cached = CachedRequestData(
            req_ids=["req-reenter"],
            resumed_req_ids=set(),
            new_token_ids=[],
            all_token_ids={"req-reenter": full} if has_all_tokens else {},
            new_block_ids=[None],
            num_computed_tokens=[100],
            num_output_tokens=[0],
        )
        sched_out = SimpleNamespace(
            scheduled_new_reqs=[],
            scheduled_cached_reqs=cached,
        )

        monkeypatch.setenv("VLLM_TPU_PD_PROMPT_TAIL", "64")
        if has_all_tokens:
            prepare_prompt_tails(runner, sched_out)
            assert state.prompt_token_ids == full[:200]
        else:
            with pytest.raises(PromptTailError, match="re-enters the batch"):
                prepare_prompt_tails(runner, sched_out)
