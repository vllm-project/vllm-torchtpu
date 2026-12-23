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
"""CPU unit tests for wait-overlapped async remote-KV admissions."""

from __future__ import annotations

import collections
import queue
import time
from types import SimpleNamespace

import pytest
import torch
from transformers import LlamaConfig
from vllm.config import (
    CacheConfig,
    DeviceConfig,
    KVTransferConfig,
    ModelConfig,
    ParallelConfig,
    SchedulerConfig,
    VllmConfig,
)
from vllm.sampling_params import SamplingParams
from vllm.utils.hashing import sha256
from vllm.v1.core import kv_cache_utils
from vllm.v1.core.kv_cache_utils import init_none_hash
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.core.single_type_kv_cache_manager import register_all_kvcache_specs
from vllm.v1.engine import EngineCoreRequestType
from vllm.v1.executor.multiproc_executor import MultiprocExecutor
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    KVCacheConfig,
    KVCacheGroupSpec,
)
from vllm.v1.request import Request, RequestStatus
from vllm.v1.structured_output import StructuredOutputManager

from vllm_torchtpu.additional_config_flags import ADMIT_OFF_KEY
from vllm_torchtpu.core import admit_off

BLOCK_SIZE = 16
EOS_TOKEN_ID = 127


@pytest.fixture(scope="module")
def tiny_model(tmp_path_factory: pytest.TempPathFactory) -> str:
    model_dir = tmp_path_factory.mktemp("tiny-llama-admit-off")
    LlamaConfig(
        vocab_size=128,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=1,
        num_key_value_heads=1,
        max_position_embeddings=256,
    ).save_pretrained(model_dir)
    return str(model_dir)


class _StubAsyncConnector:
    def __init__(self, ext_tokens: int = 32) -> None:
        self.ext_tokens = ext_tokens
        self.updated: list[tuple[str, int]] = []

    def get_num_new_matched_tokens(self, req, local_tokens):
        return self.ext_tokens, True

    def get_loaded_kv_cache_group_ids(self, req):
        return (0,)

    def update_state_after_alloc(self, req, blocks, ext_tokens):
        self.updated.append((req.request_id, ext_tokens))

    def get_external_cache_hit_sources(self, req, hits):
        return None


def _create_real_kv_consumer_scheduler(model: str) -> Scheduler:
    model_config = ModelConfig(
        model=model,
        tokenizer=model,
        dtype="float16",
        skip_tokenizer_init=True,
    )
    scheduler_config = SchedulerConfig(
        max_num_seqs=8,
        max_num_batched_tokens=256,
        max_model_len=256,
        enable_chunked_prefill=True,
        is_encoder_decoder=False,
        disable_hybrid_kv_cache_manager=True,
        watermark=0.0,
    )
    cache_config = CacheConfig(
        block_size=BLOCK_SIZE,
        gpu_memory_utilization=0.9,
        cache_dtype="auto",
        enable_prefix_caching=True,
    )
    cache_config.num_gpu_blocks = 16
    vllm_config = VllmConfig(
        model_config=model_config,
        scheduler_config=scheduler_config,
        cache_config=cache_config,
        parallel_config=ParallelConfig(),
        device_config=DeviceConfig(device="cpu"),
        additional_config={ADMIT_OFF_KEY: True},
    )
    vllm_config.kv_transfer_config = KVTransferConfig(
        kv_connector="ExampleConnector",
        kv_role="kv_consumer",
        kv_connector_extra_config={"shared_storage_path": model},
    )
    register_all_kvcache_specs(vllm_config)
    kv_spec = FullAttentionSpec(
        block_size=BLOCK_SIZE,
        num_kv_heads=1,
        head_size=1,
        dtype=torch.float32,
    )
    kv_cache_config = KVCacheConfig(
        num_blocks=16,
        kv_cache_tensors=[],
        kv_cache_groups=[KVCacheGroupSpec(["layer"], kv_spec)],
    )
    sched = Scheduler(
        vllm_config=vllm_config,
        kv_cache_config=kv_cache_config,
        block_size=BLOCK_SIZE,
        log_stats=False,
        structured_output_manager=StructuredOutputManager(vllm_config),
    )
    sched.connector = _StubAsyncConnector(ext_tokens=32)
    return sched


def _make_remote_req(req_id: str, num_tokens: int = 32) -> Request:
    sampling_params = SamplingParams(ignore_eos=True, max_tokens=8)
    sampling_params.update_from_generation_config({}, EOS_TOKEN_ID)
    req = Request(
        request_id=req_id,
        prompt_token_ids=[1] * num_tokens,
        sampling_params=sampling_params,
        pooling_params=None,
        eos_token_id=EOS_TOKEN_ID,
    )
    req.kv_transfer_params = {"do_remote_prefill": True}
    return req


class TestAdmitOff:
    def test_vllm_scheduler_fingerprints_match(self):
        assert admit_off.check_fingerprints() == []

    def test_real_scheduler_step_window_and_deferred_inputs_ordering(
        self, tiny_model: str, monkeypatch: pytest.MonkeyPatch
    ):
        saved_none_hash = kv_cache_utils.NONE_HASH
        monkeypatch.setattr(kv_cache_utils, "NONE_HASH", saved_none_hash)
        init_none_hash(sha256)

        monkeypatch.setattr(admit_off, "PENDING", {})
        monkeypatch.setattr(admit_off, "HELD", [])
        monkeypatch.setattr(
            admit_off,
            "_state",
            {
                "engine": None,
                "limit": 4,
                "seq": 1,
                "window_n": 0,
                "stalled_seq": -1,
                "in_sched": False,
                "busy": False,
            },
        )

        sched = _create_real_kv_consumer_scheduler(tiny_model)
        iq: queue.Queue = queue.Queue()
        req1 = _make_remote_req("r1")
        iq.put((EngineCoreRequestType.ADD, req1))
        deferred: collections.deque = collections.deque(
            [(EngineCoreRequestType.UTILITY, ("call-1", "reset_prefix_cache", (), {}))]
        )
        engine = SimpleNamespace(
            scheduler=sched,
            input_queue=iq,
            _deferred_inputs=deferred,
            model_executor=object.__new__(MultiprocExecutor),
            _handle_client_request=lambda _t, r: sched.add_request(r),
        )
        assert admit_off.engage_reason(engine) is None
        admit_off._state["engine"] = engine

        # Non-empty _deferred_inputs prevents pulling ADD ahead of UTILITY.
        admit_off.step_window()
        assert iq.qsize() == 1
        assert "r1" not in admit_off.PENDING

        # Once _deferred_inputs drains, step_window pulls and admits on real Scheduler.
        deferred.clear()
        cond = SimpleNamespace()
        admit_off.note_wait(cond)
        setattr(
            cond,
            admit_off._WAIT_START,
            time.monotonic_ns() - admit_off.OPEN_AFTER_NS - 10_000,
        )
        admit_off.note_wait(cond)
        assert iq.empty()
        assert "r1" in admit_off.PENDING
        assert req1.status == RequestStatus.WAITING_FOR_REMOTE_KVS
        assert sched.connector.updated == [("r1", 32)]
        admit_off.note_read(cond)
        assert getattr(cond, admit_off._WAIT_START) == 0

    def test_engage_reason_declines_non_multiproc_executor(self):
        eng = SimpleNamespace(
            scheduler=None,
            model_executor=object(),
        )
        why = admit_off.engage_reason(eng)
        assert why is not None and "MultiprocExecutor" in why

    def test_abort_hold_reissues_after_schedule_and_preserves_iterator(
        self, monkeypatch: pytest.MonkeyPatch
    ):
        monkeypatch.setattr(admit_off, "PENDING", {"req-1": 1})
        monkeypatch.setattr(admit_off, "HELD", [])
        finished_calls = []

        class _Sched:
            def finish_requests(self, ids, status):
                finished_calls.append((list(ids), status))
                return []

            def schedule(self):
                return "out"

        _Sched.finish_requests = admit_off.make_finish_requests(_Sched.finish_requests)
        _Sched.schedule = admit_off.make_schedule(_Sched.schedule)
        s = _Sched()
        s.finish_requests(iter(["req-1", "req-2"]), RequestStatus.FINISHED_ABORTED)
        assert finished_calls == [(["req-2"], RequestStatus.FINISHED_ABORTED)]
        assert s.schedule() == "out"
        assert finished_calls == [
            (["req-2"], RequestStatus.FINISHED_ABORTED),
            (["req-1"], RequestStatus.FINISHED_ABORTED),
        ]
