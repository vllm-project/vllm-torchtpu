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
"""A GLM producer's Stage-3 send registered ahead of the finish keeps its
pages from the finish until finished_sending, on real vLLM schedulers.

The Raiden scheduler half runs under vLLM's Scheduler and AsyncScheduler: it
publishes the send in the prompt-completing step, the finish adopts it and
returns delay_free_blocks, and vLLM frees the request's blocks only when the
workers' finished_sending arrives (the row path reports it once the native
send completes, test_tpu_connector.TestGlmRegisterAheadWorker). No other
request is handed one of those pages in between."""

import contextlib
import json
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
import torch
from vllm.config import (
    CacheConfig,
    DeviceConfig,
    ModelConfig,
    ParallelConfig,
    SchedulerConfig,
    VllmConfig,
)
from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorBase_V1,
    KVConnectorMetadata,
    SupportsHMA,
)
from vllm.sampling_params import SamplingParams
from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.core.single_type_kv_cache_manager import register_all_kvcache_specs
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    KVCacheConfig,
    KVCacheGroupSpec,
)
from vllm.v1.outputs import KVConnectorOutput, ModelRunnerOutput
from vllm.v1.request import Request
from vllm.v1.structured_output import StructuredOutputManager

from vllm_torchtpu.distributed.kv_transfer.tpu_connector import (
    TPURaidenConnectorScheduler,
)

_MOD = "vllm_torchtpu.distributed.kv_transfer.tpu_connector"
BLOCK_SIZE = 16
# The null block and five usable ones.
NUM_BLOCKS = 6


class _RaidenProducer(KVConnectorBase_V1, SupportsHMA):
    """The Raiden producer's scheduler half as vLLM's connector; records
    every step's metadata."""

    def __init__(self, half: TPURaidenConnectorScheduler):
        self.half = half
        self.metas: list[Any] = []

    def get_num_new_matched_tokens(
        self, request: Request, num_computed_tokens: int
    ) -> tuple[int | None, bool]:
        return 0, False

    def update_state_after_alloc(
        self, request: Request, blocks: Any, num_external_tokens: int
    ) -> None:
        self.half.update_state_after_alloc(request, blocks, num_external_tokens)

    def build_connector_meta(self, scheduler_output: Any) -> KVConnectorMetadata:
        meta = self.half.build_connector_meta(scheduler_output)
        self.metas.append(meta)
        return meta

    def request_finished_all_groups(
        self, request: Request, block_ids: tuple[list[int], ...]
    ) -> tuple[bool, dict[str, Any] | None]:
        return self.half.request_finished(request, list(block_ids[0]))

    def update_connector_output(self, connector_output: KVConnectorOutput) -> None:
        self.half.update_connector_output(connector_output)

    def start_load_kv(self, forward_context: Any, **kwargs: Any) -> None:
        return None

    def wait_for_layer_load(self, layer_name: str) -> None:
        return None

    def save_kv_layer(
        self,
        layer_name: str,
        kv_layer: torch.Tensor,
        attn_metadata: Any,
        **kwargs: Any,
    ) -> None:
        return None

    def wait_for_save(self) -> None:
        return None


@pytest.fixture(scope="module")
def model_config(tmp_path_factory):
    model_dir = tmp_path_factory.mktemp("opt_config")
    (model_dir / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["OPTForCausalLM"],
                "model_type": "opt",
                "hidden_size": 64,
                "num_attention_heads": 2,
                "num_hidden_layers": 2,
                "ffn_dim": 128,
                "max_position_embeddings": 2048,
                "vocab_size": 1000,
            }
        )
    )
    return ModelConfig(
        model=str(model_dir),
        tokenizer=str(model_dir),
        skip_tokenizer_init=True,
        dtype="float16",
        seed=42,
        max_model_len=2048,
    )


def _glm_half() -> TPURaidenConnectorScheduler:
    """A GLM TP producer's scheduler half (one transfer rank, 16-token
    pages)."""
    cfg = MagicMock()
    cfg.additional_config = {}
    cfg.kv_transfer_config.is_kv_producer = True
    cfg.kv_transfer_config.kv_connector_extra_config = {}
    cfg.cache_config.block_size = BLOCK_SIZE
    cfg.cache_config.enable_prefix_caching = False
    cfg.parallel_config.data_parallel_rank = 0
    cfg.parallel_config.tensor_parallel_size = 1
    cfg.parallel_config.prefill_context_parallel_size = 1
    cfg.parallel_config.decode_context_parallel_size = 1
    cfg.parallel_config.pipeline_parallel_size = 1
    return TPURaidenConnectorScheduler(cfg)


@contextlib.contextmanager
def _glm_env():
    with (
        patch(f"{_MOD}._use_raiden_glm_admission", return_value=True),
        patch(f"{_MOD}.tpu_envs.TPU_RAIDEN_CONTROLLER_ADDRESS", "p:27000"),
        patch(f"{_MOD}.tpu_envs.TPU_RAIDEN_ENGINE_ID", "producer"),
        patch(f"{_MOD}.tpu_envs.TPU_RAIDEN_TRANSFER_PARALLELISM", 1),
        patch(f"{_MOD}.tpu_envs.TPU_RAIDEN_MAX_TRANSFER_TOKENS", None),
        patch(f"{_MOD}._raiden_dst_shards", return_value=1),
        patch(f"{_MOD}.get_uuid", side_effect=[701, 702, 703]),
        patch(
            f"{_MOD}.dist_utils.get_stage3_register_ahead_enabled", return_value=True
        ),
    ):
        yield


def _scheduler(model_config: ModelConfig, scheduler_cls: type[Scheduler]):
    vllm_config = VllmConfig(
        scheduler_config=SchedulerConfig(
            max_num_seqs=8,
            max_num_batched_tokens=256,
            max_model_len=2048,
            enable_chunked_prefill=True,
            is_encoder_decoder=False,
            watermark=0.0,
            async_scheduling=scheduler_cls is AsyncScheduler,
        ),
        model_config=model_config,
        cache_config=CacheConfig(
            block_size=BLOCK_SIZE,
            gpu_memory_utilization=0.9,
            cache_dtype="auto",
            enable_prefix_caching=False,
        ),
        parallel_config=ParallelConfig(),
        device_config=DeviceConfig(device="cpu"),
    )
    kv_cache_config = KVCacheConfig(
        num_blocks=NUM_BLOCKS,
        kv_cache_tensors=[],
        kv_cache_groups=[
            KVCacheGroupSpec(
                ["layer0"],
                FullAttentionSpec(
                    block_size=BLOCK_SIZE,
                    num_kv_heads=1,
                    head_size=32,
                    dtype=torch.float16,
                ),
            )
        ],
    )
    vllm_config.cache_config.num_gpu_blocks = NUM_BLOCKS
    register_all_kvcache_specs(vllm_config)
    scheduler = scheduler_cls(
        vllm_config=vllm_config,
        kv_cache_config=kv_cache_config,
        structured_output_manager=StructuredOutputManager(vllm_config),
        block_size=BLOCK_SIZE,
    )
    connector = _RaidenProducer(_glm_half())
    scheduler.connector = connector
    init_none_hash(sha256)
    return scheduler, connector, get_request_block_hasher(BLOCK_SIZE, sha256)


def _request(req_id: str, prompt_tokens: int, hasher) -> Request:
    return Request(
        req_id,
        list(range(1, prompt_tokens + 1)),
        SamplingParams(max_tokens=1, detokenize=False),
        None,
        block_hasher=hasher,
    )


def _output(sched_out, finished_sending: set[str] | None = None) -> ModelRunnerOutput:
    req_ids = list(sched_out.num_scheduled_tokens)
    return ModelRunnerOutput(
        req_ids=req_ids,
        sampled_token_ids=[[42] for _ in req_ids],
        logprobs=None,
        prompt_logprobs_dict={},
        pooler_output=[],
        kv_connector_output=KVConnectorOutput(
            finished_sending=finished_sending or set()
        ),
    )


@pytest.mark.parametrize("scheduler_cls", [Scheduler, AsyncScheduler])
def test_glm_register_ahead_pages_held_from_finish_to_finished_sending(
    model_config, scheduler_cls
):
    scheduler, connector, hasher = _scheduler(model_config, scheduler_cls)
    pool = scheduler.kv_cache_manager.block_pool
    with _glm_env():
        scheduler.add_request(_request("a", 32, hasher))
        sched_a = scheduler.schedule()
        send = connector.metas[-1].reqs_to_send["a"]
        # Published in the prompt-completing step, over a's own blocks.
        assert send.registered_ahead is True
        assert send.num_tokens == 31
        held = list(send.local_block_ids)
        assert held == list(sched_a.scheduled_new_reqs[0].block_ids[0])

        def assert_held():
            assert all(pool.blocks[block].ref_cnt >= 1 for block in held)
            for req_id, req in scheduler.requests.items():
                if req_id != "a" and not req.is_finished():
                    blocks = scheduler.kv_cache_manager.get_block_ids(req_id)[0]
                    assert not set(blocks) & set(held), (req_id, blocks, held)

        # max_tokens=1: this output finishes a, which adopts the published
        # uuid and returns delay_free_blocks.
        outputs = scheduler.update_from_output(sched_a, _output(sched_a))
        (finished,) = outputs[0].outputs
        assert finished.kv_transfer_params["uuid"] == send.uuid
        assert "a" in scheduler.requests
        assert_held()

        # b takes the three free blocks; c finds none until a's pages free.
        scheduler.add_request(_request("b", 48, hasher))
        scheduler.add_request(_request("c", 16, hasher))
        for _ in range(3):
            sched = scheduler.schedule()
            assert "c" not in sched.num_scheduled_tokens
            assert_held()
            scheduler.update_from_output(sched, _output(sched))
            assert_held()
        assert "b" in scheduler.requests

        # Every rank's finished_sending: vLLM frees a's blocks and c runs.
        sched = scheduler.schedule()
        scheduler.update_from_output(sched, _output(sched, finished_sending={"a"}))
        assert "a" not in scheduler.requests
        for _ in range(2):
            sched = scheduler.schedule()
            if "c" in sched.num_scheduled_tokens:
                break
            scheduler.update_from_output(sched, _output(sched))
        assert "c" in sched.num_scheduled_tokens
        assert connector.half._stage3_ahead_counts["adopted"] >= 1
