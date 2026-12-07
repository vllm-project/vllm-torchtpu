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
"""The GLM DCP fold's scratch reserve on vLLM 0.34's schedulers
(core/glm_dcp_fold_scheduler.py) and its admission under the lane wire.

The reserve is --max-num-inflight-kv-loads times one block under the lane
wire: real Scheduler and AsyncScheduler subclasses get the KV pool less it,
bind its ids on their connector and log its size. Under the lane wire a load
holds one scratch block only when its prefix ends inside a group; with the
reserve full such a load waits, a load whose prefix ends on a group boundary
does not, and the received aggregate frees the block.
"""

import logging
from types import SimpleNamespace
from unittest import mock
from unittest.mock import MagicMock

import pytest
import torch
from vllm.config import (
    CacheConfig,
    DeviceConfig,
    KVTransferConfig,
    ModelConfig,
    ParallelConfig,
    SchedulerConfig,
    VllmConfig,
)
from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorBase_V1,
    KVConnectorMetadata,
)
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    KVCacheConfig,
    KVCacheGroupSpec,
)
from vllm.v1.structured_output import StructuredOutputManager

from vllm_torchtpu.core.glm_dcp_fold_scheduler import (
    GlmDcpFoldAsyncScheduler,
    GlmDcpFoldScheduler,
)

from .test_glm_dcp_fold_connector import (
    _fold_decode,
    _fold_request,
    _patched_scheduler_calls,
    _unpin_switches,
)
from .test_tpu_connector import _MOD

BLOCK_SIZE = 16
NUM_BLOCKS = 64


class _Connector(KVConnectorBase_V1):
    """The scheduler-side connector as the fold scheduler sees it."""

    def __init__(self, config, role, kv_cache_config):
        super().__init__(config, role, kv_cache_config)
        self.bound: tuple[int, ...] | None = None
        self.kv_cache_config = kv_cache_config

    def bind_fold_scratch(self, block_ids):
        self.bound = tuple(block_ids)

    def get_num_new_matched_tokens(self, request, num_computed_tokens):
        return 0, False

    def update_state_after_alloc(self, request, blocks, num_external_tokens):
        return None

    def build_connector_meta(self, scheduler_output):
        return KVConnectorMetadata()

    def start_load_kv(self, forward_context, **kwargs):
        return None

    def wait_for_layer_load(self, layer_name):
        return None

    def save_kv_layer(self, layer_name, kv_layer, attn_metadata, **kwargs):
        return None

    def wait_for_save(self):
        return None


@pytest.fixture
def fold_lane_env(monkeypatch):
    _unpin_switches(monkeypatch)
    monkeypatch.setenv("TPU_USE_RAIDEN_KV_CACHE_MANAGER", "1")
    monkeypatch.setenv("TPU_RAIDEN_GLM_ADMISSION", "1")
    monkeypatch.setenv("TPU_RAIDEN_GLM_DCP_IDENTITY", "1")
    monkeypatch.setenv("TPU_RAIDEN_GLM_DCP_FOLD", "4")
    monkeypatch.setenv("TPU_RAIDEN_GLM_DCP_FOLD_WIRE", "lane")
    return monkeypatch


@pytest.fixture(scope="module")
def model_config(tmp_path_factory):
    import json

    model_dir = tmp_path_factory.mktemp("fold_decode_config")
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


def _build(model_config, cls, *, inflight):
    is_async = cls is GlmDcpFoldAsyncScheduler
    vllm_config = VllmConfig(
        scheduler_config=SchedulerConfig(
            max_num_seqs=8,
            max_num_batched_tokens=256,
            max_model_len=2048,
            enable_chunked_prefill=True,
            is_encoder_decoder=False,
            watermark=0.0,
            async_scheduling=is_async,
            max_num_inflight_kv_loads=inflight,
        ),
        model_config=model_config,
        cache_config=CacheConfig(
            block_size=BLOCK_SIZE,
            gpu_memory_utilization=0.9,
            cache_dtype="auto",
            enable_prefix_caching=False,
        ),
        parallel_config=ParallelConfig(),
        kv_transfer_config=KVTransferConfig(
            kv_connector="TPURaidenConnector", kv_role="kv_consumer"
        ),
        device_config=DeviceConfig(device="cpu"),
    )
    groups = [
        KVCacheGroupSpec(
            ["layer0"],
            FullAttentionSpec(
                block_size=BLOCK_SIZE, num_kv_heads=1, head_size=32, dtype=torch.float16
            ),
        )
    ]
    kv_cache_config = KVCacheConfig(
        num_blocks=NUM_BLOCKS, kv_cache_tensors=[], kv_cache_groups=groups
    )
    vllm_config.cache_config.num_gpu_blocks = NUM_BLOCKS
    base_init = getattr(Scheduler.__init__, "__wrapped__", Scheduler.__init__)
    with (
        mock.patch.object(Scheduler, "__init__", base_init),
        mock.patch(
            "vllm.distributed.kv_transfer.kv_connector.factory."
            "KVConnectorFactory.create_connector",
            side_effect=lambda config, role, kv_cache_config: _Connector(
                config, role, kv_cache_config
            ),
        ),
    ):
        scheduler = cls(
            vllm_config=vllm_config,
            kv_cache_config=kv_cache_config,
            structured_output_manager=StructuredOutputManager(vllm_config),
            block_size=BLOCK_SIZE,
        )
    return scheduler, scheduler.connector, kv_cache_config


@pytest.mark.parametrize("cls", [GlmDcpFoldAsyncScheduler, GlmDcpFoldScheduler])
def test_reserve_is_the_inflight_cap_in_blocks_under_the_lane_wire(
    fold_lane_env, model_config, cls, caplog
):
    with caplog.at_level(logging.INFO):
        scheduler, connector, kv = _build(model_config, cls, inflight=5)
    pool = scheduler.kv_cache_manager.block_pool
    # BlockPool holds the null block too: the scheduler owns 59 of 64 ids.
    assert len(pool.blocks) == NUM_BLOCKS - 5
    assert connector.bound == tuple(range(59, 64))
    # The scheduler and its connector see the pool less the reserve; the
    # workers' config keeps every block.
    assert connector.kv_cache_config.num_blocks == NUM_BLOCKS - 5
    assert kv.num_blocks == NUM_BLOCKS
    assert "GLM_DCP_FOLD_SCRATCH_RESERVE pages=5 inflight_cap=5 pages_a_load=1" in (
        caplog.text
    )
    assert "wire=lane pool_blocks=64 scheduler_blocks=59 first_id=59" in caplog.text


def test_without_the_fold_the_pool_is_whole(fold_lane_env, model_config):
    fold_lane_env.setenv("TPU_RAIDEN_GLM_DCP_FOLD", "0")
    fold_lane_env.setenv("TPU_RAIDEN_GLM_DCP_FOLD_WIRE", "")
    scheduler, connector, _ = _build(model_config, GlmDcpFoldAsyncScheduler, inflight=5)
    assert len(scheduler.kv_cache_manager.block_pool.blocks) == NUM_BLOCKS
    assert connector.bound is None


def test_a_fold_decode_without_the_inflight_cap_refuses_to_start(
    fold_lane_env, model_config
):
    with pytest.raises(ValueError, match="max-num-inflight-kv-loads"):
        _build(model_config, GlmDcpFoldAsyncScheduler, inflight=None)


# ---------------------------------------------------------------------------
# Admission against the reserve under the lane wire (connector scheduler).
# ---------------------------------------------------------------------------


def _lane_request(req_id, num_tokens):
    request = _fold_request(req_id, num_tokens)
    request.kv_transfer_params["src_dcp_fold_wire"] = "lane"
    return request


def _alloc(decode, request, table, prefix_tokens):
    blocks = MagicMock()
    blocks.get_block_ids.return_value = (table,)
    matched, is_async = decode.get_num_new_matched_tokens(request, prefix_tokens)
    if matched is not None:
        decode.update_state_after_alloc(request, blocks, matched)
    return matched, is_async


def test_lane_wire_head_group_loads_wait_on_a_full_reserve(fold_lane_env):
    decode = _fold_decode()
    # The reserve of an in-flight cap of 2: one block a load in flight.
    decode.bind_fold_scratch([900, 901])
    t1, t2 = _patched_scheduler_calls()
    with t1, t2, mock.patch(f"{_MOD}.dist_utils.get_raiden_pool_staging_leases"):
        # 9 pages, a 2-page prefix: a head group, so one scratch block each.
        a = _alloc(decode, _lane_request("a", 8 * 1024 + 9), list(range(50, 59)), 2048)
        b = _alloc(decode, _lane_request("b", 8 * 1024 + 9), list(range(60, 69)), 2048)
        assert a[1] and b[1]
        assert decode._stage3_fold_scratch_held == {"a": [901], "b": [900]}
        # The landed slot of a whole group sits in its first target page.
        groups = decode.reqs_to_load["a"].fold_groups
        assert groups[0][0][0] == 900 + 1 and groups[0][1][:2] == (-1, -1)
        assert all(land[0] == out[0] for land, out in groups[1:])
        decode.build_connector_meta(None)
        # A third head-group load waits before any allocation.
        c = _lane_request("c", 8 * 1024 + 9)
        assert decode.get_num_new_matched_tokens(c, 2048) == (None, False)
        assert "c" in decode._stage3_fold_deferred
        # A load whose prefix ends on a group boundary needs no scratch.
        d = _alloc(decode, _lane_request("d", 8 * 1024 + 9), list(range(70, 79)), 4096)
        assert d[1] and "d" not in decode._stage3_fold_scratch_held
        decode.build_connector_meta(None)
        # Every rank's receive terminal for a frees its block; c goes.
        decode.update_connector_output(
            SimpleNamespace(finished_sending=None, finished_recving={"a"})
        )
        assert decode._stage3_fold_scratch_free == [901]
        c_got = _alloc(decode, c, list(range(80, 89)), 2048)
        assert c_got[1] and decode._stage3_fold_scratch_held["c"] == [901]
