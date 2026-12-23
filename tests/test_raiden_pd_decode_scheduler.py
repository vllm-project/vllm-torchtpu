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
"""Decode-side Raiden KV loads on real vLLM schedulers."""

import json
from typing import Any
from unittest import mock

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
from vllm.distributed.kv_transfer.kv_connector.utils import KVOutputAggregator
from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorBase_V1,
    KVConnectorMetadata,
    SupportsHMA,
)
from vllm.sampling_params import SamplingParams
from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_utils import (
    get_request_block_hasher,
    init_none_hash,
    resolve_kv_cache_block_sizes,
)
from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.core.single_type_kv_cache_manager import register_all_kvcache_specs
from vllm.v1.engine import FinishReason
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    KVCacheConfig,
    KVCacheGroupSpec,
    MambaSpec,
)
from vllm.v1.outputs import KVConnectorOutput, ModelRunnerOutput
from vllm.v1.request import Request, RequestStatus
from vllm.v1.structured_output import StructuredOutputManager

from tests.distributed.raiden_test_utils import dsv4_swa_spec, make_raiden_worker
from vllm_torchtpu.distributed.kv_transfer import raiden_pd_validation, tpu_connector
from vllm_torchtpu.layers.adapter.custom_ops.deepseek_v4.deepseek_v4_compressor import (
    RunLocalStateSpec,
)

BLOCK_SIZE = 16

pytestmark = pytest.mark.usefixtures("raiden_pd_env")


class _FakeConsumerConnector(KVConnectorBase_V1, SupportsHMA):
    """Minimal consumer connector placing admissions into WAITING_FOR_REMOTE_KVS."""

    def __init__(self, prefix=BLOCK_SIZE, groups=(0,)):
        self.prefix = prefix
        self.groups = groups
        self.consumed: set[str] = set()

    def get_num_new_matched_tokens(
        self, request: Request, num_computed_tokens: int
    ) -> tuple[int | None, bool]:
        if request.request_id in self.consumed:
            return 0, False
        return self.prefix, True

    def update_state_after_alloc(
        self, request: Request, blocks: Any, num_external_tokens: int
    ) -> None:
        if num_external_tokens > 0:
            self.consumed.add(request.request_id)

    def get_loaded_kv_cache_group_ids(self, request: Request) -> tuple[int, ...]:
        return self.groups

    def build_connector_meta(self, scheduler_output: Any) -> KVConnectorMetadata:
        return KVConnectorMetadata()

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

    def request_finished_all_groups(
        self, request: Request, block_ids: tuple[list[int], ...]
    ) -> tuple[bool, dict[str, Any] | None]:
        return False, None


@pytest.fixture(scope="module")
def shared_model_config(tmp_path_factory):
    model_dir = tmp_path_factory.mktemp("opt_decode_config")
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


@pytest.fixture(params=[Scheduler, AsyncScheduler])
def scheduler_cls(request):
    return request.param


@pytest.fixture(params=[False, True], ids=["single_group", "hybrid_multi_group"])
def hybrid_cache(request):
    return request.param


def _build_decode_scheduler(
    model_config: ModelConfig,
    scheduler_cls: type[Scheduler],
    *,
    policy: str = "fail",
    hybrid: bool = False,
    num_blocks: int = 16,
    align: bool = False,
    mtp: bool = False,
    groups: list[KVCacheGroupSpec] | None = None,
    enable_prefix_caching: bool = False,
    real_connector: bool = False,
):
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
            enable_prefix_caching=align or enable_prefix_caching,
            mamba_cache_mode="align" if align else "none",
        ),
        parallel_config=ParallelConfig(),
        kv_transfer_config=KVTransferConfig(
            kv_connector="TPURaidenConnector",
            kv_role="kv_consumer",
            kv_load_failure_policy=policy,
        ),
        device_config=DeviceConfig(device="cpu"),
    )
    if mtp:
        # Exercise EAGLE block dropping without loading a draft model.
        vllm_config.speculative_config = mock.Mock(
            method="mtp",
            num_speculative_tokens=1,
            num_speculative_tokens_per_batch_size=None,
            uses_target_hidden_states=True,
            disable_eagle_block_drop=False,
            max_num_new_slots_for_drafting=0,
            speculator_config=mock.Mock(
                num_lookahead_tokens=1, num_prefill_lookahead_tokens=1
            ),
        )
        vllm_config.speculative_config.use_eagle_block_drop.return_value = True
    groups = groups or [
        KVCacheGroupSpec(
            ["layer0"],
            FullAttentionSpec(
                block_size=BLOCK_SIZE,
                num_kv_heads=1,
                head_size=32,
                dtype=torch.float16,
            ),
        )
    ]
    if hybrid:
        groups.append(
            KVCacheGroupSpec(
                ["layer1"],
                MambaSpec(
                    block_size=BLOCK_SIZE,
                    shapes=((2, 16),),
                    dtypes=(torch.float16,),
                    mamba_cache_mode="align" if align else "all",
                    num_speculative_blocks=int(mtp),
                ),
            )
        )
    kv_cache_config = KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=[],
        kv_cache_groups=groups,
    )
    vllm_config.cache_config.num_gpu_blocks = num_blocks
    register_all_kvcache_specs(vllm_config)
    scheduler_block_size, hash_block_size = resolve_kv_cache_block_sizes(
        kv_cache_config, vllm_config
    )
    monkey_init = getattr(Scheduler.__init__, "__wrapped__", Scheduler.__init__)
    # Unwrap only the base init: AsyncScheduler.__init__ must still run, since
    # its decode cadence state is read on every scheduled decode.
    with mock.patch.object(Scheduler, "__init__", monkey_init):
        scheduler = scheduler_cls(
            vllm_config=vllm_config,
            kv_cache_config=kv_cache_config,
            structured_output_manager=StructuredOutputManager(vllm_config),
            block_size=scheduler_block_size,
            hash_block_size=hash_block_size,
        )
    if not real_connector:
        scheduler.connector = _FakeConsumerConnector()
    init_none_hash(sha256)
    hasher = get_request_block_hasher(hash_block_size, sha256)
    return scheduler, hasher


def _admit_remote_kv_requests(scheduler: Scheduler, hasher, *req_ids: str):
    for req_id in req_ids:
        req = Request(
            req_id,
            list(range(1, 20)),
            SamplingParams(max_tokens=4, detokenize=False),
            None,
            block_hasher=hasher,
        )
        scheduler.add_request(req)
    sched_out = scheduler.schedule()
    assert sched_out.total_num_scheduled_tokens == 0
    for req_id in req_ids:
        assert scheduler.requests[req_id].status == RequestStatus.WAITING_FOR_REMOTE_KVS
    return sched_out


def _no_forward_runner_output(kv_output: KVConnectorOutput) -> ModelRunnerOutput:
    return ModelRunnerOutput(
        req_ids=[],
        sampled_token_ids=[],
        logprobs=None,
        prompt_logprobs_dict={},
        pooler_output=[],
        kv_connector_output=kv_output,
    )


@pytest.mark.parametrize(("mtp", "prefix"), [(False, 32), (True, 16)])
def test_aligned_load_survives_tail_replay(
    shared_model_config, scheduler_cls, mtp, prefix
):
    scheduler, hasher = _build_decode_scheduler(
        shared_model_config, scheduler_cls, hybrid=True, align=True, mtp=mtp
    )
    scheduler.connector = _FakeConsumerConnector(prefix, (0, 1))
    prompt = list(range(40))
    params = SamplingParams(max_tokens=1, detokenize=False)
    scheduler.add_request(Request("load", prompt, params, None, block_hasher=hasher))
    admission = scheduler.schedule()
    assert scheduler.requests["load"].status == RequestStatus.WAITING_FOR_REMOTE_KVS
    checkpoint = prefix // BLOCK_SIZE - 1
    loaded = scheduler.kv_cache_manager.get_block_ids("load")[1][checkpoint]
    scheduler.update_from_output(
        admission,
        _no_forward_runner_output(KVConnectorOutput(finished_recving={"load"})),
    )
    replay = scheduler.schedule()
    assert replay.num_scheduled_tokens == {"load": len(prompt) - prefix}
    scheduler.update_from_output(
        replay, ModelRunnerOutput(req_ids=["load"], sampled_token_ids=[[42]])
    )
    assert "load" not in scheduler.requests

    # Disable remote matching: the same prompt must reuse the loaded Mamba state.
    scheduler.connector = None
    scheduler.add_request(Request("hit", prompt, params, None, block_hasher=hasher))
    hit = scheduler.schedule()
    assert hit.scheduled_new_reqs[0].num_computed_tokens == prefix
    assert scheduler.kv_cache_manager.get_block_ids("hit")[1][checkpoint] == loaded


def test_failed_recving_under_fail_policy_terminates_and_frees_blocks_even_for_hybrid(
    shared_model_config, scheduler_cls, hybrid_cache
):
    scheduler, hasher = _build_decode_scheduler(
        shared_model_config, scheduler_cls, policy="fail", hybrid=hybrid_cache
    )
    free_before = scheduler.kv_cache_manager.block_pool.get_num_free_blocks()
    sched_out = _admit_remote_kv_requests(scheduler, hasher, "bad", "good")
    assert scheduler.kv_cache_manager.block_pool.get_num_free_blocks() < free_before

    # Aggregate across two TP workers where only rank 1 observed the load error.
    aggregator = KVOutputAggregator(2)
    r0 = _no_forward_runner_output(
        KVConnectorOutput(
            finished_recving={"bad", "good"},
            failed_recving=set(),
        )
    )
    r1 = _no_forward_runner_output(
        KVConnectorOutput(
            finished_recving={"bad", "good"},
            failed_recving={"bad"},
        )
    )
    aggregated = aggregator.aggregate([r0, r1], output_rank=0)
    assert aggregated.kv_connector_output.finished_recving == {"bad", "good"}
    assert aggregated.kv_connector_output.failed_recving == {"bad"}

    outputs = scheduler.update_from_output(sched_out, aggregated)
    (terminal,) = outputs[0].outputs
    assert terminal.request_id == "bad"
    assert terminal.new_token_ids == []
    assert terminal.finish_reason is FinishReason.ERROR
    assert "bad" not in scheduler.requests
    assert "good" in scheduler.requests
    assert scheduler.finished_recving_kv_req_ids == {"good"}

    # Next schedule() step promotes "good" from WAITING_FOR_REMOTE_KVS to RUNNING.
    next_sched = scheduler.schedule()
    assert [r.req_id for r in next_sched.scheduled_new_reqs] == ["good"]
    assert scheduler.requests["good"].status == RequestStatus.RUNNING


def test_failed_recving_under_recompute_policy_reschedules_local_prefill(
    shared_model_config, scheduler_cls, hybrid_cache
):
    scheduler, hasher = _build_decode_scheduler(
        shared_model_config, scheduler_cls, policy="recompute", hybrid=hybrid_cache
    )
    sched_out = _admit_remote_kv_requests(scheduler, hasher, "retry-req")
    assert scheduler.requests["retry-req"].num_computed_tokens == BLOCK_SIZE

    outputs = scheduler.update_from_output(
        sched_out,
        _no_forward_runner_output(
            KVConnectorOutput(
                finished_recving={"retry-req"},
                failed_recving={"retry-req"},
            )
        ),
    )
    assert outputs == {}
    assert scheduler.requests["retry-req"].num_computed_tokens == 0
    assert "retry-req" in scheduler.failed_recving_kv_req_ids
    assert "retry-req" in scheduler.finished_recving_kv_req_ids

    # Next schedule() step frees the unwritten remote blocks and recomputes locally.
    next_sched = scheduler.schedule()
    assert [r.req_id for r in next_sched.scheduled_new_reqs] == ["retry-req"]
    assert next_sched.num_scheduled_tokens["retry-req"] == 19
    assert scheduler.failed_recving_kv_req_ids == set()
    assert scheduler.finished_recving_kv_req_ids == set()


def test_cancelled_load_failure_releases_buffers_without_duplicate_error(
    shared_model_config, scheduler_cls, hybrid_cache
):
    scheduler, hasher = _build_decode_scheduler(
        shared_model_config, scheduler_cls, policy="fail", hybrid=hybrid_cache
    )
    free_before = scheduler.kv_cache_manager.block_pool.get_num_free_blocks()
    sched_out = _admit_remote_kv_requests(scheduler, hasher, "bad")
    scheduler.finish_requests("bad", RequestStatus.FINISHED_ABORTED)
    # Blocks remain pinned until finished_recving arrives.
    assert "bad" in scheduler.requests
    assert scheduler.kv_cache_manager.block_pool.get_num_free_blocks() < free_before

    outputs = scheduler.update_from_output(
        sched_out,
        _no_forward_runner_output(
            KVConnectorOutput(
                finished_recving={"bad"},
                failed_recving={"bad"},
            )
        ),
    )
    assert outputs == {}
    assert "bad" not in scheduler.requests
    assert scheduler.kv_cache_manager.block_pool.get_num_free_blocks() == free_before


_DSV4_PAGE_BYTES = 4096


def _dsv4_shaped_groups() -> list[KVCacheGroupSpec]:
    """Three groups paged and cached the way DeepSeek-V4's are, scaled down.

    Put the small sliding-window pages first so using CacheConfig.block_size
    instead of the primary group's page size fails the suffix check. Only the
    compressor-state window is excluded from prefix caching.
    """
    return [
        KVCacheGroupSpec(
            ["swa"],
            dsv4_swa_spec(block_size=BLOCK_SIZE // 2, sliding_window=BLOCK_SIZE),
        ),
        KVCacheGroupSpec(
            ["state"],
            RunLocalStateSpec(
                block_size=BLOCK_SIZE // 2,
                num_kv_heads=1,
                head_size=1024,
                dtype=torch.uint8,
                sliding_window=BLOCK_SIZE,
                alignment=None,
            ),
        ),
        KVCacheGroupSpec(
            ["attn"],
            FullAttentionSpec(
                block_size=BLOCK_SIZE, num_kv_heads=1, head_size=32, dtype=torch.float16
            ),
        ),
    ]


def _schedule_stage3_load(scheduler: Scheduler, hasher, req_id: str, prompt: list[int]):
    """Admits one request the prefill replica computed all but one token of."""
    request = Request(
        req_id,
        prompt,
        SamplingParams(max_tokens=1, detokenize=False),
        None,
        block_hasher=hasher,
    )
    request.kv_transfer_params = {
        "req_id": f"src-{req_id}",
        "uuid": 7,
        "num_tokens": len(prompt) - 1,
        "src_controller_address": "10.0.0.1:8000",
        "src_job_name": "prefill",
        "src_engine_id": "p0",
        "src_data_replica_idx": 0,
        "src_parallelism": 1,
        "dst_tp_size": 1,
        "dst_dcp_size": 1,
    }
    scheduler.add_request(request)
    sched_out = scheduler.schedule()
    assert request.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    return sched_out, sched_out.kv_connector_metadata.reqs_to_load[req_id]


def _dsv4_wire_args(connector, meta, num_tokens: int):
    """The worker half's wire arguments for ``meta``, one pool tag per group."""
    worker = make_raiden_worker(
        tp_rank=0, tp_size=1, is_producer=False, block_size=BLOCK_SIZE
    )
    worker._stage3_dsv4_transfer_groups = connector._stage3_transfer_groups
    worker._stage3_dsv4_plan = tuple(
        tpu_connector._Stage3Dsv4Pool(
            f"dsv4.test.g{position}", position, group.page_tokens, _DSV4_PAGE_BYTES, 512
        )
        for position, group in enumerate(connector._stage3_transfer_groups)
    )
    _, dst_blocks, dst_counts, clip_kwargs, _, _ = worker._stage3_load_wire_args(
        meta, meta.local_block_ids, num_tokens
    )
    return dst_blocks, dst_counts, clip_kwargs


@pytest.mark.parametrize(
    ("cold_tokens", "warm_tokens", "local_hit", "kept_window_pages"),
    [
        # A longer request extends a shorter one. Its windows have moved past
        # the hit, so the windowed groups hold null blocks over the hit and
        # every live page is a destination.
        (3 * BLOCK_SIZE + 1, 5 * BLOCK_SIZE, 3 * BLOCK_SIZE, 0),
        # The same request again. The hit ends inside the windows, so the
        # state group, which the prefix cache does not cover, has live pages
        # in front of the hit, and the sliding-window group keeps two.
        (2 * BLOCK_SIZE + 5, 2 * BLOCK_SIZE + 5, 2 * BLOCK_SIZE, 2),
    ],
    ids=["hit_behind_window", "hit_inside_window"],
)
def test_dsv4_local_prefix_hit_pulls_the_suffix_into_unshared_blocks(
    shared_model_config,
    scheduler_cls,
    raiden_pd_env,
    cold_tokens,
    warm_tokens,
    local_hit,
    kept_window_pages,
):
    """A page-aligned local hit through vLLM's scheduler and block allocator.

    The connector's wire arguments are built from the block tables vLLM
    allocated, so this checks what the transfer would write over.
    """
    raiden_pd_env(
        TPU_RAIDEN_DSV4_ADMISSION="1",
        TPU_RAIDEN_TRANSFER_PARALLELISM="1",
        TPU_RAIDEN_PREFIX_AWARE_LOAD="1",
    )
    # Whether the installed tpu-sync client can skip is not under test here.
    with mock.patch.object(
        raiden_pd_validation, "_prefix_aware_load_supported", return_value=True
    ):
        scheduler, hasher = _build_decode_scheduler(
            shared_model_config,
            scheduler_cls,
            num_blocks=64,
            groups=_dsv4_shaped_groups(),
            enable_prefix_caching=True,
            real_connector=True,
        )
    connector = scheduler.connector
    assert isinstance(connector, tpu_connector.TPURaidenConnector)
    prompt = list(range(1, warm_tokens + 1))
    num_tokens = warm_tokens - 1
    page_tokens = BLOCK_SIZE // 2

    # The cold load skips nothing and sends no clip.
    cold_out, cold_meta = _schedule_stage3_load(
        scheduler, hasher, "cold", prompt[:cold_tokens]
    )
    assert (cold_meta.fail_only, cold_meta.skip_tokens) == (False, 0)
    cold_tables = scheduler.kv_cache_manager.get_block_ids("cold")
    cold_window_dropped = (cold_tokens - 1 - BLOCK_SIZE + 1) // page_tokens
    _, cold_counts, cold_clip = _dsv4_wire_args(connector, cold_meta, cold_tokens - 1)
    assert cold_counts == [
        len(cold_tables[0]) - cold_window_dropped,
        len(cold_tables[1]) - cold_window_dropped,
        len(cold_tables[2]),
    ]
    assert cold_clip == {}

    # Complete the cold load, run its last prompt token, and end the request.
    scheduler.update_from_output(
        cold_out,
        _no_forward_runner_output(
            KVConnectorOutput(finished_recving={"cold"}, failed_recving=set())
        ),
    )
    step = scheduler.schedule()
    assert step.num_scheduled_tokens == {"cold": 1}
    scheduler.update_from_output(
        step,
        ModelRunnerOutput(
            req_ids=["cold"],
            sampled_token_ids=[[5]],
            logprobs=None,
            prompt_logprobs_dict={},
            pooler_output=[],
        ),
    )
    assert "cold" not in scheduler.requests

    _, meta = _schedule_stage3_load(scheduler, hasher, "warm", prompt)
    assert scheduler.requests["warm"].num_computed_tokens == num_tokens
    assert (meta.fail_only, meta.skip_tokens) == (False, local_hit)
    tables = [list(ids) for ids in scheduler.kv_cache_manager.get_block_ids("warm")]
    assert meta.group_block_ids == tables
    attn_pages = local_hit // BLOCK_SIZE
    assert meta.local_block_ids == tables[0][local_hit // page_tokens :]

    dst_blocks, dst_counts, clip_kwargs = _dsv4_wire_args(connector, meta, num_tokens)
    # Group 0 and group 2 keep the hit and receive only the pages past it.
    # Group 1 is pulled whole: every page its window still holds.
    window_dropped = (num_tokens - BLOCK_SIZE + 1) // page_tokens
    live_window_pages = len(tables[1]) - window_dropped
    assert tables[0][:window_dropped] == [0] * window_dropped
    assert dst_counts == [
        live_window_pages - kept_window_pages,
        live_window_pages,
        len(tables[2]) - attn_pages,
    ]
    assert clip_kwargs == {
        "dst_skip_bytes": [
            kept_window_pages * _DSV4_PAGE_BYTES,
            0,
            attn_pages * _DSV4_PAGE_BYTES,
        ]
    }
    # No destination is the null block or a page the prefix cache holds, so
    # the pull cannot write over another request's cached prefix.
    blocks = scheduler.kv_cache_manager.block_pool.blocks
    assert len(set(dst_blocks)) == len(dst_blocks)
    assert all(blocks[block_id].block_hash is None for block_id in dst_blocks)
    assert 0 not in dst_blocks
