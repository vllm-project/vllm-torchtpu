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
"""
TPURaidenConnector: KV-cache connector for P/D disaggregated serving on TPU.

KV blocks move between prefill and decode engines through the Raiden
(tpu-sync) C++ transfer backend on the controller-planned Stage-3 reshard
path, and workers report send-completion metadata back to the scheduler.
``TPUConnector`` is a compatibility alias of ``TPURaidenConnector``.
"""

import dataclasses
import importlib
import json
import queue
import threading
import time
import zlib
from collections import OrderedDict, deque
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from functools import lru_cache
from typing import TYPE_CHECKING, Any, cast
from uuid import uuid4

import torch
from vllm.config import VllmConfig
from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorBase_V1,
    KVConnectorRole,
    KVConnectorTransferResults,
    SupportsHMA,
)
from vllm.distributed.kv_transfer.kv_connector.v1.metrics import (
    KVConnectorPromMetrics,
    KVConnectorStats,
    PromMetric,
    PromMetricT,
)
from vllm.distributed.parallel_state import (
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
    get_tp_group,
)
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.kv_cache_interface import KVCacheConfig, MambaSpec
from vllm.v1.request import RequestStatus

from vllm_torchtpu.tracing.annotation import TraceAnnotation

if TYPE_CHECKING:
    from tpu_sync.api.torch.kv_cache_manager import KVCacheManager
    from vllm.forward_context import ForwardContext
    from vllm.v1.core.kv_cache_manager import KVCacheBlocks
    from vllm.v1.request import Request

import vllm_torchtpu.distributed.utils as dist_utils
from vllm_torchtpu import envs as tpu_envs
from vllm_torchtpu import fold_envs, mk_envs
from vllm_torchtpu.distributed.kv_transfer.connector_metadata import (
    LoadMeta,
    ReqId,
    SendMeta,
    TPUConnectorMetadata,
)
from vllm_torchtpu.distributed.kv_transfer.raiden_pd_completion import (
    RaidenSendOutcome,
    RaidenSendResults,
    send_completion_enabled,
)
from vllm_torchtpu.distributed.kv_transfer.raiden_pd_validation import (
    is_kimi_architecture,
    raiden_qwen35_admission_topology,
    validate_raiden_pd_config,
)
from vllm_torchtpu.distributed.kv_transfer.tpu_connector_stats import (
    TpuKVConnectorPromMetrics,
    TpuKVConnectorStats,
)
from vllm_torchtpu.kernels.gdn.head_geometry import (
    GdnHeadGeometry,
    derive_gdn_head_geometry,
)
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.runner.mk_tables import assert_off_null_page
from vllm_torchtpu.runner.tpu_runner import TPUModelRunner
from vllm_torchtpu.utils import synchronize_tensors

logger = init_logger(__name__)

__all__ = [
    "TPUConnector",
    "TPURaidenConnector",
    "TPURaidenConnectorScheduler",
    "TPURaidenConnectorWorker",
    "TPUConnectorMetadata",
    "SendMeta",
    "LoadMeta",
    "stage3_fa_raiden_id_fields",
]


_STAGE3_FINISH_DEDUP_LIMIT = 4096
_STAGE3_D5_REGISTRATION_WAIT_S = 5.0
# tpu_sync GetRequestBlockStatusResponse.Status values reported by the
# reshard client's get_request_block_status probe.
_STAGE3_REGISTRY_STATUS_UNKNOWN = 1
_STAGE3_REGISTRY_STATUS_CANCELLED = 4
# Deferred-submit re-attempts ride cheap no-forward steps, which can cycle at
# kHz while a load waits; rate-limit the controller RPCs per parked request.
_STAGE3_REGISTRATION_REATTEMPT_MIN_INTERVAL_S = 0.05
_STAGE3_REGISTRATION_CANCELLED_ERROR = "Request block registration was cancelled"
# The producer scheduler's register-ahead counters (raiden_stage3_register_ahead
# events). "preempted_seen" and "aborted_seen" are the scheduler's own counts:
# every preempted request id in its outputs and every aborted request it
# finished, whether or not one had a send published ahead.
_STAGE3_AHEAD_COUNT_KEYS = (
    "published",
    "adopted",
    "released_preemption",
    "released_shorter_finish",
    "released_abort",
    "released_other",
    "preempted_seen",
    "aborted_seen",
    "conflicting_duplicates",
)
# Pool selection is vLLM policy expressed as request data: the connector names
# the manifest tags to move and raiden resolves them against both peers'
# registered manifests. Each GDN state class rides a sibling transfer with a
# T3.1: one transfer carries the FA payload plus every GDN state class
# under the base req_id/uuid; the tags below define the canonical order
# (FA first = H2D order rank 0).
_STAGE3_STATE_CLASS_TAGS = ("gdn.conv", "gdn.ssm")
_STAGE3_GLM_TRANSFER_POOL_TAGS = ("mla.nope", "mla.rope", "dsa.idx")
# Concurrent Stage-3 coordination RPCs per worker. The source controller
# handles concurrent coordinations (plan claims are per request), so a small
# pool keeps an admission burst from queueing behind one slow peer.
_STAGE3_SUBMIT_WORKERS = 4
_STAGE3_UNREACHABLE_SOURCE_BACKOFF_S = 30.0

_KV_PARAMS_ADMITTED = "_tpu_kv_params_admitted"
_KV_PARAMS_REJECTED = "_tpu_kv_params_rejected"
_STAGE3_LEGACY_ROUTING_FIELDS = frozenset(
    {"remote_block_ids", "remote_host", "remote_port"}
)


def _stage3_transfer_released(exc: BaseException) -> bool:
    """True when the failed transfer left no receiver on this engine.

    tpu_sync raises TransferReleasedError for it; older wheels lack the class.
    """
    try:
        from tpu_sync.api.torch import reshard_client
    except ImportError:
        return False
    released_error = getattr(reshard_client, "TransferReleasedError", None)
    return released_error is not None and isinstance(exc, released_error)


def _select_committed_mamba_blocks(
    block_tables: list[list[int]],
    num_speculative_blocks: int,
) -> list[int]:
    """Select each Mamba group's last committed state checkpoint.

    The final K entries are speculative, so the committed prompt-end state sits
    at -(K + 1) for speculative depth K. Any internal prefill checkpoint block
    reserved by the step sits earlier at -(K + 2) and is excluded because it
    stores an intermediate prefix state rather than the prompt-end state.
    """
    required_blocks = num_speculative_blocks + 1
    committed_blocks: list[int] = []
    for ordinal, block_ids in enumerate(block_tables):
        assert len(block_ids) >= required_blocks, (
            "Mamba block table cannot contain the committed checkpoint and "
            f"speculative checkpoints: ordinal={ordinal}, "
            f"blocks={len(block_ids)}, required={required_blocks}"
        )
        committed_blocks.append(int(block_ids[-required_blocks]))
    return committed_blocks


@dataclass(frozen=True)
class _Stage3TransferGroup:
    """One paged KV cache group Stage 3 moves, and the size of its pages.

    A cache group is the set of layers the scheduler pages together: one
    request gets one block table per group, and every layer in the group
    reads the same page numbers.
    """

    cache_group_index: int
    page_tokens: int
    window_tokens: int | None = None


# vLLM reserves block 0 as the null block and points every freed sliding-window
# entry at it, so a transfer range containing it is a range whose KV is gone.
_STAGE3_NULL_BLOCK_ID = 0


def _stage3_skipped_window_pages(
    *, num_tokens: int, page_tokens: int, window_tokens: int | None
) -> int:
    """Leading pages of a sliding-window block table that hold no live KV.

    Mirrors `SlidingWindowManager.get_num_skipped_tokens`.
    """
    if not window_tokens:
        return 0
    skipped_tokens = max(0, int(num_tokens) - int(window_tokens) + 1)
    return skipped_tokens // int(page_tokens)


def _stage3_trim_window_pages(
    block_ids: Sequence[int],
    *,
    num_tokens: int,
    page_tokens: int,
    window_tokens: int | None,
    group_label: str,
) -> list[int]:
    """`block_ids` without the dead prefix a sliding window leaves.

    The table still has one entry per page of the whole request, but the
    allocator freed the pages that fell behind the window and pointed them at
    the null block. Those entries get dropped here.
    """
    ids = [int(block_id) for block_id in block_ids]
    skipped = min(
        _stage3_skipped_window_pages(
            num_tokens=num_tokens, page_tokens=page_tokens, window_tokens=window_tokens
        ),
        len(ids),
    )
    if not skipped:
        return ids
    dropped, kept = ids[:skipped], ids[skipped:]
    if any(block_id != _STAGE3_NULL_BLOCK_ID for block_id in dropped):
        raise ValueError(
            "Stage-3 sliding-window trim dropped pages that are not the null "
            f"block: group={group_label}, dropped={dropped}, ids={ids}, "
            f"skipped={skipped}, "
            f"num_tokens={num_tokens}, page_tokens={page_tokens}, "
            f"window={window_tokens}"
        )
    if len(set(kept)) != len(kept):
        raise ValueError(
            "Stage-3 sliding-window block table still repeats a page after "
            f"trimming: group={group_label}, kept={kept}, ids={ids}, "
            f"skipped={skipped}, "
            f"num_tokens={num_tokens}, page_tokens={page_tokens}, "
            f"window={window_tokens}"
        )
    return kept


def _stage3_recycled_transfer_pages(
    block_ids: Sequence[int],
    *,
    num_tokens: int,
    page_tokens: int,
    window_tokens: int | None,
) -> int:
    """Counts the pages this send would carry that the allocator already freed.

    vLLM points a freed sliding-window page at block 0. We predict how many
    leading pages are freed and skip that many, so this counts only the block 0
    entries left after the skip, not every one in the table.
    """
    skipped = _stage3_skipped_window_pages(
        num_tokens=num_tokens, page_tokens=page_tokens, window_tokens=window_tokens
    )
    return sum(
        1
        for block_id in tuple(block_ids)[skipped:]
        if int(block_id) == _STAGE3_NULL_BLOCK_ID
    )


def _stage3_group_window_tokens(group_spec: Any) -> int | None:
    """The sliding window of a cache group, or None if it is full attention."""
    # A UniformTypeKVCacheSpecs wrapper has no sliding_window of its own, and
    # its layers are uniform, so any one of them answers for the group.
    specs = getattr(group_spec, "kv_cache_specs", None)
    if specs:
        group_spec = next(iter(specs.values()))
    window = getattr(group_spec, "sliding_window", None)
    return int(window) if window else None


def _stage3_transfer_groups(
    kv_cache_groups: Sequence[Any],
    *,
    multi_group: bool,
) -> tuple[_Stage3TransferGroup, ...]:
    """The KV cache groups whose pages Stage 3 transfers, in group order.

    Mamba groups are excluded because their state does not travel as pages. It
    goes over the ``gdn.conv`` and ``gdn.ssm`` tags as one checkpoint, handed
    over separately as ``mamba_block_ids``.

    Each group carries its own ``page_tokens`` because DSv4's groups page at
    different sizes, its SWA block being an eighth of its CSA block, so no one
    connector-wide page size validates them all.

    ``multi_group`` is checked both ways. Qwen3.5 and GLM must have exactly one
    group; DSv4 must have several. A single-group DSv4 plan would otherwise
    fail much later, in the worker, looking for the per-group block tables the
    scheduler never sent.
    """
    groups = tuple(
        _Stage3TransferGroup(
            cache_group_index=index,
            page_tokens=int(group.kv_cache_spec.block_size),
            window_tokens=_stage3_group_window_tokens(group.kv_cache_spec),
        )
        for index, group in enumerate(kv_cache_groups)
        if not isinstance(group.kv_cache_spec, MambaSpec)
    )
    if not groups:
        raise ValueError(
            "Stage-3 resharding requires at least one non-Mamba KV cache "
            f"group, got {len(tuple(kv_cache_groups))} group(s)"
        )
    if not multi_group and len(groups) != 1:
        raise ValueError(
            "Stage-3 Qwen3.5 resharding requires exactly one "
            f"full-attention KV cache group, got "
            f"{[group.cache_group_index for group in groups]}"
        )
    if multi_group and len(groups) < 2:
        raise ValueError(
            "Stage-3 DSv4 resharding expects several KV cache groups paging "
            "at different sizes, got "
            f"{[group.cache_group_index for group in groups]}. A model with "
            "one group does not need DSv4 admission; run it without "
            "TPU_RAIDEN_DSV4_ADMISSION=1"
        )
    return groups


@dataclass(frozen=True)
class _Stage3Dsv4Pool:
    """One tag in the DSv4 transfer plan, and the geometry to move it."""

    # e.g. `dsv4.csa.nope.g0`; the suffix names the kv cache group whose block
    # table addresses these bytes.
    tag: str
    # Index into `SendMeta.group_block_ids`. That list skips Mamba groups, so
    # this is not a kv-cache-group index. Tags of one group share a position,
    # as `dsv4.csa.nope.g0` and `dsv4.csa.rope.g0` do.
    plan_position: int
    page_tokens: int
    live_bytes_per_block: int
    # Rows per page is `live_bytes_per_block // row_bytes`, not `page_tokens`:
    # CSA NoPE packs four tokens into a row and RoPE sixteen.
    row_bytes: int


@dataclass(frozen=True)
class _Stage3Dsv4GroupPages:
    """One cache group's transferable pages, and the tokens they hold.

    A windowed group's table opens with null blocks, so the dead pages and the
    tokens they would have covered come off the front together.
    """

    pages: list[int]
    num_tokens: int


@dataclass
class _Stage3FoldInflight:
    """Fold programs dispatched together, and the event recorded behind them."""

    event: Any
    markers: list[Any]
    req_ids: list[str]
    # req_id -> (destination ordinals, digest tensors by pool role) for
    # checked loads.
    digests: dict[str, tuple[list[int], dict[str, list[Any]]]]
    dispatched_at: float
    # When the poll saw the event fire (host clock).
    done_at: float = 0.0
    polls: int = 0
    # The metadata step that named the loads.
    step: int = -1
    # Groups of each program's bucket, in launch order.
    buckets: list[int] = dataclasses.field(default_factory=list)


@dataclass(frozen=True)
class _Stage3FoldPlan:
    """One submitted folded load, as a consumer rank folds it."""

    groups: tuple[tuple[tuple[int, ...], tuple[int, ...]], ...]
    targets: tuple[int, ...]
    check: bool
    source_req_id: str
    num_tokens: int
    # Groups below this one are held by the local prefix (whole groups).
    first_group: int


@dataclass
class _Stage3PendingSubmit:
    """One consumer load parked because the producer's request-block
    registrations were not yet visible at the source controller.

    The registration travels out-of-band and reaches the producer workers
    no later than the scheduler step after the finish response (a producer
    that registers ahead does so in the prompt-completing step), so a
    consumer query can legitimately arrive first. Instead of spinning the worker step
    in an inline poll, the request is re-attempted once per scheduler step
    from get_finished() until defer_deadline.
    """

    req_meta: Any
    source_req_id: str
    destination_req_id: str
    uuid: int
    num_tokens: int
    local_blocks: list
    dst_controller_address: str
    dst_units: list
    # None = legacy inline-poll mode (the entry is then never parked).
    defer_deadline: float | None
    first_attempt_s: float
    wait_logged: bool = False
    # RPC rate limiting for re-attempts.
    last_attempt_s: float = 0.0
    # The prepared coordination call, staged once per submission and reused
    # by every re-attempt (_Stage3SubmitTask).
    task: Any = None


@dataclass(frozen=True)
class _Stage3SubmitTask:
    """One staged source-controller coordination call.

    Everything scheduler-visible about the request is recorded in the worker
    tables before the task is created, so executing the RPC needs no
    connector state beyond the facade and the prepared call arguments.
    """

    pending: _Stage3PendingSubmit
    skip_tokens: int
    fa_skip_bytes: int
    source_units: int
    facade: Any
    call_kwargs: dict[str, Any]
    # Legacy inline-poll mode: the RPC call itself retries a missing producer
    # registration for a short bounded interval instead of reporting it.
    retry_inline: bool


@dataclass(frozen=True)
class _Stage3SubmitOutcome:
    """Result of one coordination RPC, applied on the model-runner thread."""

    task: _Stage3SubmitTask
    error: BaseException | None
    submit_ms: float
    # Unix timestamp when the RPC was issued; paces re-attempts.
    attempted_at: float


@dataclass(frozen=True)
class _Stage3RegisteredSend:
    """Worker-local D5 registration retained until terminal send state."""

    uuid: int
    local_block_ids: tuple[int, ...]
    num_tokens: int
    expiration_time: float
    # Registered ahead of the scheduler's finish: expiration_time is
    # infinite and the status probe skips the request until
    # finished_req_ids names it.
    finish_pending: bool = False
    # Published in the prompt-completing step (SendMeta.registered_ahead),
    # and the Unix times of the registration and, for such a send, of the
    # finish that armed it; the sender-complete event reports both spans.
    registered_ahead: bool = False
    registered_at: float = 0.0
    finished_at: float = 0.0


def _get_extra_config(vllm_config: VllmConfig) -> dict[str, Any]:
    config = vllm_config.kv_transfer_config
    if config is None:
        return {}
    return config.kv_connector_extra_config or {}


def _as_int(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return int(value) if value.is_integer() else None
    if isinstance(value, str):
        try:
            return int(value.strip())
        except ValueError:
            return None
    return None


def _as_str(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    return value.strip() or None


def stage3_fa_raiden_id_fields(
    *,
    job_name: str,
    engine_id: str,
    dp_rank: int,
    transfer_rank: int = 0,
    is_producer: bool = True,
    per_rank_unit: bool | None = None,
) -> dict[str, Any]:
    """Build the canonical Stage-3 FA work-unit identity.

    `per_rank_unit` names one unit per transfer rank (`<engine>-rank<k>`);
    it defaults to `is_producer`, and a pipeline-parallel consumer sets it
    because each of its stages is its own destination unit. A TP-sharded
    consumer also sets it because every shard is an independent destination
    unit.
    """
    job_name = str(job_name).strip()
    engine_id = str(engine_id).strip()
    dp_rank = int(dp_rank)
    transfer_rank = int(transfer_rank)
    if not job_name:
        raise ValueError("Stage-3 Raiden job_name must not be empty")
    if not engine_id:
        raise ValueError("Stage-3 Raiden engine_id must not be empty")
    if dp_rank < 0:
        raise ValueError("Stage-3 Raiden dp_rank must be non-negative")
    if transfer_rank < 0:
        raise ValueError("Stage-3 Raiden transfer_rank must be non-negative")
    if per_rank_unit is None:
        per_rank_unit = is_producer
    replica_id = f"{engine_id}-rank{transfer_rank}" if per_rank_unit else engine_id
    return {
        "job_name": job_name,
        "job_replica_id": replica_id,
        "data_name": "kv.fa",
        "data_replica_idx": dp_rank,
    }


def _use_per_layer_pool_tags() -> bool:
    return bool(tpu_envs.TPU_RAIDEN_POOL_TAGS_PER_LAYER)


def _pipeline_parallel_size(vllm_config: VllmConfig) -> int:
    parallel_config = vllm_config.parallel_config
    if parallel_config is None:
        return 1
    return int(parallel_config.pipeline_parallel_size or 1)


def _engine_is_pipeline(vllm_config: VllmConfig) -> bool:
    """A pipeline-parallel engine: each stage transfers its own layers, so
    the transfer ranks are the pipeline stages (or their PCP ranks)."""
    return _pipeline_parallel_size(vllm_config) > 1


def _pipeline_stage_pcp_size(vllm_config: VllmConfig) -> int:
    """PCP ranks inside each pipeline stage: a PP x PCP stage splits its
    layers' tokens and GDN heads over them; 1 without PCP or pipeline."""
    if not _engine_is_pipeline(vllm_config):
        return 1
    return int(vllm_config.parallel_config.prefill_context_parallel_size or 1)


def _reshard_store_mode() -> bool:
    """In-engine hosting: the reshard service lives in each engine's rank-0
    worker (an in-process KVCacheStore), not an external controller."""
    return str(tpu_envs.TPU_RAIDEN_RESHARD_IMPL).strip().lower() == "store"


def _raiden_seq_on_lane_layout() -> bool:
    """Decision D1: the batched-RPA seq-along-lane FA pool (either kernel
    flag) is declared and lowered by the stand-alone ``raiden/seq_on_lane.py``
    module; the token-major path is untouched."""
    from vllm import envs as vllm_envs

    return vllm_envs.VLLM_KV_CACHE_LAYOUT == "HND"


def _raiden_dst_shards() -> int:
    configured = tpu_envs.TPU_RAIDEN_DST_SHARDS
    shards = 1 if configured is None else int(configured)
    if shards <= 0:
        raise ValueError("TPU_RAIDEN_DST_SHARDS must be positive")
    return shards


def _raiden_dst_dcp_size(vllm_config: VllmConfig) -> int:
    """Destination geometry needed before the producer publishes its spans."""
    degree = int(
        _get_extra_config(vllm_config).get(
            "destination_decode_context_parallel_size", 1
        )
    )
    if degree <= 0 or _raiden_dst_shards() % degree:
        raise ValueError("destination DCP size must divide destination TP size")
    return degree


def _raiden_dst_interleave_tokens(vllm_config: VllmConfig) -> int:
    interleave = _as_int(
        _get_extra_config(vllm_config).get("destination_cp_kv_cache_interleave_size")
    )
    if interleave is None or interleave <= 0:
        raise ValueError("destination_cp_kv_cache_interleave_size should be > 0")
    return interleave


def _reshard_advertise_host(dp_rank: int) -> str:
    configured_hosts = str(tpu_envs.TPU_RAIDEN_ADVERTISE_HOST).strip()
    hosts = [host.strip() for host in configured_hosts.split(",")]
    if not configured_hosts or any(not host for host in hosts):
        raise ValueError(
            "TPU_RAIDEN_ADVERTISE_HOST is required when TPU_RAIDEN_RESHARD_IMPL=store"
        )
    if len(hosts) == 1:
        return hosts[0]
    if dp_rank < 0 or dp_rank >= len(hosts):
        raise ValueError(
            "TPU_RAIDEN_ADVERTISE_HOST has no host for data-parallel rank "
            f"{dp_rank}: configured_hosts={len(hosts)}"
        )
    return hosts[dp_rank]


def _reshard_service_port(dp_rank: int) -> int:
    return int(tpu_envs.TPU_RAIDEN_RESHARD_PORT_BASE) + int(dp_rank)


def _reshard_service_address(dp_rank: int) -> str:
    return f"{_reshard_advertise_host(dp_rank)}:{_reshard_service_port(dp_rank)}"


def _reshard_dispatch_address(dp_rank: int) -> str:
    port = int(tpu_envs.TPU_RAIDEN_STORE_DISPATCH_PORT_BASE) + int(dp_rank)
    return f"{_reshard_advertise_host(dp_rank)}:{port}"


def _resolved_reshard_controller_address(dp_rank: int) -> str:
    """The address the facade dials and the handoff advertises: the
    per-engine in-process store under store mode, else the role-level
    external controller from the environment."""
    if _reshard_store_mode():
        return _reshard_service_address(dp_rank)
    return str(tpu_envs.TPU_RAIDEN_CONTROLLER_ADDRESS).strip()


def _use_raiden_glm_admission() -> bool:
    return tpu_envs.use_raiden_glm_admission()


def _raiden_glm_dcp_identity() -> bool:
    """GLM TP/DCP producer -> TP/DCP decode, each rank shipping its own pages.
    The fold sets TPU_RAIDEN_GLM_DCP_IDENTITY as well and takes its place."""
    return (
        _use_raiden_glm_admission()
        and bool(tpu_envs.TPU_RAIDEN_GLM_DCP_IDENTITY)
        and not _raiden_glm_dcp_fold()
    )


def _raiden_glm_dcp_fold() -> int:
    """The ratio of a GLM DCP producer feeding a decode at its DCP size divided
    by it (TPU_RAIDEN_GLM_DCP_FOLD), else 0."""
    return fold_envs.raiden_glm_dcp_fold()


def _raiden_glm_dcp_fold_lane_wire() -> bool:
    """Whether the fold ships one copy of a page, producer rank r to decode TP
    rank r, and exchanges the lanes' slots in the fold program
    (TPU_RAIDEN_GLM_DCP_FOLD_WIRE=lane)."""
    return fold_envs.raiden_glm_dcp_fold_lane_wire()


# A fold consumer rank reports a load ready (landed, or its receive ended
# without landing) as one entry of its finished_recving: this prefix, the
# Stage-3 transfer uuid, the request id. vLLM's KVOutputAggregator counts it
# across the ranks like a received id, and the scheduler-side connector strips
# it in update_connector_output before the scheduler reads the set.
_GLM_DCP_FOLD_READY_PREFIX = "__glm_dcp_fold_ready__:"


# The transfer check's pool roles: a GLM layer's latent and rotary caches,
# then its indexer K cache.
_GLM_DCP_FOLD_POOL_ROLES = ("latent", "rotary", "index")


def _glm_dcp_fold_ready_key(uuid: int, req_id: str) -> str:
    return f"{_GLM_DCP_FOLD_READY_PREFIX}{int(uuid)}:{req_id}"


def _glm_dcp_fold_parse_ready(key: str) -> tuple[int, str] | None:
    """(uuid, request id) of a ready report, None for any other entry."""
    if not key.startswith(_GLM_DCP_FOLD_READY_PREFIX):
        return None
    uuid, req_id = key[len(_GLM_DCP_FOLD_READY_PREFIX) :].split(":", 1)
    return int(uuid), req_id


def _glm_dcp_fold_smoke(vllm_config: Any) -> dict[str, Any]:
    """Smoke-only settings of the fold: kv_connector_extra_config
    ["glm_dcp_fold_smoke"] of the KV transfer config. They live there rather
    than in the environment because every variable registered in envs.py
    enters the TPU compile hash and the KV transfer config enters none, so a
    smoke restores the compile cache of a run without them.

    Keys: ``check_every`` selects loads for the transfer check as
    TPU_RAIDEN_GLM_DCP_FOLD_CHECK does; ``probe_lanes`` is the lane probe's
    list as TPU_RAIDEN_GLM_DCP_FOLD_PROBE_LANES gives it; ``test`` turns on
    fault injection (_glm_dcp_fold_test_hooks).
    """
    transfer = vllm_config.kv_transfer_config
    if transfer is None:
        return {}
    return dict(
        (transfer.kv_connector_extra_config or {}).get("glm_dcp_fold_smoke") or {}
    )


def _glm_dcp_fold_test_hooks(vllm_config: Any) -> dict[str, float] | None:
    """Fault injection for the fold's smoke (the smoke settings' ``test``
    entry), else None.

    A load whose request id contains a marker takes one path:
    ``foldhold`` is reported ready ``hold_s`` (5) seconds late by TP rank
    ``hold_rank`` (15); ``foldfail`` lands as a receive failure on TP rank
    ``fail_rank`` (5); ``foldfailall`` lands as a receive failure on every
    rank; ``foldfailmost`` lands as a receive failure on every rank but
    ``hold_rank``, which reports ready ``hold_s`` late; ``foldnamedelay`` is
    named ``name_delay_s`` (10) seconds after its last ready report. The
    scheduler's own aborts (``foldreadyabort``, ``foldnameabort``) are in
    core/glm_dcp_fold_scheduler.
    """
    test = _glm_dcp_fold_smoke(vllm_config).get("test")
    if not test:
        return None
    hooks = {"hold_rank": 15.0, "hold_s": 5.0, "fail_rank": 5.0, "name_delay_s": 10.0}
    hooks.update({key: float(value) for key, value in dict(test).items()})
    logger.warning("GLM DCP fold smoke fault injection on: %s", hooks)
    return hooks


def _glm_dcp_fold_probe_lanes(vllm_config: Any, is_producer: bool) -> tuple[int, ...]:
    """The lane probe's landing ranks (TPU_RAIDEN_GLM_DCP_FOLD_PROBE_LANES), one
    a DCP shard in shard order, or () when the probe is off. A producer only
    reads whether it is on."""
    text = str(
        fold_envs.TPU_RAIDEN_GLM_DCP_FOLD_PROBE_LANES
        or _glm_dcp_fold_smoke(vllm_config).get("probe_lanes")
        or ""
    )
    if not text:
        return ()
    if not _raiden_glm_dcp_fold():
        raise ValueError("TPU_RAIDEN_GLM_DCP_FOLD_PROBE_LANES needs the fold")
    if _raiden_glm_dcp_fold_lane_wire():
        # The lane program exchanges over every lane of a shard.
        raise ValueError(
            "TPU_RAIDEN_GLM_DCP_FOLD_PROBE_LANES runs a subset of the lanes; "
            "TPU_RAIDEN_GLM_DCP_FOLD_WIRE=lane needs every lane"
        )
    lanes = tuple(int(x) for x in text.split(","))
    if is_producer:
        return lanes
    parallel = vllm_config.parallel_config
    dcp = int(parallel.decode_context_parallel_size)
    tp = int(parallel.tensor_parallel_size)
    # TP rank 0 submits every load and applies its outcome first, so it lands.
    if (
        len(lanes) != dcp
        or lanes[0] != 0
        or any(
            lane % dcp != shard or not 0 <= lane < tp
            for shard, lane in enumerate(lanes)
        )
    ):
        raise ValueError(
            "TPU_RAIDEN_GLM_DCP_FOLD_PROBE_LANES must list one TP rank a DCP "
            f"shard in shard order (rank % {dcp} == position, rank < {tp}), "
            f"starting with 0; got {text!r}"
        )
    return lanes


def _raiden_glm_dcp_whole_pages() -> bool:
    """A GLM DCP transfer that ships whole pages: identity or fold."""
    return _raiden_glm_dcp_identity() or _raiden_glm_dcp_fold() > 0


def _glm_dcp_staging_pages(vllm_config: Any, *, is_producer: bool) -> int:
    """Counts the pages a max-length request takes from one rank's staging
    under a GLM DCP whole-page transfer: one per scheduler block of
    block_size * DCP tokens; a fold consumer lands whole groups of fold
    pages, or one page a group under the lane wire."""
    dcp_size = int(vllm_config.parallel_config.decode_context_parallel_size)
    block_tokens = int(vllm_config.cache_config.block_size) * max(dcp_size, 1)
    max_model_len = int(vllm_config.model_config.max_model_len)
    pages = max(1, (max_model_len + block_tokens - 1) // block_tokens)
    fold = _raiden_glm_dcp_fold()
    if fold and not is_producer:
        # fold * ceil(max_model_len / (page * DCP * fold)), or the groups alone.
        groups = -(-pages // fold)
        pages = groups if _raiden_glm_dcp_fold_lane_wire() else fold * groups
    return pages


def _check_glm_dcp_transfer_modes() -> None:
    if _raiden_glm_dcp_fold() and not tpu_envs.TPU_RAIDEN_GLM_DCP_IDENTITY:
        # indexer_kv_layout (streamindex_topk.py) and the interleave guard
        # (vllm_torchtpu/__init__.py) read the identity switch alone; without
        # it the indexer K cache falls back to HEAD_ALONG_SUBLANE and vLLM
        # resets the interleave, so the fold's pages would not match.
        raise ValueError(
            "TPU_RAIDEN_GLM_DCP_FOLD needs TPU_RAIDEN_GLM_DCP_IDENTITY=1 on both "
            "peers: that switch keeps the SEQ_ALONG_LANE indexer K cache and the "
            "configured interleave the fold ships and re-deals"
        )
    wire = fold_envs.TPU_RAIDEN_GLM_DCP_FOLD_WIRE
    if wire not in fold_envs.GLM_DCP_FOLD_WIRES:
        raise ValueError(
            f"TPU_RAIDEN_GLM_DCP_FOLD_WIRE={wire!r} is not one of "
            f"{fold_envs.GLM_DCP_FOLD_WIRES}"
        )
    if wire and not _raiden_glm_dcp_fold():
        raise ValueError(
            f"TPU_RAIDEN_GLM_DCP_FOLD_WIRE={wire!r} needs TPU_RAIDEN_GLM_DCP_FOLD"
        )


def _glm_dcp_fold_geometry(vllm_config: VllmConfig, fold: int) -> Any:
    from vllm_torchtpu.distributed.kv_transfer.raiden.glm_dcp_fold import (
        FoldGeometry,
    )

    return FoldGeometry(
        fold=fold,
        page_tokens=int(vllm_config.cache_config.block_size),
        interleave=int(vllm_config.parallel_config.cp_kv_cache_interleave_size),
    )


def _glm_dcp_fold_check_selected(vllm_config: Any, source_req_id: str) -> bool:
    """Whether a load joins the fold's transfer check. Both peers pick by the
    producer's request id, so the same loads are checked on both."""
    every = int(
        fold_envs.TPU_RAIDEN_GLM_DCP_FOLD_CHECK
        or _glm_dcp_fold_smoke(vllm_config).get("check_every")
        or 0
    )
    return every > 0 and zlib.crc32(str(source_req_id).encode()) % every == 0


def glm_dcp_fold_scratch_pages_a_load() -> int:
    """Scratch blocks one fold load holds at most: one under the lane wire (its
    head group's landing block), else the partial groups at its head and tail
    (glm_dcp_fold.fold_scratch_counts)."""
    fold = _raiden_glm_dcp_fold()
    return 1 if _raiden_glm_dcp_fold_lane_wire() else 2 * (fold - 1)


def glm_dcp_fold_scheduler_reserve(
    vllm_config: VllmConfig, kv_cache_config: Any
) -> tuple[Any, tuple[int, ...]]:
    """Splits a fold decode's KV pool between its scheduler and the fold.

    Under TPU_RAIDEN_GLM_DCP_FOLD a consumer keeps the top block ids of its
    pool as landing scratch: the scheduler gets a config with that many fewer
    blocks, so its BlockPool never holds, hashes or frees them. The workers'
    caches keep every block. Returns the scheduler's config and the reserved
    ids.

    The reserve is --max-num-inflight-kv-loads times the scratch one load
    holds: a load holds its scratch from its allocation to its received
    aggregate, the span vLLM counts it in flight.

    A fold consumer refuses to start under a MultiConnector: its ranks' ready
    reports ride in finished_recving, and only this connector strips them
    (TPURaidenConnectorScheduler.update_connector_output), so a connector in
    front of it would read them as received ids.
    """
    transfer = vllm_config.kv_transfer_config
    if not _raiden_glm_dcp_fold() or transfer is None or not transfer.is_kv_consumer:
        return kv_cache_config, ()
    if str(transfer.kv_connector or "").endswith("MultiConnector"):
        raise ValueError(
            "TPU_RAIDEN_GLM_DCP_FOLD on a consumer needs TPURaidenConnector as "
            f"its only KV connector; got {transfer.kv_connector}"
        )
    if transfer.is_kv_producer:
        return kv_cache_config, ()
    inflight = vllm_config.scheduler_config.max_num_inflight_kv_loads
    if not inflight:
        raise ValueError(
            "TPU_RAIDEN_GLM_DCP_FOLD on a consumer needs --max-num-inflight-kv-loads, "
            "which sizes the fold's scratch reserve"
        )
    per_load = glm_dcp_fold_scratch_pages_a_load()
    reserve = int(inflight) * per_load
    num_blocks = int(kv_cache_config.num_blocks)
    if not 0 < reserve < num_blocks - 1:
        raise ValueError(
            f"the GLM DCP fold's scratch reserve of {reserve} blocks "
            f"(--max-num-inflight-kv-loads {inflight} x {per_load}) must leave "
            f"the scheduler blocks out of {num_blocks}"
        )
    scheduler_config = dataclasses.replace(
        kv_cache_config, num_blocks=num_blocks - reserve
    )
    logger.info(
        "GLM_DCP_FOLD_SCRATCH_RESERVE pages=%d inflight_cap=%d pages_a_load=%d "
        "wire=%s pool_blocks=%d scheduler_blocks=%d first_id=%d",
        reserve,
        int(inflight),
        per_load,
        "lane" if _raiden_glm_dcp_fold_lane_wire() else "copies",
        num_blocks,
        num_blocks - reserve,
        num_blocks - reserve,
    )
    return scheduler_config, tuple(range(num_blocks - reserve, num_blocks))


# Phases of a fold dispatch, timed on the host: the storage-pointer assert
# before it, the pools' flush, the index uploads, the program launches, the
# transfer-check digests and the event record.
_GLM_DCP_FOLD_DISPATCH_PHASES = (
    "ptr_before",
    "flush",
    "upload",
    "launch",
    "digest",
    "event",
)
_GLM_DCP_FOLD_SLOW_DISPATCH_MS = 100.0
# A lane dispatch whose event has not fired in this long ends the process.
_GLM_DCP_FOLD_LANE_WATCHDOG_S = 30.0
# Scheduler passes after which a staging deferral that stopped asking is dropped.
_STAGING_DEFERRAL_STALE_STEPS = 1000


def _dynamo_graph_count() -> int:
    """Graphs Dynamo has compiled in this process."""
    from torch._dynamo.utils import counters

    return int(counters["stats"].get("unique_graphs", 0))


def _tpu_event_done(event: Any) -> bool:
    """Whether the work enqueued before a torch.tpu.Event has executed.
    torch_tpu releases without Event.query() wait on it instead."""
    try:
        return bool(event.query())
    except NotImplementedError:
        event.synchronize()
        return True


def _check_glm_dcp_fold_scheduler(vllm_config: VllmConfig) -> None:
    """A fold consumer's scratch reserve is split off in the fold scheduler's
    constructor; refuse any other scheduler at start-up."""
    from vllm_torchtpu.core.glm_dcp_fold_scheduler import _GlmDcpFoldMixin

    scheduler_cls = vllm_config.scheduler_config.get_scheduler_cls()
    if not (
        isinstance(scheduler_cls, type) and issubclass(scheduler_cls, _GlmDcpFoldMixin)
    ):
        raise ValueError(
            "TPU_RAIDEN_GLM_DCP_FOLD on a consumer needs --scheduler-cls "
            "vllm_torchtpu.core.glm_dcp_fold_scheduler.GlmDcpFoldAsyncScheduler or "
            f"GlmDcpFoldScheduler (its scratch reserve); got {scheduler_cls}"
        )


def _glm_indexer_seq_along_lane(vllm_config: VllmConfig) -> bool:
    """Whether the GLM indexer K cache was allocated SEQ_ALONG_LANE, which
    only the whole-page DCP transfers (identity, fold) admit."""
    if not _raiden_glm_dcp_whole_pages():
        return False
    from vllm_torchtpu.kernels.deepseek_v4.streamindex_topk import (
        KVLayout,
        indexer_kv_layout,
    )

    block_size = int(vllm_config.cache_config.block_size)
    return indexer_kv_layout(block_size) == KVLayout.SEQ_ALONG_LANE


def _use_raiden_dsv4_admission() -> bool:
    return bool(
        tpu_envs.TPU_USE_RAIDEN_KV_CACHE_MANAGER and tpu_envs.TPU_RAIDEN_DSV4_ADMISSION
    )


def _is_kimi(vllm_config: VllmConfig) -> bool:
    return is_kimi_architecture(vllm_config)


def _uses_tp_stage3_source(vllm_config: VllmConfig) -> bool:
    """Whether the producer's TP ranks are transfer ranks."""
    return (_use_raiden_glm_admission() and not _engine_is_pipeline(vllm_config)) or (
        bool(tpu_envs.TPU_USE_RAIDEN_KV_CACHE_MANAGER)
        and bool(tpu_envs.TPU_RAIDEN_KIMIK3_ADMISSION)
        and _is_kimi(vllm_config)
    )


def stage3_register_ahead_enabled(vllm_config: VllmConfig) -> bool:
    """Whether a Stage-3 producer publishes a request's send in the step
    that completes its prompt rather than at the finish.

    Always for a pipeline producer, whose last stage would otherwise
    register several steps late. By TPU_RAIDEN_STAGE3_REGISTER_AHEAD for
    PCP, TP and DP producers and for GLM admission producers on TP or DCP:
    their finish-time registration rides the step after the finish
    response, and under async scheduling that step first waits for the
    next batch's forward (and, with a drafter, for every KV write) before
    it registers, so the consumer's load parks on the deferred-submit path
    for a whole prefill step. A GLM pipeline producer, DSv4 and Kimi-K3
    keep finish-time registration.

    This is the one decision: the scheduler publishes by it, a worker
    accepts a send published ahead only under it, and the runner fences
    the drafter's KV writes under the sampled-token copy by it
    (TPUModelRunner._fence_spec_kv_under_token_copy). A send registered
    ahead skips the finish-time sync (process_send_load), so the fence is
    what orders its drafter's writes before the consumer's read."""
    transfer_config = vllm_config.kv_transfer_config
    if transfer_config is None or not transfer_config.is_kv_producer:
        return False
    if _use_raiden_dsv4_admission():
        return False
    pipeline = _engine_is_pipeline(vllm_config)
    if _use_raiden_glm_admission():
        return not pipeline and dist_utils.get_stage3_register_ahead_enabled()
    if _uses_tp_stage3_source(vllm_config):
        return False
    return pipeline or dist_utils.get_stage3_register_ahead_enabled()


def _stage3_producer_family(vllm_config: VllmConfig) -> str:
    """The producer family stage3_register_ahead_enabled decides for."""
    if _use_raiden_dsv4_admission():
        return "dsv4"
    pipeline = _engine_is_pipeline(vllm_config)
    if _use_raiden_glm_admission():
        return "glm_pp" if pipeline else "glm_tp_dcp"
    if _uses_tp_stage3_source(vllm_config):
        return "kimi_k3"
    return "pp" if pipeline else "pcp_tp_dp"


def _drafter_writes_fenced(runner: TPUModelRunner) -> bool:
    """Whether every KV write of the runner's drafter is ordered before the
    step's sampled tokens reach the host once the runner fences.

    The fence enqueues the drafter's graph through its drafts, so it
    orders the writes only of a drafter whose drafts are one tensor. A
    bucketed drafter (DFlash) returns a list; only the DSpark P/D
    producer, which skips drafting and synchronizes every deferred tensor
    after its handoff, still orders them. A runner with no hidden-state
    drafter writes no KV past the forward."""
    if not getattr(runner, "_is_async_drafter", False):
        return True
    if not getattr(runner.drafter, "bucketed_drafts", False):
        return True
    return bool(runner._is_dspark_pd_producer)


def _prefix_aware_load_requested() -> bool:
    return bool(tpu_envs.TPU_RAIDEN_PREFIX_AWARE_LOAD)


@lru_cache(maxsize=1)
def _prefix_aware_load_supported() -> bool:
    """Whether the installed reshard client can encode suffix clips.

    Capability/version skew is a performance concern, not a serving-fatal
    condition: callers fall back to decode-local computation on partial hits.
    """
    try:
        from tpu_sync.api.torch import reshard_client as _reshard_client

        return bool(getattr(_reshard_client, "SUPPORTS_DST_SKIP_BYTES", False))
    except Exception as exc:  # pylint: disable=broad-except
        logger.warning(
            "Could not probe tpu-sync dst_skip_bytes support; prefix-aware "
            "loads will fall back to decode-local computation: %s",
            exc,
        )
        return False


def _prefix_aware_load_enabled() -> bool:
    """Whether suffix-only Stage-3 loads are requested and supported."""
    return _prefix_aware_load_requested() and _prefix_aware_load_supported()


def _split_held_stage3_loads(
    metadata: TPUConnectorMetadata,
) -> tuple[TPUConnectorMetadata, TPUConnectorMetadata | None]:
    """Splits a consumer's load entries into those handled now and the
    held ones that start a transfer, each in scheduler order.

    Release-only and fail-only entries start no transfer and join no TP
    vote; they stay with the entries handled now, as does anything that is
    not Stage-3 load metadata (_submit_stage3_loads rejects it there).
    """
    now: dict[str, Any] = {}
    held: dict[str, Any] = {}
    for req_id, req_meta in metadata.reqs_to_load.items():
        starts_transfer = (
            isinstance(req_meta, LoadMeta)
            and not req_meta.release_only
            and not req_meta.fail_only
        )
        (held if starts_transfer else now)[req_id] = req_meta
    if not held:
        return metadata, None
    return (
        TPUConnectorMetadata(reqs_to_load=now),
        TPUConnectorMetadata(reqs_to_load=held),
    )


class TPURaidenConnector(KVConnectorBase_V1, SupportsHMA):
    """Raiden Stage-3 P/D connector that reports worker send outcomes."""

    @property
    def owns_raiden_telemetry_drain(self) -> bool:
        """Whether this connector's worker drains Raiden C++ telemetry samples.

        Only the Raiden worker drains; the scheduler role never does.
        """
        worker = self.connector_worker
        return (
            isinstance(worker, TPURaidenConnectorWorker)
            and worker.owns_raiden_telemetry_drain
        )

    @owns_raiden_telemetry_drain.setter
    def owns_raiden_telemetry_drain(self, value: bool) -> None:
        worker = self.connector_worker
        if isinstance(worker, TPURaidenConnectorWorker):
            worker.owns_raiden_telemetry_drain = value

    @property
    def supports_divergent_local_hybrid_hits(self) -> bool:
        """Stage-3 suffix loads also restore the committed Mamba state."""
        return (
            not self._kv_transfer_config.is_kv_producer and _prefix_aware_load_enabled()
        )

    def __init__(
        self,
        vllm_config: VllmConfig,
        role: KVConnectorRole,
        kv_cache_config: KVCacheConfig,
    ):
        super().__init__(vllm_config, role, kv_cache_config)
        assert vllm_config.kv_transfer_config is not None
        validate_raiden_pd_config(vllm_config)
        # pyrefly: ignore[bad-override-mutable-attribute]
        self._connector_metadata: TPUConnectorMetadata | None = None
        self._stage3_transfer_groups: tuple[_Stage3TransferGroup, ...] = (
            _stage3_transfer_groups(
                kv_cache_config.kv_cache_groups,
                multi_group=_use_raiden_dsv4_admission(),
            )
        )
        self._stage3_fa_group_index = self._stage3_transfer_groups[0].cache_group_index
        self._stage3_mamba_group_indices: list[int] = []
        speculative_depths: set[int] = set()
        for index, group in enumerate(kv_cache_config.kv_cache_groups):
            spec = group.kv_cache_spec
            if isinstance(spec, MambaSpec):
                self._stage3_mamba_group_indices.append(index)
                speculative_depths.add(spec.num_speculative_blocks)
        assert len(speculative_depths) <= 1, (
            "Stage-3 requires a uniform speculative depth across Mamba "
            f"KV cache groups: depths={speculative_depths}"
        )
        stage3_mamba_num_speculative_blocks = next(iter(speculative_depths), 0)
        assert stage3_mamba_num_speculative_blocks >= 0, (
            "vLLM produced a MambaSpec with a negative speculative "
            f"depth: value={stage3_mamba_num_speculative_blocks}"
        )
        logger.info("TPURaidenConnector --> using Raiden backend")

        if role == KVConnectorRole.SCHEDULER:
            scheduler = TPURaidenConnectorScheduler(vllm_config)
            scheduler._stage3_fa_group_index = self._stage3_fa_group_index
            scheduler._stage3_transfer_groups = self._stage3_transfer_groups
            scheduler._stage3_mamba_group_indices = self._stage3_mamba_group_indices
            scheduler._stage3_mamba_num_speculative_blocks = (
                stage3_mamba_num_speculative_blocks
            )
            self.connector_scheduler: TPURaidenConnectorScheduler | None = scheduler
            self.connector_worker: TPURaidenConnectorWorker | None = None
        elif role == KVConnectorRole.WORKER:
            self.connector_scheduler = None
            self.connector_worker = TPURaidenConnectorWorker(vllm_config)

    # ---- Scheduler-side methods -----------------------------------------
    def on_new_request(self, request: "Request") -> None:
        assert self.connector_scheduler is not None
        self.connector_scheduler.on_new_request(request)

    def get_num_new_matched_tokens(
        self, request: "Request", num_computed_tokens: int
    ) -> tuple[int | None, bool]:
        assert self.connector_scheduler is not None
        return self.connector_scheduler.get_num_new_matched_tokens(
            request, num_computed_tokens
        )

    def may_load_async(self, request: "Request") -> bool:
        assert self.connector_scheduler is not None
        return self.connector_scheduler.may_load_async(request)

    def update_state_after_alloc(
        self, request: "Request", blocks: "KVCacheBlocks", num_external_tokens: int
    ):
        assert self.connector_scheduler is not None
        return self.connector_scheduler.update_state_after_alloc(
            request, blocks, num_external_tokens
        )

    def build_connector_meta(
        self,
        scheduler_output: SchedulerOutput,
    ) -> TPUConnectorMetadata:
        assert self.connector_scheduler is not None
        return self.connector_scheduler.build_connector_meta(scheduler_output)

    def request_finished(
        self,
        request: "Request",
        block_ids: list[int],
    ) -> tuple[bool, dict[str, Any] | None]:
        assert self.connector_scheduler is not None
        return self.connector_scheduler.request_finished(request, block_ids)

    def request_finished_all_groups(
        self,
        request: "Request",
        block_ids: tuple[list[int], ...],
    ) -> tuple[bool, dict[str, Any] | None]:
        assert self.connector_scheduler is not None
        for transfer_group in self._stage3_transfer_groups:
            if transfer_group.cache_group_index >= len(block_ids):
                raise ValueError(
                    "Stage-3 FA KV cache group is absent from request "
                    f"block tables: group="
                    f"{transfer_group.cache_group_index}, "
                    f"groups={len(block_ids)}"
                )
        group_block_ids = None
        if len(self._stage3_transfer_groups) > 1:
            if not _use_raiden_dsv4_admission():
                # Only DSv4 admission lowers per-group spans; anything
                # else would silently transfer the first group alone.
                raise NotImplementedError(
                    "Stage-3 transfers a single KV cache group's pages "
                    "per request; this model has "
                    f"{len(self._stage3_transfer_groups)} "
                    f"({[g.cache_group_index for g in self._stage3_transfer_groups]}) "  # noqa: E501
                    "and needs TPU_RAIDEN_DSV4_ADMISSION=1"
                )
            group_block_ids = [
                list(block_ids[group.cache_group_index])
                for group in self._stage3_transfer_groups
            ]
        mamba_block_ids = None
        if self._stage3_mamba_group_indices:
            mamba_block_ids = []
            for mamba_gid in self._stage3_mamba_group_indices:
                if mamba_gid >= len(block_ids):
                    raise ValueError(
                        "GDN state reshard: mamba KV cache group is "
                        "absent from request block tables: "
                        f"index={mamba_gid}, groups={len(block_ids)}"
                    )
                mamba_block_ids.append(list(block_ids[mamba_gid]))
        return self.connector_scheduler.request_finished(
            request,
            block_ids[self._stage3_fa_group_index],
            mamba_block_ids=mamba_block_ids,
            group_block_ids=group_block_ids,
        )

    def get_finished_count(self) -> int:
        assert self.connector_scheduler is not None
        return self.connector_scheduler.get_finished_count()

    def get_kv_connector_stats(self) -> KVConnectorStats | None:
        """
        Get the KV transfer stats for the connector.
        """
        if self.connector_worker is None:
            return None
        return self.connector_worker.get_kv_connector_stats()

    @classmethod
    def build_kv_connector_stats(
        cls, data: dict[str, Any] | None = None
    ) -> KVConnectorStats | None:
        # `data` is inherited from vLLM's KVConnectorStats dataclass, which a
        # static checker cannot see through vllm's editable install.
        if data is not None:
            return TpuKVConnectorStats(data=data)  # type: ignore[unexpected-keyword]
        return TpuKVConnectorStats()

    @classmethod
    def build_prom_metrics(
        cls,
        vllm_config: VllmConfig,
        metric_types: dict[type[PromMetric], type[PromMetricT]],
        labelnames: list[str],
        per_engine_labelvalues: dict[int, list[object]],
    ) -> KVConnectorPromMetrics:
        return TpuKVConnectorPromMetrics(
            vllm_config, metric_types, labelnames, per_engine_labelvalues
        )

    # ---- Worker-side methods --------------------------------------------
    def register_kv_caches(self, kv_caches: dict[str, Any]):
        """Registers the named cache materialization for Raiden pool admission."""
        if self.connector_worker is not None:
            self.connector_worker.named_kv_caches = kv_caches

    def register_runner(self, runner: TPUModelRunner) -> None:
        assert self.connector_worker is not None
        self.connector_worker.register_runner(runner)

    def after_warm_up(self) -> None:
        """Worker-side work after the model's warm-up, before it serves."""
        if isinstance(self.connector_worker, TPURaidenConnectorWorker):
            self.connector_worker.glm_dcp_fold_after_warm_up()

    def start_load_kv(
        self,
        forward_context: "ForwardContext",
        **kwargs: Any,
    ) -> None:
        del forward_context
        assert self.connector_worker is not None
        assert isinstance(self._connector_metadata, TPUConnectorMetadata)
        wait_for_completion = bool(kwargs.get("wait_for_completion", False))
        report_completion = bool(kwargs.get("report_completion", True))
        self.connector_worker.process_send_load(
            self._connector_metadata,
            wait_for_completion=wait_for_completion,
            report_completion=report_completion,
        )

    def start_load_kv_holding_loads(self) -> TPUConnectorMetadata | None:
        """Runs start_load_kv but holds back a Stage-3 consumer's loads.

        Returns the entries that start a transfer, in their scheduler order,
        for submit_held_loads (TPU_RAIDEN_STAGE3_SUBMIT_AFTER_DISPATCH), or
        None when nothing is held: no such entry this step, or a producer.
        """
        assert self.connector_worker is not None
        assert isinstance(self._connector_metadata, TPUConnectorMetadata)
        worker = cast(TPURaidenConnectorWorker, self.connector_worker)
        return worker.process_send_load(
            self._connector_metadata, hold_stage3_loads=True
        )

    def submit_held_loads(self, held: TPUConnectorMetadata) -> None:
        """Submits the entries start_load_kv_holding_loads returned."""
        worker = cast(TPURaidenConnectorWorker, self.connector_worker)
        worker.submit_held_stage3_loads(held)

    def wait_for_layer_load(self, layer_name: str) -> None:
        """Layer-wise load is not supported on TPU."""
        pass

    def save_kv_layer(self, *args, **kwargs) -> None:
        """Layer-wise save is not supported on TPU."""
        pass

    def wait_for_save(self):
        """No-op: reqs_to_send is only populated after the request finishes
        prefill, at which point total_num_scheduled_tokens may be 0 and
        wait_for_save is not called by the KVConnectorModelRunnerMixin. We
        run the send from start_load_kv -> process_send_load instead."""
        pass

    def get_finished(self, finished_req_ids: set[str]) -> tuple[set[str], set[str]]:
        assert self.connector_worker is not None
        return self.connector_worker.get_finished(finished_req_ids)

    def get_transfer_results(
        self, finished_req_ids: set[str]
    ) -> KVConnectorTransferResults:
        assert self.connector_worker is not None
        return self.connector_worker.get_transfer_results(finished_req_ids)

    def get_block_ids_with_load_errors(self) -> set[int]:
        # Surface KV-load failures so the scheduler recomputes the affected
        # blocks instead of running with absent KV.
        if self.connector_worker is None:
            return set()
        return self.connector_worker.get_block_ids_with_load_errors()

    def get_block_ids_with_load_errors_group_index(self) -> int | None:
        """Scopes Stage-3 load errors to the one transferred FA group."""
        return self._stage3_fa_group_index

    def bind_fold_scratch(self, block_ids: Sequence[int]) -> None:
        """Hands a fold consumer the block ids its scheduler does not own
        (glm_dcp_fold_scheduler_reserve)."""
        scheduler = self.connector_scheduler
        if scheduler is not None and hasattr(scheduler, "bind_fold_scratch"):
            scheduler.bind_fold_scratch(block_ids)

    def update_connector_output(self, connector_output: Any) -> None:
        """Retires scheduler-side Stage-3 dedup state on real completion."""
        if self.connector_scheduler is not None:
            self.connector_scheduler.update_connector_output(connector_output)

    def build_connector_worker_meta(self) -> RaidenSendResults | None:
        assert self.connector_worker is not None, (
            "Raiden worker metadata must be collected from the worker role"
        )
        return self.connector_worker.take_pd_send_results()


# Deprecated compatibility alias for external launch configs that still specify
# "kv_connector": "TPUConnector". Remove once external callers migrate to
# "TPURaidenConnector" (no in-repo configs use "TPUConnector").
TPUConnector = TPURaidenConnector


class TPURaidenConnectorScheduler:
    """Scheduler half for the Raiden Stage-3 transfer backend."""

    def __init__(self, vllm_config: "VllmConfig"):
        self.vllm_config = vllm_config
        assert vllm_config.kv_transfer_config is not None
        self.config = vllm_config.kv_transfer_config
        self.is_producer = self.config.is_kv_producer
        self.block_size = vllm_config.cache_config.block_size

        # Populated by request_finished() / _stage3_register_ahead() on P.
        self.reqs_to_send: dict[ReqId, SendMeta] = {}
        # Populated by update_state_after_alloc() on D.
        self.reqs_to_load: dict[ReqId, LoadMeta] = {}

        self._send_completion_enabled = send_completion_enabled(vllm_config)
        self._stage3_prefix_aware_load_enabled = (
            not self.is_producer and _prefix_aware_load_enabled()
        )
        if (
            not self.is_producer
            and bool(vllm_config.cache_config.enable_prefix_caching)
            and not self._stage3_prefix_aware_load_enabled
        ):
            log = logger.warning if _prefix_aware_load_requested() else logger.info
            log(
                "Prefix-aware Stage-3 loads are unavailable; decode-local "
                "prefix hits are ignored and the full producer payload is "
                "pulled into every destination page"
            )
        # req_id -> (uuid, global block ids, exact token count, wire params).
        # This survives build_connector_meta() so a duplicate request_finished
        # callback cannot mint a conflicting UUID or enqueue a second D5
        # registration.
        self._stage3_finished_sends: OrderedDict[
            str, tuple[int, tuple[int, ...], int, dict[str, Any]]
        ] = OrderedDict()
        self._stage3_fa_group_index = 0
        self._stage3_transfer_groups: tuple[_Stage3TransferGroup, ...] = ()
        self._stage3_mamba_group_indices: list[int] = []
        self._stage3_mamba_num_speculative_blocks: int = 0
        # Decoder: prefill (source) req_id -> the admitted destination
        # req_id.
        self._stage3_active_source_req_ids: dict[str, str] = {}
        # TPU_RAIDEN_GLM_DCP_FOLD scratch: free reserve ids (None until the
        # scheduler binds its reserve), the ids a submitted load holds until
        # its receive terminal reaches the scheduler, the counts reserved by
        # get_num_new_matched_tokens for this pass, and counters.
        self._stage3_fold_scratch_free: list[int] | None = None
        self._stage3_fold_scratch_held: dict[str, list[int]] = {}
        self._stage3_fold_scratch_wanted: dict[str, int] = {}
        # Staging admission: the slots of one rank's staging arena (leases x
        # the pages of a max-length load; None when staging is unbounded),
        # the slots of every emitted fold load until its received aggregate
        # (it is then received or failed on every rank), the slots
        # get_num_new_matched_tokens reserved this pass, the deferrals, the
        # loads deferred for staging in the order first deferred (the time of
        # the first deferral, the passes deferred and the meta step of the
        # last ask), and the wait of every deferred load emitted.
        self._stage3_fold_staging_slots: int | None = None
        if (
            not self.is_producer
            and _raiden_glm_dcp_fold()
            and dist_utils.get_raiden_pool_staging_leases() > 0
        ):
            self._stage3_fold_staging_slots = int(
                dist_utils.get_raiden_pool_staging_leases()
            ) * _glm_dcp_staging_pages(vllm_config, is_producer=False)
            logger.info(
                "GLM DCP fold staging admission: %d slots a rank",
                self._stage3_fold_staging_slots,
            )
        self._stage3_fold_staging_held: dict[str, int] = {}
        self._stage3_fold_staging_wanted: dict[str, int] = {}
        self._stage3_fold_staging_deferrals = 0
        self._stage3_fold_staging_order_deferrals = 0
        self._stage3_fold_staging_deferred: dict[str, tuple[float, int, int]] = {}
        self._stage3_fold_staging_waits: deque[float] = deque(maxlen=1 << 14)
        # Live fold loads whose request finished: the time it finished.
        self._stage3_fold_finished_at: dict[str, float] = {}
        # The first reserved id, and the target blocks of every fold load not
        # yet terminal at the scheduler.
        self._stage3_fold_reserve_start: int | None = None
        self._stage3_fold_live_targets: dict[str, frozenset[int]] = {}
        self._stage3_fold_loads = 0
        self._stage3_fold_deferrals = 0
        # Per request waiting on scratch: the monotonic time of its first
        # deferral and the passes deferred, until its load is emitted.
        self._stage3_fold_deferred: dict[str, tuple[float, int]] = {}
        self._stage3_fold_log_t = 0.0
        # The fold in one step on every rank: the transfer uuid of every live
        # fold load; the loads every rank has reported ready, in report order,
        # not yet put in a step's metadata; the live loads whose request has
        # finished, which are never named (kept until their received
        # aggregate); the metadata index each named load went out in; the
        # index of the last metadata built.
        self._stage3_fold_live_uuids: dict[str, int] = {}
        # Groups of every live fold load's plan, sent with its name.
        self._stage3_fold_group_counts: dict[str, int] = {}
        self._stage3_fold_names: list[str] = []
        self._stage3_fold_finished: set[str] = set()
        self._stage3_fold_emitted: dict[str, int] = {}
        self._stage3_fold_meta_step = 0
        # Smoke fault injection (_glm_dcp_fold_test_hooks), and the ready
        # loads it names once the monotonic time given has passed.
        self._stage3_fold_hooks = _glm_dcp_fold_test_hooks(vllm_config)
        self._stage3_fold_name_wait: dict[str, float] = {}
        self._stage3_fold_named = 0
        self._stage3_fold_ready_ignored = 0
        # Ready reports complete over every rank (named, delayed or ignored):
        # once every load has ended, the ranks' ready_sent counts sum to the
        # rank count times this, so no partial count is left in vLLM's
        # aggregator.
        self._stage3_fold_ready_complete = 0
        # Where a live load stood when its request finished: not all ranks
        # ready, listed but not emitted, named in the last metadata built,
        # named earlier.
        self._stage3_fold_finished_states: dict[str, int] = dict.fromkeys(
            ("waiting", "listed", "named_this_step", "named"), 0
        )
        # Producer register-ahead state: the scheduled requests and their
        # per-group block tables as accumulated from scheduler output, the
        # uuids published ahead of the finish and not yet adopted by one,
        # and the uuids every transfer rank must release.
        self._stage3_early_requests: dict[str, Request] = {}
        self._stage3_block_tables: dict[str, list[list[int]]] = {}
        self._stage3_early_sends: dict[str, int] = {}
        self.reqs_to_release: dict[ReqId, int] = {}
        # Running counts logged with every register-ahead event: sends
        # published ahead, finishes that adopted one, releases by kind, and
        # the scheduler's own preemptions and aborts that reached this
        # connector, for comparison with the releases.
        self._stage3_ahead_counts: dict[str, int] = dict.fromkeys(
            _STAGE3_AHEAD_COUNT_KEYS, 0
        )

    def _maybe_truncate_prompt_for_handoff(self, request: "Request") -> None:
        """P-side: drop the last prompt token so P stops where the handoff does.

        The transfer always excludes the final prompt token, since D recomputes
        it to get its first logits. If P computes it anyway, P sits one token
        ahead of what it publishes, and anything derived from how far P ran
        disagrees with the transfer extent.

        Two things depend on that. Mamba state advances with every token, so
        shipping h(N) would have D advance the recurrence over token N a second
        time; stopping at N-1 ships h(N-1) and D's recompute gives h(N). A
        sliding window frees pages against `num_computed_tokens` while the
        connector skips those pages against the transfer extent, and the two
        disagree whenever `N - W + 1` lands on a page boundary. Stopping at N-1
        feeds both formulas the same input.
        """
        if request.num_prompt_tokens <= 1:
            return
        params = request.kv_transfer_params
        if params is not None and params.get("_p_side_truncated"):
            return
        if request.prompt_token_ids is None:
            return
        next_prompt_token_id = request.prompt_token_ids.pop()
        request._all_token_ids.pop()
        request.num_prompt_tokens -= 1
        if request.kv_transfer_params is None:
            request.kv_transfer_params = {}
        request.kv_transfer_params["_p_side_truncated"] = True
        request.kv_transfer_params["_p_side_next_prompt_token_id"] = (
            next_prompt_token_id
        )

    def _stage3_truncates_prompt(self) -> bool:
        """Whether P must stop one token short of the prompt.

        Mamba state and sliding-window page recycling both key off how far P
        actually ran. A model with neither can run to the end of the prompt,
        where the extra token changes nothing anyone reads.
        """
        return bool(self._stage3_mamba_group_indices) or any(
            group.window_tokens for group in self._stage3_transfer_groups
        )

    def _stage3_register_ahead_enabled(self) -> bool:
        """Whether this producer publishes a request's Stage-3 send in the
        step that completes its prompt (stage3_register_ahead_enabled)."""
        return stage3_register_ahead_enabled(self.vllm_config)

    def on_new_request(self, request: "Request") -> None:
        """Truncates the P-side prompt at admission, ahead of the scheduler's
        prefix-cache lookup. The lookup caps its hit at num_tokens - 1 of
        whatever length it sees, so shortening the prompt any later can leave
        zero new tokens to schedule."""
        if self.is_producer and self._stage3_truncates_prompt():
            self._maybe_truncate_prompt_for_handoff(request)
        self._admit_kv_transfer_params(request)

    def _admit_kv_transfer_params(self, request: "Request") -> bool:
        """Returns whether a decoder request carries usable remote-KV params."""
        params = request.kv_transfer_params
        if self.is_producer or not params:
            return False
        if not isinstance(params, dict):
            logger.warning(
                "Ignoring kv_transfer_params of type %s for req_id=%s; "
                "the request prefills locally",
                type(params).__name__,
                request.request_id,
            )
            request.kv_transfer_params = None
            return False
        if params.get(_KV_PARAMS_REJECTED):
            return False
        if params.get(_KV_PARAMS_ADMITTED):
            return True
        reason = self._validate_load_params(request, params)
        if reason is not None:
            self._reject_kv_transfer_params(request, params, reason)
            return False
        params[_KV_PARAMS_ADMITTED] = True
        return True

    def _validate_load_params(
        self, request: "Request", params: dict[str, Any]
    ) -> str | None:
        leaked = sorted(_STAGE3_LEGACY_ROUTING_FIELDS.intersection(params))
        if leaked:
            return (
                "Stage-3 metadata must not carry legacy source routing/block "
                f"fields: {leaked}"
            )
        source_req_id = _as_str(params.get("req_id"))
        if source_req_id is None:
            return "Stage-3 metadata requires a non-empty source request ID"
        uuid = _as_int(params.get("uuid"))
        if uuid is None or uuid <= 0:
            return (
                f"Stage-3 uuid must be a positive integer, got {params.get('uuid')!r}"
            )
        # The producer publishes at most its prompt prefix, so a larger
        # extent would size the destination page set past the prompt.
        num_tokens = _as_int(params.get("num_tokens"))
        num_prompt_tokens = int(request.num_prompt_tokens)
        if num_tokens is None or not 0 < num_tokens <= num_prompt_tokens:
            return (
                "Stage-3 num_tokens must be an integer in "
                f"[1, {num_prompt_tokens}], got {params.get('num_tokens')!r}"
            )
        src_controller_address = _as_str(params.get("src_controller_address"))
        if src_controller_address is None:
            return "Stage-3 metadata requires an explicit source controller address"
        src_job_name = _as_str(params.get("src_job_name"))
        src_engine_id = _as_str(params.get("src_engine_id"))
        if src_job_name is None or src_engine_id is None:
            return "Stage-3 metadata requires explicit source job and engine identity"
        src_data_replica_idx = _as_int(params.get("src_data_replica_idx"))
        if src_data_replica_idx is None or src_data_replica_idx < 0:
            return "Stage-3 source data replica index must be a non-negative integer"
        src_parallelism = _as_int(params.get("src_parallelism"))
        if src_parallelism is None or src_parallelism <= 0:
            return "Stage-3 source transfer parallelism must be a positive integer"
        tp_size = int(self.vllm_config.parallel_config.tensor_parallel_size)
        dcp_size = int(self.vllm_config.parallel_config.decode_context_parallel_size)
        if not _uses_tp_stage3_source(self.vllm_config) and (
            _as_int(params.get("dst_tp_size")) != tp_size
            or _as_int(params.get("dst_dcp_size")) != dcp_size
        ):
            return (
                "Stage-3 metadata requires explicit matching destination "
                "TP/DCP geometry for the producer's registered spans"
            )
        # A GLM producer routes tokens to DCP ranks by the destination
        # geometry it was configured with, so a DCP engine on either side
        # needs that geometry to be this engine's own.
        if _use_raiden_glm_admission() and (
            dcp_size > 1 or (_as_int(params.get("dst_dcp_size")) or 1) > 1
        ):
            interleave_size = int(
                self.vllm_config.parallel_config.cp_kv_cache_interleave_size
            )
            if (
                _as_int(params.get("dst_tp_size")) != tp_size
                or _as_int(params.get("dst_dcp_size")) != dcp_size
                or _as_int(params.get("dst_interleave_size")) != interleave_size
            ):
                return (
                    "Stage-3 GLM metadata requires the producer's destination "
                    "TP/DCP/interleave geometry to match this engine: "
                    f"dst_tp_size={params.get('dst_tp_size')!r}, "
                    f"dst_dcp_size={params.get('dst_dcp_size')!r}, "
                    f"dst_interleave_size={params.get('dst_interleave_size')!r}; "
                    f"engine tp={tp_size}, dcp={dcp_size}, "
                    f"interleave={interleave_size}"
                )
            # A DCP identity producer ships its rank k pages to rank k, a fold
            # producer its rank r pages to the ranks of shard r % dcp: both
            # peers must run the same mode over matching token shards (the
            # fold producer at fold x this engine's DCP size).
            src_dcp_size = _as_int(params.get("src_dcp_size"))
            fold = _raiden_glm_dcp_fold()
            src_fold = _as_int(params.get("src_dcp_fold")) or 0
            wire = fold_envs.TPU_RAIDEN_GLM_DCP_FOLD_WIRE if fold else ""
            src_wire = str(params.get("src_dcp_fold_wire") or "")
            if fold and src_fold == fold and src_wire != wire:
                return (
                    "Stage-3 GLM DCP fold needs the same "
                    "TPU_RAIDEN_GLM_DCP_FOLD_WIRE on both peers: "
                    f"src_dcp_fold_wire={src_wire!r}, engine wire={wire!r}"
                )
            if (
                _raiden_glm_dcp_whole_pages() != (src_dcp_size is not None)
                or src_fold != fold
                or (
                    src_dcp_size is not None
                    and (
                        src_dcp_size != dcp_size * max(fold, 1)
                        or _as_int(params.get("src_interleave_size")) != interleave_size
                    )
                )
            ):
                return (
                    "Stage-3 GLM DCP identity or fold needs the same "
                    "TPU_RAIDEN_GLM_DCP_IDENTITY / TPU_RAIDEN_GLM_DCP_FOLD on "
                    "both peers and the producer's DCP/interleave to match "
                    f"this engine: src_dcp_size={params.get('src_dcp_size')!r}, "
                    "src_interleave_size="
                    f"{params.get('src_interleave_size')!r}, "
                    f"src_dcp_fold={params.get('src_dcp_fold')!r}; engine "
                    f"dcp={dcp_size}, interleave={interleave_size}, "
                    f"identity={_raiden_glm_dcp_identity()}, fold={fold}"
                )
        bound_req_id = self._stage3_active_source_req_ids.get(source_req_id)
        if bound_req_id is not None and bound_req_id != request.request_id:
            return (
                f"Stage-3 source request ID {source_req_id!r} is already "
                f"bound to req_id={bound_req_id}"
            )
        self._stage3_active_source_req_ids[source_req_id] = request.request_id
        params.update(
            req_id=source_req_id,
            uuid=uuid,
            num_tokens=num_tokens,
            src_controller_address=src_controller_address,
            src_job_name=src_job_name,
            src_engine_id=src_engine_id,
            src_data_replica_idx=src_data_replica_idx,
            src_parallelism=src_parallelism,
        )
        return None

    def _reject_kv_transfer_params(
        self, request: "Request", params: dict[str, Any], reason: str
    ) -> None:
        """Marks the params unusable so every hook skips the remote load."""
        # Release the prefill's pinned registration when the params still
        # identify it, unless another admitted request owns that source.
        source_req_id = _as_str(params.get("req_id"))
        owner = self._stage3_active_source_req_ids.get(source_req_id or "")
        if owner is None or owner == request.request_id:
            self._enqueue_stage3_release(request)
        logger.warning(
            "Ignoring invalid kv_transfer_params for req_id=%s: %s; "
            "the request prefills locally",
            request.request_id,
            reason,
        )
        params[_KV_PARAMS_REJECTED] = reason
        params["_remote_kv_processed"] = True

    def may_load_async(self, request: "Request") -> bool:
        """Whether ``get_num_new_matched_tokens`` may start an async load for
        ``request``, so that vLLM's --max-num-inflight-kv-loads can start its
        pull while the running set is full.

        vLLM asks when the request enters a waiting queue, after
        ``on_new_request`` has admitted or rejected its remote-KV params. The
        Stage-3 params carry no ``do_remote_prefill``, which the base class
        reads. A local prefix hit that covers the whole transfer makes this a
        false positive, which only holds other async loads back until a
        running slot frees.
        """
        if self.is_producer or dist_utils.get_raiden_inline_load():
            return False
        params = request.kv_transfer_params
        return (
            isinstance(params, dict)
            and bool(params.get(_KV_PARAMS_ADMITTED))
            and not params.get("_remote_kv_processed")
        )

    def get_num_new_matched_tokens(
        self,
        request: "Request",
        num_computed_tokens: int,
    ) -> tuple[int | None, bool]:
        if not self._admit_kv_transfer_params(request) or cast(
            dict[str, Any], request.kv_transfer_params
        ).get("_remote_kv_processed"):
            self._stage3_fold_forget_deferral(request.request_id)
            return 0, False

        assert num_computed_tokens % self.block_size == 0
        # The controller planner has a byte-precise partial-tail entry. The
        # producer's scheduler-owned num_computed_tokens is the transfer
        # extent: in the deployed proxy's one-token-prefill flow this can be
        # prompt_tokens - 1. Do not replace it with prompt length here.
        assert request.kv_transfer_params is not None
        transfer_tokens = request.kv_transfer_params["num_tokens"]
        count = max(transfer_tokens - num_computed_tokens, 0)
        if count > 0 and dist_utils.get_raiden_inline_load():
            return count, False
        if (
            count > 0
            and _raiden_glm_dcp_fold()
            and not self._stage3_fold_reserve(
                request.request_id, transfer_tokens, num_computed_tokens
            )
        ):
            # No scratch or staging for this load: the request waits a
            # pass, before any allocation.
            return None, False
        if count <= 0:
            self._stage3_fold_forget_deferral(request.request_id)
        return count, count > 0

    def update_state_after_alloc(
        self, request: "Request", blocks: "KVCacheBlocks", num_external_tokens: int
    ):
        if self._stage3_register_ahead_enabled():
            self._stage3_early_requests[request.request_id] = request
        if not self._admit_kv_transfer_params(request):
            return

        params = request.kv_transfer_params
        assert params is not None
        if params.get("_remote_kv_processed"):
            return
        self._update_stage3_state_after_alloc(request, blocks, num_external_tokens)

    def _update_stage3_state_after_alloc(
        self,
        request: "Request",
        blocks: "KVCacheBlocks",
        num_external_tokens: int,
    ) -> None:
        """Declares a destination transfer without source physical IDs."""
        if num_external_tokens <= 0:
            # First admission with a full local prefix hit: nothing to pull,
            # but the producer holds a request-block registration pinned until
            # unless released. request.num_computed_tokens is still 0 here
            # only on first admission — the post-async-load resume re-enters
            # with the loaded count set, and must not re-release.
            if (
                self._stage3_prefix_aware_load_enabled
                and int(request.num_computed_tokens) == 0
            ):
                self._enqueue_stage3_release(request)
            if request.kv_transfer_params is not None:
                request.kv_transfer_params["_remote_kv_processed"] = True
            return
        params = request.kv_transfer_params
        assert params is not None
        source_req_id = params["req_id"]
        uuid = params["uuid"]
        num_tokens = params["num_tokens"]
        src_controller_address = params["src_controller_address"]

        dcp_size = int(self.vllm_config.parallel_config.decode_context_parallel_size)
        # One scheduler block covers this many global tokens, although each
        # worker allocates only block_size local token slots.
        logical_block_tokens = self.block_size * dcp_size

        grouped_block_ids = blocks.get_block_ids()
        # Check every planned group before reading any of them. A missing group
        # means the decode allocation and the admitted manifest disagree about
        # the group layout.
        for transfer_group in self._stage3_transfer_groups or (
            _Stage3TransferGroup(
                cache_group_index=self._stage3_fa_group_index,
                page_tokens=self.block_size,
            ),
        ):
            if transfer_group.cache_group_index >= len(grouped_block_ids):
                raise ValueError(
                    "Stage-3 FA KV cache group is absent from decode "
                    f"allocation: group={transfer_group.cache_group_index}, "
                    f"groups={len(grouped_block_ids)}"
                )
        local_block_ids = list(grouped_block_ids[self._stage3_fa_group_index])
        multi_group = len(self._stage3_transfer_groups) > 1
        primary_page_tokens = (
            self._stage3_transfer_groups[0].page_tokens
            if multi_group
            else logical_block_tokens
        )

        def _incomplete_pages(ids: list[int], page_tokens: int) -> str | None:
            want = (num_tokens + page_tokens - 1) // page_tokens
            if len(ids) == want:
                return None
            return (
                "Stage-3 FA resharding requires the complete destination "
                "page set (prefix-suffix pulls are unsupported): "
                f"blocks={len(ids)}, expected={want}, "
                f"num_tokens={num_tokens}, page_tokens={page_tokens}"
            )

        expected_pages = (num_tokens + primary_page_tokens - 1) // primary_page_tokens
        reason = _incomplete_pages(local_block_ids, primary_page_tokens)
        if reason is not None:
            self._fail_load(request, local_block_ids, reason)
            return
        group_block_ids: list[list[int]] | None = None
        if multi_group:
            group_block_ids = []
            for group in self._stage3_transfer_groups:
                ids = list(grouped_block_ids[group.cache_group_index])
                reason = _incomplete_pages(ids, group.page_tokens)
                if reason is not None:
                    self._fail_load(request, local_block_ids, reason)
                    return
                group_block_ids.append(ids)
        external_tokens = int(num_external_tokens)
        if external_tokens > num_tokens:
            self._fail_load(
                request,
                local_block_ids,
                "External token count exceeds the published reshard payload: "
                f"external={external_tokens}, num_tokens={num_tokens}",
            )
            return
        # TODO: turn on prefix-aware loads for DSv4. The current path assumes
        # an `fa` pool tag, one page size, and one block table, and DSv4 has
        # none of those.
        skip_tokens = (
            num_tokens - external_tokens
            if (self._stage3_prefix_aware_load_enabled and not multi_group)
            else 0
        )
        if skip_tokens:
            # Partial local prefix hit: pull only the suffix, and only into
            # the trailing (newly allocated) pages — the leading adopted
            # cache pages are shared and must never be transfer targets.
            prefix_pages = skip_tokens // logical_block_tokens
            suffix_pages = (
                external_tokens + logical_block_tokens - 1
            ) // logical_block_tokens
            if (
                skip_tokens % logical_block_tokens != 0
                or prefix_pages + suffix_pages != expected_pages
            ):
                self._fail_load(
                    request,
                    local_block_ids,
                    "Prefix hits must be destination-page aligned: "
                    f"skip_tokens={skip_tokens}, page_tokens={logical_block_tokens}, "
                    f"prefix_pages={prefix_pages}, suffix_pages={suffix_pages}, "
                    f"expected_pages={expected_pages}",
                )
                return
            local_block_ids = local_block_ids[prefix_pages:]
        mamba_state_block_ids: list[int] | None = None
        if self._stage3_mamba_group_indices:
            mamba_block_ids: list[list[int]] = []
            for mamba_gid in self._stage3_mamba_group_indices:
                if mamba_gid >= len(grouped_block_ids):
                    self._fail_load(
                        request,
                        local_block_ids,
                        "GDN state reshard: mamba KV cache group is absent "
                        f"from decode allocation: index={mamba_gid}, "
                        f"groups={len(grouped_block_ids)}",
                    )
                    return
                mamba_block_ids.append(list(grouped_block_ids[mamba_gid]))
            mamba_state_block_ids = _select_committed_mamba_blocks(
                mamba_block_ids, self._stage3_mamba_num_speculative_blocks
            )
        # (the allocator's blocks of the request, never its null block,
        # which the decode megakernel reads as the pools' zero page; the
        # fold's targets are these blocks, and its scratch is the top of the
        # pool, kept out of the scheduler's blocks)
        if mk_envs.TPU_MK_ENGINE:
            assert_off_null_page(local_block_ids, "the prefill-to-decode fill")
        if _raiden_glm_dcp_fold():
            self._stage3_fold_emit(
                request,
                table=list(grouped_block_ids[self._stage3_fa_group_index]),
                num_tokens=num_tokens,
                prefix_pages=skip_tokens // logical_block_tokens,
                page_tokens=logical_block_tokens,
            )
            return
        self.reqs_to_load[request.request_id] = LoadMeta(
            uuid=uuid,
            source_req_id=source_req_id,
            local_block_ids=local_block_ids,
            num_tokens=num_tokens,
            src_controller_address=src_controller_address,
            src_job_name=params["src_job_name"],
            src_engine_id=params["src_engine_id"],
            src_data_replica_idx=params["src_data_replica_idx"],
            src_parallelism=params["src_parallelism"],
            mamba_state_block_ids=mamba_state_block_ids,
            group_block_ids=group_block_ids,
            skip_tokens=skip_tokens,
        )
        params["_remote_kv_processed"] = True
        logger.info(
            "TPURaidenConnectorScheduler Stage-3 load req_id=%s "
            "source_req_id=%s uuid=%d num_tokens=%d skip_tokens=%d "
            "destination_pages=%d source_controller=%s",
            request.request_id,
            source_req_id,
            uuid,
            num_tokens,
            skip_tokens,
            len(local_block_ids),
            src_controller_address,
        )

    def bind_fold_scratch(self, block_ids: Sequence[int]) -> None:
        """The block ids kept out of the scheduler's pool as fold scratch."""
        self._stage3_fold_scratch_free = [int(b) for b in block_ids]
        self._stage3_fold_reserve_start = min(int(b) for b in block_ids)
        logger.info(
            "GLM DCP fold scratch reserve: %d blocks (%s..%s)",
            len(block_ids),
            block_ids[0] if block_ids else None,
            block_ids[-1] if block_ids else None,
        )

    def _stage3_fold_scratch_need(self, num_tokens: int, prefix_pages: int) -> int:
        from vllm_torchtpu.distributed.kv_transfer.raiden.glm_dcp_fold import (
            fold_scratch_counts,
        )

        head, tail = fold_scratch_counts(
            fold=_raiden_glm_dcp_fold(),
            num_tokens=num_tokens,
            dst_page_tokens=self._stage3_fold_page_tokens(),
            prefix_pages=prefix_pages,
            lane_wire=_raiden_glm_dcp_fold_lane_wire(),
        )
        return head + tail

    def _stage3_fold_page_tokens(self) -> int:
        dcp = int(self.vllm_config.parallel_config.decode_context_parallel_size)
        return self.block_size * max(dcp, 1)

    def _stage3_fold_reserve(
        self, req_id: str, num_tokens: int, num_computed_tokens: int
    ) -> bool:
        """Reserves a load's staging slots and scratch for this scheduler
        pass, if free and no load deferred for staging before it waits."""
        if self._stage3_fold_scratch_free is None:
            raise RuntimeError(
                "TPU_RAIDEN_GLM_DCP_FOLD needs a scratch reserve outside the "
                "scheduler's pool; run the decode with GlmDcpFoldAsyncScheduler or "
                "GlmDcpFoldScheduler"
            )
        prefix_pages = (
            num_computed_tokens // self._stage3_fold_page_tokens()
            if self._stage3_prefix_aware_load_enabled
            else 0
        )
        need = self._stage3_fold_scratch_need(num_tokens, prefix_pages)
        self._stage3_fold_scratch_wanted.pop(req_id, None)
        self._stage3_fold_staging_wanted.pop(req_id, None)
        slots = self._stage3_fold_landed_pages(num_tokens, prefix_pages)
        arena = self._stage3_fold_staging_slots
        queued = self._stage3_fold_staging_deferred.get(req_id)
        if queued is not None:
            self._stage3_fold_staging_deferred[req_id] = (
                queued[0],
                queued[1],
                self._stage3_fold_meta_step,
            )
        if arena is not None and slots > arena:
            # It can never fit: _stage3_fold_emit fails its start.
            slots = 0
        elif slots and arena is not None:
            ahead = self._stage3_fold_staging_ahead(req_id)
            if ahead is not None or slots > self._stage3_fold_staging_free():
                # Every rank leases these slots when the load is armed, and a
                # receive that waits for slots past raiden's lease deadline
                # fails its request. A load deferred earlier goes first, so a
                # stream of small loads cannot hold a large one off.
                self._stage3_fold_staging_deferrals += 1
                self._stage3_fold_staging_order_deferrals += ahead is not None
                first, passes, _ = self._stage3_fold_staging_deferred.get(
                    req_id, (time.monotonic(), 0, 0)
                )
                self._stage3_fold_staging_deferred[req_id] = (
                    first,
                    passes + 1,
                    self._stage3_fold_meta_step,
                )
                self._stage3_fold_maybe_log()
                return False
        free = len(self._stage3_fold_scratch_free) - sum(
            self._stage3_fold_scratch_wanted.values()
        )
        if need > free:
            self._stage3_fold_deferrals += 1
            first, passes = self._stage3_fold_deferred.get(
                req_id, (time.monotonic(), 0)
            )
            self._stage3_fold_deferred[req_id] = (first, passes + 1)
            self._stage3_fold_maybe_log()
            return False
        self._stage3_fold_scratch_wanted[req_id] = need
        if slots and arena is not None:
            self._stage3_fold_staging_wanted[req_id] = slots
        return True

    def _stage3_fold_landed_pages(self, num_tokens: int, prefix_pages: int) -> int:
        from vllm_torchtpu.distributed.kv_transfer.raiden.glm_dcp_fold import (
            fold_landed_pages,
        )

        return fold_landed_pages(
            fold=_raiden_glm_dcp_fold(),
            num_tokens=num_tokens,
            dst_page_tokens=self._stage3_fold_page_tokens(),
            prefix_pages=prefix_pages,
            lane_wire=_raiden_glm_dcp_fold_lane_wire(),
        )

    def _stage3_fold_staging_ahead(self, req_id: str) -> str | None:
        """Returns the earliest load deferred for staging before this one that
        has not reserved its slots in this pass.

        A load that asked in neither this pass nor the last (its request waits
        on something else) keeps its place but holds no one; one silent for
        _STAGING_DEFERRAL_STALE_STEPS passes is dropped.
        """
        step = self._stage3_fold_meta_step
        stale = [
            other
            for other, (_, _, asked) in self._stage3_fold_staging_deferred.items()
            if asked < step - _STAGING_DEFERRAL_STALE_STEPS
        ]
        for other in stale:
            del self._stage3_fold_staging_deferred[other]
        for other, (_, _, asked) in self._stage3_fold_staging_deferred.items():
            if other == req_id:
                return None
            if other not in self._stage3_fold_staging_wanted and asked >= step - 1:
                return other
        return None

    def _stage3_fold_forget_deferral(self, req_id: str) -> None:
        """Drops a request's place in the fold's queues once it asks for no
        fold load."""
        self._stage3_fold_deferred.pop(req_id, None)
        self._stage3_fold_staging_deferred.pop(req_id, None)

    def _stage3_fold_staging_free(self) -> int | float:
        """Counts the staging slots a rank has for a new load: the arena less
        every emitted load not yet received or failed on every rank and the
        reservations of this pass; unbounded staging has no limit."""
        if self._stage3_fold_staging_slots is None:
            return float("inf")
        return (
            self._stage3_fold_staging_slots
            - sum(self._stage3_fold_staging_held.values())
            - sum(self._stage3_fold_staging_wanted.values())
        )

    def _stage3_fold_emit(
        self,
        request: "Request",
        *,
        table: list[int],
        num_tokens: int,
        prefix_pages: int,
        page_tokens: int,
    ) -> None:
        """Plans one folded load over the request's table and leased scratch."""
        from vllm_torchtpu.distributed.kv_transfer.raiden.glm_dcp_fold import (
            plan_fold_load,
        )

        params = request.kv_transfer_params
        self._stage3_fold_scratch_wanted.pop(request.request_id, None)
        self._stage3_fold_staging_wanted.pop(request.request_id, None)
        deferred = self._stage3_fold_deferred.pop(request.request_id, None)
        scratch_wait_ms, deferred_passes = (
            ((time.monotonic() - deferred[0]) * 1000.0, deferred[1])
            if deferred is not None
            else (0.0, 0)
        )
        staging_deferred = self._stage3_fold_staging_deferred.pop(
            request.request_id, None
        )
        staging_wait_ms, staging_passes = (
            ((time.monotonic() - staging_deferred[0]) * 1000.0, staging_deferred[1])
            if staging_deferred is not None
            else (0.0, 0)
        )
        reserve_start = self._stage3_fold_reserve_start
        assert reserve_start is not None
        # The scheduler's pool stops below the reserve, and a block it hands
        # out is not a target of a load some rank may still write.
        assert max(table) < reserve_start, (table, reserve_start)
        new_targets = frozenset(table[prefix_pages:])
        for other, targets in self._stage3_fold_live_targets.items():
            assert not new_targets & targets, (request.request_id, other)
        need = self._stage3_fold_scratch_need(num_tokens, prefix_pages)
        free = self._stage3_fold_scratch_free
        assert free is not None
        arena = self._stage3_fold_staging_slots
        landed = self._stage3_fold_landed_pages(num_tokens, prefix_pages)
        if arena is not None and landed > arena:
            self._fail_load(
                request,
                table[prefix_pages:],
                f"GLM DCP fold load lands {landed} pages; the staging arena "
                f"holds {arena} slots a rank",
            )
            return
        if need > len(free):
            # get_num_new_matched_tokens reserved it in this pass.
            self._fail_load(
                request,
                table[prefix_pages:],
                f"GLM DCP fold scratch exhausted: need {need}, free {len(free)}",
            )
            return
        scratch = [free.pop() for _ in range(need)]
        try:
            plan = plan_fold_load(
                fold=_raiden_glm_dcp_fold(),
                num_tokens=num_tokens,
                dst_page_tokens=page_tokens,
                request_block_ids=table,
                prefix_pages=prefix_pages,
                scratch_block_ids=scratch,
                lane_wire=_raiden_glm_dcp_fold_lane_wire(),
            )
        except (AssertionError, ValueError) as exc:
            free.extend(scratch)
            self._fail_load(
                request, table[prefix_pages:], f"GLM DCP fold plan failed: {exc}"
            )
            return
        if scratch:
            self._stage3_fold_scratch_held[request.request_id] = scratch
        if arena is not None:
            self._stage3_fold_staging_held[request.request_id] = len(
                plan.landing_block_ids
            )
            if staging_deferred is not None:
                self._stage3_fold_staging_waits.append(staging_wait_ms)
        self._stage3_fold_live_targets[request.request_id] = new_targets
        self._stage3_fold_live_uuids[request.request_id] = int(params["uuid"])
        self._stage3_fold_group_counts[request.request_id] = len(plan.groups)
        source_req_id = params["req_id"]
        self.reqs_to_load[request.request_id] = LoadMeta(
            uuid=params["uuid"],
            source_req_id=source_req_id,
            local_block_ids=list(plan.landing_block_ids),
            num_tokens=num_tokens,
            src_controller_address=params["src_controller_address"],
            src_job_name=params["src_job_name"],
            src_engine_id=params["src_engine_id"],
            src_data_replica_idx=params["src_data_replica_idx"],
            src_parallelism=params["src_parallelism"],
            skip_tokens=plan.wire_skip_pages * page_tokens,
            fold_groups=tuple((group.land, group.out) for group in plan.groups),
            fold_target_block_ids=plan.target_block_ids,
            fold_check=_glm_dcp_fold_check_selected(self.vllm_config, source_req_id),
        )
        params["_remote_kv_processed"] = True
        self._stage3_fold_loads += 1
        logger.info(
            "TPURaidenConnectorScheduler Stage-3 fold load req_id=%s "
            "source_req_id=%s uuid=%d num_tokens=%d logical_skip_tokens=%d "
            "wire_skip_tokens=%d target_pages=%d landed_pages=%d groups=%d "
            "scratch=%d source_controller=%s scratch_wait_ms=%.1f "
            "scratch_deferred_passes=%d staging_wait_ms=%.1f "
            "staging_deferred_passes=%d staging_in_flight=%d",
            request.request_id,
            source_req_id,
            int(params["uuid"]),
            num_tokens,
            prefix_pages * page_tokens,
            plan.wire_skip_pages * page_tokens,
            len(plan.target_block_ids),
            len(plan.landing_block_ids),
            len(plan.groups),
            len(scratch),
            params["src_controller_address"],
            scratch_wait_ms,
            deferred_passes,
            staging_wait_ms,
            staging_passes,
            sum(self._stage3_fold_staging_held.values()),
        )
        self._stage3_fold_maybe_log()

    def _stage3_fold_maybe_log(self) -> None:
        now = time.monotonic()
        if now - self._stage3_fold_log_t < 60.0:
            return
        self._stage3_fold_log_t = now
        waits = sorted(self._stage3_fold_staging_waits)

        def pct(q: float) -> float:
            return waits[min(len(waits) - 1, int(q * len(waits)))] if waits else 0.0

        logger.info(
            "GLM DCP fold: loads=%d deferrals=%d scratch_free=%d scratch_held=%d "
            "named=%d ready_complete=%d ready_ignored=%d "
            "finished_before_received=%s live=%d listed=%d marked=%d "
            "staging_slots=%s staging_in_flight=%d staging_deferrals=%d "
            "staging_order_deferrals=%d staging_waiting=%d "
            "staging_deferred_loads=%d staging_wait_ms_p50=%.1f "
            "staging_wait_ms_p90=%.1f staging_wait_ms_max=%.1f",
            self._stage3_fold_loads,
            self._stage3_fold_deferrals,
            len(self._stage3_fold_scratch_free or ()),
            sum(len(v) for v in self._stage3_fold_scratch_held.values()),
            self._stage3_fold_named,
            self._stage3_fold_ready_complete,
            self._stage3_fold_ready_ignored,
            json.dumps(self._stage3_fold_finished_states, sort_keys=True),
            len(self._stage3_fold_live_targets),
            len(self._stage3_fold_names) + len(self._stage3_fold_name_wait),
            len(self._stage3_fold_finished),
            self._stage3_fold_staging_slots,
            sum(self._stage3_fold_staging_held.values()),
            self._stage3_fold_staging_deferrals,
            self._stage3_fold_staging_order_deferrals,
            len(self._stage3_fold_staging_deferred),
            len(waits),
            pct(0.5),
            pct(0.9),
            waits[-1] if waits else 0.0,
        )

    def _raiden_engine_id(self) -> str:
        env_id = str(tpu_envs.TPU_RAIDEN_ENGINE_ID).strip()
        if env_id:
            return env_id
        config_id = getattr(
            getattr(self.vllm_config, "kv_transfer_config", None),
            "engine_id",
            None,
        )
        if config_id:
            return str(config_id).strip()
        default_job = "prefill" if self.is_producer else "decode"
        return f"{default_job}-engine"

    @staticmethod
    def _stage3_normalize_producer_blocks(
        block_ids: Sequence[int],
        *,
        num_tokens: int,
        page_tokens: int,
        pcp_size: int,
    ) -> tuple[int, ...] | None:
        """Trims one producer block table to the transfer prefix.

        The producer may allocate trailing blocks for its excluded final
        prompt token or locally generated tokens. They are outside the
        transfer prefix. Too few blocks returns None, and the caller skips
        the transfer so the decode replica prefills the request itself.
        """
        scheduler_block_tokens = page_tokens * pcp_size
        expected = (num_tokens + scheduler_block_tokens - 1) // scheduler_block_tokens
        normalized = tuple(int(block_id) for block_id in block_ids)
        if len(normalized) > expected:
            normalized = normalized[:expected]
        if len(normalized) != expected:
            return None
        return normalized

    def _fail_load(
        self, request: "Request", local_block_ids: list[int], reason: str
    ) -> None:
        """Fails one admitted request's remote load."""
        logger.error(
            "Failing the remote KV load for req_id=%s: %s", request.request_id, reason
        )
        params = request.kv_transfer_params
        assert isinstance(params, dict)
        self.reqs_to_load[request.request_id] = LoadMeta(
            uuid=params["uuid"],
            source_req_id=params["req_id"],
            local_block_ids=list(local_block_ids),
            num_tokens=params["num_tokens"],
            src_controller_address=params["src_controller_address"],
            src_job_name=params["src_job_name"],
            src_engine_id=params["src_engine_id"],
            src_data_replica_idx=params["src_data_replica_idx"],
            src_parallelism=params["src_parallelism"],
            fail_only=True,
        )
        params["_remote_kv_processed"] = True

    def _enqueue_stage3_release(
        self, request: "Request", *, report_completion: bool = False
    ) -> None:
        """Full local hit, pre-pull abort or rejected params: nothing to pull;
        ask the worker to promptly release the producer's request-block
        registration instead of leaving until p2p_wait_pull_timeout.
        Best-effort: the TTL remains the backstop, so malformed params degrade
        to a warning, not a failure."""
        params = request.kv_transfer_params
        if not isinstance(params, dict):
            params = {}
        source_req_id = _as_str(params.get("req_id"))
        uuid = _as_int(params.get("uuid"))
        src_controller_address = _as_str(params.get("src_controller_address"))
        if (
            source_req_id is None
            or uuid is None
            or uuid <= 0
            or not src_controller_address
        ):
            logger.warning(
                "Stage-3 release for req_id=%s carries incomplete "
                "source metadata; leaving producer release to the TTL",
                request.request_id,
            )
            return
        self.reqs_to_load[request.request_id] = LoadMeta(
            uuid=uuid,
            source_req_id=source_req_id,
            local_block_ids=[],
            num_tokens=_as_int(params.get("num_tokens")) or 0,
            src_controller_address=src_controller_address,
            src_job_name=_as_str(params.get("src_job_name")) or "",
            src_engine_id=_as_str(params.get("src_engine_id")) or "",
            src_data_replica_idx=_as_int(params.get("src_data_replica_idx")) or 0,
            src_parallelism=_as_int(params.get("src_parallelism")) or 0,
            release_only=True,
            report_completion=report_completion,
        )
        logger.info(
            "TPURaidenConnectorScheduler release-only req_id=%s "
            "source_req_id=%s uuid=%d releases the producer registration",
            request.request_id,
            source_req_id,
            uuid,
        )

    def build_connector_meta(
        self,
        scheduler_output: SchedulerOutput | None = None,
    ) -> TPUConnectorMetadata:
        if scheduler_output is not None and self._stage3_register_ahead_enabled():
            self._stage3_register_ahead(scheduler_output)
        # A reservation lives from get_num_new_matched_tokens to the same
        # pass's update_state_after_alloc; an unallocated request asks again.
        self._stage3_fold_scratch_wanted.clear()
        self._stage3_fold_staging_wanted.clear()
        meta = TPUConnectorMetadata()
        if self.is_producer:
            meta.reqs_to_send = self.reqs_to_send
            self.reqs_to_send = {}
        else:
            meta.reqs_to_load = self.reqs_to_load
            self.reqs_to_load = {}
        if self.reqs_to_release:
            meta.reqs_to_release, self.reqs_to_release = self.reqs_to_release, {}
        self._stage3_fold_meta_step += 1
        meta.fold_step = self._stage3_fold_meta_step
        if self._stage3_fold_scratch_free is not None:
            self._stage3_fold_maybe_log()
        if self._stage3_fold_names or self._stage3_fold_name_wait:
            meta.fold_list = self._stage3_fold_take_names()
            if _raiden_glm_dcp_fold_lane_wire():
                meta.fold_group_counts = [
                    self._stage3_fold_group_counts[req_id] for req_id in meta.fold_list
                ]
        return meta

    def _stage3_fold_take_names(self) -> list[str]:
        """The loads this step's metadata names: every load all ranks reported
        ready since the last metadata, in report order, less any whose request
        has finished since. Every rank receives this list in the same step and
        folds these loads at that step's boundary."""
        if self._stage3_fold_name_wait:
            now = time.monotonic()
            for req_id, at in list(self._stage3_fold_name_wait.items()):
                if at <= now:
                    del self._stage3_fold_name_wait[req_id]
                    self._stage3_fold_names.append(req_id)
        names, self._stage3_fold_names = self._stage3_fold_names, []
        fold_list = [
            req_id
            for req_id in names
            if req_id in self._stage3_fold_live_uuids
            and req_id not in self._stage3_fold_finished
        ]
        step = self._stage3_fold_meta_step
        for req_id in fold_list:
            assert req_id not in self._stage3_fold_emitted, req_id
            self._stage3_fold_emitted[req_id] = step
        self._stage3_fold_named += len(fold_list)
        if fold_list:
            logger.info(
                "GLM DCP fold named: step=%d loads=%d req_ids=%s",
                step,
                len(fold_list),
                ",".join(fold_list),
            )
        return fold_list

    def _stage3_fold_mark_finished(self, req_id: str) -> None:
        """Marks a live fold load whose request finished: it leaves the fold
        list if no metadata has carried it yet, and a ready report for it is
        ignored. The mark lives on the scheduler's thread, as the list does, so
        a load is either dropped before a step's metadata is built or named in
        it, and a named load is folded in that step by every rank that landed
        it. Kept until the load's received aggregate."""
        if req_id in self._stage3_fold_finished:
            return
        self._stage3_fold_finished.add(req_id)
        self._stage3_fold_finished_at[req_id] = time.monotonic()
        step = self._stage3_fold_emitted.get(req_id)
        if req_id in self._stage3_fold_names:
            self._stage3_fold_names.remove(req_id)
            state = "listed"
        elif self._stage3_fold_name_wait.pop(req_id, None) is not None:
            state = "listed"
        elif step is None:
            state = "waiting"
        elif step == self._stage3_fold_meta_step:
            state = "named_this_step"
        else:
            state = "named"
        self._stage3_fold_finished_states[state] += 1
        logger.info(
            "GLM DCP fold load finished before its received report: req_id=%s "
            "state=%s named_step=%s meta_step=%d",
            req_id,
            state,
            step,
            self._stage3_fold_meta_step,
        )

    def _stage3_register_ahead(self, scheduler_output: SchedulerOutput) -> None:
        """Publishes a producer's Stage-3 send in the step whose chunk
        completes the prompt, so every transfer rank (pipeline stage, PCP
        or TP rank, or the single DP rank) registers its blocks while
        executing that step, before the finish response can reach a
        consumer.

        Only requests that finish right after their prompt (max_tokens == 1,
        not resumable) are published here; the finish adopts the uuid through
        the dedup record or, when it does not match, releases it.

        Block tables are accumulated from the scheduler output the way the
        workers accumulate theirs: a new request's table is taken whole and a
        cached request appends its new blocks per group. A resumed request
        arrives as a new one.
        """
        for req_id in scheduler_output.preempted_req_ids or ():
            self._stage3_ahead_counts["preempted_seen"] += 1
            self._stage3_block_tables.pop(req_id, None)
            uuid = self._stage3_early_sends.pop(req_id, None)
            if uuid is not None:
                self._stage3_finished_sends.pop(req_id, None)
                self.reqs_to_release[req_id] = uuid
                self._log_stage3_ahead_event("released", req_id, uuid, "preemption")
        computed_before: dict[str, int] = {}
        tables = self._stage3_block_tables
        for new_req in scheduler_output.scheduled_new_reqs:
            tables[new_req.req_id] = [
                list(group_ids) for group_ids in new_req.block_ids
            ]
            computed_before[new_req.req_id] = int(new_req.num_computed_tokens)
        cached = scheduler_output.scheduled_cached_reqs
        for index, req_id in enumerate(cached.req_ids):
            new_block_ids = cached.new_block_ids[index]
            if new_block_ids is not None and req_id in tables:
                for group, group_ids in zip(tables[req_id], new_block_ids):
                    group.extend(group_ids)
            computed_before[req_id] = int(cached.num_computed_tokens[index])
        for req_id, num_new_tokens in scheduler_output.num_scheduled_tokens.items():
            request = self._stage3_early_requests.get(req_id)
            if request is None or req_id in self._stage3_finished_sends:
                continue
            if int(request.max_tokens) != 1 or request.resumable:
                continue
            computed_tokens = computed_before.get(req_id, 0) + int(num_new_tokens)
            if computed_tokens < int(request.num_prompt_tokens):
                continue
            if len(self._stage3_finished_sends) >= _STAGE3_FINISH_DEDUP_LIMIT:
                continue
            num_tokens = self._stage3_transfer_tokens(request, computed_tokens)
            if num_tokens <= 0:
                continue
            table = tables.get(req_id)
            if not table:
                continue
            fa_block_ids = table[self._stage3_fa_group_index]
            mamba_block_ids = [
                table[group_index] for group_index in self._stage3_mamba_group_indices
            ] or None
            delay_free_blocks, params = self._stage3_publish_send(
                request,
                fa_block_ids,
                mamba_block_ids,
                num_tokens,
                computed_tokens=computed_tokens,
                ahead=True,
            )
            if delay_free_blocks:
                self._stage3_early_sends[req_id] = int(params["uuid"])
                self._stage3_ahead_counts["published"] += 1

    def _log_stage3_ahead_event(
        self, action: str, req_id: str, uuid: int, kind: str | None = None
    ) -> None:
        """Counts and logs one register-ahead adoption or release, with the
        running counts (_STAGE3_AHEAD_COUNT_KEYS)."""
        if kind is not None:
            self._stage3_ahead_counts[f"released_{kind}"] += 1
        elif action == "adopted":
            self._stage3_ahead_counts["adopted"] += 1
        event: dict[str, Any] = {
            "event": "raiden_stage3_register_ahead",
            "action": action,
            "req_id": req_id,
            "uuid": int(uuid),
            "counts": dict(self._stage3_ahead_counts),
        }
        if kind is not None:
            event["kind"] = kind
        logger.info("%s", json.dumps(event, sort_keys=True))

    def request_finished(
        self,
        request: "Request",
        block_ids: list[int],
        mamba_block_ids: list[list[int]] | None = None,
        group_block_ids: list[list[int]] | None = None,
    ) -> tuple[bool, dict[str, Any] | None]:
        req_id = request.request_id
        early_uuid = self._stage3_early_sends.get(req_id)
        self._stage3_early_requests.pop(req_id, None)
        self._stage3_block_tables.pop(req_id, None)
        if self.is_producer and request.status == RequestStatus.FINISHED_ABORTED:
            self._stage3_ahead_counts["aborted_seen"] += 1
        delay_free_blocks, params = self._request_finished_stage3(
            request, block_ids, mamba_block_ids, group_block_ids
        )
        self._stage3_early_sends.pop(req_id, None)
        if early_uuid is None:
            return delay_free_blocks, params
        finish_uuid = (params or {}).get("uuid")
        if finish_uuid == early_uuid:
            self._log_stage3_ahead_event("adopted", req_id, early_uuid)
            return delay_free_blocks, params
        # The finish did not adopt the send published ahead of it: drop that
        # dedup record and have every transfer rank release the uuid.
        record = self._stage3_finished_sends.get(req_id)
        if record is not None and record[0] == early_uuid:
            del self._stage3_finished_sends[req_id]
        self.reqs_to_release[req_id] = early_uuid
        if request.status == RequestStatus.FINISHED_ABORTED:
            kind = "abort"
        elif finish_uuid is not None:
            kind = "shorter_finish"
        else:
            kind = "other"
        self._log_stage3_ahead_event("released", req_id, early_uuid, kind)
        return delay_free_blocks, params

    def _request_finished_stage3(
        self,
        request: "Request",
        block_ids: list[int],
        mamba_block_ids: list[list[int]] | None,
        group_block_ids: list[list[int]] | None,
    ) -> tuple[bool, dict[str, Any] | None]:
        if not self.is_producer:
            if request.request_id in self._stage3_fold_live_targets:
                self._stage3_fold_mark_finished(request.request_id)
            params = request.kv_transfer_params
            if isinstance(params, dict) and params.get(_KV_PARAMS_ADMITTED):
                source_req_id = params["req_id"]
                if (
                    self._stage3_active_source_req_ids.get(source_req_id)
                    == request.request_id
                ):
                    del self._stage3_active_source_req_ids[source_req_id]
            if request.status != RequestStatus.FINISHED_LENGTH_CAPPED and (
                isinstance(params, dict)
                and params.get("uuid")
                and not params.get(_KV_PARAMS_REJECTED)
            ):
                self._stage3_fold_scratch_wanted.pop(request.request_id, None)
                self._stage3_fold_deferred.pop(request.request_id, None)
                self._stage3_fold_staging_wanted.pop(request.request_id, None)
                self._stage3_fold_staging_deferred.pop(request.request_id, None)
                in_flight_load = self.reqs_to_load.get(request.request_id)
                if in_flight_load is not None or not params.get("_remote_kv_processed"):
                    self._enqueue_stage3_release(
                        request, report_completion=in_flight_load is not None
                    )
                    params["_remote_kv_processed"] = True
            return False, None
        if request.status not in (
            RequestStatus.FINISHED_LENGTH_CAPPED,
            RequestStatus.FINISHED_STOPPED,
        ):
            return False, None

        # Decode deliberately computes the final prompt token locally to
        # produce its first logits. Publish no more than the preceding prompt
        # prefix even when vLLM reports the producer's full prompt as computed.
        # The controller emits a short final chunk, so retain that partial
        # source page instead of inheriting the legacy full-block-only trim.
        computed_tokens = int(request.num_computed_tokens)
        num_tokens = self._stage3_transfer_tokens(request, computed_tokens)
        if num_tokens <= 0 or not block_ids:
            return False, {}
        return self._stage3_publish_send(
            request,
            block_ids,
            mamba_block_ids,
            num_tokens,
            computed_tokens=computed_tokens,
            group_block_ids=group_block_ids,
        )

    @staticmethod
    def _stage3_transfer_tokens(request: "Request", computed_tokens: int) -> int:
        """Transfer extent of a producer request whose first
        computed_tokens prompt tokens are computed."""
        prompt_tokens = int(request.num_prompt_tokens)
        finish_params = request.kv_transfer_params
        if isinstance(finish_params, dict) and bool(
            finish_params.get("_p_side_truncated")
        ):
            # The producer already dropped one token; N-1 is already applied.
            # It also makes num_tokens equal computed_tokens, which the
            # sliding-window skip needs: the allocator freed against
            # computed_tokens, and any other value picks a different page
            # boundary and lists a page that is back in the pool.
            return min(computed_tokens, prompt_tokens)
        return min(computed_tokens, prompt_tokens - 1)

    def _stage3_publish_send(
        self,
        request: "Request",
        block_ids: list[int],
        mamba_block_ids: list[list[int]] | None,
        num_tokens: int,
        *,
        computed_tokens: int,
        group_block_ids: list[list[int]] | None = None,
        ahead: bool = False,
    ) -> tuple[bool, dict[str, Any]]:
        """Enqueues the request's Stage-3 SendMeta for the workers and
        returns the consumer-facing transfer parameters. ``ahead`` marks a
        send published in the prompt-completing step, before the finish."""
        parallel_config = self.vllm_config.parallel_config
        pcp_size = int(parallel_config.prefill_context_parallel_size or 1)
        if (
            not _uses_tp_stage3_source(self.vllm_config)
            and not _use_raiden_dsv4_admission()
            and not self._stage3_mamba_group_indices
            and pcp_size > 1
        ):
            # Retain the short-prefix bypass for FA-only PCP sources.
            # Hybrid ranks have GDN state to send even without FA tokens.
            interleave_size = int(parallel_config.cp_kv_cache_interleave_size)
            min_transfer_tokens = pcp_size * interleave_size
            if num_tokens < min_transfer_tokens:
                return False, {}

        max_transfer_tokens = tpu_envs.TPU_RAIDEN_MAX_TRANSFER_TOKENS
        if (
            max_transfer_tokens is not None
            and max_transfer_tokens > 0
            and num_tokens > max_transfer_tokens
        ):
            logger.warning(
                "Stage-3 producer token count (%d) exceeds "
                "TPU_RAIDEN_MAX_TRANSFER_TOKENS (%d) for req_id=%s; "
                "skipping transfer and freeing blocks immediately.",
                num_tokens,
                max_transfer_tokens,
                request.request_id,
            )
            return False, {}

        # Multi-group models page each group at its own size, so the primary
        # block table is trimmed against group 0's page rather than the
        # cache-config default.
        primary_page_tokens = (
            self._stage3_transfer_groups[0].page_tokens
            if group_block_ids
            else self.block_size
        )
        cp_size = pcp_size * int(parallel_config.decode_context_parallel_size)

        def _normalize(ids: Sequence[int], page_tokens: int) -> tuple[int, ...] | None:
            normalized = self._stage3_normalize_producer_blocks(
                ids,
                num_tokens=num_tokens,
                page_tokens=page_tokens,
                pcp_size=cp_size,
            )
            if normalized is None:
                scheduler_block_tokens = page_tokens * cp_size
                expected = (
                    num_tokens + scheduler_block_tokens - 1
                ) // scheduler_block_tokens
                logger.error(
                    "Stage-3 producer block IDs must cover every scheduler "
                    "block, including the partial tail: req_id=%s blocks=%d, "
                    "expected=%d, num_tokens=%d, page_tokens=%d, cp_size=%d; "
                    "skipping the transfer",
                    request.request_id,
                    len(tuple(ids)),
                    expected,
                    num_tokens,
                    page_tokens,
                    cp_size,
                )
            return normalized

        normalized_block_ids = _normalize(block_ids, primary_page_tokens)
        if normalized_block_ids is None:
            return False, {}
        normalized_group_block_ids: list[list[int]] | None = None
        if group_block_ids is not None:
            if len(group_block_ids) != len(self._stage3_transfer_groups):
                raise ValueError(
                    "Stage-3 producer per-group block tables do not match the "
                    f"transfer plan: tables={len(group_block_ids)}, "
                    f"groups={len(self._stage3_transfer_groups)}"
                )
            normalized_group_block_ids = []
            for group, ids in zip(self._stage3_transfer_groups, group_block_ids):
                normalized = _normalize(ids, group.page_tokens)
                if normalized is None:
                    return False, {}
                normalized_group_block_ids.append(list(normalized))

        if normalized_group_block_ids is not None:
            recycled: list[tuple[int, int]] = []
            for group, ids in zip(
                self._stage3_transfer_groups, normalized_group_block_ids
            ):
                dead = _stage3_recycled_transfer_pages(
                    ids,
                    num_tokens=num_tokens,
                    page_tokens=group.page_tokens,
                    window_tokens=group.window_tokens,
                )
                if dead:
                    recycled.append((group.cache_group_index, dead))
            if recycled:
                logger.error(
                    "Stage-3 skipping the send for req=%s: the producer ran to "
                    "%d computed tokens and recycled sliding-window pages the "
                    "%d-token transfer prefix still lists, as (cache group, "
                    "dead pages) %s. The decode replica will prefill this "
                    "request itself.",
                    request.request_id,
                    computed_tokens,
                    num_tokens,
                    recycled,
                )
                return False, {}

        producer_dp_rank = (
            self.vllm_config.parallel_config.data_parallel_rank
            if self.vllm_config.parallel_config
            else 0
        )
        controller_address = _resolved_reshard_controller_address(producer_dp_rank)
        if not controller_address:
            raise ValueError(
                "Stage-3 producer metadata requires TPU_RAIDEN_CONTROLLER_ADDRESS"
            )
        normalized_ids = normalized_block_ids
        src_job_name = str(tpu_envs.TPU_RAIDEN_JOB_NAME).strip() or "prefill"
        src_engine_id = self._raiden_engine_id()
        src_parallelism = int(tpu_envs.TPU_RAIDEN_TRANSFER_PARALLELISM)
        parallel_config = self.vllm_config.parallel_config
        src_data_replica_idx = int(parallel_config.data_parallel_rank or 0)
        if not src_engine_id:
            raise ValueError("TPU_RAIDEN_ENGINE_ID must not be empty")
        if src_parallelism <= 0:
            raise ValueError("TPU_RAIDEN_TRANSFER_PARALLELISM must be positive")
        if _use_raiden_dsv4_admission():
            if src_parallelism != 1:
                raise ValueError(
                    "Stage-3 DSv4 producer transfer parallelism must be 1 "
                    f"under DP attention; got {src_parallelism}"
                )
        elif _uses_tp_stage3_source(self.vllm_config):
            tp_size = int(parallel_config.tensor_parallel_size or 1)
            if src_parallelism != tp_size:
                raise ValueError(
                    "Stage-3 TP producer transfer parallelism must equal "
                    f"TP size: parallelism={src_parallelism}, "
                    f"tp_size={tp_size}"
                )
        elif _engine_is_pipeline(self.vllm_config):
            pp_size = _pipeline_parallel_size(self.vllm_config)
            if src_parallelism != pp_size * pcp_size:
                raise ValueError(
                    "Stage-3 pipeline producer transfer parallelism must "
                    f"equal PP * PCP size: parallelism={src_parallelism}, "
                    f"pp_size={pp_size}, pcp_size={pcp_size}"
                )
        elif src_parallelism != pcp_size * int(parallel_config.tensor_parallel_size):
            raise ValueError(
                "Stage-3 producer transfer parallelism must equal PCP * TP size: "
                f"parallelism={src_parallelism}, pcp_size={pcp_size}"
            )
        if src_data_replica_idx < 0:
            raise ValueError("Producer data-parallel rank must be non-negative")
        existing = self._stage3_finished_sends.get(request.request_id)
        if (
            existing is not None
            and existing[0] == self._stage3_early_sends.get(request.request_id)
            and (existing[1] != normalized_ids or existing[2] != num_tokens)
        ):
            # The finish covers less than the send published ahead of it:
            # mint a fresh transfer below; request_finished releases the
            # published uuid.
            del self._stage3_finished_sends[request.request_id]
            existing = None
        if existing is not None:
            uuid, old_ids, old_num_tokens, params = existing
            if old_ids != normalized_ids or old_num_tokens != num_tokens:
                self._stage3_ahead_counts["conflicting_duplicates"] += 1
                logger.error(
                    "Conflicting duplicate Stage-3 request finish for "
                    "req_id=%s; keeping the first registration uuid=%d "
                    "conflicting_duplicates=%d",
                    request.request_id,
                    uuid,
                    self._stage3_ahead_counts["conflicting_duplicates"],
                )
            self._stage3_finished_sends.move_to_end(request.request_id)
            return True, dict(params)

        # Never evict an in-flight UUID merely to satisfy a memory bound: a
        # delayed duplicate callback could otherwise mint a conflicting UUID
        # while native/D5 state still exists. Scheduler completion removes
        # records through update_connector_output(). Refuse excess concurrency
        # rather than weakening idempotency.
        if len(self._stage3_finished_sends) >= _STAGE3_FINISH_DEDUP_LIMIT:
            logger.warning(
                "Stage-3 in-flight finish dedup capacity exhausted: "
                "limit=%d; skipping the transfer for req_id=%s",
                _STAGE3_FINISH_DEDUP_LIMIT,
                request.request_id,
            )
            return False, {}

        mamba_state_block_ids: list[int] | None = None
        if self._stage3_mamba_group_indices:
            if not mamba_block_ids:
                raise ValueError(
                    "GDN state is present but the producer's "
                    "mamba block tables were not provided"
                )
            mamba_state_block_ids = _select_committed_mamba_blocks(
                mamba_block_ids, self._stage3_mamba_num_speculative_blocks
            )
        uuid = get_uuid()
        now = time.time()
        expiration_time = now + dist_utils.get_p2p_wait_pull_timeout()
        self.reqs_to_send[request.request_id] = SendMeta(
            uuid=uuid,
            local_block_ids=list(normalized_ids),
            expiration_time=expiration_time,
            num_tokens=num_tokens,
            mamba_state_block_ids=mamba_state_block_ids,
            group_block_ids=normalized_group_block_ids,
            next_prompt_token_id=(request.kv_transfer_params or {}).get(
                "_p_side_next_prompt_token_id"
            ),
            registered_ahead=ahead,
        )
        params: dict[str, Any] = {
            "req_id": request.request_id,
            "uuid": uuid,
            "num_tokens": num_tokens,
            "src_controller_address": controller_address,
            "src_job_name": src_job_name,
            "src_engine_id": src_engine_id,
            "src_data_replica_idx": src_data_replica_idx,
            "src_parallelism": src_parallelism,
            "dst_tp_size": _raiden_dst_shards(),
            "dst_dcp_size": _raiden_dst_dcp_size(self.vllm_config),
        }
        if self._send_completion_enabled:
            params["kv_transfer_pending"] = True
        if _use_raiden_glm_admission() and params["dst_dcp_size"] > 1:
            params["dst_interleave_size"] = _raiden_dst_interleave_tokens(
                self.vllm_config
            )
        if _raiden_glm_dcp_whole_pages():
            # The decode checks it holds the same token shards per rank.
            params["src_dcp_size"] = int(parallel_config.decode_context_parallel_size)
            params["src_interleave_size"] = int(
                parallel_config.cp_kv_cache_interleave_size
            )
            if _raiden_glm_dcp_fold():
                params["src_dcp_fold"] = _raiden_glm_dcp_fold()
                params["src_dcp_fold_wire"] = fold_envs.TPU_RAIDEN_GLM_DCP_FOLD_WIRE
        self._stage3_finished_sends[request.request_id] = (
            uuid,
            normalized_ids,
            num_tokens,
            dict(params),
        )
        logger.info(
            "TPURaidenConnectorScheduler Stage-3 send req_id=%s uuid=%d "
            "num_tokens=%d source_pages=%d source_controller=%s ahead=%d",
            request.request_id,
            uuid,
            num_tokens,
            len(normalized_ids),
            controller_address,
            int(ahead),
        )
        return True, params

    def update_connector_output(self, connector_output: Any) -> None:
        for req_id in connector_output.finished_sending or ():
            self._stage3_finished_sends.pop(req_id, None)
        if not _raiden_glm_dcp_fold():
            return
        finished = connector_output.finished_recving
        # Fold ready reports, complete over every rank, leave the set here,
        # before vLLM's scheduler reads it.
        ready = (
            sorted(
                parsed
                for key in finished
                if (parsed := _glm_dcp_fold_parse_ready(key)) is not None
            )
            if finished
            else []
        )
        for uuid, req_id in ready:
            finished.discard(_glm_dcp_fold_ready_key(uuid, req_id))
        self._stage3_fold_ready_complete += len(ready)
        # The received aggregate over every rank: each reports a folded load
        # only once its fold's device event has fired, and a failed or aborted
        # one only once its receive is terminal, so no rank still reads or
        # writes the scratch.
        if self._stage3_fold_scratch_held or self._stage3_fold_live_targets:
            for req_id in finished or ():
                live = self._stage3_fold_live_targets.pop(req_id, None) is not None
                if live:
                    self._stage3_fold_live_uuids.pop(req_id, None)
                    self._stage3_fold_group_counts.pop(req_id, None)
                    self._stage3_fold_finished.discard(req_id)
                    self._stage3_fold_emitted.pop(req_id, None)
                scratch = self._stage3_fold_scratch_held.pop(req_id, None)
                if scratch:
                    assert self._stage3_fold_scratch_free is not None
                    self._stage3_fold_scratch_free.extend(scratch)
                slots = self._stage3_fold_staging_held.pop(req_id, None)
                finished_at = self._stage3_fold_finished_at.pop(req_id, None)
                if finished_at is not None:
                    # A finished load's scratch and staging are free once
                    # every rank's receive is terminal.
                    logger.info(
                        "GLM DCP fold load released after its request "
                        "finished: req_id=%s seconds=%.3f scratch=%d "
                        "staging_slots=%s scratch_free=%d staging_in_flight=%d",
                        req_id,
                        time.monotonic() - finished_at,
                        len(scratch or ()),
                        slots,
                        len(self._stage3_fold_scratch_free or ()),
                        sum(self._stage3_fold_staging_held.values()),
                    )
                if live or scratch:
                    # The scheduler's clock when every rank had reported the
                    # load received (after its fold) and its blocks were let go.
                    logger.info(
                        "%s",
                        json.dumps(
                            {
                                "event": "glm_dcp_fold_received",
                                "req_id": req_id,
                                "t_us": time.time_ns() // 1000,
                            },
                            sort_keys=True,
                        ),
                    )
        # Read after the received ids: a load whose last ready report comes
        # with its received aggregate (every rank failed) is not live.
        for uuid, req_id in ready:
            if (
                self._stage3_fold_live_uuids.get(req_id) != uuid
                or req_id in self._stage3_fold_finished
            ):
                self._stage3_fold_ready_ignored += 1
                continue
            hooks = self._stage3_fold_hooks
            if hooks is not None and "foldnamedelay" in req_id:
                self._stage3_fold_name_wait[req_id] = (
                    time.monotonic() + hooks["name_delay_s"]
                )
                continue
            self._stage3_fold_names.append(req_id)

    def get_finished_count(self) -> int:
        parallel_config = self.vllm_config.parallel_config
        if not self.is_producer:
            return int(
                parallel_config.tensor_parallel_size or 1
            ) * _pipeline_parallel_size(self.vllm_config)
        if _uses_tp_stage3_source(self.vllm_config):
            return int(parallel_config.tensor_parallel_size or 1)
        if _engine_is_pipeline(self.vllm_config):
            return _pipeline_parallel_size(self.vllm_config) * (
                _pipeline_stage_pcp_size(self.vllm_config)
            )
        return int(parallel_config.prefill_context_parallel_size or 1) * int(
            parallel_config.tensor_parallel_size or 1
        )


class TPURaidenConnectorWorker:
    """Worker-side integration for the Raiden Stage-3 transfer backend.

    Python owns vLLM request metadata only. Raiden C++ owns host slots, D2H,
    H2H, H2D, readiness, and completion state.
    """

    # Whether this worker drains the process-wide Raiden C++ sample buffer in
    # `get_kv_connector_stats`. Every drain resets the buffer, so exactly one
    # connector per process may drain it; `TPUMultiConnector` keeps ownership
    # on `TPUConnector` on workers so `TpuKVConnectorStats` remains available
    # for `TPUModelRunner` stage timings on every TP rank.
    owns_raiden_telemetry_drain: bool = True

    def __init__(self, vllm_config: VllmConfig):
        self.vllm_config = vllm_config
        assert vllm_config.kv_transfer_config is not None
        self.config = vllm_config.kv_transfer_config
        self.is_producer = self.config.is_kv_producer
        self._stage3_kimi = _is_kimi(vllm_config)
        self._pd_send_results = (
            RaidenSendResults() if send_completion_enabled(vllm_config) else None
        )
        self._pending_failed_recving: set[str] = set()
        self._pending_failed_block_ids: set[int] = set()
        self.runner: TPUModelRunner | None = None
        self.tp_rank: int = get_tensor_model_parallel_rank()
        self.tp_size = get_tensor_model_parallel_world_size()
        self.dp_rank: int = (
            vllm_config.parallel_config.data_parallel_rank
            if vllm_config.parallel_config
            else 0
        )
        self.kv_transfer_port = int(dist_utils.get_kv_transfer_port()) + (
            2 * self.dp_rank * self.tp_size
        )
        self._raiden_transfer_engine: KVCacheManager | None = None
        self.named_kv_caches: dict[str, Any] | None = None
        self._raiden_admission_summary: dict[str, Any] | None = None
        self._raiden_manifest: Any | None = None
        # Bounded-staging sub-transfer window: full-attention destination
        # pages one sub-transfer may carry (0 = whole request). Derived at
        # pool admission from TPU_RAIDEN_POOL_STAGING_BUDGET_MB /
        # _WINDOW_BLOCKS; requested from the source controller per load.
        self._stage3_fa_window_blocks = 0
        self._raiden_layout_fingerprint: str | None = None
        self._raiden_layout_fingerprint_payload: dict[str, Any] | None = None
        # TPU_RAIDEN_GLM_COPY_CHECK (raiden/glm_copy_check.py), set at GLM
        # admission.
        self._glm_copy_check: Any | None = None
        self._raiden_controller_facade: Any | None = None
        self._raiden_controller_address: str | None = None
        # In-engine store hosting: set only on the engine's rank-0 worker.
        self._reshard_store: Any | None = None
        self._raiden_work_unit: Any | None = None
        # Producer request registrations are retained until Raiden itself
        # reports done_sending. Consumer submissions are keyed by UUID so a
        # duplicate connector-metadata delivery cannot launch a second plan.
        self._stage3_registered_sends: dict[str, _Stage3RegisteredSend] = {}
        # Registrations this rank released for the scheduler's
        # reqs_to_release (_release_stage3_ahead_registrations).
        self._stage3_ahead_released = 0
        self._stage3_terminal_sends: dict[str, _Stage3RegisteredSend] = {}
        self._stage3_terminal_cleanup: dict[str, bool] = {}
        self._stage3_reported_sends: set[str] = set()
        self._stage3_submitted_loads: dict[str, int] = {}
        self._stage3_submitted_load_tokens: dict[str, int] = {}
        self._stage3_submitted_load_metas: dict[str, LoadMeta] = {}
        self._stage3_load_start_times: dict[str, float] = {}
        # get_finished calls (one an engine step) so far, and at each load's
        # first submit attempt: the steps a receive spanned.
        self._stage3_polls = 0
        self._stage3_load_start_polls: dict[str, int] = {}
        # Pages each load lands on this rank (its landing list).
        self._stage3_load_pages: dict[str, int] = {}
        # Consumer-side facades for the producers' controllers, keyed by
        # controller address: the consumer coordinates each load with the
        # SOURCE controller directly (it plans, arms this worker, and
        # dispatches its senders); the local controller is only the
        # admission/metadata directory.
        self._stage3_source_facades: dict[str, Any] = {}
        self._stage3_state_group_count = 0
        # DSv4: the admitted pool tags in wire order, each with the kv-cache
        # group whose block table addresses it and its page geometry.
        self._stage3_dsv4_plan: tuple[_Stage3Dsv4Pool, ...] = ()
        # One entry per block table the scheduler sends, in plan order.
        self._stage3_dsv4_transfer_groups: tuple[_Stage3TransferGroup, ...] = ()
        # GDN state-class sibling transfers: derived source req_id -> base
        # destination req_id; destination -> derived ids still pending; FA
        # completions parked until every state class lands.
        # Producer-side terminal outcomes, keyed by base request id. A
        # request appears here once its single multi-tag transfer reached a
        # native terminal (or was cancelled unclaimed) and is drained into
        # the scheduler report exactly once.
        self._stage3_send_outcomes: dict[str, str] = {}
        # req_id -> next registry status probe time (Unix seconds).
        self._stage3_status_probe_next: dict[str, float] = {}
        # vLLM independently randomizes the internal request ID on the
        # prefill and decode engines. D5 and the controller/native transfer
        # use the producer ID, while every scheduler-facing lifecycle table
        # must remain keyed by the decode-local ID.
        self._stage3_source_req_ids: dict[str, str] = {}
        self._stage3_destination_req_ids: dict[str, str] = {}
        self._stage3_controller_accepted: set[str] = set()
        # A scheduler-finished request can still have an armed H2D in flight.
        # Keep its load metadata pinned until the native manager reports a
        # terminal state; only then may the scheduler's delayed block free be
        # completed safely.
        self._stage3_terminal_loads: set[str] = set()
        self._stage3_finished_loads_pending_cleanup: set[str] = set()
        # A controller RPC can fail after the receiver has been armed and
        # sibling pushes have started. Such requests stay pending until the
        # native manager reports a terminal state, or until a full manager
        # timeout has elapsed after the RPC returned.
        self._stage3_pending_controller_failures: dict[str, float] = {}
        # Scheduler-finished loads whose receive this rank cancelled, with the
        # time of the cancel: the cancel refuses any later push before it
        # touches a staging slot, and the receive's native terminal releases
        # its slots.
        self._stage3_cancelled_loads: dict[str, float] = {}
        # Loads parked for per-step re-attempt while their producer
        # request-block registrations are in flight (_Stage3PendingSubmit).
        self._stage3_pending_submits: dict[str, _Stage3PendingSubmit] = {}
        # Collective membership stays identical on every TP rank, including
        # while the leader is between registration retries. Only the leader
        # owns submit tasks, retry clocks and controller RPC deadlines.
        self._stage3_tp_submits: set[str] = set()
        # Stage-3 coordination runs on background submit threads so the
        # multi-hop source-controller RPC never blocks a model-runner step.
        # The model-runner thread stages every scheduler-visible table before
        # enqueueing a task; the workers touch nothing but the facade RPC and
        # hand results back through _stage3_submit_outcomes, drained under
        # _stage3_submit_lock at the top of each poll.
        # queue.Queue for its task tracking: join() fences "every enqueued
        # submission has appended its outcome".
        self._stage3_submit_queue: queue.Queue = queue.Queue()
        self._stage3_submit_lock = threading.Lock()
        self._stage3_submit_outcomes: list[_Stage3SubmitOutcome] = []
        self._stage3_unreachable_sources: dict[str, float] = {}
        self._stage3_submit_threads: list[threading.Thread] = []
        # A queued/running RPC retains its destination blocks until its actual
        # outcome is drained. Enqueue age cannot prove that it will not arm a
        # receiver later. Native terminals arriving first are parked here.
        self._stage3_inflight_submits: set[str] = set()
        self._stage3_deferred_native_failures: dict[str, bool] = {}
        self._done_sending: set[str] = set()
        self._done_recving: set[str] = set()
        # TPU_RAIDEN_GLM_DCP_FOLD on a consumer. A rank reports each folded
        # load ready exactly once: when its copies have landed, or when its
        # receive ends without landing. A landed load's plan is parked until
        # a step's metadata names the load (fold_list), which happens once
        # every rank has reported it ready; every rank folds it at that
        # step's boundary and reports it received once the fold's device
        # event has fired.
        # The plan of every submitted folded load not yet landed or ended;
        # the ready report each still owes (keyed by uuid and request id, so
        # the aggregator's count always drains and a reused request id starts
        # a fresh one); the reports to send at the next get_finished; landed
        # plans waiting for their name; loads whose receive ended without
        # landing, which ignore their name; the step's named loads this rank
        # folds; folds dispatched and waiting for their device event.
        self._stage3_fold_plans: dict[str, _Stage3FoldPlan] = {}
        # Each submitted folded load's target list, which any failure of it
        # reports as its invalid blocks.
        self._stage3_fold_targets: dict[str, tuple[int, ...]] = {}
        self._stage3_fold_ready_owed: dict[str, str] = {}
        self._stage3_fold_ready_out: set[str] = set()
        self._stage3_fold_parked: dict[str, _Stage3FoldPlan] = {}
        self._stage3_fold_ended: set[str] = set()
        self._stage3_fold_queue: dict[str, _Stage3FoldPlan] = {}
        # Lane probe (TPU_RAIDEN_GLM_DCP_FOLD_PROBE_LANES): accepted loads a
        # skipping rank has reported ready and reports received when named.
        self._stage3_probe_lanes_read: tuple[int, ...] | None = None
        self._stage3_fold_probe_wait: set[str] = set()
        # Smoke fault injection (_glm_dcp_fold_test_hooks): landed loads whose
        # ready report waits until the monotonic time given, and the loads the
        # injection has already looked at.
        self._stage3_fold_hooks = _glm_dcp_fold_test_hooks(vllm_config)
        self._stage3_fold_test_held: dict[str, float] = {}
        self._stage3_fold_test_seen: set[str] = set()
        self._stage3_fold_inflight: list[_Stage3FoldInflight] = []
        # The pools the fold reads and writes, their forms and the storage
        # pointers registered with Raiden; transfer-check state.
        self._stage3_fold_pools: list[Any] = []
        self._stage3_fold_forms: list[Any] = []
        self._stage3_fold_ptrs: list[int | None] = []
        # Each pool's role in the transfer check (_GLM_DCP_FOLD_POOL_ROLES).
        self._stage3_fold_roles: list[str] = []
        # The fold programs' bucket-only index operands, on the device
        # (glm_dcp_fold.FoldConstants, or glm_dcp_fold_lanes.LaneFoldConstants
        # under the lane wire); set by _stage3_fold_setup on a consumer.
        self._stage3_fold_consts: Any = None
        # The decode's DCP mesh the lane-exchange fold runs on, and its
        # compiled remote-DMA push program bound to this rank (lane wire).
        self._stage3_fold_lane_mesh: Any = None
        self._stage3_fold_push_program: Any = None
        # The oldest lane dispatch whose event the poll has not seen fire,
        # as (metadata step, request ids, dispatch time), for the watchdog.
        self._stage3_fold_watch: tuple[int, tuple[str, ...], float] | None = None
        self._stage3_fold_checks = 0
        self._stage3_fold_source_checked: set[str] = set()
        self._stage3_fold_stats: dict[str, float] = {
            "loads": 0,
            "groups": 0,
            "dispatches": 0,
            "dispatch_ms": 0.0,
            "dispatch_max_ms": 0.0,
            "polls_to_report": 0,
            "log_t": 0.0,
            "slow_folds": 0,
            # Dispatches over _GLM_DCP_FOLD_SLOW_DISPATCH_MS and their summed time.
            "slow_dispatches": 0,
            "slow_dispatch_ms": 0.0,
            # Dynamo graphs compiled inside fold dispatches, and in the whole
            # worker since the fold programs were precompiled.
            "dispatch_compiles": 0,
            "graphs_at_setup": 0,
            # Ready reports sent, and when the last state line was logged.
            "ready_sent": 0,
            "state_log_t": 0.0,
        }
        # Running maxima of the dispatch phases (ms), for the 60-s summary.
        self._stage3_fold_phase_max: dict[str, float] = dict.fromkeys(
            _GLM_DCP_FOLD_DISPATCH_PHASES, 0.0
        )
        # Device times of recent folds (ms), for the fallback count.
        self._stage3_fold_device_ms: list[float] = []
        # The pools' pending writes are flushed before a fold is dispatched;
        # TPU_RAIDEN_GLM_DCP_FOLD_FLUSH_WAIT=1 also waits for them to execute.
        self._stage3_fold_flush_waits = bool(
            fold_envs.TPU_RAIDEN_GLM_DCP_FOLD_FLUSH_WAIT
        )
        self._failed_recving: set[str] = set()
        self._suppress_done_recving: set[str] = set()
        # Report each req's recv-completion to the scheduler at most once. vLLM's
        # _update_from_kv_xfer_finished asserts a finished_recving req is still
        # WAITING_FOR_REMOTE_KVS (or finished); a duplicate/late report (after
        # the req was admitted -> RUNNING) trips that assert.
        self._reported_recving: set[str] = set()
        # req_id -> local (device) block ids, retained while a load is in flight
        # so a failed recv can surface the affected blocks for recompute. A
        # scheduler-finished load is pruned only after its native terminal.
        self._load_block_ids: dict[str, list[int]] = {}
        # Block ids of failed loads, drained by get_block_ids_with_load_errors().
        self._failed_block_ids: set[int] = set()
        kv_transfer_config = vllm_config.kv_transfer_config
        self._stage3_fail_uncertain_loads_early = (
            kv_transfer_config is not None
            and getattr(kv_transfer_config, "kv_load_failure_policy", None) == "fail"
            and not dist_utils.get_raiden_inline_load()
        )
        self.transfer_stats = TpuKVConnectorStats()
        self._raiden_telemetry_backends = dist_utils.get_raiden_telemetry_backends(
            vllm_config
        )
        self._worker_telemetry_rank = dist_utils.get_raiden_worker_telemetry_rank(
            vllm_config
        )
        dist_utils.configure_raiden_telemetry(backends=self._raiden_telemetry_backends)
        logger.info(
            "TPURaidenConnectorWorker --> init | base_port=%s | "
            "is_producer=%s | tp_rank=%d | tp_size=%d | dp_rank=%d",
            self.kv_transfer_port,
            self.is_producer,
            self.tp_rank,
            self.tp_size,
            self.dp_rank,
        )

    def _get_raiden_stats(self):
        # Drain buffered metrics from the Raiden C++ library when buffered
        # telemetry is active and this worker owns the drain.
        if not self.owns_raiden_telemetry_drain:
            return
        backends = getattr(self, "_raiden_telemetry_backends", None)
        if hasattr(self, "_worker_telemetry_rank"):
            worker_rank = self._worker_telemetry_rank
        else:
            worker_rank = dist_utils.get_raiden_worker_telemetry_rank(
                getattr(self, "vllm_config", None)
            )
        for metric_name, values in dist_utils.drain_raiden_metric_samples(
            backends=backends,
            worker_rank=worker_rank,
        ).items():
            if metric_name not in self.transfer_stats.data:
                self.transfer_stats.data[metric_name] = []
            self.transfer_stats.data[metric_name].extend(values)

    def get_kv_connector_stats(self) -> KVConnectorStats | None:
        self._get_raiden_stats()

        # Instrument corresponding queue lengths
        if self.tp_rank == 0:
            if self.is_producer:
                self.transfer_stats.record_prefill_queue_length(
                    len(self._stage3_registered_sends)
                )
            else:
                decode_queue_len = len(self._stage3_submitted_loads) - len(
                    self._stage3_terminal_loads
                )
                self.transfer_stats.record_decode_queue_length(decode_queue_len)

        if not self.transfer_stats.is_empty():
            return self.transfer_stats.clone_and_reset()
        return None

    def register_runner(self, runner: TPUModelRunner) -> None:
        self.runner = runner
        register_ahead = stage3_register_ahead_enabled(self.vllm_config)
        if self.is_producer:
            logger.info(
                "%s",
                json.dumps(
                    {
                        "event": "raiden_stage3_register_ahead_bind",
                        "family": _stage3_producer_family(self.vllm_config),
                        "register_ahead": register_ahead,
                        "flag": dist_utils.get_stage3_register_ahead_enabled(),
                        "fence_armed": bool(
                            getattr(runner, "_fence_spec_kv_under_token_copy", False)
                        ),
                        "drafter": type(getattr(runner, "drafter", None)).__name__,
                    },
                    sort_keys=True,
                ),
            )
        if register_ahead and not _drafter_writes_fenced(runner):
            raise ValueError(
                "Stage-3 register-ahead (TPU_RAIDEN_STAGE3_REGISTER_AHEAD, or a "
                "pipeline producer) needs a drafter whose drafts are one "
                "tensor: the runner's fence enqueues the drafter's KV writes "
                f"through them, and {type(runner.drafter).__name__} returns "
                "bucketed drafts. Set TPU_RAIDEN_STAGE3_REGISTER_AHEAD=0 on "
                "this producer."
            )
        if register_ahead and _raiden_glm_dcp_fold():
            # The fold checks a send's source pages where the worker registers
            # it (_stage3_fold_check_source), which for a send registered
            # ahead comes before its prompt's last forward.
            raise ValueError(
                "Stage-3 register-ahead (TPU_RAIDEN_STAGE3_REGISTER_AHEAD) and the "
                "GLM DCP fold (TPU_RAIDEN_GLM_DCP_FOLD) do not run together: the "
                "fold's source check runs at a send's registration, before the "
                "forward of a send registered ahead. Set "
                "TPU_RAIDEN_STAGE3_REGISTER_AHEAD=0 on this producer."
            )
        admission = validate_raiden_pd_config(
            self.vllm_config,
            tp_size_fallback=self.tp_size,
            seq_on_lane=_raiden_seq_on_lane_layout(),
        )
        if admission in (
            "TPU_RAIDEN_QWEN35_ADMISSION",
            "TPU_RAIDEN_KIMIK3_ADMISSION",
        ):
            self._admit_raiden_hybrid_kv_cache(runner)
            return
        if admission == "TPU_RAIDEN_GLM_ADMISSION":
            self._admit_raiden_glm_kv_cache(runner)
            if _raiden_glm_dcp_fold():
                self._stage3_fold_setup()
            return
        assert admission == "TPU_RAIDEN_DSV4_ADMISSION"
        self._admit_raiden_dsv4_kv_cache(runner)

    def _require_reshard_controller_address(self) -> str:
        """Hosts the reshard store if asked and returns this rank's controller."""
        self._maybe_host_reshard_store()
        controller_address = _resolved_reshard_controller_address(self.dp_rank)
        if not controller_address:
            raise ValueError(
                "TPU_RAIDEN_CONTROLLER_ADDRESS is required for Raiden KV transfer"
            )
        return controller_address

    def _admit_raiden_hybrid_kv_cache(self, runner: TPUModelRunner) -> None:
        """Construct the Raiden engine over the model's hybrid pools."""
        if self._raiden_transfer_engine is not None:
            return

        topology = self._raiden_hybrid_admission_topology()
        head_geometry = None if self._stage3_kimi else self._gdn_head_geometry()
        if self.is_producer and head_geometry is not None:
            self._validate_gdn_transfer_geometry(head_geometry)
            _raiden_dst_dcp_size(self.vllm_config)
        controller_address = self._require_reshard_controller_address()

        from vllm_torchtpu.distributed.kv_transfer.raiden import pool_manifest as rpm

        role = "kv_producer" if self.is_producer else "kv_consumer"
        named_kv_caches = self.named_kv_caches
        if not named_kv_caches:
            raise ValueError(
                "Raiden pool admission requires "
                "register_kv_caches() before register_runner()"
            )
        assert runner.kv_cache_config is not None
        kv_cache_groups = tuple(runner.kv_cache_config.kv_cache_groups or ())
        raw_tensors = tuple(runner.kv_cache_raw_tensors or ())

        mamba_group_ordinal_by_layer = None
        group_ordinals: dict[str, int] = {}
        ordinal = 0
        for group in kv_cache_groups:
            if not isinstance(group.kv_cache_spec, MambaSpec):
                continue
            for layer_name in group.layer_names:
                group_ordinals[layer_name] = ordinal
            ordinal += 1
        if group_ordinals:
            mamba_group_ordinal_by_layer = group_ordinals
            self._stage3_state_group_count = ordinal
        manifest_args = dict(
            named_kv_caches=named_kv_caches,
            kv_cache_groups=kv_cache_groups,
            raw_tensors=raw_tensors,
            mamba_group_ordinal_by_layer=mamba_group_ordinal_by_layer,
        )
        # The MTP draft's attention layers order and tag after the target's
        # layers, so `mtp.layers.0` never collides with `model.layers.0`.
        from vllm_torchtpu.spec_decode.eagle3 import Eagle3Proposer

        layer_index_by_name: dict[str, int] = {}
        drafter = getattr(runner, "drafter", None)
        if isinstance(drafter, Eagle3Proposer) and drafter._draft_attn_layer_names:
            num_hidden_layers = self._model_config_int("num_hidden_layers", 0)
            for name in drafter._draft_attn_layer_names:
                index = rpm.layer_index_from_name(name)
                if index is None:
                    raise ValueError(
                        f"draft attention layer has no layer index: {name}"
                    )
                layer_index_by_name[name] = num_hidden_layers + index
        if self._stage3_kimi:
            if runner.bm_pool_layout is not None:
                raise NotImplementedError(
                    "VLLM_TPU_BLOCK_MAJOR_KV=1: the Kimi K3 pool manifest has "
                    "no block-major layout"
                )
            manifest = rpm.build_kimi_k3_pool_manifest(**manifest_args)
        else:
            assert head_geometry is not None
            gdn_geometry = rpm.GdnHeadGeometry(
                local_key_heads=head_geometry.local_num_kq_heads,
                local_value_heads=head_geometry.local_num_v_heads,
                key_head_dim=self._model_config_int("linear_key_head_dim", 1),
                value_head_dim=self._model_config_int(
                    "linear_value_head_dim",
                    self._model_config_int("linear_key_head_dim", 1),
                ),
                conv_kernel_size=self._model_config_int("linear_conv_kernel_dim", 4),
            )
            if _raiden_seq_on_lane_layout():
                if runner.bm_pool_layout is not None:
                    raise NotImplementedError(
                        "VLLM_TPU_BLOCK_MAJOR_KV=1: the seq-on-lane pool "
                        "manifest has no block-major layout"
                    )
                from vllm_torchtpu.distributed.kv_transfer.raiden.seq_on_lane import (
                    build_qwen35_pool_manifest_sol,
                )

                manifest = build_qwen35_pool_manifest_sol(
                    **manifest_args,
                    per_layer_tags=_use_per_layer_pool_tags(),
                    gdn_geometry=gdn_geometry,
                    layer_index_by_name=layer_index_by_name,
                )
            else:
                manifest = rpm.build_qwen35_pool_manifest(
                    **manifest_args,
                    per_layer_tags=_use_per_layer_pool_tags(),
                    gdn_geometry=gdn_geometry,
                    block_major=runner.bm_pool_layout,
                    layer_index_by_name=layer_index_by_name,
                )
        # Hard-fail before manager construction if the pools point at storage
        # that the model kernels do not actually use.
        verified_storages = rpm.verify_storage_binding(
            manifest=manifest,
            named_kv_caches=named_kv_caches,
            raw_tensors=raw_tensors,
        )
        rpm.materialize_storages(manifest)

        storages = list(manifest.storages)
        engine = self._construct_raiden_transfer_engine(storages)
        logger.info(
            "TPURaidenConnectorWorker rank%d --> registering %d pools "
            "with transfer engine",
            self.tp_rank,
            len(manifest.pools),
        )
        summary = self._register_raiden_pools(engine, manifest, kv_cache_groups)
        logger.info(
            "TPURaidenConnectorWorker rank%d --> transfer engine pools registered",
            self.tp_rank,
        )

        logger.info(
            "TPURaidenConnectorWorker rank%d --> registering stage3 work unit with %s",
            self.tp_rank,
            controller_address,
        )
        registration = self._register_raiden_stage3_work_unit(
            engine=engine,
            manifest=manifest,
            controller_address=controller_address,
        )
        summary["stage3_registration"] = registration
        logger.info(
            "TPURaidenConnectorWorker rank%d --> stage3 work unit "
            "registered successfully",
            self.tp_rank,
        )

        self._raiden_transfer_engine = engine
        self._raiden_manifest = manifest
        counts = manifest.tag_counts()
        geometry = manifest.geometry_by_tag()
        if self._stage3_kimi:
            fa_pool = next(pool for pool in manifest.pools if pool.tag == rpm.TAG_FA)
            self._stage3_row_geometry = {
                rpm.TAG_FA: (
                    int(geometry[rpm.TAG_FA]["live_bytes_per_block"]),
                    int(fa_pool.regions[0].unit_bytes),
                )
            }

        gdn_conv_count = sum(
            count
            for tag, count in counts.items()
            if str(tag).startswith(rpm.TAG_GDN_CONV)
        )
        gdn_ssm_count = sum(
            count
            for tag, count in counts.items()
            if str(tag).startswith(rpm.TAG_GDN_SSM)
        )
        summary_geometry = {tag: dict(geo) for tag, geo in geometry.items()}
        summary.update(
            {
                "topology": topology,
                "model_server_role": role,
                "binding": manifest.binding,
                "tag_counts": dict(counts),
                "geometry": summary_geometry,
            }
        )
        self._raiden_admission_summary = dict(summary)

        logger.info(
            "Raiden pool admission complete topology=%s role=%s binding=%s "
            "pools=%d storages=%d fa=%d gdn.conv=%d gdn.ssm=%d",
            topology,
            role,
            manifest.binding,
            len(manifest.pools),
            len(manifest.storages),
            len(manifest.pools_of_class(rpm.TAG_FA)),
            gdn_conv_count,
            gdn_ssm_count,
        )
        for tag, geo in geometry.items():
            logger.info(
                "Raiden pool geometry tag=%s num_blocks=%d "
                "block_stride_bytes=%d live_bytes_per_block=%d",
                tag,
                int(geo["num_blocks"]),
                int(geo["block_stride_bytes"]),
                int(geo["live_bytes_per_block"]),
            )
        logger.info(
            "Raiden pool binding verified: %d/%d pool storages matched "
            "typed KV cache storages",
            verified_storages,
            len(manifest.storages),
        )

    def _admit_raiden_glm_kv_cache(self, runner: TPUModelRunner) -> None:
        """Constructs Raiden engine over the GLM MLA cache classes
        (MLA latent + DSA indexer)."""
        if self._raiden_transfer_engine is not None:
            return
        controller_address = self._require_reshard_controller_address()

        from vllm_torchtpu.distributed.kv_transfer.raiden import pool_manifest as rpm

        topology = self._raiden_glm_admission_topology()
        role = "kv_producer" if self.is_producer else "kv_consumer"
        named_kv_caches = self.named_kv_caches
        if not named_kv_caches:
            raise ValueError(
                "Raiden pool admission requires "
                "register_kv_caches() before register_runner()"
            )
        raw_tensors = tuple(runner.kv_cache_raw_tensors or ())

        from vllm_torchtpu.gdn_pool_layout import (
            is_turboquant_kv_cache_dtype,
        )

        nope_tokens_per_row = (
            2
            if is_turboquant_kv_cache_dtype(self.vllm_config.cache_config.cache_dtype)
            else 1
        )
        manifest = rpm.build_glm_mla_pool_manifest(
            named_kv_caches=named_kv_caches,
            raw_tensors=raw_tensors,
            block_size_tokens=int(self.vllm_config.cache_config.block_size),
            per_layer_tags=_use_per_layer_pool_tags(),
            indexer_seq_along_lane=_glm_indexer_seq_along_lane(self.vllm_config),
            nope_tokens_per_row=nope_tokens_per_row,
        )
        rpm.verify_storage_binding(
            manifest=manifest,
            named_kv_caches=named_kv_caches,
            raw_tensors=raw_tensors,
        )
        rpm.materialize_storages(manifest)

        storages = list(manifest.storages)
        engine = self._construct_raiden_transfer_engine(storages)
        summary = self._register_raiden_pools(
            engine,
            manifest,
            getattr(getattr(runner, "kv_cache_config", None), "kv_cache_groups", None),
        )

        registration = self._register_raiden_stage3_work_unit(
            engine=engine,
            manifest=manifest,
            controller_address=controller_address,
        )
        summary["stage3_registration"] = registration

        self._raiden_transfer_engine = engine
        self._raiden_manifest = manifest
        # Per-tag (live_bytes_per_block, row_bytes) is fixed by the admitted manifest;
        # cache it here because the producer's span lowering reads it every step.
        self._stage3_row_geometry = self._measure_glm_tag_geometry(manifest)
        self._glm_copy_check = self._new_glm_copy_check(manifest, runner)

        counts = manifest.tag_counts()
        geometry = manifest.geometry_by_tag()
        summary_geometry = {tag: dict(geo) for tag, geo in geometry.items()}
        summary.update(
            {
                "topology": topology,
                "model_server_role": role,
                "binding": manifest.binding,
                "tag_counts": dict(counts),
                "geometry": summary_geometry,
            }
        )
        self._raiden_admission_summary = dict(summary)
        logger.info(
            "Raiden GLM pool admission complete topology=%s role=%s "
            "binding=%s pools=%d storages=%d tag_counts=%s",
            topology,
            role,
            manifest.binding,
            len(manifest.pools),
            len(manifest.storages),
            dict(counts),
        )
        for tag, geo in geometry.items():
            logger.info(
                "Raiden pool geometry tag=%s num_blocks=%d "
                "block_stride_bytes=%d live_bytes_per_block=%d",
                tag,
                int(geo["num_blocks"]),
                int(geo["block_stride_bytes"]),
                int(geo["live_bytes_per_block"]),
            )

    def _new_glm_copy_check(self, manifest: Any, runner: TPUModelRunner) -> Any | None:
        """This rank's side of the GLM copy check (TPU_RAIDEN_GLM_COPY_CHECK),
        or None when it is off. Its coverage expects every KV cache layer the
        runner's cache config allocates, the drafter's among them."""
        from vllm_torchtpu.distributed.kv_transfer.raiden import glm_copy_check as gcc
        from vllm_torchtpu.spec_decode.eagle3 import Eagle3Proposer

        every = gcc.check_every()
        if not every:
            return None
        if not _raiden_glm_dcp_identity():
            raise ValueError(
                "TPU_RAIDEN_GLM_COPY_CHECK compares pages under the identity "
                "transfer and needs TPU_RAIDEN_GLM_DCP_IDENTITY=1 on both peers"
            )
        assert runner.kv_cache_config is not None
        expected_layers = {
            name
            for group in runner.kv_cache_config.kv_cache_groups
            for name in group.layer_names
        }
        drafter = getattr(runner, "drafter", None)
        draft_layers = (
            set(drafter._draft_attn_layer_names or ())
            if isinstance(drafter, Eagle3Proposer)
            else set()
        )
        parallel_config = self.vllm_config.parallel_config
        check = gcc.CopyCheck(
            manifest=manifest,
            page_tokens=int(self.vllm_config.cache_config.block_size),
            indexer_seq_along_lane=_glm_indexer_seq_along_lane(self.vllm_config),
            tp_rank=int(self.tp_rank),
            dcp_size=int(parallel_config.decode_context_parallel_size),
            interleave=int(parallel_config.cp_kv_cache_interleave_size),
            every=every,
            limit=gcc.check_max(),
            log=lambda line: logger.info("%s", line),
            expected_layers=expected_layers,
            draft_layers=draft_layers,
        )
        cov = check.coverage
        logger.info(
            "GLM copy check on: one load in %d, at most %d a rank, pools %s, "
            "KV cache layers covered read/expected %d/%d, draft layers %d/%d",
            check.every,
            check.limit,
            check.pool_counts(),
            cov["read"],
            cov["expected"],
            cov["draft_read"],
            cov["draft_expected"],
        )
        if cov["read"] < cov["expected"] or cov["draft_read"] < cov["draft_expected"]:
            missing = sorted(
                expected_layers - {pool.layer_name for pool in manifest.pools}
            )
            logger.warning(
                "GLM copy check does not cover KV cache layers %s: the "
                "admitted manifest holds no pool for them",
                missing,
            )
        return check

    def _glm_copy_check_landed(self, req_id: str) -> None:
        """Digests a checked load's landed pages. A load that skipped a local
        prefix lands request page skip_tokens // (block_size * DCP) onward."""
        check = self._glm_copy_check
        req_meta = self._stage3_submitted_load_metas.get(req_id)
        blocks = self._load_block_ids.get(req_id)
        if check is None or req_meta is None or not blocks:
            return
        first = int(req_meta.skip_tokens) // (check.page_tokens * check.dcp_size)
        check.record(
            "dst",
            req_meta.source_req_id,
            int(req_meta.num_tokens),
            list(range(first, first + len(blocks))),
            blocks,
            dst_req_id=req_id,
        )

    def _raiden_glm_admission_topology(self) -> str:
        """Validates the supported topologies. Anything else fails closed here."""
        parallel_config = self.vllm_config.parallel_config
        pcp_size = int(parallel_config.prefill_context_parallel_size or 1)
        tp_size = int(self.tp_size)
        dp_size = int(parallel_config.data_parallel_size or 1)
        supported = (
            "Raiden GLM admission supports prefill tp{N}/dp1 -> decode tp1/dp{M}, "
            "prefill pp{N}/tp1 -> decode tp{M}/dcp{M}/dp1, and prefill "
            "tp{N}/dcp{N}/dp1 -> decode tp{N}/dcp{N}/dp1 at the same interleave"
        )
        if pcp_size != 1:
            raise ValueError(
                f"{supported}; got prefill_context_parallel_size={pcp_size}"
            )
        _check_glm_dcp_transfer_modes()
        if self.is_producer:
            if dp_size != 1:
                raise ValueError(
                    f"{supported}; got producer "
                    f"tensor_parallel_size={tp_size}, "
                    f"data_parallel_size={dp_size}"
                )
            if _raiden_glm_dcp_fold():
                return self._glm_dcp_fold_producer_topology()
            if _raiden_glm_dcp_identity():
                return self._glm_dcp_identity_producer_topology()
            if int(parallel_config.decode_context_parallel_size) > 1:
                return self._glm_dcp_producer_topology(supported)
            if _raiden_dst_dcp_size(self.vllm_config) > 1:
                self._validate_glm_dcp_destination(supported)
            return f"tp{tp_size}_prefill"
        dcp_size = int(parallel_config.decode_context_parallel_size or 1)
        if _raiden_glm_dcp_whole_pages():
            # Each DP replica is an identity destination of its own: its TP
            # workers load the producer ranks with the same index, from its own
            # Raiden store, as work units told apart by data_replica_idx. The
            # fold takes one DP replica.
            dp_ok = dp_size == 1 or (
                bool(tpu_envs.TPU_RAIDEN_GLM_DCP_IDENTITY_DP)
                and not _raiden_glm_dcp_fold()
            )
            if not (dcp_size > 1 and tp_size % dcp_size == 0 and dp_ok):
                raise ValueError(
                    "TPU_RAIDEN_GLM_DCP_IDENTITY or TPU_RAIDEN_GLM_DCP_FOLD needs a "
                    "decode with "
                    "decode_context_parallel_size > 1 dividing "
                    "tensor_parallel_size and data_parallel_size == 1 (or "
                    "TPU_RAIDEN_GLM_DCP_IDENTITY_DP=1 for one identity "
                    "destination per DP replica), "
                    f"got tensor_parallel_size={tp_size}, "
                    f"decode_context_parallel_size={dcp_size}, "
                    f"data_parallel_size={dp_size}"
                )
            # Rank k loads producer rank k's pages (identity) or those of
            # every producer rank r with r % dcp == k % dcp (fold), so both
            # legs must place ranks on token shards as vLLM's consecutive DCP
            # groups do; _check_identity_dcp_rank pins it.
            self._check_identity_dcp_rank(dcp_size)
            fold = _raiden_glm_dcp_fold()
            if fold:
                _glm_dcp_fold_geometry(self.vllm_config, fold)
                _check_glm_dcp_fold_scheduler(self.vllm_config)
                if _raiden_glm_dcp_fold_lane_wire() and tp_size != dcp_size * fold:
                    # Lane q of shard d is TP rank d + dcp * q and lands slot q:
                    # one lane a slot.
                    raise ValueError(
                        "TPU_RAIDEN_GLM_DCP_FOLD_WIRE=lane needs a decode with "
                        "tensor_parallel_size == decode_context_parallel_size * "
                        f"TPU_RAIDEN_GLM_DCP_FOLD, got tensor_parallel_size="
                        f"{tp_size}, decode_context_parallel_size={dcp_size}, "
                        f"fold={fold}"
                    )
                # Reading the lane probe's list validates it at start-up.
                _ = self._stage3_probe_lanes
                if dist_utils.get_raiden_inline_load():
                    raise ValueError(
                        "TPU_RAIDEN_GLM_DCP_FOLD dispatches its folds at the "
                        "step boundary; inline Raiden loads are not supported"
                    )
                return f"tp{tp_size}dcp{dcp_size}_fold{fold}_decode"
            if dp_size > 1:
                return f"dp{dp_size}tp{tp_size}dcp{dcp_size}_decode"
            return f"tp{tp_size}dcp{dcp_size}_decode"
        if tp_size > 1 and dcp_size == tp_size and dp_size == 1:
            # Every TP worker holds one DCP shard of the token positions, so
            # it must be the DCP rank its producer spans are routed to.
            from vllm_torchtpu.distributed.dcp import get_dcp_rank

            if get_dcp_rank() != self.tp_rank:
                raise ValueError(
                    "Raiden GLM DCP decode requires dcp_rank == tp_rank: "
                    f"dcp_rank={get_dcp_rank()}, tp_rank={self.tp_rank}"
                )
            return f"tp{tp_size}dcp{dcp_size}_decode"
        if tp_size != 1:
            raise ValueError(
                f"{supported}; got consumer "
                f"tensor_parallel_size={tp_size}, "
                f"decode_context_parallel_size={dcp_size}, "
                f"data_parallel_size={dp_size}"
            )
        return f"dp{dp_size}_decode"

    def _glm_dcp_producer_topology(self, supported: str) -> str:
        """Validates a DCP producer, which holds a token shard per rank."""
        parallel_config = self.vllm_config.parallel_config
        tp_size = int(self.tp_size)
        dcp_size = int(parallel_config.decode_context_parallel_size)
        interleave = int(parallel_config.cp_kv_cache_interleave_size)
        if _engine_is_pipeline(self.vllm_config) or tp_size != dcp_size:
            raise ValueError(
                f"{supported}; a DCP producer needs tensor_parallel_size == "
                "decode_context_parallel_size and no pipeline parallelism, got "
                f"pipeline_parallel_size={_pipeline_parallel_size(self.vllm_config)}, "
                f"tensor_parallel_size={tp_size}, "
                f"decode_context_parallel_size={dcp_size}"
            )
        dst_dcp_size = _raiden_dst_dcp_size(self.vllm_config)
        dst_shards = _raiden_dst_shards()
        dst_interleave = _raiden_dst_interleave_tokens(self.vllm_config)
        if (
            dst_dcp_size != dcp_size
            or dst_shards != dcp_size
            or dst_interleave != interleave
        ):
            raise ValueError(
                f"{supported}; a DCP producer needs the destination's DCP size, "
                "TP size and interleave to equal its own: set "
                f"destination_decode_context_parallel_size={dcp_size}, "
                f"TPU_RAIDEN_DST_SHARDS={dcp_size} and "
                f"destination_cp_kv_cache_interleave_size={interleave}, got "
                f"{dst_dcp_size}, {dst_shards} and {dst_interleave}"
            )
        from vllm_torchtpu.distributed.dcp import get_dcp_rank

        if get_dcp_rank() != self.tp_rank:
            raise ValueError(
                "Raiden GLM DCP producer requires dcp_rank == tp_rank: "
                f"dcp_rank={get_dcp_rank()}, tp_rank={self.tp_rank}"
            )
        return f"tp{tp_size}dcp{dcp_size}_prefill"

    def _glm_dcp_identity_producer_topology(self) -> str:
        """Validates a TPU_RAIDEN_GLM_DCP_IDENTITY producer.

        Its TP workers each hold one DCP shard of the token positions (TP / DCP
        workers per shard), and the destination runs the same TP, DCP and
        interleave, so producer rank k holds exactly the tokens of destination
        rank k. Equal page sizes are checked by the layout fingerprint, which
        carries page_tokens.
        """
        parallel_config = self.vllm_config.parallel_config
        tp_size = int(self.tp_size)
        dcp_size = int(parallel_config.decode_context_parallel_size or 1)
        interleave = int(parallel_config.cp_kv_cache_interleave_size)
        if _engine_is_pipeline(self.vllm_config) or not (
            dcp_size > 1 and tp_size % dcp_size == 0
        ):
            raise ValueError(
                "TPU_RAIDEN_GLM_DCP_IDENTITY needs a producer with "
                "decode_context_parallel_size > 1 dividing tensor_parallel_size "
                "and no pipeline parallelism, got pipeline_parallel_size="
                f"{_pipeline_parallel_size(self.vllm_config)}, "
                f"tensor_parallel_size={tp_size}, "
                f"decode_context_parallel_size={dcp_size}"
            )
        dst_dcp_size = _raiden_dst_dcp_size(self.vllm_config)
        dst_interleave = _raiden_dst_interleave_tokens(self.vllm_config)
        if (
            dst_dcp_size != dcp_size
            or _raiden_dst_shards() != tp_size
            or dst_interleave != interleave
        ):
            raise ValueError(
                "TPU_RAIDEN_GLM_DCP_IDENTITY needs the destination's DCP size, "
                "shard count and interleave to equal the producer's: "
                f"destination_decode_context_parallel_size={dst_dcp_size}, "
                f"TPU_RAIDEN_DST_SHARDS={_raiden_dst_shards()}, "
                f"destination_cp_kv_cache_interleave_size={dst_interleave}; "
                f"producer tp={tp_size}, dcp={dcp_size}, interleave={interleave}"
            )
        self._check_identity_dcp_rank(dcp_size)
        return f"tp{tp_size}dcp{dcp_size}_prefill"

    def _glm_dcp_fold_producer_topology(self) -> str:
        """Validates a TPU_RAIDEN_GLM_DCP_FOLD producer.

        Every TP worker holds its own DCP shard (TP == DCP), and the
        destination runs this DCP size divided by the fold at the same page
        and interleave, so producer rank r holds exactly the tokens its
        destination shard r % dst_dcp takes into landing slot r // dst_dcp of
        each group. Equal page sizes are checked by the layout fingerprint.
        """
        parallel_config = self.vllm_config.parallel_config
        tp_size = int(self.tp_size)
        dcp_size = int(parallel_config.decode_context_parallel_size or 1)
        interleave = int(parallel_config.cp_kv_cache_interleave_size)
        fold = _raiden_glm_dcp_fold()
        dst_dcp_size = _raiden_dst_dcp_size(self.vllm_config)
        dst_interleave = _raiden_dst_interleave_tokens(self.vllm_config)
        if (
            _engine_is_pipeline(self.vllm_config)
            or tp_size != dcp_size
            or dst_dcp_size * fold != dcp_size
            or dst_interleave != interleave
        ):
            raise ValueError(
                "TPU_RAIDEN_GLM_DCP_FOLD needs a producer with "
                "tensor_parallel_size == decode_context_parallel_size and no "
                "pipeline parallelism, and the destination at the producer's "
                "DCP size divided by the fold at the same interleave: "
                f"destination_decode_context_parallel_size={dst_dcp_size}, "
                f"destination_cp_kv_cache_interleave_size={dst_interleave}, "
                f"fold={fold}; producer tp={tp_size}, dcp={dcp_size}, "
                f"interleave={interleave}"
            )
        _glm_dcp_fold_geometry(self.vllm_config, fold)
        if _raiden_glm_dcp_fold_lane_wire() and _raiden_dst_shards() != dcp_size:
            # Producer rank r ships to destination TP rank r, lane r // dst_dcp
            # of shard r % dst_dcp: the destination has one lane a slot.
            raise ValueError(
                "TPU_RAIDEN_GLM_DCP_FOLD_WIRE=lane needs the destination's TP "
                "size (TPU_RAIDEN_DST_SHARDS) equal to the producer's DCP size: "
                f"TPU_RAIDEN_DST_SHARDS={_raiden_dst_shards()}, dcp={dcp_size}"
            )
        self._check_identity_dcp_rank(dcp_size)
        return f"tp{tp_size}dcp{dcp_size}_fold{fold}_prefill"

    def _stage3_fold_group_tokens(self) -> int:
        """Tokens one fold group covers on the decode: fold pages of
        block_size * DCP tokens."""
        parallel = self.vllm_config.parallel_config
        return (
            int(self.vllm_config.cache_config.block_size)
            * int(parallel.decode_context_parallel_size)
            * _raiden_glm_dcp_fold()
        )

    def _check_identity_dcp_rank(self, dcp_size: int) -> None:
        """Rank k ships to (or loads from) the peer's rank k, so rank k must
        hold the same token shard on both legs. vLLM forms DCP groups from
        consecutive TP ranks, so tp_rank % dcp_size is the shard; checking it
        on each leg pins the rank -> shard map both legs share."""
        from vllm_torchtpu.distributed.dcp import get_dcp_rank

        if get_dcp_rank() != self.tp_rank % dcp_size:
            raise ValueError(
                "Raiden GLM DCP identity requires dcp_rank == tp_rank % "
                f"dcp_size: dcp_rank={get_dcp_rank()}, tp_rank={self.tp_rank}, "
                f"dcp_size={dcp_size}"
            )

    def _validate_glm_dcp_destination(self, supported: str) -> None:
        dst_dcp_size = _raiden_dst_dcp_size(self.vllm_config)
        if not _engine_is_pipeline(self.vllm_config) or self.tp_size != 1:
            raise ValueError(
                f"{supported}; a DCP destination needs a pipeline-parallel TP1 "
                f"producer, got pipeline_parallel_size="
                f"{_pipeline_parallel_size(self.vllm_config)}, "
                f"tensor_parallel_size={self.tp_size}"
            )
        if _raiden_dst_shards() != dst_dcp_size:
            raise ValueError(
                "A GLM DCP destination shards the cache over all of its TP "
                "workers: TPU_RAIDEN_DST_SHARDS must equal "
                "destination_decode_context_parallel_size, got "
                f"{_raiden_dst_shards()} and {dst_dcp_size}"
            )
        interleave = _raiden_dst_interleave_tokens(self.vllm_config)
        page_tokens = int(self.vllm_config.cache_config.block_size)
        # SparseCore RoPE packs eight 64-byte tokens per 512-byte row;
        # TensorCore caches and the DSA indexer pack four tokens per row.
        min_interleave = 8 if tpu_envs.TPU_SPARSE_MLA_ROPE_LAYOUT == "sparsecore" else 4
        if page_tokens % interleave or interleave % min_interleave:
            raise ValueError(
                "destination_cp_kv_cache_interleave_size must be a multiple "
                f"of {min_interleave} that divides the page: "
                f"interleave={interleave}, page_tokens={page_tokens}"
            )

    def _admit_raiden_dsv4_kv_cache(self, runner: TPUModelRunner) -> None:
        """Constructs the Raiden engine over DeepSeek-V4's cache classes.

        DSv4 has several attention KV cache groups, and its caches alias one
        array at the same byte offset: SWA on a CSA NoPE array, compressor
        states on their own compressed-KV array. So every pool tag names its
        cache group, and every transfer carries that group's block table.
        """
        if self._raiden_transfer_engine is not None:
            return
        controller_address = self._require_reshard_controller_address()

        from vllm_torchtpu.distributed.kv_transfer.raiden import pool_manifest as rpm

        topology = self._raiden_dsv4_admission_topology()
        role = "kv_producer" if self.is_producer else "kv_consumer"
        named_kv_caches = self.named_kv_caches
        if not named_kv_caches:
            raise ValueError(
                "Raiden pool admission requires "
                "register_kv_caches() before register_runner()"
            )
        assert runner.kv_cache_config is not None
        kv_cache_groups = tuple(runner.kv_cache_config.kv_cache_groups or ())
        raw_tensors = tuple(runner.kv_cache_raw_tensors or ())

        manifest = rpm.build_dsv4_pool_manifest(
            named_kv_caches=named_kv_caches,
            kv_cache_groups=kv_cache_groups,
            raw_tensors=raw_tensors,
        )
        rpm.verify_storage_binding(
            manifest=manifest,
            named_kv_caches=named_kv_caches,
            raw_tensors=raw_tensors,
        )
        rpm.materialize_storages(manifest)

        storages = list(manifest.storages)
        engine = self._construct_raiden_transfer_engine(storages)
        summary = dict(engine.register_pools(manifest.pool_dicts()))

        registration = self._register_raiden_stage3_work_unit(
            engine=engine,
            manifest=manifest,
            controller_address=controller_address,
        )
        summary["stage3_registration"] = registration

        self._raiden_transfer_engine = engine
        self._raiden_manifest = manifest
        self._stage3_dsv4_plan = self._measure_dsv4_pool_plan(manifest, kv_cache_groups)

        counts = manifest.tag_counts()
        geometry = manifest.geometry_by_tag()
        summary.update(
            {
                "topology": topology,
                "model_server_role": role,
                "binding": manifest.binding,
                "tag_counts": dict(counts),
                "geometry": {tag: dict(geo) for tag, geo in geometry.items()},
            }
        )
        self._raiden_admission_summary = dict(summary)
        logger.info(
            "Raiden DSv4 pool admission complete topology=%s role=%s "
            "binding=%s pools=%d storages=%d tags=%d",
            topology,
            role,
            manifest.binding,
            len(manifest.pools),
            len(manifest.storages),
            len(counts),
        )
        for pool in self._stage3_dsv4_plan:
            logger.info(
                "Raiden DSv4 pool tag=%s plan_position=%d page_tokens=%d "
                "live_bytes_per_block=%d row_bytes=%d pools=%d",
                pool.tag,
                pool.plan_position,
                pool.page_tokens,
                pool.live_bytes_per_block,
                pool.row_bytes,
                counts[pool.tag],
            )

    def _measure_dsv4_pool_plan(
        self, manifest: Any, kv_cache_groups: Sequence[Any]
    ) -> tuple[_Stage3Dsv4Pool, ...]:
        """Builds one `_Stage3Dsv4Pool` per DSv4 tag in the manifest.

        The worker has no scheduler to inherit the transfer-group plan from,
        so it recomputes one here. The two must agree: `plan_position`
        indexes the block tables the scheduler sends.
        """
        transfer_groups = _stage3_transfer_groups(kv_cache_groups, multi_group=True)
        plan_position_by_group = {
            group.cache_group_index: position
            for position, group in enumerate(transfer_groups)
        }
        geometry = manifest.geometry_by_tag()
        pools: list[_Stage3Dsv4Pool] = []
        seen: set[str] = set()
        for pool in manifest.pools:
            tag = str(pool.tag)
            if tag in seen:
                continue
            seen.add(tag)
            group_index = int(tag.rsplit(".g", 1)[1])
            position = plan_position_by_group.get(group_index)
            if position is None:
                raise RuntimeError(
                    f"DSv4 pool tag {tag!r} names kv cache group {group_index}, "
                    "which is not in the Stage-3 transfer plan "
                    f"{[g.cache_group_index for g in transfer_groups]}"
                )
            (region,) = pool.regions
            pools.append(
                _Stage3Dsv4Pool(
                    tag=tag,
                    plan_position=position,
                    page_tokens=int(
                        kv_cache_groups[group_index].kv_cache_spec.block_size
                    ),
                    live_bytes_per_block=int(geometry[tag]["live_bytes_per_block"]),
                    row_bytes=int(region.unit_bytes),
                )
            )
        if not pools:
            raise RuntimeError("DSv4 admission produced no transfer pools")
        self._stage3_dsv4_transfer_groups = transfer_groups
        return tuple(pools)

    def _raiden_dsv4_admission_topology(self) -> str:
        """Step 1: P and D run the same DP-attention sharding, so each rank
        owns whole requests and there is nothing to stripe."""
        parallel_config = self.vllm_config.parallel_config
        pcp_size = int(parallel_config.prefill_context_parallel_size or 1)
        tp_size = int(self.tp_size)
        dp_size = int(parallel_config.data_parallel_size or 1)
        if pcp_size != 1 or tp_size != 1:
            raise ValueError(
                "Raiden DSv4 admission supports DP attention only "
                f"(tp1/pcp1); got tensor_parallel_size={tp_size}, "
                f"prefill_context_parallel_size={pcp_size}"
            )
        return f"dp{dp_size}_prefill" if self.is_producer else f"dp{dp_size}_decode"

    @staticmethod
    def _measure_raiden_dsv4_layout(
        manifest: Any,
    ) -> tuple[str, dict[str, Any]]:
        from vllm_torchtpu.distributed.kv_transfer.raiden.layout_fingerprint import (
            measured_dsv4_layout_fingerprint,
        )

        return measured_dsv4_layout_fingerprint(manifest)

    @staticmethod
    def _measure_raiden_fa_layout(
        manifest: Any, block_major: bool = False
    ) -> tuple[str, dict[str, Any]]:
        from vllm_torchtpu.distributed.kv_transfer.raiden.layout_fingerprint import (
            measured_fa_layout_fingerprint,
        )

        return measured_fa_layout_fingerprint(manifest, block_major=block_major)

    @staticmethod
    def _measure_raiden_glm_layout(
        manifest: Any,
        page_tokens: int,
        indexer_seq_along_lane: bool = False,
        nope_tokens_per_row: int = 1,
    ) -> tuple[str, dict[str, Any]]:
        from vllm_torchtpu.distributed.kv_transfer.raiden.layout_fingerprint import (
            measured_glm_layout_fingerprint,
        )

        # Pipeline stage may hold no indexer layer, so the indexer class stays out of
        # the fingerprint on both sides. A DCP identity peer holds every layer, and
        # its indexer layout (packed rows or SEQ_ALONG_LANE) must match.
        return measured_glm_layout_fingerprint(
            manifest,
            page_tokens=page_tokens,
            hash_indexer=not _use_per_layer_pool_tags()
            or _raiden_glm_dcp_whole_pages(),
            indexer_seq_along_lane=indexer_seq_along_lane,
            nope_tokens_per_row=nope_tokens_per_row,
        )

    def _measure_stage3_layout(self, manifest: Any) -> tuple[str, dict[str, Any], int]:
        """Layout identity and page geometry of the admitted model."""
        if _use_raiden_dsv4_admission():
            fingerprint, payload = self._measure_raiden_dsv4_layout(manifest)
            # DSv4's roles page at different sizes, so the page_tokens the
            # controller registers is nominal. The real per-tag geometry
            # travels in the fingerprint and in each span registration.
            page_tokens = int(self.vllm_config.cache_config.block_size)
            return fingerprint, payload, page_tokens
        if self._stage3_kimi:
            from vllm_torchtpu.distributed.kv_transfer.raiden.layout_fingerprint import (  # noqa: E501
                measured_kimi_k3_layout_fingerprint,
            )

            page_tokens = int(self.vllm_config.cache_config.block_size)
            config = self.vllm_config.model_config.hf_text_config
            total_heads = int(config.linear_attn_config.get("num_heads", 0))
            source_tp = int(tpu_envs.TPU_RAIDEN_TRANSFER_PARALLELISM)
            if (
                total_heads <= 0
                or source_tp <= 0
                or total_heads % source_tp
                or source_tp % self.tp_size
            ):
                raise ValueError(
                    "Kimi source and destination TP must form complete KDA "
                    f"head shards: heads={total_heads}, "
                    f"source_tp={source_tp}, destination_tp={self.tp_size}"
                )
            fingerprint, payload = measured_kimi_k3_layout_fingerprint(
                manifest,
                page_tokens=page_tokens,
                state_fragment_heads=total_heads // source_tp,
                state_fragments=source_tp // self.tp_size,
            )
            return fingerprint, payload, page_tokens
        if _use_raiden_glm_admission():
            from vllm_torchtpu.gdn_pool_layout import (
                is_turboquant_kv_cache_dtype,
            )

            page_tokens = int(self.vllm_config.cache_config.block_size)
            nope_tokens_per_row = (
                2
                if is_turboquant_kv_cache_dtype(
                    self.vllm_config.cache_config.cache_dtype
                )
                else 1
            )
            fingerprint, payload = self._measure_raiden_glm_layout(
                manifest,
                page_tokens,
                indexer_seq_along_lane=_glm_indexer_seq_along_lane(self.vllm_config),
                nope_tokens_per_row=nope_tokens_per_row,
            )
            return fingerprint, payload, page_tokens
        if _raiden_seq_on_lane_layout():
            from vllm_torchtpu.distributed.kv_transfer.raiden.seq_on_lane import (  # noqa: E501
                measured_sol_layout_fingerprint,
                sol_fa_page_tokens,
            )

            fingerprint, payload = measured_sol_layout_fingerprint(manifest)
            return fingerprint, payload, sol_fa_page_tokens(manifest)
        from vllm_torchtpu.distributed.kv_transfer.raiden.layout_fingerprint import (
            fa_page_tokens,
        )

        assert self.runner is not None
        fingerprint, payload = self._measure_raiden_fa_layout(
            manifest, block_major=self.runner.bm_pool_layout is not None
        )
        return fingerprint, payload, fa_page_tokens(manifest)

    def _validate_stage3_transfer_parallelism(self, transfer_parallelism: int) -> None:
        """The producer must shard the transfer over exactly the rank set its
        byte-span lowering assumes: TP ranks for GLM and Kimi, a single rank
        for DSv4, PCP ranks otherwise."""
        if _use_raiden_dsv4_admission():
            # DP attention: every rank owns whole requests, so there is one
            # transfer rank and no page striping.
            if transfer_parallelism != 1:
                raise ValueError(
                    "DSv4 producer transfer parallelism must be 1 under DP "
                    f"attention; got {transfer_parallelism}"
                )
            return
        if _uses_tp_stage3_source(self.vllm_config):
            if transfer_parallelism != self.tp_size:
                raise ValueError(
                    "TP producer transfer parallelism must equal the "
                    "complete TP rank count: "
                    f"parallelism={transfer_parallelism}, "
                    f"tp_size={self.tp_size}"
                )
            return
        if _engine_is_pipeline(self.vllm_config):
            pp_size = _pipeline_parallel_size(self.vllm_config)
            stage_pcp = _pipeline_stage_pcp_size(self.vllm_config)
            if transfer_parallelism != pp_size * stage_pcp:
                raise ValueError(
                    "Pipeline producer transfer parallelism must equal the "
                    "complete PP stage count times the stage PCP size: "
                    f"parallelism={transfer_parallelism}, pp_size={pp_size}, "
                    f"pcp_size={stage_pcp}"
                )
            if not _use_per_layer_pool_tags():
                raise ValueError(
                    "A pipeline-parallel producer pairs pools by layer; set "
                    "TPU_RAIDEN_POOL_TAGS_PER_LAYER=1 on both peers"
                )
            return
        pcp_size = int(
            self.vllm_config.parallel_config.prefill_context_parallel_size or 1
        )
        if transfer_parallelism != pcp_size * self.tp_size:
            raise ValueError(
                "Producer transfer parallelism must equal the complete "
                "PCP * TP rank count: "
                f"parallelism={transfer_parallelism}, pcp_size={pcp_size}"
            )

    @staticmethod
    def _new_raiden_controller_facade(controller_address: str) -> Any:
        # The reshard surface moved off the Python controller and behind this
        # client, which fronts the native implementation. The work-unit and
        # request-block calls below keep the names and arguments they had.
        from tpu_sync.api.torch.reshard_client import ReshardClient

        return ReshardClient(controller_address)

    @staticmethod
    def _new_raiden_id(fields: dict[str, Any]) -> Any:
        rpc = importlib.import_module("tpu_sync.rpc.raiden_controller")
        return rpc.RaidenId(**fields)

    @staticmethod
    def _new_raiden_manager(**kwargs: Any) -> "KVCacheManager":
        from tpu_sync.api.torch.kv_cache_manager import KVCacheManager

        return KVCacheManager(**kwargs)

    def _raiden_transfer_streams(self) -> int:
        """TCP streams the producer's transport opens per (pool, peer) push.

        TPU_RAIDEN_TRANSFER_STREAMS decouples the stream fan-out from the
        source rank count (TPU_RAIDEN_TRANSFER_PARALLELISM); unset or 0
        keeps the historical one-stream-per-rank coupling, and a larger
        value is clamped to the rank count, matching the source store's
        planner default."""
        parallelism = self._raiden_transfer_parallelism()
        streams = int(tpu_envs.TPU_RAIDEN_TRANSFER_STREAMS)
        if streams <= 0:
            return parallelism
        if streams > parallelism:
            logger.warning(
                "TPU_RAIDEN_TRANSFER_STREAMS=%d exceeds the transfer "
                "parallelism %d; clamping",
                streams,
                parallelism,
            )
            return parallelism
        return streams

    def _raiden_transfer_parallelism(self) -> int:
        parallelism = int(tpu_envs.TPU_RAIDEN_TRANSFER_PARALLELISM)
        if parallelism <= 0:
            raise ValueError("TPU_RAIDEN_TRANSFER_PARALLELISM must be positive")
        return parallelism

    def _local_raiden_transfer_rank(self) -> int:
        if _engine_is_pipeline(self.vllm_config):
            from vllm.distributed.parallel_state import get_pp_group

            stage = int(get_pp_group().rank_in_group)
            stage_pcp = _pipeline_stage_pcp_size(self.vllm_config)
            if not self.is_producer or stage_pcp == 1:
                return stage
            # A PP x PCP producer is one unit per stage-local PCP rank, the
            # index its kernels own tokens and GDN heads by: stage-major.
            from vllm_torchtpu.distributed.pcp import get_pcp_rank

            return stage * stage_pcp + int(get_pcp_rank())
        if not self.is_producer:
            return int(self.tp_rank)
        if _uses_tp_stage3_source(self.vllm_config):
            return int(self.tp_rank)
        if _use_raiden_dsv4_admission():
            # DP attention: one transfer rank per engine.
            return 0
        # The chunk whose KV this worker holds is the one its kernels computed,
        # so this is the kernels' partition index. That index is the position
        # of this worker's device in the PCP mesh, and the mesh is built in
        # rank order, so it is the PCP rank. #554 had to read it back off the
        # device id instead, because Torchtpu built the kernel DeviceAssignment
        # from device enumeration rather than from the mesh;
        # google-pytorch/torch_tpu#3522 removed the hardcoded enumeration and
        # enabled device assignment based on PCP rank.
        from vllm_torchtpu.distributed.pcp import get_pcp_rank

        if self.tp_size == 1:
            return int(get_pcp_rank())
        # A work-unit identity enumerates workers, not GDN head shards. FA
        # lowering consumes PCP and TP coordinates separately; GDN uses the
        # transposed (TP, PCP) head order. Include both axes here so TP peers
        # cannot overwrite each other's source registration.
        return int(get_pcp_rank()) * self.tp_size + self.tp_rank

    def _raiden_engine_id(self) -> str:
        env_id = str(tpu_envs.TPU_RAIDEN_ENGINE_ID).strip()
        if env_id:
            return env_id
        config_id = getattr(
            getattr(self.vllm_config, "kv_transfer_config", None),
            "engine_id",
            None,
        )
        if config_id:
            return str(config_id).strip()
        default_job = "prefill" if self.is_producer else "decode"
        return f"{default_job}-engine"

    def _maybe_host_reshard_store(self) -> None:
        """In-engine hosting (zero sidecars): each engine's transfer-rank-0
        worker owns the in-process reshard store — the framed reshard
        service plus the dispatch controller its local workers register
        with. Peer ranks only register into it, with bounded retries."""
        if not _reshard_store_mode() or self._reshard_store is not None:
            return
        if self._local_raiden_transfer_rank() != 0:
            return
        from tpu_sync.api.torch import reshard_store as _reshard_store_mod

        default_job = "prefill" if self.is_producer else "decode"
        job_name = str(tpu_envs.TPU_RAIDEN_JOB_NAME).strip() or default_job
        store_kwargs: dict[str, Any] = dict(
            raiden_id=_reshard_store_mod.RaidenId(
                job_name=job_name,
                job_replica_id=self._raiden_engine_id(),
                data_name="reshard_store",
                data_replica_idx=self.dp_rank,
            ),
            store_server_ip=_reshard_advertise_host(self.dp_rank),
            raiden_controller_port=(
                int(tpu_envs.TPU_RAIDEN_STORE_DISPATCH_PORT_BASE) + int(self.dp_rank)
            ),
            reshard_service_port=_reshard_service_port(self.dp_rank),
        )
        # The registry must outlive the prefill lease. A producer pins its
        # KV blocks for TPU_P2P_WAIT_PULL_TIMEOUT, and a registration purged
        # before that will cause every later decoder pull fail.
        registry_ttl_s = float(dist_utils.get_raiden_registry_ttl_s())
        lease_s = int(dist_utils.get_p2p_wait_pull_timeout())
        if getattr(_reshard_store_mod, "SUPPORTS_REQUEST_REGISTRY_TTL", False):
            self._reshard_store = _reshard_store_mod.ReshardStore(
                request_registry_ttl_s=registry_ttl_s, **store_kwargs
            )
        else:
            # For older tpu_sync wheels the registry TTL is hard-coded at 600s.
            self._reshard_store = _reshard_store_mod.ReshardStore(**store_kwargs)
            registry_ttl_s = float(
                getattr(self._reshard_store, "request_registry_ttl_s", 600.0) or 600.0
            )
            if registry_ttl_s < lease_s:
                logger.warning(
                    "Installed tpu_sync ReshardStore does not accept "
                    "request_registry_ttl_s; its registry TTL stays at "
                    "%.0fs while TPU_P2P_WAIT_PULL_TIMEOUT=%ds. Consumer "
                    "pulls issued more than %.0fs after prefill will fail."
                    " Consider upgrading tpu_sync to set the registry TTL.",
                    registry_ttl_s,
                    lease_s,
                    registry_ttl_s,
                )
        logger.info(
            "TPURaidenConnectorWorker rank%d --> hosting reshard store "
            "service=%s dispatch=%s registry_ttl_s=%.0f (lease %ds)",
            self.tp_rank,
            _reshard_service_address(self.dp_rank),
            _reshard_dispatch_address(self.dp_rank),
            registry_ttl_s,
            lease_s,
        )

    def _raiden_interleave_tokens(
        self, page_tokens: int, transfer_parallelism: int
    ) -> int:
        """Returns the kernel interleave driving byte-span lowering."""
        page_tokens = int(page_tokens)
        transfer_parallelism = int(transfer_parallelism)
        if page_tokens <= 0:
            raise ValueError("Raiden page_tokens must be positive")
        if transfer_parallelism <= 0:
            raise ValueError("Raiden transfer_parallelism must be positive")
        # A TP1 destination is logically contiguous even if an unrelated PCP
        # option remains present in its shared ParallelConfig, and so is a
        # pipeline stage without PCP, which holds every token of its layers.
        if (
            not self.is_producer
            or transfer_parallelism == 1
            or (
                _engine_is_pipeline(self.vllm_config)
                and _pipeline_stage_pcp_size(self.vllm_config) == 1
            )
        ):
            return page_tokens
        parallel_config = self.vllm_config.parallel_config
        if self._stage3_kimi:
            return page_tokens
        interleave_tokens = int(parallel_config.cp_kv_cache_interleave_size or 0)
        if interleave_tokens <= 0:
            raise ValueError(
                "Stage-3 PCP source requires a positive cp_kv_cache_interleave_size"
            )
        if page_tokens % interleave_tokens:
            raise ValueError(
                "Stage-3 PCP page geometry requires page_tokens divisible by "
                "cp_kv_cache_interleave_size: "
                f"page_tokens={page_tokens}, "
                f"cp_kv_cache_interleave_size={interleave_tokens}"
            )
        return interleave_tokens

    def _raiden_work_unit_fields(self, transfer_rank: int) -> dict[str, Any]:
        default_job = "prefill" if self.is_producer else "decode"
        job_name = str(tpu_envs.TPU_RAIDEN_JOB_NAME).strip() or default_job
        engine_id = self._raiden_engine_id()
        # A TP>1 decode engine registers one unit per TP worker (transfer
        # rank = tp_rank); the replica label must tell them apart or the
        # coordinator rejects the leader's dst_units as duplicates.
        return stage3_fa_raiden_id_fields(
            job_name=job_name,
            engine_id=engine_id,
            dp_rank=self.dp_rank,
            transfer_rank=transfer_rank,
            is_producer=self.is_producer,
            per_rank_unit=(
                self.is_producer
                or int(self.tp_size) > 1
                or _engine_is_pipeline(self.vllm_config)
            ),
        )

    def _register_raiden_stage3_work_unit(
        self,
        *,
        engine: Any,
        manifest: Any,
        controller_address: str,
    ) -> dict[str, Any]:
        """Measure and register this worker with its cluster controller."""
        data_address = str(getattr(engine, "transfer_address", "")).strip()
        listener_address = str(getattr(engine, "listener_address", "")).strip()
        if not data_address:
            raise RuntimeError(
                "Stage-3 Raiden manager did not advertise a data endpoint"
            )
        if not listener_address:
            raise RuntimeError(
                "Stage-3 Raiden manager did not advertise a listener endpoint"
            )

        fingerprint, fingerprint_payload, page_tokens = self._measure_stage3_layout(
            manifest
        )
        transfer_parallelism = self._raiden_transfer_parallelism()
        transfer_rank = self._local_raiden_transfer_rank()
        interleave_tokens = self._raiden_interleave_tokens(
            page_tokens, transfer_parallelism
        )
        if self.is_producer:
            self._validate_stage3_transfer_parallelism(transfer_parallelism)
        if transfer_rank < 0 or transfer_rank >= transfer_parallelism:
            raise ValueError(
                "Raiden transfer rank is outside the admitted parallelism: "
                f"rank={transfer_rank}, parallelism={transfer_parallelism}"
            )

        unit = self._new_raiden_id(self._raiden_work_unit_fields(transfer_rank))
        if _reshard_store_mode():
            self._wait_for_address_ready(controller_address, timeout_s=60.0)
        facade = self._new_raiden_controller_facade(controller_address)
        # Store mode: the store is brought up by this engine's rank-0
        # worker in parallel with the peer ranks' init — bounded retry
        # instead of the sidecar era's launcher-ordered readiness.
        registration_deadline = time.time() + (120.0 if _reshard_store_mode() else 0.0)
        while True:
            try:
                facade.register_work_unit(
                    unit=unit,
                    shards=[data_address],
                    control_plane_rpc_address=listener_address,
                    pool_manifest=manifest.pool_dicts(),
                    layout_fingerprint=fingerprint,
                    page_tokens=page_tokens,
                    transfer_parallelism=transfer_parallelism,
                    transfer_rank=transfer_rank,
                )
                break
            except Exception as exc:  # noqa: BLE001 — retry-or-reraise
                if time.time() >= registration_deadline:
                    raise
                logger.info(
                    "Raiden work-unit registration to %s not accepted yet "
                    "(%s); retrying",
                    controller_address,
                    exc,
                )
                time.sleep(0.5)

        self._raiden_controller_facade = facade
        self._raiden_controller_address = controller_address
        self._raiden_work_unit = unit
        self._raiden_layout_fingerprint = fingerprint
        self._raiden_layout_fingerprint_payload = dict(fingerprint_payload)
        logger.info(
            "Raiden work unit registered controller=%s unit=%s "
            "data=%s listener=%s page_tokens=%d transfer_rank=%d/%d "
            "interleave_tokens=%d layout_fingerprint=%s",
            controller_address,
            unit,
            data_address,
            listener_address,
            page_tokens,
            transfer_rank,
            transfer_parallelism,
            interleave_tokens,
            fingerprint,
        )
        return {
            "controller_address": controller_address,
            "unit": dict(self._raiden_work_unit_fields(transfer_rank)),
            "shards": [data_address],
            "control_plane_rpc_address": listener_address,
            "layout_fingerprint": fingerprint,
            "layout_fingerprint_payload": dict(fingerprint_payload),
            "page_tokens": page_tokens,
            "interleave_tokens": interleave_tokens,
            "transfer_parallelism": transfer_parallelism,
            "transfer_rank": transfer_rank,
        }

    def raiden_admission_summary(self) -> dict[str, Any]:
        if self._raiden_admission_summary is None:
            return {"admitted": False}
        return dict(self._raiden_admission_summary)

    def _raiden_hybrid_admission_topology(self) -> str:
        if self._stage3_kimi:
            return self._raiden_kimi_k3_admission_topology()
        return self._raiden_qwen35_admission_topology()

    def _raiden_kimi_k3_admission_topology(self) -> str:
        dst_shards = tpu_envs.TPU_RAIDEN_DST_SHARDS
        if dst_shards is None:
            raise ValueError(
                "TPU_RAIDEN_DST_SHARDS must be explicitly set to the decode "
                "TP size on both prefill and decode workers for Kimi Stage-3"
            )
        parallel_config = self.vllm_config.parallel_config
        pcp_size = int(parallel_config.prefill_context_parallel_size or 1)
        tp_size = int(parallel_config.tensor_parallel_size or self.tp_size)
        dp_size = int(parallel_config.data_parallel_size or 1)
        pp_size = _pipeline_parallel_size(self.vllm_config)
        source_parallelism = self._raiden_transfer_parallelism()
        expected_tp = source_parallelism if self.is_producer else dst_shards
        if (
            dst_shards <= 0
            or pcp_size != 1
            or tp_size != expected_tp
            or pp_size != 1
            or source_parallelism % dst_shards
        ):
            raise ValueError(
                "Kimi Stage-3 requires PCP1, producer TP equal to "
                "TPU_RAIDEN_TRANSFER_PARALLELISM, destination TP equal "
                "to TPU_RAIDEN_DST_SHARDS, and PP1: "
                f"tp={tp_size}, pcp={pcp_size}, pp={pp_size}, dp={dp_size}, "
                f"source_parallelism={source_parallelism}, "
                f"dst_shards={dst_shards}"
            )
        role = "prefill" if self.is_producer else "decode"
        return f"tp{tp_size}dp{dp_size}_{role}"

    def _raiden_qwen35_admission_topology(self) -> str:
        return raiden_qwen35_admission_topology(
            self.vllm_config,
            is_producer=self.is_producer,
            tp_size_fallback=self.tp_size,
            seq_on_lane=_raiden_seq_on_lane_layout(),
        )

    def _model_config_int(self, name: str, default: int) -> int:
        model_config = self.vllm_config.model_config
        hf_config = model_config.hf_config
        if hf_config is None:
            hf_config = model_config
        text_config = getattr(hf_config, "text_config", hf_config)
        value = getattr(text_config, name, None)
        return int(default if value is None else value)

    def _local_head_count(self, total_heads: int) -> int:
        total_heads = int(total_heads)
        if total_heads <= 0:
            return 0
        parallel_config = self.vllm_config.parallel_config
        tp_size = int(parallel_config.tensor_parallel_size or self.tp_size)
        if total_heads < tp_size:
            return 1
        if total_heads % tp_size:
            raise ValueError(
                f"total_heads={total_heads} must be divisible by tp_size={tp_size}"
            )
        return total_heads // tp_size

    def _gdn_head_geometry(self) -> GdnHeadGeometry:
        """Use the compute path's QK replication and V-head ownership."""
        parallel_config = self.vllm_config.parallel_config
        degree = int(parallel_config.prefill_context_parallel_size or 1) * int(
            parallel_config.tensor_parallel_size or self.tp_size
        )
        return derive_gdn_head_geometry(
            self._model_config_int("linear_num_key_heads", 0),
            self._model_config_int("linear_num_value_heads", 0),
            degree,
        )

    def _validate_gdn_transfer_geometry(self, source: GdnHeadGeometry) -> None:
        """Reject state mappings the byte-span lowering cannot represent."""
        destination = derive_gdn_head_geometry(
            source.num_kq_heads, source.num_v_heads, _raiden_dst_shards()
        )
        # A sharded pipeline source with a whole number of destination shards
        # per rank fans its heads out, copying Q/K rows to every destination
        # replica (seq_on_lane.lower_gdn_state_fanout_spans_sol).
        # TODO(yinlin): admit the fan-out for other producers once startup
        # rejects the shapes the [Q|K|V] conv lowering cannot represent; they
        # keep the refusal below until then.
        if (
            _engine_is_pipeline(self.vllm_config)
            and source.parallel_size > 1
            and destination.parallel_size > source.parallel_size
            and destination.parallel_size % source.parallel_size == 0
        ):
            return
        # Otherwise the lowerer concatenates source regions for fan-in, or
        # splits a full-width source. Neither operation removes or creates
        # Q/K replicas, unlike logical head-based resharding.
        if source.kq_replication_factor != destination.kq_replication_factor:
            raise ValueError(
                "GDN state transfer cannot change Q/K replication: "
                f"source={source.kq_replication_factor}, "
                f"destination={destination.kq_replication_factor}"
            )
        if (
            source.parallel_size != 1
            and source.parallel_size % destination.parallel_size
        ):
            raise ValueError(
                "GDN destination shards must divide producer parallelism (or, "
                "for a pipeline producer, be a multiple of it), unless the "
                f"producer holds the full state: source={source.parallel_size}, "
                f"destination={destination.parallel_size}"
            )

    def process_send_load(
        self,
        metadata: TPUConnectorMetadata,
        wait_for_completion: bool = False,
        report_completion: bool = True,
        hold_stage3_loads: bool = False,
    ) -> TPUConnectorMetadata | None:
        """Registers a producer's sends or starts a consumer's loads.

        With ``hold_stage3_loads`` a Stage-3 consumer handles its release-only
        and fail-only entries here and returns the entries that start a
        transfer, unsubmitted, for submit_held_stage3_loads.
        """
        engine = self._ensure_raiden_transfer_engine()
        if metadata.fold_list:
            # The step boundary: no forward of this step is enqueued yet.
            self._stage3_fold_take_named(metadata)
        if self.is_producer:
            ahead_req_ids = [
                req_id
                for req_id, req_meta in metadata.reqs_to_send.items()
                if req_meta.registered_ahead is True
            ]
            if ahead_req_ids and not stage3_register_ahead_enabled(self.vllm_config):
                # The finish-time sync below skips these sends and this
                # process's runner does not fence its drafter's KV writes,
                # so nothing would order them before the consumer's read.
                raise RuntimeError(
                    "Stage-3 sends published ahead of the finish reached a "
                    "worker whose register-ahead decision is off: req_ids="
                    f"{sorted(ahead_req_ids)}"
                )
            if self.vllm_config.speculative_config is not None and len(
                ahead_req_ids
            ) < len(metadata.reqs_to_send):
                # Publishing a source lets Raiden read its pinned buffers
                # immediately, including on a no-forward scheduler step.
                # Draft KV writes can still be deferred after forward returns;
                # materialize the model's typed KV views and wait before
                # handing them to the external transfer engine. Admission's
                # raw storage buffers alone do not express those writes.
                # A send published ahead of the finish is registered before
                # its own forward: the runner instead fences every KV write
                # of that step under the sampled-token copy (sample_tokens),
                # which the consumer's pull is gated on.
                synchronize_tensors(self._flattened_kv_cache_tensors(), wait=True)
            if _use_raiden_dsv4_admission():
                self._register_stage3_request_blocks_dsv4(metadata)
            elif _use_raiden_glm_admission() or _uses_tp_stage3_source(
                self.vllm_config
            ):
                self._register_stage3_request_row_spans(metadata)
            else:
                self._register_stage3_request_blocks(metadata)
            return

        if hold_stage3_loads:
            assert not wait_for_completion
            metadata, held = _split_held_stage3_loads(metadata)
            self._submit_stage3_loads(metadata, engine)
            return held
        # Inline mode waits for the loads below, so the coordination RPCs
        # must have run before the wait loop starts polling.
        self._submit_stage3_loads(metadata, engine, synchronous=wait_for_completion)
        submitted_loads = set(metadata.reqs_to_load)
        if wait_for_completion:
            self._wait_for_recving(submitted_loads)
            if not report_completion:
                self._suppress_done_recving.update(submitted_loads)

    def _require_stage3_controller(self) -> tuple[Any, str]:
        facade = self._raiden_controller_facade
        address = str(self._raiden_controller_address or "").strip()
        if facade is None or not address:
            raise RuntimeError(
                "Stage-3 request flow requires successful work-unit "
                "registration with an explicit destination controller"
            )
        return facade, address

    @staticmethod
    def _maybe_delay_stage3_registration_for_test(
        metadata: TPUConnectorMetadata,
    ) -> None:
        """TEST-ONLY fault injection (TPU_RAIDEN_TEST_REGISTRATION_DELAY_S):
        widen the out-of-band registration race by delaying the producer's
        registration step, reproducing a saturated producer whose
        registration-carrying step runs long after the finish response.
        On a producer that registers ahead the sleep runs before the
        prompt-completing forward and delays the finish response by the
        same amount, so it widens the race only for finish-time
        registration (TPU_RAIDEN_STAGE3_REGISTER_AHEAD=0, GLM, DSv4,
        Kimi-K3)."""
        delay_s = dist_utils.get_stage3_test_registration_delay_s()
        if delay_s > 0 and metadata.reqs_to_send:
            logger.warning(
                "TEST INJECTION: delaying Stage-3 request-block registration by "
                "%.1fs for req_ids=%s",
                delay_s,
                sorted(metadata.reqs_to_send),
            )
            time.sleep(delay_s)

    def _release_stage3_ahead_registrations(
        self, facade: Any, metadata: TPUConnectorMetadata, transfer_rank: int
    ) -> None:
        """Retires this rank's registration of each uuid the scheduler
        published ahead of the finish and did not hand to a consumer
        (preemption, abort, a shorter finish); no finished_sending is
        reported for it. Runs before the step's registrations, so a request
        published again under a fresh uuid finds no registration of the
        old one."""
        for req_id, uuid in metadata.reqs_to_release.items():
            registration = self._stage3_registered_sends.get(req_id)
            if registration is None or registration.uuid != int(uuid):
                continue
            del self._stage3_registered_sends[req_id]
            self._stage3_status_probe_next.pop(req_id, None)
            self._stage3_ahead_released += 1
            facade.release_request_blocks(req_id=req_id, uuid=int(uuid))
            logger.info(
                "%s",
                json.dumps(
                    {
                        "event": "raiden_stage3_registration_released",
                        "req_id": req_id,
                        "uuid": int(uuid),
                        "transfer_rank": transfer_rank,
                        "released": self._stage3_ahead_released,
                    },
                    sort_keys=True,
                ),
            )

    def _register_stage3_request_blocks(self, metadata: TPUConnectorMetadata) -> None:
        """Registers only this PCP rank's interleaved physical source blocks."""
        facade, _ = self._require_stage3_controller()
        if self._raiden_work_unit is None:
            raise RuntimeError("Stage-3 producer work unit is not registered")
        parallelism = self._raiden_transfer_parallelism()
        transfer_rank = self._local_raiden_transfer_rank()
        if transfer_rank < 0 or transfer_rank >= parallelism:
            raise ValueError(
                "Stage-3 producer transfer rank is outside parallelism: "
                f"rank={transfer_rank}, parallelism={parallelism}"
            )
        self._maybe_delay_stage3_registration_for_test(metadata)
        # A pipeline stage holds every token of its own layers: its byte
        # spans are lowered over the stage's PCP ranks alone (one contiguous
        # owner without PCP), and the layer subset is expressed through
        # per-layer pool tags instead.
        pipeline = _engine_is_pipeline(self.vllm_config)
        if pipeline:
            lowering_parallelism = _pipeline_stage_pcp_size(self.vllm_config)
            lowering_rank = transfer_rank % lowering_parallelism
        else:
            lowering_parallelism = parallelism // self.tp_size
            lowering_rank = transfer_rank // self.tp_size

        now = time.time()
        expired_terminal_req_ids = [
            req_id
            for req_id, registration in self._stage3_terminal_sends.items()
            if registration.expiration_time <= now
        ]
        for req_id in expired_terminal_req_ids:
            self._stage3_terminal_sends.pop(req_id, None)
            self._stage3_reported_sends.discard(req_id)
            self._stage3_prune_state_send_tracking(req_id)

        self._release_stage3_ahead_registrations(facade, metadata, transfer_rank)

        for req_id, req_meta in metadata.reqs_to_send.items():
            uuid = int(req_meta.uuid)
            num_tokens = int(req_meta.num_tokens or 0)
            expiration_time = float(req_meta.expiration_time)
            if num_tokens <= 0:
                raise ValueError("Stage-3 producer send metadata requires num_tokens")
            if expiration_time <= 0:
                raise ValueError(
                    "Stage-3 producer send metadata requires a positive expiration_time"
                )
            page_tokens = int(self.vllm_config.cache_config.block_size)
            interleave_tokens = self._raiden_interleave_tokens(
                page_tokens, lowering_parallelism
            )
            scheduler_block_tokens = page_tokens * lowering_parallelism
            expected_scheduler_blocks = (
                num_tokens + scheduler_block_tokens - 1
            ) // scheduler_block_tokens
            scheduler_ids = tuple(
                int(block_id) for block_id in req_meta.local_block_ids
            )
            if len(scheduler_ids) != expected_scheduler_blocks:
                raise ValueError(
                    "Stage-3 producer scheduler block count is inconsistent "
                    f"with PCP geometry: blocks={len(scheduler_ids)}, "
                    f"expected={expected_scheduler_blocks}, "
                    f"num_tokens={num_tokens}, page_tokens={page_tokens}, "
                    f"interleave_tokens={interleave_tokens}, "
                    f"parallelism={parallelism}"
                )
            # This rank's declared source map, lowered from the kernel's own
            # layout package to the byte-span IR: owned interleave slices
            # packed dense rank-major over this rank's blocks (a prefix of
            # the shared scheduler BlockTable ids), split at destination
            # page boundaries, scaled to bytes. The producer-side semantic
            # checks live in this construction and Raiden's byte-level
            # registration/planning validation.
            from vllm_torchtpu.distributed.kv_transfer.raiden.byte_spans import (  # noqa: E501
                lower_fa_spans,
                owned_token_ranges,
            )

            owned_tokens = sum(
                end - start
                for start, end in owned_token_ranges(
                    num_tokens=num_tokens,
                    transfer_rank=lowering_rank,
                    parallelism=lowering_parallelism,
                    interleave_tokens=interleave_tokens,
                )
            )
            owned_blocks = (owned_tokens + page_tokens - 1) // page_tokens
            local_ids = scheduler_ids[:owned_blocks]
            fa_pool_spans = []
            dst_shards = _raiden_dst_shards()
            if _raiden_seq_on_lane_layout():
                from vllm_torchtpu.distributed.kv_transfer.raiden.seq_on_lane import (  # noqa: E501
                    lower_fa_spans_sol,
                    sol_fa_geometry_from_manifest,
                )

                assert self._raiden_manifest is not None
                fa_registration = lower_fa_spans_sol(
                    num_tokens=num_tokens,
                    transfer_rank=lowering_rank,
                    parallelism=lowering_parallelism,
                    interleave_tokens=interleave_tokens,
                    page_tokens=page_tokens,
                    geometry=sol_fa_geometry_from_manifest(self._raiden_manifest),
                    dst_shards=dst_shards,
                    block_ids=list(local_ids),
                    producer_tp_size=self.tp_size,
                    producer_tp_rank=self.tp_rank,
                    total_kv_heads=self._model_config_int("num_key_value_heads", 0),
                    dst_dcp_size=_raiden_dst_dcp_size(self.vllm_config),
                )
            else:
                if dst_shards != 1 or self.tp_size != 1:
                    raise ValueError(
                        "TPU_RAIDEN_DST_SHARDS > 1 requires the seq-along-lane "
                        "FA layout (head shards are not placement-exact on "
                        "the token-major layout)"
                    )
                token_bytes = self._stage3_fa_token_bytes(page_tokens)
                fa_registration = lower_fa_spans(
                    num_tokens=num_tokens,
                    transfer_rank=lowering_rank,
                    parallelism=lowering_parallelism,
                    interleave_tokens=interleave_tokens,
                    page_tokens=page_tokens,
                    token_bytes=token_bytes,
                    block_ids=list(local_ids),
                )
            if fa_registration.spans:
                # One identical declaration per FA tag this rank holds
                # (one per FA layer under per-layer tags).
                fa_pool_spans = [
                    dataclasses.replace(fa_registration, tag=tag)
                    for tag in self._stage3_fa_registration_tags()
                ]
            terminal = self._stage3_terminal_sends.get(req_id)
            if terminal is not None:
                if (
                    terminal.uuid != uuid
                    or terminal.local_block_ids != local_ids
                    or terminal.num_tokens != num_tokens
                ):
                    raise ValueError(
                        "Conflicting replay after terminal Stage-3 producer "
                        f"registration for req_id={req_id}"
                    )
                continue
            existing = self._stage3_registered_sends.get(req_id)
            if existing is not None:
                if (
                    existing.uuid != uuid
                    or existing.local_block_ids != local_ids
                    or existing.num_tokens != num_tokens
                ):
                    raise ValueError(
                        "Conflicting duplicate Stage-3 producer registration "
                        f"for req_id={req_id}"
                    )
                continue
            try:
                # T3.1 sibling collapse: one registration carries the FA
                # spans plus every GDN state class's spans under the SAME
                # req_id/uuid — one D5 row per rank, one claim lifecycle.
                # The controller filters registrations per requested tag at
                # plan build.
                pool_spans = list(fa_pool_spans)
                pool_spans.extend(
                    self._stage3_state_pool_spans(
                        req_meta.mamba_state_block_ids,
                        lowering_rank,
                        lowering_parallelism,
                    )
                )
                with TraceAnnotation(
                    "KV_Cache_Prefill_Register_Blocks",
                    uuid=uuid,
                    request_id=str(req_id),
                    num_tokens=num_tokens,
                    num_blocks=len(local_ids),
                ):
                    facade.register_request_blocks(
                        req_id=req_id,
                        uuid=uuid,
                        unit=self._raiden_work_unit,
                        block_ids=list(local_ids),
                        pool_spans=pool_spans,
                    )
            except (RuntimeError, ValueError) as exc:
                if _STAGE3_REGISTRATION_CANCELLED_ERROR not in str(exc):
                    raise
                # Another rank won the expiry race and atomically sealed this
                # request generation before this slow rank reached D5. There
                # is no local registration to complete or release. Retain a
                # fresh local tombstone so metadata replay is idempotent, and
                # contribute this rank's terminal vote to PCP aggregation.
                tombstone_deadline = time.time() + float(
                    dist_utils.get_p2p_wait_pull_timeout()
                )
                self._stage3_terminal_sends[req_id] = _Stage3RegisteredSend(
                    uuid=uuid,
                    local_block_ids=local_ids,
                    num_tokens=num_tokens,
                    expiration_time=tombstone_deadline,
                )
                self._done_sending.add(req_id)
                logger.warning(
                    "TPURaidenConnectorWorker rank%d --> Stage-3 request "
                    "registration was already cancelled req_id=%s uuid=%d",
                    self.tp_rank,
                    req_id,
                    uuid,
                )
                continue
            # Registered ahead of the scheduler's finish (every pipeline
            # stage; a PCP, TP or DP rank for a send published in the
            # prompt-completing step): no TTL and no status probe until
            # finished_req_ids names the request.
            registered_ahead = pipeline or req_meta.registered_ahead is True
            self._stage3_registered_sends[req_id] = _Stage3RegisteredSend(
                uuid=uuid,
                local_block_ids=local_ids,
                num_tokens=num_tokens,
                expiration_time=(float("inf") if registered_ahead else expiration_time),
                finish_pending=registered_ahead,
                registered_ahead=req_meta.registered_ahead is True,
                registered_at=time.time(),
            )
            if not any(reg.spans for reg in pool_spans):
                # This PCP rank owns no physical page for the request. It has
                # nevertheless published an empty D5 entry so controller
                # lookup sees the complete source unit set, and is terminal
                # immediately: there is no native transfer to wait for.
                self._stage3_send_outcomes.setdefault(req_id, "done")
            logger.info(
                "%s",
                json.dumps(
                    {
                        "event": ("raiden_stage3_request_blocks_registered"),
                        "req_id": req_id,
                        "uuid": uuid,
                        "num_tokens": num_tokens,
                        "transfer_rank": transfer_rank,
                        "parallelism": parallelism,
                        "page_tokens": page_tokens,
                        "interleave_tokens": interleave_tokens,
                        "scheduler_blocks": expected_scheduler_blocks,
                        "owned_blocks": len(local_ids),
                        "owned_tokens": owned_tokens,
                        "declared_spans": (
                            len(fa_pool_spans[0].spans) if fa_pool_spans else 0
                        ),
                        "registered_ahead": req_meta.registered_ahead is True,
                    },
                    sort_keys=True,
                ),
            )
            logger.debug(
                "TPURaidenConnectorWorker rank%d --> registered Stage-3 "
                "send req_id=%s uuid=%d transfer_rank=%d/%d blocks=%s",
                self.tp_rank,
                req_id,
                uuid,
                transfer_rank,
                parallelism,
                list(local_ids),
            )

    @staticmethod
    def _measure_glm_tag_geometry(manifest: Any) -> dict[str, tuple[int, int]]:
        """Per-tag (live_bytes_per_block, row_bytes) of an admitted GLM
        manifest."""
        geometry = manifest.geometry_by_tag()
        result: dict[str, tuple[int, int]] = {}
        for tag in _STAGE3_GLM_TRANSFER_POOL_TAGS:
            geo = geometry.get(tag)
            if not geo:
                # Pipeline stage whose layers all reuse an earlier layer's top-k
                # holds no indexer cache.
                if tag == "dsa.idx" and _use_per_layer_pool_tags():
                    continue
                raise RuntimeError(f"Stage-3 GLM manifest is missing tag {tag!r}")
            # One entry per exact pool tag: the class tag, or one per layer
            # under per-layer tags.
            for pool in manifest.pools_of_class(tag):
                (region,) = pool.regions
                result.setdefault(
                    pool.tag,
                    (int(geo["live_bytes_per_block"]), int(region.unit_bytes)),
                )
        return result

    def _register_stage3_request_row_spans(
        self, metadata: TPUConnectorMetadata
    ) -> None:
        """Register this producer rank's row-granular span stripe.

        Kimi reuses the GLM lowering for its replicated MLA cache and adds
        one complete source fragment for each KDA state group.

        A send published in the prompt-completing step (a GLM TP or DCP
        producer under stage3_register_ahead_enabled) is registered before
        that step's forward: it starts finish_pending with no TTL, and a
        rank owning none of its pages completes it only once
        finished_req_ids names the request (get_finished), so a release
        before the finish leaves nothing behind.
        """
        from vllm_torchtpu.distributed.kv_transfer.raiden.byte_spans import (
            lower_glm_dcp_fold_spans,
            lower_glm_dcp_identity_spans,
            lower_glm_dcp_row_spans,
            lower_glm_row_spans,
        )

        facade, _ = self._require_stage3_controller()
        if self._raiden_work_unit is None:
            raise RuntimeError("Stage-3 producer work unit is not registered")
        parallelism = self._raiden_transfer_parallelism()
        transfer_rank = self._local_raiden_transfer_rank()
        self._maybe_delay_stage3_registration_for_test(metadata)
        # A DCP identity producer's transfer rank is its TP rank; it ships its
        # own pages whole to the destination's same TP rank, whose DCP shard
        # (tp_rank % dcp, checked at admission on both legs) is its own.
        dcp_identity = _raiden_glm_dcp_identity()
        # A fold producer rank (TP == DCP) ships each page whole to every
        # destination TP rank of its shard, as landing slot
        # tp_rank // dst_dcp of the page's group.
        dcp_fold = _raiden_glm_dcp_fold()

        now = time.time()
        expired_terminal_req_ids = [
            req_id
            for req_id, registration in self._stage3_terminal_sends.items()
            if registration.expiration_time <= now
        ]
        for req_id in expired_terminal_req_ids:
            self._stage3_terminal_sends.pop(req_id, None)
            self._stage3_reported_sends.discard(req_id)
            self._stage3_prune_state_send_tracking(req_id)

        self._release_stage3_ahead_registrations(facade, metadata, transfer_rank)

        tag_geometry = self._stage3_row_geometry
        page_tokens = int(self.vllm_config.cache_config.block_size)
        # A pipeline stage holds every token of its own layers: it owns every
        # page, and per-layer pool tags express its layer subset.
        pipeline = _engine_is_pipeline(self.vllm_config)
        lowering_parallelism = 1 if pipeline else parallelism
        lowering_rank = 0 if pipeline else transfer_rank
        # A DCP destination (admitted for pipeline, DCP and DCP identity
        # producers) shards each page's tokens over its ranks.
        dst_dcp_size = (
            _raiden_dst_dcp_size(self.vllm_config) if _use_raiden_glm_admission() else 1
        )
        dst_interleave_tokens = (
            _raiden_dst_interleave_tokens(self.vllm_config) if dst_dcp_size > 1 else 0
        )
        # A DCP producer lowers its own pages: its DCP size fixes the scheduler
        # block (page_tokens * dcp) its block ids cover. Admission requires the
        # destination's DCP size to equal it.
        src_dcp_size = int(
            self.vllm_config.parallel_config.decode_context_parallel_size
        )
        dcp_source = _use_raiden_glm_admission() and src_dcp_size > 1
        for req_id, req_meta in metadata.reqs_to_send.items():
            uuid = int(req_meta.uuid)
            num_tokens = int(req_meta.num_tokens or 0)
            expiration_time = float(req_meta.expiration_time)
            if num_tokens <= 0:
                raise ValueError("Stage-3 producer send metadata requires num_tokens")
            if expiration_time <= 0:
                raise ValueError(
                    "Stage-3 producer send metadata requires a positive expiration_time"
                )
            scheduler_ids = tuple(
                int(block_id) for block_id in req_meta.local_block_ids
            )
            transfer_tags = ("fa",) if self._stage3_kimi else list(tag_geometry)
            if dcp_fold:
                one_lane = bool(_glm_dcp_fold_probe_lanes(self.vllm_config, True))
                pool_spans = [
                    lower_glm_dcp_fold_spans(
                        tag=tag,
                        num_tokens=num_tokens,
                        page_tokens=page_tokens,
                        src_dcp_size=src_dcp_size,
                        dst_dcp_size=dst_dcp_size,
                        src_rank=transfer_rank % src_dcp_size,
                        live_bytes_per_block=tag_geometry[tag][0],
                        block_ids=list(scheduler_ids),
                        dst_shards=_raiden_dst_shards(),
                        one_lane=one_lane,
                        lane_wire=_raiden_glm_dcp_fold_lane_wire(),
                    )
                    for tag in transfer_tags
                ]
                self._stage3_fold_check_source(req_id, num_tokens, scheduler_ids)
            elif dcp_identity or dcp_source:
                # The identity producer may run TP > DCP: TP rank k holds DCP
                # shard k % dcp and ships to destination rank k. A plain DCP
                # producer runs TP == DCP.
                id_dcp_size = dst_dcp_size if dcp_identity else src_dcp_size
                pool_spans = [
                    lower_glm_dcp_identity_spans(
                        tag=tag,
                        num_tokens=num_tokens,
                        page_tokens=page_tokens,
                        dcp_size=id_dcp_size,
                        dcp_rank=transfer_rank % id_dcp_size,
                        dst_unit=transfer_rank,
                        live_bytes_per_block=tag_geometry[tag][0],
                        block_ids=scheduler_ids,
                    )
                    for tag in transfer_tags
                ]
            elif dst_dcp_size > 1:
                pool_spans = [
                    lower_glm_dcp_row_spans(
                        tag=tag,
                        num_tokens=num_tokens,
                        page_tokens=page_tokens,
                        live_bytes_per_block=tag_geometry[tag][0],
                        row_bytes=tag_geometry[tag][1],
                        block_ids=scheduler_ids,
                        dst_dcp_size=dst_dcp_size,
                        interleave_tokens=dst_interleave_tokens,
                    )
                    for tag in transfer_tags
                ]
            else:
                pool_spans = [
                    lower_glm_row_spans(
                        tag=tag,
                        num_tokens=num_tokens,
                        transfer_rank=lowering_rank,
                        parallelism=lowering_parallelism,
                        page_tokens=page_tokens,
                        live_bytes_per_block=tag_geometry[tag][0],
                        row_bytes=tag_geometry[tag][1],
                        block_ids=scheduler_ids,
                    )
                    for tag in transfer_tags
                ]
            if self._stage3_kimi:
                pool_spans.extend(
                    self._stage3_state_pool_spans(
                        req_meta.mamba_state_block_ids,
                        transfer_rank,
                        parallelism,
                    )
                )
            # Every tag stripes identically, so one tag's span count is this
            # rank's page count. A pipeline stage feeding DCP owns every page.
            owned_pages = (
                len(scheduler_ids) if dst_dcp_size > 1 else len(pool_spans[0].spans)
            )
            has_work = any(registration.spans for registration in pool_spans)
            if not has_work:
                # Ranks owning no page publish a fully empty registration
                # (only empty block_ids may complete before the claim) and
                # self-complete below, or at the finish for a send
                # registered ahead of it.
                pool_spans = []
                registered_ids: tuple[int, ...] = ()
            else:
                registered_ids = scheduler_ids
            registered_ahead = req_meta.registered_ahead is True
            terminal = self._stage3_terminal_sends.get(req_id)
            if terminal is not None:
                if (
                    terminal.uuid != uuid
                    or terminal.local_block_ids != registered_ids
                    or terminal.num_tokens != num_tokens
                ):
                    raise ValueError(
                        "Conflicting replay after terminal Stage-3 producer "
                        f"registration for req_id={req_id}"
                    )
                continue
            existing = self._stage3_registered_sends.get(req_id)
            if existing is not None:
                if (
                    existing.uuid != uuid
                    or existing.local_block_ids != registered_ids
                    or existing.num_tokens != num_tokens
                ):
                    raise ValueError(
                        "Conflicting duplicate Stage-3 producer registration "
                        f"for req_id={req_id}"
                    )
                continue
            if (
                dcp_identity
                and has_work
                and not registered_ahead
                and self._glm_copy_check is not None
            ):
                # A finish-time registration follows the step's KV writes and
                # the finish-time sync in process_send_load, so these reads
                # see them. A send registered ahead is digested at its finish
                # instead (_arm_stage3_ahead_registrations).
                self._glm_copy_check.record(
                    "src",
                    req_id,
                    num_tokens,
                    list(range(len(scheduler_ids))),
                    scheduler_ids,
                )
            try:
                with TraceAnnotation(
                    "KV_Cache_Prefill_Register_Blocks",
                    uuid=uuid,
                    request_id=str(req_id),
                    num_tokens=num_tokens,
                    num_blocks=len(registered_ids),
                ):
                    facade.register_request_blocks(
                        req_id=req_id,
                        uuid=uuid,
                        unit=self._raiden_work_unit,
                        block_ids=list(registered_ids),
                        pool_spans=pool_spans,
                    )
            except (RuntimeError, ValueError) as exc:
                if _STAGE3_REGISTRATION_CANCELLED_ERROR not in str(exc):
                    raise
                tombstone_deadline = time.time() + float(
                    dist_utils.get_p2p_wait_pull_timeout()
                )
                self._stage3_terminal_sends[req_id] = _Stage3RegisteredSend(
                    uuid=uuid,
                    local_block_ids=registered_ids,
                    num_tokens=num_tokens,
                    expiration_time=tombstone_deadline,
                )
                self._done_sending.add(req_id)
                logger.warning(
                    "TPURaidenConnectorWorker rank%d --> Stage-3 row-span "
                    "registration was already cancelled req_id=%s uuid=%d",
                    self.tp_rank,
                    req_id,
                    uuid,
                )
                continue
            self._stage3_registered_sends[req_id] = _Stage3RegisteredSend(
                uuid=uuid,
                local_block_ids=registered_ids,
                num_tokens=num_tokens,
                expiration_time=(float("inf") if registered_ahead else expiration_time),
                finish_pending=registered_ahead,
                registered_ahead=registered_ahead,
                registered_at=time.time(),
            )
            if not has_work and not registered_ahead:
                # No pages owned: terminal immediately, no transfer. Ahead of
                # the finish this would report finished_sending for a request
                # whose uuid a preemption or shorter finish may still release
                # and publish again, so it waits for the finish.
                self._stage3_send_outcomes.setdefault(req_id, "done")
            event = {
                "event": "raiden_stage3_request_blocks_registered",
                "req_id": req_id,
                "uuid": uuid,
                "num_tokens": num_tokens,
                "transfer_rank": transfer_rank,
                "parallelism": parallelism,
                "page_tokens": page_tokens,
                "request_pages": len(scheduler_ids),
                "owned_pages": owned_pages,
                "declared_bytes": {reg.tag: reg.declared_bytes for reg in pool_spans},
                "registered_ahead": registered_ahead,
            }
            logger.info("%s", json.dumps(event, sort_keys=True))

    def _stage3_dsv4_group_blocks(
        self, req_meta: Any, num_tokens: int
    ) -> list[_Stage3Dsv4GroupPages]:
        """Each cache group's still-live pages, in plan order.

        The producer's byte spans, the block list the producer registers,
        and the consumer's destination pages must all name the same pages,
        and each reads this table separately. Trimming once here keeps them
        agreeing; trimming per pool is how a duplicate null block reached
        the controller. The trim does not have to be per-tag, since tags at
        one plan position share a block table and drop the same pages.
        """
        groups = self._stage3_dsv4_transfer_groups
        group_block_ids = req_meta.group_block_ids
        if not group_block_ids:
            raise RuntimeError(
                "DSv4 Stage-3 transfers require one block table per KV cache "
                "group; the scheduler supplied none"
            )
        if len(group_block_ids) != len(groups):
            raise RuntimeError(
                "DSv4 Stage-3 block tables do not match the admitted transfer "
                f"plan: tables={len(group_block_ids)}, "
                f"groups={len(groups)}"
            )
        trimmed: list[_Stage3Dsv4GroupPages] = []
        for group, ids in zip(groups, group_block_ids):
            pages = _stage3_trim_window_pages(
                ids,
                num_tokens=num_tokens,
                page_tokens=group.page_tokens,
                window_tokens=group.window_tokens,
                group_label=f"g{group.cache_group_index}",
            )
            dropped = len(ids) - len(pages)
            trimmed.append(
                _Stage3Dsv4GroupPages(
                    pages=pages,
                    num_tokens=int(num_tokens) - dropped * int(group.page_tokens),
                )
            )
        return trimmed

    def _register_stage3_request_blocks_dsv4(
        self, metadata: TPUConnectorMetadata
    ) -> None:
        """Registers this producer's span set, one registration per pool tag.

        Under DP attention this rank owns every page it prefilled, so the
        striping degenerates to `parallelism=1`. Unlike GLM, the tags no longer
        share a block table: each is lowered against its own group's pages.
        """
        from vllm_torchtpu.distributed.kv_transfer.raiden.byte_spans import (
            lower_dsv4_row_spans,
        )

        facade, _ = self._require_stage3_controller()
        if self._raiden_work_unit is None:
            raise RuntimeError("Stage-3 producer work unit is not registered")
        if not self._stage3_dsv4_plan:
            raise RuntimeError("DSv4 pool plan is missing; admission did not complete")
        parallelism = self._raiden_transfer_parallelism()
        transfer_rank = self._local_raiden_transfer_rank()

        now = time.time()
        for req_id in [
            req_id
            for req_id, registration in self._stage3_terminal_sends.items()
            if registration.expiration_time <= now
        ]:
            self._stage3_terminal_sends.pop(req_id, None)
            self._stage3_reported_sends.discard(req_id)
            self._stage3_prune_state_send_tracking(req_id)

        for req_id, req_meta in metadata.reqs_to_send.items():
            uuid = int(req_meta.uuid)
            num_tokens = int(req_meta.num_tokens or 0)
            expiration_time = float(req_meta.expiration_time)
            if num_tokens <= 0:
                raise ValueError("Stage-3 producer send metadata requires num_tokens")
            if expiration_time <= 0:
                raise ValueError(
                    "Stage-3 producer send metadata requires a positive expiration_time"
                )
            group_blocks = self._stage3_dsv4_group_blocks(req_meta, num_tokens)
            pool_spans = []
            for pool in self._stage3_dsv4_plan:
                group = group_blocks[pool.plan_position]
                pool_spans.append(
                    lower_dsv4_row_spans(
                        tag=pool.tag,
                        num_tokens=group.num_tokens,
                        transfer_rank=transfer_rank,
                        parallelism=parallelism,
                        page_tokens=pool.page_tokens,
                        live_bytes_per_block=pool.live_bytes_per_block,
                        row_bytes=pool.row_bytes,
                        block_ids=group.pages,
                    )
                )
            owned_spans = sum(len(reg.spans) for reg in pool_spans)
            # The controller keys D5 on one block list per request, so the
            # per-tag pages ride in the span registrations and this list is
            # the primary group's.
            registered_ids = tuple(group_blocks[0].pages) if owned_spans else ()
            if not owned_spans:
                pool_spans = []
            terminal = self._stage3_terminal_sends.get(req_id)
            if terminal is not None:
                if (
                    terminal.uuid != uuid
                    or terminal.local_block_ids != registered_ids
                    or terminal.num_tokens != num_tokens
                ):
                    raise ValueError(
                        "Conflicting replay after terminal Stage-3 producer "
                        f"registration for req_id={req_id}"
                    )
                continue
            existing = self._stage3_registered_sends.get(req_id)
            if existing is not None:
                if (
                    existing.uuid != uuid
                    or existing.local_block_ids != registered_ids
                    or existing.num_tokens != num_tokens
                ):
                    raise ValueError(
                        "Conflicting duplicate Stage-3 producer registration "
                        f"for req_id={req_id}"
                    )
                continue
            try:
                facade.register_request_blocks(
                    req_id=req_id,
                    uuid=uuid,
                    unit=self._raiden_work_unit,
                    block_ids=list(registered_ids),
                    pool_spans=pool_spans,
                )
            except (RuntimeError, ValueError) as exc:
                if _STAGE3_REGISTRATION_CANCELLED_ERROR not in str(exc):
                    raise
                tombstone_deadline = time.time() + float(
                    dist_utils.get_p2p_wait_pull_timeout()
                )
                self._stage3_terminal_sends[req_id] = _Stage3RegisteredSend(
                    uuid=uuid,
                    local_block_ids=registered_ids,
                    num_tokens=num_tokens,
                    expiration_time=tombstone_deadline,
                )
                self._done_sending.add(req_id)
                logger.warning(
                    "TPURaidenConnectorWorker rank%d --> Stage-3 DSv4 "
                    "registration was already cancelled req_id=%s uuid=%d",
                    self.tp_rank,
                    req_id,
                    uuid,
                )
                continue
            self._stage3_registered_sends[req_id] = _Stage3RegisteredSend(
                uuid=uuid,
                local_block_ids=registered_ids,
                num_tokens=num_tokens,
                expiration_time=expiration_time,
            )
            if not owned_spans:
                self._stage3_send_outcomes.setdefault(req_id, "done")
            logger.info(
                "%s",
                json.dumps(
                    {
                        "event": "raiden_stage3_dsv4_request_blocks_registered",
                        "req_id": req_id,
                        "uuid": uuid,
                        "num_tokens": num_tokens,
                        "transfer_rank": transfer_rank,
                        "parallelism": parallelism,
                        "group_pages": [len(group.pages) for group in group_blocks],
                        "declared_bytes": {
                            reg.tag: reg.declared_bytes for reg in pool_spans
                        },
                    },
                    sort_keys=True,
                ),
            )

    @staticmethod
    def _raiden_hbm_memory_type() -> Any:
        rpc = importlib.import_module("tpu_sync.rpc.raiden_controller")
        return rpc.RaidenMemoryType.HBM

    def _stage3_source_work_units(self, req_meta: LoadMeta) -> list[Any]:
        """Enumerates the producer units this destination pulls from: the
        complete rank set. A pipeline decode stage names them all too (the
        planner keeps the prefill stage registering its layers, which needs
        equal stage counts on both sides); the coordinator requires the
        source ranks to be contiguous from zero."""
        parallelism = int(req_meta.src_parallelism)
        expected = int(tpu_envs.TPU_RAIDEN_TRANSFER_PARALLELISM)
        if parallelism != expected:
            raise ValueError(
                "Stage-3 source parallelism does not match destination "
                f"configuration: source={parallelism}, destination={expected}"
            )
        ranks = range(parallelism)
        if _engine_is_pipeline(self.vllm_config):
            pp_size = _pipeline_parallel_size(self.vllm_config)
            if parallelism != pp_size:
                raise ValueError(
                    "A pipeline decode stage pulls from the prefill stage "
                    "with the same layers, so both engines need the same "
                    f"stage count: source={parallelism}, decode={pp_size}"
                )
        return [
            self._new_raiden_id(
                stage3_fa_raiden_id_fields(
                    job_name=req_meta.src_job_name,
                    engine_id=req_meta.src_engine_id,
                    dp_rank=req_meta.src_data_replica_idx,
                    transfer_rank=rank,
                    is_producer=True,
                )
            )
            for rank in ranks
        ]

    def _record_stage3_load_failure(self, req_id: str, block_ids: list[int]) -> None:
        self._load_block_ids.setdefault(req_id, list(block_ids))
        self._failed_recving.add(req_id)
        self._failed_block_ids.update(self._stage3_error_blocks(req_id, block_ids))
        self._stage3_terminal_loads.add(req_id)

    def _stage3_error_blocks(self, req_id: str, block_ids: Sequence[int]) -> list[int]:
        """The blocks a failed load reports invalid: a folded load's target
        list, whatever landing list the failing path holds (a failed lane's
        slot reaches every page of its groups), else ``block_ids``."""
        targets = self._stage3_fold_targets.get(req_id)
        return list(block_ids if targets is None else targets)

    def _stage3_fa_token_bytes(self, page_tokens: int) -> int:
        """Bytes per token of the admitted FA pools, measured from the
        manifest (live bytes per block over the page geometry)."""
        manifest = self._raiden_manifest
        if manifest is None or not hasattr(manifest, "geometry_by_tag"):
            raise RuntimeError(
                "Stage-3 byte-span lowering requires the admitted pool manifest"
            )
        geometry = manifest.geometry_by_tag().get("fa")
        if not geometry:
            raise RuntimeError("Stage-3 admitted manifest contains no FA pools")
        live_bytes = int(geometry["live_bytes_per_block"])
        if page_tokens <= 0 or live_bytes <= 0 or live_bytes % page_tokens:
            raise RuntimeError(
                "Stage-3 FA pool live bytes are not token-aligned: "
                f"live={live_bytes}, page_tokens={page_tokens}"
            )
        return live_bytes // page_tokens

    def _stage3_state_live_bytes(self, tag: str) -> int:
        """Return the admitted whole-slot byte size for an exact state tag."""
        manifest = self._raiden_manifest
        if manifest is None or not hasattr(manifest, "geometry_by_tag"):
            raise RuntimeError("GDN state reshard requires the admitted pool manifest")
        from vllm_torchtpu.distributed.kv_transfer.raiden.tags import class_tag

        geometry = manifest.geometry_by_tag().get(class_tag(tag))
        if not geometry:
            raise RuntimeError(
                f"GDN state tag {tag!r} is absent from the pool manifest"
            )
        live_bytes = int(geometry["live_bytes_per_block"])
        if live_bytes <= 0:
            raise RuntimeError(
                f"GDN state tag {tag!r} has invalid live bytes {live_bytes}"
            )
        return live_bytes

    def _stage3_state_regions(self, tag: str) -> tuple[Any, ...]:
        """Return one uniform admitted live-region map for a state tag."""
        manifest = self._raiden_manifest
        pools = tuple(getattr(manifest, "pools", ()) or ())
        matching = tuple(pool for pool in pools if str(getattr(pool, "tag", "")) == tag)
        if not matching:
            raise RuntimeError(
                f"GDN state tag {tag!r} is absent from the pool manifest"
            )

        def signature(pool: Any) -> tuple[tuple[Any, ...], ...]:
            return tuple(
                (
                    str(region.name),
                    int(region.offset_bytes),
                    int(region.stride_bytes),
                    int(region.unit_bytes),
                    int(region.num_units),
                    int(region.units_per_stride),
                )
                for region in pool.regions
            )

        expected = signature(matching[0])
        if any(signature(pool) != expected for pool in matching[1:]):
            raise RuntimeError(
                f"GDN state pools tagged {tag!r} disagree on live regions"
            )
        return tuple(matching[0].regions)

    def _stage3_fa_registration_tags(self) -> list[str]:
        """FA pool tags this rank declares spans for: the class tag, or one
        tag per FA layer under per-layer tags."""
        if not _use_per_layer_pool_tags():
            return ["fa"]
        manifest = self._raiden_manifest
        if manifest is None:
            raise RuntimeError(
                "Stage-3 registration requires the admitted pool manifest"
            )
        tags = [pool.tag for pool in manifest.pools_of_class("fa")]
        if not tags:
            raise RuntimeError("Stage-3 admitted manifest contains no FA pools")
        return tags

    def _stage3_state_registration_tags(self) -> list[tuple[str, int]]:
        """(exact state tag, mamba group ordinal) pairs this rank declares:
        one per state class and group, or one per state pool under
        per-layer tags. Class order first, then manifest order."""
        from vllm_torchtpu.distributed.kv_transfer.raiden.tags import split_layer_tag

        if not _use_per_layer_pool_tags():
            return [
                (f"{tag}.g{ordinal}", ordinal)
                for tag in _STAGE3_STATE_CLASS_TAGS
                for ordinal in range(self._stage3_state_group_count)
            ]
        manifest = self._raiden_manifest
        if manifest is None:
            raise RuntimeError(
                "Stage-3 registration requires the admitted pool manifest"
            )
        pairs = []
        for tag in _STAGE3_STATE_CLASS_TAGS:
            for pool in manifest.pools:
                class_value, layer = split_layer_tag(pool.tag)
                if layer is None or not class_value.startswith(f"{tag}.g"):
                    continue
                ordinal_text = class_value[len(tag) + 2 :]
                if not ordinal_text.isdigit():
                    raise RuntimeError(
                        f"GDN state tag {pool.tag!r} carries no mamba group ordinal"
                    )
                pairs.append((pool.tag, int(ordinal_text)))
        return pairs

    def _stage3_state_pool_spans(
        self, mamba_state_block_ids, transfer_rank: int, parallelism: int
    ) -> list:
        """Producer: the GDN state classes' span registrations.

        PCP GDN execution exchanges token shards for head shards.  Every PCP
        rank therefore owns a distinct q/k/v and SSM head slice.  Each rank
        declares its slice in compact-live byte space, and the controller
        combines the complete rank set into the full non-PCP destination
        state. T3.1: the registrations ride the base request's single
        register_request_blocks call (same req_id/uuid as FA) instead of
        derived sibling registrations.
        """
        if not self._stage3_state_group_count:
            return []
        if not mamba_state_block_ids:
            raise RuntimeError(
                "GDN state registration requires the producer's per-group "
                "mamba state block ids"
            )
        if len(mamba_state_block_ids) != self._stage3_state_group_count:
            raise RuntimeError(
                "GDN state registration group count disagrees with the "
                f"manifest: blocks={len(mamba_state_block_ids)}, "
                f"groups={self._stage3_state_group_count}"
            )
        from vllm_torchtpu.distributed.kv_transfer.raiden.byte_spans import (
            lower_kda_state_shard_spans,
        )
        from vllm_torchtpu.distributed.kv_transfer.raiden.layout_fingerprint import (
            EXPECTED_FA_TILES,
            expected_fa_minor_to_major,
        )
        from vllm_torchtpu.distributed.kv_transfer.raiden.pool_manifest import (
            BINDING_ALIASED_RAW,
        )
        from vllm_torchtpu.distributed.kv_transfer.raiden.seq_on_lane import (
            SOL_LAYOUT_TOKEN,
            lower_gdn_state_shard_spans_sol,
            registration_source_bytes,
            sol_fa_geometry_from_manifest,
        )

        assert self._raiden_manifest is not None
        aliased_raw = self._raiden_manifest.binding == BINDING_ALIASED_RAW
        if aliased_raw and not self._stage3_kimi:
            # Raw transfers move physical bytes; admit only the fingerprinted
            # tiled layout.  The conv layout is enforced downstream: the
            # span lowering requires whole-token conv segments, and the
            # layout version rides the compared fingerprint payload.
            payload = self._raiden_layout_fingerprint_payload
            if not payload:
                raise RuntimeError(
                    "aliased raw GDN lowering requires an admitted physical "
                    "layout fingerprint"
                )
            measured_minor_to_major = tuple(
                int(value) for value in payload.get("minor_to_major", ())
            )
            measured_tiles = tuple(
                tuple(int(value) for value in tile) for tile in payload.get("tiles", ())
            )
            measured_element_bits = int(payload.get("element_size_in_bits", 0))
            if (
                measured_minor_to_major
                != expected_fa_minor_to_major(payload.get("kv_layout"))
                or measured_tiles != EXPECTED_FA_TILES
                or measured_element_bits != 8
            ):
                raise RuntimeError(
                    "aliased raw GDN lowering is unsupported for the "
                    "admitted physical layout"
                )

        physical_granule = 1024
        if _raiden_seq_on_lane_layout() and not self._stage3_kimi:
            if aliased_raw and payload.get("fa_kv_layout") != SOL_LAYOUT_TOKEN:
                raise RuntimeError("HND GDN spans require an HND layout fingerprint")
            geometry = sol_fa_geometry_from_manifest(self._raiden_manifest)
            physical_granule = geometry.packing * geometry.page_tokens

        registrations = []
        for exact_tag, ordinal in self._stage3_state_registration_tags():
            block_id = mamba_state_block_ids[ordinal]
            if aliased_raw and not self._stage3_kimi:
                matching_pools = tuple(
                    pool
                    for pool in self._raiden_manifest.pools
                    if str(getattr(pool, "tag", "")) == exact_tag
                )
                if any(
                    int(pool.base_offset_bytes) % physical_granule
                    or int(pool.block_stride_bytes) % physical_granule
                    for pool in matching_pools
                ):
                    raise RuntimeError(
                        "aliased raw GDN pool base and block stride must "
                        f"be physical-token aligned ({exact_tag})"
                    )
            admitted_live_bytes = self._stage3_state_live_bytes(exact_tag)
            if self._stage3_kimi:
                dst_shards = tpu_envs.TPU_RAIDEN_DST_SHARDS
                assert dst_shards is not None
                registration = lower_kda_state_shard_spans(
                    tag=exact_tag,
                    block_id=int(block_id),
                    transfer_rank=transfer_rank,
                    parallelism=parallelism,
                    dst_shards=dst_shards,
                    regions=self._stage3_state_regions(exact_tag),
                )
            else:
                registration = lower_gdn_state_shard_spans_sol(
                    tag=exact_tag,
                    block_id=int(block_id),
                    transfer_rank=transfer_rank,
                    parallelism=parallelism,
                    regions=self._stage3_state_regions(exact_tag),
                    dst_shards=_raiden_dst_shards(),
                    producer_tp_size=self.tp_size,
                    producer_tp_rank=self.tp_rank,
                    physical_granule_bytes=physical_granule,
                    num_key_heads=self._model_config_int("linear_num_key_heads", 0),
                    num_value_heads=self._model_config_int("linear_num_value_heads", 0),
                )
            # Every admitted source byte is read; fan-out reads some of them
            # for several destinations.
            lowered_bytes = registration_source_bytes(registration)
            if lowered_bytes != admitted_live_bytes:
                raise RuntimeError(
                    "GDN state byte lowering disagrees with the admitted "
                    f"manifest for {exact_tag}: lowered="
                    f"{lowered_bytes}, admitted={admitted_live_bytes}"
                )
            registrations.append(registration)
        return registrations

    def _stage3_prune_state_send_tracking(self, base_req_id: str) -> None:
        """Drops producer terminal tracking with the base tombstone."""
        self._stage3_send_outcomes.pop(base_req_id, None)

    def _stage3_record_producer_send_terminals(
        self, done_sending, failed_sending
    ) -> None:
        """Records native terminals (T3.1: one uuid, base req ids only)."""
        for req_id, failed in [(str(req_id), False) for req_id in done_sending] + [
            (str(req_id), True) for req_id in failed_sending
        ]:
            if req_id in self._stage3_registered_sends:
                if failed:
                    self._stage3_send_outcomes[req_id] = "failed"
                else:
                    self._stage3_send_outcomes.setdefault(req_id, "done")
                continue
            # Replayed native terminals after the base moved to its tombstone
            # are harmless and must not become duplicate scheduler reports.
            if (
                req_id not in self._stage3_terminal_sends
                and req_id not in self._stage3_reported_sends
            ):
                logger.warning(
                    "Ignoring unmapped Stage-3 producer terminal req_id=%s", req_id
                )

    def _stage3_ready_producer_send_terminals(
        self,
    ) -> tuple[set[str], set[str], set[str]]:
        """Returns terminal base requests (T3.1: no sibling aggregation)."""
        outcomes, self._stage3_send_outcomes = self._stage3_send_outcomes, {}
        if self._pd_send_results is not None:
            result_by_native_outcome = {
                "done": RaidenSendOutcome.SUCCESS,
                "failed": RaidenSendOutcome.SEND_FAILURE,
                "cancelled": RaidenSendOutcome.UNCLAIMED_TIMEOUT,
            }
            self._pd_send_results.outcomes.update(
                {
                    req_id: result_by_native_outcome[outcome]
                    for req_id, outcome in outcomes.items()
                    if req_id not in self._stage3_reported_sends
                }
            )
        done = {r for r, outcome in outcomes.items() if outcome == "done"}
        failed = {r for r, outcome in outcomes.items() if outcome == "failed"}
        cancelled = {r for r, outcome in outcomes.items() if outcome == "cancelled"}
        return done, failed, cancelled

    def _probe_stage3_registrations(self, facade: Any, now: float) -> None:
        """Observes consumer-side cancellations of this rank's unclaimed
        request-block registrations.

        cancel_request_blocks_if_unclaimed retires only the source store's
        registry row and no native transfer terminal follows, so without this
        probe the registration (and vLLM's delayed block free that waits on
        every rank's send terminal) would sit until p2p_wait_pull_timeout.
        Registrations older than the probe interval and still without a
        terminal are batch-queried at most once per interval; a cancelled
        (or vanished) row is recorded as a cancelled terminal, exactly what
        the TTL sweep records for its own cancellation."""
        probe_s = dist_utils.get_stage3_status_probe_s()
        probe = getattr(facade, "get_request_block_status", None)
        if probe_s <= 0 or probe is None:
            return
        for req_id in list(self._stage3_status_probe_next):
            if req_id not in self._stage3_registered_sends:
                del self._stage3_status_probe_next[req_id]
        due: list[str] = []
        for req_id in self._stage3_registered_sends:
            if (
                req_id in self._stage3_terminal_cleanup
                or req_id in self._stage3_send_outcomes
                or self._stage3_registered_sends[req_id].finish_pending
            ):
                continue
            next_probe = self._stage3_status_probe_next.get(req_id)
            if next_probe is None:
                # Grace period: a healthy registration is claimed and
                # completes natively well within one interval.
                self._stage3_status_probe_next[req_id] = now + probe_s
            elif next_probe <= now:
                due.append(req_id)
        if not due:
            return
        for req_id in due:
            self._stage3_status_probe_next[req_id] = now + probe_s
        keys = [
            (req_id, int(self._stage3_registered_sends[req_id].uuid)) for req_id in due
        ]
        try:
            statuses = [int(status) for status in probe(keys)]
        except Exception as exc:  # pylint: disable=broad-except
            logger.warning(
                "Stage-3 registry status probe failed for %d registrations; "
                "p2p_wait_pull_timeout remains the backstop: %s",
                len(keys),
                exc,
            )
            return
        if len(statuses) != len(keys):
            raise RuntimeError(
                "Stage-3 registry status probe returned "
                f"{len(statuses)} statuses for {len(keys)} keys"
            )
        for req_id, status in zip(due, statuses):
            if status not in (
                _STAGE3_REGISTRY_STATUS_CANCELLED,
                _STAGE3_REGISTRY_STATUS_UNKNOWN,
            ):
                continue
            self._stage3_send_outcomes[req_id] = "cancelled"
            logger.info(
                "%s",
                json.dumps(
                    {
                        "event": "raiden_stage3_registration_cancelled",
                        "req_id": req_id,
                        "uuid": int(self._stage3_registered_sends[req_id].uuid),
                        "registry_status": status,
                        "transfer_rank": self._local_raiden_transfer_rank(),
                    },
                    sort_keys=True,
                ),
            )

    def take_pd_send_results(self) -> RaidenSendResults | None:
        results = self._pd_send_results
        if results is None or not results.outcomes:
            return None
        self._pd_send_results = RaidenSendResults()
        return results

    @staticmethod
    def _start_stage3_transfer_with_d5_retry(facade: Any, **kwargs: Any) -> bool:
        """Bridges the one-step P scheduler-to-worker registration window.

        vLLM returns producer transfer parameters from update_from_output(),
        while the D5 block registrations reach producer workers no later than
        the next scheduler step (a producer that registers ahead does so in
        the prompt-completing step). The source controller fails before receiver
        arming when those registrations are incomplete, so retry only that
        precise, side-effect-free error for a short bounded interval.
        """
        configured_timeout = float(dist_utils.get_p2p_wait_pull_timeout())
        deadline = time.time() + min(
            max(configured_timeout, 0.0), _STAGE3_D5_REGISTRATION_WAIT_S
        )
        attempts = 0
        while True:
            attempts += 1
            try:
                return facade.start_transfer(**kwargs)
            except RuntimeError as exc:
                if (
                    "Missing producer block registration" not in str(exc)
                    or time.time() >= deadline
                ):
                    raise
                if attempts == 1:
                    logger.info(
                        "Stage-3 waiting for producer D5 registrations "
                        "req_id=%s uuid=%s",
                        kwargs.get("req_id"),
                        kwargs.get("uuid"),
                    )
                time.sleep(0.01)

    def _bind_stage3_request_ids(
        self, destination_req_id: str, source_req_id: str
    ) -> None:
        """Binds the native/controller identity to the local scheduler ID."""
        existing_source = self._stage3_source_req_ids.get(destination_req_id)
        if existing_source is not None and existing_source != source_req_id:
            raise ValueError(
                "Conflicting Stage-3 source request ID for destination "
                f"request {destination_req_id!r}: existing="
                f"{existing_source!r}, new={source_req_id!r}"
            )
        existing_destination = self._stage3_destination_req_ids.get(source_req_id)
        if (
            existing_destination is not None
            and existing_destination != destination_req_id
        ):
            raise ValueError(
                "Stage-3 source request ID is already bound to a different "
                f"destination request: source={source_req_id!r}, existing="
                f"{existing_destination!r}, new={destination_req_id!r}"
            )
        self._stage3_source_req_ids[destination_req_id] = source_req_id
        self._stage3_destination_req_ids[source_req_id] = destination_req_id

    def _stage3_source_request_id(self, destination_req_id: str) -> str:
        source_req_id = self._stage3_source_req_ids.get(destination_req_id)
        if source_req_id is None:
            raise RuntimeError(
                "Stage-3 destination request has no source identity binding: "
                f"destination={destination_req_id!r}"
            )
        return source_req_id

    def _stage3_destination_request_id(self, source_req_id: str) -> str | None:
        # Native completion IDs are controller plan IDs. Never treat an
        # unknown ID as a decode-local ID: it may be a stale terminal record
        # that happens to collide with an active destination request.
        return self._stage3_destination_req_ids.get(source_req_id)

    def _stage3_release_producer_registration(
        self,
        destination_req_id: str,
        req_meta: LoadMeta,
        synchronous: bool = False,
    ) -> None:
        """Full local hit: cancel the producer's unclaimed request-block
        registration.

        cancel_request_blocks_if_unclaimed is claim-safe — a concurrently
        claimed (in-flight) registration refuses cancellation — and the TTL
        remains the backstop, so this is best-effort fire-and-forget and
        rides the submit workers instead of the model-runner thread."""
        address = str(req_meta.src_controller_address).strip()
        facade = self._stage3_source_facades.get(address)
        if facade is None:
            try:
                facade = self._new_raiden_controller_facade(address)
            except Exception as exc:  # pylint: disable=broad-except
                logger.warning(
                    "Release-only cancellation skipped req_id=%s: cannot "
                    "reach source controller %r: %s",
                    req_meta.source_req_id,
                    address,
                    exc,
                )
                if req_meta.report_completion:
                    self._done_recving.add(destination_req_id)
                return
            self._stage3_source_facades[address] = facade
        source_req_id = req_meta.source_req_id
        uuid = int(req_meta.uuid)

        def _release() -> None:
            if self._stage3_source_unreachable(address):
                return
            cancelled = False
            try:
                cancelled = bool(
                    facade.cancel_request_blocks_if_unclaimed(
                        req_id=source_req_id, uuid=uuid
                    )
                )
            except Exception as exc:  # pylint: disable=broad-except
                logger.warning(
                    "Release-only cancellation failed req_id=%s "
                    "uuid=%d: %s (p2p_wait_pull_timeout remains the backstop)",
                    source_req_id,
                    uuid,
                    exc,
                )
                if self._stage3_source_down(address, exc):
                    self._mark_stage3_source_unreachable(address)
            logger.info(
                "%s",
                json.dumps(
                    {
                        "event": "raiden_stage3_release_only",
                        "req_id": source_req_id,
                        "destination_req_id": destination_req_id,
                        "uuid": uuid,
                        "cancelled": cancelled,
                    },
                    sort_keys=True,
                ),
            )

        if req_meta.report_completion:
            self._done_recving.add(destination_req_id)
        if synchronous:
            _release()
            return
        self._stage3_submit_queue.put(_release)
        self._ensure_stage3_submit_workers()

    def submit_held_stage3_loads(self, held: TPUConnectorMetadata) -> None:
        """Submits the load entries process_send_load held back.

        Every TP rank calls it at the same point of the same step with the
        same entries, before get_finished tests _stage3_tp_submits, so the
        per-load readiness votes pair up and the set is identical on every
        rank at that test.
        """
        self._submit_stage3_loads(held, self._ensure_raiden_transfer_engine())

    def _submit_stage3_loads(
        self,
        metadata: TPUConnectorMetadata,
        engine: "KVCacheManager",
        synchronous: bool = False,
    ) -> None:
        """Starts exactly one source-controller transfer per request.

        Each request's scheduler-visible tables are staged here, on the
        model-runner thread; the coordination RPC itself then runs on a
        background submit worker (or inline when ``synchronous``) and its
        outcome is applied when the poll drains the mailbox.
        """
        del engine  # Completion is observed through the manager in poll_stats.
        _, dst_controller_address = self._require_stage3_controller()
        if self._raiden_work_unit is None:
            raise RuntimeError("Stage-3 destination work unit is not registered")
        tp_group = None
        if self._stage3_sharded_consumer():
            tp_group = get_tp_group() if self._stage3_kimi else self._stage3_tp_group()

        for destination_req_id, req_meta in metadata.reqs_to_load.items():
            if req_meta.release_only:
                if tp_group is None or self.tp_rank == 0:
                    self._stage3_release_producer_registration(
                        destination_req_id, req_meta, synchronous=synchronous
                    )
                elif req_meta.report_completion:
                    self._done_recving.add(destination_req_id)
                continue
            if req_meta.fail_only:
                # Every rank records the failure (the scheduler aggregates
                # one receive terminal per rank); one rank releases.
                local_blocks = list(req_meta.local_block_ids)
                self._load_block_ids[destination_req_id] = local_blocks
                self._record_stage3_load_failure(destination_req_id, local_blocks)
                if tp_group is None or self.tp_rank == 0:
                    self._stage3_release_producer_registration(
                        destination_req_id, req_meta, synchronous=synchronous
                    )
                continue
            uuid = int(req_meta.uuid)
            num_tokens = int(req_meta.num_tokens)
            source_req_id = req_meta.source_req_id
            if (
                req_meta.fold_groups is not None
                and destination_req_id not in self._stage3_submitted_loads
            ):
                # Owed whatever the receive does, a rejection below included,
                # so the plan and the target list a failure reports are
                # recorded with it, before the bind.
                self._stage3_fold_ready_owed[destination_req_id] = (
                    _glm_dcp_fold_ready_key(uuid, destination_req_id)
                )
                self._stage3_fold_targets[destination_req_id] = tuple(
                    req_meta.fold_target_block_ids
                )
                self._stage3_fold_plans[destination_req_id] = _Stage3FoldPlan(
                    groups=tuple(req_meta.fold_groups),
                    targets=tuple(req_meta.fold_target_block_ids),
                    check=bool(req_meta.fold_check),
                    source_req_id=str(source_req_id),
                    num_tokens=num_tokens,
                    first_group=int(req_meta.skip_tokens)
                    // (self._stage3_fold_group_tokens()),
                )
            try:
                self._bind_stage3_request_ids(destination_req_id, source_req_id)
            except ValueError as exc:
                logger.error(
                    "Stage-3 load for destination_req_id=%s rejected: %s",
                    destination_req_id,
                    exc,
                )
                local_blocks = list(req_meta.local_block_ids)
                self._load_block_ids[destination_req_id] = local_blocks
                self._record_stage3_load_failure(destination_req_id, local_blocks)
                continue
            existing_uuid = self._stage3_submitted_loads.get(destination_req_id)
            if existing_uuid is not None:
                if (
                    existing_uuid != uuid
                    or self._stage3_submitted_load_tokens.get(destination_req_id)
                    != num_tokens
                ):
                    raise ValueError(
                        "Conflicting duplicate Stage-3 load submission for "
                        f"req_id={destination_req_id}"
                    )
                continue
            self._stage3_submitted_loads[destination_req_id] = uuid
            self._stage3_submitted_load_tokens[destination_req_id] = num_tokens
            self._stage3_submitted_load_metas[destination_req_id] = req_meta
            self._stage3_load_start_times[destination_req_id] = time.perf_counter()
            self._stage3_load_start_polls[destination_req_id] = self._stage3_polls
            local_blocks = list(req_meta.local_block_ids)
            self._load_block_ids[destination_req_id] = local_blocks
            self._stage3_load_pages[destination_req_id] = len(local_blocks)
            if req_meta.fold_groups is not None:
                # Raiden lands into local_blocks (targets and scratch); a
                # failure reports the targets only.
                self._load_block_ids[destination_req_id] = list(
                    req_meta.fold_target_block_ids
                )
                # Under the lane wire the landing list is one block a group,
                # the same id on every rank; each rank's copy takes its own
                # producer rank's page.
                assert not _raiden_glm_dcp_fold_lane_wire() or local_blocks == [
                    land[0] for land, _ in req_meta.fold_groups
                ], (destination_req_id, local_blocks)
            if (
                synchronous
                and self._stage3_sharded_consumer()
                and not self._stage3_kimi
            ):
                # P3 (tpu-sync #744 + per-span routing): ONE coordination per
                # request names every TP worker of this engine as a destination
                # unit. The tp_rank-0 worker submits; the outcome is broadcast so
                # every worker keeps identical bookkeeping for the terminal it
                # will observe on its own native manager.
                # GLM (TP ranks are independent transfer units) and TP1 keep
                # the historical per-worker submit with the worker's own unit.
                outcome = None
                if self.tp_rank == 0 or tp_group is None:
                    outcome = self._submit_stage3_load_as_leader(
                        req_meta=req_meta,
                        source_req_id=source_req_id,
                        destination_req_id=destination_req_id,
                        uuid=uuid,
                        num_tokens=num_tokens,
                        local_blocks=local_blocks,
                        dst_controller_address=dst_controller_address,
                        dst_units=self._raiden_destination_work_units(),
                    )
                if tp_group is not None:
                    outcome = tp_group.broadcast_object(outcome, src=0)
                assert outcome is not None
                status, submit_ms, error_text, skip_tokens, fa_skip_bytes = outcome
                if status in ("failed", "released"):
                    # FA D5 lookup and local validation fail before receiver
                    # arming, and a released transfer left no receiver, so no
                    # late H2D is possible.
                    self._record_stage3_load_failure(destination_req_id, local_blocks)
                    logger.error(
                        "Stage-3 controller transfer failed %s req_id=%s "
                        "destination_req_id=%s uuid=%d: %s",
                        "before receiver arming"
                        if status == "failed"
                        else "with no receiver left",
                        source_req_id,
                        destination_req_id,
                        uuid,
                        error_text,
                    )
                    continue
                if status == "uncertain":
                    # Generic RPC rejection can occur after receiver arming.
                    # Keep the request blocked and accept native terminal
                    # records; only surface recompute after manager failure or
                    # a full post-RPC manager timeout.
                    self._stage3_controller_accepted.add(destination_req_id)
                    deadline = time.time() + float(
                        dist_utils.get_p2p_wait_pull_timeout()
                    )
                    self._stage3_pending_controller_failures[destination_req_id] = (
                        deadline
                    )
                    logger.error(
                        "Stage-3 controller transfer outcome uncertain; "
                        "waiting for native terminal state req_id=%s "
                        "destination_req_id=%s uuid=%d: %s",
                        source_req_id,
                        destination_req_id,
                        uuid,
                        error_text,
                    )
                    continue
                self._stage3_controller_accepted.add(destination_req_id)
                logger.info(
                    "%s",
                    json.dumps(
                        {
                            "event": "raiden_stage3_transfer_submitted",
                            "req_id": source_req_id,
                            "destination_req_id": destination_req_id,
                            "uuid": uuid,
                            "num_tokens": num_tokens,
                            "skip_tokens": skip_tokens,
                            "fa_skip_bytes": fa_skip_bytes,
                            "recv_armed_before_push": True,
                            "state_group_count": self._stage3_state_group_count,
                            "destination_pages": len(local_blocks),
                            "destination_units": int(self.tp_size),
                            "controller_submit_ms": submit_ms,
                        },
                        sort_keys=True,
                    ),
                )
                logger.info(
                    "Raiden Stage 3 reshard: req_id=%s "
                    "destination_req_id=%s "
                    "recv_armed_before_push=1 state_groups=%d",
                    source_req_id,
                    destination_req_id,
                    self._stage3_state_group_count,
                )
                logger.debug(
                    "TPURaidenConnectorWorker rank%d --> submitted Stage-3 load "
                    "req_id=%s destination_req_id=%s uuid=%d "
                    "destination_units=%d destination_pages=%d num_tokens=%d",
                    self.tp_rank,
                    source_req_id,
                    destination_req_id,
                    uuid,
                    int(self.tp_size),
                    len(local_blocks),
                    int(req_meta.num_tokens),
                )

                continue
            now = time.time()
            defer_wait_s = (
                dist_utils.get_stage3_registration_wait_s()
                if not synchronous and dist_utils.get_stage3_deferred_submit_enabled()
                else None
            )
            pending = _Stage3PendingSubmit(
                req_meta=req_meta,
                source_req_id=source_req_id,
                destination_req_id=destination_req_id,
                uuid=uuid,
                num_tokens=num_tokens,
                local_blocks=local_blocks,
                dst_controller_address=dst_controller_address,
                dst_units=(
                    self._raiden_destination_work_units()
                    if tp_group is not None
                    else [self._raiden_work_unit]
                ),
                defer_deadline=(None if defer_wait_s is None else now + defer_wait_s),
                first_attempt_s=now,
            )
            if tp_group is not None:
                pending.task = self._stage_stage3_submit_task(pending, synchronous)
                ready: list[bool | None] = [None] * int(tp_group.world_size)
                torch.distributed.all_gather_object(
                    ready, pending.task is not None, group=tp_group.cpu_group
                )
                if not all(ready):
                    self._record_stage3_load_failure(destination_req_id, local_blocks)
                    continue
            with TraceAnnotation(
                "KV_Cache_Decode_Submit_Load",
                uuid=uuid,
                request_id=str(destination_req_id),
                source_req_id=str(source_req_id),
                num_tokens=num_tokens,
                num_blocks=len(local_blocks),
            ):
                self._dispatch_stage3_load_submit(pending, synchronous)

        if tp_group is not None and synchronous:
            self._drain_stage3_submit_outcomes()

    def _stage3_fa_skip_bytes(self, skip_tokens: int) -> int:
        """Use the same destination byte space for inline and queued submits."""
        if _raiden_seq_on_lane_layout():
            from vllm_torchtpu.distributed.kv_transfer.raiden.seq_on_lane import (  # noqa: E501
                sol_fa_geometry_from_manifest,
                sol_fa_skip_bytes,
            )

            dcp_size = int(
                self.vllm_config.parallel_config.decode_context_parallel_size
            )
            if skip_tokens % (int(self.vllm_config.cache_config.block_size) * dcp_size):
                raise ValueError("DCP prefix must cover whole scheduler blocks")
            assert self._raiden_manifest is not None
            return sol_fa_skip_bytes(
                skip_tokens // dcp_size,
                geometry=sol_fa_geometry_from_manifest(self._raiden_manifest),
                # This manifest already describes local TP heads.
                dst_shards=1,
            )
        else:
            token_bytes = self._stage3_fa_token_bytes(
                int(self.vllm_config.cache_config.block_size)
            )
            return skip_tokens * token_bytes

    def _stage3_cache_skip_bytes(
        self, cache_tags: list[str], skip_tokens: int
    ) -> tuple[list[int], int]:
        """Per-tag dst_skip_bytes of a prefix-aware suffix pull over the KV
        cache tags, and the skip to log.

        Every GLM lowering (replicated rows, DCP rows, DCP identity) puts a
        request's destination page p at p * live_bytes_per_block of its tag's
        global destination byte space, and one destination page holds one
        scheduler block (block_size * dcp tokens). A GLM clip is then the
        cached page count times each tag's own page bytes, which differ per
        tag; the logged skip is their sum, the bytes each destination rank
        does not pull. FA tags share one token-byte clip.
        """
        if not _use_raiden_glm_admission():
            fa_skip_bytes = self._stage3_fa_skip_bytes(skip_tokens)
            return [fa_skip_bytes] * len(cache_tags), fa_skip_bytes
        dcp_size = max(
            int(self.vllm_config.parallel_config.decode_context_parallel_size), 1
        )
        page_tokens = int(self.vllm_config.cache_config.block_size) * dcp_size
        if skip_tokens % page_tokens:
            raise ValueError(
                "GLM prefix must cover whole scheduler blocks: "
                f"skip_tokens={skip_tokens}, page_tokens={page_tokens}"
            )
        prefix_pages = skip_tokens // page_tokens
        if _raiden_glm_dcp_fold_lane_wire():
            # A fold load skips whole groups of fold landing ordinals; under
            # the lane wire each unit's space holds one page a group.
            fold = _raiden_glm_dcp_fold()
            if prefix_pages % fold:
                raise ValueError(
                    "a GLM DCP fold load skips whole groups: "
                    f"skip_tokens={skip_tokens}, page_tokens={page_tokens}, "
                    f"fold={fold}"
                )
            prefix_pages //= fold
        tag_skips = [
            prefix_pages * self._stage3_row_geometry[tag][0] for tag in cache_tags
        ]
        return tag_skips, sum(tag_skips)

    def _stage3_load_wire_args(
        self, req_meta: Any, local_blocks: list, num_tokens: int
    ) -> tuple[list[str], list[int], list[int], dict[str, Any], int, int]:
        """Builds the destination side of one coordination call.

        Returns ``(transfer_tags, dst_blocks, dst_counts, clip_kwargs,
        skip_tokens, fa_skip_bytes)``: the tags in H2D order, the destination
        pages each tag replays over, the per-tag page counts, and the per-tag
        clip kwargs (``dst_skip_bytes`` for a prefix hit, ``dst_window_blocks``
        for a bounded-staging window), with the prefix skip in tokens and
        bytes. The asynchronous submit task and the synchronous leader path
        both go through here, so the two cannot disagree on what reaches the
        wire.
        """
        # ONE transfer carries every replicated cache class; tag order fixes
        # the H2D order ranks executor-side (the first tag = group 0 uploads
        # first). Each tag replays over the same destination pages.
        if _use_raiden_dsv4_admission():
            # Each DSv4 tag replays over its own group's pages rather than
            # one shared list. Disjoint block IDs are the only thing
            # separating the caches that alias one array.
            group_blocks = self._stage3_dsv4_group_blocks(req_meta, num_tokens)
            transfer_tags: list[str] = []
            dst_blocks: list[int] = []
            dst_counts: list[int] = []
            for pool in self._stage3_dsv4_plan:
                pages = group_blocks[pool.plan_position].pages
                transfer_tags.append(pool.tag)
                dst_blocks.extend(pages)
                dst_counts.append(len(pages))
        else:
            if _use_raiden_glm_admission():
                transfer_tags = list(self._stage3_row_geometry)
            else:
                transfer_tags = self._stage3_fa_registration_tags()
            dst_blocks = list(local_blocks) * len(transfer_tags)
            dst_counts = [len(local_blocks)] * len(transfer_tags)
        fa_tag_count = len(transfer_tags)
        mamba_state_block_ids = req_meta.mamba_state_block_ids
        if self._stage3_state_group_count:
            if (
                not mamba_state_block_ids
                or len(mamba_state_block_ids) != self._stage3_state_group_count
            ):
                raise RuntimeError(
                    "GDN state load requires one destination state "
                    "block per mamba group"
                )
            for tag, ordinal in self._stage3_state_registration_tags():
                transfer_tags.append(tag)
                dst_blocks.append(int(mamba_state_block_ids[ordinal]))
                dst_counts.append(1)
        # Prefix-aware suffix pull: clip each KV cache tag's global
        # destination byte space at the locally-cached prefix; GDN state
        # classes are not prefix-decomposable and always transfer whole
        # (skip 0). Omit the kwarg entirely when there is no clip so skip-free
        # requests stay byte-identical on the wire.
        skip_tokens = int(req_meta.skip_tokens)
        fa_skip_bytes = 0
        clip_kwargs: dict[str, Any] = {}
        if skip_tokens > 0:
            tag_skips, fa_skip_bytes = self._stage3_cache_skip_bytes(
                transfer_tags[:fa_tag_count], skip_tokens
            )
            clip_kwargs["dst_skip_bytes"] = tag_skips + [0] * (
                len(transfer_tags) - fa_tag_count
            )
        # Bounded-staging window: a request with more FA pages than one lease
        # holds is pulled as a chain of sub-transfers (the source controller
        # slices every paged tag identically; state tags ride whole in the
        # last one). Requests that fit stay byte-identical on the wire.
        window_blocks = int(self._stage3_fa_window_blocks)
        if 0 < window_blocks < max(dst_counts[:fa_tag_count], default=0):
            clip_kwargs["dst_window_blocks"] = [window_blocks] * fa_tag_count + [0] * (
                len(transfer_tags) - fa_tag_count
            )
        return (
            transfer_tags,
            dst_blocks,
            dst_counts,
            clip_kwargs,
            skip_tokens,
            fa_skip_bytes,
        )

    def _stage_stage3_submit_task(
        self, pending: _Stage3PendingSubmit, synchronous: bool
    ) -> _Stage3SubmitTask | None:
        """Prepares the coordination call for one staged load.

        Model-runner thread only. A failure here precedes any controller
        contact, so the load resolves to the pre-arm failure terminal and
        None is returned.
        """
        req_meta = pending.req_meta
        source_req_id = pending.source_req_id
        destination_req_id = pending.destination_req_id
        uuid = pending.uuid
        local_blocks = pending.local_blocks
        try:
            src_units = self._stage3_source_work_units(req_meta)
            src_controller_address = str(req_meta.src_controller_address).strip()
            if not src_controller_address:
                raise ValueError("empty Stage-3 source controller address")
            source_facade = self._stage3_source_facades.get(src_controller_address)
            if source_facade is None:
                source_facade = self._new_raiden_controller_facade(
                    src_controller_address
                )
                self._stage3_source_facades[src_controller_address] = source_facade
            (
                transfer_tags,
                dst_blocks,
                dst_counts,
                clip_kwargs,
                skip_tokens,
                fa_skip_bytes,
            ) = self._stage3_load_wire_args(req_meta, local_blocks, pending.num_tokens)
            dst_mem_type = self._raiden_hbm_memory_type()
        except Exception as exc:  # pylint: disable=broad-except
            # Local staging failed before any controller contact, so no
            # receiver can have been armed and no late H2D is possible.
            self._record_stage3_load_failure(destination_req_id, local_blocks)
            logger.error(
                "Stage-3 controller transfer failed before receiver "
                "arming req_id=%s destination_req_id=%s uuid=%d: %s",
                source_req_id,
                destination_req_id,
                uuid,
                exc,
            )
            return None
        return _Stage3SubmitTask(
            pending=pending,
            skip_tokens=skip_tokens,
            fa_skip_bytes=fa_skip_bytes,
            source_units=len(src_units),
            facade=source_facade,
            call_kwargs=dict(
                src_units=src_units,
                dst_units=list(pending.dst_units),
                # The registration is keyed by the producer's internal
                # request ID. The destination's independently randomized
                # ID is strictly a local scheduler lifecycle key.
                req_id=source_req_id,
                dst_device_block_ids=dst_blocks,
                dst_mem_type=dst_mem_type,
                use_block_chunks=True,
                src_controller_address=src_controller_address,
                dst_controller_address=pending.dst_controller_address,
                uuid=uuid,
                is_sender=True,
                num_tokens=pending.num_tokens,
                transfer_pool_tags=transfer_tags,
                dst_block_counts=dst_counts,
                **clip_kwargs,
            ),
            retry_inline=pending.defer_deadline is None or synchronous,
        )

    def _dispatch_stage3_load_submit(
        self, pending: _Stage3PendingSubmit, synchronous: bool = False
    ) -> None:
        """Issues one coordination attempt for a staged load.

        Synchronous (inline-load) mode runs the RPC on the calling thread and
        applies its outcome at once; otherwise the RPC rides a submit worker
        and the outcome is applied by the poll that drains the mailbox.
        """
        task = pending.task
        if task is None:
            task = self._stage_stage3_submit_task(pending, synchronous)
            if task is None:
                return
            pending.task = task
        if self._stage3_sharded_consumer():
            self._stage3_tp_submits.add(pending.destination_req_id)
            if self.tp_rank != 0:
                # Park native terminals until the leader resolves submission.
                # A follower never expires a controller RPC independently.
                self._stage3_inflight_submits.add(pending.destination_req_id)
                return
        if synchronous:
            self._apply_stage3_submit_outcome(self._execute_stage3_submit(task))
            return
        # The native transport owns network deadlines. A queue-age timeout
        # must never free blocks while this task can still issue its RPC.
        self._stage3_inflight_submits.add(pending.destination_req_id)
        self._stage3_submit_queue.put(task)
        self._ensure_stage3_submit_workers()

    def _ensure_stage3_submit_workers(self) -> None:
        if self._stage3_submit_threads:
            return
        # Qwen TP previously coordinated loads serially on the model thread.
        # Keep that order off-thread: concurrent coordinations can arm A on
        # TP0 and B on TP1, each holding staging slots needed by its sibling.
        num_workers = (
            1
            if self._stage3_sharded_consumer() and not self._stage3_kimi
            else _STAGE3_SUBMIT_WORKERS
        )
        for index in range(num_workers):
            thread = threading.Thread(
                target=self._stage3_submit_worker_loop,
                name=f"raiden-stage3-submit-r{self.tp_rank}-{index}",
                daemon=True,
            )
            thread.start()
            self._stage3_submit_threads.append(thread)

    def _stage3_submit_worker_loop(self) -> None:
        while True:
            task = self._stage3_submit_queue.get()
            try:
                # Release-only cancellations ride the queue as bare
                # callables; they have no scheduler-visible outcome to hand
                # back.
                if callable(task):
                    task()
                    continue
                outcome = self._execute_stage3_submit(task)
                with self._stage3_submit_lock:
                    self._stage3_submit_outcomes.append(outcome)
            finally:
                self._stage3_submit_queue.task_done()

    def _stage3_source_unreachable(self, address: str) -> bool:
        with self._stage3_submit_lock:
            until = self._stage3_unreachable_sources.get(address, 0)
        return time.time() < until

    @staticmethod
    def _stage3_source_down(address: str, exc: BaseException) -> bool:
        text = str(exc)
        return text == (
            f"Control RPC connection failed before sending request to {address}"
        ) or (
            text.startswith("Timeout (")
            and f"failed to connect to robust endpoint {address}: " in text
        )

    def _mark_stage3_source_unreachable(self, address: str) -> None:
        logger.error(
            "Stage-3 source controller %s is unreachable; skipping its loads for %.0fs",
            address,
            _STAGE3_UNREACHABLE_SOURCE_BACKOFF_S,
        )
        with self._stage3_submit_lock:
            self._stage3_unreachable_sources[address] = (
                time.time() + _STAGE3_UNREACHABLE_SOURCE_BACKOFF_S
            )

    def _execute_stage3_submit(self, task: _Stage3SubmitTask) -> _Stage3SubmitOutcome:
        """Runs one coordination RPC; safe on any thread.

        The facade RPC returns only after the source controller has awaited
        its transfer future (receiver arm + sender dispatch). Actual byte
        completion is deliberately *not* inferred from that acknowledgement;
        get_finished polls the local manager.
        """
        attempted_at = time.time()
        start_submit = time.perf_counter()
        if (
            task.pending.destination_req_id
            in self._stage3_finished_loads_pending_cleanup
        ):
            return _Stage3SubmitOutcome(
                task=task,
                error=RuntimeError(
                    "Missing producer block registration (aborted before submit)"
                ),
                submit_ms=0.0,
                attempted_at=attempted_at,
            )
        address = str(task.call_kwargs["src_controller_address"])
        not_sent = f"Control RPC connection failed before sending request to {address}"
        if self._stage3_source_unreachable(address):
            return _Stage3SubmitOutcome(
                task=task,
                error=RuntimeError(not_sent),
                submit_ms=0.0,
                attempted_at=attempted_at,
            )
        error: BaseException | None = None
        try:
            if task.retry_inline:
                accepted = self._start_stage3_transfer_with_d5_retry(
                    task.facade, **task.call_kwargs
                )
            else:
                # Deferred mode: one attempt. A missing registration is
                # handed back as an outcome and the request is re-attempted
                # from a later step instead of spinning here.
                accepted = task.facade.start_transfer(**task.call_kwargs)
            if accepted is not True:
                raise RuntimeError("source controller rejected Stage-3 transfer")
        except Exception as exc:  # pylint: disable=broad-except
            error = exc
            if self._stage3_source_down(address, exc):
                self._mark_stage3_source_unreachable(address)
        return _Stage3SubmitOutcome(
            task=task,
            error=error,
            submit_ms=(time.perf_counter() - start_submit) * 1000,
            attempted_at=attempted_at,
        )

    def _apply_stage3_submit_outcome(self, outcome: _Stage3SubmitOutcome) -> None:
        """Applies one RPC outcome to the scheduler-visible tables.

        Model-runner thread only: every table it touches pairs with the
        get_finished/get_block_ids_with_load_errors drain of the same pass.
        """
        task = outcome.task
        pending = task.pending
        destination_req_id = pending.destination_req_id
        source_req_id = pending.source_req_id
        uuid = pending.uuid
        self._stage3_inflight_submits.discard(destination_req_id)
        if destination_req_id not in self._stage3_submitted_loads:
            logger.warning(
                "Discarding Stage-3 submission outcome for an already "
                "released request req_id=%s destination_req_id=%s uuid=%d "
                "error=%s",
                source_req_id,
                destination_req_id,
                uuid,
                outcome.error,
            )
            return
        if outcome.error is not None:
            exc = outcome.error
            missing_registration = "Missing producer block registration" in str(exc)
            aborted = destination_req_id in self._stage3_finished_loads_pending_cleanup
            if (
                missing_registration
                and pending.defer_deadline is not None
                and not aborted
                and time.time() < pending.defer_deadline
            ):
                # The precise pre-arm missing-registration result is
                # side-effect free (registrations ride a later producer
                # scheduler step): park for a per-step re-attempt until the
                # deadline.
                pending.last_attempt_s = outcome.attempted_at
                if not pending.wait_logged:
                    pending.wait_logged = True
                    logger.info(
                        "Stage-3 deferring load until producer request-"
                        "block registrations arrive req_id=%s "
                        "destination_req_id=%s uuid=%d wait_budget_s=%.1f",
                        source_req_id,
                        destination_req_id,
                        uuid,
                        dist_utils.get_stage3_registration_wait_s(),
                    )
                self._stage3_pending_submits[destination_req_id] = pending
                return
            # A pre-arm reply proves nothing about destination blocks that an
            # earlier attempt left accepted or uncertain.
            never_accepted = (
                destination_req_id not in self._stage3_controller_accepted
                and destination_req_id not in self._stage3_pending_controller_failures
            )
            cancelled_registration = never_accepted and str(exc) == (
                "Remote Controller Server execution failed: Request block "
                "registration was cancelled for "
                f"req_id={source_req_id}, uuid={uuid}"
            )
            unsent_connection_failure = never_accepted and str(exc) == (
                "Control RPC connection failed before sending request to "
                f"{pending.req_meta.src_controller_address.strip()}"
            )
            # The source controller compares both sides' layout fingerprints
            # while it plans the transfer, before it arms any receiver.
            layout_mismatch = never_accepted and str(exc) == (
                "Remote Controller Server execution failed: Layout "
                "fingerprint mismatch between source and destination"
            )
            prearm_failure = (
                missing_registration
                or cancelled_registration
                or unsent_connection_failure
                or layout_mismatch
            )
            # The source controller confirmed that no receiver is left.
            released = never_accepted and _stage3_transfer_released(exc)
            if prearm_failure or released:
                # These registration lookup replies and the layout comparison
                # precede receiver arming for this submission, and an exact
                # pre-send connection failure never reached the source. Match
                # the replies exactly: nested worker errors or a prior
                # uncertain attempt cannot prove that destination blocks are
                # safe to release. Unlike a missing registration, the others
                # must not be retried against the same source here. A
                # scheduler-finished request also resolves its delayed free.
                self._record_stage3_load_failure(
                    destination_req_id, pending.local_blocks
                )
                hint = (
                    " (prefill and decode registered different KV layouts; "
                    "compare layout_fingerprint in each side's 'Raiden work "
                    "unit registered' log line)"
                    if layout_mismatch
                    else ""
                )
                logger.error(
                    "Stage-3 controller transfer failed %s req_id=%s "
                    "destination_req_id=%s uuid=%d: %s%s",
                    "before receiver arming"
                    if prearm_failure
                    else "with no receiver left",
                    source_req_id,
                    destination_req_id,
                    uuid,
                    exc,
                    hint,
                )
                return
            # Generic RPC rejection can occur after receiver arming.
            # Keep the request blocked and accept native terminal
            # records; only surface recompute after manager failure or
            # a full post-RPC manager timeout.
            self._stage3_controller_accepted.add(destination_req_id)
            deadline = time.time() + float(dist_utils.get_p2p_wait_pull_timeout())
            self._stage3_pending_controller_failures[destination_req_id] = deadline
            if self._stage3_fail_uncertain_loads_early:
                self._failed_block_ids.update(
                    self._stage3_error_blocks(destination_req_id, pending.local_blocks)
                )
            logger.error(
                "Stage-3 controller transfer outcome uncertain; "
                "waiting for native terminal state req_id=%s "
                "destination_req_id=%s uuid=%d: %s",
                source_req_id,
                destination_req_id,
                uuid,
                exc,
            )
            return
        self._stage3_controller_accepted.add(destination_req_id)
        logger.info(
            "%s",
            json.dumps(
                {
                    "event": "raiden_stage3_transfer_submitted",
                    "req_id": source_req_id,
                    "destination_req_id": destination_req_id,
                    "uuid": uuid,
                    "num_tokens": pending.num_tokens,
                    "skip_tokens": task.skip_tokens,
                    "fa_skip_bytes": task.fa_skip_bytes,
                    "recv_armed_before_push": True,
                    "state_group_count": self._stage3_state_group_count,
                    "destination_pages": len(pending.local_blocks),
                    "controller_submit_ms": outcome.submit_ms,
                },
                sort_keys=True,
            ),
        )
        if pending.wait_logged:
            logger.info(
                "Stage-3 deferred load submitted after %.2fs wait "
                "req_id=%s destination_req_id=%s uuid=%d",
                time.time() - pending.first_attempt_s,
                source_req_id,
                destination_req_id,
                uuid,
            )
        logger.info(
            "Raiden Stage 3 reshard: req_id=%s "
            "destination_req_id=%s "
            "recv_armed_before_push=1 state_groups=%d",
            source_req_id,
            destination_req_id,
            self._stage3_state_group_count,
        )
        logger.debug(
            "TPURaidenConnectorWorker rank%d --> submitted Stage-3 load "
            "req_id=%s destination_req_id=%s uuid=%d src_units=%d "
            "destination_pages=%d num_tokens=%d",
            self.tp_rank,
            source_req_id,
            destination_req_id,
            uuid,
            task.source_units,
            len(pending.local_blocks),
            pending.num_tokens,
        )

    def _drain_stage3_submit_outcomes(self) -> None:
        """Applies actual RPC outcomes before releasing submission ownership."""
        if not self._stage3_sharded_consumer() or self.tp_rank == 0:
            with self._stage3_submit_lock:
                outcomes = self._stage3_submit_outcomes
                self._stage3_submit_outcomes = []
            for outcome in outcomes:
                self._apply_stage3_submit_outcome(outcome)

        if self._stage3_tp_submits:
            self._sync_stage3_tp_submit_states()

    def _sync_stage3_tp_submit_states(self) -> None:
        """Fan out final submission decisions, never rank-local timestamps."""
        states = {}
        if self.tp_rank == 0:
            for req_id in self._stage3_tp_submits:
                if req_id in self._stage3_terminal_loads:
                    states[req_id] = "failed"
                elif req_id in self._stage3_pending_controller_failures:
                    states[req_id] = "uncertain"
                elif req_id in self._stage3_controller_accepted:
                    states[req_id] = "accepted"
        states = cast(dict[str, str], get_tp_group().broadcast_object(states, src=0))
        for req_id, state in states.items():
            self._stage3_tp_submits.remove(req_id)
            if self.tp_rank == 0:
                continue
            self._stage3_inflight_submits.remove(req_id)
            if state == "failed":
                self._record_stage3_load_failure(req_id, self._load_block_ids[req_id])
            else:
                self._stage3_controller_accepted.add(req_id)
                if (
                    state == "accepted"
                    and self._stage3_probe_lanes
                    and self.tp_rank not in self._stage3_probe_lanes
                ):
                    # Lane probe: nothing lands on this rank. It reports the
                    # load ready on acceptance and received when a step names
                    # it, without folding.
                    self._stage3_fold_plans.pop(req_id, None)
                    self._stage3_fold_send_ready(req_id)
                    self._stage3_fold_probe_wait.add(req_id)
                if state == "uncertain":
                    self._stage3_pending_controller_failures[req_id] = (
                        time.time() + float(dist_utils.get_p2p_wait_pull_timeout())
                    )

    def _drain_stage3_pending_submits(self, finished_req_ids: set[str] | None) -> None:
        """Re-attempts parked Stage-3 loads once per scheduler step, paced
        by the re-attempt interval."""
        if self._stage3_sharded_consumer() and self.tp_rank != 0:
            return
        aborted_req_ids = (
            set(finished_req_ids or ()) | self._stage3_finished_loads_pending_cleanup
        )
        if aborted_req_ids:
            for req_id in aborted_req_ids:
                pending = self._stage3_pending_submits.pop(req_id, None)
                if pending is None:
                    continue
                # Scheduler-finished (aborted) before the producer
                # registered: cancel producer's registration if it arrives and
                # resolve to the pre-arm failure terminal so the delayed
                # block-free path completes.
                req_meta = self._stage3_submitted_load_metas.pop(
                    req_id, pending.req_meta
                )
                self._stage3_release_producer_registration(req_id, req_meta)
                self._record_stage3_load_failure(req_id, pending.local_blocks)
                logger.warning(
                    "Stage-3 deferred load aborted before producer "
                    "registration req_id=%s destination_req_id=%s uuid=%d",
                    pending.source_req_id,
                    req_id,
                    pending.uuid,
                )
        now = time.time()
        for destination_req_id in list(self._stage3_pending_submits):
            pending = self._stage3_pending_submits[destination_req_id]
            if (
                now - pending.last_attempt_s
                < _STAGE3_REGISTRATION_REATTEMPT_MIN_INTERVAL_S
            ):
                continue
            del self._stage3_pending_submits[destination_req_id]
            self._dispatch_stage3_load_submit(pending)

    @property
    def _stage3_probe_lanes(self) -> tuple[int, ...]:
        """The lane probe's landing ranks, or () when it is off."""
        if self._stage3_probe_lanes_read is None:
            lanes = _glm_dcp_fold_probe_lanes(self.vllm_config, self.is_producer)
            self._stage3_probe_lanes_read = lanes
            if lanes:
                logger.warning(
                    "GLM DCP fold lane probe on rank %d: landing lanes %s; "
                    "outputs are not valid",
                    self.tp_rank,
                    list(lanes),
                )
        return self._stage3_probe_lanes_read

    def _raiden_destination_work_units(self) -> list:
        """Every TP worker of this decode engine, in tp_rank order (the
        sibling RaidenIds differ only in transfer_rank = tp_rank); under the
        fold's lane probe, the landing lanes in shard order."""
        if self.tp_size <= 1:
            return [self._raiden_work_unit]
        ranks = self._stage3_probe_lanes or range(int(self.tp_size))
        return [
            self._new_raiden_id(self._raiden_work_unit_fields(rank)) for rank in ranks
        ]

    def _stage3_sharded_consumer(self) -> bool:
        """A head-sharded Qwen3.5 decode engine (dp{N}tp{tp}_decode): its TP
        workers are sibling destination units of ONE coordination, submitted
        by tp_rank 0 and broadcast (P3). GLM TP consumers are independent
        transfer units and keep per-worker submits."""
        if self._stage3_kimi:
            return int(self.tp_size) > 1 and not self.is_producer
        return (
            int(self.tp_size) > 1
            and not self.is_producer
            and (
                not _use_raiden_glm_admission()
                or int(self.vllm_config.parallel_config.decode_context_parallel_size)
                > 1
            )
        )

    @staticmethod
    def _stage3_tp_group() -> Any:
        """The TP cpu group for the leader broadcast, or None when no
        torch.distributed TP group exists (single-process tests)."""
        from vllm.distributed.parallel_state import get_tp_group

        try:
            return get_tp_group()
        except AssertionError:
            return None

    def _submit_stage3_load_as_leader(
        self,
        *,
        req_meta: Any,
        source_req_id: str,
        destination_req_id: str,
        uuid: int,
        num_tokens: int,
        local_blocks: list,
        dst_controller_address: str,
        dst_units: list,
    ) -> tuple[str, float | None, str, int, int]:
        """Runs the source-store coordination for one request and classifies
        the result: ``("accepted", submit_ms, "", skip_tokens, fa_skip_bytes)``
        | ``("failed", None, text, 0, 0)`` (before receiver arming)
        | ``("released", None, text, 0, 0)`` (no receiver left)
        | ``("uncertain", None, text, 0, 0)`` (after)."""
        controller_contacted = False
        fa_accepted = False
        submit_ms = None
        skip_tokens = 0
        fa_skip_bytes = 0
        try:
            src_units = self._stage3_source_work_units(req_meta)
            src_controller_address = str(req_meta.src_controller_address).strip()
            if not src_controller_address:
                raise ValueError("empty Stage-3 source controller address")
            source_facade = self._stage3_source_facades.get(src_controller_address)
            if source_facade is None:
                source_facade = self._new_raiden_controller_facade(
                    src_controller_address
                )
                self._stage3_source_facades[src_controller_address] = source_facade
            # The facade RPC returns only after the source controller
            # server has awaited its RaidenFuture (receiver arm + sender
            # dispatch). Actual byte completion is deliberately *not*
            # inferred from that acknowledgement; get_finished polls the
            # local manager.
            (
                transfer_tags,
                dst_blocks,
                dst_counts,
                clip_kwargs,
                skip_tokens,
                fa_skip_bytes,
            ) = self._stage3_load_wire_args(req_meta, local_blocks, num_tokens)
            dst_mem_type = self._raiden_hbm_memory_type()
            start_submit = time.perf_counter()
            controller_contacted = True
            accepted = self._start_stage3_transfer_with_d5_retry(
                source_facade,
                src_units=src_units,
                dst_units=dst_units,
                # D5 is keyed by the producer's internal request ID. The
                # destination's independently randomized ID is strictly a
                # local scheduler lifecycle key.
                req_id=source_req_id,
                dst_device_block_ids=dst_blocks,
                dst_mem_type=dst_mem_type,
                use_block_chunks=True,
                src_controller_address=src_controller_address,
                dst_controller_address=dst_controller_address,
                uuid=uuid,
                is_sender=True,
                num_tokens=num_tokens,
                transfer_pool_tags=transfer_tags,
                dst_block_counts=dst_counts,
                **clip_kwargs,
            )
            submit_ms = (time.perf_counter() - start_submit) * 1000
            if accepted is not True:
                raise RuntimeError("source controller rejected Stage-3 transfer")
            fa_accepted = True
        except Exception as exc:  # pylint: disable=broad-except
            missing_d5 = "Missing producer block registration" in str(exc)
            if not controller_contacted or (
                not fa_accepted
                and (
                    missing_d5
                    or str(exc)
                    == (
                        "Control RPC connection failed before sending request to "
                        f"{str(req_meta.src_controller_address).strip()}"
                    )
                )
            ):
                return ("failed", None, str(exc), 0, 0)
            if not fa_accepted and _stage3_transfer_released(exc):
                return ("released", None, str(exc), 0, 0)
            return ("uncertain", None, str(exc), 0, 0)
        return ("accepted", submit_ms, "", skip_tokens, fa_skip_bytes)

    def _arm_stage3_ahead_registrations(self, finished_req_ids: Iterable[str]) -> None:
        """Arms the registrations made ahead of the finish of the requests
        the scheduler finished: each starts the TTL clock and the status
        probe, a rank owning none of its pages completes it, and the GLM
        copy check digests its source pages.

        The digest runs here, after the finish, rather than at the
        registration, which precedes the step's forward. The finish follows
        the host's wait on the step's sampled-token copy, which the runner's
        fence moved behind every KV write of the step, the drafter's
        included. Until this call's own get_finished reports the send, the
        scheduler holds the request's blocks (request_finished returned
        delay_free_blocks), so no other request has written these pages."""
        now = time.time()
        for req_id in finished_req_ids:
            registration = self._stage3_registered_sends.get(req_id)
            if registration is None or not registration.finish_pending:
                continue
            self._stage3_registered_sends[req_id] = dataclasses.replace(
                registration,
                finish_pending=False,
                expiration_time=now + float(dist_utils.get_p2p_wait_pull_timeout()),
                finished_at=now,
            )
            if not registration.local_block_ids:
                self._stage3_send_outcomes.setdefault(req_id, "done")
            elif registration.registered_ahead and self._glm_copy_check is not None:
                ids = registration.local_block_ids
                self._glm_copy_check.record(
                    "src", req_id, registration.num_tokens, list(range(len(ids))), ids
                )

    def get_finished(
        self, finished_req_ids: set[str] | None = None
    ) -> tuple[set[str], set[str]]:
        engine = self._ensure_raiden_transfer_engine()
        self._stage3_polls += 1
        # A request aborted in WAITING_FOR_REMOTE_KVS is scheduler-finished,
        # but vLLM deliberately delays freeing its blocks until this connector
        # reports a receive terminal. Record finished_req_ids upfront so
        # _drain_stage3_pending_submits and _poll_finished immediately see the
        # abort in the same pass.
        cleanup_req_ids: set[str] = set()
        if finished_req_ids:
            for req_id in finished_req_ids:
                if (
                    req_id in self._stage3_submitted_loads
                    and req_id not in self._stage3_terminal_loads
                ):
                    self._stage3_finished_loads_pending_cleanup.add(req_id)
                else:
                    cleanup_req_ids.add(req_id)
        # Deferred Stage-3 submits are re-driven here, once per step, before
        # terminals are read so a deadline failure surfaces in this pass.
        if self._stage3_pending_submits:
            self._drain_stage3_pending_submits(finished_req_ids)
        if self._stage3_sharded_consumer():
            # This is a TP-wide scheduler-step boundary. The native polling
            # loop in _wait_for_recving can run different counts on each rank
            # and must never contain a collective.
            self._drain_stage3_submit_outcomes()
        if self.is_producer:
            self._arm_stage3_ahead_registrations(finished_req_ids or ())
        self._poll_finished(engine)
        if (
            self._stage3_fold_ready_owed
            or self._stage3_fold_parked
            or self._stage3_fold_probe_wait
            or self._stage3_fold_inflight
            or self._stage3_fold_test_held
        ):
            self._stage3_fold_poll(finished_req_ids)
        done_sending = self._done_sending
        if self.is_producer:
            done_sending = done_sending - self._stage3_reported_sends
            self._stage3_reported_sends.update(done_sending)
        # Report failed recvs as finished too, so the scheduler stops waiting in
        # WAITING_FOR_REMOTE_KVS until the API timeout; the affected blocks are
        # surfaced via get_block_ids_with_load_errors() in the same pass so vLLM
        # recomputes them rather than running with absent KV.
        recv_finished = (
            self._done_recving | self._failed_recving
        ) - self._stage3_fold_held_reports()
        done_recving = (
            recv_finished - self._suppress_done_recving - self._reported_recving
        )
        self._suppress_done_recving.difference_update(recv_finished)
        self._reported_recving.update(done_recving)
        self._pending_failed_recving = self._failed_recving & done_recving
        self._pending_failed_block_ids = {
            block_id
            for req_id in self._pending_failed_recving
            for block_id in self._load_block_ids.get(req_id, ())
        }
        if self._stage3_fold_hooks is not None and done_recving:
            self._stage3_fold_log_smoke("received", done_recving)
        if done_recving:
            logger.debug(
                "TPURaidenConnectorWorker rank%d --> reporting done_recving=%s",
                self.tp_rank,
                done_recving,
            )
        cleanup_req_ids.update(
            self._stage3_finished_loads_pending_cleanup.intersection(
                self._stage3_terminal_loads
            )
        )
        held = {
            req_id
            for inflight in self._stage3_fold_inflight
            for req_id in inflight.req_ids
        }
        if held & cleanup_req_ids:
            # A dispatched fold still reads and writes these loads' blocks:
            # they are reported, then cleaned up, once its event has fired.
            self._stage3_finished_loads_pending_cleanup.update(held & cleanup_req_ids)
            cleanup_req_ids -= held
        for req_id in cleanup_req_ids:
            cancelled_at = self._stage3_cancelled_loads.pop(req_id, None)
            if cancelled_at is not None:
                self._log_stage3_cancel_terminal(req_id, cancelled_at, engine)
            req_meta = self._stage3_submitted_load_metas.pop(req_id, None)
            if (
                not self.is_producer
                and req_id in self._load_block_ids
                and req_id not in self._reported_recving
            ):
                done_recving.add(req_id)
                if req_meta is not None:
                    self._stage3_release_producer_registration(req_id, req_meta)
            elif (
                not self.is_producer
                and req_meta is not None
                and (
                    req_id in self._failed_recving
                    or req_id not in self._stage3_controller_accepted
                )
            ):
                self._stage3_release_producer_registration(req_id, req_meta)
            source_req_id = self._stage3_source_req_ids.pop(req_id, None)
            if (
                source_req_id is not None
                and self._stage3_destination_req_ids.get(source_req_id) == req_id
            ):
                self._stage3_destination_req_ids.pop(source_req_id, None)
            self._reported_recving.discard(req_id)
            self._failed_recving.discard(req_id)
            self._suppress_done_recving.discard(req_id)
            self._load_block_ids.pop(req_id, None)
            self._stage3_fold_targets.pop(req_id, None)
            self._stage3_submitted_loads.pop(req_id, None)
            self._stage3_submitted_load_tokens.pop(req_id, None)
            self._stage3_load_start_times.pop(req_id, None)
            self._stage3_load_start_polls.pop(req_id, None)
            self._stage3_load_pages.pop(req_id, None)
            self._stage3_controller_accepted.discard(req_id)
            self._stage3_pending_controller_failures.pop(req_id, None)
            self._stage3_pending_submits.pop(req_id, None)
            self._stage3_tp_submits.discard(req_id)
            self._stage3_deferred_native_failures.pop(req_id, None)
            self._stage3_terminal_loads.discard(req_id)
            self._stage3_finished_loads_pending_cleanup.discard(req_id)
            self._stage3_fold_plans.pop(req_id, None)
            self._stage3_fold_parked.pop(req_id, None)
            self._stage3_fold_ended.discard(req_id)
            self._stage3_fold_probe_wait.discard(req_id)
            self._stage3_fold_test_held.pop(req_id, None)
            self._stage3_fold_test_seen.discard(req_id)
            if req_id in self._stage3_fold_ready_owed:
                # Sent with its received report, never after it.
                self._stage3_fold_send_ready(req_id)
        self._done_sending = set()
        self._done_recving = set()
        if self._stage3_fold_ready_out:
            done_recving |= self._stage3_fold_ready_out
            self._stage3_fold_ready_out = set()
        if self._stage3_fold_pools and not self.is_producer:
            self._stage3_fold_maybe_log_state()
        return done_sending, done_recving

    def get_transfer_results(
        self, finished_req_ids: set[str] | None = None
    ) -> KVConnectorTransferResults:
        done_sending, done_recving = self.get_finished(finished_req_ids)
        failed_recving = self._pending_failed_recving
        failed_block_ids = self._pending_failed_block_ids
        self._pending_failed_recving = set()
        self._pending_failed_block_ids = set()
        if dist_utils.get_raiden_inline_load():
            return KVConnectorTransferResults(
                finished_sending=done_sending,
                finished_recving=done_recving,
            )
        if failed_recving:
            self._failed_block_ids.difference_update(failed_block_ids)
        return KVConnectorTransferResults(
            finished_sending=done_sending,
            finished_recving=done_recving,
            failed_recving=failed_recving,
        )

    def _cancel_finished_stage3_loads(self, engine: "KVCacheManager") -> None:
        """Cancels this rank's receive of every load whose request the
        scheduler finished while the load was live (an abort, a stop or a
        failed request).

        Runs once per load, in the first pass after the finish whose
        submission outcome is known, so the cancel cannot race the receiver's
        arm. Unregistering the receive's plan ends it with a cancel: raiden
        admits no later push (it refuses one before it touches a staging
        slot), starts no further H2D, and releases the slots once the pushes
        already admitted end. The receive's native terminal then reports the
        request received and lets the scheduler free the fold's scratch and
        staging; nothing here expires ahead of raiden.
        """
        candidates = (
            self._stage3_finished_loads_pending_cleanup
            - self._stage3_terminal_loads
            - self._stage3_inflight_submits
            - self._stage3_tp_submits
            - self._stage3_pending_submits.keys()
            - self._stage3_cancelled_loads.keys()
        ) & self._stage3_controller_accepted
        if not candidates:
            return
        now = time.time()
        for req_id in sorted(candidates):
            uuid = self._stage3_submitted_loads.get(req_id)
            if uuid is None:
                continue
            error = None
            try:
                engine.unregister_active_plan(int(uuid))
            except Exception as exc:  # pylint: disable=broad-except
                error = str(exc)
            self._stage3_cancelled_loads[req_id] = now
            logger.info(
                "%s",
                json.dumps(
                    {
                        "event": "raiden_stage3_load_cancelled",
                        "destination_req_id": req_id,
                        "uuid": int(uuid),
                        "tp_rank": self.tp_rank,
                        "error": error,
                        **self._stage3_staging_slots(engine),
                    },
                    sort_keys=True,
                ),
            )

    def _stage3_staging_slots(self, engine: "KVCacheManager") -> dict[str, Any]:
        """Reads this rank's free staging slots over its bounded storages."""
        try:
            summary = dict(engine._impl.pool_staging_summary_native())
        except Exception as exc:  # pylint: disable=broad-except
            return {"staging_error": str(exc)}
        bounded = [
            storage
            for storage in summary.get("storages") or ()
            if storage.get("bounded")
        ]
        if not bounded:
            return {"staging_bounded": False}
        free = [int(storage["free_slots"]) for storage in bounded]
        return {
            "staging_slots": int(bounded[0]["num_slots"]),
            "staging_free_min": min(free),
            "staging_free_max": max(free),
        }

    def _log_stage3_cancel_terminal(
        self, req_id: str, cancelled_at: float, engine: "KVCacheManager"
    ) -> None:
        logger.info(
            "%s",
            json.dumps(
                {
                    "event": "raiden_stage3_load_cancel_terminal",
                    "destination_req_id": req_id,
                    "tp_rank": self.tp_rank,
                    "seconds": round(time.time() - cancelled_at, 3),
                    **self._stage3_staging_slots(engine),
                },
                sort_keys=True,
            ),
        )

    def _poll_finished(self, engine: "KVCacheManager") -> None:
        if not self.is_producer and not self._stage3_sharded_consumer():
            self._drain_stage3_submit_outcomes()
        if not self.is_producer:
            self._cancel_finished_stage3_loads(engine)
        done_sending, done_recving, failed_recving = engine.poll_stats()
        sender_failures: set[str] = set()
        cancelled_sends: set[str] = set()
        if self.is_producer:
            # The native manager's third tuple is named failed_recving for
            # historical pull semantics, but ReshardPush sender failures are
            # reported there too. Native completion is per transfer plan, so
            # record the connector-private state siblings and collapse them
            # with FA onto the one base ID known to vLLM.
            self._stage3_record_producer_send_terminals(done_sending, failed_recving)
            failed_recving = []
        else:
            # Stage-3 success requires both halves: the synchronous facade RPC
            # has observed the controller's RaidenFuture, and the local manager
            # has observed byte completion. Ignore stale/unrelated manager
            # records that have no accepted controller submission.
            # Reshard plans carry the producer ID so D5 lookup and all four
            # role logs share one correlation key. Translate native terminal
            # records back to decode-local IDs before touching scheduler
            # state. (T3.1: one transfer per request — no derived sibling
            # IDs exist.)
            native_done_recving = list(done_recving)
            native_failed_recving = list(failed_recving)
            done_recving = [
                destination_req_id
                for req_id in native_done_recving
                if (destination_req_id := self._stage3_destination_request_id(req_id))
                is not None
            ]
            failed_recving = [
                destination_req_id
                for req_id in native_failed_recving
                if (destination_req_id := self._stage3_destination_request_id(req_id))
                is not None
            ]
            unmapped_terminal_ids = (
                set(native_done_recving) | set(native_failed_recving)
            ) - self._stage3_destination_req_ids.keys()
            if unmapped_terminal_ids:
                logger.warning(
                    "Ignoring unmapped Stage-3 native terminal request IDs: %s",
                    sorted(unmapped_terminal_ids),
                )
            # An armed receiver can complete while its coordination RPC is
            # still in flight on a submit worker. Park such terminals and
            # replay them through the acceptance filter once the submission
            # outcome has resolved.
            if self._stage3_deferred_native_failures:
                replayed = [
                    req_id
                    for req_id in self._stage3_deferred_native_failures
                    if req_id not in self._stage3_inflight_submits
                ]
                for req_id in replayed:
                    if self._stage3_deferred_native_failures.pop(req_id):
                        failed_recving.append(req_id)
                    else:
                        done_recving.append(req_id)
            for req_id in done_recving:
                if req_id in self._stage3_inflight_submits:
                    self._stage3_deferred_native_failures[req_id] = False
            for req_id in failed_recving:
                if req_id in self._stage3_inflight_submits:
                    self._stage3_deferred_native_failures[req_id] = True
            done_recving = [
                req_id
                for req_id in done_recving
                if req_id in self._stage3_controller_accepted
                and req_id not in self._stage3_inflight_submits
            ]
            failed_recving = [
                req_id
                for req_id in failed_recving
                if req_id in self._stage3_controller_accepted
                and req_id not in self._stage3_inflight_submits
            ]
            terminal_recvs = set(done_recving) | set(failed_recving)
            for req_id in terminal_recvs:
                self._stage3_pending_controller_failures.pop(req_id, None)
            now = time.time()
            expired_uncertain = {
                req_id
                for req_id, deadline in self._stage3_pending_controller_failures.items()
                if deadline <= now
            }
            if expired_uncertain:
                failed_recving = list(set(failed_recving) | expired_uncertain)
                for req_id in expired_uncertain:
                    self._stage3_pending_controller_failures.pop(req_id, None)
            self._stage3_terminal_loads.update(done_recving)
            self._stage3_terminal_loads.update(failed_recving)
        if self.is_producer:
            facade, _ = self._require_stage3_controller()
            now = time.time()
            self._probe_stage3_registrations(facade, now)
            expired_candidates = {
                req_id
                for req_id, registration in self._stage3_registered_sends.items()
                if registration.expiration_time <= now
                and req_id not in self._stage3_terminal_cleanup
                and req_id not in self._stage3_send_outcomes
            }
            if expired_candidates:
                for req_id in expired_candidates:
                    registration = self._stage3_registered_sends[req_id]
                    if facade.cancel_request_blocks_if_unclaimed(
                        req_id=req_id, uuid=registration.uuid
                    ):
                        # T3.1: one registration per request — the base
                        # cancellation is the whole cancellation.
                        self._stage3_send_outcomes[req_id] = "cancelled"
            done_sending, sender_failures, cancelled_sends = (
                self._stage3_ready_producer_send_terminals()
            )
            if cancelled_sends:
                logger.warning(
                    "TPURaidenConnectorWorker rank%d --> safely cancelled "
                    "unclaimed Stage-3 sends=%s",
                    self.tp_rank,
                    sorted(cancelled_sends),
                )
        native_terminal_sends = set(done_sending) | sender_failures
        terminal_sends = native_terminal_sends | cancelled_sends
        self._done_sending.update(terminal_sends)
        if self._glm_copy_check is not None and not self.is_producer:
            failed_now = set(failed_recving)
            for req_id in done_recving:
                if req_id not in failed_now and req_id not in self._failed_recving:
                    self._glm_copy_check_landed(req_id)
        self._done_recving.update(done_recving)
        newly_failed = set(failed_recving) - self._failed_recving
        self._failed_recving.update(failed_recving)
        # Stage the affected device blocks so get_block_ids_with_load_errors()
        # can report them no later than the pass that reports the req finished.
        for req_id in newly_failed:
            blocks = self._load_block_ids.get(req_id)
            if blocks:
                self._failed_block_ids.update(blocks)
        if failed_recving:
            logger.error(
                "TPURaidenConnectorWorker rank%d --> failed_recving=%s",
                self.tp_rank,
                failed_recving,
            )
        if sender_failures:
            logger.error(
                "TPURaidenConnectorWorker rank%d --> failed_sending=%s",
                self.tp_rank,
                sender_failures,
            )
        if self.is_producer:
            transfer_rank = self._local_raiden_transfer_rank()
            for req_id in done_sending:
                registration = self._stage3_registered_sends.get(req_id)
                if (
                    req_id not in self._stage3_reported_sends
                    and registration is not None
                ):
                    seen_at = time.time()
                    complete: dict[str, Any] = {
                        "event": "raiden_stage3_sender_complete",
                        "req_id": req_id,
                        "uuid": registration.uuid,
                        "num_tokens": registration.num_tokens,
                        "transfer_rank": transfer_rank,
                        "registered_ahead": registration.registered_ahead,
                    }
                    # Seen at this poll, so each span ends at a step boundary.
                    if registration.registered_at:
                        complete["registered_to_complete_ms"] = round(
                            (seen_at - registration.registered_at) * 1000.0, 3
                        )
                    if registration.finished_at:
                        complete["finish_to_complete_ms"] = round(
                            (seen_at - registration.finished_at) * 1000.0, 3
                        )
                    logger.info("%s", json.dumps(complete, sort_keys=True))
            for req_id in sender_failures:
                registration = self._stage3_registered_sends.get(req_id)
                logger.error(
                    "Stage-3 producer native transfer failed req_id=%s "
                    "uuid=%s transfer_rank=%d",
                    req_id,
                    registration.uuid if registration is not None else "unknown",
                    transfer_rank,
                )
        else:
            for req_id in done_recving:
                uuid = self._stage3_submitted_loads.get(req_id)
                num_tokens = self._stage3_submitted_load_tokens.get(req_id)
                source_req_id = self._stage3_source_request_id(req_id)
                if (
                    req_id not in self._reported_recving
                    and uuid is not None
                    and num_tokens is not None
                ):
                    start_time = self._stage3_load_start_times.get(req_id)
                    latency_ms = None
                    if start_time is not None:
                        latency_ms = (time.perf_counter() - start_time) * 1000
                    start_polls = self._stage3_load_start_polls.get(req_id)
                    with TraceAnnotation(
                        "KV_Cache_Decode_Recv_Complete",
                        uuid=uuid,
                        request_id=str(req_id),
                        source_req_id=str(source_req_id),
                        num_tokens=num_tokens,
                        reshard_e2e_latency_ms=(
                            round(latency_ms, 3) if latency_ms is not None else 0.0
                        ),
                    ):
                        logger.info(
                            "%s",
                            json.dumps(
                                {
                                    "event": "raiden_stage3_receiver_complete",
                                    "req_id": source_req_id,
                                    "destination_req_id": req_id,
                                    "uuid": uuid,
                                    "num_tokens": num_tokens,
                                    "reshard_e2e_latency_ms": latency_ms,
                                    # This rank's wall clock when its poll
                                    # saw the receive end, the pages it
                                    # landed, and the engine steps the
                                    # receive spanned.
                                    "tp_rank": self.tp_rank,
                                    "t_us": time.time_ns() // 1000,
                                    "landed_pages": self._stage3_load_pages.get(req_id),
                                    "steps": (
                                        self._stage3_polls - start_polls
                                        if start_polls is not None
                                        else None
                                    ),
                                },
                                sort_keys=True,
                            ),
                        )
            for req_id in failed_recving:
                source_req_id = self._stage3_source_request_id(req_id)
                logger.error(
                    "Stage-3 receiver native transfer failed req_id=%s "
                    "destination_req_id=%s uuid=%s",
                    source_req_id,
                    req_id,
                    self._stage3_submitted_loads.get(req_id, "unknown"),
                )
        if self.is_producer:
            for req_id in native_terminal_sends:
                self._stage3_terminal_cleanup[req_id] = True
            for req_id in cancelled_sends:
                self._stage3_terminal_cleanup[req_id] = False
        if self._stage3_terminal_cleanup and self.is_producer:
            facade, _ = self._require_stage3_controller()
            # Iterate accumulated terminal sends, not only this poll's delta.
            # If the controller RPC fails, get_finished propagates the error
            # and the retained entry is retried on the next poll instead of
            # leaking until registry TTL.
            for req_id, force_release in list(self._stage3_terminal_cleanup.items()):
                registration = self._stage3_registered_sends.get(req_id)
                if registration is None:
                    self._stage3_terminal_cleanup.pop(req_id, None)
                    continue
                # Do not retire D5 state on request finish/submission. Only the
                # manager's real transfer completion may force-release it. An
                # expiry is terminal only after the controller atomically
                # confirms lookup never claimed the request and seals out late
                # registration. Empty ranks do not issue an early global
                # release. Active ranks may race the idempotent aggregate
                # cleanup RPC after genuine native completion.
                if force_release:
                    with TraceAnnotation(
                        "KV_Cache_Prefill_Send_Complete",
                        uuid=registration.uuid,
                        request_id=str(req_id),
                        num_tokens=registration.num_tokens,
                    ):
                        facade.complete_request_blocks(
                            req_id=req_id,
                            uuid=registration.uuid,
                            unit=self._raiden_work_unit,
                        )
                tombstone_deadline = time.time() + float(
                    dist_utils.get_p2p_wait_pull_timeout()
                )
                self._stage3_terminal_sends[req_id] = _Stage3RegisteredSend(
                    uuid=registration.uuid,
                    local_block_ids=registration.local_block_ids,
                    num_tokens=registration.num_tokens,
                    expiration_time=tombstone_deadline,
                )
                del self._stage3_registered_sends[req_id]
                del self._stage3_terminal_cleanup[req_id]

    # ------------------------------------------------------------------
    # TPU_RAIDEN_GLM_DCP_FOLD
    # ------------------------------------------------------------------

    def _stage3_fold_setup(self) -> None:
        """Lists the pools the fold reads and writes, records their storage
        pointers and, on a consumer, uploads the programs' bucket-only index
        operands and compiles every fold program while the pools are quiescent
        (no forward has run yet)."""
        from vllm_torchtpu.distributed.kv_transfer.raiden import glm_dcp_fold as gf
        from vllm_torchtpu.distributed.kv_transfer.raiden import pool_manifest as rpm

        sal = _glm_indexer_seq_along_lane(self.vllm_config)
        page_tokens = int(self.vllm_config.cache_config.block_size)
        seen: set[int] = set()
        pools, forms, ptrs, roles = [], [], [], []
        named_kv_caches = self.named_kv_caches
        assert named_kv_caches is not None
        # The tensors build_glm_mla_pool_manifest admits, once per storage: a
        # layer's (latent, rotary) pair or its indexer K cache.
        for name in sorted(named_kv_caches):
            entry = named_kv_caches[name]
            tensors = (
                [
                    (t, False, role)
                    for t, role in zip(entry, _GLM_DCP_FOLD_POOL_ROLES[:2])
                ]
                if isinstance(entry, (list, tuple))
                else [(entry, sal, _GLM_DCP_FOLD_POOL_ROLES[2])]
            )
            if isinstance(entry, (list, tuple)) and len(entry) != 2:
                raise ValueError(
                    f"GLM DCP fold expects (latent, rotary) cache pairs; {name} "
                    f"holds {len(entry)} tensors"
                )
            for tensor, seq_along_lane, role in tensors:
                ptr = rpm._storage_ptr(tensor)
                if ptr is not None and ptr in seen:
                    continue
                if ptr is not None:
                    seen.add(ptr)
                kind = gf.page_kind(
                    tensor.shape, page_tokens, seq_along_lane=seq_along_lane
                )
                pools.append(tensor)
                forms.append(gf.PoolForm.of(tensor, kind))
                ptrs.append(ptr)
                roles.append(role)
        self._stage3_fold_pools, self._stage3_fold_forms = pools, forms
        self._stage3_fold_ptrs = ptrs
        self._stage3_fold_roles = roles
        if self.is_producer:
            return
        if _raiden_glm_dcp_fold_lane_wire():
            # The lane programs compile after the decode's own warm-up
            # (glm_dcp_fold_after_warm_up); the 4-copy programs are not used.
            return
        geom = _glm_dcp_fold_geometry(self.vllm_config, _raiden_glm_dcp_fold())
        started = time.perf_counter()
        with torch.no_grad():
            synchronize_tensors(pools)
            self._stage3_fold_consts = gf.fold_constants(geom.fold, pools[0].device)
            markers = gf.precompile_folds(pools, forms, geom)
            synchronize_tensors(markers)
            synchronize_tensors(pools)
        self._stage3_fold_check_ptrs("precompile")
        self._stage3_fold_stats["graphs_at_setup"] = _dynamo_graph_count()
        logger.info(
            "GLM DCP fold: %d pools in %d forms, %d programs precompiled in %.1f s",
            len(pools),
            len(set(forms)),
            len(markers),
            time.perf_counter() - started,
        )

    def glm_dcp_fold_after_warm_up(self) -> None:
        """Compiles the lane-exchange fold programs once the decode's own
        programs are warm (TPU_RAIDEN_GLM_DCP_FOLD_WIRE=lane), on every rank
        at once, and stops the engine if loading them raised the program
        reserve.

        A program's temp lives in PJRT's program reserve, which keeps the
        largest temp of any loaded program; the KV pool was sized before any
        of them loaded, so a rise here would come out of the HBM margin left
        after the pool.
        """
        if (
            self.is_producer
            or not _raiden_glm_dcp_fold_lane_wire()
            or not self._stage3_fold_pools
        ):
            return
        from vllm_torchtpu.distributed.kv_transfer.raiden import (
            glm_dcp_fold_lanes as gl,
        )
        from vllm_torchtpu.distributed.kv_transfer.raiden import (
            glm_dcp_fold_push as gp,
        )
        from vllm_torchtpu.worker import hbm_account

        pools, forms = self._stage3_fold_pools, self._stage3_fold_forms
        geom = _glm_dcp_fold_geometry(self.vllm_config, _raiden_glm_dcp_fold())
        started = time.perf_counter()
        with torch.no_grad():
            # The drafter's warm-up may leave lazy writes on the pools; a
            # donated pool must be quiescent when its program runs.
            synchronize_tensors(pools, wait=True)
            before = hbm_account.allocator_stats()
            self._stage3_fold_lane_setup(geom)
            self._stage3_fold_consts = gl.lane_fold_constants(pools[0].device)
            self._stage3_fold_push_program = gp.push_fold_step_program(
                forms,
                geom,
                self._stage3_fold_lane_mesh,
                int(self.tp_rank),
                pools[0].device,
            )
            markers = gp.precompile_push_folds(
                self._stage3_fold_push_program, pools, geom.fold
            )
            synchronize_tensors(markers)
            synchronize_tensors(pools)
            after = hbm_account.allocator_stats()
        self._stage3_fold_check_ptrs("precompile")
        self._stage3_fold_stats["graphs_at_setup"] = _dynamo_graph_count()

        def free(stats: dict[str, Any]) -> int | None:
            if stats.get("limit") is None or stats.get("allocated") is None:
                return None
            return int(stats["limit"]) - int(stats["allocated"])

        record = {
            "event": "glm_dcp_fold_lane_compile",
            "tp_rank": self.tp_rank,
            "programs": len(markers),
            "seconds": round(time.perf_counter() - started, 1),
            "reserved_before": before.get("reserved"),
            "reserved_after": after.get("reserved"),
            "free_before": free(before),
            "free_after": free(after),
        }
        logger.info("%s", json.dumps(record, sort_keys=True))
        reserved_before, reserved_after = before.get("reserved"), after.get("reserved")
        if reserved_before is None or reserved_after is None:
            logger.warning(
                "GLM DCP fold lane wire: the allocator's reserved bytes are not "
                "readable here, so the lane programs' reserve is unchecked: %s",
                record,
            )
        elif int(reserved_after) > int(reserved_before):
            raise RuntimeError(
                "GLM DCP fold lane wire: loading the lane programs raised the "
                f"program reserve on TP rank {self.tp_rank} from {reserved_before} "
                f"to {reserved_after} bytes, which comes out of the HBM left after "
                "the KV pool"
            )
        self._stage3_fold_start_watchdog()

    def _stage3_fold_start_watchdog(self) -> None:
        """Starts the thread that ends the process when a lane program's
        event has not fired in _GLM_DCP_FOLD_LANE_WATCHDOG_S: a lane program
        waits in its exchange for its peers, and the step thread blocks behind
        it in the device stream before it can poll again."""
        thread = threading.Thread(
            target=self._stage3_fold_watchdog_loop,
            name="glm-dcp-fold-watchdog",
            daemon=True,
        )
        thread.start()

    def _stage3_fold_watchdog_loop(self) -> None:
        while True:
            time.sleep(1.0)
            self._stage3_fold_watchdog_check(time.perf_counter())

    def _stage3_fold_watchdog_check(self, now: float) -> None:
        """Logs the oldest unfired lane dispatch, the threads' stacks, and ends
        the process once it has waited _GLM_DCP_FOLD_LANE_WATCHDOG_S. Reads
        only the host state the step thread publishes."""
        watch = self._stage3_fold_watch
        if watch is None:
            return
        step, req_ids, dispatched_at = watch
        waited = now - dispatched_at
        if waited < _GLM_DCP_FOLD_LANE_WATCHDOG_S:
            return
        import faulthandler
        import logging
        import os
        import sys

        logger.error(
            "%s",
            json.dumps(
                {
                    "event": "glm_dcp_fold_lane_hang",
                    "tp_rank": self.tp_rank,
                    "step": step,
                    "loads": list(req_ids),
                    "waited_s": round(waited, 1),
                },
                sort_keys=True,
            ),
        )
        faulthandler.dump_traceback(file=sys.stderr, all_threads=True)
        for handler in logging.getLogger().handlers + logger.handlers:
            handler.flush()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(1)

    def _stage3_fold_publish_watch(self) -> None:
        """Publishes the oldest unfired dispatch for the watchdog."""
        if not self._stage3_fold_inflight:
            self._stage3_fold_watch = None
            return
        oldest = self._stage3_fold_inflight[0]
        self._stage3_fold_watch = (
            oldest.step,
            tuple(oldest.req_ids),
            oldest.dispatched_at,
        )

    def _stage3_fold_lane_setup(self, geom: Any) -> None:
        """Binds the decode's DCP mesh for the lane-exchange fold.

        Producer rank r lands on TP rank r as slot ``r // dcp`` of its shard's
        groups, and the exchange orders slots by the mesh's lane index, which
        get_pallas_mesh numbers by global rank: so the global rank must be the
        TP rank, and the mesh must have one lane a slot.
        """
        import torch.distributed as dist

        from vllm_torchtpu.distributed.dcp import get_or_create_dcp_mesh
        from vllm_torchtpu.distributed.kv_transfer.raiden import (
            glm_dcp_fold_lanes as gl,
        )

        dcp = int(self.vllm_config.parallel_config.decode_context_parallel_size)
        rank = int(dist.get_rank())
        if rank != int(self.tp_rank):
            raise ValueError(
                "TPU_RAIDEN_GLM_DCP_FOLD_WIRE=lane needs the global rank to be "
                f"the TP rank: global rank {rank}, tp_rank {self.tp_rank}"
            )
        mesh = get_or_create_dcp_mesh()
        if (
            tuple(mesh.axis_names) != (gl.LANE_AXIS, gl.DCP_AXIS)
            or int(mesh.shape[gl.LANE_AXIS]) != geom.fold
            or int(mesh.shape[gl.DCP_AXIS]) != dcp
        ):
            raise ValueError(
                "TPU_RAIDEN_GLM_DCP_FOLD_WIRE=lane needs the DCP mesh "
                f"({gl.LANE_AXIS}, {gl.DCP_AXIS}) of shape ({geom.fold}, {dcp}); "
                f"got axes {tuple(mesh.axis_names)} shape {dict(mesh.shape)}"
            )
        self._stage3_fold_lane_mesh = mesh

    def _stage3_fold_check_ptrs(self, where: str) -> None:
        """The fold writes pools only through donation: every pool keeps the
        storage Raiden registered."""
        from vllm_torchtpu.distributed.kv_transfer.raiden import pool_manifest as rpm

        for index, (pool, ptr) in enumerate(
            zip(self._stage3_fold_pools, self._stage3_fold_ptrs, strict=True)
        ):
            now = rpm._storage_ptr(pool)
            if now != ptr:
                raise RuntimeError(
                    f"GLM DCP fold moved pool {index} ({where}): storage "
                    f"pointer {ptr} -> {now}"
                )

    def _stage3_fold_held_reports(self) -> set[str]:
        """Failed folded loads whose received report waits for this rank's
        own fold (lane wire): parked, named or in flight."""
        if not self._stage3_fold_parked and not self._stage3_fold_inflight:
            return set()
        held = set(self._stage3_fold_parked) | set(self._stage3_fold_queue)
        for inflight in self._stage3_fold_inflight:
            held.update(inflight.req_ids)
        return held

    def _stage3_fold_send_ready(self, req_id: str) -> None:
        """Sends a load's ready report with the next get_finished, once."""
        self._stage3_fold_ready_out.add(self._stage3_fold_ready_owed.pop(req_id))
        self._stage3_fold_stats["ready_sent"] += 1

    def _stage3_fold_maybe_log_state(self) -> None:
        """Once a minute, a fold consumer rank's load state: the ready reports
        sent so far and the loads it holds in each state (all zero once every
        load has ended), and under TPU_HBM_ACCOUNT the allocator's current and
        peak bytes, whose peak a pool-sized copy in a fold would raise."""
        from vllm_torchtpu.worker import hbm_account

        stats = self._stage3_fold_stats
        now = time.monotonic()
        if now - stats["state_log_t"] < 60.0:
            return
        stats["state_log_t"] = now
        hbm: dict[str, Any] = {}
        if hbm_account.enabled():
            alloc = hbm_account.allocator_stats()
            hbm = {
                "hbm": {
                    key: alloc.get(key)
                    for key in (
                        "limit",
                        "in_use",
                        "peak_in_use",
                        "allocated",
                        "peak_allocated",
                        "reserved",
                    )
                }
            }
        logger.info(
            "%s",
            json.dumps(
                {
                    **hbm,
                    "event": "glm_dcp_fold_state",
                    "tp_rank": self.tp_rank,
                    "ready_sent": int(stats["ready_sent"]),
                    "owed": len(self._stage3_fold_ready_owed),
                    "plans": len(self._stage3_fold_plans),
                    "parked": len(self._stage3_fold_parked),
                    "ended": len(self._stage3_fold_ended),
                    "probe_wait": len(self._stage3_fold_probe_wait),
                    "inflight": len(self._stage3_fold_inflight),
                    "held": len(self._stage3_fold_test_held),
                },
                sort_keys=True,
            ),
        )

    def _stage3_fold_probe_report(self, req_id: str) -> None:
        """Reports a lane-probe load received on a rank that lands nothing."""
        self._done_recving.add(req_id)
        self._stage3_terminal_loads.add(req_id)

    def _stage3_fold_take_named(self, metadata: TPUConnectorMetadata) -> None:
        """Folds the loads this step's metadata names, at the step boundary.

        The loads this rank landed are folded in list order, so every rank
        batches the same groups. A load whose receive ended without landing
        needs nothing; a lane-probe rank reports its load received. Any other
        name means the ranks disagree on the fold and raises.
        """
        ended = 0
        lane_wire = _raiden_glm_dcp_fold_lane_wire()
        counts = metadata.fold_group_counts
        for index, req_id in enumerate(metadata.fold_list):
            plan = self._stage3_fold_parked.pop(req_id, None)
            if (
                plan is not None
                and lane_wire
                and counts
                and len(plan.groups) != counts[index]
            ):
                # Its lane peers would exchange over different programs.
                raise RuntimeError(
                    f"GLM DCP fold lane wire: TP rank {self.tp_rank} holds "
                    f"{len(plan.groups)} groups of load {req_id}, metadata step "
                    f"{metadata.fold_step} names {counts[index]}"
                )
            if plan is not None:
                self._stage3_fold_queue[req_id] = plan
            elif req_id in self._stage3_fold_ended:
                if _raiden_glm_dcp_fold_lane_wire():
                    # Every lane of the shard waits for this rank in the
                    # lane program's exchange.
                    raise RuntimeError(
                        f"GLM DCP fold lane wire: TP rank {self.tp_rank} was "
                        f"named load {req_id} in metadata step "
                        f"{metadata.fold_step} after its receive ended without "
                        "landing; a failed receive is not served under "
                        "TPU_RAIDEN_GLM_DCP_FOLD_WIRE=lane"
                    )
                self._stage3_fold_ended.discard(req_id)
                ended += 1
            elif req_id in self._stage3_fold_probe_wait:
                self._stage3_fold_probe_wait.discard(req_id)
                self._stage3_fold_probe_report(req_id)
                ended += 1
            else:
                raise RuntimeError(
                    f"GLM DCP fold: TP rank {self.tp_rank} was named load "
                    f"{req_id} in metadata step {metadata.fold_step}, which it "
                    "has neither landed nor ended"
                )
        self._stage3_fold_dispatch(metadata, ended)

    def _stage3_fold_log_smoke(self, what: str, req_ids: Iterable[str]) -> None:
        """Smoke only: one line a rank for each fault-marked load (a request
        id holding "fold") when its fold's event fired or when its received
        report went out, with this rank's wall clock, so the smoke reads that
        a failed rank reported received after its own fold."""
        for req_id in sorted(r for r in req_ids if "fold" in r):
            logger.info(
                "%s",
                json.dumps(
                    {
                        "event": f"glm_dcp_fold_smoke_{what}",
                        "tp_rank": self.tp_rank,
                        "req_id": req_id,
                        "failed": req_id in self._failed_recving,
                        "t_us": time.time_ns() // 1000,
                    },
                    sort_keys=True,
                ),
            )

    def _stage3_fold_apply_test_hooks(
        self, hooks: dict[str, float], aborted: set[str]
    ) -> None:
        """Smoke fault injection on a newly landed load:
        ``foldfail`` lands as a receive failure on one rank, ``foldhold`` is
        reported ready late by one rank."""
        now = time.monotonic()
        for req_id, release in list(self._stage3_fold_test_held.items()):
            if release <= now or req_id in aborted:
                del self._stage3_fold_test_held[req_id]
                self._done_recving.add(req_id)
        for req_id in list(self._stage3_fold_ready_owed):
            if (
                req_id not in self._done_recving
                or req_id in aborted
                or req_id in self._stage3_fold_test_seen
            ):
                continue
            self._stage3_fold_test_seen.add(req_id)
            hold_rank = int(hooks["hold_rank"])
            if "foldfailall" in req_id:
                fails = True
            elif "foldfailmost" in req_id:
                fails = self.tp_rank != hold_rank
            else:
                fails = "foldfail" in req_id and self.tp_rank == int(hooks["fail_rank"])
            if fails:
                self._done_recving.discard(req_id)
                landing = list(self._load_block_ids.get(req_id, ()))
                self._record_stage3_load_failure(req_id, landing)
                logger.warning(
                    "GLM DCP fold smoke: rank %d fails the landing of %s: "
                    "%d invalid blocks reported, %d targets, %d landing blocks",
                    self.tp_rank,
                    req_id,
                    len(self._stage3_error_blocks(req_id, landing)),
                    len(self._stage3_fold_targets.get(req_id, ())),
                    len(landing),
                )
            elif (
                "foldhold" in req_id or "foldfailmost" in req_id
            ) and self.tp_rank == hold_rank:
                self._done_recving.discard(req_id)
                self._stage3_fold_test_held[req_id] = now + hooks["hold_s"]
                logger.warning(
                    "GLM DCP fold smoke: rank %d holds the ready report of %s "
                    "for %.1f s",
                    self.tp_rank,
                    req_id,
                    hooks["hold_s"],
                )

    def _stage3_fold_poll(self, finished_req_ids: set[str] | None) -> None:
        """Reports folded loads whose event fired, parks newly landed loads and
        reports every newly landed or ended load ready."""
        stats = self._stage3_fold_stats
        while self._stage3_fold_inflight:
            inflight = self._stage3_fold_inflight[0]
            inflight.polls += 1
            if not _tpu_event_done(inflight.event):
                break
            inflight.done_at = time.perf_counter()
            self._stage3_fold_inflight.pop(0)
            self._stage3_fold_publish_watch()
            self._stage3_fold_check_ptrs("after")
            self._stage3_fold_record_device_time(inflight)
            if self._stage3_fold_hooks is not None:
                self._stage3_fold_log_smoke("folded", inflight.req_ids)
            for req_id, (ordinals, digests) in inflight.digests.items():
                self._stage3_fold_log_digests("dst", req_id, ordinals, digests)
            self._done_recving.update(inflight.req_ids)
            stats["polls_to_report"] += inflight.polls * len(inflight.req_ids)
        aborted = (
            set(finished_req_ids or ()) | self._stage3_finished_loads_pending_cleanup
        )
        if self._stage3_fold_hooks is not None:
            self._stage3_fold_apply_test_hooks(self._stage3_fold_hooks, aborted)
        for req_id in list(self._stage3_fold_parked):
            if req_id in aborted:
                # Never named: the scheduler marked the finished request
                # before it built the metadata that told this rank, and a load
                # named earlier was folded at that step. Its blocks are freed
                # unhashed on this report.
                del self._stage3_fold_parked[req_id]
                self._done_recving.add(req_id)
        for req_id in list(self._stage3_fold_probe_wait):
            if req_id in aborted:
                self._stage3_fold_probe_wait.discard(req_id)
                self._stage3_fold_probe_report(req_id)
        lane_wire = _raiden_glm_dcp_fold_lane_wire()
        for req_id in list(self._stage3_fold_ready_owed):
            if req_id in self._failed_recving and lane_wire:
                # Its lane peers exchange with it: it keeps its plan, folds
                # the load at the step that names it, and its received report
                # waits for that fold's event (get_finished holds it).
                plan = self._stage3_fold_plans.pop(req_id)
                self._stage3_fold_send_ready(req_id)
                if req_id not in aborted:
                    self._stage3_fold_parked[req_id] = plan
            elif req_id in self._failed_recving:
                # Reported received with its invalid blocks as it stands; a
                # name that comes for it is ignored.
                self._stage3_fold_plans.pop(req_id, None)
                self._stage3_fold_ended.add(req_id)
                self._stage3_fold_send_ready(req_id)
            elif req_id in self._done_recving:
                plan = self._stage3_fold_plans.pop(req_id)
                self._stage3_fold_send_ready(req_id)
                if req_id in aborted:
                    # Reported received as it stands, never folded.
                    continue
                self._done_recving.discard(req_id)
                self._stage3_fold_parked[req_id] = plan

    def _stage3_fold_dispatch(self, metadata: TPUConnectorMetadata, ended: int) -> None:
        """Dispatches the named loads' folds and records a device event behind
        them, and logs the step's fold line.

        Runs at the step boundary, before the step's forward is enqueued. The
        pools' pending lazy writes (the previous step's drafter) are flushed
        first, so each donated pool is quiescent when its program is enqueued.
        """
        from vllm_torchtpu.distributed.kv_transfer.raiden import glm_dcp_fold as gf

        started = time.perf_counter()
        started_us = time.time_ns() // 1000
        queue, self._stage3_fold_queue = self._stage3_fold_queue, {}
        if not queue:
            self._stage3_fold_log_step(metadata, started_us, ended, {}, 0, 0, 0.0, 0)
            return
        pools, forms = self._stage3_fold_pools, self._stage3_fold_forms
        fold = _raiden_glm_dcp_fold()
        geom = _glm_dcp_fold_geometry(self.vllm_config, fold)
        groups = []
        for plan in queue.values():
            targets = sorted(
                b for _, out in plan.groups for b in out if b != gf.NO_TARGET
            )
            # The write list is the load's targets, which exclude its prefix
            # and scratch by construction (plan_fold_load asserts it).
            assert targets == sorted(plan.targets), "fold write list"
            groups.extend(gf.FoldGroup(land=land, out=out) for land, out in plan.groups)
        clock = time.perf_counter
        phase = dict.fromkeys(_GLM_DCP_FOLD_DISPATCH_PHASES, 0.0)
        launches: list[float] = []
        graphs_before = _dynamo_graph_count()
        mark = clock()
        self._stage3_fold_check_ptrs("before")
        phase["ptr_before"] = clock() - mark
        with torch.no_grad():
            mark = clock()
            synchronize_tensors(pools, wait=self._stage3_fold_flush_waits)
            phase["flush"] = clock() - mark
            dispatch_started = clock()
            markers: list[Any] = []
            consts = self._stage3_fold_consts
            if _raiden_glm_dcp_fold_lane_wire():
                from vllm_torchtpu.distributed.kv_transfer.raiden import (
                    glm_dcp_fold_lanes as gl,
                )

                if self._stage3_fold_push_program is None:
                    raise RuntimeError(
                        "GLM DCP fold lane wire: a fold was named before the "
                        "lane programs were compiled (glm_dcp_fold_after_warm_up)"
                    )
                # Every lane of a shard launches the same batches in the
                # same order: the programs push to each other over the lanes.
                program = self._stage3_fold_push_program
                batches = gl.build_lane_fold_batches(fold, groups)
                upload_table = gf.upload_fold_table
            else:
                program = gf.fold_program(forms, geom)
                batches = gf.build_fold_batches(fold, groups)
                upload_table = gf.upload_fold_table
            uploads = 0
            # The load-dependent lists of up to FOLD_TABLE_ROWS batches go in
            # one upload; each program reads its row of that table and its
            # bucket's iota, which stay on the device from setup.
            for start in range(0, len(batches), gf.FOLD_TABLE_ROWS):
                chunk = batches[start : start + gf.FOLD_TABLE_ROWS]
                mark = clock()
                table = upload_table(fold, chunk, pools[0].device)
                phase["upload"] += clock() - mark
                uploads += 1
                for index, batch in enumerate(chunk):
                    mark = clock()
                    markers.append(
                        program(
                            list(pools),
                            table,
                            consts.rows[index],
                            consts.iota[batch.groups],
                        )
                    )
                    launches.append(clock() - mark)
            phase["launch"] = sum(launches)
            programs = len(markers)
            mark = clock()
            digests: dict[str, tuple[list[int], dict[str, list[Any]]]] = {}
            dcp = int(self.vllm_config.parallel_config.decode_context_parallel_size)
            check_max = int(fold_envs.TPU_RAIDEN_GLM_DCP_FOLD_CHECK_MAX)
            lane_wire = _raiden_glm_dcp_fold_lane_wire()
            for req_id, plan in queue.items():
                # Under the lane wire every rank writes its own copy of a
                # group's pages from the exchange, so every rank is checked;
                # a load this rank failed is left out (its pages are invalid).
                if not plan.check or (
                    req_id in self._failed_recving if lane_wire else self.tp_rank >= dcp
                ):
                    continue
                if self._stage3_fold_checks >= check_max:
                    continue
                self._stage3_fold_checks += 1
                ordinals, blocks = [], []
                for index, (_, out) in enumerate(plan.groups):
                    for h, block in enumerate(out):
                        if block != gf.NO_TARGET:
                            ordinals.append(fold * (plan.first_group + index) + h)
                            blocks.append(block)
                tensors = self._stage3_fold_chunk_digests(geom, blocks)
                digests[plan.source_req_id] = (ordinals, tensors)
                for parts in tensors.values():
                    markers.extend(parts)
            phase["digest"] = clock() - mark
            mark = clock()
            synchronize_tensors(markers, wait=False)
            event = torch.tpu.Event()
            event.record()
            phase["event"] = clock() - mark
        compiles = _dynamo_graph_count() - graphs_before
        self._stage3_fold_inflight.append(
            _Stage3FoldInflight(
                event=event,
                markers=markers,
                req_ids=list(queue),
                digests=digests,
                dispatched_at=dispatch_started,
                step=metadata.fold_step,
                buckets=[batch.groups for batch in batches],
            )
        )
        self._stage3_fold_publish_watch()
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        stats = self._stage3_fold_stats
        stats["loads"] += len(queue)
        stats["groups"] += len(groups)
        stats["dispatches"] += 1
        stats["dispatch_ms"] += elapsed_ms
        stats["dispatch_max_ms"] = max(stats["dispatch_max_ms"], elapsed_ms)
        stats["dispatch_compiles"] += compiles
        phase_ms = {k: round(v * 1000.0, 3) for k, v in phase.items()}
        for key, value in phase_ms.items():
            self._stage3_fold_phase_max[key] = max(
                self._stage3_fold_phase_max[key], value
            )
        slow = elapsed_ms > _GLM_DCP_FOLD_SLOW_DISPATCH_MS
        if slow:
            stats["slow_dispatches"] += 1
            stats["slow_dispatch_ms"] += elapsed_ms
        self._stage3_fold_log_step(
            metadata,
            started_us,
            ended,
            phase_ms,
            len(queue),
            len(groups),
            elapsed_ms,
            programs,
            uploads,
        )
        if slow or compiles:
            logger.info(
                "%s",
                json.dumps(
                    {
                        "event": "glm_dcp_fold_slow_dispatch",
                        "tp_rank": self.tp_rank,
                        "loads": len(queue),
                        "groups": len(groups),
                        "programs": programs,
                        "dispatch_ms": round(elapsed_ms, 3),
                        "phases_ms": phase_ms,
                        "launch_max_ms": round(max(launches, default=0.0) * 1000.0, 3),
                        "compiles": compiles,
                    },
                    sort_keys=True,
                ),
            )
        now = time.monotonic()
        if now - stats["log_t"] >= 60.0:
            stats["log_t"] = now
            logger.info(
                "GLM DCP fold rank%d: loads=%d groups=%d dispatches=%d "
                "dispatch_ms_total=%.1f dispatch_ms_max=%.2f polls_to_report=%d "
                "slow_dispatches=%d slow_dispatch_ms=%.1f dispatch_compiles=%d "
                "graphs_since_setup=%d phase_max_ms=%s",
                self.tp_rank,
                stats["loads"],
                stats["groups"],
                stats["dispatches"],
                stats["dispatch_ms"],
                stats["dispatch_max_ms"],
                stats["polls_to_report"],
                stats["slow_dispatches"],
                stats["slow_dispatch_ms"],
                stats["dispatch_compiles"],
                _dynamo_graph_count() - stats["graphs_at_setup"],
                json.dumps(self._stage3_fold_phase_max, sort_keys=True),
            )

    def _stage3_fold_log_step(
        self,
        metadata: TPUConnectorMetadata,
        started_us: int,
        ended: int,
        phase_ms: dict[str, float],
        folded: int,
        groups: int,
        dispatch_ms: float,
        programs: int,
        uploads: int = 0,
    ) -> None:
        """One line a rank for every step whose metadata names loads: the
        metadata's step index and this rank's wall clock at the step boundary
        (us), the loads named, how many this rank folded and how many it had
        ended, the groups, programs and index-table uploads, and the host time
        of the dispatch with its flush, list upload and launch."""
        logger.info(
            "%s",
            json.dumps(
                {
                    "event": "glm_dcp_fold_step",
                    "tp_rank": self.tp_rank,
                    "step": metadata.fold_step,
                    "t_us": started_us,
                    "named": list(metadata.fold_list),
                    "folded": folded,
                    "ended": ended,
                    "groups": groups,
                    "programs": programs,
                    "uploads": uploads,
                    "dispatch_ms": round(dispatch_ms, 3),
                    "flush_ms": phase_ms.get("flush", 0.0),
                    "upload_ms": phase_ms.get("upload", 0.0),
                    "launch_ms": phase_ms.get("launch", 0.0),
                },
                sort_keys=True,
            ),
        )

    def _stage3_fold_record_device_time(self, inflight: "_Stage3FoldInflight") -> None:
        """Logs a dispatch's time from its enqueue to its event firing as the
        poll saw it, and counts those over 10x the median: a donated pool that
        was not quiescent costs a pool-sized copy."""
        device_ms = (inflight.done_at - inflight.dispatched_at) * 1000.0
        times = self._stage3_fold_device_ms
        times.append(device_ms)
        if len(times) > 2000:
            del times[:1000]
        median = sorted(times)[len(times) // 2]
        slow = len(times) >= 20 and device_ms > 10.0 * median
        if slow:
            self._stage3_fold_stats["slow_folds"] += 1
        if self.tp_rank % 8 == 0 or slow:
            logger.info(
                "%s",
                json.dumps(
                    {
                        "event": "glm_dcp_fold_done",
                        "tp_rank": self.tp_rank,
                        "loads": len(inflight.req_ids),
                        "buckets": inflight.buckets,
                        "device_ms": round(device_ms, 3),
                        "median_ms": round(median, 3),
                        "slow": slow,
                        "slow_total": self._stage3_fold_stats["slow_folds"],
                        "polls": inflight.polls,
                    },
                    sort_keys=True,
                ),
            )

    def _stage3_fold_check_source(
        self, req_id: str, num_tokens: int, block_ids: Sequence[int]
    ) -> None:
        """Logs the chunk digests of a checked load's source pages on a fold
        producer; the decode logs its folded pages the same way."""
        if not _glm_dcp_fold_check_selected(self.vllm_config, req_id):
            return
        if req_id in self._stage3_fold_source_checked:
            return
        if self._stage3_fold_checks >= int(fold_envs.TPU_RAIDEN_GLM_DCP_FOLD_CHECK_MAX):
            return
        self._stage3_fold_checks += 1
        self._stage3_fold_source_checked.add(req_id)
        # The geometry's fold only sets the chunk size here.
        geom = _glm_dcp_fold_geometry(self.vllm_config, _raiden_glm_dcp_fold())
        with torch.no_grad():
            tensors = self._stage3_fold_chunk_digests(geom, block_ids)
        self._stage3_fold_log_digests(
            "src", req_id, list(range(len(block_ids))), tensors, num_tokens
        )

    def _stage3_fold_chunk_digests(
        self, geom: Any, block_ids: Sequence[int]
    ) -> dict[str, list[Any]]:
        """Enqueues the chunk digests of ``block_ids`` over every pool
        (``all``) and over the pools of each role, the same on both peers."""
        from vllm_torchtpu.distributed.kv_transfer.raiden import glm_dcp_fold as gf

        pools, forms = self._stage3_fold_pools, self._stage3_fold_forms
        out = {"all": gf.chunk_digests(pools, forms, geom, block_ids)}
        for role in _GLM_DCP_FOLD_POOL_ROLES:
            picked = [i for i, r in enumerate(self._stage3_fold_roles) if r == role]
            if picked:
                out[role] = gf.chunk_digests(
                    [pools[i] for i in picked],
                    [forms[i] for i in picked],
                    geom,
                    block_ids,
                )
        return out

    def _stage3_fold_log_digests(
        self,
        role: str,
        req_id: str,
        ordinals: list[int],
        tensors: dict[str, list[Any]],
        num_tokens: int | None = None,
    ) -> None:
        import base64

        import numpy as np

        def encoded(parts: list[Any]) -> str:
            rows = np.concatenate([t.cpu().numpy() for t in parts], axis=0)[
                : len(ordinals)
            ].astype("<u4")
            return base64.b64encode(rows.tobytes()).decode()

        if num_tokens is None:
            num_tokens = next(
                (
                    plan.num_tokens
                    for plan in self._stage3_fold_queue.values()
                    if plan.source_req_id == req_id
                ),
                -1,
            )
        logger.info(
            "%s",
            json.dumps(
                {
                    "event": "glm_dcp_fold_digest",
                    "role": role,
                    "req_id": req_id,
                    "tp_rank": self.tp_rank,
                    "dcp_rank": self.tp_rank
                    % int(
                        self.vllm_config.parallel_config.decode_context_parallel_size
                    ),
                    "num_tokens": num_tokens,
                    "ordinals": ordinals,
                    "digests": encoded(tensors["all"]),
                    "role_digests": {
                        role: encoded(parts)
                        for role, parts in tensors.items()
                        if role != "all"
                    },
                    "role_pools": {
                        role: self._stage3_fold_roles.count(role)
                        for role in _GLM_DCP_FOLD_POOL_ROLES
                    },
                },
                sort_keys=True,
            ),
        )

    def get_block_ids_with_load_errors(self) -> set[int]:
        # Drain the failed-load block ids for the scheduler to recompute. Paired
        # with reporting the req as finished in get_finished() in the same pass.
        failed = self._failed_block_ids
        self._failed_block_ids = set()
        return failed

    def _wait_for_recving(self, req_ids: set[str]) -> None:
        if not req_ids:
            return
        engine = self._ensure_raiden_transfer_engine()
        deadline = time.time() + float(dist_utils.get_p2p_wait_pull_timeout())
        while True:
            finished = self._done_recving | self._failed_recving
            if req_ids <= finished:
                return
            self._poll_finished(engine)
            finished = self._done_recving | self._failed_recving
            if req_ids <= finished:
                return
            if time.time() >= deadline:
                pending = sorted(req_ids - finished)
                logger.warning(
                    "TPURaidenConnectorWorker rank%d --> timed out waiting "
                    "for Raiden load completion for req_ids=%s",
                    self.tp_rank,
                    pending,
                )
                return
            time.sleep(0.001)

    def _flattened_kv_cache_tensors(self) -> list[Any]:
        assert self.runner is not None
        flat: list[Any] = []
        for entry in self.runner.kv_caches:
            if isinstance(entry, (tuple, list)):
                flat.extend(entry)
            else:
                flat.append(entry)
        return flat

    def _ensure_raiden_transfer_engine(self) -> "KVCacheManager":
        if self._raiden_transfer_engine is not None:
            return self._raiden_transfer_engine
        raise RuntimeError("register_runner must be called before transfer")

    def _construct_raiden_transfer_engine(
        self, kv_caches: list[Any]
    ) -> "KVCacheManager":
        max_blocks = self._max_request_blocks()
        # Under DCP a rank holds 1/dcp of every request's tokens, so a request
        # spans at most ceil(max_model_len / (block_size * dcp)) of its blocks.
        # Sizing for the whole request reserved dcp x the host memory per
        # storage: at 1M tokens and DCP16 a full-mirror GLM storage covered
        # 4096 blocks instead of its ~2,100-block pool (~27 GB more per rank).
        dcp = int(self.vllm_config.parallel_config.decode_context_parallel_size or 1)
        if dcp > 1:
            max_blocks = max(1, -(-max_blocks // dcp))
        endpoint_rank, node_id = self._raiden_endpoint_identity()
        local_control_port = self._rank_control_port(
            self.kv_transfer_port, rank=endpoint_rank
        )
        manager_kwargs: dict[str, Any] = dict(
            kv_caches=kv_caches,
            node_id=node_id,
            local_control_port=local_control_port,
            max_blocks=max_blocks,
            num_slots=1,
            timeout_s=float(dist_utils.get_p2p_wait_pull_timeout()),
            listener_port=0,
            parallelism=(self._raiden_transfer_streams() if self.is_producer else 1),
        )
        if _reshard_store_mode():
            # Register this worker with its engine store's dispatch
            # controller: the reshard coordinator submits transfer
            # programs over the persistent channel this creates.
            dispatch_address = _reshard_dispatch_address(self.dp_rank)
            self._wait_for_address_ready(dispatch_address, timeout_s=300.0)
            manager_kwargs.update(
                raiden_worker_port=0,
                raiden_controller_address=dispatch_address,
                worker_id=f"worker_{self._local_raiden_transfer_rank()}",
            )
        else:
            controller_address = str(tpu_envs.TPU_RAIDEN_CONTROLLER_ADDRESS).strip()
            if controller_address:
                manager_kwargs.update(
                    raiden_worker_port=0,
                    raiden_controller_address=controller_address,
                    worker_id=f"worker_{self._local_raiden_transfer_rank()}",
                )
        engine = self._new_raiden_manager(**manager_kwargs)
        logger.info(
            "TPURaidenConnectorWorker rank%d --> Raiden engine enabled | "
            "local_control_port=%d data_endpoint=%s listener_endpoint=%s "
            "max_blocks=%d num_slots=1",
            self.tp_rank,
            local_control_port,
            str(getattr(engine, "transfer_address", "")),
            str(getattr(engine, "listener_address", "")),
            max_blocks,
        )
        return engine

    @staticmethod
    def _wait_for_address_ready(address: str, timeout_s: float = 30.0) -> None:
        import socket

        host, port_str = address.rsplit(":", 1)
        port = int(port_str)
        deadline = time.time() + timeout_s
        while True:
            try:
                with socket.create_connection((host, port), timeout=0.5):
                    return
            except OSError as err:
                if time.time() >= deadline:
                    raise TimeoutError(
                        f"Timed out waiting for address {address} to be ready"
                    ) from err
                time.sleep(0.05)

    def _raiden_endpoint_identity(self) -> tuple[int, int]:
        """(endpoint rank, node id) of this worker's transfer engine.

        The endpoint rank offsets the control port. A producer and every
        pipeline stage are their own endpoint and node (the transfer rank);
        a non-pipelined consumer is one endpoint per engine, its node being
        the data-parallel replica.
        """
        if self.is_producer or _engine_is_pipeline(self.vllm_config):
            rank = self._local_raiden_transfer_rank()
            return rank, rank
        return self.tp_rank, self.dp_rank

    def _rank_control_port(self, base_port: int, *, rank: int) -> int:
        return int(base_port) + 2 * int(rank)

    def _max_request_blocks(self) -> int:
        # Block ids address rank-local attention pages. PCP/DCP partition
        # the same context axis, so one logical page spans all CP ranks.
        # Their supported configurations use at most one of PCP/DCP > 1.
        parallel = self.vllm_config.parallel_config
        pcp_size = parallel.prefill_context_parallel_size
        dcp_size = parallel.decode_context_parallel_size
        if pcp_size > 1 and dcp_size > 1:
            raise ValueError(
                "Raiden staging capacity does not support PCP and DCP both > 1 "
                f"(prefill_context_parallel_size={pcp_size}, "
                f"decode_context_parallel_size={dcp_size})."
            )
        cp_size = max(pcp_size, dcp_size)
        block_size = self.vllm_config.cache_config.block_size * cp_size
        max_model_len = self.vllm_config.model_config.max_model_len
        return max(1, (max_model_len + block_size - 1) // block_size)

    def _raiden_staging_blocks_per_pool(
        self, manifest: Any, kv_cache_groups: Any
    ) -> list[int]:
        """Bounded host staging hints, one per pool in manifest order.

        Raiden sizes each storage's staging arena as leases x max(hint) over
        the pools on that storage and leases one slot per distinct device
        block id a transfer touches there. One transfer carries a request's
        full-attention pages plus one state block per GDN group under a
        single uuid, and pools of different kv-cache groups draw block ids
        from different block tables, so pools sharing a storage touch
        disjoint ids. Every pool therefore reports the union for its whole
        storage: pages per max-length request for each full-attention group
        present plus one per GDN group present (a group's conv and ssm pools
        address the same block). Under the GLM DCP identity transfer
        (lower_glm_dcp_identity_spans) a request ships one page per scheduler
        block of block_size * dcp tokens from every GLM pool, so those pools
        report the pages of a max-length request at that block size. A storage
        holding a pool of unknown kind, or a GLM pool under any other GLM
        transfer, reports 0, which keeps it on the full host mirror (see
        RESHARD_BOUNDED_STAGING_DESIGN.md).
        """
        from vllm_torchtpu.distributed.kv_transfer.raiden import pool_manifest as rpm

        group_of_layer: dict[str, int] = {}
        for index, group in enumerate(kv_cache_groups or ()):
            for layer_name in getattr(group, "layer_names", ()):
                group_of_layer[str(layer_name)] = index
        fa_pages = int(self._max_request_blocks())
        # A consumer under a staging budget leases one sub-transfer window
        # of FA pages instead of a whole max-length request.
        window = self._raiden_fa_window_blocks(manifest, kv_cache_groups)
        if 0 < window < fa_pages:
            fa_pages = window
        glm_pages = 0
        if _raiden_glm_dcp_whole_pages():
            # A folded load lands whole groups of fold pages, scratch
            # included; under the lane wire a rank lands one page a group.
            glm_pages = _glm_dcp_staging_pages(
                self.vllm_config, is_producer=self.is_producer
            )
        glm_tags = (rpm.TAG_MLA_NOPE, rpm.TAG_MLA_ROPE, rpm.TAG_DSA_IDX)
        # storage -> {block table: blocks one transfer touches from it}
        tables_by_storage: dict[int, dict[Any, int]] = {}
        full_mirror: set[int] = set()
        for pool in manifest.pools:
            tag = str(pool.tag)
            storage = int(pool.storage_index)
            if tag.startswith(rpm.TAG_FA):
                blocks = fa_pages
            elif tag.startswith(rpm.TAG_GDN_CONV) or tag.startswith(rpm.TAG_GDN_SSM):
                blocks = 1
            elif glm_pages and tag.startswith(glm_tags):
                blocks = glm_pages
            else:
                full_mirror.add(storage)
                continue
            # Layers of one kv-cache group share a block table; a layer
            # outside every group is its own table.
            layer_name = str(pool.layer_name)
            table = group_of_layer.get(layer_name, layer_name)
            tables = tables_by_storage.setdefault(storage, {})
            tables[table] = max(tables.get(table, 0), blocks)
        hints: list[int] = []
        for pool in manifest.pools:
            storage = int(pool.storage_index)
            if storage in full_mirror:
                hints.append(0)
            else:
                hints.append(sum(tables_by_storage[storage].values()))
        if _raiden_glm_dcp_fold() and full_mirror:
            # A full host mirror of a fold leg's pool does not fit its host.
            raise RuntimeError(
                "TPU_RAIDEN_GLM_DCP_FOLD needs bounded host staging for every "
                f"pool; {len(full_mirror)} storages fell back to a full mirror"
            )
        return hints

    def _raiden_fa_window_blocks(self, manifest: Any, kv_cache_groups: Any) -> int:
        """Full-attention destination pages one sub-transfer may carry on
        this consumer, or 0 for whole-request transfers.

        TPU_RAIDEN_POOL_STAGING_WINDOW_BLOCKS sets it directly; otherwise
        TPU_RAIDEN_POOL_STAGING_BUDGET_MB (per rank, over every bounded
        storage) is split evenly across the storages that stage FA pages:
        each storage's share holds ``leases`` sub-transfers of ``window``
        FA pages plus one state block per GDN group sharing the storage, and
        the smallest storage window wins (all FA tags are sliced alike).
        Producers never window: the consumer requests windows, and a
        producer's arena must hold whatever slice it is asked to send. Both
        peers need a tpu-sync with sub-transfer chains (the source controller
        slices; a producer without them plans the request whole, which a
        window-sized arena refuses). Per-layer FA tags are never windowed
        (see below), so the arena then keeps whole-request leases.
        """
        if self.is_producer:
            return 0
        explicit = int(dist_utils.get_raiden_pool_staging_window_blocks())
        budget_bytes = int(dist_utils.get_raiden_pool_staging_budget_mb()) * (1024**2)
        if explicit <= 0 and budget_bytes <= 0:
            self._stage3_fa_window_blocks = 0
            return 0
        if _use_per_layer_pool_tags():
            # Per-layer FA tags replay one destination list, and the source
            # controller does not window a tag whose destination ids another
            # tag also names: it would plan the request whole, which an arena
            # sized for the window then refuses. Keep whole-request leases.
            logger.warning(
                "Raiden pool staging budget/window requested under "
                "TPU_RAIDEN_POOL_TAGS_PER_LAYER=1, which the source controller "
                "does not window; keeping whole-request staging leases"
            )
            self._stage3_fa_window_blocks = 0
            return 0
        fa_pages = int(self._max_request_blocks())
        if explicit > 0:
            window = explicit
        else:
            from vllm_torchtpu.distributed.kv_transfer.raiden import (
                pool_manifest as rpm,
            )

            leases = max(1, int(dist_utils.get_raiden_pool_staging_leases()))
            group_of_layer: dict[str, int] = {}
            for index, group in enumerate(kv_cache_groups or ()):
                for layer_name in getattr(group, "layer_names", ()):
                    group_of_layer[str(layer_name)] = index
            # storage -> (stride bytes, has FA, state block tables)
            strides: dict[int, int] = {}
            fa_storages: set[int] = set()
            state_tables: dict[int, set[Any]] = {}
            opaque: set[int] = set()
            for pool in manifest.pools:
                tag = str(pool.tag)
                storage = int(pool.storage_index)
                strides[storage] = max(
                    strides.get(storage, 0), int(pool.block_stride_bytes)
                )
                layer_name = str(pool.layer_name)
                table = group_of_layer.get(layer_name, layer_name)
                if tag.startswith(rpm.TAG_FA):
                    fa_storages.add(storage)
                elif tag.startswith(rpm.TAG_GDN_CONV) or tag.startswith(
                    rpm.TAG_GDN_SSM
                ):
                    state_tables.setdefault(storage, set()).add(table)
                else:
                    opaque.add(storage)
            bounded = {s for s in strides if s not in opaque}
            fa_bounded = sorted(fa_storages & bounded)
            if not fa_bounded:
                self._stage3_fa_window_blocks = 0
                return 0
            share = budget_bytes // len(bounded)
            window = fa_pages
            for storage in fa_bounded:
                slots = share // max(1, strides[storage])
                per_lease = slots // leases
                state_blocks = len(state_tables.get(storage, ()))
                window = min(window, per_lease - state_blocks)
            if window < 1:
                raise ValueError(
                    "TPU_RAIDEN_POOL_STAGING_BUDGET_MB="
                    f"{dist_utils.get_raiden_pool_staging_budget_mb()} cannot "
                    f"hold {leases} sub-transfer(s) of one full-attention page "
                    f"plus state on each of {len(bounded)} bounded storages "
                    f"(largest stride {max(strides[s] for s in fa_bounded)} B); "
                    "raise the budget or lower TPU_RAIDEN_POOL_STAGING_LEASES"
                )
        window = int(window)
        if window >= fa_pages:
            window = 0
        self._stage3_fa_window_blocks = window
        return window

    def _register_raiden_pools(
        self, engine: Any, manifest: Any, kv_cache_groups: Any
    ) -> dict:
        """Registers the manifest's pools, with bounded host staging when the
        installed tpu_sync supports it (TPU_RAIDEN_POOL_STAGING_LEASES > 0).

        The full host shadow of the device KV pool does not fit libtpu's
        premapped (pinned) pool once the pool is auto-sized, which silently
        routes every D2H/H2D through the staged-copy slow path; bounded
        staging leases N transfers' worth of pages instead.
        """
        pool_dicts = manifest.pool_dicts()
        leases = int(dist_utils.get_raiden_pool_staging_leases())
        summary: dict
        if leases > 0:
            hints = self._raiden_staging_blocks_per_pool(manifest, kv_cache_groups)
            try:
                summary = dict(
                    engine.register_pools(
                        pool_dicts, staging_leases=leases, staging_blocks_per_pool=hints
                    )
                )
            except TypeError as exc:
                # Older tpu_sync wheels predate bounded staging.
                logger.warning(
                    "Raiden bounded host staging unavailable in the installed "
                    "tpu_sync (%s); falling back to the full host mirror "
                    "(make sure TPU_PREMAPPED_BUFFER_SIZE covers it)",
                    exc,
                )
                summary = dict(engine.register_pools(pool_dicts))
        else:
            summary = dict(engine.register_pools(pool_dicts))
        staging = summary.get("host_staging")
        if isinstance(staging, dict):
            logger.info(
                "Raiden host staging mode=%s leases=%s "
                "bounded_bytes_per_shard=%s full_mirror_bytes_per_shard=%s "
                "storages=%d sub_transfer_window_fa_pages=%d "
                "(max_request_fa_pages=%d)",
                staging.get("mode"),
                staging.get("leases"),
                staging.get("bounded_storage_bytes_per_shard"),
                staging.get("full_storage_bytes_per_shard"),
                len(staging.get("storages") or ()),
                int(self._stage3_fa_window_blocks),
                int(self._max_request_blocks()),
            )
        else:
            logger.info("Raiden host staging mode=full (legacy tpu_sync)")
        return summary


def get_uuid() -> int:
    int128 = uuid4().int
    # Stay under 64-bit so JSON-encoded responses through the proxy are safe.
    return int128 >> 78
