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
TPUConnector: KV-cache connector for P/D disaggregated serving on TPU.

Ported from vllm_torchtpu/distributed/tpu_connector.py in the tpu-inference
(JAX) project, with the JAX transfer-server data plane replaced by a ZMQ-based
pull-on-demand transport that moves torch tensors over the TPU host network.

The default generic shm-staged ZMQ machinery lives in
``vllm_torchtpu.distributed.kv_transfer.zmq_shm_base.ZmqShmKvConnectorBase``;
this file holds the TPU-specific transport hooks plus the scheduler half
of the connector. A Raiden C++ transfer backend is available as an opt-in
alternative via ``kv_connector_extra_config.use_raiden_connector``.

P/D disagg of GDN models which mixing attention and Mamba layers is available
either via the dedicated ``TPUConnectorHMA`` connector class or via
``kv_connector_extra_config.use_hma_connector``.
"""

import dataclasses
import importlib
import json
import queue
import sys
import threading
import time
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from typing import TYPE_CHECKING, Any, cast
from uuid import uuid4

import torch
from torch_tpu._internal.batch_transfer import (
    batch_transfer_d2h,
    batch_transfer_d2h_sync,
    batch_transfer_h2d,
    batch_transfer_h2d_sync,
)
from vllm.config import VllmConfig
from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorBase_V1,
    KVConnectorMetadata,
    KVConnectorRole,
    KVConnectorTransferResults,
    KVConnectorWorkerMetadata,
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
from vllm.utils.math_utils import round_down
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.kv_cache_interface import KVCacheConfig, MambaSpec
from vllm.v1.outputs import KVConnectorOutput
from vllm.v1.request import RequestStatus

from vllm_torchtpu.tracing.annotation import TraceAnnotation

if TYPE_CHECKING:
    from tpu_sync.api.torch.kv_cache_manager import KVCacheManager
    from vllm.v1.core.kv_cache_manager import KVCacheBlocks
    from vllm.v1.request import Request

    from vllm_torchtpu.runner.tpu_runner import TPUModelRunner

import vllm_torchtpu.distributed.utils as dist_utils
from vllm_torchtpu import envs as tpu_envs
from vllm_torchtpu.distributed.kv_transfer import kv_scatter
from vllm_torchtpu.distributed.kv_transfer.connector_metadata import (
    LoadMeta,
    ReqId,
    SendMeta,
    TPUConnectorMetadata,
)
from vllm_torchtpu.distributed.kv_transfer.raiden.packed_staging import (
    PACKED_STAGE3_CHUNK_MAX,
    PackedStage3StagingController,
    ShmObjectAllGather,
    packed_staging_hbm_reserve_bytes,
    packed_staging_hbm_reserve_from_leaves,
    parse_packed_staging_rows,
    stage3_slice_plan,
)
from vllm_torchtpu.distributed.kv_transfer.raiden_pd_completion import (
    RaidenSendOutcome,
    RaidenSendResults,
    send_completion_enabled,
)
from vllm_torchtpu.distributed.kv_transfer.tpu_connector_stats import (
    TpuKVConnectorPromMetrics,
    TpuKVConnectorStats,
)

# zmq/shm transport pieces: used only by the zmq-stack workers below
# (TPUConnectorWorker), not by the Raiden connector.
from vllm_torchtpu.distributed.kv_transfer.zmq_shm_base import (
    ZmqShmKvConnectorBase,
    _CoordRecvEntry,
    _CoordSendEntry,
)
from vllm_torchtpu.kernels.gdn.head_geometry import (
    GdnHeadGeometry,
    derive_gdn_head_geometry,
)
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.utils import synchronize_tensors

logger = init_logger(__name__)

__all__ = [
    "TPUConnector",
    "TPUConnectorScheduler",
    "TPUConnectorWorker",
    "TPURaidenConnector",
    "TPURaidenConnectorScheduler",
    "TPURaidenConnectorWorker",
    "TPUConnectorMetadata",
    "SendMeta",
    "LoadMeta",
    "_CoordSendEntry",
    "_CoordRecvEntry",
    "stage3_fa_raiden_id_fields",
]


class _DoneFuture:
    def wait(self) -> None:
        return


_DONE_FUTURE = _DoneFuture()
_STAGE3_FINISH_DEDUP_LIMIT = 4096
_STAGE3_D5_REGISTRATION_WAIT_S = 5.0
# tpu_sync GetRequestBlockStatusResponse.Status values reported by the
# reshard client's get_request_block_status probe.
_STAGE3_REGISTRY_STATUS_UNKNOWN = 1
_STAGE3_REGISTRY_STATUS_CANCELLED = 4
# Deferred-submit re-attempts ride cheap no-forward steps, which can cycle at
# kHz while a load waits; rate-limit the controller RPCs per parked request.
_STAGE3_REGISTRATION_REATTEMPT_MIN_INTERVAL_S = 0.05
# Fast status probe cap when packed staging has queued sends waiting for rows
# or a sibling slice of a multi-slice request already reached a terminal state.
_STAGE3_FAST_STATUS_PROBE_S = 0.05
_STAGE3_REGISTRATION_CANCELLED_ERROR = "Request block registration was cancelled"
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


def _select_committed_mamba_blocks(
    block_tables: list[list[int]],
    num_speculative_blocks: int,
) -> list[int]:
    """Select each Mamba group's last committed state checkpoint.

    The final ``K`` entries are speculative, so the committed checkpoint is
    the ``-(K + 1)`` entry for a group with speculative depth ``K``.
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
class _Stage3LoadMeta:
    """Decode-local declaration for one controller-driven FA transfer.

    Source physical block IDs deliberately do not appear here.  They stay in
    the source controller's D5 registry; the only source-side routing datum
    crossing the P/D boundary is its controller address.
    """

    uuid: int
    source_req_id: str
    local_block_ids: list[int]
    num_tokens: int
    src_controller_address: str
    src_job_name: str
    src_engine_id: str
    src_data_replica_idx: int
    src_parallelism: int
    # Uniform-mamba-layout destination state slots, one per mamba kv-cache
    # group ordinal: the block holding the recurrent state for the resumed
    # request (state follows each group's block table; None for FA-only
    # models).
    mamba_state_block_ids: list[int] | None = None
    # One destination block table per transferred kv-cache group, in the
    # Stage-3 transfer-group plan's order. See SendMeta.group_block_ids.
    group_block_ids: list[list[int]] | None = None
    # Prefix-aware load: tokens satisfied by the decode-local prefix cache
    # and excluded from the transfer. local_block_ids then holds only the
    # suffix pages; the source store clips its plan at
    # skip_tokens * token_bytes of the FA global destination byte space.
    skip_tokens: int = 0
    # Full local hit: nothing to transfer; the worker only releases the
    # producer's request-block registration instead of pulling.
    release_only: bool = False
    # When True on a release_only entry (e.g. a consumer request aborted while
    # queued in reqs_to_load before reaching the worker), also record the
    # request in _done_recving so get_finished() surfaces it and the vLLM
    # scheduler frees the request's delayed local KV blocks.
    report_completion: bool = False
    # The scheduler rejected this load after allocation.
    fail_only: bool = False
    # Producer-published packed Stage-3 slice width in logical pages (0: unsliced).
    stage3_slice_pages: int = 0
    # Whether this transfer (or slice) includes draft SWA KV alongside target KV.
    has_draft: bool = True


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
    # Optional staging row IDs written by Raiden instead of ``local_blocks``
    # (when packed staging is active); ``local_blocks`` still holds the real
    # KV cache block IDs for unpack and load-error reporting.
    transfer_blocks: list[int] | None = None
    # Count of prior pre-arm missing-registration retries for capped backoff.
    retry_count: int = 0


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


def _get_extra_config(vllm_config: VllmConfig) -> dict[str, Any]:
    config = vllm_config.kv_transfer_config
    if config is None:
        return {}
    return config.kv_connector_extra_config or {}


def _as_bool(value: Any, default: bool = False) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        value = value.strip().lower()
        if value in ("1", "true", "yes", "on"):
            return True
        if value in ("0", "false", "no", "off"):
            return False
    return bool(value)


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


def _as_int_list(value: Any) -> list[int] | None:
    if not isinstance(value, (list, tuple)):
        return None
    ints = [_as_int(item) for item in value]
    if any(item is None for item in ints):
        return None
    return ints  # type: ignore[return-value]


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


def _use_raiden_stage3_transport() -> bool:
    return str(tpu_envs.TPU_KV_RESHARD_TRANSPORT).strip().lower() == "raiden"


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


def _use_raiden_dsv4_admission() -> bool:
    return bool(
        tpu_envs.TPU_USE_RAIDEN_KV_CACHE_MANAGER and tpu_envs.TPU_RAIDEN_DSV4_ADMISSION
    )


def _use_raiden_minimax_admission() -> bool:
    return tpu_envs.use_raiden_minimax_admission()


_TPU_CONNECTOR_NAME = "TPUConnector"
_RAIDEN_CONNECTOR_NAME = "TPURaidenConnector"
_MINIMAX_M3_ARCHITECTURES = (
    "MiniMaxM3SparseForConditionalGeneration",
    "MiniMaxM3SparseForCausalLM",
)


def _extra_uses_raiden_connector(extra_config: Mapping[str, Any] | None) -> bool:
    if _use_raiden_stage3_transport():
        return True
    if extra_config and "use_raiden_connector" in extra_config:
        return _as_bool(extra_config["use_raiden_connector"])
    return dist_utils.get_use_raiden_connector()


def is_raiden_stage3_connector_config(
    connector_name: Any, extra_config: Mapping[str, Any] | None
) -> bool:
    """Whether a connector entry routes to Raiden Stage-3."""
    if connector_name == _RAIDEN_CONNECTOR_NAME:
        return True
    if connector_name == _TPU_CONNECTOR_NAME:
        return _extra_uses_raiden_connector(extra_config)
    return False


def raiden_connector_extra_config(
    vllm_config: VllmConfig,
) -> Mapping[str, Any] | None:
    """Return the Raiden Stage-3 connector's ``kv_connector_extra_config``
    (top-level or inside ``TPUMultiConnector``), or ``None`` when absent."""
    kv_tc = vllm_config.kv_transfer_config
    if kv_tc is None:
        return None
    extra = kv_tc.kv_connector_extra_config or {}
    if is_raiden_stage3_connector_config(kv_tc.kv_connector, extra):
        return extra
    if kv_tc.kv_connector == "TPUMultiConnector":
        for child in extra.get("connectors") or ():
            if not isinstance(child, Mapping):
                continue
            child_extra = child.get("kv_connector_extra_config") or {}
            if is_raiden_stage3_connector_config(
                child.get("kv_connector"),
                child_extra if isinstance(child_extra, Mapping) else None,
            ):
                return child_extra
    return None


def pd_staging_rows(vllm_config: VllmConfig) -> int:
    """Configured Stage-3 packed HBM staging rows per rank (0 when off)."""
    extra = raiden_connector_extra_config(vllm_config)
    if extra is None:
        return 0
    return parse_packed_staging_rows(extra)


def _stage3_early_source_release_enabled(vllm_config: VllmConfig) -> bool:
    """Whether packed Stage-3 producers release source HBM blocks right after pack.

    On unsliced packed producers without explicit send-completion gating, the
    worker reports ``finished_sending`` once a request's KV is copied into HBM
    staging and registered with the controller, freeing source HBM blocks while
    staging rows stay pinned until Raiden finishes the P2P transfer.
    """
    kv_cfg = vllm_config.kv_transfer_config
    return bool(
        kv_cfg is not None
        and kv_cfg.is_kv_producer
        and _use_raiden_stage3_transport()
        and pd_staging_rows(vllm_config) > 0
        and int(tpu_envs.TPU_RAIDEN_STAGE3_SLICE_PAGES) <= 0
        and not send_completion_enabled(vllm_config)
    )


@dataclass
class _PackedStage3WirePending(KVConnectorWorkerMetadata):
    """Per-step union of Stage-3 packed sends still live on the wire.

    Always emitted (even when ``live`` is empty) while early source release is
    active so ``KVOutputAggregator`` forwards the empty snapshot and the
    scheduler retires ``_stage3_finished_sends`` and ``has_pending_push_work``
    once the final rank finishes P2P cleanup.
    """

    live: set[str] = dataclasses.field(default_factory=set)
    pending_send_pages: int = 0

    def aggregate(self, other: KVConnectorWorkerMetadata) -> "_PackedStage3WirePending":
        assert isinstance(other, _PackedStage3WirePending), (
            f"Expected _PackedStage3WirePending, got {type(other).__name__}"
        )
        return _PackedStage3WirePending(
            live=self.live | other.live,
            pending_send_pages=max(self.pending_send_pages, other.pending_send_pages),
        )


def pd_draft_kv_swa_cap(vllm_config: VllmConfig) -> bool:
    """Whether lossless draft SWA capping is enabled for MiniMax Stage-3."""
    if not _use_raiden_minimax_admission():
        return False
    extra = raiden_connector_extra_config(vllm_config)
    if extra is None:
        return False
    from vllm_torchtpu.offload.draft_swa import parse_draft_kv_swa_cap

    return parse_draft_kv_swa_cap(extra)


def pd_draft_staging_rows(vllm_config: VllmConfig, leaves: Mapping[str, Any]) -> int:
    """Stage-3 draft packed staging row count when ``draft_kv_swa_cap`` is on.

    ``tpu_sync.KVCacheManager`` requires every registered storage tensor to
    share the same major block dimension, so the split draft staging buffer
    always matches ``packed_staging_rows``.
    """
    rows = pd_staging_rows(vllm_config)
    if rows <= 0 or not pd_draft_kv_swa_cap(vllm_config):
        return 0
    from vllm_torchtpu.offload.draft_swa import (
        parse_draft_packed_staging_rows,
        resolve_draft_swa_window,
    )

    draft_window = resolve_draft_swa_window(vllm_config, leaves=leaves)
    if draft_window is None:
        return 0
    explicit = parse_draft_packed_staging_rows(
        raiden_connector_extra_config(vllm_config)
    )
    if explicit is not None and explicit != rows:
        raise ValueError(
            f"draft_packed_staging_rows ({explicit}) must equal "
            f"packed_staging_rows ({rows}) because KVCacheManager requires "
            "every registered storage tensor to share the same major block "
            "dimension"
        )
    return rows


def pd_staging_hbm_reserve_bytes(
    vllm_config: VllmConfig, kv_cache_spec: Mapping[str, Any]
) -> int:
    """HBM reserved for P/D Stage-3 packed staging rows on this worker."""
    rows = pd_staging_rows(vllm_config)
    if rows <= 0:
        return 0
    if pd_draft_kv_swa_cap(vllm_config):
        from vllm_torchtpu.offload.raiden_staging import flatten_runner_kv_cache_specs

        leaves = flatten_runner_kv_cache_specs(kv_cache_spec)
        draft_rows = pd_draft_staging_rows(vllm_config, leaves)
        return packed_staging_hbm_reserve_from_leaves(
            rows,
            leaves,
            draft_kv_swa_cap=draft_rows > 0,
            draft_rows=draft_rows,
        )
    return packed_staging_hbm_reserve_bytes(rows, kv_cache_spec)


def is_dspark_pd_producer(vllm_config: VllmConfig) -> bool:
    """True when this engine is a Raiden KV producer running DSpark prefill."""
    transfer_config = vllm_config.kv_transfer_config
    speculative_config = vllm_config.speculative_config
    return bool(
        transfer_config is not None
        and transfer_config.is_kv_producer
        and raiden_connector_extra_config(vllm_config) is not None
        and speculative_config is not None
        and speculative_config.method == "dspark"
    )


def supports_dspark_pd_producer_without_unified_pool(
    vllm_config: VllmConfig,
) -> bool:
    """True when the configured Stage-3 connector admits DSpark PD producers
    without the unified KV block pool."""
    if not _use_raiden_minimax_admission():
        return False
    return bool(vllm_config.scheduler_config.disable_hybrid_kv_cache_manager)


def _is_minimax_m3(vllm_config: VllmConfig) -> bool:
    model_config = vllm_config.model_config
    return (
        model_config is not None
        and model_config.architecture in _MINIMAX_M3_ARCHITECTURES
    )


def _is_kimi(vllm_config: VllmConfig) -> bool:
    return getattr(vllm_config.model_config, "architecture", None) in (
        "KimiK3ForConditionalGeneration",
        "KimiLinearForCausalLM",
    )


def _uses_tp_stage3_source(vllm_config: VllmConfig) -> bool:
    """Whether the producer's TP ranks are transfer ranks."""
    return (
        (_use_raiden_glm_admission() and not _engine_is_pipeline(vllm_config))
        or _use_raiden_minimax_admission()
        or (
            bool(tpu_envs.TPU_USE_RAIDEN_KV_CACHE_MANAGER)
            and bool(tpu_envs.TPU_RAIDEN_KIMIK3_ADMISSION)
            and _is_kimi(vllm_config)
        )
    )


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


# Raiden ReshardCoordinator sub-plan chain dispatch upper bound:
# kDefaultChainBudget (170s) + 2 * kWorkerRpcTimeout (2 * 60s) = 290s
# (see third_party/tpu_raiden/tpu_sync/kv_cache/reshard/reshard_coordinator.h).
# LookupAndClaim refreshes registration.expires_at on each chained sub-plan, so
# windowed failure quarantine must outlast chain dispatch + pull timeout.
_STAGE3_WINDOWED_CHAIN_MAX_DISPATCH_S = 290.0


@lru_cache(maxsize=1)
def _dst_window_blocks_supported() -> bool:
    """Whether the installed reshard client supports ``dst_window_blocks``."""
    try:
        from tpu_sync.api.torch import reshard_client as _reshard_client

        return bool(_reshard_client.SUPPORTS_DST_WINDOW_BLOCKS)
    except Exception as exc:  # pylint: disable=broad-except
        logger.warning(
            "Could not probe tpu-sync dst_window_blocks support; Stage-3 "
            "sub-transfer windowing disabled: %s",
            exc,
        )
        return False


def _use_raiden_connector(vllm_config: VllmConfig) -> bool:
    return _extra_uses_raiden_connector(_get_extra_config(vllm_config))


class TPUConnector(KVConnectorBase_V1, SupportsHMA):
    force_raiden_connector = False

    @property
    def supports_divergent_local_hybrid_hits(self) -> bool:
        """Stage-3 suffix loads also restore the committed Mamba state."""
        return (
            self.use_raiden
            and not self._kv_transfer_config.is_kv_producer
            and _use_raiden_stage3_transport()
            and _prefix_aware_load_enabled()
        )

    @property
    def supports_suffix_composition(self) -> bool:
        """True when Stage-3 consumer loads can follow another child's prefix load.

        Requires a single full-attention cache group with prefix-aware suffix
        loading and no Mamba state groups whose blocks are non-decomposable.
        """
        return (
            self.use_raiden
            and not self._kv_transfer_config.is_kv_producer
            and _use_raiden_stage3_transport()
            and _prefix_aware_load_enabled()
            and len(self._stage3_transfer_groups) <= 1
            and not self._stage3_mamba_group_indices
        )

    @property
    def suffix_alignment_tokens(self) -> int:
        """Logical token alignment of Stage-3 consumer suffix boundaries."""
        block_size = int(self._vllm_config.cache_config.block_size)
        parallel = self._vllm_config.parallel_config
        pcp_size = max(1, int(parallel.prefill_context_parallel_size or 1))
        dcp_size = max(1, int(parallel.decode_context_parallel_size or 1))
        return block_size * max(pcp_size, dcp_size)

    def __init__(
        self,
        vllm_config: VllmConfig,
        role: KVConnectorRole,
        kv_cache_config: KVCacheConfig,
    ):
        super().__init__(vllm_config, role, kv_cache_config)
        assert vllm_config.kv_transfer_config is not None
        self._connector_metadata: TPUConnectorMetadata | None = None
        use_raiden = self.force_raiden_connector or _use_raiden_connector(vllm_config)
        self.use_raiden = use_raiden
        self._stage3_fa_group_index = 0
        self._stage3_transfer_groups: tuple[_Stage3TransferGroup, ...] = ()
        if use_raiden and _use_raiden_stage3_transport():
            self._stage3_transfer_groups = _stage3_transfer_groups(
                kv_cache_config.kv_cache_groups,
                multi_group=_use_raiden_dsv4_admission(),
            )
            self._stage3_fa_group_index = self._stage3_transfer_groups[
                0
            ].cache_group_index
        self._stage3_mamba_group_indices: list[int] = []
        stage3_mamba_num_speculative_blocks = 0
        if use_raiden and _use_raiden_stage3_transport():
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
        if use_raiden:
            scheduler_cls = TPURaidenConnectorScheduler
            worker_cls = TPURaidenConnectorWorker
            backend = "Raiden"
        else:
            scheduler_cls = TPUConnectorScheduler
            worker_cls = TPUConnectorWorker
            backend = "ZMQ-shm"
        logger.info("TPUConnector --> using %s backend", backend)

        if role == KVConnectorRole.SCHEDULER:
            self.connector_scheduler = scheduler_cls(vllm_config)
            if use_raiden and _use_raiden_stage3_transport():
                raiden_scheduler = cast(
                    TPURaidenConnectorScheduler, self.connector_scheduler
                )
                raiden_scheduler._stage3_fa_group_index = self._stage3_fa_group_index
                raiden_scheduler._stage3_transfer_groups = self._stage3_transfer_groups
                raiden_scheduler._stage3_mamba_group_indices = (
                    self._stage3_mamba_group_indices
                )
                raiden_scheduler._stage3_mamba_num_speculative_blocks = (
                    stage3_mamba_num_speculative_blocks
                )
                if pd_draft_kv_swa_cap(vllm_config):
                    from vllm_torchtpu.offload.draft_swa import (
                        resolve_draft_swa_window,
                    )

                    draft_window = resolve_draft_swa_window(
                        vllm_config, kv_cache_config
                    )
                    if draft_window is None:
                        raise ValueError(
                            "TPURaidenConnector: draft_kv_swa_cap requires "
                            "all-sliding-window drafter layers with a positive "
                            "sliding_window in speculative_config or "
                            "kv_cache_config"
                        )
                    raiden_scheduler._stage3_draft_sliding_window = draft_window
            self.connector_worker = None
        elif role == KVConnectorRole.WORKER:
            self.connector_scheduler = None
            self.connector_worker = worker_cls(vllm_config)

    # ---- Scheduler-side methods -----------------------------------------
    def bind_kv_cache_manager(self, kv_cache_manager) -> None:
        super().bind_kv_cache_manager(kv_cache_manager)
        if isinstance(self.connector_scheduler, TPURaidenConnectorScheduler):
            self.connector_scheduler.attach_kv_cache_manager(kv_cache_manager)

    def on_new_request(self, request: "Request") -> None:
        assert self.connector_scheduler is not None
        self.connector_scheduler.on_new_request(request)

    def get_num_new_matched_tokens(
        self, request: "Request", num_computed_tokens: int
    ) -> tuple[int, bool]:
        assert self.connector_scheduler is not None
        return self.connector_scheduler.get_num_new_matched_tokens(
            request, num_computed_tokens
        )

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

        if self.use_raiden and _use_raiden_stage3_transport():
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
            # use_raiden here means __init__ selected
            # TPURaidenConnectorScheduler, the only one of the two schedulers
            # accepting mamba block ids. The checker cannot narrow the union
            # to that subclass, so the cast says which one it is.
            scheduler = cast(TPURaidenConnectorScheduler, self.connector_scheduler)
            return scheduler.request_finished(
                request,
                block_ids[self._stage3_fa_group_index],
                mamba_block_ids=mamba_block_ids,  # type: ignore
                group_block_ids=group_block_ids,
            )
        assert len(block_ids) == 1, (
            "Non-HMA TPUConnector expects a single kv-cache group; got "
            f"{len(block_ids)} groups"
        )
        return self.connector_scheduler.request_finished(request, block_ids[0])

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
        """Registers the named cache materialization when the backend needs it.

        ZMQ reads ``runner.kv_caches`` positionally. Raiden explicit-pool
        admission needs the layer names and group specs to derive its
        canonical pool manifest.
        """
        if self.use_raiden and self.connector_worker is not None:
            cast(
                TPURaidenConnectorWorker, self.connector_worker
            ).named_kv_caches = kv_caches

    def bind_connector_metadata(self, connector_metadata: KVConnectorMetadata) -> None:
        super().bind_connector_metadata(connector_metadata)
        if (
            isinstance(connector_metadata, TPUConnectorMetadata)
            and connector_metadata.draft_hbm_slot_updates
            and self.connector_worker is not None
        ):
            runner = self.connector_worker.runner
            if runner is None:
                raise RuntimeError(
                    "TPUConnector: register_runner() must run before applying "
                    "compact draft HBM slot updates"
                )
            runner.apply_draft_hbm_slot_updates(
                connector_metadata.draft_hbm_slot_updates
            )

    def register_runner(self, runner: "TPUModelRunner") -> None:
        assert self.connector_worker is not None
        self.connector_worker.register_runner(runner)

    def start_load_kv(
        self,
        _,
        wait_for_completion: bool = False,
        report_completion: bool = True,
        **kwargs,
    ) -> None:
        assert self.connector_worker is not None
        assert isinstance(self._connector_metadata, TPUConnectorMetadata)
        self.connector_worker.process_send_load(
            self._connector_metadata,
            wait_for_completion=wait_for_completion,
            report_completion=report_completion,
        )

    def wait_for_layer_load(self, layer_name: str) -> None:
        """Layer-wise load is not supported on TPU."""
        pass

    def save_kv_layer(self, *args, **kwargs) -> None:
        """Layer-wise save is not supported on TPU."""
        pass

    def wait_for_save(self):
        """Retire async-packed Stage-3 sends enqueued before this step's forward.

        For non-packed sends this remains a no-op: reqs_to_send is populated
        after prefill finishes, so sends run from start_load_kv ->
        process_send_load instead. Under async scheduling with packed Stage-3
        staging, start_load_kv enqueues the pack DMA behind the previous step's
        forward without blocking; wait_for_save runs after sample_tokens has
        retired that previous forward, so synchronizing the pre-forward pack
        fence completes in sub-millisecond time while the current forward runs.
        """
        self.wait_for_packed_sends()

    def wait_for_packed_sends(self) -> None:
        """Synchronize pre-forward async Stage-3 pack fences on the worker."""
        worker = self.connector_worker
        if isinstance(worker, TPURaidenConnectorWorker):
            worker.wait_for_packed_sends()

    def get_finished(self, finished_req_ids: set[str]) -> tuple[set[str], set[str]]:
        assert self.connector_worker is not None
        return self.connector_worker.get_finished(finished_req_ids)

    def overlap_stage3_load_drain(self, finished_req_ids: set[str] | None) -> None:
        """See TPURaidenConnectorWorker.overlap_stage3_load_drain."""
        worker = self.connector_worker
        if isinstance(worker, TPURaidenConnectorWorker):
            worker.overlap_stage3_load_drain(finished_req_ids)

    def is_kv_producer(self) -> bool:
        """Whether this connector's worker runs in KV-producer mode."""
        worker = self.connector_worker
        return worker is not None and worker.is_producer

    def has_hbm_loads(self) -> bool:
        """See TPUConnectorWorker / TPURaidenConnectorWorker.has_hbm_loads."""
        meta = self._connector_metadata
        worker = self.connector_worker
        if not isinstance(meta, TPUConnectorMetadata) or worker is None:
            return False
        return worker.has_hbm_loads(meta)

    def has_direct_hbm_loads(self) -> bool:
        """See TPUConnectorWorker / TPURaidenConnectorWorker.has_direct_hbm_loads."""
        meta = self._connector_metadata
        worker = self.connector_worker
        if not isinstance(meta, TPUConnectorMetadata) or worker is None:
            return False
        return worker.has_direct_hbm_loads(meta)

    def get_transfer_results(
        self, finished_req_ids: set[str]
    ) -> KVConnectorTransferResults:
        assert self.connector_worker is not None
        if isinstance(self.connector_worker, TPURaidenConnectorWorker):
            return self.connector_worker.get_transfer_results(finished_req_ids)
        return super().get_transfer_results(finished_req_ids)

    def get_block_ids_with_load_errors(self) -> set[int]:
        # Surface KV-load failures so the scheduler recomputes the affected
        # blocks instead of running with absent KV. Only the Raiden worker
        # tracks these; other backends fall back to the base (no errors).
        worker = self.connector_worker
        fn = getattr(worker, "get_block_ids_with_load_errors", None)
        return fn() if fn is not None else set()

    def get_block_ids_with_load_errors_group_index(self) -> int | None:
        """Scopes Stage-3 load errors to the one transferred FA group."""
        if self.use_raiden and _use_raiden_stage3_transport():
            return self._stage3_fa_group_index
        return None

    def build_connector_worker_meta(self) -> KVConnectorWorkerMetadata | None:
        worker = self.connector_worker
        if isinstance(worker, TPURaidenConnectorWorker):
            return worker.take_worker_meta()
        return None

    def has_pending_push_work(self) -> bool:
        scheduler = self.connector_scheduler
        if isinstance(scheduler, TPURaidenConnectorScheduler):
            return scheduler.has_pending_push_work()
        return False

    @property
    def stage3_send_backpressure_supported(self) -> bool:
        scheduler = self.connector_scheduler
        if isinstance(scheduler, TPURaidenConnectorScheduler):
            return scheduler.stage3_send_backpressure_supported
        return False

    def stage3_pending_send_pages(self) -> int:
        scheduler = self.connector_scheduler
        if isinstance(scheduler, TPURaidenConnectorScheduler):
            return scheduler.stage3_pending_send_pages()
        return 0

    def update_connector_output(self, connector_output: Any) -> None:
        """Retires scheduler-side Stage-3 dedup state on real completion."""
        scheduler = self.connector_scheduler
        if scheduler is not None and hasattr(scheduler, "update_connector_output"):
            scheduler.update_connector_output(connector_output)


class TPURaidenConnector(TPUConnector):
    """Explicit Raiden connector class for callers that prefer connector name
    selection over ``kv_connector_extra_config.use_raiden_connector``."""

    force_raiden_connector = True


class TPUConnectorScheduler:
    def __init__(self, vllm_config: "VllmConfig"):
        self.vllm_config = vllm_config
        assert vllm_config.kv_transfer_config is not None
        self.config = vllm_config.kv_transfer_config
        self.is_producer = self.config.is_kv_producer

        self.block_size = vllm_config.cache_config.block_size

        # Populated by request_finished() on P.
        self.reqs_to_send: dict[ReqId, SendMeta] = {}
        # Populated by update_state_after_alloc() on D.
        self.reqs_to_load: dict[ReqId, LoadMeta] = {}

        self.kv_ip = dist_utils.get_kv_ips()
        # Get DP rank and TP size from config and stagger kv_port and side_channel_port
        dp_rank = (
            vllm_config.parallel_config.data_parallel_rank
            if vllm_config.parallel_config
            else 0
        )
        tp_size = (
            vllm_config.parallel_config.tensor_parallel_size
            if vllm_config.parallel_config
            else 1
        )
        port_base = dist_utils.get_kv_ports()
        if isinstance(port_base, list):
            self.kv_port = [int(p) + dp_rank * tp_size for p in port_base]
        else:
            self.kv_port = int(port_base) + dp_rank * tp_size
        self.side_channel_port = int(dist_utils.get_side_channel_port()) + dp_rank
        logger.info(
            "TPUConnectorScheduler --> kv_ip=%s | kv_port=%s | side_channel_port=%s",
            self.kv_ip,
            self.kv_port,
            self.side_channel_port,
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

    def on_new_request(self, request: "Request") -> None:
        """Validates decoder kv_transfer_params once at admission. The Raiden
        stage-3 subclass also truncates producer Mamba prompts here."""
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
        """Checks the ZMQ/legacy-Raiden routing fields."""
        del request
        uuid = _as_int(params.get("uuid"))
        if uuid is None:
            return f"uuid must be an integer, got {params.get('uuid')!r}"
        remote_block_ids = _as_int_list(params.get("remote_block_ids"))
        if remote_block_ids is None:
            return "remote_block_ids must be a list of integers"
        remote_host: Any = params.get("remote_host")
        remote_port: Any = params.get("remote_port")
        if isinstance(remote_host, list):
            hosts = [_as_str(host) for host in remote_host]
            ports = _as_int_list(remote_port)
            if (
                not hosts
                or any(host is None for host in hosts)
                or ports is None
                or len(ports) != len(hosts)
            ):
                return (
                    "a remote_host list needs non-empty hosts and a "
                    "remote_port list of the same length"
                )
            remote_host, remote_port = hosts, ports
        else:
            remote_host = _as_str(remote_host)
            remote_port = _as_int(remote_port)
            if remote_host is None or remote_port is None:
                return "remote_host and remote_port must be a host and a port"
        if params.get("remote_side_channel_port") is not None:
            side_channel_port = _as_int(params["remote_side_channel_port"])
            if side_channel_port is None:
                return "remote_side_channel_port must be an integer"
            params["remote_side_channel_port"] = side_channel_port
        params["uuid"] = uuid
        params["remote_block_ids"] = remote_block_ids
        params["remote_host"] = remote_host
        params["remote_port"] = remote_port
        return None

    def _reject_kv_transfer_params(
        self, request: "Request", params: dict[str, Any], reason: str
    ) -> None:
        """Marks the params unusable so every hook skips the remote load."""
        logger.warning(
            "Ignoring invalid kv_transfer_params for req_id=%s: %s; "
            "the request prefills locally",
            request.request_id,
            reason,
        )
        params[_KV_PARAMS_REJECTED] = reason
        params["_remote_kv_processed"] = True

    def get_num_new_matched_tokens(
        self,
        request: "Request",
        num_computed_tokens: int,
    ) -> tuple[int, bool]:
        """
        D workers use this to get the number of new tokens
        that can be loaded from remote P workers.
        No-op for P workers.

        Args:
            request (Request): the request object.
            num_computed_tokens (int): the number of locally
                computed tokens for this request

        Returns:
            A tuple with the following elements:
                - The number of tokens that will be loaded from the
                  external KV cache.
                - If async loading. Must be 'False' for TPU connector
                  because TPU pulls KV cache in a blocking way.

        """
        if not self._admit_kv_transfer_params(request) or cast(
            dict[str, Any], request.kv_transfer_params
        ).get("_remote_kv_processed"):
            return 0, False

        assert num_computed_tokens % self.block_size == 0
        assert request.prompt_token_ids is not None
        # Rounding must match request_finished()'s remote_block_ids computation.
        rounded_num_prompt_tokens = round_down(
            len(request.prompt_token_ids), self.block_size
        )
        count = max(rounded_num_prompt_tokens - num_computed_tokens, 0)
        # The pull is blocking at the ZMQ layer, but we wrap it in a thread
        # pool so from the scheduler's perspective it's async.
        if count > 0:
            return count, True
        return 0, False

    def update_state_after_alloc(
        self, request: "Request", blocks: "KVCacheBlocks", num_external_tokens: int
    ):
        if not self._admit_kv_transfer_params(request):
            return

        params = request.kv_transfer_params
        assert params is not None
        if num_external_tokens > 0:
            local_block_ids = blocks.get_block_ids()[0]
            # D must pull the whole prefill blocks regardless of partial
            # prefix-cache hits, because the transport has no RDMA-style
            # partial-pull and P publishes the full payload under a uuid.
            self.reqs_to_load[request.request_id] = LoadMeta(
                uuid=params["uuid"],
                local_block_ids=local_block_ids,
                remote_block_ids=params["remote_block_ids"],
                remote_host=params["remote_host"],
                remote_port=params["remote_port"],
                remote_side_channel_port=params.get("remote_side_channel_port"),
            )
        else:
            # Full prefix-cache hit or async pull done -- we still need to
            # notify P so it can free the pending buffer.
            self.reqs_to_load[request.request_id] = LoadMeta(
                uuid=params["uuid"],
                local_block_ids=None,
                remote_block_ids=None,
                remote_host=params["remote_host"],
                remote_port=params["remote_port"],
                remote_side_channel_port=params.get("remote_side_channel_port"),
            )
        params["_remote_kv_processed"] = True
        logger.info(
            "TPUConnectorScheduler update_state_after_alloc --> reqs_to_load=%s",
            self.reqs_to_load,
        )

    def build_connector_meta(
        self,
        scheduler_output: SchedulerOutput | None = None,
    ) -> TPUConnectorMetadata:
        # scheduler_output is read only by the pipeline producer override.
        meta = TPUConnectorMetadata()
        if self.is_producer:
            meta.reqs_to_send = self.reqs_to_send
            self.reqs_to_send = {}
        else:
            meta.reqs_to_load = self.reqs_to_load
            self.reqs_to_load = {}
        return meta

    def get_finished_count(self) -> int:
        return len(self.kv_ip) if isinstance(self.kv_ip, list) else 1

    def request_finished(
        self,
        request: "Request",
        block_ids: list[int],
    ) -> tuple[bool, dict[str, Any] | None]:
        if not self.is_producer:
            return False, None

        # EOS/stop tokens can finish prefill even with max_tokens=1. Both
        # successful finish statuses must publish KV transfer metadata.
        if request.status not in (
            RequestStatus.FINISHED_LENGTH_CAPPED,
            RequestStatus.FINISHED_STOPPED,
        ):
            return False, None

        # Only transfer full blocks; let D re-prefill the trailing partial
        # block locally.
        all_full = request.num_computed_tokens % self.block_size == 0
        computed_block_ids = block_ids if all_full else block_ids[:-1]

        delay_free_blocks = len(computed_block_ids) > 0
        if delay_free_blocks:
            uuid = get_uuid()
            expiration_time = time.time() + dist_utils.get_p2p_wait_pull_timeout()
            self.reqs_to_send[request.request_id] = SendMeta(
                uuid=uuid,
                local_block_ids=computed_block_ids,
                expiration_time=expiration_time,
            )
            kv_transfer_params = dict(
                uuid=uuid,
                remote_block_ids=computed_block_ids,
                remote_host=self.kv_ip,
                remote_port=self.kv_port,
                remote_side_channel_port=self.side_channel_port,
            )
            logger.info(
                "TPUConnectorScheduler --> reqs_to_send=%s | kv_transfer_params=%s",
                self.reqs_to_send,
                kv_transfer_params,
            )
        else:
            kv_transfer_params = {}

        return delay_free_blocks, kv_transfer_params


class TPUConnectorWorker(ZmqShmKvConnectorBase):
    """TPU-specific transport hooks for the generic ZmqShmKvConnectorBase."""

    is_producer: bool = False

    def has_hbm_loads(self, metadata: TPUConnectorMetadata) -> bool:
        """Whether this step writes KV into HBM via the ZMQ/SHM connector."""
        return bool(metadata.reqs_to_load)

    def has_direct_hbm_loads(self, metadata: TPUConnectorMetadata) -> bool:
        """Whether this step performs unbuffered direct-to-HBM scatters.

        In ZmqShmKvConnectorBase, entries with `local_block_ids` initiate the
        pull into host SHM while follow-up entries with `local_block_ids=None`
        drain and scatter into KV HBM, so keep the conservative barrier
        whenever `reqs_to_load` is non-empty.
        """
        return self.has_hbm_loads(metadata)

    def process_send_load(
        self,
        metadata: TPUConnectorMetadata,
        wait_for_completion: bool = False,
        report_completion: bool = True,
    ) -> None:
        del wait_for_completion, report_completion
        super().process_send_load(metadata)

    def _build_d2h_views(
        self, slot_idx: int, num_blocks: int, block_ids: list[int]
    ) -> tuple[list, list, int]:
        indices = torch.tensor(block_ids, dtype=torch.int64, device=self.device)
        assert self.runner is not None
        kv_caches = self.runner.kv_caches
        tpu_tensors: list = []
        cpu_tensors: list = []
        d2h_total_bytes = 0
        assert self._coord_pool is not None
        for layer_idx, cache in enumerate(kv_caches):
            src_shard = torch.index_select(cache, 0, indices)
            dest_view = self._coord_pool.layer_view(
                slot_idx, self.local_tp_rank, layer_idx, num_blocks
            )
            tpu_tensors.append(src_shard)
            cpu_tensors.append(dest_view)
            d2h_total_bytes += dest_view.numel() * dest_view.element_size()
        return tpu_tensors, cpu_tensors, d2h_total_bytes

    def _stage_d2h(
        self, slot_idx: int, num_blocks: int, block_ids: list[int]
    ) -> tuple[Any, list, list, int]:
        tpu_tensors, cpu_tensors, total_bytes = self._build_d2h_views(
            slot_idx, num_blocks, block_ids
        )
        future = batch_transfer_d2h(tpu_tensors, cpu_tensors)
        return future, tpu_tensors, cpu_tensors, total_bytes

    def _stage_d2h_sync(
        self, slot_idx: int, num_blocks: int, block_ids: list[int]
    ) -> None:
        tpu_tensors, cpu_tensors, _ = self._build_d2h_views(
            slot_idx, num_blocks, block_ids
        )
        batch_transfer_d2h_sync(tpu_tensors, cpu_tensors)

    def _wait_stage(self, future: Any) -> None:
        future.wait()

    def _h2d_into_device(self, src_views: list) -> list[torch.Tensor]:
        device_shards = [
            torch.empty(v.shape, dtype=v.dtype, device=self.device) for v in src_views
        ]
        batch_transfer_h2d_sync(src_views, device_shards)
        return device_shards

    def _h2d_into_device_async(self, src_views: list) -> tuple[Any, list[torch.Tensor]]:
        device_shards = [
            torch.empty(v.shape, dtype=v.dtype, device=self.device) for v in src_views
        ]
        future = batch_transfer_h2d(src_views, device_shards)
        return future, device_shards

    def _synchronize_device(self, tensor: torch.Tensor) -> None:
        synchronize_tensors(tensor, wait=False)

    def _try_fast_scatter(
        self,
        device_shards: list[torch.Tensor],
        kv_caches: list[torch.Tensor],
        local_blocks: list[int],
    ) -> list[torch.Tensor] | None:
        if not self._kv_scatter_enabled:
            return None
        dest_blocks_dev = torch.tensor(
            local_blocks, dtype=torch.int32, device=self.device
        )
        assert self.device is not None
        prebuilt = kv_scatter.prepare_scatter_args(dest_blocks_dev, self.device)
        return kv_scatter.multi_layer_scatter_into(
            device_shards, kv_caches, dest_blocks_dev, prebuilt_args=prebuilt
        )

    def _maybe_enable_kv_scatter(self) -> None:
        """Run the startup smoke test for the multi-layer scatter kernel
        (``kv_scatter``) and flip it on if it passes. Consumer-only. On
        by default; any failure falls back permanently to ``index_put_``
        with a warning. Smoke-tests with a small num_layers; compile for
        the real per-worker num_layers happens on first invocation
        (typically during warmup)."""
        if self.is_producer:
            return
        if not kv_scatter.scatter_available():
            logger.warning(
                "TPUConnectorWorker %s rank%d --> kv_scatter kernel "
                "unavailable; staying on index_put_",
                self.node_id,
                self.tp_rank,
            )
            return
        trailing = tuple(self.shape[1:]) if len(self.shape) > 1 else (128,)
        assert self.device is not None
        ok = kv_scatter.smoke_test_multi_layer_scatter(
            device=self.device,
            num_layers=2,
            num_blocks=4,
            trailing_shape=trailing,
            dtype=self.dtype,
        )
        if ok:
            self._kv_scatter_enabled = True
            logger.info(
                "TPUConnectorWorker %s rank%d --> multi-layer scatter "
                "enabled for insert path",
                self.node_id,
                self.tp_rank,
            )
        else:
            logger.warning(
                "TPUConnectorWorker %s rank%d --> multi-layer scatter "
                "smoke test failed; falling back to index_put_",
                self.node_id,
                self.tp_rank,
            )


class TPURaidenConnectorScheduler(TPUConnectorScheduler):
    """Scheduler half for the opt-in Raiden transfer backend."""

    def __init__(self, vllm_config: "VllmConfig"):
        super().__init__(vllm_config)
        self._send_completion_enabled = send_completion_enabled(vllm_config)
        stage3_consumer = not self.is_producer and _use_raiden_stage3_transport()
        self._stage3_prefix_aware_load_enabled = (
            stage3_consumer and _prefix_aware_load_enabled()
        )
        if (
            stage3_consumer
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
        self._stage3_early_source_release = _stage3_early_source_release_enabled(
            vllm_config
        )
        # Early-released packed sends whose source HBM blocks are free while
        # staging rows remain live on the wire on at least one rank.
        self._stage3_draining_sends: set[str] = set()
        # Latest worker-reported page count queued in Stage-3 pending_sends
        # (awaiting staging rows and still pinning source HBM blocks).
        self._stage3_pending_send_pages: int = 0
        self._stage3_fa_group_index = 0
        self._stage3_transfer_groups: tuple[_Stage3TransferGroup, ...] = ()
        self._stage3_mamba_group_indices: list[int] = []
        self._stage3_mamba_num_speculative_blocks: int = 0
        self._stage3_draft_sliding_window: int | None = None
        self._stage3_draft_prefix_guard: Any = None
        # Decoder: prefill (source) req_id -> the admitted destination
        # req_id.
        self._stage3_active_source_req_ids: dict[str, str] = {}
        # Pipeline producer register-ahead state: the scheduled requests and
        # their per-group block tables as accumulated from scheduler output,
        # the uuids published ahead of the finish and not yet adopted by
        # one, and the uuids every stage must release.
        self._stage3_early_requests: dict[str, Request] = {}
        self._stage3_block_tables: dict[str, list[list[int]]] = {}
        self._stage3_early_sends: dict[str, int] = {}
        self.reqs_to_release: dict[ReqId, int] = {}
        # Get DP rank and TP size from config and stagger kv_port and side_channel_port
        dp_rank = (
            vllm_config.parallel_config.data_parallel_rank
            if vllm_config.parallel_config
            else 0
        )
        tp_size = (
            vllm_config.parallel_config.tensor_parallel_size
            if vllm_config.parallel_config
            else 1
        )
        port_base = dist_utils.get_kv_ports()
        if isinstance(port_base, list):
            self.kv_port = [int(p) + 2 * dp_rank * tp_size for p in port_base]
        else:
            self.kv_port = int(port_base) + 2 * dp_rank * tp_size
        logger.info(
            "TPURaidenConnectorScheduler --> kv_ip=%s | kv_port=%s",
            self.kv_ip,
            self.kv_port,
        )

    def attach_kv_cache_manager(self, kv_cache_manager) -> None:
        """Attach the draft SWA prefix guard when draft_kv_swa_cap is enabled."""
        if self._stage3_draft_sliding_window is None:
            return
        from vllm_torchtpu.offload.draft_swa import attach_draft_swa_prefix_guard

        dcp_size = max(
            1,
            int(self.vllm_config.parallel_config.decode_context_parallel_size or 1),
        )
        logical_block_tokens = int(self.block_size) * dcp_size
        self._stage3_draft_prefix_guard = attach_draft_swa_prefix_guard(
            kv_cache_manager,
            sliding_window=self._stage3_draft_sliding_window,
            logical_block_tokens=logical_block_tokens,
            is_stage3_producer=self.is_producer,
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
        step that completes its prompt.

        Always for a pipeline producer, whose last stage would otherwise
        register several steps late. By TPU_RAIDEN_STAGE3_REGISTER_AHEAD for
        PCP, TP and DP producers: their finish-time registration rides the
        step after the finish response, and under async scheduling that
        step first waits for the next batch's forward (and, with a drafter,
        for every KV write) before it registers, so the consumer's load
        parks on the deferred-submit path for a whole prefill step. GLM,
        DSv4 and Kimi-K3 producers keep finish-time registration."""
        return (
            self.is_producer
            and _use_raiden_stage3_transport()
            and not _use_raiden_glm_admission()
            and not _use_raiden_dsv4_admission()
            and not _uses_tp_stage3_source(self.vllm_config)
            and (
                _engine_is_pipeline(self.vllm_config)
                or dist_utils.get_stage3_register_ahead_enabled()
            )
        )

    def on_new_request(self, request: "Request") -> None:
        """Truncates the P-side prompt at admission, ahead of the scheduler's
        prefix-cache lookup. The lookup caps its hit at num_tokens - 1 of
        whatever length it sees, so shortening the prompt any later can leave
        zero new tokens to schedule."""
        if (
            self.is_producer
            and _use_raiden_stage3_transport()
            and self._stage3_truncates_prompt()
        ):
            self._maybe_truncate_prompt_for_handoff(request)
        self._admit_kv_transfer_params(request)

    def _validate_load_params(
        self, request: "Request", params: dict[str, Any]
    ) -> str | None:
        if not _use_raiden_stage3_transport():
            return super()._validate_load_params(request, params)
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
        # GLM (under DCP) and MiniMax M3 route tokens to ranks by the producer's
        # configured destination TP/DCP/interleave geometry, so both sides must
        # match this engine's own.
        glm_dcp = _use_raiden_glm_admission() and (
            dcp_size > 1 or (_as_int(params.get("dst_dcp_size")) or 1) > 1
        )
        minimax = _use_raiden_minimax_admission()
        if glm_dcp or minimax:
            label = "GLM" if glm_dcp else "MiniMax M3"
            check_interleave = glm_dcp or dcp_size > 1
            interleave_size = int(
                self.vllm_config.parallel_config.cp_kv_cache_interleave_size
            )
            if (
                _as_int(params.get("dst_tp_size")) != tp_size
                or _as_int(params.get("dst_dcp_size")) != dcp_size
                or (
                    check_interleave
                    and _as_int(params.get("dst_interleave_size")) != interleave_size
                )
            ):
                return (
                    f"Stage-3 {label} metadata requires the producer's destination "
                    "TP/DCP/interleave geometry to match this engine: "
                    f"dst_tp_size={params.get('dst_tp_size')!r}, "
                    f"dst_dcp_size={params.get('dst_dcp_size')!r}, "
                    f"dst_interleave_size={params.get('dst_interleave_size')!r}; "
                    f"engine tp={tp_size}, dcp={dcp_size}, "
                    f"interleave={interleave_size}"
                )
        raw_slice_pages = params.get("stage3_slice_pages")
        if raw_slice_pages is not None:
            parsed_slice_pages = _as_int(raw_slice_pages)
            if parsed_slice_pages is None or parsed_slice_pages < 0:
                return (
                    "Stage-3 stage3_slice_pages must be a non-negative integer, "
                    f"got {raw_slice_pages!r}"
                )
            params["stage3_slice_pages"] = parsed_slice_pages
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
        if _use_raiden_stage3_transport():
            # Release the prefill's pinned registration when the
            # params still identify it, unless another admitted request
            # owns that source.
            source_req_id = _as_str(params.get("req_id"))
            owner = self._stage3_active_source_req_ids.get(source_req_id or "")
            if owner is None or owner == request.request_id:
                self._enqueue_stage3_release(request)
        super()._reject_kv_transfer_params(request, params, reason)

    def get_num_new_matched_tokens(
        self,
        request: "Request",
        num_computed_tokens: int,
    ) -> tuple[int, bool]:
        if not self._admit_kv_transfer_params(request) or cast(
            dict[str, Any], request.kv_transfer_params
        ).get("_remote_kv_processed"):
            return 0, False

        assert num_computed_tokens % self.block_size == 0
        if _use_raiden_stage3_transport():
            # Unlike the legacy equal-page pull, the controller planner has a
            # byte-precise partial-tail entry. The producer's scheduler-owned
            # num_computed_tokens is the transfer extent: in the deployed
            # proxy's one-token-prefill flow this can be prompt_tokens - 1.
            # Do not replace it with prompt length here.
            assert request.kv_transfer_params is not None
            transfer_tokens = request.kv_transfer_params["num_tokens"]
            count = max(transfer_tokens - num_computed_tokens, 0)
            if count > 0 and dist_utils.get_raiden_inline_load():
                return count, False
            return count, count > 0

        assert request.prompt_token_ids is not None
        rounded_num_prompt_tokens = round_down(
            len(request.prompt_token_ids), self.block_size
        )
        count = max(rounded_num_prompt_tokens - num_computed_tokens, 0)
        if count > 0:
            if dist_utils.get_raiden_inline_load():
                total_external_tokens = num_computed_tokens + count
                if total_external_tokens >= len(request.prompt_token_ids):
                    count = max(count - 1, 0)
                logger.info(
                    "TPURaidenConnectorScheduler inline load req_id=%s "
                    "external_tokens=%d",
                    request.request_id,
                    count,
                )
                return count, False
            return count, True
        return 0, False

    def update_state_after_alloc(
        self, request: "Request", blocks: "KVCacheBlocks", num_external_tokens: int
    ):
        if self._stage3_register_ahead_enabled():
            self._stage3_early_requests[request.request_id] = request
        if not self._admit_kv_transfer_params(request):
            return

        params = request.kv_transfer_params
        assert params is not None
        if _use_raiden_stage3_transport():
            if params.get("_remote_kv_processed"):
                return
            self._update_stage3_state_after_alloc(request, blocks, num_external_tokens)
            return
        if num_external_tokens > 0:
            # D must pull the WHOLE prefill payload: P publishes it under one
            # uuid with no partial-pull, so load into every allocated block.
            local_block_ids = blocks.get_block_ids()[0]
            if not local_block_ids:
                self.reqs_to_load[request.request_id] = LoadMeta(
                    uuid=params["uuid"],
                    local_block_ids=None,
                    remote_block_ids=None,
                    remote_host=params["remote_host"],
                    remote_port=params["remote_port"],
                )
                params["_remote_kv_processed"] = True
                logger.info(
                    "TPURaidenConnectorScheduler prefix hit req_id=%s "
                    "releases remote send uuid=%s",
                    request.request_id,
                    params["uuid"],
                )
                return

            remote_block_ids = params["remote_block_ids"]
            if len(local_block_ids) > len(remote_block_ids):
                self._fail_load(
                    request,
                    local_block_ids,
                    "TPURaidenConnector cannot pull more local blocks than "
                    "the producer published: "
                    f"local={len(local_block_ids)} remote="
                    f"{len(remote_block_ids)}",
                )
                return
            remote_block_ids = remote_block_ids[-len(local_block_ids) :]
            self.reqs_to_load[request.request_id] = LoadMeta(
                uuid=params["uuid"],
                local_block_ids=local_block_ids,
                remote_block_ids=remote_block_ids,
                remote_host=params["remote_host"],
                remote_port=params["remote_port"],
            )
        else:
            # If num_external_tokens is 0, we don't need to pull any data through
            # this connector (either due to a full local cache hit, or because
            # another MultiConnector child owns the load). But the producer
            # (prefill node) doesn't know that: it has the prefill KV blocks
            # registered under this uuid and keeps them pinned until they are
            # pulled or p2p_wait_pull_timeout expires. So we still enqueue an
            # empty read (LoadMeta with no block ids), which the worker turns
            # into a "release now" signal to the producer instead of a pull.
            # TODO: Remove this branch once the producer releases
            # unpulled sends by another path (e.g. a direct scheduler-side
            # release, or the unified Raiden connector); otherwise its blocks
            # stay pinned until p2p_wait_pull_timeout.
            self.reqs_to_load[request.request_id] = LoadMeta(
                uuid=params["uuid"],
                local_block_ids=None,
                remote_block_ids=None,
                remote_host=params["remote_host"],
                remote_port=params["remote_port"],
                report_completion=False,
            )
            logger.info(
                "TPURaidenConnectorScheduler no-load release req_id=%s uuid=%s",
                request.request_id,
                params["uuid"],
            )
        params["_remote_kv_processed"] = True
        logger.info(
            "TPURaidenConnectorScheduler update_state_after_alloc --> reqs_to_load=%s",
            self.reqs_to_load,
        )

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
        self.reqs_to_load[request.request_id] = _Stage3LoadMeta(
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
            stage3_slice_pages=_as_int(params.get("stage3_slice_pages")) or 0,
        )
        if (
            self._stage3_draft_sliding_window is not None
            and self._stage3_draft_prefix_guard is not None
        ):
            from vllm_torchtpu.offload.draft_swa import (
                draft_swa_stage3_transfer_plan,
            )

            plan = draft_swa_stage3_transfer_plan(
                num_tokens=num_tokens,
                skip_tokens=skip_tokens,
                sliding_window=self._stage3_draft_sliding_window,
                logical_block_tokens=logical_block_tokens,
            )
            if plan.target_only_local_count > 0:
                self._stage3_draft_prefix_guard.mark_draft_missing(
                    local_block_ids[: plan.target_only_local_count]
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
        if _use_raiden_stage3_transport():
            self.reqs_to_load[request.request_id] = _Stage3LoadMeta(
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
                stage3_slice_pages=_as_int(params.get("stage3_slice_pages")) or 0,
            )
        else:
            self.reqs_to_load[request.request_id] = LoadMeta(
                uuid=params["uuid"],
                local_block_ids=list(local_block_ids),
                remote_block_ids=None,
                remote_host=params["remote_host"],
                remote_port=params["remote_port"],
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
        self.reqs_to_load[request.request_id] = _Stage3LoadMeta(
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
            stage3_slice_pages=_as_int(params.get("stage3_slice_pages")) or 0,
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
        meta = super().build_connector_meta(scheduler_output)
        if self.reqs_to_release:
            meta.reqs_to_release, self.reqs_to_release = self.reqs_to_release, {}
        guard = self._stage3_draft_prefix_guard
        if (
            guard is not None
            and guard.hbm_slot_dir is not None
            and not guard.hbm_slot_dir.offload_transport_active
        ):
            meta.draft_hbm_slot_updates = guard.hbm_slot_dir.take_slot_updates()
        return meta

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
        workers accumulate theirs: a new request's table is taken whole, a
        cached request appends its new blocks per group, and a resumed
        request replaces its table.
        """
        for req_id in scheduler_output.preempted_req_ids or ():
            self._stage3_block_tables.pop(req_id, None)
            uuid = self._stage3_early_sends.pop(req_id, None)
            if uuid is not None:
                self._stage3_finished_sends.pop(req_id, None)
                self.reqs_to_release[req_id] = uuid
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
            if req_id in cached.resumed_req_ids:
                tables[req_id] = [
                    list(group_ids) for group_ids in (new_block_ids or ())
                ]
            elif new_block_ids is not None and req_id in tables:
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

    def request_finished(
        self,
        request: "Request",
        block_ids: list[int],
        mamba_block_ids: list[list[int]] | None = None,
        group_block_ids: list[list[int]] | None = None,
    ) -> tuple[bool, dict[str, Any] | None]:
        if not _use_raiden_stage3_transport():
            return super().request_finished(request, block_ids)
        req_id = request.request_id
        early_uuid = self._stage3_early_sends.get(req_id)
        self._stage3_early_requests.pop(req_id, None)
        self._stage3_block_tables.pop(req_id, None)
        delay_free_blocks, params = self._request_finished_stage3(
            request, block_ids, mamba_block_ids, group_block_ids
        )
        self._stage3_early_sends.pop(req_id, None)
        if early_uuid is not None and (params or {}).get("uuid") != early_uuid:
            # The finish did not adopt the send published ahead of it: drop
            # that dedup record and have every stage release the uuid.
            record = self._stage3_finished_sends.get(req_id)
            if record is not None and record[0] == early_uuid:
                del self._stage3_finished_sends[req_id]
            self.reqs_to_release[req_id] = early_uuid
        return delay_free_blocks, params

    def _request_finished_stage3(
        self,
        request: "Request",
        block_ids: list[int],
        mamba_block_ids: list[list[int]] | None,
        group_block_ids: list[list[int]] | None,
    ) -> tuple[bool, dict[str, Any] | None]:
        if not self.is_producer:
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
                logger.error(
                    "Conflicting duplicate Stage-3 request finish for "
                    "req_id=%s; keeping the first registration uuid=%d",
                    request.request_id,
                    uuid,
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
        slice_pages = int(tpu_envs.TPU_RAIDEN_STAGE3_SLICE_PAGES)
        if slice_pages > 0 and pd_staging_rows(self.vllm_config) > 0:
            params["stage3_slice_pages"] = slice_pages
        if (_use_raiden_glm_admission() or _use_raiden_minimax_admission()) and params[
            "dst_dcp_size"
        ] > 1:
            params["dst_interleave_size"] = _raiden_dst_interleave_tokens(
                self.vllm_config
            )
        self._stage3_finished_sends[request.request_id] = (
            uuid,
            normalized_ids,
            num_tokens,
            dict(params),
        )
        logger.info(
            "TPURaidenConnectorScheduler Stage-3 send req_id=%s uuid=%d "
            "num_tokens=%d source_pages=%d source_controller=%s",
            request.request_id,
            uuid,
            num_tokens,
            len(normalized_ids),
            controller_address,
        )
        return True, params

    def has_pending_push_work(self) -> bool:
        return bool(self._stage3_draining_sends)

    @property
    def stage3_send_backpressure_supported(self) -> bool:
        return bool(self.is_producer and self._stage3_early_source_release)

    def stage3_pending_send_pages(self) -> int:
        if not self.stage3_send_backpressure_supported:
            return 0
        return self._stage3_pending_send_pages

    def update_connector_output(self, connector_output: Any) -> None:
        finished = set(connector_output.finished_sending or ())
        if self._stage3_early_source_release:
            worker_meta = (
                connector_output.kv_connector_worker_meta
                if isinstance(connector_output, KVConnectorOutput)
                else None
            )
            if isinstance(worker_meta, _PackedStage3WirePending):
                self._stage3_pending_send_pages = int(worker_meta.pending_send_pages)
                candidates = self._stage3_draining_sends | finished
                for req_id in candidates - worker_meta.live:
                    self._stage3_finished_sends.pop(req_id, None)
                self._stage3_draining_sends = candidates & worker_meta.live
                return
        for req_id in finished:
            self._stage3_finished_sends.pop(req_id, None)

    def get_finished_count(self) -> int:
        if not _use_raiden_stage3_transport():
            # Preserve the legacy connector's model-runner-world aggregation.
            return 0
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
    """Worker-side integration for the opt-in Raiden transfer backend.

    Python owns vLLM request metadata only. Raiden C++ owns host slots, D2H,
    H2H, H2D, readiness, and completion state.
    """

    is_producer: bool = False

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
        self.node_id = dist_utils.get_node_id()
        self.tp_rank: int = get_tensor_model_parallel_rank()
        self.tp_size = get_tensor_model_parallel_world_size()
        self.dp_rank: int = (
            vllm_config.parallel_config.data_parallel_rank
            if vllm_config.parallel_config
            else 0
        )
        self.host_ip = dist_utils.get_host_ip()
        self.kv_transfer_port = int(dist_utils.get_kv_transfer_port()) + (
            2 * self.dp_rank * self.tp_size
        )
        self._raiden_transfer_engine: KVCacheManager | None = None
        self.named_kv_caches: dict[str, Any] | None = None
        self._raiden_admission_summary: dict[str, Any] | None = None
        self._raiden_manifest: Any | None = None
        self._raiden_layout_fingerprint: str | None = None
        self._raiden_layout_fingerprint_payload: dict[str, Any] | None = None
        self._raiden_controller_facade: Any | None = None
        self._raiden_controller_address: str | None = None
        # In-engine store hosting: set only on the engine's rank-0 worker.
        self._reshard_store: Any | None = None
        self._raiden_work_unit: Any | None = None
        # Producer request registrations are retained until Raiden itself
        # reports done_sending. Consumer submissions are keyed by UUID so a
        # duplicate connector-metadata delivery cannot launch a second plan.
        self._stage3_registered_sends: dict[str, _Stage3RegisteredSend] = {}
        self._stage3_terminal_sends: dict[str, _Stage3RegisteredSend] = {}
        self._stage3_terminal_cleanup: dict[str, bool] = {}
        self._stage3_reported_sends: set[str] = set()
        self._stage3_early_source_release = _stage3_early_source_release_enabled(
            vllm_config
        )
        self._stage3_submitted_loads: dict[str, int] = {}
        self._stage3_submitted_load_tokens: dict[str, int] = {}
        self._stage3_submitted_load_metas: dict[str, _Stage3LoadMeta] = {}
        self._stage3_load_start_times: dict[str, float] = {}
        self._legacy_registered_sends: set[str] = set()
        self._legacy_submitted_loads: set[str] = set()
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
        # Multi-slice packed Stage-3 producer aggregation (empty when N <= T).
        self._stage3_send_slices: dict[str, set[str]] = {}
        self._stage3_send_slice_to_base: dict[str, str] = {}
        self._stage3_send_slice_outcomes: dict[str, dict[str, str]] = {}
        # Multi-slice packed Stage-3 consumer aggregation (empty when N <= T).
        self._stage3_recv_slices: dict[str, set[str]] = {}
        self._stage3_recv_slice_to_base: dict[str, str] = {}
        self._stage3_recv_slice_outcomes: dict[str, dict[str, str]] = {}
        # req_id -> timestamp (Unix seconds) when armed or last status-probed.
        self._stage3_status_probe_at: dict[str, float] = {}
        # Registered sibling slices already given an immediate post-sibling probe.
        self._stage3_sibling_fast_probed: set[str] = set()
        # Queued packed pending sends -> armed/last status-probed timestamp.
        self._stage3_pending_probe_at: dict[str, float] = {}
        self._stage3_pending_sibling_fast_probed: set[str] = set()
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
        # Loads parked for per-step re-attempt while their producer
        # request-block registrations are in flight (_Stage3PendingSubmit).
        self._stage3_pending_submits: dict[str, _Stage3PendingSubmit] = {}
        # Packed-mode deferred retry metadata preserved across row release and
        # re-dispatch:
        # req_id -> (defer_deadline, first_attempt_s, wait_logged, retry_count).
        self._stage3_packed_retry_state: dict[str, tuple[float, float, bool, int]] = {}
        # Keyed caches for immutable Stage-3 RaidenId work-unit lists.
        self._stage3_dst_units_cache_key: Any = None
        self._stage3_dst_units_cache: tuple[Any, Any, Any, list[Any]] | None = None
        self._stage3_src_units_cache: dict[Any, tuple[Any, Any, Any, list[Any]]] = {}
        self._stage3_all_gather = ShmObjectAllGather()
        # Leader-staged packed loads to release and re-queue in lockstep on the
        # next _sync_stage3_tp_submit_states broadcast:
        # req_id -> (not_before_unix_s, defer_deadline_unix_s).
        self._stage3_packed_deferred_requeue: dict[str, tuple[float, float]] = {}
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
        self._stage3_cancel_queue: queue.Queue = queue.Queue()
        self._stage3_submit_lock = threading.Lock()
        self._stage3_submit_outcomes: list[_Stage3SubmitOutcome] = []
        self._stage3_unreachable_sources: dict[str, float] = {}
        self._stage3_submit_threads: list[threading.Thread] = []
        self._stage3_cancel_thread: threading.Thread | None = None
        # A queued/running RPC retains its destination blocks until its actual
        # outcome is drained. Enqueue age cannot prove that it will not arm a
        # receiver later. Native terminals arriving first are parked here.
        self._stage3_inflight_submits: set[str] = set()
        self._stage3_deferred_native_failures: dict[str, bool] = {}
        self._stage3_failed_send_quarantine: set[str] = set()
        self._done_sending: set[str] = set()
        self._done_recving: set[str] = set()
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
        # Model-agnostic 1-storage packed Stage-3 staging controller (active
        # when an admitted multi-pool model enables packed staging rows).
        self._stage3_packed: PackedStage3StagingController | None = None
        # Set when overlap_stage3_load_drain() has drained the packed load
        # queue in the current step, so get_finished() skips its own drain.
        self._stage3_load_drained_this_step = False
        self._stage3_raw_manifest: Any = None
        self._stage3_draft_sliding_window: int | None = None
        kv_transfer_config = vllm_config.kv_transfer_config
        self._stage3_fail_uncertain_loads_early = (
            kv_transfer_config is not None
            and getattr(kv_transfer_config, "kv_load_failure_policy", None) == "fail"
            and not dist_utils.get_raiden_inline_load()
        )
        self.transfer_stats = TpuKVConnectorStats()
        dist_utils.configure_raiden_telemetry()
        logger.info(
            "TPURaidenConnectorWorker --> init | ip=%s | base_port=%s | "
            "is_producer=%s | node_id=%s | tp_rank=%d | tp_size=%d | dp_rank=%d",
            self.host_ip,
            self.kv_transfer_port,
            self.is_producer,
            self.node_id,
            self.tp_rank,
            self.tp_size,
            self.dp_rank,
        )

    def _get_raiden_stats(self):
        # Get metrics from raiden library
        try:
            telemetry = dist_utils.get_raiden_telemetry_module()
            raiden_samples = {}
            if telemetry is not None:
                if hasattr(telemetry, "get_and_reset_metric_samples"):
                    raiden_samples = telemetry.get_and_reset_metric_samples()

                for metric_name, values in raiden_samples.items():
                    if metric_name not in self.transfer_stats.data:
                        self.transfer_stats.data[metric_name] = []
                    self.transfer_stats.data[metric_name].extend(values)
        except Exception as e:
            logger.warning("Failed to collect TPU Raiden C++ telemetry: %s", e)

    def get_kv_connector_stats(self) -> KVConnectorStats | None:
        self._get_raiden_stats()

        # Instrument corresponding queue lengths
        if self.tp_rank == 0:
            if self.is_producer:
                prefill_queue_len = (
                    len(self._stage3_registered_sends)
                    + (
                        self._stage3_packed.num_pending_sends
                        if self._stage3_packed is not None
                        else 0
                    )
                    if self._raiden_stage3_enabled()
                    else len(self._legacy_registered_sends)
                )
                self.transfer_stats.record_prefill_queue_length(prefill_queue_len)
            else:
                decode_queue_len = (
                    sum(
                        1
                        for req_id in self._stage3_submitted_loads
                        if req_id not in self._stage3_recv_slice_to_base
                        and req_id not in self._stage3_terminal_loads
                    )
                    if self._raiden_stage3_enabled()
                    else len(self._legacy_submitted_loads)
                )
                self.transfer_stats.record_decode_queue_length(decode_queue_len)

        if not self.transfer_stats.is_empty():
            return self.transfer_stats.clone_and_reset()
        return None

    def register_runner(self, runner: "TPUModelRunner") -> None:
        self.runner = runner
        manager_enabled = bool(tpu_envs.TPU_USE_RAIDEN_KV_CACHE_MANAGER)
        qwen_admission = manager_enabled and tpu_envs.TPU_RAIDEN_QWEN35_ADMISSION
        kimi_admission = manager_enabled and tpu_envs.TPU_RAIDEN_KIMIK3_ADMISSION
        glm_admission = _use_raiden_glm_admission()
        dsv4_admission = _use_raiden_dsv4_admission()
        minimax_admission = _use_raiden_minimax_admission()
        selected = [
            name
            for name, enabled in (
                ("TPU_RAIDEN_QWEN35_ADMISSION", qwen_admission),
                ("TPU_RAIDEN_KIMIK3_ADMISSION", kimi_admission),
                ("TPU_RAIDEN_GLM_ADMISSION", glm_admission),
                ("TPU_RAIDEN_DSV4_ADMISSION", dsv4_admission),
                ("TPU_RAIDEN_MINIMAX_ADMISSION", minimax_admission),
            )
            if enabled
        ]
        if len(selected) > 1:
            raise RuntimeError(f"{' and '.join(selected)} are mutually exclusive")
        if self._raiden_stage3_enabled() and not selected:
            raise RuntimeError(
                "TPU_KV_RESHARD_TRANSPORT=raiden requires explicit pool "
                "admission (TPU_USE_RAIDEN_KV_CACHE_MANAGER=1 and one of "
                "TPU_RAIDEN_QWEN35_ADMISSION=1, TPU_RAIDEN_KIMIK3_ADMISSION=1, "
                "TPU_RAIDEN_GLM_ADMISSION=1, TPU_RAIDEN_DSV4_ADMISSION=1 or "
                "TPU_RAIDEN_MINIMAX_ADMISSION=1)"
            )
        if kimi_admission and not self._stage3_kimi:
            raise ValueError(
                "TPU_RAIDEN_KIMIK3_ADMISSION requires "
                "KimiK3ForConditionalGeneration or "
                "KimiLinearForCausalLM"
            )
        if kimi_admission and _use_per_layer_pool_tags():
            raise ValueError("Kimi K3 does not support TPU_RAIDEN_POOL_TAGS_PER_LAYER")
        if self._stage3_kimi and (
            qwen_admission or glm_admission or dsv4_admission or minimax_admission
        ):
            raise ValueError(
                "Kimi K3 requires TPU_RAIDEN_KIMIK3_ADMISSION=1; "
                "Qwen, GLM, DSv4 and MiniMax admission cannot admit Kimi"
            )
        if (packed_rows := pd_staging_rows(self.vllm_config)) and not minimax_admission:
            raise ValueError(
                f"packed_staging_rows={packed_rows} currently requires "
                "TPU_RAIDEN_MINIMAX_ADMISSION=1"
            )
        if qwen_admission or kimi_admission:
            self._admit_raiden_hybrid_kv_cache(runner)
            return
        if glm_admission:
            self._admit_raiden_glm_kv_cache(runner)
            return
        if dsv4_admission:
            self._admit_raiden_dsv4_kv_cache(runner)
            return
        if minimax_admission:
            self._admit_raiden_minimax_kv_cache(runner)
            return
        self._ensure_raiden_transfer_engine()

    @staticmethod
    def _raiden_stage3_enabled() -> bool:
        return _use_raiden_stage3_transport()

    def _admit_raiden_hybrid_kv_cache(self, runner: "TPUModelRunner") -> None:
        """Construct the Raiden engine over the model's hybrid pools."""
        if self._raiden_transfer_engine is not None:
            return

        stage3_enabled = self._raiden_stage3_enabled()
        topology = self._raiden_hybrid_admission_topology()
        head_geometry = None if self._stage3_kimi else self._gdn_head_geometry()
        if stage3_enabled and self.is_producer and head_geometry is not None:
            self._validate_gdn_transfer_geometry(head_geometry)
            _raiden_dst_dcp_size(self.vllm_config)
        controller_address = ""
        if stage3_enabled:
            self._maybe_host_reshard_store()
            controller_address = _resolved_reshard_controller_address(self.dp_rank)
            if not controller_address:
                raise ValueError(
                    "TPU_RAIDEN_CONTROLLER_ADDRESS is required when "
                    "TPU_KV_RESHARD_TRANSPORT=raiden"
                )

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
        if stage3_enabled:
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
        engine = self._construct_raiden_transfer_engine(storages, num_slots=1)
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

        if stage3_enabled:
            logger.info(
                "TPURaidenConnectorWorker rank%d --> "
                "registering stage3 work unit with %s",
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

    def _admit_raiden_glm_kv_cache(self, runner: "TPUModelRunner") -> None:
        """Constructs Raiden engine over the GLM MLA cache classes
        (MLA latent + DSA indexer)."""
        if self._raiden_transfer_engine is not None:
            return
        if not self._raiden_stage3_enabled():
            raise RuntimeError(
                "TPU_RAIDEN_GLM_ADMISSION requires TPU_KV_RESHARD_TRANSPORT=raiden"
            )
        self._maybe_host_reshard_store()
        controller_address = _resolved_reshard_controller_address(self.dp_rank)
        if not controller_address:
            raise ValueError(
                "TPU_RAIDEN_CONTROLLER_ADDRESS is required when "
                "TPU_KV_RESHARD_TRANSPORT=raiden"
            )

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

        manifest = rpm.build_glm_mla_pool_manifest(
            named_kv_caches=named_kv_caches,
            raw_tensors=raw_tensors,
            block_size_tokens=int(self.vllm_config.cache_config.block_size),
            per_layer_tags=_use_per_layer_pool_tags(),
        )
        rpm.verify_storage_binding(
            manifest=manifest,
            named_kv_caches=named_kv_caches,
            raw_tensors=raw_tensors,
        )
        rpm.materialize_storages(manifest)

        storages = list(manifest.storages)
        engine = self._construct_raiden_transfer_engine(storages, num_slots=1)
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
        if self.is_producer:
            if dp_size != 1:
                raise ValueError(
                    f"{supported}; got producer "
                    f"tensor_parallel_size={tp_size}, "
                    f"data_parallel_size={dp_size}"
                )
            if int(parallel_config.decode_context_parallel_size) > 1:
                return self._glm_dcp_producer_topology(supported)
            if _raiden_dst_dcp_size(self.vllm_config) > 1:
                self._validate_glm_dcp_destination(supported)
            return f"tp{tp_size}_prefill"
        dcp_size = int(parallel_config.decode_context_parallel_size or 1)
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

    def _admit_raiden_minimax_kv_cache(self, runner: "TPUModelRunner") -> None:
        """Construct Raiden engine over MiniMax M3 heterogeneous KV caches."""
        if self._raiden_transfer_engine is not None:
            return
        if not self._raiden_stage3_enabled():
            raise RuntimeError(
                "TPU_RAIDEN_MINIMAX_ADMISSION requires TPU_KV_RESHARD_TRANSPORT=raiden"
            )
        from vllm_torchtpu.distributed.kv_transfer.raiden import pool_manifest as rpm

        if not _is_minimax_m3(self.vllm_config):
            raise ValueError(
                "TPU_RAIDEN_MINIMAX_ADMISSION requires MiniMaxM3Sparse architecture"
            )
        if _use_per_layer_pool_tags():
            raise ValueError(
                "MiniMax M3 symmetric Stage-3 admission does not use "
                "TPU_RAIDEN_POOL_TAGS_PER_LAYER"
            )
        self._maybe_host_reshard_store()
        controller_address = _resolved_reshard_controller_address(self.dp_rank)
        if not controller_address:
            raise ValueError(
                "TPU_RAIDEN_CONTROLLER_ADDRESS is required when "
                "TPU_KV_RESHARD_TRANSPORT=raiden"
            )

        topology = self._raiden_minimax_admission_topology()
        role = "kv_producer" if self.is_producer else "kv_consumer"
        named_kv_caches = self.named_kv_caches
        if not named_kv_caches:
            raise ValueError(
                "Raiden pool admission requires "
                "register_kv_caches() before register_runner()"
            )
        raw_tensors = tuple(runner.kv_cache_raw_tensors or ())

        from vllm_torchtpu.offload.draft_swa import parse_draft_kv_hbm_slots

        compact_draft_slots = parse_draft_kv_hbm_slots()
        raw_manifest = rpm.build_minimax_m3_pool_manifest(
            named_kv_caches=named_kv_caches,
            raw_tensors=raw_tensors,
            block_size_tokens=int(self.vllm_config.cache_config.block_size),
            allow_compact_draft=compact_draft_slots > 0,
        )
        rpm.verify_storage_binding(
            manifest=raw_manifest,
            named_kv_caches=named_kv_caches,
            raw_tensors=raw_tensors,
        )
        rpm.materialize_storages(raw_manifest)

        draft_swa = pd_draft_kv_swa_cap(self.vllm_config)
        draft_window: int | None = None
        if draft_swa:
            from vllm_torchtpu.distributed.kv_transfer.raiden.tags import (
                TAG_MM3_DRAFT,
                class_tag,
            )
            from vllm_torchtpu.offload.draft_swa import (
                resolve_draft_swa_window,
            )

            if runner.kv_cache_config is None:
                raise RuntimeError(
                    "MiniMax Stage-3 draft_kv_swa_cap requires runner.kv_cache_config"
                )
            draft_window = resolve_draft_swa_window(
                self.vllm_config, runner.kv_cache_config
            )
            if draft_window is None:
                raise ValueError(
                    "TPURaidenConnector: draft_kv_swa_cap requires "
                    "all-sliding-window drafter KV layers with a positive "
                    "sliding_window"
                )
            if not any(
                class_tag(pool.tag) == TAG_MM3_DRAFT for pool in raw_manifest.pools
            ):
                raise ValueError(
                    "TPURaidenConnector: draft_kv_swa_cap found no mm3.draft pools"
                )
        self._stage3_draft_sliding_window = draft_window

        packed_rows = pd_staging_rows(self.vllm_config)
        if compact_draft_slots > 0 and (packed_rows <= 0 or not draft_swa):
            raise ValueError(
                "TPU_RAIDEN_DRAFT_KV_HBM_SLOTS > 0 requires Stage-3 "
                "packed_staging_rows > 0 and draft_kv_swa_cap=true "
                f"(got packed_staging_rows={packed_rows}, draft_swa={draft_swa})"
            )
        if packed_rows > 0:
            from vllm_torchtpu.distributed.kv_transfer.raiden.tags import (
                TAG_MM3_DRAFT,
                class_tag,
            )
            from vllm_torchtpu.offload.draft_swa import draft_swa_max_tail_blocks
            from vllm_torchtpu.offload.raiden_staging import (
                STAGING_LANES,
                StagingBuffer,
                StagingRows,
                kv_cache_config_leaves,
                layout_from_tensors,
                stage3_wire_dma,
            )

            max_req_blocks = int(self._max_request_blocks())
            slice_pages = int(tpu_envs.TPU_RAIDEN_STAGE3_SLICE_PAGES)
            required_rows = (
                min(max_req_blocks, slice_pages) if slice_pages > 0 else max_req_blocks
            )
            if packed_rows < required_rows:
                raise ValueError(
                    f"packed_staging_rows ({packed_rows}) must be "
                    f">= required_rows ({required_rows}; "
                    f"max_request_blocks={max_req_blocks}, "
                    f"stage3_slice_pages={slice_pages})"
                )
            num_blocks = int(raw_manifest.pools[0].num_blocks)
            wire_dma = stage3_wire_dma()
            if runner.kv_cache_config is None:
                raise RuntimeError(
                    "Packed Stage-3 staging requires runner.kv_cache_config "
                    "to verify HBM budget reservation"
                )
            leaves = kv_cache_config_leaves(runner.kv_cache_config)
            if draft_swa:
                assert draft_window is not None
                page_tokens = int(self.vllm_config.cache_config.block_size)
                dcp_size = max(
                    1,
                    int(
                        self.vllm_config.parallel_config.decode_context_parallel_size
                        or 1
                    ),
                )
                draft_rows = pd_draft_staging_rows(self.vllm_config, leaves)
                min_draft_rows = draft_swa_max_tail_blocks(
                    draft_window, page_tokens * dcp_size
                )
                if draft_rows < min_draft_rows:
                    raise ValueError(
                        f"draft_packed_staging_rows ({draft_rows}) must be >= "
                        f"max SWA draft tail blocks ({min_draft_rows})"
                    )
                if slice_pages > 0 and slice_pages < min_draft_rows:
                    raise ValueError(
                        f"TPU_RAIDEN_STAGE3_SLICE_PAGES ({slice_pages}) must be "
                        f">= max SWA draft tail blocks ({min_draft_rows})"
                    )
                target_raw_pools = [
                    raw_manifest.storages[pool.storage_index]
                    for pool in raw_manifest.pools
                    if class_tag(pool.tag) != TAG_MM3_DRAFT
                ]
                draft_raw_pools = [
                    raw_manifest.storages[pool.storage_index]
                    for pool in raw_manifest.pools
                    if class_tag(pool.tag) == TAG_MM3_DRAFT
                ]
                target_num_blocks = int(
                    next(
                        pool.num_blocks
                        for pool in raw_manifest.pools
                        if class_tag(pool.tag) != TAG_MM3_DRAFT
                    )
                )
                draft_num_blocks = int(
                    next(
                        pool.num_blocks
                        for pool in raw_manifest.pools
                        if class_tag(pool.tag) == TAG_MM3_DRAFT
                    )
                )
                target_layout = layout_from_tensors(
                    target_raw_pools,
                    target_num_blocks,
                    packed_rows,
                    dma=wire_dma,
                    wide=wire_dma or None,
                )
                draft_layout = layout_from_tensors(
                    draft_raw_pools,
                    draft_num_blocks,
                    draft_rows,
                    dma=wire_dma,
                    wide=wire_dma or None,
                )
                if wire_dma and (not target_layout.dma or not draft_layout.dma):
                    raise RuntimeError(
                        "stage3_wire_dma: the Stage-3 split target/draft KV arrays "
                        "have no DMA placement (see the staging-path log line)"
                    )
                allocated = (
                    target_layout.rows * target_layout.row_bytes
                    + draft_layout.rows * draft_layout.row_bytes
                )
                reserved = packed_staging_hbm_reserve_from_leaves(
                    packed_rows,
                    leaves,
                    draft_kv_swa_cap=True,
                    draft_rows=draft_rows,
                )
                if allocated > reserved:
                    raise RuntimeError(
                        "Packed Stage-3 split staging rows take "
                        f"{allocated} bytes of HBM but the KV cache budget reserved "
                        f"{reserved}; the rows would be uncounted"
                    )
                target_staging = StagingBuffer(
                    target_raw_pools,
                    num_blocks=target_num_blocks,
                    rows=packed_rows,
                    device=target_raw_pools[0].device,
                    dma=wire_dma,
                    wide=wire_dma or None,
                )
                draft_staging = StagingBuffer(
                    draft_raw_pools,
                    num_blocks=draft_num_blocks,
                    rows=draft_rows,
                    device=draft_raw_pools[0].device,
                    dma=wire_dma,
                    wide=wire_dma or None,
                )
                with torch.no_grad():
                    target_staging.precompile(max_pairs=PACKED_STAGE3_CHUNK_MAX)
                    draft_staging.precompile(
                        max_pairs=min(draft_rows, PACKED_STAGE3_CHUNK_MAX)
                    )
                synchronize_tensors(
                    [
                        target_staging.tensor,
                        draft_staging.tensor,
                        *target_raw_pools,
                        *draft_raw_pools,
                    ],
                    wait=True,
                )
                manifest = rpm.build_multi_packed_pool_manifest(
                    [
                        (
                            rpm.TAG_MM3_PACKED,
                            "minimax_m3.packed_staging",
                            target_staging.tensor.view(
                                packed_rows,
                                target_staging.row_bytes // STAGING_LANES,
                                STAGING_LANES,
                            ),
                            packed_rows,
                            target_staging.row_bytes,
                        ),
                        (
                            rpm.TAG_MM3_DRAFT_PACKED,
                            "minimax_m3.draft_packed_staging",
                            draft_staging.tensor.view(
                                draft_rows,
                                draft_staging.row_bytes // STAGING_LANES,
                                STAGING_LANES,
                            ),
                            draft_rows,
                            draft_staging.row_bytes,
                        ),
                    ]
                )
                self._stage3_raw_manifest = raw_manifest
                # Keep all producer packed staging rows in one unified FIFO lane:
                # 98% of AgentX sends are <=256 pages, so carving off a 512-row
                # small lane halves effective capacity for normal traffic while
                # leaving the 1,024-row large lane mostly idle.
                small_lane_rows, small_lane_max_pages = (0, 0)
                requested_window = (
                    0 if self.is_producer else dist_utils.get_stage3_dst_window_blocks()
                )
                if requested_window > 0 and not _dst_window_blocks_supported():
                    logger.warning(
                        "TPU_RAIDEN_STAGE3_DST_WINDOW_BLOCKS=%d requested, "
                        "but installed tpu-sync lacks SUPPORTS_DST_WINDOW_BLOCKS; "
                        "disabling windowing",
                        requested_window,
                    )
                    effective_window = 0
                else:
                    effective_window = requested_window
                self._stage3_packed = PackedStage3StagingController(
                    tag=rpm.TAG_MM3_PACKED,
                    staging=target_staging,
                    rows=StagingRows(packed_rows),
                    slice_pages=slice_pages,
                    draft_tag=rpm.TAG_MM3_DRAFT_PACKED,
                    draft_staging=draft_staging,
                    draft_rows=StagingRows(draft_rows),
                    draft_sliding_window=draft_window,
                    draft_block_translator=(
                        runner.translate_draft_hbm_block_ids
                        if compact_draft_slots > 0
                        else None
                    ),
                    small_lane_rows=small_lane_rows,
                    small_lane_max_pages=small_lane_max_pages,
                    all_gather=self._stage3_all_gather,
                    dst_window_blocks=effective_window,
                    load_srpt_credit_pages=(
                        0
                        if self.is_producer
                        else dist_utils.get_stage3_load_srpt_credit_pages()
                    ),
                    load_wire_cap_pages=(
                        0
                        if self.is_producer
                        else dist_utils.get_stage3_load_wire_cap_pages()
                    ),
                    load_min_inflight_reqs=(
                        0
                        if self.is_producer
                        else dist_utils.get_stage3_load_min_inflight_reqs()
                    ),
                    load_floor_max_pages=(
                        0
                        if self.is_producer
                        else dist_utils.get_stage3_load_floor_max_pages()
                    ),
                    load_small_bypass_pages=(
                        0
                        if self.is_producer
                        else dist_utils.get_stage3_load_small_bypass_pages()
                    ),
                    load_small_bypass_headroom_pages=(
                        0
                        if self.is_producer
                        else dist_utils.get_stage3_load_small_bypass_headroom_pages()
                    ),
                    load_srpt_max_wait_s=dist_utils.get_stage3_load_srpt_max_wait_s(),
                    sync_unpack=(
                        dist_utils.get_stage3_sync_unpack_enabled()
                        and not self.is_producer
                        and self._stage3_sharded_consumer()
                    ),
                )
            else:
                raw_pools = [
                    raw_manifest.storages[pool.storage_index]
                    for pool in raw_manifest.pools
                ]
                layout = layout_from_tensors(
                    raw_pools,
                    num_blocks,
                    packed_rows,
                    dma=wire_dma,
                    wide=wire_dma or None,
                )
                if wire_dma and not layout.dma:
                    raise RuntimeError(
                        "stage3_wire_dma: the Stage-3 KV arrays have no DMA "
                        "placement (see the staging-path log line)"
                    )
                allocated = layout.rows * layout.row_bytes
                reserved = packed_staging_hbm_reserve_from_leaves(packed_rows, leaves)
                if allocated > reserved:
                    raise RuntimeError(
                        "Packed Stage-3 staging rows take "
                        f"{allocated} bytes of HBM but the KV cache budget reserved "
                        f"{reserved}; the rows would be uncounted"
                    )
                staging = StagingBuffer(
                    raw_pools,
                    num_blocks=num_blocks,
                    rows=packed_rows,
                    device=raw_pools[0].device,
                    dma=wire_dma,
                    wide=wire_dma or None,
                )
                with torch.no_grad():
                    staging.precompile(max_pairs=PACKED_STAGE3_CHUNK_MAX)
                synchronize_tensors([staging.tensor, *raw_pools], wait=True)
                manifest = rpm.build_packed_pool_manifest(
                    tag=rpm.TAG_MM3_PACKED,
                    layer_name="minimax_m3.packed_staging",
                    staging_tensor=staging.tensor.view(
                        packed_rows, staging.row_bytes // STAGING_LANES, STAGING_LANES
                    ),
                    staging_rows=packed_rows,
                    row_bytes=staging.row_bytes,
                )
                self._stage3_raw_manifest = raw_manifest
                # Unified single-lane FIFO (see draft-coupled branch above).
                small_lane_rows, small_lane_max_pages = (0, 0)
                requested_window = (
                    0 if self.is_producer else dist_utils.get_stage3_dst_window_blocks()
                )
                if requested_window > 0 and not _dst_window_blocks_supported():
                    logger.warning(
                        "TPU_RAIDEN_STAGE3_DST_WINDOW_BLOCKS=%d requested, "
                        "but installed tpu-sync lacks SUPPORTS_DST_WINDOW_BLOCKS; "
                        "disabling windowing",
                        requested_window,
                    )
                    effective_window = 0
                else:
                    effective_window = requested_window
                self._stage3_packed = PackedStage3StagingController(
                    tag=rpm.TAG_MM3_PACKED,
                    staging=staging,
                    rows=StagingRows(packed_rows),
                    slice_pages=slice_pages,
                    small_lane_rows=small_lane_rows,
                    small_lane_max_pages=small_lane_max_pages,
                    all_gather=self._stage3_all_gather,
                    dst_window_blocks=effective_window,
                    load_srpt_credit_pages=(
                        0
                        if self.is_producer
                        else dist_utils.get_stage3_load_srpt_credit_pages()
                    ),
                    load_wire_cap_pages=(
                        0
                        if self.is_producer
                        else dist_utils.get_stage3_load_wire_cap_pages()
                    ),
                    load_min_inflight_reqs=(
                        0
                        if self.is_producer
                        else dist_utils.get_stage3_load_min_inflight_reqs()
                    ),
                    load_floor_max_pages=(
                        0
                        if self.is_producer
                        else dist_utils.get_stage3_load_floor_max_pages()
                    ),
                    load_small_bypass_pages=(
                        0
                        if self.is_producer
                        else dist_utils.get_stage3_load_small_bypass_pages()
                    ),
                    load_small_bypass_headroom_pages=(
                        0
                        if self.is_producer
                        else dist_utils.get_stage3_load_small_bypass_headroom_pages()
                    ),
                    load_srpt_max_wait_s=dist_utils.get_stage3_load_srpt_max_wait_s(),
                    sync_unpack=(
                        dist_utils.get_stage3_sync_unpack_enabled()
                        and not self.is_producer
                        and self._stage3_sharded_consumer()
                    ),
                )
        else:
            manifest = raw_manifest

        storages = list(manifest.storages)
        try:
            engine = self._construct_raiden_transfer_engine(storages, num_slots=1)
            kv_groups = (
                runner.kv_cache_config.kv_cache_groups
                if runner.kv_cache_config is not None
                else None
            )
            summary = self._register_raiden_pools(engine, manifest, kv_groups)
            registration = self._register_raiden_stage3_work_unit(
                engine=engine,
                manifest=manifest,
                controller_address=controller_address,
            )
        except Exception:
            self._stage3_packed = None
            self._stage3_raw_manifest = None
            self._stage3_draft_sliding_window = None
            raise
        summary["stage3_registration"] = registration

        self._raiden_transfer_engine = engine
        self._raiden_manifest = manifest
        geometry = manifest.geometry_by_tag()
        self._stage3_row_geometry = {
            tag: (int(geo["block_stride_bytes"]), int(geo["block_stride_bytes"]))
            for tag, geo in geometry.items()
        }

        counts = manifest.tag_counts()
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
            "Raiden MiniMax M3 pool admission complete topology=%s role=%s "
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
                "Raiden MiniMax M3 pool geometry tag=%s num_blocks=%d "
                "block_stride_bytes=%d live_bytes_per_block=%d",
                tag,
                int(geo["num_blocks"]),
                int(geo["block_stride_bytes"]),
                int(geo["live_bytes_per_block"]),
            )

    def _raiden_minimax_admission_topology(self) -> str:
        """Validate symmetric TP/DCP Stage-3 topology for MiniMax M3."""
        parallel_config = self.vllm_config.parallel_config
        pcp_size = int(parallel_config.prefill_context_parallel_size or 1)
        pp_size = _pipeline_parallel_size(self.vllm_config)
        tp_size = int(self.tp_size)
        dp_size = int(parallel_config.data_parallel_size or 1)
        dcp_size = int(parallel_config.decode_context_parallel_size or 1)
        if pcp_size != 1 or pp_size != 1:
            raise ValueError(
                "Raiden MiniMax M3 admission requires PCP=1 and PP=1; got "
                f"pcp={pcp_size}, pp={pp_size}"
            )
        if self.is_producer:
            dst_shards = _raiden_dst_shards()
            dst_dcp_size = _raiden_dst_dcp_size(self.vllm_config)
            if dst_shards != tp_size or dst_dcp_size != dcp_size:
                raise ValueError(
                    "Raiden MiniMax M3 producer requires matching destination "
                    f"TP/DCP: set TPU_RAIDEN_DST_SHARDS={tp_size} and "
                    f"destination_decode_context_parallel_size={dcp_size}; got "
                    f"dst_shards={dst_shards}, dst_dcp_size={dst_dcp_size}"
                )
            if dcp_size > 1:
                interleave = int(parallel_config.cp_kv_cache_interleave_size)
                dst_interleave = _raiden_dst_interleave_tokens(self.vllm_config)
                if dst_interleave != interleave:
                    raise ValueError(
                        "Raiden MiniMax M3 DCP producer requires matching "
                        f"destination interleave {interleave}, got {dst_interleave}"
                    )
            return f"tp{tp_size}dp{dp_size}dcp{dcp_size}_prefill"
        return f"tp{tp_size}dp{dp_size}dcp{dcp_size}_decode"

    def _admit_raiden_dsv4_kv_cache(self, runner: "TPUModelRunner") -> None:
        """Constructs the Raiden engine over DeepSeek-V4's cache classes.

        DSv4 has several attention KV cache groups, and its caches alias one
        array at the same byte offset: SWA on a CSA NoPE array, compressor
        states on their own compressed-KV array. So every pool tag names its
        cache group, and every transfer carries that group's block table.
        """
        if self._raiden_transfer_engine is not None:
            return
        if not self._raiden_stage3_enabled():
            raise RuntimeError(
                "TPU_RAIDEN_DSV4_ADMISSION requires TPU_KV_RESHARD_TRANSPORT=raiden"
            )
        self._maybe_host_reshard_store()
        controller_address = _resolved_reshard_controller_address(self.dp_rank)
        if not controller_address:
            raise ValueError(
                "TPU_RAIDEN_CONTROLLER_ADDRESS is required when "
                "TPU_KV_RESHARD_TRANSPORT=raiden"
            )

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
        engine = self._construct_raiden_transfer_engine(storages, num_slots=1)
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
        manifest: Any, page_tokens: int
    ) -> tuple[str, dict[str, Any]]:
        from vllm_torchtpu.distributed.kv_transfer.raiden.layout_fingerprint import (
            measured_glm_layout_fingerprint,
        )

        # Pipeline stage may hold no indexer layer, so the indexer class stays out of
        # the fingerprint on both sides.
        return measured_glm_layout_fingerprint(
            manifest,
            page_tokens=page_tokens,
            hash_indexer=not _use_per_layer_pool_tags(),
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
            page_tokens = int(self.vllm_config.cache_config.block_size)
            fingerprint, payload = self._measure_raiden_glm_layout(
                manifest, page_tokens
            )
            return fingerprint, payload, page_tokens
        if _use_raiden_minimax_admission():
            from vllm_torchtpu.distributed.kv_transfer.raiden.layout_fingerprint import (  # noqa: E501
                MINIMAX_M3_PACKED_LAYOUT_FINGERPRINT_SCHEMA,
                MINIMAX_M3_SPLIT_PACKED_LAYOUT_FINGERPRINT_SCHEMA,
                measured_minimax_m3_layout_fingerprint,
                measured_packed_staging_layout_fingerprint,
                measured_split_packed_staging_layout_fingerprint,
            )
            from vllm_torchtpu.distributed.kv_transfer.raiden.tags import (
                TAG_MM3_DRAFT_PACKED,
                TAG_MM3_PACKED,
            )

            page_tokens = int(self.vllm_config.cache_config.block_size)
            parallel_config = self.vllm_config.parallel_config
            dcp_size = int(parallel_config.decode_context_parallel_size or 1)
            interleave_size = int(parallel_config.cp_kv_cache_interleave_size or 0)
            if self._stage3_packed is not None and self._stage3_packed.has_draft_swa:
                assert self._stage3_raw_manifest is not None
                assert self._stage3_packed.draft_staging is not None
                assert self._stage3_packed.draft_sliding_window is not None
                raw_fp, raw_payload = measured_minimax_m3_layout_fingerprint(
                    self._stage3_raw_manifest,
                    page_tokens=page_tokens,
                    tp_size=int(self.tp_size),
                    dcp_size=dcp_size,
                    interleave_size=interleave_size,
                    draft_sliding_window=self._stage3_packed.draft_sliding_window,
                )
                fingerprint, payload = measured_split_packed_staging_layout_fingerprint(
                    schema=MINIMAX_M3_SPLIT_PACKED_LAYOUT_FINGERPRINT_SCHEMA,
                    target_tag=TAG_MM3_PACKED,
                    draft_tag=TAG_MM3_DRAFT_PACKED,
                    raw_manifest=self._stage3_raw_manifest,
                    packed_manifest=manifest,
                    target_staging_layout=self._stage3_packed.staging.layout,
                    draft_staging_layout=self._stage3_packed.draft_staging.layout,
                    target_staging_tensor=self._stage3_packed.staging.tensor,
                    draft_staging_tensor=self._stage3_packed.draft_staging.tensor,
                    raw_fingerprint=raw_fp,
                    raw_payload=raw_payload,
                    page_tokens=page_tokens,
                    tp_size=int(self.tp_size),
                    dcp_size=dcp_size,
                    interleave_size=interleave_size,
                    draft_sliding_window=self._stage3_packed.draft_sliding_window,
                )
            elif self._stage3_packed is not None:
                assert self._stage3_raw_manifest is not None
                raw_fp, raw_payload = measured_minimax_m3_layout_fingerprint(
                    self._stage3_raw_manifest,
                    page_tokens=page_tokens,
                    tp_size=int(self.tp_size),
                    dcp_size=dcp_size,
                    interleave_size=interleave_size,
                )
                fingerprint, payload = measured_packed_staging_layout_fingerprint(
                    schema=MINIMAX_M3_PACKED_LAYOUT_FINGERPRINT_SCHEMA,
                    tag=TAG_MM3_PACKED,
                    raw_manifest=self._stage3_raw_manifest,
                    packed_manifest=manifest,
                    staging_layout=self._stage3_packed.staging.layout,
                    staging_tensor=self._stage3_packed.staging.tensor,
                    raw_fingerprint=raw_fp,
                    raw_payload=raw_payload,
                    page_tokens=page_tokens,
                    tp_size=int(self.tp_size),
                    dcp_size=dcp_size,
                    interleave_size=interleave_size,
                )
            else:
                fingerprint, payload = measured_minimax_m3_layout_fingerprint(
                    manifest,
                    page_tokens=page_tokens,
                    tp_size=int(self.tp_size),
                    dcp_size=dcp_size,
                    interleave_size=interleave_size,
                    draft_sliding_window=self._stage3_draft_sliding_window,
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
    def _raiden_controller_rpc() -> Any:
        rpc = sys.modules.get("tpu_sync.rpc.raiden_controller")
        if rpc is None:
            rpc = importlib.import_module("tpu_sync.rpc.raiden_controller")
        return rpc

    @staticmethod
    def _new_raiden_id(fields: dict[str, Any]) -> Any:
        return TPURaidenConnectorWorker._raiden_controller_rpc().RaidenId(**fields)

    @staticmethod
    def _new_raiden_manager(**kwargs: Any) -> "KVCacheManager":
        from tpu_sync.api.torch.kv_cache_manager import KVCacheManager

        return KVCacheManager(**kwargs)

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
        if (
            _use_raiden_minimax_admission()
            and int(parallel_config.decode_context_parallel_size or 1) == 1
        ):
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
        parallel_config = self.vllm_config.parallel_config
        pcp_size = int(parallel_config.prefill_context_parallel_size or 1)
        tp_size = int(parallel_config.tensor_parallel_size or self.tp_size)
        dp_size = int(parallel_config.data_parallel_size or 1)
        pp_size = _pipeline_parallel_size(self.vllm_config)
        if _raiden_seq_on_lane_layout() and dp_size == pp_size == 1:
            dcp_size = int(parallel_config.decode_context_parallel_size)
            if dcp_size <= 0 or tp_size % dcp_size:
                raise ValueError("DCP size must divide TP size")
            if self.is_producer and tp_size > 1 and dcp_size == 1:
                return f"pcp{pcp_size}tp{tp_size}_prefill"
            if not self.is_producer and pcp_size == 1 and tp_size > 1:
                return f"tp{tp_size}dcp{dcp_size}_decode"
        if self.is_producer and pp_size > 1 and pcp_size > 1:
            # PP x PCP prefill: every stage-local PCP rank is a source unit
            # (TPU_RAIDEN_TRANSFER_PARALLELISM = PP * PCP) lowering its own
            # tokens and GDN heads of its stage's layers.
            # TODO(yinlin): reachable once pp_validation admits context-parallel
            # stages, i.e. once the pinned torch_tpu builds a stage group's meshes
            # (google-pytorch/torch_tpu#4387, for a group made standalone).
            dcp_size = int(parallel_config.decode_context_parallel_size)
            if (
                _raiden_seq_on_lane_layout()
                and tp_size == 1
                and dp_size == 1
                and dcp_size == 1
                and pp_size in (2, 4, 8)
            ):
                return f"pp{pp_size}pcp{pcp_size}_prefill"
            raise ValueError(
                "Raiden Qwen3.5 admission topology pp{2,4,8}pcp{N}_prefill "
                "requires the seq-along-lane FA layout "
                "(VLLM_KV_CACHE_LAYOUT=HND) and kv_producer with "
                "tensor_parallel_size=1, data_parallel_size=1, "
                "decode_context_parallel_size=1, pipeline_parallel_size in "
                f"(2, 4, 8); got prefill_context_parallel_size={pcp_size}, "
                f"tensor_parallel_size={tp_size}, "
                f"data_parallel_size={dp_size}, "
                f"decode_context_parallel_size={dcp_size}, "
                f"pipeline_parallel_size={pp_size}"
            )
        if self.is_producer:
            if tp_size == 1 and pcp_size == 1 and dp_size == 1 and pp_size in (2, 4, 8):
                return f"pp{pp_size}_prefill"
            if tp_size == 1 and pcp_size in (4, 8) and dp_size == 1:
                return f"pcp{pcp_size}_prefill"
            if tp_size == 1 and pcp_size == 1 and dp_size in (4, 8, 16):
                return f"dp{dp_size}_prefill"
            raise ValueError(
                "Raiden Qwen3.5 admission topology pcp8_prefill, "
                "pcp4_prefill, dp8_prefill, dp4_prefill, dp16_prefill, or "
                "pp{2,4,8}_prefill requires kv_producer with "
                "tensor_parallel_size=1 and either "
                "prefill_context_parallel_size in (4, 8), "
                "data_parallel_size=1; or "
                "prefill_context_parallel_size=1, "
                "data_parallel_size in (4, 8, 16); or "
                "pipeline_parallel_size in (2, 4, 8) alone; got "
                f"prefill_context_parallel_size={pcp_size}, "
                f"tensor_parallel_size={tp_size}, "
                f"data_parallel_size={dp_size}, "
                f"pipeline_parallel_size={pp_size}"
            )
        if tp_size == 1 and pcp_size == 1 and dp_size == 1 and pp_size in (2, 4, 8):
            return f"pp{pp_size}_decode"
        if pcp_size != 1 or tp_size not in (1, 2) or dp_size not in (2, 4, 8, 16):
            raise ValueError(
                "Raiden Qwen3.5 admission topology dp{N}_decode or "
                "dp{N}tp2_decode requires kv_consumer with "
                "prefill_context_parallel_size=1, tensor_parallel_size in "
                "(1, 2), data_parallel_size in (2, 4, 8, 16); got "
                f"prefill_context_parallel_size={pcp_size}, "
                f"tensor_parallel_size={tp_size}, "
                f"data_parallel_size={dp_size}"
            )
        if tp_size > 1:
            # Head-sharded decode engine: every TP worker is its own
            # destination unit (transfer_rank = tp_rank) and the producer
            # routes each KV head shard to it (TPU_RAIDEN_DST_SHARDS).
            return f"dp{dp_size}tp{tp_size}_decode"
        return f"dp{dp_size}_decode"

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
    ) -> None:
        engine = self._ensure_raiden_transfer_engine()
        if self.is_producer:
            if self.vllm_config.speculative_config is not None and any(
                getattr(req_meta, "registered_ahead", False) is not True
                for req_meta in metadata.reqs_to_send.values()
            ):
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
                # Packed Stage-3 sends pack on the TPU stream (FIFO after prior
                # KV writes) and fence staging before registering; only enqueue
                # deferred KV writes here without stalling on an in-flight step.
                synchronize_tensors(
                    self._flattened_kv_cache_tensors(),
                    wait=not self._async_packed_sends_enabled(),
                )
            if self._raiden_stage3_enabled():
                if _use_raiden_dsv4_admission():
                    self._register_stage3_request_blocks_dsv4(metadata)
                elif _use_raiden_glm_admission() or _uses_tp_stage3_source(
                    self.vllm_config
                ):
                    self._register_stage3_request_row_spans(metadata)
                else:
                    self._register_stage3_request_blocks(metadata)
                return
            for req_id, req_meta in metadata.reqs_to_send.items():
                engine.register_read(req_id, req_meta.uuid, req_meta.local_block_ids)
                self._legacy_registered_sends.add(str(req_id))
                logger.debug(
                    "TPURaidenConnectorWorker rank%d --> registered send "
                    "req_id=%s uuid=%s blocks=%d",
                    self.tp_rank,
                    req_id,
                    req_meta.uuid,
                    len(req_meta.local_block_ids),
                )
            return

        if self._raiden_stage3_enabled():
            # A new step starts here on every TP rank.
            self._stage3_load_drained_this_step = False
            # Inline mode waits for the loads below, so the coordination RPCs
            # must have run before the wait loop starts polling.
            self._submit_stage3_loads(metadata, engine, synchronous=wait_for_completion)
            submitted_loads = set(metadata.reqs_to_load)
            if wait_for_completion:
                self._wait_for_recving(submitted_loads)
                if not report_completion:
                    self._suppress_done_recving.update(submitted_loads)
            return

        submitted_loads: set[str] = set()
        for req_id, req_meta in metadata.reqs_to_load.items():
            if req_meta.fail_only:
                local_blocks = list(req_meta.local_block_ids or ())
                self._load_block_ids[req_id] = local_blocks
                self._failed_recving.add(req_id)
                self._failed_block_ids.update(local_blocks)
                submitted_loads.add(req_id)
                continue
            endpoint = self._resolve_remote_endpoint(req_meta)
            if req_meta.remote_block_ids is None and req_meta.local_block_ids is None:
                engine.start_read(req_id, req_meta.uuid, endpoint, [], [])
                if not req_meta.report_completion:
                    # The request is not WAITING_FOR_REMOTE_KVS on this
                    # connector (another MultiConnector child may own its
                    # load); reporting this empty read as finished_recving
                    # trips the scheduler's is_finished assert or prematurely
                    # resumes a request whose offload load is still in flight.
                    self._suppress_done_recving.add(req_id)
                logger.debug(
                    "TPURaidenConnectorWorker rank%d --> released remote "
                    "send req_id=%s uuid=%s endpoint=%s report_completion=%s",
                    self.tp_rank,
                    req_id,
                    req_meta.uuid,
                    endpoint,
                    req_meta.report_completion,
                )
                continue
            if req_meta.remote_block_ids is None or req_meta.local_block_ids is None:
                raise ValueError(
                    "TPURaidenConnector load metadata must contain both "
                    "remote and local block ids, or neither"
                )

            remote_blocks = req_meta.remote_block_ids
            local_blocks = req_meta.local_block_ids
            engine.start_read(
                req_id, req_meta.uuid, endpoint, remote_blocks, local_blocks
            )
            logger.debug(
                "TPURaidenConnectorWorker rank%d --> submitted load "
                "req_id=%s uuid=%s endpoint=%s remote_blocks=%d "
                "local_blocks=%d",
                self.tp_rank,
                req_id,
                req_meta.uuid,
                endpoint,
                len(remote_blocks),
                len(local_blocks),
            )
            submitted_loads.add(req_id)
            self._legacy_submitted_loads.add(str(req_id))
            self._load_block_ids[req_id] = list(local_blocks)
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

        # Retires this stage's registration of a uuid the scheduler published
        # ahead of the finish and did not hand to a consumer; no
        # finished_sending is reported for it.
        for req_id, uuid in metadata.reqs_to_release.items():
            registration = self._stage3_registered_sends.get(req_id)
            if registration is None or registration.uuid != int(uuid):
                continue
            del self._stage3_registered_sends[req_id]
            self._stage3_status_probe_at.pop(req_id, None)
            self._stage3_sibling_fast_probed.discard(req_id)
            facade.release_request_blocks(req_id=req_id, uuid=int(uuid))
            logger.info(
                "%s",
                json.dumps(
                    {
                        "event": "raiden_stage3_registration_released",
                        "req_id": req_id,
                        "uuid": int(uuid),
                        "transfer_rank": transfer_rank,
                    },
                    sort_keys=True,
                ),
            )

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
                        getattr(req_meta, "mamba_state_block_ids", None),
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
            registered_ahead = (
                pipeline or getattr(req_meta, "registered_ahead", False) is True
            )
            self._stage3_registered_sends[req_id] = _Stage3RegisteredSend(
                uuid=uuid,
                local_block_ids=local_ids,
                num_tokens=num_tokens,
                expiration_time=(float("inf") if registered_ahead else expiration_time),
                finish_pending=registered_ahead,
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
        """
        from vllm_torchtpu.distributed.kv_transfer.raiden.byte_spans import (
            lower_glm_dcp_identity_spans,
            lower_glm_dcp_row_spans,
            lower_glm_row_spans,
            lower_symmetric_identity_spans,
        )

        facade, _ = self._require_stage3_controller()
        if self._raiden_work_unit is None:
            raise RuntimeError("Stage-3 producer work unit is not registered")
        parallelism = self._raiden_transfer_parallelism()
        transfer_rank = self._local_raiden_transfer_rank()
        self._maybe_delay_stage3_registration_for_test(metadata)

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

        tag_geometry = self._stage3_row_geometry
        page_tokens = int(self.vllm_config.cache_config.block_size)
        # A pipeline stage holds every token of its own layers: it owns every
        # page, and per-layer pool tags express its layer subset.
        pipeline = _engine_is_pipeline(self.vllm_config)
        lowering_parallelism = 1 if pipeline else parallelism
        lowering_rank = 0 if pipeline else transfer_rank
        # A DCP destination (admitted for pipeline and DCP producers) shards
        # each page's tokens over its ranks.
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
        if self._stage3_packed is not None:
            self._enqueue_and_drain_stage3_packed_sends(
                metadata=metadata,
                page_tokens=page_tokens,
                src_dcp_size=max(1, src_dcp_size),
            )
            return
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
            if _use_raiden_minimax_admission():
                from vllm_torchtpu.distributed.kv_transfer.raiden.tags import (
                    TAG_MM3_DRAFT,
                )
                from vllm_torchtpu.offload.draft_swa import draft_swa_live_block_slice

                eff_dcp = max(1, src_dcp_size)
                logical_block_tokens = page_tokens * eff_dcp
                pool_spans = []
                for tag in transfer_tags:
                    if (
                        tag == TAG_MM3_DRAFT
                        and self._stage3_draft_sliding_window is not None
                    ):
                        first_swa, _ = draft_swa_live_block_slice(
                            num_tokens,
                            self._stage3_draft_sliding_window,
                            logical_block_tokens,
                        )
                        tag_num_tokens = num_tokens - first_swa * logical_block_tokens
                        tag_blocks = list(scheduler_ids[first_swa:])
                    else:
                        tag_num_tokens = num_tokens
                        tag_blocks = list(scheduler_ids)
                    pool_spans.append(
                        lower_symmetric_identity_spans(
                            tag=tag,
                            num_tokens=tag_num_tokens,
                            page_tokens=page_tokens,
                            dcp_size=eff_dcp,
                            transfer_rank=transfer_rank,
                            transfer_parallelism=parallelism,
                            live_bytes_per_block=tag_geometry[tag][0],
                            block_ids=tag_blocks,
                        )
                    )
            elif dcp_source:
                pool_spans = [
                    lower_glm_dcp_identity_spans(
                        tag=tag,
                        num_tokens=num_tokens,
                        page_tokens=page_tokens,
                        dcp_size=src_dcp_size,
                        dcp_rank=transfer_rank,
                        live_bytes_per_block=tag_geometry[tag][0],
                        block_ids=list(scheduler_ids),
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
                        block_ids=list(scheduler_ids),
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
                        block_ids=list(scheduler_ids),
                    )
                    for tag in transfer_tags
                ]
            if self._stage3_kimi:
                pool_spans.extend(
                    self._stage3_state_pool_spans(
                        getattr(req_meta, "mamba_state_block_ids", None),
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
                # self-complete below.
                pool_spans = []
                registered_ids: tuple[int, ...] = ()
            else:
                registered_ids = scheduler_ids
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
                expiration_time=expiration_time,
            )
            if not has_work:
                # No pages owned: terminal immediately, no transfer.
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
            }
            logger.info("%s", json.dumps(event, sort_keys=True))

    def _async_packed_sends_enabled(self) -> bool:
        return bool(
            self.is_producer
            and self._stage3_packed is not None
            and self.vllm_config.scheduler_config.async_scheduling
            and self._stage3_packed.staging.tensor.device.type != "cpu"
        )

    def _make_stage3_packed_register_one(self):
        packed = self._stage3_packed
        assert packed is not None
        facade, _ = self._require_stage3_controller()
        if self._raiden_work_unit is None:
            raise RuntimeError("Stage-3 producer work unit is not registered")
        parallelism = self._raiden_transfer_parallelism()
        transfer_rank = self._local_raiden_transfer_rank()
        page_tokens = int(self.vllm_config.cache_config.block_size)

        def _register_one(
            req_id: str,
            req_meta: Any,
            scheduler_ids: tuple[int, ...],
            src_rows: list[int],
            pool_spans: list[Any],
        ) -> bool:
            uuid = int(req_meta.uuid)
            num_tokens = int(req_meta.num_tokens or 0)
            expiration_time = max(
                float(req_meta.expiration_time),
                time.time() + float(dist_utils.get_p2p_wait_pull_timeout()),
            )
            try:
                with TraceAnnotation(
                    "KV_Cache_Prefill_Register_Blocks",
                    uuid=uuid,
                    request_id=req_id,
                    num_tokens=num_tokens,
                    num_blocks=len(src_rows),
                ):
                    facade.register_request_blocks(
                        req_id=req_id,
                        uuid=uuid,
                        unit=self._raiden_work_unit,
                        block_ids=list(src_rows),
                        pool_spans=pool_spans,
                    )
            except (RuntimeError, ValueError) as exc:
                if _STAGE3_REGISTRATION_CANCELLED_ERROR not in str(exc):
                    packed.return_unregistered_send_rows(src_rows, pool_spans)
                    raise
                tombstone_deadline = time.time() + float(
                    dist_utils.get_p2p_wait_pull_timeout()
                )
                self._stage3_terminal_sends[req_id] = _Stage3RegisteredSend(
                    uuid=uuid,
                    local_block_ids=scheduler_ids,
                    num_tokens=num_tokens,
                    expiration_time=tombstone_deadline,
                )
                if req_id in self._stage3_send_slice_to_base:
                    self._stage3_send_outcomes[req_id] = "cancelled"
                else:
                    self._done_sending.add(req_id)
                logger.warning(
                    "TPURaidenConnectorWorker rank%d --> Stage-3 packed "
                    "registration was already cancelled req_id=%s uuid=%d",
                    self.tp_rank,
                    req_id,
                    uuid,
                )
                return False
            except Exception:
                packed.return_unregistered_send_rows(src_rows, pool_spans)
                raise
            self._stage3_registered_sends[req_id] = _Stage3RegisteredSend(
                uuid=uuid,
                local_block_ids=scheduler_ids,
                num_tokens=num_tokens,
                expiration_time=expiration_time,
            )
            source_released = (
                self._stage3_early_source_release
                and self._pd_send_results is None
                and packed.slice_pages <= 0
                and req_id not in self._stage3_send_slice_to_base
            )
            if source_released:
                self._done_sending.add(req_id)
            event = {
                "event": "raiden_stage3_request_blocks_registered",
                "req_id": req_id,
                "uuid": uuid,
                "num_tokens": num_tokens,
                "transfer_rank": transfer_rank,
                "parallelism": parallelism,
                "page_tokens": page_tokens,
                "request_pages": len(scheduler_ids),
                "owned_pages": len(src_rows),
                "packed": True,
                "source_released": source_released,
                "declared_bytes": {reg.tag: reg.declared_bytes for reg in pool_spans},
            }
            logger.info("%s", json.dumps(event, sort_keys=True))
            return True

        return _register_one

    def _drain_stage3_packed_packing_sends(self, *, wait: bool = False) -> int:
        packed = self._stage3_packed
        if packed is None or not packed.has_packing_sends:
            return 0
        return packed.drain_packing_sends(
            register_one=self._make_stage3_packed_register_one(),
            wait=wait,
        )

    def wait_for_packed_sends(self) -> None:
        """Synchronize pre-forward async Stage-3 pack fences and register them."""
        if not self.is_producer or self._stage3_packed is None:
            return
        self._drain_stage3_packed_packing_sends(wait=True)

    def _enqueue_and_drain_stage3_packed_sends(
        self,
        *,
        metadata: TPUConnectorMetadata,
        page_tokens: int,
        src_dcp_size: int,
    ) -> None:
        packed = self._stage3_packed
        if packed is None:
            return
        if packed.has_packing_sends:
            self._drain_stage3_packed_packing_sends(wait=False)
        for req_id, req_meta in metadata.reqs_to_send.items():
            if req_meta.registered_ahead:
                raise NotImplementedError(
                    "Stage-3 packed staging does not support register-ahead sends "
                    f"(req_id={req_id})"
                )
        multi_slices = packed.enqueue_sends(
            reqs_to_send=metadata.reqs_to_send,
            page_tokens=page_tokens,
            src_dcp_size=src_dcp_size,
            terminal_sends=self._stage3_terminal_sends,
            registered_sends=self._stage3_registered_sends,
        )
        for base_req_id, slice_ids in multi_slices.items():
            self._stage3_send_slices[base_req_id] = set(slice_ids)
            self._stage3_send_slice_outcomes.setdefault(base_req_id, {})
            for sid in slice_ids:
                self._stage3_send_slice_to_base[sid] = base_req_id
        self._drain_stage3_packed_pending_sends()

    def _drain_stage3_packed_pending_sends(self) -> None:
        packed = self._stage3_packed
        if packed is None or not packed.has_pending_sends:
            return
        parallelism = self._raiden_transfer_parallelism()
        transfer_rank = self._local_raiden_transfer_rank()
        page_tokens = int(self.vllm_config.cache_config.block_size)
        src_dcp_size = max(
            1, int(self.vllm_config.parallel_config.decode_context_parallel_size or 1)
        )
        row_bytes = self._stage3_row_geometry[packed.tag][0]
        draft_row_bytes = (
            self._stage3_row_geometry[packed.draft_tag][0]
            if packed.draft_tag is not None
            else 0
        )
        packed.drain_pending_sends(
            page_tokens=page_tokens,
            src_dcp_size=src_dcp_size,
            transfer_rank=transfer_rank,
            transfer_parallelism=parallelism,
            row_bytes=row_bytes,
            draft_row_bytes=draft_row_bytes,
            register_one=self._make_stage3_packed_register_one(),
            asynchronous=self._async_packed_sends_enabled(),
        )

    def _stage3_packed_reclaim_delay_s(self) -> float:
        registry_ttl_s = float(dist_utils.get_raiden_registry_ttl_s())
        pull_timeout_s = float(dist_utils.get_p2p_wait_pull_timeout())
        windowed = (
            dist_utils.get_stage3_dst_window_blocks() > 0
            if self.is_producer
            else (
                self._stage3_packed is not None
                and self._stage3_packed.dst_window_blocks > 0
            )
        )
        if windowed:
            registry_ttl_s = max(registry_ttl_s, _STAGE3_WINDOWED_CHAIN_MAX_DISPATCH_S)
        return registry_ttl_s + pull_timeout_s

    def _drain_stage3_packed_pending_loads(
        self,
        *,
        finished_req_ids: set[str] | None = None,
    ) -> set[str]:
        packed = self._stage3_packed
        if self.is_producer or packed is None:
            return set()
        tp_group = self._stage3_tp_group() if self._stage3_sharded_consumer() else None
        reclaim_delay_s = self._stage3_packed_reclaim_delay_s()
        aborted_req_ids = (
            self._expand_stage3_recv_req_ids(finished_req_ids)
            | self._stage3_finished_loads_pending_cleanup
        )

        def _on_drop(
            req_id: str, req_meta: _Stage3LoadMeta, synchronous: bool, is_aborted: bool
        ) -> None:
            self._stage3_submitted_load_metas.pop(req_id, None)
            self._stage3_packed_retry_state.pop(req_id, None)
            if tp_group is None or self.tp_rank == 0:
                self._stage3_release_producer_registration(
                    req_id, req_meta, synchronous=synchronous
                )
            self._record_stage3_load_failure(req_id, self._load_block_ids[req_id])
            if is_aborted:
                logger.warning(
                    "Stage-3 packed load aborted while waiting for staging "
                    "rows req_id=%s destination_req_id=%s uuid=%d",
                    req_meta.source_req_id,
                    req_id,
                    int(req_meta.uuid),
                )
            else:
                logger.error(
                    "Stage-3 packed load needs %d rows exceeding usable "
                    "staging capacity under quarantine; failing pre-arm "
                    "req_id=%s destination_req_id=%s uuid=%d",
                    len(self._load_block_ids[req_id]),
                    req_meta.source_req_id,
                    req_id,
                    int(req_meta.uuid),
                )

        def _on_expired(
            req_id: str, req_meta: _Stage3LoadMeta, synchronous: bool
        ) -> None:
            self._stage3_submitted_load_metas.pop(req_id, None)
            self._stage3_packed_retry_state.pop(req_id, None)
            if tp_group is None or self.tp_rank == 0:
                self._stage3_release_producer_registration(
                    req_id, req_meta, synchronous=synchronous
                )
            self._record_stage3_load_failure(req_id, self._load_block_ids[req_id])
            logger.error(
                "Stage-3 controller transfer failed before receiver arming "
                "req_id=%s destination_req_id=%s uuid=%d: "
                "Missing producer block registration (deferred retry deadline expired)",
                req_meta.source_req_id,
                req_id,
                int(req_meta.uuid),
            )

        wave: list[tuple[str, _Stage3LoadMeta, list[int], bool]] = []

        def _on_dispatch(
            req_id: str,
            req_meta: _Stage3LoadMeta,
            dst_rows: list[int],
            synchronous: bool,
        ) -> None:
            wave.append((req_id, req_meta, dst_rows, synchronous))

        page_tokens = int(self.vllm_config.cache_config.block_size)
        dcp_size = max(
            1,
            int(self.vllm_config.parallel_config.decode_context_parallel_size or 1),
        )
        dispatched = packed.drain_pending_loads(
            tp_group=tp_group,
            tp_rank=self.tp_rank,
            aborted_req_ids=aborted_req_ids,
            load_block_ids=self._load_block_ids,
            reclaim_delay_s=reclaim_delay_s,
            on_drop=_on_drop,
            on_dispatch=_on_dispatch,
            logical_block_tokens=page_tokens * dcp_size,
            on_expired=_on_expired,
        )
        if wave:
            _, dst_controller_address = self._require_stage3_controller()
            self._dispatch_stage3_packed_wave(
                wave=wave,
                dst_controller_address=dst_controller_address,
                tp_group=tp_group,
            )
        return dispatched

    def has_hbm_loads(self, metadata: TPUConnectorMetadata) -> bool:
        """Whether this step writes KV into HBM (directly via RDMA or via
        packed Stage-3 unpack).

        Producer steps only read pinned finished blocks to register sends, and
        consumer entries that are ``fail_only``, ``release_only``, or have no
        target blocks write nothing into HBM.
        """
        if self.is_producer:
            return False
        for req_meta in metadata.reqs_to_load.values():
            if req_meta.fail_only:
                continue
            if isinstance(req_meta, _Stage3LoadMeta):
                if req_meta.release_only:
                    continue
                if (
                    req_meta.local_block_ids
                    or req_meta.mamba_state_block_ids
                    or (req_meta.group_block_ids and any(req_meta.group_block_ids))
                ):
                    return True
            elif req_meta.local_block_ids:
                return True
        return False

    def has_direct_hbm_loads(self, metadata: TPUConnectorMetadata) -> bool:
        """Whether this step submits out-of-band RDMA writes directly into KV HBM.

        Producer steps never write HBM, and packed Stage-3 loads land in the
        dedicated staging buffer and unpack into KV HBM on the TPU stream
        (already ordered after offload urgent packs).
        """
        if self.is_producer or self._stage3_packed is not None:
            return False
        return self.has_hbm_loads(metadata)

    def overlap_stage3_load_drain(self, finished_req_ids: set[str] | None) -> None:
        """Drains the packed Stage-3 load queue while the device runs.

        Called by the runner after the step's forward is dispatched and
        before it waits on the device, on every TP rank at the same point.
        The drain runs TP collectives, so it stays on this thread; it only
        moves to where the host would otherwise wait. get_finished() then
        skips its drain for this step, so there is still exactly one drain
        per step on every rank. ``finished_req_ids`` are this step's
        scheduler-finished requests, the abort set get_finished() would use.
        A no-op unless TPU_RAIDEN_STAGE3_OVERLAP_LOAD_DRAIN is on.
        """
        if (
            self.is_producer
            or self._stage3_packed is None
            or not dist_utils.get_stage3_overlap_load_drain_enabled()
        ):
            return
        self._drain_stage3_packed_pending_loads(finished_req_ids=finished_req_ids)
        self._stage3_load_drained_this_step = True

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
        group_block_ids = getattr(req_meta, "group_block_ids", None)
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
        return TPURaidenConnectorWorker._raiden_controller_rpc().RaidenMemoryType.HBM

    def _stage3_source_work_units(self, req_meta: _Stage3LoadMeta) -> list[Any]:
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
        is_pipeline = _engine_is_pipeline(self.vllm_config)
        if is_pipeline:
            pp_size = _pipeline_parallel_size(self.vllm_config)
            if parallelism != pp_size:
                raise ValueError(
                    "A pipeline decode stage pulls from the prefill stage "
                    "with the same layers, so both engines need the same "
                    f"stage count: source={parallelism}, decode={pp_size}"
                )
        cache_key = (
            req_meta.src_job_name,
            req_meta.src_engine_id,
            int(req_meta.src_data_replica_idx),
            parallelism,
            is_pipeline,
        )
        new_id_fn = self._new_raiden_id
        rpc_mod = sys.modules.get("tpu_sync.rpc.raiden_controller")
        rpc_cls = vars(rpc_mod).get("RaidenId") if rpc_mod is not None else None
        cached = self._stage3_src_units_cache.get(cache_key)
        if (
            cached is not None
            and cached[0] == new_id_fn
            and cached[1] is rpc_mod
            and cached[2] is rpc_cls
        ):
            return list(cached[3])
        units = [
            new_id_fn(
                stage3_fa_raiden_id_fields(
                    job_name=req_meta.src_job_name,
                    engine_id=req_meta.src_engine_id,
                    dp_rank=req_meta.src_data_replica_idx,
                    transfer_rank=rank,
                    is_producer=True,
                )
            )
            for rank in range(parallelism)
        ]
        if len(self._stage3_src_units_cache) >= 64:
            self._stage3_src_units_cache.clear()
        loaded_rpc = sys.modules.get("tpu_sync.rpc.raiden_controller")
        loaded_cls = (
            vars(loaded_rpc).get("RaidenId") if loaded_rpc is not None else None
        )
        self._stage3_src_units_cache[cache_key] = (
            new_id_fn,
            loaded_rpc,
            loaded_cls,
            units,
        )
        return list(units)

    def _expand_stage3_recv_req_ids(self, req_ids: set[str] | None) -> set[str]:
        """Expand scheduler base request IDs to include any child recv slices."""
        if not req_ids:
            return set()
        expanded = set(req_ids)
        for req_id in req_ids:
            children = self._stage3_recv_slices.get(req_id)
            if children:
                expanded.update(children)
        return expanded

    def _apply_stage3_recv_slice_outcome(
        self, dst_slice_id: str, *, failed: bool
    ) -> None:
        """Aggregate one consumer slice terminal onto its base request ID.

        All-or-nothing invariant: any slice failure fails the entire base
        request (surfacing all base external blocks for recompute) and marks
        every remaining sibling pending cleanup; base completion is reported
        only once every needed slice finishes without error. Sliced loads only
        run in packed mode, where remaining in-flight siblings land only in
        staging rows and their unpack is skipped via ``pending_cleanup``.
        """
        base_id = self._stage3_recv_slice_to_base.get(dst_slice_id)
        if base_id is None:
            return
        needed = self._stage3_recv_slices.get(base_id)
        if not needed:
            return
        outcomes = self._stage3_recv_slice_outcomes.setdefault(base_id, {})

        if failed:
            outcomes[dst_slice_id] = "failed"
            for sib_id in needed:
                if sib_id != dst_slice_id and sib_id not in self._stage3_terminal_loads:
                    self._stage3_finished_loads_pending_cleanup.add(sib_id)
            full_blocks = self._load_block_ids.get(base_id, [])
            if base_id not in self._failed_recving:
                self._failed_recving.add(base_id)
                self._failed_block_ids.update(full_blocks)
                self._stage3_terminal_loads.add(base_id)
            return
        outcomes.setdefault(dst_slice_id, "done")
        if base_id in self._failed_recving:
            return
        if len(outcomes) >= len(needed) and all(
            outcomes.get(sid) == "done" for sid in needed
        ):
            self._done_recving.add(base_id)
            self._stage3_terminal_loads.add(base_id)
            uuid = self._stage3_submitted_loads.get(base_id)
            num_tokens = self._stage3_submitted_load_tokens.get(base_id)
            base_meta = self._stage3_submitted_load_metas.get(base_id)
            source_req_id = (
                base_meta.source_req_id if base_meta is not None else base_id
            )
            if (
                base_id not in self._reported_recving
                and uuid is not None
                and num_tokens is not None
            ):
                start_time = self._stage3_load_start_times.get(base_id)
                latency_ms = (
                    (time.perf_counter() - start_time) * 1000
                    if start_time is not None
                    else None
                )
                with TraceAnnotation(
                    "KV_Cache_Decode_Recv_Complete",
                    uuid=uuid,
                    request_id=str(base_id),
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
                                "destination_req_id": base_id,
                                "uuid": uuid,
                                "num_tokens": num_tokens,
                                "reshard_e2e_latency_ms": latency_ms,
                                "slices": len(needed),
                            },
                            sort_keys=True,
                        ),
                    )

    def _record_stage3_load_failure(self, req_id: str, block_ids: list[int]) -> None:
        self._load_block_ids.setdefault(req_id, list(block_ids))
        self._stage3_terminal_loads.add(req_id)
        self._stage3_packed_retry_state.pop(req_id, None)
        self._stage3_packed_deferred_requeue.pop(req_id, None)
        if self._stage3_packed is not None:
            self._stage3_packed.clear_retry_tracking(req_id)
            self._stage3_packed.mark_local_retired(req_id)
        if req_id in self._stage3_recv_slice_to_base:
            self._apply_stage3_recv_slice_outcome(req_id, failed=True)
            return
        self._failed_recving.add(req_id)
        self._failed_block_ids.update(block_ids)

    def _stage3_minimax_draft_swa_window(self) -> int | None:
        if self._stage3_packed is not None and self._stage3_packed.has_draft_swa:
            return self._stage3_packed.draft_sliding_window
        return self._stage3_draft_sliding_window

    def _stage3_minimax_transfer_targets(
        self,
        *,
        destination_req_id: str,
        num_tokens: int,
        skip_tokens: int,
        target_blocks: Sequence[int],
        has_draft: bool = True,
    ) -> tuple[list[str], list[int], list[int], list[int] | None]:
        """Build per-tag destination block lists and optional skips for MiniMax."""
        from vllm_torchtpu.distributed.kv_transfer.raiden.tags import (
            TAG_MM3_DRAFT,
            TAG_MM3_DRAFT_PACKED,
        )
        from vllm_torchtpu.offload.draft_swa import draft_swa_stage3_transfer_plan

        transfer_tags = list(self._stage3_row_geometry)
        draft_window = self._stage3_minimax_draft_swa_window()
        if draft_window is None:
            dst_blocks = list(target_blocks) * len(transfer_tags)
            dst_counts = [len(target_blocks)] * len(transfer_tags)
            return transfer_tags, dst_blocks, dst_counts, None

        page_tokens = int(self.vllm_config.cache_config.block_size)
        dcp_size = max(
            1,
            int(self.vllm_config.parallel_config.decode_context_parallel_size or 1),
        )
        if not has_draft:
            target_only_tags = [
                tag
                for tag in transfer_tags
                if tag not in (TAG_MM3_DRAFT, TAG_MM3_DRAFT_PACKED)
            ]
            prefix_pages = skip_tokens // (page_tokens * dcp_size)
            dst_blocks = list(target_blocks) * len(target_only_tags)
            dst_counts = [len(target_blocks)] * len(target_only_tags)
            per_tag_skips = [
                prefix_pages * self._stage3_row_geometry[tag][0]
                for tag in target_only_tags
            ]
            return (
                target_only_tags,
                dst_blocks,
                dst_counts,
                per_tag_skips if skip_tokens > 0 else None,
            )
        plan = draft_swa_stage3_transfer_plan(
            num_tokens=num_tokens,
            skip_tokens=skip_tokens,
            sliding_window=draft_window,
            logical_block_tokens=page_tokens * dcp_size,
        )
        dst_blocks: list[int] = []
        dst_counts: list[int] = []
        per_tag_skips: list[int] = []
        for tag in transfer_tags:
            row_bytes = self._stage3_row_geometry[tag][0]
            if tag == TAG_MM3_DRAFT_PACKED:
                assert self._stage3_packed is not None
                draft_blocks = list(
                    self._stage3_packed.draft_recv_rows[destination_req_id]
                )
                if len(draft_blocks) != plan.draft_block_count:
                    raise RuntimeError(
                        "Stage-3 draft packed dst row count mismatch: "
                        f"got {len(draft_blocks)}, expected {plan.draft_block_count}"
                    )
                dst_blocks.extend(draft_blocks)
                dst_counts.append(len(draft_blocks))
                per_tag_skips.append(plan.draft_skip_pages * row_bytes)
            elif tag == TAG_MM3_DRAFT:
                draft_blocks = list(target_blocks[plan.draft_local_offset :])
                if len(draft_blocks) != plan.draft_block_count:
                    raise RuntimeError(
                        "Stage-3 draft unpacked dst block count mismatch: "
                        f"got {len(draft_blocks)}, expected {plan.draft_block_count}"
                    )
                dst_blocks.extend(draft_blocks)
                dst_counts.append(len(draft_blocks))
                per_tag_skips.append(plan.draft_skip_pages * row_bytes)
            else:
                dst_blocks.extend(target_blocks)
                dst_counts.append(len(target_blocks))
                per_tag_skips.append(plan.prefix_pages * row_bytes)
        return (
            transfer_tags,
            dst_blocks,
            dst_counts,
            per_tag_skips if skip_tokens > 0 else None,
        )

    def _stage3_dst_window_blocks_kwarg(
        self,
        destination_req_id: str,
        transfer_tags: Sequence[str],
        dst_counts: Sequence[int],
    ) -> dict[str, Any]:
        """Build optional per-tag ``dst_window_blocks`` kwarg aligned 1:1 with
        ``transfer_tags`` for packed Stage-3 consumer loads."""
        packed = self._stage3_packed
        if (
            packed is None
            or packed.dst_window_blocks <= 0
            or destination_req_id not in packed.windowed_reqs
        ):
            return {}
        window = packed.dst_window_blocks
        windows = [
            window if tag == packed.tag and count > window else 0
            for tag, count in zip(transfer_tags, dst_counts)
        ]
        if not any(windows):
            return {}
        return {"dst_window_blocks": windows}

    def _stage3_dst_skip_bytes(
        self,
        skip_tokens: int,
        transfer_tags: Sequence[str],
        fa_tag_count: int,
    ) -> tuple[int, dict[str, Any]]:
        """Compute total skipped bytes and optional ``dst_skip_bytes`` kwarg."""
        if skip_tokens <= 0:
            return 0, {}
        tail_zeros = [0] * (len(transfer_tags) - fa_tag_count)
        if _use_raiden_minimax_admission():
            from vllm_torchtpu.distributed.kv_transfer.raiden.byte_spans import (
                tag_page_skip_bytes,
            )

            per_tag_skips = tag_page_skip_bytes(
                tag_geometry=self._stage3_row_geometry,
                transfer_tags=transfer_tags[:fa_tag_count],
                skip_tokens=skip_tokens,
                page_tokens=int(self.vllm_config.cache_config.block_size),
                dcp_size=int(
                    self.vllm_config.parallel_config.decode_context_parallel_size or 1
                ),
            )
            return sum(per_tag_skips), {"dst_skip_bytes": per_tag_skips + tail_zeros}
        fa_skip_bytes = self._stage3_fa_skip_bytes(skip_tokens)
        return fa_skip_bytes, {
            "dst_skip_bytes": [fa_skip_bytes] * fa_tag_count + tail_zeros
        }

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

    def _record_pd_send_outcomes(self, outcomes: Mapping[str, str]) -> None:
        if self._pd_send_results is None or not outcomes:
            return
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

    def _stage3_ready_producer_send_terminals(
        self,
    ) -> tuple[set[str], set[str], set[str]]:
        """Returns terminal wire registrations (per slice when sliced).

        Unsliced outcomes are recorded directly into ``_pd_send_results``;
        sliced outcomes wait for base collapse in
        ``_stage3_aggregate_producer_base_terminals``.
        """
        outcomes, self._stage3_send_outcomes = self._stage3_send_outcomes, {}
        unsliced = {
            req_id: outcome
            for req_id, outcome in outcomes.items()
            if req_id not in self._stage3_send_slice_to_base
        }
        self._record_pd_send_outcomes(unsliced)
        done = {r for r, outcome in outcomes.items() if outcome == "done"}
        failed = {r for r, outcome in outcomes.items() if outcome == "failed"}
        cancelled = {r for r, outcome in outcomes.items() if outcome == "cancelled"}
        return done, failed, cancelled

    def _stage3_aggregate_producer_base_terminals(
        self,
        done: set[str],
        failed: set[str],
        cancelled: set[str],
    ) -> tuple[set[str], set[str], set[str]]:
        """Collapse per-slice wire terminals onto scheduler base request IDs.

        Producer KV blocks stay pinned until every slice of a sliced request
        has reached a terminal state; unsliced requests pass straight through.
        Slice-to-base mappings stay populated until the entire base finishes so
        a duplicate slice terminal can never leak as an unsliced request ID.
        """
        base_outcomes: dict[str, str] = {}
        sliced_base_outcomes: dict[str, str] = {}
        for wire_id, outcome in (
            [(r, "done") for r in done]
            + [(r, "failed") for r in failed]
            + [(r, "cancelled") for r in cancelled]
        ):
            base_id = self._stage3_send_slice_to_base.get(wire_id)
            if base_id is None:
                base_outcomes[wire_id] = outcome
                continue
            per_slice = self._stage3_send_slice_outcomes.setdefault(base_id, {})
            per_slice[wire_id] = outcome
            expected = self._stage3_send_slices.get(base_id)
            if expected is None or len(per_slice) < len(expected):
                continue
            self._stage3_send_slices.pop(base_id, None)
            self._stage3_send_slice_outcomes.pop(base_id, None)
            for sid in expected:
                self._stage3_send_slice_to_base.pop(sid, None)
            vals = set(per_slice.values())
            if "failed" in vals:
                collapsed = "failed"
            elif "done" in vals:
                collapsed = "done"
            else:
                collapsed = "cancelled"
            base_outcomes[base_id] = collapsed
            sliced_base_outcomes[base_id] = collapsed
        self._record_pd_send_outcomes(sliced_base_outcomes)
        base_done = {r for r, o in base_outcomes.items() if o == "done"}
        base_failed = {r for r, o in base_outcomes.items() if o == "failed"}
        base_cancelled = {r for r, o in base_outcomes.items() if o == "cancelled"}
        return base_done, base_failed, base_cancelled

    def _cancel_pending_sibling_send_slices(
        self, expired_wire_id: str, facade: Any
    ) -> None:
        """Drop and seal still-queued sibling slices after a TTL expiration.

        Prevents an abandoned multi-slice request from pinning the producer for
        ``ceil(N / R_p)`` sequential TTLs when ``R_p < N``.
        """
        if self._stage3_packed is None:
            return
        base_id = self._stage3_send_slice_to_base.get(expired_wire_id)
        if base_id is None:
            return
        expected = self._stage3_send_slices.get(base_id)
        if not expected:
            return
        dropped = self._stage3_packed.cancel_pending_send_slices(expected)
        for entry in dropped:
            try:
                facade.cancel_request_blocks_if_unclaimed(
                    req_id=entry.slice_req_id, uuid=entry.uuid
                )
            except Exception as exc:  # pylint: disable=broad-except
                logger.warning(
                    "Best-effort seal failed for dropped sibling slice "
                    "req_id=%s uuid=%d: %s",
                    entry.slice_req_id,
                    entry.uuid,
                    exc,
                )
            self._stage3_send_outcomes[entry.slice_req_id] = "cancelled"
        packing_cancelled = self._stage3_packed.cancel_packing_send_slices(expected)
        for slice_req_id, slice_uuid in packing_cancelled:
            try:
                facade.cancel_request_blocks_if_unclaimed(
                    req_id=slice_req_id, uuid=slice_uuid
                )
            except Exception as exc:  # pylint: disable=broad-except
                logger.warning(
                    "Best-effort seal failed for cancelled packing sibling slice "
                    "req_id=%s uuid=%d: %s",
                    slice_req_id,
                    slice_uuid,
                    exc,
                )
            self._stage3_send_outcomes[slice_req_id] = "cancelled"

    def _stage3_bases_with_terminal_sibling(self) -> set[str]:
        bases = {
            base_id
            for base_id, outcomes in self._stage3_send_slice_outcomes.items()
            if outcomes
        }
        for sid in self._stage3_send_outcomes:
            base_id = self._stage3_send_slice_to_base.get(sid)
            if base_id is not None:
                bases.add(base_id)
        return bases

    def _probe_stage3_registrations(self, facade: Any, now: float) -> None:
        """Observes consumer-side cancellations of this rank's unclaimed
        request-block registrations and queued packed sends in one batch RPC.

        cancel_request_blocks_if_unclaimed retires only the source store's
        registry row and no native transfer terminal follows, so without this
        probe the registration (and vLLM's delayed block free that waits on
        every rank's send terminal) would sit until p2p_wait_pull_timeout.
        Registrations older than the probe interval and still without a
        terminal are batch-queried at most once per interval; a cancelled
        (or vanished) row is recorded as a cancelled terminal, exactly what
        the TTL sweep records for its own cancellation.

        When a sibling slice of a multi-slice request has already reached a
        terminal state, remaining unclaimed sibling slices (registered or
        queued in packed pending_sends) are probed on the same step because
        the consumer cancels skipped prefix slices before pulling the tail
        slice. Under packed staging backpressure, the probe interval is capped
        to ``_STAGE3_FAST_STATUS_PROBE_S`` so cancelled sends do not pin
        staging rows or waste HBM packs while newer sends wait. Queued pending
        sends drop only on ``_STAGE3_REGISTRY_STATUS_CANCELLED`` because an
        unregistered send legitimately reports ``UNKNOWN``."""
        probe_s = dist_utils.get_stage3_status_probe_s()
        probe = getattr(facade, "get_request_block_status", None)
        if probe_s <= 0 or probe is None:
            return
        for req_id in list(self._stage3_status_probe_at):
            if req_id not in self._stage3_registered_sends:
                del self._stage3_status_probe_at[req_id]
        if self._stage3_sibling_fast_probed:
            self._stage3_sibling_fast_probed.intersection_update(
                self._stage3_registered_sends
            )
        packed = self._stage3_packed
        has_backpressure = packed is not None and packed.has_pending_sends
        if has_backpressure:
            assert packed is not None
            pending_ids = packed.pending_send_ids
            for req_id in list(self._stage3_pending_probe_at):
                if req_id not in pending_ids:
                    del self._stage3_pending_probe_at[req_id]
            if self._stage3_pending_sibling_fast_probed:
                self._stage3_pending_sibling_fast_probed.intersection_update(
                    pending_ids
                )
        else:
            self._stage3_pending_probe_at.clear()
            self._stage3_pending_sibling_fast_probed.clear()

        bases_with_terminal_sibling = self._stage3_bases_with_terminal_sibling()
        fast_probe_s = min(probe_s, _STAGE3_FAST_STATUS_PROBE_S)

        reg_due: list[str] = []
        for req_id in self._stage3_registered_sends:
            if (
                req_id in self._stage3_terminal_cleanup
                or req_id in self._stage3_send_outcomes
                or self._stage3_registered_sends[req_id].finish_pending
            ):
                continue
            base_id = self._stage3_send_slice_to_base.get(req_id)
            sibling_terminal = (
                base_id is not None and base_id in bases_with_terminal_sibling
            )
            if sibling_terminal and req_id not in self._stage3_sibling_fast_probed:
                self._stage3_sibling_fast_probed.add(req_id)
                reg_due.append(req_id)
                continue
            effective_probe_s = (
                fast_probe_s if (sibling_terminal or has_backpressure) else probe_s
            )
            last_at = self._stage3_status_probe_at.get(req_id)
            if last_at is None:
                # Grace period: a healthy registration is claimed and
                # completes natively well within one interval.
                self._stage3_status_probe_at[req_id] = now
            elif now - last_at >= effective_probe_s:
                reg_due.append(req_id)

        pending_due: list[tuple[str, Any]] = []
        if has_backpressure:
            assert packed is not None
            for req_id, req_meta in packed.iter_pending_sends():
                base_id = self._stage3_send_slice_to_base.get(req_id)
                sibling_terminal = (
                    base_id is not None and base_id in bases_with_terminal_sibling
                )
                if (
                    sibling_terminal
                    and req_id not in self._stage3_pending_sibling_fast_probed
                ):
                    self._stage3_pending_sibling_fast_probed.add(req_id)
                    pending_due.append((req_id, req_meta))
                    continue
                last_at = self._stage3_pending_probe_at.get(req_id)
                if last_at is None:
                    self._stage3_pending_probe_at[req_id] = now
                elif now - last_at >= fast_probe_s:
                    pending_due.append((req_id, req_meta))

        if not reg_due and not pending_due:
            return
        for req_id in reg_due:
            self._stage3_status_probe_at[req_id] = now
        for req_id, _ in pending_due:
            self._stage3_pending_probe_at[req_id] = now

        keys = [
            (req_id, int(self._stage3_registered_sends[req_id].uuid))
            for req_id in reg_due
        ] + [(req_id, int(req_meta.uuid)) for req_id, req_meta in pending_due]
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
        reg_count = len(reg_due)
        transfer_rank = self._local_raiden_transfer_rank()
        for req_id, status in zip(reg_due, statuses[:reg_count]):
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
                        "transfer_rank": transfer_rank,
                    },
                    sort_keys=True,
                ),
            )
        if not pending_due:
            return
        assert packed is not None
        cancelled = [
            (req_id, req_meta)
            for (req_id, req_meta), status in zip(pending_due, statuses[reg_count:])
            if status == _STAGE3_REGISTRY_STATUS_CANCELLED
        ]
        if not cancelled:
            return
        packed.cancel_pending_send_slices([req_id for req_id, _ in cancelled])
        tombstone_deadline = now + float(dist_utils.get_p2p_wait_pull_timeout())
        for req_id, req_meta in cancelled:
            self._stage3_pending_probe_at.pop(req_id, None)
            self._stage3_pending_sibling_fast_probed.discard(req_id)
            scheduler_ids = tuple(
                int(block_id) for block_id in req_meta.local_block_ids
            )
            self._stage3_terminal_sends[req_id] = _Stage3RegisteredSend(
                uuid=int(req_meta.uuid),
                local_block_ids=scheduler_ids,
                num_tokens=int(req_meta.num_tokens or 0),
                expiration_time=tombstone_deadline,
            )
            self._stage3_send_outcomes[req_id] = "cancelled"
            logger.info(
                "%s",
                json.dumps(
                    {
                        "event": "raiden_stage3_pending_send_cancelled",
                        "req_id": req_id,
                        "uuid": int(req_meta.uuid),
                        "transfer_rank": transfer_rank,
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

    def take_worker_meta(self) -> KVConnectorWorkerMetadata | None:
        if self._pd_send_results is not None:
            return self.take_pd_send_results()
        if (
            self._stage3_early_source_release
            and self._stage3_packed is not None
            and self._stage3_packed.slice_pages <= 0
        ):
            return _PackedStage3WirePending(
                live=set(self._stage3_registered_sends),
                pending_send_pages=self._stage3_packed.pending_send_pages(),
            )
        return None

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
        req_meta: _Stage3LoadMeta,
        synchronous: bool = False,
    ) -> None:
        """Full local hit: cancel the producer's unclaimed request-block
        registration.

        cancel_request_blocks_if_unclaimed is claim-safe — a concurrently
        claimed (in-flight) registration refuses cancellation — and the TTL
        remains the backstop, so this is best-effort fire-and-forget and
        rides a dedicated cancel worker thread instead of the submit workers
        or the model-runner thread."""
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
        release_targets: list[tuple[str, int]] = [(source_req_id, uuid)]
        slice_pages = int(req_meta.stage3_slice_pages or 0)
        num_tokens = int(req_meta.num_tokens or 0)
        if slice_pages > 0 and num_tokens > 0:
            page_tokens = int(self.vllm_config.cache_config.block_size)
            dcp_size = max(
                1,
                int(self.vllm_config.parallel_config.decode_context_parallel_size or 1),
            )
            try:
                plan = stage3_slice_plan(
                    req_id=source_req_id,
                    uuid=uuid,
                    num_tokens=num_tokens,
                    logical_block_tokens=page_tokens * dcp_size,
                    slice_pages=slice_pages,
                )
                release_targets = [(s.slice_req_id, s.slice_uuid) for s in plan.slices]
            except ValueError as exc:
                logger.warning(
                    "Release-only slice expansion failed req_id=%s uuid=%d: %s; "
                    "cancelling base registration only",
                    source_req_id,
                    uuid,
                    exc,
                )

        def _release() -> None:
            for target_req_id, target_uuid in release_targets:
                if self._stage3_source_unreachable(address):
                    return
                cancelled = False
                try:
                    cancelled = bool(
                        facade.cancel_request_blocks_if_unclaimed(
                            req_id=target_req_id, uuid=target_uuid
                        )
                    )
                except Exception as exc:  # pylint: disable=broad-except
                    logger.warning(
                        "Release-only cancellation failed req_id=%s "
                        "uuid=%d: %s (p2p_wait_pull_timeout remains the backstop)",
                        target_req_id,
                        target_uuid,
                        exc,
                    )
                    if self._stage3_source_down(address, exc):
                        self._mark_stage3_source_unreachable(address)
                logger.info(
                    "%s",
                    json.dumps(
                        {
                            "event": "raiden_stage3_release_only",
                            "req_id": target_req_id,
                            "destination_req_id": destination_req_id,
                            "uuid": target_uuid,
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
        self._stage3_cancel_queue.put(_release)
        self._ensure_stage3_cancel_worker()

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
            if not isinstance(req_meta, _Stage3LoadMeta):
                raise TypeError(
                    "Stage-3 consumer requires controller load metadata, got "
                    f"{type(req_meta).__name__}"
                )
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
            existing_uuid = self._stage3_submitted_loads.get(destination_req_id)
            if existing_uuid is not None:
                existing_meta = self._stage3_submitted_load_metas.get(
                    destination_req_id
                )
                if (
                    existing_uuid != uuid
                    or self._stage3_submitted_load_tokens.get(destination_req_id)
                    != num_tokens
                    or (
                        existing_meta is not None
                        and existing_meta.source_req_id != source_req_id
                    )
                ):
                    raise ValueError(
                        "Conflicting duplicate Stage-3 load submission for "
                        f"req_id={destination_req_id}"
                    )
                continue
            local_blocks = list(req_meta.local_block_ids)
            page_tokens = int(self.vllm_config.cache_config.block_size)
            dcp_size = max(
                1,
                int(self.vllm_config.parallel_config.decode_context_parallel_size or 1),
            )
            logical_block_tokens = page_tokens * dcp_size
            slice_pages = int(req_meta.stage3_slice_pages or 0)
            slice_plan = None
            if slice_pages > 0:
                if self._stage3_packed is None:
                    logger.error(
                        "Stage-3 sliced load for destination_req_id=%s rejected: "
                        "consumer packed staging is disabled",
                        destination_req_id,
                    )
                    self._load_block_ids[destination_req_id] = local_blocks
                    self._record_stage3_load_failure(destination_req_id, local_blocks)
                    if tp_group is None or self.tp_rank == 0:
                        self._stage3_release_producer_registration(
                            destination_req_id, req_meta, synchronous=synchronous
                        )
                    continue
                try:
                    candidate_plan = stage3_slice_plan(
                        req_id=source_req_id,
                        uuid=uuid,
                        num_tokens=num_tokens,
                        logical_block_tokens=logical_block_tokens,
                        slice_pages=slice_pages,
                        skip_tokens=int(req_meta.skip_tokens or 0),
                    )
                    expected_local = (
                        candidate_plan.num_pages - candidate_plan.prefix_pages
                    )
                    if len(local_blocks) != expected_local:
                        raise ValueError(
                            "Stage-3 sliced load block count mismatch: "
                            f"got {len(local_blocks)}, expected {expected_local}"
                        )
                except ValueError as exc:
                    logger.error(
                        "Stage-3 sliced load for destination_req_id=%s rejected: %s",
                        destination_req_id,
                        exc,
                    )
                    self._load_block_ids[destination_req_id] = local_blocks
                    self._record_stage3_load_failure(destination_req_id, local_blocks)
                    if tp_group is None or self.tp_rank == 0:
                        self._stage3_release_producer_registration(
                            destination_req_id, req_meta, synchronous=synchronous
                        )
                    continue
                if len(candidate_plan.slices) > 1:
                    slice_plan = candidate_plan

            if slice_plan is not None:
                self._submit_stage3_sliced_load(
                    destination_req_id=destination_req_id,
                    req_meta=req_meta,
                    uuid=uuid,
                    num_tokens=num_tokens,
                    local_blocks=local_blocks,
                    logical_block_tokens=logical_block_tokens,
                    slice_plan=slice_plan,
                    tp_group=tp_group,
                    synchronous=synchronous,
                )
                continue

            try:
                self._bind_stage3_request_ids(destination_req_id, source_req_id)
            except ValueError as exc:
                logger.error(
                    "Stage-3 load for destination_req_id=%s rejected: %s",
                    destination_req_id,
                    exc,
                )
                self._load_block_ids[destination_req_id] = local_blocks
                self._record_stage3_load_failure(destination_req_id, local_blocks)
                continue
            self._stage3_submitted_loads[destination_req_id] = uuid
            self._stage3_submitted_load_tokens[destination_req_id] = num_tokens
            self._stage3_submitted_load_metas[destination_req_id] = req_meta
            self._stage3_load_start_times[destination_req_id] = time.perf_counter()
            self._load_block_ids[destination_req_id] = local_blocks
            if self._stage3_packed is not None:
                if not self._stage3_packed.enqueue_load(
                    req_id=destination_req_id,
                    req_meta=req_meta,
                    local_blocks=local_blocks,
                    synchronous=synchronous,
                    logical_block_tokens=logical_block_tokens,
                ):
                    logger.error(
                        "Stage-3 packed load block count %d out of range [1, %d] "
                        "for req_id=%s destination_req_id=%s uuid=%d",
                        len(local_blocks),
                        self._stage3_packed.max_transfer_rows,
                        source_req_id,
                        destination_req_id,
                        uuid,
                    )
                    self._record_stage3_load_failure(destination_req_id, local_blocks)
                    if tp_group is None or self.tp_rank == 0:
                        self._stage3_release_producer_registration(
                            destination_req_id, req_meta, synchronous=synchronous
                        )
                continue
            self._dispatch_one_stage3_load(
                destination_req_id=destination_req_id,
                req_meta=req_meta,
                dst_transfer_blocks=local_blocks,
                dst_controller_address=dst_controller_address,
                tp_group=tp_group,
                synchronous=synchronous,
            )

        if self._stage3_packed is not None:
            # With the overlap drain on, queued loads are dispatched after the
            # forward is issued (overlap_stage3_load_drain) or, in a step with
            # no forward, by get_finished. Both run later in this same step,
            # so this pre-forward drain is skipped. The knob is process-wide,
            # so every TP rank skips it and the collectives stay in lockstep.
            if synchronous or not dist_utils.get_stage3_overlap_load_drain_enabled():
                self._drain_stage3_packed_pending_loads()
            while synchronous and self._stage3_packed.has_pending_loads:
                if not self._stage3_packed.recv_rows:
                    raise RuntimeError(
                        "Stage-3 packed inline load deadlocked with no active "
                        "staging rows to drain"
                    )
                pending_local = self._stage3_packed.pending_local_active_loads(
                    self.tp_rank
                )
                if pending_local:
                    self._wait_for_recving(pending_local)
                self._stage3_packed.wait_for_unpacks()
                self._drain_stage3_packed_pending_loads()

        if tp_group is not None and synchronous:
            self._drain_stage3_submit_outcomes()

    def _submit_stage3_sliced_load(
        self,
        *,
        destination_req_id: str,
        req_meta: _Stage3LoadMeta,
        uuid: int,
        num_tokens: int,
        local_blocks: list[int],
        logical_block_tokens: int,
        slice_plan: Any,
        tp_group: Any,
        synchronous: bool,
    ) -> None:
        """Fan out a multi-slice packed consumer load into per-slice children."""
        assert self._stage3_packed is not None
        needed = slice_plan.needed_slices
        child_specs: list[tuple[str, _Stage3LoadMeta, list[int]]] = []
        reject_reason: str | None = None
        for s in needed:
            child_dst_id = f"{destination_req_id}#s{s.slice_index}"
            existing_src = self._stage3_source_req_ids.get(child_dst_id)
            if existing_src is not None and existing_src != s.slice_req_id:
                reject_reason = f"conflicting source binding for {child_dst_id!r}"
                break
            existing_dst = self._stage3_destination_req_ids.get(s.slice_req_id)
            if existing_dst is not None and existing_dst != child_dst_id:
                reject_reason = (
                    f"source {s.slice_req_id!r} already bound to {existing_dst!r}"
                )
                break
            child_blocks = local_blocks[s.local_start : s.local_end]
            child_meta = dataclasses.replace(
                req_meta,
                uuid=s.slice_uuid,
                source_req_id=s.slice_req_id,
                local_block_ids=child_blocks,
                num_tokens=s.slice_num_tokens,
                skip_tokens=s.skip_pages * logical_block_tokens,
                stage3_slice_pages=0,
                has_draft=s.has_draft,
                report_completion=False,
            )
            if not self._stage3_packed.load_fits(
                req_meta=child_meta,
                local_blocks=child_blocks,
                logical_block_tokens=logical_block_tokens,
            ):
                reject_reason = (
                    f"slice {s.slice_req_id} does not fit packed staging "
                    f"(blocks={len(child_blocks)}, "
                    f"max_transfer_rows={self._stage3_packed.max_transfer_rows})"
                )
                break
            child_specs.append((child_dst_id, child_meta, child_blocks))
        if reject_reason is not None or not child_specs:
            logger.error(
                "Stage-3 sliced load for destination_req_id=%s rejected: %s",
                destination_req_id,
                reject_reason or "no needed slices",
            )
            self._load_block_ids[destination_req_id] = local_blocks
            self._record_stage3_load_failure(destination_req_id, local_blocks)
            if tp_group is None or self.tp_rank == 0:
                self._stage3_release_producer_registration(
                    destination_req_id, req_meta, synchronous=synchronous
                )
            return
        now_perf = time.perf_counter()
        self._stage3_submitted_loads[destination_req_id] = uuid
        self._stage3_submitted_load_tokens[destination_req_id] = num_tokens
        self._stage3_submitted_load_metas[destination_req_id] = req_meta
        self._stage3_load_start_times[destination_req_id] = now_perf
        self._load_block_ids[destination_req_id] = local_blocks
        child_ids = {child_dst_id for child_dst_id, _, _ in child_specs}
        self._stage3_recv_slices[destination_req_id] = child_ids
        self._stage3_recv_slice_outcomes[destination_req_id] = {}
        for child_dst_id in child_ids:
            self._stage3_recv_slice_to_base[child_dst_id] = destination_req_id
        if slice_plan.skipped_slices and (tp_group is None or self.tp_rank == 0):
            for skipped in slice_plan.skipped_slices:
                skip_meta = dataclasses.replace(
                    req_meta,
                    uuid=skipped.slice_uuid,
                    source_req_id=skipped.slice_req_id,
                    local_block_ids=[],
                    num_tokens=skipped.slice_num_tokens,
                    skip_tokens=0,
                    stage3_slice_pages=0,
                    has_draft=skipped.has_draft,
                    release_only=True,
                    report_completion=False,
                )
                self._stage3_release_producer_registration(
                    f"{destination_req_id}#s{skipped.slice_index}",
                    skip_meta,
                    synchronous=synchronous,
                )
        for child_dst_id, child_meta, child_blocks in child_specs:
            self._bind_stage3_request_ids(child_dst_id, child_meta.source_req_id)
            self._stage3_submitted_loads[child_dst_id] = int(child_meta.uuid)
            self._stage3_submitted_load_tokens[child_dst_id] = int(
                child_meta.num_tokens
            )
            self._stage3_submitted_load_metas[child_dst_id] = child_meta
            self._stage3_load_start_times[child_dst_id] = now_perf
            self._load_block_ids[child_dst_id] = child_blocks
            enqueued = self._stage3_packed.enqueue_load(
                req_id=child_dst_id,
                req_meta=child_meta,
                local_blocks=child_blocks,
                synchronous=synchronous,
                logical_block_tokens=logical_block_tokens,
            )
            assert enqueued

    def _dispatch_one_stage3_load(
        self,
        *,
        destination_req_id: str,
        req_meta: _Stage3LoadMeta,
        dst_transfer_blocks: list[int],
        dst_controller_address: str,
        tp_group: Any,
        synchronous: bool,
    ) -> None:
        uuid = int(req_meta.uuid)
        num_tokens = int(req_meta.num_tokens)
        source_req_id = req_meta.source_req_id
        local_blocks = self._load_block_ids[destination_req_id]
        if synchronous and self._stage3_sharded_consumer() and not self._stage3_kimi:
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
                    local_blocks=dst_transfer_blocks,
                    dst_controller_address=dst_controller_address,
                    dst_units=self._raiden_destination_work_units(),
                )
            if tp_group is not None:
                outcome = tp_group.broadcast_object(outcome, src=0)
            assert outcome is not None
            status, submit_ms, error_text, skip_tokens, fa_skip_bytes = outcome
            if status == "failed":
                # FA D5 lookup and local validation fail before receiver
                # arming, so no late H2D is possible.
                self._record_stage3_load_failure(destination_req_id, local_blocks)
                logger.error(
                    "Stage-3 controller transfer failed before receiver "
                    "arming req_id=%s destination_req_id=%s uuid=%d: %s",
                    source_req_id,
                    destination_req_id,
                    uuid,
                    error_text,
                )
                return
            if status == "uncertain":
                # Generic RPC rejection can occur after receiver arming.
                # Keep the request blocked and accept native terminal
                # records; only surface recompute after manager failure or
                # a full post-RPC manager timeout.
                self._stage3_controller_accepted.add(destination_req_id)
                deadline = time.time() + float(dist_utils.get_p2p_wait_pull_timeout())
                self._stage3_pending_controller_failures[destination_req_id] = deadline
                logger.error(
                    "Stage-3 controller transfer outcome uncertain; "
                    "waiting for native terminal state req_id=%s "
                    "destination_req_id=%s uuid=%d: %s",
                    source_req_id,
                    destination_req_id,
                    uuid,
                    error_text,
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
            return
        if (
            tp_group is not None
            and not synchronous
            and self._stage3_sharded_consumer()
            and self.tp_rank != 0
        ):
            is_ready = self._validate_stage3_follower_load(
                destination_req_id=destination_req_id,
                req_meta=req_meta,
                dst_transfer_blocks=dst_transfer_blocks,
            )
            ready = self._stage3_all_gather_objects(tp_group, is_ready)
            if not all(ready):
                self._record_stage3_load_failure(destination_req_id, local_blocks)
                return
            self._stage3_tp_submits.add(destination_req_id)
            self._stage3_inflight_submits.add(destination_req_id)
            return
        pending = self._build_stage3_pending_submit(
            destination_req_id=destination_req_id,
            req_meta=req_meta,
            dst_transfer_blocks=dst_transfer_blocks,
            dst_controller_address=dst_controller_address,
            tp_group=tp_group,
            synchronous=synchronous,
        )
        if tp_group is not None:
            pending.task = self._stage_stage3_submit_task(pending, synchronous)
            ready = self._stage3_all_gather_objects(tp_group, pending.task is not None)
            if not all(ready):
                pending.task = None
                self._record_stage3_load_failure(destination_req_id, local_blocks)
                return
        self._submit_staged_stage3_pending(pending, synchronous)

    def _stage3_all_gather_objects(self, tp_group: Any, obj: Any) -> list[Any]:
        return self._stage3_all_gather(tp_group, obj)

    def _validate_stage3_follower_load(
        self,
        *,
        destination_req_id: str,
        req_meta: _Stage3LoadMeta,
        dst_transfer_blocks: list[int],
    ) -> bool:
        """Lightweight local layout validation for sharded-consumer followers.

        Avoids building RPC facades, RaidenId lists, and call_kwargs that
        non-leader ranks immediately discard, while preserving single-rank
        validation vetoes.
        """
        try:
            if not str(req_meta.src_controller_address).strip():
                raise ValueError("empty Stage-3 source controller address")
            parallelism = int(req_meta.src_parallelism)
            expected = int(tpu_envs.TPU_RAIDEN_TRANSFER_PARALLELISM)
            if parallelism != expected:
                raise ValueError(
                    "Stage-3 source parallelism does not match destination "
                    f"configuration: source={parallelism}, destination={expected}"
                )
            if _engine_is_pipeline(self.vllm_config):
                pp_size = _pipeline_parallel_size(self.vllm_config)
                if parallelism != pp_size:
                    raise ValueError(
                        "A pipeline decode stage pulls from the prefill stage "
                        "with the same layers, so both engines need the same "
                        f"stage count: source={parallelism}, decode={pp_size}"
                    )
            skip_tokens = int(req_meta.skip_tokens)
            if _use_raiden_dsv4_admission():
                group_blocks = self._stage3_dsv4_group_blocks(
                    req_meta, int(req_meta.num_tokens)
                )
                for pool in self._stage3_dsv4_plan:
                    _ = group_blocks[pool.plan_position]
                if skip_tokens > 0:
                    self._stage3_fa_skip_bytes(skip_tokens)
            elif _use_raiden_minimax_admission():
                transfer_tags, _, _, minimax_skips = (
                    self._stage3_minimax_transfer_targets(
                        destination_req_id=destination_req_id,
                        num_tokens=int(req_meta.num_tokens),
                        skip_tokens=skip_tokens,
                        target_blocks=dst_transfer_blocks,
                        has_draft=req_meta.has_draft,
                    )
                )
                if minimax_skips is None and skip_tokens > 0:
                    self._stage3_dst_skip_bytes(
                        skip_tokens, transfer_tags, len(transfer_tags)
                    )
            else:
                if not _use_raiden_glm_admission():
                    self._stage3_fa_registration_tags()
                if skip_tokens > 0:
                    self._stage3_fa_skip_bytes(skip_tokens)
            if self._stage3_state_group_count:
                mamba_ids = req_meta.mamba_state_block_ids
                if not mamba_ids or len(mamba_ids) != self._stage3_state_group_count:
                    raise RuntimeError(
                        "GDN state load requires one destination state "
                        "block per mamba group"
                    )
                for _, ordinal in self._stage3_state_registration_tags():
                    int(mamba_ids[ordinal])
        except Exception as exc:  # pylint: disable=broad-except
            logger.error(
                "Stage-3 controller transfer failed before receiver "
                "arming req_id=%s destination_req_id=%s uuid=%d: %s",
                req_meta.source_req_id,
                destination_req_id,
                int(req_meta.uuid),
                exc,
            )
            return False
        return True

    def _build_stage3_pending_submit(
        self,
        *,
        destination_req_id: str,
        req_meta: _Stage3LoadMeta,
        dst_transfer_blocks: list[int],
        dst_controller_address: str,
        tp_group: Any,
        synchronous: bool,
    ) -> _Stage3PendingSubmit:
        uuid = int(req_meta.uuid)
        num_tokens = int(req_meta.num_tokens)
        source_req_id = req_meta.source_req_id
        local_blocks = self._load_block_ids[destination_req_id]
        now = time.time()
        retry_state = self._stage3_packed_retry_state.get(destination_req_id)
        if retry_state is not None:
            defer_deadline, first_attempt_s, wait_logged, retry_count = retry_state
        else:
            defer_wait_s = (
                dist_utils.get_stage3_registration_wait_s()
                if not synchronous and dist_utils.get_stage3_deferred_submit_enabled()
                else None
            )
            defer_deadline = None if defer_wait_s is None else now + defer_wait_s
            first_attempt_s = now
            wait_logged = False
            retry_count = 0
        return _Stage3PendingSubmit(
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
            defer_deadline=defer_deadline,
            first_attempt_s=first_attempt_s,
            wait_logged=wait_logged,
            transfer_blocks=list(dst_transfer_blocks),
            retry_count=retry_count,
        )

    def _submit_staged_stage3_pending(
        self, pending: _Stage3PendingSubmit, synchronous: bool
    ) -> None:
        with TraceAnnotation(
            "KV_Cache_Decode_Submit_Load",
            uuid=pending.uuid,
            request_id=str(pending.destination_req_id),
            source_req_id=str(pending.source_req_id),
            num_tokens=pending.num_tokens,
            num_blocks=len(pending.local_blocks),
        ):
            self._dispatch_stage3_load_submit(pending, synchronous)

    def _dispatch_stage3_packed_wave(
        self,
        *,
        wave: list[tuple[str, _Stage3LoadMeta, list[int], bool]],
        dst_controller_address: str,
        tp_group: Any,
    ) -> None:
        """Dispatch a wave of packed Stage-3 consumer loads, batching the TP
        pre-arm readiness collective across async slices into one collective
        per wave."""
        if tp_group is None or len(wave) <= 1 or any(sync for _, _, _, sync in wave):
            for req_id, req_meta, dst_rows, synchronous in wave:
                self._dispatch_one_stage3_load(
                    destination_req_id=req_id,
                    req_meta=req_meta,
                    dst_transfer_blocks=dst_rows,
                    dst_controller_address=dst_controller_address,
                    tp_group=tp_group,
                    synchronous=synchronous,
                )
            return
        if self._stage3_sharded_consumer() and self.tp_rank != 0:
            local_ready = [
                self._validate_stage3_follower_load(
                    destination_req_id=req_id,
                    req_meta=req_meta,
                    dst_transfer_blocks=dst_rows,
                )
                for req_id, req_meta, dst_rows, _ in wave
            ]
            gathered = self._stage3_all_gather_objects(tp_group, local_ready)
            for idx, (req_id, _, _, _) in enumerate(wave):
                if not all(vec is not None and vec[idx] for vec in gathered):
                    self._record_stage3_load_failure(
                        req_id, self._load_block_ids[req_id]
                    )
                    continue
                self._stage3_tp_submits.add(req_id)
                self._stage3_inflight_submits.add(req_id)
            return
        pendings: list[_Stage3PendingSubmit] = []
        local_ready = []
        for req_id, req_meta, dst_rows, _ in wave:
            pending = self._build_stage3_pending_submit(
                destination_req_id=req_id,
                req_meta=req_meta,
                dst_transfer_blocks=dst_rows,
                dst_controller_address=dst_controller_address,
                tp_group=tp_group,
                synchronous=False,
            )
            pending.task = self._stage_stage3_submit_task(pending, False)
            pendings.append(pending)
            local_ready.append(pending.task is not None)
        gathered = self._stage3_all_gather_objects(tp_group, local_ready)
        for idx, pending in enumerate(pendings):
            if not all(vec is not None and vec[idx] for vec in gathered):
                pending.task = None
                self._record_stage3_load_failure(
                    pending.destination_req_id, pending.local_blocks
                )
                continue
            self._submit_staged_stage3_pending(pending, False)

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
            # ONE transfer carries every replicated cache class; tag
            # order fixes the H2D order ranks executor-side (the first
            # tag = group 0 uploads first). Each tag replays over the
            # same destination pages.
            minimax_skips: list[int] | None = None
            if _use_raiden_dsv4_admission():
                # Each DSv4 tag replays over its own group's pages rather than
                # one shared list. Disjoint block IDs are the only thing
                # separating the caches that alias one array.
                group_blocks = self._stage3_dsv4_group_blocks(
                    req_meta, pending.num_tokens
                )
                transfer_tags = []
                dst_blocks = []
                dst_counts = []
                for pool in self._stage3_dsv4_plan:
                    pages = group_blocks[pool.plan_position].pages
                    transfer_tags.append(pool.tag)
                    dst_blocks.extend(pages)
                    dst_counts.append(len(pages))
            else:
                transfer_blocks = (
                    pending.transfer_blocks
                    if pending.transfer_blocks is not None
                    else local_blocks
                )
                if _use_raiden_minimax_admission():
                    (
                        transfer_tags,
                        dst_blocks,
                        dst_counts,
                        minimax_skips,
                    ) = self._stage3_minimax_transfer_targets(
                        destination_req_id=destination_req_id,
                        num_tokens=pending.num_tokens,
                        skip_tokens=req_meta.skip_tokens,
                        target_blocks=transfer_blocks,
                        has_draft=req_meta.has_draft,
                    )
                else:
                    if _use_raiden_glm_admission():
                        transfer_tags = list(self._stage3_row_geometry)
                    else:
                        transfer_tags = self._stage3_fa_registration_tags()
                    dst_blocks = list(transfer_blocks) * len(transfer_tags)
                    dst_counts = [len(transfer_blocks)] * len(transfer_tags)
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
            # Prefix-aware suffix pull: clip the FA global destination
            # byte space at the locally-cached prefix; GDN state classes
            # are not prefix-decomposable and always transfer whole
            # (skip 0). Omit the kwarg entirely when there is no clip so
            # skip-free requests stay byte-identical on the wire.
            skip_tokens = req_meta.skip_tokens
            if minimax_skips is not None:
                tail_zeros = [0] * (len(transfer_tags) - fa_tag_count)
                fa_skip_bytes = sum(minimax_skips)
                clip_kwargs: dict[str, Any] = {
                    "dst_skip_bytes": minimax_skips + tail_zeros
                }
            else:
                fa_skip_bytes, clip_kwargs = self._stage3_dst_skip_bytes(
                    skip_tokens, transfer_tags, fa_tag_count
                )
            window_kwargs = self._stage3_dst_window_blocks_kwarg(
                destination_req_id, transfer_tags, dst_counts
            )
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
                **window_kwargs,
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
                pending.task = None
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

    def _ensure_stage3_cancel_worker(self) -> None:
        if self._stage3_cancel_thread is not None:
            return
        thread = threading.Thread(
            target=self._stage3_cancel_worker_loop,
            name=f"raiden-stage3-cancel-r{self.tp_rank}",
            daemon=True,
        )
        thread.start()
        self._stage3_cancel_thread = thread

    def _stage3_cancel_worker_loop(self) -> None:
        while True:
            task = self._stage3_cancel_queue.get()
            try:
                task()
            finally:
                self._stage3_cancel_queue.task_done()

    def _stage3_submit_worker_loop(self) -> None:
        while True:
            task = self._stage3_submit_queue.get()
            try:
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
            # Drop the stack traceback so failed retry outcomes do not retain
            # frame references into ``task``/``pending`` across Gen-2 GC.
            error = exc.with_traceback(None)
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
            pending.task = None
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
                # scheduler step): in packed mode release staging rows and
                # re-queue at the tail of pending_loads so unregistered loads
                # cannot deadlock against registered loads holding producer
                # staging rows; otherwise park for a per-step re-attempt.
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
                if self._stage3_packed is not None:
                    # Break pending <-> task reference cycle before requeueing;
                    # packed mode rebuilds the task with freshly allocated rows.
                    pending.task = None
                    retry_max_s = max(
                        dist_utils.get_stage3_packed_retry_max_interval_s(),
                        _STAGE3_REGISTRATION_REATTEMPT_MIN_INTERVAL_S,
                    )
                    backoff_s = min(
                        retry_max_s,
                        _STAGE3_REGISTRATION_REATTEMPT_MIN_INTERVAL_S
                        * (2 ** min(pending.retry_count, 10)),
                    )
                    if outcome.attempted_at + backoff_s >= pending.defer_deadline:
                        backoff_s = _STAGE3_REGISTRATION_REATTEMPT_MIN_INTERVAL_S
                    self._stage3_packed_retry_state[destination_req_id] = (
                        pending.defer_deadline,
                        pending.first_attempt_s,
                        pending.wait_logged,
                        pending.retry_count + 1,
                    )
                    not_before = outcome.attempted_at + backoff_s
                    if self._stage3_sharded_consumer():
                        self._stage3_packed_deferred_requeue[destination_req_id] = (
                            not_before,
                            pending.defer_deadline,
                        )
                    else:
                        self._stage3_packed.requeue_unarmed_load(
                            req_id=destination_req_id,
                            req_meta=pending.req_meta,
                            synchronous=False,
                            release_rows=True,
                            not_before=not_before,
                            deadline=pending.defer_deadline,
                        )
                    return
                self._stage3_pending_submits[destination_req_id] = pending
                return
            pending.task = None
            cancelled_registration = (
                str(exc)
                == (
                    "Remote Controller Server execution failed: Request block "
                    "registration was cancelled for "
                    f"req_id={source_req_id}, uuid={uuid}"
                )
                and destination_req_id not in self._stage3_controller_accepted
                and destination_req_id not in self._stage3_pending_controller_failures
            )
            unsent_connection_failure = (
                str(exc)
                == (
                    "Control RPC connection failed before sending request to "
                    f"{pending.req_meta.src_controller_address.strip()}"
                )
                and destination_req_id not in self._stage3_controller_accepted
                and destination_req_id not in self._stage3_pending_controller_failures
            )
            if (
                missing_registration
                or cancelled_registration
                or unsent_connection_failure
            ):
                # These registration lookup replies precede receiver arming
                # for this submission, and an exact pre-send connection
                # failure never reached the source. Match the connection
                # failure exactly: nested worker errors or a prior uncertain
                # attempt cannot prove that destination blocks are safe to
                # release. Unlike a missing registration, cancellation and
                # connection failure must not be retried against the same
                # source here. A scheduler-finished request also resolves its
                # delayed free.
                self._record_stage3_load_failure(
                    destination_req_id, pending.local_blocks
                )
                logger.error(
                    "Stage-3 controller transfer failed before receiver "
                    "arming req_id=%s destination_req_id=%s uuid=%d: %s",
                    source_req_id,
                    destination_req_id,
                    uuid,
                    exc,
                )
                return
            # Generic RPC rejection can occur after receiver arming.
            # Keep the request blocked and accept native terminal
            # records; only surface recompute after manager failure or
            # a full post-RPC manager timeout.
            self._stage3_packed_retry_state.pop(destination_req_id, None)
            self._stage3_controller_accepted.add(destination_req_id)
            deadline = time.time() + float(dist_utils.get_p2p_wait_pull_timeout())
            self._stage3_pending_controller_failures[destination_req_id] = deadline
            if self._stage3_fail_uncertain_loads_early:
                base_id = self._stage3_recv_slice_to_base.get(destination_req_id)
                fail_blocks = (
                    self._load_block_ids.get(base_id, pending.local_blocks)
                    if base_id is not None
                    else pending.local_blocks
                )
                self._failed_block_ids.update(fail_blocks)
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
        pending.task = None
        self._stage3_packed_retry_state.pop(destination_req_id, None)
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
                elif req_id in self._stage3_packed_deferred_requeue:
                    states[req_id] = "deferred_requeue"
                elif req_id in self._stage3_pending_controller_failures:
                    states[req_id] = "uncertain"
                elif req_id in self._stage3_controller_accepted:
                    states[req_id] = "accepted"
        states = cast(dict[str, str], get_tp_group().broadcast_object(states, src=0))
        for req_id, state in states.items():
            self._stage3_tp_submits.remove(req_id)
            if state == "deferred_requeue":
                if self.tp_rank != 0:
                    self._stage3_inflight_submits.remove(req_id)
                not_before, deadline = self._stage3_packed_deferred_requeue.pop(
                    req_id, (0.0, None)
                )
                req_meta = self._stage3_submitted_load_metas.get(req_id)
                assert self._stage3_packed is not None and req_meta is not None
                self._stage3_packed.requeue_unarmed_load(
                    req_id=req_id,
                    req_meta=req_meta,
                    synchronous=False,
                    release_rows=(self.tp_rank == 0),
                    not_before=not_before,
                    deadline=deadline,
                )
                continue
            self._stage3_packed_deferred_requeue.pop(req_id, None)
            if self.tp_rank == 0:
                continue
            self._stage3_inflight_submits.remove(req_id)
            if state == "failed":
                self._record_stage3_load_failure(req_id, self._load_block_ids[req_id])
            else:
                self._stage3_controller_accepted.add(req_id)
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
            self._expand_stage3_recv_req_ids(finished_req_ids)
            | self._stage3_finished_loads_pending_cleanup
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

    def _raiden_destination_work_units(self) -> list:
        """Every TP worker of this decode engine, in tp_rank order (the
        sibling RaidenIds differ only in transfer_rank = tp_rank)."""
        if self.tp_size <= 1:
            return [self._raiden_work_unit]
        cache_key = (
            int(self.tp_size),
            self.dp_rank,
            self.is_producer,
            _engine_is_pipeline(self.vllm_config),
            str(tpu_envs.TPU_RAIDEN_JOB_NAME).strip(),
            self._raiden_engine_id(),
        )
        new_id_fn = self._new_raiden_id
        rpc_mod = sys.modules.get("tpu_sync.rpc.raiden_controller")
        rpc_cls = vars(rpc_mod).get("RaidenId") if rpc_mod is not None else None
        cached = self._stage3_dst_units_cache
        if (
            cached is not None
            and self._stage3_dst_units_cache_key == cache_key
            and cached[0] == new_id_fn
            and cached[1] is rpc_mod
            and cached[2] is rpc_cls
        ):
            return list(cached[3])
        units = [
            new_id_fn(self._raiden_work_unit_fields(rank))
            for rank in range(int(self.tp_size))
        ]
        self._stage3_dst_units_cache_key = cache_key
        loaded_rpc = sys.modules.get("tpu_sync.rpc.raiden_controller")
        loaded_cls = (
            vars(loaded_rpc).get("RaidenId") if loaded_rpc is not None else None
        )
        self._stage3_dst_units_cache = (
            new_id_fn,
            loaded_rpc,
            loaded_cls,
            units,
        )
        return list(units)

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
            # ONE transfer carries every replicated cache class; tag
            # order fixes the H2D order ranks executor-side (the first
            # tag = group 0 uploads first). Each tag replays over the
            # same destination pages.
            skip_tokens = int(req_meta.skip_tokens or 0)
            minimax_skips: list[int] | None = None
            if _use_raiden_minimax_admission():
                (
                    transfer_tags,
                    dst_blocks,
                    dst_counts,
                    minimax_skips,
                ) = self._stage3_minimax_transfer_targets(
                    destination_req_id=destination_req_id,
                    num_tokens=num_tokens,
                    skip_tokens=skip_tokens,
                    target_blocks=local_blocks,
                    has_draft=req_meta.has_draft,
                )
            else:
                transfer_tags = (
                    list(self._stage3_row_geometry)
                    if _use_raiden_glm_admission()
                    else self._stage3_fa_registration_tags()
                )
                dst_blocks = list(local_blocks) * len(transfer_tags)
                dst_counts = [len(local_blocks)] * len(transfer_tags)
            fa_tag_count = len(transfer_tags)
            mamba_state_block_ids = getattr(req_meta, "mamba_state_block_ids", None)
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
            # Prefix-aware suffix pull: clip the FA global destination
            # byte space at the locally-cached prefix; GDN state classes
            # are not prefix-decomposable and always transfer whole
            # (skip 0). Omit the kwarg entirely when there is no clip so
            # skip-free requests stay byte-identical on the wire.
            if minimax_skips is not None:
                tail_zeros = [0] * (len(transfer_tags) - fa_tag_count)
                fa_skip_bytes = sum(minimax_skips)
                clip_kwargs = {"dst_skip_bytes": minimax_skips + tail_zeros}
            else:
                fa_skip_bytes, clip_kwargs = self._stage3_dst_skip_bytes(
                    skip_tokens, transfer_tags, fa_tag_count
                )
            window_kwargs = self._stage3_dst_window_blocks_kwarg(
                destination_req_id, transfer_tags, dst_counts
            )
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
                **window_kwargs,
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
            return ("uncertain", None, str(exc), 0, 0)
        return ("accepted", submit_ms, "", skip_tokens, fa_skip_bytes)

    def get_finished(
        self, finished_req_ids: set[str] | None = None
    ) -> tuple[set[str], set[str]]:
        engine = self._ensure_raiden_transfer_engine()
        # A request aborted in WAITING_FOR_REMOTE_KVS is scheduler-finished,
        # but vLLM deliberately delays freeing its blocks until this connector
        # reports a receive terminal. Record finished_req_ids upfront so
        # _drain_stage3_pending_submits and _poll_finished immediately see the
        # abort in the same pass.
        cleanup_req_ids: set[str] = set()
        if finished_req_ids:
            for req_id in self._expand_stage3_recv_req_ids(finished_req_ids):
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
        if self.is_producer and self._raiden_stage3_enabled():
            # The scheduler finished these requests: their registrations
            # made ahead of the finish start the TTL clock and the status
            # probe.
            now = time.time()
            for req_id in finished_req_ids or ():
                registration = self._stage3_registered_sends.get(req_id)
                if registration is not None and registration.finish_pending:
                    self._stage3_registered_sends[req_id] = dataclasses.replace(
                        registration,
                        finish_pending=False,
                        expiration_time=now
                        + float(dist_utils.get_p2p_wait_pull_timeout()),
                    )
        self._poll_finished(engine)
        if not self.is_producer and self._stage3_packed is not None:
            if not self._stage3_load_drained_this_step:
                self._drain_stage3_packed_pending_loads(
                    finished_req_ids=finished_req_ids
                )
            self._stage3_load_drained_this_step = False
            self._flush_stage3_synced_outcomes()
        done_sending = self._done_sending
        if self.is_producer and self._raiden_stage3_enabled():
            done_sending = done_sending - self._stage3_reported_sends
            self._stage3_reported_sends.update(done_sending)
        # Report failed recvs as finished too, so the scheduler stops waiting in
        # WAITING_FOR_REMOTE_KVS until the API timeout; the affected blocks are
        # surfaced via get_block_ids_with_load_errors() in the same pass so vLLM
        # recomputes them rather than running with absent KV.
        recv_finished = self._done_recving | self._failed_recving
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
        cleanup_tp_group = (
            self._stage3_tp_group()
            if not self.is_producer and self._stage3_sharded_consumer()
            else None
        )
        for req_id in cleanup_req_ids:
            is_recv_child = req_id in self._stage3_recv_slice_to_base
            is_recv_sliced_base = req_id in self._stage3_recv_slices
            req_meta = self._stage3_submitted_load_metas.pop(req_id, None)
            if (
                not self.is_producer
                and not is_recv_child
                and req_id in self._load_block_ids
                and req_id not in self._reported_recving
            ):
                done_recving.add(req_id)
                if req_meta is not None and not is_recv_sliced_base:
                    self._stage3_release_producer_registration(req_id, req_meta)
            elif (
                not self.is_producer
                and not is_recv_sliced_base
                and req_meta is not None
                and (
                    req_id in self._failed_recving
                    or req_id not in self._stage3_controller_accepted
                )
                and (not is_recv_child or cleanup_tp_group is None or self.tp_rank == 0)
            ):
                self._stage3_release_producer_registration(req_id, req_meta)
            self._stage3_recv_slice_to_base.pop(req_id, None)
            self._stage3_recv_slices.pop(req_id, None)
            self._stage3_recv_slice_outcomes.pop(req_id, None)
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
            self._stage3_submitted_loads.pop(req_id, None)
            self._stage3_submitted_load_tokens.pop(req_id, None)
            self._stage3_load_start_times.pop(req_id, None)
            self._stage3_controller_accepted.discard(req_id)
            self._stage3_pending_controller_failures.pop(req_id, None)
            self._stage3_pending_submits.pop(req_id, None)
            self._stage3_packed_retry_state.pop(req_id, None)
            self._stage3_packed_deferred_requeue.pop(req_id, None)
            if self._stage3_packed is not None:
                self._stage3_packed.clear_retry_tracking(req_id)
            self._stage3_tp_submits.discard(req_id)
            self._stage3_deferred_native_failures.pop(req_id, None)
            self._stage3_terminal_loads.discard(req_id)
            self._stage3_finished_loads_pending_cleanup.discard(req_id)
        self._done_sending = set()
        self._done_recving = set()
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

    def _flush_stage3_synced_outcomes(self) -> None:
        if (
            self.is_producer
            or self._stage3_packed is None
            or not self._stage3_packed.sync_unpack
        ):
            return
        synced_done, synced_failed, synced_aborted = (
            self._stage3_packed.flush_synced_outcomes(
                finished_loads_pending_cleanup=(
                    self._stage3_finished_loads_pending_cleanup
                ),
                load_block_ids=self._load_block_ids,
            )
        )
        synced_ok = [*synced_done, *synced_aborted]
        if not synced_ok and not synced_failed:
            return
        self._stage3_terminal_loads.update(synced_ok)
        self._stage3_terminal_loads.update(synced_failed)
        direct_done, direct_failed = self._stage3_apply_consumer_recv_terminals(
            synced_ok, synced_failed
        )
        self._done_recving.update(direct_done)
        newly_failed = set(direct_failed) - self._failed_recving
        self._failed_recving.update(direct_failed)
        for req_id in newly_failed:
            blocks = self._load_block_ids.get(req_id)
            if blocks:
                self._failed_block_ids.update(blocks)
        if direct_failed:
            logger.error(
                "TPURaidenConnectorWorker rank%d --> failed_recving=%s",
                self.tp_rank,
                direct_failed,
            )

    def _stage3_apply_consumer_recv_terminals(
        self,
        done_recving: Sequence[str],
        failed_recving: Sequence[str],
    ) -> tuple[list[str], list[str]]:
        direct_done_recving: list[str] = []
        for req_id in done_recving:
            if req_id in self._stage3_recv_slice_to_base:
                self._apply_stage3_recv_slice_outcome(req_id, failed=False)
            else:
                direct_done_recving.append(req_id)
        direct_failed_recving: list[str] = []
        for req_id in failed_recving:
            if req_id in self._stage3_recv_slice_to_base:
                source_req_id = self._stage3_source_request_id(req_id)
                logger.error(
                    "Stage-3 receiver slice native transfer failed req_id=%s "
                    "destination_req_id=%s uuid=%s",
                    source_req_id,
                    req_id,
                    self._stage3_submitted_loads.get(req_id, "unknown"),
                )
                self._apply_stage3_recv_slice_outcome(req_id, failed=True)
            else:
                direct_failed_recving.append(req_id)
        return direct_done_recving, direct_failed_recving

    def _log_stage3_consumer_wire_outcomes(
        self,
        done_recving: Sequence[str],
        failed_recving: Sequence[str],
    ) -> None:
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

    def _poll_finished(self, engine: "KVCacheManager") -> None:
        if (
            not self.is_producer
            and self._raiden_stage3_enabled()
            and not self._stage3_sharded_consumer()
        ):
            self._drain_stage3_submit_outcomes()
        done_sending, done_recving, failed_recving = engine.poll_stats()
        sender_failures: set[str] = set()
        cancelled_sends: set[str] = set()
        if self.is_producer and not self._raiden_stage3_enabled():
            for req_id in done_sending:
                self._legacy_registered_sends.discard(str(req_id))
            for req_id in failed_recving:
                self._legacy_registered_sends.discard(str(req_id))
        elif not self.is_producer and not self._raiden_stage3_enabled():
            for req_id in done_recving:
                self._legacy_submitted_loads.discard(str(req_id))
            for req_id in failed_recving:
                self._legacy_submitted_loads.discard(str(req_id))
        if self.is_producer and self._raiden_stage3_enabled():
            if (
                self._stage3_packed is not None
                and self._stage3_packed.has_packing_sends
            ):
                self._drain_stage3_packed_packing_sends(wait=False)
            # The native manager's third tuple is named failed_recving for
            # historical pull semantics, but ReshardPush sender failures are
            # reported there too. Native completion is per transfer plan, so
            # record the connector-private state siblings and collapse them
            # with FA onto the one base ID known to vLLM.
            self._stage3_record_producer_send_terminals(done_sending, failed_recving)
            failed_recving = []
        elif self._raiden_stage3_enabled():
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
            if self._stage3_packed is not None and self._stage3_packed.sync_unpack:
                buf_done, buf_failed, done_recving, failed_recving = (
                    self._stage3_packed.record_wire_outcomes(
                        tp_rank=self.tp_rank,
                        done_recving=done_recving,
                        failed_recving=failed_recving,
                        expired_uncertain=expired_uncertain,
                        finished_loads_pending_cleanup=(
                            self._stage3_finished_loads_pending_cleanup
                        ),
                    )
                )
                self._log_stage3_consumer_wire_outcomes(
                    [r for r in buf_done if r not in self._stage3_recv_slice_to_base],
                    [r for r in buf_failed if r not in self._stage3_recv_slice_to_base],
                )
            self._stage3_terminal_loads.update(done_recving)
            self._stage3_terminal_loads.update(failed_recving)
            if self._stage3_packed is not None and (
                not self._stage3_packed.sync_unpack or done_recving or failed_recving
            ):
                self._stage3_packed.handle_transfer_outcomes(
                    done_recving=done_recving,
                    failed_recving=failed_recving,
                    expired_uncertain=expired_uncertain,
                    finished_loads_pending_cleanup=self._stage3_finished_loads_pending_cleanup,
                    load_block_ids=self._load_block_ids,
                )
            done_recving, failed_recving = self._stage3_apply_consumer_recv_terminals(
                done_recving, failed_recving
            )
        wire_done_sending: set[str] = set()
        wire_sender_failures: set[str] = set()
        wire_cancelled_sends: set[str] = set()
        if self.is_producer and self._raiden_stage3_enabled():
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
                        self._stage3_send_outcomes[req_id] = "cancelled"
                        self._cancel_pending_sibling_send_slices(req_id, facade)
            wire_done_sending, wire_sender_failures, wire_cancelled_sends = (
                self._stage3_ready_producer_send_terminals()
            )
            done_sending, sender_failures, cancelled_sends = (
                self._stage3_aggregate_producer_base_terminals(
                    wire_done_sending, wire_sender_failures, wire_cancelled_sends
                )
            )
            if wire_cancelled_sends:
                logger.warning(
                    "TPURaidenConnectorWorker rank%d --> safely cancelled "
                    "unclaimed Stage-3 sends=%s",
                    self.tp_rank,
                    sorted(wire_cancelled_sends),
                )
        native_terminal_sends = set(done_sending) | sender_failures
        terminal_sends = native_terminal_sends | cancelled_sends
        self._done_sending.update(terminal_sends)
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
        if wire_sender_failures or sender_failures:
            logger.error(
                "TPURaidenConnectorWorker rank%d --> failed_sending=%s",
                self.tp_rank,
                wire_sender_failures or sender_failures,
            )
        if self.is_producer and self._raiden_stage3_enabled():
            transfer_rank = self._local_raiden_transfer_rank()
            for req_id in wire_done_sending:
                registration = self._stage3_registered_sends.get(req_id)
                if (
                    registration is not None
                    and req_id not in self._stage3_terminal_cleanup
                ):
                    logger.info(
                        "%s",
                        json.dumps(
                            {
                                "event": "raiden_stage3_sender_complete",
                                "req_id": req_id,
                                "uuid": registration.uuid,
                                "num_tokens": registration.num_tokens,
                                "transfer_rank": transfer_rank,
                            },
                            sort_keys=True,
                        ),
                    )
            for req_id in wire_sender_failures:
                registration = self._stage3_registered_sends.get(req_id)
                logger.error(
                    "Stage-3 producer native transfer failed req_id=%s "
                    "uuid=%s transfer_rank=%d",
                    req_id,
                    registration.uuid if registration is not None else "unknown",
                    transfer_rank,
                )
        elif self._raiden_stage3_enabled():
            self._log_stage3_consumer_wire_outcomes(done_recving, failed_recving)
        if self.is_producer and self._raiden_stage3_enabled():
            for req_id in wire_done_sending | wire_sender_failures:
                self._stage3_terminal_cleanup[req_id] = True
            if dist_utils.get_stage3_dst_window_blocks() > 0:
                self._stage3_failed_send_quarantine.update(wire_sender_failures)
            for req_id in wire_cancelled_sends:
                self._stage3_terminal_cleanup[req_id] = False
        if (
            self._stage3_terminal_cleanup
            and self.is_producer
            and self._raiden_stage3_enabled()
        ):
            facade, _ = self._require_stage3_controller()
            # Iterate accumulated terminal sends, not only this poll's delta.
            # If the controller RPC fails, get_finished propagates the error
            # and the retained entry is retried on the next poll instead of
            # leaking until registry TTL.
            for req_id, force_release in list(self._stage3_terminal_cleanup.items()):
                registration = self._stage3_registered_sends.get(req_id)
                if registration is None:
                    self._stage3_terminal_cleanup.pop(req_id, None)
                    self._stage3_failed_send_quarantine.discard(req_id)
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
                self._stage3_status_probe_at.pop(req_id, None)
                self._stage3_sibling_fast_probed.discard(req_id)
                del self._stage3_terminal_cleanup[req_id]
                failed_send = req_id in self._stage3_failed_send_quarantine
                self._stage3_failed_send_quarantine.discard(req_id)
                if self._stage3_packed is not None:
                    if failed_send:
                        self._stage3_packed.quarantine_send_rows(
                            req_id, self._stage3_packed_reclaim_delay_s()
                        )
                    else:
                        self._stage3_packed.release_send_rows(req_id)
            if (
                self._stage3_packed is not None
                and self._stage3_packed.has_pending_sends
            ):
                self._drain_stage3_packed_pending_sends()
        if (
            self.is_producer
            and self._stage3_packed is not None
            and self._stage3_packed.has_send_quarantine
        ):
            self._stage3_packed.reclaim_expired_send_quarantine()
            if self._stage3_packed.has_pending_sends:
                self._drain_stage3_packed_pending_sends()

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
            finished = (
                self._done_recving | self._failed_recving | self._stage3_terminal_loads
            )
            if req_ids <= finished:
                return
            self._poll_finished(engine)
            finished = (
                self._done_recving | self._failed_recving | self._stage3_terminal_loads
            )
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
        if self.runner is None:
            raise RuntimeError("register_runner must be called before transfer")
        engine = self._construct_raiden_transfer_engine(
            self._flattened_kv_cache_tensors()
        )
        self._raiden_transfer_engine = engine
        return engine

    def _construct_raiden_transfer_engine(
        self, kv_caches: list[Any], *, num_slots: int | None = None
    ) -> "KVCacheManager":
        max_blocks = self._max_request_blocks()
        if self._stage3_packed is not None:
            max_blocks = min(max_blocks, self._stage3_packed.max_transfer_rows)
        if num_slots is None:
            num_slots = self._num_raiden_slots(max_blocks)
        stage3_enabled = self._raiden_stage3_enabled()
        endpoint_rank, node_id = self._raiden_endpoint_identity()
        local_control_port = self._rank_control_port(
            self.kv_transfer_port, rank=endpoint_rank
        )
        manager_kwargs: dict[str, Any] = dict(
            kv_caches=kv_caches,
            node_id=node_id,
            local_control_port=local_control_port,
            max_blocks=max_blocks,
            num_slots=num_slots,
            timeout_s=float(dist_utils.get_p2p_wait_pull_timeout()),
        )
        if stage3_enabled:
            manager_kwargs.update(
                listener_port=0,
                # Send workers (pooled TCP sockets) per peer. Streams per push
                # still come from the registered transfer_parallelism.
                parallelism=(
                    max(
                        self._raiden_transfer_parallelism(),
                        int(tpu_envs.TPU_RAIDEN_STAGE3_SOCKETS_PER_PEER),
                    )
                    if self.is_producer
                    else 1
                ),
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
            "legacy_control_port=%d data_endpoint=%s listener_endpoint=%s "
            "max_blocks=%d num_slots=%d",
            self.tp_rank,
            local_control_port,
            str(getattr(engine, "transfer_address", "")),
            str(getattr(engine, "listener_address", "")),
            max_blocks,
            num_slots,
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

        The endpoint rank offsets the control port. A Stage-3 producer and
        every pipeline stage are their own endpoint and node (the transfer
        rank); a non-pipelined consumer is one endpoint per engine, its
        node being the data-parallel replica.
        """
        stage3_enabled = self._raiden_stage3_enabled()
        if stage3_enabled and (
            self.is_producer or _engine_is_pipeline(self.vllm_config)
        ):
            rank = self._local_raiden_transfer_rank()
            return rank, rank
        if stage3_enabled:
            return self.tp_rank, self.dp_rank
        return self.tp_rank, self.tp_rank

    def _rank_control_port(self, base_port: int, *, rank: int | None = None) -> int:
        if rank is None:
            rank = self.tp_rank
        return int(base_port) + 2 * int(rank)

    def _resolve_remote_endpoint(self, req_meta: LoadMeta) -> str:
        if isinstance(req_meta.remote_host, list):
            # If the producer is sharded across nodes, fetch the shard from
            # the same counterpart node. Otherwise, fetch everything from the one node.
            node_idx = self.node_id if len(req_meta.remote_host) > 1 else 0
            host = req_meta.remote_host[node_idx]
            base_port = int(cast(list[int], req_meta.remote_port)[node_idx])
            # Per-node bases already carry the node offset (each entry is that
            # node's first-rank control port), so dial with the node-local rank.
            ranks_per_node = max(1, self.tp_size // len(req_meta.remote_host))
            local_rank = self.tp_rank - node_idx * ranks_per_node
            return f"{host}:{self._rank_control_port(base_port, rank=local_rank)}"
        host = req_meta.remote_host
        base_port = int(cast(int, req_meta.remote_port))
        return f"{host}:{self._rank_control_port(base_port)}"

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
        address the same block). A storage holding a pool of unknown kind
        reports 0, which keeps it on the full host mirror (see
        RESHARD_BOUNDED_STAGING_DESIGN.md).
        """
        from vllm_torchtpu.distributed.kv_transfer.raiden import pool_manifest as rpm

        group_of_layer: dict[str, int] = {}
        for index, group in enumerate(kv_cache_groups or ()):
            for layer_name in getattr(group, "layer_names", ()):
                group_of_layer[str(layer_name)] = index
        fa_pages = int(self._max_request_blocks())
        # storage -> {block table: blocks one transfer touches from it}
        tables_by_storage: dict[int, dict[Any, int]] = {}
        full_mirror: set[int] = set()
        for pool in manifest.pools:
            tag = str(pool.tag)
            storage = int(pool.storage_index)
            if tag == rpm.TAG_MM3_PACKED and self._stage3_packed is not None:
                blocks = min(fa_pages, self._stage3_packed.max_transfer_rows)
            elif (
                tag == rpm.TAG_MM3_DRAFT_PACKED
                and self._stage3_packed is not None
                and self._stage3_packed.draft_num_rows > 0
            ):
                blocks = min(fa_pages, self._stage3_packed.draft_num_rows)
            elif tag.startswith(rpm.TAG_FA) or tag.startswith(rpm.MM3_TAG_PREFIX):
                blocks = fa_pages
            elif tag.startswith(rpm.TAG_GDN_CONV) or tag.startswith(rpm.TAG_GDN_SSM):
                blocks = 1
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
        return hints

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
                "storages=%d",
                staging.get("mode"),
                staging.get("leases"),
                staging.get("bounded_storage_bytes_per_shard"),
                staging.get("full_storage_bytes_per_shard"),
                len(staging.get("storages") or ()),
            )
        else:
            logger.info("Raiden host staging mode=full (legacy tpu_sync)")
        return summary

    def _num_raiden_slots(self, max_blocks: int) -> int:
        override = dist_utils.get_raiden_transfer_num_slots()
        if override > 0:
            return override
        assert self.runner is not None
        # Sum per-block bytes over every flattened tensor: cache entries
        # can be heterogeneous e.g. split MLA nope/rope tesnsor list
        # and DSA indexer tensor.
        bytes_per_slot = 0
        for kv_tensor in self._flattened_kv_cache_tensors():
            tensor_bytes = kv_tensor.element_size() * max_blocks
            for dim in kv_tensor.shape[1:]:
                tensor_bytes *= int(dim)
            bytes_per_slot += tensor_bytes
        per_rank_budget = int(dist_utils.get_kv_shm_pool_gb() * (1024**3))
        per_rank_budget //= max(1, self.tp_size)
        return max(1, per_rank_budget // max(1, bytes_per_slot))


def get_uuid() -> int:
    int128 = uuid4().int
    # Stay under 64-bit so JSON-encoded responses through the proxy are safe.
    return int128 >> 78
