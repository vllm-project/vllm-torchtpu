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

import concurrent.futures
import copy
import dataclasses
import importlib
import json
import queue
import threading
import time
from collections import OrderedDict
from collections.abc import Iterable, Sequence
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
from vllm.utils.math_utils import round_down
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.kv_cache_interface import KVCacheConfig, MambaSpec
from vllm.v1.request import RequestStatus

from vllm_torchtpu.tracing.annotation import TraceAnnotation

if TYPE_CHECKING:
    from tpu_sync.api.torch.kv_cache_manager import KVCacheManager
    from vllm.v1.core.kv_cache_manager import KVCacheBlocks
    from vllm.v1.request import Request

import vllm_torchtpu.distributed.utils as dist_utils
from vllm_torchtpu import envs as tpu_envs
from vllm_torchtpu.distributed.kv_transfer import kv_scatter
from vllm_torchtpu.distributed.kv_transfer.connector_metadata import (
    LoadMeta,
    ReqId,
    SendMeta,
    TPUConnectorMetadata,
)
from vllm_torchtpu.distributed.kv_transfer.connector_options import (
    RaidenTransferOptions,
    read_options,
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
from vllm_torchtpu.runner.tpu_runner import TPUModelRunner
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
_STAGE3_REGISTRATION_CANCELLED_ERROR = "Request block registration was cancelled"

# Attempts per complete_request_blocks RPC under the async_complete option (see
# _submit_stage3_async_complete) before the failure is raised, and the wait
# between two attempts.
_STAGE3_ASYNC_COMPLETE_MAX_ATTEMPTS = 5
_STAGE3_ASYNC_COMPLETE_RETRY_S = 0.1
# complete_request_blocks calls slower than this are logged, sync or async.
_STAGE3_COMPLETE_SLOW_MS = 100.0
# The async_register side thread starts once the step's forward is dispatched,
# or after this long, whichever comes first.
_STAGE3_ASYNC_REGISTER_DELAY_S = 0.010


def _log_slow_stage3_complete(
    rank: int, req_id: str, start: float, *, asynchronous: bool
) -> None:
    elapsed_ms = (time.perf_counter() - start) * 1000
    if elapsed_ms >= _STAGE3_COMPLETE_SLOW_MS:
        logger.info(
            "TPURaidenConnectorWorker rank%d --> complete_request_blocks "
            "took %.1f ms req_id=%s async=%s",
            rank,
            elapsed_ms,
            req_id,
            asynchronous,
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


def _is_kimi(vllm_config: VllmConfig) -> bool:
    return getattr(vllm_config.model_config, "architecture", None) in (
        "KimiK3ForConditionalGeneration",
        "KimiLinearForCausalLM",
    )


def _uses_tp_stage3_source(vllm_config: VllmConfig) -> bool:
    """Whether the producer's TP ranks are transfer ranks."""
    return (_use_raiden_glm_admission() and not _engine_is_pipeline(vllm_config)) or (
        bool(tpu_envs.TPU_USE_RAIDEN_KV_CACHE_MANAGER)
        and bool(tpu_envs.TPU_RAIDEN_KIMIK3_ADMISSION)
        and _is_kimi(vllm_config)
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


def _use_raiden_connector(vllm_config: VllmConfig) -> bool:
    if _use_raiden_stage3_transport():
        return True
    extra_config = _get_extra_config(vllm_config)
    if "use_raiden_connector" in extra_config:
        return _as_bool(extra_config["use_raiden_connector"])
    return dist_utils.get_use_raiden_connector()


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
            self.connector_worker = None
        elif role == KVConnectorRole.WORKER:
            self.connector_scheduler = None
            self.connector_worker = worker_cls(vllm_config)

    # ---- Scheduler-side methods -----------------------------------------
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

    def register_runner(self, runner: TPUModelRunner) -> None:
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
        """No-op. See comment in vllm_torchtpu's TPUConnector: reqs_to_send is
        only populated after the request finishes prefill, at which point
        total_num_scheduled_tokens may be 0 and wait_for_save is not called
        by the KVConnectorModelRunnerMixin. We run the send from
        start_load_kv -> process_send_load instead."""
        pass

    def get_finished(self, finished_req_ids: set[str]) -> tuple[set[str], set[str]]:
        assert self.connector_worker is not None
        return self.connector_worker.get_finished(finished_req_ids)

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

    def update_connector_output(self, connector_output: Any) -> None:
        """Retires scheduler-side Stage-3 dedup state on real completion."""
        scheduler = self.connector_scheduler
        if scheduler is not None and hasattr(scheduler, "update_connector_output"):
            scheduler.update_connector_output(connector_output)


class TPURaidenConnector(TPUConnector):
    """Explicit Raiden connector class for callers that prefer connector name
    selection over ``kv_connector_extra_config.use_raiden_connector``."""

    force_raiden_connector = True

    def build_connector_worker_meta(self) -> RaidenSendResults | None:
        assert self.connector_worker is not None, (
            "Raiden worker metadata must be collected from the worker role"
        )
        worker = cast(TPURaidenConnectorWorker, self.connector_worker)
        return worker.take_pd_send_results()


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
        self._stage3_fa_group_index = 0
        self._stage3_transfer_groups: tuple[_Stage3TransferGroup, ...] = ()
        self._stage3_mamba_group_indices: list[int] = []
        self._stage3_mamba_num_speculative_blocks: int = 0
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
        if _use_raiden_glm_admission() and params["dst_dcp_size"] > 1:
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

    def update_connector_output(self, connector_output: Any) -> None:
        for req_id in connector_output.finished_sending or ():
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


def _raiden_worker_configs(vllm_config: VllmConfig) -> list[VllmConfig]:
    """The engine configs this engine builds a ``TPURaidenConnectorWorker``
    from: its own if its connector runs one, else each MultiConnector child's
    that does. The classes resolve as vLLM resolves them, and a child's config
    is its entry with the engine's ``engine_id``, as MultiConnector builds it.
    """
    from vllm.config import KVTransferConfig
    from vllm.distributed.kv_transfer.kv_connector.factory import KVConnectorFactory
    from vllm.distributed.kv_transfer.kv_connector.v1.multi_connector import (
        MultiConnector,
    )

    transfer = vllm_config.kv_transfer_config
    if transfer is None or not transfer.kv_connector:
        return []
    connector_cls = KVConnectorFactory.get_connector_class(transfer)
    if issubclass(connector_cls, MultiConnector):
        configs = []
        for entry in transfer.kv_connector_extra_config.get("connectors", []):
            child = copy.copy(vllm_config)
            child.kv_transfer_config = KVTransferConfig(
                **entry, engine_id=transfer.engine_id
            )
            configs.extend(_raiden_worker_configs(child))
        return configs
    if issubclass(connector_cls, TPUConnector) and (
        connector_cls.force_raiden_connector or _use_raiden_connector(vllm_config)
    ):
        return [vllm_config]
    return []


def _stage3_inline_registration_admission(vllm_config: VllmConfig) -> str | None:
    """The pool admission whose Stage-3 producer registers its request blocks
    inline in ``process_send_load``, which ``async_register`` does not cover,
    or None for the default admission path."""
    if _use_raiden_dsv4_admission():
        return "TPU_RAIDEN_DSV4_ADMISSION"
    if _use_raiden_glm_admission():
        return "TPU_RAIDEN_GLM_ADMISSION"
    if _uses_tp_stage3_source(vllm_config):
        return "TPU_RAIDEN_KIMIK3_ADMISSION"
    return None


def check_raiden_connector_options(vllm_config: VllmConfig) -> None:
    """Raise ValueError, before the model loads, for a setting the engine's
    ``TPURaidenConnectorWorker`` would ignore: a removed environment variable
    that is still set, or a connector option this engine cannot apply. Run
    from ``TpuPlatform.check_and_update_config``; ``read_options`` also refuses
    an option of the wrong type or of another connector here."""
    configs = _raiden_worker_configs(vllm_config)
    if not configs:
        return
    # The variables async_complete replaced, still set, are refused.
    tpu_envs.check_removed_raiden_envs()
    for config in configs:
        transfer = config.kv_transfer_config
        assert transfer is not None
        options = read_options(RaidenTransferOptions, _get_extra_config(config))
        for name in ("async_complete", "async_register"):
            if not getattr(options, name):
                continue
            if not transfer.is_kv_producer:
                # Both act on a producer's sends; a consumer would ignore them.
                raise ValueError(
                    f"kv_connector_extra_config[{name!r}] applies to a KV "
                    f"producer, not to kv_role {transfer.kv_role!r}"
                )
            if not _use_raiden_stage3_transport():
                # Only the Stage-3 producer's registration and poll read them.
                raise ValueError(
                    f"kv_connector_extra_config[{name!r}] applies to the "
                    "Stage-3 transport (TPU_KV_RESHARD_TRANSPORT=raiden), "
                    f"not to {str(tpu_envs.TPU_KV_RESHARD_TRANSPORT)!r}"
                )
        admission = _stage3_inline_registration_admission(config)
        if options.async_register and admission is not None:
            raise ValueError(
                "kv_connector_extra_config['async_register'] applies to the "
                f"default pool admission, not to {admission}, whose producer "
                "registers its request blocks inline"
            )
        if options.late_poll:
            _check_late_poll(config)


def _check_late_poll(vllm_config: VllmConfig) -> None:
    """Raise ValueError where ``late_poll`` could not report a load."""
    transfer = vllm_config.kv_transfer_config
    assert transfer is not None
    if transfer.is_kv_producer:
        # A producer loads nothing, so late_poll_finished_recving would
        # always answer an empty set.
        raise ValueError(
            "kv_connector_extra_config['late_poll'] applies to a KV "
            f"consumer, not to kv_role {transfer.kv_role!r}"
        )
    if not _use_raiden_stage3_transport():
        # late_poll_finished_recving reports Stage-3 loads only; on the
        # default transport it would answer an empty set on every call
        # while TPUWorker still wrapped each step output.
        raise ValueError(
            "kv_connector_extra_config['late_poll'] applies to the Stage-3 "
            "transport (TPU_KV_RESHARD_TRANSPORT=raiden), not to "
            f"{str(tpu_envs.TPU_KV_RESHARD_TRANSPORT)!r}"
        )
    if not vllm_config.scheduler_config.async_scheduling:
        # TPUWorker late-polls only an asynchronous step output.
        raise ValueError(
            "kv_connector_extra_config['late_poll'] needs async scheduling "
            "(--async-scheduling)"
        )
    if dist_utils.get_raiden_inline_load():
        # The inline-load wait polls for its own loads before the first
        # forward; a late poll on the async output thread could take their
        # native done records and leave the wait spinning until the pull
        # timeout.
        raise ValueError(
            "kv_connector_extra_config['late_poll'] cannot be combined "
            "with TPU_RAIDEN_INLINE_LOAD"
        )


class TPURaidenConnectorWorker:
    """Worker-side integration for the opt-in Raiden transfer backend.

    Python owns vLLM request metadata only. Raiden C++ owns host slots, D2H,
    H2H, H2D, readiness, and completion state.
    """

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
        # Bounded-staging sub-transfer window: full-attention destination
        # pages one sub-transfer may carry (0 = whole request). Derived at
        # pool admission from TPU_RAIDEN_POOL_STAGING_BUDGET_MB /
        # _WINDOW_BLOCKS; requested from the source controller per load.
        self._stage3_fa_window_blocks = 0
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
        # Opt-in connector options; off keeps the synchronous behaviour. The
        # platform's config check refused, before the model loaded, the ones
        # this engine cannot apply (check_raiden_connector_options).
        options = read_options(RaidenTransferOptions, _get_extra_config(vllm_config))
        self._async_complete = options.async_complete
        self._async_register = options.async_register
        # Public: TPUWorker reads it to find the connectors it late-polls.
        self.late_poll_enabled = options.late_poll
        # async_complete: complete_request_blocks RPCs in flight on a
        # background thread, keyed by req_id -> (future, uuid).
        self._stage3_complete_futures: dict[str, tuple[Any, int]] = {}
        self._stage3_complete_executor: Any | None = None
        self._stage3_complete_local = threading.local()
        self._stage3_reported_sends: set[str] = set()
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
        # async_register: native send terminals (req_id -> failed) that arrive
        # while the request's registration is still on the side thread, which
        # records the registration after its controller RPC returns. The
        # registration applies the terminal when it lands.
        self._stage3_early_send_terminals: dict[str, bool] = {}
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
        self._failed_recving: set[str] = set()
        self._suppress_done_recving: set[str] = set()
        # Report each req's recv-completion to the scheduler at most once. vLLM's
        # _update_from_kv_xfer_finished asserts a finished_recving req is still
        # WAITING_FOR_REMOTE_KVS (or finished); a duplicate/late report (after
        # the req was admitted -> RUNNING) trips that assert.
        self._reported_recving: set[str] = set()
        # Guards the receive bookkeeping that late_poll_finished_recving (the
        # async output thread) shares with the model-runner thread's poll.
        self._stage3_poll_lock = threading.RLock()
        # Native terminal records a late poll consumed but did not report;
        # the next model-runner poll replays them ahead of its own.
        self._stage3_late_native: list[tuple[list, list, list]] = []
        # The trace annotations of the loads a late poll reported; the next
        # model-runner poll writes them (_report_stage3_load_complete).
        self._stage3_late_annotations: list[dict[str, Any]] = []
        # Producer registrations handed to the side thread (the
        # async_register option): one future per step, the
        # request ids it carries, and the thread's own controller client.
        self._stage3_register_executor: concurrent.futures.ThreadPoolExecutor | None = (
            None
        )
        self._stage3_register_futures: list[
            tuple[concurrent.futures.Future, frozenset[str]]
        ] = []
        # req_id -> side-thread steps that carry it and have not ended yet.
        # Written under _stage3_poll_lock, so a poll and a step's end never
        # interleave.
        self._stage3_pending_registrations: dict[str, int] = {}
        self._stage3_register_local = threading.local()
        # Set by get_finished once the step's forward is dispatched; the
        # side thread starts on it or after the configured delay.
        self._stage3_register_gate = threading.Event()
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
                    if self._raiden_stage3_enabled()
                    else len(self._legacy_registered_sends)
                )
                self.transfer_stats.record_prefill_queue_length(prefill_queue_len)
            else:
                decode_queue_len = (
                    len(self._stage3_submitted_loads) - len(self._stage3_terminal_loads)
                    if self._raiden_stage3_enabled()
                    else len(self._legacy_submitted_loads)
                )
                self.transfer_stats.record_decode_queue_length(decode_queue_len)

        if not self.transfer_stats.is_empty():
            return self.transfer_stats.clone_and_reset()
        return None

    def register_runner(self, runner: TPUModelRunner) -> None:
        self.runner = runner
        manager_enabled = bool(tpu_envs.TPU_USE_RAIDEN_KV_CACHE_MANAGER)
        qwen_admission = manager_enabled and tpu_envs.TPU_RAIDEN_QWEN35_ADMISSION
        kimi_admission = manager_enabled and tpu_envs.TPU_RAIDEN_KIMIK3_ADMISSION
        glm_admission = _use_raiden_glm_admission()
        dsv4_admission = _use_raiden_dsv4_admission()
        selected = [
            name
            for name, enabled in (
                ("TPU_RAIDEN_QWEN35_ADMISSION", qwen_admission),
                ("TPU_RAIDEN_KIMIK3_ADMISSION", kimi_admission),
                ("TPU_RAIDEN_GLM_ADMISSION", glm_admission),
                ("TPU_RAIDEN_DSV4_ADMISSION", dsv4_admission),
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
                "TPU_RAIDEN_GLM_ADMISSION=1 or TPU_RAIDEN_DSV4_ADMISSION=1)"
            )
        if kimi_admission and not self._stage3_kimi:
            raise ValueError(
                "TPU_RAIDEN_KIMIK3_ADMISSION requires "
                "KimiK3ForConditionalGeneration or "
                "KimiLinearForCausalLM"
            )
        if kimi_admission and _use_per_layer_pool_tags():
            raise ValueError("Kimi K3 does not support TPU_RAIDEN_POOL_TAGS_PER_LAYER")
        if self._stage3_kimi and (qwen_admission or glm_admission or dsv4_admission):
            raise ValueError(
                "Kimi K3 requires TPU_RAIDEN_KIMIK3_ADMISSION=1; "
                "Qwen, GLM and DSv4 admission cannot admit Kimi"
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
        self._ensure_raiden_transfer_engine()

    @staticmethod
    def _raiden_stage3_enabled() -> bool:
        return _use_raiden_stage3_transport()

    def _admit_raiden_hybrid_kv_cache(self, runner: TPUModelRunner) -> None:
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

    def _admit_raiden_glm_kv_cache(self, runner: TPUModelRunner) -> None:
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

    def _admit_raiden_dsv4_kv_cache(self, runner: TPUModelRunner) -> None:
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
        if pcp_size != 1 or tp_size not in (1, 2, 4) or dp_size not in (2, 4, 8, 16):
            raise ValueError(
                "Raiden Qwen3.5 admission topology dp{N}_decode or "
                "dp{N}tp{2,4}_decode requires kv_consumer with "
                "prefill_context_parallel_size=1, tensor_parallel_size in "
                "(1, 2, 4), data_parallel_size in (2, 4, 8, 16); got "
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
                synchronize_tensors(self._flattened_kv_cache_tensors(), wait=True)
            if self._raiden_stage3_enabled():
                if _use_raiden_dsv4_admission():
                    self._register_stage3_request_blocks_dsv4(metadata)
                elif _use_raiden_glm_admission() or _uses_tp_stage3_source(
                    self.vllm_config
                ):
                    self._register_stage3_request_row_spans(metadata)
                elif self._async_register:
                    self._submit_stage3_registration(metadata)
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

    def _submit_stage3_registration(self, metadata: TPUConnectorMetadata) -> None:
        """Hands one step's producer registrations to the side thread.

        The span lowering and the controller RPCs then overlap the forward
        this step dispatches instead of delaying it. The work holds the GIL,
        so the thread starts only once the model-runner thread has dispatched
        the forward (get_finished sets the gate) or after
        _STAGE3_ASYNC_REGISTER_DELAY_S, whichever comes first.
        Steps keep their order on the one worker thread. The thread uses its
        own controller client; the bookkeeping it writes is taken under
        _stage3_poll_lock, and get_finished waits for the registration of a
        request before it acts on that request's finish.
        """
        if self._stage3_register_executor is None:
            self._stage3_register_executor = concurrent.futures.ThreadPoolExecutor(
                max_workers=1, thread_name_prefix="raiden-register"
            )
        _, address = self._require_stage3_controller()
        req_ids = frozenset(metadata.reqs_to_send) | frozenset(metadata.reqs_to_release)
        gate = threading.Event()
        self._stage3_register_gate = gate
        delay_s = _STAGE3_ASYNC_REGISTER_DELAY_S

        def _run() -> None:
            gate.wait(delay_s)
            try:
                facade = getattr(self._stage3_register_local, "facade", None)
                if facade is None:
                    facade = self._new_raiden_controller_facade(address)
                    self._stage3_register_local.facade = facade
                self._register_stage3_request_blocks(metadata, facade=facade)
            finally:
                self._settle_stage3_early_send_terminals(req_ids)

        # The step's requests count as pending only once the executor has
        # taken the step, so a refused submit leaves no count behind. The
        # step's settle takes the same lock, so it cannot end the count first.
        with self._stage3_poll_lock:
            future = self._stage3_register_executor.submit(_run)
            pending = self._stage3_pending_registrations
            for req_id in req_ids:
                pending[req_id] = pending.get(req_id, 0) + 1
        self._stage3_register_futures.append((future, req_ids))

    def _settle_stage3_early_send_terminals(self, req_ids: frozenset[str]) -> None:
        """Ends a side-thread registration step under the poll lock: its
        requests stop counting as pending, and a terminal still kept for one
        of them is dropped, as an unmatched terminal always was. The record of
        a registration applies its request's kept terminal in the same
        critical section, so what is left belongs to a request the step
        released, met as a tombstoned replay, or failed to register."""
        with self._stage3_poll_lock:
            pending = self._stage3_pending_registrations
            for req_id in req_ids:
                if pending[req_id] == 1:
                    del pending[req_id]
                else:
                    pending[req_id] -= 1
                self._stage3_early_send_terminals.pop(req_id, None)

    def _reap_stage3_registrations(self, finished_req_ids: set[str] | None) -> None:
        """Waits for the registrations of the finished requests and raises
        any registration error on the model-runner thread."""
        if not self._stage3_register_futures:
            return
        wait_for = set(finished_req_ids or ())
        kept: list[tuple[concurrent.futures.Future, frozenset[str]]] = []
        for future, req_ids in self._stage3_register_futures:
            if not future.done() and not (req_ids & wait_for):
                kept.append((future, req_ids))
                continue
            future.result()
        self._stage3_register_futures = kept

    def _register_stage3_request_blocks(
        self, metadata: TPUConnectorMetadata, facade: Any | None = None
    ) -> None:
        """Registers only this PCP rank's interleaved physical source blocks."""
        if facade is None:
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
        with self._stage3_poll_lock:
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
            with self._stage3_poll_lock:
                registration = self._stage3_registered_sends.get(req_id)
                if registration is None or registration.uuid != int(uuid):
                    continue
                del self._stage3_registered_sends[req_id]
                self._stage3_status_probe_next.pop(req_id, None)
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
            # One snapshot of both under the poll lock: the poll retires a
            # registration (its tombstone, then the delete) under the lock, so
            # a replay never sees neither entry for a finished request and
            # registers it again.
            with self._stage3_poll_lock:
                terminal = self._stage3_terminal_sends.get(req_id)
                existing = self._stage3_registered_sends.get(req_id)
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
                with self._stage3_poll_lock:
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
            with self._stage3_poll_lock:
                self._stage3_registered_sends[req_id] = _Stage3RegisteredSend(
                    uuid=uuid,
                    local_block_ids=local_ids,
                    num_tokens=num_tokens,
                    expiration_time=(
                        float("inf") if registered_ahead else expiration_time
                    ),
                    finish_pending=registered_ahead,
                )
                # A native terminal that came in before this record (the
                # transfer can finish before the side thread gets here).
                early_failed = self._stage3_early_send_terminals.pop(req_id, None)
                if early_failed is not None:
                    if early_failed:
                        self._stage3_send_outcomes[req_id] = "failed"
                    else:
                        self._stage3_send_outcomes.setdefault(req_id, "done")
                if not any(reg.spans for reg in pool_spans):
                    # This PCP rank owns no physical page for the request. It
                    # has nevertheless published an empty D5 entry so
                    # controller lookup sees the complete source unit set, and
                    # is terminal immediately: there is no native transfer to
                    # wait for.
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
            if dcp_source:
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
        rpc = importlib.import_module("tpu_sync.rpc.raiden_controller")
        return rpc.RaidenMemoryType.HBM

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
        self._failed_block_ids.update(block_ids)
        self._stage3_terminal_loads.add(req_id)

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
            if self._stage3_registration_pending(req_id):
                early = self._stage3_early_send_terminals
                early[req_id] = failed or early.get(req_id, False)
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

    def _stage3_registration_pending(self, req_id: str) -> bool:
        """Whether a side-thread registration step that carries the request
        has not ended yet. The caller holds _stage3_poll_lock."""
        return req_id in self._stage3_pending_registrations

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

    def _stage3_due_probes(self, facade: Any, now: float) -> list[tuple[str, int]]:
        """The registrations whose consumer-side cancellation the registry
        status probe should check now. The caller holds _stage3_poll_lock.

        cancel_request_blocks_if_unclaimed retires only the source store's
        registry row and no native transfer terminal follows, so without this
        probe the registration (and vLLM's delayed block free that waits on
        every rank's send terminal) would sit until p2p_wait_pull_timeout.
        Registrations older than the probe interval and still without a
        terminal are batch-queried at most once per interval."""
        probe_s = dist_utils.get_stage3_status_probe_s()
        if probe_s <= 0 or getattr(facade, "get_request_block_status", None) is None:
            return []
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
        for req_id in due:
            self._stage3_status_probe_next[req_id] = now + probe_s
        return [
            (req_id, int(self._stage3_registered_sends[req_id].uuid)) for req_id in due
        ]

    def _probe_stage3_registrations(
        self, facade: Any, keys: list[tuple[str, int]]
    ) -> list[int] | None:
        """Queries the registry status of ``keys``; runs without the poll
        lock. None when the probe fails: p2p_wait_pull_timeout remains the
        backstop."""
        if not keys:
            return None
        try:
            statuses = [int(status) for status in facade.get_request_block_status(keys)]
        except Exception as exc:  # pylint: disable=broad-except
            logger.warning(
                "Stage-3 registry status probe failed for %d registrations; "
                "p2p_wait_pull_timeout remains the backstop: %s",
                len(keys),
                exc,
            )
            return None
        if len(statuses) != len(keys):
            raise RuntimeError(
                "Stage-3 registry status probe returned "
                f"{len(statuses)} statuses for {len(keys)} keys"
            )
        return statuses

    def _apply_stage3_probes(
        self, keys: list[tuple[str, int]], statuses: list[int] | None
    ) -> None:
        """Records a cancelled (or vanished) registry row as a cancelled
        terminal, exactly what the TTL sweep records for its own
        cancellation, unless the registration has since changed or found an
        outcome. The caller holds _stage3_poll_lock."""
        if statuses is None:
            return
        for (req_id, uuid), status in zip(keys, statuses):
            if status not in (
                _STAGE3_REGISTRY_STATUS_CANCELLED,
                _STAGE3_REGISTRY_STATUS_UNKNOWN,
            ):
                continue
            registration = self._stage3_registered_sends.get(req_id)
            if (
                registration is None
                or int(registration.uuid) != uuid
                or req_id in self._stage3_send_outcomes
            ):
                continue
            self._stage3_send_outcomes[req_id] = "cancelled"
            logger.info(
                "%s",
                json.dumps(
                    {
                        "event": "raiden_stage3_registration_cancelled",
                        "req_id": req_id,
                        "uuid": uuid,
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
        req_meta: _Stage3LoadMeta,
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
            local_blocks = list(req_meta.local_block_ids)
            self._load_block_ids[destination_req_id] = local_blocks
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
        # Prefix-aware suffix pull: clip the FA global destination byte space
        # at the locally-cached prefix; GDN state classes are not
        # prefix-decomposable and always transfer whole (skip 0). Omit the
        # kwarg entirely when there is no clip so skip-free requests stay
        # byte-identical on the wire.
        skip_tokens = int(getattr(req_meta, "skip_tokens", 0) or 0)
        fa_skip_bytes = 0
        clip_kwargs: dict[str, Any] = {}
        if skip_tokens > 0:
            fa_skip_bytes = self._stage3_fa_skip_bytes(skip_tokens)
            clip_kwargs["dst_skip_bytes"] = [fa_skip_bytes] * fa_tag_count + [0] * (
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

        Called on the model-runner thread: every table it touches pairs with
        the get_finished/get_block_ids_with_load_errors drain of the same
        pass. It takes the receive lock because the late poll reads these
        tables on the async output thread.
        """
        with self._stage3_poll_lock:
            self._apply_stage3_submit_outcome_locked(outcome)

    def _apply_stage3_submit_outcome_locked(
        self, outcome: _Stage3SubmitOutcome
    ) -> None:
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
            if (
                missing_registration
                or cancelled_registration
                or unsent_connection_failure
                or layout_mismatch
            ):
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
                    "Stage-3 controller transfer failed before receiver "
                    "arming req_id=%s destination_req_id=%s uuid=%d: %s%s",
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
                self._failed_block_ids.update(pending.local_blocks)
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
        # The late poll (async output thread) reads these tables under the
        # receive lock; a follower must not let it see a load accepted before
        # its deadline is set, or the deadline set after the report fails it.
        with self._stage3_poll_lock:
            for req_id, state in states.items():
                self._stage3_tp_submits.remove(req_id)
                if self.tp_rank == 0:
                    continue
                self._stage3_inflight_submits.remove(req_id)
                if state == "failed":
                    self._record_stage3_load_failure(
                        req_id, self._load_block_ids[req_id]
                    )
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

    def _raiden_destination_work_units(self) -> list:
        """Every TP worker of this decode engine, in tp_rank order (the
        sibling RaidenIds differ only in transfer_rank = tp_rank)."""
        if self.tp_size <= 1:
            return [self._raiden_work_unit]
        return [
            self._new_raiden_id(self._raiden_work_unit_fields(rank))
            for rank in range(int(self.tp_size))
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
        if self.is_producer and self._raiden_stage3_enabled():
            self._stage3_register_gate.set()
            self._reap_stage3_registrations(finished_req_ids)
            # The scheduler finished these requests: their registrations
            # made ahead of the finish start the TTL clock and the status
            # probe. Under the poll lock, as every write to the registrations.
            now = time.time()
            with self._stage3_poll_lock:
                for req_id in finished_req_ids or ():
                    registration = self._stage3_registered_sends.get(req_id)
                    if registration is not None and registration.finish_pending:
                        self._stage3_registered_sends[req_id] = dataclasses.replace(
                            registration,
                            finish_pending=False,
                            expiration_time=now
                            + float(dist_utils.get_p2p_wait_pull_timeout()),
                        )
        if self.is_producer and self._raiden_stage3_enabled():
            # The poll holds the poll lock around the send state it shares
            # with the async_register side thread and runs its controller RPCs
            # outside it; the rest of the pass reads and resets that state
            # under the lock.
            self._poll_finished(engine)
            with self._stage3_poll_lock:
                return self._get_finished_locked(finished_req_ids, cleanup_req_ids)
        # The late poll reads the receive state on the async output thread, so
        # the consumer's poll and the rest of its pass run under the lock
        # together.
        with self._stage3_poll_lock:
            self._poll_finished(engine)
            return self._get_finished_locked(finished_req_ids, cleanup_req_ids)

    def _get_finished_locked(
        self,
        finished_req_ids: set[str] | None,
        cleanup_req_ids: set[str],
    ) -> tuple[set[str], set[str]]:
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
        for req_id in cleanup_req_ids:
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
            self._stage3_submitted_loads.pop(req_id, None)
            self._stage3_submitted_load_tokens.pop(req_id, None)
            self._stage3_load_start_times.pop(req_id, None)
            self._stage3_controller_accepted.discard(req_id)
            self._stage3_pending_controller_failures.pop(req_id, None)
            self._stage3_pending_submits.pop(req_id, None)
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

    def _poll_finished(self, engine: "KVCacheManager") -> None:
        if self.is_producer and self._raiden_stage3_enabled():
            self._poll_stage3_producer(engine)
            return
        # get_finished already holds the lock (reentrant); the inline-load
        # wait (_wait_for_recving) polls without it.
        with self._stage3_poll_lock:
            self._poll_finished_locked(engine)

    def _poll_stage3_producer(self, engine: "KVCacheManager") -> None:
        """The Stage-3 producer's poll.

        With async_register, the side thread writes the send state
        (_stage3_registered_sends, _stage3_terminal_sends, the outcomes and
        kept terminals, _done_sending) under _stage3_poll_lock, so every read
        and write of that state here holds the lock as well. The controller
        RPCs (the registry status probe, the unclaimed cancel and a
        synchronous complete_request_blocks) run outside it on what was read
        under it, and their results are applied under it again, so the side
        thread is never held behind an RPC."""
        with self._stage3_poll_lock:
            done_sending, done_recving, failed_sending = engine.poll_stats()
            # The native manager's third tuple is named failed_recving for
            # historical pull semantics, but ReshardPush sender failures are
            # reported there too. Native completion is per transfer plan, so
            # record the connector-private state siblings and collapse them
            # with FA onto the one base ID known to vLLM.
            self._stage3_record_producer_send_terminals(done_sending, failed_sending)
        facade, _ = self._require_stage3_controller()
        with self._stage3_poll_lock:
            now = time.time()
            probe_keys = self._stage3_due_probes(facade, now)
        statuses = self._probe_stage3_registrations(facade, probe_keys)
        with self._stage3_poll_lock:
            self._apply_stage3_probes(probe_keys, statuses)
            expired = [
                (req_id, registration.uuid)
                for req_id, registration in self._stage3_registered_sends.items()
                if registration.expiration_time <= now
                and req_id not in self._stage3_terminal_cleanup
                and req_id not in self._stage3_send_outcomes
            ]
        cancelled = [
            (req_id, uuid)
            for req_id, uuid in expired
            if facade.cancel_request_blocks_if_unclaimed(req_id=req_id, uuid=uuid)
        ]
        with self._stage3_poll_lock:
            for req_id, uuid in cancelled:
                registration = self._stage3_registered_sends.get(req_id)
                if registration is not None and registration.uuid == uuid:
                    # T3.1: one registration per request — the base
                    # cancellation is the whole cancellation.
                    self._stage3_send_outcomes.setdefault(req_id, "cancelled")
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
            native_terminal_sends = done_sending | sender_failures
            self._done_sending.update(native_terminal_sends | cancelled_sends)
            self._done_recving.update(done_recving)
            transfer_rank = self._local_raiden_transfer_rank()
            if sender_failures:
                logger.error(
                    "TPURaidenConnectorWorker rank%d --> failed_sending=%s",
                    self.tp_rank,
                    sender_failures,
                )
            for req_id in done_sending:
                registration = self._stage3_registered_sends.get(req_id)
                if (
                    req_id not in self._stage3_reported_sends
                    and registration is not None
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
            for req_id in sender_failures:
                registration = self._stage3_registered_sends.get(req_id)
                logger.error(
                    "Stage-3 producer native transfer failed req_id=%s "
                    "uuid=%s transfer_rank=%d",
                    req_id,
                    registration.uuid if registration is not None else "unknown",
                    transfer_rank,
                )
            for req_id in native_terminal_sends:
                self._stage3_terminal_cleanup[req_id] = True
            for req_id in cancelled_sends:
                self._stage3_terminal_cleanup[req_id] = False
            if self._stage3_complete_futures:
                self._reap_stage3_async_completes()
            cleanup = [
                (req_id, force_release, self._stage3_registered_sends.get(req_id))
                for req_id, force_release in self._stage3_terminal_cleanup.items()
            ]
        # Iterate accumulated terminal sends, not only this poll's delta. If
        # the controller RPC fails, get_finished propagates the error and the
        # retained entry is retried on the next poll instead of leaking until
        # registry TTL.
        for req_id, force_release, registration in cleanup:
            if registration is None:
                with self._stage3_poll_lock:
                    self._stage3_terminal_cleanup.pop(req_id, None)
                continue
            # Do not retire D5 state on request finish/submission. Only the
            # manager's real transfer completion may force-release it. An
            # expiry is terminal only after the controller atomically confirms
            # lookup never claimed the request and seals out late
            # registration. Empty ranks do not issue an early global release.
            # Active ranks may race the idempotent aggregate cleanup RPC after
            # genuine native completion.
            if force_release:
                if self._async_complete:
                    self._submit_stage3_async_complete(req_id, registration.uuid)
                else:
                    start = time.perf_counter()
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
                    _log_slow_stage3_complete(
                        self.tp_rank, req_id, start, asynchronous=False
                    )
            tombstone_deadline = time.time() + float(
                dist_utils.get_p2p_wait_pull_timeout()
            )
            with self._stage3_poll_lock:
                self._stage3_terminal_sends[req_id] = _Stage3RegisteredSend(
                    uuid=registration.uuid,
                    local_block_ids=registration.local_block_ids,
                    num_tokens=registration.num_tokens,
                    expiration_time=tombstone_deadline,
                )
                # Only the registration this cleanup read is retired; the
                # scheduler gives a request a new uuid only after releasing
                # the old one, which deletes it under this lock first.
                if self._stage3_registered_sends.get(req_id) is registration:
                    del self._stage3_registered_sends[req_id]
                self._stage3_terminal_cleanup.pop(req_id, None)

    def _poll_finished_locked(self, engine: "KVCacheManager") -> None:
        if (
            not self.is_producer
            and self._raiden_stage3_enabled()
            and not self._stage3_sharded_consumer()
        ):
            self._drain_stage3_submit_outcomes()
        if self._stage3_late_annotations:
            # The trace annotations of the loads a late poll reported, written
            # on this thread, where the profiler records them.
            annotations = self._stage3_late_annotations
            self._stage3_late_annotations = []
            for annotation in annotations:
                with TraceAnnotation("KV_Cache_Decode_Recv_Complete", **annotation):
                    pass
        done_sending, done_recving, failed_recving = engine.poll_stats()
        if self._stage3_late_native:
            # Records a late poll took off the manager and left for this
            # poll, oldest first, ahead of the fresh ones.
            late_sending: list = []
            late_recving: list = []
            late_failed: list = []
            for sending, recving, failed in self._stage3_late_native:
                late_sending.extend(sending)
                late_recving.extend(recving)
                late_failed.extend(failed)
            self._stage3_late_native = []
            done_sending = late_sending + list(done_sending)
            done_recving = late_recving + list(done_recving)
            failed_recving = late_failed + list(failed_recving)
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
        if self._raiden_stage3_enabled():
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
                req_id for req_id in done_recving if self._stage3_load_accepted(req_id)
            ]
            failed_recving = [
                req_id
                for req_id in failed_recving
                if self._stage3_load_accepted(req_id)
            ]
            self._end_stage3_loads(set(done_recving) | set(failed_recving))
            now = time.time()
            expired_uncertain = {
                req_id
                for req_id, deadline in self._stage3_pending_controller_failures.items()
                if deadline <= now
            }
            if expired_uncertain:
                failed_recving = list(set(failed_recving) | expired_uncertain)
                self._end_stage3_loads(expired_uncertain)
        self._done_sending.update(done_sending)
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
        if self._raiden_stage3_enabled():
            for req_id in done_recving:
                if req_id not in self._reported_recving:
                    self._report_stage3_load_complete(req_id, late=False)
            for req_id in failed_recving:
                source_req_id = self._stage3_source_request_id(req_id)
                logger.error(
                    "Stage-3 receiver native transfer failed req_id=%s "
                    "destination_req_id=%s uuid=%s",
                    source_req_id,
                    req_id,
                    self._stage3_submitted_loads.get(req_id, "unknown"),
                )

    def late_poll_finished_recving(self) -> set[str]:
        """Reports Stage-3 loads that completed since the step's poll.

        Called from the async output thread when a step's output is
        materialized, so a load that landed during the step rides that
        step's output instead of the next one's. Only loads the model-runner
        thread has already accepted are reported; every other record the
        manager hands out is kept for its next poll. No collectives run
        here, so the TP ranks may report a request on different steps and
        the executor's aggregator waits for the last one.
        """
        if self.is_producer or not self._raiden_stage3_enabled():
            return set()
        engine = self._raiden_transfer_engine
        if engine is None:
            return set()
        with self._stage3_poll_lock:
            done_sending, done_recving, failed_recving = engine.poll_stats()
            ready: set[str] = set()
            deferred: list = []
            for native_req_id in done_recving:
                req_id = self._stage3_destination_request_id(native_req_id)
                if (
                    req_id is not None
                    and self._stage3_load_accepted(req_id)
                    # Still in the leader's fan-out of the submit outcome:
                    # marked terminal now, it would be fanned out as failed.
                    and req_id not in self._stage3_tp_submits
                    and req_id not in self._stage3_terminal_loads
                    and req_id not in self._reported_recving
                    and req_id not in self._suppress_done_recving
                    and req_id not in self._stage3_finished_loads_pending_cleanup
                    and req_id in self._stage3_submitted_loads
                ):
                    ready.add(req_id)
                else:
                    deferred.append(native_req_id)
            if done_sending or deferred or failed_recving:
                self._stage3_late_native.append(
                    (list(done_sending), deferred, list(failed_recving))
                )
            # As the regular poll does with a native done record.
            self._end_stage3_loads(ready)
            self._reported_recving.update(ready)
            for req_id in ready:
                self._report_stage3_load_complete(req_id, late=True)
            return ready

    def _stage3_load_accepted(self, req_id: str) -> bool:
        """Whether a native terminal record may end ``req_id``'s load: the
        controller accepted its submission and no submission RPC for it is
        still in flight on a submit worker. Both polls filter with it."""
        return (
            req_id in self._stage3_controller_accepted
            and req_id not in self._stage3_inflight_submits
        )

    def _end_stage3_loads(self, req_ids: Iterable[str]) -> None:
        """Marks loads terminal. A load accepted with an uncertain controller
        outcome leaves the deadline list, which would otherwise fail it."""
        for req_id in req_ids:
            self._stage3_pending_controller_failures.pop(req_id, None)
            self._stage3_terminal_loads.add(req_id)

    def _report_stage3_load_complete(self, req_id: str, *, late: bool) -> None:
        """Writes a completed load's log line and trace annotation, for the
        regular poll or the late poll (``late``).

        The late poll runs on vLLM's async output thread. PyTorch keeps the
        profiler's state per thread and TPUWorker.profile starts the
        profiler on the worker's main thread, so an annotation written there
        would not be recorded: the late poll logs the load and leaves its
        annotation to the next regular poll (_poll_finished_locked), which
        runs on the model-runner thread. Both callers hold the poll lock.
        """
        uuid = self._stage3_submitted_loads.get(req_id)
        num_tokens = self._stage3_submitted_load_tokens.get(req_id)
        if uuid is None or num_tokens is None:
            return
        source_req_id = self._stage3_source_request_id(req_id)
        start_time = self._stage3_load_start_times.get(req_id)
        latency_ms = None
        if start_time is not None:
            latency_ms = (time.perf_counter() - start_time) * 1000
        annotation = {
            "uuid": uuid,
            "request_id": str(req_id),
            "source_req_id": str(source_req_id),
            "num_tokens": num_tokens,
            "reshard_e2e_latency_ms": (
                round(latency_ms, 3) if latency_ms is not None else 0.0
            ),
        }
        log_line = json.dumps(
            {
                "event": "raiden_stage3_receiver_complete",
                "req_id": source_req_id,
                "destination_req_id": req_id,
                "uuid": uuid,
                "num_tokens": num_tokens,
                "reshard_e2e_latency_ms": latency_ms,
                "late": late,
            },
            sort_keys=True,
        )
        if late:
            logger.info("%s", log_line)
            self._stage3_late_annotations.append(annotation)
            return
        with TraceAnnotation("KV_Cache_Decode_Recv_Complete", **annotation):
            logger.info("%s", log_line)

    def _submit_stage3_async_complete(self, req_id: str, uuid: int) -> None:
        """Hand one complete_request_blocks RPC to the background thread.

        The RPC is idempotent aggregate cleanup issued only after the native
        transfer completed, but it can take seconds (it settles across every
        transfer rank). Issued inline from get_finished it stalls the engine
        step, so the prefill worker stops prefilling queued requests.

        The background task retries a failed call itself, up to
        _STAGE3_ASYNC_COMPLETE_MAX_ATTEMPTS attempts: the poll that submits
        it has already reported the send as done, so the engine may run no
        further step that could retry it. The next poll raises a call that
        failed every attempt.
        """
        if self._stage3_complete_executor is None:
            self._stage3_complete_executor = concurrent.futures.ThreadPoolExecutor(
                max_workers=1, thread_name_prefix="raiden-complete"
            )
        address = str(self._raiden_controller_address or "").strip()
        unit = self._raiden_work_unit
        rank = self.tp_rank

        def _run() -> None:
            for attempt in range(1, _STAGE3_ASYNC_COMPLETE_MAX_ATTEMPTS + 1):
                # A thread-private client, so this never shares a native
                # client with register_request_blocks on the engine thread.
                facade = getattr(self._stage3_complete_local, "facade", None)
                if facade is None:
                    facade = self._new_raiden_controller_facade(address)
                    self._stage3_complete_local.facade = facade
                start = time.perf_counter()
                try:
                    facade.complete_request_blocks(req_id=req_id, uuid=uuid, unit=unit)
                except Exception as exc:
                    if attempt == _STAGE3_ASYNC_COMPLETE_MAX_ATTEMPTS:
                        raise
                    logger.warning(
                        "TPURaidenConnectorWorker rank%d --> async "
                        "complete_request_blocks failed req_id=%s uuid=%d "
                        "attempt=%d, retrying: %s",
                        rank,
                        req_id,
                        uuid,
                        attempt,
                        exc,
                    )
                    time.sleep(_STAGE3_ASYNC_COMPLETE_RETRY_S)
                    continue
                _log_slow_stage3_complete(rank, req_id, start, asynchronous=True)
                return

        future = self._stage3_complete_executor.submit(_run)
        self._stage3_complete_futures[req_id] = (future, uuid)

    def _reap_stage3_async_completes(self) -> None:
        """Retire finished background completes; raise one that failed every
        attempt."""
        for req_id, (future, _) in list(self._stage3_complete_futures.items()):
            if not future.done():
                continue
            del self._stage3_complete_futures[req_id]
            exc = future.exception()
            if exc is not None:
                raise exc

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
                parallelism=(
                    self._raiden_transfer_streams() if self.is_producer else 1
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
        # A consumer under a staging budget leases one sub-transfer window
        # of FA pages instead of a whole max-length request.
        window = self._raiden_fa_window_blocks(manifest, kv_cache_groups)
        if 0 < window < fa_pages:
            fa_pages = window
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
