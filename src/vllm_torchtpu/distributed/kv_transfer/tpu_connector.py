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
import hashlib
import importlib
import json
import os
import queue
import threading
import time
from collections import ChainMap, Counter, OrderedDict
from collections.abc import Callable, Mapping, Sequence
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

    from vllm_torchtpu.runner.tpu_runner import TPUModelRunner

import vllm_torchtpu.distributed.utils as dist_utils
from vllm_torchtpu import envs as tpu_envs
from vllm_torchtpu.core import prefill_async
from vllm_torchtpu.distributed.kv_transfer import kv_scatter
from vllm_torchtpu.distributed.kv_transfer.connector_metadata import (
    LoadMeta,
    ReqId,
    SendMeta,
    TPUConnectorMetadata,
)
from vllm_torchtpu.distributed.kv_transfer.raiden import (
    byte_spans as _rbyte_spans,
    chunk_plan,
    pool_manifest as _rpm,
    tags as _rtags,
)
from vllm_torchtpu.distributed.kv_transfer.raiden.packed_staging import (
    PACKED_STAGE3_CHUNK_MAX,
    PackedStage3StagingController,
    packed_staging_hbm_reserve_bytes,
    packed_staging_hbm_reserve_from_leaves,
    parse_packed_staging_rows,
    parse_pp_packed_draft_tag,
    parse_stage3_free_after_pack,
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
from vllm_torchtpu.utils import (
    event_is_retired,
    record_fence_event,
    synchronize_tensors,
)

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
_STAGE3_REGISTRY_STATUS_REGISTERED = 2
_STAGE3_REGISTRY_STATUS_CANCELLED = 4
# How long a producer holds a native terminal that arrived before its
# registration was recorded (`_stage3_record_producer_send_terminals`).
_STAGE3_EARLY_TERMINAL_S = 60.0
# Deferred-submit re-attempts ride cheap no-forward steps, which can cycle at
# kHz while a load waits; rate-limit the controller RPCs per parked request.
_STAGE3_REGISTRATION_REATTEMPT_MIN_INTERVAL_S = 0.05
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
    # The producer's packed staging slot (`SendMeta.packed_slot`): the load
    # pulls that slot's per-layer packed tags.
    packed_slot: int = 0
    # Request-owned shadow copy-out (owned_shadow_slots): the producer's
    # shadow slot of this load (a chunk's own slot once the chunked pull
    # splits it, `chunk_slot`); the load pulls that slot's tags.
    shadow_slot: int = 0
    # Chunked pull (`raiden.chunk_plan`): tokens per producer chunk
    # registration; 0 = one registration under (source_req_id, uuid).
    chunk_tokens: int = 0
    # owned_shadow_lockstep: the producer's finish rank of this send, its
    # lockstep groups and slots per group (-1 / 0: not given).
    finish_seq: int = -1
    finish_groups: int = 0
    finish_per_group: int = 0


@dataclass
class _Stage3ChunkedLoad:
    """Worker state of one chunked pull: its chunks ride the per-request
    load path under their own destination IDs (`_stage3_load_chunk_parent`);
    the request reports once, when no chunk is pending."""

    pending: set[str]
    failed: bool = False
    aborted: bool = False


@dataclass
class _Stage3QueuedChunk:
    """A chunk of a request-owned split pull waiting for its source
    controller's window (`_pump_stage3_owned_chunks`)."""

    chunk_id: str
    parent: str
    req_meta: Any
    dst_controller_address: str
    tp_group: Any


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
    # `STAGE3_PARKED_STATUS_PROBE_KEY`: the source registry reported this
    # parked load's registration as no longer unknown; cleared when it parks
    # again.
    probe_ready: bool = False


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
    # Request-owned decode with a draft: the draft part's transfer, issued
    # once the target part (``call_kwargs``) is accepted
    # (`TPURaidenConnectorWorker._stage3_owned_transfers`).
    extra_calls: tuple[dict[str, Any], ...] = ()


@dataclass(frozen=True)
class _Stage3SubmitOutcome:
    """Result of one coordination RPC, applied on the model-runner thread."""

    task: _Stage3SubmitTask
    error: BaseException | None
    submit_ms: float
    # Unix timestamp when the RPC was issued; paces re-attempts.
    attempted_at: float
    # An earlier transfer of the request was accepted before ``error``: its
    # receiver is armed, so the failure is never a pre-arm one.
    armed: bool = False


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


# Raiden connector extra-config key: a destination of a MiniMax M3 pipeline
# producer that ships packed rows under one whole-row pool tag. Set it only
# for a pipeline source; with a TP source it only adds unused slot aliases.
PIPELINE_SOURCE_WHOLE_ROW_KEY = "pipeline_source_whole_row"


def _pipeline_whole_row_tags(vllm_config: VllmConfig) -> bool:
    """Packed Stage-3 staging between a MiniMax M3 pipeline producer and its
    destination under one whole-row pool tag (the TP producer's
    ``mm3.packed``) instead of one tag per layer.

    Each stage registers the tag over its own staging row and ships its
    pages' contiguous runs into the destination row
    (`pipeline_packed_row_plan`), so a page costs a few spans per stage
    instead of one per layer array, under one tag instead of one per layer.
    A pipeline producer uses it whenever packed staging is on and
    TPU_RAIDEN_POOL_TAGS_PER_LAYER is unset (a setup refused before); its
    destination sets the `PIPELINE_SOURCE_WHOLE_ROW_KEY` extra-config key.
    """
    if (
        _use_per_layer_pool_tags()
        or pd_staging_rows(vllm_config) <= 0
        or not _is_minimax_m3(vllm_config)
    ):
        return False
    transfer = vllm_config.kv_transfer_config
    if transfer is None:
        return False
    if transfer.is_kv_producer:
        return _engine_is_pipeline(vllm_config)
    extra = raiden_connector_extra_config(vllm_config) or {}
    return bool(extra.get(PIPELINE_SOURCE_WHOLE_ROW_KEY, False))


PIPELINE_SOURCE_LAYER_PARTITION_KEY = "pipeline_source_layer_partition"


def _pipeline_layer_partition(vllm_config: VllmConfig) -> tuple[int, ...] | None:
    """Layers per pipeline stage for a stage-major whole-row packed row
    (`rpm.minimax_m3_packed_row`): each stage's pages form one run of the
    destination row, so a stage ships one span per page (plus its draft
    pages by head) instead of one per class run.

    Set by the `PIPELINE_SOURCE_LAYER_PARTITION_KEY` extra-config key
    (``"8,8,8,8,8,8,8,4"`` or a list) on both peers, with the producer's
    VLLM_PP_LAYER_PARTITION; the producer checks it against its stages and
    the packed layout fingerprint against the destination. None: the
    class-major row. Only with whole-row tags (`_pipeline_whole_row_tags`).
    """
    if not _pipeline_whole_row_tags(vllm_config):
        return None
    extra = raiden_connector_extra_config(vllm_config) or {}
    raw = extra.get(PIPELINE_SOURCE_LAYER_PARTITION_KEY)
    if raw is None or raw == "":
        return None
    items = raw.split(",") if isinstance(raw, str) else list(raw)
    try:
        partition = tuple(int(str(item).strip()) for item in items)
    except ValueError as exc:
        raise ValueError(
            f"{PIPELINE_SOURCE_LAYER_PARTITION_KEY}={raw!r} is not a list of "
            "layer counts"
        ) from exc
    if not partition or any(count <= 0 for count in partition):
        raise ValueError(
            f"{PIPELINE_SOURCE_LAYER_PARTITION_KEY}={raw!r} needs positive layer counts"
        )
    return partition


def _pipeline_packed_draft_tag(vllm_config: VllmConfig) -> bool:
    """kv_connector_extra_config pp_packed_draft_tag (False when absent):
    under whole-row tags with a stage-major row, the last pipeline stage
    (with the DSpark draft KV) registers its row under its own tag
    (`rpm.TAG_MM3_PACKED_DRAFT`), so the other stages register the largest
    of their own rows under ``mm3.packed``. Set it on both peers; the
    packed layout fingerprint carries it. False for any engine without
    whole-row tags."""
    extra = raiden_connector_extra_config(vllm_config)
    if extra is None or not parse_pp_packed_draft_tag(extra):
        return False
    if not _pipeline_whole_row_tags(vllm_config):
        return False
    if _pipeline_layer_partition(vllm_config) is None:
        raise ValueError(
            "pp_packed_draft_tag requires "
            f"{PIPELINE_SOURCE_LAYER_PARTITION_KEY} (a stage-major row)"
        )
    return True


# Gathered stage row sizes, keyed by engine config: one engine per process
# (a copied config only gathers again, on every stage alike).
_PIPELINE_PACKED_ROW_BYTES: dict[int, int] = {}


def pipeline_packed_row_bytes(vllm_config: VllmConfig, row_bytes: int) -> int:
    """The packed staging row size of a stage of a MiniMax M3 pipeline
    producer under one whole-row pool tag: the largest stage row, as Raiden
    requires one pool geometry per tag across the source ranks (the stages'
    rows differ with their layers and the draft). ``row_bytes`` (this
    stage's own row) for every other engine. Under pp_packed_draft_tag the
    last stage keeps its own row (its own tag) and the others register the
    largest row among them.

    The first call gathers every stage's row over the pipeline group; each
    stage reaches the same call sites in the same order (the HBM reserve,
    the slots allocated before the KV caches, admission), so later calls
    reuse it without a collective.
    """
    transfer = getattr(vllm_config, "kv_transfer_config", None)
    if (
        transfer is None
        or not transfer.is_kv_producer
        or not _pipeline_whole_row_tags(vllm_config)
    ):
        return row_bytes
    key = id(vllm_config)
    gathered = _PIPELINE_PACKED_ROW_BYTES.get(key)
    if gathered is None:
        import torch.distributed as torch_dist
        from vllm.distributed.parallel_state import get_pp_group

        pp_group = get_pp_group()
        rows: list[Any] = [None] * int(pp_group.world_size)
        torch_dist.all_gather_object(rows, int(row_bytes), group=pp_group.cpu_group)
        if _pipeline_packed_draft_tag(vllm_config) and len(rows) > 1:
            last = int(pp_group.rank_in_group) == len(rows) - 1
            group_rows = rows[-1:] if last else rows[:-1]
            gathered = max(int(r) for r in group_rows)
            logger.info(
                "Pipeline packed staging, pp_packed_draft_tag: stage rows %s B, "
                "this stage registers %d B under %s",
                rows,
                gathered,
                "mm3.packed.draft" if last else "mm3.packed",
            )
        else:
            gathered = max(int(r) for r in rows)
            logger.info(
                "Pipeline packed staging under one whole-row tag: stage rows %s B, "
                "every stage registers %d B",
                rows,
                gathered,
            )
        _PIPELINE_PACKED_ROW_BYTES[key] = gathered
    return max(gathered, int(row_bytes))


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


_RAIDEN_CONNECTOR_NAME = "TPURaidenConnector"
_MINIMAX_M3_ARCHITECTURES = (
    "MiniMaxM3SparseForConditionalGeneration",
    "MiniMaxM3SparseForCausalLM",
)


def raiden_connector_extra_config(
    vllm_config: VllmConfig,
) -> Mapping[str, Any] | None:
    """Return ``TPURaidenConnector``'s ``kv_connector_extra_config`` (top-level
    or inside ``TPUMultiConnector``), or ``None`` when absent."""
    kv_tc = vllm_config.kv_transfer_config
    if kv_tc is None:
        return None
    extra = kv_tc.kv_connector_extra_config or {}
    if kv_tc.kv_connector == _RAIDEN_CONNECTOR_NAME:
        return extra
    if kv_tc.kv_connector == "TPUMultiConnector":
        for child in extra.get("connectors") or ():
            if (
                isinstance(child, Mapping)
                and child.get("kv_connector") == _RAIDEN_CONNECTOR_NAME
            ):
                return child.get("kv_connector_extra_config") or {}
    return None


def pd_staging_rows(vllm_config: VllmConfig) -> int:
    """Configured Stage-3 packed HBM staging rows per rank (0 when off)."""
    extra = raiden_connector_extra_config(vllm_config)
    if extra is None:
        return 0
    return parse_packed_staging_rows(extra)


def _stage3_hold_dump_s(vllm_config: VllmConfig | None) -> float:
    """kv_connector_extra_config stage3_hold_dump_s (0 when absent: off):
    every this many seconds a producer logs what pins its KV blocks
    (``Stage-3 holddump``): the scheduler its held sends by age, each worker
    its chunked sends by state and its shadow slots."""
    if vllm_config is None:
        return 0.0
    value = raiden_connector_extra_config(vllm_config).get("stage3_hold_dump_s")
    if value is None or value == "":
        return 0.0
    seconds = float(value)
    if seconds < 0:
        raise ValueError(f"stage3_hold_dump_s must be >= 0: {value!r}")
    return seconds


_HOLD_DUMP_AGE_EDGES = (5.0, 30.0, 60.0, 180.0)


def _hold_dump_ages(ages: list[float]) -> str:
    """Counts of ``ages`` per bucket <5/5-30/30-60/60-180/>=180 s."""
    counts = [0] * (len(_HOLD_DUMP_AGE_EDGES) + 1)
    for age in ages:
        counts[sum(age >= edge for edge in _HOLD_DUMP_AGE_EDGES)] += 1
    return "/".join(str(c) for c in counts)


def _owned_shadow_slots(vllm_config: VllmConfig | None) -> int:
    """kv_connector_extra_config owned_shadow_slots (0 when absent: off; set
    on BOTH peers): a request-owned producer copies each owned chunk into
    one of this many shadow slots and registers the slot, not the live KV
    pools (`raiden.owned_shadow`); the decode aliases every slot's tags."""
    if vllm_config is None:
        return 0
    from vllm_torchtpu.distributed.kv_transfer.raiden.owned_shadow import (
        parse_owned_shadow_slots,
    )

    return parse_owned_shadow_slots(raiden_connector_extra_config(vllm_config))


def _stage3_draft_packed_enabled(vllm_config: VllmConfig | None) -> bool:
    """``kv_connector_extra_config["stage3_draft_packed"]`` (default off; set
    on BOTH peers): a request-owned (DDP3) transfer moves the DSpark draft of
    every draft layer under one packed pool tag (`raiden.draft_packed`):
    the producer packs each chunk's draft pages into its flat shadow slot,
    the decode lands the packed rows in a packed landing buffer and
    scatters each layer from it. See `_check_stage3_draft_packed`."""
    if vllm_config is None:
        return False
    from vllm_torchtpu.distributed.kv_transfer.raiden.draft_packed import (
        parse_stage3_draft_packed,
    )

    return parse_stage3_draft_packed(raiden_connector_extra_config(vllm_config))


def _owned_shadow_flat(vllm_config: VllmConfig | None) -> bool:
    """kv_connector_extra_config owned_shadow_flat (False when absent; set on
    BOTH peers with owned_shadow_slots): the slots are row ranges of one
    shadow array per storage under the plain tags, and the producer gives
    each chunk any free slot (`raiden.owned_shadow`)."""
    if vllm_config is None or _owned_shadow_slots(vllm_config) <= 0:
        return False
    from vllm_torchtpu.distributed.kv_transfer.raiden.owned_shadow import (
        parse_owned_shadow_flat,
    )

    return parse_owned_shadow_flat(raiden_connector_extra_config(vllm_config))


def _stage3_target_packed_enabled(vllm_config: VllmConfig | None) -> bool:
    """kv_connector_extra_config stage3_target_packed (False when absent; set
    on BOTH peers with owned_shadow_slots and owned_shadow_flat): a
    request-owned chunk's target part moves as one bytes row per page under
    one tag and lands in decode landing rows (`raiden.owned_packed`)."""
    if vllm_config is None:
        return False
    from vllm_torchtpu.distributed.kv_transfer.raiden.owned_packed import (
        parse_stage3_target_packed,
    )

    if not parse_stage3_target_packed(raiden_connector_extra_config(vllm_config)):
        return False
    if not _owned_shadow_flat(vllm_config):
        raise ValueError(
            "stage3_target_packed needs owned_shadow_slots with owned_shadow_flat "
            "(both peers)"
        )
    return True


def _owned_shadow_open_reserve(vllm_config: VllmConfig | None) -> int:
    """kv_connector_extra_config owned_shadow_open_reserve (producer, flat
    slots; 0 when absent: off): see
    `raiden.owned_shadow.parse_owned_shadow_open_reserve`."""
    if vllm_config is None or not _owned_shadow_flat(vllm_config):
        return 0
    from vllm_torchtpu.distributed.kv_transfer.raiden.owned_shadow import (
        parse_owned_shadow_open_reserve,
    )

    reserve = parse_owned_shadow_open_reserve(
        raiden_connector_extra_config(vllm_config)
    )
    slots = _owned_shadow_slots(vllm_config)
    if reserve and reserve >= slots:
        raise ValueError(
            f"owned_shadow_open_reserve {reserve} must be below the "
            f"owned_shadow_slots {slots}"
        )
    return reserve


def _owned_shadow_req_cap(vllm_config: VllmConfig | None) -> int:
    """kv_connector_extra_config owned_shadow_req_cap (producer, flat slots;
    0 when absent: off): see `raiden.owned_shadow.parse_owned_shadow_req_cap`."""
    if vllm_config is None or not _owned_shadow_flat(vllm_config):
        return 0
    from vllm_torchtpu.distributed.kv_transfer.raiden.owned_shadow import (
        parse_owned_shadow_req_cap,
    )

    cap = parse_owned_shadow_req_cap(raiden_connector_extra_config(vllm_config))
    slots = _owned_shadow_slots(vllm_config)
    if cap and cap >= slots:
        raise ValueError(
            f"owned_shadow_req_cap {cap} must be below the owned_shadow_slots {slots}"
        )
    return cap


def _owned_shadow_finish_order(vllm_config: VllmConfig | None) -> bool:
    """kv_connector_extra_config owned_shadow_finish_order (producer,
    owned_shadow_slots > 0; False when absent): see
    `raiden.owned_shadow.parse_owned_shadow_finish_order`."""
    if vllm_config is None or _owned_shadow_slots(vllm_config) <= 0:
        return False
    from vllm_torchtpu.distributed.kv_transfer.raiden.owned_shadow import (
        parse_owned_shadow_finish_order,
    )

    return parse_owned_shadow_finish_order(raiden_connector_extra_config(vllm_config))


def _owned_shadow_req_window(vllm_config: VllmConfig | None) -> int:
    """kv_connector_extra_config owned_shadow_req_window (producer; 0 when
    absent: off): see `raiden.owned_shadow.parse_owned_shadow_req_window`."""
    if vllm_config is None:
        return 0
    from vllm_torchtpu.distributed.kv_transfer.raiden.owned_shadow import (
        parse_owned_shadow_req_window,
    )

    return parse_owned_shadow_req_window(raiden_connector_extra_config(vllm_config))


def _owned_shadow_rows(vllm_config: VllmConfig) -> int:
    """Rows (pages) of each producer shadow slot: owned_shadow_rows, else
    one owned pull chunk's pages (stage3_owned_chunk_tokens / page) plus one
    spare row, so a chunk's bounded host staging lease stays smaller than
    the slot (else Raiden pins a full host mirror per slot storage)."""
    from vllm_torchtpu.distributed.kv_transfer.raiden.owned_shadow import (
        OWNED_SHADOW_ROWS_KEY,
        parse_owned_shadow_rows,
    )

    rows = parse_owned_shadow_rows(raiden_connector_extra_config(vllm_config))
    if rows > 0:
        return rows
    page_tokens = int(vllm_config.cache_config.block_size)
    # The runner's config may hold TPUMultiConnector: read the Raiden child's.
    extra = raiden_connector_extra_config(vllm_config) or {}
    raw = extra.get("stage3_owned_chunk_tokens", 0)
    chunk_tokens = _as_int(raw if raw is not None else 0) or 0
    if chunk_tokens <= 0 or chunk_tokens % page_tokens:
        raise ValueError(
            "owned_shadow_slots needs owned_shadow_rows or "
            "stage3_owned_chunk_tokens (a multiple of the page's "
            f"{page_tokens} tokens), got {OWNED_SHADOW_ROWS_KEY}=0 and "
            f"stage3_owned_chunk_tokens={chunk_tokens}"
        )
    return chunk_tokens // page_tokens + 1


def owned_shadow_hbm_reserve_bytes(
    vllm_config: VllmConfig, kv_cache_spec: Mapping[str, Any]
) -> int:
    """HBM a request-owned producer's shadow slots take on this worker
    (slots x rows x one page of every staged layer)."""
    transfer = vllm_config.kv_transfer_config
    slots = _owned_shadow_slots(vllm_config)
    if slots <= 0 or transfer is None:
        return 0
    landing = not transfer.is_kv_producer and _stage3_target_packed_enabled(
        vllm_config
    )
    if not transfer.is_kv_producer and not landing:
        return 0
    from vllm_torchtpu.offload.raiden_staging import (
        flatten_runner_kv_cache_specs,
        padded_row_bytes,
        staged_layer_page_bytes,
    )

    pages = staged_layer_page_bytes(
        flatten_runner_kv_cache_specs(kv_cache_spec), skip_draft_kv=False
    )
    if landing:
        # stage3_target_packed decode: its landing rows (an upper bound:
        # the row holds the target pages, not the draft's).
        return _stage3_target_landing_rows(vllm_config) * padded_row_bytes(
            sum(pages.values())
        )
    base = slots * _owned_shadow_rows(vllm_config) * sum(pages.values())
    if _stage3_draft_packed_enabled(vllm_config) and not _stage3_target_packed_enabled(
        vllm_config
    ):
        # Fallback path without stage3_target_packed keeps both unpacked
        # shadows and packed draft shadow; count the extra draft packed bytes.
        target_pages = staged_layer_page_bytes(
            flatten_runner_kv_cache_specs(kv_cache_spec), skip_draft_kv=True
        )
        draft_bytes = max(0, sum(pages.values()) - sum(target_pages.values()))
        base += slots * _owned_shadow_rows(vllm_config) * draft_bytes
    return base


def _stage3_target_landing_rows(vllm_config: VllmConfig) -> int:
    """stage3_target_packed decode landing rows: stage3_target_packed_rows,
    else `owned_packed.DEFAULT_LANDING_CHUNKS` pull chunks of pages."""
    from vllm_torchtpu.distributed.kv_transfer.raiden import owned_packed

    rows = owned_packed.parse_stage3_target_packed_rows(
        raiden_connector_extra_config(vllm_config)
    )
    if rows > 0:
        return rows
    page_tokens = int(vllm_config.cache_config.block_size)
    # The decode learns the chunk size per load; stage3_owned_chunk_tokens
    # when set here too, else a 16k-token chunk.
    chunk = int(_stage3_owned_split_chunk_tokens(vllm_config) or 16384)
    return owned_packed.DEFAULT_LANDING_CHUNKS * max(1, -(-chunk // page_tokens))


def _stage3_free_after_pack(vllm_config: VllmConfig) -> bool:
    """kv_connector_extra_config pp_stage3_free_after_pack (False when
    absent): a producer reports a send's finished_sending once all of its
    pull chunks are packed, not after the consumer's pull."""
    extra = raiden_connector_extra_config(vllm_config)
    if extra is None:
        return False
    return parse_stage3_free_after_pack(extra)


# Default chunk transfers in flight per source controller: matches the
# producer's host staging leases (TPU_RAIDEN_POOL_STAGING_LEASES on prefill).
# Overridable via TPU_RAIDEN_STAGE3_CHUNK_MAX_INFLIGHT (> 0).
_STAGE3_CHUNK_MAX_INFLIGHT = 4


def _stage3_chunk_max_inflight() -> int:
    """Max chunked Stage-3 pulls in flight per source controller."""
    env_val = int(tpu_envs.TPU_RAIDEN_STAGE3_CHUNK_MAX_INFLIGHT or 0)
    return env_val if env_val > 0 else _STAGE3_CHUNK_MAX_INFLIGHT


def _stage3_pull_inflight_bytes(vllm_config: VllmConfig) -> int:
    """Chunked Stage-3 pull bytes in flight per source controller on a
    decode engine; 0 = it takes no chunked pulls.

    Explicit TPU_RAIDEN_STAGE3_PULL_INFLIGHT_MIB (> 0) overrides the model's
    registered default (`pp_validation.stage3_pull_inflight_bytes`)."""
    env_mib = max(0, int(tpu_envs.TPU_RAIDEN_STAGE3_PULL_INFLIGHT_MIB or 0))
    if env_mib > 0:
        return env_mib << 20
    from vllm_torchtpu.platforms.pp_validation import stage3_pull_inflight_bytes

    registered = stage3_pull_inflight_bytes(vllm_config)
    return registered if registered > 0 else 0


# kv_connector_extra_config key of a decode engine (default false): a pull
# chunk parked on its producer registration (`_stage3_pending_submits`) does
# not hold its source's in-flight budget, and a parked chunk that is due for
# a re-attempt claims freed budget ahead of queued chunks, oldest first.
STAGE3_PULL_PARK_EXEMPT_KEY = "stage3_pull_park_exempt"


def _stage3_pull_park_exempt(vllm_config: VllmConfig) -> bool:
    """`STAGE3_PULL_PARK_EXEMPT_KEY` of the Raiden connector's extra config."""
    extra = raiden_connector_extra_config(vllm_config) or {}
    return _as_bool(extra.get(STAGE3_PULL_PARK_EXEMPT_KEY), False)


# kv_connector_extra_config key of a decode engine (default false; needs
# `STAGE3_PULL_PARK_EXEMPT_KEY`): a parked chunk's re-attempt takes no
# in-flight budget either, so chunks parked on registrations that never
# arrive (the producer already retired them) do not hold the window for
# their whole registration wait while queued chunks behind them starve.
STAGE3_PULL_PARK_FREE_KEY = "stage3_pull_park_free"


def _stage3_pull_park_free(vllm_config: VllmConfig) -> bool:
    """`STAGE3_PULL_PARK_FREE_KEY` of the Raiden connector's extra config."""
    extra = raiden_connector_extra_config(vllm_config) or {}
    return _as_bool(extra.get(STAGE3_PULL_PARK_FREE_KEY), False)


# kv_connector_extra_config key of a decode engine (int, default
# `_STAGE3_SUBMIT_WORKERS`): threads that run the Stage-3 coordination RPCs
# (start_transfer) of loads that may run concurrently. Transfer scheduling
# only; the single-thread sharded-consumer order is kept.
STAGE3_SUBMIT_WORKERS_KEY = "stage3_submit_workers"


def _stage3_submit_workers(vllm_config: VllmConfig | None) -> int:
    """`STAGE3_SUBMIT_WORKERS_KEY` of the Raiden connector's extra config."""
    extra = raiden_connector_extra_config(vllm_config) or {}
    value = _as_int(extra.get(STAGE3_SUBMIT_WORKERS_KEY))
    if value is None or value <= 0:
        return _STAGE3_SUBMIT_WORKERS
    return value


# kv_connector_extra_config key of a decode engine (default false): a chunk
# parked on its producer registration is not re-attempted blindly every
# step. Per source and step, one batched get_request_block_status probe of
# every parked chunk's registration key goes to the source controller (off
# the model thread, one probe in flight per source), and only a chunk whose
# registration is no longer unknown (registered, or claimed/cancelled, whose
# start_transfer then reports the precise error), or whose wait deadline
# passed, is re-attempted. Those re-attempts go ahead of first attempts in
# the submit queue. Transfer scheduling only; KV contents are unchanged.
STAGE3_PARKED_STATUS_PROBE_KEY = "stage3_parked_status_probe"


def _stage3_parked_status_probe(vllm_config: VllmConfig | None) -> bool:
    """`STAGE3_PARKED_STATUS_PROBE_KEY` of the Raiden connector's extra config."""
    extra = raiden_connector_extra_config(vllm_config) or {}
    return _as_bool(extra.get(STAGE3_PARKED_STATUS_PROBE_KEY), False)


class _Stage3PrioritySubmitQueue(queue.Queue):
    """`STAGE3_PARKED_STATUS_PROBE_KEY` submit queue: a task whose pending
    load was reported registered by the probe (``probe_ready``) is served
    before every other queued item; each lane stays FIFO."""

    def _init(self, maxsize: int) -> None:
        from collections import deque

        super()._init(maxsize)
        self.ready: deque = deque()

    def _qsize(self) -> int:
        return len(self.ready) + len(self.queue)

    def _put(self, item: Any) -> None:
        if getattr(getattr(item, "pending", None), "probe_ready", False):
            self.ready.append(item)
        else:
            self.queue.append(item)

    def _get(self) -> Any:
        if self.ready:
            return self.ready.popleft()
        return self.queue.popleft()


# owned_shadow_lockstep: the producer's finish rank of a chunked send, its
# lockstep groups and slots per group, in the consumer's transfer params.
OWNED_FINISH_SEQ_KEY = "owned_finish_seq"
OWNED_FINISH_GROUPS_KEY = "owned_finish_groups"
OWNED_FINISH_PER_GROUP_KEY = "owned_finish_per_group"


def _stage3_finish_rank_fields(params: Mapping[str, Any]) -> dict[str, int]:
    """The `_Stage3LoadMeta` finish-rank fields of the producer's params
    (all three valid, else none)."""
    seq = params.get(OWNED_FINISH_SEQ_KEY)
    groups = params.get(OWNED_FINISH_GROUPS_KEY)
    per = params.get(OWNED_FINISH_PER_GROUP_KEY)
    if not all(type(v) is int for v in (seq, groups, per)):
        return {}
    if seq < 0 or groups <= 0 or per <= 0:
        return {}
    return {"finish_seq": seq, "finish_groups": groups, "finish_per_group": per}


def _stage3_chunk_tokens(params: Mapping[str, Any]) -> int:
    """The admitted params' chunk size (validated at admission), else 0."""
    tokens = params.get(chunk_plan.CHUNK_TOKENS_KEY)
    return tokens if type(tokens) is int and tokens > 0 else 0


def _stage3_packed_staging_slots(vllm_config: VllmConfig) -> int:
    """Separate packed staging buffers a MiniMax M3 pipeline producer packs
    its Stage-3 sends into (plan knob pp_packed_staging_slots, through
    `pp_validation.pp_stage3_packed_slots`); 1 for every other engine."""
    transfer = vllm_config.kv_transfer_config
    if (
        pd_staging_rows(vllm_config) <= 0
        or not _engine_is_pipeline(vllm_config)
        or transfer is None
        or not transfer.is_kv_producer
    ):
        return 1
    from vllm_torchtpu.distributed.kv_transfer.raiden.tags import (
        PACKED_STAGING_MAX_SLOTS,
    )
    from vllm_torchtpu.platforms.pp_validation import pp_stage3_packed_slots

    slots = int(pp_stage3_packed_slots(vllm_config))
    if not 1 <= slots <= PACKED_STAGING_MAX_SLOTS:
        raise ValueError(
            f"pp_packed_staging_slots={slots} must be in "
            f"[1, {PACKED_STAGING_MAX_SLOTS}]"
        )
    return slots


def _stage3_send_policy(vllm_config: VllmConfig) -> tuple[int, bool]:
    """(max Stage-3 sends in flight per stage, 0 = no cap; pack only after
    the step's forward) of a MiniMax M3 pipeline producer with packed
    staging (plan knobs pp_stage3_max_inflight_sends and
    pp_stage3_pack_after_forward, through `pp_validation.
    pp_stage3_send_policy`); (0, False) for every other engine."""
    transfer = vllm_config.kv_transfer_config
    if (
        pd_staging_rows(vllm_config) <= 0
        or not _engine_is_pipeline(vllm_config)
        or transfer is None
        or not transfer.is_kv_producer
    ):
        return 0, False
    from vllm_torchtpu.platforms.pp_validation import pp_stage3_send_policy

    cap, after = pp_stage3_send_policy(vllm_config)
    return max(0, int(cap)), bool(after)


_STAGE3_REGISTER_LAG_LOG_S = 30.0
# At most one failed async complete_request_blocks warning per this window.
_STAGE3_ASYNC_CLEANUP_WARN_S = 30.0


def _stage3_register_async(vllm_config: VllmConfig) -> bool:
    """Whether a MiniMax M3 pipeline producer with packed staging runs its
    Stage-3 packed registrations on a worker thread (plan knob
    pp_stage3_register_async, through `pp_validation.
    pp_stage3_register_async`); False for every other engine."""
    transfer = vllm_config.kv_transfer_config
    if (
        pd_staging_rows(vllm_config) <= 0
        or not _engine_is_pipeline(vllm_config)
        or transfer is None
        or not transfer.is_kv_producer
    ):
        return False
    from vllm_torchtpu.platforms.pp_validation import pp_stage3_register_async

    return bool(pp_stage3_register_async(vllm_config))


def _stage3_owned_register_async(vllm_config: VllmConfig) -> bool:
    """Whether a MiniMax M3 pipeline producer without packed staging that
    feeds a request-owned decode with a DSpark draft lowers and registers
    its owned-split parts on the register worker (plan knob
    pp_stage3_register_async). Its span lowering is per page, head and
    sub-block: done inline, a long request's parts held the stage's step
    thread for tens of seconds (RPC timeout in the engine)."""
    transfer = vllm_config.kv_transfer_config
    if (
        pd_staging_rows(vllm_config) > 0
        or not _engine_is_pipeline(vllm_config)
        or transfer is None
        or not transfer.is_kv_producer
        or vllm_config.speculative_config is None
        or not _stage3_request_owned(vllm_config)
    ):
        return False
    from vllm_torchtpu.platforms.pp_validation import pp_stage3_register_async

    return bool(pp_stage3_register_async(vllm_config))


def _stage3_pack_sync_deferred(vllm_config: VllmConfig) -> bool:
    """Whether an async-registering producer syncs its Stage-3 packs on the
    register worker (plan knob pp_stage3_pack_sync_deferred, through
    `pp_validation.pp_stage3_pack_sync_deferred`)."""
    from vllm_torchtpu.platforms.pp_validation import pp_stage3_pack_sync_deferred

    return bool(pp_stage3_pack_sync_deferred(vllm_config))


def _stage3_async_cleanup(vllm_config: VllmConfig) -> bool:
    """Whether an async-registering producer runs its Stage-3 cleanup and
    registry status RPCs on the register worker (plan knob
    pp_stage3_async_cleanup, through `pp_validation.pp_stage3_async_cleanup`)."""
    from vllm_torchtpu.platforms.pp_validation import pp_stage3_async_cleanup

    return bool(pp_stage3_async_cleanup(vllm_config))


def _stage3_chunk_staging(vllm_config: VllmConfig) -> int:
    """Chunk staging window of an async-registering producer (plan knob
    pp_stage3_chunk_staging, through `pp_validation.pp_stage3_chunk_staging`):
    at most this many of a chunked send's pull chunks hold staging rows
    packed but not terminal; 0 = rows per request."""
    from vllm_torchtpu.platforms.pp_validation import pp_stage3_chunk_staging

    return max(0, int(pp_stage3_chunk_staging(vllm_config)))


def _stage3_register_workers(vllm_config: VllmConfig) -> int:
    """Stage-3 register worker threads of an async-registering producer
    (env ``TPU_RAIDEN_STAGE3_REGISTER_WORKERS`` when > 0, else plan knob
    pp_stage3_register_workers through `pp_validation.
    pp_stage3_register_workers`); at least one."""
    raw = os.environ.get("TPU_RAIDEN_STAGE3_REGISTER_WORKERS", "").strip()
    if raw:
        try:
            env_val = int(raw)
        except ValueError as exc:
            raise ValueError(
                f"TPU_RAIDEN_STAGE3_REGISTER_WORKERS must be an int, got {raw!r}"
            ) from exc
        if env_val > 0:
            return env_val
    from vllm_torchtpu.platforms.pp_validation import pp_stage3_register_workers

    return max(1, int(pp_stage3_register_workers(vllm_config)))


def _stage3_max_request_blocks(vllm_config: VllmConfig) -> int:
    """Rank-local attention pages of a max_model_len request (one logical
    page spans every PCP/DCP rank)."""
    parallel = vllm_config.parallel_config
    pcp_size = parallel.prefill_context_parallel_size
    dcp_size = parallel.decode_context_parallel_size
    if pcp_size > 1 and dcp_size > 1:
        raise ValueError(
            "Raiden staging capacity does not support PCP and DCP both > 1 "
            f"(prefill_context_parallel_size={pcp_size}, "
            f"decode_context_parallel_size={dcp_size})."
        )
    block_size = vllm_config.cache_config.block_size * max(pcp_size, dcp_size)
    max_model_len = vllm_config.model_config.max_model_len
    return max(1, (max_model_len + block_size - 1) // block_size)


def _stage3_packed_slot_rows(vllm_config: VllmConfig) -> list[int]:
    """Rows of each packed staging slot: the configured rows split evenly.
    Every slot holds a max_model_len request (max_request_blocks rows), so a
    request of any length fits any slot; the transfer engine also requires
    every storage it registers to hold the same number of blocks."""
    total = pd_staging_rows(vllm_config)
    num_slots = _stage3_packed_staging_slots(vllm_config)
    if num_slots <= 1:
        return [total]
    rows = total // num_slots
    big = _stage3_max_request_blocks(vllm_config)
    if rows < big:
        raise ValueError(
            f"packed_staging_rows={total} over pp_packed_staging_slots="
            f"{num_slots} leaves {rows} rows per slot, under "
            f"max_request_blocks={big}"
        )
    return [rows] * num_slots


def preallocate_pd_staging_slots(
    vllm_config: VllmConfig,
    kv_cache_spec: Mapping[str, Any] | Callable[[], Mapping[str, Any]],
    device: Any,
) -> list[Any]:
    """The packed Stage-3 staging slots of a pipeline producer
    (pp_packed_staging_slots > 1), allocated before the KV caches: slot 0
    (a max_model_len request) is one large buffer, which after the KV
    caches may find no free block that large. Admission adopts them when
    their layout matches (`StagingBuffer(tensor=...)`); [] otherwise."""
    if _stage3_packed_staging_slots(vllm_config) <= 1:
        return []
    import torch

    if callable(kv_cache_spec):
        kv_cache_spec = kv_cache_spec()
    from vllm_torchtpu.offload.raiden_staging import (
        STAGING_LANES,
        flatten_runner_kv_cache_specs,
        padded_row_bytes,
        staged_layer_page_bytes,
    )

    pages = staged_layer_page_bytes(
        flatten_runner_kv_cache_specs(kv_cache_spec), skip_draft_kv=False
    )
    row_bytes = padded_row_bytes(sum(pages.values()))
    if row_bytes <= 0:
        return []
    row_bytes = pipeline_packed_row_bytes(vllm_config, row_bytes)
    return [
        torch.zeros(
            (rows, row_bytes // STAGING_LANES, STAGING_LANES),
            dtype=torch.int8,
            device=device,
        )
        for rows in _stage3_packed_slot_rows(vllm_config)
    ]


def pd_staging_hbm_reserve_bytes(
    vllm_config: VllmConfig, kv_cache_spec: Mapping[str, Any]
) -> int:
    """HBM reserved for P/D Stage-3 packed staging rows on this worker."""
    rows = pd_staging_rows(vllm_config)
    if rows <= 0:
        return 0
    row_bytes = packed_staging_hbm_reserve_bytes(1, kv_cache_spec)
    return rows * pipeline_packed_row_bytes(vllm_config, row_bytes)


def supports_dspark_pd_producer_without_unified_pool(
    vllm_config: VllmConfig,
) -> bool:
    """True when the configured Stage-3 connector admits DSpark PD producers
    without the unified KV block pool."""
    if not _use_raiden_minimax_admission():
        return False
    return bool(vllm_config.scheduler_config.disable_hybrid_kv_cache_manager)


def _raiden_dst_kv_rank_partitions(vllm_config: VllmConfig) -> int:
    """Producer side of the request-owned destination (default 0 = off):
    ``kv_connector_extra_config.destination_kv_rank_partitions``, the
    decode's ``kv_rank_partitions`` (its ranks each hold whole requests,
    MiniMax-M3 decode_dp_attention at DCP 1). Each producer rank then ships
    its pages of a request to the request's owner unit only
    (`lower_request_owned_spans`)."""
    raw = _get_extra_config(vllm_config).get("destination_kv_rank_partitions", 0)
    parts = _as_int(raw if raw is not None else 0)
    if parts is None or parts < 0:
        raise ValueError(
            f"destination_kv_rank_partitions must be an integer >= 0, got {raw!r}"
        )
    return 0 if parts <= 1 else parts


def _kv_rank_partitions(vllm_config: VllmConfig) -> int:
    """Decode side of the request-owned destination:
    ``additional_config["kv_rank_partitions"]`` (as
    `worker.tpu_worker._kv_rank_partitions`); 0 when off (0 / 1)."""
    extra = getattr(vllm_config, "additional_config", None) or {}
    if not isinstance(extra, Mapping):
        return 0
    parts = int(extra.get("kv_rank_partitions", 0) or 0)
    return 0 if parts <= 1 else parts


def _kv_rank_draft_slab_full_mirror(vllm_config: VllmConfig) -> bool:
    """``additional_config["kv_rank_draft_slab_full_mirror"]`` (default off;
    the DDP3 decode sets it): a request-owned decode keeps its DSpark draft
    slab storages on Raiden's full host mirror instead of bounded staging,
    whose arena leases whole storage major blocks and drops slab rows that do
    not start one."""
    extra = getattr(vllm_config, "additional_config", None) or {}
    if not isinstance(extra, Mapping):
        return False
    raw = extra.get("kv_rank_draft_slab_full_mirror", False)
    if isinstance(raw, str):
        return raw.strip().lower() not in ("0", "false", "off", "no")
    return bool(raw)


def _kv_rank_draft_slab_flat_pools(vllm_config: VllmConfig) -> bool:
    """``additional_config["kv_rank_draft_slab_flat_pools"]`` (decode,
    default off; the DDP3 decode sets it): register each owner's draft slab pool over the whole base
    from offset 0 and address loads by view row
    (`rpm.request_owned_draft_slabs` ``flat``). False keeps the owner-offset
    pools, which land only owner 0's draft bytes on a staged decode."""
    extra = getattr(vllm_config, "additional_config", None) or {}
    if not isinstance(extra, Mapping):
        return False
    raw = extra.get("kv_rank_draft_slab_flat_pools", False)
    if isinstance(raw, str):
        return raw.strip().lower() not in ("0", "false", "off", "no")
    return bool(raw)


def _kv_rank_draft_landing(vllm_config: VllmConfig) -> bool:
    """``additional_config["kv_rank_draft_landing"]`` (decode, default off;
    needs ``kv_rank_draft_slab_flat_pools``): the native engine wraps a
    ``[bpr, *page]`` landing buffer per draft layer instead of its slab base
    and a load's draft pages land in landing rows, copied on device to the
    slab view rows when the draft part completes. The engine moves whole
    major-dimension slices only (a slab base row holds every owner's page),
    so pulls into slab pools land only owner 0's pages."""
    extra = getattr(vllm_config, "additional_config", None) or {}
    if not isinstance(extra, Mapping):
        return False
    raw = extra.get("kv_rank_draft_landing", False)
    if isinstance(raw, str):
        return raw.strip().lower() not in ("0", "false", "off", "no")
    return bool(raw)


# Landing rows copied to the slab per device call (one compiled shape).
_DRAFT_LANDING_COPY_ROWS = 128

# Max active+retired draft+target parts encoded inline in the 1-RTT int32
# all_reduce fast path of `_stage3_sync_landings` before falling back to
# `all_gather_object`.
_FAST_SYNC_MAX_PARTS = 128


def _can_use_fast_cpu_all_reduce(tp_group: Any) -> bool:
    """True when ``tp_group.cpu_group`` is a real PyTorch ProcessGroup and
    the 1-RTT int32 all_reduce fast path is enabled (default on)."""
    raw = os.environ.get("TPU_RAIDEN_STAGE3_FAST_SYNC_ALLREDUCE", "1")
    if raw.strip().lower() in ("0", "false", "off", "no"):
        return False
    if tp_group is None or int(getattr(tp_group, "world_size", 1)) <= 1:
        return False
    cpu_group = getattr(tp_group, "cpu_group", None)
    pg_cls = getattr(torch.distributed, "ProcessGroup", None)
    return pg_cls is not None and isinstance(cpu_group, pg_cls)


def _draft_packed_fused_unpack_enabled() -> bool:
    """True when fused single-module packed draft landing unpack is enabled."""
    raw = os.environ.get("TPU_RAIDEN_STAGE3_DRAFT_FUSED_UNPACK", "1")
    return raw.strip().lower() not in ("0", "false", "off", "no")


# Chunks of request-owned split pulls in flight per source controller by
# default: a chunk moves as two transfers (target, draft part), each on one
# of the producer's 4 staging leases sized for a chunk.
_STAGE3_OWNED_CHUNK_INFLIGHT = 2


def _stage3_chunk_tail_first(vllm_config: VllmConfig) -> bool:
    """``kv_connector_extra_config["stage3_chunk_tail_first"]`` (default
    off; set on BOTH peers): a chunked request-owned split registers (the
    producer) and pulls (the decode) its chunks last first. A decode with a
    prefix hit pulls only the tail chunks: in order, they registered after
    every skipped head chunk. The two orders must agree, as the decode
    starts its chunks in its order and each waits for its registration."""
    extra = raiden_connector_extra_config(vllm_config)
    return bool(extra) and extra.get("stage3_chunk_tail_first") is True


def _stage3_owned_chunk_inflight(vllm_config: VllmConfig) -> int:
    """Chunks of request-owned split pulls in flight per source controller
    on a decode engine: ``additional_config["stage3_owned_chunk_inflight"]``
    (default `_STAGE3_OWNED_CHUNK_INFLIGHT`). Size it so the window's pages
    fit in half the producer's staging arena."""
    extra = getattr(vllm_config, "additional_config", None) or {}
    if not isinstance(extra, Mapping):
        return _STAGE3_OWNED_CHUNK_INFLIGHT
    value = int(
        extra.get("stage3_owned_chunk_inflight", _STAGE3_OWNED_CHUNK_INFLIGHT)
        or _STAGE3_OWNED_CHUNK_INFLIGHT
    )
    return max(1, value)


def _stage3_owned_split_pull(vllm_config: VllmConfig) -> bool:
    """Whether a MiniMax M3 request-owned Stage-3 pull moves in two parts
    (target, draft) per request or chunk: request-owned with a DSpark draft,
    as the producer's split (`_register_stage3_request_row_spans`)."""
    return (
        _stage3_request_owned(vllm_config) > 0
        and getattr(vllm_config, "speculative_config", None) is not None
    )


def _rotate_owned_draft_units(registration, parts: int):
    """Request-owned DSpark draft spans of a draft slab tag ``<tag>.o<o>``
    (`pool_manifest.request_owned_draft_slabs`): lowered at ordinal 1 + rank
    (`lower_request_owned_draft_spans`, unit_base 1), re-addressed to ordinal
    ``(rank - o) mod parts``, the rank's place in the decode's owner-first
    rotation of its units (`_stage3_owned_dst_units`). A tag without an owner
    suffix keeps the 1 + rank ordinals."""
    import dataclasses

    from vllm_torchtpu.distributed.kv_transfer.raiden.tags import draft_tag_owner

    owner = draft_tag_owner(registration.tag)[1]
    if owner is None:
        return registration
    if not 0 <= owner < parts:
        raise ValueError(f"draft slab owner {owner} outside {parts} partitions")
    spans = []
    for span in registration.spans:
        rank = int(span.dst_unit_ordinal) - 1
        if not 0 <= rank < parts:
            raise ValueError(
                f"request-owned draft span ordinal {span.dst_unit_ordinal} "
                f"is not 1 + rank for {parts} ranks"
            )
        spans.append(
            dataclasses.replace(span, dst_unit_ordinal=(rank - owner) % parts)
        )
    return dataclasses.replace(registration, spans=tuple(spans))


def _stage3_draft_single_tag(vllm_config: VllmConfig | None) -> bool:
    """``kv_connector_extra_config["stage3_draft_single_tag"]`` (default off;
    set on BOTH peers, the decode on flat draft slab pools): a request-owned
    transfer moves the DSpark draft under owner 0's draft slab tags only.
    Flat slab pools (``kv_rank_draft_slab_flat_pools``) make every owner's
    pool the same pool, addressed by engine-block view rows, so the producer
    registers one owner's spans instead of all ``parts`` and the decode pulls
    them to its units in rank order (owner 0's rotation, the identity)."""
    if vllm_config is None:
        return False
    extra = raiden_connector_extra_config(vllm_config)
    return bool(extra) and extra.get("stage3_draft_single_tag") is True


def _check_stage3_draft_packed(vllm_config: VllmConfig, *, is_producer: bool) -> None:
    """Raises unless the prerequisites of ``stage3_draft_packed`` hold:
    both peers a request-owned transfer with a DSpark draft under
    ``stage3_draft_single_tag``; the producer a pipeline engine with flat
    owned shadow slots (``owned_shadow_slots`` + ``owned_shadow_flat``,
    where it packs); the decode on flat draft slab pools with draft landing
    (``kv_rank_draft_slab_flat_pools`` + ``kv_rank_draft_landing``, where it
    unpacks) and, under owned shadow slots, flat ones."""
    if not _stage3_draft_packed_enabled(vllm_config):
        return
    missing = []
    if not _stage3_request_owned(vllm_config):
        missing.append(
            "a request-owned transfer (destination_kv_rank_partitions / "
            "kv_rank_partitions)"
        )
    if getattr(vllm_config, "speculative_config", None) is None:
        missing.append("a DSpark draft (speculative_config)")
    if not _stage3_draft_single_tag(vllm_config):
        missing.append("stage3_draft_single_tag")
    if is_producer:
        if not _engine_is_pipeline(vllm_config):
            missing.append("a pipeline producer (head-major draft pages)")
        if _owned_shadow_slots(vllm_config) <= 0 or not _owned_shadow_flat(
            vllm_config
        ):
            missing.append("owned_shadow_slots with owned_shadow_flat")
    else:
        if not _kv_rank_draft_slab_flat_pools(vllm_config):
            missing.append("kv_rank_draft_slab_flat_pools")
        if not _kv_rank_draft_landing(vllm_config):
            missing.append("kv_rank_draft_landing")
        if _owned_shadow_slots(vllm_config) > 0 and not _owned_shadow_flat(
            vllm_config
        ):
            missing.append("owned_shadow_flat (with owned_shadow_slots)")
    if missing:
        raise ValueError("stage3_draft_packed needs " + ", ".join(missing))


def _stage3_packed_draft_tags(tags: Sequence[str]) -> list[str]:
    """``tags`` without the per-layer draft tags (stage3_draft_packed: the
    packed draft tag carries every draft layer)."""
    from vllm_torchtpu.distributed.kv_transfer.raiden import pool_manifest as rpm
    from vllm_torchtpu.distributed.kv_transfer.raiden.tags import split_layer_tag

    return [t for t in tags if split_layer_tag(t)[0] != rpm.TAG_MM3_DRAFT]


def _stage3_request_owned(vllm_config: VllmConfig) -> int:
    """Partition count of a MiniMax M3 request-owned Stage-3 transfer seen
    from this peer (producer: destination_kv_rank_partitions; consumer:
    kv_rank_partitions), 0 when off."""
    if not _use_raiden_minimax_admission():
        return 0
    transfer = vllm_config.kv_transfer_config
    if transfer is not None and transfer.is_kv_producer:
        return _raiden_dst_kv_rank_partitions(vllm_config)
    return _kv_rank_partitions(vllm_config)


def _diag_skip_draft_step_bench_only(vllm_config: VllmConfig) -> bool:
    """``kv_connector_extra_config.diag_skip_draft_step_bench_only`` (both
    peers, default off). DIAGNOSTIC ONLY, in the banned skip_draft_kv family:
    never in an e2e, gate or published run. A request-owned transfer leaves
    the DSpark draft pools out of the Raiden manifest, so only kv / idx /
    scale move and every pool holds the same owner-local block count (the
    native engine needs one block-id space). The decode then has no draft
    context for prefilled tokens; valid only for D-only step benches
    (recipe DSWEEP=1) with synthetic acceptance."""
    return bool(
        _get_extra_config(vllm_config).get("diag_skip_draft_step_bench_only", False)
    )


def _check_request_owned_pools(manifest: Any, vllm_config: VllmConfig) -> int:
    """Validate a request-owned (kv_rank_partitions) peer's raw pools and
    return the decode's pages per rank (0 on the producer). The target
    caches (kv / idx / scale) are request-owned; the DSpark draft pools are
    not (see `_request_owned_draft_geometry`)."""
    from vllm_torchtpu.distributed.kv_transfer.raiden import pool_manifest as rpm
    from vllm_torchtpu.distributed.kv_transfer.raiden.tags import split_layer_tag

    transfer = vllm_config.kv_transfer_config
    if transfer is not None and transfer.is_kv_producer:
        return 0
    kv_blocks = {
        int(pool.num_blocks)
        for pool in manifest.pools
        if split_layer_tag(pool.tag)[0] == rpm.TAG_MM3_KV
    }
    if len(kv_blocks) != 1:
        raise RuntimeError(
            f"request-owned decode needs one KV page count per rank, got {kv_blocks}"
        )
    return kv_blocks.pop()


@dataclasses.dataclass(frozen=True)
class _RequestOwnedDraft:
    """DSpark draft KV geometry of a request-owned transfer: ``head_ranks``
    ranks per draft KV head on both peers, the decode's block ``split``
    (`dflash.draft_kv_tp_split`) and this peer's token-heads per draft page
    (for the layout fingerprint)."""

    head_ranks: int
    split: int
    page_token_heads: int


def _request_owned_draft_geometry(
    manifest: Any, vllm_config: VllmConfig
) -> "_RequestOwnedDraft | None":
    """The DSpark draft under a request-owned transfer, or None without
    draft pools.

    The decode keeps the draft tensor parallel at engine block ids on every
    rank, each draft KV head's tokens split over its ``tp // heads`` ranks
    in ``split`` sub-blocks per engine block (`dflash.draft_kv_tp_split`);
    the producer holds it as `cp_draft_attention` over its DCP group with
    ``dcp // heads`` ranks per head. Both group sizes are the destination's
    unit count (admission topology), so the head ranks match; the draft
    ships to absolute head units (`lower_request_owned_draft_spans`).

    A pipeline producer's last stage holds the draft head-major at TP 1 /
    DCP 1, every head of a 128-token block per page
    (`_check_minimax_m3_pipeline_pools`): its head ranks are the
    destination's (``destination_kv_rank_partitions // heads``) and a page
    holds ``page_tokens * heads`` token-heads, as a DCP producer's page
    (`lower_request_owned_head_major_draft_spans`)."""
    from vllm_torchtpu.distributed.kv_transfer.raiden import pool_manifest as rpm
    from vllm_torchtpu.distributed.kv_transfer.raiden.tags import split_layer_tag

    draft = [
        pool
        for pool in manifest.pools
        if split_layer_tag(pool.tag)[0] == rpm.TAG_MM3_DRAFT
    ]
    if not draft:
        return None
    spec = getattr(vllm_config, "speculative_config", None)
    draft_config = getattr(spec, "draft_model_config", None)
    if draft_config is None:
        raise ValueError(
            "request-owned transfer of DSpark draft pools needs the "
            "speculative_config's draft model (draft KV heads)"
        )
    heads = int(draft_config.get_total_num_kv_heads())
    parallel = vllm_config.parallel_config
    transfer = vllm_config.kv_transfer_config
    producer = transfer is not None and transfer.is_kv_producer
    group = int(
        parallel.decode_context_parallel_size
        if producer
        else parallel.tensor_parallel_size
    )
    if producer and _engine_is_pipeline(vllm_config):
        group = _raiden_dst_kv_rank_partitions(vllm_config)
    if heads <= 0 or group % heads:
        raise ValueError(
            f"{heads} DSpark draft KV heads must divide the "
            f"{'producer DCP' if producer else 'decode TP'} size {group}"
        )
    head_ranks = group // heads
    itemsize = int(manifest.storages[draft[0].storage_index].element_size())
    packing = max(1, 4 // itemsize)
    split = head_ranks * max(1, packing // 2)
    page_tokens = int(vllm_config.cache_config.block_size)
    if page_tokens % split:
        raise ValueError(
            f"draft split {split} does not divide the {page_tokens}-token block"
        )
    dcp = group if producer else 1
    return _RequestOwnedDraft(
        head_ranks=head_ranks,
        split=split,
        page_token_heads=page_tokens * dcp // head_ranks,
    )


def _minimax_m3_draft_head_major(vllm_config: VllmConfig) -> bool:
    """Whether a MiniMax M3 pipeline producer stores its DSpark draft KV
    head-major (`pp_validation.register_pp_draft_kv_head_major`)."""
    from vllm_torchtpu.platforms.pp_validation import pp_draft_kv_head_major

    return pp_draft_kv_head_major(vllm_config)


def _minimax_m3_draft_head_ranks(vllm_config: VllmConfig, dst_dcp: int) -> int:
    """Destination ranks per draft KV head (`cp_draft_attention`): the
    head's TP replicas over the destination TP group, which is its DCP group
    (`_raiden_minimax_pipeline_topology`)."""
    heads = vllm_config.speculative_config.draft_model_config.get_total_num_kv_heads()
    if heads <= 0 or dst_dcp % heads:
        raise ValueError(
            f"{heads} DSpark draft KV heads must divide the destination DCP "
            f"size {dst_dcp} (one KV head per destination rank)"
        )
    return dst_dcp // heads


def _check_minimax_m3_pipeline_pools(manifest: Any, vllm_config: VllmConfig) -> None:
    """A MiniMax M3 pipeline stage ships whole pages of its target caches.
    The DSpark draft's KV (last stage) is head-split and token-split over
    the destination's DCP ranks (`cp_draft_attention`); it ships only when
    the producer stores it head-major (pp_draft_kv_head_major), one span per
    page and head (`lower_head_major_dcp_spans`)."""
    from vllm_torchtpu.distributed.kv_transfer.raiden import pool_manifest as rpm
    from vllm_torchtpu.distributed.kv_transfer.raiden.tags import split_layer_tag

    draft = [
        pool.layer_name
        for pool in manifest.pools
        if split_layer_tag(pool.tag)[0] == rpm.TAG_MM3_DRAFT
    ]
    if draft and not _minimax_m3_draft_head_major(vllm_config):
        raise NotImplementedError(
            "Raiden MiniMax M3 pipeline producer sends DSpark draft KV only "
            f"stored head-major ({len(draft)} draft pools, e.g. {draft[0]!r}): "
            "the decode peer shards it by KV head and token over DCP; use a "
            "plan that stores it head-major (MiniMax M3: "
            "agentx-disagg-prefill-pp)"
        )
    if draft:
        # A request-owned destination splits each head over its TP ranks
        # (`_request_owned_draft_geometry`), a DCP destination over DCP.
        _minimax_m3_draft_head_ranks(
            vllm_config,
            _stage3_request_owned(vllm_config) or _raiden_dst_dcp_size(vllm_config),
        )


def _check_pipeline_layer_partition(
    gathered: Sequence[Sequence[tuple[str, str, int]]], partition: Sequence[int]
) -> None:
    """Every stage's pools (``gathered`` over the pipeline group, in stage
    order) lie in that stage under the stage-major row's ``partition``."""
    from vllm_torchtpu.distributed.kv_transfer.raiden import pool_manifest as rpm

    if len(gathered) != len(partition):
        raise ValueError(
            f"{PIPELINE_SOURCE_LAYER_PARTITION_KEY} lists {len(partition)} "
            f"stages; the pipeline has {len(gathered)}"
        )
    for stage, pools in enumerate(gathered):
        for _, name, _ in pools:
            got = rpm.minimax_m3_layer_stage(rpm.layer_index_from_name(name), partition)
            if got != stage:
                raise ValueError(
                    f"{PIPELINE_SOURCE_LAYER_PARTITION_KEY}={list(partition)} "
                    f"puts {name!r} on stage {got}; it is on stage {stage} "
                    "(match VLLM_PP_LAYER_PARTITION)"
                )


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


def _cap_stage3_lease_hints(
    hints: list[int],
    is_stage3_pool: list[bool],
    *,
    cap: int,
    leases: int,
    request_pages: int,
) -> list[int]:
    """Bounded host staging hints with the Stage-3 packed pools capped at
    `cap` blocks per lease (pp_stage3_staging_lease_blocks).

    Raiden's arena is leases x max(hint) slots per storage, and a transfer
    takes every slot it touches at once: one that needs more slots than the
    arena is refused ("needs N slots ... but the arena holds only M"), not
    cycled through it. So the cap is refused here when leases x cap cannot
    hold one max-length request."""
    if cap <= 0:
        return list(hints)
    if leases * cap < request_pages:
        raise ValueError(
            f"pp_stage3_staging_lease_blocks={cap} x staging leases={leases} "
            f"holds fewer than the {request_pages} pages of a max-length request; "
            "Raiden would refuse that transfer (a transfer takes all its slots "
            "at once). Raise the cap or TPU_RAIDEN_POOL_STAGING_LEASES."
        )
    return [
        min(hint, cap) if stage3 and hint > 0 else hint
        for hint, stage3 in zip(hints, is_stage3_pool, strict=True)
    ]


def _stage3_pull_chunk_tokens(vllm_config: VllmConfig) -> int:
    """Tokens per chunk registration of a chunked Stage-3 pull (plan knob
    pp_stage3_pull_chunk_tokens, through
    `pp_validation.pp_stage3_pull_chunk_tokens`); 0 = one registration per
    request. Only a pipeline producer chunks: packed, or, splitting its
    request-owned sends (target, draft), per
    `_stage3_owned_split_chunk_tokens`."""
    transfer = vllm_config.kv_transfer_config
    if (
        not _engine_is_pipeline(vllm_config)
        or transfer is None
        or not transfer.is_kv_producer
    ):
        return 0
    if (
        _use_raiden_minimax_admission()
        and bool(_stage3_request_owned(vllm_config))
        and vllm_config.speculative_config is not None
    ):
        return _stage3_owned_split_chunk_tokens(vllm_config)
    if pd_staging_rows(vllm_config) <= 0:
        return 0
    from vllm_torchtpu.platforms.pp_validation import pp_stage3_pull_chunk_tokens

    return int(pp_stage3_pull_chunk_tokens(vllm_config))


def _stage3_owned_split_chunk_tokens(vllm_config: VllmConfig) -> int:
    """Tokens per chunk of a request-owned split producer (request-owned
    decode with a DSpark draft): each chunk registers as its own target and
    draft parts, so the decode pulls a long request chunk by chunk, each
    under its own receive timeout.
    ``kv_connector_extra_config.stage3_owned_chunk_tokens`` (default 0 =
    one target and one draft registration per request); the decode must
    take chunked owned pulls."""
    extra = raiden_connector_extra_config(vllm_config) or _get_extra_config(vllm_config)
    raw = extra.get("stage3_owned_chunk_tokens", 0)
    tokens = _as_int(raw if raw is not None else 0)
    if tokens is None or tokens < 0:
        raise ValueError(
            f"stage3_owned_chunk_tokens must be an integer >= 0, got {raw!r}"
        )
    return tokens


def _stage3_pull_chunks(num_tokens: int, chunk_tokens: int) -> list[tuple[int, int]]:
    """Token ranges ``[tok0, tok1)`` of a chunked Stage-3 pull, or ``[]``
    when the request registers whole (chunking off, or it fits one chunk).
    Chunk k covers ``[k * C, min((k + 1) * C, num_tokens))``."""
    if chunk_tokens <= 0 or num_tokens <= chunk_tokens:
        return []
    return [
        (start, min(start + chunk_tokens, num_tokens))
        for start in range(0, num_tokens, chunk_tokens)
    ]


def _stage3_shadow_job_key(req_id: str, k: int) -> str:
    """Register-job key of chunk ``k`` of a shadow copy-out send."""
    return f"{req_id}\x00shadow{int(k)}"


def _stage3_shadow_job_req(key: str) -> str | None:
    """The send of a shadow copy-out register-job key (None otherwise)."""
    head, sep, tail = key.rpartition("\x00shadow")
    return head if sep and tail.isdigit() else None


def _stage3_pull_chunk_key(req_id: str, uuid: int, k: int) -> tuple[str, int]:
    """Registration key ``(req_id_k, uuid_k)`` of pull chunk ``k`` (the wire
    contract with the consumer: ``f"{req_id}.c{k}"``, ``uuid + k``)."""
    return f"{req_id}.c{k}", (int(uuid) + int(k)) & (2**63 - 1)


def _stage3_chunk_token_index(base_req_id: str, chunk_id: str) -> int | None:
    """Token-order index k of a pull chunk registration ``chunk_id`` of
    ``base_req_id`` (``{base}.c{k}``, a request-owned part
    ``{base}.c{k}.own-<part>`` too); None for an unchunked part."""
    prefix = f"{base_req_id}.c"
    if not chunk_id.startswith(prefix):
        return None
    digits = chunk_id[len(prefix) :].split(".", 1)[0]
    return int(digits) if digits.isdigit() else None


def _stage3_chunk_tail_first(vllm_config: VllmConfig) -> bool:
    """``kv_connector_extra_config["stage3_chunk_tail_first"]`` (default
    off; set on BOTH peers): a chunked request-owned split registers (the
    producer) and pulls (the decode) its chunks last first. A decode with a
    prefix hit pulls only the tail chunks: in order, they registered after
    every skipped head chunk. The two orders must agree, as the decode
    starts its chunks in its order and each waits for its registration."""
    extra = raiden_connector_extra_config(vllm_config)
    return bool(extra) and extra.get("stage3_chunk_tail_first") is True


def _stage3_skip_head_drop(vllm_config: VllmConfig) -> bool:
    """``kv_connector_extra_config["stage3_skip_head_drop"]`` (default off;
    producer only; needs ``stage3_chunk_tail_first``, and the worker also
    needs pp_stage3_chunk_staging > 0): once the consumer cancels pull chunk
    c of a chunked send, the send's still-unpacked chunks below c are
    dropped as terminal (no pack, no register RPC) instead of each being
    packed, registered and cancelled in turn.

    Assumes the consumer skips a HEAD PREFIX: a decode with a prefix hit
    skips chunks 0..sk-1 and releases them all in one call, so a consumer
    cancel of chunk c implies every chunk below c is cancelled too."""
    extra = raiden_connector_extra_config(vllm_config)
    return (
        bool(extra)
        and extra.get("stage3_skip_head_drop") is True
        and _stage3_chunk_tail_first(vllm_config)
    )


def _stage3_presignal_window(vllm_config: VllmConfig) -> int:
    """``kv_connector_extra_config["stage3_presignal_window"]`` (default 0 =
    off; producer only, needs pp_stage3_chunk_staging > 0): a chunked send
    packs at most this many chunks until the consumer has made one of its
    chunks terminal (pulled, cancelled or dropped); then the full chunk
    staging window applies.

    A decode with a local prefix hit cancels its skipped head chunks, but
    only after it sees the request, while every chunk of a short send fits
    the first window: those rows are packed, held and cancelled unread
    (72% of packed rows at c160). Tail first, the first chunks packed are
    the ones a decode pulls, so holding the rest until its first signal
    leaves the skipped head unpacked (`_stage3_skip_head_drop` then drops
    it) without stalling the pull."""
    extra = raiden_connector_extra_config(vllm_config)
    if not extra:
        return 0
    try:
        return max(0, int(extra.get("stage3_presignal_window", 0) or 0))
    except (TypeError, ValueError):
        return 0


def _stage3_status_probe_s(vllm_config: VllmConfig | None) -> float:
    """Registry status probe interval of a producer:
    ``kv_connector_extra_config["stage3_status_probe_s"]`` when set (> 0),
    else TPU_RAIDEN_STAGE3_STATUS_PROBE_S (`get_stage3_status_probe_s`).

    A decode's cancel of an unclaimed registration retires only the registry
    row; the producer frees the chunk's rows and pages when its probe sees
    it, one interval after registering at the earliest and then once per
    interval (cancelled chunks held p50 2.5 s at 1 s). A short interval frees
    them about when the decode releases them, for one batched registry query
    per interval on the register worker."""
    extra = raiden_connector_extra_config(vllm_config) if vllm_config else None
    if extra:
        try:
            value = float(extra.get("stage3_status_probe_s", 0) or 0)
        except (TypeError, ValueError):
            value = 0.0
        if value > 0:
            return value
    return dist_utils.get_stage3_status_probe_s()


def _stage3_single_draft_tags(tags: Sequence[str]) -> list[str]:
    """``tags`` without the draft slab tags of owners other than 0."""
    from vllm_torchtpu.distributed.kv_transfer.raiden.tags import draft_tag_owner

    return [t for t in tags if draft_tag_owner(t)[1] in (None, 0)]


def _stage3_tail_first_order(items: list[Any], tail_first: bool) -> list[Any]:
    """Chunk-ordered ``items`` in registration/pull order."""
    return list(reversed(items)) if tail_first else list(items)


def _stage3_registration_cancelled(exc: BaseException) -> bool:
    """Whether a registration error is the consumer's earlier cancel."""
    return isinstance(
        exc, (RuntimeError, ValueError)
    ) and _STAGE3_REGISTRATION_CANCELLED_ERROR in str(exc)


def _owned_shadow_lockstep(vllm_config: VllmConfig | None) -> bool:
    """kv_connector_extra_config owned_shadow_lockstep (producer,
    owned_shadow_slots > 0; False when absent): see
    `raiden.owned_shadow.parse_owned_shadow_lockstep`."""
    if vllm_config is None or _owned_shadow_slots(vllm_config) <= 0:
        return False
    from vllm_torchtpu.distributed.kv_transfer.raiden.owned_shadow import (
        parse_owned_shadow_lockstep,
    )

    return parse_owned_shadow_lockstep(raiden_connector_extra_config(vllm_config))


def _owned_shadow_lockstep_groups(vllm_config: VllmConfig | None) -> int:
    """kv_connector_extra_config owned_shadow_lockstep_groups (producer,
    with owned_shadow_lockstep; 1 otherwise): see
    `raiden.owned_shadow.parse_owned_shadow_lockstep_groups`."""
    if vllm_config is None or not _owned_shadow_lockstep(vllm_config):
        return 1
    from vllm_torchtpu.distributed.kv_transfer.raiden.owned_shadow import (
        parse_owned_shadow_lockstep_groups,
    )

    groups = parse_owned_shadow_lockstep_groups(
        raiden_connector_extra_config(vllm_config)
    )
    slots = _owned_shadow_slots(vllm_config)
    if groups > slots or slots % groups:
        raise ValueError(
            f"owned_shadow_lockstep_groups {groups} must divide the "
            f"owned_shadow_slots {slots}"
        )
    return groups


@dataclass
class _ShadowChunk:
    """One owned-split chunk (its target and draft parts) waiting for its
    shadow slot (owned_shadow_slots), or, published ahead, for its step's
    forward (`ready`)."""

    req_id: str
    uuid: int
    k: int
    slot: int
    ready: bool
    # (part_id, part_uuid, tags, block_ids, tokens) of the parts to
    # register, in order.
    todo: list[Any]
    lower: Any
    registered_ahead: bool
    chunked: bool
    expiration_time: float
    event_fields: dict[str, Any]
    enqueued_t: float = dataclasses.field(default_factory=time.monotonic)


@dataclass
class _Stage3ChunkedSend:
    """A base request registered as pull chunks: it reports one
    finished_sending once every chunk is terminal."""

    uuid: int
    local_block_ids: tuple[int, ...]
    num_tokens: int
    chunk_ids: tuple[str, ...]
    terminal: set[int] = dataclasses.field(default_factory=set)
    # Chunk staging: chunks registered from now on wait for the finish.
    finish_pending: bool = False
    # Chunk staging: the send's publish deadline (scheduler finish + pull
    # timeout). The first chunk armed expires at it rather than a TTL
    # restarted at the (possibly late) registration; later chunks chain
    # from progress. inf: published ahead (armed from the finish).
    deadline: float = float("inf")
    # The scheduler finished the request (owned-split parts registering on
    # the worker take finish_pending from it at their completion).
    finished: bool = False
    # pp_stage3_free_after_pack: the staging-order positions of the chunks
    # packed (pack complete on the device), and whether the base was
    # reported then (its later all-terminal report is deduplicated). A
    # chunk made terminal without a pack (dropped, cancelled) counts too.
    # An owned split (its parts register the source blocks, never packed)
    # keeps it empty: it reports only at all-terminal.
    packed: set[int] = dataclasses.field(default_factory=set)
    freed_after_pack: bool = False
    # Token-order chunk indices (``{base}.c{k}``) whose registration
    # completed natively: a consumer pulled them. Self-completed empty
    # registrations do not count. A chunk below a pulled one that goes
    # unclaimed or is cancelled by the consumer was skipped (prefix hit),
    # not abandoned (`_stage3_chunk_skipped_by_consumer`).
    pulled: set[int] = dataclasses.field(default_factory=set)


def _minimax_pipeline_registers_ahead(vllm_config: VllmConfig) -> bool:
    """Whether a MiniMax M3 pipeline producer publishes its Stage-3 sends in
    the prompt-completing step (plan knob pp_register_ahead, through
    `pp_validation.pp_stage3_register_ahead`). A TP producer never does.
    With packed staging the rows are packed, and the send registered, after
    that step's forward (`TPUConnector.wait_for_save`)."""
    if not _engine_is_pipeline(vllm_config):
        return False
    from vllm_torchtpu.platforms.pp_validation import pp_stage3_register_ahead

    return bool(pp_stage3_register_ahead(vllm_config))


def _uses_tp_stage3_source(vllm_config: VllmConfig) -> bool:
    """Whether the producer's TP ranks are transfer ranks. A pipeline
    producer's transfer ranks are its stages instead (GLM, MiniMax M3)."""
    return (
        (_use_raiden_glm_admission() and not _engine_is_pipeline(vllm_config))
        or (_use_raiden_minimax_admission() and not _engine_is_pipeline(vllm_config))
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

    def stage3_pending_send_pressure(
        self, *, count_blocks: bool = False
    ) -> tuple[int, int]:
        """Return ``(pending_sends, distinct_pinned_blocks)`` for active
        Stage-3 producer sends whose source blocks are still pinned."""
        sched = self.connector_scheduler
        if sched is None:
            return 0, 0
        fn = getattr(sched, "stage3_pending_send_pressure", None)
        if fn is None:
            return 0, 0
        return fn(count_blocks=count_blocks)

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

    def register_runner(self, runner: "TPUModelRunner") -> None:
        assert self.connector_worker is not None
        self.connector_worker.register_runner(runner)

    def bind_connector_metadata(self, connector_metadata: Any) -> None:
        super().bind_connector_metadata(connector_metadata)
        # pp_draft_kv_window: the step's slot-map updates reach the draft
        # stage's map before its forward and packs (every connector of a
        # multi-connector binds before any starts loading).
        seqs = getattr(connector_metadata, "stage3_finish_seqs", None)
        if seqs and self.use_raiden and self.connector_worker is not None:
            # owned_shadow_lockstep: the scheduler's finish ranks reach the
            # worker before this step's finished requests (get_finished).
            cast(
                TPURaidenConnectorWorker, self.connector_worker
            )._stage3_finish_seq_sched.update(seqs)
        finish_slots = getattr(connector_metadata, "stage3_finish_slots", None)
        if finish_slots and self.use_raiden and self.connector_worker is not None:
            cast(
                TPURaidenConnectorWorker, self.connector_worker
            )._stage3_finish_slot_sched.update(finish_slots)
        updates = getattr(connector_metadata, "draft_window_updates", None)
        if updates:
            from vllm_torchtpu.core import draft_window

            window = draft_window.worker()
            if window is not None:
                window.apply(updates)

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
        start_load_kv -> process_send_load instead.

        The one exception: packed Stage-3 sends published ahead of the finish
        are packed here, after this step's forward wrote their last pages
        (`TPURaidenConnectorWorker.pack_deferred_stage3_sends`)."""
        worker = self.connector_worker
        if isinstance(worker, TPURaidenConnectorWorker):
            worker.pack_deferred_stage3_sends()

    def get_finished(self, finished_req_ids: set[str]) -> tuple[set[str], set[str]]:
        assert self.connector_worker is not None
        return self.connector_worker.get_finished(finished_req_ids)

    def overlap_stage3_load_drain(self, finished_req_ids: set[str] | None) -> None:
        """See TPURaidenConnectorWorker.overlap_stage3_load_drain."""
        worker = self.connector_worker
        if isinstance(worker, TPURaidenConnectorWorker):
            worker.overlap_stage3_load_drain(finished_req_ids)

    def drain_ahead_sends_after_forward(self, *, fenced: bool) -> None:
        """See TPURaidenConnectorWorker.drain_ahead_sends_after_forward."""
        worker = self.connector_worker
        if isinstance(worker, TPURaidenConnectorWorker):
            worker.drain_ahead_sends_after_forward(fenced=fenced)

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
        # pp_draft_kv_window: the draft stage's side pool lives here, in the
        # scheduler process; its map updates ride this connector's metadata.
        self._draft_window = None
        if self.is_producer:
            from vllm_torchtpu.core import draft_window

            self._draft_window = draft_window.setup_scheduler(vllm_config)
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
        # Packed staging slot of each in-flight send (`_stage3_finished_sends`)
        # under pp_packed_staging_slots > 1.
        self._stage3_packed_slots = _stage3_packed_staging_slots(vllm_config)
        # Request-owned shadow copy-out (owned_shadow_slots): the next base
        # slot a producer's send gets (its chunk k rides base + k).
        self._owned_shadow_slots = _owned_shadow_slots(vllm_config)
        self._owned_shadow_next = 0
        # owned_shadow_flat: the producer's workers pick each chunk's slot.
        self._owned_shadow_flat = _owned_shadow_flat(vllm_config)
        # stage3_hold_dump_s: producer sends whose blocks vLLM holds
        # (req_id -> (blocks, finish time)) and the last dump time.
        self._hold_dump_s = _stage3_hold_dump_s(vllm_config)
        self._hold_sends: dict[str, tuple[int, float]] = {}
        self._hold_freed: list[float] = []
        self._hold_dump_t = 0.0
        # Chunked Stage-3 pull (pp_stage3_pull_chunk_tokens): 0 = off.
        self._stage3_pull_chunk_tokens = _stage3_pull_chunk_tokens(vllm_config)
        self._stage3_packed_slot_rows = (
            _stage3_packed_slot_rows(vllm_config)
            if self._stage3_packed_slots > 1
            else []
        )
        self._stage3_send_slot: dict[str, int] = {}
        self._stage3_next_slot = 0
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
        # owned_shadow_lockstep: the finish rank of each chunked send, given
        # here (one source for every pipeline stage) and passed to the decode
        # in its transfer params (`OWNED_FINISH_SEQ_KEY`).
        self._stage3_lockstep_groups = (
            _owned_shadow_lockstep_groups(vllm_config)
            if _owned_shadow_lockstep(vllm_config)
            else 0
        )
        self._stage3_finish_seq_next = 0
        self._stage3_finish_seq_updates: dict[ReqId, int] = {}
        self._stage3_finish_slot_updates: dict[ReqId, int] = {}
        self._stage3_lockstep_group_slot: list[int] = [0] * max(
            1, self._stage3_lockstep_groups
        )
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

    def _minimax_registers_ahead(self) -> bool:
        """`_minimax_pipeline_registers_ahead`, resolved once (it reads the
        model plan's profile)."""
        cached = getattr(self, "_minimax_registers_ahead_cached", None)
        if cached is None:
            cached = _minimax_pipeline_registers_ahead(self.vllm_config)
            self._minimax_registers_ahead_cached = cached
        return cached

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
        DSv4 and Kimi-K3 producers keep finish-time registration. A MiniMax
        (TP Stage-3 source) producer registers ahead under
        additional_config prefill_async (register_ahead); a MiniMax M3
        pipeline producer only when its plan sets pp_register_ahead
        (`_minimax_pipeline_registers_ahead`)."""
        return (
            self.is_producer
            and _use_raiden_stage3_transport()
            and not _use_raiden_glm_admission()
            and not _use_raiden_dsv4_admission()
            and (
                (
                    not _uses_tp_stage3_source(self.vllm_config)
                    and (
                        not _use_raiden_minimax_admission()
                        or not _engine_is_pipeline(self.vllm_config)
                        or self._minimax_registers_ahead()
                    )
                )
                or (
                    _uses_tp_stage3_source(self.vllm_config)
                    and _use_raiden_minimax_admission()
                    and prefill_async.register_ahead(self.vllm_config)
                )
            )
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
        if minimax and (
            (_as_int(params.get("dst_kv_rank_partitions", 0)) or 0)
            != _stage3_request_owned(self.vllm_config)
        ):
            # The producer lowers request-owned spans (owner at unit 0) only
            # for a destination of the same kv_rank_partitions.
            return (
                "Stage-3 MiniMax M3 metadata requires the producer's "
                "destination_kv_rank_partitions to match this engine's "
                "kv_rank_partitions: "
                f"dst_kv_rank_partitions={params.get('dst_kv_rank_partitions')!r}, "
                f"engine={_stage3_request_owned(self.vllm_config)}"
            )
        from vllm_torchtpu.distributed.kv_transfer.raiden.tags import (
            PACKED_STAGING_MAX_SLOTS,
        )

        packed_slot = _as_int(params.get("packed_slot", 0))
        if packed_slot is None or not 0 <= packed_slot < PACKED_STAGING_MAX_SLOTS:
            return (
                "Stage-3 packed_slot must be an integer in "
                f"[0, {PACKED_STAGING_MAX_SLOTS}), got {params.get('packed_slot')!r}"
            )
        shadow_slots = _owned_shadow_slots(self.vllm_config)
        if shadow_slots > 0:
            from vllm_torchtpu.distributed.kv_transfer.raiden.owned_shadow import (
                OWNED_SHADOW_SLOT_PARAM,
            )

            shadow_slot = _as_int(params.get(OWNED_SHADOW_SLOT_PARAM))
            if shadow_slot is None or not 0 <= shadow_slot < shadow_slots:
                return (
                    f"Stage-3 {OWNED_SHADOW_SLOT_PARAM} must be an integer in "
                    f"[0, {shadow_slots}) (owned_shadow_slots on both peers), "
                    f"got {params.get(OWNED_SHADOW_SLOT_PARAM)!r}"
                )
        if chunk_plan.has_chunk_params(params):
            reason = chunk_plan.validate_chunk_params(
                params, num_tokens=num_tokens, block_tokens=self.block_size * dcp_size
            )
            if reason is None and not self._stage3_chunked_pull_supported():
                reason = (
                    "this engine takes no chunked pulls (needs "
                    "stage3_pull_inflight_mib > 0 and packed staging rows, or "
                    "a request-owned split pull; one transfer group and async "
                    "loads)"
                )
            if reason is not None:
                # Never fall back to the base key: the producer did not
                # register it.
                logger.error(
                    "Stage-3 chunked pull refused for req_id=%s source_req_id=%s: %s",
                    request.request_id,
                    source_req_id,
                    reason,
                )
                return f"Stage-3 chunked pull: {reason}"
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
            packed_slot=packed_slot,
        )
        return None

    def _stage3_chunked_pull_supported(self) -> bool:
        """Packed staging paces chunks by bytes; a request-owned split pull
        (no packed staging) by the leader's per-source window
        (`_pump_stage3_owned_chunks`)."""
        return (
            (
                (
                    _stage3_pull_inflight_bytes(self.vllm_config) > 0
                    and pd_staging_rows(self.vllm_config) > 0
                )
                or _stage3_owned_split_pull(self.vllm_config)
            )
            and len(self._stage3_transfer_groups) <= 1
            and not dist_utils.get_raiden_inline_load()
        )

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
            packed_slot=int(params.get("packed_slot", 0) or 0),
            shadow_slot=int(params.get("owned_shadow_slot", 0) or 0),
            chunk_tokens=_stage3_chunk_tokens(params),
            **_stage3_finish_rank_fields(params),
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
                chunk_tokens=_stage3_chunk_tokens(params),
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
            chunk_tokens=_stage3_chunk_tokens(params),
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
        if self._hold_dump_s > 0:
            self._hold_dump()
        if self.reqs_to_release:
            meta.reqs_to_release, self.reqs_to_release = self.reqs_to_release, {}
        if self._draft_window is not None:
            meta.draft_window_updates = self._draft_window.drain_updates()
        if self._stage3_finish_seq_updates:
            meta.stage3_finish_seqs = self._stage3_finish_seq_updates
            self._stage3_finish_seq_updates = {}
        if self._stage3_finish_slot_updates:
            meta.stage3_finish_slots = self._stage3_finish_slot_updates
            self._stage3_finish_slot_updates = {}
        return meta

    def _hold_dump(self) -> None:
        """stage3_hold_dump_s: logs the producer sends vLLM holds blocks for
        (count, blocks, ages) and the hold times of those freed since."""
        now = time.monotonic()
        if now - self._hold_dump_t < self._hold_dump_s:
            return
        self._hold_dump_t = now
        held = self._hold_sends
        ages = [now - t for _, t in held.values()]
        freed, self._hold_freed = self._hold_freed, []
        logger.info(
            "Stage-3 holddump sched: held=%d blocks=%d age<5/30/60/180/+=%s "
            "oldest=%.1fs; freed=%d hold mean %.1fs max %.1fs",
            len(held),
            sum(blocks for blocks, _ in held.values()),
            _hold_dump_ages(ages),
            max(ages, default=0.0),
            len(freed),
            sum(freed) / len(freed) if freed else 0.0,
            max(freed, default=0.0),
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
        if delay_free_blocks and self._hold_dump_s > 0:
            self._hold_sends[req_id] = (len(block_ids), time.monotonic())
        if delay_free_blocks and self._stage3_wants_finish_seq(params):
            params = self._stage3_stamp_finish_seq(req_id, params)
        return delay_free_blocks, params

    def _stage3_wants_finish_seq(self, params: Any) -> bool:
        """owned_shadow_lockstep: every held send takes a finish rank, whole
        (one-chunk) sends too. Whole sends also hold flat shadow slots; with
        no scheduler rank the stages ranked them by a count of their own that
        starts at 0, so they took slots ahead of every chunked send the
        decode had already seated (a slot/decode-KV cycle)."""
        return self._stage3_lockstep_groups > 0 and isinstance(params, dict)

    def _stage3_stamp_finish_seq(
        self, req_id: str, params: dict[str, Any]
    ) -> dict[str, Any]:
        """owned_shadow_lockstep: gives a finished send its finish rank.
        The pipeline stages take it from the connector metadata and order
        their shadow slots by it (group = rank % groups); the decode gets it
        with the groups and slots per group in the transfer params, so it
        pulls (and lands) chunks in the producer's slot order.

        With non-flat per-slot buffers (`owned_shadow_flat=False`), each
        lockstep group also advances a deterministic per-group slot cursor
        at finish time so every PP stage and Decode agree on the exact
        independent slot buffer without sharing a single PJRT array."""
        seq = self._stage3_finish_seq_next
        self._stage3_finish_seq_next += 1
        self._stage3_finish_seq_updates[req_id] = seq
        groups = self._stage3_lockstep_groups
        slots = _owned_shadow_slots(self.vllm_config)
        per = max(1, slots // groups)
        params = dict(params)
        params[OWNED_FINISH_SEQ_KEY] = seq
        params[OWNED_FINISH_GROUPS_KEY] = groups
        params[OWNED_FINISH_PER_GROUP_KEY] = per
        if not self._owned_shadow_flat and slots > 0:
            from vllm_torchtpu.distributed.kv_transfer.raiden.owned_shadow import (
                OWNED_SHADOW_SLOT_PARAM,
            )

            group = seq % groups
            base_in_group = self._stage3_lockstep_group_slot[group]
            chunks = max(1, int(params.get("stage3_chunk_count") or 1))
            self._stage3_lockstep_group_slot[group] = (base_in_group + chunks) % per
            base_slot = group * per + base_in_group
            params[OWNED_SHADOW_SLOT_PARAM] = base_slot
            self._stage3_finish_slot_updates[req_id] = base_slot
            pending_send = self.reqs_to_send.get(req_id)
            if pending_send is not None:
                pending_send.shadow_slot = base_slot
        return params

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
        packed_slot = self._assign_stage3_packed_slot(
            request.request_id, len(normalized_ids)
        )
        shadow_slot = self._assign_owned_shadow_slot(num_tokens)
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
            packed_slot=packed_slot,
            shadow_slot=shadow_slot,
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
        if self._stage3_packed_slots > 1:
            params["packed_slot"] = packed_slot
        if self._owned_shadow_slots > 0:
            from vllm_torchtpu.distributed.kv_transfer.raiden.owned_shadow import (
                OWNED_SHADOW_SLOT_PARAM,
            )

            params[OWNED_SHADOW_SLOT_PARAM] = shadow_slot
        pull_chunks = _stage3_pull_chunks(num_tokens, self._stage3_pull_chunk_tokens)
        if pull_chunks:
            # The workers register the request as these chunks instead.
            params["stage3_chunk_tokens"] = self._stage3_pull_chunk_tokens
            params["stage3_chunk_count"] = len(pull_chunks)
        if (_use_raiden_glm_admission() or _use_raiden_minimax_admission()) and params[
            "dst_dcp_size"
        ] > 1:
            params["dst_interleave_size"] = _raiden_dst_interleave_tokens(
                self.vllm_config
            )
        owned = _stage3_request_owned(self.vllm_config)
        if owned:
            params["dst_kv_rank_partitions"] = owned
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
            self._stage3_send_slot.pop(req_id, None)
            held = self._hold_sends.pop(req_id, None)
            if held is not None:
                self._hold_freed.append(time.monotonic() - held[1])

    def stage3_pending_send_pressure(
        self, *, count_blocks: bool = False
    ) -> tuple[int, int]:
        """Return ``(pending_sends, distinct_pinned_blocks)`` for active
        Stage-3 producer sends whose source blocks have not yet been released
        via ``finished_sending``."""
        if not self.is_producer or not self._stage3_finished_sends:
            return 0, 0
        n_sends = len(self._stage3_finished_sends)
        if not count_blocks:
            return n_sends, 0
        pinned: set[int] = set()
        for _, block_ids, _, _ in self._stage3_finished_sends.values():
            pinned.update(block_ids)
        return n_sends, len(pinned)

    def _assign_owned_shadow_slot(self, num_tokens: int) -> int:
        """A send's base shadow slot under owned_shadow_slots (0 when off):
        its chunks ride the slots after the previous send's, round robin."""
        slots = self._owned_shadow_slots
        if slots <= 0 or self._owned_shadow_flat or self._stage3_lockstep_groups > 0:
            return 0
        base = self._owned_shadow_next
        chunks = max(
            1, len(_stage3_pull_chunks(num_tokens, self._stage3_pull_chunk_tokens))
        )
        self._owned_shadow_next = (base + chunks) % slots
        return base

    def _assign_stage3_packed_slot(self, req_id: str, num_pages: int) -> int:
        """The packed staging slot that holds the request's pages with the
        fewest in-flight sends (a small slot before the max-length slot 0,
        then round robin among ties). A worker packs a slot only once its
        sends are done, so spreading sends keeps the slots' queues short."""
        slots = self._stage3_packed_slots
        if slots <= 1:
            return 0
        rows = self._stage3_packed_slot_rows
        fits = [s for s in range(slots) if rows[s] >= num_pages] or [0]
        for stale in [
            rid
            for rid in self._stage3_send_slot
            if rid not in self._stage3_finished_sends
        ]:
            del self._stage3_send_slot[stale]
        load = [0] * slots
        for slot in self._stage3_send_slot.values():
            load[slot] += 1
        start = self._stage3_next_slot
        best = min(fits, key=lambda s: (load[s], s == 0, (s - start) % slots))
        self._stage3_next_slot = (best + 1) % slots
        self._stage3_send_slot[req_id] = best
        return best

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



def _fit_staging_leases(leases: int, hints: Sequence[int], pools: Sequence[Any]) -> int:
    """The most staging leases, up to ``leases``, whose arena stays smaller
    than every bounded pool.

    tpu_sync's bounded staging arena is ``leases x max(hint)`` slots per
    storage, shared slot by slot by concurrent transfers (a transfer waits for
    free slots and fails only if it needs more than the whole arena). An arena
    as large as its pool keeps the full host mirror instead, pinning a copy of
    the whole device pool: a 1M-token decode (8192-page hint) with 2 leases
    over an 11850-block pool pinned ~60 GiB per rank. Fewer leases lose no
    transfer (one max-length request still fits one lease) and keep the
    concurrency of small transfers, so clamp and say so. GDN state pools
    (hint 1) do not constrain the count."""
    fit = leases
    for hint, pool in zip(hints, pools, strict=True):
        # Page pools only: a GDN state pool's hint is its one block, and its
        # pool is a handful of request slots whose mirror is negligible.
        if hint > 1:
            fit = min(fit, (int(pool.num_blocks) - 1) // int(hint))
    if fit >= leases:
        return leases
    if fit >= 1:
        logger.warning(
            "Raiden bounded host staging: %d leases x the per-transfer hint "
            "reach the smallest bounded pool, which would keep the full host "
            "mirror; using %d lease(s)",
            leases,
            fit,
        )
        return fit
    logger.warning(
        "Raiden bounded host staging: one max-length transfer's pages reach "
        "the smallest bounded pool; the full host mirror stays (pinned host "
        "memory = the device pool)"
    )
    return leases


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
        # Request-owned decode (kv_rank_partitions): pages per rank, and the
        # loads whose owner is another rank. Such a rank gets no bytes and
        # no native terminal: it reports the receive done once the leader's
        # submission is accepted (the owner's terminal decides the request).
        self._stage3_owned_pages_per_rank = 0
        self._stage3_owned_draft: _RequestOwnedDraft | None = None
        # Request-owned draft slabs: one draft pool per owner rank
        # (`rpm.request_owned_draft_slabs`); the partition count, 0 when off.
        self._stage3_owned_slabs = 0
        # Flat slab pools: loads address draft pages by view row.
        self._stage3_owned_slab_flat = False
        # Storage index -> the slab base native wraps for a decode draft cache
        # that is a view of it; the layout fingerprint measures the base.
        self._stage3_view_bases: dict[int, Any] = {}
        # Draft landing (`_kv_rank_draft_landing`): layer name -> landing
        # buffer, free landing rows, and per draft part registration ID its
        # (landing rows, slab view rows).
        self._stage3_draft_landing: dict[str, Any] = {}
        self._stage3_draft_landing_free: list[int] = []
        self._stage3_draft_landing_rows: dict[str, tuple[list[int], list[int]]] = {}
        # Landing rows of terminal parts, freed only once every TP rank saw the
        # part terminal (`_stage3_sync_landing`): rank 0 submits with its own
        # landing rows, so every rank's free list must stay identical.
        self._stage3_draft_landing_retired: dict[str, list[int]] = {}
        self._stage3_draft_landing_fences: dict[str, Any] = {}
        # stage3_draft_packed (`raiden.draft_packed`): the draft layers in
        # packed order (layer index, layer name, storage index); on a decode
        # the packed landing buffer and its layout.
        self._stage3_draft_packed_layers: list[tuple[int, str, int]] = []
        self._stage3_draft_packed_buf: Any = None
        self._stage3_draft_packed_layout: Any = None
        self._stage3_nonowner_loads: set[str] = set()
        # Request-owned two-part loads: destination request -> the part
        # registration IDs whose native terminal this rank still awaits
        # (owner: target + draft; any other rank: draft), and whether any
        # failed (`_fold_stage3_owned_parts`).
        self._stage3_owned_parts: dict[str, tuple[set[str], list[bool]]] = {}
        # Stage-3 coordination runs on background submit threads so the
        # multi-hop source-controller RPC never blocks a model-runner step.
        # The model-runner thread stages every scheduler-visible table before
        # enqueueing a task; the workers touch nothing but the facade RPC and
        # hand results back through _stage3_submit_outcomes, drained under
        # _stage3_submit_lock at the top of each poll.
        # queue.Queue for its task tracking: join() fences "every enqueued
        # submission has appended its outcome".
        # `STAGE3_PARKED_STATUS_PROBE_KEY` (decode only).
        self._stage3_parked_status_probe = (
            not self.is_producer and _stage3_parked_status_probe(vllm_config)
        )
        # Source controller address -> (future, probed keys) of the one
        # in-flight parked-chunk status probe, and the last probe time.
        self._stage3_parked_probe_jobs: dict[str, tuple[Any, list]] = {}
        self._stage3_parked_probe_last: dict[str, float] = {}
        self._stage3_parked_probe_pool: Any = None
        self._stage3_parked_probe_stats: Counter = Counter()
        self._stage3_parked_probe_log_s = 0.0
        # Pre-dispatch registration readiness probe for `_stage3_owned_chunk_queue`
        # (both chunked and unchunked parent="" items under TargetLanding /
        # draft_landing): prevents unregistered items from taking landing rows,
        # parking for 600s, and starving registered Prefill lockstep groups.
        self._stage3_queued_probe_jobs: dict[str, tuple[Any, list]] = {}
        self._stage3_queued_probe_last: dict[str, float] = {}
        self._stage3_queued_ready_keys: set[tuple[str, int]] = set()
        self._stage3_queued_seen_at: dict[str, float] = {}
        self._stage3_queued_probe_stats: Counter = Counter()
        self._stage3_submit_queue: queue.Queue = (
            _Stage3PrioritySubmitQueue()
            if self._stage3_parked_status_probe
            else queue.Queue()
        )
        self._stage3_submit_lock = threading.Lock()
        self._stage3_submit_outcomes: list[_Stage3SubmitOutcome] = []
        self._stage3_unreachable_sources: dict[str, float] = {}
        self._stage3_submit_threads: list[threading.Thread] = []
        # `STAGE3_SUBMIT_WORKERS_KEY` (default `_STAGE3_SUBMIT_WORKERS`).
        self._stage3_submit_workers = _stage3_submit_workers(vllm_config)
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
        # req_id -> local (device) block ids, retained while a load is in flight
        # so a failed recv can surface the affected blocks for recompute. A
        # scheduler-finished load is pruned only after its native terminal.
        self._load_block_ids: dict[str, list[int]] = {}
        # Block ids of failed loads, drained by get_block_ids_with_load_errors().
        self._failed_block_ids: set[int] = set()
        # Chunked pulls: parent destination ID -> state, chunk destination ID
        # -> parent, and dispatched chunk -> (source controller, bytes) until
        # its terminal (the in-flight budget).
        self._stage3_chunked: dict[str, _Stage3ChunkedLoad] = {}
        # owned_shadow_lockstep: chunk id -> (producer finish rank, chunk
        # index, lockstep groups, slots per group) of its pull.
        self._stage3_chunk_rank: dict[str, tuple[int, int, int, int]] = {}
        self._stage3_load_chunk_parent: dict[str, str] = {}
        self._stage3_chunk_inflight: dict[str, tuple[str, int]] = {}
        self._stage3_chunk_block_bytes: int | None = None
        # Request-owned split chunked pulls (no packed staging): chunks
        # waiting, in order, for their source controller's window.
        self._stage3_owned_chunk_queue: list[_Stage3QueuedChunk] = []
        self._stage3_owned_chunk_window = (
            0 if self.is_producer else _stage3_owned_chunk_inflight(vllm_config)
        )
        self._stage3_pull_inflight_bytes = (
            0 if self.is_producer else _stage3_pull_inflight_bytes(vllm_config)
        )
        # `STAGE3_PULL_PARK_EXEMPT_KEY`: parked chunks leave the budget.
        self._stage3_pull_park_exempt = (
            not self.is_producer and _stage3_pull_park_exempt(vllm_config)
        )
        # `STAGE3_PULL_PARK_FREE_KEY`: re-attempts of parked chunks in flight
        # (they take no budget until their outcome lands).
        self._stage3_pull_park_free = self._stage3_pull_park_exempt and (
            _stage3_pull_park_free(vllm_config)
        )
        self._stage3_reattempts: set[str] = set()
        # Model-agnostic 1-storage packed Stage-3 staging controller (active
        # when an admitted multi-pool model enables packed staging rows).
        self._stage3_packed: PackedStage3StagingController | None = None
        # prefill_async: sends published ahead of the finish in the current
        # step, packed only once the step's forward and drafter are enqueued
        # (drain_ahead_sends_after_forward), not at registration time, which
        # precedes the KV writes they must read.
        self._stage3_ahead_deferred: dict[str, Any] = {}
        # One controller per packed staging slot (pp_packed_staging_slots);
        # slot 0 is `_stage3_packed`.
        self._stage3_packed_slot_ctls: list[PackedStage3StagingController] = []
        # Packed sends queued ahead of this step's forward (registered ahead
        # of the finish), packed in wait_for_save.
        self._stage3_packed_deferred = False
        # Stage-3 send policy of a packed pipeline producer (plan knobs
        # pp_stage3_max_inflight_sends / pp_stage3_pack_after_forward).
        (
            self._stage3_max_inflight_sends,
            self._stage3_pack_after_forward,
        ) = _stage3_send_policy(vllm_config)
        # Sends registered ahead whose finish arrived while they still waited
        # for packed rows.
        self._stage3_packed_finished_ahead: set[str] = set()
        # Chunked Stage-3 pull (pp_stage3_pull_chunk_tokens, 0 = off): a
        # long request registers as chunks, each its own registration; the
        # base request is reported once all of its chunks are terminal.
        self._stage3_pull_chunk_tokens = _stage3_pull_chunk_tokens(vllm_config)
        # base req_id -> its chunks; chunk req_id -> (base req_id, k).
        self._stage3_chunked_sends: dict[str, _Stage3ChunkedSend] = {}
        self._stage3_chunk_parent: dict[str, tuple[str, int]] = {}
        if self._stage3_pull_chunk_tokens > 0:
            if self._pd_send_results is not None:
                raise ValueError(
                    "pp_stage3_pull_chunk_tokens does not support "
                    "raiden_pd_send_completion"
                )
            logger.info(
                "Stage-3 chunked pull on: %d tokens per chunk",
                self._stage3_pull_chunk_tokens,
            )
        # Set when overlap_stage3_load_drain() has drained the packed load
        # queue in the current step, so get_finished() skips its own drain.
        self._stage3_load_drained_this_step = False
        # Set when overlap_stage3_load_drain() has pumped the request-owned
        # split chunk queue in the current step, so get_finished() skips its
        # redundant post-forward pump.
        self._stage3_owned_pumped_this_step = False
        # Optional lockstep stride for overlap_stage3_load_drain (dw1024v39):
        # VLLM_TPU_STAGE3_DRAIN_STRIDE=K runs _pump_stage3_owned_chunks() on
        # every K-th forward step (and immediately whenever new loads arrive or
        # requests finish, or on any no-forward step). Eliminates the 3.2-4.4ms
        # per-step Gloo TCP all_reduce + Rank-0 queue scan host bubble.
        raw_drain_stride = os.environ.get("VLLM_TPU_STAGE3_DRAIN_STRIDE", "").strip()
        try:
            drain_stride = int(raw_drain_stride) if raw_drain_stride else 1
        except ValueError:
            drain_stride = 1
        self._stage3_drain_stride = max(1, drain_stride)
        self._stage3_drain_step_counter = 0
        self._stage3_owned_queue_grew_this_step = False
        if not self.is_producer and self._stage3_drain_stride > 1:
            logger.info(
                "TPURaidenConnectorWorker: Stage-3 overlap drain stride=%d",
                self._stage3_drain_stride,
            )
        # pp_stage3_register_async: packed registrations (span lowering and
        # the native RPC, which releases the GIL) run in order on one worker
        # thread; req_id -> (future, completion run on the step thread).
        self._stage3_register_async = _stage3_register_async(vllm_config)
        # Owned-split parts of a producer without packed staging (same
        # worker pool and completion queue).
        self._stage3_owned_register_async = _stage3_owned_register_async(vllm_config)
        self._stage3_register_workers = (
            _stage3_register_workers(vllm_config)
            if self._stage3_register_async or self._stage3_owned_register_async
            else 1
        )
        # Request-owned shadow copy-out (owned_shadow_slots, producer): slot
        # ownership, the gather program, and the chunks waiting for their
        # slot (or, published ahead, for this step's forward), in order:
        # (req_id, k, slot, ready, job args).
        self._stage3_shadow: Any = None
        self._stage3_shadow_gather: Any = None
        self._stage3_shadow_pending: list[_ShadowChunk] = []
        # owned_shadow_req_window: requests whose queued chunks may take
        # slots (the oldest with chunks queued); 0 = every request.
        self._stage3_shadow_req_window = _owned_shadow_req_window(vllm_config)
        # owned_shadow_flat: a queued chunk takes any free slot (slot -1
        # until then) and registers the slot's rows under the plain tags.
        self._stage3_shadow_flat = _owned_shadow_flat(vllm_config)
        # stage3_target_packed (`raiden.owned_packed`): the producer's
        # target bytes rows (a StagingBuffer over its target arrays), the
        # decode's landing rows and unpack buffer, the full target row
        # (entries, payload bytes, row bytes), this stage's segments of it,
        # and the manifest the layout fingerprint measures.
        self._stage3_target_packed: Any = None
        self._stage3_target_unpack: Any = None
        self._stage3_target_landing: Any = None
        self._stage3_target_split = 1
        self._stage3_target_row: Any = None
        self._stage3_target_segments: tuple[Any, ...] = ()
        self._stage3_target_fp_manifest: Any = None
        self._stage3_shadow_open_reserve = _owned_shadow_open_reserve(vllm_config)
        self._stage3_shadow_req_cap = _owned_shadow_req_cap(vllm_config)
        # owned_shadow_lockstep: the PP stages start the same chunks in the
        # same order (implies owned_shadow_finish_order).
        self._stage3_shadow_lockstep = _owned_shadow_lockstep(vllm_config)
        self._stage3_shadow_lockstep_groups = _owned_shadow_lockstep_groups(
            vllm_config
        )
        self._stage3_shadow_finish_order = (
            _owned_shadow_finish_order(vllm_config) or self._stage3_shadow_lockstep
        )
        # owned_shadow_finish_order: the finish rank of each chunked send.
        self._stage3_shadow_finish_seq: dict[str, int] = {}
        # The scheduler's finish ranks (connector metadata), not yet used.
        self._stage3_finish_seq_sched: dict[str, int] = {}
        # owned_shadow_lockstep (non-flat): per-group base shadow slot from
        # scheduler metadata, keyed by req_id.
        self._stage3_shadow_finish_slot: dict[str, int] = {}
        self._stage3_finish_slot_sched: dict[str, int] = {}
        self._stage3_shadow_finish_next = 0
        # owned_shadow_flat: base requests one of whose parts the decode
        # cancelled (it failed the pull): their later chunks are cancelled
        # as soon as they register, so no slot waits a TTL for them.
        self._stage3_shadow_dead: set[str] = set()
        self._stage3_shadow_dead_tried: set[str] = set()
        # Opt-in pre-pack cancel probe for shadow-queued chunks: batch-queries
        # the local controller for status == CANCELLED before allocating a
        # shadow slot or copying KV on TPU, pruning decode-skipped head chunks
        # with zero TPU work and zero register RPCs.
        self._stage3_shadow_preprobe_cancel = (
            os.environ.get("VLLM_TPU_STAGE3_SHADOW_PREPROBE_CANCEL", "")
            .strip()
            .lower()
            in ("1", "true", "yes", "on")
        )
        self._stage3_shadow_preprobe_job: Any = None
        self._stage3_shadow_preprobe_last_t = 0.0
        self._stage3_shadow_pre_cancelled: set[tuple[str, int]] = set()
        self._stage3_shadow_preprobe_stats = [0, 0, 0, time.monotonic()]
        self._stage3_preprobe_pool: Any = None
        if self.is_producer and self._stage3_shadow_preprobe_cancel:
            logger.info(
                "Stage-3 shadow pre-pack cancel probe enabled "
                "(VLLM_TPU_STAGE3_SHADOW_PREPROBE_CANCEL=1)"
            )
        # Opt-in dedicated parallel executor for Decode release-only cancels so
        # skipped-chunk cancellations never head-of-line block start_transfer
        # RPCs on _stage3_submit_queue and arrive at Prefill in ~1 RTT.
        self._stage3_async_cancel_pool_enabled = (
            os.environ.get("VLLM_TPU_STAGE3_ASYNC_CANCEL_POOL", "")
            .strip()
            .lower()
            in ("1", "true", "yes", "on")
        )
        self._stage3_cancel_pool: Any = None
        if not self.is_producer and self._stage3_async_cancel_pool_enabled:
            logger.info(
                "Stage-3 dedicated parallel cancel pool enabled "
                "(VLLM_TPU_STAGE3_ASYNC_CANCEL_POOL=1)"
            )
        # The packs' host sync on the register worker (only with async).
        self._stage3_pack_sync_deferred = (
            self._stage3_register_async and _stage3_pack_sync_deferred(vllm_config)
        )
        # Cleanup (complete_request_blocks) and status probe RPCs on the
        # register worker (only with a register worker: packed async or the
        # owned split's); the probe in flight, if any.
        self._stage3_async_cleanup = (
            self._stage3_register_async or self._stage3_owned_register_async
        ) and _stage3_async_cleanup(vllm_config)
        self._stage3_status_probe_job: Any = None
        # Failed async cleanups since the last warning, and its time.
        self._stage3_cleanup_warn = [0, float("-inf")]
        # Staging rows per pull chunk, window W (only with async and pull
        # chunks; 0 = per request), and each chunked send's latest register
        # job (its next job registers after it).
        self._stage3_chunk_staging = (
            _stage3_chunk_staging(vllm_config) if self._stage3_register_async else 0
        )
        self._stage3_chunk_job_prev: dict[str, Any] = {}
        # pp_stage3_free_after_pack: report a send (freeing its source
        # blocks) once its packs completed instead of at its terminal.
        self._stage3_free_after_pack = _stage3_free_after_pack(vllm_config)
        if self._stage3_free_after_pack:
            # Shadow copy-out (owned_shadow_slots) stands in for packed
            # staging: a chunk copied into its slot no longer reads the
            # source blocks (`_start_stage3_shadow_chunk` marks it packed).
            shadow_staged = _owned_shadow_slots(vllm_config) > 0
            if pd_staging_rows(vllm_config) <= 0 and not shadow_staged:
                raise ValueError(
                    "pp_stage3_free_after_pack requires packed_staging_rows > 0"
                )
            if self.is_producer and not (
                (self._stage3_chunk_staging > 0 or shadow_staged)
                and self._stage3_pull_chunk_tokens > 0
            ):
                raise ValueError(
                    "pp_stage3_free_after_pack requires pp_stage3_chunk_staging "
                    "(pp_stage3_register_async and pp_stage3_pull_chunk_tokens "
                    "> 0) on the producer"
                )
            logger.info("Stage-3 free after pack on")
        self._stage3_register_pool: Any = None
        self._stage3_register_inflight: dict[str, tuple[Any, Any]] = {}
        # stage3_hold_dump_s: producer worker state dump period, last time.
        self._hold_dump_s = (
            _stage3_hold_dump_s(vllm_config) if self.is_producer else 0.0
        )
        self._hold_dump_t = 0.0
        # Request-owned split lowerings of whole pull chunks, by (tokens, tags).
        self._stage3_owned_lower_cache: dict[tuple[int, tuple[str, ...]], Any] = {}
        # Register worker lag telemetry: req_id -> submit time, and the
        # window (completions, summed wait, max wait, start) logged every
        # _STAGE3_REGISTER_LAG_LOG_S.
        self._stage3_register_submit_t: dict[str, float] = {}
        self._stage3_register_lag = [0, 0.0, 0.0, time.monotonic()]
        self._stage3_raw_manifest: Any = None
        # Packed rows a MiniMax M3 pipeline producer and its destination
        # agree on (per-layer pool tags): the full-model row, and on a stage
        # the segments of it the stage fills (`_minimax_m3_pipeline_packed_row`).
        self._stage3_packed_row: Any = None
        self._stage3_packed_layers: tuple[Any, ...] = ()
        self._stage3_packed_lowering: Any = None
        # pp_packed_draft_tag: where the last stage's bytes begin in the
        # destination row (`pipeline_draft_tag_split`); None when off.
        self._stage3_packed_draft_split: int | None = None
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
                    + (sum(c.num_pending_sends for c in self._stage3_packed_ctls()))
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
        # Per-layer pool tags: a pipeline producer's stages each register
        # their own layers (both peers must set TPU_RAIDEN_POOL_TAGS_PER_LAYER).
        per_layer_tags = _use_per_layer_pool_tags()
        if (
            per_layer_tags
            and not _engine_is_pipeline(self.vllm_config)
            and (self.is_producer)
        ):
            raise ValueError(
                "MiniMax M3 symmetric Stage-3 admission of a producer without "
                "pipeline parallelism does not use TPU_RAIDEN_POOL_TAGS_PER_LAYER"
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
        if _stage3_request_owned(self.vllm_config) and _diag_skip_draft_step_bench_only(
            self.vllm_config
        ):
            named_kv_caches = rpm.without_minimax_m3_draft(named_kv_caches)
            logger.warning(
                "DIAGNOSTIC diag_skip_draft_step_bench_only: the DSpark draft "
                "pools are left out of P->D transfer; D-only step bench only, "
                "never an e2e / gate / published run"
            )

        from vllm_torchtpu.core import draft_window as _draft_window

        # pp_draft_kv_window: the draft layers' side caches hold slots, not
        # pool blocks; they ship through packed staging rows or producer
        # request-owned shadow copy-out slots (`owned_shadow_slots > 0`).
        window = _draft_window.worker()
        if window is not None and not (
            (not per_layer_tags and pd_staging_rows(self.vllm_config) > 0)
            or (self.is_producer and _owned_shadow_slots(self.vllm_config) > 0)
        ):
            raise ValueError(
                "pp_draft_kv_window needs packed Stage-3 staging "
                "(packed_staging_rows > 0) with whole-row pool tags "
                "or owned_shadow_slots > 0 on a pipeline producer"
            )
        raw_manifest = rpm.build_minimax_m3_pool_manifest(
            named_kv_caches=named_kv_caches,
            raw_tensors=raw_tensors,
            block_size_tokens=int(self.vllm_config.cache_config.block_size),
            per_layer_tags=per_layer_tags,
            layer_partition=_pipeline_layer_partition(self.vllm_config),
            slot_layers=window.layer_names if window is not None else (),
        )
        if _stage3_request_owned(self.vllm_config):
            self._stage3_owned_pages_per_rank = _check_request_owned_pools(
                raw_manifest, self.vllm_config
            )
            self._stage3_owned_draft = _request_owned_draft_geometry(
                raw_manifest, self.vllm_config
            )
            _check_stage3_draft_packed(self.vllm_config, is_producer=self.is_producer)
        if self.is_producer and _engine_is_pipeline(self.vllm_config):
            _check_minimax_m3_pipeline_pools(raw_manifest, self.vllm_config)
        rpm.verify_storage_binding(
            manifest=raw_manifest,
            named_kv_caches=named_kv_caches,
            raw_tensors=raw_tensors,
        )
        rpm.materialize_storages(raw_manifest)

        packed_rows = pd_staging_rows(self.vllm_config)
        if packed_rows > 0:
            from vllm_torchtpu.distributed.kv_transfer.raiden.tags import (
                PACKED_STAGING_MAX_SLOTS,
                packed_slot_tag,
            )
            from vllm_torchtpu.offload.raiden_staging import (
                STAGING_LANES,
                StagingBuffer,
                StagingRows,
                kv_cache_config_leaves,
                layout_from_tensors,
                stage3_wire_dma,
            )

            # A pipeline producer may split its rows into separate staging
            # buffers (slots); a destination aliases every slot's tags.
            num_slots = _stage3_packed_staging_slots(self.vllm_config)
            whole_row_tags = _pipeline_whole_row_tags(self.vllm_config)
            if num_slots > 1 and not (per_layer_tags or whole_row_tags):
                raise ValueError(
                    "pp_packed_staging_slots > 1 requires per-layer pool tags "
                    "or a pipeline producer's whole-row tag"
                )
            total_rows = packed_rows
            slot_rows = _stage3_packed_slot_rows(self.vllm_config)
            packed_rows = slot_rows[0]
            max_req_blocks = int(self._max_request_blocks())
            if packed_rows < max_req_blocks:
                raise ValueError(
                    f"packed_staging_rows ({packed_rows}) must be "
                    f">= max_request_blocks ({max_req_blocks})"
                )
            if num_slots > 1:
                logger.info(
                    "Packed Stage-3 staging: %d slots of %s rows",
                    num_slots,
                    slot_rows,
                )
            raw_pools = [
                raw_manifest.storages[pool.storage_index] for pool in raw_manifest.pools
            ]
            # pp_draft_kv_window: the side caches (slot-indexed) among them.
            slot_pools = tuple(
                i
                for i, pool in enumerate(raw_manifest.pools)
                if window is not None and pool.layer_name in window.layer_names
            )
            num_blocks = int(
                next(
                    pool.num_blocks
                    for i, pool in enumerate(raw_manifest.pools)
                    if i not in slot_pools
                )
            )
            # The packed Stage-3 rows keep the XLA row layout whatever
            # TPU_RAIDEN_STAGING_DMA says: producer and consumer exchange
            # them as bytes and the layout fingerprint checks the
            # (rows, row_bytes // 128, 128) int8 form. The DMA layout is for
            # the offload connector's own staging only, unless both peers set
            # TPU_RAIDEN_STAGE3_WIRE_DMA (the DMA row layout on the wire).
            wire_dma = stage3_wire_dma()
            layout = layout_from_tensors(
                raw_pools,
                num_blocks,
                packed_rows,
                dma=wire_dma,
                wide=wire_dma or None,
                slot_pools=slot_pools,
                num_slot_pages=window.geom.num_pages if slot_pools else 0,
            )
            if wire_dma and not layout.dma:
                raise RuntimeError(
                    "stage3_wire_dma: the Stage-3 KV arrays have no DMA "
                    "placement (see the staging-path log line)"
                )
            # Every stage of a whole-row tag registers the largest stage row.
            min_row_bytes = pipeline_packed_row_bytes(
                self.vllm_config, layout.row_bytes
            )
            if min_row_bytes > layout.row_bytes:
                layout = dataclasses.replace(layout, min_row_bytes=min_row_bytes)
            allocated = sum(slot_rows) * layout.row_bytes
            if runner.kv_cache_config is None:
                raise RuntimeError(
                    "Packed Stage-3 staging requires runner.kv_cache_config "
                    "to verify HBM budget reservation"
                )
            leaves = kv_cache_config_leaves(runner.kv_cache_config)
            reserved = total_rows * pipeline_packed_row_bytes(
                self.vllm_config, packed_staging_hbm_reserve_from_leaves(1, leaves)
            )
            if allocated > reserved:
                raise RuntimeError(
                    "Packed Stage-3 staging rows take "
                    f"{allocated} bytes of HBM but the KV cache budget reserved "
                    f"{reserved}; the rows would be uncounted"
                )
            # Slots allocated before the KV caches
            # (`preallocate_pd_staging_slots`), when they match the layout.
            early = list(getattr(runner, "pd_staging_preallocated", None) or ())
            if early and [tuple(int(d) for d in t.shape) for t in early] != [
                (rows, *layout.staging_shape[1:]) for rows in slot_rows
            ]:
                logger.warning(
                    "Preallocated packed staging slots %s do not match the "
                    "layout %s; allocating them now",
                    [tuple(t.shape) for t in early],
                    layout.staging_shape,
                )
                early = []
            runner.pd_staging_preallocated = None
            stagings = [
                StagingBuffer(
                    raw_pools,
                    num_blocks=num_blocks,
                    rows=rows,
                    device=raw_pools[0].device,
                    dma=wire_dma,
                    wide=wire_dma or None,
                    tensor=early[slot] if early else None,
                    min_row_bytes=layout.min_row_bytes,
                    draft_window=window if slot_pools else None,
                    slot_pools=slot_pools,
                )
                for slot, rows in enumerate(slot_rows)
            ]
            if early:
                logger.info(
                    "Packed Stage-3 staging adopts %d slots allocated before "
                    "the KV caches",
                    len(early),
                )
            with torch.no_grad():
                for slot_staging in stagings:
                    slot_staging.precompile(max_pairs=PACKED_STAGE3_CHUNK_MAX)
            synchronize_tensors(
                [*(slot_staging.tensor for slot_staging in stagings), *raw_pools],
                wait=True,
            )
            staging = stagings[0]
            self._stage3_raw_manifest = raw_manifest
            layer_pools: list[tuple[str, Any]] = []
            extra_slots: list[tuple[Any, Any]] = []
            if per_layer_tags:
                # One pool (and tag) per layer on both peers: a stage's
                # packed row holds only its layers (`tags.packed_layer_tag`).
                self._minimax_m3_pipeline_packed_row(raw_manifest, staging.layout)
                layer_pools = [
                    (layer.tag, layer.src_regions)
                    for layer in self._stage3_packed_layers
                ]
                # A producer registers each slot over its own buffer; the
                # destination aliases every possible slot over its one buffer.
                extra_slots = [
                    (
                        stagings[slot].tensor if self.is_producer else None,
                        [
                            (packed_slot_tag(tag, slot), regions)
                            for tag, regions in layer_pools
                        ],
                    )
                    for slot in range(
                        1, num_slots if self.is_producer else PACKED_STAGING_MAX_SLOTS
                    )
                ]
            elif whole_row_tags and self._minimax_m3_pipeline_packed_row(
                raw_manifest, staging.layout, whole_row=True
            ):
                # pp_packed_draft_tag: a stage registers its row under its
                # tag (`rpm.TAG_MM3_PACKED_DRAFT` on the last stage); the
                # destination registers both tags over its row, each live
                # over its stages' bytes, aliasing every possible slot.
                split = self._stage3_packed_draft_split
                assert split is not None
                if self.is_producer:
                    whole_tag = self._stage3_packed_layers[0].tag
                    layer_pools = [(whole_tag, ((0, int(staging.row_bytes)),))]
                else:
                    layer_pools = [
                        (rpm.TAG_MM3_PACKED, ((0, split),)),
                        (
                            rpm.TAG_MM3_PACKED_DRAFT,
                            ((split, int(staging.row_bytes) - split),),
                        ),
                    ]
                extra_slots = [
                    (
                        stagings[slot].tensor if self.is_producer else None,
                        [
                            (packed_slot_tag(tag, slot), regions)
                            for tag, regions in layer_pools
                        ],
                    )
                    for slot in range(
                        1, num_slots if self.is_producer else PACKED_STAGING_MAX_SLOTS
                    )
                ]
            elif whole_row_tags:
                # One whole-row pool (the TP producer's tag) on both peers:
                # a stage over its own row, the destination over its full
                # row, aliasing every possible slot as above.
                extra_slots = [
                    (
                        stagings[slot].tensor if self.is_producer else None,
                        [
                            (
                                packed_slot_tag(rpm.TAG_MM3_PACKED, slot),
                                ((0, int(staging.row_bytes)),),
                            )
                        ],
                    )
                    for slot in range(
                        1, num_slots if self.is_producer else PACKED_STAGING_MAX_SLOTS
                    )
                ]
            manifest = rpm.build_packed_pool_manifest(
                tag=rpm.TAG_MM3_PACKED,
                layer_name="minimax_m3.packed_staging",
                staging_tensor=staging.tensor.view(
                    packed_rows, staging.row_bytes // STAGING_LANES, STAGING_LANES
                ),
                staging_rows=packed_rows,
                row_bytes=staging.row_bytes,
                layer_pools=layer_pools,
                extra_slots=extra_slots,
            )
            self._stage3_packed_slot_ctls = [
                PackedStage3StagingController(
                    tag=packed_slot_tag(manifest.pools[0].tag, slot),
                    staging=slot_staging,
                    rows=StagingRows(rows),
                )
                for slot, (slot_staging, rows) in enumerate(
                    zip(stagings, slot_rows, strict=True)
                )
            ]
            self._stage3_packed = self._stage3_packed_slot_ctls[0]
        else:
            manifest = raw_manifest

        storages = list(manifest.storages)
        owned_parts = _stage3_request_owned(self.vllm_config)
        if owned_parts > 1 and self._stage3_owned_draft is not None:
            # Request-owned DSpark draft: one pool per owner slab on the
            # decode (its draft storages wrapped at the target's major
            # dimension), aliased under the same tags on the producer.
            flat = not self.is_producer and _kv_rank_draft_slab_flat_pools(
                self.vllm_config
            )
            slab_bases = getattr(runner, "kv_rank_draft_slabs", None) or {}
            landing = None
            packed_landing = None
            if (
                not self.is_producer
                and _kv_rank_draft_landing(self.vllm_config)
                and _stage3_draft_packed_enabled(self.vllm_config)
            ):
                if not flat:
                    raise RuntimeError(
                        "kv_rank_draft_landing needs flat draft slab pools "
                        "(kv_rank_draft_slab_flat_pools)"
                    )
                # stage3_draft_packed: one packed landing buffer instead of
                # one per layer; the per-layer pools stay flat slab pools
                # (never pulled), the packed pool wraps the buffer.
                packed_landing = self._stage3_packed_draft_landing(
                    manifest, slab_bases
                )
            elif not self.is_producer and _kv_rank_draft_landing(self.vllm_config):
                if not flat:
                    raise RuntimeError(
                        "kv_rank_draft_landing needs flat draft slab pools "
                        "(kv_rank_draft_slab_flat_pools)"
                    )
                landing = {
                    name: torch.zeros(
                        (int(base.shape[0]), *base.shape[2:]),
                        dtype=base.dtype,
                        device=base.device,
                    )
                    for name, base in slab_bases.items()
                }
                rows = {int(buf.shape[0]) for buf in landing.values()}
                self._stage3_draft_landing = landing
                self._stage3_draft_landing_free = list(range(max(rows, default=0)))
                self._stage3_draft_landing_rows = {}
                self._stage3_draft_landing_retired = {}
                self._stage3_draft_landing_fences = {}
            draft_view_bases = {
                int(pool.storage_index): slab_bases[pool.layer_name]
                for pool in manifest.pools_of_class(rpm.TAG_MM3_DRAFT)
                if pool.layer_name in slab_bases
            }
            manifest, storages = rpm.request_owned_draft_slabs(
                manifest,
                owned_parts,
                consumer=not self.is_producer,
                slab_bases=slab_bases or None,
                flat=flat,
                landing=landing,
            )
            self._stage3_owned_slabs = owned_parts
            self._stage3_owned_slab_flat = flat
            if (
                not self.is_producer
                and not flat
                and _stage3_draft_single_tag(self.vllm_config)
            ):
                raise RuntimeError(
                    "stage3_draft_single_tag needs flat draft slab pools "
                    "(kv_rank_draft_slab_flat_pools)"
                )
            self._stage3_view_bases = {
                index: wrapped
                for index, (wrapped, storage) in enumerate(
                    zip(storages, manifest.storages, strict=True)
                )
                if wrapped is not storage
            }
            if landing is not None:
                # Native wraps the landing buffers; the layout fingerprint
                # still measures the slab bases (same page layout).
                self._stage3_view_bases.update(draft_view_bases)
            if packed_landing is not None:
                from vllm_torchtpu.distributed.kv_transfer.raiden.draft_packed import (
                    add_packed_draft_pool,
                )

                manifest = add_packed_draft_pool(
                    manifest,
                    packed_landing,
                    tag=rpm.TAG_MM3_DRAFT_PACKED,
                    dtype_tag=manifest.pools_of_class(rpm.TAG_MM3_DRAFT)[0].dtype_tag,
                )
                storages = [*storages, packed_landing]
        if _owned_shadow_slots(self.vllm_config) > 0:
            manifest, storages = self._admit_owned_shadow_slots(manifest, storages)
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
            self._stage3_packed_slot_ctls = []
            self._stage3_raw_manifest = None
            self._stage3_packed_row = None
            self._stage3_packed_lowering = None
            raise
        summary["stage3_registration"] = registration

        self._raiden_transfer_engine = engine
        self._raiden_manifest = manifest
        geometry = manifest.geometry_by_tag()
        # One entry per exact pool tag: the class tag, or one per layer under
        # per-layer tags (a pipeline producer and its destination), in
        # manifest order, as the spans register and the loads name them.
        # A page's bytes per tag: every MiniMax M3 pool's page fills its block
        # stride, except the request-owned draft slab pools, whose blocks
        # stride over every owner's page (`rpm.request_owned_draft_slabs`).
        from vllm_torchtpu.distributed.kv_transfer.raiden.tags import class_tag

        self._stage3_row_geometry = {}
        for pool in manifest.pools:
            if self._stage3_packed is not None:
                # Per-layer packed pools: a tag's page is its live bytes.
                live = int(pool.live_bytes_per_block)
                self._stage3_row_geometry.setdefault(pool.tag, (live, live))
                continue
            live = int(geometry[class_tag(pool.tag)]["live_bytes_per_block"])
            self._stage3_row_geometry.setdefault(pool.tag, (live, live))
        if getattr(self, "_stage3_target_landing", None) is not None:
            # stage3_target_packed decode: a page is a whole target row
            # (`_stage3_target_split` landing blocks), so a prefix clip skips
            # whole rows of the request-global destination bytes.
            from vllm_torchtpu.distributed.kv_transfer.raiden.owned_packed import (
                TAG_MM3_OWN_PACKED,
            )

            row = int(self._stage3_target_row[2])
            self._stage3_row_geometry[TAG_MM3_OWN_PACKED] = (row, row)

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

    def _stage3_packed_draft_landing(
        self, manifest: Any, slab_bases: Mapping[str, Any]
    ) -> Any:
        """stage3_draft_packed on a decode: allocates the packed landing
        buffer, ``[bpr, *layout.row_shape()]`` of the draft dtype (one row
        per landing row, every draft layer's page of this rank in it,
        `raiden.draft_packed`), and sets up the draft landing state over
        it. Returns the buffer (the native engine wraps it)."""
        from vllm_torchtpu.distributed.kv_transfer.raiden import pool_manifest as rpm
        from vllm_torchtpu.distributed.kv_transfer.raiden.draft_packed import (
            draft_layer_order,
            packed_draft_layout,
        )

        draft = self._stage3_owned_draft
        if draft is None:
            raise RuntimeError("stage3_draft_packed: no request-owned draft geometry")
        layers = draft_layer_order(manifest.pools_of_class(rpm.TAG_MM3_DRAFT))
        bases = []
        for _, name, _ in layers:
            base = slab_bases.get(name)
            if base is None:
                raise RuntimeError(
                    f"stage3_draft_packed: draft layer {name} has no slab base"
                )
            bases.append(base)
        if not bases:
            raise RuntimeError("stage3_draft_packed: no draft layers")
        shapes = {tuple(int(d) for d in b.shape) for b in bases}
        dtypes = {b.dtype for b in bases}
        if len(shapes) != 1 or len(dtypes) != 1:
            raise RuntimeError(
                "stage3_draft_packed: draft slab bases disagree on shape/dtype: "
                f"{sorted(shapes)} {dtypes}"
            )
        base = bases[0]
        layout = packed_draft_layout(
            tuple(int(d) for d in base.shape[2:]),
            layers=len(layers),
            pieces=int(draft.split) // int(draft.head_ranks),
        )
        rows = int(base.shape[0])
        buf = torch.zeros(
            (rows, *layout.row_shape()), dtype=base.dtype, device=base.device
        )
        # The landing lifecycle (`_stage3_land_draft_part`, sync, copy) keys
        # on the layer names; the bytes live in the packed buffer.
        self._stage3_draft_landing = {name: None for _, name, _ in layers}
        self._stage3_draft_landing_free = list(range(rows))
        self._stage3_draft_landing_rows = {}
        self._stage3_draft_landing_retired = {}
        self._stage3_draft_landing_fences = {}
        self._stage3_draft_packed_layers = layers
        self._stage3_draft_packed_buf = buf
        self._stage3_draft_packed_layout = layout
        logger.info(
            "stage3_draft_packed: packed draft landing of %d rows x %d layers "
            "(%d pieces of %d word rows per page)",
            rows,
            layout.layers,
            layout.pieces,
            layout.piece_rows,
        )
        return buf

    def _stage3_draft_packed_shadow(
        self, manifest: Any, shadow_manifest: Any, gather: Any, *, flat: bool
    ) -> tuple[Any, Any]:
        """stage3_draft_packed on a producer (the stage holding the draft):
        a packed draft shadow with the flat shadow's rows, registered under
        the packed draft tag, filled from the live draft arrays when a chunk
        is copied into its slot (`draft_packed.PackedDraftShadowGather`
        wraps the unchanged shadow gather). A stage without draft pools
        returns both unchanged."""
        from vllm_torchtpu.distributed.kv_transfer.raiden import pool_manifest as rpm
        from vllm_torchtpu.distributed.kv_transfer.raiden import draft_packed as rdp

        if not flat:
            raise ValueError("stage3_draft_packed needs owned_shadow_flat")
        layers = rdp.draft_layer_order(manifest.pools)
        draft = self._stage3_owned_draft
        if not layers or draft is None:
            return shadow_manifest, gather
        packed_lives = [storage for _, _, storage in layers]
        pieces = (
            _stage3_request_owned(self.vllm_config) // int(draft.head_ranks)
        ) * int(draft.split)
        packed = rdp.allocate_packed_draft_shadow(
            list(manifest.storages), packed_lives, rows=int(gather.rows), pieces=pieces
        )
        shadow_manifest = rdp.add_packed_draft_pool(
            shadow_manifest,
            packed,
            tag=rpm.TAG_MM3_DRAFT_PACKED,
            dtype_tag=manifest.pools_of_class(rpm.TAG_MM3_DRAFT)[0].dtype_tag,
        )
        wrapped = rdp.PackedDraftShadowGather(gather, packed, packed_lives, pieces)
        with torch.no_grad():
            wrapped.precompile()
        synchronize_tensors([packed], wait=True)
        self._stage3_draft_packed_layers = layers
        logger.info(
            "stage3_draft_packed: packed draft shadow of %d rows x %d layers "
            "(%d pieces per page)",
            int(packed.shape[0]),
            len(layers),
            pieces,
        )
        return shadow_manifest, wrapped

    def _admit_owned_shadow_slots(
        self, manifest: Any, storages: list[Any]
    ) -> tuple[Any, list[Any]]:
        """owned_shadow_slots (`raiden.owned_shadow`): a producer registers
        only its shadow slots (one array per live storage per slot, all of
        the slot rows' major dimension) under each slot's tags; a decode
        aliases every pool under every slot's tags. Returns the manifest and
        the storages to wrap."""
        from vllm_torchtpu.distributed.kv_transfer.raiden import owned_shadow

        slots = _owned_shadow_slots(self.vllm_config)
        if self._stage3_packed is not None:
            raise ValueError(
                "owned_shadow_slots does not combine with packed staging "
                "(packed_staging_rows)"
            )
        if not _stage3_request_owned(self.vllm_config):
            raise ValueError(
                "owned_shadow_slots needs a request-owned transfer "
                "(destination_kv_rank_partitions / kv_rank_partitions)"
            )
        flat = _owned_shadow_flat(self.vllm_config)
        target_packed = _stage3_target_packed_enabled(self.vllm_config)
        if not self.is_producer:
            if target_packed:
                return self._admit_stage3_target_landing(manifest, storages)
            if flat:
                # Flat slots ride the plain tags (rows name the slot).
                return manifest, storages
            return owned_shadow.alias_shadow_slots(manifest, slots), storages
        if not (
            _engine_is_pipeline(self.vllm_config)
            and self.vllm_config.speculative_config is not None
            and self._stage3_owned_register_async
        ):
            raise ValueError(
                "owned_shadow_slots on a producer needs a MiniMax M3 pipeline "
                "producer with a DSpark draft registering its owned split on "
                "the register worker (pp_stage3_register_async)"
            )
        if any(
            wrapped is not storage
            for wrapped, storage in zip(storages, manifest.storages, strict=True)
        ):
            raise ValueError("owned_shadow_slots: producer storages are views")
        rows = _owned_shadow_rows(self.vllm_config)
        chunk_tokens = int(self._stage3_pull_chunk_tokens or 0)
        page_tokens = int(self.vllm_config.cache_config.block_size)
        if chunk_tokens <= 0:
            raise ValueError(
                "owned_shadow_slots on a producer needs chunked owned pulls "
                "(stage3_owned_chunk_tokens > 0): a slot holds one chunk"
            )
        if -(-chunk_tokens // page_tokens) > rows:
            raise ValueError(
                f"owned_shadow_rows={rows} is less than one owned pull chunk's "
                f"{-(-chunk_tokens // page_tokens)} pages"
            )
        target_manifest = None
        if target_packed:
            # stage3_target_packed: the target arrays pack into bytes rows
            # (one per slot row); only the draft arrays keep shadows.
            target_manifest = manifest
            target_staging = self._stage3_target_bytes_rows(manifest, rows * slots)
            from vllm_torchtpu.distributed.kv_transfer.raiden import owned_packed

            manifest, _ = owned_packed.drop_pools(
                manifest, owned_packed.target_pool_indices(manifest)
            )
        lives = list(manifest.storages)
        if not lives:
            # A stage without draft arrays: its target rows only.
            assert target_manifest is not None
            self._stage3_shadow = owned_shadow.OwnedShadowSlots(slots, rows)
            self._stage3_shadow_gather = None
            return self._finish_stage3_target_bytes_rows(
                target_manifest, manifest, target_staging, slots, rows
            )
        from vllm_torchtpu.core import draft_window as _draft_window
        from vllm_torchtpu.distributed.kv_transfer.raiden import (
            draft_packed as rdp,
            pool_manifest as rpm,
        )
        from vllm_torchtpu.distributed.kv_transfer.raiden.tags import class_tag

        window = _draft_window.worker()
        slot_pools: tuple[int, ...] = ()
        if window is not None:
            slot_pools = tuple(
                sorted(
                    {
                        int(pool.storage_index)
                        for pool in manifest.pools
                        if pool.layer_name in window.layer_names
                    }
                    | {
                        i
                        for i, storage in enumerate(lives)
                        if window.is_draft_tensor(storage)
                    }
                )
            )
        draft_packed_only = (
            flat
            and target_packed
            and _stage3_draft_packed_enabled(self.vllm_config)
            and self._stage3_owned_draft is not None
            and bool(manifest.pools)
            and all(class_tag(p.tag) == rpm.TAG_MM3_DRAFT for p in manifest.pools)
        )
        if draft_packed_only:
            layers = rdp.draft_layer_order(manifest.pools)
            draft = self._stage3_owned_draft
            assert draft is not None
            packed_lives = [storage for _, _, storage in layers]
            pieces = (
                _stage3_request_owned(self.vllm_config) // int(draft.head_ranks)
            ) * int(draft.split)
            packed = rdp.allocate_packed_draft_shadow(
                lives, packed_lives, rows=rows * slots, pieces=pieces
            )
            empty_manifest = rpm.PoolManifest(
                binding=manifest.binding, storages=[], pools=[]
            )
            shadow_manifest = rdp.add_packed_draft_pool(
                empty_manifest,
                packed,
                tag=rpm.TAG_MM3_DRAFT_PACKED,
                dtype_tag=manifest.pools_of_class(rpm.TAG_MM3_DRAFT)[0].dtype_tag,
            )
            gather = rdp.PackedDraftOnlyShadowGather(
                lives,
                packed,
                packed_lives,
                pieces,
                slot_rows=rows,
                draft_window=window if slot_pools else None,
                slot_pools=slot_pools,
            )
            with torch.no_grad():
                gather.precompile()
            synchronize_tensors([*lives, packed], wait=True)
            self._stage3_draft_packed_layers = layers
            self._stage3_shadow = owned_shadow.OwnedShadowSlots(slots, rows)
            self._stage3_shadow_gather = gather
            logger.info(
                "stage3_draft_packed: packed-only draft shadow of %d rows x %d "
                "layers (%d pieces per page, %d bytes; skipped dead unpacked "
                "per-layer draft shadow)",
                int(packed.shape[0]),
                len(layers),
                pieces,
                int(packed.nbytes),
            )
        else:
            if flat:
                # One array per storage, slot s its rows s * rows ..
                shadows = owned_shadow.allocate_shadow_storages(
                    lives, rows=rows * slots, slots=1
                )
            else:
                shadows = owned_shadow.allocate_shadow_storages(
                    lives, rows=rows, slots=slots
                )
            shadow_manifest = owned_shadow.build_shadow_manifest(manifest, shadows)
            gather = owned_shadow.ShadowGather(
                lives,
                shadows,
                slot_rows=rows if flat else 0,
                draft_window=window if slot_pools else None,
                slot_pools=slot_pools,
            )
            with torch.no_grad():
                gather.precompile()
            synchronize_tensors(
                [*lives, *(t for arrays in shadows for t in arrays)], wait=True
            )
            if _stage3_draft_packed_enabled(self.vllm_config):
                shadow_manifest, gather = self._stage3_draft_packed_shadow(
                    manifest, shadow_manifest, gather, flat=flat
                )
            self._stage3_shadow = owned_shadow.OwnedShadowSlots(slots, rows)
            self._stage3_shadow_gather = gather
            logger.info(
                "Request-owned shadow copy-out: %d slots x %d rows over %d arrays "
                "(%d bytes)",
                slots,
                rows,
                len(lives),
                sum(int(t.nbytes) for arrays in shadows for t in arrays),
            )
        if target_manifest is not None:
            return self._finish_stage3_target_bytes_rows(
                target_manifest, shadow_manifest, target_staging, slots, rows
            )
        return shadow_manifest, list(shadow_manifest.storages)

    def _stage3_target_bytes_rows(self, manifest: Any, num_rows: int) -> Any:
        """stage3_target_packed producer: a bytes-row buffer of ``num_rows``
        rows over this stage's target arrays in row order, every stage's
        row the largest stage row (one pool geometry per tag), and this
        stage's segments of the full-model target row."""
        from vllm_torchtpu.distributed.kv_transfer.raiden import owned_packed
        from vllm_torchtpu.offload.raiden_staging import (
            StagingBuffer,
            layout_from_tensors,
        )

        order = owned_packed.ordered_target_pools(
            manifest, owned_packed.target_pool_indices(manifest)
        )
        local = owned_packed.pool_row_keys(manifest, order)
        lives = [manifest.storages[manifest.pools[i].storage_index] for i in order]
        layout = layout_from_tensors(
            lives, int(manifest.pools[order[0]].num_blocks), num_rows, dma=False
        )
        gathered = self._stage3_target_gather_stages(local, int(layout.row_bytes))
        pools = [pool for stage_pools, _ in gathered for pool in stage_pools]
        max_row = max(int(row) for _, row in gathered)
        entries, payload, row_bytes = owned_packed.target_row_entries(pools)
        staging = StagingBuffer(
            lives,
            num_blocks=int(manifest.pools[order[0]].num_blocks),
            rows=num_rows,
            device=lives[0].device,
            dma=False,
            min_row_bytes=max_row,
        )
        self._stage3_target_row = (entries, payload, row_bytes)
        self._stage3_target_segments = owned_packed.stage_segments(
            local=local,
            local_offsets=list(staging.layout.offsets),
            entries=entries,
            payload_bytes=payload,
            row_bytes=row_bytes,
        )
        with torch.no_grad():
            staging.precompile()
        synchronize_tensors([*lives, staging.tensor], wait=True)
        return staging

    def _stage3_target_gather_stages(
        self, local: list[tuple[str, str, int]], row_bytes: int
    ) -> list[Any]:
        """Every pipeline stage's (target row keys, own row bytes)."""
        import torch.distributed as torch_dist
        from vllm.distributed.parallel_state import get_pp_group

        pp_group = get_pp_group()
        gathered: list[Any] = [None] * int(pp_group.world_size)
        torch_dist.all_gather_object(
            gathered, (local, int(row_bytes)), group=pp_group.cpu_group
        )
        return gathered

    def _finish_stage3_target_bytes_rows(
        self,
        target_manifest: Any,
        manifest: Any,
        staging: Any,
        slots: int,
        rows: int,
    ) -> tuple[Any, list[Any]]:
        """Adds the producer's target bytes rows to its (draft shadow)
        manifest under `owned_packed.TAG_MM3_OWN_PACKED`."""
        from vllm_torchtpu.distributed.kv_transfer.raiden import owned_packed

        self._stage3_target_packed = staging
        self._stage3_target_fp_manifest = target_manifest
        # Storage 0 on every stage: the last stage's draft storages must not
        # move the pool (one source geometry per tag across ranks).
        out = owned_packed.prepend_bytes_pool(
            manifest,
            tensor=staging.tensor,
            rows=slots * rows,
            row_bytes=int(staging.row_bytes),
        )
        entries, payload, row_bytes = self._stage3_target_row
        logger.info(
            "Packed request-owned target: %d bytes rows of %d B over %d target "
            "arrays -> destination row %d B (%d arrays), %d segments per page",
            slots * rows,
            int(staging.row_bytes),
            len(staging.pools),
            row_bytes,
            len(entries),
            len(self._stage3_target_segments),
        )
        return out, list(out.storages)

    def _admit_stage3_target_landing(
        self, manifest: Any, storages: list[Any]
    ) -> tuple[Any, list[Any]]:
        """stage3_target_packed decode: every rank registers a landing
        bytes buffer (the full target row) under
        `owned_packed.TAG_MM3_OWN_PACKED` instead of its target pools; the
        owner unpacks a completed target part's rows into its target pages
        (`_stage3_finish_target_landing`)."""
        from vllm_torchtpu.distributed.kv_transfer.raiden import owned_packed
        from vllm_torchtpu.offload.raiden_staging import StagingBuffer

        target = owned_packed.target_pool_indices(manifest)
        order = owned_packed.ordered_target_pools(manifest, target)
        keys = owned_packed.pool_row_keys(manifest, order)
        entries, payload, row_bytes = owned_packed.target_row_entries(keys)
        for i in order:
            index = manifest.pools[i].storage_index
            if storages[index] is not manifest.storages[index]:
                raise ValueError(
                    "stage3_target_packed: decode target storages are views"
                )
        budget = _stage3_target_landing_rows(self.vllm_config)
        lives = [manifest.storages[manifest.pools[i].storage_index] for i in order]
        num_blocks = int(manifest.pools[order[0]].num_blocks)
        # Native wraps every storage in one block-id space: the landing has
        # the KV's blocks, `split` consecutive blocks per landing page.
        split = owned_packed.landing_split(int(row_bytes), num_blocks, budget)
        block_bytes = int(row_bytes) // split
        rows = num_blocks // split
        landing = torch.zeros(
            (num_blocks, block_bytes // 128, 128),
            dtype=torch.int8,
            device=lives[0].device,
        )
        staging = StagingBuffer(
            lives,
            num_blocks=num_blocks,
            rows=rows,
            device=lives[0].device,
            dma=False,
            tensor=landing,
            row_split=split,
            staging_blocks=num_blocks,
        )
        if int(staging.row_bytes) != int(row_bytes) or [
            int(e.offset_bytes) for e in entries
        ] != [int(o) for o in staging.layout.offsets]:
            raise RuntimeError(
                "stage3_target_packed: the landing layout does not follow the "
                "full target row"
            )
        with torch.no_grad():
            # Unpack only: the producer's DMA is the landing's one writer, and
            # a pack through the row view left the landing buffer at the
            # view's major dimension (`rows`), which the engine rejects.
            staging.precompile(pack=False)
        synchronize_tensors([*lives, landing], wait=True)
        self._stage3_target_fp_manifest = manifest
        self._stage3_target_row = (entries, payload, row_bytes)
        self._stage3_target_unpack = staging
        self._stage3_target_landing = owned_packed.TargetLanding(rows)
        self._stage3_target_split = split
        drop_indices = list(target)
        if getattr(self, "_stage3_draft_packed_buf", None) is not None:
            # stage3_draft_packed: all draft layers transfer under
            # TAG_MM3_DRAFT_PACKED (packed_landing). Per-layer draft pools are
            # never pulled; dropping them here avoids wrapping reshaped draft
            # slab views (rejected by newer tpu_sync KVCacheManager) and frees
            # ~6 GiB/shard of dead host staging while preserving the full
            # layout fingerprint in _stage3_target_fp_manifest.
            from vllm_torchtpu.distributed.kv_transfer.raiden import (
                pool_manifest as rpm,
            )
            from vllm_torchtpu.distributed.kv_transfer.raiden.tags import (
                class_tag,
            )

            drop_indices.extend(
                i
                for i, pool in enumerate(manifest.pools)
                if class_tag(pool.tag) == rpm.TAG_MM3_DRAFT
            )
        kept_manifest, kept = owned_packed.drop_pools(manifest, drop_indices)
        out = owned_packed.append_bytes_pool(
            kept_manifest, tensor=landing, rows=num_blocks, row_bytes=block_bytes
        )
        logger.info(
            "Packed request-owned target landing: %d rows of %d B over %d "
            "target arrays, %d blocks of %d B (%d per row, %d bytes)",
            rows,
            row_bytes,
            len(lives),
            num_blocks,
            block_bytes,
            split,
            int(landing.nbytes),
        )
        return out, [*(storages[i] for i in kept), landing]

    def _stage3_slot_transfer_tags(self, req_meta: Any) -> list[str]:
        """The exact pool tags a load pulls: every tag of the producer's
        packed staging slot (`SendMeta.packed_slot`; slot 0 for every
        engine without packed slots), in manifest order."""
        from vllm_torchtpu.distributed.kv_transfer.raiden.tags import (
            packed_tag_slot,
            shadow_tag_slot,
        )

        slot = int(getattr(req_meta, "packed_slot", 0) or 0)
        # Request-owned shadow copy-out: the producer's shadow slot of this
        # load (slot 0 without owned_shadow_slots, whose tags are the plain
        # ones).
        shadow = int(getattr(req_meta, "shadow_slot", 0) or 0)
        tags = [
            t
            for t in self._stage3_row_geometry
            if packed_tag_slot(t) == slot and shadow_tag_slot(t)[1] == shadow
        ]
        if not tags:
            raise ValueError(
                f"no registered pool tags for packed slot {slot} "
                f"(shadow slot {shadow})"
            )
        return tags

    def _minimax_m3_pipeline_packed_row(
        self, raw_manifest: Any, layout: Any, *, whole_row: bool = False
    ) -> bool:
        """Packed staging between a MiniMax M3 pipeline producer and its
        destination (per-layer pool tags on both): each stage packs its own
        layers' pages; the destination's row holds every layer. Both place
        pages by the full-model row (`rpm.minimax_m3_packed_row`): the
        destination from its own pools, which must match its staging layout,
        a stage from every stage's pools gathered over the pipeline group.
        Both register one pool per layer (`packed_layer_plans`); a stage
        ships each layer's pages (and its head-major draft pages by head)
        into that layer's live bytes of the destination row
        (`lower_packed_pipeline_spans`).

        ``whole_row`` (`_pipeline_whole_row_tags`): both register one pool
        over the whole row instead, and a stage ships its pages' contiguous
        runs (`PipelinePackedRowPlan.segments`, plus its draft pages by head)
        straight to their offsets in the destination row.

        Returns whether pp_packed_draft_tag splits the whole row into two
        tags (`_pipeline_packed_draft_tag`, ``_stage3_packed_draft_split``)."""
        from vllm_torchtpu.distributed.kv_transfer.raiden import pool_manifest as rpm
        from vllm_torchtpu.distributed.kv_transfer.raiden.packed_staging import (
            PackedLayerPlan,
            packed_layer_plans,
            pipeline_draft_tag_layer_plan,
            pipeline_draft_tag_split,
            pipeline_packed_row_plan,
        )
        from vllm_torchtpu.distributed.kv_transfer.raiden.tags import class_tag

        local = [
            (class_tag(pool.tag), str(pool.layer_name), int(page))
            for pool, page in zip(raw_manifest.pools, layout.page_bytes, strict=True)
        ]
        pipeline = self.is_producer and _engine_is_pipeline(self.vllm_config)
        pools = list(local)
        if pipeline:
            import torch.distributed as torch_dist
            from vllm.distributed.parallel_state import get_pp_group

            pp_group = get_pp_group()
            gathered: list[Any] = [None] * int(pp_group.world_size)
            torch_dist.all_gather_object(gathered, local, group=pp_group.cpu_group)
            pools = [pool for stage in gathered for pool in stage]
        partition = _pipeline_layer_partition(self.vllm_config) if whole_row else None
        if pipeline and partition is not None:
            _check_pipeline_layer_partition(gathered, partition)
        plan = pipeline_packed_row_plan(
            local=local,
            local_offsets=list(layout.offsets),
            pools=pools,
            layer_partition=partition,
        )
        entries, payload_bytes, row_bytes = (
            plan.entries,
            plan.payload_bytes,
            plan.row_bytes,
        )
        draft_tag = whole_row and _pipeline_packed_draft_tag(self.vllm_config)
        self._stage3_packed_draft_split = None
        if draft_tag:
            self._stage3_packed_draft_split = pipeline_draft_tag_split(
                entries, partition
            )
        if draft_tag and pipeline:
            last_stage = int(pp_group.rank_in_group) == len(gathered) - 1
            self._stage3_packed_layers = (
                pipeline_draft_tag_layer_plan(
                    plan,
                    split=self._stage3_packed_draft_split,
                    last_stage=last_stage,
                    src_row_bytes=int(layout.row_bytes),
                ),
            )
        elif whole_row:
            self._stage3_packed_layers = (
                PackedLayerPlan(
                    tag=rpm.TAG_MM3_PACKED,
                    src_regions=((0, int(layout.row_bytes)),),
                    segments=plan.segments,
                    draft_pages=plan.draft_pages,
                    dst_live_bytes=row_bytes,
                ),
            )
        else:
            self._stage3_packed_layers = packed_layer_plans(
                local=local, local_offsets=list(layout.offsets), entries=entries
            )
        if not pipeline:
            if not plan.identity or row_bytes != int(layout.row_bytes):
                raise RuntimeError(
                    "MiniMax M3 packed staging row does not follow the manifest "
                    "order a pipeline producer places pages by"
                )
            self._stage3_packed_row = (entries, payload_bytes, row_bytes)
            return draft_tag
        layers = self._stage3_packed_layers
        dst_dcp = _raiden_dst_dcp_size(self.vllm_config)
        head_ranks = (
            _minimax_m3_draft_head_ranks(self.vllm_config, dst_dcp)
            if any(layer.draft_pages for layer in layers)
            else 1
        )
        self._stage3_packed_row = (entries, payload_bytes, row_bytes)
        self._stage3_packed_lowering = {
            "dst_dcp_size": dst_dcp,
            "layers": layers,
            "draft_heads": dst_dcp // head_ranks,
            "draft_head_ranks": head_ranks,
        }
        logger.info(
            "MiniMax M3 pipeline packed staging: stage row %d B -> destination "
            "row %d B (%d pools), %d layer tags (%s..%s), %d segments and %d "
            "draft pages per page",
            int(layout.row_bytes),
            row_bytes,
            len(entries),
            len(layers),
            layers[0].tag,
            layers[-1].tag,
            sum(len(layer.segments) for layer in layers),
            sum(len(layer.draft_pages) for layer in layers),
        )
        return draft_tag

    def _raiden_minimax_admission_topology(self) -> str:
        """Validate symmetric TP/DCP Stage-3 topology for MiniMax M3."""
        parallel_config = self.vllm_config.parallel_config
        pcp_size = int(parallel_config.prefill_context_parallel_size or 1)
        pp_size = _pipeline_parallel_size(self.vllm_config)
        tp_size = int(self.tp_size)
        dp_size = int(parallel_config.data_parallel_size or 1)
        dcp_size = int(parallel_config.decode_context_parallel_size or 1)
        if pcp_size != 1:
            raise ValueError(
                f"Raiden MiniMax M3 admission requires PCP=1; got pcp={pcp_size}"
            )
        owned = _stage3_request_owned(self.vllm_config)
        if owned:
            if pp_size != 1:
                if not self.is_producer:
                    raise ValueError(
                        "Raiden MiniMax M3 request-owned consumer requires "
                        f"PP=1; got pp={pp_size}"
                    )
                return self._raiden_minimax_request_owned_pipeline_topology(
                    owned, pp_size, tp_size, dp_size, dcp_size
                )
            return self._raiden_minimax_request_owned_topology(
                owned, tp_size, dp_size, dcp_size
            )
        if pp_size != 1:
            if not self.is_producer:
                raise ValueError(
                    f"Raiden MiniMax M3 consumer requires PP=1; got pp={pp_size}"
                )
            return self._raiden_minimax_pipeline_topology(pp_size, tp_size, dcp_size)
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

    def _raiden_minimax_request_owned_topology(
        self, parts: int, tp_size: int, dp_size: int, dcp_size: int
    ) -> str:
        """Validate a request-owned MiniMax M3 transfer (default off).

        The decode runs TP ``parts`` at DCP 1 with ``kv_rank_partitions =
        parts`` (decode_dp_attention): each rank holds whole requests, every
        KV head of each page. The producer runs TP = DCP > 1 with whole-page
        interleave, so its rank ``r`` holds every KV head of the request's
        pages ``c % dcp == r``, the page layout of a decode rank; it ships
        them to the request's owner (`lower_request_owned_spans`, owner at
        destination unit ordinal 0, `_stage3_owned_dst_units`); a DSpark
        draft ships to absolute head units (`_request_owned_draft_geometry`).
        Packed staging is not supported (every decode rank would
        unpack the same rows): set packed_staging_rows=0 on both peers."""
        page_tokens = int(self.vllm_config.cache_config.block_size)
        if pd_staging_rows(self.vllm_config) > 0:
            raise ValueError(
                "Raiden MiniMax M3 request-owned transfer (kv_rank_partitions) "
                "does not support packed staging; set packed_staging_rows=0 "
                "(PACKED_STAGING=0) on both peers"
            )
        if self.is_producer:
            dst_shards = _raiden_dst_shards()
            dst_dcp_size = _raiden_dst_dcp_size(self.vllm_config)
            interleave = int(
                self.vllm_config.parallel_config.cp_kv_cache_interleave_size or 0
            )
            if (
                dst_shards != parts
                or dst_dcp_size != 1
                or dcp_size <= 1
                or tp_size != dcp_size
                or interleave != page_tokens
            ):
                raise ValueError(
                    "Raiden MiniMax M3 producer for a request-owned destination "
                    f"(destination_kv_rank_partitions={parts}) requires "
                    f"TPU_RAIDEN_DST_SHARDS={parts}, "
                    "destination_decode_context_parallel_size=1, "
                    "tensor_parallel_size == decode_context_parallel_size > 1 "
                    f"and cp_kv_cache_interleave_size={page_tokens}; got "
                    f"dst_shards={dst_shards}, dst_dcp={dst_dcp_size}, "
                    f"tp={tp_size}, dcp={dcp_size}, interleave={interleave}"
                )
            return f"tp{tp_size}dp{dp_size}dcp{dcp_size}_prefill_kvrp{parts}"
        if dcp_size != 1 or tp_size != parts:
            raise ValueError(
                f"Raiden MiniMax M3 request-owned consumer (kv_rank_partitions="
                f"{parts}) requires decode_context_parallel_size=1 and "
                f"tensor_parallel_size={parts}; got dcp={dcp_size}, tp={tp_size}"
            )
        return f"tp{tp_size}dp{dp_size}dcp1_decode_kvrp{parts}"

    def _raiden_minimax_request_owned_pipeline_topology(
        self, parts: int, pp_size: int, tp_size: int, dp_size: int, dcp_size: int
    ) -> str:
        """Validate a MiniMax M3 pipeline producer (PP x TP 1, DCP 1) for a
        request-owned destination (default off).

        Each stage holds every token and every KV head of its layers, the
        page layout of a decode rank (`kv_rank_partitions = parts`, TP
        ``parts``, DCP 1), so it ships each page whole to the request's
        owner (`lower_request_owned_spans` at DCP 1, owner at destination
        unit ordinal 0); its layer slice is expressed by per-layer pool tags
        (TPU_RAIDEN_POOL_TAGS_PER_LAYER=1 on both peers). The last stage's
        head-major DSpark draft ships to absolute head units
        (`lower_request_owned_head_major_draft_spans`). Packed staging is
        not supported: set packed_staging_rows=0 on both peers."""
        page_tokens = int(self.vllm_config.cache_config.block_size)
        if pd_staging_rows(self.vllm_config) > 0:
            raise ValueError(
                "Raiden MiniMax M3 request-owned transfer (kv_rank_partitions) "
                "does not support packed staging; set packed_staging_rows=0 "
                "(PACKED_STAGING=0) on both peers"
            )
        if tp_size != 1 or dcp_size != 1 or dp_size != 1 or pp_size not in (2, 4, 8):
            raise ValueError(
                "Raiden MiniMax M3 pipeline producer for a request-owned "
                "destination requires tensor_parallel_size=1, "
                "decode_context_parallel_size=1, data_parallel_size=1 and "
                f"pipeline_parallel_size in (2, 4, 8); got tp={tp_size}, "
                f"dcp={dcp_size}, dp={dp_size}, pp={pp_size}"
            )
        if not _use_per_layer_pool_tags():
            raise ValueError(
                "A MiniMax M3 pipeline producer for a request-owned destination "
                "pairs pools by layer: set TPU_RAIDEN_POOL_TAGS_PER_LAYER=1 on "
                "both peers"
            )
        dst_shards = _raiden_dst_shards()
        dst_dcp_size = _raiden_dst_dcp_size(self.vllm_config)
        if dst_shards != parts or dst_dcp_size != 1:
            raise ValueError(
                "Raiden MiniMax M3 pipeline producer for a request-owned "
                f"destination (destination_kv_rank_partitions={parts}) requires "
                f"TPU_RAIDEN_DST_SHARDS={parts} and "
                "destination_decode_context_parallel_size=1; got "
                f"dst_shards={dst_shards}, dst_dcp={dst_dcp_size} "
                f"(page_tokens={page_tokens})"
            )
        return f"pp{pp_size}_prefill_kvrp{parts}"

    def _raiden_minimax_pipeline_topology(
        self, pp_size: int, tp_size: int, dcp_size: int
    ) -> str:
        """Validate a MiniMax M3 pipeline producer (PP x TP 1, DCP 1): each
        stage holds every token of its layers, all KV heads in one row (the
        row layout of a DCP rank spanning every head), so a 128-token page
        ships whole to the destination DCP rank owning it (page ``b`` to rank
        ``b % dst_dcp``) through per-layer pool tags."""
        dp_size = int(self.vllm_config.parallel_config.data_parallel_size or 1)
        page_tokens = int(self.vllm_config.cache_config.block_size)
        dst_shards = _raiden_dst_shards()
        dst_dcp_size = _raiden_dst_dcp_size(self.vllm_config)
        if tp_size != 1 or dcp_size != 1 or dp_size != 1 or pp_size not in (2, 4, 8):
            raise ValueError(
                "Raiden MiniMax M3 pipeline producer requires "
                "tensor_parallel_size=1, decode_context_parallel_size=1, "
                "data_parallel_size=1 and pipeline_parallel_size in (2, 4, 8); "
                f"got tp={tp_size}, dcp={dcp_size}, dp={dp_size}, pp={pp_size}"
            )
        if not (
            _use_per_layer_pool_tags() or _pipeline_whole_row_tags(self.vllm_config)
        ):
            raise ValueError(
                "A MiniMax M3 pipeline producer pairs pools by layer "
                "(TPU_RAIDEN_POOL_TAGS_PER_LAYER=1 on both peers) or by its "
                "packed row (packed staging rows on both, and "
                f"{PIPELINE_SOURCE_WHOLE_ROW_KEY!r} on the destination)"
            )
        if dst_shards != dst_dcp_size or (
            dst_dcp_size > 1
            and _raiden_dst_interleave_tokens(self.vllm_config) != page_tokens
        ):
            raise ValueError(
                "A MiniMax M3 pipeline producer sends whole 128-token pages to a "
                "DCP destination whose DCP group is its whole TP group, one "
                "page per rank in turn: set TPU_RAIDEN_DST_SHARDS = "
                "destination_decode_context_parallel_size and "
                f"destination_cp_kv_cache_interleave_size={page_tokens}; got "
                f"dst_shards={dst_shards}, dst_dcp_size={dst_dcp_size}, "
                f"interleave={_raiden_dst_interleave_tokens(self.vllm_config)}"
            )
        return f"pp{pp_size}_prefill"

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
                measured_minimax_m3_layout_fingerprint,
                measured_packed_staging_layout_fingerprint,
            )
            from vllm_torchtpu.distributed.kv_transfer.raiden.pool_manifest import (
                PoolManifest,
            )

            page_tokens = int(self.vllm_config.cache_config.block_size)
            parallel_config = self.vllm_config.parallel_config
            dcp_size = int(parallel_config.decode_context_parallel_size or 1)
            interleave_size = int(parallel_config.cp_kv_cache_interleave_size or 0)
            if self._stage3_packed is not None:
                assert self._stage3_raw_manifest is not None
                raw_fp, raw_payload = measured_minimax_m3_layout_fingerprint(
                    self._stage3_raw_manifest,
                    page_tokens=page_tokens,
                    tp_size=int(self.tp_size),
                    dcp_size=dcp_size,
                    interleave_size=interleave_size,
                    layer_subset=self._stage3_packed_row is not None,
                )
                # Per-layer packed pools alias one storage; the fingerprint
                # measures it once.
                packed_view = PoolManifest(
                    binding=manifest.binding,
                    storages=[manifest.storages[0]],
                    pools=[manifest.pools[0]],
                )
                fingerprint, payload = measured_packed_staging_layout_fingerprint(
                    schema=MINIMAX_M3_PACKED_LAYOUT_FINGERPRINT_SCHEMA,
                    tag=self._stage3_packed.tag,
                    raw_manifest=self._stage3_raw_manifest,
                    packed_manifest=packed_view,
                    staging_layout=self._stage3_packed.staging.layout,
                    staging_tensor=self._stage3_packed.staging.tensor,
                    raw_fingerprint=raw_fp,
                    raw_payload=raw_payload,
                    page_tokens=page_tokens,
                    tp_size=int(self.tp_size),
                    dcp_size=dcp_size,
                    interleave_size=interleave_size,
                )
                if self._stage3_packed_row is not None:
                    from vllm_torchtpu.distributed.kv_transfer.raiden.layout_fingerprint import (  # noqa: E501
                        pipeline_packed_layout_fingerprint,
                    )

                    entries, payload_bytes, row_bytes = self._stage3_packed_row
                    fingerprint, payload = pipeline_packed_layout_fingerprint(
                        local_payload=payload,
                        raw_subset_fingerprint=raw_fp,
                        row_entries=entries,
                        payload_bytes=payload_bytes,
                        row_bytes=row_bytes,
                        page_tokens=page_tokens,
                        draft_tag_split=self._stage3_packed_draft_split,
                    )
            else:
                fingerprint, payload = measured_minimax_m3_layout_fingerprint(
                    # stage3_target_packed: the manifest before its target
                    # pools became bytes rows (the row folds in below).
                    getattr(self, "_stage3_target_fp_manifest", None)
                    or manifest,
                    page_tokens=page_tokens,
                    tp_size=int(self.tp_size),
                    dcp_size=dcp_size,
                    interleave_size=interleave_size,
                    # A DCP producer and a request-owned (kv_rank_partitions)
                    # decode pair by page layout, not TP / DCP.
                    request_owned=bool(_stage3_request_owned(self.vllm_config)),
                    draft_page_token_heads=(
                        self._stage3_owned_draft.page_token_heads
                        if self._stage3_owned_draft is not None
                        else 0
                    ),
                    # Per-layer tags pair a pipeline producer's stages with
                    # a destination holding every layer (both peers set it).
                    layer_subset=_use_per_layer_pool_tags(),
                    view_bases=getattr(self, "_stage3_view_bases", None),
                    # stage3_draft_packed pairs only with itself.
                    draft_packed=_stage3_draft_packed_enabled(self.vllm_config),
                )
                if getattr(self, "_stage3_target_row", None) is not None:
                    from vllm_torchtpu.distributed.kv_transfer.raiden.owned_packed import (  # noqa: E501
                        target_packed_fingerprint,
                    )

                    entries, _, row_bytes = self._stage3_target_row
                    fingerprint, payload = target_packed_fingerprint(
                        fingerprint, entries=entries, row_bytes=row_bytes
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
            if not (
                _use_per_layer_pool_tags() or _pipeline_whole_row_tags(self.vllm_config)
            ):
                raise ValueError(
                    "A pipeline-parallel producer pairs pools by layer; set "
                    "TPU_RAIDEN_POOL_TAGS_PER_LAYER=1 on both peers (or use "
                    "packed staging for a MiniMax M3 whole-row tag)"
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
                synchronize_tensors(self._flattened_kv_cache_tensors(), wait=True)
            if self._raiden_stage3_enabled():
                if _use_raiden_dsv4_admission():
                    self._register_stage3_request_blocks_dsv4(metadata)
                elif (
                    _use_raiden_glm_admission()
                    or _use_raiden_minimax_admission()
                    or _uses_tp_stage3_source(self.vllm_config)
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
        if self._stage3_register_inflight and metadata.reqs_to_release:
            self._complete_stage3_async_registrations(
                wait_for=metadata.reqs_to_release.keys()
            )
        for req_id, uuid in metadata.reqs_to_release.items():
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
        from vllm_torchtpu.distributed.kv_transfer.raiden import pool_manifest as rpm
        from vllm_torchtpu.distributed.kv_transfer.raiden.byte_spans import (
            lower_glm_dcp_identity_spans,
            lower_glm_dcp_row_spans,
            lower_glm_row_spans,
            lower_request_owned_draft_spans,
            lower_request_owned_head_major_draft_spans,
            lower_request_owned_packed_draft_spans,
            lower_request_owned_spans,
            lower_head_major_dcp_spans,
            lower_symmetric_identity_spans,
        )
        from vllm_torchtpu.distributed.kv_transfer.raiden.tags import split_layer_tag

        facade, _ = self._require_stage3_controller()
        if self._raiden_work_unit is None:
            raise RuntimeError("Stage-3 producer work unit is not registered")
        parallelism = self._raiden_transfer_parallelism()
        transfer_rank = self._local_raiden_transfer_rank()
        self._maybe_delay_stage3_registration_for_test(metadata)
        if self._stage3_shadow is not None:
            # A new step: every shadow chunk queued in an earlier step has
            # its pages written (this step's device work queues behind them).
            self._drain_stage3_shadow_pending(after_forward=True)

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
        # Chunk staging releases its own sends below. A pipeline producer
        # releases here only under prefill_async (its source tree did not).
        if (
            metadata.reqs_to_release
            and not (
                self._stage3_packed is not None
                and getattr(self, "_stage3_chunk_staging", 0) > 0
            )
            and (
                not _engine_is_pipeline(self.vllm_config)
                or prefill_async.register_ahead(self.vllm_config)
            )
        ):
            self._release_stage3_row_span_sends(metadata.reqs_to_release, facade)
        if self._stage3_packed is not None:
            if metadata.reqs_to_release and (
                getattr(self, "_stage3_chunk_staging", 0) > 0
            ):
                self._release_stage3_chunk_staged(facade, metadata.reqs_to_release)
            if self._defers_ahead_packed_sends():
                ahead = {
                    req_id: req_meta
                    for req_id, req_meta in metadata.reqs_to_send.items()
                    if getattr(req_meta, "registered_ahead", False) is True
                }
                if ahead:
                    self._stage3_ahead_deferred.update(ahead)
                    metadata = dataclasses.replace(metadata)
                    metadata.reqs_to_send = {
                        req_id: req_meta
                        for req_id, req_meta in metadata.reqs_to_send.items()
                        if req_id not in ahead
                    }
            self._enqueue_and_drain_stage3_packed_sends(
                metadata=metadata,
                page_tokens=page_tokens,
                src_dcp_size=max(1, src_dcp_size),
            )
            return
        from vllm_torchtpu.distributed.kv_transfer.raiden import tags as rtags

        # Request-owned decode with a DSpark draft: two registrations per
        # request (the decode's `_stage3_owned_split`). Every stage splits,
        # with or without draft pages of its own.
        owned_split = (
            _use_raiden_minimax_admission()
            and bool(_stage3_request_owned(self.vllm_config))
            and self.vllm_config.speculative_config is not None
        )
        # Chunked owned split (pp_stage3_pull_chunk_tokens): each chunk of a
        # long request registers as its own two parts, so the consumer pulls
        # chunks, each under its own receive timeout, several at a time.
        # A chunk is whole scheduler blocks (page_tokens x this rank's DCP
        # lowering size): chunk k is a request of its own tokens over its own
        # blocks, as the consumer slices its destination blocks per chunk.
        owned_chunk_tokens = self._stage3_pull_chunk_tokens if owned_split else 0
        owned_block_tokens = page_tokens * (1 if pipeline else max(1, src_dcp_size))
        if owned_chunk_tokens % owned_block_tokens:
            raise ValueError(
                f"pp_stage3_pull_chunk_tokens={owned_chunk_tokens} is not a "
                f"multiple of the scheduler block's {owned_block_tokens} tokens"
            )
        for req_id, req_meta in metadata.reqs_to_send.items():
            uuid = int(req_meta.uuid)
            owned_chunks: list[tuple[str, int, int, tuple[int, ...]]] | None = None
            owned_chunk_spans: list[list[Any]] = []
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
            if _use_raiden_minimax_admission() and _stage3_request_owned(
                self.vllm_config
            ):
                if self._stage3_shadow is not None:
                    # Shadow copy-out: lowered under the plain (slot 0) tags,
                    # re-tagged to each chunk's slot at registration.
                    transfer_tags = [
                        t for t in transfer_tags if rtags.shadow_tag_slot(t)[1] == 0
                    ]
                if _stage3_draft_single_tag(self.vllm_config):
                    transfer_tags = _stage3_single_draft_tags(transfer_tags)
                # Request-owned decode (destination_kv_rank_partitions): this
                # rank's pages c = j * dcp + rank go whole to the request's
                # owner, the decode's destination unit ordinal 0, at page c
                # of its request-global byte space (the owner's local page
                # ids, `_submit_stage3_loads`). The DSpark draft is not
                # request-owned: its chunks go to absolute head units, the
                # decode's unit ordinals 1 + rank (`_stage3_owned_dst_units`).
                # A pipeline stage owns every page of its layers (DCP 1,
                # rank 0; per-layer tags carry the layer slice) and its
                # draft is head-major (`_check_minimax_m3_pipeline_pools`).
                from vllm_torchtpu.distributed.kv_transfer.raiden.owned_packed import (  # noqa: E501
                    TAG_MM3_OWN_PACKED,
                    lower_owned_packed_target_spans,
                )

                def _lower_owned_uncached(
                    n_tok: int, ids: Sequence[int], tags: Sequence[str]
                ) -> list[Any]:
                    draft = self._stage3_owned_draft
                    spans: list[Any] = []
                    for tag in tags:
                        if tag == TAG_MM3_OWN_PACKED:
                            # stage3_target_packed: one span per segment
                            # of this stage's bytes row, per page.
                            spans.append(
                                lower_owned_packed_target_spans(
                                    num_tokens=n_tok,
                                    page_tokens=page_tokens,
                                    block_ids=list(ids),
                                    segments=self._stage3_target_segments,
                                    dst_row_bytes=int(self._stage3_target_row[2]),
                                )
                            )
                            continue
                        if not rtags.is_draft_tag(tag):
                            spans.append(
                                lower_request_owned_spans(
                                    tag=tag,
                                    num_tokens=n_tok,
                                    page_tokens=page_tokens,
                                    dcp_size=1 if pipeline else src_dcp_size,
                                    transfer_rank=lowering_rank
                                    if pipeline
                                    else transfer_rank,
                                    owner_unit=0,
                                    live_bytes_per_block=tag_geometry[tag][0],
                                    block_ids=list(ids),
                                )
                            )
                            continue
                        if draft is None:
                            raise RuntimeError(
                                "request-owned draft tag without draft geometry"
                            )
                        if _stage3_draft_packed_enabled(self.vllm_config):
                            # stage3_draft_packed: the packed draft tag
                            # carries every draft layer's head-major page
                            # (one packed shadow row); the per-layer draft
                            # tags register no spans.
                            if split_layer_tag(tag)[0] != rpm.TAG_MM3_DRAFT_PACKED:
                                continue
                            if not pipeline:
                                raise RuntimeError(
                                    "stage3_draft_packed needs a pipeline stage"
                                )
                            spans.append(
                                lower_request_owned_packed_draft_spans(
                                    tag=tag,
                                    num_tokens=n_tok,
                                    page_tokens=page_tokens,
                                    num_heads=_stage3_request_owned(self.vllm_config)
                                    // draft.head_ranks,
                                    head_ranks=draft.head_ranks,
                                    split=draft.split,
                                    layers=len(self._stage3_draft_packed_layers),
                                    live_bytes_per_block=tag_geometry[tag][0],
                                    block_ids=list(ids),
                                    # Ordinal = rank: the decode pulls owner
                                    # 0's rotation, the identity
                                    # (`_stage3_owned_transfers`).
                                    unit_base=0,
                                )
                            )
                            continue
                        if pipeline:
                            spans.append(
                                lower_request_owned_head_major_draft_spans(
                                    tag=tag,
                                    num_tokens=n_tok,
                                    page_tokens=page_tokens,
                                    num_heads=_stage3_request_owned(self.vllm_config)
                                    // draft.head_ranks,
                                    head_ranks=draft.head_ranks,
                                    split=draft.split,
                                    live_bytes_per_block=tag_geometry[tag][0],
                                    block_ids=list(ids),
                                    unit_base=1,
                                )
                            )
                            spans[-1] = _rotate_owned_draft_units(
                                spans[-1], _stage3_request_owned(self.vllm_config)
                            )
                            continue
                        spans.append(
                            lower_request_owned_draft_spans(
                                tag=tag,
                                num_tokens=n_tok,
                                page_tokens=page_tokens,
                                src_dcp_size=src_dcp_size,
                                transfer_rank=transfer_rank,
                                head_ranks=draft.head_ranks,
                                split=draft.split,
                                live_bytes_per_block=tag_geometry[tag][0],
                                block_ids=list(ids),
                                unit_base=1,
                            )
                        )
                        spans[-1] = _rotate_owned_draft_units(
                            spans[-1], _stage3_request_owned(self.vllm_config)
                        )
                    return spans

                cache = self.__dict__.setdefault("_stage3_owned_lower_cache", {})

                def _lower_owned_partial(
                    n_tok: int, ids: Sequence[int], tags: Sequence[str]
                ) -> list[Any]:
                    # A short chunk (a request's last, or a whole request
                    # under one chunk) of a pipeline stage: its head-major
                    # draft spans are a whole chunk's first pages (block-major,
                    # page bytes independent of the token count), so they
                    # come from the whole chunk's lowering; the cheap target
                    # tags lower as they are.
                    pages = len(ids)
                    draft_tags = tuple(
                        t for t in tags if split_layer_tag(t)[0] == rpm.TAG_MM3_DRAFT
                    )
                    full: dict[str, Any] = {}
                    if draft_tags:
                        chunk_pages = owned_chunk_tokens // page_tokens
                        if pages > chunk_pages or pages != -(-n_tok // page_tokens):
                            return _lower_owned_uncached(n_tok, ids, tags)
                        key = (owned_chunk_tokens, draft_tags)
                        cached = cache.get(key)
                        if cached is None:
                            cached = cache[key] = (
                                chunk_pages,
                                _lower_owned_uncached(
                                    owned_chunk_tokens, range(chunk_pages), draft_tags
                                ),
                            )
                        for reg in cached[1]:
                            per_page = len(reg.spans) // chunk_pages
                            spans = reg.spans[: pages * per_page]
                            full[reg.tag] = dataclasses.replace(
                                reg,
                                block_ids=tuple(int(b) for b in ids),
                                spans=spans,
                                declared_bytes=sum(sp.size_bytes for sp in spans),
                            )
                    out = []
                    for tag in tags:
                        if tag in full:
                            out.append(full[tag])
                        else:
                            out.extend(_lower_owned_uncached(n_tok, ids, [tag]))
                    return out

                def _lower_owned(
                    n_tok: int, ids: Sequence[int], tags: Sequence[str]
                ) -> list[Any]:
                    # A whole pull chunk's spans depend on its token count
                    # and tags only (ordinals into its own block ids, offsets
                    # in its own byte space): lowered once per worker, each
                    # chunk swaps in its block ids.
                    if n_tok != owned_chunk_tokens:
                        if pipeline and 0 < n_tok < owned_chunk_tokens:
                            return _lower_owned_partial(n_tok, ids, tags)
                        return _lower_owned_uncached(n_tok, ids, tags)
                    key = (n_tok, tuple(tags))
                    cached = cache.get(key)
                    if cached is None:
                        cached = cache[key] = (
                            len(ids),
                            _lower_owned_uncached(n_tok, ids, tags),
                        )
                    num_ids, regs = cached
                    if len(ids) != num_ids:
                        raise ValueError(
                            f"{len(ids)} block ids for a {n_tok}-token chunk, "
                            f"lowered over {num_ids}"
                        )
                    block_ids = tuple(int(b) for b in ids)
                    return [dataclasses.replace(r, block_ids=block_ids) for r in regs]

                if owned_split and pipeline and getattr(
                    self, "_stage3_owned_register_async", False
                ):
                    self._submit_stage3_owned_split_async(
                        facade=facade,
                        req_id=req_id,
                        req_meta=req_meta,
                        scheduler_ids=scheduler_ids,
                        transfer_tags=list(transfer_tags),
                        lower=_lower_owned,
                        chunk_tokens=owned_chunk_tokens,
                        block_tokens=owned_block_tokens,
                        event_fields={
                            "transfer_rank": transfer_rank,
                            "parallelism": parallelism,
                            "page_tokens": page_tokens,
                        },
                    )
                    continue
                chunk_ranges = (
                    _stage3_pull_chunks(num_tokens, owned_chunk_tokens)
                    if owned_split
                    else []
                )
                # A chunked send registers only its chunks' lowerings.
                pool_spans = (
                    []
                    if chunk_ranges
                    else _lower_owned(num_tokens, scheduler_ids, transfer_tags)
                )
                if owned_split and _stage3_pull_chunks(num_tokens, owned_chunk_tokens):
                    # Chunked owned split: chunk k is a request of its own
                    # tokens over its own pages (`_stage3_pull_chunk_key`).
                    owned_chunks = _stage3_tail_first_order([
                        (
                            *_stage3_pull_chunk_key(req_id, uuid, k),
                            tok1 - tok0,
                            scheduler_ids[
                                tok0 // owned_block_tokens : -(
                                    -tok1 // owned_block_tokens
                                )
                            ],
                        )
                        for k, (tok0, tok1) in enumerate(
                            _stage3_pull_chunks(num_tokens, owned_chunk_tokens)
                        )
                    ], _stage3_chunk_tail_first(self.vllm_config))
                    owned_chunk_spans = [
                        _lower_owned(chunk_tokens, chunk_ids, transfer_tags)
                        for _, _, chunk_tokens, chunk_ids in owned_chunks
                    ]
            elif _use_raiden_minimax_admission() and pipeline:
                # A stage's whole pages, page b to destination DCP rank
                # b % dst_dcp (`_raiden_minimax_pipeline_topology`).
                mm3_dst_dcp = _raiden_dst_dcp_size(self.vllm_config)
                draft_tags = [
                    tag
                    for tag in transfer_tags
                    if split_layer_tag(tag)[0] == rpm.TAG_MM3_DRAFT
                ]
                transfer_tags = [t for t in transfer_tags if t not in draft_tags]
                pool_spans = [
                    lower_glm_dcp_row_spans(
                        tag=tag,
                        num_tokens=num_tokens,
                        page_tokens=page_tokens,
                        live_bytes_per_block=tag_geometry[tag][0],
                        row_bytes=tag_geometry[tag][1],
                        block_ids=list(scheduler_ids),
                        dst_dcp_size=mm3_dst_dcp,
                        interleave_tokens=(
                            _raiden_dst_interleave_tokens(self.vllm_config)
                            if mm3_dst_dcp > 1
                            else page_tokens
                        ),
                    )
                    for tag in transfer_tags
                ]
                # The DSpark draft's head-major pages, one span per page and
                # KV head (pp_draft_kv_head_major, `_check_minimax_m3_pipeline_pools`).
                if draft_tags:
                    head_ranks = _minimax_m3_draft_head_ranks(
                        self.vllm_config, mm3_dst_dcp
                    )
                for tag in draft_tags:
                    pool_spans.append(
                        lower_head_major_dcp_spans(
                            tag=tag,
                            num_tokens=num_tokens,
                            page_tokens=page_tokens,
                            live_bytes_per_block=tag_geometry[tag][0],
                            num_heads=mm3_dst_dcp // head_ranks,
                            block_ids=list(scheduler_ids),
                            dst_dcp_size=mm3_dst_dcp,
                            dst_head_ranks=head_ranks,
                        )
                    )
                transfer_tags = transfer_tags + draft_tags
            elif _use_raiden_minimax_admission():
                pool_spans = [
                    lower_symmetric_identity_spans(
                        tag=tag,
                        num_tokens=num_tokens,
                        page_tokens=page_tokens,
                        dcp_size=max(1, src_dcp_size),
                        transfer_rank=transfer_rank,
                        transfer_parallelism=parallelism,
                        live_bytes_per_block=tag_geometry[tag][0],
                        block_ids=list(scheduler_ids),
                    )
                    for tag in transfer_tags
                ]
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
            parts = [(req_id, uuid, pool_spans, scheduler_ids, num_tokens)]
            if owned_chunks is not None:
                # Per chunk, target then draft part: the fold's chained-TTL
                # order (`_stage3_arm_next_chunk`).
                parts = [
                    (
                        rtags.owned_part_req_id(chunk_id, part),
                        rtags.owned_part_uuid(chunk_uuid, part),
                        [r for r in chunk_spans if rtags.is_draft_tag(r.tag) == draft],
                        chunk_ids,
                        chunk_tokens,
                    )
                    for (chunk_id, chunk_uuid, chunk_tokens, chunk_ids), chunk_spans in zip(
                        owned_chunks, owned_chunk_spans
                    )
                    for part, draft in (
                        (rtags.OWNED_TARGET_PART, False),
                        (rtags.OWNED_DRAFT_PART, True),
                    )
                ]
                if req_id not in self._stage3_chunked_sends:
                    record = _Stage3ChunkedSend(
                        uuid=uuid,
                        local_block_ids=scheduler_ids,
                        num_tokens=num_tokens,
                        chunk_ids=tuple(part[0] for part in parts),
                    )
                    self._stage3_chunked_sends[req_id] = record
                    for k, part_id in enumerate(record.chunk_ids):
                        self._stage3_chunk_parent[part_id] = (req_id, k)
            elif owned_split:
                # Request-owned decode with a draft pulls the request in two
                # transfers, each claiming its own registration
                # (`tags.owned_part_req_id`): the draft part (registered
                # first, so it is present once the target part is) and the
                # target part. The base request reports finished sending
                # once both parts are terminal (`_stage3_fold_chunk_terminals`).
                parts = [
                    (
                        rtags.owned_part_req_id(req_id, part),
                        rtags.owned_part_uuid(uuid, part),
                        [r for r in pool_spans if rtags.is_draft_tag(r.tag) == draft],
                        scheduler_ids,
                        num_tokens,
                    )
                    for part, draft in (
                        (rtags.OWNED_DRAFT_PART, True),
                        (rtags.OWNED_TARGET_PART, False),
                    )
                ]
                if req_id not in self._stage3_chunked_sends:
                    # Chunk order is the fold's TTL order: target, then draft.
                    record = _Stage3ChunkedSend(
                        uuid=uuid,
                        local_block_ids=scheduler_ids,
                        num_tokens=num_tokens,
                        chunk_ids=(parts[1][0], parts[0][0]),
                    )
                    self._stage3_chunked_sends[req_id] = record
                    for k, part_id in enumerate(record.chunk_ids):
                        self._stage3_chunk_parent[part_id] = (req_id, k)
            base_req_id = req_id
            # The loop rebinds req_id/uuid/pool_spans to each registration.
            for req_id, uuid, pool_spans, part_ids, part_tokens in parts:  # noqa: B020, PLW2901
                # Every tag stripes identically, so one tag's span count is this
                # rank's page count. A pipeline stage feeding DCP owns every page.
                owned_pages = (
                    len(part_ids)
                    if dst_dcp_size > 1 or (pipeline and _use_raiden_minimax_admission())
                    else len(pool_spans[0].spans)
                    if pool_spans
                    else 0
                )
                has_work = any(registration.spans for registration in pool_spans)
                if not has_work:
                    # Ranks owning no page publish a fully empty registration
                    # (only empty block_ids may complete before the claim) and
                    # self-complete below.
                    pool_spans = []
                    registered_ids: tuple[int, ...] = ()
                else:
                    registered_ids = part_ids
                terminal = self._stage3_terminal_sends.get(req_id)
                if terminal is not None:
                    if (
                        terminal.uuid != uuid
                        or terminal.local_block_ids != registered_ids
                        or terminal.num_tokens != part_tokens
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
                        or existing.num_tokens != part_tokens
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
                        num_tokens=part_tokens,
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
                        num_tokens=part_tokens,
                        expiration_time=tombstone_deadline,
                    )
                    self._done_sending.update(
                        self._stage3_fold_chunk_terminals({req_id})
                        if req_id in self._stage3_chunk_parent
                        else {req_id}
                    )
                    logger.warning(
                        "TPURaidenConnectorWorker rank%d --> Stage-3 row-span "
                        "registration was already cancelled req_id=%s uuid=%d",
                        self.tp_rank,
                        req_id,
                        uuid,
                    )
                    continue
                # A send published ahead of the finish starts its TTL and status
                # probe only once the scheduler finishes the request.
                registered_ahead = getattr(req_meta, "registered_ahead", False) is True
                self._stage3_registered_sends[req_id] = _Stage3RegisteredSend(
                    uuid=uuid,
                    local_block_ids=registered_ids,
                    num_tokens=part_tokens,
                    expiration_time=(
                        float("inf")
                        if registered_ahead or owned_chunks is not None
                        else expiration_time
                    ),
                    finish_pending=registered_ahead,
                )
                if not has_work:
                    # No pages owned: terminal immediately, no transfer.
                    self._stage3_send_outcomes.setdefault(req_id, "done")
                event = {
                    "event": "raiden_stage3_request_blocks_registered",
                    "req_id": req_id,
                    "uuid": uuid,
                    "num_tokens": part_tokens,
                    "transfer_rank": transfer_rank,
                    "parallelism": parallelism,
                    "page_tokens": page_tokens,
                    "request_pages": len(part_ids),
                    "owned_pages": owned_pages,
                    "declared_bytes": {reg.tag: reg.declared_bytes for reg in pool_spans},
                }
                logger.info("%s", json.dumps(event, sort_keys=True))
            if owned_chunks is not None:
                # Chained TTL: only the lowest live part's clock runs.
                self._stage3_arm_next_chunk(base_req_id)

    def _defers_ahead_packed_sends(self) -> bool:
        """prefill_async producer: pack ahead-published sends after the
        step's forward (drain_ahead_sends_after_forward)."""
        return bool(
            self.is_producer
            and self._stage3_packed is not None
            and prefill_async.register_ahead(self.vllm_config)
        )

    def _release_stage3_row_span_sends(
        self, reqs_to_release: dict[str, int], facade: Any
    ) -> None:
        """Retires this rank's row-span (or packed) registration of a uuid the
        scheduler published ahead of the finish and did not hand to a
        consumer, or drops it while still queued; no finished_sending is
        reported for it (mirrors _register_stage3_request_blocks)."""
        if self._stage3_shadow is not None:
            # Shadow copy-out: the owned split's queued chunks leave the
            # queue and its registered parts are released (their slots free
            # at the next sweep), as chunk staging retires a chunked send.
            self._release_stage3_shadow_sends(reqs_to_release, facade)
            return
        packed = self._stage3_packed
        for req_id, uuid in reqs_to_release.items():
            deferred = self._stage3_ahead_deferred.get(req_id)
            if deferred is not None and int(deferred.uuid) == int(uuid):
                del self._stage3_ahead_deferred[req_id]
                continue
            if packed is not None and req_id in packed.pending_send_ids:
                queued = next(
                    (m for rid, m in packed.pending_sends if rid == req_id), None
                )
                if queued is not None and int(queued.uuid) == int(uuid):
                    packed.drop_pending_send(req_id)
                    continue
            registration = self._stage3_registered_sends.get(req_id)
            if registration is None or registration.uuid != int(uuid):
                continue
            del self._stage3_registered_sends[req_id]
            self._stage3_status_probe_next.pop(req_id, None)
            facade.release_request_blocks(req_id=req_id, uuid=int(uuid))
            if packed is not None:
                packed.release_send_rows(req_id)
            logger.info(
                "%s",
                json.dumps(
                    {
                        "event": "raiden_stage3_registration_released",
                        "req_id": req_id,
                        "uuid": int(uuid),
                        "transfer_rank": self._local_raiden_transfer_rank(),
                    },
                    sort_keys=True,
                ),
            )

    def _release_stage3_shadow_sends(
        self, reqs_to_release: Mapping[str, int], facade: Any
    ) -> None:
        """Shadow copy-out: retires released owned-split sends (published
        ahead and not handed to a consumer) after their register jobs."""
        if self._stage3_register_inflight:
            self._complete_stage3_async_registrations(
                wait_for=[
                    key
                    for key in self._stage3_register_inflight
                    if key in reqs_to_release
                    or _stage3_shadow_job_req(key) in reqs_to_release
                ]
            )
        self._stage3_shadow_pending = [
            chunk
            for chunk in self._stage3_shadow_pending
            if int(reqs_to_release.get(chunk.req_id, -1)) != chunk.uuid
        ]
        for req_id, uuid in reqs_to_release.items():
            self._stage3_release_chunk_staged(facade, req_id, int(uuid))
        self._drain_stage3_shadow_pending()

    def drain_ahead_sends_after_forward(self, *, fenced: bool) -> None:
        """Packs and registers the sends published ahead of this step's
        finish, after the step's forward and drafter writes are enqueued
        (prefill_async). With ``fenced`` the runner moves the sampled-token
        copy's ready event behind these packs and the consumer pulls only
        after the first token is out, so the host does not wait for them.
        Sends queued from earlier steps lack that fence: when any is still
        pending, this drain waits for the packs on the host as before."""
        if self._stage3_shadow is not None:
            # Shadow copy-out: the chunks published ahead in this step copy
            # now, behind the step's KV writes.
            self._drain_stage3_shadow_pending(after_forward=True)
        deferred = self._stage3_ahead_deferred
        packed = self._stage3_packed
        if not deferred or packed is None:
            return
        self._stage3_ahead_deferred = {}
        metadata = TPUConnectorMetadata()
        metadata.reqs_to_send = dict(deferred)
        src_dcp_size = max(
            1, int(self.vllm_config.parallel_config.decode_context_parallel_size or 1)
        )
        packed.enqueue_sends(
            reqs_to_send=metadata.reqs_to_send,
            page_tokens=int(self.vllm_config.cache_config.block_size),
            src_dcp_size=src_dcp_size,
            terminal_sends=self._stage3_terminal_sends,
            registered_sends=self._stage3_registered_sends,
        )
        only_this_step = all(rid in deferred for rid, _ in packed.pending_sends)
        self._drain_stage3_packed_pending_sends(wait=not (fenced and only_this_step))

    def _enqueue_and_drain_stage3_packed_sends(
        self,
        *,
        metadata: TPUConnectorMetadata,
        page_tokens: int,
        src_dcp_size: int,
    ) -> None:
        ctls = self._stage3_packed_ctls()
        if not ctls:
            return
        if self._stage3_register_inflight:
            # A replayed send still registering on the worker must see its
            # registration before it is checked for duplicates.
            self._complete_stage3_async_registrations(
                wait_for=metadata.reqs_to_send.keys()
            )
        if len(ctls) == 1:
            ctls[0].enqueue_sends(
                reqs_to_send=metadata.reqs_to_send,
                page_tokens=page_tokens,
                src_dcp_size=src_dcp_size,
                terminal_sends=self._stage3_terminal_sends,
                registered_sends=self._stage3_registered_send_view(),
            )
        else:
            by_slot: list[dict[str, Any]] = [{} for _ in ctls]
            for req_id, req_meta in metadata.reqs_to_send.items():
                slot = int(getattr(req_meta, "packed_slot", 0) or 0)
                if not 0 <= slot < len(ctls):
                    raise ValueError(
                        f"Stage-3 send req_id={req_id} names packed slot {slot} "
                        f"of {len(ctls)}"
                    )
                if len(req_meta.local_block_ids) > ctls[slot].num_rows:
                    self._fail_oversize_stage3_packed_send(req_id, req_meta)
                    continue
                by_slot[slot][req_id] = req_meta
            for ctl, reqs in zip(ctls, by_slot, strict=True):
                if reqs:
                    ctl.enqueue_sends(
                        reqs_to_send=reqs,
                        page_tokens=page_tokens,
                        src_dcp_size=src_dcp_size,
                        terminal_sends=self._stage3_terminal_sends,
                        registered_sends=self._stage3_registered_send_view(),
                    )
        if any(
            getattr(req_meta, "registered_ahead", False) is True
            for req_meta in metadata.reqs_to_send.values()
        ):
            # Published in the step that completes the prompt, which runs
            # here before its forward writes the last pages: pack (and so
            # register) after the forward, in wait_for_save. The consumer
            # pulls only with the finish, which leaves after this step.
            self._stage3_packed_deferred = True
            return
        if self._stage3_pack_after_forward:
            # Pack and register after this step's forward is enqueued
            # (wait_for_save), so the sends' device reads queue behind it.
            self._stage3_packed_deferred = True
            return
        self._drain_stage3_packed_pending_sends()

    def _stage3_registered_send_view(self) -> Mapping[str, Any]:
        """Registered sends by request id, chunked base requests included."""
        if not self._stage3_chunked_sends:
            return self._stage3_registered_sends
        return ChainMap(self._stage3_registered_sends, self._stage3_chunked_sends)

    def pack_deferred_stage3_sends(self) -> None:
        """Packs and registers the packed sends `process_send_load` deferred
        past this step's forward (sends registered ahead of the finish)."""
        if not getattr(self, "_stage3_packed_deferred", False):
            return
        self._stage3_packed_deferred = False
        self._drain_stage3_packed_pending_sends()

    def _stage3_packed_ctls(self) -> list[PackedStage3StagingController]:
        """Every packed staging slot's controller (slot 0 first)."""
        if self._stage3_packed_slot_ctls:
            return self._stage3_packed_slot_ctls
        return [self._stage3_packed] if self._stage3_packed is not None else []

    def _fail_oversize_stage3_packed_send(self, req_id: str, req_meta: Any) -> None:
        """A send larger than one packed staging slot never registers: the
        consumer's pull fails (and recomputes) instead of the producer."""
        if (
            req_id in self._stage3_terminal_sends
            or req_id in self._stage3_registered_sends
            or req_id in self._stage3_chunked_sends
        ):
            return
        self._stage3_terminal_sends[req_id] = _Stage3RegisteredSend(
            uuid=int(req_meta.uuid),
            local_block_ids=tuple(int(b) for b in req_meta.local_block_ids),
            num_tokens=int(req_meta.num_tokens or 0),
            expiration_time=time.time() + float(dist_utils.get_p2p_wait_pull_timeout()),
        )
        self._done_sending.add(req_id)
        logger.warning(
            "TPURaidenConnectorWorker rank%d --> Stage-3 packed send req_id=%s "
            "needs %d rows, over a %d-row staging slot; not sent",
            self.tp_rank,
            req_id,
            len(req_meta.local_block_ids),
            self._stage3_packed_ctls()[0].num_rows,
        )

    def _drain_stage3_packed_pending_sends(self, wait: bool = True) -> None:
        if self._stage3_register_inflight:
            self._complete_stage3_async_registrations()
        ctls = self._stage3_packed_ctls()
        multi = len(ctls) > 1
        cap = self._stage3_max_inflight_sends
        for slot, packed in enumerate(ctls):
            if not packed.has_pending_sends:
                continue
            # A pack donates its slot's whole buffer, so it would wait for
            # every send still streaming out of it: pack a slot only once
            # its sends are done (released at their terminal cleanup).
            if multi and packed.send_rows:
                continue
            max_sends = None
            if cap > 0:
                # Sends hold their rows until their terminal cleanup, which
                # drains again: at most `cap` of them in flight per stage.
                max_sends = cap - sum(len(ctl.send_rows) for ctl in ctls)
                if max_sends <= 0:
                    return
            self._drain_stage3_packed_slot(
                packed, slot, max_sends=max_sends, wait=wait
            )

    def _drain_stage3_packed_slot(
        self,
        packed: PackedStage3StagingController,
        slot: int,
        *,
        max_sends: int | None = None,
        wait: bool = True,
    ) -> None:
        facade, _ = self._require_stage3_controller()
        if self._raiden_work_unit is None:
            raise RuntimeError("Stage-3 producer work unit is not registered")
        parallelism = self._raiden_transfer_parallelism()
        transfer_rank = self._local_raiden_transfer_rank()
        page_tokens = int(self.vllm_config.cache_config.block_size)
        src_dcp_size = max(
            1, int(self.vllm_config.parallel_config.decode_context_parallel_size or 1)
        )
        row_bytes = self._stage3_row_geometry[packed.tag][0]

        unit = self._raiden_work_unit

        def _call_register(
            req_id: str, uuid: int, num_tokens: int, src_rows: list[int], pool_spans
        ) -> None:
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
                    unit=unit,
                    block_ids=list(src_rows),
                    pool_spans=pool_spans,
                )

        def _register_one(
            req_id: str,
            req_meta: Any,
            scheduler_ids: tuple[int, ...],
            src_rows: list[int],
            pool_spans: list[Any],
        ) -> bool:
            uuid = int(req_meta.uuid)
            num_tokens = int(req_meta.num_tokens or 0)
            pull_chunks = _stage3_pull_chunks(num_tokens, chunk_tokens)
            if pull_chunks:
                return _register_chunks(
                    req_id, req_meta, scheduler_ids, src_rows, pull_chunks
                )
            try:
                _call_register(req_id, uuid, num_tokens, src_rows, pool_spans)
            except BaseException as exc:
                return _registered(
                    req_id, req_meta, scheduler_ids, src_rows, pool_spans, exc
                )
            return _registered(
                req_id, req_meta, scheduler_ids, src_rows, pool_spans, None
            )

        def _registered(
            req_id: str,
            req_meta: Any,
            scheduler_ids: tuple[int, ...],
            src_rows: list[int],
            pool_spans: list[Any],
            error: BaseException | None,
        ) -> bool:
            """Bookkeeping of one registration (step thread): True when it
            registered and owns src_rows; False when it was already
            cancelled; raises the registration's error otherwise (rows
            returned)."""
            uuid = int(req_meta.uuid)
            num_tokens = int(req_meta.num_tokens or 0)
            expiration_time = max(
                float(req_meta.expiration_time),
                time.time() + float(dist_utils.get_p2p_wait_pull_timeout()),
            )
            if getattr(self, "_stage3_chunk_staging", 0) > 0:
                # No TTL restart at a late registration (`_Stage3ChunkedSend.
                # deadline`).
                expiration_time = float(req_meta.expiration_time)
            if isinstance(error, (RuntimeError, ValueError)):
                if _STAGE3_REGISTRATION_CANCELLED_ERROR not in str(error):
                    packed.rows.give(src_rows)
                    raise error
                tombstone_deadline = time.time() + float(
                    dist_utils.get_p2p_wait_pull_timeout()
                )
                self._stage3_terminal_sends[req_id] = _Stage3RegisteredSend(
                    uuid=uuid,
                    local_block_ids=scheduler_ids,
                    num_tokens=num_tokens,
                    expiration_time=tombstone_deadline,
                )
                self._done_sending.add(req_id)
                logger.warning(
                    "TPURaidenConnectorWorker rank%d --> Stage-3 packed "
                    "registration was already cancelled req_id=%s uuid=%d",
                    self.tp_rank,
                    req_id,
                    uuid,
                )
                return False
            if error is not None:
                packed.rows.give(src_rows)
                raise error
            # A send published ahead of the finish starts its TTL and status
            # probe only once the scheduler finishes the request.
            registered_ahead = (
                getattr(req_meta, "registered_ahead", False) is True
                and req_id not in self._stage3_packed_finished_ahead
            )
            self._stage3_packed_finished_ahead.discard(req_id)
            self._stage3_registered_sends[req_id] = _Stage3RegisteredSend(
                uuid=uuid,
                local_block_ids=scheduler_ids,
                num_tokens=num_tokens,
                expiration_time=(float("inf") if registered_ahead else expiration_time),
                finish_pending=registered_ahead,
            )
            # Registered after its pack completed (`drain_pending_sends*`).
            self._stage3_free_after_pack_whole(req_id)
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
                "declared_bytes": {reg.tag: reg.declared_bytes for reg in pool_spans},
            }
            logger.info("%s", json.dumps(event, sort_keys=True))
            return True

        lower_spans = None
        lowering = self._stage3_packed_lowering
        if lowering is not None:
            from vllm_torchtpu.distributed.kv_transfer.raiden.byte_spans import (
                lower_packed_pipeline_spans,
            )
            from vllm_torchtpu.distributed.kv_transfer.raiden.tags import (
                packed_slot_tag,
            )

            def lower_spans(num_tokens: int, src_rows: list[int]) -> Any:
                return [
                    lower_packed_pipeline_spans(
                        tag=packed_slot_tag(layer.tag, slot),
                        num_tokens=num_tokens,
                        page_tokens=page_tokens,
                        block_ids=src_rows,
                        dst_dcp_size=lowering["dst_dcp_size"],
                        dst_row_bytes=layer.dst_live_bytes,
                        segments=layer.segments,
                        draft_pages=layer.draft_pages,
                        draft_heads=lowering["draft_heads"],
                        draft_head_ranks=lowering["draft_head_ranks"],
                    )
                    for layer in lowering["layers"]
                ]

        chunk_tokens = self._stage3_pull_chunk_tokens
        chunked_bases: list[str] = []
        whole_lower_spans = lower_spans
        if chunk_tokens > 0:
            if lower_spans is None:
                raise ValueError(
                    "pp_stage3_pull_chunk_tokens needs a packed pipeline lowering"
                )
            align = page_tokens * int(lowering["dst_dcp_size"])
            if chunk_tokens % align:
                raise ValueError(
                    f"pp_stage3_pull_chunk_tokens={chunk_tokens} is not a "
                    f"multiple of page_tokens x dst_dcp = {align}"
                )

            def lower_spans(num_tokens: int, src_rows: list[int]) -> Any:
                if _stage3_pull_chunks(num_tokens, chunk_tokens):
                    return []  # lowered per chunk by _register_chunks
                return whole_lower_spans(num_tokens, src_rows)

        def _chunk_outcomes(
            req_id: str,
            uuid: int,
            src_rows: list[int],
            pull_chunks: list[tuple[int, int]],
        ) -> list[BaseException | None]:
            """Lowers and registers a request's pull chunks in order c0..cN-1
            (no connector state is touched, so it may run on the register
            worker); one outcome per attempted chunk, stopping after the
            first error that is not a consumer cancel."""
            outcomes: list[BaseException | None] = []
            for k, (tok0, tok1) in enumerate(pull_chunks):
                chunk_id, chunk_uuid = _stage3_pull_chunk_key(req_id, uuid, k)
                page0 = tok0 // page_tokens
                page1 = (tok1 + page_tokens - 1) // page_tokens
                chunk_rows = list(src_rows[page0:page1])
                try:
                    chunk_spans = whole_lower_spans(tok1 - tok0, chunk_rows)
                    _call_register(
                        chunk_id, chunk_uuid, tok1 - tok0, chunk_rows, chunk_spans
                    )
                except Exception as exc:  # pylint: disable=broad-except
                    outcomes.append(exc)
                    if not (
                        isinstance(exc, (RuntimeError, ValueError))
                        and _STAGE3_REGISTRATION_CANCELLED_ERROR in str(exc)
                    ):
                        break
                    continue
                outcomes.append(None)
            return outcomes

        def _chunks_registered(
            req_id: str,
            req_meta: Any,
            scheduler_ids: tuple[int, ...],
            src_rows: list[int],
            pull_chunks: list[tuple[int, int]],
            outcomes: list[BaseException | None],
        ) -> bool:
            """Bookkeeping of a request registered as its pull chunks (step
            thread; each chunk is a request of its own tokens over its own
            pages, its rows released at that chunk's terminal). Raises the
            first error that is not a consumer cancel."""
            uuid = int(req_meta.uuid)
            num_tokens = int(req_meta.num_tokens or 0)
            registered_ahead = (
                getattr(req_meta, "registered_ahead", False) is True
                and req_id not in self._stage3_packed_finished_ahead
            )
            self._stage3_packed_finished_ahead.discard(req_id)
            keys = [
                _stage3_pull_chunk_key(req_id, uuid, k) for k in range(len(pull_chunks))
            ]
            record = _Stage3ChunkedSend(
                uuid=uuid,
                local_block_ids=scheduler_ids,
                num_tokens=num_tokens,
                chunk_ids=tuple(chunk_id for chunk_id, _ in keys),
            )
            self._stage3_chunked_sends[req_id] = record
            for k, chunk_id in enumerate(record.chunk_ids):
                self._stage3_chunk_parent[chunk_id] = (req_id, k)
            for k, ((tok0, tok1), (chunk_id, chunk_uuid), exc) in enumerate(
                zip(pull_chunks, keys, outcomes)
            ):
                page0 = tok0 // page_tokens
                page1 = (tok1 + page_tokens - 1) // page_tokens
                chunk_rows = list(src_rows[page0:page1])
                if exc is not None:
                    if not (
                        isinstance(exc, (RuntimeError, ValueError))
                        and _STAGE3_REGISTRATION_CANCELLED_ERROR in str(exc)
                    ):
                        if k == 0:
                            # Nothing registered yet: no live registration
                            # references the rows.
                            del self._stage3_chunked_sends[req_id]
                            for chunk_id in record.chunk_ids:
                                self._stage3_chunk_parent.pop(chunk_id, None)
                            packed.rows.give(src_rows)
                        raise exc
                    # The consumer already cancelled this chunk.
                    packed.rows.give(chunk_rows)
                    self._stage3_terminal_sends[chunk_id] = _Stage3RegisteredSend(
                        uuid=chunk_uuid,
                        local_block_ids=scheduler_ids[page0:page1],
                        num_tokens=tok1 - tok0,
                        expiration_time=time.time()
                        + float(dist_utils.get_p2p_wait_pull_timeout()),
                    )
                    self._done_sending.update(
                        self._stage3_fold_chunk_terminals({chunk_id})
                    )
                    continue
                packed.send_rows[chunk_id] = chunk_rows
                # A chunk's TTL is armed only once it is the lowest live
                # chunk (`_stage3_arm_next_chunk`).
                self._stage3_registered_sends[chunk_id] = _Stage3RegisteredSend(
                    uuid=chunk_uuid,
                    local_block_ids=scheduler_ids[page0:page1],
                    num_tokens=tok1 - tok0,
                    expiration_time=float("inf"),
                    finish_pending=registered_ahead,
                )
            if req_id in self._stage3_chunked_sends:
                self._stage3_arm_next_chunk(req_id)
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
                "chunk_tokens": chunk_tokens,
                "chunk_count": len(pull_chunks),
            }
            logger.info("%s", json.dumps(event, sort_keys=True))
            return True

        def _register_chunks(
            req_id: str,
            req_meta: Any,
            scheduler_ids: tuple[int, ...],
            src_rows: list[int],
            pull_chunks: list[tuple[int, int]],
        ) -> bool:
            outcomes = _chunk_outcomes(
                req_id, int(req_meta.uuid), src_rows, pull_chunks
            )
            _chunks_registered(
                req_id, req_meta, scheduler_ids, src_rows, pull_chunks, outcomes
            )
            # The drain records the whole request's rows under the base id;
            # they are held per chunk instead.
            chunked_bases.append(req_id)
            return True

        register_one = _register_one
        defer_sync = False
        if self._stage3_register_async and lower_spans is not None:
            defer_sync = bool(getattr(self, "_stage3_pack_sync_deferred", False))
            real_lower = lower_spans

            def _lower_later(num_tokens: int, src_rows: list[int]) -> Any:
                # Lowered on the worker with the registration.
                return []

            def _register_later(
                req_id: str,
                req_meta: Any,
                scheduler_ids: tuple[int, ...],
                src_rows: list[int],
                pool_spans: list[Any],
            ) -> bool:
                uuid = int(req_meta.uuid)
                num_tokens = int(req_meta.num_tokens or 0)
                rows = list(src_rows)
                # Deferred pack sync: the rows are packed once this fence
                # completes; nothing is registered (so nothing can pull
                # them) before it.
                fence = packed.pack_fence if defer_sync else None

                def wait_packed() -> None:
                    if fence is not None:
                        fence.synchronize()

                pull_chunks = (
                    _stage3_pull_chunks(num_tokens, chunk_tokens)
                    if chunk_tokens > 0
                    else []
                )

                if pull_chunks:
                    # Every chunk registers on the worker, in order, inside
                    # this request's one job.
                    def work() -> Any:
                        wait_packed()
                        return _chunk_outcomes(req_id, uuid, rows, pull_chunks)

                    def complete(future: Any) -> None:
                        error = future.exception()
                        # The base id held the whole request's rows while
                        # it registered; from here they are held per chunk.
                        packed.send_rows.pop(req_id, None)
                        outcomes = [error] if error is not None else future.result()
                        _chunks_registered(
                            req_id,
                            req_meta,
                            scheduler_ids,
                            src_rows,
                            pull_chunks,
                            outcomes,
                        )

                else:

                    def work() -> Any:
                        wait_packed()
                        spans = list(real_lower(num_tokens, rows))
                        _call_register(req_id, uuid, num_tokens, rows, spans)
                        return spans

                    def complete(future: Any) -> None:
                        error = future.exception()
                        spans = [] if error is not None else future.result()
                        if not _registered(
                            req_id, req_meta, scheduler_ids, src_rows, spans, error
                        ):
                            packed.send_rows.pop(req_id, None)
                            packed.rows.give(src_rows)

                self._stage3_register_inflight[req_id] = (
                    self._stage3_register_executor().submit(work),
                    complete,
                )
                self._stage3_register_submit_t[req_id] = time.monotonic()
                # Rows are owned by the send until its completion says
                # otherwise (an error returns them there).
                return True

            register_one = _register_later
            lower_spans = _lower_later

            window = int(getattr(self, "_stage3_chunk_staging", 0) or 0)
            if window > 0 and chunk_tokens > 0:
                self._drain_stage3_chunk_staged(
                    packed,
                    window=window,
                    chunk_tokens=chunk_tokens,
                    page_tokens=page_tokens,
                    defer_sync=defer_sync,
                    register_one=register_one,
                    lower=whole_lower_spans,
                    call_register=_call_register,
                    max_sends=max_sends,
                    event_base={
                        "transfer_rank": transfer_rank,
                        "parallelism": parallelism,
                        "page_tokens": page_tokens,
                        "chunk_tokens": chunk_tokens,
                    },
                )
                return

        try:
            packed.drain_pending_sends(
                page_tokens=page_tokens,
                src_dcp_size=src_dcp_size,
                transfer_rank=transfer_rank,
                transfer_parallelism=parallelism,
                row_bytes=row_bytes,
                register_one=register_one,
                wait=wait,
                lower_spans=lower_spans,
                max_sends=max_sends,
                defer_sync=defer_sync,
            )
        finally:
            for req_id in chunked_bases:
                packed.send_rows.pop(req_id, None)

    def _stage3_chunk_geometry(
        self, req_id: str, uuid: int, num_tokens: int, k: int
    ) -> tuple[str, int, int, int, int]:
        """(chunk_id, chunk_uuid, page0, page1, tokens) of the pull chunk at
        position k of the send's staging order: chunk k, or with
        stage3_chunk_tail_first chunk N-1-k."""
        page_tokens = int(self.vllm_config.cache_config.block_size)
        chunks = _stage3_pull_chunks(num_tokens, self._stage3_pull_chunk_tokens)
        if _stage3_chunk_tail_first(self.vllm_config):
            k = len(chunks) - 1 - k
        tok0, tok1 = chunks[k]
        chunk_id, chunk_uuid = _stage3_pull_chunk_key(req_id, uuid, k)
        return (
            chunk_id,
            chunk_uuid,
            tok0 // page_tokens,
            (tok1 + page_tokens - 1) // page_tokens,
            tok1 - tok0,
        )

    def _drain_stage3_chunk_staged(
        self,
        packed: PackedStage3StagingController,
        *,
        window: int,
        chunk_tokens: int,
        page_tokens: int,
        defer_sync: bool,
        register_one: Any,
        lower: Any,
        call_register: Any,
        max_sends: int | None,
        event_base: dict[str, Any],
    ) -> None:
        """pp_stage3_chunk_staging drain: a chunked send takes staging rows,
        packs and registers per pull chunk, at most ``window`` of its chunks
        packed but not terminal; one that is at its window or out of rows
        keeps its place and progress while the sends behind it pack.

        Each drain's chunks of one request register as one register job,
        in order, after that drain's pack fence and after the request's
        previous job. The request's `_Stage3ChunkedSend` (every chunk id)
        exists from its first job, so it reports once all are terminal."""

        tail_first = _stage3_chunk_tail_first(self.vllm_config)

        def chunk_pages(req_id: str, req_meta: Any) -> list[tuple[int, int]]:
            # In staging order (`_stage3_chunk_geometry` positions).
            num_tokens = int(req_meta.num_tokens or 0)
            return _stage3_tail_first_order(
                [
                    (tok0 // page_tokens, (tok1 + page_tokens - 1) // page_tokens)
                    for tok0, tok1 in _stage3_pull_chunks(num_tokens, chunk_tokens)
                ],
                tail_first,
            )

        presignal = min(window, _stage3_presignal_window(self.vllm_config))

        def window_room(req_id: str, next_k: int) -> int:
            record = self._stage3_chunked_sends.get(req_id)
            if next_k == 0 or record is None:
                return presignal or window
            # Packed chunks not yet terminal (cancelled ones are terminal).
            live = next_k - len(record.terminal)
            if presignal and not record.terminal:
                # No consumer signal yet: hold the head (stage3_presignal_window).
                return presignal - live
            return window - live

        def register_chunks(
            req_id: str,
            req_meta: Any,
            scheduler_ids: tuple[int, ...],
            k0: int,
            rows_per_chunk: list[list[int]],
        ) -> None:
            uuid = int(req_meta.uuid)
            num_tokens = int(req_meta.num_tokens or 0)
            if k0 == 0:
                registered_ahead = (
                    getattr(req_meta, "registered_ahead", False) is True
                    and req_id not in self._stage3_packed_finished_ahead
                )
                self._stage3_packed_finished_ahead.discard(req_id)
                count = len(_stage3_pull_chunks(num_tokens, chunk_tokens))
                record = _Stage3ChunkedSend(
                    uuid=uuid,
                    local_block_ids=scheduler_ids,
                    num_tokens=num_tokens,
                    # Staging order: the chained TTL follows it.
                    chunk_ids=tuple(
                        self._stage3_chunk_geometry(req_id, uuid, num_tokens, k)[0]
                        for k in range(count)
                    ),
                    finish_pending=registered_ahead,
                    deadline=(
                        float("inf")
                        if registered_ahead
                        or getattr(req_meta, "registered_ahead", False) is True
                        else float(req_meta.expiration_time)
                    ),
                )
                self._stage3_chunked_sends[req_id] = record
                for k, chunk_id in enumerate(record.chunk_ids):
                    self._stage3_chunk_parent[chunk_id] = (req_id, k)
            geometry = [
                self._stage3_chunk_geometry(req_id, uuid, num_tokens, k0 + i)
                for i in range(len(rows_per_chunk))
            ]
            # The rows are packed once this fence completes; nothing is
            # registered (so nothing can pull them) before it.
            fence = packed.pack_fence if defer_sync else None
            prev = self._stage3_chunk_job_prev.get(req_id)

            def work() -> list[BaseException | None]:
                if prev is not None:
                    # The request's earlier chunks register first.
                    prev_error = prev.exception()
                    if prev_error is None:
                        prev_error = next(
                            (
                                e
                                for e in prev.result()
                                if e is not None
                                and not _stage3_registration_cancelled(e)
                            ),
                            None,
                        )
                    if prev_error is not None:
                        return [
                            RuntimeError(
                                f"Stage-3 chunk registration of {req_id} "
                                "stopped after an earlier chunk failed"
                            )
                        ]
                if fence is not None:
                    fence.synchronize()
                outcomes: list[BaseException | None] = []
                for (chunk_id, chunk_uuid, _, _, tokens), rows in zip(
                    geometry, rows_per_chunk
                ):
                    try:
                        spans = lower(tokens, list(rows))
                        call_register(chunk_id, chunk_uuid, tokens, list(rows), spans)
                    except Exception as exc:  # pylint: disable=broad-except
                        outcomes.append(exc)
                        if not _stage3_registration_cancelled(exc):
                            break
                        continue
                    outcomes.append(None)
                return outcomes

            future = self._stage3_register_executor().submit(work)
            self._stage3_chunk_job_prev[req_id] = future
            # The chunks hold their rows from here (an error or a cancel
            # returns them at completion).
            for (chunk_id, _, _, _, _), rows in zip(geometry, rows_per_chunk):
                packed.send_rows[chunk_id] = rows

            def complete(done: Any) -> None:
                if self._stage3_chunk_job_prev.get(req_id) is done:
                    del self._stage3_chunk_job_prev[req_id]
                error = done.exception()
                outcomes = [error] if error is not None else done.result()
                self._stage3_chunk_job_registered(
                    packed,
                    req_id,
                    uuid,
                    scheduler_ids,
                    k0,
                    geometry,
                    rows_per_chunk,
                    outcomes,
                    event_base,
                )

            job_id = geometry[0][0]
            self._stage3_register_inflight[job_id] = (future, complete)
            self._stage3_register_submit_t[job_id] = time.monotonic()

        def expired(req_id: str, req_meta: Any) -> bool:
            # Past its publish deadline the consumer has given up waiting for
            # this stage's registration (its wait is shorter than the pull
            # timeout). A send published ahead is armed from the finish:
            # never dropped here.
            if getattr(req_meta, "registered_ahead", False) is True:
                return False
            return time.time() >= float(req_meta.expiration_time)

        def drop_expired(req_id: str, req_meta: Any) -> None:
            # As a registration the consumer already cancelled: tombstoned
            # (recognises a replay) and reported once; no rows were taken.
            uuid = int(req_meta.uuid)
            self._stage3_terminal_sends[req_id] = _Stage3RegisteredSend(
                uuid=uuid,
                local_block_ids=tuple(int(b) for b in req_meta.local_block_ids),
                num_tokens=int(req_meta.num_tokens or 0),
                expiration_time=time.time()
                + float(dist_utils.get_p2p_wait_pull_timeout()),
            )
            self._stage3_packed_finished_ahead.discard(req_id)
            self._done_sending.add(req_id)
            logger.warning(
                "TPURaidenConnectorWorker rank%d --> Stage-3 send req_id=%s "
                "uuid=%d dropped unpacked: past its deadline by %.1f s",
                self.tp_rank,
                req_id,
                uuid,
                time.time() - float(req_meta.expiration_time),
            )

        # A skip-head drop never edits the queue mid-drain: it is deferred
        # to the drain's end (`_stage3_skip_head_on_cancel`).
        self._stage3_chunk_draining = True
        try:
            packed.drain_pending_sends_by_chunk(
                chunk_pages=chunk_pages,
                window_room=window_room,
                register_one=register_one,
                register_chunks=register_chunks,
                max_sends=max_sends,
                defer_sync=defer_sync,
                expired=expired,
                drop_expired=drop_expired,
            )
        finally:
            self._stage3_chunk_draining = False
            deferred = self.__dict__.pop("_stage3_skip_head_deferred", None)
            for chunk_req_id, source in deferred or ():
                self._stage3_skip_head_on_cancel(chunk_req_id, source)

    def _stage3_chunk_job_registered(
        self,
        packed: PackedStage3StagingController,
        req_id: str,
        uuid: int,
        scheduler_ids: tuple[int, ...],
        k0: int,
        geometry: list[tuple[str, int, int, int, int]],
        rows_per_chunk: list[list[int]],
        outcomes: list[BaseException | None],
        event_base: dict[str, Any],
    ) -> None:
        """Bookkeeping of one chunk staging register job (step thread): each
        registered chunk owns its rows until its terminal; a chunk the
        consumer already cancelled is tombstoned alone (a prefix hit skips
        chunks); the first other error returns the job's rows and raises (on
        chunk 0 the request is dropped whole: nothing registered)."""

        def give(chunk_id: str, rows: list[int]) -> None:
            if packed.send_rows.get(chunk_id) is rows:
                del packed.send_rows[chunk_id]
            packed.rows.give(rows)

        record = self._stage3_chunked_sends.get(req_id)
        if record is None or record.uuid != uuid:
            # Dropped meanwhile (a fatal error of an earlier job).
            for (chunk_id, _, _, _, _), rows in zip(geometry, rows_per_chunk):
                give(chunk_id, rows)
            error = next((e for e in outcomes if e is not None), None)
            if error is not None and not _stage3_registration_cancelled(error):
                raise error
            return
        registered = 0
        for i, ((chunk_id, chunk_uuid, page0, page1, tokens), rows) in enumerate(
            zip(geometry, rows_per_chunk)
        ):
            if i >= len(outcomes):
                # Not attempted after an error (raised below).
                give(chunk_id, rows)
                continue
            exc = outcomes[i]
            if exc is not None and not _stage3_registration_cancelled(exc):
                for (later_id, _, _, _, _), later in zip(
                    geometry[i:], rows_per_chunk[i:]
                ):
                    give(later_id, later)
                if k0 + i == 0:
                    # Nothing registered: no live registration references
                    # the rows; the request leaves the queue.
                    del self._stage3_chunked_sends[req_id]
                    for cid in record.chunk_ids:
                        self._stage3_chunk_parent.pop(cid, None)
                    packed.drop_pending_send(req_id)
                raise exc
            if exc is not None:
                # The consumer already cancelled this chunk.
                give(chunk_id, rows)
                self._stage3_terminal_sends[chunk_id] = _Stage3RegisteredSend(
                    uuid=chunk_uuid,
                    local_block_ids=scheduler_ids[page0:page1],
                    num_tokens=tokens,
                    expiration_time=time.time()
                    + float(dist_utils.get_p2p_wait_pull_timeout()),
                )
                self._done_sending.update(self._stage3_fold_chunk_terminals({chunk_id}))
                self._stage3_skip_head_on_cancel(chunk_id, "register")
                continue
            # A chunk's TTL is armed only once it is the lowest live chunk
            # (`_stage3_arm_next_chunk`).
            self._stage3_registered_sends[chunk_id] = _Stage3RegisteredSend(
                uuid=chunk_uuid,
                local_block_ids=scheduler_ids[page0:page1],
                num_tokens=tokens,
                expiration_time=float("inf"),
                finish_pending=record.finish_pending,
            )
            registered += 1
        # Every chunk of the job is registered or cancelled: its pack is
        # complete on the device (the job waited on the drain's pack fence,
        # or the drain synced the staging buffer).
        record.packed.update(range(k0, k0 + len(geometry)))
        if req_id in self._stage3_chunked_sends:
            self._stage3_arm_next_chunk(req_id)
            self._stage3_free_after_pack_check(req_id)
        event = {
            "event": "raiden_stage3_request_blocks_registered",
            "req_id": req_id,
            "uuid": uuid,
            "num_tokens": record.num_tokens,
            "request_pages": len(scheduler_ids),
            "owned_pages": sum(len(rows) for rows in rows_per_chunk),
            "packed": True,
            "chunk_count": len(record.chunk_ids),
            "chunk_first": k0,
            "chunk_registered": registered,
            **event_base,
        }
        logger.info("%s", json.dumps(event, sort_keys=True))

    def _stage3_drop_unpacked_chunks(self, base_req_id: str) -> int:
        """Chunk staging: the pull chunks of a chunked send still queued for
        staging rows leave the queue and count as terminal (tombstoned), so
        the base reports once its packed chunks are terminal too. Returns
        the number of chunks dropped."""
        record = self._stage3_chunked_sends.get(base_req_id)
        if record is None:
            return 0
        total = 0
        for ctl in self._stage3_packed_ctls():
            next_k = ctl.drop_pending_send(base_req_id)
            if next_k is None:
                continue
            dropped = set()
            deadline = time.time() + float(dist_utils.get_p2p_wait_pull_timeout())
            for k in range(next_k, len(record.chunk_ids)):
                chunk_id, chunk_uuid, page0, page1, tokens = (
                    self._stage3_chunk_geometry(
                        base_req_id, record.uuid, record.num_tokens, k
                    )
                )
                self._stage3_terminal_sends[chunk_id] = _Stage3RegisteredSend(
                    uuid=chunk_uuid,
                    local_block_ids=record.local_block_ids[page0:page1],
                    num_tokens=tokens,
                    expiration_time=deadline,
                )
                dropped.add(chunk_id)
            logger.warning(
                "TPURaidenConnectorWorker rank%d --> Stage-3 chunked send "
                "req_id=%s dropped its %d unpacked chunks",
                self.tp_rank,
                base_req_id,
                len(dropped),
            )
            total += len(dropped)
            if dropped:
                self._done_sending.update(self._stage3_fold_chunk_terminals(dropped))
        return total

    def _stage3_skip_head_on_cancel(self, chunk_req_id: str, source: str) -> None:
        """stage3_skip_head_drop: the consumer cancelled pull chunk c
        (``chunk_req_id``) at its registration or per the status probe;
        the send's still-unpacked chunks below c leave the queue as
        terminal, through the normal chunk-terminal path
        (`_stage3_drop_unpacked_chunks`: tombstone, fold, dequeue).

        Only a CONSUMER cancel may call this, never a TTL expiry or another
        failure: it relies on the decode skipping a head prefix of chunks
        (0..sk-1, released together when its pull starts), so a cancel of
        chunk c means every chunk below c is cancelled as well."""
        if getattr(
            self, "_stage3_chunk_staging", 0
        ) <= 0 or not _stage3_skip_head_drop(self.vllm_config):
            return
        parent = self._stage3_chunk_parent.get(chunk_req_id)
        if parent is None:
            return
        if getattr(self, "_stage3_chunk_draining", False):
            # Inside this stage's drain: never edit the queue it iterates.
            self.__dict__.setdefault("_stage3_skip_head_deferred", []).append(
                (chunk_req_id, source)
            )
            return
        base_req_id, position = parent
        record = self._stage3_chunked_sends.get(base_req_id)
        if record is None:
            return
        count = len(record.chunk_ids)
        # Tail-first staging: position k is chunk count-1-k.
        cancelled_chunk = count - 1 - position
        next_k = next(
            (
                ctl.pending_chunk_next.get(base_req_id, 0)
                for ctl in self._stage3_packed_ctls()
                if base_req_id in ctl.pending_send_ids
            ),
            None,
        )
        if next_k is None:
            return  # every chunk already packed
        # The unpacked positions next_k..count-1 are chunks
        # 0..count-1-next_k. Chunk c was packed (position < next_k), so they
        # all lie below c; the guard keeps any chunk at or above c.
        if count - 1 - next_k >= cancelled_chunk:
            return
        dropped = self._stage3_drop_unpacked_chunks(base_req_id)
        logger.info(
            "%s",
            json.dumps(
                {
                    "event": "raiden_stage3_skip_head_drop",
                    "req_id": base_req_id,
                    "cancelled_chunk": cancelled_chunk,
                    "dropped": dropped,
                    "source": source,
                    "transfer_rank": self._local_raiden_transfer_rank(),
                },
                sort_keys=True,
            ),
        )

    def _release_stage3_chunk_staged(
        self, facade: Any, reqs_to_release: Mapping[str, int]
    ) -> None:
        """Chunk staging: retires the sends the scheduler released, after
        their register jobs (keyed by their first chunk id) complete."""
        if self._stage3_register_inflight:
            self._complete_stage3_async_registrations(
                wait_for={
                    job_id
                    for job_id in self._stage3_register_inflight
                    if job_id in reqs_to_release
                    or self._stage3_chunk_parent.get(job_id, ("",))[0]
                    in reqs_to_release
                }
            )
        for req_id, uuid in reqs_to_release.items():
            self._stage3_release_chunk_staged(facade, req_id, int(uuid))

    def _stage3_release_chunk_staged(self, facade: Any, req_id: str, uuid: int) -> None:
        """Chunk staging: retires a chunked send the scheduler released
        (published ahead and not handed to a consumer), like a whole
        registration: its queued chunks leave the queue, its registered
        chunks are released and their rows returned; nothing is reported."""
        for ctl in self._stage3_packed_ctls():
            if any(
                pending_id == req_id and int(meta.uuid) == uuid
                for pending_id, meta in ctl.pending_sends
            ):
                ctl.drop_pending_send(req_id)
        record = self._stage3_chunked_sends.get(req_id)
        if record is None or record.uuid != uuid:
            return
        del self._stage3_chunked_sends[req_id]
        self._stage3_packed_finished_ahead.discard(req_id)
        for k, chunk_id in enumerate(record.chunk_ids):
            self._stage3_chunk_parent.pop(chunk_id, None)
            self._stage3_send_outcomes.pop(chunk_id, None)
            self._stage3_terminal_cleanup.pop(chunk_id, None)
            registration = self._stage3_registered_sends.pop(chunk_id, None)
            if registration is None:
                continue
            self._stage3_status_probe_next.pop(chunk_id, None)
            facade.release_request_blocks(req_id=chunk_id, uuid=registration.uuid)
            for ctl in self._stage3_packed_ctls():
                ctl.release_send_rows(chunk_id)
        logger.info(
            "%s",
            json.dumps(
                {
                    "event": "raiden_stage3_registration_released",
                    "req_id": req_id,
                    "uuid": uuid,
                    "chunk_count": len(record.chunk_ids),
                    "transfer_rank": self._local_raiden_transfer_rank(),
                },
                sort_keys=True,
            ),
        )

    def _submit_stage3_owned_split_async(
        self,
        *,
        facade: Any,
        req_id: str,
        req_meta: Any,
        scheduler_ids: tuple[int, ...],
        transfer_tags: list[str],
        lower: Any,
        chunk_tokens: int,
        block_tokens: int,
        event_fields: dict[str, Any],
    ) -> None:
        """Registers a pipeline stage's request-owned split (whole, or as
        pull chunks) on the register worker: the worker lowers and registers
        every part in order, one job per request; the completion, on the
        step thread, applies the bookkeeping the inline path does."""
        from vllm_torchtpu.distributed.kv_transfer.raiden import tags as rtags

        if self._stage3_register_inflight:
            # A replay must see its earlier registration (shadow copy-out:
            # its chunks' jobs, `_stage3_shadow_job_key`).
            self._complete_stage3_async_registrations(
                wait_for=[
                    key
                    for key in self._stage3_register_inflight
                    if key == req_id or _stage3_shadow_job_req(key) == req_id
                ]
            )
        uuid = int(req_meta.uuid)
        num_tokens = int(req_meta.num_tokens or 0)
        expiration_time = float(req_meta.expiration_time)
        registered_ahead = getattr(req_meta, "registered_ahead", False) is True
        draft_tags = [t for t in transfer_tags if rtags.is_draft_tag(t)]
        target_tags = [t for t in transfer_tags if not rtags.is_draft_tag(t)]
        chunk_ranges = _stage3_pull_chunks(num_tokens, chunk_tokens)
        # Shadow copy-out: each part's chunk index (0 for a whole split).
        part_chunk: dict[str, int] = {}
        # (part_req_id, part_uuid, tags, block_ids, tokens), in the inline
        # path's order: per chunk target then draft; whole: draft then target.
        if chunk_ranges:
            parts = []
            order = _stage3_tail_first_order(
                list(enumerate(chunk_ranges)),
                _stage3_chunk_tail_first(self.vllm_config),
            )
            for k, (tok0, tok1) in order:
                chunk_id, chunk_uuid = _stage3_pull_chunk_key(req_id, uuid, k)
                ids = scheduler_ids[tok0 // block_tokens : -(-tok1 // block_tokens)]
                for part, tags in (
                    (rtags.OWNED_TARGET_PART, target_tags),
                    (rtags.OWNED_DRAFT_PART, draft_tags),
                ):
                    part_chunk[rtags.owned_part_req_id(chunk_id, part)] = k
                    parts.append(
                        (
                            rtags.owned_part_req_id(chunk_id, part),
                            rtags.owned_part_uuid(chunk_uuid, part),
                            tags,
                            ids,
                            tok1 - tok0,
                        )
                    )
            record_ids = tuple(part[0] for part in parts)
        else:
            parts = [
                (
                    rtags.owned_part_req_id(req_id, part),
                    rtags.owned_part_uuid(uuid, part),
                    tags,
                    scheduler_ids,
                    num_tokens,
                )
                for part, tags in (
                    (rtags.OWNED_DRAFT_PART, draft_tags),
                    (rtags.OWNED_TARGET_PART, target_tags),
                )
            ]
            record_ids = (parts[1][0], parts[0][0])
        if req_id not in self._stage3_chunked_sends:
            record = _Stage3ChunkedSend(
                uuid=uuid,
                local_block_ids=scheduler_ids,
                num_tokens=num_tokens,
                chunk_ids=record_ids,
            )
            self._stage3_chunked_sends[req_id] = record
            for k, part_id in enumerate(record.chunk_ids):
                self._stage3_chunk_parent[part_id] = (req_id, k)
        queued = {
            part[0]: chunk.uuid
            for chunk in self._stage3_shadow_pending
            if chunk.req_id == req_id
            for part in chunk.todo
        }
        todo = []
        for part_id, part_uuid, tags, ids, tokens in parts:
            if part_id in queued:
                # Waiting for its shadow slot: a replay adds nothing.
                if queued[part_id] != uuid:
                    raise ValueError(
                        "Conflicting duplicate Stage-3 producer registration "
                        f"for req_id={part_id}"
                    )
                continue
            # A stage lowers every page of its layers: a part has work
            # iff the stage holds a tag of it.
            registered_ids = tuple(ids) if tags else ()
            for known, kind in (
                (self._stage3_terminal_sends.get(part_id), "replay after terminal"),
                (self._stage3_registered_sends.get(part_id), "duplicate"),
            ):
                if known is None:
                    continue
                if (
                    known.uuid != part_uuid
                    or known.local_block_ids != registered_ids
                    or known.num_tokens != tokens
                ):
                    raise ValueError(
                        f"Conflicting {kind} Stage-3 producer registration "
                        f"for req_id={part_id}"
                    )
                break
            else:
                todo.append((part_id, part_uuid, tags, registered_ids, tokens))
        if not todo:
            self._stage3_arm_next_chunk(req_id)
            return
        if self._stage3_shadow is not None:
            # Shadow copy-out: each chunk waits for its slot (or, published
            # ahead, for this step's forward), then copies and registers.
            slots = self._stage3_shadow.num_slots
            base = int(getattr(req_meta, "shadow_slot", 0) or 0)
            by_chunk: dict[int, list[Any]] = {}
            for item in todo:
                by_chunk.setdefault(part_chunk.get(item[0], 0), []).append(item)
            for k, chunk_todo in by_chunk.items():
                self._stage3_shadow_pending.append(
                    _ShadowChunk(
                        req_id=req_id,
                        uuid=uuid,
                        k=k,
                        slot=-1 if self._stage3_shadow_flat else (base + k) % slots,
                        ready=not registered_ahead,
                        todo=chunk_todo,
                        lower=lower,
                        registered_ahead=registered_ahead,
                        chunked=bool(chunk_ranges),
                        expiration_time=expiration_time,
                        event_fields=event_fields,
                    )
                )
            self._drain_stage3_shadow_pending()
            return
        work, complete = self._stage3_owned_register_job(
            facade=facade,
            req_id=req_id,
            todo=todo,
            lower=lower,
            registered_ahead=registered_ahead,
            chunked=bool(chunk_ranges),
            expiration_time=expiration_time,
            event_fields=event_fields,
        )
        self._stage3_register_inflight[req_id] = (
            self._stage3_register_executor().submit(work),
            complete,
        )
        self._stage3_register_submit_t[req_id] = time.monotonic()

    def _stage3_owned_register_job(
        self,
        *,
        facade: Any,
        req_id: str,
        todo: list[Any],
        lower: Any,
        registered_ahead: bool,
        chunked: bool,
        expiration_time: float,
        event_fields: dict[str, Any],
        fence: Any = None,
        shadow_slot: int | None = None,
        on_complete: Any = None,
    ) -> tuple[Any, Any]:
        """The register worker's job over owned-split parts ``todo`` of
        ``req_id`` and its step-thread completion. Shadow copy-out: the job
        first waits for the slot's copy (``fence``) and registers the parts
        over shadow slot ``shadow_slot`` (its tags, rows 0..n-1);
        ``on_complete`` runs first in the completion."""
        from vllm_torchtpu.distributed.kv_transfer.raiden import owned_shadow

        chunk_ranges = chunked
        unit = self._raiden_work_unit
        flat_rows = (
            int(self._stage3_shadow.rows)
            if self._stage3_shadow_flat and self._stage3_shadow is not None
            else 0
        )

        def work() -> Any:
            outcomes: list[tuple[BaseException | None, dict[str, int]]] = []
            if fence is not None:
                # The slot's copy is complete before anything can pull it.
                fence.synchronize()
            for part_id, part_uuid, tags, ids, tokens in todo:
                try:
                    spans = list(lower(tokens, ids, tags)) if tags else []
                    block_ids = list(ids)
                    if shadow_slot is not None:
                        if flat_rows:
                            # Flat slots: the plain tags, the slot's rows.
                            row0 = shadow_slot * flat_rows
                            spans = owned_shadow.remap_registrations(
                                spans, 0, row0=row0
                            )
                            block_ids = list(range(row0, row0 + len(ids)))
                        else:
                            spans = owned_shadow.remap_registrations(
                                spans, shadow_slot
                            )
                            block_ids = list(range(len(ids)))
                    with TraceAnnotation(
                        "KV_Cache_Prefill_Register_Blocks",
                        uuid=part_uuid,
                        request_id=str(part_id),
                        num_tokens=tokens,
                        num_blocks=len(ids),
                    ):
                        facade.register_request_blocks(
                            req_id=part_id,
                            uuid=part_uuid,
                            unit=unit,
                            block_ids=block_ids,
                            pool_spans=spans,
                        )
                except Exception as exc:  # pylint: disable=broad-except
                    outcomes.append((exc, {}))
                    if not _stage3_registration_cancelled(exc):
                        break
                    continue
                outcomes.append((None, {r.tag: r.declared_bytes for r in spans}))
            return outcomes

        def complete(future: Any) -> None:
            if on_complete is not None:
                on_complete()
            error = future.exception()
            outcomes = [(error, {})] if error is not None else future.result()
            record = self._stage3_chunked_sends.get(req_id)
            finish_pending = registered_ahead and not (
                record is not None and record.finished
            )
            for (part_id, part_uuid, tags, ids, tokens), (exc, declared) in zip(
                todo, outcomes
            ):
                if exc is not None:
                    if not _stage3_registration_cancelled(exc):
                        raise exc
                    self._stage3_terminal_sends[part_id] = _Stage3RegisteredSend(
                        uuid=part_uuid,
                        local_block_ids=ids,
                        num_tokens=tokens,
                        expiration_time=time.time()
                        + float(dist_utils.get_p2p_wait_pull_timeout()),
                    )
                    self._done_sending.update(
                        self._stage3_fold_chunk_terminals({part_id})
                        if part_id in self._stage3_chunk_parent
                        else {part_id}
                    )
                    logger.warning(
                        "TPURaidenConnectorWorker rank%d --> Stage-3 row-span "
                        "registration was already cancelled req_id=%s uuid=%d",
                        self.tp_rank,
                        part_id,
                        part_uuid,
                    )
                    continue
                self._stage3_registered_sends[part_id] = _Stage3RegisteredSend(
                    uuid=part_uuid,
                    local_block_ids=ids,
                    num_tokens=tokens,
                    expiration_time=(
                        float("inf")
                        if registered_ahead or chunk_ranges
                        else expiration_time
                    ),
                    finish_pending=finish_pending,
                )
                if not tags:
                    # No pages of this part on the stage: terminal now.
                    self._stage3_send_outcomes.setdefault(part_id, "done")
                logger.info(
                    "%s",
                    json.dumps(
                        {
                            "event": "raiden_stage3_request_blocks_registered",
                            "req_id": part_id,
                            "uuid": part_uuid,
                            "num_tokens": tokens,
                            "request_pages": len(ids),
                            "owned_pages": len(ids),
                            "declared_bytes": declared,
                            "async": True,
                            **event_fields,
                        },
                        sort_keys=True,
                    ),
                )
            self._stage3_arm_next_chunk(req_id)
            # pp_stage3_free_after_pack: the parts read the source blocks
            # until their terminals (nothing is packed: record.packed stays
            # empty, but for shadow copies, `on_complete`), so this reports
            # only an all-terminal split.
            self._stage3_free_after_pack_check(req_id)

        return work, complete

    def _drain_stage3_shadow_pending(self, *, after_forward: bool = False) -> None:
        """Shadow copy-out (owned_shadow_slots): frees the slots whose parts
        are all gone, then starts every queued chunk that is ready and whose
        slot is free, a request's chunks in order. ``after_forward``: every
        queued chunk's pages are written (this step's forward and drafter
        writes are enqueued, or a later step started), so the ahead
        published chunks may copy."""
        shadow = self._stage3_shadow
        if shadow is None:
            return
        pending = self._stage3_shadow_pending
        if after_forward:
            for chunk in pending:
                chunk.ready = True
        for req_id in list(self._stage3_shadow_dead):
            # Chunks registered since the decode gave the request up.
            record = self._stage3_chunked_sends.get(req_id)
            self._stage3_shadow_cancel_dead(
                req_id, record.chunk_ids if record is not None else ()
            )
        shadow.sweep(self._stage3_shadow_part_live)
        if not pending:
            if getattr(self, "_stage3_shadow_preprobe_cancel", False):
                self._drain_stage3_shadow_cancel_probe(pending)
            return
        if getattr(self, "_stage3_shadow_preprobe_cancel", False):
            self._drain_stage3_shadow_cancel_probe(pending)
        pre_cancelled = (
            getattr(self, "_stage3_shadow_pre_cancelled", None)
            if getattr(self, "_stage3_shadow_preprobe_cancel", False)
            else None
        )
        blocked: set[str] = set()
        keep: list[_ShadowChunk] = []
        window = self._stage3_shadow_req_window
        admitted: set[str] = set()
        reserve = self._stage3_shadow_open_reserve
        cap = self._stage3_shadow_req_cap
        held_by: Counter[str | None] = Counter(
            _stage3_shadow_job_req(held.key) for held in shadow.held.values()
        )
        if self._stage3_shadow_finish_order:
            # Finished requests in their finish (decode seating) order, then
            # the open ones; stable: a request's chunks stay in order.
            seq = self._stage3_shadow_finish_seq
            if len(seq) > 2 * len(self._stage3_chunked_sends) + 64:
                for req_id in [r for r in seq if r not in self._stage3_chunked_sends]:
                    del seq[req_id]
            sched = self._stage3_finish_seq_sched
            if len(sched) > 2 * len(self._stage3_chunked_sends) + 64:
                for req_id in [r for r in sched if r not in self._stage3_chunked_sends]:
                    del sched[req_id]
            for slot_map in (
                self._stage3_shadow_finish_slot,
                self._stage3_finish_slot_sched,
            ):
                if len(slot_map) > 2 * len(self._stage3_chunked_sends) + 64:
                    for req_id in [
                        r for r in slot_map if r not in self._stage3_chunked_sends
                    ]:
                        del slot_map[req_id]
            pending = sorted(
                pending,
                key=lambda c: (
                    (0, seq.get(c.req_id, 0), c.k)
                    if self._stage3_shadow_finished(c)
                    else (1, 0, 0)
                ),
            )
        elif reserve > 0:
            # owned_shadow_open_reserve: finished requests' chunks first
            # (stable: oldest first, a request's chunks in order).
            pending = sorted(pending, key=lambda c: not self._stage3_shadow_finished(c))
        lockstep = self._stage3_shadow_lockstep
        # owned_shadow_lockstep_groups: group finish rank % groups owns the
        # slots [group * per, (group + 1) * per) and stops on its own.
        groups = max(1, self._stage3_shadow_lockstep_groups) if lockstep else 1
        per = shadow.num_slots // groups
        stopped: set[int] = set()
        stopped_reason: dict[int, tuple[str, int, int, str]] = {}
        for chunk in pending:
            record = self._stage3_chunked_sends.get(chunk.req_id)
            if record is None or record.uuid != chunk.uuid:
                # Released (or retired) while queued: nothing to copy.
                continue
            if (
                pre_cancelled
                and chunk.todo
                and all(
                    (part[0], int(part[1])) in pre_cancelled
                    for part in chunk.todo
                )
            ):
                # Consumer already cancelled every part of this chunk before it
                # got a shadow slot: retire it directly with zero shadow slot,
                # zero TPU copy, zero fence, and zero register RPCs.
                self._retire_stage3_pre_cancelled_shadow_chunk(chunk)
                continue
            group = (
                self._stage3_shadow_finish_seq.get(chunk.req_id, 0) % groups
                if lockstep
                else 0
            )
            if lockstep and (group in stopped or not record.finished):
                # owned_shadow_lockstep: an open request's chunks wait for
                # its finish; after a chunk that cannot start, every later
                # one (of its group).
                if group not in stopped_reason and not record.finished:
                    stopped_reason[group] = (
                        chunk.req_id,
                        int(chunk.uuid),
                        int(chunk.k),
                        "open_unfin",
                    )
                if self._stage3_shadow_flat:
                    chunk.slot = -1
                keep.append(chunk)
                continue
            if lockstep and not self._stage3_shadow_flat:
                base_slot = self._stage3_shadow_finish_slot.get(chunk.req_id)
                if base_slot is not None:
                    chunk.slot = group * per + ((base_slot % per + chunk.k) % per)
                else:
                    chunk.slot = group * per + (
                        chunk.slot % per if chunk.slot >= 0 else chunk.k % per
                    )
            if window > 0 and chunk.req_id not in admitted:
                if len(admitted) < window:
                    admitted.add(chunk.req_id)
                else:
                    # owned_shadow_req_window: a younger request waits until
                    # an older one has started all of its chunks.
                    blocked.add(chunk.req_id)
            if self._stage3_shadow_flat and chunk.req_id not in blocked:
                # Any free slot (of its lockstep group), oldest queued
                # chunk first.
                free = (
                    shadow.first_free(group * per, (group + 1) * per)
                    if groups > 1
                    else shadow.first_free()
                )
                if (
                    free is not None
                    and not lockstep
                    and reserve > 0
                    and not record.finished
                    and shadow.num_free() <= reserve
                ):
                    # An open request: the decode cannot pull it yet.
                    free = None
                if (
                    free is not None
                    and not lockstep
                    and cap > 0
                    and held_by[chunk.req_id] >= cap
                ):
                    free = None  # owned_shadow_req_cap
                chunk.slot = -1 if free is None else free
            if (
                chunk.req_id in blocked
                or not chunk.ready
                or chunk.slot < 0
                or not shadow.is_free(chunk.slot)
            ):
                if group not in stopped_reason:
                    if chunk.req_id in blocked:
                        reason = "req_blocked"
                    elif not chunk.ready:
                        reason = "not_ready"
                    elif chunk.slot < 0:
                        reason = "no_free_slot"
                    else:
                        reason = "slot_busy"
                    stopped_reason[group] = (
                        chunk.req_id,
                        int(chunk.uuid),
                        int(chunk.k),
                        reason,
                    )
                blocked.add(chunk.req_id)
                if lockstep:
                    stopped.add(group)
                if self._stage3_shadow_flat:
                    chunk.slot = -1
                keep.append(chunk)
                continue
            self._start_stage3_shadow_chunk(chunk)
            held_by[chunk.req_id] += 1
        self._stage3_shadow_pending = keep
        self._stage3_shadow_last_stop = stopped_reason

    def _drain_stage3_shadow_cancel_probe(
        self, pending: Sequence[_ShadowChunk]
    ) -> None:
        """Async pre-pack cancel probe for shadow-queued chunks: harvests any
        finished local controller status probe and launches at most one batched
        ``get_request_block_status`` call every 50 ms for finished queued chunks.
        Only status == _STAGE3_REGISTRY_STATUS_CANCELLED (4) is recorded."""
        now = time.monotonic()
        pre_cancelled: set[tuple[str, int]] = self.__dict__.setdefault(
            "_stage3_shadow_pre_cancelled", set()
        )
        stats = self.__dict__.setdefault(
            "_stage3_shadow_preprobe_stats", [0, 0, 0, now]
        )
        job = getattr(self, "_stage3_shadow_preprobe_job", None)
        if job is not None:
            future, job_keys = job
            if future.done():
                self._stage3_shadow_preprobe_job = None
                try:
                    statuses = future.result()
                    if len(statuses) != len(job_keys):
                        raise RuntimeError(
                            f"{len(statuses)} statuses for {len(job_keys)} keys"
                        )
                except Exception as exc:  # pylint: disable=broad-except
                    logger.warning(
                        "Stage-3 shadow pre-pack cancel probe failed for %d keys: %s",
                        len(job_keys),
                        exc,
                    )
                else:
                    for key, status in zip(job_keys, statuses):
                        if status == _STAGE3_REGISTRY_STATUS_CANCELLED:
                            pre_cancelled.add(key)
        if not pending:
            if len(pre_cancelled) > 256:
                pre_cancelled.clear()
        else:
            if len(pre_cancelled) > 1024:
                live_keys = {
                    (str(part[0]), int(part[1]))
                    for chunk in pending
                    for part in chunk.todo
                }
                inflight_job = getattr(self, "_stage3_shadow_preprobe_job", None)
                if inflight_job is not None:
                    live_keys.update(inflight_job[1])
                pre_cancelled.intersection_update(live_keys)
            if (
                getattr(self, "_stage3_shadow_preprobe_job", None) is None
                and now - getattr(self, "_stage3_shadow_preprobe_last_t", 0.0) >= 0.05
            ):
                keys: list[tuple[str, int]] = []
                seen: set[tuple[str, int]] = set()
                for chunk in pending:
                    record = self._stage3_chunked_sends.get(chunk.req_id)
                    if record is None or record.uuid != chunk.uuid or not record.finished:
                        continue
                    for part in chunk.todo:
                        key = (str(part[0]), int(part[1]))
                        if key in pre_cancelled or key in seen:
                            continue
                        seen.add(key)
                        keys.append(key)
                        if len(keys) >= 256:
                            break
                    if len(keys) >= 256:
                        break
                if keys:
                    try:
                        facade, _ = self._require_stage3_controller()
                    except Exception:  # pylint: disable=broad-except
                        facade = None
                    probe = (
                        getattr(facade, "get_request_block_status", None)
                        if facade is not None
                        else None
                    )
                    if probe is not None:
                        self._stage3_shadow_preprobe_last_t = now
                        stats[0] += 1
                        stats[1] += len(keys)
                        self._stage3_shadow_preprobe_job = (
                            self._stage3_preprobe_executor().submit(
                                lambda probe=probe, keys=keys: [
                                    int(s) for s in probe(keys)
                                ]
                            ),
                            keys,
                        )
        if now - stats[3] >= 30.0 and (stats[0] > 0 or stats[2] > 0):
            logger.info(
                "Stage-3 shadow pre-pack cancel probe rank=%d: "
                "probes=%d keys=%d skipped_chunks=%d cached_cancelled=%d",
                int(self._local_raiden_transfer_rank()),
                stats[0],
                stats[1],
                stats[2],
                len(pre_cancelled),
            )
            stats[0] = 0
            stats[1] = 0
            stats[2] = 0
            stats[3] = now

    def _retire_stage3_pre_cancelled_shadow_chunk(
        self, chunk: _ShadowChunk
    ) -> None:
        """Retires a queued shadow chunk whose every part was already cancelled
        by the consumer, mirroring the register-time ``already cancelled``
        terminal path without allocating a shadow slot or copying on TPU."""
        pre_cancelled = getattr(self, "_stage3_shadow_pre_cancelled", None)
        exp = time.time() + float(dist_utils.get_p2p_wait_pull_timeout())
        for part_id, part_uuid, _tags, ids, tokens in chunk.todo:
            if pre_cancelled is not None:
                pre_cancelled.discard((str(part_id), int(part_uuid)))
            self._stage3_terminal_sends[part_id] = _Stage3RegisteredSend(
                uuid=part_uuid,
                local_block_ids=ids,
                num_tokens=tokens,
                expiration_time=exp,
            )
            self._done_sending.update(
                self._stage3_fold_chunk_terminals({part_id})
                if part_id in self._stage3_chunk_parent
                else {part_id}
            )
        self._stage3_arm_next_chunk(chunk.req_id)
        self._stage3_free_after_pack_check(chunk.req_id)
        stats = getattr(self, "_stage3_shadow_preprobe_stats", None)
        if stats is not None:
            stats[2] += 1

    def _stage3_shadow_finished(self, chunk: _ShadowChunk) -> bool:
        record = self._stage3_chunked_sends.get(chunk.req_id)
        return record is not None and record.finished

    def _stage3_shadow_mark_dead(self, part_id: str, final: bool = False) -> None:
        """owned_shadow_flat: the decode cancelled ``part_id`` (it gave up
        the pull): cancels its request's later registered chunks now and
        marks the request so its queued chunks cancel once registered.

        When the cancel can still be a head prefix skip whose lower cancels
        this rank has not probed yet, the verdict waits for those parts'
        next probe (`_stage3_resolve_pending_verdicts`); ``final`` is that
        re-evaluation."""
        if not self._stage3_shadow_flat or self._stage3_shadow is None:
            return
        parent = self._stage3_chunk_parent.get(part_id)
        if parent is None:
            return
        if self._stage3_chunk_skipped_by_consumer(part_id):
            # A consumer cancel of a chunk below one it already pulled is a
            # prefix-hit skip (the decode cancels its head chunks when its
            # pull starts), not a give-up: the request stays live.
            return
        if self._stage3_chunk_head_prefix_cancel(part_id):
            # Nothing pulled yet and every registered chunk below this one is
            # cancelled too: the decode's prefix skip released its head
            # chunks when its pull started (before it pulls any chunk), not a
            # give-up. A real give-up also cancels the keys of the chunks not
            # registered yet, so they tombstone at their registration
            # ("already cancelled") and free their slots without the cascade.
            return
        if not final:
            unknown = self._stage3_head_prefix_unknown_parts(part_id)
            if unknown:
                pending = self.__dict__.setdefault("_stage3_verdict_pending", {})
                pending[part_id] = set(unknown)
                self.__dict__.setdefault("_stage3_verdict_since", {})[
                    part_id
                ] = time.monotonic()
                for lower in unknown:
                    self._stage3_status_probe_next[lower] = 0.0
                self._stage3_verdict_deferred_count = (
                    getattr(self, "_stage3_verdict_deferred_count", 0) + 1
                )
                logger.info(
                    "%s",
                    json.dumps(
                        {
                            "event": "raiden_stage3_verdict_deferred",
                            "req_id": part_id,
                            "unknown_parts": len(unknown),
                            "deferred_count": self._stage3_verdict_deferred_count,
                            "transfer_rank": self._local_raiden_transfer_rank(),
                        },
                        sort_keys=True,
                    ),
                )
                return
        self._stage3_shadow_dead.add(parent[0])
        facade, _ = self._require_stage3_controller()
        self._stage3_cancel_later_chunks(facade, part_id)

    def _stage3_shadow_cancel_dead(self, req_id: str, part_ids: Any) -> None:
        """Cancels the just registered ``part_ids`` of a request the decode
        gave up (`_stage3_shadow_mark_dead`)."""
        if req_id not in self._stage3_shadow_dead:
            return
        if req_id not in self._stage3_chunked_sends:
            self._stage3_shadow_dead.discard(req_id)
            self._stage3_shadow_dead_tried = {
                p for p in self._stage3_shadow_dead_tried
                if self._stage3_chunk_parent.get(p, ("",))[0] != req_id
            }
            return
        facade = None
        for part_id in part_ids:
            registration = self._stage3_registered_sends.get(part_id)
            if (
                registration is None
                or part_id in self._stage3_send_outcomes
                or part_id in self._stage3_terminal_cleanup
                or part_id in self._stage3_shadow_dead_tried
            ):
                continue
            # One attempt: a claimed part runs to its terminal.
            self._stage3_shadow_dead_tried.add(part_id)
            if facade is None:
                facade, _ = self._require_stage3_controller()
            if facade.cancel_request_blocks_if_unclaimed(
                req_id=part_id, uuid=registration.uuid
            ):
                self._stage3_send_outcomes[part_id] = "cancelled"

    def _stage3_shadow_part_live(self, part_id: str) -> bool:
        """Whether a shadow slot's part may still be read by the decode: it
        is registered and neither done nor cancelled. A cancelled part (the
        registry probe saw the decode cancel it unclaimed, so nothing reads
        it) or a done one frees its slot now rather than when the request is
        released (up to p2p_wait_pull_timeout later). A failed part keeps its
        slot until its terminal cleanup retires the registration."""
        return part_id in self._stage3_registered_sends and (
            self._stage3_send_outcomes.get(part_id) not in ("done", "cancelled")
        )

    def _start_stage3_shadow_chunk(self, chunk: _ShadowChunk) -> None:
        """Copies a chunk's live pages into its free shadow slot (one
        program over every array of the stage), fences the copy, and submits
        its parts' registration over the slot to the register worker."""
        shadow = self._stage3_shadow
        facade, _ = self._require_stage3_controller()
        key = _stage3_shadow_job_key(chunk.req_id, chunk.k)
        ids = next((tuple(part[3]) for part in chunk.todo if part[3]), ())
        fence = None
        slot: int | None = None
        if ids:
            slot = chunk.slot
            groups = (
                max(1, self._stage3_shadow_lockstep_groups)
                if self._stage3_shadow_lockstep
                else 1
            )
            group = (
                self._stage3_shadow_finish_seq.get(chunk.req_id, 0) % groups
                if self._stage3_shadow_lockstep
                else 0
            )
            shadow.take(
                slot,
                key,
                [part[0] for part in chunk.todo],
                uuid=int(chunk.uuid),
                group=group,
                k=int(chunk.k),
            )
            arrays = []
            if self._stage3_shadow_gather is not None:
                arrays = list(self._stage3_shadow_gather.copy(slot, ids))
            if getattr(self, "_stage3_target_packed", None) is not None:
                # stage3_target_packed: the target pages into the slot's
                # bytes rows (flat slot rows, as the registration's).
                row0 = slot * shadow.rows
                self._stage3_target_packed.pack(
                    list(ids), list(range(row0, row0 + len(ids)))
                )
                arrays.append(self._stage3_target_packed.tensor)
            synchronize_tensors(arrays, wait=False)
            fence = record_fence_event()
        record = self._stage3_chunked_sends.get(chunk.req_id)
        part_ids = {part[0] for part in chunk.todo}

        def on_complete() -> None:
            if slot is not None:
                shadow.registered(slot, key)
            # The parts read the shadow slot, no longer the source blocks
            # (pp_stage3_free_after_pack).
            if record is not None and ids:
                record.packed.update(
                    pos for pos, cid in enumerate(record.chunk_ids) if cid in part_ids
                )

        work, complete = self._stage3_owned_register_job(
            facade=facade,
            req_id=chunk.req_id,
            todo=chunk.todo,
            lower=chunk.lower,
            registered_ahead=chunk.registered_ahead,
            chunked=chunk.chunked,
            expiration_time=chunk.expiration_time,
            event_fields=dict(chunk.event_fields, shadow_slot=chunk.slot),
            fence=fence,
            shadow_slot=slot,
            on_complete=on_complete,
        )
        self._stage3_register_inflight[key] = (
            self._stage3_register_executor().submit(work),
            complete,
        )
        self._stage3_register_submit_t[key] = time.monotonic()

    def _stage3_register_executor(self) -> Any:
        if self._stage3_register_pool is None:
            from concurrent.futures import ThreadPoolExecutor

            self._stage3_register_pool = ThreadPoolExecutor(
                max_workers=max(1, int(self._stage3_register_workers)),
                thread_name_prefix="stage3-register",
            )
        return self._stage3_register_pool

    def _stage3_preprobe_executor(self) -> Any:
        """Dedicated 1-thread executor for pre-pack cancel status probes so
        batched get_request_block_status RPCs never queue behind slow
        register_request_blocks bursts."""
        pool = getattr(self, "_stage3_preprobe_pool", None)
        if pool is None:
            from concurrent.futures import ThreadPoolExecutor

            pool = ThreadPoolExecutor(
                max_workers=1,
                thread_name_prefix="stage3-preprobe",
            )
            self._stage3_preprobe_pool = pool
        return pool

    def _complete_stage3_async_registrations(self, *, wait_for: Any = ()) -> None:
        """Applies the bookkeeping of finished worker registrations.

        Non-blocking polls (``wait_for`` empty) drain every completed future
        out of order so one slow registration RPC cannot head-of-line block
        dozens of already-finished chunks from releasing their source blocks.
        When ``wait_for`` is non-empty, every requested id is awaited and
        completed (along with any already-done registrations)."""
        inflight = self._stage3_register_inflight
        wanted = {req_id for req_id in wait_for if req_id in inflight}
        # First pass: drain every already-done future without blocking.
        done_keys = [
            req_id for req_id, (future, _) in inflight.items() if future.done()
        ]
        for req_id in done_keys:
            future, complete = inflight.pop(req_id)
            wanted.discard(req_id)
            self._note_stage3_register_lag(req_id)
            complete(future)
        # Second pass: block only for explicitly requested ids.
        while wanted:
            req_id = next(iter(wanted))
            entry = inflight.pop(req_id, None)
            wanted.discard(req_id)
            if entry is None:
                continue
            future, complete = entry
            future.exception()  # blocks until done
            self._note_stage3_register_lag(req_id)
            complete(future)

    def _stage3_hold_dump(self) -> None:
        """stage3_hold_dump_s: logs what pins this producer worker's source
        blocks: chunked sends (pinned unless freed after pack) and their
        chunks by state (terminal, packed, registered, waiting for a shadow
        slot), the held shadow slots, the live registrations by outcome and
        the unreported registered sends."""
        now = time.monotonic()
        if now - self._hold_dump_t < self._hold_dump_s:
            return
        self._hold_dump_t = now
        records = self._stage3_chunked_sends
        pinned = [r for r in records.values() if not r.freed_after_pack]
        chunks = sum(len(r.chunk_ids) for r in records.values())
        terminal = sum(len(r.terminal) for r in records.values())
        packed = sum(len(r.packed - r.terminal) for r in records.values())
        registered = sum(
            1
            for r in records.values()
            for cid in r.chunk_ids
            if cid in self._stage3_registered_sends
        )
        untouched = sum(
            1
            for r in records.values()
            if not r.terminal and not any(
                cid in self._stage3_registered_sends for cid in r.chunk_ids
            )
        )
        pending = self._stage3_shadow_pending
        shadow = self._stage3_shadow
        held = shadow.held if shadow is not None else {}
        outcomes = Counter(
            self._stage3_send_outcomes.get(part_id, "live")
            for part_id in self._stage3_registered_sends
        )
        whole = [
            rid
            for rid in self._stage3_registered_sends
            if rid not in self._stage3_chunk_parent
        ]
        logger.info(
            "Stage-3 holddump worker rank=%d: chunked=%d pinned=%d "
            "pinned_blocks=%d untouched=%d chunks=%d terminal=%d packed=%d "
            "registered=%d wait_slot=%d (reqs %d) slots_held=%d registering=%d "
            "inflight=%d whole_regs=%d whole_blocks=%d outcomes=%s",
            int(self._local_raiden_transfer_rank()),
            len(records),
            len(pinned),
            sum(len(r.local_block_ids) for r in pinned),
            untouched,
            chunks,
            terminal,
            packed,
            registered,
            len(pending),
            len({chunk.req_id for chunk in pending}),
            len(held),
            sum(1 for h in held.values() if h.registering),
            len(self._stage3_register_inflight),
            len(whole),
            sum(
                len(self._stage3_registered_sends[rid].local_block_ids)
                for rid in whole
            ),
            dict(outcomes),
        )
        if shadow is not None and (held or pending):
            groups = (
                max(1, self._stage3_shadow_lockstep_groups)
                if self._stage3_shadow_lockstep
                else 1
            )
            per = max(1, shadow.num_slots // groups)
            group_held = [0] * groups
            oldest_slot = -1
            oldest_held_item = None
            oldest_held_age = -1.0
            for s, item in held.items():
                g = s // per if groups > 1 else 0
                if 0 <= g < groups:
                    group_held[g] += 1
                age = max(0.0, now - getattr(item, "taken_t", now))
                if age > oldest_held_age:
                    oldest_held_age = age
                    oldest_slot = s
                    oldest_held_item = item
            oldest_held_desc = (
                f"req={_stage3_shadow_job_req(oldest_held_item.key)} "
                f"uuid={getattr(oldest_held_item, 'uuid', 0)} "
                f"k={getattr(oldest_held_item, 'k', -1)} "
                f"g={getattr(oldest_held_item, 'group', 0)} "
                f"slot={oldest_slot} age={oldest_held_age:.2f}s "
                f"reg={int(oldest_held_item.registering)}"
                if oldest_held_item is not None
                else "-"
            )
            if pending:
                waits = sorted(
                    max(0.0, now - getattr(c, "enqueued_t", now)) for c in pending
                )
                p50_w = waits[len(waits) // 2]
                oldest_c = min(
                    pending, key=lambda c: getattr(c, "enqueued_t", now)
                )
                oldest_g = (
                    self._stage3_shadow_finish_seq.get(oldest_c.req_id, 0) % groups
                    if self._stage3_shadow_lockstep
                    else 0
                )
                wait_desc = (
                    f"n={len(pending)} p50={p50_w:.2f}s max={waits[-1]:.2f}s "
                    f"oldest=(req={oldest_c.req_id} uuid={int(oldest_c.uuid)} "
                    f"k={int(oldest_c.k)} g={oldest_g})"
                )
            else:
                wait_desc = "n=0"
            last_stop = getattr(self, "_stage3_shadow_last_stop", None) or {}
            stop_desc = (
                " ".join(
                    f"g{g}:{reason}(req={rid},uuid={uid},k={k})"
                    for g, (rid, uid, k, reason) in sorted(last_stop.items())
                )
                or "-"
            )
            logger.info(
                "Stage-3 holddump detail worker rank=%d groups=%d: "
                "oldest_held=(%s) | wait=(%s) | group_held=%s | stopped=%s",
                int(self._local_raiden_transfer_rank()),
                groups,
                oldest_held_desc,
                wait_desc,
                group_held,
                stop_desc,
            )

    def _note_stage3_register_lag(self, req_id: str) -> None:
        """Records one completed worker registration's submit-to-apply wait;
        every _STAGE3_REGISTER_LAG_LOG_S logs the window's count, mean and
        max wait and the registrations still in flight (oldest age)."""
        submitted = self._stage3_register_submit_t.pop(req_id, None)
        now = time.monotonic()
        lag = self._stage3_register_lag
        if submitted is not None:
            wait = now - submitted
            lag[0] += 1
            lag[1] += wait
            lag[2] = max(lag[2], wait)
        if now - lag[3] < _STAGE3_REGISTER_LAG_LOG_S or not lag[0]:
            return
        oldest = min(self._stage3_register_submit_t.values(), default=now)
        logger.info(
            "Stage-3 register workers=%d: %d done, wait mean %.3f s max %.3f s; "
            "%d in flight, oldest %.3f s",
            int(self._stage3_register_workers),
            lag[0],
            lag[1] / lag[0],
            lag[2],
            len(self._stage3_register_submit_t),
            now - oldest,
        )
        self._stage3_register_lag = [0, 0.0, 0.0, now]

    def _stage3_packed_reclaim_delay_s(self) -> float:
        return float(dist_utils.get_raiden_registry_ttl_s()) + float(
            dist_utils.get_p2p_wait_pull_timeout()
        )

    def _drain_stage3_packed_pending_loads(
        self,
        *,
        finished_req_ids: set[str] | None = None,
    ) -> set[str]:
        packed = self._stage3_packed
        if self.is_producer or packed is None:
            return set()
        if self._stage3_pull_park_exempt and (
            not self._stage3_sharded_consumer() or self.tp_rank == 0
        ):
            # Due parked chunks are older than every queued chunk: they take
            # the freed budget first (no starvation behind the queue).
            self._stage3_readmit_parked_chunks(time.time())
        tp_group = self._stage3_tp_group() if self._stage3_sharded_consumer() else None
        reclaim_delay_s = self._stage3_packed_reclaim_delay_s()
        aborted_req_ids = (
            set(finished_req_ids or ()) | self._stage3_finished_loads_pending_cleanup
        )

        def _on_drop(
            req_id: str, req_meta: _Stage3LoadMeta, synchronous: bool, is_aborted: bool
        ) -> None:
            self._stage3_submitted_load_metas.pop(req_id, None)
            bypass_counts = self.__dict__.get("_stage3_head_bypass_counts")
            if bypass_counts is not None:
                bypass_counts.pop(req_id, None)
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

        def _on_dispatch(
            req_id: str,
            req_meta: _Stage3LoadMeta,
            dst_rows: list[int],
            synchronous: bool,
        ) -> None:
            _, dst_controller_address = self._require_stage3_controller()
            if req_id in self._stage3_load_chunk_parent:
                self._stage3_chunk_inflight[req_id] = (
                    self._stage3_chunk_address(req_id),
                    self._stage3_chunk_cost(len(dst_rows)),
                )
            self._dispatch_one_stage3_load(
                destination_req_id=req_id,
                req_meta=req_meta,
                dst_transfer_blocks=dst_rows,
                dst_controller_address=dst_controller_address,
                tp_group=tp_group,
                synchronous=synchronous,
            )

        fast_lane_bytes = (
            max(0, int(tpu_envs.TPU_RAIDEN_STAGE3_SHORT_TAIL_FAST_LANE_MIB or 0))
            << 20
        )
        fast_lane_max_bypass = max(
            0, int(tpu_envs.TPU_RAIDEN_STAGE3_FAST_LANE_MAX_BYPASS or 0)
        )
        fast_lane_max_rows = 0
        if fast_lane_bytes > 0 and self._stage3_load_chunk_parent:
            one_block_bytes = max(self._stage3_chunk_cost(1), 1)
            fast_lane_max_rows = fast_lane_bytes // one_block_bytes

        return packed.drain_pending_loads(
            tp_group=tp_group,
            tp_rank=self.tp_rank,
            aborted_req_ids=aborted_req_ids,
            load_block_ids=self._load_block_ids,
            reclaim_delay_s=reclaim_delay_s,
            on_drop=_on_drop,
            on_dispatch=_on_dispatch,
            admit=self._stage3_chunk_admitter()
            if self._stage3_load_chunk_parent
            else None,
            fast_lane_max_rows=fast_lane_max_rows,
            fast_lane_max_bypass=fast_lane_max_bypass,
        )

    def overlap_stage3_load_drain(self, finished_req_ids: set[str] | None) -> None:
        """Drains the packed or request-owned Stage-3 load queue while the
        device runs.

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
            or not dist_utils.get_stage3_overlap_load_drain_enabled()
        ):
            return
        if self._stage3_packed is not None:
            self._drain_stage3_packed_pending_loads(
                finished_req_ids=finished_req_ids
            )
            self._stage3_load_drained_this_step = True
            return
        if getattr(self, "_stage3_tp_submits", None):
            self._drain_stage3_submit_outcomes()
        stride = max(1, int(getattr(self, "_stage3_drain_stride", 1) or 1))
        step_num = int(getattr(self, "_stage3_drain_step_counter", 0))
        self._stage3_drain_step_counter = step_num + 1
        grew = bool(getattr(self, "_stage3_owned_queue_grew_this_step", False))
        self._stage3_owned_queue_grew_this_step = False
        if getattr(self, "_stage3_owned_chunk_queue", None) or (
            getattr(self, "_stage3_pull_park_exempt", False)
            and getattr(self, "_stage3_pending_submits", None)
        ):
            if (
                stride <= 1
                or grew
                or bool(finished_req_ids)
                or (step_num % stride == 0)
            ):
                self._pump_stage3_owned_chunks()
        self._stage3_owned_pumped_this_step = True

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
        if self._stage3_packed is not None:
            self._stage3_packed.mark_local_retired(req_id)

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

    def _stage3_arm_next_chunk(self, base_req_id: str) -> None:
        """Starts the TTL of a chunked send's lowest live chunk (chained
        TTL: a long request is not expired for being long)."""
        record = self._stage3_chunked_sends.get(base_req_id)
        if record is None:
            return
        for k, chunk_id in enumerate(record.chunk_ids):
            if k in record.terminal:
                continue
            registration = self._stage3_registered_sends.get(chunk_id)
            if registration is None:
                continue
            if (
                not registration.finish_pending
                and registration.expiration_time == float("inf")
            ):
                expiration_time = time.time() + float(
                    dist_utils.get_p2p_wait_pull_timeout()
                )
                if record.deadline != float("inf"):
                    # Chunk staging, first arm: no TTL restart at a late
                    # registration (a stage registering a send its consumer
                    # already gave up on would hold it a whole TTL).
                    expiration_time = record.deadline
                    record.deadline = float("inf")
                self._stage3_registered_sends[chunk_id] = dataclasses.replace(
                    registration, expiration_time=expiration_time
                )
            return

    def _stage3_free_after_pack_check(self, base_req_id: str) -> None:
        """pp_stage3_free_after_pack: reports a finished chunked send once
        none of its chunks still has to read the source blocks (each is
        packed, its pack complete, or terminal). Its chunks keep their
        staging rows and registrations until their terminals, whose
        all-terminal report `get_finished` deduplicates
        (`_stage3_reported_sends`)."""
        if not getattr(self, "_stage3_free_after_pack", False):
            return
        record = self._stage3_chunked_sends.get(base_req_id)
        if record is None or record.freed_after_pack or record.finish_pending:
            # Published ahead: vLLM frees the blocks of a finished request
            # only; the finish re-checks.
            return
        count = len(record.chunk_ids)
        if len(record.terminal) == count or any(
            k not in record.packed and k not in record.terminal for k in range(count)
        ):
            return
        record.freed_after_pack = True
        self._done_sending.add(base_req_id)
        self._stage3_log_freed_after_pack(base_req_id, record.uuid)

    def _stage3_free_after_pack_whole(self, req_id: str) -> None:
        """pp_stage3_free_after_pack, a one-registration packed send: its
        registration completed after its pack, and the scheduler finished
        it; it is reported now (its terminal's report is deduplicated)."""
        if not getattr(self, "_stage3_free_after_pack", False):
            return
        registration = self._stage3_registered_sends.get(req_id)
        if registration is None or registration.finish_pending:
            return
        self._done_sending.add(req_id)
        self._stage3_log_freed_after_pack(req_id, registration.uuid)

    def _stage3_log_freed_after_pack(self, req_id: str, uuid: int) -> None:
        logger.info(
            "%s",
            json.dumps(
                {
                    "event": "raiden_stage3_send_freed_after_pack",
                    "req_id": req_id,
                    "uuid": uuid,
                    "transfer_rank": self._local_raiden_transfer_rank(),
                },
                sort_keys=True,
            ),
        )

    def _stage3_fold_chunk_terminals(self, terminal_req_ids: Any) -> set[str]:
        """Maps terminal registrations to the requests to report: a pull
        chunk's terminal only counts towards its base request, which is
        reported once every one of its chunks is terminal."""
        if not self._stage3_chunk_parent:
            return set(terminal_req_ids)
        reported: set[str] = set()
        for req_id in terminal_req_ids:
            parent = self._stage3_chunk_parent.get(req_id)
            if parent is None:
                reported.add(req_id)
                continue
            base_req_id, k = parent
            record = self._stage3_chunked_sends.get(base_req_id)
            if record is None:
                continue
            record.terminal.add(k)
            if len(record.terminal) < len(record.chunk_ids):
                self._stage3_arm_next_chunk(base_req_id)
                # A chunk dropped unpacked (or cancelled) no longer reads
                # the source blocks.
                self._stage3_free_after_pack_check(base_req_id)
                continue
            del self._stage3_chunked_sends[base_req_id]
            for chunk_id in record.chunk_ids:
                self._stage3_chunk_parent.pop(chunk_id, None)
            # The base's tombstone recognises a replayed send of it.
            self._stage3_terminal_sends[base_req_id] = _Stage3RegisteredSend(
                uuid=record.uuid,
                local_block_ids=record.local_block_ids,
                num_tokens=record.num_tokens,
                expiration_time=time.time()
                + float(dist_utils.get_p2p_wait_pull_timeout()),
            )
            reported.add(base_req_id)
            logger.info(
                "%s",
                json.dumps(
                    {
                        "event": "raiden_stage3_chunked_send_terminal",
                        "req_id": base_req_id,
                        "uuid": record.uuid,
                        "num_tokens": record.num_tokens,
                        "chunk_count": len(record.chunk_ids),
                        "transfer_rank": self._local_raiden_transfer_rank(),
                    },
                    sort_keys=True,
                ),
            )
        return reported

    def _stage3_cancel_later_chunks(self, facade: Any, chunk_req_id: str) -> None:
        """A chunk expired unclaimed: cancels the later chunks of its request
        that are still unclaimed (the backstop stays one TTL).

        Not when the consumer already pulled a later chunk: it is actively
        pulling the request and left this chunk unclaimed on purpose (a
        decode prefix hit skips the head chunks and cancels them itself). A
        later chunk it has not claimed yet (e.g. registered late on this
        stage) is still live and must not be cancelled; a truly abandoned
        later chunk keeps its own chained TTL."""
        base_req_id, k = self._stage3_chunk_parent[chunk_req_id]
        record = self._stage3_chunked_sends.get(base_req_id)
        if record is None:
            return
        if self._stage3_chunk_skipped_by_consumer(chunk_req_id):
            return
        for later_id in record.chunk_ids[k + 1 :]:
            registration = self._stage3_registered_sends.get(later_id)
            if (
                registration is None
                or later_id in self._stage3_send_outcomes
                or later_id in self._stage3_terminal_cleanup
            ):
                continue
            if facade.cancel_request_blocks_if_unclaimed(
                req_id=later_id, uuid=registration.uuid
            ):
                self._stage3_send_outcomes[later_id] = "cancelled"

    def _stage3_note_chunk_pulled(self, req_id: str) -> None:
        """Records a native (consumer-pulled) completion of a pull chunk on
        its request (`_Stage3ChunkedSend.pulled`)."""
        from vllm_torchtpu.distributed.kv_transfer.raiden import tags as rtags

        if req_id.endswith(".own-" + rtags.OWNED_DRAFT_PART):
            # The draft part completes on its own: on a stage without draft
            # layers it registers no bytes and reports done at once, before
            # any consumer pull. Only the target part marks a pull.
            return
        parent = self._stage3_chunk_parent.get(req_id)
        if parent is None:
            return
        record = self._stage3_chunked_sends.get(parent[0])
        index = _stage3_chunk_token_index(parent[0], req_id)
        if record is not None and index is not None:
            record.pulled.add(index)

    def _stage3_chunk_skipped_by_consumer(self, chunk_req_id: str) -> bool:
        """True when the consumer already pulled a chunk of the same request
        later in token order than ``chunk_req_id``: it is actively pulling
        the request, so this chunk was skipped on purpose (prefix hit)."""
        parent = self._stage3_chunk_parent.get(chunk_req_id)
        if parent is None:
            return False
        record = self._stage3_chunked_sends.get(parent[0])
        index = _stage3_chunk_token_index(parent[0], chunk_req_id)
        if record is None or index is None:
            return False
        return any(pulled > index for pulled in record.pulled)

    def _stage3_chunk_head_prefix_cancel(self, chunk_req_id: str) -> bool:
        """True when a consumer cancel of ``chunk_req_id`` reads as a head
        prefix skip: no chunk of its request is pulled yet, it is not the
        request's last chunk (a suffix pull always takes the last chunk; a
        full local hit or a give-up cancels it too), and every registered
        part of every chunk below it is cancelled or terminal."""
        return self._stage3_head_prefix_unknown_parts(chunk_req_id) == []

    def _stage3_head_prefix_unknown_parts(self, chunk_req_id: str) -> list[str] | None:
        """None when a cancel of ``chunk_req_id`` cannot be a head prefix
        skip (a chunk is pulled, it is the last chunk, or no record);
        otherwise the registered parts of the chunks below it that are not
        (yet) seen cancelled or terminal. Each registration is probed on its
        own schedule, so the decode's head cancels can be seen over several
        probe batches: an empty list is a skip, a non-empty one is unknown
        until those parts are probed again."""
        parent = self._stage3_chunk_parent.get(chunk_req_id)
        if parent is None:
            return None
        record = self._stage3_chunked_sends.get(parent[0])
        index = _stage3_chunk_token_index(parent[0], chunk_req_id)
        if record is None or index is None or record.pulled:
            return None
        indices = [
            _stage3_chunk_token_index(parent[0], chunk_id)
            for chunk_id in record.chunk_ids
        ]
        if index >= max((k for k in indices if k is not None), default=0):
            return None
        unknown: list[str] = []
        for chunk_id in record.chunk_ids:
            k = _stage3_chunk_token_index(parent[0], chunk_id)
            if k is None or k >= index:
                continue
            for part_id in (chunk_id, chunk_id + ".own-t", chunk_id + ".own-d"):
                if part_id not in self._stage3_registered_sends:
                    continue
                # "done" here is a part that completed without a pull (an
                # empty draft part); a pulled target part fails the
                # `record.pulled` test above.
                if (
                    self._stage3_send_outcomes.get(part_id)
                    not in ("cancelled", "done")
                    and part_id not in self._stage3_terminal_cleanup
                ):
                    unknown.append(part_id)
        return unknown

    def _stage3_prune_state_send_tracking(self, base_req_id: str) -> None:
        """Drops producer terminal tracking with the base tombstone."""
        self._stage3_send_outcomes.pop(base_req_id, None)

    def _stage3_record_producer_send_terminals(
        self, done_sending, failed_sending
    ) -> None:
        """Records native terminals (T3.1: one uuid, base req ids only). A
        terminal for a registration not yet recorded is held for it up to
        ``_STAGE3_EARLY_TERMINAL_S``."""
        early = self.__dict__.setdefault("_stage3_early_terminals", {})
        now = time.monotonic()
        for req_id, failed in [(str(req_id), False) for req_id in done_sending] + [
            (str(req_id), True) for req_id in failed_sending
        ]:
            if req_id in self._stage3_registered_sends:
                if failed:
                    self._stage3_send_outcomes[req_id] = "failed"
                else:
                    self._stage3_send_outcomes.setdefault(req_id, "done")
                    self._stage3_note_chunk_pulled(req_id)
                continue
            # Replayed native terminals after the base moved to its tombstone
            # are harmless and must not become duplicate scheduler reports.
            if (
                req_id not in self._stage3_terminal_sends
                and req_id not in self._stage3_reported_sends
            ):
                # A terminal can beat the step thread's bookkeeping of its
                # registration (a pipeline stage registering on the register
                # worker, a chunk pulled the moment it registers): park it
                # for the registration instead of leaving that to the status
                # probe or TTL.
                early[req_id] = (failed, now)
        for req_id in list(early):
            failed, seen = early[req_id]
            if req_id in self._stage3_registered_sends:
                del early[req_id]
                if failed:
                    self._stage3_send_outcomes[req_id] = "failed"
                else:
                    self._stage3_send_outcomes.setdefault(req_id, "done")
                    self._stage3_note_chunk_pulled(req_id)
            elif now - seen > _STAGE3_EARLY_TERMINAL_S:
                del early[req_id]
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
        probe_s = _stage3_status_probe_s(self.vllm_config)
        probe = getattr(facade, "get_request_block_status", None)
        if probe_s <= 0 or probe is None:
            return
        # pp_stage3_async_cleanup: the query runs on the register worker, at
        # most one in flight; a finished one is applied here.
        async_probe = bool(getattr(self, "_stage3_async_cleanup", False))
        if async_probe and self._stage3_status_probe_job is not None:
            future, job_keys = self._stage3_status_probe_job
            if future.done():
                self._stage3_status_probe_job = None
                try:
                    statuses = future.result()
                except Exception as exc:  # pylint: disable=broad-except
                    logger.warning(
                        "Stage-3 registry status probe failed for %d registrations; "
                        "p2p_wait_pull_timeout remains the backstop: %s",
                        len(job_keys),
                        exc,
                    )
                else:
                    self._apply_stage3_registry_statuses(job_keys, statuses)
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
        if not due or (async_probe and self._stage3_status_probe_job is not None):
            return
        for req_id in due:
            self._stage3_status_probe_next[req_id] = now + probe_s
        keys = [
            (req_id, int(self._stage3_registered_sends[req_id].uuid)) for req_id in due
        ]
        if async_probe:
            self._stage3_status_probe_job = (
                self._stage3_register_executor().submit(
                    lambda: [int(status) for status in probe(keys)]
                ),
                keys,
            )
            return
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
        self._apply_stage3_registry_statuses(keys, statuses)

    def _apply_stage3_registry_statuses(
        self, keys: list[tuple[str, int]], statuses: list[int]
    ) -> None:
        """Records a cancelled terminal for each probed registration the
        registry reports cancelled or vanished. Skips a req_id that has since
        left the registered sends, registered anew, or got a terminal or
        outcome (a stale async probe result)."""
        if len(statuses) != len(keys):
            raise RuntimeError(
                "Stage-3 registry status probe returned "
                f"{len(statuses)} statuses for {len(keys)} keys"
            )
        # Two-pass application: record every cancelled outcome in this probe
        # batch BEFORE invoking `_stage3_shadow_mark_dead`, so out-of-order
        # probe keys (e.g. c2 before c0) see c0..c1 already cancelled and
        # recognize a head-prefix skip instead of wrongly killing the request.
        newly_cancelled: list[tuple[str, int]] = []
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
                or registration.finish_pending
                or req_id in self._stage3_terminal_cleanup
                or req_id in self._stage3_send_outcomes
            ):
                continue
            self._stage3_send_outcomes[req_id] = "cancelled"
            newly_cancelled.append((req_id, status))
        for req_id, status in newly_cancelled:
            self._stage3_shadow_mark_dead(req_id)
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
            if status == _STAGE3_REGISTRY_STATUS_CANCELLED:
                # A consumer cancel, not a vanished row.
                self._stage3_skip_head_on_cancel(req_id, "probe")
        self._stage3_resolve_pending_verdicts({req_id for req_id, _ in keys})

    def _stage3_resolve_pending_verdicts(self, probed: set[str]) -> None:
        """Re-evaluates the deferred give-up verdicts: a lower part that now
        has an outcome or terminal (or left) is settled; once every
        remaining one was probed again and is still not cancelled, the
        cancel is not a head prefix skip and the request is marked dead."""
        pending = self.__dict__.get("_stage3_verdict_pending")
        if not pending:
            return
        for part_id in list(pending):
            if self._stage3_chunk_parent.get(part_id) is None:
                del pending[part_id]
                self.__dict__.get("_stage3_verdict_since", {}).pop(part_id, None)
                continue
            remaining = {
                lower
                for lower in pending[part_id]
                if lower in self._stage3_registered_sends
                and lower not in self._stage3_send_outcomes
                and lower not in self._stage3_terminal_cleanup
                and not self._stage3_registered_sends[lower].finish_pending
            }
            if remaining and not remaining <= probed:
                pending[part_id] = remaining
                continue
            del pending[part_id]
            since = self.__dict__.get("_stage3_verdict_since", {}).pop(part_id, None)
            parent = self._stage3_chunk_parent[part_id]
            self._stage3_shadow_mark_dead(part_id, final=True)
            logger.info(
                "%s",
                json.dumps(
                    {
                        "event": "raiden_stage3_verdict_resolved",
                        "req_id": part_id,
                        "verdict": (
                            "dead" if parent[0] in self._stage3_shadow_dead else "skip"
                        ),
                        "wait_s": (
                            round(time.monotonic() - since, 3)
                            if since is not None
                            else None
                        ),
                        "transfer_rank": self._local_raiden_transfer_rank(),
                    },
                    sort_keys=True,
                ),
            )

    def _submit_stage3_complete_request_blocks(
        self, facade: Any, req_id: str, registration: Any
    ) -> None:
        """pp_stage3_async_cleanup: complete_request_blocks on the register
        worker, fire-and-forget. The controller cleanup is idempotent and the
        registry TTL is the backstop, so a failure is only logged."""
        uuid = registration.uuid
        num_tokens = registration.num_tokens
        unit = self._raiden_work_unit

        def work() -> None:
            try:
                with TraceAnnotation(
                    "KV_Cache_Prefill_Send_Complete",
                    uuid=uuid,
                    request_id=str(req_id),
                    num_tokens=num_tokens,
                ):
                    facade.complete_request_blocks(req_id=req_id, uuid=uuid, unit=unit)
            except Exception as exc:  # pylint: disable=broad-except
                warn = self._stage3_cleanup_warn
                warn[0] += 1
                now = time.monotonic()
                if now - warn[1] >= _STAGE3_ASYNC_CLEANUP_WARN_S:
                    logger.warning(
                        "Stage-3 async complete_request_blocks failed "
                        "(%d failures since the last warning) req_id=%s uuid=%s; "
                        "registry TTL remains the backstop: %s",
                        warn[0],
                        req_id,
                        uuid,
                        exc,
                    )
                    warn[0] = 0
                    warn[1] = now

        self._stage3_register_executor().submit(work)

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
        keys: list[tuple[str, int]] | None = None,
    ) -> None:
        """Full local hit: cancel the producer's unclaimed request-block
        registration (every chunk's of a chunked pull, or ``keys``).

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
        if keys is None and destination_req_id in self._stage3_owned_parts:
            from vllm_torchtpu.distributed.kv_transfer.raiden import tags as rtags

            keys = [
                (
                    rtags.owned_part_req_id(req_meta.source_req_id, part),
                    rtags.owned_part_uuid(req_meta.uuid, part),
                )
                for part in (rtags.OWNED_TARGET_PART, rtags.OWNED_DRAFT_PART)
            ]
        if keys is None:
            keys = [(req_meta.source_req_id, int(req_meta.uuid))]
            if req_meta.chunk_tokens:
                keys = [
                    (
                        chunk_plan.chunk_req_id(req_meta.source_req_id, k),
                        chunk_plan.chunk_uuid(req_meta.uuid, k),
                    )
                    for k in range(
                        -(-int(req_meta.num_tokens) // req_meta.chunk_tokens)
                    )
                ]
        if req_meta.chunk_tokens and self._stage3_owned_split():
            # A request-owned split chunk is registered as its two parts.
            keys = [
                part_key
                for source_req_id, uuid in keys
                for part_key in self._stage3_owned_part_keys(
                    dataclasses.replace(
                        req_meta, source_req_id=source_req_id, uuid=uuid
                    )
                )
            ]

        def _release_one(source_req_id: str, uuid: int) -> None:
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

        def _release() -> None:
            for source_req_id, uuid in keys:
                if self._stage3_source_unreachable(address):
                    return
                _release_one(source_req_id, uuid)

        if req_meta.report_completion:
            self._done_recving.add(destination_req_id)
        if synchronous:
            _release()
            return
        if getattr(self, "_stage3_async_cancel_pool_enabled", False):
            pool = self._stage3_cancel_executor()
            for source_req_id, uuid in keys:
                pool.submit(_release_one, source_req_id, uuid)
            return
        if self._stage3_release_lane():
            # Explicit stage3_release_lane (Wave 8 Decode): release-only
            # cancels ride a dedicated thread instead of queuing ahead of
            # claims on the submit workers.
            self._stage3_release_queue_put(_release)
            return
        self._stage3_submit_queue.put(_release)
        self._ensure_stage3_submit_workers()

    def _stage3_release_lane(self) -> bool:
        """Whether release-only cancels ride a release thread of their own
        (explicit stage3_release_lane) instead of the submit workers that run
        claims."""
        lane = self.__dict__.get("_stage3_release_lane_on")
        if lane is None:
            config = getattr(self, "vllm_config", None)
            extra = (
                raiden_connector_extra_config(config) if config is not None else None
            )
            explicit = bool(extra) and extra.get("stage3_release_lane") is True
            lane = config is not None and explicit
            self._stage3_release_lane_on = lane
        return lane

    def _stage3_release_queue_put(self, task: Any) -> None:
        release_queue = self.__dict__.get("_stage3_release_queue")
        if release_queue is None:
            release_queue = queue.Queue()
            self._stage3_release_queue = release_queue
        release_queue.put(task)
        self._ensure_stage3_release_worker()

    def _ensure_stage3_release_worker(self) -> None:
        if self.__dict__.get("_stage3_release_thread") is not None:
            return
        thread = threading.Thread(
            target=self._stage3_release_worker_loop,
            name=f"raiden-stage3-release-r{self.tp_rank}",
            daemon=True,
        )
        thread.start()
        self._stage3_release_thread = thread

    def _stage3_release_worker_loop(self) -> None:
        release_queue = self._stage3_release_queue
        while True:
            task = release_queue.get()
            try:
                task()
            except Exception as exc:  # pylint: disable=broad-except
                logger.warning("Stage-3 release-only task failed: %s", exc)
            finally:
                release_queue.task_done()

    def _stage3_cancel_executor(self) -> Any:
        pool = getattr(self, "_stage3_cancel_pool", None)
        if pool is None:
            from concurrent.futures import ThreadPoolExecutor

            pool = ThreadPoolExecutor(
                max_workers=16,
                thread_name_prefix=f"raiden-stage3-cancel-r{self.tp_rank}",
            )
            self._stage3_cancel_pool = pool
        return pool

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
        prev_owned_q_len = len(self._stage3_owned_chunk_queue)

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
            if req_meta.chunk_tokens:
                self._submit_stage3_chunked_load(
                    destination_req_id,
                    req_meta,
                    tp_group=tp_group,
                    synchronous=synchronous,
                    dst_controller_address=dst_controller_address,
                )
                continue
            if (
                not synchronous
                and self._stage3_packed is None
                and self._stage3_owned_split()
                and getattr(self, "_stage3_target_landing", None) is not None
            ):
                # Under stage3_target_packed, unchunked loads (<= chunk_tokens)
                # share TargetLanding rows with chunked pulls. Enqueue them into
                # the rank-lockstep owned queue (parent="") so
                # _plan_stage3_owned_chunks paces them against
                # TargetLanding.num_free() instead of failing TargetLanding.take
                # when in-flight chunks occupy the landing rows.
                if (
                    destination_req_id not in self._stage3_submitted_loads
                    and not any(
                        q.chunk_id == destination_req_id
                        for q in self._stage3_owned_chunk_queue
                    )
                ):
                    self._stage3_owned_chunk_queue.append(
                        _Stage3QueuedChunk(
                            chunk_id=destination_req_id,
                            parent="",
                            req_meta=req_meta,
                            dst_controller_address=dst_controller_address,
                            tp_group=tp_group,
                        )
                    )
                continue
            self._submit_one_stage3_load(
                destination_req_id,
                req_meta,
                tp_group=tp_group,
                synchronous=synchronous,
                dst_controller_address=dst_controller_address,
            )

        if len(self._stage3_owned_chunk_queue) > prev_owned_q_len:
            self._stage3_owned_queue_grew_this_step = True
        if self._stage3_owned_chunk_queue and (
            synchronous or not dist_utils.get_stage3_overlap_load_drain_enabled()
        ):
            self._pump_stage3_owned_chunks()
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

    def _submit_one_stage3_load(
        self,
        destination_req_id: str,
        req_meta: _Stage3LoadMeta,
        *,
        tp_group: Any,
        synchronous: bool,
        dst_controller_address: str,
        sync_landings: bool = True,
    ) -> None:
        """Stages one transfer: binds its IDs, records it, and dispatches it
        or queues it for packed staging rows."""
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
            return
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
            return
        self._stage3_submitted_loads[destination_req_id] = uuid
        self._stage3_submitted_load_tokens[destination_req_id] = num_tokens
        self._stage3_submitted_load_metas[destination_req_id] = req_meta
        self._stage3_load_start_times[destination_req_id] = time.perf_counter()
        local_blocks = list(req_meta.local_block_ids)
        self._load_block_ids[destination_req_id] = local_blocks
        if self._stage3_packed is not None:
            if not self._stage3_packed.enqueue_load(
                req_id=destination_req_id,
                req_meta=req_meta,
                local_blocks=local_blocks,
                synchronous=synchronous,
            ):
                logger.error(
                    "Stage-3 packed load block count %d out of range [1, %d] "
                    "for req_id=%s destination_req_id=%s uuid=%d",
                    len(local_blocks),
                    self._stage3_packed.num_rows,
                    source_req_id,
                    destination_req_id,
                    uuid,
                )
                self._record_stage3_load_failure(destination_req_id, local_blocks)
                if tp_group is None or self.tp_rank == 0:
                    self._stage3_release_producer_registration(
                        destination_req_id, req_meta, synchronous=synchronous
                    )
            return
        dst_transfer_blocks = local_blocks
        dst_units = None
        if self._stage3_owned_pages_per_rank:
            # Request-owned decode (kv_rank_partitions): the whole request
            # lands on its owner at the owner's local page ids; the
            # producer's spans name the owner as destination unit 0.
            try:
                owner, dst_transfer_blocks = self._stage3_request_owner(local_blocks)
            except ValueError as exc:
                logger.error(
                    "Stage-3 request-owned load rejected req_id=%s "
                    "destination_req_id=%s uuid=%d: %s",
                    source_req_id,
                    destination_req_id,
                    uuid,
                    exc,
                )
                self._record_stage3_load_failure(destination_req_id, local_blocks)
                if tp_group is None or self.tp_rank == 0:
                    self._stage3_release_producer_registration(
                        destination_req_id, req_meta, synchronous=synchronous
                    )
                return
            dst_units = self._stage3_owned_dst_units(owner)
            if len({id(u) for u in dst_units}) != len(dst_units) or len(
                {repr(u) for u in dst_units}
            ) != len(dst_units):
                # The native controller refuses duplicate dst_units.
                raise RuntimeError(
                    f"request-owned load lists a destination unit twice: {dst_units!r}"
                )
            if owner != self.tp_rank and self._stage3_owned_draft is None:
                # With a draft every rank receives its draft chunks and
                # gets a native terminal.
                self._stage3_nonowner_loads.add(destination_req_id)
            if self._stage3_owned_split():
                # Two transfers (target to the owner, draft to every unit),
                # each under its own producer registration.
                self._track_stage3_owned_parts(
                    destination_req_id, source_req_id, owner
                )
        self._dispatch_one_stage3_load(
            destination_req_id=destination_req_id,
            req_meta=req_meta,
            dst_transfer_blocks=dst_transfer_blocks,
            dst_controller_address=dst_controller_address,
            tp_group=tp_group,
            synchronous=synchronous,
            dst_units=dst_units,
            sync_landings=sync_landings,
        )

    def _submit_stage3_chunked_load(
        self,
        destination_req_id: str,
        req_meta: _Stage3LoadMeta,
        *,
        tp_group: Any,
        synchronous: bool,
        dst_controller_address: str,
    ) -> None:
        """Stages a chunked pull (`raiden.chunk_plan`): every chunk is one
        transfer of its own tokens into its own destination blocks, queued
        in order for packed staging rows, where the drain paces them
        (`_stage3_chunk_admitter`), or, for a request-owned split pull
        without packed staging, for the leader's per-source window
        (`_pump_stage3_owned_chunks`), each chunk then moving as its two
        parts. The request reports once, from
        `_settle_stage3_chunked_loads`."""
        if destination_req_id in self._stage3_submitted_loads:
            return
        local_blocks = list(req_meta.local_block_ids)
        self._load_block_ids[destination_req_id] = local_blocks
        self._stage3_submitted_loads[destination_req_id] = int(req_meta.uuid)
        self._stage3_submitted_load_tokens[destination_req_id] = int(
            req_meta.num_tokens
        )
        self._stage3_load_start_times[destination_req_id] = time.perf_counter()
        leader = tp_group is None or self.tp_rank == 0
        block_tokens = int(self.vllm_config.cache_config.block_size) * int(
            self.vllm_config.parallel_config.decode_context_parallel_size or 1
        )
        owned = self._stage3_packed is None and self._stage3_owned_split()
        try:
            if (self._stage3_packed is None and not owned) or synchronous:
                raise ValueError(
                    "chunked pulls need packed staging (or a request-owned "
                    "split pull) and async loads"
                )
            pulled, skipped = chunk_plan.plan_chunks(
                req_id=req_meta.source_req_id,
                uuid=int(req_meta.uuid),
                num_tokens=int(req_meta.num_tokens),
                chunk_tokens=req_meta.chunk_tokens,
                skip_tokens=int(req_meta.skip_tokens),
                block_tokens=block_tokens,
            )
            if pulled[-1].block1 != len(local_blocks):
                raise ValueError(
                    f"{len(local_blocks)} destination blocks, chunks cover "
                    f"{pulled[-1].block1}"
                )
        except ValueError as exc:
            # Never fall back to the base key: the producer registered chunks.
            logger.error(
                "Stage-3 chunked pull failed before any chunk was issued "
                "req_id=%s destination_req_id=%s: %s",
                req_meta.source_req_id,
                destination_req_id,
                exc,
            )
            self._record_stage3_load_failure(destination_req_id, local_blocks)
            if leader:
                self._stage3_release_producer_registration(
                    destination_req_id, req_meta, synchronous=synchronous
                )
            return
        if skipped and leader:
            self._stage3_release_producer_registration(
                destination_req_id,
                req_meta,
                keys=[(chunk.req_id, chunk.uuid) for chunk in skipped],
            )
        state = _Stage3ChunkedLoad(pending=set())
        self._stage3_chunked[destination_req_id] = state
        from vllm_torchtpu.distributed.kv_transfer.raiden import owned_shadow

        shadow_slots = _owned_shadow_slots(self.vllm_config)
        # Flat slots: the plain tags whatever the producer's slot.
        shadow_flat = _owned_shadow_flat(self.vllm_config)
        if _stage3_chunk_tail_first(self.vllm_config):
            # The producer registers last first (stage3_chunk_tail_first).
            pulled = list(reversed(pulled))
        for chunk in pulled:
            chunk_id = chunk_plan.chunk_req_id(destination_req_id, chunk.index)
            state.pending.add(chunk_id)
            self._stage3_load_chunk_parent[chunk_id] = destination_req_id
            chunk_meta = dataclasses.replace(
                req_meta,
                uuid=chunk.uuid,
                source_req_id=chunk.req_id,
                local_block_ids=local_blocks[chunk.block0 : chunk.block1],
                num_tokens=chunk.num_tokens,
                skip_tokens=chunk.skip_tokens,
                chunk_tokens=0,
            )
            if owned and shadow_slots > 0 and not shadow_flat:
                if (
                    chunk_meta.finish_seq >= 0
                    and chunk_meta.finish_groups > 0
                    and chunk_meta.finish_per_group > 0
                ):
                    # owned_shadow_lockstep (non-flat): producer stamps the
                    # deterministic per-group base slot at finish; chunk k
                    # rides slot group*per + ((base % per + k) % per).
                    group = chunk_meta.finish_seq % chunk_meta.finish_groups
                    per = chunk_meta.finish_per_group
                    slot = group * per + (
                        (req_meta.shadow_slot % per + chunk.index) % per
                    )
                else:
                    # The producer copied chunk k into slot base + k.
                    slot = owned_shadow.chunk_slot(
                        req_meta.shadow_slot, chunk.index, shadow_slots
                    )
                chunk_meta = dataclasses.replace(chunk_meta, shadow_slot=slot)
            if owned:
                # Every rank queues identically; the leader's window
                # dispatches (`_pump_stage3_owned_chunks`).
                if chunk_meta.finish_seq >= 0:
                    self._stage3_chunk_rank[chunk_id] = (
                        chunk_meta.finish_seq,
                        chunk.index,
                        chunk_meta.finish_groups,
                        chunk_meta.finish_per_group,
                    )
                self._stage3_owned_chunk_queue.append(
                    _Stage3QueuedChunk(
                        chunk_id=chunk_id,
                        parent=destination_req_id,
                        req_meta=chunk_meta,
                        dst_controller_address=dst_controller_address,
                        tp_group=tp_group,
                    )
                )
                continue
            self._submit_one_stage3_load(
                chunk_id,
                chunk_meta,
                tp_group=tp_group,
                synchronous=False,
                dst_controller_address=dst_controller_address,
            )
        logger.info(
            "%s",
            json.dumps(
                {
                    "event": "raiden_stage3_chunked_pull",
                    "req_id": req_meta.source_req_id,
                    "destination_req_id": destination_req_id,
                    "chunk_tokens": req_meta.chunk_tokens,
                    "chunks": len(pulled),
                    "skipped_chunks": len(skipped),
                },
                sort_keys=True,
            ),
        )

    def _plan_stage3_owned_chunks(
        self, now: float | None = None
    ) -> tuple[list[str], list[tuple[str, bool]]]:
        """Rank 0's pacing of queued request-owned split chunks, oldest
        first: at most ``_stage3_owned_chunk_window`` chunks in flight per
        source controller (a chunk moves as its two parts; the producer's
        staging leases serialise more). Returns the chunks to dispatch and
        the queued chunks of failed or aborted pulls to drop, each with
        whether its pull failed. With `STAGE3_PULL_PARK_EXEMPT_KEY`, chunks
        parked on their producer registration do not count."""
        used: dict[str, int] = {}
        if self._stage3_pull_park_exempt:
            for address, (count, _) in self._stage3_chunk_used().items():
                used[address] = count
        else:
            for address, _ in self._stage3_chunk_inflight.values():
                used[address] = used.get(address, 0) + 1
        dispatch: list[str] = []
        drop: list[tuple[str, bool]] = []
        # Draft landing: a chunk takes its draft part's landing rows when it
        # is staged and keeps them until the part's terminal (parked on its
        # registration too), so dispatch only what the free rows cover, in
        # age order. The free lists are identical on every rank, so the
        # broadcast plan never stages a part its landing cannot hold.
        landing_free = (
            len(self._stage3_draft_landing_free)
            if getattr(self, "_stage3_draft_landing", None)
            else None
        )
        target_free = (
            self._stage3_target_landing.num_free()
            if getattr(self, "_stage3_target_landing", None) is not None
            else None
        )
        landing_blocked = False
        ranked = (
            self._stage3_lockstep_eligible() if landing_free is not None else None
        )
        if now is None:
            now = time.time()
        preprobe_enabled = bool(
            getattr(self, "_stage3_parked_status_probe", False)
            and (target_free is not None or landing_free is not None)
        )
        wait_budget = (
            float(dist_utils.get_stage3_registration_wait_s())
            if preprobe_enabled
            else 0.0
        )
        ready_keys = (
            getattr(self, "_stage3_queued_ready_keys", None)
            if preprobe_enabled
            else None
        )
        seen_at = (
            self.__dict__.setdefault("_stage3_queued_seen_at", {})
            if preprobe_enabled
            else None
        )
        for queued in self._stage3_owned_chunk_queue:
            if queued.parent == "":
                # Unchunked request-owned load paced by TargetLanding / draft
                # landing rows (bypasses chunk-window limit so short prompts
                # are not stalled behind multi-chunk pulls).
                if queued.chunk_id in self._stage3_finished_loads_pending_cleanup:
                    drop.append((queued.chunk_id, False))
                    continue
                need_t = len(queued.req_meta.local_block_ids)
                if (
                    target_free is not None
                    and need_t > self._stage3_target_landing.num_rows
                ):
                    drop.append((queued.chunk_id, True))
                    continue
                if preprobe_enabled and not self._stage3_queued_is_ready(
                    queued,
                    now,
                    wait_budget=wait_budget,
                    ready_keys=ready_keys,
                    seen_at=seen_at,
                ):
                    # Producer has not registered this unchunked send yet (e.g.
                    # queued behind owned_shadow_lockstep): hold 0 landing rows
                    # until probed ready so registered chunks never starve.
                    continue
                if landing_blocked:
                    continue
                if target_free is not None and need_t > target_free:
                    landing_blocked = True
                    continue
                if landing_free is not None:
                    need = self._stage3_queued_unique_block_count(queued)
                    if need > landing_free:
                        landing_blocked = True
                        continue
                    landing_free -= need
                if target_free is not None:
                    target_free -= need_t
                dispatch.append(queued.chunk_id)
                continue
            state = self._stage3_chunked.get(queued.parent)
            if (
                state is None
                or state.failed
                or state.aborted
                or queued.parent in self._stage3_finished_loads_pending_cleanup
            ):
                drop.append((queued.chunk_id, state is None or state.failed))
                continue
            confirmed_ready = False
            if preprobe_enabled:
                confirmed_ready = self._stage3_queued_keys_confirmed(
                    queued, ready_keys=ready_keys
                )
                if not confirmed_ready and not self._stage3_queued_is_ready(
                    queued,
                    now,
                    wait_budget=wait_budget,
                    ready_keys=ready_keys,
                    seen_at=seen_at,
                    confirmed=False,
                ):
                    continue
            if (
                not confirmed_ready
                and ranked is not None
                and queued.chunk_id in self._stage3_chunk_rank
            ):
                if queued.chunk_id not in ranked:
                    # Not among the chunks the producer's lockstep slots
                    # hold (or take next): it would sit on landing rows the
                    # held chunks need.
                    continue
            elif not confirmed_ready and landing_blocked:
                continue
            address = str(queued.req_meta.src_controller_address).strip()
            if used.get(address, 0) >= self._stage3_owned_chunk_window:
                continue
            if target_free is not None:
                # stage3_target_packed: the target part's landing rows, one
                # per page, held as the draft's (identical on every rank).
                need_t = len(queued.req_meta.local_block_ids)
                if need_t > target_free:
                    if queued.chunk_id not in self._stage3_chunk_rank:
                        landing_blocked = True
                    continue
            if landing_free is not None:
                need = self._stage3_queued_unique_block_count(queued)
                if need > landing_free:
                    if queued.chunk_id not in self._stage3_chunk_rank:
                        landing_blocked = True
                    continue
                landing_free -= need
            if target_free is not None:
                target_free -= need_t
            used[address] = used.get(address, 0) + 1
            dispatch.append(queued.chunk_id)
        return dispatch, drop

    def _stage3_lockstep_eligible(self) -> set[str]:
        """owned_shadow_lockstep under draft landing: the pending chunks the
        producer's slots hold or take next. Its group ``rank % groups`` gives
        its ``per_group`` slots to finished requests' chunks in (finish rank,
        chunk) order, so per group the first ``per_group`` chunks still
        pending here (in flight, parked or queued) are eligible. The
        eligible chunks are at most groups * per_group, so the landing rows
        always cover them, and the chunks the producer holds are among
        them: a chunk the producer cannot register yet never takes the rows
        of one it holds."""
        by_group: dict[int, list[tuple[int, int, str]]] = {}
        per_group: dict[int, int] = {}
        for state in self._stage3_chunked.values():
            if state.failed or state.aborted:
                continue
            for chunk_id in state.pending:
                rank = self._stage3_chunk_rank.get(chunk_id)
                if rank is None:
                    continue
                seq, index, groups, per = rank
                group = seq % groups
                by_group.setdefault(group, []).append((seq, index, chunk_id))
                per_group[group] = per
        eligible: set[str] = set()
        for group, chunks in by_group.items():
            chunks.sort()
            eligible.update(chunk_id for _, _, chunk_id in chunks[: per_group[group]])
        return eligible

    @staticmethod
    def _stage3_queued_unique_block_count(queued: _Stage3QueuedChunk) -> int:
        blocks = queued.req_meta.local_block_ids
        qdict = getattr(queued, "__dict__", None)
        if qdict is not None:
            cached = qdict.get("_unique_block_count_cache")
            if cached is not None and cached[0] is blocks and cached[1] == len(blocks):
                return cached[2]
        count = len({int(b) for b in blocks})
        if qdict is not None:
            qdict["_unique_block_count_cache"] = (blocks, len(blocks), count)
        return count

    def _stage3_owned_part_keys(
        self, req_meta: _Stage3LoadMeta
    ) -> list[tuple[str, int]]:
        """Both part registrations of one owned split chunk."""
        source_req_id = req_meta.source_req_id
        uuid_int = int(req_meta.uuid)
        mdict = getattr(req_meta, "__dict__", None)
        if mdict is not None:
            cached = mdict.get("_stage3_owned_part_keys_cache")
            if (
                cached is not None
                and cached[0] == source_req_id
                and cached[1] == uuid_int
            ):
                return cached[2]
        keys = [
            (
                _rtags.owned_part_req_id(source_req_id, _rtags.OWNED_TARGET_PART),
                _rtags.owned_part_uuid(uuid_int, _rtags.OWNED_TARGET_PART),
            ),
            (
                _rtags.owned_part_req_id(source_req_id, _rtags.OWNED_DRAFT_PART),
                _rtags.owned_part_uuid(uuid_int, _rtags.OWNED_DRAFT_PART),
            ),
        ]
        if mdict is not None:
            mdict["_stage3_owned_part_keys_cache"] = (source_req_id, uuid_int, keys)
        return keys

    def _stage3_queued_keys_confirmed(
        self,
        queued: _Stage3QueuedChunk,
        *,
        ready_keys: set[tuple[str, int]] | None = None,
    ) -> bool:
        ready = (
            getattr(self, "_stage3_queued_ready_keys", None)
            if ready_keys is None
            else ready_keys
        )
        if not ready:
            return False
        keys = self._stage3_owned_part_keys(queued.req_meta)
        return bool(keys) and all(k in ready for k in keys)

    def _stage3_queued_is_ready(
        self,
        queued: _Stage3QueuedChunk,
        now: float,
        *,
        wait_budget: float | None = None,
        ready_keys: set[tuple[str, int]] | None = None,
        seen_at: dict[str, float] | None = None,
        confirmed: bool | None = None,
    ) -> bool:
        """Whether ``queued`` may consume landing rows and dispatch: its
        producer part registrations were probed non-UNKNOWN (registered,
        claimed, or cancelled), or its registration wait budget expired."""
        if confirmed is True or (
            confirmed is None
            and self._stage3_queued_keys_confirmed(queued, ready_keys=ready_keys)
        ):
            return True
        seen = (
            self.__dict__.setdefault("_stage3_queued_seen_at", {})
            if seen_at is None
            else seen_at
        )
        first_seen = seen.setdefault(queued.chunk_id, now)
        budget = (
            float(dist_utils.get_stage3_registration_wait_s())
            if wait_budget is None
            else wait_budget
        )
        if budget > 0 and (now - first_seen) >= budget:
            return True
        return False

    def _apply_stage3_queued_probes(self) -> None:
        jobs = self.__dict__.setdefault("_stage3_queued_probe_jobs", {})
        ready = self.__dict__.setdefault("_stage3_queued_ready_keys", set())
        stats = self.__dict__.setdefault("_stage3_queued_probe_stats", Counter())
        for address, (future, keys) in list(jobs.items()):
            if not future.done():
                continue
            del jobs[address]
            try:
                statuses = future.result()
                if len(statuses) != len(keys):
                    raise RuntimeError(
                        f"{len(statuses)} statuses for {len(keys)} keys"
                    )
            except Exception as exc:  # pylint: disable=broad-except
                logger.warning(
                    "Stage-3 pre-dispatch queued probe failed for %d keys at "
                    "%s; allowing dispatch blindly: %s",
                    len(keys),
                    address,
                    exc,
                )
                stats["errors"] += 1
                ready.update(keys)
                continue
            for key, status in zip(keys, statuses):
                if status != _STAGE3_REGISTRY_STATUS_UNKNOWN:
                    ready.add(key)
                    stats["ready"] += 1

    def _probe_stage3_queued_owned_registrations(self, now: float) -> None:
        """Rank 0: batches ``get_request_block_status`` over queued owned items
        so unregistered chunks/unchunked loads wait in the queue (0 landing
        rows) instead of taking TargetLanding / draft_landing rows and parking
        for 600s."""
        self._apply_stage3_queued_probes()
        queue = self._stage3_owned_chunk_queue
        if not queue:
            return
        seen = self.__dict__.setdefault("_stage3_queued_seen_at", {})
        active_ids = {q.chunk_id for q in queue}
        for cid in list(seen):
            if cid not in active_ids:
                del seen[cid]
        ready = self.__dict__.setdefault("_stage3_queued_ready_keys", set())
        if ready:
            active_keys = {
                k
                for q in queue
                for k in self._stage3_owned_part_keys(q.req_meta)
            }
            ready.intersection_update(active_keys)
        jobs = self.__dict__.setdefault("_stage3_queued_probe_jobs", {})
        last_map = self.__dict__.setdefault("_stage3_queued_probe_last", {})
        stats = self.__dict__.setdefault("_stage3_queued_probe_stats", Counter())
        # Cap probe interval at 10ms so newly registered chunks dispatch on the
        # very next decode step without piling redundant RPCs.
        min_interval = min(0.01, _STAGE3_REGISTRATION_REATTEMPT_MIN_INTERVAL_S)
        by_source: dict[str, list[tuple[str, int]]] = {}
        by_source_seen: dict[str, set[tuple[str, int]]] = {}
        for q in queue:
            seen.setdefault(q.chunk_id, now)
            keys = self._stage3_owned_part_keys(q.req_meta)
            missing = [k for k in keys if k not in ready]
            if not missing:
                continue
            address = str(q.req_meta.src_controller_address).strip()
            if not address:
                ready.update(missing)
                continue
            if address in jobs or (now - last_map.get(address, 0.0) < min_interval):
                continue
            bucket = by_source.setdefault(address, [])
            dedup = by_source_seen.setdefault(address, set())
            for k in missing:
                if k not in dedup:
                    dedup.add(k)
                    bucket.append(k)
        for address, keys in by_source.items():
            if not keys:
                continue
            if self._stage3_source_unreachable(address):
                ready.update(keys)
                continue
            facade = self._stage3_source_facades.get(address)
            if facade is None:
                try:
                    facade = self._new_raiden_controller_facade(address)
                    self._stage3_source_facades[address] = facade
                except Exception:  # pylint: disable=broad-except
                    ready.update(keys)
                    continue
            probe = getattr(facade, "get_request_block_status", None)
            if probe is None:
                ready.update(keys)
                continue
            last_map[address] = now
            stats["probes"] += 1
            stats["keys"] += len(keys)
            jobs[address] = (
                self._stage3_parked_probe_submit(
                    lambda probe=probe, keys=keys: [int(s) for s in probe(keys)]
                ),
                keys,
            )
        self._apply_stage3_queued_probes()

    def _pump_stage3_owned_chunks(self) -> None:
        """Dispatches queued request-owned split chunks. Rank 0 decides
        (`_plan_stage3_owned_chunks`) and broadcasts, so every TP rank
        dispatches and drops the same chunks in the same order: the queue,
        and hence this collective, stays identical across ranks, and so do
        the submit collectives and `_stage3_tp_submits`. A dropped chunk is
        settled as its pull's failure (or abort) and its registrations are
        cancelled."""
        if self._stage3_pull_park_exempt and (
            not self._stage3_sharded_consumer() or self.tp_rank == 0
        ):
            # Due parked chunks are older than every queued chunk: they take
            # the freed window first. Leader-local, like every re-attempt.
            self._stage3_readmit_parked_chunks(time.time())
        queue = self._stage3_owned_chunk_queue
        if not queue:
            return
        tp_group = queue[0].tp_group
        # Every rank reaches this together (identical queues): free the
        # landing rows of terminal parts now in one fused collective, not
        # repeated on every per-chunk dispatch below.
        self._stage3_sync_landings(tp_group)
        leader = tp_group is None or self.tp_rank == 0
        if (
            leader
            and getattr(self, "_stage3_parked_status_probe", False)
            and (
                getattr(self, "_stage3_target_landing", None) is not None
                or getattr(self, "_stage3_draft_landing", None)
            )
        ):
            self._probe_stage3_queued_owned_registrations(time.time())
        plan = (
            (
                self._plan_stage3_owned_chunks(now=time.time()),
                self._stage3_fetch_watchdog_expired(),
            )
            if leader
            else None
        )
        if tp_group is not None:
            plan = tp_group.broadcast_object(plan, src=0)
        assert plan is not None
        (dispatch, drop), expired = plan
        if expired:
            self._stage3_fetch_watchdog_fire(expired, leader)
        if not dispatch and not drop:
            return
        by_id = {queued.chunk_id: queued for queued in queue}
        settled = set(dispatch) | {chunk_id for chunk_id, _ in drop}
        if leader:
            seen_map = self.__dict__.get("_stage3_queued_seen_at")
            ready_keys = self.__dict__.get("_stage3_queued_ready_keys")
            for cid in settled:
                if seen_map is not None:
                    seen_map.pop(cid, None)
                if ready_keys is not None and cid in by_id:
                    for k in self._stage3_owned_part_keys(by_id[cid].req_meta):
                        ready_keys.discard(k)
        self._stage3_owned_chunk_queue = [
            queued for queued in queue if queued.chunk_id not in settled
        ]
        for chunk_id, failed in drop:
            queued = by_id[chunk_id]
            if queued.parent == "":
                local_blocks = list(queued.req_meta.local_block_ids)
                self._load_block_ids[chunk_id] = local_blocks
                self._record_stage3_load_failure(chunk_id, local_blocks)
                if leader:
                    self._stage3_release_producer_registration(
                        chunk_id,
                        queued.req_meta,
                        keys=self._stage3_owned_part_keys(queued.req_meta),
                    )
                continue
            state = self._stage3_chunked.get(queued.parent)
            if state is not None:
                state.pending.discard(chunk_id)
                if failed:
                    state.failed = True
                else:
                    state.aborted = True
            self._drop_stage3_chunk_state(chunk_id)
            if leader:
                self._stage3_release_producer_registration(
                    chunk_id,
                    queued.req_meta,
                    keys=self._stage3_owned_part_keys(queued.req_meta),
                )
        batch_collect: list[tuple[str, list[int], _Stage3PendingSubmit]] | None = (
            []
            if len(dispatch) > 1
            and tp_group is not None
            and all(by_id[cid].tp_group is tp_group for cid in dispatch)
            else None
        )
        if batch_collect is not None:
            self._stage3_batch_stage_collect = batch_collect
        try:
            for chunk_id in dispatch:
                queued = by_id[chunk_id]
                if queued.parent != "":
                    self._stage3_chunk_inflight[chunk_id] = (
                        str(queued.req_meta.src_controller_address).strip(),
                        0,
                    )
                self._submit_one_stage3_load(
                    chunk_id,
                    queued.req_meta,
                    tp_group=queued.tp_group,
                    synchronous=False,
                    dst_controller_address=queued.dst_controller_address,
                    sync_landings=False,
                )
        finally:
            if batch_collect is not None:
                self._stage3_batch_stage_collect = None
        if batch_collect:
            if _can_use_fast_cpu_all_reduce(tp_group):
                flags = torch.tensor(
                    [1 if p.task is not None else 0 for _, _, p in batch_collect],
                    dtype=torch.int32,
                )
                torch.distributed.all_reduce(
                    flags,
                    op=torch.distributed.ReduceOp.MIN,
                    group=tp_group.cpu_group,
                )
                ok_list = [bool(int(v)) for v in flags.tolist()]
            else:
                ready_rows: list[Any] = [None] * int(tp_group.world_size)
                torch.distributed.all_gather_object(
                    ready_rows,
                    [p.task is not None for _, _, p in batch_collect],
                    group=tp_group.cpu_group,
                )
                ok_list = [
                    all(bool(row[i]) for row in ready_rows)
                    for i in range(len(batch_collect))
                ]
            for (destination_req_id, local_blocks, pending), ok in zip(
                batch_collect, ok_list
            ):
                if not ok:
                    self._record_stage3_load_failure(destination_req_id, local_blocks)
                    continue
                with TraceAnnotation(
                    "KV_Cache_Decode_Submit_Load",
                    uuid=pending.uuid,
                    request_id=str(destination_req_id),
                    source_req_id=str(pending.source_req_id),
                    num_tokens=pending.num_tokens,
                    num_blocks=len(local_blocks),
                ):
                    self._dispatch_stage3_load_submit(pending, False)

    def _stage3_fetch_watchdog_expired(self) -> list[str]:
        """Rank 0: dispatched pull chunks with no terminal past the pull
        timeout (``TPU_P2P_WAIT_PULL_TIMEOUT``, the producer's registration
        TTL too) while other chunks queue behind the in-flight window: a
        chunk that can never finish (its producer registration never
        arrives or never completes) would otherwise hold its window share
        and freeze every later fetch. Parked chunks keep their own
        registration-wait deadline and are not counted."""
        timeout = float(dist_utils.get_p2p_wait_pull_timeout())
        if timeout <= 0:
            return []
        now = time.time()
        # Leader-local: when each in-flight chunk was first seen active (not
        # parked); a parked chunk restarts its clock once re-admitted.
        seen = self.__dict__.setdefault("_stage3_watchdog_seen", {})
        for chunk_id in list(seen):
            if chunk_id not in self._stage3_chunk_inflight:
                del seen[chunk_id]
        expired = []
        for chunk_id in self._stage3_chunk_inflight:
            if (
                chunk_id in self._stage3_pending_submits
                or chunk_id in self._stage3_reattempts
                or chunk_id in self._stage3_terminal_loads
            ):
                seen.pop(chunk_id, None)
                continue
            if now - seen.setdefault(chunk_id, now) > timeout:
                expired.append(chunk_id)
        for chunk_id in expired:
            del seen[chunk_id]
        return expired

    def _stage3_fetch_watchdog_fire(self, expired: list[str], leader: bool) -> None:
        """Fails the expired chunks (`_stage3_fetch_watchdog_expired`) on
        every rank: their requests fail alone (the chunked pull settles as
        failed and drops its other chunks), and rank 0 cancels the chunks'
        producer registrations so the producer frees their slots. Counted
        and logged: a healthy run fires it zero times."""
        self._stage3_fetch_watchdog_count = (
            getattr(self, "_stage3_fetch_watchdog_count", 0) + len(expired)
        )
        for chunk_id in expired:
            meta = self._stage3_submitted_load_metas.get(chunk_id)
            if leader and meta is not None:
                self._stage3_release_producer_registration(chunk_id, meta)
            self._record_stage3_load_failure(
                chunk_id, list(self._load_block_ids.get(chunk_id, ()))
            )
            self._stage3_tp_submits.discard(chunk_id)
            if leader:
                logger.warning(
                    "%s",
                    json.dumps(
                        {
                            "event": "raiden_stage3_fetch_watchdog",
                            "destination_req_id": chunk_id,
                            "parent": self._stage3_load_chunk_parent.get(chunk_id),
                            "watchdog_count": self._stage3_fetch_watchdog_count,
                        },
                        sort_keys=True,
                    ),
                )

    def _stage3_chunk_cost(self, num_blocks: int) -> int:
        """Bytes a chunk of ``num_blocks`` destination blocks moves from its
        busiest producer stage: the largest stage share of a stage-major
        packed row (the last stage, which also holds the draft), else the
        whole row."""
        if self._stage3_chunk_block_bytes is None:
            from vllm_torchtpu.distributed.kv_transfer.raiden import (
                pool_manifest as rpm,
            )

            assert self._stage3_packed is not None
            row_bytes = int(self._stage3_packed.staging.layout.row_bytes)
            partition = _pipeline_layer_partition(self.vllm_config)
            if self._stage3_packed_row is not None and partition:
                stages: dict[int, int] = {}
                for entry in self._stage3_packed_row[0]:
                    stage = rpm.minimax_m3_layer_stage(
                        rpm.layer_index_from_name(entry.layer_name), partition
                    )
                    stages[stage] = stages.get(stage, 0) + int(entry.page_bytes)
                row_bytes = max(stages.values())
            dcp = int(self.vllm_config.parallel_config.decode_context_parallel_size)
            self._stage3_chunk_block_bytes = row_bytes * max(dcp, 1)
        return num_blocks * self._stage3_chunk_block_bytes

    def _stage3_chunk_admitter(self) -> Callable[[str], bool]:
        """Rank 0's pacing of queued chunks, oldest first: per source
        controller at most `_STAGE3_CHUNK_MAX_INFLIGHT` chunks in flight and
        `_stage3_pull_inflight_bytes`, but always one, so a chunk larger than
        the budget still moves. With `STAGE3_PULL_PARK_EXEMPT_KEY`, chunks
        parked on their producer registration are not counted.

        With `TPU_RAIDEN_STAGE3_SHORT_TAIL_FAST_LANE_MIB > 0`, a short-tail
        chunk (`cost <= fast_lane_bytes`) that fits in the remaining in-flight
        budget may bypass a blocked large head chunk up to
        `TPU_RAIDEN_STAGE3_FAST_LANE_MAX_BYPASS` times per blocked head
        (starvation-free HoL mitigation)."""
        used = self._stage3_chunk_used()
        blocked_head: dict[str, str] = {}
        fast_lane_bytes = (
            max(0, int(tpu_envs.TPU_RAIDEN_STAGE3_SHORT_TAIL_FAST_LANE_MIB or 0))
            << 20
        )
        max_bypass = max(0, int(tpu_envs.TPU_RAIDEN_STAGE3_FAST_LANE_MAX_BYPASS or 0))
        bypass_counts: dict[str, int] = self.__dict__.setdefault(
            "_stage3_head_bypass_counts", {}
        )

        def admit(req_id: str) -> bool:
            if req_id not in self._stage3_load_chunk_parent:
                return True
            address = self._stage3_chunk_address(req_id)
            cost = self._stage3_chunk_cost(len(self._load_block_ids[req_id]))
            head_id = blocked_head.get(address)
            if head_id is not None:
                if (
                    fast_lane_bytes <= 0
                    or cost > fast_lane_bytes
                    or bypass_counts.get(head_id, 0) >= max_bypass
                ):
                    return False
                if not self._stage3_chunk_fits(used, address, cost):
                    return False
                bypass_counts[head_id] = bypass_counts.get(head_id, 0) + 1
                bypass_counts.pop(req_id, None)
                return True
            if not self._stage3_chunk_fits(used, address, cost):
                blocked_head[address] = req_id
                return False
            bypass_counts.pop(req_id, None)
            return True

        return admit

    def _stage3_chunk_used(self) -> dict[str, tuple[int, int]]:
        """Source controller -> (chunks, bytes) in flight: every dispatched
        chunk, but with `STAGE3_PULL_PARK_EXEMPT_KEY` not one parked on its
        producer registration (it moves no bytes until a re-attempt)."""
        parked = self._stage3_pending_submits if self._stage3_pull_park_exempt else {}
        used: dict[str, tuple[int, int]] = {}
        for req_id, (address, cost) in self._stage3_chunk_inflight.items():
            if req_id in parked or req_id in self._stage3_reattempts:
                continue
            count, nbytes = used.get(address, (0, 0))
            used[address] = (count + 1, nbytes + cost)
        return used

    def _stage3_chunk_fits(
        self,
        used: dict[str, tuple[int, int]],
        address: str,
        cost: int,
        *,
        max_inflight: int | None = None,
    ) -> bool:
        """Takes ``cost`` bytes of ``address``'s in-flight budget in ``used``
        if they fit (at most `_stage3_chunk_max_inflight()` chunks and
        `_stage3_pull_inflight_bytes`, but always one)."""
        limit = (
            _stage3_chunk_max_inflight() if max_inflight is None else max_inflight
        )
        count, nbytes = used.get(address, (0, 0))
        if count >= limit or (
            count and nbytes + cost > self._stage3_pull_inflight_bytes
        ):
            return False
        used[address] = (count + 1, nbytes + cost)
        return True

    def _stage3_readmit_parked_chunks(self, now: float) -> None:
        """`STAGE3_PULL_PARK_EXEMPT_KEY`: re-attempts the parked chunks due
        for a re-attempt, oldest dispatch first, each only when its source's
        budget (parked chunks excluded) has room. A re-attempt may start the
        transfer, so it takes the budget until its outcome: a chunk still
        unregistered parks again and leaves it. A source whose oldest due
        chunk does not fit takes no later one this pass (age order)."""
        if not self._stage3_pending_submits:
            return
        used = self._stage3_chunk_used()
        blocked: set[str] = set()
        # Request-owned split chunks are paced by a chunk window per source
        # (`_plan_stage3_owned_chunks`), packed chunks by the byte budget.
        owned_window = (
            self._stage3_owned_chunk_window
            if self._stage3_packed is None and self._stage3_owned_split()
            else 0
        )
        # `_stage3_chunk_inflight` keeps dispatch order: the age order.
        for req_id, (address, cost) in list(self._stage3_chunk_inflight.items()):
            pending = self._stage3_pending_submits.get(req_id)
            if pending is None or address in blocked:
                continue
            if (
                now - pending.last_attempt_s
                < _STAGE3_REGISTRATION_REATTEMPT_MIN_INTERVAL_S
            ):
                # Not yet ready as of its last attempt: no claim.
                continue
            if self._stage3_parked_status_probe and not self._stage3_parked_due(
                pending, now
            ):
                # Registration not reported yet: no claim, no RPC.
                continue
            if self._stage3_pull_park_free:
                # STAGE3_PULL_PARK_FREE_KEY: no budget until its outcome.
                del self._stage3_pending_submits[req_id]
                self._stage3_reattempts.add(req_id)
                self._dispatch_stage3_load_submit(pending)
                continue
            if owned_window:
                count, nbytes = used.get(address, (0, 0))
                fits = count < owned_window
                if fits:
                    used[address] = (count + 1, nbytes)
            else:
                fits = self._stage3_chunk_fits(used, address, cost)
            if not fits:
                blocked.add(address)
                continue
            del self._stage3_pending_submits[req_id]
            self._dispatch_stage3_load_submit(pending)

    def _stage3_chunk_address(self, chunk_id: str) -> str:
        meta = self._stage3_submitted_load_metas[chunk_id]
        return str(meta.src_controller_address).strip()

    def _stop_stage3_chunked_loads(self) -> None:
        """A failed or aborted chunked pull issues no more chunks: its queued
        and parked chunks are dropped (their registrations cancelled) and
        in-flight ones run to a terminal, as aborted loads."""
        for parent, state in self._stage3_chunked.items():
            if parent in self._stage3_finished_loads_pending_cleanup:
                state.aborted = True
            if state.failed or state.aborted:
                self._stage3_finished_loads_pending_cleanup.update(state.pending)

    def _settle_stage3_chunked_loads(self) -> None:
        """Folds chunk terminals into their request: the request turns
        terminal (done, or failed with every block) once no chunk is
        pending. Chunk IDs never reach the scheduler."""
        if not self._stage3_chunked:
            return
        for parent, state in list(self._stage3_chunked.items()):
            for chunk_id in list(state.pending):
                if (
                    chunk_id not in self._stage3_terminal_loads
                    or chunk_id in self._stage3_tp_submits
                ):
                    continue
                state.pending.discard(chunk_id)
                if chunk_id in self._failed_recving:
                    state.failed = True
                    meta = self._stage3_submitted_load_metas.get(chunk_id)
                    if meta is not None and (
                        not self._stage3_sharded_consumer() or self.tp_rank == 0
                    ):
                        self._stage3_release_producer_registration(chunk_id, meta)
                self._drop_stage3_chunk_state(chunk_id)
            if state.failed and not state.aborted:
                self._stop_stage3_chunked_loads()
            if state.pending:
                continue
            del self._stage3_chunked[parent]
            self._stage3_terminal_loads.add(parent)
            if state.failed:
                self._failed_recving.add(parent)
                self._failed_block_ids.update(self._load_block_ids.get(parent, ()))
            elif not state.aborted:
                self._done_recving.add(parent)
            start = self._stage3_load_start_times.get(parent)
            logger.info(
                "%s",
                json.dumps(
                    {
                        "event": "raiden_stage3_chunked_pull_complete",
                        "destination_req_id": parent,
                        "failed": state.failed,
                        "aborted": state.aborted,
                        "reshard_e2e_latency_ms": (
                            None
                            if start is None
                            else (time.perf_counter() - start) * 1000
                        ),
                    },
                    sort_keys=True,
                ),
            )

    def _drop_stage3_chunk_state(self, chunk_id: str) -> None:
        """Drops a terminal chunk's worker state (its packed rows retire on
        their own)."""
        self._stage3_load_chunk_parent.pop(chunk_id, None)
        self._stage3_chunk_inflight.pop(chunk_id, None)
        self._stage3_chunk_rank.pop(chunk_id, None)
        self._stage3_reattempts.discard(chunk_id)
        meta = self._stage3_submitted_load_metas.pop(chunk_id, None)
        self._drop_stage3_owned_parts(
            chunk_id, None if meta is None else meta.source_req_id
        )
        source_req_id = self._stage3_source_req_ids.pop(chunk_id, None)
        if self._stage3_destination_req_ids.get(source_req_id) == chunk_id:
            del self._stage3_destination_req_ids[source_req_id]
        for table in (
            self._load_block_ids,
            self._stage3_submitted_loads,
            self._stage3_submitted_load_tokens,
            self._stage3_load_start_times,
            self._stage3_pending_controller_failures,
            self._stage3_pending_submits,
            self._stage3_deferred_native_failures,
        ):
            table.pop(chunk_id, None)
        for members in (
            self._done_recving,
            self._failed_recving,
            self._reported_recving,
            self._suppress_done_recving,
            self._stage3_controller_accepted,
            self._stage3_terminal_loads,
            self._stage3_finished_loads_pending_cleanup,
        ):
            members.discard(chunk_id)

    def _dispatch_one_stage3_load(
        self,
        *,
        destination_req_id: str,
        req_meta: _Stage3LoadMeta,
        dst_transfer_blocks: list[int],
        dst_controller_address: str,
        tp_group: Any,
        synchronous: bool,
        dst_units: list | None = None,
        sync_landings: bool = True,
    ) -> None:
        """``dst_units`` overrides the destination unit list (request-owned
        decode: the owner's unit only)."""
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
                    dst_units=(
                        dst_units
                        if dst_units is not None
                        else self._raiden_destination_work_units()
                    ),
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
                dst_units
                if dst_units is not None
                else self._raiden_destination_work_units()
                if tp_group is not None
                else [self._raiden_work_unit]
            ),
            defer_deadline=(None if defer_wait_s is None else now + defer_wait_s),
            first_attempt_s=now,
            transfer_blocks=list(dst_transfer_blocks),
        )
        if tp_group is not None:
            if sync_landings:
                self._stage3_sync_landings(tp_group)
            pending.task = self._stage_stage3_submit_task(pending, synchronous)
            batch_collect = self.__dict__.get("_stage3_batch_stage_collect")
            if batch_collect is not None and not synchronous:
                batch_collect.append((destination_req_id, local_blocks, pending))
                return
            if _can_use_fast_cpu_all_reduce(tp_group):
                flag = torch.tensor(
                    [1 if pending.task is not None else 0], dtype=torch.int32
                )
                torch.distributed.all_reduce(
                    flag,
                    op=torch.distributed.ReduceOp.MIN,
                    group=tp_group.cpu_group,
                )
                all_ready = bool(int(flag.item()))
            else:
                ready: list[bool | None] = [None] * int(tp_group.world_size)
                torch.distributed.all_gather_object(
                    ready, pending.task is not None, group=tp_group.cpu_group
                )
                all_ready = all(ready)
            if not all_ready:
                self._record_stage3_load_failure(destination_req_id, local_blocks)
                return
        with TraceAnnotation(
            "KV_Cache_Decode_Submit_Load",
            uuid=uuid,
            request_id=str(destination_req_id),
            source_req_id=str(source_req_id),
            num_tokens=num_tokens,
            num_blocks=len(local_blocks),
        ):
            self._dispatch_stage3_load_submit(pending, synchronous)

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
                if _use_raiden_glm_admission() or _use_raiden_minimax_admission():
                    transfer_tags = self._stage3_slot_transfer_tags(req_meta)
                else:
                    transfer_tags = self._stage3_fa_registration_tags()
                transfer_blocks = (
                    pending.transfer_blocks
                    if pending.transfer_blocks is not None
                    else local_blocks
                )
                transfer_tags = self._stage3_owned_slab_tags(
                    transfer_tags, local_blocks
                )
                dst_blocks, dst_counts = self._stage3_tag_dst_blocks(
                    transfer_tags, transfer_blocks, local_blocks
                )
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
            fa_skip_bytes, clip_kwargs = self._stage3_dst_skip_bytes(
                skip_tokens, transfer_tags, fa_tag_count
            )
            dst_mem_type = self._raiden_hbm_memory_type()
            owned_parts = None
            if self._stage3_owned_split() and not _use_raiden_dsv4_admission():
                owned_parts = []
                for part in self._stage3_owned_transfers(
                    source_req_id=source_req_id,
                    uuid=uuid,
                    dst_units=list(pending.dst_units),
                    transfer_tags=transfer_tags,
                    transfer_blocks=transfer_blocks,
                    engine_blocks=local_blocks,
                    skip_tokens=int(skip_tokens or 0),
                ):
                    _, part_clip = self._stage3_dst_skip_bytes(
                        skip_tokens, part["tags"], len(part["tags"])
                    )
                    owned_parts.append((part, part_clip))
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
        call_kwargs = dict(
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
        )
        calls = [call_kwargs]
        if owned_parts is not None:
            # Request-owned two-part load: the target part first, then the
            # draft part (the producer registers the draft part first, so
            # it is present once the target part's registrations are).
            calls = []
            for part, part_clip in owned_parts:
                kwargs = {
                    k: v for k, v in call_kwargs.items() if k != "dst_skip_bytes"
                }
                kwargs.update(
                    dst_units=part["dst_units"],
                    req_id=part["req_id"],
                    uuid=part["uuid"],
                    dst_device_block_ids=part["dst_blocks"],
                    transfer_pool_tags=part["tags"],
                    dst_block_counts=part["dst_counts"],
                    **part_clip,
                )
                calls.append(kwargs)
        return _Stage3SubmitTask(
            pending=pending,
            skip_tokens=skip_tokens,
            fa_skip_bytes=fa_skip_bytes,
            source_units=len(src_units),
            facade=source_facade,
            call_kwargs=calls[0],
            retry_inline=pending.defer_deadline is None or synchronous,
            extra_calls=tuple(calls[1:]),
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
        # Request-owned split chunks (DDP3) use disjoint request IDs, shadow
        # slots, target blocks, and pre-allocated draft-landing rows, so
        # concurrent submit workers avoid the ~185ms/chunk (~5.4 chunks/s)
        # single-thread controller RPC ceiling.
        num_workers = (
            1
            if (
                self._stage3_sharded_consumer()
                and not self._stage3_kimi
                and not self._stage3_owned_split()
            )
            else self._stage3_submit_workers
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
        armed = False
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
            for extra in task.extra_calls:
                # A later part of a request-owned load: the first part's
                # receiver is armed, so any failure from here is post-arm.
                # Its registration precedes the first part's on every
                # producer rank; the bounded retry covers a straggler.
                armed = True
                accepted = self._start_stage3_transfer_with_d5_retry(
                    task.facade, **extra
                )
                if accepted is not True:
                    raise RuntimeError(
                        "source controller rejected Stage-3 transfer part "
                        f"{extra.get('req_id')}"
                    )
        except Exception as exc:  # pylint: disable=broad-except
            error = exc
            if self._stage3_source_down(address, exc):
                self._mark_stage3_source_unreachable(address)
        return _Stage3SubmitOutcome(
            task=task,
            error=error,
            submit_ms=(time.perf_counter() - start_submit) * 1000,
            attempted_at=attempted_at,
            armed=armed,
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
        # A re-attempt that parks again leaves the budget as parked; one
        # that started its transfer now holds it.
        self._stage3_reattempts.discard(destination_req_id)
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
            missing_registration = (
                "Missing producer block registration" in str(exc)
                and not outcome.armed
            )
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
                pending.probe_ready = False
                self._stage3_pending_submits[destination_req_id] = pending
                return
            cancelled_registration = (
                str(exc)
                == (
                    "Remote Controller Server execution failed: Request block "
                    "registration was cancelled for "
                    f"req_id={task.call_kwargs['req_id']}, "
                    f"uuid={task.call_kwargs['uuid']}"
                )
                and destination_req_id not in self._stage3_controller_accepted
                and destination_req_id not in self._stage3_pending_controller_failures
                and not outcome.armed
            )
            unsent_connection_failure = (
                str(exc)
                == (
                    "Control RPC connection failed before sending request to "
                    f"{pending.req_meta.src_controller_address.strip()}"
                )
                and destination_req_id not in self._stage3_controller_accepted
                and destination_req_id not in self._stage3_pending_controller_failures
                and not outcome.armed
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
        for req_id, state in states.items():
            self._stage3_tp_submits.remove(req_id)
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
        if self._stage3_parked_status_probe:
            self._probe_stage3_parked_registrations(now)
        if self._stage3_pull_park_exempt:
            # Parked pull chunks re-attempt within the in-flight budget.
            self._stage3_readmit_parked_chunks(now)
        for destination_req_id in list(self._stage3_pending_submits):
            pending = self._stage3_pending_submits[destination_req_id]
            if self._stage3_pull_park_exempt and (
                destination_req_id in self._stage3_chunk_inflight
            ):
                continue
            if (
                now - pending.last_attempt_s
                < _STAGE3_REGISTRATION_REATTEMPT_MIN_INTERVAL_S
            ):
                continue
            if self._stage3_parked_status_probe and not self._stage3_parked_due(
                pending, now
            ):
                continue
            del self._stage3_pending_submits[destination_req_id]
            self._dispatch_stage3_load_submit(pending)

    def _stage3_parked_due(self, pending: _Stage3PendingSubmit, now: float) -> bool:
        """`STAGE3_PARKED_STATUS_PROBE_KEY`: whether a parked load may be
        re-attempted: its registration was reported, it has no staged call
        to probe, or its wait deadline passed (the re-attempt then resolves
        it through the usual missing-registration outcome)."""
        if pending.probe_ready or pending.task is None:
            return True
        if pending.defer_deadline is not None and now >= pending.defer_deadline:
            return True
        self._stage3_parked_probe_stats["held"] += 1
        return False

    @staticmethod
    def _stage3_parked_probe_key(pending: _Stage3PendingSubmit) -> tuple[str, int]:
        """The registration key that the first start_transfer of the parked
        load names (the target part of a request-owned split load, whose
        registration follows the draft part's)."""
        kwargs = pending.task.call_kwargs
        return (str(kwargs["req_id"]), int(kwargs["uuid"]))

    def _probe_stage3_parked_registrations(self, now: float) -> None:
        """`STAGE3_PARKED_STATUS_PROBE_KEY`: applies finished probes, then
        starts one batched get_request_block_status probe per source
        controller (at most one in flight, paced by the re-attempt interval)
        for every parked load that is not ready. A source whose facade has
        no probe, or whose probe fails, falls back to blind re-attempts."""
        self._apply_stage3_parked_probes(now)
        if not self._stage3_pending_submits:
            return
        by_source: dict[str, tuple[Any, list[tuple[str, int]]]] = {}
        for pending in self._stage3_pending_submits.values():
            task = pending.task
            if pending.probe_ready or task is None:
                continue
            address = str(task.call_kwargs.get("src_controller_address", ""))
            if address in self._stage3_parked_probe_jobs or (
                now - self._stage3_parked_probe_last.get(address, 0.0)
                < _STAGE3_REGISTRATION_REATTEMPT_MIN_INTERVAL_S
            ):
                continue
            entry = by_source.setdefault(address, (task.facade, []))
            entry[1].append(self._stage3_parked_probe_key(pending))
        for address, (facade, keys) in by_source.items():
            probe = getattr(facade, "get_request_block_status", None)
            if probe is None or self._stage3_source_unreachable(address):
                self._mark_stage3_parked_ready(set(keys))
                continue
            self._stage3_parked_probe_last[address] = now
            self._stage3_parked_probe_stats["probes"] += 1
            self._stage3_parked_probe_stats["keys"] += len(keys)
            self._stage3_parked_probe_jobs[address] = (
                self._stage3_parked_probe_submit(
                    lambda probe=probe, keys=keys: [int(s) for s in probe(keys)]
                ),
                keys,
            )
        # An inline (or already finished) probe applies in this same step.
        self._apply_stage3_parked_probes(now)

    def _stage3_parked_probe_submit(self, fn: Callable[[], list[int]]) -> Any:
        if self._stage3_parked_probe_pool is None:
            from concurrent.futures import ThreadPoolExecutor

            self._stage3_parked_probe_pool = ThreadPoolExecutor(
                max_workers=8,
                thread_name_prefix=f"raiden-stage3-probe-r{self.tp_rank}",
            )
        return self._stage3_parked_probe_pool.submit(fn)

    def _apply_stage3_parked_probes(self, now: float) -> None:
        for address, (future, keys) in list(self._stage3_parked_probe_jobs.items()):
            if not future.done():
                continue
            del self._stage3_parked_probe_jobs[address]
            try:
                statuses = future.result()
                if len(statuses) != len(keys):
                    raise RuntimeError(
                        f"{len(statuses)} statuses for {len(keys)} keys"
                    )
            except Exception as exc:  # pylint: disable=broad-except
                logger.warning(
                    "Stage-3 parked-chunk status probe failed for %d keys at "
                    "%s; re-attempting them blindly: %s",
                    len(keys),
                    address,
                    exc,
                )
                self._stage3_parked_probe_stats["probe_errors"] += 1
                self._mark_stage3_parked_ready(set(keys))
                continue
            ready = {
                key
                for key, status in zip(keys, statuses)
                if status != _STAGE3_REGISTRY_STATUS_UNKNOWN
            }
            self._mark_stage3_parked_ready(ready)
        if now - self._stage3_parked_probe_log_s >= 10.0:
            self._stage3_parked_probe_log_s = now
            stats = self._stage3_parked_probe_stats
            logger.info(
                "%s",
                json.dumps(
                    {
                        "event": "raiden_stage3_parked_probe",
                        "tp_rank": self.tp_rank,
                        "parked": len(self._stage3_pending_submits),
                        "probes": stats["probes"],
                        "keys": stats["keys"],
                        "ready": stats["ready"],
                        "held": stats["held"],
                        "probe_errors": stats["probe_errors"],
                        "submit_queue": self._stage3_submit_queue.qsize(),
                    }
                ),
            )

    def _mark_stage3_parked_ready(self, keys: set[tuple[str, int]]) -> None:
        if not keys:
            return
        for pending in self._stage3_pending_submits.values():
            if (
                pending.task is not None
                and not pending.probe_ready
                and self._stage3_parked_probe_key(pending) in keys
            ):
                pending.probe_ready = True
                self._stage3_parked_probe_stats["ready"] += 1

    def _stage3_owned_dst_units(self, owner: int) -> list:
        """Destination units of a request-owned load: the owner first
        (ordinal 0, the target caches' spans), then, with a DSpark draft,
        every rank in tp_rank order (ordinal 1 + rank, the draft's absolute
        head units, `lower_request_owned_draft_spans`), so the owner's unit
        is listed twice; under draft slabs, every unit once, owner first."""
        units = self._raiden_destination_work_units()
        if self._stage3_owned_draft is None:
            return [units[owner]]
        if self._stage3_owned_slabs:
            # Draft slabs: every unit once, rotated so the owner is ordinal 0
            # (the target spans); the producer lowers owner o's draft slab tag
            # with rank r at ordinal (r - o) mod P
            # (`_rotate_owned_draft_units`). The native controller refuses
            # duplicate dst_units.
            return [units[(owner + k) % len(units)] for k in range(len(units))]
        return [units[owner], *units]

    def _stage3_owned_split(self) -> bool:
        """Whether request-owned loads move in two transfers (target part to
        the owner's unit, draft part to every unit): under draft slabs with
        a DSpark draft. The controller requires every tag of one transfer to
        cover every destination unit with uniform extents."""
        return bool(self._stage3_owned_slabs) and self._stage3_owned_draft is not None

    def _stage3_owned_transfers(
        self,
        *,
        source_req_id: str,
        uuid: int,
        dst_units: Sequence[Any],
        transfer_tags: Sequence[str],
        transfer_blocks: Sequence[int],
        engine_blocks: Sequence[int],
        skip_tokens: int = 0,
    ) -> list[dict[str, Any]]:
        """The transfers of one request-owned load, in submit order: the
        target part (target tags to ``dst_units[0]``, the owner) then the
        draft part (the owner's draft slab tags to every unit, owner first).
        Each names its part's producer registration
        (`tags.owned_part_req_id`, `tags.owned_part_uuid`)."""
        rtags = _rtags

        draft = [t for t in transfer_tags if rtags.is_draft_tag(t)]
        target = [t for t in transfer_tags if not rtags.is_draft_tag(t)]
        if not draft or not target:
            raise RuntimeError(
                "request-owned two-part load needs target and draft tags: "
                f"{list(transfer_tags)}"
            )
        if _stage3_draft_packed_enabled(getattr(self, "vllm_config", None)):
            # stage3_draft_packed: the packed draft tag alone carries every
            # draft layer.
            draft = _stage3_packed_draft_tags(draft)
            if not draft:
                raise RuntimeError(
                    "stage3_draft_packed: no packed draft tag registered"
                )
        out = []
        for part, tags, units in (
            (rtags.OWNED_TARGET_PART, target, list(dst_units[:1])),
            (
                rtags.OWNED_DRAFT_PART,
                draft,
                # Owner 0's draft tag carries rank r at ordinal r: the units in
                # rank order.
                self._stage3_owned_dst_units(0)
                if _stage3_draft_single_tag(getattr(self, "vllm_config", None))
                else list(dst_units),
            ),
        ):
            dst_blocks, dst_counts = self._stage3_tag_dst_blocks(
                tags, transfer_blocks, engine_blocks
            )
            if part == rtags.OWNED_DRAFT_PART and self._stage3_draft_landing:
                dst_blocks = self._stage3_land_draft_part(
                    rtags.owned_part_req_id(source_req_id, part), dst_blocks
                )
            if (
                part == rtags.OWNED_TARGET_PART
                and getattr(self, "_stage3_target_landing", None) is not None
            ):
                dst_blocks = self._stage3_land_target_part(
                    source_req_id, dst_blocks, engine_blocks, skip_tokens
                )
                dst_counts = [len(dst_blocks)]
            out.append(
                {
                    "part": part,
                    "req_id": rtags.owned_part_req_id(source_req_id, part),
                    "uuid": rtags.owned_part_uuid(uuid, part),
                    "dst_units": units,
                    "tags": list(tags),
                    "dst_blocks": dst_blocks,
                    "dst_counts": dst_counts,
                }
            )
        return out

    def _track_stage3_owned_parts(
        self, destination_req_id: str, source_req_id: str, owner: int
    ) -> None:
        """Binds both part registration IDs to the destination request and
        records the parts whose native terminal this rank awaits: the
        owner receives both transfers, every other rank the draft's."""
        from vllm_torchtpu.distributed.kv_transfer.raiden import tags as rtags

        parts = {rtags.owned_part_req_id(source_req_id, rtags.OWNED_DRAFT_PART)}
        if owner == self.tp_rank:
            parts.add(
                rtags.owned_part_req_id(source_req_id, rtags.OWNED_TARGET_PART)
            )
        for part in (rtags.OWNED_TARGET_PART, rtags.OWNED_DRAFT_PART):
            self._stage3_destination_req_ids[
                rtags.owned_part_req_id(source_req_id, part)
            ] = destination_req_id
        self._stage3_owned_parts[destination_req_id] = (parts, [False])

    def _drop_stage3_owned_parts(
        self, destination_req_id: str, source_req_id: str | None
    ) -> None:
        if self._stage3_owned_parts.pop(destination_req_id, None) is None:
            return
        if source_req_id is None:
            return
        from vllm_torchtpu.distributed.kv_transfer.raiden import tags as rtags

        for part in (rtags.OWNED_TARGET_PART, rtags.OWNED_DRAFT_PART):
            part_id = rtags.owned_part_req_id(source_req_id, part)
            if self._stage3_destination_req_ids.get(part_id) == destination_req_id:
                del self._stage3_destination_req_ids[part_id]

    def _stage3_land_target_part(
        self,
        source_req_id: str,
        pages: Sequence[int],
        engine_blocks: Sequence[int],
        skip_tokens: int,
    ) -> list[int]:
        """stage3_target_packed: landing rows for a target part's owner
        pages (every rank allocating alike), recorded until the part's
        terminal. ``pages`` already start after a decode-local prefix
        (``skip_tokens``), which the transfer clips at the source via
        dst_skip_bytes: every landing row holds a suffix page and is unpacked."""
        from vllm_torchtpu.distributed.kv_transfer.raiden import owned_packed
        from vllm_torchtpu.distributed.kv_transfer.raiden import tags as rtags

        landing = self._stage3_target_landing
        owner, _ = self._stage3_request_owner(list(engine_blocks))
        page_tokens = int(self.vllm_config.cache_config.block_size) * max(
            1, int(self.vllm_config.parallel_config.decode_context_parallel_size or 1)
        )
        prefix_pages = max(0, int(skip_tokens)) // page_tokens
        part_id = rtags.owned_part_req_id(source_req_id, rtags.OWNED_TARGET_PART)
        rows = landing.take(
            part_id,
            pages,
            draft_part=rtags.owned_part_req_id(
                source_req_id, rtags.OWNED_DRAFT_PART
            ),
            owner=int(owner) == int(self.tp_rank),
            prefix_pages=prefix_pages,
        )
        return owned_packed.landing_blocks(rows, self._stage3_target_split)

    def _stage3_finish_target_landing(self, part_req_id: str, *, copy: bool) -> None:
        """A target part's terminal (the owner): unpack its landing rows into
        its target pages (``copy``, a completed part), flush the deferred
        unpack graph onto the TPU stream before recording the fence event,
        and retire them."""
        landing = self._stage3_target_landing
        staging = self._stage3_target_unpack

        def _unpack_and_flush(rows: Sequence[int], pages: Sequence[int]) -> None:
            staging.unpack(list(rows), list(pages))
            synchronize_tensors(staging.pools, wait=False)

        landing.finish(
            part_req_id,
            _unpack_and_flush if copy else None,
            fence=record_fence_event,
        )

    def _stage3_finish_target_landings_batch(self, done: Sequence[str]) -> None:
        """Coalesces all completed target parts in one drain step into a
        single `staging.unpack`, one `synchronize_tensors` flush, and one
        shared `record_fence_event`."""
        landing = self._stage3_target_landing
        staging = self._stage3_target_unpack
        if landing is None or not landing.held:
            return

        def _unpack_and_flush(rows: Sequence[int], pages: Sequence[int]) -> None:
            staging.unpack(list(rows), list(pages))
            synchronize_tensors(staging.pools, wait=False)

        landing.finish_batch(
            [str(r) for r in done],
            _unpack_and_flush,
            fence=record_fence_event,
        )

    def _stage3_sync_landings(self, tp_group: Any) -> None:
        """Frees retired draft and target landing rows across TP ranks in one
        fused all_gather_object when both landings are active on TP > 1."""
        has_draft = bool(getattr(self, "_stage3_draft_landing", None))
        target_landing = getattr(self, "_stage3_target_landing", None)
        if not has_draft and target_landing is None:
            return
        if (
            tp_group is None
            or int(getattr(tp_group, "world_size", 1)) <= 1
            or not (has_draft and target_landing is not None)
        ):
            if has_draft:
                self._stage3_sync_landing(tp_group)
            if target_landing is not None:
                self._stage3_sync_target_landing(tp_group)
            return
        retired = self._stage3_draft_landing_retired
        fences = getattr(self, "_stage3_draft_landing_fences", None)
        draft_ready = set()
        for part in retired:
            fence = None if fences is None else fences.get(part)
            if fence is None or event_is_retired(fence):
                if fences is not None:
                    fences.pop(part, None)
                draft_ready.add(part)
        target_ready = target_landing.ready(event_is_retired)
        draft_common: set[str] | None = None
        target_common: set[str] | None = None
        if _can_use_fast_cpu_all_reduce(tp_group):
            draft_held = getattr(self, "_stage3_draft_landing_rows", ())
            d_all = sorted(set(draft_held) | set(retired))
            t_all = sorted(
                set(getattr(target_landing, "held", ()))
                | set(getattr(target_landing, "retired", ()))
            )
            n_d = len(d_all)
            n_t = len(t_all)
            vec = [0] * (8 + _FAST_SYNC_MAX_PARTS)
            if n_d + n_t > _FAST_SYNC_MAX_PARTS:
                vec[0] = -1
            else:
                payload = ("\0".join(d_all) + "\1" + "\0".join(t_all)).encode("utf-8")
                digest = int.from_bytes(
                    hashlib.blake2b(payload, digest_size=8).digest(), "little"
                )
                h1 = digest & 0x3FFFFFFF
                h2 = (digest >> 30) & 0x3FFFFFFF
                vec[0], vec[1] = n_d, -n_d
                vec[2], vec[3] = n_t, -n_t
                vec[4], vec[5] = h1, -h1
                vec[6], vec[7] = h2, -h2
                for i, part in enumerate(d_all):
                    if part in draft_ready:
                        vec[8 + i] = 1
                for j, part in enumerate(t_all):
                    if part in target_ready:
                        vec[8 + n_d + j] = 1
            vec_t = torch.tensor(vec, dtype=torch.int32)
            torch.distributed.all_reduce(
                vec_t,
                op=torch.distributed.ReduceOp.MIN,
                group=tp_group.cpu_group,
            )
            v = vec_t.tolist()
            if (
                v[0] >= 0
                and v[0] == -v[1]
                and v[2] >= 0
                and v[2] == -v[3]
                and v[4] == -v[5]
                and v[6] == -v[7]
                and (v[0] + v[2]) <= _FAST_SYNC_MAX_PARTS
            ):
                draft_common = {
                    part for i, part in enumerate(d_all) if v[8 + i] == 1
                }
                target_common = {
                    part for j, part in enumerate(t_all) if v[8 + n_d + j] == 1
                }
        if draft_common is None or target_common is None:
            seen: list[Any] = [None] * int(tp_group.world_size)
            torch.distributed.all_gather_object(
                seen,
                (sorted(draft_ready), sorted(target_ready)),
                group=tp_group.cpu_group,
            )
            draft_common = set((seen[0] or ((), ()))[0] or ())
            target_common = set((seen[0] or ((), ()))[1] or ())
            for pair in seen[1:]:
                d_ids, t_ids = pair or ((), ())
                draft_common &= set(d_ids or ())
                target_common &= set(t_ids or ())
        for part in sorted(draft_common):
            rows = retired.pop(part, None)
            if rows:
                self._stage3_draft_landing_free[:0] = rows
        target_landing.free_common(target_common)

    def _stage3_sync_target_landing(self, tp_group: Any) -> None:
        """Frees the target landing rows every TP rank retired (as
        `_stage3_sync_landing` for the draft's)."""
        landing = self._stage3_target_landing
        # Only rows whose unpack ran: the next transfer into them is native.
        retired = landing.ready(event_is_retired)
        if tp_group is None or int(getattr(tp_group, "world_size", 1)) <= 1:
            common = set(retired)
        else:
            seen: list[Any] = [None] * int(tp_group.world_size)
            torch.distributed.all_gather_object(
                seen, sorted(retired), group=tp_group.cpu_group
            )
            common = set(seen[0] or ())
            for ids in seen[1:]:
                common &= set(ids or ())
        landing.free_common(common)

    def _stage3_land_draft_part(
        self, part_req_id: str, slab_rows: Sequence[int]
    ) -> list[int]:
        """Draft landing: landing rows for a draft part's slab view rows
        (one per distinct row, the same row for a row repeated across draft
        tags), recorded until the part's native terminal. Too few free
        landing rows raise (`_plan_stage3_owned_chunks` dispatches only what
        the free rows cover)."""
        distinct = list(dict.fromkeys(int(r) for r in slab_rows))
        entry = self._stage3_draft_landing_rows.get(part_req_id)
        if entry is not None and entry[1] == distinct:
            # A restage (rank 0 only, `_dispatch_stage3_load_submit`) keeps
            # its rows so every rank's record stays rank 0's.
            to_landing = dict(zip(entry[1], entry[0]))
            return [to_landing[int(r)] for r in slab_rows]
        self._stage3_finish_landing(part_req_id, copy=False)  # a resubmit
        free = self._stage3_draft_landing_free
        if len(distinct) > len(free):
            # The native draft pools wrap the landing buffers (block = landing
            # row), so slab view rows are out of their range: fail staging
            # (before any controller contact) rather than submit them.
            raise RuntimeError(
                f"draft landing: {len(free)} rows free, part {part_req_id} "
                f"needs {len(distinct)}"
            )
        taken = free[-len(distinct):] if distinct else []
        del free[len(free) - len(distinct):]
        to_landing = dict(zip(distinct, taken))
        self._stage3_draft_landing_rows[part_req_id] = (list(taken), distinct)
        return [to_landing[int(r)] for r in slab_rows]

    def _stage3_finish_landing(self, part_req_id: str, *, copy: bool) -> None:
        """A draft part's terminal under draft landing: copy its landing rows
        to the slab view rows of every draft layer (``copy``, a completed
        part), flush + fence the async device reads of the landing rows, and
        retire them."""
        entry = self._stage3_draft_landing_rows.pop(part_req_id, None)
        if entry is None:
            return
        landing_rows, slab_rows = entry
        try:
            if copy and landing_rows:
                written = self._stage3_copy_landing(landing_rows, slab_rows)
                if written:
                    synchronize_tensors(written, wait=False)
                    fences = getattr(self, "_stage3_draft_landing_fences", None)
                    if fences is not None:
                        fences[part_req_id] = record_fence_event()
        finally:
            # Not free yet: another rank may still be landing this part's
            # bytes in these rows (`_stage3_sync_landing` frees them).
            self._stage3_draft_landing_retired.setdefault(part_req_id, []).extend(
                landing_rows
            )

    def _stage3_sync_landing(self, tp_group: Any) -> None:
        """Frees the landing rows of parts terminal (and whose unpack fence
        has retired) on every TP rank, in part ID order, at a point every
        rank reaches together (before staging a load). Prepends freed rows
        for FIFO rotation so newly unpacked rows are not reused immediately."""
        retired = self._stage3_draft_landing_retired
        fences = getattr(self, "_stage3_draft_landing_fences", None)
        ready = set()
        for part in retired:
            fence = None if fences is None else fences.get(part)
            if fence is None or event_is_retired(fence):
                if fences is not None:
                    fences.pop(part, None)
                ready.add(part)
        if tp_group is None or int(getattr(tp_group, "world_size", 1)) <= 1:
            common = ready
        else:
            seen: list[Any] = [None] * int(tp_group.world_size)
            torch.distributed.all_gather_object(
                seen, sorted(ready), group=tp_group.cpu_group
            )
            common = set(seen[0] or ())
            for ids in seen[1:]:
                common &= set(ids or ())
        for part in sorted(common):
            rows = retired.pop(part, None)
            if rows:
                self._stage3_draft_landing_free[:0] = rows

    def _stage3_copy_landing(
        self, landing_rows: Sequence[int], slab_rows: Sequence[int]
    ) -> list[Any]:
        """Device copy of landing rows to slab view rows, per draft layer, in
        fixed-size chunks (`_DRAFT_LANDING_COPY_ROWS`, the tail padded by
        repeating its last pair) through the in-place Pallas scatter."""
        from vllm_torchtpu.kernels.partial_kv_update import pallas_index_copy_

        if getattr(self, "_stage3_draft_packed_buf", None) is not None:
            return self._stage3_copy_packed_landing(landing_rows, slab_rows)
        ctx = self.runner.vllm_config.compilation_config.static_forward_context
        step = _DRAFT_LANDING_COPY_ROWS
        n = len(landing_rows)
        written: list[Any] = []
        for name, buf in self._stage3_draft_landing.items():
            module = ctx.get(name)
            view = getattr(module, "kv_cache", None)
            if isinstance(view, (list, tuple)):
                view = view[0] if view else None
            if view is None:
                raise RuntimeError(f"draft landing: layer {name} has no kv cache")
            written.append(view)
            for start in range(0, n, step):
                src = list(landing_rows[start : start + step])
                dst = list(slab_rows[start : start + step])
                pad = step - len(src)
                src += [src[-1]] * pad
                dst += [dst[-1]] * pad
                src_t = torch.tensor(src, dtype=torch.int64, device=buf.device)
                vals = buf.index_select(0, src_t)
                if not getattr(self, "_stage3_landing_eager", False):
                    try:
                        dst_t = torch.tensor(dst, dtype=torch.int32, device=view.device)
                        pallas_index_copy_(view, dst_t, vals)
                        continue
                    except Exception as exc:  # noqa: BLE001 - fall back once
                        self._stage3_landing_eager = True
                        logger.warning(
                            "draft landing: Pallas scatter failed (%s); "
                            "copying with index_copy_",
                            repr(exc)[:300],
                        )
                dst_t = torch.tensor(dst, dtype=torch.int64, device=view.device)
                view.index_copy_(0, dst_t, vals)
        return written

    def _stage3_copy_packed_landing(
        self, landing_rows: Sequence[int], slab_rows: Sequence[int]
    ) -> list[Any]:
        """stage3_draft_packed: `_stage3_copy_landing` from the packed
        landing rows. Per fixed-size chunk of rows (the tail padded by
        repeating its last pair) one gather of the packed rows, then per
        draft layer its pieces (`draft_packed.unpack_layer`, a byte copy)
        scattered to the layer's slab view rows."""
        from vllm_torchtpu.distributed.kv_transfer.raiden.draft_packed import (
            unpack_layer,
        )
        from vllm_torchtpu.kernels.partial_kv_update import (
            pallas_index_copy_,
            pallas_unpack_packed_draft_landing_,
        )

        ctx = self.runner.vllm_config.compilation_config.static_forward_context
        buf = self._stage3_draft_packed_buf
        layout = self._stage3_draft_packed_layout
        step = _DRAFT_LANDING_COPY_ROWS
        n = len(landing_rows)
        views = []
        for _, name, _ in self._stage3_draft_packed_layers:
            module = ctx.get(name)
            view = getattr(module, "kv_cache", None)
            if isinstance(view, (list, tuple)):
                view = view[0] if view else None
            if view is None:
                raise RuntimeError(f"draft landing: layer {name} has no kv cache")
            views.append(view)
        use_fused = (
            _draft_packed_fused_unpack_enabled()
            and not getattr(self, "_stage3_landing_eager", False)
            and not getattr(self, "_stage3_packed_draft_fused_failed", False)
        )
        for start in range(0, n, step):
            src = list(landing_rows[start : start + step])
            dst = list(slab_rows[start : start + step])
            pad = step - len(src)
            src += [src[-1]] * pad
            dst += [dst[-1]] * pad
            if use_fused:
                try:
                    pairs_t = torch.tensor(
                        [src, dst], dtype=torch.int32, device=buf.device
                    )
                    pallas_unpack_packed_draft_landing_(views, buf, pairs_t, layout)
                    continue
                except Exception as exc:  # noqa: BLE001 - fall back once
                    self._stage3_packed_draft_fused_failed = True
                    use_fused = False
                    logger.warning(
                        "draft landing: fused packed Pallas unpack failed (%s); "
                        "falling back to per-layer scatter",
                        repr(exc)[:300],
                    )
            src_t = torch.tensor(src, dtype=torch.int64, device=buf.device)
            rows = buf.index_select(0, src_t)
            for layer, view in enumerate(views):
                vals = unpack_layer(rows, layout, layer, tuple(view.shape[1:]))
                vals = vals.contiguous()
                if not getattr(self, "_stage3_landing_eager", False):
                    try:
                        dst_t = torch.tensor(dst, dtype=torch.int32, device=view.device)
                        pallas_index_copy_(view, dst_t, vals)
                        continue
                    except Exception as exc:  # noqa: BLE001 - fall back once
                        self._stage3_landing_eager = True
                        logger.warning(
                            "draft landing: Pallas scatter failed (%s); "
                            "copying with index_copy_",
                            repr(exc)[:300],
                        )
                dst_t = torch.tensor(dst, dtype=torch.int64, device=view.device)
                view.index_copy_(0, dst_t, vals)
        return views

    def _stage3_finish_landings_batch(self, done: Sequence[str]) -> None:
        """Coalesces all completed draft parts in one drain step into a
        single `_stage3_copy_landing` call, one `synchronize_tensors` flush,
        and one shared `record_fence_event`."""
        entries: list[tuple[str, list[int], list[int]]] = []
        all_landing: list[int] = []
        all_slab: list[int] = []
        for req_id in done:
            part_id = str(req_id)
            entry = self._stage3_draft_landing_rows.pop(part_id, None)
            if entry is None:
                continue
            landing_rows, slab_rows = entry
            entries.append((part_id, landing_rows, slab_rows))
            if landing_rows:
                all_landing.extend(landing_rows)
                all_slab.extend(slab_rows)
        if not entries:
            return
        try:
            if all_landing:
                written = self._stage3_copy_landing(all_landing, all_slab)
                if written:
                    synchronize_tensors(written, wait=False)
                    fences = getattr(self, "_stage3_draft_landing_fences", None)
                    if fences is not None:
                        fence = record_fence_event()
                        for part_id, landing_rows, _ in entries:
                            if landing_rows:
                                fences[part_id] = fence
        finally:
            for part_id, landing_rows, _ in entries:
                self._stage3_draft_landing_retired.setdefault(
                    part_id, []
                ).extend(landing_rows)

    def _fold_stage3_owned_parts(
        self, done: Sequence[str], failed: Sequence[str]
    ) -> tuple[list[str], list[str]]:
        """Native terminals of two-part loads: a part's terminal counts
        towards its destination request, whose terminal (one of its part
        IDs, which map to it) is emitted once every part this rank awaits
        is terminal -- failed if any part failed. Other IDs pass through."""
        out_done: list[str] = []
        out_failed: list[str] = []
        if self._stage3_draft_landing_rows:
            self._stage3_finish_landings_batch(done)
            for req_id in failed:
                self._stage3_finish_landing(str(req_id), copy=False)
        target_landing = getattr(self, "_stage3_target_landing", None)
        if target_landing is not None and target_landing.held:
            # stage3_target_packed: the owner unpacks all completed target
            # parts in one coalesced batch; another rank retires its rows at
            # the draft part's terminal (no target terminal reaches it).
            self._stage3_finish_target_landings_batch(done)
            for req_id in done:
                target_landing.retire_for_draft(str(req_id))
            for req_id in failed:
                self._stage3_finish_target_landing(str(req_id), copy=False)
                target_landing.retire_for_draft(str(req_id))
        for req_id, is_failed in [(str(r), False) for r in done] + [
            (str(r), True) for r in failed
        ]:
            destination = self._stage3_destination_req_ids.get(req_id)
            entry = self._stage3_owned_parts.get(destination)
            if entry is None:
                (out_failed if is_failed else out_done).append(req_id)
                continue
            pending, any_failed = entry
            if req_id not in pending:
                continue  # a replayed terminal of a part already counted
            pending.discard(req_id)
            any_failed[0] = any_failed[0] or is_failed
            if not pending:
                (out_failed if any_failed[0] else out_done).append(req_id)
        return out_done, out_failed

    def _stage3_owned_slab_tags(
        self, transfer_tags: Sequence[str], engine_blocks: Sequence[int]
    ) -> list[str]:
        """Under request-owned draft slabs (`rpm.request_owned_draft_slabs`):
        the target tags plus only the request owner's draft slab tags; every
        tag as-is otherwise."""
        if not self._stage3_owned_slabs:
            return list(transfer_tags)
        draft_tag_owner = _rtags.draft_tag_owner

        owner, _ = self._stage3_request_owner(list(engine_blocks))
        if _stage3_draft_single_tag(getattr(self, "vllm_config", None)):
            # Every owner's flat pool is one pool: the draft rides owner 0's
            # tag, its pages the request's view rows (`_stage3_tag_dst_blocks`).
            owner = 0
        return [
            tag
            for tag in transfer_tags
            if draft_tag_owner(tag)[1] in (None, owner)
        ]

    def _stage3_tag_dst_blocks(
        self,
        transfer_tags: Sequence[str],
        transfer_blocks: Sequence[int],
        engine_blocks: Sequence[int],
    ) -> tuple[list[int], list[int]]:
        """Per-tag destination pages: ``transfer_blocks`` for every tag but,
        on a request-owned decode, the DSpark draft's, which keeps the
        engine block ids on every rank."""
        rpm = _rpm
        split_layer_tag = _rtags.split_layer_tag

        dst_blocks: list[int] = []
        dst_counts: list[int] = []
        slab_rows = None
        for tag in transfer_tags:
            # Without slabs a request-owned decode's draft keeps the engine
            # block ids; a draft slab takes the owner-local ids as the target,
            # or, with flat slab pools, the view rows of the engine blocks.
            is_draft = split_layer_tag(tag)[0] in (
                rpm.TAG_MM3_DRAFT,
                rpm.TAG_MM3_DRAFT_PACKED,
            )
            if (
                is_draft
                and self._stage3_owned_slabs
                and self._stage3_owned_slab_flat
            ):
                if slab_rows is None:
                    ppr = int(self._stage3_owned_pages_per_rank)
                    parts = int(self._stage3_owned_slabs)
                    slab_rows = [
                        (int(b) % ppr) * parts + int(b) // ppr for b in engine_blocks
                    ]
                pages = slab_rows
            elif (
                self._stage3_owned_pages_per_rank
                and not self._stage3_owned_slabs
                and is_draft
            ):
                pages = engine_blocks
            else:
                pages = transfer_blocks
            dst_blocks.extend(int(b) for b in pages)
            dst_counts.append(len(pages))
        return dst_blocks, dst_counts

    def _stage3_nonowner_terminals(self) -> list[str]:
        """Request-owned loads this rank does not own whose submission is
        resolved: accepted (or uncertain: the owner's terminal or timeout
        decides) report done here; a recorded failure needs nothing more.
        The scheduler finishes a receive only when every rank reported, so
        the owner's terminal still gates the request."""
        done = []
        for req_id in list(self._stage3_nonowner_loads):
            if req_id in self._stage3_inflight_submits:
                continue
            if req_id in self._stage3_terminal_loads:
                self._stage3_nonowner_loads.discard(req_id)
            elif req_id in self._stage3_controller_accepted:
                self._stage3_nonowner_loads.discard(req_id)
                done.append(req_id)
        return done

    def _stage3_request_owner(self, block_ids: list[int]) -> tuple[int, list[int]]:
        """Owner rank and its local page ids of a request-owned load
        (`byte_spans.request_owned_destination`)."""
        owner, local = _rbyte_spans.request_owned_destination(
            block_ids, self._stage3_owned_pages_per_rank
        )
        if owner >= int(self.tp_size):
            raise ValueError(
                f"request owner {owner} outside the decode's {self.tp_size} ranks"
            )
        return owner, local

    def _raiden_destination_work_units(self) -> list:
        """Every TP worker of this decode engine, in tp_rank order (the
        sibling RaidenIds differ only in transfer_rank = tp_rank)."""
        tp_size = int(self.tp_size)
        if tp_size <= 1:
            return [self._raiden_work_unit]
        cache_key = (
            tp_size,
            int(self.dp_rank),
            bool(self.is_producer),
            self._raiden_engine_id(),
            os.environ.get("TPU_RAIDEN_JOB_NAME"),
        )
        new_id_fn = getattr(self, "_new_raiden_id", None)
        cached = self.__dict__.get("_cached_raiden_dst_work_units")
        if (
            cached is not None
            and cached[0] == cache_key
            and cached[1] == new_id_fn
        ):
            return list(cached[2])
        units = [
            new_id_fn(self._raiden_work_unit_fields(rank))
            for rank in range(tp_size)
        ]
        self.__dict__["_cached_raiden_dst_work_units"] = (
            cache_key,
            new_id_fn,
            tuple(units),
        )
        return units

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
            transfer_tags = (
                self._stage3_slot_transfer_tags(req_meta)
                if (_use_raiden_glm_admission() or _use_raiden_minimax_admission())
                else self._stage3_fa_registration_tags()
            )
            engine_blocks = self._load_block_ids.get(destination_req_id, local_blocks)
            transfer_tags = self._stage3_owned_slab_tags(transfer_tags, engine_blocks)
            fa_tag_count = len(transfer_tags)
            dst_blocks, dst_counts = self._stage3_tag_dst_blocks(
                transfer_tags,
                local_blocks,
                engine_blocks,
            )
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
            skip_tokens = int(getattr(req_meta, "skip_tokens", 0) or 0)
            fa_skip_bytes, clip_kwargs = self._stage3_dst_skip_bytes(
                skip_tokens, transfer_tags, fa_tag_count
            )
            dst_mem_type = self._raiden_hbm_memory_type()
            calls = [
                dict(
                    req_id=source_req_id,
                    uuid=uuid,
                    dst_units=dst_units,
                    transfer_pool_tags=transfer_tags,
                    dst_device_block_ids=dst_blocks,
                    dst_block_counts=dst_counts,
                    **clip_kwargs,
                )
            ]
            if self._stage3_owned_split():
                # Request-owned two-part load (`_stage3_owned_transfers`).
                calls = []
                for part in self._stage3_owned_transfers(
                    source_req_id=source_req_id,
                    uuid=uuid,
                    dst_units=dst_units,
                    transfer_tags=transfer_tags,
                    transfer_blocks=local_blocks,
                    engine_blocks=engine_blocks,
                    skip_tokens=skip_tokens,
                ):
                    _, part_clip = self._stage3_dst_skip_bytes(
                        skip_tokens, part["tags"], len(part["tags"])
                    )
                    calls.append(
                        dict(
                            req_id=part["req_id"],
                            uuid=part["uuid"],
                            dst_units=part["dst_units"],
                            transfer_pool_tags=part["tags"],
                            dst_device_block_ids=part["dst_blocks"],
                            dst_block_counts=part["dst_counts"],
                            **part_clip,
                        )
                    )
            start_submit = time.perf_counter()
            controller_contacted = True
            for call in calls:
                # D5 is keyed by the producer's internal request ID. The
                # destination's independently randomized ID is strictly a
                # local scheduler lifecycle key.
                accepted = self._start_stage3_transfer_with_d5_retry(
                    source_facade,
                    src_units=src_units,
                    dst_mem_type=dst_mem_type,
                    use_block_chunks=True,
                    src_controller_address=src_controller_address,
                    dst_controller_address=dst_controller_address,
                    is_sender=True,
                    num_tokens=num_tokens,
                    **call,
                )
                if accepted is not True:
                    raise RuntimeError("source controller rejected Stage-3 transfer")
                fa_accepted = True
            submit_ms = (time.perf_counter() - start_submit) * 1000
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
        if self._hold_dump_s > 0:
            self._stage3_hold_dump()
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
        if self._stage3_chunked:
            self._stop_stage3_chunked_loads()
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
            if self._stage3_register_inflight:
                self._complete_stage3_async_registrations()
            # The scheduler finished these requests: their registrations
            # made ahead of the finish start the TTL clock and the status
            # probe.
            now = time.time()
            finished_iter = finished_req_ids or ()
            if self._stage3_shadow_finish_order:
                # The same finish ranks on every PP stage (a set iterates
                # in a per-process hash order).
                finished_iter = sorted(finished_iter)
            for req_id in finished_iter:
                registration = self._stage3_registered_sends.get(req_id)
                if registration is not None and registration.finish_pending:
                    self._stage3_registered_sends[req_id] = dataclasses.replace(
                        registration,
                        finish_pending=False,
                        expiration_time=now
                        + float(dist_utils.get_p2p_wait_pull_timeout()),
                    )
                    if any(
                        req_id in ctl.send_rows for ctl in self._stage3_packed_ctls()
                    ):
                        self._stage3_free_after_pack_whole(req_id)
                elif registration is None and req_id in self._stage3_chunked_sends:
                    self._stage3_chunked_sends[req_id].finished = True
                    if self._stage3_shadow_finish_order:
                        sched_seq = self._stage3_finish_seq_sched.pop(req_id, None)
                        if sched_seq is not None:
                            # The scheduler's rank: the one the decode has.
                            self._stage3_shadow_finish_seq[req_id] = sched_seq
                            # A send without one ranks after every ranked
                            # send seen so far, never ahead of them.
                            self._stage3_shadow_finish_next = max(
                                self._stage3_shadow_finish_next, sched_seq + 1
                            )
                        else:
                            self._stage3_shadow_finish_seq[req_id] = (
                                self._stage3_shadow_finish_next
                            )
                            self._stage3_shadow_finish_next += 1
                        sched_slot = self._stage3_finish_slot_sched.pop(req_id, None)
                        if sched_slot is not None:
                            self._stage3_shadow_finish_slot[req_id] = sched_slot
                    # Its chunks start their (chained) TTL and status probe
                    # (chunk staging: also those registered later).
                    self._stage3_chunked_sends[req_id].finish_pending = False
                    for chunk_id in self._stage3_chunked_sends[req_id].chunk_ids:
                        chunk = self._stage3_registered_sends.get(chunk_id)
                        if chunk is not None and chunk.finish_pending:
                            self._stage3_registered_sends[chunk_id] = (
                                dataclasses.replace(chunk, finish_pending=False)
                            )
                    self._stage3_arm_next_chunk(req_id)
                    self._stage3_free_after_pack_check(req_id)
                elif registration is None and (
                    req_id in self._stage3_register_inflight
                    or any(
                        req_id in ctl.pending_send_ids
                        for ctl in self._stage3_packed_ctls()
                    )
                ):
                    # Still queued for packed rows (or registering on the
                    # worker): it registers finished.
                    self._stage3_packed_finished_ahead.add(req_id)
            if (
                getattr(self, "_stage3_chunk_staging", 0) > 0
                and not getattr(self, "_stage3_packed_deferred", False)
                and any(ctl.has_pending_sends for ctl in self._stage3_packed_ctls())
            ):
                # Chunk staging: a chunk the consumer cancelled at its
                # registration frees window without a terminal cleanup
                # (which drains); queued chunks pack on.
                self._drain_stage3_packed_pending_sends()
        self._poll_finished(engine)
        # Settle before the drain so finished chunks free budget for it, and
        # after it so the chunks it dropped fold in this pass.
        self._settle_stage3_chunked_loads()
        if not getattr(self, "_stage3_owned_pumped_this_step", False):
            if self._stage3_owned_chunk_queue or (
                self._stage3_pull_park_exempt
                and self._stage3_pending_submits
                and self._stage3_packed is None
            ):
                self._pump_stage3_owned_chunks()
                self._settle_stage3_chunked_loads()
        self._stage3_owned_pumped_this_step = False
        if not self.is_producer and self._stage3_packed is not None:
            if not self._stage3_load_drained_this_step:
                self._drain_stage3_packed_pending_loads(
                    finished_req_ids=finished_req_ids
                )
                self._settle_stage3_chunked_loads()
            self._stage3_load_drained_this_step = False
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
            self._drop_stage3_owned_parts(req_id, source_req_id)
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
            self._stage3_nonowner_loads.discard(req_id)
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
            if self._stage3_owned_parts:
                native_done_recving, native_failed_recving = (
                    self._fold_stage3_owned_parts(
                        native_done_recving, native_failed_recving
                    )
                )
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
            if self._stage3_nonowner_loads:
                done_recving.extend(self._stage3_nonowner_terminals())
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
            if self._stage3_packed is not None:
                self._stage3_packed.handle_transfer_outcomes(
                    done_recving=done_recving,
                    failed_recving=failed_recving,
                    expired_uncertain=expired_uncertain,
                    finished_loads_pending_cleanup=self._stage3_finished_loads_pending_cleanup,
                    load_block_ids=self._load_block_ids,
                )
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
                    if req_id in self._stage3_send_outcomes:
                        continue  # a later pull chunk cancelled with an earlier one
                    registration = self._stage3_registered_sends[req_id]
                    if facade.cancel_request_blocks_if_unclaimed(
                        req_id=req_id, uuid=registration.uuid
                    ):
                        # T3.1: one registration per request — the base
                        # cancellation is the whole cancellation.
                        self._stage3_send_outcomes[req_id] = "cancelled"
                        if req_id in self._stage3_chunk_parent:
                            base_req_id = self._stage3_chunk_parent[req_id][0]
                            self._stage3_cancel_later_chunks(facade, req_id)
                            if getattr(self, "_stage3_chunk_staging", 0) > 0:
                                self._stage3_drop_unpacked_chunks(base_req_id)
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
        if self._stage3_chunk_parent:
            # Pull chunks report their base request once all are terminal.
            self._done_sending.update(self._stage3_fold_chunk_terminals(terminal_sends))
        else:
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
        if sender_failures:
            logger.error(
                "TPURaidenConnectorWorker rank%d --> failed_sending=%s",
                self.tp_rank,
                sender_failures,
            )
        if self.is_producer and self._raiden_stage3_enabled():
            transfer_rank = self._local_raiden_transfer_rank()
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
        elif self._raiden_stage3_enabled():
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
        if self.is_producer and self._raiden_stage3_enabled():
            for req_id in native_terminal_sends:
                self._stage3_terminal_cleanup[req_id] = True
            for req_id in cancelled_sends:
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
                    continue
                # Do not retire D5 state on request finish/submission. Only the
                # manager's real transfer completion may force-release it. An
                # expiry is terminal only after the controller atomically
                # confirms lookup never claimed the request and seals out late
                # registration. Empty ranks do not issue an early global
                # release. Active ranks may race the idempotent aggregate
                # cleanup RPC after genuine native completion.
                if force_release and getattr(self, "_stage3_async_cleanup", False):
                    self._submit_stage3_complete_request_blocks(
                        facade, req_id, registration
                    )
                elif force_release:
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
                for ctl in self._stage3_packed_ctls():
                    ctl.release_send_rows(req_id)
            if any(ctl.has_pending_sends for ctl in self._stage3_packed_ctls()):
                self._drain_stage3_packed_pending_sends()
        if self.is_producer and self._stage3_shadow is not None:
            # Terminal parts free their shadow slots for queued chunks.
            self._drain_stage3_shadow_pending()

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
        shadow = getattr(self, "_stage3_shadow", None)
        if self.is_producer and shadow is not None:
            # Shadow copy-out: the wrapped storages are slots of ``rows``
            # pages and a transfer reads at most one slot. The manager sizes
            # each storage's host buffer by max_blocks, so the max request's
            # pages (8192 at 1M context) pinned 64x a slot per storage and
            # OOMKilled the producer at 32 slots.
            # Flat slots (owned_shadow_flat): one storage of every slot's
            # rows, a slot's blocks up to its last row: the same host bytes
            # as the per-slot storages.
            rows = int(shadow.rows) * (
                int(shadow.num_slots) if self._stage3_shadow_flat else 1
            )
            max_blocks = min(max_blocks, rows)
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
                    self._raiden_transfer_parallelism() if self.is_producer else 1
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
        return _stage3_max_request_blocks(self.vllm_config)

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
        from vllm_torchtpu.distributed.kv_transfer.raiden import tags as rtags

        # A decode's request-owned draft slab storage is wrapped as
        # [bpr, parts, page] and its pools address page rows inside one major
        # block, which the bounded arena (one slot per storage major block)
        # cannot place: rows off the major-block start never reach the device.
        # Those storages stay on the full host mirror (small: the draft only).
        draft_slab_mirror = (
            not self.is_producer
            and int(getattr(self, "_stage3_owned_slabs", 0) or 0) > 1
            and _kv_rank_draft_slab_full_mirror(self.vllm_config)
        )
        # Under stage3_target_packed on decode, TargetLanding splits each logical
        # page across `_stage3_target_split` (e.g. 14) native blocks on the
        # landing storage, so one 128-page chunk touches 128 * 14 = 1792 native
        # blocks -- exceeding a logical-page bounded arena (leases=8 x 128 = 1024)
        # and failing in AcquirePoolStagingLease. Because TargetLanding is
        # already small (~2.26 GiB/shard, 7226 blocks of 335 KiB), scaling its
        # hint by `split` would exceed num_blocks at leases=8 and clamp `leases`
        # globally for all storages (halving draft concurrency). Keep the decode
        # TargetLanding storage on the full host mirror (hint=0: identity
        # mapping, zero lease limits/waits) while preserving leases=8 on the
        # packed draft storage.
        from vllm_torchtpu.distributed.kv_transfer.raiden import owned_packed

        target_landing_mirror = (
            not self.is_producer
            and getattr(self, "_stage3_target_landing", None) is not None
        )
        for pool in manifest.pools:
            tag = str(pool.tag)
            storage = int(pool.storage_index)
            if draft_slab_mirror and rtags.is_draft_tag(tag):
                full_mirror.add(storage)
                continue
            if target_landing_mirror and tag == owned_packed.TAG_MM3_OWN_PACKED:
                full_mirror.add(storage)
                continue
            if tag.startswith(rpm.TAG_FA) or tag.startswith(rpm.MM3_TAG_PREFIX):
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
            from vllm_torchtpu.platforms.pp_validation import (
                pp_stage3_staging_lease_blocks,
            )

            lease_cap = pp_stage3_staging_lease_blocks(self.vllm_config)
            request_pages = None
            chunk_tokens = self._stage3_pull_chunk_tokens
            if (
                chunk_tokens <= 0
                and not self.is_producer
                and (
                    self._stage3_owned_split()
                    or _stage3_owned_split_pull(self.vllm_config)
                )
            ):
                # Request-owned split consumer (e.g. DDP3 Decode): when the
                # peer chunks pulls to stage3_owned_chunk_tokens, cap bounded
                # staging hints at one chunk's pages instead of the 1M-token
                # _max_request_blocks() (8192), which clamps leases to 1 and
                # pins ~36.5 GiB/rank (>16 GiB TPU_PREMAPPED_BUFFER_SIZE).
                chunk_tokens = _stage3_owned_split_chunk_tokens(self.vllm_config)
            if chunk_tokens > 0:
                # A chunked pull's transfers each carry at most one chunk:
                # the Stage-3 pool's leases hold a chunk's pages.
                page_tokens = int(self.vllm_config.cache_config.block_size)
                chunk_pages = (chunk_tokens + page_tokens - 1) // page_tokens
                lease_cap = (
                    min(lease_cap, chunk_pages) if lease_cap > 0 else chunk_pages
                )
                request_pages = chunk_pages
            if lease_cap > 0:
                from vllm_torchtpu.distributed.kv_transfer.raiden import (
                    pool_manifest as rpm,
                )

                hints = _cap_stage3_lease_hints(
                    hints,
                    [
                        str(pool.tag).startswith(rpm.MM3_TAG_PREFIX)
                        for pool in manifest.pools
                    ],
                    cap=lease_cap,
                    leases=leases,
                    request_pages=(
                        int(self._max_request_blocks())
                        if request_pages is None
                        else request_pages
                    ),
                )
            shadow = getattr(self, "_stage3_shadow", None)
            if self.is_producer and shadow is not None:
                # Shadow copy-out: every pool is a slot of ``rows`` pages and a
                # transfer reads at most one chunk (rows - 1 pages), so one
                # lease of a chunk fits the slot (bounded staging, not a full
                # host mirror sized by the max request's pages per storage).
                hints = [
                    min(int(h), shadow.rows - 1) if int(h) > 1 else int(h)
                    for h in hints
                ]
            leases = _fit_staging_leases(leases, hints, manifest.pools)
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
