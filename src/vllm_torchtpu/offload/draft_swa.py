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
"""Lossless sliding-window draft KV capping for speculative drafters.

When a sliding-window speculative drafter (such as DSpark with
``sliding_window=4096``) shares a single ``UniformTypeKVCacheSpecs`` group with
full-attention/MLA target caches under ``--disable-hybrid-kv-cache-manager``,
every logical block strictly before ``first_swa_block(L)`` is never read by the
drafter at sequence length ``L``.

This module provides the shared single source of truth used by both
``TPURaidenOffloadingConnector`` (host DRAM) and ``TPURaidenConnector`` (Stage-3
P/D transfer):

- Exact SWA boundary and transfer-plan arithmetic matching
  ``cp_draft_attention._window_pages`` / ``attend_cached``.
- ``DraftSwaPrefixGuard``: tracks HBM blocks populated with target KV only and
  truncates local prefix-cache hits whenever a shorter sibling request would
  otherwise read a missing draft block inside its active sliding window.
- ``DraftSwaSidecarDirectory`` / ``DraftSwaWorkerSidecar``: scheduler-managed
  lockstep LRU host sidecar storing draft KV only for active tail windows and
  optional root prefix blocks, with strict branch-safety fallback.
"""

from __future__ import annotations

from collections import OrderedDict, deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from functools import wraps
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any
from weakref import WeakKeyDictionary

from vllm_torchtpu import envs as tpu_envs
from vllm_torchtpu.logger import init_logger

if TYPE_CHECKING:
    import torch
    from vllm.v1.kv_offload.base import OffloadKey

logger = init_logger(__name__)

# kv_connector_extra_config keys shared across offload and Stage-3 connectors.
DRAFT_KV_SWA_CAP_KEY = "draft_kv_swa_cap"
DRAFT_KV_SWA_ROOT_BLOCKS_KEY = "draft_kv_swa_root_blocks"
DRAFT_KV_SWA_SIDECAR_BLOCKS_KEY = "draft_kv_swa_sidecar_blocks"
DRAFT_PACKED_STAGING_ROWS_KEY = "draft_packed_staging_rows"

# Default root prefix blocks whose draft KV is retained in the offload sidecar
# alongside each request's active sliding-window tail to avoid recomputation on
# shared system-prompt forks.
DEFAULT_DRAFT_SWA_ROOT_BLOCKS = 12
# Fraction of host offload DRAM reserved for the draft-tail sidecar when
# draft_kv_swa_sidecar_blocks is not explicitly set.
DEFAULT_DRAFT_SWA_SIDECAR_FRACTION = 0.025
# Fixed row count and ring depth for the offload worker's dedicated draft store
# and load StagingBuffers (2 x 4 buffers x 8 rows x ~655 KB = ~40 MiB/rank).
# 8 rows fits max_tail_blocks=5 in a single chunk; 4 independent buffers allow
# back-to-back async loads and stores without blocking on device syncs.
DRAFT_OFFLOAD_STAGING_ROWS = 8
DRAFT_OFFLOAD_STAGING_BUFFERS = 4


def _parse_bool_flag(value: Any, *, default: bool, what: str) -> bool:
    if value is None or value == "":
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, int) and value in (0, 1):
        return bool(value)
    if isinstance(value, str):
        norm = value.strip().lower()
        if norm in ("1", "true", "yes", "on"):
            return True
        if norm in ("0", "false", "no", "off"):
            return False
    raise ValueError(f"{what} must be a boolean, got {value!r}")


def _parse_non_negative_int(value: Any, *, default: int, what: str) -> int:
    if value is None or value == "":
        return default
    if isinstance(value, bool):
        raise ValueError(f"{what} must be an integer, got {value!r}")
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        raise ValueError(f"{what} must be an integer, got {value!r}") from None
    if parsed < 0 or str(parsed) != str(value).strip():
        raise ValueError(f"{what} must be a non-negative integer, got {value!r}")
    return parsed


def _parse_optional_non_negative_int(value: Any, *, what: str) -> int | None:
    if value is None or value == "":
        return None
    return _parse_non_negative_int(value, default=0, what=what)


def _parse_optional_positive_int(value: Any, *, what: str) -> int | None:
    if value is None or value == "":
        return None
    parsed = _parse_non_negative_int(value, default=0, what=what)
    if parsed <= 0:
        raise ValueError(f"{what} must be a positive integer, got {value!r}")
    return parsed


def parse_draft_kv_swa_cap(extra_config: Mapping[str, Any] | None) -> bool:
    """Whether lossless draft SWA capping is enabled for a connector.

    An explicit ``kv_connector_extra_config["draft_kv_swa_cap"]`` overrides
    ``TPU_RAIDEN_DRAFT_KV_SWA_CAP``; when absent or empty, the env flag is used.
    """
    raw = extra_config.get(DRAFT_KV_SWA_CAP_KEY) if extra_config else None
    return _parse_bool_flag(
        raw,
        default=bool(tpu_envs.TPU_RAIDEN_DRAFT_KV_SWA_CAP),
        what=f"kv_connector_extra_config.{DRAFT_KV_SWA_CAP_KEY}",
    )


def parse_draft_kv_swa_root_blocks(extra_config: Mapping[str, Any] | None) -> int:
    """Number of leading root prefix chunks whose draft KV is retained."""
    raw = extra_config.get(DRAFT_KV_SWA_ROOT_BLOCKS_KEY) if extra_config else None
    return _parse_non_negative_int(
        raw,
        default=DEFAULT_DRAFT_SWA_ROOT_BLOCKS,
        what=f"kv_connector_extra_config.{DRAFT_KV_SWA_ROOT_BLOCKS_KEY}",
    )


def parse_draft_kv_swa_sidecar_blocks(
    extra_config: Mapping[str, Any] | None,
) -> int | None:
    """Optional explicit capacity (in logical blocks) of the offload draft sidecar.

    ``0`` enables cap-only mode: target KV gets 100% of host DRAM, no worker
    draft sidecar is allocated, and hits strictly below ``first_swa_block`` are
    served target-only while blocks at or above ``first_swa_block`` are capped.
    """
    raw = extra_config.get(DRAFT_KV_SWA_SIDECAR_BLOCKS_KEY) if extra_config else None
    return _parse_optional_non_negative_int(
        raw,
        what=f"kv_connector_extra_config.{DRAFT_KV_SWA_SIDECAR_BLOCKS_KEY}",
    )


def parse_draft_packed_staging_rows(
    extra_config: Mapping[str, Any] | None,
) -> int | None:
    """Optional explicit Stage-3 draft packed staging row count."""
    raw = extra_config.get(DRAFT_PACKED_STAGING_ROWS_KEY) if extra_config else None
    return _parse_optional_positive_int(
        raw,
        what=f"kv_connector_extra_config.{DRAFT_PACKED_STAGING_ROWS_KEY}",
    )


def parse_draft_kv_hbm_slots() -> int:
    """Compact HBM draft KV slot capacity ``M`` (0 = disabled, uniform N)."""
    env_val = int(tpu_envs.TPU_RAIDEN_DRAFT_KV_HBM_SLOTS)
    if env_val < 0:
        raise ValueError(
            f"TPU_RAIDEN_DRAFT_KV_HBM_SLOTS must be non-negative, got {env_val}"
        )
    return env_val


def min_draft_kv_hbm_slots(
    *,
    max_num_seqs: int,
    sliding_window: int,
    logical_block_tokens: int,
) -> int:
    """Minimum compact HBM draft slot count needed to hold every concurrent
    request's active sliding window plus one lookahead/preallocated block."""
    if max_num_seqs <= 0:
        raise ValueError(f"max_num_seqs must be positive, got {max_num_seqs}")
    max_tail = draft_swa_max_tail_blocks(sliding_window, logical_block_tokens)
    return int(max_num_seqs) * (max_tail + 1)


def draft_kv_layer_names_from_leaves(leaves: Mapping[str, Any]) -> set[str]:
    """Return non-MLA sliding-window drafter leaf names alongside MLA layers."""
    from vllm.v1.kv_cache_interface import (
        FullAttentionSpec,
        MLAAttentionSpec,
        SlidingWindowSpec,
    )

    if not any(isinstance(spec, MLAAttentionSpec) for spec in leaves.values()):
        return set()
    return {
        name
        for name, spec in leaves.items()
        if isinstance(spec, (FullAttentionSpec, SlidingWindowSpec))
        and not isinstance(spec, MLAAttentionSpec)
        and spec.sliding_window is not None
    }


def draft_swa_window_from_leaves(leaves: Mapping[str, Any]) -> int | None:
    """Return the maximum sliding window across promoted drafter KV leaves.

    Mirrors ``raiden_store.draft_kv_layer_names``: non-MLA ``AttentionSpec``
    leaves with a positive ``sliding_window`` sitting alongside MLA target
    caches in a single unified group. Returns ``None`` when no such leaves
    exist or when any promoted non-MLA leaf is full-attention (``sliding_window``
    is ``None``); raises ``ValueError`` if a leaf has a non-positive window.
    """
    from vllm.v1.kv_cache_interface import (
        FullAttentionSpec,
        MLAAttentionSpec,
        SlidingWindowSpec,
    )

    if not any(isinstance(spec, MLAAttentionSpec) for spec in leaves.values()):
        return None
    windows: list[int] = []
    for name, spec in leaves.items():
        if isinstance(spec, (FullAttentionSpec, SlidingWindowSpec)) and not isinstance(
            spec, MLAAttentionSpec
        ):
            sw = spec.sliding_window
            if sw is None:
                return None
            sw_int = int(sw)
            if sw_int <= 0:
                raise ValueError(
                    f"Draft KV layer {name!r} has non-positive sliding_window={sw_int}"
                )
            windows.append(sw_int)
    return max(windows) if windows else None


def draft_swa_window_from_kv_cache_config(kv_cache_config: Any) -> int | None:
    """Extract the draft sliding window from a ``KVCacheConfig``."""
    from vllm_torchtpu.offload.raiden_staging import kv_cache_config_leaves

    return draft_swa_window_from_leaves(kv_cache_config_leaves(kv_cache_config))


def _draft_hf_config(vllm_config: Any) -> Any | None:
    """Return the unwrapped draft HF config from ``vllm_config``, or ``None``."""
    if vllm_config is None:
        return None
    spec_cfg = (
        vllm_config.__dict__.get("speculative_config")
        if isinstance(vllm_config, SimpleNamespace)
        else vllm_config.speculative_config
    )
    if spec_cfg is None:
        return None
    draft_model_cfg = (
        spec_cfg.__dict__.get("draft_model_config")
        if isinstance(spec_cfg, SimpleNamespace)
        else spec_cfg.draft_model_config
    )
    if draft_model_cfg is None:
        return None
    hf_config = (
        draft_model_cfg.__dict__.get("hf_config")
        if isinstance(draft_model_cfg, SimpleNamespace)
        else draft_model_cfg.hf_config
    )
    if hf_config is None:
        return None
    text_config = getattr(hf_config, "text_config", None)
    return text_config if text_config is not None else hf_config


def draft_swa_window_from_vllm_config(vllm_config: Any) -> int | None:
    """Resolve the draft sliding window from ``speculative_config.draft_model_config``.

    Mirrors ``qwen3_dflash._resolve_layer_attention`` and ``minimax_m3.dspark``:
    every drafter layer must use sliding-window attention (either every entry in
    ``layer_types`` is ``"sliding_attention"``, or ``dflash_config.use_swa``
    forces SWA across all layers) with an explicit positive window size. Returns
    ``None`` when no drafter HF config is present, any draft layer uses full
    attention, or no explicit window size is configured (fail-closed; never
    guesses a default window).
    """
    hf_config = _draft_hf_config(vllm_config)
    if hf_config is None:
        return None
    dflash_config = getattr(hf_config, "dflash_config", None) or {}
    if not isinstance(dflash_config, Mapping):
        raise ValueError(
            "Draft hf_config.dflash_config must be a mapping, got "
            f"{type(dflash_config).__name__}"
        )
    use_swa = bool(dflash_config.get("use_swa", False))
    raw_layer_types = getattr(hf_config, "layer_types", None)
    if raw_layer_types is not None:
        layer_types = list(raw_layer_types)
        if not layer_types:
            return None
        num_layers = getattr(hf_config, "num_hidden_layers", None)
        if num_layers is not None and len(layer_types) < int(num_layers):
            return None
        num_sliding = sum(lt == "sliding_attention" for lt in layer_types)
        all_sliding = num_sliding == len(layer_types) or (use_swa and num_sliding == 0)
        if not all_sliding:
            return None
    elif not use_swa:
        return None

    raw_window = dflash_config.get(
        "swa_window_size", getattr(hf_config, "sliding_window", None)
    )
    if raw_window is None:
        return None
    window = int(raw_window)
    if window <= 0:
        raise ValueError(f"Draft sliding_window must be positive, got {window}")
    return window


def resolve_draft_swa_window(
    vllm_config: Any,
    kv_cache_config: Any | None = None,
    *,
    leaves: Mapping[str, Any] | None = None,
) -> int | None:
    """Resolve the draft sliding window consistently on scheduler and workers.

    Under ``--disable-hybrid-kv-cache-manager``, ``EngineCore`` collapses
    ``UniformTypeKVCacheSpecs`` into a single representative target
    ``FullAttentionSpec`` on the scheduler while workers retain every per-layer
    leaf. Checking both leaf specs and ``speculative_config.draft_model_config``
    ensures scheduler and workers always resolve the identical window and fail
    closed if they disagree or if any draft layer is full-attention.
    """
    leaf_window: int | None = None
    if leaves is not None:
        leaf_window = draft_swa_window_from_leaves(leaves)
    elif kv_cache_config is not None:
        leaf_window = draft_swa_window_from_kv_cache_config(kv_cache_config)

    has_draft_hf = _draft_hf_config(vllm_config) is not None
    cfg_window = draft_swa_window_from_vllm_config(vllm_config)
    if leaf_window is not None and cfg_window is not None:
        if leaf_window != cfg_window:
            raise ValueError(
                "Draft sliding_window mismatch between kv_cache_config "
                f"({leaf_window}) and speculative_config ({cfg_window})"
            )
        return leaf_window
    if has_draft_hf and cfg_window is None:
        return None
    return leaf_window if leaf_window is not None else cfg_window


def draft_swa_first_block(
    num_tokens: int,
    sliding_window: int,
    logical_block_tokens: int,
) -> int:
    """First logical block index whose draft KV can be read at ``num_tokens``.

    Matches ``cp_draft_attention._window_pages`` and ``attend_cached``: at
    ``cache_len = num_tokens > 0``, visible key positions satisfy
    ``max(num_tokens - (sliding_window - 1), 0) <= p < num_tokens``. Every DCP
    rank starts at ``first_page >= first_seen // (page_size * dcp)``, so no
    logical block strictly below this index is ever fetched or read.
    """
    if num_tokens <= 0:
        raise ValueError(f"num_tokens must be positive, got {num_tokens}")
    if sliding_window <= 0:
        raise ValueError(f"sliding_window must be positive, got {sliding_window}")
    if logical_block_tokens <= 0:
        raise ValueError(
            f"logical_block_tokens must be positive, got {logical_block_tokens}"
        )
    num_pages = (num_tokens + logical_block_tokens - 1) // logical_block_tokens
    first_seen = max(num_tokens - (sliding_window - 1), 0)
    return min(first_seen // logical_block_tokens, num_pages - 1)


def draft_swa_live_block_slice(
    num_tokens: int,
    sliding_window: int,
    logical_block_tokens: int,
) -> tuple[int, int]:
    """Return ``(first_block, num_pages)`` covering all live draft blocks."""
    first = draft_swa_first_block(num_tokens, sliding_window, logical_block_tokens)
    num_pages = (num_tokens + logical_block_tokens - 1) // logical_block_tokens
    return first, num_pages


def draft_swa_max_tail_blocks(
    sliding_window: int,
    logical_block_tokens: int,
) -> int:
    """Maximum number of live draft blocks for any sequence length."""
    if sliding_window <= 0:
        raise ValueError(f"sliding_window must be positive, got {sliding_window}")
    if logical_block_tokens <= 0:
        raise ValueError(
            f"logical_block_tokens must be positive, got {logical_block_tokens}"
        )
    if sliding_window == 1:
        return 1
    return ((sliding_window - 1) + logical_block_tokens - 1) // logical_block_tokens + 1


def compute_draft_sidecar_capacity(
    *,
    total_host_bytes: int,
    target_bytes_per_block: int,
    draft_bytes_per_block: int,
    sliding_window: int,
    logical_block_tokens: int,
    explicit_blocks: int | None = None,
) -> tuple[int, int]:
    """Partition ``total_host_bytes`` into ``(target_blocks, draft_sidecar_blocks)``.

    Ensures the combined host memory footprint of the main target store and the
    draft sidecar never exceeds ``total_host_bytes``.
    """
    if total_host_bytes <= 0:
        raise ValueError(f"total_host_bytes must be positive, got {total_host_bytes}")
    if target_bytes_per_block <= 0 or draft_bytes_per_block <= 0:
        raise ValueError(
            "target and draft bytes per block must be positive: "
            f"target={target_bytes_per_block}, draft={draft_bytes_per_block}"
        )
    if explicit_blocks is not None:
        if explicit_blocks < 0:
            raise ValueError(
                "draft_kv_swa_sidecar_blocks must be non-negative, got "
                f"{explicit_blocks}"
            )
        sidecar_bytes = explicit_blocks * draft_bytes_per_block
        remaining = total_host_bytes - sidecar_bytes
        target_blocks = remaining // target_bytes_per_block
        if target_blocks <= 0:
            raise ValueError(
                "TPURaidenOffloadingConnector: draft_kv_swa_sidecar_blocks="
                f"{explicit_blocks} ({sidecar_bytes} B) leaves no room for one "
                f"target block ({target_bytes_per_block} B) inside "
                f"{total_host_bytes} B"
            )
        return target_blocks, explicit_blocks

    max_tail = draft_swa_max_tail_blocks(sliding_window, logical_block_tokens)
    target_only_blocks = total_host_bytes // target_bytes_per_block
    max_leaving_one_target = (
        total_host_bytes - target_bytes_per_block
    ) // draft_bytes_per_block
    if target_only_blocks <= 0 or max_leaving_one_target <= 0:
        raise ValueError(
            "TPURaidenOffloadingConnector: host pool too small for draft_kv_swa_cap "
            f"(total={total_host_bytes} B, target_block={target_bytes_per_block} B, "
            f"draft_block={draft_bytes_per_block} B)"
        )
    min_default = max(64, max_tail * 16)
    frac_blocks = (
        int(total_host_bytes * DEFAULT_DRAFT_SWA_SIDECAR_FRACTION)
        // draft_bytes_per_block
    )
    scaled_floor = min(min_default, max(max_tail * 2, target_only_blocks // 4))
    sidecar_blocks = min(
        max(scaled_floor, frac_blocks),
        max_leaving_one_target,
        target_only_blocks,
    )
    sidecar_blocks = max(1, sidecar_blocks)
    target_blocks = (
        total_host_bytes - sidecar_blocks * draft_bytes_per_block
    ) // target_bytes_per_block
    if target_blocks <= 0:
        raise ValueError(
            "TPURaidenOffloadingConnector: host pool too small after draft sidecar "
            f"reservation (sidecar_blocks={sidecar_blocks}, total={total_host_bytes} B)"
        )
    return target_blocks, sidecar_blocks


@dataclass(frozen=True)
class DraftSwaStage3Plan:
    """Exact Stage-3 target and draft block slicing for one request."""

    num_pages: int
    prefix_pages: int
    first_swa_block: int
    draft_start_logical: int
    draft_local_offset: int
    draft_block_count: int
    draft_skip_pages: int
    target_only_local_count: int


def draft_swa_stage3_transfer_plan(
    *,
    num_tokens: int,
    skip_tokens: int,
    sliding_window: int,
    logical_block_tokens: int,
) -> DraftSwaStage3Plan:
    """Compute aligned Stage-3 target and draft block slices for a request.

    ``local_block_ids`` on the consumer (after trimming ``prefix_pages`` for a
    prefix-aware load) covers logical pages ``[prefix_pages, num_pages)``.
    The producer publishes draft KV for ``[first_swa_block, num_pages)``.
    The consumer therefore receives draft KV for
    ``[max(prefix_pages, first_swa_block), num_pages)`` into
    ``local_block_ids[draft_local_offset:]``, skipping ``draft_skip_pages``
    leading draft blocks when ``prefix_pages > first_swa_block``. Newly
    allocated consumer pages ``local_block_ids[:target_only_local_count]``
    receive target KV only and must be marked in ``DraftSwaPrefixGuard``.
    """
    if num_tokens <= 0:
        raise ValueError(f"num_tokens must be positive, got {num_tokens}")
    if skip_tokens < 0:
        raise ValueError(f"skip_tokens must be non-negative, got {skip_tokens}")
    if logical_block_tokens <= 0:
        raise ValueError(
            f"logical_block_tokens must be positive, got {logical_block_tokens}"
        )
    if skip_tokens % logical_block_tokens != 0:
        raise ValueError(
            f"skip_tokens={skip_tokens} must align to "
            f"logical_block_tokens={logical_block_tokens}"
        )
    if skip_tokens >= num_tokens:
        raise ValueError(
            f"skip_tokens={skip_tokens} must be strictly less than "
            f"num_tokens={num_tokens}"
        )
    first_swa, num_pages = draft_swa_live_block_slice(
        num_tokens, sliding_window, logical_block_tokens
    )
    prefix_pages = skip_tokens // logical_block_tokens
    draft_start_logical = max(prefix_pages, first_swa)
    draft_local_offset = draft_start_logical - prefix_pages
    draft_block_count = num_pages - draft_start_logical
    draft_skip_pages = draft_start_logical - first_swa
    return DraftSwaStage3Plan(
        num_pages=num_pages,
        prefix_pages=prefix_pages,
        first_swa_block=first_swa,
        draft_start_logical=draft_start_logical,
        draft_local_offset=draft_local_offset,
        draft_block_count=draft_block_count,
        draft_skip_pages=draft_skip_pages,
        target_only_local_count=draft_local_offset,
    )


class DraftHbmSlotDirectory:
    """Scheduler-owned lockstep LRU directory for compact HBM draft KV slots.

    Maps target HBM block IDs (``1 .. N - 1``) onto compact draft HBM slots
    (``1 .. M``); slot ``0`` is permanently reserved as the null/sentinel slot.
    Active requests pin their sliding-window tail blocks so no live read/write,
    in-flight offload/Stage-3 transfer, or async-scheduled deferred free can
    have its draft slot evicted. Reallocated blocks quarantine their old draft
    slot for one step so same-step urgent victim draft stores read intact draft
    KV before any new block can reuse that slot on the next step.
    """

    def __init__(
        self,
        *,
        capacity: int,
        sliding_window: int,
        logical_block_tokens: int,
    ) -> None:
        if capacity <= 0:
            raise ValueError(f"capacity must be positive, got {capacity}")
        if sliding_window <= 0 or logical_block_tokens <= 0:
            raise ValueError(
                "sliding_window and logical_block_tokens must be positive: "
                f"{sliding_window}, {logical_block_tokens}"
            )
        self.capacity = int(capacity)
        self.sliding_window = int(sliding_window)
        self.logical_block_tokens = int(logical_block_tokens)
        # target_block_id -> draft_slot_id (1 .. capacity), LRU at front.
        self._block_to_slot: OrderedDict[int, int] = OrderedDict()
        # Deterministic LIFO free list handing out 1, 2, ..., capacity.
        self._free_slots: list[int] = list(range(self.capacity, 0, -1))
        self._req_pinned_blocks: dict[str, set[int]] = {}
        self._block_pin_counts: dict[int, int] = {}
        # Per-request slot reservations for WAITING_FOR_REMOTE_KVS async loads
        # so their first post-load compute step can never deadlock on slot OOM.
        self._async_load_reserves: dict[str, int] = {}
        # Blocks popped via pop_blocks_for_free under async_scheduling until
        # block_pool.free_blocks drains their deferred-free entry.
        self._deferred_pin_counts: dict[int, int] = {}
        # Exact KVCacheBlock object ids holding a deferred pin, so
        # block_pool.free_blocks only decrements for popped pinned blocks.
        self._deferred_block_objs: dict[int, int] = {}
        # Deltas to push to workers in bind_connector_metadata (0 clears LUT).
        self._pending_updates: dict[int, int] = {}
        # Draft slots freed/evicted during the current step; held back until
        # take_slot_updates() finishes so same-step urgent victim stores or
        # in-flight step ops never collide with slot reuse.
        self._quarantined_slots: set[int] = set()
        # target_block_id -> old draft slot for blocks reallocated this step.
        self._reallocated_old_slots: dict[int, int] = {}
        # Blocks that received a fresh draft slot in the current step (eligible
        # for immediate slot return if _align_load_blocks_to_host_order permutes
        # them below first_swa before any worker sees them).
        self._step_allocated_blocks: set[int] = set()
        # CoW source blocks whose resident draft slot must stay intact until
        # this step's dense KV CoW copy finishes on workers.
        self._step_cow_pinned_blocks: set[int] = set()
        # When True, TPURaidenOffloadingConnector owns draining take_slot_updates.
        self.offload_transport_active: bool = False
        # Telemetry counters.
        self.allocations: int = 0
        self.evictions: int = 0
        self.reallocations: int = 0

    @property
    def active_slots(self) -> int:
        return len(self._block_to_slot)

    @property
    def pinned_blocks(self) -> int:
        return len(
            self._block_pin_counts.keys()
            | self._deferred_pin_counts.keys()
            | self._step_cow_pinned_blocks
        )

    def has_slot(self, block_id: int) -> bool:
        return int(block_id) in self._block_to_slot

    def get_slot(self, block_id: int) -> int:
        return self._block_to_slot.get(int(block_id), 0)

    def require_slot(self, block_id: int, *, context: str = "") -> int:
        slot = self._block_to_slot.get(int(block_id), 0)
        if slot <= 0:
            ctx = f" ({context})" if context else ""
            raise RuntimeError(
                f"DraftHbmSlotDirectory: target block {block_id} has no "
                f"assigned draft HBM slot{ctx}"
            )
        return slot

    def get_reallocated_old_slot(self, block_id: int) -> int:
        bid = int(block_id)
        old_slot = self._reallocated_old_slots.get(bid)
        if old_slot is not None:
            return old_slot
        return self._block_to_slot.get(bid, 0)

    def is_pinned(self, block_id: int) -> bool:
        bid = int(block_id)
        return (
            self._block_pin_counts.get(bid, 0) > 0
            or self._deferred_pin_counts.get(bid, 0) > 0
            or bid in self._step_cow_pinned_blocks
        )

    def pin_cow_source(self, block_id: int) -> None:
        """Pin a CoW source block's resident draft slot for the current step.

        Prevents later allocations in the same step from evicting the source
        block before the worker runs the dense KV CoW copy.
        """
        bid = int(block_id)
        if bid <= 0:
            return
        if bid not in self._block_to_slot:
            raise RuntimeError(
                f"DraftHbmSlotDirectory: CoW source target block {bid} has no "
                "resident draft HBM slot"
            )
        self._block_to_slot.move_to_end(bid)
        self._step_cow_pinned_blocks.add(bid)

    def _allocate_slot(self) -> int:
        if self._free_slots:
            return self._free_slots.pop()
        for old_bid, slot_id in self._block_to_slot.items():
            if not self.is_pinned(old_bid):
                del self._block_to_slot[old_bid]
                self._pending_updates[old_bid] = 0
                self._step_allocated_blocks.discard(old_bid)
                self.evictions += 1
                return slot_id
        raise RuntimeError(
            "DraftHbmSlotDirectory exhausted: all "
            f"{self.capacity} draft HBM slots are pinned or quarantined "
            f"(active={len(self._block_to_slot)}, "
            f"pinned={self.pinned_blocks}, "
            f"quarantined={len(self._quarantined_slots)}). "
            "Increase TPU_RAIDEN_DRAFT_KV_HBM_SLOTS."
        )

    def _pin_block(self, req_pins: set[int], bid: int) -> None:
        if bid not in req_pins:
            req_pins.add(bid)
            self._block_pin_counts[bid] = self._block_pin_counts.get(bid, 0) + 1

    def _unpin_block(self, bid: int) -> None:
        rem = self._block_pin_counts.get(bid, 0) - 1
        if rem <= 0:
            self._block_pin_counts.pop(bid, None)
        else:
            self._block_pin_counts[bid] = rem

    def set_async_load_reserve(self, req_id: str, slots: int) -> None:
        if slots > 0:
            self._async_load_reserves[req_id] = int(slots)
        else:
            self._async_load_reserves.pop(req_id, None)

    def clear_async_load_reserve(self, req_id: str) -> None:
        self._async_load_reserves.pop(req_id, None)

    def can_satisfy_alloc(
        self,
        req_id: str,
        prev_group_blocks: Sequence[Any],
        *,
        adopted_group_blocks: Sequence[Any] = (),
        window_start: int,
        needed_slots: int,
        n_alloc_blocks: int,
        extra_reserve: int = 0,
    ) -> bool:
        """Return whether ``needed_slots + extra_reserve`` fresh draft HBM slots
        are guaranteed available after accounting for blocks this call will pin,
        other requests' async-load first-step reserves, and worst-case
        quarantining of unpinned slots during ``block_pool.get_new_blocks``."""
        total_need = max(0, int(needed_slots)) + max(0, int(extra_reserve))
        if total_need <= 0:
            return True
        start = max(0, int(window_start))
        kept_bids: set[int] = set()
        for src in (prev_group_blocks, adopted_group_blocks):
            for block in src[start:]:
                bid = int(block) if isinstance(block, int) else int(block.block_id)
                if bid != 0:
                    kept_bids.add(bid)
        releasable_by_self = 0
        prev_pins = self._req_pinned_blocks.get(req_id)
        if prev_pins:
            for bid in prev_pins:
                if (
                    bid not in kept_bids
                    and bid in self._block_to_slot
                    and self._block_pin_counts.get(bid, 0) == 1
                    and self._deferred_pin_counts.get(bid, 0) == 0
                ):
                    releasable_by_self += 1
        unpinned_active = sum(
            1
            for bid in self._block_to_slot
            if bid not in kept_bids and not self.is_pinned(bid)
        )
        other_reserves = sum(
            v for rid, v in self._async_load_reserves.items() if rid != req_id
        )
        worst_case_available = (
            len(self._free_slots)
            + max(0, unpinned_active - max(0, int(n_alloc_blocks)))
            + releasable_by_self
            - other_reserves
        )
        return worst_case_available >= total_need

    def pin_request_window(
        self,
        req_id: str,
        group_blocks: Sequence[Any],
        *,
        window_start: int,
        alloc_start: int = 0,
        release_fresh_outside_window: bool = False,
    ) -> None:
        """Pin resident draft HBM slots in ``group_blocks[window_start:]``,
        allocating fresh slots only for writable blocks at index
        ``>= alloc_start``, and unpin any blocks of ``req_id`` outside that
        window."""
        start = max(0, int(window_start))
        alloc_floor = max(start, int(alloc_start))
        new_window: set[int] = set()
        for block in group_blocks[start:]:
            bid = int(block) if isinstance(block, int) else int(block.block_id)
            if bid != 0:
                new_window.add(bid)

        prev_pins = self._req_pinned_blocks.get(req_id)
        dropped: list[int] = []
        if prev_pins is not None:
            for old_bid in list(prev_pins):
                if old_bid not in new_window:
                    prev_pins.discard(old_bid)
                    self._unpin_block(old_bid)
                    dropped.append(old_bid)
            if not prev_pins and not new_window:
                self._req_pinned_blocks.pop(req_id, None)
        if release_fresh_outside_window and dropped:
            for old_bid in dropped:
                if old_bid in self._step_allocated_blocks and not self.is_pinned(
                    old_bid
                ):
                    slot_id = self._block_to_slot.pop(old_bid, None)
                    self._step_allocated_blocks.discard(old_bid)
                    if slot_id is not None:
                        self._pending_updates[old_bid] = 0
                        self._free_slots.append(slot_id)

        if not new_window:
            return
        req_pins = self._req_pinned_blocks.setdefault(req_id, set())
        # First pin/touch blocks that already hold a draft slot so new
        # allocations below can never evict another block of the same window.
        # Already-computed local-hit blocks (< alloc_floor) that lack a slot
        # must NEVER receive a fresh never-written slot.
        missing: list[int] = []
        for idx, block in enumerate(group_blocks[start:], start=start):
            bid = int(block) if isinstance(block, int) else int(block.block_id)
            if bid == 0:
                continue
            if bid in self._block_to_slot:
                self._block_to_slot.move_to_end(bid)
                self._pin_block(req_pins, bid)
            elif idx >= alloc_floor:
                missing.append(bid)
        for bid in missing:
            if bid in self._block_to_slot:
                self._block_to_slot.move_to_end(bid)
                self._pin_block(req_pins, bid)
                continue
            slot_id = self._allocate_slot()
            self._block_to_slot[bid] = slot_id
            self._pending_updates[bid] = slot_id
            self._step_allocated_blocks.add(bid)
            self._pin_block(req_pins, bid)
            self.allocations += 1
        if not req_pins:
            self._req_pinned_blocks.pop(req_id, None)

    def touch_existing_blocks(self, block_ids: Sequence[int]) -> int:
        """Move already-resident draft slots to MRU without allocating or pinning."""
        touched = 0
        for block_id in block_ids:
            bid = int(block_id)
            if bid != 0 and bid in self._block_to_slot:
                self._block_to_slot.move_to_end(bid)
                touched += 1
        return touched

    def unpin_request(self, req_id: str) -> None:
        self._async_load_reserves.pop(req_id, None)
        pins = self._req_pinned_blocks.pop(req_id, None)
        if not pins:
            return
        for bid in pins:
            self._unpin_block(bid)

    def defer_unpin_request(
        self, req_id: str, popped_blocks: Sequence[Any] = ()
    ) -> None:
        """Transfer ``req_id``'s active pins into deferred-free pins until
        ``block_pool.free_blocks`` drains the request's async deferred free."""
        self._async_load_reserves.pop(req_id, None)
        pins = self._req_pinned_blocks.pop(req_id, None)
        if not pins:
            return
        tracked_bids: set[int] = set()
        for blk in popped_blocks:
            bid = int(blk) if isinstance(blk, int) else int(blk.block_id)
            if bid in pins and not isinstance(blk, int):
                obj_key = id(blk)
                if obj_key not in self._deferred_block_objs:
                    self._deferred_block_objs[obj_key] = bid
                    tracked_bids.add(bid)
        for bid in pins:
            self._unpin_block(bid)
            if not popped_blocks or bid in tracked_bids:
                self._deferred_pin_counts[bid] = (
                    self._deferred_pin_counts.get(bid, 0) + 1
                )

    def release_deferred_pin(
        self,
        block_id: int,
        *,
        block_obj: Any = None,
        force_clear: bool = False,
    ) -> None:
        bid = int(block_id)
        if force_clear:
            self._deferred_pin_counts.pop(bid, None)
            if block_obj is not None:
                self._deferred_block_objs.pop(id(block_obj), None)
            return
        if block_obj is not None:
            tracked = self._deferred_block_objs.pop(id(block_obj), None)
            if tracked is None:
                return
        rem = self._deferred_pin_counts.get(bid, 0) - 1
        if rem <= 0:
            self._deferred_pin_counts.pop(bid, None)
        else:
            self._deferred_pin_counts[bid] = rem

    def on_blocks_reallocated(self, block_ids: Sequence[int]) -> None:
        """Release old draft slots of target blocks handed out fresh by
        ``block_pool.get_new_blocks``, quarantining them until next step so
        same-step urgent victim stores can still read their old draft KV."""
        for block_id in block_ids:
            bid = int(block_id)
            if bid == 0:
                continue
            self._deferred_pin_counts.pop(bid, None)
            old_slot = self._block_to_slot.pop(bid, None)
            self._step_allocated_blocks.discard(bid)
            if old_slot is not None:
                self._reallocated_old_slots.setdefault(bid, old_slot)
                self._quarantined_slots.add(old_slot)
                self._pending_updates[bid] = 0
                self.reallocations += 1
            else:
                # Record slotless reallocation (0) so same-step urgent victim
                # stores skip instead of falling back to the new owner's slot.
                self._reallocated_old_slots.setdefault(bid, 0)

    def release_blocks(self, block_ids: Sequence[int]) -> None:
        """Release unpinned draft slots for blocks explicitly evicted from the
        prefix cache (e.g. failed external KV loads)."""
        for block_id in block_ids:
            bid = int(block_id)
            if bid == 0 or self.is_pinned(bid):
                continue
            old_slot = self._block_to_slot.pop(bid, None)
            self._step_allocated_blocks.discard(bid)
            if old_slot is not None:
                self._quarantined_slots.add(old_slot)
                self._pending_updates[bid] = 0

    def release_all_unpinned(self) -> None:
        """Release every unpinned draft slot (called on prefix-cache reset)."""
        for bid in list(self._block_to_slot):
            if not self.is_pinned(bid):
                old_slot = self._block_to_slot.pop(bid)
                self._step_allocated_blocks.discard(bid)
                self._quarantined_slots.add(old_slot)
                self._pending_updates[bid] = 0

    def take_slot_updates(self) -> list[tuple[int, int]]:
        """Drain accumulated ``(target_block_id, draft_slot_id)`` updates for
        the current step and release step-quarantined slots for future steps."""
        updates = list(self._pending_updates.items())
        self._pending_updates.clear()
        self._reallocated_old_slots.clear()
        self._step_allocated_blocks.clear()
        self._step_cow_pinned_blocks.clear()
        if self._quarantined_slots:
            for slot_id in sorted(self._quarantined_slots, reverse=True):
                self._free_slots.append(slot_id)
            self._quarantined_slots.clear()
        return updates


class DraftSwaPrefixGuard:
    """Prevents local HBM prefix hits from serving missing draft KV blocks.

    Tracks physical HBM block IDs populated without draft KV (by either a
    target-only offload DRAM load or an SWA-capped Stage-3 transfer) as well as
    blocks lacking a resident draft slot when compact HBM draft KV
    (``DraftHbmSlotDirectory``) is active. On any local prefix lookup for a
    request of length ``L``, if any matched block at logical index
    ``>= first_swa_block(L)`` lacks draft KV, the local hit is truncated right
    before the first missing block so those trailing blocks are freshly
    allocated and recomputed/fetched with valid draft KV.
    """

    def __init__(
        self,
        *,
        sliding_window: int,
        logical_block_tokens: int,
        hbm_slot_dir: DraftHbmSlotDirectory | None = None,
        is_stage3_producer: bool = False,
    ) -> None:
        if sliding_window <= 0 or logical_block_tokens <= 0:
            raise ValueError(
                "sliding_window and logical_block_tokens must be positive: "
                f"{sliding_window}, {logical_block_tokens}"
            )
        self.sliding_window = int(sliding_window)
        self.logical_block_tokens = int(logical_block_tokens)
        self.hbm_slot_dir: DraftHbmSlotDirectory | None = hbm_slot_dir
        self.is_stage3_producer: bool = bool(is_stage3_producer)
        self.missing_block_ids: set[int] = set()
        # Physical block IDs that lacked draft KV prior to being freshly
        # reallocated in the current scheduler step; retained until
        # build_connector_meta finishes so urgent victim draft stores never
        # pack uninitialized draft KV after allocate_slots discards them from
        # missing_block_ids.
        self.reallocated_missing: set[int] = set()
        self.truncations: int = 0
        self.truncated_blocks: int = 0

    def has_potential_missing(self) -> bool:
        return bool(self.missing_block_ids) or self.hbm_slot_dir is not None

    def is_block_missing(self, block_id: int) -> bool:
        bid = int(block_id)
        if bid in self.missing_block_ids:
            return True
        return self.hbm_slot_dir is not None and not self.hbm_slot_dir.has_slot(bid)

    def mark_draft_missing(self, block_ids: Sequence[int]) -> None:
        for block_id in block_ids:
            bid = int(block_id)
            if bid != 0:
                self.missing_block_ids.add(bid)

    def effective_request_tokens(self, request: Any) -> int:
        """Lower-bound sequence length governing which logical blocks need
        live draft KV across prefill, offload sidecar, and Stage-3 handoff.

        A Stage-3 producer transfers ``prompt_tokens - 1`` tokens unless
        ``_p_side_truncated`` already shortened the prompt. When
        ``prompt_tokens - (sliding_window - 1)`` lands on a logical block
        boundary (e.g. ``94207`` with ``sw=4096, B=1024``), ``first_swa(N-1)``
        is one block earlier than ``first_swa(N)``; using ``prompt_tokens - 1``
        keeps prefix truncation, HBM slot pinning, sidecar restoration, and
        Stage-3 packing aligned to the same window boundary.
        """
        num_tokens = int(request.num_tokens)
        params = (
            request.__dict__.get("kv_transfer_params")
            if isinstance(request, SimpleNamespace)
            else request.kv_transfer_params
        )
        if isinstance(params, Mapping):
            transfer_tokens = params.get("num_tokens")
            if isinstance(transfer_tokens, int) and transfer_tokens > 0:
                num_tokens = min(num_tokens, transfer_tokens)
        if self.is_stage3_producer and not (
            isinstance(params, Mapping) and bool(params.get("_p_side_truncated"))
        ):
            raw_prompt = (
                request.__dict__.get("num_prompt_tokens", num_tokens)
                if isinstance(request, SimpleNamespace)
                else request.num_prompt_tokens
            )
            prompt_tokens = int(raw_prompt)
            if prompt_tokens > 1:
                num_tokens = min(num_tokens, prompt_tokens - 1)
        return num_tokens

    def safe_local_prefix_tokens(
        self,
        group_blocks: Sequence[Any],
        *,
        num_tokens: int,
        matched_tokens: int,
        count_stats: bool = True,
    ) -> int:
        """Largest safe prefix token count ``<= matched_tokens`` with valid draft KV
        for every matched block overlapping ``[first_swa(num_tokens), ...)``."""
        if matched_tokens <= 0 or not group_blocks or not self.has_potential_missing():
            return matched_tokens
        if num_tokens <= 0:
            return matched_tokens
        first_swa = draft_swa_first_block(
            num_tokens, self.sliding_window, self.logical_block_tokens
        )
        matched_blocks = min(
            len(group_blocks),
            (matched_tokens + self.logical_block_tokens - 1)
            // self.logical_block_tokens,
        )
        for idx in range(first_swa, matched_blocks):
            block = group_blocks[idx]
            block_id = int(block) if isinstance(block, int) else int(block.block_id)
            if self.is_block_missing(block_id):
                safe_tokens = idx * self.logical_block_tokens
                if count_stats:
                    self.truncations += 1
                    self.truncated_blocks += matched_blocks - idx
                return safe_tokens
        return matched_tokens


_ATTACHED_PREFIX_GUARDS: WeakKeyDictionary[Any, DraftSwaPrefixGuard] = (
    WeakKeyDictionary()
)


def get_draft_swa_prefix_guard(kv_cache_manager: Any) -> DraftSwaPrefixGuard | None:
    """Return the ``DraftSwaPrefixGuard`` attached to ``kv_cache_manager``, if any."""
    if not _ATTACHED_PREFIX_GUARDS:
        return None
    try:
        return _ATTACHED_PREFIX_GUARDS.get(kv_cache_manager)
    except TypeError:
        return None


def attach_draft_swa_prefix_guard(
    kv_cache_manager: Any,
    *,
    sliding_window: int,
    logical_block_tokens: int,
    hbm_slot_capacity: int | None = None,
    is_stage3_producer: bool = False,
) -> DraftSwaPrefixGuard:
    """Attach (or reuse) a ``DraftSwaPrefixGuard`` on a ``KVCacheManager``."""
    resolved_hbm_slots = (
        parse_draft_kv_hbm_slots()
        if hbm_slot_capacity is None
        else int(hbm_slot_capacity)
    )
    if resolved_hbm_slots < 0:
        raise ValueError(
            f"hbm_slot_capacity must be non-negative, got {resolved_hbm_slots}"
        )
    existing = _ATTACHED_PREFIX_GUARDS.get(kv_cache_manager)
    if existing is not None:
        if existing.logical_block_tokens != logical_block_tokens:
            raise ValueError(
                "DraftSwaPrefixGuard logical_block_tokens mismatch: "
                f"{existing.logical_block_tokens} vs {logical_block_tokens}"
            )
        existing.sliding_window = max(existing.sliding_window, int(sliding_window))
        if existing.hbm_slot_dir is not None:
            existing.hbm_slot_dir.sliding_window = existing.sliding_window
        if is_stage3_producer:
            existing.is_stage3_producer = True
        return existing

    hbm_slot_dir = (
        DraftHbmSlotDirectory(
            capacity=resolved_hbm_slots,
            sliding_window=sliding_window,
            logical_block_tokens=logical_block_tokens,
        )
        if resolved_hbm_slots > 0
        else None
    )
    guard = DraftSwaPrefixGuard(
        sliding_window=sliding_window,
        logical_block_tokens=logical_block_tokens,
        hbm_slot_dir=hbm_slot_dir,
        is_stage3_producer=is_stage3_producer,
    )

    orig_get_computed = kv_cache_manager.get_computed_blocks

    @wraps(orig_get_computed)
    def guarded_get_computed_blocks(
        request: Any, max_cache_hit_length: int | None = None
    ):
        # vLLM 0.32.0 takes only (self, request); vLLM >=0.34 adds optional
        # max_cache_hit_length. Forward 1 arg when None so both versions work.
        blocks, num_local, shared_boundary = (
            orig_get_computed(request)
            if max_cache_hit_length is None
            else orig_get_computed(request, max_cache_hit_length)
        )
        if num_local > 0 and guard.has_potential_missing() and blocks.blocks:
            req_tokens = guard.effective_request_tokens(request)
            safe_tokens = guard.safe_local_prefix_tokens(
                blocks.blocks[0], num_tokens=req_tokens, matched_tokens=num_local
            )
            if safe_tokens < num_local:
                blocks = kv_cache_manager.truncate_computed_blocks(blocks, safe_tokens)
                shared_boundary = min(shared_boundary, safe_tokens)
                num_local = safe_tokens
        return blocks, num_local, shared_boundary

    kv_cache_manager.get_computed_blocks = guarded_get_computed_blocks

    orig_get_for_conn = kv_cache_manager.get_computed_blocks_for_connector

    @wraps(orig_get_for_conn)
    def guarded_get_computed_blocks_for_connector(
        request: Any, max_cache_hit_length: int | None = None
    ):
        blocks, num_local, shared_boundary, diverged = (
            orig_get_for_conn(request)
            if max_cache_hit_length is None
            else orig_get_for_conn(request, max_cache_hit_length)
        )
        if num_local > 0 and guard.has_potential_missing() and blocks.blocks:
            req_tokens = guard.effective_request_tokens(request)
            safe_tokens = guard.safe_local_prefix_tokens(
                blocks.blocks[0], num_tokens=req_tokens, matched_tokens=num_local
            )
            if safe_tokens < num_local:
                blocks = kv_cache_manager.truncate_computed_blocks(blocks, safe_tokens)
                shared_boundary = min(shared_boundary, safe_tokens)
                num_local = safe_tokens
        return blocks, num_local, shared_boundary, diverged

    kv_cache_manager.get_computed_blocks_for_connector = (
        guarded_get_computed_blocks_for_connector
    )

    def _window_start_for_alloc(
        request: Any,
        *,
        num_new_tokens: int,
        num_new_computed_tokens: int,
        num_external_computed_tokens: int,
        prev_count: int,
    ) -> int:
        eff_tokens = guard.effective_request_tokens(request)
        if num_external_computed_tokens > 0 and num_new_tokens == 0:
            return draft_swa_first_block(
                max(1, eff_tokens), guard.sliding_window, guard.logical_block_tokens
            )
        num_prompt = int(request.num_prompt_tokens)
        prev_computed = int(request.num_computed_tokens)
        computed_before_new = prev_computed + int(num_new_computed_tokens)
        after_step = (
            computed_before_new
            + int(num_external_computed_tokens)
            + int(num_new_tokens)
        )
        if (
            prev_count > 0
            and computed_before_new >= num_prompt
            and after_step >= eff_tokens
        ):
            # Active decode step: keep one extra block pinned across optimistic
            # async spec-decode rollback so the drafter's live SWA boundary is
            # never evicted while the step is in flight, without clamping long
            # decode outputs back to the prompt-time Stage-3 transfer length.
            spec_slack = max(int(num_new_tokens), 16)
            anchor_tokens = max(
                1, min(int(request.num_tokens), prev_computed - spec_slack)
            )
        else:
            # Prompt prefill or preempt-resume recompute: align identically
            # with safe_local_prefix_tokens's first_swa(eff_tokens).
            anchor_tokens = max(1, eff_tokens)
        return draft_swa_first_block(
            anchor_tokens, guard.sliding_window, guard.logical_block_tokens
        )

    orig_allocate_slots = kv_cache_manager.allocate_slots

    @wraps(orig_allocate_slots)
    def guarded_allocate_slots(
        request: Any,
        num_new_tokens: int,
        num_new_computed_tokens: int = 0,
        new_computed_blocks: Any = None,
        num_lookahead_tokens: int = 0,
        num_external_computed_tokens: int = 0,
        delay_cache_blocks: bool = False,
        num_encoder_tokens: int = 0,
        full_sequence_must_fit: bool = False,
        reserved_blocks: int = 0,
        has_scheduled_reqs: bool = True,
        skip_zeroing_group_ids: tuple[int, ...] = (),
    ):
        prev_blocks = kv_cache_manager.get_blocks(request.request_id)
        prev_group = (
            prev_blocks.blocks[0]
            if prev_blocks is not None and prev_blocks.blocks
            else ()
        )
        prev_count = len(prev_group)
        adopted_group = (
            new_computed_blocks.blocks[0]
            if new_computed_blocks is not None and new_computed_blocks.blocks
            else ()
        )
        adopted_count = len(adopted_group)
        window_start = 0
        alloc_start = 0
        is_async_load = num_external_computed_tokens > 0 and num_new_tokens == 0
        extra_reserve = 0
        logical_b = guard.logical_block_tokens
        prev_computed = int(
            request.__dict__.get("num_computed_tokens", 0)
            if isinstance(request, SimpleNamespace)
            else request.num_computed_tokens
        )
        local_computed = prev_computed + int(num_new_computed_tokens)
        local_full_blocks = local_computed // logical_b
        has_partial_cow = (
            adopted_count > 0
            and local_computed % logical_b != 0
            and adopted_count == local_full_blocks + 1
        )
        if hbm_slot_dir is not None:
            window_start = _window_start_for_alloc(
                request,
                num_new_tokens=num_new_tokens,
                num_new_computed_tokens=num_new_computed_tokens,
                num_external_computed_tokens=num_external_computed_tokens,
                prev_count=prev_count,
            )
            alloc_start = (
                local_full_blocks
                if has_partial_cow
                else max(local_full_blocks, adopted_count)
            )
            total_tokens_after = (
                local_computed
                + int(num_external_computed_tokens)
                + int(num_new_tokens)
                + int(num_lookahead_tokens)
            )
            total_blocks_after = (
                (total_tokens_after + logical_b - 1) // logical_b
                if total_tokens_after > 0
                else 0
            )
            existing_count = max(prev_count, adopted_count)
            n_alloc_blocks = max(0, total_blocks_after - existing_count) + (
                1 if has_partial_cow else 0
            )
            needed_slots = 0
            for idx in range(max(window_start, alloc_start), total_blocks_after):
                if idx < prev_count:
                    bid = int(prev_group[idx].block_id)
                    if bid != 0 and not hbm_slot_dir.has_slot(bid):
                        needed_slots += 1
                else:
                    needed_slots += 1
            if is_async_load:
                eff_tokens = guard.effective_request_tokens(request)
                max_tail = draft_swa_max_tail_blocks(guard.sliding_window, logical_b)
                final_blocks = (eff_tokens + 1 + 16 + logical_b - 1) // logical_b
                post_load_blocks = max(
                    0, final_blocks - max(window_start, total_blocks_after)
                )
                extra_reserve = min(max_tail + 1, max(1, post_load_blocks))
            if (
                needed_slots > 0 or extra_reserve > 0
            ) and not hbm_slot_dir.can_satisfy_alloc(
                request.request_id,
                prev_group,
                adopted_group_blocks=adopted_group,
                window_start=window_start,
                needed_slots=needed_slots,
                n_alloc_blocks=n_alloc_blocks,
                extra_reserve=extra_reserve,
            ):
                return None
        result = orig_allocate_slots(
            request,
            num_new_tokens,
            num_new_computed_tokens,
            new_computed_blocks,
            num_lookahead_tokens,
            num_external_computed_tokens,
            delay_cache_blocks,
            num_encoder_tokens,
            full_sequence_must_fit,
            reserved_blocks,
            has_scheduled_reqs,
            skip_zeroing_group_ids,
        )
        if result is not None:
            req_blocks = kv_cache_manager.get_blocks(request.request_id)
            if guard.missing_block_ids:
                if req_blocks is not None and req_blocks.blocks:
                    fresh_start = (
                        local_full_blocks
                        if has_partial_cow
                        else max(prev_count, adopted_count)
                    )
                    for block in req_blocks.blocks[0][fresh_start:]:
                        bid = int(block.block_id)
                        if bid in guard.missing_block_ids:
                            guard.missing_block_ids.discard(bid)
                            guard.reallocated_missing.add(bid)
                elif result.blocks:
                    for block in result.blocks[0]:
                        bid = int(block.block_id)
                        if bid in guard.missing_block_ids:
                            guard.missing_block_ids.discard(bid)
                            guard.reallocated_missing.add(bid)
            if (
                hbm_slot_dir is not None
                and req_blocks is not None
                and req_blocks.blocks
            ):
                if has_partial_cow and local_full_blocks >= window_start:
                    cow_src_bid = int(adopted_group[local_full_blocks].block_id)
                    req_group = req_blocks.blocks[0]
                    if (
                        cow_src_bid != 0
                        and local_full_blocks < len(req_group)
                        and int(req_group[local_full_blocks].block_id) != cow_src_bid
                    ):
                        hbm_slot_dir.pin_cow_source(cow_src_bid)
                hbm_slot_dir.pin_request_window(
                    request.request_id,
                    req_blocks.blocks[0],
                    window_start=window_start,
                    alloc_start=alloc_start,
                )
                if is_async_load:
                    hbm_slot_dir.set_async_load_reserve(
                        request.request_id, extra_reserve
                    )
                elif num_new_tokens > 0:
                    hbm_slot_dir.clear_async_load_reserve(request.request_id)
        return result

    kv_cache_manager.allocate_slots = guarded_allocate_slots

    if hbm_slot_dir is not None:
        in_direct_free = [False]
        orig_free = kv_cache_manager.free

        @wraps(orig_free)
        def guarded_free(request: Any, *args: Any, **kwargs: Any):
            in_direct_free[0] = True
            try:
                return orig_free(request, *args, **kwargs)
            finally:
                in_direct_free[0] = False
                hbm_slot_dir.unpin_request(request.request_id)

        kv_cache_manager.free = guarded_free

        orig_pop_for_free = kv_cache_manager.pop_blocks_for_free

        @wraps(orig_pop_for_free)
        def guarded_pop_blocks_for_free(request: Any, *args: Any, **kwargs: Any):
            blocks = orig_pop_for_free(request, *args, **kwargs)
            if blocks:
                hbm_slot_dir.defer_unpin_request(request.request_id, blocks)
            else:
                hbm_slot_dir.unpin_request(request.request_id)
            return blocks

        kv_cache_manager.pop_blocks_for_free = guarded_pop_blocks_for_free

        orig_evict = kv_cache_manager.evict_blocks

        @wraps(orig_evict)
        def guarded_evict_blocks(block_ids: Any, *args: Any, **kwargs: Any):
            res = orig_evict(block_ids, *args, **kwargs)
            hbm_slot_dir.release_blocks(list(block_ids))
            return res

        kv_cache_manager.evict_blocks = guarded_evict_blocks

        orig_reset = kv_cache_manager.reset_prefix_cache

        @wraps(orig_reset)
        def guarded_reset_prefix_cache(*args: Any, **kwargs: Any):
            ok = orig_reset(*args, **kwargs)
            if ok:
                hbm_slot_dir.release_all_unpinned()
            return ok

        kv_cache_manager.reset_prefix_cache = guarded_reset_prefix_cache

        block_pool = kv_cache_manager.block_pool
        if block_pool is not None:
            orig_get_new = block_pool.get_new_blocks

            @wraps(orig_get_new)
            def guarded_get_new_blocks(num_blocks: int, *args: Any, **kwargs: Any):
                blocks = orig_get_new(num_blocks, *args, **kwargs)
                hbm_slot_dir.on_blocks_reallocated([b.block_id for b in blocks])
                return blocks

            block_pool.get_new_blocks = guarded_get_new_blocks

            orig_free_blocks = block_pool.free_blocks

            @wraps(orig_free_blocks)
            def guarded_free_blocks(ordered_blocks: Any, *args: Any, **kwargs: Any):
                blocks_list = list(ordered_blocks)
                res = orig_free_blocks(blocks_list, *args, **kwargs)
                direct = in_direct_free[0]
                for b in blocks_list:
                    if not direct:
                        hbm_slot_dir.release_deferred_pin(b.block_id, block_obj=b)
                    if b.ref_cnt == 0:
                        hbm_slot_dir.release_deferred_pin(
                            b.block_id, block_obj=b, force_clear=True
                        )
                return res

            block_pool.free_blocks = guarded_free_blocks

    _ATTACHED_PREFIX_GUARDS[kv_cache_manager] = guard
    return guard


class DraftSwaSidecarDirectory:
    """Scheduler-owned lockstep LRU directory for the offload draft sidecar.

    Assigns deterministic host slot indices ``0 .. capacity - 1`` so all worker
    ranks execute identical slot placements with zero cross-rank collectives.
    """

    def __init__(
        self,
        *,
        capacity: int,
        sliding_window: int,
        logical_block_tokens: int,
        root_blocks: int = DEFAULT_DRAFT_SWA_ROOT_BLOCKS,
    ) -> None:
        if capacity < 0:
            raise ValueError(f"capacity must be non-negative, got {capacity}")
        if sliding_window <= 0 or logical_block_tokens <= 0:
            raise ValueError(
                "sliding_window and logical_block_tokens must be positive: "
                f"{sliding_window}, {logical_block_tokens}"
            )
        if root_blocks < 0:
            raise ValueError(f"root_blocks must be non-negative, got {root_blocks}")
        self.capacity = int(capacity)
        self.sliding_window = int(sliding_window)
        self.logical_block_tokens = int(logical_block_tokens)
        self.root_blocks = int(root_blocks)
        self._ready_slots: OrderedDict[OffloadKey, int] = OrderedDict()
        self._free_slots: list[int] = list(range(self.capacity - 1, -1, -1))
        self._pins: dict[OffloadKey, int] = {}
        self._storing_keys: set[OffloadKey] = set()
        self._inflight_stores: dict[int, list[tuple[OffloadKey, int]]] = {}
        # load_id -> (pinned_keys, [(slot_idx, dst_block_id), ...])
        self._inflight_loads: dict[
            int, tuple[list[OffloadKey], list[tuple[int, int]]]
        ] = {}
        self._next_batch_id: int = 1
        self.branch_caps: int = 0
        self.branch_capped_chunks: int = 0
        self.store_skipped_missing_draft: int = 0
        self.store_skipped_full: int = 0

    def has_ready(self, key: OffloadKey) -> bool:
        return key in self._ready_slots

    def touch_existing_keys(self, keys: Sequence[OffloadKey]) -> int:
        """Refresh already-ready sidecar keys to MRU tail-first without
        allocating or pinning so arriving requests keep their SWA tail alive."""
        if not keys or not self._ready_slots:
            return 0
        touched = 0
        for key in reversed(keys):
            if key in self._ready_slots:
                self._ready_slots.move_to_end(key)
                touched += 1
        return touched

    def cap_host_hit_chunks(
        self,
        *,
        prompt_tokens: int,
        local_chunks: int,
        candidate_host_chunks: int,
        keys: Sequence[OffloadKey],
    ) -> int:
        """Cap a candidate target DRAM hit so every loaded chunk inside the
        request's active sliding window has ready draft KV in the sidecar.

        Chunks strictly below ``first_swa_block(prompt_tokens)`` never need
        draft KV and are always kept in full.
        """
        if candidate_host_chunks <= 0:
            return 0
        if len(keys) < candidate_host_chunks:
            raise ValueError(
                f"Expected at least {candidate_host_chunks} keys, got {len(keys)}"
            )
        first_swa = draft_swa_first_block(
            prompt_tokens, self.sliding_window, self.logical_block_tokens
        )
        total = local_chunks + candidate_host_chunks
        if total <= first_swa:
            return candidate_host_chunks
        check_start = max(local_chunks, first_swa)
        for chunk_idx in range(check_start, total):
            key = keys[chunk_idx - local_chunks]
            if key not in self._ready_slots:
                capped = chunk_idx - local_chunks
                self.branch_caps += 1
                self.branch_capped_chunks += candidate_host_chunks - capped
                return capped
        return candidate_host_chunks

    def prepare_load(
        self,
        *,
        load_id: int,
        keys: Sequence[OffloadKey],
        device_block_ids: Sequence[int],
        prompt_tokens: int,
        local_chunks: int,
    ) -> tuple[list[tuple[int, int]], list[int]] | None:
        """Pin draft sidecar slots needed for a host target load.

        Returns ``(draft_pairs, target_only_blocks)`` where ``draft_pairs`` is
        ``[(slot_idx, dst_block_id), ...]`` for chunks in
        ``[max(local_chunks, first_swa), local_chunks + len(keys))``, and
        ``target_only_blocks`` are the loaded blocks strictly below
        ``first_swa`` (which have no draft KV restored). Returns ``None`` if
        any required draft key is no longer ready (eviction race).
        """
        if len(keys) != len(device_block_ids):
            raise ValueError(
                "keys and device_block_ids length mismatch: "
                f"{len(keys)} vs {len(device_block_ids)}"
            )
        if not keys:
            return [], []
        first_swa = draft_swa_first_block(
            prompt_tokens, self.sliding_window, self.logical_block_tokens
        )
        split_idx = max(0, min(len(keys), first_swa - local_chunks))
        target_only_blocks = [int(b) for b in device_block_ids[:split_idx]]
        needed_keys = list(keys[split_idx:])
        needed_blocks = [int(b) for b in device_block_ids[split_idx:]]
        for key in needed_keys:
            if key not in self._ready_slots:
                return None
        draft_pairs: list[tuple[int, int]] = []
        for key, dst_block in zip(needed_keys, needed_blocks, strict=True):
            slot_idx = self._ready_slots[key]
            self._ready_slots.move_to_end(key)
            self._pins[key] = self._pins.get(key, 0) + 1
            draft_pairs.append((slot_idx, dst_block))
        if draft_pairs:
            self._inflight_loads[load_id] = (needed_keys, draft_pairs)
        return draft_pairs, target_only_blocks

    def take_load_pairs(self, load_id: int) -> list[tuple[int, int]]:
        """Release pins for a finished/failed load and return its draft pairs."""
        entry = self._inflight_loads.pop(load_id, None)
        if entry is None:
            return []
        pinned_keys, draft_pairs = entry
        for key in pinned_keys:
            rem = self._pins.get(key, 0) - 1
            if rem <= 0:
                self._pins.pop(key, None)
            else:
                self._pins[key] = rem
        return draft_pairs

    def select_store_entries(
        self,
        *,
        req_keys: Sequence[OffloadKey],
        req_num_tokens: int,
        store_keys: Sequence[OffloadKey],
        store_blocks: Sequence[int],
        missing_block_ids: set[int] | frozenset[int],
    ) -> list[tuple[OffloadKey, int]]:
        """Select the draft-worthy ``(key, device_block_id)`` subset of a store job.

        Keeps only chunks in the request's active SWA tail
        ``[first_swa(req_num_tokens), len(req_keys))`` or root prefix
        ``[0, root_blocks)``, skipping any block whose HBM draft KV is missing
        and touching already-ready keys in LRU without redundant D2H copies.
        """
        if self.capacity == 0 or not store_keys or not req_keys or req_num_tokens <= 0:
            return []
        if len(store_keys) != len(store_blocks):
            raise ValueError(
                "store_keys and store_blocks length mismatch: "
                f"{len(store_keys)} vs {len(store_blocks)}"
            )
        # Clamp to the full-chunk prefix length so a trailing partial block or
        # Prefill's generated token cannot shift first_swa past a chunk that an
        # exact prompt replay would require.
        effective_tokens = min(
            req_num_tokens, len(req_keys) * self.logical_block_tokens
        )
        first_swa = draft_swa_first_block(
            effective_tokens, self.sliding_window, self.logical_block_tokens
        )
        key_positions = {key: idx for idx, key in enumerate(req_keys)}
        selected: list[tuple[OffloadKey, int]] = []
        seen: set[OffloadKey] = set()
        for key, block_id in zip(store_keys, store_blocks, strict=True):
            if key in seen:
                continue
            chunk_idx = key_positions.get(key)
            if chunk_idx is None:
                continue
            if chunk_idx < first_swa and chunk_idx >= self.root_blocks:
                continue
            bid = int(block_id)
            if bid in missing_block_ids:
                self.store_skipped_missing_draft += 1
                continue
            if key in self._ready_slots:
                self._ready_slots.move_to_end(key)
                seen.add(key)
                continue
            if key in self._storing_keys:
                seen.add(key)
                continue
            selected.append((key, bid))
            seen.add(key)
        return selected

    def _allocate_slot(self) -> int | None:
        if self._free_slots:
            return self._free_slots.pop()
        evict_key: OffloadKey | None = None
        evict_slot: int | None = None
        for old_key, slot_idx in self._ready_slots.items():
            if self._pins.get(old_key, 0) == 0:
                evict_key = old_key
                evict_slot = slot_idx
                break
        if evict_key is not None:
            del self._ready_slots[evict_key]
            return evict_slot
        return None

    def reserve_store_batch(
        self, entries: Sequence[tuple[OffloadKey, int]]
    ) -> tuple[int, list[tuple[int, int]]] | None:
        """Reserve sidecar slots; returns ``(batch_id, [(block, slot)])``."""
        if self.capacity == 0 or not entries:
            return None
        reserved_keys: list[tuple[OffloadKey, int]] = []
        block_slot_pairs: list[tuple[int, int]] = []
        for key, block_id in entries:
            if key in self._ready_slots:
                self._ready_slots.move_to_end(key)
                continue
            if key in self._storing_keys:
                continue
            slot_idx = self._allocate_slot()
            if slot_idx is None:
                self.store_skipped_full += 1
                continue
            self._storing_keys.add(key)
            reserved_keys.append((key, slot_idx))
            block_slot_pairs.append((int(block_id), slot_idx))
        if not reserved_keys:
            return None
        batch_id = self._next_batch_id
        self._next_batch_id += 1
        self._inflight_stores[batch_id] = reserved_keys
        return batch_id, block_slot_pairs

    def commit_store_batch(self, batch_id: int) -> None:
        """Make a completed draft store batch visible to lookups."""
        entries = self._inflight_stores.pop(batch_id, None)
        if entries is None:
            return
        for key, slot_idx in entries:
            self._storing_keys.discard(key)
            old_slot = self._ready_slots.pop(key, None)
            if old_slot is not None and old_slot != slot_idx:
                self._free_slots.append(old_slot)
            self._ready_slots[key] = slot_idx


def _is_cpu_tensor(tensor: torch.Tensor) -> bool:
    return tensor.device.type == "cpu"


def _default_draft_d2h(
    device_tensor: torch.Tensor,
    host_tensor: torch.Tensor,
    num_rows: int | None = None,
) -> None:
    if _is_cpu_tensor(device_tensor):
        if num_rows is not None and num_rows < device_tensor.shape[0]:
            host_tensor[:num_rows].copy_(device_tensor[:num_rows])
        else:
            host_tensor.copy_(device_tensor)
        return
    from torch_tpu._internal.batch_transfer import batch_transfer_d2h_sync

    if num_rows is not None and num_rows < device_tensor.shape[0]:
        batch_transfer_d2h_sync([device_tensor], [host_tensor], [0], [0], [num_rows])
    else:
        batch_transfer_d2h_sync([device_tensor], [host_tensor])


def _default_draft_d2h_async(
    device_tensor: torch.Tensor,
    host_tensor: torch.Tensor,
    num_rows: int | None = None,
) -> Any:
    if _is_cpu_tensor(device_tensor):
        _default_draft_d2h(device_tensor, host_tensor, num_rows=num_rows)
        return None
    from torch_tpu._internal.batch_transfer import batch_transfer_d2h

    if num_rows is not None and num_rows < device_tensor.shape[0]:
        return batch_transfer_d2h([device_tensor], [host_tensor], [0], [0], [num_rows])
    return batch_transfer_d2h([device_tensor], [host_tensor])


def _default_draft_h2d(
    host_tensor: torch.Tensor,
    device_tensor: torch.Tensor,
    num_rows: int | None = None,
) -> None:
    if _is_cpu_tensor(device_tensor):
        if num_rows is not None and num_rows < device_tensor.shape[0]:
            device_tensor[:num_rows].copy_(host_tensor[:num_rows])
        else:
            device_tensor.copy_(host_tensor)
        return
    from torch_tpu._internal.batch_transfer import batch_transfer_h2d_sync

    if num_rows is not None and num_rows < device_tensor.shape[0]:
        batch_transfer_h2d_sync([host_tensor], [device_tensor], [0], [0], [num_rows])
    else:
        batch_transfer_h2d_sync([host_tensor], [device_tensor])


def _default_enqueue_writes(tensors: Sequence[torch.Tensor]) -> None:
    if not tensors or tensors[0].device.type == "cpu":
        return
    from torch_tpu._internal import sync

    sync.synchronize(list(tensors), wait=False)


def _default_sync_wait(tensors: Sequence[torch.Tensor]) -> None:
    if not tensors or tensors[0].device.type == "cpu":
        return
    from vllm_torchtpu.utils import synchronize_tensors

    synchronize_tensors(list(tensors), wait=True)


class DraftSwaWorkerSidecar:
    """Worker-side host RAM pool and multi-buffer HBM staging rings for draft KV."""

    def __init__(
        self,
        draft_pools: Sequence[torch.Tensor],
        *,
        num_blocks: int,
        capacity: int | None,
        staging_rows: int = DRAFT_OFFLOAD_STAGING_ROWS,
        staging_buffers: int = DRAFT_OFFLOAD_STAGING_BUFFERS,
        programs: Callable[[Any], tuple[Callable, Callable]] | None = None,
        d2h_fn: Callable[[torch.Tensor, torch.Tensor], None] | None = None,
        d2h_async_fn: Callable[[torch.Tensor, torch.Tensor, int | None], Any]
        | None = None,
        h2d_fn: Callable[[torch.Tensor, torch.Tensor], None] | None = None,
        record_event_fn: Callable[[], Any] | None = None,
        event_retired_fn: Callable[[Any], bool] | None = None,
        enqueue_writes_fn: Callable[[Sequence[torch.Tensor]], None] | None = None,
        sync_wait_fn: Callable[[Sequence[torch.Tensor]], None] | None = None,
    ) -> None:
        import torch

        from vllm_torchtpu.offload.raiden_staging import StagingBuffer

        if not draft_pools:
            raise ValueError("DraftSwaWorkerSidecar requires at least one draft pool")
        if staging_rows <= 0:
            raise ValueError(f"staging_rows must be > 0, got {staging_rows}")
        if staging_buffers <= 0:
            raise ValueError(f"staging_buffers must be > 0, got {staging_buffers}")
        if capacity is not None and capacity <= 0:
            raise ValueError(f"capacity must be > 0, got {capacity}")
        device = draft_pools[0].device
        self.staging_rows = int(staging_rows)
        self.staging_buffers = int(staging_buffers)
        self.capacity: int | None = int(capacity) if capacity is not None else None
        self._store_stagings: list[StagingBuffer] = [
            StagingBuffer(
                draft_pools,
                num_blocks=num_blocks,
                rows=self.staging_rows,
                device=device,
                programs=programs,
            )
            for _ in range(self.staging_buffers)
        ]
        self._load_stagings: list[StagingBuffer] = [
            StagingBuffer(
                draft_pools,
                num_blocks=num_blocks,
                rows=self.staging_rows,
                device=device,
                programs=programs,
            )
            for _ in range(self.staging_buffers)
        ]
        self.row_bytes = int(self._store_stagings[0].row_bytes)
        self.hbm_bytes = 2 * self.staging_buffers * self.staging_rows * self.row_bytes
        self.host_pool: torch.Tensor | None = (
            torch.empty((self.capacity, self.row_bytes), dtype=torch.int8, device="cpu")
            if self.capacity is not None
            else None
        )
        staging_shape = self._store_stagings[0].tensor.shape
        self._cpu_store_scratches: list[torch.Tensor] = [
            torch.empty(staging_shape, dtype=torch.int8, device="cpu")
            for _ in range(self.staging_buffers)
        ]
        self._cpu_load_scratches: list[torch.Tensor] = [
            torch.empty(staging_shape, dtype=torch.int8, device="cpu")
            for _ in range(self.staging_buffers)
        ]
        self._custom_d2h = d2h_fn
        self._custom_d2h_async = d2h_async_fn
        self._custom_h2d = h2d_fn
        self._partial_slice_supported: bool = self.row_bytes % 4096 == 0
        self._record_event = record_event_fn
        self._event_retired = event_retired_fn
        self._enqueue_writes = enqueue_writes_fn or _default_enqueue_writes
        self._sync_wait = sync_wait_fn or _default_sync_wait

        # Multi-buffer store ring:
        #   _free_store_bufs -> _pending_packs (device fence) -> _pending_d2h
        #   (async TransferFuture) -> _free_store_bufs.
        self._free_store_bufs: deque[int] = deque(range(self.staging_buffers))
        self._pending_packs: deque[tuple[int, int, list[int], Any]] = deque()
        self._pending_d2h: deque[tuple[int, int, list[int], Any]] = deque()
        self._batch_remaining_chunks: dict[int, int] = {}
        self._urgent_pack_tensors: list[torch.Tensor] = []

        # Multi-buffer load ring:
        #   _free_load_bufs -> _busy_load_bufs (unpack fence) -> _free_load_bufs.
        self._free_load_bufs: deque[int] = deque(range(self.staging_buffers))
        self._busy_load_bufs: deque[tuple[int, Any]] = deque()

    @property
    def store_staging(self):
        return self._store_stagings[0]

    @property
    def load_staging(self):
        return self._load_stagings[0]

    def ensure_host_pool(self, capacity: int) -> torch.Tensor:
        """Allocate ``host_pool`` lazily (used by ``cpu_bytes_to_use='auto'``)."""
        import torch

        if capacity <= 0:
            raise ValueError(f"draft sidecar capacity must be > 0, got {capacity}")
        if self.host_pool is None:
            self.capacity = int(capacity)
            self.host_pool = torch.empty(
                (self.capacity, self.row_bytes), dtype=torch.int8, device="cpu"
            )
        elif self.capacity != int(capacity):
            raise RuntimeError(
                "DraftSwaWorkerSidecar capacity mismatch: "
                f"allocated={self.capacity}, scheduler={capacity}"
            )
        return self.host_pool

    def _require_host_pool(self) -> torch.Tensor:
        if self.host_pool is None:
            raise RuntimeError(
                "DraftSwaWorkerSidecar host_pool was not initialized before transfer"
            )
        return self.host_pool

    def precompile(self) -> None:
        import torch

        with torch.no_grad():
            self._store_stagings[0].precompile(max_pairs=self.staging_rows)
        self._sync_wait(
            [
                *(buf.tensor for buf in self._store_stagings),
                *(buf.tensor for buf in self._load_stagings),
                *self._store_stagings[0].pools,
            ]
        )
        if (
            self._custom_d2h is None
            and self._custom_d2h_async is None
            and self._custom_h2d is None
            and self._store_stagings[0].device.type != "cpu"
        ):
            if self.row_bytes % 4096 == 0 and self.staging_rows > 1:
                try:
                    probe_row = (
                        torch.arange(self.row_bytes, dtype=torch.int64) % 127 + 1
                    ).to(torch.int8)
                    load_flat = self._cpu_load_scratches[0].view(
                        self.staging_rows, self.row_bytes
                    )
                    load_flat.zero_()
                    load_flat[0].copy_(probe_row)
                    self._cpu_store_scratches[0].zero_()
                    _default_draft_h2d(
                        self._cpu_load_scratches[0],
                        self._load_stagings[0].tensor,
                        num_rows=1,
                    )
                    _default_draft_d2h(
                        self._load_stagings[0].tensor,
                        self._cpu_store_scratches[0],
                        num_rows=1,
                    )
                    partial_row0 = (
                        self._cpu_store_scratches[0]
                        .view(self.staging_rows, self.row_bytes)[0]
                        .clone()
                    )
                    self._cpu_store_scratches[0].zero_()
                    _default_draft_d2h(
                        self._load_stagings[0].tensor,
                        self._cpu_store_scratches[0],
                        num_rows=None,
                    )
                    full_row0 = self._cpu_store_scratches[0].view(
                        self.staging_rows, self.row_bytes
                    )[0]
                    if torch.equal(partial_row0, probe_row) and torch.equal(
                        partial_row0, full_row0
                    ):
                        self._partial_slice_supported = True
                    else:
                        logger.warning(
                            "DraftSwaWorkerSidecar: partial-slice batch_transfer "
                            "fidelity mismatch; falling back to full %d-row transfers",
                            self.staging_rows,
                        )
                        self._partial_slice_supported = False
                except (RuntimeError, ValueError) as exc:
                    logger.warning(
                        "DraftSwaWorkerSidecar: partial-slice batch_transfer "
                        "probe failed (%s); falling back to full %d-row transfers",
                        exc,
                        self.staging_rows,
                    )
                    self._partial_slice_supported = False
            else:
                self._partial_slice_supported = False

    def clear_urgent_pack_tensors(self) -> None:
        """Drop unconsumed urgent staging tensor references from an earlier step."""
        self._urgent_pack_tensors.clear()

    def consume_urgent_pack_tensors(self) -> list[torch.Tensor]:
        """Return and clear staging tensors packed urgently this step."""
        if self._urgent_pack_tensors:
            tensors = list(self._urgent_pack_tensors)
            self._urgent_pack_tensors.clear()
            return tensors
        return [self._store_stagings[0].tensor]

    def _is_event_retired(self, event: Any) -> bool:
        if event is None:
            return True
        if self._event_retired is not None:
            return bool(self._event_retired(event))
        return self._default_event_retired(event)

    def _new_fence_event(self) -> Any:
        if self._record_event is not None:
            return self._record_event()
        return self._default_record_event()

    def _reap_load_bufs(self) -> None:
        while self._busy_load_bufs:
            buf_idx, event = self._busy_load_bufs[0]
            if not self._is_event_retired(event):
                break
            self._busy_load_bufs.popleft()
            self._free_load_bufs.append(buf_idx)

    def _sync_d2h(self, buf_idx: int, num_rows: int) -> None:
        dev_t = self._store_stagings[buf_idx].tensor
        host_t = self._cpu_store_scratches[buf_idx]
        if self._custom_d2h is not None:
            self._custom_d2h(dev_t, host_t)
            return
        rows_arg = num_rows if self._partial_slice_supported else None
        _default_draft_d2h(dev_t, host_t, num_rows=rows_arg)

    def _launch_d2h_async(self, buf_idx: int, num_rows: int) -> Any:
        dev_t = self._store_stagings[buf_idx].tensor
        host_t = self._cpu_store_scratches[buf_idx]
        rows_arg = num_rows if self._partial_slice_supported else None
        if self._custom_d2h_async is not None:
            return self._custom_d2h_async(dev_t, host_t, rows_arg)
        return _default_draft_d2h_async(dev_t, host_t, num_rows=rows_arg)

    def _sync_h2d(self, buf_idx: int, num_rows: int) -> None:
        host_t = self._cpu_load_scratches[buf_idx]
        dev_t = self._load_stagings[buf_idx].tensor
        if self._custom_h2d is not None:
            self._custom_h2d(host_t, dev_t)
            return
        rows_arg = num_rows if self._partial_slice_supported else None
        _default_draft_h2d(host_t, dev_t, num_rows=rows_arg)

    def _use_async_d2h(self, buf: Any) -> bool:
        if self._custom_d2h_async is not None:
            return True
        return self._custom_d2h is None and buf.device.type != "cpu"

    def _complete_store_chunk(
        self,
        buf_idx: int,
        batch_id: int,
        slot_ids: list[int],
        completed: list[int],
    ) -> None:
        host_pool = self._require_host_pool()
        flat = self._cpu_store_scratches[buf_idx].view(
            self.staging_rows, self.row_bytes
        )
        for row_idx, slot_idx in enumerate(slot_ids):
            host_pool[slot_idx].copy_(flat[row_idx])
        self._free_store_bufs.append(buf_idx)
        rem = self._batch_remaining_chunks[batch_id] - 1
        if rem <= 0:
            del self._batch_remaining_chunks[batch_id]
            completed.append(batch_id)
        else:
            self._batch_remaining_chunks[batch_id] = rem

    def _acquire_store_buf(self, completed: list[int]) -> int:
        if self._free_store_bufs:
            return self._free_store_bufs.popleft()
        if self._pending_d2h:
            buf_idx, batch_id, slot_ids, future = self._pending_d2h.popleft()
            if future is not None:
                future.wait()
            self._complete_store_chunk(buf_idx, batch_id, slot_ids, completed)
            return self._free_store_bufs.popleft()
        buf_idx, batch_id, slot_ids, _ = self._pending_packs.popleft()
        self._sync_wait([self._store_stagings[buf_idx].tensor])
        self._sync_d2h(buf_idx, len(slot_ids))
        self._complete_store_chunk(buf_idx, batch_id, slot_ids, completed)
        return self._free_store_bufs.popleft()

    def _promote_retired_packs(self) -> list[int]:
        """Launch async D2H (or complete sync custom D2H) for retired packs."""
        completed: list[int] = []
        while self._pending_packs:
            buf_idx, batch_id, slot_ids, event = self._pending_packs[0]
            if not self._is_event_retired(event):
                break
            self._pending_packs.popleft()
            buf = self._store_stagings[buf_idx]
            if self._use_async_d2h(buf):
                future = self._launch_d2h_async(buf_idx, len(slot_ids))
                self._pending_d2h.append((buf_idx, batch_id, slot_ids, future))
            else:
                self._sync_d2h(buf_idx, len(slot_ids))
                self._complete_store_chunk(buf_idx, batch_id, slot_ids, completed)
        return completed

    def poll_store_batches(self) -> list[int]:
        """Reap retired loads, drain async D2H futures, and kick off D2H for
        retired packed store chunks. Returns fully completed batch IDs."""
        self._reap_load_bufs()
        completed: list[int] = []
        while self._pending_d2h:
            buf_idx, batch_id, slot_ids, future = self._pending_d2h.popleft()
            if future is not None:
                future.wait()
            self._complete_store_chunk(buf_idx, batch_id, slot_ids, completed)
        completed.extend(self._promote_retired_packs())
        return completed

    @staticmethod
    def _default_event_retired(event: Any) -> bool:
        from vllm_torchtpu.utils import event_is_retired

        return event_is_retired(event)

    @staticmethod
    def _default_record_event() -> Any:
        from vllm_torchtpu.utils import record_fence_event

        return record_fence_event()

    def store_batch(
        self,
        batch_id: int,
        pairs: Sequence[tuple[int, int]],
        *,
        synchronous: bool = False,
        urgent: bool = False,
    ) -> list[int]:
        """Pack ``(block_id, slot_idx)`` pairs into the store staging ring.

        Packs asynchronously across ``staging_buffers`` independent buffers
        behind fence events so D2H runs once retired without stalling the
        current forward. Only drains the oldest in-flight buffer if the entire
        ring is full.
        """
        self._reap_load_bufs()
        completed = self._promote_retired_packs()
        if not pairs:
            completed.append(batch_id)
            return completed
        self._require_host_pool()

        chunks = [
            list(pairs[start : start + self.staging_rows])
            for start in range(0, len(pairs), self.staging_rows)
        ]
        self._batch_remaining_chunks[batch_id] = len(chunks)
        for chunk in chunks:
            buf_idx = self._acquire_store_buf(completed)
            buf = self._store_stagings[buf_idx]
            blocks = [int(b) for b, _ in chunk]
            slots = [int(s) for _, s in chunk]
            rows = list(range(len(chunk)))
            buf.pack(blocks, rows)
            self._enqueue_writes([buf.tensor])
            if urgent and all(t is not buf.tensor for t in self._urgent_pack_tensors):
                self._urgent_pack_tensors.append(buf.tensor)
            if synchronous or buf.device.type == "cpu":
                self._sync_wait([buf.tensor])
                self._sync_d2h(buf_idx, len(slots))
                self._complete_store_chunk(buf_idx, batch_id, slots, completed)
            else:
                self._pending_packs.append(
                    (buf_idx, batch_id, slots, self._new_fence_event())
                )
        return completed

    def load_and_unpack(self, pairs: Sequence[tuple[int, int]]) -> None:
        """Restore ``(slot_idx, dst_block_id)`` pairs from host RAM into HBM."""
        if not pairs:
            return
        host_pool = self._require_host_pool()
        self._reap_load_bufs()
        for start in range(0, len(pairs), self.staging_rows):
            chunk = pairs[start : start + self.staging_rows]
            if not self._free_load_bufs:
                self._reap_load_bufs()
            if self._free_load_bufs:
                buf_idx = self._free_load_bufs.popleft()
            else:
                buf_idx, _ = self._busy_load_bufs.popleft()
                self._sync_wait(self._load_stagings[buf_idx].pools)
                while self._busy_load_bufs:
                    old_idx, _ = self._busy_load_bufs.popleft()
                    self._free_load_bufs.append(old_idx)
            buf = self._load_stagings[buf_idx]
            flat = self._cpu_load_scratches[buf_idx].view(
                self.staging_rows, self.row_bytes
            )
            slots = [int(s) for s, _ in chunk]
            blocks = [int(b) for _, b in chunk]
            num_rows = len(chunk)
            for row_idx, slot_idx in enumerate(slots):
                flat[row_idx].copy_(host_pool[slot_idx])
            self._sync_h2d(buf_idx, num_rows)
            buf.unpack(list(range(num_rows)), blocks)
            self._enqueue_writes(buf.pools)
            if buf.device.type == "cpu":
                self._free_load_bufs.append(buf_idx)
            else:
                self._busy_load_bufs.append((buf_idx, self._new_fence_event()))
