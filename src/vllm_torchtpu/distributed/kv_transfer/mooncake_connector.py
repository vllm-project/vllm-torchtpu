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
"""Direct P2P disaggregated Prefill/Decode KV connector using Mooncake TENT.

`TPUMooncakeConnector` transfers paged KV blocks directly between Prefill
(`kv_producer`) and Decode (`kv_consumer`) TPU HBM pools over Mooncake TENT's
`TransferEngine` (`P2PHANDSHAKE` mode, requiring no external `mooncake_master`).

TODO: Add support for mooncake master

Enable via:

    # Prefill engine
    --kv-transfer-config '{
        "kv_connector": "TPUMooncakeConnector",
        "kv_role": "kv_producer",
        "kv_connector_extra_config": {
            "protocol": "hp_tcp",
            "ctrl_port": 27600
        }
    }'

    # Decode engine
    --kv-transfer-config '{
        "kv_connector": "TPUMooncakeConnector",
        "kv_role": "kv_consumer",
        "kv_connector_extra_config": {
            "protocol": "hp_tcp"
        }
    }'

Transfer lifecycle:
1. Worker init (`register_kv_caches`): each rank deduplicates its TPU unified
   block pool (UBP) storages via `canonicalize_tpu_kv_pools`, exports them to
   `mooncake.tpu` using `tpu_sync.solutions.mooncake.torch.mooncake_provider`,
   initializes a TENT `TransferEngine`, and registers the shard synthetic `fake_addr`.
   Producer ranks also start a lightweight per-rank ZMQ ROUTER control thread.
2. Prefill finish (`request_finished`): holds source KV blocks (`delay_free=True`)
   and returns `kv_transfer_params` containing `uuid`, `remote_block_ids`,
   `remote_ctrl_endpoints`, and `remote_tp_size`.
3. Prefill write fence (`start_load_kv` / `get_transfer_results`): records a
   non-blocking TorchTPU stream event on the worker main thread for each new
   send entry and marks the entry readable only once that event retires.
4. Decode pull (`start_load_kv`): skips locally prefix-cached blocks, queries
   its matching Prefill rank's control endpoint (`ready`), coalesces consecutive
   `(remote_block_id, local_block_id)` pairs into contiguous transfers, executes
   `TransferEngine.batch_transfer_sync_read`, and sends `done` so Prefill frees
   its delayed HBM blocks.
"""

from __future__ import annotations

import json
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any
from uuid import uuid4

import torch
import zmq
from vllm.config import VllmConfig
from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorBase_V1,
    KVConnectorHandshakeMetadata,
    KVConnectorMetadata,
    KVConnectorRole,
    KVConnectorTransferResults,
    SupportsHMA,
)
from vllm.utils.math_utils import round_down
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.kv_cache_interface import KVCacheConfig, MambaSpec
from vllm.v1.metrics.cache_hit_source import CacheHitSource
from vllm.v1.request import RequestStatus

from vllm_torchtpu import envs as tpu_envs
from vllm_torchtpu.distributed import utils as dist_utils
from vllm_torchtpu.distributed.kv_transfer import mooncake_tpu_utils as mc_utils
from vllm_torchtpu.logger import init_logger

if TYPE_CHECKING:
    from vllm.v1.core.kv_cache_manager import KVCacheBlocks
    from vllm.v1.request import Request

logger = init_logger(__name__)

ReqId = str

_KV_PARAMS_ADMITTED = "_tpu_mooncake_kv_params_admitted"
_KV_PARAMS_REJECTED = "_tpu_mooncake_kv_params_rejected"
_KV_PARAMS_PROCESSED = "_tpu_mooncake_kv_params_processed"
_MIB = 1024 * 1024
_STATS_LOG_INTERVAL_S = 10.0
_STATS_LOG_EVERY_OPS = 16
# vLLM reserves block 0 as the null block and points every freed sliding-window
# page at it, so dead window prefixes must be trimmed and any block 0 remaining
# in the live window means the producer already recycled that page.
_NULL_BLOCK_ID = 0
_IP_LOCAL_PORT_RANGE_PATH = "/proc/sys/net/ipv4/ip_local_port_range"
_DEFAULT_EPHEMERAL_PORT_RANGE = (32768, 60999)


def _new_uuid() -> int:
    return uuid4().int >> 64


def _as_int(value: Any) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value


def _as_int_list(value: Any) -> list[int] | None:
    if not isinstance(value, list):
        return None
    out: list[int] = []
    for item in value:
        parsed = _as_int(item)
        if parsed is None:
            return None
        out.append(parsed)
    return out


def _as_str_list(value: Any) -> list[str] | None:
    if not isinstance(value, list) or not value:
        return None
    out: list[str] = []
    for item in value:
        if not isinstance(item, str) or not item.strip():
            return None
        out.append(item.strip())
    return out


def _as_group_block_ids(value: Any) -> dict[int, list[int]] | None:
    if not isinstance(value, dict) or not value:
        return None
    out: dict[int, list[int]] = {}
    for raw_gid, raw_bids in value.items():
        if isinstance(raw_gid, bool):
            return None
        try:
            gid = int(raw_gid)
        except (TypeError, ValueError):
            return None
        bids = _as_int_list(raw_bids)
        if bids is None:
            return None
        out[gid] = bids
    return out


@dataclass(frozen=True)
class _AttentionGroup:
    """One paged attention or state KV cache group transferred by P2P."""

    group_id: int
    block_size: int
    window_tokens: int | None = None
    prefix_cacheable: bool = True


def _get_ephemeral_port_range(
    path: str = _IP_LOCAL_PORT_RANGE_PATH,
) -> tuple[int, int]:
    """Read the host kernel's ephemeral port range (low, high) from procfs."""
    try:
        with open(path, encoding="utf-8") as f:
            low_str, high_str = f.read().split()[:2]
        low, high = int(low_str), int(high_str)
        if 0 < low <= high <= 65535:
            return low, high
    except (OSError, ValueError):
        pass
    return _DEFAULT_EPHEMERAL_PORT_RANGE


def _resolve_dp_coords(vllm_config: VllmConfig) -> tuple[int, int, int]:
    """Return `(dp_rank, dp_rank_local, dp_size)` for this engine replica.

    Uses `data_parallel_rank_local` when set (falling back to
    `data_parallel_rank % data_parallel_size_local` when `data_parallel_size_local`
    is positive) so per-host ZMQ control port offsets stay bounded per host on
    multi-host DP deployments and remain unique across all local DP ranks on a
    single host (e.g. `DP=8, TP=1`).
    """
    pc = getattr(vllm_config, "parallel_config", None)
    if pc is None:
        return 0, 0, 1
    dp_size = max(1, int(getattr(pc, "data_parallel_size", 1) or 1))
    dp_rank = max(0, int(getattr(pc, "data_parallel_rank", 0) or 0))
    raw_local_rank = getattr(pc, "data_parallel_rank_local", None)
    if raw_local_rank is not None:
        dp_rank_local = max(0, int(raw_local_rank))
    else:
        raw_local_size = int(getattr(pc, "data_parallel_size_local", 0) or 0)
        dp_rank_local = dp_rank % raw_local_size if raw_local_size > 0 else dp_rank
    return dp_rank, dp_rank_local, dp_size


def _compute_ctrl_port(
    ctrl_port_base: int,
    dp_rank_local: int,
    tp_size: int,
    tp_rank: int,
    *,
    warn_ephemeral: bool = False,
) -> int:
    """Compute a rank's ZMQ control port (`0` requests OS ephemeral bind in tests)."""
    if ctrl_port_base == 0:
        return 0
    port = ctrl_port_base + dp_rank_local * tp_size + tp_rank
    if port < 1 or port > 65535:
        raise ValueError(
            f"Computed ctrl_port {port} (base={ctrl_port_base}, "
            f"dp_rank_local={dp_rank_local}, tp_size={tp_size}, tp_rank={tp_rank}) "
            "is outside [1, 65535]"
        )
    if warn_ephemeral:
        ephemeral_low, ephemeral_high = _get_ephemeral_port_range()
        if ephemeral_low <= port <= ephemeral_high:
            logger.warning(
                "TPUMooncakeConnector: ctrl_port %d (base=%d + dp_rank_local=%d * "
                "tp_size=%d + tp_rank=%d) falls inside the host ephemeral port "
                "range %d..%d; choose ctrl_port outside ip_local_port_range to "
                "avoid port collisions.",
                port,
                ctrl_port_base,
                dp_rank_local,
                tp_size,
                tp_rank,
                ephemeral_low,
                ephemeral_high,
            )
    return port


def _group_block_size(group_spec: Any, default_block_size: int) -> int:
    block_size = getattr(group_spec, "block_size", None)
    if block_size is not None:
        return int(block_size)
    specs = getattr(group_spec, "kv_cache_specs", None)
    if specs:
        first_spec = next(iter(specs.values()))
        first_bs = getattr(first_spec, "block_size", None)
        if first_bs is not None:
            return int(first_bs)
    return int(default_block_size)


def _group_window_tokens(group_spec: Any) -> int | None:
    """Return a KV cache group's sliding window in tokens, or None for full
    attention. Unwraps `UniformTypeKVCacheSpecs` (used by DeepSeek-V4 and MLA)
    whose inner layer specs carry `sliding_window`."""
    specs = getattr(group_spec, "kv_cache_specs", None)
    if specs:
        group_spec = next(iter(specs.values()))
    window = getattr(group_spec, "sliding_window", None)
    return int(window) if window else None


def _group_prefix_cacheable(group_spec: Any) -> bool:
    """Whether a KV cache group participates in local prefix caching.

    `RunLocalStateSpec` groups (e.g. DeepSeek-V4 compressor state caches) return
    `False` so consumer prefix-hit slicing never skips freshly allocated live
    state pages.
    """
    val = getattr(group_spec, "prefix_cacheable", None)
    if val is not None:
        return bool(val)
    specs = getattr(group_spec, "kv_cache_specs", None)
    if specs:
        return all(bool(getattr(s, "prefix_cacheable", True)) for s in specs.values())
    return True


def _skipped_window_pages(
    *, num_tokens: int, page_tokens: int, window_tokens: int | None
) -> int:
    """Leading pages of a sliding-window block table that hold no live KV.

    Mirrors `SlidingWindowManager.get_num_skipped_tokens`.
    """
    if not window_tokens:
        return 0
    skipped_tokens = max(0, int(num_tokens) - int(window_tokens) + 1)
    return skipped_tokens // int(page_tokens)


def _trim_window_pages(
    block_ids: Sequence[int],
    *,
    num_tokens: int,
    page_tokens: int,
    window_tokens: int | None,
    group_label: str,
) -> list[int]:
    """Drop the dead null-block prefix left behind a sliding window."""
    ids = [int(block_id) for block_id in block_ids]
    skipped = min(
        _skipped_window_pages(
            num_tokens=num_tokens, page_tokens=page_tokens, window_tokens=window_tokens
        ),
        len(ids),
    )
    if not skipped:
        return ids
    dropped, kept = ids[:skipped], ids[skipped:]
    if any(block_id != _NULL_BLOCK_ID for block_id in dropped):
        raise ValueError(
            "TPUMooncakeConnector sliding-window trim dropped non-null block(s): "
            f"group={group_label}, dropped={dropped}, ids={ids}, skipped={skipped}, "
            f"num_tokens={num_tokens}, page_tokens={page_tokens}, "
            f"window={window_tokens}"
        )
    if len(set(kept)) != len(kept):
        raise ValueError(
            "TPUMooncakeConnector sliding-window block table repeats a page after "
            f"trimming: group={group_label}, kept={kept}, ids={ids}, "
            f"skipped={skipped}, num_tokens={num_tokens}, "
            f"page_tokens={page_tokens}, window={window_tokens}"
        )
    return kept


def _recycled_transfer_pages(
    block_ids: Sequence[int],
    *,
    num_tokens: int,
    page_tokens: int,
    window_tokens: int | None,
) -> int:
    """Count null-block entries remaining inside a windowed group's live range."""
    skipped = _skipped_window_pages(
        num_tokens=num_tokens, page_tokens=page_tokens, window_tokens=window_tokens
    )
    return sum(
        1 for block_id in tuple(block_ids)[skipped:] if int(block_id) == _NULL_BLOCK_ID
    )


def _select_committed_mamba_block(
    block_ids: Sequence[int],
    num_speculative_blocks: int,
) -> int:
    """Select the committed prompt-end Mamba state block at `-(K + 1)`."""
    required = num_speculative_blocks + 1
    if len(block_ids) < required:
        raise ValueError(
            "Mamba block table cannot hold committed and speculative blocks: "
            f"blocks={len(block_ids)}, required={required}"
        )
    return int(block_ids[-required])


@dataclass(frozen=True)
class MooncakeP2PConfig:
    """Resolved runtime configuration for `TPUMooncakeConnector`."""

    protocol: str
    metadata_server: str
    device_name: str
    host_ip: str
    ctrl_port_base: int
    ctrl_bind_host: str
    wait_pull_timeout_s: float
    ready_timeout_s: float
    tent_connections: int
    transfer_threads: int
    remote_hosts: tuple[str, ...]
    tent_extra_config: Mapping[str, Any] | None = None


def parse_mooncake_p2p_config(
    vllm_config: VllmConfig,
    extra_config: Mapping[str, Any],
) -> MooncakeP2PConfig:
    """Resolve `TPUMooncakeConnector` settings from `kv_connector_extra_config`
    and `vllm_torchtpu.envs`."""
    protocol = (
        str(extra_config.get("protocol") or tpu_envs.TPU_MOONCAKE_PROTOCOL)
        .strip()
        .lower()
    )
    metadata_server = str(extra_config.get("metadata_server") or "P2PHANDSHAKE").strip()
    device_name = str(
        extra_config.get("device_name") or tpu_envs.TPU_MOONCAKE_DEVICE_NAME
    ).strip()

    host_ip = mc_utils.resolve_local_host_ip(
        str(extra_config.get("local_hostname") or "")
    )

    ctrl_port_base = int(extra_config.get("ctrl_port", tpu_envs.TPU_MOONCAKE_CTRL_PORT))
    if ctrl_port_base < 1 or ctrl_port_base > 65535:
        raise ValueError(f"ctrl_port must be in [1, 65535], got {ctrl_port_base}")
    ctrl_bind_host = str(extra_config.get("ctrl_bind_host") or "*").strip()

    wait_pull_timeout_s = float(
        extra_config.get("wait_pull_timeout_s", dist_utils.get_p2p_wait_pull_timeout())
    )
    if wait_pull_timeout_s <= 0:
        raise ValueError(
            f"wait_pull_timeout_s must be positive, got {wait_pull_timeout_s}"
        )
    default_ready_timeout = min(30.0, wait_pull_timeout_s)
    ready_timeout_s = float(extra_config.get("ready_timeout_s", default_ready_timeout))
    if ready_timeout_s <= 0:
        raise ValueError(f"ready_timeout_s must be positive, got {ready_timeout_s}")

    tent_connections = int(
        extra_config.get("tent_connections", tpu_envs.TPU_MOONCAKE_TENT_CONNECTIONS)
    )
    transfer_threads = max(
        1,
        int(
            extra_config.get("transfer_threads", tpu_envs.TPU_MOONCAKE_TRANSFER_THREADS)
        ),
    )

    tp_size = (
        int(vllm_config.parallel_config.tensor_parallel_size)
        if vllm_config.parallel_config is not None
        else 1
    )
    raw_hosts = extra_config.get("remote_hosts")
    if raw_hosts is not None:
        if isinstance(raw_hosts, str):
            hosts = [h.strip() for h in raw_hosts.split(",") if h.strip()]
        elif isinstance(raw_hosts, Sequence):
            hosts = [str(h).strip() for h in raw_hosts if str(h).strip()]
        else:
            raise ValueError("remote_hosts must be a sequence or comma-separated str")
        if len(hosts) == 1:
            remote_hosts = tuple(hosts * tp_size)
        elif len(hosts) == tp_size:
            remote_hosts = tuple(hosts)
        else:
            raise ValueError(
                f"remote_hosts length ({len(hosts)}) must be 1 or tp_size ({tp_size})"
            )
    else:
        remote_hosts = tuple([host_ip] * tp_size)

    tent_extra = extra_config.get("tent_config")
    if tent_extra is not None and not isinstance(tent_extra, Mapping):
        raise ValueError("kv_connector_extra_config['tent_config'] must be a mapping")

    return MooncakeP2PConfig(
        protocol=protocol,
        metadata_server=metadata_server,
        device_name=device_name,
        host_ip=host_ip,
        ctrl_port_base=ctrl_port_base,
        ctrl_bind_host=ctrl_bind_host,
        wait_pull_timeout_s=wait_pull_timeout_s,
        ready_timeout_s=ready_timeout_s,
        tent_connections=tent_connections,
        transfer_threads=transfer_threads,
        remote_hosts=remote_hosts,
        tent_extra_config=tent_extra,
    )


@dataclass
class MooncakeHandshakeMetadata(KVConnectorHandshakeMetadata):
    """Per-rank worker handshake metadata exposed via `get_handshake_metadata`."""

    transfer_rank: int
    session_id: str
    ctrl_endpoint: str
    pool_addrs: list[int]
    pool_page_sizes: list[int]
    tp_size: int


@dataclass
class MooncakeP2PSendMeta:
    """Producer-side metadata for one finished prompt awaiting remote pull."""

    uuid: int
    local_block_ids: list[int]
    expiration_time: float


@dataclass
class MooncakeP2PLoadMeta:
    """Consumer-side metadata for one remote KV pull (or release-only notify)."""

    uuid: int
    local_block_ids: list[int] | None
    remote_block_ids: list[int] | None
    remote_ctrl_endpoints: list[str]
    group_transfers: list[tuple[int, list[int], list[int]]] | None = None
    release_only: bool = False
    report_completion: bool = True


@dataclass
class MooncakeP2PMetadata(KVConnectorMetadata):
    """Scheduler -> worker per-step metadata for `TPUMooncakeConnector`."""

    reqs_to_send: dict[ReqId, MooncakeP2PSendMeta] = field(default_factory=dict)
    reqs_to_load: dict[ReqId, MooncakeP2PLoadMeta] = field(default_factory=dict)


def _create_default_transfer_engine() -> Any:
    try:
        from mooncake.engine import TransferEngine
    except ImportError as exc:
        raise ImportError(
            "TPUMooncakeConnector requires `mooncake.engine.TransferEngine` "
            "(Mooncake built with `-DUSE_TENT=ON -DUSE_TPU=ON`)."
        ) from exc
    return TransferEngine()


def _resolve_tp_rank_and_size(vllm_config: VllmConfig) -> tuple[int, int]:
    tp_size = (
        int(vllm_config.parallel_config.tensor_parallel_size)
        if vllm_config.parallel_config is not None
        else 1
    )
    try:
        from vllm.distributed.parallel_state import (
            get_tensor_model_parallel_rank,
            get_tensor_model_parallel_world_size,
        )

        return (
            int(get_tensor_model_parallel_rank()),
            int(get_tensor_model_parallel_world_size()),
        )
    except Exception:
        return 0, tp_size


class TPUMooncakeConnectorScheduler:
    """Scheduler half of `TPUMooncakeConnector` (Prefill and Decode roles)."""

    def __init__(
        self,
        vllm_config: VllmConfig,
        config: MooncakeP2PConfig,
        kv_cache_config: KVCacheConfig | None = None,
    ):
        self.vllm_config = vllm_config
        assert vllm_config.kv_transfer_config is not None
        self.kv_transfer_config = vllm_config.kv_transfer_config
        self.config = config
        self.is_producer = bool(self.kv_transfer_config.is_kv_producer)
        self.block_size = int(vllm_config.cache_config.block_size)

        pc = vllm_config.parallel_config
        self.dp_rank, self.dp_rank_local, self.dp_size = _resolve_dp_coords(vllm_config)
        self.tp_size = int(pc.tensor_parallel_size) if pc is not None else 1
        self.dcp_size = (
            max(1, int(getattr(pc, "decode_context_parallel_size", 1) or 1))
            if pc is not None
            else 1
        )
        self.pcp_size = (
            max(1, int(getattr(pc, "prefill_context_parallel_size", 1) or 1))
            if pc is not None
            else 1
        )
        self.cp_size = self.pcp_size * self.dcp_size
        self.cp_interleave_size = (
            max(1, int(getattr(pc, "cp_kv_cache_interleave_size", 1) or 1))
            if pc is not None and self.cp_size > 1
            else 1
        )
        # Under CP (DCP/PCP), each scheduler block spans `block_size * cp_size`
        # global tokens while each worker holds `block_size` rank-local tokens.
        self.logical_block_size = self.block_size * self.cp_size

        self._attention_groups: list[_AttentionGroup] = []
        self._mamba_groups: list[tuple[int, int]] = []
        groups = (
            getattr(kv_cache_config, "kv_cache_groups", None)
            if kv_cache_config is not None
            else None
        )
        if groups:
            for gid, group in enumerate(groups):
                spec = group.kv_cache_spec
                if isinstance(spec, MambaSpec):
                    spec_blocks = int(getattr(spec, "num_speculative_blocks", 0))
                    self._mamba_groups.append((gid, spec_blocks))
                else:
                    self._attention_groups.append(
                        _AttentionGroup(
                            group_id=gid,
                            block_size=_group_block_size(spec, self.block_size)
                            * self.cp_size,
                            window_tokens=_group_window_tokens(spec),
                            prefix_cacheable=_group_prefix_cacheable(spec),
                        )
                    )
        if not self._attention_groups and not self._mamba_groups:
            self._attention_groups.append(_AttentionGroup(0, self.logical_block_size))

        self._has_sliding_window = any(
            g.window_tokens is not None for g in self._attention_groups
        )
        self._is_hybrid = bool(self._mamba_groups) or len(self._attention_groups) > 1
        self._uses_grouped_transfer = self._is_hybrid or self._has_sliding_window
        self._truncates_prompt = bool(self._mamba_groups) or self._has_sliding_window
        self._transfer_group_ids: tuple[int, ...] = tuple(
            sorted(
                [g.group_id for g in self._attention_groups]
                + [gid for gid, _ in self._mamba_groups]
            )
        )

        self.ctrl_endpoints: list[str] = []
        for r in range(self.tp_size):
            port = _compute_ctrl_port(
                config.ctrl_port_base, self.dp_rank_local, self.tp_size, r
            )
            self.ctrl_endpoints.append(f"tcp://{config.remote_hosts[r]}:{port}")

        self.reqs_to_send: dict[ReqId, MooncakeP2PSendMeta] = {}
        self.reqs_to_load: dict[ReqId, MooncakeP2PLoadMeta] = {}

    def _maybe_truncate_prompt_for_handoff(self, request: Request) -> None:
        """P-side: drop the final prompt token on hybrid/Mamba models so P
        computes `h(N-1)` and D advances over token `N` exactly once."""
        if request.num_prompt_tokens <= 1:
            return
        params = request.kv_transfer_params
        if params is not None and params.get("_p_side_truncated"):
            return
        if request.prompt_token_ids is None:
            return
        next_prompt_token_id = request.prompt_token_ids.pop()
        all_token_ids = getattr(request, "_all_token_ids", None)
        if isinstance(all_token_ids, list) and all_token_ids:
            all_token_ids.pop()
        request.num_prompt_tokens -= 1
        if request.kv_transfer_params is None:
            request.kv_transfer_params = {}
        request.kv_transfer_params["_p_side_truncated"] = True
        request.kv_transfer_params["_p_side_next_prompt_token_id"] = (
            next_prompt_token_id
        )

    def get_loaded_kv_cache_group_ids(self, request: Request) -> tuple[int, ...]:
        del request
        return self._transfer_group_ids

    def on_new_request(self, request: Request) -> None:
        if self.is_producer and self._truncates_prompt:
            self._maybe_truncate_prompt_for_handoff(request)
        self._admit_kv_transfer_params(request)

    def _reject_params(
        self, request: Request, params: dict[str, Any], reason: str
    ) -> None:
        logger.warning(
            "TPUMooncakeConnector: ignoring invalid kv_transfer_params for "
            "req_id=%s (%s); prefilling locally",
            request.request_id,
            reason,
        )
        params[_KV_PARAMS_REJECTED] = reason
        params[_KV_PARAMS_PROCESSED] = True

    def _validate_load_params(self, params: dict[str, Any]) -> str | None:
        uuid = _as_int(params.get("uuid"))
        if uuid is None:
            return f"uuid must be an int, got {params.get('uuid')!r}"
        remote_block_ids = _as_int_list(params.get("remote_block_ids"))
        if remote_block_ids is None:
            return "remote_block_ids must be a list[int]"
        endpoints = _as_str_list(params.get("remote_ctrl_endpoints"))
        if endpoints is None:
            return "remote_ctrl_endpoints must be a non-empty list[str]"
        remote_tp_size = _as_int(params.get("remote_tp_size"))
        if remote_tp_size is None or remote_tp_size <= 0:
            return f"remote_tp_size must be a positive int, got {remote_tp_size!r}"
        if remote_tp_size != self.tp_size:
            return (
                f"TP size mismatch: remote_tp_size={remote_tp_size}, "
                f"local_tp_size={self.tp_size}"
            )
        if len(endpoints) != self.tp_size:
            return (
                f"remote_ctrl_endpoints length ({len(endpoints)}) != "
                f"local_tp_size ({self.tp_size})"
            )

        raw_dcp = params.get("remote_dcp_size")
        raw_pcp = params.get("remote_pcp_size")
        remote_dcp = 1 if raw_dcp is None else _as_int(raw_dcp)
        remote_pcp = 1 if raw_pcp is None else _as_int(raw_pcp)
        if remote_dcp is None or remote_dcp <= 0:
            return f"remote_dcp_size must be a positive int, got {raw_dcp!r}"
        if remote_pcp is None or remote_pcp <= 0:
            return f"remote_pcp_size must be a positive int, got {raw_pcp!r}"
        if remote_dcp != self.dcp_size or remote_pcp != self.pcp_size:
            return (
                f"CP size mismatch: remote=(pcp={remote_pcp}, dcp={remote_dcp}), "
                f"local=(pcp={self.pcp_size}, dcp={self.dcp_size})"
            )
        if self.cp_size > 1:
            raw_il = params.get("remote_cp_interleave_size")
            remote_il = _as_int(raw_il)
            if remote_il != self.cp_interleave_size:
                return (
                    "CP interleave mismatch: "
                    f"remote_cp_interleave_size={raw_il!r}, "
                    f"local={self.cp_interleave_size}"
                )

        raw_num_tokens = params.get("num_tokens")
        if raw_num_tokens is not None:
            num_tokens = _as_int(raw_num_tokens)
            if num_tokens is None or num_tokens <= 0:
                return f"num_tokens must be a positive int, got {raw_num_tokens!r}"
            params["num_tokens"] = num_tokens

        raw_group_blocks = params.get("remote_group_block_ids")
        if raw_group_blocks is not None:
            group_blocks = _as_group_block_ids(raw_group_blocks)
            if group_blocks is None:
                return "remote_group_block_ids must map group IDs to list[int]"
            missing = [
                gid for gid in self._transfer_group_ids if gid not in group_blocks
            ]
            if missing:
                return (
                    f"remote_group_block_ids missing local KV cache group(s): {missing}"
                )
            for mamba_gid, _ in self._mamba_groups:
                if len(group_blocks[mamba_gid]) != 1:
                    return (
                        f"Mamba group {mamba_gid} must carry exactly 1 committed "
                        f"block ID, got {len(group_blocks[mamba_gid])}"
                    )
            params["remote_group_block_ids"] = group_blocks
        elif self._uses_grouped_transfer:
            return (
                "hybrid or sliding-window model requires remote_group_block_ids "
                "in kv_transfer_params"
            )
        elif "num_tokens" in params:
            expected_pages = (
                params["num_tokens"] + self.logical_block_size - 1
            ) // self.logical_block_size
            if len(remote_block_ids) != expected_pages:
                return (
                    "remote_block_ids length mismatch for num_tokens: "
                    f"got {len(remote_block_ids)}, expected {expected_pages} "
                    f"(num_tokens={params['num_tokens']}, "
                    f"logical_block_size={self.logical_block_size})"
                )

        if self._uses_grouped_transfer and "num_tokens" not in params:
            return (
                "hybrid or sliding-window model requires num_tokens "
                "in kv_transfer_params"
            )

        params["uuid"] = uuid
        params["remote_block_ids"] = remote_block_ids
        params["remote_ctrl_endpoints"] = endpoints
        params["remote_tp_size"] = remote_tp_size
        return None

    def _admit_kv_transfer_params(self, request: Request) -> bool:
        params = request.kv_transfer_params
        if self.is_producer or not params:
            return False
        if not isinstance(params, dict):
            logger.warning(
                "TPUMooncakeConnector: ignoring non-dict kv_transfer_params "
                "for req_id=%s",
                request.request_id,
            )
            request.kv_transfer_params = None
            return False
        if params.get(_KV_PARAMS_REJECTED):
            return False
        if params.get(_KV_PARAMS_ADMITTED):
            return True
        reason = self._validate_load_params(params)
        if reason is not None:
            self._reject_params(request, params, reason)
            return False
        params[_KV_PARAMS_ADMITTED] = True
        return True

    def get_num_new_matched_tokens(
        self, request: Request, num_computed_tokens: int
    ) -> tuple[int, bool]:
        if not self._admit_kv_transfer_params(request):
            return 0, False
        params = request.kv_transfer_params
        assert isinstance(params, dict)
        if params.get(_KV_PARAMS_PROCESSED):
            return 0, False
        align_block_size = (
            min(g.block_size for g in self._attention_groups)
            if self._uses_grouped_transfer and self._attention_groups
            else self.logical_block_size
        )
        assert num_computed_tokens % align_block_size == 0
        assert request.prompt_token_ids is not None

        if "num_tokens" in params:
            num_prompt_tokens = int(
                getattr(request, "num_prompt_tokens", len(request.prompt_token_ids))
            )
            transfer_tokens = int(params["num_tokens"])
            if transfer_tokens > num_prompt_tokens:
                self._reject_params(
                    request,
                    params,
                    f"num_tokens ({transfer_tokens}) exceeds prompt length "
                    f"({num_prompt_tokens})",
                )
                return 0, False
            count = max(transfer_tokens - num_computed_tokens, 0)
            return (count, True) if count > 0 else (0, False)

        remote_blocks = len(params["remote_block_ids"])
        rounded_prompt_tokens = min(
            round_down(len(request.prompt_token_ids), self.logical_block_size),
            remote_blocks * self.logical_block_size,
        )
        count = max(rounded_prompt_tokens - num_computed_tokens, 0)
        if count > 0:
            return count, True
        return 0, False

    def update_state_after_alloc(
        self, request: Request, blocks: KVCacheBlocks, num_external_tokens: int
    ) -> None:
        if not self._admit_kv_transfer_params(request):
            return
        params = request.kv_transfer_params
        assert isinstance(params, dict)
        if params.get(_KV_PARAMS_PROCESSED):
            return

        remote_endpoints: list[str] = params["remote_ctrl_endpoints"]
        if num_external_tokens > 0:
            if "remote_group_block_ids" in params:
                self._schedule_grouped_load(
                    request, blocks, params, num_external_tokens, remote_endpoints
                )
            elif "num_tokens" in params:
                self._schedule_single_group_load(
                    request, blocks, params, num_external_tokens, remote_endpoints
                )
            else:
                assert num_external_tokens % self.logical_block_size == 0
                local_all = list(blocks.get_block_ids()[0])
                remote_all: list[int] = list(params["remote_block_ids"])
                num_ext_blocks = num_external_tokens // self.logical_block_size
                # Skip any locally cached prefix blocks already resident on Decode.
                prefix_total = min(len(local_all), len(remote_all))
                start_block = max(0, prefix_total - num_ext_blocks)
                local_slice = local_all[start_block : start_block + num_ext_blocks]
                remote_slice = remote_all[start_block : start_block + num_ext_blocks]
                if (
                    len(local_slice) != num_ext_blocks
                    or len(remote_slice) != num_ext_blocks
                ):
                    raise ValueError(
                        "Block slice mismatch in TPUMooncakeConnector: "
                        f"num_ext_blocks={num_ext_blocks}, "
                        f"local={len(local_all)}, remote={len(remote_all)}"
                    )
                self.reqs_to_load[request.request_id] = MooncakeP2PLoadMeta(
                    uuid=params["uuid"],
                    local_block_ids=local_slice,
                    remote_block_ids=remote_slice,
                    remote_ctrl_endpoints=remote_endpoints,
                    release_only=False,
                    report_completion=True,
                )
        else:
            # Full local prefix hit: release producer blocks without transferring.
            self.reqs_to_load[request.request_id] = MooncakeP2PLoadMeta(
                uuid=params["uuid"],
                local_block_ids=None,
                remote_block_ids=None,
                remote_ctrl_endpoints=remote_endpoints,
                release_only=True,
                report_completion=False,
            )
        params[_KV_PARAMS_PROCESSED] = True

    def _schedule_single_group_load(
        self,
        request: Request,
        blocks: KVCacheBlocks,
        params: dict[str, Any],
        num_external_tokens: int,
        remote_endpoints: list[str],
    ) -> None:
        num_tokens = int(params["num_tokens"])
        if num_external_tokens > num_tokens:
            raise ValueError(
                "External token count exceeds published transfer extent: "
                f"external={num_external_tokens}, num_tokens={num_tokens}"
            )
        skip_tokens = num_tokens - num_external_tokens
        bs = self.logical_block_size
        expected_pages = (num_tokens + bs - 1) // bs
        prefix_pages = skip_tokens // bs
        suffix_pages = (num_external_tokens + bs - 1) // bs
        if skip_tokens % bs != 0 or prefix_pages + suffix_pages != expected_pages:
            raise ValueError(
                "Local prefix hit must align to logical block size: "
                f"skip_tokens={skip_tokens}, logical_block_size={bs}, "
                f"prefix_pages={prefix_pages}, suffix_pages={suffix_pages}, "
                f"expected_pages={expected_pages}"
            )
        local_all = list(blocks.get_block_ids()[0])
        remote_all: list[int] = list(params["remote_block_ids"])
        if len(remote_all) != expected_pages or len(local_all) < expected_pages:
            raise ValueError(
                "Block count mismatch in TPUMooncakeConnector: "
                f"expected_pages={expected_pages}, "
                f"local={len(local_all)}, remote={len(remote_all)}"
            )
        # Pull only the trailing (newly allocated) blocks; leading adopted
        # local prefix-cache blocks are shared and must never be overwritten.
        local_slice = local_all[prefix_pages:expected_pages]
        remote_slice = remote_all[prefix_pages:expected_pages]
        self.reqs_to_load[request.request_id] = MooncakeP2PLoadMeta(
            uuid=params["uuid"],
            local_block_ids=local_slice,
            remote_block_ids=remote_slice,
            remote_ctrl_endpoints=remote_endpoints,
            release_only=False,
            report_completion=True,
        )

    def _schedule_grouped_load(
        self,
        request: Request,
        blocks: KVCacheBlocks,
        params: dict[str, Any],
        num_external_tokens: int,
        remote_endpoints: list[str],
    ) -> None:
        num_tokens = int(params["num_tokens"])
        if num_external_tokens > num_tokens:
            raise ValueError(
                "External token count exceeds published hybrid transfer extent: "
                f"external={num_external_tokens}, num_tokens={num_tokens}"
            )
        skip_tokens = num_tokens - num_external_tokens
        grouped_block_ids = blocks.get_block_ids()
        remote_group_blocks: dict[int, list[int]] = params["remote_group_block_ids"]

        group_transfers: list[tuple[int, list[int], list[int]]] = []
        primary_local: list[int] = []
        primary_remote: list[int] = []

        for group in self._attention_groups:
            gid = group.group_id
            group_bs = group.block_size
            if gid >= len(grouped_block_ids):
                raise ValueError(
                    "Attention KV cache group missing from decode allocation: "
                    f"group={gid}, groups={len(grouped_block_ids)}"
                )
            expected_pages = (num_tokens + group_bs - 1) // group_bs
            skipped_pages = _skipped_window_pages(
                num_tokens=num_tokens,
                page_tokens=group_bs,
                window_tokens=group.window_tokens,
            )
            expected_kept = expected_pages - skipped_pages
            local_all = list(grouped_block_ids[gid])
            remote_kept = list(remote_group_blocks[gid])
            if len(remote_kept) != expected_kept or len(local_all) < expected_pages:
                raise ValueError(
                    "Hybrid attention block count mismatch in TPUMooncakeConnector: "
                    f"group={gid}, expected_pages={expected_pages}, "
                    f"expected_kept={expected_kept}, "
                    f"local={len(local_all)}, remote={len(remote_kept)}"
                )
            if group.window_tokens and any(b == _NULL_BLOCK_ID for b in remote_kept):
                raise ValueError(
                    "Producer published null block(s) inside live sliding window: "
                    f"group={gid}, remote={remote_kept}, num_tokens={num_tokens}, "
                    f"window={group.window_tokens}"
                )
            local_kept = _trim_window_pages(
                local_all[:expected_pages],
                num_tokens=num_tokens,
                page_tokens=group_bs,
                window_tokens=group.window_tokens,
                group_label=f"g{gid}",
            )
            if skip_tokens > 0 and group.prefix_cacheable:
                if skip_tokens % group_bs != 0:
                    raise ValueError(
                        "Local prefix hit must align to attention block size: "
                        f"skip_tokens={skip_tokens}, block_size={group_bs}"
                    )
                prefix_pages = skip_tokens // group_bs
                kept_skip = max(0, prefix_pages - skipped_pages)
                local_slice = local_kept[kept_skip:]
                remote_slice = remote_kept[kept_skip:]
            else:
                local_slice = local_kept
                remote_slice = remote_kept
            if local_slice:
                group_transfers.append((gid, local_slice, remote_slice))
            if not primary_local:
                primary_local = local_slice
                primary_remote = remote_slice

        for mamba_gid, num_spec_blocks in self._mamba_groups:
            if mamba_gid >= len(grouped_block_ids):
                raise ValueError(
                    "Mamba KV cache group missing from decode allocation: "
                    f"group={mamba_gid}, groups={len(grouped_block_ids)}"
                )
            local_mamba = _select_committed_mamba_block(
                grouped_block_ids[mamba_gid], num_spec_blocks
            )
            remote_mamba = list(remote_group_blocks[mamba_gid])
            group_transfers.append((mamba_gid, [local_mamba], remote_mamba))

        self.reqs_to_load[request.request_id] = MooncakeP2PLoadMeta(
            uuid=params["uuid"],
            local_block_ids=primary_local,
            remote_block_ids=primary_remote,
            remote_ctrl_endpoints=remote_endpoints,
            group_transfers=group_transfers,
            release_only=False,
            report_completion=True,
        )

    def build_connector_meta(
        self, scheduler_output: SchedulerOutput | None = None
    ) -> MooncakeP2PMetadata:
        del scheduler_output
        meta = MooncakeP2PMetadata()
        if self.is_producer:
            meta.reqs_to_send = self.reqs_to_send
            self.reqs_to_send = {}
        else:
            meta.reqs_to_load = self.reqs_to_load
            self.reqs_to_load = {}
        return meta

    def request_finished(
        self, request: Request, block_ids: list[int]
    ) -> tuple[bool, dict[str, Any] | None]:
        if not self.is_producer:
            return False, None
        if request.status not in (
            RequestStatus.FINISHED_LENGTH_CAPPED,
            RequestStatus.FINISHED_STOPPED,
        ):
            return False, None

        # Decode computes the final prompt token locally to produce its first
        # logits. Publish the full prefix up to `prompt_tokens - 1` (including
        # any partially filled tail block) so large DCP logical blocks (e.g.
        # 256 * 8 = 2048 tokens) never force Decode to re-prefill the tail.
        computed_tokens = int(request.num_computed_tokens)
        raw_prompt_tokens = getattr(request, "num_prompt_tokens", None)
        if raw_prompt_tokens is not None:
            prompt_tokens = int(raw_prompt_tokens)
        elif request.prompt_token_ids is not None:
            prompt_tokens = len(request.prompt_token_ids)
        else:
            prompt_tokens = computed_tokens
        finish_params = request.kv_transfer_params
        if isinstance(finish_params, dict) and bool(
            finish_params.get("_p_side_truncated")
        ):
            num_tokens = min(computed_tokens, prompt_tokens)
        else:
            num_tokens = min(computed_tokens, prompt_tokens - 1)
        if num_tokens <= 0:
            return False, {}

        expected_pages = (
            num_tokens + self.logical_block_size - 1
        ) // self.logical_block_size
        computed_block_ids = [int(b) for b in block_ids[:expected_pages]]
        if len(computed_block_ids) != expected_pages:
            logger.warning(
                "TPUMooncakeConnector: skipping transfer for req_id=%s "
                "(has %d blocks, expected %d for %d tokens)",
                request.request_id,
                len(computed_block_ids),
                expected_pages,
                num_tokens,
            )
            return False, {}

        uuid = _new_uuid()
        expiration_time = time.time() + self.config.wait_pull_timeout_s
        self.reqs_to_send[request.request_id] = MooncakeP2PSendMeta(
            uuid=uuid,
            local_block_ids=computed_block_ids,
            expiration_time=expiration_time,
        )
        kv_transfer_params: dict[str, Any] = {
            "uuid": uuid,
            "num_tokens": num_tokens,
            "remote_block_ids": computed_block_ids,
            "remote_ctrl_endpoints": list(self.ctrl_endpoints),
            "remote_tp_size": self.tp_size,
        }
        if self.cp_size > 1:
            kv_transfer_params["remote_dcp_size"] = self.dcp_size
            kv_transfer_params["remote_pcp_size"] = self.pcp_size
            kv_transfer_params["remote_cp_interleave_size"] = self.cp_interleave_size
        return True, kv_transfer_params

    def request_finished_all_groups(
        self, request: Request, block_ids: tuple[list[int], ...]
    ) -> tuple[bool, dict[str, Any] | None]:
        if len(block_ids) == 1 and not self._uses_grouped_transfer:
            return self.request_finished(request, block_ids[0])
        if not self.is_producer:
            return False, None
        if request.status not in (
            RequestStatus.FINISHED_LENGTH_CAPPED,
            RequestStatus.FINISHED_STOPPED,
        ):
            return False, None

        computed_tokens = int(request.num_computed_tokens)
        prompt_tokens = int(getattr(request, "num_prompt_tokens", computed_tokens))
        finish_params = request.kv_transfer_params
        if isinstance(finish_params, dict) and bool(
            finish_params.get("_p_side_truncated")
        ):
            num_tokens = min(computed_tokens, prompt_tokens)
        else:
            num_tokens = min(computed_tokens, prompt_tokens - 1)
        if num_tokens <= 0:
            return False, {}

        remote_group_block_ids: dict[str, list[int]] = {}
        primary_attn_blocks: list[int] = []
        all_send_blocks: list[int] = []

        for group in self._attention_groups:
            gid = group.group_id
            group_bs = group.block_size
            if gid >= len(block_ids):
                raise ValueError(
                    "Attention KV cache group absent from producer block tables: "
                    f"group={gid}, groups={len(block_ids)}"
                )
            expected_pages = (num_tokens + group_bs - 1) // group_bs
            raw_blocks = [int(b) for b in block_ids[gid][:expected_pages]]
            if len(raw_blocks) != expected_pages:
                logger.warning(
                    "TPUMooncakeConnector: skipping hybrid transfer for req_id=%s "
                    "(group %d has %d blocks, expected %d for %d tokens)",
                    request.request_id,
                    gid,
                    len(raw_blocks),
                    expected_pages,
                    num_tokens,
                )
                return False, {}
            if group.window_tokens:
                dead_pages = _recycled_transfer_pages(
                    raw_blocks,
                    num_tokens=num_tokens,
                    page_tokens=group_bs,
                    window_tokens=group.window_tokens,
                )
                if dead_pages:
                    logger.error(
                        "TPUMooncakeConnector: skipping transfer for req_id=%s: "
                        "producer ran to %d computed tokens and recycled %d "
                        "sliding-window page(s) still needed for the %d-token "
                        "handoff prefix in group %d (window=%d, page=%d); "
                        "decode will prefill locally.",
                        request.request_id,
                        computed_tokens,
                        dead_pages,
                        num_tokens,
                        gid,
                        group.window_tokens,
                        group_bs,
                    )
                    return False, {}
                group_blocks = _trim_window_pages(
                    raw_blocks,
                    num_tokens=num_tokens,
                    page_tokens=group_bs,
                    window_tokens=group.window_tokens,
                    group_label=f"g{gid}",
                )
            else:
                group_blocks = raw_blocks
            remote_group_block_ids[str(gid)] = group_blocks
            if not primary_attn_blocks:
                primary_attn_blocks = group_blocks
            all_send_blocks.extend(group_blocks)

        for mamba_gid, num_spec_blocks in self._mamba_groups:
            if mamba_gid >= len(block_ids):
                raise ValueError(
                    "Mamba KV cache group absent from producer block tables: "
                    f"group={mamba_gid}, groups={len(block_ids)}"
                )
            committed_block = _select_committed_mamba_block(
                block_ids[mamba_gid], num_spec_blocks
            )
            remote_group_block_ids[str(mamba_gid)] = [committed_block]
            all_send_blocks.append(committed_block)

        if not remote_group_block_ids or not all_send_blocks:
            return False, {}

        uuid = _new_uuid()
        expiration_time = time.time() + self.config.wait_pull_timeout_s
        self.reqs_to_send[request.request_id] = MooncakeP2PSendMeta(
            uuid=uuid,
            local_block_ids=list(dict.fromkeys(all_send_blocks)),
            expiration_time=expiration_time,
        )
        kv_transfer_params: dict[str, Any] = {
            "uuid": uuid,
            "num_tokens": num_tokens,
            "remote_block_ids": primary_attn_blocks,
            "remote_group_block_ids": remote_group_block_ids,
            "remote_ctrl_endpoints": list(self.ctrl_endpoints),
            "remote_tp_size": self.tp_size,
        }
        if self.cp_size > 1:
            kv_transfer_params["remote_dcp_size"] = self.dcp_size
            kv_transfer_params["remote_pcp_size"] = self.pcp_size
            kv_transfer_params["remote_cp_interleave_size"] = self.cp_interleave_size
        return True, kv_transfer_params


@dataclass
class _ProducerSendEntry:
    req_id: ReqId
    uuid: int
    expiration_time: float
    event: Any
    fenced: bool = False


class TPUMooncakeConnectorWorker:
    """Worker half of `TPUMooncakeConnector` owning the rank's TENT engine."""

    def __init__(
        self,
        vllm_config: VllmConfig,
        kv_cache_config: KVCacheConfig,
        config: MooncakeP2PConfig,
        *,
        tp_rank: int | None = None,
        tp_size: int | None = None,
        engine_factory: Callable[[], Any] | None = None,
        provider: Any = None,
        mc_tpu_module: Any = None,
    ):
        self.vllm_config = vllm_config
        self.kv_cache_config = kv_cache_config
        assert vllm_config.kv_transfer_config is not None
        self.is_producer = bool(vllm_config.kv_transfer_config.is_kv_producer)
        self.config = config

        # Optional test-injection hooks; production imports the real modules lazily.
        self._engine_factory = engine_factory
        self._provider = provider
        self._mc_tpu_module = mc_tpu_module

        resolved_rank, resolved_size = _resolve_tp_rank_and_size(vllm_config)
        self.tp_rank = resolved_rank if tp_rank is None else tp_rank
        self.tp_size = resolved_size if tp_size is None else tp_size
        self.dp_rank, self.dp_rank_local, self.dp_size = _resolve_dp_coords(vllm_config)

        self._pool_tensors: list[torch.Tensor] = []
        self._page_sizes: list[int] = []
        self._group_pool_indices: dict[int, list[int]] = {}
        self._shards: list[Any] = []
        self._shard_addrs: list[int] = []
        self._engine: Any = None
        self._registered_with_engine = False
        self.session_id: str = ""
        self.ctrl_endpoint: str = ""

        self._zmq_ctx = zmq.Context()
        self._ctrl_stop = threading.Event()
        self._ctrl_thread: threading.Thread | None = None
        self._lock = threading.Lock()

        # Request-state tracking
        self._sends: dict[int, _ProducerSendEntry] = {}
        self._done_sending: set[ReqId] = set()
        self._done_recving: set[ReqId] = set()
        self._failed_recving: set[ReqId] = set()

        # Decode pull thread pool
        pull_thread_prefix = (
            f"mc-p2p-dp{self.dp_rank}-r{self.tp_rank}"
            if self.dp_size > 1
            else f"mc-p2p-r{self.tp_rank}"
        )
        self._executor = ThreadPoolExecutor(
            max_workers=config.transfer_threads,
            thread_name_prefix=pull_thread_prefix,
        )

        # Stats & log throttling
        self._pulls_attempted = 0
        self._pulls_succeeded = 0
        self._pulls_failed = 0
        self._pull_blocks = 0
        self._pull_bytes = 0
        self._pull_spans = 0
        self._pull_time_s = 0.0
        self._release_only_count = 0
        self._sends_registered = 0
        self._sends_completed = 0
        self._sends_expired = 0
        self._last_stats_log = time.monotonic()
        self._closed = False

    def get_transfer_stats(self) -> dict[str, int | float]:
        """Return cumulative per-rank P2P transfer counters for auditing."""
        with self._lock:
            return {
                "rank": self.tp_rank,
                "dp_rank": self.dp_rank,
                "is_producer": int(self.is_producer),
                "pulls_attempted": self._pulls_attempted,
                "pulls_succeeded": self._pulls_succeeded,
                "pulls_failed": self._pulls_failed,
                "pull_blocks": self._pull_blocks,
                "pull_bytes": self._pull_bytes,
                "pull_spans": self._pull_spans,
                "pull_time_s": self._pull_time_s,
                "release_only_count": self._release_only_count,
                "sends_registered": self._sends_registered,
                "sends_completed": self._sends_completed,
                "sends_expired": self._sends_expired,
            }

    def _format_stats_line(self, stats: dict[str, int | float]) -> str:
        bw_gbs = (
            (stats["pull_bytes"] / (1024**3)) / stats["pull_time_s"]
            if stats["pull_time_s"] > 0
            else 0.0
        )
        avg_ms = (
            (stats["pull_time_s"] * 1000.0) / stats["pulls_succeeded"]
            if stats["pulls_succeeded"] > 0
            else 0.0
        )
        role = "producer" if stats["is_producer"] else "consumer"
        dp_suffix = f" dp={stats['dp_rank']}" if self.dp_size > 1 else ""
        return (
            f"[TPUMooncakeConnector] rank={stats['rank']} role={role} stats: "
            f"pulls_attempted={stats['pulls_attempted']} "
            f"pulls_ok={stats['pulls_succeeded']} "
            f"pulls_fail={stats['pulls_failed']} "
            f"release_only={stats['release_only_count']} "
            f"pull_blocks={stats['pull_blocks']} "
            f"pull_mib={stats['pull_bytes'] / _MIB:.2f} "
            f"pull_spans={stats['pull_spans']} "
            f"avg_pull_ms={avg_ms:.2f} "
            f"pull_bw_gbs={bw_gbs:.2f} "
            f"sends_reg={stats['sends_registered']} "
            f"sends_done={stats['sends_completed']} "
            f"sends_expired={stats['sends_expired']}{dp_suffix}"
        )

    def _maybe_log_stats(self, *, force: bool = False) -> None:
        now = time.monotonic()
        should_log = False
        with self._lock:
            total_ops = (
                self._pulls_attempted
                + self._release_only_count
                + self._sends_completed
                + self._sends_expired
            )
            if (
                force
                or (total_ops > 0 and total_ops % _STATS_LOG_EVERY_OPS == 0)
                or now - self._last_stats_log >= _STATS_LOG_INTERVAL_S
            ):
                self._last_stats_log = now
                should_log = True
        if should_log:
            logger.info("%s", self._format_stats_line(self.get_transfer_stats()))

    def register_kv_caches(
        self, kv_caches: Mapping[str, torch.Tensor | Sequence[torch.Tensor]]
    ) -> None:
        num_blocks = int(self.kv_cache_config.num_blocks)
        pools = mc_utils.canonicalize_tpu_kv_pools(kv_caches, num_blocks)
        self._pool_tensors = [p.export_tensor for p in pools]
        self._page_sizes = [p.page_size_bytes for p in pools]
        self._group_pool_indices = mc_utils.build_group_pool_indices(
            kv_caches, self.kv_cache_config, pools
        )

        mc_utils.configure_tent_tpu_env(
            protocol=self.config.protocol,
            connections=self.config.tent_connections,
            host_ip=self.config.host_ip,
            tpu_enable=True,
            extra_tent_config=self.config.tent_extra_config,
        )
        # Export TPU buffers BEFORE initializing TransferEngine.
        self._shards = mc_utils.acquire_tpu_kv_pools(
            self._pool_tensors,
            provider=self._provider,
            mc_tpu_module=self._mc_tpu_module,
        )
        self._shard_addrs = [int(s.fake_addr) for s in self._shards]

        try:
            factory = self._engine_factory or _create_default_transfer_engine
            engine = factory()
            init_proto = self.config.protocol
            rc = engine.initialize(
                self.config.host_ip,
                self.config.metadata_server,
                init_proto,
                self.config.device_name,
            )
            if rc != 0:
                raise RuntimeError(
                    "TPUMooncakeConnectorWorker failed to initialize "
                    f"TransferEngine on rank {self.tp_rank} (rc={rc})"
                )
            self._engine = engine
            rpc_port = int(engine.get_rpc_port())
            self.session_id = f"{self.config.host_ip}:{rpc_port}"

            mc_tpu = (
                self._mc_tpu_module
                if self._mc_tpu_module is not None
                else mc_utils._import_mooncake_tpu()
            )
            mc_tpu.register_with_engine(engine, [[s] for s in self._shards])
            self._registered_with_engine = True

            if self.is_producer:
                self._start_producer_control_server()
        except Exception:
            self.shutdown()
            raise

        logger.info(
            "TPUMooncakeConnectorWorker rank %d registered %d pool(s) "
            "(session_id=%s, ctrl_endpoint=%s)",
            self.tp_rank,
            len(self._shards),
            self.session_id,
            self.ctrl_endpoint or "none",
        )

    def _start_producer_control_server(self) -> None:
        bind_port = _compute_ctrl_port(
            self.config.ctrl_port_base,
            self.dp_rank_local,
            self.tp_size,
            self.tp_rank,
            warn_ephemeral=True,
        )
        sock = self._zmq_ctx.socket(zmq.ROUTER)
        sock.setsockopt(zmq.LINGER, 0)
        sock.bind(f"tcp://{self.config.ctrl_bind_host}:{bind_port}")
        bound_endpoint = sock.getsockopt_string(zmq.LAST_ENDPOINT)
        if self.config.ctrl_bind_host == "*":
            actual_port = int(bound_endpoint.rsplit(":", 1)[1])
            self.ctrl_endpoint = f"tcp://{self.config.host_ip}:{actual_port}"
        else:
            self.ctrl_endpoint = bound_endpoint

        ctrl_thread_name = (
            f"mc-p2p-ctrl-dp{self.dp_rank}-r{self.tp_rank}"
            if self.dp_size > 1
            else f"mc-p2p-ctrl-r{self.tp_rank}"
        )
        self._ctrl_thread = threading.Thread(
            target=self._control_loop,
            args=(sock,),
            name=ctrl_thread_name,
            daemon=True,
        )
        self._ctrl_thread.start()

    def _control_loop(self, sock: zmq.Socket) -> None:
        poller = zmq.Poller()
        poller.register(sock, zmq.POLLIN)
        # uuid -> list of (client_identity, deadline)
        waiters: dict[int, list[tuple[bytes, float]]] = {}
        try:
            while not self._ctrl_stop.is_set():
                events = dict(poller.poll(timeout=5))
                if sock in events:
                    self._handle_control_message(sock, waiters)
                if waiters:
                    self._flush_waiters(sock, waiters)
        finally:
            for uuid, pending in list(waiters.items()):
                for ident, _ in pending:
                    self._send_router_reply(sock, ident, {"status": "shutdown"})
                waiters.pop(uuid, None)
            sock.close(linger=0)

    def _send_router_reply(
        self, sock: zmq.Socket, ident: bytes, payload: dict[str, Any]
    ) -> None:
        try:
            sock.send_multipart([ident, b"", json.dumps(payload).encode("utf-8")])
        except zmq.ZMQError as exc:
            logger.debug("TPUMooncakeConnector control reply failed: %s", exc)

    def _ready_payload(self) -> dict[str, Any]:
        return {
            "status": "ok",
            "session_id": self.session_id,
            "pool_addrs": list(self._shard_addrs),
            "pool_page_sizes": list(self._page_sizes),
            "group_pool_indices": {
                str(gid): list(idxs) for gid, idxs in self._group_pool_indices.items()
            },
        }

    def _handle_control_message(
        self,
        sock: zmq.Socket,
        waiters: dict[int, list[tuple[bytes, float]]],
    ) -> None:
        frames = sock.recv_multipart()
        if len(frames) < 3:
            return
        ident, raw_payload = frames[0], frames[-1]
        try:
            msg = json.loads(raw_payload.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            self._send_router_reply(sock, ident, {"status": "bad_request"})
            return

        op = msg.get("op")
        uuid = _as_int(msg.get("uuid"))
        if uuid is None:
            self._send_router_reply(sock, ident, {"status": "bad_request"})
            return

        if op == "ready":
            with self._lock:
                entry = self._sends.get(uuid)
                is_ready = entry is not None and entry.fenced
            if is_ready:
                self._send_router_reply(sock, ident, self._ready_payload())
            else:
                deadline = time.monotonic() + self.config.ready_timeout_s
                waiters.setdefault(uuid, []).append((ident, deadline))
        elif op == "done":
            first_send = False
            with self._lock:
                entry = self._sends.pop(uuid, None)
                if entry is not None:
                    self._done_sending.add(entry.req_id)
                    first_send = self._sends_completed == 0
                    self._sends_completed += 1
            for waiter_ident, _ in waiters.pop(uuid, []):
                self._send_router_reply(sock, waiter_ident, {"status": "released"})
            self._send_router_reply(sock, ident, {"status": "ok"})
            if entry is not None:
                self._maybe_log_stats(force=first_send)
        else:
            self._send_router_reply(sock, ident, {"status": "unknown_op"})

    def _flush_waiters(
        self,
        sock: zmq.Socket,
        waiters: dict[int, list[tuple[bytes, float]]],
    ) -> None:
        now = time.monotonic()
        with self._lock:
            ready_uuids = [
                uuid
                for uuid in waiters
                if (entry := self._sends.get(uuid)) is not None and entry.fenced
            ]
        for uuid in ready_uuids:
            payload = self._ready_payload()
            for ident, _ in waiters.pop(uuid, []):
                self._send_router_reply(sock, ident, payload)

        for uuid in list(waiters.keys()):
            remaining: list[tuple[bytes, float]] = []
            for ident, deadline in waiters[uuid]:
                if now >= deadline:
                    self._send_router_reply(sock, ident, {"status": "timeout"})
                else:
                    remaining.append((ident, deadline))
            if remaining:
                waiters[uuid] = remaining
            else:
                del waiters[uuid]

    def _control_rpc(
        self, endpoint: str, payload: dict[str, Any], timeout_s: float
    ) -> dict[str, Any]:
        timeout_ms = max(100, int(timeout_s * 1000))
        sock = self._zmq_ctx.socket(zmq.REQ)
        sock.setsockopt(zmq.LINGER, 0)
        sock.setsockopt(zmq.RCVTIMEO, timeout_ms)
        sock.setsockopt(zmq.SNDTIMEO, timeout_ms)
        try:
            sock.connect(endpoint)
            sock.send(json.dumps(payload).encode("utf-8"))
            raw = sock.recv()
            return json.loads(raw.decode("utf-8"))
        finally:
            sock.close(linger=0)

    def get_handshake_metadata(self) -> MooncakeHandshakeMetadata | None:
        if not self.session_id:
            return None
        return MooncakeHandshakeMetadata(
            transfer_rank=self.tp_rank,
            session_id=self.session_id,
            ctrl_endpoint=self.ctrl_endpoint,
            pool_addrs=list(self._shard_addrs),
            pool_page_sizes=list(self._page_sizes),
            tp_size=self.tp_size,
        )

    def _poll_producer_fences_and_expirations(self) -> None:
        """Advance TPU fence events on the worker main thread and expire
        abandoned sends past their TTL."""
        now_wall = time.time()
        with self._lock:
            entries = list(self._sends.values())

        retired_uuids: list[int] = []
        expired_uuids: list[int] = []
        for entry in entries:
            if not entry.fenced and mc_utils.event_is_retired(entry.event):
                retired_uuids.append(entry.uuid)
            if now_wall >= entry.expiration_time:
                expired_uuids.append(entry.uuid)

        if not retired_uuids and not expired_uuids:
            return
        with self._lock:
            for uuid in retired_uuids:
                entry = self._sends.get(uuid)
                if entry is not None:
                    entry.fenced = True
            for uuid in expired_uuids:
                entry = self._sends.pop(uuid, None)
                if entry is not None:
                    logger.warning(
                        "TPUMooncakeConnectorWorker rank %d expired send for "
                        "req_id=%s (uuid=%d)",
                        self.tp_rank,
                        entry.req_id,
                        uuid,
                    )
                    self._done_sending.add(entry.req_id)
                    self._sends_expired += 1

    def _run_pull(
        self, req_id: ReqId, meta: MooncakeP2PLoadMeta, report_completion: bool
    ) -> None:
        endpoint = meta.remote_ctrl_endpoints[self.tp_rank]
        if meta.release_only:
            try:
                self._control_rpc(
                    endpoint,
                    {"op": "done", "uuid": meta.uuid},
                    timeout_s=min(5.0, self.config.ready_timeout_s),
                )
            except Exception as exc:
                logger.warning(
                    "TPUMooncakeConnectorWorker rank %d release-only notify "
                    "failed for req_id=%s: %s",
                    self.tp_rank,
                    req_id,
                    exc,
                )
            with self._lock:
                self._release_only_count += 1
                if report_completion and meta.report_completion:
                    self._done_recving.add(req_id)
            self._maybe_log_stats()
            return

        t0 = time.monotonic()
        success = False
        ready_ok = False
        pulled_blocks = 0
        pulled_bytes = 0
        pulled_spans = 0
        try:
            resp = self._control_rpc(
                endpoint,
                {"op": "ready", "uuid": meta.uuid},
                timeout_s=self.config.ready_timeout_s + 5.0,
            )
            if resp.get("status") != "ok":
                raise RuntimeError(
                    f"Producer {endpoint} rejected ready for uuid={meta.uuid}: {resp}"
                )
            ready_ok = True
            remote_session_id = str(resp["session_id"])
            remote_addrs = [int(a) for a in resp["pool_addrs"]]
            remote_page_sizes = [int(s) for s in resp["pool_page_sizes"]]
            if remote_page_sizes != self._page_sizes:
                raise ValueError(
                    "Pool page size mismatch between producer and consumer: "
                    f"remote={remote_page_sizes}, local={self._page_sizes}"
                )
            raw_remote_groups = resp.get("group_pool_indices")
            if raw_remote_groups is not None and self._group_pool_indices:
                remote_groups = _as_group_block_ids(raw_remote_groups)
                if (
                    remote_groups is not None
                    and remote_groups != self._group_pool_indices
                ):
                    raise ValueError(
                        "KV group pool layout mismatch between producer and consumer: "
                        f"remote={remote_groups}, local={self._group_pool_indices}"
                    )

            if meta.group_transfers is not None:
                local_ptrs = []
                remote_ptrs = []
                lengths = []
                pulled_blocks = 0
                all_pool_idxs = list(range(len(self._shard_addrs)))
                for group_id, local_bids, remote_bids in meta.group_transfers:
                    if not local_bids:
                        continue
                    pool_idxs = self._group_pool_indices.get(group_id, all_pool_idxs)
                    g_local_addrs = [self._shard_addrs[i] for i in pool_idxs]
                    g_remote_addrs = [remote_addrs[i] for i in pool_idxs]
                    g_page_sizes = [self._page_sizes[i] for i in pool_idxs]
                    lp, rp, ln = mc_utils.build_p2p_transfer_plan(
                        g_local_addrs,
                        g_remote_addrs,
                        g_page_sizes,
                        local_bids,
                        remote_bids,
                    )
                    local_ptrs.extend(lp)
                    remote_ptrs.extend(rp)
                    lengths.extend(ln)
                    pulled_blocks += len(local_bids)
            else:
                assert meta.local_block_ids is not None
                assert meta.remote_block_ids is not None
                local_ptrs, remote_ptrs, lengths = mc_utils.build_p2p_transfer_plan(
                    self._shard_addrs,
                    remote_addrs,
                    self._page_sizes,
                    meta.local_block_ids,
                    meta.remote_block_ids,
                )
                pulled_blocks = len(meta.local_block_ids)
            pulled_spans = len(local_ptrs)
            pulled_bytes = sum(lengths)
            if local_ptrs:
                rc = self._engine.batch_transfer_sync_read(
                    remote_session_id,
                    local_ptrs,
                    remote_ptrs,
                    lengths,
                )
                if rc != 0:
                    raise RuntimeError(
                        f"TransferEngine.batch_transfer_sync_read failed (rc={rc}, "
                        f"remote={remote_session_id}, spans={len(local_ptrs)})"
                    )
            success = True
        except Exception as exc:
            logger.warning(
                "TPUMooncakeConnectorWorker rank %d pull failed for req_id=%s "
                "(uuid=%d): %s",
                self.tp_rank,
                req_id,
                meta.uuid,
                exc,
            )
        finally:
            elapsed = time.monotonic() - t0
            if ready_ok:
                try:
                    self._control_rpc(
                        endpoint,
                        {"op": "done", "uuid": meta.uuid},
                        timeout_s=min(5.0, self.config.ready_timeout_s),
                    )
                except Exception as exc:
                    logger.warning(
                        "TPUMooncakeConnectorWorker rank %d done notify failed "
                        "for req_id=%s (uuid=%d): %s",
                        self.tp_rank,
                        req_id,
                        meta.uuid,
                        exc,
                    )
            first_pull = False
            with self._lock:
                self._pulls_attempted += 1
                if success:
                    first_pull = self._pulls_succeeded == 0
                    self._pulls_succeeded += 1
                    self._pull_blocks += pulled_blocks
                    self._pull_bytes += pulled_bytes
                    self._pull_spans += pulled_spans
                    self._pull_time_s += elapsed
                else:
                    self._pulls_failed += 1
                if report_completion and meta.report_completion:
                    self._done_recving.add(req_id)
                    if not success:
                        self._failed_recving.add(req_id)
            self._maybe_log_stats(force=first_pull)

    def process_send_load(
        self,
        metadata: MooncakeP2PMetadata,
        *,
        wait_for_completion: bool = False,
        report_completion: bool = True,
    ) -> None:
        if metadata.reqs_to_send:
            assert self._pool_tensors, (
                "register_kv_caches must be called before sending KV blocks"
            )
            mc_utils.enqueue_pool_writes(self._pool_tensors)
            event = mc_utils.record_fence_event()
            already_retired = mc_utils.event_is_retired(event)
            with self._lock:
                for req_id, send_meta in metadata.reqs_to_send.items():
                    self._sends[send_meta.uuid] = _ProducerSendEntry(
                        req_id=req_id,
                        uuid=send_meta.uuid,
                        expiration_time=send_meta.expiration_time,
                        event=event,
                        fenced=already_retired,
                    )
                    self._sends_registered += 1

        futures: list[Future[None]] = []
        for req_id, load_meta in metadata.reqs_to_load.items():
            futures.append(
                self._executor.submit(
                    self._run_pull, req_id, load_meta, report_completion
                )
            )
        if wait_for_completion:
            for fut in futures:
                fut.result()

    def get_transfer_results(
        self, finished_req_ids: set[str]
    ) -> KVConnectorTransferResults:
        del finished_req_ids
        if self.is_producer:
            self._poll_producer_fences_and_expirations()
        with self._lock:
            done_sending = set(self._done_sending)
            done_recving = set(self._done_recving)
            failed_recving = set(self._failed_recving)
            self._done_sending.clear()
            self._done_recving.clear()
            self._failed_recving.clear()
        return KVConnectorTransferResults(
            finished_sending=done_sending,
            finished_recving=done_recving,
            failed_recving=failed_recving,
        )

    def shutdown(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._ctrl_stop.set()
        if self._ctrl_thread is not None:
            self._ctrl_thread.join(timeout=2.0)
            self._ctrl_thread = None
        self._executor.shutdown(wait=True)
        logger.info("%s (shutdown)", self._format_stats_line(self.get_transfer_stats()))

        if self._engine is not None and self._registered_with_engine:
            try:
                batch_unreg = getattr(self._engine, "batch_unregister_memory", None)
                if callable(batch_unreg):
                    batch_unreg(list(self._shard_addrs))
                else:
                    for addr in self._shard_addrs:
                        self._engine.unregister_memory(addr)
            except Exception as exc:
                logger.warning("Failed to unregister Mooncake engine memory: %s", exc)
            self._registered_with_engine = False

        if self._shards:
            try:
                mc_utils.release_tpu_kv_pools(
                    self._shards, mc_tpu_module=self._mc_tpu_module
                )
            except Exception as exc:
                logger.warning("Failed to unregister Mooncake TPU shards: %s", exc)
            self._shards = []
            self._shard_addrs = []

        self._zmq_ctx.term()


class TPUMooncakeConnector(KVConnectorBase_V1, SupportsHMA):
    """Direct P2P disaggregated Prefill/Decode connector backed by Mooncake TENT."""

    _cache_hit_source = CacheHitSource.P2P

    @classmethod
    def get_required_kvcache_layout(cls, vllm_config: VllmConfig) -> str | None:
        del vllm_config
        return None

    @property
    def prefer_cross_layer_blocks(self) -> bool:
        return bool(tpu_envs.VLLM_TPU_BLOCK_MAJOR_KV)

    def __init__(
        self,
        vllm_config: VllmConfig,
        role: KVConnectorRole,
        kv_cache_config: KVCacheConfig,
    ):
        super().__init__(vllm_config, role, kv_cache_config)
        assert vllm_config.kv_transfer_config is not None
        extra_config = vllm_config.kv_transfer_config.kv_connector_extra_config or {}
        self.mc_config = parse_mooncake_p2p_config(vllm_config, extra_config)

        self.connector_scheduler: TPUMooncakeConnectorScheduler | None = None
        self.connector_worker: TPUMooncakeConnectorWorker | None = None
        if role == KVConnectorRole.SCHEDULER:
            self.connector_scheduler = TPUMooncakeConnectorScheduler(
                vllm_config, self.mc_config, kv_cache_config=kv_cache_config
            )
        elif role == KVConnectorRole.WORKER:
            self.connector_worker = TPUMooncakeConnectorWorker(
                vllm_config, kv_cache_config, self.mc_config
            )

    # -- Scheduler-side hooks ----------------------------------------------
    def get_loaded_kv_cache_group_ids(self, request: Request) -> tuple[int, ...]:
        assert self.connector_scheduler is not None
        return self.connector_scheduler.get_loaded_kv_cache_group_ids(request)

    def on_new_request(self, request: Request) -> None:
        assert self.connector_scheduler is not None
        self.connector_scheduler.on_new_request(request)

    def get_num_new_matched_tokens(
        self, request: Request, num_computed_tokens: int
    ) -> tuple[int, bool]:
        assert self.connector_scheduler is not None
        return self.connector_scheduler.get_num_new_matched_tokens(
            request, num_computed_tokens
        )

    def update_state_after_alloc(
        self, request: Request, blocks: KVCacheBlocks, num_external_tokens: int
    ) -> None:
        assert self.connector_scheduler is not None
        self.connector_scheduler.update_state_after_alloc(
            request, blocks, num_external_tokens
        )

    def build_connector_meta(
        self, scheduler_output: SchedulerOutput
    ) -> MooncakeP2PMetadata:
        assert self.connector_scheduler is not None
        return self.connector_scheduler.build_connector_meta(scheduler_output)

    def has_pending_push_work(self) -> bool:
        return bool(
            self.connector_scheduler is not None
            and self.connector_scheduler.reqs_to_send
        )

    def request_finished(
        self, request: Request, block_ids: list[int]
    ) -> tuple[bool, dict[str, Any] | None]:
        assert self.connector_scheduler is not None
        return self.connector_scheduler.request_finished(request, block_ids)

    def request_finished_all_groups(
        self, request: Request, block_ids: tuple[list[int], ...]
    ) -> tuple[bool, dict[str, Any] | None]:
        assert self.connector_scheduler is not None
        return self.connector_scheduler.request_finished_all_groups(request, block_ids)

    # -- Worker-side hooks -------------------------------------------------
    def register_kv_caches(
        self, kv_caches: Mapping[str, torch.Tensor | Sequence[torch.Tensor]]
    ) -> None:
        assert self.connector_worker is not None
        self.connector_worker.register_kv_caches(kv_caches)

    def get_handshake_metadata(self) -> KVConnectorHandshakeMetadata | None:
        if self.connector_worker is None:
            return None
        return self.connector_worker.get_handshake_metadata()

    def start_load_kv(
        self,
        forward_context: Any,
        wait_for_completion: bool = False,
        report_completion: bool = True,
        **kwargs: Any,
    ) -> None:
        del forward_context, kwargs
        assert self.connector_worker is not None
        meta = self._get_connector_metadata()
        assert isinstance(meta, MooncakeP2PMetadata)
        self.connector_worker.process_send_load(
            meta,
            wait_for_completion=wait_for_completion,
            report_completion=report_completion,
        )

    def wait_for_layer_load(self, layer_name: str) -> None:
        del layer_name

    def save_kv_layer(
        self,
        layer_name: str,
        kv_layer: torch.Tensor,
        attn_metadata: Any,
        **kwargs: Any,
    ) -> None:
        del layer_name, kv_layer, attn_metadata, kwargs

    def wait_for_save(self) -> None:
        pass

    def get_transfer_results(
        self, finished_req_ids: set[str]
    ) -> KVConnectorTransferResults:
        assert self.connector_worker is not None
        return self.connector_worker.get_transfer_results(finished_req_ids)

    def get_finished(self, finished_req_ids: set[str]) -> tuple[set[str], set[str]]:
        results = self.get_transfer_results(finished_req_ids)
        if results.failed_recving:
            raise RuntimeError(
                "TPUMooncakeConnector.get_finished() cannot report failed loads "
                f"for requests {sorted(results.failed_recving)}; call "
                "get_transfer_results() instead"
            )
        return results.finished_sending, results.finished_recving

    def shutdown(self) -> None:
        if self.connector_worker is not None:
            self.connector_worker.shutdown()
