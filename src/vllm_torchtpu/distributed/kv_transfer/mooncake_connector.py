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
"""Direct P2P disaggregated Prefill/Decode KV connector using Mooncake TENT."""

from __future__ import annotations

import json
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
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
_KV_ADMITTED = "_tpu_mooncake_kv_params_admitted"
_KV_REJECTED = "_tpu_mooncake_kv_params_rejected"
_KV_PROCESSED = "_tpu_mooncake_kv_params_processed"
_DEFAULT_CTRL_PORT = 27600
_MIB = 1024 * 1024
_GIB = 1024 * 1024 * 1024
_STATS_LOG_INTERVAL_S = 10.0
_STATS_LOG_EVERY_OPS = 16
_NULL_BLOCK_ID = 0


def _new_uuid() -> int:
    return uuid4().int >> 64


def _as_int(val: Any) -> int | None:
    return val if isinstance(val, int) and not isinstance(val, bool) else None


def _as_int_list(val: Any) -> list[int] | None:
    return (
        list(val)
        if isinstance(val, list) and all(_as_int(x) is not None for x in val)
        else None
    )


def _as_group_block_ids(val: Any) -> dict[int, list[int]] | None:
    if not isinstance(val, dict) or not val:
        return None
    out: dict[int, list[int]] = {}
    for raw_gid, raw_bids in val.items():
        if isinstance(raw_gid, bool):
            return None
        try:
            gid = int(raw_gid)
        except (TypeError, ValueError):
            return None
        if (bids := _as_int_list(raw_bids)) is None:
            return None
        out[gid] = bids
    return out


def _compute_ctrl_port(
    base: int, dp_rank_local: int, tp_size: int, tp_rank: int
) -> int:
    if base == 0:
        return 0
    port = base + dp_rank_local * tp_size + tp_rank
    if not (1 <= port <= 65535):
        raise ValueError(
            f"Computed ctrl_port {port} (base={base}, dp_local={dp_rank_local}, "
            f"tp={tp_rank}/{tp_size}) is outside [1, 65535]"
        )
    return port


@dataclass(frozen=True)
class _AttentionGroup:
    group_id: int
    block_size: int
    window_tokens: int | None = None
    prefix_cacheable: bool = True


def _skipped_window_pages(
    *, num_tokens: int, page_tokens: int, window_tokens: int | None
) -> int:
    if not window_tokens:
        return 0
    return max(0, int(num_tokens) - int(window_tokens) + 1) // int(page_tokens)


def _trim_window_pages(
    block_ids: Sequence[int],
    *,
    num_tokens: int,
    page_tokens: int,
    window_tokens: int | None,
    group_label: str,
) -> list[int]:
    ids = [int(b) for b in block_ids]
    skipped = min(
        _skipped_window_pages(
            num_tokens=num_tokens, page_tokens=page_tokens, window_tokens=window_tokens
        ),
        len(ids),
    )
    if not skipped:
        return ids
    dropped, kept = ids[:skipped], ids[skipped:]
    if any(b != _NULL_BLOCK_ID for b in dropped):
        raise ValueError(
            f"Sliding-window trim dropped non-null block(s): group={group_label}, "
            f"dropped={dropped}, num_tokens={num_tokens}, window={window_tokens}"
        )
    if len(set(kept)) != len(kept):
        raise ValueError(
            f"Sliding-window block table repeats a page: "
            f"group={group_label}, kept={kept}"
        )
    return kept


def _select_committed_mamba_block(
    block_ids: Sequence[int], num_spec_blocks: int
) -> int:
    required = num_spec_blocks + 1
    if len(block_ids) < required:
        raise ValueError(
            f"Mamba block table too short: blocks={len(block_ids)}, required={required}"
        )
    return int(block_ids[-required])


def _request_prompt_tokens(request: Request, fallback: int) -> int:
    if (raw := getattr(request, "num_prompt_tokens", None)) is not None:
        return int(raw)
    return (
        len(request.prompt_token_ids)
        if request.prompt_token_ids is not None
        else fallback
    )


@dataclass(frozen=True, kw_only=True)
class MooncakeP2PConfig(mc_utils.CommonTentConfig):
    metadata_server: str
    ctrl_port_base: int
    ctrl_bind_host: str
    wait_pull_timeout_s: float
    ready_timeout_s: float
    remote_hosts: tuple[str, ...]


def parse_mooncake_p2p_config(
    vllm_config: VllmConfig, extra_config: Mapping[str, Any]
) -> MooncakeP2PConfig:
    common = mc_utils.parse_common_tent_config(extra_config)
    ctrl_port_base = int(extra_config.get("ctrl_port", _DEFAULT_CTRL_PORT))
    if not (1 <= ctrl_port_base <= 65535):
        raise ValueError(f"ctrl_port must be in [1, 65535], got {ctrl_port_base}")
    wait_s = float(
        extra_config.get("wait_pull_timeout_s", dist_utils.get_p2p_wait_pull_timeout())
    )
    ready_s = float(extra_config.get("ready_timeout_s", min(30.0, wait_s)))
    if wait_s <= 0 or ready_s <= 0:
        raise ValueError(
            f"Timeouts must be positive: wait_pull_timeout_s={wait_s}, "
            f"ready_timeout_s={ready_s}"
        )
    pc = vllm_config.parallel_config
    tp_size = int(pc.tensor_parallel_size) if pc is not None else 1
    raw_hosts = extra_config.get("remote_hosts")
    if raw_hosts is None:
        remote_hosts = tuple([common.host_ip] * tp_size)
    else:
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

    return MooncakeP2PConfig(
        **asdict(common),
        metadata_server=str(
            extra_config.get("metadata_server") or "P2PHANDSHAKE"
        ).strip(),
        ctrl_port_base=ctrl_port_base,
        ctrl_bind_host=str(extra_config.get("ctrl_bind_host") or "*").strip(),
        wait_pull_timeout_s=wait_s,
        ready_timeout_s=ready_s,
        remote_hosts=remote_hosts,
    )


@dataclass
class MooncakeHandshakeMetadata(KVConnectorHandshakeMetadata):
    transfer_rank: int
    session_id: str
    ctrl_endpoint: str
    pool_addrs: list[int]
    pool_page_sizes: list[int]
    tp_size: int


@dataclass
class MooncakeP2PSendMeta:
    uuid: int
    local_block_ids: list[int]
    expiration_time: float


@dataclass
class MooncakeP2PLoadMeta:
    uuid: int
    local_block_ids: list[int] | None
    remote_block_ids: list[int] | None
    remote_ctrl_endpoints: list[str]
    group_transfers: list[tuple[int, list[int], list[int]]] | None = None
    release_only: bool = False
    report_completion: bool = True


@dataclass
class MooncakeP2PMetadata(KVConnectorMetadata):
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
    from vllm.distributed import parallel_state

    if parallel_state.model_parallel_is_initialized():
        return (
            int(parallel_state.get_tensor_model_parallel_rank()),
            int(parallel_state.get_tensor_model_parallel_world_size()),
        )
    pc = vllm_config.parallel_config
    return 0, (int(pc.tensor_parallel_size) if pc is not None else 1)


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

        topo = mc_utils.resolve_dp_topology(vllm_config)
        self.dp_rank, self.dp_rank_local, self.dp_size = (
            topo.dp_rank,
            topo.dp_rank_local,
            topo.dp_size,
        )
        pc = vllm_config.parallel_config
        self.tp_size = int(pc.tensor_parallel_size) if pc is not None else 1
        self.dcp_size = (
            max(1, int(pc.decode_context_parallel_size or 1)) if pc is not None else 1
        )
        self.pcp_size = (
            max(1, int(pc.prefill_context_parallel_size or 1)) if pc is not None else 1
        )
        self.cp_size = self.pcp_size * self.dcp_size
        self.cp_interleave_size = (
            max(1, int(pc.cp_kv_cache_interleave_size or 1))
            if pc is not None and self.cp_size > 1
            else 1
        )
        self.logical_block_size = self.block_size * self.cp_size

        self._attention_groups: list[_AttentionGroup] = []
        self._mamba_groups: list[tuple[int, int]] = []
        if kv_cache_config is not None and kv_cache_config.kv_cache_groups:
            for gid, group in enumerate(kv_cache_config.kv_cache_groups):
                spec = group.kv_cache_spec
                if isinstance(spec, MambaSpec):
                    self._mamba_groups.append((gid, int(spec.num_speculative_blocks)))
                else:
                    leaf = mc_utils.unwrap_representative_spec(spec)
                    raw_bs = getattr(spec, "block_size", None) or getattr(
                        leaf, "block_size", self.block_size
                    )
                    raw_win = getattr(leaf, "sliding_window", None)
                    self._attention_groups.append(
                        _AttentionGroup(
                            group_id=gid,
                            block_size=int(raw_bs) * self.cp_size,
                            window_tokens=int(raw_win) if raw_win else None,
                            prefix_cacheable=bool(
                                getattr(spec, "prefix_cacheable", True)
                            ),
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
        self._transfer_group_ids = tuple(
            sorted(
                [g.group_id for g in self._attention_groups]
                + [g for g, _ in self._mamba_groups]
            )
        )
        self.ctrl_endpoints = [
            f"tcp://{config.remote_hosts[r]}:"
            + str(
                _compute_ctrl_port(
                    config.ctrl_port_base, self.dp_rank_local, self.tp_size, r
                )
            )
            for r in range(self.tp_size)
        ]
        self.reqs_to_send: dict[ReqId, MooncakeP2PSendMeta] = {}
        self.reqs_to_load: dict[ReqId, MooncakeP2PLoadMeta] = {}

    def get_loaded_kv_cache_group_ids(self, request: Request) -> tuple[int, ...]:
        del request
        return self._transfer_group_ids

    def on_new_request(self, request: Request) -> None:
        if self.is_producer and self._truncates_prompt:
            self._maybe_truncate_prompt_for_handoff(request)
        self._admit_kv_transfer_params(request)

    def _maybe_truncate_prompt_for_handoff(self, request: Request) -> None:
        if request.num_prompt_tokens <= 1 or request.prompt_token_ids is None:
            return
        if isinstance(
            request.kv_transfer_params, dict
        ) and request.kv_transfer_params.get("_p_side_truncated"):
            return
        next_tok = request.prompt_token_ids.pop()
        if (
            isinstance(all_toks := getattr(request, "_all_token_ids", None), list)
            and all_toks
        ):
            all_toks.pop()
        request.num_prompt_tokens -= 1
        params = (
            request.kv_transfer_params
            if isinstance(request.kv_transfer_params, dict)
            else {}
        )
        params["_p_side_truncated"] = True
        params["_p_side_next_prompt_token_id"] = next_tok
        request.kv_transfer_params = params

    def _reject_params(
        self, request: Request, params: dict[str, Any], reason: str
    ) -> None:
        logger.warning(
            "TPUMooncakeConnector: ignoring invalid kv_transfer_params "
            "for req_id=%s (%s)",
            request.request_id,
            reason,
        )
        params[_KV_REJECTED] = reason
        params[_KV_PROCESSED] = True

    def _validate_load_params(self, params: dict[str, Any]) -> str | None:
        if (uuid := _as_int(params.get("uuid"))) is None:
            return f"uuid must be an int, got {params.get('uuid')!r}"
        if (remote_block_ids := _as_int_list(params.get("remote_block_ids"))) is None:
            return "remote_block_ids must be a list[int]"
        raw_eps = params.get("remote_ctrl_endpoints")
        if (
            not isinstance(raw_eps, list)
            or not raw_eps
            or not all(isinstance(e, str) and e.strip() for e in raw_eps)
        ):
            return "remote_ctrl_endpoints must be a non-empty list[str]"
        endpoints = [e.strip() for e in raw_eps]

        if (remote_tp := _as_int(params.get("remote_tp_size"))) != self.tp_size:
            return f"TP size mismatch: remote={remote_tp!r}, local={self.tp_size}"
        if len(endpoints) != self.tp_size:
            return (
                f"remote_ctrl_endpoints length ({len(endpoints)}) != "
                f"tp_size ({self.tp_size})"
            )

        r_dcp, r_pcp = (
            _as_int(params.get("remote_dcp_size", 1)),
            _as_int(params.get("remote_pcp_size", 1)),
        )
        if r_dcp != self.dcp_size or r_pcp != self.pcp_size:
            return (
                f"CP mismatch: remote=({r_pcp!r},{r_dcp!r}), "
                f"local=({self.pcp_size},{self.dcp_size})"
            )
        if (
            self.cp_size > 1
            and _as_int(params.get("remote_cp_interleave_size"))
            != self.cp_interleave_size
        ):
            r_cpi = params.get("remote_cp_interleave_size")
            return (
                f"CP interleave mismatch: remote={r_cpi!r}, "
                f"local={self.cp_interleave_size}"
            )

        if (num_tokens := _as_int(params.get("num_tokens"))) is None or num_tokens <= 0:
            return (
                f"num_tokens must be a positive int, got {params.get('num_tokens')!r}"
            )

        raw_groups = params.get("remote_group_block_ids")
        if raw_groups is not None:
            if (group_blocks := _as_group_block_ids(raw_groups)) is None:
                return "remote_group_block_ids must map group IDs to list[int]"
            if missing := [
                g for g in self._transfer_group_ids if g not in group_blocks
            ]:
                return f"remote_group_block_ids missing group(s): {missing}"
            for mgid, _ in self._mamba_groups:
                if len(group_blocks[mgid]) != 1:
                    return (
                        f"Mamba group {mgid} must carry 1 block ID, "
                        f"got {len(group_blocks[mgid])}"
                    )
            params["remote_group_block_ids"] = group_blocks
        elif self._uses_grouped_transfer:
            return "hybrid or sliding-window model requires remote_group_block_ids"
        else:
            expected_pages = (
                num_tokens + self.logical_block_size - 1
            ) // self.logical_block_size
            if len(remote_block_ids) != expected_pages:
                return (
                    f"remote_block_ids length mismatch: got {len(remote_block_ids)}, "
                    f"expected {expected_pages} "
                    f"(num_tokens={num_tokens}, bs={self.logical_block_size})"
                )

        params.update(
            uuid=uuid,
            num_tokens=num_tokens,
            remote_block_ids=remote_block_ids,
            remote_ctrl_endpoints=endpoints,
            remote_tp_size=remote_tp,
        )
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
        if params.get(_KV_REJECTED):
            return False
        if params.get(_KV_ADMITTED):
            return True
        if (reason := self._validate_load_params(params)) is not None:
            self._reject_params(request, params, reason)
            return False
        params[_KV_ADMITTED] = True
        return True

    def get_num_new_matched_tokens(
        self, request: Request, num_computed_tokens: int
    ) -> tuple[int, bool]:
        if not self._admit_kv_transfer_params(request):
            return 0, False
        params = request.kv_transfer_params
        assert isinstance(params, dict) and request.prompt_token_ids is not None
        if params.get(_KV_PROCESSED):
            return 0, False
        align_bs = (
            min(g.block_size for g in self._attention_groups)
            if self._uses_grouped_transfer and self._attention_groups
            else self.logical_block_size
        )
        assert num_computed_tokens % align_bs == 0
        prompt_tokens = _request_prompt_tokens(request, len(request.prompt_token_ids))
        transfer_tokens = int(params["num_tokens"])
        if transfer_tokens > prompt_tokens:
            self._reject_params(
                request,
                params,
                f"num_tokens ({transfer_tokens}) > prompt length ({prompt_tokens})",
            )
            return 0, False
        count = max(transfer_tokens - num_computed_tokens, 0)
        return (count, True) if count > 0 else (0, False)

    def update_state_after_alloc(
        self, request: Request, blocks: KVCacheBlocks, num_external_tokens: int
    ) -> None:
        if not self._admit_kv_transfer_params(request):
            return
        params = request.kv_transfer_params
        assert isinstance(params, dict)
        if params.get(_KV_PROCESSED):
            return
        remote_eps: list[str] = params["remote_ctrl_endpoints"]
        if num_external_tokens <= 0:
            self.reqs_to_load[request.request_id] = MooncakeP2PLoadMeta(
                uuid=params["uuid"],
                local_block_ids=None,
                remote_block_ids=None,
                remote_ctrl_endpoints=remote_eps,
                release_only=True,
                report_completion=False,
            )
        else:
            self._schedule_load(
                request, blocks, params, num_external_tokens, remote_eps
            )
        params[_KV_PROCESSED] = True

    def _schedule_load(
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
                f"External tokens ({num_external_tokens}) exceed "
                f"published num_tokens ({num_tokens})"
            )
        skip_tokens = num_tokens - num_external_tokens
        is_grouped = "remote_group_block_ids" in params
        grouped_blocks = blocks.get_block_ids()
        remote_groups: dict[int, list[int]] = (
            params["remote_group_block_ids"]
            if is_grouped
            else {0: list(params["remote_block_ids"])}
        )
        group_transfers: list[tuple[int, list[int], list[int]]] = []
        primary_local: list[int] = []
        primary_remote: list[int] = []

        for group in self._attention_groups:
            gid, bs = group.group_id, group.block_size
            if gid >= len(grouped_blocks):
                raise ValueError(
                    f"KV group {gid} absent from decode allocation "
                    f"({len(grouped_blocks)})"
                )
            expected_pages = (num_tokens + bs - 1) // bs
            skipped_pages = _skipped_window_pages(
                num_tokens=num_tokens, page_tokens=bs, window_tokens=group.window_tokens
            )
            local_all, remote_kept = list(grouped_blocks[gid]), list(remote_groups[gid])
            expected_kept = expected_pages - skipped_pages
            if len(remote_kept) != expected_kept or len(local_all) < expected_pages:
                raise ValueError(
                    f"Block count mismatch in group {gid}: "
                    f"expected={expected_pages}/{expected_kept}, "
                    f"local={len(local_all)}, remote={len(remote_kept)}"
                )
            if group.window_tokens and _NULL_BLOCK_ID in remote_kept:
                raise ValueError(
                    f"Producer published null block in live window: "
                    f"group={gid}, remote={remote_kept}"
                )
            local_kept = _trim_window_pages(
                local_all[:expected_pages],
                num_tokens=num_tokens,
                page_tokens=bs,
                window_tokens=group.window_tokens,
                group_label=f"g{gid}",
            )
            if skip_tokens > 0 and group.prefix_cacheable:
                if skip_tokens % bs != 0:
                    raise ValueError(
                        f"Local prefix hit must align to logical block size: "
                        f"group={gid}, skip_tokens={skip_tokens}, block_size={bs}"
                    )
                kept_skip = max(0, (skip_tokens // bs) - skipped_pages)
                local_slice, remote_slice = (
                    local_kept[kept_skip:],
                    remote_kept[kept_skip:],
                )
            else:
                local_slice, remote_slice = local_kept, remote_kept
            if local_slice:
                group_transfers.append((gid, local_slice, remote_slice))
            if not primary_local:
                primary_local, primary_remote = local_slice, remote_slice

        for mgid, nspec in self._mamba_groups:
            if mgid >= len(grouped_blocks):
                raise ValueError(f"Mamba group {mgid} absent from decode allocation")
            group_transfers.append(
                (
                    mgid,
                    [_select_committed_mamba_block(grouped_blocks[mgid], nspec)],
                    list(remote_groups[mgid]),
                )
            )

        self.reqs_to_load[request.request_id] = MooncakeP2PLoadMeta(
            uuid=params["uuid"],
            local_block_ids=primary_local,
            remote_block_ids=primary_remote,
            remote_ctrl_endpoints=remote_endpoints,
            group_transfers=group_transfers if is_grouped else None,
            release_only=False,
            report_completion=True,
        )

    def build_connector_meta(
        self, scheduler_output: SchedulerOutput | None = None
    ) -> MooncakeP2PMetadata:
        del scheduler_output
        meta = MooncakeP2PMetadata()
        if self.is_producer:
            meta.reqs_to_send, self.reqs_to_send = self.reqs_to_send, {}
        else:
            meta.reqs_to_load, self.reqs_to_load = self.reqs_to_load, {}
        return meta

    def request_finished(
        self, request: Request, block_ids: list[int]
    ) -> tuple[bool, dict[str, Any] | None]:
        return self.request_finished_all_groups(request, (block_ids,))

    def request_finished_all_groups(
        self, request: Request, block_ids: tuple[list[int], ...]
    ) -> tuple[bool, dict[str, Any] | None]:
        if not self.is_producer or request.status not in (
            RequestStatus.FINISHED_LENGTH_CAPPED,
            RequestStatus.FINISHED_STOPPED,
        ):
            return False, None

        computed = int(request.num_computed_tokens)
        prompt_tokens = _request_prompt_tokens(request, computed)
        truncated = isinstance(request.kv_transfer_params, dict) and bool(
            request.kv_transfer_params.get("_p_side_truncated")
        )
        num_tokens = min(computed, prompt_tokens if truncated else prompt_tokens - 1)
        if num_tokens <= 0:
            return False, {}

        remote_group_blocks: dict[str, list[int]] = {}
        primary_attn: list[int] = []
        all_send: list[int] = []

        for group in self._attention_groups:
            gid, bs = group.group_id, group.block_size
            if gid >= len(block_ids):
                raise ValueError(f"KV group {gid} absent from producer block tables")
            expected_pages = (num_tokens + bs - 1) // bs
            raw = [int(b) for b in block_ids[gid][:expected_pages]]
            if len(raw) != expected_pages:
                logger.warning(
                    "TPUMooncakeConnector: skipping req_id=%s "
                    "(group %d has %d blocks, expected %d)",
                    request.request_id,
                    gid,
                    len(raw),
                    expected_pages,
                )
                return False, {}
            if group.window_tokens:
                skipped = _skipped_window_pages(
                    num_tokens=num_tokens,
                    page_tokens=bs,
                    window_tokens=group.window_tokens,
                )
                if _NULL_BLOCK_ID in raw[skipped:]:
                    logger.error(
                        "TPUMooncakeConnector: skipping req_id=%s: recycled live "
                        "sliding-window page(s) in group %d "
                        "(computed=%d, num_tokens=%d)",
                        request.request_id,
                        gid,
                        computed,
                        num_tokens,
                    )
                    return False, {}
                gblocks = _trim_window_pages(
                    raw,
                    num_tokens=num_tokens,
                    page_tokens=bs,
                    window_tokens=group.window_tokens,
                    group_label=f"g{gid}",
                )
            else:
                gblocks = raw
            remote_group_blocks[str(gid)] = gblocks
            if not primary_attn:
                primary_attn = gblocks
            all_send.extend(gblocks)

        for mgid, nspec in self._mamba_groups:
            if mgid >= len(block_ids):
                raise ValueError(
                    f"Mamba group {mgid} absent from producer block tables"
                )
            committed = _select_committed_mamba_block(block_ids[mgid], nspec)
            remote_group_blocks[str(mgid)] = [committed]
            all_send.append(committed)

        if not all_send:
            return False, {}

        uuid = _new_uuid()
        self.reqs_to_send[request.request_id] = MooncakeP2PSendMeta(
            uuid=uuid,
            local_block_ids=list(dict.fromkeys(all_send)),
            expiration_time=time.time() + self.config.wait_pull_timeout_s,
        )
        params: dict[str, Any] = {
            "uuid": uuid,
            "num_tokens": num_tokens,
            "remote_block_ids": primary_attn,
            "remote_ctrl_endpoints": list(self.ctrl_endpoints),
            "remote_tp_size": self.tp_size,
        }
        if self._uses_grouped_transfer:
            params["remote_group_block_ids"] = remote_group_blocks
        if self.cp_size > 1:
            params.update(
                remote_dcp_size=self.dcp_size,
                remote_pcp_size=self.pcp_size,
                remote_cp_interleave_size=self.cp_interleave_size,
            )
        return True, params


@dataclass
class _ProducerSendEntry:
    req_id: ReqId
    uuid: int
    expiration_time: float
    event: Any
    fenced: bool = False


@dataclass
class _P2PStats:
    pulls_attempted: int = 0
    pulls_succeeded: int = 0
    pulls_failed: int = 0
    pull_blocks: int = 0
    pull_bytes: int = 0
    pull_spans: int = 0
    pull_time_s: float = 0.0
    release_only_count: int = 0
    sends_registered: int = 0
    sends_completed: int = 0
    sends_expired: int = 0

    def to_dict(
        self, rank: int, dp_rank: int, is_producer: bool
    ) -> dict[str, int | float]:
        return {
            "rank": rank,
            "dp_rank": dp_rank,
            "is_producer": int(is_producer),
            **asdict(self),
        }

    @staticmethod
    def format_line(stats: dict[str, int | float], dp_size: int) -> str:
        bw = (
            (stats["pull_bytes"] / _GIB) / stats["pull_time_s"]
            if stats["pull_time_s"] > 0
            else 0.0
        )
        avg_ms = (
            (stats["pull_time_s"] * 1000.0) / stats["pulls_succeeded"]
            if stats["pulls_succeeded"] > 0
            else 0.0
        )
        role = "producer" if stats["is_producer"] else "consumer"
        dp_suffix = f" dp={stats['dp_rank']}" if dp_size > 1 else ""
        return (
            f"[TPUMooncakeConnector] rank={stats['rank']} role={role} stats: "
            f"pulls_attempted={stats['pulls_attempted']} "
            f"pulls_ok={stats['pulls_succeeded']} "
            f"pulls_fail={stats['pulls_failed']} "
            f"release_only={stats['release_only_count']} "
            f"pull_blocks={stats['pull_blocks']} "
            f"pull_mib={stats['pull_bytes'] / _MIB:.2f} "
            f"pull_spans={stats['pull_spans']} avg_pull_ms={avg_ms:.2f} "
            f"pull_bw_gbs={bw:.2f} sends_reg={stats['sends_registered']} "
            f"sends_done={stats['sends_completed']} "
            f"sends_expired={stats['sends_expired']}{dp_suffix}"
        )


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
        self._engine_factory, self._provider, self._mc_tpu_module = (
            engine_factory,
            provider,
            mc_tpu_module,
        )
        r_rank, r_size = _resolve_tp_rank_and_size(vllm_config)
        self.tp_rank = r_rank if tp_rank is None else tp_rank
        self.tp_size = r_size if tp_size is None else tp_size
        topo = mc_utils.resolve_dp_topology(vllm_config)
        self.dp_rank, self.dp_rank_local, self.dp_size = (
            topo.dp_rank,
            topo.dp_rank_local,
            topo.dp_size,
        )

        self._pool_tensors: list[torch.Tensor] = []
        self._page_sizes: list[int] = []
        self._group_pool_indices: dict[int, list[int]] = {}
        self._shards: list[Any] = []
        self._shard_addrs: list[int] = []
        self._engine: Any = None
        self._registered_with_engine = False
        self.session_id = self.ctrl_endpoint = ""

        self._zmq_ctx = zmq.Context()
        self._ctrl_stop = threading.Event()
        self._ctrl_thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self._sends: dict[int, _ProducerSendEntry] = {}
        self._done_sending: set[ReqId] = set()
        self._done_recving: set[ReqId] = set()
        self._failed_recving: set[ReqId] = set()
        prefix = (
            f"mc-p2p-dp{self.dp_rank}-r{self.tp_rank}"
            if self.dp_size > 1
            else f"mc-p2p-r{self.tp_rank}"
        )
        self._executor = ThreadPoolExecutor(
            max_workers=config.transfer_threads, thread_name_prefix=prefix
        )
        self._stats = _P2PStats()
        self._last_stats_log = time.monotonic()
        self._closed = False

    def get_transfer_stats(self) -> dict[str, int | float]:
        with self._lock:
            return self._stats.to_dict(self.tp_rank, self.dp_rank, self.is_producer)

    def _format_stats_line(self, stats: dict[str, int | float]) -> str:
        return _P2PStats.format_line(stats, self.dp_size)

    def _maybe_log_stats(self, *, force: bool = False) -> None:
        now = time.monotonic()
        should_log = False
        with self._lock:
            s = self._stats
            total = (
                s.pulls_attempted
                + s.release_only_count
                + s.sends_completed
                + s.sends_expired
            )
            if (
                force
                or (total > 0 and total % _STATS_LOG_EVERY_OPS == 0)
                or now - self._last_stats_log >= _STATS_LOG_INTERVAL_S
            ):
                self._last_stats_log = now
                should_log = True
        if should_log:
            logger.info("%s", self._format_stats_line(self.get_transfer_stats()))

    def register_kv_caches(
        self, kv_caches: Mapping[str, torch.Tensor | Sequence[torch.Tensor]]
    ) -> None:
        pools = mc_utils.canonicalize_tpu_kv_pools(
            kv_caches, int(self.kv_cache_config.num_blocks)
        )
        self._pool_tensors = [p.export_tensor for p in pools]
        self._page_sizes = [p.page_size_bytes for p in pools]
        self._group_pool_indices = mc_utils.build_group_pool_indices(
            kv_caches, self.kv_cache_config, pools
        )
        mc_utils.configure_tent_tpu_env(tent_config=self.config, tpu_enable=True)
        # Export TPU buffers BEFORE initializing TransferEngine.
        self._shards = mc_utils.acquire_tpu_kv_pools(
            self._pool_tensors,
            provider=self._provider,
            mc_tpu_module=self._mc_tpu_module,
        )
        self._shard_addrs = [int(s.fake_addr) for s in self._shards]
        try:
            engine = (self._engine_factory or _create_default_transfer_engine)()
            rc = engine.initialize(
                self.config.host_ip,
                self.config.metadata_server,
                self.config.protocol,
                self.config.device_name,
            )
            if rc != 0:
                raise RuntimeError(
                    f"TransferEngine.initialize failed on rank {self.tp_rank} (rc={rc})"
                )
            self._engine = engine
            self.session_id = f"{self.config.host_ip}:{int(engine.get_rpc_port())}"
            mc_tpu = (
                self._mc_tpu_module
                if self._mc_tpu_module is not None
                else mc_utils.import_mooncake_tpu()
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
            "(session_id=%s, ctrl=%s)",
            self.tp_rank,
            len(self._shards),
            self.session_id,
            self.ctrl_endpoint or "none",
        )

    def _start_producer_control_server(self) -> None:
        port = _compute_ctrl_port(
            self.config.ctrl_port_base, self.dp_rank_local, self.tp_size, self.tp_rank
        )
        sock = self._zmq_ctx.socket(zmq.ROUTER)
        sock.setsockopt(zmq.LINGER, 0)
        sock.bind(f"tcp://{self.config.ctrl_bind_host}:{port}")
        bound = sock.getsockopt_string(zmq.LAST_ENDPOINT)
        self.ctrl_endpoint = (
            f"tcp://{self.config.host_ip}:{bound.rsplit(':', 1)[1]}"
            if self.config.ctrl_bind_host == "*"
            else bound
        )
        name = (
            f"mc-p2p-ctrl-dp{self.dp_rank}-r{self.tp_rank}"
            if self.dp_size > 1
            else f"mc-p2p-ctrl-r{self.tp_rank}"
        )
        self._ctrl_thread = threading.Thread(
            target=self._control_loop, args=(sock,), name=name, daemon=True
        )
        self._ctrl_thread.start()

    def _control_loop(self, sock: zmq.Socket) -> None:
        poller = zmq.Poller()
        poller.register(sock, zmq.POLLIN)
        waiters: dict[int, list[tuple[bytes, float]]] = {}
        try:
            while not self._ctrl_stop.is_set():
                if sock in dict(poller.poll(timeout=5)):
                    self._handle_control_message(sock, waiters)
                if waiters:
                    self._flush_waiters(sock, waiters)
        finally:
            for pending in waiters.values():
                for ident, _ in pending:
                    self._send_router_reply(sock, ident, {"status": "shutdown"})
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
                str(g): list(i) for g, i in self._group_pool_indices.items()
            },
        }

    def _handle_control_message(
        self, sock: zmq.Socket, waiters: dict[int, list[tuple[bytes, float]]]
    ) -> None:
        frames = sock.recv_multipart()
        if len(frames) < 3:
            return
        ident, raw = frames[0], frames[-1]
        try:
            msg = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            self._send_router_reply(sock, ident, {"status": "bad_request"})
            return
        op, uuid = msg.get("op"), _as_int(msg.get("uuid"))
        if uuid is None:
            self._send_router_reply(sock, ident, {"status": "bad_request"})
            return
        if op == "ready":
            with self._lock:
                is_ready = (e := self._sends.get(uuid)) is not None and e.fenced
            if is_ready:
                self._send_router_reply(sock, ident, self._ready_payload())
            else:
                waiters.setdefault(uuid, []).append(
                    (ident, time.monotonic() + self.config.ready_timeout_s)
                )
        elif op == "done":
            first_send = False
            with self._lock:
                if (entry := self._sends.pop(uuid, None)) is not None:
                    self._done_sending.add(entry.req_id)
                    first_send = self._stats.sends_completed == 0
                    self._stats.sends_completed += 1
            for w_ident, _ in waiters.pop(uuid, []):
                self._send_router_reply(sock, w_ident, {"status": "released"})
            self._send_router_reply(sock, ident, {"status": "ok"})
            if entry is not None:
                self._maybe_log_stats(force=first_send)
        else:
            self._send_router_reply(sock, ident, {"status": "unknown_op"})

    def _flush_waiters(
        self, sock: zmq.Socket, waiters: dict[int, list[tuple[bytes, float]]]
    ) -> None:
        now = time.monotonic()
        with self._lock:
            ready = [
                u for u in waiters if (e := self._sends.get(u)) is not None and e.fenced
            ]
        for u in ready:
            payload = self._ready_payload()
            for ident, _ in waiters.pop(u, []):
                self._send_router_reply(sock, ident, payload)
        for u in list(waiters):
            keep = []
            for ident, dl in waiters[u]:
                if now >= dl:
                    self._send_router_reply(sock, ident, {"status": "timeout"})
                else:
                    keep.append((ident, dl))
            if keep:
                waiters[u] = keep
            else:
                del waiters[u]

    def _control_rpc(
        self, endpoint: str, payload: dict[str, Any], timeout_s: float
    ) -> dict[str, Any]:
        ms = max(100, int(timeout_s * 1000))
        sock = self._zmq_ctx.socket(zmq.REQ)
        sock.setsockopt(zmq.LINGER, 0)
        sock.setsockopt(zmq.RCVTIMEO, ms)
        sock.setsockopt(zmq.SNDTIMEO, ms)
        try:
            sock.connect(endpoint)
            sock.send(json.dumps(payload).encode("utf-8"))
            return json.loads(sock.recv().decode("utf-8"))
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
        now = time.time()
        with self._lock:
            entries = list(self._sends.values())
        retired = [
            e.uuid
            for e in entries
            if not e.fenced and mc_utils.event_is_retired(e.event)
        ]
        expired = [e.uuid for e in entries if now >= e.expiration_time]
        if not retired and not expired:
            return
        with self._lock:
            for u in retired:
                if (e := self._sends.get(u)) is not None:
                    e.fenced = True
            for u in expired:
                if (e := self._sends.pop(u, None)) is not None:
                    logger.warning(
                        "TPUMooncakeConnectorWorker rank %d expired send "
                        "req_id=%s (uuid=%d)",
                        self.tp_rank,
                        e.req_id,
                        u,
                    )
                    self._done_sending.add(e.req_id)
                    self._stats.sends_expired += 1

    def _notify_done(self, ep: str, uuid: int, req_id: ReqId, label: str) -> None:
        try:
            self._control_rpc(
                ep,
                {"op": "done", "uuid": uuid},
                timeout_s=min(5.0, self.config.ready_timeout_s),
            )
        except Exception as exc:
            logger.warning(
                "TPUMooncakeConnectorWorker rank %d %s notify failed for %s: %s",
                self.tp_rank,
                label,
                req_id,
                exc,
            )

    def _run_pull(
        self, req_id: ReqId, meta: MooncakeP2PLoadMeta, report_completion: bool
    ) -> None:
        ep = meta.remote_ctrl_endpoints[self.tp_rank]
        if meta.release_only:
            self._notify_done(ep, meta.uuid, req_id, "release-only")
            with self._lock:
                self._stats.release_only_count += 1
                if report_completion and meta.report_completion:
                    self._done_recving.add(req_id)
            self._maybe_log_stats()
            return

        t0 = time.monotonic()
        success = ready_ok = False
        pulled_blocks = pulled_bytes = pulled_spans = 0
        try:
            resp = self._control_rpc(
                ep,
                {"op": "ready", "uuid": meta.uuid},
                timeout_s=self.config.ready_timeout_s + 5.0,
            )
            if resp.get("status") != "ok":
                raise RuntimeError(
                    f"Producer {ep} rejected ready for uuid={meta.uuid}: {resp}"
                )
            ready_ok = True
            remote_sid = str(resp["session_id"])
            remote_addrs = [int(a) for a in resp["pool_addrs"]]
            if [int(s) for s in resp["pool_page_sizes"]] != self._page_sizes:
                raise ValueError(
                    f"Pool page size mismatch: remote={resp['pool_page_sizes']}, "
                    f"local={self._page_sizes}"
                )
            if (
                (rg := resp.get("group_pool_indices")) is not None
                and self._group_pool_indices
                and (parsed_rg := _as_group_block_ids(rg)) is not None
                and parsed_rg != self._group_pool_indices
            ):
                raise ValueError(
                    f"KV group pool layout mismatch: remote={parsed_rg}, "
                    f"local={self._group_pool_indices}"
                )

            transfers = (
                meta.group_transfers
                if meta.group_transfers is not None
                else [(0, meta.local_block_ids or [], meta.remote_block_ids or [])]
            )
            local_ptrs, remote_ptrs, lengths = [], [], []
            all_idxs = list(range(len(self._shard_addrs)))
            for gid, lbids, rbids in transfers:
                if not lbids:
                    continue
                idxs = (
                    self._group_pool_indices.get(gid, all_idxs)
                    if meta.group_transfers is not None
                    else all_idxs
                )
                lp, rp, ln = mc_utils.build_p2p_transfer_plan(
                    [self._shard_addrs[i] for i in idxs],
                    [remote_addrs[i] for i in idxs],
                    [self._page_sizes[i] for i in idxs],
                    lbids,
                    rbids,
                )
                local_ptrs.extend(lp)
                remote_ptrs.extend(rp)
                lengths.extend(ln)
                pulled_blocks += len(lbids)

            pulled_spans, pulled_bytes = len(local_ptrs), sum(lengths)
            if local_ptrs:
                rc = self._engine.batch_transfer_sync_read(
                    remote_sid, local_ptrs, remote_ptrs, lengths
                )
                if rc != 0:
                    raise RuntimeError(
                        f"batch_transfer_sync_read failed "
                        f"(rc={rc}, remote={remote_sid}, spans={pulled_spans})"
                    )
            success = True
        except Exception as exc:
            logger.warning(
                "TPUMooncakeConnectorWorker rank %d pull failed for %s (uuid=%d): %s",
                self.tp_rank,
                req_id,
                meta.uuid,
                exc,
            )
        finally:
            elapsed = time.monotonic() - t0
            if ready_ok:
                self._notify_done(ep, meta.uuid, req_id, "done")
            first_pull = False
            with self._lock:
                self._stats.pulls_attempted += 1
                if success:
                    first_pull = self._stats.pulls_succeeded == 0
                    self._stats.pulls_succeeded += 1
                    self._stats.pull_blocks += pulled_blocks
                    self._stats.pull_bytes += pulled_bytes
                    self._stats.pull_spans += pulled_spans
                    self._stats.pull_time_s += elapsed
                else:
                    self._stats.pulls_failed += 1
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
                "register_kv_caches must be called before sending"
            )
            mc_utils.enqueue_pool_writes(self._pool_tensors)
            event = mc_utils.record_fence_event()
            retired = mc_utils.event_is_retired(event)
            with self._lock:
                for req_id, sm in metadata.reqs_to_send.items():
                    self._sends[sm.uuid] = _ProducerSendEntry(
                        req_id, sm.uuid, sm.expiration_time, event, retired
                    )
                    self._stats.sends_registered += 1
        futures = [
            self._executor.submit(self._run_pull, rid, lm, report_completion)
            for rid, lm in metadata.reqs_to_load.items()
        ]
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
            res = KVConnectorTransferResults(
                finished_sending=set(self._done_sending),
                finished_recving=set(self._done_recving),
                failed_recving=set(self._failed_recving),
            )
            self._done_sending.clear()
            self._done_recving.clear()
            self._failed_recving.clear()
        return res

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
                if callable(
                    fn := getattr(self._engine, "batch_unregister_memory", None)
                ):
                    fn(list(self._shard_addrs))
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
            self._shards, self._shard_addrs = [], []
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
        self.mc_config = parse_mooncake_p2p_config(
            vllm_config, vllm_config.kv_transfer_config.kv_connector_extra_config or {}
        )
        self.connector_scheduler: TPUMooncakeConnectorScheduler | None = (
            TPUMooncakeConnectorScheduler(
                vllm_config, self.mc_config, kv_cache_config=kv_cache_config
            )
            if role == KVConnectorRole.SCHEDULER
            else None
        )
        self.connector_worker: TPUMooncakeConnectorWorker | None = (
            TPUMooncakeConnectorWorker(vllm_config, kv_cache_config, self.mc_config)
            if role == KVConnectorRole.WORKER
            else None
        )

    def _sched(self) -> TPUMooncakeConnectorScheduler:
        assert self.connector_scheduler is not None
        return self.connector_scheduler

    def _worker(self) -> TPUMooncakeConnectorWorker:
        assert self.connector_worker is not None
        return self.connector_worker

    def get_loaded_kv_cache_group_ids(self, request: Request) -> tuple[int, ...]:
        return self._sched().get_loaded_kv_cache_group_ids(request)

    def on_new_request(self, request: Request) -> None:
        self._sched().on_new_request(request)

    def get_num_new_matched_tokens(
        self, request: Request, num_computed_tokens: int
    ) -> tuple[int, bool]:
        return self._sched().get_num_new_matched_tokens(request, num_computed_tokens)

    def update_state_after_alloc(
        self, request: Request, blocks: KVCacheBlocks, num_external_tokens: int
    ) -> None:
        self._sched().update_state_after_alloc(request, blocks, num_external_tokens)

    def build_connector_meta(
        self, scheduler_output: SchedulerOutput
    ) -> MooncakeP2PMetadata:
        return self._sched().build_connector_meta(scheduler_output)

    def has_pending_push_work(self) -> bool:
        return bool(
            self.connector_scheduler is not None
            and self.connector_scheduler.reqs_to_send
        )

    def request_finished(
        self, request: Request, block_ids: list[int]
    ) -> tuple[bool, dict[str, Any] | None]:
        return self._sched().request_finished(request, block_ids)

    def request_finished_all_groups(
        self, request: Request, block_ids: tuple[list[int], ...]
    ) -> tuple[bool, dict[str, Any] | None]:
        return self._sched().request_finished_all_groups(request, block_ids)

    def register_kv_caches(
        self, kv_caches: Mapping[str, torch.Tensor | Sequence[torch.Tensor]]
    ) -> None:
        self._worker().register_kv_caches(kv_caches)

    def get_handshake_metadata(self) -> KVConnectorHandshakeMetadata | None:
        return (
            self.connector_worker.get_handshake_metadata()
            if self.connector_worker
            else None
        )

    def start_load_kv(
        self,
        forward_context: Any,
        wait_for_completion: bool = False,
        report_completion: bool = True,
        **kwargs: Any,
    ) -> None:
        del forward_context, kwargs
        meta = self._get_connector_metadata()
        assert isinstance(meta, MooncakeP2PMetadata)
        self._worker().process_send_load(
            meta,
            wait_for_completion=wait_for_completion,
            report_completion=report_completion,
        )

    def wait_for_layer_load(self, layer_name: str) -> None:
        del layer_name

    def save_kv_layer(
        self, layer_name: str, kv_layer: torch.Tensor, attn_metadata: Any, **kwargs: Any
    ) -> None:
        del layer_name, kv_layer, attn_metadata, kwargs

    def wait_for_save(self) -> None:
        pass

    def get_transfer_results(
        self, finished_req_ids: set[str]
    ) -> KVConnectorTransferResults:
        return self._worker().get_transfer_results(finished_req_ids)

    def get_finished(self, finished_req_ids: set[str]) -> tuple[set[str], set[str]]:
        res = self.get_transfer_results(finished_req_ids)
        if res.failed_recving:
            raise RuntimeError(
                f"TPUMooncakeConnector.get_finished() cannot report failed loads for "
                f"{sorted(res.failed_recving)}; call get_transfer_results()"
            )
        return res.finished_sending, res.finished_recving

    def shutdown(self) -> None:
        if self.connector_worker is not None:
            self.connector_worker.shutdown()
