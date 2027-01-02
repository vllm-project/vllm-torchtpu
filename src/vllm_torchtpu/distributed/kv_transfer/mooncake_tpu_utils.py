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
"""Shared TorchTPU <-> Mooncake TENT buffer bridge and transfer utilities."""

from __future__ import annotations

import json
import os
import threading
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import torch
from vllm.v1.kv_cache_interface import UniformTypeKVCacheSpecs

from vllm_torchtpu import envs as tpu_envs

TPU_DMA_ALIGN_BYTES = 32
DEFAULT_TENT_PROTOCOL = "hp_tcp"
DEFAULT_TRANSFER_THREADS = 4

# Tracks the last MC_TENT_CONF written here so operator configs are preserved
# while an in-process worker can upgrade a scheduler config (`tpu.enable=False`).
_AUTO_CONFIGURED_TENT_CONF: str | None = None
_DSV4_STATE_CACHE_SUFFIX = ".compressor.state_cache"


def resolve_local_host_ip(explicit_host: str = "") -> str:
    cleaned = explicit_host.strip()
    if cleaned:
        return cleaned
    from vllm.utils.network_utils import get_ip

    return str(get_ip())


@dataclass(frozen=True)
class DpTopology:
    dp_rank: int = 0
    dp_rank_local: int = 0
    dp_size: int = 1
    dp_size_local: int = 1
    local_workers_per_host: int = 1


def resolve_dp_topology(vllm_config: Any) -> DpTopology:
    pc = vllm_config.parallel_config if vllm_config is not None else None
    if pc is None:
        return DpTopology()
    dp_size = max(1, int(pc.data_parallel_size or 1))
    dp_rank = max(0, int(pc.data_parallel_rank or 0))
    raw_local_size = int(pc.data_parallel_size_local or 0)
    dp_size_local = min(dp_size, raw_local_size) if raw_local_size > 0 else dp_size
    raw_local_rank = pc.data_parallel_rank_local
    dp_rank_local = (
        max(0, int(raw_local_rank))
        if raw_local_rank is not None
        else (dp_rank % raw_local_size if raw_local_size > 0 else dp_rank)
    )
    tp = max(1, int(pc.tensor_parallel_size or 1))
    pp = max(1, int(pc.pipeline_parallel_size or 1))
    pcp = max(1, int(pc.prefill_context_parallel_size or 1))
    nnodes = max(1, int(pc.nnodes_within_dp or 1))
    return DpTopology(
        dp_rank=dp_rank,
        dp_rank_local=dp_rank_local,
        dp_size=dp_size,
        dp_size_local=dp_size_local,
        local_workers_per_host=dp_size_local * max(1, (tp * pp * pcp) // nnodes),
    )


@dataclass(frozen=True, kw_only=True)
class CommonTentConfig:
    protocol: str
    device_name: str
    host_ip: str
    tent_connections: int
    transfer_threads: int
    tent_extra_config: Mapping[str, Any] | None = None


def parse_common_tent_config(extra_config: Mapping[str, Any]) -> CommonTentConfig:
    tent_extra = extra_config.get("tent_config")
    if tent_extra is not None and not isinstance(tent_extra, Mapping):
        raise ValueError("kv_connector_extra_config['tent_config'] must be a mapping")
    return CommonTentConfig(
        protocol=str(extra_config.get("protocol") or DEFAULT_TENT_PROTOCOL)
        .strip()
        .lower(),
        device_name=str(extra_config.get("device_name") or "").strip(),
        host_ip=resolve_local_host_ip(str(extra_config.get("local_hostname") or "")),
        tent_connections=int(extra_config.get("tent_connections", 0)),
        transfer_threads=max(
            1, int(extra_config.get("transfer_threads", DEFAULT_TRANSFER_THREADS))
        ),
        tent_extra_config=tent_extra,
    )


def unwrap_representative_spec(spec: Any) -> Any:
    """Return the first leaf spec of `UniformTypeKVCacheSpecs` (matching
    `generate_scheduler_kv_cache_config`), or `spec` itself."""
    if isinstance(spec, UniformTypeKVCacheSpecs) and spec.kv_cache_specs:
        return spec.first_spec
    specs = getattr(spec, "kv_cache_specs", None)
    return next(iter(specs.values())) if isinstance(specs, Mapping) and specs else spec


@dataclass(frozen=True)
class TpuKvPool:
    tensor: torch.Tensor
    page_size_bytes: int
    export_tensor: torch.Tensor


def _is_full_storage_contiguous(tensor: torch.Tensor, storage_bytes: int) -> bool:
    return (
        tensor.dim() > 0
        and tensor.size(0) > 0
        and tensor.storage_offset() == 0
        and tensor.is_contiguous()
        and tensor.numel() * tensor.element_size() == storage_bytes
    )


def _resolve_full_storage_tensor(
    tensor: torch.Tensor, storage_bytes: int
) -> torch.Tensor | None:
    # Prefer _base so reshaped/sliced views recover the base XLA allocation shape.
    base = tensor._base
    if base is not None and _is_full_storage_contiguous(base, storage_bytes):
        return base
    return tensor if _is_full_storage_contiguous(tensor, storage_bytes) else None


def _iter_layer_tensors(
    layer_name: str,
    layer_cache: torch.Tensor | Sequence[torch.Tensor | None] | None,
    *,
    state_primary_only: bool = False,
) -> tuple[torch.Tensor, ...]:
    if layer_cache is None:
        return ()
    if isinstance(layer_cache, torch.Tensor):
        return (layer_cache,)
    tensors = tuple(t for t in layer_cache if t is not None)
    # DSv4 compressor state tuples alias (nope, rope) but write state to [0] only.
    if (
        state_primary_only
        and layer_name.endswith(_DSV4_STATE_CACHE_SUFFIX)
        and len(tensors) > 1
    ):
        return (tensors[0],)
    return tensors


def canonicalize_tpu_kv_pools(
    kv_caches: Mapping[str, torch.Tensor | Sequence[torch.Tensor]],
    num_blocks: int,
    *,
    align_bytes: int = TPU_DMA_ALIGN_BYTES,
) -> list[TpuKvPool]:
    """Deduplicate TPU KV storages into 32-byte-aligned `(num_blocks, page_bytes)`
    `int8` views while preserving each storage's base tensor for TENT export."""
    if num_blocks <= 0:
        raise ValueError(f"num_blocks must be positive, got {num_blocks}")
    if align_bytes <= 0:
        raise ValueError(f"align_bytes must be positive, got {align_bytes}")

    storages: dict[
        int, tuple[torch.UntypedStorage, torch.device, torch.Tensor | None]
    ] = {}
    for layer_name, layer_cache in kv_caches.items():
        for tensor in _iter_layer_tensors(layer_name, layer_cache):
            storage = tensor.untyped_storage()
            ptr = storage.data_ptr()
            cand = _resolve_full_storage_tensor(tensor, storage.nbytes())
            existing = storages.get(ptr)
            if existing is None:
                storages[ptr] = (storage, tensor.device, cand)
            elif cand is not None and (
                existing[2] is None
                or (existing[2]._base is not None and cand._base is None)
            ):
                storages[ptr] = (existing[0], existing[1], cand)
    if not storages:
        raise ValueError("kv_caches contains no backing storages to register")

    pools: list[TpuKvPool] = []
    for storage, device, backing in storages.values():
        nbytes = storage.nbytes()
        if nbytes == 0 or nbytes % num_blocks != 0:
            raise ValueError(
                f"KV pool storage must hold whole scheduler blocks: "
                f"storage_bytes={nbytes}, num_blocks={num_blocks}"
            )
        page_bytes = nbytes // num_blocks
        if page_bytes % align_bytes != 0:
            raise ValueError(
                f"Mooncake TPU DMA requires block page sizes to be multiples of "
                f"{align_bytes} bytes, got page_size_bytes={page_bytes}"
            )
        view = (
            torch.empty(0, dtype=torch.int8, device=device)
            .set_(storage)
            .view(num_blocks, page_bytes)
        )
        pools.append(
            TpuKvPool(
                tensor=view,
                page_size_bytes=page_bytes,
                export_tensor=backing if backing is not None else view,
            )
        )
    return pools


def build_group_pool_indices(
    kv_caches: Mapping[str, torch.Tensor | Sequence[torch.Tensor]],
    kv_cache_config: Any,
    pools: Sequence[TpuKvPool],
) -> dict[int, list[int]]:
    """Map each KV cache group ID to sorted indices in `pools` backing its layers."""
    ptr_to_idx = {p.tensor.untyped_storage().data_ptr(): i for i, p in enumerate(pools)}
    all_indices = list(range(len(pools)))
    groups = kv_cache_config.kv_cache_groups if kv_cache_config is not None else None
    if not groups:
        return {0: all_indices}
    mapping: dict[int, list[int]] = {}
    for gid, group in enumerate(groups):
        matched = {
            idx
            for name in group.layer_names
            for t in _iter_layer_tensors(
                name, kv_caches.get(name), state_primary_only=True
            )
            if (idx := ptr_to_idx.get(t.untyped_storage().data_ptr())) is not None
        }
        mapping[gid] = sorted(matched) if matched else list(all_indices)
    return mapping


def coalesce_block_pairs(
    src_block_ids: Sequence[int], dst_block_ids: Sequence[int]
) -> list[tuple[int, int, int]]:
    """Merge consecutive `(src, dst)` pairs into `(src_start, dst_start, count)`."""
    if len(src_block_ids) != len(dst_block_ids):
        raise ValueError(
            "src_block_ids and dst_block_ids must have equal length, got "
            f"{len(src_block_ids)} and {len(dst_block_ids)}"
        )
    if not src_block_ids:
        return []
    runs: list[tuple[int, int, int]] = []
    run_src, run_dst, run_len = int(src_block_ids[0]), int(dst_block_ids[0]), 1
    for raw_src, raw_dst in zip(src_block_ids[1:], dst_block_ids[1:]):
        s, d = int(raw_src), int(raw_dst)
        if s == run_src + run_len and d == run_dst + run_len:
            run_len += 1
        else:
            runs.append((run_src, run_dst, run_len))
            run_src, run_dst, run_len = s, d, 1
    runs.append((run_src, run_dst, run_len))
    return runs


def build_p2p_transfer_plan(
    local_pool_addrs: Sequence[int],
    remote_pool_addrs: Sequence[int],
    page_sizes: Sequence[int],
    local_block_ids: Sequence[int],
    remote_block_ids: Sequence[int],
) -> tuple[list[int], list[int], list[int]]:
    if not (len(local_pool_addrs) == len(remote_pool_addrs) == len(page_sizes)):
        raise ValueError(
            f"Mismatched KV pool metadata lengths: local={len(local_pool_addrs)}, "
            f"remote={len(remote_pool_addrs)}, page_sizes={len(page_sizes)}"
        )
    runs = coalesce_block_pairs(remote_block_ids, local_block_ids)
    local_ptrs, remote_ptrs, lengths = [], [], []
    for l_base, r_base, sz in zip(local_pool_addrs, remote_pool_addrs, page_sizes):
        lb, rb, ps = int(l_base), int(r_base), int(sz)
        for r_start, l_start, count in runs:
            local_ptrs.append(lb + l_start * ps)
            remote_ptrs.append(rb + r_start * ps)
            lengths.append(count * ps)
    return local_ptrs, remote_ptrs, lengths


def build_store_block_buffers(
    shard_addrs: Sequence[int],
    page_sizes: Sequence[int],
    block_ids: Sequence[int],
) -> tuple[list[list[int]], list[list[int]]]:
    if len(shard_addrs) != len(page_sizes):
        raise ValueError(
            "shard_addrs and page_sizes must have equal length, got "
            f"{len(shard_addrs)} and {len(page_sizes)}"
        )
    bases = [int(a) for a in shard_addrs]
    sizes = [int(s) for s in page_sizes]
    ptrs = [[b + int(bid) * s for b, s in zip(bases, sizes)] for bid in block_ids]
    return ptrs, [list(sizes) for _ in block_ids]


def store_protocol_for_tent(tent_protocol: str) -> str:
    norm = tent_protocol.strip().lower()
    return "tcp" if norm in ("", "hp_tcp") else norm


def build_tent_tpu_config(
    protocol: str = DEFAULT_TENT_PROTOCOL,
    connections: int = 0,
    host_ip: str = "",
    *,
    tpu_enable: bool = True,
    extra_config: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build `MC_TENT_CONF` JSON with conflicting transports disabled."""
    proto = protocol.strip().lower() or DEFAULT_TENT_PROTOCOL
    hp_tcp: dict[str, Any] = {"enable": proto == "hp_tcp"}
    if proto == "hp_tcp" and connections > 0:
        hp_tcp["connections_per_peer"] = int(connections)
    transports: dict[str, Any] = {
        "tpu": {"enable": bool(tpu_enable)},
        "tcp": {"enable": proto == "tcp"},
        "hp_tcp": hp_tcp,
        "rdma": {"enable": proto == "rdma"},
        "shm": {"enable": False},
        "io_uring": {"enable": False},
    }
    if proto not in ("tcp", "hp_tcp", "rdma"):
        transports[proto] = {"enable": True}

    config: dict[str, Any] = {"transports": transports}
    if host_ip.strip():
        config["rpc_server_hostname"] = host_ip.strip()
    if extra_config:
        for k, v in extra_config.items():
            if k == "transports" and isinstance(v, Mapping):
                for tk, tv in v.items():
                    cur = transports.get(tk)
                    transports[tk] = (
                        {**cur, **tv}
                        if isinstance(tv, Mapping) and isinstance(cur, dict)
                        else tv
                    )
            else:
                config[k] = v
    return config


def configure_tent_tpu_env(
    protocol: str = DEFAULT_TENT_PROTOCOL,
    connections: int = 0,
    host_ip: str = "",
    *,
    tpu_enable: bool = True,
    extra_tent_config: Mapping[str, Any] | None = None,
    tent_config: CommonTentConfig | None = None,
) -> str:
    global _AUTO_CONFIGURED_TENT_CONF
    if tent_config is not None:
        protocol = tent_config.protocol
        connections = tent_config.tent_connections
        host_ip = tent_config.host_ip
        extra_tent_config = tent_config.tent_extra_config
    os.environ["MC_USE_TENT"] = "1"
    os.environ["MC_STORE_MEMCPY"] = "0"
    existing = tpu_envs.MC_TENT_CONF
    if existing and (existing != _AUTO_CONFIGURED_TENT_CONF or not tpu_enable):
        return existing
    conf_json = json.dumps(
        build_tent_tpu_config(
            protocol=protocol,
            connections=connections,
            host_ip=host_ip,
            tpu_enable=tpu_enable,
            extra_config=extra_tent_config,
        )
    )
    os.environ["MC_TENT_CONF"] = conf_json
    _AUTO_CONFIGURED_TENT_CONF = conf_json
    return conf_json


def resolve_torch_mooncake_provider() -> Any:
    try:
        from tpu_sync.solutions.mooncake.torch import mooncake_provider
    except ImportError as exc:
        raise ImportError(
            "Mooncake TPU connectors require "
            "`tpu_sync.solutions.mooncake.torch.mooncake_provider`."
        ) from exc
    return mooncake_provider


def import_mooncake_tpu() -> Any:
    try:
        from mooncake import tpu as mc_tpu
    except ImportError as exc:
        raise ImportError(
            "Mooncake TPU connectors require `mooncake.tpu` "
            "(Mooncake built with `-DUSE_TENT=ON -DUSE_TPU=ON`)."
        ) from exc
    return mc_tpu


def export_tpu_kv_pools(
    pool_tensors: Sequence[torch.Tensor],
    *,
    provider: Any = None,
    mc_tpu_module: Any = None,
) -> list[Any]:
    """Export TPU KV pools before creating TransferEngine or MooncakeStore."""
    mc_tpu = mc_tpu_module if mc_tpu_module is not None else import_mooncake_tpu()
    buf_provider = (
        provider if provider is not None else resolve_torch_mooncake_provider()
    )
    per_pool = mc_tpu.prepare(list(pool_tensors), provider=buf_provider)
    if len(per_pool) != len(pool_tensors) or any(len(g) != 1 for g in per_pool):
        flat = [s for g in per_pool for s in g]
        if flat:
            mc_tpu.unregister(flat)
        if len(per_pool) != len(pool_tensors):
            raise RuntimeError(
                f"mooncake.tpu.prepare returned {len(per_pool)} pool entries "
                f"for {len(pool_tensors)} KV pool tensors"
            )
        bad_idx, bad_len = next(
            (i, len(g)) for i, g in enumerate(per_pool) if len(g) != 1
        )
        raise RuntimeError(
            f"Expected 1 local TPU shard for KV pool {bad_idx}, got {bad_len}"
        )
    return [g[0] for g in per_pool]


def unregister_tpu_kv_pools(
    shards: Sequence[Any], *, mc_tpu_module: Any = None
) -> None:
    if shards:
        (
            mc_tpu_module if mc_tpu_module is not None else import_mooncake_tpu()
        ).unregister(list(shards))


@dataclass
class _SharedTpuPoolExport:
    shards: list[Any]
    refcount: int = 1


_SHARED_EXPORT_LOCK = threading.Lock()
_SHARED_EXPORTS: dict[tuple[Any, ...], _SharedTpuPoolExport] = {}
_SHARD_TO_EXPORT_KEY: dict[tuple[int, tuple[int, ...]], tuple[Any, ...]] = {}


def acquire_tpu_kv_pools(
    pool_tensors: Sequence[torch.Tensor],
    *,
    provider: Any = None,
    mc_tpu_module: Any = None,
) -> list[Any]:
    """Export TPU KV pools once per storage set (refcounted for MultiConnector)."""
    mc_tpu = mc_tpu_module if mc_tpu_module is not None else import_mooncake_tpu()
    buf_provider = (
        provider if provider is not None else resolve_torch_mooncake_provider()
    )
    sig = tuple(
        (t.untyped_storage().data_ptr(), t.untyped_storage().nbytes())
        for t in pool_tensors
    )
    key = (id(mc_tpu), id(buf_provider), sig)
    with _SHARED_EXPORT_LOCK:
        if (entry := _SHARED_EXPORTS.get(key)) is not None:
            entry.refcount += 1
            return list(entry.shards)
        shards = export_tpu_kv_pools(
            pool_tensors, provider=buf_provider, mc_tpu_module=mc_tpu
        )
        _SHARED_EXPORTS[key] = _SharedTpuPoolExport(shards=list(shards))
        _SHARD_TO_EXPORT_KEY[(id(mc_tpu), tuple(id(s) for s in shards))] = key
        return shards


def release_tpu_kv_pools(shards: Sequence[Any], *, mc_tpu_module: Any = None) -> None:
    if not shards:
        return
    mc_tpu = mc_tpu_module if mc_tpu_module is not None else import_mooncake_tpu()
    shard_sig = (id(mc_tpu), tuple(id(s) for s in shards))
    to_unregister: list[Any] | None = None
    with _SHARED_EXPORT_LOCK:
        key = _SHARD_TO_EXPORT_KEY.get(shard_sig)
        if key is None or (entry := _SHARED_EXPORTS.get(key)) is None:
            _SHARD_TO_EXPORT_KEY.pop(shard_sig, None)
            to_unregister = list(shards)
        else:
            entry.refcount -= 1
            if entry.refcount <= 0:
                _SHARED_EXPORTS.pop(key, None)
                _SHARD_TO_EXPORT_KEY.pop(shard_sig, None)
                to_unregister = list(entry.shards)
    if to_unregister:
        unregister_tpu_kv_pools(to_unregister, mc_tpu_module=mc_tpu)


def enqueue_pool_writes(pool_tensors: list[torch.Tensor]) -> None:
    from torch_tpu._internal import sync

    sync.synchronize(pool_tensors, wait=False)


def record_fence_event() -> Any:
    event = torch.tpu.Event()
    event.record()
    return event


def event_is_retired(event: Any) -> bool:
    if not event.query():
        return False
    event.synchronize()
    return True


def synchronize_fence_event(event: Any) -> None:
    event.synchronize()
