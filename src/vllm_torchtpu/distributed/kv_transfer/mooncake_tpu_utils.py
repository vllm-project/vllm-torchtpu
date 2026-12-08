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
"""Shared TorchTPU <-> Mooncake TENT buffer bridge and transfer utilities.

Both `TPUMooncakeOffloadingConnector` (MooncakeDistributedStore) and
`TPUMooncakeConnector` (direct P2P TransferEngine) register TorchTPU unified
block pool (UBP) storages with Mooncake TENT through `mooncake.tpu` and
`tpu_sync.solutions.mooncake.torch.mooncake_provider`.

Key invariants enforced here:
- Every exported tensor is a contiguous `int8` view starting at storage offset 0
  and spanning the full underlying storage (required by `mooncake_provider`).
- Each logical block page is 32-byte aligned (required by TPU DMA).
- `mooncake.tpu.prepare(...)` runs BEFORE initializing `TransferEngine` or
  `MooncakeDistributedStore`, because TENT reads TPU topology once at engine
  construction time.
- Consecutive `(remote_block_id, local_block_id)` pairs are coalesced into
  contiguous spans to avoid small-transfer overhead on TPU DMA and HP-TCP.
"""

from __future__ import annotations

import json
import os
import threading
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import torch

from vllm_torchtpu import envs as tpu_envs
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

# TPU DMA requires 32-byte-aligned device offsets (see tpu-sync mooncake_provider.h).
TPU_DMA_ALIGN_BYTES = 32

# Tracks the last MC_TENT_CONF written by configure_tent_tpu_env() so we can
# preserve operator-supplied configs while still allowing an in-process worker
# to upgrade a metadata-only scheduler config (`tpu.enable=False`) to TPU mode.
_AUTO_CONFIGURED_TENT_CONF: str | None = None


def resolve_local_host_ip(explicit_host: str = "") -> str:
    """Return an explicit local host/IP or resolve this node's reachable IP."""
    cleaned = explicit_host.strip()
    if cleaned:
        return cleaned
    from vllm.utils.network_utils import get_ip

    return str(get_ip())


@dataclass(frozen=True)
class TpuKvPool:
    """One deduplicated TPU KV pool storage.

    - `tensor`: `(num_blocks, page_size_bytes)` `int8` byte view aliasing the
      underlying storage.
    - `export_tensor`: layout-preserving full-storage contiguous tensor
      starting at offset 0 whose leading dimension matches the base TPU XLA
      buffer (required by `tpu_sync`'s `mooncake_provider.export_tensor` when
      physical kernel blocks outnumber logical scheduler blocks, e.g. Qwen3.5
      UBP `(512, 2, 64, 4, 256)` with `num_blocks=128`).
    """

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
    """Return a layout-preserving full-storage contiguous tensor backing `tensor`.

    Prefers `tensor._base` when available so even reshaped or sliced views
    recover the exact base XLA allocation shape whose leading dimension
    matches `tpu_sync`'s `UnpackTorchTensor` check.
    """
    base = getattr(tensor, "_base", None)
    if isinstance(base, torch.Tensor) and _is_full_storage_contiguous(
        base, storage_bytes
    ):
        return base
    if _is_full_storage_contiguous(tensor, storage_bytes):
        return tensor
    return None


# DSv4 compressor state layers alias their compressed-KV layer entry; for CSA
# layers that entry is a `(nope, rope)` tuple, but compressor state rows are
# written through the primary NoPE array (`[0]`) only.
_DSV4_STATE_CACHE_SUFFIX = ".compressor.state_cache"


def _iter_layer_tensors(
    layer_name: str,
    layer_cache: torch.Tensor | Sequence[torch.Tensor | None] | None,
    *,
    state_primary_only: bool = False,
) -> tuple[torch.Tensor, ...]:
    """Flatten a single `kv_caches` entry (bare tensor or list/tuple view).

    Handles `None` entries gracefully and, when `state_primary_only=True`,
    skips companion RoPE arrays on DSv4 `.compressor.state_cache` tuples so
    state-group transfers copy only the primary array holding state rows.
    """
    if layer_cache is None:
        return ()
    if isinstance(layer_cache, torch.Tensor):
        return (layer_cache,)
    tensors = tuple(t for t in layer_cache if t is not None)
    if (
        state_primary_only
        and layer_name.endswith(_DSV4_STATE_CACHE_SUFFIX)
        and isinstance(layer_cache, tuple)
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
    """Deduplicate TPU KV cache storages into zero-copy `(num_blocks, page_bytes)`
    `int8` views while preserving each storage's layout-preserving base tensor
    for `mooncake_provider` export.

    Supports single-tensor attention layers, split MLA `(nope, rope)` pairs plus
    indexer caches (e.g. GLM-5.2), and list/tuple/overlaid state views (hybrid
    Mamba / DeepSeek-V4 layouts) sharing unified or overlaid block pool storages.
    """
    if num_blocks <= 0:
        raise ValueError(f"num_blocks must be positive, got {num_blocks}")
    if align_bytes <= 0:
        raise ValueError(f"align_bytes must be positive, got {align_bytes}")

    pool_storages: dict[
        int, tuple[torch.UntypedStorage, torch.device, torch.Tensor | None]
    ] = {}
    for layer_name, layer_kv_cache in kv_caches.items():
        for tensor in _iter_layer_tensors(layer_name, layer_kv_cache):
            storage = tensor.untyped_storage()
            ptr = storage.data_ptr()
            candidate = _resolve_full_storage_tensor(tensor, storage.nbytes())
            existing = pool_storages.get(ptr)
            if existing is None:
                pool_storages[ptr] = (storage, tensor.device, candidate)
            elif candidate is not None:
                cur_export = existing[2]
                if cur_export is None or (
                    getattr(cur_export, "_base", None) is not None
                    and getattr(candidate, "_base", None) is None
                ):
                    pool_storages[ptr] = (existing[0], existing[1], candidate)

    if not pool_storages:
        raise ValueError("kv_caches contains no backing storages to register")

    pools: list[TpuKvPool] = []
    for storage, device, backing_tensor in pool_storages.values():
        storage_bytes = storage.nbytes()
        if storage_bytes == 0 or storage_bytes % num_blocks != 0:
            raise ValueError(
                "KV pool storage must hold whole scheduler blocks: "
                f"storage_bytes={storage_bytes}, num_blocks={num_blocks}"
            )
        page_size_bytes = storage_bytes // num_blocks
        if page_size_bytes % align_bytes != 0:
            raise ValueError(
                "Mooncake TPU DMA requires block page sizes to be multiples of "
                f"{align_bytes} bytes, got page_size_bytes={page_size_bytes}"
            )
        int8_view = (
            torch.empty(0, dtype=torch.int8, device=device)
            .set_(storage)
            .view(num_blocks, page_size_bytes)
        )
        export_tensor = backing_tensor if backing_tensor is not None else int8_view
        pools.append(
            TpuKvPool(
                tensor=int8_view,
                page_size_bytes=page_size_bytes,
                export_tensor=export_tensor,
            )
        )

    return pools


def build_group_pool_indices(
    kv_caches: Mapping[str, torch.Tensor | Sequence[torch.Tensor]],
    kv_cache_config: Any,
    pools: Sequence[TpuKvPool],
) -> dict[int, list[int]]:
    """Map each KV cache group ID to the sorted unique indices in `pools`
    backing that group's layers.

    On TPU unified block pools (UBP) for hybrid Attention+Mamba models,
    full-attention layers share a subset of the UBP storages while Mamba
    layers span all storages. Scoping transfers to each group's own pools
    avoids copying unowned pool storages for attention-only blocks.
    """
    ptr_to_idx = {
        pool.tensor.untyped_storage().data_ptr(): idx for idx, pool in enumerate(pools)
    }
    all_indices = list(range(len(pools)))
    groups = getattr(kv_cache_config, "kv_cache_groups", None)
    if not groups:
        return {0: all_indices}

    mapping: dict[int, list[int]] = {}
    for gid, group in enumerate(groups):
        matched: set[int] = set()
        for layer_name in getattr(group, "layer_names", ()):
            layer_cache = kv_caches.get(layer_name)
            for tensor in _iter_layer_tensors(
                layer_name, layer_cache, state_primary_only=True
            ):
                idx = ptr_to_idx.get(tensor.untyped_storage().data_ptr())
                if idx is not None:
                    matched.add(idx)
        mapping[gid] = sorted(matched) if matched else list(all_indices)
    return mapping


def coalesce_block_pairs(
    src_block_ids: Sequence[int],
    dst_block_ids: Sequence[int],
) -> list[tuple[int, int, int]]:
    """Merge consecutive `(src, dst)` block pairs into `(src_start, dst_start, count)`
    runs so Mooncake issues fewer, larger transfers."""
    if len(src_block_ids) != len(dst_block_ids):
        raise ValueError(
            "src_block_ids and dst_block_ids must have equal length, got "
            f"{len(src_block_ids)} and {len(dst_block_ids)}"
        )
    if not src_block_ids:
        return []

    runs: list[tuple[int, int, int]] = []
    run_src = int(src_block_ids[0])
    run_dst = int(dst_block_ids[0])
    run_len = 1
    for raw_src, raw_dst in zip(src_block_ids[1:], dst_block_ids[1:]):
        src_id = int(raw_src)
        dst_id = int(raw_dst)
        if src_id == run_src + run_len and dst_id == run_dst + run_len:
            run_len += 1
        else:
            runs.append((run_src, run_dst, run_len))
            run_src = src_id
            run_dst = dst_id
            run_len = 1
    runs.append((run_src, run_dst, run_len))
    return runs


def build_p2p_transfer_plan(
    local_pool_addrs: Sequence[int],
    remote_pool_addrs: Sequence[int],
    page_sizes: Sequence[int],
    local_block_ids: Sequence[int],
    remote_block_ids: Sequence[int],
) -> tuple[list[int], list[int], list[int]]:
    """Build coalesced `(local_addrs, remote_addrs, lengths)` vectors for
    `TransferEngine.batch_transfer_sync_read` across all registered KV pools."""
    if not (len(local_pool_addrs) == len(remote_pool_addrs) == len(page_sizes)):
        raise ValueError(
            "Mismatched KV pool metadata lengths: "
            f"local={len(local_pool_addrs)}, "
            f"remote={len(remote_pool_addrs)}, "
            f"page_sizes={len(page_sizes)}"
        )
    runs = coalesce_block_pairs(remote_block_ids, local_block_ids)
    local_ptrs: list[int] = []
    remote_ptrs: list[int] = []
    lengths: list[int] = []
    for local_base, remote_base, page_size in zip(
        local_pool_addrs, remote_pool_addrs, page_sizes
    ):
        for remote_start, local_start, count in runs:
            local_ptrs.append(int(local_base) + local_start * int(page_size))
            remote_ptrs.append(int(remote_base) + remote_start * int(page_size))
            lengths.append(count * int(page_size))
    return local_ptrs, remote_ptrs, lengths


def build_store_block_buffers(
    shard_addrs: Sequence[int],
    page_sizes: Sequence[int],
    block_ids: Sequence[int],
) -> tuple[list[list[int]], list[list[int]]]:
    """Build `(all_buffer_ptrs, all_sizes)` for MooncakeDistributedStore
    `batch_put_from_multi_buffers` / `batch_get_into_multi_buffers`."""
    if len(shard_addrs) != len(page_sizes):
        raise ValueError(
            "shard_addrs and page_sizes must have equal length, got "
            f"{len(shard_addrs)} and {len(page_sizes)}"
        )
    all_ptrs: list[list[int]] = []
    all_sizes: list[list[int]] = []
    int_sizes = [int(sz) for sz in page_sizes]
    int_bases = [int(addr) for addr in shard_addrs]
    for raw_bid in block_ids:
        bid = int(raw_bid)
        all_ptrs.append([base + bid * size for base, size in zip(int_bases, int_sizes)])
        all_sizes.append(list(int_sizes))
    return all_ptrs, all_sizes


def store_protocol_for_tent(tent_protocol: str) -> str:
    """Return the protocol string accepted by `MooncakeDistributedStore.setup`.

    `MooncakeDistributedStore` validates its setup protocol string against
    host-segment protocols (`"tcp"`, `"rdma"`, ...), while TENT selects
    `hp_tcp` from `MC_TENT_CONF`.
    """
    normalized = tent_protocol.strip().lower()
    if normalized == "hp_tcp":
        return "tcp"
    return normalized or "tcp"


def build_tent_tpu_config(
    protocol: str = "hp_tcp",
    connections: int = 0,
    host_ip: str = "",
    *,
    tpu_enable: bool = True,
    extra_config: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Construct the JSON object for `MC_TENT_CONF` for Mooncake TENT.

    Explicitly disables conflicting transports (`tcp` vs `hp_tcp`, plus unused
    `rdma`/`shm`/`io_uring`) because TENT enables `tcp` by default and rejects
    configurations where both `tcp` and `hp_tcp` are enabled simultaneously.
    """
    proto = protocol.strip().lower() or "hp_tcp"
    hp_tcp_cfg: dict[str, Any] = {"enable": proto == "hp_tcp"}
    if proto == "hp_tcp" and connections > 0:
        hp_tcp_cfg["connections_per_peer"] = int(connections)

    transports: dict[str, Any] = {
        "tpu": {"enable": bool(tpu_enable)},
        "tcp": {"enable": proto == "tcp"},
        "hp_tcp": hp_tcp_cfg,
        "rdma": {"enable": proto == "rdma"},
        "shm": {"enable": False},
        "io_uring": {"enable": False},
    }
    if proto not in ("tcp", "hp_tcp", "rdma"):
        transports[proto] = {"enable": True}

    config: dict[str, Any] = {"transports": transports}
    cleaned_host = host_ip.strip()
    if cleaned_host:
        config["rpc_server_hostname"] = cleaned_host

    if extra_config:
        for key, value in extra_config.items():
            if key == "transports" and isinstance(value, Mapping):
                for t_name, t_val in value.items():
                    if isinstance(t_val, Mapping) and isinstance(
                        transports.get(t_name), dict
                    ):
                        transports[t_name] = {**transports[t_name], **t_val}
                    else:
                        transports[t_name] = t_val
            else:
                config[key] = value
    return config


def configure_tent_tpu_env(
    protocol: str = "hp_tcp",
    connections: int = 0,
    host_ip: str = "",
    *,
    tpu_enable: bool = True,
    extra_tent_config: Mapping[str, Any] | None = None,
) -> str:
    """Export Mooncake TENT TPU environment variables before engine/store init.

    Preserves an operator-supplied `MC_TENT_CONF` when already set. If a prior
    in-process call configured a metadata-only scheduler (`tpu_enable=False`),
    a subsequent worker call with `tpu_enable=True` upgrades the generated
    config to enable the TPU transport.
    """
    global _AUTO_CONFIGURED_TENT_CONF
    os.environ["MC_USE_TENT"] = "1"
    os.environ["MC_STORE_MEMCPY"] = "1" if tpu_envs.TPU_MOONCAKE_STORE_MEMCPY else "0"

    existing_conf = tpu_envs.MC_TENT_CONF
    if existing_conf:
        if existing_conf != _AUTO_CONFIGURED_TENT_CONF:
            return existing_conf
        if not tpu_enable:
            return existing_conf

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
    """Import tpu-sync's TorchTPU buffer provider for Mooncake TENT."""
    try:
        from tpu_sync.solutions.mooncake.torch import mooncake_provider
    except ImportError as exc:
        raise ImportError(
            "Mooncake TPU connectors require tpu-sync's TorchTPU buffer "
            "provider (`tpu_sync.solutions.mooncake.torch.mooncake_provider`). "
            "Install a `tpu-sync-torch` wheel that includes the Mooncake "
            "provider."
        ) from exc
    return mooncake_provider


def _import_mooncake_tpu() -> Any:
    try:
        from mooncake import tpu as mc_tpu
    except ImportError as exc:
        raise ImportError(
            "Mooncake TPU connectors require `mooncake.tpu` (Mooncake built "
            "with `-DUSE_TENT=ON -DUSE_TPU=ON`)."
        ) from exc
    return mc_tpu


def export_tpu_kv_pools(
    pool_tensors: Sequence[torch.Tensor],
    *,
    provider: Any = None,
    mc_tpu_module: Any = None,
) -> list[Any]:
    """Export TorchTPU KV pool tensors to Mooncake's TPU PJRT adapter.

    Must be called BEFORE creating `TransferEngine` or `MooncakeDistributedStore`.
    Each pool tensor on a TorchTPU worker rank owns one local TPU shard.
    """
    mc_tpu = mc_tpu_module if mc_tpu_module is not None else _import_mooncake_tpu()
    buf_provider = (
        provider if provider is not None else resolve_torch_mooncake_provider()
    )
    per_pool_shards = mc_tpu.prepare(list(pool_tensors), provider=buf_provider)

    if len(per_pool_shards) != len(pool_tensors):
        flat = [s for group in per_pool_shards for s in group]
        if flat:
            mc_tpu.unregister(flat)
        raise RuntimeError(
            f"mooncake.tpu.prepare returned {len(per_pool_shards)} pool entries "
            f"for {len(pool_tensors)} KV pool tensors"
        )

    shards: list[Any] = []
    for idx, pool_shards in enumerate(per_pool_shards):
        if len(pool_shards) != 1:
            flat = [s for group in per_pool_shards for s in group]
            if flat:
                mc_tpu.unregister(flat)
            raise RuntimeError(
                f"Expected 1 local TPU shard for KV pool {idx}, got {len(pool_shards)}"
            )
        shards.append(pool_shards[0])
    return shards


def unregister_tpu_kv_pools(
    shards: Sequence[Any],
    *,
    mc_tpu_module: Any = None,
) -> None:
    """Unregister TPU shards from Mooncake's TPU adapter on shutdown."""
    if not shards:
        return
    mc_tpu = mc_tpu_module if mc_tpu_module is not None else _import_mooncake_tpu()
    mc_tpu.unregister(list(shards))


@dataclass
class _SharedTpuPoolExport:
    key: tuple[Any, ...]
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
    """Export TorchTPU KV pool tensors once per backing storage set and share
    the resulting TENT shards across coexisting in-process connectors (e.g.
    `TPUMultiConnector([TPUMooncakeConnector, TPUMooncakeOffloadingConnector])`).
    """
    mc_tpu = mc_tpu_module if mc_tpu_module is not None else _import_mooncake_tpu()
    buf_provider = (
        provider if provider is not None else resolve_torch_mooncake_provider()
    )
    storage_sig = tuple(
        (t.untyped_storage().data_ptr(), t.untyped_storage().nbytes())
        for t in pool_tensors
    )
    cache_key = (id(mc_tpu), id(buf_provider), storage_sig)

    with _SHARED_EXPORT_LOCK:
        entry = _SHARED_EXPORTS.get(cache_key)
        if entry is not None:
            entry.refcount += 1
            return list(entry.shards)

        shards = export_tpu_kv_pools(
            pool_tensors,
            provider=buf_provider,
            mc_tpu_module=mc_tpu,
        )
        _SHARED_EXPORTS[cache_key] = _SharedTpuPoolExport(
            key=cache_key, shards=list(shards), refcount=1
        )
        shard_sig = (id(mc_tpu), tuple(id(s) for s in shards))
        _SHARD_TO_EXPORT_KEY[shard_sig] = cache_key
        return shards


def release_tpu_kv_pools(
    shards: Sequence[Any],
    *,
    mc_tpu_module: Any = None,
) -> None:
    """Release a reference acquired via `acquire_tpu_kv_pools`, unregistering
    the underlying TPU shards only when the last in-process owner exits."""
    if not shards:
        return
    mc_tpu = mc_tpu_module if mc_tpu_module is not None else _import_mooncake_tpu()
    shard_sig = (id(mc_tpu), tuple(id(s) for s in shards))
    to_unregister: list[Any] | None = None

    with _SHARED_EXPORT_LOCK:
        cache_key = _SHARD_TO_EXPORT_KEY.get(shard_sig)
        if cache_key is None:
            to_unregister = list(shards)
        else:
            entry = _SHARED_EXPORTS.get(cache_key)
            if entry is None:
                _SHARD_TO_EXPORT_KEY.pop(shard_sig, None)
                to_unregister = list(shards)
            else:
                entry.refcount -= 1
                if entry.refcount <= 0:
                    _SHARED_EXPORTS.pop(cache_key, None)
                    _SHARD_TO_EXPORT_KEY.pop(shard_sig, None)
                    to_unregister = list(entry.shards)

    if to_unregister:
        unregister_tpu_kv_pools(to_unregister, mc_tpu_module=mc_tpu)


def enqueue_pool_writes(pool_tensors: list[torch.Tensor]) -> None:
    """Asynchronously dispatch deferred TorchTPU writes to KV pool buffers."""
    from torch_tpu._internal import sync

    sync.synchronize(pool_tensors, wait=False)


def record_fence_event() -> Any:
    """Record a TPU stream event ordered behind enqueued KV pool writes."""
    event = torch.tpu.Event()
    event.record()
    return event


def event_is_retired(event: Any) -> bool:
    """Poll fence event completion without blocking and surface deferred errors."""
    if not event.query():
        return False
    event.synchronize()
    return True


def synchronize_fence_event(event: Any) -> None:
    """Block until a TPU fence event retires and surface deferred errors."""
    event.synchronize()
