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
"""MooncakeDistributedStore-backed KV cache offloading spec, manager, and worker."""

from __future__ import annotations

import hashlib
import os
import threading
import time
from collections.abc import Callable, Collection, Iterable, Iterator, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from typing import Any

from vllm import envs as vllm_envs
from vllm.config import VllmConfig
from vllm.v1.kv_cache_interface import KVCacheConfig, MambaSpec
from vllm.v1.kv_offload.base import (
    CanonicalKVCaches,
    GPULoadStoreSpec,
    LoadStoreSpec,
    Locality,
    LookupResult,
    OffloadingEvent,
    OffloadingManager,
    OffloadingSpec,
    OffloadingWorker,
    OffloadKey,
    PrepareStoreOutput,
    ReqContext,
    RequestOffloadingContext,
    TransferResult,
    get_offload_block_hash,
    get_offload_group_idx,
)
from vllm.v1.kv_offload.config import OffloadingConfig
from vllm.v1.metrics.cache_hit_source import CacheHitSource

from vllm_torchtpu import envs as tpu_envs
from vllm_torchtpu.distributed.kv_transfer import mooncake_tpu_utils as mc_utils
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

_MIB = 1024 * 1024
_GIB = 1024 * 1024 * 1024
_PAGE_ALIGN_BYTES = 4096
_DEFAULT_GLOBAL_SEGMENT_BYTES = 4096 * _MIB
_DEFAULT_LOCAL_BUFFER_BYTES = 512 * _MIB
_HOST_RAM_WARN_RATIO = 0.85
_REMOTE_MEDIUM = "MOONCAKE"
_MC_OBJECT_ALREADY_EXISTS = -705  # mooncake-store ErrorCode::OBJECT_ALREADY_EXISTS
_STATS_LOG_INTERVAL_S = 10.0
_STATS_LOG_EVERY_OPS = 16
_SIZE_UNITS = (
    ("TIB", 1024**4),
    ("TB", 1024**4),
    ("GIB", 1024**3),
    ("GB", 1024**3),
    ("MIB", 1024**2),
    ("MB", 1024**2),
    ("KIB", 1024),
    ("KB", 1024),
    ("B", 1),
)


def _parse_size_bytes(raw: Any, default_bytes: int) -> int:
    if raw is None or raw == "":
        return default_bytes
    if isinstance(raw, int | float):
        val = int(raw)
    else:
        text = str(raw).strip().upper()
        for suffix, mult in _SIZE_UNITS:
            if text.endswith(suffix):
                val = int(float(text[: -len(suffix)].strip()) * mult)
                break
        else:
            val = int(text)
    if val < 0:
        raise ValueError(f"Size must be non-negative, got {raw!r}")
    return val


def _detect_host_ram_bytes() -> int:
    try:
        pages, page_size = (
            int(os.sysconf("SC_PHYS_PAGES")),
            int(os.sysconf("SC_PAGE_SIZE")),
        )
        return pages * page_size if pages > 0 and page_size > 0 else 0
    except (AttributeError, OSError, ValueError):
        return 0


def _align_down_segment_bytes(size_bytes: int) -> int:
    if size_bytes <= 0:
        return 0
    align = _MIB if size_bytes >= _MIB else _PAGE_ALIGN_BYTES
    return (size_bytes // align) * align


@dataclass(frozen=True, kw_only=True)
class MooncakeOffloadConfig(mc_utils.CommonTentConfig):
    master_server_address: str
    metadata_server: str
    global_segment_size: int
    local_buffer_size: int
    namespace: str


def parse_mooncake_offload_config(
    extra_config: Mapping[str, Any], *, vllm_config: VllmConfig | None = None
) -> MooncakeOffloadConfig:
    master_addr = str(
        extra_config.get("master_server_address")
        or tpu_envs.TPU_MOONCAKE_MASTER_SERVER_ADDRESS
    ).strip()
    metadata_server = str(
        extra_config.get("metadata_server") or tpu_envs.TPU_MOONCAKE_METADATA_SERVER
    ).strip()
    if not master_addr or not metadata_server:
        raise ValueError(
            "TPUMooncakeOffloadingConnector requires `master_server_address` and "
            "`metadata_server` (in kv_connector_extra_config or TPU_MOONCAKE_* env)"
        )

    common = mc_utils.parse_common_tent_config(extra_config)
    topo = mc_utils.resolve_dp_topology(vllm_config)
    raw_global = extra_config.get("global_segment_size")
    raw_host = extra_config.get("host_segment_size")
    has_global = raw_global is not None and raw_global != ""
    has_host = raw_host is not None and raw_host != ""
    if has_global and has_host:
        raise ValueError(
            "Specify only one of 'global_segment_size' (per worker) or "
            "'host_segment_size' (per host) in kv_connector_extra_config."
        )
    if has_host:
        total_bytes = _parse_size_bytes(raw_host, 0)
        global_seg = _align_down_segment_bytes(
            total_bytes // topo.local_workers_per_host
        )
        if total_bytes > 0 and global_seg <= 0:
            raise ValueError(
                f"host_segment_size={raw_host!r} too small for "
                f"{topo.local_workers_per_host} local worker(s)"
            )
    else:
        global_seg = _parse_size_bytes(raw_global, _DEFAULT_GLOBAL_SEGMENT_BYTES)

    if topo.local_workers_per_host > 1 and common.host_ip.count(":") == 1:
        logger.warning(
            "TPUMooncakeOffloadingConnector: local_hostname=%r sets an explicit port "
            "with %d local worker(s) (local_dp=%d); omit ':port' for distinct ports.",
            common.host_ip,
            topo.local_workers_per_host,
            topo.dp_size_local,
        )
    return MooncakeOffloadConfig(
        **asdict(common),
        master_server_address=master_addr,
        metadata_server=metadata_server,
        global_segment_size=global_seg,
        local_buffer_size=_parse_size_bytes(
            extra_config.get("local_buffer_size"), _DEFAULT_LOCAL_BUFFER_BYTES
        ),
        namespace=str(extra_config.get("namespace", "")).strip(),
    )


def _selected_kv_group_ids(
    offloading_config: OffloadingConfig | None, kv_cache_config: KVCacheConfig
) -> list[int]:
    kv_groups = kv_cache_config.kv_cache_groups or ()
    n = len(kv_groups)
    if n == 0:
        return []
    if offloading_config is not None and offloading_config.groups:
        return [
            int(g.group_id)
            for g in offloading_config.groups
            if 0 <= int(g.group_id) < n
        ]
    if hasattr(kv_cache_config, "prefix_cacheable_group_ids"):
        if hasattr(kv_cache_config, "hisparse_host_num_blocks"):
            from vllm.distributed.kv_transfer.kv_connector.v1.offloading import (
                config as offload_cfg_mod,
            )

            selected = offload_cfg_mod.get_offloading_group_ids(kv_cache_config)
        else:
            selected = kv_cache_config.prefix_cacheable_group_ids
        return [int(gid) for gid in selected if 0 <= int(gid) < n]
    return [
        gid
        for gid, g in enumerate(kv_groups)
        if bool(getattr(g.kv_cache_spec, "prefix_cacheable", True))
    ]


def _describe_spec_kv_dtype(spec: Any) -> str | None:
    leaf = mc_utils.unwrap_representative_spec(spec)
    if leaf is None:
        return None
    parts: list[str] = []
    if s := getattr(leaf, "cache_dtype_str", None):
        parts.append(str(s))
    if (dt := getattr(leaf, "dtype", None)) is not None:
        parts.append(str(dt))
    elif dts := getattr(leaf, "dtypes", None):
        parts.append("+".join(str(d) for d in dts))
    if (qm := getattr(leaf, "kv_quant_mode", None)) is not None:
        qname = getattr(qm, "name", str(qm))
        if qname and qname != "NONE":
            parts.append(str(qname).lower())
    return "/".join(parts) if parts else None


def _resolve_key_prefix_tags(
    vllm_config: VllmConfig,
    *,
    offloading_config: OffloadingConfig | None,
    kv_cache_config: KVCacheConfig | None,
    pcp: int,
    dcp: int,
) -> tuple[str, str]:
    """Derive `(kv_dtype_tag, block_size_tag)` from shared KV specs/groups so
    worker-only `cache_dtype` mutations (e.g. `fp8_ds_mla`) and EngineCore-only
    `block_size` mutations never split Mooncake Store key prefixes."""
    cp_size = max(1, pcp) * max(1, dcp)
    kv_groups = (
        kv_cache_config.kv_cache_groups
        if kv_cache_config is not None and kv_cache_config.kv_cache_groups
        else ()
    )
    selected_ids = (
        _selected_kv_group_ids(offloading_config, kv_cache_config)
        if kv_cache_config is not None and kv_groups
        else []
    )

    group_dtypes = [
        (gid, desc)
        for gid in selected_ids
        if (desc := _describe_spec_kv_dtype(kv_groups[gid].kv_cache_spec)) is not None
    ]
    if not group_dtypes:
        kv_tag = str(vllm_config.cache_config.cache_dtype)
    elif len(group_dtypes) == 1 and group_dtypes[0][0] == 0:
        kv_tag = group_dtypes[0][1]
    else:
        kv_tag = ",".join(f"{gid}:{desc}" for gid, desc in group_dtypes)

    if offloading_config is not None and offloading_config.groups:
        group_bs = [
            (int(g.group_id), int(g.tokens_per_block)) for g in offloading_config.groups
        ]
    else:
        group_bs = []
        for gid in selected_ids:
            spec = kv_groups[gid].kv_cache_spec
            if (bs := getattr(spec, "block_size", None)) is not None:
                scale = max(1, pcp) if isinstance(spec, MambaSpec) else cp_size
                group_bs.append((gid, int(bs) * scale))

    if not group_bs:
        bs_tag = str(int(vllm_config.cache_config.block_size))
    elif len(group_bs) == 1 and group_bs[0][0] == 0:
        tpb = group_bs[0][1]
        bs_tag = str(tpb // cp_size if (cp_size > 1 and tpb % cp_size == 0) else tpb)
    else:
        bs_tag = ",".join(f"{gid}:{tpb}" for gid, tpb in group_bs)
    return kv_tag, bs_tag


def _build_mooncake_key_prefix_and_source(
    vllm_config: VllmConfig,
    *,
    offloading_config: OffloadingConfig | None = None,
    kv_cache_config: KVCacheConfig | None = None,
    namespace: str = "",
    blocks_per_chunk: int = 1,
) -> tuple[str, str]:
    pc, mc, cc = (
        vllm_config.parallel_config,
        vllm_config.model_config,
        vllm_config.cache_config,
    )
    tp, pp = int(pc.tensor_parallel_size), int(pc.pipeline_parallel_size)
    pcp, dcp = (
        int(pc.prefill_context_parallel_size),
        int(pc.decode_context_parallel_size),
    )
    kv_tag, bs_tag = _resolve_key_prefix_tags(
        vllm_config,
        offloading_config=offloading_config,
        kv_cache_config=kv_cache_config,
        pcp=pcp,
        dcp=dcp,
    )
    ubp = tpu_envs.TPU_VLLM_ENABLE_UNIFIED_BLOCK_POOL
    ubp_tag = "auto" if ubp is None else str(int(bool(ubp)))
    src = (
        f"v1|model={mc.model}|dtype={mc.dtype}|kv={kv_tag}|bs={bs_tag}|"
        f"tp={tp}|pp={pp}|pcp={pcp}|dcp={dcp}|"
        f"bm={int(bool(tpu_envs.VLLM_TPU_BLOCK_MAJOR_KV))}|"
        f"layout={vllm_envs.VLLM_KV_CACHE_LAYOUT or ''}|"
        f"mamba={cc.mamba_cache_mode or ''}|"
        f"ubp={ubp_tag}|ns={namespace}"
    )
    if pcp > 1 or dcp > 1:
        src = f"{src}|cpi={int(pc.cp_kv_cache_interleave_size or 1)}"
    if blocks_per_chunk != 1:
        src = f"{src}|bpc={blocks_per_chunk}"
    digest = hashlib.blake2b(src.encode("utf-8"), digest_size=8).hexdigest()
    return f"vllm_tpu_mc:{digest}", src


def build_mooncake_key_prefix(
    vllm_config: VllmConfig,
    *,
    offloading_config: OffloadingConfig | None = None,
    kv_cache_config: KVCacheConfig | None = None,
    namespace: str = "",
    blocks_per_chunk: int = 1,
) -> str:
    """Build deterministic Mooncake Store key prefix (independent of DP rank/size)."""
    return _build_mooncake_key_prefix_and_source(
        vllm_config,
        offloading_config=offloading_config,
        kv_cache_config=kv_cache_config,
        namespace=namespace,
        blocks_per_chunk=blocks_per_chunk,
    )[0]


def format_mooncake_block_key(prefix: str, rank: int, key: OffloadKey) -> str:
    gid = get_offload_group_idx(key)
    return f"{prefix}:r{rank}:g{gid}:{get_offload_block_hash(key).hex()}"


def _resolve_worker_rank(vllm_config: VllmConfig) -> int:
    pc = vllm_config.parallel_config
    tp_size, pcp_size = (
        int(pc.tensor_parallel_size),
        int(pc.prefill_context_parallel_size),
    )
    from vllm.distributed import parallel_state

    if parallel_state.model_parallel_is_initialized():
        tp_rank = int(parallel_state.get_tensor_model_parallel_rank())
        pp_rank = int(parallel_state.get_pp_group().rank_in_group)
    else:
        tp_rank, pp_rank = 0, 0
    pcp_rank = 0
    if pcp_size > 1:
        from vllm_torchtpu.distributed.pcp import get_pcp_rank

        pcp_rank = get_pcp_rank()
    return (pp_rank * pcp_size + pcp_rank) * tp_size + tp_rank


def _create_default_store() -> Any:
    try:
        from mooncake.store import MooncakeDistributedStore
    except ImportError as exc:
        raise ImportError(
            "TPUMooncakeOffloadingConnector requires `mooncake.store` "
            "(Mooncake built with `-DWITH_STORE=ON -DUSE_TENT=ON -DUSE_TPU=ON`)."
        ) from exc
    return MooncakeDistributedStore()


class MooncakeLoadStoreSpec(LoadStoreSpec):
    def __init__(self, keys: list[OffloadKey]):
        self.keys = keys

    def __repr__(self) -> str:
        return f"MooncakeLoadStoreSpec({len(self.keys)} keys)"


def _init_store(
    config: MooncakeOffloadConfig,
    *,
    global_segment_size: int,
    local_buffer_size: int,
    store_factory: Callable[[], Any] | None,
    label: str,
) -> Any:
    store = (store_factory or _create_default_store)()
    rc = store.setup(
        config.host_ip,
        config.metadata_server,
        global_segment_size,
        local_buffer_size,
        mc_utils.store_protocol_for_tent(config.protocol),
        config.device_name,
        config.master_server_address,
    )
    if rc != 0:
        raise RuntimeError(
            f"{label} setup failed (rc={rc}, master={config.master_server_address})"
        )
    return store


class MooncakeOffloadingManager(OffloadingManager):
    """Scheduler-side metadata manager backed by `MooncakeDistributedStore`."""

    def __init__(
        self,
        *,
        config: MooncakeOffloadConfig,
        key_prefix: str,
        num_workers: int,
        enable_kv_cache_events: bool = False,
        key_fingerprint_src: str = "",
        store: Any = None,
        store_factory: Callable[[], Any] | None = None,
    ):
        if num_workers <= 0:
            raise ValueError(f"num_workers must be positive, got {num_workers}")
        self._config = config
        self._key_prefix = key_prefix
        self._key_fingerprint_src = key_fingerprint_src
        self._num_workers = num_workers
        self._enable_kv_cache_events = enable_kv_cache_events
        self._inflight_stores: set[OffloadKey] = set()
        self._pending_events: list[OffloadingEvent] = []
        self._prefetched_exists: dict[OffloadKey, bool] | None = None
        self._lookup_hits = self._lookup_misses = self._lookup_pending = 0
        self._store_prepared_keys = 0
        self._closed = False

        if store is not None:
            self._store = store
        else:
            mc_utils.configure_tent_tpu_env(tent_config=config, tpu_enable=False)
            self._store = _init_store(
                config,
                global_segment_size=0,
                local_buffer_size=0,
                store_factory=store_factory,
                label="MooncakeOffloadingManager",
            )
        logger.info(
            "MooncakeOffloadingManager initialized: key_prefix=%s "
            "num_workers=%d master=%s fingerprint_src=%s",
            self._key_prefix,
            self._num_workers,
            config.master_server_address,
            self._key_fingerprint_src,
        )

    def _all_ranks_exist_batch(
        self, keys: Sequence[OffloadKey]
    ) -> dict[OffloadKey, bool]:
        unique = list(dict.fromkeys(keys))
        if not unique:
            return {}
        flat_keys = [
            format_mooncake_block_key(self._key_prefix, r, k)
            for k in unique
            for r in range(self._num_workers)
        ]
        try:
            raw = self._store.batch_is_exist(flat_keys)
        except Exception as exc:
            logger.warning(
                "MooncakeOffloadingManager batch_is_exist failed (%s); "
                "treating %d key(s) as misses",
                exc,
                len(flat_keys),
            )
            return dict.fromkeys(unique, False)
        if len(raw) != len(flat_keys):
            logger.warning(
                "MooncakeOffloadingManager batch_is_exist length mismatch: "
                "expected %d, got %d",
                len(flat_keys),
                len(raw),
            )
            return dict.fromkeys(unique, False)
        flags = [int(v) == 1 for v in raw]
        stride = self._num_workers
        return {
            k: all(flags[i * stride : (i + 1) * stride]) for i, k in enumerate(unique)
        }

    @contextmanager
    def prefetch_lookup_scope(self, keys: Sequence[OffloadKey]) -> Iterator[None]:
        prev = self._prefetched_exists
        self._prefetched_exists = self._all_ranks_exist_batch(
            [k for k in keys if k not in self._inflight_stores]
        )
        try:
            yield
        finally:
            self._prefetched_exists = prev

    def on_new_request(self, req_context: ReqContext) -> RequestOffloadingContext:
        del req_context
        return RequestOffloadingContext()

    def lookup(self, key: OffloadKey, req_context: ReqContext) -> LookupResult:
        del req_context
        if key in self._inflight_stores:
            self._lookup_pending += 1
            return LookupResult.HIT_PENDING
        if self._prefetched_exists is not None and key in self._prefetched_exists:
            hit = self._prefetched_exists[key]
        else:
            hit = self._all_ranks_exist_batch([key]).get(key, False)
        if hit:
            self._lookup_hits += 1
            return LookupResult.HIT
        self._lookup_misses += 1
        return LookupResult.MISS

    def get_load_source(
        self, key: OffloadKey, req_context: ReqContext
    ) -> CacheHitSource:
        del key, req_context
        return CacheHitSource.HOST

    def prepare_load(
        self, keys: Collection[OffloadKey], req_context: ReqContext
    ) -> LoadStoreSpec:
        del req_context
        return MooncakeLoadStoreSpec(list(keys))

    def prepare_store(
        self, keys: Collection[OffloadKey], req_context: ReqContext
    ) -> PrepareStoreOutput | None:
        del req_context
        candidates = [k for k in keys if k not in self._inflight_stores]
        if not candidates:
            return PrepareStoreOutput([], MooncakeLoadStoreSpec([]), [])
        present = self._all_ranks_exist_batch(candidates)
        to_store = [k for k in candidates if not present.get(k, False)]
        if not to_store:
            return PrepareStoreOutput([], MooncakeLoadStoreSpec([]), [])
        self._inflight_stores.update(to_store)
        self._store_prepared_keys += len(to_store)
        return PrepareStoreOutput(
            keys_to_store=to_store,
            store_spec=MooncakeLoadStoreSpec(to_store),
            evicted_keys=[],
        )

    def get_lookup_stats(self) -> dict[str, int]:
        return {
            "lookup_hits": self._lookup_hits,
            "lookup_misses": self._lookup_misses,
            "lookup_pending": self._lookup_pending,
            "store_prepared_keys": self._store_prepared_keys,
        }

    def complete_store(
        self,
        keys: Collection[OffloadKey],
        req_context: ReqContext,
        success: bool = True,
    ) -> None:
        del req_context
        key_list = list(keys)
        self._inflight_stores.difference_update(key_list)
        if success and self._enable_kv_cache_events and key_list:
            self._pending_events.append(
                OffloadingEvent(
                    keys=key_list,
                    medium=_REMOTE_MEDIUM,
                    removed=False,
                    locality=Locality.REMOTE,
                )
            )

    def take_events(self) -> Iterable[OffloadingEvent]:
        events, self._pending_events = self._pending_events, []
        return events

    def reset_cache(self) -> None:
        self._inflight_stores.clear()
        self._pending_events.clear()
        if callable(fn := getattr(self._store, "remove_all", None)):
            fn()

    def has_pending_work(self) -> bool:
        return bool(self._inflight_stores)

    def shutdown(self) -> None:
        if self._closed:
            return
        self._closed = True
        logger.info(
            "[TPUMooncakeOffloadingManager] shutdown stats: "
            "lookup_hits=%d lookup_misses=%d lookup_pending=%d store_prepared_keys=%d",
            self._lookup_hits,
            self._lookup_misses,
            self._lookup_pending,
            self._store_prepared_keys,
        )
        self._inflight_stores.clear()
        if callable(fn := getattr(self._store, "close", None)):
            fn()


@dataclass
class _PendingFenceStore:
    job_id: int
    keys: list[OffloadKey]
    block_ids: list[int]
    event: Any


@dataclass
class _OffloadWorkerStats:
    stores_ok: int = 0
    stores_fail: int = 0
    store_blocks: int = 0
    store_bytes: int = 0
    store_time_s: float = 0.0
    store_already_exists_keys: int = 0
    loads_ok: int = 0
    loads_fail: int = 0
    load_blocks: int = 0
    load_bytes: int = 0
    load_time_s: float = 0.0

    def to_dict(self, rank: int, dp_rank: int) -> dict[str, int | float]:
        return {"rank": rank, "dp_rank": dp_rank, **asdict(self)}

    @staticmethod
    def format_line(stats: dict[str, int | float], dp_size: int) -> str:
        l_bw = (
            (stats["load_bytes"] / _GIB) / stats["load_time_s"]
            if stats["load_time_s"] > 0
            else 0.0
        )
        s_bw = (
            (stats["store_bytes"] / _GIB) / stats["store_time_s"]
            if stats["store_time_s"] > 0
            else 0.0
        )
        dp_suffix = f" dp={stats['dp_rank']}" if dp_size > 1 else ""
        return (
            f"[TPUMooncakeOffloadingConnector] rank={stats['rank']} stats: "
            f"loads_ok={stats['loads_ok']} loads_fail={stats['loads_fail']} "
            f"load_blocks={stats['load_blocks']} "
            f"load_mib={stats['load_bytes'] / _MIB:.2f} "
            f"load_bw_gbs={l_bw:.2f} stores_ok={stats['stores_ok']} "
            f"stores_fail={stats['stores_fail']} store_blocks={stats['store_blocks']} "
            f"store_mib={stats['store_bytes'] / _MIB:.2f} store_bw_gbs={s_bw:.2f} "
            f"already_exists={stats['store_already_exists_keys']}{dp_suffix}"
        )


class MooncakeStoreOffloadingWorker(OffloadingWorker):
    """Per-rank worker executing fenced async TPU <-> Mooncake Store transfers."""

    def __init__(
        self,
        kv_caches: CanonicalKVCaches,
        *,
        config: MooncakeOffloadConfig,
        key_prefix: str,
        rank: int,
        dp_rank: int = 0,
        dp_size: int = 1,
        blocks_per_chunk: int = 1,
        group_ids: Sequence[int] | None = None,
        key_fingerprint_src: str = "",
        store: Any = None,
        store_factory: Callable[[], Any] | None = None,
        provider: Any = None,
        mc_tpu_module: Any = None,
    ):
        if blocks_per_chunk <= 0:
            raise ValueError(
                f"blocks_per_chunk must be positive, got {blocks_per_chunk}"
            )
        if not kv_caches.tensors:
            raise ValueError("CanonicalKVCaches must contain at least one pool tensor")

        self._config = config
        self._key_prefix = key_prefix
        self._key_fingerprint_src = key_fingerprint_src
        self._rank = rank
        self._dp_rank, self._dp_size = int(dp_rank), max(1, int(dp_size))
        self._blocks_per_chunk = blocks_per_chunk
        self._mc_tpu_module = mc_tpu_module
        self._pool_tensors = [e.tensor for e in kv_caches.tensors]
        self._page_sizes = [int(e.page_size_bytes) for e in kv_caches.tensors]
        self._bytes_per_block = sum(self._page_sizes)

        self._group_pool_indices: dict[int, list[int]] = {}
        if kv_caches.group_data_refs:
            gids = (
                [int(g) for g in group_ids]
                if group_ids is not None
                and len(group_ids) == len(kv_caches.group_data_refs)
                else list(range(len(kv_caches.group_data_refs)))
            )
            for gid, refs in zip(gids, kv_caches.group_data_refs):
                if idxs := list(dict.fromkeys(int(r.tensor_idx) for r in refs)):
                    self._group_pool_indices[gid] = idxs

        mc_utils.configure_tent_tpu_env(tent_config=config, tpu_enable=True)
        # Export TPU pools BEFORE constructing MooncakeDistributedStore.
        self._shards = mc_utils.acquire_tpu_kv_pools(
            self._pool_tensors, provider=provider, mc_tpu_module=mc_tpu_module
        )
        self._shard_addrs = [int(s.fake_addr) for s in self._shards]
        self._group_buffers: dict[int, tuple[list[int], list[int], int]] = {
            gid: (
                [self._shard_addrs[i] for i in idxs],
                [self._page_sizes[i] for i in idxs],
                sum(self._page_sizes[i] for i in idxs),
            )
            for gid, idxs in self._group_pool_indices.items()
        }
        self._registered_addrs: list[int] = []
        self._store: Any = None
        self._closed = False

        try:
            active_store = (
                store
                if store is not None
                else _init_store(
                    config,
                    global_segment_size=config.global_segment_size,
                    local_buffer_size=config.local_buffer_size,
                    store_factory=store_factory,
                    label=f"MooncakeStoreOffloadingWorker rank {rank}",
                )
            )
            self._store = active_store
            for shard in self._shards:
                addr, size = int(shard.fake_addr), int(shard.size)
                if (rc := active_store.register_buffer(addr, size)) != 0:
                    raise RuntimeError(
                        f"Failed to register TPU shard {addr:#x} ({size} B) "
                        f"on rank {rank} (rc={rc})"
                    )
                self._registered_addrs.append(addr)
        except Exception:
            self._cleanup_resources()
            raise

        prefix = (
            f"mc-offload-dp{self._dp_rank}-r{rank}"
            if self._dp_size > 1
            else f"mc-offload-r{rank}"
        )
        self._executor = ThreadPoolExecutor(
            max_workers=config.transfer_threads, thread_name_prefix=prefix
        )
        self._lock = threading.Lock()
        self._pending_fences: dict[int, _PendingFenceStore] = {}
        self._inflight: dict[int, Future[TransferResult]] = {}
        self._completed: list[TransferResult] = []
        self._prerecorded_fences: dict[int, Any] = {}
        self._stats = _OffloadWorkerStats()
        self._last_stats_log = time.monotonic()
        logger.info(
            "MooncakeStoreOffloadingWorker initialized: rank=%d dp=%d/%d "
            "key_prefix=%s pools=%d groups=%s fingerprint_src=%s",
            self._rank,
            self._dp_rank,
            self._dp_size,
            self._key_prefix,
            len(self._shards),
            sorted(self._group_buffers),
            self._key_fingerprint_src,
        )

    def get_transfer_stats(self) -> dict[str, int | float]:
        with self._lock:
            return self._stats.to_dict(self._rank, self._dp_rank)

    def _format_stats_line(self, stats: dict[str, int | float]) -> str:
        return _OffloadWorkerStats.format_line(stats, self._dp_size)

    def _record_transfer_stats(
        self,
        *,
        is_store: bool,
        ok: bool,
        num_blocks: int,
        num_bytes: int,
        elapsed_s: float,
        already_exists_keys: int = 0,
    ) -> None:
        now = time.monotonic()
        should_log = False
        with self._lock:
            s = self._stats
            first = False
            if is_store and ok:
                first = s.stores_ok == 0
                s.stores_ok += 1
                s.store_blocks += num_blocks
                s.store_bytes += num_bytes
                s.store_time_s += elapsed_s
                s.store_already_exists_keys += already_exists_keys
            elif is_store:
                s.stores_fail += 1
            elif ok:
                first = s.loads_ok == 0
                s.loads_ok += 1
                s.load_blocks += num_blocks
                s.load_bytes += num_bytes
                s.load_time_s += elapsed_s
            else:
                s.loads_fail += 1
            total = s.stores_ok + s.stores_fail + s.loads_ok + s.loads_fail
            if (
                first
                or total % _STATS_LOG_EVERY_OPS == 0
                or now - self._last_stats_log >= _STATS_LOG_INTERVAL_S
            ):
                self._last_stats_log = now
                should_log = True
        if should_log:
            logger.info("%s", self._format_stats_line(self.get_transfer_stats()))

    def record_step_store_fence(self, job_ids: Collection[int]) -> None:
        if not job_ids:
            return
        mc_utils.enqueue_pool_writes(self._pool_tensors)
        event = mc_utils.record_fence_event()
        with self._lock:
            for jid in job_ids:
                self._prerecorded_fences[jid] = event

    def _build_chunk_buffers(
        self, keys: list[OffloadKey], block_ids: list[int]
    ) -> tuple[list[str], list[list[int]], list[list[int]], int]:
        if len(block_ids) != len(keys) * self._blocks_per_chunk:
            raise ValueError(
                f"Block count mismatch: got {len(block_ids)} for {len(keys)} keys "
                f"(blocks_per_chunk={self._blocks_per_chunk})"
            )
        store_keys, all_ptrs, all_sizes, total_bytes = [], [], [], 0
        for idx, key in enumerate(keys):
            store_keys.append(
                format_mooncake_block_key(self._key_prefix, self._rank, key)
            )
            chunk = block_ids[
                idx * self._blocks_per_chunk : (idx + 1) * self._blocks_per_chunk
            ]
            if self._group_buffers:
                gid = get_offload_group_idx(key)
                if (gbuf := self._group_buffers.get(gid)) is None:
                    raise ValueError(
                        f"OffloadKey references unregistered group {gid} "
                        f"(registered: {sorted(self._group_buffers)})"
                    )
                addrs, sizes, bpb = gbuf
            else:
                addrs, sizes, bpb = (
                    self._shard_addrs,
                    self._page_sizes,
                    self._bytes_per_block,
                )
            cptrs, csizes = mc_utils.build_store_block_buffers(addrs, sizes, chunk)
            all_ptrs.append([p for per in cptrs for p in per])
            all_sizes.append([s for per in csizes for s in per])
            total_bytes += len(chunk) * bpb
        return store_keys, all_ptrs, all_sizes, total_bytes

    def _run_transfer(
        self,
        job_id: int,
        keys: list[OffloadKey],
        block_ids: list[int],
        *,
        is_store: bool,
    ) -> TransferResult:
        t0 = time.monotonic()
        op = "store" if is_store else "load"
        ok, total_bytes, already = False, 0, 0
        try:
            store_keys, all_ptrs, all_sizes, total_bytes = self._build_chunk_buffers(
                keys, block_ids
            )
            if not store_keys:
                return TransferResult(job_id, True, 0, 0.0)
            rpc = (
                self._store.batch_put_from_multi_buffers
                if is_store
                else self._store.batch_get_into_multi_buffers
            )
            rcs = [int(rc) for rc in rpc(store_keys, all_ptrs, all_sizes)]
            already = (
                sum(1 for rc in rcs if rc == _MC_OBJECT_ALREADY_EXISTS)
                if is_store
                else 0
            )
            ok = len(rcs) == len(store_keys) and (
                all(rc in (0, _MC_OBJECT_ALREADY_EXISTS) for rc in rcs)
                if is_store
                else all(rc >= 0 for rc in rcs)
            )
            if not ok:
                logger.warning(
                    "MooncakeStoreOffloadingWorker rank %d %s job %d failed: rcs=%s",
                    self._rank,
                    op,
                    job_id,
                    rcs,
                )
        except Exception as exc:
            logger.warning(
                "MooncakeStoreOffloadingWorker rank %d %s job %d raised %s",
                self._rank,
                op,
                job_id,
                exc,
            )
        elapsed = time.monotonic() - t0
        self._record_transfer_stats(
            is_store=is_store,
            ok=ok,
            num_blocks=len(block_ids) if ok else 0,
            num_bytes=total_bytes if ok else 0,
            elapsed_s=elapsed,
            already_exists_keys=already,
        )
        return TransferResult(job_id, ok, total_bytes if ok else 0, elapsed)

    def _launch_fenced_store(self, entry: _PendingFenceStore) -> None:
        fut = self._executor.submit(
            self._run_transfer, entry.job_id, entry.keys, entry.block_ids, is_store=True
        )
        with self._lock:
            self._inflight[entry.job_id] = fut

    def _poll_fences(self) -> None:
        with self._lock:
            pending = list(self._pending_fences.values())
        retired = [e for e in pending if mc_utils.event_is_retired(e.event)]
        if not retired:
            return
        with self._lock:
            to_launch = [e for e in retired if self._pending_fences.pop(e.job_id, None)]
        for entry in to_launch:
            self._launch_fenced_store(entry)

    def submit_store(
        self, job_id: int, src_spec: GPULoadStoreSpec, dst_spec: LoadStoreSpec
    ) -> bool:
        assert isinstance(dst_spec, MooncakeLoadStoreSpec)
        block_ids = [int(b) for b in src_spec.block_ids.tolist()]
        with self._lock:
            event = self._prerecorded_fences.pop(job_id, None)
        if event is None:
            mc_utils.enqueue_pool_writes(self._pool_tensors)
            event = mc_utils.record_fence_event()
        entry = _PendingFenceStore(job_id, list(dst_spec.keys), block_ids, event)
        if mc_utils.event_is_retired(event):
            self._launch_fenced_store(entry)
        else:
            with self._lock:
                self._pending_fences[job_id] = entry
        return True

    def submit_load(
        self,
        job_id: int,
        src_spec: LoadStoreSpec,
        dst_spec: GPULoadStoreSpec,
        expedited: bool = False,
    ) -> bool:
        del expedited
        assert isinstance(src_spec, MooncakeLoadStoreSpec)
        fut = self._executor.submit(
            self._run_transfer,
            job_id,
            list(src_spec.keys),
            [int(b) for b in dst_spec.block_ids.tolist()],
            is_store=False,
        )
        with self._lock:
            self._inflight[job_id] = fut
        return True

    def get_finished(self) -> list[TransferResult]:
        self._poll_fences()
        with self._lock:
            finished = list(self._completed)
            self._completed.clear()
            done_futs = [
                self._inflight.pop(jid)
                for jid in [j for j, f in self._inflight.items() if f.done()]
            ]
        finished.extend(fut.result() for fut in done_futs)
        return finished

    def wait(self, job_ids: set[int]) -> None:
        if not job_ids:
            return
        with self._lock:
            to_fence = [e for j in job_ids if (e := self._pending_fences.pop(j, None))]
        for entry in to_fence:
            mc_utils.synchronize_fence_event(entry.event)
            self._launch_fenced_store(entry)
        with self._lock:
            futs = [f for j in job_ids if (f := self._inflight.pop(j, None))]
        for fut in futs:
            res = fut.result()
            with self._lock:
                self._completed.append(res)

    def _cleanup_resources(self) -> None:
        if self._store is not None:
            for addr in self._registered_addrs:
                try:
                    self._store.unregister_buffer(addr)
                except Exception as exc:
                    logger.warning("Failed to unregister buffer %#x: %s", addr, exc)
            self._registered_addrs.clear()
            if callable(fn := getattr(self._store, "close", None)):
                try:
                    fn()
                except Exception as exc:
                    logger.warning("Failed to close MooncakeDistributedStore: %s", exc)
            self._store = None
        if self._shards:
            try:
                mc_utils.release_tpu_kv_pools(
                    self._shards, mc_tpu_module=self._mc_tpu_module
                )
            except Exception as exc:
                logger.warning("Failed to unregister Mooncake TPU shards: %s", exc)
            self._shards = []

    def shutdown(self) -> None:
        if self._closed:
            return
        self._closed = True
        with self._lock:
            self._pending_fences.clear()
            self._prerecorded_fences.clear()
            inflight = list(self._inflight.values())
            self._inflight.clear()
        for fut in inflight:
            try:
                fut.result(timeout=tpu_envs.VLLM_TPU_OFFLOAD_WAIT_TIMEOUT_S)
            except Exception as exc:
                logger.warning("Mooncake transfer failed during shutdown: %s", exc)
        self._executor.shutdown(wait=True)
        logger.info("%s (shutdown)", self._format_stats_line(self.get_transfer_stats()))
        self._cleanup_resources()


class TPUMooncakeStoreOffloadingSpec(OffloadingSpec):
    """OffloadingSpec wiring `MooncakeOffloadingManager` and per-rank workers."""

    def __init__(
        self,
        config: OffloadingConfig,
        vllm_config: VllmConfig,
        kv_cache_config: KVCacheConfig,
        *,
        manager_store: Any = None,
        store_factory: Callable[[], Any] | None = None,
        provider: Any = None,
        mc_tpu_module: Any = None,
    ):
        super().__init__(config)
        self.vllm_config = vllm_config
        self.kv_cache_config = kv_cache_config
        self._dp_topology = mc_utils.resolve_dp_topology(vllm_config)
        self.mc_config = parse_mooncake_offload_config(
            self.extra_config, vllm_config=vllm_config
        )
        self.key_prefix, self.key_fingerprint_src = (
            _build_mooncake_key_prefix_and_source(
                vllm_config,
                offloading_config=config,
                kv_cache_config=kv_cache_config,
                namespace=self.mc_config.namespace,
                blocks_per_chunk=self.blocks_per_chunk,
            )
        )
        # Key rank grid is (pp, pcp, tp) only so DP replicas share identical shard keys.
        p = config.parallel
        engine_workers = int(p.pp_size) * int(p.pcp_size) * int(p.tp_size)
        if engine_workers > 0 and int(p.world_size) != engine_workers:
            logger.warning(
                "TPUMooncakeOffloadingConnector: world_size=%d != "
                "pp(%d)*pcp(%d)*tp(%d)=%d; probing %d shard rank(s) for "
                "cross-DP key sharing.",
                p.world_size,
                p.pp_size,
                p.pcp_size,
                p.tp_size,
                engine_workers,
                engine_workers,
            )
        self.num_workers = engine_workers if engine_workers > 0 else int(p.world_size)
        self._log_host_ram_budget()
        self._manager_store = manager_store
        self._store_factory = store_factory
        self._provider = provider
        self._mc_tpu_module = mc_tpu_module

    def _log_host_ram_budget(self) -> None:
        topo = self._dp_topology
        seg, buf = self.mc_config.global_segment_size, self.mc_config.local_buffer_size
        agg = topo.local_workers_per_host * (seg + buf)
        if topo.dp_size_local > 1 or self.extra_config.get("host_segment_size"):
            logger.info(
                "TPUMooncakeOffloadingConnector host DRAM budget: segment=%.2f GiB, "
                "buffer=%.2f GiB, local_workers=%d (local_dp=%d), aggregate=%.2f GiB",
                seg / _GIB,
                buf / _GIB,
                topo.local_workers_per_host,
                topo.dp_size_local,
                agg / _GIB,
            )
        host_ram = _detect_host_ram_bytes()
        if host_ram > 0 and agg > int(host_ram * _HOST_RAM_WARN_RATIO):
            logger.warning(
                "TPUMooncakeOffloadingConnector: aggregate host DRAM (%.2f GiB) "
                "exceeds %.0f%% of host RAM (%.2f GiB); lower 'host_segment_size' or "
                "'global_segment_size'.",
                agg / _GIB,
                _HOST_RAM_WARN_RATIO * 100,
                host_ram / _GIB,
            )

    def get_manager(self) -> OffloadingManager:
        return MooncakeOffloadingManager(
            config=self.mc_config,
            key_prefix=self.key_prefix,
            num_workers=self.num_workers,
            enable_kv_cache_events=self.kv_events_config.enable_kv_cache_events,
            key_fingerprint_src=self.key_fingerprint_src,
            store=self._manager_store,
            store_factory=self._store_factory,
        )

    def get_worker(self, kv_caches: CanonicalKVCaches) -> OffloadingWorker:
        return MooncakeStoreOffloadingWorker(
            kv_caches,
            config=self.mc_config,
            key_prefix=self.key_prefix,
            rank=_resolve_worker_rank(self.vllm_config),
            dp_rank=self._dp_topology.dp_rank,
            dp_size=self._dp_topology.dp_size,
            blocks_per_chunk=self.blocks_per_chunk,
            group_ids=tuple(g.group_id for g in self.config.groups),
            key_fingerprint_src=self.key_fingerprint_src,
            store_factory=self._store_factory,
            provider=self._provider,
            mc_tpu_module=self._mc_tpu_module,
        )
