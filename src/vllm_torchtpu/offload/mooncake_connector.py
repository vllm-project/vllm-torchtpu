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
"""TPU KV cache offloading connector backed by `MooncakeDistributedStore`."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Any

import torch
from vllm.config import VllmConfig
from vllm.distributed.kv_transfer.kv_connector.v1 import KVConnectorRole
from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorBase_V1,
    KVConnectorTransferResults,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading import (
    config as offloading_config_module,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.common import (
    OffloadingConnectorMetadata,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.scheduler import (
    OffloadingConnectorScheduler,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.worker import (
    OffloadingConnectorWorker,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading_connector import (
    OffloadingConnector,
)
from vllm.v1.kv_cache_interface import KVCacheConfig
from vllm.v1.kv_offload.base import (
    CanonicalKVCacheRef,
    CanonicalKVCaches,
    CanonicalKVCacheTensor,
    OffloadKey,
)

from vllm_torchtpu import envs as tpu_envs
from vllm_torchtpu.distributed.kv_transfer.mooncake_tpu_utils import (
    build_group_pool_indices,
    canonicalize_tpu_kv_pools,
)
from vllm_torchtpu.offload.mooncake_store import (
    MooncakeOffloadingManager,
    MooncakeStoreOffloadingWorker,
    TPUMooncakeStoreOffloadingSpec,
)


class TPUMooncakeOffloadingScheduler(OffloadingConnectorScheduler):
    """Batches Mooncake existence probes into one `batch_is_exist` RPC per lookup."""

    def _with_prefetch(
        self,
        keys: Iterable[OffloadKey],
        super_fn: Callable[..., int | None],
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> int | None:
        key_list = list(keys)
        if not key_list:
            return 0
        if isinstance(self.manager, MooncakeOffloadingManager):
            with self.manager.prefetch_lookup_scope(key_list):
                return super_fn(key_list, *args, **kwargs)
        return super_fn(key_list, *args, **kwargs)

    def _maximal_prefix_lookup(
        self, keys: Iterable[OffloadKey], *args: Any, **kwargs: Any
    ) -> int | None:
        return self._with_prefetch(keys, super()._maximal_prefix_lookup, args, kwargs)

    def _sliding_window_lookup(
        self, keys: Sequence[OffloadKey], *args: Any, **kwargs: Any
    ) -> int | None:
        return self._with_prefetch(keys, super()._sliding_window_lookup, args, kwargs)


class TPUMooncakeOffloadingConnector(OffloadingConnector):
    """Top-level TPU KV offloading connector backed by `MooncakeDistributedStore`."""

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
        KVConnectorBase_V1.__init__(self, vllm_config, role, kv_cache_config)
        # Call through module to preserve PCP-aware patch on build_offloading_config.
        offloading_cfg = offloading_config_module.build_offloading_config(
            vllm_config, kv_cache_config
        )
        spec = TPUMooncakeStoreOffloadingSpec(
            offloading_cfg, vllm_config, kv_cache_config
        )
        self.connector_scheduler: OffloadingConnectorScheduler | None = (
            TPUMooncakeOffloadingScheduler(spec, vllm_config, kv_cache_config)
            if role == KVConnectorRole.SCHEDULER
            else None
        )
        self.connector_worker: OffloadingConnectorWorker | None = (
            OffloadingConnectorWorker(spec, vllm_config, kv_cache_config)
            if role == KVConnectorRole.WORKER
            else None
        )

    def register_kv_caches(
        self, kv_caches: Mapping[str, torch.Tensor | Sequence[torch.Tensor]]
    ) -> None:
        assert self.connector_worker is not None
        kv_cfg = self.connector_worker.kv_cache_config
        pools = canonicalize_tpu_kv_pools(kv_caches, kv_cfg.num_blocks)
        group_pools = build_group_pool_indices(kv_caches, kv_cfg, pools)
        tensors = [
            CanonicalKVCacheTensor(
                tensor=p.export_tensor, page_size_bytes=p.page_size_bytes
            )
            for p in pools
        ]
        all_idxs = list(range(len(tensors)))
        refs = [
            [
                CanonicalKVCacheRef(
                    tensor_idx=i, page_size_bytes=tensors[i].page_size_bytes
                )
                for i in group_pools.get(gid, all_idxs)
            ]
            for gid in offloading_config_module.get_offloading_group_ids(kv_cfg)
        ]
        self.connector_worker._init_worker(
            CanonicalKVCaches(tensors=tensors, group_data_refs=refs)
        )

    def wait_for_save(self) -> None:
        """No-op: `get_transfer_results` fences and calls `prepare_store_kv` once."""

    def get_transfer_results(
        self, finished_req_ids: set[str]
    ) -> KVConnectorTransferResults:
        del finished_req_ids
        cw = self.connector_worker
        assert cw is not None and cw.worker is not None
        meta = self._get_connector_metadata()
        assert isinstance(meta, OffloadingConnectorMetadata)
        if meta.store_jobs and isinstance(cw.worker, MooncakeStoreOffloadingWorker):
            cw.worker.record_step_store_fence(meta.store_jobs.keys())
        cw.prepare_store_kv(meta)

        finished_recving: set[str] = set()
        failed_recving: set[str] = set()
        wmeta = cw._connector_worker_meta
        for res in cw.worker.get_finished():
            is_load = res.job_id in cw._load_jobs
            if (
                res.success
                and res.transfer_time is not None
                and res.transfer_size is not None
            ):
                stats = (
                    wmeta.transfer_stats.load if is_load else wmeta.transfer_stats.store
                )
                stats.record(res.transfer_size, res.transfer_time)
            wmeta.mark_completed(res.job_id)
            if (req_id := cw._load_jobs.pop(res.job_id, None)) is not None:
                finished_recving.add(req_id)
                if not res.success:
                    failed_recving.add(req_id)
        return KVConnectorTransferResults(
            finished_recving=finished_recving, failed_recving=failed_recving
        )

    def get_finished(self, finished_req_ids: set[str]) -> tuple[set[str], set[str]]:
        results = self.get_transfer_results(finished_req_ids)
        if results.failed_recving:
            raise RuntimeError(
                "TPUMooncakeOffloadingConnector.get_finished() cannot report failed "
                f"loads for {sorted(results.failed_recving)}; "
                "call get_transfer_results()"
            )
        return results.finished_sending, results.finished_recving
