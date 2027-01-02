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
"""TpuMultiprocExecutor: MultiprocExecutor with per-shape KV offload prewarm.

Splits H2D Pallas kernel prewarm into one collective_rpc call per power-of-2
shape so each shape gets its own 60-second shm_broadcast window (~4s per shape)
instead of all 14 shapes sharing a single window and timing out.
"""

from typing import Any

from vllm.v1.engine.core import EngineCoreProc
from vllm.v1.executor.multiproc_executor import MultiprocExecutor
from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheSpec

from vllm_torchtpu.core import fanin_late, spin_wait
from vllm_torchtpu.executors.kv_block_override import (
    adopt_worker_num_gpu_blocks_override,
)
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.worker import cpu_pinning

logger = init_logger(__name__)


class TpuMultiprocExecutor(MultiprocExecutor):
    _fanin_late_active: bool = False

    def _init_executor(self) -> None:
        # EngineCore does not run platform patch setup before spawning workers.
        from vllm_torchtpu import _patch_multiproc_worker_global_rank_env

        _patch_multiproc_worker_global_rank_env()
        super()._init_executor()
        self._fanin_late_active = False
        if fanin_late.enabled(self.vllm_config):
            if not getattr(EngineCoreProc.__init__, spin_wait._PATCH_FLAG, False):
                logger.warning(
                    "tpu_fanin_late not engaged: requires an engine-core process "
                    "(VLLM_ENABLE_V1_MULTIPROCESSING=1); replies are read as before"
                )
            else:
                # Aggregators are created after _init_executor() in Executor.__init__
                # and populated in EngineCore.__init__, so defer engagement until
                # EngineCoreProc.__init__ finishes (before _IDLE_HOOKS is checked).
                spin_wait.register_wait_hooks(
                    on_engine_init=fanin_late.engage_on_engine_init
                )

    def collective_rpc(  # type: ignore[override]
        self,
        method: Any,
        timeout: float | None = None,
        args: tuple[Any, ...] = (),
        kwargs: dict[str, Any] | None = None,
        non_block: bool = False,
        unique_reply_rank: int | None = None,
        kv_output_aggregator: Any = None,
        ec_output_aggregator: Any = None,
    ) -> Any:
        if self._fanin_late_active:
            return fanin_late.collective_rpc_late(
                self,
                method,
                timeout=timeout,
                args=args,
                kwargs=kwargs,
                non_block=non_block,
                unique_reply_rank=unique_reply_rank,
                kv_output_aggregator=kv_output_aggregator,
                ec_output_aggregator=ec_output_aggregator,
            )
        return super().collective_rpc(
            method,
            timeout=timeout,
            args=args,
            kwargs=kwargs,
            non_block=non_block,
            unique_reply_rank=unique_reply_rank,
            kv_output_aggregator=kv_output_aggregator,
            ec_output_aggregator=ec_output_aggregator,
        )

    def get_kv_cache_specs(self) -> list[dict[str, KVCacheSpec]]:
        specs = super().get_kv_cache_specs()
        adopt_worker_num_gpu_blocks_override(self)
        return specs

    def determine_available_memory(self) -> list[int]:
        available = super().determine_available_memory()
        adopt_worker_num_gpu_blocks_override(self)
        return available

    def initialize_from_config(self, kv_cache_configs: list[KVCacheConfig]) -> None:
        super().initialize_from_config(kv_cache_configs)
        # Per-shape H2D prewarm: each shape is its own collective_rpc call with
        # its own 60-second shm_broadcast window.  Workers that have no KV
        # offload spec return [] from get_kv_prewarm_shapes() — a no-op.
        shapes = self.collective_rpc("get_kv_prewarm_shapes")
        if not shapes or not shapes[0]:
            return
        for p in shapes[0]:
            self.collective_rpc("prewarm_kv_offload_shape", args=(p,))

    def compile_or_warm_up_model(self) -> Any:
        result = super().compile_or_warm_up_model()
        cpu_pinning.pin_engine_core(self.vllm_config)
        return result
