# SPDX-License-Identifier: Apache-2.0
"""TpuMultiprocExecutor: MultiprocExecutor with per-shape KV offload prewarm.

Splits H2D Pallas kernel prewarm into one collective_rpc call per power-of-2
shape so each shape gets its own 60-second shm_broadcast window (~4s per shape)
instead of all 14 shapes sharing a single window and timing out.

It also cuts resumed requests' token lists to the ids the workers read
(`_trim_resumed_token_ids`).
"""

from vllm.config import VllmConfig
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.executor.multiproc_executor import MultiprocExecutor
from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheSpec

from vllm_torchtpu import envs
from vllm_torchtpu.executors.kv_block_override import reconcile_num_gpu_blocks_override
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)


def _trim_resumed_token_ids(scheduler_output: SchedulerOutput) -> None:
    """Cut each resumed request's `all_token_ids` list to the ids workers read.

    A running request the previous step did not schedule (e.g. a long prefill
    held back for a step) arrives with its whole token list, prompt included:
    ~100k ints pickled one by one and unpickled by every worker before its
    step starts. The runner's only reader keeps `ids[-num_output_tokens:]`, and
    reads nothing when the request has no output yet.
    """
    cached = scheduler_output.scheduled_cached_reqs
    if not cached.all_token_ids:
        return
    num_output = dict(zip(cached.req_ids, cached.num_output_tokens))
    for req_id, ids in cached.all_token_ids.items():
        n = num_output.get(req_id)
        if n is not None:
            # ids[-0:] is the whole list, hence the explicit empty case.
            cached.all_token_ids[req_id] = ids[-n:] if n > 0 else []


def _may_trim_resumed_token_ids(vllm_config: VllmConfig) -> bool:
    """Whether the runner is the only worker-side reader of `all_token_ids`.

    vLLM sends the lists for KV connectors (e.g. LMCache reads them whole on
    the worker), so a configured connector keeps them whole.
    """
    return (
        envs.VLLM_TPU_TRIM_RESUMED_TOKEN_IDS and vllm_config.kv_transfer_config is None
    )


class TpuMultiprocExecutor(MultiprocExecutor):
    def _init_executor(self) -> None:
        # EngineCore does not run platform patch setup before spawning workers.
        from vllm_torchtpu import _patch_multiproc_worker_global_rank_env

        _patch_multiproc_worker_global_rank_env()
        super()._init_executor()
        self._trim_resumed_ids = _may_trim_resumed_token_ids(self.vllm_config)
        if self._trim_resumed_ids:
            logger.info("Resumed requests' token lists go to the workers trimmed.")

    def execute_model(self, scheduler_output: SchedulerOutput, non_block: bool = False):
        if self._trim_resumed_ids:
            _trim_resumed_token_ids(scheduler_output)
        return super().execute_model(scheduler_output, non_block)

    def get_kv_cache_specs(self) -> list[dict[str, KVCacheSpec]]:
        specs = super().get_kv_cache_specs()

        if self.vllm_config.cache_config.num_gpu_blocks_override is None:
            # Compact-mamba sizing sets `num_gpu_blocks_override` on the worker's
            # cache_config during the RPC above; workers are separate processes, so
            # copy it to the engine-side config here.
            pc = self.vllm_config.parallel_config
            agreed = reconcile_num_gpu_blocks_override(
                self.collective_rpc("get_num_gpu_blocks_override"),
                workers_per_stage=pc.world_size // pc.pipeline_parallel_size,
            )
            if agreed is not None:
                self.vllm_config.cache_config.num_gpu_blocks_override = agreed

        return specs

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
