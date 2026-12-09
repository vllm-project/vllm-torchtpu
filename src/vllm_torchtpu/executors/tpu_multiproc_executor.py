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
"""TpuMultiprocExecutor: MultiprocExecutor with TPU-specific overrides.

- Splits H2D Pallas kernel prewarm into one collective_rpc call per power-of-2
  shape so each shape gets its own 60-second shm_broadcast window (~4s per shape)
  instead of all 14 shapes sharing a single window and timing out.
- Gates EC output aggregation per step so pure decode steps collect replies from
  `output_rank` only instead of waiting on every worker twice per step.
"""

from collections import deque
from concurrent.futures import Future

import vllm.envs as envs
from vllm.distributed.ec_transfer.ec_connector.example_connector import (
    ECExampleConnectorMetadata,
)
from vllm.v1.core.sched.output import GrammarOutput, SchedulerOutput
from vllm.v1.executor.multiproc_executor import MultiprocExecutor
from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheSpec
from vllm.v1.outputs import ModelRunnerOutput

from vllm_torchtpu.executors.kv_block_override import (
    adopt_worker_num_gpu_blocks_override,
)


class TpuMultiprocExecutor(MultiprocExecutor):
    def _init_executor(self) -> None:
        # EngineCore does not run platform patch setup before spawning workers.
        from vllm_torchtpu import _patch_multiproc_worker_global_rank_env

        _patch_multiproc_worker_global_rank_env()
        self._pending_sample_ec_agg: deque[bool] = deque()
        super()._init_executor()

    def _expects_sample_tokens(self, scheduler_output: SchedulerOutput) -> bool:
        return (
            not self.vllm_config.is_mm_encoder_only
            and self.vllm_config.model_config.runner_type != "pooling"
            and scheduler_output.total_num_scheduled_tokens > 0
        )

    def _step_needs_ec_aggregation(self, scheduler_output: SchedulerOutput) -> bool:
        if self.ec_output_aggregator is None:
            return False
        meta = scheduler_output.ec_connector_metadata
        if meta is None:
            return False
        if isinstance(meta, ECExampleConnectorMetadata):
            return bool(
                meta.mm_datas
                or getattr(meta, "publish_again", None)
                or scheduler_output.scheduled_encoder_inputs
            )
        # Unknown EC connector metadata: keep all-worker aggregation.
        return True

    def execute_model(  # type: ignore[override]
        self, scheduler_output: SchedulerOutput, non_block: bool = False
    ) -> ModelRunnerOutput | None | Future[ModelRunnerOutput | None]:
        if self.ec_output_aggregator is None:
            return super().execute_model(scheduler_output, non_block=non_block)

        need_ec = self._step_needs_ec_aggregation(scheduler_output)
        expects_sample = self._expects_sample_tokens(scheduler_output)
        # When sample_tokens() follows, execute_model() returns None on every
        # worker and ec_connector_output is carried on the sample_tokens()
        # reply instead. Passing ec_output_aggregator on execute_model() only
        # forces all-worker replies with nothing to aggregate.
        ec_agg = self.ec_output_aggregator if (need_ec and not expects_sample) else None
        result = self.collective_rpc(
            "execute_model",
            args=(scheduler_output,),
            unique_reply_rank=self.output_rank,
            non_block=non_block,
            timeout=envs.VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS,
            kv_output_aggregator=self.kv_output_aggregator,
            ec_output_aggregator=ec_agg,
        )
        if expects_sample:
            pending = getattr(self, "_pending_sample_ec_agg", None)
            if pending is None:
                pending = deque()
                self._pending_sample_ec_agg = pending
            pending.append(need_ec)
        return result

    def sample_tokens(  # type: ignore[override]
        self, grammar_output: GrammarOutput | None, non_block: bool = False
    ) -> ModelRunnerOutput | Future[ModelRunnerOutput]:
        if self.ec_output_aggregator is None:
            return super().sample_tokens(grammar_output, non_block=non_block)

        pending = getattr(self, "_pending_sample_ec_agg", None)
        need_ec = pending.popleft() if pending else True
        return self.collective_rpc(
            "sample_tokens",
            args=(grammar_output,),
            unique_reply_rank=self.output_rank,
            non_block=non_block,
            timeout=envs.VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS,
            kv_output_aggregator=self.kv_output_aggregator,
            ec_output_aggregator=self.ec_output_aggregator if need_ec else None,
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
