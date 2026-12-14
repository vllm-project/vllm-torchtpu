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
"""``TPUModelRunnerV2``: the TPU step code on Model Runner V2 request state.

Opt in with ``--worker-cls vllm_torchtpu.worker.tpu_worker_v2.TPUWorkerV2``.
``TPUModelRunner`` stays the default.

The request bookkeeping is V2's (``TPUV2RunnerBase``). The step code (input
preparation, forward, sampling, async output) is ``TPUModelRunner``'s,
unchanged; it reads the batch of the step through ``BatchView``. This class
registers ``BatchView``'s token gather with the step code and rebuilds the
block tables for the final KV cache groups.

Not supported yet, and rejected at startup: speculative decoding, multimodal
inputs, pooling, LoRA, prompt embeddings, pipeline, data and context
parallelism, and KV transfer connectors.
"""

from vllm.v1.kv_cache_interface import (
    KVCacheConfig,
    KVCacheSpecKind,
    get_kv_cache_spec_kind,
)

from vllm_torchtpu.runner.tpu_runner import TPUModelRunner, gather_token_ids
from vllm_torchtpu.runner.v2.batch_view import BatchView
from vllm_torchtpu.runner.v2.block_tables import TPUBlockTables
from vllm_torchtpu.runner.v2.model_state import TPUModelState
from vllm_torchtpu.runner.v2.runner_base import TPUV2RunnerBase

# The step code gathers the scheduled token ids from the request rows.
gather_token_ids.register(BatchView, BatchView.gather_token_ids)


class TPUModelRunnerV2(TPUModelRunner, TPUV2RunnerBase):
    """``TPUModelRunner``'s step code on Model Runner V2 request state."""

    def load_model(self) -> None:
        super().load_model()
        self.model_state = TPUModelState(self.vllm_config, self.model, self.device)

    def _install_spec_token_room_guard(self) -> None:
        # Guards V1's draft-token staging; no speculative decoding here.
        return None

    def _reinitialize_block_tables(
        self, kv_cache_config: KVCacheConfig, kernel_block_sizes: list[int]
    ) -> None:
        if self.req_states.num_reqs:
            raise RuntimeError("Cannot replace block tables that hold requests.")
        block_sizes = []
        max_num_blocks = []
        for kv_cache_group in kv_cache_config.kv_cache_groups:
            kv_cache_spec = kv_cache_group.kv_cache_spec
            if (
                get_kv_cache_spec_kind(kv_cache_spec)
                == KVCacheSpecKind.ENCODER_ONLY_ATTENTION
            ):
                continue
            block_sizes.append(kv_cache_spec.block_size)
            # No encoder length to cover: encoder-decoder models are pooling
            # or multimodal, which this runner rejects.
            max_num_blocks.append(
                kv_cache_spec.max_num_blocks_per_req(
                    self.vllm_config, self.max_model_len
                )
            )
        self._set_block_tables(
            TPUBlockTables(
                block_sizes,
                kernel_block_sizes,
                self.max_num_reqs,
                max_num_blocks,
                self._batch_rows,
            )
        )
