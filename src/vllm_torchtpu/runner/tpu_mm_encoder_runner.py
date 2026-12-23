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
"""Model runner for an instance that runs only the multimodal encoder.

An encoder-only instance (`--mm-encoder-only`, or an EC producer that is not
also a consumer) encodes the multimodal items of each request and publishes
the encoder outputs through the EC connector. vLLM builds its model without
the language model, so this runner allocates no KV cache, precompiles only the
encoder and returns no tokens. It is the TPU counterpart of vLLM's
`MMEncoderModelRunner`.
"""

from typing import TYPE_CHECKING

import torch
from vllm.model_executor.models.interfaces import supports_encoder_cudagraph
from vllm.sequence import IntermediateTensors
from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheSpec
from vllm.v1.outputs import (
    ModelRunnerOutput,
    make_empty_encoder_model_runner_output,
)

from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.runner.tpu_runner import TPUModelRunner
from vllm_torchtpu.runner.vllm_v1.worker.gpu_model_runner import GPUModelRunner
from vllm_torchtpu.utils import synchronize_tensors

if TYPE_CHECKING:
    from vllm.v1.core.sched.output import SchedulerOutput

logger = init_logger(__name__)


class TPUMMEncoderModelRunner(TPUModelRunner):
    """Encoder-only variant of `TPUModelRunner`."""

    def get_kv_cache_spec(self) -> dict[str, KVCacheSpec]:
        return {}

    def initialize_kv_cache(self, kv_cache_config: KVCacheConfig) -> None:
        assert not kv_cache_config.kv_cache_groups, (
            "An encoder-only instance has no KV cache groups."
        )
        # The base runner reads the config on every step.
        self.kv_cache_config = kv_cache_config
        # The input batch from __init__ holds one placeholder block table, but
        # requests here carry no block ids. TPUModelRunner's override would
        # also size attention state from that block table.
        GPUModelRunner.may_reinitialize_input_batch(self, kv_cache_config)

    def capture_model(self) -> None:
        """Precompile the encoder graphs; there is no language model to warm
        up."""
        if self.enforce_eager:
            return
        self._precompile_mm_encoder()
        if self.encoder_cudagraph_manager is None and supports_encoder_cudagraph(
            self.model
        ):
            logger.warning(
                "The vision encoder of this encoder-only instance is not "
                "precompiled (--compilation-config cudagraph_mm_encoder=%s): it "
                "compiles for each new input size at request time.",
                self.vllm_config.compilation_config.cudagraph_mm_encoder,
            )

    @torch.no_grad()
    def execute_model(
        self,
        scheduler_output: "SchedulerOutput",
        intermediate_tensors: IntermediateTensors | None = None,
    ) -> ModelRunnerOutput:
        self._update_states(scheduler_output)
        with self._ec_connector.maybe_get_output(
            scheduler_output
        ) as ec_connector_output:
            if scheduler_output.scheduled_encoder_inputs:
                synchronize_tensors()
                self._execute_mm_encoder(scheduler_output)
                synchronize_tensors()
        # The engine calls no sample_tokens() on an encoder-only instance, so
        # report recompilations here.
        self._update_num_xla_graphs("encoder_step")
        return ModelRunnerOutput.with_ec_conn_output(
            make_empty_encoder_model_runner_output(scheduler_output),
            ec_connector_output,
        )
