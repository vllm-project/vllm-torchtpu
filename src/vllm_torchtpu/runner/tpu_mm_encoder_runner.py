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
"""Model runner for instances that only run the multi-modal encoder.

An encode-only instance is the producer side of encoder-cache disaggregation:
it encodes the multi-modal items of each request and publishes the embeddings
through the EC connector. vLLM builds its model without the language model, so
the runner has no KV cache, compiles no backbone or sampling program, and never
samples. It is the TPU counterpart of vLLM's `MMEncoderModelRunner`.
"""

from typing import TYPE_CHECKING, Any

import torch
from vllm.sequence import IntermediateTensors
from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheSpec
from vllm.v1.outputs import (
    ModelRunnerOutput,
    make_empty_encoder_model_runner_output,
)

from vllm_torchtpu.runner.mm_encoder_manager import maybe_create_mm_encoder_manager
from vllm_torchtpu.runner.tpu_runner import TPUModelRunner
from vllm_torchtpu.runner.vllm_v1.worker.gpu_model_runner import GPUModelRunner
from vllm_torchtpu.utils import synchronize_tensors

if TYPE_CHECKING:
    from vllm.v1.core.sched.output import SchedulerOutput


class TPUMMEncoderModelRunner(TPUModelRunner):
    """Encode-only variant of `TPUModelRunner`."""

    def get_kv_cache_spec(self) -> dict[str, KVCacheSpec]:
        return {}

    def initialize_kv_cache(self, kv_cache_config: KVCacheConfig) -> None:
        assert not kv_cache_config.kv_cache_groups, (
            "An encode-only instance has no KV cache groups."
        )
        self.kv_cache_config = kv_cache_config
        # The input batch from __init__ holds one block table, and requests
        # here carry block ids for none. TPUModelRunner's override would also
        # size attention state from the first block table.
        GPUModelRunner.may_reinitialize_input_batch(self, kv_cache_config)
        self.input_batch.thinking_budget_state_holder = None
        # An encode-only instance never samples; skip SamplingMetadata refresh
        # so dynamic-shape H2D copies (temperature, top_p, top_k) do not run.
        self.input_batch.refresh_metadata = self.input_batch.batch_update_builder.reset

    def capture_model(self) -> None:
        """Precompile the vision encoder at every token budget."""
        if self.enforce_eager:
            return
        self.encoder_cudagraph_manager = maybe_create_mm_encoder_manager(
            self.vllm_config, self.device, self.model
        )
        if self.encoder_cudagraph_manager is None:
            return
        self._maybe_enable_layout_free_encoder(self.encoder_cudagraph_manager)
        max_step_tokens = (
            self.mm_budget.get_encoder_budget()
            if self.mm_budget is not None
            else self.scheduler_config.max_num_encoder_input_tokens
        )
        with self._precompile_timed("multimodal vision encoder"):
            self.encoder_cudagraph_manager.precompile_vision_encoder(
                max_step_tokens=max_step_tokens
            )
        # The connector publishes each item with the rows of its bucket.
        self._configure_ec_row_handles()

    def _dummy_run(self, *args: Any, **kwargs: Any) -> None:
        """Run no forward: an encode-only instance has no language model.

        For a MoE model with DP > 1, vLLM runs a dummy batch on each idle
        engine, to keep the expert-parallel collectives of the engines in step.
        """
        return None

    @torch.no_grad()
    def execute_model(
        self,
        scheduler_output: "SchedulerOutput",
        intermediate_tensors: IntermediateTensors | None = None,
    ) -> ModelRunnerOutput:
        self._update_states(scheduler_output)
        with self.maybe_get_ec_connector_output(
            scheduler_output, encoder_cache=self.encoder_cache
        ) as ec_connector_output:
            has_encoder_inputs = bool(scheduler_output.scheduled_encoder_inputs)
            if has_encoder_inputs:
                synchronize_tensors()
            self._execute_mm_encoder(scheduler_output)
            if has_encoder_inputs:
                synchronize_tensors()
        self._update_num_xla_graphs("encoder_step")
        # The engine does not call sample_tokens() on an encode-only instance:
        # the scheduler finishes a request once its prompt is encoded.
        return ModelRunnerOutput.with_ec_conn_output(
            make_empty_encoder_model_runner_output(scheduler_output),
            ec_connector_output,
        )
