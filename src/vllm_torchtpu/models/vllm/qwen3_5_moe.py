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
"""Qwen3.5 MoE, with its decode-sized TP all-reduces on the Pallas all-reduce."""

from typing import Any

from vllm.model_executor.models import qwen3_5 as upstream


class Qwen3_5MoeForConditionalGeneration(upstream.Qwen3_5MoeForConditionalGeneration):
    """Upstream's model, opted in to `tpu_communicator.SupportsModelAllReduce`."""

    def get_model_all_reduce(self) -> Any:
        # Imported here: the model registry inspects this module off the TPU.
        from vllm_torchtpu.distributed.low_latency_all_reduce import (
            LowLatencyAllReduce,
        )

        return LowLatencyAllReduce()
