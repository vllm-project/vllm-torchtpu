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
"""Config hook of `Mistral3ForConditionalGeneration` on TPU.

It turns on this model's default ``--additional-config`` settings with
``setdefault``, so a value the user passes still wins. vLLM has no hook of its
own for the architecture.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, cast

from vllm.model_executor.models.config import VerifyAndUpdateConfig

from vllm_torchtpu.worker import cpu_pinning

if TYPE_CHECKING:
    from vllm.config import VllmConfig


def apply_defaults(vllm_config: VllmConfig) -> None:
    """Worker CPU pinning (``cpu_pinning``): at 16 concurrent decodes the
    busiest rank's host loop is within ~0.25 ms of the device step, and two of
    the eight ranks ran it 0.7-1.0 ms slower than the others for the same
    work."""
    additional = cast("dict[str, Any]", vllm_config.additional_config)
    additional.setdefault(cpu_pinning.KEY, True)


class TPUMistral3ForConditionalGenerationConfig(VerifyAndUpdateConfig):
    @staticmethod
    def verify_and_update_config(vllm_config: VllmConfig) -> None:
        apply_defaults(vllm_config)
