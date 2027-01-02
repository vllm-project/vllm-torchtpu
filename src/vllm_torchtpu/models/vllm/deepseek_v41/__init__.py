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
"""DeepSeek-V4.1 DSpark speculative draft model and temporary model interface."""

from vllm_torchtpu.models.vllm.deepseek_v41.dspark import (
    DSparkDeepseekV41ForCausalLM,
    DSparkDeepseekV41Model,
)
from vllm_torchtpu.models.vllm.deepseek_v41.model import (
    DeepseekV41DecoderLayer,
    DeepseekV41ForCausalLM,
    DeepseekV41Model,
)

__all__ = [
    "DSparkDeepseekV41ForCausalLM",
    "DSparkDeepseekV41Model",
    "DeepseekV41DecoderLayer",
    "DeepseekV41ForCausalLM",
    "DeepseekV41Model",
]
