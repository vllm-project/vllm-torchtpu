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
"""How vllm-torchtpu serves ServiceNow-AI/Apriel-1.6-15b-Thinker.

The checkpoint is a Llava model: a Mistral decoder (48 layers, hidden 5120,
32 query and 8 KV heads of 128, rope_theta 1e9) and a Pixtral vision tower.
vLLM's LlavaForConditionalGeneration loads it unchanged; on TPU the decoder
runs vllm-torchtpu's stock layers (ragged paged attention, XLA matmuls).
`--language-model-only` leaves the vision tower out: only the text path has
been validated on TPU.
"""

from vllm_torchtpu.models.apriel_16_15b_thinker.plans import PLANS


def serve_args(plan: str) -> list[str]:
    """The `vllm serve` flags that select `plan` (a key of PLANS).

    `accelerator`, `topology` and `variant` pick the slice and the checkpoint,
    not a flag; `ep` is the expert-parallel size, which this dense model keeps
    at 1.
    """
    p = PLANS[plan]
    if p["ep"] != 1 or p["enable_expert_parallel"]:
        raise ValueError(f"{plan}: Apriel is dense, expert parallelism does not apply")
    args = [
        "--tensor-parallel-size",
        str(p["tp"]),
        "--data-parallel-size",
        str(p["dp"]),
        "--pipeline-parallel-size",
        str(p["pp"]),
        "--language-model-only",
    ]
    if p["kv_cache_dtype"] != "auto":
        args += ["--kv-cache-dtype", p["kv_cache_dtype"]]
    if p["quantization"] is not None:
        args += ["--quantization", p["quantization"]]
    return args
