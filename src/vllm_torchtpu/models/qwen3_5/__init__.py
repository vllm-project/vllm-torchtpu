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
"""Qwen3.5 MoE model folder (see README.md), and its megakernel model folder
(`megakernel/`, found by the megakernel adapter's discovery).

Listed in `models.MODEL_DIRECTORIES` for `shared_features()`, which turns on
this folder's copy of the fused Conv1D-GDN v3 kernel (`kernels/gdn`) for the
Qwen3.5 MoE configurations the copy was validated on. The model itself is
still registered by `models/vllm.register_models()`. Plugin load imports this
package in every process, so it imports only the standard library.
"""

from typing import Any

_ARCHITECTURES = frozenset(
    {"Qwen3_5MoeForCausalLM", "Qwen3_5MoeForConditionalGeneration"}
)

# The GDN v3 wrapper module of the copy (`gdn_attention.gdn_kernel_wrapper`
# imports it by this name).
GDN_KERNEL_COPY = "vllm_torchtpu.models.qwen3_5.kernels.gdn.wrapper"

# The text config fields that tell the validated checkpoints apart: the hidden
# size and the GDN geometry. The GDN geometry alone does not: Qwen3.5-122B-A10B
# has Qwen3.5-397B-A17B's (16, 64, 128, 128, 4), with hidden size 3072.
_GATE_FIELDS = (
    "hidden_size",
    "linear_num_key_heads",
    "linear_num_value_heads",
    "linear_key_head_dim",
    "linear_value_head_dim",
    "linear_conv_kernel_dim",
)

# The checkpoints the copy was validated on, by `_GATE_FIELDS`, with the
# tensor-parallel sizes that ran. A configuration runs the copy only when its
# architecture, these fields and its tensor-parallel size match an entry here;
# every other configuration keeps kernels/gdn/v3. A checkpoint or TP size is
# added in the change that validates it on the copy.
GDN_KERNEL_COPY_CONFIGS: dict[tuple[Any, ...], frozenset[int]] = {
    # Qwen3.5-397B-A17B: the PP8 x TP1 prefill, DP4 x TP2 decode and
    # TP8 + DCP4 decode legs of its prefill/decode-disaggregated serving.
    (4096, 16, 64, 128, 128, 4): frozenset({1, 2, 8}),
    # Qwen3.5-35B-A3B at TP4, as upstream CI's prefix-cache correctness
    # step serves it.
    (2048, 16, 32, 128, 128, 4): frozenset({4}),
}


def register() -> None:
    """Qwen3.5 is still registered by models/vllm.register_models()."""


def shared_features(vllm_config: Any) -> dict[str, Any]:
    """The GDN kernel copy for a validated Qwen3.5 MoE configuration, else
    nothing (`vllm_torchtpu.model_features`).

    Reads only fields that every process of a server sees the same: the
    architectures, the text config's hidden size and GDN geometry, and the
    tensor-parallel size.
    """
    model_config = vllm_config.model_config
    if _ARCHITECTURES.isdisjoint(model_config.architectures):
        return {}
    # Read before the lookup, so a config without a text or parallel config
    # raises instead of keeping kernels/gdn/v3. Only the text config's fields
    # may be missing: a checkpoint can leave them out.
    text_config = model_config.hf_text_config
    tp_size = vllm_config.parallel_config.tensor_parallel_size
    key = tuple(getattr(text_config, name, None) for name in _GATE_FIELDS)
    tp_sizes = GDN_KERNEL_COPY_CONFIGS.get(key)
    if tp_sizes is None or tp_size not in tp_sizes:
        return {}
    return {"gdn_kernel_module": GDN_KERNEL_COPY}
