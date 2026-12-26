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
"""Install NemotronH's non-gated MoE path (`adapter/moe.py`), its RPA decode
block sizes and decode_qkv opt-in (`adapter/attention.py`) and its split
residual stream on large buckets (`adapter/sequence_parallel.py`) for its
architecture."""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from vllm.config import ModelConfig

# The architecture `register()` routes to this directory.
ARCHITECTURES = ("NemotronHForCausalLM",)


def maybe_patch_nemotron_h(model_config: "ModelConfig | None" = None) -> bool | None:
    if model_config is None or model_config.architecture not in ARCHITECTURES:
        return False

    from vllm_torchtpu.models.nvidia_nemotron_3_nano_30b_a3b.adapter import (
        attention,
        moe,
        sequence_parallel,
    )

    # Every consumer runs at layer construction or later, after model_load
    # (FusedMoEConfig, process_weights_after_loading, the MoE kernel trace).
    moe.patch_fused_moe_non_gated_activation()
    moe.patch_unquantized_non_gated_w13()
    moe.patch_gmm_combine_width()
    moe.patch_gmm_row_buckets()
    moe.patch_ragged_gather_reduce_v2()
    moe.patch_decode_tp_experts_forward()
    # Read when the attention layers' RPA v3 kernel is traced.
    attention.patch_rpa_block_sizes()
    attention.enable_decode_qkv()
    # Inert until `DecodeAllReduce.setup` arms it at load.
    sequence_parallel.patch_model_forward()
    return None
