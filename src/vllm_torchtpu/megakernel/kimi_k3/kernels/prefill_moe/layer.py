# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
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
"""The fused MoE's 8K route overflow path, which consumes every prepared route.

The 8K metadata fast path fits local routes into 256 KiB of SMEM. Overflow
streams bounded metadata tiles instead, with a uniform decision on all ranks.
"""

import jax.numpy as jnp

from ..prefill_megakernel import expert_family_slot
from .indexed_ragged_gmm import indexed_gate_up
from .moe_down_valu import down_valu_compact


def routed_experts_prepared(
    latent,
    sorted_tokens,
    sorted_probs,
    counts,
    expert_gate_up,
    expert_gate_up_scales,
    expert_down,
    expert_down_scales,
    *,
    reduce_tables,
    expert_layer=None,
    global_route_max=None,
):
    """Consume prepared expert-major metadata with the existing GU/down path."""
    if expert_layer is not None:
        expert_layer = expert_family_slot(expert_gate_up.shape[0], expert_layer)
    tokens = latent.shape[0]
    # The E8M0 exponent bytes go to the GMM as they are (it converts each
    # tile in VMEM): an FP32 [E, blocks, 1, N] copy pads 8x in HBM.
    gu_scale = expert_gate_up_scales.astype(jnp.uint8)
    down_scale = expert_down_scales.astype(jnp.uint8)
    # gmm_v2 splits [gate, up] and interleaves lanes for the fused SiTU
    # activation (expert_activation).
    middle = indexed_gate_up(
        latent, sorted_tokens, expert_gate_up, counts, gu_scale, expert_layer
    )
    return down_valu_compact(
        middle,
        expert_down,
        down_scale,
        counts,
        sorted_tokens,
        sorted_probs,
        reduce_tables,
        tile=256,
        columns=896,
        unroll=32,
        metadata_prefix_rows=32768,
        slice_input=False,
        global_route_max=global_route_max,
        tokens=tokens,
        layer=expert_layer,
    )
