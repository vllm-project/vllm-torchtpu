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
"""Shared MLA v2 kernel block sizes for Bailing's mixed-batch geometry.

`install` adds them to the shared table for a process serving a Bailing
architecture (`patch.maybe_patch_bailing_moe_v3`), before the model is built;
other models keep the shared table as is.
"""

from vllm_torchtpu.kernels.mla.v2 import tuned_params
from vllm_torchtpu.kernels.mla.v2.tuned_params import TunableParams, TuningKey

# Ling-3.2-flash (Bailing V3 dense MLA) mixed prefill on TPU v7x at TP16: 4 q heads,
# BF16 KV in the unified pool's 222-token pages, max_num_seqs 32, max_model_len 128K.
# Swept per token bucket on one TensorCore; (num_queries_per_block,
# num_kv_pages_per_block).
MIXED_TUNED_PARAMS: dict[TuningKey, TunableParams] = {
    TuningKey(
        case="mixed",
        max_num_tokens=max_num_tokens,
        actual_num_q_heads=4,
        actual_lkv_dim=512,
        actual_r_dim=64,
        kv_dtype="bfloat16",
        q_dtype="bfloat16",
        page_size_per_kv_packing=111,
        kv_packing=2,
        max_num_seqs=32,
        pages_per_seq=640,
    ): TunableParams(
        num_kv_pages_per_block=num_kv_pages_per_block,
        num_queries_per_block=num_queries_per_block,
        vmem_limit_bytes=62914560,
    )
    for max_num_tokens, (num_queries_per_block, num_kv_pages_per_block) in {
        64: (64, 4),
        128: (128, 4),
        256: (256, 4),
        512: (512, 4),
        1024: (512, 4),
        2048: (512, 8),
        4096: (512, 8),
        8192: (512, 8),
    }.items()
}


def install() -> None:
    """Add `MIXED_TUNED_PARAMS` to the table `get_tuned_params` reads (idempotent)."""
    tuned_params.tuned_params_mapping.update(MIXED_TUNED_PARAMS)
