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
"""Mistral-Small-4-119B-2603 MLA v2 tuned block sizes (see README.md).

`install()` extends `kernels/mla/v2/tuned_params.py`'s shared table at
runtime instead of editing it, so `get_tuned_params` is unchanged for every
other model's lookups.
"""

from vllm_torchtpu.kernels.mla.v2 import tuned_params
from vllm_torchtpu.kernels.mla.v2.tuned_params import TunableParams, TuningKey

# Mistral-Small-4-119B-2603 at TP8 on a tpu7x 2x2x1: 4 local heads, kv_lora
# 256, BF16 latent cache, 128-token pages, 32 sequences of up to 64 pages.
# The batched_decode key has no page or sequence fields: those entries were
# tuned only at this page size and sequence count.
MISTRAL4_TUNED_PARAMS: dict[TuningKey, TunableParams] = {
    **{
        TuningKey(
            case="mixed",
            max_num_tokens=tokens,
            actual_num_q_heads=4,
            actual_lkv_dim=256,
            actual_r_dim=64,
            q_dtype="bfloat16",
            kv_dtype="bfloat16",
            page_size_per_kv_packing=64,
            kv_packing=2,
            max_num_seqs=32,
            pages_per_seq=64,
        ): TunableParams(
            num_kv_pages_per_block=kv_pages,
            num_queries_per_block=queries,
            vmem_limit_bytes=62914560,
        )
        for tokens, queries, kv_pages in (
            (256, 256, 8),
            (512, 512, 2),
            (1024, 512, 2),
            (2048, 512, 2),
            (4096, 512, 2),
            (8192, 1024, 4),
        )
    },
    **{
        TuningKey(
            case="batched_decode",
            max_num_tokens=tokens,
            actual_num_q_heads=4,
            actual_lkv_dim=64,  # attention_interface passes qk_nope_head_dim here
            actual_r_dim=64,
            kv_dtype="bfloat16",
        ): TunableParams(
            decode_batch_size=8,
            num_kv_pages_per_block=16,
            num_queries_per_block=1,
            vmem_limit_bytes=62914560,
        )
        for tokens in (16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192)
    },
}


def install() -> None:
    """Add this model's tuned keys to the shared MLA v2 table.

    `dict.update` on the module's own mapping (not a reassignment) so every
    importer of `tuned_params_mapping`, including `get_tuned_params`, sees the
    new entries; re-running it is a no-op since the keys and values are fixed.
    """
    tuned_params.tuned_params_mapping.update(MISTRAL4_TUNED_PARAMS)
