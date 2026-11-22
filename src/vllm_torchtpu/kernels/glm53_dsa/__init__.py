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
"""GLM-5.3-Flash kpool sparse-attention indexer kernels and math."""

from vllm_torchtpu.kernels.glm53_dsa.kpool import (
    INDEX_HEAD_DIM,
    INDEX_KPOOL,
    INDEX_N_HEADS,
    INDEX_TOPK_POOLS,
    INDEX_TOPK_TOKENS,
    RECORD_WORDS,
    KpoolUpdate,
    causal_token_rows,
    compress_pools,
    expand_pools_and_append_tail,
    fwht128,
    gather_pool_tokens,
    index_record_ids,
    indexer_weights,
    kpool_update,
    pack_index_records,
    pool_compress,
    quantize_query,
    tail_ring_size,
    topk_buffer_width,
    ue8m0_quantize,
    unpack_index_records,
    update_tail_ring,
    visible_pools,
)
from vllm_torchtpu.kernels.glm53_dsa.selection import (
    gather_index_records,
    paged_index_scores_reference,
    select_pools,
)

__all__ = [
    "INDEX_HEAD_DIM",
    "INDEX_KPOOL",
    "INDEX_N_HEADS",
    "INDEX_TOPK_POOLS",
    "INDEX_TOPK_TOKENS",
    "RECORD_WORDS",
    "KpoolUpdate",
    "causal_token_rows",
    "compress_pools",
    "expand_pools_and_append_tail",
    "fwht128",
    "gather_index_records",
    "gather_pool_tokens",
    "index_record_ids",
    "indexer_weights",
    "kpool_update",
    "pack_index_records",
    "paged_index_scores_reference",
    "pool_compress",
    "quantize_query",
    "select_pools",
    "tail_ring_size",
    "topk_buffer_width",
    "ue8m0_quantize",
    "unpack_index_records",
    "update_tail_ring",
    "visible_pools",
]
