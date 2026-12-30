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
"""DeepSeek-V4.1 cache, indexer, attention, and mHC custom-op bridges."""

from vllm_torchtpu.models.deepseek_v41.ops.attention_op import (
    dsv41_gather_sparse_fp8_kv,
    dsv41_sparse_mla_swa_attention,
    dsv41_swa_attention,
)
from vllm_torchtpu.models.deepseek_v41.ops.cache_op import (
    dsv41_gather_cache_rows,
    dsv41_pack_fp8_kv_rows,
    dsv41_write_sub_rows_in_place,
)
from vllm_torchtpu.models.deepseek_v41.ops.indexer_op import (
    dsv41_paged_indexer_topk,
    dsv41_paged_indexer_topk_with_candidates,
)
from vllm_torchtpu.models.deepseek_v41.ops.mhc_op import (
    get_mhc_post_op,
)
from vllm_torchtpu.models.deepseek_v41.ops.o_proj_op import (
    get_o_proj_op,
)
from vllm_torchtpu.models.deepseek_v41.ops.rope_op import (
    get_kv_rope_op,
)
from vllm_torchtpu.models.deepseek_v41.ops.swa_window_op import (
    dsv41_gather_swa_windows,
)

__all__ = [
    "dsv41_gather_cache_rows",
    "dsv41_gather_sparse_fp8_kv",
    "dsv41_gather_swa_windows",
    "dsv41_pack_fp8_kv_rows",
    "dsv41_paged_indexer_topk",
    "dsv41_paged_indexer_topk_with_candidates",
    "dsv41_sparse_mla_swa_attention",
    "dsv41_swa_attention",
    "dsv41_write_sub_rows_in_place",
    "get_kv_rope_op",
    "get_mhc_post_op",
    "get_o_proj_op",
]
