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
"""NemotronH's attention layers on the shared RPA v3 kernel.

`patch.py` installs the patch below when that architecture loads.
"""

import functools

from vllm_torchtpu.kernels.ragged_paged_attention.v3.util import align_to

# Decode KV block of RPA v3, in tokens: (fetch, compute). RPA v3's tpu7x
# default is one 8192-token block, a static tile every decode request computes
# over in full. A request of up to 6144 tokens (prompt plus output of the
# 4958/925-token workload this model is tuned on) still runs one block, so its
# arithmetic is unchanged, over a quarter fewer tokens; longer ones loop over
# blocks up to their own length.
DECODE_BKV_TOKENS = (6144, 6144)

# Mixed-stage query compute block, in tokens (RPA v3's tpu7x default is 256). A
# query row's arithmetic does not depend on how rows are blocked: speed only.
MIXED_BQ_COMPUTE_TOKENS = 128

# Wrappers installed below; finding one in place makes a repeat call a no-op.
_WRAPPERS: set[object] = set()


def patch_rpa_block_sizes() -> None:
    """Cap RPA v3's default decode KV block at `DECODE_BKV_TOKENS` and its mixed
    query compute block at `MIXED_BQ_COMPUTE_TOKENS`."""
    from vllm_torchtpu.kernels.ragged_paged_attention.v3 import kernel as rpa

    original = rpa.get_default_block_sizes
    if original in _WRAPPERS:
        return

    @functools.wraps(original)
    def get_default_block_sizes(
        q_dtype,
        kv_dtype,
        actual_num_q_heads,
        actual_num_kv_heads,
        head_dim,
        page_size,
        max_num_tokens,
        max_num_seqs,
        pages_per_seq,
        *,
        case=rpa.RpaCase.MIXED,
        **kwargs,
    ):
        sizes = original(
            q_dtype,
            kv_dtype,
            actual_num_q_heads,
            actual_num_kv_heads,
            head_dim,
            page_size,
            max_num_tokens,
            max_num_seqs,
            pages_per_seq,
            case=case,
            **kwargs,
        )
        if case == rpa.RpaCase.MIXED:
            return {**sizes, "bq_csz": min(sizes["bq_csz"], MIXED_BQ_COMPUTE_TOKENS)}
        if case != rpa.RpaCase.DECODE:
            return sizes
        fetch, compute = (align_to(t, page_size) for t in DECODE_BKV_TOKENS)
        bkv_sz = min(sizes["bkv_sz"], fetch)
        bkv_csz = min(sizes["bkv_csz"], compute, bkv_sz)
        # The kernel requires bkv_sz % bkv_csz == 0.
        if bkv_sz % bkv_csz:
            bkv_csz = bkv_sz
        return {**sizes, "bkv_sz": bkv_sz, "bkv_csz": bkv_csz}

    _WRAPPERS.add(get_default_block_sizes)
    rpa.get_default_block_sizes = get_default_block_sizes


def enable_decode_qkv() -> None:
    """Let RPA v3's decode-only steps read the queries straight from the qkv
    projection (`attention_interface.DECODE_QKV_FROM_PROJECTION`): NemotronH's
    attention layers have no positional embedding and no q/k norm, so q, k and v
    reach the kernel as plain slices of `qkv_proj`'s output."""
    from vllm_torchtpu.layers.core import attention_interface

    attention_interface.DECODE_QKV_FROM_PROJECTION = True
