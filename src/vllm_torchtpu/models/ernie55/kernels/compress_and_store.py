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
"""DeepSeek-V4's ``compress_norm_rope_store``, split into back-to-back calls
when a batch's SMEM scalar-prefetch tables would overflow.

The kernel scalar-prefetches every token's state pages
(``pages_to_buffer_per_token`` words; 33 for HCA at a 4-token state page) plus
four more per-token words into SMEM. ERNIE 5.5 batches 8192 HCA tokens, whose
tables need ~1.2 MB and fail to compile; DeepSeek-V4 recipes batch 2048 tokens
and never reach it. `patch.py` installs `compress_norm_rope_store` in place of
the shared function for ERNIE 5.5 only; each chunk runs the shared kernel
unchanged, and a batch that fits runs it as one call, as before.
"""

from typing import Any

import jax
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.deepseek_v4.compress_and_store import config
from vllm_torchtpu.kernels.deepseek_v4.compress_and_store import (
    kernel as compress_kernel,
)

# Captured at import, before `install` rebinds the module attribute.
_shared_compress_norm_rope_store = compress_kernel.compress_norm_rope_store


def _max_tokens_per_call(cfgs: config.Configs) -> int:
    """Tokens whose scalar-prefetch tables fit in half of SMEM.

    Per token: its state pages, position, kv slot and two first-in-tile
    masks, one 32-bit word each. Half of SMEM is the budget because the
    kernel also keeps its grid scalars and the compiler its own spills there;
    the 8192-token HCA batch that motivated the split needed ~110% of it.
    """
    words_per_token = cfgs.pages_to_buffer_per_token + 4
    budget_words = pltpu.get_tpu_info().smem_capacity_bytes // 2 // 4
    tile_n = cfgs.tile_sizes.tile_n
    return max(tile_n, budget_words // words_per_token // tile_n * tile_n)


def compress_norm_rope_store(
    cache: jax.Array,
    positions: jax.Array,
    block_table: jax.Array,
    token_to_req_indices: jax.Array,
    kv_slot_mapping: jax.Array,
    rms_weight: jax.Array,
    *,
    block_table_stride: int,
    state_block_size: int,
    state_cache: jax.Array | None = None,
    rope_cache: jax.Array | None = None,
    cos_sin: jax.Array | None = None,
    compress_ratio: int,
    overlap: bool,
    quant_block: int = 64,
    rms_eps: float = 1e-6,
    interpret: bool = False,
    name: str = "compress_norm_rope_store",
    seq_along_lane: bool = False,
) -> tuple[jax.Array, jax.Array | None]:
    """The shared kernel's contract; batches over `_max_tokens_per_call` run
    as tile-aligned chunks, so the per-tile masks are unchanged.

    SEQ_ALONG_LANE stages its records across the whole batch in one call (see
    the shared ``kernel_fn``), so it is never split.
    """
    kwargs: dict[str, Any] = dict(
        block_table_stride=block_table_stride,
        state_block_size=state_block_size,
        state_cache=state_cache,
        compress_ratio=compress_ratio,
        overlap=overlap,
        quant_block=quant_block,
        rms_eps=rms_eps,
        interpret=interpret,
    )
    num_tokens = positions.shape[0]
    if not seq_along_lane:
        # The shared kernel's own config for this batch (its first steps).
        head_dim = rms_weight.shape[0]
        state_source = cache if state_cache is None else state_cache
        cfgs = config.Configs.make(
            config.select_mode(head_dim, overlap),
            size_n=num_tokens,
            physical_page_size=cache.shape[1],
            state_physical_page_size=state_source.shape[1],
            state_block_size=state_block_size,
            rms_eps=rms_eps,
            tile_n=4,
            head_dim=head_dim,
            rope_head_dim=0 if cos_sin is None else cos_sin.shape[1],
            compress_ratio=compress_ratio,
            quant_block=quant_block,
            seq_along_lane=False,
        )
        max_tokens = _max_tokens_per_call(cfgs)
        if num_tokens > max_tokens:
            for start in range(0, num_tokens, max_tokens):
                stop = min(start + max_tokens, num_tokens)
                cache, rope_cache = _shared_compress_norm_rope_store(
                    cache,
                    positions[start:stop],
                    block_table,
                    token_to_req_indices[start:stop],
                    kv_slot_mapping[start:stop],
                    rms_weight,
                    rope_cache=rope_cache,
                    cos_sin=None if cos_sin is None else cos_sin[start:stop],
                    name=f"{name}_{start}",
                    **kwargs,
                )
            return cache, rope_cache
    return _shared_compress_norm_rope_store(
        cache,
        positions,
        block_table,
        token_to_req_indices,
        kv_slot_mapping,
        rms_weight,
        rope_cache=rope_cache,
        cos_sin=cos_sin,
        name=name,
        seq_along_lane=seq_along_lane,
        **kwargs,
    )


def install() -> None:
    """Serve the shared DeepSeek-V4 compressor (``compressor_v1`` calls
    ``compress_kernel.compress_norm_rope_store``) with the split; idempotent."""
    compress_kernel.compress_norm_rope_store = compress_norm_rope_store
