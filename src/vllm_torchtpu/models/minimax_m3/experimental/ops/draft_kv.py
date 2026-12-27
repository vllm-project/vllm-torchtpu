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
"""Torch op for the head-major DSpark draft KV write of a pipeline producer
(`kernels.draft_kv_head_major`)."""

import functools
from collections.abc import Callable
from typing import Any

import jax
import torch


@functools.cache
def get_head_major_write_op(
    k_scale: float | None, v_scale: float | None
) -> Callable[..., torch.Tensor]:
    """``(kv_cache, key [T, H, D], value, seq_lens, block_tables,
    query_start_loc) -> new kv_cache``. Build it outside a compiled forward."""
    from torch_tpu._internal import pallas

    from vllm_torchtpu.models.minimax_m3.experimental.kernels import (
        draft_kv_head_major,
    )

    def _write(
        kv_cache: jax.Array,
        key: jax.Array,
        value: jax.Array,
        seq_lens: jax.Array,
        block_tables: jax.Array,
        query_start_loc: jax.Array,
    ) -> jax.Array:
        return draft_kv_head_major.write_head_major(
            kv_cache,
            key,
            value,
            seq_lens,
            block_tables,
            query_start_loc,
            k_scale=k_scale,
            v_scale=v_scale,
        )

    name = f"pallas::minimax_m3_draft_kv_head_major_k{k_scale}_v{v_scale}"
    op = pallas.jax_op(
        name.replace(".", "p").replace("-", "m"), _write, donate_argnums=(0,)
    )
    op.register_fake(lambda kv_cache, *args: torch.empty_like(kv_cache))
    return op


def _scales(attn_layer: Any) -> tuple[float | None, float | None]:
    if not getattr(attn_layer.impl, "kv_cache_quantized_dtype", None):
        return None, None
    return attn_layer._k_scale_float, attn_layer._v_scale_float


# Attribute of the draft attention layer holding its write op. Dynamo ignores
# a `functools.cache` wrapper and traces the wrapped function, so a lookup
# through `get_head_major_write_op` inside a compiled forward would build the
# op there (and `pallas.jax_op` cannot be traced): the forward reads it from
# the layer instead.
_OP_ATTR = "_minimax_head_major_write_op"


def prepare(attn_layer: Any) -> None:
    """Build the layer's write op eagerly (outside any compiled forward) and
    keep it on the layer for `write_context_kv`."""
    setattr(attn_layer, _OP_ATTR, get_head_major_write_op(*_scales(attn_layer)))


def write_context_kv(
    attn_layer: Any, key: torch.Tensor, value: torch.Tensor, attn_metadata: Any
) -> None:
    """Write one draft layer's context K/V (``[T, H * D]``) head-major into
    its cache (`pp_draft_kv_head_major`)."""
    impl = attn_layer.impl
    op = getattr(attn_layer, _OP_ATTR, None)
    if op is None:
        raise RuntimeError(
            "head-major draft KV write op not prepared: call draft_kv.prepare "
            "on the layer before the compiled forward"
        )
    from vllm_torchtpu.core import draft_window

    shape = (key.shape[0], impl.num_kv_heads, impl.head_size)
    kv_cache = attn_layer.kv_cache
    new_cache = op(
        kv_cache,
        key.reshape(shape),
        value.reshape(shape),
        attn_metadata.seq_lens,
        # pp_draft_kv_window: pool blocks -> side slots (unmapped -> dump).
        draft_window.write_tables(
            attn_metadata.block_tables, getattr(attn_layer, "layer_name", None)
        ),
        attn_metadata.query_start_loc,
    )
    kv_cache.copy_(new_cache)
