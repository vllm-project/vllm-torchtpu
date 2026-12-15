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
"""Sparse MLA attention with per-head sinks, as a torch op.

Same contract as ``PallasMLAttentionBackendImpl._build_sparse_mla_op`` (the
op the shared MLA impl calls as ``layer.sparse_mla_op``), with the layer's
sink logits folded into each softmax denominator.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, cast

import jax
import torch
from torch.tpu import pallas

from vllm_torchtpu.layers.adapter.attention import sparse_mla_sc_gather_ring
from vllm_torchtpu.models.ernie55.kernels.sparse_mla_sinks import sparse_mla_attention
from vllm_torchtpu.models.vllm.vllm_model_wrapper_context import (
    get_vllm_model_wrapper_context,
)


def build_sink_sparse_mla_op(layer: Any, sinks: torch.Tensor) -> Callable[..., Any]:
    """``op(kv_cache, ql_nope, q_pe, kv_c_normed, k_pe, topk_indices, seq_lens,
    block_tables, query_start_loc, request_distribution) -> [T, H, kv_lora]``.

    Writes this step's latents into the ``(nope, rope)`` cache pair in place.
    ``sinks`` is ``[H]`` f32 (this rank's heads), read at every call.
    """
    vllm_context = get_vllm_model_wrapper_context()
    gather_ring = sparse_mla_sc_gather_ring(vllm_context.vllm_config)
    k_scale = None
    if layer.kv_cache_quantized_dtype is not None:
        _, k_scale, _ = layer.impl._get_kv_scales(layer)

    def _core(
        kv_cache_nope: jax.Array,
        kv_cache_rope: jax.Array,
        ql_nope: jax.Array,
        q_pe: jax.Array,
        kv_c_normed: jax.Array,
        k_pe: jax.Array,
        topk_indices: jax.Array,
        seq_lens: jax.Array,
        block_tables: jax.Array,
        query_start_loc: jax.Array,
        request_distribution: jax.Array,
        attention_sinks: jax.Array,
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        nope_spec, rope_spec = layer.mla_kv_spec
        return sparse_mla_attention(
            ql_nope,
            q_pe,
            kv_c_normed,
            k_pe,
            kv_cache_nope,
            kv_cache_rope,
            topk_indices,
            seq_lens,
            block_tables,
            query_start_loc,
            request_distribution,
            vllm_context.mesh,
            nope_spec,
            rope_spec,
            sm_scale=layer.scale,
            k_scale=k_scale,
            sparsecore_gather_ring=gather_ring,
            attention_sinks=attention_sinks,
        )

    name = layer.layer_name.replace(".", "_")
    jax_op = pallas.jax_op(
        f"pallas::sink_sparse_mla_attention_{name}", _core, donate_argnums=(0, 1)
    )

    def _fake(kv_cache_nope, kv_cache_rope, ql_nope, *args):
        out_shape = (ql_nope.size(0), layer.num_heads, layer.kv_lora_rank)
        return (
            torch.empty_like(kv_cache_nope),
            torch.empty_like(kv_cache_rope),
            torch.empty(out_shape, dtype=ql_nope.dtype, device=ql_nope.device),
        )

    jax_op.register_fake(_fake)

    def op(
        kv_cache: tuple[torch.Tensor, torch.Tensor] | list[torch.Tensor],
        *args: torch.Tensor,
    ) -> torch.Tensor:
        nope_cache, rope_cache = kv_cache
        new_nope, new_rope, outputs = jax_op(nope_cache, rope_cache, *args, sinks)
        nope_cache.copy_(new_nope)
        rope_cache.copy_(new_rope)
        return cast(torch.Tensor, outputs)

    return op
