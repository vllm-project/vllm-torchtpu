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
"""Mistral 3: cut the large-bucket residual all-reduces of the decoder layer,
and fuse a weight-streaming FP8 MLP into one call.

On a large token bucket each decoder layer's two residual all-reduces
(`o_proj`, `down_proj`) are offloaded to the SparseCore while the TensorCore
waits on them with no independent work. Every op of the layer except the
attention kernel is per token, so the layer here does one of two things:

- Sequence parallelism, on buckets `dense_sequence_parallel.use_sequence_parallel`
  admits when the layer's FP8 linears can take pre-quantized activations:
  each all-reduce becomes a reduce-scatter over the token axis, the residual
  adds, RMSNorms and FP8 activation quantization run on this rank's
  `num_tokens // tp_size` rows, and the FP8 rows and their f32 scales are
  all-gathered into `qkv_proj` / `gate_up_proj`. The first layer slices its
  rows from the replicated embedding and the last layer all-gathers the
  hidden states and residual back to `[num_tokens, H]` for the final norm.
  On the largest buckets the layer runs in row chunks (a rank's shard holds
  its rows of each chunk, in chunk order), so one chunk's reduce-scatter on
  the SparseCore runs beside the next chunk's matmuls. Only the reduction
  order of the reduce-scatter differs from the all-reduce.
- Otherwise the per-token ops run on `_NUM_CHUNKS` row chunks: chunk i's
  all-reduce has chunk i+1's matmuls, or the next sublayer of chunk i-1, to
  run beside it. Each row's arithmetic is unchanged.

With TPU_SMALL_ALL_REDUCE_NORM_LINEAR, a decode bucket (at most
`fp8_stream.MAX_ROWS` tokens) runs each all-reduce together with the residual
add, RMSNorm and linear after it as one call
(`small_all_reduce.all_reduce_norm_linear`), whose weight copies start under
the all-reduce: `o_proj`'s with the post-attention norm and the fused MLP, and
the MLP's with the next layer's input norm and `qkv_proj`. Every layer but
the last therefore returns its MLP output before the all-reduce. A
weight-streaming `o_proj` runs in the MLP's call too, each rank's column
chunk of it sent to that rank as soon as it is done, so the all-reduce's
first round runs under the `o_proj` weight stream. The down projection's
column chunks go to their ranks the same way, so the next layer's call
starts from the all-reduce's second round; that second round, the next
layer's input norm and its `qkv_proj` then run in the MLP's call too, whose
`qkv_proj` weight streams right after the down weight. Where the sequence-
parallel path rotates q and k with `rope_qkv_rows`, that call also rotates
them and returns them in the attention kernel's packed inputs, so no XLA op
runs between it and the attention.

`_attention_output` is adapted from upstream vLLM
`vllm/model_executor/models/mistral.py` (`MistralAttention.forward` at
`v0.34.0`), stopping before `o_proj`.
"""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING, Any, NamedTuple, cast

import torch
from vllm.config import get_current_vllm_config
from vllm.distributed import (
    get_tp_group,
    tensor_model_parallel_all_reduce,
    tensor_model_parallel_reduce_scatter,
)
from vllm.model_executor.layers.activation import SiluAndMul
from vllm.model_executor.layers.attention.attention import get_attention_context
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.linear import (
    MergedColumnParallelLinear,
    RowParallelLinear,
)
from vllm.model_executor.models.mistral import (
    MistralAttention,
    MistralDecoderLayer,
    MistralMLP,
)

from vllm_torchtpu import env_override, envs
from vllm_torchtpu.compilation import shape_variants
from vllm_torchtpu.distributed import small_all_reduce
from vllm_torchtpu.kernels.quantized_matmul import fp8_stream
from vllm_torchtpu.kernels.ragged_paged_attention.v3 import rope_inputs
from vllm_torchtpu.layers.adapter import dense_sequence_parallel
from vllm_torchtpu.layers.adapter import rotary_embedding as tpu_rotary_embedding
from vllm_torchtpu.layers.adapter.custom_ops import fp8_linear_op
from vllm_torchtpu.layers.adapter.custom_ops.optimization_barrier_op import (
    ordered_after,
    register_ordered_after_op,
)
from vllm_torchtpu.layers.adapter.custom_ops.query_rows_metadata_op import (
    query_rows_metadata,
    register_query_rows_metadata_ops,
)
from vllm_torchtpu.layers.adapter.custom_ops.rope_qkv_op import (
    register_rope_qkv_ops,
    rope_qkv_rows,
)
from vllm_torchtpu.layers.adapter.linear_common import (
    KEEP_VLLM_LAYOUT_ATTR,
    get_quantized_gated_mlp_op,
    quantized_gated_mlp,
)
from vllm_torchtpu.layers.adapter.quantization.fp8 import VllmFp8LinearMethodTPU
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.models.vllm.vllm_model_wrapper_context import (
    get_vllm_model_wrapper_context,
)
from vllm_torchtpu.rope_in_graph import RopeInGraphSpec, eval_spec_cos_sin

if TYPE_CHECKING:
    from vllm.config import ModelConfig

logger = init_logger(__name__)

_orig_layer_init = MistralDecoderLayer.__init__
_orig_layer_forward = MistralDecoderLayer.forward

_NUM_CHUNKS = 2
_SC_ALL_REDUCE_MIN_BYTES_FLAG = (
    "--xla_tpu_sparse_core_all_reduce_offload_min_size_in_bytes"
)
# Measured on tpu7x at TP8, hidden 12288 (Mistral-Medium-3.5, 8192-token
# bucket, workload microbenchmark): 2, 4 and 8 chunks cut the mixed step time
# 15%, 24% and 20%. Each chunk's bf16 reduce-scatter is offloaded to the
# SparseCore down to 1024 rows; below 2048 rows the per-chunk FP8 matmuls lose
# more than the extra overlap gains.
_SP_NUM_CHUNKS = 4
_SP_CHUNK_MIN_TOKENS_PER_RANK = 256


def _sc_all_reduce_offload_min_bytes() -> int | None:
    """The SparseCore all-reduce offload threshold libtpu gets (`env_override.py`
    sets it per chip family), or None when it is not set."""
    value = env_override.libtpu_flag_value(_SC_ALL_REDUCE_MIN_BYTES_FLAG)
    return int(value) if value else None


def _use_chunked_overlap(layer: MistralDecoderLayer, hidden: torch.Tensor) -> bool:
    """Whether to chunk this bucket: each chunk's all-reduce must still be
    offloaded to the SparseCore (one below the threshold runs on the
    TensorCore and blocks it, so chunking would hide nothing), and every chunk
    must take the same FP8 matmul path as the whole bucket."""
    min_bytes = _sc_all_reduce_offload_min_bytes()
    if (
        min_bytes is None
        or layer.self_attn.o_proj.tp_size <= 1
        or not shape_variants.can_branch_on_token_count()
    ):
        return False
    num_tokens = hidden.shape[0]
    chunk_rows = num_tokens // _NUM_CHUNKS
    # The FP8 linear method's own w8a16_max_rows is read from this same env var
    # (quantization/configs.py); a per-layer value would need reading here.
    w8a16_max_rows = envs.TPU_FP8_LINEAR_W8A16_MAX_ROWS
    stream_max_rows = fp8_stream.MAX_ROWS if envs.TPU_FP8_STREAM_MATMUL_SITES else 0
    return (
        num_tokens % _NUM_CHUNKS == 0
        and chunk_rows * hidden.shape[-1] * hidden.element_size() >= min_bytes
        and not chunk_rows <= w8a16_max_rows < num_tokens
        and not chunk_rows <= stream_max_rows < num_tokens
    )


def _row_chunk(x: torch.Tensor, num_chunks: int, i: int) -> torch.Tensor:
    if num_chunks == 1:
        return x
    # The last chunk takes the rest of the rows, so concatenating the chunks
    # gives back x's own symbolic row count.
    size = x.shape[0] // num_chunks
    end = x.shape[0] if i == num_chunks - 1 else (i + 1) * size
    return x.narrow(0, i * size, end - i * size)


def _row_chunks(x: torch.Tensor, num_chunks: int) -> tuple[torch.Tensor, ...]:
    return tuple(_row_chunk(x, num_chunks, i) for i in range(num_chunks))


def _attention_output(
    attn: MistralAttention, positions: torch.Tensor, qkv: torch.Tensor
) -> torch.Tensor:
    q, k, v = qkv.split([attn.q_size, attn.kv_size, attn.kv_size], dim=-1)
    q, k = attn.rotary_emb(positions, q, k)
    if attn.do_llama_4_scaling:
        attn_scale = attn._get_llama_4_attn_scale(positions)
        q = (q * attn_scale).to(q.dtype)
    return attn.attn(q, k, v)


def _ropes_into_attention_inputs(attn: MistralAttention) -> bool:
    """Whether sequence-parallel row chunks of this attention can have their
    q and k rotated by `rope_qkv_rows`, straight into the attention kernel's
    input layouts: the rotary embedding is the TPU FP32 NeoX rotation of
    whole heads, whose arithmetic that kernel repeats, on `[cos | sin]` rows
    evaluated in-graph or read from a full-width table. Decided at layer
    init; the chunk's rows and heads are checked per trace
    (`rope_inputs.supports`)."""
    rope = cast("Any", attn.rotary_emb)
    if not (
        envs.TPU_ROPE_INTO_ATTENTION_INPUTS
        and tpu_rotary_embedding.uses_fp32_rotation(rope)
        and rope.is_neox_style
        and rope.rotary_dim == attn.head_dim
        and not attn.do_llama_4_scaling
    ):
        return False
    spec = getattr(rope, "_in_graph_spec", None)
    if spec is None:
        # Not compacted (`_maybe_compact_neox_rope_cache`).
        return rope.cos_sin_cache.shape[-1] == attn.head_dim
    return (
        isinstance(spec, RopeInGraphSpec)
        and spec.is_neox_style
        and not spec.is_mrope
        and spec.rotary_dim == attn.head_dim
    )


def _cos_sin_rows(
    attn: MistralAttention, positions: torch.Tensor, qkv: torch.Tensor
) -> torch.Tensor:
    """`[cos | sin]` rows of `positions` as the rotary embedding's forward
    gives them for a query of `qkv`'s dtype: evaluated in-graph
    (`in_graph_spec_forward`) or read from the table (`_rotary_forward_fp32`)."""
    rope = cast("Any", attn.rotary_emb)
    spec = getattr(rope, "_in_graph_spec", None)
    if spec is None:
        return rope._match_cos_sin_cache_dtype(qkv).index_select(0, positions)
    return eval_spec_cos_sin(
        spec, positions, qkv.dtype if spec.match_query_dtype else spec.cache_dtype
    )


def _attention_input_views(
    q_packed: torch.Tensor, kv_packed: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """q, k and v from `rope_qkv_rows`' buffers, as views: XLA folds the
    attention kernel's own reshape of q, and its concatenation of k and v along
    the head, back into the buffers."""
    num_tokens = kv_packed.shape[0]
    kv_rows = kv_packed.view(num_tokens, 1, -1)
    head_dim = kv_packed.shape[-1]
    return (
        q_packed.view(num_tokens, -1),
        kv_rows[..., :head_dim],
        kv_rows[..., head_dim:],
    )


def _chunk_attention(
    attn: MistralAttention,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    positions: torch.Tensor,
    block: int,
) -> torch.Tensor:
    """Attention of row block `block` of the step, whose queries, keys and
    values are `q`, `k` and `v` and whose positions are `positions`: the
    backend's kernel on the step's metadata cut to those rows
    (`query_rows_metadata`). Run in row order."""
    metadata, layer, kv_cache, _ = get_attention_context(attn.attn.layer_name)
    # The other buckets' traces first use these graph inputs in the backend's
    # kernel call (`PallasAttentionBackendImpl.forward`), in its argument
    # order; use them so here too, so this trace lifts them in that order:
    # shape_variants hands buckets only between traces with the same graph
    # inputs. A block-major pool's kernel takes the bundle and the layer's
    # index in place of the layer's cache.
    bundle = get_vllm_model_wrapper_context().kv_cache_bundle
    caches = (
        (kv_cache,) if bundle is None else (bundle, layer.impl._bundle_layer_idx_tensor)
    )
    for t in (
        *caches,
        metadata.seq_lens,
        metadata.block_tables,
        metadata.query_start_loc,
        metadata.request_distribution,
    ):
        t.view(t.shape)
    seq_lens, block_tables, query_start_loc, distribution = query_rows_metadata(
        metadata.seq_lens,
        metadata.block_tables,
        metadata.query_start_loc,
        metadata.request_distribution,
        positions,
        block,
    )
    rows_metadata = dataclasses.replace(
        metadata,
        seq_lens=seq_lens,
        block_tables=block_tables,
        query_start_loc=query_start_loc,
        request_distribution=distribution,
    )
    return layer.impl.forward(layer, q, k, v, kv_cache, rows_metadata)


def _mlp_stream_sites(mlp: MistralMLP) -> bool:
    """What `_streams_whole_mlp` can check while the layer is built (all but
    the loaded weights' scale layout)."""
    linears = (mlp.gate_up_proj, mlp.down_proj)
    return (
        isinstance(mlp.act_fn, SiluAndMul)
        # A LoRA wrapper adds its delta in its own forward, which this path skips.
        and isinstance(mlp.gate_up_proj, MergedColumnParallelLinear)
        and isinstance(mlp.down_proj, RowParallelLinear)
        and all(
            getattr(linear.quant_method, "stream_max_rows", 0) > 0
            and getattr(linear.quant_method, "w8a16_max_rows", 0) == 0
            and linear.params_dtype == torch.bfloat16
            and linear.bias is None
            and not getattr(linear, KEEP_VLLM_LAYOUT_ATTR, False)
            for linear in linears
        )
    )


def _streams_whole_mlp(mlp: MistralMLP) -> bool:
    """Whether both MLP linears are weight-streaming FP8 sites
    (TPU_FP8_STREAM_MATMUL_SITES) with K-major per-channel bf16-activation
    weights, no W8A16 opt-in and no bias, so the MLP can run as one fused call."""
    return _mlp_stream_sites(mlp) and all(
        linear.weight_scale.dim() == 1 for linear in (mlp.gate_up_proj, mlp.down_proj)
    )


def _mlp_forward(mlp: MistralMLP, x: torch.Tensor) -> torch.Tensor:
    """`MistralMLP.forward`, with the gate_up, SiluAndMul and down of a
    weight-streaming MLP in one op (one weight stream at decode)."""
    if not _streams_whole_mlp(mlp):
        return mlp(x)
    gate_up, down = mlp.gate_up_proj, mlp.down_proj
    out = quantized_gated_mlp(
        x, gate_up.weight, gate_up.weight_scale, down.weight, down.weight_scale
    )
    if down.reduce_results and down.tp_size > 1:
        out = tensor_model_parallel_all_reduce(out)
    return out


def _fp8_bf16_linear(linear: Any) -> bool:
    """A bias-free FP8 linear with bf16 activations, no W8A16 opt-in and the
    canonical K-major layout (its scale layout is known only once loaded)."""
    method = linear.quant_method
    return (
        isinstance(method, VllmFp8LinearMethodTPU)
        and method.w8a16_max_rows == 0
        and linear.params_dtype == torch.bfloat16
        and linear.bias is None
        and not getattr(linear, KEEP_VLLM_LAYOUT_ATTR, False)
    )


def _supports_norm_linear(layer: MistralDecoderLayer) -> bool:
    """What `_uses_norm_linear` can check while the layer is built: the flag,
    TP > 1 without pipeline stages, LoRA or a drafter reading hidden states
    between layers (each would see an MLP output before its all-reduce),
    weighted RMSNorms around bias-free row-parallel `o_proj` / `down_proj`,
    an FP8 `qkv_proj` and a weight-streaming MLP."""
    if not (
        envs.TPU_SMALL_ALL_REDUCE_NORM_LINEAR and envs.TPU_SMALL_ALL_REDUCE_MAX_BYTES
    ):
        return False
    vllm_config = get_current_vllm_config()
    speculative_config = vllm_config.speculative_config
    attn, mlp = layer.self_attn, layer.mlp
    norms = (layer.input_layernorm, layer.post_attention_layernorm)
    return (
        attn.o_proj.tp_size > 1
        and layer.ada_rms_norm_t_cond is None
        and vllm_config.parallel_config.pipeline_parallel_size == 1
        and vllm_config.lora_config is None
        and (speculative_config is None or speculative_config.method == "ngram")
        and all(
            isinstance(norm, RMSNorm)
            and norm.has_weight
            and norm.variance_size_override is None
            for norm in norms
        )
        and all(
            proj.bias is None and proj.reduce_results and proj.input_is_parallel
            for proj in (attn.o_proj, mlp.down_proj)
        )
        and _fp8_bf16_linear(attn.qkv_proj)
        and _mlp_stream_sites(mlp)
    )


def _uses_norm_linear(layer: MistralDecoderLayer, num_tokens: int) -> bool:
    """Whether this bucket runs `_norm_linear_forward`: a decode bucket of a
    model whose layers all passed `_supports_norm_linear`, with per-channel
    FP8 weights and the all-reduce ops built for these shapes. Each layer
    reduces the previous one's MLP output, so every layer must decide alike:
    what is checked here (weight dtype and scale rank from the model's one
    quantization config, the shapes, the armed ops) is the same for every
    layer of a model."""
    if not (
        cast("Any", layer)._tpu_sp.norm_linear
        and num_tokens <= fp8_stream.MAX_ROWS
        and shape_variants.can_branch_on_token_count()
    ):
        return False
    attn, mlp = layer.self_attn, layer.mlp
    qkv = attn.qkv_proj
    if not (
        qkv.weight.dtype == torch.float8_e4m3fn
        and qkv.weight_scale.dim() == 1
        and _streams_whole_mlp(mlp)
    ):
        return False
    ranks = tuple(int(r) for r in get_tp_group().ranks)
    hidden = layer.input_layernorm.weight.shape[0]
    gate_up, down = mlp.gate_up_proj, mlp.down_proj
    return small_all_reduce.norm_linear_supported(
        ranks,
        layer.input_layernorm.variance_epsilon,
        hidden,
        attn.qkv_proj.weight.shape[1],
    ) and small_all_reduce.norm_linear_supported(
        ranks,
        layer.post_attention_layernorm.variance_epsilon,
        hidden,
        gate_up.weight.shape[1],
        down.weight.shape[1],
    )


def _folds_o_proj(layer: MistralDecoderLayer) -> bool:
    """Whether `_norm_linear_forward` runs `o_proj` inside the MLP's call: a
    weight-streaming FP8 site (as `quantized_matmul` would stream it at
    these rows) with per-channel scales that the call takes."""
    o_proj = layer.self_attn.o_proj
    if not (
        _fp8_bf16_linear(o_proj)
        and getattr(o_proj.quant_method, "stream_max_rows", 0) >= fp8_stream.MAX_ROWS
        and o_proj.weight.dtype == torch.float8_e4m3fn
        and o_proj.weight_scale.dim() == 1
    ):
        return False
    mlp = layer.mlp
    norm = layer.post_attention_layernorm
    return small_all_reduce.norm_linear_supported(
        tuple(int(r) for r in get_tp_group().ranks),
        norm.variance_epsilon,
        norm.weight.shape[0],
        mlp.gate_up_proj.weight.shape[1],
        mlp.down_proj.weight.shape[1],
        o_proj.weight.shape[0],
    )


def _mlp_output_in_parts(layer: MistralDecoderLayer) -> bool:
    """Whether `_norm_linear_forward` returns a layer's MLP output (all but
    the last layer's) as the all-reduce's first round, each rank's column
    chunk sent to it while the down weight streams, for the next layer's
    `qkv_proj` call to finish. Every layer decides alike: it reads only
    what all layers of a model share."""
    attn, mlp = layer.self_attn, layer.mlp
    ranks = tuple(int(r) for r in get_tp_group().ranks)
    hidden = layer.input_layernorm.weight.shape[0]
    kx = attn.o_proj.weight.shape[0] if _folds_o_proj(layer) else None
    return small_all_reduce.norm_linear_supported(
        ranks,
        layer.input_layernorm.variance_epsilon,
        hidden,
        attn.qkv_proj.weight.shape[1],
        parts=True,
    ) and small_all_reduce.norm_linear_supported(
        ranks,
        layer.post_attention_layernorm.variance_epsilon,
        hidden,
        mlp.gate_up_proj.weight.shape[1],
        mlp.down_proj.weight.shape[1],
        kx,
        parts=True,
    )


def _mlp_ropes_next_qkv(layer: MistralDecoderLayer) -> bool:
    """Whether a layer's MLP call that runs the next layer's `qkv_proj`
    (`_mlp_runs_next_qkv`) also rotates its q and k as `rope_qkv_rows` does,
    into the attention kernel's packed inputs (TPU_ROPE_INTO_ATTENTION_INPUTS):
    one k head and an even number of q heads of 128 per rank. Every layer
    decides alike: it reads only what all layers of a model share."""
    attn = layer.self_attn
    return cast("Any", layer)._tpu_tail_rope and small_all_reduce.norm_linear_supported(
        tuple(int(r) for r in get_tp_group().ranks),
        layer.post_attention_layernorm.variance_epsilon,
        layer.post_attention_layernorm.weight.shape[0],
        layer.mlp.gate_up_proj.weight.shape[1],
        layer.mlp.down_proj.weight.shape[1],
        attn.o_proj.weight.shape[0] if _folds_o_proj(layer) else None,
        parts=True,
        n3=attn.qkv_proj.weight.shape[1],
        rope=True,
    )


def _mlp_runs_next_qkv(layer: MistralDecoderLayer) -> bool:
    """Whether a layer's MLP call (all but the last layer's) also finishes
    its all-reduce and runs the next layer's input norm and `qkv_proj`, so
    the next layer starts from its `qkv_proj` output. Every layer decides
    alike: it reads only what all layers of a model share."""
    if not _mlp_output_in_parts(layer):
        return False
    attn, mlp = layer.self_attn, layer.mlp
    norm = layer.post_attention_layernorm
    kx = attn.o_proj.weight.shape[0] if _folds_o_proj(layer) else None
    return (
        layer.input_layernorm.variance_epsilon == norm.variance_epsilon
        and small_all_reduce.norm_linear_supported(
            tuple(int(r) for r in get_tp_group().ranks),
            norm.variance_epsilon,
            norm.weight.shape[0],
            mlp.gate_up_proj.weight.shape[1],
            mlp.down_proj.weight.shape[1],
            kx,
            parts=True,
            n3=attn.qkv_proj.weight.shape[1],
        )
    )


class _AttentionInputs(NamedTuple):
    """A layer's rotated q and k, with v, in the attention kernel's packed
    inputs (`rope_qkv_rows`' layouts), as the previous layer's MLP call
    returns them (`_mlp_ropes_next_qkv`)."""

    q: torch.Tensor
    kv: torch.Tensor


def _norm_linear_forward(
    layer: MistralDecoderLayer,
    positions: torch.Tensor,
    hidden_states: torch.Tensor | _AttentionInputs,
    residual: torch.Tensor | None,
) -> tuple[torch.Tensor | _AttentionInputs, torch.Tensor]:
    """The upstream layer with each all-reduce, the residual add, RMSNorm and
    linear after it in one call. `hidden_states` is the previous layer's MLP
    output before its all-reduce (as its first round, given
    `_mlp_output_in_parts`), except the first layer's embedding; every layer
    but the last returns its own that way. Given `_mlp_runs_next_qkv`, it is
    instead this layer's `qkv_proj` output, and every layer but the last
    returns the next one's, rotated into `_AttentionInputs` given
    `_mlp_ropes_next_qkv`."""
    attn, mlp = layer.self_attn, layer.mlp
    norm = layer.input_layernorm
    parts = _mlp_output_in_parts(layer)
    runs_next_qkv = _mlp_runs_next_qkv(layer)
    if residual is None:
        assert isinstance(hidden_states, torch.Tensor)
        residual = hidden_states
        qkv = attn.qkv_proj(norm(hidden_states))[0]
    elif runs_next_qkv:
        qkv = hidden_states
    else:
        assert isinstance(hidden_states, torch.Tensor)
        qkv, residual = small_all_reduce.all_reduce_norm_linear(
            hidden_states,
            residual,
            norm.weight,
            norm.variance_epsilon,
            attn.qkv_proj.weight,
            attn.qkv_proj.weight_scale,
            parts=parts,
        )
    if isinstance(qkv, _AttentionInputs):
        attn_out = attn.attn(*_attention_input_views(qkv.q, qkv.kv))
    else:
        attn_out = _attention_output(attn, positions, qkv)
    o_proj = attn.o_proj
    front: tuple[torch.Tensor, torch.Tensor] | tuple[()] = ()
    if _folds_o_proj(layer):
        front = (o_proj.weight, o_proj.weight_scale)
    else:
        assert o_proj.quant_method is not None
        attn_out = o_proj.quant_method.apply(o_proj, attn_out, None)
    norm = layer.post_attention_layernorm
    gate_up, down = mlp.gate_up_proj, mlp.down_proj
    last = cast("Any", layer)._tpu_sp_last
    # Read in the order the unfused layers read them (every trace of a model
    # must lift its parameters in one order): the next layer's last.
    mlp_args = (
        norm.weight,
        norm.variance_epsilon,
        gate_up.weight,
        gate_up.weight_scale,
        down.weight,
        down.weight_scale,
    )
    tail = None
    cos_sin = None
    if runs_next_qkv and not last:
        nxt = cast("Any", layer)._tpu_sp_next
        qkv_proj = nxt.self_attn.qkv_proj
        tail = (nxt.input_layernorm.weight, qkv_proj.weight, qkv_proj.weight_scale)
        if _mlp_ropes_next_qkv(layer):
            cos_sin = _cos_sin_rows(nxt.self_attn, positions, attn_out)
    outs = small_all_reduce.all_reduce_norm_linear(
        attn_out,
        residual,
        *mlp_args,
        *front,
        parts=parts and not last,
        tail=tail,
        cos_sin=cos_sin,
    )
    if cos_sin is not None:
        q, kv, residual = outs
        return _AttentionInputs(q, kv), residual
    out, residual = outs
    if last:
        out = tensor_model_parallel_all_reduce(out)
    return out, residual


def _chunked_forward(
    layer: MistralDecoderLayer,
    positions: torch.Tensor,
    hidden_states: torch.Tensor,
    residual: torch.Tensor | None,
    num_chunks: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The upstream layer with its per-token ops on `num_chunks` row chunks.

    Every bucket runs this, one chunk where chunking does not pay: the traces
    of one model must lift the same graph inputs, in the same order, for
    shape_variants to hand buckets between them, and one code path for every
    bucket guarantees that where the upstream forward beside it would not.
    """
    attn = layer.self_attn
    # Per-chunk ops do not tie these row counts to one symbol the way the
    # upstream forward's whole-tensor ops do.
    num_tokens = hidden_states.shape[0]
    if residual is not None:
        torch._check(residual.shape[0] == num_tokens)
    hidden_chunks = _row_chunks(hidden_states, num_chunks)
    residual_chunks = (
        hidden_chunks if residual is None else _row_chunks(residual, num_chunks)
    )
    qkv_chunks = []
    residuals = []
    for h, r in zip(hidden_chunks, residual_chunks, strict=True):
        if residual is None:
            h = layer.input_layernorm(h)
        else:
            h, r = layer.input_layernorm(h, r)
        qkv_chunks.append(attn.qkv_proj(h)[0])
        residuals.append(r)
    torch._check(positions.shape[0] == num_tokens)
    attn_out = _attention_output(attn, positions, torch.cat(qkv_chunks))

    outputs = []
    for i, a in enumerate(_row_chunks(attn_out, num_chunks)):
        h, residuals[i] = layer.post_attention_layernorm(
            attn.o_proj(a)[0], residuals[i]
        )
        outputs.append(_mlp_forward(layer.mlp, h))
    return torch.cat(outputs), torch.cat(residuals)


def _supports_sequence_parallel(layer: MistralDecoderLayer) -> bool:
    """Whether the layer can run sequence parallel: TP > 1 without pipeline
    stages, context parallelism, LoRA or a drafter (each would see this rank's
    token shard; ngram reads none), bias-free row-parallel `o_proj` /
    `down_proj`, and FP8 `qkv_proj` / `gate_up_proj` the pre-quantized matmul
    takes on every sequence-parallel bucket. Otherwise the layer keeps the
    all-reduce path, with the same results."""
    vllm_config = get_current_vllm_config()
    parallel_config = vllm_config.parallel_config
    speculative_config = vllm_config.speculative_config
    attn, mlp = layer.self_attn, layer.mlp
    tp_size = attn.o_proj.tp_size
    if (
        tp_size <= 1
        or layer.ada_rms_norm_t_cond is not None
        or parallel_config.pipeline_parallel_size > 1
        or parallel_config.prefill_context_parallel_size > 1
        or parallel_config.decode_context_parallel_size > 1
        or vllm_config.lora_config is not None
        or (speculative_config is not None and speculative_config.method != "ngram")
        or any(
            proj.bias is not None or not proj.input_is_parallel
            for proj in (attn.o_proj, mlp.down_proj)
        )
    ):
        return False
    min_tokens = tp_size * dense_sequence_parallel.MIN_TOKENS_PER_RANK
    for linear in (attn.qkv_proj, mlp.gate_up_proj):
        if not isinstance(linear.quant_method, VllmFp8LinearMethodTPU):
            return False
        try:
            dense_sequence_parallel.validate_fp8_linear_for_sp(
                linear, min_tokens=min_tokens
            )
        except NotImplementedError as e:
            logger.warning_once(
                "Mistral 3: no sequence parallelism, the residual all-reduces stay: %s",
                e,
            )
            return False
    return True


class _ModelSequenceParallel:
    """Whether one model's layers run sequence parallel: all of them or none,
    since the first layer slices the embedding and only the last gathers; and
    likewise whether they may run `_norm_linear_forward`, since each layer
    reduces the previous one's MLP output."""

    def __init__(self) -> None:
        self.enabled = True
        self.norm_linear = True


# The model whose layers are being built, and its last layer built: vLLM
# builds a model's layers (one pipeline stage's) in layer order. Read only
# while layers are constructed; each layer keeps its model's object.
_building: _ModelSequenceParallel | None = None
_building_last_layer: MistralDecoderLayer | None = None


def _patched_layer_init(self: MistralDecoderLayer, *args: Any, **kwargs: Any) -> None:
    global _building, _building_last_layer
    _orig_layer_init(self, *args, **kwargs)
    layer = cast("Any", self)
    prev = _building_last_layer
    if _building is None or prev is None or self.layer_idx <= prev.layer_idx:
        _building = _ModelSequenceParallel()
    elif self.layer_idx == prev.layer_idx + 1:
        # Read by `_norm_linear_forward` and `_sequence_parallel_forward` for
        # the next layer's weights; kept out of the module tree (the previous
        # layer does not own this one).
        prev.__dict__["_tpu_sp_next"] = self
    _building_last_layer = self
    if self.layer_idx == 0:
        # A per-rank buffer, not a Python int, so every rank traces one graph.
        self.register_buffer(
            "_tpu_sp_tp_rank",
            torch.tensor(
                [self.self_attn.o_proj.tp_rank],
                dtype=torch.int32,
                device=self.input_layernorm.weight.device,
            ),
            persistent=False,
        )
    if _building.enabled and _supports_sequence_parallel(self):
        fp8_linear_op.register_fp8_linear_ops()
        register_ordered_after_op()
        register_rope_qkv_ops(1)
        register_query_rows_metadata_ops(_SP_NUM_CHUNKS)
    else:
        _building.enabled = False
    if _building.norm_linear and _supports_norm_linear(self):
        for norm in (self.input_layernorm, self.post_attention_layernorm):
            small_all_reduce.request_norm_linear(norm.variance_epsilon)
    else:
        _building.norm_linear = False
    layer._tpu_sp = _building
    rope_inputs_ok = _ropes_into_attention_inputs(self.self_attn)
    layer._tpu_sp_rope_rows = _building.enabled and rope_inputs_ok
    # Read by `_mlp_ropes_next_qkv`, with the geometry the tail call rotates.
    layer._tpu_tail_rope = (
        rope_inputs_ok
        and self.self_attn.num_kv_heads == 1
        and self.self_attn.num_heads % 2 == 0
        and self.self_attn.head_dim == rope_inputs.HEAD_DIM
    )
    num_layers = get_current_vllm_config().model_config.hf_text_config.num_hidden_layers
    layer._tpu_sp_last = self.layer_idx == num_layers - 1
    if layer._tpu_sp_last and _building.enabled:
        logger.info(
            "Mistral 3: sequence-parallel decoder layers on large buckets "
            "(rope into attention inputs: %s).",
            layer._tpu_sp_rope_rows,
        )


def _sequence_parallel_chunks(layer: MistralDecoderLayer, num_tokens: int) -> int:
    """`_SP_NUM_CHUNKS` row chunks on buckets of at least
    `_SP_CHUNK_MIN_TOKENS_PER_RANK` tokens per rank a chunk, so one chunk's
    reduce-scatter, offloaded to the SparseCore, runs beside another chunk's
    matmuls; else 1."""
    tp_size = layer.self_attn.o_proj.tp_size
    if (
        num_tokens % (_SP_NUM_CHUNKS * tp_size)
        or num_tokens // (_SP_NUM_CHUNKS * tp_size) < _SP_CHUNK_MIN_TOKENS_PER_RANK
    ):
        return 1
    return _SP_NUM_CHUNKS


# The next layer's chunk 0, gathered by the layer before it: the gathered FP8
# rows and scales of its input norm, and its residual.
_NextChunk = tuple[torch.Tensor, torch.Tensor, torch.Tensor]
_Residual = torch.Tensor | tuple[torch.Tensor, _NextChunk]


def _sequence_parallel_forward(
    layer: MistralDecoderLayer,
    positions: torch.Tensor,
    hidden_states: torch.Tensor,
    residual: _Residual | None,
    num_chunks: int,
) -> tuple[torch.Tensor, _Residual]:
    """The upstream layer on this rank's token shard, in `num_chunks` row
    chunks. A shard holds this rank's rows of each chunk, in chunk order, so
    the all-gather of chunk i gives chunk i's rows in order. `hidden_states`
    and `residual` are shards, except the first layer's replicated
    embedding.

    With chunks, every layer but the last also runs the next layer's input
    norm, quantization and all-gather of chunk 0 (once its own chunk 0 is
    reduce-scattered), before its last chunk's reduce-scatter, and returns
    them with its residual: the SparseCore runs collectives one at a time, in
    issue order, so that gather fills the SparseCore's wait for the last
    chunk's MLP, and the next layer's first `qkv_proj` no longer waits behind
    the last reduce-scatter."""
    attn = layer.self_attn
    mlp = layer.mlp
    tp_size = attn.o_proj.tp_size
    num_tokens = positions.shape[0]
    chunk_tokens = num_tokens // num_chunks
    carried: _NextChunk | None = None
    if isinstance(residual, tuple):
        residual, carried = residual
    gathers_next = num_chunks > 1 and not cast("Any", layer)._tpu_sp_last
    hidden_chunks: list[torch.Tensor | None]
    if residual is None:
        rank = cast("torch.Tensor", layer._tpu_sp_tp_rank)
        residuals = [
            dense_sequence_parallel.slice_token_shard(c, chunk_tokens, rank, tp_size)
            for c in _row_chunks(hidden_states, num_chunks)
        ]
        hidden_chunks = [layer.input_layernorm(r) for r in residuals]
    else:
        hidden_chunks, residuals = [], []
        for i, (h, r) in enumerate(
            zip(
                _row_chunks(hidden_states, num_chunks),
                _row_chunks(residual, num_chunks),
                strict=True,
            )
        ):
            if i == 0 and carried is not None:
                hidden_chunks.append(None)
                residuals.append(carried[2])
                continue
            h, r = layer.input_layernorm(h, r)
            hidden_chunks.append(h)
            residuals.append(r)
    qkv_chunks: list[torch.Tensor] = []
    rows_prev: torch.Tensor | None = None
    scales_prev: torch.Tensor | None = None
    rope_rows = (
        num_chunks > 1
        and cast("Any", layer)._tpu_sp_rope_rows
        and rope_inputs.supports(
            chunk_tokens, attn.num_heads, attn.num_kv_heads, attn.head_dim
        )
    )
    attn_chunks: list[torch.Tensor] = []
    for i, h in enumerate(hidden_chunks):
        if h is None:
            assert carried is not None
            rows_prev, scales = carried[0], carried[1]
        else:
            if scales_prev is not None:
                # Chunk i quantizes after chunk i-1, so XLA does not fuse the
                # chunks' quantizations into one op that waits for the last
                # chunk (the previous layer's last reduce-scatter): each
                # chunk's gather is issued as soon as its rows are reduced.
                h = ordered_after(h, scales_prev)
            rows_prev, scales = dense_sequence_parallel.quantize_all_gather(
                h, chunk_tokens
            )
        scales_prev = scales
        qkv = dense_sequence_parallel.apply_prequantized_fp8_linear(
            attn.qkv_proj, rows_prev, scales
        )
        if not rope_rows:
            qkv_chunks.append(qkv)
            continue
        # Each chunk is rotated right after its qkv_proj, so the rotation runs
        # while the next chunk's all-gather is in flight. `positions` is cut
        # only here: vLLM's split graph orders its inputs by first use, and
        # every other trace first uses it after the qkv weights.
        chunk_positions = _row_chunk(positions, num_chunks, i)
        cos_sin = _cos_sin_rows(attn, chunk_positions, qkv)
        # Each chunk's attention runs on its own query rows (its keys follow
        # the earlier chunks' in the cache), so a chunk's o_proj and
        # reduce-scatter need only its own rows of the previous layer.
        attn_inputs = rope_qkv_rows(qkv, cos_sin, None, 0, 1)
        attn_chunks.append(
            _chunk_attention(
                attn, *_attention_input_views(*attn_inputs), chunk_positions, i
            )
        )
    if not rope_rows:
        attn_chunks = list(
            _row_chunks(
                _attention_output(attn, positions, torch.cat(qkv_chunks)), num_chunks
            )
        )
    assert attn.o_proj.quant_method is not None
    assert mlp.down_proj.quant_method is not None
    outputs: list[torch.Tensor] = []
    mlp_rows_prev: torch.Tensor | None = None
    next_chunk: _NextChunk | None = None
    for i, a in enumerate(attn_chunks):
        last_chunk = i == num_chunks - 1
        partial = attn.o_proj.quant_method.apply(attn.o_proj, a, None)
        if mlp_rows_prev is not None:
            # Chunk i's reduce-scatter after chunk i-1's MLP all-gather (so
            # after chunk i-1's reduce-scatter, which XLA would otherwise
            # combine it with): it then runs beside chunk i-1's MLP matmuls.
            partial = ordered_after(partial, mlp_rows_prev)
        elif rope_rows:
            # Chunk 0's attention ends before the last chunk's qkv all-gather:
            # its reduce-scatter waits for that gather rather than delaying it
            # (and the attention of the chunks after it) on the SparseCore.
            assert rows_prev is not None
            partial = ordered_after(partial, rows_prev)
        h = tensor_model_parallel_reduce_scatter(partial, 0)
        if rope_rows and i < num_chunks - 2:
            # Its rows are used after the next chunk's attention, so the
            # reduce-scatter runs beside that attention rather than the
            # TensorCore waiting on it in between (XLA prices the Pallas
            # matmuls and attention there at zero). Not for the last two
            # chunks: XLA already overlaps them with the MLP matmuls.
            h = ordered_after(h, attn_chunks[i + 1])
        h, residuals[i] = layer.post_attention_layernorm(h, residuals[i])
        mlp_rows_prev, mlp_scales = dense_sequence_parallel.quantize_all_gather(
            h, chunk_tokens
        )
        if last_chunk and next_chunk is not None:
            # The next layer's chunk 0 is quantized before this chunk's MLP, so
            # its gather can be issued while the MLP runs.
            mlp_rows_prev = ordered_after(mlp_rows_prev, next_chunk[1])
        gate_up = dense_sequence_parallel.apply_prequantized_fp8_linear(
            mlp.gate_up_proj, mlp_rows_prev, mlp_scales
        )
        partial = mlp.down_proj.quant_method.apply(
            mlp.down_proj, mlp.act_fn(gate_up), None
        )
        if outputs:
            partial = ordered_after(partial, outputs[-1])
        if last_chunk and next_chunk is not None:
            # ... and that gather goes to the SparseCore before this
            # reduce-scatter.
            partial = ordered_after(partial, next_chunk[0])
        outputs.append(tensor_model_parallel_reduce_scatter(partial, 0))
        if i == 0 and gathers_next:
            nxt = cast("Any", layer)._tpu_sp_next
            next_h, next_residual = nxt.input_layernorm(outputs[0], residuals[0])
            next_chunk = (
                *dense_sequence_parallel.quantize_all_gather(next_h, chunk_tokens),
                next_residual,
            )
    if not cast("Any", layer)._tpu_sp_last:
        if next_chunk is None:
            return torch.cat(outputs), torch.cat(residuals)
        return torch.cat(outputs), (torch.cat(residuals), next_chunk)
    # One all-gather a chunk for both: the final norm adds them itself. With
    # chunks, each starts after the last chunk's reduce-scatter, rather than
    # sharing the SparseCore with it.
    hidden_size = outputs[0].shape[-1]
    gathered = []
    for h, r in zip(outputs, residuals, strict=True):
        rows = torch.cat([h, r], dim=-1)
        if num_chunks > 1:
            rows = ordered_after(rows, outputs[-1])
        gathered.append(dense_sequence_parallel.all_gather_tokens(rows, chunk_tokens))
    both = torch.cat(gathered)
    hidden_states, residual = both.split(hidden_size, dim=-1)
    return hidden_states, residual


def _forward(
    self: MistralDecoderLayer,
    positions: torch.Tensor,
    hidden_states: torch.Tensor,
    residual: _Residual | None,
    t_cond: torch.Tensor | None = None,
) -> tuple[torch.Tensor, _Residual]:
    layer = cast("Any", self)
    num_tokens = positions.shape[0]
    tp_size = self.self_attn.o_proj.tp_size
    if layer._tpu_sp.enabled and dense_sequence_parallel.use_sequence_parallel(
        num_tokens, tp_size
    ):
        num_chunks = _sequence_parallel_chunks(self, num_tokens)
        return _sequence_parallel_forward(
            self, positions, hidden_states, residual, num_chunks
        )
    # Only a sequence-parallel layer hands the next one its chunk 0.
    assert not isinstance(residual, tuple)
    if self.ada_rms_norm_t_cond is not None:
        return _orig_layer_forward(self, positions, hidden_states, residual, t_cond)
    if layer._tpu_sp.enabled:
        if residual is None:
            # Lifts the rank buffer where the sequence-parallel trace slices
            # with it: shape_variants hands buckets only between traces with
            # the same graph inputs.
            hidden_states = dense_sequence_parallel.replicated_tokens(
                hidden_states, num_tokens, layer._tpu_sp_tp_rank
            )
        if _uses_norm_linear(self, num_tokens):
            return _norm_linear_forward(self, positions, hidden_states, residual)
        return _chunked_forward(self, positions, hidden_states, residual, 1)
    if _uses_norm_linear(self, num_tokens):
        return _norm_linear_forward(self, positions, hidden_states, residual)
    num_chunks = _NUM_CHUNKS if _use_chunked_overlap(self, hidden_states) else 1
    return _chunked_forward(self, positions, hidden_states, residual, num_chunks)


def maybe_patch_mistral3(model_config: ModelConfig | None = None) -> bool | None:
    """Patches `MistralDecoderLayer` for Mistral 3 text models."""
    if model_config is None or model_config.hf_text_config.model_type != "ministral3":
        return False
    MistralDecoderLayer.__init__ = _patched_layer_init
    MistralDecoderLayer.forward = _forward
    logger.info(
        "Applied TPU patch: Mistral 3 sequence parallelism / chunked residual "
        "all-reduce overlap."
    )
    if envs.TPU_FP8_STREAM_MATMUL_SITES:
        get_quantized_gated_mlp_op()  # build now: Dynamo cannot trace its Lock
        logger.info(
            "Mistral 3: an MLP whose gate_up and down are both "
            "TPU_FP8_STREAM_MATMUL_SITES runs as one fused weight-streaming call."
        )
    return None
