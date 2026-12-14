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
"""Out-of-tree (OOT) custom operator layers and wrappers for
Multi-Head Latent Attention (MLA)."""

import re
from typing import Any, cast

import jax
import jax.numpy as jnp
import torch
from torch.nn import Parameter
from torch_tpu._internal import pallas
from vllm.compilation import backends as vllm_compilation_backends
from vllm.config import CacheConfig, get_current_vllm_config_or_none
from vllm.distributed import tensor_model_parallel_all_reduce
from vllm.forward_context import get_forward_context
from vllm.model_executor.layers.attention import mla_attention
from vllm.model_executor.layers.attention.attention import get_attention_context
from vllm.model_executor.layers.attention.mla_attention import MLAAttention
from vllm.model_executor.layers.linear import (
    ColumnParallelLinear,
    DCPGroupColumnParallelLinear,
)
from vllm.model_executor.layers.mla import MLAModules, MultiHeadLatentAttentionWrapper
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.model_executor.layers.rotary_embedding import RotaryEmbedding
from vllm.model_executor.layers.rotary_embedding.common import rotate_gptj, rotate_neox
from vllm.model_executor.layers.rotary_embedding.deepseek_scaling_rope import (
    DeepseekScalingRotaryEmbedding,
)
from vllm.model_executor.layers.sparse_attn_indexer import SparseAttnIndexer
from vllm.model_executor.models.deepseek_v2 import DeepseekV32IndexerCache, Indexer
from vllm.model_executor.utils import replace_parameter
from vllm.v1.attention.backend import AttentionType
from vllm.v1.attention.backends.mla.indexer import DeepseekV32IndexerBackend
from vllm.v1.attention.backends.mla.prefill import selector

from vllm_torchtpu import envs
from vllm_torchtpu.distributed.dcp import (
    dcp_lane_operand,
    dcp_rank_operand,
    get_dcp_group,
    get_or_create_dcp_mesh,
)
from vllm_torchtpu.kernels import fused_add_rmsnorm
from vllm_torchtpu.kernels.deepseek_v4.streamindex_topk import (
    DCP_AXIS_NAME,
    KVLayout,
    coalesced_kv_append,
    coalesced_kv_append_dcp,
    cp_rank_as_data,
    get_kv_cache_shape,
    indexer_kv_layout,
    kv_cache_append,
    streamindex_topk,
    streamindex_topk_dcp,
    verify_share,
)
from vllm_torchtpu.kernels.deepseek_v4.streamindex_topk.config import (
    register_indexer_layer,
)
from vllm_torchtpu.kernels.experimental.pcp_streaming_rpa.vllm_adapter import (
    pcp_streaming_jax_op,
)
from vllm_torchtpu.kernels.mla import pack_latent
from vllm_torchtpu.kernels.mla.absorb_q import (
    HEAD_TAIL_LANES,
    absorb_q,
    absorb_q_rope,
)
from vllm_torchtpu.kernels.mla.absorb_q import MIN_TOKENS as ABSORB_Q_MIN_TOKENS
from vllm_torchtpu.kernels.mla.kv_cache_utils import OOB_PAGE, _row_positions
from vllm_torchtpu.kernels.mla.project_uv import (
    can_use_fused_project_uv_quant,
    fused_project_uv_quant,
)
from vllm_torchtpu.kernels.quantized_matmul import fp8_skinny
from vllm_torchtpu.kernels.quantized_matmul.fp8_prequant import (
    can_use_prequantized_matmul_pallas,
    prequantized_matmul_pallas,
)
from vllm_torchtpu.layers.adapter import small_all_reduce_op
from vllm_torchtpu.layers.adapter.attention import (
    TPU_STR_DTYPE_TO_TORCH_DTYPE,
    PallasMLAttentionBackendImpl,
    VllmTPUDeepseekV32IndexerBackend,
    _retain_buffers,
    fused_qb_flat_q_enabled,
    sparse_flat_q_enabled,
    uses_query_replication,
    uv_before_merge_runs,
)
from vllm_torchtpu.layers.adapter.linear_common import (
    DCP_ROWS_ATTR,
    FP8_PALLAS_HBM_PIN_ATTR,
    FP8_PALLAS_N_ATTR,
    FP8_PALLAS_SCALE,
    FP8_PALLAS_WEIGHT,
    KEEP_VLLM_LAYOUT_ATTR,
    PREQUANT_ATTR,
    WEIGHT_FLIPPED_ATTR,
    NormQkvaOutput,
    PrequantSlot,
    _fp8_linear_pallas_hbm_pinned_jax,
    _fp8_linear_pallas_jax,
    _prequantized_matmul_jax,
    _quantized_matmul_jax,
    get_prequantized_matmul_op,
    is_xla_fp8_projection,
    prequantized_matmul,
)
from vllm_torchtpu.layers.adapter.quantization.configs import should_quantize_on_load
from vllm_torchtpu.layers.core.attention_metadata import AttentionMetadata
from vllm_torchtpu.layers.core.quantization import quantize_tensor
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.utils import fresh_buffer, get_shared_jax_op, synchronize_tensors

logger = init_logger(__name__)


def _after_jax(x: jax.Array, dep: jax.Array) -> jax.Array:
    """`x`, ordered after `dep`: an edge for the scheduler, with no data."""
    return jax.lax.optimization_barrier((x, dep))[0]


def _fake_after(x: torch.Tensor, dep: torch.Tensor) -> torch.Tensor:
    return torch.empty_like(x)


# Registered at import: Dynamo cannot trace a lock-guarded registration.
_after = pallas.jax_op("pallas::after", _after_jax)
_after.register_fake(_fake_after)


def _standalone_fused_qb_absorb_jax(
    q_c: jax.Array,
    w_qb: jax.Array,
    s_qb: jax.Array,
    w_uk_t: jax.Array,
    *,
    flat_out: bool = False,
) -> tuple[jax.Array, jax.Array]:
    """Standalone `q_b_proj + absorb_q_head` for prefill layers without a
    token split (e.g. dense MLP layers 0..2 or when TPU_PREFILL_SEQ_PARALLEL=0)."""
    from vllm_torchtpu.kernels.mla.absorb_q import (
        absorb_q_head,
        can_use_fused_qb_absorb,
        fused_qb_absorb,
    )
    from vllm_torchtpu.kernels.quantized_matmul.util import (
        quantize_tensor as jax_quantize_tensor,
    )
    from vllm_torchtpu.kernels.quantized_matmul.util import (
        xla_prequantized_matmul,
    )

    q_q, q_scale = jax_quantize_tensor(q_c, w_qb.dtype)
    w_uk_bf16 = w_uk_t.astype(jnp.bfloat16)
    if can_use_fused_qb_absorb(
        q_q, q_scale, w_qb, s_qb, w_uk_bf16, flat_out=flat_out
    ):
        return fused_qb_absorb(
            q_q, q_scale, w_qb, s_qb, w_uk_bf16, flat_out=flat_out
        )
    q_proj = xla_prequantized_matmul(q_q, q_scale, w_qb, s_qb, jnp.bfloat16)
    ql_nope, q_pe = absorb_q_head(q_proj, w_uk_bf16)
    if flat_out:
        return ql_nope.reshape(ql_nope.shape[0], -1), q_pe.reshape(q_pe.shape[0], -1)
    return ql_nope, q_pe


def _standalone_fused_qb_absorb_flat_jax(
    q_c: jax.Array,
    w_qb: jax.Array,
    s_qb: jax.Array,
    w_uk_t: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    return _standalone_fused_qb_absorb_jax(
        q_c, w_qb, s_qb, w_uk_t, flat_out=True
    )


def _fake_standalone_fused_qb_absorb(
    q_c: torch.Tensor,
    w_qb: torch.Tensor,
    s_qb: torch.Tensor,
    w_uk_t: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    del w_qb, s_qb
    t = q_c.shape[0]
    heads, _, rank_dim = w_uk_t.shape
    return (
        q_c.new_empty((t, heads, rank_dim)),
        q_c.new_empty((t, heads, HEAD_TAIL_LANES)),
    )


def _fake_standalone_fused_qb_absorb_flat(
    q_c: torch.Tensor,
    w_qb: torch.Tensor,
    s_qb: torch.Tensor,
    w_uk_t: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    del w_qb, s_qb
    t = q_c.shape[0]
    heads, _, rank_dim = w_uk_t.shape
    return (
        q_c.new_empty((t, heads * rank_dim)),
        q_c.new_empty((t, heads * HEAD_TAIL_LANES)),
    )


_STANDALONE_FUSED_QB_ABSORB_OP = pallas.jax_op(
    "pallas::mla_standalone_fused_qb_absorb", _standalone_fused_qb_absorb_jax
)
_STANDALONE_FUSED_QB_ABSORB_OP.register_fake(_fake_standalone_fused_qb_absorb)

_STANDALONE_FUSED_QB_ABSORB_FLAT_OP = pallas.jax_op(
    "pallas::mla_standalone_fused_qb_absorb_flat",
    _standalone_fused_qb_absorb_flat_jax,
)
_STANDALONE_FUSED_QB_ABSORB_FLAT_OP.register_fake(
    _fake_standalone_fused_qb_absorb_flat
)


def _standalone_prequant_fused_qb_absorb_jax(
    q_q: jax.Array,
    q_scale: jax.Array,
    w_qb: jax.Array,
    s_qb: jax.Array,
    w_uk_t: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """Standalone prequantized `q_b_proj + absorb_q_head` for decode/mixed
    non-overlap backbone layers (e.g. `skip_topk`)."""
    from vllm_torchtpu.kernels.mla.absorb_q import (
        absorb_q_full,
        can_use_fused_qb_absorb,
        fused_qb_absorb,
    )
    from vllm_torchtpu.kernels.quantized_matmul.util import xla_prequantized_matmul

    q_s_f32 = q_scale.astype(jnp.float32).reshape(-1)
    s_qb_f32 = s_qb.astype(jnp.float32).reshape(-1)
    w_uk_bf16 = w_uk_t.astype(jnp.bfloat16)
    if can_use_fused_qb_absorb(q_q, q_s_f32, w_qb, s_qb_f32, w_uk_bf16, min_tokens=16):
        return fused_qb_absorb(q_q, q_s_f32, w_qb, s_qb_f32, w_uk_bf16)
    q_proj = xla_prequantized_matmul(
        q_q, q_s_f32.reshape(q_q.shape[0], 1), w_qb, s_qb_f32, jnp.bfloat16
    )
    return absorb_q_full(q_proj, w_uk_bf16)


def _fake_standalone_prequant_fused_qb_absorb(
    q_q: torch.Tensor,
    q_scale: torch.Tensor,
    w_qb: torch.Tensor,
    s_qb: torch.Tensor,
    w_uk_t: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    del q_scale, w_qb, s_qb
    t = q_q.shape[0]
    heads, _, rank_dim = w_uk_t.shape
    return (
        w_uk_t.new_empty((t, heads, rank_dim)),
        w_uk_t.new_empty((t, heads, HEAD_TAIL_LANES)),
    )


_STANDALONE_PREQUANT_FUSED_QB_ABSORB_OP = pallas.jax_op(
    "pallas::mla_standalone_prequant_fused_qb_absorb",
    _standalone_prequant_fused_qb_absorb_jax,
)
_STANDALONE_PREQUANT_FUSED_QB_ABSORB_OP.register_fake(
    _fake_standalone_prequant_fused_qb_absorb
)


def _standalone_fused_qb_absorb_rope_jax(
    q_c: jax.Array,
    w_qb: jax.Array,
    s_qb: jax.Array,
    w_uk_t: jax.Array,
    rope_tab: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """`absorb_q_rope(xla_quantized_matmul(q_c, w_qb, s_qb), w_uk_t, rope_tab)`,
    with q_b in the same kernel (fused_qb_absorb) where that kernel serves the
    shapes: q is never written to HBM. Same bits either way."""
    from vllm_torchtpu.kernels.quantized_matmul.util import (
        quantize_tensor as jax_quantize_tensor,
    )

    q_q, q_scale = jax_quantize_tensor(q_c, w_qb.dtype)
    return _prequant_qb_absorb_rope(q_q, q_scale, w_qb, s_qb, w_uk_t, rope_tab)


def _prequant_qb_absorb_rope(
    q_q: jax.Array,
    q_scale: jax.Array,
    w_qb: jax.Array,
    s_qb: jax.Array,
    w_uk_t: jax.Array,
    rope_tab: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """`_standalone_fused_qb_absorb_rope_jax` from q_c's fp8 rows and their
    per-row scale, `[T, 1]` or `[T]`."""
    from vllm_torchtpu.kernels.mla.absorb_q import (
        can_use_fused_qb_absorb,
        fused_qb_absorb,
    )
    from vllm_torchtpu.kernels.quantized_matmul.util import (
        xla_prequantized_matmul,
    )

    w_uk_bf16 = w_uk_t.astype(jnp.bfloat16)
    if can_use_fused_qb_absorb(q_q, q_scale, w_qb, s_qb, w_uk_bf16):
        return fused_qb_absorb(q_q, q_scale, w_qb, s_qb, w_uk_bf16, rope_tab=rope_tab)
    q_proj = xla_prequantized_matmul(
        q_q, q_scale.reshape(-1, 1), w_qb, s_qb, jnp.bfloat16
    )
    return absorb_q_rope(q_proj, w_uk_bf16, rope_tab)


def _fake_standalone_fused_qb_absorb_rope(
    q_c: torch.Tensor,
    w_qb: torch.Tensor,
    s_qb: torch.Tensor,
    w_uk_t: torch.Tensor,
    rope_tab: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    del s_qb, rope_tab
    heads, nope, rank = w_uk_t.shape
    rope = w_qb.shape[1] // heads - nope
    t = q_c.shape[0]
    return q_c.new_empty((t, heads, rank)), q_c.new_empty((t, heads, rope))


_STANDALONE_FUSED_QB_ABSORB_ROPE_OP = pallas.jax_op(
    "pallas::mla_standalone_fused_qb_absorb_rope",
    _standalone_fused_qb_absorb_rope_jax,
)
_STANDALONE_FUSED_QB_ABSORB_ROPE_OP.register_fake(_fake_standalone_fused_qb_absorb_rope)

_qa_norm_qb_absorb_rope_ops: dict[float, Any] = {}


def _qa_norm_qb_absorb_rope_op(eps: float) -> Any:
    """TPU_PREFILL_QA_NORM_QB_ROPE's torch op:
    `_STANDALONE_FUSED_QB_ABSORB_ROPE_OP(q_a_layernorm(qkv[:, :q_lora_rank]), ...)`
    with q_a's norm and fp8 quant in one pass over the qkv_a output
    (`fused_add_rmsnorm.rms_norm_quant`, bit for bit the norm + quantize_tensor
    it replaces), so the normed q_c is never written. Built with the model,
    outside Dynamo."""
    op = _qa_norm_qb_absorb_rope_ops.get(eps)
    if op is not None:
        return op

    def fn(
        qkv: jax.Array,
        qa_weight: jax.Array,
        w_qb: jax.Array,
        s_qb: jax.Array,
        w_uk_t: jax.Array,
        rope_tab: jax.Array,
    ) -> tuple[jax.Array, jax.Array]:
        _, q_q, q_scale = fused_add_rmsnorm.rms_norm_quant(
            qkv, qa_weight, eps=eps, quant_dtype=w_qb.dtype, flat_scale=True
        )
        return _prequant_qb_absorb_rope(q_q, q_scale, w_qb, s_qb, w_uk_t, rope_tab)

    def fake(qkv, qa_weight, w_qb, s_qb, w_uk_t, rope_tab):
        del qa_weight
        return _fake_standalone_fused_qb_absorb_rope(
            qkv, w_qb, s_qb, w_uk_t, rope_tab
        )

    tag = f"{float(eps):.3e}".replace(".", "p").replace("-", "m").replace("+", "")
    op = pallas.jax_op(f"pallas::mla_qa_norm_qb_absorb_rope_{tag}", fn)
    op.register_fake(fake)
    _qa_norm_qb_absorb_rope_ops[eps] = op
    return op


def _fake_absorb_q_rope(
    q2d: torch.Tensor, w_uk_t: torch.Tensor, rope_tab: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    del rope_tab
    heads, nope, rank = w_uk_t.shape
    tokens = q2d.shape[0]
    rope = q2d.shape[1] // heads - nope
    return q2d.new_empty((tokens, heads, rank)), q2d.new_empty((tokens, heads, rope))


# TPU_MLA_ABSORB_Q_FROM_HEAD without query replication: the q absorption and the
# q_pe rope in one read of the q_b output.
_ABSORB_Q_ROPE_OP = pallas.jax_op("pallas::mla_absorb_q_rope", absorb_q_rope)
_ABSORB_Q_ROPE_OP.register_fake(_fake_absorb_q_rope)


def _uv_quant_oproj_jax(
    latent: jax.Array, w_uv: jax.Array, w_o: jax.Array, s_o: jax.Array
) -> jax.Array:
    """`o_proj(bmm(latent, W_UV))` for TPU_PREFILL_UV_QUANT_OPROJ: latent
    `[T, H, kv_lora_rank]`, W_UV `[H, kv_lora_rank, v_head_dim]` (bf16), o_proj's
    per-channel fp8 weight `[H * v_head_dim, N]` and scale `[N]`."""
    x_q, x_scale = fused_project_uv_quant(latent, w_uv, w_o.dtype)
    return prequantized_matmul_pallas(x_q, x_scale, w_o, s_o, latent.dtype)


def _fake_uv_quant_oproj(
    latent: torch.Tensor, w_uv: torch.Tensor, w_o: torch.Tensor, s_o: torch.Tensor
) -> torch.Tensor:
    del w_uv, s_o
    return latent.new_empty((latent.shape[0], w_o.shape[1]))


_pack_latent_ops: dict[tuple[int, int, int], Any] = {}


def _pack_latent_op(kv_offset: int, kv_rank: int, rope_dim: int) -> Any:
    """The TPU_MLA_PACK_LATENT torch op for one kv_a projection layout
    (`pack_latent.pack_latent`), built with the model, outside Dynamo."""
    key = (kv_offset, kv_rank, rope_dim)
    op = _pack_latent_ops.get(key)
    if op is not None:
        return op

    def fn(
        qkv: jax.Array, inv_rms: jax.Array, norm_weight: jax.Array, cos_sin: jax.Array
    ) -> tuple[jax.Array, jax.Array]:
        return pack_latent.pack_latent(
            qkv,
            inv_rms,
            norm_weight,
            cos_sin,
            kv_offset=kv_offset,
            kv_rank=kv_rank,
            rope_dim=rope_dim,
        )

    def fake(qkv, inv_rms, norm_weight, cos_sin):
        del inv_rms, norm_weight, cos_sin
        words = pack_latent.WORD_BYTES
        tokens = qkv.shape[0]
        return (
            qkv.new_empty((tokens, kv_rank // words), dtype=torch.uint32),
            qkv.new_empty((tokens, rope_dim // words), dtype=torch.uint32),
        )

    op = pallas.jax_op(f"pallas::mla_pack_latent_{kv_offset}_{kv_rank}_{rope_dim}", fn)
    op.register_fake(fake)
    _pack_latent_ops[key] = op
    return op


# TPU_PREFILL_QA_NORM_QUANT's smallest bucket: at 1024 tokens XLA prefetches
# the qkv_a output around the kernel and the bucket is slower.
QA_NORM_QUANT_MIN_TOKENS = 2048
_qa_norm_quant_ops: dict[float, Any] = {}


def _qa_norm_quant_op(eps: float) -> Any:
    """The TPU_PREFILL_QA_NORM_QUANT torch op: `(q_c, q_c_fp8, scale)` of the
    q latent columns of a qkv_a output (`fused_add_rmsnorm.rms_norm_quant`),
    built with the model, outside Dynamo."""
    op = _qa_norm_quant_ops.get(eps)
    if op is not None:
        return op

    def fn(
        qkv: jax.Array, weight: jax.Array
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        return fused_add_rmsnorm.rms_norm_quant(qkv, weight, eps=eps, emit_y=True)

    def fake(qkv, weight):
        tokens, hidden = qkv.shape[0], weight.shape[0]
        return (
            qkv.new_empty((tokens, hidden)),
            qkv.new_empty((tokens, hidden), dtype=torch.float8_e4m3fn),
            qkv.new_empty((tokens, 1), dtype=torch.float32),
        )

    tag = f"{float(eps):.3e}".replace(".", "p").replace("-", "m").replace("+", "")
    op = pallas.jax_op(f"pallas::mla_qa_norm_quant_{tag}", fn)
    op.register_fake(fake)
    _qa_norm_quant_ops[eps] = op
    return op


def _uv_quant_jax(latent: jax.Array, w_uv: jax.Array) -> tuple[jax.Array, jax.Array]:
    """`_uv_quant_oproj_jax` without o_proj, for TPU_PREFILL_OPROJ_NORM:
    o_proj's fp8 rows `[T, H * v_head_dim]` and their scale `[T, 1]`."""
    return fused_project_uv_quant(latent, w_uv, jnp.float8_e4m3fn)


def _fake_uv_quant(
    latent: torch.Tensor, w_uv: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    rows, width = latent.shape[0], w_uv.shape[0] * w_uv.shape[2]
    return (
        latent.new_empty((rows, width), dtype=torch.float8_e4m3fn),
        latent.new_empty((rows, 1), dtype=torch.float32),
    )


_UV_QUANT_OP = pallas.jax_op("pallas::mla_uv_quant", _uv_quant_jax)
_UV_QUANT_OP.register_fake(_fake_uv_quant)

# TPU_PREFILL_UV_QUANT_OPROJ's smallest bucket.
UV_QUANT_MIN_TOKENS = 512
_UV_QUANT_OPROJ_OP = pallas.jax_op("pallas::mla_uv_quant_oproj", _uv_quant_oproj_jax)
_UV_QUANT_OPROJ_OP.register_fake(_fake_uv_quant_oproj)


def _uv_quant_oproj_fits(tokens: int, attn_layer, o_proj) -> bool:
    """Whether a bucket of `tokens` takes TPU_PREFILL_UV_QUANT_OPROJ: a backbone
    prefill bucket (from UV_QUANT_MIN_TOKENS), a bf16 W_UV without a scale, an
    o_proj that is `xla_quantized_matmul` with no all-reduce after it (TP 1),
    and shapes both kernels serve. Static at trace time, so the attention op is
    told before it runs to return the latent."""
    w_uv = getattr(attn_layer, "W_UV", None)
    if (
        vllm_compilation_backends.model_tag != "backbone"
        or tokens <= envs.bucket_gate_edge(UV_QUANT_MIN_TOKENS)
        or w_uv is None
        or w_uv.dim() != 3
        or w_uv.dtype != torch.bfloat16
        or getattr(attn_layer, "W_UV_scale", None) is not None
        or getattr(o_proj, "tp_size", 1) != 1
        or not is_xla_fp8_projection(o_proj)
    ):
        return False
    heads, latent_dim, v_head_dim = w_uv.shape
    k, n = o_proj.weight.shape
    return (
        k == heads * v_head_dim
        and can_use_fused_project_uv_quant(tokens, heads, latent_dim, v_head_dim)
        and can_use_prequantized_matmul_pallas(tokens, k, n)
    )


_DECODE_QB_PAIRS_OPS: dict[tuple[Any, ...], Any] = {}


def _get_decode_qb_absorb_pairs_op(
    mesh: Any,
    world: int,
    lane_axis: str | None,
    multi_lane: bool,
    *,
    prequant: bool,
):
    """Build or fetch the sharded 2-way intra-chip head-sharded `fused_qb_absorb` op."""
    from jax.sharding import PartitionSpec as P

    from vllm_torchtpu.distributed.sharded_jax_op import sharded_jax_op
    from vllm_torchtpu.kernels.mla.absorb_q import (
        absorb_q_full,
        can_use_fused_qb_absorb,
        can_use_fused_qb_absorb_chip_pairs,
        fused_qb_absorb,
        fused_qb_absorb_chip_pairs,
    )
    from vllm_torchtpu.kernels.quantized_matmul.util import (
        quantize_tensor as jax_quantize_tensor,
        xla_prequantized_matmul,
    )

    key = (id(mesh), world, lane_axis, multi_lane, prequant)
    cached = _DECODE_QB_PAIRS_OPS.get(key)
    if cached is not None:
        return cached

    spec = P(DCP_AXIS_NAME)
    out_specs = (spec, spec)
    eff_lane_axis = lane_axis if (lane_axis is not None and lane_axis in mesh.axis_names) else None

    if prequant:

        def _body_pq(q_q, q_scale, w_qb, s_qb, w_uk_t, rank, lane=None):
            q_s_f32 = (
                q_scale
                if q_scale.dtype == jnp.float32
                else q_scale.astype(jnp.float32)
            )
            s_qb_f32 = (
                s_qb if s_qb.dtype == jnp.float32 else s_qb.astype(jnp.float32)
            )
            w_uk_bf16 = w_uk_t.astype(jnp.bfloat16)
            if can_use_fused_qb_absorb_chip_pairs(
                q_q,
                w_qb,
                s_qb_f32,
                w_uk_bf16,
                num_cores=world,
                prequant=True,
                q_scale=q_s_f32,
            ):
                return fused_qb_absorb_chip_pairs(
                    q_q,
                    w_qb,
                    s_qb_f32,
                    w_uk_bf16,
                    rank,
                    num_cores=world,
                    axis=DCP_AXIS_NAME,
                    lane_axis=eff_lane_axis,
                    lane=lane,
                    q_scale=q_s_f32,
                )
            q_s_1d = (
                q_s_f32[:, 0]
                if (q_s_f32.ndim == 2 and q_s_f32.shape[1] > 1)
                else q_s_f32.reshape(-1)
            )
            s_qb_1d = s_qb_f32.reshape(-1)
            if can_use_fused_qb_absorb(
                q_q, q_s_1d, w_qb, s_qb_1d, w_uk_bf16, min_tokens=16
            ):
                return fused_qb_absorb(q_q, q_s_1d, w_qb, s_qb_1d, w_uk_bf16)
            q_proj = xla_prequantized_matmul(
                q_q, q_s_1d.reshape(q_q.shape[0], 1), w_qb, s_qb_1d, jnp.bfloat16
            )
            return absorb_q_full(q_proj, w_uk_bf16)

        if multi_lane:
            in_specs = (spec,) * 7

            def fn_pq(
                q_q: jax.Array,
                q_scale: jax.Array,
                w_qb: jax.Array,
                s_qb: jax.Array,
                w_uk_t: jax.Array,
                rank: jax.Array,
                lane: jax.Array,
            ) -> tuple[jax.Array, jax.Array]:
                return jax.shard_map(
                    _body_pq,
                    mesh=mesh,
                    in_specs=in_specs,
                    out_specs=out_specs,
                    check_vma=False,
                )(q_q, q_scale, w_qb, s_qb, w_uk_t, rank, lane)

            def fake_pq(q_q, q_scale, w_qb, s_qb, w_uk_t, rank, lane):
                del q_scale, w_qb, s_qb, rank, lane
                t = q_q.shape[0]
                heads, _, rank_dim = w_uk_t.shape
                return (
                    w_uk_t.new_empty((t, heads, rank_dim)),
                    w_uk_t.new_empty((t, heads, HEAD_TAIL_LANES)),
                )

            op_name = f"pallas::mla_decode_qb_absorb_pairs_pq_l_{world}"
        else:
            in_specs = (spec,) * 6

            def fn_pq(
                q_q: jax.Array,
                q_scale: jax.Array,
                w_qb: jax.Array,
                s_qb: jax.Array,
                w_uk_t: jax.Array,
                rank: jax.Array,
            ) -> tuple[jax.Array, jax.Array]:
                return jax.shard_map(
                    lambda a, b, c, d, e, rk: _body_pq(a, b, c, d, e, rk),
                    mesh=mesh,
                    in_specs=in_specs,
                    out_specs=out_specs,
                    check_vma=False,
                )(q_q, q_scale, w_qb, s_qb, w_uk_t, rank)

            def fake_pq(q_q, q_scale, w_qb, s_qb, w_uk_t, rank):
                del q_scale, w_qb, s_qb, rank
                t = q_q.shape[0]
                heads, _, rank_dim = w_uk_t.shape
                return (
                    w_uk_t.new_empty((t, heads, rank_dim)),
                    w_uk_t.new_empty((t, heads, HEAD_TAIL_LANES)),
                )

            op_name = f"pallas::mla_decode_qb_absorb_pairs_pq_{world}"

        op = sharded_jax_op(
            op_name,
            fn_pq,
            mesh=mesh,
            input_partition_specs=in_specs,
            output_partition_specs=out_specs,
            fake=fake_pq,
        )
    else:

        def _body_bf16(q_c, w_qb, s_qb, w_uk_t, rank, lane=None):
            s_qb_f32 = (
                s_qb if s_qb.dtype == jnp.float32 else s_qb.astype(jnp.float32)
            )
            w_uk_bf16 = w_uk_t.astype(jnp.bfloat16)
            if can_use_fused_qb_absorb_chip_pairs(
                q_c,
                w_qb,
                s_qb_f32,
                w_uk_bf16,
                num_cores=world,
                prequant=False,
            ):
                return fused_qb_absorb_chip_pairs(
                    q_c,
                    w_qb,
                    s_qb_f32,
                    w_uk_bf16,
                    rank,
                    num_cores=world,
                    axis=DCP_AXIS_NAME,
                    lane_axis=eff_lane_axis,
                    lane=lane,
                )
            s_qb_1d = s_qb_f32.reshape(-1)
            q_q, q_scale = jax_quantize_tensor(q_c, w_qb.dtype)
            q_proj = xla_prequantized_matmul(
                q_q, q_scale, w_qb, s_qb_1d, jnp.bfloat16
            )
            return absorb_q_full(q_proj, w_uk_bf16)

        if multi_lane:
            in_specs = (spec,) * 6

            def fn_bf16(
                q_c: jax.Array,
                w_qb: jax.Array,
                s_qb: jax.Array,
                w_uk_t: jax.Array,
                rank: jax.Array,
                lane: jax.Array,
            ) -> tuple[jax.Array, jax.Array]:
                return jax.shard_map(
                    _body_bf16,
                    mesh=mesh,
                    in_specs=in_specs,
                    out_specs=out_specs,
                    check_vma=False,
                )(q_c, w_qb, s_qb, w_uk_t, rank, lane)

            def fake_bf16(q_c, w_qb, s_qb, w_uk_t, rank, lane):
                del w_qb, s_qb, rank, lane
                t = q_c.shape[0]
                heads, _, rank_dim = w_uk_t.shape
                return (
                    w_uk_t.new_empty((t, heads, rank_dim)),
                    w_uk_t.new_empty((t, heads, HEAD_TAIL_LANES)),
                )

            op_name = f"pallas::mla_decode_qb_absorb_pairs_bf16_l_{world}"
        else:
            in_specs = (spec,) * 5

            def fn_bf16(
                q_c: jax.Array,
                w_qb: jax.Array,
                s_qb: jax.Array,
                w_uk_t: jax.Array,
                rank: jax.Array,
            ) -> tuple[jax.Array, jax.Array]:
                return jax.shard_map(
                    lambda a, b, c, d, rk: _body_bf16(a, b, c, d, rk),
                    mesh=mesh,
                    in_specs=in_specs,
                    out_specs=out_specs,
                    check_vma=False,
                )(q_c, w_qb, s_qb, w_uk_t, rank)

            def fake_bf16(q_c, w_qb, s_qb, w_uk_t, rank):
                del w_qb, s_qb, rank
                t = q_c.shape[0]
                heads, _, rank_dim = w_uk_t.shape
                return (
                    w_uk_t.new_empty((t, heads, rank_dim)),
                    w_uk_t.new_empty((t, heads, HEAD_TAIL_LANES)),
                )

            op_name = f"pallas::mla_decode_qb_absorb_pairs_bf16_{world}"

        op = sharded_jax_op(
            op_name,
            fn_bf16,
            mesh=mesh,
            input_partition_specs=in_specs,
            output_partition_specs=out_specs,
            fake=fake_bf16,
        )

    _DECODE_QB_PAIRS_OPS[key] = op
    return op


def arm_decode_qb_absorb_pairs(model: torch.nn.Module) -> int:
    """TPU_DECODE_FUSED_QB_ABSORB_CHIP_PAIRS: arm standalone decode MLA wrappers
    to shard `q_b_proj + absorb_q` 2-way across each physical TPU chip's two
    cores (zero ICI traffic, 2x weight HBM reduction). Call on the target model
    only, after post-load hooks and before warmup."""
    from vllm.distributed.parallel_state import get_tp_group
    from vllm_torchtpu.distributed.dcp import DCP_LANE_AXIS_NAME
    from vllm_torchtpu.layers.adapter.cp_mla_attention import _dcp_chip_pairs_ok

    dcp_group = get_dcp_group()
    if dcp_group is None:
        return 0
    world = int(dcp_group.world_size)
    if world < 2 or world % 2 != 0:
        return 0
    tp_group = get_tp_group()
    if tuple(int(r) for r in tp_group.ranks) != tuple(int(r) for r in dcp_group.ranks):
        return 0
    mesh = get_or_create_dcp_mesh()
    if int(mesh.shape[DCP_AXIS_NAME]) != world or not _dcp_chip_pairs_ok(
        mesh, dcp_group
    ):
        return 0

    lane_axes = tuple(a for a in mesh.axis_names if a != DCP_AXIS_NAME)
    lane_axis = lane_axes[0] if lane_axes else DCP_LANE_AXIS_NAME
    multi_lane = lane_axis in mesh.axis_names and int(mesh.shape[lane_axis]) > 1
    rank_t = dcp_rank_operand(torch.device("tpu"))
    lane_t = dcp_lane_operand(torch.device("tpu")) if multi_lane else None

    op_pq = _get_decode_qb_absorb_pairs_op(
        mesh, world, lane_axis, multi_lane, prequant=True
    )
    op_bf16 = _get_decode_qb_absorb_pairs_op(
        mesh, world, lane_axis, multi_lane, prequant=False
    )

    n = 0
    for w in model.modules():
        if not isinstance(w, VllmTPUMultiHeadLatentAttentionWrapper):
            continue
        if (
            not w.dcp_q_replicate
            or w.q_b_proj is None
            or not getattr(w, "decode_prologue", False)
            or not getattr(w, "_rope_neox_permuted", False)
            or w.qk_head_dim % 128 != 0
            or (w.qb_absorb_overlap and not (envs.TPU_QB_OVERLAP_HONORS_SKIP_TOPK and w.skip_topk))
            or (w.qb_overlap and not (envs.TPU_QB_OVERLAP_HONORS_SKIP_TOPK and w.skip_topk))
        ):
            continue
        w_uk_t = _w_uk_t_for_absorb(w.mla_attn, w.dcp_q_replicate)
        if w_uk_t is None or w_uk_t.shape[0] % 32 != 0:
            continue
        operands = _qb_absorb_operands(w.q_b_proj, use_prequant=True)
        if operands is None or operands[2] != "prequant":
            continue
        _, qb_s, _ = operands
        w.register_buffer("_qb_pairs_rank", rank_t, persistent=False)
        if lane_t is not None:
            w.register_buffer("_qb_pairs_lane", lane_t, persistent=False)
        w.register_buffer(
            "_qb_pairs_sqb",
            qb_s.detach().float().reshape(1, -1).clone(),
            persistent=False,
        )
        w._qb_pairs_op_pq = op_pq
        w._qb_pairs_op_bf16 = op_bf16
        n += 1
    return n

# Skip indexer scoring when every sequence in the batch is shorter than
# `index_topk`, where the top-k is the identity and the scores decide nothing.
# The guard is batch-wide, so this fires during warmup and on short-context
# traffic and not at all once any request in the batch is past `index_topk`
# tokens.
STREAMIDX_ENABLE_EARLY_EXIT = True
# StreamIdx block sizes as (decode, prefill, MIXED), tuned by microbenchmark.
STREAMIDX_KV_PAGES_PER_BLOCK = (2, 2, 2)
STREAMIDX_QUERIES_PER_BLOCK = (1, 128, 128)
# MIXED-pass KV pages per block for small buckets when only the bq knob is set.
STREAMIDX_SMALL_BUCKET_DEFAULT_BKVP = 8
# Small-bucket MIXED kv pages per block under TPU_STREAMIDX_DECODE_PACK when
# TPU_STREAMIDX_SMALL_BUCKET_BKVP is unset: `T <= cap` buckets (1-2 MTP
# requests) take the long block, larger small buckets the short one. GLM-5.2
# DCP8 (9k-67k keys per rank): 32 pages wins from 47k keys up at 4-8 tokens,
# 16 pages wins at 16 tokens and short contexts (32 regresses b3 at 9.4k keys).
STREAMIDX_PACK_BKVP_CAP_TOKENS = 8
STREAMIDX_PACK_BKVP = (32, 16)  # (T <= cap, T > cap)
# KV ring depth of TPU_STREAMIDX_DECODE_RING, the depth of the emit_pipeline
# ring it replaces.
STREAMIDX_DECODE_RING_SLOTS = 6


def _streamidx_decode_ring() -> int:
    """KV ring depth of the packed decode manual pipeline; 0 keeps emit_pipeline."""
    return STREAMIDX_DECODE_RING_SLOTS if envs.TPU_STREAMIDX_DECODE_RING else 0


def _min_bkv_pages_for_smem(
    bkv_p: int,
    *,
    num_tokens: int,
    num_seqs: int,
    pages_per_seq: int,
    page_size: int,
    chunk_tokens: int | None,
    bq_sz: int,
    static_q_len: int | None,
    smem_cap: int,
) -> int:
    """Widen `bkv_p` by powers of two if needed so `StreamIndex` metadata fits SMEM."""
    from vllm_torchtpu.kernels.deepseek_v4.streamindex_topk import (
        metadata as _streamidx_meta,
    )

    def _cdiv(a: int, b: int) -> int:
        return (a + b - 1) // b

    if static_q_len == 1:
        total_max_bq = num_seqs
    elif static_q_len is not None:
        total_max_bq = num_seqs * max(1, _cdiv(static_q_len, bq_sz))
    else:
        max_q_ub = _streamidx_meta.next_power_of_2(num_tokens)
        total_max_bq = max(1, _cdiv(max_q_ub, bq_sz)) + num_seqs

    if (
        chunk_tokens is not None
        and num_tokens % chunk_tokens == 0
        and num_tokens > chunk_tokens
    ):
        num_chunks = num_tokens // chunk_tokens
        per_chunk_bq = min(
            total_max_bq, _cdiv(chunk_tokens, bq_sz) + min(num_seqs, chunk_tokens)
        )
        total_bq_ub = min(
            num_chunks * per_chunk_bq,
            total_max_bq + num_chunks - 1,
            max(1, _cdiv(_streamidx_meta.next_power_of_2(num_tokens), bq_sz))
            + num_chunks
            + num_seqs
            - 1,
        )
    else:
        total_bq_ub = total_max_bq

    while page_size * bkv_p < 8192:
        max_bkv = max(1, _cdiv(pages_per_seq, bkv_p))
        req_steps = max(1024, _cdiv(total_bq_ub * max_bkv, 1024) * 1024)
        if req_steps <= smem_cap:
            break
        bkv_p *= 2
    return bkv_p


def _streamidx_block_sizes(
    num_tokens: int,
    small_bucket_bq: int | None,
    small_bucket_bkvp: int | None,
    small_bucket_tokens: int,
    mixed_bkvp: int | None = None,
    decode_pack: bool = False,
    *,
    num_seqs: int = 0,
    pages_per_seq: int = 0,
    page_size: int = 0,
    chunk_tokens: int | None = None,
    smem_cap: int | None = None,
    mixed_bq: int | None = None,
) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
    """(num_kv_pages_per_block, num_queries_per_block) for a padded token bucket.

    MIXED-pass query blocks hold one sequence each, so an MTP request
    (q_len = gamma + 1) in a 128-row block scores ~124 padding rows. Buckets up
    to `small_bucket_tokens` take the small-bucket sizes instead; larger
    buckets take `mixed_bkvp` (TPU_STREAMIDX_MIXED_KV_PAGES) kv pages and
    `mixed_bq` (TPU_STREAMIDX_MIXED_BQ) queries per MIXED block when set, or
    auto-widen `bkv_p` when 1M-context page counts would otherwise exceed the
    1 MiB SMEM metadata step budget.
    """
    is_large_bucket = small_bucket_bq is None or num_tokens > small_bucket_tokens
    if is_large_bucket:
        if mixed_bkvp is not None:
            kv_pages = STREAMIDX_KV_PAGES_PER_BLOCK[:2] + (mixed_bkvp,)
        else:
            kv_pages = STREAMIDX_KV_PAGES_PER_BLOCK
        q_per_block = STREAMIDX_QUERIES_PER_BLOCK
        if mixed_bq is not None:
            q_per_block = q_per_block[:2] + (mixed_bq,)
        explicit_mix = mixed_bkvp is not None
    else:
        assert small_bucket_bq is not None
        if small_bucket_bkvp:
            bkvp = small_bucket_bkvp
        elif decode_pack:
            bkvp = STREAMIDX_PACK_BKVP[num_tokens > STREAMIDX_PACK_BKVP_CAP_TOKENS]
        else:
            bkvp = STREAMIDX_SMALL_BUCKET_DEFAULT_BKVP
        kv_pages = STREAMIDX_KV_PAGES_PER_BLOCK[:2] + (bkvp,)
        q_per_block = STREAMIDX_QUERIES_PER_BLOCK[:2] + (small_bucket_bq,)
        explicit_mix = bool(small_bucket_bkvp)

    if pages_per_seq > 0 and num_seqs > 0 and page_size > 0:
        if smem_cap is None:
            from vllm_torchtpu.kernels.deepseek_v4.streamindex_topk import (
                metadata as _streamidx_meta,
            )

            try:
                smem_cap = (
                    _streamidx_meta.generate_max_steps(num_seqs, pages_per_seq)
                    if jax.default_backend() == "tpu"
                    else 0
                )
            except ValueError:
                smem_cap = 0
        if smem_cap > 0:
            dec_bkvp = _min_bkv_pages_for_smem(
                kv_pages[0],
                num_tokens=num_tokens,
                num_seqs=num_seqs,
                pages_per_seq=pages_per_seq,
                page_size=page_size,
                chunk_tokens=chunk_tokens,
                bq_sz=q_per_block[0],
                static_q_len=1,
                smem_cap=smem_cap,
            )
            mix_bkvp = (
                kv_pages[2]
                if explicit_mix
                else _min_bkv_pages_for_smem(
                    kv_pages[2],
                    num_tokens=num_tokens,
                    num_seqs=num_seqs,
                    pages_per_seq=pages_per_seq,
                    page_size=page_size,
                    chunk_tokens=chunk_tokens,
                    bq_sz=q_per_block[2],
                    static_q_len=None,
                    smem_cap=smem_cap,
                )
            )
            return (dec_bkvp, kv_pages[1], mix_bkvp), q_per_block
    return kv_pages, q_per_block


def _indexer_block_sizes(
    q: jax.Array,
    cache_kv: jax.Array,
    kv_layout: KVLayout,
    small_bucket: tuple[int | None, int | None, int],
    mixed_bkvp: int | None,
    decode_pack: bool,
    seq_lens: jax.Array,
    page_indices: jax.Array,
    chunk_tokens: int | None,
    mixed_bq: int | None = None,
) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
    page_size = (
        cache_kv.shape[3]
        if kv_layout == KVLayout.SEQ_ALONG_LANE
        else cache_kv.shape[1] * cache_kv.shape[2]
    )
    return _streamidx_block_sizes(
        q.shape[0],
        *small_bucket,
        mixed_bkvp,
        decode_pack,
        num_seqs=seq_lens.shape[0],
        pages_per_seq=page_indices.shape[0] // seq_lens.shape[0],
        page_size=page_size,
        chunk_tokens=chunk_tokens,
        mixed_bq=mixed_bq,
    )


_INDEXER_KV_CACHE_FALLBACK_LOGGED: set[tuple[str, str]] = set()
_INDEXER_KV_CACHE_INFO_LOGGED: set[tuple[str, str, str, tuple[int, ...]]] = set()


def _warn_indexer_kv_cache_fallback_once(mode: str, reason: str) -> None:
    key = (mode, reason)
    if key in _INDEXER_KV_CACHE_FALLBACK_LOGGED:
        return
    _INDEXER_KV_CACHE_FALLBACK_LOGGED.add(key)
    logger.warning(
        "VLLM_TPU_INDEXER_KV_CACHE_MODE=%r falling back to 'xla': %s",
        mode,
        reason,
    )


def _log_indexer_kv_cache_once(
    mode: str,
    writer: str,
    kv_layout: KVLayout,
    cache_shape: tuple[int, ...],
) -> None:
    layout_tag = "SAL" if kv_layout == KVLayout.SEQ_ALONG_LANE else "HAS"
    shape_tuple = tuple(int(d) for d in cache_shape)
    key = (mode, writer, layout_tag, shape_tuple)
    if key in _INDEXER_KV_CACHE_INFO_LOGGED:
        return
    _INDEXER_KV_CACHE_INFO_LOGGED.add(key)
    logger.info(
        "indexer kv cache: mode=%s writer=%s layout=%s cache_shape=%s",
        mode,
        writer,
        layout_tag,
        shape_tuple,
    )


def _unsupported_indexer_kv_cache_reason(
    cache_kv: jax.Array,
    k_packed: jax.Array,
    kv_layout: KVLayout,
) -> str | None:
    """Returns a human-readable reason if `cache_kv`/`k_packed` cannot use Pallas."""
    backend = jax.default_backend()
    if backend != "tpu":
        return f"backend={backend!r} is not 'tpu'"
    try:
        kv_cache_append.check_scatter_rows_supported(cache_kv, k_packed, kv_layout)
    except ValueError as exc:
        return str(exc)
    return None


def _resolve_indexer_kv_cache_mode(
    cache_kv: jax.Array,
    k_packed: jax.Array,
    *,
    mode: str | None = None,
) -> tuple[str, KVLayout]:
    """Resolves the indexer K-cache `(writer, kv_layout)` for `cache_kv` and `k_packed`.

    Layout is decided once by `indexer_kv_layout(block_size, mode=...)` and
    validated against `get_kv_cache_shape`. `writer` is `'pallas'` for `'has'`
    and `'sal'`, or `'xla'` for `'xla'`. XLA fallback is only permitted when
    `kv_layout == KVLayout.HEAD_ALONG_SUBLANE`; `SEQ_ALONG_LANE` on a non-TPU
    backend or unsupported geometry raises `ValueError`.
    """
    raw_mode = envs.VLLM_TPU_INDEXER_KV_CACHE_MODE if mode is None else mode
    resolved = raw_mode.strip().lower()
    if resolved not in ("xla", "has", "sal"):
        raise ValueError(
            f"Invalid VLLM_TPU_INDEXER_KV_CACHE_MODE={raw_mode!r}; "
            "expected one of ('xla', 'has', 'sal')."
        )
    if cache_kv.ndim != 4:
        raise ValueError(
            f"Expected 4-D cache_kv, got {cache_kv.ndim}-D shape {cache_kv.shape}."
        )
    if k_packed.ndim != 2:
        raise ValueError(
            f"Expected 2-D k_packed, got {k_packed.ndim}-D shape {k_packed.shape}."
        )

    raw_width = int(k_packed.shape[-1])
    actual_head_dim = (
        raw_width - max(1, raw_width // 128) if raw_width % 64 != 0 else raw_width
    )
    sal_sublane_groups = ((actual_head_dim + 127) // 128) * 128 // 4 + 1
    block_size = (
        int(cache_kv.shape[3])
        if int(cache_kv.shape[1]) == sal_sublane_groups
        else int(cache_kv.shape[1]) * 4
    )
    kv_layout = indexer_kv_layout(block_size, mode=mode)
    effective_mode = (
        "has"
        if resolved == "sal" and kv_layout == KVLayout.HEAD_ALONG_SUBLANE
        else resolved
    )
    expected_shape = get_kv_cache_shape(
        int(cache_kv.shape[0]),
        block_size,
        actual_head_dim,
        kv_layout,
    )
    if tuple(int(d) for d in cache_kv.shape) != expected_shape:
        raise ValueError(
            f"cache_kv shape {tuple(cache_kv.shape)} does not match expected "
            f"{kv_layout.name} shape {expected_shape} for "
            f"VLLM_TPU_INDEXER_KV_CACHE_MODE={resolved!r}."
        )

    if effective_mode == "xla":
        _log_indexer_kv_cache_once(effective_mode, "xla", kv_layout, cache_kv.shape)
        return "xla", kv_layout

    reason = _unsupported_indexer_kv_cache_reason(cache_kv, k_packed, kv_layout)
    if reason is not None:
        if kv_layout == KVLayout.SEQ_ALONG_LANE:
            raise ValueError(
                f"VLLM_TPU_INDEXER_KV_CACHE_MODE={resolved!r} with layout "
                f"{kv_layout.name} cannot fall back to 'xla': {reason}"
            )
        _warn_indexer_kv_cache_fallback_once(effective_mode, reason)
        _log_indexer_kv_cache_once(effective_mode, "xla", kv_layout, cache_kv.shape)
        return "xla", kv_layout

    _log_indexer_kv_cache_once(effective_mode, "pallas", kv_layout, cache_kv.shape)
    return "pallas", kv_layout


def _dcp_indexer_a2a_for_bucket(
    num_tokens: int, enabled: bool, min_tokens: int
) -> bool:
    """Whether the DCP indexer merge for this token bucket uses the all-to-all.

    `num_tokens` is the static padded bucket, so this picks one merge per
    compiled variant: decode-sized buckets keep the all-gather merge and
    prefill-sized ones (buckets of at least `min_tokens`, tested as
    `num_tokens > envs.bucket_gate_edge(min_tokens)`: the cap rule) take the
    all-to-all. The all-to-all splits the bucket over the DCP ranks; a bucket
    that does not divide keeps the all-gather unless TPU_DCP_INDEXER_A2A_MERGE
    was set.
    """
    return enabled and num_tokens > envs.bucket_gate_edge(min_tokens)


def _qb_overlap_operands(layer: Any) -> tuple[torch.Tensor, torch.Tensor] | None:
    """`(w_q, w_s)` the q_b-overlap indexer op needs to run `layer` itself, or
    None when `layer` would not run `_fp8_linear_pallas_jax` on its plain
    weight: the op must compute exactly what `layer(x)` would."""
    from vllm_torchtpu.layers.adapter.quantization.fp8 import VllmFp8LinearMethodTPU

    if not isinstance(getattr(layer, "quant_method", None), VllmFp8LinearMethodTPU):
        return None
    if getattr(layer, FP8_PALLAS_N_ATTR, None) is None:
        return None
    if getattr(layer, KEEP_VLLM_LAYOUT_ATTR, False):
        return None
    if getattr(layer, "bias", None) is not None:
        return None
    # A padded kernel copy (n_out not a lane multiple) takes a 5-operand path.
    if hasattr(layer, FP8_PALLAS_WEIGHT):
        return None
    if getattr(layer, "gather_output", False):
        return None
    return layer.weight, layer.weight_scale


def _qb_absorb_operands(
    layer: Any, *, use_prequant: bool = False
) -> tuple[torch.Tensor, torch.Tensor, str] | None:
    """`(w_q, w_s, mode)` for `TPU_INDEXER_OVERLAP_QB_ABSORB`, or None when
    `layer` uses a layout or bias the overlapped op does not mirror bit-for-bit."""
    from vllm_torchtpu.layers.adapter.quantization.fp8 import VllmFp8LinearMethodTPU

    weight = getattr(layer, "weight", None)
    scale = getattr(layer, "weight_scale", None)
    if (
        not isinstance(getattr(layer, "quant_method", None), VllmFp8LinearMethodTPU)
        or weight is None
        or weight.dtype != torch.float8_e4m3fn
        or weight.dim() != 2
        or scale is None
        or getattr(layer, "bias", None) is not None
        or getattr(layer, "gather_output", False)
        or getattr(layer, KEEP_VLLM_LAYOUT_ATTR, False)
        or getattr(layer, FP8_PALLAS_WEIGHT, None) is not None
    ):
        return None
    if use_prequant:
        if scale.dim() != 1:
            return None
        return weight, scale, "prequant"
    if getattr(layer, FP8_PALLAS_N_ATTR, None) is not None:
        if scale.dim() != 1:
            return None
        mode = (
            "pallas_hbm" if getattr(layer, FP8_PALLAS_HBM_PIN_ATTR, False) else "pallas"
        )
        return weight, scale, mode
    if scale.dim() in (1, 4):
        return weight, scale, "xla"
    return None


def _w_uk_t_for_absorb(mla_attn: Any, dcp_q_replicate: bool) -> torch.Tensor | None:
    """Unscaled `W_UK_T` tensor `attention.py` absorbs `q_nope` against, or None."""
    if dcp_q_replicate:
        if getattr(mla_attn, "W_UK_T_dcp_qrep_scale", None) is not None:
            return None
        return getattr(mla_attn, "W_UK_T_dcp_qrep", None)
    if getattr(mla_attn, "W_UK_T_scale", None) is not None:
        return None
    return getattr(mla_attn, "W_UK_T", None)


def _topk_rows_update_jax(buf: jax.Array, rows: jax.Array) -> jax.Array:
    """`buf[:rows.shape[0]] = rows` as one row update of a donated buffer."""
    return jax.lax.dynamic_update_slice(buf, rows.astype(buf.dtype), (0, 0))


# The shared top-k table's row update, donating the table.
#
# `buf[:n] = rows` on the module buffer reaches XLA as a graph input that is
# mutated but not donated -- aot_autograd returns the new value and writes it
# back after the graph -- plus a view write lowered as two row updates of the
# same base. Both force a full `[max_num_batched_tokens, width]` copy of the
# table in every indexed layer. Routing the write through a donating op with a
# `copy_` writeback (the KV-cache pattern) marks the table a buffer donor, so
# XLA updates it in place. Built at import, not lazily: dynamo cannot trace the
# op's construction from inside a compiled forward.
_TOPK_ROWS_UPDATE_OP = pallas.jax_op(
    "pallas::indexer_topk_rows_update", _topk_rows_update_jax, donate_argnums=(0,)
)


# torch.compile traces the forward with fake tensors (shape and dtype, no data),
# so it can't run the JAX function to learn what this op returns. This fake
# tells it: a tensor shaped like `buf`, i.e. the whole updated table, which the
# caller copies back into `buf`. The real `_topk_rows_update_jax` runs only
# when the compiled graph executes.
def _fake_topk_rows_update(buf: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
    del rows
    return torch.empty_like(buf)


_TOPK_ROWS_UPDATE_OP.register_fake(_fake_topk_rows_update)


def _topk_rows(
    buf: torch.Tensor, topk_tokens: int, num_tokens: int, topk_indices: torch.Tensor
) -> torch.Tensor:
    """The `[num_tokens, buf.shape[1]]` rows the -1 fill plus partial write
    would leave at the top of `buf`: the top-k, then -1, clamped to `buf`.

    The top-k kernels return one row per query token, so only the columns
    ever need -1 padding.
    """
    num_tokens = min(num_tokens, buf.shape[0])
    rows = topk_indices[:num_tokens, :topk_tokens].to(buf.dtype)
    assert rows.shape[0] == num_tokens, (rows.shape, num_tokens)
    pad_cols = buf.shape[1] - rows.shape[1]
    if pad_cols:
        rows = torch.nn.functional.pad(rows, (0, pad_cols), value=-1)
    return rows


def _cp_scatter_indexer_k(
    cache_kv: jax.Array,
    k_packed: jax.Array,
    seq_lens: jax.Array,
    page_indices: jax.Array,
    cu_q_lens: jax.Array,
    *,
    mesh,
    cp_size: int,
    interleave_size: int,
    axis_name: str = DCP_AXIS_NAME,
    writer: str = "xla",
    kv_layout: KVLayout = KVLayout.HEAD_ALONG_SUBLANE,
    rank_ids: jax.Array | None = None,
    compact: bool = False,
) -> jax.Array:
    """Scatter this step's indexer K rows into the DCP-sharded K cache.

    Each rank writes only the rows it owns, and ownership
    follows the same interleave the reader assumes -- a virtual page spans
    `page_size * cp_size` positions and rank `r` holds the `interleave_size`
    -sized chunks at offset `r * interleave_size` within each
    `cp_size * interleave_size` cycle. Rows owned by another rank are dropped
    by aiming them at an out-of-bounds page, the same trick the unsharded
    scatter uses for padding.

    `k_packed` must already be in request-major order, since the positions
    come from `cu_q_lens`/`seq_lens`.

    `axis_name`/`cp_size` name the axis the cache is split over.

    `rank_ids` (`TPU_DCP_RANK_OPERAND`), when given, is i32[cp_size] sharded
    over `axis_name` with entry r = r: each shard reads its rank from it
    instead of from an `all_to_all` of an iota. Same result.
    """
    if writer not in ("xla", "pallas"):
        raise ValueError(f"Expected writer in ('xla', 'pallas'), got {writer!r}.")
    if writer == "xla" and kv_layout != KVLayout.HEAD_ALONG_SUBLANE:
        raise ValueError(
            f"writer='xla' only supports HEAD_ALONG_SUBLANE, got {kv_layout}."
        )

    def _local(cache_kv, k_packed, seq_lens, page_indices, cu_q_lens, *rank_arg):
        rank = rank_arg[0][0] if rank_arg else cp_rank_as_data(axis_name, cp_size)
        if writer == "pallas":
            return coalesced_kv_append_dcp(
                cache_kv,
                k_packed,
                seq_lens,
                page_indices,
                cu_q_lens,
                rank,
                dcp_size=cp_size,
                interleave_size=interleave_size,
                kv_layout=kv_layout,
                compact=compact,
            )

        _, block_size_per_kv_packing, kv_packing, lkv_dim = cache_kv.shape
        page_size = block_size_per_kv_packing * kv_packing
        # The latent cache is guarded on its own page size in
        # `update_sparse_mla_kv_cache_dcp`; this cache is a separate
        # allocation, so it needs the check on its own number.
        if page_size % interleave_size:
            raise ValueError(
                f"interleave_size={interleave_size} must divide the indexer "
                f"K cache page_size={page_size}. Otherwise an interleave "
                "chunk straddles a page boundary and the local index "
                "`streamindex_topk_dcp` derives from a global position stops "
                "agreeing with the (page, slot) written here."
            )
        k_packed = jnp.pad(k_packed, ((0, 0), (0, lkv_dim - k_packed.shape[-1])))

        # Same notion of "where does this row belong" as the latent-cache
        # writers, so the two cannot drift apart.
        _, seq_id, pos, in_batch = _row_positions(
            k_packed.shape[0], seq_lens, cu_q_lens
        )

        virtual_page_size = jnp.int32(page_size * cp_size)
        cycle = jnp.int32(cp_size * interleave_size)
        interleave = jnp.int32(interleave_size)
        offset = pos % virtual_page_size
        owner = (offset % cycle) // interleave
        slot = (offset // cycle) * interleave + (offset % interleave)

        # Virtual ordinal -> physical block in this rank's own shard, exactly
        # as `streamindex_topk_dcp` resolves it on the read side.
        local_page_indices = jnp.mod(
            page_indices, jnp.int32(cache_kv.shape[0])
        ).reshape(seq_lens.shape[0], -1)
        # A padded token's `pos` is meaningless and can run off the end of the
        # page table; clip so the gather stays in bounds and let `valid` drop
        # the row, the same way the sparse MLA writer does.
        max_pages_per_seq = local_page_indices.shape[1]
        virtual_page = jnp.clip(pos // virtual_page_size, 0, max_pages_per_seq - 1)

        valid = jnp.logical_and(in_batch, owner == rank)
        page = jnp.where(
            valid, local_page_indices[seq_id, virtual_page], jnp.int32(OOB_PAGE)
        )
        return cache_kv.at[page, slot // kv_packing, slot % kv_packing].set(k_packed)

    replicated = jax.sharding.PartitionSpec()
    sharded = jax.sharding.PartitionSpec(axis_name)
    rank_args = () if rank_ids is None else (rank_ids,)
    return jax.shard_map(
        _local,
        mesh=mesh,
        in_specs=(sharded, replicated, replicated, replicated, replicated)
        + (sharded,) * len(rank_args),
        out_specs=sharded,
        check_vma=False,
    )(cache_kv, k_packed, seq_lens, page_indices, cu_q_lens, *rank_args)


def _is_draft_layer_prefix(prefix: str, num_hidden_layers: int | None) -> bool:
    """True for an MTP draft layer: vLLM numbers those from the target's
    `num_hidden_layers` up (`DeepSeekMultiTokenPredictor.mtp_start_layer_idx`),
    so `...layers.<i>...` with `i >= num_hidden_layers` is the drafter's."""
    if num_hidden_layers is None:
        return False
    m = re.search(r"layers\.(\d+)", prefix or "")
    return m is not None and int(m.group(1)) >= num_hidden_layers


def _streamidx_shared_meta_for(prefix: str) -> bool:
    """TPU_STREAMIDX_SHARED_META for the indexer at `prefix`: off for the MTP
    draft layer. Its rows are q_len 1, so the DECODE pass runs, and under the
    flag that schedule is built lazily inside the skip-empty conditional,
    serial with the kernel (+19 us per step on GLM-5.2, cancelling the drafter
    LM head's gain); the flag's CSE across indexer layers is a backbone win
    (one indexer layer in the drafter, nothing to share). Same result."""
    if not envs.TPU_STREAMIDX_SHARED_META:
        return False
    model_config = getattr(get_current_vllm_config_or_none(), "model_config", None)
    hf_config = getattr(model_config, "hf_config", None)
    num_layers = getattr(hf_config, "num_hidden_layers", None)
    return not _is_draft_layer_prefix(
        prefix, num_layers if isinstance(num_layers, int) else None
    )


def _verify_share_config(prefix: str) -> tuple[int, int, int, int] | None:
    """TPU_DSA_VERIFY_TOPK_SHARE for the indexer at `prefix`, as `(mode,
    num_speculative_tokens, max_tokens, decode_bkvp)`, or None when off.

    Off without speculative decoding (every request then has one row, nothing
    to share) and for the MTP draft layer, whose step-0 top-k IndexShare
    saves for the later draft steps.
    """
    mode = envs.TPU_DSA_VERIFY_TOPK_SHARE
    if not mode:
        return None
    if mode not in (verify_share.MODE_MIXED, verify_share.MODE_DECODE):
        raise ValueError(f"TPU_DSA_VERIFY_TOPK_SHARE must be 0, 1 or 2, got {mode}")
    vllm_config = get_current_vllm_config_or_none()
    spec_config = getattr(vllm_config, "speculative_config", None)
    num_spec = getattr(spec_config, "num_speculative_tokens", None)
    if not isinstance(num_spec, int) or num_spec < 1:
        return None
    model_config = getattr(vllm_config, "model_config", None)
    hf_config = getattr(model_config, "hf_config", None)
    num_layers = getattr(hf_config, "num_hidden_layers", None)
    if _is_draft_layer_prefix(
        prefix, num_layers if isinstance(num_layers, int) else None
    ):
        return None
    return (
        int(mode),
        num_spec,
        envs.TPU_DSA_VERIFY_TOPK_SHARE_MAX_TOKENS,
        envs.TPU_DSA_VERIFY_TOPK_SHARE_BKVP,
    )


def _verify_share_rows(
    share: tuple[int, int, int, int] | None,
    num_tokens: int,
    num_seqs: int,
    dcp_size: int,
) -> int | None:
    """Static row count of the shared indexer call for this bucket, or None."""
    if share is None:
        return None
    return verify_share.shared_row_count(num_tokens, num_seqs, dcp_size, share[2])


def _verify_share_block_sizes(
    block_sizes: tuple[tuple[int, int, int], tuple[int, int, int]],
    share: tuple[int, int, int, int] | None,
) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
    """TPU_DSA_VERIFY_TOPK_SHARE=2: the DECODE pass's KV pages per block
    widened to TPU_DSA_VERIFY_TOPK_SHARE_BKVP (never narrowed below what the
    SMEM budget already forced)."""
    kv_pages, q_per_block = block_sizes
    if share is None or share[0] != verify_share.MODE_DECODE or share[3] <= 0:
        return block_sizes
    return (max(kv_pages[0], share[3]),) + tuple(kv_pages[1:]), q_per_block


def _verify_share_score_inputs(
    share: tuple[int, int, int, int] | None,
    q: jax.Array,
    weights: jax.Array,
    seq_lens: jax.Array,
    cu_q_lens: jax.Array,
    distribution: jax.Array,
    dcp_size: int,
) -> tuple[int | None, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """`(share_rows, q, weights, seq_lens, cu_q_lens, distribution)` the
    scoring call takes: each request's first row under
    TPU_DSA_VERIFY_TOPK_SHARE on a bucket it applies to, else the inputs as
    they are (`share_rows` None)."""
    share_rows = _verify_share_rows(share, q.shape[0], seq_lens.shape[0], dcp_size)
    if share_rows is None:
        return None, q, weights, seq_lens, cu_q_lens, distribution
    assert share is not None
    return (
        share_rows,
        *verify_share.compact_inputs(
            q,
            weights,
            seq_lens,
            cu_q_lens,
            share_rows,
            share[0],
            distribution=distribution,
        ),
    )


def _verify_share_expand_dcp(
    share: tuple[int, int, int, int] | None,
    share_rows: int | None,
    local_topk: jax.Array,
    seq_lens: jax.Array,
    cu_q_lens: jax.Array,
    *,
    num_tokens: int,
    mesh,
    dcp_size: int,
    interleave_size: int,
    rank_ids: jax.Array | None,
) -> jax.Array:
    """The shared rows back as one DCP top-k row per token (no-op when the
    bucket did not share)."""
    if share_rows is None:
        return local_topk
    assert share is not None
    return verify_share.expand_rows_dcp(
        local_topk,
        seq_lens,
        cu_q_lens,
        mesh=mesh,
        axis_name=DCP_AXIS_NAME,
        num_tokens=num_tokens,
        dcp_size=dcp_size,
        interleave_size=interleave_size,
        num_new=share[1],
        rank_ids=rank_ids,
    )


@SparseAttnIndexer.register_oot
class VllmTPUSparseAttnIndexer(SparseAttnIndexer):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._shared_meta = _streamidx_shared_meta_for(self.k_cache.prefix)
        # TPU_DSA_VERIFY_TOPK_SHARE: resolved before the ops capture it.
        self._verify_share = _verify_share_config(self.k_cache.prefix)
        # Build eagerly: pallas.jax_op runs inspect.signature(), which Dynamo
        # cannot trace if the op is first built inside a compiled forward.
        self.topk_op = self._build_streamidx_op()

        parallel_config = getattr(
            get_current_vllm_config_or_none(), "parallel_config", None
        )
        pcp_size = getattr(parallel_config, "prefill_context_parallel_size", 1)
        pcp_size = pcp_size if isinstance(pcp_size, int) else 1
        dcp_size = getattr(parallel_config, "decode_context_parallel_size", 1)
        dcp_size = dcp_size if isinstance(dcp_size, int) else 1
        self.topk_op_dcp = None
        self.topk_op_dcp_qb = None
        self.topk_op_dcp_qb_absorb: dict[str, Any] = {}
        self.dcp_size = dcp_size
        # TPU_INDEXER_QB_OVERLAP without DCP: the same op, also running the MLA
        # q_b projection under the last SparseCore top-k (see `forward_oot`).
        self.topk_op_qb = (
            self._build_streamidx_op(qb_overlap=True)
            if dcp_size == 1 and envs.TPU_INDEXER_QB_OVERLAP
            else None
        )
        # TPU_PREFILL_FUSED_QB_ABSORB on top: the same op running q_b, the W_UK
        # absorb and the q rope in one kernel under the last top-k, so the
        # absorb no longer runs beside the attention's SparseCore gathers.
        self.topk_op_qb_rope = (
            self._build_streamidx_op(qb_overlap=True, qb_rope=True)
            if self.topk_op_qb is not None and envs.TPU_PREFILL_FUSED_QB_ABSORB
            else None
        )
        if dcp_size > 1:
            if pcp_size > 1:
                raise NotImplementedError(
                    f"pcp_size={pcp_size} and dcp_size={dcp_size} are both >1; "
                    "the sparse indexer shards its K cache by position on "
                    "whichever axis it is given and has no layout for two at "
                    "once."
                )
            assert parallel_config is not None
            interleave_size = parallel_config.cp_kv_cache_interleave_size
            self.topk_op_dcp = self._build_streamidx_dcp_op(dcp_size, interleave_size)
            # TPU_INDEXER_QB_OVERLAP: the same op, also running the MLA q_b
            # projection under the SparseCore top-k (see `forward_oot`).
            use_qb_absorb_overlap = (
                envs.TPU_INDEXER_OVERLAP_QB_ABSORB
                and not envs.TPU_MLA_ABSORB_Q_FROM_HEAD
                and not envs.TPU_MLA_ABSORB_FULL_Q
            )
            if envs.TPU_INDEXER_QB_OVERLAP and not use_qb_absorb_overlap:
                self.topk_op_dcp_qb = self._build_streamidx_dcp_op(
                    dcp_size,
                    interleave_size,
                    qb_overlap=True,
                )
            if use_qb_absorb_overlap:
                for qb_mode in ("prequant", "pallas", "pallas_hbm", "xla"):
                    self.topk_op_dcp_qb_absorb[qb_mode] = (
                        self._build_streamidx_dcp_qb_absorb_op(
                            dcp_size, interleave_size, qb_mode
                        )
                    )

    def _qb_overlap_fn(self):
        """The function this layer's q_b_proj runs. TPU_FP8_SKINNY_HBM_PIN_SITES:
        the overlapped q_b pins its weight when that layer does."""
        from vllm_torchtpu.layers.adapter.quantization.fp8 import (
            fp8_skinny_hbm_pin_selected,
        )

        layer_prefix = self.k_cache.prefix.split(".self_attn")[0]
        if fp8_skinny_hbm_pin_selected(f"{layer_prefix}.self_attn.q_b_proj"):
            return _fp8_linear_pallas_hbm_pinned_jax
        return _fp8_linear_pallas_jax

    def _build_streamidx_op(self, qb_overlap: bool = False, qb_rope: bool = False):
        """`qb_overlap` (TPU_INDEXER_QB_OVERLAP) builds the variant that also
        takes the MLA q_b projection's input and fp8 weights `(x, w_q, w_s)`
        and returns its output `q` as a third result, computed as the DCP
        twin's (`_build_streamidx_dcp_op`) is: the q_b layer's own function,
        so `q` is bit-identical, run under the last chunk's SparseCore top-k
        (`streamindex_topk(overlap_fn=...)`). Unlike the twin, which pins
        decode buckets only, every bucket is pinned: without DCP the last
        top-k is the only window the TensorCore idles in.

        `qb_rope` also takes `(w_uk_t, rope_tab)` and returns, in place of `q`,
        `absorb_q_rope(q, w_uk_t, rope_tab)`'s `(ql_nope, q_pe)`, computed by
        `_standalone_fused_qb_absorb_rope_jax`. Same bits for prefill buckets,
        where the q_b layer's function is `xla_quantized_matmul`; the caller
        passes it only there (`_fused_qb_absorb_rope_w_uk`)."""
        topk = self.topk_tokens
        # None means unchunked. The kernel falls back to a single unpipelined
        # pass when `max_num_tokens` is not a multiple of the chunk.
        chunk_tokens = envs.TPU_STREAMIDX_CHUNK_TOKENS
        small_bucket = (
            envs.TPU_STREAMIDX_SMALL_BUCKET_BQ,
            envs.TPU_STREAMIDX_SMALL_BUCKET_BKVP,
            envs.TPU_STREAMIDX_SMALL_BUCKET_TOKENS,
        )
        kv_cache_mode = (
            envs.VLLM_TPU_INDEXER_KV_CACHE_MODE
            if envs.is_indexer_kv_cache_mode_explicit()
            else None
        )
        skip_empty_decode = envs.TPU_STREAMIDX_SKIP_EMPTY_DECODE
        skip_empty_decode_chunked = envs.TPU_STREAMIDX_SKIP_EMPTY_DECODE_CHUNKED
        mixed_bkvp = envs.TPU_STREAMIDX_MIXED_KV_PAGES
        mixed_bq = envs.TPU_STREAMIDX_MIXED_BQ
        decode_pack = envs.TPU_STREAMIDX_DECODE_PACK
        decode_ring = _streamidx_decode_ring()
        shared_meta = self._shared_meta
        chunk_tables = envs.TPU_STREAMIDX_CHUNK_TABLES
        causal_blocks = envs.TPU_STREAMIDX_CAUSAL_BLOCKS
        verify_share_cfg = getattr(self, "_verify_share", None)
        qb_overlap_fn = self._qb_overlap_fn() if qb_overlap else None
        if qb_rope:
            assert qb_overlap, "qb_rope extends qb_overlap"
            qb_overlap_fn = _standalone_fused_qb_absorb_rope_jax

        def _streamidx_topk_impl(
            q_bytes: jax.Array,  # uint8 view of fp8 q [num_tokens, H, D]
            weights: jax.Array,  # [num_tokens, H]
            # uint8 [num_blocks, block_size_per_kv_packing, kv_packing, lkv_dim]
            # where lkv_dim = D + 1 padded to a 128 multiple
            cache_kv: jax.Array,
            k_packed: jax.Array,  # uint8 [num_tokens, D + 1] fp8 k + e8m0 scale
            seq_lens: jax.Array,  # i32 [num_seqs]
            page_indices: jax.Array,  # i32 [num_seqs * pages_per_seq]
            cu_q_lens: jax.Array,  # i32 [num_seqs + 1]
            distribution: jax.Array,  # i32 [3]
            # (x, w_q, w_s) with qb_overlap, then (w_uk_t, rope_tab) with
            # qb_rope, or ()
            qb_args: tuple[jax.Array, ...],
        ) -> tuple[jax.Array, ...]:
            writer, kv_layout = _resolve_indexer_kv_cache_mode(
                cache_kv, k_packed, mode=kv_cache_mode
            )
            if writer == "xla":
                _, block_size_per_kv_packing, kv_packing, lkv_dim = cache_kv.shape
                block_size = block_size_per_kv_packing * kv_packing
                # Cache rows are padded to the 128-lane HBM width; pad the packed
                # fp8+scale rows to match before scattering.
                k_packed = jnp.pad(
                    k_packed, ((0, 0), (0, lkv_dim - k_packed.shape[-1]))
                )

                # Insert this step's K rows into the KV cache. `compare_all`
                # avoids the while loop of gathers the default `scan` method
                # lowers to (see `kv_cache_utils._row_positions`).
                tok = jnp.arange(k_packed.shape[0], dtype=jnp.int32)
                seq_id = jnp.searchsorted(
                    cu_q_lens[1:], tok, side="right", method="compare_all"
                ).astype(jnp.int32)
                q_len = cu_q_lens[seq_id + 1] - cu_q_lens[seq_id]
                pos = seq_lens[seq_id] - q_len + (tok - cu_q_lens[seq_id])
                page = jnp.where(
                    tok < cu_q_lens[-1],
                    page_indices.reshape(seq_lens.shape[0], -1)[
                        seq_id, pos // block_size
                    ],
                    jnp.int32(2**30),
                )
                slot = pos % block_size
                cache_kv = cache_kv.at[page, slot // kv_packing, slot % kv_packing].set(
                    k_packed
                )
            else:
                cache_kv = coalesced_kv_append(
                    cache_kv,
                    k_packed,
                    seq_lens,
                    page_indices,
                    cu_q_lens,
                    kv_layout=kv_layout,
                )

            q = jax.lax.bitcast_convert_type(q_bytes, jnp.float8_e4m3fn)
            # TPU_DSA_VERIFY_TOPK_SHARE: score each request's first row only
            # (every row's K was written above with the full metadata).
            num_tokens = q.shape[0]
            share_rows = _verify_share_rows(
                verify_share_cfg, num_tokens, seq_lens.shape[0], 1
            )
            score_seq_lens, score_cu_q_lens, score_distribution = (
                seq_lens,
                cu_q_lens,
                distribution,
            )
            if share_rows is not None:
                assert verify_share_cfg is not None
                q, weights, score_seq_lens, score_cu_q_lens, score_distribution = (
                    verify_share.compact_inputs(
                        q,
                        weights,
                        seq_lens,
                        cu_q_lens,
                        share_rows,
                        verify_share_cfg[0],
                        distribution=distribution,
                    )
                )
            kv_pages_per_block, queries_per_block = _indexer_block_sizes(
                q,
                cache_kv,
                kv_layout,
                small_bucket,
                mixed_bkvp,
                decode_pack,
                score_seq_lens,
                page_indices,
                chunk_tokens,
                mixed_bq,
            )
            if share_rows is not None:
                kv_pages_per_block, queries_per_block = _verify_share_block_sizes(
                    (kv_pages_per_block, queries_per_block), verify_share_cfg
                )
            overlap = (
                dict(overlap_fn=qb_overlap_fn, overlap_args=qb_args) if qb_args else {}
            )
            out = streamindex_topk(
                q,
                weights,
                cache_kv,
                score_seq_lens,
                page_indices,
                score_cu_q_lens,
                score_distribution,
                k=topk,
                compression_ratio=1,
                num_kv_pages_per_block=kv_pages_per_block,
                num_queries_per_block=queries_per_block,
                skip_empty_decode=skip_empty_decode,
                skip_empty_decode_chunked=skip_empty_decode_chunked,
                enable_early_exit=STREAMIDX_ENABLE_EARLY_EXIT,
                kv_layout=kv_layout,
                chunk_tokens=chunk_tokens,
                decode_pack=decode_pack,
                decode_ring=decode_ring,
                shared_meta=shared_meta,
                chunk_tables=chunk_tables,
                causal_blocks=causal_blocks,
                **overlap,
            )
            topk_indices, q_out = out if qb_args else (out, None)
            if share_rows is not None:
                assert verify_share_cfg is not None
                topk_indices = verify_share.expand_rows(
                    topk_indices,
                    seq_lens,
                    cu_q_lens,
                    0,
                    num_tokens=num_tokens,
                    dcp_size=1,
                    interleave_size=1,
                    num_new=verify_share_cfg[1],
                )
            if qb_rope:
                return cache_kv, topk_indices, *q_out
            if qb_args:
                return cache_kv, topk_indices, q_out
            return cache_kv, topk_indices

        # Fixed arity: torch custom-op schemas take no varargs.
        def _streamidx_topk_jax(
            q_bytes: jax.Array,
            weights: jax.Array,
            cache_kv: jax.Array,
            k_packed: jax.Array,
            seq_lens: jax.Array,
            page_indices: jax.Array,
            cu_q_lens: jax.Array,
            distribution: jax.Array,
        ) -> tuple[jax.Array, jax.Array]:
            return _streamidx_topk_impl(  # pyrefly: ignore[bad-return]
                q_bytes,
                weights,
                cache_kv,
                k_packed,
                seq_lens,
                page_indices,
                cu_q_lens,
                distribution,
                (),
            )

        def _streamidx_topk_qb_jax(
            q_bytes: jax.Array,
            weights: jax.Array,
            cache_kv: jax.Array,
            k_packed: jax.Array,
            seq_lens: jax.Array,
            page_indices: jax.Array,
            cu_q_lens: jax.Array,
            distribution: jax.Array,
            qb_x: jax.Array,  # q_b input, [num_tokens, q_lora_rank]
            qb_w: jax.Array,  # fp8 [q_lora_rank, n] (flipped runtime layout)
            qb_s: jax.Array,  # f32 [n] per-output-channel scale
        ) -> tuple[jax.Array, jax.Array, jax.Array]:
            return _streamidx_topk_impl(  # pyrefly: ignore[bad-return]
                q_bytes,
                weights,
                cache_kv,
                k_packed,
                seq_lens,
                page_indices,
                cu_q_lens,
                distribution,
                (qb_x, qb_w, qb_s),
            )

        def _streamidx_topk_qb_rope_jax(
            q_bytes: jax.Array,
            weights: jax.Array,
            cache_kv: jax.Array,
            k_packed: jax.Array,
            seq_lens: jax.Array,
            page_indices: jax.Array,
            cu_q_lens: jax.Array,
            distribution: jax.Array,
            qb_x: jax.Array,  # q_b input, [num_tokens, q_lora_rank]
            qb_w: jax.Array,  # fp8 [q_lora_rank, n] (flipped runtime layout)
            qb_s: jax.Array,  # f32 [n] per-output-channel scale
            w_uk_t: jax.Array,  # [H, nope, kv_lora_rank]
            rope_tab: jax.Array,  # f32 [num_tokens, 256], `mla_q_rope_table`
        ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
            return _streamidx_topk_impl(  # pyrefly: ignore[bad-return]
                q_bytes,
                weights,
                cache_kv,
                k_packed,
                seq_lens,
                page_indices,
                cu_q_lens,
                distribution,
                (qb_x, qb_w, qb_s, w_uk_t, rope_tab),
            )

        def _fake(q_bytes, weights, cache_kv, *args, **kwargs):
            outs = (
                torch.empty_like(cache_kv),
                torch.empty(
                    (q_bytes.shape[0], topk), dtype=torch.int32, device=q_bytes.device
                ),
            )
            if qb_rope:
                qb_x, qb_w, w_uk_t = args[5], args[6], args[8]
                heads, nope, rank = w_uk_t.shape
                rope = qb_w.shape[1] // heads - nope
                outs += (
                    qb_x.new_empty((qb_x.shape[0], heads, rank)),
                    qb_x.new_empty((qb_x.shape[0], heads, rope)),
                )
            elif qb_overlap:
                qb_x, qb_w = args[5], args[6]
                outs += (qb_x.new_empty((qb_x.shape[0], qb_w.shape[1])),)
            return outs

        def build_op(op_name: str):
            fn = (
                _streamidx_topk_qb_rope_jax
                if qb_rope
                else _streamidx_topk_qb_jax
                if qb_overlap
                else _streamidx_topk_jax
            )
            op = pallas.jax_op(op_name, fn, donate_argnums=(2,))
            op.register_fake(_fake)
            return op

        # The kernel and fake capture only the values keyed here (this tree's
        # streamidx knobs: small-bucket block sizes, skip-empty decode, mixed
        # KV pages and q block); the cache geometry and token counts come
        # from the argument shapes.
        jax_op = get_shared_jax_op(
            "streamidx_topk_qb_rope"
            if qb_rope
            else "streamidx_topk_qb"
            if qb_overlap
            else "streamidx_topk",
            (
                topk,
                chunk_tokens,
                *small_bucket,
                skip_empty_decode,
                skip_empty_decode_chunked,
                mixed_bkvp,
                mixed_bq,
                decode_pack,
                decode_ring,
                shared_meta,
                kv_cache_mode,
                verify_share_cfg,
                envs.TPU_SC_TOPK_COOP_V2,
                envs.TPU_SC_TOPK_ONE_SUBCORE_CAPACITY,
                qb_overlap_fn,
            ),
            build_op,
        )

        def op(*args):
            new_cache, topk_indices, *rest = jax_op(*args)
            args[2].copy_(new_cache)
            if qb_rope:
                return topk_indices, rest[0], rest[1]
            if qb_overlap:
                return topk_indices, rest[0]
            return topk_indices

        return op

    def _build_streamidx_dcp_op(
        self, dcp_size: int, interleave_size: int, qb_overlap: bool = False
    ):
        """The DCP twin of `_build_streamidx_op`.

        DCP shards the KV cache and leaves the *queries*
        replicated, so there is no rank-major token packing to undo. Every
        token-major input arrives already in request-major order and stays
        replicated across the op boundary. Only the cache is split.

        `qb_overlap` (TPU_INDEXER_QB_OVERLAP) builds the variant that also takes
        the MLA q_b projection's input and fp8 weights `(x, w_q, w_s)`, all
        replicated, and returns its output `q` as a third, replicated result.
        It is `_fp8_linear_pallas_jax`, the function the q_b layer's own op
        runs, so `q` is bit-identical; what changes is only where it lands in
        the schedule: `streamindex_topk_dcp(overlap_fn=...)` pins it under the
        local SparseCore top-k, so on decode the TensorCore runs it while the
        top-k it would otherwise idle on is in flight.
        """
        topk = self.topk_tokens
        mesh = get_or_create_dcp_mesh(axis_name=DCP_AXIS_NAME)
        # Chunking cuts the replicated query-token axis, which is orthogonal to
        # the KV axis DCP shards, so the same knob applies here unchanged.
        chunk_tokens = envs.TPU_STREAMIDX_CHUNK_TOKENS
        hist_merge = envs.TPU_DCP_INDEXER_HIST_MERGE
        a2a_merge = envs.TPU_DCP_INDEXER_A2A_MERGE
        a2a_min_tokens = envs.TPU_DCP_INDEXER_A2A_MIN_TOKENS
        a2a_small_coll = envs.TPU_DCP_INDEXER_A2A_SMALL_COLL
        small_bucket = (
            envs.TPU_STREAMIDX_SMALL_BUCKET_BQ,
            envs.TPU_STREAMIDX_SMALL_BUCKET_BKVP,
            envs.TPU_STREAMIDX_SMALL_BUCKET_TOKENS,
        )
        kv_cache_mode = (
            envs.VLLM_TPU_INDEXER_KV_CACHE_MODE
            if envs.is_indexer_kv_cache_mode_explicit()
            else None
        )
        skip_empty_decode = envs.TPU_STREAMIDX_SKIP_EMPTY_DECODE
        skip_empty_decode_chunked = envs.TPU_STREAMIDX_SKIP_EMPTY_DECODE_CHUNKED
        mixed_bkvp = envs.TPU_STREAMIDX_MIXED_KV_PAGES
        mixed_bq = envs.TPU_STREAMIDX_MIXED_BQ
        decode_pack = envs.TPU_STREAMIDX_DECODE_PACK
        decode_ring = _streamidx_decode_ring()
        shared_meta = self._shared_meta
        verify_share_cfg = getattr(self, "_verify_share", None)
        global_group = None
        if envs.TPU_IDX_TOPK_SCHED_GROUPS:
            global_group = register_indexer_layer(self.k_cache.prefix)
        # TPU_DCP_RANK_OPERAND / TPU_DCP_INDEXER_A2A_SMALL_COLL: this rank's DCP
        # index arrives as a sharded i32 operand (one element per rank) instead
        # of the iota all_to_all.
        rank_operand = bool(envs.TPU_DCP_RANK_OPERAND or a2a_small_coll)
        rank_tensor = dcp_rank_operand() if rank_operand else None
        # TPU_DCP_INDEXER_SMALL_AG / TPU_DCP_INDEXER_A2A_SMALL_COLL: the kernel
        # collectives address peers by (lane, rank), both as data: the lane
        # rides in its own operand after the rank.
        small_ag = bool(
            envs.TPU_DCP_INDEXER_SMALL_AG
            and envs.TPU_SC_TOPK_DCP_MERGE_FLAT
            and rank_operand
        )
        use_lane = bool(small_ag or a2a_small_coll)
        lane_tensor = dcp_lane_operand() if use_lane else None
        k_write_compact = envs.TPU_INDEXER_K_WRITE_COMPACT
        qb_overlap_fn = self._qb_overlap_fn() if qb_overlap else _fp8_linear_pallas_jax

        def _streamidx_topk_dcp_impl(
            q_bytes: jax.Array,  # replicated, uint8 view of fp8 q
            weights: jax.Array,  # replicated
            cache_kv: jax.Array,  # this rank's position shard
            k_packed: jax.Array,  # replicated
            seq_lens: jax.Array,
            page_indices: jax.Array,  # virtual page ordinals
            cu_q_lens: jax.Array,
            distribution: jax.Array,
            qb_args: tuple[jax.Array, ...],  # (x, w_q, w_s), replicated, or ()
            rank_ids_arg: jax.Array | None,  # TPU_DCP_RANK_OPERAND: i32[dcp]
            lane_ids_arg: jax.Array | None = None,  # small collective lane id
        ) -> tuple[jax.Array, ...]:
            writer, kv_layout = _resolve_indexer_kv_cache_mode(
                cache_kv, k_packed, mode=kv_cache_mode
            )
            # `_cp_scatter_indexer_k` pads the packed fp8+scale rows out to
            # the cache's record width itself.
            cache_kv = _cp_scatter_indexer_k(
                cache_kv,
                k_packed,
                seq_lens,
                page_indices,
                cu_q_lens,
                mesh=mesh,
                cp_size=dcp_size,
                interleave_size=interleave_size,
                axis_name=DCP_AXIS_NAME,
                writer=writer,
                kv_layout=kv_layout,
                rank_ids=rank_ids_arg,
                compact=k_write_compact,
            )

            q = jax.lax.bitcast_convert_type(q_bytes, jnp.float8_e4m3fn)
            # TPU_DSA_VERIFY_TOPK_SHARE: scoring, local top-k and merge on
            # each request's first row (every row's K is written above).
            num_tokens = q.shape[0]
            (
                share_rows,
                q,
                weights,
                score_seq_lens,
                score_cu_q_lens,
                score_distribution,
            ) = _verify_share_score_inputs(
                verify_share_cfg,
                q,
                weights,
                seq_lens,
                cu_q_lens,
                distribution,
                dcp_size,
            )
            kv_pages_per_block, queries_per_block = _indexer_block_sizes(
                q,
                cache_kv,
                kv_layout,
                small_bucket,
                mixed_bkvp,
                decode_pack,
                score_seq_lens,
                page_indices,
                chunk_tokens,
                mixed_bq,
            )
            if share_rows is not None:
                kv_pages_per_block, queries_per_block = _verify_share_block_sizes(
                    (kv_pages_per_block, queries_per_block), verify_share_cfg
                )
            overlap = {}
            if qb_overlap:
                overlap = dict(
                    overlap_fn=qb_overlap_fn,
                    overlap_args=tuple(qb_args),
                    # Decode buckets only: the skinny kernel's M range.
                    overlap_pin_max_tokens=fp8_skinny.MAX_M,
                )
            # The histogram merge, if on, replaces the all-to-all one.
            large = _dcp_indexer_a2a_for_bucket(q.shape[0], True, a2a_min_tokens)
            out = streamindex_topk_dcp(
                q,
                weights,
                cache_kv,
                score_seq_lens,
                page_indices,
                score_cu_q_lens,
                score_distribution,
                mesh=mesh,
                k=topk,
                compression_ratio=1,
                dcp_size=dcp_size,
                interleave_size=interleave_size,
                num_kv_pages_per_block=kv_pages_per_block,
                num_queries_per_block=queries_per_block,
                kv_layout=kv_layout,
                skip_empty_decode=skip_empty_decode,
                skip_empty_decode_chunked=skip_empty_decode_chunked,
                chunk_tokens=chunk_tokens,
                a2a_merge=large and a2a_merge and not hist_merge,
                hist_merge=large and hist_merge,
                global_scheduling_group_id=global_group,
                dcp_rank_ids=rank_ids_arg,
                dcp_lane_ids=lane_ids_arg,
                small_all_gather=small_ag,
                a2a_small_coll=a2a_small_coll,
                decode_pack=decode_pack,
                decode_ring=decode_ring,
                shared_meta=shared_meta,
                **overlap,
            )
            local_topk, q_out = out if qb_overlap else (out, None)
            local_topk = _verify_share_expand_dcp(
                verify_share_cfg,
                share_rows,
                local_topk,
                seq_lens,
                cu_q_lens,
                num_tokens=num_tokens,
                mesh=mesh,
                dcp_size=dcp_size,
                interleave_size=interleave_size,
                rank_ids=rank_ids_arg,
            )
            if qb_overlap:
                return cache_kv, local_topk, q_out
            return cache_kv, local_topk

        # Fixed arity: torch custom-op schemas take no varargs. One signature
        # per (q_b overlap, rank operand) variant; trailing operands in that
        # order. Both flags off = exactly the eight operands it always had.
        def _streamidx_topk_dcp_jax(
            q_bytes: jax.Array,
            weights: jax.Array,
            cache_kv: jax.Array,
            k_packed: jax.Array,
            seq_lens: jax.Array,
            page_indices: jax.Array,
            cu_q_lens: jax.Array,
            distribution: jax.Array,
        ) -> tuple[jax.Array, jax.Array]:
            return _streamidx_topk_dcp_impl(  # pyrefly: ignore[bad-return]
                q_bytes,
                weights,
                cache_kv,
                k_packed,
                seq_lens,
                page_indices,
                cu_q_lens,
                distribution,
                (),
                None,
            )

        def _streamidx_topk_dcp_rank_jax(
            q_bytes: jax.Array,
            weights: jax.Array,
            cache_kv: jax.Array,
            k_packed: jax.Array,
            seq_lens: jax.Array,
            page_indices: jax.Array,
            cu_q_lens: jax.Array,
            distribution: jax.Array,
            rank_ids: jax.Array,  # i32[dcp], sharded: shard r holds r
        ) -> tuple[jax.Array, jax.Array]:
            return _streamidx_topk_dcp_impl(  # pyrefly: ignore[bad-return]
                q_bytes,
                weights,
                cache_kv,
                k_packed,
                seq_lens,
                page_indices,
                cu_q_lens,
                distribution,
                (),
                rank_ids,
            )

        def _streamidx_topk_dcp_qb_jax(
            q_bytes: jax.Array,
            weights: jax.Array,
            cache_kv: jax.Array,
            k_packed: jax.Array,
            seq_lens: jax.Array,
            page_indices: jax.Array,
            cu_q_lens: jax.Array,
            distribution: jax.Array,
            qb_x: jax.Array,  # q_b input, [num_tokens, q_lora_rank]
            qb_w: jax.Array,  # fp8 [q_lora_rank, n] (flipped runtime layout)
            qb_s: jax.Array,  # f32 [n] per-output-channel scale
        ) -> tuple[jax.Array, jax.Array, jax.Array]:
            return _streamidx_topk_dcp_impl(  # pyrefly: ignore[bad-return]
                q_bytes,
                weights,
                cache_kv,
                k_packed,
                seq_lens,
                page_indices,
                cu_q_lens,
                distribution,
                (qb_x, qb_w, qb_s),
                None,
            )

        def _streamidx_topk_dcp_qb_rank_jax(
            q_bytes: jax.Array,
            weights: jax.Array,
            cache_kv: jax.Array,
            k_packed: jax.Array,
            seq_lens: jax.Array,
            page_indices: jax.Array,
            cu_q_lens: jax.Array,
            distribution: jax.Array,
            qb_x: jax.Array,  # q_b input, [num_tokens, q_lora_rank]
            qb_w: jax.Array,  # fp8 [q_lora_rank, n] (flipped runtime layout)
            qb_s: jax.Array,  # f32 [n] per-output-channel scale
            rank_ids: jax.Array,  # i32[dcp], sharded: shard r holds r
        ) -> tuple[jax.Array, jax.Array, jax.Array]:
            return _streamidx_topk_dcp_impl(  # pyrefly: ignore[bad-return]
                q_bytes,
                weights,
                cache_kv,
                k_packed,
                seq_lens,
                page_indices,
                cu_q_lens,
                distribution,
                (qb_x, qb_w, qb_s),
                rank_ids,
            )

        def _streamidx_topk_dcp_rank_lane_jax(
            q_bytes: jax.Array,
            weights: jax.Array,
            cache_kv: jax.Array,
            k_packed: jax.Array,
            seq_lens: jax.Array,
            page_indices: jax.Array,
            cu_q_lens: jax.Array,
            distribution: jax.Array,
            rank_ids: jax.Array,  # i32[dcp], sharded: shard r holds r
            lane_ids: jax.Array,  # i32[dcp], sharded: each shard its lane
        ) -> tuple[jax.Array, jax.Array]:
            return _streamidx_topk_dcp_impl(  # pyrefly: ignore[bad-return]
                q_bytes,
                weights,
                cache_kv,
                k_packed,
                seq_lens,
                page_indices,
                cu_q_lens,
                distribution,
                (),
                rank_ids,
                lane_ids,
            )

        def _streamidx_topk_dcp_qb_rank_lane_jax(
            q_bytes: jax.Array,
            weights: jax.Array,
            cache_kv: jax.Array,
            k_packed: jax.Array,
            seq_lens: jax.Array,
            page_indices: jax.Array,
            cu_q_lens: jax.Array,
            distribution: jax.Array,
            qb_x: jax.Array,  # q_b input, [num_tokens, q_lora_rank]
            qb_w: jax.Array,  # fp8 [q_lora_rank, n] (flipped runtime layout)
            qb_s: jax.Array,  # f32 [n] per-output-channel scale
            rank_ids: jax.Array,  # i32[dcp], sharded: shard r holds r
            lane_ids: jax.Array,  # i32[dcp], sharded: each shard its lane
        ) -> tuple[jax.Array, jax.Array, jax.Array]:
            return _streamidx_topk_dcp_impl(  # pyrefly: ignore[bad-return]
                q_bytes,
                weights,
                cache_kv,
                k_packed,
                seq_lens,
                page_indices,
                cu_q_lens,
                distribution,
                (qb_x, qb_w, qb_s),
                rank_ids,
                lane_ids,
            )

        jax_fn = {
            (False, False, False): _streamidx_topk_dcp_jax,
            (False, True, False): _streamidx_topk_dcp_rank_jax,
            (True, False, False): _streamidx_topk_dcp_qb_jax,
            (True, True, False): _streamidx_topk_dcp_qb_rank_jax,
            (False, True, True): _streamidx_topk_dcp_rank_lane_jax,
            (True, True, True): _streamidx_topk_dcp_qb_rank_lane_jax,
        }[(bool(qb_overlap), bool(rank_operand), use_lane)]

        replicated = jax.sharding.PartitionSpec()
        sharded = jax.sharding.PartitionSpec(DCP_AXIS_NAME)
        op_name = f"pallas::streamidx_topk_dcp_{self.k_cache.prefix.replace('.', '_')}"
        if qb_overlap:
            op_name += "_qb"
        # Reuses the PCP export wrapper verbatim: nothing in it is PCP-specific
        # once the mesh and the specs are arguments, and the reason it exists --
        # `jax_placeholders` specializing the dynamic token dim while scaling
        # sharded dims to global size -- applies identically here.
        jax_op = pcp_streaming_jax_op(
            op_name,
            jax_fn,
            donate_argnums=(2,),
            mesh=mesh,
            input_partition_specs=(
                replicated,  # q_bytes
                replicated,  # weights
                sharded,  # cache_kv
                replicated,  # k_packed
                replicated,  # seq_lens
                replicated,  # page_indices
                replicated,  # cu_q_lens
                replicated,  # distribution
                *((replicated,) * 3 if qb_overlap else ()),  # x, w_q, w_s
                *((sharded,) if rank_operand else ()),  # rank ids
                *((sharded,) if use_lane else ()),  # lane ids
            ),
            output_partition_specs=(
                sharded,  # new cache_kv
                sharded,  # local_topk: [num_tokens, topk] per rank
                *((replicated,) if qb_overlap else ()),  # q
            ),
        )

        # We must overwrite the default fake implementation as vLLM uses
        # dynamic dimensions for the query.
        def _fake_streamidx_topk_dcp(
            q_bytes,
            weights,
            cache_kv,
            k_packed,
            seq_lens,
            page_indices,
            cu_q_lens,
            distribution,
            *rest,  # (qb_x, qb_w, qb_s) with qb_overlap, then rank, lane ids
            **kwargs,
        ):
            del weights, k_packed, seq_lens, page_indices, cu_q_lens, distribution
            del kwargs
            outs = (
                torch.empty_like(cache_kv),
                q_bytes.new_empty((q_bytes.shape[0], topk), dtype=torch.int32),
            )
            if qb_overlap:
                qb_x, qb_w = rest[0], rest[1]
                outs += (qb_x.new_empty((qb_x.shape[0], qb_w.shape[1])),)
            return outs

        jax_op.register_fake(_fake_streamidx_topk_dcp)

        def op(*args):
            if rank_tensor is not None:
                args = (*args, rank_tensor)
            if lane_tensor is not None:
                args = (*args, lane_tensor)
            new_cache, local_topk, *rest = jax_op(*args)
            args[2].copy_(new_cache)
            if qb_overlap:
                return local_topk, rest[0]
            return local_topk

        return op

    def _build_streamidx_dcp_qb_absorb_op(
        self, dcp_size: int, interleave_size: int, qb_mode: str
    ):
        """`TPU_INDEXER_OVERLAP_QB_ABSORB` variant of `_build_streamidx_dcp_op`.

        Schedules `q_b` under the local SparseCore top-k (`overlap_fn`) and
        `W_UK` absorption (`absorb_q`) under the Stage-2 SparseCore merge /
        compaction (`merge_overlap_fn`), returning `(local_topk, q, ql_nope)` so
        `PallasMLAttentionBackendImpl.forward` skips `_absorb_q` after the
        indexer wait.
        """
        topk = self.topk_tokens
        mesh = get_or_create_dcp_mesh(axis_name=DCP_AXIS_NAME)
        chunk_tokens = envs.TPU_STREAMIDX_CHUNK_TOKENS
        hist_merge = envs.TPU_DCP_INDEXER_HIST_MERGE
        a2a_merge = envs.TPU_DCP_INDEXER_A2A_MERGE
        a2a_min_tokens = envs.TPU_DCP_INDEXER_A2A_MIN_TOKENS
        a2a_small_coll = envs.TPU_DCP_INDEXER_A2A_SMALL_COLL
        pin_max_tokens = 224
        small_bucket = (
            envs.TPU_STREAMIDX_SMALL_BUCKET_BQ,
            envs.TPU_STREAMIDX_SMALL_BUCKET_BKVP,
            envs.TPU_STREAMIDX_SMALL_BUCKET_TOKENS,
        )
        kv_cache_mode = (
            envs.VLLM_TPU_INDEXER_KV_CACHE_MODE
            if envs.is_indexer_kv_cache_mode_explicit()
            else None
        )
        skip_empty_decode = envs.TPU_STREAMIDX_SKIP_EMPTY_DECODE
        skip_empty_decode_chunked = envs.TPU_STREAMIDX_SKIP_EMPTY_DECODE_CHUNKED
        mixed_bkvp = envs.TPU_STREAMIDX_MIXED_KV_PAGES
        mixed_bq = envs.TPU_STREAMIDX_MIXED_BQ
        decode_pack = envs.TPU_STREAMIDX_DECODE_PACK
        decode_ring = _streamidx_decode_ring()
        shared_meta = self._shared_meta
        verify_share_cfg = getattr(self, "_verify_share", None)
        global_group = None
        if envs.TPU_IDX_TOPK_SCHED_GROUPS:
            global_group = register_indexer_layer(self.k_cache.prefix)
        rank_operand = bool(envs.TPU_DCP_RANK_OPERAND or a2a_small_coll)
        rank_tensor = dcp_rank_operand() if rank_operand else None
        small_ag = bool(
            envs.TPU_DCP_INDEXER_SMALL_AG
            and envs.TPU_SC_TOPK_DCP_MERGE_FLAT
            and rank_operand
        )
        use_lane = bool(small_ag or a2a_small_coll)
        lane_tensor = dcp_lane_operand() if use_lane else None
        k_write_compact = envs.TPU_INDEXER_K_WRITE_COMPACT
        is_prequant = qb_mode == "prequant"

        qb_fn = {
            "prequant": _prequantized_matmul_jax,
            "pallas": _fp8_linear_pallas_jax,
            "pallas_hbm": _fp8_linear_pallas_hbm_pinned_jax,
            "xla": _quantized_matmul_jax,
        }[qb_mode]

        def _absorb_fn(
            q_out: jax.Array, w_uk_t: jax.Array
        ) -> tuple[jax.Array, jax.Array]:
            heads, nope_dim, _ = w_uk_t.shape
            head_dim = q_out.shape[1] // heads
            q_nope = q_out.reshape(q_out.shape[0], heads, head_dim)[..., :nope_dim]
            ql_nope = absorb_q(q_nope, w_uk_t.astype(q_nope.dtype))
            return q_out, ql_nope

        replicated = jax.sharding.PartitionSpec()
        sharded = jax.sharding.PartitionSpec(DCP_AXIS_NAME)

        def _impl(
            q_bytes: jax.Array,
            weights: jax.Array,
            cache_kv: jax.Array,
            k_packed: jax.Array,
            seq_lens: jax.Array,
            page_indices: jax.Array,
            cu_q_lens: jax.Array,
            distribution: jax.Array,
            ov_args: tuple[jax.Array, ...],
            w_uk_t: jax.Array,
            rank_ids_arg: jax.Array | None,
            lane_ids_arg: jax.Array | None = None,
        ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
            writer, kv_layout = _resolve_indexer_kv_cache_mode(
                cache_kv, k_packed, mode=kv_cache_mode
            )
            cache_kv = _cp_scatter_indexer_k(
                cache_kv,
                k_packed,
                seq_lens,
                page_indices,
                cu_q_lens,
                mesh=mesh,
                cp_size=dcp_size,
                interleave_size=interleave_size,
                axis_name=DCP_AXIS_NAME,
                writer=writer,
                kv_layout=kv_layout,
                rank_ids=rank_ids_arg,
                compact=k_write_compact,
            )
            q = jax.lax.bitcast_convert_type(q_bytes, jnp.float8_e4m3fn)
            # TPU_DSA_VERIFY_TOPK_SHARE: scoring, local top-k and merge on
            # each request's first row; q_b and the absorb still see them all.
            num_tokens = q.shape[0]
            (
                share_rows,
                q,
                weights,
                score_seq_lens,
                score_cu_q_lens,
                score_distribution,
            ) = _verify_share_score_inputs(
                verify_share_cfg,
                q,
                weights,
                seq_lens,
                cu_q_lens,
                distribution,
                dcp_size,
            )
            kv_pages_per_block, queries_per_block = _indexer_block_sizes(
                q,
                cache_kv,
                kv_layout,
                small_bucket,
                mixed_bkvp,
                decode_pack,
                score_seq_lens,
                page_indices,
                chunk_tokens,
                mixed_bq,
            )
            if share_rows is not None:
                kv_pages_per_block, queries_per_block = _verify_share_block_sizes(
                    (kv_pages_per_block, queries_per_block), verify_share_cfg
                )
            large = _dcp_indexer_a2a_for_bucket(q.shape[0], True, a2a_min_tokens)
            local_topk, (q_out, ql_nope) = streamindex_topk_dcp(
                q,
                weights,
                cache_kv,
                score_seq_lens,
                page_indices,
                score_cu_q_lens,
                score_distribution,
                mesh=mesh,
                k=topk,
                compression_ratio=1,
                dcp_size=dcp_size,
                interleave_size=interleave_size,
                num_kv_pages_per_block=kv_pages_per_block,
                num_queries_per_block=queries_per_block,
                kv_layout=kv_layout,
                skip_empty_decode=skip_empty_decode,
                skip_empty_decode_chunked=skip_empty_decode_chunked,
                chunk_tokens=chunk_tokens,
                a2a_merge=large and a2a_merge and not hist_merge,
                hist_merge=large and hist_merge,
                global_scheduling_group_id=global_group,
                dcp_rank_ids=rank_ids_arg,
                dcp_lane_ids=lane_ids_arg,
                small_all_gather=small_ag,
                a2a_small_coll=a2a_small_coll,
                decode_pack=decode_pack,
                decode_ring=decode_ring,
                shared_meta=shared_meta,
                overlap_fn=qb_fn,
                overlap_args=ov_args,
                merge_overlap_fn=_absorb_fn,
                merge_overlap_args=(w_uk_t,),
                overlap_pin_max_tokens=pin_max_tokens,
                overlap_out_specs=(replicated, replicated),
            )
            local_topk = _verify_share_expand_dcp(
                verify_share_cfg,
                share_rows,
                local_topk,
                seq_lens,
                cu_q_lens,
                num_tokens=num_tokens,
                mesh=mesh,
                dcp_size=dcp_size,
                interleave_size=interleave_size,
                rank_ids=rank_ids_arg,
            )
            return cache_kv, local_topk, q_out, ql_nope

        def _qba_jax(
            q_bytes: jax.Array,
            weights: jax.Array,
            cache_kv: jax.Array,
            k_packed: jax.Array,
            seq_lens: jax.Array,
            page_indices: jax.Array,
            cu_q_lens: jax.Array,
            distribution: jax.Array,
            qb_x: jax.Array,
            qb_w: jax.Array,
            qb_s: jax.Array,
            w_uk_t: jax.Array,
        ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
            return _impl(
                q_bytes,
                weights,
                cache_kv,
                k_packed,
                seq_lens,
                page_indices,
                cu_q_lens,
                distribution,
                (qb_x, qb_w, qb_s),
                w_uk_t,
                None,
            )

        def _qba_rank_jax(
            q_bytes: jax.Array,
            weights: jax.Array,
            cache_kv: jax.Array,
            k_packed: jax.Array,
            seq_lens: jax.Array,
            page_indices: jax.Array,
            cu_q_lens: jax.Array,
            distribution: jax.Array,
            qb_x: jax.Array,
            qb_w: jax.Array,
            qb_s: jax.Array,
            w_uk_t: jax.Array,
            rank_ids: jax.Array,
        ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
            return _impl(
                q_bytes,
                weights,
                cache_kv,
                k_packed,
                seq_lens,
                page_indices,
                cu_q_lens,
                distribution,
                (qb_x, qb_w, qb_s),
                w_uk_t,
                rank_ids,
            )

        def _qba_rank_lane_jax(
            q_bytes: jax.Array,
            weights: jax.Array,
            cache_kv: jax.Array,
            k_packed: jax.Array,
            seq_lens: jax.Array,
            page_indices: jax.Array,
            cu_q_lens: jax.Array,
            distribution: jax.Array,
            qb_x: jax.Array,
            qb_w: jax.Array,
            qb_s: jax.Array,
            w_uk_t: jax.Array,
            rank_ids: jax.Array,
            lane_ids: jax.Array,
        ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
            return _impl(
                q_bytes,
                weights,
                cache_kv,
                k_packed,
                seq_lens,
                page_indices,
                cu_q_lens,
                distribution,
                (qb_x, qb_w, qb_s),
                w_uk_t,
                rank_ids,
                lane_ids,
            )

        def _qba_pq_jax(
            q_bytes: jax.Array,
            weights: jax.Array,
            cache_kv: jax.Array,
            k_packed: jax.Array,
            seq_lens: jax.Array,
            page_indices: jax.Array,
            cu_q_lens: jax.Array,
            distribution: jax.Array,
            qb_xq: jax.Array,
            qb_xs: jax.Array,
            qb_w: jax.Array,
            qb_s: jax.Array,
            w_uk_t: jax.Array,
        ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
            return _impl(
                q_bytes,
                weights,
                cache_kv,
                k_packed,
                seq_lens,
                page_indices,
                cu_q_lens,
                distribution,
                (qb_xq, qb_xs, qb_w, qb_s),
                w_uk_t,
                None,
            )

        def _qba_pq_rank_jax(
            q_bytes: jax.Array,
            weights: jax.Array,
            cache_kv: jax.Array,
            k_packed: jax.Array,
            seq_lens: jax.Array,
            page_indices: jax.Array,
            cu_q_lens: jax.Array,
            distribution: jax.Array,
            qb_xq: jax.Array,
            qb_xs: jax.Array,
            qb_w: jax.Array,
            qb_s: jax.Array,
            w_uk_t: jax.Array,
            rank_ids: jax.Array,
        ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
            return _impl(
                q_bytes,
                weights,
                cache_kv,
                k_packed,
                seq_lens,
                page_indices,
                cu_q_lens,
                distribution,
                (qb_xq, qb_xs, qb_w, qb_s),
                w_uk_t,
                rank_ids,
            )

        def _qba_pq_rank_lane_jax(
            q_bytes: jax.Array,
            weights: jax.Array,
            cache_kv: jax.Array,
            k_packed: jax.Array,
            seq_lens: jax.Array,
            page_indices: jax.Array,
            cu_q_lens: jax.Array,
            distribution: jax.Array,
            qb_xq: jax.Array,
            qb_xs: jax.Array,
            qb_w: jax.Array,
            qb_s: jax.Array,
            w_uk_t: jax.Array,
            rank_ids: jax.Array,
            lane_ids: jax.Array,
        ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
            return _impl(
                q_bytes,
                weights,
                cache_kv,
                k_packed,
                seq_lens,
                page_indices,
                cu_q_lens,
                distribution,
                (qb_xq, qb_xs, qb_w, qb_s),
                w_uk_t,
                rank_ids,
                lane_ids,
            )

        jax_fn = {
            (False, False, False): _qba_jax,
            (False, True, False): _qba_rank_jax,
            (False, True, True): _qba_rank_lane_jax,
            (True, False, False): _qba_pq_jax,
            (True, True, False): _qba_pq_rank_jax,
            (True, True, True): _qba_pq_rank_lane_jax,
        }[(is_prequant, rank_operand, use_lane)]

        n_qba_specs = 5 if is_prequant else 4
        op_name = (
            f"pallas::streamidx_topk_dcp_{self.k_cache.prefix.replace('.', '_')}"
            f"_qba_{qb_mode}"
        )
        jax_op = pcp_streaming_jax_op(
            op_name,
            jax_fn,
            donate_argnums=(2,),
            mesh=mesh,
            input_partition_specs=(
                replicated,  # q_bytes
                replicated,  # weights
                sharded,  # cache_kv
                replicated,  # k_packed
                replicated,  # seq_lens
                replicated,  # page_indices
                replicated,  # cu_q_lens
                replicated,  # distribution
                *((replicated,) * n_qba_specs),  # q_b args + w_uk_t
                *((sharded,) if rank_operand else ()),  # rank ids
                *((sharded,) if use_lane else ()),  # lane ids
            ),
            output_partition_specs=(
                sharded,  # new cache_kv
                sharded,  # local_topk
                replicated,  # q_out
                replicated,  # ql_nope
            ),
        )

        def _fake_qba(
            q_bytes,
            weights,
            cache_kv,
            k_packed,
            seq_lens,
            page_indices,
            cu_q_lens,
            distribution,
            *rest,
            **kwargs,
        ):
            del k_packed, seq_lens, page_indices, cu_q_lens, distribution, kwargs
            if is_prequant:
                qb_xq, _, qb_w, _, w_uk_t = rest[:5]
                q_out = weights.new_empty(
                    (qb_xq.shape[0], qb_w.shape[1]), dtype=torch.bfloat16
                )
                ql_nope = weights.new_empty(
                    (qb_xq.shape[0], w_uk_t.shape[0], w_uk_t.shape[2]),
                    dtype=torch.bfloat16,
                )
            else:
                qb_x, qb_w, _, w_uk_t = rest[:4]
                q_out = qb_x.new_empty((qb_x.shape[0], qb_w.shape[1]))
                ql_nope = qb_x.new_empty(
                    (qb_x.shape[0], w_uk_t.shape[0], w_uk_t.shape[2])
                )
            return (
                torch.empty_like(cache_kv),
                q_bytes.new_empty((q_bytes.shape[0], topk), dtype=torch.int32),
                q_out,
                ql_nope,
            )

        jax_op.register_fake(_fake_qba)

        def op(*args):
            if rank_tensor is not None:
                args = (*args, rank_tensor)
            if lane_tensor is not None:
                args = (*args, lane_tensor)
            new_cache, local_topk, q_out, ql_nope = jax_op(*args)
            args[2].copy_(new_cache)
            return local_topk, q_out, ql_nope

        return op

    def forward_oot(
        self,
        hidden_states: torch.Tensor,
        q_values: torch.Tensor,
        k: torch.Tensor,
        weights: torch.Tensor,
        qb_overlap: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
        qb_absorb_overlap: tuple[str, tuple[torch.Tensor, ...]] | None = None,
        qb_rope: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> (
        torch.Tensor
        | tuple[torch.Tensor, torch.Tensor | None]
        | tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]
    ):
        """`qb_overlap=(x, w_q, w_s)` (TPU_INDEXER_QB_OVERLAP) also returns the
        MLA q_b projection of `x`, computed under the SparseCore top-k: a pair
        `(topk, q)`, `q` None where the op did not run (the caller then runs
        the projection itself).

        `qb_absorb_overlap=(mode, args)` (TPU_INDEXER_OVERLAP_QB_ABSORB) also
        absorbs `W_UK` under the merge wait and returns `(topk, q, ql_nope)`.

        `qb_rope=(w_uk_t, rope_tab)` with `qb_overlap` (no DCP) returns
        `(topk, q_pe, ql_nope)`: `absorb_q_rope(q, w_uk_t, rope_tab)` of the
        projection, computed under the top-k. Where that op was not built it is
        `qb_overlap`'s `(topk, q, None)`."""
        rows, q, ql_nope = self._forward_impl(
            hidden_states, q_values, k, weights, qb_overlap, qb_absorb_overlap, qb_rope
        )
        if qb_absorb_overlap is not None or qb_rope is not None:
            return rows, q, ql_nope
        return rows if qb_overlap is None else (rows, q)

    def _forward_impl(
        self,
        hidden_states: torch.Tensor,
        q_values: torch.Tensor,
        k: torch.Tensor,
        weights: torch.Tensor,
        qb_overlap: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None,
        qb_absorb_overlap: tuple[str, tuple[torch.Tensor, ...]] | None = None,
        qb_rope: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        assert q_values.dtype == torch.float8_e4m3fn, (
            f"streamindex_topk expects fp8 q, got {q_values.dtype}"
        )

        k_quant, k_scale = quantize_tensor(
            k,
            torch.float8_e4m3fn,
            axis=-1,
            use_ue8m0=True,
        )
        # Pack per-token fp8 values + 1-byte e8m0 scale into the uint8 row
        # layout the TPU kernel unpacks (head_dim value bytes + 1 scale byte).
        # cat requires a single dtype, so view the fp8 values as raw bytes.
        k_quant_packed = torch.cat([k_quant.view(torch.uint8), k_scale], dim=-1)

        attn_metadata = get_forward_context().attn_metadata
        metadata = None
        if isinstance(attn_metadata, dict):
            metadata = attn_metadata.get(self.k_cache.prefix)
        if not isinstance(metadata, AttentionMetadata):
            return self.topk_indices_buffer, None, None

        # uint8 [num_blocks, block_size_per_kv_packing, kv_packing, lkv_dim],
        # lkv_dim = head_dim + 1 padded to a 128 multiple
        kv_cache = self.k_cache.kv_cache
        if kv_cache.numel() == 0:
            return self.topk_indices_buffer, None, None

        seq_lens = metadata.seq_lens
        page_indices = metadata.block_tables
        cu_q_lens = metadata.query_start_loc
        rd = metadata.request_distribution
        distribution = torch.stack([rd[0], rd[0], rd[2]])

        q_b_out = None
        ql_nope_out = None
        qba_ops = getattr(self, "topk_op_dcp_qb_absorb", None)
        topk_op_dcp_qb = getattr(self, "topk_op_dcp_qb", None)
        topk_op_qb = getattr(self, "topk_op_qb", None)
        topk_op_qb_rope = getattr(self, "topk_op_qb_rope", None)
        if qb_absorb_overlap is not None and qba_ops:
            qb_mode, qba_args = qb_absorb_overlap
            qba_op = qba_ops.get(qb_mode)
            if qba_op is not None:
                topk_indices, q_b_out, ql_nope_out = qba_op(
                    q_values.view(torch.uint8),
                    weights,
                    kv_cache,
                    k_quant_packed,
                    seq_lens,
                    page_indices,
                    cu_q_lens,
                    distribution,
                    *qba_args,
                )
            elif self.topk_op_dcp is not None:
                topk_indices = self.topk_op_dcp(
                    q_values.view(torch.uint8),
                    weights,
                    kv_cache,
                    k_quant_packed,
                    seq_lens,
                    page_indices,
                    cu_q_lens,
                    distribution,
                )
            else:
                topk_indices = self.topk_op(
                    q_values.view(torch.uint8),
                    weights,
                    kv_cache,
                    k_quant_packed,
                    seq_lens,
                    page_indices,
                    cu_q_lens,
                    distribution,
                )
        elif qb_overlap is not None and topk_op_dcp_qb is not None:
            # Same op plus the MLA q_b projection, run under the top-k.
            topk_indices, q_b_out = topk_op_dcp_qb(
                q_values.view(torch.uint8),
                weights,
                kv_cache,
                k_quant_packed,
                seq_lens,
                page_indices,
                cu_q_lens,
                distribution,
                *qb_overlap,
            )
        elif (
            qb_overlap is not None
            and qb_rope is not None
            and topk_op_qb_rope is not None
        ):
            # q_b, the W_UK absorb and the q rope, run under the top-k.
            topk_indices, ql_nope_out, q_b_out = topk_op_qb_rope(
                q_values.view(torch.uint8),
                weights,
                kv_cache,
                k_quant_packed,
                seq_lens,
                page_indices,
                cu_q_lens,
                distribution,
                *qb_overlap,
                *qb_rope,
            )
        elif qb_overlap is not None and topk_op_qb is not None:
            topk_indices, q_b_out = topk_op_qb(
                q_values.view(torch.uint8),
                weights,
                kv_cache,
                k_quant_packed,
                seq_lens,
                page_indices,
                cu_q_lens,
                distribution,
                *qb_overlap,
            )
        elif self.topk_op_dcp is not None:
            # DCP replicates the queries, so the token
            # inputs are already the whole batch in request-major order. What
            # comes back is not global positions but this rank's own local
            # cache indices, left-packed and `-1` padded -- the attention side
            # consumes them directly and merges across ranks by log-sum-exp.
            topk_indices = self.topk_op_dcp(
                q_values.view(torch.uint8),
                weights,
                kv_cache,
                k_quant_packed,
                seq_lens,
                page_indices,
                cu_q_lens,
                distribution,
            )
        else:
            topk_indices = self.topk_op(
                q_values.view(torch.uint8),
                weights,
                kv_cache,
                k_quant_packed,
                seq_lens,
                page_indices,
                cu_q_lens,
                distribution,
            )

        # The top-k ops return a (topk, q) pair only with a q_b layer, which
        # this path never passes.
        rows = self._write_topk_rows(
            hidden_states.shape[0],
            topk_indices,  # pyrefly: ignore[bad-argument-type]
        )
        if envs.TPU_INDEXER_TOPK_SHARED_READ:
            # Read back what the skip_topk layers will read, so the attention
            # index prep is one CSE class across them.
            return self.topk_indices_buffer, q_b_out, ql_nope_out
        return rows, q_b_out, ql_nope_out

    def _write_topk_rows(
        self, num_tokens: int, topk_indices: torch.Tensor
    ) -> torch.Tensor:
        """The rows the -1 fill plus partial write would leave, in one update.

        Writes the `_topk_rows` with a single row update through a donating op
        (see `_TOPK_ROWS_UPDATE_OP`), so XLA updates the table in place: same
        contents, no full-table copy per indexed layer. Returns those rows
        rather than the buffer, so attention reads them instead of a whole
        `[max_num_batched_tokens, width]` buffer version. The buffer still gets
        the same contents for the layers that reuse it.
        """
        buf = self.topk_indices_buffer
        rows = _topk_rows(buf, self.topk_tokens, num_tokens, topk_indices)
        buf.copy_(_TOPK_ROWS_UPDATE_OP(buf, rows))
        return rows


_qprep_ops: dict[tuple[int, int, int], Any] = {}


def _indexer_qprep_jax(
    q: jax.Array,
    c: jax.Array,
    s: jax.Array,
    n_head: int,
    rope_dim: int,
    min_tokens: int,
) -> tuple[jax.Array, jax.Array]:
    from vllm_torchtpu.kernels import indexer_qprep

    if q.shape[0] < min_tokens:
        return indexer_qprep.reference(q, c, s, n_head=n_head, rope_dim=rope_dim)
    return indexer_qprep.indexer_q_prep(q, c, s, n_head=n_head, rope_dim=rope_dim)


def _get_indexer_qprep_op(n_head: int, rope_dim: int, min_tokens: int):
    """TPU_INDEXER_QPREP_FUSED: the torch op around `kernels.indexer_qprep`.

    Built at rebind (model construction), never under Dynamo. Token counts
    below `min_tokens` take the same expression in plain XLA instead; that
    choice is made on the static JAX shape, so torch traces one op for every
    bucket."""
    key = (n_head, rope_dim, min_tokens)
    op = _qprep_ops.get(key)
    if op is not None:
        return op

    def fn(q: jax.Array, c: jax.Array, s: jax.Array) -> tuple[jax.Array, jax.Array]:
        return _indexer_qprep_jax(q, c, s, n_head, rope_dim, min_tokens)

    def fake(q, c, s):
        return (
            torch.empty(
                (q.shape[0], n_head, c.shape[-1]),
                dtype=torch.float8_e4m3fn,
                device=q.device,
            ),
            torch.empty((q.shape[0], n_head), dtype=torch.float32, device=q.device),
        )

    op = pallas.jax_op(f"pallas::indexer_qprep_h{n_head}_r{rope_dim}_m{min_tokens}", fn)
    op.register_fake(fake)
    _qprep_ops[key] = op
    return op


_qb_qprep_ops: dict[tuple[int, int, int], Any] = {}


def _get_indexer_qb_qprep_op(n_head: int, rope_dim: int, min_tokens: int):
    """TPU_INDEXER_QB_QPREP_FUSED: `_get_indexer_qprep_op` of the indexer's
    `prequantized_matmul` output, in one kernel
    (`kernels.indexer_qprep.indexer_qb_q_prep`). Shapes that kernel does not
    take run the two ops it replaces. Built at rebind, never under Dynamo."""
    key = (n_head, rope_dim, min_tokens)
    op = _qb_qprep_ops.get(key)
    if op is not None:
        return op
    from vllm_torchtpu.kernels import indexer_qprep

    def fn(
        x_q: jax.Array,
        x_scale: jax.Array,
        w_q: jax.Array,
        w_s: jax.Array,
        c: jax.Array,
        s: jax.Array,
    ) -> tuple[jax.Array, jax.Array]:
        if x_q.shape[0] >= min_tokens and indexer_qprep.supports_qb_q_prep(
            x_q.shape[0], x_q.shape[1], w_q.shape[1], n_head, c.shape[-1], rope_dim
        ):
            return indexer_qprep.indexer_qb_q_prep(
                x_q, x_scale, w_q, w_s, c, s, n_head=n_head, rope_dim=rope_dim
            )
        q = _prequantized_matmul_jax(x_q, x_scale, w_q, w_s)
        return _indexer_qprep_jax(q, c, s, n_head, rope_dim, min_tokens)

    def fake(x_q, x_scale, w_q, w_s, c, s):
        return (
            torch.empty(
                (x_q.shape[0], n_head, c.shape[-1]),
                dtype=torch.float8_e4m3fn,
                device=x_q.device,
            ),
            torch.empty((x_q.shape[0], n_head), dtype=torch.float32, device=x_q.device),
        )

    op = pallas.jax_op(
        f"pallas::indexer_qb_qprep_h{n_head}_r{rope_dim}_m{min_tokens}", fn
    )
    op.register_fake(fake)
    _qb_qprep_ops[key] = op
    return op


def rope_half_split_leading_cs(
    rotary_emb, positions: torch.Tensor, like: torch.Tensor, d: int, rope_dim: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """The `C` and `S` rows of `rope_half_split_leading`, `[T, d]` each, built
    by the same ops (so XLA shares them with the k rope)."""
    t = positions.flatten().shape[0]
    cos_sin = rotary_emb._match_cos_sin_cache_dtype(like).index_select(
        0, positions.flatten()
    )
    cos, sin = cos_sin.chunk(2, dim=-1)
    parts_c, parts_s = [cos, cos], [-sin, sin]
    if d > rope_dim:
        parts_c.append(cos.new_ones(t, d - rope_dim))
        parts_s.append(sin.new_zeros(t, d - rope_dim))
    return torch.cat(parts_c, dim=-1), torch.cat(parts_s, dim=-1)


class VllmTPUIndexerCache(DeepseekV32IndexerCache):
    """Indexer K cache retyped onto the TPU backend. See `VllmTPUIndexer`."""

    def get_attn_backend(self) -> type[DeepseekV32IndexerBackend]:
        return VllmTPUDeepseekV32IndexerBackend


class VllmTPUIndexer(Indexer):
    """TPU-optimized out-of-tree wrapper for Indexer.

    Never constructed directly. `Indexer` is neither a `CustomOp` nor a
    `PluggableLayer`, so it has no `register_oot` hook, and
    `DeepseekV2MLAAttention` builds it before this plugin sees it. `rebind`
    retypes the finished instance in place: state is preserved, method lookup
    moves to this class.
    """

    @classmethod
    def rebind(cls, indexer: Indexer) -> "VllmTPUIndexer":
        """Retype an in-tree `Indexer`, and its K cache, onto the TPU path."""
        if isinstance(indexer, cls):
            return indexer
        assert indexer.quant_block_size == indexer.head_dim, (
            "streamindex_topk requires quant_block_size == head_dim, got "
            f"{indexer.quant_block_size} != {indexer.head_dim}"
        )
        indexer.__class__ = cls
        indexer.k_cache.__class__ = VllmTPUIndexerCache
        # ue8m0 keeps one scale byte per quant block; upstream sizes the row for
        # a 4-byte fp32 scale. Resize in place rather than rebuilding: the cache
        # is already registered in `static_forward_context` under its prefix and
        # a second instance would be rejected as a duplicate. `get_kv_cache_spec`
        # reads `head_dim` lazily, so this lands before the runner collects specs.
        indexer.k_cache.head_dim = (
            indexer.head_dim + indexer.head_dim // indexer.quant_block_size
        )
        # pyrefly: ignore[bad-argument-type]
        indexer._qprep_op = None
        # pyrefly: ignore[bad-argument-type]
        indexer._qb_qprep_op = None
        if envs.TPU_INDEXER_QPREP_FUSED:
            # pyrefly: ignore[bad-argument-type]
            indexer._qprep_op = _get_indexer_qprep_op(
                indexer.n_head,
                indexer.rope_dim,
                envs.TPU_INDEXER_QPREP_FUSED_MIN_TOKENS,
            )
            if envs.TPU_INDEXER_QB_QPREP_FUSED:
                # pyrefly: ignore[bad-argument-type]
                indexer._qb_qprep_op = _get_indexer_qb_qprep_op(
                    indexer.n_head,
                    indexer.rope_dim,
                    envs.TPU_INDEXER_QPREP_FUSED_MIN_TOKENS,
                )
        return cast("VllmTPUIndexer", indexer)

    def permute_rope_to_half_split(self) -> None:
        """TPU_INDEXER_ROPE_NEOX_PERMUTE: put each head's rope columns of
        `wq_b`, the k rope columns of `wk_weights_proj` and the matching
        `k_norm` affine entries in half-split order (see
        `mla_rope_half_split_perm`); `forward` then runs the rope NeoX-style.

        The rope part is the first `rope_dim` channels of each `head_dim` head
        (q) and of k. `k_norm` is a LayerNorm over all `head_dim` k channels:
        its mean / variance do not depend on channel order, so permuting its
        per-channel weight and bias with the same index keeps it exact. q and
        k are fp8-quantized per `head_dim` row (one block), whose amax is order
        independent, and the cache stores P k consistently. Runs on the
        processed runtime weights; idempotent.
        """
        if getattr(self, "_rope_neox_permuted", False):
            return
        rope, hd, nh = self.rope_dim, self.head_dim, self.n_head
        permute_linear_output_channels(
            self.wq_b, mla_rope_output_index(nh * hd, rope, hd, 0, nh)
        )
        kw = self.wk_weights_proj
        flipped = getattr(kw, WEIGHT_FLIPPED_ATTR, False)
        kw_n_out = cast(torch.Tensor, kw.weight).shape[1 if flipped else 0]
        assert kw_n_out == hd + nh, (kw_n_out, hd, nh)
        permute_linear_output_channels(
            kw, mla_rope_output_index(kw_n_out, rope, 0, 0, 1)
        )
        norm_index = mla_rope_output_index(hd, rope, 0, 0, 1)
        updated = []
        for name, param in list(self.k_norm.named_parameters(recurse=False)):
            if param.ndim != 1 or param.shape[0] != hd:
                raise NotImplementedError(
                    f"indexer rope permutation: k_norm.{name} "
                    f"{tuple(param.shape)} is not per k channel"
                )
            new = _index_select_bits(param.data, 0, norm_index)
            replace_parameter(self.k_norm, name, Parameter(new, requires_grad=False))
            updated.append(getattr(self.k_norm, name))
        if updated and updated[0].device.type == "tpu":
            synchronize_tensors(updated)
        self._rope_neox_permuted = True

    # Widens Indexer.forward: an optional q_b_layer (plus optional w_uk_t / q_c_fp8).
    def forward(  # pyrefly: ignore[bad-override]
        self,
        hidden_states: torch.Tensor,
        qr: torch.Tensor,
        positions,
        rotary_emb,
        q_b_layer: torch.nn.Module | None = None,
        kw: torch.Tensor | None = None,
        q_index: torch.Tensor | None = None,
        w_uk_t: torch.Tensor | None = None,
        q_c_fp8: tuple[torch.Tensor, torch.Tensor] | None = None,
        qb_rope: tuple[torch.Tensor, torch.Tensor] | None = None,
        q_index_fp8: tuple[torch.Tensor, ...] | None = None,
    ) -> (
        torch.Tensor
        | tuple[torch.Tensor, torch.Tensor | None]
        | tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]
    ):
        """`q_b_layer` (TPU_INDEXER_QB_OVERLAP): also return `q_b_layer(qr)`,
        run inside the top-k op, as `(topk, q)`; `q` None where the op could
        not take it (the caller runs `q_b_layer` itself).

        `qb_rope=(w_uk_t, rope_tab)` with `q_b_layer` (no DCP): return
        `(topk, q_pe, ql_nope)`, `absorb_q_rope(q_b_layer(qr), w_uk_t,
        rope_tab)` run inside the top-k op; `(topk, q, None)` where only the
        projection ran there, `(topk, None, None)` where neither did.

        `w_uk_t` (TPU_INDEXER_OVERLAP_QB_ABSORB): also absorb `W_UK` inside the
        top-k op's merge wait and return `(topk, q, ql_nope)`; `q` and `ql_nope`
        are None where the op could not take it. When `q_c_fp8` is provided
        (TPU_FUSED_NORM_QKVA), `q_b` uses `_prequantized_matmul_jax` directly.

        `kw` (TPU_PREFILL_SEQ_PARALLEL): `wk_weights_proj` of every token of
        the step, computed by the caller; `hidden_states` then holds only this
        core's rows, and the top-k op reads the step's token count from `qr`.

        `q_index` (TPU_PREFILL_LATENT_GATHER_FP8): `wq_b(qr)`, computed by the
        caller from the gathered fp8 q latent; `qr` is then None.

        `q_index_fp8=(x_q, x_scale, w_q, w_s)` (TPU_PREFILL_QA_NORM_QUANT):
        `q_index` as `prequantized_matmul` operands, so the q prep can run the
        matmul itself (TPU_INDEXER_QB_QPREP_FUSED)."""
        permuted = getattr(self, "_rope_neox_permuted", False)
        qprep_op = getattr(self, "_qprep_op", None)
        qprep = (
            qprep_op is not None
            and permuted
            and rope_half_split_leading_supported(rotary_emb)
        )
        qb_qprep_op = getattr(self, "_qb_qprep_op", None) if qprep else None
        if q_index_fp8 is not None and qb_qprep_op is None:
            q_index = prequantized_matmul(*q_index_fp8)
            q_index_fp8 = None
        if q_index_fp8 is None:
            q = self.wq_b(qr)[0] if q_index is None else q_index
            if qr is None:
                qr = q
            q = q.view(-1, self.n_head, self.head_dim)
        else:
            assert q_index is None and qr is not None
            q = None
        if kw is None:
            # Fused wk + weights_proj: one GEMM, then split
            kw, _ = self.wk_weights_proj(hidden_states)
        else:
            hidden_states = qr
        k = kw[:, : self.head_dim]
        weights = kw[:, self.head_dim :]

        k = self.k_norm(k)
        if qprep:
            # TPU_INDEXER_QPREP_FUSED: q rope + per-(token, head) amax + fp8
            # cast in one pass over the [T, H*D] wq_b output, written straight
            # in the [T, H, D] layout the top-k op reads.
            k = rope_half_split_leading(rotary_emb, positions, k, self.rope_dim)
            c, s_ = rope_half_split_leading_cs(
                rotary_emb,
                positions,
                qr if q is None else q,
                self.head_dim,
                self.rope_dim,
            )
            if q is None:
                assert qb_qprep_op is not None and q_index_fp8 is not None
                q_fp8, q_scale = qb_qprep_op(*q_index_fp8, c, s_)
            else:
                assert qprep_op is not None
                q_fp8, q_scale = qprep_op(
                    q.reshape(-1, self.n_head * self.head_dim), c, s_
                )
            q_scale = q_scale.view(-1, self.n_head, 1)
            return self._finish_forward(
                hidden_states,
                qr,
                q_fp8,
                q_scale,
                k,
                weights,
                q_b_layer,
                w_uk_t=w_uk_t,
                q_c_fp8=q_c_fp8,
                qb_rope=qb_rope,
            )
        if permuted and rope_half_split_leading_supported(rotary_emb):
            # Half-split columns: rope the whole head in place, no split/cat.
            q = rope_half_split_leading(rotary_emb, positions, q, self.rope_dim)
            k = rope_half_split_leading(rotary_emb, positions, k, self.rope_dim)
        else:
            q_pe, q_nope = torch.split(
                q, [self.rope_dim, self.head_dim - self.rope_dim], dim=-1
            )
            k_pe, k_nope = torch.split(
                k, [self.rope_dim, self.head_dim - self.rope_dim], dim=-1
            )
            if permuted:
                q_pe, k_pe = rope_half_split(
                    rotary_emb, positions, q_pe, k_pe.unsqueeze(1)
                )
            else:
                q_pe, k_pe = rotary_emb(positions, q_pe, k_pe.unsqueeze(1))
            # A key was passed in, so one comes back.
            assert k_pe is not None
            # Note: RoPE (NeoX) can introduce extra leading dimensions during
            # compilation so we need to reshape back to token-flattened shapes
            q_pe = q_pe.reshape(-1, self.n_head, self.rope_dim)
            k_pe = k_pe.reshape(-1, 1, self.rope_dim)

            # `rotary_emb` is shape-preserving; `q_pe` is already
            # [num_tokens, n_head, rope_dim].
            q = torch.cat([q_pe, q_nope], dim=-1)
            # `k_pe` is [num_tokens, 1, rope_dim] (MQA).
            k = torch.cat([k_pe.squeeze(-2), k_nope], dim=-1)

        # we only quant q here since k quant is fused with cache insertion
        q = q.view(-1, self.head_dim)
        q_fp8, q_scale = quantize_tensor(
            q, torch.float8_e4m3fn, axis=-1, use_ue8m0=False
        )
        q_fp8 = q_fp8.view(-1, self.n_head, self.head_dim)
        q_scale = q_scale.view(-1, self.n_head, 1)
        return self._finish_forward(
            hidden_states,
            qr,
            q_fp8,
            q_scale,
            k,
            weights,
            q_b_layer,
            w_uk_t=w_uk_t,
            q_c_fp8=q_c_fp8,
            qb_rope=qb_rope,
        )

    def _finish_forward(
        self,
        hidden_states,
        qr,
        q_fp8,
        q_scale,
        k,
        weights,
        q_b_layer,
        *,
        w_uk_t=None,
        q_c_fp8=None,
        qb_rope=None,
    ):
        # q_scale is fp32, so fold it in and cast back: the kernel expects the
        # weights in the activation dtype.
        weights_dtype = weights.dtype
        weights = (
            weights.unsqueeze(-1) * q_scale * self.softmax_scale * self.n_head**-0.5
        )
        weights = weights.squeeze(-1).to(weights_dtype)

        if w_uk_t is not None:
            if q_b_layer is None:
                return self.indexer_op(hidden_states, q_fp8, k, weights), None, None
            operands = _qb_absorb_operands(q_b_layer, use_prequant=q_c_fp8 is not None)
            if operands is None:
                return self.indexer_op(hidden_states, q_fp8, k, weights), None, None
            qb_w, qb_s, qb_mode = operands
            if qb_mode == "prequant":
                assert q_c_fp8 is not None
                qb_xq, qb_xs = q_c_fp8
                qba_args: tuple[torch.Tensor, ...] = (qb_xq, qb_xs, qb_w, qb_s, w_uk_t)
            else:
                qb_x = qr.reshape(-1, qr.shape[-1])
                qba_args = (qb_x, qb_w, qb_s, w_uk_t)
            return self.indexer_op(
                hidden_states,
                q_fp8,
                k,
                weights,
                qb_absorb_overlap=(qb_mode, qba_args),
            )

        if q_b_layer is None:
            return self.indexer_op(hidden_states, q_fp8, k, weights)
        operands = _qb_overlap_operands(q_b_layer)
        if operands is None:
            rows = self.indexer_op(hidden_states, q_fp8, k, weights)
            return (rows, None) if qb_rope is None else (rows, None, None)
        qb_x = qr.reshape(-1, qr.shape[-1])
        if qb_rope is not None:
            return self.indexer_op(
                hidden_states,
                q_fp8,
                k,
                weights,
                qb_overlap=(qb_x, *operands),
                qb_rope=qb_rope,
            )
        return self.indexer_op(
            hidden_states, q_fp8, k, weights, qb_overlap=(qb_x, *operands)
        )


# --- MLA rope in half-split order (TPU_MLA_ROPE_NEOX_PERMUTE) ---------------
#
# GPT-J (interleaved) rope pairs channels (2i, 2i+1); NeoX rope pairs
# (i, i + d/2). With P = [0, 2, ..., d-2, 1, 3, ..., d-1] and new[j] = old[P[j]],
# neox(P x) = P gptj(x) elementwise-exactly, and (P q).(P k) = q.k. So permuting
# the rope output columns of the q projection and of the k_pe projection by
# the same P, and running the rope NeoX-style, leaves every attention score
# unchanged while the KV cache holds P k_pe consistently. The win is layout:
# the `x[..., ::2]` split forces a tokens-minor relayout of q on TPU.


def mla_rope_half_split_perm(rope_dim: int) -> torch.Tensor:
    """`P` above: the old channel each new channel reads (evens, then odds)."""
    assert rope_dim % 2 == 0, f"rope dim {rope_dim} must be even"
    return torch.cat([torch.arange(0, rope_dim, 2), torch.arange(1, rope_dim, 2)])


def mla_rope_output_index(
    n_out: int, rope_dim: int, period: int, offset: int, count: int
) -> torch.Tensor:
    """A gather index over `n_out` output channels that applies `P` to `count`
    rope segments at `offset + i * period`, identity elsewhere."""
    index = torch.arange(n_out)
    perm = mla_rope_half_split_perm(rope_dim)
    for i in range(count):
        start = offset + i * period
        assert start + rope_dim <= n_out, (start, rope_dim, n_out)
        index[start : start + rope_dim] = start + perm
    return index


_SAME_WIDTH_INT = {1: torch.uint8, 2: torch.int16, 4: torch.int32, 8: torch.int64}


def _index_select_bits(t: torch.Tensor, axis: int, index: torch.Tensor):
    """`index_select` that moves raw bits, so fp8 / bf16 / fp32 are all exact
    and no dtype-specific gather support is needed on the device."""
    as_int = t.view(_SAME_WIDTH_INT[t.element_size()])
    out = torch.index_select(as_int, axis, index.to(t.device))
    return fresh_buffer(out.view(t.dtype))


def permute_linear_output_channels(layer: torch.nn.Module, index: torch.Tensor):
    """Reorder a processed linear layer's output channels: `out'[j] = out[index[j]]`.

    Runs after the quant method's `process_weights_after_loading`, so it reads
    the runtime layout: `weight` is `[n_in, n_out]` when flipped
    (`WEIGHT_FLIPPED_ATTR`) and `[n_out, n_in]` otherwise; any other parameter
    (FP8 `weight_scale` `[1, n_blocks, 1, n_out]` / `[n_out]`, a bias) is
    per output channel on its last axis, else on axis 0, else a per-tensor
    scalar. Anything else is a layout this does not know and raises.
    """
    n_out = index.numel()
    flipped = getattr(layer, WEIGHT_FLIPPED_ATTR, False)
    updated = []
    for name, param in list(layer.named_parameters(recurse=False)):
        t = param.data
        if name in (FP8_PALLAS_WEIGHT, FP8_PALLAS_SCALE):
            # TPU_FP8_LINEAR_PALLAS's zero-padded [.., n_pad] kernel copy: permute
            # the real channels, leave the pad channels where they are.
            pad = torch.arange(n_out, t.shape[-1], dtype=index.dtype)
            new = _index_select_bits(t, t.ndim - 1, torch.cat([index, pad]))
            replace_parameter(layer, name, Parameter(new, requires_grad=False))
            updated.append(getattr(layer, name))
            continue
        if name == "weight":
            axis = 1 if flipped else 0
            if t.ndim != 2 or t.shape[axis] != n_out:
                raise NotImplementedError(
                    f"rope permutation: weight {tuple(t.shape)} (flipped="
                    f"{flipped}) has no {n_out}-wide output axis"
                )
        elif t.ndim >= 1 and t.shape[-1] == n_out:
            axis = t.ndim - 1
        elif t.ndim >= 1 and t.shape[0] == n_out:
            axis = 0
        elif t.numel() == 1:
            continue
        else:
            raise NotImplementedError(
                f"rope permutation: parameter {name} {tuple(t.shape)} is not "
                f"per output channel of a {n_out}-wide layer"
            )
        new = _index_select_bits(t, axis, index)
        replace_parameter(layer, name, Parameter(new, requires_grad=False))
        updated.append(getattr(layer, name))
    if updated and updated[0].device.type == "tpu":
        synchronize_tensors(updated)


def rope_half_split(rotary_emb, positions, query, key):
    """`rotary_emb`'s own arithmetic, NeoX-style, without touching the module
    (`get_rope` shares one instance across every layer that asks for it)."""
    if isinstance(rotary_emb, DeepseekScalingRotaryEmbedding):
        return VllmDeepseekScalingRotaryEmbedding.apply_rope(
            rotary_emb, positions, query, key, is_neox_style=True
        )
    return RotaryEmbedding.forward_static(
        positions,
        query,
        key,
        rotary_emb.head_size,
        rotary_emb.rotary_dim,
        rotary_emb._match_cos_sin_cache_dtype(query),
        True,
    )


def mla_q_rope_table(rotary_emb, positions: torch.Tensor, query: torch.Tensor):
    """Per-token f32 `[T, 2, 128]` table for the in-kernel q rope
    (TPU_MLA_DECODE_PROLOGUE): row 0 C = [cos, cos, cos, cos], row 1
    S = [-sin, sin, -sin, sin], from the same cos/sin rows `rope_half_split`
    reads (so the gather is shared with the k_pe rope). Lanes 64:128 line up
    with q_pe in lanes 128:256 of the raw 192 + 64 q head; the kernel forms
    x*C + rot(x)*S there. Negation and the f32 widening are exact."""
    if isinstance(rotary_emb, DeepseekScalingRotaryEmbedding):
        cache = rotary_emb.cos_sin_cache
    else:
        cache = rotary_emb._match_cos_sin_cache_dtype(query)
    cos, sin = cache.index_select(0, positions.flatten()).chunk(2, dim=-1)
    assert cos.shape[-1] == 32, f"rope half {cos.shape[-1]} != 32"
    c = torch.cat([cos, cos, cos, cos], dim=-1).float()
    s_ = torch.cat([-sin, sin, -sin, sin], dim=-1).float()
    return torch.stack([c, s_], dim=1)


def rope_half_split_leading(
    rotary_emb, positions: torch.Tensor, x: torch.Tensor, rope_dim: int
) -> torch.Tensor:
    """NeoX rope on the leading `rope_dim` channels of `x` `[T, ..., D]`, the
    other `D - rope_dim` channels passed through, as ONE full-width
    elementwise expression: `x * C + rot(x) * S` with
    `C = [cos, cos, 1...]`, `S = [-sin, sin, 0...]` and
    `rot(x) = [x[h:2h], x[:h], x[2h:]]` (h = rope_dim / 2).

    Same products and the same add per channel as `rope_half_split`
    (`x1 * cos - x2 * sin == x1 * cos + x2 * (-sin)`, pass-through is
    `x * 1 + y * 0`), but no split / cat of the head: XLA sees a single
    D-wide fusion instead of half-width rope pieces it has to lay out and
    copy back. Only for a plain `RotaryEmbedding` (cache in `x`'s dtype)."""
    t, d, h = x.shape[0], x.shape[-1], rope_dim // 2
    cos_sin = rotary_emb._match_cos_sin_cache_dtype(x).index_select(
        0, positions.flatten()
    )
    cos, sin = cos_sin.chunk(2, dim=-1)
    parts_c, parts_s = [cos, cos], [-sin, sin]
    if d > rope_dim:
        parts_c.append(cos.new_ones(t, d - rope_dim))
        parts_s.append(sin.new_zeros(t, d - rope_dim))
    bcast = (t,) + (1,) * (x.ndim - 2) + (d,)
    c = torch.cat(parts_c, dim=-1).view(bcast)
    s_ = torch.cat(parts_s, dim=-1).view(bcast)
    rot = torch.cat([x[..., h:rope_dim], x[..., :h], x[..., rope_dim:]], dim=-1)
    return x * c + rot * s_


def rope_half_split_leading_supported(rotary_emb) -> bool:
    return not isinstance(rotary_emb, DeepseekScalingRotaryEmbedding) and isinstance(
        rotary_emb, RotaryEmbedding
    )


def rope_half_split_supported(rotary_emb, rope_dim: int) -> bool:
    if rotary_emb is None or getattr(rotary_emb, "is_neox_style", True):
        return False
    if rotary_emb.rotary_dim != rope_dim or rotary_emb.head_size != rope_dim:
        return False
    return isinstance(rotary_emb, DeepseekScalingRotaryEmbedding) or (
        isinstance(rotary_emb, RotaryEmbedding)
        and type(rotary_emb).forward_native is RotaryEmbedding.forward_native
    )


class TPUDummyMLAPrefillBackend:
    def __init__(self, *args, **kwargs):
        pass

    def forward(self, *args, **kwargs):
        pass


class VllmTPUMLAAttention(MLAAttention):
    """TPU-optimized out-of-tree wrapper for Multi-Head Latent Attention."""

    def __init__(
        self,
        num_heads: int,
        scale: float,
        qk_nope_head_dim: int,
        qk_rope_head_dim: int,
        v_head_dim: int,
        q_lora_rank: int | None,
        kv_lora_rank: int,
        kv_b_proj: ColumnParallelLinear,
        cache_config: CacheConfig | None = None,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
        attn_backend: Any | None = None,
        dcp_q_replicate: bool = False,
        use_sparse: bool = False,
        indexer: object | None = None,
        topk_indices_buffer: torch.Tensor | None = None,
        **extra_impl_args,
    ):
        torch.nn.Module.__init__(self)

        original_mla_get_backend = getattr(
            mla_attention, "get_mla_prefill_backend", None
        )
        original_selector_get_backend = getattr(
            selector, "get_mla_prefill_backend", None
        )

        if original_mla_get_backend is not None:
            mla_attention.get_mla_prefill_backend = (
                lambda config: TPUDummyMLAPrefillBackend
            )
        if original_selector_get_backend is not None:
            selector.get_mla_prefill_backend = lambda config: TPUDummyMLAPrefillBackend

        try:
            # Keyword-only: vLLM inserts new positional params into
            # MLAAttention.__init__ (e.g. dcp_q_replicate in v0.26.1rc0),
            # which silently shifts positional args into the wrong slots.
            super().__init__(
                num_heads=num_heads,
                scale=scale,
                qk_nope_head_dim=qk_nope_head_dim,
                qk_rope_head_dim=qk_rope_head_dim,
                v_head_dim=v_head_dim,
                q_lora_rank=q_lora_rank,
                kv_lora_rank=kv_lora_rank,
                kv_b_proj=kv_b_proj,
                cache_config=cache_config,
                quant_config=quant_config,
                prefix=prefix,
                attn_backend=attn_backend,
                use_sparse=use_sparse,
                indexer=indexer,
                **extra_impl_args,
            )
        finally:
            if original_mla_get_backend is not None:
                mla_attention.get_mla_prefill_backend = original_mla_get_backend
            if original_selector_get_backend is not None:
                selector.get_mla_prefill_backend = original_selector_get_backend

        # Set after super(), not through it: upstream's
        # process_weights_after_loading gathers W_UK_T on the flag too, and
        # this class does that itself once the weight is on device.
        self.dcp_q_replicate = dcp_q_replicate
        # The shared top-k table. A layer that reuses an earlier layer's
        # indices has no indexer, so this is where its top-k width is stated.
        self.topk_indices_buffer = topk_indices_buffer

        # For compatibility reasons.
        self.prefix = prefix
        self.kv_sharing_target_layer_name = None
        self.attn_type = AttentionType.DECODER
        self.sliding_window = None

        self.kv_cache_quantized_dtype = None
        if self.kv_cache_dtype != "auto":
            self.kv_cache_quantized_dtype = TPU_STR_DTYPE_TO_TORCH_DTYPE.get(
                self.kv_cache_dtype.lower().strip()
            )

    def process_weights_after_loading(self, act_dtype: torch.dtype):
        # Upstream `MLAAttention.process_weights_after_loading` reads this
        # weight raw -- `get_and_maybe_dequant_weights(kv_b_proj).T` -- and
        # asserts the [n_out, n_in] shape. The TPU linear method has already
        # flipped it to (k, n), so present the layout upstream expects for the
        # duration of that call. `kv_b_proj`'s parameters are cleared a few
        # lines below once `W_UK_T`/`W_UV` are extracted, and it never runs a
        # forward pass, so this view is the only consumer either way.
        flipped = getattr(self.kv_b_proj, WEIGHT_FLIPPED_ATTR, False)
        kv_b_weight = None
        if flipped:
            kv_b_weight = cast(torch.Tensor, self.kv_b_proj.weight)
            self.kv_b_proj.weight = Parameter(
                kv_b_weight.transpose(0, 1).contiguous(), requires_grad=False
            )
        try:
            super().process_weights_after_loading(act_dtype)
        finally:
            if flipped:
                assert kv_b_weight is not None
                self.kv_b_proj.weight = Parameter(kv_b_weight, requires_grad=False)

        self._tq_weights_rotated = False
        if (
            self.use_sparse
            or self.indexer is not None
            or self.topk_indices_buffer is not None
        ) and PallasMLAttentionBackendImpl._is_turboquant(self):
            # Fold the symmetric orthonormal Hadamard H into W_UK_T and W_UV once
            # on load: (q_nope @ W_UK_T) @ H == q_nope @ (W_UK_T @ H) and
            # (out @ H) @ W_UV == out @ (H @ W_UV). Eliminates both per-step
            # [T, H, 512] @ [512, 512] query/output rotations at runtime.
            from vllm_torchtpu.layers.adapter.turboquant_attention import (
                get_mla_latent_tables,
            )

            h = torch.from_numpy(get_mla_latent_tables().hadamard).to(
                device=self.W_UK_T.device, dtype=torch.float32
            )
            self.W_UK_T = Parameter(
                torch.matmul(self.W_UK_T.to(torch.float32), h).to(self.W_UK_T.dtype),
                requires_grad=False,
            )
            self.W_UV = Parameter(
                torch.matmul(h, self.W_UV.to(torch.float32)).to(self.W_UV.dtype),
                requires_grad=False,
            )
            self._tq_weights_rotated = True

        device = torch.device("tpu")

        if should_quantize_on_load(self.prefix):
            W_UK_T, w_uk_scale = quantize_tensor(
                self.W_UK_T.to(torch.float32), torch.float8_e4m3fn, axis=1
            )
            W_UV, w_uv_scale = quantize_tensor(
                self.W_UV.to(torch.float32), torch.float8_e4m3fn, axis=1
            )
            self.W_UK_T = Parameter(W_UK_T, requires_grad=False)
            self.W_UV = Parameter(W_UV, requires_grad=False)
            self.W_UK_T_scale = Parameter(
                fresh_buffer(w_uk_scale.to(act_dtype)).to(device), requires_grad=False
            )
            self.W_UV_scale = Parameter(
                fresh_buffer(w_uv_scale.to(act_dtype)).to(device), requires_grad=False
            )

        # move W_UK_T and W_UV into fresh contiguous buffers
        self.W_UK_T = Parameter(fresh_buffer(self.W_UK_T), requires_grad=False)
        self.W_UV = Parameter(fresh_buffer(self.W_UV), requires_grad=False)

        # Keep W_UK_T/W_UV in the activation dtype unless quantized on load via
        # QUANTIZE_ON_LOAD_PREFIXES. There is no quantized bmm for these two, so
        # forward_mla upcasts them back to the activation dtype before torch.bmm
        # anyway; quantizing them on load is strictly a memory-saving technique
        # `kv_cache_quantized_dtype` still governs the KV cache itself.
        self.W_UK_T = Parameter(self.W_UK_T.to(device), requires_grad=False)
        self.W_UV = Parameter(self.W_UV.to(device), requires_grad=False)

        # Query replication attends with the whole DCP group's heads, so the
        # absorbed W_UK_T has to span them too. Gathered once here rather than
        # gathering q every step -- that trade is the point of qrep.
        self.W_UK_T_dcp_qrep = None
        self.W_UK_T_dcp_qrep_scale = None
        self.W_UV_dcp_qrep = None
        self.W_UV_dcp_qrep_scale = None
        self.W_O_dcp_qrep = None
        self.W_O_dcp_qrep_scale = None
        if self.dcp_q_replicate:
            dcp_group = get_dcp_group()
            if dcp_group is None or int(dcp_group.world_size) <= 1:
                raise RuntimeError(
                    "dcp_q_replicate is set but no DCP group is initialized, "
                    "so W_UK_T cannot be gathered across the group."
                )
            self.W_UK_T_dcp_qrep = fresh_buffer(
                dcp_group.all_gather(self.W_UK_T.contiguous(), dim=0)
            )
            if hasattr(self, "W_UK_T_scale"):
                self.W_UK_T_dcp_qrep_scale = fresh_buffer(
                    dcp_group.all_gather(self.W_UK_T_scale.contiguous(), dim=0)
                )
            # The group's o_proj rows, so a large step can skip the
            # reduce-scatter (TPU_DCP_MLA_OPROJ_ALL_REDUCE), as the FP8 loader
            # gathered them from the checkpoint (DCP_ROWS_ATTR); o_proj itself
            # is untouched. Without them (o_proj not FP8 from an FP8
            # checkpoint) every step keeps the reduce-scatter.
            o = getattr(self, "o_proj", None)
            if o is not None and getattr(o, "weight_dcp", None) is None:
                logger.warning_once(
                    "TPU_DCP_MLA_OPROJ_ALL_REDUCE needs an FP8 o_proj from an "
                    "FP8 checkpoint; keeping the reduce-scatter."
                )
            elif o is not None:
                self.W_O_dcp_qrep = o.weight_dcp
                self.W_O_dcp_qrep_scale = o.weight_scale_dcp
                del o.weight_dcp, o.weight_scale_dcp
                get_prequantized_matmul_op()  # built outside Dynamo
            # The group's W_UV too, so W_UV can run before the merge.
            if envs.TPU_DCP_MLA_UV_BEFORE_MERGE:
                self.W_UV_dcp_qrep = fresh_buffer(
                    dcp_group.all_gather(self.W_UV.contiguous(), dim=0)
                )
                if hasattr(self, "W_UV_scale"):
                    self.W_UV_dcp_qrep_scale = fresh_buffer(
                        dcp_group.all_gather(self.W_UV_scale.contiguous(), dim=0)
                    )

        # Safely detach and clear kv_b_proj parameter buffers without breaking
        # PyTorch attribute integrity
        kv_b_proj_params = dict(self.kv_b_proj.named_parameters())
        for key in kv_b_proj_params:
            if key in self.kv_b_proj._parameters:
                self.kv_b_proj._parameters[key] = None
            elif hasattr(self.kv_b_proj, key):
                delattr(self.kv_b_proj, key)

        if self.W_UK_T.device.type == "tpu":
            tensors = [self.W_UK_T, self.W_UV]
            if hasattr(self, "W_UK_T_scale"):
                tensors.extend([self.W_UK_T_scale, self.W_UV_scale])
            tensors.extend(
                t
                for t in (
                    self.W_UK_T_dcp_qrep,
                    self.W_UK_T_dcp_qrep_scale,
                    self.W_UV_dcp_qrep,
                    self.W_UV_dcp_qrep_scale,
                    self.W_O_dcp_qrep,
                    self.W_O_dcp_qrep_scale,
                )
                if t is not None
            )
            synchronize_tensors(tensors)

        impl = cast(PallasMLAttentionBackendImpl, self.impl)
        q_scale, k_scale, v_scale = impl._get_kv_scales(self)
        self.mla_op = impl._build_mla_op(
            self, q_scale=q_scale, k_scale=k_scale, v_scale=v_scale
        )
        self.sparse_mla_op = impl._build_sparse_mla_op(self)

        dcp_size = getattr(impl, "dcp_size", 1)
        self.sparse_mla_dcp_op = None
        self.sparse_mla_dcp_rope_op = None
        self.sparse_mla_dcp_send_op = None
        self.sparse_mla_dcp_fused_op = None
        if dcp_size > 1:
            self.sparse_mla_dcp_op = impl._build_sparse_mla_dcp_op(
                self, dcp_size, impl.dcp_interleave_size
            )
            # TPU_MLA_DECODE_PROLOGUE: the variant that takes the raw q head
            # and ropes q_pe in the attention kernel (query replication only).
            if envs.TPU_MLA_DECODE_PROLOGUE and self.dcp_q_replicate:
                self.sparse_mla_dcp_rope_op = impl._build_sparse_mla_dcp_op(
                    self, dcp_size, impl.dcp_interleave_size, q_rope=True
                )
                # TPU_DCP_MLA_SEND_LAYOUT: the prologue op's decode variant
                # that writes the packed real-rows merge's send buffer.
                if envs.TPU_DCP_MLA_SEND_LAYOUT:
                    self.sparse_mla_dcp_send_op = impl._build_sparse_mla_dcp_op(
                        self,
                        dcp_size,
                        impl.dcp_interleave_size,
                        q_rope=True,
                        send_layout=True,
                    )
                    # TPU_MLA_FUSED_SMALL_A2A: its variant that also runs the
                    # small all-to-all (buckets fused_small_a2a_applies takes).
                    if envs.TPU_MLA_FUSED_SMALL_A2A and envs.TPU_DCP_RANK_OPERAND:
                        self.sparse_mla_dcp_fused_op = impl._build_sparse_mla_dcp_op(
                            self,
                            dcp_size,
                            impl.dcp_interleave_size,
                            q_rope=True,
                            send_layout=True,
                            fused_exchange=True,
                        )

        # Post-load work the owning wrapper registered: it holds the q / kv_a
        # projections, but is not itself visited by the loader's attention
        # pass, which runs after every linear has been quantized and flipped.
        for hook in getattr(self, "post_load_hooks", ()):
            hook()

    def forward(
        self,
        q: tuple[torch.Tensor, torch.Tensor],
        kv_c_normed: torch.Tensor,
        k_pe: torch.Tensor,
        output: torch.Tensor | None = None,
        **kwargs,
    ) -> torch.Tensor | list[tuple[torch.Tensor, torch.Tensor]]:
        attn_metadata, _, kv_cache, _ = get_attention_context(self.layer_name)

        return cast(PallasMLAttentionBackendImpl, self.impl).forward(
            layer=self,
            q=q,
            kv_c_normed=kv_c_normed,
            k_pe=k_pe,
            kv_cache=kv_cache,
            attn_metadata=attn_metadata,
            output=output,
            topk_indices=kwargs.get("topk_indices"),
            q_dcp_replicated=kwargs.get("q_dcp_replicated"),
            ql_nope_absorbed=kwargs.get("ql_nope_absorbed"),
            skip_uv=kwargs.get("skip_uv", False),
        )


# Backward compatibility alias right in case legacy external imports reference old name
VllmMLAAttention = VllmTPUMLAAttention


@MultiHeadLatentAttentionWrapper.register_oot
class VllmTPUMultiHeadLatentAttentionWrapper(MultiHeadLatentAttentionWrapper):
    # Set at load, only when their switch arms them, and read with getattr:
    # rmsnorm.arm_norm_qkva (TPU_FUSED_NORM_QKVA) and
    # prefill_token_split (TPU_PREFILL_LATENT_GATHER_FP8).
    _nq_slot: PrequantSlot | None
    _nq_qb_slot: PrequantSlot | None
    _qb_pairs_op_pq: Any = None
    _qb_pairs_op_bf16: Any = None
    fp8_q_latent_projections: int

    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        scale: float,
        qk_nope_head_dim: int,
        qk_rope_head_dim: int,
        v_head_dim: int,
        q_lora_rank: int | None,
        kv_lora_rank: int,
        mla_modules: MLAModules,
        cache_config: CacheConfig | None = None,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
        skip_topk: bool = False,
        non_causal_multi_token_decode: bool = False,
        allow_short_prefill_indexer_scoring_skip: bool = False,
        gate_is_fused: bool = False,
    ) -> None:
        torch.nn.Module.__init__(self)

        self.hidden_size = hidden_size
        self.qk_nope_head_dim = qk_nope_head_dim
        self.qk_rope_head_dim = qk_rope_head_dim
        self.qk_head_dim = qk_nope_head_dim + qk_rope_head_dim
        self.v_head_dim = v_head_dim
        self.q_lora_rank = q_lora_rank
        self.kv_lora_rank = kv_lora_rank
        self.num_heads = num_heads
        self.fused_qkv_a_proj = mla_modules.fused_qkv_a_proj
        self.kv_a_proj_with_mqa = mla_modules.kv_a_proj_with_mqa
        self.q_a_layernorm = mla_modules.q_a_layernorm
        self.q_b_proj = mla_modules.q_b_proj
        self.q_proj = mla_modules.q_proj
        self.kv_a_layernorm = mla_modules.kv_a_layernorm
        self.kv_b_proj = mla_modules.kv_b_proj
        self.rotary_emb = mla_modules.rotary_emb
        self.o_proj = mla_modules.o_proj
        self.g_proj = mla_modules.g_proj
        self.gate_is_fused = gate_is_fused
        if self.gate_is_fused:
            assert self.q_lora_rank is not None, "Fused MLA gating requires q_lora_rank"
            assert self.fused_qkv_a_proj is not None, (
                "Fused MLA gating requires fused_qkv_a_proj"
            )
            assert self.g_proj is None, "Fused MLA gating cannot also use g_proj"
        self.kimi_preprocess = None
        self.register_buffer("kimi_gate_weight", None, persistent=False)
        # `Indexer` has no `register_oot` hook and is fully built by
        # `DeepseekV2MLAAttention` before this wrapper runs, so retype it in
        # place. The mutation is visible through every reference to the object,
        # including `DeepseekV2MLAAttention.indexer`.
        indexer = mla_modules.indexer
        if indexer is not None:
            indexer = VllmTPUIndexer.rebind(cast(Indexer, indexer))
        self.indexer = indexer
        self.indexer_rope_emb = mla_modules.indexer_rotary_emb
        self.is_sparse = mla_modules.is_sparse
        self.skip_topk = skip_topk
        self.topk_indices_buffer = mla_modules.topk_indices_buffer

        if self.indexer is not None and not self.skip_topk:
            assert hasattr(self.indexer, "topk_tokens")
            self.topk_tokens = self.indexer.topk_tokens
        self._pack_latent = (
            _pack_latent_op(q_lora_rank, kv_lora_rank, qk_rope_head_dim)
            if envs.TPU_MLA_PACK_LATENT and self.is_sparse and q_lora_rank is not None
            else None
        )
        # The same words from TPU_PREFILL_NORM_QKVA's separate kv columns.
        self._pack_latent_tail = (
            None
            if self._pack_latent is None
            else _pack_latent_op(0, kv_lora_rank, qk_rope_head_dim)
        )
        # Layers that run their own indexer: its wq_b reads q_c.
        self._qa_norm_quant = (
            _qa_norm_quant_op(self.q_a_layernorm.variance_epsilon)
            if envs.TPU_PREFILL_QA_NORM_QUANT
            and self.q_a_layernorm is not None
            and self.indexer is not None
            and not self.skip_topk
            else None
        )
        if self._qa_norm_quant is not None:
            get_prequantized_matmul_op()
        # Layers without their own indexer: q_c only feeds q_b_proj.
        self._qa_norm_qb_rope = (
            _qa_norm_qb_absorb_rope_op(self.q_a_layernorm.variance_epsilon)
            if envs.TPU_PREFILL_QA_NORM_QB_ROPE
            and self.q_a_layernorm is not None
            and self._qa_norm_quant is None
            else None
        )

        # DCP query replication: `q_proj` is sharded across DCP *groups*, so it
        # returns the group's whole head set and decode needs no q all-gather.
        q_proj_layer = self._q_proj_layer()
        self.dcp_q_replicate = bool(getattr(q_proj_layer, "qrep_active", False))
        self.dcp_group_size = (
            int(getattr(q_proj_layer, "group_size", 1)) if self.dcp_q_replicate else 1
        )

        self.mla_attn = VllmTPUMLAAttention(
            num_heads=self.num_heads,
            scale=scale,
            qk_nope_head_dim=self.qk_nope_head_dim,
            qk_rope_head_dim=self.qk_rope_head_dim,
            v_head_dim=self.v_head_dim,
            q_lora_rank=self.q_lora_rank,
            kv_lora_rank=self.kv_lora_rank,
            cache_config=cache_config,
            quant_config=quant_config,
            prefix=f"{prefix}.attn",
            kv_b_proj=cast(ColumnParallelLinear, self.kv_b_proj),
            dcp_q_replicate=self.dcp_q_replicate and self.is_sparse,
            use_sparse=self.is_sparse,
            indexer=self.indexer,
            topk_indices_buffer=self.topk_indices_buffer,
            non_causal_multi_token_decode=non_causal_multi_token_decode,
        )
        if (
            envs.TPU_DCP_MLA_OPROJ_ALL_REDUCE
            and envs.TPU_DCP_MLA_UV_BEFORE_MERGE
            and self.mla_attn.dcp_q_replicate
            and self.g_proj is None
            and not self.gate_is_fused
        ):
            # The FP8 loader also gathers o_proj over the DCP group; the
            # attention picks it up in process_weights_after_loading. Only
            # where W_UV is replicated too: the path takes the W_UV-projected
            # partial. Not with an output gate, which spans only this rank's
            # heads.
            setattr(self.o_proj, DCP_ROWS_ATTR, True)
            self.mla_attn.o_proj = self.o_proj

        self.prefix = prefix

        # TPU_MLA_DECODE_PROLOGUE: rope q_pe inside the DCP sparse attention
        # kernel from the raw q head (see `mla_q_rope_table`). Only the qrep
        # sparse DCP path consumes q that way; it also needs the NeoX
        # half-split q layout (checked per call: set by a post-load hook).
        self.decode_prologue = bool(
            envs.TPU_MLA_DECODE_PROLOGUE
            and self.is_sparse
            and self.dcp_q_replicate
            and self.rotary_emb is not None
        )
        if self.decode_prologue:
            if not envs.TPU_MLA_SPARSE_SPLIT_Q:
                raise NotImplementedError(
                    "TPU_MLA_DECODE_PROLOGUE needs TPU_MLA_SPARSE_SPLIT_Q"
                )
            if (self.qk_nope_head_dim, self.qk_rope_head_dim) != (192, 64):
                raise NotImplementedError(
                    "TPU_MLA_DECODE_PROLOGUE assumes a 192 + 64 q head, got "
                    f"{self.qk_nope_head_dim} + {self.qk_rope_head_dim}"
                )

        indexer_dcp_size = getattr(
            self.indexer,
            "dcp_size",
            getattr(getattr(self.indexer, "indexer_op", None), "dcp_size", 1),
        )
        self.qb_absorb_overlap = bool(
            envs.TPU_INDEXER_OVERLAP_QB_ABSORB
            and not envs.TPU_MLA_ABSORB_Q_FROM_HEAD
            and not envs.TPU_MLA_ABSORB_FULL_Q
            and self.is_sparse
            and self.indexer is not None
            and indexer_dcp_size > 1
            and not self.skip_topk
            and self.q_lora_rank is not None
        )
        # TPU_INDEXER_QB_OVERLAP: hand q_b to the indexer, which runs it under
        # its SparseCore top-k (`VllmTPUSparseAttnIndexer.forward_oot`). Kept
        # False when `qb_absorb_overlap` is active so `rmsnorm.arm_norm_qkva`
        # still emits prequantized `q_c_fp8` on decode buckets.
        self.qb_overlap = bool(
            envs.TPU_INDEXER_QB_OVERLAP
            and not self.qb_absorb_overlap
            and self.is_sparse
            and self.indexer is not None
            and not self.skip_topk
            and self.q_lora_rank is not None
        )

        # TPU_MLA_ROPE_NEOX_PERMUTE: set once the q / k_pe projection columns
        # are in half-split order, which is what switches `forward` to NeoX
        # rope -- the two can never disagree.
        self._rope_neox_permuted = False
        self._qb_pairs_op_pq: Any = None
        self._qb_pairs_op_bf16: Any = None
        # Both permutes are on by default; a rope they cannot reorder keeps
        # the interleaved layout unless the env was set explicitly.
        if envs.TPU_MLA_ROPE_NEOX_PERMUTE:
            if rope_half_split_supported(self.rotary_emb, self.qk_rope_head_dim):
                hooks = self.mla_attn.__dict__.setdefault("post_load_hooks", [])
                hooks.append(self.permute_rope_to_half_split)
            elif envs.is_set("TPU_MLA_ROPE_NEOX_PERMUTE"):
                raise NotImplementedError(
                    "TPU_MLA_ROPE_NEOX_PERMUTE needs a GPT-J-style "
                    f"RotaryEmbedding over the whole {self.qk_rope_head_dim}-dim "
                    f"rope head; got {type(self.rotary_emb).__name__}"
                )
        if envs.TPU_INDEXER_ROPE_NEOX_PERMUTE and self.indexer is not None:
            if rope_half_split_supported(self.indexer_rope_emb, self.indexer.rope_dim):
                hooks = self.mla_attn.__dict__.setdefault("post_load_hooks", [])
                hooks.append(self.indexer.permute_rope_to_half_split)
            elif envs.is_set("TPU_INDEXER_ROPE_NEOX_PERMUTE"):
                neox = getattr(self.indexer_rope_emb, "is_neox_style", None)
                raise NotImplementedError(
                    "TPU_INDEXER_ROPE_NEOX_PERMUTE needs a GPT-J-style "
                    f"RotaryEmbedding over the whole {self.indexer.rope_dim}-dim "
                    "indexer rope head (indexer_rope_interleave); got "
                    f"{type(self.indexer_rope_emb).__name__} is_neox_style={neox}"
                )

    def permute_rope_to_half_split(self) -> None:
        """Put the q and k_pe rope columns in half-split order (see
        `mla_rope_half_split_perm`). Runs on the processed runtime weights."""
        if self._rope_neox_permuted:
            return
        if self.kimi_preprocess is not None:
            raise NotImplementedError(
                "TPU_MLA_ROPE_NEOX_PERMUTE: the Kimi fused preprocess reads "
                "fused_qkv_a_proj raw"
            )
        rope = self.qk_rope_head_dim
        q_layer = self._q_proj_layer()
        q_heads = self.num_heads * self.dcp_group_size
        q_index = mla_rope_output_index(
            q_heads * self.qk_head_dim,
            rope,
            period=self.qk_head_dim,
            offset=self.qk_nope_head_dim,
            count=q_heads,
        )
        if self.q_lora_rank is not None:
            kv_layer, kv_offset = (
                self.fused_qkv_a_proj,
                self.q_lora_rank + self.kv_lora_rank,
            )
        else:
            kv_layer, kv_offset = self.kv_a_proj_with_mqa, self.kv_lora_rank
        # q_lora_rank picks which projections exist; the chosen ones are set.
        assert q_layer is not None and kv_layer is not None
        weight = cast(torch.Tensor, kv_layer.weight)
        kv_n_out = weight.shape[
            1 if getattr(kv_layer, WEIGHT_FLIPPED_ATTR, False) else 0
        ]
        kv_index = mla_rope_output_index(kv_n_out, rope, 0, kv_offset, 1)
        permute_linear_output_channels(q_layer, q_index)
        permute_linear_output_channels(kv_layer, kv_index)
        self._rope_neox_permuted = True

    def pack_latent_tail_cols(self) -> int:
        """The trailing qkv_a columns TPU_PREFILL_NORM_QKVA emits as their
        own array for `_pack_latent_words` (0: none). Where XLA fusions read
        the q columns, XLA may tile the output for them and relayout all of it
        for pack_latent; the kv columns on their own take pack_latent's tiling.
        Where a Pallas kernel reads q (`_qa_norm_quant`), both want one."""
        if (
            self._pack_latent is None
            or self.gate_is_fused
            or self._qa_norm_quant is not None
        ):
            return 0
        return self.kv_lora_rank + self.qk_rope_head_dim

    def _qkv_a_proj(
        self, hidden_states: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """`(fused_qkv_a_proj(hidden_states), None)`, or under
        TPU_PREFILL_NORM_QKVA the output the input norm already computed, left
        in the projection's PREQUANT slot (rmsnorm.arm_prequant), and its kv
        columns (`pack_latent_tail_cols`)."""
        proj = self.fused_qkv_a_proj
        assert proj is not None
        slot = getattr(proj, PREQUANT_ATTR, None)
        fused = None if slot is None else slot.value
        if isinstance(fused, NormQkvaOutput):
            slot.value = None
            # The other buckets' matmul reads these; lift them here too.
            qkv = _retain_buffers(fused.qkv, proj.weight, proj.weight_scale)
            return qkv, fused.kv
        return proj(hidden_states)[0], None

    def _pack_latent_words(
        self,
        qkv_lora: torch.Tensor | None,
        positions: torch.Tensor,
        llama_4_scaling: torch.Tensor | None,
        kv_tail: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        """TPU_MLA_PACK_LATENT: the step's (nope, rope) SparseCore cache words
        from the q/kv_a projection output (or its kv columns `kv_tail`), in one
        kernel, or None where it does not apply. The rms statistic stays XLA's
        (`rms_norm`'s own ops)."""
        op = getattr(self, "_pack_latent", None)
        takes_words = getattr(self.mla_attn.impl, "takes_packed_latent", None)
        if (
            op is None
            or takes_words is None
            or qkv_lora is None
            # The MTP drafter is traced once for every bucket: a token-count
            # gate would pin its graph to the first size.
            or vllm_compilation_backends.model_tag != "backbone"
            or getattr(self.kv_a_layernorm, "_pallas_ok", False)
            or llama_4_scaling is not None
            or self.gate_is_fused
            or not getattr(self, "_rope_neox_permuted", False)
            or not rope_half_split_leading_supported(self.rotary_emb)
            or self.rotary_emb.rotary_dim != self.qk_rope_head_dim
            or qkv_lora.device.type != "tpu"
            or qkv_lora.dtype != torch.bfloat16
            or qkv_lora.dim() != 2
            or self.kv_a_layernorm.weight.dtype != torch.bfloat16
            or getattr(self.kv_a_layernorm, "variance_size_override", None) is not None
            or not pack_latent.supports(
                qkv_lora.shape[0],
                qkv_lora.shape[1],
                self.q_lora_rank,
                self.kv_lora_rank,
                self.qk_rope_head_dim,
            )
            or not takes_words(self.mla_attn)
        ):
            return None
        assert self.q_lora_rank is not None
        if kv_tail is None:
            src, kv_offset = qkv_lora, self.q_lora_rank
        else:
            op, src, kv_offset = self._pack_latent_tail, kv_tail, 0
        kv_c = src[:, kv_offset : kv_offset + self.kv_lora_rank]
        x = kv_c.to(torch.float32)
        variance = x.pow(2).mean(dim=-1, keepdim=True)
        inv_rms = torch.rsqrt(variance + self.kv_a_layernorm.variance_epsilon)
        cos_sin = self.rotary_emb._match_cos_sin_cache_dtype(qkv_lora).index_select(
            0, positions.flatten()
        )
        return op(src, inv_rms, self.kv_a_layernorm.weight, cos_sin)

    def _qa_norm_quant_q(
        self, qkv_lora: torch.Tensor, index_kw: dict[str, Any]
    ) -> torch.Tensor | None:
        """TPU_PREFILL_QA_NORM_QUANT: q_c from the q/kv_a projection output,
        normed and fp8-quantized in one kernel; the indexer's wq_b then takes
        the quantized rows (`index_kw["q_index_fp8"]`) instead of quantizing q_c
        again. None where it does not apply."""
        op = getattr(self, "_qa_norm_quant", None)
        wq_b = getattr(self.indexer, "wq_b", None)
        norm = self.q_a_layernorm
        if (
            op is None
            or wq_b is None
            or "q_index" in index_kw
            or "q_index_fp8" in index_kw
            # One graph for every bucket: see `_pack_latent_words`.
            or vllm_compilation_backends.model_tag != "backbone"
            or qkv_lora.device.type != "tpu"
            or qkv_lora.dtype != torch.bfloat16
            or qkv_lora.dim() != 2
            or qkv_lora.shape[0] <= envs.bucket_gate_edge(QA_NORM_QUANT_MIN_TOKENS)
            or norm is None
            or norm.weight.dtype != torch.bfloat16
            or getattr(norm, "variance_size_override", None) is not None
            or not fused_add_rmsnorm.supports_norm_quant(
                qkv_lora.shape[0], qkv_lora.shape[1], norm.weight.shape[0]
            )
            or not is_xla_fp8_projection(wq_b)
            or getattr(wq_b, FP8_PALLAS_N_ATTR, None) is not None
            or getattr(wq_b, PREQUANT_ATTR, None) is not None
        ):
            return None
        q_c, q_fp8, q_scale = op(qkv_lora, norm.weight)
        # The indexer runs the matmul (inside its q prep where it can).
        index_kw["q_index_fp8"] = (
            q_fp8,
            q_scale,
            cast(torch.Tensor, wq_b.weight),
            wq_b.weight_scale,
        )
        return q_c

    def _qa_norm_qb_rope_op(self, qkv_lora: torch.Tensor | None) -> Any:
        """TPU_PREFILL_QA_NORM_QB_ROPE: the op that runs q_a_layernorm, its fp8
        quant and the fused q_b + absorb + q rope from the qkv_a output, or
        None where it does not apply (then q_c is normed on its own)."""
        op = getattr(self, "_qa_norm_qb_rope", None)
        norm = self.q_a_layernorm
        if (
            op is None
            or qkv_lora is None
            or norm is None
            # One graph for every bucket: see `_pack_latent_words`.
            or vllm_compilation_backends.model_tag != "backbone"
            or qkv_lora.device.type != "tpu"
            or qkv_lora.dtype != torch.bfloat16
            or qkv_lora.dim() != 2
            or qkv_lora.shape[0] <= envs.bucket_gate_edge(QA_NORM_QUANT_MIN_TOKENS)
            or norm.weight.dtype != torch.bfloat16
            or getattr(norm, "variance_size_override", None) is not None
            or not fused_add_rmsnorm.supports_norm_quant(
                qkv_lora.shape[0], qkv_lora.shape[1], norm.weight.shape[0]
            )
        ):
            return None
        return op

    def _absorb_q_rope_w_uk(
        self, tokens: int, llama_4_scaling: torch.Tensor | None
    ) -> torch.Tensor | None:
        """TPU_MLA_ABSORB_Q_FROM_HEAD without query replication (no prologue):
        the unscaled W_UK `absorb_q_rope` absorbs q against, or None where it
        does not apply. The backbone's buckets from absorb_q.MIN_TOKENS, as
        absorb_full_q; a plain RotaryEmbedding, whose bf16 q rope the kernel
        reproduces bit for bit."""
        if not (
            envs.TPU_MLA_ABSORB_Q_FROM_HEAD
            and not self.dcp_q_replicate
            and self.is_sparse
            and getattr(self, "_rope_neox_permuted", False)
            and rope_half_split_leading_supported(self.rotary_emb)
            and llama_4_scaling is None
            and self.num_heads % 2 == 0
            and self.qk_rope_head_dim * 2 == HEAD_TAIL_LANES
            and self.qk_head_dim % HEAD_TAIL_LANES == 0
            and vllm_compilation_backends.model_tag == "backbone"
            and tokens > envs.bucket_gate_edge(ABSORB_Q_MIN_TOKENS)
        ):
            return None
        return _w_uk_t_for_absorb(self.mla_attn, False)

    def _fused_qb_absorb_rope_w_uk(
        self, q_c: torch.Tensor | None, llama_4_scaling: torch.Tensor | None
    ) -> torch.Tensor | None:
        """TPU_PREFILL_FUSED_QB_ABSORB without query replication: the W_UK of
        `_absorb_q_rope_w_uk` when q_b of `q_c` can run fused with the absorb
        and q rope (`_standalone_fused_qb_absorb_rope_jax`, an XLA fp8 q_b
        projection on a bf16 [T, q_lora_rank] input), else None."""
        if not (
            envs.TPU_PREFILL_FUSED_QB_ABSORB
            and q_c is not None
            and q_c.device.type == "tpu"
            and q_c.dtype == torch.bfloat16
            and q_c.dim() == 2
            and is_xla_fp8_projection(self.q_b_proj)
            and getattr(self.q_b_proj, PREQUANT_ATTR, None) is None
        ):
            return None
        return self._absorb_q_rope_w_uk(q_c.shape[0], llama_4_scaling)

    def _want_fused_qb_flat_q(self) -> bool:
        return (
            bool(getattr(self, "is_sparse", False))
            and bool(getattr(self, "dcp_q_replicate", False))
            and bool(envs.TPU_MLA_SPARSE_SPLIT_Q)
            and fused_qb_flat_q_enabled(self.mla_attn)
        )

    def _norm_and_gather_latents(
        self, qkv_lora, hidden_states, tokens, token_split, llama_4_scaling=None
    ):
        """TPU_PREFILL_LATENT_NORMS_LOCAL: the q and kv latent RMSNorms on this
        core's rows, before the all-gather (they work on each row alone), then
        one all-gather of the normed q latent, the normed kv latent, k_pe and
        the indexer keys. Returns q_c, kv_c_normed, k_pe, the indexer's
        keyword arguments, q, and ql_nope_absorbed (non-None only when
        TPU_PREFILL_FUSED_QB_ABSORB runs fused q_b_proj + absorb_q_head)."""
        q_c, kv_c, k_pe = qkv_lora.split(
            [self.q_lora_rank, self.kv_lora_rank, self.qk_rope_head_dim], dim=-1
        )
        assert self.q_a_layernorm is not None
        parts = [self.q_a_layernorm(q_c), self.kv_a_layernorm(kv_c), k_pe]
        count = getattr(self, "fp8_q_latent_projections", 0)
        want_quant = bool(getattr(token_split, "quantized_gather", False))
        want_fused = bool(getattr(token_split, "fused_qb_absorb", False))
        w_uk_t = (
            _w_uk_t_for_absorb(self.mla_attn, self.dcp_q_replicate)
            if (
                want_fused
                and count
                and (envs.TPU_MLA_ABSORB_Q_FROM_HEAD or envs.TPU_MLA_ABSORB_FULL_Q)
                and self.dcp_q_replicate
                and getattr(self, "decode_prologue", False)
                and getattr(self, "_rope_neox_permuted", False)
                and llama_4_scaling is None
                and self.qk_head_dim % 128 == 0
                and vllm_compilation_backends.model_tag == "backbone"
                and tokens > envs.bucket_gate_edge(ABSORB_Q_MIN_TOKENS)
            )
            else None
        )
        if count and (w_uk_t is not None or want_quant):
            projections = self._q_latent_projection_modules()
            flat_kw = (
                {"flat_out": True}
                if (
                    w_uk_t is not None
                    and getattr(token_split, "fused_qb_absorb_flat", False)
                    and self._want_fused_qb_flat_q()
                )
                else {}
            )
            if count == 1:
                if w_uk_t is not None:
                    ql_nope, q_pe, kv_c_normed, k_pe = (
                        token_split.gather_quantized_absorb_columns(
                            tokens, projections, w_uk_t, *parts, **flat_kw
                        )
                    )
                    return None, kv_c_normed, k_pe, {}, q_pe, ql_nope
                q, kv_c_normed, k_pe = token_split.gather_quantized_columns(
                    tokens, projections, *parts
                )
                return None, kv_c_normed, k_pe, {}, q, None
            assert self.indexer is not None
            parts.append(
                cast(VllmTPUIndexer, self.indexer).wk_weights_proj(hidden_states)[0]
            )
            if w_uk_t is not None:
                ql_nope, q_pe, q_index, kv_c_normed, k_pe, kw = (
                    token_split.gather_quantized_absorb_columns(
                        tokens, projections, w_uk_t, *parts, **flat_kw
                    )
                )
                return (
                    None,
                    kv_c_normed,
                    k_pe,
                    {"kw": kw, "q_index": q_index},
                    q_pe,
                    ql_nope,
                )
            q, q_index, kv_c_normed, k_pe, kw = token_split.gather_quantized_columns(
                tokens, projections, *parts
            )
            return None, kv_c_normed, k_pe, {"kw": kw, "q_index": q_index}, q, None
        if self._reads_indexer_keys():
            assert self.indexer is not None
            parts.append(
                cast(VllmTPUIndexer, self.indexer).wk_weights_proj(hidden_states)[0]
            )
        gathered = token_split.gather_columns(tokens, *parts)
        index_kw = {"kw": gathered[3]} if len(gathered) > 3 else {}
        return gathered[0], gathered[1], gathered[2], index_kw, None, None

    def _q_latent_projection_modules(self) -> tuple:
        """The projections that read the normed q latent: q_b_proj, and the
        indexer's wq_b in a layer with its own indexer."""
        if self._reads_indexer_keys():
            assert self.indexer is not None
            return (self.q_b_proj, self.indexer.wq_b)
        return (self.q_b_proj,)

    def q_latent_projections(self) -> int:
        """TPU_PREFILL_LATENT_GATHER_FP8: how many projections read the normed
        q latent when each quantizes it per row as ``xla_quantized_matmul``,
        else 0. Only the count is kept on the layer: the forward reads the
        weights through their own module paths, so both sides of the token
        split lift them under the same names."""
        if not self._reads_indexer_keys() and (
            getattr(self, "qb_overlap", False)
            and not (envs.TPU_QB_OVERLAP_HONORS_SKIP_TOPK and self.skip_topk)
        ):
            return 0
        projections = self._q_latent_projection_modules()
        if all(is_xla_fp8_projection(p) for p in projections):
            return len(projections)
        return 0

    def _uv_before_merge(self, num_tokens: int, q_dcp_replicated, topk_indices) -> bool:
        """Whether the backend applies W_UV before the DCP merge on this bucket,
        and so hands back the projected rows, not the latent TPU_FUSED_UV_OPROJ's
        kernel takes. Asked of the backend itself, as the backend asks it."""
        impl = cast(PallasMLAttentionBackendImpl, self.mla_attn.impl)
        return uv_before_merge_runs(
            self.mla_attn,
            num_tokens,
            uses_query_replication(impl, q_dcp_replicated, topk_indices),
        )

    def _reads_indexer_keys(self) -> bool:
        """Whether this layer runs its own indexer (and so its key projection)."""
        return self.is_sparse and self.indexer is not None and not self.skip_topk

    def _q_proj_layer(self):
        """The projection that produces `q`, whichever of the two is wired."""
        return self.q_b_proj if self.q_lora_rank is not None else self.q_proj

    def _qb_pairs_rank_args(self) -> tuple[torch.Tensor, ...]:
        rank = cast(torch.Tensor, getattr(self, "_qb_pairs_rank"))
        lane = getattr(self, "_qb_pairs_lane", None)
        return (rank,) if lane is None else (rank, cast(torch.Tensor, lane))

    def _qb_pairs_retained_buffers(self) -> tuple[torch.Tensor, ...]:
        sqb = getattr(self, "_qb_pairs_sqb", None)
        if sqb is None:
            return self._qb_pairs_rank_args()
        return (*self._qb_pairs_rank_args(), cast(torch.Tensor, sqb))

    def _project_standalone_prequant_q_b(
        self,
        q_c: torch.Tensor | None,
        q_c_fp8: tuple[torch.Tensor, torch.Tensor] | None,
        llama_4_scaling: torch.Tensor | None,
    ) -> tuple[torch.Tensor | None, torch.Tensor]:
        """Project ``q_c`` via decode fused q_b absorb (chip-pairs or single) or plain q_b_proj."""
        assert self.q_b_proj is not None
        decode_fused_min = envs.TPU_DECODE_FUSED_QB_ABSORB_MIN_TOKENS
        qb_pairs_pq = getattr(self, "_qb_pairs_op_pq", None)
        qb_pairs_bf16 = getattr(self, "_qb_pairs_op_bf16", None)
        base_ok = (
            decode_fused_min > 0
            and self.dcp_q_replicate
            and getattr(self, "decode_prologue", False)
            and getattr(self, "_rope_neox_permuted", False)
            and llama_4_scaling is None
            and self.qk_head_dim % 128 == 0
            and (
                vllm_compilation_backends.model_tag == "backbone"
                or qb_pairs_pq is not None
            )
        )
        if base_ok and q_c_fp8 is not None:
            w_uk_t_dec = (
                _w_uk_t_for_absorb(self.mla_attn, self.dcp_q_replicate)
                if (
                    q_c_fp8[0].device.type == "tpu"
                    and q_c_fp8[0].dim() == 2
                    and q_c_fp8[0].shape[0] > envs.bucket_gate_edge(decode_fused_min)
                )
                else None
            )
            operands_dec = (
                _qb_absorb_operands(self.q_b_proj, use_prequant=True)
                if w_uk_t_dec is not None
                else None
            )
            if (
                w_uk_t_dec is not None
                and operands_dec is not None
                and operands_dec[2] == "prequant"
            ):
                qb_w, qb_s, _ = operands_dec
                qb_xq, qb_xs = q_c_fp8
                if qb_pairs_pq is not None and qb_xq.shape[0] <= 128:
                    sqb_arg = cast(torch.Tensor, getattr(self, "_qb_pairs_sqb", qb_s))
                    ql_nope, q_pe = qb_pairs_pq(
                        qb_xq,
                        qb_xs,
                        qb_w,
                        sqb_arg,
                        w_uk_t_dec,
                        *self._qb_pairs_rank_args(),
                    )
                    if sqb_arg is not qb_s:
                        q_pe = _retain_buffers(q_pe, qb_s)
                    return ql_nope, q_pe
                ql_nope, q_pe = _STANDALONE_PREQUANT_FUSED_QB_ABSORB_OP(
                    qb_xq, qb_xs, qb_w, qb_s, w_uk_t_dec
                )
                if qb_pairs_pq is not None:
                    q_pe = _retain_buffers(q_pe, *self._qb_pairs_retained_buffers())
                return ql_nope, q_pe
        elif (
            base_ok
            and q_c is not None
            and q_c_fp8 is None
            and qb_pairs_bf16 is not None
            and q_c.device.type == "tpu"
            and q_c.dtype == torch.bfloat16
            and q_c.dim() == 2
            and q_c.shape[0] > envs.bucket_gate_edge(decode_fused_min)
            and q_c.shape[0] <= 128
        ):
            w_uk_t_dec = _w_uk_t_for_absorb(self.mla_attn, self.dcp_q_replicate)
            operands_dec = (
                _qb_absorb_operands(self.q_b_proj, use_prequant=True)
                if w_uk_t_dec is not None
                else None
            )
            if (
                w_uk_t_dec is not None
                and operands_dec is not None
                and operands_dec[2] == "prequant"
            ):
                qb_w, qb_s, _ = operands_dec
                sqb_arg = cast(torch.Tensor, getattr(self, "_qb_pairs_sqb", qb_s))
                ql_nope, q_pe = qb_pairs_bf16(
                    q_c, qb_w, sqb_arg, w_uk_t_dec, *self._qb_pairs_rank_args()
                )
                if sqb_arg is not qb_s:
                    q_pe = _retain_buffers(q_pe, qb_s)
                return ql_nope, q_pe
        assert q_c is not None
        qb_slot = getattr(self, "_nq_qb_slot", None)
        if q_c_fp8 is not None and qb_slot is not None:
            # q_b_proj's XLA matmul takes the norm's fp8 q_c.
            qb_slot.value = q_c_fp8
        q_out = self.q_b_proj(q_c)[0]
        if qb_pairs_pq is not None:
            q_out = _retain_buffers(q_out, *self._qb_pairs_retained_buffers())
        return None, q_out

    def process_weights_after_loading(self, act_dtype: torch.dtype):
        if hasattr(super(), "process_weights_after_loading"):
            # torch's stubs resolve this hasattr-guarded method as a Tensor.
            # pyrefly: ignore[not-callable]
            super().process_weights_after_loading(act_dtype)
        if self.rotary_emb is not None and hasattr(self.rotary_emb, "cos_sin_cache"):
            device = torch.device("tpu")
            self.rotary_emb.cos_sin_cache = self.rotary_emb.cos_sin_cache.to(device)

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        llama_4_scaling: torch.Tensor | None = None,
        prefill_group=None,
        token_split=None,
    ) -> torch.Tensor:
        """`token_split` (TPU_PREFILL_SEQ_PARALLEL): `hidden_states` holds this
        core's rows of the step. The q / kv latent and indexer key projections
        run on them and are all-gathered; the output is this core's rows of the
        o_proj sum (a reduce-scatter instead of the all-reduce)."""
        q_c = None
        q = None
        qkv_lora = None
        kv_tail = None
        kv_lora = None
        kv_c_normed = None
        k_pe = None
        packed_latent = False
        output_gate = None
        early_topk = None
        ql_nope_absorbed = None
        # q_pe came roped from absorb_q_rope (or its fused q_b form).
        q_roped = False
        used_standalone_prequant_qb = False
        index_kw: dict[str, Any] = {}
        # TPU_FUSED_NORM_QKVA: at decode buckets the input norm already ran
        # fused_qkv_a_proj and the latent norms (rmsnorm.arm_norm_qkva).
        prologue = None
        q_c_fp8 = None
        # The qkv_a output q_c was sliced from, where q_a_layernorm normed it.
        qa_norm_src = None
        nq_slot = getattr(self, "_nq_slot", None)
        if nq_slot is not None and nq_slot.value is not None:
            prologue = nq_slot.value
            nq_slot.value = None

        if self.kimi_preprocess is not None:
            assert self.fused_qkv_a_proj is not None
            assert self.q_a_layernorm is not None
            assert self.q_b_proj is not None
            q_c, kv_c_normed, k_pe, output_gate = self.kimi_preprocess(
                hidden_states,
                self.fused_qkv_a_proj.weight,
                self.kimi_gate_weight,
                self.q_a_layernorm.weight,
                self.kv_a_layernorm.weight,
                prefill_group is not None,
            )
            q = self.q_b_proj(q_c)[0]
        else:
            if self.q_lora_rank is not None:
                assert self.fused_qkv_a_proj is not None, (
                    "fused_qkv_a_proj is required when q_lora_rank is not None"
                )
                assert self.q_a_layernorm is not None, (
                    "q_a_layernorm is required when q_lora_rank is not None"
                )
                assert self.q_b_proj is not None, (
                    "q_b_proj is required when q_lora_rank is not None"
                )

                if prologue is not None:
                    if token_split is not None or self.gate_is_fused:
                        raise RuntimeError(
                            "TPU_FUSED_NORM_QKVA: a decode-bucket prologue met "
                            "a token split or a fused output gate"
                        )
                    q_c, kv_c_normed, k_pe = prologue[:3]
                    if len(prologue) > 3:
                        q_c_fp8 = (prologue[3], prologue[4])
                    # The other side of the rows branch reads these; lift them.
                    assert kv_c_normed is not None
                    kv_c_normed = _retain_buffers(
                        kv_c_normed,
                        cast(torch.Tensor, self.fused_qkv_a_proj.weight),
                        cast(torch.Tensor, self.fused_qkv_a_proj.weight_scale),
                        cast(torch.Tensor, self.q_a_layernorm.weight),
                        cast(torch.Tensor, self.kv_a_layernorm.weight),
                    )
                    qkv_lora = None
                else:
                    qkv_lora, kv_tail = self._qkv_a_proj(hidden_states)
                if (
                    token_split is not None
                    and envs.TPU_PREFILL_LATENT_NORMS_LOCAL
                    and not self.gate_is_fused
                ):
                    (
                        q_c,
                        kv_c_normed,
                        k_pe,
                        index_kw,
                        q,
                        ql_nope_absorbed,
                    ) = self._norm_and_gather_latents(
                        qkv_lora,
                        hidden_states,
                        positions.shape[0],
                        token_split,
                        llama_4_scaling=llama_4_scaling,
                    )
                    qkv_lora = None
                elif token_split is not None and self._reads_indexer_keys():
                    assert self.indexer is not None
                    kv_tail = None
                    qkv_lora, index_kw["kw"] = token_split.gather_columns(
                        positions.shape[0],
                        qkv_lora,
                        cast(VllmTPUIndexer, self.indexer).wk_weights_proj(
                            hidden_states
                        )[0],
                    )
                elif token_split is not None:
                    kv_tail = None
                    (qkv_lora,) = token_split.gather_columns(
                        positions.shape[0], qkv_lora
                    )
                if qkv_lora is not None:
                    if self.gate_is_fused:
                        q_c, kv_lora, output_gate = qkv_lora.split(
                            [
                                self.q_lora_rank,
                                self.kv_lora_rank + self.qk_rope_head_dim,
                                self.num_heads * self.v_head_dim,
                            ],
                            dim=-1,
                        )
                    else:
                        q_c, kv_lora = qkv_lora.split(
                            [
                                self.q_lora_rank,
                                self.kv_lora_rank + self.qk_rope_head_dim,
                            ],
                            dim=-1,
                        )
                    q_c_normed = self._qa_norm_quant_q(qkv_lora, index_kw)
                    if q_c_normed is None:
                        q_c = self.q_a_layernorm(q_c)
                        qa_norm_src = qkv_lora
                    else:
                        q_c = q_c_normed
                w_uk_t_ov = None
                if (
                    q is None
                    and getattr(self, "qb_absorb_overlap", False)
                    and self.kimi_preprocess is None
                    and llama_4_scaling is None
                    and not (envs.TPU_QB_OVERLAP_HONORS_SKIP_TOPK and self.skip_topk)
                ):
                    w_uk_t_ov = _w_uk_t_for_absorb(self.mla_attn, self.dcp_q_replicate)
                if w_uk_t_ov is not None:
                    assert self.indexer is not None
                    early_topk, q, ql_nope_absorbed = self.indexer(
                        hidden_states,
                        q_c,
                        positions,
                        self.indexer_rope_emb,
                        q_b_layer=self.q_b_proj,
                        w_uk_t=w_uk_t_ov,
                        q_c_fp8=q_c_fp8,
                        **index_kw,
                    )
                    if q is None:
                        qb_slot = getattr(self, "_nq_qb_slot", None)
                        if q_c_fp8 is not None and qb_slot is not None:
                            qb_slot.value = q_c_fp8
                        q = self.q_b_proj(q_c)[0]
                        ql_nope_absorbed = None
                elif q is None and (
                    getattr(self, "qb_overlap", False)
                    and self.kimi_preprocess is None
                    and not (envs.TPU_QB_OVERLAP_HONORS_SKIP_TOPK and self.skip_topk)
                ):
                    # The indexer runs on q_c anyway; it returns q too.
                    assert self.indexer is not None
                    w_uk_t_qb_rope = (
                        self._fused_qb_absorb_rope_w_uk(q_c, llama_4_scaling)
                        if not (
                            getattr(self, "decode_prologue", False)
                            and getattr(self, "_rope_neox_permuted", False)
                            and llama_4_scaling is None
                        )
                        else None
                    )
                    if w_uk_t_qb_rope is not None:
                        # absorb_q_rope of the projection, run in the top-k op
                        # (see `_build_streamidx_op(qb_rope=True)`) instead of
                        # after it, beside the attention's SparseCore gathers.
                        early_topk, q, ql_nope_absorbed = self.indexer(
                            hidden_states,
                            q_c,
                            positions,
                            self.indexer_rope_emb,
                            q_b_layer=self.q_b_proj,
                            qb_rope=(
                                w_uk_t_qb_rope.to(q_c.dtype),
                                mla_q_rope_table(
                                    self.rotary_emb, positions, q_c
                                ).flatten(1),
                            ),
                            **index_kw,
                        )
                        q_roped = ql_nope_absorbed is not None
                    else:
                        early_topk, q = self.indexer(
                            hidden_states,
                            q_c,
                            positions,
                            self.indexer_rope_emb,
                            q_b_layer=self.q_b_proj,
                            **index_kw,
                        )
                    if q is None:
                        q = self.q_b_proj(q_c)[0]
                elif q is None:
                    w_uk_t_standalone = (
                        _w_uk_t_for_absorb(self.mla_attn, self.dcp_q_replicate)
                        if (
                            envs.TPU_PREFILL_FUSED_QB_ABSORB
                            and (
                                envs.TPU_MLA_ABSORB_Q_FROM_HEAD
                                or envs.TPU_MLA_ABSORB_FULL_Q
                                or envs.environment_variables[
                                    "TPU_MLA_ABSORB_Q_FROM_HEAD"
                                ]()
                                or envs.environment_variables[
                                    "TPU_MLA_ABSORB_FULL_Q"
                                ]()
                            )
                            and self.dcp_q_replicate
                            and getattr(self, "decode_prologue", False)
                            and getattr(self, "_rope_neox_permuted", False)
                            and llama_4_scaling is None
                            and self.qk_head_dim % 128 == 0
                            and vllm_compilation_backends.model_tag == "backbone"
                            and q_c is not None
                            and q_c_fp8 is None
                            and q_c.device.type == "tpu"
                            and q_c.dtype == torch.bfloat16
                            and q_c.dim() == 2
                            and q_c.shape[0]
                            > envs.bucket_gate_edge(ABSORB_Q_MIN_TOKENS)
                            and is_xla_fp8_projection(self.q_b_proj)
                            and getattr(self.q_b_proj, PREQUANT_ATTR, None) is None
                        )
                        else None
                    )
                    w_uk_t_rope_qb = (
                        self._fused_qb_absorb_rope_w_uk(q_c, llama_4_scaling)
                        if w_uk_t_standalone is None and q_c_fp8 is None
                        else None
                    )
                    if w_uk_t_standalone is not None:
                        standalone_op = (
                            _STANDALONE_FUSED_QB_ABSORB_FLAT_OP
                            if self._want_fused_qb_flat_q()
                            else _STANDALONE_FUSED_QB_ABSORB_OP
                        )
                        ql_nope_absorbed, q = standalone_op(
                            q_c,
                            cast(torch.Tensor, self.q_b_proj.weight),
                            cast(torch.Tensor, self.q_b_proj.weight_scale),
                            w_uk_t_standalone,
                        )
                    elif w_uk_t_rope_qb is not None:
                        assert q_c is not None
                        qb_args = (
                            cast(torch.Tensor, self.q_b_proj.weight),
                            cast(torch.Tensor, self.q_b_proj.weight_scale),
                            w_uk_t_rope_qb,
                            mla_q_rope_table(self.rotary_emb, positions, q_c).flatten(
                                1
                            ),
                        )
                        qa_qb_op = self._qa_norm_qb_rope_op(qa_norm_src)
                        if qa_qb_op is not None:
                            # q_c (the normed latent) goes dead: XLA drops it.
                            assert self.q_a_layernorm is not None
                            ql_nope_absorbed, q = qa_qb_op(
                                qa_norm_src, self.q_a_layernorm.weight, *qb_args
                            )
                        else:
                            ql_nope_absorbed, q = _STANDALONE_FUSED_QB_ABSORB_ROPE_OP(
                                q_c, *qb_args
                            )
                        q_roped = True
                    else:
                        used_standalone_prequant_qb = True
                        ql_nope_absorbed, q = (
                            self._project_standalone_prequant_q_b(
                                q_c, q_c_fp8, llama_4_scaling
                            )
                        )
            else:
                assert self.kv_a_proj_with_mqa is not None, (
                    "kv_a_proj_with_mqa is required when q_lora_rank is None"
                )
                assert self.q_proj is not None, (
                    "q_proj is required when q_lora_rank is None"
                )
                kv_lora = self.kv_a_proj_with_mqa(hidden_states)[0]
                q = self.q_proj(hidden_states)[0]

            latent_words = (
                self._pack_latent_words(qkv_lora, positions, llama_4_scaling, kv_tail)
                if kv_c_normed is None
                else None
            )
            if latent_words is not None:
                kv_c_normed, k_pe = latent_words
                packed_latent = True
                if (
                    envs.TPU_PREFILL_KV_WRITE_AFTER_Q_NORM
                    and early_topk is None
                    and (self.indexer is None or self.skip_topk)
                    and q_c is not None
                ):
                    kv_c_normed = _after(kv_c_normed, q_c)
                    k_pe = _after(k_pe, q_c)
            elif kv_c_normed is None:
                assert kv_lora is not None
                kv_c, k_pe = kv_lora.split(
                    [self.kv_lora_rank, self.qk_rope_head_dim], dim=-1
                )
                kv_c_normed = self.kv_a_layernorm(kv_c)

        # `dcp_group_size` is 1 unless query replication is on, in which case
        # the projection already returned the whole DCP group's heads.
        if getattr(self, "_qb_pairs_op_pq", None) is not None and not used_standalone_prequant_qb:
            q = _retain_buffers(q, *self._qb_pairs_retained_buffers())
        q_flat = q
        q_rope_table = None
        fold_q_rope = (
            getattr(self, "decode_prologue", False)
            and getattr(self, "_rope_neox_permuted", False)
            and llama_4_scaling is None
        )
        fused_qb = (
            not q_roped
            and ql_nope_absorbed is not None
            and (q.dim() == 3 or ql_nope_absorbed.dim() == 2)
        )
        # TPU_MLA_ABSORB_FULL_Q (with the prologue): q stays [T, H * 256] as
        # q_b wrote it. Viewing it [T, H, 256] is a relayout of all of q, which
        # XLA runs for whichever op reads that view; here none does: absorb_q
        # reads q itself and hands the prologue kernel each head's last 128
        # lanes. Fixed at trace time on the bucket size: decode buckets keep
        # XLA's einsum. The backbone only: it is traced per bucket, so the
        # comparison is static; the MTP drafter has one graph for every bucket.
        absorb_full_q = (
            not fused_qb
            and envs.TPU_MLA_ABSORB_FULL_Q
            and fold_q_rope
            and self.qk_head_dim % 128 == 0
            and vllm_compilation_backends.model_tag == "backbone"
            and q.shape[0] > envs.bucket_gate_edge(ABSORB_Q_MIN_TOKENS)
        )
        # TPU_MLA_ABSORB_Q_FROM_HEAD without query replication (no prologue):
        # absorb_q_rope reads q as q_b wrote it, absorbing q_nope and roping
        # q_pe in one pass, so nothing views q as [T, H, 256] (a relayout copy
        # of all of q) and the separate q rope / q_pe concat go.
        w_uk_t_rope = (
            self._absorb_q_rope_w_uk(q.shape[0], llama_4_scaling)
            if not (q_roped or fused_qb or fold_q_rope) and q.device.type == "tpu"
            else None
        )
        if w_uk_t_rope is not None:
            q = q.reshape(q.shape[0], -1)
            ql_nope_absorbed, q = _ABSORB_Q_ROPE_OP(
                q,
                w_uk_t_rope.to(q.dtype),
                mla_q_rope_table(self.rotary_emb, positions, q).flatten(1),
            )
            q_roped = True
        if q_roped:
            # q is the roped q_pe [T, H, rope]; ql_nope_absorbed holds the
            # absorbed q. Only dtype and token count are read from q_nope.
            q_nope = q_pe = q
        elif absorb_full_q:
            q = q.reshape(q.shape[0], -1)
            # Only dtype and token count are read from these (the sparse DCP
            # path takes q_dcp_replicated); no per-head view of q exists.
            q_nope = q_pe = q
        elif fused_qb:
            # TPU_PREFILL_FUSED_QB_ABSORB: q already holds the 128 tail lanes
            # per head ([T, H, 128] or flat [T, H * 128]) and ql_nope_absorbed
            # holds [T, H, kv_lora_rank] or flat [T, H * kv_lora_rank].
            q_nope = q_pe = q
        else:
            q = q.view(-1, self.num_heads * self.dcp_group_size, self.qk_head_dim)
            q_nope, q_pe = q.split(
                [self.qk_nope_head_dim, self.qk_rope_head_dim], dim=-1
            )

        assert k_pe is not None
        # TPU_MLA_PACK_LATENT: k_pe is its roped cache words already.
        rope_k = not packed_latent
        if rope_k:
            # Add head dim of 1 to k_pe
            k_pe = k_pe.unsqueeze(1)

        if fold_q_rope:
            # k_pe exactly as below (the unused q half is dead code to XLA;
            # under TPU_MLA_ABSORB_FULL_Q it is k_pe's own, so q is not read);
            # q_pe is roped in the attention kernel from the raw q head.
            if rope_k:
                k_pe_dtype = k_pe.dtype
                _, k_pe = rope_half_split(
                    self.rotary_emb,
                    positions,
                    k_pe if (absorb_full_q or fused_qb) else q_pe,
                    k_pe,
                )
                assert k_pe is not None
                k_pe = k_pe.to(dtype=k_pe_dtype)
            q_rope_table = mla_q_rope_table(self.rotary_emb, positions, q)
        elif q_roped:
            # q_pe is already roped; k_pe exactly as below (its own query).
            if rope_k:
                k_pe_dtype = k_pe.dtype
                _, k_pe = rope_half_split(self.rotary_emb, positions, k_pe, k_pe)
                k_pe = k_pe.to(dtype=k_pe_dtype)
        elif self.rotary_emb is not None:
            q_pe_dtype = q_pe.dtype
            k_pe_dtype = k_pe.dtype
            if getattr(self, "_rope_neox_permuted", False):
                q_pe, k_pe_roped = rope_half_split(
                    self.rotary_emb, positions, q_pe, k_pe if rope_k else None
                )
            else:
                q_pe, k_pe_roped = self.rotary_emb(positions, q_pe, k_pe)
            # RoPE caches/frequencies can be fp32 and promote the rotated
            # tensors.  Dense MLA requires new KV values to exactly match the
            # cache dtype, and queries should remain in the activation dtype.
            q_pe = q_pe.to(dtype=q_pe_dtype)
            if rope_k:
                assert k_pe_roped is not None
                k_pe = k_pe_roped.to(dtype=k_pe_dtype)

        topk_indices = None
        if self.is_sparse:
            if early_topk is not None:
                topk_index = early_topk
            elif self.indexer is not None and not self.skip_topk:
                topk_index = self.indexer(
                    hidden_states, q_c, positions, self.indexer_rope_emb, **index_kw
                )
            else:
                # reuse the indices an earlier layer wrote into the shared buffer.
                topk_index = self.topk_indices_buffer
            assert topk_index is not None
            topk_indices = topk_index[: q.shape[0]]

            # print(f"top_k_indices.shape: {topk_indices.shape}, topk_indices: {topk_indices[0]}")  # noqa: E501

        if llama_4_scaling is not None:
            q_nope *= llama_4_scaling
            q_pe *= llama_4_scaling

        # Hand the group-wide q to the sparse DCP path, which would otherwise
        # all-gather the heads itself; everything else takes this rank's shard.
        q_dcp_replicated = None
        if self.dcp_q_replicate:
            if q_rope_table is not None:
                # The raw q head view (q_pe un-roped) + the rope table; under
                # TPU_MLA_ABSORB_FULL_Q or TPU_MLA_SPARSE_FLAT_Q, q [T, H * 256]
                # twice (2-D marks it), while TPU_PREFILL_FUSED_QB_ABSORB_FLAT_Q
                # hands 2-D [T, H * 128] q and [T, H * 512] ql_nope_absorbed on
                # both FP8 and turboquant_4bit_nc prefill. Decode prologue keeps
                # 3-D q on TurboQuant: sparse_flat_q_enabled is False there.
                if (
                    not absorb_full_q
                    and not fused_qb
                    and envs.TPU_MLA_SPARSE_FLAT_Q
                    and topk_indices is not None
                    and envs.TPU_MLA_SPARSE_SPLIT_Q
                    and sparse_flat_q_enabled(self.mla_attn)
                ):
                    q_flat_2d = q_flat.view(
                        -1, self.num_heads * self.dcp_group_size * self.qk_head_dim
                    )
                    q_dcp_replicated = (q_flat_2d, q_flat_2d, q_rope_table)
                else:
                    q_dcp_replicated = (q_nope, q, q_rope_table)
            elif self.is_sparse:
                q_dcp_replicated = (q_nope, q_pe)
            q_proj_layer = cast(DCPGroupColumnParallelLinear, self._q_proj_layer())
            if absorb_full_q or fused_qb:
                pass  # this rank's shard is dead and never sliced
            elif q_dcp_replicated is not None and topk_indices is not None:
                # The sparse DCP path reads only q_dcp_replicated, so this
                # rank's shard is dead. Slice the same heads on every rank: a
                # rank-dependent slice makes every rank trace a different graph,
                # and precompile peer replay then refuses every peer artifact.
                n = q_nope.shape[-2] // q_proj_layer.group_size
                q_nope, q_pe = q_nope[..., :n, :], q_pe[..., :n, :]
            else:
                local_view = q_proj_layer._local_view
                q_nope, q_pe = local_view(q_nope), local_view(q_pe)

        uv_before_merge_all = (
            q_dcp_replicated is not None
            and getattr(self.mla_attn, "W_UV_dcp_qrep", None) is not None
            and envs.TPU_DCP_MLA_UV_BEFORE_MERGE_MIN_TOKENS <= 0
        )
        uv_in_oproj = (
            envs.TPU_FUSED_UV_OPROJ
            and not uv_before_merge_all
            and token_split is None
            and prefill_group is None
            and output_gate is None
            and getattr(self, "g_proj", None) is None
            and getattr(self.mla_attn, "W_O_dcp_qrep", None) is None
            and not self._uv_before_merge(q.shape[0], q_dcp_replicated, topk_indices)
            and small_all_reduce_op.uv_oproj_fits(
                q.shape[0], self.mla_attn, self.o_proj
            )
        )
        # TPU_PREFILL_UV_QUANT_OPROJ: W_UV, the o_proj input quant and o_proj
        # on the latent the attention op returns (prefill buckets, TP 1).
        uv_quant_oproj = (
            envs.TPU_PREFILL_UV_QUANT_OPROJ
            and not uv_in_oproj
            and q_dcp_replicated is None
            and token_split is None
            and prefill_group is None
            and output_gate is None
            and getattr(self, "g_proj", None) is None
            and getattr(self.mla_attn, "W_O_dcp_qrep", None) is None
            and not self._uv_before_merge(q.shape[0], q_dcp_replicated, topk_indices)
            and q.device.type == "tpu"
            and _uv_quant_oproj_fits(q.shape[0], self.mla_attn, self.o_proj)
        )
        attn_out = self.mla_attn(
            (q_nope, q_pe),
            kv_c_normed,
            k_pe,
            output_shape=(q.shape[0], self.num_heads * self.v_head_dim),
            topk_indices=topk_indices,
            q_dcp_replicated=q_dcp_replicated,
            ql_nope_absorbed=ql_nope_absorbed,
            skip_uv=uv_in_oproj or uv_quant_oproj,
        )
        if (
            uv_in_oproj
            and isinstance(attn_out, torch.Tensor)
            and attn_out.shape[-1] == self.num_heads * self.kv_lora_rank
        ):
            return small_all_reduce_op.uv_row_parallel(
                attn_out, self.mla_attn, self.o_proj
            )
        if (
            uv_quant_oproj
            and isinstance(attn_out, torch.Tensor)
            and attn_out.shape[-1] == self.num_heads * self.kv_lora_rank
        ):
            latent = attn_out.view(-1, self.num_heads, self.kv_lora_rank)
            norm_slot = getattr(self, "_oproj_norm_slot", None)
            if norm_slot is not None and norm_slot.takes(latent.shape[0]):
                # TPU_PREFILL_OPROJ_NORM: the post-attention norm runs o_proj
                # on these rows; it never reads this method's output.
                norm_slot.value = _UV_QUANT_OP(latent, self.mla_attn.W_UV)
                return _retain_buffers(
                    latent.new_empty((latent.shape[0], self.o_proj.weight.shape[1])),
                    self.o_proj.weight,
                    self.o_proj.weight_scale,
                )
            return _UV_QUANT_OPROJ_OP(
                latent,
                self.mla_attn.W_UV,
                self.o_proj.weight,
                self.o_proj.weight_scale,
            )

        if output_gate is not None:
            attn_out *= output_gate.sigmoid()
        elif self.g_proj is not None:
            attn_out *= self.g_proj(hidden_states)[0].sigmoid()
        w_o = getattr(self.mla_attn, "W_O_dcp_qrep", None)
        if w_o is not None:
            # TPU_DCP_MLA_OPROJ_ALL_REDUCE: the large buckets run the group's
            # o_proj (W_O_dcp_qrep), the others o_proj itself, as with the flag
            # off. Each side also lifts the other's weights, as the bucket
            # warmup requires (_retain_buffers: no data is read).
            s_o = cast(torch.Tensor, self.mla_attn.W_O_dcp_qrep_scale)
            assert s_o is not None
            if isinstance(attn_out, torch.Tensor):  # merged
                attn_out = _retain_buffers(attn_out, w_o, s_o)
            else:
                # Every group head, unmerged and quantized by token chunk
                # (`weight_lse_partials`): the group's o_proj, whose all-reduce
                # also sums the DCP ranks. A chunk's all-reduce overlaps the
                # next chunk's o_proj; each all-reduce is ordered after the one
                # before, or XLA combines them after the last o_proj.
                outs: list[torch.Tensor] = []
                for x, x_scale in attn_out:
                    y = prequantized_matmul(x, x_scale, w_o, s_o)
                    if outs:
                        y = _after(y, outs[-1])
                    outs.append(tensor_model_parallel_all_reduce(y))
                out = outs[0] if len(outs) == 1 else torch.cat(outs)
                return _retain_buffers(
                    out,
                    cast(torch.Tensor, self.o_proj.weight),
                    cast(torch.Tensor, self.o_proj.weight_scale),
                    getattr(self.o_proj, FP8_PALLAS_WEIGHT, None),
                    getattr(self.o_proj, FP8_PALLAS_SCALE, None),
                )
        if token_split is not None:
            return token_split.project_reduce_scatter(attn_out, self.o_proj)
        if prefill_group is not None:
            return prefill_group.project_reduce_scatter(attn_out, self.o_proj)
        if envs.TPU_FUSED_OPROJ_AR:
            return small_all_reduce_op.row_parallel_or(attn_out, self.o_proj)
        return self.o_proj(attn_out)[0]


VllmMultiHeadLatentAttentionWrapper = VllmTPUMultiHeadLatentAttentionWrapper


@DeepseekScalingRotaryEmbedding.register_oot
class VllmDeepseekScalingRotaryEmbedding(DeepseekScalingRotaryEmbedding):
    """TPU-compatible DeepSeek Scaling RoPE implementation."""

    def forward_native(
        self,
        positions: torch.Tensor,
        query: torch.Tensor,
        key: torch.Tensor | None = None,
        offsets: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        return self.apply_rope(
            self, positions, query, key, offsets, is_neox_style=self.is_neox_style
        )

    @staticmethod
    def apply_rope(
        rope: DeepseekScalingRotaryEmbedding,
        positions: torch.Tensor,
        query: torch.Tensor,
        key: torch.Tensor | None = None,
        offsets: torch.Tensor | None = None,
        *,
        is_neox_style: bool,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        assert key is not None
        query_rot = query[..., : rope.rotary_dim]
        key_rot = key[..., : rope.rotary_dim]

        pos = torch.add(positions, offsets) if offsets is not None else positions
        cos_sin = rope.cos_sin_cache.index_select(0, pos)
        cos, sin = cos_sin.chunk(2, dim=-1)
        if is_neox_style:
            cos = torch.cat((cos, cos), dim=-1).unsqueeze(-2)
            sin = torch.cat((sin, sin), dim=-1).unsqueeze(-2)
        else:
            cos = cos.repeat_interleave(2, dim=-1).unsqueeze(-2)
            sin = sin.repeat_interleave(2, dim=-1).unsqueeze(-2)

        rotate_fn = rotate_neox if is_neox_style else rotate_gptj
        query_rot = query_rot * cos + rotate_fn(query_rot) * sin
        key_rot = key_rot * cos + rotate_fn(key_rot) * sin

        if rope.rotary_dim < rope.head_size:
            query = torch.cat((query_rot, query[..., rope.rotary_dim :]), dim=-1)
            key = torch.cat((key_rot, key[..., rope.rotary_dim :]), dim=-1)
        else:
            query = query_rot
            key = key_rot
        return query, key
