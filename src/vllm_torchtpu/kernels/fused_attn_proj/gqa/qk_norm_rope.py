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

"""qk_norm_rope: per-head q/k RMSNorm and NeoX RoPE on a QKV projection output.

fused_qkv's Steps 2-3 (without the KV cast) for a projection that ran as its
own matmul. One Pallas call reads the q, gate and k head blocks of the
projection output and writes q in the (T, Hq, D) layout attention takes, k as
(T, Hkv * D) and the gate as (T, Hq * D); v stays in the projection output for
XLA to slice into its consumer. In XLA the same math is ~20 small fusions and
relayout copies per layer.
"""

import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.fused_attn_proj.common import (
    layout_util,
    model_config,
    norm,
)
from vllm_torchtpu.kernels.fused_attn_proj.common import rope as rope_lib

# Largest token tile. Rows are independent, so a last tile past T reads rows
# it never writes back.
_MAX_TILE = 256
# The double-buffered blocks of a grid step stay within half of Mosaic's
# default scoped VMEM (32 MiB), leaving the rest to the kernel's temporaries.
_BLOCK_VMEM_BUDGET = 16 << 20
# A tile shorter than T is a multiple of the bf16 sublane tile.
_ROW_ALIGN = 16


# q is written as (T, Hq, D) bf16 head pairs (layout_util.store_head_pair).
# With D = 256 Mosaic lowers that store only for one pair per token
# (compile-checked at Hq = 2, 4, 8).
MAX_Q_HEADS = 2


def supports(num_q_heads: int, head_dim: int, rotary_dim: int, num_lanes: int) -> bool:
    """Whether qk_norm_rope takes these per-chip shapes and NeoX rotary dims."""
    n_pairs = rotary_dim // 2
    return (
        0 < num_q_heads <= MAX_Q_HEADS
        and num_q_heads % 2 == 0
        and head_dim % num_lanes == 0
        and n_pairs > 0
        and n_pairs & (n_pairs - 1) == 0
        and rotary_dim <= min(head_dim, num_lanes)
    )


def tile_rows(num_tokens: int, row_bytes: int) -> int:
    """Tokens per grid step: up to _MAX_TILE, with the step's blocks
    (row_bytes per token, double-buffered) within _BLOCK_VMEM_BUDGET."""
    fit = _BLOCK_VMEM_BUDGET // (2 * row_bytes) // _ROW_ALIGN * _ROW_ALIGN
    return max(1, min(num_tokens, _MAX_TILE, max(fit, _ROW_ALIGN)))


def _kernel(*refs: jax.Ref, m: model_config.AttentionConfig) -> None:
    """refs: Hq q, Hq gate (with m.gate) and Hkv k head blocks (tile, D),
    q_norm_w and k_norm_w (1, D) f32, cos_sin (tile, 2 * n_pairs); then the
    outputs q (tile, Hq, D), k (tile, Hkv * D) and gate (tile, Hq * D)."""
    hq, hkv, d = m.num_q_heads, m.num_kv_heads, m.head_dim
    num_gates = hq if m.gate else 0
    q_heads, refs = refs[:hq], refs[hq:]
    gate_heads, refs = refs[:num_gates], refs[num_gates:]
    k_heads, refs = refs[:hkv], refs[hkv:]
    q_norm_w_ref, k_norm_w_ref, cos_sin_ref, q_ref, k_ref, *gate_ref = refs
    assert m.rope is not None
    n_pairs = m.rope.n_pairs
    cos_sin = cos_sin_ref[...]
    rope = rope_lib.LaneRope.expand(
        m.rope,
        d,
        cos_sin[:, :n_pairs],
        cos_sin[:, n_pairs:],
        jnp.bfloat16,
        precision=m.rope_precision,
    )
    q_norm_w, k_norm_w = q_norm_w_ref[...], k_norm_w_ref[...]
    tile = pl.ds(0, q_ref.shape[0])
    for pair in range(hq // 2):
        q = [
            rope(norm.norm(m.q_norm, q_heads[h][...], q_norm_w, m.eps))
            for h in (2 * pair, 2 * pair + 1)
        ]
        layout_util.store_head_pair(q_ref, tile, pair, jnp.concatenate(q, -1))
    for h in range(hkv):
        k = rope(norm.norm(m.k_norm, k_heads[h][...], k_norm_w, m.eps))
        k_ref[:, pl.ds(h * d, d)] = k
    for h, gate in enumerate(gate_heads):
        gate_ref[0][:, pl.ds(h * d, d)] = gate[...]


@functools.partial(
    jax.jit,
    static_argnames=(
        "num_q_heads",
        "num_kv_heads",
        "head_dim",
        "gate",
        "eps",
        "interpret",
    ),
)
def qk_norm_rope(
    qkv: jax.Array,  # (T, N) bf16
    q_norm_w: jax.Array,  # (1, D) f32
    k_norm_w: jax.Array,  # (1, D) f32
    cos_sin: jax.Array,  # (T, 2 * n_pairs), [cos | sin]
    *,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    gate: bool,
    eps: float = 1e-6,
    interpret: bool = False,
) -> tuple[jax.Array, ...]:
    """rope(rms_norm(q)), rope(rms_norm(k)) (and the gate) of a QKV projection.

    Numerics as vLLM's attention with vllm-torchtpu's RMSNorm and in-graph
    RoPE: per head, x * rsqrt(mean(x^2) + eps) * w in f32 rounded to bf16, then
    NeoX RoPE of the first 2 * n_pairs dims in f32 rounded to bf16.

    Args:
      qkv: the projection output, columns laid out as
        model_config.AttentionConfig documents (with `gate`, each q head
        followed by its gate).
      q_norm_w: the f32 weight the q norm multiplies by (GemmaRMSNorm: 1 + w).
      k_norm_w: the k norm's, as q_norm_w.
      cos_sin: per-token RoPE [cos | sin] in bf16 or f32, n_pairs angles each.
      num_q_heads: query heads on this chip (after TP), even, at most
        MAX_Q_HEADS.
      num_kv_heads: KV heads on this chip (after TP).
      head_dim: D, a multiple of 128.
      gate: whether qkv holds an output gate after each q head.
      eps: norm epsilon.
      interpret: run the kernel in Pallas interpret mode (CPU tests).

    Returns:
      q (T, Hq, D), k (T, Hkv * D) and, with `gate`, the gate (T, Hq * D), in
      qkv's dtype.
    """
    num_tokens = qkv.shape[0]
    n_pairs = cos_sin.shape[-1] // 2
    m = model_config.AttentionConfig(
        num_q_heads=num_q_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        gate=gate,
        q_norm=model_config.Norm.RMS,
        k_norm=model_config.Norm.RMS,
        rope=model_config.Rope.neox(2 * n_pairs),
        eps=eps,
    )
    lanes = pltpu.get_tpu_info().num_lanes
    if qkv.shape[1] != m.num_cols or not supports(
        num_q_heads, head_dim, 2 * n_pairs, lanes
    ):
        raise ValueError(
            f"qkv {qkv.shape} for {num_q_heads} q / {num_kv_heads} kv heads of "
            f"{head_dim} (gate={gate}), {2 * n_pairs} rotary dims: see supports"
        )
    itemsize = jnp.dtype(qkv.dtype).itemsize
    # q and k heads in and out, the gate's in and out, and cos_sin in.
    heads_per_row = 2 * (num_q_heads + num_kv_heads) + (2 * num_q_heads if gate else 0)
    row_bytes = heads_per_row * head_dim * itemsize + cos_sin.shape[-1] * (
        jnp.dtype(cos_sin.dtype).itemsize
    )
    tile = tile_rows(num_tokens, row_bytes)

    def head_block(col: int) -> pl.BlockSpec:
        block = col // head_dim
        return pl.BlockSpec((tile, head_dim), lambda i: (i, block))

    def whole(width: int) -> pl.BlockSpec:
        return pl.BlockSpec((1, width), lambda i: (0, 0))

    cols = [m.q_col(h) for h in range(num_q_heads)]
    if gate:
        cols += [m.gate_col(h) for h in range(num_q_heads)]
    cols += [m.k_col(h) for h in range(num_kv_heads)]
    kv_width = num_kv_heads * head_dim
    out_specs = [
        pl.BlockSpec((tile, num_q_heads, head_dim), lambda i: (i, 0, 0)),
        pl.BlockSpec((tile, kv_width), lambda i: (i, 0)),
    ]
    out_shape = [
        jax.ShapeDtypeStruct((num_tokens, num_q_heads, head_dim), qkv.dtype),
        jax.ShapeDtypeStruct((num_tokens, kv_width), qkv.dtype),
    ]
    if gate:
        out_specs.append(pl.BlockSpec((tile, m.q_dim), lambda i: (i, 0)))
        out_shape.append(jax.ShapeDtypeStruct((num_tokens, m.q_dim), qkv.dtype))
    name = f"qk_norm_rope-t{tile}-h{num_q_heads}-kv{num_kv_heads}-d{head_dim}"
    return pl.pallas_call(
        functools.partial(_kernel, m=m),
        name=name,
        grid=(pl.cdiv(num_tokens, tile),),
        in_specs=(
            *(head_block(c) for c in cols),
            whole(head_dim),
            whole(head_dim),
            pl.BlockSpec((tile, 2 * n_pairs), lambda i: (i, 0)),
        ),
        out_specs=tuple(out_specs),
        out_shape=tuple(out_shape),
        compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel",)),
        interpret=interpret,
    )(*([qkv] * len(cols)), q_norm_w, k_norm_w, cos_sin)
