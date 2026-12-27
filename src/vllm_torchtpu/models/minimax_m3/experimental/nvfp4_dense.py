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
"""nvfp4_dense: the target model's MXFP8 dense linears on fp4 weights (decode leg).

With the ``nvfp4_dense`` knob on, every TARGET-model linear whose module name ends with
an entry of ``nvfp4_dense_linears`` (default the MLPs: ``gate_up_proj,down_proj``, i.e.
the shared experts of layers 3-59 and the dense FFN of layers 0-2; ``o_proj,qkv_proj``
add attention; qkv_proj only its q | k | v columns, `INDEX_E4M3`) is requantized
at load:

    MXFP8 (e4m3, e8m0 per 1x32) -> bf16 (exact, `quant.dequantize_mxfp8`)
    -> K-major -> native fp4 with one f32 scale per `BLOCK` (128) rows
    (`fused_moe_gmm.quantize_to_native_fp4_kmajor`)

and the e4m3 copy is freed. The DSpark draft (fp8 or fp4: never), the router, lm_head
and the embedding are not touched. gate_up_proj keeps its weight as [G, K, 2 fsp] slices
(`dense.pick_fsp`; slice j = gate columns j next to up columns j), the layout
`dense.dense_mlp` streams; every other linear keeps [K, N].

At run time (one op per call; the row count is static inside it):
- an MLP whose two linears are fp4 runs as one `dense.dense_mlp` call for row counts up
  to `max_rows()` (the decode buckets, ``msa_wide_decode_max_tokens``, 1024 if unset)
  that fit its VMEM budget; other row counts run the two linears separately;
- a linear runs `dense.dense_matmul` for row counts up to `max_rows()` that fit, else a
  bf16 dot of the dequantized fp4 weight (prefill-sized steps).

Features that read the e4m3 weights directly turn off for an fp4 linear because they
check for an e4m3 weight (each one logs its refusal): shared_in_combine (moe.py),
mega_moe, fused_residual_ar (qkv/o), the fp8_split / fp8_split_vmem_linears / fp8_cast /
fp8_w8a8 paths of `quant.MiniMaxM3Mxfp8LinearMethod.apply`. An o_proj marked by
sp_a2a_oproj stays e4m3 (logged)."""

import functools
import math

import jax
import jax.numpy as jnp
import torch
from torch_tpu._internal import pallas

from vllm_torchtpu.kernels.experimental.moe_tp_dense_fp4 import dense
from vllm_torchtpu.kernels.experimental.moe_tp_dense_fp4 import kernel as moe_kernel
from vllm_torchtpu.layers.core.fused_moe_gmm import quantize_to_native_fp4_kmajor
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.models.minimax_m3.experimental import plan as model_plan
from vllm_torchtpu.utils import synchronize_tensors

logger = init_logger(__name__)

# Rows per f32 scale. 128 is what the routed experts run (gate-proven); `dense_matmul`
# takes any block that divides K (64 / 32 for the numerics), the fused MLP kernel only
# 128 (other blocks run the MLP per linear).
BLOCK = 128
_DEFAULT_MAX_ROWS = 1024
# qkv_proj keeps its index_q / index_k columns (~7% of its bytes) e4m3: their fp4 error
# moves the indexer scores, and top-k block picks are not yet measured on fp4.
INDEX_E4M3 = True
INDEX_WEIGHT = "weight_index_e4m3"
INDEX_SCALE = "weight_index_scale"
# Module attribute (outside parameters) of an fp4 linear: its block.
ATTR = "_minimax_m3_nvfp4_block"
# Row-gated (nvfp4_dense_max_rows > 0): the e4m3 weight / scale stay the parameters
# and the fp4 ones are these buffers.
GATED_WEIGHT = "weight_fp4"
GATED_SCALE = "weight_fp4_scale"
# Its op (`gated_linear_op`): takes the e4m3 and the fp4 tensors and picks the path
# per bucket inside, so the traced token count gets no guard from the gate.
GATED_OP = "_minimax_m3_nvfp4_gated_op"
_MXFP8_BLOCK = 32
_E8M0_BIAS = 127
# SwiGLU-OAI (alpha, limit, beta) of the fused kernel's "swigluoai".
_KERNEL_SWIGLU = (1.702, 7.0, 1.0)


def linears() -> tuple[str, ...]:
    return tuple(
        s.strip()
        for s in model_plan.value("nvfp4_dense_linears").replace(";", ",").split(",")
        if s.strip()
    )


def block_for(prefix: str, is_draft: bool) -> int | None:
    """The fp4 block of the linear ``prefix`` (None: it stays MXFP8); target only."""
    if is_draft or not model_plan.value("nvfp4_dense"):
        return None
    return BLOCK if any(prefix.endswith(name) for name in linears()) else None


def exclude(model: torch.nn.Module) -> int:
    """Clear the fp4 choice of every linear under ``model`` (the DSpark draft,
    before its weights load): a second guard after `block_for`'s draft check.
    Returns how many it cleared (0 expected)."""
    cleared = 0
    for module in model.modules():
        method = getattr(module, "quant_method", None)
        if getattr(method, "nvfp4_block", None):
            method.nvfp4_block = None
            cleared += 1
    if cleared:
        logger.warning("nvfp4_dense: %d draft linears kept off fp4.", cleared)
    return cleared


def max_rows() -> int:
    return model_plan.value("msa_wide_decode_max_tokens") or _DEFAULT_MAX_ROWS


def row_gate() -> int:
    """nvfp4_dense_max_rows: 0 = fp4 only (every bucket); N = fp4 for buckets of <= N
    padded rows, the kept e4m3 weights above."""
    return int(model_plan.value("nvfp4_dense_max_rows"))


def takes(rows: int) -> bool:
    """An fp4 linear / MLP runs fp4 for a bucket of ``rows`` rows (static at trace)."""
    gate = row_gate()
    return not gate or dense.pad_rows(rows) <= gate


# ----------------------------------------------------------- attention shard layout
# The fp4 weight is per output column with one scale per `BLOCK` input rows, so a
# column split (qkv) never cuts a scale block, and a row split (o_proj) keeps whole
# blocks when its local K is a multiple of the block: a rank's requantized shard is
# then exactly the slice of the full-matrix fp4 result (`shard_fp4`).
#   split 1 (replicated, disable_tp): full qkv + indexer [q | k | v | iq | ik] and
#     full o_proj.
#   split 2 (TP2 in a TC pair): qkv column-split by KV-head halves (half the q / k /
#     v / iq heads per rank; the single index_k head replicated), o_proj row-split
#     (input dim halved; the caller reduce-scatters over the pair).
# MLPs, lm_head and the DSpark draft do not depend on this layout.
_ATTENTION = ("qkv_proj", "o_proj")


def split() -> int:
    """nvfp4_dense_split: 0 = no layout check (the linear's own TP sharding);
    1 = replicated attention dense; 2 = TP2 inside a TC pair."""
    return int(model_plan.value("nvfp4_dense_split"))


def qkv_widths(
    split: int, heads: int, kv_heads: int, head_dim: int, index_head_dim: int
) -> tuple[int, int, int, int, int]:
    """Per-rank qkv_proj widths [q, k, v, index_q, index_k] at ``split`` (index_q has
    one head per KV head; index_k is one head, replicated)."""
    if heads % split or kv_heads % split:
        raise ValueError(
            f"nvfp4_dense: {heads} q / {kv_heads} KV heads do not split {split} ways"
        )
    kv = kv_heads // split * head_dim
    return (
        heads // split * head_dim,
        kv,
        kv,
        kv_heads // split * index_head_dim,
        index_head_dim,
    )


def qkv_shard_columns(full_widths, split: int, rank: int) -> jax.Array:
    """The full qkv_proj output columns of ``rank``'s shard, in its local order
    (index_k, the last group, is replicated)."""
    cols, start = [], 0
    for j, width in enumerate(full_widths):
        if j == len(full_widths) - 1:
            cols.append(jnp.arange(start, start + width))
        else:
            part = width // split
            cols.append(jnp.arange(start + rank * part, start + (rank + 1) * part))
        start += width
    return jnp.concatenate(cols)


def check_shard(kind: str, k: int, fp4_cols: int, split: int, block: int) -> None:
    """A local shard's fp4 layout is whole-block and tile-aligned: K (local input
    dim) a multiple of ``block`` (an o_proj row split then cuts the full matrix on
    block edges) and the fp4 output columns a multiple of the 128-lane tile."""
    if k % block:
        raise ValueError(
            f"nvfp4_dense: {kind} split {split}: local K {k} straddles block {block}"
        )
    if fp4_cols % 128:
        raise ValueError(
            f"nvfp4_dense: {kind} split {split}: {fp4_cols} fp4 columns are not "
            "128-lane aligned"
        )


def shard_fp4(
    q: jax.Array,
    s: jax.Array,
    kind: str,
    split: int,
    rank: int,
    *,
    block: int = BLOCK,
    full_widths=None,
) -> tuple[jax.Array, jax.Array]:
    """``rank``'s shard of a full-matrix fp4 result (q [K, N], s [K/block, N]):
    qkv_proj columns by KV-head halves (``full_widths`` = all five qkv groups; only
    the leading fp4 columns, q | k | v, are in ``q``), o_proj rows (whole blocks).
    Equals requantizing the shard."""
    if split == 1:
        return q, s
    if kind == "qkv_proj":
        cols = qkv_shard_columns(full_widths, split, rank)
        cols = cols[cols < q.shape[-1]]
        return q[:, cols], s[:, cols]
    if kind == "o_proj":
        k = q.shape[0] // split
        if k % block:
            raise ValueError(f"nvfp4_dense: o_proj K {k} per rank straddles a block")
        return (
            q[rank * k : (rank + 1) * k],
            s[rank * k // block : (rank + 1) * k // block],
        )
    raise ValueError(f"nvfp4_dense: {kind} has no attention shard layout")


def layer_split(layer: torch.nn.Module) -> int | None:
    """The split ``layer`` was built with (qkv: q heads total / local; o_proj: input
    total / local); None for a linear outside the attention layout."""
    prefix = getattr(layer, "prefix", "")
    if prefix.endswith("qkv_proj") and getattr(layer, "num_heads", 0):
        return layer.total_num_heads // layer.num_heads
    if prefix.endswith("o_proj") and getattr(layer, "input_size_per_partition", 0):
        return layer.input_size // layer.input_size_per_partition
    return None


def check_layout(layer: torch.nn.Module, block: int) -> None:
    """With nvfp4_dense_split > 0: an attention linear must be sharded that way, and
    its shard must be whole-block / tile-aligned (`check_shard`)."""
    want = split()
    prefix = getattr(layer, "prefix", "")
    kind = next((name for name in _ATTENTION if prefix.endswith(name)), None)
    if not want or kind is None:
        return
    got = layer_split(layer)
    if got is not None and got != want:
        raise ValueError(
            f"nvfp4_dense: {prefix} is split {got} ways, nvfp4_dense_split is {want}"
        )
    n, k = layer.weight.shape
    check_shard(kind, k, index_split(layer) or n, want, block)


# ----------------------------------------------------------------- jax (load time)


def quantize_mxfp8(
    weight: jax.Array, scale_e8m0: jax.Array, *, block: int, groups: int
) -> tuple[jax.Array, jax.Array]:
    """MXFP8 ``weight`` [N, K] e4m3 with e8m0 ``scale_e8m0`` [N, K/32] -> (fp4 [K, N],
    f32 [K/block, N]); with ``groups`` > 0 (gate_up: N = 2F, [gate; up]) -> ([G, K, 2
    fsp], [G, K/block, 2 fsp]) with fsp = F / G and slice j = [gate cols j | up cols j].
    The bf16 step is `quant.dequantize_mxfp8`'s."""
    n, k = weight.shape
    scale = jnp.exp2(scale_e8m0.astype(jnp.float32) - _E8M0_BIAS)
    w = (
        weight.astype(jnp.float32).reshape(n, k // _MXFP8_BLOCK, _MXFP8_BLOCK)
        * scale[..., None]
    )
    wt = w.reshape(n, k).astype(jnp.bfloat16).T  # [K, N]
    if groups:
        fsp = n // 2 // groups
        wt = (
            wt.reshape(k, 2, groups, fsp)
            .transpose(2, 0, 1, 3)
            .reshape(groups, k, 2 * fsp)
        )
    q, s = quantize_to_native_fp4_kmajor(wt, block, pack=False)
    return q, s.reshape(*q.shape[:-2], k // block, q.shape[-1])


def per_channel_e4m3(
    weight: jax.Array, scale_e8m0: jax.Array
) -> tuple[jax.Array, jax.Array]:
    """`quant.requantize_mxfp8_per_channel` in jax (same values): MXFP8 [N, K] ->
    (e4m3 [K, N], bf16 power-of-two scale [N])."""
    n, k = weight.shape
    exp = scale_e8m0.astype(jnp.int32)
    top = jnp.max(exp, axis=1, keepdims=True)
    shift = jnp.exp2((exp - top).astype(jnp.float32))
    w = weight.astype(jnp.float32).reshape(n, k // _MXFP8_BLOCK, _MXFP8_BLOCK)
    w8 = (w * shift[..., None]).reshape(n, k).astype(jnp.float8_e4m3fn)
    channel = jnp.exp2(top[:, 0].astype(jnp.float32) - _E8M0_BIAS)
    return w8.T, channel.astype(jnp.bfloat16)


def quantize_mxfp8_split(
    weight: jax.Array, scale_e8m0: jax.Array, *, block: int, fp4_cols: int
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """qkv_proj with its index columns kept e4m3: output columns [0, fp4_cols)
    (q | k | v) as `quantize_mxfp8`, the rest (index_q | index_k) as
    `per_channel_e4m3` -> (fp4 [K, n4], f32 [K/block, n4], e4m3 [K, n8], bf16 [n8])."""
    q, s = quantize_mxfp8(
        weight[:fp4_cols], scale_e8m0[:fp4_cols], block=block, groups=0
    )
    w8, s8 = per_channel_e4m3(weight[fp4_cols:], scale_e8m0[fp4_cols:])
    return q, s, w8, s8


# -------------------------------------------------------------------- jax (traced)


def _unslice(out: jax.Array, groups: int) -> jax.Array:
    """[T, G * 2 fsp] slice-major gate_up columns -> [T, 2F] = [gate | up]."""
    t, n = out.shape
    fsp = n // groups // 2
    return out.reshape(t, groups, 2, fsp).transpose(0, 2, 1, 3).reshape(t, n)


def linear(
    x: jax.Array,
    w: jax.Array,
    s: jax.Array,
    *,
    block: int,
    max_rows: int,
    interpret: bool = False,
) -> jax.Array:
    """``x @ W`` of an fp4 linear (`quantize_mxfp8`'s layout): bf16, f32 accumulate."""
    lead, k = x.shape[:-1], x.shape[-1]
    x2 = x.reshape(-1, k).astype(jnp.bfloat16)
    rows = x2.shape[0]
    groups = w.shape[0] if w.ndim == 3 else 0
    ng = w.shape[-1]
    chunk = dense.matmul_chunk_rows(rows, k, ng, block) if rows <= max_rows else None
    if chunk == rows:
        out = dense.dense_matmul(x2, w, s, block=block, interpret=interpret)
    elif chunk:
        # M tiling: one call per row chunk (the weight streams once per chunk).
        out = jnp.concatenate(
            [
                dense.dense_matmul(
                    x2[r : r + chunk], w, s, block=block, interpret=interpret
                )
                for r in range(0, rows, chunk)
            ]
        )
    else:
        wd = dense.dequantize(w, s, block).astype(jnp.bfloat16)
        if groups:
            wd = jnp.transpose(wd, (1, 0, 2)).reshape(k, -1)
        out = jnp.dot(x2, wd, preferred_element_type=jnp.float32).astype(jnp.bfloat16)
    if groups:
        out = _unslice(out, groups)
    return out.reshape(*lead, out.shape[-1])


def linear_split(
    x: jax.Array,
    w: jax.Array,
    s: jax.Array,
    w8: jax.Array,
    s8: jax.Array,
    *,
    block: int,
    max_rows: int,
    interpret: bool = False,
) -> jax.Array:
    """`quantize_mxfp8_split`'s qkv_proj: [fp4 columns | e4m3 columns], the e4m3 part
    as the MXFP8 linear's widen dot (x @ bf16(w8), f32 accumulate, times the
    power-of-two scale)."""
    out = linear(x, w, s, block=block, max_rows=max_rows, interpret=interpret)
    x2 = x.reshape(-1, x.shape[-1]).astype(jnp.bfloat16)
    idx = jnp.dot(x2, w8.astype(jnp.bfloat16), preferred_element_type=jnp.float32)
    idx = (idx * s8.astype(jnp.float32)).astype(jnp.bfloat16)
    return jnp.concatenate([out, idx.reshape(*out.shape[:-1], -1)], axis=-1)


def mlp(
    x: jax.Array,
    w1: jax.Array,
    s1: jax.Array,
    w2: jax.Array,
    s2: jax.Array,
    *,
    block: int,
    max_rows: int,
    interpret: bool = False,
) -> jax.Array:
    """``down(act(gate_up(x)))`` of an MLP with fp4 gate_up (slices) and down_proj: one
    fused kernel call when the rows fit (several fused calls of up to
    `dense.FUSED_MAX_ROWS` rows above that), else the two linears with the activation
    between (bf16 gate_up, f32 activation)."""
    lead, k = x.shape[:-1], x.shape[-1]
    x2 = x.reshape(-1, k).astype(jnp.bfloat16)
    rows = x2.shape[0]
    fsp = w1.shape[-1] // 2
    n = w2.shape[-1]
    groups = w1.shape[0]
    chunk = (
        dense.mlp_chunk_rows(rows, k, fsp, n, groups)
        if block == dense.QB and rows <= max_rows
        else None
    )
    if chunk is not None:
        out = jnp.concatenate(
            [
                dense.dense_mlp(
                    x2[r : r + chunk],
                    w1,
                    s1,
                    w2,
                    s2,
                    act="swigluoai",
                    interpret=interpret,
                )
                for r in range(0, rows, chunk)
            ]
        )
    else:
        gu = linear(x2, w1, s1, block=block, max_rows=max_rows, interpret=interpret)
        h = moe_kernel._act(
            gu.astype(jnp.float32), gu.shape[-1] // 2, "swigluoai"
        ).astype(jnp.bfloat16)
        out = linear(h, w2, s2, block=block, max_rows=max_rows, interpret=interpret)
    return out.reshape(*lead, n)


# --------------------------------------------------------------------------- torch

# Built at load: torch_tpu cannot create a jax_op inside a traced forward.
_OPS: dict[tuple, object] = {}


def _out_cols(s: torch.Tensor) -> int:
    # From the f32 scale: its shape is the weight's logical one (the fp4 weight's torch
    # shape packs pairs).
    return s.shape[-1] * (s.shape[0] if s.dim() == 3 else 1)


def _quantize_op(block: int, groups: int):
    key = ("quantize", block, groups)
    if key not in _OPS:
        _OPS[key] = pallas.jax_op(
            f"pallas::minimax_m3_nvfp4_dense_quantize_b{block}_g{groups}",
            functools.partial(quantize_mxfp8, block=block, groups=groups),
        )
    return _OPS[key]


def linear_op(block: int, rows: int):
    key = ("linear", block, rows)
    if key not in _OPS:
        op = pallas.jax_op(
            f"pallas::minimax_m3_nvfp4_dense_linear_b{block}_r{rows}",
            functools.partial(linear, block=block, max_rows=rows),
        )
        op.register_fake(
            lambda x, w, s: torch.empty(
                (*x.shape[:-1], _out_cols(s)), dtype=torch.bfloat16, device=x.device
            )
        )
        _OPS[key] = op
    return _OPS[key]


def _quantize_split_op(block: int, fp4_cols: int):
    key = ("quantize_split", block, fp4_cols)
    if key not in _OPS:
        _OPS[key] = pallas.jax_op(
            f"pallas::minimax_m3_nvfp4_dense_quantize_split_b{block}_c{fp4_cols}",
            functools.partial(quantize_mxfp8_split, block=block, fp4_cols=fp4_cols),
        )
    return _OPS[key]


def linear_split_op(block: int, rows: int):
    key = ("linear_split", block, rows)
    if key not in _OPS:
        op = pallas.jax_op(
            f"pallas::minimax_m3_nvfp4_dense_linear_split_b{block}_r{rows}",
            functools.partial(linear_split, block=block, max_rows=rows),
        )
        op.register_fake(
            lambda x, w, s, w8, s8: torch.empty(
                (*x.shape[:-1], _out_cols(s) + s8.shape[0]),
                dtype=torch.bfloat16,
                device=x.device,
            )
        )
        _OPS[key] = op
    return _OPS[key]


def gated_linear(
    x: jax.Array,
    w8: jax.Array,
    s8: jax.Array,
    w4: jax.Array,
    s4: jax.Array,
    i8: jax.Array | None = None,
    is8: jax.Array | None = None,
    *,
    block: int,
    max_rows: int,
    gate: int,
    e4m3,
    interpret: bool = False,
) -> jax.Array:
    """Row-gated linear, per bucket from x's static row count: fp4 (`linear`, or
    `linear_split` with the index columns i8 / is8) for <= ``gate`` padded rows, else
    ``e4m3(x, w8, s8)`` (`quant.e4m3_bucket_fn`)."""
    if dense.pad_rows(math.prod(x.shape[:-1])) <= gate:
        if i8 is None:
            return linear(
                x, w4, s4, block=block, max_rows=max_rows, interpret=interpret
            )
        return linear_split(
            x, w4, s4, i8, is8, block=block, max_rows=max_rows, interpret=interpret
        )
    return e4m3(x, w8, s8)


def gated_linear_op(block: int, rows: int, gate: int, e4m3, split: bool):
    """`gated_linear` as one op of ``(x, w8, s8, w4, s4[, i8, is8])``. The path is
    chosen inside, and both read the same inputs in the same order: a torch-side row
    check would guard the traced token count, and the two traces' subgraph inputs
    would differ (shape_variants refuses that)."""
    key = ("gated_linear", block, rows, gate, e4m3.key, split)
    if key not in _OPS:
        kw = dict(block=block, max_rows=rows, gate=gate, e4m3=e4m3)
        if split:

            def fn(
                x: jax.Array,
                w8: jax.Array,
                s8: jax.Array,
                w4: jax.Array,
                s4: jax.Array,
                i8: jax.Array,
                is8: jax.Array,
            ) -> jax.Array:
                return gated_linear(x, w8, s8, w4, s4, i8, is8, **kw)

        else:

            def fn(
                x: jax.Array, w8: jax.Array, s8: jax.Array, w4: jax.Array, s4: jax.Array
            ) -> jax.Array:
                return gated_linear(x, w8, s8, w4, s4, **kw)

        def fake(x, w8, *_):
            return torch.empty(
                (*x.shape[:-1], w8.shape[-1]), dtype=torch.bfloat16, device=x.device
            )

        n = sum(k[0] == "gated_linear" for k in _OPS)
        op = pallas.jax_op(
            f"pallas::minimax_m3_nvfp4_dense_gated_linear_{n}_b{block}_r{rows}_g{gate}",
            fn,
        )
        op.register_fake(fake)
        _OPS[key] = op
    return _OPS[key]


def gated_mlp_op(block: int, rows: int):
    """Row-gated MLP's fp4 bucket: `mlp` with the e4m3 tensors as leading (unread)
    inputs, in the order the e4m3 bucket's two `gated_linear_op` calls read them, so
    both traces give the region the same inputs."""
    key = ("gated_mlp", block, rows)
    if key not in _OPS:

        def fn(
            x: jax.Array,
            gu8: jax.Array,
            gus8: jax.Array,
            gu4: jax.Array,
            gus4: jax.Array,
            d8: jax.Array,
            ds8: jax.Array,
            d4: jax.Array,
            ds4: jax.Array,
        ) -> jax.Array:
            return mlp(x, gu4, gus4, d4, ds4, block=block, max_rows=rows)

        op = pallas.jax_op(
            f"pallas::minimax_m3_nvfp4_dense_gated_mlp_b{block}_r{rows}", fn
        )
        op.register_fake(
            lambda x, gu8, gus8, gu4, gus4, d8, ds8, d4, ds4: torch.empty(
                (*x.shape[:-1], ds4.shape[-1]), dtype=torch.bfloat16, device=x.device
            )
        )
        _OPS[key] = op
    return _OPS[key]


def mlp_op(block: int, rows: int):
    key = ("mlp", block, rows)
    if key not in _OPS:
        op = pallas.jax_op(
            f"pallas::minimax_m3_nvfp4_dense_mlp_b{block}_r{rows}",
            functools.partial(mlp, block=block, max_rows=rows),
        )
        op.register_fake(
            lambda x, w1, s1, w2, s2: torch.empty(
                (*x.shape[:-1], s2.shape[-1]), dtype=torch.bfloat16, device=x.device
            )
        )
        _OPS[key] = op
    return _OPS[key]


def groups_of(prefix: str, out_features: int) -> int:
    """gate_up_proj's slice count (0 for a plain [K, N] linear)."""
    if not prefix.endswith("gate_up_proj"):
        return 0
    fs = out_features // 2
    return fs // dense.pick_fsp(fs)


def index_split(layer: torch.nn.Module) -> int:
    """qkv_proj ``[q | k | v | index_q | index_k]`` with `INDEX_E4M3`: the number of
    leading fp4 columns (q | k | v); 0 for every other linear (all fp4)."""
    widths = getattr(layer, "logical_widths", None)
    prefix = getattr(layer, "prefix", "")
    if not INDEX_E4M3 or not prefix.endswith("qkv_proj") or not widths:
        return 0
    if len(widths) != 5:
        raise ValueError(f"nvfp4_dense: {prefix} widths {widths} are not q|k|v|iq|ik")
    return int(sum(widths[:3]))


def prepare_linear(layer: torch.nn.Module, block: int, keep: bool = False) -> None:
    """process_weights_after_loading of an fp4 linear: replace the MXFP8 weight / scale
    parameters by the fp4 weight and f32 scale buffers (`quantize_mxfp8`) and build the
    ops its forward calls. ``keep`` (row-gated): leave the MXFP8 parameters for the
    caller's e4m3 processing and register the fp4 ones as GATED_WEIGHT / GATED_SCALE."""
    prefix = getattr(layer, "prefix", "")
    n, k = layer.weight.shape
    if k % block:
        raise ValueError(
            f"nvfp4_dense: {prefix} K={k} is not a multiple of block {block}"
        )
    check_layout(layer, block)
    groups = groups_of(prefix, n)
    fp4_cols = index_split(layer)
    if fp4_cols:
        w, s, w8, s8 = _quantize_split_op(block, fp4_cols)(
            layer.weight.data, layer.weight_scale.data
        )
    else:
        w, s = _quantize_op(block, groups)(layer.weight.data, layer.weight_scale.data)
    if keep:
        layer.register_buffer(GATED_WEIGHT, w, persistent=False)
        layer.register_buffer(GATED_SCALE, s, persistent=False)
    else:
        del layer.weight
        del layer.weight_scale
        layer.register_buffer("weight", w, persistent=False)
        layer.register_buffer("weight_scale", s, persistent=False)
    synced = [w, s]
    if fp4_cols:
        layer.register_buffer(INDEX_WEIGHT, w8, persistent=False)
        layer.register_buffer(INDEX_SCALE, s8, persistent=False)
        synced += [w8, s8]
    layer.__dict__[ATTR] = block
    if w.device.type == "tpu":
        synchronize_tensors(synced)
    rows = max_rows()
    linear_op(block, rows)
    linear_split_op(block, rows)
    mlp_op(block, rows)
    if keep:
        from vllm_torchtpu.models.minimax_m3.experimental import quant

        layer.__dict__[GATED_OP] = gated_linear_op(
            block, rows, row_gate(), quant.e4m3_bucket_fn(layer), bool(fp4_cols)
        )
        gated_mlp_op(block, rows)
    if keep:
        logger.info_once(
            "nvfp4_dense: target linears %s on fp4 weights (block %d) for buckets "
            "of <= %d rows; the e4m3 weights are kept for larger buckets (and for "
            "any reader of the e4m3 weight outside the linear / MLP forward).",
            ",".join(linears()),
            block,
            row_gate(),
        )
    else:
        logger.info_once(
            "nvfp4_dense: target linears %s on fp4 weights (block %d, decode "
            "kernels up to %d rows); the e4m3-weight paths (fp8_split*, fp8_cast, "
            "fp8_w8a8, shared_in_combine, mega_moe, fused_residual_ar on qkv/o) "
            "are off for those linears.",
            ",".join(linears()),
            block,
            rows,
        )
    logger.debug(
        "nvfp4_dense: %s [%d, %d] -> fp4 %s groups=%d",
        prefix,
        n,
        k,
        tuple(s.shape),
        groups,
    )


def is_fp4(layer: torch.nn.Module) -> bool:
    return ATTR in layer.__dict__


def fp4_tensors(layer: torch.nn.Module) -> tuple[torch.Tensor, torch.Tensor]:
    """The fp4 weight and f32 scale of an fp4 linear (row-gated or not)."""
    w = layer._buffers.get(GATED_WEIGHT)
    if w is not None:
        return w, layer._buffers[GATED_SCALE]
    return layer.weight, layer.weight_scale


def applies(layer: torch.nn.Module, x: torch.Tensor) -> bool:
    """``layer``'s input goes through `apply_linear` (fp4, or row-gated: the gated op,
    which picks fp4 or e4m3 per bucket inside)."""
    return is_fp4(layer) and (
        GATED_WEIGHT not in layer._buffers or x.dtype != torch.float8_e4m3fn
    )


def apply_linear(layer: torch.nn.Module, x: torch.Tensor) -> torch.Tensor:
    if x.dtype != torch.bfloat16:
        x = x.to(torch.bfloat16)
    block = layer.__dict__[ATTR]
    w, s = fp4_tensors(layer)
    w8 = layer._buffers.get(INDEX_WEIGHT)
    gated = layer.__dict__.get(GATED_OP)
    if gated is not None:
        idx = () if w8 is None else (w8, layer._buffers[INDEX_SCALE])
        return gated(x, layer.weight, layer.weight_scale, w, s, *idx)
    if w8 is not None:
        return linear_split_op(block, max_rows())(
            x, w, s, w8, layer._buffers[INDEX_SCALE]
        )
    return linear_op(block, max_rows())(x, w, s)


def mlp_forward(mlp_module: torch.nn.Module, x) -> torch.Tensor | None:
    """MiniMaxM3MLP.forward through `mlp` (fused kernel) when both linears are fp4 with
    the same block, the input is a bf16 tensor and the activation is the kernel's
    SwiGLU-OAI; else None (the module's own path, which runs each fp4 linear through
    `apply_linear`). Reduces like down_proj would."""
    gate_up, down = mlp_module.gate_up_proj, mlp_module.down_proj
    block = gate_up.__dict__.get(ATTR)
    if block is None or down.__dict__.get(ATTR) != block:
        return None
    if not isinstance(x, torch.Tensor) or x.dtype != torch.bfloat16:
        return None
    gated = GATED_WEIGHT in gate_up._buffers
    if gated != (GATED_WEIGHT in down._buffers):
        return None
    if gated and not takes(math.prod(x.shape[:-1])):
        # Row-gated e4m3 bucket: the module's path, whose two gated linear ops read
        # (gu8, gus8, gu4, gus4, d8, ds8, d4, ds4) as gated_mlp_op does below.
        return None
    act = mlp_module.act_fn
    if (
        getattr(act, "alpha", None),
        getattr(act, "swiglu_limit", None),
        getattr(act, "beta", None),
    ) != _KERNEL_SWIGLU:
        return None
    if gated:
        out = gated_mlp_op(block, max_rows())(
            x,
            gate_up.weight,
            gate_up.weight_scale,
            *fp4_tensors(gate_up),
            down.weight,
            down.weight_scale,
            *fp4_tensors(down),
        )
    else:
        out = mlp_op(block, max_rows())(x, *fp4_tensors(gate_up), *fp4_tensors(down))
    if down.reduce_results and down.tp_size > 1:
        from vllm.distributed import tensor_model_parallel_all_reduce

        out = tensor_model_parallel_all_reduce(out)
    return out
