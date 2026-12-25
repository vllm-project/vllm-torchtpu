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
"""o_proj of a sequence-parallel MiniMax-M3 step on the rank's token shard.

The usual SP attention exit reduce-scatters o_proj's per-rank partial sums,
bf16 [T, hidden]. Here the attention output (bf16 [T, heads/TP x head_dim])
goes through an all-to-all instead, so each rank holds every head of its
token rows, and o_proj contracts the full input dim on those rows: the same
MXU work, 1/6 of the bytes over ICI (TPU_MINIMAX_M3_SP_A2A_OPROJ).

With the flag on, every path (decode too) runs on the rescaled weight
prepare() leaves: elements shifted into e4m3's subnormal range lose mantissa
bits, so decode outputs change slightly as well.
"""

import jax
import jax.numpy as jnp
import numpy as np
import torch
from jax.sharding import NamedSharding
from jax.sharding import PartitionSpec as P
from torch import nn
from torch.distributed import _functional_collectives as funcol
from torch_tpu._internal import pallas
from vllm.distributed import get_tp_group, tensor_model_parallel_all_gather
from vllm.model_executor.utils import replace_parameter

from vllm_torchtpu import envs
from vllm_torchtpu.distributed import pallas_all_reduce
from vllm_torchtpu.kernels.collectives import a2a_matmul_e4m3 as a2am
from vllm_torchtpu.layers.adapter.linear_common import WEIGHT_FLIPPED_ATTR
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.models.minimax_m3.kernels import msa_fp4, sp_quant_rows

logger = init_logger(__name__)

# Set on the o_proj modules whose quant method prepares the SP operands, and
# once prepared.
PREPARE_ATTR = "_minimax_m3_sp_o_proj"
PREPARED_ATTR = "_minimax_m3_sp_o_proj_prepared"
_FP8_MAX = 448.0


def mode() -> str:
    return envs.TPU_MINIMAX_M3_SP_A2A_OPROJ


def mark(o_proj: nn.Module) -> None:
    if mode() != "off":
        setattr(o_proj, PREPARE_ATTR, True)


def applies(o_proj: nn.Module) -> bool:
    """Whether this o_proj takes the all-to-all path: prepared after loading
    from an e4m3 [K/TP, N] weight with a per-channel scale, and the TP rank
    tensor it indexes blocks by is armed (else the reduce-scatter path runs
    on the prepared weight)."""
    if mode() == "off" or not getattr(o_proj, PREPARED_ATTR, False):
        return False
    return pallas_all_reduce.armed_rank(get_tp_group().ranks) is not None


def _all_gather_cpu(t: torch.Tensor) -> torch.Tensor:
    tp = get_tp_group()
    local = t.cpu().contiguous()
    seen = [torch.empty_like(local) for _ in range(tp.world_size)]
    torch.distributed.all_gather(seen, local, group=tp.cpu_group)
    return torch.stack(seen)


def prepare(o_proj: nn.Module) -> None:
    """After loading (collective over TP): rescale this rank's e4m3 shard
    onto the per-channel scale shared by all ranks (both are powers of two,
    so only elements pushed below e4m3's range change) and make it the
    weight every path uses. "replicate" keeps every rank's rescaled shard,
    rotated so this rank's comes first: the weight becomes [TP, K/TP, N],
    block j rank (rank + j) % TP's, and the plain path reads block 0.

    Every trace reads the same parameters (compilation/shape_variants.py
    hands buckets between the SP and the plain trace only then)."""
    if not (
        o_proj.weight.dtype == torch.float8_e4m3fn
        and getattr(o_proj, WEIGHT_FLIPPED_ATTR, False)
    ):
        return
    device = o_proj.weight.device
    scale = o_proj.weight_scale.data
    common = _all_gather_cpu(scale.float()).amax(dim=0)
    shift = (scale.float().cpu() / common).to(device)
    w = (o_proj.weight.data.float() * shift).to(torch.float8_e4m3fn)
    if mode() == "replicate":
        # gloo carries no 8-bit float: send the bytes as int32.
        w = _all_gather_cpu(w.cpu().view(torch.int32)).view(torch.float8_e4m3fn)
        w = torch.roll(w, -get_tp_group().rank_in_group, dims=0)
    else:
        # TPU_MINIMAX_M3_DCP_HEADS_FOLD_MAX_TOKENS: the DCP group's blocks, this
        # rank's first (a replicated weight holds them already).
        fold = _fold_group_weight(w)
        if fold is not None:
            w = torch.roll(fold, -(get_tp_group().rank_in_group % fold.shape[0]), dims=0)
    replace_parameter(o_proj, "weight", nn.Parameter(w.to(device), requires_grad=False))
    replace_parameter(
        o_proj,
        "weight_scale",
        nn.Parameter(common.to(scale.dtype).to(device), requires_grad=False),
    )
    setattr(o_proj, PREPARED_ATTR, True)


# TPU_MINIMAX_M3_DCP_HEADS_FOLD_MAX_TOKENS: o_proj's weight holds the rescaled
# e4m3 blocks of this rank's DCP group ([dcp, K/TP, N], block j member (dcp
# rank + j) % dcp; member d = TP rank group * dcp + d, the order the DCP
# attention gathers the group's query heads in), unless replicated. Every
# trace reads that one parameter: a separate buffer read by the folded trace
# only moved the subgraph's inputs, and shape_variants refused the bucket
# hand-over between the folded and the SP trace (served boot j-47046d58).


def _fold_group_weight(w: torch.Tensor) -> torch.Tensor | None:
    """The DCP group's blocks of the rescaled shards (collective over TP; at
    load), or None when the fold is off or there is no DCP group."""
    if not envs.TPU_MINIMAX_M3_DCP_HEADS_FOLD_MAX_TOKENS:
        return None
    from vllm_torchtpu.distributed.dcp import get_dcp_world_size

    dcp = get_dcp_world_size()
    if dcp <= 1:
        return None
    blocks = _all_gather_cpu(w.cpu().view(torch.int32)).view(torch.float8_e4m3fn)
    group = get_tp_group().rank_in_group // dcp
    fold = blocks[group * dcp : (group + 1) * dcp].contiguous()
    logger.info(
        "TPU_MINIMAX_M3_DCP_HEADS_FOLD_MAX_TOKENS=%d on: o_proj group weight %s "
        "(DCP group %d of TP ranks %d..%d)",
        envs.TPU_MINIMAX_M3_DCP_HEADS_FOLD_MAX_TOKENS,
        tuple(fold.shape),
        group,
        group * dcp,
        group * dcp + dcp - 1,
    )
    return fold


def fold_o_proj(
    o_proj: nn.Module, attn: torch.Tensor, dcp: int, dcp_rank: torch.Tensor
) -> torch.Tensor:
    """o_proj of a folded DCP decode step, summed over TP: ``attn`` bf16 [T,
    dcp * K/TP] is this rank's weighted partials of every head of its DCP group
    (the group's query heads in member order); contracts them with the group's
    o_proj blocks as e4m3 rows (power-of-two row scales, the SP e4m3 path), then
    the TP all-reduce sums the DCP ranks' partials and the TP ranks' heads.
    TPU_MINIMAX_M3_DCP_HEADS_FOLD_BF16: bf16 rows, no activation quantization."""
    from vllm.distributed import tensor_model_parallel_all_reduce

    rows, width = attn.shape
    heads = attn.view(rows, dcp, width // dcp).transpose(0, 1).contiguous()
    # Member d's block: (d - dcp rank) % blocks of the rotated weight (dcp
    # blocks, or a replicated weight's TP blocks: the group's around block 0).
    w = o_proj.weight
    order = torch.arange(dcp, dtype=torch.int32, device=w.device) - dcp_rank.view(1)
    weight = torch.index_select(w, 0, torch.remainder(order, w.shape[0]))
    if envs.TPU_MINIMAX_M3_DCP_HEADS_FOLD_BF16:
        out = _o_proj_bf16_op(heads, weight, o_proj.weight_scale)
    else:
        q, r = _quantize_op(heads)
        out = _o_proj_e4m3_op(q, r, weight, o_proj.weight_scale)
    return tensor_model_parallel_all_reduce(out)


def _rank() -> torch.Tensor:
    """This rank's TP index as a tensor (int32 [1, 1]), so every rank traces
    the same program."""
    rank = pallas_all_reduce.armed_rank(get_tp_group().ranks)
    if rank is None:
        raise RuntimeError(
            "TPU_MINIMAX_M3_SP_A2A_OPROJ reads rank-indexed blocks by the rank of the "
            "armed TP all-reduce (TPU_TP_PALLAS_ALL_REDUCE_MAX_BYTES), on a mesh in "
            "rank order"
        )
    return rank


def _rank_block(x: torch.Tensor) -> torch.Tensor:
    """Block ``rank`` of ``x``'s leading axis."""
    return torch.index_select(x, 0, _rank().view(1)).squeeze(0)


def _rotate_blocks(x: torch.Tensor) -> torch.Tensor:
    """x [TP, ...] by source rank -> block j is rank (rank + j) % TP's, the
    order of a replicated weight."""
    tp = x.shape[0]
    order = torch.arange(tp, dtype=torch.int32, device=x.device) + _rank().view(1)
    return torch.index_select(x, 0, torch.remainder(order, tp))


def _replicated(o_proj: nn.Module, tp: int) -> bool:
    """Whether o_proj's weight holds every rank's block ("replicate"), not
    only its own or its DCP group's (the heads fold)."""
    w = o_proj.weight
    return w.dim() == 3 and w.shape[0] == tp


def local_weight(o_proj: nn.Module) -> torch.Tensor:
    """This rank's e4m3 [K/TP, N] block of a prepared o_proj's weight."""
    w = o_proj.weight
    return w if w.dim() == 2 else w[0]


def local_rows(x: torch.Tensor) -> torch.Tensor:
    """This rank's row shard of x [T, ...] (the reduce-scatter's layout)."""
    tp = get_tp_group().world_size
    return _rank_block(x.view(tp, x.shape[0] // tp, *x.shape[1:]))


def _full_weight(o_proj: nn.Module, tp: int) -> torch.Tensor:
    """e4m3 [TP, K/TP, N]: every rank's rescaled block."""
    w = o_proj.weight
    if _replicated(o_proj, tp):
        return w
    w = tensor_model_parallel_all_gather(local_weight(o_proj), 0)
    return w.view(tp, -1, w.shape[-1])


def all_to_all_rows(x: torch.Tensor) -> torch.Tensor:
    """Row block ``d`` of ``x`` goes to TP rank ``d``; row block ``r`` of the
    result came from rank ``r``."""
    tp = get_tp_group()
    out = funcol.all_to_all_single(x.contiguous(), None, None, tp.device_group)
    if isinstance(out, funcol.AsyncCollectiveTensor):
        return funcol.wait_tensor(out)
    return out


def _quantize_rows_pow2(x: jax.Array) -> tuple[jax.Array, jax.Array]:
    """e4m3 rows of bf16 ``x`` and their power-of-two f32 scales.
    TPU_MINIMAX_M3_SP_QUANT_PALLAS runs it as one Pallas pass (same bits)."""
    mode = envs.TPU_MINIMAX_M3_SP_QUANT_PALLAS
    if mode != "off":
        if x.ndim == 2 and sp_quant_rows.block_rows(x.shape[0]) is not None:
            msa_fp4.k29_route(f"sp_quant_{mode}", True, x.shape)
            return sp_quant_rows.quantize_rows_pow2(x, mode=mode)
        msa_fp4.k29_route(f"sp_quant_{mode}", False, x.shape, "rows not tileable")
    return _quantize_rows_pow2_xla(x)


def _quantize_rows_pow2_xla(x: jax.Array) -> tuple[jax.Array, jax.Array]:
    """e4m3 rows of bf16 ``x`` and their f32 scales, each the least power of
    two >= amax / 448, derived from amax's f32 bits."""
    amax = jnp.max(jnp.abs(x.astype(jnp.float32)), axis=-1, keepdims=True)
    bits = jax.lax.bitcast_convert_type(jnp.maximum(amax, 1e-30), jnp.uint32)
    # 448 = 1.75 * 2**8: amax's exponent less 8, plus one above a 1.75 mantissa.
    e = (bits >> 23) - 8 + ((bits & 0x7FFFFF) > 0x600000)
    scale = jax.lax.bitcast_convert_type(e << 23, jnp.float32)
    inv = jax.lax.bitcast_convert_type((254 - e) << 23, jnp.float32)
    return (x.astype(jnp.float32) * inv).astype(jnp.float8_e4m3fn), scale


def _scale_rows(rows: int, k: int) -> int:
    """Rows of ``k`` bytes that carry ``rows`` f32 scales as four byte planes,
    padded so ``rows`` plus them is a multiple of 8."""
    planes = 4 * -(-rows // k)
    return -(-(rows + planes) // 8) * 8 - rows


def _quantize_packed(x: jax.Array) -> jax.Array:
    """bf16 x [TP, P, K] -> e4m3 [TP, P + S, K]: block d holds the rows bound
    for rank d, then byte planes of their exact power-of-two f32 scales, so one
    all-to-all carries rows and scales."""
    tp, p, k = x.shape
    q, scale = _quantize_rows_pow2_xla(x)
    bits = jax.lax.bitcast_convert_type(scale[..., 0], jnp.uint32)
    planes = jnp.stack(
        [((bits >> (8 * j)) & 0xFF).astype(jnp.uint8) for j in range(4)], -2
    )
    chunks = -(-p // k)
    planes = jnp.pad(planes, ((0, 0), (0, 0), (0, chunks * k - p)))
    planes = planes.reshape(tp, 4 * chunks, k)
    planes = jnp.pad(planes, ((0, 0), (0, _scale_rows(p, k) - 4 * chunks), (0, 0)))
    planes = jax.lax.bitcast_convert_type(planes, jnp.float8_e4m3fn)
    return jnp.concatenate([q, planes], axis=1)


def _unpack_scales(planes: jax.Array, rows: int) -> jax.Array:
    """f32 [E, rows, 1] scales from the scale rows of `_quantize_packed`."""
    e, _, k = planes.shape
    chunks = -(-rows // k)
    b = jax.lax.bitcast_convert_type(planes[:, : 4 * chunks], jnp.uint8)
    b = b.reshape(e, 4, chunks * k)[..., :rows].astype(jnp.uint32)
    bits = b[:, 0] | (b[:, 1] << 8) | (b[:, 2] << 16) | (b[:, 3] << 24)
    return jax.lax.bitcast_convert_type(bits, jnp.float32)[..., None]


def _o_proj_e4m3(q: jax.Array, r: jax.Array, w: jax.Array, s: jax.Array) -> jax.Array:
    """q e4m3 [E, T, I] with power-of-two row scales r [E, T, 1], every rank's
    heads of T rows; w e4m3 [E, I, N] with s [N]: bf16 [T, N]. The rows are
    shifted onto their largest scale (exact but for underflow), so one e4m3 x
    e4m3 dot contracts (E, I)."""
    top = jnp.max(r, axis=0)
    q = (q.astype(jnp.float32) * (r / top)).astype(jnp.float8_e4m3fn)
    acc = jax.lax.dot_general(
        q, w, (((0, 2), (0, 1)), ((), ())), preferred_element_type=jnp.float32
    )
    return (acc * top * s.astype(jnp.float32)[None, :]).astype(jnp.bfloat16)


def _o_proj_e4m3_packed(
    q: jax.Array, planes: jax.Array, w: jax.Array, s: jax.Array
) -> jax.Array:
    """`_o_proj_e4m3` on a received packed block: q e4m3 [E, T, I] and its
    scale rows ``planes`` [E, S, I] (`_quantize_packed`)."""
    return _o_proj_e4m3(q, _unpack_scales(planes, q.shape[1]), w, s)


def _o_proj_bf16(x: jax.Array, w: jax.Array, s: jax.Array) -> jax.Array:
    """x bf16 [E, T, I], every rank's heads of T rows; w e4m3 [E, I, N] with
    s [N]: bf16 [T, N] by one bf16 dot over (E, I), f32 accumulate
    (TPU_MINIMAX_M3_DCP_HEADS_FOLD_BF16)."""
    acc = jax.lax.dot_general(
        x.astype(jnp.bfloat16), w.astype(jnp.bfloat16), (((0, 2), (0, 1)), ((), ())),
        preferred_element_type=jnp.float32,
    )
    return (acc * s.astype(jnp.float32)[None, :]).astype(jnp.bfloat16)


# Built at import: torch_tpu cannot create a jax_op inside a traced forward.
_quantize_op = pallas.jax_op(
    "pallas::minimax_m3_sp_quantize_rows_pow2", _quantize_rows_pow2
)
_quantize_op.register_fake(
    lambda x: (
        x.new_empty(x.shape, dtype=torch.float8_e4m3fn),
        x.new_empty((*x.shape[:-1], 1), dtype=torch.float32),
    )
)
_o_proj_e4m3_op = pallas.jax_op("pallas::minimax_m3_sp_o_proj_e4m3", _o_proj_e4m3)
_o_proj_bf16_op = pallas.jax_op("pallas::minimax_m3_sp_o_proj_bf16", _o_proj_bf16)
_o_proj_bf16_op.register_fake(
    lambda x, w, s: x.new_empty((x.shape[1], w.shape[2]), dtype=torch.bfloat16)
)
_o_proj_e4m3_op.register_fake(
    lambda q, r, w, s: q.new_empty((q.shape[1], w.shape[2]), dtype=torch.bfloat16)
)
_quantize_packed_op = pallas.jax_op(
    "pallas::minimax_m3_sp_quantize_packed", _quantize_packed
)
_quantize_packed_op.register_fake(
    lambda x: x.new_empty(
        (x.shape[0], x.shape[1] + _scale_rows(x.shape[1], x.shape[2]), x.shape[2]),
        dtype=torch.float8_e4m3fn,
    )
)
_o_proj_e4m3_packed_op = pallas.jax_op(
    "pallas::minimax_m3_sp_o_proj_e4m3_packed", _o_proj_e4m3_packed
)
_o_proj_e4m3_packed_op.register_fake(
    lambda q, planes, w, s: q.new_empty((q.shape[1], w.shape[2]), dtype=torch.bfloat16)
)


def sp_o_proj(o_proj: nn.Module, attn: torch.Tensor, pieces: int = 1) -> torch.Tensor:
    """o_proj(attn) summed over TP, for this rank's row shard: ``attn`` is
    this rank's heads for all T rows, bf16 [T, K/TP]; returns [T/TP, N].
    TPU_MINIMAX_M3_SP_A2A_E4M3 sends the heads as e4m3 rows (power-of-two
    row scales) and contracts e4m3 x e4m3, one all-to-all and o_proj per
    row piece of the shard (``pieces``, TPU_MINIMAX_M3_SP_ATTN_PIECES), so a
    piece's o_proj can run while the next piece crosses (row-local: same
    bits as one piece); the bf16 path ignores ``pieces``. With one piece the
    scales cross inside the rows' all-to-all."""
    tp = get_tp_group().world_size
    rows, k = attn.shape
    w = _full_weight(o_proj, tp)
    if envs.TPU_MINIMAX_M3_SP_OPROJ_WEIGHT_TIE and not _replicated(o_proj, tp):
        # The gathered weight must land before the heads cross the
        # all-to-all (identity on the values).
        from vllm_torchtpu.layers.adapter.custom_ops.optimization_barrier_op import (
            optimization_barrier_pair,
        )

        attn, w = optimization_barrier_pair(attn, w)
    # A replicated weight starts at this rank's block: rotate the heads alike.
    order = _rotate_blocks if _replicated(o_proj, tp) else (lambda x: x)
    if envs.TPU_MINIMAX_M3_SP_A2A_E4M3:
        fused = _fused_op(o_proj, tp, rows, k) if pieces == 1 else None
        if fused is not None:
            x = attn.contiguous().view(tp, rows // tp, k)
            return fused(x, w, o_proj.weight_scale, _rank())
        q, r = _quantize_op(attn)
        a2a = (
            pallas_all_reduce.rows_all_to_all_op(get_tp_group().ranks)
            if envs.TPU_MINIMAX_M3_SP_A2A_PALLAS and pieces == 1
            else None
        )
        if a2a is not None and (rows // tp) % 128 == 0:
            op, rank = a2a
            per = rows // tp
            q, r = op(q.view(tp, per, k), r.view(tp, per // 128, 128), rank)
            q = order(q)
            r = order(r.reshape(tp, per, 1))
            return _o_proj_e4m3_op(q, r, w, o_proj.weight_scale)
        piece_rows = rows // (tp * pieces)
        if pieces == 1:
            x = _quantize_packed_op(attn.reshape(tp, piece_rows, k))
            x = order(all_to_all_rows(x.view(-1, k)).view(tp, -1, k))
            return _o_proj_e4m3_packed_op(
                x[:, :piece_rows], x[:, piece_rows:], w, o_proj.weight_scale
            )
        q, r = _quantize_op(attn)
        # Piece i: row block i of every destination's shard.
        q = q.view(tp, pieces, piece_rows, k)
        r = r.view(tp, pieces, piece_rows, 1)
        out = []
        for i in range(pieces):
            qi = order(all_to_all_rows(q[:, i].reshape(-1, k)).view(tp, piece_rows, k))
            ri = order(all_to_all_rows(r[:, i].reshape(-1, 1)).view(tp, piece_rows, 1))
            out.append(_o_proj_e4m3_op(qi, ri, w, o_proj.weight_scale))
        return torch.cat(out)
    heads = order(all_to_all_rows(attn).view(tp, rows // tp, k))
    weight = w.to(torch.bfloat16) * o_proj.weight_scale.to(torch.bfloat16)
    return torch.einsum("eti,eio->to", heads, weight)


# TPU_MINIMAX_M3_SP_OPROJ_FUSED: weight rotated (a replicated weight) -> op,
# built by `arm_fused` over the Pallas TP all-reduce's mesh.
_FUSED_OPS: dict[bool, object] = {}
# The kernel's tiling (1536-column weight tiles, 256-row products) and send
# rounds in flight.
_FUSED_TILES = dict(tn=1536, rc=256, nbuf=2)
_FUSED_DEPTH = 7


def _fused_fits(rows: int, k: int, cols: int) -> bool:
    return a2am.applies(rows, k, cols, quant=True, **_FUSED_TILES)


def _fused_op(o_proj: nn.Module, tp: int, rows: int, k: int):
    """The armed fused exchange + o_proj op for this weight order, when it
    tiles this step's rows per rank (else None: the all-to-all path)."""
    op = _FUSED_OPS.get(_replicated(o_proj, tp))
    if op is None or rows % tp:
        return None
    return op if _fused_fits(rows // tp, k, o_proj.weight.shape[-1]) else None


def _make_fused_op(mesh, order: np.ndarray, rotated: bool):
    axis = mesh.axis_names[0]
    specs = (P(axis),) * 4

    def body(x, w, w_scale, rank):
        return a2am.a2a_quant_matmul(
            x,
            w,
            w_scale,
            rank.reshape(-1)[0],
            order,
            rotated,
            depth=_FUSED_DEPTH,
            **_FUSED_TILES,
        )

    sharded = jax.shard_map(
        body, mesh=mesh, in_specs=specs, out_specs=P(axis), check_vma=False
    )
    # torch_tpu reads a jax_op's operand types from its annotations.
    A = jax.Array

    def fn(x: A, w: A, w_scale: A, rank: A) -> A:
        args = (x, w, w_scale, rank)
        return sharded(
            *(jax.device_put(a, NamedSharding(mesh, sp)) for a, sp in zip(args, specs))
        )

    # pyrefly: ignore[no-matching-overload]
    op = pallas.jax_op(
        f"pallas::minimax_m3_sp_a2a_o_proj_{'rot' if rotated else 'gather'}",
        fn,
        mesh=mesh,
        input_partition_specs=specs,
        output_partition_specs=P(axis),
    )
    op.register_fake(
        lambda x, w, w_scale, rank: x.new_empty(
            (x.shape[1], w.shape[-1]), dtype=torch.bfloat16
        )
    )
    return op


def _fused_selftest(
    op, rank: torch.Tensor, tp: int, k: int, cols: int, rotated: bool
) -> bool:
    """Whether one fused call on known blocks (every rank's, from one seed)
    gives the host's bits: rows of integers in [-16, 16] times a power of two
    (bf16, quantized to e4m3 without loss) times a sparse ternary e4m3
    weight, with power-of-two channel scales, sum exactly in f32 in any
    order, so the output must equal bf16 of the exact sum; a block paired with
    the wrong weight block, a misplaced row or a wrong scale does not."""
    me = int(rank.reshape(-1)[0].item())
    rows = 256
    gen = torch.Generator().manual_seed(131)
    # [source, destination, rows, k]: what each rank sends each rank.
    q = torch.randint(-16, 17, (tp, tp, rows, k), generator=gen).float()
    s = torch.exp2(torch.randint(-4, 1, (tp, tp, rows), generator=gen).float())
    w = torch.randint(-1, 2, (tp, k, cols), generator=gen).float()
    w = w * (torch.rand((tp, k, cols), generator=gen) < 0.1)
    ws = torch.exp2(torch.randint(-12, -6, (cols,), generator=gen).float())
    mine = torch.roll(w, -me, dims=0) if rotated else w
    device = rank.device
    out = op(
        (q[me] * s[me, :, :, None]).to(torch.bfloat16).to(device),
        mine.to(torch.float8_e4m3fn).to(device),
        ws.to(device),
        rank,
    )
    acc = sum(
        (q[t, me].double() * s[t, me, :, None].double()) @ w[t].double()
        for t in range(tp)
    )
    want = (acc * ws.double()).float().to(torch.bfloat16)
    # Values, not bit patterns: a sum that cancels to zero may carry either sign.
    return bool(torch.equal(out.cpu(), want))


def arm_fused(model: nn.Module) -> int:
    """Build the fused exchange + o_proj op (TPU_MINIMAX_M3_SP_OPROJ_FUSED)
    for the weight order of the model's prepared o_proj layers, after
    `pallas_all_reduce.arm`; returns how many layers can take it. Steps take
    it when their rows per rank tile (`a2a_matmul_e4m3.applies`), which the
    log line states."""
    if not (
        envs.TPU_MINIMAX_M3_SP_OPROJ_FUSED
        and envs.TPU_MINIMAX_M3_SP_A2A_E4M3
        and mode() != "off"
    ):
        return 0
    tp = get_tp_group()
    armed = pallas_all_reduce.armed_for(tp.ranks)
    layers = [m for m in model.modules() if getattr(m, PREPARED_ATTR, False)]
    if not layers or armed is None or not armed.rank_ordered or tp.world_size != 8:
        logger.warning(
            "TPU_MINIMAX_M3_SP_OPROJ_FUSED not armed: needs prepared e4m3 o_proj "
            "layers and the Pallas TP all-reduce armed on a rank-ordered 8-core mesh"
        )
        return 0
    order = a2am.order_table(pallas_all_reduce.chip_cores(armed.mesh))
    for o_proj in layers:
        rotated = _replicated(o_proj, tp.world_size)
        if rotated in _FUSED_OPS:
            continue
        k, cols = local_weight(o_proj).shape
        op = _make_fused_op(armed.mesh, order, rotated)
        exact = _fused_selftest(op, armed.rank, tp.world_size, k, cols, rotated)
        seen = [None] * tp.world_size
        torch.distributed.all_gather_object(seen, exact, group=tp.cpu_group)
        if not all(seen):
            raise RuntimeError(
                f"a2a_matmul_e4m3 [{k}, {cols}]: self-test not bit-exact on ranks "
                f"{[r for r, ok in enumerate(seen) if not ok]}"
            )
        _FUSED_OPS[rotated] = op
    k, cols = local_weight(layers[0]).shape
    logger.info(
        "TPU_MINIMAX_M3_SP_OPROJ_FUSED: SP o_proj exchange fused with the "
        "projection on %d layers (weight %s, %s), for steps of rows per rank "
        "%s; self-test bit-exact",
        len(layers),
        "replicated" if True in _FUSED_OPS else "gathered",
        (k, cols),
        [r for r in range(128, 8193, 128) if _fused_fits(r, k, cols)],
    )
    return len(layers)
