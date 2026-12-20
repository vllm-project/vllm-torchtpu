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
from vllm_torchtpu.layers.adapter.linear_common import WEIGHT_FLIPPED_ATTR
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.models.minimax_m3.kernels import (
    msa_fp4,
    sp_o_exchange,
    sp_quant_rows,
)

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
    w, common = _rescaled_to_common(o_proj)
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


def _rescaled_to_common(linear: nn.Module) -> tuple[torch.Tensor, torch.Tensor]:
    """(this rank's e4m3 shard rescaled onto the per-channel scale shared by
    all ranks, that scale on the CPU); collective over TP."""
    scale = linear.weight_scale.data
    common = _all_gather_cpu(scale.float()).amax(dim=0)
    shift = (scale.float().cpu() / common).to(linear.weight.device)
    return (linear.weight.data.float() * shift).to(torch.float8_e4m3fn), common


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
    """This rank's e4m3 [K/TP, N] block of a prepared o_proj's weight (of any
    e4m3 linear whose weight is replicated as rotated [TP, K, N] blocks,
    `replicate_columns`)."""
    w = o_proj.weight
    return w if w.dim() == 2 else w[0]


def local_scale(linear: nn.Module) -> torch.Tensor:
    """The per-channel scale of `local_weight`'s block: a column-replicated
    linear's scale is rotated [TP, N] blocks (`replicate_columns`)."""
    s = linear.weight_scale
    return s if s.dim() == 1 else s[0]


def replicate_columns(linear: nn.Module) -> None:
    """After loading (collective over TP): a column-parallel e4m3 linear's
    weight [K, N/TP] and scale [N/TP] become every rank's, rotated so this
    rank's block comes first ([TP, K, N/TP], [TP, N/TP]); its own paths read
    block 0 (`local_weight`, `local_scale`). Same values."""
    device = linear.weight.device
    tp = get_tp_group()
    # gloo carries no 8-bit float: send the bytes as int32.
    w = _all_gather_cpu(linear.weight.data.cpu().view(torch.int32))
    w = torch.roll(w.view(torch.float8_e4m3fn), -tp.rank_in_group, dims=0)
    scale = linear.weight_scale.data
    s = torch.roll(_all_gather_cpu(scale.float()), -tp.rank_in_group, dims=0)
    replace_parameter(linear, "weight", nn.Parameter(w.to(device), requires_grad=False))
    replace_parameter(
        linear,
        "weight_scale",
        nn.Parameter(s.to(scale.dtype).to(device), requires_grad=False),
    )


def replicate_rows(linear: nn.Module) -> None:
    """After loading (collective over TP): a row-parallel e4m3 linear's
    weight [K/TP, N], rescaled onto the per-channel scale shared by all ranks
    as `prepare` does, becomes every rank's ([TP, K/TP, N], this rank's block
    first); its own paths read block 0 (`local_weight`)."""
    device = linear.weight.device
    scale = linear.weight_scale.data
    w, common = _rescaled_to_common(linear)
    w = _all_gather_cpu(w.cpu().view(torch.int32)).view(torch.float8_e4m3fn)
    w = torch.roll(w, -get_tp_group().rank_in_group, dims=0)
    replace_parameter(linear, "weight", nn.Parameter(w.to(device), requires_grad=False))
    replace_parameter(
        linear,
        "weight_scale",
        nn.Parameter(common.to(scale.dtype).to(device), requires_grad=False),
    )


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


# `_quantize_rows_pow2` and `_quantize_rows_pow2_amax` are `_quantize_rows`
# with the fixed, annotated signatures their jax_ops read their operands from.


def _quantize_rows_pow2(x: jax.Array) -> tuple[jax.Array, jax.Array]:
    """e4m3 rows of bf16 ``x`` and their power-of-two f32 scales.
    TPU_MINIMAX_M3_SP_QUANT_PALLAS runs it as one Pallas pass (same bits)."""
    return _quantize_rows(x)


def _quantize_rows_pow2_amax(
    x: jax.Array, amax: jax.Array
) -> tuple[jax.Array, jax.Array]:
    """`_quantize_rows_pow2` of rows whose max |x| is ``amax`` (f32,
    `sp_quant_rows.amax_shape`): the Pallas forms take it in place of their
    amax pass."""
    return _quantize_rows(x, amax)


def _quantize_rows(
    x: jax.Array, amax: jax.Array | None = None
) -> tuple[jax.Array, jax.Array]:
    mode = envs.TPU_MINIMAX_M3_SP_QUANT_PALLAS
    if mode != "off":
        if x.ndim == 2 and sp_quant_rows.block_rows(x.shape[0]) is not None:
            msa_fp4.k29_route(f"sp_quant_{mode}", True, x.shape)
            return sp_quant_rows.quantize_rows_pow2(x, amax, mode=mode)
        msa_fp4.k29_route(f"sp_quant_{mode}", False, x.shape, "rows not tileable")
    return _quantize_rows_pow2_xla(x)


def _quantize_rows_pow2_xla(x: jax.Array) -> tuple[jax.Array, jax.Array]:
    amax = jnp.max(jnp.abs(x.astype(jnp.float32)), axis=-1, keepdims=True)
    scale = jnp.exp2(jnp.ceil(jnp.log2(jnp.maximum(amax, 1e-30) / _FP8_MAX)))
    return (x.astype(jnp.float32) / scale).astype(jnp.float8_e4m3fn), scale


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


def _o_proj_e4m3_rotated(
    q: jax.Array, r: jax.Array, rank: jax.Array, w: jax.Array, s: jax.Array
) -> jax.Array:
    """`_o_proj_e4m3` of the all-to-all's blocks in source-rank order, for a
    replicated weight (block j is rank (rank + j) % TP's). Where the rows
    tile, one Pallas pass rotates and rescales them (the same bits as the
    gather + `_o_proj_e4m3`'s rescale, without XLA's gather and its spill)."""
    if sp_quant_rows.rescale_rotated_tile(q.shape[1], q.shape[2]) is None:
        msa_fp4.k29_route("sp_rescale_rotated", False, q.shape, "rows not tileable")
        blocks = q.shape[0]
        order = (jnp.arange(blocks, dtype=jnp.int32) + jnp.reshape(rank, ())) % blocks
        return _o_proj_e4m3(q[order], r[order], w, s)
    msa_fp4.k29_route("sp_rescale_rotated", True, q.shape)
    top = jnp.max(r, axis=0)
    q = sp_quant_rows.rescale_rotated(q, r, rank)
    acc = jax.lax.dot_general(
        q, w, (((0, 2), (0, 1)), ((), ())), preferred_element_type=jnp.float32
    )
    return (acc * top * s.astype(jnp.float32)[None, :]).astype(jnp.bfloat16)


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
_quantize_amax_op = pallas.jax_op(
    "pallas::minimax_m3_sp_quantize_rows_pow2_amax", _quantize_rows_pow2_amax
)
_quantize_amax_op.register_fake(
    lambda x, amax: (
        x.new_empty(x.shape, dtype=torch.float8_e4m3fn),
        x.new_empty((*x.shape[:-1], 1), dtype=torch.float32),
    )
)
_o_proj_e4m3_op = pallas.jax_op("pallas::minimax_m3_sp_o_proj_e4m3", _o_proj_e4m3)
_o_proj_e4m3_rotated_op = pallas.jax_op(
    "pallas::minimax_m3_sp_o_proj_e4m3_rotated", _o_proj_e4m3_rotated
)
_o_proj_bf16_op = pallas.jax_op("pallas::minimax_m3_sp_o_proj_bf16", _o_proj_bf16)
_o_proj_bf16_op.register_fake(
    lambda x, w, s: x.new_empty((x.shape[1], w.shape[2]), dtype=torch.bfloat16)
)
_o_proj_e4m3_op.register_fake(
    lambda q, r, w, s: q.new_empty((q.shape[1], w.shape[2]), dtype=torch.bfloat16)
)
_o_proj_e4m3_rotated_op.register_fake(
    lambda q, r, rank, w, s: q.new_empty((q.shape[1], w.shape[2]), dtype=torch.bfloat16)
)


def _scale_table(reps: jax.Array) -> jax.Array:
    return sp_quant_rows.scale_table(reps)


_scale_table_op = pallas.jax_op("pallas::minimax_m3_sp_scale_table", _scale_table)
_scale_table_op.register_fake(
    lambda reps: reps.new_empty(sp_quant_rows.SCALE_TABLE_SHAPE, dtype=torch.float32)
)


# TPU_MINIMAX_M3_SP_OPROJ_EXCHANGE_MIN_TOKENS: the torch op of
# `sp_o_exchange.exchange_o_proj` over the armed TP all-reduce's mesh
# (`arm_exchange`, outside a traced forward), or None; and its form that takes
# the rows' amax (`sp_o_proj`'s ``row_amax``).
_EXCHANGE_OP = None
_EXCHANGE_AMAX_OP = None


def arm_exchange() -> bool:
    """Build the exchange op (TPU_MINIMAX_M3_SP_OPROJ_EXCHANGE_MIN_TOKENS) over
    the Pallas TP all-reduce's mesh, after `pallas_all_reduce.arm`; returns
    whether it did. Its kernel addresses peers by mesh index = TP rank, so it
    needs the rank-ordered mesh `applies` already requires."""
    global _EXCHANGE_OP, _EXCHANGE_AMAX_OP
    if not (
        envs.TPU_MINIMAX_M3_SP_OPROJ_EXCHANGE_MIN_TOKENS
        and mode() == "replicate"
        and envs.TPU_MINIMAX_M3_SP_A2A_E4M3
    ):
        return False
    armed = pallas_all_reduce.armed_for(get_tp_group().ranks)
    if armed is None or not armed.rank_ordered:
        logger.info(
            "TPU_MINIMAX_M3_SP_OPROJ_EXCHANGE_MIN_TOKENS not armed: the Pallas TP "
            "all-reduce is not armed on a rank-ordered mesh"
        )
        return False
    mesh = armed.mesh
    axis = mesh.axis_names[0]
    tp = int(mesh.size)
    # XLA's scales as this device computes them, which the kernel looks a
    # given amax's up in.
    reps = torch.from_numpy(sp_quant_rows.scale_table_input()).to(_rank().device)
    table = _scale_table_op(reps).cpu().numpy()

    def body(attn, rank, w, s, amax=None):
        rows = attn.shape[0] // tp
        scale_table = None
        if _exchange_quantizes(attn.shape[0], w.shape[1], w.shape[2], tp):
            # The kernel quantizes the rows as it sends them ("2k" bits).
            msa_fp4.k29_route("sp_quant_in_exchange", True, attn.shape)
            if amax is None:
                q_scale = sp_quant_rows.row_scales_pow2(attn).reshape(tp, rows, 1)
            else:
                # The rows' (bf16-valued) amax: the kernel looks the scales up.
                q_scale = amax.reshape(tp, rows)
                scale_table = jnp.asarray(table)
            q = attn.reshape(tp, rows, attn.shape[1])
            # The kernel also exchanges the scales (no all-to-all of them).
            r = None
        else:
            q, r = _quantize_rows(attn, amax)
            q_scale = None
            q = q.reshape(tp, rows, attn.shape[1])
            r = jax.lax.all_to_all(r.reshape(tp, rows, 1), axis, 0, 0)
        return sp_o_exchange.exchange_o_proj(
            q, r, rank, w, s, axis=axis, q_scale=q_scale, scale_table=scale_table
        )

    def over_mesh(fn, n):
        specs = (P(axis),) * n
        sharded = jax.shard_map(
            fn, mesh=mesh, in_specs=specs, out_specs=P(axis), check_vma=False
        )

        def call(*args):
            return sharded(
                *(
                    jax.device_put(a, NamedSharding(mesh, sp))
                    for a, sp in zip(args, specs)
                )
            )

        return call, specs

    plain, plain_specs = over_mesh(body, 4)
    given, given_specs = over_mesh(
        lambda attn, amax, rank, w, s: body(attn, rank, w, s, amax), 5
    )

    # torch_tpu reads a jax_op's operand types from its annotations.
    A = jax.Array

    def fn(attn: A, rank: A, w: A, s: A) -> A:
        return plain(attn, rank, w, s)

    def fn_amax(attn: A, amax: A, rank: A, w: A, s: A) -> A:
        return given(attn, amax, rank, w, s)

    def fake(attn, *args):
        w = args[-2]
        return attn.new_empty((attn.shape[0] // tp, w.shape[-1]), dtype=torch.bfloat16)

    ops = []
    for name, f, specs in (
        ("pallas::minimax_m3_sp_o_exchange", fn, plain_specs),
        ("pallas::minimax_m3_sp_o_exchange_amax", fn_amax, given_specs),
    ):
        # pyrefly: ignore[no-matching-overload]
        op = pallas.jax_op(
            name,
            f,
            mesh=mesh,
            input_partition_specs=specs,
            output_partition_specs=P(axis),
        )
        op.register_fake(fake)
        ops.append(op)
    _EXCHANGE_OP, _EXCHANGE_AMAX_OP = ops
    logger.info(
        "TPU_MINIMAX_M3_SP_OPROJ_EXCHANGE_MIN_TOKENS=%d: SP o_proj runs over the "
        "row exchange kernel",
        envs.TPU_MINIMAX_M3_SP_OPROJ_EXCHANGE_MIN_TOKENS,
    )
    return True


def _exchange_quantizes(rows: int, k: int, n: int, tp: int) -> bool:
    """Whether the exchange kernel quantizes a step's ``rows`` bf16 rows
    itself (TPU_MINIMAX_M3_SP_OPROJ_EXCHANGE_QUANT): only for the "2k" row
    quantization, whose bits it reproduces, and where its VMEM fits."""
    return (
        envs.TPU_MINIMAX_M3_SP_OPROJ_EXCHANGE_QUANT
        and envs.TPU_MINIMAX_M3_SP_QUANT_PALLAS == "2k"
        and sp_quant_rows.block_rows(rows) is not None
        and sp_o_exchange.supported(rows // tp, k, n, tp, quantize=True)
    )


def _exchange_takes(rows: int, w: torch.Tensor, tp: int) -> bool:
    """Whether an e4m3 step of ``rows`` tokens with the replicated weight
    ``w`` ([TP, K/TP, N]) runs the exchange kernel."""
    return (
        _EXCHANGE_OP is not None
        and rows >= envs.TPU_MINIMAX_M3_SP_OPROJ_EXCHANGE_MIN_TOKENS
        and rows % tp == 0
        and sp_o_exchange.supported(rows // tp, w.shape[1], w.shape[2], tp)
    )


def sp_o_proj(
    o_proj: nn.Module,
    attn: torch.Tensor,
    pieces: int = 1,
    row_amax: torch.Tensor | None = None,
) -> torch.Tensor:
    """o_proj(attn) summed over TP, for this rank's row shard: ``attn`` is
    this rank's heads for all T rows, bf16 [T, K/TP]; returns [T/TP, N].
    ``row_amax`` (f32 `sp_quant_rows.amax_shape`, or None): each row's max
    |attn|, computed with the attention output (the exchange kernel's row
    scales start from it).
    TPU_MINIMAX_M3_SP_A2A_E4M3 sends the heads as e4m3 rows (power-of-two
    row scales) and contracts e4m3 x e4m3, one all-to-all and o_proj per
    row piece of the shard (``pieces``, TPU_MINIMAX_M3_SP_ATTN_PIECES), so a
    piece's o_proj can run while the next piece crosses (row-local: same
    bits as one piece); the bf16 path ignores ``pieces``."""
    tp = get_tp_group().world_size
    rows, k = attn.shape
    w = _full_weight(o_proj, tp)
    # A replicated weight starts at this rank's block: rotate the heads alike.
    order = _rotate_blocks if _replicated(o_proj, tp) else (lambda x: x)
    if envs.TPU_MINIMAX_M3_SP_A2A_E4M3:
        if pieces == 1 and _replicated(o_proj, tp) and _exchange_takes(rows, w, tp):
            if row_amax is None:
                return _EXCHANGE_OP(attn, _rank(), w, o_proj.weight_scale)
            return _EXCHANGE_AMAX_OP(attn, row_amax, _rank(), w, o_proj.weight_scale)
        if row_amax is None:
            q, r = _quantize_op(attn)
        else:
            q, r = _quantize_amax_op(attn, row_amax)
        if pieces == 1:
            q = all_to_all_rows(q).view(tp, rows // tp, k)
            r = all_to_all_rows(r).view(tp, rows // tp, 1)
            # The weight is the op's first reader of o_proj's parameters, as in
            # the plain trace (placeholders follow first use; shape_variants
            # compares).
            if _replicated(o_proj, tp):
                return _o_proj_e4m3_rotated_op(q, r, _rank(), w, o_proj.weight_scale)
            return _o_proj_e4m3_op(q, r, w, o_proj.weight_scale)
        # Piece i: row block i of every destination's shard.
        q = q.view(tp, pieces, -1, k)
        r = r.view(tp, pieces, -1, 1)
        out = []
        for i in range(pieces):
            qi, ri = q[:, i], r[:, i]
            piece_rows = qi.shape[1]
            qi = order(all_to_all_rows(qi.reshape(-1, k)).view(tp, piece_rows, k))
            ri = order(all_to_all_rows(ri.reshape(-1, 1)).view(tp, piece_rows, 1))
            out.append(_o_proj_e4m3_op(qi, ri, w, o_proj.weight_scale))
        return torch.cat(out)
    heads = order(all_to_all_rows(attn).view(tp, rows // tp, k))
    weight = w.to(torch.bfloat16) * o_proj.weight_scale.to(torch.bfloat16)
    return torch.einsum("eti,eio->to", heads, weight)
