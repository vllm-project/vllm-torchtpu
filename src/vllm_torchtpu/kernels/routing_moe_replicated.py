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
"""Routing MoE for replicated tokens, its dispatch metadata in one kernel.

tokamax's routing MoE derives routing_gmm's row order with a stable XLA sort
of the flattened top-k ids and a one-hot sum for the group sizes, and the
output reduction packs its per-token weight records with a dozen more XLA ops.
At decode sizes (hundreds of picks) each of those ops costs more in fixed
overhead than in work. `dispatch_metadata` computes the same arrays in one
kernel, as a counting sort: a pick's position is its expert's start (the
exclusive prefix of the group sizes) plus the picks of that expert before it
in flattened order, and the row -> pick map is a select-sum over the picks.
`_output_reduce` then sums each of the rank's tokens' rows with tokamax's own
per-token reduction, without the 16-token padding of tokamax's kernel.
"""

import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from tokamax._src.ops.experimental.routing_moe.combine import (
    config as tk_combine_config,
)
from tokamax._src.ops.experimental.routing_moe.combine import kernel as tk_combine
from tokamax._src.ops.experimental.routing_moe.combine import plan as tk_combine_plan
from tokamax._src.ops.experimental.routing_moe.combine import spec as tk_combine_spec
from tokamax._src.ops.experimental.routing_moe.common import arg as tk_arg
from tokamax._src.ops.experimental.routing_moe.common import (
    extended_tpu_info,
    layout_util,
)
from tokamax._src.ops.experimental.routing_moe.common import spec as tk_spec
from tokamax._src.ops.experimental.routing_moe.gmm import kernel as tk_gmm
from tokamax._src.ops.experimental.routing_moe.layer import config as tk_config
from tokamax._src.ops.experimental.routing_moe.layer import plan as tk_plan
from tokamax._src.ops.experimental.routing_moe.layer import spec as tk_moe_spec
from tokamax._src.ops.experimental.routing_moe.pack import kernel as tk_pack

from vllm_torchtpu.kernels.collectives import staged_tp32

LANES = 128
# MXU operands above 256 are split in base-256 digits to stay exact in bf16.
_DIGIT = 256


# Lane tiles of experts `_exclusive_prefix` stacks on one vreg's sublanes.
_MAX_EXPERT_TILES = 8
# Bounds the kernel's [tokens, tokens] and [tokens, experts] temporaries.
_MAX_TOKENS = 256


def supported(num_tokens: int, topk: int, num_experts: int, ep_size: int) -> bool:
    """Shapes `dispatch_metadata` and `routing_moe` handle.

    Picks fill whole lane tiles, and there are at least as many picks as
    experts: below that routing_gmm walks only the experts with rows and
    reads the sorted rows' experts, which this kernel does not produce. The
    experts (and the skip id) fit `_MAX_EXPERT_TILES` lane tiles, and each
    rank's weight records fit one lane row.
    """
    picks = num_tokens * topk
    tokens_per_rank, rest = divmod(num_tokens, ep_size)
    return (
        rest == 0
        and picks % LANES == 0
        and num_experts <= picks <= 2560
        and num_tokens <= _MAX_TOKENS
        and pl.cdiv(num_experts + 1, LANES) <= _MAX_EXPERT_TILES
        and tokens_per_rank * (topk + 2) <= LANES
    )


def _f32_floordiv(x: jax.Array, d: int) -> jax.Array:
    """floor(x / d) for small non-negative ints held as f32 (exact)."""
    return jnp.floor((x + 0.5) * (1.0 / d))


def _bf16_bits(u: jax.Array) -> jax.Array:
    """bf16 bit pattern (round to nearest even) of finite f32 bits u, as i32."""
    lsb = jax.lax.shift_right_logical(u, 16) & 1
    return jax.lax.shift_right_logical(u + 0x7FFF + lsb, 16) & 0xFFFF


def _exclusive_prefix(sizes: jax.Array) -> jax.Array:
    """Exclusive prefix sum of a [1, n * 128] row of counts below 2^16."""
    f32, bf16 = jnp.float32, jnp.bfloat16
    tiles = sizes.shape[1] // LANES
    # Lane tile r of the counts on sublane r (low digit) and 8 + r (high).
    sub = jax.lax.broadcasted_iota(jnp.int32, (16, LANES), 0)
    hi = _f32_floordiv(sizes, _DIGIT)
    lo = sizes - _DIGIT * hi
    stacked = jnp.zeros((16, LANES), f32)
    for r in range(tiles):
        lanes = slice(r * LANES, (r + 1) * LANES)
        stacked = jnp.where(sub == r, lo[:, lanes], stacked)
        stacked = jnp.where(sub == 8 + r, hi[:, lanes], stacked)
    row = jax.lax.broadcasted_iota(jnp.int32, (LANES, LANES), 0)
    col = jax.lax.broadcasted_iota(jnp.int32, (LANES, LANES), 1)
    within = jnp.dot(
        stacked.astype(bf16), (row < col).astype(bf16), preferred_element_type=f32
    )
    within = within[0:8] + _DIGIT * within[8:16]  # [8, 128] in-tile prefix
    out, carry = [], jnp.zeros((1, 1), f32)
    for r in range(tiles):
        out.append(within[r : r + 1] + carry)
        lanes = slice(r * LANES, (r + 1) * LANES)
        carry = carry + jnp.sum(sizes[:, lanes], axis=1, keepdims=True)
    return jnp.concatenate(out, axis=1)


def _kernel(
    shard_ref,
    ids_ref,
    w_ref,
    group_sizes_ref,
    scatter_ref,
    gather_ref,
    records_ref,
    *,
    num_experts: int,
    tokens_per_rank: int,
):
    num_tokens, topk = ids_ref.shape
    picks = num_tokens * topk
    expert_lanes = pl.cdiv(num_experts + 1, LANES) * LANES
    f32, bf16 = jnp.float32, jnp.bfloat16

    w = w_ref[...].astype(f32)
    # A zero weight routes the pick to the skip id `num_experts`.
    key = jnp.where(w == 0, num_experts, ids_ref[...])

    # onehot(k)[t, e] = (token t's k-th pick is expert e).
    expert = jax.lax.broadcasted_iota(jnp.int32, (num_tokens, expert_lanes), 1)

    def onehot(k):
        return (key[:, k : k + 1] == expert).astype(f32)

    per_token = functools.reduce(jnp.add, [onehot(k) for k in range(topk)])
    sizes = jnp.sum(per_token, axis=0, keepdims=True)  # [1, E]
    starts = _exclusive_prefix(sizes)

    # Picks of each expert in earlier tokens: a strictly lower-triangular
    # matmul over tokens (per_token counts stay below 256: top-k <= 255).
    row_t = jax.lax.broadcasted_iota(jnp.int32, (num_tokens, num_tokens), 0)
    col_t = jax.lax.broadcasted_iota(jnp.int32, (num_tokens, num_tokens), 1)
    earlier_tokens = jnp.dot(
        (col_t < row_t).astype(bf16),
        per_token.astype(bf16),
        preferred_element_type=f32,
    )
    # cur[t, e]: position of token t's next pick of expert e. Within a token
    # picks follow top-k order, which is the flattened order.
    cur = earlier_tokens + starts
    pos = []
    for k in range(topk):
        hot = onehot(k)
        pos.append(jnp.sum(hot * cur, axis=1, keepdims=True))  # [T, 1]
        cur = cur + hot

    # Row -> pick: row p takes the flattened index of the pick at position p.
    token = jax.lax.broadcasted_iota(jnp.int32, (num_tokens, LANES), 0).astype(f32)
    lane = jax.lax.broadcasted_iota(jnp.int32, (num_tokens, LANES), 1).astype(f32)
    for r in range(picks // LANES):
        row = jnp.zeros((num_tokens, LANES), f32)
        for k in range(topk):
            row = row + jnp.where(pos[k] == lane + r * LANES, token * topk + k, 0)
        flat = jnp.sum(row, axis=0, keepdims=True)
        scatter_ref[r : r + 1, :] = flat.astype(jnp.int32)
        gather_ref[r : r + 1, :] = _f32_floordiv(flat, topk).astype(jnp.int32)
    for r in range(group_sizes_ref.shape[0]):
        lanes = slice(r * LANES, (r + 1) * LANES)
        group_sizes_ref[r : r + 1, :] = sizes[:, lanes].astype(jnp.int32)

    # Output reduction records of this rank's tokens: [k_lo, span, w[topk]]
    # per token, each weight's bf16 bits in both halves of a word (tokamax
    # combine kernel's TokenWeights), zeros after them.
    record = topk + 2
    # The rank's rows, picked by masked sums of their bits (exact: one term
    # each, and a -0.0 weight keeps its sign bit): a dynamic row slice need
    # not be tile-aligned.
    w_bits = pltpu.bitcast(w, jnp.int32)
    w_token = jax.lax.broadcasted_iota(jnp.int32, w.shape, 0)
    first = shard_ref[0] * tokens_per_rank
    own = jnp.concatenate(
        [
            jnp.sum(jnp.where(w_token == first + t, w_bits, 0), axis=0, keepdims=True)
            for t in range(tokens_per_rank)
        ],
        axis=0,
    )
    k_iota = jax.lax.broadcasted_iota(jnp.int32, own.shape, 1)
    valid = (own & 0x7FFFFFFF) != 0
    k_lo = jnp.min(jnp.where(valid, k_iota, topk), axis=1, keepdims=True)
    k_hi = jnp.max(jnp.where(valid, k_iota, -1), axis=1, keepdims=True)
    span = jnp.maximum(k_hi - k_lo + 1, 0)
    k_lo = jnp.where(span > 0, k_lo, 0)
    bits = _bf16_bits(own)
    packed = jax.lax.shift_left(bits, 16) | bits
    word = jax.lax.broadcasted_iota(jnp.int32, (1, LANES), 1)
    words = jnp.zeros((1, LANES), jnp.int32)
    for t in range(tokens_per_rank):
        base = t * record
        words = jnp.where(word == base, k_lo[t : t + 1], words)
        words = jnp.where(word == base + 1, span[t : t + 1], words)
        for k in range(topk):
            words = jnp.where(word == base + 2 + k, packed[t : t + 1, k : k + 1], words)
    records_ref[...] = words


def _hbm_outputs_kernel(body, shard_ref, ids_ref, w_ref, *refs):
    """Runs `body` on VMEM copies of the outputs, then copies them out."""
    outputs, vmem, sems = refs[:4], refs[4:8], refs[8]
    body(shard_ref, ids_ref, w_ref, *vmem)
    copies = [
        pltpu.make_async_copy(v, o, sems.at[i])
        for i, (v, o) in enumerate(zip(vmem, outputs, strict=True))
    ]
    for c in copies:
        c.start()
    for c in copies:
        c.wait()


@functools.partial(
    jax.jit,
    static_argnames=("num_experts", "tokens_per_rank", "interpret"),
)
def dispatch_metadata(
    topk_ids: jax.Array,
    topk_weights: jax.Array,
    shard: jax.Array,
    *,
    num_experts: int,
    tokens_per_rank: int,
    interpret: bool = False,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """The arrays tokamax's routing MoE builds before and after routing_gmm.

    topk_ids [T, K] int32 global expert ids, topk_weights [T, K], shard [1]
    this rank's EP index. Returns `(group_sizes [E], scatter [T*K],
    gather [T*K], records [128])`:

    - scatter: flattened pick index of each row of the stable sort by
      expert id, picks of zero weight sorted last as expert `num_experts`;
    - gather = scatter // K;
    - records: the weight records of this rank's `tokens_per_rank` tokens,
      `[k_lo, span, w[K]]` each, as tokamax's output reduction reads them
      (`TokenWeights`), zero-padded to one lane row.

    ``interpret`` runs the kernel on the host, for tests without a TPU.
    """
    num_tokens, topk = topk_ids.shape
    ep_size = num_tokens // tokens_per_rank
    if not supported(num_tokens, topk, num_experts, ep_size):
        raise ValueError(
            f"unsupported dispatch shape {topk_ids.shape} at {tokens_per_rank} "
            f"tokens per rank, {num_experts} experts"
        )
    picks = num_tokens * topk
    rows = picks // LANES
    out_shape = (
        jax.ShapeDtypeStruct((pl.cdiv(num_experts, LANES), LANES), jnp.int32),
        jax.ShapeDtypeStruct((rows, LANES), jnp.int32),
        jax.ShapeDtypeStruct((rows, LANES), jnp.int32),
        jax.ShapeDtypeStruct((1, LANES), jnp.int32),
    )
    sizes, scatter, gather, records = pl.pallas_call(
        functools.partial(
            _hbm_outputs_kernel,
            functools.partial(
                _kernel, num_experts=num_experts, tokens_per_rank=tokens_per_rank
            ),
        ),
        out_shape=tuple(pltpu.HBM(o.shape, o.dtype) for o in out_shape),
        # Inputs whole in VMEM; outputs written to HBM by the kernel, where
        # routing_gmm and the output reduction read them.
        in_specs=[
            pl.BlockSpec(memory_space=pltpu.SMEM),
            pl.BlockSpec(memory_space=pltpu.VMEM),
            pl.BlockSpec(memory_space=pltpu.VMEM),
        ],
        out_specs=[pl.BlockSpec(memory_space=pl.ANY)] * len(out_shape),
        scratch_shapes=[pltpu.VMEM(o.shape, o.dtype) for o in out_shape]
        + [pltpu.SemaphoreType.DMA((len(out_shape),))],
        name="routing_moe_dispatch",
        interpret=interpret,
    )(shard.astype(jnp.int32), topk_ids.astype(jnp.int32), topk_weights)
    return (
        sizes.reshape(-1)[:num_experts],
        scatter.reshape(-1),
        gather.reshape(-1),
        records.reshape(-1),
    )


def _output_reduce_config(
    rows: tk_arg.ActivationWrapper, num_tokens: int, topk: int, plan
) -> tk_combine_config.Config:
    """The config tokamax's output_reduce_unpack resolves for these rows."""
    spec = tk_combine_spec.OutputReduceSpec(
        rows=rows.spec,
        num_tokens=num_tokens,
        topk=topk,
        out_dtype=jnp.dtype(jnp.bfloat16),
    )
    tpu_info = extended_tpu_info.get_extended_tpu_info()
    resolved = tk_combine_plan.ResolvedOutputReducePlan.create(
        plan, spec=spec, tpu_info=tpu_info
    )
    return tk_combine_config.Config.create(spec=spec, plan=resolved, tpu_info=tpu_info)


def _output_reduce_kernel(
    records_hbm, rows_hbm, out_ref, rows_vmem, acc_vmem, weights_smem, sems, *, cfg
):
    """tokamax's output reduction (combine kernel's `_kernel`) for one batch
    of `out_ref`'s tokens: one DMA of their rows, tokamax's per-token sum
    (`_reduce_token`) and relayout, and only those tokens' rows out.

    tokamax's kernel pads the tokens to a 16-token batch and sums every pick
    of all 16; at a few tokens per rank most of its time is padding.
    """
    num_tokens, topk = out_ref.shape[0], cfg.spec.topk
    rows = rows_hbm.reshape(-1, topk, cfg.spec.chunks, cfg.in_packing, cfg.lanes)
    weights = pltpu.make_async_copy(records_hbm, weights_smem, sems.at[0])
    own_rows = pltpu.make_async_copy(
        rows.at[pl.ds(0, num_tokens)], rows_vmem.at[pl.ds(0, num_tokens)], sems.at[1]
    )
    weights.start()
    own_rows.start()
    weights.wait()
    own_rows.wait()
    acc_u32 = acc_vmem.bitcast(jnp.uint32).reshape(
        cfg.plan.tokens_per_batch, -1, cfg.lanes
    )
    for t in range(num_tokens):
        token_weights = tk_combine.TokenWeights(weights_smem, t * (topk + 2))
        acc = tk_combine._reduce_token(rows_vmem, token_weights, t, cfg=cfg)
        acc = pltpu.bitcast(acc, jnp.uint32)
        acc_u32[t, : acc.shape[0]] = acc
    out = layout_util.load_compact_to_large(acc_vmem, cfg.spec.hidden_size)
    out_ref[...] = out[:num_tokens].astype(out_ref.dtype)


def _output_reduce(
    records: jax.Array, rows: jax.Array, cfg: tk_combine_config.Config
) -> jax.Array:
    """[tokens, hidden]: each of this rank's tokens' top-k rows, weighted by
    `records` (`dispatch_metadata`) and summed, as tokamax's output
    reduction computes them."""
    num_tokens, batch = cfg.spec.num_tokens, cfg.plan.tokens_per_batch
    if num_tokens > batch or cfg.topk_weights_record_size != cfg.spec.topk + 2:
        raise ValueError(f"unexpected output reduction layout {cfg}")
    return pl.pallas_call(
        functools.partial(_output_reduce_kernel, cfg=cfg),
        out_shape=jax.ShapeDtypeStruct(
            (num_tokens, cfg.spec.hidden_size), cfg.spec.out_dtype
        ),
        in_specs=[pl.BlockSpec(memory_space=pl.ANY)] * 2,
        out_specs=pl.BlockSpec(memory_space=pltpu.VMEM),
        scratch_shapes=[
            pltpu.VMEM(
                (batch, cfg.spec.topk, cfg.spec.chunks, cfg.in_packing, cfg.lanes),
                cfg.spec.in_dtype,
            ),
            pltpu.VMEM(
                (batch, cfg.stride, cfg.acc_packing, cfg.lanes), cfg.plan.acc_dtype
            ),
            pltpu.SMEM((records.size,), jnp.int32),
            pltpu.SemaphoreType.DMA((2,)),
        ],
        compiler_params=pltpu.CompilerParams(disable_bounds_checks=True),
        name="routing_moe_output_reduce",
    )(
        pltpu.with_memory_space_constraint(records, pltpu.HBM),
        pltpu.with_memory_space_constraint(rows, pltpu.HBM),
    )


def _replicated_moe_local(
    x: jax.Array,
    topk_weights: jax.Array,
    topk_ids: jax.Array,
    w1: jax.Array,
    w2: jax.Array,
    w1_scale: jax.Array,
    w2_scale: jax.Array,
    ep_shard_idx: jax.Array,
    *,
    cfg: tk_config.RoutingMoEConfig,
    gather_layout=None,
) -> jax.Array:
    """tokamax's per-device routing MoE (modular._routing_moe_local) for
    replicated tokens with remote scatter: the sort, group sizes, row maps
    and the output reduction's weight records come from one kernel
    (`dispatch_metadata`) instead of ~17 XLA ops, and the output reduction
    sums only this rank's tokens (`_output_reduce`). With `gather_layout`
    (staged_tp32.layout of the mesh) the output all-gather runs on
    staged_tp32 instead of XLA's ring.
    """
    num_tokens, topk = topk_ids.shape
    local_experts = w1.shape[0]
    ep = jax.lax.axis_size(cfg.spec.ep_axis)
    tokens_per_rank = num_tokens // ep
    shard = ep_shard_idx[:1]
    w = tk_arg.SingleWeightWrapper.create(w1, w1_scale, None, fused_gate_up=True)
    w2_arg = tk_arg.SingleWeightWrapper.create(w2, w2_scale, None)
    x_compact = tk_pack.input_pack(x, cfg.gmm_in_format, plan=cfg.plan.pack_plan)

    group_sizes, scatter, gather, records = dispatch_metadata(
        topk_ids,
        topk_weights,
        shard,
        num_experts=local_experts * ep,
        tokens_per_rank=tokens_per_rank,
    )
    rows = tk_gmm.routing_gmm(
        x=x_compact,
        w=w,
        w2=w2_arg,
        group_sizes=group_sizes,
        gather=tk_arg.RoutingWrapper.create(gather),
        scatter=tk_arg.RoutingWrapper.create(scatter, remote_axis=cfg.spec.ep_axis),
        fuse_act=cfg.spec.activation,
        out_format=cfg.gmm_out_format,
        group_offset=shard * local_experts,
        custom_plan=cfg.plan.gmm_plan,
    )
    reduce_cfg = _output_reduce_config(
        rows, tokens_per_rank, topk, cfg.plan.combine_plan
    )
    out = _output_reduce(records, rows.data, reduce_cfg)
    if gather_layout is not None:
        table, qs = gather_layout
        row = jnp.asarray(table)[ep_shard_idx[0]]
        return staged_tp32.all_gather(out, row, qs).reshape(-1, out.shape[1])
    return jax.lax.all_gather(
        out,
        axis_name=cfg.spec.reduction_axis,
        axis=0,
        tiled=True,
    )


def routing_moe(
    x: jax.Array,
    topk_weights: jax.Array,
    topk_ids: jax.Array,
    w1: jax.Array,
    w2: jax.Array,
    w1_scale: jax.Array,
    w2_scale: jax.Array,
    ep_shard_idx: jax.Array,
    *,
    mesh,
    activation: str,
    ep_axis,
    plan: tk_plan.RoutingMoEPlan,
    gather_layout=None,
) -> jax.Array:
    """tk_modular.routing_moe for replicated tokens with remote scatter, on
    `_replicated_moe_local`: same spec, plan and sharding. gather_layout:
    see `_replicated_moe_local`."""
    moe_spec = tk_moe_spec.RoutingMoESpec.create(
        x=tk_spec.ActivationSpec(
            row_size=x.shape[0], col_size=x.shape[1], dtype=x.dtype, quant=None
        ),
        topk=topk_ids.shape[1],
        w1=tk_arg.SingleWeightWrapper.create(
            w1, w1_scale, None, fused_gate_up=True
        ).spec,
        w2=tk_arg.SingleWeightWrapper.create(w2, w2_scale, None).spec,
        activation=activation,
        mesh=mesh,
        ep_axis=ep_axis,
        tp_axis=None,
        use_sp=False,
        reduce_output=True,
    )
    cfg = tk_config.RoutingMoEConfig(
        spec=moe_spec,
        plan=tk_plan.ResolvedMoEPlan.create(
            plan,
            spec=moe_spec,
            tpu_info=extended_tpu_info.get_extended_tpu_info(mesh=mesh),
        ),
    )
    if cfg.output_collective != tk_config.OutputCollective.ALL_GATHER:
        raise ValueError(f"unexpected output collective {cfg.output_collective}")
    # The kernel produces no row_group, which only the live-group walk reads.
    if plan.gmm_plan is not None and plan.gmm_plan.live_group_walk:
        raise ValueError("routing_moe_replicated does not support live_group_walk")
    return jax.shard_map(
        functools.partial(_replicated_moe_local, cfg=cfg, gather_layout=gather_layout),
        mesh=mesh,
        in_specs=(
            moe_spec.act_pspec,
            moe_spec.act_pspec,
            moe_spec.act_pspec,
            moe_spec.w1_pspec,
            moe_spec.w2_pspec,
            moe_spec.w1_scale_pspec,
            moe_spec.w2_scale_pspec,
            moe_spec.ep_shard_idx_pspec,
        ),
        out_specs=moe_spec.out_pspec,
        check_vma=False,
    )(x, topk_weights, topk_ids, w1, w2, w1_scale, w2_scale, ep_shard_idx)
