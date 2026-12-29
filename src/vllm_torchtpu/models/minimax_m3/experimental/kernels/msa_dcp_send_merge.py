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
"""The MSA DCP head merge of a decode step with its transfers under the
attention (dcp_send_merge).

`msa_dcp_merge_rh` starts moving the partials once the attention call has
written all of them, and the step waits for its three hops and merges. Here
the attention call itself (`msa_attention_lse._attention_call` `dcp_send`)
sends each KV head's two head blocks of the partial and their LSEs straight
to the blocks' owners as soon as that head's grid step ends, while the next
heads attend. Each rank attends the KV heads in an order that ends
with its own (`order_table`), so the copies of the last grid step stay on the
chip (to itself and its sibling core) and every chip-to-chip copy runs under
attention. The call ends once the 7 peers' blocks of the rank's heads have
landed; `finish` then merges the 8
partials of its head block in f32 with `msa_dcp_merge_rh._call_direct`'s
arithmetic (the bits of the one-hop merge) and unrotates them.

Raw blocks (bf16 partials, f32 LSEs), as the one-hop merge moves them, put
6 of a rank's 7 blocks on chip-to-chip links, twice the tree's bytes: that
pays only while they are small (latency bound). With `pairs`
(dcp_send_merge_pairs) the two cores of a chip first merge
their partials of each block bound for another chip (the tree's pairwise
merge, a bf16 wire partial) and each sends one merged block: the tree's
chip-to-chip bytes, under the attention. `finish` then merges 5 partials.
"""

import functools

import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.collectives import tp_all_reduce_rh as rh
from vllm_torchtpu.models.minimax_m3.experimental import plan as model_plan
from vllm_torchtpu.models.minimax_m3.experimental.kernels import (
    msa_attention,
    msa_attention_lse,
    msa_fp4,
)

BF16, F32 = jnp.bfloat16, jnp.float32
# model_plan slots (token intervals, read at trace time).
SLOT = "dcp_send_merge"
PAIRS_SLOT = "dcp_send_merge_pairs"
TIGHT_SLOT = "dcp_send_merge_tight_vmem"
DEFER_SLOT = "dcp_send_merge_pair_defer"
SEND_FIRST_SLOT = "dcp_send_merge_pair_send_first"
EARLY_SLOT = "dcp_send_merge_pair_early"
CHUNKS_SLOT = "dcp_send_merge_pair_chunks"
ORDER_SELECT_SLOT = "dcp_send_merge_order_select"
DCP = 8
_LANES = 128


def _intervals(name: str, spec: str) -> list[tuple[int, int]]:
    """`msa_dcp_heads._token_intervals`, separated by ``,`` or ``;`` (a
    recipe's comma-separated server env list cannot carry a comma)."""
    from vllm_torchtpu.models.minimax_m3.experimental.kernels import msa_dcp_heads

    try:
        return msa_dcp_heads._token_intervals(name, spec.replace(";", ","))
    except ValueError as err:
        raise ValueError(
            f"{name}={spec!r}: want <lo>-<hi>[,|;<lo>-<hi>...] tokens"
        ) from err


def applies(
    num_tokens: int, num_q_heads: int, num_kv_heads: int, head_dim: int, dcp: int
) -> bool:
    """Whether a DCP-attention decode step of `num_tokens` rows merges by
    `finish` (dcp_send_merge token intervals, read at trace
    time): 8 ranks, each KV head's query heads whole head blocks of 128-dim
    heads."""
    spans = _intervals(SLOT, model_plan.value(SLOT))
    local = num_q_heads // dcp
    return (
        dcp == DCP
        and num_q_heads % dcp == 0
        and (num_q_heads // num_kv_heads) % local == 0
        and head_dim == _LANES
        and any(lo <= num_tokens <= hi for lo, hi in spans)
        # The call that sends: one paired call over every KV head, whole
        # 8-row tiles (`msa_attention_lse._one_call_heads`).
        and num_tokens <= msa_attention_lse._DECODE_MAX_TOKENS
        and num_tokens % msa_attention.SMALL_BATCH_BLOCK_Q == 0
        and msa_attention_lse.decode_pair()
        and msa_attention_lse._flag(msa_attention_lse.ONE_CALL_SLOT)
    )


def pairs_apply(num_tokens: int) -> bool:
    """Whether a step `applies` takes sends its blocks merged by chip
    (`msa_attention_lse.DcpSend.pairs`; dcp_send_merge_pairs
    token intervals, read at trace time)."""
    spans = _intervals(PAIRS_SLOT, model_plan.value(PAIRS_SLOT))
    return any(lo <= num_tokens <= hi for lo, hi in spans)


def _in(slot: str, num_tokens: int) -> bool:
    """Whether `num_tokens` lies in model_plan slot `slot`'s token intervals
    (read at trace time)."""
    spans = _intervals(slot, model_plan.value(slot))
    return any(lo <= num_tokens <= hi for lo, hi in spans)


def pair_defer_applies(num_tokens: int) -> bool:
    """Whether a pairs step merges a non-own step's blocks at the next
    step's end (`msa_attention_lse.DcpSend.defer`; dcp_send_merge_pair_defer
    token intervals)."""
    return _in(DEFER_SLOT, num_tokens)


def pair_send_first_applies(num_tokens: int) -> bool:
    """Whether a deferring pairs step still merges and sends its first
    step's blocks at that step's end (`msa_attention_lse.DcpSend.send_first`;
    dcp_send_merge_pair_send_first token intervals)."""
    return _in(SEND_FIRST_SLOT, num_tokens)


def pair_early_applies(num_tokens: int) -> bool:
    """Whether a deferring pairs step starts its last non-own step's copies
    before merging the step before, with a merged-block buffer per step
    (`msa_attention_lse.DcpSend.early`; dcp_send_merge_pair_early token
    intervals)."""
    return _in(EARLY_SLOT, num_tokens)


def pair_chunks(num_tokens: int) -> int:
    """Head chunks of a pairs step's exchange with the sibling core at
    `num_tokens` (`msa_attention_lse.DcpSend.chunks`; dcp_send_merge_pair_chunks
    ``<lo>-<hi>:<n>`` items separated by ``;``; else
    `msa_attention_lse.DCP_PAIR_CHUNKS`)."""
    text = model_plan.value(CHUNKS_SLOT).replace(";", ",")
    for item in filter(None, (x.strip() for x in text.split(","))):
        span, sep, n = item.partition(":")
        lo, _, hi = span.partition("-")
        if not (sep and n.isdigit() and int(n) > 0 and lo.isdigit() and hi.isdigit()):
            raise ValueError(f"{CHUNKS_SLOT}={item!r}: want <lo>-<hi>:<n>")
        if int(lo) <= num_tokens <= int(hi):
            return int(n)
    return msa_attention_lse.DCP_PAIR_CHUNKS


def order_table(table, num_q_heads: int, num_kv_heads: int, dcp: int) -> np.ndarray:
    """int32 ``[dcp, G]``: the order in which each rank attends the KV heads,
    ending with its own (rank ``r``'s head blocks are KV head ``r // blocks``'s).
    With `msa_dcp_merge_rh.layout_table` ``table`` of a 2x2x1 (each KV head's
    ranks the two cores of a chip), the head of the diagonal chip (two hops
    away) comes first, then the chips across the first and second dimension
    (both cores of a chip in the same order: `DcpSend.pairs` merges their
    blocks step by step); else the heads after its own, cyclically."""
    blocks = (num_q_heads // num_kv_heads) // (num_q_heads // dcp)
    out = []
    for me in range(dcp):
        own = me // blocks
        order = [(own + 1 + s) % num_kv_heads for s in range(num_kv_heads)]
        if table is not None and pairs_ok(table, blocks, num_kv_heads, dcp):
            # The chip's core 0's partners: the two cores' differ in dimension.
            first = me - me % blocks
            across = [int(table[row, first]) // blocks for row in (rh.P2, rh.P3)]
            diagonal = [h for h in range(num_kv_heads) if h not in (own, *across)]
            if len(diagonal) == 1:
                order = diagonal + across + [own]
        out.append(order)
    out = np.asarray(out, np.int32)
    assert (
        out
        == out.reshape(-1, blocks, num_kv_heads)[:, :1]
        .repeat(blocks, 1)
        .reshape(dcp, num_kv_heads)
    ).all(), out
    return out


def pairs_ok(table, blocks: int = 2, num_kv_heads: int = 4, dcp: int = DCP) -> bool:
    """Whether a KV head's `blocks` ranks are the two cores of one chip in
    `msa_dcp_merge_rh.layout_table` ``table`` (`DcpSend.pairs` merges them
    there): rank ``r``'s sibling core is ``r ^ 1``."""
    return (
        table is not None
        and blocks == 2
        and num_kv_heads * 2 == dcp
        and all(int(table[rh.SIB, r]) == r ^ 1 for r in range(dcp))
    )


def head_order(
    rank: jax.Array, table, num_q_heads: int, num_kv_heads: int, dcp: int
) -> jax.Array:
    """`order_table`'s row of `rank` (int32 ``[G]``)."""
    order = jnp.asarray(order_table(table, num_q_heads, num_kv_heads, dcp))
    return order[jnp.asarray(rank, jnp.int32)]


def order_heads(selected: jax.Array, order: jax.Array) -> jax.Array:
    """``selected [T, G, K]`` in a sending call's head order (`head_order`):
    ``selected[:, order]``. At dcp_send_merge_order_select token counts by a
    one-hot select over the G heads, a loop fusion, instead of the gather
    `jnp.take` lowers to (same values: one term of each sum is nonzero)."""
    if not _in(ORDER_SELECT_SLOT, selected.shape[0]):
        return jnp.take(selected, order, axis=1)
    heads = selected.shape[1]
    pick = order[:, None] == jnp.arange(heads, dtype=order.dtype)[None, :]
    return jnp.sum(
        jnp.where(pick[None, :, :, None], selected[:, None], 0), axis=2
    ).astype(selected.dtype)


def tight_vmem_applies(num_tokens: int) -> bool:
    """Whether TPU_TIGHT_VMEM picks the VMEM limit of a sending attention call
    of `num_tokens` (dcp_send_merge_tight_vmem token intervals,
    read at trace time); else the call keeps the limit it asks for."""
    spans = _intervals(TIGHT_SLOT, model_plan.value(TIGHT_SLOT))
    return any(lo <= num_tokens <= hi for lo, hi in spans)


def spec(
    axis: str, dcp: int, pairs: bool = False, tight_vmem: bool = True,
    defer: bool = False, send_first: bool = False, early: bool = False,
    chunks: int | None = None,
) -> msa_attention_lse.DcpSend:
    return msa_attention_lse.DcpSend(
        dcp=dcp, axis=axis, pairs=pairs, tight_vmem=tight_vmem,
        defer=pairs and defer, send_first=pairs and defer and send_first,
        early=pairs and defer and early,
        chunks=msa_attention_lse.DCP_PAIR_CHUNKS if chunks is None else chunks,
    )


# `lane_columns`: columns a one-hot dot broadcasts, and the share of those
# blocks left to lane permutes (every `_XLU_EVERY`-th): the finish's
# broadcasts bind the XLU alone (448 rows: 4.73 -> 3.81 us a call, anvil).
_MXU_COLUMNS = 4
_XLU_EVERY = 3
# Below this many tokens the dots cost more than the permutes they replace
# (anvil, finish us a call: 192 rows -0.03, 48 +0.36, 40 +0.71; 224 -0.22).
_MXU_MIN_TOKENS = 224
# Weights in [0, 1] scaled by 2^64 split into three normal bf16 parts; both
# scalings are exact.
_UP, _DOWN = float(2.0**64), float(2.0**-64)


def _truncate_bf16(x: jax.Array) -> jax.Array:
    """f32 `x` with its mantissa cut to bf16's 8 bits (toward zero), as bf16."""
    bits = jax.lax.bitcast_convert_type(x, jnp.int32) & jnp.int32(-65536)
    return jax.lax.bitcast_convert_type(bits, F32).astype(BF16)


def split3(x: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
    """bf16 ``hi, mid, lo`` of normal f32 `x` (>= 0), cut by truncation: the
    three hold disjoint bit ranges of `x`'s mantissa, so they sum to `x`
    exactly in f32 in any order."""
    hi = _truncate_bf16(x)
    r1 = x - hi.astype(F32)
    mid = _truncate_bf16(r1)
    return hi, mid, (r1 - mid.astype(F32)).astype(BF16)


def lane_columns(fac: jax.Array, num_tokens: int, order: list[int]):
    """``column(c)``: f32 column `c` of ``fac [tp, n]`` (finite weights in
    [0, 1]) broadcast along 128 lanes (``[num_tokens, 128]``), for columns
    asked in the order `order`. Blocks of `_MXU_COLUMNS` columns come from one
    dot of a one-hot matrix with fac split into hi + mid + lo bf16 parts by
    truncation: the parts hold disjoint bit ranges of one 24-bit mantissa, so
    every partial sum is exact and the MXU's f32 sum restores fac in any
    order. Every `_XLU_EVERY`-th block comes from lane permutes, so the MXU and
    the XLU share the work. The same bits as ``fac[:, c:c + 1]``."""
    tp, n = fac.shape
    hi, mid, lo = split3(fac * _UP)
    kp = pl.cdiv(3 * n, _LANES) * _LANES
    split = jnp.concatenate([hi, mid, lo, jnp.zeros((tp, kp - 3 * n), BF16)], axis=1)
    width = _MXU_COLUMNS * _LANES
    part = jax.lax.broadcasted_iota(jnp.int32, (kp, width), 0)
    block_col = jax.lax.broadcasted_iota(jnp.int32, (kp, width), 1) // _LANES
    index = {c: i for i, c in enumerate(order)}
    block = {}

    def column(c):
        i = index[c]
        first = i - i % _MXU_COLUMNS
        if (i // _MXU_COLUMNS) % _XLU_EVERY == 0:
            return fac[:num_tokens, c : c + 1]
        if first not in block:
            want = jnp.zeros_like(block_col)
            for k, col in enumerate(order[first : first + _MXU_COLUMNS]):
                want = jnp.where(block_col == k, col, want)
            one = ((part < 3 * n) & (part % n == want)).astype(BF16)
            block.clear()
            block[first] = jnp.dot(split, one, preferred_element_type=F32)
        k = i - first
        return block[first][:num_tokens, k * _LANES : (k + 1) * _LANES] * _DOWN

    return column


@functools.cache
def _call(
    num_q_heads: int,
    num_kv_heads: int,
    num_tokens: int,
    lse_cols: int,
    head_dim: int,
    dcp: int,
    pairs: bool,
    interpret: bool,
):
    local = num_q_heads // dcp
    q_per_head = num_q_heads // num_kv_heads
    blocks = q_per_head // local
    own_base = (num_kv_heads - 1) * q_per_head  # the last KV head is the rank's own
    T, D = num_tokens, head_dim
    tp = -(-T // _LANES) * _LANES
    # Partials: every rank's in rank order (the one-hop merge's), or (`pairs`)
    # this rank's, its sibling core's and each other chip's same-index core's
    # (the merged pair of that chip).
    num_parts = 1 + num_kv_heads if pairs else dcp
    rows = num_parts * local  # weight rows: partial p's head h at p * local + h

    def kernel(
        rank_ref,
        o_hbm,
        lse_hbm,
        recv_hbm,
        recv_lse_hbm,
        had_ref,
        y_ref,
        part_o,
        part_l,
        fac_ref,
        sems,
    ):
        me = rank_ref[0]
        if pairs:
            sib = me + 1 - 2 * jax.lax.rem(me, 2)
            srcs = [sib] + [
                jax.lax.rem(me + 2 * k, dcp) for k in range(1, num_kv_heads)
            ]
            slots, own = list(range(1, num_parts)), 0
        else:
            srcs = [jax.lax.rem(me + k, dcp) for k in range(1, dcp)]
            slots, own = srcs, me
        mine = pl.ds(
            pl.multiple_of(own_base + jax.lax.rem(me, blocks) * local, local), local
        )
        copies = [
            pltpu.make_async_copy(o_hbm.at[mine], part_o.at[own], sems.at[0, 0]),
            pltpu.make_async_copy(lse_hbm.at[mine], part_l.at[own], sems.at[0, 1]),
        ]
        for c in copies:
            c.start()
        for p, d in zip(slots, srcs):
            for n, (src, dst) in enumerate(
                ((recv_hbm.at[d], part_o.at[p]), (recv_lse_hbm.at[d], part_l.at[p]))
            ):
                c = pltpu.make_async_copy(src, dst, sems.at[1, n])
                c.start()
                copies.append(c)
        for c in copies:
            c.wait()

        # `msa_dcp_merge_rh._call_direct`'s arithmetic (keep the two in step).
        lse = part_l[...][:, :, :T]  # [parts, local, T]
        peak = jnp.max(lse, axis=0)
        peak = jnp.where(jnp.isinf(peak), 0.0, peak)
        total = peak + jnp.log(jnp.sum(jnp.exp(lse - peak[None]), axis=0))
        weight = jnp.exp(lse - total[None])
        weight = jnp.where(weight > 0, weight, 0.0)  # NaN (no rank attended) -> 0
        fac_ref[:, :T] = weight.reshape(rows, T)
        fac = fac_ref[...].T  # [tp, rows]: a weight column per (rank, head)
        hadamard = had_ref[...]
        if T >= _MXU_MIN_TOKENS:
            column = lane_columns(
                fac, T, [r * local + h for h in range(local) for r in range(num_parts)]
            )
        else:
            column = lambda c: fac[:T, c : c + 1]  # noqa: E731
        for h in range(local):
            merged = None
            for r in range(num_parts):
                term = part_o[r, h].astype(F32) * column(r * local + h)
                merged = term if merged is None else merged + term
            o = jnp.dot(merged.astype(BF16), hadamard, preferred_element_type=F32)
            y_ref[:, h * D : (h + 1) * D] = (o * (1.0 / D)).astype(BF16)

    any_spec = pl.BlockSpec(memory_space=pl.ANY)
    hbm = pl.BlockSpec(memory_space=pltpu.HBM)
    vmem = pl.BlockSpec(memory_space=pltpu.VMEM)
    vmem_bytes = (
        num_parts * local * (T * D * 2 + lse_cols * 4)
        + rows * tp * 4
        + tp * rows * 4
        + T * local * D * 2
        + D * D * 2
    )
    if T >= _MXU_MIN_TOKENS:  # `lane_columns`' split, one-hot and dot block
        kp = pl.cdiv(3 * rows, _LANES) * _LANES
        width = _MXU_COLUMNS * _LANES
        vmem_bytes += tp * kp * 2 + kp * width * 2 + tp * width * 4
    return pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((T, local * D), BF16),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            in_specs=[any_spec, any_spec, hbm, hbm, vmem],
            out_specs=vmem,
            scratch_shapes=[
                pltpu.VMEM((num_parts, local, T, D), BF16),  # the partials of my heads
                pltpu.VMEM((num_parts, local, lse_cols), F32),  # and their LSEs
                pltpu.VMEM((rows, tp), F32),  # fac_ref: weight rows
                pltpu.SemaphoreType.DMA((2, 2)),  # own / peers' loads, o / lse
            ],
        ),
        compiler_params=pltpu.CompilerParams(
            vmem_limit_bytes=2 * vmem_bytes + (4 << 20)
        ),
        interpret=pltpu.InterpretParams() if interpret else False,
        name="minimax_m3_msa_dcp_send_merge",
    )


def finish(
    out: jax.Array,
    lse: jax.Array,
    recv: jax.Array,
    recv_lse: jax.Array,
    rank: jax.Array,
    *,
    num_kv_heads: int,
    pairs: bool = False,
    interpret: bool = False,
) -> jax.Array:
    """This rank's heads ``[T, H / dcp, D]`` bf16, unrotated, of the LSE
    merge of the partials an attention call with `dcp_send` sent: its own
    partial ``out [H, T, D]``, ``lse [H, >= T]`` (in the call's head order,
    `order_table`) and the peers' head blocks in ``recv [dcp, H / dcp, T,
    D]``, ``recv_lse [dcp, H / dcp, >= T]``; `pairs` as the call's
    (`msa_attention_lse.DcpSend`)."""
    num_q_heads, num_tokens, head_dim = out.shape
    dcp = recv.shape[0]
    lse_cols = recv_lse.shape[2]
    if lse.shape[1] != lse_cols:  # the call's lse lanes, padded past 128 tokens
        lse = jnp.pad(lse, ((0, 0), (0, lse_cols - lse.shape[1])))
    hadamard = jnp.asarray(msa_fp4.hadamard(head_dim).T, BF16)
    rank = jnp.asarray(rank, jnp.int32).reshape(1)
    y = _call(
        num_q_heads, num_kv_heads, num_tokens, lse_cols, head_dim, dcp, pairs, interpret
    )(rank, out, lse, recv, recv_lse, hadamard)
    return y.reshape(num_tokens, num_q_heads // dcp, head_dim)
