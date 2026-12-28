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
attention (TPU_MINIMAX_M3_DCP_SEND_MERGE).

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
(TPU_MINIMAX_M3_DCP_SEND_MERGE_PAIRS) the two cores of a chip first merge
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
from vllm_torchtpu.models.minimax_m3.kernels import (
    msa_attention,
    msa_attention_lse,
    msa_fp4,
)

BF16, F32 = jnp.bfloat16, jnp.float32
ENV = "TPU_MINIMAX_M3_DCP_SEND_MERGE"
PAIRS_ENV = "TPU_MINIMAX_M3_DCP_SEND_MERGE_PAIRS"
TIGHT_ENV = "TPU_MINIMAX_M3_DCP_SEND_MERGE_TIGHT_VMEM"
DEFER_ENV = "TPU_MINIMAX_M3_DCP_SEND_MERGE_PAIR_DEFER"
SEND_FIRST_ENV = "TPU_MINIMAX_M3_DCP_SEND_MERGE_PAIR_SEND_FIRST"
EARLY_ENV = "TPU_MINIMAX_M3_DCP_SEND_MERGE_PAIR_EARLY"
LATE_ENV = "TPU_MINIMAX_M3_DCP_SEND_MERGE_PAIR_LATE"
STAGE_ENV = "TPU_MINIMAX_M3_DCP_SEND_MERGE_STAGE"
CHUNKS_ENV = "TPU_MINIMAX_M3_DCP_SEND_MERGE_PAIR_CHUNKS"
ORDER_SELECT_ENV = "TPU_MINIMAX_M3_DCP_SEND_MERGE_ORDER_SELECT"
IN_PLACE_ENV = "TPU_MINIMAX_M3_DCP_SEND_MERGE_FINISH_IN_PLACE"
KEYS_FIRST_ENV = "TPU_MINIMAX_M3_DCP_SEND_MERGE_KEYS_FIRST"
DCP = 8
_LANES = 128


def _intervals(name: str, spec: str) -> list[tuple[int, int]]:
    """`msa_dcp_heads._token_intervals`, separated by ``,`` or ``;`` (a
    recipe's comma-separated server env list cannot carry a comma)."""
    from vllm_torchtpu.models.minimax_m3.kernels import msa_dcp_heads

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
    `finish` (TPU_MINIMAX_M3_DCP_SEND_MERGE token intervals, read at trace
    time): 8 ranks, each KV head's query heads whole head blocks of 128-dim
    heads."""
    from vllm_torchtpu import envs

    spans = _intervals(ENV, envs.TPU_MINIMAX_M3_DCP_SEND_MERGE)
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
        and msa_attention_lse._env_flag(msa_attention_lse.ONE_CALL_ENV)
    )


def pairs_apply(num_tokens: int) -> bool:
    """Whether a step `applies` takes sends its blocks merged by chip
    (`msa_attention_lse.DcpSend.pairs`; TPU_MINIMAX_M3_DCP_SEND_MERGE_PAIRS
    token intervals, read at trace time)."""
    from vllm_torchtpu import envs

    spans = _intervals(PAIRS_ENV, envs.TPU_MINIMAX_M3_DCP_SEND_MERGE_PAIRS)
    return any(lo <= num_tokens <= hi for lo, hi in spans)


def pair_defer_applies(num_tokens: int) -> bool:
    """Whether a pairs step merges a non-own step's blocks at the next
    step's end (`msa_attention_lse.DcpSend.defer`;
    TPU_MINIMAX_M3_DCP_SEND_MERGE_PAIR_DEFER token intervals, read at trace
    time)."""
    from vllm_torchtpu import envs

    spans = _intervals(DEFER_ENV, envs.TPU_MINIMAX_M3_DCP_SEND_MERGE_PAIR_DEFER)
    return any(lo <= num_tokens <= hi for lo, hi in spans)


def pair_send_first_applies(num_tokens: int) -> bool:
    """Whether a deferring pairs step still merges and sends its first
    step's blocks at that step's end (`msa_attention_lse.DcpSend.send_first`;
    TPU_MINIMAX_M3_DCP_SEND_MERGE_PAIR_SEND_FIRST token intervals, read at
    trace time)."""
    from vllm_torchtpu import envs

    spans = _intervals(
        SEND_FIRST_ENV, envs.TPU_MINIMAX_M3_DCP_SEND_MERGE_PAIR_SEND_FIRST
    )
    return any(lo <= num_tokens <= hi for lo, hi in spans)


def pair_early_applies(num_tokens: int) -> bool:
    """Whether a deferring pairs step starts its last non-own step's copies
    before merging the step before, with a merged-block buffer per step
    (`msa_attention_lse.DcpSend.early`, same bits;
    TPU_MINIMAX_M3_DCP_SEND_MERGE_PAIR_EARLY token intervals, read at trace
    time)."""
    from vllm_torchtpu import envs

    spans = _intervals(EARLY_ENV, envs.TPU_MINIMAX_M3_DCP_SEND_MERGE_PAIR_EARLY)
    return any(lo <= num_tokens <= hi for lo, hi in spans)


def pair_late_applies(num_tokens: int) -> bool:
    """Whether an early pairs step leaves its last non-own step's merged o
    block to `finish` (`msa_attention_lse.DcpSend.late`, same bits;
    TPU_MINIMAX_M3_DCP_SEND_MERGE_PAIR_LATE token intervals, read at trace
    time)."""
    from vllm_torchtpu import envs

    spans = _intervals(LATE_ENV, envs.TPU_MINIMAX_M3_DCP_SEND_MERGE_PAIR_LATE)
    return any(lo <= num_tokens <= hi for lo, hi in spans)


def late_applies(num_tokens: int) -> bool:
    """Whether a pairs send at `num_tokens` runs `DcpSend.late`: it needs the
    deferred early pairs send and the in-place finish too."""
    return (
        pair_late_applies(num_tokens)
        and pair_defer_applies(num_tokens)
        and pair_early_applies(num_tokens)
        and finish_in_place_applies(num_tokens)
    )


def late_part(table, num_q_heads: int, num_kv_heads: int, dcp: int) -> int:
    """`finish`'s partial (own 0, sibling 1, then the same-index cores of
    the chips ``rank + 2k``) that every rank's last non-own step sends in the
    `order_table` ``late`` order (the same one on every rank)."""
    order = order_table(table, num_q_heads, num_kv_heads, dcp, late=True)
    blocks = dcp // num_kv_heads
    # Rank r's late block comes from the head offset d before its own.
    (d,) = {(int(order[r, -2]) - r // blocks) % num_kv_heads for r in range(dcp)}
    return (num_kv_heads - d) % num_kv_heads + 1


def stage_applies(num_tokens: int) -> bool:
    """Whether a raw-send step sends each grid step's blocks from a copy of
    their own and retires them all at the call's end
    (`msa_attention_lse.DcpSend.stage`, same bits;
    TPU_MINIMAX_M3_DCP_SEND_MERGE_STAGE token intervals, read at trace time)."""
    from vllm_torchtpu import envs

    spans = _intervals(STAGE_ENV, envs.TPU_MINIMAX_M3_DCP_SEND_MERGE_STAGE)
    return any(lo <= num_tokens <= hi for lo, hi in spans)


def pair_chunks(num_tokens: int) -> int:
    """Head chunks of a pairs step's exchange with the sibling core at
    `num_tokens` (`msa_attention_lse.DcpSend.chunks`, same bits;
    TPU_MINIMAX_M3_DCP_SEND_MERGE_PAIR_CHUNKS ``<lo>-<hi>:<n>`` items, read
    at trace time; else `msa_attention_lse.DCP_PAIR_CHUNKS`)."""
    from vllm_torchtpu import envs

    spec = envs.TPU_MINIMAX_M3_DCP_SEND_MERGE_PAIR_CHUNKS.replace(";", ",")
    for item in filter(None, (x.strip() for x in spec.split(","))):
        span, sep, n = item.partition(":")
        lo, _, hi = span.partition("-")
        if not (sep and n.isdigit() and lo.isdigit() and hi.isdigit()):
            raise ValueError(f"{CHUNKS_ENV}={item!r}: want <lo>-<hi>:<n>")
        if int(lo) <= num_tokens <= int(hi):
            return int(n)
    return msa_attention_lse.DCP_PAIR_CHUNKS


def order_table(
    table, num_q_heads: int, num_kv_heads: int, dcp: int, late: bool = False
) -> np.ndarray:
    """int32 ``[dcp, G]``: the order in which each rank attends the KV heads,
    ending with its own (rank ``r``'s head blocks are KV head ``r // blocks``'s).
    With `msa_dcp_merge_rh.layout_table` ``table`` of a 2x2x1 (each KV head's
    ranks the two cores of a chip), the head of the diagonal chip (two hops
    away) comes first, then the chips across the first and second dimension
    (both cores of a chip in the same order: `DcpSend.pairs` merges their
    blocks step by step); else the heads after its own, cyclically.
    `late` (`DcpSend.late`): of the two chips across, the last is the one the
    same KV-head offset away on every rank (`late_part`); raises ValueError
    when the layout has none."""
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
    if late:
        out = _late_order(out, blocks, num_kv_heads)
    assert (
        out
        == out.reshape(-1, blocks, num_kv_heads)[:, :1]
        .repeat(blocks, 1)
        .reshape(dcp, num_kv_heads)
    ).all(), out
    return out


def _late_order(order: np.ndarray, blocks: int, num_kv_heads: int) -> np.ndarray:
    """`order_table` ``late``: each rank's last two non-own heads swapped where
    needed so that the last one is the same offset from its own on every
    rank (offset 2, the diagonal chip's, when every rank can take it; else
    the first offset that fits)."""
    own = np.arange(order.shape[0]) // blocks
    for d in sorted(range(1, num_kv_heads), key=lambda d: d != 2):
        target = (own + d) % num_kv_heads
        if all(t in row[-3:-1] for t, row in zip(target, order)):
            out = order.copy()
            for row, t in zip(out, target):
                if row[-2] != t:
                    row[-3], row[-2] = row[-2], row[-3]
            return out
    raise ValueError(f"DcpSend.late: no head offset across on every rank: {order}")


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
    rank: jax.Array, table, num_q_heads: int, num_kv_heads: int, dcp: int,
    late: bool = False,
) -> jax.Array:
    """`order_table`'s row of `rank` (int32 ``[G]``)."""
    order = jnp.asarray(order_table(table, num_q_heads, num_kv_heads, dcp, late))
    return order[jnp.asarray(rank, jnp.int32)]


def finish_in_place_applies(num_tokens: int) -> bool:
    """Whether `finish` reads the partials in place, from VMEM operands,
    instead of copying them into its scratch (same bits;
    TPU_MINIMAX_M3_DCP_SEND_MERGE_FINISH_IN_PLACE token intervals, read at
    trace time). The attention leaves its outputs in VMEM at small token
    counts; above them XLA would copy them back into VMEM itself."""
    from vllm_torchtpu import envs

    spans = _intervals(IN_PLACE_ENV, envs.TPU_MINIMAX_M3_DCP_SEND_MERGE_FINISH_IN_PLACE)
    return any(lo <= num_tokens <= hi for lo, hi in spans)


def order_heads(selected: jax.Array, order: jax.Array) -> jax.Array:
    """``selected [T, G, K]`` in a call's head order (`head_order`):
    ``selected[:, order]``. At token counts in
    TPU_MINIMAX_M3_DCP_SEND_MERGE_ORDER_SELECT (intervals, read at trace
    time) by a one-hot select over the G heads, a loop fusion, instead of
    the gather `jnp.take` lowers to (same values: one term of each sum is
    nonzero)."""
    from vllm_torchtpu import envs

    spans = _intervals(
        ORDER_SELECT_ENV, envs.TPU_MINIMAX_M3_DCP_SEND_MERGE_ORDER_SELECT
    )
    if not any(lo <= selected.shape[0] <= hi for lo, hi in spans):
        return jnp.take(selected, order, axis=1)
    heads = selected.shape[1]
    pick = order[:, None] == jnp.arange(heads, dtype=order.dtype)[None, :]
    return jnp.sum(
        jnp.where(pick[None, :, :, None], selected[:, None], 0), axis=2
    ).astype(selected.dtype)


def keys_first_applies(num_tokens: int) -> bool:
    """Whether a sending step of `num_tokens` puts its page keys, rather than
    its selections, in the call's head order (`order_heads`; same values:
    the keys are per element; TPU_MINIMAX_M3_DCP_SEND_MERGE_KEYS_FIRST token
    intervals, read at trace time). XLA then computes the keys in the merge's
    token-minor layout instead of the attention operand's, whose 16-wide
    minor dim fills 8x the vregs."""
    from vllm_torchtpu import envs

    spans = _intervals(KEYS_FIRST_ENV, envs.TPU_MINIMAX_M3_DCP_SEND_MERGE_KEYS_FIRST)
    return any(lo <= num_tokens <= hi for lo, hi in spans)


def tight_vmem_applies(num_tokens: int) -> bool:
    """Whether TPU_TIGHT_VMEM picks the VMEM limit of a sending attention call
    of `num_tokens` (TPU_MINIMAX_M3_DCP_SEND_MERGE_TIGHT_VMEM token intervals,
    read at trace time); else the call keeps the limit it asks for."""
    from vllm_torchtpu import envs

    spans = _intervals(TIGHT_ENV, envs.TPU_MINIMAX_M3_DCP_SEND_MERGE_TIGHT_VMEM)
    return any(lo <= num_tokens <= hi for lo, hi in spans)


def spec(
    axis: str, dcp: int, pairs: bool = False, tight_vmem: bool = True,
    defer: bool = False, send_first: bool = False, early: bool = False,
    stage: bool = False, chunks: int | None = None, late: bool = False,
) -> msa_attention_lse.DcpSend:
    return msa_attention_lse.DcpSend(
        dcp=dcp, axis=axis, pairs=pairs, tight_vmem=tight_vmem,
        defer=pairs and defer, send_first=pairs and defer and send_first,
        early=pairs and defer and early, stage=not pairs and stage,
        chunks=msa_attention_lse.DCP_PAIR_CHUNKS if chunks is None else chunks,
        late=pairs and defer and early and late,
    )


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
    in_place: bool = False,
    late_part: int | None = None,
):
    """`late_part`: the partial (as `num_parts` counts them) that the
    attention's `DcpSend.late` left in flight (its arrival and this rank's
    own such sends on the late semaphores): the partials before it are summed
    first."""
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
        rank_ref, o_hbm, lse_hbm, recv_hbm, recv_lse_hbm, had_ref, *refs
    ):
        if late_part is not None:
            late_sem, y_ref, *scratch = refs
        else:
            y_ref, *scratch = refs
        if in_place:
            fac_ref, *acc = scratch
        else:
            parts_o, parts_l, fac_ref, sems = scratch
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
        if in_place:
            # The partials stay where the attention left them (VMEM; the refs
            # keep the copying form's names): partial p is this rank's own
            # block or a peer's received one.
            if pairs:
                peer = dict(zip(slots, srcs))

                def part_o(p, h):
                    return o_hbm[mine.start + h] if p == own else recv_hbm[peer[p], h]

                lse = jnp.stack([lse_hbm[mine]] + [recv_lse_hbm[d] for d in srcs])
            else:

                def part_o(p, h):
                    return jnp.where(me == p, o_hbm[mine.start + h], recv_hbm[p, h])

                lse = jnp.stack(
                    [
                        jnp.where(me == p, lse_hbm[mine], recv_lse_hbm[p])
                        for p in range(dcp)
                    ]
                )
        else:
            copies = [
                pltpu.make_async_copy(o_hbm.at[mine], parts_o.at[own], sems.at[0, 0]),
                pltpu.make_async_copy(lse_hbm.at[mine], parts_l.at[own], sems.at[0, 1]),
            ]
            for c in copies:
                c.start()
            for p, d in zip(slots, srcs):
                for n, (src, dst) in enumerate(
                    (
                        (recv_hbm.at[d], parts_o.at[p]),
                        (recv_lse_hbm.at[d], parts_l.at[p]),
                    )
                ):
                    c = pltpu.make_async_copy(src, dst, sems.at[1, n])
                    c.start()
                    copies.append(c)
            for c in copies:
                c.wait()

            def part_o(p, h):
                return parts_o[p, h]

            lse = parts_l[...]

        # `msa_dcp_merge_rh._call_direct`'s arithmetic (keep the two in step).
        lse = lse[:, :, :T]  # [parts, local, T]
        peak = jnp.max(lse, axis=0)
        peak = jnp.where(jnp.isinf(peak), 0.0, peak)
        total = peak + jnp.log(jnp.sum(jnp.exp(lse - peak[None]), axis=0))
        weight = jnp.exp(lse - total[None])
        weight = jnp.where(weight > 0, weight, 0.0)  # NaN (no rank attended) -> 0
        fac_ref[:, :T] = weight.reshape(rows, T)
        fac = fac_ref[...].T  # [tp, rows]: a weight column per (rank, head)
        hadamard = had_ref[...]

        def terms(h, parts, merged=None):
            for r in parts:
                col = r * local + h
                term = part_o(r, h).astype(F32) * fac[:T, col : col + 1]
                merged = term if merged is None else merged + term
            return merged

        def store(h, merged):
            o = jnp.dot(merged.astype(BF16), hadamard, preferred_element_type=F32)
            y_ref[:, h * D : (h + 1) * D] = (o * (1.0 / D)).astype(BF16)

        if late_part is None:
            for h in range(local):
                store(h, terms(h, range(num_parts)))
            return
        # The sums up to the late partial (f32, the same order), then its
        # arrival, then the rest.
        for h in range(local):
            acc[0][h] = terms(h, range(late_part))
        late = recv_hbm.at[srcs[late_part - 1]]
        pltpu.make_async_copy(late, late, late_sem.at[1]).wait()
        for h in range(local):
            store(h, terms(h, range(late_part, num_parts), acc[0][h]))
        # This rank's late sends (a receive slot's bytes).
        pltpu.make_async_copy(late, late, late_sem.at[0]).wait()

    any_spec = pl.BlockSpec(memory_space=pl.ANY)
    hbm = pl.BlockSpec(memory_space=pltpu.HBM)
    vmem = pl.BlockSpec(memory_space=pltpu.VMEM)
    in_specs = [vmem] * 5 if in_place else [any_spec, any_spec, hbm, hbm, vmem]
    assert late_part is None or (pairs and in_place and 2 <= late_part < num_parts)
    if late_part is not None:
        in_specs += [pl.BlockSpec(memory_space=pltpu.SEMAPHORE)]
    fac = pltpu.VMEM((rows, tp), F32)  # fac_ref: weight rows
    if in_place:
        scratch_shapes = [fac] + (
            [pltpu.VMEM((local, T, D), F32)] if late_part is not None else [])
    else:
        scratch_shapes = [
            pltpu.VMEM((num_parts, local, T, D), BF16),  # the partials of my heads
            pltpu.VMEM((num_parts, local, lse_cols), F32),  # and their LSEs
            fac,
            pltpu.SemaphoreType.DMA((2, 2)),  # own / peers' loads, o / lse
        ]
    # Partials: the copies in scratch, or (in place) the whole operands.
    held = (num_q_heads + dcp * local) if in_place else num_parts * local
    vmem_bytes = (
        held * (T * D * 2 + lse_cols * 4)
        + rows * tp * 4
        + tp * rows * 4
        + T * local * D * 2
        + D * D * 2
    )
    return pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((T, local * D), BF16),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            in_specs=in_specs,
            out_specs=vmem,
            scratch_shapes=scratch_shapes,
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
    late: tuple | None = None,
) -> jax.Array:
    """This rank's heads ``[T, H / dcp, D]`` bf16, unrotated, of the LSE
    merge of the partials an attention call with `dcp_send` sent: its own
    partial ``out [H, T, D]``, ``lse [H, >= T]`` (in the call's head order,
    `order_table`) and the peers' head blocks in ``recv [dcp, H / dcp, T,
    D]``, ``recv_lse [dcp, H / dcp, >= T]``; `pairs` as the call's
    (`msa_attention_lse.DcpSend`). At `finish_in_place_applies` token counts
    the partials are read where they are (VMEM) instead of copied into the
    call's scratch first (same bits). `late` ``(late semaphores, late
    partial)`` (the call's `DcpSend.late` output and `late_part`): the last
    non-own step's block is waited for here, after the partials before it in
    the sum (same bits)."""
    num_q_heads, num_tokens, head_dim = out.shape
    dcp = recv.shape[0]
    lse_cols = recv_lse.shape[2]
    if lse.shape[1] != lse_cols:  # the call's lse lanes, padded past 128 tokens
        lse = jnp.pad(lse, ((0, 0), (0, lse_cols - lse.shape[1])))
    hadamard = jnp.asarray(msa_fp4.hadamard(head_dim).T, BF16)
    rank = jnp.asarray(rank, jnp.int32).reshape(1)
    late_args, late_kw = (), {}
    if late is not None:
        late_sem, part = late
        late_args = (late_sem,)
        late_kw = dict(late_part=part)
    y = _call(
        num_q_heads,
        num_kv_heads,
        num_tokens,
        lse_cols,
        head_dim,
        dcp,
        pairs,
        interpret,
        finish_in_place_applies(num_tokens),
        **late_kw,
    )(rank, out, lse, recv, recv_lse, hadamard, *late_args)
    return y.reshape(num_tokens, num_q_heads // dcp, head_dim)
