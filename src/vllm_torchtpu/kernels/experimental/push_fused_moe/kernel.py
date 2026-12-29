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
"""The push-dispatch fused EP MoE kernel.

v2's kernel (kernels/fused_moe/v2/kernel.py) with the activation all-gather
replaced by in-kernel pushes of each shard's routed rows into the
destination's expert slab; see `_build_push_moe_kernel`. Everything this
module does not redefine -- the expert FFN bodies, the wire epilogue, the
barrier, the table counts -- is v2's, imported unchanged.
"""

import functools
import threading
from collections.abc import Callable
from typing import NamedTuple, cast

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.experimental.push_fused_moe import plan_kernel
from vllm_torchtpu.kernels.fused_moe.v2 import host
from vllm_torchtpu.kernels.fused_moe.v2.host import (
    FP4,
    FP8,
    HIDDEN_LANE_BLOCK,
    OUT_PARITIES,
    PACK4,
    QB4,
    ROWBLK,
    align_up,
)
from vllm_torchtpu.kernels.fused_moe.v2.kernel import (
    _REF_BITCAST_JAX_VERSION,
    ACT_FNS,
    COLLECTIVE_ID,
    COMBINE_GROUP,
    COMBINE_TOKENS,
    DN,
    FP4_OUTPUT_CHUNK,
    N_PREFETCH,
    N_PUSH_TABLES,
    N_SCALE_TABLES,
    N_SLAB_TABLES,
    N_TRANSPORT_TABLES,
    N_WEIGHT_SLABS,
    WEIGHT_DMA_PRIORITY,
    _all_pairs_barrier,
    _and_nonempty,
    _CopyGroup,
    _intermediate_rows,
    _rows_wait,
    _slot_copy,
    _tile_row_scales,
    combine_step_tokens,
    density_choices,
    expert_ffn_bf16,
    expert_ffn_blockscale,
    expert_ffn_fp8,
    expert_ffn_int8,
    wire_row_and_scale,
)
from vllm_torchtpu.kernels.quantized_matmul.shared_expert import (
    shared_down_buffers,
    shared_down_finish,
    shared_down_scratch,
    shared_down_start,
)
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

# Two more scalar-prefetch tables than v2: the dispatch segment table and its
# meta row (host.push_dispatch_segments).
N_DISPATCH_TABLES = 2
# Tile heights the FFN body is emitted at (v2's HEIGHT_RUNGS, chosen for
# this build) where no ladder below applies. Each rung is a full copy of the
# body in the program text: at
# the DP16 g25 shape four rungs are 47.0k LLO bundles and two 25.7k, and the
# larger program costs more than the rows the finer ladder saves (kernel
# slope at the served g25 / g9 shapes on eight shards: 271 -> 257 and
# 130 -> 116 us a call, bit-exact).
HEIGHT_RUNGS = 2
# A decode-sized build (push_tokens <= DECODE_PUSH_TOKENS) gets its own ladder:
# its experts mostly carry a handful of rows, and the 16-row body takes about
# 0.5 us less per visited expert than the 64-row one (decode layer at the
# served DSv4.1 dims, one requesting rank, 1-7 experts on the busiest owner:
# 5.56 -> 5.0 us per expert, bit-exact); the 64 and 128 rungs keep the
# heavier tiles of a full 64-row bucket where they were.
DECODE_PUSH_TOKENS = 64
DECODE_HEIGHT_RUNGS = (16, 64, 128)
# At most SMALL_DECODE_PUSH_TOKENS rows a shard there is no 64 rung. Every
# rung body sits in the kernel's expert visit loop, which compiles to one
# instruction overlay: with a third body it is about half of the overlay
# region, and in a program of these short layers the core often waits for
# it to load. Tiles of 17-64 rows are rare at this size and run the 128-row
# body; larger decode builds have the time to load the loop and the rows to
# need the 64-row body.
SMALL_DECODE_PUSH_TOKENS = 16
SMALL_DECODE_HEIGHT_RUNGS = (16, 128)
# The small decode build's top rung runs with its output-chunk loops rolled
# (expert_ffn_blockscale_rolled), which keeps the visit loop's overlay below
# a regular overlay's size; its tiles of 17-128 rows pay the loop overhead.
# The threshold, the ladder and the rolling were measured on DSv4.1 (g48 +
# 4 replica slots, fp4); outputs are bit-identical either way.
SMALL_DECODE_ROLL_TOP_RUNG = True
# A four-bit prefill-sized build at the same tile height gets one more rung
# below 64: a 1024-token chunk on eight shards puts ~16 rows on an expert
# (6 x 1024 / 384), and the 32-row body's block-scale sums and matmul cost
# less per visit than the 64-row one's while the weight widening stays the
# same (the visit is compute-bound: its weights land before its first block
# is read). Measured at the served DSv4.1 dims (FP4, 52 slots a shard, EP8);
# a fourth rung (16, 32, 64, 128) lost more to program size than it saved.
PREFILL_HEIGHT_RUNGS = (32, 64, 128)
# Where the routing exchange's done runs inside the chip-pair shared gate_up
# (exchange_done_in_shared), it starts the gate half of visit 0's gate/up slab
# into the expert kernel's weight slots (build option w1_prefetch) once its
# weight windows are done, instead of the expert kernel at its entry.
DONE_STARTS_FIRST_GATE_HALF = True
# With it, the done also pushes this shard's rows of the first dispatch window
# (build option handed_dispatch).
DONE_DISPATCHES = True
# With that, the expert kernel loads visit 0's rows while it builds the scale
# slab, and only their scale window after it (build option early_first_rows).
EARLY_FIRST_ROWS = True
# With the gate half handed over, the gate_up kernel also copies the shared
# expert's down weight into the expert kernel's slot 1, which it fills only
# once it runs, and the down projection reads it there: the slots it holds in
# VMEM past itself leave XLA no room to stage that weight in the full decode
# program.
DONE_STAGES_SHARED_DOWN = True
# Where the expert kernel builds the decode combine's packed table (pair_tables),
# it hands it, the routing weights and the routed-token flags to the combine in
# SMEM (build option combine_smem), so the combine scalar-prefetches nothing.
COMBINE_TABLES_IN_SMEM = True
# With them, the arrival rows and their scale mirror land in VMEM outputs of the
# expert kernel (build option vmem_arrivals) that the combine reads in place.
COMBINE_ARRIVALS_IN_VMEM = True


def splits_gate_up(weight_format, inter, logical_intermediate_size):
    """Whether a build copies each gate/up slab as two halves on their own
    semaphores (trimmed padding of four-bit weights): what `w1_prefetch`
    needs."""
    return (
        weight_format == host.WeightFormat.FP4
        and logical_intermediate_size is not None
        and int(logical_intermediate_size) != inter
    )


def _acc_vm_shape(tile_m, hidden, inter):
    """expert_ffn_blockscale_rolled's f32 output buffer: one tile of either
    matmul's output."""
    return tile_m, max(2 * inter, hidden)


def _acc_vm_bytes(tile_m, hidden, inter):
    rows, cols = _acc_vm_shape(tile_m, hidden, inter)
    return rows * cols * 4


def rolled_ffn_fits(weight_format, hidden, inter, has_w1_bias):
    """Whether expert_ffn_blockscale_rolled can run this expert: four-bit
    weights, no W1 bias, and both outputs whole FP4_OUTPUT_CHUNK chunks."""
    return (
        weight_format == host.WeightFormat.FP4
        and not has_w1_bias
        and not hidden % FP4_OUTPUT_CHUNK
        and not 2 * inter % FP4_OUTPUT_CHUNK
    )


def expert_ffn_blockscale_rolled(
    act_q,
    act_scale,
    w1_block,
    w2_block,
    w1s_block,
    w2s_block,
    acc_vm,
    *,
    n_blocks1,
    n_blocks2,
    inter,
    hidden,
    qb,
    act_fn,
    logical_intermediate_size,
    static_starts1=(),
    static_starts2=(),
):
    """v2's expert_ffn_blockscale with its output-chunk loops rolled.

    The same contractions in the same order, so the same bits: each output
    chunk sums its contraction blocks exactly as the unrolled body does, and
    only where the chunk lands differs (a store into acc_vm [rows, >= the
    widest output] f32 instead of a concatenation). The program text holds
    one chunk body per loop instead of one per chunk. Chunks whose columns
    start at a `static_starts*` offset are emitted unrolled, with a static
    offset, so readers that act at a given column (a slab wait, a slab
    release) see it. w1s_block(b, n_start) / w2s_block(b, n_start) return
    contraction block b's scales for the chunk's columns, [1, chunk] f32.
    """
    chunk = FP4_OUTPUT_CHUNK
    rows = act_q.shape[0]

    def contract(lhs, rhs_block, scale_block, n_blocks, n_out, static_starts, *, down):
        def one_chunk(n_start):
            acc = None
            for b in range(n_blocks):
                active_k = qb
                kw = {}
                if down and logical_intermediate_size is not None:
                    active_k = min(qb, logical_intermediate_size - b * qb)
                    kw = dict(block_rows=active_k)
                part = lax.dot_general(
                    lhs[:, b * qb : b * qb + active_k],
                    rhs_block(b, n_start, width=chunk, **kw),
                    DN,
                    preferred_element_type=jnp.float32,
                )
                part = part * scale_block(b, n_start)
                acc = part if acc is None else acc + part
            acc_vm[:, pl.ds(n_start, chunk)] = acc

        def padded(n_start):
            return (
                not down
                and logical_intermediate_size is not None
                and (
                    logical_intermediate_size <= n_start < inter
                    or inter + logical_intermediate_size <= n_start
                )
            )

        run = []

        def flush():
            if not run:
                return
            lo, hi = run[0] // chunk, run[-1] // chunk + 1

            def body(c, carry):
                one_chunk(pl.multiple_of(c * chunk, chunk))
                return carry

            lax.fori_loop(lo, hi, body, 0)
            run.clear()

        for n_start in range(0, n_out, chunk):
            if padded(n_start):
                flush()
                acc_vm[:, pl.ds(n_start, chunk)] = jnp.zeros((rows, chunk), jnp.float32)
            elif n_start in static_starts:
                flush()
                one_chunk(n_start)
            else:
                run.append(n_start)
        flush()
        return acc_vm[:, pl.ds(0, n_out)]

    acc1 = contract(
        act_q, w1_block, w1s_block, n_blocks1, 2 * inter, static_starts1, down=False
    )
    mid_q, mid_scale = _intermediate_rows(
        acc1,
        act_scale,
        inter,
        w1s=None,
        act_fn=act_fn,
        w1b=None,
        logical_intermediate_size=logical_intermediate_size,
    )
    acc2 = contract(
        mid_q, w2_block, w2s_block, n_blocks2, hidden, static_starts2, down=True
    )
    return acc2, mid_scale


def tile_height_rungs(tile_m, override=0):
    """v2's equally spaced tile-height ladder at this build's HEIGHT_RUNGS.

    v2 emits the ladder only where a routed expert is expected to fit in one
    tile (rows_alloc <= ep * g_local * tile_m); this build always emits it,
    which is what the push dispatch was measured with. `override` (0 = the
    default HEIGHT_RUNGS) is the rung count the caller chose, or a tuple of
    rising heights ending at tile_m (DECODE_HEIGHT_RUNGS).
    """
    if isinstance(override, tuple):
        if (
            list(override) != sorted(set(override))
            or override[0] <= 0
            or override[-1] != tile_m
            or any(h % ROWBLK for h in override)
        ):
            raise ValueError(f"tile heights {override} must rise to {tile_m}")
        return override
    rungs = override or HEIGHT_RUNGS
    step = tile_m // rungs
    if rungs < 2 or step % ROWBLK or step * rungs != tile_m:
        return (tile_m,)
    return tuple(range(step, tile_m + 1, step))


def _entry_barrier_first_phase(ep):
    """_all_pairs_barrier's first phase: every shard signals every shard."""
    barrier_sem = pltpu.get_barrier_semaphore()
    for i in range(ep):
        pl.semaphore_signal(
            barrier_sem,
            inc=1,
            device_id=(jnp.int32(i),),
            device_id_type=pl.DeviceIdType.MESH,
        )
    pl.semaphore_wait(barrier_sem, ep)


def _build_push_moe_kernel(
    *,
    g_local,
    capacity,
    hidden,
    inter,
    ep,
    weight_format=host.WeightFormat.FP8,
    rhs_qb=QB4,
    ragged_rows_alloc=None,
    act_fn="silu",
    has_w1_bias=False,
    has_w2_bias=False,
    pad_scale_rows=False,
    logical_intermediate_size=None,
    trimmed_weights=False,
    push_tokens,
    sc_prepush,
    height_rungs_override=0,
    tail_barrier=True,
    hbm_staging=False,
    dispatch_ahead=1,
    single_barrier=False,
    occupied_slots=None,
    density_rows_alloc=None,
    pair_tables=None,
    tables_in_hbm=False,
    own_rows_direct=False,
    roll_top_rung=False,
    shared_down=None,
    w1_prefetch=False,
    handed_dispatch=False,
    early_first_rows=False,
    combine_smem=False,
    vmem_arrivals=False,
    payload_in_vmem=False,
):
    """Build the pallas_call and the function that invokes it.

    The v2 kernel with the activation all-gather replaced by push dispatch.
    `occupied_slots` is how many of a shard's `g_local` slots can hold rows
    (an expert layout's staging slots never do) and `density_rows_alloc` the
    slab the same token bucket gets without the layout; with both given, the
    VMEM-push choice is the unplaced build's (v2 density_choices).
    `push_tokens` is t_local: the lhs operand is only this shard's rows,
    sorted by global expert (host.local_sort_activations), and every shard
    pushes each (destination, expert) run of them as one DMA straight into
    the destination's expert slab (`dispatch_hbm`, aliased to the `slab`
    operand), in the destination's expert visit order, signalling the
    destination's per-local-expert receive semaphore. Visit positions
    [0, sc_prepush) were pushed by the SparseCore before this kernel
    (sc_dispatch.sc_dispatch_chunk_2core), so their tiles start with no wait;
    the TensorCore pushes the rest `dispatch_ahead` visit positions ahead of
    its own compute (the first window right after the head barrier, one more
    position per visit; a value of g_local or more pushes everything there),
    and waits an expert's semaphore for its pair count before loading its
    first tile. Tiles then read their rows as one contiguous slab copy, so no
    token-gather table exists. Only data movement changes: same rows, same
    math as the all-gather build.

    `pad_scale_rows` takes the four-bit scale tables as [G, rows, N] with
    rows = host.fp4_scale_rows(K, rhs_qb, padded=True): K / rhs_qb blocks
    padded to the f32 sublane tile, the [G * rows, N] row-padded flat operand
    viewed per expert. Each slot then stages an expert's whole padded table
    and the FFN reads only its first K / rhs_qb rows, so the result is the
    unpadded build's bit for bit.

    `trimmed_weights`: w1 and w2 in HBM hold only the logical intermediate's
    columns and rows (host.kernel_intermediate); the weight slots keep the
    padded `inter` layout and receive the same live columns and rows.

    `tail_barrier=False` drops the all-pairs barrier after the transport
    drain. Every write a peer makes into this shard during the call is
    counted by an exact wait before that point (dispatch rows per local
    expert, arrival rows and mirror sublanes), and this shard's own sends are
    drained, so the barrier waits for nothing this call still owes. A peer
    that leaves first next writes here only from a kernel that opens with an
    entry barrier of its own (this kernel's head barrier, the SparseCore
    pre-push's, the TensorCore routing exchange's), which holds the write
    until this shard has entered that kernel too.

    `hbm_staging=True` ships result tiles the two-hop way even where a tile
    could ship straight out of `out_vm`: each tile is committed to the HBM
    contribution slab and every (expert, destination) run is pushed once the
    visit's tiles are committed. Same bytes to the same places; what changes
    is that the remote pushes no longer hold a VMEM staging slot, so when the
    fabric is the busy resource the tile loop runs ahead of it instead of
    waiting at the slot-reuse guard. A staged build commits each tile with
    one copy into a contribution slab shaped like the expert slab, and
    pushes each visit's runs at the end of the NEXT visit, so the commits it
    waits for there have had a whole visit to land.

    `pair_tables`, plan_kernel.pair_tables_values' shape keywords as
    (name, value) pairs, builds the activation scale slab and the decode
    combine's tables inside this kernel, from the exchanged payload and the
    plan's base tables, instead of taking the slab as an operand from a
    kernel of their own: the expert weight stream starts before that work,
    which runs under the head barrier (the slab) and after the visits (the
    combine's tables). It needs `sc_prepush == 0`: the TensorCore pushes
    every visit position, the first window before it waits for the head
    barrier, into a dispatch slab and onto receive semaphores the caller
    allocated before the routing exchange's barrier (plan_kernel's
    `dispatch_slab`), so every peer they reach already holds them. It
    returns (arrivals, arrival scales, packed combine table: the arrival row,
    mirror sublane and lane of each routed pair, see combine_table_words).

    `tables_in_hbm`, with `pair_tables`: the dispatch and shard tables are HBM
    operands in plan_kernel.kernel_table_shapes' layout (as
    plan_kernel.exchange_done_side writes them) that the kernel copies into
    SMEM itself, the visit list and counts first, rather than scalar
    prefetch, which waits for every table before the body: the weight stream
    starts once those two have landed, the rest landing under it.

    `own_rows_direct=True`, on a staged build whose TensorCore pushes visit
    positions (`hbm_staging`, no `pair_tables`): this shard's rows for its own
    experts never move HBM to HBM. Its tiles read them from `lhs` instead of
    the dispatch slab, and each tile writes its share of the shard's own
    results from `out_vm` into the arrival buffer when it commits, instead of
    a hop from the contribution slab after the visit. Local HBM-to-HBM copies
    issued from a kernel holding this much VMEM run at a few tens of GB/s,
    while HBM-VMEM copies run at full rate. Same rows, same bytes landed.

    `single_barrier=True` opens with the first phase of the all-pairs entry
    barrier only. The second phase guards the barrier semaphore against a
    peer that races into this kernel's next call while this shard still
    waits in this one; the layer's routing exchange stands between any two
    calls, and a peer leaves it only once this shard's row has landed, which
    this shard sends only after leaving this call.

    `shared_down` = (tokens, hidden, intermediate, down window, stream
    depth, DMAs per window) runs the shared expert's down projection
    (shared_expert.shared_down_start / shared_down_finish) after this
    shard's visits and dispatch sends, before the transport drain: a shard
    whose visits end before its peers' results arrive computes it while it
    would otherwise wait. Its inputs are the gate_up_only kernel's (hq, hs)
    and the down weight and scales; it returns the shared expert's output
    [tokens, hidden] bf16 after the transport outputs (the fused kernel's
    bits). Its weight windows are started after the first expert weights.

    `w1_prefetch`, with `tables_in_hbm` and split gate/up halves: the eleven
    tables arrive in SMEM rather than HBM (nothing to copy at entry), the
    gate/up weight slots and their two semaphore arrays are operands
    (`w1_prefetched` in the returned function) rather than scratch, and slot 0
    already holds, or is receiving, the gate half of visit 0's gate/up slab:
    whoever built the visit list (plan_kernel.exchange_done_side) started that
    copy before this kernel's entry, which starts the up half first. The
    returned function's `w1_prefetch` attribute (W1Prefetch) is what that
    caller needs: the buffer's shape and dtype, and the copies to start.

    `handed_dispatch`, with `w1_prefetch`: the caller has pushed this shard's
    rows of the first dispatch window (visit positions below dispatch_ahead)
    on a send semaphore it hands over (`w1_prefetched`'s fourth operand); the
    kernel skips that window and drains the semaphore with its own sends.
    `early_first_rows`, with `handed_dispatch`: visit 0's rows, which came
    with that window, are loaded while the scale slab is built, and only
    their scale window after it.
    `combine_smem`, with `pair_tables`: the packed combine table is an SMEM
    output, followed by two more, the routing weights [t_local * topk] f32
    and the routed-token flags [t_local] i32 that the call takes as
    `combine_inputs` (in VMEM) and copies through: the decode combine's
    scalar-indexed operands, handed to it in SMEM (smem_tables).
    `vmem_arrivals`, with `combine_smem`: the arrival rows and their scale
    mirror are VMEM outputs, which every result transport writes (the peers'
    remote copies included) and the decode combine reads in place.
    `payload_in_vmem`, with `pair_tables`: the exchanged payload (the pair
    tables' first operand) is a VMEM operand, where a `route` exchange start
    lands it.
    """
    if dispatch_ahead < 1:
        raise ValueError(
            f"dispatch_ahead {dispatch_ahead} must be at least 1: a visit "
            "position is pushed before the visit that reads it"
        )
    if pad_scale_rows and weight_format != host.WeightFormat.FP4:
        raise ValueError(
            "pad_scale_rows describes the four-bit block-scale tables; "
            f"weight format {weight_format!r} has none"
        )
    if act_fn not in ACT_FNS:
        raise NotImplementedError(
            f"the fused EP MoE kernel fuses {ACT_FNS}; got {act_fn!r}"
        )
    # The kernel reads its tiles out of the pushed expert slab, and ships
    # results over an all-to-all carrying unweighted rows; it returns
    # (arrival rows, arrival scales f32). The element type of the staging and
    # of the wire is the weight format's, not a literal here.
    form = host.weight_form(weight_format)
    rhs_packed4 = weight_format == host.WeightFormat.FP4
    if (
        logical_intermediate_size is not None
        and int(logical_intermediate_size) != logical_intermediate_size
    ):
        raise ValueError("logical intermediate size must be an integer")
    effective_inter = (
        inter if logical_intermediate_size is None else int(logical_intermediate_size)
    )
    trim_gate_up_padding = effective_inter != inter
    if trim_gate_up_padding and (
        not rhs_packed4
        or rhs_qb != 512
        or has_w1_bias
        or effective_inter <= 0
        or effective_inter >= inter
        or effective_inter % 256
        or inter - effective_inter >= rhs_qb
    ):
        raise ValueError(
            "logical intermediate optimization requires FP4/G512, no W1 bias, "
            "a positive 256-aligned logical size, and less than one trailing G512 block"
        )
    if trimmed_weights and not trim_gate_up_padding:
        raise ValueError("trimmed weights need a logical intermediate below inter")
    # This is the last N column read, not the end of the physical allocation.
    w1_last_valid_column = inter + effective_inter
    # The trimmed gate/up slab is two copies, the gate columns then the up
    # columns, and the contraction reads every gate column before the first up
    # column. Each half gets its own semaphore and is waited where its first
    # column is read, so the gate columns are contracted while the up half is
    # still landing.
    split_gate_up = splits_gate_up(weight_format, inter, logical_intermediate_size)
    if early_first_rows and not handed_dispatch:
        raise ValueError("early_first_rows comes with handed_dispatch")
    if combine_smem and pair_tables is None:
        raise ValueError("combine_smem comes with pair_tables")
    if vmem_arrivals and not combine_smem:
        raise ValueError("vmem_arrivals comes with combine_smem")
    if payload_in_vmem and pair_tables is None:
        raise ValueError("payload_in_vmem comes with pair_tables")
    if handed_dispatch and not w1_prefetch:
        raise ValueError("handed_dispatch comes with w1_prefetch")
    if w1_prefetch and not (tables_in_hbm and split_gate_up):
        raise ValueError("w1_prefetch needs tables_in_hbm and split gate/up halves")
    if roll_top_rung and not rolled_ffn_fits(weight_format, hidden, inter, has_w1_bias):
        raise ValueError(
            "roll_top_rung needs four-bit weights, no W1 bias and outputs of "
            f"whole {FP4_OUTPUT_CHUNK}-column chunks"
        )

    # The weight prefetch distance and the slot count it needs are chosen
    # below, once the shapes they are sized against have been checked: they
    # are a property of THIS build and not of the process, so everything
    # here reads the two locals and nothing reads a module constant.
    #
    # Everything from here to the ragged-stride check below tests a value
    # that came IN from the caller -- a model shape, a mesh width, a serving
    # config -- so each one refuses rather than asserts. An assert is the
    # right tool for this function's own arithmetic, like the slot relation
    # below, and the wrong tool for the caller's operands: `python
    # -O` and PYTHONOPTIMIZE are ordinary things to find in a container
    # image, and under them an assert lets the illegal configuration build
    # and be cached.
    if capacity % ROWBLK:
        raise ValueError(
            f"tile height {capacity} is not a whole number of {ROWBLK}-row "
            "blocks, which is the unit every transport here moves"
        )
    if rhs_packed4:
        # Tested before the modulo below rather than after it: every other
        # guard in this span was converted from an assert so that a caller's
        # operand is refused by name, and a block size of zero divided by
        # the operand first and came back as a ZeroDivisionError.
        if rhs_qb < 1:
            raise ValueError(
                f"the four-bit block size is {rhs_qb}; it is the number of "
                "contraction rows one weight scale covers and there is no "
                "block smaller than one row"
            )
        if hidden % rhs_qb or inter % rhs_qb:
            raise ValueError(
                f"the four-bit block size {rhs_qb} has to divide both "
                f"hidden={hidden} and inter={inter}; the kernel blocks BOTH "
                "matmuls at one block size"
            )
        # Packed rows per k-block must land on the u32 sublane tile.
        if rhs_qb % (host.U32_SUBLANE_TILE * PACK4):
            raise ValueError(
                f"the four-bit block size {rhs_qb} is not a whole number of "
                f"the packed-weight row tile "
                f"({host.U32_SUBLANE_TILE * PACK4} rows): {PACK4} four-bit "
                f"values pack into a 32-bit word and those words tile to "
                f"{host.U32_SUBLANE_TILE} sublanes"
            )
    # The widening chunk has to tile both contractions exactly.
    if weight_format == host.WeightFormat.INT8 and (
        hidden % host.WIDEN_KCHUNK or inter % host.WIDEN_KCHUNK
    ):
        raise ValueError(
            f"integer weights widen one {host.WIDEN_KCHUNK}-row "
            f"contraction chunk at a time, which has to divide both "
            f"hidden={hidden} and inter={inter}"
        )
    # True-length remote pushes: out_vm, contrib and recv take the per-row
    # [rows, lane blocks, 128] geometry, which row-granular offsets require.
    if (
        hidden < HIDDEN_LANE_BLOCK
        or hidden % HIDDEN_LANE_BLOCK
        or hidden > host.HIDDEN_MAX_BLOCKS * HIDDEN_LANE_BLOCK
    ):
        raise ValueError(
            f"hidden {hidden} is not between one and "
            f"{host.HIDDEN_MAX_BLOCKS} whole {HIDDEN_LANE_BLOCK}-lane "
            "blocks, which the per-row transport geometry requires"
        )
    # The intermediate axis had no floor at all, so an expert whose FFN has
    # no intermediate channels built a program and cached it: the estimate
    # for it clears the budget comfortably and every divisibility check
    # passes, because zero is a whole number of everything. The floor is one
    # lane block, the same rule and the same reason as the hidden axis
    # above -- an intermediate narrower than the vector unit's lane count is
    # not an FFN, and the diagnostic an operator eventually receives names a
    # reduction or a reshape rather than the weight that was empty.
    if inter < HIDDEN_LANE_BLOCK:
        raise ValueError(
            f"inter {inter} is narrower than one {HIDDEN_LANE_BLOCK}-lane "
            "block; an expert whose FFN has no intermediate channels to "
            "speak of is not a layer this kernel can serve"
        )
    lane_blocks = host.row_lane_blocks(hidden)
    has_scales = form.has_scales
    has_act_scale = form.quantized_activations
    # The prefetch schedule this build can afford: the deepest runway whose
    # nbuf copies of one expert still leave the rest of the buffers inside
    # the budget, walked down from the ceiling one slot at a time. Every
    # operand it is sized against has been checked above, which is why the
    # choice is made here and not at the head of the function.
    # VMEM beside what the estimate covers: the rolled top rung's acc_vm and
    # the shared expert's down projection inputs in flight. The down's
    # staging (shared_down_finish's scoped products and outputs, 6 MiB at
    # 1024 rows) is not counted: the estimate takes every tile-body value as
    # live at once, and the served builds compile at the depth it picks with
    # the staging (a shape that does not fit fails to compile).
    reserved = _acc_vm_bytes(capacity, hidden, inter) if roll_top_rung else 0
    if shared_down is not None:
        sd_t, sd_k, sd_inter, sd_width, sd_depth, sd_split = shared_down
        sd_kw = dict(down_width=sd_width, depth=sd_depth)
        info = pltpu.get_tpu_info()
        reserved += sum(
            host.array_vmem_bytes(shape, dtype, info)
            for shape, dtype in shared_down_buffers(sd_t, sd_k, sd_inter, **sd_kw)
        )
        sd_scratch = shared_down_scratch(sd_t, sd_k, sd_inter, **sd_kw)
    slots = host.fit_weight_slots(
        g_local,
        capacity,
        hidden,
        inter,
        weight_format=weight_format,
        rhs_qb=rhs_qb,
        has_w1_bias=has_w1_bias,
        has_w2_bias=has_w2_bias,
        limit=host.vmem_limit() - reserved if reserved else None,
    )
    prefetch_distance = slots.distance
    nbuf = slots.nbuf
    # The relation the whole schedule rests on: a refill writes its slot
    # while the readers of `distance` earlier experts are still live, so
    # distance + 1 consecutive experts have to occupy distinct slots. This
    # function's own arithmetic, hence an assert.
    assert 0 <= prefetch_distance < nbuf, (
        f"weight prefetch distance {prefetch_distance} must satisfy "
        f"0 <= distance < nbuf={nbuf}, so that distance + 1 consecutive "
        "experts occupy distinct weight slots"
    )
    # Distance zero has no runway: one slot, and a visit starts its own
    # weights and then waits on them. Every prefetch site below is switched
    # on this rather than deleted, because the two schedules differ only in
    # WHERE the start happens -- a visit ahead, or at the visit's own head.
    prefetches = prefetch_distance > 0
    if w1_prefetch and not prefetches:
        # Without a runway each visit starts its own weights (slot 0's too).
        raise ValueError("w1_prefetch needs a weight prefetch distance")

    # Whether each expert's weights are waited by the block that first reads
    # it rather than waiting at the beginning of each expert's visit.
    # fp4, fp8 expert FFN are running different code paths. This flag can
    # be activated only for fp4 expert FFN now. But the idea should be
    # applicable to fp8 expert FFN as well.
    streams_weights = rhs_packed4
    # Whether issue async copy the NEXT expert's weights as soon as we finish
    # reading the current expert's weights, instead of at the beginning of the
    # next expert's visit.
    #
    # The overlap is free in VMEM, because the next start writes the slot its
    # reader has just finished with: for example gate/up is dead from the
    # last gate/up block of an expert's last tile, which is overlapped with
    # a whole down matmul plus an epilogue.
    starts_next_weights = streams_weights and not prefetches
    if rhs_packed4:
        # Asked here, beside the other device reads, because the packed
        # four-bit layout is the one place a written-down device fact and a
        # queried one have to agree: the block-size check above uses the
        # constant and the buffers the accounting just sized used the
        # record.
        host.check_u32_sublane_tile()
    # The only thing standing between an over-budget model and a kernel that
    # will not fit. It must not be strippable. What it refuses is now only
    # what the descent above could not rescue: the figures it quotes are the
    # ones at distance zero, where the weight slabs are a single expert and
    # there is no runway left to give back.
    if not slots.fits:
        raise ValueError(
            f"the kernel's VMEM buffers need "
            f"{slots.vmem_bytes / 2**20:.1f}MiB, over the "
            f"{slots.limit / 2**20:.1f}MiB budget, for {g_local} local experts "
            f"of {hidden}x{inter} at capacity={capacity} with the weight "
            f"prefetch already given up (nbuf={nbuf}, one expert of weight "
            f"slabs). Nothing further is bought by shortening the runway; "
            f"the remaining levers are the tile height, the expert shape and "
            f"the number of local experts"
        )
    if prefetch_distance < host.MAX_WEIGHT_PREFETCH_DISTANCE:
        logger.info(
            "fused EP MoE: %d local experts of %dx%d at capacity=%d fit at "
            "prefetch distance %d (%d weight slots, %.1fMiB of a %.1fMiB "
            "budget), below the ceiling of %d",
            g_local,
            hidden,
            inter,
            capacity,
            prefetch_distance,
            nbuf,
            slots.vmem_bytes / 2**20,
            slots.limit / 2**20,
            host.MAX_WEIGHT_PREFETCH_DISTANCE,
        )
    # ragged_rows_alloc must cover every tile READ as well as every commit
    # -- the shard's total rows plus tile_m, aligned to tile_m -- because a
    # tail tile reads a full window.
    if (
        ragged_rows_alloc is None
        or ragged_rows_alloc % ROWBLK
        or ragged_rows_alloc % capacity
    ):
        raise ValueError(
            f"ragged_rows_alloc {ragged_rows_alloc} must be a whole number "
            f"of both {ROWBLK}-row blocks and {capacity}-row tiles, because "
            "a tail tile reads a full window past the shard's last row"
        )
    tile_m = capacity  # the tile height IS the capacity
    tile_blocks = tile_m // ROWBLK
    # The mirror's unit is a tile, the run tables' unit is a block, and the
    # kernel converts between them with a shift.
    tile_block_shift = host.pow2_shift(tile_blocks, "tile_m // ROWBLK")
    tile_shift = host.pow2_shift(tile_m, "tile_m")
    height_rungs = tile_height_rungs(tile_m, height_rungs_override)
    # The contribution slab exists for one reason: to give the push an HBM
    # source. A tile is computed into `out_vm`, copied to `contrib_hbm`, then
    # read straight back out of it by the push that ships it -- two local
    # passes and, at the small buckets, about a quarter of the visit's DMA
    # enqueues, for a buffer nothing else reads. Where a build's experts are
    # expected to fit inside one tile -- the bound density_choices checks --
    # the tile can be shipped from `out_vm` itself, deleting the commits, the
    # drain that gates them and the slab's traffic.
    # It costs a staging buffer that stays live until the wire has read it,
    # which is why a build whose visits carry several tiles keeps the slab:
    # there the wire is the busy resource and the round trip is what keeps
    # the tile loop off it.
    #
    # This subsumes the deferred commit drain the same bound used to select:
    # deferring a wait one visit is worth nothing once the wait is gone.
    _, dense = density_choices(
        tile_m, ragged_rows_alloc, g_local, ep, occupied_slots, density_rows_alloc
    )
    push_from_vmem = not hbm_staging and dense
    ls_window_rows = host.act_scale_window_rows(tile_m)
    # A segment word packs dest << 24 | local expert << 16 | rows.
    if push_tokens >= 1 << 16 or ep > 128 or g_local > 256:
        raise ValueError("push dispatch packs token/expert/dest into one i32")
    if not 0 <= sc_prepush <= g_local:
        raise ValueError(f"sc_prepush {sc_prepush} must be in [0, g_local={g_local}]")
    n_segs = ep * g_local
    # The dispatch window pushed before the visits (the head's).
    first_window = min(dispatch_ahead, g_local)
    # Whether the TensorCore pushes any visit position at all: with
    # sc_prepush == g_local the SparseCore delivered every one.
    tc_dispatch = sc_prepush < g_local
    n_prefetch = N_PREFETCH + N_DISPATCH_TABLES
    fused_tables = pair_tables is not None
    # Own rows bypass the slab only where the TensorCore issues their dispatch
    # copy and the contribution slab exists (see `own_rows_direct`).
    own_direct = (
        bool(own_rows_direct) and hbm_staging and tc_dispatch and not fused_tables
    )
    if fused_tables:
        if sc_prepush or not has_act_scale:
            raise ValueError(
                "in-kernel pair tables need sc_prepush 0 and quantized activations"
            )
        pair_tables = dict(pair_tables)
        pt_replicas = int(pair_tables.get("replicas", 0))
        pt_scale_rows = int(pair_tables["scale_rows"])
        pt_rb_rows = -(-int(pair_tables["e_total"]) // 128)
        pt_t, pt_k = int(pair_tables["t_local"]), int(pair_tables["topk"])
        pt_pay_rows = plan_kernel.pair_payload_rows(pt_t, pt_k) + 1
        ctab_words = combine_table_words(pt_t, pt_k)
    # The dispatch slab is an operand where someone else allocated it: the
    # SparseCore pre-push, or (pair_tables) the routing exchange's start.
    slab_operand = sc_prepush > 0 or fused_tables
    if shared_down is not None and fused_tables:
        raise ValueError("shared_down serves the steps without pair tables")
    if tables_in_hbm:
        if not fused_tables:
            raise ValueError("HBM tables come with the in-kernel pair tables")
        tab_first, tab_rest = plan_kernel.kernel_table_shapes(ep, g_local)

    def dispatch_window(
        dpairs_sm, dmeta_sm, lhs_hbm, dispatch_hbm, dsems, dsend_sem, me, lo_v, hi_v,
        unrolled=False,
    ):  # fmt: skip
        """Push the (dest, expert) segments of visit positions [lo_v, hi_v) of
        this shard's rows (lhs_hbm) into the destinations' expert slabs
        (dispatch_hbm), signalling their receive semaphores; never blocks.
        Destinations are staggered by rank (d = me + 1, me + 2, ...) like the
        SparseCore pre-push, so the shards do not all hit the same peer first.
        With `unrolled` a position's destinations are issued straight-line."""

        def one(p, c):
            a = dpairs_sm[p]
            n = jnp.bitwise_and(a, 65535)

            @pl.when(n > 0)
            def _():
                dest = jnp.right_shift(a, 24)
                el = jnp.bitwise_and(jnp.right_shift(a, 16), 255)
                src = lhs_hbm.at[pl.ds(dpairs_sm[n_segs + p], n)]
                dst = dispatch_hbm.at[pl.ds(dpairs_sm[2 * n_segs + p], n)]

                # Local destinations are a local HBM copy on the same
                # receive semaphore, unless the tiles read them from lhs.
                if not own_direct:

                    @pl.when(dest == me)
                    def _():
                        pltpu.make_async_copy(src, dst, dsems.at[el]).start(priority=0)

                @pl.when(dest != me)
                def _():
                    pltpu.make_async_remote_copy(
                        src_ref=src,
                        dst_ref=dst,
                        send_sem=dsend_sem,
                        recv_sem=dsems.at[el],
                        device_id=(dest,),
                        device_id_type=pl.DeviceIdType.MESH,
                    ).start(priority=0)

            return c

        def one_v(v, c_v):
            base_p = v * ep

            def one_d(d, c_d):
                return one(base_p + lax.rem(d + me + 1, ep), c_d)

            if unrolled:
                for d in range(ep):
                    c_v = one_d(d, c_v)
                return c_v
            return lax.fori_loop(0, ep, one_d, c_v)

        # A shard with no routed rows (a DP-idle one) has nothing to walk.
        @pl.when(dmeta_sm[2 * g_local + 2] > 0)
        def _():
            lax.fori_loop(lo_v, hi_v, one_v, jnp.int32(0))

    def w1_slot_copy(w1_hbm, w1_vm, w1_sems, w1_up_sems, expert, slot, half=None):
        """The gate/up weight slab of `expert` (w1_hbm in its streamed view),
        into weight slot `slot`; with `half` (0 gate, 1 up) only that half's
        copy."""
        if split_gate_up:
            # The gate/up contractions never read either half's padded
            # columns [effective_inter, inter): copy the two live column
            # ranges only, each on its own semaphore. Trimmed weights
            # hold the up half right after the gate half's live columns.
            up_src = effective_inter if trimmed_weights else inter
            halves = ((0, 0, w1_sems), (up_src, inter, w1_up_sems))
            if half is not None:
                halves = halves[half : half + 1]
            copies = tuple(
                pltpu.make_async_copy(
                    w1_hbm.at[expert, :, pl.ds(src, effective_inter)],
                    w1_vm.at[slot, :, pl.ds(dst, effective_inter)],
                    sems.at[slot],
                )
                for src, dst, sems in halves
            )
            return copies[0] if half is not None else _CopyGroup(copies)
        return _slot_copy(w1_hbm.at[expert], w1_vm, w1_sems, slot)

    def kernel(*refs):
        it = iter(refs)
        # Block-unit transport tables, from shard_transport_tables_in_blocks
        # (transposed, see below).
        # Three of that builder's tables are the same array as another it
        # already ships, so each arrives once and the duplicates are derived
        # here instead of being prefetched again:
        #   push_src == contrib_off  -- a push reads its source at the offset
        #     the commit wrote it to;
        #   push_len == commit_len   -- `region_rows` IS `run_rows_aligned`
        #     reshaped, so slicing either at this shard gives one array;
        #   recv_row_off == push_dst << ROWBLK_SHIFT -- `recv_base` is a cumsum
        #     of ALIGNED run lengths, so the row offset is the block offset in
        #     rows. Asserted over eight shards and several routings by
        #     tests/kernels/fused_moe/test_fused_ep_moe_v2_tables.py; that test
        #     is what keeps this derivation honest if recv_base ever changes to
        #     track true lengths.
        # All five per-(expert, destination) tables arrive [ep, g_local]: a
        # scalar-prefetched table pads every row to a full lane tile in SMEM,
        # so the long axis goes on the lanes (20 KB of entry DMA for the five
        # in place of 143 KB at g_local 52).
        if tables_in_hbm:
            # Only the rank is prefetched: the tables are HBM operands copied
            # into SMEM scratch (unpacked with the scratch) at entry.
            rank_sm = next(it)
        else:
            (commit_start_sm, commit_len_sm, contrib_off_sm, push_dst_sm) = (
                next(it) for _ in range(N_TRANSPORT_TABLES)
            )
            # Row-unit push table, from shard_push_tables_in_rows (transposed).
            (true_rows_sm,) = (next(it) for _ in range(N_PUSH_TABLES))
            # (rows, base) i32 [G] row-unit tables from shard_expert_slabs.
            (expert_rows_sm, expert_base_sm) = (next(it) for _ in range(N_SLAB_TABLES))
            # visit_sm[visit_i] is the real expert at compacted step visit_i.
            visit_sm = next(it)
            # The five counts, each still spread over the expert-parallel axis.
            counts_sm = next(it)
            # This shard's expert-parallel index, as data rather than
            # `lax.axis_index` -- see N_RANK_TABLES.
            rank_sm = next(it)
            # Segment table, entry v * ep + d = destination d's v-th visited
            # expert: [dest << 24 | local expert << 16 | rows (S), source row in
            # lhs (S), destination slab row (S)], S = ep * g_local.
            dpairs_sm = next(it)
            # [visit positions (1), unused (g_local), receive rows by local
            #  expert (g_local), remote rows this TensorCore pushes (1), rows
            #  sent (1)].
            dmeta_sm = next(it)

        def count(row):
            """Close one count's reduction on the scalar core.

            The host stopped a step early and left `ep` lanes to add. `ep`
            is a build-time constant, so this is a fixed run of scalar
            loads and adds: no loop, no dynamic bound, and nothing that
            reaches vector memory.
            """
            total = counts_sm[row, 0]
            for d in range(1, ep):
                total = total + counts_sm[row, d]
            return total

        if not tables_in_hbm:
            # Consumed at the head and all through the visit loop, so it is
            # closed once here. The transport totals are closed in the drain
            # instead, where they are read, because that is the end of the
            # kernel and their arithmetic has everything before it to hide in.
            n_visit = count(host.COUNT_VISITS)
            # No destination visits an expert at or past this position, so every
            # segment there is empty and the dispatch loops stop at it.
            n_pos = dmeta_sm[0]
        # lhs_hbm is this shard's own rows sorted by global expert, the
        # source of every dispatch push. The wire never ships the topk
        # weight, so it is not an operand.
        lhs_hbm = next(it)
        # The activation row scale exists only where the rows were quantized.
        ls_hbm = next(it) if has_act_scale and not fused_tables else None
        w1_hbm, w2_hbm = (next(it) for _ in range(2))
        # The weight scale tables exist only where the weights carry scales.
        w1s_hbm = next(it) if has_scales else None
        w2s_hbm = next(it) if has_scales else None
        # Optional per-expert bias tables, one row per local expert, in the
        # same [G, N] layout as the per-channel weight scales beside them.
        w1b_hbm = next(it) if has_w1_bias else None
        w2b_hbm = next(it) if has_w2_bias else None
        if rhs_packed4:
            # Packed-u32 weight stream: the four-bit [G, K, N] refs viewed as
            # [G, K//8, N] uint32, so the DMA moves half the bytes. This is
            # the ref-level view, and it is a PRIVATE jax method -- Pallas
            # exports pltpu.bitcast for the value-level widening below but
            # has no public equivalent for a ref. It carries no deprecation
            # entry, so if it moves it fails as a bare AttributeError from
            # inside a kernel body. Say what happened instead.
            if not hasattr(w1_hbm, "bitcast"):
                raise NotImplementedError(
                    f"the four-bit weight stream views a memory ref as "
                    f"packed 32-bit words through the private "
                    f"{type(w1_hbm).__name__}.bitcast, which the installed "
                    f"jax {jax.__version__} no longer carries; this kernel "
                    f"was built against jax {_REF_BITCAST_JAX_VERSION}. "
                    "There is no public Pallas equivalent for a ref-level "
                    "bitcast, so this needs a port rather than a rename."
                )
            w1_hbm = w1_hbm.bitcast(jnp.uint32)
            w2_hbm = w2_hbm.bitcast(jnp.uint32)
        if slab_operand:
            next(it)  # slab_in, aliased to dispatch_hbm (output 4)
        if tables_in_hbm:
            # In SMEM already where the gate/up slots are handed over too.
            tab_hbm = [next(it) for _ in tab_first + tab_rest]
        if fused_tables:
            # The pair tables' inputs: the exchanged payload, the plan's
            # arrival / mirror / run bases and the copy-choice flags.
            pt_hbm = [next(it) for _ in range(4 + bool(pt_replicas))]
            dsems = next(it)  # [g_local] receive, one per local expert
        if w1_prefetch:
            # The gate/up weight slots (written through their aliased output)
            # and the slots' semaphores, slot 0's copy already started.
            next(it)
            w1_sems_in, w1_up_sems_in = next(it), next(it)
            # The remote dispatch sends' semaphore, the first window's sends
            # already on it (handed_dispatch).
            dsend_in = next(it) if handed_dispatch else None
        if shared_down is not None:
            # (hq, hs, w2, s2): the shared expert's intermediate and down weight.
            sd_hbm = [next(it) for _ in range(4)]
        if combine_smem:
            # The combine's routing weights [t_local * topk] and routed-token
            # flags [t_local], in VMEM (where XLA builds them), copied through
            # to its SMEM operands.
            cw_in = [next(it) for _ in range(2)]
        recv_hbm = next(it)
        rscl_hbm = next(it)
        # A `push_from_vmem` build writes neither of these: they stay operands
        # for their row geometry, which the send waits count bytes against.
        contrib_hbm = next(it)
        cscl_hbm = next(it)
        # The expert slab [ragged_rows_alloc, lane blocks, 128] every shard
        # pushes its routed rows into; the SparseCore pre-push filled the
        # first sc_prepush visit positions before the kernel started.
        dispatch_hbm = next(it)
        if fused_tables:
            # The decode combine's tables (_build_combine_decode_kernel's
            # packed form): rows 0-2 = arrival row, mirror sublane, lane.
            ctab_o = next(it)
            cw_o = [next(it) for _ in range(2)] if combine_smem else []
        if shared_down is not None:
            sd_out = next(it)
        if w1_prefetch:
            w1_vm = next(it)
        # In vmem_scratch_arrays order, which is what the scratch list is
        # built from: staging, weights, scale tables where they exist, the
        # bias tables each build asked for, the activation row scale where
        # it exists, then the wire buffer and its scale mirror.
        if w1_prefetch:
            lhs_vm, w2_vm = next(it), next(it)
        else:
            (lhs_vm, w1_vm, w2_vm) = (next(it) for _ in range(3))
        w1s_vm = next(it) if has_scales else None
        w2s_vm = next(it) if has_scales else None
        w1b_vm = next(it) if has_w1_bias else None
        w2b_vm = next(it) if has_w2_bias else None
        ls_vm = next(it) if has_act_scale else None
        out_vm = next(it)
        oscl_vm = next(it)  # [parities, tile blocks, ROWBLK] f32
        if w1_prefetch:
            lhs_sems, w2_sems = next(it), next(it)
            w1_sems, w1_up_sems = w1_sems_in, w1_up_sems_in
        else:
            lhs_sems, w1_sems, w2_sems = (next(it) for _ in range(3))
            w1_up_sems = next(it) if split_gate_up else None
        w1s_sems = next(it) if has_scales else None
        w2s_sems = next(it) if has_scales else None
        cp_sem = next(it)
        if not fused_tables:
            dsems = next(it)  # [g_local] receive, one per local expert
        dsend_sem = dsend_in if handed_dispatch else next(it)  # remote dispatch sends
        # One send sem per out_vm parity: with a shared sem the other parity's
        # bytes could satisfy a wait, and order is not promised. Where the
        # tile ships itself, the parity's own sem is what says the wire has
        # finished reading the staging slot, so the same split does double
        # duty -- it guards reuse as well as the final drain.
        if push_from_vmem:
            # Own-destination rows ride the remote sems: for either copy the
            # semaphore fires once the SOURCE has been read, which is exactly
            # what the reuse guard needs, and only this parity signals it.
            send_sems, recv_sem = (next(it) for _ in range(2))
            # Scale-mirror DMAs need their own sems: waits are per-buffer.
            send_scl_sems, recv_scl_sem = (next(it) for _ in range(2))
            commit_sems = commit_scl_sems = None
            mehop_sem = mehop_scl_sem = None
        else:
            commit_sems, send_sem, recv_sem = (next(it) for _ in range(3))
            (commit_scl_sems, send_scl_sem, recv_scl_sem) = (next(it) for _ in range(3))
            # Never cp_sem: its start+wait users must not consume these.
            # (own_direct's own run rides the commit sems instead.)
            if own_direct:
                mehop_sem = mehop_scl_sem = None
            else:
                mehop_sem = next(it)
                mehop_scl_sem = next(it)

        if fused_tables:
            pt_vm = [next(it) for _ in range(4 + bool(pt_replicas))]
            slab_vm = next(it)
            ctab_vm = next(it)
            pt_sem = next(it)
            cw_sem = next(it) if combine_smem else None
        if tables_in_hbm:
            tab_src = iter(tab_hbm) if w1_prefetch else it
            visit_sm, counts_sm = (next(tab_src) for _ in tab_first)
            (commit_start_sm, commit_len_sm, contrib_off_sm, push_dst_sm,
             true_rows_sm, expert_rows_sm, expert_base_sm, dpairs_sm,
             dmeta_sm) = (next(tab_src) for _ in tab_rest)  # fmt: skip
            tab_sm = (visit_sm, counts_sm, commit_start_sm, commit_len_sm,
                      contrib_off_sm, push_dst_sm, true_rows_sm, expert_rows_sm,
                      expert_base_sm, dpairs_sm, dmeta_sm)  # fmt: skip
            if not w1_prefetch:
                tab_sems = next(it)  # the first tables, the rest
        # Per local expert: this shard's own row count, its first row in lhs
        # and its first row in the slab, for the visit positions it pushes.
        own_sm = next(it) if own_direct else None
        acc_vm = next(it) if roll_top_rung else None
        sd_vm = [next(it) for _ in sd_scratch] if shared_down is not None else None
        ls_src = slab_vm if fused_tables else ls_hbm

        me = rank_sm[0, 0]

        def sync(src, dst):
            """Copy `src` into `dst` and wait for it before returning."""
            copy = pltpu.make_async_copy(src, dst, cp_sem)
            copy.start()
            copy.wait()

        def w1_copy(expert, slot, half=None):
            """The gate/up weight slab of `expert`, into weight slot `slot`;
            with `half` (0 gate, 1 up) only that half's copy."""
            return w1_slot_copy(w1_hbm, w1_vm, w1_sems, w1_up_sems, expert, slot, half)

        def w2_copy(expert, slot):
            """The down weight slab of `expert`, into weight slot `slot`."""
            if rhs_packed4 and trim_gate_up_padding:
                # C03's down contractions never read the padded K tail.
                # Start and wait use the same shortened descriptor and bytes.
                packed_active = effective_inter // PACK4
                return pltpu.make_async_copy(
                    w2_hbm.at[expert, pl.ds(0, packed_active), :],
                    w2_vm.at[slot, pl.ds(0, packed_active), :],
                    w2_sems.at[slot],
                )
            return _slot_copy(w2_hbm.at[expert], w2_vm, w2_sems, slot)

        def w1s_copy(expert, slot):
            assert w1s_hbm is not None
            return _slot_copy(w1s_hbm.at[expert], w1s_vm, w1s_sems, slot)

        def w2s_copy(expert, slot):
            assert w2s_hbm is not None
            return _slot_copy(w2s_hbm.at[expert], w2s_vm, w2s_sems, slot)

        def weight_starts(expert, slot, gate=True):
            """Start every buffer slot `slot` holds for `expert`.

            In the order the body consumes them, which is also the order a
            single DMA queue will retire them -- WEIGHT_DMA_PRIORITY selects
            a queue, it does not reorder within one. The scale tables go
            first: they are half a megabyte and the first contraction block
            needs them, so they are all a streamed visit's head waits for.
            """
            if has_scales:
                w1s_copy(expert, slot).start(priority=WEIGHT_DMA_PRIORITY)
                w2s_copy(expert, slot).start(priority=WEIGHT_DMA_PRIORITY)
            # gate=False: the gate half was started by the caller (w1_prefetch).
            w1_copy(expert, slot, half=None if gate else 1).start(
                priority=WEIGHT_DMA_PRIORITY
            )
            w2_copy(expert, slot).start(priority=WEIGHT_DMA_PRIORITY)

        def weight_waits(expert, slot):
            """Wait for what the expert's first block needs.

            A streamed slab is not waited for here: its wait sits in the block
            that first reads it, where the wire has had longest to deliver, so
            this head waits for the scale tables alone. Every other format
            takes the slab in one matmul and keeps the whole-slab head wait.
            """
            if not streams_weights:
                w1_copy(expert, slot).wait()
                w2_copy(expert, slot).wait()
            if has_scales:
                w1s_copy(expert, slot).wait()
                w2s_copy(expert, slot).wait()

        def prologue():
            """Land the resident tables and start the first weight refills."""
            if has_w1_bias:
                sync(w1b_hbm, w1b_vm)
            if has_w2_bias:
                sync(w2b_hbm, w2b_vm)
            # Guarded on b < n_visit, matching the head waits. The range is
            # clamped to the visit-list length: at one local expert,
            # visit_sm[1] would be a statically out-of-bounds read before
            # the predicate could save it.
            for b in range(min(prefetch_distance, g_local)):

                @pl.when(jnp.int32(b) < n_visit)
                def _(b=b):
                    weight_starts(visit_sm[b], b, gate=not (w1_prefetch and b == 0))

        if tables_in_hbm:
            # Only says this shard is inside the call, so it goes out before
            # anything is waited for: the peers' barrier waits end sooner.
            barrier_sem = pltpu.get_barrier_semaphore()
            for i in range(ep):
                pl.semaphore_signal(
                    barrier_sem,
                    inc=1,
                    device_id=(jnp.int32(i),),
                    device_id_type=pl.DeviceIdType.MESH,
                )
            # Each group on its own semaphore, which counts bytes: every copy
            # of a group has landed once all its waits return.
            tab_copies = (
                []
                if w1_prefetch
                else [
                    pltpu.make_async_copy(
                        src, dst, tab_sems.at[int(k >= len(tab_first))]
                    )
                    for k, (src, dst) in enumerate(zip(tab_hbm, tab_sm))
                ]
            )
            for c in tab_copies:
                c.start()
            for c in tab_copies[: len(tab_first)]:
                c.wait()
            n_visit = count(host.COUNT_VISITS)

        prologue()
        if shared_down is not None:
            sd_started = shared_down_start(
                *sd_hbm, sd_vm, depth=sd_depth, split=sd_split
            )

        def pt_copies():
            # Only the payload's pair rows and its row-scale bits.
            srcs = [pt_hbm[0].at[:, pl.ds(0, pt_pay_rows), :]] + pt_hbm[1:]
            return [
                pltpu.make_async_copy(src, dst, pt_sem) for src, dst in zip(srcs, pt_vm)
            ]

        if fused_tables:
            # Behind the first weight copies on the wire.
            for c in pt_copies():
                c.start()
        # Waited only after the visits, on a semaphore of their own.
        cw_copies = (
            [pltpu.make_async_copy(src, dst, cw_sem) for src, dst in zip(cw_in, cw_o)]
            if combine_smem
            else []
        )
        for c in cw_copies:
            c.start()

        def dispatch_issue(lo_v, hi_v):
            """Push the (dest, expert) segments of visit positions [lo_v,
            hi_v); never blocks (dispatch_window)."""
            dispatch_window(
                dpairs_sm, dmeta_sm, lhs_hbm, dispatch_hbm, dsems, dsend_sem, me,
                lo_v, hi_v,
            )  # fmt: skip

        def _start_next_gate_up(visit_i, slot, last_tile):
            """`() -> ()`: start the NEXT expert's gate/up slab, called from
            the reader of the block that retires this expert's.

            The reader is where the start belongs for the same reason the
            wait is: it is the only place that knows which block is being
            read. A later tile of this expert would still be reading the
            slab, so only the last tile starts the next one.
            """

            def start():
                @pl.when(jnp.logical_and(last_tile, visit_i + 1 < n_visit))
                def _():
                    w1_copy(visit_sm[visit_i + 1], slot).start(
                        priority=WEIGHT_DMA_PRIORITY
                    )

            return start

        def _slab_waiter(expert, slot, first_tile):
            """`(copy, block) -> ()`: land the slab that block `block` opens,
            on the expert's first tile.

            A streamed visit owes each slab exactly one wait, and block 0 --
            the first block of its matmul group -- is both where the wire has
            had the longest to deliver it and the only place in the group
            where no accumulation is in flight. Only the first tile owes
            anything: a later tile of the same expert reads a slab that is
            already whole, which is why the wait is predicated rather than
            issued per tile.
            """

            def wait(copy, block):
                if block:
                    return

                @pl.when(first_tile)
                def _():
                    copy(expert, slot).wait()

            return wait

        def _fp4_block_readers(slot, wait_slab=None, slab_retired=None):
            """(w1_block, w2_block) fp4 block readers at weight slot `slot`.

            The one genuinely fp4 place in the kernel: everything around it
            is four-bit generic, and these two lines are where the packed
            words are read as fp4 (e2m1) rather than as some other four-bit
            element type.

            `wait_slab` is where a streamed slab is landed and
            `slab_retired` fires at the last read of the gate/up one: the
            reader is the one place that knows which block is about to be
            contracted, so it is the one place either can sit without
            costing a block of runway.
            """
            # Each widens one k-block: u32 [qb/8, N] -> fp4 [qb, N] -> fp8.
            packed_rows = rhs_qb // PACK4

            # A traced n_start (a rolled chunk loop) takes `width` and acts at
            # no column: the rolled body emits the columns these act at
            # unrolled (expert_ffn_blockscale_rolled's static_starts).
            def w1_block(b, n_start, n_end=None, *, width=None):
                # N.B. b is the contraction-block index.
                width = n_end - n_start if width is None else width
                static = isinstance(n_start, int)
                if static and wait_slab is not None and split_gate_up:
                    if n_start in (0, inter):
                        half = int(n_start == inter)
                        wait_slab(functools.partial(w1_copy, half=half), b)
                elif static and wait_slab is not None and n_start == 0:
                    wait_slab(w1_copy, b)
                block = pltpu.bitcast(
                    w1_vm[
                        slot,
                        pl.ds(b * packed_rows, packed_rows),
                        pl.ds(n_start, width),
                    ],
                    FP4,
                ).astype(FP8)
                # slab_retired starts the next expert's gate/up DMA into the
                # same VMEM slot. That is only safe after the last read of
                # the current slab.
                if (
                    static
                    and slab_retired is not None
                    and b == hidden // rhs_qb - 1
                    and n_start + width == w1_last_valid_column
                ):
                    slab_retired()
                return block

            def w2_block(b, n_start, n_end=None, *, width=None, block_rows=None):
                width = n_end - n_start if width is None else width
                active_rows = rhs_qb if block_rows is None else block_rows
                if not 0 < active_rows <= rhs_qb or active_rows % PACK4:
                    raise ValueError("FP4 block rows must be positive and pack-aligned")
                if isinstance(n_start, int) and wait_slab is not None and n_start == 0:
                    wait_slab(w2_copy, b)
                return pltpu.bitcast(
                    w2_vm[
                        slot,
                        pl.ds(b * packed_rows, active_rows // PACK4),
                        pl.ds(n_start, width),
                    ],
                    FP4,
                ).astype(FP8)

            return w1_block, w2_block

        def _int8_chunk_readers(slot):
            """(w1_chunk, w2_chunk) integer chunk readers at slot `slot`.

            Each widens one contraction chunk to bf16, which is what the
            matrix unit takes: TPU v7 has no integer input
            type, so the widening is not an optimization but the only way
            an integer weight reaches a matmul at all.
            """

            def w1_chunk(b):
                return w1_vm[
                    slot, pl.ds(b * host.WIDEN_KCHUNK, host.WIDEN_KCHUNK), :
                ].astype(host.BF16)

            def w2_chunk(b):
                return w2_vm[
                    slot, pl.ds(b * host.WIDEN_KCHUNK, host.WIDEN_KCHUNK), :
                ].astype(host.BF16)

            return w1_chunk, w2_chunk

        # ---- ragged tile machinery ----
        # One-tile lookahead, double-buffered on the global tile parity:
        # a tile's stream rides lhs_sems[parity], waited once at its head.
        def lhs_issue_tile(e, row_base, live_blocks, slot, rows=True, scale=True):
            """Issue one tile's activations: the rows already sit in slab
            order, so one contiguous copy, plus its row-scale window (`rows`
            and `scale` select the parts). With `own_direct`, the tile's
            intersection with expert e's own rows comes from lhs, the slab
            rows either side of it from the slab."""
            n_rows = live_blocks * ROWBLK
            if not rows:
                issue_scale_window(row_base, slot)
                return

            def slab_rows(lo, n, at):
                pltpu.make_async_copy(
                    dispatch_hbm.at[pl.ds(lo, n)],
                    lhs_vm.at[slot, pl.ds(at, n)],
                    lhs_sems.at[slot],
                ).start(priority=0)

            if own_direct:
                assert own_sm is not None
                own_dst = own_sm[2 * g_local + e]
                end = row_base + n_rows
                lo = jnp.clip(own_dst, row_base, end)
                hi = jnp.clip(own_dst + own_sm[e], row_base, end)

                @pl.when(hi == lo)
                def _():
                    slab_rows(row_base, n_rows, 0)

                @pl.when(hi > lo)
                def _():
                    @pl.when(lo > row_base)
                    def _():
                        slab_rows(row_base, lo - row_base, 0)

                    lhs_lo = own_sm[g_local + e] + (lo - own_dst)
                    pltpu.make_async_copy(
                        lhs_hbm.at[pl.ds(lhs_lo, hi - lo)],
                        lhs_vm.at[slot, pl.ds(lo - row_base, hi - lo)],
                        lhs_sems.at[slot],
                    ).start(priority=0)

                    @pl.when(end > hi)
                    def _():
                        slab_rows(hi, end - hi, hi - row_base)

            else:
                slab_rows(row_base, n_rows, 0)
            if scale:
                issue_scale_window(row_base, slot)

        def issue_scale_window(row_base, slot):
            if has_act_scale:
                # ls rides along on the same sem. The slab is the dense
                # lane-block view of one f32 per row, so a tile's window is
                # the sublanes its rows fall in, not a row range.
                assert ls_src is not None and ls_vm is not None
                pltpu.make_async_copy(
                    ls_src.at[pl.ds(row_base // HIDDEN_LANE_BLOCK, ls_window_rows)],
                    ls_vm.at[slot],
                    lhs_sems.at[slot],
                ).start(priority=0)

        def lhs_ready_tile(live_rows, slot):
            """Wait the token rows and the scale window of one tile."""
            # Sems count bytes, so the split wait is exact under any landing
            # order.
            pltpu.make_async_copy(
                lhs_vm.at[slot, pl.ds(0, live_rows)],
                lhs_vm.at[slot, pl.ds(0, live_rows)],
                lhs_sems.at[slot],
            ).wait()
            if has_act_scale:
                assert ls_vm is not None
                pltpu.make_async_copy(
                    ls_vm.at[slot], ls_vm.at[slot], lhs_sems.at[slot]
                ).wait()

        def _mirror_base(e):
            """Sublane expert e's tiles start at in the contribution mirror.

            The tile its slab rows start in, plus two sublanes of slack per
            expert. `host.contrib_mirror_rows` sizes the mirror for that
            slack, and two is enough because ceil(rows / tile_m) is at most
            (rows >> shift) + 1 while the next expert's base is at least
            that much further on.
            """
            return jnp.right_shift(expert_base_sm[e], tile_shift) + 2 * e

        def _run_tiles(e, d, region_blocks):
            """A run's mirror sublanes: (source, destination, count).

            The destination follows the same rule on the run's ARRIVAL rows,
            and the run order there is the global expert order, so the same
            two sublanes of slack keep two runs off one sublane. Nonempty
            runs only -- the callers predicate on the length.
            """
            start = commit_start_sm[d, e]
            lo = jnp.right_shift(start, tile_block_shift)
            hi = jnp.right_shift(start + region_blocks - 1, tile_block_shift)
            dst = jnp.right_shift(push_dst_sm[d, e], tile_block_shift) + 2 * (
                me * g_local + e
            )
            return _mirror_base(e) + lo, dst, hi - lo + 1

        def wait_commits(parity, live_blocks, subs=1):
            """Wait one tile's commits on `parity`: data rows, then scales."""
            assert commit_sems is not None and commit_scl_sems is not None
            _rows_wait(commit_sems.at[parity], contrib_hbm, live_blocks * ROWBLK)
            # One tile committed one mirror sublane, whatever its row count,
            # and (own_direct) one more where it also wrote own results.
            _rows_wait(commit_scl_sems.at[parity], cscl_hbm, subs)

        def wait_shipped(parity, rows, subs):
            """Wait until the wire has read `parity`'s staging slot.

            `rows` and `subs` are what the tile that last held this parity
            shipped out of it -- rows of payload and mirror sublanes -- and
            nothing else signals these two semaphores, so the counts are
            exact. `contrib_hbm` and `cscl_hbm` are here only for their row
            geometry: a semaphore counts bytes, and those two carry the same
            bytes per row as the buffers actually shipped.
            """

            @pl.when(rows > 0)
            def _():
                _rows_wait(send_sems.at[parity], contrib_hbm, rows)

            @pl.when(subs > 0)
            def _():
                _rows_wait(send_scl_sems.at[parity], cscl_hbm, subs)

        def prime_expert(e, lhs_slot, visit_i, rows_part=True, scale_part=True):
            """Wait expert ``e``'s dispatched rows and issue its first tile
            (`rows_part` and `scale_part` select the tile's parts).

            Visit positions below sc_prepush were delivered by the SparseCore
            before the kernel started, so they owe no wait; a static visit
            index (the first visit) skips the predicate altogether.
            """
            rows = expert_rows_sm[e]
            slab_base = expert_base_sm[e]
            if (
                rows_part
                and tc_dispatch
                and not (isinstance(visit_i, int) and visit_i < sc_prepush)
            ):
                # Every row of this expert, from every shard, has landed.
                @pl.when(visit_i >= sc_prepush)
                def _():
                    n_in = dmeta_sm[g_local + 1 + e]
                    if own_direct:
                        # Own rows are read from lhs and never land here.
                        assert own_sm is not None
                        n_in = n_in - own_sm[e]

                    @pl.when(n_in > 0)
                    def _():
                        _rows_wait(dsems.at[e], dispatch_hbm, n_in)

            lhs_issue_tile(
                e,
                slab_base,
                jnp.minimum(rows, tile_m) // ROWBLK,
                lhs_slot,
                rows=rows_part,
                scale=scale_part,
            )

        def expert_tiles(e, visit_i, carry):
            """One expert step: a fori_loop over its [tile_m, H] tiles."""
            # carry = (tile_count, <per-parity outstanding counts>): the
            # global tile counter and what each out_vm parity still owes --
            # committed blocks, or shipped rows and mirror sublanes where the
            # tile ships itself.
            # The weight slot indexes a contiguous counter so DISTANCE + 1 of
            # them occupy distinct slots; the DMA base stays the real expert.
            slot = lax.rem(visit_i, jnp.int32(nbuf))
            if not prefetches and not starts_next_weights:
                # No runway: nobody started this visit's weights, so it
                # starts them itself and waits on the two lines below.
                # Refilling the one slot cannot race the previous visit's
                # reads of it, because those reads feed accumulators whose
                # results are stored into out_vm inside the tile loop -- so
                # they have all retired by the loop's back edge, which is
                # before this.
                weight_starts(e, slot)
            if starts_next_weights:
                # Every later visit had its weights started by the one before,
                # which is the whole point; the first has nobody to start them
                # for it.

                @pl.when(visit_i == 0)
                def _():
                    weight_starts(e, slot)

            weight_waits(e, slot)

            # Refill the slot for the expert DISTANCE ahead: the previous
            # expert last read it, and DISTANCE < nbuf keeps it off both live
            # readers, so no wait is needed.
            if prefetches:

                @pl.when(visit_i + prefetch_distance < n_visit)
                def _():
                    refill_slot = lax.rem(visit_i + prefetch_distance, jnp.int32(nbuf))
                    ahead = visit_sm[visit_i + prefetch_distance]
                    # Weight refills take their own DMA priority to stay off
                    # the in-order token-gather queue.
                    weight_starts(ahead, refill_slot)

            rows = expert_rows_sm[e]
            slab_base = expert_base_sm[e]
            n_tiles = -(-rows // tile_m)

            def commit_tile(parity, t, tile_block_base, live_blocks):
                """Commit the tile's intersection with each (expert, dest) run."""
                assert commit_sems is not None and commit_scl_sems is not None
                if hbm_staging:
                    # A staged build lays the contribution slab out like the
                    # expert slab, so the whole tile commits as one copy to
                    # its own slab rows and push_expert reads each run there.
                    pltpu.make_async_copy(
                        out_vm.at[parity, pl.ds(0, live_blocks * ROWBLK)],
                        contrib_hbm.at[
                            pl.ds(slab_base + t * tile_m, live_blocks * ROWBLK)
                        ],
                        commit_sems.at[parity],
                    ).start()
                    pltpu.make_async_copy(
                        oscl_vm.at[parity],
                        cscl_hbm.at[pl.ds(_mirror_base(e) + t, 1)],
                        commit_scl_sems.at[parity],
                    ).start()
                    if own_direct:
                        return commit_own(parity, t, tile_block_base, live_blocks)
                    return None
                # The runs tile the expert slab contiguously, so the
                # per-dest lengths sum to exactly live_blocks. Rows go per
                # run; the scales go once, below, because a tile's are one
                # sublane wherever its rows went.
                for d in range(ep):
                    run_start = commit_start_sm[d, e]
                    run_len = commit_len_sm[d, e]
                    lo = jnp.maximum(run_start, tile_block_base)
                    hi = jnp.minimum(run_start + run_len, tile_block_base + live_blocks)
                    overlap = jnp.maximum(hi - lo, 0)
                    # An empty intersection leaves lo unclamped, so the
                    # offsets below can point out of range; the copies are
                    # predicated out rather than issued at zero length. The
                    # commit waits count bytes, and a skipped copy
                    # contributes zero bytes either way.
                    lo = jnp.minimum(lo, hi)
                    src_block = lo - tile_block_base
                    dst_block = contrib_off_sm[d, e] + (lo - run_start)

                    @pl.when(overlap > 0)
                    def _(
                        src_block=src_block,
                        dst_block=dst_block,
                        overlap=overlap,
                        parity=parity,
                    ):
                        pltpu.make_async_copy(
                            out_vm.at[
                                parity, pl.ds(src_block * ROWBLK, overlap * ROWBLK)
                            ],
                            contrib_hbm.at[pl.ds(dst_block * ROWBLK, overlap * ROWBLK)],
                            commit_sems.at[parity],
                        ).start()

                # The tile's scales are one sublane wherever its rows
                # went, so they commit once, outside the per-dest loop.
                pltpu.make_async_copy(
                    oscl_vm.at[parity],
                    cscl_hbm.at[pl.ds(_mirror_base(e) + t, 1)],
                    commit_scl_sems.at[parity],
                ).start()

            def commit_own(parity, t, tile_block_base, live_blocks):
                """Write the tile's share of this shard's own results from
                `out_vm` straight into the arrival buffer, on the commit
                semaphores, at the rows and mirror sublane the hop from the
                contribution slab would have written. Returns the blocks and
                sublanes it put on those semaphores."""
                assert commit_sems is not None and commit_scl_sems is not None
                run_start = commit_start_sm[me, e]
                lo = jnp.maximum(run_start, tile_block_base)
                hi = jnp.minimum(
                    run_start + commit_len_sm[me, e], tile_block_base + live_blocks
                )
                overlap = jnp.maximum(hi - lo, 0)
                lo = jnp.minimum(lo, hi)

                @pl.when(overlap > 0)
                def _():
                    pltpu.make_async_copy(
                        out_vm.at[
                            parity,
                            pl.ds((lo - tile_block_base) * ROWBLK, overlap * ROWBLK),
                        ],
                        recv_hbm.at[
                            pl.ds(
                                (push_dst_sm[me, e] + lo - run_start) * ROWBLK,
                                overlap * ROWBLK,
                            )
                        ],
                        commit_sems.at[parity],
                    ).start()
                    dst_sub = (
                        jnp.right_shift(push_dst_sm[me, e], tile_block_shift)
                        + 2 * (me * g_local + e)
                        + t
                        - jnp.right_shift(run_start, tile_block_shift)
                    )
                    pltpu.make_async_copy(
                        oscl_vm.at[parity],
                        rscl_hbm.at[pl.ds(dst_sub, 1)],
                        commit_scl_sems.at[parity],
                    ).start()

                return overlap, jnp.where(overlap > 0, 1, 0)

            def ship_tile(parity, t, tile_block_base, live_blocks):
                """Ship the tile straight out of `out_vm`, no slab in between.

                Returns what this tile put on the wire -- payload rows and
                mirror sublanes -- because that is what the next tile on this
                parity has to wait for before it may overwrite the slot.

                Every offset here is the one the two-hop path would have
                used: a commit wrote the tile's intersection with run (e, d)
                at `contrib_off + (lo - run_start)` and the push read the
                run's true rows back from `contrib_off`, so the tile's own
                share of that run starts `lo - run_start` blocks into it.
                """
                rows_out = jnp.int32(0)
                subs_out = jnp.int32(0)
                for d in range(ep):
                    run_start = commit_start_sm[d, e]
                    run_len = commit_len_sm[d, e]
                    lo = jnp.maximum(run_start, tile_block_base)
                    hi = jnp.minimum(run_start + run_len, tile_block_base + live_blocks)
                    overlap = jnp.maximum(hi - lo, 0)
                    # An empty intersection leaves lo unclamped, so the
                    # offsets below can point out of range; every copy is
                    # predicated out rather than issued at zero length.
                    lo = jnp.minimum(lo, hi)
                    into_run = (lo - run_start) * ROWBLK
                    # The run's true rows are its leading rows, so this tile
                    # carries whatever is left of them inside its overlap.
                    true_here = jnp.clip(
                        true_rows_sm[d, e] - into_run, 0, overlap * ROWBLK
                    )
                    is_me = jnp.int32(d) == me

                    @pl.when(overlap > 0)
                    def _(
                        lo=lo,
                        into_run=into_run,
                        overlap=overlap,
                        true_here=true_here,
                        is_me=is_me,
                        run_start=run_start,
                        parity=parity,
                        d=d,
                    ):
                        src_row = (lo - tile_block_base) * ROWBLK
                        dst_row = push_dst_sm[d, e] * ROWBLK + into_run
                        # One sublane per tile a run spans, at the destination
                        # base that run's own arrival rows give it.
                        dst_sub = (
                            jnp.right_shift(push_dst_sm[d, e], tile_block_shift)
                            + 2 * (me * g_local + e)
                            + t
                            - jnp.right_shift(run_start, tile_block_shift)
                        )

                        @pl.when(_and_nonempty(jnp.logical_not(is_me), true_here))
                        def _():
                            pltpu.make_async_remote_copy(
                                src_ref=out_vm.at[parity, pl.ds(src_row, true_here)],
                                dst_ref=recv_hbm.at[pl.ds(dst_row, true_here)],
                                send_sem=send_sems.at[parity],
                                recv_sem=recv_sem,
                                device_id=(jnp.int32(d),),
                                device_id_type=pl.DeviceIdType.MESH,
                            ).start()

                        # The own-destination run needs no fabric, and it moves
                        # the ALIGNED region the two-hop path moved: its trailing
                        # padding rows are never read, but leaving them out would
                        # change bytes the arrival buffer already holds.
                        @pl.when(is_me)
                        def _():
                            pltpu.make_async_copy(
                                out_vm.at[parity, pl.ds(src_row, overlap * ROWBLK)],
                                recv_hbm.at[pl.ds(dst_row, overlap * ROWBLK)],
                                send_sems.at[parity],
                            ).start()

                        @pl.when(jnp.logical_not(is_me))
                        def _():
                            pltpu.make_async_remote_copy(
                                src_ref=oscl_vm.at[parity],
                                dst_ref=rscl_hbm.at[pl.ds(dst_sub, 1)],
                                send_sem=send_scl_sems.at[parity],
                                recv_sem=recv_scl_sem,
                                device_id=(jnp.int32(d),),
                                device_id_type=pl.DeviceIdType.MESH,
                            ).start()

                        @pl.when(is_me)
                        def _():
                            pltpu.make_async_copy(
                                oscl_vm.at[parity],
                                rscl_hbm.at[pl.ds(dst_sub, 1)],
                                send_scl_sems.at[parity],
                            ).start()

                    rows_out = rows_out + jnp.where(is_me, overlap * ROWBLK, true_here)
                    subs_out = subs_out + jnp.where(overlap > 0, 1, 0)
                return rows_out, subs_out

            def tile_body(t, carried):
                """Compute tile t, stage it for the wire and ship it."""
                tile_count = carried[0]
                row_base = slab_base + t * tile_m
                live_rows = jnp.minimum(rows - t * tile_m, tile_m)
                live_blocks = live_rows // ROWBLK
                tile_block_base = t * tile_blocks  # expert-local block base
                parity = lax.rem(tile_count, jnp.int32(OUT_PARITIES))

                # out_vm[parity] reuse guard. Predicated on the outstanding
                # count rather than on the tile count, because the drain
                # zeroes them.
                if push_from_vmem:
                    wait_shipped(
                        parity,
                        jnp.where(parity == 0, carried[1], carried[2]),
                        jnp.where(parity == 0, carried[3], carried[4]),
                    )
                else:
                    pending = jnp.where(parity == 0, carried[1], carried[2])
                    subs = (
                        jnp.where(parity == 0, carried[3], carried[4])
                        if own_direct
                        else 1
                    )

                    @pl.when(pending > 0)
                    def _():
                        wait_commits(parity, pending, subs)

                # Wait this tile's stream, then issue tile t+1's into the other
                # slot before compute, so the fetch runs under the MXU window.
                lhs_ready_tile(live_rows, parity)
                other_parity = jnp.int32(1) - parity

                @pl.when(t + 1 < n_tiles)
                def _():
                    next_t = t + 1
                    next_rows = jnp.minimum(rows - next_t * tile_m, tile_m)
                    lhs_issue_tile(
                        e,
                        slab_base + next_t * tile_m,
                        next_rows // ROWBLK,
                        other_parity,
                    )

                # The alternate activation slot has retired its previous tile.
                # Fill the next expert's first tile before this final FFN so
                # its token rows and row scales travel under current compute.
                @pl.when(jnp.logical_and(t + 1 == n_tiles, visit_i + 1 < n_visit))
                def _():
                    nxt = visit_sm[visit_i + 1]
                    prime_expert(nxt, other_parity, visit_i + 1)

                def compute_tile(height):
                    """Run the FFN on the tile's leading `height` rows.

                    Rows past the tile's live rows are never committed, so a
                    height above them is pure waste; `height` is the smallest
                    rung that still covers them.
                    """
                    full = height == tile_m
                    act_rows = (
                        lhs_vm[parity] if full else lhs_vm[parity, pl.ds(0, height)]
                    ).reshape(height, hidden)
                    act_scales = (
                        _tile_row_scales(cast(jax.Ref, ls_vm)[parity], row_base, height)
                        if has_act_scale
                        else None
                    )
                    w1b_row = (
                        cast(jax.Ref, w1b_vm)[pl.ds(e, 1), :] if has_w1_bias else None
                    )
                    if rhs_packed4:
                        # The block scales apply inside
                        # expert_ffn_blockscale, so the epilogues below must
                        # not apply w2s again.
                        assert w1s_vm is not None and w2s_vm is not None
                        if pad_scale_rows:
                            # The slot holds the padded table; the rows
                            # past the last block are padding.
                            w1s_blocks = w1s_vm[slot, pl.ds(0, hidden // rhs_qb), :]
                            w2s_blocks = w2s_vm[slot, pl.ds(0, inter // rhs_qb), :]
                        else:
                            w1s_blocks = w1s_vm[slot]  # [nb1, 2*inter] f32
                            w2s_blocks = w2s_vm[slot]  # [nb2, hidden] f32
                        first_tile, last_tile = t == 0, t == n_tiles - 1
                        w1_block, w2_block = _fp4_block_readers(
                            slot,
                            wait_slab=(
                                _slab_waiter(e, slot, first_tile)
                                if streams_weights
                                else None
                            ),
                            slab_retired=(
                                _start_next_gate_up(visit_i, slot, last_tile)
                                if starts_next_weights
                                else None
                            ),
                        )
                        if roll_top_rung and full:
                            acc2, mid_scale = expert_ffn_blockscale_rolled(
                                act_rows,
                                act_scales,
                                w1_block,
                                w2_block,
                                lambda b, n: w1s_vm[
                                    slot, pl.ds(b, 1), pl.ds(n, FP4_OUTPUT_CHUNK)
                                ],
                                lambda b, n: w2s_vm[
                                    slot, pl.ds(b, 1), pl.ds(n, FP4_OUTPUT_CHUNK)
                                ],
                                acc_vm,
                                n_blocks1=hidden // rhs_qb,
                                n_blocks2=inter // rhs_qb,
                                inter=inter,
                                hidden=hidden,
                                qb=rhs_qb,
                                act_fn=act_fn,
                                logical_intermediate_size=(
                                    effective_inter if trim_gate_up_padding else None
                                ),
                                # Where the slab readers wait and release.
                                static_starts1=(
                                    0,
                                    inter,
                                    w1_last_valid_column - FP4_OUTPUT_CHUNK,
                                ),
                                static_starts2=(0,),
                            )
                        else:
                            acc2, mid_scale = expert_ffn_blockscale(
                                act_rows,
                                act_scales,
                                w1_block,
                                w2_block,
                                w1s_blocks,
                                w2s_blocks,
                                qb=rhs_qb,
                                act_fn=act_fn,
                                w1b=w1b_row,
                                logical_intermediate_size=(
                                    effective_inter if trim_gate_up_padding else None
                                ),
                            )
                    elif weight_format == host.WeightFormat.INT8:
                        assert w1s_vm is not None
                        w1_chunk, w2_chunk = _int8_chunk_readers(slot)
                        acc2, mid_scale = expert_ffn_int8(
                            act_rows,
                            w1_chunk,
                            w2_chunk,
                            w1s_vm[pl.ds(slot, 1), :],
                            n_chunks1=hidden // host.WIDEN_KCHUNK,
                            n_chunks2=inter // host.WIDEN_KCHUNK,
                            act_fn=act_fn,
                            w1b=w1b_row,
                        )
                    elif weight_format == host.WeightFormat.BF16:
                        acc2, mid_scale = expert_ffn_bf16(
                            act_rows,
                            w1_vm[slot],
                            w2_vm[slot],
                            act_fn=act_fn,
                            w1b=w1b_row,
                        )
                    else:
                        assert w1s_vm is not None
                        acc2, mid_scale = expert_ffn_fp8(
                            act_rows,
                            act_scales,
                            w1_vm[slot],
                            w2_vm[slot],
                            w1s_vm[pl.ds(slot, 1), :],
                            act_fn=act_fn,
                            w1b=w1b_row,
                        )
                    # The destination applies the router weight, not this.
                    # Four-bit weights carry w2s inside the block sums; the
                    # formats whose second matmul took bf16 rows return no row
                    # scale, so the only thing left to apply is the
                    # per-channel weight scale where the format has one. The
                    # epilogue itself is a module-level function, so the
                    # placement of each of these -- and the down bias's
                    # add-once property in particular -- has a host-side
                    # witness rather than only a device-marked one.
                    wire_rows, wire_scales = wire_row_and_scale(
                        acc2,
                        mid_scale,
                        w2s=(
                            cast(jax.Ref, w2s_vm)[pl.ds(slot, 1), :]
                            if (has_scales and not rhs_packed4)
                            else None
                        ),
                        w2b=(
                            cast(jax.Ref, w2b_vm)[pl.ds(e, 1), :]
                            if has_w2_bias
                            else None
                        ),
                        wire_dtype=form.wire_dtype,
                        tile_m=height,
                    )
                    wire_rows_staged = wire_rows.reshape(
                        height, lane_blocks, HIDDEN_LANE_BLOCK
                    )
                    wire_scales_staged = wire_scales.reshape(1, height)

                    def store_parity(static_parity):
                        """Stage the tile's rows and scales in one out_vm
                        slot."""
                        if full:
                            out_vm[static_parity] = wire_rows_staged
                            oscl_vm[static_parity] = wire_scales_staged
                        else:
                            out_vm[static_parity, pl.ds(0, height)] = wire_rows_staged
                            oscl_vm[static_parity, :, pl.ds(0, height)] = (
                                wire_scales_staged
                            )

                    # Store slots must be static, so these branches stay
                    # static.
                    @pl.when(parity == 0)
                    def _():
                        store_parity(0)

                    @pl.when(parity == 1)
                    def _():
                        store_parity(1)

                # Exactly one rung runs: live_rows is a whole number of
                # ROWBLK in [ROWBLK, tile_m], and the rungs partition that.
                if len(height_rungs) == 1:
                    compute_tile(tile_m)
                else:
                    for rung_i, rung in enumerate(height_rungs):
                        below = height_rungs[rung_i - 1] if rung_i else 0

                        @pl.when(jnp.logical_and(live_rows > below, live_rows <= rung))
                        def _(rung=rung):
                            compute_tile(rung)

                if push_from_vmem:
                    rows_out, subs_out = ship_tile(
                        parity, t, tile_block_base, live_blocks
                    )
                    return (
                        tile_count + 1,
                        jnp.where(parity == 0, rows_out, carried[1]),
                        jnp.where(parity == 1, rows_out, carried[2]),
                        jnp.where(parity == 0, subs_out, carried[3]),
                        jnp.where(parity == 1, subs_out, carried[4]),
                    )

                own = commit_tile(parity, t, tile_block_base, live_blocks)
                if own_direct:
                    blocks, subs = live_blocks + own[0], 1 + own[1]
                    return (
                        tile_count + 1,
                        jnp.where(parity == 0, blocks, carried[1]),
                        jnp.where(parity == 1, blocks, carried[2]),
                        jnp.where(parity == 0, subs, carried[3]),
                        jnp.where(parity == 1, subs, carried[4]),
                    )

                return (
                    tile_count + 1,
                    jnp.where(parity == 0, live_blocks, carried[1]),
                    jnp.where(parity == 1, live_blocks, carried[2]),
                )

            carry = lax.fori_loop(0, n_tiles, tile_body, carry)

            if starts_next_weights:
                # What the tile loop was still reading to its last block: the
                # down slab, and the scale tables, which are read a block at a
                # time beside the weights they scale.

                @pl.when(visit_i + 1 < n_visit)
                def _():
                    nxt = visit_sm[visit_i + 1]
                    # Scales first: they are all the next visit's head waits
                    # for, and the down slab behind them is a megabyte-scale
                    # queue they would otherwise sit out.
                    if has_scales:
                        w1s_copy(nxt, slot).start(priority=WEIGHT_DMA_PRIORITY)
                        w2s_copy(nxt, slot).start(priority=WEIGHT_DMA_PRIORITY)
                    w2_copy(nxt, slot).start(priority=WEIGHT_DMA_PRIORITY)

            return carry

        def drain_commits(carried):
            """Drain both parities' pending commits, then zero the counts."""
            # The tile reuse guards test pending > 0, so nothing double-waits.
            tile_count, pending0, pending1 = carried[:3]
            subs0, subs1 = carried[3:] if own_direct else (1, 1)

            @pl.when(pending0 > 0)
            def _():
                wait_commits(0, pending0, subs0)

            @pl.when(pending1 > 0)
            def _():
                wait_commits(1, pending1, subs1)

            return (tile_count,) + (jnp.int32(0),) * (len(carried) - 1)

        def drain_shipped(carried):
            """Wait out whatever the last tile on each parity put on the wire.

            Every earlier tile was already waited by the reuse guard of the
            tile two later on its parity, so these are the only sends left
            and their counts are the whole of the send semaphores' credit.
            """
            for p in range(host.OUT_PARITIES):
                wait_shipped(p, carried[1 + p], carried[3 + p])

        if own_direct:
            assert own_sm is not None

            def own_zero(el, c):
                own_sm[el] = jnp.int32(0)
                return c

            lax.fori_loop(0, g_local, own_zero, jnp.int32(0))

            def own_seg(v, c):
                # Segment v * ep + me is this shard's own v-th visited expert.
                p = v * ep + me
                a = dpairs_sm[p]
                n = jnp.bitwise_and(a, 65535)

                @pl.when(n > 0)
                def _():
                    el = jnp.bitwise_and(jnp.right_shift(a, 16), 255)
                    own_sm[el] = n
                    own_sm[g_local + el] = dpairs_sm[n_segs + p]
                    own_sm[2 * g_local + el] = dpairs_sm[2 * n_segs + p]

                return c

            # Only the positions this kernel pushes: the SparseCore already
            # put the earlier ones' own rows in the slab.
            lax.fori_loop(sc_prepush, n_pos, own_seg, jnp.int32(0))

        # Visit 0 is a SparseCore-delivered position, so its first tile is
        # issued before the barrier; the TensorCore's own first pushes go out
        # right after it, once every peer is inside the kernel.
        if sc_prepush:

            @pl.when(n_visit > 0)
            def _():
                prime_expert(visit_sm[0], jnp.int32(0), 0)

        def pair_args():
            return (
                me,
                pt_vm[0][...],
                pt_vm[1][...],
                pt_vm[2][...],
                pt_vm[3][...],
                pt_vm[4][...] if pt_replicas else None,
            )

        if fused_tables:
            # The peers' slabs and receive semaphores were allocated before
            # the routing exchange's barrier, so this shard pushes before it
            # waits for that barrier: its signals go out first, and the
            # first window and the scale slab are built while they travel.
            barrier_sem = pltpu.get_barrier_semaphore()
            if tables_in_hbm:
                # Signalled at entry; the dispatch reads the rest of the tables.
                for c in tab_copies[len(tab_first) :]:
                    c.wait()
                n_pos = dmeta_sm[0]
            else:
                for i in range(ep):
                    pl.semaphore_signal(
                        barrier_sem,
                        inc=1,
                        device_id=(jnp.int32(i),),
                        device_id_type=pl.DeviceIdType.MESH,
                    )
            if not handed_dispatch:
                dispatch_issue(0, jnp.minimum(first_window, n_pos))
            if early_first_rows:
                # Visit 0's rows came with the caller's dispatch window: load
                # them while the slab is built (its scale window after it).
                @pl.when(n_visit > 0)
                def _():
                    prime_expert(visit_sm[0], jnp.int32(0), 0, scale_part=False)

            for c in pt_copies():
                c.wait()
            *_, slab = plan_kernel.pair_tables_values(
                *pair_args(), ep=ep, g=g_local, parts=("slab",), **pair_tables
            )
            slab_vm[...] = slab
            pl.semaphore_wait(barrier_sem, ep)
            if not single_barrier:
                _all_pairs_barrier(ep)
        elif single_barrier:
            _entry_barrier_first_phase(ep)
        else:
            _all_pairs_barrier(ep)
        if tc_dispatch and not fused_tables:
            dispatch_issue(
                sc_prepush,
                jnp.minimum(min(sc_prepush + dispatch_ahead, g_local), n_pos),
            )
        if not sc_prepush:
            # Every row comes from this kernel's own pushes, which go out only
            # once every peer is inside it: visit 0 waits for them here.
            @pl.when(n_visit > 0)
            def _():
                prime_expert(
                    visit_sm[0], jnp.int32(0), 0, rows_part=not early_first_rows
                )

        def push_expert(e):
            """Push expert e's remote regions and hop its own-dest region."""
            # Remote pushes go per (expert, dest) at true length; run starts
            # stay aligned, so recv positions are unchanged. Each is predicated
            # on its own length: a zero-length REMOTE DMA must never issue.
            for d in range(ep):
                region_blocks = commit_len_sm[d, e]
                # A staged build's contribution slab is shaped like the expert
                # slab (see commit_tile); otherwise it is packed per dest.
                src_row = (
                    expert_base_sm[e] + commit_start_sm[d, e] * ROWBLK
                    if hbm_staging
                    else contrib_off_sm[d, e] * ROWBLK
                )
                dst_block = push_dst_sm[d, e]
                is_me = jnp.int32(d) == me

                @pl.when(_and_nonempty(jnp.logical_not(is_me), region_blocks))
                def _():
                    # One expert per push, so the region IS expert e's run.
                    true_rows = true_rows_sm[d, e]

                    def push_run():
                        """The rows themselves, at their true length."""
                        pltpu.make_async_remote_copy(
                            src_ref=contrib_hbm.at[pl.ds(src_row, true_rows)],
                            dst_ref=recv_hbm.at[
                                pl.ds(push_dst_sm[d, e] * ROWBLK, true_rows)
                            ],
                            send_sem=send_sem,
                            recv_sem=recv_sem,
                            device_id=(jnp.int32(d),),
                            device_id_type=pl.DeviceIdType.MESH,
                        ).start()

                    # A nonempty region can hold an empty (e, d) run.
                    pl.when(true_rows > 0)(push_run)
                    # Scale mirror: the source tiles this run's rows
                    # fall in, landing at the base the destination's own
                    # plan gave the run.
                    src_sub, dst_sub, n_sub = _run_tiles(e, d, region_blocks)
                    pltpu.make_async_remote_copy(
                        src_ref=cscl_hbm.at[pl.ds(src_sub, n_sub)],
                        dst_ref=rscl_hbm.at[pl.ds(dst_sub, n_sub)],
                        send_sem=send_scl_sem,
                        recv_sem=recv_scl_sem,
                        device_id=(jnp.int32(d),),
                        device_id_type=pl.DeviceIdType.MESH,
                    ).start()

                if own_direct:
                    # The tiles wrote the own-destination run at commit.
                    continue

                # Safe to defer: recv is read only after the drain.
                @pl.when(_and_nonempty(is_me, region_blocks))
                def _():
                    pltpu.make_async_copy(
                        contrib_hbm.at[pl.ds(src_row, region_blocks * ROWBLK)],
                        recv_hbm.at[pl.ds(dst_block * ROWBLK, region_blocks * ROWBLK)],
                        mehop_sem,
                    ).start()
                    src_sub, dst_sub, n_sub = _run_tiles(e, d, region_blocks)
                    pltpu.make_async_copy(
                        cscl_hbm.at[pl.ds(src_sub, n_sub)],
                        rscl_hbm.at[pl.ds(dst_sub, n_sub)],
                        mehop_scl_sem,
                    ).start()

        def visit_step(visit_i, carry):
            """One step of the visit list: compute, then drain and push."""
            e = visit_sm[visit_i]
            if tc_dispatch:
                # Push the position sc_prepush + dispatch_ahead visits ahead,
                # so a peer's rows for its next experts are in flight while it
                # computes.
                ahead = visit_i + sc_prepush + dispatch_ahead

                @pl.when(ahead < n_pos)
                def _():
                    dispatch_issue(ahead, ahead + 1)

            carry = expert_tiles(e, visit_i, carry)
            if push_from_vmem:
                # Each tile shipped itself; there is nothing left to flush.
                return carry
            if not hbm_staging:
                carry = drain_commits(carry)
                push_expert(e)
                return carry
            # A staged build pushes the PREVIOUS visit's runs here, so this
            # visit's last commits land while the next visit computes. Of the
            # previous visit, only its last tile can still owe commits: it
            # sits on the parity this visit did not end on, which this
            # visit's tiles reused (and so waited) unless it ran one tile.
            other = jnp.int32(1) - lax.rem(carry[0] - 1, jnp.int32(OUT_PARITIES))
            for q in range(OUT_PARITIES):
                pend_q = carry[1 + q]
                subs_q = carry[3 + q] if own_direct else 1

                @pl.when(jnp.logical_and(other == q, pend_q > 0))
                def _(q=q, pend_q=pend_q, subs_q=subs_q):
                    wait_commits(q, pend_q, subs_q)

            carry = (carry[0],) + tuple(
                jnp.where(other == (i % OUT_PARITIES), 0, c)
                for i, c in enumerate(carry[1:])
            )

            @pl.when(visit_i > 0)
            def _():
                push_expert(visit_sm[visit_i - 1])

            return carry

        carry0 = tuple(
            jnp.int32(0) for _ in range(5 if push_from_vmem or own_direct else 3)
        )
        carry_end = lax.fori_loop(0, n_visit, visit_step, carry0)
        if hbm_staging:
            # The last visit's runs, deferred past the loop.
            carry_end = drain_commits(carry_end)

            @pl.when(n_visit > 0)
            def _():
                push_expert(visit_sm[n_visit - 1])

        def drain_transport():
            """Consume the pushes and the commits the per-tile waits left."""
            if push_from_vmem:
                # Sends are per staging parity and the reuse guards already
                # took all but the last two; arrivals are still a total,
                # because a peer signals them whatever parity it sent from.
                drain_shipped(carry_end)
                _rows_wait(recv_sem, recv_hbm, count(host.COUNT_RECV_ROWS))
                _rows_wait(recv_scl_sem, rscl_hbm, count(host.COUNT_RECV_MIRROR))
                return
            # The per-tile head waits consume every commit but the last one
            # per parity; the drains below consume those.
            _rows_wait(send_sem, contrib_hbm, count(host.COUNT_SEND_ROWS))
            _rows_wait(recv_sem, recv_hbm, count(host.COUNT_RECV_ROWS))
            # The mirror moves whole sublanes, one per tile a run spans,
            # so its counts are their own rows of the count table rather
            # than a division of the row counts.
            _rows_wait(send_scl_sem, cscl_hbm, count(host.COUNT_SEND_MIRROR))
            _rows_wait(recv_scl_sem, rscl_hbm, count(host.COUNT_RECV_MIRROR))
            if own_direct:
                # The own-destination rows rode the commit semaphores.
                return
            # Deferred own-destination drain: the total sums my own-dest
            # region lengths, and a skipped pair owes exactly zero rows.
            self_blocks = commit_len_sm[me, 0]
            for g in range(1, g_local):
                self_blocks = self_blocks + commit_len_sm[me, g]
            _rows_wait(mehop_sem, recv_hbm, self_blocks * ROWBLK)
            _rows_wait(mehop_scl_sem, rscl_hbm, count(host.COUNT_SELF_MIRROR))

        if tc_dispatch:
            # Whatever visit positions the loop did not reach -- this shard
            # may visit fewer experts than its peers -- then the sends.
            dispatch_issue(
                jnp.minimum(n_visit + sc_prepush + dispatch_ahead, n_pos), n_pos
            )
            n_remote = dmeta_sm[2 * g_local + 1]

            @pl.when(n_remote > 0)
            def _():
                _rows_wait(dsend_sem, dispatch_hbm, n_remote)

        if shared_down is not None:
            with jax.named_scope("pk_shared_down"):
                shared_down_finish(sd_started, sd_out)

        if fused_tables:
            # The combine reads these only after the call: built while this
            # shard's own results are still on the wire.
            pos, mir, _ = plan_kernel.pair_tables_values(
                *pair_args(), ep=ep, g=g_local, parts=("pos",), **pair_tables
            )
            # Clamped as layer._combine_arrivals_fs clamps them: a DMA does
            # not clamp an out-of-range index the way a gather does.
            scl = jnp.minimum(mir, rscl_hbm.shape[0] * rscl_hbm.shape[1] - 1)
            fields = (
                jnp.minimum(pos, recv_hbm.shape[0] - 1),
                scl // tile_m,
                scl % tile_m,
            )
            for f, field in enumerate(fields):
                for c in range(field.shape[0]):
                    ctab_vm[pl.ds((f * field.shape[0] + c) * 128, 128)] = field[c, :]
            # To HBM, where the combine's scalar prefetch reads it (a VMEM
            # output is staged by XLA in a synchronous copy instead), or to
            # the SMEM output the combine takes as it is (combine_smem).
            ctab_copy = pltpu.make_async_copy(ctab_vm, ctab_o, pt_sem)
            ctab_copy.start()
        drain_transport()
        if fused_tables:
            ctab_copy.wait()
        for c in cw_copies:
            c.wait()
        if tail_barrier:
            _all_pairs_barrier(ep)

    hbm = pl.BlockSpec(memory_space=pltpu.MemorySpace.HBM)
    vmem = pl.BlockSpec(memory_space=pltpu.MemorySpace.VMEM)
    smem = pl.BlockSpec(memory_space=pltpu.MemorySpace.SMEM)
    sem = pl.BlockSpec(memory_space=pltpu.MemorySpace.SEMAPHORE)
    # The VMEM buffers come from the same list the VMEM accounting sums, in
    # the order the kernel body unpacks them: lhs_vm, w1_vm, w2_vm, the scale
    # tables where the format has them, the bias tables each build asked for,
    # ls_vm where the activations are quantized, out_vm, oscl_vm.
    vmem_arrays = host.vmem_scratch_arrays(
        g_local,
        capacity,
        hidden,
        inter,
        nbuf=nbuf,
        weight_format=weight_format,
        rhs_qb=rhs_qb,
        has_w1_bias=has_w1_bias,
        has_w2_bias=has_w2_bias,
        pad_scale_rows=pad_scale_rows,
    )
    # With w1_prefetch the gate/up slots and their semaphores are operands.
    w1_slots = next(
        (shape, dtype) for name, shape, dtype in vmem_arrays if name == "w1_vm"
    )
    w1_operand_bytes = (
        host.array_vmem_bytes(*w1_slots, pltpu.get_tpu_info()) if w1_prefetch else 0
    )
    # With combine_smem the combine's weights and keep flags are VMEM operands.
    cw_operand_bytes = (
        sum(
            host.array_vmem_bytes((n,), dtype, pltpu.get_tpu_info())
            for n, dtype in ((pt_t * pt_k, jnp.float32), (pt_t, jnp.int32))
        )
        if combine_smem
        else 0
    )
    scratch = (
        [
            pltpu.VMEM(shape, dtype)
            for name, shape, dtype in vmem_arrays
            if not (w1_prefetch and name == "w1_vm")
        ]
        + [
            # lhs_sems. Parity-deep, not nbuf-deep: every index into it, and into
            # the lhs_vm and ls_vm buffers it guards, is an out-parity.
            pltpu.SemaphoreType.DMA((OUT_PARITIES,)),
        ]
        + ([] if w1_prefetch else [pltpu.SemaphoreType.DMA((nbuf,))])  # w1_sems
        + [pltpu.SemaphoreType.DMA((nbuf,))]  # w2_sems
        + (
            [pltpu.SemaphoreType.DMA((nbuf,))]
            if split_gate_up and not w1_prefetch
            else []
        )  # w1_up_sems
        + (
            [
                # The scale tables travel with the slabs they scale, so they are
                # slot-deep and need their own sems: a wait is per-buffer.
                pltpu.SemaphoreType.DMA((nbuf,)),  # w1s_sems
                pltpu.SemaphoreType.DMA((nbuf,)),  # w2s_sems
            ]
            if has_scales
            else []
        )
        + [
            pltpu.SemaphoreType.DMA,  # cp_sem
        ]
        + ([] if fused_tables else [pltpu.SemaphoreType.DMA((g_local,))])  # dsems
        + ([] if handed_dispatch else [pltpu.SemaphoreType.DMA])  # dsend_sem
        + (
            [
                pltpu.SemaphoreType.DMA((OUT_PARITIES,)),  # send_sems
                pltpu.SemaphoreType.DMA,  # recv_sem
                pltpu.SemaphoreType.DMA((OUT_PARITIES,)),  # send_scl_sems
                pltpu.SemaphoreType.DMA,  # recv_scl_sem
            ]
            if push_from_vmem
            else [
                pltpu.SemaphoreType.DMA((OUT_PARITIES,)),  # commit_sems
                pltpu.SemaphoreType.DMA,  # send_sem
                pltpu.SemaphoreType.DMA,  # recv_sem
                pltpu.SemaphoreType.DMA((OUT_PARITIES,)),  # commit_scl_sems
                pltpu.SemaphoreType.DMA,  # send_scl_sem
                pltpu.SemaphoreType.DMA,  # recv_scl_sem
            ]
            + (
                []
                if own_direct
                else [
                    pltpu.SemaphoreType.DMA,  # mehop_sem
                    pltpu.SemaphoreType.DMA,  # mehop_scl_sem
                ]
            )
        )
    )
    pt_shapes = []
    if fused_tables:
        # payload rows, arrival bases, mirror bases, run bases, moved flags
        pt_shapes = [
            (ep, pt_pay_rows, 128), (pt_rb_rows, 128), (pt_rb_rows, 128), (ep, 128)
        ]  # fmt: skip
        pt_shapes += [(1, 128)] * bool(pt_replicas)
        scratch += [pltpu.VMEM(shape, jnp.int32) for shape in pt_shapes]
        scratch += [
            pltpu.VMEM((pt_scale_rows, HIDDEN_LANE_BLOCK), jnp.float32),  # slab_vm
            pltpu.VMEM((ctab_words,), jnp.int32),  # ctab_vm
            pltpu.SemaphoreType.DMA,  # pt_sem
        ]
        if combine_smem:
            scratch.append(pltpu.SemaphoreType.DMA)  # cw_sem
    n_tab_inputs = 0
    if tables_in_hbm:
        tab_shapes = tab_first + tab_rest
        n_tab_inputs = len(tab_shapes)
        if not w1_prefetch:
            scratch += [pltpu.SMEM(t.shape, t.dtype) for t in tab_shapes]
            scratch += [pltpu.SemaphoreType.DMA((2,))]  # tab_sems
    if own_direct:
        scratch += [pltpu.SMEM((3 * g_local,), jnp.int32)]  # own_sm
    if roll_top_rung:
        scratch += [pltpu.VMEM(_acc_vm_shape(tile_m, hidden, inter), jnp.float32)]
    if shared_down is not None:
        scratch += sd_scratch
    # The sorted rows, the two weight slabs and the dispatch slab are always
    # operands; the activation row scale, the two weight scale tables and the
    # two bias tables are there only where the build has them.
    n_inputs = (
        1
        + int(slab_operand)
        + N_WEIGHT_SLABS
        + int(has_act_scale and not fused_tables)
        + len(pt_shapes)
        + n_tab_inputs
        + N_SCALE_TABLES * int(has_scales)
        + int(has_w1_bias)
        + int(has_w2_bias)
        + 4 * (shared_down is not None)
    )

    # The tables and the operands after them (in_specs below).
    n_tables_after = n_tab_inputs + len(pt_shapes) + 4 * (shared_down is not None)

    def make_call(recv_rows, payload_shape=None):
        """The pallas_call for this build, at this arrival-buffer height
        (and, with payload_in_vmem, the exchanged payload's shape)."""
        # With payload_in_vmem the exchanged payload, whole, is a VMEM operand.
        payload_bytes = (
            host.array_vmem_bytes(payload_shape, jnp.int32, pltpu.get_tpu_info())
            if payload_in_vmem
            else 0
        )
        # A caller value, so it refuses rather than asserts: under `python
        # -O` a non-multiple truncates in the two divisions below and the
        # arrival buffer comes out short by up to ROWBLK - 1 rows, while the
        # combine still gathers at positions reaching recv_rows - 1.
        if recv_rows % ROWBLK:
            raise ValueError(
                f"the arrival buffer height {recv_rows} is not a whole "
                f"number of {ROWBLK}-row blocks, which is the unit every "
                "transport into it moves"
            )
        # contrib and cscl are sized for the no-drop worst case.
        contrib_rows = ragged_rows_alloc
        wire = form.wire_dtype
        arrival_shapes = (
            ((recv_rows, lane_blocks, HIDDEN_LANE_BLOCK), wire),
            (
                (host.arrival_mirror_rows(recv_rows, ep * g_local, tile_m), tile_m),
                jnp.float32,
            ),
        )
        arrivals_bytes = (
            sum(host.array_vmem_bytes(*a, pltpu.get_tpu_info()) for a in arrival_shapes)
            if vmem_arrivals
            else 0
        )
        arrival_struct = pltpu.VMEM if vmem_arrivals else jax.ShapeDtypeStruct
        out_shape = [
            *(arrival_struct(*a) for a in arrival_shapes),
            jax.ShapeDtypeStruct((contrib_rows, lane_blocks, HIDDEN_LANE_BLOCK), wire),
            jax.ShapeDtypeStruct(
                (host.contrib_mirror_rows(contrib_rows, g_local, tile_m), tile_m),
                jnp.float32,
            ),
            jax.ShapeDtypeStruct(
                (ragged_rows_alloc, lane_blocks, HIDDEN_LANE_BLOCK), form.act_dtype
            ),
        ]
        out_specs = [vmem if vmem_arrivals else hbm] * 2 + [hbm] * (len(out_shape) - 2)
        if fused_tables and combine_smem:
            out_shape += [
                pltpu.SMEM((ctab_words,), jnp.int32),
                pltpu.SMEM((pt_t * pt_k,), jnp.float32),
                pltpu.SMEM((pt_t,), jnp.int32),
            ]
            out_specs += [smem] * 3
        elif fused_tables:
            out_shape += [jax.ShapeDtypeStruct((ctab_words,), jnp.int32)]
            out_specs += [hbm]
        if shared_down is not None:
            out_shape += [jax.ShapeDtypeStruct((sd_t, sd_k), jnp.bfloat16)]
            out_specs += [hbm]
        if w1_prefetch:
            out_shape += [pltpu.VMEM(*w1_slots)]
            out_specs += [vmem]
        # Each suffix appears only when its feature is on, so a kernel that
        # fuses silu on eight-bit float weights with no biases keeps the name
        # it had before any of those operands existed, and every fingerprint
        # taken against it still matches.
        format_tag = {
            host.WeightFormat.FP8: "",
            host.WeightFormat.FP4: "_fp4w",
            host.WeightFormat.INT8: "_int8w",
            host.WeightFormat.BF16: "_bf16w",
        }[weight_format]
        bias_tag = ("_w13bias" if has_w1_bias else "") + (
            "_w2bias" if has_w2_bias else ""
        )
        name = (
            f"push_fused_moe"
            f"{format_tag}"
            f"{'' if act_fn == 'silu' else '_' + act_fn}"
            f"{bias_tag}"
            f"_g{g_local}_c{capacity}_nb{nbuf}_s{sc_prepush}"
            f"{'' if tail_barrier else '_notail'}"
            f"{'_hbmst' if hbm_staging else ''}"
            f"{'' if dispatch_ahead == 1 else f'_da{dispatch_ahead}'}"
            f"{'_1b' if single_barrier else ''}"
            f"{'_pt' if fused_tables else ''}"
            f"{'_ht' if tables_in_hbm else ''}"
            f"{'_own' if own_direct else ''}"
            f"{'_rt' if roll_top_rung else ''}"
            f"{'_sd' if shared_down is not None else ''}"
            f"{'_w1p' if w1_prefetch else ''}"
            f"{'_hd' if handed_dispatch else ''}"
            f"{'_er' if early_first_rows else ''}"
            f"{'_cs' if combine_smem else ''}"
            f"{'_va' if vmem_arrivals else ''}"
            f"{'_pv' if payload_in_vmem else ''}"
        )
        n_prefetch_call = 1 if tables_in_hbm else n_prefetch
        return pl.pallas_call(
            kernel,
            grid_spec=pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=n_prefetch_call,
                in_specs=[hbm] * (n_inputs - n_tables_after)
                + [smem if w1_prefetch else hbm] * n_tab_inputs
                + [vmem if payload_in_vmem else hbm]
                * min(1, n_tables_after - n_tab_inputs)
                + [hbm] * (n_tables_after - n_tab_inputs - 1)
                + [sem] * fused_tables
                + ([vmem, sem, sem] if w1_prefetch else [])
                + [sem] * handed_dispatch
                + [vmem] * (2 * combine_smem),
                out_specs=out_specs,
                scratch_shapes=tuple(scratch),
                grid=(),
            ),
            out_shape=out_shape,
            # The slab operand (last but the pair tables' inputs) is the
            # dispatch slab (output 4): rows pushed before the call stay put.
            input_output_aliases=(
                {
                    n_prefetch_call
                    + n_inputs
                    - 1
                    - len(pt_shapes)
                    - n_tab_inputs
                    - 4 * (shared_down is not None): 4
                }
                if slab_operand
                else {}
            )
            | (
                {n_prefetch_call + n_inputs + fused_tables: len(out_shape) - 1}
                if w1_prefetch
                else {}
            ),
            compiler_params=pltpu.CompilerParams(
                collective_id=COLLECTIVE_ID,
                # The gate/up slots, an operand here, sit in VMEM beside it.
                vmem_limit_bytes=host.vmem_limit()
                - w1_operand_bytes
                - cw_operand_bytes
                - arrivals_bytes
                - payload_bytes,
                # Bounds checks cost time and change no computed value; so do
                # the exit checks of its ~70 DMA semaphores, a serial run of
                # flag reads after the body on every call.
                disable_bounds_checks=True,
                disable_semaphore_checks=True,
            ),
            name=name,
        )

    def fn(
        tables,
        expert_rows,
        expert_base,
        act_q_sorted,
        act_scales,
        w1,
        w2,
        w1s,
        w2s,
        w1b=None,
        w2b=None,
        *,
        recv_rows,
        visit,
        counts,
        rank,
        dispatch,
        slab,
        pair_inputs=None,
        shared_down_inputs=None,
        w1_prefetched=None,
        combine_inputs=None,
    ):
        """The served ragged transport form; returns arrivals and scales.

        `dispatch` = (segment table, meta) from host.push_dispatch_segments,
        `slab` the SparseCore pre-push's output, aliased to the dispatch slab.
        `pair_inputs` (with `pair_tables`): the payload [ep, rows, 128] and
        the arrival / mirror / run bases (and the moved flags) as
        plan_kernel.build_pair_tables takes them, then the dispatch receive
        semaphores; `act_scales` is then None and `slab` the caller's
        dispatch slab.
        A `tables_in_hbm` build takes its eleven tables (kernel_table_shapes'
        order) as `tables`, and None for expert_rows, expert_base, visit,
        counts and dispatch.
        A `w1_prefetch` build takes `w1_prefetched` = (the gate/up weight
        slots, their semaphores, their up halves' semaphores, and with
        `handed_dispatch` the dispatch sends' semaphore, the first window's
        sends already on it), as W1Prefetch describes them.
        """
        # tables = the block-unit transport tuple and the row-unit push
        # tuple, (rows, base) from shard_expert_slabs, act_scales the
        # activation scale slab in the dense lane-block view
        # host.act_scale_slab_rows names, one f32 per slab row.
        # act_scales, w1s and w2s are the operands the weight format decides
        # on: the activation row scale exists where the rows were quantized
        # and the scale tables where the weights carry scales. w1b
        # [G, 2 * inter] and w2b [G, hidden] are the optional expert biases.
        # Whether each is present is a build-time property, so a mismatch is
        # a caller bug rather than a shape error deeper in. These are caller
        # operands, so they refuse rather than assert, for the reason stated
        # at the top of the builder -- and the failure here is not symmetric.
        # Supplying weight scales to a build whose format has none leaves
        # scale_args empty below and the operand is silently DROPPED, so the
        # kernel runs its matmuls with no weight scale applied and returns a
        # plausible, uniformly wrong result; this is the only guard for that
        # direction. (A build that wants scales and gets None fails loudly on
        # None.astype, and a missing bias fails on the pallas_call operand
        # count.) This is also the check that catches "you named bf16 and
        # supplied scales".
        if fused_tables != (pair_inputs is not None):
            raise ValueError("pair_inputs come with a pair_tables build")
        if (shared_down is not None) != (shared_down_inputs is not None):
            raise ValueError("shared_down_inputs come with a shared_down build")
        if w1_prefetch != (w1_prefetched is not None):
            raise ValueError("w1_prefetched comes with a w1_prefetch build")
        if combine_smem != (combine_inputs is not None):
            raise ValueError("combine_inputs come with a combine_smem build")
        for operand, present, what in (
            (act_scales, has_act_scale and not fused_tables, "activation row scale"),
            (w1s, has_scales, "gate/up weight scale table"),
            (w2s, has_scales, "down weight scale table"),
            (w1b, has_w1_bias, "gate/up bias"),
            (w2b, has_w2_bias, "down bias"),
        ):
            if (operand is not None) != present:
                raise ValueError(
                    f"the kernel was built for weight format "
                    f"{weight_format!r} with has_w1_bias={has_w1_bias} "
                    f"has_w2_bias={has_w2_bias}, which "
                    f"{'wants' if present else 'has no operand for'} the "
                    f"{what}, and it is "
                    f"{'present' if operand is not None else 'absent'}"
                )
        act_scale_arg = (
            (
                act_scales.reshape(
                    host.act_scale_slab_rows(ragged_rows_alloc), HIDDEN_LANE_BLOCK
                ),
            )
            if has_act_scale and not fused_tables
            else ()
        )
        scale_args = (
            (w1s.astype(jnp.float32), w2s.astype(jnp.float32)) if has_scales else ()
        )
        biases = tuple(b.astype(jnp.float32) for b in (w1b, w2b) if b is not None)
        call = make_call(
            recv_rows, tuple(pair_inputs[0].shape) if payload_in_vmem else None
        )
        if tables_in_hbm:
            prefetched = (rank.astype(jnp.int32),)
        else:
            prefetched = (
                *tables,
                expert_rows.astype(jnp.int32),
                expert_base.astype(jnp.int32),
                visit.astype(jnp.int32),
                counts.astype(jnp.int32),
                rank.astype(jnp.int32),
                *(d.astype(jnp.int32) for d in dispatch),
            )
        res = call(
            *prefetched,
            act_q_sorted.reshape(-1, lane_blocks, HIDDEN_LANE_BLOCK),
            *act_scale_arg,
            w1,
            w2,
            *scale_args,
            *biases,
            *(
                (slab.reshape(-1, lane_blocks, HIDDEN_LANE_BLOCK),)
                if slab_operand
                else ()
            ),
            *(tables if tables_in_hbm else ()),
            *(
                ()
                if pair_inputs is None
                else _pair_operands(*pair_inputs[:-1], in_vmem=payload_in_vmem)
            ),
            *(() if pair_inputs is None else (pair_inputs[-1],)),
            *(
                ()
                if shared_down_inputs is None
                else (
                    pltpu.with_memory_space_constraint(a, pltpu.HBM)
                    for a in shared_down_inputs
                )
            ),
            *(w1_prefetched or ()),
            *(
                ()
                if combine_inputs is None
                else (
                    pltpu.with_memory_space_constraint(
                        a.reshape(-1).astype(t), pltpu.VMEM
                    )
                    for a, t in zip(combine_inputs, (jnp.float32, jnp.int32))
                )
            ),
        )
        if w1_prefetch:
            res = res[:-1]  # the gate/up slots, dead past the call
        recv, rscl, _contrib, _contrib_scl, _slab, *extra_out = res
        return (recv, rscl, *extra_out)

    if w1_prefetch:
        fn.w1_prefetch = W1Prefetch(
            slots=w1_slots,
            nbuf=nbuf,
            slot_copy=w1_slot_copy,
            packed4=rhs_packed4,
            # The handed window is a requester's serial scalar issue on the
            # owners' critical path: its destinations go straight-line (32
            # rows a shard: ~1.3-2 us a layer); the per-visit pushes keep the
            # loop, whose code sits in the expert visit loop.
            dispatch=(
                (functools.partial(dispatch_window, unrolled=True), first_window)
                if handed_dispatch
                else None
            ),
        )
    # What w1_prefetch needs of the build (a distance of 0 refuses it).
    fn.prefetches = prefetches
    return fn


def _pair_operands(
    payload, recv_base, mirror_base, run_base, moved=None, in_vmem=False
):
    """The pair tables' operands, the bases lane-tiled as the exchange
    tables kernel emits them for this build (plan_kernel's padded_plan);
    `in_vmem`: the payload kept in VMEM (payload_in_vmem)."""
    if in_vmem:
        payload = pltpu.with_memory_space_constraint(payload, pltpu.VMEM)
    ops = [payload, recv_base, mirror_base, run_base]
    if moved is not None:
        ops.append(moved.reshape(1, 128))
    return [o.astype(jnp.int32) for o in ops]


class W1Prefetch(NamedTuple):
    """What a `w1_prefetch` expert kernel needs from its caller: gate/up weight
    slots of `slots` (shape, dtype), `nbuf` deep, with the gate half of slot
    0's copy started by `slot_copy(w1, slots_ref, sems, up_sems, expert, 0, 0)`
    (w1 a ref in the streamed view: packed u32 words when `packed4`), on
    [nbuf] semaphores. With `handed_dispatch`, `dispatch` = (window(dpairs,
    meta, rows, dispatch slab, receive semaphores, send semaphore, rank, lo,
    hi), the first window's end): the caller pushes visit positions
    [0, min(end, positions)) on the send semaphore it hands over."""

    slots: tuple
    nbuf: int
    slot_copy: Callable
    packed4: bool
    dispatch: tuple | None = None


_BUILD_CACHE = {}
_BUILD_CACHE_LOCK = threading.Lock()


def build_push_moe_kernel(**kwargs):
    """Memoizing front door for _build_push_moe_kernel (see v2's)."""
    key = tuple(sorted(kwargs.items()))
    fn = _BUILD_CACHE.get(key)
    if fn is None:
        with _BUILD_CACHE_LOCK:
            fn = _BUILD_CACHE.get(key)
            if fn is None:
                fn = _build_push_moe_kernel(**kwargs)
                _BUILD_CACHE[key] = fn
                logger.info(
                    "push fused EP MoE: built program %d for %s",
                    len(_BUILD_CACHE),
                    ", ".join(f"{k}={v}" for k, v in key),
                )
    return fn


# Tokens one fs-combine chunk reduces between two row waits; a multiple of
# COMBINE_GROUP, since the chunk's output is relaid out a tile group at a time.
FS_COMBINE_CHUNK = 32
# Chunks of arrival rows staged at once (the ring), and how many chunks ahead
# of the one being reduced their rows are started: 0 < lead < ring.
FS_COMBINE_RING = 4
FS_COMBINE_LEAD = 3
# SMEM and HBM tables are tiled by this many entries; a staged table slice
# starts and ends on a tile.
_TABLE_TILE = 128


def fs_combine_chunk(t_local, topk):
    """Tokens per chunk of the fs combine at this shape, or 0 where it does
    not apply: at least two blocks of FS_COMBINE_RING chunks, and two blocks'
    table entries (topk a token) whole tiles, so that where a block's slice
    sits in its staged window depends only on the block's parity."""
    for ch in (FS_COMBINE_CHUNK, COMBINE_GROUP):
        blk = FS_COMBINE_RING * ch
        if (
            not t_local % blk
            and t_local >= 2 * blk
            and not 2 * topk * blk % _TABLE_TILE
        ):
            return ch
    return 0


def fold_scaled_add(routed, addend, scale):
    """addend + routed * scale in the routed output's dtype: the scale and the
    shared-expert add as the MoE layer's caller applies them to its outputs
    (two ops in that dtype, each result rounded)."""
    return addend + routed * jnp.asarray(scale, routed.dtype)


def _build_combine_fs_kernel(
    *, t_local, topk, hidden, lane_blocks, wire_dtype, out_dtype, out_scale=None
):
    """out[i] = sum_k scales[scl[i, k]] * w[i, k] * arrivals[pos[i, k]].

    v2's combine with the arrival-scale lookup folded in: `scl` (the clamped
    mirror element) indexes the flattened arrival scale mirror in SMEM rather
    than through an XLA gather, which the SparseCore offloads and serializes
    behind its other work. Same f32 coefficient, same order over k.

    The kernel is a pipeline of chunks of `ch` tokens: chunk c waits for its
    topk * ch arrival rows (one DMA a row, started FS_COMBINE_LEAD chunks
    earlier into ring slot c % FS_COMBINE_RING), starts chunk c + lead's rows,
    sums its tokens and stores them. The time goes to the per-slot scalar
    work (a row's DMA, its coefficient) beside the per-element vector work,
    so both are kept to the minimum:

    * Every SMEM read in the loop has a static address. The tables are read
      a block of FS_COMBINE_RING chunks at a time, each block's slice staged
      by DMA into one of two fixed SMEM buffers, and the loop body is
      unrolled over the two; a dynamic index would cost an address add per
      read. The pos slice is the one lead chunks ahead.
    * The coefficient scales[scl] * w is formed on the vector unit from the
      two splats: the same f32 product, one scalar op a slot fewer.
    * A token is summed in the arrival row's layout ([lane blocks, 128], the
      token's hidden axis along sublanes) and stored in f32; the output tile
      group is read back with a sublane-strided load, one lane block of 16
      tokens at a time, and rounded to bf16 there.

    With `out_scale`, the call also takes the token mask and an addend of the
    output's shape and returns what the layer's caller would make of them:
    the combine, zero on masked rows, rounded, times out_scale, rounded, plus
    the addend, rounded (see `fold_scaled_add`). The addend's rows are fetched
    beside the chunk's arrival rows.
    """
    ch = fs_combine_chunk(t_local, topk)
    assert ch, (t_local, topk)
    ring, lead = FS_COMBINE_RING, FS_COMBINE_LEAD
    gt = COMBINE_GROUP
    lanes = HIDDEN_LANE_BLOCK
    blk = ring * ch
    n_blocks = t_local // blk
    n_tab = topk * blk
    # A token's f32 sum, padded to whole registers in the accumulator.
    acc_rows = align_up(lane_blocks, 8)
    # Block b reads its own tokens' scl and w and starts the rows of the
    # tokens lead chunks past its own, so its pos slice is `shift` entries
    # later. Each slice is staged as the tile-aligned window around it; its
    # offset in the window is static per buffer (fs_combine_chunk).
    shift = topk * lead * ch
    window = align_up(n_tab, _TABLE_TILE) + _TABLE_TILE

    def at(buf, base):
        """(window start, slice offset in it) of block b's slice that starts
        `base` entries into the block, for b of parity buf."""
        off = (buf * n_tab + base) % _TABLE_TILE
        return buf * n_tab + base - off, off

    # The loop covers pairs of blocks; the last two or three are unrolled
    # after it, the last one starting no rows past the end.
    tail = 2 + n_blocks % 2
    # A window the loop stages (blocks up to the first unrolled one) is whole
    # and must lie in the table; the unrolled blocks' windows stop at its end
    # instead. The tables are padded only to whole tiles and as far as the
    # loop's windows need.
    first_tail = n_blocks - tail
    table_len = max(
        align_up(t_local * topk, _TABLE_TILE),
        first_tail * n_tab + at(0, shift)[0] + window,
    )
    fold = out_scale is not None

    def kernel(*refs):
        if fold:
            pos_sm, scales_sm, keep_sm, pos_hbm, scl_hbm, tw_hbm, arr_hbm, add_hbm = (
                refs[:8]
            )
            refs = refs[8:]
        else:
            pos_sm, scales_sm, pos_hbm, scl_hbm, tw_hbm, arr_hbm = refs[:6]
            refs = refs[6:]
        out_hbm, pos_st, scl_st, tw_st, rows_vm, acc_vm, out_vm = refs[:7]
        row_sems, out_sems, tab_sems, *add_scratch = refs[7:]

        def add_copy(c, slot):
            add_vm, add_sems = add_scratch
            return pltpu.make_async_copy(
                add_hbm.at[pl.ds(c * ch, ch)], add_vm.at[slot], add_sems.at[slot]
            )

        def stage_copies(b, buf):
            # b - buf is even, so (b - buf) * n_tab is whole tiles.
            pair = (b - buf) * n_tab
            copies = []
            for i, (src, st, base) in enumerate(
                ((pos_hbm, pos_st, shift), (scl_hbm, scl_st, 0), (tw_hbm, tw_st, 0))
            ):
                start = pair + at(buf, base)[0]
                if isinstance(b, int) and b > first_tail:
                    size = min(window, table_len - start)
                else:
                    start, size = pl.multiple_of(start, _TABLE_TILE), window
                copies.append(
                    pltpu.make_async_copy(
                        src.at[pl.ds(start, size)],
                        st.at[pl.ds(buf * window, size)],
                        tab_sems.at[i, buf],
                    )
                )
            return copies

        def start_row(p, slot, u, k):
            # Alternate queues by slot: an in-order queue retires a small
            # descriptor slower than its bytes. Both signal the slot's one
            # semaphore, which counts bytes and not descriptors.
            pltpu.make_async_copy(
                arr_hbm.at[p], rows_vm.at[slot, k * ch + u], row_sems.at[slot]
            ).start(priority=k % 2)

        def coef(buf, e):
            e += buf * window + at(buf, 0)[1]
            c = jnp.full((8, lanes), scales_sm[scl_st[e]], jnp.float32)
            c = c * jnp.full((8, lanes), tw_st[e], jnp.float32)
            return jnp.tile(c, (pl.cdiv(lane_blocks, 8), 1))[:lane_blocks]

        def one_chunk(b, buf, r, last):
            slot, nslot = r, (r + lead) % ring
            pos_at = buf * window + at(buf, shift)[1]
            pltpu.make_async_copy(
                rows_vm.at[slot], rows_vm.at[slot], row_sems.at[slot]
            ).wait()
            starts = not (last and r + lead >= ring)
            if fold:
                add_copy(0, slot).wait()
                if starts:
                    add_copy(b * ring + r + lead, nslot).start()

            @pl.when(b > 0)
            def _():
                pltpu.make_async_copy(
                    out_vm.at[slot], out_vm.at[slot], out_sems.at[slot]
                ).wait()

            for u in range(ch):
                e0 = (r * ch + u) * topk
                if starts:
                    for k in range(topk):
                        start_row(pos_st[pos_at + e0 + k], nslot, u, k)
                acc = None
                for k in range(topk):
                    term = rows_vm[slot, k * ch + u].astype(jnp.float32) * coef(
                        buf, e0 + k
                    )
                    acc = term if acc is None else acc + term
                if fold:
                    keep = keep_sm[b * blk + r * ch + u] != 0
                    acc = jnp.where(keep, acc, jnp.zeros_like(acc))
                g, gu = divmod(u, gt)
                acc_vm[g, pl.ds(gu * acc_rows, lane_blocks)] = acc
            for g in range(ch // gt):
                for lb in range(lane_blocks):
                    tile = (slot, pl.ds(g * gt, gt), pl.ds(lb * lanes, lanes))
                    v = acc_vm[g, pl.ds(lb, gt, stride=acc_rows)].astype(out_dtype)
                    if fold:
                        v = fold_scaled_add(v, add_scratch[0][tile], out_scale)
                    out_vm[tile] = v
            pltpu.make_async_copy(
                out_vm.at[slot],
                out_hbm.at[pl.ds(b * blk + r * ch, ch)],
                out_sems.at[slot],
            ).start()

        def one_block(b, buf, last=False):
            for cp in stage_copies(b, buf):
                cp.wait()
            if not last:
                for cp in stage_copies(b + 1, 1 - buf):
                    cp.start()
            for r in range(ring):
                one_chunk(b, buf, r, last)

        def block_pair(j, carry):
            for buf in range(2):
                one_block(2 * j + buf, buf)
            return carry

        for cp in stage_copies(0, 0):
            cp.start()
        for c in range(lead):
            for u in range(ch):
                for k in range(topk):
                    start_row(pos_sm[(c * ch + u) * topk + k], c, u, k)
            if fold:
                add_copy(c, c).start()
        lax.fori_loop(0, (n_blocks - tail) // 2, block_pair, jnp.int32(0))
        for i in range(tail):
            one_block(
                n_blocks - tail + i,
                i % 2,
                last=i == tail - 1,
            )
        for s in range(ring):
            pltpu.make_async_copy(out_vm.at[s], out_vm.at[s], out_sems.at[s]).wait()

    hbm = pl.BlockSpec(memory_space=pltpu.MemorySpace.HBM)
    add_scratch = (
        (
            pltpu.VMEM((ring, ch, hidden), out_dtype),
            pltpu.SemaphoreType.DMA((ring,)),
        )
        if fold
        else ()
    )
    call = pl.pallas_call(
        kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=2 + fold,
            in_specs=[hbm] * (4 + fold),
            out_specs=hbm,
            scratch_shapes=(
                pltpu.SMEM((2 * window,), jnp.int32),
                pltpu.SMEM((2 * window,), jnp.int32),
                pltpu.SMEM((2 * window,), jnp.float32),
                pltpu.VMEM((ring, topk * ch, lane_blocks, lanes), wire_dtype),
                pltpu.VMEM((ch // gt, gt * acc_rows, lanes), jnp.float32),
                pltpu.VMEM((ring, ch, hidden), out_dtype),
                pltpu.SemaphoreType.DMA((ring,)),
                pltpu.SemaphoreType.DMA((ring,)),
                pltpu.SemaphoreType.DMA((3, 2)),
                *add_scratch,
            ),
            grid=(),
        ),
        out_shape=jax.ShapeDtypeStruct((t_local, hidden), out_dtype),
        compiler_params=pltpu.CompilerParams(
            vmem_limit_bytes=host.vmem_limit(), disable_bounds_checks=True
        ),
        name=f"moe_v2_combine_t{t_local}_k{topk}_c{ch}_r{ring}_l{lead}_fs"
        + ("_add" if fold else ""),
    )

    def fn(arrivals, arrival_scales, scl, topk_weights, pos, keep=None, addend=None):
        # Every table flattens TOKEN-major, like v2's combine, padded to
        # table_len. pos rides scalar prefetch for the first lead chunks'
        # rows and HBM for the rest.
        def flat(table, dtype):
            table = table.astype(dtype).reshape(-1)
            if table.size == table_len:  # no zero-width pad op in the program
                return table
            return jnp.pad(table, (0, table_len - table.size))

        pos = flat(pos, jnp.int32)
        scales = arrival_scales.astype(jnp.float32).reshape(-1)
        tables = (
            pos,
            flat(scl, jnp.int32),
            flat(topk_weights, jnp.float32),
            arrivals,
        )
        if not fold:
            return call(pos, scales, *tables)
        return call(pos, scales, keep.astype(jnp.int32).reshape(-1), *tables, addend)

    return fn


_COMBINE_CACHE = {}
_COMBINE_CACHE_LOCK = threading.Lock()


def build_combine_fs_kernel(**kwargs):
    """Memoizing front door for _build_combine_fs_kernel."""
    key = tuple(sorted((k, str(v)) for k, v in kwargs.items()))
    fn = _COMBINE_CACHE.get(key)
    if fn is None:
        with _COMBINE_CACHE_LOCK:
            fn = _COMBINE_CACHE.get(key)
            if fn is None:
                fn = _build_combine_fs_kernel(**kwargs)
                _COMBINE_CACHE[key] = fn
    return fn


def decode_combine_applies(t_local):
    """Whether the one-pass decode combine serves this step's shape: below the
    pipelined combine's floor, whole bf16 output tiles, and at most
    COMBINE_TOKENS tokens -- what one step of the pipelined combine stages and
    waits for at once (at the drafter's 240 rows x 3 the single wait on every
    row never returned)."""
    return (
        not combine_step_tokens(t_local)
        and t_local % COMBINE_GROUP == 0
        and t_local <= COMBINE_TOKENS
    )


class _TableSlice:
    """Words [off, ...) of a 1-D SMEM table, indexed from 0."""

    def __init__(self, ref, off):
        self.ref, self.off = ref, off

    def __getitem__(self, j):
        return self.ref[self.off + j]


def combine_table_words(t_local, topk):
    """Words of the decode combine's packed table: the arrival row, then the
    mirror sublane, then the lane of each routed pair, each field
    pair_payload_rows * 128 words long."""
    return 3 * plan_kernel.pair_payload_rows(t_local, topk) * 128


def _build_combine_decode_kernel(
    *,
    t_local,
    topk,
    mirror_lanes,
    lane_blocks,
    wire_dtype,
    out_dtype,
    out_scale=None,
    packed=False,
    smem_tables=False,
    vmem_arrivals=False,
):
    """out[i] = sum_k scales[scl[i, k]] * w[i, k] * arrivals[pos[i, k]], for a
    decode step's few tokens.

    The fs combine's arithmetic (same f32 coefficient, same order over k)
    without its step pipeline: every arrival row and the mirror sublane
    holding its scale are fetched up front, then one pass sums them. XLA's
    epilogue at these sizes gathers the rows on the TensorCore one at a time
    and reads the whole scale mirror to look up t_local * topk values.

    `sub`/`lane` split the clamped mirror position; the sublane's 128 scales
    land in SMEM and the lane is read there. `keep` (one 0/1 a token) marks
    the tokens that route: the rest (a bucket's padding) fetch nothing and
    come out zero, and a kept token's terms are unchanged.

    With `out_scale`, the call also takes an addend of the output's shape and
    returns `fold_scaled_add(combine, addend, out_scale)` as the fs combine
    does, the unrouted tokens' combine being zero.

    `packed`: pos, sub and lane arrive as one table (the fused push kernel's,
    combine_table_words), one scalar prefetch for the three.

    `smem_tables`, with `packed`: the packed table, the weights and the keep
    flags are SMEM operands (the push kernel's combine_smem outputs) rather
    than scalar prefetches, so nothing is copied before the body.

    `vmem_arrivals`, with `smem_tables`: the arrival rows and their scale
    mirror are VMEM operands (the push kernel's vmem_arrivals outputs) read in
    place: no DMA at all, so nothing the call does waits behind another
    transfer on the HBM queues (XLA starts the next layer's weight prefetch
    beside the combine).
    """
    if smem_tables and not packed:
        raise ValueError("smem_tables comes with packed")
    if vmem_arrivals and not smem_tables:
        raise ValueError("vmem_arrivals comes with smem_tables")
    n = t_local * topk
    field_words = combine_table_words(t_local, topk) // 3
    gt = COMBINE_GROUP
    hidden = lane_blocks * HIDDEN_LANE_BLOCK
    fold = out_scale is not None

    def kernel(*refs):
        if packed:
            tab_sm, tw_sm, keep_sm, scales_ref, arr_ref, *refs = refs
            pos_sm, sub_sm, lane_sm = (
                _TableSlice(tab_sm, f * field_words) for f in range(3)
            )
        else:
            pos_sm, sub_sm, lane_sm, tw_sm, keep_sm, scales_ref, arr_ref, *refs = refs
        if vmem_arrivals:
            add_ref = refs.pop(0) if fold else None
            out_ref, tile_vm, kept_sm, pad_sm = refs
        elif fold:
            add_ref, out_ref, rows_vm, scl_sm, tile_vm, kept_sm, pad_sm, sems = refs
        else:
            out_ref, rows_vm, scl_sm, tile_vm, kept_sm, pad_sm, sems = refs

        def compact(i, kept):
            # Both written every token; each kept only where its count
            # advances past it.
            kept_sm[kept] = i
            pad_sm[i - kept] = i
            return kept + keep_sm[i]

        def start(c, carry):
            i = kept_sm[c]
            for k in range(topk):
                j = i * topk + k
                # Alternate queues by slot, as the pipelined combine does.
                pltpu.make_async_copy(
                    arr_ref.at[pos_sm[j]], rows_vm.at[k * t_local + i], sems.at[0]
                ).start(priority=k % 2)
                pltpu.make_async_copy(
                    scales_ref.at[pl.ds(sub_sm[j], 1)],
                    scl_sm.at[pl.ds(j, 1)],
                    sems.at[1],
                ).start()
            return carry

        def wait_tokens(tokens):
            # DMA semaphores count bytes: one wait the size of `tokens`
            # tokens' topk rows, and one for their sublanes; this holds while
            # `start` issues exactly topk of each for every kept token.
            w = tokens * topk
            pltpu.make_async_copy(
                scl_sm.at[pl.ds(0, w)], scl_sm.at[pl.ds(0, w)], sems.at[1]
            ).wait()
            pltpu.make_async_copy(
                rows_vm.at[pl.ds(0, w)], rows_vm.at[pl.ds(0, w)], sems.at[0]
            ).wait()

        # Loops over the compacted ids rather than guarded loops over every
        # token: the compiler predicates a guarded DMA body, which still
        # issues every token's scalar work, and a guarded reduce body adds
        # its branches to every routed token.
        kept = lax.fori_loop(0, t_local, compact, jnp.int32(0))
        if not vmem_arrivals:
            lax.fori_loop(0, kept, start, jnp.int32(0))
            # The kept count, waited as a sum of static powers of two.
            for b in reversed(range(t_local.bit_length())):
                pl.when((kept & (1 << b)) != 0)(functools.partial(wait_tokens, 1 << b))
        lane_ids = lax.broadcasted_iota(jnp.int32, (1, mirror_lanes), 1)

        def coefficient(j):
            if not vmem_arrivals:
                return scl_sm[j, lane_sm[j]] * tw_sm[j]
            # The pair's scale out of its mirror sublane: the one lane kept,
            # the rest -inf, so the max is that scale exactly.
            sub = scales_ref[pl.ds(sub_sm[j], 1), :]
            scale = jnp.max(
                jnp.where(lane_ids == lane_sm[j], sub, -jnp.inf), axis=1, keepdims=True
            )
            return scale * tw_sm[j]

        def row(i, k):
            if vmem_arrivals:
                return arr_ref[pos_sm[i * topk + k]]
            return rows_vm[k * t_local + i]

        def reduce_token(c, carry):
            i = kept_sm[c]
            acc = None
            for k in range(topk):
                term = row(i, k).astype(jnp.float32) * coefficient(i * topk + k)
                acc = term if acc is None else acc + term
            tile_vm[i] = cast(jax.Array, acc).astype(out_dtype)
            return carry

        def zero_token(c, carry):
            tile_vm[pad_sm[c]] = jnp.zeros((lane_blocks, HIDDEN_LANE_BLOCK), out_dtype)
            return carry

        lax.fori_loop(0, kept, reduce_token, jnp.int32(0))
        lax.fori_loop(0, t_local - kept, zero_token, jnp.int32(0))
        for g in range(t_local // gt):
            rows = tile_vm[pl.ds(g * gt, gt)].reshape(gt, hidden)
            if fold:
                rows = fold_scaled_add(rows, add_ref[pl.ds(g * gt, gt)], out_scale)
            out_ref[pl.ds(g * gt, gt)] = rows

    arrivals_space = pltpu.MemorySpace.VMEM if vmem_arrivals else pltpu.MemorySpace.HBM
    rows_bytes = (
        0
        if vmem_arrivals
        else n * lane_blocks * HIDDEN_LANE_BLOCK * jnp.dtype(wire_dtype).itemsize
    )
    tile_bytes = t_local * hidden * jnp.dtype(out_dtype).itemsize
    call = pl.pallas_call(
        kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=0 if smem_tables else 3 if packed else 5,
            in_specs=[pl.BlockSpec(memory_space=pltpu.MemorySpace.SMEM)]
            * (3 * smem_tables)
            + [pl.BlockSpec(memory_space=arrivals_space)] * 2
            + [pl.BlockSpec(memory_space=pltpu.MemorySpace.VMEM)] * fold,
            out_specs=pl.BlockSpec(memory_space=pltpu.MemorySpace.VMEM),
            scratch_shapes=(
                ()
                if vmem_arrivals
                else (
                    pltpu.VMEM((n, lane_blocks, HIDDEN_LANE_BLOCK), wire_dtype),
                    pltpu.SMEM((n, mirror_lanes), jnp.float32),
                )
            )
            + (
                pltpu.VMEM((t_local, lane_blocks, HIDDEN_LANE_BLOCK), out_dtype),
                pltpu.SMEM((t_local,), jnp.int32),
                pltpu.SMEM((t_local,), jnp.int32),
            )
            + (() if vmem_arrivals else (pltpu.SemaphoreType.DMA((2,)),)),
            grid=(),
        ),
        out_shape=jax.ShapeDtypeStruct((t_local, hidden), out_dtype),
        # Only what the call holds (plus slack for Mosaic's own scratch), so
        # XLA can keep the layer's neighbouring values in VMEM around it.
        compiler_params=pltpu.CompilerParams(
            vmem_limit_bytes=rows_bytes + (2 + fold) * tile_bytes + (2 << 20),
            disable_bounds_checks=True,
            disable_semaphore_checks=True,
        ),
        name=f"moe_combine_decode_t{t_local}_k{topk}"
        + ("_add" if fold else "")
        + ("_pk" if packed else "")
        + ("_sm" if smem_tables else "")
        + ("_va" if vmem_arrivals else ""),
    )

    # One jit around the call: the HBM pins below are only for the pallas_call
    # to read, and an eager shard_map would hand them to other primitives.
    @jax.jit
    def smem_call(tables, arrival_scales, arrivals, *addend):
        return call(
            *tables,
            *(
                (arrival_scales, arrivals)
                if vmem_arrivals
                else (
                    pltpu.with_memory_space_constraint(arrival_scales, pltpu.HBM),
                    pltpu.with_memory_space_constraint(arrivals, pltpu.HBM),
                )
            ),
            *addend,
        )

    @jax.jit
    def pinned_call(*args):
        n_tab = 1 if packed else 3
        tables, (tw, keep, arrival_scales, arrivals, *addend) = (
            args[:n_tab],
            args[n_tab:],
        )
        if packed:
            # The push kernel leaves it in HBM: prefetched from there, not
            # staged into VMEM by a copy of its own first.
            tables = (pltpu.with_memory_space_constraint(tables[0], pltpu.HBM),)
        # Left in HBM: only t_local * topk rows and sublanes are read, and
        # otherwise XLA stages both whole buffers into VMEM ahead of the call.
        return call(
            *tables,
            tw,
            keep,
            pltpu.with_memory_space_constraint(arrival_scales, pltpu.HBM),
            pltpu.with_memory_space_constraint(arrivals, pltpu.HBM),
            *addend,
        )

    def fn(
        arrivals, arrival_scales, scl, topk_weights, pos, keep, addend=None, tables=None
    ):
        """`tables`: a packed build's table in place of `pos` and `scl`; an
        smem_tables build's (table, weights, keep), in place of `pos`, `scl`,
        `topk_weights` and `keep`."""
        if fold != (addend is not None):
            raise ValueError("the addend goes with out_scale, and only with it")
        if packed != (tables is not None):
            raise ValueError("a packed build takes the packed tables, and only it")
        if smem_tables:
            return smem_call(
                tuple(tables),
                arrival_scales.astype(jnp.float32),
                arrivals,
                *(() if addend is None else (addend,)),
            )
        if packed:
            idx = (tables,)
        else:
            # Token-major tables, like the fs combine.
            scl = scl.astype(jnp.int32).reshape(-1)
            idx = (
                pos.astype(jnp.int32).reshape(-1),
                scl // mirror_lanes,
                scl % mirror_lanes,
            )
        return pinned_call(
            *idx,
            topk_weights.astype(jnp.float32).reshape(-1),
            keep.astype(jnp.int32).reshape(-1),
            arrival_scales.astype(jnp.float32),
            arrivals,
            *(() if addend is None else (addend,)),
        )

    return fn


def build_combine_decode_kernel(**kwargs):
    """Memoizing front door for _build_combine_decode_kernel."""
    key = ("decode",) + tuple(sorted((k, str(v)) for k, v in kwargs.items()))
    fn = _COMBINE_CACHE.get(key)
    if fn is None:
        with _COMBINE_CACHE_LOCK:
            fn = _COMBINE_CACHE.get(key)
            if fn is None:
                fn = _build_combine_decode_kernel(**kwargs)
                _COMBINE_CACHE[key] = fn
    return fn
