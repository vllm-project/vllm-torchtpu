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
"""TensorCore MoE combine for expert-sorted GMM output (EP, large batches).

out[t] = sum_j w[t, j] * x[pos[t, j]] over the token's valid (local) routes,
where x holds the routed rows grouped by local expert and, within an expert,
in ascending token order (the stable sorts in fused_moe_gmm guarantee it). So
for a block of TB tokens, expert e's rows are one contiguous range of x. Each
block DMAs the 16-row tiles covering its ranges (aligned: bf16 rows are packed
in pairs, so a single row is not a DMA unit) into VMEM, and an MXU product
with the block's [TB, rows] weight matrix (at most `topk` nonzeros per token
row) sums them. Later blocks' tiles load while block b computes.

Against the SparseCore gather-reduce this moves ~2-3x the routed bytes (tile
rounding), at TensorCore HBM bandwidth, and frees the SparseCore for the
residual all-reduces.
"""

import functools
import os

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels import tight_vmem

# Rows per DMA unit: one sublane tile of packed bf16.
TILE_ROWS = 16
# Rows per MXU contraction chunk.
_CHUNK_ROWS = 256
# weights_of builds the one-hot in bf16, exact for row offsets up to 256.
assert _CHUNK_ROWS <= 256
_TILES_PER_CHUNK = _CHUNK_ROWS // TILE_ROWS
TOKEN_BLOCK = 256
_VMEM_LIMIT_BYTES = 60 * 1024 * 1024
# Output pass: columns per MXU product / store (routed and shared products).
SHARED_N_CHUNK = 256
# Blocks of up to this many chunks take the straight-line (unrolled) path;
# longer ones loop over chunks with an f32 accumulator in VMEM, far slower.
_FUSED_MAX_CHUNKS = 2
# The same for the routed-only kernel's 512-token blocks: ~31 tiles each at
# uniform EP routing, and more on a rank with more than its share of the
# routes, so two chunks (32 tiles) would leave most blocks on the loop.
_WIDE_FUSED_MAX_CHUNKS = 3
# Tile buffers of the routed-only kernel, at most (`_routed_layout`).
_ROUTED_TILE_BUFFERS = 4
# Shared expert's product computed before the block's tile wait (overlaps the
# tile DMAs; one more bf16 [TB, H] scratch). TPU_MOE_TC_COMBINE_SHARED_EARLY.
_SHARED_EARLY = os.environ.get("TPU_MOE_TC_COMBINE_SHARED_EARLY", "0") == "1"
# Shared down weights the kernel takes as they are and converts in VMEM.
_FP8_WEIGHTS = (jnp.float8_e4m3fn, jnp.float8_e5m2)
# VMEM limit when the shared expert's down weight is resident.
_SHARED_VMEM_LIMIT_BYTES = 64 * 1024 * 1024


def max_tiles(token_block: int, topk: int, num_experts: int) -> int:
    """Tiles one block can need: its routed rows plus up to two partial tiles
    per expert range, rounded up to whole contraction chunks."""
    tiles = token_block * topk // TILE_ROWS + 2 * num_experts
    return -(-tiles // _TILES_PER_CHUNK) * _TILES_PER_CHUNK


def shapes_supported(
    num_tokens: int, hidden: int, topk: int, num_experts: int, dtype
) -> bool:
    """`supported` without its VMEM budget (kernels that hold other blocks
    of the same tiles price their own)."""
    if dtype != jnp.bfloat16 or hidden % 128 or num_tokens % TOKEN_BLOCK:
        return False
    # Lane-dense route blocks of >= 8 tokens per 128 lanes (top-1..16 dividing
    # 128); other top-k take the SparseCore combine.
    if topk > 16 or 128 % topk or TOKEN_BLOCK * topk % 128:
        return False
    tiles = max_tiles(TOKEN_BLOCK, topk, num_experts)
    return tiles * TILE_ROWS < 2**14  # buffer rows pass the MXU as 2 x 7 bits


def _routed_vmem_bytes(
    token_block: int, hidden: int, topk: int, num_experts: int, buffers: int = 2
) -> int:
    tiles = max_tiles(token_block, topk, num_experts)
    return (
        buffers * tiles * TILE_ROWS * hidden * 2  # tile buffers
        + token_block * hidden * 4  # f32 accumulator
        + 2 * token_block * hidden * 2  # output blocks
    )


def supported(num_tokens: int, hidden: int, topk: int, num_experts: int, dtype) -> bool:
    if not shapes_supported(num_tokens, hidden, topk, num_experts, dtype):
        return False
    vmem = _routed_vmem_bytes(TOKEN_BLOCK, hidden, topk, num_experts)
    return vmem <= _VMEM_LIMIT_BYTES - 8 * 1024 * 1024


def _routed_layout(
    num_tokens: int, hidden: int, topk: int, num_experts: int
) -> tuple[int, int]:
    """(tokens per grid step, tile buffers) of the routed-only kernel.

    Twice TOKEN_BLOCK where the tokens split into such blocks and their
    buffers fit. Per token, a wider block loads fewer x tiles (each expert's
    range is longer, so its partial edge tiles are shared by more tokens) and
    pays the per-block work (DMA issue, route split, edge masking) half as
    often. Then as many tile buffers as fit, up to _ROUTED_TILE_BUFFERS: a
    block's tiles are issued that many blocks minus one ahead, which keeps
    more of them in flight than double buffering does."""
    budget = _VMEM_LIMIT_BYTES - 8 * 1024 * 1024
    wide = 2 * TOKEN_BLOCK
    token_block = wide
    if (
        num_tokens % wide
        or max_tiles(wide, topk, num_experts) * TILE_ROWS >= 2**14
        or _routed_vmem_bytes(wide, hidden, topk, num_experts) > budget
    ):
        token_block = TOKEN_BLOCK
    buffers = _ROUTED_TILE_BUFFERS
    while (
        buffers > 2
        and _routed_vmem_bytes(token_block, hidden, topk, num_experts, buffers) > budget
    ):
        buffers -= 1
    return token_block, buffers


def supported_shared(
    num_tokens: int,
    hidden: int,
    topk: int,
    num_experts: int,
    dtype,
    shared_k: int,
    weight_dtype=jnp.bfloat16,
) -> bool:
    """`supported` plus the shared expert's resident bf16 down weight
    [shared_k, hidden] (and, for an fp8 `weight_dtype`, its staging copy)
    and double-buffered activation blocks."""
    if not supported(num_tokens, hidden, topk, num_experts, dtype):
        return False
    if shared_k % 128 or hidden % SHARED_N_CHUNK:
        return False
    tiles = max_tiles(TOKEN_BLOCK, topk, num_experts)
    vmem = (
        2 * tiles * TILE_ROWS * hidden * 2
        + TOKEN_BLOCK * hidden * 4
        + 2 * TOKEN_BLOCK * hidden * 2
        + shared_k * hidden * 2  # resident down weight
        + (shared_k * hidden if weight_dtype in _FP8_WEIGHTS else 0)  # staging
        + 2 * TOKEN_BLOCK * shared_k * 2  # activation blocks
        + 2 * hidden * 2  # scale
        + (TOKEN_BLOCK * hidden * 2 if _SHARED_EARLY else 0)  # early product
    )
    return vmem <= _SHARED_VMEM_LIMIT_BYTES - 6 * 1024 * 1024


def _plan(
    pos,
    valid,
    group_sizes,
    num_tokens: int,
    topk: int,
    token_block: int,
    slot_major: bool = False,
):
    """Per block: the x tiles to load (in buffer order) and their count, and
    each route's row in the block's buffer (-1: not a local route), flat in
    route order as [nb, token_block * topk // 128, 128]: lane-dense blocks;
    ``slot_major``: [nb, topk, token_block] (slot j of every token in row j).
    """
    num_experts = group_sizes.shape[0]
    nb = num_tokens // token_block
    ends = jnp.cumsum(group_sizes)
    expert = jnp.sum(pos[:, None] >= ends[None, :], axis=1, dtype=jnp.int32)
    valid = valid & (expert < num_experts)
    big = jnp.int32(2**30)
    eid = jnp.arange(num_experts, dtype=jnp.int32)
    hit = valid[:, None] & (expert[:, None] == eid[None, :])  # [T*k, E]
    hit = hit.reshape(nb, token_block * topk, num_experts)
    pos_b = pos.reshape(nb, token_block * topk, 1)
    lo = jnp.min(jnp.where(hit, pos_b, big), axis=1)  # [nb, E]
    hi = jnp.max(jnp.where(hit, pos_b + 1, 0), axis=1)
    present = hi > 0
    first = jnp.where(present, lo // TILE_ROWS, 0)
    ntiles = jnp.where(present, -(-hi // TILE_ROWS) - first, 0)
    tile_end = jnp.cumsum(ntiles, axis=1)  # [nb, E]
    tile_off = tile_end - ntiles
    total = tile_end[:, -1]
    maxt = max_tiles(token_block, topk, num_experts)
    slot = jnp.arange(maxt, dtype=jnp.int32)
    slot_expert = jnp.sum(
        slot[None, :, None] >= tile_end[:, None, :], axis=2, dtype=jnp.int32
    )
    slot_expert = jnp.minimum(slot_expert, num_experts - 1)
    # Gathers along these small axes lower to slow XLA gathers; one-hot
    # contractions over the local experts do the same selection.
    slot_hot = slot_expert[..., None] == eid  # [nb, maxt, E]
    tiles = (
        jnp.sum(jnp.where(slot_hot, (first - tile_off)[:, None, :], 0), axis=2)
        + slot[None, :]
    )
    tiles = jnp.where(slot[None, :] < total[:, None], tiles, 0)
    # A route's buffer row: its expert's buffer offset plus its offset from
    # the first loaded tile of that expert.
    shift = (tile_off - first) * TILE_ROWS  # [nb, E]
    route_shift = jnp.sum(jnp.where(hit, shift[:, None, :], 0), axis=2)
    row = route_shift + pos.reshape(nb, -1)
    row = jnp.where(valid.reshape(nb, -1), row, -1)
    if slot_major:
        # Buffer rows are < 2**14 (`shapes_supported`): two bf16-exact halves.
        biased = row.reshape(-1) + 1  # -1 (no local route) -> 0
        halves = [
            (biased >> 7).astype(jnp.bfloat16),
            (biased & 127).astype(jnp.bfloat16),
        ]
        hi, lo = (_slot_major(h, topk, token_block) for h in halves)
        row = (hi * 128 + lo).astype(jnp.int32) - 1
    else:
        row = row.reshape(nb, -1, 128)
    return (
        tiles.reshape(-1).astype(jnp.int32),
        total.astype(jnp.int32),
        row.astype(jnp.int32),
    )


def _slot_major(v, topk: int, token_block: int):
    """Token-major routes [T * topk] (bf16 values) as f32 [T / token_block,
    topk, token_block]: slot j of every token in row j.

    A transpose of the [T, topk] view lowers to relayout copies of an array
    whose minor dimension pads `topk` to 128 lanes (~4 us each at T=8192);
    an exact 0/1 permutation matmul per 128 tokens (lane-dense [T / 128,
    128 * topk] rows) and a transpose of major dimensions do the same."""
    width = 128 * topk
    src = lax.broadcasted_iota(jnp.int32, (width, width), 0)
    dst = lax.broadcasted_iota(jnp.int32, (width, width), 1)
    # Route (m, j) of a 128-token group: source lane m * topk + j, column j * 128 + m.
    perm = (dst == (src % topk) * 128 + src // topk).astype(jnp.bfloat16)
    out = jnp.dot(
        v.reshape(-1, width), perm, preferred_element_type=jnp.float32
    )  # [T / 128, topk * 128]
    nb = v.shape[0] // (topk * token_block)
    out = out.reshape(nb, token_block // 128, topk, 128).transpose(0, 2, 1, 3)
    return out.reshape(nb, topk, token_block)


def _bf16_parts(v):
    """bf16 terms that sum to `v` (f32) exactly (bf16 shares f32's exponent
    range; values within a bf16 ulp of the f32 max would round to inf)."""
    if v.dtype == jnp.bfloat16:
        return [v]
    parts = []
    for _ in range(3):  # 3 x 8 significant bits cover f32's 24
        p = v.astype(jnp.bfloat16)
        parts.append(p)
        v = v - p.astype(jnp.float32)
    return parts


def _routes_by_slot(rows, w, topk):
    """Splits a block's token-major routes ([G, 128]: lane l of row g is
    token (128 // topk) * g + l // topk, slot l % topk) by slot: per slot j,
    [128 // topk, G] arrays with token (128 // topk) * g + m at [m, g].

    A 0/1 selection matrix on the MXU moves the values across lanes; integers
    go through as two bf16-exact halves and f32 weights as exact bf16 terms,
    so every output is one exact product."""
    per_group = 128 // topk
    sel_row = lax.broadcasted_iota(jnp.int32, (128, 128), 0)
    sel_col = lax.broadcasted_iota(jnp.int32, (128, 128), 1)
    sel = (sel_col == topk * (sel_row % per_group) + sel_row // per_group).astype(
        jnp.bfloat16
    )

    def by_slot(v):  # v [G, 128] bf16 -> [128, G] f32, row j * per_group + m
        return lax.dot_general(
            sel, v, (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32
        )

    # Every output sums all 128 lanes (0 * NaN = NaN): a non-finite weight
    # would reach the other tokens of its group. Zero it, so only its own
    # token loses that route, as a dropped route.
    w = jnp.where(jnp.isfinite(w.astype(jnp.float32)), w, jnp.zeros_like(w))
    biased = rows + 1  # -1 (no local route) -> 0; buffer rows < 2**14
    hi = by_slot((biased >> 7).astype(jnp.bfloat16))
    lo = by_slot((biased & 127).astype(jnp.bfloat16))
    row = (hi * 128 + lo).astype(jnp.int32) - 1
    wsum = None
    for part in _bf16_parts(w):
        t = by_slot(part)
        wsum = t if wsum is None else wsum + t
    return (
        [row[j * per_group : (j + 1) * per_group] for j in range(topk)],
        [wsum[j * per_group : (j + 1) * per_group] for j in range(topk)],
    )


def _kernel(
    tiles_ref,  # SMEM [nb * maxt]
    count_ref,  # SMEM [nb]
    valid_rows_ref,  # SMEM [1]: rows of x the GMM wrote
    row_ref,  # VMEM [k, TB]: the block's routes, slot-major
    w_ref,  # VMEM [k, TB]
    x_hbm,  # ANY [Mx, H]
    *rest,
    maxt: int,
    topk: int,
    buffers: int = 2,
    shared: bool = False,
    routed_scale: float = 1.0,
    early: bool = False,
    convert_w: bool = False,
    x_cols: tuple[int, int] | None = None,
    w_cols: tuple[int, int] | None = None,
    fused_max_chunks: int = _FUSED_MAX_CHUNKS,
):
    # x_cols / w_cols: (first, count) of the block's columns in x / in the
    # shared weight, for a call that writes one column block of the output.
    sbuf = None
    ws_stage = None
    if shared and convert_w:
        # VMEM [Ks, H] in the weight's own (fp8) dtype, converted once.
        *rest, ws_stage = rest
    if shared and early:
        (
            act_ref,
            ws_hbm,
            wscale_ref,
            out_ref,
            buf,
            acc,
            sems,
            ws_vmem,
            ws_sem,
            sbuf,
        ) = rest
    elif shared:
        # act_ref VMEM [TB, Ks]; ws_hbm ANY [Ks, H] bf16; wscale_ref VMEM [1, H]
        act_ref, ws_hbm, wscale_ref, out_ref, buf, acc, sems, ws_vmem, ws_sem = rest
    else:
        out_ref, buf, acc, sems = rest
    b = pl.program_id(0)
    nb = pl.num_programs(0)

    def x_rows(start, size):
        if x_cols is None:
            return x_hbm.at[pl.ds(start, size)]
        return x_hbm.at[pl.ds(start, size), pl.ds(*x_cols)]

    if shared and w_cols is not None:
        ws_hbm = ws_hbm.at[:, pl.ds(*w_cols)]

    if shared:
        # The shared expert's down weight stays in VMEM for the whole grid
        # (sequential, one core): one DMA at the first block.
        # Started here, waited for just before the first epilogue, so it
        # overlaps the first block's tile loads and combine products.
        @pl.when(b == 0)
        def _():
            ws_dst = ws_vmem if ws_stage is None else ws_stage
            pltpu.make_async_copy(ws_hbm, ws_dst, ws_sem.at[0]).start()

    def wait_shared_weight():
        @pl.when(b == 0)
        def _():
            if ws_stage is None:
                pltpu.make_async_copy(ws_hbm, ws_vmem, ws_sem.at[0]).wait()
                return
            pltpu.make_async_copy(ws_hbm, ws_stage, ws_sem.at[0]).wait()
            # Exact: bf16 holds every fp8 value, as the unfused graph's cast.
            step = 32
            for k0 in range(0, ws_vmem.shape[0], step):
                ws_vmem[k0 : k0 + step, :] = ws_stage[k0 : k0 + step, :].astype(
                    jnp.bfloat16
                )

    def tile_copy(block, i, parity):
        t = tiles_ref[block * maxt + i]
        return pltpu.make_async_copy(
            x_rows(pl.multiple_of(t * TILE_ROWS, TILE_ROWS), TILE_ROWS),
            buf.at[parity, pl.ds(pl.multiple_of(i * TILE_ROWS, TILE_ROWS), TILE_ROWS)],
            sems.at[parity],
        )

    def issue(block):
        parity = block % buffers
        count = count_ref[block]

        # Four starts per iteration: the scalar address chains overlap.
        def body4(g, c):
            for u in range(4):
                tile_copy(block, g * 4 + u, parity).start()
            return c

        def body(i, c):
            tile_copy(block, i, parity).start()
            return c

        lax.fori_loop(0, count // 4, body4, 0)
        lax.fori_loop(count // 4 * 4, count, body, 0)

    # Block b + buffers - 1's tiles load while block b computes.
    @pl.when(b == 0)
    def _():
        for ahead in range(buffers - 1):

            @pl.when(ahead < nb)
            def _(ahead=ahead):
                issue(ahead)

    @pl.when(b + buffers - 1 < nb)
    def _():
        issue(b + buffers - 1)

    parity = b % buffers
    n = count_ref[b]

    def wait_tiles(k):
        # A DMA semaphore counts bytes: one wait for k same-sized tiles.
        def body(i, c):
            pltpu.make_async_copy(
                x_rows(0, k * TILE_ROWS),
                buf.at[parity, pl.ds(0, k * TILE_ROWS)],
                sems.at[parity],
            ).wait()
            return c

        return body

    if early:
        # The shared down projection does not need this block's tiles: run
        # it while their DMAs (issued during the previous block) land.
        wait_shared_weight()

        act0 = act_ref[...]
        for n0 in range(0, buf.shape[-1], SHARED_N_CHUNK):
            sl0 = slice(n0, n0 + SHARED_N_CHUNK)
            s0 = jnp.dot(act0, ws_vmem[:, sl0], preferred_element_type=jnp.float32)
            sbuf[:, sl0] = s0.astype(jnp.bfloat16) * wscale_ref[:, sl0]

    lax.fori_loop(0, n // _TILES_PER_CHUNK, wait_tiles(_TILES_PER_CHUNK), 0)
    lax.fori_loop(0, n % _TILES_PER_CHUNK, wait_tiles(1), 0)

    n_chunks = -(-n // _TILES_PER_CHUNK)
    hidden = buf.shape[-1]

    # Stale buffer rows may hold NaN, which a zero weight does not cancel:
    # zero the tiles past this block's own up to the chunk end, and the rows
    # of the one tile that straddles the end of the GMM's valid prefix.
    def zero_tile(i, c):
        start = pl.multiple_of(i * TILE_ROWS, TILE_ROWS)
        buf[parity, pl.ds(start, TILE_ROWS), :] = jnp.zeros(
            (TILE_ROWS, hidden), buf.dtype
        )
        return c

    valid_rows = valid_rows_ref[0]
    edge = valid_rows // TILE_ROWS
    edge_rows = valid_rows % TILE_ROWS

    # The block's tiles ascend, so the copies of the edge tile (one per expert
    # whose range ends in it) are a suffix of the buffer.
    def is_edge(i):
        return (i >= 0) & (tiles_ref[b * maxt + jnp.maximum(i, 0)] == edge)

    def mask_edge(i):
        start = pl.multiple_of(i * TILE_ROWS, TILE_ROWS)
        tile = buf[parity, pl.ds(start, TILE_ROWS), :]
        row = lax.broadcasted_iota(jnp.int32, (TILE_ROWS, 1), 0)
        buf[parity, pl.ds(start, TILE_ROWS), :] = jnp.where(
            row < edge_rows, tile, jnp.zeros_like(tile)
        )
        return i - 1

    @pl.when(edge_rows != 0)
    def _():
        lax.while_loop(is_edge, mask_edge, n - 1)

    if shared and not early:
        # Here rather than in the output pass, which then stays one region.
        wait_shared_weight()

    # One MXU product per chunk of buffer rows against the block's weight
    # matrix for that chunk (at most `topk` nonzeros per token row).
    p_dtype = jnp.bfloat16 if w_ref.dtype == jnp.bfloat16 else jnp.float32
    route_rows = row_ref[...]
    route_w = w_ref[...]  # finite (`_tc_combine` drops non-finite weights)
    buffer_row = lax.broadcasted_iota(jnp.int32, (_CHUNK_ROWS, 1), 0)

    def weights_of(c):
        # Built transposed, [chunk rows, tokens]: the routes are slot-major
        # with tokens on lanes, so each token's row and weight reach every
        # buffer row by a sublane broadcast; one transpose then gives the
        # [tokens, chunk rows] matrix. bf16 weights build it in bf16: row
        # offsets in [0, 256) are exact in bf16, the others round to values
        # outside it, and the weights are bf16 values.
        bf = p_dtype == jnp.bfloat16
        cmp_row = buffer_row.astype(jnp.bfloat16) if bf else buffer_row
        pt = jnp.zeros((_CHUNK_ROWS, route_rows.shape[1]), p_dtype)
        for j in range(topk):
            local = route_rows[j : j + 1, :] - c * _CHUNK_ROWS
            if bf:
                local = local.astype(jnp.bfloat16)
            pt = jnp.where(local == cmp_row, route_w[j : j + 1, :].astype(p_dtype), pt)
        return pt.T

    def rows_of(c, cols=slice(None), masked=False):
        start = pl.multiple_of(c * _CHUNK_ROWS, _CHUNK_ROWS)
        xs = buf[parity, pl.ds(start, _CHUNK_ROWS), cols]
        if masked:
            # Rows past the block's tiles are stale (maybe NaN, which a zero
            # weight does not cancel): read them as zero.
            row = lax.broadcasted_iota(jnp.int32, (_CHUNK_ROWS, 1), 0)
            live = row < n * TILE_ROWS - c * _CHUNK_ROWS
            xs = jnp.where(live, xs, jnp.zeros_like(xs))
        return xs.astype(p_dtype)

    def output_pass(routed):
        """Writes the block's output from `routed(cols)`, its f32 combine
        for a column slice."""
        if not shared:
            for n0 in range(0, hidden, SHARED_N_CHUNK):
                sl = slice(n0, n0 + SHARED_N_CHUNK)
                out_ref[:, sl] = routed(sl).astype(out_ref.dtype)
            return
        # Shared expert down projection fused into the output pass, rounded
        # as the unfused graph rounds: routed = bf16(acc) * routed_scale
        # (bf16), shared = bf16(act @ W) * w_scale (bf16),
        # out = bf16(routed + shared).
        if not early:
            act = act_ref[...]
        for n0 in range(0, hidden, SHARED_N_CHUNK):
            sl = slice(n0, n0 + SHARED_N_CHUNK)
            if early:
                s = sbuf[:, sl]
            else:
                s = jnp.dot(act, ws_vmem[:, sl], preferred_element_type=jnp.float32)
                s = s.astype(jnp.bfloat16) * wscale_ref[:, sl]
            r = routed(sl).astype(jnp.bfloat16)
            if routed_scale != 1.0:
                r = r * jnp.asarray(routed_scale, jnp.bfloat16)
            out_ref[:, sl] = (r.astype(jnp.float32) + s.astype(jnp.float32)).astype(
                out_ref.dtype
            )

    # Blocks of up to fused_max_chunks chunks (the common case) run as one
    # straight-line region per output column slice, so the scheduler overlaps
    # the weight matrices' construction and the epilogue with the MXU products.
    for nc in range(1, fused_max_chunks + 1):

        @pl.when(n_chunks == nc)
        def _(*, nc=nc):
            ps = [weights_of(c) for c in range(nc)]

            def routed(cols):
                xs = [rows_of(c, cols, masked=c == nc - 1) for c in range(nc)]
                r = jnp.dot(ps[0], xs[0], preferred_element_type=jnp.float32)
                for c in range(1, nc):
                    r += jnp.dot(ps[c], xs[c], preferred_element_type=jnp.float32)
                return r

            output_pass(routed)

    @pl.when((n_chunks == 0) | (n_chunks > fused_max_chunks))
    def _():
        lax.fori_loop(n, n_chunks * _TILES_PER_CHUNK, zero_tile, 0)

        def chunk(c, carry):
            p = weights_of(c)
            xs = rows_of(c)

            @pl.when(c == 0)
            def _():
                acc[...] = jnp.dot(p, xs, preferred_element_type=jnp.float32)

            @pl.when(c > 0)
            def _():
                acc[...] += jnp.dot(p, xs, preferred_element_type=jnp.float32)

            return carry

        lax.fori_loop(0, n_chunks, chunk, 0)

        @pl.when(n_chunks == 0)
        def _():
            acc[...] = jnp.zeros_like(acc)

        output_pass(lambda cols: acc[:, cols])


@functools.partial(
    jax.jit, static_argnames=("topk", "fallback", "col_block", "interpret")
)
def tc_combine(
    x: jax.Array,
    pos: jax.Array,
    weights: jax.Array,
    valid: jax.Array,
    group_sizes: jax.Array,
    *,
    topk: int,
    fallback: bool = True,
    col_block: tuple[int, int] = (0, 1),
    interpret=False,
) -> jax.Array:
    """out[t] = sum_j where(valid, weights * x[pos], 0) over j < topk, f32
    accumulation, bf16 out. `x` rows [0, sum(group_sizes)) are the GMM output
    grouped by local expert (sizes `group_sizes`), tokens ascending within a
    group; `pos`, `weights`, `valid` are flat [T * topk] in token-major order.
    The tokens may be any whole-block run of a step's tokens (a row piece:
    `pos` still indexes the step's `x`). A non-finite weight drops its route
    (the gather fallback would give its token NaN).

    ``fallback=False`` drops the gather fallback for rows out of token order
    (a caller whose routes come from a stable sort by expert never takes
    it): the plain kernel call lets XLA overlap an async collective with it,
    which it does not across the conditional. ``col_block`` as
    `tc_combine_shared`'s."""
    return _tc_combine(
        x, pos, weights, valid, group_sizes, None, topk, interpret, fallback, col_block
    )


@functools.partial(
    jax.jit,
    static_argnames=(
        "topk",
        "routed_scale",
        "early",
        "fallback",
        "col_block",
        "interpret",
    ),
)
def tc_combine_shared(
    x: jax.Array,
    pos: jax.Array,
    weights: jax.Array,
    valid: jax.Array,
    group_sizes: jax.Array,
    shared_act: jax.Array,
    shared_w: jax.Array,
    shared_scale: jax.Array,
    *,
    topk: int,
    routed_scale: float = 1.0,
    early: bool | None = None,
    fallback: bool = True,
    col_block: tuple[int, int] = (0, 1),
    interpret=False,
) -> jax.Array:
    """`tc_combine` with the shared expert's down projection in its output
    pass: bf16(bf16(combine) * routed_scale + bf16(shared_act @ shared_w) *
    shared_scale), the roundings of the unfused graph (combine, routed scale,
    shared down_proj with its per-channel power-of-two scale, bf16 add).

    `shared_act` [T, Ks] bf16, `shared_w` [Ks, H] (fp8 is converted to bf16
    in VMEM, once), and `shared_scale` [H]. The shared [T, H] partial never
    round-trips HBM.

    ``col_block`` (j, n): only the output columns [j H / n, (j + 1) H / n),
    as [T, H / n]; `x` holds all H columns or just these. Each element is
    computed as in the whole call (same bits), so n calls give the output in
    column blocks, each ready for its consumer while the next is combined."""
    shared = (
        shared_act.astype(jnp.bfloat16),
        shared_w if shared_w.dtype in _FP8_WEIGHTS else shared_w.astype(jnp.bfloat16),
        shared_scale.astype(jnp.bfloat16).reshape(1, -1),
        float(routed_scale),
        _SHARED_EARLY if early is None else bool(early),
    )
    args = (x, pos, weights, valid, group_sizes, shared, topk, interpret)
    return _tc_combine(*args, fallback, col_block)


def _shared_epilogue(routed, shared):
    act, w, scale, routed_scale = shared[:4]
    w = w.astype(jnp.bfloat16)
    s = jnp.dot(act, w, preferred_element_type=jnp.float32).astype(jnp.bfloat16)
    s = s * scale
    r = routed.astype(jnp.bfloat16)
    if routed_scale != 1.0:
        r = r * jnp.asarray(routed_scale, jnp.bfloat16)
    return (r.astype(jnp.float32) + s.astype(jnp.float32)).astype(jnp.bfloat16)


def _tc_combine(
    x,
    pos,
    weights,
    valid,
    group_sizes,
    shared,
    topk,
    interpret,
    fallback=True,
    col_block=(0, 1),
):
    num_tokens = pos.shape[0] // topk
    j, n = col_block
    full = x.shape[1] if shared is None else shared[1].shape[1]
    if not 0 <= j < n or (n > 1 and full % (n * SHARED_N_CHUNK)):
        raise ValueError(f"column block {col_block} of {full} columns")
    if n > 1 and fallback:
        raise ValueError("a column block takes no gather fallback")
    hidden = full // n
    if x.shape[1] not in (full, hidden):
        raise ValueError(f"x has {x.shape[1]} columns for block {col_block}")
    x_cols = (j * hidden, hidden) if x.shape[1] != hidden else None
    num_experts = group_sizes.shape[0]
    token_block, buffers = (
        (TOKEN_BLOCK, 2)
        if shared is not None
        else _routed_layout(num_tokens, hidden, topk, num_experts)
    )
    nb = num_tokens // token_block
    maxt = max_tiles(token_block, topk, num_experts)
    tiles, counts, rows = _plan(
        pos.astype(jnp.int32),
        valid,
        group_sizes,
        num_tokens,
        topk,
        token_block,
        slot_major=True,
    )
    if x.shape[0] % TILE_ROWS:
        x = jnp.pad(x, ((0, TILE_ROWS - x.shape[0] % TILE_ROWS), (0, 0)))
    valid_rows = jnp.sum(group_sizes, dtype=jnp.int32)[None]
    w = weights if weights.dtype == jnp.bfloat16 else weights.astype(jnp.float32)
    # A non-finite weight drops its route; zeroed before the permutation
    # matmul, where 0 * NaN would reach every token of its 128-token group.
    w = jnp.where(jnp.isfinite(w), w, jnp.zeros_like(w))
    w = sum(_slot_major(part, topk, token_block) for part in _bf16_parts(w))
    if weights.dtype == jnp.bfloat16:
        w = w.astype(jnp.bfloat16)
    in_specs = [
        pl.BlockSpec((None, topk, token_block), lambda b, *_: (b, 0, 0)),
        pl.BlockSpec((None, topk, token_block), lambda b, *_: (b, 0, 0)),
        pl.BlockSpec(memory_space=pl.ANY),
    ]
    scratch = [
        pltpu.VMEM((buffers, maxt * TILE_ROWS, hidden), x.dtype),
        pltpu.VMEM((token_block, hidden), jnp.float32),
        pltpu.SemaphoreType.DMA((buffers,)),
    ]
    operands = [tiles, counts, valid_rows, rows, w, x]
    vmem_limit = _VMEM_LIMIT_BYTES
    kernel_kw = {"maxt": maxt, "topk": topk, "x_cols": x_cols, "buffers": buffers}
    if token_block != TOKEN_BLOCK:
        kernel_kw["fused_max_chunks"] = _WIDE_FUSED_MAX_CHUNKS
    if shared is not None:
        act, ws, wscale, routed_scale, early = shared
        shared_k = act.shape[1]
        in_specs += [
            pl.BlockSpec((token_block, shared_k), lambda b, *_: (b, 0)),
            pl.BlockSpec(memory_space=pl.ANY),
            pl.BlockSpec((1, hidden), lambda b, *_: (0, j)),
        ]
        scratch += [
            pltpu.VMEM((shared_k, hidden), jnp.bfloat16),
            pltpu.SemaphoreType.DMA((1,)),
        ]
        if early:
            scratch.append(pltpu.VMEM((token_block, hidden), jnp.bfloat16))
        operands += [act, ws, wscale]
        vmem_limit = _SHARED_VMEM_LIMIT_BYTES
        if ws.dtype != jnp.bfloat16:
            scratch.append(pltpu.VMEM((shared_k, hidden), ws.dtype))
        kernel_kw.update(
            shared=True,
            routed_scale=routed_scale,
            early=early,
            convert_w=ws.dtype != jnp.bfloat16,
            w_cols=(j * hidden, hidden) if n > 1 else None,
        )
    grid_spec = pltpu.PrefetchScalarGridSpec(
        num_scalar_prefetch=3,
        grid=(nb,),
        in_specs=in_specs,
        out_specs=pl.BlockSpec((token_block, hidden), lambda b, *_: (b, 0)),
        scratch_shapes=scratch,
    )
    combine = tight_vmem.pallas_call(
        functools.partial(_kernel, **kernel_kw),
        grid_spec=grid_spec,
        out_shape=jax.ShapeDtypeStruct((num_tokens, hidden), jnp.bfloat16),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary",),
            vmem_limit_bytes=vmem_limit,
            # Every tile index is `_plan`'s (an expert range of x's padded
            # rows) and every buffer index stays below its block's count.
            disable_bounds_checks=True,
        ),
        interpret=interpret,
        name="tc_moe_combine" if shared is None else "tc_moe_combine_shared",
    )

    if not fallback:
        return combine(*operands)

    def gather():
        out = _gather_combine(x, pos, weights, valid, topk)
        return out if shared is None else _shared_epilogue(out, shared)

    # A block needs more tiles than the buffer holds only if some expert's
    # rows are not in token order; then take the plain gather.
    return lax.cond(
        jnp.any(counts > maxt),
        gather,
        lambda: combine(*operands),
    )


def _gather_combine(x, pos, weights, valid, topk):
    rows = x[pos].astype(jnp.float32) * weights.astype(jnp.float32)[:, None]
    rows = jnp.where(valid[:, None], rows, 0.0)
    return rows.reshape(-1, topk, x.shape[1]).sum(axis=1).astype(jnp.bfloat16)
