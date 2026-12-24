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
"""Fused Pallas TPU kernel for one Mamba-2 decode step over a batch of requests.

One call runs, for every request row of a pure-decode step, the causal conv1d
over the carried window and the new token, the selective state update
``h = h * exp(dt * A) + B (dt * x)`` and the readout ``y = C h + D x``. Each
request's conv window and float32 SSM state are read from their cache slots
into VMEM once, updated there and written back to the same slots in place
(the caches are aliased), so the state crosses HBM once each way. Rows are
processed in blocks of ``_BLOCK_ROWS`` through a ring of ``_RING`` VMEM
buffers, so the state's VMEM and the code size do not grow with the number of
rows; callers check ``mamba2_decode_vmem_bytes`` against the core's VMEM.

When both caches fit in VMEM (``state_resident``), a second kernel takes them
whole as VMEM operands and updates each row's slot in place with vector loads
and stores, with no copies through a ring.

The SSM state is stored transposed, ``(N, H * P)`` per slot: ``dt * x`` and the
decay vary along lanes and are broadcast down the sublanes, ``B`` and ``C``
vary along sublanes and are broadcast over the lanes once per block on the MXU,
and the readout sums over sublanes, so the update needs no transposes.
"""

from __future__ import annotations

import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

# Rows per block: one f32 sublane tile.
_BLOCK_ROWS = 8
# Blocks of state in VMEM, all read ahead at entry; a buffer is refilled once
# its write-back has landed, which up to _RING * _BLOCK_ROWS rows never need.
_RING = 4
# Lanes per state update: one vreg wide.
_LANES = 128


def _per_head_lanes(v, head_dim):
    """(r, H) -> (r, H * P): head h over its P lanes."""
    n_heads = v.shape[1]
    hp = n_heads * head_dim
    lane_head = jax.lax.broadcasted_iota(jnp.int32, (1, hp), 1) // head_dim
    out = jnp.zeros((v.shape[0], hp), jnp.float32)
    for h in range(n_heads):
        out = jnp.where(lane_head == h, v[:, h : h + 1], out)
    return out


def _group_columns(xc, hp, n_groups, d_state):
    """Each row's B, then C, of every group: (2 * G * rows, N), row-major."""
    bc_off = [hp + i * d_state for i in range(2 * n_groups)]
    return jnp.concatenate([xc[:, off : off + d_state] for off in bc_off], axis=0)


def _column_broadcast(cols):
    """(k, N) of bf16 values -> (N, k * _LANES): column j, row n is cols[j, n].

    One one-hot product on the MXU instead of a transpose and a cross-lane
    broadcast per row; exact, as every product is a bf16 value times 0 or 1.
    """
    k = cols.shape[0]
    pick = (
        jax.lax.broadcasted_iota(jnp.int32, (k, k * _LANES), 0)
        == jax.lax.broadcasted_iota(jnp.int32, (k, k * _LANES), 1) // _LANES
    ).astype(jnp.bfloat16)
    return jax.lax.dot_general(
        cols.astype(jnp.bfloat16),
        pick,
        (((0,), (0,)), ((), ())),
        preferred_element_type=jnp.float32,
    )


def _block_update_inputs(xc, dt, a_h, live, bc_ref, *, head_dim, n_groups, d_state):
    """Per-block inputs of the state update, from the conv output ``xc`` and
    ``dt`` (rows, H): ``dt * x`` and the decay over the state lanes, and each
    row's B and C broadcast over a vreg's lanes into ``bc_ref``.

    The broadcast mixes the block's rows, so the rows past ``n`` (stale inputs)
    and every non-finite B or C value go in as zeros; a live row with one gets
    a NaN decay, which turns its own state NaN rather than leaking. (The decay
    takes the per-row reduction, off the broadcast's path.)
    """
    hp = dt.shape[1] * head_dim
    big = jnp.finfo(jnp.float32).max
    cols = _group_columns(xc, hp, n_groups, d_state)
    live_cols = jnp.concatenate([live] * (2 * n_groups), axis=0)
    bc_ref[...] = _column_broadcast(
        jnp.where(live_cols & (jnp.abs(cols) <= big), cols, 0.0)
    )
    bc_rows = xc[:, hp : hp + 2 * n_groups * d_state]
    finite = jnp.all(jnp.abs(bc_rows) <= big, axis=1, keepdims=True)
    xdt = xc[:, :hp] * _per_head_lanes(dt, head_dim)
    decay = _per_head_lanes(jnp.where(finite, jnp.exp(dt * a_h), jnp.nan), head_dim)
    return xdt, decay


def _update_row(r, load, store, xdt, decay, bc_ref, *, n_groups, rows):
    """Row r's state update and readout ``C h`` (1, H * P); ``load(lanes)`` and
    ``store(lanes, value)`` move an (N, _LANES) slice of its state."""
    hp = xdt.shape[1]
    gp = hp // n_groups
    parts = []
    for t in range(hp // _LANES):
        lanes = slice(t * _LANES, (t + 1) * _LANES)
        g = t * _LANES // gp
        b_col = bc_ref[:, pl.ds((g * rows + r) * _LANES, _LANES)]
        c_col = bc_ref[:, pl.ds(((n_groups + g) * rows + r) * _LANES, _LANES)]
        h_new = load(lanes) * decay[r : r + 1, lanes] + b_col * xdt[r : r + 1, lanes]
        store(lanes, h_new)
        parts.append(jnp.sum(h_new * c_col, axis=0, keepdims=True))
    return jnp.concatenate(parts, axis=1)


def _mamba2_decode_kernel(
    meta_ref,  # SMEM i32[1 + 2R]: live rows n; per row a read flag; per row a slot
    proj_ref,  # VMEM [R, F]: in_proj rows (z | xBC | dt)
    conv_w_ref,  # VMEM [K, conv_dim]
    conv_b_ref,  # VMEM [1, conv_dim]
    head_ref,  # VMEM f32[3, H]: A, D, dt_bias
    conv_in_ref,  # HBM f32[K - 1, S, conv_dim], aliased to conv_out_ref
    ssm_in_ref,  # HBM f32[S, N, H * P], aliased to ssm_out_ref
    y_ref,  # VMEM f32[R, H * P]
    conv_out_ref,
    ssm_out_ref,
    proj_buf,  # VMEM f32[R, F]
    conv_zero,  # VMEM f32[K - 1, 1, conv_dim]
    ssm_zero,  # VMEM f32[N, H * P]
    conv_ring,  # VMEM f32[_RING, K - 1, _BLOCK_ROWS, conv_dim]
    ssm_ring,  # VMEM f32[_RING, _BLOCK_ROWS, N, H * P]
    bc_ref,  # VMEM f32[N, 2 * G * _BLOCK_ROWS * _LANES]: B, C over lanes
    read_sem,  # DMA [2, _RING]: (window, state) copies of a block's rows share one
    write_sem,  # DMA [2, _RING]
    *,
    x_off: int,
    dt_off: int,
    n_heads: int,
    n_groups: int,
    silu: bool,
):
    num_rows = proj_ref.shape[0]
    d_state, hp = ssm_zero.shape
    head_dim = hp // n_heads
    hist, _, conv_dim = conv_zero.shape
    n = meta_ref[0]
    num_blocks = pl.cdiv(n, _BLOCK_ROWS)

    def reads(k):
        return meta_ref[1 + k] != 0

    def slot(k):
        # A row that reads its state has a valid slot, so it also writes it.
        return meta_ref[1 + num_rows + k]

    def copies(b, r, *, write):
        """The (conv, ssm) DMAs of row r of block b, from the caches or to them."""
        k = b * _BLOCK_ROWS + r
        ring = b % _RING
        conv_row = conv_ring.at[ring, :, pl.ds(r, 1)]
        if write:
            sem = write_sem
            pairs = (
                (conv_row, conv_out_ref.at[:, pl.ds(slot(k), 1)]),
                (ssm_ring.at[ring, r], ssm_out_ref.at[slot(k)]),
            )
        else:
            sem = read_sem
            pairs = (
                (conv_in_ref.at[:, pl.ds(slot(k), 1)], conv_row),
                (ssm_in_ref.at[slot(k)], ssm_ring.at[ring, r]),
            )
        return [
            pltpu.make_async_copy(src, dst, sem.at[i, ring])
            for i, (src, dst) in enumerate(pairs)
        ]

    def start_reads(b):
        for r in range(_BLOCK_ROWS):
            k = b * _BLOCK_ROWS + r

            @pl.when((k < n) & reads(k))
            def _():
                for cp in copies(b, r, write=False):
                    cp.start()

            # A row with no carried state starts from zeros, copied into its
            # ring buffer so every live row's block is filled the same way.
            @pl.when((k < n) & jnp.logical_not(reads(k)))
            def _():
                for cp in zero_copies(b, r):
                    cp.start()

    def zero_copies(b, r):
        ring = b % _RING
        return [
            pltpu.make_async_copy(
                conv_zero,
                conv_ring.at[ring, :, pl.ds(r, 1)],
                read_sem.at[0, ring],
            ),
            pltpu.make_async_copy(ssm_zero, ssm_ring.at[ring, r], read_sem.at[1, ring]),
        ]

    def wait_reads(b):
        for r in range(_BLOCK_ROWS):
            k = b * _BLOCK_ROWS + r

            @pl.when((k < n) & reads(k))
            def _():
                for cp in copies(b, r, write=False):
                    cp.wait()

            @pl.when((k < n) & jnp.logical_not(reads(k)))
            def _():
                for cp in zero_copies(b, r):
                    cp.wait()

    def for_writes(b, action):
        for r in range(_BLOCK_ROWS):
            k = b * _BLOCK_ROWS + r

            @pl.when((k < n) & (slot(k) >= 0))
            def _():
                for cp in copies(b, r, write=True):
                    action(cp)

    conv_zero[...] = jnp.zeros(conv_zero.shape, jnp.float32)
    ssm_zero[...] = jnp.zeros(ssm_zero.shape, jnp.float32)
    for b in range(_RING):

        @pl.when(b < num_blocks)
        def _():
            start_reads(b)

    proj_buf[...] = proj_ref[...].astype(jnp.float32)
    w = conv_w_ref[...].astype(jnp.float32)
    bias = conv_b_ref[...].astype(jnp.float32)
    a_h, d_h, dt_bias = head_ref[0:1], head_ref[1:2], head_ref[2:3]
    d_lanes = _per_head_lanes(d_h, head_dim)

    def block(b, carry):
        ring = b % _RING
        row0 = pl.multiple_of(b * _BLOCK_ROWS, _BLOCK_ROWS)
        proj = proj_buf[pl.ds(row0, _BLOCK_ROWS), :]
        x_new = proj[:, x_off : x_off + conv_dim]
        dt = jax.nn.softplus(proj[:, dt_off : dt_off + n_heads] + dt_bias)
        wait_reads(b)

        # Causal conv1d: taps in order over [window ; new input], as the XLA
        # path, each tap one (rows, conv_dim) slab. Rows >= n compute on stale
        # buffers and are never written.
        acc = conv_ring[ring, 0] * w[0:1]
        for j in range(1, hist):
            acc = acc + conv_ring[ring, j] * w[j : j + 1]
        acc = acc + x_new * w[hist : hist + 1] + bias
        if silu:
            acc = jax.nn.silu(acc)
        xc = acc.astype(proj_ref.dtype).astype(jnp.float32)
        for j in range(hist - 1):
            conv_ring[ring, j] = conv_ring[ring, j + 1]
        conv_ring[ring, hist - 1] = x_new
        live = row0 + jax.lax.broadcasted_iota(jnp.int32, (_BLOCK_ROWS, 1), 0) < n
        xdt, decay = _block_update_inputs(
            xc,
            dt,
            a_h,
            live,
            bc_ref,
            head_dim=head_dim,
            n_groups=n_groups,
            d_state=d_state,
        )

        def store(r, lanes, value):
            ssm_ring[ring, r, :, lanes] = value

        y_rows = [
            _update_row(
                r,
                lambda lanes, r=r: ssm_ring[ring, r, :, lanes],
                functools.partial(store, r),
                xdt,
                decay,
                bc_ref,
                n_groups=n_groups,
                rows=_BLOCK_ROWS,
            )
            for r in range(_BLOCK_ROWS)
        ]
        y_ref[pl.ds(row0, _BLOCK_ROWS), :] = (
            jnp.concatenate(y_rows, axis=0) + d_lanes * xc[:, :hp]
        )
        for_writes(b, lambda cp: cp.start())

        # Block b - 1 + RING reuses block b - 1's ring buffer.
        @pl.when((b >= 1) & (b - 1 + _RING < num_blocks))
        def _():
            for_writes(b - 1, lambda cp: cp.wait())
            start_reads(b - 1 + _RING)

        return carry

    jax.lax.fori_loop(0, num_blocks, block, 0)

    for i in range(_RING):  # the write-backs no refill waited for

        @pl.when(num_blocks - _RING + i >= 0)
        def _():
            for_writes(num_blocks - _RING + i, lambda cp: cp.wait())

    row_id = jax.lax.broadcasted_iota(jnp.int32, (num_rows, 1), 0)
    y_ref[...] = jnp.where(row_id < n, y_ref[...], 0.0)


def _mamba2_decode_resident_kernel(
    meta_ref,  # SMEM i32[1 + 2R]: live rows n; per row a read flag; per row a slot
    proj_ref,  # VMEM [R, F]: in_proj rows (z | xBC | dt)
    conv_w_ref,  # VMEM [K, conv_dim]
    conv_b_ref,  # VMEM [1, conv_dim]
    head_ref,  # VMEM f32[3, H]: A, D, dt_bias
    conv_in_ref,  # VMEM f32[K - 1, S, conv_dim], aliased to conv_out_ref
    ssm_in_ref,  # VMEM f32[S, N, H * P], aliased to ssm_out_ref
    y_ref,  # VMEM f32[R, H * P]
    conv_out_ref,
    ssm_out_ref,
    written_ref,  # SMEM i32[S]: whether a live row wrote the slot
    unwritten_ref,  # SMEM i32[S]: the slots no live row wrote
    bc_ref,  # VMEM f32[N, R / 8 * 2 * G * _BLOCK_ROWS * _LANES]: B, C over lanes
    xdt_ref,  # VMEM f32[R, H * P]: dt * x
    decay_ref,  # VMEM f32[R, H * P]
    x_ref,  # VMEM f32[R, H * P]: the conv output's x, for the D skip
    *,
    x_off: int,
    dt_off: int,
    n_heads: int,
    n_groups: int,
    silu: bool,
):
    """``_mamba2_decode_kernel`` with both caches whole in VMEM.

    Each row's conv window and state are read from its slot and written back
    to it with vector loads and stores. The conv and the update inputs of
    every block come first, in straight-line code, so their latency chains
    (the window gathers, the MXU broadcast) overlap one another rather than
    each holding up its block's state rows. Blocks past ``n`` are skipped in
    the state loop; rows past ``n`` in a live block compute on their slot's
    state and store nothing.
    """
    num_rows = proj_ref.shape[0]
    num_slots, d_state, hp = ssm_in_ref.shape
    head_dim = hp // n_heads
    hist, _, conv_dim = conv_in_ref.shape
    n = meta_ref[0]
    bc_width = 2 * n_groups * _BLOCK_ROWS * _LANES

    def slot(k):
        return meta_ref[1 + num_rows + k]

    def writes(k):
        return (k < n) & (slot(k) >= 0)

    def carried(k):
        return (k < n) & (meta_ref[1 + k] != 0)

    w = conv_w_ref[...].astype(jnp.float32)
    bias = conv_b_ref[...].astype(jnp.float32)
    a_h, d_h, dt_bias = head_ref[0:1], head_ref[1:2], head_ref[2:3]
    d_lanes = _per_head_lanes(d_h, head_dim)

    for b in range(num_rows // _BLOCK_ROWS):
        rows = slice(b * _BLOCK_ROWS, (b + 1) * _BLOCK_ROWS)
        ks = range(rows.start, rows.stop)
        # A row with no slot reads slot 0; a row that writes no state masks
        # its stores. No row needs a value this call stores, so loads come
        # from the input refs and need not wait for the stores.
        slots = [jnp.maximum(slot(k), 0) for k in ks]
        proj = proj_ref[rows, :].astype(jnp.float32)
        x_new = proj[:, x_off : x_off + conv_dim]
        dt = jax.nn.softplus(proj[:, dt_off : dt_off + n_heads] + dt_bias)

        # Causal conv1d as in _mamba2_decode_kernel; a row with no carried
        # state starts from a zero window.
        window = [
            jnp.concatenate(
                [
                    jnp.where(carried(k), conv_in_ref[j, pl.ds(s, 1), :], 0.0)
                    for k, s in zip(ks, slots)
                ],
                axis=0,
            )
            for j in range(hist)
        ]
        acc = window[0] * w[0:1]
        for j in range(1, hist):
            acc = acc + window[j] * w[j : j + 1]
        acc = acc + x_new * w[hist : hist + 1] + bias
        if silu:
            acc = jax.nn.silu(acc)
        xc = acc.astype(proj_ref.dtype).astype(jnp.float32)
        new_window = [*window[1:], x_new]
        for r, (k, s) in enumerate(zip(ks, slots)):
            for j in range(hist):
                pltpu.store(
                    conv_out_ref.at[pl.ds(j, 1), pl.ds(s, 1)],
                    new_window[j][None, r : r + 1],
                    mask=jnp.full((1, 1, conv_dim), writes(k)),
                )
        live = rows.start + jax.lax.broadcasted_iota(jnp.int32, (_BLOCK_ROWS, 1), 0) < n
        xdt_ref[rows], decay_ref[rows] = _block_update_inputs(
            xc,
            dt,
            a_h,
            live,
            bc_ref.at[:, b * bc_width : (b + 1) * bc_width],
            head_dim=head_dim,
            n_groups=n_groups,
            d_state=d_state,
        )
        x_ref[rows] = xc[:, :hp]

    def block(b, carry):
        row0 = pl.multiple_of(b * _BLOCK_ROWS, _BLOCK_ROWS)
        ks = [row0 + r for r in range(_BLOCK_ROWS)]
        slots = [jnp.maximum(slot(k), 0) for k in ks]
        rows = pl.ds(row0, _BLOCK_ROWS)
        xdt = xdt_ref[rows]
        decay = decay_ref[rows]
        bc_block = bc_ref.at[:, pl.ds(pl.multiple_of(b * bc_width, bc_width), bc_width)]

        def load(r, lanes):
            return jnp.where(carried(ks[r]), ssm_in_ref[slots[r], :, lanes], 0.0)

        def store(r, lanes, value):
            pltpu.store(
                ssm_out_ref.at[pl.ds(slots[r], 1), :, lanes],
                value[None],
                mask=jnp.full((1, *value.shape), writes(ks[r])),
            )

        y_rows = [
            _update_row(
                r,
                functools.partial(load, r),
                functools.partial(store, r),
                xdt,
                decay,
                bc_block,
                n_groups=n_groups,
                rows=_BLOCK_ROWS,
            )
            for r in range(_BLOCK_ROWS)
        ]
        live = row0 + jax.lax.broadcasted_iota(jnp.int32, (_BLOCK_ROWS, 1), 0) < n
        y_ref[rows, :] = jnp.where(
            live, jnp.concatenate(y_rows, axis=0) + d_lanes * x_ref[rows], 0.0
        )
        return carry

    # Blocks past the live rows are skipped; their y rows stay zero.
    y_ref[...] = jnp.zeros(y_ref.shape, y_ref.dtype)
    jax.lax.fori_loop(0, pl.cdiv(n, _BLOCK_ROWS), block, 0)

    # XLA may stage a cache through the call's VMEM instead of keeping it in
    # VMEM across the call; the output then starts undefined. So every slot no
    # live row wrote is copied over (onto itself when the caches alias): the
    # slots are listed in SMEM and copied in a loop that runs once per listed
    # slot (none or one in a full decode batch).
    for slot_id in range(num_slots):
        written_ref[slot_id] = 0
    for k in range(num_rows):

        @pl.when(writes(k))
        def _():
            written_ref[slot(k)] = 1

    count = jnp.int32(0)
    for slot_id in range(num_slots):
        unwritten_ref[count] = slot_id
        count = count + (1 - written_ref[slot_id])

    def copy_unwritten(i, carry):
        slot_id = unwritten_ref[i]
        ssm_out_ref[slot_id] = ssm_in_ref[slot_id]
        conv_out_ref[:, pl.ds(slot_id, 1)] = conv_in_ref[:, pl.ds(slot_id, 1)]
        return carry

    jax.lax.fori_loop(0, count, copy_unwritten, 0)


def mamba2_decode_vmem_bytes(
    num_rows: int,
    row_width: int,
    proj_dtype: jax.typing.DTypeLike,
    conv_state_shape: tuple[int, ...],
    ssm_state_shape: tuple[int, ...],
    *,
    n_groups: int,
    state_resident: bool = False,
) -> int:
    """VMEM held by one ``mamba2_decode_step`` call: its VMEM operands and scratch.

    ``conv_state_shape`` is the kernel operand's tap-major ``(K - 1, S, conv_dim)``
    and ``ssm_state_shape`` the transposed ``(S, N, H * P)``.
    """
    hist, num_slots, conv_dim = conv_state_shape
    _, d_state, hp = ssm_state_shape
    rows = pl.cdiv(num_rows, _BLOCK_ROWS) * _BLOCK_ROWS
    conv_row = hist * conv_dim * 4
    ssm_row = d_state * hp * 4
    # A block's B and C over a vreg's lanes.
    bc = 2 * n_groups * _BLOCK_ROWS * _LANES * d_state * 4
    if state_resident:
        # XLA keeps this much VMEM free around the call, which moves what it
        # keeps in VMEM around the layer: the bound is held close (with 32 rows
        # and both caches staged the call compiles from 25 MiB).
        return (
            rows * row_width * jnp.dtype(proj_dtype).itemsize  # proj
            + 4 * rows * hp * 4  # y; dt * x, decay and x of every row
            # The caches, twice: a cache XLA leaves in HBM is staged into the
            # call's VMEM with separate input and output buffers.
            + 2 * num_slots * (ssm_row + conv_row)
            + rows // _BLOCK_ROWS * bc  # every block's B and C
            + _BLOCK_ROWS * ssm_row  # spills of a block's rows
            + 4 * conv_dim * 4  # weight and bias, upper bound
        )
    return (
        rows * row_width * (jnp.dtype(proj_dtype).itemsize + 4)  # proj, proj_buf
        + rows * hp * 4  # y
        + (_RING * _BLOCK_ROWS + 1) * ssm_row  # state ring, zero state
        # Window ring; the (K - 1, 1, conv_dim) zero window pads to 8 sublanes.
        + (_RING * _BLOCK_ROWS + 8) * conv_row
        + 2 * bc  # the scratch and the product's result
        + 4 * conv_dim * 4  # weight and bias, upper bound
    )


# Mosaic's own scratch beside the kernel's buffers.
_VMEM_HEADROOM_BYTES = 4 * 1024 * 1024


def mamba2_decode_fits_vmem(vmem_bytes: int, vmem_capacity_bytes: int) -> bool:
    """Whether a call needing ``vmem_bytes`` fits a core with this VMEM."""
    return vmem_bytes + _VMEM_HEADROOM_BYTES <= vmem_capacity_bytes


# The resident kernel unrolls its per-row and per-slot scalar bookkeeping
# (a few bundles each); larger shapes than these were never measured.
_RESIDENT_MAX_ROWS = 64
_RESIDENT_MAX_SLOTS = 128


def mamba2_decode_state_fits_resident(
    num_rows: int, num_slots: int, vmem_bytes_resident: int, vmem_capacity_bytes: int
) -> bool:
    """Whether a call may take both caches whole in VMEM (``state_resident``).

    ``vmem_bytes_resident`` is ``mamba2_decode_vmem_bytes(..., state_resident=True)``.
    The kernel only pays off while XLA keeps the caches in VMEM across the call
    (it stages them through the call's VMEM otherwise), so the call is held to
    half the core's VMEM and the rest is left to the XLA buffers around it.
    """
    if num_rows > _RESIDENT_MAX_ROWS or num_slots > _RESIDENT_MAX_SLOTS:
        return False
    return mamba2_decode_fits_vmem(vmem_bytes_resident, vmem_capacity_bytes // 2)


def mamba2_decode_step(
    proj: jax.Array,
    conv_state: jax.Array,
    ssm_state: jax.Array,
    conv_weight: jax.Array,
    conv_bias: jax.Array,
    head_params: jax.Array,
    row_meta: jax.Array,
    *,
    x_offset: int,
    dt_offset: int,
    n_groups: int,
    silu: bool = True,
    state_resident: bool = False,
    interpret: bool = False,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Runs one Mamba-2 decode step for the ``R`` request rows of ``proj``.

    Args:
      proj: ``(R, F)`` bfloat16 in_proj rows, one per request, ``R % 8 == 0``;
        the conv input is ``proj[:, x_offset : x_offset + conv_dim]`` and the
        raw dt is ``proj[:, dt_offset : dt_offset + H]``.
      conv_state: ``(K - 1, S, conv_dim)`` float32 conv window cache, tap-major
        (``jnp.swapaxes`` of the slot-major cache, which TPU stores this way).
      ssm_state: ``(S, N, H * P)`` float32 SSM state cache, transposed: slot
        ``s`` holds ``h[s, h, p, n]`` at ``[s, n, h * P + p]``.
      conv_weight: ``(K, conv_dim)`` tap-major depthwise conv weight.
      conv_bias: ``(1, conv_dim)``.
      head_params: ``(3, H)`` float32 rows ``A``, ``D``, ``dt_bias``.
      row_meta: ``(1 + 2R,)`` int32: the number of live rows ``n``; per row, 1
        if it carries state from its slot; per row, its slot, or -1 when it
        has none (its state is then neither read nor written).
      x_offset, dt_offset: static column offsets into ``proj``.
      n_groups: number of B/C groups (``H % n_groups == 0``, and each group's
        ``H * P / n_groups`` lanes a multiple of 128).
      silu: apply SiLU after the conv.
      state_resident: run the kernel that takes both caches whole in VMEM and
        updates rows in place (``mamba2_decode_state_fits_resident``). Same
        results.
      interpret: run in Pallas interpret mode (CPU tests).

    Returns:
      ``(y, conv_state, ssm_state)``: ``y`` ``(R, H * P)`` float32, zero on
      rows ``>= n``; the caches with every live row's slot updated in place.
    """
    num_rows, row_width = proj.shape
    if num_rows % _BLOCK_ROWS:
        raise ValueError(f"Expected a multiple of {_BLOCK_ROWS} rows, got {num_rows}.")
    hist, _, conv_dim = conv_state.shape
    _, d_state, hp = ssm_state.shape
    n_heads = head_params.shape[1]
    if proj.dtype != jnp.bfloat16:
        # B and C reach the MXU broadcast as bf16, exact only for bf16 rows.
        raise ValueError(f"Expected bfloat16 in_proj rows, got {proj.dtype}.")
    if hp % n_heads or (hp // n_groups) % _LANES or d_state % 8:
        raise ValueError(
            f"Unsupported state shape {ssm_state.shape} for {n_heads} heads "
            f"in {n_groups} groups."
        )
    if state_resident:
        return _mamba2_decode_resident_step(
            proj,
            conv_state,
            ssm_state,
            conv_weight,
            conv_bias,
            head_params,
            row_meta,
            x_offset=x_offset,
            dt_offset=dt_offset,
            n_groups=n_groups,
            silu=silu,
            interpret=interpret,
        )
    kernel = functools.partial(
        _mamba2_decode_kernel,
        x_off=x_offset,
        dt_off=dt_offset,
        n_heads=n_heads,
        n_groups=n_groups,
        silu=silu,
    )
    vmem = pltpu.VMEM
    f32 = jnp.float32
    scratch = [
        pltpu.VMEM((num_rows, row_width), f32),
        pltpu.VMEM((hist, 1, conv_dim), f32),
        pltpu.VMEM((d_state, hp), f32),
        pltpu.VMEM((_RING, hist, _BLOCK_ROWS, conv_dim), f32),
        pltpu.VMEM((_RING, _BLOCK_ROWS, d_state, hp), f32),
        pltpu.VMEM((d_state, 2 * n_groups * _BLOCK_ROWS * _LANES), f32),
        pltpu.SemaphoreType.DMA((2, _RING)),
        pltpu.SemaphoreType.DMA((2, _RING)),
    ]
    vmem_bytes = mamba2_decode_vmem_bytes(
        num_rows,
        row_width,
        proj.dtype,
        conv_state.shape,
        ssm_state.shape,
        n_groups=n_groups,
    )
    return pl.pallas_call(
        kernel,
        out_shape=(
            jax.ShapeDtypeStruct((num_rows, hp), f32),
            jax.ShapeDtypeStruct(conv_state.shape, conv_state.dtype),
            jax.ShapeDtypeStruct(ssm_state.shape, ssm_state.dtype),
        ),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            in_specs=[pl.BlockSpec(memory_space=vmem)] * 4
            + [pl.BlockSpec(memory_space=pl.ANY)] * 2,
            out_specs=[
                pl.BlockSpec(memory_space=vmem),
                pl.BlockSpec(memory_space=pl.ANY),
                pl.BlockSpec(memory_space=pl.ANY),
            ],
            scratch_shapes=scratch,
        ),
        # Operand indices count the scalar-prefetch operand.
        input_output_aliases={5: 1, 6: 2},
        compiler_params=pltpu.CompilerParams(
            vmem_limit_bytes=vmem_bytes + _VMEM_HEADROOM_BYTES
        ),
        interpret=interpret,
    )(row_meta, proj, conv_weight, conv_bias, head_params, conv_state, ssm_state)


def _mamba2_decode_resident_step(
    proj,
    conv_state,
    ssm_state,
    conv_weight,
    conv_bias,
    head_params,
    row_meta,
    *,
    x_offset,
    dt_offset,
    n_groups,
    silu,
    interpret,
):
    """``mamba2_decode_step`` with ``state_resident=True``."""
    num_rows, row_width = proj.shape
    num_slots, d_state, hp = ssm_state.shape
    vmem = pltpu.VMEM
    vmem_bytes = mamba2_decode_vmem_bytes(
        num_rows,
        row_width,
        proj.dtype,
        conv_state.shape,
        ssm_state.shape,
        n_groups=n_groups,
        state_resident=True,
    )
    return pl.pallas_call(
        functools.partial(
            _mamba2_decode_resident_kernel,
            x_off=x_offset,
            dt_off=dt_offset,
            n_heads=head_params.shape[1],
            n_groups=n_groups,
            silu=silu,
        ),
        out_shape=(
            jax.ShapeDtypeStruct((num_rows, hp), jnp.float32),
            jax.ShapeDtypeStruct(conv_state.shape, conv_state.dtype),
            jax.ShapeDtypeStruct(ssm_state.shape, ssm_state.dtype),
        ),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            in_specs=[pl.BlockSpec(memory_space=vmem)] * 6,
            out_specs=[pl.BlockSpec(memory_space=vmem)] * 3,
            scratch_shapes=[pltpu.SMEM((num_slots,), jnp.int32)] * 2
            + [
                pltpu.VMEM(
                    (
                        d_state,
                        num_rows // _BLOCK_ROWS * 2 * n_groups * _BLOCK_ROWS * _LANES,
                    ),
                    jnp.float32,
                ),
            ]
            + [pltpu.VMEM((num_rows, hp), jnp.float32)] * 3,
        ),
        # Operand indices count the scalar-prefetch operand.
        input_output_aliases={5: 1, 6: 2},
        compiler_params=pltpu.CompilerParams(
            vmem_limit_bytes=vmem_bytes + _VMEM_HEADROOM_BYTES
        ),
        interpret=interpret,
    )(row_meta, proj, conv_weight, conv_bias, head_params, conv_state, ssm_state)
