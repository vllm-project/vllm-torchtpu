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
"""GDN verify-window tile, one window position and one value head (with
paired heads, two per MXU dot) at a time.

`wrapper.inner_kernel` computes a whole tile as large arrays: the conv on
the compact [chunk, 1, dim_size] layout (one 128-lane chunk of one token
per vector register) and the recurrence on the [num_v_heads, kq_head_dim,
v_head_dim] FP32 state of every window position. Neither fits in
registers, and the recurrence's MXU weight pushes (one 128 x 128 state per
head and position) leave most of the VPU idle. This tile instead:

* keeps each token's activations dense, [dim_size / 128, 128] (one head
  per row), so the conv touches 8x fewer registers;
* reads and writes the conv state one tap (one dense [dim_size / 128, 128]
  block) at a time;
* loops over window positions: position `pos` runs the conv of token
  `pos`, writes conv checkpoint `pos`, and updates the recurrent state one
  value head at a time through a VMEM scratch, storing each head's
  checkpoint as it is produced. The heads of a position are independent,
  which hides each head's (or head pair's) MXU round trip, and the conv and
  checkpoint work fills the slots the weight pushes leave free.

Every element sees the same operations in the same order as in
`inner_kernel` (the conv's tap sum, SiLU, per-row masks, L2 norms and
gates, the [k; q] dot with each head's decayed state, which `recurrent_gdn`
batches over heads), so outputs and every checkpoint byte are bitwise
equal.

With two-slot checkpoints (`GDNConfig.two_slot_ckpts`) a sequence keeps
only the window's start state and the state after its last real token. A
partially accepted window leaves its accepted tokens pending; the next
window first recomputes them from the start state (`replay`: the same
per-token arithmetic, no outputs, no checkpoints) and writes the result
back to the read tile in the state's storage dtype, which is exactly the
state a checkpoint store and reload would have given the window. The
tokens to recompute come from the start tile's conv region, where each
window stores its first `window_size - 1` tokens' conv inputs and b / a
rows past the conv state. When a mamba block boundary falls strictly
inside the window, the state after the window position that completes the
block goes to a third tile, the bytes the one-block-per-position kernel
writes for that checkpoint, which the write-back stores in the completed
block (`memory_ref.two_slot_boundary`).

With paired heads (`GDNConfig.paired_heads`, where `GDNConfig.pair_v_heads`
allows it), every [k; q] dot with the states, in the window loop, the
replay and the boundary recompute alike, takes two value heads of one key
head, paired as `compute_gdn._dot_kq_with_v_heads` pairs them: their states
side by side form one [kq_head_dim, 2 * v_head_dim] MXU weight, which
halves the weight pushes that otherwise set the loop's pace. Each output
lane still comes from the same state column and the same row; that the MXU
sums it to the same bits is hardware behaviour, which
tests/models/qwen3_5/experimental/kernels/gdn/test_gdn_v3_paired_dot.py
checks. With the pushes halved the loop is bound by vector work, so it then
selects no whole states in the window loop either: a fresh sequence's read
tile, which copy_in leaves unread, is zero filled, and past a two-slot
window's last real token each update is an exact no-op (decay exactly 1,
added term k_t * -0.0 with k = +0) on the state, a VPU result, since
x * 1.0 + -0.0 gives back each VPU result x (also checked by that test).
The two-slot start tile goes through the has_initial_state select in both
forms, so its bytes are re-packed alike.
"""

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.models.qwen3_5.experimental.kernels.gdn import (
    compute_gdn,
    config,
    memory_ref,
    vmem_ldst,
)


def _dense(ref: jax.Ref, cfg: config.GDNConfig) -> jax.Ref:
    """A [..., 1, n * 128] VMEM ref as dense [rows, 128] rows."""
    # jax's Ref stub lacks the reshape that Pallas TPU refs have at runtime.
    # pyrefly: ignore[missing-attribute]
    return ref.reshape(-1, cfg.num_lanes)


def _load_state_head(
    rec_ref: jax.Ref, cfg: config.GDNConfig, idx: int, tile: int, head: int
) -> jax.Array:
    """One value head of recurrent state tile `tile` of a slot in FP32,
    [kq_head_dim, v_head_dim]: the values inner_kernel unpacks for it, read
    as uint32 rows from the unified pool's compact window
    (`vmem_ldst.load_compact_rows`) or from a dense one."""
    if cfg.is_shared:
        words = vmem_ldst.load_compact_rows(rec_ref.at[idx, tile, head])
    else:
        words = rec_ref[idx, tile, head]
    return pltpu.bitcast(words, cfg.dtypes.recurrent_state).astype(jnp.float32)


def _store_state_head(
    rec_ref: jax.Ref,
    cfg: config.GDNConfig,
    idx: int,
    tile: int,
    head: int,
    state: jax.Array,
) -> None:
    """Stores one value head of recurrent checkpoint `tile` of a slot,
    rounded to the state dtype and packed into uint32 words like
    inner_kernel's checkpoints, in the window's layout (`_load_state_head`)."""
    words = pltpu.bitcast(state.astype(cfg.dtypes.recurrent_state), jnp.uint32)
    if cfg.is_shared:
        vmem_ldst.store_compact_rows(rec_ref.at[idx, tile, head], words)
    else:
        rec_ref[idx, tile, head] = words


def _head_groups(cfg: config.GDNConfig, kq_head: int) -> list[tuple[int, ...]]:
    """The value heads of key head `kq_head`, one group per MXU dot: with
    `cfg.paired_heads` and `cfg.pair_v_heads`, head j of the group's first
    half with head j of its second half, as `compute_gdn._pack_v_head_pairs`
    pairs them, else one head per dot."""
    first = kq_head * cfg.v_per_kq_head
    heads = range(first, first + cfg.v_per_kq_head)
    if not (cfg.paired_heads and cfg.pair_v_heads):
        return [(head,) for head in heads]
    half = cfg.v_per_kq_head // 2
    return [(heads[j], heads[half + j]) for j in range(half)]


def _store_conv_ckpt(
    conv_ref: jax.Ref, cfg: config.GDNConfig, idx: int, tile: int, taps
) -> None:
    """Stores conv tile `tile` of a slot from dense FP32 row blocks (its
    taps, then for a two-slot start tile the window's tokens), zero filling
    the rest of a two-slot tile."""
    view = _dense(conv_ref.at[idx, tile], cfg)
    data = jnp.concat(taps, axis=0)
    if data.shape[0] < view.shape[0]:
        padding = jnp.zeros((view.shape[0] - data.shape[0], cfg.num_lanes))
        data = jnp.concat([data, padding.astype(data.dtype)], axis=0)
    view[...] = data.astype(view.dtype)


def run(
    qkv_slot_ref: jax.Ref,  # [seq, chunk, 1, dim_size] FP32 or packed tokens
    b_slot_ref: jax.Ref | None,  # [seq, chunk, 1, aligned_num_v_heads] or None
    a_slot_ref: jax.Ref | None,  # [seq, chunk, 1, aligned_num_v_heads] or None
    # Conv regions: [seq, n, prev_kernel_size, 1, dim_size]; two-slot
    # [seq, n, two_slot_conv_rows, 1, 128].
    conv_in_ref: jax.Ref,  # n = 1
    rec_in_ref: jax.Ref,  # [seq, 1, num_v_heads, kq_head_dim // packing, v]
    # (unified pool, compact: [..., kq_head_dim // packing, v // 128, 1, 128])
    out_slot_ref: jax.Ref,  # [seq, chunk, num_v_heads, v_head_dim]
    conv_out_ref: jax.Ref,  # n = window (two-slot: 3)
    rec_out_ref: jax.Ref,  # [seq, window (two-slot: 3), num_v_heads, ...]
    metadata_ref: memory_ref.MetadataRef,
    weights_ref: memory_ref.WeightRefs,
    state_ref: jax.Ref,  # [seq, num_v_heads, kq_head_dim, v_head_dim] FP32
    lhs_ref: jax.Ref,  # [seq, chunk + prev_kernel_size, dim_size / 128, 128] FP32
    conv_w_ref: jax.Ref,  # [kernel_size + 1, dim_size / 128, 128] FP32
    # Two-slot checkpoints only: the previous window's conv inputs after the
    # start taps [seq, prev_kernel_size + window - 1, dim_size / 128, 128] and
    # its b / a rows [seq, window - 1, 2, 128], FP32.
    rep_ref: jax.Ref | None = None,
    rep_gate_ref: jax.Ref | None = None,
    *,
    cfg: config.GDNConfig,
    p_id: jax.Array,
) -> None:
    """Computes one verify-window tile (`cfg.per_head_windows`)."""
    rows = cfg.dim_size // cfg.num_lanes
    nv, nkq = cfg.num_v_heads, cfg.num_kq_heads
    ks, prev = cfg.kernel_size, cfg.prev_kernel_size
    compute = cfg.dtypes.compute
    q_scale = cfg.kq_head_dim**-0.5
    seqs = range(cfg.seq_tile_size)

    real_sizes = [metadata_ref.p_id_to_r_size[p_id, idx] for idx in seqs]
    has_initial_state = [
        metadata_ref.s_idx_has_initial_state[metadata_ref.p_id_to_s_idx[p_id, idx]]
        for idx in seqs
    ]
    two = cfg.two_slot_ckpts
    # Paired heads select no whole states in the window loop: a fresh
    # sequence's read tile is zero filled, and past a two-slot window's last
    # real token each update is an exact no-op (decay 1, added term -0.0).
    state_selects = not cfg.paired_heads
    num_replay = cfg.window_size - 1
    # Two-slot: tokens to recompute and the window position whose state a
    # block boundary inside the window needs (or -1), per sequence.
    replays: list[jax.Array] = []
    snap_pos: list[jax.Array] = []
    if two:
        assert rep_ref is not None and rep_gate_ref is not None
        for idx in seqs:
            s_idx = metadata_ref.p_id_to_s_idx[p_id, idx]
            replays.append(
                memory_ref.two_slot_read(metadata_ref, s_idx, real_sizes[idx])[1]
            )
            snap_pos.append(
                memory_ref.two_slot_boundary(metadata_ref, s_idx, real_sizes[idx])[0]
            )

    if not state_selects:
        # A live sequence without an initial state starts from zeros: its
        # read tile, which copy_in leaves unread, is zero filled.
        for idx in seqs:
            fresh = jnp.logical_and(
                metadata_ref.p_id_is_first_tile[p_id, idx],
                jnp.logical_not(has_initial_state[idx]),
            )

            @pl.when(fresh)
            def _(idx=idx):
                zeros = jnp.zeros((cfg.kq_head_dim, cfg.v_head_dim), jnp.float32)
                for head in range(nv):
                    _store_state_head(rec_in_ref, cfg, idx, 0, head, zeros)

    # Conv inputs per sequence, dense: the previous taps (zero for a fresh
    # sequence), then the window's tokens.
    for idx in seqs:
        stored = _dense(conv_in_ref.at[idx, 0], cfg)[...].astype(jnp.float32)
        prev_taps = jnp.where(has_initial_state[idx], stored[: prev * rows], 0)
        # Two-slot: the start taps head the previous window's tokens, which
        # the start tile stored past its conv state; the window's own taps
        # are copied in once the replay has advanced past those tokens.
        tap_ref = rep_ref if two else lhs_ref
        assert tap_ref is not None
        for tap in range(prev):
            tap_ref[idx, tap] = prev_taps[tap * rows : (tap + 1) * rows]
        if two:
            assert rep_ref is not None and rep_gate_ref is not None
            token0 = prev * rows
            gate0 = token0 + num_replay * rows
            for j in range(num_replay):
                rep_ref[idx, prev + j] = stored[
                    token0 + j * rows : token0 + (j + 1) * rows
                ]
                rep_gate_ref[idx, j] = stored[gate0 + 2 * j : gate0 + 2 * j + 2]
        for t in range(cfg.chunk_size):
            if cfg.packed_tokens:
                token = qkv_slot_ref[idx, t, pl.ds(0, rows)]
            else:
                token = _dense(qkv_slot_ref.at[idx], cfg)[pl.ds(t * rows, rows)]
            lhs_ref[idx, prev + t] = token.astype(jnp.float32)
    for k in range(ks):
        weight = _dense(weights_ref.conv.weight.at[k], cfg)[...]
        conv_w_ref[k] = weight.astype(jnp.float32)
    if weights_ref.conv.bias is not None:
        # Mosaic reshapes no 1-D ref: the [dim_size] bias is loaded whole, as
        # in inner_kernel, and stored one dense row at a time.
        bias = weights_ref.conv.bias[...].astype(jnp.float32).reshape(1, -1)
        for row in range(rows):
            lanes = slice(row * cfg.num_lanes, (row + 1) * cfg.num_lanes)
            conv_w_ref[ks, pl.ds(row, 1)] = bias[:, lanes]

    padding_size = cfg.aligned_num_v_heads - nv
    a_log = jnp.pad(weights_ref.gdn.a_log[...], (0, padding_size)).reshape(1, -1)
    neg_a = -jnp.exp(a_log.astype(compute))
    dt_bias = jnp.pad(weights_ref.gdn.dt_bias[...], (0, padding_size)).reshape(1, -1)
    dt_bias = dt_bias.astype(compute)
    batched_dims = (((2,), (1,)), ((0,), (0,)))

    def gate_rows(idx, t):
        # Token t's b and a rows, [1, aligned_num_v_heads] each.
        if cfg.packed_tokens:
            return (
                qkv_slot_ref[idx, t, pl.ds(rows, 1)],
                qkv_slot_ref[idx, t, pl.ds(rows + 1, 1)],
            )
        assert b_slot_ref is not None and a_slot_ref is not None
        return b_slot_ref[idx, t], a_slot_ref[idx, t]

    def head_scalar(row, head):
        # One head lane of a gate row as [1, 1], picked like
        # compute_gdn.recurrent_gdn's fused_transpose_broadcast does.
        picked = compute_gdn.fused_transpose_broadcast(
            row[:, :nv].reshape(1, 1, nv), src_dim=2, dst_dim=1
        )
        return picked[0, head : head + 1]

    def kq_dot(kq, decayed):
        # [k; q] times the decayed states of one head group, [heads, 2,
        # v_head_dim]: per head the slice of recurrent_gdn's batched dot
        # that belongs to it, two heads in one MXU weight when paired.
        return compute_gdn._dot_kq_with_v_heads(
            kq[None],
            jnp.stack(decayed),
            batched_dims,
            pair_v_heads=len(decayed) == 2,
        ).astype(compute)

    def conv(taps_ref, idx, j):
        # compute_conv1d.causal_conv1d's tap sum for token j, then SiLU.
        act = jnp.zeros((rows, cfg.num_lanes), jnp.float32)
        for k in range(ks):
            act += taps_ref[idx, j + k] * conv_w_ref[k]
        if weights_ref.conv.bias is not None:
            act += conv_w_ref[ks]
        return jax.nn.silu(act)

    def gates(b_row, a_row, valid):
        beta = jnp.where(valid, jax.nn.sigmoid(b_row.astype(compute)), 0)
        gating = neg_a * jax.nn.softplus(a_row.astype(compute) + dt_bias)
        if two and not state_selects:
            # Past the last real token the decay is exactly 1.
            return beta, jnp.where(valid, jnp.exp(gating), 1.0)
        return beta, jnp.exp(jnp.where(valid, gating, 0))

    def kq_rows(act, kq_head, valid):
        # The normalized q and k of a key head: [k; q], q . k and k as a
        # column.
        q = jnp.where(valid, act[kq_head : kq_head + 1].astype(compute), 0)
        q = compute_gdn.l2_norm(q) * q_scale
        k_row = nkq + kq_head
        k = jnp.where(valid, act[k_row : k_row + 1].astype(compute), 0)
        k = compute_gdn.l2_norm(k)
        qk_dot = jnp.sum(
            q.astype(jnp.float32) * k.astype(jnp.float32), axis=-1, keepdims=True
        )
        k_t = compute_gdn.fused_transpose_broadcast(k, src_dim=1, dst_dim=0)
        return jnp.concat([k, q], axis=0), qk_dot, k_t

    def recompute(j, idx, taps_ref, gate_pair, start_ref, out_ref, out_tile):
        # Token j recomputed with the arithmetic `position` gave it, state
        # only: conv inputs from `taps_ref`, b / a rows `gate_pair`, the
        # state before token 0 from tile 0 of `start_ref`; each token's
        # state is stored in tile `out_tile` of `out_ref` in the state's
        # storage dtype.
        act = conv(taps_ref, idx, j)
        beta, gating = gates(gate_pair[0], gate_pair[1], True)
        for kq_head in range(nkq):
            kq, _, k_t = kq_rows(act, kq_head, True)
            for heads in _head_groups(cfg, kq_head):
                decayed = []
                for head in heads:
                    if j == 0:
                        state = _load_state_head(start_ref, cfg, idx, 0, head)
                    else:
                        state = state_ref[idx, head]
                    decayed.append(state * head_scalar(gating, head))
                proj = kq_dot(kq, decayed)
                for h, head in enumerate(heads):
                    v_row = 2 * nkq + head
                    v = act[v_row : v_row + 1].astype(compute)
                    v_new = head_scalar(beta, head) * (v - proj[h, 0:1])
                    state = decayed[h] + k_t * v_new
                    state_ref[idx, head] = state
                    _store_state_head(out_ref, cfg, idx, out_tile, head, state)

    def replay(j, idx):
        # Token j of the previous window, recomputed from the start state.
        # The window starts from the read tile, so the state is left there
        # as a checkpoint store would.
        assert rep_ref is not None and rep_gate_ref is not None
        gate_pair = rep_gate_ref[idx, j]
        recompute(
            j, idx, rep_ref, (gate_pair[0:1], gate_pair[1:2]), rec_in_ref, rec_in_ref, 0
        )

    def snapshot(idx):
        # The state at a block boundary inside the window, after position
        # `snap_pos`: the window's first tokens recomputed from the start
        # tile, which gives the bytes checkpoint `snap_pos` holds.
        for j in range(cfg.chunk_size - 1):
            pl.when(j <= snap_pos[idx])(
                lambda j=j: recompute(
                    j, idx, lhs_ref, gate_rows(idx, j), rec_out_ref, rec_out_ref, 2
                )
            )
        # Inputs ending at that position, as conv checkpoint `snap_pos`
        # holds them.
        _store_conv_ckpt(
            conv_out_ref,
            cfg,
            idx,
            2,
            [lhs_ref[idx, snap_pos[idx] + 1 + j] for j in range(prev)],
        )

    def position(pos):
        for idx in seqs:
            real_size = real_sizes[idx]
            valid = pos < real_size
            act = conv(lhs_ref, idx, pos)

            # Conv checkpoint `pos`: the inputs ending at the window's
            # position `pos`, or at the last real token if that is earlier.
            if not two:
                start = jnp.where(
                    jnp.logical_and(real_size >= 1, real_size <= pos),
                    real_size,
                    pos + 1,
                )
                _store_conv_ckpt(
                    conv_out_ref,
                    cfg,
                    idx,
                    pos,
                    [lhs_ref[idx, start + j] for j in range(prev)],
                )

            b_row, a_row = gate_rows(idx, pos)
            beta, gating = gates(b_row, a_row, valid)

            out_rows = [None] * nv
            for kq_head in range(nkq):
                kq, qk_dot, k_t = kq_rows(act, kq_head, valid)
                for heads in _head_groups(cfg, kq_head):
                    states, decayed = [], []
                    for head in heads:
                        if pos == 0:
                            state = _load_state_head(rec_in_ref, cfg, idx, 0, head)
                            if state_selects:
                                state = jnp.where(has_initial_state[idx], state, 0)
                            if two:
                                # The start tile, through the select in both
                                # forms: without it Mosaic folds the BF16 ->
                                # FP32 -> BF16 round trip into a raw copy.
                                start_state = (
                                    state
                                    if state_selects
                                    else jnp.where(has_initial_state[idx], state, 0)
                                )
                                _store_state_head(
                                    rec_out_ref, cfg, idx, 0, head, start_state
                                )
                        else:
                            state = state_ref[idx, head]
                        states.append(state)
                        decayed.append(state * head_scalar(gating, head))
                    proj = kq_dot(kq, decayed)
                    for h, head in enumerate(heads):
                        v_row = 2 * nkq + head
                        v = jnp.where(valid, act[v_row : v_row + 1].astype(compute), 0)
                        v_new = head_scalar(beta, head) * (v - proj[h, 0:1])
                        # Typed by its None placeholders; each head's row replaces one.
                        # pyrefly: ignore[unsupported-operation]
                        out_rows[head] = (proj[h, 1:2] + qk_dot * v_new).astype(compute)
                        if two and not state_selects:
                            # Past the last real token k is +0, so the added
                            # term k_t * -0.0 is -0.0, and x * 1 + -0.0 == x for
                            # every VPU result x, the state included.
                            v_new = jnp.where(valid, v_new, -0.0)
                        updated = decayed[h] + k_t * v_new
                        if two:
                            if state_selects:
                                # Past the last real token the state stays
                                # put, so the window's last position holds the
                                # last state.
                                updated = jnp.where(valid, updated, states[h])
                            state_ref[idx, head] = updated
                            if pos == cfg.chunk_size - 1:
                                _store_state_head(
                                    rec_out_ref, cfg, idx, 1, head, updated
                                )
                        else:
                            state_ref[idx, head] = updated
                            _store_state_head(rec_out_ref, cfg, idx, pos, head, updated)
            # The loops above set every head's row.
            # pyrefly: ignore[bad-argument-type]
            out_slot_ref[idx, pos] = jnp.concat(out_rows, axis=0).astype(
                out_slot_ref.dtype
            )

    if two:
        assert rep_ref is not None
        # Only sequences with tokens left to recompute run a replay
        # position; the heads of one sequence keep the MXU busy.
        for j in range(num_replay):
            for idx in seqs:
                pl.when(j < replays[idx])(lambda j=j, idx=idx: replay(j, idx))
        for idx in seqs:
            for tap in range(prev):
                lhs_ref[idx, tap] = rep_ref[idx, replays[idx] + tap]
    for pos in range(cfg.chunk_size):
        position(pos)
    if two:
        for idx in seqs:
            # Inputs ending at the last real token, as conv checkpoint
            # `real_size - 1` holds them.
            last = jnp.maximum(real_sizes[idx], 1)
            _store_conv_ckpt(
                conv_out_ref, cfg, idx, 1, [lhs_ref[idx, last + j] for j in range(prev)]
            )
            # The start taps, then the conv inputs and b / a rows of the
            # tokens the next window may have to recompute.
            blocks = [lhs_ref[idx, j] for j in range(prev)]
            blocks += [lhs_ref[idx, prev + t] for t in range(num_replay)]
            for t in range(num_replay):
                blocks += list(gate_rows(idx, t))
            _store_conv_ckpt(conv_out_ref, cfg, idx, 0, blocks)
        # Off the position loop: only sequences with a boundary inside the
        # window recompute.
        for idx in seqs:
            pl.when(snap_pos[idx] >= 0)(lambda idx=idx: snapshot(idx))
