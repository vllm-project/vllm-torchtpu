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

"""Single-token KDA decode that streams per-sequence states through a VMEM ring.

The ring holds `num_groups` tiles of `seq_tile_size` sequences. A tile's states
are read into its slots, updated in place and written back from the same slots,
so the reads of the next `num_groups - 1` tiles and the writes of finished ones
stay in flight while one tile computes. Decode is bound by this state stream.

When the step also carries prefill sequences, the same kernel runs the PER_SEQ
pipeline after its decode rows (`PerSeqPhase`), so a decode-only step launches
one kernel per layer and no empty PER_SEQ call. That kernel also applies the
gated output norm (`OutputNorm`) to its output block, so the layer's
`o_proj` reads the kernel's output as it is.

qkv, b, a and the output gate come in, and the normed output goes out, as
the [N, cols] rows the projections use: [N, 1, cols] or [N, n_v, d_v]
operands would cost an XLA relayout copy of each per layer. The kernel lays
qkv, b and a out one row per vreg row (`_rows_to_compact`) while the first
states stream in.
"""

import dataclasses
import functools
import math
from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.gdn.v3 import compute_conv1d, compute_kda, config, memory_ref

# Packed SMEM metadata rows, each `max_seqs` long, after the leading count.
_READ_IDX, _WRITE_IDX, _ROW, _R_SIZE, _HAS_INIT = range(5)
_NUM_ROWS = 5


def pack_metadata(
    seq_lens: jax.Array,
    query_start_loc: jax.Array,
    read_offsets: jax.Array,
    ckpt_indices: jax.Array,
    end_seq: jax.Array,
) -> jax.Array:
    """[num_seqs, then one `max_seqs`-long row per field above].

    `ckpt_indices` holds each sequence's state block (`state_indices` when
    there is no speculative decoding).
    """
    max_seqs = seq_lens.size
    all_seqs = jnp.arange(max_seqs)
    query_lens = query_start_loc[1:] - query_start_loc[:-1]
    valid = all_seqs < end_seq
    rows = [None] * _NUM_ROWS
    # Same blocks as `_GranuleStateRef._ckpt_state_idx` with one checkpoint.
    if ckpt_indices.shape[1] == 1:
        # What the gather reads at any offset (its indices clamp), as a slice.
        rows[_READ_IDX] = ckpt_indices[:, 0]
    else:
        rows[_READ_IDX] = ckpt_indices[all_seqs, read_offsets]
    rows[_WRITE_IDX] = ckpt_indices[:, 0]
    rows[_ROW] = query_start_loc[:-1]
    rows[_R_SIZE] = jnp.where(valid, query_lens, 0)
    rows[_HAS_INIT] = (seq_lens - query_lens) > 0
    return jnp.concat(
        [jnp.reshape(end_seq, (1,))] + [r.astype(jnp.int32) for r in rows]
    ).astype(jnp.int32)


@dataclasses.dataclass(frozen=True)
class OutputNorm:
    """KDA's gated output norm, `rms_norm(o) * weight * sigmoid(gate)` per head.

    `gate` is [N, n_v * d_v] in the output dtype and `weight` is [d_v]. The
    arithmetic follows `kda_attention_op._gated_output_norm` op for op.
    """

    gate: jax.Array
    weight: jax.Array
    eps: float


@dataclasses.dataclass(frozen=True)
class PerSeqPhase:
    """The PER_SEQ pipeline the ring kernel runs after its decode rows.

    `kernel` is the pipelined kernel's body (`wrapper.outer_kernel` bound to
    the PER_SEQ config) and `metadata` its SMEM metadata. It runs only when
    the step has PER_SEQ tiles, so a decode-only step launches one kernel.
    """

    kernel: Callable[..., None]
    metadata: memory_ref.MetadataRef
    scratch: dict[str, Any]


@dataclasses.dataclass(frozen=True)
class _PackedLeaf:
    """One int32 or bool array of a pytree packed by `_pack_smem`, read in
    place from the packed SMEM ref like the array's own ref."""

    ref: Any
    offset: int
    is_bool: bool
    is_scalar: bool

    def __getitem__(self, idx):
        if idx is Ellipsis:
            assert self.is_scalar, "[...] reads a 0-d leaf"
            idx = 0
        value = self.ref[self.offset + idx]
        return value != 0 if self.is_bool else value


def _pack_smem(tree: Any) -> tuple[jax.Array, Any]:
    """`tree`'s int32 and bool arrays as one flat int32 array, and the packing.

    Each SMEM operand of a pallas_call costs launch time: the PER_SEQ
    metadata's arrays go in as one operand.
    """
    leaves, treedef = jax.tree.flatten(tree)
    layout, offset = [], 0
    for leaf in leaves:
        assert leaf.dtype in (jnp.int32, jnp.bool_), leaf.dtype
        layout.append((offset, leaf.dtype == jnp.bool_, leaf.ndim == 0))
        offset += leaf.size
    flat = jnp.concat([leaf.reshape(-1).astype(jnp.int32) for leaf in leaves])
    return flat, (treedef, tuple(layout))


def _unpack_smem(ref: Any, packing: Any) -> Any:
    treedef, layout = packing
    return jax.tree.unflatten(treedef, [_PackedLeaf(ref, *leaf) for leaf in layout])


def fits_in_vmem(cfg: config.GDNConfig) -> bool:
    """Whether the batch's activations, kept whole in VMEM, fit beside the ring.

    VMEM budget of one call: the ring takes up to half the limit
    (`batched_decode`; at least 2 tiles, which only a state far larger than
    GLM-5.3-Flash's 548 KiB per sequence could push past it), qkv/b/a and the
    output block up to an eighth (here), which leaves 3/8 for the conv/KDA
    weights, one tile's compute intermediates, the one-row-per-vreg-row copy
    of qkv/b/a and, in a decode-shaped program, the output gate, the f32
    output rows and the PER_SEQ phase's double-buffered windows. A bucket with
    more rows than request slots (a mixed prefill step) hands the ring only
    its first num_seqs rows, where the one-token decodes are
    (`wrapper.fused_conv1d_gdn`).
    """
    row_bytes = (
        jnp.dtype(cfg.dtypes.act_in).itemsize
        * (cfg.dim_size + cfg.aligned_num_v_heads + cfg.aligned_gate_dim)
        + jnp.dtype(cfg.dtypes.act_out).itemsize * cfg.v_dim_size
    )
    return cfg.batch_size * row_bytes <= config.GDNConfig.get_vmem_limit_bytes() // 8


def _rows_to_compact(src_ref, dst_ref):
    """[N, cols] rows into the [N, 1, cols] one-row-per-vreg-row layout.

    Each 8-row block of a 128-lane column lands with one sublane-strided
    store, so the relayout costs no lane or sublane shuffles.
    """
    num_rows, cols = src_ref.shape
    lanes = pltpu.get_tpu_info().num_lanes
    vregs_per_row = cols // lanes
    flat = dst_ref.reshape(num_rows * vregs_per_row, lanes)

    def block(row0, num):
        for j in range(vregs_per_row):
            flat[pl.ds(row0 * vregs_per_row + j, num, stride=vregs_per_row)] = src_ref[
                pl.ds(row0, num), pl.ds(j * lanes, lanes)
            ]

    sublanes = 8
    full = num_rows // sublanes

    def step(i, carry):
        block(pl.multiple_of(i * sublanes, sublanes), sublanes)
        return carry

    jax.lax.fori_loop(0, full, step, 0)
    if num_rows % sublanes:
        block(full * sublanes, num_rows % sublanes)


def _apply_output_norm(rows_ref, gate_ref, weight_ref, out_ref, eps):
    """`OutputNorm` of `rows_ref` [N, n_v, d_v] f32 into `out_ref` [N, n_v * d_v].

    Rows no sequence wrote stay zero (the ring zero-fills `rows_ref`), and so
    does every exactly-zero normed value, whatever the gate holds there: a
    padded row's gate may be any bytes.
    """
    act = out_ref.dtype
    num_rows, num_heads, head_dim = rows_ref.shape
    flat = rows_ref.reshape(num_rows * num_heads, head_dim)
    weight = weight_ref[...].astype(jnp.float32).reshape(1, head_dim)
    for h in range(num_heads):
        # Head h of every row: a sublane-strided load, no relayout.
        x = flat[h::num_heads].astype(act).astype(jnp.float32)
        x = x * jax.lax.rsqrt(jnp.mean(x * x, axis=-1, keepdims=True) + eps)
        normed = (x * weight).astype(act).astype(jnp.float32)
        lanes = slice(h * head_dim, (h + 1) * head_dim)
        sigmoid = jax.nn.sigmoid(gate_ref[:, lanes].astype(jnp.float32))
        gated = normed * sigmoid.astype(act).astype(jnp.float32)
        out_ref[:, lanes] = jnp.where(normed == 0.0, 0.0, gated).astype(act)


def _kernel(
    meta_ref,
    qkv_ref,  # [N, 1, dim] f32
    b_ref,  # [N, 1, aligned_n_v] f32
    a_ref,  # [N, 1, aligned_gate_dim] f32
    states_ref,
    weights_ref: memory_ref.WeightRefs,
    out_ref,  # [N, n_v, d_v]
    states_out_ref,
    rec_slots,  # [R * T, n_v, d_k // packing, d_v] uint32
    conv_slots,  # [R * T, prev_kernel_size, 1, dim] conv dtype
    sems,  # DMA [2, R]: reads, writes of each group
    *,
    cfg: config.GDNConfig,
    num_groups: int,
    prologue: Callable[[], None] | None = None,
    before_drain: Callable[[], None] | None = None,
):
    """The ring; `prologue` runs while the first tiles' states stream in and
    `before_drain` while the last tiles' writes are in flight."""
    del states_out_ref  # Aliased to states_ref.
    if cfg.is_shared:
        conv_hbm = rec_hbm = states_ref
    else:
        conv_hbm, rec_hbm = states_ref
    tile = cfg.seq_tile_size
    num_slots = num_groups * tile
    max_seqs = (meta_ref.shape[0] - 1) // _NUM_ROWS
    num_seqs = meta_ref[0]
    num_tiles = pl.cdiv(num_seqs, tile)

    def meta(row, s):
        return meta_ref[1 + row * max_seqs + jnp.minimum(s, max_seqs - 1)]

    rec_w = memory_ref.state_granule_width(rec_hbm, cfg.is_shared)
    conv_w = memory_ref.state_granule_width(conv_hbm, cfg.is_shared)
    rec_hbm_g = memory_ref.granule_view(rec_hbm, rec_hbm.shape[:1], rec_w)
    conv_hbm_g = memory_ref.granule_view(conv_hbm, conv_hbm.shape[:1], conv_w)
    rec_vmem_g = memory_ref.granule_view(rec_slots, (num_slots,), rec_w)
    conv_vmem_g = memory_ref.granule_view(conv_slots, (num_slots,), conv_w)
    rec_g = rec_vmem_g.shape[1]
    conv_g = conv_vmem_g.shape[1]

    def tile_copies(t, field, to_hbm, fn, need_token):
        """Applies fn to each state copy of tile t's real sequences."""
        group = jax.lax.rem(t, num_groups)
        base = group * tile
        # One semaphore per group and direction; each wait counts its copy's bytes.
        sem = sems.at[int(to_hbm), group]
        for i in range(tile):
            s = t * tile + i
            ok = s < num_seqs
            if need_token:
                # Like `StateOutBufferedRef`, a sequence with no token keeps its state.
                ok = jnp.logical_and(ok, meta(_R_SIZE, s) > 0)

            @pl.when(ok)
            def _(*, s=s, i=i):
                blk = meta(field, s)
                slot = base + i
                pairs = (
                    (
                        rec_hbm_g.at[
                            pl.ds(blk, 1), pl.ds(cfg.recurrent_hbm_offset, rec_g)
                        ],
                        rec_vmem_g.at[pl.ds(slot, 1)],
                    ),
                    (
                        conv_hbm_g.at[
                            pl.ds(blk, 1), pl.ds(cfg.conv_hbm_offset, conv_g)
                        ],
                        conv_vmem_g.at[pl.ds(slot, 1)],
                    ),
                )
                for hbm, vmem in pairs:
                    src, dst = (vmem, hbm) if to_hbm else (hbm, vmem)
                    fn(pltpu.make_async_copy(src, dst, sem))

    def reads(t, fn):
        tile_copies(t, _READ_IDX, False, fn, need_token=False)

    def writes(t, fn):
        tile_copies(t, _WRITE_IDX, True, fn, need_token=True)

    def loop(lo, hi, fn):
        def step(t, carry):
            fn(t)
            return carry

        jax.lax.fori_loop(lo, hi, step, 0)

    loop(0, jnp.minimum(num_groups, num_tiles), lambda t: reads(t, lambda c: c.start()))
    if prologue is not None:
        prologue()

    out_ref[...] = jnp.zeros(out_ref.shape, out_ref.dtype)
    conv_weight = weights_ref.conv.weight[...].astype(jnp.float32)
    conv_bias = None
    if weights_ref.conv.bias is not None:
        conv_bias = weights_ref.conv.bias[...].astype(jnp.float32)
    a_log = weights_ref.gdn.a_log[...]
    dt_bias = weights_ref.gdn.dt_bias[...]
    k_off = cfg.num_kq_heads * cfg.kq_head_dim

    def heads(x, num, dim, off):
        return jnp.stack(
            [x[..., off + h * dim : off + (h + 1) * dim] for h in range(num)], axis=1
        )

    def body(t):
        base = jax.lax.rem(t, num_groups) * tile
        seqs = [t * tile + i for i in range(tile)]
        valid = [s < num_seqs for s in seqs]
        # Positions past num_seqs read row 0: their values are masked and
        # never stored.
        rows = [jnp.where(v, meta(_ROW, s), 0) for v, s in zip(valid, seqs)]
        r_sizes = [jnp.where(v, meta(_R_SIZE, s), 0) for v, s in zip(valid, seqs)]
        has_init = [meta(_HAS_INIT, s) != 0 for s in seqs]
        reads(t, lambda c: c.wait())

        def gather(ref):
            return jnp.concat([ref[pl.ds(r, 1)] for r in rows], axis=0)

        prev_conv = jnp.concat(
            [
                jnp.where(
                    has_init[i],
                    conv_slots[pl.ds(base + i, 1)].astype(jnp.float32),
                    0,
                )
                for i in range(tile)
            ],
            axis=0,
        )
        lhs = jnp.concat([prev_conv, gather(qkv_ref)[:, None]], axis=1)
        real_sizes = jnp.stack(r_sizes)
        qkv_out, new_conv = compute_conv1d.causal_conv1d(
            real_sizes=real_sizes,
            lhs=lhs,
            conv_weight=conv_weight,
            conv_bias=conv_bias,
            cfg=cfg,
        )
        conv_slots[pl.ds(base, tile)] = new_conv[:, 0].astype(conv_slots.dtype)
        qkv_out = jax.nn.silu(qkv_out)  # [T, 1, 1, dim]

        def load_state(idx, h):
            st = pltpu.bitcast(rec_slots[base + idx, h], cfg.dtypes.recurrent_state)
            return jnp.where(has_init[idx], st.astype(jnp.float32), 0)

        def store_state(idx, h, st):
            rec_slots[base + idx, h] = pltpu.bitcast(
                st.astype(cfg.dtypes.recurrent_state), jnp.uint32
            )

        out = compute_kda.recurrent_kda_decode(
            real_sizes=real_sizes,
            q_compact=heads(qkv_out, cfg.num_kq_heads, cfg.kq_head_dim, 0),
            k_compact=heads(qkv_out, cfg.num_kq_heads, cfg.kq_head_dim, k_off),
            v_compact=heads(qkv_out, cfg.num_v_heads, cfg.v_head_dim, 2 * k_off),
            b_compact=gather(b_ref)[:, None, None],
            a_compact=heads(
                gather(a_ref)[:, None], cfg.num_v_heads, cfg.kq_head_dim, 0
            ),
            load_state=load_state,
            store_state=store_state,
            a_log=a_log,
            dt_bias=dt_bias,
            cfg=cfg,
        )
        out = out.astype(out_ref.dtype)
        for i in range(tile):
            # Like the pipelined kernel, a sequence with no token writes no row.
            @pl.when(r_sizes[i] > 0)
            def _(*, i=i):
                out_ref[pl.ds(rows[i], 1)] = out[i : i + 1, 0]

        writes(t, lambda c: c.start())

        # Refill the previous group once its writes are done.
        prev = t - 1
        nxt = prev + num_groups

        @pl.when(jnp.logical_and(prev >= 0, nxt < num_tiles))
        def _():
            writes(prev, lambda c: c.wait())
            reads(nxt, lambda c: c.start())

    loop(0, num_tiles, body)
    if before_drain is not None:
        before_drain()

    # Writes of the last `num_groups` tiles were never waited in the loop.
    loop(
        jnp.maximum(num_tiles - num_groups, 0),
        num_tiles,
        lambda t: writes(t, lambda c: c.wait()),
    )


def _kernel_from_rows(
    meta_ref,
    qkv_ref,  # [N, dim] f32
    b_ref,  # [N, aligned_n_v] f32
    a_ref,  # [N, aligned_gate_dim] f32
    states_ref,
    weights_ref: memory_ref.WeightRefs,
    out_ref,  # [N, n_v, d_v]
    states_out_ref,
    rec_slots,
    conv_slots,
    sems,
    qkv_rows_ref,  # [N, 1, dim]
    b_rows_ref,  # [N, 1, aligned_n_v]
    a_rows_ref,  # [N, 1, aligned_gate_dim]
    *,
    cfg: config.GDNConfig,
    num_groups: int,
    before_drain: Callable[[], None] | None = None,
):
    """`_kernel` on [N, cols] activation rows."""

    def to_compact():
        _rows_to_compact(qkv_ref, qkv_rows_ref)
        _rows_to_compact(b_ref, b_rows_ref)
        _rows_to_compact(a_ref, a_rows_ref)

    _kernel(
        meta_ref,
        qkv_rows_ref,
        b_rows_ref,
        a_rows_ref,
        states_ref,
        weights_ref,
        out_ref,
        states_out_ref,
        rec_slots,
        conv_slots,
        sems,
        cfg=cfg,
        num_groups=num_groups,
        prologue=to_compact,
        before_drain=before_drain,
    )


def _kernel_into_rows(
    meta_ref,
    qkv_ref,
    b_ref,
    a_ref,
    states_ref,
    weights_ref: memory_ref.WeightRefs,
    out_hbm_ref,  # [M, n_v, d_v], M > N: rows past N are left as they are
    states_out_ref,
    rec_slots,
    conv_slots,
    sems,
    qkv_rows_ref,
    b_rows_ref,
    a_rows_ref,
    out_vmem_ref,  # [N, n_v, d_v]
    out_sem,
    *,
    cfg: config.GDNConfig,
    num_groups: int,
):
    """`_kernel_from_rows` writing its N rows into the first N of a taller output."""
    copy = pltpu.make_async_copy(
        out_vmem_ref, out_hbm_ref.at[pl.ds(0, out_vmem_ref.shape[0])], out_sem
    )
    _kernel_from_rows(
        meta_ref,
        qkv_ref,
        b_ref,
        a_ref,
        states_ref,
        weights_ref,
        out_vmem_ref,
        states_out_ref,
        rec_slots,
        conv_slots,
        sems,
        qkv_rows_ref,
        b_rows_ref,
        a_rows_ref,
        cfg=cfg,
        num_groups=num_groups,
        before_drain=copy.start,
    )
    copy.wait()


def _kernel_with_per_seq(
    meta_ref,
    qkv_ref,
    b_ref,
    a_ref,
    states_ref,
    weights_ref: memory_ref.WeightRefs,
    per_seq_meta_ref,  # `_pack_smem` of the PER_SEQ MetadataRef
    gate_ref,  # [N, n_v * d_v]
    norm_weight_ref,  # [d_v]
    out_ref,  # [N, n_v * d_v]
    states_out_ref,
    rec_slots,
    conv_slots,
    sems,
    qkv_rows_ref,
    b_rows_ref,
    a_rows_ref,
    out_rows_ref,  # [N, n_v, d_v] f32
    carry_conv_scratch_ref,
    carry_recurrent_scratch_ref,
    *,
    cfg: config.GDNConfig,
    num_groups: int,
    per_seq_kernel: Callable[..., None],
    per_seq_packing: Any,
    norm_eps: float,
):
    per_seq_meta = _unpack_smem(per_seq_meta_ref, per_seq_packing)
    has_per_seq = per_seq_meta.num_tiles[...] > 0

    def norm():
        _apply_output_norm(
            out_rows_ref,
            gate_ref,
            norm_weight_ref,
            out_ref,
            norm_eps,
        )

    _kernel_from_rows(
        meta_ref,
        qkv_ref,
        b_ref,
        a_ref,
        states_ref,
        weights_ref,
        out_rows_ref,
        states_out_ref,
        rec_slots,
        conv_slots,
        sems,
        qkv_rows_ref,
        b_rows_ref,
        a_rows_ref,
        cfg=cfg,
        num_groups=num_groups,
        # A decode-only step's output is final once the ring's compute is.
        before_drain=lambda: pl.when(jnp.logical_not(has_per_seq))(norm),
    )

    @pl.when(has_per_seq)
    def _():
        # The decode rows (zeros elsewhere) are in place; PER_SEQ writes the
        # prefill rows over them.
        per_seq_kernel(
            per_seq_meta,
            qkv_rows_ref,
            b_rows_ref,
            a_rows_ref,
            states_ref,
            None,
            weights_ref,
            out_rows_ref,
            states_out_ref,
            carry_conv_scratch_ref,
            carry_recurrent_scratch_ref,
        )
        norm()


def batched_decode(
    meta: jax.Array,
    qkv: jax.Array,  # [N, dim] f32
    b: jax.Array,  # [N, aligned_n_v] f32
    a: jax.Array,  # [N, aligned_gate_dim] f32
    states,
    weights: memory_ref.WeightRefs,
    *,
    cfg: config.GDNConfig,
    per_seq: PerSeqPhase | None = None,
    norm: OutputNorm | None = None,
    out_rows: int | None = None,
):
    """Runs one decode token per sequence, then `per_seq` and `norm`.

    Returns (out, states): out is [N, n_v, d_v], or the normed [N, n_v * d_v]
    with `per_seq` and `norm`, which go together. With `out_rows` (> N, no
    `per_seq`), out is [out_rows, n_v, d_v] with rows past N left unwritten,
    for a PER_SEQ call to write the rest of a larger bucket into.
    """
    assert cfg.window_size == 1 and cfg.is_kda
    if (per_seq is None) != (norm is None):
        raise ValueError("The kernel that fuses PER_SEQ also applies the norm")
    # The step unrolls one state update per (sequence, head) of a tile.
    tile = max(1, min(cfg.seq_tile_size, cfg.DECODE_RING_UNROLL // cfg.num_v_heads))
    cfg = dataclasses.replace(cfg, tile_size=tile)
    packing = 4 // jnp.dtype(cfg.dtypes.recurrent_state).itemsize
    rec_slot = (cfg.num_v_heads, cfg.kq_head_dim // packing, cfg.v_head_dim)
    conv_slot = (cfg.prev_kernel_size, 1, cfg.dim_size)
    slot_bytes = 4 * math.prod(rec_slot) + (
        jnp.dtype(cfg.dtypes.conv_state).itemsize * math.prod(conv_slot)
    )
    vmem_limit_bytes = config.GDNConfig.get_vmem_limit_bytes()
    num_groups = min(
        cfg.DECODE_RING_GROUPS,
        max(2, vmem_limit_bytes // 2 // (slot_bytes * cfg.seq_tile_size)),
    )
    num_slots = num_groups * cfg.seq_tile_size
    smem = pl.BlockSpec(memory_space=pltpu.SMEM)
    vmem = pl.BlockSpec(memory_space=pltpu.VMEM)
    hbm = pl.BlockSpec(memory_space=pltpu.HBM)
    state_spec = jax.tree.map(lambda _: hbm, states)
    num_states = len(jax.tree.leaves(states))
    in_specs = [
        smem,
        vmem,
        vmem,
        vmem,
        state_spec,
        jax.tree.map(lambda _: vmem, weights),
    ]
    args = [meta, qkv, b, a, states, weights]
    scratch_shapes = [
        pltpu.VMEM((num_slots, *rec_slot), jnp.uint32),
        pltpu.VMEM((num_slots, *conv_slot), cfg.dtypes.conv_state),
        pltpu.SemaphoreType.DMA((2, num_groups)),
    ] + [pltpu.VMEM((x.shape[0], 1, x.shape[1]), x.dtype) for x in (qkv, b, a)]
    out_shape = cfg.get_out_shape()
    out_spec = vmem
    if out_rows is not None:
        assert per_seq is None and out_rows > cfg.batch_size
        kernel = functools.partial(_kernel_into_rows, cfg=cfg, num_groups=num_groups)
        scratch_shapes += [
            pltpu.VMEM(out_shape.shape, out_shape.dtype),
            pltpu.SemaphoreType.DMA(()),
        ]
        out_shape = jax.ShapeDtypeStruct(
            (out_rows, *out_shape.shape[1:]), out_shape.dtype
        )
        out_spec = hbm
    elif per_seq is None:
        kernel = functools.partial(_kernel_from_rows, cfg=cfg, num_groups=num_groups)
    else:
        per_seq_meta, per_seq_packing = _pack_smem(per_seq.metadata)
        kernel = functools.partial(
            _kernel_with_per_seq,
            cfg=cfg,
            num_groups=num_groups,
            per_seq_kernel=per_seq.kernel,
            per_seq_packing=per_seq_packing,
            norm_eps=norm.eps,
        )
        in_specs += [smem, vmem, vmem]
        args += [per_seq_meta, norm.gate, norm.weight]
        scratch_shapes += [
            pltpu.VMEM(out_shape.shape, jnp.float32),
            per_seq.scratch["carry_conv_scratch_ref"],
            per_seq.scratch["carry_recurrent_scratch_ref"],
        ]
        out_shape = jax.ShapeDtypeStruct(
            (cfg.batch_size, cfg.v_dim_size), out_shape.dtype
        )
    return pl.pallas_call(
        kernel,
        out_shape=(out_shape, states),
        in_specs=tuple(in_specs),
        out_specs=(out_spec, state_spec),
        scratch_shapes=tuple(scratch_shapes),
        input_output_aliases={4 + i: 1 + i for i in range(num_states)},
        compiler_params=pltpu.CompilerParams(
            disable_bounds_checks=True,
            vmem_limit_bytes=vmem_limit_bytes,
        ),
        name=cfg.get_kernel_name() + "_ring",
        metadata=cfg.get_metadata(),
    )(*args)
