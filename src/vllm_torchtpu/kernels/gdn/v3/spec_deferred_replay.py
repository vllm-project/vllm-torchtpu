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
"""1-phase deferred-replay GDN speculative verification Pallas kernel (K=3, w=4).

Eliminates intermediate S_0..S_2 SSM + Conv state HBM checkpoint writes by
ping-ponging 2 state slots (ckpt[0]=B0, ckpt[3]=B3) and storing raw pre-conv
K=3 replay tokens (~36 KiB) inside the unused ckpt[1]=B1 SSM region:
  - Bucket A (acc_1R1W):  0 replay steps; read 1 state, write S_3/C_3 + replay.
  - Bucket B (rej_1R2W):  0..3 replay steps; read 1 state (+ B1 replay if rlen>0),
                          commit S_prev/C_prev + write S_3/C_3 + replay.
  - Bucket C (mat_1R4W):  fallback materialization (~0.66% of steps) dispatched via
                          jax.lax.cond outside the hot acc+rej kernel so steady
                          speculative decode pays zero Bucket C overhead.
All Buckets A+B execute inside a single pl.pallas_call via @pl.when-guarded
sequential pltpu.emit_pipeline scopes with per-sequence VREG state streaming,
zero jax.lax.cond inside tile bodies, and full double-buffered DMAs.
"""

import dataclasses
import functools
import math
from typing import Any, cast

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.gdn.v3 import (
    compute_conv1d,
    compute_gdn,
    config,
    memory_ref,
    vmem_ldst,
)


def _get_replay_layout(
    dim: int,
    n_v: int,
    num_spec_tokens: int,
    num_lanes: int,
    num_sublanes: int,
) -> tuple[int, int, int, int, int]:
    """Compute (8, num_lanes)-aligned uint32 replay layout geometry."""
    assert dim % num_lanes == 0, f"dim ({dim}) must be a multiple of {num_lanes}"
    aligned_nv = pl.cdiv(n_v, num_lanes) * num_lanes
    rows_per_tok = dim // num_lanes
    qkv_rows_128 = num_spec_tokens * rows_per_tok
    qkv_u32_groups = pl.cdiv(qkv_rows_128, 2 * num_sublanes)
    ba_f32_rows = 2 * num_spec_tokens * (aligned_nv // num_lanes)
    ba_u32_groups = pl.cdiv(ba_f32_rows, num_sublanes)
    total_u32_groups = qkv_u32_groups + ba_u32_groups
    return (
        qkv_rows_128,
        qkv_u32_groups,
        ba_u32_groups,
        total_u32_groups,
        total_u32_groups * num_sublanes,
    )


@dataclasses.dataclass(frozen=True)
class DeferredReplayConfig:
    mode: str  # "wy" or "rec"
    batch_size: int
    dim_size: int
    kernel_size: int
    window_size: int
    num_spec_tokens: int
    num_kq_heads: int
    num_v_heads: int
    kq_head_dim: int
    v_head_dim: int
    spec_tile_size: int
    acc_tile_size: int
    rej_tile_size: int
    mat_tile_size: int
    spec_buffer_count: int
    mat_buffer_count: int
    unified_spec: bool
    qkv_rows_128: int
    qkv_u32_groups: int
    ba_u32_groups: int
    replay_u32_groups: int
    replay_granules: int
    is_shared: bool
    recurrent_hbm_offset: int
    conv_hbm_offset: int
    num_lanes: int
    num_sublanes: int
    act_out_dtype: jnp.dtype
    compute_precision: jax.lax.Precision
    wy_state_split: bool = True
    rec_head_chunk: int = 24
    rej_head_chunk: int = 24
    bf16_dots: bool = False

    @property
    def prev_kernel_size(self) -> int:
        return self.kernel_size - 1

    @property
    def aligned_num_v_heads(self) -> int:
        return pl.cdiv(self.num_v_heads, self.num_lanes) * self.num_lanes

    @property
    def v_per_kq_head(self) -> int:
        return self.num_v_heads // self.num_kq_heads

    @property
    def wy_dot_dtype(self) -> jnp.dtype:
        if self.compute_precision == jax.lax.Precision.HIGHEST:
            return jnp.float32
        return jnp.bfloat16

    def to_gdn_config(
        self, seq_tile_size: int, window_size: int | None = None
    ) -> config.GDNConfig:
        ws = self.window_size if window_size is None else window_size
        return config.GDNConfig(
            mode=config.GDNMode.BATCHED,
            dtypes=config.Dtypes(
                act_in=jnp.float32,
                act_out=self.act_out_dtype,
                compute=jnp.float32,
                recurrent_state=jnp.float32,
                conv_state=jnp.float32,
            ),
            batch_size=self.batch_size,
            dim_size=self.dim_size,
            kernel_size=self.kernel_size,
            tile_size=seq_tile_size,
            num_kq_heads=self.num_kq_heads,
            num_v_heads=self.num_v_heads,
            kq_head_dim=self.kq_head_dim,
            v_head_dim=self.v_head_dim,
            window_size=ws,
            is_shared=self.is_shared,
        )


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class BucketTables:
    """Compacted SMEM tables for one partition bucket."""

    num_tiles: Any
    p_id_to_r_base: memory_ref.SmemWrapper
    p_id_to_r_size: memory_ref.SmemWrapper
    p_id_to_valid: memory_ref.SmemWrapper
    p_id_to_has_init: memory_ref.SmemWrapper
    p_id_to_rlen: memory_ref.SmemWrapper
    p_id_to_in_slot: memory_ref.SmemWrapper
    p_id_to_commit_slot: memory_ref.SmemWrapper
    p_id_to_end_slot: memory_ref.SmemWrapper
    p_id_to_replay_slot: memory_ref.SmemWrapper
    p_id_to_has_replay: Any = None
    p_id_to_ckpt_slots: Any = None
    p_id_to_fast_packed: Any = None
    p_id_to_slab_base: Any = None
    p_id_to_slab_rows: Any = None


def _build_bucket_tables(
    mask: jax.Array,
    num_seqs: int,
    tile_size: int,
    r_base_all: jax.Array,
    r_size_all: jax.Array,
    has_init_all: jax.Array,
    rlen_all: jax.Array,
    in_slot_all: jax.Array,
    commit_slot_all: jax.Array,
    end_slot_all: jax.Array,
    replay_slot_all: jax.Array,
    *,
    first_mask: jax.Array | None = None,
    ckpt_indices_all: jax.Array | None = None,
    window_size: int = 4,
    row_align: int = 16,
    in_act_rows: int = 32,
) -> BucketTables:
    mask_i32 = mask.astype(jnp.int32)
    count = jnp.sum(mask_i32)
    if first_mask is not None:
        m_first = mask & first_mask
        m_second = mask & (~first_mask)
        n_first = jnp.sum(m_first.astype(jnp.int32))
        pos_first = jnp.cumsum(m_first.astype(jnp.int32)) - 1
        pos_second = n_first + jnp.cumsum(m_second.astype(jnp.int32)) - 1
        pos = jnp.where(m_first, pos_first, pos_second)
    else:
        pos = jnp.cumsum(mask_i32) - 1
    dst = jnp.where(mask, pos, num_seqs)
    buf_len = num_seqs + tile_size

    def _scatter(arr: jax.Array, default: int = 0) -> jax.Array:
        buf = jnp.full((buf_len,), default, dtype=jnp.int32)
        buf = buf.at[dst].set(arr.astype(jnp.int32))
        out = buf[:num_seqs]
        pad = (-num_seqs) % tile_size
        if pad > 0:
            out = jnp.pad(out, (0, pad), constant_values=default)
        return out

    def _scatter_mask(arr: jax.Array) -> jax.Array:
        buf = jnp.zeros((buf_len,), dtype=jnp.bool_)
        buf = buf.at[dst].set(arr & mask)
        out = buf[:num_seqs]
        pad = (-num_seqs) % tile_size
        if pad > 0:
            out = jnp.pad(out, (0, pad), constant_values=False)
        return out

    valid_out = _scatter_mask(mask)
    rlen_out = _scatter(jnp.where(mask, rlen_all, 0), 0)
    has_replay_tiles = jnp.any((rlen_out > 0).reshape(-1, tile_size), axis=1).astype(
        jnp.int32
    )

    ckpt_out = None
    if ckpt_indices_all is not None:
        w = ckpt_indices_all.shape[1]
        cbuf = jnp.zeros((buf_len, w), dtype=jnp.int32)
        cbuf = cbuf.at[dst].set(ckpt_indices_all.astype(jnp.int32))
        ckpt_out = cbuf[:num_seqs]
        pad = (-num_seqs) % tile_size
        if pad > 0:
            ckpt_out = jnp.pad(ckpt_out, ((0, pad), (0, 0)), constant_values=0)

    rb_out = _scatter(r_base_all, 0)
    rs_out = _scatter(r_size_all, 0)
    num_p_tiles = rb_out.shape[0] // tile_size
    if tile_size == 4 and window_size == 4:
        rb_tiles = rb_out.reshape(-1, tile_size)
        rs_tiles = rs_out.reshape(-1, tile_size)
        v_tiles = valid_out.reshape(-1, tile_size)
        all_valid = jnp.all(v_tiles, axis=1)
        exp_rb = (
            rb_tiles[:, :1]
            + jnp.arange(tile_size, dtype=jnp.int32)[None, :] * window_size
        )
        is_fast_packed = (
            (rb_tiles[:, 0] % row_align == 0)
            & all_valid
            & jnp.all(rb_tiles == exp_rb, axis=1)
            & jnp.all(rs_tiles == window_size, axis=1)
        )
        slab_start = (jnp.min(rb_tiles, axis=1) // row_align) * row_align
        slab_end = (
            (jnp.max(rb_tiles + rs_tiles, axis=1) + row_align - 1) // row_align
        ) * row_align
        slab_rows_arr = slab_end - slab_start
        is_fast_slab = (
            (~is_fast_packed)
            & all_valid
            & (slab_rows_arr > 0)
            & (slab_rows_arr <= in_act_rows)
        )
        fast_packed_tiles = jnp.where(
            is_fast_packed, 1, jnp.where(is_fast_slab, 2, 0)
        ).astype(jnp.int32)
    else:
        fast_packed_tiles = jnp.zeros((num_p_tiles,), dtype=jnp.int32)
        slab_start = jnp.zeros((num_p_tiles,), dtype=jnp.int32)
        slab_rows_arr = jnp.zeros((num_p_tiles,), dtype=jnp.int32)

    shape = (1, tile_size)
    return BucketTables(
        num_tiles=pl.cdiv(count, tile_size),
        p_id_to_r_base=memory_ref.SmemWrapper(rb_out, shape),
        p_id_to_r_size=memory_ref.SmemWrapper(rs_out, shape),
        p_id_to_valid=memory_ref.SmemWrapper(valid_out, shape),
        p_id_to_has_init=memory_ref.SmemWrapper(_scatter_mask(has_init_all), shape),
        p_id_to_rlen=memory_ref.SmemWrapper(rlen_out, shape),
        p_id_to_in_slot=memory_ref.SmemWrapper(_scatter(in_slot_all, 0), shape),
        p_id_to_commit_slot=memory_ref.SmemWrapper(_scatter(commit_slot_all, 0), shape),
        p_id_to_end_slot=memory_ref.SmemWrapper(_scatter(end_slot_all, 0), shape),
        p_id_to_replay_slot=memory_ref.SmemWrapper(_scatter(replay_slot_all, 0), shape),
        p_id_to_has_replay=memory_ref.SmemWrapper(has_replay_tiles, (1, 1)),
        p_id_to_ckpt_slots=ckpt_out,
        p_id_to_fast_packed=memory_ref.SmemWrapper(fast_packed_tiles, (1, 1)),
        p_id_to_slab_base=memory_ref.SmemWrapper(slab_start, (1, 1)),
        p_id_to_slab_rows=memory_ref.SmemWrapper(slab_rows_arr, (1, 1)),
    )


def _compute_partition_tables(
    cfg: DeferredReplayConfig,
    seq_lens: jax.Array,
    query_start_loc: jax.Array,
    ckpt_indices: jax.Array,
    read_offsets: jax.Array,
    replay_meta: jax.Array,
    must_materialize: jax.Array,
    end_seq: jax.Array,
) -> (
    tuple[BucketTables, BucketTables] | tuple[BucketTables, BucketTables, BucketTables]
):
    num_seqs = seq_lens.size
    all_seqs = jnp.arange(num_seqs, dtype=jnp.int32)
    end_seq_scalar = jnp.reshape(end_seq, ()).astype(jnp.int32)
    valid = all_seqs < end_seq_scalar

    r_base = query_start_loc[:-1].astype(jnp.int32)
    r_size = (query_start_loc[1:] - query_start_loc[:-1]).astype(jnp.int32)
    has_init = seq_lens.astype(jnp.int32) > r_size

    b0 = ckpt_indices[:, 0].astype(jnp.int32)
    b1 = ckpt_indices[:, 1].astype(jnp.int32)
    b2 = ckpt_indices[:, 2].astype(jnp.int32)
    b3 = ckpt_indices[:, 3].astype(jnp.int32)
    distinct_ok = (
        (b0 > 0)
        & (b1 > 0)
        & (b2 > 0)
        & (b3 > 0)
        & (b0 != b1)
        & (b0 != b2)
        & (b0 != b3)
        & (b1 != b2)
        & (b1 != b3)
        & (b2 != b3)
    )
    acc = jnp.clip(read_offsets.astype(jnp.int32), 0, cfg.num_spec_tokens)
    old_meta = replay_meta.astype(jnp.int32)
    ckpt_acc = jnp.take_along_axis(
        ckpt_indices.astype(jnp.int32), acc[:, None], axis=1
    )[:, 0]

    can_defer = (
        valid
        & (must_materialize.astype(jnp.int32) == 0)
        & (r_size == cfg.window_size)
        & has_init
        & distinct_ok
    )

    is_acc = can_defer & (
        ((old_meta == 0) & ((acc == 0) | (acc == 3))) | ((old_meta != 0) & (acc == 3))
    )
    is_mat = valid & (~can_defer) & (b0 > 0)

    acc_read_b3 = (acc == 3) & (old_meta != 2)
    acc_in_slot = jnp.where(acc_read_b3, b3, b0)
    acc_end_slot = jnp.where(acc_read_b3, b0, b3)

    rej_rlen = jnp.where(old_meta == 0, 0, acc + 1)
    rej_in_slot = jnp.where(old_meta == 0, ckpt_acc, jnp.where(old_meta == 1, b0, b3))
    rej_commit_slot = jnp.where(old_meta == 2, b3, b0)
    rej_commit_slot = jnp.where(
        (rej_rlen == 0) & (rej_commit_slot == rej_in_slot), 0, rej_commit_slot
    )
    rej_end_slot = jnp.where(old_meta == 2, b0, b3)

    spec_rlen = jnp.where(is_acc, 0, rej_rlen)
    spec_in_slot = jnp.where(is_acc, acc_in_slot, rej_in_slot)
    spec_commit_slot = jnp.where(is_acc, 0, rej_commit_slot)
    spec_end_slot = jnp.where(is_acc, acc_end_slot, rej_end_slot)

    mat_rlen = jnp.where(has_init & (old_meta != 0) & (acc != 3), acc + 1, 0)
    mat_deferred_in = jnp.where(
        old_meta == 1,
        jnp.where(acc == 3, b3, b0),
        jnp.where(acc == 3, b0, b3),
    )
    mat_in_slot = jnp.where(old_meta == 0, ckpt_acc, mat_deferred_in)

    row_align = 16 if cfg.act_out_dtype == jnp.bfloat16 else 8
    in_act_rows = (
        (row_align - 1 + cfg.window_size + row_align - 1) // row_align
    ) * row_align
    t_mat = _build_bucket_tables(
        is_mat,
        num_seqs,
        cfg.mat_tile_size,
        r_base,
        r_size,
        has_init,
        mat_rlen,
        mat_in_slot,
        b0,
        b0,
        b1,
        ckpt_indices_all=ckpt_indices,
        window_size=cfg.window_size,
        row_align=row_align,
        in_act_rows=in_act_rows,
    )
    if cfg.unified_spec:
        t_spec = _build_bucket_tables(
            can_defer,
            num_seqs,
            cfg.spec_tile_size,
            r_base,
            r_size,
            has_init,
            spec_rlen,
            spec_in_slot,
            spec_commit_slot,
            spec_end_slot,
            b1,
            first_mask=is_acc,
            window_size=cfg.window_size,
            row_align=row_align,
            in_act_rows=in_act_rows,
        )
        return t_spec, t_mat

    is_rej = can_defer & (~is_acc)
    t_acc = _build_bucket_tables(
        is_acc,
        num_seqs,
        cfg.acc_tile_size,
        r_base,
        r_size,
        has_init,
        jnp.zeros_like(acc),
        acc_in_slot,
        acc_end_slot,
        acc_end_slot,
        b1,
        window_size=cfg.window_size,
        row_align=row_align,
        in_act_rows=in_act_rows,
    )
    t_rej = _build_bucket_tables(
        is_rej,
        num_seqs,
        cfg.rej_tile_size,
        r_base,
        r_size,
        has_init,
        rej_rlen,
        rej_in_slot,
        rej_commit_slot,
        rej_end_slot,
        b1,
        window_size=cfg.window_size,
        row_align=row_align,
        in_act_rows=in_act_rows,
    )
    return t_acc, t_rej, t_mat


# ---------------------------------------------------------------------------
# BufferedRefs customized for bucket SMEM tables
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True, kw_only=True)
class _BucketBufferedRef(pltpu.BufferedRef):
    tile_size: int = dataclasses.field(metadata=dict(static=True))
    tables: BucketTables = dataclasses.field(metadata=dict(static=True))

    @classmethod
    def create(
        cls,
        spec: pl.BlockSpec,
        dtype_or_type: jax.Array,
        buffer_type: pltpu.BufferType,
        buffer_count: int,
        use_lookahead: bool,
        tile_size: int,
        tables: BucketTables,
        **fields,
    ):
        standard_ref = pltpu.BufferedRef.create(
            spec=spec,
            dtype_or_type=dtype_or_type,
            buffer_type=buffer_type,
            buffer_count=buffer_count,
            grid_rank=1,
            use_lookahead=use_lookahead,
        )
        return cls(
            tile_size=tile_size,
            tables=tables,
            **fields,
            **{
                f.name: getattr(standard_ref, f.name)
                for f in dataclasses.fields(pltpu.BufferedRef)
            },
        )


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True, kw_only=True)
class BucketInActRef(_BucketBufferedRef):
    row_align: int = dataclasses.field(default=16, metadata=dict(static=True))
    window_size: int = dataclasses.field(default=4, metadata=dict(static=True))

    def copy_in(self, src_ref: jax.Ref, grid_indices: tuple[int | jax.Array]):
        assert self.sem_recvs is not None and self.window_ref is not None
        slot = self.current_copy_in_slot
        sem = self.sem_recvs.at[slot]
        vmem_ref = cast(jax.Ref, self.window_ref.at[slot])
        p_id = grid_indices[0]
        cols = vmem_ref.shape[-1]
        use_col_slice = src_ref.shape[-1] > cols
        ar = self.row_align

        if self.tile_size == 4 and self.window_size == 4:
            fp = self.tables.p_id_to_fast_packed[p_id, 0]

            @pl.when(fp > 0)
            def _fast_copy():
                rb_0 = (
                    jnp.where(
                        fp == 1,
                        self.tables.p_id_to_r_base[p_id, 0],
                        self.tables.p_id_to_slab_base[p_id, 0],
                    )
                    // ar
                ) * ar
                n_rows = jnp.where(
                    fp == 1,
                    self.tile_size * self.window_size,
                    (self.tables.p_id_to_slab_rows[p_id, 0] // ar) * ar,
                )
                src_slice = (
                    src_ref.at[pl.ds(rb_0, n_rows), pl.ds(0, cols)]
                    if use_col_slice
                    else src_ref.at[pl.ds(rb_0, n_rows)]
                )
                pltpu.make_async_copy(
                    src_slice,
                    vmem_ref.at[0, pl.ds(0, n_rows)],
                    sem,
                ).start()

            @pl.when(fp == 0)
            def _slow_copy():
                for idx in range(self.tile_size):
                    r_base = self.tables.p_id_to_r_base[p_id, idx]
                    dma_size = self.tables.p_id_to_r_size[p_id, idx]
                    rb_a = (r_base // ar) * ar
                    off = r_base - rb_a
                    dm_a = ((off + dma_size + ar - 1) // ar) * ar

                    @pl.when(dma_size > 0)
                    def _do_copy(idx=idx, rb_a=rb_a, dm_a=dm_a):
                        src_slice = (
                            src_ref.at[pl.ds(rb_a, dm_a), pl.ds(0, cols)]
                            if use_col_slice
                            else src_ref.at[pl.ds(rb_a, dm_a)]
                        )
                        pltpu.make_async_copy(
                            src_slice,
                            vmem_ref.at[idx, pl.ds(0, dm_a)],
                            sem,
                        ).start()

            return

        for idx in range(self.tile_size):
            r_base = self.tables.p_id_to_r_base[p_id, idx]
            dma_size = self.tables.p_id_to_r_size[p_id, idx]
            rb_a = (r_base // ar) * ar
            off = r_base - rb_a
            dm_a = ((off + dma_size + ar - 1) // ar) * ar

            @pl.when(dma_size > 0)
            def _do_copy(idx=idx, rb_a=rb_a, dm_a=dm_a):
                src_slice = (
                    src_ref.at[pl.ds(rb_a, dm_a), pl.ds(0, cols)]
                    if use_col_slice
                    else src_ref.at[pl.ds(rb_a, dm_a)]
                )
                pltpu.make_async_copy(
                    src_slice,
                    vmem_ref.at[idx, pl.ds(0, dm_a)],
                    sem,
                ).start()

    def wait_in(self, src_ref: jax.Ref, grid_indices: tuple[int | jax.Array]):
        assert self.sem_recvs is not None and self.window_ref is not None
        slot = self.current_wait_in_slot
        sem = self.sem_recvs.at[slot]
        vmem_ref = cast(jax.Ref, self.window_ref.at[slot])
        p_id = grid_indices[0]
        ar = self.row_align

        if self.tile_size == 4 and self.window_size == 4:
            fp = self.tables.p_id_to_fast_packed[p_id, 0]

            @pl.when(fp > 0)
            def _fast_wait():
                n_rows = jnp.where(
                    fp == 1,
                    self.tile_size * self.window_size,
                    (self.tables.p_id_to_slab_rows[p_id, 0] // ar) * ar,
                )
                wait_ref = vmem_ref.at[0, pl.ds(0, n_rows)]
                pltpu.make_async_copy(wait_ref, wait_ref, sem).wait()

            @pl.when(fp == 0)
            def _slow_wait():
                for idx in range(self.tile_size):
                    r_base = self.tables.p_id_to_r_base[p_id, idx]
                    dma_size = self.tables.p_id_to_r_size[p_id, idx]
                    rb_a = (r_base // ar) * ar
                    off = r_base - rb_a
                    dm_a = ((off + dma_size + ar - 1) // ar) * ar

                    @pl.when(dma_size > 0)
                    def _do_wait(idx=idx, dm_a=dm_a):
                        wait_ref = vmem_ref.at[idx, pl.ds(0, dm_a)]
                        pltpu.make_async_copy(wait_ref, wait_ref, sem).wait()

            return

        for idx in range(self.tile_size):
            r_base = self.tables.p_id_to_r_base[p_id, idx]
            dma_size = self.tables.p_id_to_r_size[p_id, idx]
            rb_a = (r_base // ar) * ar
            off = r_base - rb_a
            dm_a = ((off + dma_size + ar - 1) // ar) * ar

            @pl.when(dma_size > 0)
            def _do_wait(idx=idx, dm_a=dm_a):
                wait_ref = vmem_ref.at[idx, pl.ds(0, dm_a)]
                pltpu.make_async_copy(wait_ref, wait_ref, sem).wait()


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True, kw_only=True)
class BucketOutActRef(_BucketBufferedRef):
    def copy_out(self, dst_ref: jax.Ref, grid_indices: tuple[int | jax.Array]):
        assert self.sem_sends is not None and self.window_ref is not None
        slot = self.current_copy_out_slot
        sem = self.sem_sends.at[slot]
        vmem_ref = cast(jax.Ref, self.window_ref.at[slot])
        p_id = grid_indices[0]
        for idx in range(self.tile_size):
            r_base = self.tables.p_id_to_r_base[p_id, idx]
            dma_size = self.tables.p_id_to_r_size[p_id, idx]
            pltpu.make_async_copy(
                vmem_ref.at[idx, pl.ds(0, dma_size)],
                dst_ref.at[pl.ds(r_base, dma_size)],
                sem,
            ).start()

    def wait_out(self, dst_ref: jax.Ref, grid_indices: tuple[int | jax.Array]):
        assert self.sem_sends is not None and self.window_ref is not None
        slot = self.current_wait_out_slot
        sem = self.sem_sends.at[slot]
        vmem_ref = cast(jax.Ref, self.window_ref.at[slot])
        p_id = grid_indices[0]
        dma_size = 0
        for idx in range(self.tile_size):
            dma_size += self.tables.p_id_to_r_size[p_id, idx]
        wait_ref = vmem_ref.at[0, pl.ds(0, dma_size)]
        pltpu.make_async_copy(wait_ref, wait_ref, sem).wait()


def _sublane_granule_views(
    vmem_ref: jax.Ref,
    hbm_ref: jax.Ref,
    vmem_leading: tuple[int, ...],
    hbm_leading: tuple[int, ...],
    offset: int,
    num_lanes: int,
) -> tuple[jax.Ref, jax.Ref, int, int]:
    """Return (vmem_g, hbm_g, num_rows, offset_rows) using (8, 128) tiles if aligned."""
    v_u32 = vmem_ref.bitcast(jnp.uint32)
    h_u32 = hbm_ref.bitcast(jnp.uint32)
    v_granules = math.prod(v_u32.shape[len(vmem_leading) :]) // num_lanes
    h_granules = math.prod(h_u32.shape[len(hbm_leading) :]) // num_lanes
    # Use native (8, num_lanes) sublane tiles when offset and extents divide 8
    # and the VMEM ref has (..., sublane-multiple, num_lanes) physical tiling.
    if (
        v_granules % 8 == 0
        and h_granules % 8 == 0
        and offset % 8 == 0
        and v_u32.shape[-1] == num_lanes
        and len(v_u32.shape) >= 2
        and v_u32.shape[-2] % 8 == 0
    ):
        return (
            v_u32.reshape(*vmem_leading, v_granules // 8, 8, num_lanes),
            h_u32.reshape(*hbm_leading, h_granules // 8, 8, num_lanes),
            v_granules // 8,
            offset // 8,
        )
    return (
        memory_ref.granule_view(vmem_ref, vmem_leading, num_lanes),
        memory_ref.granule_view(hbm_ref, hbm_leading, num_lanes),
        v_granules,
        offset,
    )


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True, kw_only=True)
class BucketStateInRef(_BucketBufferedRef):
    offset: int = dataclasses.field(default=0, metadata=dict(static=True))
    is_replay: bool = dataclasses.field(default=False, metadata=dict(static=True))
    num_lanes: int = dataclasses.field(default=128, metadata=dict(static=True))

    def copy_in(self, src_ref: jax.Ref, grid_indices: tuple[int | jax.Array]):
        assert self.sem_recvs is not None and self.window_ref is not None
        slot = self.current_copy_in_slot
        sem = self.sem_recvs.at[slot]
        vmem_ref = cast(jax.Ref, self.window_ref.at[slot])
        p_id = grid_indices[0]

        vmem_g, src_g, num_granules, off_g = _sublane_granule_views(
            vmem_ref,
            src_ref,
            vmem_ref.shape[:2],
            src_ref.shape[:1],
            self.offset,
            self.num_lanes,
        )

        for idx in range(self.tile_size):
            valid = self.tables.p_id_to_valid[p_id, idx]
            has_init = self.tables.p_id_to_has_init[p_id, idx]
            if self.is_replay:
                rlen = self.tables.p_id_to_rlen[p_id, idx]
                should_read = jnp.logical_and(
                    jnp.logical_and(valid, has_init), rlen > 0
                )
            else:
                should_read = jnp.logical_and(valid, has_init)

            @pl.when(should_read)
            def _do_read(idx=idx):
                state_idx = (
                    self.tables.p_id_to_replay_slot[p_id, idx]
                    if self.is_replay
                    else self.tables.p_id_to_in_slot[p_id, idx]
                )
                pltpu.make_async_copy(
                    src_g.at[pl.ds(state_idx, 1), pl.ds(off_g, num_granules)],
                    vmem_g.at[idx, pl.ds(0, 1)],
                    sem,
                ).start()

    def wait_in(self, src_ref: jax.Ref, grid_indices: tuple[int | jax.Array]):
        assert self.sem_recvs is not None and self.window_ref is not None
        slot = self.current_wait_in_slot
        sem = self.sem_recvs.at[slot]
        vmem_ref = cast(jax.Ref, self.window_ref.at[slot])
        p_id = grid_indices[0]
        dma_size = 0
        for idx in range(self.tile_size):
            valid = self.tables.p_id_to_valid[p_id, idx]
            has_init = self.tables.p_id_to_has_init[p_id, idx]
            if self.is_replay:
                rlen = self.tables.p_id_to_rlen[p_id, idx]
                should_read = jnp.logical_and(
                    jnp.logical_and(valid, has_init), rlen > 0
                )
            else:
                should_read = jnp.logical_and(valid, has_init)
            dma_size += jnp.where(should_read, 1, 0)

        @pl.when(dma_size > 0)
        def _do_wait():
            wait_ref = vmem_ref.at[0, pl.ds(0, dma_size)]
            pltpu.make_async_copy(wait_ref, wait_ref, sem).wait()


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True, kw_only=True)
class BucketStateOutRef(_BucketBufferedRef):
    offset: int = dataclasses.field(default=0, metadata=dict(static=True))
    out_kind: str = dataclasses.field(default="end", metadata=dict(static=True))
    window_size: int = dataclasses.field(default=4, metadata=dict(static=True))
    num_lanes: int = dataclasses.field(default=128, metadata=dict(static=True))

    def copy_out(self, dst_ref: jax.Ref, grid_indices: tuple[int | jax.Array]):
        assert self.sem_sends is not None and self.window_ref is not None
        slot = self.current_copy_out_slot
        sem = self.sem_sends.at[slot]
        vmem_ref = cast(jax.Ref, self.window_ref.at[slot])
        p_id = grid_indices[0]

        vmem_g, dst_g, num_granules, off_g = _sublane_granule_views(
            vmem_ref,
            dst_ref,
            vmem_ref.shape[:2],
            dst_ref.shape[:1],
            self.offset,
            self.num_lanes,
        )

        for idx in range(self.tile_size):
            valid = self.tables.p_id_to_valid[p_id, idx]
            if self.out_kind in ("end", "replay"):
                @pl.when(valid)
                def _do_write_single(idx=idx):
                    state_idx = (
                        self.tables.p_id_to_end_slot[p_id, idx]
                        if self.out_kind == "end"
                        else self.tables.p_id_to_replay_slot[p_id, idx]
                    )
                    pltpu.make_async_copy(
                        vmem_g.at[pl.ds(idx, 1), 0],
                        dst_g.at[
                            pl.ds(state_idx, 1), pl.ds(off_g, num_granules)
                        ],
                        sem,
                    ).start()
            elif self.out_kind == "commit_and_end":
                for w_i in range(2):
                    state_idx = (
                        self.tables.p_id_to_commit_slot[p_id, idx]
                        if w_i == 0
                        else self.tables.p_id_to_end_slot[p_id, idx]
                    )
                    should_write = jnp.logical_and(valid, state_idx > 0)

                    @pl.when(should_write)
                    def _do_write_ce(idx=idx, w_i=w_i, state_idx=state_idx):
                        pltpu.make_async_copy(
                            vmem_g.at[pl.ds(idx, 1), w_i],
                            dst_g.at[
                                pl.ds(state_idx, 1), pl.ds(off_g, num_granules)
                            ],
                            sem,
                        ).start()
            elif self.out_kind == "materialize":
                assert self.tables.p_id_to_ckpt_slots is not None
                r_size = self.tables.p_id_to_r_size[p_id, idx]
                num_ckpts = jnp.minimum(r_size, self.window_size)
                s_row = p_id * self.tile_size + idx
                for t in range(self.window_size):
                    state_idx = self.tables.p_id_to_ckpt_slots[s_row, t]
                    should_write = jnp.logical_and(
                        jnp.logical_and(valid, t < num_ckpts),
                        state_idx > 0,
                    )

                    @pl.when(should_write)
                    def _do_write_mat(idx=idx, t=t, state_idx=state_idx):
                        pltpu.make_async_copy(
                            vmem_g.at[pl.ds(idx, 1), t],
                            dst_g.at[
                                pl.ds(state_idx, 1), pl.ds(off_g, num_granules)
                            ],
                            sem,
                        ).start()
            else:
                raise ValueError(f"Unknown out_kind: {self.out_kind}")

    def wait_out(self, dst_ref: jax.Ref, grid_indices: tuple[int | jax.Array]):
        assert self.sem_sends is not None and self.window_ref is not None
        slot = self.current_wait_out_slot
        sem = self.sem_sends.at[slot]
        vmem_ref = cast(jax.Ref, self.window_ref.at[slot])
        p_id = grid_indices[0]
        dma_size = 0
        for idx in range(self.tile_size):
            valid = self.tables.p_id_to_valid[p_id, idx]
            if self.out_kind in ("end", "replay"):
                dma_size += jnp.where(valid, 1, 0)
            elif self.out_kind == "commit_and_end":
                c_slot = self.tables.p_id_to_commit_slot[p_id, idx]
                e_slot = self.tables.p_id_to_end_slot[p_id, idx]
                dma_size += jnp.where(jnp.logical_and(valid, c_slot > 0), 1, 0)
                dma_size += jnp.where(jnp.logical_and(valid, e_slot > 0), 1, 0)
            else:
                assert self.tables.p_id_to_ckpt_slots is not None
                r_size = self.tables.p_id_to_r_size[p_id, idx]
                num_ckpts = jnp.minimum(r_size, self.window_size)
                s_row = p_id * self.tile_size + idx
                for t in range(self.window_size):
                    state_idx = self.tables.p_id_to_ckpt_slots[s_row, t]
                    should_write = jnp.logical_and(
                        jnp.logical_and(valid, t < num_ckpts),
                        state_idx > 0,
                    )
                    dma_size += jnp.where(should_write, 1, 0)

        @pl.when(dma_size > 0)
        def _do_wait():
            wait_ref = vmem_ref.at[0, pl.ds(0, dma_size)]
            pltpu.make_async_copy(wait_ref, wait_ref, sem).wait()


# ---------------------------------------------------------------------------
# VMEM Compute Building Blocks
# ---------------------------------------------------------------------------


def _pack_replay(
    qkv_curr: jax.Array,  # [T, W, 1, dim] f32
    b_curr: jax.Array,  # [T, W, 1, aligned_nv] f32
    a_curr: jax.Array,  # [T, W, 1, aligned_nv] f32
    cfg: DeferredReplayConfig,
) -> jax.Array:
    """Pack raw pre-conv K=3 tokens into [T, 1, rep_u32_groups, 8, 128] uint32."""
    tile = qkv_curr.shape[0]
    rows_per_tok = cfg.dim_size // cfg.num_lanes
    k_toks = cfg.num_spec_tokens
    lanes = cfg.num_lanes
    sublanes = cfg.num_sublanes
    qkv_target_rows = cfg.qkv_u32_groups * 2 * sublanes
    ba_target_rows = cfg.ba_u32_groups * sublanes
    nv_chunks = cfg.aligned_num_v_heads // lanes
    pad_qkv_rows = qkv_target_rows - cfg.qkv_rows_128
    pad_ba_rows = ba_target_rows - 2 * k_toks * nv_chunks

    out_per_seq = []
    for s in range(tile):
        q3 = jnp.concatenate(
            [qkv_curr[s, t, 0].reshape(rows_per_tok, lanes) for t in range(k_toks)],
            axis=0,
        ).astype(jnp.bfloat16)
        if pad_qkv_rows > 0:
            q3 = jnp.pad(q3, ((0, pad_qkv_rows), (0, 0)))
        q_u32 = pltpu.bitcast(
            q3.reshape(cfg.qkv_u32_groups, 2 * sublanes, lanes), jnp.uint32
        )

        b3 = jnp.concatenate(
            [b_curr[s, t, 0].reshape(nv_chunks, lanes) for t in range(k_toks)],
            axis=0,
        )
        a3 = jnp.concatenate(
            [a_curr[s, t, 0].reshape(nv_chunks, lanes) for t in range(k_toks)],
            axis=0,
        )
        ba = jnp.concatenate([b3, a3], axis=0).astype(jnp.float32)
        if pad_ba_rows > 0:
            ba = jnp.pad(ba, ((0, pad_ba_rows), (0, 0)))
        ba_u32 = pltpu.bitcast(
            ba.reshape(cfg.ba_u32_groups, sublanes, lanes), jnp.uint32
        )
        out_per_seq.append(jnp.concatenate([q_u32, ba_u32], axis=0))
    return jnp.stack(out_per_seq, axis=0)[:, None]


def _unpack_replay(
    packed: jax.Array,  # [T, 1, rep_u32_groups, 8, 128] uint32
    cfg: DeferredReplayConfig,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Unpack into ([T, K, 1, dim], [T, K, 1, nv], [T, K, 1, nv]) float32."""
    tile = packed.shape[0]
    k_toks = cfg.num_spec_tokens
    rows_per_tok = cfg.dim_size // cfg.num_lanes
    lanes = cfg.num_lanes
    nv_chunks = cfg.aligned_num_v_heads // lanes
    qkv_list, b_list, a_list = [], [], []
    for s in range(tile):
        p_s = packed[s, 0]
        q_bf16 = pltpu.bitcast(p_s[: cfg.qkv_u32_groups], jnp.bfloat16).reshape(
            -1, lanes
        )
        q_toks = jnp.stack(
            [
                q_bf16[t * rows_per_tok : (t + 1) * rows_per_tok].reshape(
                    1, cfg.dim_size
                )
                for t in range(k_toks)
            ],
            axis=0,
        ).astype(jnp.float32)
        qkv_list.append(q_toks)

        ba_f32 = pltpu.bitcast(p_s[cfg.qkv_u32_groups :], jnp.float32).reshape(
            -1, lanes
        )
        b_toks = jnp.stack(
            [
                ba_f32[t * nv_chunks : (t + 1) * nv_chunks].reshape(
                    1, cfg.aligned_num_v_heads
                )
                for t in range(k_toks)
            ],
            axis=0,
        )
        a_off = k_toks * nv_chunks
        a_toks = jnp.stack(
            [
                ba_f32[a_off + t * nv_chunks : a_off + (t + 1) * nv_chunks].reshape(
                    1, cfg.aligned_num_v_heads
                )
                for t in range(k_toks)
            ],
            axis=0,
        )
        b_list.append(b_toks)
        a_list.append(a_toks)
    return (
        jnp.stack(qkv_list, axis=0),
        jnp.stack(b_list, axis=0),
        jnp.stack(a_list, axis=0),
    )


def _run_conv1d_window(
    lhs: jax.Array,  # [T, prev_k + n_toks, 1, C] f32
    conv_weight: jax.Array,  # [kernel_size, 1, C] f32
    conv_bias: jax.Array | None,
    n_toks: int,
    kernel_size: int,
) -> jax.Array:
    """Slide causal conv1d across n_toks positions and apply SiLU."""
    tile = lhs.shape[0]
    cols = lhs.shape[-1]
    outs = []
    for c_idx in range(n_toks):
        acc = jnp.zeros((tile, 1, cols), dtype=jnp.float32)
        for k in range(kernel_size):
            acc = acc + lhs[:, c_idx + k] * conv_weight[k : k + 1]
        if conv_bias is not None:
            acc = acc + conv_bias.reshape(1, 1, -1)
        outs.append(acc)
    return jax.nn.silu(jnp.stack(outs, axis=1))


def _wy_step_per_seq(
    q_large: jax.Array | None,  # [n_kq, 4, d_k]
    k_large: jax.Array,  # [n_kq, 4, d_k]
    v_large: jax.Array,  # [n_v, 4, d_v]
    gating_log: jax.Array,  # [1, 4, aligned_nv]
    beta: jax.Array,  # [1, 4, aligned_nv]
    state_prev: jax.Array,  # [n_v, d_k, d_v]
    gdn_cfg: config.GDNConfig,
    prec: jax.lax.Precision,
    dot_dt: jnp.dtype,
    compute_out: bool,
    *,
    state_split: bool = True,
) -> tuple[jax.Array | None, jax.Array]:
    """Chunk w=4 WY GDN update with optional 2-pass bf16 state_prev residual split."""
    w_len = gdn_cfg.chunk_size  # 4
    k_rep = jnp.repeat(k_large, gdn_cfg.v_per_kq_head, axis=0)

    g_cum_list = [gating_log[:, :1]]
    for row in range(1, w_len):
        g_cum_list.append(g_cum_list[-1] + gating_log[:, row : row + 1])
    g_cum = compute_gdn.fused_transpose_broadcast(
        jnp.concat(g_cum_list, axis=1), src_dim=2, dst_dim=0
    )[: gdn_cfg.num_v_heads]
    beta_l = compute_gdn.fused_transpose_broadcast(beta, src_dim=2, dst_dim=0)[
        : gdn_cfg.num_v_heads
    ]

    g_cum_t = compute_gdn.fused_transpose_broadcast(g_cum, src_dim=1, dst_dim=2)
    g_diff = g_cum - g_cum_t

    mask_dtype = compute_gdn.get_mask_dtype(jnp.float32)
    iota_r = jax.lax.broadcasted_iota(mask_dtype, g_diff.shape, 1)
    iota_c = jax.lax.broadcasted_iota(mask_dtype, g_diff.shape, 2)
    id_mask = iota_r == iota_c
    strict_lower = iota_r > iota_c
    lower_mask = iota_r >= iota_c

    g_map = jnp.exp(jnp.where(lower_mask, g_diff, 0.0))
    g_bwd = jnp.exp(-g_diff[..., -1:])
    g_fwd = jnp.exp(g_cum)
    g_last = g_fwd[:, -1:]

    k_beta = k_rep * beta_l
    beta_kkt = jax.lax.dot(
        k_beta.astype(dot_dt),
        k_rep.astype(dot_dt),
        dimension_numbers=(((2,), (2,)), ((0,), (0,))),
        precision=prec,
        preferred_element_type=jnp.float32,
    )
    t_mat = jnp.where(id_mask, 1.0, jnp.where(strict_lower, g_map, 0.0) * beta_kkt)
    t_inv = compute_gdn.invert_triangular_matrix(t_mat, block_size=w_len).astype(dot_dt)

    merged_vk = jnp.concat([v_large * beta_l, k_beta * g_fwd], axis=-1).astype(dot_dt)
    merged_uw = jax.lax.dot(
        t_inv,
        merged_vk,
        dimension_numbers=(((2,), (1,)), ((0,), (0,))),
        precision=prec,
        preferred_element_type=jnp.float32,
    )
    u, w = jnp.split(merged_uw, [gdn_cfg.v_head_dim], axis=-1)

    def _dot_state(lhs: jax.Array) -> jax.Array:
        s_hi = state_prev.astype(dot_dt)
        res = jax.lax.dot(
            lhs,
            s_hi,
            dimension_numbers=(((2,), (1,)), ((0,), (0,))),
            precision=prec,
            preferred_element_type=jnp.float32,
        )
        if state_split and dot_dt != jnp.float32:
            s_lo = (state_prev - s_hi.astype(jnp.float32)).astype(dot_dt)
            res = res + jax.lax.dot(
                lhs,
                s_lo,
                dimension_numbers=(((2,), (1,)), ((0,), (0,))),
                precision=prec,
                preferred_element_type=jnp.float32,
            )
        return res

    if compute_out:
        assert q_large is not None
        q_rep = jnp.repeat(q_large, gdn_cfg.v_per_kq_head, axis=0)
        merged_wq = jnp.concat([w, q_rep * g_fwd], axis=1).astype(dot_dt)
        ws, out_upd = jnp.split(_dot_state(merged_wq), 2, axis=1)
    else:
        ws = _dot_state(w.astype(dot_dt))
        out_upd = None

    u_ws = (u - ws).astype(dot_dt)
    k_bwd = (k_rep * g_bwd).astype(dot_dt)
    state_new = jax.lax.dot(
        k_bwd,
        u_ws,
        dimension_numbers=(((1,), (1,)), ((0,), (0,))),
        precision=prec,
        preferred_element_type=jnp.float32,
    )
    state = state_prev * g_last + state_new

    if not compute_out:
        return None, state

    assert out_upd is not None and q_large is not None
    out_qk = jax.lax.dot(
        q_large.astype(dot_dt),
        k_large.astype(dot_dt),
        dimension_numbers=(((2,), (2,)), ((0,), (0,))),
        precision=prec,
        preferred_element_type=jnp.float32,
    )
    out_qk = jnp.where(
        lower_mask, jnp.repeat(out_qk, gdn_cfg.v_per_kq_head, axis=0) * g_map, 0.0
    ).astype(dot_dt)
    out_new = jax.lax.dot(
        out_qk,
        u_ws,
        dimension_numbers=(((2,), (1,)), ((0,), (0,))),
        precision=prec,
        preferred_element_type=jnp.float32,
    )
    return out_upd + out_new, state


def _fused_replay_and_verify_rec_per_seq(
    q_seq: jax.Array,  # [n_kq, 4, d_k]
    k_r: jax.Array,  # [n_kq, k_toks, d_k]
    v_r: jax.Array,  # [n_v, k_toks, d_v]
    g_log_r: jax.Array,  # [1, k_toks, aligned_nv]
    beta_r: jax.Array,  # [1, k_toks, aligned_nv]
    k_seq: jax.Array,  # [n_kq, 4, d_k]
    v_seq: jax.Array,  # [n_v, 4, d_v]
    g_log_seq: jax.Array,  # [1, 4, aligned_nv]
    beta_seq: jax.Array,  # [1, 4, aligned_nv]
    rec_in: jax.Ref,  # [n_v, d_k, d_v] u32
    has_init: jax.Array,
    rec_out_commit: jax.Ref,  # [n_v, d_k, d_v] u32
    rec_out_end: jax.Ref,  # [n_v, d_k, d_v] u32
    rlen_scalar: jax.Array,
    gdn_cfg: config.GDNConfig,
    *,
    head_chunk: int,
    bf16_dots: bool = False,
) -> jax.Array:
    """Fuse replay (no out) + verify in one head_chunk loop."""
    k_toks = k_r.shape[1]
    chunk = k_seq.shape[1]
    n_v = gdn_cfg.num_v_heads
    v_per_kq = gdn_cfg.v_per_kq_head
    mask_dt = compute_gdn.get_mask_dtype(jnp.float32)

    def _prep_scalars(gl, bt, ch):
        gl_list = [gl[:, :1]]
        for t in range(1, ch):
            gl_list.append(gl_list[-1] + gl[:, t : t + 1])
        gc = compute_gdn.fused_transpose_broadcast(
            jnp.concat(gl_list, axis=1), src_dim=2, dst_dim=0
        )[:n_v]
        gf = jnp.exp(gc)
        glast = gf[:, -1:, :]
        gb = jnp.exp(gc[:, -1:, :] - gc)
        gct = compute_gdn.fused_transpose_broadcast(gc, src_dim=1, dst_dim=2)
        gd = gc - gct
        ir = jax.lax.broadcasted_iota(mask_dt, gd.shape, 1)
        ic = jax.lax.broadcasted_iota(mask_dt, gd.shape, 2)
        gmap = jnp.exp(jnp.where(ir >= ic, gd, 0.0))
        bv = compute_gdn.fused_transpose_broadcast(bt, src_dim=2, dst_dim=0)[:n_v]
        return gf, glast, gb, gmap, bv

    gf_r, gl_r, gb_r, gmap_r, bv_r = _prep_scalars(g_log_r, beta_r, k_toks)
    gf_v, gl_v, gb_v, gmap_v, bv_v = _prep_scalars(g_log_seq, beta_seq, chunk)

    kk_r_kq = jax.lax.dot_general(
        k_r,
        k_r,
        dimension_numbers=(((2,), (2,)), ((0,), (0,))),
        preferred_element_type=jnp.float32,
    )
    kk_r = jnp.repeat(kk_r_kq, v_per_kq, axis=0) * gmap_r
    kr_rep = jnp.repeat(k_r, v_per_kq, axis=0)

    kk_v_kq = jax.lax.dot_general(
        k_seq,
        k_seq,
        dimension_numbers=(((2,), (2,)), ((0,), (0,))),
        preferred_element_type=jnp.float32,
    )
    kk_v = jnp.repeat(kk_v_kq, v_per_kq, axis=0) * gmap_v
    qk_v_kq = jax.lax.dot_general(
        q_seq,
        k_seq,
        dimension_numbers=(((2,), (2,)), ((0,), (0,))),
        preferred_element_type=jnp.float32,
    )
    qk_v = jnp.repeat(qk_v_kq, v_per_kq, axis=0) * gmap_v
    kv_rep = jnp.repeat(k_seq, v_per_kq, axis=0)
    qv_rep = jnp.repeat(q_seq, v_per_kq, axis=0)

    def _dot(lhs: jax.Array, rhs: jax.Array, dn) -> jax.Array:
        if bf16_dots:
            return jax.lax.dot_general(
                lhs.astype(jnp.bfloat16),
                rhs.astype(jnp.bfloat16),
                dimension_numbers=dn,
                preferred_element_type=jnp.float32,
            )
        return jax.lax.dot_general(
            lhs, rhs, dimension_numbers=dn, preferred_element_type=jnp.float32
        )

    out_chunks = []
    for h_start in range(0, n_v, head_chunk):
        h_end = h_start + head_chunk
        raw = rec_in[h_start:h_end]
        val = pltpu.bitcast(raw, jnp.float32) if raw.dtype == jnp.uint32 else raw
        s_init = jnp.where(has_init, val, 0.0)

        # Phase 1: replay k_toks (compute_out=False)
        kr_h = kr_rep[h_start:h_end]
        vr_h = v_r[h_start:h_end]
        gfr_h = gf_r[h_start:h_end]
        glr_h = gl_r[h_start:h_end]
        gbr_h = gb_r[h_start:h_end]
        br_h = bv_r[h_start:h_end]
        kkr_h = kk_r[h_start:h_end]
        p_all_r = _dot(kr_h, s_init, (((2,), (1,)), ((0,), (0,)))) * gfr_h
        v_news_r = []
        for t in range(k_toks):
            vupd = p_all_r[:, t : t + 1, :]
            for j in range(t):
                vupd = vupd + kkr_h[:, t : t + 1, j : j + 1] * v_news_r[j]
            v_news_r.append(br_h[:, t : t + 1, :] * (vr_h[:, t : t + 1, :] - vupd))
        v_sc_r = jnp.concatenate(v_news_r, axis=1) * gbr_h
        delta_sr = _dot(kr_h, v_sc_r, (((1,), (1,)), ((0,), (0,))))
        s_commit = jnp.where(rlen_scalar > 0, s_init * glr_h + delta_sr, s_init)
        rec_out_commit[h_start:h_end] = pltpu.bitcast(s_commit, jnp.uint32)

        # Phase 2: verify chunk=4 directly using s_commit live in registers
        kv_h = kv_rep[h_start:h_end]
        qv_h = qv_rep[h_start:h_end]
        vv_h = v_seq[h_start:h_end]
        gfv_h = gf_v[h_start:h_end]
        glv_h = gl_v[h_start:h_end]
        gbv_h = gb_v[h_start:h_end]
        bv_h = bv_v[h_start:h_end]
        kkv_h = kk_v[h_start:h_end]
        qkv_h = qk_v[h_start:h_end]

        kq_proj = _dot(
            jnp.concat([kv_h, qv_h], axis=1), s_commit, (((2,), (1,)), ((0,), (0,)))
        )
        p_all = kq_proj[:, :chunk, :] * gfv_h
        o_all = kq_proj[:, chunk:, :] * gfv_h
        s_base = s_commit * glv_h

        v_news = []
        c_outs = []
        for t in range(chunk):
            vupd = p_all[:, t : t + 1, :]
            odec = o_all[:, t : t + 1, :]
            for j in range(t):
                vupd = vupd + kkv_h[:, t : t + 1, j : j + 1] * v_news[j]
                odec = odec + qkv_h[:, t : t + 1, j : j + 1] * v_news[j]
            v_new_t = bv_h[:, t : t + 1, :] * (vv_h[:, t : t + 1, :] - vupd)
            v_news.append(v_new_t)
            c_outs.append(odec + qkv_h[:, t : t + 1, t : t + 1] * v_new_t)
        v_scaled = jnp.concatenate(v_news, axis=1) * gbv_h
        s_end = s_base + _dot(kv_h, v_scaled, (((1,), (1,)), ((0,), (0,))))
        rec_out_end[h_start:h_end] = pltpu.bitcast(s_end, jnp.uint32)
        out_chunks.append(jnp.concatenate(c_outs, axis=1))

    return jnp.concatenate(out_chunks, axis=0).swapaxes(0, 1)


def _rec_step_per_seq(
    q_seq: jax.Array | None,  # [n_kq, chunk, d_k]
    k_seq: jax.Array,  # [n_kq, chunk, d_k]
    v_seq: jax.Array,  # [n_v, chunk, d_v]
    g_log_seq: jax.Array,  # [1, chunk, aligned_nv]
    beta_seq: jax.Array,  # [1, chunk, aligned_nv]
    rec_src: Any,  # Ref or Array of shape [n_v, d_k, d_v]
    has_init: jax.Array | None,
    rec_dst: Any | None,  # Ref of shape [n_v, d_k, d_v] or None
    gdn_cfg: config.GDNConfig,
    *,
    head_chunk: int,
    compute_out: bool,
    rlen_scalar: jax.Array | None = None,
    return_state: bool = False,
    bf16_dots: bool = False,
) -> tuple[jax.Array | None, jax.Array | None]:
    """1-pass MXU readout + VPU intra-chunk WY + MXU rank-k delta_S over one seq."""
    chunk = k_seq.shape[1]
    n_v = gdn_cfg.num_v_heads
    v_per_kq = gdn_cfg.v_per_kq_head
    assert n_v % head_chunk == 0, f"n_v ({n_v}) must be divisible by {head_chunk}"

    g_log_list = [g_log_seq[:, :1]]
    for t in range(1, chunk):
        g_log_list.append(g_log_list[-1] + g_log_seq[:, t : t + 1])
    g_cum = compute_gdn.fused_transpose_broadcast(
        jnp.concat(g_log_list, axis=1), src_dim=2, dst_dim=0
    )[:n_v]  # [n_v, chunk, 1]
    g_fwd = jnp.exp(g_cum)
    g_last = g_fwd[:, -1:, :]
    g_bwd = jnp.exp(g_cum[:, -1:, :] - g_cum)

    g_cum_t = compute_gdn.fused_transpose_broadcast(g_cum, src_dim=1, dst_dim=2)
    g_diff = g_cum - g_cum_t
    mask_dt = compute_gdn.get_mask_dtype(jnp.float32)
    ir = jax.lax.broadcasted_iota(mask_dt, g_diff.shape, 1)
    ic = jax.lax.broadcasted_iota(mask_dt, g_diff.shape, 2)
    g_map = jnp.exp(jnp.where(ir >= ic, g_diff, 0.0))  # [n_v, chunk, chunk]

    beta_v = compute_gdn.fused_transpose_broadcast(beta_seq, src_dim=2, dst_dim=0)[
        :n_v
    ]  # [n_v, chunk, 1]

    kk_mat_kq = jax.lax.dot_general(
        k_seq,
        k_seq,
        dimension_numbers=(((2,), (2,)), ((0,), (0,))),
        preferred_element_type=jnp.float32,
    )
    kk_mat = jnp.repeat(kk_mat_kq, v_per_kq, axis=0) * g_map

    k_rep = jnp.repeat(k_seq, v_per_kq, axis=0)
    if compute_out:
        assert q_seq is not None
        q_rep = jnp.repeat(q_seq, v_per_kq, axis=0)
        qk_mat_kq = jax.lax.dot_general(
            q_seq,
            k_seq,
            dimension_numbers=(((2,), (2,)), ((0,), (0,))),
            preferred_element_type=jnp.float32,
        )
        qk_mat = jnp.repeat(qk_mat_kq, v_per_kq, axis=0) * g_map
    else:
        q_rep = None
        qk_mat = None

    def _read_chunk(h_start: int, h_end: int) -> jax.Array:
        raw = (
            rec_src
            if (h_start == 0 and h_end == n_v and isinstance(rec_src, jax.Array))
            else rec_src[h_start:h_end]
        )
        val = pltpu.bitcast(raw, jnp.float32) if raw.dtype == jnp.uint32 else raw
        if has_init is not None:
            return jnp.where(has_init, val, 0.0)
        return val

    out_chunks = []
    state_chunks = []
    for h_start in range(0, n_v, head_chunk):
        h_end = h_start + head_chunk
        k_h = k_rep[h_start:h_end]
        v_h = v_seq[h_start:h_end]
        gf_h = g_fwd[h_start:h_end]
        gl_h = g_last[h_start:h_end]
        gb_h = g_bwd[h_start:h_end]
        b_h = beta_v[h_start:h_end]
        kk_h = kk_mat[h_start:h_end]

        s_init = _read_chunk(h_start, h_end)
        if compute_out:
            assert q_rep is not None and qk_mat is not None
            q_h = q_rep[h_start:h_end]
            qk_h = qk_mat[h_start:h_end]
            kq_lhs = jnp.concat([k_h, q_h], axis=1)
            kq_proj = jax.lax.dot_general(
                kq_lhs.astype(jnp.bfloat16) if bf16_dots else kq_lhs,
                s_init.astype(jnp.bfloat16) if bf16_dots else s_init,
                dimension_numbers=(((2,), (1,)), ((0,), (0,))),
                preferred_element_type=jnp.float32,
            )
            p_all = kq_proj[:, :chunk, :] * gf_h
            o_all = kq_proj[:, chunk:, :] * gf_h
        else:
            p_all = (
                jax.lax.dot_general(
                    k_h.astype(jnp.bfloat16) if bf16_dots else k_h,
                    s_init.astype(jnp.bfloat16) if bf16_dots else s_init,
                    dimension_numbers=(((2,), (1,)), ((0,), (0,))),
                    preferred_element_type=jnp.float32,
                )
                * gf_h
            )
            qk_h = None
            o_all = None

        # Decay s_init immediately when no conditional rollback is needed so
        # s_init does not stay live across the intra-chunk loop.
        s_base = s_init * gl_h if rlen_scalar is None else None

        v_news = []
        c_outs = []
        for t in range(chunk):
            vupd = p_all[:, t : t + 1, :]
            if compute_out:
                assert o_all is not None and qk_h is not None
                odec = o_all[:, t : t + 1, :]
            for j in range(t):
                vupd = vupd + kk_h[:, t : t + 1, j : j + 1] * v_news[j]
                if compute_out:
                    assert qk_h is not None
                    odec = odec + qk_h[:, t : t + 1, j : j + 1] * v_news[j]
            v_new_t = b_h[:, t : t + 1, :] * (v_h[:, t : t + 1, :] - vupd)
            v_news.append(v_new_t)
            if compute_out:
                assert qk_h is not None
                c_outs.append(odec + qk_h[:, t : t + 1, t : t + 1] * v_new_t)

        v_scaled = jnp.concatenate(v_news, axis=1) * gb_h
        s_h = (s_init * gl_h) if s_base is None else s_base
        delta_s = jax.lax.dot_general(
            k_h.astype(jnp.bfloat16) if bf16_dots else k_h,
            v_scaled.astype(jnp.bfloat16) if bf16_dots else v_scaled,
            dimension_numbers=(((1,), (1,)), ((0,), (0,))),
            preferred_element_type=jnp.float32,
        )
        s_h = s_h + delta_s

        if rlen_scalar is not None:
            s_h = jnp.where(rlen_scalar > 0, s_h, s_init)
        if rec_dst is not None:
            rec_dst[h_start:h_end] = pltpu.bitcast(s_h, jnp.uint32)
        if rec_dst is None or return_state:
            state_chunks.append(s_h)
        if compute_out:
            out_chunks.append(jnp.concatenate(c_outs, axis=1))

    out_arr = (
        jnp.concatenate(out_chunks, axis=0).swapaxes(0, 1) if compute_out else None
    )
    need_state = rec_dst is None or return_state
    if need_state:
        state_arr = (
            state_chunks[0]
            if len(state_chunks) == 1
            else jnp.concatenate(state_chunks, axis=0)
        )
    else:
        state_arr = None
    return out_arr, state_arr


def _prepare_wy_tensors(
    rlen: jax.Array,  # [T] int32
    q_large: jax.Array | None,
    k_large: jax.Array,
    v_large: jax.Array,
    b_large: jax.Array,  # [T, 1, 4, aligned_nv]
    a_large: jax.Array,  # [T, 1, 4, aligned_nv]
    a_log: jax.Array,
    dt_bias: jax.Array,
    gdn_cfg: config.GDNConfig,
) -> tuple[jax.Array | None, jax.Array, jax.Array, jax.Array, jax.Array]:
    tile = rlen.shape[0]
    iota = jax.lax.broadcasted_iota(jnp.int32, (tile, 1, gdn_cfg.chunk_size, 1), 2)
    mask = iota < rlen.reshape(-1, 1, 1, 1)

    if q_large is not None:
        q_large = compute_gdn.l2_norm(jnp.where(mask, q_large, 0.0)) * (
            gdn_cfg.kq_head_dim**-0.5
        )
    k_large = compute_gdn.l2_norm(jnp.where(mask, k_large, 0.0))
    v_large = jnp.where(mask, v_large, 0.0)

    a_log_b = a_log.reshape(1, 1, 1, -1)
    dt_bias_b = dt_bias.reshape(1, 1, 1, -1)
    beta = jnp.where(mask, jax.nn.sigmoid(b_large), 0.0)
    g_log = jnp.where(
        mask, -jnp.exp(a_log_b) * jax.nn.softplus(a_large + dt_bias_b), 0.0
    )
    return q_large, k_large, v_large, g_log, beta


def _prepare_replay_inputs(
    prev_conv: jax.Array,  # [T, 3, 1, dim]
    replay_in: jax.Array,  # [T, 1, rep_u32_groups, 8, 128] u32
    rlen: jax.Array,  # [T] int32 in {0,1,2,3}
    conv_weight: jax.Array,  # [4, 1, dim]
    conv_bias: jax.Array | None,
    a_log: jax.Array,
    dt_bias: jax.Array,
    qkv_vmem_ref: jax.Ref,
    gdn_cfg: config.GDNConfig,
    cfg: DeferredReplayConfig,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Compute (C_prev, k_r, v_r, g_log_r, beta_r) skipping replay Q."""
    tile = rlen.shape[0]
    rep_qkv, rep_b, rep_a = _unpack_replay(replay_in, cfg)
    lhs_hist = jnp.concatenate([prev_conv, rep_qkv], axis=1)  # [T, 6, 1, dim]

    rlen_4 = rlen.reshape(-1, 1, 1, 1)
    c_prev = lhs_hist[:, 0:3]
    for r in range(1, cfg.num_spec_tokens + 1):
        c_prev = jnp.where(
            rlen_4 == r, lhs_hist[:, r : r + cfg.prev_kernel_size], c_prev
        )

    k_offset = cfg.num_kq_heads * cfg.kq_head_dim
    # Skip replay Q columns [0:k_offset] cleanly inside conv1d & VMEM loads.
    cw_kv = conv_weight[..., k_offset:]
    cb_kv = conv_bias[k_offset:] if conv_bias is not None else None
    rep_kv_silu = _run_conv1d_window(
        lhs_hist[..., k_offset:], cw_kv, cb_kv, cfg.num_spec_tokens, cfg.kernel_size
    )

    # Both WY and streamed-rec replay write [k_offset:] and load K+V (no Q).
    pad_kv = jnp.concatenate(
        [
            rep_kv_silu,
            jnp.zeros((tile, 1, 1, cfg.dim_size - k_offset), jnp.float32),
        ],
        axis=1,
    )
    qkv_vmem_ref[..., k_offset:] = pad_kv
    kq_lanes = cfg.num_kq_heads * (cfg.kq_head_dim // cfg.num_lanes)
    k_l = jnp.stack(
        [
            vmem_ldst.load_strided_heads(
                qkv_vmem_ref.at[idx], cfg.num_kq_heads, cfg.kq_head_dim, kq_lanes
            )
            for idx in range(tile)
        ],
        axis=0,
    )
    v_l = jnp.stack(
        [
            vmem_ldst.load_strided_heads(
                qkv_vmem_ref.at[idx], cfg.num_v_heads, cfg.v_head_dim, 2 * kq_lanes
            )
            for idx in range(tile)
        ],
        axis=0,
    )
    pad_b = jnp.concatenate(
        [rep_b, jnp.zeros((tile, 1, 1, cfg.aligned_num_v_heads), jnp.float32)],
        axis=1,
    )[:, None, :, 0, :]
    pad_a = jnp.concatenate(
        [rep_a, jnp.zeros((tile, 1, 1, cfg.aligned_num_v_heads), jnp.float32)],
        axis=1,
    )[:, None, :, 0, :]
    _, k_l, v_l, g_log_r, beta_r = _prepare_wy_tensors(
        rlen, None, k_l, v_l, pad_b, pad_a, a_log, dt_bias, gdn_cfg
    )
    return c_prev, k_l, v_l, g_log_r, beta_r


def _resolve_replay(
    prev_conv: jax.Array,  # [T, 3, 1, dim]
    replay_in: jax.Array,  # [T, 1, rep_u32_groups, 8, 128] u32
    rlen: jax.Array,  # [T] int32 in {0,1,2,3}
    conv_weight: jax.Array,  # [4, 1, dim]
    conv_bias: jax.Array | None,
    a_log: jax.Array,
    dt_bias: jax.Array,
    qkv_vmem_ref: jax.Ref,
    gdn_cfg: config.GDNConfig,
    cfg: DeferredReplayConfig,
    rec_in_ref: jax.Ref | None = None,
    rec_out_ref: jax.Ref | None = None,
    tables: BucketTables | None = None,
    p_id: jax.Array | None = None,
    prev_ssm: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array | None]:
    """Compute (C_prev [T, 3, 1, dim], S_prev [T, n_v, d_k, d_v]) skipping replay Q."""
    tile = rlen.shape[0]
    c_prev, k_l, v_l, g_log_r, beta_r = _prepare_replay_inputs(
        prev_conv=prev_conv,
        replay_in=replay_in,
        rlen=rlen,
        conv_weight=conv_weight,
        conv_bias=conv_bias,
        a_log=a_log,
        dt_bias=dt_bias,
        qkv_vmem_ref=qkv_vmem_ref,
        gdn_cfg=gdn_cfg,
        cfg=cfg,
    )
    s_prev_list = []
    if cfg.mode == "rec":
        k_toks = cfg.num_spec_tokens
        for idx in range(tile):
            if prev_ssm is not None:
                rec_src = prev_ssm[idx]
                has_init_idx = None
            else:
                assert (
                    rec_in_ref is not None and tables is not None and p_id is not None
                )
                rec_src = rec_in_ref.at[idx, 0]
                has_init_idx = tables.p_id_to_has_init[p_id, idx]
            rec_dst = rec_out_ref.at[idx, 0] if rec_out_ref is not None else None
            _, sp = _rec_step_per_seq(
                None,
                k_l[idx, :, :k_toks],
                v_l[idx, :, :k_toks],
                g_log_r[idx, :, :k_toks],
                beta_r[idx, :, :k_toks],
                rec_src,
                has_init_idx,
                rec_dst,
                gdn_cfg,
                head_chunk=cfg.rec_head_chunk,
                compute_out=False,
                rlen_scalar=rlen[idx],
            )
            if rec_out_ref is None:
                assert sp is not None
                s_prev_list.append(sp)
        if rec_out_ref is not None:
            return c_prev, None
        return c_prev, jnp.stack(s_prev_list, axis=0)

    assert rec_in_ref is not None and tables is not None and p_id is not None
    for idx in range(tile):
        s_i = jnp.where(
            tables.p_id_to_has_init[p_id, idx],
            pltpu.bitcast(rec_in_ref[idx, 0], jnp.float32),
            0.0,
        )
        _, sp = _wy_step_per_seq(
            None,
            k_l[idx],
            v_l[idx],
            g_log_r[idx],
            beta_r[idx],
            s_i,
            gdn_cfg,
            cfg.compute_precision,
            cfg.wy_dot_dtype,
            compute_out=False,
            state_split=cfg.wy_state_split,
        )
        sp = jnp.where(rlen[idx] > 0, sp, s_i)
        if rec_out_ref is not None:
            rec_out_ref[idx, 0] = pltpu.bitcast(sp, jnp.uint32)
        else:
            s_prev_list.append(sp)
    if rec_out_ref is not None:
        return c_prev, None
    return c_prev, jnp.stack(s_prev_list, axis=0)


def _pad_a_log_dt_bias(weights_ref: memory_ref.WeightRefs, cfg: DeferredReplayConfig):
    pad = cfg.aligned_num_v_heads - cfg.num_v_heads
    a_log = jnp.pad(weights_ref.gdn.a_log[...], ((0, pad)))
    dt_bias = jnp.pad(weights_ref.gdn.dt_bias[...], ((0, pad)))
    conv_w = weights_ref.conv.weight[...].astype(jnp.float32)
    conv_b = (
        weights_ref.conv.bias[...].astype(jnp.float32)
        if weights_ref.conv.bias is not None
        else None
    )
    return a_log, dt_bias, conv_w, conv_b


def _load_masked_conv(
    tables: BucketTables, p_id: jax.Array, conv_in_ref: jax.Ref, tile: int
) -> jax.Array:
    return jnp.stack(
        [
            jnp.where(
                tables.p_id_to_has_init[p_id, idx],
                conv_in_ref[idx, 0].astype(jnp.float32),
                0.0,
            )
            for idx in range(tile)
        ],
        axis=0,
    )


def _run_deferred_window(
    conv_silu: jax.Array,
    qkv_ref,
    b_ref,
    a_ref,
    out_ref,
    rec_out_ref,
    a_log: jax.Array,
    dt_bias: jax.Array,
    cfg: DeferredReplayConfig,
    gdn_cfg: config.GDNConfig,
    *,
    tile: int,
    end_slot: int,
    rec_in_ref=None,
    tables: BucketTables | None = None,
    p_id: jax.Array | None = None,
):
    r_full = jnp.full((tile,), cfg.window_size, dtype=jnp.int32)
    q_l, k_l, v_l, b_l, a_l = vmem_ldst.load_activation_as_large(
        qkv_vreg=conv_silu,
        qkv_vmem_ref=qkv_ref,
        b_vmem_ref=b_ref,
        a_vmem_ref=a_ref,
        cfgs=gdn_cfg,
    )
    q_l, k_l, v_l, g_log, beta = _prepare_wy_tensors(
        r_full, q_l, k_l, v_l, b_l, a_l, a_log, dt_bias, gdn_cfg
    )
    outs = []
    # Stream 1 seq (and rec head chunks) in VREGs to eliminate VMEM state spills.
    for idx in range(tile):
        if cfg.mode == "rec":
            if rec_in_ref is not None:
                assert tables is not None and p_id is not None
                rec_src = rec_in_ref.at[idx, 0]
                has_init_idx = tables.p_id_to_has_init[p_id, idx]
            else:
                rec_src = rec_out_ref.at[idx, 0]
                has_init_idx = None
            o_i, _ = _rec_step_per_seq(
                q_l[idx],
                k_l[idx],
                v_l[idx],
                g_log[idx],
                beta[idx],
                rec_src,
                has_init_idx,
                rec_out_ref.at[idx, end_slot],
                gdn_cfg,
                head_chunk=cfg.rec_head_chunk,
                compute_out=True,
                bf16_dots=cfg.bf16_dots,
            )
            assert o_i is not None
            outs.append(o_i)
        else:
            if rec_in_ref is not None:
                assert tables is not None and p_id is not None
                sp_i = jnp.where(
                    tables.p_id_to_has_init[p_id, idx],
                    pltpu.bitcast(rec_in_ref[idx, 0], jnp.float32),
                    0.0,
                )
            else:
                sp_i = pltpu.bitcast(rec_out_ref[idx, 0], jnp.float32)
            o_i, se_i = _wy_step_per_seq(
                q_l[idx],
                k_l[idx],
                v_l[idx],
                g_log[idx],
                beta[idx],
                sp_i,
                gdn_cfg,
                cfg.compute_precision,
                cfg.wy_dot_dtype,
                compute_out=True,
                state_split=cfg.wy_state_split,
            )
            assert o_i is not None
            rec_out_ref[idx, end_slot] = pltpu.bitcast(se_i, jnp.uint32)
            outs.append(o_i.swapaxes(0, 1))
    out_ref[...] = jnp.stack(outs, axis=0).astype(out_ref.dtype)


def _extract_2d_act_window(
    in_ref: jax.Ref,  # [tile, in_act_rows, cols] act_out_dtype
    tables: BucketTables,
    p_id: jax.Array,
    tile: int,
    window_size: int,
    row_align: int,
    in_slab: bool = False,
) -> jax.Array:  # [tile, window_size, 1, cols] float32
    cols = in_ref.shape[-1]
    iota_w = jax.lax.broadcasted_iota(jnp.int32, (window_size, cols), 0)
    need = (row_align - 1) + window_size
    slab_v = in_ref[0] if in_slab else None
    slab_base = tables.p_id_to_slab_base[p_id, 0] if in_slab else 0
    rows = []
    for idx in range(tile):
        r_base = tables.p_id_to_r_base[p_id, idx]
        r_size = tables.p_id_to_r_size[p_id, idx]
        if in_slab:
            assert slab_v is not None
            off = r_base - slab_base
            hi_end = slab_v.shape[0]
            hi = slab_v[row_align:hi_end]
            pad_n = need - row_align
            hi_pad = (
                jnp.concatenate([hi, slab_v[hi_end - pad_n : hi_end]], axis=0)
                if pad_n > 0
                else hi[:need]
            )
            cur = jnp.where((off & row_align) != 0, hi_pad, slab_v[:need])
        else:
            off = r_base - (r_base // row_align) * row_align
            cur = in_ref[idx][:need]
        span = need
        bit = row_align >> 1
        while bit >= 1:
            next_len = span - bit
            cur = jnp.where((off & bit) != 0, cur[bit : bit + next_len], cur[:next_len])
            span = next_len
            bit >>= 1
        cur = cur.astype(jnp.float32)
        cur = jnp.where(iota_w < r_size, cur, 0.0)
        rows.append(cur.reshape(window_size, 1, cols))
    return jnp.stack(rows, axis=0)


def _load_2d_act_scratches(
    qkv_ref: jax.Ref,
    ba_ref: jax.Ref,
    tables: BucketTables,
    p_id: jax.Array,
    tile: int,
    window_size: int,
    aligned_nv: int,
    qkv_scratch_ref: jax.Ref,
    b_scratch_ref: jax.Ref,
    a_scratch_ref: jax.Ref,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    ar_q = 16 if qkv_ref.dtype == jnp.bfloat16 else 8
    ar_ba = 16 if ba_ref.dtype == jnp.bfloat16 else 8
    if tile == 4 and window_size == 4:
        fp = tables.p_id_to_fast_packed[p_id, 0]

        @pl.when(fp == 1)
        def _fast_ext():
            n_rows = tile * window_size
            qkv_scratch_ref[...] = (
                qkv_ref[0, :n_rows, :]
                .astype(jnp.float32)
                .reshape(tile, window_size, 1, qkv_ref.shape[-1])
            )
            ba_f = (
                ba_ref[0, :n_rows, :]
                .astype(jnp.float32)
                .reshape(tile, window_size, 1, ba_ref.shape[-1])
            )
            b_scratch_ref[...] = ba_f[..., :aligned_nv]
            a_scratch_ref[...] = ba_f[..., aligned_nv:]

        @pl.when(fp == 2)
        def _slab_ext():
            qkv_scratch_ref[...] = _extract_2d_act_window(
                qkv_ref, tables, p_id, tile, window_size, ar_q, in_slab=True
            )
            ba_f = _extract_2d_act_window(
                ba_ref, tables, p_id, tile, window_size, ar_ba, in_slab=True
            )
            b_scratch_ref[...] = ba_f[..., :aligned_nv]
            a_scratch_ref[...] = ba_f[..., aligned_nv:]

        @pl.when(fp == 0)
        def _slow_ext():
            qkv_scratch_ref[...] = _extract_2d_act_window(
                qkv_ref, tables, p_id, tile, window_size, ar_q, in_slab=False
            )
            ba_f = _extract_2d_act_window(
                ba_ref, tables, p_id, tile, window_size, ar_ba, in_slab=False
            )
            b_scratch_ref[...] = ba_f[..., :aligned_nv]
            a_scratch_ref[...] = ba_f[..., aligned_nv:]

        return qkv_scratch_ref[...], b_scratch_ref[...], a_scratch_ref[...]

    q_c = _extract_2d_act_window(qkv_ref, tables, p_id, tile, window_size, ar_q)
    ba_c = _extract_2d_act_window(ba_ref, tables, p_id, tile, window_size, ar_ba)
    b_c = ba_c[..., :aligned_nv]
    a_c = ba_c[..., aligned_nv:]
    b_scratch_ref[...] = b_c
    a_scratch_ref[...] = a_c
    return q_c, b_c, a_c


def _acc_inner_kernel(
    qkv_ref,
    ba_ref,
    conv_in_ref,
    rec_in_ref,
    out_ref,
    conv_out_ref,
    rec_out_ref,
    replay_out_ref,
    tables: BucketTables,
    weights_ref: memory_ref.WeightRefs,
    qkv_scratch_ref,
    b_scratch_ref,
    a_scratch_ref,
    *,
    cfg: DeferredReplayConfig,
    gdn_cfg: config.GDNConfig,
):
    p_id = pl.program_id(0)
    tile = cfg.acc_tile_size
    prev_conv = _load_masked_conv(tables, p_id, conv_in_ref, tile)
    qkv_curr, b_curr, a_curr = _load_2d_act_scratches(
        qkv_ref,
        ba_ref,
        tables,
        p_id,
        tile,
        cfg.window_size,
        cfg.aligned_num_v_heads,
        qkv_scratch_ref,
        b_scratch_ref,
        a_scratch_ref,
    )
    replay_out_ref[...] = _pack_replay(qkv_curr, b_curr, a_curr, cfg)

    a_log, dt_bias, conv_w, conv_b = _pad_a_log_dt_bias(weights_ref, cfg)
    conv_silu = _run_conv1d_window(
        jnp.concatenate([prev_conv, qkv_curr], axis=1),
        conv_w,
        conv_b,
        cfg.window_size,
        cfg.kernel_size,
    )
    conv_out_ref[...] = qkv_curr[:, 1 : 1 + cfg.prev_kernel_size][:, None]
    _run_deferred_window(
        conv_silu,
        qkv_scratch_ref,
        b_scratch_ref,
        a_scratch_ref,
        out_ref,
        rec_out_ref,
        a_log,
        dt_bias,
        cfg,
        gdn_cfg,
        tile=tile,
        end_slot=0,
        rec_in_ref=rec_in_ref,
        tables=tables,
        p_id=p_id,
    )


def _run_replay_and_verify_fused(
    *,
    prev_conv: jax.Array,
    qkv_curr: jax.Array,
    replay_in: jax.Array,
    rlen: jax.Array,
    conv_w: jax.Array,
    conv_b: jax.Array | None,
    a_log: jax.Array,
    dt_bias: jax.Array,
    qkv_scratch_ref: jax.Ref,
    b_scratch_ref: jax.Ref,
    a_scratch_ref: jax.Ref,
    out_ref: jax.Ref,
    conv_out_ref: jax.Ref,
    rec_in_ref: jax.Ref,
    rec_out_ref: jax.Ref,
    tables: BucketTables,
    p_id: jax.Array,
    cfg: DeferredReplayConfig,
    gdn_cfg: config.GDNConfig,
    tile: int,
):
    """Run replay + verify keeping s_commit live in VREGs (zero VMEM reload)."""
    c_prev, k_r, v_r, g_log_r, beta_r = _prepare_replay_inputs(
        prev_conv=prev_conv,
        replay_in=replay_in,
        rlen=rlen,
        conv_weight=conv_w,
        conv_bias=conv_b,
        a_log=a_log,
        dt_bias=dt_bias,
        qkv_vmem_ref=qkv_scratch_ref,
        gdn_cfg=gdn_cfg,
        cfg=cfg,
    )
    conv_silu = _run_conv1d_window(
        jnp.concatenate([c_prev, qkv_curr], axis=1),
        conv_w,
        conv_b,
        cfg.window_size,
        cfg.kernel_size,
    )
    c_end = qkv_curr[:, 1 : 1 + cfg.prev_kernel_size]
    conv_out_ref[...] = jnp.stack([c_prev, c_end], axis=1)

    r_full = jnp.full((tile,), cfg.window_size, dtype=jnp.int32)
    q_l, k_l, v_l, b_l, a_l = vmem_ldst.load_activation_as_large(
        qkv_vreg=conv_silu,
        qkv_vmem_ref=qkv_scratch_ref,
        b_vmem_ref=b_scratch_ref,
        a_vmem_ref=a_scratch_ref,
        cfgs=gdn_cfg,
    )
    q_l, k_l, v_l, g_log, beta = _prepare_wy_tensors(
        r_full, q_l, k_l, v_l, b_l, a_l, a_log, dt_bias, gdn_cfg
    )

    outs = []
    k_toks = cfg.num_spec_tokens
    for idx in range(tile):
        has_init_idx = tables.p_id_to_has_init[p_id, idx]
        if cfg.mode == "rec":
            o_i = _fused_replay_and_verify_rec_per_seq(
                q_l[idx],
                k_r[idx, :, :k_toks],
                v_r[idx, :, :k_toks],
                g_log_r[idx, :, :k_toks],
                beta_r[idx, :, :k_toks],
                k_l[idx],
                v_l[idx],
                g_log[idx],
                beta[idx],
                rec_in_ref.at[idx, 0],
                has_init_idx,
                rec_out_ref.at[idx, 0],
                rec_out_ref.at[idx, 1],
                rlen[idx],
                gdn_cfg,
                head_chunk=cfg.rej_head_chunk,
                bf16_dots=cfg.bf16_dots,
            )
            outs.append(o_i)
        else:
            s_i = jnp.where(
                has_init_idx,
                pltpu.bitcast(rec_in_ref[idx, 0], jnp.float32),
                0.0,
            )
            _, sp = _wy_step_per_seq(
                None,
                k_r[idx],
                v_r[idx],
                g_log_r[idx],
                beta_r[idx],
                s_i,
                gdn_cfg,
                cfg.compute_precision,
                cfg.wy_dot_dtype,
                compute_out=False,
                state_split=cfg.wy_state_split,
            )
            s_commit = jnp.where(rlen[idx] > 0, sp, s_i)
            rec_out_ref[idx, 0] = pltpu.bitcast(s_commit, jnp.uint32)
            o_i, se_i = _wy_step_per_seq(
                q_l[idx],
                k_l[idx],
                v_l[idx],
                g_log[idx],
                beta[idx],
                s_commit,
                gdn_cfg,
                cfg.compute_precision,
                cfg.wy_dot_dtype,
                compute_out=True,
                state_split=cfg.wy_state_split,
            )
            assert o_i is not None
            rec_out_ref[idx, 1] = pltpu.bitcast(se_i, jnp.uint32)
            outs.append(o_i.swapaxes(0, 1))
    out_ref[...] = jnp.stack(outs, axis=0).astype(out_ref.dtype)


def _rej_inner_kernel(
    qkv_ref,
    ba_ref,
    conv_in_ref,
    rec_in_ref,
    replay_in_ref,
    out_ref,
    conv_out_ref,
    rec_out_ref,
    replay_out_ref,
    tables: BucketTables,
    weights_ref: memory_ref.WeightRefs,
    qkv_scratch_ref,
    b_scratch_ref,
    a_scratch_ref,
    *,
    cfg: DeferredReplayConfig,
    gdn_cfg: config.GDNConfig,
):
    p_id = pl.program_id(0)
    tile = cfg.rej_tile_size
    prev_conv = _load_masked_conv(tables, p_id, conv_in_ref, tile)
    rlen = jnp.stack([tables.p_id_to_rlen[p_id, idx] for idx in range(tile)], axis=0)

    qkv_curr, b_curr, a_curr = _load_2d_act_scratches(
        qkv_ref,
        ba_ref,
        tables,
        p_id,
        tile,
        cfg.window_size,
        cfg.aligned_num_v_heads,
        qkv_scratch_ref,
        b_scratch_ref,
        a_scratch_ref,
    )
    replay_out_ref[...] = _pack_replay(qkv_curr, b_curr, a_curr, cfg)

    a_log, dt_bias, conv_w, conv_b = _pad_a_log_dt_bias(weights_ref, cfg)
    _run_replay_and_verify_fused(
        prev_conv=prev_conv,
        qkv_curr=qkv_curr,
        replay_in=replay_in_ref[...],
        rlen=rlen,
        conv_w=conv_w,
        conv_b=conv_b,
        a_log=a_log,
        dt_bias=dt_bias,
        qkv_scratch_ref=qkv_scratch_ref,
        b_scratch_ref=b_scratch_ref,
        a_scratch_ref=a_scratch_ref,
        out_ref=out_ref,
        conv_out_ref=conv_out_ref,
        rec_in_ref=rec_in_ref,
        rec_out_ref=rec_out_ref,
        tables=tables,
        p_id=p_id,
        cfg=cfg,
        gdn_cfg=gdn_cfg,
        tile=tile,
    )


def _spec_inner_body(
    p_id: jax.Array,
    qkv_ref,
    ba_ref,
    conv_in_ref,
    rec_in_ref,
    replay_in_ref,
    out_ref,
    conv_out_ref,
    rec_out_ref,
    replay_out_ref,
    tables: BucketTables,
    weights_ref: memory_ref.WeightRefs,
    qkv_scratch_ref,
    b_scratch_ref,
    a_scratch_ref,
    *,
    cfg: DeferredReplayConfig,
    gdn_cfg: config.GDNConfig,
    start_replay_dma_fn=None,
):
    tile = cfg.spec_tile_size
    prev_conv = _load_masked_conv(tables, p_id, conv_in_ref, tile)
    rlen = jnp.stack([tables.p_id_to_rlen[p_id, idx] for idx in range(tile)], axis=0)

    qkv_curr, b_curr, a_curr = _load_2d_act_scratches(
        qkv_ref,
        ba_ref,
        tables,
        p_id,
        tile,
        cfg.window_size,
        cfg.aligned_num_v_heads,
        qkv_scratch_ref,
        b_scratch_ref,
        a_scratch_ref,
    )
    replay_out_ref[...] = _pack_replay(qkv_curr, b_curr, a_curr, cfg)
    if start_replay_dma_fn is not None:
        start_replay_dma_fn(p_id)

    a_log, dt_bias, conv_w, conv_b = _pad_a_log_dt_bias(weights_ref, cfg)
    has_replay = tables.p_id_to_has_replay[p_id, 0] > 0

    @pl.when(has_replay)
    def _do_replay():
        _run_replay_and_verify_fused(
            prev_conv=prev_conv,
            qkv_curr=qkv_curr,
            replay_in=replay_in_ref[...],
            rlen=rlen,
            conv_w=conv_w,
            conv_b=conv_b,
            a_log=a_log,
            dt_bias=dt_bias,
            qkv_scratch_ref=qkv_scratch_ref,
            b_scratch_ref=b_scratch_ref,
            a_scratch_ref=a_scratch_ref,
            out_ref=out_ref,
            conv_out_ref=conv_out_ref,
            rec_in_ref=rec_in_ref,
            rec_out_ref=rec_out_ref,
            tables=tables,
            p_id=p_id,
            cfg=cfg,
            gdn_cfg=gdn_cfg,
            tile=tile,
        )

    @pl.when(~has_replay)
    def _skip_replay():
        c_end = qkv_curr[:, 1 : 1 + cfg.prev_kernel_size]
        conv_out_ref[...] = jnp.stack([prev_conv, c_end], axis=1)
        for idx in range(tile):
            commit_slot = tables.p_id_to_commit_slot[p_id, idx]

            @pl.when(commit_slot > 0)
            def _write_commit_state(idx=idx):
                sp_i = jnp.where(
                    tables.p_id_to_has_init[p_id, idx],
                    pltpu.bitcast(rec_in_ref[idx, 0], jnp.float32),
                    0.0,
                )
                rec_out_ref[idx, 0] = pltpu.bitcast(sp_i, jnp.uint32)

        conv_silu = _run_conv1d_window(
            jnp.concatenate([prev_conv, qkv_curr], axis=1),
            conv_w,
            conv_b,
            cfg.window_size,
            cfg.kernel_size,
        )
        _run_deferred_window(
            conv_silu,
            qkv_scratch_ref,
            b_scratch_ref,
            a_scratch_ref,
            out_ref,
            rec_out_ref,
            a_log,
            dt_bias,
            cfg,
            gdn_cfg,
            tile=tile,
            end_slot=1,
            rec_in_ref=rec_in_ref,
            tables=tables,
            p_id=p_id,
        )


def _spec_inner_kernel(
    qkv_ref,
    ba_ref,
    conv_in_ref,
    rec_in_ref,
    replay_in_ref,
    out_ref,
    conv_out_ref,
    rec_out_ref,
    replay_out_ref,
    tables: BucketTables,
    weights_ref: memory_ref.WeightRefs,
    qkv_scratch_ref,
    b_scratch_ref,
    a_scratch_ref,
    *,
    cfg: DeferredReplayConfig,
    gdn_cfg: config.GDNConfig,
):
    _spec_inner_body(
        pl.program_id(0),
        qkv_ref,
        ba_ref,
        conv_in_ref,
        rec_in_ref,
        replay_in_ref,
        out_ref,
        conv_out_ref,
        rec_out_ref,
        replay_out_ref,
        tables,
        weights_ref,
        qkv_scratch_ref,
        b_scratch_ref,
        a_scratch_ref,
        cfg=cfg,
        gdn_cfg=gdn_cfg,
    )


def _mat_inner_kernel(
    qkv_ref,
    ba_ref,
    conv_in_ref,
    rec_in_ref,
    replay_in_ref,
    out_ref,
    conv_out_ref,
    rec_out_ref,
    tables: BucketTables,
    weights_ref: memory_ref.WeightRefs,
    qkv_scratch_ref,
    b_scratch_ref,
    a_scratch_ref,
    *,
    cfg: DeferredReplayConfig,
    gdn_cfg: config.GDNConfig,
):
    p_id = pl.program_id(0)
    tile = cfg.mat_tile_size  # 1
    prev_conv = _load_masked_conv(tables, p_id, conv_in_ref, tile)
    prev_ssm = jnp.stack(
        [
            jnp.where(
                tables.p_id_to_has_init[p_id, idx],
                pltpu.bitcast(rec_in_ref[idx, 0], jnp.float32),
                0.0,
            )
            for idx in range(tile)
        ],
        axis=0,
    )
    rlen = jnp.stack([tables.p_id_to_rlen[p_id, idx] for idx in range(tile)], axis=0)
    r_size = jnp.stack(
        [tables.p_id_to_r_size[p_id, idx] for idx in range(tile)], axis=0
    )

    qkv_curr = _extract_2d_act_window(
        qkv_ref,
        tables,
        p_id,
        tile,
        cfg.window_size,
        16 if qkv_ref.dtype == jnp.bfloat16 else 8,
    )
    ba_curr = _extract_2d_act_window(
        ba_ref,
        tables,
        p_id,
        tile,
        cfg.window_size,
        16 if ba_ref.dtype == jnp.bfloat16 else 8,
    )
    b_scratch_ref[...] = ba_curr[..., : cfg.aligned_num_v_heads]
    a_scratch_ref[...] = ba_curr[..., cfg.aligned_num_v_heads :]
    a_log, dt_bias, conv_w, conv_b = _pad_a_log_dt_bias(weights_ref, cfg)
    c_prev, s_prev = _resolve_replay(
        prev_conv=prev_conv,
        replay_in=replay_in_ref[...],
        rlen=rlen,
        conv_weight=conv_w,
        conv_bias=conv_b,
        a_log=a_log,
        dt_bias=dt_bias,
        qkv_vmem_ref=qkv_scratch_ref,
        gdn_cfg=gdn_cfg,
        cfg=cfg,
        rec_in_ref=rec_in_ref,
        tables=tables,
        p_id=p_id,
        prev_ssm=prev_ssm,
    )
    assert s_prev is not None

    lhs_curr = jnp.concatenate([c_prev, qkv_curr], axis=1)
    qkv_silu_u, conv_ckpts = compute_conv1d.causal_conv1d(
        real_sizes=r_size,
        lhs=lhs_curr,
        conv_weight=conv_w,
        conv_bias=conv_b,
        cfg=gdn_cfg,
    )
    conv_silu = jax.nn.silu(qkv_silu_u)
    conv_out_ref[...] = conv_ckpts

    q_c, k_c, v_c, b_c, a_c = vmem_ldst.load_activation_as_compact(
        qkv_vreg=conv_silu,
        qkv_vmem_ref=qkv_scratch_ref,
        b_vmem_ref=b_scratch_ref,
        a_vmem_ref=a_scratch_ref,
        cfgs=gdn_cfg,
    )
    out, new_rec_ckpts = compute_gdn.recurrent_gdn(
        real_sizes=r_size,
        q_compact=q_c,
        k_compact=k_c,
        v_compact=v_c,
        b_compact=b_c,
        a_compact=a_c,
        state_prev=s_prev,
        a_log=a_log,
        dt_bias=dt_bias,
        cfg=gdn_cfg,
    )
    assert new_rec_ckpts is not None
    out_ref[...] = out.astype(out_ref.dtype)
    rec_out_ref[...] = pltpu.bitcast(new_rec_ckpts, jnp.uint32)


def _outer_fused_kernel(
    tables: tuple[BucketTables, ...],
    qkv_ref,
    ba_ref,
    states_ref,
    _,
    weights_ref: memory_ref.WeightRefs,
    out_ref,
    states_out_ref,
    *,
    cfg: DeferredReplayConfig,
):
    del states_out_ref
    if cfg.is_shared:
        conv_in_hbm = rec_in_hbm = states_ref
    else:
        conv_in_hbm, rec_in_hbm = states_ref

    conv_shape = (cfg.prev_kernel_size, 1, cfg.dim_size)
    rec_shape = (cfg.num_v_heads, cfg.kq_head_dim, cfg.v_head_dim)
    replay_shape = (1, cfg.replay_u32_groups, cfg.num_sublanes, cfg.num_lanes)

    def _run_bucket(
        bucket_tables: BucketTables,
        tile: int,
        bc: int,
        body_fn,
        *,
        has_replay_in: bool,
        conv_out_slots: int,
        rec_out_slots: int,
        out_kind: str,
        has_replay_out: bool,
    ):
        gdn_cfg = cfg.to_gdn_config(tile)

        def _bs(shape):
            return pl.BlockSpec(
                shape,
                memory_space=pltpu.VMEM,
                index_map=lambda i: (i,),
                pipeline_mode=pl.Buffered(buffer_count=bc, use_lookahead=False),
            )

        act_row_align = 16 if cfg.act_out_dtype == jnp.bfloat16 else 8
        in_act_rows = (
            (act_row_align - 1 + cfg.window_size + act_row_align - 1) // act_row_align
        ) * act_row_align
        qkv_s = _bs((tile, in_act_rows, cfg.dim_size))
        ba_s = _bs((tile, in_act_rows, 2 * cfg.aligned_num_v_heads))
        out_s = _bs((tile, cfg.window_size, cfg.num_v_heads, cfg.v_head_dim))
        ci_s = _bs((tile, 1, *conv_shape))
        ri_s = _bs((tile, 1, *rec_shape))
        rpi_s = _bs((tile, *replay_shape))
        co_s = _bs((tile, conv_out_slots, *conv_shape))
        ro_s = _bs((tile, rec_out_slots, *rec_shape))
        rpo_s = _bs((tile, *replay_shape))

        in_allocs = [
            BucketInActRef.input(
                spec=qkv_s,
                dtype_or_type=qkv_ref,
                buffer_count=bc,
                use_lookahead=False,
                tile_size=tile,
                tables=bucket_tables,
                row_align=act_row_align,
                window_size=cfg.window_size,
            ),
            BucketInActRef.input(
                spec=ba_s,
                dtype_or_type=ba_ref,
                buffer_count=bc,
                use_lookahead=False,
                tile_size=tile,
                tables=bucket_tables,
                row_align=act_row_align,
                window_size=cfg.window_size,
            ),
            BucketStateInRef.input(
                spec=ci_s,
                dtype_or_type=jnp.float32,
                buffer_count=bc,
                use_lookahead=False,
                tile_size=tile,
                tables=bucket_tables,
                offset=cfg.conv_hbm_offset,
                is_replay=False,
                num_lanes=cfg.num_lanes,
            ),
            BucketStateInRef.input(
                spec=ri_s,
                dtype_or_type=jnp.uint32,
                buffer_count=bc,
                use_lookahead=False,
                tile_size=tile,
                tables=bucket_tables,
                offset=cfg.recurrent_hbm_offset,
                is_replay=False,
                num_lanes=cfg.num_lanes,
            ),
        ]
        in_specs = [qkv_s, ba_s, ci_s, ri_s]
        in_refs = [qkv_ref, ba_ref, conv_in_hbm, rec_in_hbm]
        if has_replay_in:
            in_allocs.append(
                BucketStateInRef.input(
                    spec=rpi_s,
                    dtype_or_type=jnp.uint32,
                    buffer_count=bc,
                    use_lookahead=False,
                    tile_size=tile,
                    tables=bucket_tables,
                    offset=cfg.recurrent_hbm_offset,
                    is_replay=True,
                    num_lanes=cfg.num_lanes,
                )
            )
            in_specs.append(rpi_s)
            in_refs.append(rec_in_hbm)

        out_allocs = [
            BucketOutActRef.output(
                spec=out_s,
                dtype_or_type=out_ref,
                buffer_count=bc,
                use_lookahead=False,
                tile_size=tile,
                tables=bucket_tables,
            ),
            BucketStateOutRef.output(
                spec=co_s,
                dtype_or_type=jnp.float32,
                buffer_count=bc,
                use_lookahead=False,
                tile_size=tile,
                tables=bucket_tables,
                offset=cfg.conv_hbm_offset,
                out_kind=out_kind,
                window_size=cfg.window_size,
                num_lanes=cfg.num_lanes,
            ),
            BucketStateOutRef.output(
                spec=ro_s,
                dtype_or_type=jnp.uint32,
                buffer_count=bc,
                use_lookahead=False,
                tile_size=tile,
                tables=bucket_tables,
                offset=cfg.recurrent_hbm_offset,
                out_kind=out_kind,
                window_size=cfg.window_size,
                num_lanes=cfg.num_lanes,
            ),
        ]
        out_specs = [out_s, co_s, ro_s]
        out_refs = [out_ref, conv_in_hbm, rec_in_hbm]
        if has_replay_out:
            out_allocs.append(
                BucketStateOutRef.output(
                    spec=rpo_s,
                    dtype_or_type=jnp.uint32,
                    buffer_count=bc,
                    use_lookahead=False,
                    tile_size=tile,
                    tables=bucket_tables,
                    offset=cfg.recurrent_hbm_offset,
                    out_kind="replay",
                    window_size=cfg.window_size,
                    num_lanes=cfg.num_lanes,
                )
            )
            out_specs.append(rpo_s)
            out_refs.append(rec_in_hbm)

        pipe = pltpu.emit_pipeline(
            body=functools.partial(body_fn, cfg=cfg, gdn_cfg=gdn_cfg),
            grid=(bucket_tables.num_tiles[...],),
            in_specs=tuple(in_specs),
            out_specs=tuple(out_specs),
        )

        qkv_scratch_spec = pltpu.VMEM(
            (tile, cfg.window_size, 1, cfg.dim_size), jnp.float32
        )
        b_scratch_spec = pltpu.VMEM(
            (tile, cfg.window_size, 1, cfg.aligned_num_v_heads), jnp.float32
        )
        a_scratch_spec = pltpu.VMEM(
            (tile, cfg.window_size, 1, cfg.aligned_num_v_heads), jnp.float32
        )

        @pl.with_scoped(
            allocations=tuple(in_allocs + out_allocs),
            qkv_scratch=qkv_scratch_spec,
            b_scratch=b_scratch_spec,
            a_scratch=a_scratch_spec,
        )
        def _exec(allocations, qkv_scratch, b_scratch, a_scratch):
            pipe(
                *in_refs,
                *out_refs,
                scratches=(
                    bucket_tables,
                    weights_ref,
                    qkv_scratch,
                    b_scratch,
                    a_scratch,
                ),
                allocations=allocations,
            )

        _exec()

    def _spec_split_bc_bytes(
        bc_in: int, bc_out: int, tile: int, in_act_rows: int
    ) -> int:
        rec_bytes = cfg.num_v_heads * cfg.kq_head_dim * cfg.v_head_dim * 4
        conv_bytes = cfg.prev_kernel_size * cfg.dim_size * 4
        rep_bytes = cfg.replay_granules * cfg.num_lanes * 4
        act_elem = jnp.dtype(cfg.act_out_dtype).itemsize
        in_act_bytes = (
            in_act_rows * (cfg.dim_size + 2 * cfg.aligned_num_v_heads) * act_elem
        )
        out_act_bytes = (
            cfg.window_size * cfg.num_v_heads * cfg.v_head_dim * act_elem
        )
        scr_bytes = (
            tile
            * cfg.window_size
            * (cfg.dim_size + 2 * cfg.aligned_num_v_heads)
            * 4
        )
        return (
            tile
            * (
                bc_in * (rec_bytes + conv_bytes + rep_bytes + in_act_bytes)
                + bc_out * (2 * rec_bytes + 2 * conv_bytes + rep_bytes + out_act_bytes)
            )
            + scr_bytes
        )

    def _run_spec_split_bc(t_spec: BucketTables, bc_in: int, bc_out: int):
        tile = cfg.spec_tile_size
        gdn_cfg = cfg.to_gdn_config(tile)
        nt = t_spec.num_tiles[...]
        act_row_align = 16 if cfg.act_out_dtype == jnp.bfloat16 else 8
        in_act_rows = (
            (act_row_align - 1 + cfg.window_size + act_row_align - 1) // act_row_align
        ) * act_row_align
        rec_granules = (
            cfg.num_v_heads * cfg.kq_head_dim * cfg.v_head_dim
        ) // cfg.num_lanes
        rec_sg_n = rec_granules // cfg.num_sublanes
        rep_sg_n = cfg.replay_granules // cfg.num_sublanes
        conv_g_n = (cfg.prev_kernel_size * cfg.dim_size) // cfg.num_lanes
        cols_qkv = cfg.dim_size
        cols_ba = 2 * cfg.aligned_num_v_heads
        use_col_slice = qkv_ref.shape[-1] > cols_qkv
        use_fast_pack_dma = tile == 4 and cfg.window_size == 4

        pg_rec = rec_in_hbm.bitcast(jnp.uint32).reshape(
            rec_in_hbm.shape[0], -1, cfg.num_sublanes, cfg.num_lanes
        )
        pg_conv_g1 = memory_ref.granule_view(
            conv_in_hbm, conv_in_hbm.shape[:1], cfg.num_lanes
        )

        @pl.with_scoped(
            ibuf_qkv=pltpu.VMEM(
                (bc_in, tile, in_act_rows, cols_qkv), cfg.act_out_dtype
            ),
            ibuf_ba=pltpu.VMEM(
                (bc_in, tile, in_act_rows, cols_ba), cfg.act_out_dtype
            ),
            ibuf_ci=pltpu.VMEM((bc_in, tile, 1, *conv_shape), jnp.float32),
            ibuf_ri=pltpu.VMEM(
                (bc_in, tile, 1, rec_sg_n, cfg.num_sublanes, cfg.num_lanes), jnp.uint32
            ),
            ibuf_rpi=pltpu.VMEM(
                (bc_in, tile, 1, rep_sg_n, cfg.num_sublanes, cfg.num_lanes), jnp.uint32
            ),
            obuf_out=pltpu.VMEM(
                (bc_out, tile, cfg.window_size, cfg.num_v_heads, cfg.v_head_dim),
                cfg.act_out_dtype,
            ),
            obuf_co=pltpu.VMEM((bc_out, tile, 2, *conv_shape), jnp.float32),
            obuf_ro=pltpu.VMEM(
                (bc_out, tile, 2, rec_sg_n, cfg.num_sublanes, cfg.num_lanes),
                jnp.uint32,
            ),
            obuf_rpo=pltpu.VMEM(
                (bc_out, tile, 1, rep_sg_n, cfg.num_sublanes, cfg.num_lanes),
                jnp.uint32,
            ),
            qkv_scr=pltpu.VMEM((tile, cfg.window_size, 1, cols_qkv), jnp.float32),
            b_scr=pltpu.VMEM(
                (tile, cfg.window_size, 1, cfg.aligned_num_v_heads), jnp.float32
            ),
            a_scr=pltpu.VMEM(
                (tile, cfg.window_size, 1, cfg.aligned_num_v_heads), jnp.float32
            ),
            s_in=pltpu.SemaphoreType.DMA((bc_in,)),
            s_out=pltpu.SemaphoreType.DMA((bc_out,)),
        )
        def _run(
            ibuf_qkv,
            ibuf_ba,
            ibuf_ci,
            ibuf_ri,
            ibuf_rpi,
            obuf_out,
            obuf_co,
            obuf_ro,
            obuf_rpo,
            qkv_scr,
            b_scr,
            a_scr,
            s_in,
            s_out,
        ):
            ibuf_ci_g1 = memory_ref.granule_view(
                ibuf_ci, ibuf_ci.shape[:3], cfg.num_lanes
            )
            obuf_co_g1 = memory_ref.granule_view(
                obuf_co, obuf_co.shape[:3], cfg.num_lanes
            )
            obuf_out_f = obuf_out.reshape(
                bc_out, tile * cfg.window_size, cfg.num_v_heads, cfg.v_head_dim
            )
            obuf_ro_f = obuf_ro.reshape(
                bc_out, tile * 2, rec_sg_n, cfg.num_sublanes, cfg.num_lanes
            )
            obuf_co_f = obuf_co.reshape(bc_out, tile * 2, *conv_shape)
            ar = act_row_align

            def _start_act_slow(sl, p_id, sem):
                for idx in range(tile):
                    rb = t_spec.p_id_to_r_base[p_id, idx]
                    ds = t_spec.p_id_to_r_size[p_id, idx]
                    rba = (rb // ar) * ar
                    dma_r = ((rb - rba + ds + ar - 1) // ar) * ar

                    @pl.when(ds > 0)
                    def _a(idx=idx, rba=rba, dma_r=dma_r):
                        qs = (
                            qkv_ref.at[pl.ds(rba, dma_r), pl.ds(0, cols_qkv)]
                            if use_col_slice
                            else qkv_ref.at[pl.ds(rba, dma_r)]
                        )
                        pltpu.make_async_copy(
                            qs, ibuf_qkv.at[sl, idx, pl.ds(0, dma_r)], sem
                        ).start()
                        pltpu.make_async_copy(
                            ba_ref.at[pl.ds(rba, dma_r)],
                            ibuf_ba.at[sl, idx, pl.ds(0, dma_r)],
                            sem,
                        ).start()

            def _wait_act_slow(sl, p_id, sem):
                for idx in range(tile):
                    rb = t_spec.p_id_to_r_base[p_id, idx]
                    ds = t_spec.p_id_to_r_size[p_id, idx]
                    rba = (rb // ar) * ar
                    dma_r = ((rb - rba + ds + ar - 1) // ar) * ar

                    @pl.when(ds > 0)
                    def _wa(idx=idx, dma_r=dma_r):
                        wq = ibuf_qkv.at[sl, idx, pl.ds(0, dma_r)]
                        pltpu.make_async_copy(wq, wq, sem).wait()
                        wb = ibuf_ba.at[sl, idx, pl.ds(0, dma_r)]
                        pltpu.make_async_copy(wb, wb, sem).wait()

            def _start_in(p_id):
                sl = p_id % bc_in
                sem = s_in.at[sl]
                if use_fast_pack_dma:
                    fp = t_spec.p_id_to_fast_packed[p_id, 0]

                    @pl.when(fp > 0)
                    def _fast_in():
                        rb_0 = (
                            jnp.where(
                                fp == 1,
                                t_spec.p_id_to_r_base[p_id, 0],
                                t_spec.p_id_to_slab_base[p_id, 0],
                            )
                            // ar
                        ) * ar
                        nr = jnp.where(
                            fp == 1,
                            tile * cfg.window_size,
                            (t_spec.p_id_to_slab_rows[p_id, 0] // ar) * ar,
                        )
                        qs = (
                            qkv_ref.at[pl.ds(rb_0, nr), pl.ds(0, cols_qkv)]
                            if use_col_slice
                            else qkv_ref.at[pl.ds(rb_0, nr)]
                        )
                        pltpu.make_async_copy(
                            qs, ibuf_qkv.at[sl, 0, pl.ds(0, nr)], sem
                        ).start()
                        pltpu.make_async_copy(
                            ba_ref.at[pl.ds(rb_0, nr)],
                            ibuf_ba.at[sl, 0, pl.ds(0, nr)],
                            sem,
                        ).start()

                    @pl.when(fp == 0)
                    def _slow_in():
                        _start_act_slow(sl, p_id, sem)
                else:
                    _start_act_slow(sl, p_id, sem)

                for idx in range(tile):
                    valid = t_spec.p_id_to_valid[p_id, idx]
                    has_init = t_spec.p_id_to_has_init[p_id, idx]
                    sr = jnp.logical_and(valid, has_init)

                    @pl.when(sr)
                    def _st(idx=idx):
                        si = t_spec.p_id_to_in_slot[p_id, idx]
                        pltpu.make_async_copy(
                            pg_rec.at[pl.ds(si, 1), pl.ds(0, rec_sg_n)],
                            ibuf_ri.at[sl, idx, pl.ds(0, 1)],
                            sem,
                        ).start()
                        pltpu.make_async_copy(
                            pg_conv_g1.at[
                                pl.ds(si, 1), pl.ds(cfg.conv_hbm_offset, conv_g_n)
                            ],
                            ibuf_ci_g1.at[sl, idx, pl.ds(0, 1)],
                            sem,
                        ).start()

                    rlen = t_spec.p_id_to_rlen[p_id, idx]

                    @pl.when(jnp.logical_and(sr, rlen > 0))
                    def _rep(idx=idx):
                        rs = t_spec.p_id_to_replay_slot[p_id, idx]
                        pltpu.make_async_copy(
                            pg_rec.at[pl.ds(rs, 1), pl.ds(0, rep_sg_n)],
                            ibuf_rpi.at[sl, idx, pl.ds(0, 1)],
                            sem,
                        ).start()

            def _wait_in(p_id):
                sl = p_id % bc_in
                sem = s_in.at[sl]
                if use_fast_pack_dma:
                    fp = t_spec.p_id_to_fast_packed[p_id, 0]

                    @pl.when(fp > 0)
                    def _fw():
                        nr = jnp.where(
                            fp == 1,
                            tile * cfg.window_size,
                            (t_spec.p_id_to_slab_rows[p_id, 0] // ar) * ar,
                        )
                        wq = ibuf_qkv.at[sl, 0, pl.ds(0, nr)]
                        pltpu.make_async_copy(wq, wq, sem).wait()
                        wb = ibuf_ba.at[sl, 0, pl.ds(0, nr)]
                        pltpu.make_async_copy(wb, wb, sem).wait()

                    @pl.when(fp == 0)
                    def _sw():
                        _wait_act_slow(sl, p_id, sem)
                else:
                    _wait_act_slow(sl, p_id, sem)

                n_st, n_rep = 0, 0
                for idx in range(tile):
                    valid = t_spec.p_id_to_valid[p_id, idx]
                    has_init = t_spec.p_id_to_has_init[p_id, idx]
                    sr = jnp.logical_and(valid, has_init)
                    n_st += jnp.where(sr, 1, 0)
                    n_rep += jnp.where(
                        jnp.logical_and(sr, t_spec.p_id_to_rlen[p_id, idx] > 0), 1, 0
                    )

                @pl.when(n_st > 0)
                def _ws():
                    wr = ibuf_ri.at[sl, pl.ds(0, n_st), 0]
                    pltpu.make_async_copy(wr, wr, sem).wait()
                    wc = ibuf_ci.at[sl, pl.ds(0, n_st), 0]
                    pltpu.make_async_copy(wc, wc, sem).wait()

                @pl.when(n_rep > 0)
                def _wr():
                    wp = ibuf_rpi.at[sl, pl.ds(0, n_rep), 0]
                    pltpu.make_async_copy(wp, wp, sem).wait()

            def _start_rep_out(p_id):
                sl = p_id % bc_out
                sem = s_out.at[sl]
                for idx in range(tile):
                    valid = t_spec.p_id_to_valid[p_id, idx]

                    @pl.when(valid)
                    def _wr(idx=idx):
                        rs = t_spec.p_id_to_replay_slot[p_id, idx]
                        pltpu.make_async_copy(
                            obuf_rpo.at[sl, pl.ds(idx, 1), 0],
                            pg_rec.at[pl.ds(rs, 1), pl.ds(0, rep_sg_n)],
                            sem,
                        ).start()

            def _start_out(p_id):
                sl = p_id % bc_out
                sem = s_out.at[sl]
                for idx in range(tile):
                    rb = t_spec.p_id_to_r_base[p_id, idx]
                    ds = t_spec.p_id_to_r_size[p_id, idx]
                    pltpu.make_async_copy(
                        obuf_out.at[sl, idx, pl.ds(0, ds)],
                        out_ref.at[pl.ds(rb, ds)],
                        sem,
                    ).start()
                    valid = t_spec.p_id_to_valid[p_id, idx]
                    cs = t_spec.p_id_to_commit_slot[p_id, idx]

                    @pl.when(jnp.logical_and(valid, cs > 0))
                    def _wc(idx=idx, cs=cs):
                        pltpu.make_async_copy(
                            obuf_ro.at[sl, pl.ds(idx, 1), 0],
                            pg_rec.at[pl.ds(cs, 1), pl.ds(0, rec_sg_n)],
                            sem,
                        ).start()
                        pltpu.make_async_copy(
                            obuf_co_g1.at[sl, pl.ds(idx, 1), 0],
                            pg_conv_g1.at[
                                pl.ds(cs, 1), pl.ds(cfg.conv_hbm_offset, conv_g_n)
                            ],
                            sem,
                        ).start()

                    es = t_spec.p_id_to_end_slot[p_id, idx]

                    @pl.when(jnp.logical_and(valid, es > 0))
                    def _we(idx=idx, es=es):
                        pltpu.make_async_copy(
                            obuf_ro.at[sl, pl.ds(idx, 1), 1],
                            pg_rec.at[pl.ds(es, 1), pl.ds(0, rec_sg_n)],
                            sem,
                        ).start()
                        pltpu.make_async_copy(
                            obuf_co_g1.at[sl, pl.ds(idx, 1), 1],
                            pg_conv_g1.at[
                                pl.ds(es, 1), pl.ds(cfg.conv_hbm_offset, conv_g_n)
                            ],
                            sem,
                        ).start()

            def _wait_out(p_id):
                sl = p_id % bc_out
                sem = s_out.at[sl]
                act_ds, n_rep, n_st = 0, 0, 0
                for idx in range(tile):
                    act_ds += t_spec.p_id_to_r_size[p_id, idx]
                    valid = t_spec.p_id_to_valid[p_id, idx]
                    n_rep += jnp.where(valid, 1, 0)
                    cs = t_spec.p_id_to_commit_slot[p_id, idx]
                    es = t_spec.p_id_to_end_slot[p_id, idx]
                    n_st += jnp.where(jnp.logical_and(valid, cs > 0), 1, 0)
                    n_st += jnp.where(jnp.logical_and(valid, es > 0), 1, 0)

                @pl.when(act_ds > 0)
                def _w0():
                    wo = obuf_out_f.at[sl, pl.ds(0, act_ds)]
                    pltpu.make_async_copy(wo, wo, sem).wait()

                @pl.when(n_rep > 0)
                def _w1():
                    wp = obuf_rpo.at[sl, pl.ds(0, n_rep), 0]
                    pltpu.make_async_copy(wp, wp, sem).wait()

                @pl.when(n_st > 0)
                def _w2():
                    wr = obuf_ro_f.at[sl, pl.ds(0, n_st)]
                    pltpu.make_async_copy(wr, wr, sem).wait()
                    wc = obuf_co_f.at[sl, pl.ds(0, n_st)]
                    pltpu.make_async_copy(wc, wc, sem).wait()

            def _prime(p, _):
                _start_in(p)
                return None

            jax.lax.fori_loop(0, jnp.minimum(bc_in - 1, nt), _prime, None)

            def _body(p_id, _):
                @pl.when(p_id + (bc_in - 1) < nt)
                def _pref():
                    _start_in(p_id + (bc_in - 1))

                _wait_in(p_id)

                @pl.when(p_id >= bc_out)
                def _drain():
                    _wait_out(p_id - bc_out)

                sli = p_id % bc_in
                slo = p_id % bc_out
                rec_in_view = ibuf_ri.at[sli].reshape(
                    tile, 1, cfg.num_v_heads, cfg.kq_head_dim, cfg.v_head_dim
                )
                rec_out_view = obuf_ro.at[slo].reshape(
                    tile, 2, cfg.num_v_heads, cfg.kq_head_dim, cfg.v_head_dim
                )
                rpi_view = ibuf_rpi[sli].reshape(
                    tile,
                    1,
                    cfg.replay_u32_groups,
                    cfg.num_sublanes,
                    cfg.num_lanes,
                )
                rpo_view = obuf_rpo.at[slo].reshape(
                    tile,
                    1,
                    cfg.replay_u32_groups,
                    cfg.num_sublanes,
                    cfg.num_lanes,
                )
                _spec_inner_body(
                    p_id,
                    ibuf_qkv.at[sli],
                    ibuf_ba.at[sli],
                    ibuf_ci.at[sli],
                    rec_in_view,
                    rpi_view,
                    obuf_out.at[slo],
                    obuf_co.at[slo],
                    rec_out_view,
                    rpo_view,
                    t_spec,
                    weights_ref,
                    qkv_scr,
                    b_scr,
                    a_scr,
                    cfg=cfg,
                    gdn_cfg=gdn_cfg,
                    start_replay_dma_fn=_start_rep_out,
                )
                _start_out(p_id)
                return None

            jax.lax.fori_loop(0, nt, _body, None)

            def _drain_tail(k, _):
                _wait_out(nt - 1 - k)
                return None

            jax.lax.fori_loop(0, jnp.minimum(bc_out, nt), _drain_tail, None)

        _run()

    if cfg.unified_spec:
        t_spec, t_mat = tables

        @pl.when(t_spec.num_tiles[...] > 0)
        def _do_spec():
            rec_granules = (
                cfg.num_v_heads * cfg.kq_head_dim * cfg.v_head_dim
            ) // cfg.num_lanes
            act_row_align = 16 if cfg.act_out_dtype == jnp.bfloat16 else 8
            in_act_rows = (
                (act_row_align - 1 + cfg.window_size + act_row_align - 1)
                // act_row_align
            ) * act_row_align
            vmem_cap = pltpu.get_tpu_info().vmem_capacity_bytes
            can_split_bc = (
                cfg.num_sublanes == 8
                and rec_granules % cfg.num_sublanes == 0
                and cfg.replay_granules % cfg.num_sublanes == 0
                and (cfg.prev_kernel_size * cfg.dim_size) % cfg.num_lanes == 0
                and cfg.spec_tile_size * cfg.window_size <= in_act_rows
            )
            bc_out_s = 1 if cfg.spec_buffer_count == 1 else 2
            bc_in_s = (
                1
                if cfg.spec_buffer_count == 1
                else (
                    3
                    if _spec_split_bc_bytes(3, 2, cfg.spec_tile_size, in_act_rows)
                    <= int(0.80 * vmem_cap)
                    else 2
                )
            )
            if (
                can_split_bc
                and _spec_split_bc_bytes(
                    bc_in_s, bc_out_s, cfg.spec_tile_size, in_act_rows
                )
                <= int(0.85 * vmem_cap)
            ):
                _run_spec_split_bc(t_spec, bc_in_s, bc_out_s)
            else:
                _run_bucket(
                    t_spec,
                    cfg.spec_tile_size,
                    cfg.spec_buffer_count,
                    _spec_inner_kernel,
                    has_replay_in=True,
                    conv_out_slots=2,
                    rec_out_slots=2,
                    out_kind="commit_and_end",
                    has_replay_out=True,
                )

    else:
        t_acc, t_rej, t_mat = tables

        @pl.when(t_acc.num_tiles[...] > 0)
        def _do_acc():
            _run_bucket(
                t_acc,
                cfg.acc_tile_size,
                2,
                _acc_inner_kernel,
                has_replay_in=False,
                conv_out_slots=1,
                rec_out_slots=1,
                out_kind="end",
                has_replay_out=True,
            )

        @pl.when(t_rej.num_tiles[...] > 0)
        def _do_rej():
            _run_bucket(
                t_rej,
                cfg.rej_tile_size,
                2,
                _rej_inner_kernel,
                has_replay_in=True,
                conv_out_slots=2,
                rec_out_slots=2,
                out_kind="commit_and_end",
                has_replay_out=True,
            )

    @pl.when(t_mat.num_tiles[...] > 0)
    def _do_mat():
        _run_bucket(
            t_mat,
            cfg.mat_tile_size,
            cfg.mat_buffer_count,
            _mat_inner_kernel,
            has_replay_in=True,
            conv_out_slots=cfg.window_size,
            rec_out_slots=cfg.window_size,
            out_kind="materialize",
            has_replay_out=False,
        )


def _select_pipe_schedule(
    *,
    num_seqs: int,
    batch_size: int,
    window_size: int,
    acc_tile_size: int,
    rej_tile_size: int,
    spec_tile_size: int | None,
    spec_buffer_count: int | None,
    unified_low_batch: bool | None,
) -> tuple[bool, int, int, int, int, int]:
    """Select 1-pipe vs 2-pipe regime using token-bounded active spec capacity."""
    max_spec_seqs = min(num_seqs, max(1, batch_size // window_size))
    unified_spec = True if unified_low_batch is None else unified_low_batch
    chosen_acc_tile = max(1, min(acc_tile_size, batch_size, max_spec_seqs))
    chosen_rej_tile = max(1, min(rej_tile_size, batch_size, max_spec_seqs))
    if spec_tile_size is None:
        chosen_spec_tile = (
            (1 if max_spec_seqs <= 8 else (2 if max_spec_seqs <= 16 else 4))
            if unified_spec
            else min(chosen_acc_tile, chosen_rej_tile)
        )
    else:
        chosen_spec_tile = spec_tile_size
    chosen_spec_tile = max(1, min(chosen_spec_tile, batch_size, max_spec_seqs))
    if spec_buffer_count is None:
        chosen_spec_bc = (
            (1 if max_spec_seqs <= chosen_spec_tile else 2) if unified_spec else 2
        )
    else:
        chosen_spec_bc = spec_buffer_count
    chosen_mat_bc = 1 if unified_spec else 2
    return (
        unified_spec,
        chosen_spec_tile,
        chosen_acc_tile,
        chosen_rej_tile,
        chosen_spec_bc,
        chosen_mat_bc,
    )


def run_spec_deferred_replay_batched(
    qkv: jax.Array,  # [batch_size, qkv_cols >= dim]
    b: jax.Array,  # [batch_size, n_v]
    a: jax.Array,  # [batch_size, n_v]
    states: jax.Array | tuple[jax.Array, jax.Array],
    conv_weight: jax.Array,  # [dim, 1, kernel_size]
    conv_bias: jax.Array | None,
    a_log: jax.Array,  # [n_v]
    dt_bias: jax.Array,  # [n_v]
    query_start_loc: jax.Array,  # [num_seqs + 1]
    state_indices: jax.Array,  # [num_seqs]
    ckpt_indices: jax.Array,  # [num_seqs, 4]
    read_offsets: jax.Array,  # [num_seqs]
    replay_meta: jax.Array,  # [num_seqs] in {0, 1, 2}
    must_materialize: jax.Array,  # [num_seqs] in {0, 1}
    seq_lens: jax.Array,  # [num_seqs]
    end_seq: jax.Array,  # () or (1,) int32
    *,
    mode: str,
    n_kq: int,
    n_v: int,
    d_k: int,
    d_v: int,
    kernel_size: int = 4,
    num_spec_tokens: int = 3,
    compute_precision: jnp.dtype = jnp.float32,
    is_shared: bool = True,
    zero_initialize_out: bool = False,
    acc_tile_size: int = 4,
    rej_tile_size: int = 4,
    spec_tile_size: int | None = None,
    spec_buffer_count: int | None = None,
    dot_precision: jax.lax.Precision = jax.lax.Precision.DEFAULT,
    unified_low_batch: bool | None = None,
    wy_state_split: bool = True,
    rec_head_chunk: int | None = None,
    rej_head_chunk: int | None = None,
    bf16_dots: bool | None = None,
) -> tuple[jax.Array | tuple[jax.Array, jax.Array], jax.Array]:
    """Run 1-phase deferred-replay GDN speculative verification across Buckets A/B/C."""
    del compute_precision, state_indices
    if mode not in ("wy", "rec"):
        raise ValueError(f"Unsupported mode {mode!r}; expected 'wy' or 'rec'")
    if num_spec_tokens != 3 or kernel_size != 4:
        raise NotImplementedError(
            f"Deferred replay requires num_spec_tokens=3, kernel_size=4; "
            f"got num_spec_tokens={num_spec_tokens}, kernel_size={kernel_size}."
        )

    batch_size, qkv_cols = qkv.shape
    dim = 2 * n_kq * d_k + n_v * d_v
    assert qkv_cols >= dim, f"qkv cols ({qkv_cols}) must be >= dim ({dim})"
    act_out_dtype = jnp.dtype(qkv.dtype)
    if act_out_dtype not in (jnp.bfloat16, jnp.float32):
        raise ValueError(
            f"Unsupported qkv dtype {act_out_dtype}; expected bfloat16 or float32."
        )
    tpu_info = pltpu.get_tpu_info()
    num_lanes = tpu_info.num_lanes
    num_sublanes = tpu_info.num_sublanes
    window_size = num_spec_tokens + 1

    qkv_rows_128, qkv_groups, ba_groups, rep_groups, rep_granules = _get_replay_layout(
        dim, n_v, num_spec_tokens, num_lanes, num_sublanes
    )
    rec_granules = (n_v * d_k * d_v) // num_lanes
    if rep_granules > rec_granules:
        raise ValueError(
            f"Replay buffer ({rep_granules} granules) exceeds state slot "
            f"({rec_granules})."
        )

    num_seqs = seq_lens.size
    (
        unified_spec,
        chosen_spec_tile,
        chosen_acc_tile,
        chosen_rej_tile,
        chosen_spec_bc,
        chosen_mat_bc,
    ) = _select_pipe_schedule(
        num_seqs=num_seqs,
        batch_size=batch_size,
        window_size=window_size,
        acc_tile_size=acc_tile_size,
        rej_tile_size=rej_tile_size,
        spec_tile_size=spec_tile_size,
        spec_buffer_count=spec_buffer_count,
        unified_low_batch=unified_low_batch,
    )

    chosen_rec_hc = (
        n_v
        if rec_head_chunk is None
        else (
            rec_head_chunk
            if n_v % rec_head_chunk == 0
            else math.gcd(n_v, rec_head_chunk)
        )
    )
    chosen_rej_hc = (
        chosen_rec_hc
        if rej_head_chunk is None
        else (
            rej_head_chunk
            if n_v % rej_head_chunk == 0
            else math.gcd(n_v, rej_head_chunk)
        )
    )
    resolved_bf16_dots = (
        (dot_precision != jax.lax.Precision.HIGHEST and act_out_dtype == jnp.bfloat16)
        if bf16_dots is None
        else bf16_dots
    )
    conv_hbm_offset = rec_granules if is_shared else 0
    cfg = DeferredReplayConfig(
        mode=mode,
        batch_size=batch_size,
        dim_size=dim,
        kernel_size=kernel_size,
        window_size=window_size,
        num_spec_tokens=num_spec_tokens,
        num_kq_heads=n_kq,
        num_v_heads=n_v,
        kq_head_dim=d_k,
        v_head_dim=d_v,
        spec_tile_size=chosen_spec_tile,
        acc_tile_size=chosen_acc_tile,
        rej_tile_size=chosen_rej_tile,
        mat_tile_size=1,
        spec_buffer_count=chosen_spec_bc,
        mat_buffer_count=chosen_mat_bc,
        unified_spec=unified_spec,
        qkv_rows_128=qkv_rows_128,
        qkv_u32_groups=qkv_groups,
        ba_u32_groups=ba_groups,
        replay_u32_groups=rep_groups,
        replay_granules=rep_granules,
        is_shared=is_shared,
        recurrent_hbm_offset=0,
        conv_hbm_offset=conv_hbm_offset,
        num_lanes=num_lanes,
        num_sublanes=num_sublanes,
        act_out_dtype=act_out_dtype,
        compute_precision=dot_precision,
        wy_state_split=wy_state_split,
        rec_head_chunk=chosen_rec_hc,
        rej_head_chunk=chosen_rej_hc,
        bf16_dots=resolved_bf16_dots,
    )

    conv_state_shape = None
    if not is_shared:
        assert isinstance(states, tuple) and len(states) == 2
        conv_state_shape = states[0].shape
        states = (states[0].reshape(-1, kernel_size - 1, 1, dim), states[1])

    # Pass raw 2-D qkv zero-copy into HBM DMA (T(16,128)(2,1) bf16 or
    # T(8,128) f32; no 3-D reshape or full-batch f32 upcast). Under the BATCHED
    # caller invariant (metadata.py: query_start_loc[0]==0 and
    # query_lens[s] <= window_size for s < end_seq), active decode rows for b/a
    # lie within [0, num_seqs * window_size).
    act_align = 16 if act_out_dtype == jnp.bfloat16 else 8
    decode_cap = min(batch_size, pl.cdiv(num_seqs * window_size, act_align) * act_align)
    qkv_in = qkv
    nv_pad = cfg.aligned_num_v_heads - n_v
    b_p = b[:decode_cap].astype(act_out_dtype)
    a_p = a[:decode_cap].astype(act_out_dtype)
    if nv_pad > 0:
        b_p = jnp.pad(b_p, ((0, 0), (0, nv_pad)))
        a_p = jnp.pad(a_p, ((0, 0), (0, nv_pad)))
    ba_in = jnp.concatenate([b_p, a_p], axis=1)

    conv_w = conv_weight.swapaxes(0, 2).astype(jnp.float32)
    conv_b = conv_bias.astype(jnp.float32) if conv_bias is not None else None
    weights = memory_ref.WeightRefs(
        conv=memory_ref.ConvWeightsRef(weight=conv_w, bias=conv_b),
        gdn=memory_ref.GDNWeightsRef(a_log=a_log, dt_bias=dt_bias),
    )

    tables = _compute_partition_tables(
        cfg=cfg,
        seq_lens=seq_lens,
        query_start_loc=query_start_loc,
        ckpt_indices=ckpt_indices,
        read_offsets=read_offsets,
        replay_meta=replay_meta,
        must_materialize=must_materialize,
        end_seq=end_seq,
    )

    smem_spec = pl.BlockSpec(memory_space=pltpu.SMEM)
    vmem_spec = pl.BlockSpec(memory_space=pltpu.VMEM)
    hbm_spec = pl.BlockSpec(memory_space=pltpu.HBM)

    in_act = (
        jnp.zeros((batch_size, n_v, d_v), dtype=act_out_dtype)
        if zero_initialize_out
        else None
    )
    out_shape = jax.ShapeDtypeStruct((batch_size, n_v, d_v), act_out_dtype)
    in_out_spec = hbm_spec if in_act is not None else None
    vmem_limit = int(0.90 * tpu_info.vmem_capacity_bytes)

    state_leaves = len(jax.tree.leaves(states))
    state_pos = len(jax.tree.leaves(tables)) + 2
    aliases = {state_pos + i: 1 + i for i in range(state_leaves)}
    if in_act is not None:
        aliases[state_pos + state_leaves] = 0

    pipe_tag = (
        f"u_s{cfg.spec_tile_size}_b{cfg.spec_buffer_count}"
        if cfg.unified_spec
        else f"a{cfg.acc_tile_size}_r{cfg.rej_tile_size}"
    )
    out_states, out = pl.pallas_call(
        functools.partial(_outer_fused_kernel, cfg=cfg),
        out_shape=(out_shape, states),
        in_specs=(
            jax.tree.map(lambda _: smem_spec, tables),
            hbm_spec,
            hbm_spec,
            jax.tree.map(lambda _: hbm_spec, states),
            in_out_spec,
            jax.tree.map(lambda _: vmem_spec, weights),
        ),
        out_specs=(hbm_spec, jax.tree.map(lambda _: hbm_spec, states)),
        input_output_aliases=aliases,
        compiler_params=pltpu.CompilerParams(
            disable_bounds_checks=True,
            vmem_limit_bytes=vmem_limit,
        ),
        name=f"spec_deferred_replay_{mode}_{pipe_tag}",
    )(tables, qkv_in, ba_in, states, in_act, weights)[::-1]

    if conv_state_shape is not None:
        out_states = (out_states[0].reshape(conv_state_shape), out_states[1])
    return out_states, out
