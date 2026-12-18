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
"""Pallas flash-attention kernels for vision encoders on TPU v6e.

- `sparse_segment_flash_attention_v6e`: packed variable-length attention with
  1024x1024 tiles and segment-ID masking. Padding uses distinct sentinels
  (`q_seg=-1`, `kv_seg=-2`) so fully padded query blocks skip all KV DMA and
  compute; block uniformity is computed on the unmasked IDs so partially
  padded boundary blocks stay masked. The first KV step is peeled to skip the
  scratch zero-init and the first rescale, and the epilogue zeroes padding
  rows in-kernel. `q` may arrive pre-scaled by `sm_scale * LOG2E`
  (`q_prescaled_log2e=True`) so the softmax uses `exp2` directly.
- `vision_flash_attention_v6e_v2`: for batches of equal-length frames (video
  chunks, still images) a per-frame kernel over 128-lane head-major tiles that
  processes two heads at a time to overlap MXU and VPU work, with V augmented
  by a ones column so the row sum falls out of the PV matmul. Other batches
  fall back to `sparse_segment_flash_attention_v6e` via `lax.cond`.
"""

from __future__ import annotations

LOG2E = 1.4426950408889634
NUM_LANES = 128
NUM_SUBLANES = 8
TRANS_B_DIM_NUMBERS = (((1,), (1,)), ((), ()))

DEFAULT_VMEM_LIMIT_BYTES = 64 * 1024 * 1024


def _pick_block(target: int, seq_len: int) -> int:
    b = min(target, seq_len)
    while b > NUM_LANES and seq_len % b:
        b //= 2
    return b


def _block_ranges_padskip_jax(q_seg, kv_seg, bq: int, bk: int):
    """Per-block active KV ranges, unmasked uniformity, active-block pointers."""
    import jax.numpy as jnp

    batch, sq = q_seg.shape
    skv = kv_seg.shape[1]
    nq, nk = sq // bq, skv // bk
    qb = q_seg.reshape(batch, nq, bq)
    kb = kv_seg.reshape(batch, nk, bk)
    big = jnp.int32(1 << 30)
    q_real = qb >= 0
    k_real = kb >= 0
    qmin = jnp.where(q_real, qb, big).min(-1)
    qmax = jnp.where(q_real, qb, -1).max(-1)
    kmin = jnp.where(k_real, kb, big).min(-1)
    kmax = jnp.where(k_real, kb, -1).max(-1)
    live = (kmin[:, None, :] <= qmax[:, :, None]) & (
        kmax[:, None, :] >= qmin[:, :, None]
    )
    any_live = live.any(-1)
    first = jnp.argmax(live, axis=-1).astype(jnp.int32)
    last1 = (nk - jnp.argmax(live[..., ::-1], axis=-1)).astype(jnp.int32)
    starts = jnp.where(any_live, first, 0).astype(jnp.int32)
    ends = jnp.where(any_live, last1, 0).astype(jnp.int32)

    # Uniformity is computed on the UNMASKED blocks so partially padded
    # boundary blocks keep no_mask=False.
    q_raw_min, q_raw_max = qb.min(-1), qb.max(-1)
    k_raw_min, k_raw_max = kb.min(-1), kb.max(-1)
    q_uni = ((q_raw_min == q_raw_max) & (q_raw_min >= 0)).astype(jnp.int32)
    k_uni = ((k_raw_min == k_raw_max) & (k_raw_min >= 0)).astype(jnp.int32)

    # SMEM active-block pointers so the cross-block KV prefetch never issues a
    # DMA that is not waited on.
    batch_has_active = any_live.any(axis=-1)
    first_active_b = (
        jnp.where(batch_has_active.any(), jnp.argmax(batch_has_active), batch)
        .astype(jnp.int32)
        .reshape(1)
    )
    first_active_i = jnp.where(
        batch_has_active, jnp.argmax(any_live, axis=-1), nq
    ).astype(jnp.int32)
    idx = jnp.arange(nq, dtype=jnp.int32)
    after = idx[None, :] > idx[:, None]
    cand = jnp.where(any_live[:, None, :] & after[None, :, :], idx[None, None, :], nq)
    next_active_i = cand.min(axis=-1).astype(jnp.int32)
    b_idx = jnp.arange(batch, dtype=jnp.int32)
    b_after = b_idx[None, :] > b_idx[:, None]
    b_cand = jnp.where(batch_has_active[None, :] & b_after, b_idx[None, :], batch)
    next_active_b = b_cand.min(axis=-1).astype(jnp.int32)

    return (
        starts.reshape(-1),
        ends.reshape(-1),
        qmin.reshape(-1).astype(jnp.int32),
        q_uni.reshape(-1),
        kmin.reshape(-1).astype(jnp.int32),
        k_uni.reshape(-1),
        first_active_b,
        first_active_i.reshape(-1),
        next_active_i.reshape(-1),
        next_active_b.reshape(-1),
    )


def sparse_segment_flash_attention_v6e(
    q,
    k,
    v,
    q_seg,
    kv_seg,
    *,
    sm_scale: float = 1.0,
    q_prescaled_log2e: bool = False,
    vmem_limit_bytes: int = DEFAULT_VMEM_LIMIT_BYTES,
    block_q: int = 1024,
    block_k: int = 1024,
):
    """Segment-masked flash attention with padding-block skip (TPU v6e).

    Args:
      q, k, v: `[batch, num_heads, seq_len, head_dim]` bf16/f32 arrays.
      q_seg, kv_seg: `[batch, seq_len]` int32 segment IDs (`>= 0` for real
        tokens; distinct negative sentinels, e.g. `q_seg=-1, kv_seg=-2`, for
        padding).
      sm_scale: softmax scale (ignored if `q_prescaled_log2e=True`).
      q_prescaled_log2e: True when the caller already folded
        `sm_scale * LOG2E` into `q` (no `qbuf` VMEM scratch or in-kernel scale).
      vmem_limit_bytes: Pallas VMEM limit.
      block_q, block_k: tile sizes.

    Returns:
      `[batch, num_heads, seq_len, head_dim]`, finite everywhere and 0.0 on
      padding positions.
    """
    import jax
    import jax.numpy as jnp
    from jax import lax
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    any_space = (
        getattr(pl, "ANY", None)
        or getattr(pltpu, "ANY", None)
        or pltpu.TPUMemorySpace.ANY
    )
    mask_value = -0.7 * float(jnp.finfo(jnp.dtype("float32")).max)

    batch, num_heads, sq, head_dim = q.shape
    if head_dim > NUM_LANES:
        raise ValueError(
            f"head_dim={head_dim} exceeds NUM_LANES={NUM_LANES}; "
            "broadcast slicing alpha[:, :head_dim] requires head_dim <= 128."
        )
    skv = k.shape[2]
    bq = _pick_block(block_q, sq)
    bk = _pick_block(block_k, skv)
    nq, nk = sq // bq, skv // bk

    ranges = _block_ranges_padskip_jax(q_seg, kv_seg, bq, bk)
    qseg_b = lax.broadcast_in_dim(q_seg, (batch, sq, NUM_LANES), (0, 1))
    kvseg_b = lax.broadcast_in_dim(
        kv_seg.reshape(batch, nk, bk), (batch, nk, NUM_SUBLANES, bk), (0, 1, 3)
    )

    def _kernel(
        starts_ref,
        ends_ref,
        qmin_ref,
        quni_ref,
        kmin_ref,
        kuni_ref,
        first_active_b_ref,
        first_active_i_ref,
        next_active_i_ref,
        next_active_b_ref,
        q_ref,
        qseg_ref,
        kvseg_ref,
        k_hbm,
        v_hbm,
        o_ref,
        *scratch,
    ):
        if q_prescaled_log2e:
            kbuf, vbuf, sem, m_sc, l_sc, acc_sc, slot_ref = scratch
            qbuf = None
        else:
            qbuf, kbuf, vbuf, sem, m_sc, l_sc, acc_sc, slot_ref = scratch

        b = pl.program_id(0)
        h = pl.program_id(1)
        i = pl.program_id(2)
        row = b * nq + i
        start = starts_ref[row]
        end = ends_ref[row]
        is_active = start < end

        def chunk_copies(bb, hh, blk, slot):
            ck = pltpu.make_async_copy(
                k_hbm.at[bb, hh, pl.ds(pl.multiple_of(blk * bk, bk), bk), :],
                kbuf.at[slot],
                sem.at[0, slot],
            )
            cv = pltpu.make_async_copy(
                v_hbm.at[bb, hh, pl.ds(pl.multiple_of(blk * bk, bk), bk), :],
                vbuf.at[slot],
                sem.at[1, slot],
            )
            return ck, cv

        is_first_active = (
            (b == first_active_b_ref[0])
            & (h == 0)
            & (i == first_active_i_ref[b])
            & is_active
        )

        @pl.when(is_first_active)
        def _first():
            slot_ref[0] = 0
            ck, cv = chunk_copies(b, h, start, 0)
            ck.start()
            cv.start()

        @pl.when(jnp.logical_not(is_active))
        def _skip_inactive():
            o_ref[0, 0] = jnp.zeros(o_ref.shape[2:], o_ref.dtype)

        @pl.when(is_active)
        def _run_active():
            if qbuf is not None:
                qbuf[...] = (
                    q_ref[0, 0].astype(jnp.float32) * (sm_scale * LOG2E)
                ).astype(q_ref.dtype)

            ni = next_active_i_ref[row]
            has_ni = ni < nq
            has_nh = h + 1 < num_heads
            nb_after = next_active_b_ref[b]
            nb = jnp.where(has_ni | has_nh, b, nb_after)
            nh = jnp.where(has_ni, h, jnp.where(has_nh, h + 1, 0))
            nb_safe = jnp.minimum(nb, batch - 1)
            nii = jnp.where(has_ni, ni, first_active_i_ref[nb_safe])
            has_next = nb < batch
            nii_safe = jnp.minimum(nii, nq - 1)
            nxt_start = starts_ref[nb_safe * nq + nii_safe]

            q_min = qmin_ref[row]
            q_uni = quni_ref[row]
            k_reps = bk // NUM_LANES

            def compute(slot, j, masked, is_first_iter):
                q_tile = q_ref[0, 0] if qbuf is None else qbuf[...]
                k_tile = kbuf[slot]
                s = lax.dot_general(
                    q_tile,
                    k_tile,
                    TRANS_B_DIM_NUMBERS,
                    preferred_element_type=jnp.float32,
                )
                if masked:
                    q_ids = jnp.tile(qseg_ref[0], (1, k_reps))
                    kv_ids = kvseg_ref[0, j][:1]
                    s = jnp.where(q_ids == kv_ids, s, mask_value)
                m_cur = jnp.max(s, axis=1, keepdims=True)
                if is_first_iter:
                    m_bcast = jnp.broadcast_to(m_cur, (bq, NUM_LANES))
                    p = jnp.exp2(s - jnp.tile(m_bcast, (1, k_reps)))
                    l_sc[...] = jnp.broadcast_to(
                        jnp.sum(p, axis=1, keepdims=True), (bq, NUM_LANES)
                    )
                    m_sc[...] = m_bcast
                    v_tile = vbuf[slot]
                    acc_sc[...] = jnp.dot(
                        p.astype(v_tile.dtype),
                        v_tile,
                        preferred_element_type=jnp.float32,
                    )
                else:
                    m_prev = m_sc[...]
                    m_next = jnp.maximum(m_prev, m_cur)
                    p = jnp.exp2(s - jnp.tile(m_next, (1, k_reps)))
                    alpha = jnp.exp2(m_prev - m_next)
                    l_sc[...] = alpha * l_sc[...] + jnp.sum(p, axis=1, keepdims=True)
                    m_sc[...] = m_next
                    v_tile = vbuf[slot]
                    pv = jnp.dot(
                        p.astype(v_tile.dtype),
                        v_tile,
                        preferred_element_type=jnp.float32,
                    )
                    acc_sc[...] = acc_sc[...] * alpha[:, :head_dim] + pv

            def step_iter(j, is_first_iter):
                slot = slot_ref[0]
                nslot = 1 - slot

                @pl.when(j + 1 < end)
                def _prefetch_same_step():
                    ck, cv = chunk_copies(b, h, j + 1, nslot)
                    ck.start()
                    cv.start()

                @pl.when((j + 1 == end) & has_next)
                def _prefetch_next_step():
                    ck, cv = chunk_copies(nb_safe, nh, nxt_start, nslot)
                    ck.start()
                    cv.start()

                ck, cv = chunk_copies(b, h, j, slot)
                ck.wait()
                cv.wait()

                no_mask = (
                    (q_uni == 1)
                    & (kuni_ref[b * nk + j] == 1)
                    & (kmin_ref[b * nk + j] == q_min)
                )

                @pl.when(no_mask)
                def _plain():
                    compute(slot, j, masked=False, is_first_iter=is_first_iter)

                @pl.when(jnp.logical_not(no_mask))
                def _masked():
                    compute(slot, j, masked=True, is_first_iter=is_first_iter)

                slot_ref[0] = nslot

            # Peeled first iteration: no pre-loop zero-init and no first rescale.
            step_iter(start, is_first_iter=True)

            def body(j, carry):
                step_iter(j, is_first_iter=False)
                return carry

            lax.fori_loop(start + 1, end, body, 0)

            # In-kernel epilogue: uniform real blocks skip the qseg read;
            # boundary blocks zero padding rows and guard 1/0 in VMEM.
            @pl.when(q_uni == 1)
            def _epi_real():
                inv_l = 1.0 / l_sc[...]
                o_ref[0, 0] = (acc_sc[...] * inv_l[:, :head_dim]).astype(o_ref.dtype)

            @pl.when(q_uni != 1)
            def _epi_boundary():
                l_val = l_sc[...]
                q_real = qseg_ref[0] >= 0
                valid = q_real & (l_val > 0.0)
                safe_l = jnp.where(valid, l_val, 1.0)
                inv_l = jnp.where(valid, 1.0 / safe_l, 0.0)
                o_ref[0, 0] = jnp.where(
                    valid[:, :head_dim], acc_sc[...] * inv_l[:, :head_dim], 0.0
                ).astype(o_ref.dtype)

    scratch_shapes = [
        pltpu.VMEM((2, bk, head_dim), k.dtype),
        pltpu.VMEM((2, bk, head_dim), v.dtype),
        pltpu.SemaphoreType.DMA((2, 2)),
        pltpu.VMEM((bq, NUM_LANES), jnp.float32),
        pltpu.VMEM((bq, NUM_LANES), jnp.float32),
        pltpu.VMEM((bq, head_dim), jnp.float32),
        pltpu.SMEM((1,), jnp.int32),
    ]
    if not q_prescaled_log2e:
        scratch_shapes.insert(0, pltpu.VMEM((bq, head_dim), q.dtype))

    grid_spec = pltpu.PrefetchScalarGridSpec(
        num_scalar_prefetch=10,
        grid=(batch, num_heads, nq),
        in_specs=[
            pl.BlockSpec((1, 1, bq, head_dim), lambda b, h, i, *_: (b, h, i, 0)),
            pl.BlockSpec((1, bq, NUM_LANES), lambda b, h, i, *_: (b, i, 0)),
            pl.BlockSpec((1, nk, NUM_SUBLANES, bk), lambda b, h, i, *_: (b, 0, 0, 0)),
            pl.BlockSpec(memory_space=any_space),
            pl.BlockSpec(memory_space=any_space),
        ],
        out_specs=pl.BlockSpec((1, 1, bq, head_dim), lambda b, h, i, *_: (b, h, i, 0)),
        scratch_shapes=scratch_shapes,
    )
    return pl.pallas_call(
        _kernel,
        grid_spec=grid_spec,
        out_shape=jax.ShapeDtypeStruct(q.shape, q.dtype),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary", "arbitrary", "arbitrary"),
            vmem_limit_bytes=vmem_limit_bytes,
        ),
    )(*ranges, q, qseg_b, kvseg_b, k, v)


def _fold_max_128_pipe(s, k_reps: int, tail_valid=None):
    """Max over 128-lane slices with 4 independent VPU accumulators."""
    import jax.numpy as jnp

    if k_reps <= 4:
        m = s[:, 0:128]
        if tail_valid is not None and k_reps == 1:
            m = jnp.where(tail_valid, m, jnp.bfloat16(-1e4))
        for c in range(1, k_reps):
            sl = s[:, c * 128 : (c + 1) * 128]
            if tail_valid is not None and c == k_reps - 1:
                sl = jnp.where(tail_valid, sl, jnp.bfloat16(-1e4))
            m = jnp.maximum(m, sl)
        return jnp.max(m, axis=1, keepdims=True)

    m0 = s[:, 0:128]
    m1 = s[:, 128:256]
    m2 = s[:, 256:384]
    m3 = s[:, 384:512]
    for c in range(4, k_reps):
        sl = s[:, c * 128 : (c + 1) * 128]
        if tail_valid is not None and c == k_reps - 1:
            sl = jnp.where(tail_valid, sl, jnp.bfloat16(-1e4))
        r = c & 3
        if r == 0:
            m0 = jnp.maximum(m0, sl)
        elif r == 1:
            m1 = jnp.maximum(m1, sl)
        elif r == 2:
            m2 = jnp.maximum(m2, sl)
        else:
            m3 = jnp.maximum(m3, sl)
    m = jnp.maximum(jnp.maximum(m0, m1), jnp.maximum(m2, m3))
    return jnp.max(m, axis=1, keepdims=True)


def _per_frame_2head_nk2_v6e(
    q_t,
    k_t,
    v_aug_t,
    *,
    sm_scale_log2e: float,
    head_dim: int = 72,
    bq: int,
    bk: int,
    vmem_limit_bytes: int = DEFAULT_VMEM_LIMIT_BYTES,
):
    """Per-frame attention, two KV blocks (nk=2), two heads per step.

    Two heads are interleaved so one's MXU work overlaps the other's VPU work.
    Input/output shape: `[n_frames, num_heads, valid_len, 128]` (bf16),
    with `num_heads % 2 == 0`, `head_dim < 128`, `valid_len % bq == 0`,
    `bk < valid_len <= 2 * bk`, `(valid_len - bk) % 8 == 0`, `bk % 128 == 0`,
    `q_t[..., head_dim:] == 0`, `k_t[..., head_dim:] == 0`,
    `v_aug_t[..., head_dim] == 1.0`, `v_aug_t[..., head_dim + 1 :] == 0`.
    All manual async DMAs transfer full 128-lane `(rows, 128)` bf16 tiles
    (`rows % 8 == 0`, 2048-byte aligned).
    """
    import jax
    import jax.numpy as jnp
    from jax import lax
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    n_frames, num_heads, valid_len, d_pad = q_t.shape
    if d_pad != NUM_LANES:
        raise ValueError(f"_per_frame_2head_nk2_v6e requires d_pad==128, got {d_pad}")
    nq = valid_len // bq
    rem_k = valid_len - bk
    k_reps = bk // NUM_LANES
    tail_cols = rem_k - (k_reps - 1) * NUM_LANES
    num_head_pairs = num_heads // 2
    any_space = (
        getattr(pl, "ANY", None)
        or getattr(pltpu, "ANY", None)
        or pltpu.TPUMemorySpace.ANY
    )

    def _align8(val):
        return val if isinstance(val, int) else pl.multiple_of(val, NUM_SUBLANES)

    def _kernel(
        q_hbm,
        k_hbm,
        v_hbm,
        o_hbm,
        qbuf,
        kbuf,
        vbuf,
        obuf,
        sem,
        state,
    ):
        b = pl.program_id(0)
        hp = pl.program_id(1)
        i = pl.program_id(2)
        h0 = hp * 2

        lin = b * num_head_pairs * nq + hp * nq + i
        total_progs = pl.num_programs(0) * num_head_pairs * nq
        any_next = (lin + 1) < total_progs
        qslot = lin & 1
        nqslot = 1 - qslot

        ni = i + 1
        nh_carry = ni == nq
        ni_s = jnp.where(nh_carry, 0, ni)
        nhp = jnp.where(nh_carry, hp + 1, hp)
        nb_carry = nhp == num_head_pairs
        nhp_s = jnp.where(nb_carry, 0, nhp)
        nb_s = jnp.where(nb_carry, b + 1, b)

        def _q_copies(bb, hh0, ii, qs):
            q_off = _align8(ii * bq)
            c0 = pltpu.make_async_copy(
                q_hbm.at[bb, hh0, pl.ds(q_off, bq), :], qbuf.at[qs, 0], sem.at[2, qs]
            )
            c1 = pltpu.make_async_copy(
                q_hbm.at[bb, hh0 + 1, pl.ds(q_off, bq), :],
                qbuf.at[qs, 1],
                sem.at[2, qs],
            )
            return c0, c1

        def _kv_copies(bb, hh0, jj, ks):
            sz = bk if jj == 0 else rem_k
            ck0 = pltpu.make_async_copy(
                k_hbm.at[bb, hh0, pl.ds(jj * bk, sz), :],
                kbuf.at[ks, 0, pl.ds(0, sz), :],
                sem.at[0, ks],
            )
            ck1 = pltpu.make_async_copy(
                k_hbm.at[bb, hh0 + 1, pl.ds(jj * bk, sz), :],
                kbuf.at[ks, 1, pl.ds(0, sz), :],
                sem.at[0, ks],
            )
            cv0 = pltpu.make_async_copy(
                v_hbm.at[bb, hh0, pl.ds(jj * bk, sz), :],
                vbuf.at[ks, 0, pl.ds(0, sz), :],
                sem.at[1, ks],
            )
            cv1 = pltpu.make_async_copy(
                v_hbm.at[bb, hh0 + 1, pl.ds(jj * bk, sz), :],
                vbuf.at[ks, 1, pl.ds(0, sz), :],
                sem.at[1, ks],
            )
            return ck0, ck1, cv0, cv1

        def _o_copies(bb, hh0, ii, os_):
            o_off = _align8(ii * bq)
            c0 = pltpu.make_async_copy(
                obuf.at[os_, 0], o_hbm.at[bb, hh0, pl.ds(o_off, bq), :], sem.at[3, os_]
            )
            c1 = pltpu.make_async_copy(
                obuf.at[os_, 1],
                o_hbm.at[bb, hh0 + 1, pl.ds(o_off, bq), :],
                sem.at[3, os_],
            )
            return c0, c1

        @pl.when(lin == 0)
        def _init_once():
            if rem_k < bk:
                vbuf[1, :, rem_k:, :] = jnp.zeros(
                    (2, bk - rem_k, NUM_LANES), dtype=jnp.bfloat16
                )
                kbuf[1, :, rem_k:, :] = jnp.zeros(
                    (2, bk - rem_k, NUM_LANES), dtype=jnp.bfloat16
                )
            for c in _q_copies(0, 0, 0, 0):
                c.start()
            for c in _kv_copies(0, 0, 0, 0):
                c.start()

        for c in _q_copies(b, h0, i, qslot):
            c.wait()

        @pl.when(any_next)
        def _pref_q():
            for c in _q_copies(nb_s, nhp_s * 2, ni_s, nqslot):
                c.start()

        scale_f32 = jnp.float32(sm_scale_log2e)
        q0 = (qbuf[qslot, 0].astype(jnp.float32) * scale_f32).astype(jnp.bfloat16)
        q1 = (qbuf[qslot, 1].astype(jnp.float32) * scale_f32).astype(jnp.bfloat16)

        # Step j=0 (unmasked, first tile)
        for c in _kv_copies(b, h0, 1, 1):
            c.start()
        for c in _kv_copies(b, h0, 0, 0):
            c.wait()

        s0 = lax.dot_general(
            q0, kbuf[0, 0], TRANS_B_DIM_NUMBERS, preferred_element_type=jnp.float32
        ).astype(jnp.bfloat16)
        m0 = _fold_max_128_pipe(s0, k_reps)
        p0 = jnp.exp2(s0 - m0)

        s1 = lax.dot_general(
            q1, kbuf[0, 1], TRANS_B_DIM_NUMBERS, preferred_element_type=jnp.float32
        ).astype(jnp.bfloat16)
        acc0 = jnp.dot(p0, vbuf[0, 0], preferred_element_type=jnp.float32)
        m1 = _fold_max_128_pipe(s1, k_reps)
        p1 = jnp.exp2(s1 - m1)
        acc1 = jnp.dot(p1, vbuf[0, 1], preferred_element_type=jnp.float32)

        # Step j=1 (zero full-tile mask; tail slice masked in max fold only)
        @pl.when(any_next)
        def _pref_next_kv():
            for c in _kv_copies(nb_s, nhp_s * 2, 0, 0):
                c.start()

        for c in _kv_copies(b, h0, 1, 1):
            c.wait()

        tail_valid = (
            lax.broadcasted_iota(jnp.int32, (bq, NUM_LANES), 1) < tail_cols
            if rem_k < bk
            else None
        )

        s0_1 = lax.dot_general(
            q0, kbuf[1, 0], TRANS_B_DIM_NUMBERS, preferred_element_type=jnp.float32
        ).astype(jnp.bfloat16)
        m0_next = jnp.maximum(
            m0, _fold_max_128_pipe(s0_1, k_reps, tail_valid=tail_valid)
        )
        if rem_k < bk:
            # Guard very negative rows (m0_next < -128): exp2(0 - m0_next) on the
            # zero-padded tail columns could overflow bf16 and give inf * 0 = NaN.
            m0_next = jnp.maximum(m0_next, jnp.bfloat16(-80.0))
        p0_1 = jnp.exp2(s0_1 - m0_next)
        a0 = jnp.exp2(m0 - m0_next).astype(jnp.float32)

        s1_1 = lax.dot_general(
            q1, kbuf[1, 1], TRANS_B_DIM_NUMBERS, preferred_element_type=jnp.float32
        ).astype(jnp.bfloat16)
        pv0_1 = jnp.dot(p0_1, vbuf[1, 0], preferred_element_type=jnp.float32)
        af0 = acc0 * a0 + pv0_1
        inv_l0 = jnp.float32(1.0) / af0[:, head_dim : head_dim + 1]
        obuf[qslot, 0] = (af0 * inv_l0).astype(jnp.bfloat16)

        m1_next = jnp.maximum(
            m1, _fold_max_128_pipe(s1_1, k_reps, tail_valid=tail_valid)
        )
        if rem_k < bk:
            m1_next = jnp.maximum(m1_next, jnp.bfloat16(-80.0))
        p1_1 = jnp.exp2(s1_1 - m1_next)
        a1 = jnp.exp2(m1 - m1_next).astype(jnp.float32)
        pv1_1 = jnp.dot(p1_1, vbuf[1, 1], preferred_element_type=jnp.float32)
        af1 = acc1 * a1 + pv1_1
        inv_l1 = jnp.float32(1.0) / af1[:, head_dim : head_dim + 1]
        obuf[qslot, 1] = (af1 * inv_l1).astype(jnp.bfloat16)

        @pl.when(lin >= 1)
        def _wait_prev_o():
            for c in _o_copies(state[0], state[1] * 2, state[2], nqslot):
                c.wait()

        for c in _o_copies(b, h0, i, qslot):
            c.start()

        @pl.when(jnp.logical_not(any_next))
        def _drain_last():
            for c in _o_copies(b, h0, i, qslot):
                c.wait()

        state[0] = b
        state[1] = hp
        state[2] = i

    return pl.pallas_call(
        _kernel,
        out_shape=jax.ShapeDtypeStruct(q_t.shape, q_t.dtype),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=0,
            grid=(n_frames, num_head_pairs, nq),
            in_specs=[
                pl.BlockSpec(memory_space=any_space),
                pl.BlockSpec(memory_space=any_space),
                pl.BlockSpec(memory_space=any_space),
            ],
            out_specs=pl.BlockSpec(memory_space=any_space),
            scratch_shapes=[
                pltpu.VMEM((2, 2, bq, NUM_LANES), jnp.bfloat16),
                pltpu.VMEM((2, 2, bk, NUM_LANES), jnp.bfloat16),
                pltpu.VMEM((2, 2, bk, NUM_LANES), jnp.bfloat16),
                pltpu.VMEM((2, 2, bq, NUM_LANES), jnp.bfloat16),
                pltpu.SemaphoreType.DMA((4, 2)),
                pltpu.SMEM((4,), jnp.int32),
            ],
        ),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary", "arbitrary", "arbitrary"),
            vmem_limit_bytes=vmem_limit_bytes,
        ),
    )(q_t, k_t, v_aug_t)


def _per_frame_2head_nk1_v6e(
    q_t,
    k_t,
    v_aug_t,
    *,
    sm_scale_log2e: float,
    head_dim: int = 72,
    bq: int,
    vmem_limit_bytes: int = DEFAULT_VMEM_LIMIT_BYTES,
):
    """Per-frame attention, one KV block (nk=1), two heads per step.

    For uniform frames where the entire frame fits in one KV block (e.g. still
    images: `valid_len=2304`, `bq=1152`, `nq=2`): loads K/V once per
    `(frame, head_pair)` and needs no online-softmax rescaling, no masking and
    no `acc_sc` scratch.
    All manual async DMAs transfer full 128-lane `(rows, 128)` bf16 tiles.
    """
    import jax
    import jax.numpy as jnp
    from jax import lax
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    n_frames, num_heads, valid_len, d_pad = q_t.shape
    if d_pad != NUM_LANES:
        raise ValueError(f"_per_frame_2head_nk1_v6e requires d_pad==128, got {d_pad}")
    nq = valid_len // bq
    assert nq % 2 == 0, f"_per_frame_2head_nk1_v6e requires even nq, got {nq}"
    k_reps = valid_len // NUM_LANES
    num_head_pairs = num_heads // 2
    any_space = (
        getattr(pl, "ANY", None)
        or getattr(pltpu, "ANY", None)
        or pltpu.TPUMemorySpace.ANY
    )

    def _kernel(
        q_hbm,
        k_hbm,
        v_hbm,
        o_hbm,
        qbuf,
        kbuf,
        vbuf,
        obuf,
        sem,
        state,
    ):
        b = pl.program_id(0)
        hp = pl.program_id(1)
        h0 = hp * 2
        lin = b * num_head_pairs + hp
        total_progs = pl.num_programs(0) * num_head_pairs
        any_next = (lin + 1) < total_progs
        kvslot = lin & 1
        nkvslot = 1 - kvslot

        nhp = hp + 1
        nb_carry = nhp == num_head_pairs
        nhp_s = jnp.where(nb_carry, 0, nhp)
        nb_s = jnp.where(nb_carry, b + 1, b)

        def _kv_copies(bb, hh0, ks):
            ck0 = pltpu.make_async_copy(
                k_hbm.at[bb, hh0], kbuf.at[ks, 0], sem.at[0, ks]
            )
            ck1 = pltpu.make_async_copy(
                k_hbm.at[bb, hh0 + 1], kbuf.at[ks, 1], sem.at[0, ks]
            )
            cv0 = pltpu.make_async_copy(
                v_hbm.at[bb, hh0], vbuf.at[ks, 0], sem.at[1, ks]
            )
            cv1 = pltpu.make_async_copy(
                v_hbm.at[bb, hh0 + 1], vbuf.at[ks, 1], sem.at[1, ks]
            )
            return ck0, ck1, cv0, cv1

        def _q_copies(bb, hh0, ii, qs):
            c0 = pltpu.make_async_copy(
                q_hbm.at[bb, hh0, pl.ds(ii * bq, bq), :], qbuf.at[qs, 0], sem.at[2, qs]
            )
            c1 = pltpu.make_async_copy(
                q_hbm.at[bb, hh0 + 1, pl.ds(ii * bq, bq), :],
                qbuf.at[qs, 1],
                sem.at[2, qs],
            )
            return c0, c1

        def _o_copies(bb, hh0, ii, os_):
            c0 = pltpu.make_async_copy(
                obuf.at[os_, 0],
                o_hbm.at[bb, hh0, pl.ds(ii * bq, bq), :],
                sem.at[3, os_],
            )
            c1 = pltpu.make_async_copy(
                obuf.at[os_, 1],
                o_hbm.at[bb, hh0 + 1, pl.ds(ii * bq, bq), :],
                sem.at[3, os_],
            )
            return c0, c1

        @pl.when(lin == 0)
        def _init_once():
            for c in _kv_copies(0, 0, 0):
                c.start()
            for c in _q_copies(0, 0, 0, 0):
                c.start()

        @pl.when(any_next)
        def _pref_next_kv():
            for c in _kv_copies(nb_s, nhp_s * 2, nkvslot):
                c.start()

        for c in _kv_copies(b, h0, kvslot):
            c.wait()

        scale_f32 = jnp.float32(sm_scale_log2e)
        for i in range(nq):
            qs = i & 1
            nqs = 1 - qs
            for c in _q_copies(b, h0, i, qs):
                c.wait()
            if i + 1 < nq:
                for c in _q_copies(b, h0, i + 1, nqs):
                    c.start()
            else:

                @pl.when(any_next)
                def _pref_next_q():
                    for c in _q_copies(nb_s, nhp_s * 2, 0, 0):
                        c.start()

            q0 = (qbuf[qs, 0].astype(jnp.float32) * scale_f32).astype(jnp.bfloat16)
            q1 = (qbuf[qs, 1].astype(jnp.float32) * scale_f32).astype(jnp.bfloat16)

            s0 = lax.dot_general(
                q0,
                kbuf[kvslot, 0],
                TRANS_B_DIM_NUMBERS,
                preferred_element_type=jnp.float32,
            ).astype(jnp.bfloat16)
            m0 = _fold_max_128_pipe(s0, k_reps)
            p0 = jnp.exp2(s0 - m0)

            s1 = lax.dot_general(
                q1,
                kbuf[kvslot, 1],
                TRANS_B_DIM_NUMBERS,
                preferred_element_type=jnp.float32,
            ).astype(jnp.bfloat16)
            af0 = jnp.dot(p0, vbuf[kvslot, 0], preferred_element_type=jnp.float32)
            m1 = _fold_max_128_pipe(s1, k_reps)
            p1 = jnp.exp2(s1 - m1)
            af1 = jnp.dot(p1, vbuf[kvslot, 1], preferred_element_type=jnp.float32)

            inv_l0 = jnp.float32(1.0) / af0[:, head_dim : head_dim + 1]
            inv_l1 = jnp.float32(1.0) / af1[:, head_dim : head_dim + 1]

            if i == 0:

                @pl.when(lin >= 1)
                def _wait_prev_prog_o():
                    for c in _o_copies(state[0], state[1] * 2, nq - 1, (nq - 1) & 1):
                        c.wait()
            else:
                for c in _o_copies(b, h0, i - 1, nqs):
                    c.wait()

            obuf[qs, 0] = (af0 * inv_l0).astype(jnp.bfloat16)
            obuf[qs, 1] = (af1 * inv_l1).astype(jnp.bfloat16)
            for c in _o_copies(b, h0, i, qs):
                c.start()

        @pl.when(jnp.logical_not(any_next))
        def _drain_last():
            for c in _o_copies(b, h0, nq - 1, (nq - 1) & 1):
                c.wait()

        state[0] = b
        state[1] = hp

    return pl.pallas_call(
        _kernel,
        out_shape=jax.ShapeDtypeStruct(q_t.shape, q_t.dtype),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=0,
            grid=(n_frames, num_head_pairs),
            in_specs=[
                pl.BlockSpec(memory_space=any_space),
                pl.BlockSpec(memory_space=any_space),
                pl.BlockSpec(memory_space=any_space),
            ],
            out_specs=pl.BlockSpec(memory_space=any_space),
            scratch_shapes=[
                pltpu.VMEM((2, 2, bq, NUM_LANES), jnp.bfloat16),
                pltpu.VMEM((2, 2, valid_len, NUM_LANES), jnp.bfloat16),
                pltpu.VMEM((2, 2, valid_len, NUM_LANES), jnp.bfloat16),
                pltpu.VMEM((2, 2, bq, NUM_LANES), jnp.bfloat16),
                pltpu.SemaphoreType.DMA((4, 2)),
                pltpu.SMEM((2,), jnp.int32),
            ],
        ),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary", "arbitrary"),
            vmem_limit_bytes=vmem_limit_bytes,
        ),
    )(q_t, k_t, v_aug_t)


def vision_flash_attention_v6e_v2(
    q,
    k,
    v,
    cu_seqlens,
    *,
    sm_scale: float | None = None,
    vmem_limit_bytes: int = DEFAULT_VMEM_LIMIT_BYTES,
):
    """Vision flash attention for BSHD `[1, S, H, D]` inputs on TPU v6e.

    Checks `cu_seqlens` at runtime for uniform equal-length frames
    (e.g. `2x5600` / `4x5600` video chunks and `1..4x2304` still-image batches)
    and routes matching batches to the per-frame two-head kernels; other
    batches (warmup, ragged) fall back via `lax.cond` to
    `sparse_segment_flash_attention_v6e`.
    """
    import jax.numpy as jnp
    from jax import lax

    bsz, seq_len, num_heads, head_dim = q.shape
    scale = float(head_dim**-0.5) if sm_scale is None else float(sm_scale)
    scale_log2e = scale * LOG2E
    cu = cu_seqlens.astype(jnp.int32)

    def _fallback(args):
        qf, kf, vf, cuf = args
        pad = (-seq_len) % 1024
        padded = seq_len + pad

        def _prep(x):
            if pad:
                x = jnp.pad(x, ((0, 0), (0, pad), (0, 0), (0, 0)))
            return jnp.transpose(x, (0, 2, 1, 3))

        pos = jnp.arange(padded, dtype=jnp.int32)
        seg = jnp.sum(pos[None, :] >= cuf[:, None], axis=0, dtype=jnp.int32)
        is_pad = (pos >= cuf[-1]) | (pos >= seq_len)
        q_seg = jnp.broadcast_to(jnp.where(is_pad, -1, seg)[None, :], (bsz, padded))
        kv_seg = jnp.broadcast_to(jnp.where(is_pad, -2, seg)[None, :], (bsz, padded))
        q_scaled = (qf.astype(jnp.float32) * jnp.float32(scale_log2e)).astype(qf.dtype)
        out = sparse_segment_flash_attention_v6e(
            _prep(q_scaled),
            _prep(kf),
            _prep(vf),
            q_seg,
            kv_seg,
            sm_scale=1.0,
            q_prescaled_log2e=True,
            vmem_limit_bytes=vmem_limit_bytes,
            block_q=1024,
            block_k=1024,
        )
        return jnp.transpose(out, (0, 2, 1, 3))[:, :seq_len]

    # Fast-path table keyed on the static `seq_len` (at most one fast path per
    # compiled encoder budget).
    fast_spec = None
    if (
        bsz == 1
        and num_heads % 2 == 0
        and head_dim < NUM_LANES
        and q.dtype == jnp.bfloat16
    ):
        if seq_len in (11200, 11264):
            fast_spec = ("nk2", 2, 5600, 1400, 2816)
        elif seq_len in (22400, 22528):
            fast_spec = ("nk2", 4, 5600, 1400, 2816)
        elif seq_len == 9216:
            fast_spec = ("nk1", 4, 2304, 1152, 2304)
        elif seq_len == 7168:
            fast_spec = ("nk1", 3, 2304, 1152, 2304)
        elif seq_len == 5120:
            fast_spec = ("nk1", 2, 2304, 1152, 2304)
        elif seq_len == 2304:
            fast_spec = ("nk1", 1, 2304, 1152, 2304)

    if fast_spec is None or cu.shape[0] < fast_spec[1] + 1:
        return _fallback((q, k, v, cu))

    mode, n_frames, frame_len, bq, bk = fast_spec
    total_valid = n_frames * frame_len
    tail_pad = seq_len - total_valid
    pad_d = NUM_LANES - head_dim

    expected = jnp.arange(n_frames + 1, dtype=jnp.int32) * jnp.int32(frame_len)
    pad_cu = cu.shape[0] - (n_frames + 1)
    if pad_cu > 0:
        expected = jnp.concatenate(
            [expected, jnp.full((pad_cu,), total_valid, dtype=jnp.int32)]
        )
    is_uniform = jnp.all(cu == expected)

    def _fast(args):
        qf, kf, vf, _ = args
        q_t = jnp.pad(
            jnp.transpose(
                qf[:, :total_valid].reshape(n_frames, frame_len, num_heads, head_dim),
                (0, 2, 1, 3),
            ),
            ((0, 0), (0, 0), (0, 0), (0, pad_d)),
        )
        k_t = jnp.pad(
            jnp.transpose(
                kf[:, :total_valid].reshape(n_frames, frame_len, num_heads, head_dim),
                (0, 2, 1, 3),
            ),
            ((0, 0), (0, 0), (0, 0), (0, pad_d)),
        )
        v_raw = jnp.transpose(
            vf[:, :total_valid].reshape(n_frames, frame_len, num_heads, head_dim),
            (0, 2, 1, 3),
        )
        v_pad = jnp.broadcast_to(
            (jnp.arange(pad_d, dtype=jnp.int32) == 0).astype(v_raw.dtype),
            (n_frames, num_heads, frame_len, pad_d),
        )
        v_aug_t = jnp.concatenate([v_raw, v_pad], axis=-1)
        if mode == "nk2":
            out_t = _per_frame_2head_nk2_v6e(
                q_t,
                k_t,
                v_aug_t,
                sm_scale_log2e=scale_log2e,
                head_dim=head_dim,
                bq=bq,
                bk=bk,
                vmem_limit_bytes=vmem_limit_bytes,
            )
        else:
            out_t = _per_frame_2head_nk1_v6e(
                q_t,
                k_t,
                v_aug_t,
                sm_scale_log2e=scale_log2e,
                head_dim=head_dim,
                bq=bq,
                vmem_limit_bytes=vmem_limit_bytes,
            )
        out = jnp.transpose(out_t[..., :head_dim], (0, 2, 1, 3)).reshape(
            1, total_valid, num_heads, head_dim
        )
        if tail_pad > 0:
            out = jnp.pad(out, ((0, 0), (0, tail_pad), (0, 0), (0, 0)))
        return out

    return lax.cond(is_uniform, _fast, _fallback, (q, k, v, cu))
