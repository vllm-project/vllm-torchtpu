# SPDX-License-Identifier: Apache-2.0
"""Fused target LM-head matmul + per-rank top-k candidate extraction (Wave 8B DD2).

Activated by ``VLLM_TPU_FUSED_LMHEAD_TOPK=1`` inside ``vocab_shard_verify.shard_candidates``.
Eliminates materializing the full ``[T, V_shard]`` BF16 logits tensor (~27.8 MB
write + ~27.8 MB read = 55.6 MB HBM round-trip at T=448, V_shard=31040) and
replaces XLA's global ``torch.topk`` with an in-VMEM tiled exact top-k over
double-buffered ``V_TILE=2048`` weight chunks.

Exactness guarantees:
- Matmul: ``dot_general(x, w_tile, (((1,), (1,)), ((), ())), f32).astype(bf16)``,
  matching ``ParallelLMHead`` BF16 logit rounding.
- Ordering: every valid ``(bf16_logit, local_id)`` (with ``local_id < 65536``)
  is packed into a strictly unique monotonic signed ``int32`` key via a
  self-inverse 32-bit IEEE float bit manipulation (zero 16-bit bitcasts;
  canonicalizes ``-0.0`` to ``+0.0``; breaks ties deterministically in favor of
  lowest ``local_id``).
- Collision-exact merge: for each 8-row sub-block and 2048-col tile, an outer
  ``while_loop`` extracts ``lane_max = max(tile_keys, axis=1)`` until no
  unprocessed entry exceeds the running k-th largest key ``thresh``, guaranteeing
  100% exact top-k even if all k winners collide in the same lane mod 128.
- VMEM budget: ~22.4 MiB at T=448, H=2560, V_TILE=2048 (>41 MiB headroom on v7x).
"""

from __future__ import annotations

import functools

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

MAX_TOKENS = 512
MAX_K = 64
MAX_VOCAB_SHARD = 65535
DEFAULT_V_TILE = 2048
_SENTINEL = -2147483648  # INT32_MIN, strictly below packed -inf (-2139160576)
_PAD_TOP = 2147483647  # INT32_MAX, keeps unused lanes k..127 out of min()
_SIGN_FLIP_MASK = 0x7FFF0000
_HI_MASK = -65536  # 0xFFFF0000 as signed int32
_SUB_ROWS = 8
_MXU_BLOCK_ROWS = 64


def fused_lmhead_topk_vmem_bytes(
    tokens: int, h: int, v_tile: int = DEFAULT_V_TILE
) -> int:
    """Declared VMEM bytes of fused_lmhead_topk for `tokens` rows."""
    t_pad = -(-tokens // _SUB_ROWS) * _SUB_ROWS
    return (
        t_pad * h * 2  # x_vm [t_pad, h] bf16
        + 2 * v_tile * h * 2  # w_ring [2, v_tile, h] bf16
        + t_pad * 128 * 4  # out_keys [t_pad, 128] int32
    )


def pack_bf16_keys(logits_bf16: jax.Array, local_ids: jax.Array) -> jax.Array:
    """Pack BF16 logits and int32 local_ids (< 65536) into strictly unique
    monotonic signed int32 keys (higher logit -> higher key; lower id wins ties)."""
    v_f32 = logits_bf16.astype(jnp.float32)
    v_clean = jnp.where(v_f32 == 0.0, jnp.zeros_like(v_f32), v_f32)
    bits = lax.bitcast_convert_type(v_clean, jnp.int32)
    ord_hi = jnp.where(bits < 0, bits ^ jnp.int32(_SIGN_FLIP_MASK), bits)
    return ord_hi | (jnp.int32(65535) - local_ids.astype(jnp.int32))


def unpack_bf16_keys(keys: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Invert `pack_bf16_keys`: return `(values_f32, local_ids_i32)` exactly."""
    local_ids = jnp.int32(65535) - (keys & jnp.int32(0xFFFF))
    hi = keys & jnp.int32(_HI_MASK)
    bits = jnp.where(hi < 0, hi ^ jnp.int32(_SIGN_FLIP_MASK), hi)
    values_f32 = lax.bitcast_convert_type(bits, jnp.float32)
    return values_f32, local_ids


def _pallas_kernel(
    x_vm,
    w_hbm,
    out_keys,
    w_ring,
    w_sem,
    *,
    v_shard: int,
    v_valid: int,
    k: int,
    v_tile: int,
):
    """Stream W [v_shard, H] once through double-buffered w_ring [2, v_tile, H]
    and maintain exact top-k packed int32 keys per row in out_keys [t_pad, 128]."""
    t_pad, h = x_vm.shape
    n_full, v_rem = divmod(v_shard, v_tile)
    n_tiles = n_full + (1 if v_rem else 0)
    bm = min(t_pad, _MXU_BLOCK_ROWS)
    # Ensure bm divides t_pad and is a multiple of 16 (BF16 sublane tile on v7x).
    while t_pad % bm != 0:
        bm -= 16
    n_rb = t_pad // bm
    n_sub = bm // _SUB_ROWS
    nt = (((1,), (1,)), ((), ()))

    sentinel = jnp.int32(_SENTINEL)
    pad_top = jnp.int32(_PAD_TOP)
    sign_mask = jnp.int32(_SIGN_FLIP_MASK)
    lane128 = lax.broadcasted_iota(jnp.int32, (_SUB_ROWS, 128), 1)
    init_row = jnp.where(lane128 < k, sentinel, pad_top)

    # Initialize out_keys: lanes 0..k-1 = SENTINEL, lanes k..127 = INT32_MAX.
    for rs in range(0, t_pad, _SUB_ROWS):
        out_keys[pl.ds(rs, _SUB_ROWS), :] = init_row

    def start_tile(ti: int):
        slot = ti % 2
        if ti < n_full:
            cp = pltpu.make_async_copy(
                w_hbm.at[pl.ds(ti * v_tile, v_tile), :],
                w_ring.at[slot],
                w_sem.at[slot],
            )
        else:
            cp = pltpu.make_async_copy(
                w_hbm.at[pl.ds(n_full * v_tile, v_rem), :],
                w_ring.at[slot, pl.ds(0, v_rem), :],
                w_sem.at[slot],
            )
        cp.start()
        return cp

    copies = [start_tile(0), None]

    def merge_subblock(rs: int, logits_sub: jax.Array, base_id: int, valid_cols: int, width: int):
        """Merge [8, width] BF16 logits into out_keys[rs:rs+8, :] exactly."""
        n_chunks128 = width // 128
        # Build [8, n_chunks128, 128] strictly unique monotonic int32 keys.
        v_f32 = logits_sub.astype(jnp.float32)
        v_clean = jnp.where(v_f32 == 0.0, jnp.zeros_like(v_f32), v_f32)
        bits = lax.bitcast_convert_type(v_clean, jnp.int32)
        ord_hi = jnp.where(bits < 0, bits ^ sign_mask, bits)
        col_off = lax.broadcasted_iota(jnp.int32, (_SUB_ROWS, width), 1)
        local_id = jnp.int32(base_id) + col_off
        keys = ord_hi | (jnp.int32(65535) - local_id)
        if valid_cols < width:
            keys = jnp.where(col_off < valid_cols, keys, sentinel)
        tile_keys = keys.reshape(_SUB_ROWS, n_chunks128, 128)

        top = out_keys[pl.ds(rs, _SUB_ROWS), :]
        thresh = jnp.min(top, axis=-1, keepdims=True)
        lane_max = jnp.max(tile_keys, axis=1)

        def outer_cond(state):
            _tk, _top, th, lmax = state
            return jnp.any(lmax > th)

        def outer_body(state):
            tk, cur_top, th, lmax = state
            # Remove winning lane_max elements (unique keys -> exact 1-element mask).
            tk_next = jnp.where(tk == lmax[:, None, :], sentinel, tk)
            cand0 = jnp.where(lmax > th, lmax, sentinel)

            def inner_cond(ist):
                cand, _t, cur_th = ist
                return jnp.any(cand > cur_th)

            def inner_body(ist):
                cand, t_arr, cur_th = ist
                best = jnp.max(cand, axis=-1, keepdims=True)
                do_ins = best > cur_th
                eq_min = (t_arr == cur_th) & (lane128 < k)
                min_pos = jnp.min(
                    jnp.where(eq_min, lane128, jnp.int32(128)),
                    axis=-1,
                    keepdims=True,
                )
                t_arr = jnp.where(do_ins & (lane128 == min_pos), best, t_arr)
                cand = jnp.where(cand == best, sentinel, cand)
                new_th = jnp.min(t_arr, axis=-1, keepdims=True)
                return (cand, t_arr, new_th)

            _, cur_top, th = lax.while_loop(
                inner_cond, inner_body, (cand0, cur_top, th)
            )
            lmax_next = jnp.max(tk_next, axis=1)
            return (tk_next, cur_top, th, lmax_next)

        _, top, _, _ = lax.while_loop(
            outer_cond, outer_body, (tile_keys, top, thresh, lane_max)
        )
        out_keys[pl.ds(rs, _SUB_ROWS), :] = top

    for ti in range(n_tiles):
        slot = ti % 2
        copies[slot].wait()
        if ti + 1 < n_tiles:
            copies[(ti + 1) % 2] = start_tile(ti + 1)
        base_id = ti * v_tile
        if ti < n_full:
            width = v_tile
            tile_valid = max(0, min(v_tile, v_valid - base_id))
            w_tile = w_ring[slot]
        else:
            # Round partial tail width up to a multiple of 1024 (8 * 128) so
            # tile_keys [8, n_chunks128, 128] always has second-minor % 8 == 0
            # inside lax.while_loop and BF16 VMEM slices stay 16-row aligned.
            width = min(v_tile, -(-v_rem // 1024) * 1024)
            tile_valid = max(0, min(v_rem, v_valid - base_id))
            if width > v_rem:
                w_ring[slot, pl.ds(v_rem, width - v_rem), :] = jnp.zeros(
                    (width - v_rem, h), jnp.bfloat16
                )
            w_tile = w_ring[slot, pl.ds(0, width), :]
        if tile_valid == 0:
            continue
        for rb in range(n_rb):
            r0 = rb * bm
            logits_bm = lax.dot_general(
                x_vm[pl.ds(r0, bm), :],
                w_tile,
                dimension_numbers=nt,
                preferred_element_type=jnp.float32,
            ).astype(jnp.bfloat16)
            for si in range(n_sub):
                s0 = si * _SUB_ROWS
                merge_subblock(
                    r0 + s0,
                    logits_bm[s0 : s0 + _SUB_ROWS, :],
                    base_id,
                    tile_valid,
                    width,
                )


def _fallback_lmhead_topk(
    x: jax.Array, w: jax.Array, *, k: int, num_pad: int
) -> tuple[jax.Array, jax.Array]:
    """Exact BF16 fallback when tokens > MAX_TOKENS (keeps one traced graph)."""
    v_shard = w.shape[0]
    logits = lax.dot_general(
        x, w, dimension_numbers=(((1,), (1,)), ((), ())), preferred_element_type=jnp.float32
    ).astype(jnp.bfloat16)
    if num_pad > 0:
        valid = jnp.arange(v_shard, dtype=jnp.int32)[None, :] < (v_shard - num_pad)
        logits = jnp.where(valid, logits, jnp.bfloat16(-jnp.inf))
    vals, ids = lax.top_k(logits.astype(jnp.float32), k)
    return vals, ids.astype(jnp.int32)


def fused_lmhead_topk(
    x: jax.Array,
    w: jax.Array,
    *,
    k: int,
    num_pad: int = 0,
    v_tile: int = DEFAULT_V_TILE,
    interpret: bool = False,
) -> tuple[jax.Array, jax.Array]:
    """Compute per-rank top-k `(values_f32 [T, k], local_ids_i32 [T, k])` of
    `x [T, H] @ w [V_shard, H]^T` (BF16 logits) without materializing `[T, V_shard]`
    in HBM for decode sizes `T <= MAX_TOKENS`."""
    tokens, h = x.shape
    v_shard, h_w = w.shape
    if (
        tokens > MAX_TOKENS
        or h != h_w
        or h % 128 != 0
        or v_shard % 16 != 0
        or v_shard > MAX_VOCAB_SHARD
        or k < 1
        or k > MAX_K
        or k > v_shard - num_pad
        or x.dtype != jnp.bfloat16
        or w.dtype != jnp.bfloat16
    ):
        return _fallback_lmhead_topk(x, w, k=k, num_pad=num_pad)

    pad = (-tokens) % 16
    t_pad = tokens + pad
    x_in = jnp.pad(x, ((0, pad), (0, 0))) if pad else x
    v_tile_eff = min(v_tile, max(1024, (v_shard // 1024) * 1024)) if v_shard >= 1024 else v_tile
    v_valid = v_shard - num_pad

    keys_full = pl.pallas_call(
        functools.partial(
            _pallas_kernel,
            v_shard=v_shard,
            v_valid=v_valid,
            k=k,
            v_tile=v_tile_eff,
        ),
        out_shape=jax.ShapeDtypeStruct((t_pad, 128), jnp.int32),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=0,
            in_specs=[
                pl.BlockSpec(memory_space=pltpu.VMEM),
                pl.BlockSpec(memory_space=pltpu.HBM),
            ],
            out_specs=pl.BlockSpec(memory_space=pltpu.VMEM),
            scratch_shapes=[
                pltpu.VMEM((2, v_tile_eff, h), jnp.bfloat16),
                pltpu.SemaphoreType.DMA((2,)),
            ],
        ),
        name=f"fused_lmhead_topk-t_{t_pad}-h_{h}-v_{v_shard}-k_{k}-vt_{v_tile_eff}",
        interpret=pltpu.InterpretParams() if interpret else False,
    )(x_in, w)
    keys = keys_full[:tokens, :k]
    return unpack_bf16_keys(keys)
