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
"""DeepSpeed-Ulysses head->token all-to-all for Ergo SP prefill (P-ULYSSES-wo).

Inside ``shard_map`` over the TP/EP axis, mesh position ``p`` holds this
rank's attention heads for every row (``[T, D]``, ``D = num_heads * head_dim /
N``) and TP rank ``order[p]``. The all-to-all returns its own token shard with
every head (``[T / N, N * D]``) so a replicated ``wo`` can run on own rows
without a reduce-scatter.

Ownership matches ``ErgoSPHierReduceScatter``: mesh position ``p`` ends up with
token chunk ``order[p]``. Head column blocks come back in TP-rank order, which
is the row order of the full ``wo`` weight.
"""

import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


def invert_order(order: tuple[int, ...]) -> tuple[int, ...]:
    """``inv[order[p]] == p``."""
    inv = [0] * len(order)
    for pos, rank in enumerate(order):
        inv[int(rank)] = int(pos)
    return tuple(inv)


def ulysses_wo_col_slices(
    order: tuple[int, ...],
    width_per_rank: int,
) -> list[tuple[int, int]]:
    """Column ``(start, length)`` slices into ``wo.weight`` for ``wo_rep``.

    Packs ``wo.weight`` (shape ``[H, N * width_per_rank]``) so input column
    block ``i`` matches the heads arriving from mesh position ``i`` (TP rank
    ``order[i]``) after ``all_to_all``. Eliminates the post-``all_to_all``
    column-block un-permutation copy in the forward pass while keeping
    per-output-channel (and 128/256/512-block) quantization invariant.
    """
    order_t = tuple(int(r) for r in order)
    n = len(order_t)
    if sorted(order_t) != list(range(n)):
        raise ValueError(f"order={order_t} is not a permutation of range({n})")
    return [(r * width_per_rank, width_per_rank) for r in order_t]


def _pick_chunk_tile(ts: int, candidates: tuple[int, ...] = (256, 128, 64, 32, 16, 8)) -> int | None:
    for cand in candidates:
        if ts >= cand and ts % cand == 0:
            return cand
    return None


def _build_chunk_tile_table(perm: tuple[int, ...], tiles_per_chunk: int) -> jax.Array:
    """Flat SMEM lookup table mapping output 64-row tile index -> source 64-row tile index."""
    n = len(perm)
    tbl = np.empty((n * tiles_per_chunk,), dtype=np.int32)
    for dst_chunk, src_chunk in enumerate(perm):
        base_dst = dst_chunk * tiles_per_chunk
        base_src = src_chunk * tiles_per_chunk
        for t in range(tiles_per_chunk):
            tbl[base_dst + t] = base_src + t
    return jnp.asarray(tbl, dtype=jnp.int32)


def pallas_chunk_permute_bf16(
    x: jax.Array,
    order_t: tuple[int, ...],
    *,
    interpret: bool = False,
) -> jax.Array:
    """Single-pass DMA chunk permute ``[N*ts, W] -> [N*ts, W]`` (0-ULP bit-exact).

    Replaces XLA's ``16x slice + 15x dynamic-update-slice`` chain with one
    ``PrefetchScalarGridSpec`` Pallas DMA pass.
    """
    n = len(order_t)
    rows, width = x.shape
    ts = rows // n
    bt = _pick_chunk_tile(ts)
    assert bt is not None
    tiles = ts // bt
    ord_arr = jnp.asarray(order_t, dtype=jnp.int32)

    def _body(ord_s, x_ref, o_ref):
        del ord_s
        r_step = 64 if bt > 64 else bt
        for r0 in range(0, bt, r_step):
            r_sl = pl.ds(r0, r_step)
            o_ref[r_sl, :] = x_ref[r_sl, :]

    return pl.pallas_call(
        _body,
        out_shape=jax.ShapeDtypeStruct((rows, width), x.dtype),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(n, tiles),
            in_specs=[
                pl.BlockSpec(
                    (bt, width),
                    lambda j, t, ord_s: (ord_s[j] * tiles + t, 0),
                )
            ],
            out_specs=pl.BlockSpec(
                (bt, width),
                lambda j, t, ord_s: (j * tiles + t, 0),
            ),
        ),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "parallel"),
        ),
        interpret=interpret,
        name=f"ulysses_chunk_permute_bf16_b{bt}_w{width}",
    )(ord_arr, x)


def pallas_chunk_permute_fp8_quant(
    x: jax.Array,
    order_t: tuple[int, ...],
    *,
    interpret: bool = False,
) -> tuple[jax.Array, jax.Array]:
    """Fused chunk-permute + per-row e4m3fn quantize ``[N*ts, W] -> (u8[N*ts, W], f32[N, ts])``.

    Strictly 0-ULP bit-exact vs ``jax.jit(quantize_tensor)`` + chunk permute.
    Writes ``(128, W)`` uint8 tiles (exact multiple of TPU7x ``T(32,128)``) and
    ``(8, 128)`` float32 scale tiles (zero minor-dim-1 bloat, zero 1D memrefs).
    """
    n = len(order_t)
    rows, width = x.shape
    ts = rows // n
    assert rows % 1024 == 0 and ts % 64 == 0 and width % 128 == 0
    tiles64 = ts // 64
    tbl_arr = _build_chunk_tile_table(order_t, tiles64)
    fp8_max = float(jnp.finfo(jnp.float8_e4m3fn).max)
    fp8_min = float(jnp.finfo(jnp.float8_e4m3fn).min)

    def _body(tbl_s, x0_ref, x1_ref, u8_ref, s_ref):
        del tbl_s
        r8 = pl.program_id(1)
        # Process 32 rows at a time (<= 32 live VREGs, zero VMEM register spill)
        # directly from x0_ref (rows 0..63) and x1_ref (rows 64..127).
        s_parts = []
        for half_idx, src_ref in enumerate((x0_ref, x1_ref)):
            dst_base = half_idx * 64
            for r0 in (0, 32):
                r_sl = pl.ds(r0, 32)
                xv = src_ref[r_sl, :]
                xf = xv.astype(jnp.float32)
                abs_max = jnp.max(jnp.abs(xv), axis=1, keepdims=True).astype(
                    jnp.float32
                )
                scale = abs_max / fp8_max
                scale = jnp.where(scale == jnp.float32(0.0), jnp.float32(1.0), scale)
                xq = jnp.clip(xf / scale, fp8_min, fp8_max).astype(jnp.float8_e4m3fn)
                u8_ref[pl.ds(dst_base + r0, 32), :] = jax.lax.bitcast_convert_type(
                    xq, jnp.uint8
                )
                s_parts.append(scale)
        s_ref[pl.ds(r8, 1), :] = jnp.concatenate(s_parts, axis=0).T

    u8_out, s_2d = pl.pallas_call(
        _body,
        out_shape=(
            jax.ShapeDtypeStruct((rows, width), jnp.uint8),
            jax.ShapeDtypeStruct((rows // 128, 128), jnp.float32),
        ),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(rows // 1024, 8),
            in_specs=[
                pl.BlockSpec(
                    (64, width),
                    lambda b8, r8, tbl_s: (tbl_s[(b8 * 8 + r8) * 2], 0),
                ),
                pl.BlockSpec(
                    (64, width),
                    lambda b8, r8, tbl_s: (tbl_s[(b8 * 8 + r8) * 2 + 1], 0),
                ),
            ],
            out_specs=(
                pl.BlockSpec((128, width), lambda b8, r8, tbl_s: (b8 * 8 + r8, 0)),
                pl.BlockSpec((8, 128), lambda b8, r8, tbl_s: (b8, 0)),
            ),
        ),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "arbitrary"),
        ),
        interpret=interpret,
        name=f"ulysses_chunk_permute_fp8_w{width}",
    )(tbl_arr, x, x)
    return u8_out, s_2d.reshape(n, ts)


def pallas_qkv_pre_fp8_quant(
    x: jax.Array,
    n: int,
    q_per_rank: int,
    kv_per_rank: int,
    *,
    interpret: bool = False,
) -> tuple[jax.Array, jax.Array]:
    """Single-pass 2D FP8 QKV pre-A2A quantizer ``[ts, N*(q+kv)] -> (u8, f32[N, 2*ts])``.

    Packs each 64-row tile's ``(64 Q scales, 64 KV scales)`` into one exact
    ``(1, 128)`` row of ``s_packed[N*tiles, 128]`` (zero padding, zero 3D reshape).
    """
    ts, total_w = x.shape
    block_w = q_per_rank + kv_per_rank
    bt = 64
    assert (
        total_w == n * block_w
        and ts % bt == 0
        and (n * (ts // bt)) % 8 == 0
        and q_per_rank % 128 == 0
        and kv_per_rank % 128 == 0
    )
    tiles = ts // bt
    fp8_max = float(jnp.finfo(jnp.float8_e4m3fn).max)
    fp8_min = float(jnp.finfo(jnp.float8_e4m3fn).min)

    def _body(x_ref, u8_ref, s_ref):
        t = pl.program_id(0)
        r = pl.program_id(1)
        # Sub-tile 64 rows as 2x32 and process Q & KV
        # sequentially to eliminate live 84.1V/116.1V spill -> 32.1V/48.1V (gt16=0).
        q_scs = []
        kv_scs = []
        for r0 in (0, 32):
            rsl = pl.ds(r0, 32)
            qv = x_ref[rsl, pl.ds(0, q_per_rank)]
            q_abs = jnp.max(jnp.abs(qv), axis=1, keepdims=True).astype(jnp.float32)
            q_sc = q_abs / fp8_max
            q_sc = jnp.where(q_sc == jnp.float32(0.0), jnp.float32(1.0), q_sc)
            q_q = jnp.clip(
                qv.astype(jnp.float32) / q_sc, fp8_min, fp8_max
            ).astype(jnp.float8_e4m3fn)
            u8_ref[rsl, pl.ds(0, q_per_rank)] = jax.lax.bitcast_convert_type(
                q_q, jnp.uint8
            )
            q_scs.append(q_sc)

            kvv = x_ref[rsl, pl.ds(q_per_rank, kv_per_rank)]
            kv_abs = jnp.max(jnp.abs(kvv), axis=1, keepdims=True).astype(jnp.float32)
            kv_sc = kv_abs / fp8_max
            kv_sc = jnp.where(kv_sc == jnp.float32(0.0), jnp.float32(1.0), kv_sc)
            kv_q = jnp.clip(
                kvv.astype(jnp.float32) / kv_sc, fp8_min, fp8_max
            ).astype(jnp.float8_e4m3fn)
            u8_ref[rsl, pl.ds(q_per_rank, kv_per_rank)] = jax.lax.bitcast_convert_type(
                kv_q, jnp.uint8
            )
            kv_scs.append(kv_sc)

        s_ref[pl.ds(r * tiles + t, 1), :] = jnp.concatenate(
            [q_scs[0], q_scs[1], kv_scs[0], kv_scs[1]], axis=0
        ).T

    u8_out, s_packed = pl.pallas_call(
        _body,
        out_shape=(
            jax.ShapeDtypeStruct((ts, total_w), jnp.uint8),
            jax.ShapeDtypeStruct((n * tiles, 128), jnp.float32),
        ),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=0,
            grid=(tiles, n),
            in_specs=[pl.BlockSpec((bt, block_w), lambda t, r: (t, r))],
            out_specs=(
                pl.BlockSpec((bt, block_w), lambda t, r: (t, r)),
                pl.BlockSpec((n * tiles, 128), lambda t, r: (0, 0)),
            ),
        ),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary", "arbitrary"),
        ),
        interpret=interpret,
        name=f"ulysses_qkv_pre_fp8_b{bt}",
    )(x)
    q_s = s_packed[:, :bt].reshape(n, ts)
    kv_s = s_packed[:, bt:].reshape(n, ts)
    return u8_out, jnp.concatenate([q_s, kv_s], axis=1)


def pallas_qkv_select_concat_unpermute_bf16(
    y: jax.Array,
    partner_kv: jax.Array,
    own_is_k: jax.Array,
    inv_t: tuple[int, ...],
    q_per_rank: int,
    kv_per_rank: int,
    *,
    interpret: bool = False,
) -> jax.Array:
    """Fused QKV post-A2A K/V select + ``[Q|K|V]`` concat + logical token un-permute (0-ULP).

    Replaces 5 intermediate HBM materializations + ``16x slice + 15x DUS`` with
    one single fused DMA pass reading ``y`` and ``partner_kv`` directly in logical
    token order.
    """
    n = len(inv_t)
    rows = y.shape[0]
    ts = rows // n
    bt = _pick_chunk_tile(ts)
    assert bt is not None and q_per_rank % 128 == 0 and kv_per_rank % 128 == 0
    tiles = ts // bt
    inv_arr = jnp.asarray(inv_t, dtype=jnp.int32)
    flag_arr = own_is_k.astype(jnp.int32).reshape((1,))

    def _body(inv_s, fl_s, y_ref, pkv_ref, o_ref):
        del inv_s
        is_k = fl_s[0] != jnp.int32(0)
        r_step = 64 if bt > 64 else bt
        for r0 in range(0, bt, r_step):
            r_sl = pl.ds(r0, r_step)
            yv = y_ref[r_sl, :]
            qv = yv[:, :q_per_rank]
            own_v = yv[:, q_per_rank:]
            part_v = pkv_ref[r_sl, :]
            o_ref[r_sl, :q_per_rank] = qv
            o_ref[r_sl, q_per_rank : q_per_rank + kv_per_rank] = jnp.where(
                is_k, own_v, part_v
            )
            o_ref[r_sl, q_per_rank + kv_per_rank :] = jnp.where(
                is_k, part_v, own_v
            )

    return pl.pallas_call(
        _body,
        out_shape=jax.ShapeDtypeStruct((rows, q_per_rank + 2 * kv_per_rank), y.dtype),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=2,
            grid=(n, tiles),
            in_specs=[
                pl.BlockSpec(
                    (bt, q_per_rank + kv_per_rank),
                    lambda r, t, inv_s, fl_s: (inv_s[r] * tiles + t, 0),
                ),
                pl.BlockSpec(
                    (bt, kv_per_rank),
                    lambda r, t, inv_s, fl_s: (inv_s[r] * tiles + t, 0),
                ),
            ],
            out_specs=pl.BlockSpec(
                (bt, q_per_rank + 2 * kv_per_rank),
                lambda r, t, inv_s, fl_s: (r * tiles + t, 0),
            ),
        ),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "parallel"),
        ),
        interpret=interpret,
        name=f"ulysses_qkv_unperm_bf16_b{bt}",
    )(inv_arr, flag_arr, y, partner_kv)


def pallas_qkv_dequant_select_concat_unpermute_fp8(
    u8_recv: jax.Array,
    partner_kv_u8: jax.Array,
    q_s: jax.Array,
    k_s: jax.Array,
    v_s: jax.Array,
    own_is_k: jax.Array,
    inv_t: tuple[int, ...],
    q_per_rank: int,
    kv_per_rank: int,
    out_dtype: jnp.dtype,
    *,
    interpret: bool = False,
) -> jax.Array:
    """Fused FP8 QKV post-A2A dequant + K/V select + ``[Q|K|V]`` concat + un-permute (0-ULP).

    Uses ``(8, 128)``-native scale tiles and ``(128, W)`` uint8 tiles (zero 1D
    memrefs, zero unaligned dynamic offsets).
    """
    n = len(inv_t)
    rows = u8_recv.shape[0]
    ts = rows // n
    assert (
        rows % 1024 == 0
        and ts % 64 == 0
        and q_per_rank % 128 == 0
        and kv_per_rank % 128 == 0
    )
    tiles64 = ts // 64
    inv_tbl_arr = _build_chunk_tile_table(inv_t, tiles64)
    inv_arr = jnp.asarray(inv_t, dtype=jnp.int32)
    flag_arr = own_is_k.astype(jnp.int32).reshape((1,))
    qs_2d = jnp.take(q_s, inv_arr, axis=0).reshape(rows // 128, 128)
    ks_2d = jnp.take(k_s, inv_arr, axis=0).reshape(rows // 128, 128)
    vs_2d = jnp.take(v_s, inv_arr, axis=0).reshape(rows // 128, 128)

    def _body(tbl_s, fl_s, u0_ref, u1_ref, p0_ref, p1_ref, qs_ref, ks_ref, vs_ref, o_ref):
        del tbl_s
        r8 = pl.program_id(1)
        qs_all = qs_ref[pl.ds(r8, 1), :].T
        ks_all = ks_ref[pl.ds(r8, 1), :].T
        vs_all = vs_ref[pl.ds(r8, 1), :].T
        is_k = fl_s[0] != jnp.int32(0)
        # Sub-tile 32 rows at a time (<= 32 live VREGs, zero VMEM register spill)
        # directly from u0_ref/p0_ref (rows 0..63) and u1_ref/p1_ref (rows 64..127).
        for half_idx, (u_ref, p_ref) in enumerate(((u0_ref, p0_ref), (u1_ref, p1_ref))):
            dst_base = half_idx * 64
            for r0 in (0, 32):
                r_sl = pl.ds(r0, 32)
                dst_sl = pl.ds(dst_base + r0, 32)
                s_sl = slice(dst_base + r0, dst_base + r0 + 32)
                qs = qs_all[s_sl, :]
                ks = ks_all[s_sl, :]
                vs = vs_all[s_sl, :]
                uv = u_ref[r_sl, :]
                pkv = p_ref[r_sl, :]
                qu8 = uv[:, :q_per_rank]
                own_u8 = uv[:, q_per_rank:]
                ku8 = jnp.where(is_k, own_u8, pkv)
                vu8 = jnp.where(is_k, pkv, own_u8)
                o_ref[dst_sl, :q_per_rank] = (
                    jax.lax.bitcast_convert_type(qu8, jnp.float8_e4m3fn).astype(
                        jnp.float32
                    )
                    * qs
                ).astype(out_dtype)
                o_ref[dst_sl, q_per_rank : q_per_rank + kv_per_rank] = (
                    jax.lax.bitcast_convert_type(ku8, jnp.float8_e4m3fn).astype(
                        jnp.float32
                    )
                    * ks
                ).astype(out_dtype)
                o_ref[dst_sl, q_per_rank + kv_per_rank :] = (
                    jax.lax.bitcast_convert_type(vu8, jnp.float8_e4m3fn).astype(
                        jnp.float32
                    )
                    * vs
                ).astype(out_dtype)

    return pl.pallas_call(
        _body,
        out_shape=jax.ShapeDtypeStruct((rows, q_per_rank + 2 * kv_per_rank), out_dtype),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=2,
            grid=(rows // 1024, 8),
            in_specs=[
                pl.BlockSpec(
                    (64, q_per_rank + kv_per_rank),
                    lambda b8, r8, tbl_s, fl_s: (tbl_s[(b8 * 8 + r8) * 2], 0),
                ),
                pl.BlockSpec(
                    (64, q_per_rank + kv_per_rank),
                    lambda b8, r8, tbl_s, fl_s: (tbl_s[(b8 * 8 + r8) * 2 + 1], 0),
                ),
                pl.BlockSpec(
                    (64, kv_per_rank),
                    lambda b8, r8, tbl_s, fl_s: (tbl_s[(b8 * 8 + r8) * 2], 0),
                ),
                pl.BlockSpec(
                    (64, kv_per_rank),
                    lambda b8, r8, tbl_s, fl_s: (tbl_s[(b8 * 8 + r8) * 2 + 1], 0),
                ),
                pl.BlockSpec((8, 128), lambda b8, r8, tbl_s, fl_s: (b8, 0)),
                pl.BlockSpec((8, 128), lambda b8, r8, tbl_s, fl_s: (b8, 0)),
                pl.BlockSpec((8, 128), lambda b8, r8, tbl_s, fl_s: (b8, 0)),
            ],
            out_specs=pl.BlockSpec(
                (128, q_per_rank + 2 * kv_per_rank),
                lambda b8, r8, tbl_s, fl_s: (b8 * 8 + r8, 0),
            ),
        ),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "parallel"),
        ),
        interpret=interpret,
        name="ulysses_qkv_dequant_unperm_fp8",
    )(inv_tbl_arr, flag_arr, u8_recv, u8_recv, partner_kv_u8, partner_kv_u8, qs_2d, ks_2d, vs_2d)


def make_ulysses_heads_to_tokens(
    order: tuple[int, ...],
    axis_name: str,
    *,
    fp8_wire: bool = False,
    fast_permute: bool = False,
    weight_in_mesh_order: bool = False,
    cube3d_16: bool = False,
    cube3d_fp8_wire: bool | None = None,
    mesh_to_phys_chip: tuple[int, ...] | None = None,
    interpret: bool | pltpu.InterpretParams = False,
):
    """Build the ``shard_map`` body ``[T, D] -> [T / N, N * D]``.

    When ``fp8_wire=True`` (opt-in via ``ERGO_PREFILL_ULYSSES_WO_FP8=1``),
    each rank dynamically quantizes its ``[T, D]`` attention output per-row to
    ``(uint8[T, D], float32[T, 1])`` (e4m3fn bits + per-row scale) before the
    ``all_to_all`` — halving ICI bytes while providing 16x finer block-D scale
    granularity before ``wo_rep`` — and dequantizes each rank's head block back
    to the input dtype after arrival.

    When ``cube3d_16=True`` and ``fp8_wire=False`` (opt-in via
    ``ERGO_ULYSSES_CUBE3D_A2A_16=1``), dispatches 16-core TPU7x BF16 inputs to
    the 0-ULP 6-stage pipelined 4D-hypercube Pallas kernel, fusing chunk
    permutation and mesh/TP-rank column layout with zero extra HBM passes.

    When ``fast_permute=True`` (opt-in via ``ERGO_PREFILL_ULYSSES_FAST_PERMUTE=1``),
    replaces XLA's ``16x slice + 15x DUS`` chunk-permute and 3D FP8 dequant copies
    with single-pass Pallas DMA kernels. When ``weight_in_mesh_order=True``,
    leaves output column blocks in mesh order ``order[i]`` to match column-packed
    ``wo_rep.weight``, eliminating post-A2A permutation completely.
    """
    order_t = tuple(int(r) for r in order)
    n = len(order_t)
    inv = invert_order(order_t)
    identity = order_t == tuple(range(n))

    def _local(x: jax.Array) -> jax.Array:
        rows, width = x.shape
        ts = rows // n
        if cube3d_16:
            from vllm_torchtpu.kernels.collectives.ulysses_cube3d_16 import (
                supports_ulysses_cube3d_wo_16,
                ulysses_cube3d_fp8_wire_enabled,
                ulysses_cube3d_heads_to_tokens_16,
            )

            use_cube3d_fp8 = (
                ulysses_cube3d_fp8_wire_enabled(is_qkv=False)
                if cube3d_fp8_wire is None
                else bool(cube3d_fp8_wire)
            )
            if use_cube3d_fp8 and supports_ulysses_cube3d_wo_16(
                rows, width, x.dtype, n, fp8_wire=True
            ):
                return ulysses_cube3d_heads_to_tokens_16(
                    x,
                    order=order_t,
                    axis_name=axis_name,
                    mesh_to_phys_chip=mesh_to_phys_chip,
                    weight_in_mesh_order=weight_in_mesh_order,
                    fp8_wire=True,
                    interpret=interpret,
                )
            if (
                (not fp8_wire or use_cube3d_fp8)
                and supports_ulysses_cube3d_wo_16(
                    rows, width, x.dtype, n, fp8_wire=False
                )
            ):
                return ulysses_cube3d_heads_to_tokens_16(
                    x,
                    order=order_t,
                    axis_name=axis_name,
                    mesh_to_phys_chip=mesh_to_phys_chip,
                    weight_in_mesh_order=weight_in_mesh_order,
                    fp8_wire=False,
                    interpret=interpret,
                )
        if not fp8_wire:
            if not identity:
                # Block j of the send buffer goes to mesh position j, which owns
                # token chunk order[j].
                if (
                    fast_permute
                    and width % 128 == 0
                    and _pick_chunk_tile(ts) is not None
                ):
                    x = pallas_chunk_permute_bf16(x, order_t, interpret=interpret)
                else:
                    x = jnp.concatenate(
                        [x[o * ts : (o + 1) * ts] for o in order_t], axis=0
                    )
            # Column block i of y came from mesh position i (TP rank order[i]).
            y = jax.lax.all_to_all(x, axis_name, 0, 1, tiled=True)
            if not identity and not weight_in_mesh_order:
                y = jnp.concatenate(
                    [y[:, inv[q] * width : (inv[q] + 1) * width] for q in range(n)],
                    axis=1,
                )
            return y

        from vllm_torchtpu.kernels.quantized_matmul.util import quantize_tensor

        orig_dtype = x.dtype
        if (
            fast_permute
            and rows % 1024 == 0
            and ts % 64 == 0
            and width % 128 == 0
        ):
            x_u8, s_2d = pallas_chunk_permute_fp8_quant(
                x, order_t, interpret=interpret
            )
        else:
            x_fp8, x_scale = quantize_tensor(x, jnp.float8_e4m3fn)
            x_u8 = jax.lax.bitcast_convert_type(x_fp8, jnp.uint8)
            # Pack scales as dense [n, ts] f32 instead of [n*ts, 1] so TPU7x T(8,128)
            # tiling does not pad minor dim 1 -> 128 (123x smaller ICI payload:
            # 106.5 KB vs 13.11 MB at T=25600, 0-ULP bit-exact).
            s_2d = x_scale.reshape(n, ts)
            if not identity:
                x_u8 = jnp.concatenate(
                    [x_u8[o * ts : (o + 1) * ts] for o in order_t], axis=0
                )
                s_2d = jnp.concatenate([s_2d[o : o + 1] for o in order_t], axis=0)
        y_u8 = jax.lax.all_to_all(x_u8, axis_name, 0, 1, tiled=True)
        y_s2d = jax.lax.all_to_all(s_2d, axis_name, 0, 0, tiled=False)
        y_fp8 = jax.lax.bitcast_convert_type(y_u8, jnp.float8_e4m3fn)
        y_blocks = (
            y_fp8.reshape(ts, n, width).astype(jnp.float32)
            * y_s2d.T[:, :, None]
        ).astype(orig_dtype)
        if not identity and not weight_in_mesh_order:
            return jnp.concatenate(
                [y_blocks[:, inv[q], :] for q in range(n)], axis=1
            )
        return y_blocks.reshape(ts, n * width)

    return _local


def validate_ulysses_qkv_2rep_order(order: tuple[int, ...]) -> bool:
    """Return True iff adjacent mesh pairs ``(2j, 2j+1)`` share a KV head.

    Under 2x KV-head replication (e.g. Ergo 8c TP=16 with 8 KV heads), TP ranks
    ``2k`` and ``2k+1`` share KV head ``k``. Adjacent mesh positions ``(2j, 2j+1)``
    sit on the two TensorCores of the same TPU7x chip, so asserting
    ``order[2j] // 2 == order[2j + 1] // 2`` guarantees the K<->V ``ppermute``
    is 100% intra-chip for every pair.
    """
    n = len(order)
    if n < 2 or n % 2 != 0:
        return False
    order_i = [int(r) for r in order]
    if sorted(order_i) != list(range(n)):
        return False
    return all(order_i[2 * j] // 2 == order_i[2 * j + 1] // 2 for j in range(n // 2))


def ulysses_qkv_2rep_row_slices(
    order: tuple[int, ...],
    q_per_rank: int,
    kv_per_rank: int,
) -> list[tuple[int, int]]:
    """Row ``(start, length)`` slices into fused ``[Q | K | V]`` for ``wqkv_rep``.

    Packs ``wqkv.weight`` (shape ``[N*q_per_rank + N*kv_per_rank, H]``) into
    ``N`` contiguous blocks of width ``q_per_rank + kv_per_rank`` ordered by
    destination mesh position ``j`` (TP rank ``r = order[j]``):
      - even TP rank ``r = 2k``   -> ``[Q_r (q_per_rank) | K_k (kv_per_rank)]``
      - odd  TP rank ``r = 2k+1`` -> ``[Q_r (q_per_rank) | V_k (kv_per_rank)]``

    Ordering blocks directly by ``order`` at weight-load time eliminates any
    pre-``all_to_all`` column permutation copy in the forward pass.
    """
    order_t = tuple(int(r) for r in order)
    if not validate_ulysses_qkv_2rep_order(order_t):
        raise ValueError(
            f"order={order_t} does not pair same-KV-head TP ranks on adjacent mesh positions"
        )
    n = len(order_t)
    q_total = n * q_per_rank
    kv_total = (n // 2) * kv_per_rank
    slices: list[tuple[int, int]] = []
    for r in order_t:
        slices.append((r * q_per_rank, q_per_rank))
        kv_idx = r // 2
        kv_base = q_total if (r % 2 == 0) else (q_total + kv_total)
        slices.append((kv_base + kv_idx * kv_per_rank, kv_per_rank))
    return slices


def make_ulysses_tokens_to_qkv_2rep(
    order: tuple[int, ...],
    axis_name: str,
    q_per_rank: int,
    kv_per_rank: int,
    *,
    fp8_wire: bool = False,
    weight_in_mesh_order: bool = True,
    fast_permute: bool = False,
    cube3d_16: bool = False,
    cube3d_fp8_wire: bool | None = None,
    mesh_to_phys_chip: tuple[int, ...] | None = None,
    interpret: bool | pltpu.InterpretParams = False,
):
    """Build the ``shard_map`` body ``[ts, N*(q+kv)] -> [N*ts, q + 2*kv]``.

    Opt-in ``ERGO_PREFILL_ULYSSES_QKV`` (``bf16`` 0-ULP bit-exact or ``fp8``
    separate-Q/KV dense-scale wire). Mesh position ``p`` starts with its SP
    token chunk ``order[p]`` projected by replicated ``wqkv_rep`` into ``N``
    non-duplicated blocks ``[Q_r | K_{r//2}]`` (even TP rank ``r``) or
    ``[Q_r | V_{r//2}]`` (odd TP rank ``r``).

    1. One uniform ``all_to_all`` (split axis 1, concat axis 0) routes each
       rank's ``[T, q + kv]`` block to its owning TP rank.
    2. One 100% intra-chip ``ppermute`` between adjacent mesh positions
       ``(2j <-> 2j+1)`` exchanges ``K_{r//2} <-> V_{r//2}``.
    3. K/V slot assignment is keyed strictly off TP rank parity
       (``order[mesh_pos] % 2 == 0``), so flipped Gray pairs like ``(3, 2)``
       assign K and V identically to ``QKVParallelLinear``.
    4. When ``cube3d_16=True`` and ``fp8_wire=False`` (opt-in
       ``ERGO_ULYSSES_CUBE3D_A2A_16=1``), replaces steps 1-3 and the un-permute
       copy with one 6-stage pipelined 4D-hypercube Pallas kernel (0-ULP).
    5. When ``fast_permute=True`` (opt-in ``ERGO_PREFILL_ULYSSES_FAST_PERMUTE=1``),
       fuses pre-A2A FP8 quant and post-A2A dequant/K-V-select/concat/un-permute
       into single-pass Pallas DMA kernels (0-ULP bit-exact).
    """
    order_t = tuple(int(r) for r in order)
    if not validate_ulysses_qkv_2rep_order(order_t):
        raise ValueError(
            f"order={order_t} does not pair same-KV-head TP ranks on adjacent mesh positions"
        )
    n = len(order_t)
    inv = invert_order(order_t)
    identity = order_t == tuple(range(n))
    block_w = q_per_rank + kv_per_rank
    pair_perm = [(2 * j, 2 * j + 1) for j in range(n // 2)] + [
        (2 * j + 1, 2 * j) for j in range(n // 2)
    ]
    is_even_tp_rank_tuple = tuple(o % 2 == 0 for o in order_t)

    def _local(
        x: jax.Array, own_is_k_1d: jax.Array | None = None
    ) -> jax.Array:
        ts, total_w = x.shape
        if total_w != n * block_w:
            raise ValueError(
                f"Expected input width {n * block_w} ({n} * {block_w}), got {total_w}"
            )
        if cube3d_16:
            from vllm_torchtpu.kernels.collectives.ulysses_cube3d_16 import (
                supports_ulysses_cube3d_qkv_16,
                ulysses_cube3d_fp8_wire_enabled,
                ulysses_cube3d_tokens_to_qkv_2rep_16,
            )

            use_cube3d_fp8 = (
                ulysses_cube3d_fp8_wire_enabled(is_qkv=True)
                if cube3d_fp8_wire is None
                else bool(cube3d_fp8_wire)
            )
            if use_cube3d_fp8 and supports_ulysses_cube3d_qkv_16(
                ts, q_per_rank, kv_per_rank, x.dtype, n, fp8_wire=True
            ):
                return ulysses_cube3d_tokens_to_qkv_2rep_16(
                    x,
                    order=order_t,
                    axis_name=axis_name,
                    q_per_rank=q_per_rank,
                    kv_per_rank=kv_per_rank,
                    mesh_to_phys_chip=mesh_to_phys_chip,
                    weight_in_mesh_order=weight_in_mesh_order,
                    fp8_wire=True,
                    interpret=interpret,
                )
            if (
                (not fp8_wire or use_cube3d_fp8)
                and supports_ulysses_cube3d_qkv_16(
                    ts, q_per_rank, kv_per_rank, x.dtype, n, fp8_wire=False
                )
            ):
                return ulysses_cube3d_tokens_to_qkv_2rep_16(
                    x,
                    order=order_t,
                    axis_name=axis_name,
                    q_per_rank=q_per_rank,
                    kv_per_rank=kv_per_rank,
                    mesh_to_phys_chip=mesh_to_phys_chip,
                    weight_in_mesh_order=weight_in_mesh_order,
                    fp8_wire=False,
                    interpret=interpret,
                )
        if not weight_in_mesh_order and not identity:
            x = jnp.concatenate(
                [x[:, o * block_w : (o + 1) * block_w] for o in order_t], axis=1
            )
        # Avoid bare jax.lax.axis_index(axis_name) inside pallas.jax_op SPMD:
        # XLA SPMD rejects stablehlo.partition_id ("partitionId instruction is
        # not supported for SPMD partitioning"). Prefer the pre-allocated
        # 1-element sharded bool tensor (0 ns ICI overhead); fall back to a
        # 16-int32 all_to_all for standalone 1-arg callers (also 0 partition_id).
        if own_is_k_1d is not None:
            own_is_k = own_is_k_1d[0] != 0
        else:
            is_even_i32 = jnp.asarray(is_even_tp_rank_tuple, dtype=jnp.int32)
            own_is_k = (
                jax.lax.all_to_all(is_even_i32, axis_name, 0, 0, tiled=False)[0] != 0
            )

        if not fp8_wire:
            y = jax.lax.all_to_all(x, axis_name, 1, 0, tiled=True)
            own_kv = y[:, q_per_rank:]
            partner_kv = jax.lax.ppermute(own_kv, axis_name, perm=pair_perm)
            if (
                fast_permute
                and q_per_rank % 128 == 0
                and kv_per_rank % 128 == 0
                and _pick_chunk_tile(ts) is not None
            ):
                return pallas_qkv_select_concat_unpermute_bf16(
                    y,
                    partner_kv,
                    own_is_k,
                    inv,
                    q_per_rank,
                    kv_per_rank,
                    interpret=interpret,
                )
            q = y[:, :q_per_rank]
            k = jnp.where(own_is_k, own_kv, partner_kv)
            v = jnp.where(own_is_k, partner_kv, own_kv)
            qkv = jnp.concatenate([q, k, v], axis=1)
            if not identity:
                qkv = jnp.concatenate(
                    [qkv[inv[r] * ts : (inv[r] + 1) * ts] for r in range(n)], axis=0
                )
            return qkv

        from vllm_torchtpu.kernels.quantized_matmul.util import quantize_tensor

        orig_dtype = x.dtype
        if (
            fast_permute
            and ts % 64 == 0
            and (n * (ts // 64)) % 8 == 0
            and q_per_rank % 128 == 0
            and kv_per_rank % 128 == 0
            and n * (ts // 64) * 128 * 4 <= 4 * 1024 * 1024
        ):
            u8_send, s_send = pallas_qkv_pre_fp8_quant(
                x, n, q_per_rank, kv_per_rank, interpret=interpret
            )
        else:
            x_3d = x.reshape(ts, n, block_w)
            q_fp8, q_s = quantize_tensor(x_3d[:, :, :q_per_rank], jnp.float8_e4m3fn)
            kv_fp8, kv_s = quantize_tensor(x_3d[:, :, q_per_rank:], jnp.float8_e4m3fn)
            u8_send = jnp.concatenate(
                [
                    jax.lax.bitcast_convert_type(q_fp8, jnp.uint8),
                    jax.lax.bitcast_convert_type(kv_fp8, jnp.uint8),
                ],
                axis=-1,
            ).reshape(ts, n * block_w)
            # Pack Q and KV per-row scales into dense [n, 2*ts] f32 (minor dim 2*ts
            # avoids TPU7x T(8,128) minor-dim-1 128x padding blowup).
            s_send = jnp.concatenate([q_s[:, :, 0].T, kv_s[:, :, 0].T], axis=1)

        u8_recv = jax.lax.all_to_all(u8_send, axis_name, 1, 0, tiled=True)
        s_recv = jax.lax.all_to_all(s_send, axis_name, 0, 0, tiled=False)

        own_kv_u8 = u8_recv[:, q_per_rank:]
        q_s_recv = s_recv[:, :ts]
        own_kv_s = s_recv[:, ts:]

        # 100% intra-chip K<->V exchange in uint8 + dense [n, ts] f32 scales.
        partner_kv_u8 = jax.lax.ppermute(own_kv_u8, axis_name, perm=pair_perm)
        partner_kv_s = jax.lax.ppermute(own_kv_s, axis_name, perm=pair_perm)

        k_s = jnp.where(own_is_k, own_kv_s, partner_kv_s)
        v_s = jnp.where(own_is_k, partner_kv_s, own_kv_s)

        t_total = n * ts
        if (
            fast_permute
            and t_total % 1024 == 0
            and ts % 64 == 0
            and q_per_rank % 128 == 0
            and kv_per_rank % 128 == 0
        ):
            return pallas_qkv_dequant_select_concat_unpermute_fp8(
                u8_recv,
                partner_kv_u8,
                q_s_recv,
                k_s,
                v_s,
                own_is_k,
                inv,
                q_per_rank,
                kv_per_rank,
                orig_dtype,
                interpret=interpret,
            )

        q_u8 = u8_recv[:, :q_per_rank]
        k_u8 = jnp.where(own_is_k, own_kv_u8, partner_kv_u8)
        v_u8 = jnp.where(own_is_k, partner_kv_u8, own_kv_u8)
        q = (
            jax.lax.bitcast_convert_type(q_u8, jnp.float8_e4m3fn).astype(jnp.float32)
            * q_s_recv.reshape(t_total, 1)
        ).astype(orig_dtype)
        k = (
            jax.lax.bitcast_convert_type(k_u8, jnp.float8_e4m3fn).astype(jnp.float32)
            * k_s.reshape(t_total, 1)
        ).astype(orig_dtype)
        v = (
            jax.lax.bitcast_convert_type(v_u8, jnp.float8_e4m3fn).astype(jnp.float32)
            * v_s.reshape(t_total, 1)
        ).astype(orig_dtype)

        qkv = jnp.concatenate([q, k, v], axis=1)
        if not identity:
            qkv = jnp.concatenate(
                [qkv[inv[r] * ts : (inv[r] + 1) * ts] for r in range(n)], axis=0
            )
        return qkv

    return _local
