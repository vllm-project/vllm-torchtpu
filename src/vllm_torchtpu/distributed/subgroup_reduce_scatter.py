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
"""Two-stage (N/2)x2 subgroup dim-0 reduce-scatter for TP=EP=N meshes.

For certain N-rank topologies (such as 8-rank 2x2x2 and 32-rank 2x4x4 meshes),
compiling a single-group dim-0 ``jax.lax.psum_scatter`` lowers in HLO to a
full-tensor ``all-reduce`` plus slice rather than a ``reduce-scatter``.
Factoring the N-rank reduction into two multi-group stages keeps both stages
as ``reduce-scatter`` HLO ops while returning rank-ordered ``[M / N, H]``
shards:

  Stage 1: two (N/2)-rank complementary planes (even ranks, odd ranks)
  Stage 2: N/2 contiguous intra-host pairs ((0, 1), (2, 3), ..., (N-2, N-1))

For rank ``r = 2 * q + b`` (``q in [0, N/2)``, ``b in {0, 1}``), stage 1
delivers chunk ``q`` (rows ``[q * 2M/N : (q + 1) * 2M/N]``) summed over
``{2j + b}``; stage 2 delivers half ``b`` of that chunk summed over
``{2q, 2q + 1}``, i.e. rows ``[r * M/N : (r + 1) * M/N]``.

Both ``psum_scatter`` calls carry ``_xla_compute_type="dense"`` metadata so
XLA keeps both stages on TensorCore.
"""

import contextlib
import logging
from collections.abc import Sequence
from typing import Any

import jax
import jax.numpy as jnp
from jax.experimental import xla_metadata
from jax.sharding import PartitionSpec as P

logger = logging.getLogger(__name__)

OP_NAME = "pallas::subgroup_reduce_scatter_tp8"
SUPPORTED_SGRS_SIZES = (8, 16, 32)
SUPPORTED_SGRS_MODES = (
    "default",
    "3color_bf16",
    "a2a_int8_g128",
    "a2a_fp8_g128",
    "a2a_int8_e8m0_pallas",
    "pallas_3d_bf16",
)
SUPPORTED_COMPUTE_TYPES = ("dense", "auto")
_QUANT_GROUP_SIZE = 128
RSGroups = tuple[tuple[tuple[int, ...], ...], tuple[tuple[int, ...], ...]]

TP8_RS_FACTOR_2X4: RSGroups = (
    ((0, 4), (1, 5), (2, 6), (3, 7)),
    ((0, 1, 2, 3), (4, 5, 6, 7)),
)


def make_pair_rs_groups(num_devices: int) -> RSGroups:
    """Build exact (N/2)x2 rank-ordered reduce-scatter groups for even N."""
    if num_devices < 4 or num_devices % 2 != 0:
        raise ValueError(
            f"make_pair_rs_groups requires even num_devices >= 4, got {num_devices}"
        )
    stage1 = (
        tuple(range(0, num_devices, 2)),
        tuple(range(1, num_devices, 2)),
    )
    stage2 = tuple((2 * q, 2 * q + 1) for q in range(num_devices // 2))
    return stage1, stage2


# Default on TP=8 2x2x2: stage 1 reduces across the two 2x2 xz-planes (y=0, y=1)
# using two torus axes simultaneously (128 MiB -> 32 MiB), leaving only 32 MiB
# for the 1-hop intra-host y-axis pairs ((0,1),(2,3),(4,5),(6,7)) matching DCP2.
TP8_RS_FACTOR_4X2: RSGroups = make_pair_rs_groups(8)


def verify_sgrs_pair_topology(
    coords: Sequence[tuple[int, ...] | None],
    groups: RSGroups | None = None,
) -> tuple[bool, str]:
    """Verify each Stage 2 pair is a 1-hop link on one shared constant axis."""
    n = len(coords)
    if n < 4 or n % 2 != 0:
        return False, f"expected even device count >= 4, got {n}"
    if any(c is None for c in coords):
        return True, "no_coords"
    resolved = [tuple(int(v) for v in c) for c in coords if c is not None]
    ndim = len(resolved[0])
    if ndim == 0 or any(len(c) != ndim for c in resolved):
        return False, "inconsistent coord ranks"

    stage1, stage2 = make_pair_rs_groups(n) if groups is None else groups
    pair_axes: set[int] = set()
    for a_idx, b_idx in stage2:
        diffs = [ax for ax in range(ndim) if resolved[a_idx][ax] != resolved[b_idx][ax]]
        if len(diffs) != 1:
            return False, (
                f"pair ({a_idx}, {b_idx}) coords {resolved[a_idx]} vs "
                f"{resolved[b_idx]} differs on {len(diffs)} axes"
            )
        ax = diffs[0]
        if abs(resolved[a_idx][ax] - resolved[b_idx][ax]) != 1:
            return False, (
                f"pair ({a_idx}, {b_idx}) not 1-hop on axis {ax}: "
                f"{resolved[a_idx]} vs {resolved[b_idx]}"
            )
        pair_axes.add(ax)
    if len(pair_axes) != 1:
        return False, f"pairs span multiple axes {sorted(pair_axes)}"
    axis = next(iter(pair_axes))
    vals0 = {resolved[r][axis] for r in stage1[0]}
    vals1 = {resolved[r][axis] for r in stage1[1]}
    if len(vals0) != 1 or len(vals1) != 1 or vals0 == vals1:
        return False, (
            f"stage1 planes do not have distinct constant axis {axis}: "
            f"{sorted(vals0)} vs {sorted(vals1)}"
        )
    return True, f"axis={axis} ({next(iter(vals0))}<->{next(iter(vals1))})"


def _compute_type_ctx(compute_type: str):
    if compute_type not in SUPPORTED_COMPUTE_TYPES:
        raise ValueError(
            f"Unsupported SGRS compute_type {compute_type!r}; "
            f"expected one of {SUPPORTED_COMPUTE_TYPES}"
        )
    if compute_type == "auto":
        return contextlib.nullcontext()
    return xla_metadata.set_xla_metadata(_xla_compute_type=compute_type)


def _cube_bit_groups_8() -> tuple[
    tuple[tuple[int, int], ...],
    tuple[tuple[int, int], ...],
    tuple[tuple[int, int], ...],
]:
    g_a = ((0, 1), (2, 3), (4, 5), (6, 7))  # bit 0
    g_b = ((0, 2), (1, 3), (4, 6), (5, 7))  # bit 1
    g_c = ((0, 4), (1, 5), (2, 6), (3, 7))  # bit 2
    return g_a, g_b, g_c


def verify_3color_cube_topology(
    coords: Sequence[tuple[int, ...] | None],
) -> tuple[bool, str]:
    """Verify 8-device XOR pairings map bijectively to 3 1-hop torus axes."""
    if len(coords) != 8:
        return False, f"3color_bf16 requires 8 devices, got {len(coords)}"
    if any(c is None for c in coords):
        return True, "no_coords"
    resolved = [tuple(int(v) for v in c) for c in coords if c is not None]
    ndim = len(resolved[0])
    if ndim != 3 or any(len(c) != 3 for c in resolved):
        return False, "3color_bf16 requires 3D device coords"
    axes: list[int] = []
    for name, pairs in zip(("bit0", "bit1", "bit2"), _cube_bit_groups_8()):
        pair_axes: set[int] = set()
        for a_idx, b_idx in pairs:
            diffs = [
                ax for ax in range(3) if resolved[a_idx][ax] != resolved[b_idx][ax]
            ]
            if (
                len(diffs) != 1
                or abs(resolved[a_idx][diffs[0]] - resolved[b_idx][diffs[0]]) != 1
            ):
                return False, f"{name} pair ({a_idx}, {b_idx}) not 1-hop"
            pair_axes.add(diffs[0])
        if len(pair_axes) != 1:
            return False, f"{name} spans multiple axes {sorted(pair_axes)}"
        axes.append(next(iter(pair_axes)))
    if len(set(axes)) != 3:
        return False, f"3color_bf16 axes not distinct: {axes}"
    return True, f"axes={axes}"


def _split_hidden_3way(hidden: int) -> tuple[int, int, int]:
    """Split ``hidden`` into 3 balanced chunks (128-aligned when possible)."""
    if hidden < 3:
        raise ValueError(f"3color_bf16 requires hidden >= 3, got {hidden}")
    if hidden >= 3 * _QUANT_GROUP_SIZE and hidden % _QUANT_GROUP_SIZE == 0:
        nt = hidden // _QUANT_GROUP_SIZE
        t0 = (nt + 2) // 3
        t1 = (nt + 1) // 3
        t2 = nt - t0 - t1
        return t0 * _QUANT_GROUP_SIZE, t1 * _QUANT_GROUP_SIZE, t2 * _QUANT_GROUP_SIZE
    c0 = (hidden + 2) // 3
    c1 = (hidden + 1) // 3
    return c0, c1, hidden - c0 - c1


def three_color_reduce_scatter_jax(
    x: jax.Array,
    axis_name: str,
    num_devices: int,
    *,
    compute_type: str = "dense",
) -> jax.Array:
    """Exact 3-color split-H rotated bf16 reduce-scatter for TP=8 2x2x2."""
    if num_devices != 8:
        raise ValueError(
            f"three_color_reduce_scatter_jax requires num_devices=8, got {num_devices}"
        )
    if x.ndim != 2:
        raise ValueError(f"Expected 2D tensor, got shape {x.shape}")
    m, h = x.shape
    if isinstance(m, int) and m % 8 != 0:
        raise ValueError(f"Leading dim {m} must be divisible by 8")
    g_a, g_b, g_c = _cube_bit_groups_8()
    s0, s1, _s2 = _split_hidden_3way(h)
    chunks = (x[:, :s0], x[:, s0 : s0 + s1], x[:, s0 + s1 :])
    # Input block index is (b2, b1, b0); permute locally so scatter_dimension=0
    # along each rotated axis order lands rank-ordered [r] on every rank r.
    schedules = (
        ((g_c, g_b, g_a), (0, 1, 2)),
        ((g_b, g_a, g_c), (1, 2, 0)),
        ((g_a, g_c, g_b), (2, 0, 1)),
    )
    outs = []
    with _compute_type_ctx(compute_type):
        for xk, (gs, perm) in zip(chunks, schedules):
            hk = xk.shape[1]
            if perm == (0, 1, 2):
                y = xk
            else:
                y = (
                    xk.reshape(2, 2, 2, m // 8, hk)
                    .transpose((*perm, 3, 4))
                    .reshape(m, hk)
                )
            for g in gs:
                y = jax.lax.psum_scatter(
                    y,
                    axis_name=axis_name,
                    scatter_dimension=0,
                    tiled=True,
                    axis_index_groups=g,
                )
            outs.append(y)
    return jnp.concatenate(outs, axis=1)


def quantized_all_to_all_rs_jax(
    x: jax.Array,
    axis_name: str,
    num_devices: int,
    *,
    qfmt: str = "int8_g128",
    compute_type: str = "dense",
) -> jax.Array:
    """Topology-agnostic quantized dim-0 RS via a single packed all_to_all.

    Packs per-128-element ``bfloat16`` scales alongside 1-byte quantized values
    into ``int8[M, H + 2 * (H // 128)]`` (for ``H=8192``, ``int8[M, 8320]``),
    exchanges shards in one ``jax.lax.all_to_all``, then dequantizes and sums
    in ``float32`` before casting back to ``x.dtype``.
    """
    if qfmt not in ("int8_g128", "fp8_g128"):
        raise ValueError(f"Unsupported qfmt {qfmt!r}")
    if num_devices not in SUPPORTED_SGRS_SIZES:
        raise ValueError(
            f"quantized_all_to_all_rs_jax requires num_devices in "
            f"{SUPPORTED_SGRS_SIZES}, got {num_devices}"
        )
    if x.ndim != 2:
        raise ValueError(f"Expected 2D tensor, got shape {x.shape}")
    m, h = x.shape
    if isinstance(m, int) and m % num_devices != 0:
        raise ValueError(f"Leading dim {m} must be divisible by {num_devices}")
    if h % _QUANT_GROUP_SIZE != 0:
        raise ValueError(
            f"Hidden dim {h} must be divisible by {_QUANT_GROUP_SIZE}, got {h}"
        )
    num_groups = h // _QUANT_GROUP_SIZE
    qmax = 127.0 if qfmt == "int8_g128" else 448.0
    xg = x.astype(jnp.float32).reshape(m, num_groups, _QUANT_GROUP_SIZE)
    amax = jnp.max(jnp.abs(xg), axis=-1, keepdims=True)
    scale_raw = amax / qmax
    scale_bf16 = jnp.where(
        jnp.isfinite(scale_raw) & (scale_raw > 0.0), scale_raw, 0.0
    ).astype(jnp.bfloat16)
    scale_f32 = scale_bf16.astype(jnp.float32)
    usable = jnp.isfinite(scale_f32) & (scale_f32 > 0.0)
    inv_scale = jnp.where(usable, 1.0 / jnp.where(usable, scale_f32, 1.0), 0.0)
    scaled = jnp.where(usable, xg * inv_scale, 0.0)
    if qfmt == "int8_g128":
        q_i8 = jnp.clip(jnp.rint(scaled), -qmax, qmax).astype(jnp.int8)
    else:
        q_fp8 = jnp.clip(scaled, -qmax, qmax).astype(jnp.float8_e4m3fn)
        q_i8 = jax.lax.bitcast_convert_type(q_fp8, jnp.int8)
    scale_i8 = jax.lax.bitcast_convert_type(scale_bf16.squeeze(-1), jnp.int8).reshape(
        m, num_groups * 2
    )
    packed = jnp.concatenate([q_i8.reshape(m, h), scale_i8], axis=-1)
    packed_3d = packed.reshape(num_devices, m // num_devices, packed.shape[-1])
    with _compute_type_ctx(compute_type):
        recvd = jax.lax.all_to_all(
            packed_3d,
            axis_name=axis_name,
            split_axis=0,
            concat_axis=0,
            tiled=True,
        )
    q_r = recvd[..., :h]
    s_i8 = recvd[..., h:].reshape(num_devices, m // num_devices, num_groups, 2)
    s_f32 = jax.lax.bitcast_convert_type(s_i8, jnp.bfloat16).astype(jnp.float32)[
        ..., None
    ]
    if qfmt == "int8_g128":
        q_f32 = q_r.astype(jnp.float32)
    else:
        q_f32 = jax.lax.bitcast_convert_type(q_r, jnp.float8_e4m3fn).astype(jnp.float32)
    deq = (
        q_f32.reshape(num_devices, m // num_devices, num_groups, _QUANT_GROUP_SIZE)
        * s_f32
    )
    return jnp.sum(deq, axis=0).reshape(m // num_devices, h).astype(x.dtype)


def _pick_pallas_block_m(rows: int, candidates: tuple[int, ...]) -> int | None:
    for bm in candidates:
        if rows >= bm and rows % bm == 0:
            return bm
    return None


def quant_pack_int8_e8m0_lane_ref(x: jax.Array) -> jax.Array:
    """Reference lane-strided int8 + e8m0 scale packer ``[M, H] -> [M, H+128]``.

    Each lane ``l in [0, 128)`` holds one exact power-of-two ``e8m0`` scale byte
    covering ``{x[r, 128 * g + l] : g in [0, H // 128)}`` (for ``H=8192``,
    64-element groups), eliminating all cross-lane reductions, sublane bitcasts,
    and sub-128 slices in Mosaic TPU.
    """
    m, h = x.shape
    num_blocks = h // _QUANT_GROUP_SIZE
    xb = x.astype(jnp.float32).reshape(m, num_blocks, _QUANT_GROUP_SIZE)
    amax = jnp.max(jnp.abs(xb), axis=1)  # (m, 128)
    raw = amax * jnp.float32(1.0 / 127.0)
    raw_i32 = jax.lax.bitcast_convert_type(raw, jnp.int32)
    exp_i32 = jax.lax.shift_right_logical(
        raw_i32 + jnp.int32(0x007FFFFF), jnp.int32(23)
    )
    exp_i32 = jnp.clip(exp_i32, 1, 253)
    usable = jnp.isfinite(amax) & (amax > 0.0)
    inv_scale = jnp.where(
        usable,
        jax.lax.bitcast_convert_type(
            jax.lax.shift_left(jnp.int32(254) - exp_i32, jnp.int32(23)),
            jnp.float32,
        ),
        jnp.float32(0.0),
    )
    q_f32 = jnp.clip(jnp.rint(xb * inv_scale[:, None, :]), -127.0, 127.0)
    q_i8 = q_f32.astype(jnp.int32).astype(jnp.int16).astype(jnp.int8)
    s_i8 = exp_i32.astype(jnp.int16).astype(jnp.int8)
    return jnp.concatenate([q_i8.reshape(m, h), s_i8], axis=-1)


def unpack_dequant_sum_int8_e8m0_lane_ref(
    recvd_2d: jax.Array, num_devices: int, *, out_dtype: Any
) -> jax.Array:
    """Reference lane-strided int8 + e8m0 unpack/dequant/sum in float32."""
    total_rows, packed_w = recvd_2d.shape
    h = packed_w - _QUANT_GROUP_SIZE
    m_loc = total_rows // num_devices
    num_blocks = h // _QUANT_GROUP_SIZE
    r3d = recvd_2d.reshape(num_devices, m_loc, packed_w)
    s_i8 = r3d[:, :, h:]
    exp_i32 = jnp.bitwise_and(s_i8.astype(jnp.int16).astype(jnp.int32), jnp.int32(0xFF))
    scale_f32 = jax.lax.bitcast_convert_type(
        jax.lax.shift_left(exp_i32, jnp.int32(23)), jnp.float32
    )
    q_f32 = (
        r3d[:, :, :h]
        .reshape(num_devices, m_loc, num_blocks, _QUANT_GROUP_SIZE)
        .astype(jnp.int16)
        .astype(jnp.float32)
    )
    acc = jnp.sum(q_f32 * scale_f32[:, :, None, :], axis=0)
    return acc.reshape(m_loc, h).astype(out_dtype)


def quant_pack_int8_e8m0_lane_pallas(
    x: jax.Array, *, interpret: bool = False
) -> jax.Array:
    """Pallas double-buffered lane-strided int8 + e8m0 quant-packer."""
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    m, h = x.shape
    num_blocks = h // _QUANT_GROUP_SIZE
    bm = _pick_pallas_block_m(m, (256, 128, 64, 32, 16, 8))
    if bm is None:
        return quant_pack_int8_e8m0_lane_ref(x)

    def _kernel(x_ref, out_ref) -> None:
        if num_blocks % 4 == 0:
            n4 = num_blocks // 4
            z = jnp.zeros((bm, _QUANT_GROUP_SIZE), x.dtype)

            def _amax4(g4, acc):
                m0, m1, m2, m3 = acc
                base = g4 * 4 * _QUANT_GROUP_SIZE
                s0 = pl.ds(base, _QUANT_GROUP_SIZE)
                s1 = pl.ds(base + _QUANT_GROUP_SIZE, _QUANT_GROUP_SIZE)
                s2 = pl.ds(base + 2 * _QUANT_GROUP_SIZE, _QUANT_GROUP_SIZE)
                s3 = pl.ds(base + 3 * _QUANT_GROUP_SIZE, _QUANT_GROUP_SIZE)
                return (
                    jnp.maximum(m0, jnp.abs(x_ref[:, s0])),
                    jnp.maximum(m1, jnp.abs(x_ref[:, s1])),
                    jnp.maximum(m2, jnp.abs(x_ref[:, s2])),
                    jnp.maximum(m3, jnp.abs(x_ref[:, s3])),
                )

            m0, m1, m2, m3 = jax.lax.fori_loop(0, n4, _amax4, (z, z, z, z))
            amax = jnp.maximum(jnp.maximum(m0, m1), jnp.maximum(m2, m3)).astype(
                jnp.float32
            )
        else:

            def _amax_body(g, amax_acc):
                sl = pl.ds(g * _QUANT_GROUP_SIZE, _QUANT_GROUP_SIZE)
                return jnp.maximum(amax_acc, jnp.abs(x_ref[:, sl]))

            amax = jax.lax.fori_loop(
                0,
                num_blocks,
                _amax_body,
                jnp.zeros((bm, _QUANT_GROUP_SIZE), x.dtype),
            ).astype(jnp.float32)
        raw = amax * jnp.float32(1.0 / 127.0)
        raw_i32 = pltpu.bitcast(raw, jnp.int32)
        exp_i32 = jax.lax.shift_right_logical(
            raw_i32 + jnp.int32(0x007FFFFF), jnp.int32(23)
        )
        exp_i32 = jnp.clip(exp_i32, 1, 253)
        usable = jnp.isfinite(amax) & (amax > 0.0)
        inv_scale = jnp.where(
            usable,
            pltpu.bitcast(
                jax.lax.shift_left(jnp.int32(254) - exp_i32, jnp.int32(23)),
                jnp.float32,
            ),
            jnp.float32(0.0),
        )
        out_ref[:, pl.ds(h, _QUANT_GROUP_SIZE)] = exp_i32.astype(jnp.int16).astype(
            jnp.int8
        )

        if num_blocks % 4 == 0:
            n4 = num_blocks // 4

            def _quant4(g4, carry):
                base = g4 * 4 * _QUANT_GROUP_SIZE
                sls = [
                    pl.ds(base + k * _QUANT_GROUP_SIZE, _QUANT_GROUP_SIZE)
                    for k in range(4)
                ]
                xs = [x_ref[:, sl].astype(jnp.float32) for sl in sls]
                qs = [
                    jnp.clip(jnp.rint(x_g * inv_scale), -127.0, 127.0)
                    .astype(jnp.int32)
                    .astype(jnp.int16)
                    .astype(jnp.int8)
                    for x_g in xs
                ]
                for sl, q_g in zip(sls, qs):
                    out_ref[:, sl] = q_g
                return carry

            jax.lax.fori_loop(0, n4, _quant4, jnp.int32(0))
        else:

            def _quant_body(g, carry):
                sl = pl.ds(g * _QUANT_GROUP_SIZE, _QUANT_GROUP_SIZE)
                x_g = x_ref[:, sl].astype(jnp.float32)
                q_g = jnp.clip(jnp.rint(x_g * inv_scale), -127.0, 127.0)
                out_ref[:, sl] = (
                    q_g.astype(jnp.int32).astype(jnp.int16).astype(jnp.int8)
                )
                return carry

            jax.lax.fori_loop(0, num_blocks, _quant_body, jnp.int32(0))

    return pl.pallas_call(
        _kernel,
        out_shape=jax.ShapeDtypeStruct((m, h + _QUANT_GROUP_SIZE), jnp.int8),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=0,
            grid=(m // bm,),
            in_specs=[pl.BlockSpec((bm, h), lambda i: (i, 0))],
            out_specs=pl.BlockSpec((bm, h + _QUANT_GROUP_SIZE), lambda i: (i, 0)),
        ),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel",),
            disable_bounds_checks=True,
        ),
        interpret=interpret,
        name="a2a_int8_e8m0_quant_pack",
    )(x)


def unpack_dequant_sum_int8_e8m0_lane_pallas(
    recvd: jax.Array,
    num_devices: int,
    *,
    out_dtype: Any,
    interpret: bool = False,
) -> jax.Array:
    """Pallas VREG-accumulated lane-strided int8 + e8m0 unpack/dequant/sum.

    Accepts either 3D ``[N, M_loc, H+128]`` or 2D ``[N * M_loc, H+128]`` input.
    Uses ``dimension_semantics=("parallel",)`` with zero VMEM accumulator
    scratch: outer loop walks column blocks, inner loop reduces ``N`` ranks
    purely in VREGs, and writes ``bf16`` output once per block.
    """
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    if recvd.ndim == 3:
        recvd_3d = recvd
        m_loc = recvd_3d.shape[1]
        packed_w = recvd_3d.shape[2]
    else:
        total_rows, packed_w = recvd.shape
        m_loc = total_rows // num_devices
        recvd_3d = recvd.reshape(num_devices, m_loc, packed_w)
    h = packed_w - _QUANT_GROUP_SIZE
    num_blocks = h // _QUANT_GROUP_SIZE
    max_bm = max(16, min(64, 512 // num_devices))
    bm_cands = tuple(c for c in (64, 32, 16, 8) if c <= max_bm)
    bm = _pick_pallas_block_m(m_loc, bm_cands)
    if bm is None:
        return unpack_dequant_sum_int8_e8m0_lane_ref(
            recvd_3d.reshape(num_devices * m_loc, packed_w),
            num_devices,
            out_dtype=out_dtype,
        )

    def _decode_scale(recvd_ref, r):
        s_i8 = recvd_ref[r, :, pl.ds(h, _QUANT_GROUP_SIZE)]
        exp_i32 = jnp.bitwise_and(
            s_i8.astype(jnp.int16).astype(jnp.int32), jnp.int32(0xFF)
        )
        return pltpu.bitcast(jax.lax.shift_left(exp_i32, jnp.int32(23)), jnp.float32)

    def _kernel(recvd_ref, out_ref) -> None:
        if num_blocks % 2 == 0:
            n2 = num_blocks // 2

            def _block2(g2, carry):
                base = g2 * 2 * _QUANT_GROUP_SIZE
                s0 = pl.ds(base, _QUANT_GROUP_SIZE)
                s1 = pl.ds(base + _QUANT_GROUP_SIZE, _QUANT_GROUP_SIZE)
                if num_devices in (8, 16):
                    sc0 = _decode_scale(recvd_ref, 0)
                    acc0 = (
                        recvd_ref[0, :, s0].astype(jnp.int16).astype(jnp.float32) * sc0
                    )
                    acc1 = (
                        recvd_ref[0, :, s1].astype(jnp.int16).astype(jnp.float32) * sc0
                    )
                    for r in range(1, num_devices):
                        sc = _decode_scale(recvd_ref, r)
                        acc0 = (
                            acc0
                            + recvd_ref[r, :, s0].astype(jnp.int16).astype(jnp.float32)
                            * sc
                        )
                        acc1 = (
                            acc1
                            + recvd_ref[r, :, s1].astype(jnp.int16).astype(jnp.float32)
                            * sc
                        )
                elif num_devices % 8 == 0:
                    sc0 = _decode_scale(recvd_ref, 0)
                    acc0 = (
                        recvd_ref[0, :, s0].astype(jnp.int16).astype(jnp.float32) * sc0
                    )
                    acc1 = (
                        recvd_ref[0, :, s1].astype(jnp.int16).astype(jnp.float32) * sc0
                    )
                    for r in range(1, 8):
                        sc = _decode_scale(recvd_ref, r)
                        acc0 = (
                            acc0
                            + recvd_ref[r, :, s0].astype(jnp.int16).astype(jnp.float32)
                            * sc
                        )
                        acc1 = (
                            acc1
                            + recvd_ref[r, :, s1].astype(jnp.int16).astype(jnp.float32)
                            * sc
                        )

                    def _r8_body(chunk, accs):
                        u0, u1 = accs
                        r_base = chunk * 8
                        for rr in range(8):
                            r = r_base + rr
                            sc = _decode_scale(recvd_ref, r)
                            u0 = (
                                u0
                                + recvd_ref[r, :, s0]
                                .astype(jnp.int16)
                                .astype(jnp.float32)
                                * sc
                            )
                            u1 = (
                                u1
                                + recvd_ref[r, :, s1]
                                .astype(jnp.int16)
                                .astype(jnp.float32)
                                * sc
                            )
                        return (u0, u1)

                    acc0, acc1 = jax.lax.fori_loop(
                        1, num_devices // 8, _r8_body, (acc0, acc1)
                    )
                else:
                    sc0 = _decode_scale(recvd_ref, 0)
                    acc0 = (
                        recvd_ref[0, :, s0].astype(jnp.int16).astype(jnp.float32) * sc0
                    )
                    acc1 = (
                        recvd_ref[0, :, s1].astype(jnp.int16).astype(jnp.float32) * sc0
                    )

                    def _r_body(r, accs):
                        u0, u1 = accs
                        sc = _decode_scale(recvd_ref, r)
                        u0 = (
                            u0
                            + recvd_ref[r, :, s0].astype(jnp.int16).astype(jnp.float32)
                            * sc
                        )
                        u1 = (
                            u1
                            + recvd_ref[r, :, s1].astype(jnp.int16).astype(jnp.float32)
                            * sc
                        )
                        return (u0, u1)

                    acc0, acc1 = jax.lax.fori_loop(
                        1, num_devices, _r_body, (acc0, acc1)
                    )
                out_ref[:, s0] = acc0.astype(out_dtype)
                out_ref[:, s1] = acc1.astype(out_dtype)
                return carry

            jax.lax.fori_loop(0, n2, _block2, jnp.int32(0))
        else:

            def _block1(g, carry):
                sl = pl.ds(g * _QUANT_GROUP_SIZE, _QUANT_GROUP_SIZE)
                sc0 = _decode_scale(recvd_ref, 0)
                acc = recvd_ref[0, :, sl].astype(jnp.int16).astype(jnp.float32) * sc0

                def _r_body(r, a):
                    sc = _decode_scale(recvd_ref, r)
                    return (
                        a
                        + recvd_ref[r, :, sl].astype(jnp.int16).astype(jnp.float32) * sc
                    )

                acc = jax.lax.fori_loop(1, num_devices, _r_body, acc)
                out_ref[:, sl] = acc.astype(out_dtype)
                return carry

            jax.lax.fori_loop(0, num_blocks, _block1, jnp.int32(0))

    return pl.pallas_call(
        _kernel,
        out_shape=jax.ShapeDtypeStruct((m_loc, h), out_dtype),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=0,
            grid=(m_loc // bm,),
            in_specs=[pl.BlockSpec((num_devices, bm, packed_w), lambda i: (0, i, 0))],
            out_specs=pl.BlockSpec((bm, h), lambda i: (i, 0)),
        ),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel",),
            disable_bounds_checks=True,
        ),
        interpret=interpret,
        name="a2a_int8_e8m0_unpack_dequant_sum",
    )(recvd_3d)


def quantized_all_to_all_rs_pallas_jax(
    x: jax.Array,
    axis_name: str,
    num_devices: int,
    *,
    compute_type: str = "dense",
    interpret: bool = False,
) -> jax.Array:
    """Pallas-fused lane-strided int8 + e8m0 dim-0 RS via one all_to_all."""
    if num_devices not in SUPPORTED_SGRS_SIZES:
        raise ValueError(
            f"quantized_all_to_all_rs_pallas_jax requires num_devices in "
            f"{SUPPORTED_SGRS_SIZES}, got {num_devices}"
        )
    if x.ndim != 2:
        raise ValueError(f"Expected 2D tensor, got shape {x.shape}")
    m, h = x.shape
    if isinstance(m, int) and m % num_devices != 0:
        raise ValueError(f"Leading dim {m} must be divisible by {num_devices}")
    if h % _QUANT_GROUP_SIZE != 0:
        raise ValueError(
            f"Hidden dim {h} must be divisible by {_QUANT_GROUP_SIZE}, got {h}"
        )
    packed = quant_pack_int8_e8m0_lane_pallas(x, interpret=interpret)
    packed_w = h + _QUANT_GROUP_SIZE
    m_loc = m // num_devices
    packed_3d = packed.reshape(num_devices, m_loc, packed_w)
    with _compute_type_ctx(compute_type):
        recvd = jax.lax.all_to_all(
            packed_3d,
            axis_name=axis_name,
            split_axis=0,
            concat_axis=0,
            tiled=True,
        )
    return unpack_dequant_sum_int8_e8m0_lane_pallas(
        recvd, num_devices, out_dtype=x.dtype, interpret=interpret
    )


def two_stage_reduce_scatter_jax(
    x: jax.Array,
    axis_name: str,
    num_devices: int,
    *,
    groups: RSGroups | None = None,
    force_tc: bool = True,
    compute_type: str | None = None,
) -> jax.Array:
    """Reduce-scatter ``x`` along dim 0 via two multi-group stages.

    Supports ``num_devices in {8, 16, 32}`` (default ``(N/2)x2`` factor groups),
    2D ``x``, and ``x.shape[0] % num_devices == 0``.
    """
    if num_devices not in SUPPORTED_SGRS_SIZES:
        raise ValueError(
            f"two_stage_reduce_scatter_jax requires num_devices in "
            f"{SUPPORTED_SGRS_SIZES}, got {num_devices}"
        )
    if x.ndim != 2:
        raise ValueError(f"Expected 2D tensor, got shape {x.shape}")
    if isinstance(x.shape[0], int) and x.shape[0] % num_devices != 0:
        raise ValueError(f"Leading dim {x.shape[0]} must be divisible by {num_devices}")
    stage1_groups, stage2_groups = (
        make_pair_rs_groups(num_devices) if groups is None else groups
    )
    resolved_ct = (
        ("dense" if force_tc else "auto") if compute_type is None else compute_type
    )
    with _compute_type_ctx(resolved_ct):
        y = jax.lax.psum_scatter(
            x,
            axis_name=axis_name,
            scatter_dimension=0,
            tiled=True,
            axis_index_groups=stage1_groups,
        )
        return jax.lax.psum_scatter(
            y,
            axis_name=axis_name,
            scatter_dimension=0,
            tiled=True,
            axis_index_groups=stage2_groups,
        )


_OP_CACHE: dict[tuple[Any, ...], Any] = {}


def build_subgroup_reduce_scatter_op(
    mesh: Any,
    axis_name: str,
    *,
    mode: str = "default",
    compute_type: str = "dense",
    fp8_wire_override: str | None = None,
) -> Any | None:
    """Build (and cache) a ``pallas.jax_op`` wrapping subgroup dim-0 RS.

    Supports ``mode`` in ``{"default", "3color_bf16", "a2a_int8_g128",
    "a2a_fp8_g128"}``. ``a2a_*`` skips pair-topology verification;
    ``3color_bf16`` falls back to 2-stage ``default`` if ``n != 8`` or the 3D
    cube check fails.
    """
    if mode not in SUPPORTED_SGRS_MODES:
        raise ValueError(
            f"Unsupported SGRS mode {mode!r}; expected one of {SUPPORTED_SGRS_MODES}"
        )
    if compute_type not in SUPPORTED_COMPUTE_TYPES:
        raise ValueError(
            f"Unsupported SGRS compute_type {compute_type!r}; "
            f"expected one of {SUPPORTED_COMPUTE_TYPES}"
        )
    n = None if mesh is None else mesh.shape.get(axis_name)
    if n not in SUPPORTED_SGRS_SIZES:
        return None
    raw = getattr(mesh, "devices", ())
    raw_devices = list(raw.flat) if hasattr(raw, "flat") else list(raw)
    if len(raw_devices) == n:
        from vllm_torchtpu.distributed.pallas_all_gather_3d import (
            resolve_mesh_device_coords,
        )

        coords, coords_src = resolve_mesh_device_coords(raw_devices)
    else:
        coords, coords_src = [], "size_mismatch"
    has_all_coords = bool(coords) and all(c is not None for c in coords)
    resolved_mode = mode
    if resolved_mode == "3color_bf16":
        if n != 8:
            logger.warning(
                "SGRS mode=3color_bf16 requires TP=EP=8 (got %d); "
                "falling back to 2-stage default.",
                n,
            )
            resolved_mode = "default"
        elif has_all_coords:
            ok, reason = verify_3color_cube_topology(coords)
            if not ok:
                logger.warning(
                    "SGRS 3color_bf16 cube topology check failed (%s); "
                    "falling back to 2-stage default.",
                    reason,
                )
                resolved_mode = "default"
    groups = make_pair_rs_groups(n)
    if resolved_mode == "default" and has_all_coords:
        ok, reason = verify_sgrs_pair_topology(coords, groups)
        if not ok:
            logger.warning(
                "SGRS pair topology check failed for TP=EP=%d (%s); "
                "returning None for stock reduce-scatter fallback.",
                n,
                reason,
            )
            return None
    from vllm_torchtpu import envs

    if resolved_mode == "pallas_3d_bf16":
        if fp8_wire_override is None:
            fp8_mode = str(envs.TPU_PALLAS_RS3D_FP8_WIRE or "off").strip().lower()
            fp8_scope = (
                str(envs.TPU_PALLAS_RS3D_FP8_WIRE_SCOPE or "all").strip().lower()
            )
            fp8_wire_override = "off" if fp8_scope == "moe" else fp8_mode
        else:
            fp8_wire_override = str(fp8_wire_override).strip().lower()
    else:
        fp8_wire_override = None
    key = (
        (mesh, axis_name, resolved_mode, compute_type, fp8_wire_override)
        if resolved_mode == "pallas_3d_bf16" and fp8_wire_override not in (None, "off")
        else (mesh, axis_name, resolved_mode, compute_type)
    )
    cached = _OP_CACHE.get(key)
    if cached is not None:
        return cached
    from torch.tpu import pallas

    spec = P(axis_name, None)
    if resolved_mode == "default":

        def sharded_fn(x: jax.Array) -> jax.Array:
            return two_stage_reduce_scatter_jax(
                x, axis_name, n, groups=groups, compute_type=compute_type
            )
    elif resolved_mode == "3color_bf16":

        def sharded_fn(x: jax.Array) -> jax.Array:
            return three_color_reduce_scatter_jax(
                x, axis_name, n, compute_type=compute_type
            )
    elif resolved_mode == "a2a_int8_e8m0_pallas":

        def sharded_fn(x: jax.Array) -> jax.Array:
            return quantized_all_to_all_rs_pallas_jax(
                x, axis_name, n, compute_type=compute_type
            )
    elif resolved_mode == "pallas_3d_bf16":
        from vllm_torchtpu.distributed.pallas_reduce_scatter_3d import (
            make_rs3d_plan,
            pallas_3d_reduce_scatter_jax,
        )

        rs_plan, reason = make_rs3d_plan(coords or [None] * n)
        logger.info(
            "SGRS pallas_3d_bf16 plan | n=%d | coords_src=%s | summary=%s | coords=%s",
            n,
            coords_src,
            reason,
            coords,
        )
        if rs_plan is None:
            logger.warning(
                "SGRS pallas_3d_bf16 topology check failed (%s); "
                "returning None for stock reduce-scatter fallback.",
                reason,
            )
            return None

        def sharded_fn(x: jax.Array) -> jax.Array:
            assert rs_plan is not None
            return pallas_3d_reduce_scatter_jax(
                x,
                axis_name,
                rs_plan,
                fp8_wire_mode_override=fp8_wire_override,
            )
    else:
        qfmt = "int8_g128" if resolved_mode == "a2a_int8_g128" else "fp8_g128"

        def sharded_fn(x: jax.Array) -> jax.Array:
            return quantized_all_to_all_rs_jax(
                x, axis_name, n, qfmt=qfmt, compute_type=compute_type
            )

    sharded_rs = jax.shard_map(
        sharded_fn,
        mesh=mesh,
        in_specs=(spec,),
        out_specs=spec,
        check_vma=False,
    )

    def fn(x: jax.Array) -> jax.Array:
        return sharded_rs(x)

    wire_tag = (
        f"_fp8_{fp8_wire_override}"
        if resolved_mode == "pallas_3d_bf16" and fp8_wire_override not in (None, "off")
        else ""
    )
    op_name = (
        f"pallas::subgroup_reduce_scatter_tp{n}{wire_tag}"
        if resolved_mode == "default" and compute_type == "dense"
        else f"pallas::subgroup_reduce_scatter_tp{n}_"
        f"{resolved_mode}_{compute_type}{wire_tag}"
    )
    op = pallas.jax_op(
        op_name,
        fn,
        mesh=mesh,
        input_partition_specs=(spec,),
        output_partition_specs=(spec,),
    )
    op.register_fake(lambda x: x.new_empty((x.shape[0] // n, x.shape[1])))
    _OP_CACHE[key] = op
    return op


def build_subgroup_rs_shared_down_op(
    mesh: jax.sharding.Mesh,
    axis_name: str,
    *,
    has_sg: bool = True,
) -> Any | None:
    """Build opt-in ``pallas_3d_rs_shdn`` op fusing ``shared_experts.down_proj``.

    Eliminates the 268 MiB/layer ``output_reduce -> fusion.8`` HBM round-trip
    on 8ch/16ch/32ch by computing ``sigmoid(sg) * (sa @ w_down) * w_scale``
    directly inside RS3D over VMEM tiles.
    """
    from vllm_torchtpu.distributed.pallas_all_gather_3d import (
        resolve_mesh_device_coords,
    )
    from vllm_torchtpu.distributed.pallas_reduce_scatter_3d import (
        make_rs3d_plan,
        pallas_3d_reduce_scatter_jax,
    )

    n = int(mesh.shape[axis_name])
    raw_devices = list(mesh.devices.flat)
    if len(raw_devices) != n:
        return None
    coords, coords_src = resolve_mesh_device_coords(raw_devices)
    rs_plan, reason = make_rs3d_plan(coords or [None] * n)
    if rs_plan is None:
        logger.warning(
            "RS3D shared_down plan failed (%s, coords_src=%s); leaving unfused.",
            reason,
            coords_src,
        )
        return None
    from vllm_torchtpu import envs

    fp8_mode = str(envs.TPU_PALLAS_RS3D_FP8_WIRE or "off").strip().lower()
    fp8_scope = str(envs.TPU_PALLAS_RS3D_FP8_WIRE_SCOPE or "all").strip().lower()
    fp8_wire_override = "off" if fp8_scope == "attn" else fp8_mode
    key = (
        (mesh, axis_name, "pallas_3d_rs_shdn", bool(has_sg), fp8_wire_override)
        if fp8_wire_override != "off"
        else (mesh, axis_name, "pallas_3d_rs_shdn", bool(has_sg))
    )
    cached = _OP_CACHE.get(key)
    if cached is not None:
        return cached
    from torch.tpu import pallas

    spec = P(axis_name, None)
    rep1d = P(None)
    fn: Any
    fake: Any
    if has_sg:
        in_specs = (spec, spec, spec, rep1d, spec)

        def _sharded_sg1(
            x: jax.Array,
            sa: jax.Array,
            wd: jax.Array,
            wsc: jax.Array,
            sg: jax.Array,
        ) -> jax.Array:
            return pallas_3d_reduce_scatter_jax(
                x,
                axis_name,
                rs_plan,
                shared_act=sa,
                shared_w=wd,
                shared_w_scale=wsc,
                shared_gate=sg,
                fp8_wire_mode_override=fp8_wire_override,
            )

        _sharded_rs_sg1 = jax.shard_map(
            _sharded_sg1,
            mesh=mesh,
            in_specs=in_specs,
            out_specs=spec,
            check_vma=False,
        )

        def _fn_sg1(
            x: jax.Array,
            sa: jax.Array,
            wd: jax.Array,
            wsc: jax.Array,
            sg: jax.Array,
        ) -> jax.Array:
            return _sharded_rs_sg1(x, sa, wd, wsc, sg)

        def _fake_sg1(x, _sa, _wd, _wsc, _sg):
            return x.new_empty((x.shape[0] // n, x.shape[1]))

        fn = _fn_sg1
        fake = _fake_sg1

    else:
        in_specs = (spec, spec, spec, rep1d)

        def _sharded_sg0(
            x: jax.Array,
            sa: jax.Array,
            wd: jax.Array,
            wsc: jax.Array,
        ) -> jax.Array:
            return pallas_3d_reduce_scatter_jax(
                x,
                axis_name,
                rs_plan,
                shared_act=sa,
                shared_w=wd,
                shared_w_scale=wsc,
                shared_gate=None,
                fp8_wire_mode_override=fp8_wire_override,
            )

        _sharded_rs_sg0 = jax.shard_map(
            _sharded_sg0,
            mesh=mesh,
            in_specs=in_specs,
            out_specs=spec,
            check_vma=False,
        )

        def _fn_sg0(
            x: jax.Array,
            sa: jax.Array,
            wd: jax.Array,
            wsc: jax.Array,
        ) -> jax.Array:
            return _sharded_rs_sg0(x, sa, wd, wsc)

        def _fake_sg0(x, _sa, _wd, _wsc):
            return x.new_empty((x.shape[0] // n, x.shape[1]))

        fn = _fn_sg0
        fake = _fake_sg0

    op_name = f"pallas::subgroup_rs3d_shdn_tp{n}_sg{int(bool(has_sg))}"
    op = pallas.jax_op(
        op_name,
        fn,
        mesh=mesh,
        input_partition_specs=in_specs,
        output_partition_specs=(spec,),
    )
    op.register_fake(fake)
    _OP_CACHE[key] = op
    return op


def build_subgroup_rs_prequant_op(
    mesh: jax.sharding.Mesh,
    axis_name: str,
) -> tuple[Any, str]:
    """Build opt-in pre-quantized HBM-input RS3D op ``(x_q, x_s) -> y_bf16``."""
    from vllm_torchtpu import envs
    from vllm_torchtpu.distributed.pallas_all_gather_3d import (
        resolve_mesh_device_coords,
    )
    from vllm_torchtpu.distributed.pallas_reduce_scatter_3d import (
        _SCALED_WIRE_MODES,
        make_rs3d_plan,
        pallas_3d_reduce_scatter_jax,
    )

    wire_mode = str(envs.TPU_PALLAS_RS3D_FP8_WIRE or "off").strip().lower()
    if wire_mode not in _SCALED_WIRE_MODES or envs.TPU_PALLAS_RS3D_DOUBLE_BUF:
        return None, ""
    n = int(mesh.shape[axis_name])
    raw_devices = list(mesh.devices.flat)
    if len(raw_devices) != n:
        return None, ""
    coords, coords_src = resolve_mesh_device_coords(raw_devices)
    rs_plan, reason = make_rs3d_plan(coords or [None] * n)
    if rs_plan is None:
        logger.warning(
            "RS3D prequant HBM-input plan failed (%s, coords_src=%s); disabled.",
            reason,
            coords_src,
        )
        return None, ""
    key = (mesh, axis_name, "pallas_3d_rs_prequant", wire_mode)
    cached = _OP_CACHE.get(key)
    if cached is not None:
        return cached, wire_mode
    from torch.tpu import pallas

    spec = P(axis_name, None)

    def sharded_fn(x_q: jax.Array, x_s: jax.Array) -> jax.Array:
        return pallas_3d_reduce_scatter_jax(
            x_q,
            axis_name,
            rs_plan,
            double_buf_override=False,
            fp8_wire_mode_override=wire_mode,
            x_wire_scale=x_s,
        )

    sharded_rs = jax.shard_map(
        sharded_fn,
        mesh=mesh,
        in_specs=(spec, spec),
        out_specs=spec,
        check_vma=False,
    )

    def fn(x_q: jax.Array, x_s: jax.Array) -> jax.Array:
        return sharded_rs(x_q, x_s)

    op = pallas.jax_op(
        f"pallas::subgroup_rs3d_prequant_tp{n}_{wire_mode}",
        fn,
        mesh=mesh,
        input_partition_specs=(spec, spec),
        output_partition_specs=(spec,),
    )
    op.register_fake(lambda x_q, x_s: x_s.new_empty((x_q.shape[0] // n, x_q.shape[1])))
    _OP_CACHE[key] = op
    return op, wire_mode


def build_subgroup_rs_prefill_cond_op(
    mesh: Any,
    axis_name: str,
    *,
    wire_mode: str,
) -> Any | None:
    """Build a ``pallas.jax_op`` dispatching scaled vs bf16 RS3D on pure prefill.

    Uses ``jax.lax.cond(req_dist[0] == 0, scaled_rs3d, bf16_rs3d)`` so a single
    compiled graph serves pure-prefill batches with the quantized wire mode
    (e.g. ``int8_col_bf16``) and mixed decode/spec-verify batches in exact
    ``bf16``. Callers must ensure ``data_parallel_size == 1`` so every rank in
    the EP mesh observes an identical ``req_dist``.
    """
    from vllm_torchtpu.distributed.pallas_all_gather_3d import (
        resolve_mesh_device_coords,
    )
    from vllm_torchtpu.distributed.pallas_reduce_scatter_3d import (
        make_rs3d_plan,
        pallas_3d_reduce_scatter_jax,
    )

    mode = str(wire_mode or "off").strip().lower()
    if mode == "off":
        return None
    n = int(mesh.shape[axis_name])
    raw_devices = list(mesh.devices.flat)
    if len(raw_devices) != n:
        return None
    coords, coords_src = resolve_mesh_device_coords(raw_devices)
    rs_plan, reason = make_rs3d_plan(coords or [None] * n)
    if rs_plan is None:
        logger.warning(
            "RS3D pure-prefill cond plan failed (%s, coords_src=%s); disabled.",
            reason,
            coords_src,
        )
        return None
    key = (mesh, axis_name, "pallas_3d_rs_prefill_cond", mode)
    cached = _OP_CACHE.get(key)
    if cached is not None:
        return cached
    from torch.tpu import pallas

    spec = P(axis_name, None)
    dist_spec = P(None)

    def sharded_fn(x: jax.Array, req_dist: jax.Array) -> jax.Array:
        assert rs_plan is not None
        return jax.lax.cond(
            req_dist[0] == 0,
            lambda t: pallas_3d_reduce_scatter_jax(
                t, axis_name, rs_plan, fp8_wire_mode_override=mode
            ),
            lambda t: pallas_3d_reduce_scatter_jax(
                t, axis_name, rs_plan, fp8_wire_mode_override="off"
            ),
            x,
        )

    sharded_rs = jax.shard_map(
        sharded_fn,
        mesh=mesh,
        in_specs=(spec, dist_spec),
        out_specs=spec,
        check_vma=False,
    )

    def fn(x: jax.Array, req_dist: jax.Array) -> jax.Array:
        return sharded_rs(x, req_dist)

    op = pallas.jax_op(
        f"pallas::subgroup_rs3d_cond_tp{n}_{mode}",
        fn,
        mesh=mesh,
        input_partition_specs=(spec, dist_spec),
        output_partition_specs=(spec,),
    )
    op.register_fake(lambda x, _dist: x.new_empty((x.shape[0] // n, x.shape[1])))
    _OP_CACHE[key] = op
    return op
