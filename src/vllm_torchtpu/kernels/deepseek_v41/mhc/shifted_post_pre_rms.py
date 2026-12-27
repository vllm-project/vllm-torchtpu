# SPDX-License-Identifier: Apache-2.0

"""V4.1 single-pass shifted mHC with BF16 RMS output and separate FP32 gates."""

import functools
import math
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


class PostPreTuning(NamedTuple):
    token_tile: int
    mix_group: int
    collapse_columns: int
    vmem_limit_bytes: int


def pack_mix_weight(fn: jax.Array) -> jax.Array:
    """Pack FP32 [24,20480] as three BF16 components in [20480,128]."""
    assert fn.shape == (24, 20480) and fn.dtype == jnp.float32
    high = _truncate_bf16(fn)
    middle = _truncate_bf16(fn - high)
    low = fn - high - middle
    parts = jnp.concatenate([high, middle, low]).astype(jnp.bfloat16)
    return jnp.pad(parts.T, ((0, 0), (0, 128 - parts.shape[0])))


def _truncate_bf16(values: jax.Array) -> jax.Array:
    bits = jax.lax.bitcast_convert_type(values, jnp.uint32) & jnp.uint32(4294901760)
    return jax.lax.bitcast_convert_type(bits, jnp.float32)


def _mask_live_rows(values: jax.Array, live: int, group: int) -> jax.Array:
    """Zero out padding rows beyond ``live`` within a ragged token group."""
    if live >= group:
        return values
    keep = jax.lax.broadcasted_iota(jnp.int32, values.shape, 0) < live
    return jnp.where(keep, values, jnp.zeros_like(values))


def is_supported_shape(t: int, m: int, d: int) -> bool:
    # Up to one tile, only the real rows move: DMAs take whole 8-row tiles.
    return t > 0 and t % (8 if t <= 128 else 16) == 0 and m == 4 and d == 5120


def _token_tile(t: int) -> int:
    """Tokens per pipelined tile: 32-token mix groups, else 16 (T % 32 != 0)."""
    for tile in (128, 96, 32, 80, 48, 16):
        if t % tile == 0:
            return tile
    raise ValueError(f"T={t} is not a multiple of 16")


_PREFILL_MHC_MOSAIC_FLAGS = {
    "XLA_TPU_RESCHEDULE_DMA_DONES": True,
    "XLA_SET_SPLIT_INPUT_OUTPUT_DMAS": True,
    "XLA_TPU_MATRES_ALAP_SLACK": 0,
}


def shifted_post_pre_rms(
    x: jax.Array,
    flat: jax.Array,
    post: jax.Array,
    comb: jax.Array,
    weight: jax.Array,
    scale: jax.Array,
    base: jax.Array,
    pre: jax.Array,
    *,
    rms_eps: float = 1e-20,
    hc_pre_eps: float = 1e-06,
    hc_sinkhorn_eps: float = 1e-06,
    hc_post_mult_value: float = 2.0,
    sinkhorn_repeat: int = 20,
    constrain_activations_to_hbm: bool = True,
    norm_weight: jax.Array | None = None,
    norm_eps: float = 1e-06,
    early_prep: bool = False,
    row_start: int = 0,
    row_count: int | None = None,
    out_buffers_in: tuple[jax.Array, ...] | None = None,
    return_fp8: bool = False,
    return_raw_carry: bool = False,
) -> Any:
    """Update residuals and collapse with incoming pre; predict the next gates.

    TPU7x: M=4, D=5120, positive local T divisible by 16 (by 32 uses 32-token
    mix groups; otherwise 16-token groups, e.g. T=240 in 80-token tiles), or
    T up to 128 divisible by 8: one tile of T rounded up to 32, moving only
    the T real rows (decode's 72 rows need no padded copies around the call).
    Activations are BF16; gates are FP32. Weight is packed BF16 [20480,128].
    Three-component mixing and BF16 residual/collapse rounding are retained;
    streamed square sums change the reference reduction order.

    Returns:
        - Default (``return_fp8=False, return_raw_carry=False``):
          ``(residual [T_total,M*D], next_post [T_total,M,1],
          next_comb [T_total,M,M], value [T_total,D], next_pre [T_total,M])``.
          Value includes RMSNorm when ``norm_weight [D]`` is supplied.
        - ``return_fp8=True, return_raw_carry=False``: appends slice-local
          FP8 quantized activations ``(q [t,D] fp8, row_scale [t,1] f32)``
          (7 outputs total, where ``t = row_count or T_total``).
        - ``return_raw_carry=True``: returns raw aliased HBM carry buffers
          ``(residual, value, pre_raw [M,T_total], post_raw [M,T_total],
          comb_raw [M,M,T_total])`` for a follow-up slice's ``out_buffers_in``;
          when ``return_fp8=True`` is also set, returns ``(carry, q, row_scale)``.

    Slicing (``row_count is not None``):
        Processes contiguous rows ``[row_start, row_start + row_count)`` of
        ``flat`` and the incoming gates; ``x`` must supply only the slice's
        ``row_count`` rows. Rows outside the slice are untouched unless passed
        in via ``out_buffers_in``.

    Other keyword arguments are JIT-static. ``early_prep`` builds tile 0's
    gate coefficients while the first activation tiles are still in flight
    instead of after they land.
    """
    # x may carry padding rows past the T rows of the residual when unsliced;
    # sliced calls pass exactly row_count slice-local rows.
    t_total, d = flat.shape[0], x.shape[1]
    t = t_total if row_count is None else row_count
    if row_count is not None:
        assert row_start % 128 == 0 and t % 128 == 0 and t_total % 128 == 0
        assert row_start >= 0 and row_start + t <= t_total
        assert x.ndim == 2 and x.shape[0] == t
    else:
        assert row_start == 0, "row_start needs row_count"
        assert x.ndim == 2 and x.shape[0] >= t
    if return_fp8:
        assert norm_weight is not None and t % 128 == 0
    # Every op is per token except the block-diagonal mix, which multiplies a
    # group's rows together: pad rows only need to be finite (masked to zero).
    ragged = t % 32 != 0 and t <= 128
    rows = -(-t // 32) * 32 if ragged else t
    token_tile = rows if ragged else _token_tile(t)
    num_tiles = rows // token_tile
    input_buffers = min(3, num_tiles)
    output_buffers = min(2, num_tiles)
    # Early stores shorten the drain for batches that fit in the input buffers.
    early_output = num_tiles <= input_buffers
    m = pre.shape[-1]
    width = m * d
    parts = 3
    info = pltpu.get_tpu_info()
    assert info.chip_version == pltpu.ChipVersion.TPU_7X, "Requires TPU7x"
    mixes = m * (m + 2)
    assert is_supported_shape(t, m, d)
    gate_tokens = (rows + 127) // 128 * 128
    tuning = PostPreTuning(
        token_tile,
        32 if token_tile % 32 == 0 else 16,
        256,
        (56 if return_fp8 else 50) * 1024 * 1024,
    )
    tile, group, columns = (
        tuning.token_tile,
        tuning.mix_group,
        tuning.collapse_columns,
    )
    assert flat.shape == (t_total, width) and pre.shape == (t_total, m)
    assert post.shape in ((t_total, m), (t_total, m, 1)) and comb.shape == (
        t_total,
        m,
        m,
    )
    assert x.dtype == flat.dtype == jnp.bfloat16
    assert post.dtype == comb.dtype == pre.dtype == jnp.float32
    assert weight.shape == (width, 128) and weight.dtype == jnp.bfloat16
    assert scale.shape == (3,) and base.shape == (mixes,)
    assert scale.dtype == base.dtype == jnp.float32
    norm_args = () if norm_weight is None else (norm_weight,)
    if norm_weight is not None:
        assert norm_weight.shape == (d,)
        assert norm_weight.dtype in (jnp.bfloat16, jnp.float32)

    def kernel(
        xh,
        rh,
        poh,
        ch,
        ph,
        wh,
        norm_refs,
        scale_h,
        base_h,
        _out_in_refs,
        yh,
        vh,
        pre_h,
        post_h,
        comb_h,
        *tail_refs,
    ):
        del _out_in_refs
        if return_fp8:
            qh, rsh = tail_refs[0], tail_refs[1]
            sc_refs = tail_refs[2:]
        else:
            qh = rsh = None
            sc_refs = tail_refs
        (
            output_y,
            output_v,
            output_sems,
            input_x,
            input_residual,
            input_sems,
            gate_scratch,
            norm_weight_scratch,
            wr,
            coeff,
            acts,
            sbuf,
            norm_square,
            sems,
            projection_buf,
            gate_pads,
            gate_params,
            mh,
            sh,
            gate_out,
            gate_out_sems,
            fp8_sc,
        ) = sc_refs
        output_q, q_scale_tile, q_scale_vm = (
            fp8_sc if return_fp8 else (None, None, None)
        )
        # Gates arrive and leave as [.., T] HBM arrays moved inside the call:
        # memory-space inputs cost XLA a copy per gate before the call.
        por, cr, pr = gate_pads
        gate_srcs = (
            (poh, ch, ph)
            if row_count is None
            else tuple(g.at[..., pl.ds(row_start, t)] for g in (poh, ch, ph))
        )
        small_copy_pairs = list(zip(gate_srcs, gate_scratch)) + list(
            zip((scale_h, base_h), gate_params)
        )
        norm_work_refs = norm_refs
        if norm_weight is not None:
            small_copy_pairs.append((norm_refs[0], norm_weight_scratch[0]))
            norm_work_refs = norm_weight_scratch
        small_copies = [
            pltpu.make_async_copy(src, dst, sems.at[i])
            for i, (src, dst) in enumerate(small_copy_pairs)
        ]
        weight_copy = pltpu.make_async_copy(wh, wr, sems.at[len(small_copies)])
        for copy in small_copies:
            copy.start()

        def pad_gates():
            for source, padded_gate in zip(gate_scratch, gate_pads):
                padded_gate[...] = jnp.zeros(padded_gate.shape, padded_gate.dtype)
                padded_gate[..., :t] = source[...]

        def load_gate(ref, tile_index):
            if tile % 128 == 0:
                return ref[..., pl.ds(tile_index * tile, tile)]
            # A 96-token tile may cross two 128-lane windows.
            start = tile_index * tile
            aligned = start // 128 * 128
            first = ref[..., pl.ds(aligned, 128)]
            second = ref[..., pl.ds(jnp.minimum(aligned + 128, gate_tokens - 128), 128)]
            pair = jnp.concatenate([first, second], axis=first.ndim - 1)
            return pltpu.roll(pair, (256 - start % 128) % 256, axis=pair.ndim - 1)[
                ..., :tile
            ]

        def prepare(tile_index, slot):
            # Map tokens to block diagonals; accumulate BF16 parts low to high.
            post_tile = load_gate(por, tile_index)
            comb_tile = load_gate(cr, tile_index)
            for ri in range(tile // group):
                diagonal = jnp.eye(group, dtype=jnp.float32)

                p = post_tile[:, ri * group : (ri + 1) * group]
                c = comb_tile[:, :, ri * group : (ri + 1) * group]
                cf = jnp.concatenate(
                    [
                        jnp.concatenate(
                            [p[j : j + 1, :] * diagonal]
                            + [c[i, j : j + 1, :] * diagonal for i in range(m)],
                            axis=1,
                        )
                        for j in range(m)
                    ],
                    axis=0,
                )
                pieces = []
                for part in range(parts):
                    bf = cf.astype(jnp.bfloat16)
                    pieces.append(bf)
                    cf = cf - bf.astype(jnp.float32)
                coeff[slot, ri, :, :] = jnp.concatenate(pieces[::-1], axis=1)

        def finish_projection(projected):
            pt = projected.T
            return pt[:mixes] + pt[mixes : 2 * mixes] + pt[2 * mixes : 3 * mixes]

        def store_vector(values, output, start):
            if tile % 128 == 0:
                output[:, pl.ds(start, tile)] = values
                return
            # Preserve adjacent tiles when this write crosses a lane window.
            block = start // 128 * 128
            offset = start % 128
            pair = jnp.pad(values, ((0, 0), (0, 256 - tile)))
            positioned = pltpu.roll(pair, offset, axis=1)
            lane = jnp.arange(128)
            mask = (lane >= offset) & (lane < offset + tile)
            output[:, pl.ds(block, 128)] = jnp.where(
                mask[None, :], positioned[:, :128], output[:, pl.ds(block, 128)]
            )

            @pl.when(offset + tile > 128)
            def second():
                mask = lane + 128 < offset + tile
                output[:, pl.ds(block + 128, 128)] = jnp.where(
                    mask[None, :],
                    positioned[:, 128:],
                    output[:, pl.ds(block + 128, 128)],
                )

        def store_projection(projected, tile_index):
            store_vector(finish_projection(projected), mh, tile_index * tile)

        if tile % 128 != 0:
            mh[...] = jnp.zeros((mixes, gate_tokens), jnp.float32)
            sh[...] = jnp.zeros((1, gate_tokens), jnp.float32)
        projection_buf[...] = jnp.zeros((tile, 128), dtype=jnp.float32)

        def input_copies(tile_index):
            slot = tile_index % input_buffers
            src = pl.ds(0, t) if ragged else pl.ds(tile_index * tile, tile)
            r_src = (
                src if row_count is None else pl.ds(row_start + tile_index * tile, tile)
            )
            dst = pl.ds(0, t) if ragged else pl.ds(0, tile)
            return (
                pltpu.make_async_copy(
                    xh.at[src, :], input_x.at[slot, dst, :], input_sems.at[slot, 0]
                ),
                pltpu.make_async_copy(
                    rh.at[r_src, :],
                    input_residual.at[slot, dst, :],
                    input_sems.at[slot, 1],
                ),
            )

        def output_copy(tile_index, component):
            slot = tile_index % output_buffers
            src = pl.ds(0, t) if ragged else pl.ds(0, tile)
            if component == 2:
                assert output_q is not None and qh is not None
                return pltpu.make_async_copy(
                    output_q.at[slot, src, :],
                    qh.at[pl.ds(tile_index * tile, tile), :],
                    output_sems.at[slot, 2],
                )
            dst = (
                pl.ds(0, t)
                if ragged
                else pl.ds(
                    (row_start if row_count is not None else 0) + tile_index * tile,
                    tile,
                )
            )
            source = (output_y, output_v)[component]
            target = (yh, vh)[component]
            return pltpu.make_async_copy(
                source.at[slot, src, :],
                target.at[dst, :],
                output_sems.at[slot, component],
            )

        def output_copies(tile_index):
            n_comp = 3 if return_fp8 else 2
            return tuple(
                output_copy(tile_index, component) for component in range(n_comp)
            )

        def run_tile(tile_index, xr, rr, yr, vr, qr=None):
            previous_projected = projection_buf[...]

            if not early_prep:

                @pl.when(tile_index == 0)
                def wait_gates():
                    for copy in small_copies:
                        copy.wait()
                    pad_gates()
                    prepare(0, 0)

            pre_tile = load_gate(pr, tile_index)
            slot = tile_index % 2
            for ri in range(tile // group):
                r = pl.ds(ri * group, group)
                # Rows past T hold stale VMEM on ragged single-tile calls.
                live = t - ri * group if ragged else group
                acts[:group, :] = _mask_live_rows(xr[r, :], live, group)
                for i in range(m):
                    acts[pl.ds((i + 1) * group, group), :] = _mask_live_rows(
                        rr[r, pl.ds(i * d, d)], live, group
                    )
                # Accumulate squares from the rounded residual in column order.
                residual_squares = jnp.zeros((group, 128), jnp.float32)
                c = jnp.pad(
                    coeff[slot, ri, :, :], ((0, 0), (0, -parts * (m + 1) * group % 256))
                )
                value_squares = jnp.zeros((group, 128), jnp.float32)
                for ec in range(d // columns):
                    cs = pl.ds(ec * columns, columns)
                    a = acts[:, cs]
                    rhs = jnp.pad(
                        jnp.concatenate([a] * parts, axis=0),
                        ((0, -parts * (m + 1) * group % 256), (0, 0)),
                    )
                    result = jax.lax.dot(
                        c, rhs, preferred_element_type=jnp.float32
                    ).astype(jnp.bfloat16)
                    for j in range(m):
                        yr[r, pl.ds(j * d + ec * columns, columns)] = result[
                            j * group : (j + 1) * group, :
                        ]
                    terms = []
                    for j in range(m):
                        bf = result[j * group : (j + 1) * group, :]
                        for k in range(columns // 128):
                            q = bf[:, k * 128 : (k + 1) * 128].astype(jnp.float32)
                            residual_squares = residual_squares + q * q
                        terms.append(
                            pre_tile[j : j + 1, ri * group : (ri + 1) * group].T
                            * bf.astype(jnp.float32)
                        )
                    value_bf16 = functools.reduce(jnp.add, terms).astype(jnp.bfloat16)
                    vr[r, pl.ds(ec * columns, columns)] = value_bf16
                    if norm_weight is not None:
                        value_f32 = value_bf16.astype(jnp.float32)
                        for lane_group in range(columns // 128):
                            chunk = value_f32[
                                :, lane_group * 128 : (lane_group + 1) * 128
                            ]
                            value_squares = value_squares + chunk * chunk
                if norm_weight is not None:
                    norm_square[0][r, :] = jnp.sum(value_squares, axis=1, keepdims=True)
                sbuf[r, :] = jnp.sum(residual_squares, axis=1, keepdims=True)
                if norm_weight is not None:
                    _rms_norm_inplace(
                        vr.at[pl.ds(ri * group, group), :],
                        norm_work_refs[0],
                        norm_square[0][pl.ds(ri * group, group), :],
                        columns=columns,
                        eps=norm_eps,
                    )
                    if return_fp8 and qr is not None:
                        assert q_scale_tile is not None
                        amax = jnp.zeros((group, 1), jnp.float32)
                        for ec in range(d // columns):
                            cs = pl.ds(ec * columns, columns)
                            amax = jnp.maximum(
                                amax,
                                jnp.max(
                                    jnp.abs(vr[r, cs].astype(jnp.float32)),
                                    axis=-1,
                                    keepdims=True,
                                ),
                            )
                        # Reproduces _row_scale / rowquant_fp8 in
                        # kernels/fused_moe/v2/kernel.py (bf16 inverse scale,
                        # bf16 multiply) so fused FP8 matches MoE quantization.
                        sc = amax / jnp.float32(448.0)
                        ok = jnp.isfinite(sc) & (sc > jnp.float32(0.0))
                        sc = jnp.where(ok, sc, jnp.float32(0.0))
                        sinv = jnp.where(
                            ok,
                            jnp.float32(1.0) / jnp.where(ok, sc, jnp.float32(1.0)),
                            jnp.float32(0.0),
                        ).astype(jnp.bfloat16)
                        ok_b = jnp.broadcast_to(ok, (group, columns))
                        for ec in range(d // columns):
                            cs = pl.ds(ec * columns, columns)
                            vv = vr[r, cs]
                            qr[r, cs] = jnp.where(
                                ok_b, vv * sinv, jnp.zeros_like(vv)
                            ).astype(jnp.float8_e4m3fn)
                        q_scale_tile[r, :] = sc
            if early_output:
                for copy in output_copies(tile_index):
                    copy.start()
            if num_tiles > 1:  # one tile has no next tile to prepare
                prepare(
                    jnp.minimum(tile_index + 1, num_tiles - 1),
                    (tile_index + 1) % 2,
                )

            @pl.when(tile_index == 0)
            def wait_weight():
                weight_copy.wait()

            projection_buf[...] = jax.lax.dot(
                yr[...], wr[...], preferred_element_type=jnp.float32
            )
            store_projection(previous_projected, jnp.maximum(tile_index - 1, 0))
            store_vector(sbuf[...].T, sh, tile_index * tile)
            if return_fp8:
                assert q_scale_tile is not None and q_scale_vm is not None
                store_vector(q_scale_tile[...].T, q_scale_vm, tile_index * tile)

        for index in range(input_buffers):
            for copy in input_copies(index):
                copy.start()
            if index == 0:
                weight_copy.start()
        if early_prep:
            for copy in small_copies:
                copy.wait()
            pad_gates()
            prepare(0, 0)

        def body(tile_index, unused):
            for copy in input_copies(tile_index):
                copy.wait()
            if num_tiles > output_buffers:

                @pl.when(tile_index >= output_buffers)
                def wait_output_slot():
                    for copy in output_copies(tile_index - output_buffers):
                        copy.wait()

            slot = tile_index % input_buffers
            output_slot = tile_index % output_buffers
            run_tile(
                tile_index,
                input_x.at[slot],
                input_residual.at[slot],
                output_y.at[output_slot],
                output_v.at[output_slot],
                output_q.at[output_slot]
                if (return_fp8 and output_q is not None)
                else None,
            )
            if not early_output:
                for copy in output_copies(tile_index):
                    copy.start()
            if num_tiles > input_buffers:

                @pl.when(tile_index + input_buffers < num_tiles)
                def prefetch():
                    for copy in input_copies(tile_index + input_buffers):
                        copy.start()

            return unused

        jax.lax.fori_loop(0, num_tiles, body, None)
        store_projection(projection_buf[...], num_tiles - 1)
        gates = _gate_values(
            mh[...],
            sh[...],
            gate_params[0][...],
            gate_params[1][...],
            m=m,
            hidden_size=d,
            **gate_constants,
        )
        outs = []
        for index, (value, scratch, target) in enumerate(
            zip(gates, gate_out, (pre_h, post_h, comb_h))
        ):
            scratch[...] = value[..., :t]
            dst_target = (
                target if row_count is None else target.at[..., pl.ds(row_start, t)]
            )
            outs.append(
                pltpu.make_async_copy(scratch, dst_target, gate_out_sems.at[index])
            )
            outs[-1].start()
        if return_fp8:
            assert q_scale_vm is not None and rsh is not None
            outs.append(pltpu.make_async_copy(q_scale_vm, rsh, gate_out_sems.at[3]))
            outs[-1].start()
        # The last tiles drain while the gates compute.
        for index in range(num_tiles - output_buffers, num_tiles):
            for copy in output_copies(index):
                copy.wait()
        for copy in outs:
            copy.wait()

    hbm = pl.BlockSpec(memory_space=pltpu.HBM)
    gate_args = (post.reshape(t_total, m).T, comb.transpose(1, 2, 0), pre.T)
    gate_scratch_shapes = tuple(
        pltpu.VMEM((*g.shape[:-1], t), g.dtype) for g in gate_args
    )
    out_in = () if out_buffers_in is None else tuple(out_buffers_in)
    assert len(out_in) in (0, 5), "out_buffers_in takes all five carry buffers"
    assert out_buffers_in is None or out_in
    gate_pad_shapes = tuple(
        pltpu.VMEM((*g.shape[:-1], gate_tokens), g.dtype) for g in gate_args
    )
    gate_out_shapes = ((m, t), (m, t), (m, m, t))
    gate_constants = dict(
        rms_eps=rms_eps,
        hc_pre_eps=hc_pre_eps,
        hc_sinkhorn_eps=hc_sinkhorn_eps,
        hc_post_mult_value=hc_post_mult_value,
        sinkhorn_repeat=sinkhorn_repeat,
    )
    in_specs = (
        [hbm] * 6
        + [tuple(pl.BlockSpec(memory_space=pltpu.HBM) for _ in norm_args)]
        + [hbm] * 2
        + [tuple(hbm for _ in out_in)]
    )
    # 3 gate inputs + scale + base + optional norm weight + packed mix weight.
    num_setup_copies = len(gate_args) + 2 + len(norm_args) + 1
    base_leaves = 8 + len(norm_args)
    num_input_leaves = base_leaves + len(out_in)
    fp8_out = (
        [
            jax.ShapeDtypeStruct((t, d), jnp.float8_e4m3fn),
            jax.ShapeDtypeStruct((1, t), jnp.float32),
        ]
        if return_fp8
        else []
    )
    fp8_sc_shapes = (
        (
            pltpu.VMEM((output_buffers, tile, d), jnp.float8_e4m3fn),
            pltpu.VMEM((tile, 1), jnp.float32),
            pltpu.VMEM((1, gate_tokens), jnp.float32),
        )
        if return_fp8
        else ()
    )
    compiler_kwargs = {"flags": _PREFILL_MHC_MOSAIC_FLAGS} if t >= 512 else {}
    raw_outs = pl.pallas_call(
        kernel,
        in_specs=in_specs,
        out_specs=[hbm] * (5 + len(fp8_out)),
        out_shape=[jax.ShapeDtypeStruct((t_total, k), flat.dtype) for k in (width, d)]
        + [
            jax.ShapeDtypeStruct((*shape[:-1], t_total), jnp.float32)
            for shape in gate_out_shapes
        ]
        + fp8_out,
        input_output_aliases={base_leaves + i: i for i in range(len(out_in))},
        scratch_shapes=[
            pltpu.VMEM((output_buffers, tile, width), jnp.bfloat16),
            pltpu.VMEM((output_buffers, tile, d), jnp.bfloat16),
            pltpu.SemaphoreType.DMA((output_buffers, 3 if return_fp8 else 2)),
            pltpu.VMEM((input_buffers, tile, d), jnp.bfloat16),
            pltpu.VMEM((input_buffers, tile, width), jnp.bfloat16),
            pltpu.SemaphoreType.DMA((input_buffers, 2)),
            gate_scratch_shapes,
            tuple(pltpu.VMEM(arg.shape, arg.dtype) for arg in norm_args),
            pltpu.VMEM(weight.shape, weight.dtype),
            pltpu.VMEM(
                (2, tile // group, m * group, parts * (m + 1) * group), jnp.bfloat16
            ),
            pltpu.VMEM(((m + 1) * group, d), jnp.bfloat16),
            pltpu.VMEM((tile, 1), jnp.float32),
            (pltpu.VMEM((tile, 1), jnp.float32),) if norm_weight is not None else (),
            pltpu.SemaphoreType.DMA((num_setup_copies,)),
            pltpu.VMEM((tile, 128), jnp.float32),
            gate_pad_shapes,
            (pltpu.VMEM((3,), jnp.float32), pltpu.VMEM((mixes,), jnp.float32)),
            pltpu.VMEM((mixes, gate_tokens), jnp.float32),
            pltpu.VMEM((1, gate_tokens), jnp.float32),
            tuple(pltpu.VMEM(shape, jnp.float32) for shape in gate_out_shapes),
            pltpu.SemaphoreType.DMA((len(gate_out_shapes) + int(return_fp8),)),
            fp8_sc_shapes,
        ],
        compiler_params=pltpu.CompilerParams(
            vmem_limit_bytes=tuning.vmem_limit_bytes,
            allow_input_fusion=(False,) * num_input_leaves,
            **compiler_kwargs,
        ),
        cost_estimate=pl.CostEstimate(
            flops=int(2 * t * width * mixes),
            transcendentals=int(t * mixes * sinkhorn_repeat),
            bytes_accessed=int(4 * t * (width + d) + 2 * width * 128),
        ),
    )(
        pltpu.with_memory_space_constraint(x, pltpu.HBM)
        if constrain_activations_to_hbm
        else x,
        pltpu.with_memory_space_constraint(flat, pltpu.HBM)
        if constrain_activations_to_hbm
        else flat,
        *(pltpu.with_memory_space_constraint(g, pltpu.HBM) for g in gate_args),
        pltpu.with_memory_space_constraint(weight, pltpu.HBM),
        tuple(pltpu.with_memory_space_constraint(arg, pltpu.HBM) for arg in norm_args),
        pltpu.with_memory_space_constraint(scale, pltpu.HBM),
        pltpu.with_memory_space_constraint(base, pltpu.HBM),
        tuple(pltpu.with_memory_space_constraint(o, pltpu.HBM) for o in out_in),
    )
    residual, value, new_pre, new_post, new_comb = raw_outs[:5]
    if return_raw_carry:
        carry = (residual, value, new_pre, new_post, new_comb)
        if return_fp8:
            return carry, raw_outs[5], raw_outs[6][0, :, None]
        return carry
    std = (
        residual,
        new_post.T[:, :, None],
        new_comb.transpose(2, 0, 1),
        value,
        new_pre.T,
    )
    if return_fp8:
        return (*std, raw_outs[5], raw_outs[6][0, :, None])
    return std


def _rms_norm_inplace(value_ref, weight_ref, square, *, columns: int, eps: float):
    """Normalize a BF16 token group in VMEM using column fragments."""
    _, width = value_ref.shape
    inverse_rms = jax.lax.rsqrt(square / width + eps)
    for column in range(width // columns):
        cs = pl.ds(column * columns, columns)
        part = value_ref[:, cs].astype(jnp.float32)
        weight = weight_ref[cs].astype(jnp.float32)[None, :]
        value_ref[:, cs] = (part * inverse_rms * weight).astype(value_ref.dtype)


def _pre_gates(
    mix: jax.Array,
    square: jax.Array,
    scale: jax.Array,
    base: jax.Array,
    *,
    hidden_size: int,
    rms_eps: float = 1e-20,
    hc_pre_eps: float = 1e-06,
    hc_sinkhorn_eps: float = 1e-06,
    hc_post_mult_value: float = 2.0,
    sinkhorn_repeat: int = 20,
    tokens: int | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """FP32 gates from logits [M*(M+2),T] and square sums [1,T]; hidden_size=D.

    ``tokens`` (single-block T only) keeps the first ``tokens`` gate columns.
    """
    mixes, t = mix.shape
    m = math.isqrt(mixes + 1) - 1
    assert m > 0 and mixes == m * (m + 2), "Expected M*(M+2) mix logits"
    block = t if t <= 1024 else math.gcd(t, 1024)
    assert t > 0 and block % 128 == 0 and (t % block == 0), (
        "Gate token count must be a positive multiple of 128"
    )
    assert hidden_size > 0, "hidden_size must be positive"
    assert square.shape == (1, t) and scale.shape == (3,) and (base.shape == (mixes,))
    assert mix.dtype == square.dtype == scale.dtype == base.dtype == jnp.float32
    if not isinstance(sinkhorn_repeat, int) or sinkhorn_repeat < 1:
        raise ValueError("sinkhorn_repeat must be a positive static integer")
    width = t if tokens is None else tokens
    assert width == t or (block == t and 0 < width < t)

    def gate_kernel(mr, sr, scr, br, pre_out, post_out, comb_out):
        pre_mix, post_mix, comb_mix = _gate_values(
            mr[...],
            sr[...],
            scr[...],
            br[...],
            m=m,
            hidden_size=hidden_size,
            rms_eps=rms_eps,
            hc_pre_eps=hc_pre_eps,
            hc_sinkhorn_eps=hc_sinkhorn_eps,
            hc_post_mult_value=hc_post_mult_value,
            sinkhorn_repeat=sinkhorn_repeat,
        )
        pre_out[...] = pre_mix[..., :width]
        post_out[...] = post_mix[..., :width]
        comb_out[...] = comb_mix[..., :width]

    pre, post, comb = pl.pallas_call(
        gate_kernel,
        grid=(t // block,),
        in_specs=[
            pl.BlockSpec((mixes, block), lambda i: (0, i)),
            pl.BlockSpec((1, block), lambda i: (0, i)),
            pl.BlockSpec((3,), lambda i: (0,)),
            pl.BlockSpec((mixes,), lambda i: (0,)),
        ],
        out_specs=[
            pl.BlockSpec((m, min(block, width)), lambda i: (0, i)),
            pl.BlockSpec((m, min(block, width)), lambda i: (0, i)),
            pl.BlockSpec((m, m, min(block, width)), lambda i: (0, 0, i)),
        ],
        out_shape=[
            jax.ShapeDtypeStruct(shape, jnp.float32)
            for shape in ((m, width), (m, width), (m, m, width))
        ],
        compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel",)),
    )(mix, square, scale, base)
    return (pre.T, post.T, comb.transpose(2, 0, 1))


def _gate_values(
    mix,
    square,
    scale,
    base,
    *,
    m: int,
    hidden_size: int,
    rms_eps: float,
    hc_pre_eps: float,
    hc_sinkhorn_eps: float,
    hc_post_mult_value: float,
    sinkhorn_repeat: int,
):
    """Gates [M,T], [M,T], [M,M,T] from logits [M*(M+2),T], squares [1,T]."""
    block = mix.shape[-1]
    mixed = mix * jax.lax.rsqrt(square / (m * hidden_size) + rms_eps)
    scales = scale[:, None]
    bias = base[:, None]
    pre_logits = mixed[:m, :] * scales[:1, :] + bias[:m, :]
    pre_mix = jax.nn.sigmoid(pre_logits) + hc_pre_eps
    post_logits = mixed[m : 2 * m, :] * scales[1:2, :] + bias[m : 2 * m, :]
    post_mix = jax.nn.sigmoid(post_logits) * hc_post_mult_value
    comb_logits = (mixed[2 * m :, :] * scales[2:3, :] + bias[2 * m :, :]).reshape(
        m, m, block
    )
    comb_mix = jax.nn.softmax(comb_logits, axis=1) + hc_sinkhorn_eps
    comb_mix = comb_mix / (jnp.sum(comb_mix, axis=0, keepdims=True) + hc_sinkhorn_eps)
    for _ in range(sinkhorn_repeat - 1):
        comb_mix = comb_mix / (
            jnp.sum(comb_mix, axis=1, keepdims=True) + hc_sinkhorn_eps
        )
        comb_mix = comb_mix / (
            jnp.sum(comb_mix, axis=0, keepdims=True) + hc_sinkhorn_eps
        )
    return pre_mix, post_mix, comb_mix
