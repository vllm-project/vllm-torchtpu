# SPDX-License-Identifier: Apache-2.0
"""4-bit TurboQuant (TQ4) compression for DeepSeek-V4.1 CSA2 attention.

Compresses the entire 512-dim post-RoPE CSA2 latent from 512 bytes/record
(128 int32 words, FP8) to **256 bytes/record** (64 int32 words, 2 records per
128-word TPU row) plus the existing FP32 scalar norm-corrected scale companion
(260 B vs 516 B = ~1.98x total CSA main KV cache reduction).

Uses an orthonormal 512x512 Sylvester Walsh-Hadamard transform (H_512) and
an affine-FP8 4-bit SWAR codebook:
- `encode_csa2_kv_tq4`: rotates post-RoPE BF16 [N, 512] by H_512, quantizes to
  16 affine-FP8 levels, packs into 64 int32 words in (b0, b1, b2, b3) band
  order matching `_delta_swap` -> `pltpu.bitcast(u32, fp8).reshape(64, 256)`.
- `publish_csa2_kv_tq4`: SparseCore scatters 64-word half-rows into 1 or 2
  `int32[rows, 128]` banks and `float32[2*rows]` scale banks.
- `gather_csa2_kv_sc_tq4`: SparseCore gathers 64-word half-rows from 1 or 2
  banks and packs 2 records per 128-word row with `_delta_swap(16, 0xFFFF)`
  into `int32[T, 256, 128]` + `float32[T, 512]`.
"""

from __future__ import annotations

import functools
import math
from typing import Any, cast

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

# Affine-FP8 4-bit SWAR codebook: mapping 3-bit magnitude `mag in 0..7` via
# `mag * 3 + 2` gives float8_e4m3fn bit patterns 2, 5, 8, 11, 14, 18, 24, 30
# (subnormals/normals representing [2, 5, 8, 11, 14, 18, 24, 30] / 512).
_MLA_FP8_POS_LEVELS = np.array(
    [2, 5, 8, 11, 14, 18, 24, 30], dtype=np.float32
) / np.float32(512.0)
# Scalar multiplier minimizing MSE of `_MLA_FP8_POS_LEVELS` against N(0, 1/512)
# (Gaussian quadrature minimizer for H_512-rotated unit vectors in R^512).
MLA_TQ_FP8_SCALE = 2.009064

_NORM_EPS = 1e-8
_CENTROID_NORM_EPS = 1e-16
TQ4_RECORD_WORDS = 64
TQ4_RECORDS_PER_ROW = 2


@functools.cache
def _h512_np() -> np.ndarray:
    """Orthonormal symmetric 512x512 Sylvester Walsh-Hadamard matrix (f32)."""
    h = np.array([[1.0]], dtype=np.float64)
    while h.shape[0] < 512:
        h = np.block([[h, h], [h, -h]])
    return (h / math.sqrt(512.0)).astype(np.float32)


def unpack_mla_fp8_nibbles_u32(
    codes_u32: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """SWAR unpack `uint32` words of 4-bit codes into `(lo, hi)` `fp8` bytes."""
    sign_lo = (codes_u32 & jnp.uint32(0x08080808)) << jnp.uint32(4)
    mag_lo = codes_u32 & jnp.uint32(0x07070707)
    fp8_lo = sign_lo | (mag_lo * jnp.uint32(3) + jnp.uint32(0x02020202))
    sign_hi = codes_u32 & jnp.uint32(0x80808080)
    mag_hi = (codes_u32 >> jnp.uint32(4)) & jnp.uint32(0x07070707)
    fp8_hi = sign_hi | (mag_hi * jnp.uint32(3) + jnp.uint32(0x02020202))
    return fp8_lo, fp8_hi


def _delta_swap(x: Any, y: Any, shift: int, mask: Any) -> tuple[Any, Any]:
    tmp = jnp.bitwise_and(jnp.bitwise_xor(jnp.right_shift(x, shift), y), mask)
    return (
        jnp.bitwise_xor(x, jnp.left_shift(tmp, shift)),
        jnp.bitwise_xor(y, tmp),
    )


def rotate_h512(x: jax.Array) -> jax.Array:
    """Apply orthonormal symmetric H_512 along the last dimension (512)."""
    h512 = jnp.asarray(
        _h512_np(), dtype=jnp.bfloat16 if x.dtype == jnp.bfloat16 else jnp.float32
    )
    if x.dtype == jnp.bfloat16:
        y = jnp.einsum(
            "...d,de->...e",
            x,
            h512,
            preferred_element_type=jnp.float32,
        )
    else:
        y = jnp.einsum(
            "...d,de->...e",
            x.astype(jnp.float32),
            h512,
            precision=lax.Precision.HIGHEST,
        )
    return y.astype(x.dtype)


def encode_csa2_tq4_core(
    values: jax.Array, h512: jax.Array
) -> tuple[jax.Array, jax.Array]:
    """Post-RoPE [N, 512] -> INT32 [N, 64] TQ4 words, FP32 [N, 1] scales.

    Shared between `encode_csa2_kv_tq4` and the fused `compress_rope` Pallas
    kernel. Packs 512 4-bit sign-magnitude affine-FP8 codes into 64 uint32
    words in `(b0=0..63, b1=128..191, b2=64..127, b3=192..255)` band order so
    `_delta_swap(x, y, 16, 0x0000FFFF)` on SparseCore lands each pair of tokens
    contiguously in `pltpu.bitcast(u32[32, 128], fp8).reshape(64, 256)`.
    """
    pos_levels = _MLA_FP8_POS_LEVELS
    pos_c = (pos_levels * np.float32(MLA_TQ_FP8_SCALE)).astype(np.float32)
    m = ((pos_c[:-1] + pos_c[1:]) * 0.5).astype(np.float32)

    y = jnp.dot(values.astype(jnp.bfloat16), h512, preferred_element_type=jnp.float32)
    norm_sq = jnp.sum(y * y, axis=-1, keepdims=True)
    norm = jnp.sqrt(norm_sq + jnp.float32(_NORM_EPS))
    y_unit = y / norm

    sign = jnp.where(y_unit < 0.0, jnp.uint32(8), jnp.uint32(0))
    ay = jnp.abs(y_unit)
    b2 = ay > jnp.float32(m[3])
    b1 = ay > jnp.where(b2, jnp.float32(m[5]), jnp.float32(m[1]))
    b0 = ay > jnp.where(
        b2,
        jnp.where(b1, jnp.float32(m[6]), jnp.float32(m[4])),
        jnp.where(b1, jnp.float32(m[2]), jnp.float32(m[0])),
    )
    mag = (
        (b2.astype(jnp.uint32) << jnp.uint32(2))
        | (b1.astype(jnp.uint32) << jnp.uint32(1))
        | b0.astype(jnp.uint32)
    )
    codes = sign | mag  # uint32 [N, 512]

    c_val = jnp.where(
        b2,
        jnp.where(
            b1,
            jnp.where(b0, jnp.float32(pos_levels[7]), jnp.float32(pos_levels[6])),
            jnp.where(b0, jnp.float32(pos_levels[5]), jnp.float32(pos_levels[4])),
        ),
        jnp.where(
            b1,
            jnp.where(b0, jnp.float32(pos_levels[3]), jnp.float32(pos_levels[2])),
            jnp.where(b0, jnp.float32(pos_levels[1]), jnp.float32(pos_levels[0])),
        ),
    )
    c_norm = jnp.sqrt(
        jnp.sum(c_val * c_val, axis=-1, keepdims=True) + jnp.float32(_CENTROID_NORM_EPS)
    )
    scales = jnp.where(norm_sq > 0.0, norm / c_norm, jnp.float32(0.0))

    raw_256 = codes[:, :256] | (codes[:, 256:] << jnp.uint32(4))  # uint32 [N, 256]
    words = (
        raw_256[:, 0:64]
        | (raw_256[:, 128:192] << jnp.uint32(8))
        | (raw_256[:, 64:128] << jnp.uint32(16))
        | (raw_256[:, 192:256] << jnp.uint32(24))
    )
    return lax.bitcast_convert_type(words, jnp.int32), scales


@jax.jit
def encode_csa2_kv_tq4(latent: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Post-RoPE BF16 [N, 512] -> INT32 [N, 64] TQ4 words, FP32 [N] scales."""
    if latent.ndim != 2 or latent.shape[1] != 512 or latent.dtype != jnp.bfloat16:
        raise ValueError("CSA2 TQ4 latents must be BF16 [N, 512]")
    h512 = jnp.asarray(_h512_np(), dtype=jnp.bfloat16)
    words, scales = encode_csa2_tq4_core(latent, h512)
    return words, scales.squeeze(-1)


@functools.partial(jax.jit, donate_argnums=(0, 1))
def publish_csa2_kv_tq4(
    words: jax.Array | tuple[jax.Array, jax.Array],
    scales: jax.Array | tuple[jax.Array, jax.Array],
    records: jax.Array,
    encoded_words: jax.Array,
    encoded_scales: jax.Array,
) -> tuple[
    jax.Array | tuple[jax.Array, jax.Array], jax.Array | tuple[jax.Array, jax.Array]
]:
    """Publish 64-word TQ4 records into 1 or 2 `int32[rows, 128]` banks."""
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu
    from jax.experimental.pallas import tpu_sc as plsc

    banked = isinstance(words, tuple)
    banks = words if banked else (words,)
    scale_banks = scales if isinstance(scales, tuple) else (scales,)
    if len(banks) not in (1, 2) or len(banks) != len(scale_banks):
        raise ValueError("TQ4 publication requires matching one or two banks")
    for bank, scale_bank in zip(banks, scale_banks, strict=True):
        if bank.ndim != 2 or bank.shape[1] != 128 or bank.dtype != jnp.int32:
            raise ValueError("TQ4 word banks must be INT32 [rows, 128]")
        if (
            scale_bank.shape != (bank.shape[0] * TQ4_RECORDS_PER_ROW,)
            or scale_bank.dtype != jnp.float32
        ):
            raise ValueError("TQ4 scale banks must be FP32 [2 * rows]")
    if (
        records.ndim != 1
        or records.dtype != jnp.int32
        or encoded_words.ndim != 2
        or encoded_words.shape != (records.shape[0], TQ4_RECORD_WORDS)
        or encoded_words.dtype != jnp.int32
        or encoded_scales.shape not in ((records.shape[0],), (records.shape[0], 1))
        or encoded_scales.dtype != jnp.float32
    ):
        raise ValueError("TQ4 encoded publication has incompatible shapes")
    if not records.size:
        return words, scales

    info = pltpu.get_tpu_info().sparse_core
    assert info is not None
    lanes, cores = info.num_lanes, info.num_cores * info.num_subcores
    padding = -records.size % (lanes * cores)
    ids = jnp.pad(records, (0, padding), constant_values=-1)
    values = jnp.pad(encoded_words, ((0, padding), (0, 0)))
    value_scales = jnp.pad(encoded_scales.reshape(-1), (0, padding))
    mesh = plsc.VectorSubcoreMesh(
        num_cores=info.num_cores,
        num_subcores=info.num_subcores,
        core_axis_name="core",
        subcore_axis_name="subcore",
    )
    bank_shapes = tuple(b.shape for b in banks)
    word_refs = tuple(jax.new_ref(b.reshape(-1, TQ4_RECORD_WORDS)) for b in banks)
    scale_refs = tuple(jax.new_ref(b) for b in scale_banks)
    bank_capacities = tuple(b.shape[0] * TQ4_RECORDS_PER_ROW for b in banks)

    def kernel(ids_ref, values_ref, scales_ref, out_words, out_scales, sem):
        core = jax.lax.axis_index((mesh.core_axis_name, mesh.subcore_axis_name))

        def store(selected, word, scale):
            copies = []
            base = 0
            for bank in range(len(banks)):
                cap = bank_capacities[bank]
                valid = (selected[...] >= base) & (selected[...] < base + cap)
                indices = plsc.Indices(
                    jnp.where(valid, selected[...] - base, -1), ignored_value=-1
                )
                for kind, (src, dst) in enumerate(
                    ((word, out_words[bank]), (scale, out_scales[bank]))
                ):
                    copy = pltpu.make_async_copy(
                        src, dst.at[indices], sem.at[bank, kind]
                    )
                    copy.start()
                    copies.append(copy)
                base += cap
            for copy in copies:
                copy.wait()

        pltpu.emit_pipeline(
            store,
            grid=(ids.size // (lanes * cores),),
            in_specs=(
                pl.BlockSpec((lanes,), lambda b: (b * cores + core,)),
                pl.BlockSpec(
                    (lanes, TQ4_RECORD_WORDS), lambda b: (b * cores + core, 0)
                ),
                pl.BlockSpec((lanes,), lambda b: (b * cores + core,)),
            ),
        )(ids_ref, values_ref, scales_ref)

    pl.kernel(
        kernel,
        mesh=mesh,
        scratch_types=(pltpu.SemaphoreType.DMA((len(banks), 2)),),
        compiler_params=pltpu.CompilerParams(
            use_tc_tiling_on_sc=False,
            needs_layout_passes=True,
            disable_bounds_checks=True,
        ),
        name="csa2_publish_tq4_words_scales",
    )(
        ids,
        values,
        value_scales,
        word_refs,
        scale_refs,
    )
    out_words = tuple(
        r[...].reshape(shape) for r, shape in zip(word_refs, bank_shapes, strict=True)
    )
    out_scales = tuple(r[...] for r in scale_refs)
    return (out_words, out_scales) if banked else (out_words[0], out_scales[0])


@functools.partial(jax.jit, static_argnames=("deep",))
def gather_csa2_kv_sc_tq4(
    words: jax.Array | tuple[jax.Array, jax.Array],
    scales: jax.Array | tuple[jax.Array, jax.Array],
    records: jax.Array,
    *,
    deep: bool = False,
) -> tuple[jax.Array, jax.Array]:
    """SparseCore TQ4 gather: returns `(int32[T, 256, 128], float32[T, 512])`."""
    banks = words if isinstance(words, tuple) else (words,)
    scale_banks = scales if isinstance(scales, tuple) else (scales,)
    if len(banks) not in (1, 2) or len(banks) != len(scale_banks):
        raise ValueError("CSA2 TQ4 requires matching one or two word/scale banks")
    for bank, scale in zip(banks, scale_banks, strict=True):
        if bank.ndim != 2 or bank.shape[1] != 128 or bank.dtype != jnp.int32:
            raise ValueError("CSA2 TQ4 word banks must be INT32 [rows, 128]")
        if (
            not bank.shape[0]
            or scale.shape != (bank.shape[0] * TQ4_RECORDS_PER_ROW,)
            or scale.dtype != jnp.float32
        ):
            raise ValueError("CSA2 TQ4 scale banks must be nonempty FP32 [2 * rows]")
    if records.ndim != 2 or records.shape[1] != 512 or records.dtype != jnp.int32:
        raise ValueError("CSA2 TQ4 selection IDs must be INT32 [T, 512]")
    if not records.size:
        return (
            jnp.zeros((records.shape[0], 256, 128), jnp.int32),
            jnp.zeros(records.shape, jnp.float32),
        )
    banks_64 = tuple(b.reshape(-1, TQ4_RECORD_WORDS) for b in banks)
    if deep:
        return _gather_sc_tq4_banked_deep(banks_64, scale_banks, records)
    return _gather_sc_tq4_banked(banks_64, scale_banks, records)


def _pack_stream_pairs(src_ref: Any, dst_ref: Any, lanes: int) -> None:
    """Pack `(lanes, 64)` int32 -> `(lanes // 2, 128)` int32 via `_delta_swap`."""
    from jax.experimental import pallas as pl

    low_16 = jnp.uint32(0x0000FFFF)
    for pair in range(lanes // 2):
        x = lax.bitcast_convert_type(src_ref[pl.ds(2 * pair, 1), :], jnp.uint32)
        y = lax.bitcast_convert_type(src_ref[pl.ds(2 * pair + 1, 1), :], jnp.uint32)
        x_sw, y_sw = _delta_swap(x, y, 16, low_16)
        out_row = pl.ds(pair, 1)
        dst_ref[out_row, pl.ds(0, TQ4_RECORD_WORDS)] = lax.bitcast_convert_type(
            x_sw, jnp.int32
        )
        dst_ref[out_row, pl.ds(TQ4_RECORD_WORDS, TQ4_RECORD_WORDS)] = (
            lax.bitcast_convert_type(y_sw, jnp.int32)
        )


def _gather_sc_tq4_banked(words_64, scales, records):
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu
    from jax.experimental.pallas import tpu_sc as plsc

    info = pltpu.get_tpu_info().sparse_core
    assert info is not None
    lanes = info.num_lanes
    half_lanes = lanes // TQ4_RECORDS_PER_ROW
    cores = info.num_cores * info.num_subcores
    streams, subchunks = (4 if len(words_64) == 1 else 2), 512 // lanes
    block = cores * lanes * subchunks
    count = records.size
    padding = -count % block
    indices = jnp.pad(records.reshape(-1), (0, padding), constant_values=-1)
    mesh = plsc.VectorSubcoreMesh(
        num_cores=info.num_cores,
        num_subcores=info.num_subcores,
        core_axis_name="core",
        subcore_axis_name="subcore",
    )

    def kernel(
        word_refs,
        scale_refs,
        ids_ref,
        word_out,
        scale_out,
        word_buf,
        pack_buf,
        scale_buf,
        read_sem,
        write_sem,
    ):
        core = jax.lax.axis_index((mesh.core_axis_name, mesh.subcore_axis_name))
        split = word_refs[0].shape[0]
        steps = subchunks // streams

        def outer(ids):
            base = (pl.program_id(0) * cores + core) * subchunks * lanes

            def gather(step, wait=False):
                slot = step % 2
                for stream in range(streams):
                    selected = ids[pl.ds((step * streams + stream) * lanes, lanes)]
                    if not wait:
                        word_buf[slot, stream] = jnp.zeros(
                            (lanes, TQ4_RECORD_WORDS), jnp.int32
                        )
                        scale_buf[slot, stream] = jnp.zeros((lanes,), jnp.float32)
                    for bank in range(len(words_64)):
                        own = (selected >= 0) & (
                            selected >= split if bank else selected < split
                        )
                        local = selected - split if bank else selected
                        indexed = plsc.Indices(
                            jnp.where(own, local, -1), ignored_value=-1
                        )
                        for kind, (src, dst) in enumerate(
                            ((word_refs[bank], word_buf), (scale_refs[bank], scale_buf))
                        ):
                            copy = pltpu.make_async_copy(
                                src.at[indexed],
                                dst.at[slot, stream],
                                read_sem.at[slot, bank, stream, kind],
                            )
                            if wait:
                                copy.wait()
                            else:
                                copy.start()

            def step(index, _):
                slot = index % 2
                gather(index, wait=True)

                @pl.when(index + 1 < steps)
                def prefetch():
                    gather(index + 1)

                copies = []
                for stream in range(streams):
                    _pack_stream_pairs(
                        word_buf.at[slot, stream], pack_buf.at[slot, stream], lanes
                    )
                    offset = base + (index * streams + stream) * lanes
                    cp_w = pltpu.make_async_copy(
                        pack_buf.at[slot, stream],
                        word_out.at[pl.ds(offset // 2, half_lanes)],
                        write_sem.at[stream, 0],
                    )
                    cp_w.start()
                    copies.append(cp_w)
                    cp_s = pltpu.make_async_copy(
                        scale_buf.at[slot, stream],
                        scale_out.at[pl.ds(offset, lanes)],
                        write_sem.at[stream, 1],
                    )
                    cp_s.start()
                    copies.append(cp_s)
                for copy in copies:
                    copy.wait()

            gather(jnp.int32(0))
            jax.lax.fori_loop(0, steps, step, None)

        pltpu.emit_pipeline(
            outer,
            grid=((count + padding) // block,),
            in_specs=(
                pl.BlockSpec((lanes * subchunks,), lambda b: (b * cores + core,)),
            ),
        )(ids_ref)

    out, scale_out = cast(
        tuple[jax.Array, jax.Array],
        pl.kernel(
            kernel,
            out_type=(
                jax.ShapeDtypeStruct(((count + padding) // 2, 128), jnp.int32),
                jax.ShapeDtypeStruct((count + padding,), jnp.float32),
            ),
            scratch_types=(
                pltpu.VMEM((2, streams, lanes, TQ4_RECORD_WORDS), jnp.int32),
                pltpu.VMEM((2, streams, half_lanes, 128), jnp.int32),
                pltpu.VMEM((2, streams, lanes), jnp.float32),
                pltpu.SemaphoreType.DMA((2, len(words_64), streams, 2)),
                pltpu.SemaphoreType.DMA((streams, 2)),
            ),
            compiler_params=pltpu.CompilerParams(
                use_tc_tiling_on_sc=False,
                needs_layout_passes=True,
                disable_bounds_checks=True,
            ),
            mesh=mesh,
            name="csa2_banked_tq4_gather",
        )(words_64, scales, indices),
    )
    return (
        out[: count // 2].reshape(records.shape[0], 256, 128),
        scale_out[:count].reshape(records.shape),
    )


def _gather_sc_tq4_banked_deep(words_64, scales, records):
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu
    from jax.experimental.pallas import tpu_sc as plsc

    info = pltpu.get_tpu_info().sparse_core
    assert info is not None
    lanes = info.num_lanes
    half_lanes = lanes // TQ4_RECORDS_PER_ROW
    cores = info.num_cores * info.num_subcores
    streams, slots = (4 if len(words_64) == 1 else 2), 3
    strip_rows = 512
    if records.shape[0] == 48:
        while (
            records.size % (cores * strip_rows)
            and strip_rows // 2 >= 2 * streams * lanes
        ):
            strip_rows //= 2
    subchunks = strip_rows // lanes
    block = cores * lanes * subchunks
    count = records.size
    padding = -count % block
    indices = jnp.pad(records.reshape(-1), (0, padding), constant_values=-1)
    zero_rows = cores * streams * lanes
    zero_words = jnp.zeros((zero_rows, TQ4_RECORD_WORDS), jnp.int32)
    zero_scales = jnp.zeros((zero_rows,), jnp.float32)
    mesh = plsc.VectorSubcoreMesh(
        num_cores=info.num_cores,
        num_subcores=info.num_subcores,
        core_axis_name="core",
        subcore_axis_name="subcore",
    )

    def kernel(
        word_refs,
        scale_refs,
        zero_word_ref,
        zero_scale_ref,
        ids_ref,
        word_out,
        scale_out,
        word_buf,
        pack_buf,
        scale_buf,
        read_sem,
        write_sem,
    ):
        core = jax.lax.axis_index((mesh.core_axis_name, mesh.subcore_axis_name))
        split = word_refs[0].shape[0]
        steps = subchunks // streams

        def outer(ids):
            base = (pl.program_id(0) * cores + core) * subchunks * lanes

            def gather(step, wait=False):
                slot = step % slots
                for stream in range(streams):
                    selected = ids[pl.ds((step * streams + stream) * lanes, lanes)]
                    targets = []
                    for bank in range(len(words_64)):
                        own = (selected >= 0) & (
                            selected >= split if bank else selected < split
                        )
                        local = selected - split if bank else selected
                        targets.append(
                            (
                                word_refs[bank],
                                scale_refs[bank],
                                jnp.where(own, local, -1),
                            )
                        )
                    zero_ids = (core * streams + stream) * lanes + jnp.arange(
                        lanes, dtype=jnp.int32
                    )
                    targets.append(
                        (
                            zero_word_ref,
                            zero_scale_ref,
                            jnp.where(selected < 0, zero_ids, -1),
                        )
                    )
                    for word_src, scale_src, rows in targets:
                        indexed = plsc.Indices(rows, ignored_value=-1)
                        for src, dst in (
                            (word_src, word_buf),
                            (scale_src, scale_buf),
                        ):
                            copy = pltpu.make_async_copy(
                                src.at[indexed],
                                dst.at[slot, stream],
                                read_sem.at[slot, stream],
                            )
                            if wait:
                                copy.wait()
                            else:
                                copy.start()

            def write(step, wait=False):
                slot = step % slots
                for stream in range(streams):
                    offset = base + (step * streams + stream) * lanes
                    if not wait:
                        _pack_stream_pairs(
                            word_buf.at[slot, stream],
                            pack_buf.at[slot, stream],
                            lanes,
                        )
                    cp_w = pltpu.make_async_copy(
                        pack_buf.at[slot, stream],
                        word_out.at[pl.ds(offset // 2, half_lanes)],
                        write_sem.at[slot, stream],
                    )
                    cp_s = pltpu.make_async_copy(
                        scale_buf.at[slot, stream],
                        scale_out.at[pl.ds(offset, lanes)],
                        write_sem.at[slot, stream],
                    )
                    if wait:
                        cp_w.wait()
                        cp_s.wait()
                    else:
                        cp_w.start()
                        cp_s.start()

            gather(jnp.int32(0))
            gather(jnp.int32(1))

            def step(index, _):
                gather(index, wait=True)

                @pl.when(index + 2 < steps)
                def prefetch():
                    gather(index + 2)

                write(index)
                write(index, wait=True)

            jax.lax.fori_loop(0, steps, step, None)

        pltpu.emit_pipeline(
            outer,
            grid=((count + padding) // block,),
            in_specs=(
                pl.BlockSpec((lanes * subchunks,), lambda b: (b * cores + core,)),
            ),
        )(ids_ref)

    out, scale_out = cast(
        tuple[jax.Array, jax.Array],
        pl.kernel(
            kernel,
            out_type=(
                jax.ShapeDtypeStruct(((count + padding) // 2, 128), jnp.int32),
                jax.ShapeDtypeStruct((count + padding,), jnp.float32),
            ),
            scratch_types=(
                pltpu.VMEM((slots, streams, lanes, TQ4_RECORD_WORDS), jnp.int32),
                pltpu.VMEM((slots, streams, half_lanes, 128), jnp.int32),
                pltpu.VMEM((slots, streams, lanes), jnp.float32),
                pltpu.SemaphoreType.DMA((slots, streams)),
                pltpu.SemaphoreType.DMA((slots, streams)),
            ),
            compiler_params=pltpu.CompilerParams(
                use_tc_tiling_on_sc=False,
                needs_layout_passes=True,
                disable_bounds_checks=True,
            ),
            mesh=mesh,
            name="csa2_banked_tq4_gather_deep",
        )(words_64, scales, zero_words, zero_scales, indices),
    )
    return (
        out[: count // 2].reshape(records.shape[0], 256, 128),
        scale_out[:count].reshape(records.shape),
    )
