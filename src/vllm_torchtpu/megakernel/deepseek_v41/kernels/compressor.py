# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Compressor phase of the KV-source layers, in the stock serving numerics.

Layers 2, 8 and 14 pool token pairs (ratio 2) and layer 20 keeps every token
(ratio 1). For ``rows`` step rows this phase computes, as the stock fused
compressor (``kernels/attention_preprocessing/compress_rope.py``) and the
stock index-key writer (``indexer.wk``, ``k_norm``, ``rope``,
``index_selection/fp8/cache.quantize_index_rows``) do:

* ``kv_score = x @ [wkv | wgate]``: BF16 operands, FP32 accumulation;
* ratio 2: per feature, the softmax over the pair (row ``p - 1``, row ``p``)
  of the scores weighting the values. Row ``p - 1`` is the previous step row
  when it belongs to the same request (verify rows), otherwise the request's
  FP32 ring row ``(p - 1) % 8``;
* ``latent = bf16(values * rsqrt(mean(values^2) + eps) * gamma)``, zero on
  rows that emit nothing (ratio 2 emits at odd ``p``; padding rows never);
* the CSA2 record of the latent RoPE'd at the group position
  ``p // ratio * ratio``: 512 E4M3 bytes (byte ``g`` of word lane ``l`` is
  feature ``128 g + l``) and one FP32 scale ``max(amax, 1e-4) / 448``;
* the index key ``RoPE(k_norm(wk(latent)))`` at the group position, E4M3 with
  a power-of-two scale, as the 33 words of an index-K page column: word ``w``
  holds features ``4w .. 4w + 3``, word 32 the FP32 scale. The stock computes
  ``k_norm(wk(latent))`` in XLA (TorchTPU): the product as one dot of at least
  512 rows and the norm's sum in XLA's lane order give its bits.

The record and key of a row belong to logical record ``p // ratio`` and are
visible to the rows at positions ``>= p`` of the same request. Caches are not
written here: the records, keys and ratio-2 ring rows (the FP32
``kv_score`` rows) go to output refs for the commit and for this step's
indexer and attention.

The stock key writer takes its scale exponent from XLA's
``ceil(log2(amax / 448))``, which on TPU returns ``e + 1`` for the exact
powers of two ``2**e`` with ``e`` in ``XLA_LOG2_ROUNDS_UP`` (non-powers are
exact). The kernel computes the exponent from the bits and applies the same
correction, so its keys match the stock pages bit for bit.
"""

from __future__ import annotations

import dataclasses
import math
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from . import layered, xla_forms
from .common import dot_f32, round_up

BF16, F32, FP8, I32 = jnp.bfloat16, jnp.float32, jnp.float8_e4m3fn, jnp.int32
LANES = 128
DIM = 512  # latent width
INDEX_DIM = 128  # index-key width
ROPE_DIM = 64
RING_ROWS = 8  # ratio-2 ring capacity per request
RECORD_ROWS = 2 * DIM // LANES  # pool rows of one FP32 [kv | score] ring row
KEY_FIELDS = 33  # index-K page fields: 32 words of E4M3 bytes and the scale
KEY_FIELD_ROWS = 40  # fields padded to whole sublane tiles
FP8_MAX = 448.0
MIN_AMAX = 1e-4
# Exponents e for which XLA's ceil(log2(2.0**e)) on TPU is e + 1 (libtpu
# 0.0.50, probed over -126..127); only those an index key can reach.
XLA_LOG2_ROUNDS_UP = (-31, -30, -27, -15, 13, 26, 52, 104)
VMEM_LIMIT = 60 << 20


ROW_TILE = 128


def _row_tiles(rows: int):
    """Row slices of at most 128 rows on 128-row boundaries. A product's row
    bits can depend on how Mosaic splits a larger M into MXU passes; 128-row
    pieces give every row the bits of a small call (an owner's rows under
    full DP, the stock kernel's token tiles)."""
    return [(t, min(ROW_TILE, rows - t)) for t in range(0, rows, ROW_TILE)]


@dataclasses.dataclass(frozen=True)
class CompressorSpec:
    """The compressor of one KV-source layer kind for ``rows`` step rows (a
    multiple of 8). The rows may be any whole requests' rows in step order,
    e.g. one attention-DP owner's: an output row depends only on its own
    request's rows (and ring rows), bit for bit."""

    rows: int
    ratio: int
    hidden: int = 5120
    eps: float = 1e-20
    # The chunk is the matmul's N: 128-wide RHS tiles accumulate differently
    # from the stock kernel's 256 (and 512) on TPU7x, so keep 256.
    chunk_columns: int = 256
    depth: int = 3
    # The ring pool's element type: FP32 rows, or their int32 bits (a pool of
    # 512-byte word rows, e.g. vLLM's), bitcast once staged in VMEM.
    ring_words: bool = False

    def __post_init__(self):
        if self.ratio not in (1, 2):
            raise ValueError("DSv4.1 compressors use ratio 1 or 2")
        if (
            self.rows % 8
            or self.width % self.chunk_columns
            or self.chunk_columns % LANES
        ):
            raise ValueError("rows must be a multiple of 8, chunks whole lane tiles")

    @property
    def width(self) -> int:
        return self.ratio * DIM

    @property
    def chunks(self) -> int:
        return self.width // self.chunk_columns

    @property
    def slots(self) -> int:
        return min(self.depth, self.chunks)

    @property
    def key_lanes(self) -> int:
        return round_up(self.rows, LANES)

    @property
    def lhs_rows(self) -> int:
        """Projection LHS rows: the stock kernel's 16-row alignment (an
        8-row MXU pass accumulates differently in the last FP32 bit)."""
        return round_up(self.rows, 16)

    def weight_shape(self, layers: int) -> tuple[int, ...]:
        return (layers, self.hidden, self.width)

    def scratch(self) -> dict[str, Any]:
        refs = {
            "ring": pltpu.VMEM((self.slots, self.hidden, self.chunk_columns), BF16),
            "ring_sem": pltpu.SemaphoreType.DMA((self.slots,)),
            "product": pltpu.VMEM((self.lhs_rows, self.width), F32),
            "norms": pltpu.VMEM((16, DIM), BF16),
            "wk": pltpu.VMEM((DIM, INDEX_DIM), BF16),
            "small_sem": pltpu.SemaphoreType.DMA((2,)),
            "keys": pltpu.VMEM((self.key_lanes, INDEX_DIM), F32),
        }
        if self.lhs_rows > self.rows:
            refs["lhs"] = pltpu.VMEM((self.lhs_rows, self.hidden), BF16)
        if self.ratio == 2:
            stage = I32 if self.ring_words else F32
            refs["stage"] = pltpu.VMEM((self.rows, RECORD_ROWS, LANES), stage)
            refs["stage_sem"] = pltpu.SemaphoreType.DMA((1,))
            refs["previous"] = pltpu.VMEM((self.rows, self.width), F32)
        return refs

    def vmem_bytes(self) -> int:
        return sum(
            math.prod(ref.shape) * jnp.dtype(ref.dtype).itemsize
            for name, ref in self.scratch().items()
            if not name.endswith("_sem")
        )

    def output_vmem_bytes(self) -> int:
        """The caller's output refs (records, scales, key fields, ring rows)."""
        words = self.rows * LANES * 4 + self.rows * LANES * 4
        keys = KEY_FIELD_ROWS * self.key_lanes * 4
        ring = self.rows * self.width * 4 if self.ratio == 2 else 0
        return words + keys + ring

    def bytes_per_layer(self) -> int:
        """HBM bytes per call: the projection, norms and ``wk`` weights."""
        return 2 * (self.hidden * self.width + 16 * DIM + DIM * INDEX_DIM)


def output_shapes(spec: CompressorSpec) -> dict[str, jax.ShapeDtypeStruct]:
    shapes = {
        "words": jax.ShapeDtypeStruct((spec.rows, LANES), I32),
        "scales": jax.ShapeDtypeStruct((spec.rows, 1), F32),
        "keys": jax.ShapeDtypeStruct((KEY_FIELD_ROWS, spec.key_lanes), I32),
    }
    if spec.ratio == 2:
        shapes["ring"] = jax.ShapeDtypeStruct((spec.rows, spec.width), F32)
    return shapes


# -- numerics helpers (shared with the indexer) --------------------------------


def lane_gather(operand, indices):
    """``operand[..., indices]`` along the lanes (a TPU lane shuffle)."""
    rank = operand.ndim
    coords = jnp.broadcast_to(indices, (*operand.shape[:-1], indices.shape[0]))[
        ..., None
    ]
    batching = tuple(range(rank - 1))
    numbers = lax.GatherDimensionNumbers(
        offset_dims=(),
        collapsed_slice_dims=(rank - 1,),
        start_index_map=(rank - 1,),
        operand_batching_dims=batching,
        start_indices_batching_dims=batching,
    )
    return lax.gather(
        operand,
        coords,
        dimension_numbers=numbers,
        slice_sizes=(1,) * rank,
        unique_indices=False,
        mode=lax.GatherScatterMode.PROMISE_IN_BOUNDS,
    )


def rope_coefficients(cos_sin):
    """``[rows, 64]`` packed ``[cos | sin]`` -> 128-lane cos and sign-folded
    sin for the tail lane block (NoPE lanes get cos 1, sin 0), as the stock
    ``rope_gather.coefficients``."""
    half = cos_sin.shape[-1] // 2
    lane = jnp.arange(LANES)
    channel = lane - (LANES - cos_sin.shape[-1])
    rotary = channel >= 0
    freq = jnp.maximum(channel, 0) >> 1
    sign = jnp.where((lane & 1) == 0, -1.0, 1.0)
    cos = jnp.where(rotary, lane_gather(cos_sin, freq), 1.0)
    sin = jnp.where(rotary, lane_gather(cos_sin, half + freq), 0.0) * sign
    return cos, sin


def rotate_tail(values, cos, sin):
    """Interleaved-pair RoPE of one FP32 128-lane block (``[rows, 128]``)."""
    partner = lane_gather(values, jnp.arange(LANES) ^ 1)
    return values * cos + partner * sin


def pow2_exponent(x, xla_quirk: bool):
    """``ceil(log2(x))`` for positive normal FP32 ``x``, from the bits; with
    ``xla_quirk`` the result XLA computes on TPU (see the module docstring)."""
    bits = lax.bitcast_convert_type(x, I32)
    exponent = ((bits >> 23) & 0xFF) - 127
    exact_power = (bits & 0x7FFFFF) == 0
    result = exponent + jnp.where(exact_power, 0, 1)
    if xla_quirk:
        bumped = jnp.zeros_like(exact_power)
        for e in XLA_LOG2_ROUNDS_UP:
            bumped = bumped | (exponent == e)
        result = result + jnp.where(exact_power & bumped, 1, 0)
    return result


def pow2_scale(exponent):
    return lax.bitcast_convert_type((exponent + 127) << 23, F32)


def encode_record(values):
    """FP32 ``[rows, 512]`` post-RoPE latents -> CSA2 words ``[rows, 128]`` and
    FP32 scales ``[rows, 1]`` (the stock ``_encode_csa2``)."""
    scale = jnp.maximum(jnp.max(jnp.abs(values), axis=-1, keepdims=True), MIN_AMAX)
    scale = scale / FP8_MAX
    quantized = (values / scale).astype(FP8)
    planes = [
        lax.bitcast_convert_type(
            quantized[:, g * LANES : (g + 1) * LANES], jnp.uint8
        ).astype(jnp.uint32)
        for g in range(DIM // LANES)
    ]
    words = planes[0] | (planes[1] << 8) | (planes[2] << 16) | (planes[3] << 24)
    return lax.bitcast_convert_type(words, I32), scale


def encode_index_keys(keys_t):
    """FP32 index keys ``[128 features, lanes]`` (one key per lane) -> the
    ``[40, lanes]`` int32 page fields (rows 33.. are zero)."""
    amax = jnp.maximum(jnp.max(jnp.abs(keys_t), axis=0, keepdims=True), MIN_AMAX)
    scale = pow2_scale(pow2_exponent(amax / FP8_MAX, xla_quirk=True))
    quantized = (keys_t / scale).astype(FP8)
    words = pltpu.bitcast(quantized, I32)
    pad = jnp.zeros((KEY_FIELD_ROWS - KEY_FIELDS, keys_t.shape[1]), I32)
    return jnp.concatenate((words, lax.bitcast_convert_type(scale, I32), pad), axis=0)


# Rows of the index-key product: Mosaic matches XLA's (the stock key writer's)
# BF16 product bits from 512 LHS rows; smaller products can differ.
KEY_DOT_ROWS = 512


def key_product(latent, wk):
    """``latent @ wk`` (BF16 x BF16 -> FP32, rounded to BF16) with the LHS
    padded to ``KEY_DOT_ROWS`` rows, as one Mosaic dot."""
    rows = latent.shape[0]
    if rows < KEY_DOT_ROWS:
        pad = jnp.zeros((KEY_DOT_ROWS - rows, latent.shape[1]), latent.dtype)
        latent = jnp.concatenate([latent, pad], 0)
    return dot_f32(latent, wk)[:rows].astype(BF16)


# -- weight stream ------------------------------------------------------------


class Bf16Stream:
    """``out[:, :width] = x @ W[layer]`` for a BF16 HBM weight ``[layers, k,
    width]`` streamed in column chunks through a ``slots``-deep ring (FP32
    accumulation over the whole contraction per output column)."""

    def __init__(self, weight, ring, sems, chunk_columns: int, chunks: int):
        self.weight, self.ring, self.sems = weight, ring, sems
        self.chunk_columns, self.chunks = chunk_columns, chunks
        self.slots = ring.shape[0]

    def _slot(self, base, chunk):
        position = base + chunk
        if isinstance(position, int):
            return position % self.slots
        return lax.rem(position, self.slots)

    def _copy(self, layer, chunk, slot):
        columns = pl.ds(chunk * self.chunk_columns, self.chunk_columns)
        return pltpu.make_async_copy(
            self.weight.at[layer, :, columns], self.ring.at[slot], self.sems.at[slot]
        )

    def start(self, layer, base=0):
        for chunk in range(min(self.slots, self.chunks)):
            self._copy(layer, chunk, self._slot(base, chunk)).start()

    def wait_started(self, layer, base=0):
        for chunk in range(min(self.slots, self.chunks)):
            self._copy(layer, chunk, self._slot(base, chunk)).wait()

    def __call__(self, x, layer, out, *, base=0, next_layer=None, next_base=None):
        if next_base is None:
            next_base = base + self.chunks
        for chunk in range(self.chunks):
            slot = self._slot(base, chunk)
            self._copy(layer, chunk, slot).wait()
            columns = pl.ds(chunk * self.chunk_columns, self.chunk_columns)
            for first, size in _row_tiles(x.shape[0]):
                out[first : first + size, columns] = dot_f32(
                    x[first : first + size], self.ring[slot]
                )
            ahead = chunk + self.slots
            if ahead < self.chunks:
                self._copy(layer, ahead, self._slot(base, ahead)).start()
            elif next_layer is not None:
                follow = ahead - self.chunks
                self._copy(next_layer, follow, self._slot(next_base, follow)).start()


# -- the phase ----------------------------------------------------------------


@dataclasses.dataclass
class CompressorRefs:
    """Operands of one compressor call (refs owned by the caller).

    ``x`` VMEM [rows, hidden] BF16 (or FP32 holding BF16 values); ``rope``
    VMEM FP32 [rows, 64] packed cos|sin at each row's group position;
    ``positions`` / ``requests`` VMEM int32 [rows, 1] (request -1 marks a
    padding row) and SMEM int32 [rows]; ``ring_base`` SMEM int32 [requests],
    the ring record of each request's ring row 0; HBM ``weight`` [layers,
    hidden, width], ``norms`` [layers, 16, 512] (row 0 the compressor norm,
    row 1 lanes 0..127 ``k_norm``), ``wk`` [layers, 512, 128], ``ring_pool``
    FP32 [records * 8, 128] (ratio 2). Outputs: ``words`` [rows, 128] int32,
    ``scales`` [rows, 1] FP32, ``keys`` [40, key_lanes] int32, ``ring``
    [rows, width] FP32 (ratio 2).
    """

    x: Any
    rope: Any
    positions: Any
    requests: Any
    positions_s: Any
    requests_s: Any
    weight: Any
    norms: Any
    wk: Any
    words: Any
    scales: Any
    keys: Any
    ring_base_s: Any = None
    ring_pool: Any = None
    ring: Any = None
    # Pool row of ring record 0 (a ``layered.Banked`` ``ring_pool`` of rows:
    # vLLM's banks, this source's page at its row offset in each block).
    ring_offset: Any = 0


class Compressor:
    """The compressor phase, callable inside a larger kernel."""

    def __init__(self, spec: CompressorSpec, refs: CompressorRefs, scratch: dict):
        self.spec, self.refs, self.scratch = spec, refs, scratch
        self.stream = Bf16Stream(
            refs.weight,
            scratch["ring"],
            scratch["ring_sem"],
            spec.chunk_columns,
            spec.chunks,
        )

    def _small_copies(self, layer):
        refs, scratch = self.refs, self.scratch
        return (
            pltpu.make_async_copy(
                refs.norms.at[layer], scratch["norms"], scratch["small_sem"].at[0]
            ),
            pltpu.make_async_copy(
                refs.wk.at[layer], scratch["wk"], scratch["small_sem"].at[1]
            ),
        )

    def start(self, layer, base=0):
        """Issue the first weight chunks and the small weights of ``layer``."""
        self.stream.start(layer, base)
        for copy in self._small_copies(layer):
            copy.start()

    def wait_started(self, layer, base=0):
        self.stream.wait_started(layer, base)
        for copy in self._small_copies(layer):
            copy.wait()

    def _has_previous(self, t):
        refs = self.refs
        prior = jnp.maximum(t - 1, 0)
        return (
            (t > 0)
            & (refs.requests_s[prior] == refs.requests_s[t])
            & (refs.positions_s[prior] == refs.positions_s[t] - 1)
        )

    def _ring_read(self, t):
        """(needed, record) of row ``t``'s ring predecessor."""
        refs, spec = self.refs, self.spec
        request = refs.requests_s[t]
        position = refs.positions_s[t]
        needed = (
            (request >= 0)
            & ((position + 1) % spec.ratio == 0)
            & jnp.logical_not(self._has_previous(t))
        )
        safe = jnp.maximum(request, 0)
        record = refs.ring_base_s[safe] + lax.rem(position - 1 + RING_ROWS, RING_ROWS)
        return needed, record

    def _ring_copy(self, t, record):
        scratch, refs = self.scratch, self.refs
        return layered.rows(
            refs.ring_pool,
            refs.ring_offset + record * RECORD_ROWS,
            RECORD_ROWS,
            scratch["stage"].at[t],
            scratch["stage_sem"].at[0],
        )

    def _gather_previous(self):
        """Ring predecessors into ``previous`` rows (other rows zero)."""
        spec, scratch = self.spec, self.scratch
        rows = spec.rows

        def issue(t, count):
            needed, record = self._ring_read(t)

            @pl.when(needed)
            def _():
                self._ring_copy(t, record).start()

            return count + needed.astype(I32)

        count = lax.fori_loop(0, rows, issue, I32(0))
        scratch["previous"][...] = jnp.zeros((rows, spec.width), F32)

        def wait(i, carry):
            self._ring_copy(0, 0).wait()
            return carry

        lax.fori_loop(0, count, wait, 0)

        def place(t, carry):
            needed, _ = self._ring_read(t)

            @pl.when(needed)
            def _():
                window = pl.ds(pl.multiple_of(t // 8 * 8, 8), 8)
                mine = lax.broadcasted_iota(I32, (8, LANES), 0) == t % 8
                for c in range(RECORD_ROWS):
                    lanes = pl.ds(c * LANES, LANES)
                    piece = scratch["stage"][t, pl.ds(c, 1), :]
                    if spec.ring_words:
                        piece = lax.bitcast_convert_type(piece, F32)
                    scratch["previous"][window, lanes] = jnp.where(
                        mine, piece, scratch["previous"][window, lanes]
                    )

            return carry

        lax.fori_loop(0, rows, place, 0)

    def __call__(self, layer, *, base=0, next_layer=None, next_base=None):
        """Run the phase for ``layer``; expects :meth:`start` for ``(layer,
        base)``. With ``next_layer`` the freed ring slots prefetch its first
        chunks (the small weights are issued by the caller's next start)."""
        spec, refs, scratch = self.spec, self.refs, self.scratch
        if spec.ratio == 2:
            self._gather_previous()
        if spec.lhs_rows > spec.rows:
            lhs = scratch["lhs"]
            lhs[: spec.rows] = refs.x[...].astype(BF16)
            lhs[spec.rows :] = jnp.zeros((spec.lhs_rows - spec.rows, spec.hidden), BF16)
            x = lhs[...]
        else:
            x = refs.x[...].astype(BF16)
        self.stream(
            x,
            layer,
            scratch["product"],
            base=base,
            next_layer=next_layer,
            next_base=next_base,
        )
        for copy in self._small_copies(layer):
            copy.wait()
        product = scratch["product"][: spec.rows]
        positions, requests = refs.positions[...], refs.requests[...]
        valid = (requests >= 0) & (lax.rem(positions + 1, spec.ratio) == 0)
        if spec.ratio == 2:
            row = lax.broadcasted_iota(I32, (spec.rows, 1), 0)
            has_previous = (
                (row > 0)
                & (pltpu.roll(requests, 1, 0) == requests)
                & (pltpu.roll(positions, 1, 0) == positions - 1)
            )
            previous = jnp.where(
                has_previous, pltpu.roll(product, 1, 0), scratch["previous"][...]
            )
            score_prev, score_cur = previous[:, DIM:], product[:, DIM:]
            peak = jnp.maximum(score_prev, score_cur)
            e_prev = jnp.exp(score_prev - peak)
            e_cur = jnp.exp(score_cur - peak)
            total = e_prev + e_cur
            values = previous[:, :DIM] * (e_prev / total) + product[:, :DIM] * (
                e_cur / total
            )
            refs.ring[...] = product
        else:
            values = product
        gamma = scratch["norms"][0:1, :].astype(F32)
        inv_rms = lax.rsqrt(
            jnp.mean(values * values, axis=-1, keepdims=True) + spec.eps
        )
        latent = (values * inv_rms * gamma).astype(BF16)
        latent = jnp.where(valid, latent, jnp.zeros_like(latent))

        # CSA2 record of the latent RoPE'd at the group position.
        cos, sin = rope_coefficients(refs.rope[...])
        tail = latent[:, -LANES:].astype(F32)
        rotated_tail = rotate_tail(tail, cos, sin).astype(BF16)
        rotated_tail = jnp.where(valid, rotated_tail, 0)
        rotated = jnp.concatenate((latent[:, :-LANES], rotated_tail), axis=-1).astype(
            F32
        )
        words, scales = encode_record(rotated)
        refs.words[...] = words
        refs.scales[...] = scales

        # Index key: RoPE(k_norm(wk(latent))) at the group position.
        k_pre = key_product(latent, scratch["wk"][...])
        k_norm = scratch["norms"][1:2, :INDEX_DIM]
        key = xla_forms.native_rms_norm(k_pre.astype(F32), k_norm, spec.eps)
        key = key.astype(F32)
        key = rotate_tail(key, cos, sin).astype(BF16).astype(F32)
        keys = scratch["keys"]
        keys[: spec.rows] = key
        if spec.key_lanes > spec.rows:
            keys[spec.rows :] = jnp.zeros((spec.key_lanes - spec.rows, INDEX_DIM), F32)
        refs.keys[...] = encode_index_keys(keys[...].T)


# -- kernel layout (host side) ------------------------------------------------


def pack_weight(spec: CompressorSpec, weight: np.ndarray) -> np.ndarray:
    """The stock ``fused_wkv_wgate.weight`` as the fused kernel takes it
    (BF16 ``[hidden, width]``) -> one layer of ``spec``'s HBM weight."""
    if weight.shape != (spec.hidden, spec.width):
        raise ValueError(f"weight {weight.shape} is not ({spec.hidden}, {spec.width})")
    return np.asarray(weight, dtype=jnp.dtype(BF16))


def pack_norms(gamma: np.ndarray, k_norm: np.ndarray) -> np.ndarray:
    """Compressor norm [512] and ``indexer.k_norm`` [128] -> [16, 512] BF16."""
    out = np.zeros((16, DIM), dtype=jnp.dtype(BF16))
    out[0] = gamma
    out[1, :INDEX_DIM] = k_norm
    return out


def pack_wk(wk: np.ndarray) -> np.ndarray:
    """``indexer.wk.weight`` (torch ``[128, 512]``) -> [512, 128] BF16."""
    if wk.shape != (INDEX_DIM, DIM):
        raise ValueError(f"wk {wk.shape} is not ({INDEX_DIM}, {DIM})")
    return np.ascontiguousarray(np.asarray(wk, dtype=jnp.dtype(BF16)).T)


def ring_records(states: np.ndarray) -> np.ndarray:
    """FP32 ring rows ``[records, 1024]`` -> the stock pool view
    ``[records * 8, 128]`` (record ``r`` is pool rows ``8r .. 8r + 7``)."""
    return np.ascontiguousarray(states, np.float32).reshape(-1, LANES)


# -- standalone wrapper -------------------------------------------------------


def compressor_call(
    spec: CompressorSpec, layers: int, requests: int, *, interpret=None
):
    """``f(iterations, positions_s, requests_s, ring_base_s, x, rope, positions,
    requests, weight, norms, wk[, ring_pool])`` -> dict of :func:`output_shapes`.
    Iteration ``i`` runs layer ``i % layers`` and prefetches the next one."""
    names = list(spec.scratch())
    out_shapes = output_shapes(spec)
    out_names = list(out_shapes)
    ratio2 = spec.ratio == 2

    def kernel(
        count_ref, pos_s, req_s, base_s, x, rope, pos, req, weight, norms, wk, *rest
    ):
        if ratio2:
            pool, rest = rest[0], rest[1:]
        else:
            pool = None
        outs = dict(zip(out_names, rest[: len(out_names)]))
        scratch = dict(zip(names, rest[len(out_names) :]))
        refs = CompressorRefs(
            x=x,
            rope=rope,
            positions=pos,
            requests=req,
            positions_s=pos_s,
            requests_s=req_s,
            weight=weight,
            norms=norms,
            wk=wk,
            words=outs["words"],
            scales=outs["scales"],
            keys=outs["keys"],
            ring_base_s=base_s,
            ring_pool=pool,
            ring=outs.get("ring"),
        )
        phase = Compressor(spec, refs, scratch)
        count = count_ref[0]

        def position(i):
            return lax.rem(i * spec.chunks, spec.slots)

        phase.start(0, 0)

        @pl.loop(0, count)
        def _(i):
            layer = lax.rem(i, layers)
            phase(
                layer,
                base=position(i),
                next_layer=lax.rem(i + 1, layers),
                next_base=position(i + 1),
            )

            @pl.when(i + 1 < count)
            def _():
                for copy in phase._small_copies(lax.rem(i + 1, layers)):
                    copy.start()

        phase.stream.wait_started(lax.rem(count, layers), position(count))

    smem = pl.BlockSpec(memory_space=pltpu.SMEM)
    vmem = pl.BlockSpec(memory_space=pltpu.VMEM)
    hbm = pl.BlockSpec(memory_space=pltpu.HBM)
    in_specs = [smem] * 4 + [vmem] * 4 + [hbm] * 3 + ([hbm] if ratio2 else [])
    call = pl.pallas_call(
        kernel,
        out_shape=tuple(out_shapes.values()),
        in_specs=in_specs,
        out_specs=tuple(vmem for _ in out_names),
        scratch_shapes=[spec.scratch()[name] for name in names],
        compiler_params=pltpu.CompilerParams(
            vmem_limit_bytes=VMEM_LIMIT, has_side_effects=True
        ),
        interpret=interpret if interpret is not None else False,
        name=f"dsv41_compressor_r{spec.ratio}",
    )

    def run(*args):
        return dict(zip(out_names, call(*args)))

    return jax.jit(run)
