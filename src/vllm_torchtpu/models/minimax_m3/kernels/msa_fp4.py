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
"""4-bit MSA caches (``--kv-cache-dtype int4_per_token_head``).

Storage. A cache page holds 8 tokens per 32-bit word: the packed MLA layout
of `packed_page` with uint8 storage ``[pages, S / 8, 4, W]``, each byte two
4-bit slots. Slot ``r * 8 + j`` of a page sits in bits ``4j..4j+3`` of word
row ``r``; a width-changing bitcast of the words to int4 on v7x yields the
page's ``S`` rows in slot order. A value is a signed int4 ``q`` in
``[-7, 7]``, read as ``q * scale``.

Scales. One f32 scale per token per head vector, in a per-layer scale page
``[pages, R, 128]`` f32 (`scale_rows`: R = 8, or 16 past three KV heads per
rank) whose lanes are the page's slots: row ``2h`` holds
the K scales of KV head ``h``, row ``2h + 1`` its V scales, row
`index_scale_row` the index-key scales. With one scale per vector the
kernels fold it out of the dot products: a K scale multiplies a score
column, a V scale the probability before ``p @ v``, an index scale the
index score before the block max.

Rotation. Head vectors are rotated by the 128-point Sylvester Hadamard
matrix ``H`` (entries +-1, ``H @ H.T = 128 I``) before quantizing, which
spreads per-channel outliers so one scale per vector suffices. Queries get
``H / 128`` and the attention output ``H.T``, so scores and outputs are
unchanged up to rounding: ``(q H / 128) . (k H) = q . k``. ``H`` and the
1/128 are exact in bf16 and f32; this changes storage precision only, not
the model.
"""

import functools
import logging
import os

import numpy as np

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.models.minimax_m3.kernels import sp_quant_rows

TOKENS_PER_WORD = 8
INT4_MAX = 7
SCALE_ROWS = 8
SCALE_LANES = 128


def hadamard(n: int = 128) -> np.ndarray:
    """Sylvester Hadamard matrix of order `n` (entries +-1, ``H H^T = n I``)."""
    h = np.ones((1, 1), np.float32)
    while h.shape[0] < n:
        h = np.block([[h, h], [h, -h]])
    assert h.shape[0] == n, n
    return h


def _hadamard_dot(x: jax.Array, h: np.ndarray) -> jax.Array:
    """``x @ h`` in f32 for a +-1 matrix ``h``. A bf16 `x` takes one bf16 MXU
    pass with f32 accumulation, which is exact here (every product is a
    signed bf16 value); only wider inputs need the 6-pass HIGHEST f32 dot."""
    if x.dtype == jnp.bfloat16:
        return jnp.dot(
            x, jnp.asarray(h, jnp.bfloat16), preferred_element_type=jnp.float32
        )
    return jnp.dot(
        x.astype(jnp.float32),
        jnp.asarray(h, jnp.float32),
        precision=jax.lax.Precision.HIGHEST,
    )


# TPU_MINIMAX_M3_MSA_PREFILL_K23 lever "rot" (`msa_attention_lse.k23_levers`;
# read here at trace time, no import cycle): prefill-sized query rotations run
# as a Pallas kernel (bench mb5: 40 -> 26 us a [8192, 8, 128] rotation, bitwise);
# "rotu" also the head-parallel output's unrotation (reference: its strided
# stores make it slower, 38 -> 56 us). XLA's dot
# writes ``x @ H`` of a ``[T, H, D]`` (or ``[H, T, D]``) operand transposed and
# copies it back (bf16[8192, 8, 128]: a ~13 us fusion + ~40 us copy, twice a
# layer at c48); the kernel writes the consumer's layout directly. The same
# bf16 products accumulated in f32 over one 128-deep MXU pass, then the exact
# power-of-two scale.
_ROT_MIN_ROWS = 4096  # token rows below this keep the XLA dot (decode)
_ROT_BLOCK = 1024
ROT_INTERPRET = False  # CPU tests set True


def _k23_rot(lever: str = "rot") -> bool:
    spec = os.environ.get("TPU_MINIMAX_M3_MSA_PREFILL_K23", "0").strip()
    if spec in ("", "0"):
        return False
    return lever in ("srt64+rot" if spec == "1" else spec).split("+")


def _hadamard_kernel(x_ref, h_ref, o_ref):
    """``o = (x @ H) / 128`` of rows ``x [rows, 128]``."""
    n = h_ref.shape[0]
    y = jnp.dot(x_ref[...], h_ref[...], preferred_element_type=jnp.float32)
    o_ref[...] = (y * (1.0 / n)).astype(o_ref.dtype)


def _hadamard_t_kernel(x_ref, h_ref, o_ref):
    """Head-major ``x [Hl, rows, 128]`` -> token-major ``o [rows, Hl, 128]``,
    each row ``(x @ H) / 128``."""
    n = h_ref.shape[0]
    h = h_ref[...]
    for i in range(x_ref.shape[0]):
        y = jnp.dot(x_ref[i], h, preferred_element_type=jnp.float32)
        o_ref[:, i, :] = (y * (1.0 / n)).astype(o_ref.dtype)


def _hadamard_t2d_kernel(x_ref, h_ref, o_ref):
    """Head-major ``x [Hl, rows, 128]`` -> token-major rows ``o [rows, Hl *
    128]``, head ``i`` in lanes ``[128 i, 128 (i + 1))``: aligned stores, no
    strided writes (TPU_MINIMAX_M3_K29_GLUE "unrot2d")."""
    n = h_ref.shape[0]
    h = h_ref[...]
    for i in range(x_ref.shape[0]):
        y = jnp.dot(x_ref[i], h, preferred_element_type=jnp.float32)
        o_ref[:, i * n : (i + 1) * n] = (y * (1.0 / n)).astype(o_ref.dtype)


def _hadamard_fold_kernel(x_ref, h_ref, o_ref, y_ref):
    """Head-major ``x [Hl, rows, 128]`` -> token-major rows ``o [rows * Hl,
    128]`` (token ``t``'s head ``i`` at row ``Hl * t + i``), each row ``(x @
    H) / 128``. The rows interleave through an f32 scratch (32-bit strided
    stores); the bf16 rounding happens first, so the bits are
    `_hadamard_kernel`'s."""
    n = h_ref.shape[0]
    heads, rows, _ = x_ref.shape
    h = h_ref[...]
    for i in range(heads):
        y = jnp.dot(x_ref[i], h, preferred_element_type=jnp.float32)
        y = (y * (1.0 / n)).astype(o_ref.dtype).astype(jnp.float32)
        y_ref[pl.ds(i, rows, stride=heads), :] = y
    o_ref[...] = y_ref[...].astype(o_ref.dtype)


def store_rotated_head_pairs(
    x_ref, h: jax.Array, o_ref, interpret: bool = False
) -> None:
    """In-kernel `_hadamard_fold_kernel` of head-major rows ``x_ref [Hl, rows,
    128]`` (``Hl`` even) into token-major rows ``o_ref [rows * Hl, 128]``, the
    same bits. A 32-bit row of a bf16 ref holds its row pair (the even row in
    the low half), so a token's heads ``2p`` / ``2p + 1`` go out as one
    32-bit row, at a stride of ``Hl / 2`` rows: no f32 interleave scratch."""
    heads, rows, n = x_ref.shape
    pairs = heads // 2
    words = o_ref.bitcast(jnp.uint32)
    for p in range(pairs):
        ys = [
            jnp.dot(x_ref[i], h, preferred_element_type=jnp.float32) * (1.0 / n)
            for i in (2 * p, 2 * p + 1)
        ]
        if interpret:  # pack_elementwise has no CPU lowering: the same bits
            lo, hi = (
                pltpu.bitcast(y.astype(jnp.bfloat16).astype(jnp.float32), jnp.uint32)
                for y in ys
            )
            pair = (hi & jnp.uint32(0xFFFF0000)) | (lo >> jnp.uint32(16))
        else:  # rounded as `astype` rounds, the first in the low half
            pair = pltpu.pack_elementwise(ys, packed_dtype=jnp.bfloat16)
        if pairs == 1:
            words[...] = pair
        else:
            words[pl.ds(p, rows, stride=pairs)] = pair


def rotate_head_major_queries(x: jax.Array, lane_block: int = 0) -> jax.Array | None:
    """`rotate_queries` of the head-major queries in lanes ``[128 lane_block,
    128 (lane_block + 1))`` of ``x [Hl, T, k * 128]``, token-major out ``[T,
    Hl, 128]`` (as ``[T * Hl, 128]`` rows, the bitcast `_pallas_hadamard`
    returns): one Pallas pass that reads the lanes in place, where the
    transpose, slice and rotation of the token-major view cost a relayout
    copy of the whole array. None where `rotate_queries` would not take the
    Pallas kernel (whose bits this matches)."""
    heads, rows, width = x.shape
    n = 128
    if not (
        _k23_rot()
        and width % n == 0
        and 0 <= lane_block < width // n
        and _rot_rows_ok(jax.ShapeDtypeStruct((heads, rows, n), x.dtype), rows)
    ):
        return None
    k29_route("kvhm-iqrot", True, x.shape)
    h = jnp.asarray(hadamard(n), jnp.bfloat16)
    out = pl.pallas_call(
        _hadamard_fold_kernel,
        grid=(rows // _ROT_BLOCK,),
        in_specs=[
            pl.BlockSpec((heads, _ROT_BLOCK, n), lambda i: (0, i, lane_block)),
            pl.BlockSpec((n, n), lambda i: (0, 0)),
        ],
        out_specs=pl.BlockSpec((_ROT_BLOCK * heads, n), lambda i: (i, 0)),
        out_shape=jax.ShapeDtypeStruct((rows * heads, n), x.dtype),
        scratch_shapes=[pltpu.VMEM((_ROT_BLOCK * heads, n), jnp.float32)],
        name="minimax_m3_hadamard_rows_fold",
        interpret=ROT_INTERPRET,
    )(x, h)
    return out.reshape(rows, heads, n)


def packed_head_major_queries(
    kv_packed: jax.Array, replicas: int, num_tokens: int
) -> jax.Array:
    """The head-major index queries ``[G, T, 128]`` of the group KV
    all-gather in its 4-bit form (`msa_write.pack_kv4_rows`: rank ``h *
    replicas + j``'s rows ``[0, T / replicas)`` are part ``j`` of head
    ``h``'s)."""
    dcp, rows, width = kv_packed.shape
    part = num_tokens // replicas
    parts = kv_packed.reshape(dcp // replicas, replicas, rows, width)[:, :, :part]
    return parts.reshape(dcp // replicas, num_tokens, width)


def rotate_packed_head_major_queries(
    kv_packed: jax.Array, replicas: int, num_tokens: int
) -> jax.Array | None:
    """`rotate_head_major_queries` of `packed_head_major_queries`, reading
    each replica part's index-query rows in place; None where that would."""
    dcp, rows, width = kv_packed.shape
    heads, part, n = dcp // replicas, num_tokens // replicas, 128
    if not (
        _k23_rot()
        and width == n
        and part % _ROT_BLOCK == 0
        and _rot_rows_ok(
            jax.ShapeDtypeStruct((heads, num_tokens, n), kv_packed.dtype), num_tokens
        )
    ):
        return None
    k29_route("kvhm-iqrot-kv4", True, kv_packed.shape)
    blocks = part // _ROT_BLOCK
    h = jnp.asarray(hadamard(n), jnp.bfloat16)
    out = pl.pallas_call(
        _hadamard_fold_kernel,
        grid=(num_tokens // _ROT_BLOCK,),
        in_specs=[
            pl.BlockSpec(
                (heads, None, _ROT_BLOCK, n), lambda i: (0, i // blocks, i % blocks, 0)
            ),
            pl.BlockSpec((n, n), lambda i: (0, 0)),
        ],
        out_specs=pl.BlockSpec((_ROT_BLOCK * heads, n), lambda i: (i, 0)),
        out_shape=jax.ShapeDtypeStruct((num_tokens * heads, n), kv_packed.dtype),
        scratch_shapes=[pltpu.VMEM((_ROT_BLOCK * heads, n), jnp.float32)],
        name="minimax_m3_hadamard_rows_fold",
        interpret=ROT_INTERPRET,
    )(kv_packed.reshape(heads, replicas, rows, n), h)
    return out.reshape(num_tokens, heads, n)


def k29_glue(lever: str) -> bool:
    """TPU_MINIMAX_M3_K29_GLUE: "+"-separated prefill glue levers ("1" =
    every lever), read at trace time."""
    spec = os.environ.get("TPU_MINIMAX_M3_K29_GLUE", "").strip()
    if spec in ("", "0"):
        return False
    return spec == "1" or lever in spec.split("+")


_K29_ROUTES: set = set()


def k29_route(lever: str, taken: bool, shape, reason: str = "") -> None:
    """Once per process, lever and shape: "TPU_MINIMAX_M3_K29:<lever> taken
    <shape>" / "... skip <shape> <reason>". Call only while JAX traces (never
    from Dynamo-traced torch code)."""
    key = (lever, taken, tuple(shape), reason)
    if key in _K29_ROUTES:
        return
    _K29_ROUTES.add(key)
    shape = "x".join(str(int(d)) for d in shape)
    msg = f"TPU_MINIMAX_M3_K29:{lever} " + (f"taken {shape}" if taken else f"skip {shape} {reason}")
    logging.getLogger(__name__).warning("%s", msg)
    print(msg, flush=True)  # workers may log nowhere


def unrotate_head_major_rows(x: jax.Array) -> jax.Array | None:
    """`unrotate_head_major` of a head-major ``x [Hl, T, D]`` as token-major
    rows ``[T, Hl * D]`` (one Pallas pass, the same bits as the XLA dot),
    or None where the kernel does not apply. A ``[T, Hl, D]`` array and its
    ``[T, Hl * D]`` rows tile differently on TPU (each a relayout of the
    other); the rows are what o_proj's input wants."""
    if not k29_glue("unrot2d"):
        return None
    if not _rot_rows_ok(x, x.shape[1]):
        k29_route(
            "unrot2d", False, x.shape,
            f"needs bf16 [H, T, 128], T >= {_ROT_MIN_ROWS}, T % {_ROT_BLOCK} == 0",
        )  # fmt: skip
        return None
    k29_route("unrot2d", True, x.shape)
    heads, rows, n = x.shape
    h = jnp.asarray(hadamard(n), jnp.bfloat16)
    return pl.pallas_call(
        _hadamard_t2d_kernel,
        grid=(rows // _ROT_BLOCK,),
        in_specs=[
            pl.BlockSpec((heads, _ROT_BLOCK, n), lambda i: (0, i, 0)),
            pl.BlockSpec((n, n), lambda i: (0, 0)),
        ],
        out_specs=pl.BlockSpec((_ROT_BLOCK, heads * n), lambda i: (i, 0)),
        out_shape=jax.ShapeDtypeStruct((rows, heads * n), x.dtype),
        name="minimax_m3_hadamard_rows_t2d",
        interpret=ROT_INTERPRET,
    )(x, h)


def _scatter_rows(o_ref, parts, src_ref, count, base):
    """Rows ``src[p]`` (``p < count``) of ``o_ref``'s rows ``[base, base +
    rows)`` take row ``p`` of the decode rows, ``parts`` ``[(d_ref, cols)]``
    (``d_ref``'s rows fill columns ``cols``), one 16-row group at a time
    (the row moves through its int32 bits: exact)."""
    rows = o_ref.shape[0]
    g = 16

    def body(p, carry):
        row = src_ref[p] - base

        @pl.when((row >= 0) & (row < rows))
        def _():
            at = pl.ds(pl.multiple_of(row // g * g, g), g)
            for d_ref, cols in parts:
                width = d_ref.shape[-1]
                src = d_ref[pl.ds(pl.multiple_of(p // g * g, g), g), :]
                src = src.astype(jnp.float32)
                pick = jax.lax.broadcasted_iota(jnp.int32, (g, width), 0)
                bits = jax.lax.bitcast_convert_type(src, jnp.int32)
                bits = jnp.sum(jnp.where(pick == p % g, bits, 0), axis=0, keepdims=True)
                val = jax.lax.bitcast_convert_type(
                    jnp.broadcast_to(bits, (g, width)), jnp.float32
                )
                o_ref[at, cols] = jnp.where(
                    pick == row % g, val.astype(o_ref.dtype), o_ref[at, cols]
                )

        return carry

    jax.lax.fori_loop(0, count, body, 0)


def _lanes_max(top):
    """Each row's max of ``top [rows, 128]``, f32 ``[1, rows]`` (rows on
    lanes, `sp_quant_rows.amax_shape`'s layout)."""
    return jnp.max(jnp.transpose(top.astype(jnp.float32)), axis=0, keepdims=True)


def _row_amax(o, heads: int, n: int):
    """`_lanes_max` of max |o| over the ``heads`` column blocks of ``o [rows,
    heads * n]``."""
    top = None
    for i in range(heads):
        m = jnp.abs(o[:, i * n : (i + 1) * n])
        top = m if top is None else jnp.maximum(top, m)
    return _lanes_max(top)


def _hadamard_split_rows_kernel(
    n_ref, src_ref, x_ref, h_ref, *refs, merge, to_hbm, amax
):
    """`_hadamard_t2d_kernel` of row split outputs ``x [R, Hl, rows / R,
    128]`` (replica ``r`` holds runs ``r, r + R, ...`` of ``run`` rows) ->
    token-major rows ``o [rows, Hl * 128]``. A run of 8 rows is one f32
    vreg, so the runs interleave as whole vregs before the bf16 store.

    ``merge``: the decode rows ``d [D, Hl * 128]`` (or head-major ``[Hl, D,
    128]``) replace rows: when
    ``n[0] > 0`` (they are the step's first rows), grid step 0's first ``D``
    rows where ``row < n[0]``; else rows ``src[p]`` for ``p < n[1]`` (a
    scatter, `merge_decode_rows_flat`'s other branch). ``to_hbm``: ``o`` is
    the whole output in HBM, each block written from a VMEM slot by its own
    DMA. ``amax``: also each row's max |o|, row ``step`` of ``a [steps,
    rows]`` f32 (resident)."""
    refs = list(refs)
    d_ref = refs.pop(0) if merge else None
    a_ref = refs.pop(1) if amax else None
    if to_hbm:
        o_hbm, buf, sem = refs
        step, steps = pl.program_id(0), pl.num_programs(0)
        slot = step % 2
        rows = buf.shape[1]

        def copy(k, b):
            return pltpu.make_async_copy(
                buf.at[b],
                o_hbm.at[pl.ds(pl.multiple_of(k * rows, rows), rows)],
                sem.at[b],
            )

        @pl.when(step >= 2)
        def _():
            copy(step - 2, slot).wait()

        o_ref = buf.at[slot]
    else:
        (o_ref,) = refs
        rows = o_ref.shape[0]
    n = h_ref.shape[0]
    replicas, heads, span, _ = x_ref.shape
    run = 8
    h = h_ref[...]
    top = None
    for i in range(heads):
        runs = [
            jnp.dot(x_ref[r, i], h, preferred_element_type=jnp.float32).reshape(
                span // run, run, n
            )
            for r in range(replicas)
        ]
        y = jnp.stack(runs, axis=1).reshape(rows, n)
        v = (y * (1.0 / n)).astype(o_ref.dtype)
        o_ref[:, i * n : (i + 1) * n] = v
        if amax:
            # |x| and max are exact in the rows' own dtype (and cheaper there).
            m = jnp.abs(v)
            top = m if top is None else jnp.maximum(top, m)
    step0 = pl.program_id(0)
    if amax:
        a_ref[pl.ds(step0, 1), :] = _lanes_max(top)
    if merge:
        head_major = len(d_ref.shape) == 3

        @pl.when((step0 == 0) & (n_ref[0] > 0))
        def _():
            d = d_ref.shape[-2]
            live = jax.lax.broadcasted_iota(jnp.int32, (d, 1), 0) < n_ref[0]
            if head_major:
                for i in range(heads):
                    cols = slice(i * n, (i + 1) * n)
                    o_ref[:d, cols] = jnp.where(live, d_ref[i], o_ref[:d, cols])
            else:
                o_ref[:d, :] = jnp.where(live, d_ref[...], o_ref[:d, :])
            if amax:
                a_ref[pl.ds(0, 1), :] = _row_amax(o_ref[...], heads, n)

        @pl.when(n_ref[1] > 0)
        def _():
            if head_major:
                parts = [(d_ref.at[i], pl.ds(i * n, n)) for i in range(heads)]
            else:
                parts = [(d_ref, slice(None))]
            _scatter_rows(o_ref, parts, src_ref, n_ref[1], step0 * rows)
            if amax:
                a_ref[pl.ds(step0, 1), :] = _row_amax(o_ref[...], heads, n)

    if to_hbm:
        copy(step, slot).start()

        @pl.when(step == steps - 1)
        def _():
            copy(step, slot).wait()

            @pl.when(steps > 1)
            def _():
                copy(step - 1, 1 - slot).wait()


# The landed outputs stay in VMEM for `unrotate_split_rows` (measured at 16
# MiB: 8K tokens x 8 heads); larger steps keep the relayout path.
_SPLIT_ROWS_MAX_BYTES = 16 << 20


def decode_merge_counts(count: jax.Array, src: jax.Array) -> jax.Array:
    """`unrotate_split_rows`' decode-row merge of ``count`` rows ``src``:
    int32 ``[prefix rows, scattered rows]`` (a prefix when they are the
    step's first rows)."""
    p = jnp.arange(src.shape[0], dtype=jnp.int32)
    prefix = jnp.all((p >= count) | (src == p))
    counts = jnp.where(prefix, jnp.stack([count, 0]), jnp.stack([0, count]))
    return counts.astype(jnp.int32)


def split_rows_skip(shape) -> None:
    """Logs that `unrotate_split_rows` does not take landed outputs of
    ``shape`` (`split_rows_ok`)."""
    k29_route(
        "unrot2d_split", False, shape,
        f"needs bf16 [R, H, T / (8 R), 8, 128], T % {_ROT_BLOCK} == 0, "
        f"<= {_SPLIT_ROWS_MAX_BYTES >> 20} MiB",
    )  # fmt: skip


def split_rows_ok(shape, dtype, decode_rows: int | None = None) -> bool:
    """Whether `unrotate_split_rows` takes landed outputs of ``shape`` ``[R,
    Hl, T / (R * 8), 8, D]`` (with ``decode_rows`` decode rows to merge)."""
    if not k29_glue("unrot2d") or len(shape) != 5:
        return False
    replicas, heads, tiles, run, n = shape
    rows = replicas * tiles * run
    return (
        dtype == jnp.bfloat16
        and n == 128
        and run == 8
        and rows % _ROT_BLOCK == 0
        and _ROT_BLOCK % (replicas * run) == 0
        and (decode_rows is None or decode_rows in range(16, _ROT_BLOCK + 1, 16))
        and rows * heads * n * jnp.dtype(dtype).itemsize <= _SPLIT_ROWS_MAX_BYTES
    )


def unrotate_split_rows(
    x: jax.Array,
    decode: tuple[jax.Array, jax.Array, jax.Array] | None = None,
    to_hbm: bool = False,
    amax: bool = False,
    counts: jax.Array | None = None,
) -> jax.Array | tuple[jax.Array, jax.Array] | None:
    """`unrotate_head_major_rows` of a row split's outputs as their
    all-to-all lands them, ``x [R, Hl, T / (R * 8), 8, D]`` (token ``(t * R +
    r) * 8 + i`` at ``[r, :, t, i]``), read in that layout: token-major rows
    ``[T, Hl * D]``, the same bits, or None where the kernel does not apply.
    ``decode`` ``(d [D, Hl * D], n, src [D])``: rows ``src[p]``, ``p < n``,
    are ``d[p]`` instead (`merge_decode_rows_flat`); ``d`` may come
    head-major, ``[Hl, D, 128]``. ``to_hbm``: the rows are written to HBM
    (their consumer's memory). ``amax``: returns ``(rows, max |rows| f32)``
    (`sp_quant_rows.row_amax`, lane-dense: `sp_quant_rows.amax_shape`).
    ``counts``: `decode_merge_counts` of ``decode``, computed by the
    caller."""
    replicas, heads, tiles, run, n = x.shape
    rows = replicas * tiles * run
    decode_rows = None
    if decode is not None:
        decode_rows = decode[0].shape[1 if decode[0].ndim == 3 else 0]
    if not split_rows_ok(x.shape, x.dtype, decode_rows):
        split_rows_skip(x.shape)
        return None
    k29_route("unrot2d_split", True, x.shape)
    # Whole runs: a bitcast of the all-to-all's output, read where the
    # all-to-all left it (XLA otherwise moves it to HBM first, ~6 us at 8K).
    view = x.reshape(replicas, heads, tiles * run, n)
    view = pltpu.with_memory_space_constraint(view, pltpu.VMEM)
    span = _ROT_BLOCK // replicas  # rows of each replica per grid step
    width = heads * n
    h = jnp.asarray(hadamard(n), jnp.bfloat16)
    in_specs = [
        pl.BlockSpec((replicas, heads, span, n), lambda i, *_: (0, 0, i, 0)),
        pl.BlockSpec((n, n), lambda i, *_: (0, 0)),
    ]
    operands = [view, h]
    if decode is None:
        counts = jnp.zeros((2,), jnp.int32)
        src = jnp.zeros((1,), jnp.int32)
    else:
        d, count, src = decode
        if d.ndim == 3:  # head-major [Hl, D, 128]
            d = d.astype(x.dtype)
            in_specs.append(pl.BlockSpec(d.shape, lambda i, *_: (0, 0, 0)))
        else:
            d = d.reshape(d.shape[0], width).astype(x.dtype)
            in_specs.append(pl.BlockSpec(d.shape, lambda i, *_: (0, 0)))
        operands.append(d)
        if counts is None:
            counts = decode_merge_counts(count, src)
        src = src.astype(jnp.int32)
    scratch = []
    out_specs = [pl.BlockSpec((_ROT_BLOCK, width), lambda i, *_: (i, 0))]
    out_shape = [jax.ShapeDtypeStruct((rows, width), x.dtype)]
    if to_hbm:
        out_specs = [pl.BlockSpec(memory_space=pltpu.HBM)]
        scratch = [
            pltpu.VMEM((2, _ROT_BLOCK, width), x.dtype),
            pltpu.SemaphoreType.DMA((2,)),
        ]
    if amax:
        shape = sp_quant_rows.amax_shape(rows)
        assert shape == (rows // _ROT_BLOCK, _ROT_BLOCK), shape
        # Resident: grid step i writes its row.
        out_specs.append(pl.BlockSpec(shape, lambda i, *_: (0, 0)))
        out_shape.append(jax.ShapeDtypeStruct(shape, jnp.float32))
    out = pl.pallas_call(
        functools.partial(
            _hadamard_split_rows_kernel,
            merge=decode is not None,
            to_hbm=to_hbm,
            amax=amax,
        ),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=2,
            grid=(rows // _ROT_BLOCK,),
            in_specs=in_specs,
            out_specs=out_specs,
            scratch_shapes=scratch,
        ),
        out_shape=out_shape,
        name="minimax_m3_hadamard_rows_split",
        interpret=ROT_INTERPRET,
    )(counts, src, *operands)
    return tuple(out) if amax else out[0]


def _rot_rows_ok(x: jax.Array, rows: int) -> bool:
    return (
        x.dtype == jnp.bfloat16
        and x.ndim == 3
        and x.shape[-1] == 128
        and rows >= _ROT_MIN_ROWS
        and rows % _ROT_BLOCK == 0
    )


def _pallas_hadamard(x: jax.Array, head_major: bool) -> jax.Array:
    """``x @ H / 128`` of token-major ``x [T, Hl, D]`` (same layout out: as
    ``[T * Hl, D]`` rows, a bitcast of XLA's (8, 128)-tiled layout) or of
    head-major ``x [Hl, T, D]`` (out token-major ``[T, Hl, D]``)."""
    h = jnp.asarray(hadamard(x.shape[-1]), jnp.bfloat16)
    n = x.shape[-1]
    if head_major:
        heads, rows, _ = x.shape
        return pl.pallas_call(
            _hadamard_t_kernel,
            grid=(rows // _ROT_BLOCK,),
            in_specs=[
                pl.BlockSpec((heads, _ROT_BLOCK, n), lambda i: (0, i, 0)),
                pl.BlockSpec((n, n), lambda i: (0, 0)),
            ],
            out_specs=pl.BlockSpec((_ROT_BLOCK, heads, n), lambda i: (i, 0, 0)),
            out_shape=jax.ShapeDtypeStruct((rows, heads, n), x.dtype),
            name="minimax_m3_hadamard_rows_t",
            interpret=ROT_INTERPRET,
        )(x, h)
    rows, heads, _ = x.shape
    block = _ROT_BLOCK * heads
    out = pl.pallas_call(
        _hadamard_kernel,
        grid=(rows * heads // block,),
        in_specs=[
            pl.BlockSpec((block, n), lambda i: (i, 0)),
            pl.BlockSpec((n, n), lambda i: (0, 0)),
        ],
        out_specs=pl.BlockSpec((block, n), lambda i: (i, 0)),
        out_shape=jax.ShapeDtypeStruct((rows * heads, n), x.dtype),
        name="minimax_m3_hadamard_rows",
        interpret=ROT_INTERPRET,
    )(x.reshape(rows * heads, n), h)
    return out.reshape(rows, heads, n)


def rotate_send_enabled() -> bool:
    """TPU_MINIMAX_M3_K29_GLUE "qsend" with `rotate_queries`' Pallas kernel
    on (TPU_MINIMAX_M3_MSA_PREFILL_K23 "rot")."""
    return k29_glue("qsend") and _k23_rot()


def rotate_send_rows_ok(num_tokens: int, replicas: int, run: int) -> bool:
    """Whether `msa_dcp_heads.rotate_queries_exchange` tiles a step of
    ``num_tokens`` rows (the rows `rotate_queries` rotates with its Pallas
    kernel). Pure, so torch code can call it while Dynamo traces."""
    return (
        replicas > 1
        and run in (8, 16)
        and num_tokens >= _ROT_MIN_ROWS
        and num_tokens % _ROT_BLOCK == 0
        and _ROT_BLOCK % (replicas * run) == 0
    )


def unrotate_head_major(x: jax.Array) -> jax.Array:
    """`unrotate_output` of a head-major ``x [Hl, T, D]``, token-major out
    ``[T, Hl, D]`` (``H`` is symmetric): one Pallas pass with K23 "rot" on a
    prefill-sized bf16 step, else the XLA dot of the transpose."""
    if _k23_rot("rotu") and _rot_rows_ok(x, x.shape[1]):
        return _pallas_hadamard(x, head_major=True)
    return unrotate_output(x.transpose(1, 0, 2))


def rotate_keys(x: jax.Array) -> jax.Array:
    """``x @ H`` over the last (head) axis, for keys and values."""
    return _hadamard_dot(x, hadamard(x.shape[-1]))


def rotate_queries(x: jax.Array) -> jax.Array:
    """``x @ H / n``: pairs with `rotate_keys` to leave dot products unchanged."""
    if _k23_rot() and _rot_rows_ok(x, x.shape[0]):
        return _pallas_hadamard(x, head_major=False)
    n = x.shape[-1]
    return (rotate_keys(x) * (1.0 / n)).astype(x.dtype)


# Steps of at most this many rows (the decode leg's batches; the 4-bit write
# kernel's `msa_write._FP4_MAX_TOKENS` limit too) of a DCP group over several
# KV heads take q and index_q rotated by the qk norm + rope kernel
# (`qk_norm_rope(rotate=True)`) instead of by XLA rotations in the MSA op:
# the same bits, without the rotation fusions and the relayout copies of
# their outputs. Larger (prefill) steps keep the XLA / K23 rotations.
PREROTATED_MAX_TOKENS = 512


def queries_prerotated(enabled: bool, num_tokens: int) -> bool:
    """Whether a step of `num_tokens` rows of a layer built with pre-rotated
    queries (`enabled`) gets q and index_q already rotated."""
    return enabled and 0 < num_tokens <= PREROTATED_MAX_TOKENS


def rotate_queries_unless(x: jax.Array, rotated: bool) -> jax.Array:
    """`rotate_queries` of queries not already rotated (`queries_prerotated`)."""
    return x if rotated else rotate_queries(x)


def unrotate_output(x: jax.Array) -> jax.Array:
    """``x @ H^T / n``: undoes `rotate_keys` on an attention output over rotated values."""
    n = x.shape[-1]
    return (_hadamard_dot(x, hadamard(n).T) * (1.0 / n)).astype(x.dtype)


def quantize(x: jax.Array) -> tuple[jax.Array, jax.Array]:
    """``[..., D]`` -> (int4 values as uint8 nibbles ``[..., D]``, f32 scales ``[...]``).

    Symmetric round-to-nearest-even with ``scale = amax / 7``; an all-zero
    vector gets scale 0 and zero values.
    """
    x = x.astype(jnp.float32)
    amax = jnp.max(jnp.abs(x), axis=-1)
    scale = amax / INT4_MAX
    inv = jnp.where(amax > 0, INT4_MAX / jnp.where(amax > 0, amax, 1.0), 0.0)
    q = jnp.clip(jnp.round(x * inv[..., None]), -INT4_MAX, INT4_MAX).astype(jnp.int32)
    return (q & 0xF).astype(jnp.uint8), scale


def dequantize(nibbles: jax.Array, scale: jax.Array) -> jax.Array:
    """Inverse of `quantize`: f32 ``nibbles`` read as int4, times ``scale[..., None]``."""
    q = nibbles.astype(jnp.int32)
    q = jnp.where(q >= 8, q - 16, q)
    return q.astype(jnp.float32) * scale[..., None]


def is_fp4(cache: jax.Array) -> bool:
    """4-bit caches are the only uint8 MSA caches."""
    return cache.dtype == jnp.uint8


def scales_in_page(rows_per_page: int, dtype) -> bool:
    """Whether a 4-bit page carries its per-slot scales in an extra 32-bit word
    row: ``[pages, S / 8 + 1, 4, W]``, the last row ``W`` f32 lanes, lane ``s``
    the scale of slot ``s`` (index caches: one DMA per page instead of a page
    plus a scale page). S / 8 is even, so an odd row count means folded."""
    return dtype == jnp.uint8 and rows_per_page % 2 == 1


def data_rows(rows_per_page: int) -> int:
    """Word rows of a 4-bit page that hold tokens."""
    return rows_per_page - rows_per_page % 2


def page_tokens(cache: jax.Array) -> int:
    """Tokens per page of a uint8 ``[pages, S / 8 (+ 1), 4, W]`` 4-bit cache."""
    return data_rows(cache.shape[1]) * TOKENS_PER_WORD


def scale_rows(kv_heads: int) -> int:
    """Rows of the scale page for `kv_heads` KV heads per rank: K and V rows of
    every head, rounded up to the 8-row f32 tile (the index-key scales live
    in the index pages, `scales_in_page`)."""
    return -(-(2 * kv_heads) // SCALE_ROWS) * SCALE_ROWS


def layers_per_scale_page(kv_heads: int) -> int:
    """Layers whose K/V scale rows fit one scale page (shared scale pages,
    TPU_MINIMAX_M3_KV4_SHARED_SCALES): 4 at one KV head per rank, 2 at two,
    1 (no sharing) from three."""
    return max(1, SCALE_ROWS // (2 * kv_heads))


@jax.tree_util.register_pytree_node_class
class SharedScales:
    """A layer's view of a scale page shared by several layers: the page
    array ``[pages, R, S]`` and the static first row of this layer's K/V
    rows (``row0 + 2h`` / ``row0 + 2h + 1`` for KV head ``h``).

    A pytree whose only leaf is the array, so it passes through jit, cond
    and shard_map like the array; `row0` is static (part of the treedef).
    It is deliberately not array-like: every reader unpacks it with
    `split_scales`.
    """

    def __init__(self, pages: jax.Array, row0: int) -> None:
        self.pages = pages
        self.row0 = int(row0)

    def tree_flatten(self):
        return (self.pages,), self.row0

    @classmethod
    def tree_unflatten(cls, row0, children):
        return cls(children[0], row0)


def with_row0(scale_cache, row0: int):
    """`scale_cache` as a layer's view at `row0` (the array itself at 0)."""
    if scale_cache is None or row0 == 0:
        return scale_cache
    return SharedScales(scale_cache, row0)


def split_scales(scale_cache):
    """``(pages, row0)`` of a scale cache or its `SharedScales` view."""
    if isinstance(scale_cache, SharedScales):
        return scale_cache.pages, scale_cache.row0
    return scale_cache, 0


def pages_of(scale_cache):
    """The page array of a scale cache or its view (None stays None)."""
    return split_scales(scale_cache)[0]


def like(scale_cache, pages):
    """`pages` wrapped as `scale_cache` is (a view at the same row)."""
    return with_row0(pages, split_scales(scale_cache)[1])


def index_scale_row(kv_heads: int) -> int:
    """Scale-page row of the index-key scales, after the K and V rows of every head."""
    return 2 * kv_heads


def folded_scales(cache: jax.Array) -> jax.Array:
    """``[pages, S / 8 + 1, 4, W]`` folded page -> f32 ``[pages, W]`` slot
    scales of its last word row (XLA reference)."""
    words = jax.lax.bitcast_convert_type(cache[:, -1].transpose(0, 2, 1), jnp.uint32)
    return jax.lax.bitcast_convert_type(words, jnp.float32)


def unpack_rows(cache: jax.Array) -> jax.Array:
    """``[pages, S / 8, 4, W]`` uint8 -> ``[pages, S, W]`` nibbles in slot order (XLA reference)."""
    cache = cache[:, : data_rows(cache.shape[1])]
    pages, rows, _, width = cache.shape
    words = jax.lax.bitcast_convert_type(
        cache.transpose(0, 1, 3, 2), jnp.uint32
    )  # [pages, S / 8, W]
    shifts = jnp.arange(TOKENS_PER_WORD, dtype=jnp.uint32) * 4
    nib = (words[:, :, None, :] >> shifts[None, None, :, None]) & 0xF
    return nib.reshape(pages, rows * TOKENS_PER_WORD, width).astype(jnp.uint8)


def pack_rows(nibbles: jax.Array, scales: jax.Array | None = None) -> jax.Array:
    """Inverse of `unpack_rows`: ``[pages, S, W]`` nibbles -> uint8 ``[pages, S / 8, 4, W]``."""
    pages, tokens, width = nibbles.shape
    nib = nibbles.astype(jnp.uint32).reshape(
        pages, tokens // TOKENS_PER_WORD, TOKENS_PER_WORD, width
    )
    shifts = jnp.arange(TOKENS_PER_WORD, dtype=jnp.uint32) * 4
    words = jnp.bitwise_or.reduce(nib << shifts[None, None, :, None], axis=2)
    if scales is not None:  # fold [pages, W] f32 slot scales in as the last row
        scale_words = jax.lax.bitcast_convert_type(
            scales.astype(jnp.float32), jnp.uint32
        )
        words = jnp.concatenate([words, scale_words[:, None, :]], axis=1)
    return jax.lax.bitcast_convert_type(words, jnp.uint8).transpose(0, 1, 3, 2)
