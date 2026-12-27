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

import logging
import os

import numpy as np

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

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


def _hadamard_hm_kernel(x_ref, h_ref, o_ref):
    """Token-major ``x [rows, Hl, 128]`` -> head-major ``o [Hl, rows, 128]``,
    each row ``(x @ H) / 128`` (TPU_MINIMAX_M3_FP4_SCORE_GLUE_OPT,
    `rotate_queries_head_major`)."""
    n = h_ref.shape[0]
    h = h_ref[...]
    for i in range(x_ref.shape[1]):
        y = jnp.dot(x_ref[:, i, :], h, preferred_element_type=jnp.float32)
        o_ref[i] = (y * (1.0 / n)).astype(o_ref.dtype)


def _hadamard_t2d_kernel(x_ref, h_ref, o_ref):
    """Head-major ``x [Hl, rows, 128]`` -> token-major rows ``o [rows, Hl *
    128]``, head ``i`` in lanes ``[128 i, 128 (i + 1))``: aligned stores, no
    strided writes (TPU_MINIMAX_M3_K29_GLUE "unrot2d")."""
    n = h_ref.shape[0]
    h = h_ref[...]
    for i in range(x_ref.shape[0]):
        y = jnp.dot(x_ref[i], h, preferred_element_type=jnp.float32)
        o_ref[:, i * n : (i + 1) * n] = (y * (1.0 / n)).astype(o_ref.dtype)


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


# TPU_MINIMAX_M3_FP4_SCORE_GLUE_OPT (envs.py): decode-sized query rotations
# (the 4-bit score op's rotated q [T, Hl, 128] and index_q [T, G, 128]) run
# as one Pallas pass over the [T * H, 128] rows, the kernel of K23 "rot". From
# T = 128 XLA's dot writes ``x @ H`` with T or H minor and the convert to
# bf16 becomes a relayout copy back to the op's [T, H, 128] output (c48
# T192, 60 layers: 49 + 60 us of copies; at T96 the copies are ~3 us).
_DECODE_ROT_MIN_TOKENS = 128
_DECODE_ROT_MAX_TOKENS = 512


def _decode_rot_ok(x: jax.Array) -> bool:
    from vllm_torchtpu import envs

    return (
        envs.TPU_MINIMAX_M3_FP4_SCORE_GLUE_OPT
        and x.dtype == jnp.bfloat16
        and x.ndim == 3
        and x.shape[-1] == 128
        and _DECODE_ROT_MIN_TOKENS <= x.shape[0] <= _DECODE_ROT_MAX_TOKENS
        and x.shape[0] % 8 == 0
    )


def _scatter_rows(o_ref, d_ref, src_ref, count, base):
    """Rows ``src[p]`` (``p < count``) of ``o_ref``'s rows ``[base, base +
    rows)`` take row ``p`` of the decode rows ``d_ref``, one 16-row group at
    a time (the row moves through its int32 bits: exact)."""
    rows, width = o_ref.shape
    g = 16

    def body(p, carry):
        row = src_ref[p] - base

        @pl.when((row >= 0) & (row < rows))
        def _():
            at = pl.ds(pl.multiple_of(row // g * g, g), g)
            src = d_ref[pl.ds(pl.multiple_of(p // g * g, g), g), :].astype(jnp.float32)
            pick = jax.lax.broadcasted_iota(jnp.int32, (g, width), 0)
            bits = jax.lax.bitcast_convert_type(src, jnp.int32)
            bits = jnp.sum(jnp.where(pick == p % g, bits, 0), axis=0, keepdims=True)
            val = jax.lax.bitcast_convert_type(
                jnp.broadcast_to(bits, (g, width)), jnp.float32
            )
            o_ref[at, :] = jnp.where(
                pick == row % g, val.astype(o_ref.dtype), o_ref[at, :]
            )

        return carry

    jax.lax.fori_loop(0, count, body, 0)


def _hadamard_landed_kernel(n_ref, src_ref, x_ref, h_ref, d_ref, o_ref):
    """`_hadamard_t2d_kernel` of a row split's outputs as their all-to-all
    lands them, ``x [R, Hl, rows / R, 128]`` (replica ``r`` holds runs ``r,
    r + R, ...`` of 8 rows: one f32 vreg, so the runs interleave as whole
    vregs before the bf16 store) -> token-major rows ``o [rows, Hl * 128]``.
    The decode rows ``d [P, Hl * 128]`` replace rows: when ``n[0] > 0``
    (they are the step's first rows) grid step 0's rows ``< n[0]``; else
    rows ``src[p]`` for ``p < n[1]`` (`merge_decode_rows_flat`'s two
    branches)."""
    n = h_ref.shape[0]
    replicas, heads, span, _ = x_ref.shape
    run = 8
    rows = o_ref.shape[0]
    h = h_ref[...]
    for i in range(heads):
        runs = [
            jnp.dot(x_ref[r, i], h, preferred_element_type=jnp.float32).reshape(
                span // run, run, n
            )
            for r in range(replicas)
        ]
        y = jnp.stack(runs, axis=1).reshape(rows, n)
        o_ref[:, i * n : (i + 1) * n] = (y * (1.0 / n)).astype(o_ref.dtype)
    step = pl.program_id(0)

    @pl.when((step == 0) & (n_ref[0] > 0))
    def _():
        d = d_ref.shape[0]
        live = jax.lax.broadcasted_iota(jnp.int32, (d, 1), 0) < n_ref[0]
        o_ref[:d, :] = jnp.where(live, d_ref[...], o_ref[:d, :])

    @pl.when(n_ref[1] > 0)
    def _():
        _scatter_rows(o_ref, d_ref, src_ref, n_ref[1], step * rows)


def landed_rows_ok(shape, dtype, decode_rows: int) -> bool:
    """Whether `unrotate_landed_rows` takes a row split's landed outputs of
    ``shape`` ``[R, Hl, T / (R * 8), 8, D]`` with ``decode_rows`` decode
    rows to merge (static)."""
    if not k29_glue("unrot2d") or len(shape) != 5:
        return False
    replicas, _, tiles, run, n = shape
    rows = replicas * tiles * run
    return (
        dtype == jnp.bfloat16
        and n == 128
        and run == 8
        and rows % _ROT_BLOCK == 0
        and _ROT_BLOCK % (replicas * run) == 0
        and decode_rows in range(16, _ROT_BLOCK + 1, 16)
    )


def unrotate_landed_rows(
    x: jax.Array, decode: jax.Array, num_decode: jax.Array, src_row: jax.Array
) -> jax.Array:
    """`unrotate_head_major_rows` of a row split's outputs as their
    all-to-all lands them, ``x [R, Hl, T / (R * 8), 8, D]`` (token ``(t * R
    + r) * 8 + i`` at ``[r, :, t, i]``), read in that layout, with
    `merge_decode_rows_flat` of ``decode [P, Hl * D]`` (``num_decode``
    live rows, step rows ``src_row``) folded in: token-major rows ``[T, Hl *
    D]``, the same bits as relayout + unrotation + merge
    (TPU_MINIMAX_M3_HP_OUT_LANDED; needs `landed_rows_ok`)."""
    replicas, heads, tiles, run, n = x.shape
    rows = replicas * tiles * run
    if not landed_rows_ok(x.shape, x.dtype, decode.shape[0]):
        raise ValueError(f"unrotate_landed_rows: {x.shape} {x.dtype}, {decode.shape}")
    k29_route("landed", True, x.shape)
    view = x.reshape(replicas, heads, tiles * run, n)  # whole runs: a bitcast
    p = jnp.arange(src_row.shape[0], dtype=jnp.int32)
    prefix = jnp.all((p >= num_decode) | (src_row == p))
    counts = jnp.where(
        prefix, jnp.stack([num_decode, 0]), jnp.stack([0, num_decode])
    ).astype(jnp.int32)
    span, width = _ROT_BLOCK // replicas, heads * n
    h = jnp.asarray(hadamard(n), jnp.bfloat16)
    return pl.pallas_call(
        _hadamard_landed_kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=2,
            grid=(rows // _ROT_BLOCK,),
            in_specs=[
                pl.BlockSpec((replicas, heads, span, n), lambda i, *_: (0, 0, i, 0)),
                pl.BlockSpec((n, n), lambda i, *_: (0, 0)),
                pl.BlockSpec((decode.shape[0], width), lambda i, *_: (0, 0)),
            ],
            out_specs=pl.BlockSpec((_ROT_BLOCK, width), lambda i, *_: (i, 0)),
        ),
        out_shape=jax.ShapeDtypeStruct((rows, width), x.dtype),
        name="minimax_m3_hadamard_rows_landed",
        interpret=ROT_INTERPRET,
    )(counts, src_row.astype(jnp.int32), view, h, decode.astype(x.dtype))


def _rot_rows_ok(x: jax.Array, rows: int) -> bool:
    return (
        x.dtype == jnp.bfloat16
        and x.ndim == 3
        and x.shape[-1] == 128
        and rows >= _ROT_MIN_ROWS
        and rows % _ROT_BLOCK == 0
    )


def _pallas_hadamard(x: jax.Array, head_major: bool, one_block: bool = False) -> jax.Array:
    """``x @ H / 128`` of token-major ``x [T, Hl, D]`` (same layout out: as
    ``[T * Hl, D]`` rows, a bitcast of XLA's (8, 128)-tiled layout) or of
    head-major ``x [Hl, T, D]`` (out token-major ``[T, Hl, D]``).
    `one_block`: token-major, every row in one block (decode sizes)."""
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
    block = rows * heads if one_block else _ROT_BLOCK * heads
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


# TPU_MINIMAX_M3_MSA_FP4_WRITE_ROT_MIN_TOKENS (default 0 = off; read at trace
# time): `msa.write_fp4` rotates the K/V rows and index keys of a write of at
# least that many tokens with a Pallas kernel. XLA's dot writes ``x @ H`` of a
# ``[T, 128]`` operand column-major and copies it back to rows before the
# quantize fusion (f32 [16384, 128]: ~5-8 us a copy, several a layer at a 16k
# chunk); the kernel writes rows directly. Same bf16 products accumulated in
# f32 over one 128-deep MXU pass as the XLA dot (`_hadamard_dot`), so the same
# bits.
WRITE_ROT_ENV = "TPU_MINIMAX_M3_MSA_FP4_WRITE_ROT_MIN_TOKENS"
_WRITE_ROT_BLOCKS = (1024, 512, 256)


def write_rot_min_tokens() -> int:
    spec = os.environ.get(WRITE_ROT_ENV, "").strip()
    try:
        return max(int(spec or 0), 0)
    except ValueError:
        raise ValueError(f"{WRITE_ROT_ENV}={spec!r}: expected a token count") from None


def _hadamard_rows_f32_kernel(x_ref, h_ref, o_ref):
    """``o = x @ H`` (f32) of rows ``x [rows, 128]``."""
    o_ref[...] = jnp.dot(x_ref[...], h_ref[...], preferred_element_type=jnp.float32)


def rotate_write_keys(x: jax.Array) -> jax.Array:
    """`rotate_keys` of a write's K/V (``[T, G, 128]``) or index keys
    (``[T, 128]``): the Pallas row kernel when the write holds at least
    `WRITE_ROT_ENV` tokens in whole blocks, else the XLA dot."""
    min_tokens = write_rot_min_tokens()
    n = x.shape[-1]
    rows = x.size // n if n else 0
    block = next((b for b in _WRITE_ROT_BLOCKS if rows % b == 0), 0)
    if not (
        min_tokens
        and x.shape[0] >= min_tokens
        and x.dtype == jnp.bfloat16
        and n == 128
        and block
    ):
        return rotate_keys(x)
    k29_route("write_rot", True, x.shape)
    h = jnp.asarray(hadamard(n), jnp.bfloat16)
    out = pl.pallas_call(
        _hadamard_rows_f32_kernel,
        grid=(rows // block,),
        in_specs=[
            pl.BlockSpec((block, n), lambda i: (i, 0)),
            pl.BlockSpec((n, n), lambda i: (0, 0)),
        ],
        out_specs=pl.BlockSpec((block, n), lambda i: (i, 0)),
        out_shape=jax.ShapeDtypeStruct((rows, n), jnp.float32),
        name="minimax_m3_hadamard_write_rows",
        interpret=ROT_INTERPRET,
    )(x.reshape(rows, n), h)
    return out.reshape(x.shape)


def rotate_queries_head_major(x: jax.Array) -> jax.Array:
    """`rotate_queries` of token-major ``x [T, Hl, D]``, written head-major
    ``[Hl, T, D]`` (bitwise ``rotate_queries(x).transpose(1, 0, 2)``). With
    TPU_MINIMAX_M3_FP4_SCORE_GLUE_OPT at decode sizes (128 <= T <= 512) one
    Pallas pass writes the head-major layout, so a consumer that wants q
    head-major (the DCP4 attend stage) needs no XLA transpose."""
    if _decode_rot_ok(x):
        rows, heads, n = x.shape
        h = jnp.asarray(hadamard(n), jnp.bfloat16)
        return pl.pallas_call(
            _hadamard_hm_kernel,
            grid=(1,),
            in_specs=[
                pl.BlockSpec((rows, heads, n), lambda i: (0, 0, 0)),
                pl.BlockSpec((n, n), lambda i: (0, 0)),
            ],
            out_specs=pl.BlockSpec((heads, rows, n), lambda i: (0, 0, 0)),
            out_shape=jax.ShapeDtypeStruct((heads, rows, n), x.dtype),
            name="minimax_m3_hadamard_rows_hm",
            interpret=ROT_INTERPRET,
        )(x, h)
    return rotate_queries(x).transpose(1, 0, 2)


def rotate_queries(x: jax.Array) -> jax.Array:
    """``x @ H / n``: pairs with `rotate_keys` to leave dot products unchanged."""
    if _k23_rot() and _rot_rows_ok(x, x.shape[0]):
        return _pallas_hadamard(x, head_major=False)
    if _decode_rot_ok(x):
        return _pallas_hadamard(x, head_major=False, one_block=True)
    n = x.shape[-1]
    return (rotate_keys(x) * (1.0 / n)).astype(x.dtype)


def rotate_query_rows(rows: jax.Array, token_major: tuple[int, ...]) -> jax.Array:
    """`rotate_queries` of the rows ``[N, D]`` of a token-major ``[T, H, D]``
    array of shape `token_major`, in any order, by the path `rotate_queries`
    takes for that array (each row rotates on its own, so the same bits)."""
    if _k23_rot() and _rot_rows_ok(
        jax.ShapeDtypeStruct(token_major, rows.dtype), token_major[0]
    ):
        # Grouped as the token-major array is: the same grid steps.
        x = rows.reshape(-1, *token_major[1:])
        return _pallas_hadamard(x, head_major=False).reshape(rows.shape)
    n = rows.shape[-1]
    return (rotate_keys(rows) * (1.0 / n)).astype(rows.dtype)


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
