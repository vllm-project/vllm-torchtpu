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
"""``TPU_INDEXER_QPREP_FUSED``: the DSA indexer's query prep as one Pallas pass.

``VllmTPUIndexer.forward`` (rope in half-split order) turns the ``wq_b``
output ``q`` bf16 ``[T, H*D]`` into the top-k kernel's operands with

    q   = rope_half_split_leading(q.view(T, H, D))      # x * C + rot(x) * S
    q8, scale = quantize_tensor(q.view(T*H, D), fp8)    # per (token, head) row

which XLA runs as four passes over a 32 MB (T = 4096) tensor: a relayout of
``[T, H*D]`` into the head-in-sublane ``[T*H, 1, D]`` layout, the rope, an
amax pass and a convert pass. Here every ``(token, head)`` row is done in
VMEM in one read of ``q`` and one write of ``q8``: a ``[tT, H*D]`` block is
cut into its ``H`` lane tiles (a head is exactly one 128-lane tile, so the
cut is free), each roped, reduced and cast (see the body variants below),
and the heads interleaved into ``[tT, H, D]`` -- the inverse of what the
score kernel's ``transpose_to_head_major`` does to its q block.

Numerics: the step-by-step roundings of the torch path are switches
(``Numerics``) because XLA may keep a bf16 intermediate in f32 inside a
fusion; ``tests/kernels/test_indexer_qprep.py`` picks the combination that
reproduces the compiled torch path bit for bit, and ``DEFAULT_NUMERICS`` is
that combination.
"""

import dataclasses
import functools

import jax
import jax.numpy as jnp
import ml_dtypes  # pyrefly: ignore[missing-import]
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

# Tokens per grid step: 512 above 1024 tokens, else 256 (j-70160033: bf16
# T=4096 b512 60.5 vs b256 62.1 us; T=1024 b256 18.1 vs b512 20.1 us).
DEFAULT_BLOCK_TOKENS = None
# Below this many tokens a block is the whole (padded) array.
MIN_BLOCK_TOKENS = 8


@dataclasses.dataclass(frozen=True)
class Numerics:
    """Where the torch expression rounds to bf16.

    rope_bf16:  round ``x*C`` and ``rot*S`` to bf16 before the add (eager
                torch); else both products are exact in f32 and only the sum
                rounds.
    y_bf16:     the roped ``y`` is rounded to bf16 before the quant (it is
                materialized); else the quant reads the f32 sum.
    scale_mode: "b16r16": scale = bf16(amax * bf16(1/qmax));
                "b16r32": scale = bf16(amax * f32(1/qmax));
                "f32":    scale = f32(amax * f32(1/qmax)).
    inv_bf16:   1/scale rounds to bf16.
    prod_bf16:  y * (1/scale) rounds to bf16 before the clamp and cast.
    """

    rope_bf16: bool = True
    y_bf16: bool = True
    scale_mode: str = "b16r16"
    inv_bf16: bool = True
    prod_bf16: bool = True

    @property
    def tag(self) -> str:
        return (
            f"r{int(self.rope_bf16)}y{int(self.y_bf16)}{self.scale_mode}"
            f"i{int(self.inv_bf16)}p{int(self.prod_bf16)}"
        )


# Torch's own per-op bf16 rounding; the only combination (with either y_bf16)
# that reproduces the compiled torch path on v7x (j-41ff6e7c numerics grid:
# compiled == eager, exact set {r1y0..., r1y1...}).
DEFAULT_NUMERICS = Numerics()

# Kernel body variants (same values; `tests/kernels/bench_indexer_qprep.py`):
#   "dmajor": per head, the [tT, D] tile is transposed to [D, tT] (tokens on
#           lanes): the rope's half swap is a choice of sublane rows, the
#           (token, head) amax a reduction over sublanes with a lane-dense
#           result, every elementwise op runs on whole bf16 registers; the
#           clipped tile is transposed back, cast to fp8 and the heads
#           interleaved into [tT, H, D]. 128-token slices, unrolled over
#           a 512-token block (256 below 2048 tokens).
#   "f32":  transpose the block to [tT, H, D] in f32, all math in f32 with
#           explicit bf16 roundings.
#   "bf16": transpose in bf16, elementwise math in bf16 (each op rounds, which
#           is exactly torch's bf16 semantics), only 1/scale in f32.
#   "tok":  no transpose of the input: per head, the [tT, D] lane tile is roped
#           and quantized token-major in bf16; the fp8 result is transposed to
#           [tT, H, D] (a quarter of the bytes) and the scales concatenated.
# j-70160033 (chained, v7x, all bit-exact): T=4096 f32 86.4 / bf16 60.5 / tok
# 63.4 us; T=1024 f32 26.5 / bf16 18.1 / tok 21.2 us (best block each).
# "dmajor" needs 128-token blocks, default numerics and rope_dim < head_dim;
# anything else runs "bf16".
DEFAULT_VARIANT = "dmajor"
DMAJOR_SUB_TOKENS = 128


def _bf16(x):
    """Round f32 to bf16 and back. In a Mosaic kernel the convert pair is
    honored; plain XLA may drop it (excess precision), so ``reference`` uses
    ``_bf16_xla`` instead."""
    return x.astype(jnp.bfloat16).astype(jnp.float32)


def _bf16_xla(x):
    return jax.lax.reduce_precision(x, exponent_bits=8, mantissa_bits=7)


def rope_rows(x, rot, c, s, numerics: Numerics, rnd=_bf16):
    """``x * C + rot * S`` in f32 carrying the requested roundings."""
    y = rnd(rnd(x * c) + rnd(rot * s)) if numerics.rope_bf16 else x * c + rot * s
    return rnd(y) if numerics.y_bf16 else y


def quant_rows(y, numerics: Numerics, q_max: float, quant_dtype, rnd=_bf16):
    """``quantize_tensor(y, axis=-1)``: per-row amax scale and fp8 cast.

    ``y`` is f32 (holding bf16 values when ``y_bf16``). Returns the fp8 rows
    and the f32 scale (keepdims)."""
    amax = jnp.max(jnp.abs(y), axis=-1, keepdims=True)
    if numerics.scale_mode == "b16r16":
        recip = float(ml_dtypes.bfloat16(1.0 / q_max))
        scale = rnd(rnd(amax) * jnp.float32(recip))
    elif numerics.scale_mode == "b16r32":
        scale = rnd(rnd(amax) * jnp.float32(1.0 / q_max))
    elif numerics.scale_mode == "f32":
        scale = amax * jnp.float32(1.0 / q_max)
    else:
        raise ValueError(numerics.scale_mode)
    inv = jnp.float32(1.0) / scale
    if numerics.inv_bf16:
        inv = rnd(inv)
    inv = jnp.where(scale == 0, jnp.float32(0.0), inv)
    v = y * inv
    if numerics.prod_bf16:
        v = rnd(v)
    v = jnp.clip(v, -q_max, q_max)
    return v.astype(quant_dtype), scale


def _rot_half(x, rope_dim: int):
    """``[x[h:2h], x[:h], x[2h:]]`` along the 128-lane axis (h = rope_dim/2)
    as two lane rotations and a select: the same values the torch ``cat``
    builds, including the pass-through lanes (multiplied by S = 0 there)."""
    half = rope_dim // 2
    lanes = x.shape[-1]
    lane = jax.lax.broadcasted_iota(jnp.int32, x.shape, x.ndim - 1)
    fwd = pltpu.roll(x, lanes - half, x.ndim - 1)  # fwd[i] = x[i + half]
    bwd = pltpu.roll(x, half, x.ndim - 1)  # bwd[i] = x[i - half]
    return jnp.where(lane < half, fwd, jnp.where(lane < rope_dim, bwd, x))


def _quant_rows_bf16(y, q_max: float, quant_dtype):
    """``quant_rows`` for the torch-exact numerics on a bf16 ``y``: every
    elementwise op in bf16 (rounds per op), only ``1/scale`` in f32 then
    rounded, as XLA does."""
    amax = jnp.max(jnp.abs(y), axis=-1, keepdims=True)
    recip = jnp.bfloat16(float(ml_dtypes.bfloat16(1.0 / q_max)))
    scale = amax * recip
    scale_f = scale.astype(jnp.float32)
    inv = (jnp.float32(1.0) / scale_f).astype(jnp.bfloat16)
    inv = jnp.where(scale == 0, jnp.bfloat16(0), inv)
    v = jnp.clip(y * inv, jnp.bfloat16(-q_max), jnp.bfloat16(q_max))
    return v.astype(quant_dtype), scale_f


def _dmajor_head(x, c, s, *, rope_dim, q_max, quant_dtype):
    """One head of the "dmajor" body: `rope_rows` and `_quant_rows_bf16`'s ops,
    in the same order on the same bf16 values, on the head's transposed
    ``[D, tT]`` tile ``x``. Returns ``(q8 [tT, D], scale f32 [1, tT])``."""
    half = rope_dim // 2
    recip = jnp.bfloat16(float(ml_dtypes.bfloat16(1.0 / q_max)))
    rot = jnp.concatenate([x[half:rope_dim], x[:half], x[rope_dim:]], axis=0)
    y = x * c + rot * s
    amax = jnp.max(jnp.abs(y), axis=0, keepdims=True)
    scale = amax * recip
    scale_f = scale.astype(jnp.float32)
    inv = (jnp.float32(1.0) / scale_f).astype(jnp.bfloat16)
    inv = jnp.where(scale == 0, jnp.bfloat16(0), inv)
    v = jnp.clip(y * inv, jnp.bfloat16(-q_max), jnp.bfloat16(q_max))
    return v.T.astype(quant_dtype), scale_f


def _dmajor_slices(c_ref, s_ref):
    """``(rows, C^T, S^T)`` of every `DMAJOR_SUB_TOKENS` slice of the block."""
    out = []
    for j in range(c_ref.shape[0] // DMAJOR_SUB_TOKENS):
        rows = pl.ds(j * DMAJOR_SUB_TOKENS, DMAJOR_SUB_TOKENS)
        out.append((rows, c_ref[rows, :].T, s_ref[rows, :].T))
    return out


def _dmajor_store(q_ref, scale_ref, rows, qs, scales):
    q_ref[rows] = jnp.stack(qs, axis=0).transpose(1, 0, 2)
    scale_ref[rows, :] = jnp.concatenate(scales, axis=0).T


def _dmajor_kernel(
    x_ref, c_ref, s_ref, q_ref, scale_ref, *, n_head, head_dim, rope_dim, q_max
):
    """The "dmajor" body, one `DMAJOR_SUB_TOKENS` slice of the block at a time."""
    for rows, c, s in _dmajor_slices(c_ref, s_ref):
        qs, scales = [], []
        for h in range(n_head):
            x = x_ref[rows, h * head_dim : (h + 1) * head_dim].T
            q, scale = _dmajor_head(
                x, c, s, rope_dim=rope_dim, q_max=q_max, quant_dtype=q_ref.dtype
            )
            qs.append(q)
            scales.append(scale)
        _dmajor_store(q_ref, scale_ref, rows, qs, scales)


def _kernel(
    x_ref,
    c_ref,
    s_ref,
    q_ref,
    scale_ref,
    *,
    n_head: int,
    head_dim: int,
    rope_dim: int,
    numerics: Numerics,
    q_max: float,
    variant: str = DEFAULT_VARIANT,
):
    """One ``[tT, H*D]`` block -> fp8 ``[tT, H, D]`` + f32 scales ``[tT, H]``."""
    t = x_ref.shape[0]
    if variant == "dmajor":
        assert numerics == DEFAULT_NUMERICS, numerics
        _dmajor_kernel(
            x_ref,
            c_ref,
            s_ref,
            q_ref,
            scale_ref,
            n_head=n_head,
            head_dim=head_dim,
            rope_dim=rope_dim,
            q_max=q_max,
        )
        return
    if variant in ("bf16", "tok"):
        assert numerics == DEFAULT_NUMERICS or numerics == dataclasses.replace(
            DEFAULT_NUMERICS, y_bf16=False
        ), numerics
        c = c_ref[...]
        s = s_ref[...]
        if variant == "bf16":
            heads = [x_ref[:, h * head_dim : (h + 1) * head_dim] for h in range(n_head)]
            x = jnp.stack(heads, axis=0).transpose(1, 0, 2)  # bf16 [tT, H, D]
            c3, s3 = c.reshape(t, 1, head_dim), s.reshape(t, 1, head_dim)
            y = x * c3 + _rot_half(x, rope_dim) * s3
            q, scale = _quant_rows_bf16(y, q_max, q_ref.dtype)
            q_ref[...] = q
            scale_ref[...] = scale.reshape(scale_ref.shape)
            return
        qs, scales = [], []
        for h in range(n_head):
            x = x_ref[:, h * head_dim : (h + 1) * head_dim]  # bf16 [tT, D]
            y = x * c + _rot_half(x, rope_dim) * s
            q_h, s_h = _quant_rows_bf16(y, q_max, q_ref.dtype)
            qs.append(q_h)
            scales.append(s_h)
        q_ref[...] = jnp.stack(qs, axis=0).transpose(1, 0, 2)
        scale_ref[...] = jnp.concatenate(scales, axis=1)
        return
    # Head h is lane tile h: cut, stack head-major, transpose in registers.
    heads = [
        x_ref[:, h * head_dim : (h + 1) * head_dim].astype(jnp.float32)
        for h in range(n_head)
    ]
    x = jnp.stack(heads, axis=0).transpose(1, 0, 2)  # [tT, H, D]
    c = c_ref[...].astype(jnp.float32).reshape(t, 1, head_dim)
    s = s_ref[...].astype(jnp.float32).reshape(t, 1, head_dim)
    y = rope_rows(x, _rot_half(x, rope_dim), c, s, numerics)
    q, scale = quant_rows(y, numerics, q_max, q_ref.dtype)
    q_ref[...] = q
    scale_ref[...] = scale.reshape(scale_ref.shape)


def _block_tokens(num_tokens: int, block_tokens: int) -> int:
    bt = min(block_tokens, num_tokens)
    while num_tokens % bt:
        bt //= 2
    return bt


@functools.partial(
    jax.jit,
    static_argnames=(
        "n_head",
        "rope_dim",
        "numerics",
        "quant_dtype",
        "block_tokens",
        "interpret",
        "variant",
    ),
)
def indexer_q_prep(
    q: jax.Array,  # bf16 [T, H*D], the wq_b output as it lands
    c: jax.Array,  # bf16 [T, D]: [cos, cos, 1...] per token
    s: jax.Array,  # bf16 [T, D]: [-sin, sin, 0...] per token
    *,
    n_head: int,
    rope_dim: int,
    numerics: Numerics = DEFAULT_NUMERICS,
    quant_dtype=jnp.float8_e4m3fn,
    block_tokens: int | None = DEFAULT_BLOCK_TOKENS,
    interpret: bool = False,
    variant: str = DEFAULT_VARIANT,
) -> tuple[jax.Array, jax.Array]:
    """Returns ``(q8 [T, H, D] quant_dtype, scale f32 [T, H])``.

    Token counts below ``MIN_BLOCK_TOKENS`` are padded (statically) to it and
    sliced back, so a decode bucket gets the same kernel."""
    num_tokens, width = q.shape
    head_dim = c.shape[-1]
    assert width == n_head * head_dim, (q.shape, n_head, head_dim)
    assert head_dim % 128 == 0 and rope_dim % 2 == 0 and rope_dim <= head_dim
    pad = (-num_tokens) % MIN_BLOCK_TOKENS if num_tokens < MIN_BLOCK_TOKENS else 0
    if pad:
        q = jnp.pad(q, ((0, pad), (0, 0)))
        c = jnp.pad(c, ((0, pad), (0, 0)))
        s = jnp.pad(s, ((0, pad), (0, 0)))
    rows = num_tokens + pad
    if variant == "dmajor" and (
        rows % DMAJOR_SUB_TOKENS or numerics != DEFAULT_NUMERICS or rope_dim == head_dim
    ):
        variant = "bf16"
    if block_tokens is None and variant == "dmajor":
        # A 128-token grid step costs ~0.5 us of pipeline overhead (removal
        # arm, T=4096: copy-only body 33.5 us at 128 tokens, 22.3 at 512).
        block_tokens = 512 if rows >= 2048 else 256
    elif block_tokens is None:
        block_tokens = 512 if rows > 1024 else 256
    bt = _block_tokens(rows, block_tokens)
    if variant == "dmajor" and bt % DMAJOR_SUB_TOKENS:
        variant = "bf16"
    q_max = float(jnp.finfo(quant_dtype).max)
    q8, scale = pl.pallas_call(
        functools.partial(
            _kernel,
            n_head=n_head,
            head_dim=head_dim,
            rope_dim=rope_dim,
            numerics=numerics,
            q_max=q_max,
            variant=variant,
        ),
        grid=(rows // bt,),
        in_specs=[
            pl.BlockSpec((bt, width), lambda i: (i, 0)),
            pl.BlockSpec((bt, head_dim), lambda i: (i, 0)),
            pl.BlockSpec((bt, head_dim), lambda i: (i, 0)),
        ],
        out_specs=[
            pl.BlockSpec((bt, n_head, head_dim), lambda i: (i, 0, 0)),
            pl.BlockSpec((bt, n_head), lambda i: (i, 0)),
        ],
        out_shape=[
            jax.ShapeDtypeStruct((rows, n_head, head_dim), quant_dtype),
            jax.ShapeDtypeStruct((rows, n_head), jnp.float32),
        ],
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel",),
            vmem_limit_bytes=64 * 1024 * 1024,
        ),
        name=f"indexer_qprep_{variant}_h{n_head}_d{head_dim}_r{rope_dim}_b{bt}_{numerics.tag}",
        interpret=interpret,
    )(q, c, s)
    if pad:
        q8, scale = q8[:num_tokens], scale[:num_tokens]
    return q8, scale


def reference(
    q,
    c,
    s,
    *,
    n_head: int,
    rope_dim: int,
    numerics: Numerics = DEFAULT_NUMERICS,
    quant_dtype=jnp.float8_e4m3fn,
):
    """The same switches in plain XLA, on the ``[T, H, D]`` view (the torch
    path's layout)."""
    num_tokens = q.shape[0]
    head_dim = c.shape[-1]
    half = rope_dim // 2
    x = q.reshape(num_tokens, n_head, head_dim).astype(jnp.float32)
    rot = jnp.concatenate([x[..., half:rope_dim], x[..., :half], x[..., rope_dim:]], -1)
    y = rope_rows(
        x,
        rot,
        c.astype(jnp.float32)[:, None],
        s.astype(jnp.float32)[:, None],
        numerics,
        rnd=_bf16_xla,
    )
    q8, scale = quant_rows(
        y, numerics, float(jnp.finfo(quant_dtype).max), quant_dtype, rnd=_bf16_xla
    )
    return q8, scale[..., 0]


# Output columns (two heads) per `wq_b` matmul in `indexer_qb_q_prep`: 256
# fills the MXU width.
QB_GROUP_COLS = 256
# `wq_b` stays resident in VMEM (double-buffered by the pipeline).
QB_MAX_WEIGHT_BYTES = 16 * 1024 * 1024


def _qb_dmajor_kernel(
    x_ref,
    xs_ref,
    w_ref,
    ws_ref,
    c_ref,
    s_ref,
    q_ref,
    scale_ref,
    y_ref,
    *,
    n_head,
    head_dim,
    rope_dim,
    q_max,
):
    """`xla_prequantized_matmul` of the block (same dot, same f32 scale
    products, bf16) into `y_ref`, then the "dmajor" body on it. The matmul of
    head group g + 1 is issued before group g's body, so the MXU work and the
    body's transposes overlap."""
    groups = w_ref.shape[1] // QB_GROUP_COLS
    heads_per_group = QB_GROUP_COLS // head_dim

    def project(g):
        cols = slice(g * QB_GROUP_COLS, (g + 1) * QB_GROUP_COLS)
        acc = jnp.dot(x_ref[...], w_ref[:, cols], preferred_element_type=jnp.float32)
        out = acc * xs_ref[...]
        out = out * ws_ref[:, cols]
        y_ref[:, cols] = out.astype(y_ref.dtype)

    slices = _dmajor_slices(c_ref, s_ref)
    qs = [[None] * n_head for _ in slices]
    scales = [[None] * n_head for _ in slices]
    project(0)
    for g in range(groups):
        if g + 1 < groups:
            project(g + 1)
        for j, (rows, c, s) in enumerate(slices):
            for h in range(g * heads_per_group, (g + 1) * heads_per_group):
                x = y_ref[rows, h * head_dim : (h + 1) * head_dim].T
                qs[j][h], scales[j][h] = _dmajor_head(
                    x, c, s, rope_dim=rope_dim, q_max=q_max, quant_dtype=q_ref.dtype
                )
    for j, (rows, _, _) in enumerate(slices):
        _dmajor_store(q_ref, scale_ref, rows, qs[j], scales[j])


def supports_qb_q_prep(
    num_tokens: int, k: int, width: int, n_head: int, head_dim: int, rope_dim: int
) -> bool:
    """Whether `indexer_qb_q_prep` takes these shapes (fp8 `wq_b` [k, width])."""
    return (
        num_tokens % DMAJOR_SUB_TOKENS == 0
        and width == n_head * head_dim
        and width % QB_GROUP_COLS == 0
        and QB_GROUP_COLS % head_dim == 0
        and rope_dim < head_dim
        and k % 128 == 0
        and k * width <= QB_MAX_WEIGHT_BYTES // 2
    )


@functools.partial(jax.jit, static_argnames=("n_head", "rope_dim", "interpret"))
def indexer_qb_q_prep(
    x8: jax.Array,  # fp8 [T, k]: the quantized wq_b input
    xs: jax.Array,  # f32 [T, 1]: its per-token scale
    w8: jax.Array,  # fp8 [k, H*D]: wq_b
    ws: jax.Array,  # f32 [H*D]: wq_b's per-channel scale
    c: jax.Array,
    s: jax.Array,
    *,
    n_head: int,
    rope_dim: int,
    interpret: bool = False,
) -> tuple[jax.Array, jax.Array]:
    """``indexer_q_prep(xla_prequantized_matmul(x8, xs, w8, ws), c, s)`` bit
    for bit, in one kernel: the bf16 ``[T, H*D]`` projection never leaves
    VMEM. See `supports_qb_q_prep` for the shapes it takes."""
    num_tokens, k = x8.shape
    width = w8.shape[1]
    head_dim = c.shape[-1]
    assert supports_qb_q_prep(num_tokens, k, width, n_head, head_dim, rope_dim)
    # As "dmajor": a 512-token block from 2048 tokens up, 256 below.
    bt = _block_tokens(num_tokens, 512 if num_tokens >= 2048 else 256)
    quant_dtype = jnp.float8_e4m3fn
    return pl.pallas_call(
        functools.partial(
            _qb_dmajor_kernel,
            n_head=n_head,
            head_dim=head_dim,
            rope_dim=rope_dim,
            q_max=float(jnp.finfo(quant_dtype).max),
        ),
        grid=(num_tokens // bt,),
        in_specs=[
            pl.BlockSpec((bt, k), lambda i: (i, 0)),
            pl.BlockSpec((bt, 1), lambda i: (i, 0)),
            pl.BlockSpec((k, width), lambda i: (0, 0)),
            pl.BlockSpec((1, width), lambda i: (0, 0)),
            pl.BlockSpec((bt, head_dim), lambda i: (i, 0)),
            pl.BlockSpec((bt, head_dim), lambda i: (i, 0)),
        ],
        out_specs=[
            pl.BlockSpec((bt, n_head, head_dim), lambda i: (i, 0, 0)),
            pl.BlockSpec((bt, n_head), lambda i: (i, 0)),
        ],
        out_shape=[
            jax.ShapeDtypeStruct((num_tokens, n_head, head_dim), quant_dtype),
            jax.ShapeDtypeStruct((num_tokens, n_head), jnp.float32),
        ],
        scratch_shapes=[pltpu.VMEM((bt, width), jnp.bfloat16)],
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary",),
            vmem_limit_bytes=60 * 1024 * 1024,
        ),
        name=f"indexer_qb_qprep_h{n_head}_d{head_dim}_r{rope_dim}_b{bt}",
        interpret=interpret,
    )(x8, xs, w8, ws.reshape(1, width), c, s)
