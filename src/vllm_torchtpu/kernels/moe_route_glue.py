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
"""MoE routing glue in one Pallas kernel (TPU_MOE_ROUTE_GLUE_KERNEL).

The router's tail after the scores is, unfused: top-k of ``scores + bias``
(the router top-k kernel), a gather of the unbiased scores at the picks,
renormalization by the clamped sum, ``* routed_scaling_factor``, the cast to
the weights dtype and the padded rows' zero weights -- one kernel plus XLA
fusions over ``[T, top_k]``, which HBM pads 32x along the lanes, and at large
``T`` two relayout copies into the flat ``[T * top_k]`` arrays the routed
GMM sorts. This kernel does all of it in one pass over the scores:

- ``rows`` form (any ``T``): tokens on sublanes, ``[T, top_k]`` outputs.
- ``flat`` form (``T`` a multiple of 512): the block transposed in VMEM
  (experts on sublanes, tokens on lanes) as in the transposed router top-k,
  and the outputs written token-major (``t * top_k + j``) as dense
  ``[T * top_k / 128, 128]`` tiles, the same bytes as the flat ``[T *
  top_k]`` arrays, so the flat views are bitcasts.

Bit-exact with the unfused path: the same picks and ties (lowest id), the
picked scores' own bits, the sum of the four weights paired as XLA's TPU
reduce over the 4 lanes pairs them, ``(w0 + w2) + (w1 + w3)`` (any other
order differs in ~10% of the f32 weights and flips a bf16 weight about once
per 10^5 to 10^6), then divide, scale and cast. The flat
form interleaves the ``[top_k, block]`` picks into token-major order with
one one-hot matmul over 8-bit pieces of the bits (each output is one product,
exact in bf16 with f32 accumulation, and a NaN cannot reach a neighbour).
"""

import functools

import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.router_topk import NEG

TOPK = 4
# Tokens per grid step (the transposed router top-k's block).
BLOCK_ROWS = 512
# Flat form: rows must be a whole number of blocks.
FLAT_ROWS_MULTIPLE = BLOCK_ROWS
# Transposed small-T form: one block of up to this many tokens. Lifted from
# 256 -> 768 so rx0 decode buckets T=288..768 stay on the single-block tdec
# form (eliminating the T=288 form="rows" switch, extra shape_variants
# retraces, and uncapped 32 MiB scoped VMEM reservation).
TDEC_MAX_ROWS = 768


def _vmem_limit_bytes(form: str, block: int) -> int:
    """Explicit tight scoped VMEM ceiling for moe_route_glue so XLA never
    falls back to the uncapped 32 MiB default next to 45 MiB MoE kernels."""
    if form == "tdec":
        if block <= 256:
            return 4 << 20
        if block <= 512:
            return 8 << 20
        return 16 << 20
    return 8 << 20


def supported(rows: int, n: int, topk: int) -> bool:
    """Whether the kernel takes a ``[rows, n]`` call with ``topk`` picks."""
    return topk == TOPK and rows > 0 and n % 8 == 0 and 8 <= n <= 256


def flat_supported(rows: int, n: int, topk: int) -> bool:
    return supported(rows, n, topk) and n % 128 == 0 and rows % FLAT_ROWS_MULTIPLE == 0


def tdec_supported(rows: int, n: int, topk: int) -> bool:
    return (
        supported(rows, n, topk)
        and n % 128 == 0
        and rows % 8 == 0
        and rows <= TDEC_MAX_ROWS
    )


def _renorm_scale(ws, pad, *, renorm: bool, scale: float):
    """The weights as the unfused tail computes them, in f32: renormalize by
    the clamped sum paired as XLA's TPU reduce pairs it, ``(w0 + w2) + (w1 +
    w3)``, scale, then zero the padded rows (``pad``
    nonzero)."""
    if renorm:
        d = jnp.maximum((ws[0] + ws[2]) + (ws[1] + ws[3]), 1e-20)
        ws = [w / d for w in ws]
    if scale != 1.0:
        ws = [w * scale for w in ws]
    if pad is not None:
        ws = [jnp.where(pad != 0, 0.0, w) for w in ws]
    return ws


def _rows_kernel(*refs, topk: int, n: int, renorm: bool, scale: float, has_pad: bool):
    if has_pad:
        x_ref, b_ref, p_ref, w_ref, i_ref = refs
    else:
        x_ref, b_ref, w_ref, i_ref = refs
        p_ref = None
    s = x_ref[...]  # [block, n] unbiased scores
    x = s + b_ref[...]  # [1, n] bias along the lanes
    x = jnp.where(x > NEG, x, NEG)
    masked = jnp.finfo(x.dtype).min
    iota = jax.lax.broadcasted_iota(jnp.int32, x.shape, 1)
    ws, ids = [], []
    for _ in range(topk):
        m = jnp.max(x, axis=1, keepdims=True)
        idx = jnp.min(jnp.where(x == m, iota, n - 1), axis=1, keepdims=True)
        hit = iota == idx
        # One hit per row: the sum is the picked score itself.
        ws.append(jnp.sum(jnp.where(hit, s, 0.0), axis=1, keepdims=True))
        ids.append(idx)
        x = jnp.where(hit, masked, x)
    pad = p_ref[...] if p_ref is not None else None  # [block, 1]
    ws = _renorm_scale(ws, pad, renorm=renorm, scale=scale)
    w_ref[...] = jnp.concatenate(ws, axis=1).astype(w_ref.dtype)
    i_ref[...] = jnp.concatenate(ids, axis=1)


def _picks_t(s, b, *, topk: int, n: int):
    """Top ``topk`` of ``s + b`` over the sublanes of ``s [n, lanes]``
    (experts on sublanes, tokens on lanes): lists of ``[1, lanes]`` unbiased
    scores (one-hot sums: the picked score's own bits) and int32 ids."""
    x = s + b  # [n, 1] bias along the sublanes
    x = jnp.where(x > NEG, x, NEG)
    masked = jnp.finfo(x.dtype).min
    iota = jax.lax.broadcasted_iota(jnp.int32, x.shape, 0)
    ws, ids = [], []
    for _ in range(topk):
        m = jnp.max(x, axis=0, keepdims=True)
        idx = jnp.min(jnp.where(x == m, iota, n - 1), axis=0, keepdims=True)
        hit = iota == idx
        ws.append(jnp.sum(jnp.where(hit, s, 0.0), axis=0, keepdims=True))
        ids.append(idx)
        x = jnp.where(hit, masked, x)
    return ws, ids


def _byte_planes(ws, ids, out_bf16: bool):
    """The outputs as f32 planes of small non-negative integers (< 257), each
    a list of four ``[1, lanes]`` rows: the weights' bits by bytes (bf16: two
    planes, f32: four), then the ids (< 256, exact in bf16)."""
    if out_bf16:
        bits = [
            jax.lax.bitcast_convert_type(
                w.astype(jnp.bfloat16).astype(jnp.float32), jnp.int32
            )
            for w in ws
        ]
        shifts = (24, 16)
    else:
        bits = [jax.lax.bitcast_convert_type(w, jnp.int32) for w in ws]
        shifts = (24, 16, 8, 0)
    planes = [[((b >> sh) & 255).astype(jnp.float32) for b in bits] for sh in shifts]
    planes.append([i.astype(jnp.float32) for i in ids])
    return planes, shifts


def _join_bytes(parts, shifts, out_dtype):
    acc = None
    for p, sh in zip(parts, shifts):
        p = p.astype(jnp.int32) << sh
        acc = p if acc is None else acc | p
    assert acc is not None
    return jax.lax.bitcast_convert_type(acc, jnp.float32).astype(out_dtype)


def _select4(rows_iota, parts):
    return jnp.where(
        rows_iota == 0,
        parts[0],
        jnp.where(
            rows_iota == 1, parts[1], jnp.where(rows_iota == 2, parts[2], parts[3])
        ),
    )


def _flat_kernel(
    *refs,
    topk: int,
    n: int,
    renorm: bool,
    scale: float,
    has_pad: bool,
    out_bf16: bool,
    scores_t: bool,
):
    """Flat form: ``[block * 4 / 128, 128]`` token-major tiles,
    ``out[a, l] = pick[l % 4][32 a + l // 4]``. Per byte plane and pick
    ``j``, row ``a`` of ``A_j = onehot(t // 32 == a) * plane_j`` holds the
    plane's values of tokens ``32 a .. 32 a + 31``; one matmul ``[A_0 .. A_3]
    @ S`` with the constant one-hot ``S[j * block + t, l] = (l == 4 (t % 32)
    + j)`` places them: one product per output, exact in bf16."""
    if has_pad:
        x_ref, b_ref, p_ref, s_ref, w_ref, i_ref = refs
    else:
        x_ref, b_ref, s_ref, w_ref, i_ref = refs
        p_ref = None
    s = x_ref[...] if scores_t else x_ref[...].T  # [n, block]
    block = s.shape[1]
    ws, ids = _picks_t(s, b_ref[...], topk=topk, n=n)
    ws = _renorm_scale(
        ws, p_ref[...] if p_ref is not None else None, renorm=renorm, scale=scale
    )
    groups = block // 32
    a_ = jax.lax.broadcasted_iota(jnp.int32, (groups, block), 0)
    ta = jax.lax.broadcasted_iota(jnp.int32, (groups, block), 1)
    grp = (ta // 32) == a_
    planes, shifts = _byte_planes(ws, ids, out_bf16)
    a = jnp.concatenate(
        [
            jnp.concatenate([jnp.where(grp, part, 0.0) for part in plane], axis=1)
            for plane in planes
        ],
        axis=0,
    ).astype(jnp.bfloat16)  # [groups * planes, topk * block]
    z = jnp.dot(a, s_ref[...], preferred_element_type=jnp.float32)
    outs = [z[k * groups : (k + 1) * groups] for k in range(len(planes))]
    w_ref[...] = _join_bytes(outs[:-1], shifts, w_ref.dtype)
    i_ref[...] = outs[-1].astype(jnp.int32)


def _flat_scatter(block: int, topk: int) -> np.ndarray:
    """``S[j * block + t, l] = (l == topk * (t % 32) + j)``, bf16-exact 0/1."""
    t = np.arange(block)
    s = np.zeros((topk, block, 128), np.float32)
    for j in range(topk):
        s[j, t, topk * (t % 32) + j] = 1.0
    return s.reshape(topk * block, 128)


def _tdec_kernel(
    *refs,
    topk: int,
    n: int,
    renorm: bool,
    scale: float,
    has_pad: bool,
    out_bf16: bool,
    scores_t: bool,
):
    """Transposed small-``T`` form: picks with tokens on lanes, written as
    ``[T, 4]`` by one-hot NT matmuls ``eye[T, T] . planes[8, T]^T``."""
    if has_pad:
        x_ref, b_ref, p_ref, w_ref, i_ref = refs
    else:
        x_ref, b_ref, w_ref, i_ref = refs
        p_ref = None
    s = x_ref[...] if scores_t else x_ref[...].T  # [n, T]
    rows = s.shape[1]
    ws, ids = _picks_t(s, b_ref[...], topk=topk, n=n)
    ws = _renorm_scale(
        ws, p_ref[...] if p_ref is not None else None, renorm=renorm, scale=scale
    )
    r8 = jax.lax.broadcasted_iota(jnp.int32, (8, rows), 0)
    ti = jax.lax.broadcasted_iota(jnp.int32, (rows, rows), 0)
    tk = jax.lax.broadcasted_iota(jnp.int32, (rows, rows), 1)
    eye = jnp.where(ti == tk, 1.0, 0.0).astype(jnp.bfloat16)

    def untranspose(parts):
        y = jnp.where(r8 < 4, _select4(r8, parts), 0.0).astype(jnp.bfloat16)  # [8, T]
        return jax.lax.dot_general(
            eye, y, (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32
        )[:, :topk]

    planes, shifts = _byte_planes(ws, ids, out_bf16)
    outs = [untranspose(p) for p in planes]
    w_ref[...] = _join_bytes(outs[:-1], shifts, w_ref.dtype)
    i_ref[...] = outs[-1].astype(jnp.int32)


def route_glue(
    scores: jax.Array,
    bias: jax.Array,
    pad: jax.Array | None,
    *,
    topk: int,
    renorm: bool,
    scale: float,
    out_dtype,
    flat: bool = False,
    form: str | None = None,
    scores_t: bool = False,
    interpret: bool = False,
) -> tuple[jax.Array, jax.Array]:
    """Routing weights and expert ids ``[T, topk]`` of f32 ``scores [T, n]``
    (``scores_t``: given as ``[n, T]``).

    ``ids`` = top ``topk`` of ``scores + bias`` (ties to the lowest id);
    ``weights`` = the unbiased scores at ``ids``, renormalized (``renorm``),
    times ``scale``, zero where ``pad`` (int ``[T]``, optional) is nonzero,
    cast to ``out_dtype``. ``form``: "rows" (tokens on sublanes), "tdec"
    (tokens on lanes, ``T <= 256``) or "flat" (token-major flat, the
    ``[T, topk]`` results reshapes of dense ``[T * topk]`` arrays);
    ``flat=True`` is ``form="flat"``."""
    form = form or ("flat" if flat else "rows")
    if scores_t:
        n, rows = scores.shape
    else:
        rows, n = scores.shape
    assert supported(rows, n, topk), (rows, n, topk)
    scores = scores.astype(jnp.float32)
    bias = bias.astype(jnp.float32).reshape(n)
    has_pad = pad is not None
    out_dtype = jnp.dtype(out_dtype)
    assert out_dtype in (jnp.dtype(jnp.bfloat16), jnp.dtype(jnp.float32)), out_dtype
    out_bf16 = out_dtype == jnp.dtype(jnp.bfloat16)
    statics = dict(topk=topk, n=n, renorm=renorm, scale=float(scale), has_pad=has_pad)
    if form in ("flat", "tdec"):
        if form == "flat":
            assert flat_supported(rows, n, topk), (rows, n)
            block = BLOCK_ROWS
            ob = block * topk // 128
            out_block, out_full = (ob, 128), (rows * topk // 128, 128)
            kernel = _flat_kernel
        else:
            assert tdec_supported(rows, n, topk), (rows, n)
            block = rows
            out_block = out_full = (rows, topk)
            kernel = _tdec_kernel
        x_spec = (
            pl.BlockSpec((n, block), lambda b: (0, b))
            if scores_t
            else pl.BlockSpec((block, n), lambda b: (b, 0))
        )
        in_specs = [x_spec, pl.BlockSpec((n, 1), lambda b: (0, 0))]
        args = [scores, bias.reshape(n, 1)]
        if has_pad:
            in_specs.append(pl.BlockSpec((1, block), lambda b: (0, b)))
            args.append(pad.astype(jnp.int32).reshape(1, rows))
        if form == "flat":
            in_specs.append(pl.BlockSpec((topk * block, 128), lambda b: (0, 0)))
            args.append(jnp.asarray(_flat_scatter(block, topk), jnp.bfloat16))
        w, i = pl.pallas_call(
            functools.partial(kernel, out_bf16=out_bf16, scores_t=scores_t, **statics),
            grid=(rows // block,),
            in_specs=in_specs,
            out_specs=[
                pl.BlockSpec(out_block, lambda b: (b, 0)),
                pl.BlockSpec(out_block, lambda b: (b, 0)),
            ],
            out_shape=[
                jax.ShapeDtypeStruct(out_full, out_dtype),
                jax.ShapeDtypeStruct(out_full, jnp.int32),
            ],
            compiler_params=pltpu.CompilerParams(
                vmem_limit_bytes=_vmem_limit_bytes(form, block)
            ),
            interpret=interpret,
            name=f"moe_route_glue_{form}",
        )(*args)
        return w.reshape(rows, topk), i.reshape(rows, topk)
    assert form == "rows" and not scores_t, form
    block = min(BLOCK_ROWS, rows)
    in_specs = [
        pl.BlockSpec((block, n), lambda b: (b, 0)),
        pl.BlockSpec((1, n), lambda b: (0, 0)),
    ]
    args = [scores, bias.reshape(1, n)]
    if has_pad:
        in_specs.append(pl.BlockSpec((block, 1), lambda b: (b, 0)))
        args.append(pad.astype(jnp.int32).reshape(rows, 1))
    return pl.pallas_call(
        functools.partial(_rows_kernel, **statics),
        grid=(pl.cdiv(rows, block),),
        in_specs=in_specs,
        out_specs=[
            pl.BlockSpec((block, topk), lambda b: (b, 0)),
            pl.BlockSpec((block, topk), lambda b: (b, 0)),
        ],
        out_shape=[
            jax.ShapeDtypeStruct((rows, topk), out_dtype),
            jax.ShapeDtypeStruct((rows, topk), jnp.int32),
        ],
        compiler_params=pltpu.CompilerParams(
            vmem_limit_bytes=_vmem_limit_bytes("rows", block)
        ),
        interpret=interpret,
        name="moe_route_glue",
    )(*args)


def reference(scores, bias, pad, *, topk, renorm, scale, out_dtype):
    """The unfused served tail (TPU_MOE_ROUTER_TOPK_VALUES): pick, gather,
    renormalize, scale, cast, zero the padded rows -- in plain JAX."""
    from vllm_torchtpu.kernels import router_topk as rt

    scores = scores.astype(jnp.float32)
    biased = scores + bias.astype(jnp.float32).reshape(1, -1)
    if jax.default_backend() == "tpu":
        w, i = rt.select_values(biased, scores, topk)
    else:
        x = jnp.where(biased > NEG, biased, NEG)
        _, i = jax.lax.top_k(x, topk)
        w = jnp.take_along_axis(scores, i, axis=1)
    if renorm:
        w = w / jnp.maximum(w.sum(-1, keepdims=True), 1e-20)
    if scale != 1.0:
        w = w * scale
    w = w.astype(out_dtype)
    if pad is not None:
        w = jnp.where(pad.reshape(-1, 1) != 0, jnp.zeros_like(w), w)
    return w, i.astype(jnp.int32)
