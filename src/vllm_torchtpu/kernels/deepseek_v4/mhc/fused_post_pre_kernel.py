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

import functools
from typing import cast

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.deepseek_v4.mhc import utils
from vllm_torchtpu.kernels.deepseek_v4.mhc.utils import DEFAULT_VMEM_LIMIT_BYTES


def _recombine(
    x_ref,
    res_ref,
    post_ref,
    comb_ref,
    newres_ref,
    *,
    hc_mult,
    hidden_size,
    rows=slice(None),
):
    """Recombine the streams of the block's `rows` and store them once.

    Returns the new streams (rows, hc_mult * hidden_size) bf16, as stored.
    """
    post = post_ref[rows, :]  # (rows, hc_mult) f32
    comb = comb_ref[rows, :]  # (rows, hc_mult * hc_mult) f32, row-major (i, j)

    # Keep the streams (and x) in their storage dtype and upcast per use:
    # transient f32 values instead of 4 held f32 copies halves the resident
    # working set, leaving VMEM headroom for the pipeline to prefetch the next
    # block. x is bf16, or float8_e5m2 in `fused_post_pre_gated`; both upcast
    # to f32 exactly, so results are unchanged.
    x_in = x_ref[rows, :]  # (rows, hidden)
    old_bf = [
        res_ref[rows, i * hidden_size : (i + 1) * hidden_size] for i in range(hc_mult)
    ]

    streams_bf = []
    for j in range(hc_mult):
        acc = post[:, j : j + 1] * x_in.astype(jnp.float32)
        for i in range(hc_mult):
            k = i * hc_mult + j
            acc = acc + comb[:, k : k + 1] * old_bf[i].astype(jnp.float32)
        # Round to bf16 BEFORE the GEMM: the unfused path's pre reads the
        # bf16 residual that post stored, and parity requires matching it.
        new_bf = acc.astype(jnp.bfloat16)
        newres_ref[rows, j * hidden_size : (j + 1) * hidden_size] = new_bf
        streams_bf.append(new_bf)

    return jnp.concatenate(streams_bf, axis=1)


def _sqrsum_f32(g_bf):
    """(sqrsum (tb, 1) f32, the streams as f32 for the collapse)."""
    gf = g_bf.astype(jnp.float32)
    return jnp.sum(gf * gf, axis=-1, keepdims=True), gf


def _recombine_and_mix(
    x_ref,
    res_ref,
    post_ref,
    comb_ref,
    fn_hi_ref,
    fn_mid_ref,
    fn_lo_ref,
    newres_ref,
    *,
    hc_mult,
    hidden_size,
    gemm_precision,
):
    """Recombine the streams, store them once, then the 3-pass mix GEMM.

    Returns (mixes (tb, hc_mult3) f32, sqrsum (tb, 1) f32, the new streams
    (tb, hc_mult * hidden_size) as f32).
    """
    g_bf = _recombine(
        x_ref,
        res_ref,
        post_ref,
        comb_ref,
        newres_ref,
        hc_mult=hc_mult,
        hidden_size=hidden_size,
    )
    dn = (((1,), (1,)), ((), ()))
    acc = jax.lax.dot_general(
        g_bf, fn_hi_ref[...], dn, preferred_element_type=jnp.float32
    )
    if gemm_precision == "highest":
        acc = acc + jax.lax.dot_general(
            g_bf, fn_mid_ref[...], dn, preferred_element_type=jnp.float32
        )
        acc = acc + jax.lax.dot_general(
            g_bf, fn_lo_ref[...], dn, preferred_element_type=jnp.float32
        )
    sqr, gf = _sqrsum_f32(g_bf)
    return acc, sqr, gf


def _collapse(pre_mix, gf, hc_mult, hidden_size):
    """The streams weighted by the read gates, summed: (tb, hidden) f32."""
    h = hidden_size
    lay = pre_mix[:, 0:1] * gf[:, :h]
    for i in range(1, hc_mult):
        lay = lay + pre_mix[:, i : i + 1] * gf[:, i * h : (i + 1) * h]
    return lay


def _fused_kernel(
    x_ref,
    res_ref,
    post_ref,
    comb_ref,
    fn_hi_ref,
    fn_mid_ref,
    fn_lo_ref,
    sc_ref,
    hb_ref,
    newres_ref,
    mixes_ref,
    sqrsum_ref,
    layer_ref,
    *,
    hc_mult,
    hidden_size,
    gemm_precision,
    rms_eps,
    hc_pre_eps,
):
    """One token block: recombine, store once, 3-pass GEMM, collapse."""
    acc, sqr, gf = _recombine_and_mix(
        x_ref,
        res_ref,
        post_ref,
        comb_ref,
        fn_hi_ref,
        fn_mid_ref,
        fn_lo_ref,
        newres_ref,
        hc_mult=hc_mult,
        hidden_size=hidden_size,
        gemm_precision=gemm_precision,
    )
    mixes_ref[...] = acc
    sqrsum_ref[...] = sqr

    m, h = hc_mult, hidden_size
    scaled = acc[:, :m] * jax.lax.rsqrt(sqr / (m * h) + rms_eps)
    pre_mix = jax.nn.sigmoid(scaled * sc_ref[0, 0] + hb_ref[:, :m]) + hc_pre_eps
    layer_ref[...] = _collapse(pre_mix, gf, m, h).astype(jnp.bfloat16)


def _gated_kernel(
    x_ref,
    res_ref,
    post_ref,
    comb_ref,
    fn_ref,
    gate_ref,
    norm_w_ref,
    newres_ref,
    post_out_ref,
    comb_out_ref,
    layer_ref,
    *,
    hc_mult,
    hidden_size,
    rms_eps,
    hc_pre_eps,
    hc_sinkhorn_eps,
    hc_post_mult_value,
    sinkhorn_repeat,
    norm_eps,
    piece_rows,
):
    """One token block of the whole seam, in pieces of `piece_rows` rows:
    each piece's recombine, mix GEMM on the ``utils.stack_fn3`` weight,
    gates, collapse and the next sublayer's input RMSNorm, then the Sinkhorn
    of the whole block. Its mixes add the three weight chunks' products in
    f32 after the MXU, where ``_fused_kernel``'s chained dots accumulate
    them in one chain: not bitwise the same."""
    comb_logits = []
    for start in range(0, x_ref.shape[0], piece_rows):
        rows = slice(start, start + piece_rows)
        g_bf = _recombine(
            x_ref,
            res_ref,
            post_ref,
            comb_ref,
            newres_ref,
            hc_mult=hc_mult,
            hidden_size=hidden_size,
            rows=rows,
        )
        acc = utils.mixes_from_stack(g_bf, fn_ref[...])
        sqr, gf = _sqrsum_f32(g_bf)
        pre_mix, post_mix, logits = utils.mhc_gate_logits_in_block(
            acc,
            sqr,
            gate_ref[...],
            hc_mult,
            hidden_size,
            rms_eps,
            hc_pre_eps,
            hc_post_mult_value,
        )
        post_out_ref[rows, :] = post_mix
        comb_logits.append(logits)
        collapsed = _collapse(pre_mix, gf, hc_mult, hidden_size).astype(jnp.bfloat16)
        layer_ref[rows, :] = utils.rms_norm_in_block(
            collapsed, norm_w_ref[...], norm_eps
        )
    comb_out_ref[...] = utils.comb_sinkhorn_in_block(
        jnp.concatenate(comb_logits, axis=0), hc_mult, hc_sinkhorn_eps, sinkhorn_repeat
    )


def _decode_gated_kernel(
    x_ref,
    res_ref,
    post_ref,
    comb_ref,
    fn_ref,
    gate_ref,
    norm_w_ref,
    newres_ref,
    post_out_ref,
    comb_out_ref,
    layer_ref,
    *,
    hc_mult,
    hidden_size,
    rms_eps,
    hc_pre_eps,
    hc_sinkhorn_eps,
    hc_post_mult_value,
    sinkhorn_repeat,
    norm_eps,
):
    """``_gated_kernel`` on a decode block, which is one piece.

    The gates, the Sinkhorn and the chain that feeds it run after the mix
    GEMM, so they set most of a decode call's length. Here the mixes are
    transposed once, to the Sinkhorn's layout with the tokens on lanes,
    before the chunks add and the gates apply: that drops the lane rotations
    of the row layout from the chain (tpu7x, 16 rows: 3678 -> 3404 cycles
    static, 2.00 -> 1.85 us per call). The same ops per element, so the
    outputs are bitwise ``_gated_kernel``'s.
    """
    g_bf = _recombine(
        x_ref,
        res_ref,
        post_ref,
        comb_ref,
        newres_ref,
        hc_mult=hc_mult,
        hidden_size=hidden_size,
    )
    mixes_t = utils.mixes_from_stack_t(g_bf, fn_ref[...])
    sqr, gf = _sqrsum_f32(g_bf)
    pre_mix, post_mix, comb_logits_t = utils.mhc_gate_logits_t(
        mixes_t,
        sqr,
        gate_ref[...],
        hc_mult,
        hidden_size,
        rms_eps,
        hc_pre_eps,
        hc_post_mult_value,
    )
    post_out_ref[...] = post_mix
    collapsed = _collapse(pre_mix, gf, hc_mult, hidden_size).astype(jnp.bfloat16)
    layer_ref[...] = utils.rms_norm_in_block(collapsed, norm_w_ref[...], norm_eps)
    comb_out_ref[...] = utils.comb_sinkhorn_t(
        comb_logits_t, hc_mult, hc_sinkhorn_eps, sinkhorn_repeat
    )


_PIECE_ROWS = 64


def _piece_rows(token_block: int) -> int:
    """Rows per piece of a ``_gated_kernel`` block.

    In one piece the mix GEMM waits for the whole block's recombine, then
    runs with the vector units idle. In 64-row pieces a piece's GEMM runs
    beside the next piece's recombine: a 2048-row call went 115.5 -> 109.2
    us on tpu7x (32-row pieces: 126.7 us; 128-row ones do not fit VMEM).
    The MXU then sums a piece's K in another order than a whole block's:
    the mixes move by about one f32 ulp."""
    if token_block > _PIECE_ROWS and token_block % _PIECE_ROWS == 0:
        return _PIECE_ROWS
    return token_block


@functools.partial(
    jax.jit,
    static_argnames=(
        "rms_eps",
        "hc_pre_eps",
        "token_block_size",
        "gemm_precision",
        "vmem_limit_bytes",
    ),
)
def fused_post_pre_mixes(
    x2d: jax.Array,
    res2d: jax.Array,
    post2d: jax.Array,
    comb2d: jax.Array,
    fn: jax.Array,
    hc_scale: jax.Array,
    hc_base: jax.Array,
    rms_eps: float,
    hc_pre_eps: float,
    *,
    token_block_size: int = 32,
    gemm_precision: str = "highest",
    vmem_limit_bytes: int = DEFAULT_VMEM_LIMIT_BYTES,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """The Pallas seam kernel: post recombine fused with pre's mix GEMM
    and in-block collapse.

    Args:
        x2d: (num_tokens, hidden_size), bfloat16 — sublayer output.
        res2d: (num_tokens, hc_mult * hidden_size), bfloat16 — old streams.
        post2d: (num_tokens, hc_mult), float32.
        comb2d: (num_tokens, hc_mult * hc_mult), float32, row-major (i, j).
        fn: (hc_mult3, hc_mult * hidden_size), float32 — next sublayer's
            gate projection.
        hc_scale: (3,), float32 — pre/post/comb logit scales (the kernel
            uses only the pre entry; the rest feed the XLA gates).
        hc_base: (hc_mult3,), float32 — logit biases, pre entries first.
        rms_eps: static; RMS-norm epsilon for the in-block pre gates.
        hc_pre_eps: static; additive floor on the sigmoid pre gates.
        token_block_size: tokens per grid step. Default 32 keeps the
            worst-case VMEM footprint (f32 old streams + bf16 blocks +
            the three resident bf16 fn chunks) near 12 MB at DeepSeek-V4
            shapes; 64 also fits.
        gemm_precision: "highest" (3-pass exact decomposition, the
            default) or "default" (hi-chunk pass only; pre_mix and the
            collapse then also see the hi-only mixes).

    Returns:
        new_res2d: (num_tokens, hc_mult * hidden_size), bfloat16.
        mixes: (num_tokens, hc_mult3), float32 — raw, unscaled, for the
            XLA gates.
        sqrsum: (num_tokens, 1), float32.
        layer2d: (num_tokens, hidden_size), bfloat16.
    """
    assert x2d.dtype == jnp.bfloat16, x2d.dtype
    assert res2d.dtype == jnp.bfloat16, res2d.dtype
    assert post2d.dtype == jnp.float32, post2d.dtype
    assert comb2d.dtype == jnp.float32, comb2d.dtype
    assert fn.dtype == jnp.float32, fn.dtype

    num_tokens, hidden_size = x2d.shape
    hc_hidden = res2d.shape[1]
    hc_mult = hc_hidden // hidden_size
    hc_mult3 = fn.shape[0]
    assert res2d.shape == (num_tokens, hc_mult * hidden_size)
    assert fn.shape == (hc_mult3, hc_hidden), (fn.shape, res2d.shape)
    assert gemm_precision in ("highest", "default"), gemm_precision

    # This kernel keeps a fixed block: its default (32) already fits the
    # budget at DeepSeek-V4 shapes, so there is no vmem_need to shrink by.
    tb, padded_tokens = utils.select_token_block(num_tokens, token_block_size)
    x2d, res2d, post2d, comb2d = utils.pad_to(padded_tokens, x2d, res2d, post2d, comb2d)

    fn_hi, fn_mid, fn_lo = utils.split_fn3(fn)
    sc2d = hc_scale.reshape(1, 3).astype(jnp.float32)
    hb2d = hc_base.reshape(1, hc_mult3).astype(jnp.float32)

    compiler_params = pltpu.CompilerParams(
        dimension_semantics=("parallel",),
        vmem_limit_bytes=vmem_limit_bytes,
        disable_bounds_checks=True,
    )

    resident = pl.BlockSpec((hc_mult3, hc_hidden), lambda i: (0, 0))
    new_res, mixes, sqrsum, layer2d = pl.pallas_call(
        functools.partial(
            _fused_kernel,
            hc_mult=hc_mult,
            hidden_size=hidden_size,
            gemm_precision=gemm_precision,
            rms_eps=rms_eps,
            hc_pre_eps=hc_pre_eps,
        ),
        grid=(padded_tokens // tb,),
        in_specs=[
            pl.BlockSpec((tb, hidden_size), lambda i: (i, 0)),
            pl.BlockSpec((tb, hc_hidden), lambda i: (i, 0)),
            pl.BlockSpec((tb, hc_mult), lambda i: (i, 0)),
            pl.BlockSpec((tb, hc_mult * hc_mult), lambda i: (i, 0)),
            resident,
            resident,
            resident,
            pl.BlockSpec((1, 3), lambda i: (0, 0)),
            pl.BlockSpec((1, hc_mult3), lambda i: (0, 0)),
        ],
        out_specs=[
            pl.BlockSpec((tb, hc_hidden), lambda i: (i, 0)),
            pl.BlockSpec((tb, hc_mult3), lambda i: (i, 0)),
            pl.BlockSpec((tb, 1), lambda i: (i, 0)),
            pl.BlockSpec((tb, hidden_size), lambda i: (i, 0)),
        ],
        out_shape=[
            jax.ShapeDtypeStruct((padded_tokens, hc_hidden), jnp.bfloat16),
            jax.ShapeDtypeStruct((padded_tokens, hc_mult3), jnp.float32),
            jax.ShapeDtypeStruct((padded_tokens, 1), jnp.float32),
            jax.ShapeDtypeStruct((padded_tokens, hidden_size), jnp.bfloat16),
        ],
        compiler_params=compiler_params,
    )(x2d, res2d, post2d, comb2d, fn_hi, fn_mid, fn_lo, sc2d, hb2d)

    return cast(
        tuple[jax.Array, jax.Array, jax.Array, jax.Array],
        utils.trim_to(num_tokens, new_res, mixes, sqrsum, layer2d),
    )


def mhc_fused_post_pre(
    x: jax.Array,
    residual: jax.Array,
    post_layer_mix: jax.Array,
    comb_res_mix: jax.Array,
    fn: jax.Array,
    hc_scale: jax.Array,
    hc_base: jax.Array,
    rms_eps: float,
    hc_pre_eps: float,
    hc_sinkhorn_eps: float,
    hc_post_mult_value: float,
    sinkhorn_repeat: int,
    *,
    token_block_size: int = 32,
    gemm_precision: str = "highest",
    vmem_limit_bytes: int = DEFAULT_VMEM_LIMIT_BYTES,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Fused seam op: Pallas post+GEMM+collapse kernel, XLA gates epilogue.
    Returns (residual_cur, post_mix_cur, comb_mix_cur, layer_input_cur).
    """
    assert residual.dtype == jnp.bfloat16

    outer_shape = residual.shape[:-2]
    hc_mult, hidden_size = residual.shape[-2:]

    x2d = x.reshape(-1, hidden_size).astype(jnp.bfloat16)
    res2d = residual.reshape(-1, hc_mult * hidden_size)
    post2d = post_layer_mix.reshape(-1, hc_mult)
    comb2d = comb_res_mix.reshape(-1, hc_mult * hc_mult)

    new_res2d, mixes, sqrsum, layer_input_cur = fused_post_pre_mixes(
        x2d,
        res2d,
        post2d,
        comb2d,
        fn,
        hc_scale,
        hc_base,
        rms_eps,
        hc_pre_eps,
        token_block_size=token_block_size,
        gemm_precision=gemm_precision,
        vmem_limit_bytes=vmem_limit_bytes,
    )
    _, post_mix_cur, comb_mix_cur = utils.mhc_pre_gates(
        mixes,
        sqrsum,
        hc_mult,
        hidden_size,
        hc_scale,
        hc_base,
        rms_eps,
        hc_pre_eps,
        hc_sinkhorn_eps,
        hc_post_mult_value,
        sinkhorn_repeat,
    )

    return (
        new_res2d.reshape(*outer_shape, hc_mult, hidden_size),
        post_mix_cur.reshape(*outer_shape, hc_mult, 1),
        comb_mix_cur.reshape(*outer_shape, hc_mult, hc_mult),
        layer_input_cur.reshape(*outer_shape, hidden_size),
    )


def _out_shape(shape, dtype, in_hbm: bool):
    """A pallas_call output, placed in HBM when ``in_hbm``, else where XLA
    chooses."""
    if in_hbm:
        return pltpu.HBM(shape, dtype)
    return jax.ShapeDtypeStruct(shape, dtype)


# The sublayer outputs `fused_post_pre_gated` reads as they come: the kernel
# upcasts x per use.
GATED_X_DTYPES = (jnp.bfloat16, jnp.float8_e5m2)


@functools.partial(
    jax.jit,
    static_argnames=(
        "rms_eps",
        "hc_pre_eps",
        "hc_sinkhorn_eps",
        "hc_post_mult_value",
        "sinkhorn_repeat",
        "norm_eps",
        "token_block_size",
        "vmem_limit_bytes",
        "layer_out_tokens",
        "layer_out_offset",
        "operands_in_hbm",
        "streams_in_hbm",
    ),
)
def fused_post_pre_gated(
    x2d: jax.Array,
    res2d: jax.Array,
    post2d: jax.Array,
    comb2d: jax.Array,
    fn_stack: jax.Array,
    gate_table: jax.Array,
    norm_weight: jax.Array,
    rms_eps: float,
    hc_pre_eps: float,
    hc_sinkhorn_eps: float,
    hc_post_mult_value: float,
    sinkhorn_repeat: int,
    norm_eps: float,
    *,
    token_block_size: int = 256,
    vmem_limit_bytes: int = DEFAULT_VMEM_LIMIT_BYTES,
    layer_out: jax.Array | None = None,
    layer_out_tokens: int | None = None,
    layer_out_offset: int = 0,
    operands_in_hbm: bool = False,
    streams_in_hbm: bool = False,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """The whole mHC seam as one Pallas kernel, with no XLA ops around it.

    ``fused_post_pre_mixes`` plus, in-block, ``utils.mhc_pre_gates`` (the
    Sinkhorn with the tokens on lanes) and a weighted RMSNorm of the
    collapsed stream. The weights come prepared (``utils.stack_fn3`` and
    ``utils.gate_table``, both once at load).

    Args:
        x2d: (num_tokens, hidden_size), bfloat16 or float8_e5m2 (as a
            row-chunked all-reduce's FP8 wire leaves it: each value upcasts
            exactly, so the result is the one of its bf16 cast) — sublayer
            output.
        res2d: (num_tokens, hc_mult * hidden_size), bfloat16 — old streams.
        post2d: (num_tokens, hc_mult), float32.
        comb2d: (num_tokens, hc_mult * hc_mult), float32, row-major (i, j).
        fn_stack: (3 * hc_mult3, hc_mult * hidden_size), bfloat16.
        gate_table: ``utils.GATE_TABLE_SHAPE`` float32.
        norm_weight: (1, hidden_size), float32 — the RMSNorm weight.
        token_block_size: tokens per grid step. The Sinkhorn chain's latency
            is paid once per block, so prefill takes the largest block that
            fits (256: 1075 vs 1483 us for two seams at 8192 tokens on
            tpu7x); a decode bucket is one block of its own size.
        layer_out_tokens: when set, ``layer2d`` is a (layer_out_tokens,
            hidden_size) buffer with this call's rows at ``layer_out_offset``,
            so calls on row chunks of one step fill one layer input without a
            concatenation. Rows outside are ``layer_out``'s, updated in place
            (aliased), or unwritten without it.
        operands_in_hbm: keep every operand in HBM for the kernel's own
            pipeline to read. A seam right after a kernel that declares all
            of VMEM otherwise has XLA stage its small operands into VMEM one
            copy after another once that kernel ends.
        streams_in_hbm: write ``new_res2d``, ``post_mix`` and ``comb_mix`` to
            HBM. They are read only by the next seam, so before a sublayer
            that takes most of VMEM (the DSA attention) XLA would otherwise
            copy them out of VMEM after this call, exposed.

    Returns:
        new_res2d: (num_tokens, hc_mult * hidden_size), bfloat16.
        post_mix: (num_tokens, hc_mult), float32.
        comb_mix: (num_tokens, hc_mult * hc_mult), float32.
        layer2d: (num_tokens, hidden_size), bfloat16 — normalized.
    """
    assert x2d.dtype in GATED_X_DTYPES, x2d.dtype
    assert res2d.dtype == jnp.bfloat16, res2d.dtype
    assert post2d.dtype == jnp.float32, post2d.dtype
    assert comb2d.dtype == jnp.float32, comb2d.dtype
    assert fn_stack.dtype == jnp.bfloat16, fn_stack.dtype
    assert gate_table.shape == utils.GATE_TABLE_SHAPE, gate_table.shape

    num_tokens, hidden_size = x2d.shape
    hc_hidden = res2d.shape[1]
    hc_mult = hc_hidden // hidden_size
    assert fn_stack.shape == (3 * (2 + hc_mult) * hc_mult, hc_hidden), (
        fn_stack.shape,
        res2d.shape,
    )
    assert norm_weight.shape == (1, hidden_size), norm_weight.shape

    x_bytes = x2d.dtype.itemsize

    def _vmem_need(tb: int) -> int:
        # Double-buffered x / bf16 streams in and streams / bf16 layer out,
        # the lane-padded f32 post / comb blocks in and out, the resident fn
        # chunks (double-buffered too), and the f32 streams plus two f32
        # (tb, hidden) temporaries of the recombine and collapse.
        blocks = 2 * tb * ((x_bytes + 2) * hidden_size + 2 * 2 * hc_hidden)
        gate_blocks = 2 * 4 * tb * 128 * 4
        weights = 2 * fn_stack.size * 2
        temporaries = tb * (4 * hc_hidden + 2 * 4 * hidden_size)
        return blocks + gate_blocks + weights + temporaries

    tb, padded_tokens = utils.select_token_block(
        num_tokens,
        token_block_size,
        vmem_need=_vmem_need,
        vmem_limit_bytes=vmem_limit_bytes,
    )
    layer_tokens = padded_tokens if layer_out_tokens is None else layer_out_tokens
    if layer_out_tokens is not None and (
        padded_tokens != num_tokens
        or layer_out_offset % tb
        or layer_out_offset + num_tokens > layer_out_tokens
    ):
        raise ValueError(
            f"{num_tokens} rows at {layer_out_offset} of a {layer_out_tokens}-row "
            f"layer output: rows must fill whole {tb}-token blocks inside it."
        )
    if layer_out is not None and layer_out.shape != (layer_tokens, hidden_size):
        raise ValueError(
            f"layer_out {layer_out.shape} is not ({layer_tokens}, {hidden_size})"
        )
    x2d, res2d, post2d, comb2d = utils.pad_to(padded_tokens, x2d, res2d, post2d, comb2d)
    layer_block = layer_out_offset // tb

    declared_vmem, cost_estimate = utils.decode_seam_params(
        padded_tokens,
        _vmem_need(tb),
        vmem_limit_bytes,
        bytes_accessed=padded_tokens * (x_bytes * hidden_size + 2 * 2 * hc_hidden)
        + fn_stack.size * 2,
    )
    compiler_params = pltpu.CompilerParams(
        dimension_semantics=("parallel",),
        vmem_limit_bytes=declared_vmem,
        disable_bounds_checks=True,
    )

    consts = dict(
        hc_mult=hc_mult,
        hidden_size=hidden_size,
        rms_eps=rms_eps,
        hc_pre_eps=hc_pre_eps,
        hc_sinkhorn_eps=hc_sinkhorn_eps,
        hc_post_mult_value=hc_post_mult_value,
        sinkhorn_repeat=sinkhorn_repeat,
        norm_eps=norm_eps,
    )
    if tb <= utils.DECODE_SEAM_TOKENS:
        kernel = functools.partial(_decode_gated_kernel, **consts)
    else:
        kernel = functools.partial(_gated_kernel, **consts, piece_rows=_piece_rows(tb))
    aliased: tuple[jax.Array, ...] = ()
    if layer_out is not None:
        aliased = (layer_out,)
        seam_kernel = kernel

        def kernel(*refs):
            # refs[7] is layer_out: the same buffer as the layer output.
            seam_kernel(*refs[:7], *refs[8:])

    new_res, post_mix, comb_mix, layer2d = pl.pallas_call(
        kernel,
        grid=(padded_tokens // tb,),
        in_specs=[
            pl.BlockSpec((tb, hidden_size), lambda i: (i, 0)),
            pl.BlockSpec((tb, hc_hidden), lambda i: (i, 0)),
            pl.BlockSpec((tb, hc_mult), lambda i: (i, 0)),
            pl.BlockSpec((tb, hc_mult * hc_mult), lambda i: (i, 0)),
            pl.BlockSpec(fn_stack.shape, lambda i: (0, 0)),
            pl.BlockSpec(utils.GATE_TABLE_SHAPE, lambda i: (0, 0)),
            pl.BlockSpec((1, hidden_size), lambda i: (0, 0)),
        ]
        + [pl.BlockSpec(memory_space=pl.ANY)] * len(aliased),
        out_specs=[
            pl.BlockSpec((tb, hc_hidden), lambda i: (i, 0)),
            pl.BlockSpec((tb, hc_mult), lambda i: (i, 0)),
            pl.BlockSpec((tb, hc_mult * hc_mult), lambda i: (i, 0)),
            pl.BlockSpec((tb, hidden_size), lambda i: (i + layer_block, 0)),
        ],
        out_shape=[
            _out_shape((padded_tokens, hc_hidden), jnp.bfloat16, streams_in_hbm),
            _out_shape((padded_tokens, hc_mult), jnp.float32, streams_in_hbm),
            _out_shape((padded_tokens, hc_mult * hc_mult), jnp.float32, streams_in_hbm),
            jax.ShapeDtypeStruct((layer_tokens, hidden_size), jnp.bfloat16),
        ],
        input_output_aliases={7: 3} if aliased else {},
        compiler_params=compiler_params,
        cost_estimate=cost_estimate,
    )(
        *(
            pltpu.with_memory_space_constraint(a, pltpu.HBM) if operands_in_hbm else a
            for a in (x2d, res2d, post2d, comb2d, fn_stack, gate_table, norm_weight)
        ),
        *aliased,
    )

    new_res, post_mix, comb_mix = utils.trim_to(num_tokens, new_res, post_mix, comb_mix)
    if layer_out_tokens is None:
        (layer2d,) = utils.trim_to(num_tokens, layer2d)
    return new_res, post_mix, comb_mix, layer2d


def mhc_fused_post_pre_gated(
    x: jax.Array,
    residual: jax.Array,
    post_layer_mix: jax.Array,
    comb_res_mix: jax.Array,
    fn_stack: jax.Array,
    gate_table: jax.Array,
    norm_weight: jax.Array,
    rms_eps: float,
    hc_pre_eps: float,
    hc_sinkhorn_eps: float,
    hc_post_mult_value: float,
    sinkhorn_repeat: int,
    norm_eps: float,
    *,
    token_block_size: int = 256,
    vmem_limit_bytes: int = DEFAULT_VMEM_LIMIT_BYTES,
    layer_out: jax.Array | None = None,
    layer_out_tokens: int | None = None,
    layer_out_offset: int = 0,
    operands_in_hbm: bool = False,
    streams_in_hbm: bool = False,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """``mhc_fused_post_pre`` with prepared weights, its layer input
    RMS-normalized by ``norm_weight`` (hidden_size,), all in one kernel.
    Returns (residual_cur, post_mix_cur, comb_mix_cur, normed_layer_input);
    ``layer_out*`` and the ``*_in_hbm`` flags as in ``fused_post_pre_gated``
    (with token-major inputs).
    """
    outer_shape = residual.shape[:-2]
    hc_mult, hidden_size = residual.shape[-2:]

    x2d = x.reshape(-1, hidden_size)
    new_res2d, post_mix, comb_mix, layer2d = fused_post_pre_gated(
        x2d if x2d.dtype in GATED_X_DTYPES else x2d.astype(jnp.bfloat16),
        residual.reshape(-1, hc_mult * hidden_size),
        post_layer_mix.reshape(-1, hc_mult),
        comb_res_mix.reshape(-1, hc_mult * hc_mult),
        fn_stack,
        gate_table,
        norm_weight.reshape(1, hidden_size).astype(jnp.float32),
        rms_eps,
        hc_pre_eps,
        hc_sinkhorn_eps,
        hc_post_mult_value,
        sinkhorn_repeat,
        norm_eps,
        token_block_size=token_block_size,
        vmem_limit_bytes=vmem_limit_bytes,
        layer_out=layer_out,
        layer_out_tokens=layer_out_tokens,
        layer_out_offset=layer_out_offset,
        operands_in_hbm=operands_in_hbm,
        streams_in_hbm=streams_in_hbm,
    )
    return (
        new_res2d.reshape(*outer_shape, hc_mult, hidden_size),
        post_mix.reshape(*outer_shape, hc_mult, 1),
        comb_mix.reshape(*outer_shape, hc_mult, hc_mult),
        layer2d
        if layer_out_tokens is not None
        else layer2d.reshape(*outer_shape, hidden_size),
    )
