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
"""``TPU_FUSED_NORM_QKVA``: the MLA decode prologue as one Pallas call.

At decode each MLA layer runs three XLA ops in front of its attention:

    1. the add + RMSNorm of the residual stream (``input_layernorm``),
    2. ``fused_qkv_a_proj``: per-row fp8 quant of the norm output and an
       fp8 x fp8 dot against the replicated ``[6144, 2624]`` fp8 weight
       (16 MB, read whole by every core every layer),
    3. the latent norms: ``q_a_layernorm`` on the 2048 q columns and
       ``kv_a_layernorm`` on the next 512; the 64 rope columns pass through.

This kernel does all three in one call. It starts the weight stream first
(K-major row slabs through a VMEM ring, as ``fp8_skinny``'s ``k`` split) and
computes the add + RMSNorm and the activation quant while the first slabs are
in flight; the latent norms run on the f32 accumulators after the last slab.
The norm output and the new residual go back to HBM by DMA under the stream.

Numerics, step for step today's ops (``vllm/ir/ops/layernorm.py`` and
``quantized_matmul.util``):

    s        = f32(x) + f32(residual)          residual' = bf16(s)
    y        = bf16(bf16(s * rsqrt(mean(s^2) + eps)) * w_ln)
    scale    = f32(max|y|) / fp8_max;  0 -> 1  x_q = fp8(clip(f32(y) / scale))
    qkv      = bf16((dot(x_q, W) * scale) * w_scale)
    q_c      = rms_norm(qkv[:, :2048], w_qa),  kv_c = rms_norm(qkv[:, 2048:2560], w_kva)
    k_pe     = qkv[:, 2560:2624]

The one deliberate difference is the dot: x_q is held as bf16 (every e4m3
value is exact in bf16) and fed to a bf16 x fp8 MXU dot with f32
accumulation, one 1024-row slab at a time, as ``fp8_skinny`` does. XLA's fp8 x
fp8 dot accumulates below f32 precision on TPU, so ``qkv`` (and the norms of
it) can differ from today's in the last bf16 ulp, closer to the exact product.
Free elsewhere: the f32 summation order of the three mean squares.
"""

from __future__ import annotations

import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

# Rows of the decode programs this serves (4, 8, 16, 32, 48, 64, 80, 96, 112..256).
MAX_ROWS = 256
# K-slab rows and ring depth: fp8_skinny's measured config for this weight
# ((6144, 2688) -> ("k", 1024, 3)).
TILE_K = 1024
NBUF = 3
NBUF_FULL = 6
# Rows per slice of the add + RMSNorm prologue: one bf16 vreg's sublanes.
NORM_ROWS = 16
Q_SCALE_LANES = 128


def supports(
    rows: int, hidden: int, n_out: int, q_rank: int, kv_rank: int, rope: int
) -> bool:
    return (
        0 < rows <= MAX_ROWS
        and hidden % TILE_K == 0
        and n_out == q_rank + kv_rank + rope
        and q_rank % 128 == 0
        and kv_rank % 128 == 0
        and 0 < rope <= 128
    )


def _rms(v, w, eps, dtype):
    """``ir.ops.rms_norm`` on an f32 array of bf16 values: the f32 mean of
    squares, the normalized value rounded to ``dtype``, times the weight,
    rounded again (a bf16 x bf16 product is exact in f32)."""
    var = jnp.mean(v * v, axis=-1, keepdims=True)
    normed = (v * jax.lax.rsqrt(var + eps)).astype(dtype)
    return (normed.astype(jnp.float32) * w.astype(jnp.float32)).astype(dtype)


def _quant_rows(v, q_max, q_dtype):
    """``quantize_tensor``'s per-row quant of the bf16 values ``v`` (f32):
    scale = max|v| / fp8_max, 0 -> 1; v_q = fp8(clip(v / scale))."""
    scale = jnp.max(jnp.abs(v), axis=-1, keepdims=True) / jnp.float32(q_max)
    scale = jnp.where(scale == 0, jnp.float32(1.0), scale)
    return jnp.clip(v / scale, -q_max, q_max).astype(q_dtype), scale


# `w_resident` (TPU_GLMMK_S5A_PREFETCH_QKVA): the first S weight slabs come
# from a VMEM-resident input instead of the HBM stream, as the `w_resident` form
# of quantized_matmul/fp8_oproj_all_reduce.py. `w_resident` is [S, n_out, t] in
# the weight's dtype: slab j == _n_major(w_q)[:, j*t:(j+1)*t], exactly what
# w_copy(j) puts in ring slot j % nbuf. Slabs j < S are read from it (no DMA, no
# wait); slabs j >= S stream as before. Same slab order, dots, f32 accumulators,
# dtypes, nbuf and ring scratch. With w_resident None every branch is
# Python-level, so the traced program is unchanged.
# Trace-time record of the last w_resident decision (Python only).
LAST_RESIDENT_PLAN: dict = {}


def _kernel(
    *all_refs,
    eps,
    q_eps,
    kv_eps,
    q_rank,
    kv_rank,
    rope,
    t,
    nbuf,
    q_max,
    emit_q8,
    emit_y=True,
    emit_qc=True,
    qs_cols=1,
    rw=0,
):
    x_hbm, r_hbm, lnw_ref, ws_ref, qaw_ref, kvaw_ref, w_hbm = all_refs[:7]
    idx = 7
    if rw:
        # w_resident: the VMEM-resident slabs [rw, n_out, t] follow the weight.
        w_res = all_refs[idx]
        idx += 1
    else:
        w_res = None
    if emit_y:
        y_hbm = all_refs[idx]
        idx += 1
    else:
        y_hbm = None
    ro_hbm = all_refs[idx]
    idx += 1
    if emit_qc:
        qc_ref = all_refs[idx]
        idx += 1
    else:
        qc_ref = None
    kvc_ref, kpe_ref = all_refs[idx : idx + 2]
    idx += 2
    if emit_q8:
        q8_ref, qs_ref = all_refs[idx : idx + 2]
        idx += 2
    else:
        q8_ref, qs_ref = None, None
    (x_v, r_v, xq_v, xs_v, wbuf, acc_q, acc_kv, acc_pe, io_sem, w_sem) = all_refs[idx:]
    rows, hidden = x_v.shape
    n_tiles = hidden // t
    dtype = x_v.dtype

    # The activations first (small), then the weight ring: both in flight
    # before any compute.
    x_in = pltpu.make_async_copy(x_hbm, x_v, io_sem.at[0])
    r_in = pltpu.make_async_copy(r_hbm, r_v, io_sem.at[1])
    x_in.start()
    r_in.start()

    # The weight as XLA stores the canonical [hidden, n] parameter: N-major
    # ([n, hidden] row-major), so a K-slab is a column block of it.
    def w_copy(j):
        return pltpu.make_async_copy(
            w_hbm.at[:, pl.ds(j * t, t)], wbuf.at[j % nbuf], w_sem.at[j % nbuf]
        )

    for j in range(min(nbuf, n_tiles)):
        if j < rw:
            continue  # w_resident: slab j is VMEM-resident, no DMA.
        w_copy(j).start()

    x_in.wait()
    r_in.wait()

    # Add + RMSNorm + per-row fp8 quant, one row slice at a time, under the
    # first weight slabs. y and the new residual overwrite x and r in place
    # (each slice reads its rows before it writes them).
    slice_rows = min(rows, NORM_ROWS)
    lnw = lnw_ref[...]
    for start in range(0, rows, slice_rows):
        n = min(slice_rows, rows - start)
        sl = pl.ds(start, n)
        s = x_v[sl, :].astype(jnp.float32) + r_v[sl, :].astype(jnp.float32)
        r_v[sl, :] = s.astype(dtype)
        y = _rms(s, lnw, eps, dtype)
        if emit_y:
            x_v[sl, :] = y
        x_q, scale = _quant_rows(y.astype(jnp.float32), q_max, wbuf.dtype)
        xs_v[sl, :] = scale
        xq_v[sl, :] = x_q.astype(xq_v.dtype)

    if emit_y:
        assert y_hbm is not None
        y_out = pltpu.make_async_copy(x_v, y_hbm, io_sem.at[0])
        y_out.start()
    else:
        y_out = None
    r_out = pltpu.make_async_copy(r_v, ro_hbm, io_sem.at[1])
    r_out.start()

    # The weight stream: each slab's three column blocks (q, kv, rope) into
    # their own f32 accumulators, so every later slice is lane-aligned.
    dn = (((1,), (1,)), ((), ()))
    kv_end = q_rank + kv_rank
    for j in range(n_tiles):
        if j < rw:
            # w_resident: slab j from the resident input; same [n_out, t] tile.
            assert w_res is not None  # rw > 0 only with the resident input
            wsrc, slot = w_res, j
        else:
            w_copy(j).wait()
            wsrc, slot = wbuf, j % nbuf
        xt = xq_v[:, pl.ds(j * t, t)]
        parts = (
            (acc_q, wsrc[slot, pl.ds(0, q_rank), :]),
            (acc_kv, wsrc[slot, pl.ds(q_rank, kv_rank), :]),
            (acc_pe, wsrc[slot, pl.ds(kv_end, rope), :]),
        )
        for acc, w in parts:
            p = jax.lax.dot_general(xt, w, dn, preferred_element_type=jnp.float32)
            if j == 0:
                acc[...] = p
            else:
                acc[...] += p
        # A refill whose slab is resident is skipped (rw 0: never).
        if j + nbuf < n_tiles and j + nbuf >= rw:
            w_copy(j + nbuf).start()

    # Dequant + latent norms in 16-row slices (bit-for-bit identical per row,
    # eliminates 192-VREG live range / spill at M=64..256).
    ws_q = ws_ref[:, pl.ds(0, q_rank)]
    ws_kv = ws_ref[:, pl.ds(q_rank, kv_rank)]
    ws_pe = ws_ref[:, pl.ds(kv_end, rope)]
    qaw = qaw_ref[...]
    kvaw = kvaw_ref[...]
    for start in range(0, rows, slice_rows):
        n = min(slice_rows, rows - start)
        sl = pl.ds(start, n)
        xs_s = xs_v[sl, :]
        q = (acc_q[sl, :] * xs_s * ws_q).astype(dtype)
        kv = (acc_kv[sl, :] * xs_s * ws_kv).astype(dtype)
        pe = (acc_pe[sl, :] * xs_s * ws_pe).astype(dtype)
        q_c = _rms(q.astype(jnp.float32), qaw, q_eps, dtype)
        if qc_ref is not None:
            qc_ref[sl, :] = q_c
        if q8_ref is not None:
            assert qs_ref is not None
            q8, q_scale = _quant_rows(q_c.astype(jnp.float32), q_max, q8_ref.dtype)
            q8_ref[sl, :] = q8
            qs_ref[sl, :] = (
                jnp.broadcast_to(q_scale, (n, qs_cols)) if qs_cols > 1 else q_scale
            )
        kvc_ref[sl, :] = _rms(kv.astype(jnp.float32), kvaw, kv_eps, dtype)
        kpe_ref[sl, :] = pe

    if y_out is not None:
        y_out.wait()
    r_out.wait()


@functools.cache
def _build(
    rows,
    hidden,
    n_out,
    dtype,
    w_dtype,
    eps,
    q_eps,
    kv_eps,
    q_rank,
    kv_rank,
    rope,
    t,
    nbuf,
    emit_q8,
    emit_y=True,
    emit_qc=True,
    qs_cols=1,
    interpret=False,
    rw=0,
):
    if hidden % t or t % 128:
        raise ValueError(f"slab rows {t} must divide hidden {hidden} in lane multiples")
    nbuf = max(1, min(nbuf, hidden // t))
    q_max = float(jnp.finfo(w_dtype).max)
    any_spec = pl.BlockSpec(memory_space=pl.ANY)

    def row_block(width):
        return pl.BlockSpec((1, width), lambda i: (0, 0))

    def out_block(width):
        return pl.BlockSpec((rows, width), lambda i: (0, 0))

    act_bytes = rows * hidden * jnp.dtype(dtype).itemsize
    ring_bytes = nbuf * t * (-(-n_out // 128) * 128)
    vmem = 3 * act_bytes + ring_bytes + rows * (n_out + 384) * 4 * 2
    vmem_limit = min(64 * 1024 * 1024, max(32 * 1024 * 1024, 2 * vmem))
    if rw:
        # The rw resident slabs are a VMEM operand of this call (rw x t x n_out
        # lane-padded, 2,752,512 B each at GLM-5.2's [2624, 1024]) on top of the
        # unchanged ring: the plain estimate plus the slabs plus 8 MiB of
        # headroom, never below the plain limit.
        rw_bytes = rw * t * (-(-n_out // 128) * 128)
        vmem_limit = min(
            64 * 1024 * 1024, max(vmem_limit, vmem + rw_bytes + 8 * 1024 * 1024)
        )
    kern = functools.partial(
        _kernel,
        eps=eps,
        q_eps=q_eps,
        kv_eps=kv_eps,
        q_rank=q_rank,
        kv_rank=kv_rank,
        rope=rope,
        t=t,
        nbuf=nbuf,
        q_max=q_max,
        emit_q8=emit_q8,
        emit_y=emit_y,
        emit_qc=emit_qc,
        qs_cols=qs_cols,
        **({"rw": rw} if rw else {}),
    )
    # w_resident: the resident slabs' in-spec (VMEM, whole array), rw > 0 only.
    rw_spec = [pl.BlockSpec(memory_space=pltpu.VMEM)] if rw else []
    y_spec = [any_spec] if emit_y else []
    y_shape = [jax.ShapeDtypeStruct((rows, hidden), dtype)] if emit_y else []
    qc_spec = [out_block(q_rank)] if emit_qc else []
    qc_shape = [jax.ShapeDtypeStruct((rows, q_rank), dtype)] if emit_qc else []
    q8_specs = [out_block(q_rank), out_block(qs_cols)] if emit_q8 else []
    q8_shapes = (
        [
            jax.ShapeDtypeStruct((rows, q_rank), w_dtype),
            jax.ShapeDtypeStruct((rows, qs_cols), jnp.float32),
        ]
        if emit_q8
        else []
    )
    return pl.pallas_call(
        kern,
        grid=(1,),
        in_specs=[
            any_spec,  # x
            any_spec,  # residual
            row_block(hidden),  # input_layernorm weight
            row_block(n_out),  # per-channel weight scale
            row_block(q_rank),  # q_a_layernorm weight
            row_block(kv_rank),  # kv_a_layernorm weight
            any_spec,  # fp8 weight [hidden, n_out], streamed
            *rw_spec,  # resident slabs [rw, n_out, t] (rw > 0)
        ],
        out_specs=[
            *y_spec,  # y (when emit_y)
            any_spec,  # new residual
            *qc_spec,  # q_c (when emit_qc)
            out_block(kv_rank),
            out_block(rope),
            *q8_specs,
        ],
        out_shape=[
            *y_shape,
            jax.ShapeDtypeStruct((rows, hidden), dtype),
            *qc_shape,
            jax.ShapeDtypeStruct((rows, kv_rank), dtype),
            jax.ShapeDtypeStruct((rows, rope), dtype),
            *q8_shapes,
        ],
        scratch_shapes=[
            pltpu.VMEM((rows, hidden), dtype),  # x, then y
            pltpu.VMEM((rows, hidden), dtype),  # residual, then the new one
            pltpu.VMEM((rows, hidden), jnp.bfloat16),  # x_q held as bf16
            pltpu.VMEM((rows, 1), jnp.float32),  # x scale
            pltpu.VMEM((nbuf, n_out, t), w_dtype),  # weight ring, N-major slabs
            pltpu.VMEM((rows, q_rank), jnp.float32),
            pltpu.VMEM((rows, kv_rank), jnp.float32),
            pltpu.VMEM((rows, rope), jnp.float32),
            pltpu.SemaphoreType.DMA((2,)),
            pltpu.SemaphoreType.DMA((nbuf,)),
        ],
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary",),
            vmem_limit_bytes=int(vmem_limit),
        ),
        name=f"fused_norm_qkva_m{rows}_k{hidden}_n{n_out}_t{t}_b{nbuf}"
        f"{'_q8' if emit_q8 else ''}{'' if emit_y else '_noy'}"
        f"{'' if emit_qc else '_noqc'}{f'_qs{qs_cols}' if qs_cols > 1 else ''}"
        f"{f'_rw{rw}' if rw else ''}",
        interpret=pltpu.InterpretParams() if interpret else False,
    )


@functools.partial(jax.jit, static_argnums=(0,))
def _call_hbm_pinned(call, x, residual, ln_w, w_s, qa_w, kva_w, w_q):
    # As fp8_skinny `hbm_pin`: the in_spec's ANY only types the ref; XLA's
    # memory-space assignment reads the operand's aval, and without this it may
    # stage the 16 MB weight into VMEM with a copy ahead of the call.
    w_q = pltpu.with_memory_space_constraint(w_q, pltpu.HBM)
    return call(x, residual, ln_w, w_s, qa_w, kva_w, w_q)


def _call_hbm_pinned_rw(call, x, residual, ln_w, w_s, qa_w, kva_w, w_q, w_res):
    # w_resident: the weight is pinned to HBM as above; the resident slabs are
    # the producer call's VMEM output, left where they are.
    w_q = pltpu.with_memory_space_constraint(w_q, pltpu.HBM)
    return call(x, residual, ln_w, w_s, qa_w, kva_w, w_q, w_res)


def _n_major(w_q: jax.Array) -> jax.Array:
    """[hidden, n] -> [n, hidden]: the canonical parameter is stored N-major
    (layout {0,1}), so this transpose is a bitcast, where handing the kernel
    the [hidden, n] row-major operand made XLA transpose the 16 MB weight
    before every call (37.4 us at decode-b1)."""
    return w_q.T


def fused_norm_qkva(
    x: jax.Array,
    residual: jax.Array,
    ln_w: jax.Array,
    w_q: jax.Array,
    w_s: jax.Array,
    qa_w: jax.Array,
    kva_w: jax.Array,
    *,
    eps: float,
    q_eps: float,
    kv_eps: float,
    q_rank: int,
    kv_rank: int,
    emit_q8: bool = False,
    emit_y: bool = True,
    emit_qc: bool = True,
    q_scale_lanes: bool = False,
    hbm_pin: bool = True,
    interpret: bool = False,
    w_resident: jax.Array | None = None,
):
    """Returns ``(y, new_residual, q_c, kv_c_normed, k_pe)``, then with
    ``emit_q8`` ``(q_c_fp8 [rows, q_rank], q_c_scale f32 [rows, 1|128])``, bit for
    bit ``quantize_tensor(q_c, fp8)`` (q_b_proj's prequantized input). When
    ``emit_qc=False``, ``q_c`` is ``None`` in the returned tuple (no HBM write).

    ``w_resident`` [S, n_out, tile_k] (w_q's dtype, VMEM), slab j
    == ``_n_major(w_q)[:, j*tile_k:(j+1)*tile_k]``, supplies weight slabs
    0..S-1; slabs S.. stream from HBM. Same outputs. A shape / dtype / tile
    mismatch never raises: the resident input is ignored (S 0, every slab
    streams) and ``LAST_RESIDENT_PLAN`` records why. None: no resident slabs.
    """
    rows, hidden = x.shape
    n_out = w_q.shape[1]
    rope = n_out - q_rank - kv_rank
    if not supports(rows, hidden, n_out, q_rank, kv_rank, rope):
        raise ValueError(f"{x.shape=} {w_q.shape=} {q_rank=} {kv_rank=}")
    if w_q.shape[0] != hidden or residual.shape != x.shape:
        raise ValueError(f"{x.shape=} {residual.shape=} {w_q.shape=}")
    tile_k = TILE_K
    nbuf = min(NBUF_FULL, hidden // tile_k) if rows <= 128 else NBUF
    qs_cols = Q_SCALE_LANES if (emit_q8 and q_scale_lanes) else 1
    # w_resident: S (static, from the resident input's shape), Python only.
    rw = 0
    if w_resident is not None:
        rw_want = int(w_resident.shape[0]) if w_resident.ndim == 3 else -1
        if tuple(w_resident.shape[1:]) != (n_out, tile_k):
            why = f"shape {tuple(w_resident.shape)} != (S, {n_out}, {tile_k})"
        elif w_resident.dtype != w_q.dtype:
            why = f"dtype {w_resident.dtype} != weight dtype {w_q.dtype}"
        elif not 0 < rw_want <= hidden // tile_k:
            why = f"S {rw_want} outside 1..{hidden // tile_k}"
        else:
            rw, why = rw_want, "resident"
        LAST_RESIDENT_PLAN.clear()
        LAST_RESIDENT_PLAN.update(
            path="plain",
            rows=rows,
            rw_requested=rw_want,
            rw=rw,
            nbuf=nbuf,
            tile_k=tile_k,
            reason=why,
        )
    call = _build(
        rows,
        hidden,
        n_out,
        x.dtype,
        w_q.dtype,
        float(eps),
        float(q_eps),
        float(kv_eps),
        q_rank,
        kv_rank,
        rope,
        tile_k,
        nbuf,
        bool(emit_q8),
        bool(emit_y),
        bool(emit_qc),
        qs_cols,
        bool(interpret),
        **({"rw": rw} if rw else {}),
    )
    args = (
        x,
        residual,
        ln_w.reshape(1, hidden),
        w_s.reshape(1, n_out).astype(jnp.float32),
        qa_w.reshape(1, q_rank),
        kva_w.reshape(1, kv_rank),
        _n_major(w_q),
    )
    if rw:
        raw = tuple(
            _call_hbm_pinned_rw(call, *args, w_resident)
            if hbm_pin
            else call(*args, w_resident)
        )
    else:
        raw = tuple(_call_hbm_pinned(call, *args) if hbm_pin else call(*args))
    pos = 0
    y_val = raw[pos] if emit_y else None
    if emit_y:
        pos += 1
    ro_val = raw[pos]
    pos += 1
    qc_val = raw[pos] if emit_qc else None
    if emit_qc:
        pos += 1
    kvc_val, kpe_val = raw[pos], raw[pos + 1]
    pos += 2
    if emit_q8:
        return (y_val, ro_val, qc_val, kvc_val, kpe_val, raw[pos], raw[pos + 1])
    return (y_val, ro_val, qc_val, kvc_val, kpe_val)


def reference(
    x, residual, ln_w, w_q, w_s, qa_w, kva_w, *, eps, q_eps, kv_eps, q_rank, kv_rank
):
    """Today's three ops in JAX (XLA): ``fused_add_rmsnorm.reference``,
    ``xla_quantized_matmul``, the split and ``ir.ops.rms_norm`` twice; then
    q_b_proj's activation quant of q_c (``quantize_tensor``)."""
    from vllm_torchtpu.kernels.fused_add_rmsnorm import reference as add_rms_norm
    from vllm_torchtpu.kernels.quantized_matmul.util import (
        quantize_tensor,
        xla_quantized_matmul,
    )

    def rms_norm(v, w, e):
        f = v.astype(jnp.float32)
        var = jnp.mean(f * f, axis=-1, keepdims=True)
        return ((f * jax.lax.rsqrt(var + e)).astype(w.dtype) * w).astype(v.dtype)

    y, new_res = add_rms_norm(x, residual, ln_w, eps)
    qkv = xla_quantized_matmul(y, w_q, w_s)
    q_c = rms_norm(qkv[:, :q_rank], qa_w, q_eps)
    kv_c = rms_norm(qkv[:, q_rank : q_rank + kv_rank], kva_w, kv_eps)
    k_pe = qkv[:, q_rank + kv_rank :]
    q8, q_scale = quantize_tensor(q_c, w_q.dtype)
    return y, new_res, q_c, kv_c, k_pe, q8, q_scale
