# SPDX-License-Identifier: Apache-2.0
"""F1 draft stage building blocks (levers/poststep/FOLD_PLAN.md section 4 F1): Pallas versions of the DSpark draft
step's XLA math, each meant to be bitwise to the served op on TPU, so the whole draft step can run as one
pallas_call with a continuous weight stream.

This module holds the standalone probe calls (one pallas_call per piece). post_c16 swaps them in piece by piece
(cases post_c16_dpk_<piece>) and mb --pairs compares the draft logits / tokens with the XLA draft (post_c16_draft).
The CPU interpreter only checks the composition; bits are a TPU question.

Pieces (names used by post_c16 `pk`):
  mm    whole-K bf16 GEMM per N tile (f32 acc, bf16 out): qkv / o / gate_up / down
  lmh   the draft lm_head (x @ w.T, w [vs, h]) as whole-K tiles of w rows
  norm  Gemma RMSNorm (f32, hoisted weight) and the fused residual add + norm
  qkn   per-head q / k norms
  rope  partial NeoX rope (first rope_dim dims)
  act   SwiGLU-OAI with clamp (ref_act ops) / act16 (act_bf16 op-by-op rounding)
"""

import functools

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

F32, BF16 = jnp.float32, jnp.bfloat16
VMEM_LIMIT = 100 * 1024 * 1024


def _params():
    return pltpu.CompilerParams(vmem_limit_bytes=VMEM_LIMIT)


# ---- whole-K GEMM ----

def _dot_body(x_ref, w_ref, o_ref, *, trans):
    x = x_ref[...]
    if trans:
        y = lax.dot_general(x, w_ref[...], (((1,), (1,)), ((), ())), preferred_element_type=F32)
    else:
        y = jnp.dot(x, w_ref[...], preferred_element_type=F32)
    o_ref[...] = y.astype(o_ref.dtype)


def dot_wk(x, w, *, tn, trans=False, interpret=False):
    """x [t, K] bf16 @ w [K, N] (trans: w [N, K], x @ w.T) -> [t, N] bf16; each N tile is one whole-K dot."""
    t, k = x.shape
    n = w.shape[0] if trans else w.shape[1]
    tn = min(tn, n)
    if trans:
        wspec = pl.BlockSpec((tn, k), lambda j: (j, 0))
    else:
        wspec = pl.BlockSpec((k, tn), lambda j: (0, j))
    return pl.pallas_call(
        functools.partial(_dot_body, trans=trans),
        out_shape=jax.ShapeDtypeStruct((t, n), x.dtype),
        grid=(pl.cdiv(n, tn),),
        in_specs=[pl.BlockSpec((t, k), lambda j: (0, 0)), wspec],
        out_specs=pl.BlockSpec((t, tn), lambda j: (0, j)),
        compiler_params=_params(), interpret=interpret,
        name=f"ds_dot_wk-t{t}-k{k}-n{n}-tn{tn}{'-T' if trans else ''}",
    )(x, w)


# ---- norms ----

def _norm_body(x_ref, w_ref, o_ref, *, eps):
    xf = x_ref[...].astype(F32)
    o_ref[...] = (xf * lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + eps) * w_ref[...]).astype(o_ref.dtype)


def gnorm(x, w, *, eps, interpret=False):
    """Gemma RMSNorm over the last dim (hoisted f32 weight w [D]); x [..., D] (leading dims flattened to rows)."""
    shp = x.shape
    x2 = x.reshape(-1, shp[-1])
    vm = pl.BlockSpec(memory_space=pltpu.VMEM)
    out = pl.pallas_call(
        functools.partial(_norm_body, eps=float(eps)),
        out_shape=jax.ShapeDtypeStruct(x2.shape, x.dtype), in_specs=[vm, vm], out_specs=vm,
        compiler_params=_params(), interpret=interpret, name=f"ds_norm-r{x2.shape[0]}-d{shp[-1]}",
    )(x2, w.reshape(1, -1).astype(F32))
    return out.reshape(shp)


def _add_norm_body(xa_ref, res_ref, w_ref, o_ref, r_ref, *, eps):
    r = (xa_ref[...].astype(F32) + res_ref[...].astype(F32)).astype(r_ref.dtype)
    r_ref[...] = r
    rf = r.astype(F32)
    o_ref[...] = (rf * lax.rsqrt(jnp.mean(rf * rf, axis=-1, keepdims=True) + eps) * w_ref[...]).astype(o_ref.dtype)


def add_norm(xa, res, w, *, eps, interpret=False):
    """(gemma_norm(bf16(xa + res)), bf16(xa + res))."""
    vm = pl.BlockSpec(memory_space=pltpu.VMEM)
    sd = jax.ShapeDtypeStruct(xa.shape, xa.dtype)
    return pl.pallas_call(
        functools.partial(_add_norm_body, eps=float(eps)),
        out_shape=(sd, sd), in_specs=[vm, vm, vm], out_specs=(vm, vm),
        compiler_params=_params(), interpret=interpret, name=f"ds_add_norm-r{xa.shape[0]}",
    )(xa, res, w.reshape(1, -1).astype(F32))


# ---- rope ----

def _rope_body(x_ref, c_ref, s_ref, o_ref, *, rd):
    x = x_ref[...]
    xf = x.astype(F32)
    half = rd // 2
    lane = lax.broadcasted_iota(jnp.int32, xf.shape, 1)
    # partner: lanes [0, half) take x[lane + half], lanes [half, rd) take x[lane - half]
    fwd = pltpu.roll(xf, xf.shape[1] - half, 1)     # fwd[l] = x[l + half]
    bwd = pltpu.roll(xf, half, 1)                    # bwd[l] = x[l - half]
    c, s = c_ref[...].astype(F32), s_ref[...].astype(F32)
    lo = xf * c - fwd * s                            # x1 cos - x2 sin
    hi = xf * c + bwd * s                            # x2 cos + x1 sin (x2 = this lane, x1 = bwd)
    out = jnp.where(lane < half, lo, hi).astype(x.dtype)
    o_ref[...] = jnp.where(lane < rd, out, x)


def rope(x, cs, *, interpret=False):
    """post_c16.rope: x [T, H, D], cs [T, rd] (cos | sin) bf16."""
    t, h, d = x.shape
    rd = cs.shape[-1]
    half = rd // 2
    x2 = x.reshape(t * h, d)
    pad = lambda a: jnp.pad(a, ((0, 0), (0, d - a.shape[1])))
    cos = jnp.repeat(pad(jnp.concatenate([cs[:, :half], cs[:, :half]], 1)), h, axis=0)
    sin = jnp.repeat(pad(jnp.concatenate([cs[:, half:], cs[:, half:]], 1)), h, axis=0)
    vm = pl.BlockSpec(memory_space=pltpu.VMEM)
    out = pl.pallas_call(
        functools.partial(_rope_body, rd=rd),
        out_shape=jax.ShapeDtypeStruct(x2.shape, x.dtype), in_specs=[vm, vm, vm], out_specs=vm,
        compiler_params=_params(), interpret=interpret, name=f"ds_rope-r{t * h}",
    )(x2, cos, sin)
    return out.reshape(t, h, d)


# ---- activation ----

def _act_body(y_ref, o_ref, *, swiglu, op16):
    from vllm_torchtpu.kernels.experimental.mkb import dense_stage
    y = y_ref[...]
    o_ref[...] = (dense_stage.act_bf16(y, *swiglu) if op16 else dense_stage.ref_act(y, *swiglu)).astype(o_ref.dtype)


def act(y, swiglu, *, op16=False, interpret=False):
    t, n2 = y.shape
    vm = pl.BlockSpec(memory_space=pltpu.VMEM)
    return pl.pallas_call(
        functools.partial(_act_body, swiglu=tuple(swiglu), op16=op16),
        out_shape=jax.ShapeDtypeStruct((t, n2 // 2), y.dtype), in_specs=[vm], out_specs=vm,
        compiler_params=_params(), interpret=interpret, name=f"ds_act-r{t}{'-16' if op16 else ''}",
    )(y)
