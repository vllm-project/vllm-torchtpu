# SPDX-License-Identifier: Apache-2.0
"""MKB rotate stage: the decode Hadamard query rotation as a ref-level body for the MKB parent kernel.

Served op (decode, T < 4096, so the K23 Pallas rotation is not taken): msa_fp4.rotate_queries =
``(jnp.dot(x, H_bf16, preferred_element_type=f32) * (1 / 128)).astype(bf16)`` (msa_fp4.py:306-311 via
rotate_keys :243 and _hadamard_dot :65). Two decode call sites per layer:
- index_q rotate: msa_dcp.py:1604, x = index_q bf16 [T, 1, 128] (qk_norm_rope's iq output [T, 128]);
- q rotate before the fused attention: ops/msa.py:1178, x = q bf16 [8, T, 128] (head-major, qk_norm_rope's q).
The body builds H in-kernel (msa_write._hadamard) and runs one 128-deep bf16 MXU pass with f32 accumulation per
[T, 128] slab, as the served XLA dot and the K23 Pallas rotation (_hadamard_kernel) do; x 1/128 is exact and the
cast rounds once, so the stage is bitwise to the XLA op where the dot is (checked on TPU, tests + WS3 exos job).
"""

import dataclasses
import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.experimental.mkb import stage
from vllm_torchtpu.models.minimax_m3.kernels.msa_write import _hadamard

BF16 = jnp.bfloat16


@dataclasses.dataclass(frozen=True)
class RotateParts:
    """rotate_parts(...): kern(x_ref, o_ref) (no scratch, no semaphores, no collectives); in_specs / out_spec are
    VMEM (the parent passes VMEM refs or stage.ToVmem)."""
    kern: object
    in_specs: tuple
    out_spec: object
    out_shape: object
    scratch: tuple
    vmem: int
    collective_id: object = None


def rotate_rows(x, h):
    """Value-level drop-in for layer.rotate_rows: bf16(dot(x, H) f32 * (1/n)) of bf16 rows x [R, n], H bf16
    [n, n] (msa_write._hadamard / msa_dcp_fused._sylvester in-kernel)."""
    n = x.shape[-1]
    return (jnp.dot(x, h, preferred_element_type=jnp.float32) * (1.0 / n)).astype(BF16)


def rotate_body(x_ref, o_ref):
    """Stage body: o = rotate_rows over the last axis of x ([R, n] or [G, R, n], bf16, VMEM), H built in-kernel.
    o may be bf16 or f32 (f32 = the bf16 result widened exactly, e.g. the indexer's f32 q rows)."""
    h = _hadamard(x_ref.shape[-1])
    if len(x_ref.shape) == 2:
        o_ref[...] = rotate_rows(x_ref[...], h).astype(o_ref.dtype)
    else:
        for g in range(x_ref.shape[0]):
            o_ref[g] = rotate_rows(x_ref[g], h).astype(o_ref.dtype)


def rotate_parts(shape, *, out_dtype=BF16):
    """Stage declaration for x bf16 `shape` = [T, 128] (index_q rows) or [8, T, 128] (head-major q)."""
    shape = tuple(int(s) for s in shape)
    assert len(shape) in (2, 3) and shape[-1] == 128, shape
    vmem = pl.BlockSpec(memory_space=pltpu.VMEM)
    out = jax.ShapeDtypeStruct(shape, jnp.dtype(out_dtype))
    rows = 1
    for s in shape[:-1]:
        rows *= s
    nbytes = rows * 128 * (2 + jnp.dtype(out_dtype).itemsize) + 128 * 128 * 2 + 128 * rows * 4  # x, o, H, f32 y
    return RotateParts(kern=rotate_body, in_specs=(vmem,), out_spec=vmem, out_shape=out, scratch=(), vmem=nbytes)


def run_parts(parts, x, o):
    """In a parent kernel: x / o are refs the body uses as is (parent VMEM, e.g. the carried q) or
    stage.ToVmem(hbm_ref)."""
    stage.run(parts.kern, [x], [o], parts.scratch)


def _parent(x_hbm, o_hbm, *, parts):
    stage.run(parts.kern, [stage.ToVmem(x_hbm)], [stage.ToVmem(o_hbm)], parts.scratch)


def rotate_standalone(parts, x, *, interpret=False):
    """The stage as one gridless parent call (HBM in / out, staged through stage.run): test / AOT harness."""
    anyspec = pl.BlockSpec(memory_space=pl.ANY)
    extra = {"interpret": pltpu.InterpretParams()} if interpret else {}
    return pl.pallas_call(
        functools.partial(_parent, parts=parts), **extra,
        in_specs=[anyspec], out_specs=anyspec, out_shape=parts.out_shape,
        compiler_params=pltpu.CompilerParams(vmem_limit_bytes=parts.vmem + (8 << 20)),
        name="mkb_rotate_stage",
    )(x)


def served_rotate(x):
    """The served decode op (msa_fp4.rotate_queries below the K23 row threshold), for tests."""
    from vllm_torchtpu.models.minimax_m3.kernels import msa_fp4
    return msa_fp4.rotate_queries(x)
