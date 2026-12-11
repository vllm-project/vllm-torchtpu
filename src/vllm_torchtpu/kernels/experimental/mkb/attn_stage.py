# SPDX-License-Identifier: Apache-2.0
"""MKB attention stage: the served fused DCP decode attention body (msa_dcp_fused, OPT rows+mt+pk+rp+et+cs at
c16) run inside a parent kernel under the 1-D TP mesh. The DCP partner of TP rank r is r ^ 1 (dcp rank = r % 2,
the served worker layout TP<r>_DCP<r%2>), so the body's device ids come from a callable axis."""

import functools

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.experimental.mkb import stage
from vllm_torchtpu.models.minimax_m3.kernels import msa_dcp_fused


class dcp_partner:  # noqa: N801
    """Callable axis for msa_dcp_fused: DCP index -> device id of that DCP rank in this rank's pair. The TP rank
    comes from lax.axis_index(tp_axis), or from me_ref (an SMEM ref the parent sets) where the CPU interpreter
    has no mesh axis inside the kernel."""

    def __init__(self, tp_axis):
        self.tp_axis = tp_axis
        self.me_ref = None

    def __call__(self, dcp_index, interpret):
        me = self.me_ref[0] if self.me_ref is not None else lax.axis_index(self.tp_axis)
        dev = me - lax.rem(me, 2) + dcp_index
        return dev if interpret else (dev,)


def _ops(parts, op_refs, out_ref):
    ops = [r if spec.memory_space is pl.ANY or spec.memory_space == pltpu.HBM else stage.ToVmem(r)
           for r, spec in zip(op_refs, parts.in_specs)]
    return ops, [stage.ToVmem(out_ref)]


def run_parts(parts, sp_refs, op_refs, out_ref, bufs=None):
    """In a parent kernel: run a FusedParts body. sp_refs: SMEM scalar refs; op_refs: the remaining operands as
    HBM refs (staged to VMEM where the body wants VMEM); out_ref: HBM destination of the [T, Hl*D] output."""
    ops, outs = _ops(parts, op_refs, out_ref)
    stage.run(parts.kern, ops, outs, parts.scratch, lead=tuple(sp_refs), bufs=bufs)


def fused_standalone(parts, *, me=None, interpret=False):
    """The parts as one gridless parent call (test / AOT harness for the stage machinery). me: this rank's TP
    index i32[1] for the interpreter (parts built with a dcp_partner axis), else None."""
    nsp = parts.num_sp
    anyspec = pl.BlockSpec(memory_space=pl.ANY)
    axis = parts.kern.keywords["axis"]

    nops = len(parts.operands) - nsp
    # Parent-level scratch in the interpreter (see stage.run bufs); the shapes only need the operand avals.
    scoped = not interpret
    bshapes = [] if scoped else stage.shapes(*_ops(parts, [jax.ShapeDtypeStruct(o.shape, o.dtype) for o in
                                                        parts.operands[nsp:]],
                                                   jax.ShapeDtypeStruct(parts.out_shape.shape,
                                                                        parts.out_shape.dtype)), parts.scratch)

    def parent(*refs):
        if me is not None:
            axis.me_ref, refs = refs[0], refs[1:]
        sp, ops, out, bufs = refs[:nsp], refs[nsp:nsp + nops], refs[nsp + nops], refs[nsp + nops + 1:]
        run_parts(parts, sp, ops, out, bufs=None if scoped else bufs)

    # The served call's interpreter (interpret=True; the InterpretParams one does not take its ref bitcasts).
    extra = {"interpret": True} if interpret else {}
    return pl.pallas_call(
        parent, **extra,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=nsp + (me is not None), grid=(1,),
            in_specs=[anyspec] * nops, out_specs=anyspec, scratch_shapes=bshapes),
        out_shape=parts.out_shape,
        compiler_params=pltpu.CompilerParams(collective_id=parts.collective_id,
                                             vmem_limit_bytes=parts.vmem_limit + (8 << 20),
                                             disable_bounds_checks=True),
        name="mkb_attn_stage",
    )(*(() if me is None else (me,)), *parts.operands)
