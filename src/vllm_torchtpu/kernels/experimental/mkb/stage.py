# SPDX-License-Identifier: Apache-2.0
"""Run a served kernel body inside a parent kernel.

A served decode kernel is a gridless pallas_call: a body plus, per operand / output, a memory space (VMEM blocks
or HBM refs) and a scratch list. stage.run allocates that scratch with pl.run_scoped (so the parent's VMEM peak is
the largest stage, not the sum), copies the operands the body wants in VMEM from wherever the parent holds them,
calls the unmodified body, and copies its VMEM outputs to the parent's destinations. The body computes on the same
tiles in the same order as the served call, so a stage is bitwise to the served kernel by construction.

Operand / output entries: a ref the body can use as is (already in the memory space it expects), or ToVmem(ref)
= the body expects VMEM, the parent holds it elsewhere (HBM, a stacked-weight slice ref.at[l], ...)."""

import dataclasses
import os

import jax

from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


@dataclasses.dataclass(frozen=True)
class ToVmem:
    ref: object


@dataclasses.dataclass(frozen=True)
class Given:
    """A scratch entry the parent already holds (e.g. persistent across a loop): run() passes the ref as is instead
    of allocating it in its scoped region."""
    ref: object


def _vmem_like(ref):
    return pltpu.VMEM(tuple(ref.shape), ref.dtype)


def shapes(operands, outputs, scratch):
    """The buffers run() allocates for these operands / outputs / scratch, in its order."""
    ins = [o for o in operands if isinstance(o, ToVmem)]
    outs = [o for o in outputs if isinstance(o, ToVmem)]
    return ([_vmem_like(o.ref) for o in ins] + [_vmem_like(o.ref) for o in outs]
            + [pltpu.SemaphoreType.DMA((max(len(ins) + len(outs), 1),))] + [x for x in scratch if not isinstance(x, Given)])


def run(kern, operands, outputs, scratch, *, lead=(), bufs=None, scope=None):
    """kern(*lead, *operands, *outputs, *scratch). lead: leading refs passed as is (scalar refs, rank, ...).
    bufs: the parent's own refs for shapes(...) instead of pl.run_scoped (the CPU interpreter loses the grid
    context inside run_scoped, so a body calling pl.program_id needs parent-level scratch there)."""
    ins = [i for i, o in enumerate(operands) if isinstance(o, ToVmem)]
    outs = [i for i, o in enumerate(outputs) if isinstance(o, ToVmem)]

    def body(*bufs):
        in_v, out_v = bufs[:len(ins)], bufs[len(ins):len(ins) + len(outs)]
        sem, scr = bufs[len(ins) + len(outs)], list(bufs[len(ins) + len(outs) + 1:])
        if any(isinstance(x, Given) for x in scratch):  # re-interleave the parent's refs in scratch order
            it = iter(scr)
            scr = [x.ref if isinstance(x, Given) else next(it) for x in scratch]
        sc = None
        if scope and os.environ.get("MKB_KA_SCOPES", "") == "1":  # profiling only: the operand copy-in
            sc = jax.named_scope(scope)
            sc.__enter__()
        cps = [pltpu.make_async_copy(operands[i].ref, v, sem.at[j]) for j, (i, v) in enumerate(zip(ins, in_v))]
        for c in cps:
            c.start()
        for c in cps:
            c.wait()
        if sc is not None:
            sc.__exit__(None, None, None)
        ops, dst = list(operands), list(outputs)
        for i, v in zip(ins, in_v):
            ops[i] = v
        for i, v in zip(outs, out_v):
            dst[i] = v
        kern(*lead, *ops, *dst, *scr)
        cps = [pltpu.make_async_copy(v, outputs[i].ref, sem.at[len(ins) + j]) for j, (i, v) in enumerate(zip(outs, out_v))]
        for c in cps:
            c.start()
        for c in cps:
            c.wait()

    if bufs is not None:
        body(*bufs)
    else:
        pl.run_scoped(body, *shapes(operands, outputs, scratch))
