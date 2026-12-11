# SPDX-License-Identifier: Apache-2.0
"""MKB drafter stage 2: the DSpark draft attention over the cached window (`cp_draft_attention.attend_pages`).

The served call is a pallas_call with grid=(num_reqs,): one grid step per request, the pages and query rows of the
next nbuf - 1 requests prefetched across steps (pl.when chains on program_id / num_programs), the lse row written
through a (1, 1, Q*H) VMEM block per step. As a stage the same per-step code (`cpd.attend_pages_step`) runs in a
fori_loop over the requests (`cpd.attend_pages_loop_body`): the same DMAs in the same order, the same math per
request, the lse row r written into the whole [R, 1, Q*H] lse ref; every started copy is waited for inside the loop,
so the DMA semaphores end at 0. No barrier, no remote DMA, no collective id.

Operands (as the served call): 5 SMEM scalars (pages i32[R*L], blocks i32[R*L], cache_lens i32[R], q_lens i32[R],
q_starts i32[R]; layer-invariant: one set serves the 5 draft layers), q [T, H, D] (HBM), the layer's draft KV cache
(HBM); outputs out [T, H, D] (HBM; rows no request owns stay undefined) and lse [R, 1, Q*H] f32 (VMEM in the body).
"""

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.experimental.mkb import stage
from vllm_torchtpu.layers.adapter import cp_draft_attention as cpd


def attend_parts(q: jax.Array, kv_cache: jax.Array, pages: jax.Array, blocks: jax.Array, cache_lens: jax.Array,
                 q_lens: jax.Array, q_starts: jax.Array, *, max_query_len: int, dcp: int, head_ranks: int,
                 sliding_window: int, sm_scale: float, k_scale: float | None = None, v_scale: float | None = None,
                 native_lse: bool = True, opt: frozenset = frozenset()) -> dict:
    """`attend_pages(parts=True)`: dict(kern, scalars (5), scratch, out_shape (out, lse [R, 1, Q*H]), vmem_bytes,
    native_lse, lse_shape). Arguments as `attend_pages` (pages / blocks / cache_lens / q_lens from
    `cp_draft_attention._window_pages`, q_starts = cu_q_lens[:-1]); the served draft path takes the native lse."""
    return cpd.attend_pages(q, kv_cache, pages, blocks, cache_lens, q_lens, q_starts, max_query_len=max_query_len,
                            dcp=dcp, head_ranks=head_ranks, sliding_window=sliding_window, sm_scale=sm_scale,
                            k_scale=k_scale, v_scale=v_scale, native_lse=native_lse, opt=opt, parts=True)


def attend_run(parts: dict, scalar_refs, q_ref, kv_ref, out_ref, lse_ref, *, bufs=None):
    """Inside a parent: the draft attention of one layer. scalar_refs: the 5 SMEM scalars; q_ref / kv_ref / out_ref:
    HBM refs (kv may be a stacked slice); lse_ref: a VMEM [R, 1, Q*H] f32 ref, or stage.ToVmem(ref) when the parent
    holds it elsewhere. bufs: parent-level stage.shapes(...) buffers instead of pl.run_scoped."""
    stage.run(parts["kern"], [q_ref, kv_ref], [out_ref, lse_ref], parts["scratch"], lead=tuple(scalar_refs),
              bufs=bufs)


def attend_standalone(parts: dict, q: jax.Array, kv_cache: jax.Array, *, interpret: bool = False,
                      check_sems: bool = False):
    """A gridless parent around the stage (tests, AOT): returns (out [T, H, D], lse) with lse as `attend_pages`
    returns it (native [R, 1, Q*H] or [R, Q, H]). check_sems: also return the body's DMA semaphore values at exit
    (i32[n], read after the loop; must be 0) - parent-level scratch, interpret mode."""
    out_s, lse_s = parts["out_shape"]
    anyspec = pl.BlockSpec(memory_space=pl.ANY)
    vmem = pl.BlockSpec(memory_space=pltpu.VMEM)
    # stage.run's buffers for these operands (none staged: its DMA((1,)) + the body's scratch), at parent level so
    # the semaphores can be read after the stage.
    bshapes = stage.shapes([None, None], [None, None], parts["scratch"]) if check_sems else []
    sems = [i for i, s in enumerate(bshapes) if str(s.memory_space) == "semaphore_mem"]
    n_sem = sum(bshapes[i].shape[0] for i in sems)

    def parent(*refs):
        scalars, (q_ref, kv_ref), outs = refs[:5], refs[5:7], refs[7:]
        out_ref, lse_ref = outs[0], outs[1]
        bufs = outs[2 + check_sems:] if check_sems else None
        attend_run(parts, scalars, q_ref, kv_ref, out_ref, lse_ref, bufs=bufs)
        if check_sems:
            k = 0
            for i in sems:
                for j in range(bufs[i].shape[0]):
                    outs[2][k] = pl.semaphore_read(bufs[i].at[j])
                    k += 1

    out_specs = [anyspec, vmem]
    out_shape = [out_s, lse_s]
    if check_sems:
        out_specs.append(pl.BlockSpec(memory_space=pltpu.SMEM))
        out_shape.append(jax.ShapeDtypeStruct((n_sem,), jnp.int32))
    # The served call's interpreter (interpret=True; the InterpretParams one does not take the ref bitcasts).
    res = pl.pallas_call(
        parent,
        grid_spec=pltpu.PrefetchScalarGridSpec(num_scalar_prefetch=5, grid=(1,), in_specs=[anyspec, anyspec],
                                               out_specs=out_specs, scratch_shapes=bshapes),
        out_shape=out_shape,
        compiler_params=pltpu.CompilerParams(dimension_semantics=("arbitrary",),
                                             vmem_limit_bytes=parts["vmem_bytes"] + (8 << 20),
                                             disable_bounds_checks=True, disable_semaphore_checks=True),
        interpret=interpret,
        name="mkb_draft_attend",
    )(*parts["scalars"], q, kv_cache)
    out, lse = res[0], res[1]
    if not parts["native_lse"]:
        lse = lse.reshape(parts["lse_shape"])
    return (out, lse, res[2]) if check_sems else (out, lse)
