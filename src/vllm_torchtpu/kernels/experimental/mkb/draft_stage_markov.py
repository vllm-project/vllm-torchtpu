# SPDX-License-Identifier: Apache-2.0
"""MKB drafter stage (S6b): the DSpark greedy Markov chain (markov_argmax, TPU_DSPARK_MARKOV_KERNEL) as a stage.

The served call drafts the K tokens of every request in one gridless pallas_call: the rank's Markov rows (w2p) and
the logits shard (both HBM, DMA'd by the body), the anchor ids, mesh index and vocab start in SMEM, K steps of
bias matvec + argmax + remote-DMA pair exchange with every rank, ids out in SMEM [k, rp]. The stage runs the same
body with the same scratch, so it is bitwise to the served call by construction. The chain is greedy: no RNG or
seed input (the served path only takes it without a confidence head).

Its barrier round (signal / wait every rank once, before the first exchange) runs on a REGULAR semaphore of the
parent (markov_argmax.BARRIER_OVERRIDE), not the call's barrier semaphore, so a parent with other barrier-owning
stages needs no collective id for it and no other stage can consume its signals.
"""

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.collectives import markov_argmax as mk
from vllm_torchtpu.kernels.experimental.mkb import stage


def markov_parts(logits, prev0, w1, w2p, rank, start, *, n: int, vs: int, lanes: bool = False) -> dict:
    """Body, scalars (rank [1], start [1], prev0 [rp]), HBM inputs (logits [k, rp, vp], w1, w2p), out_shape
    (SMEM [k, rp] int32) and scratch of one served markov_argmax call (arguments as markov_argmax, per rank)."""
    return mk.markov_argmax(logits, prev0, w1, w2p, rank, start, n, vs, lanes=lanes, parts=True)


def markov_run(parts, scalar_refs, in_refs, out_ref, barrier):
    """Inside a parent: the K-step chain with its barrier round on `barrier` (a REGULAR semaphore ref of the
    parent, the same scratch address on every rank, owned by this stage). scalar_refs: (rank, start, prev0) SMEM;
    in_refs: (logits, w1, w2p) HBM; out_ref: SMEM [k, rp] int32."""
    mk.BARRIER_OVERRIDE[0] = barrier
    try:
        stage.run(parts["kern"], list(in_refs), [out_ref], parts["scratch"], lead=tuple(scalar_refs))
    finally:
        mk.BARRIER_OVERRIDE[0] = None


def markov_drafts(out, parts):
    """The served call's drafts [rows, k] from the stage output [k, rp]."""
    return jnp.transpose(out)[:parts["rows"]]


def markov_standalone(parts, *, interpret=False):
    """A gridless parent around the stage (tests, AOT): HBM inputs, SMEM output, no collective id. Returns the
    drafts [rows, k] int32 as markov_argmax does."""
    anyspec = pl.BlockSpec(memory_space=pltpu.HBM)
    n_sc, n_in = len(parts["scalars"]), len(parts["inputs"])

    def parent(*refs):
        scalars, ins = refs[:n_sc], refs[n_sc:n_sc + n_in]
        o_ref, barrier = refs[n_sc + n_in], refs[n_sc + n_in + 1]
        markov_run(parts, scalars, ins, o_ref, barrier)

    out = pl.pallas_call(
        parent,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=n_sc, in_specs=[anyspec] * n_in,
            out_specs=pl.BlockSpec(memory_space=pltpu.SMEM),
            scratch_shapes=[pltpu.SemaphoreType.REGULAR(())]),
        out_shape=parts["out_shape"],
        compiler_params=pltpu.CompilerParams(collective_id=None, vmem_limit_bytes=parts["vmem_limit_bytes"]),
        interpret=interpret,
        name="mkb_draft_markov",
    )(*parts["scalars"], *parts["inputs"])
    return markov_drafts(out, parts)
