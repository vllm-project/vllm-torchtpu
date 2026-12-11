# SPDX-License-Identifier: Apache-2.0
"""MKB drafter stages (S6b): the DSpark drafter's served decode kernels as stages of a parent kernel.

Stage 1, the context-KV write: the served path writes the 5 draft layers' K/V of a decode step with one
`cp_draft_attention.write_runs_batched` call per layer (T < 1024, one block per page half). The run tables
depend only on the step's pages and slots, the same for the 5 layers (one draft KV group), so a parent computes
them once and runs the served body 5 times, one layer each, writing each cache in place (write-through: the cache
ref is the body's input and output). The body only moves bytes (DMA), so the stage is bitwise to the served calls.
"""

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.experimental.mkb import stage
from vllm_torchtpu.layers.adapter import cp_draft_attention as cpd


def kv_write_inputs(cache_shape, cache_dtype, keys: jax.Array, values: jax.Array, seq_lens: jax.Array,
                    block_tables: jax.Array, cu_q_lens: jax.Array, *, dcp: int, head_ranks: int, rank: jax.Array,
                    k_scale: float | None = None, v_scale: float | None = None):
    """The XLA side of `cp_draft_attention.write_kv` for the L draft layers of a step, in its op order:
    (rows [L, T, 1, packing, width] quantized, pages [T], slots [T], max_runs). keys / values: [L, T, 1, D].
    Only the one-block-per-page layout (halves == 1, what DCP 2 with head_ranks 2 serves) at T < 1024."""
    from vllm_torchtpu.models.minimax_m3.kernels.msa_write import max_write_runs

    num_tokens = keys.shape[1]
    num_pages, page_size, words, packing, width = cache_shape
    if cpd._halves(cache_shape[1:], dcp // head_ranks) != 1 or num_tokens >= cpd._RUN_WRITE_MIN_TOKENS:
        raise ValueError("the MKB draft KV write serves the write_runs_batched layout only")
    max_seqs = seq_lens.shape[0]
    tables = block_tables.reshape(max_seqs, -1)
    seq, pos, valid = cpd._token_layout(seq_lens, cu_q_lens, num_tokens)
    holder, slot = cpd._page_slot(pos, page_size=page_size, dcp=dcp, head_ranks=head_ranks)
    mine = valid & (holder == rank % head_ranks)
    col = pos // page_size // dcp
    page = jnp.where(mine, cpd._token_pages(tables, seq, col), num_pages)
    rows = jnp.stack([
        cpd.token_head_rows(cpd._quantize(k, cache_dtype, k_scale), cpd._quantize(v, cache_dtype, v_scale), 1,
                            cache_shape[1:]).reshape(num_tokens, 1, packing, width)
        for k, v in zip(keys, values)
    ])
    return rows, page, slot, max_write_runs(num_tokens, max_seqs, page_size)


def word_rows_view(cache: jax.Array) -> jax.Array:
    """The served write view of one draft layer's cache (a bitcast reshape)."""
    num_pages, page_size, words, packing, width = cache.shape
    return cache.reshape(num_pages, page_size * words, 1, packing, width)


def kv_write_parts(word_rows: jax.Array, rows: jax.Array, pages: jax.Array, slots: jax.Array, *,
                   max_runs: int) -> dict:
    """Body, run tables and scratch of one draft layer's `write_runs_batched` (`word_rows`: one layer's cache in
    the served write view [P, page*words, 1, packing, width]; `rows`: [T, 1, packing, width]). The tables are
    layer-invariant: one set serves every draft layer of the step."""
    return cpd.write_runs_batched(word_rows, rows, pages, slots, max_runs=max_runs, parts=True)


def kv_write_run(parts: dict, table_refs, rows_ref, cache_refs):
    """Inside a parent: write layer l's rows (`rows_ref` [L, T, 1, packing, width], HBM) into `cache_refs[l]`
    (HBM, written in place) for every layer, with the served body."""
    for layer, cache in enumerate(cache_refs):
        stage.run(parts["kern"], [rows_ref.at[layer], cache], [cache], parts["scratch"], lead=tuple(table_refs))


def kv_write_standalone(parts: dict, rows: jax.Array, caches, *, alias: bool = True,
                        interpret: bool = False):
    """A gridless parent around the stage, for tests and the AOT sweep: writes `rows` [L, T, 1, packing, width]
    into the L caches. alias=True returns the caches through input_output_aliases (what the CPU interpreter can
    show); alias=False writes them through in place (the MKB form: no aliasing next to remote DMA) and returns a
    token the caller sequences the caches after (`lax.optimization_barrier`)."""
    n_tables, n_layers = len(parts["scalars"]), len(caches)
    anyspec = pl.BlockSpec(memory_space=pl.ANY)

    def parent(*refs):
        tables, rows_ref = refs[:n_tables], refs[n_tables]
        caches_in = refs[n_tables + 1:n_tables + 1 + n_layers]
        outs = refs[n_tables + 1 + n_layers:]
        targets = outs if alias else caches_in
        kv_write_run(parts, tables, rows_ref, targets)
        if not alias:
            outs[0][0] = jnp.int32(0)

    if alias:
        out_specs = [anyspec] * n_layers
        out_shape = [jax.ShapeDtypeStruct(c.shape, c.dtype) for c in caches]
        aliases = {n_tables + 1 + i: i for i in range(n_layers)}
    else:
        out_specs = [pl.BlockSpec(memory_space=pltpu.SMEM)]
        out_shape = [jax.ShapeDtypeStruct((1,), jnp.int32)]
        aliases = {}
    return pl.pallas_call(
        parent,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=n_tables,
            grid=(1,),
            in_specs=[anyspec] * (1 + n_layers),
            out_specs=out_specs,
        ),
        out_shape=out_shape,
        input_output_aliases=aliases,
        compiler_params=pltpu.CompilerParams(has_side_effects=not alias),
        interpret=interpret,
        name="mkb_draft_kv_write",
    )(*parts["scalars"], rows, *caches)


# ---- Stage 2: the draft attention's pair merge (pair_lse_merge.exchange_block) ---------------------------------
# One served call per draft layer: exchange the head-group partials with the pair peer by remote DMA, run the draft
# block's own attention while they cross, merge. Its barrier round (signal / wait the pair peer) runs on a REGULAR
# semaphore of the parent (pair_lse_merge.BARRIER_OVERRIDE), not the call's barrier semaphore, so a parent with other
# barrier-owning stages needs no collective id for it and no other stage can consume its signal.


def pair_merge_parts(out, lse, meta, q, k, v, **kw) -> dict:
    """Body, scalars (meta [2] = peer, block), VMEM inputs and scratch of one exchange_block call (kw as
    exchange_block: q_block, sm_scale, causal, k_scale, v_scale, cache_dtype)."""
    from vllm_torchtpu.kernels.collectives import pair_lse_merge as plm
    return plm.exchange_block(out, lse, meta, q, k, v, parts=True, **kw)


def pair_merge_run(parts, meta_ref, in_refs, o_ref, barrier):
    """Inside a parent: one pair merge with its barrier round on `barrier` (a REGULAR semaphore ref of the parent,
    the same scratch address on every rank, owned by this stage)."""
    from vllm_torchtpu.kernels.collectives import pair_lse_merge as plm
    plm.BARRIER_OVERRIDE[0] = barrier
    try:
        stage.run(parts["kern"], list(in_refs), [o_ref], parts["scratch"], lead=(meta_ref,))
    finally:
        plm.BARRIER_OVERRIDE[0] = None


def pair_merge_standalone(parts, *, interpret=False):
    """A gridless parent around the stage (tests, AOT): VMEM inputs, VMEM output, no collective id."""
    vmem = pl.BlockSpec(memory_space=pltpu.VMEM)
    n_in = len(parts["inputs"])

    def parent(meta_ref, *refs):
        ins, o_ref, barrier = refs[:n_in], refs[n_in], refs[n_in + 1]
        pair_merge_run(parts, meta_ref, ins, o_ref, barrier)

    return pl.pallas_call(
        parent,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1, in_specs=[vmem] * n_in, out_specs=vmem,
            scratch_shapes=[pltpu.SemaphoreType.REGULAR(())]),
        out_shape=parts["out_shape"],
        compiler_params=pltpu.CompilerParams(collective_id=None, vmem_limit_bytes=32 << 20),
        interpret=interpret,
        name="mkb_draft_pair_merge",
    )(*parts["scalars"], *parts["inputs"])
