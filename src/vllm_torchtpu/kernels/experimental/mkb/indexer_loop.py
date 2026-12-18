# SPDX-License-Identifier: Apache-2.0
"""Gridless served decode indexer: `msa_indexer._kernel_v3_table_runs` as a plain function of refs.

The served decode indexer (c16 decode: kernel v3, token-major transposed 8-row tiles, 128 pages per step, table runs,
DecodeOpt noclamp+defer+lanes, a ring of 3 page groups) is a pallas_call over a dynamic grid of work items (one per
(tile, 128-page group)). `block_scores_loop_body` runs the same work items in a lax.fori_loop instead:

- grid step 0's blocks (table-run copies, the first `slots - 1` page groups, the deferred-chunk state) run once
  before the loop, step 1's (wait for the remaining table runs) in the loop at w == 1;
- each iteration is one grid step of the served body (`mode="step"`), with q rows read from a VMEM ref at the
  tile's aligned row instead of the q BlockSpec pipeline;
- the last step's flush of the deferred chunk runs after the loop.

Each tile goes through the served body's own code (`msa_indexer._kernel_v3`, with step / num_steps / mode passed
in), so the scores are bitwise equal to the served call. The output layout is the served one: the whole
f32[max_tiles * block_q, padded_pages] block, resident in VMEM; only the rows / pages of live tiles are written.

Operands (as the served call's, see msa_indexer._class_scores): work i32[max_tiles * groups_per_seq] (SMEM),
tile_info i32[max_tiles] (SMEM), seq_pages i32[S] (SMEM), nwork i32[1] (SMEM) = max(group_ends[-1], 1) = the
served grid size, q_rows f32[T + q_pad, D] (VMEM), index cache [pages, rows, 4, D] (HBM), flat table (HBM)."""

import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels import stacked as stacked_ops
from vllm_torchtpu.models.minimax_m3.kernels import msa_indexer as mi

# v3 options of the c16 served decode tiles (TPU_MINIMAX_M3_INDEXER_DECODE_OPT=noclamp+defer+lanes, token-major).
SERVED_V3_OPTIONS = dict(transposed=True, noclamp=True, defer=True, lane_maxima=True)
BLOCK_Q = 8  # msa.block_score_options(1): transposed tiles of 8 rows
PAGES_PER_STEP = mi.DEFAULT_SMALL_PAGES_PER_STEP  # 128
SLOTS = mi._RING_SLOTS  # 3


def decode_max_tiles(num_rows: int, max_num_seqs: int, block_q: int = BLOCK_Q, block_q_cap: int = 128) -> int:
    """`class_plan`'s small-class max_tiles for a decode step of `num_rows` rows."""
    tiles_per_request = -(-(block_q_cap + mi._ROW_ALIGN - 1) // block_q)
    return min(tiles_per_request * max_num_seqs,
               (num_rows + (mi._ROW_ALIGN - 1) * max_num_seqs) // block_q + max_num_seqs)


def decode_options(index_cache_shape, index_cache_dtype, pages_per_step, *, block_q=BLOCK_Q):
    """(v3 options, ring slots) of the served decode tiles under the current TPU_MINIMAX_M3_INDEXER_DECODE_OPT, as
    `msa_indexer._class_scores` passes them for token-major folded 4-bit tiles (fp8_q off, no prefill / K20 levers):
    c16 noclamp+defer+lanes -> SERVED_V3_OPTIONS; c4 adds ds (dyn_slot), spread (issue_chunks = all chunks) and even
    (even_counts). `pages_per_step`: the plan's group width (StepPlan.pages_per_step: DecodeOpt pages<N>). All of
    these are bitwise options of the scores (tests/kernels/test_minimax_m3_msa_indexer_decode_opt.py); honouring
    them keeps the MKB stage's code and ring the served call's."""
    dopt = mi.decode_opt()
    if dopt == mi.DecodeOpt():  # env unset (unit tests): the c16 tiles, as before decode opts were honoured
        return dict(SERVED_V3_OPTIONS), SLOTS
    if dopt.quad or dopt.tail or dopt.token_scores or dopt.issue or dopt.full or not dopt.defer:
        raise NotImplementedError(f"gridless indexer: decode opt {dopt} (needs defer, no quad / tail / tm / issue / "
                                  "full)")
    _, chunk = _chunk(index_cache_shape, index_cache_dtype, block_q, pages_per_step)
    opts = dict(SERVED_V3_OPTIONS, noclamp=dopt.noclamp, lane_maxima=dopt.lanes, every_count=dopt.every_count,
                even_counts=dopt.even_counts, dyn_slot=dopt.dyn_slot,
                issue_chunks=pages_per_step // chunk if dopt.spread else mi._DMA_ISSUE_CHUNKS)
    return opts, dopt.slots


def stage_config(index_cache_shape, index_cache_dtype, table_shape, table_dtype, pages_per_step=PAGES_PER_STEP):
    """(scratch list, LayerGeom.idx_opts) of the in-layer indexer stage under the served decode opt: the ring /
    deferred-score scratch at the plan's group width and the matching options (sorted items, hashable)."""
    opts, slots = decode_options(index_cache_shape, index_cache_dtype, pages_per_step)
    scratch, _ = scratch_shapes(index_cache_shape, index_cache_dtype, table_shape, table_dtype,
                                pages_per_step=pages_per_step, slots=slots)
    return scratch, tuple(sorted(opts.items()))


def plan_config(plan, index_cache_shape, index_cache_dtype, table_shape, table_dtype):
    """(scratch list, v3 options) of the gridless loop for the served class plan's own decode tiles:
    `plan` = msa_indexer's small-class plan_only result (v3_options, block_q, pages_per_step, slots), e.g. the c48
    folded 16-row / 256-page tiles (ds, spread, even; no defer at S48). The options are the served call's as is."""
    opts = dict(plan.v3_options)
    scratch, _ = scratch_shapes(index_cache_shape, index_cache_dtype, table_shape, table_dtype,
                                block_q=plan.block_q, pages_per_step=plan.pages_per_step, slots=plan.slots,
                                defer=opts["defer"])
    return scratch, opts


def _chunk(index_cache_shape, index_cache_dtype, block_q, pages_per_step):
    page_size = mi._page_tokens(index_cache_shape[1], index_cache_dtype)
    return page_size, mi._v3_chunk(pages_per_step, block_q, page_size, 0)


def scratch_shapes(index_cache_shape, index_cache_dtype, table_shape, table_dtype, *, block_q=BLOCK_Q,
                   pages_per_step=PAGES_PER_STEP, slots=SLOTS, defer=True):
    """(scratch list in the body's order, VMEM bytes of that scratch). Order: page ring u32[slots, pps, rows, D]
    (VMEM), DMA[slots], table copy (SMEM, table's shape), DMA[2], and with `defer` the pending scores
    f32[2 Bq, chunk / 2 * page_size] (VMEM) + SMEM i32[3]."""
    _, rows, _, head_dim = index_cache_shape
    page_size, chunk = _chunk(index_cache_shape, index_cache_dtype, block_q, pages_per_step)
    shapes = [
        pltpu.VMEM((slots, pages_per_step, rows, head_dim), jnp.uint32),
        pltpu.SemaphoreType.DMA((slots,)),
        pltpu.SMEM(tuple(table_shape), table_dtype),
        pltpu.SemaphoreType.DMA((2,)),
    ]
    vmem = slots * pages_per_step * rows * head_dim * 4
    if defer:
        pend = (2 * block_q, chunk // 2 * page_size)
        shapes += [pltpu.VMEM(pend, jnp.float32), pltpu.SMEM((3,), jnp.int32)]
        vmem += pend[0] * pend[1] * 4
    return shapes, vmem


def out_shape(max_tiles, pages_per_seq, *, block_q=BLOCK_Q, pages_per_step=PAGES_PER_STEP):
    """The served (token-major, deferred) output: f32[max_tiles * Bq, padded pages]."""
    padded = -(-pages_per_seq // pages_per_step) * pages_per_step
    return jax.ShapeDtypeStruct((max_tiles * block_q, padded), jnp.float32)


def block_scores_prologue(part, work_s, tile_info_s, seq_pages_s, nwork_s, q_v, index_cache_hbm, table_hbm, out_ref,
                          *scratch, block_q=BLOCK_Q, **v3_options):
    """The loop's grid-step-0 blocks split in two, for a parent that issues them early (block_scores_loop_body with
    prologue=False after both): part "a" starts every work item's table-run copy (no dependence on q or on the
    index pages); part "b" waits the first runs and starts the first `slots - 1` page groups' copies (reads the
    index cache: after this step's index write). q_v is not read by either."""
    v3_options = {**SERVED_V3_OPTIONS, **v3_options}
    nwork = nwork_s[0]
    q0 = q_v.at[pl.ds(0, block_q)]
    mi._kernel_v3_table_runs(work_s, tile_info_s, seq_pages_s, q0, index_cache_hbm, table_hbm, out_ref, *scratch,
                             step=0, num_steps=nwork, mode="prologue_" + part, **v3_options)


def block_scores_loop_body(work_s, tile_info_s, seq_pages_s, nwork_s, q_v, index_cache_hbm, table_hbm, out_ref,
                           *scratch, block_q=BLOCK_Q, prologue=True, **v3_options):
    """The served decode indexer over all work items, gridless. `scratch` as `scratch_shapes`; `v3_options`
    default to SERVED_V3_OPTIONS (token-major with defer: the output ref is the whole resident block). Without
    defer (the served c48 tiles at S48: their output is past the defer bound) each work item writes its own
    (tile, page group) block of the resident output, as the served out BlockSpec hands it to the body.
    nwork_s[0] must be >= 1 (the served grid is max(group_ends[-1], 1))."""
    v3_options = {**SERVED_V3_OPTIONS, **v3_options}
    if not v3_options["transposed"]:
        raise NotImplementedError("the gridless indexer needs token-major tiles")
    defer = v3_options["defer"]
    nwork = nwork_s[0]
    pages_per_step = scratch[0].shape[1]

    def q_tile(w):
        row0 = tile_info_s[work_s[w] >> mi._TILE_SHIFT] >> mi._ROW_SHIFT
        return q_v.at[pl.ds(pl.multiple_of(row0, mi._ROW_ALIGN), block_q)]

    def o_block(w):
        # Without defer the served call pipelines its output per work item: the block (tile, page group) of the
        # resident output, as its out BlockSpec gives the body (msa_indexer._class_scores, token-major).
        if defer:
            return out_ref
        entry = work_s[w]
        row0 = pl.multiple_of((entry >> mi._TILE_SHIFT) * block_q, block_q)
        col0 = pl.multiple_of((entry & mi._GROUP_MASK) * pages_per_step, pages_per_step)
        return out_ref.at[pl.ds(row0, block_q), pl.ds(col0, pages_per_step)]

    def run(w, mode):
        mi._kernel_v3_table_runs(work_s, tile_info_s, seq_pages_s, q_tile(w), index_cache_hbm, table_hbm, o_block(w),
                                 *scratch, step=w, num_steps=nwork, mode=mode, **v3_options)

    sc = mi._IdxScopes()
    if prologue:  # else the parent ran block_scores_prologue("a") and ("b") before
        sc.enter("mk_s06x_prologue")
        run(0, "prologue")  # grid step 0's blocks
        sc.close()

    def step(w, carry):
        run(w, "step")
        return carry

    jax.lax.fori_loop(0, nwork, step, 0)
    if defer:
        sc.enter("mk_s06y_final")
        run(nwork - 1, "flush")  # the last grid step's flush
        sc.close()


def vmem_bytes(index_cache_shape, index_cache_dtype, table_shape, table_dtype, *, num_q_rows, max_tiles,
               pages_per_seq, block_q=BLOCK_Q, pages_per_step=PAGES_PER_STEP, slots=SLOTS, defer=True):
    """VMEM of the standalone call: q rows + the resident output + the body's scratch."""
    _, scr = scratch_shapes(index_cache_shape, index_cache_dtype, table_shape, table_dtype, block_q=block_q,
                            pages_per_step=pages_per_step, slots=slots, defer=defer)
    out = out_shape(max_tiles, pages_per_seq, block_q=block_q, pages_per_step=pages_per_step)
    return num_q_rows * index_cache_shape[3] * 4 + out.shape[0] * out.shape[1] * 4 + scr


def block_scores_loop_call(work, tile_info, seq_pages, nwork, q_rows, index_cache, table, *, max_tiles,
                           pages_per_seq, block_q=BLOCK_Q, pages_per_step=PAGES_PER_STEP, slots=SLOTS,
                           interpret=False, layer=None, **v3_options):
    """Standalone grid=(1,) pallas_call around `block_scores_loop_body` (tests, AOT): the served call's operands
    (`nwork` i32[1]) -> its f32[max_tiles * Bq, padded pages] scores. `layer` (`kernels.stacked`): `index_cache`
    is an [L, ...] stack read at row `layer` in place; the layer is one more SMEM operand after nwork."""
    index_stack = index_cache
    if layer is not None:
        index_cache = stacked_ops.layer_view(index_cache)
    defer = {**SERVED_V3_OPTIONS, **v3_options}["defer"]
    scratch, _ = scratch_shapes(index_cache.shape, index_cache.dtype, table.shape, table.dtype, block_q=block_q,
                                pages_per_step=pages_per_step, slots=slots, defer=defer)
    out = out_shape(max_tiles, pages_per_seq, block_q=block_q, pages_per_step=pages_per_step)
    vmem = vmem_bytes(index_cache.shape, index_cache.dtype, table.shape, table.dtype, num_q_rows=q_rows.shape[0],
                      max_tiles=max_tiles, pages_per_seq=pages_per_seq, block_q=block_q,
                      pages_per_step=pages_per_step, slots=slots, defer=defer)
    smem = pl.BlockSpec(memory_space=pltpu.SMEM)
    vmem_spec = pl.BlockSpec(memory_space=pltpu.VMEM)
    hbm = pl.BlockSpec(memory_space=pl.ANY)
    body = functools.partial(block_scores_loop_body, block_q=block_q, **v3_options)
    smem_in = (work, tile_info, seq_pages, nwork)
    if layer is not None:  # refs after the SMEM scalars: q rows, index cache, table
        body = stacked_ops.layer_kernel(body, 4, (1,))
        smem_in += (stacked_ops.layer_index(layer),)
    return pl.pallas_call(
        body,
        grid=(1,),
        in_specs=[smem] * len(smem_in) + [vmem_spec, hbm, hbm],
        out_specs=vmem_spec,
        out_shape=out,
        scratch_shapes=scratch,
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary",), disable_bounds_checks=True, vmem_limit_bytes=vmem + (16 << 20)),
        interpret=interpret,
        name="mkb_indexer_loop",
    )(*smem_in, q_rows, index_stack, table)
