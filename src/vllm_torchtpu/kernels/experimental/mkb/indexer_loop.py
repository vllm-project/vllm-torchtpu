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
from vllm_torchtpu.models.minimax_m3.kernels import msa_fp4
from vllm_torchtpu.models.minimax_m3.kernels import msa_indexer as mi
from vllm_torchtpu.models.minimax_m3.kernels import page_table as page_table_lib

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


# ---- flat walk: the work items' chunks as one stream, a fixed number per loop step ----
FLAT_CHUNK = mi._PAGES_PER_CHUNK  # pages per paired transposed dot (the decode tiles' chunk)
_W, _K, _NW, _NK, _NCHUNKS, _PROW, _PCOL, _CNT = range(8)  # flat walk state (SMEM); _CNT + slot: pages in flight


def flat_scratch_shapes(index_cache_shape, index_cache_dtype, table_shape, table_dtype, *, block_q=BLOCK_Q,
                        chunks=4, slots=SLOTS):
    """(scratch list, VMEM bytes) of the flat walk: page ring u32[slots, chunks * FLAT_CHUNK, rows, D] (VMEM),
    DMA[slots], table copy (SMEM), DMA[1] (table runs), the deferred chunk's scores f32[2 Bq, FLAT_CHUNK / 2 * S]
    (VMEM), walk state SMEM i32[_CNT + slots]."""
    _, rows, _, head_dim = index_cache_shape
    page_size = mi._page_tokens(rows, index_cache_dtype)
    pend = (2 * block_q, FLAT_CHUNK // 2 * page_size)
    shapes = [
        pltpu.VMEM((slots, chunks * FLAT_CHUNK, rows, head_dim), jnp.uint32),
        pltpu.SemaphoreType.DMA((slots,)),
        pltpu.SMEM(tuple(table_shape), table_dtype),
        pltpu.SemaphoreType.DMA((1,)),
        pltpu.VMEM(pend, jnp.float32),
        pltpu.SMEM((_CNT + slots,), jnp.int32),
    ]
    return shapes, slots * chunks * FLAT_CHUNK * rows * head_dim * 4 + pend[0] * pend[1] * 4


def flat_supported(v3_options, index_cache_shape, index_cache_dtype, block_q, pages_per_step) -> bool:
    """Whether the per-item loop's tiles (`v3_options`, groups of `pages_per_step` pages) score FLAT_CHUNK-page
    chunks with lane maxima of folded 4-bit pages: then the flat walk's chunks are its chunks."""
    _, chunk = _chunk(index_cache_shape, index_cache_dtype, block_q, pages_per_step)
    return (msa_fp4.scales_in_page(index_cache_shape[1], index_cache_dtype) and bool(v3_options.get("transposed"))
            and bool(v3_options.get("lane_maxima")) and chunk == FLAT_CHUNK and pages_per_step % FLAT_CHUNK == 0
            and not v3_options.get("quad") and not v3_options.get("token_scores"))


class _Flat:
    """The flat walk over one call's work items (`block_scores_flat_*`): the items of `block_scores_loop_body`
    (one request's `group`-page group each), split into ceil(live / FLAT_CHUNK) chunks and scored as one stream,
    `chunks` per loop step, each chunk against its own tile's query rows. Every step runs one straight-line body,
    so a request boundary costs no MXU fill / drain and the next pages' descriptors are spread evenly over the
    chunks (a chunk's live pages, `ahead` steps ahead; a step waits for the count its slot was issued). Each chunk
    is the per-item body's dot and lane maxima, so the live pages' scores are its bits; a page slot past a chunk's
    live pages is not copied (stale finite int4 keys, non-finite slot scales zeroed, as the per-item body's pages past
    the request's end: its maxima land in columns past the request's pages, never read), and the last step's slots
    past the last chunk repeat that chunk (the same values to the same place). Columns of chunks past a request's
    last live chunk keep whatever the output held (the per-item body writes zeros there): a reader must mask
    past-the-end columns NaN-safely, as the candidates' `where(visible, s, -inf)` does. Folded 4-bit pages only
    (`flat_supported`): an uncopied slot's stale keys must be finite."""

    def __init__(self, work_s, tile_info_s, seq_pages_s, nwork_s, q_v, index_cache_hbm, table_hbm, out_ref,
                 buf, sems, table_ref, table_sem, pend_ref, walk_ref, *, block_q, group):
        self.work, self.tinfo, self.spages, self.q_v, self.o_ref = work_s, tile_info_s, seq_pages_s, q_v, out_ref
        self.table_hbm, self.buf, self.sems, self.table_ref, self.table_sem = table_hbm, buf, sems, table_ref, table_sem
        self.pend, self.walk, self.block_q, self.group = pend_ref, walk_ref, block_q, group
        self.nwork = nwork_s[0]
        self.slots, step_pages, rows, head_dim = buf.shape
        self.ahead, self.chunks = self.slots - 1, step_pages // FLAT_CHUNK
        assert self.chunks >= 2 and step_pages % FLAT_CHUNK == 0, buf.shape
        self.dtype = index_cache_hbm.dtype
        self.folded = msa_fp4.scales_in_page(rows, self.dtype)
        assert self.folded, "the flat walk leaves page slots past the live pages uncopied: folded 4-bit pages only"
        self.page_size = mi._page_tokens(rows, self.dtype)
        self.num_pages = index_cache_hbm.shape[0]
        self.words = index_cache_hbm.bitcast(jnp.uint32).reshape(self.num_pages, rows, head_dim)
        self.pages_per_seq = page_table_lib.num_keys(table_ref) // seq_pages_s.shape[0]
        self.run_safe = page_table_lib.run_safe(table_ref, self.pages_per_seq, group)

    def item(self, w):
        """(tile, first table entry, first column, live pages, first query row) of item `w` (`_kernel_v3`'s
        group())."""
        entry = self.work[w]
        tile = entry >> mi._TILE_SHIFT
        info = self.tinfo[tile]
        seq = info & mi._SEQ_MASK
        first = (entry & mi._GROUP_MASK) * self.group
        live = jnp.maximum(jnp.minimum(self.spages[seq] - first, self.group), 1)
        return tile, seq * self.pages_per_seq + first, first, live, info >> mi._ROW_SHIFT

    def run_copy(self, w):
        """Item `w`'s table run (`_kernel_v3_table_runs`' copy)."""
        key = self.item(w)[1]
        n = mi._TABLE_RUN_WORDS
        run = -(-self.group // n) * n
        word = pl.multiple_of(page_table_lib.run_start(self.table_ref, key)[0] // n * n, n)
        return pltpu.make_async_copy(self.table_hbm.at[pl.ds(word, run)], self.table_ref.at[pl.ds(word, run)],
                                     self.table_sem.at[0])

    def advance(self, w, k, idx, live, num_chunks=None):
        """The (item, chunk) after stream chunk `idx` = (`w`, `k`; item `w` has `live` pages); the last stays."""
        more = (k + 1) * FLAT_CHUNK < live
        last = idx + 1 >= (self.walk[_NCHUNKS] if num_chunks is None else num_chunks)
        return jnp.where(last | more, w, w + 1), jnp.where(last, k, jnp.where(more, k + 1, 0))

    def chunk_copy(self, it, k, slot, pos):
        """(g -> the copy of page g of chunk `k` of the item `it` (`item()`) into ring `slot` at chunk position
        `pos`, the chunk's live pages): only pages below the live count are read from the table and copied."""
        _, base, _, live, _ = it
        chunk_live, chunk_base = jnp.minimum(live - k * FLAT_CHUNK, FLAT_CHUNK), base + k * FLAT_CHUNK
        run = page_table_lib.run_start(self.table_ref, chunk_base) if self.run_safe else None

        def copy(g):
            entry = (page_table_lib.load_run(self.table_ref, run, g) if self.run_safe
                     else page_table_lib.load(self.table_ref, chunk_base + g))
            return pltpu.make_async_copy(self.words.at[entry], self.buf.at[slot, pos * FLAT_CHUNK + g],
                                         self.sems.at[slot])

        return copy, chunk_live

    def start_chunk(self, copy, live, g=None):
        """Start page `g` (default all) of a chunk (`chunk_copy`) when it is below `live`."""
        for p in range(FLAT_CHUNK) if g is None else (g,):
            pl.when(p < live)(functools.partial(copy(p).start, priority=p % 2))

    def wait_slot(self, slot):
        """Wait for the pages started into ring `slot` (their count in the walk state): one wait per set bit."""
        cnt = self.walk[_CNT + slot]
        n = 1
        while n <= self.chunks * FLAT_CHUNK:
            fake = pltpu.make_async_copy(self.words.at[pl.ds(0, n)], self.buf.at[slot, pl.ds(0, n)],
                                         self.sems.at[slot])
            pl.when((cnt & n) != 0)(fake.wait)
            n *= 2

    def num_steps(self):
        return jnp.maximum(jax.lax.div(self.walk[_NCHUNKS] + (self.chunks - 1), jnp.int32(self.chunks)), 1)

    def start_runs(self):
        jax.lax.fori_loop(0, self.nwork, lambda w, c: (self.run_copy(w).start(), c)[1], 0)

    def first_copies(self):
        """Wait for every table run, then start the first `ahead` steps' page copies."""
        jax.lax.fori_loop(0, self.nwork, lambda w, c: (self.run_copy(0).wait(), c)[1], 0)

        def count(w, n):
            return n + -(-self.item(w)[3] // FLAT_CHUNK)

        self.walk[_NCHUNKS] = jax.lax.fori_loop(0, self.nwork, count, 0)
        nsteps = self.num_steps()

        for s in range(self.ahead):
            self.walk[_CNT + s] = 0

        def chunk(i, wk):
            w, k = wk
            s, pos = i // self.chunks, i % self.chunks
            it = self.item(w)

            @pl.when(s < nsteps)
            def _():
                copy, live = self.chunk_copy(it, k, s, pos)
                self.start_chunk(copy, live)
                self.walk[_CNT + s] = self.walk[_CNT + s] + live

            return self.advance(w, k, i, it[3])

        nw, nk = jax.lax.fori_loop(0, self.ahead * self.chunks, chunk, (jnp.int32(0), jnp.int32(0)))
        self.walk[_W], self.walk[_K], self.walk[_NW], self.walk[_NK] = 0, 0, nw, nk
        # Step 0's flush: zeros onto chunk 0's lanes, which chunk 0 then writes (an unpredicated flush keeps the
        # body one block, so its lane maxima overlap the first dots).
        self.pend[...] = jnp.zeros(self.pend.shape, jnp.float32)
        self.walk[_PROW], self.walk[_PCOL] = self.item(0)[0], 0

    def out_block(self, tile, col):
        """(rows, 128-lane block) of the scores of `tile`'s chunk at column `col`, and its lanes in the block."""
        rows = pl.ds(pl.multiple_of(tile * self.block_q, mi._ROW_ALIGN), self.block_q)
        lanes = pl.ds(pl.multiple_of(col // 128 * 128, 128), 128)
        lane = jax.lax.broadcasted_iota(jnp.int32, (self.block_q, 128), 1)
        return rows, lanes, lane // FLAT_CHUNK == (col % 128) // FLAT_CHUNK

    def write(self, s, tile, col):
        """A chunk's [2 Bq, FLAT_CHUNK / 2 * S] scores -> its pages' lane maxima in the output."""
        acc = jnp.zeros((self.block_q, 128), jnp.float32)
        m = mi._fold_maxima_lanes(acc, s, FLAT_CHUNK // 2, self.page_size, mod=FLAT_CHUNK)
        rows, lanes, hit = self.out_block(tile, col)
        self.o_ref[rows, lanes] = jnp.where(hit, m, self.o_ref[rows, lanes])

    def flush(self):
        """The previous step's deferred chunk."""
        self.write(self.pend[...], self.walk[_PROW], self.walk[_PCOL])

    def step(self, step, count=None):
        """Loop step `step`: wait for its pages, flush the previous step's deferred chunk, score its first `count`
        (default all) chunks, the last one deferred."""
        count = self.chunks if count is None else count
        slot = jax.lax.rem(step, jnp.int32(self.slots))  # step >= 0: no sign fix-ups
        next_slot = jax.lax.rem(step + self.ahead, jnp.int32(self.slots))
        issue_on = step + self.ahead < self.num_steps()
        self.wait_slot(slot)
        self.flush()
        w, k, nw, nk = (self.walk[i] for i in (_W, _K, _NW, _NK))
        num_chunks = self.walk[_NCHUNKS]
        issued = jnp.int32(0)
        for pos in range(count):
            it, nit = self.item(w), self.item(nw)
            tile, _, first, _, row0 = it
            copy, live = self.chunk_copy(nit, nk, next_slot, pos)
            live = jnp.where(issue_on, live, 0)
            issued = issued + live

            def issue(j, copy=copy, live=live):
                for g in (2 * j, 2 * j + 1):
                    self.start_chunk(copy, live, g)

            q = self.q_v[pl.ds(pl.multiple_of(row0, mi._ROW_ALIGN), self.block_q), :]
            s = mi._chunk_maxima_t(mi._paired_query(q.astype(jnp.bfloat16)), self.buf.at[slot], pos * FLAT_CHUNK,
                                   FLAT_CHUNK, pos * FLAT_CHUNK + FLAT_CHUNK, issue, dtype=self.dtype,
                                   folded=self.folded, reduce=False,
                                   lanes_acc=jnp.zeros((self.block_q, 128), jnp.float32))
            col = first + k * FLAT_CHUNK
            if pos < count - 1:
                self.write(s, tile, col)
            else:  # its lane maxima overlap the next step's dots (DecodeOpt.defer)
                self.pend[...] = s
                self.walk[_PROW], self.walk[_PCOL] = tile, col
            idx = step * self.chunks + pos
            w, k = self.advance(w, k, idx, it[3], num_chunks)
            nw, nk = self.advance(nw, nk, idx + self.ahead * self.chunks, nit[3], num_chunks)
        self.walk[_W], self.walk[_K], self.walk[_NW], self.walk[_NK] = w, k, nw, nk
        self.walk[_CNT + next_slot] = issued


def block_scores_flat_prologue(part, *refs, block_q=BLOCK_Q, group=PAGES_PER_STEP):
    """The flat walk's setup in two parts (refs: `block_scores_flat_body`'s): "a" starts every work item's table
    run (no dependence on q or the index pages); "b" waits for them and starts the first steps' page copies (reads
    the index cache: after this step's index write)."""
    f = _Flat(*refs, block_q=block_q, group=group)
    if part == "a":
        f.start_runs()
    else:
        f.first_copies()


def block_scores_flat_body(work_s, tile_info_s, seq_pages_s, nwork_s, q_v, index_cache_hbm, table_hbm, out_ref,
                           *scratch, block_q=BLOCK_Q, group=PAGES_PER_STEP, prologue=True):
    """`block_scores_loop_body`'s scores (the same operands and output; `group`: the plan's pages per work item)
    by the flat walk (`_Flat`). `scratch` as `flat_scratch_shapes`. prologue=False: the parent ran
    block_scores_flat_prologue("a") and ("b") before."""
    refs = (work_s, tile_info_s, seq_pages_s, nwork_s, q_v, index_cache_hbm, table_hbm, out_ref, *scratch)
    f = _Flat(*refs, block_q=block_q, group=group)
    if prologue:
        f.start_runs()
        f.first_copies()
    # The last step's chunks (`rem` of K, rem > 0) as a shorter body of an even count >= rem (a slot past the last
    # chunk repeats it) when one exists below K, else as a full step: no full step of repeated chunks.
    counts = list(range(2, f.chunks - 1, 2))
    n = f.walk[_NCHUNKS]
    full = jax.lax.div(n + (f.chunks - 1 - (counts[-1] if counts else 0)), jnp.int32(f.chunks))
    rem = n - full * f.chunks
    jax.lax.fori_loop(0, full, lambda s, c: (f.step(s), c)[1], 0)
    for i, c in enumerate(counts):
        pl.when((rem > (counts[i - 1] if i else 0)) & (rem <= c))(functools.partial(f.step, full, c))
    f.flush()


def block_scores_flat_call(work, tile_info, seq_pages, nwork, q_rows, index_cache, table, *, max_tiles,
                           pages_per_seq, block_q=BLOCK_Q, pages_per_step=PAGES_PER_STEP, chunks=4, slots=SLOTS,
                           interpret=False):
    """Standalone grid=(1,) pallas_call around `block_scores_flat_body` (tests, AOT), as `block_scores_loop_call`."""
    scratch, scr = flat_scratch_shapes(index_cache.shape, index_cache.dtype, table.shape, table.dtype,
                                       block_q=block_q, chunks=chunks, slots=slots)
    out = out_shape(max_tiles, pages_per_seq, block_q=block_q, pages_per_step=pages_per_step)
    vmem = q_rows.shape[0] * index_cache.shape[3] * 4 + out.shape[0] * out.shape[1] * 4 + scr
    smem = pl.BlockSpec(memory_space=pltpu.SMEM)
    hbm = pl.BlockSpec(memory_space=pl.ANY)
    vmem_spec = pl.BlockSpec(memory_space=pltpu.VMEM)
    return pl.pallas_call(
        functools.partial(block_scores_flat_body, block_q=block_q, group=pages_per_step),
        grid=(1,),
        in_specs=[smem] * 4 + [vmem_spec, hbm, hbm],
        out_specs=vmem_spec,
        out_shape=out,
        scratch_shapes=scratch,
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary",), disable_bounds_checks=True, vmem_limit_bytes=vmem + (16 << 20)),
        interpret=interpret,
        name="mkb_indexer_flat",
    )(work, tile_info, seq_pages, nwork, q_rows, index_cache, table)
