# SPDX-License-Identifier: Apache-2.0
"""MKB c32 step prologue: the layer-invariant operands of the c32 split decode attention (ops/msa.py split branch,
`mkb.c32_attn.served_attention_c32`), computed once per step in XLA instead of once per layer.

Per rank of the 8-rank TP mesh (DCP 2, g = 4 lanes; lane = TP rank // 2): the served layer recomputes, from the
step metadata and the rank,
  - the write's owner pages and run tables (msa_dcp.msa_write_dcp -> msa.write_fp4 -> msa_write.write_fp4_runs; at
    T % 16 != 0 the tables of the 16-row-padded write, mkb.layer.padded_write_plan),
  - the split indexer's metadata (msa_dcp.split_candidates: local lengths of vrank = lane * 2 + dcp rank of vdcp 8,
    the lane's split block table, the folded rows, the small-class plan and its score rows),
  - the candidates' tiled positions (decode_candidates_packed's p),
  - the fused call's scalar / word operands (msa_dcp_fused.fused_attend_and_merge, OPT ...+ip),
and every field below comes from those served helpers (bitwise by construction).

Decode only: the plan takes the indexer's small class statically (the served lax.cond's large branch is dropped).
That is the served result when no request has more than 128 folded rows, i.e. q_len <= 32 tokens with 4 index
heads; `c32_prologue` raises unless the caller's `decode_rows` (the most rows of a request: 1 + speculative
tokens) guarantees it, and returns `small_ok` (no request in the large class) for a runtime check.
"""

import dataclasses

import jax
import jax.numpy as jnp

from vllm_torchtpu.models.minimax_m3.kernels import msa, msa_dcp, msa_dcp_fused, msa_fp4, msa_indexer

I32 = jnp.int32
SMALL_ROWS = msa_indexer.DEFAULT_BLOCK_Q  # most folded rows of a request in the indexer's small class (class_plan)


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class C32Plan:
    """Layer-invariant operands of one c32 split decode step (pytree; static fields are meta)."""

    # candidates' rank: vrank = lane * dcp + dcp rank, of vdcp = lanes * dcp
    vrank: jax.Array  # i32[1]
    # write_fp4_runs' 5 SMEM run tables
    runs: tuple  # (num_runs i32[1], run_page, run_lo, run_hi, run_tok0 i32[max_runs])
    # split indexer (msa_dcp.split_indexer_plan): small class only
    work: jax.Array  # i32[max_tiles * groups]
    tile_info: jax.Array  # i32[max_tiles]
    seq_pages: jax.Array  # i32[S]
    nwork: jax.Array  # i32[1]
    itable: jax.Array  # the lane's split table (flat, the indexer's)
    col_rows: jax.Array  # i32[H * T] scores row of head h, token t at h * T + t
    fold_src: jax.Array  # i32[H * T, 1] folded query row r = rotated index q of lane slab row fold_src[r] (h T + t)
    cand_pos: jax.Array  # i32[1, pos_lanes] tile(pos, H), lanes past H * T = -page
    # fused DCP attention (non-packed, streamed table rows): sp, words, table, hadamard
    fsp: tuple  # (rank i32[1], zeros i32[2], zeros i32[1])
    local_page: jax.Array  # i32[T, 1]
    local_limit: jax.Array  # i32[T, 1]
    base: jax.Array  # i32[T, 1]
    atable: jax.Array  # i32[S * P] the fused call's table (page_table.prefetch)
    hadamard: jax.Array  # bf16[D, D]
    small_ok: jax.Array  # bool[]: no request in the indexer's large class (the static path is the served one)
    # statics
    num_tokens: int = dataclasses.field(metadata=dict(static=True), default=0)
    num_heads: int = dataclasses.field(metadata=dict(static=True), default=4)
    max_runs: int = dataclasses.field(metadata=dict(static=True), default=0)  # of the write_rows(T)-row write
    max_tiles: int = dataclasses.field(metadata=dict(static=True), default=0)
    block_q: int = dataclasses.field(metadata=dict(static=True), default=0)
    pages_per_step: int = dataclasses.field(metadata=dict(static=True), default=0)
    slots: int = dataclasses.field(metadata=dict(static=True), default=0)
    q_pad: int = dataclasses.field(metadata=dict(static=True), default=0)
    width: int = dataclasses.field(metadata=dict(static=True), default=0)  # scores pages (resident out width)
    v3_options: tuple = dataclasses.field(metadata=dict(static=True), default=())

    def v3_kwargs(self) -> dict:
        return dict(self.v3_options)


def c32_prologue(seq_lens, block_tables, cu_q_lens, distribution, hadamard, *, num_tokens, dcp_rank, lane, lanes,
                 kv_cache, index_cache, scale_cache, dcp=2, topk=16, decode_rows=8, q_heads=8, fused_axis=None):
    """The layer-invariant operands of a c32 split decode step of `num_tokens` rows, for this rank (`dcp_rank`,
    `lane`: i32[1]). kv_cache / index_cache / scale_cache: one layer's caches (only shapes are read).
    fused_axis: the fused call's axis (shapes only; the operands do not depend on it)."""
    # lazy: mkb.layer imports Kernel A (mega_moe); this module stays light
    from vllm_torchtpu.kernels.experimental.mkb.layer import padded_write_plan, write_rows
    t, h = num_tokens, lanes
    max_num_seqs = seq_lens.shape[0]
    block_size = msa.page_size(kv_cache)
    if not msa._runs_in_kernel(write_rows(t)):
        raise ValueError(f"c32_prologue: the fp4 write path's runs from XLA, got T={t}")
    if t > max_num_seqs * decode_rows or h * decode_rows > SMALL_ROWS:
        # The indexer's small class holds requests of <= 128 folded rows (q_len <= 32 at 4 heads): only then is
        # the static small-class path the served lax.cond's result.
        raise ValueError(f"c32_prologue: decode steps of <= {SMALL_ROWS // h} rows per request only "
                         f"(T={t}, decode_rows={decode_rows}, S={max_num_seqs})")
    if not msa_dcp_fused.takes_parts(t):
        raise NotImplementedError(f"c32_prologue: the fused call takes the lanes' parts (OPT ip), got "
                                  f"{sorted(msa_dcp_fused.effective_opt(t))}")
    dr = msa_dcp.rank_array(dcp_rank)
    ln = msa_dcp.rank_array(lane)
    seq_id, pos, valid = msa.token_positions(t, seq_lens, cu_q_lens)

    # write (msa_dcp.msa_write_dcp -> msa.write_fp4 -> write_fp4_runs)
    pages = msa_dcp.owner_pages(block_tables.reshape(max_num_seqs, -1), seq_id, pos, valid, block_size=block_size,
                                rank=dr[0], dcp=dcp)
    # T % 16 != 0 (T8 / T24): the write is a 16-row-padded batch whose padding rows have page -1 (token_runs drops
    # them; mkb.layer.padded_write_plan, as MODE=full's write): the same fp4 kernel at write_rows(T) rows, the same
    # cache bytes. At T % 16 == 0 this is the served msa_write_dcp tables unchanged (no padding).
    max_runs, runs, _, _ = padded_write_plan(pages, pos % block_size, kv_cache.shape[0], max_num_seqs, block_size)

    # split indexer (msa_dcp.split_candidates' chain, unscored)
    sp = msa_dcp.split_indexer_plan(t, h, index_cache, seq_lens, block_tables, cu_q_lens, distribution, rank=dr,
                                    part=ln, parts=lanes, dcp=dcp, cache_heads=1, scale_cache=scale_cache)
    ip = sp.plan
    if ip.block_q * ip.max_tiles <= 0 or sp.width != -(-ip.pages_per_seq // ip.pages_per_step) * ip.pages_per_step:
        raise NotImplementedError("c32_prologue: the small class's resident scores are the served width")
    # Folded query rows (msa.fold_index_heads): row rows[h, t] holds head h of token t. Lane slab a of the gathered
    # index q is head a, so folded row r reads slab row src[r] = h * T + t.
    _, rows = msa.fold_index_heads(jnp.zeros((t, h, index_cache.shape[-1]), jnp.bfloat16), sp.lens, cu_q_lens)
    fold_src = jnp.zeros((h * t,), I32).at[rows.reshape(-1)].set(jnp.arange(h * t, dtype=I32))
    # candidates (decode_candidates_packed's p of jnp.tile(pos, H))
    pos_lanes = -(-h * t // msa_dcp._SLOT_ROWS) * msa_dcp._SLOT_ROWS  # decode_candidates_parts' pos_lanes
    cand_pos = jnp.pad(jnp.tile(pos, h), (0, pos_lanes - h * t), constant_values=-block_size)[None]

    # fused (its operands with placeholder q / candidates; the per-layer kern is built by the layer)
    fp = msa_dcp_fused.fused_attend_and_merge(
        dr, jnp.zeros((q_heads, t, index_cache.shape[-1]), jnp.bfloat16),
        kv_cache, jnp.zeros((lanes, t, 2 * topk), jnp.float32), seq_lens, block_tables, cu_q_lens,
        msa_fp4.with_row0(scale_cache, 0), hadamard, axis=fused_axis or "x", dcp=dcp, sm_scale=1.0, topk=topk,
        parts=True)
    if fp.num_sp != 3 or len(fp.operands) != 12:
        raise NotImplementedError(f"c32_prologue: the fused call's streamed-rows fp4 operands, got {fp.num_sp} "
                                  f"scalars / {len(fp.operands)} operands")
    rank_sp, zeros2, zeros1, _, _, local_page, local_limit, base, atable, _, _, had = fp.operands
    return C32Plan(
        vrank=(ln * dcp + dr).astype(I32), runs=runs, work=ip.work, tile_info=ip.tile_info, seq_pages=ip.seq_pages,
        nwork=ip.nwork, itable=ip.table, col_rows=sp.col_rows.astype(I32), fold_src=fold_src[:, None],
        cand_pos=cand_pos.astype(I32), fsp=(rank_sp, zeros2, zeros1), local_page=local_page,
        local_limit=local_limit, base=base, atable=atable, hadamard=had,
        small_ok=jnp.logical_not(jnp.any(sp.is_large)), num_tokens=t, num_heads=h, max_runs=max_runs,
        max_tiles=ip.max_tiles, block_q=ip.block_q, pages_per_step=ip.pages_per_step, slots=ip.slots,
        q_pad=ip.q_pad, width=sp.width, v3_options=ip.v3_options)
