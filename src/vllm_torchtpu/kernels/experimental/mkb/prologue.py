# SPDX-License-Identifier: Apache-2.0
"""MKB step prologue (WS2): the layer-invariant scalar tables and plans of one decode step, computed once in XLA
before the megakernel instead of once per layer (DESIGN.md "WS2 step-prologue contract").

Served today (c16 decode, DCP 2, fp4 caches, OPT rows+mt+pk+rp+et+cs) every attention layer recomputes, from the
same step metadata (`metadata.seq_lens / block_tables / query_start_loc / request_distribution` and the layer's
`dcp_rank` buffer, one value per rank):
  - token_positions twice (msa_dcp.msa_write_and_candidates_dcp and msa_dcp_fused.fused_attend_and_merge),
  - owner pages and slots of the write (msa_dcp.owner_pages; msa.write_fp4 -> msa_write.token_runs at T % 16 == 0),
  - the indexer plan (msa_dcp.local_seq_lens -> msa_indexer._class_scores: tile_info / work / seq_pages / grid / col),
  - the fused call's sp / words / pos / table operands,
and the qk_norm_rope input cos_sin (attention.norm_rope_heads: rotary cache rows of `positions`).
Every field below is built by the served helper functions where they exist (bitwise by construction, checked by
tests/kernels/experimental/test_mkb_prologue.py against the operands the served kernels receive).
Per-layer statics that are NOT here: the scale-page row0 (2 * (layer % 4) with KV4_SHARED_SCALES; a static of the
write / fused bodies, not an operand) and the per-layer cache buffers themselves.
"""

import dataclasses

import jax
import jax.numpy as jnp

from vllm_torchtpu.kernels.experimental.mkb import dcp4_stage
from vllm_torchtpu.models.minimax_m3.kernels import (
    msa,
    msa_attention_lse,
    msa_dcp,
    msa_dcp_fused,
    msa_indexer,
    msa_write,
)
from vllm_torchtpu.models.minimax_m3.kernels import page_table as page_table_lib


@dataclasses.dataclass(frozen=True)
class PrologueCfg:
    """Static step geometry. kv_cache / index_cache: one layer's caches (arrays or ShapeDtypeStructs; only shape
    and dtype are read, as the served code reads them). fp4: 4-bit caches with folded index scales (served)."""

    kv_cache: object  # u8[nb, 16, 4, 256]
    index_cache: object  # u8[nb, 17, 4, 128]
    dcp: int = 2
    topk: int = 16
    decode_rows: int = 8  # 1 + speculative tokens
    fp4: bool = True
    # DCP 4 (c48 / c56): the attention is mkb.dcp4_stage (candidates from the served score op), not the DCP 2
    # fused call. Skips _fused_operands (sp / words / attn_pos stay None) and emits the stage's operands instead
    # (local_page / local_limit / base, attn_table = its table); T up to dcp4_stage.MAX_TOKENS. index_heads: the
    # KV heads of the DCP group G (served c48: 2), folded into the indexer's query rows (msa.partial_block_scores).
    dcp4: bool = False
    index_heads: int = 1


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class StepMeta:
    """One step's metadata as the attention layers receive it (per device)."""

    seq_lens: jax.Array  # i32[S]
    block_tables: jax.Array  # i32[S * P]
    query_start_loc: jax.Array  # i32[S + 1]
    request_distribution: jax.Array  # i32[3]
    positions: jax.Array  # i32[T] (the model input positions; cos_sin rows)
    dcp_rank: jax.Array  # i32[1] (or int)
    cos_sin_cache: jax.Array  # bf16[max_pos, 64] (rotary cache in qkv's dtype)
    is_padding: jax.Array | None = None  # bool[>= T] (Kernel A's step padding mask; None = no padding rows)


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class StepPlan:
    """Layer-invariant operands of one decode step (pytree; static fields are meta)."""

    # token_positions (msa.token_positions)
    seq_id: jax.Array  # i32[T]
    pos: jax.Array  # i32[T] absolute position (0 on padding rows)
    valid: jax.Array  # bool[T] token < query_start_loc[-1]
    # qk_norm_rope
    cos_sin: jax.Array  # bf16[T, 64]
    # write: owner pages (2**30 = dropped) and slots; write_runs (T % 16 != 0) scalar-prefetches these two
    pages: jax.Array  # i32[T]
    slots: jax.Array  # i32[T] pos % page
    # write_fp4_runs' 5 SMEM run tables (T % 16 == 0, else None)
    num_runs: jax.Array | None  # i32[1]
    run_page: jax.Array | None  # i32[max_runs]
    run_lo: jax.Array | None
    run_hi: jax.Array | None
    run_tok0: jax.Array | None
    # indexer (msa_indexer._class_scores plan_only)
    work: jax.Array  # i32[max_tiles * G]
    tile_info: jax.Array  # i32[max_tiles]
    seq_pages: jax.Array  # i32[S] (local pages of this DCP rank)
    nwork: jax.Array  # i32[1]
    col: jax.Array  # i32[T] score row of each token
    table: jax.Array  # i32[S * P] flat table (indexer and fused)
    # fused DCP attention (msa_dcp_fused.fused_attend_and_merge, packed + from_scores operands)
    sp: jax.Array  # i32[4 + rows_ahead] (rank, 0, 0, 0, ahead...)
    words: jax.Array  # i32[T, 3] (local_page, local_limit, base)
    attn_pos: jax.Array  # i32[1, 128] pos padded with -page
    attn_table: jax.Array  # the fused call's table (== table unless padded to a 128-word row)
    # Kernel A
    ka_valid: jax.Array  # bool[T] (mega_moe body's valid = ~is_padding[:T])
    # DCP 4 stage (cfg.dcp4; None otherwise): mkb.dcp4_stage._call's operands, i32[T, 1] each as it passes them
    local_page: jax.Array | None = None
    local_limit: jax.Array | None = None
    base: jax.Array | None = None
    # folded index heads (cfg.index_heads > 1): the score row of each (head, token), [G * T] head-major =
    # small_col[row_order] (msa.fold_index_heads rows; the served compose + col_lookup gather)
    col_rows: jax.Array | None = None
    # DCP 4 attention in the MKB layer (mkb.dcp4_layer): the head fold's source row of each folded index-q row in
    # the head-major [G * T] layout (fold_index_heads' gather source t * G + h as h * T + t), i32[G * T]; the slot
    # candidates' positions (jnp.tile(pos, G) padded to whole 128-row blocks with -page), i32[1, lanes]
    fold_src: jax.Array | None = None
    cand_pos: jax.Array | None = None
    # bool[]: no request of the step in the indexer's large class (cfg.dcp4: more than block_q / G = 64 query rows).
    # The MKB DCP 4 layer scores the small class only, so it serves exactly the steps where this holds; the caller
    # routes the others to the served path (TPU_MINIMAX_M3_MK_BACKBONE_ROUTE_LARGE, mkb_backbone.large_q_bound).
    small_ok: jax.Array | None = None
    # statics
    num_tokens: int = dataclasses.field(metadata=dict(static=True), default=0)
    max_runs: int = dataclasses.field(metadata=dict(static=True), default=0)
    max_tiles: int = dataclasses.field(metadata=dict(static=True), default=0)
    block_q: int = dataclasses.field(metadata=dict(static=True), default=8)
    q_pad: int = dataclasses.field(metadata=dict(static=True), default=0)
    write_fp4: bool = dataclasses.field(metadata=dict(static=True), default=True)
    pages_per_step: int = dataclasses.field(metadata=dict(static=True), default=128)  # indexer groups (pages<N>)
    # the served small-class call's v3 options (sorted items) and ring slots (cfg.dcp4: the gridless loop's config,
    # indexer_loop.plan_config)
    idx_opts: tuple = dataclasses.field(metadata=dict(static=True), default=())
    idx_slots: int = dataclasses.field(metadata=dict(static=True), default=0)


def write_fp4_step(num_tokens: int, cfg: PrologueCfg) -> bool:
    """Whether the step's write is msa_write.write_fp4_runs (run tables from XLA) rather than write_runs with the
    runs found in kernel (msa.write_fp4: runs_in_kernel and fp4_fits; bf16 128-wide heads assumed)."""
    return cfg.fp4 and msa._runs_in_kernel(num_tokens) and 0 < num_tokens <= msa_write._FP4_MAX_TOKENS \
        and num_tokens % 16 == 0


def _fused_operands(rank, seq_id, pos, valid, block_tables, *, num_tokens, max_num_seqs, cfg):
    """sp / words / pos / table exactly as fused_attend_and_merge builds them (packed, from_scores, the served
    effective_opt of this step)."""
    kv = cfg.kv_cache
    block_size = msa.page_size(kv)
    dcp = cfg.dcp
    pages_per_seq = block_tables.reshape(max_num_seqs, -1).shape[1]
    own_block = pos // block_size
    local_page = jnp.where(valid & (own_block % dcp == rank[0]), seq_id * pages_per_seq + own_block // dcp, -1)
    local_limit = pos % block_size + 1
    base = jnp.where(valid, seq_id * pages_per_seq, -1)
    opt = msa_dcp_fused.effective_opt(num_tokens)
    # The fused stage takes either the block scores (from_scores, the served "cs" form) or this rank's candidates
    # from MKB's candidates stage (LayerGeom.cands, the served c4 form: a separate candidates call). The operands
    # here are the same for both (sp / words / table; attn_pos is the candidates kernel's padded positions in
    # either form).
    if "pk" not in opt or "ai" in opt:
        raise NotImplementedError(f"prologue: the fused call's packed from-scores operands, got OPT {sorted(opt)}")
    pages_per_step, _ = msa_dcp_fused._groups(opt)
    tiles, _, _, _ = msa_dcp_fused._layout(num_tokens, cfg.topk, pages_per_step)
    ring = 1 + (msa_attention_lse._FP4_PREFETCH if cfg.fp4 else 1)
    if "pair" in opt:
        ring = 4
    table = page_table_lib.prefetch(block_tables, kv.shape[0])
    row = msa_attention_lse._TABLE_ROW
    rows_short = table.shape[0] % row
    stream_rows = "rows" in opt and not (rows_short and page_table_lib.is_packed(table))
    if stream_rows and rows_short:
        table = jnp.pad(table, (0, row - rows_short))
    window = pages_per_step * row
    rows_ahead = (ring if "rp" in opt and stream_rows and not page_table_lib.is_packed(table)
                  and table.shape[0] >= window else 0)
    ahead = []
    for d in range(rows_ahead):
        if d < tiles:
            b = base[d * msa_dcp_fused._BLOCK_Q]
            start = jnp.minimum(b // row * row, table.shape[0] - window)
            ahead.append(jnp.where(b >= 0, start, -1))
        else:
            ahead.append(jnp.asarray(-1, jnp.int32))
    sp = jnp.concatenate([rank, jnp.zeros((3,), jnp.int32)] + ([jnp.stack(ahead).astype(jnp.int32)] if ahead else []))
    words = jnp.stack([local_page, local_limit, base], axis=1).astype(jnp.int32)
    attn_pos = jnp.pad(pos, (0, msa_dcp._SLOT_ROWS - num_tokens), constant_values=-block_size)[None].astype(jnp.int32)
    return sp, words, attn_pos, table


def prologue(meta: StepMeta, *, T: int, cfg: PrologueCfg) -> StepPlan:
    """The layer-invariant operands of a decode step of `T` rows (T % 8 == 0; T <= msa_dcp_fused.MAX_TOKENS, or
    dcp4_stage.MAX_TOKENS with cfg.dcp4: decode tiles only)."""
    num_tokens = T
    seq_lens, block_tables, cu = meta.seq_lens, meta.block_tables, meta.query_start_loc
    max_num_seqs = seq_lens.shape[0]
    heads = cfg.index_heads
    if cfg.dcp4 and (cfg.dcp != dcp4_stage.DCP or not cfg.fp4):
        raise ValueError(f"prologue: dcp4 takes dcp={dcp4_stage.DCP} and 4-bit caches, got dcp={cfg.dcp}")
    if heads != 1 and not cfg.dcp4:
        raise NotImplementedError("prologue: folded index heads with the DCP 4 stage only")
    max_tokens = dcp4_stage.MAX_TOKENS if cfg.dcp4 else msa_dcp_fused.MAX_TOKENS
    # msa_dcp.candidates_dcp's decode test (the folded rows of all G heads)
    if num_tokens % 8 or num_tokens > max_tokens or msa_indexer.is_prefill_step(
            heads * num_tokens, max_num_seqs, heads * cfg.decode_rows):
        raise ValueError(f"prologue: decode steps of whole 8-row tiles, got T={num_tokens} (S={max_num_seqs})")
    rank = msa_dcp.rank_array(meta.dcp_rank)
    block_size = msa.page_size(cfg.kv_cache)
    seq_id, pos, valid = msa.token_positions(num_tokens, seq_lens, cu)

    # write (msa_dcp.msa_write_and_candidates_dcp -> msa.write_fp4)
    bt2 = block_tables.reshape(max_num_seqs, -1)
    pages = msa_dcp.owner_pages(bt2, seq_id, pos, valid, block_size=block_size, rank=rank[0], dcp=cfg.dcp)
    slots = pos % block_size
    fp4w = write_fp4_step(num_tokens, cfg)
    max_runs = msa_write.max_write_runs(num_tokens, max_num_seqs, block_size)
    runs = (None,) * 5
    if fp4w:
        num_runs, *tables = msa_write.token_runs(pages, slots, cfg.kv_cache.shape[0], max_runs)
        runs = (num_runs[None], *tables)

    # indexer (msa_dcp.candidates_dcp -> msa._block_scores -> msa_indexer.block_scores -> class_plan.small; G > 1
    # heads: msa.partial_block_scores(shards=1) -> _partial_block_scores_folded, G * T rows, cu * G)
    local_lens = msa_dcp.local_seq_lens(seq_lens, block_size=block_size, rank=rank[0], dcp=cfg.dcp)
    plan = msa_indexer.class_plan(
        jnp.zeros((heads * num_tokens, 1, cfg.index_cache.shape[-1]), jnp.bfloat16), cfg.index_cache, local_lens,
        block_tables, heads * cu, meta.request_distribution[2], fp8_q=False, **msa.block_score_options(heads))
    # DCP 4 above 128 folded rows (T >= 65 at G = 2): the served class_plan has max_large = G * T // 129 >= 1 (no
    # INDEXER_DECODE_TIGHT in the served c48 / c56 env), so block_scores compiles the large class inside
    # lax.cond(any(is_large)); a decode request has G * decode_rows <= block_q folded rows, so the large branch
    # never runs and the small plan below is what the served step scores with (DECODE_TIGHT rows32 drops the
    # large class and leaves this small plan unchanged at 16-row tiles; tests/.../test_mkb_prologue_dcp4.py).
    if (plan.max_large and not cfg.dcp4) or not plan.token_major:
        raise NotImplementedError("prologue: decode steps scored by token-major small tiles only")
    if cfg.dcp4 and heads * cfg.decode_rows > msa.block_score_options(heads)["block_q"]:
        raise NotImplementedError("prologue: decode requests past the small class's block_q")
    small = plan.small.keywords
    ip = plan.small(plan_only=True)
    col_rows = fold_src = cand_pos = None
    if heads > 1:
        _, rows = msa.fold_index_heads(jnp.zeros((num_tokens, heads, 1), jnp.bfloat16), local_lens, cu)
        row_order = rows.reshape(-1)
        # block_scores' col_lookup (INDEXER_COL_LOOKUP) or plain gather: the same indices
        if row_order.shape[0] <= msa_indexer._COL_LOOKUP_MAX_ROWS:
            col_rows = msa_indexer.lookup(ip.col, row_order.astype(ip.col.dtype))
        else:
            col_rows = ip.col[row_order]

    if heads > 1 and cfg.dcp4:
        # The fold's own source rows: fold the flat row ids (low / high byte per lane, exact in bf16 under the
        # gather and the K25 one-hot alike) through the served fold_index_heads.
        ids = jnp.arange(num_tokens * heads, dtype=jnp.int32).reshape(num_tokens, heads, 1)
        pair = jnp.concatenate([ids % 256, ids // 256], axis=2).astype(jnp.bfloat16)
        folded, _ = msa.fold_index_heads(pair, local_lens, cu)
        src = folded[:, 0].astype(jnp.int32) + 256 * folded[:, 1].astype(jnp.int32)  # t * G + h
        fold_src = (src % heads) * num_tokens + src // heads
        lanes = -(-heads * num_tokens // msa_dcp._SLOT_ROWS) * msa_dcp._SLOT_ROWS
        cand_pos = jnp.pad(jnp.tile(pos, heads), (0, lanes - heads * num_tokens),
                           constant_values=-block_size)[None].astype(jnp.int32)

    stage = (None,) * 3
    if cfg.dcp4:
        local_page, local_limit, base, table = dcp4_stage.step_operands(
            rank, seq_lens, block_tables, cu, num_tokens=num_tokens, kv_cache=cfg.kv_cache, dcp=cfg.dcp)
        stage = (local_page[:, None], local_limit[:, None], base[:, None])
        sp = words = attn_pos = None
        attn_table = dcp4_stage.stage_table(table)
    else:
        sp, words, attn_pos, attn_table = _fused_operands(rank, seq_id, pos, valid, block_tables,
                                                          num_tokens=num_tokens, max_num_seqs=max_num_seqs,
                                                          cfg=cfg)
    cos_sin = jnp.take(meta.cos_sin_cache, meta.positions.reshape(-1).astype(jnp.int32), axis=0, mode="clip")
    if meta.is_padding is None:
        ka_valid = jnp.ones((num_tokens,), jnp.bool_)
    else:
        ka_valid = jnp.logical_not(meta.is_padding.reshape(-1)[:num_tokens])
    return StepPlan(
        seq_id=seq_id, pos=pos, valid=valid, cos_sin=cos_sin, pages=pages, slots=slots.astype(jnp.int32),
        num_runs=runs[0], run_page=runs[1], run_lo=runs[2], run_hi=runs[3], run_tok0=runs[4],
        work=ip.work, tile_info=ip.tile_info, seq_pages=ip.seq_pages, nwork=ip.nwork, col=ip.col, table=ip.table,
        sp=sp, words=words, attn_pos=attn_pos, attn_table=attn_table, ka_valid=ka_valid,
        local_page=stage[0], local_limit=stage[1], base=stage[2], col_rows=col_rows, fold_src=fold_src,
        cand_pos=cand_pos, small_ok=jnp.logical_not(jnp.any(plan.is_large)) if cfg.dcp4 else None, idx_opts=tuple(sorted(dict(ip.v3_options).items())) if ip.v3_options else (),
        idx_slots=int(ip.slots or 0),
        num_tokens=num_tokens, max_runs=max_runs if fp4w else 0, max_tiles=small["max_tiles"],
        block_q=small["block_q"], q_pad=plan.small.keywords.get("q_pad", small["block_q"]), write_fp4=fp4w,
        pages_per_step=small["pages_per_step"])


# Task-brief names.
StepPrologue = StepPlan
build_step_prologue = prologue
