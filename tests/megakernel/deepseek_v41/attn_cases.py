# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Synthetic attention cases for the DeepSeek-V4.1 megakernel attention
phases, and the stock kernels run on the same inputs as the oracle.

A case is ``requests`` requests of ``group`` rows at consecutive positions
ending near ``context``: SWA word pages holding every request's window (this
step's rows left stale, as the pools are before the commit), a compressed
pool of CSA2 records (``encode_csa2_kv`` of random BF16 latents) and each
row's selected records (ascending, the stock contract).
"""

from __future__ import annotations

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np

from vllm_torchtpu.megakernel.deepseek_v41.kernels import attn_core

SWA_PAGE = attn_core.SWA_PAGE
TOPK = attn_core.TOPK
LANES = attn_core.LANES


@dataclasses.dataclass
class Case:
    spec: attn_core.CoreSpec
    positions: np.ndarray  # [rows]
    swa_pages: np.ndarray  # [requests, pages]: the full SWA page table
    swa_min: np.ndarray  # [requests]
    main_pages: np.ndarray  # [requests, main_columns]
    ids: np.ndarray  # [rows, 512] logical, -1 past count
    counts: np.ndarray  # [rows]
    swa_pool: jax.Array  # [pages, 128, 128] int32, this step's rows stale
    swa_pool_published: jax.Array  # the same with this step's rows written
    words: jax.Array | None  # [records, 128] int32
    scales: jax.Array | None  # [records] f32
    q: jax.Array  # [rows, 64, 512] bf16 (all heads)
    kv_new: jax.Array  # [rows, 512] bf16
    sink: jax.Array  # [64] f32
    rope_rows: jax.Array  # [rows, 64] f32


def _pack_swa_tokens(values: np.ndarray) -> np.ndarray:
    """BF16 [2n, 512] tokens -> word rows [4n, 128]: word f of pair j holds
    feature f of token 2j (low half) and 2j + 1 (high half)."""
    bits = values.view(np.uint16).astype(np.uint32)
    words = bits[0::2] | (bits[1::2] << 16)  # [n, 512]
    return words.view(np.int32).reshape(-1, 128)


def _write_swa(pool: np.ndarray, page: int, offset: int, token: np.ndarray):
    """Write one BF16 [512] token at ``offset`` of SWA ``page`` (word view)."""
    rows = pool[page].reshape(SWA_PAGE // 2, 512).view(np.uint32)
    bits = token.view(np.uint16).astype(np.uint32)
    pair, high = divmod(offset, 2)
    if high:
        rows[pair] = (rows[pair] & 0xFFFF) | (bits << 16)
    else:
        rows[pair] = (rows[pair] & 0xFFFF0000) | bits


def build_case(
    spec: attn_core.CoreSpec,
    context: int,
    *,
    seed: int = 0,
    swa_min: int = 0,
    dense_ids: bool = False,
    pool_slack: int = 3,
) -> Case:
    """Requests whose last row sits at ``context - 1`` (plus a small random
    offset); ``dense_ids`` selects every visible record when they fit."""
    rng = np.random.default_rng(seed)
    requests, group = spec.requests, spec.group
    ends = context - 1 - rng.integers(0, 64, requests)
    positions = (ends[:, None] - group + 1 + np.arange(group)[None, :]).reshape(-1)
    positions = positions.astype(np.int32)
    # SWA: random distinct physical pages per logical page (page 0 unused).
    table_columns = int(positions.max()) // SWA_PAGE + 1
    swa_total = 1 + requests * table_columns
    perm = rng.permutation(np.arange(1, swa_total))
    swa_pages = perm.reshape(requests, table_columns).astype(np.int32)
    tokens = rng.standard_normal((swa_total * SWA_PAGE, 512)).astype(jnp.bfloat16)
    pool = np.stack(
        [
            _pack_swa_tokens(tokens[p * SWA_PAGE : (p + 1) * SWA_PAGE])
            for p in range(swa_total)
        ]
    )
    published = pool.copy()
    kv_new = rng.standard_normal((spec.rows, 512)).astype(jnp.bfloat16)
    for t, p in enumerate(positions):
        b = t // group
        _write_swa(published, swa_pages[b, p // SWA_PAGE], p % SWA_PAGE, kv_new[t])
    # Compressed records.
    words = scales = None
    ids = np.full((spec.rows, TOPK), -1, np.int32)
    counts = np.zeros((spec.rows,), np.int32)
    main_pages = np.zeros((requests, spec.main_columns), np.int32)
    if spec.has_main:
        lengths = (positions + 1) // spec.ratio
        page = spec.main_page
        cols = int(lengths.max()) // page + 1
        assert cols <= spec.main_columns, (cols, spec.main_columns)
        total_pages = requests * spec.main_columns + pool_slack
        main_pages = (
            rng.permutation(total_pages)[: requests * spec.main_columns]
            .reshape(requests, spec.main_columns)
            .astype(np.int32)
        )
        key = jax.random.PRNGKey(seed)
        latent = (
            jax.random.normal(key, (total_pages * page, 512), jnp.float32)
            * jax.random.uniform(
                jax.random.fold_in(key, 1),
                (total_pages * page, 1),
                jnp.float32,
                0.01,
                4.0,
            )
        ).astype(jnp.bfloat16)
        from vllm_torchtpu.kernels.deepseek_v41.csa2.cache import encode_csa2_kv

        words, scales = encode_csa2_kv(latent)
        for t in range(spec.rows):
            visible = int(lengths[t])
            if dense_ids or visible <= TOPK:
                chosen = np.arange(min(visible, TOPK))
            else:
                chosen = np.sort(rng.choice(visible, TOPK, replace=False))
            ids[t, : chosen.size] = chosen
            counts[t] = chosen.size
    key = jax.random.PRNGKey(seed + 7)
    q = jax.random.normal(key, (spec.rows, 64, 512), jnp.float32).astype(jnp.bfloat16)
    sink = jax.random.normal(jax.random.fold_in(key, 1), (64,), jnp.float32)
    angles = rng.uniform(0, 2 * np.pi, (spec.rows, 32))
    rope_rows = np.concatenate([np.cos(angles), np.sin(angles)], axis=1).astype(
        np.float32
    )
    return Case(
        spec=spec,
        positions=positions,
        swa_pages=swa_pages,
        swa_min=np.full((requests,), swa_min, np.int32),
        main_pages=main_pages,
        ids=ids,
        counts=counts,
        swa_pool=jnp.asarray(pool),
        swa_pool_published=jnp.asarray(published),
        words=words,
        scales=scales,
        q=q,
        kv_new=jnp.asarray(kv_new),
        sink=sink,
        rope_rows=jnp.asarray(rope_rows),
    )


def physical_records(case: Case) -> np.ndarray:
    spec = case.spec
    page = spec.main_page
    rows = np.arange(spec.rows) // spec.group
    logical = np.maximum(case.ids, 0)
    phys = case.main_pages[rows[:, None], logical // page] * page + logical % page
    return np.where(case.ids >= 0, phys, -1).astype(np.int32)


def window_pages(positions, table, spec):
    """``(first, pages)``: per request the logical page holding max(0, p0 -
    127) and the physical pages of the ``spec.swa_columns`` logical pages
    from it (clipped to the table), from the full SWA page table."""
    p0 = positions.reshape(spec.requests, spec.group)[:, 0]
    first = (np.maximum(p0 - 127, 0) // SWA_PAGE).astype(np.int32)
    cols = np.minimum(first[:, None] + np.arange(spec.swa_columns), table.shape[1] - 1)
    return first, np.take_along_axis(table, cols, axis=1).astype(np.int32)


def kernel_inputs(case: Case, rank: int, heads: int = 8):
    """Inputs of ``attn_core.core_call`` for this rank's heads (selections
    past a row's count padded with id 0, a valid record)."""
    spec = case.spec
    if spec.resolve == "physical":
        records = np.maximum(physical_records(case), 0)
    else:
        records = np.maximum(case.ids, 0)
    first, window = window_pages(case.positions, case.swa_pages, spec)
    scalars = {
        "positions": jnp.asarray(case.positions),
        "live": jnp.array([spec.requests], jnp.int32),
        "swa_pages": jnp.asarray(window.reshape(-1)),
        "swa_first": jnp.asarray(first),
        "swa_min": jnp.asarray(case.swa_min),
        "counts": jnp.asarray(case.counts),
        "main_pages": jnp.asarray(case.main_pages.reshape(-1)),
        "records": jnp.asarray(records.reshape(-1)),
    }
    vmem = {
        "q": case.q[:, rank * heads : (rank + 1) * heads],
        "kv_new": case.kv_new.astype(jnp.float32),
        "rope_rows": case.rope_rows,
        "lanes": jnp.asarray(np.maximum(case.ids, 0)),
        "sink": case.sink[rank * heads : (rank + 1) * heads, None],
    }
    hbm = {"swa": case.swa_pool, "words": case.words, "scales": case.scales}
    return scalars, vmem, hbm


def stock_inverse_rope(rope_rows):
    """The stock CSA2 inverse-rotation table (``csa2_adapter._inverse_rope``)
    from the gathered [rows, 64] cos/sin rows."""
    table = rope_rows.astype(jnp.float32)
    rows = table.shape[0]
    cos = jnp.concatenate(
        (jnp.ones((rows, 64)), jnp.repeat(table[:, :32], 2, axis=1)), axis=1
    )
    sin = jnp.repeat(table[:, 32:], 2, axis=1)
    sin *= jnp.where(jnp.arange(64) % 2 == 0, 1.0, -1.0)
    sin = jnp.concatenate((jnp.zeros((rows, 64)), sin), axis=1)
    return jnp.stack((cos, sin), axis=1)


def stock_attention(case: Case) -> np.ndarray:
    """The stock CSA2 kernel (64 heads) on the case: SWA metadata from the
    page table, records gathered by the stock SparseCore gather."""
    from vllm_torchtpu.kernels.deepseek_v41.csa2.cache import (
        gather_csa2_kv_sc,
        prepare_swa_metadata,
    )
    from vllm_torchtpu.kernels.deepseek_v41.csa2.csa2 import csa2

    spec = case.spec
    starts = jnp.arange(spec.requests + 1, dtype=jnp.int32) * spec.group
    positions = jnp.asarray(case.positions)
    metadata, _, _ = prepare_swa_metadata(
        jnp.asarray(case.swa_pages),
        starts,
        positions,
        jnp.asarray(case.swa_min),
        page_size=SWA_PAGE,
        page_stride=SWA_PAGE,
        row_offset=0,
    )
    rope = stock_inverse_rope(case.rope_rows)
    bq = 6 if spec.rows <= 384 else 16
    if not spec.has_main:
        out = csa2(
            case.q,
            None,
            None,
            case.swa_pool_published,
            starts,
            positions,
            case.sink,
            rope,
            swa_metadata=metadata,
            scale=spec.scale,
            bq=bq,
        )
        return np.asarray(out.astype(jnp.float32))
    records = jnp.asarray(physical_records(case))
    words, scales = gather_csa2_kv_sc(case.words, case.scales, records)
    out = csa2(
        case.q,
        words,
        scales,
        case.swa_pool_published,
        starts,
        positions,
        case.sink,
        rope,
        swa_metadata=metadata,
        main_lengths=jnp.asarray(case.counts),
        compress_ratio=spec.ratio,
        scale=spec.scale,
        bq=bq,
    )
    return np.asarray(out.astype(jnp.float32))


def with_rows(case: Case, q, kv_new) -> Case:
    """``case`` with this step's queries [rows, 64, 512] and SWA rows [rows,
    512] (BF16) replaced, the published SWA pool rebuilt from them."""
    spec = case.spec
    kv = np.asarray(jnp.asarray(kv_new, jnp.bfloat16))
    published = np.asarray(case.swa_pool).copy()
    for t, p in enumerate(case.positions):
        b = t // spec.group
        _write_swa(published, case.swa_pages[b, p // SWA_PAGE], p % SWA_PAGE, kv[t])
    return dataclasses.replace(
        case,
        q=jnp.asarray(q, jnp.bfloat16),
        kv_new=jnp.asarray(kv),
        swa_pool_published=jnp.asarray(published),
    )


def owner_rows(spec, values) -> np.ndarray:
    """Per-row ``values`` [requests * group, ...] in the attention-DP layout of
    sublayer ``spec``: each owner's rows in its row order, padded to the
    owned rows, owners concatenated ([ranks * owned rows, ...], to shard
    over the mesh axis)."""
    values = np.asarray(values)
    own = spec.core.rows
    out = np.zeros((spec.ranks * own, *values.shape[1:]), values.dtype)
    for t in range(values.shape[0]):
        d, i = spec.exchange.placement(t)
        out[d * own + i] = values[t]
    return out


def owner_inputs(spec, scalars, vmem, hbm):
    """``(scalars, vmem, hbm)`` of a TP8-layout case with the core's own rows
    (``counts``, ``records``, ``lanes`` and kept rows) in the attention-DP
    layout of sublayer ``spec``."""
    rows = spec.requests * spec.group
    scalars, vmem, hbm = dict(scalars), dict(vmem), dict(hbm)
    for name in ("counts", "records"):
        if name in scalars:
            flat = np.asarray(scalars[name]).reshape(rows, -1)
            scalars[name] = jnp.asarray(owner_rows(spec, flat).reshape(-1))
    vmem["lanes"] = jnp.asarray(owner_rows(spec, np.asarray(vmem["lanes"])))
    for name in ("kept_words", "kept_scales"):
        if hbm.get(name) is not None:
            hbm[name] = jnp.asarray(owner_rows(spec, np.asarray(hbm[name])))
    return scalars, vmem, hbm


def own_rows(case: Case, rank: int, ranks: int, requests: int) -> np.ndarray:
    """Step rows of the ``requests`` request slots of ``rank`` under full DP
    (requests ``b % ranks == rank`` in order; slots past them repeat the last,
    or request 0 if it owns none)."""
    group = case.spec.group
    owned = list(range(rank, case.spec.requests, ranks)) or [0]
    owned += [owned[-1]] * (requests - len(owned))
    return (np.asarray(owned)[:, None] * group + np.arange(group)).reshape(-1)


def own_case(case: Case, spec: attn_core.CoreSpec, rank: int, ranks: int) -> Case:
    """Rank ``rank``'s case under full DP: the rows of its requests
    (:func:`own_rows`, ``spec.requests`` slots), pools and sink shared."""
    rows = own_rows(case, rank, ranks, spec.requests)
    reqs = rows[:: spec.group] // case.spec.group
    return dataclasses.replace(
        case,
        spec=spec,
        positions=case.positions[rows],
        swa_pages=case.swa_pages[reqs],
        swa_min=case.swa_min[reqs],
        main_pages=case.main_pages[reqs],
        ids=case.ids[rows],
        counts=case.counts[rows],
        q=case.q[rows],
        kv_new=case.kv_new[rows],
        rope_rows=case.rope_rows[rows],
    )


def own_inputs(case: Case, spec: attn_core.CoreSpec, ranks: int, new=None):
    """``(scalars, vmem, hbm, rows)`` of the full-DP core ``spec`` (64 heads,
    one owner) on every rank: each rank's :func:`own_case` inputs concatenated
    over ranks (to shard over the mesh axis; ``live`` its own requests), the
    shared pools once; ``rows`` [ranks, spec.rows] the step rows of each.
    ``new``: the step's ``(new_words, new_scales)`` [rows, 128] per step row
    (:func:`with_new_records`), placed by each rank's rows."""
    parts, rows = [], []
    for rank in range(ranks):
        sub = own_case(case, spec, rank, ranks)
        scalars, vmem, hbm = kernel_inputs(sub, 0, heads=spec.heads)
        live = len(range(rank, case.spec.requests, ranks))
        scalars["live"] = jnp.array([live], jnp.int32)
        r = own_rows(case, rank, ranks, spec.requests)
        if new is not None:
            pad = -(-spec.rows // 8) * 8
            for name, value in zip(("new_words", "new_scales"), new):
                value = np.asarray(value)
                local = np.zeros((pad, *value.shape[1:]), value.dtype)
                local[: spec.rows] = value[r]
                hbm[name] = local
        parts.append((scalars, vmem, hbm))
        rows.append(r)

    def cat(i, name):
        return jnp.asarray(np.concatenate([np.asarray(p[i][name]) for p in parts]))

    scalars = {k: cat(0, k) for k in parts[0][0]}
    vmem = {"lanes": cat(1, "lanes"), "sink": parts[0][1]["sink"]}
    hbm = dict(parts[0][2])
    for name in ("new_words", "new_scales"):
        if name in hbm:
            hbm[name] = cat(2, name)
    return scalars, vmem, hbm, np.stack(rows)


STALE_WORD = 0x7F7F7F7F  # four E4M3 NaN bytes


def with_new_records(case: Case, seed: int = 0):
    """``case`` where every row also selects all visible records its request
    emits this step (a row at position ``p`` emits record ``(p + 1) // ratio
    - 1`` when ``(p + 1) % ratio == 0``), as the step after a real compressor
    looks: returns ``(case, stale_words, stale_scales, new_words,
    new_scales)``. ``case`` keeps the published pool (the stock oracle's: the
    step's records written before attending); the stale pool holds NaN words
    and scales at those records' rows (the commit has not written them);
    ``new_words`` [rows, 128] int32 / ``new_scales`` [rows, 128] FP32 hold
    each emitting row's record (the compressor's handoff rows)."""
    spec = case.spec
    group, ratio, page = spec.group, spec.ratio, spec.main_page
    rng = np.random.default_rng(seed)
    ids, counts = case.ids.copy(), case.counts.copy()
    for t in range(spec.rows):
        p0 = int(case.positions[t // group * group])
        visible = (int(case.positions[t]) + 1) // ratio
        new = np.arange(p0 // ratio, visible)
        if new.size == 0:
            continue
        old = ids[t, : counts[t]]
        old = old[old < p0 // ratio]
        room = TOPK - new.size
        if old.size > room:
            old = np.sort(rng.choice(old, room, replace=False))
        chosen = np.concatenate([old, new]).astype(np.int32)
        ids[t] = -1
        ids[t, : chosen.size] = chosen
        counts[t] = chosen.size
    case = dataclasses.replace(case, ids=ids, counts=counts)
    words = np.asarray(case.words).copy()
    scales = np.asarray(case.scales).copy()
    rows = -(-spec.rows // 8) * 8
    new_words = np.zeros((rows, LANES), np.int32)
    new_scales = np.zeros((rows, LANES), np.float32)
    stale_words, stale_scales = words.copy(), scales.copy()
    for t in range(spec.rows):
        p = int(case.positions[t])
        if (p + 1) % ratio:
            continue
        j = (p + 1) // ratio - 1
        row = int(case.main_pages[t // group, j // page]) * page + j % page
        new_words[t] = words[row]
        new_scales[t] = scales[row]
        stale_words[row] = STALE_WORD
        stale_scales[row] = np.nan
    return (
        case,
        jnp.asarray(stale_words),
        jnp.asarray(stale_scales),
        jnp.asarray(new_words),
        jnp.asarray(new_scales),
    )
