# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""QSA cache writes after a Qwen3.8 whole-step megakernel call.

The whole-step kernel attends each QSA layer's own step tokens from VMEM and writes no
cache. Afterwards, in the same JAX callable, every QSA layer's step tokens are written
through the stock writer sequence (`pooled_qsa.qsa_cache_writes`, the code
`_pooled_qsa` runs) from the kernel's k / v / raw-indexer-key projections, so the pool
holds the bytes the stock layers would have left for the same projections: main K/V
(FP8-quantised, paired head slot), the completed groups' compressed keys (packed slot)
and the ring rows + tags, verify drafts included.
"""

from __future__ import annotations

import dataclasses
import math
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from vllm_torchtpu import envs
from vllm_torchtpu.kernels.qwen4_exp.pooled_qsa import (
    compressed_pairs,
    main_slot_rows,
    qsa_cache_writes,
    write_compressed,
    write_compressed_pairs,
    write_compressed_pairs_unique,
    write_main_cache,
    write_main_rows,
)
from vllm_torchtpu.kernels.qwen4_exp.qsa import (
    _indexer_updates,
    _token_metadata,
    produce_kv,
    quantize_kv,
    token_meta,
    uniform_token_meta,
)
from vllm_torchtpu.kernels.qwen4_exp.qsa_rpa import pack_rows
from vllm_torchtpu.kernels.qwen4_exp.qsa_state import (
    read_ring_and_tags,
    write_ring_and_tags,
)
from vllm_torchtpu.kernels.qwen4_exp.step_cache_write import (
    write_step_cache,
    write_verify_step_cache,
)

from .qwen38_wholestep_inputs import ring_page_ids, select_stack, writer_page_lookups


@dataclasses.dataclass(frozen=True)
class QSALayerCache:
    """Static per-QSA-layer cache addressing (`Qwen4ExpQSA.bind_pool` keywords)."""

    compressed_slot: int = 0
    main_slot: int = -1
    k_scale: float = 1.0
    v_scale: float = 1.0
    # The main cache group (`main_cache_name`): paired layers (main_slot >= 0)
    # sharing it write the two head pairs of the same rows.
    main_group: str = ""


def wholestep_qsa_writes(
    pool: Any,
    rows: list[tuple[Any, Any, Any]],
    norms: list[tuple[Any, Any]],
    tables: list[tuple[Any, Any, Any]],
    layers: list[QSALayerCache],
    positions: Any,
    trig: Any,
    starts: Any,
    context: Any,
    *,
    compress_ratio: int,
    norm_eps: float,
    rotary_dim: int,
    max_query_len: int,
    num_requests: int | None = None,
    batched: bool = True,
    dcp: tuple[Any, int] | None = None,
    compressed_dcp: tuple[Any, int] | None = None,
    ring_tags: tuple[Any, Any] | None = None,
    ring_ids: Any = None,
    trig_rows: Any = None,
    uniform_rows: int = 0,
    step_pages: Any = None,
) -> Any:
    """Write every QSA layer's step tokens, in layer order; returns the pool.

    rows[i]: layer i's `(key, value, index_k)` projections `[T, kv*D]`, `[T, kv*D]`,
      `[T, index_dim]` (the raw indexer key: `index_qk[:, -index_dim:]`).
    norms[i]: `(k_norm, index_k_norm)` weights. tables[i]: the runner's flat
      `(ring_ids, main_table, compressed_table)` of layer i's cache groups.
    num_requests: the kernel's static request count (`M // T`). Requests past it are
    idle
      padding (the driver calls the kernel only for steps that fit its bucket), so they
      are
      cropped before the writers rather than read, merged and written back as no-ops.
    batched: one ring read / write and one (vmapped) indexer update for all layers, the
      token metadata once (`_batched_writes`); same bytes as the per-layer stock sequence.
      The fused-writer path (`VLLM_TPU_QSA_FUSED_KV_WRITE`) keeps the per-layer sequence.
    dcp: `(rank int32 [1], size)` under VLLM_TPU_QSA_MAIN_KV_DCP: main K/V rows go only to
      their owner rank (`qsa_cache_writes`' rule); compressed keys and rings stay replicated
      unless `compressed_dcp` (VLLM_TPU_QSA_COMPRESSED_DCP, the same pair): then each rank writes
      only its owned groups' compressed keys.
    ring_tags: the layers' ring rows and tags `[L * num_requests, ...]` as
      `read_ring_and_tags` returned them before the kernel (`qsa_step_inputs`), read
      again otherwise: nothing writes a ring page in between, and idle requests' rows
      (null page there) are neither read nor written by the updates. The rows of a
      request with no context may be zeros (the kernel's `qsa_ring`): every update
      masks them (`_indexer_updates`). Batched / stacked writers only.
    ring_ids: `ring_page_ids(ring tables, len(context), nreq)` when the caller already
      has it (shared with `qsa_step_inputs`).
    trig_rows: `trig[positions]` (or longer: its first rows are used) when the caller
      already gathered it (`qsa_step_inputs`' `rope_rows`). Stacked writer only.
    uniform_rows: T > 0 for a uniform verify step (`uniform_token_meta`: the live
      requests are the first rows, T tokens each). Stacked writer only.
    step_pages: `writer_page_lookups(tables, context, num_requests, block)` when the
      caller has it (`qsa_step_inputs(writer_pages=True)`); the verify writer's.
    """
    n = len(context)
    nreq = n if num_requests is None else min(n, num_requests)
    if ring_tags is not None:
        assert num_requests is not None, "ring_tags rows are per kernel request"
        ring_tags = tuple(
            x.reshape(len(layers), num_requests, -1)[:, :nreq].reshape(
                len(layers) * nreq, -1
            )
            for x in ring_tags
        )
    if uniform_rows:
        if step_pages is None:
            step_pages = writer_page_lookups(
                tables, context, nreq, pool.shape[1], dcp=dcp, null_page=len(pool)
            )
        step_pages = step_pages[:, :, :nreq]
    context, starts = context[:nreq], starts[: nreq + 1]
    if ring_ids is None:
        ring_ids = ring_page_ids([r for r, _, _ in tables], n, nreq)
    tables = [
        (ring_ids[o], m.reshape(n, -1)[:nreq], c.reshape(n, -1)[:nreq])
        for o, (_, m, c) in enumerate(tables)
    ]
    if batched and not envs.VLLM_TPU_QSA_FUSED_KV_WRITE:
        if _verify_ok(
            pool, layers, compress_ratio, dcp, compressed_dcp, ring_tags, uniform_rows
        ):
            return _verify_writes(
                pool,
                rows,
                norms,
                tables,
                layers,
                positions,
                trig,
                starts,
                context,
                compress_ratio=compress_ratio,
                norm_eps=norm_eps,
                rotary_dim=rotary_dim,
                ring_tags=ring_tags,
                trig_rows=None if trig_rows is None else trig_rows[: len(positions)],
                step_pages=step_pages,
            )
        if _stacked_ok(pool, layers, len(positions)):
            return _stacked_writes(
                pool,
                rows,
                norms,
                tables,
                layers,
                positions,
                trig,
                starts,
                context,
                compress_ratio=compress_ratio,
                norm_eps=norm_eps,
                rotary_dim=rotary_dim,
                dcp=dcp,
                compressed_dcp=compressed_dcp,
                ring_tags=ring_tags,
                trig_rows=None if trig_rows is None else trig_rows[: len(positions)],
                uniform_rows=uniform_rows,
                step_pages=step_pages,
            )
        return _batched_writes(
            pool,
            rows,
            norms,
            tables,
            layers,
            positions,
            trig,
            starts,
            context,
            compress_ratio=compress_ratio,
            norm_eps=norm_eps,
            rotary_dim=rotary_dim,
            dcp=dcp,
            compressed_dcp=compressed_dcp,
            ring_tags=ring_tags,
        )
    for (key, value, index_k), (nk, nik), (ring, main, comp), lay in zip(
        rows, norms, tables, layers, strict=True
    ):
        k, v = produce_kv(key, value, nk, positions, trig, norm_eps, rotary_dim)
        pool, _, _, _ = qsa_cache_writes(
            pool,
            k,
            v,
            index_k,
            positions,
            nik,
            trig,
            starts,
            context,
            ring,
            main,
            comp,
            compress_ratio=compress_ratio,
            norm_eps=norm_eps,
            rotary_dim=rotary_dim,
            k_scale=lay.k_scale,
            v_scale=lay.v_scale,
            compressed_slot=lay.compressed_slot,
            main_slot=lay.main_slot,
            max_query_len=max_query_len,
            dcp=dcp,
            compressed_dcp=compressed_dcp,
        )
    return pool


def _batched_writes(
    pool,
    rows,
    norms,
    tables,
    layers,
    positions,
    trig,
    starts,
    context,
    *,
    compress_ratio,
    norm_eps,
    rotary_dim,
    dcp=None,
    compressed_dcp=None,
    ring_tags=None,
):
    """`qsa_cache_writes`' unfused sequence for all layers at once.

    Each layer's main K/V and compressed keys still go through their own writer (paired
    /
    packed slots of shared pages need the stock writers' read-modify-write), but the
    ring
    rows (one page per layer and request, disjoint) are read and written by one call
    each,
    and the indexer update runs once over a stacked layer axis. No layer reads what
    another
    layer writes in a step, so the pool ends with the stock per-layer bytes.
    """
    nreq, L = len(context), len(layers)
    active = starts[1:] > starts[:-1]
    slots = jnp.where(active, jnp.arange(nreq, dtype=jnp.int32), -1)
    req, logical, valid = _token_metadata(len(positions), starts, context)
    fp8 = pool.dtype == jnp.float8_e4m3fn
    main_valid, span = valid, pool.shape[1]
    if dcp is not None:  # `qsa_cache_writes`' owner rule
        rank, size = dcp
        span = size * pool.shape[1]
        owner = (logical // pool.shape[1]) % size
        main_valid = valid & (owner == rank.reshape(()).astype(owner.dtype))
    for (key, value, _), (nk, _), (_, main, _), lay in zip(
        rows, norms, tables, layers, strict=True
    ):
        k, v = produce_kv(key, value, nk, positions, trig, norm_eps, rotary_dim)
        page = jnp.where(main_valid, main[req, logical // span], len(pool))
        packed = pack_rows(k, v, fp8=fp8, k_scale=lay.k_scale, v_scale=lay.v_scale)
        slot_kw = {"slot": lay.main_slot} if lay.main_slot >= 0 else {}
        pool = write_main_cache(pool, packed, page, logical, main_valid, **slot_kw)
    raw = jnp.stack([r[2] for r in rows])
    ring_rows = math.ceil(compress_ratio / 8) * 8
    ids = jnp.concatenate([t[0] for t in tables])
    ring, tags = (
        ring_tags
        if ring_tags is not None
        else read_ring_and_tags(pool, ids, ring_rows * raw.shape[-1], ring_rows * 2)
    )
    ring = ring.reshape(L, nreq, ring_rows, -1)
    tags = tags.reshape(L, nreq, ring_rows, 2)
    # Ring row r is request r's (`slots` is r or -1), so the ring updates are selects.
    update = jax.vmap(
        lambda raw, ring, tags, nik: _indexer_updates(
            raw,
            positions,
            ring,
            tags,
            nik,
            trig,
            starts,
            context,
            slots,
            compress_ratio,
            norm_eps,
            rotary_dim,
            rows_are_slots=True,
        )
    )
    completed, complete, _, _, ring, tags = update(
        raw, ring, tags, jnp.stack([n[1] for n in norms])
    )
    for o, ((_, _, comp), lay) in enumerate(zip(tables, layers, strict=True)):
        pool = write_compressed(
            pool,
            completed[o],
            complete[o],
            req,
            logical,
            starts,
            context,
            comp,
            compress_ratio,
            lay.compressed_slot,
            **({"dcp": compressed_dcp} if compressed_dcp is not None else {}),
        )
    ids = jnp.where(jnp.tile(active, L), ids, 0)
    return write_ring_and_tags(
        pool, ring.reshape(L * nreq, -1), tags.reshape(L * nreq, -1), ids
    )


def _take_layers(x, idx):
    """`x[idx]` for static layer indices; a strided slice when they are evenly spaced
    (an index array is a gather)."""
    step = idx[1] - idx[0] if len(idx) > 1 else 1
    if step > 0 and list(idx) == list(range(idx[0], idx[-1] + 1, step)):
        return x[idx[0] : idx[-1] + 1 : step]
    return x[np.asarray(idx)]


def _main_groups(layers) -> dict[str, list[int]]:
    """Paired layers' indices by main group, in layer order."""
    groups: dict[str, list[int]] = {}
    for i, lay in enumerate(layers):
        groups.setdefault(lay.main_group, []).append(i)
    return groups


def _full_groups(pool, layers, groups) -> bool:
    """Every main group has one layer per head slot (served)."""
    half = pool.shape[-2] // 2
    return all(
        sorted(layers[i].main_slot for i in m) == list(range(half))
        for m in groups.values()
    )


def _main_rows(pool, packed, layers, groups, page, offsets):
    """`_merged_main_rows`; when every group has one layer per head slot (served), its
    rows are those layers' (K, V) pairs side by side in slot order, nothing of the old
    rows survives, and the groups are built at once."""
    if not _full_groups(pool, layers, groups):
        return _merged_main_rows(pool, packed, layers, groups, page, offsets)
    half = pool.shape[-2] // 2
    head_slots = [[layers[i].main_slot for i in m] for m in groups.values()]
    by_slot = [
        [m[s.index(j)] for m, s in zip(groups.values(), head_slots)]
        for j in range(half)
    ]
    return jnp.concatenate(
        [_take_layers(packed, idx)[..., :2, :] for idx in by_slot], axis=-2
    )


def _merged_main_rows(pool, packed, layers, groups, page, offsets):
    """Each main group's rows with its layers' head slots merged in layer order."""
    packing = pool.shape[-2]
    # A group whose layers write every head slot of its rows needs no read of the
    # old rows.
    full = [
        {layers[i].main_slot for i in m} == set(range(packing // 2))
        for m in groups.values()
    ]
    if not all(full):
        old = pool[jnp.minimum(page, len(pool) - 1), offsets[None]]
    merged = []
    for g, members in enumerate(groups.values()):
        row = (
            jnp.zeros(page.shape[1:] + pool.shape[2:], pool.dtype)
            if full[g]
            else old[g]
        )
        for i in members:
            mine = (np.arange(packing) // 2 == layers[i].main_slot)[:, None]
            row = jnp.where(mine, main_slot_rows(packed[i], layers[i].main_slot), row)
        merged.append(row)
    return jnp.stack(merged)


def _row_writes(rows, page, offsets):
    """`write_main_rows` operands of `pool.at[page, offsets[None]].set(rows,
    mode="drop")` for `[groups, tokens]` pages: distinct groups own distinct pages and a
    group's valid tokens distinct rows."""
    return (
        rows.reshape(-1, *rows.shape[2:]),
        page.reshape(-1),
        jnp.broadcast_to(offsets[None], page.shape).reshape(-1),
    )


def _stacked_ok(pool, layers, count: int) -> bool:
    """`_stacked_writes` gives the stock bytes for this step (else `_batched_writes`)."""
    if not envs.VLLM_TPU_MK_STACKED_QSA_WRITES or count % 128 == 0:
        return False  # 128-token tiles: the stock writers take their tiled kernels
    if (
        envs.VLLM_TPU_QSA_COMPRESSED_RUN_WRITE
        and count >= envs.VLLM_TPU_QSA_COMPRESSED_RUN_WRITE_MIN_TOKENS
    ):
        return False
    paired = [lay.main_slot >= 0 for lay in layers]
    if any(paired):
        # Paired rows are merged per main group; every layer must name its group.
        return (
            all(paired)
            and all(lay.main_group for lay in layers)
            and (pool.dtype == jnp.float8_e4m3fn and pool.shape[2] == 1)
        )
    return True


def _stacked_writes(
    pool,
    rows,
    norms,
    tables,
    layers,
    positions,
    trig,
    starts,
    context,
    *,
    compress_ratio,
    norm_eps,
    rotary_dim,
    dcp=None,
    compressed_dcp=None,
    ring_tags=None,
    trig_rows=None,
    uniform_rows=0,
    step_pages=None,
):
    """`_batched_writes` with every per-layer writer stacked over the layer axis.

    For decode-sized steps (not a multiple of 128 tokens) the stock main K/V writer is
    a gather / merge / scatter and the compressed-key writer one ordered per-pair
    kernel, so per layer it is a few dozen tiny ops. Here K/V production, packing,
    pair metadata and values run once over a stacked layer axis; the main rows go out
    in one gather and one scatter and the compressed keys in one per-pair call over
    all layers in layer order. Paired layers of one main group (two layers' head
    pairs in the same rows) are merged in layer order before the scatter, which is
    what the stock sequence leaves; distinct groups touch distinct pages.
    """
    nreq, L = len(context), len(layers)
    active = starts[1:] > starts[:-1]
    slots = jnp.where(active, jnp.arange(nreq, dtype=jnp.int32), -1)
    if uniform_rows:
        meta = uniform_token_meta(len(positions), uniform_rows, starts, context)
    else:
        meta = token_meta(len(positions), starts, context, None)
    req, logical, valid = meta.req, meta.logical, meta.valid
    fp8 = pool.dtype == jnp.float8_e4m3fn
    main_valid, span = valid, pool.shape[1]
    if dcp is not None:  # `qsa_cache_writes`' owner rule
        rank, size = dcp
        span = size * pool.shape[1]
        owner = (logical // pool.shape[1]) % size
        main_valid = valid & (owner == rank.reshape(()).astype(owner.dtype))
    offsets = logical % pool.shape[1]

    keys = jnp.stack([r[0] for r in rows])
    values = jnp.stack([r[1] for r in rows])
    k, v = jax.vmap(
        lambda key, value, nk: produce_kv(
            key, value, nk, positions, trig, norm_eps, rotary_dim, trig_rows
        )
    )(keys, values, select_stack([n[0] for n in norms]))
    if fp8:
        scales = jnp.asarray(
            [[lay.k_scale, lay.v_scale] for lay in layers], jnp.float32
        )
        packed = jax.vmap(
            lambda k, v, s: pack_rows(k, v, fp8=True, k_scale=s[0], v_scale=s[1])
        )(k, v, scales)
    else:
        packed = jax.vmap(lambda k, v: pack_rows(k, v, fp8=False))(k, v)
    if layers[0].main_slot >= 0:
        groups = _main_groups(layers)
        lead = [g[0] for g in groups.values()]
        main = jnp.stack([tables[i][1] for i in lead])
        page = jnp.where(main_valid[None], main[:, req, logical // span], len(pool))
        main_rows = _row_writes(
            _main_rows(pool, packed, layers, groups, page, offsets), page, offsets
        )
    else:
        main = jnp.stack([t[1] for t in tables])
        page = jnp.where(main_valid[None], main[:, req, logical // span], len(pool))
        main_rows = _row_writes(packed, page, offsets)
    # One call for the main rows, the compressed pairs and the ring (`write_step_cache`)
    # when the ring rows were read before (none of its operands then reads the pool).
    one_call = envs.VLLM_TPU_MK_ONE_CALL_QSA_WRITE and ring_tags is not None
    if not one_call:
        pool = write_main_rows(pool, *main_rows)

    raw = jnp.stack([r[2] for r in rows])
    ring_rows = math.ceil(compress_ratio / 8) * 8
    ids = jnp.concatenate([t[0] for t in tables])
    ring, tags = (
        ring_tags
        if ring_tags is not None
        else read_ring_and_tags(pool, ids, ring_rows * raw.shape[-1], ring_rows * 2)
    )
    ring = ring.reshape(L, nreq, ring_rows, -1)
    tags = tags.reshape(L, nreq, ring_rows, 2)
    # Ring row r is request r's (`slots` is r or -1), so the ring updates are selects.
    update = jax.vmap(
        lambda raw, ring, tags, nik: _indexer_updates(
            raw,
            positions,
            ring,
            tags,
            nik,
            trig,
            starts,
            context,
            slots,
            compress_ratio,
            norm_eps,
            rotary_dim,
            rows_are_slots=True,
            meta=meta,
        )
    )
    completed, complete, _, _, ring, tags = update(
        raw, ring, tags, select_stack([n[1] for n in norms])
    )
    dcp_kw = {"dcp": compressed_dcp} if compressed_dcp is not None else {}
    pair, write, mask, vals = jax.vmap(
        lambda keys, done, table: compressed_pairs(
            pool,
            keys,
            done,
            req,
            logical,
            starts,
            context,
            table,
            compress_ratio,
            0,
            meta=meta,
            **dcp_kw,
        )
    )(completed, complete, jnp.stack([t[2] for t in tables]))
    layer_pairs = pool.shape[1] // (2 * compress_ratio)
    pairs_per_page = math.prod(pool.shape[1:-1]) // (4 if fp8 else 2)
    for lay in layers:  # `compressed_pairs`' slot bound
        assert (lay.compressed_slot + 1) * layer_pairs <= pairs_per_page, (
            "packed compressed-key slot exceeds its pool page"
        )
    shift = jnp.asarray(
        [lay.compressed_slot * layer_pairs for lay in layers], pair.dtype
    )
    pair = pair + shift[:, None]
    pairs = (
        pair.reshape(-1),
        write.reshape(-1),
        mask.reshape(-1, *mask.shape[2:]),
        vals.reshape(-1, *vals.shape[2:]),
    )
    ids = jnp.where(jnp.tile(active, L), ids, 0)
    rings = (ring.reshape(L * nreq, -1), tags.reshape(L * nreq, -1), ids)
    if one_call:
        return write_step_cache(pool, main_rows, pairs, rings)
    writer = (
        write_compressed_pairs_unique
        if envs.VLLM_TPU_MK_COMPRESSED_UNIQUE_WRITE
        else write_compressed_pairs
    )
    return write_ring_and_tags(writer(pool, *pairs), *rings)


def _verify_groups(layers) -> dict[str, list[int]]:
    """Main groups for `_verify_writes`; ungrouped layers get singleton groups."""
    if all(lay.main_group for lay in layers):
        return _main_groups(layers)
    groups: dict[str, list[int]] = {}
    for i, lay in enumerate(layers):
        groups.setdefault(lay.main_group or f"__solo_{i}", []).append(i)
    return groups


def _verify_ok(
    pool, layers, ratio, dcp, compressed_dcp, ring_tags, uniform_rows
) -> bool:
    """`_verify_writes` applies: a uniform verify step of one compression group per
    request, the ring rows read before the call, paired main slots, replicated
    compressed keys (supporting both `dcp=None` and main-KV `dcp`)."""
    del dcp
    return (
        envs.VLLM_TPU_MK_ONE_CALL_QSA_WRITE
        and ring_tags is not None
        and uniform_rows == ratio
        and compressed_dcp is None
        and all(lay.main_slot >= 0 for lay in layers)
        and pool.dtype == jnp.float8_e4m3fn
        and pool.shape[2] == 1
    )


def _verify_main_rows_and_pages(
    pool, k, v, layers, groups, step_pages, meta, live, ctx_rt, Rt, T, rem
):
    """Build per-group main rows `[G, Bq, 1, packing, D]` and pages `[2, G, R]`."""
    block = pool.shape[1]
    lead = [g[0] for g in groups.values()]
    main_pages = _take_layers(step_pages[:2].swapaxes(0, 1), lead).swapaxes(0, 1)
    main_pages = jnp.where(live[None, None], main_pages, len(pool))
    scales = jnp.asarray([[lay.k_scale, lay.v_scale] for lay in layers], jnp.float32)
    half = pool.shape[-2] // 2
    if _full_groups(pool, layers, groups):
        by_slot = [
            [m[[layers[i].main_slot for i in m].index(j)] for m in groups.values()]
            for j in range(half)
        ]
        halves = []
        for idx in by_slot:
            sc = _take_layers(scales, idx).reshape(len(idx), 1, 1, 1, 1, 2)
            halves += [
                quantize_kv(_take_layers(k, idx)[:, :, :, None], sc[..., 0]),
                quantize_kv(_take_layers(v, idx)[:, :, :, None], sc[..., 1]),
            ]
        return jnp.concatenate(halves, axis=-2), main_pages

    Bq = k.shape[1]
    packing = pool.shape[-2]
    packed = jax.vmap(
        lambda x, y, s: pack_rows(x, y, fp8=True, k_scale=s[0], v_scale=s[1])
    )(k, v, scales)
    cross_tok = (rem(ctx_rt, block)[:, None] + jnp.arange(T)[None]) >= block
    tok_rt = jnp.where(
        cross_tok[None],
        main_pages[1, :, :Rt][:, :, None],
        main_pages[0, :, :Rt][:, :, None],
    ).reshape(len(groups), Rt * T)
    if Bq > Rt * T:
        tok_rt = jnp.pad(tok_rt, ((0, 0), (0, Bq - Rt * T)), constant_values=len(pool))
    tok_page = jnp.where(meta.valid[None], tok_rt, len(pool))
    old = pool[jnp.minimum(tok_page, len(pool) - 1), (meta.logical % block)[None]]
    full_grp = [
        {layers[i].main_slot for i in m} == set(range(half)) for m in groups.values()
    ]
    rows_out = [
        jnp.zeros((Bq, 1, packing, pool.shape[-1]), pool.dtype)
        if full_grp[g]
        else old[g]
        for g in range(len(groups))
    ]
    group_of = {i: g for g, m in enumerate(groups.values()) for i in m}
    slots = np.arange(packing) // 2
    for i, lay in enumerate(layers):
        g_i = group_of[i]
        mine = (slots == lay.main_slot)[None, None, :, None]
        vals = main_slot_rows(packed[i], lay.main_slot)
        rows_out[g_i] = jnp.where(mine, vals, rows_out[g_i])
        p_i = tok_page[g_i]
        for g_j in range(g_i + 1, len(groups)):
            if not full_grp[g_j]:
                same = ((p_i < len(pool)) & (p_i == tok_page[g_j]))[:, None, None, None]
                rows_out[g_j] = jnp.where(mine & same, vals, rows_out[g_j])

    later_same = jnp.zeros(main_pages.shape, dtype=bool)
    for g_i in range(len(groups) - 1):
        dup = jnp.any(
            main_pages[:, g_i + 1 :, :] == main_pages[:, g_i : g_i + 1, :],
            axis=1,
        )
        later_same = later_same.at[:, g_i, :].set(dup)
    main_pages = jnp.where(
        (main_pages < len(pool)) & ~later_same, main_pages, len(pool)
    )
    return jnp.stack(rows_out), main_pages


def _pick(index, table):
    """`table[:, q, index[q, j]]` for `table [L, R, K, ...]`, `index [R, J]` in
    `[0, K)`: a select per `k`, exact (no arithmetic on the picked values)."""
    index = index.reshape((1,) + index.shape + (1,) * (table.ndim - 3))
    out = table[:, :, :1]
    for k in range(1, table.shape[2]):
        out = jnp.where(index == k, table[:, :, k : k + 1], out)
    return jnp.broadcast_to(out, table.shape[:2] + index.shape[2:3] + table.shape[3:])


def _iota_ints(values, shape, axis):
    """`values[i]` along `axis` of an int32 `shape`, as selects on an iota with scalar
    literals: it fuses into its consumer, where an array constant is a buffer every
    consumer reads."""
    index = jax.lax.broadcasted_iota(jnp.int32, shape, axis)
    out = jnp.full(shape, values[0], jnp.int32)
    for i, v in enumerate(values[1:], 1):
        if v != values[i - 1]:
            out = jnp.where(index >= i, v, out)
    return out


def _conflicts(pages, used, pair):
    """int32 `[1]`: bit 1 when used pages of two of the phases `pages` (main, pair,
    ring) meet, bit 0 when two used pairs (`pair`, the pair phase's rows) are one row;
    one reduction over all entries."""
    page = jnp.concatenate([p.reshape(-1) for p in pages])
    use = jnp.concatenate(
        [
            jnp.broadcast_to(u, p.shape).reshape(-1)
            for p, u in zip(pages, used, strict=True)
        ]
    )
    n = page.size
    phase = _iota_ints(sum([[k] * p.size for k, p in enumerate(pages)], []), (n,), 0)
    at = pages[0].size
    row = jnp.concatenate(
        [
            jnp.full(at, -1, pair.dtype),
            pair.reshape(-1),
            jnp.full(page.size - at - pair.size, -1, pair.dtype),
        ]
    )
    both = use[:, None] & use[None, :]
    meet = both & (page[:, None] == page[None, :]) & (phase[:, None] != phase[None, :])
    other = jax.lax.broadcasted_iota(jnp.int32, (n, n), 0) != (
        jax.lax.broadcasted_iota(jnp.int32, (n, n), 1)
    )
    share = both & (row[:, None] == row[None, :]) & (row[:, None] >= 0) & other
    code = jnp.where(meet, 2, 0) | jnp.where(share, 1, 0)
    return jnp.max(code).astype(jnp.int32).reshape(1)


def _verify_writes(
    pool,
    rows,
    norms,
    tables,
    layers,
    positions,
    trig,
    starts,
    context,
    *,
    compress_ratio,
    norm_eps,
    rotary_dim,
    ring_tags,
    trig_rows=None,
    step_pages=None,
):
    """`_stacked_writes`' bytes for a uniform verify step whose window is one
    compression group (`T == compress_ratio`, `uniform_token_meta`'s contract).

    Live request `q` (rows `q * T ..`) then completes exactly one group, the one
    ending at position `context[q] // T * T + T - 1`: its first `context[q] % T`
    members are ring lanes, the rest the request's first rows. The indexer key is
    computed for that group only (a row per layer and request, not per token), all
    its pair halves but one are another group's (kept), and every address is a
    function of the request's context, so the per-token metadata, gathers and pair
    bookkeeping become a few selects, and `write_verify_step_cache` derives the row
    addresses and ring lanes itself.
    """
    T = ratio = compress_ratio
    R, L = len(context), len(layers)
    block = pool.shape[1]
    # Integer math on contexts (>= 0) uses truncating division over every kernel
    # request: on a one-element vector XLA would run floor division as scalar ops.
    ctx = context
    live = starts[1:] > starts[:-1]

    def rem(x, d):  # x >= 0: no sign fix-ups (bit ops for a power of two)
        if d & (d - 1) == 0:
            return x & jnp.asarray(d - 1, x.dtype)
        return jax.lax.rem(x, jnp.asarray(d, x.dtype))

    def div(x, d):
        if d & (d - 1) == 0:
            return x >> jnp.asarray(d.bit_length() - 1, x.dtype)
        return jax.lax.div(x, jnp.asarray(d, x.dtype))

    # Requests past the step's token rows are idle (`uniform_token_meta`): the
    # per-request rows use the first `Rt`, the integer metadata every kernel request.
    Rt = min(len(positions) // T, R)

    keys = jnp.stack([r[0] for r in rows])
    values = jnp.stack([r[1] for r in rows])
    k, v = jax.vmap(
        lambda key, value, nk: produce_kv(
            key, value, nk, positions, trig, norm_eps, rotary_dim, trig_rows
        )
    )(keys, values, select_stack([n[0] for n in norms]))
    # Each group's rows: its layers' (K, V) side by side in head-slot order
    # (`_main_rows`), quantized as `pack_rows` does.
    assert k.shape[2] == 1, "paired rows hold one KV head per layer"
    groups = _verify_groups(layers)
    ring_rows = math.ceil(ratio / 8) * 8
    assert ring_rows % ratio == 0, (ring_rows, ratio)
    raw = jnp.stack([r[2] for r in rows])
    ring_r, tags_r = (x.reshape(L, R, ring_rows, -1) for x in ring_tags)
    # The completed keys come from `_stacked_writes`' own indexer update (one row per
    # token): XLA's order inside its reductions follows the fusion around them, so the
    # float ops keep their producers and shapes. A request's key is then picked from
    # the row that completes its group, token `(T - 1 - context % T) % T`.
    meta = uniform_token_meta(len(positions), T, starts, context)
    slots = jnp.where(live, jnp.arange(R, dtype=jnp.int32), -1)
    c = ctx[:Rt]
    s = rem(c, ratio)
    main_rows, main_pages = _verify_main_rows_and_pages(
        pool, k, v, layers, groups, step_pages, meta, live, c, Rt, T, rem
    )
    # Each token's group-start RoPE row, gathered once per request and layer (the
    # integer first position, then the same gather), repeated over the request's
    # window: only the row completing the group is kept.
    tags_t = tags_r[:, :Rt, :, 0]
    old_position = _pick(rem(c - s, ring_rows)[:, None], tags_t)[..., 0]
    first = jnp.where(s == 0, positions[: Rt * T : T], old_position)
    # Likewise the group's members: from the request's rows (by selects) and its
    # ring lanes `(context - s + m) % rows` (a group never wraps: ratio divides rows).
    m = jnp.arange(T)[None]
    raw_q = raw[:, : Rt * T].reshape(L, Rt, T, -1)
    current = _pick(m - s[:, None], raw_q)
    previous = _pick(rem(c - s, ring_rows)[:, None] + m, ring_r[:, :Rt])

    def per_token(x):  # [L, Rt, ...] -> every token row of the request's window
        x = jnp.repeat(x, T, axis=1)[:, : len(positions)]
        width = [(0, 0)] * x.ndim
        width[1] = (0, len(positions) - x.shape[1])
        return jnp.pad(x, width)

    key_rows, current, previous = jax.lax.optimization_barrier(
        (
            per_token(trig[jnp.maximum(first, 0)]),
            per_token(current),
            per_token(previous),
        )
    )
    update = jax.vmap(
        lambda raw, ring, tags, nik, rope, cur, prev: _indexer_updates(
            raw,
            positions,
            ring,
            tags,
            nik,
            trig,
            starts,
            context,
            slots,
            compress_ratio,
            norm_eps,
            rotary_dim,
            rows_are_slots=True,
            meta=meta,
            key_rows=rope,
            members=(cur, prev),
        )
    )
    completed = update(
        raw,
        ring_r,
        tags_r,
        select_stack([n[1] for n in norms]),
        key_rows,
        current,
        previous,
    )[0]
    completed = completed[:, : Rt * T].reshape(L, Rt, T, -1)
    completed = _pick((T - 1 - s)[:, None], completed)[:, :, 0]
    raw = raw[:, : Rt * T].reshape(L, Rt, T, -1)
    ring, tags = ring_r[:, :Rt], tags_r[:, :Rt]

    last = ctx - rem(ctx, ratio) + ratio - 1  # the completed group's last position
    comp_pages = step_pages[2]
    # main_pages [2, G, R], comp_pages [L, R]
    layer_pairs = block // (2 * ratio)
    for lay in layers:  # `compressed_pairs`' slot bound (block pairs per page)
        assert (lay.compressed_slot + 1) * layer_pairs <= block, (
            "packed compressed-key slot exceeds its pool page"
        )
    shift = _iota_ints([lay.compressed_slot * layer_pairs for lay in layers], (L, R), 0)
    pair = comp_pages * block + div(rem(last, block), 2 * ratio)[None] + shift
    ids = jnp.stack([t[0] for t in tables])
    cross = rem(ctx, block) + T > block
    main_used = jnp.stack([live, live & cross])[:, None] & (main_pages < len(pool))
    conflicts = _conflicts(
        [main_pages, comp_pages, ids],
        [main_used, live[None], live[None] & (ids > 0)],
        pair,
    )

    width = pool.shape[-1]
    key_rows = jnp.pad(completed, ((0, 0), (0, 0), (0, width - completed.shape[-1])))
    return write_verify_step_cache(
        pool,
        main_rows.reshape(-1, *main_rows.shape[2:]),
        key_rows.swapaxes(0, 1).reshape(Rt * L, 1, width),
        raw.swapaxes(0, 1).reshape(Rt * L, T, -1),
        ring.swapaxes(0, 1).reshape(Rt * L, -1),
        tags.swapaxes(0, 1).reshape(Rt * L, -1),
        c,
        live[:Rt],
        positions,
        main_pages[:, :, :Rt].reshape(-1),
        pair[:, :Rt].T.reshape(-1),
        ids[:, :Rt].T.reshape(-1),
        conflicts,
        ratio=ratio,
    )
