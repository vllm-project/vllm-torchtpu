# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The DeepSeek-V4.1 decode program: the stack and its commit as one op per
step over vLLM's own pools.

One op per batch bucket runs the 40-layer stack (``kernels/stack.py``) and
the commit (``kernels/commit.py``) on the bound pool: every cache (SWA pages,
compressed records and their scales, index keys, compressor rings) is read
and written in place in vLLM's banks (``stack.BoundPool``), which the op
donates and the decoder adopts (``set_``) so the stock model keeps reading
the same tensors. Weights: the operands built at load from the stock arrays
(``program_weights``), the routed experts as expert-TP blobs (``expert_tp``;
a program that decodes only: the stock arrays in place, EP layout), and the
Engram tables in pinned host memory (``host_engram``).

Tokens are the target's greedy ones, or for a request with a temperature a
sample drawn inside the head (``kernels/sampling.py``: upstream vLLM's
Gumbel-max of (seed, position), DSpark rejections from the residual). A
request's input token is its committed last token, or, when this decoder ran
it the step before, that step's output on the device (async scheduling keeps
it there). A request's first row is its prompt's last token (the stock
forward or the prefill program computed the ones before it), which samples the
first token.
"""

from __future__ import annotations

import dataclasses
import re
from collections.abc import Mapping, Sequence
from typing import Any

import jax.numpy as jnp
import numpy as np
import torch
from jax import lax
from jax.sharding import PartitionSpec as P

from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.megakernel import bridge
from vllm_torchtpu.megakernel.deepseek_v41 import (
    host_engram,
    kv_binding,
    program_weights,
    step_bindings,
    stock_weights,
)
from vllm_torchtpu.megakernel.deepseek_v41.kernels import (
    commit,
    draft,
    engram,
    sampling,
    stack,
)
from vllm_torchtpu.megakernel.deepseek_v41.program import DSPARK_MAX_REQUESTS
from vllm_torchtpu.megakernel.program import (
    KVGroup,
    RequestInput,
    StepInput,
    StepOutput,
)

logger = init_logger(__name__)

EXPERTS = ("x_w13", "x_w1s", "x_w2", "x_w2s")
TP_EXPERTS = ("x_w",)
# On a page table wider than these block columns, a step whose longest
# context fits one runs an op over the table's first columns, with that
# width's recipe: up to 768 columns the stock index policy over the whole
# span, up to 1536 dcp over the whole span, then dcp in pieces.
OP_WIDTHS = (stack.WIDE_INDEX_COLUMNS, stack.DCP_SPAN_COLUMNS)
# The table of the recipes' compiled baseline (max model length 139,264).
BASE_COLUMNS = 544
CARRY = draft.CARRY  # rows of the device token carry (the largest batch)
# DSpark verify buckets: these request counts, then powers of two (a step runs
# the smallest bucket holding its requests that fits its table width). A
# padded request costs the bucket's padded rows and its larger recipe.
VERIFY_BATCHES = (1, 2, 3, 4, 5, 6, 7, 8)
_LAYER = re.compile(
    r"layers\.(\d+)\.attn(?:\.(swa_cache|indexer\.k_cache|compressor\.state_cache))?$"
)
_KIND = {
    "swa_cache": kv_binding.CacheKind.SWA,
    "indexer.k_cache": kv_binding.CacheKind.INDEX_KEYS,
    "compressor.state_cache": kv_binding.CacheKind.COMPRESSOR_STATE,
    None: kv_binding.CacheKind.COMPRESSED,
}


@dataclasses.dataclass
class BoundCaches:
    """vLLM's pool as the stack reads it: the geometry, the bank tensors (and
    their scale companions), and where each layer's tables live."""

    pool: stack.BoundPool
    banks: list[torch.Tensor]
    scales: list[torch.Tensor]
    swa: list[kv_binding.CacheGeometry]  # per target layer
    swa_group: list[int]  # each target layer's KV group
    record_group: int  # the compressed caches' (256-token) group
    ring_group: int  # the ratio-2 rings' (8-token) group
    record_columns: int  # the compressed group's table width
    # The DSpark draft's three SWA layers (in the same banks), when bound.
    draft_swa: list[kv_binding.CacheGeometry] = dataclasses.field(default_factory=list)
    draft_group: list[int] = dataclasses.field(default_factory=list)


def bind(
    caches: Mapping[str, kv_binding.LayerCache],
    groups: Sequence[KVGroup],
    layers: int = stack.LAYERS,
) -> BoundCaches:
    """The program's view of the bound caches (raises unless every target
    layer's cache shares one pool of banks at the v2 offsets)."""
    by, drafts = {}, {}
    for name, cache in caches.items():
        m = _LAYER.search(name)
        if m is None:
            continue
        if int(m.group(1)) >= stack.LAYERS:  # the DSpark draft's SWA layers
            if _KIND[m.group(2)] is kv_binding.CacheKind.SWA:
                drafts[int(m.group(1))] = (name, cache)
            continue
        by[(int(m.group(1)), _KIND[m.group(2)])] = (name, cache)
    group_of = {n: g for g, group in enumerate(groups) for n in group.layer_names}
    first = next(iter(by.values()))[1]
    banks = list(first.banks)
    for name, cache in by.values():
        if len(cache.banks) != len(banks) or any(
            a.data_ptr() != b.data_ptr() for a, b in zip(cache.banks, banks)
        ):
            raise NotImplementedError(f"{name} is not in the shared pool")
    stride = {c.geometry.block_stride_rows for _, c in by.values()}
    if len(stride) != 1:
        raise NotImplementedError(f"block strides differ: {sorted(stride)}")

    def get(layer, kind):
        if (layer, kind) not in by:
            raise NotImplementedError(f"layer {layer} has no {kind.value} cache")
        return by[(layer, kind)]

    records = [
        get(s, kv_binding.CacheKind.COMPRESSED) for s in stack.COMPRESSOR_SOURCES
    ]
    keys = [get(s, kv_binding.CacheKind.INDEX_KEYS) for s in stack.COMPRESSOR_SOURCES]
    rings = [
        get(s, kv_binding.CacheKind.COMPRESSOR_STATE) for s in stack.RATIO2_SOURCES
    ]
    for (name, cache), source in zip(records, stack.COMPRESSOR_SOURCES):
        per = 256 if source == stack.CANDIDATE_SOURCE else 128
        if cache.geometry.records_per_block != per or not cache.scales:
            raise NotImplementedError(f"{name}: not FP8 records of {per} per block")
    pool = stack.BoundPool(
        bank_rows=tuple(int(b.shape[0]) for b in banks),
        block_rows=stride.pop(),
        records=tuple(c.geometry.block_offset_rows for _, c in records),
        keys=tuple(c.geometry.block_offset_rows for _, c in keys),
        rings=tuple(c.geometry.block_offset_rows for _, c in rings),
    )
    swa = [get(layer, kv_binding.CacheKind.SWA) for layer in range(layers)]
    record_group = {group_of[n] for n, _ in records + keys}
    ring_group = {group_of[n] for n, _ in rings}
    if len(record_group) != 1 or len(ring_group) != 1:
        raise NotImplementedError("compressed caches or rings span KV groups")
    rg = record_group.pop()
    draft_swa = [drafts[k] for k in sorted(drafts)]
    for name, cache in draft_swa:
        if len(cache.banks) != len(banks) or any(
            a.data_ptr() != b.data_ptr() for a, b in zip(cache.banks, banks)
        ):
            raise NotImplementedError(f"{name} is not in the shared pool")
    return BoundCaches(
        pool=pool,
        banks=banks,
        scales=list(records[0][1].scales),
        swa=[c.geometry for _, c in swa],
        swa_group=[group_of[n] for n, _ in swa],
        record_group=rg,
        ring_group=ring_group.pop(),
        record_columns=groups[rg].table_width,
        draft_swa=[c.geometry for _, c in draft_swa],
        draft_group=[group_of[n] for n, _ in draft_swa],
    )


def verify_batches(max_requests: int) -> tuple[int, ...]:
    """The DSpark verify buckets: :data:`VERIFY_BATCHES`, then powers of two
    (the recipes' row counts and full DP's whole requests per rank), up to
    the first holding ``max_requests``."""
    top = 1 << (max_requests - 1).bit_length()
    sizes = sorted(set(VERIFY_BATCHES) | {1 << i for i in range(top.bit_length())})
    return tuple(b for b in sizes if b <= next(b for b in sizes if b >= max_requests))


def serving_spec(
    batch: int,
    *,
    layers: int,
    host_rows: tuple[int, ...],
    shards: tuple[int, ...],
    ep: bool,
    pool: stack.BoundPool | None,
    block_columns: int,
    long_context: bool = False,
    group: int = 1,
    sampling: bool = False,
    sample_tests: bool = False,
) -> stack.StackSpec:
    """The stack recipe the program runs at ``batch`` rows: host Engram
    tables, the stock GMM experts in place (EP) or the expert-TP blobs, the
    serving shard placement, the bound pool, the recipe's loop (all 40
    layers: the segments loop, static layer kinds, except at verify T96,
    where its spill slots do not fit VMEM and the grouped loop runs), the indexer
    policy of the step's context class (``long_context``); above 48
    rows (expert-TP: 32) the attention projections stream in chunks (the one-chunk form
    leaves no VMEM for the EP MoE scope next to the host-Engram windows).
    ``group``: rows per request (DSpark verify: 6); ``sampling``: the head
    samples rows with a temperature (``stack.StackSpec.sampling``), with
    acceptance tests (``sample_tests``: DSpark with real acceptance)."""
    rows = batch * group
    return stack.StackSpec(
        rows=rows,
        group=group,
        layers=layers,
        engram_tables="host",
        engram_host_rows=host_rows,
        experts_layout="ep" if ep else "tp",
        expert_words="u8",
        expert_scales="blocked",
        shard_of_rank=shards,
        per_layer=EXPERTS if ep else TP_EXPERTS,
        pool=pool,
        block_columns=block_columns,
        long_context=long_context,
        whole_attention=False if rows > (48 if ep else 32) else None,
        sampling=sampling,
        sample_tests=sample_tests,
    )


def swa_window_units(
    spec: stack.StackSpec,
    bound: BoundCaches,
    requests,
    span: tuple[np.ndarray, np.ndarray] | None = None,
    draft_layers: bool = False,
) -> np.ndarray:
    """Every layer's SWA page units of each request's window columns
    ``[layers, requests, swa_columns]`` (``step_bindings.window_pages`` for all
    layers and requests at once: one block gather per SWA group). ``span``:
    each request's first and last position the step reads (default the plain
    decode window of ``computed``); ``draft_layers``: the DSpark draft's
    layers instead of the target's."""
    cols = spec.swa_columns
    geometries = bound.draft_swa if draft_layers else bound.swa[: spec.layers]
    group_of = bound.draft_group if draft_layers else bound.swa_group
    layers = len(geometries)
    units = np.zeros((layers, spec.requests, cols), np.int64)
    if not requests:
        return units
    geometry = [step_bindings.swa_units(g) for g in geometries]
    stride = np.array([g[0] for g in geometry], np.int64)
    offset = np.array([g[1] for g in geometry], np.int64)
    groups = np.array(group_of[:layers])
    p = np.array([r.computed for r in requests], np.int64)
    lo, hi = (p - (step_bindings.WINDOW - 1), p) if span is None else span
    first = np.maximum(lo, 0) // step_bindings.SWA_PAGE
    count = np.minimum(cols, np.maximum(hi, 0) // step_bindings.SWA_PAGE - first + 1)
    column = first[:, None] + np.arange(cols)[None, :]
    live = np.arange(cols)[None, :] < count[:, None]
    n = len(requests)
    for group in np.unique(groups):
        members = np.nonzero(groups == group)[0]
        rows = [np.asarray(r.block_tables[group]) for r in requests]
        width = max(row.shape[0] for row in rows)
        tables = np.zeros((n, width), np.int64)
        for b, row in enumerate(rows):
            tables[b, : row.shape[0]] = row
        safe = np.minimum(column, tables.shape[1] - 1)
        blocks = np.where(live, np.take_along_axis(tables, safe, axis=1), 0).astype(
            np.int64
        )
        units[members, :n] = np.where(
            live[None],
            blocks[None] * stride[members, None, None] + offset[members, None, None],
            0,
        )
    return units


def verify_sample_table(spec: stack.StackSpec, values: dict):
    """A sampling verify op's head table (``sampling.row_table``) from the
    head rows' fields (:class:`step_bindings.CarryFields`): each row's noise
    key of (seed, position), the draft it verifies (``exclude``, -1: none)
    and, with acceptance tests (``spec.sample_tests``), its acceptance uniform
    of (seed, position)."""
    lo, hi = values["head_seed_lo"], values["head_seed_hi"]
    positions = values["head_positions"]
    if spec.sample_tests:
        accept = sampling.philox_uniform(lo, hi, positions)
    else:
        accept = jnp.zeros(positions.shape, jnp.float32)
    key = sampling.noise_key(lo, hi, positions)
    inv_t, exclude = values["head_inv_t"], values["head_exclude"]
    return sampling.row_table(inv_t, key, exclude, accept, spec.head.padded_rows)


def sample_table(spec: stack.StackSpec, values: dict):
    """A plain sampling op's head table (``sampling.row_table``), from its
    per-request fields (popped from ``values``) and the rows' positions:
    each row's noise key of (seed, position). The step's ``sample_mode``
    comes from the host (the packers)."""
    inv_t, seeds = values.pop("inv_temp"), values.pop("seeds")
    g, rows = spec.group, spec.rows
    lo, hi = jnp.repeat(seeds[:, 0], g), jnp.repeat(seeds[:, 1], g)
    positions = values["positions"][:rows]
    table = sampling.row_table(
        jnp.repeat(inv_t, g),
        sampling.noise_key(lo, hi, positions),
        jnp.full((rows,), -1, jnp.int32),
        jnp.zeros((rows,), jnp.float32),
        rows if spec.own else spec.head.padded_rows,
    )
    if not spec.own:
        return table
    # Full DP: the head's owner-major rows; its padding rows stay zero (greedy).
    head_rows = jnp.asarray(spec.head_row_of_step_row(), jnp.int32)
    out = jnp.zeros((spec.head.padded_rows, table.shape[1]), table.dtype)
    return out.at[head_rows].set(table)


def step_body(spec: stack.StackSpec):
    """The decode op's per-rank body (inside a ``shard_map``) for ``spec``
    and the names of the packed int32 input vector: ``body(vector, carry,
    weights, pool_banks, scale_banks)`` -> ``(tokens [P, 1], carry [1, 64],
    *committed banks, *scale banks)``. The stack, then the commit
    on the same banks."""
    cspec = commit.CommitSpec.for_stack(spec)
    # No side-effect flags: torch_tpu's SPMD compile loses the sharding of
    # a side-effecting custom call once an operand is in pinned host memory
    # (every output is consumed, so neither call can be dropped).
    kernel = stack.stack_kernel(spec, side_effects=False)
    committer = commit.commit_kernel(cspec, side_effects=False)
    scalar_shapes = spec.scalar_shapes()
    tables = ("index_pages_r2", "index_pages_r1")
    # The indexer's page tables are the blocks rows again: built on the
    # device, not packed (they are most of the vector on wide tables).
    extra = {"source": (spec.padded,)} | step_bindings.sampling_shapes(spec)
    packed = list(scalar_shapes) + list(extra)
    shapes = scalar_shapes | extra
    sizes = [int(np.prod(shapes[k])) for k in packed]
    weight_shapes = spec.weight_shapes()
    weight_names = list(weight_shapes)
    counts = [spec.layers if n in spec.per_layer else 1 for n in weight_names]
    assert spec.pool is not None
    banks = len(spec.pool.bank_rows)
    out_names = list(spec.output_shapes())
    commit_scalars = commit.SCALARS

    def body(vector, carry, weights, pool_banks, scale_banks):
        flat = vector.reshape(-1)
        values, at = {}, 0
        for name, size in zip(packed, sizes):
            values[name] = flat[at : at + size].reshape(shapes[name])
            at += size
        # A request this decoder ran last step takes its input token from
        # that step's output (still on the device under async scheduling).
        source = values.pop("source")
        previous = carry.reshape(-1)[jnp.clip(source, 0, CARRY - 1)]
        values["ids"] = jnp.where(source >= 0, previous, values["ids"])
        sampled = (sample_table(spec, values),) if spec.sampling else ()
        it = iter(weights)
        ws = []
        for name, count in zip(weight_names, counts):
            if count > 1:
                ws += [next(it) for _ in range(count)]
                continue
            x = next(it)
            shape = weight_shapes[name][0]
            ws.append(x.reshape(shape) if tuple(x.shape) != shape else x)
        caches = []
        for k in range(banks):
            caches += [pool_banks[k], scale_banks[k]]
        values |= step_bindings.index_pages_from_blocks(spec, values["blocks"])
        caches += [values[t] for t in tables]
        caches += sampled
        outs = dict(
            zip(out_names, kernel(*(values[k] for k in scalar_shapes), *ws, *caches))
        )
        ring_pages = values["ring_base"] // commit.RING_ROWS
        sc = {
            "positions": values["positions"],
            "swa_pages": values["swa_pages"],
            "swa_first": values["swa_first"],
            "blocks": values["blocks"],
            "ring_pages": ring_pages,
        }
        committed = committer(
            *(sc[k] for k in commit_scalars),
            *pool_banks,
            *scale_banks,
            outs["swa_rows"],
            outs["records"],
            outs["record_scales"],
            outs["index_keys"],
            lax.bitcast_convert_type(outs["ring_rows"], jnp.int32),
        )
        tokens = outs["tokens"][:, :1]
        carried = jnp.zeros((1, CARRY), jnp.int32)
        carried = carried.at[0, : spec.padded].set(tokens[:, 0])
        return (tokens, carried, *committed)

    return body, packed


VERIFY = stack.VERIFY_ROWS  # rows per request of a DSpark step
CARRY_LANES = draft.CARRY_LANES  # words of a DSpark carry row
SEED = 0  # synthetic acceptance: the draws' seed (the step counts on)


def verify_span(requests) -> tuple[np.ndarray, np.ndarray]:
    """Each request's first and last position a DSpark step can read. Under
    async scheduling the host's ``computed`` assumes the last step accepted
    every draft, so the device's base can be up to K below it: the verify
    windows start from ``computed - K - 127``, the draft block reads up to
    ``computed + 2 K + 1``."""
    p = np.array([r.computed for r in requests], np.int64)
    k = draft.BLOCK
    return p - k - (step_bindings.WINDOW - 1), p + 2 * k + 1


def pack_verify_inputs(
    spec: stack.StackSpec,
    bound: BoundCaches,
    requests,
    packed: Sequence[str],
    *,
    rank: int,
    token_map: np.ndarray,
    engram_consts: np.ndarray,
    source: Sequence[int],
    thresholds: np.ndarray,
    seed: tuple[int, int],
) -> np.ndarray:
    """The DSpark op's packed int32 input vector (:func:`dspark_body`) for
    ``requests`` on kernel rank ``rank``: the stack's verify scalars as the
    host knows them (``step_bindings.verify_scalars``, window columns over
    :func:`verify_span`), the indexer page tables, each request's carry row
    (``source``, -1: none), the drafts the scheduler counts on, the draft
    layers' window units, the synthetic thresholds and the draws' seed."""
    span = verify_span(requests)
    units = swa_window_units(spec, bound, requests, span)
    d_units = swa_window_units(spec, bound, requests, span, draft_layers=True)
    records = [r.block_tables[bound.record_group] for r in requests]
    values = step_bindings.verify_scalars(
        spec,
        requests,
        rank=rank,
        token_map=token_map,
        engram_consts=engram_consts,
        block_tables=records,
        swa_units=units,
        swa_first=np.maximum(span[0], 0) // step_bindings.SWA_PAGE,
        ring_bases=step_bindings.ring_bases(
            bound.pool, [r.block_tables[bound.ring_group] for r in requests]
        ),
    )
    values |= step_bindings.index_pages(spec, records)
    b = spec.requests
    fields = step_bindings.CarryFields(spec)
    rows = np.full(b, -1, np.int32)
    rows[: len(requests)] = source
    drafts_ok = np.zeros(b, np.int32)
    drafts_ok[: len(requests)] = [r.scheduled - 1 for r in requests]
    values["carry_index"] = fields.index(rows, drafts_ok)
    values["d_swa_pages"] = d_units.reshape(-1)
    values["thresholds"] = np.asarray(thresholds, np.int32)
    values["seed"] = np.asarray(seed, np.int32)
    values |= step_bindings.sampling_values(spec, requests)
    values |= fields.host_values(values)
    return np.concatenate([np.asarray(values[k], np.int32).reshape(-1) for k in packed])


def dspark_body(
    spec: stack.StackSpec, dspec: draft.DraftSpec, max_position: int, axis: str
):
    """The DSpark op's per-rank body: ``body(vector, carry, weights,
    d_weights, d_vmem, pool_banks, scale_banks)`` -> ``(tokens [B, 6],
    carry [1, 64 * 16], *committed banks, *scale banks)``, and the names of the
    packed int32 input vector. The stack verifies each request's rows
    ``[anchor, d_1 .. d_5]``, the commit writes the target's caches, the
    draft call accepts and drafts the next block (and writes the next
    carry), the draft commit writes the draft layers' context rows; all on
    vLLM's banks. A request the last step ran takes its ids, base and history
    from the carry (:class:`step_bindings.CarryFields`); a fresh one (its
    prompt's last token, or a request back after a pause) from the host, with
    no drafts (the drafts the scheduler does not count on are -1: never
    accepted)."""
    cspec = commit.CommitSpec.for_stack(spec)
    dcspec = dataclasses.replace(cspec, layers=draft.LAYERS, swa_only=True)
    kernel = stack.stack_kernel(spec, side_effects=False)
    committer = commit.commit_kernel(cspec, side_effects=False)
    d_committer = commit.commit_kernel(dcspec, side_effects=False)
    d_call, d_names, d_out_names = draft.draft_kernel(
        dspec, max_position, axis, side_effects=False
    )
    b, g = spec.requests, VERIFY
    scalar_shapes = spec.scalar_shapes()
    tables = ("index_pages_r2", "index_pages_r1")
    fields = step_bindings.CarryFields(spec)
    extra = {
        "d_swa_pages": (draft.LAYERS * b * spec.swa_columns,),
        "thresholds": (8,),
        "seed": (2,),
    } | fields.head_shapes()
    # The words the carry replaces first, as one block. The indexer's page
    # tables are built on the device from ``blocks``.
    shapes = fields.shapes | {"carry_index": (fields.size,)} | extra
    shapes |= {k: v for k, v in scalar_shapes.items() if k not in fields.shapes}
    packed = list(shapes)
    sizes = [int(np.prod(shapes[k])) for k in packed]
    weight_shapes = spec.weight_shapes()
    weight_names = list(weight_shapes)
    counts = [spec.layers if n in spec.per_layer else 1 for n in weight_names]
    d_shapes = draft.weight_shapes(dspec, max_position)
    d_counts = [draft.LAYERS if n in dspec.per_layer else 1 for n in d_names]
    d_vmem_shapes = dspec.vmem_shapes()
    assert spec.pool is not None
    out_names = list(spec.output_shapes())
    i32 = jnp.int32

    def body(vector, carry, weights, d_weights, d_vmem, pool_banks, scale_banks):
        flat = vector.reshape(-1)
        values, at = {}, 0
        for name, size in zip(packed, sizes):
            values[name] = flat[at : at + size].reshape(shapes[name])
            at += size
        # Continuing requests: this step's words from the last step's carry.
        index = values.pop("carry_index")
        words = carry.reshape(-1).at[index]
        last = words.get(mode="clip", wrap_negative_indices=False) + fields.add
        merged = jnp.where(index >= 0, last, flat[: fields.size])
        at = 0
        for name, (size,) in fields.shapes.items():
            values[name] = merged[at : at + size]
            at += size
        drafts, prior = values["drafts"], values["prior"]
        sampled = ()
        if spec.sampling:
            if spec.sample_tests == dspec.synthetic:
                raise ValueError("a verify step tests acceptance unless synthetic")
            sampled = (verify_sample_table(spec, values),)

        it = iter(weights)
        ws = []
        for name, count in zip(weight_names, counts):
            if count > 1:
                ws += [next(it) for _ in range(count)]
                continue
            x = next(it)
            shape = weight_shapes[name][0]
            ws.append(x.reshape(shape) if tuple(x.shape) != shape else x)
        caches = []
        for k in range(len(pool_banks)):
            caches += [pool_banks[k], scale_banks[k]]
        values |= step_bindings.index_pages_from_blocks(spec, values["blocks"])
        caches += [values[k] for k in tables]
        caches += sampled
        outs = dict(
            zip(out_names, kernel(*(values[k] for k in scalar_shapes), *ws, *caches))
        )
        sc = {
            "positions": values["positions"],
            "swa_pages": values["swa_pages"],
            "swa_first": values["swa_first"],
            "blocks": values["blocks"],
            "ring_pages": values["ring_base"] // commit.RING_ROWS,
        }
        committed = committer(
            *(sc[k] for k in commit.SCALARS),
            *pool_banks,
            *scale_banks,
            outs["swa_rows"],
            outs["records"],
            outs["record_scales"],
            outs["index_keys"],
            lax.bitcast_convert_type(outs["ring_rows"], jnp.int32),
        )
        n = len(pool_banks)
        banks, scales = list(committed[:n]), list(committed[n:])

        d_scalars = {
            "live": values["live"],
            "first": outs["first_positions"],
            "targets": outs["target_ids"],
            "drafts": drafts,
            "thresholds": values["thresholds"],
            "seed": values["seed"],
            "swa_pages": values["d_swa_pages"],
            "swa_first": values["swa_first"],
            "swa_min": values["swa_min"],
            "prior": prior,
            "mapped": outs["mapped"],
        }
        dv = [
            x.reshape(d_vmem_shapes[name]) for name, x in zip(draft.VMEM_NAMES, d_vmem)
        ]
        it = iter(d_weights)
        dws = []
        for name, count in zip(d_names, d_counts):
            if count > 1:  # the stock per-layer arrays, in place
                dws += [next(it) for _ in range(count)]
                continue
            x, shape = next(it), d_shapes[name][0]
            dws.append(x.reshape(shape) if tuple(x.shape) != shape else x)
        d_out = dict(
            zip(
                d_out_names,
                d_call(
                    jnp.ones((1,), i32),
                    *(d_scalars[k] for k in draft.SCALAR_NAMES),
                    *dv,
                    outs["draft_features"],
                    *dws,
                    *banks,
                ),
            )
        )
        d_sc = dict(sc, swa_pages=values["d_swa_pages"])
        banks = d_committer(
            *(d_sc[k] for k in commit.SCALARS),
            *banks,
            d_out["ctx_kv_out"].astype(jnp.bfloat16),
        )
        tokens = d_out["accept_out"][:b, 8 : 8 + g]
        carried = d_out["carry_out"]
        return (tokens, carried.reshape(1, -1), *banks, *scales)

    return body, packed


class StackDecoder:
    """The real decode program (see the module docstring)."""

    def __init__(
        self,
        config: Any,
        text_config: Any,
        tp_rank: int,
        *,
        mesh: Any,
        rank: int,
        axis: str,
        batches: Sequence[int],
        dspark: bool = False,
        synthetic_rates: Sequence[float] | None = None,
        sampling: bool = True,
        prefill_checkpoint: str | None = None,
        checkpoint: str | None = None,
    ) -> None:
        self.config, self.text_config, self.tp_rank = config, text_config, tp_rank
        self.mesh, self.rank, self.axis = mesh, rank, axis
        self.batches = tuple(batches)
        # The stack reads the routed experts as expert-TP blobs (a program that
        # prefills) or the stock EP arrays.
        self.expert_tp = prefill_checkpoint is not None
        # The ops sample rows with a temperature (a step of greedy rows runs
        # the head's greedy loop).
        self.sampling = sampling
        # DSpark K5: every step verifies (a request's first step with no
        # drafts); the draft call's operands come from the stock draft model.
        self.dspark = dspark
        self.max_requests = max(self.batches)
        if dspark:
            self.batches = verify_batches(self.max_requests)
        top = DSPARK_MAX_REQUESTS
        if dspark and max(self.batches) > top:
            raise NotImplementedError(
                f"the DSv4.1 program verifies up to {top} requests per step: "
                f"--max-num-seqs <= {top} with DSpark"
            )
        # The served checkpoint (full DP's TP 1 wo_b).
        self.checkpoint = checkpoint
        self.synthetic = synthetic_rates is not None
        self.thresholds = np.zeros(8, np.int32)
        if synthetic_rates is not None:
            from vllm.v1.spec_decode.utils import unconditional_to_conditional_rates

            conditional = unconditional_to_conditional_rates(list(synthetic_rates))
            self.thresholds[: draft.BLOCK] = draft.rate_thresholds(conditional)
        self.max_position = int(config.max_model_len) + 4 * VERIFY
        self.draft_operands: dict[str, Any] = {}
        self.draft_vmem: dict[str, Any] = {}
        self._steps = 0
        self.weights: Any = None
        self.operands: dict[str, Any] = {}
        # Full DP's attention families (``program_weights.OWNER_FAMILIES``).
        self.owner_operands: dict[str, Any] = {}
        self.host_table: torch.Tensor | None = None
        self.caches: Mapping[str, kv_binding.LayerCache] = {}
        self.groups: Sequence[KVGroup] = ()
        self.bound: BoundCaches | None = None
        self._ops: dict[tuple, Any] = {}
        self._class_differs: dict[tuple, bool] = {}
        # Per op spec (the ops' specs live as long as the ops): its weight
        # operands (the draft call's too) and its input packer.
        self._weight_lists: dict[int, tuple[stack.StackSpec, list]] = {}
        self._draft_weight_lists: dict[int, tuple[draft.DraftSpec, list]] = {}
        self._packers: dict[int, step_bindings.Packer] = {}
        self._verify_packers: dict[int, step_bindings.VerifyPacker] = {}
        self._force_columns: int | None = None
        self._force_long: bool | None = None
        # The last step's tokens on the device and, per request, its row there
        # and the position it decoded.
        self._carry: torch.Tensor | None = None
        self._carried: dict[str, tuple[int, int]] = {}
        c = text_config
        self.tables = engram.layout_tables(
            tuple(c.engram_layer_ids),
            c.engram_vocab_size,
            c.engram_compressed_vocab_size,
        )
        self.shards: tuple[int, ...] = ()
        # Op widths a batch size may not run at (its plan does not fit VMEM;
        # a step then runs a wider table, or an in-between verify bucket the
        # next bucket).
        self._unfit: set[tuple[int, int]] = set()
        self._check_vmem()
        # The prompt side as the prefill program (``prefill_engine``): the
        # served snapshot for its TP 1 weight loads; windows of the step's
        # token budget.
        self.prefill_engine = None
        if prefill_checkpoint is not None:
            from vllm_torchtpu.megakernel.deepseek_v41.prefill_engine import (
                PrefillEngine,
            )

            self.prefill_engine = PrefillEngine(
                self,
                prefill_checkpoint,
                budget=int(config.max_num_batched_tokens),
                max_requests=self.max_requests,
                ranks=int(mesh.shape[axis]),
            )

    # -- load ------------------------------------------------------------------
    def share_weights(self, weights: Any) -> None:
        """Build the program's own operands next to the stock arrays (inside
        the model load, before vLLM sizes the KV cache): the pinned host
        Engram table first (its device staging is the transient peak), then
        the packed operands, then the expert-TP blobs."""
        from vllm.distributed import get_tp_group

        from vllm_torchtpu.megakernel.deepseek_v41 import expert_tp

        self.weights = weights
        group = get_tp_group()
        self.shards = expert_tp.shard_of_rank(self.rank, self.tp_rank, group.cpu_group)
        self.host_spec = engram.HostTableSpec.of(self.tables, len(self.shards))
        layers = host_engram.stock_layers(weights, stack.ENGRAM_LAYERS)
        self.host_table = host_engram.build(
            self.mesh, self.axis, self.host_spec, layers
        )
        host_engram.check(self.host_table, self.host_spec)
        logger.info("DSv4.1 host Engram table built: %s", bridge.hbm(self.rank))
        spec = self._spec(1)
        import jax

        with jax.default_device(jax.local_devices()[0]):
            built = program_weights.build_for_rank(
                spec, weights, self.tp_rank, group.device_group
            )
        self.operands = {
            k: v if k in spec.per_layer else bridge.upload(v) for k, v in built.items()
        }
        bridge.materialize(next(iter(self.operands.values())))
        self.token_map = program_weights.to_host(
            weights.top["model.engram_hash.token_map"]
        )
        self.engram_consts = self.tables.rank_constants(len(self.shards))[
            list(self.shards)
        ]
        logger.info("DSv4.1 program operands built: %s", bridge.hbm(self.rank))
        owner = self._owner_spec()
        if owner is not None:
            if self.checkpoint is None:
                raise ValueError("full-DP verify reads wo_b from the checkpoint")
            with jax.default_device(jax.local_devices()[0]):
                built = program_weights.build_owner_for_rank(
                    owner, weights, group.device_group, self.checkpoint
                )
            self.owner_operands = {k: bridge.upload(v) for k, v in built.items()}
            bridge.materialize(next(iter(self.owner_operands.values())))
            logger.info(
                "DSv4.1 full-DP attention operands built: %s", bridge.hbm(self.rank)
            )
        if self.expert_tp:
            # A program that runs the prompts too replaces the stock experts:
            # each layer's arrays go as soon as its blobs exist.
            blobs = expert_tp.build(
                self.mesh,
                self.axis,
                weights,
                self.shards,
                len(weights.layers),
                done=stock_weights.empty,
            )
            self.operands["x_w"] = blobs
            logger.info("DSv4.1 expert-TP experts built: %s", bridge.hbm(self.rank))
        if self.prefill_engine is not None:
            self.prefill_engine.build_weights(weights, self._spec(self.batches[0]))
            logger.info("DSv4.1 prefill operands built: %s", bridge.hbm(self.rank))

    def share_draft_weights(self, draft_model: Any) -> None:
        """The DSpark draft call's operands from the stock draft model (loaded
        after :meth:`share_weights`)."""
        if not self.dspark:
            raise RuntimeError("the program does not draft: no DSpark operands")
        import jax
        from vllm.distributed import get_tp_group

        from vllm_torchtpu.megakernel.deepseek_v41 import draft_weights

        with jax.default_device(jax.local_devices()[0]):
            built, vmem = draft_weights.build_for_rank(
                self._draft_spec(1),
                draft_model,
                self.tp_rank,
                get_tp_group().device_group,
                self.max_position,
            )
        self.draft_operands = {
            k: v if isinstance(v, list) else bridge.upload(v) for k, v in built.items()
        }
        self.draft_vmem = {k: bridge.upload(v) for k, v in vmem.items()}
        bridge.materialize(next(iter(self.draft_vmem.values())))
        logger.info("DSv4.1 draft operands built: %s", bridge.hbm(self.rank))
        if self.prefill_engine is not None:
            self.prefill_engine.build_context(draft_model)
            logger.info(
                "DSv4.1 prefill context operands built: %s", bridge.hbm(self.rank)
            )
            items = self.prefill_engine.footprint()
            logger.info(
                "DSv4.1 prefill operands (GiB, the decode operands' %s reused, "
                "%s equal to the decode packing): %s",
                sorted(self.prefill_engine.from_decode),
                sorted(self.prefill_engine.checked),
                ", ".join(f"{k} {v:.2f}" for k, v in items.items()),
            )

    def stock_operands(self) -> list[torch.Tensor]:
        """The stock device arrays the program's ops read in place: the
        ``per_layer`` families of its operands and the draft call's."""
        families = [*self.operands.values(), *self.draft_operands.values()]
        return [t for family in families if isinstance(family, list) for t in family]

    def released_stock(self) -> None:
        import gc

        from torch_tpu._internal.sync import synchronize

        gc.collect()
        synchronize(self.stock_operands()[:1], wait=True)
        logger.info("DSv4.1 stock arrays released: %s", bridge.hbm(self.rank))

    def prefill(self, requests: Sequence[RequestInput]) -> None:
        """A split step's prompt rows (each request's ``(computed,
        scheduled)``: the tokens before its last known one) through the
        prefill program, into the bound pool; the last token stays the
        decode step's."""
        if self.prefill_engine is None:
            raise RuntimeError('the program does not prefill: set "prefill": true')
        self.prefill_engine.run(requests)

    def bind_kv_caches(
        self, caches: Mapping[str, kv_binding.LayerCache], groups: Sequence[KVGroup]
    ) -> None:
        self.caches, self.groups = caches, groups
        self.bound = bind(caches, groups)
        logger.info("DSv4.1 program bound to the pool: %s", self.bound.pool)

    # -- specs -------------------------------------------------------------------
    def _spec(
        self,
        batch: int,
        ep: bool | None = None,
        long_context: bool = False,
        group: int = 1,
        columns: int | None = None,
    ) -> stack.StackSpec:
        if ep is None:
            ep = not self.expert_tp
        bound = self.bound
        if columns is None:
            columns = bound.record_columns if bound is not None else 64
        return serving_spec(
            batch,
            layers=stack.LAYERS,
            host_rows=self.host_spec.layer_rows,
            shards=self.shards,
            ep=ep,
            pool=bound.pool if bound is not None else None,
            block_columns=columns,
            long_context=long_context,
            group=group,
            sampling=self.sampling,
            sample_tests=self.sampling and group > 1 and not self.synthetic,
        )

    def _owner_spec(self) -> stack.StackSpec | None:
        """A full-DP verify spec of the engine's buckets, if one runs (its
        attention families are the same at every full-DP bucket)."""
        if not self.dspark:
            return None
        for batch in self.batches:
            spec = self._spec(batch, group=VERIFY)
            if spec.own:
                return spec
        return None

    def _check_vmem(self) -> None:
        """Refuse at configuration time an engine whose table width would
        push an op past the VMEM budget (static plan): every batch size,
        context class and step kind at the table's width, checked against
        the same op on a 139,264-token table (the recipes' compiled
        baseline; some of those plan past the budget and compile). A narrower
        op width that does not fit a batch is dropped for it, and so is any
        width of a bucket between powers of two."""
        from vllm.utils.math_utils import cdiv

        full = cdiv(int(self.config.max_model_len), 256)
        widths = tuple(w for w in OP_WIDTHS if w < full) + (full,)
        ranks = int(self.config.tensor_parallel_size)
        host_rows = engram.HostTableSpec.of(self.tables, ranks).layer_rows
        group = VERIFY if self.dspark else 1
        # Buckets a step may fall back from (verify buckets between powers
        # of two, below the largest).
        top = max(self.batches)
        optional = {b for b in self.batches if self.dspark and b & (b - 1) and b < top}

        def peak(batch, columns, long):
            spec = serving_spec(
                batch,
                layers=stack.LAYERS,
                host_rows=host_rows,
                shards=tuple(range(ranks)),
                ep=not self.expert_tp,
                pool=None,
                block_columns=columns,
                long_context=long,
                group=group,
                sampling=self.sampling,
                sample_tests=self.sampling and group > 1 and not self.synthetic,
            )
            plan = stack.vmem_plan(spec, strict=False)
            return plan["peak"], plan["budget"]

        refused = []
        for columns in widths:
            for batch in self.batches:
                for long in (False, True):
                    used, budget = peak(batch, columns, long)
                    if used <= budget or used <= peak(batch, BASE_COLUMNS, long)[0]:
                        continue
                    if columns != full or batch in optional:
                        self._unfit.add((columns, batch))
                        continue
                    refused.append(
                        f"{'verify ' if self.dspark else ''}B{batch} on {columns} "
                        f"columns{' (long context)' if long else ''}: "
                        f"{used / 2**20:.2f} MiB of {budget / 2**20:.2f}"
                    )
        if refused:
            raise ValueError(
                "the decode program's VMEM plan does not fit at max-model-len "
                f"{self.config.max_model_len} with max-num-seqs "
                f"{max(self.batches)}: " + "; ".join(refused)
            )

    @property
    def widths(self) -> tuple[int, ...]:
        """The page-table widths the ops run at: :data:`OP_WIDTHS` below the
        bound table's, and the table's."""
        assert self.bound is not None
        full = self.bound.record_columns
        return tuple(w for w in OP_WIDTHS if w < full) + (full,)

    def _columns(self, longest: int, batch: int) -> int:
        """The narrowest op width at ``batch`` whose table holds position
        ``longest`` (two columns of slack, as the stack's context class)."""
        if self._force_columns is not None:
            return self._force_columns
        widths = [w for w in self.widths if (w, batch) not in self._unfit]
        return next((w for w in widths if longest < (w - 2) * 256), widths[-1])

    def _fits(self, batch: int, longest: int) -> bool:
        """Whether ``batch`` has an op on a table holding position
        ``longest`` (a bucket between powers of two may lack one)."""
        widths = [w for w in self.widths if (w, batch) not in self._unfit]
        return bool(widths) and (
            longest < (widths[-1] - 2) * 256 or widths[-1] == self.widths[-1]
        )

    def _long(self, end: int) -> bool:
        """The indexer policy's context class of a step reaching ``end``."""
        if self._force_long is not None:
            return self._force_long
        return end >= stack.LONG_CONTEXT

    def _class_matters(self, batch: int, columns: int, group: int = 1) -> bool:
        """Whether the long-context class gives another spec at ``batch``
        requests of ``group`` rows on ``columns`` (the index policy's verify
        B1 only, for now): else one op serves both classes."""
        key = (batch, columns, group)
        if key not in self._class_differs:
            long = self._spec(batch, long_context=True, group=group, columns=columns)
            short = self._spec(batch, long_context=False, group=group, columns=columns)
            self._class_differs[key] = (
                dataclasses.replace(long, long_context=False) != short
            )
        return self._class_differs[key]

    def _draft_spec(self, batch: int) -> draft.DraftSpec:
        """The draft call of a DSpark step of ``batch`` requests: the serving
        shard placement, the stock GMM experts (EP), the bound pool."""
        identity = self.shards == tuple(range(len(self.shards)))
        bound = self.bound
        return draft.DraftSpec(
            requests=batch,
            synthetic=self.synthetic,
            shard_of_rank=() if identity else self.shards,
            moe_layout="ep",
            ep_words="u8",
            ep_scale_layout="blocked",
            swa_banks=bound.pool.units if bound is not None else (),
            per_layer=EXPERTS,
        )

    # -- the op ------------------------------------------------------------------
    def _op(self, batch: int, long_context: bool = False, columns: int | None = None):
        columns = columns or self.widths[-1]
        if long_context and not self._class_matters(batch, columns):
            long_context = False
        key = (batch, long_context, columns)
        if key in self._ops:
            return self._ops[key]
        spec = self._spec(batch, long_context=long_context, columns=columns)
        body, packed = step_body(spec)
        assert spec.pool is not None
        banks = len(spec.pool.bank_rows)
        # vector, carry, weights, pool banks, scale banks (lists: a torch
        # schema takes at most 64 arguments).
        in_specs = (P(self.axis),) * 5
        out_specs = (P(), P(self.axis)) + (P(self.axis),) * (2 * banks)
        op = bridge.register_op(
            f"pallas::dsv41_decode_b{batch}_l{spec.layers}_{spec.experts_layout}"
            + ("_long" if long_context else "")
            + (f"_c{columns}" if columns != self.widths[-1] else ""),
            self.mesh,
            body,
            in_specs,
            out_specs,
            donate_argnums=(3, 4),
            # The spec is everything the trace bakes in (with the source,
            # library versions and mesh the export cache keys on); the trace
            # is the same on every worker, so they share one cache entry.
            export_key=repr(spec),
            list_args=(2, 3, 4),
            rank_invariant=True,
        )
        self._ops[key] = (spec, bridge.FastOp(op), packed)
        return self._ops[key]

    def _dspark_op(
        self, batch: int, long_context: bool = False, columns: int | None = None
    ):
        columns = columns or self.widths[-1]
        if long_context and not self._class_matters(batch, columns, VERIFY):
            long_context = False
        key = ("dspark", batch, long_context, columns)
        if key in self._ops:
            return self._ops[key]
        spec = self._spec(
            batch, long_context=long_context, group=VERIFY, columns=columns
        )
        dspec = self._draft_spec(batch)
        if dspec.verify_padded != spec.padded:
            raise ValueError(
                "the draft's features and the verify rows must share padding"
            )
        body, packed = dspark_body(spec, dspec, self.max_position, self.axis)
        assert spec.pool is not None
        banks = len(spec.pool.bank_rows)
        # vector, carry, weights, draft weights, draft VMEM operands, pool
        # banks, scale banks (lists: a torch schema takes at most 64 arguments).
        op = bridge.register_op(
            f"pallas::dsv41_dspark_b{batch}_l{spec.layers}_{spec.experts_layout}"
            + ("_long" if long_context else "")
            + (f"_c{columns}" if columns != self.widths[-1] else ""),
            self.mesh,
            body,
            (P(self.axis),) * 7,
            (P(), P(self.axis)) + (P(self.axis),) * (2 * banks),
            donate_argnums=(5, 6),
            export_key=repr((spec, dspec, self.max_position)),
            list_args=(2, 3, 4, 5, 6),
            rank_invariant=True,
        )
        self._ops[key] = (spec, dspec, bridge.FastOp(op), packed)
        return self._ops[key]

    def _draft_weights(self, dspec: draft.DraftSpec) -> list[torch.Tensor]:
        from vllm_torchtpu.megakernel.deepseek_v41.draft_weights import (
            SHARED_WITH_TARGET,
        )

        cached = self._draft_weight_lists.get(id(dspec))
        if cached is not None and cached[0] is dspec:
            return cached[1]
        out = []
        for name in draft.weight_shapes(dspec, self.max_position):
            if name in SHARED_WITH_TARGET:
                out.append(self.operands[SHARED_WITH_TARGET[name]])
            elif name in dspec.per_layer:
                out += list(self.draft_operands[name])
            else:
                out.append(self.draft_operands[name])
        self._draft_weight_lists[id(dspec)] = (dspec, out)
        return out

    def _draft_vmem(self, dspec: draft.DraftSpec) -> list[torch.Tensor]:
        sink = "sink_dp8" if dspec.attention_kind == "dp8" else "sink"
        return [
            self.draft_vmem[sink if name == "sink" else name]
            for name in draft.VMEM_NAMES
        ]

    def _weights(self, spec: stack.StackSpec) -> list[torch.Tensor]:
        cached = self._weight_lists.get(id(spec))
        if cached is not None and cached[0] is spec:
            return cached[1]
        out = []
        for name in spec.weight_shapes():
            if name == "engram_table":
                out.append(self.host_table)
            elif spec.own and name in program_weights.OWNER_FAMILIES:
                out.append(self.owner_operands[name])
            elif name in spec.per_layer:
                out += list(self.operands[name])
            else:
                out.append(self.operands[name])
        self._weight_lists[id(spec)] = (spec, out)
        return out

    # -- steps -------------------------------------------------------------------
    def _inputs(self, spec: stack.StackSpec, requests, packed) -> np.ndarray:
        """The op's packed int32 input vector for ``requests`` (plain decodes),
        by the spec's vectorized packer."""
        bound = self.bound
        assert bound is not None
        packer = self._packers.get(id(spec))
        if packer is None or packer.spec is not spec:
            packer = self._packers[id(spec)] = step_bindings.Packer(
                spec,
                packed,
                rank=self.rank,
                token_map=self.token_map,
                engram_consts=self.engram_consts,
                swa_geometry=[step_bindings.swa_units(g) for g in bound.swa],
                swa_groups=bound.swa_group,
                record_group=bound.record_group,
                ring_group=bound.ring_group,
                pool=bound.pool,
            )
        return packer(requests, self._carried)

    def _run(self, batch: int, requests) -> torch.Tensor:
        assert self.bound is not None
        # The indexer policy's context class: the step's longest request.
        longest = max((r.computed for r in requests), default=0)
        spec, op, packed = self._op(
            batch, self._long(longest + 1), self._columns(longest, batch)
        )
        vector = self._inputs(spec, requests, packed)
        if self._carry is None:
            self._carry = bridge.upload(np.zeros(CARRY, np.int32))
        out = op(
            bridge.upload(vector[None]),
            self._carry,
            self._weights(spec),
            list(self.bound.banks),
            list(self.bound.scales),
        )
        n = 2 * len(self.bound.banks)
        tokens, self._carry, pools = out[0], out[1], out[2 : 2 + n]
        self._carried = {r.req_id: (b, r.computed) for b, r in enumerate(requests)}
        for old, fresh in zip(self.bound.banks + self.bound.scales, pools, strict=True):
            if fresh is not old:
                old.set_(fresh)
        return tokens

    def _verify_inputs(self, spec, requests, packed) -> np.ndarray:
        """:func:`pack_verify_inputs`' vector, by the spec's vectorized
        packer."""
        bound = self.bound
        assert bound is not None
        # A request the last op ran continues from its carry row (the host's
        # computed runs ahead of it by the drafts the device rejected).
        source = [self._carried.get(r.req_id, (-1, 0))[0] for r in requests]
        packer = self._verify_packers.get(id(spec))
        if packer is None or packer.spec is not spec:
            packer = self._verify_packers[id(spec)] = step_bindings.VerifyPacker(
                spec,
                packed,
                rank=self.rank,
                token_map=self.token_map,
                engram_consts=self.engram_consts,
                swa_geometry=[step_bindings.swa_units(g) for g in bound.swa],
                swa_groups=bound.swa_group,
                draft_geometry=[step_bindings.swa_units(g) for g in bound.draft_swa],
                draft_groups=bound.draft_group,
                record_group=bound.record_group,
                ring_group=bound.ring_group,
                pool=bound.pool,
                block=draft.BLOCK,
            )
        return packer(requests, source, self.thresholds, (SEED, self._steps))

    def _run_dspark(self, batch: int, requests) -> torch.Tensor:
        assert self.bound is not None
        longest = max((r.computed + r.scheduled for r in requests), default=0)
        if self._force_columns is None:
            batch = next(
                b
                for b in self.batches
                if b >= batch and self._fits(b, longest + VERIFY)
            )
        spec, dspec, op, packed = self._dspark_op(
            batch,
            self._long(longest + VERIFY),
            self._columns(longest + VERIFY, batch),
        )
        vector = self._verify_inputs(spec, requests, packed)
        if self._carry is None:
            self._carry = bridge.upload(np.zeros(CARRY * CARRY_LANES, np.int32))
        out = op(
            bridge.upload(vector[None]),
            self._carry,
            self._weights(spec),
            self._draft_weights(dspec),
            self._draft_vmem(dspec),
            list(self.bound.banks),
            list(self.bound.scales),
        )
        n = 2 * len(self.bound.banks)
        tokens, self._carry, pools = out[0], out[1], out[2 : 2 + n]
        self._steps += 1
        self._carried = {r.req_id: (b, r.computed) for b, r in enumerate(requests)}
        for old, fresh in zip(self.bound.banks + self.bound.scales, pools, strict=True):
            if fresh is not old:
                old.set_(fresh)
        return tokens

    def _warm_keys(self) -> list[tuple[int, int, bool]]:
        """``(columns, batch, long_context)`` of every op a step can run: each
        batch size at each table width, the long-context class only where it
        changes the spec."""
        group = VERIFY if self.dspark else 1
        keys = []
        for columns in self.widths:
            for batch in self.batches:
                if (columns, batch) in self._unfit:
                    continue
                keys.append((columns, batch, False))
                if self._class_matters(batch, columns, group):
                    keys.append((columns, batch, True))
        return keys

    def _precompile(self, keys, calls: Sequence[Any] = ()) -> None:
        """Compile the ops of ``keys`` and ``calls`` concurrently, shared over
        the host's workers (``compilation.compile_ops``), from shape-only
        operands."""
        from vllm_torchtpu.megakernel.compilation import CompileCall, compile_ops

        assert self.bound is not None
        lanes = CARRY * CARRY_LANES if self.dspark else CARRY
        carry = torch.empty((1, lanes), dtype=torch.int32)
        pools = (list(self.bound.banks), list(self.bound.scales))
        calls = list(calls)
        for columns, batch, long in keys:
            if self.dspark:
                spec, dspec, op, packed = self._dspark_op(batch, long, columns)
                own = (self._draft_weights(dspec), self._draft_vmem(dspec))
                size = self._verify_inputs(spec, [], packed).size
            else:
                spec, op, packed = self._op(batch, long, columns)
                own = ()
                size = self._inputs(spec, [], packed).size
            vector = torch.empty((1, 1, size), dtype=torch.int32)
            operands = (vector, carry, self._weights(spec), *own, *pools)
            # The torch op itself (a FastOp's first call registers its kernel).
            op = getattr(op, "op", op)
            calls.append(CompileCall(op, operands, {}, priority=batch * columns))
        compile_ops(sorted(calls, key=lambda c: -c.priority))

    def warmup(self, strict: bool = True) -> int:
        """Compile every op a step can run (:meth:`_warm_keys`), then run each
        once in the same order on every rank. Returns the bytes the decode and
        prefill programs reloaded on their second run (0: all stay resident
        together); ``strict`` raises instead."""
        from vllm_torchtpu.megakernel.deepseek_v41.prefill_engine import in_use

        run = self._run_dspark if self.dspark else self._run
        keys = self._warm_keys()
        # The prefill programs compile in the same round: their traces overlap
        # the decode programs' compiles.
        calls, prefill_runs = (
            self.prefill_engine.warm_calls()
            if self.prefill_engine is not None
            else ([], [])
        )
        self._precompile(keys, calls)

        def run_all() -> dict:
            grown = {}
            for columns, batch, long in keys:
                self._force_columns, self._force_long = columns, long
                before = in_use()
                try:
                    bridge.materialize(run(batch, []))
                finally:
                    self._force_columns = self._force_long = None
                grown[(columns, batch, long)] = round((in_use() - before) / 2**30, 3)
            return grown

        grown = run_all()
        logger.info(
            "DSv4.1 decode ops resident (GiB) by (columns, batch, long): %s; sum %.3f",
            grown,
            sum(grown.values()),
        )
        if self.prefill_engine is None:
            return 0
        short = self.prefill_engine.warmup(prefill_runs, strict)
        # The decode ops again, after the prefill programs loaded: one that
        # grows was unloaded to make room (both sides must stay resident
        # together).
        again = run_all()
        reloaded = {k: v for k, v in again.items() if abs(v) >= 0.05}
        if reloaded:
            if strict:
                raise RuntimeError(
                    f"decode ops (columns, batch, long) {reloaded} GiB changed HBM in "
                    "use on their second run, after the prefill warmup: the decode "
                    "and prefill programs do not stay resident together; lower "
                    "gpu_memory_utilization"
                )
            short += int(sum(max(v, 0.0) for v in reloaded.values()) * 2**30)
        return short

    def release_kv_caches(self) -> None:
        """Drop the bound caches and every op, operand list and packer built
        for their pool (a pool of another size binds next)."""
        self.caches, self.groups, self.bound = {}, (), None
        self._ops.clear()
        self._class_differs.clear()
        self._weight_lists.clear()
        self._draft_weight_lists.clear()
        self._packers.clear()
        self._verify_packers.clear()
        self._carry, self._carried = None, {}
        if self.prefill_engine is not None:
            self.prefill_engine.release_ops()

    def step(self, step_input: StepInput) -> StepOutput:
        requests = list(step_input.requests)
        # The rows this step computes come first; the rest (a split step's
        # partial prompt chunks) are padding rows that produce no token.
        live = next((i for i, r in enumerate(requests) if r.scheduled <= 0), None)
        rows = requests[:live]
        if any(r.scheduled > 0 for r in requests[len(rows) :]):
            raise ValueError("the program's rows must come first in the batch")
        batch = next((b for b in self.batches if b >= len(requests)), None)
        if batch is None:
            raise ValueError(
                f"{len(requests)} requests exceed the compiled batch sizes "
                f"{self.batches}"
            )
        for req_id in step_input.finished or ():
            self._carried.pop(req_id, None)
        width = VERIFY if self.dspark else 1
        if not rows:  # only partial prompt chunks: no op, no tokens
            self._carried = {}  # the next op's carry is not this one's
            return StepOutput(bridge.upload(np.full((batch, width), -1, np.int32))[0])
        if self.dspark:
            return StepOutput(self._run_dspark(batch, rows))
        return StepOutput(self._run(batch, rows))
