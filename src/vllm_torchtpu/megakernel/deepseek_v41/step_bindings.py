# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Per-step operands of the decode stack from the runner's step input.

:func:`scalars` builds the stack's SMEM operands (``StackSpec.scalar_shapes``)
for a step of plain decodes: each request's next token at position
``computed`` (its committed last token: a switch from the stock forward
commits the previous step's tokens first), its SWA window's pages, its
compressed blocks, the Engram history (the mapped ids of the three tokens
before the step, from the request's token row), and each request's first row
in the ratio-2 compressor ring pool.

SWA pages: the v2 pools hold, in every block of a layer's group, one 64-token
page of the layer at a fixed offset of whole 128-row pages, so logical page
``j`` of a request is page unit ``table[j] * stride + offset`` of the pool
seen as ``[units, 128, 128]`` int32 (:func:`swa_units`), counted across its
banks. Bound to the pool (``StackSpec.swa_banks``) the stack reads each
layer's units of the step's window (:func:`window_pages`); with its own pool
it holds the window at :func:`stack_pages` (``1 + b * columns + c``; 0 is the
null page).
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from vllm_torchtpu.megakernel.deepseek_v41 import kv_binding
from vllm_torchtpu.megakernel.deepseek_v41.kernels import (
    draft,
    engram,
    sampling,
    stack,
)
from vllm_torchtpu.megakernel.program import RequestInput

SWA_PAGE = 64
WINDOW = 128
PAGE_ROWS = 2 * SWA_PAGE  # 128-word rows of one SWA page
HISTORY = 3


def sampling_shapes(spec: stack.StackSpec) -> dict[str, tuple[int, ...]]:
    """A sampling op's per-request fields (after its scalars): ``inv_temp``
    (``1 / T`` as FP32 bits, 0 = greedy) and ``seeds`` (two 32-bit words)."""
    if not spec.sampling:
        return {}
    return {"inv_temp": (spec.requests,), "seeds": (spec.requests, 2)}


def sampling_values(
    spec: stack.StackSpec, requests: Sequence[RequestInput]
) -> dict[str, np.ndarray]:
    """:func:`sampling_shapes`' fields for ``requests`` (later slots greedy)
    and the stack's ``sample_mode`` scalar (1: a request samples)."""
    if not spec.sampling:
        return {}
    out = {k: np.zeros(v, np.int32) for k, v in sampling_shapes(spec).items()}
    out["sample_mode"] = np.zeros(1, np.int32)
    _write_sampling(out, requests)
    return out


def _write_sampling(v, requests: Sequence[RequestInput]) -> None:
    params = [(r.sampling.temperature, r.sampling.seed) for r in requests]
    if not any(t > 0 for t, _ in params):
        return
    lanes = sampling.request_lanes(params, len(params))
    v["inv_temp"][: len(params)] = lanes[:, sampling.INV_T]
    v["seeds"][: len(params)] = lanes[:, 1:3]
    v["sample_mode"][0] = 1


def swa_units(geometry: kv_binding.CacheGeometry) -> tuple[int, int]:
    """``(stride, offset)``: page unit of block ``k`` = ``k * stride + offset``."""
    if geometry.kind is not kv_binding.CacheKind.SWA:
        raise ValueError(f"{geometry.kind} is not an SWA cache")
    stride, offset = geometry.block_stride_rows, geometry.block_offset_rows
    if stride % PAGE_ROWS or offset % PAGE_ROWS:
        raise NotImplementedError("SWA pages must sit at whole 128-row units")
    return (
        geometry.block_stride_rows // PAGE_ROWS,
        geometry.block_offset_rows // PAGE_ROWS,
    )


def window_first(position: int) -> int:
    """Logical page of the window's first position (column 0 of the table)."""
    return max(position - (WINDOW - 1), 0) // SWA_PAGE


def window_pages(
    spec: stack.StackSpec,
    requests: Sequence[RequestInput],
    tables: Sequence[np.ndarray],
    geometry: kv_binding.CacheGeometry,
) -> np.ndarray:
    """One layer's bank units of every request's window columns
    ``[requests, swa_columns]`` (0, the null page, past the request's table);
    ``tables[b]`` the request's block-table row in the layer's group."""
    stride, offset = swa_units(geometry)
    out = np.zeros((spec.requests, spec.swa_columns), np.int64)
    for b, (request, table) in enumerate(zip(requests, tables, strict=True)):
        first = window_first(request.computed)
        last = request.computed // SWA_PAGE
        for c in range(min(spec.swa_columns, last - first + 1)):
            out[b, c] = int(table[first + c]) * stride + offset
    return out


def stack_pages(spec: stack.StackSpec) -> np.ndarray:
    """The stack pool's page of each request's window column."""
    b = np.arange(spec.requests)[:, None]
    return (1 + b * spec.swa_columns + np.arange(spec.swa_columns)).reshape(-1)


def history(
    token_map: np.ndarray, token_ids: np.ndarray, position: int, sentinel: int
) -> list[int]:
    """Mapped ids of positions ``position - 1 - c`` (c = 0, 1, 2): the pad id
    (2) before the sequence, the dead id for the image sentinel."""
    out = []
    for c in range(HISTORY):
        p = position - 1 - c
        if p < 0:
            out.append(2)
        elif int(token_ids[p]) == sentinel:
            out.append(engram.DEAD_ID)
        else:
            out.append(int(token_map[int(token_ids[p])]))
    return out


def scalars(
    spec: stack.StackSpec,
    requests: Sequence[RequestInput],
    *,
    rank: int,
    token_map: np.ndarray,
    engram_consts: np.ndarray,
    block_tables: Sequence[np.ndarray] = (),
    swa_units: np.ndarray | None = None,
    ring_bases: Sequence[int] | None = None,
) -> dict[str, np.ndarray]:
    """The stack's scalar operands for plain-decode ``requests`` (one row
    each, ``spec.group == 1``) on kernel rank ``rank``; ``engram_consts``
    ``[ranks, 64]`` (``HashTables.rank_constants`` of the serving shard
    placement); ``block_tables[b]`` request ``b``'s compressed-group row;
    ``swa_units`` ``[layers, requests, columns]`` each layer's window units in
    the bound pool (:func:`window_pages`; ``spec.swa_banks`` set);
    ``ring_bases[b]`` request ``b``'s first row in the ratio-2 ring pool."""
    if spec.group != 1:
        raise NotImplementedError("the program's verify rows are not bound yet")
    if len(requests) > spec.requests:
        raise ValueError(f"{len(requests)} requests exceed the stack's {spec.requests}")
    shapes = spec.scalar_shapes()
    out = {k: np.zeros(shape, np.int32) for k, shape in shapes.items()}
    out["rank"][0] = rank
    out["positions"][:] = -1
    sentinel = spec.engram.sentinel
    for b, request in enumerate(requests):
        if request.scheduled != 1 or request.computed + 1 != request.num_tokens:
            raise ValueError(
                f"{request.req_id}: {request.scheduled} tokens at {request.computed} "
                f"of {request.num_tokens}: not a plain decode of its last token"
            )
        p = request.computed
        out["ids"][b] = int(request.token_ids[p])
        out["positions"][b] = p
        out["lengths"][b] = p + 1
        out["swa_first"][b] = window_first(p)
        out["row_request"][b] = b
        out["chunk_start"][b] = p
        out["prior"][HISTORY * b : HISTORY * (b + 1)] = history(
            token_map, request.token_ids, p, sentinel
        )
        out["keep"][b] = 1
        if b < len(block_tables):
            row = np.asarray(block_tables[b])[: spec.block_columns]
            out["blocks"][
                b * spec.block_columns : b * spec.block_columns + row.size
            ] = row
    out["row_request"][len(requests) :] = max(len(requests) - 1, 0)
    if spec.swa_banks:
        if swa_units is None:
            raise ValueError("a bound SWA pool needs every layer's window units")
        units = np.zeros((spec.layers, spec.requests, spec.swa_columns), np.int64)
        units[:, : len(requests)] = np.asarray(swa_units)[:, : len(requests)]
        out["swa_pages"][:] = units.reshape(-1)
    else:
        out["swa_pages"][:] = stack_pages(spec)
    out["engram_consts"][:] = engram_consts[rank]
    out["live"][0] = len(requests)
    if ring_bases is not None:
        out["ring_base"][: len(requests)] = np.asarray(ring_bases)[: len(requests)]
    return out


def verify_scalars(
    spec: stack.StackSpec,
    requests: Sequence[RequestInput],
    *,
    rank: int,
    token_map: np.ndarray,
    engram_consts: np.ndarray,
    block_tables: Sequence[np.ndarray],
    swa_units: np.ndarray,
    swa_first: np.ndarray,
    ring_bases: Sequence[int],
) -> dict[str, np.ndarray]:
    """The stack's scalar operands for DSpark verify rows (``spec.group``
    rows per request) as the host knows them: request ``b``'s rows at
    ``computed .. computed + group - 1``, row 0's id its last known token,
    the others 0 (a request continuing from the device's last step takes
    its ids, positions and history from there instead); Engram history of
    ``computed``. ``swa_first[b]`` / ``swa_units`` ``[layers, requests,
    columns]``: the window columns covering every position the step can
    read (``decoder.verify_span``)."""
    g = spec.group
    if len(requests) > spec.requests:
        raise ValueError(f"{len(requests)} requests exceed the stack's {spec.requests}")
    out = {k: np.zeros(shape, np.int32) for k, shape in spec.scalar_shapes().items()}
    out["rank"][0] = rank
    out["positions"][:] = -1
    sentinel = spec.engram.sentinel
    for b, request in enumerate(requests):
        if request.scheduled < 1 or request.computed + 1 != request.num_tokens:
            raise ValueError(
                f"{request.req_id}: {request.scheduled} tokens at {request.computed} "
                f"of {request.num_tokens}: not a verify of its last token"
            )
        p = request.computed
        rows = slice(b * g, (b + 1) * g)
        out["ids"][b * g] = int(request.token_ids[p])
        out["positions"][rows] = p + np.arange(g)
        out["lengths"][rows] = p + 1 + np.arange(g)
        out["row_request"][rows] = b
        out["keep"][rows] = 1
        out["chunk_start"][b] = p
        out["prior"][HISTORY * b : HISTORY * (b + 1)] = history(
            token_map, request.token_ids, p, sentinel
        )
        row = np.asarray(block_tables[b])[: spec.block_columns]
        out["blocks"][b * spec.block_columns : b * spec.block_columns + row.size] = row
    n = len(requests)
    out["row_request"][n * g :] = max(n - 1, 0)
    out["swa_first"][:n] = np.asarray(swa_first)[:n]
    units = np.zeros((spec.layers, spec.requests, spec.swa_columns), np.int64)
    units[:, :n] = np.asarray(swa_units)[:, :n]
    out["swa_pages"][:] = units.reshape(-1)
    out["engram_consts"][:] = engram_consts[rank]
    out["live"][0] = n
    out["ring_base"][:n] = np.asarray(ring_bases)[:n]
    return out


def index_pages(
    spec: stack.StackSpec, block_tables: Sequence[np.ndarray]
) -> dict[str, np.ndarray]:
    """The indexer's page tables (``StackSpec.cache_shapes``): each request's
    compressed blocks (one index-K page per block at either ratio), one row
    per indexer request slot; past a request's blocks and for padding slots
    the null block 0."""
    out = {}
    for ratio in (2, 1):
        table = np.zeros((spec.index_slots, spec.index_pages(ratio)), np.int32)
        for b, row in enumerate(block_tables):
            row = np.asarray(row)
            width = min(row.size, table.shape[1], spec.block_columns)
            table[b, :width] = row[:width]
        out[f"index_pages_r{ratio}"] = table
    return out


def index_pages_from_blocks(spec: stack.StackSpec, blocks):
    """:func:`index_pages`'s tables from the ``blocks`` scalar (each request's
    compressed-group row, the null block past it and for padding requests),
    as JAX arrays: the op builds them on the device, so the packed vector
    carries the rows once."""
    import jax.numpy as jnp

    rows = blocks.reshape(spec.requests, spec.block_columns)
    out = {}
    for ratio in (2, 1):
        slots, pages = spec.index_slots, spec.index_pages(ratio)
        width = min(pages, spec.block_columns)
        table = jnp.zeros((slots, pages), jnp.int32)
        out[f"index_pages_r{ratio}"] = table.at[: spec.requests, :width].set(
            rows[:, :width]
        )
    return out


def ring_bases(pool: stack.BoundPool, ring_tables: Sequence[np.ndarray]) -> list[int]:
    """Each request's ring record 0 in the bound pool: the ratio-2 rings live
    in the first block of the request's ring-group row (8 tokens a block,
    position ``p`` in ring record ``p % 8``)."""
    return [pool.ring_base(int(np.asarray(row)[0])) for row in ring_tables]


class Packer:
    """The decode op's packed int32 input vector for one ``spec``, filled in
    place: the fields of :func:`scalars` (bound SWA pool), :func:`index_pages`
    and each row's carry source, in the order ``packed``, with the same
    values. The step-invariant parts (rank, Engram constants, padding
    defaults) are written once; a step copies them and writes the requests'
    rows. Two buffers alternate, so a vector handed to an upload is not
    rewritten by the next step.

    ``swa_geometry``: each target layer's ``(stride, offset)`` page units
    (:func:`swa_units`) and ``swa_groups`` its KV group; ``record_group`` /
    ``ring_group`` the compressed caches' and the ratio-2 rings' groups."""

    def __init__(
        self,
        spec: stack.StackSpec,
        packed: Sequence[str],
        *,
        rank: int,
        token_map: np.ndarray,
        engram_consts: np.ndarray,
        swa_geometry: Sequence[tuple[int, int]],
        swa_groups: Sequence[int],
        record_group: int,
        ring_group: int,
        pool: stack.BoundPool,
    ) -> None:
        if spec.group != 1:
            raise NotImplementedError("the program's verify rows are not bound yet")
        if not spec.swa_banks:
            raise ValueError("the packer serves a bound SWA pool")
        self.spec, self.token_map = spec, token_map
        self.sentinel = spec.engram.sentinel
        self.record_group, self.ring_group, self.pool = record_group, ring_group, pool
        cache_shapes = spec.cache_shapes()
        shapes = dict(spec.scalar_shapes())
        for ratio in (2, 1):
            name = f"index_pages_r{ratio}"
            if name in packed:  # else the op builds them from ``blocks``
                shapes[name] = cache_shapes[name][0]
        shapes["source"] = (spec.padded,)
        shapes |= sampling_shapes(spec)
        if sorted(shapes) != sorted(packed):
            raise ValueError(
                f"packed names {list(packed)} are not the op's {sorted(shapes)}"
            )
        self.field: dict[str, np.ndarray] = {}
        at, layout = 0, []
        for name in packed:
            size = int(np.prod(shapes[name]))
            layout.append((name, at, size, shapes[name]))
            at += size
        self.size = at
        base = np.zeros(at, np.int32)
        self.buffers = [base, base.copy(), base.copy()]
        self._views = [
            {name: buf[a : a + n].reshape(shape) for name, a, n, shape in layout}
            for buf in self.buffers
        ]
        v = self._views[0]
        v["rank"][0] = rank
        v["positions"][:] = -1
        v["engram_consts"][:] = engram_consts[rank]
        v["source"][:] = -1
        self.turn = 1
        self.units_shape = (spec.layers, spec.requests, spec.swa_columns)
        self.target = _LayerUnits(swa_geometry[: spec.layers], swa_groups)

    def __call__(
        self, requests: Sequence[RequestInput], carried: dict[str, tuple[int, int]]
    ) -> np.ndarray:
        spec = self.spec
        n = len(requests)
        if n > spec.requests:
            raise ValueError(f"{n} requests exceed the stack's {spec.requests}")
        out = self.buffers[self.turn]
        v = self._views[self.turn]
        self.turn = 3 - self.turn
        np.copyto(out, self.buffers[0])
        v["row_request"][n:] = max(n - 1, 0)
        v["live"][0] = n
        if not n:
            return out
        p = np.empty(n, np.int64)
        prior = np.zeros((n, HISTORY), np.int64)
        known = np.ones((n, HISTORY), bool)
        source = v["source"]
        cols = spec.block_columns
        blocks = v["blocks"]
        pages = [v[k] for k in ("index_pages_r2", "index_pages_r1") if k in v]
        ring = v["ring_base"]
        for b, request in enumerate(requests):
            if request.scheduled != 1 or request.computed + 1 != request.num_tokens:
                raise ValueError(
                    f"{request.req_id}: {request.scheduled} tokens at "
                    f"{request.computed} of {request.num_tokens}: not a plain "
                    "decode of its last token"
                )
            at = request.computed
            p[b] = at
            ids = request.token_ids
            v["ids"][b] = ids[at]
            for c in range(HISTORY):
                if at - 1 - c >= 0:
                    prior[b, c] = ids[at - 1 - c]
                else:
                    known[b, c] = False
            row = np.asarray(request.block_tables[self.record_group])[:cols]
            blocks[b * cols : b * cols + row.size] = row
            for table in pages:
                width = min(row.size, table.shape[1])
                table[b, :width] = row[:width]
            ring[b] = self.pool.ring_base(
                int(np.asarray(request.block_tables[self.ring_group])[0])
            )
            row_of, position = carried.get(request.req_id, (-1, -2))
            if position + 1 == at:
                source[b] = row_of
        v["positions"][:n] = p
        v["lengths"][:n] = p + 1
        first = np.maximum(p - (WINDOW - 1), 0) // SWA_PAGE
        v["swa_first"][:n] = first
        v["row_request"][:n] = np.arange(n)
        v["chunk_start"][:n] = p
        v["keep"][:n] = 1
        image = prior == self.sentinel
        mapped = np.where(
            image, engram.DEAD_ID, self.token_map[np.where(image, 0, prior)]
        )
        v["prior"][: HISTORY * n] = np.where(known, mapped, 2).reshape(-1)
        units = v["swa_pages"].reshape(self.units_shape)
        _window_units(units, requests, first, p // SWA_PAGE, self.target)
        if "inv_temp" in v:
            _write_sampling(v, requests)
        return out


class CarryFields:
    """The scalars of a DSpark step that continue from the last step's carry
    (``draft._carry_lanes``), as one int32 vector: the fields of ``shapes`` in
    order. Word ``k`` is the host's value, or (a continuing request's) the
    carry word ``index[k]`` plus ``add[k]``: the stack's ``ids``,
    ``positions``, ``lengths``, ``chunk_start`` and ``prior``, the ``drafts``
    to accept (-1: none) and, sampling, the head rows' positions and the
    drafts they verify."""

    def __init__(self, spec: stack.StackSpec) -> None:
        b, g, p, t = spec.requests, spec.group, spec.padded, spec.rows
        rows = np.full(p, -1)
        rows[:t] = np.arange(t) // g
        step = np.where(rows < 0, 0, np.arange(p) % g)
        each = np.arange(b)
        base, history = draft.CARRY_BASE, draft.CARRY_HISTORY
        # Per field: the words' request (-1: the host's), carry lane, addend
        # and the drafts the request must have for the word to continue.
        fields = {
            "ids": (rows, step, 0, 0),
            "positions": (rows, base, step, 0),
            "lengths": (rows, base, step + 1, 0),
            "chunk_start": (each, base, 0, 0),
            "prior": (
                np.repeat(each, HISTORY),
                history + np.tile(np.arange(HISTORY), b),
                0,
                0,
            ),
            "drafts": _draft_words(
                np.repeat(each, g - 1), np.tile(np.arange(g - 1), b)
            ),
        }
        self.group, self.head_rows = g, None
        if spec.sampling:
            # Row j verifies d_{j+1}: its sample is the residual without it
            # (the row after the last draft samples the target as is).
            self.head_rows = spec.head_row_of_step_row()
            self.head_padded = spec.head.padded_rows
            request = np.full(self.head_padded, -1)
            request[self.head_rows] = np.arange(t) // g
            row = np.zeros(self.head_padded, np.int64)
            row[self.head_rows] = np.arange(t) % g
            fields["head_positions"] = (request, base, row, 0)
            fields["head_exclude"] = _draft_words(
                np.where(row < g - 1, request, -1), row
            )
        self.shapes = {k: (v[0].size,) for k, v in fields.items()}
        columns = [
            [np.broadcast_to(np.asarray(v[i]), v[0].shape) for v in fields.values()]
            for i in range(4)
        ]
        request, lane, add, need = (np.concatenate(c) for c in columns)
        self._request, self._lane, self._need = request, lane, need
        self.add = add.astype(np.int32)
        self.size = add.size

    def index(self, source: np.ndarray, drafts_ok: np.ndarray) -> np.ndarray:
        """Each word's carry word (-1: the host's) from the requests' carry
        rows (-1: none) and the drafts the scheduler counts on."""
        row = np.append(source, -1)[self._request]
        ok = np.append(drafts_ok, 0)[self._request]
        return np.where(
            (row >= 0) & (self._need <= ok), row * draft.CARRY_LANES + self._lane, -1
        )

    def host_values(self, values: dict) -> dict[str, np.ndarray]:
        """The words no scalar of the stack holds, for fresh requests (no
        drafts), and the head rows' sampling parameters (``head_shapes``) from
        the requests' (``sampling_shapes``)."""
        out = {"drafts": np.full(self.shapes["drafts"], -1, np.int32)}
        if self.head_rows is None:
            return out
        g, t = self.group, self.head_rows.size

        def head(rows, fill=0):
            column = np.full(self.head_padded, fill, np.int32)
            column[self.head_rows] = rows
            return column

        out["head_positions"] = head(values["positions"][:t])
        out["head_exclude"] = np.full(self.head_padded, -1, np.int32)
        out["head_inv_t"] = head(np.repeat(values["inv_temp"], g))
        out["head_seed_lo"] = head(np.repeat(values["seeds"][:, 0], g))
        out["head_seed_hi"] = head(np.repeat(values["seeds"][:, 1], g))
        return out

    def head_shapes(self) -> dict[str, tuple[int, ...]]:
        """The head rows' sampling fields (all from the host)."""
        if self.head_rows is None:
            return {}
        names = ("head_inv_t", "head_seed_lo", "head_seed_hi")
        return {k: (self.head_padded,) for k in names}


def _draft_words(request, j):
    """Words holding draft ``j`` of ``request``, where the step verifies it."""
    return request, 1 + j, 0, j + 1


class VerifyPacker:
    """The DSpark op's packed int32 input vector for one verify ``spec``
    (``decoder.pack_verify_inputs``'s fields and values, in the order
    ``packed``), filled in place like :class:`Packer`: the stack's verify
    scalars (:func:`verify_scalars`), the indexer page tables when packed,
    what continues from the carry (:class:`CarryFields`), the draft layers'
    window units, the synthetic thresholds and the draws' seed. The windows
    cover every position the step can read: ``computed - block - 127`` to
    ``computed + 2 block + 1`` (``decoder.verify_span``)."""

    def __init__(
        self,
        spec: stack.StackSpec,
        packed: Sequence[str],
        *,
        rank: int,
        token_map: np.ndarray,
        engram_consts: np.ndarray,
        swa_geometry: Sequence[tuple[int, int]],
        swa_groups: Sequence[int],
        draft_geometry: Sequence[tuple[int, int]],
        draft_groups: Sequence[int],
        record_group: int,
        ring_group: int,
        pool: stack.BoundPool,
        block: int,
    ) -> None:
        if not spec.swa_banks:
            raise ValueError("the packer serves a bound SWA pool")
        self.spec, self.token_map, self.block = spec, token_map, block
        self.sentinel = spec.engram.sentinel
        self.record_group, self.ring_group, self.pool = record_group, ring_group, pool
        b, cols = spec.requests, spec.swa_columns
        cache_shapes = spec.cache_shapes()
        shapes = dict(spec.scalar_shapes())
        for ratio in (2, 1):
            name = f"index_pages_r{ratio}"
            if name in packed:  # else the op builds them from ``blocks``
                shapes[name] = cache_shapes[name][0]
        self.fields = fields = CarryFields(spec)
        shapes |= fields.shapes | fields.head_shapes()
        shapes |= {
            "carry_index": (fields.size,),
            "d_swa_pages": (len(draft_geometry) * b * cols,),
            "thresholds": (8,),
            "seed": (2,),
        }
        if sorted(shapes) != sorted(packed):
            raise ValueError(
                f"packed names {list(packed)} are not the op's {sorted(shapes)}"
            )
        at, layout = 0, []
        for name in packed:
            size = int(np.prod(shapes[name]))
            layout.append((name, at, size, shapes[name]))
            at += size
        self.size = at
        base = np.zeros(at, np.int32)
        self.buffers = [base, base.copy(), base.copy()]
        self._views = [
            {name: buf[a : a + n].reshape(shape) for name, a, n, shape in layout}
            for buf in self.buffers
        ]
        v = self._views[0]
        v["rank"][0] = rank
        v["positions"][:] = -1
        v["engram_consts"][:] = engram_consts[rank]
        v["carry_index"][:] = -1
        for name, value in fields.host_values(v | sampling_values(spec, ())).items():
            v[name][:] = value
        self.turn = 1
        self.target = _LayerUnits(swa_geometry[: spec.layers], swa_groups)
        self.draft = _LayerUnits(draft_geometry, draft_groups)
        self.units_shape = (spec.layers, b, cols)
        self.draft_shape = (len(draft_geometry), b, cols)

    def __call__(
        self,
        requests: Sequence[RequestInput],
        source: Sequence[int],
        thresholds: np.ndarray,
        seed: tuple[int, int],
    ) -> np.ndarray:
        spec, g = self.spec, self.spec.group
        n = len(requests)
        if n > spec.requests:
            raise ValueError(f"{n} requests exceed the stack's {spec.requests}")
        out = self.buffers[self.turn]
        v = self._views[self.turn]
        self.turn = 3 - self.turn
        np.copyto(out, self.buffers[0])
        v["row_request"][n * g :] = max(n - 1, 0)
        v["live"][0] = n
        v["thresholds"][:] = thresholds
        v["seed"][:] = seed
        if not n:
            return out
        p = np.empty(n, np.int64)
        prior = np.zeros((n, HISTORY), np.int64)
        known = np.ones((n, HISTORY), bool)
        cols = spec.block_columns
        blocks = v["blocks"]
        pages = [v[k] for k in ("index_pages_r2", "index_pages_r1") if k in v]
        ring = v["ring_base"]
        carry_row = np.full(spec.requests, -1, np.int64)
        carry_row[:n] = source[:n]
        drafts_ok = np.zeros(spec.requests, np.int64)
        for b, request in enumerate(requests):
            if request.scheduled < 1 or request.computed + 1 != request.num_tokens:
                raise ValueError(
                    f"{request.req_id}: {request.scheduled} tokens at "
                    f"{request.computed} of {request.num_tokens}: not a verify of "
                    "its last token"
                )
            at = request.computed
            p[b] = at
            ids = request.token_ids
            v["ids"][b * g] = ids[at]
            for c in range(HISTORY):
                if at - 1 - c >= 0:
                    prior[b, c] = ids[at - 1 - c]
                else:
                    known[b, c] = False
            row = np.asarray(request.block_tables[self.record_group])[:cols]
            blocks[b * cols : b * cols + row.size] = row
            for table in pages:
                width = min(row.size, table.shape[1])
                table[b, :width] = row[:width]
            ring[b] = self.pool.ring_base(
                int(np.asarray(request.block_tables[self.ring_group])[0])
            )
            drafts_ok[b] = request.scheduled - 1
        steps = np.arange(g)
        v["positions"][: n * g] = (p[:, None] + steps).reshape(-1)
        v["lengths"][: n * g] = (p[:, None] + 1 + steps).reshape(-1)
        v["row_request"][: n * g] = np.repeat(np.arange(n), g)
        v["keep"][: n * g] = 1
        v["chunk_start"][:n] = p
        v["carry_index"][:] = self.fields.index(carry_row, drafts_ok)
        image = prior == self.sentinel
        mapped = np.where(
            image, engram.DEAD_ID, self.token_map[np.where(image, 0, prior)]
        )
        v["prior"][: HISTORY * n] = np.where(known, mapped, 2).reshape(-1)
        lo = p - self.block - (WINDOW - 1)
        hi = p + 2 * self.block + 1
        first = np.maximum(lo, 0) // SWA_PAGE
        last = np.maximum(hi, 0) // SWA_PAGE
        v["swa_first"][:n] = first
        _window_units(
            v["swa_pages"].reshape(self.units_shape), requests, first, last, self.target
        )
        _window_units(
            v["d_swa_pages"].reshape(self.draft_shape),
            requests,
            first,
            last,
            self.draft,
        )
        if spec.sampling:
            lanes = sampling_values(spec, requests)
            v["sample_mode"][:] = lanes["sample_mode"]
            for name, value in self.fields.host_values(v | lanes).items():
                v[name][:] = value
        return out


class _LayerUnits:
    """Layers' SWA page geometry for :func:`_window_units`: each layer's
    ``(stride, offset)`` and KV group."""

    def __init__(self, geometry: Sequence[tuple[int, int]], groups: Sequence[int]):
        layers = len(geometry)
        geo = np.asarray(geometry, np.int64).reshape(layers, 2)
        group_of = np.asarray(groups[:layers])
        self.group_ids = [int(g) for g in np.unique(group_of)]
        self.group_of_layer = np.searchsorted(self.group_ids, group_of)
        self.stride, self.offset = geo[:, :1], geo[:, 1:]


def _window_units(units, requests, first, last, layers: _LayerUnits) -> None:
    """Fill ``units`` ``[layers, requests, columns]`` (zeros past the live
    columns) with every layer's page units of request ``b``'s window pages
    ``first[b] .. last[b]`` (at most ``columns``): one slice of each KV
    group's row per request, as ``decoder.swa_window_units`` gathers them
    (past a row's end: the batch's rows zero-padded, the last column)."""
    columns = units.shape[2]
    for b, request in enumerate(requests):
        lo = int(first[b])
        count = min(columns, int(last[b]) - lo + 1)
        picked = []
        for group in layers.group_ids:
            row = np.asarray(request.block_tables[group])
            if lo + count <= row.shape[0]:
                picked.append(row[lo : lo + count])
            else:
                wide = max(np.asarray(r.block_tables[group]).shape[0] for r in requests)
                padded = np.zeros(wide, np.int64)
                padded[: row.shape[0]] = row
                picked.append(padded[np.minimum(np.arange(lo, lo + count), wide - 1)])
        pages = np.stack(picked).astype(np.int64)[layers.group_of_layer]
        units[:, b, :count] = pages * layers.stride + layers.offset
