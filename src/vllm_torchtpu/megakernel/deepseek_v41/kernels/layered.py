# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Arrays read in place from several HBM refs: weight families held as one
array per layer, and pools split in banks.

The serving model keeps a weight family as one array per decoder layer, while
the phases index a family stacked on a leading layer axis
(``w.at[layer, ...]``); and vLLM splits a KV pool above SparseCore's
single-tensor limit into two banks. :class:`PerLayer` and :class:`Banked` hold
the refs, and :func:`copy` is the DMA every kind takes: it starts the copy from
the selected ref (a ``lax.switch`` when the selection is traced) and waits on
the first ref's descriptor, which has the same shape and semaphore.
:func:`rows` copies a window of rows of a pool held as ``[rows, ...]`` banks
(vLLM's own 512-byte-row pools, read and written in place).
"""

from __future__ import annotations

import dataclasses
from typing import Any, cast

import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


@dataclasses.dataclass(frozen=True)
class PerLayer:
    """One HBM ref per layer of a weight family, all of the same shape.
    ``layers``: the layers a code instance can select (None: any); a traced
    select then switches over only their refs (fewer branches at every DMA
    site: instruction memory)."""

    refs: tuple[Any, ...]
    layers: tuple[int, ...] | None = None

    def only(self, layers) -> PerLayer:
        return PerLayer(self.refs, tuple(int(x) for x in layers))


@dataclasses.dataclass(frozen=True)
class Banked:
    """A pool split along its leading axis in banks (low first), ``units[k]``
    entries in bank ``k``: entry ``u`` is in the first bank that holds it.
    With ``unit_rows`` the banks are ``[rows, ...]`` refs and entry ``u`` is
    rows ``u * unit_rows ..`` of its bank (``units`` still counts entries)."""

    refs: tuple[Any, ...]
    units: tuple[int, ...]
    unit_rows: int = 0


def copy(source, select, index: tuple, local, sem, *, into: bool = False):
    """The async copy between ``source[select][index]`` and the local buffer
    ``local`` (into ``source`` with ``into``): ``source`` a plain ref indexed
    ``source.at[select, *index]``, a :class:`PerLayer` family (``select`` the
    layer) or a :class:`Banked` pool (``select`` the leading entry)."""
    if isinstance(source, PerLayer):
        if source.layers is None or isinstance(select, int):
            return _Selected(source.refs, select, (), index, local, sem, into)
        refs = tuple(source.refs[layer] for layer in source.layers)
        if len(refs) == 1:
            return _Selected(refs, 0, (), index, local, sem, into)
        branch = jnp.int32(0)
        for i, layer in enumerate(source.layers[1:], start=1):
            branch = jnp.where(select == layer, jnp.int32(i), branch)
        return _Selected(refs, branch, (), index, local, sem, into)
    if isinstance(source, Banked) and source.unit_rows:
        first, *rest = index or (pl.ds(0, source.unit_rows),)
        start = select * source.unit_rows + first.start
        rows_source = Banked(
            source.refs, tuple(n * source.unit_rows for n in source.units)
        )
        return rows(
            rows_source,
            start,
            cast(int, first.size),
            local,
            sem,
            into=into,
            rest=tuple(rest),
        )
    if isinstance(source, Banked):
        branch, start = 0, 0
        for bound in _bounds(source.units):
            past = select >= bound
            branch = branch + (
                int(past) if isinstance(past, bool) else past.astype(jnp.int32)
            )
            start = _where(past, bound, start)
        return _Selected(
            source.refs, branch, (select - start,), index, local, sem, into
        )
    return _descriptor(source.at[(select, *index)], local, sem, into)


def rows(source, start, size: int, local, sem, *, into: bool = False, rest=()):
    """The async copy between rows ``start .. start + size - 1`` of ``source``
    (a ``[rows, ...]`` ref, or a :class:`Banked` pool whose ``units`` count
    rows; the window must not cross a bank boundary) and ``local``."""
    if not isinstance(source, Banked):
        return _descriptor(source.at[(pl.ds(start, size), *rest)], local, sem, into)
    if len(source.refs) == 1:
        ref = source.refs[0]
        return _descriptor(ref.at[(pl.ds(start, size), *rest)], local, sem, into)
    branch, base = 0, 0
    for bound in _bounds(source.units):
        past = start >= bound
        branch = branch + (
            int(past) if isinstance(past, bool) else past.astype(jnp.int32)
        )
        base = _where(past, bound, base)
    return _Rows(source.refs, branch, start - base, size, rest, local, sem, into)


def by_bank(sources, starts, issue, mixed) -> None:
    """Copies of the row windows at ``starts`` of ``sources`` (pools banked
    alike; no window crosses a bank boundary): ``issue(refs, starts)`` with
    each pool's ref and the starts within it when one bank holds every
    window (one branch for the group: a branch costs more than a DMA's
    issue), else ``mixed()``, which selects the bank per copy (:func:`rows`)."""
    pool = sources[0]
    if not isinstance(pool, Banked):
        issue(sources, starts)
        return
    bounds = _bounds(pool.units)
    if not bounds:
        issue([source.refs[0] for source in sources], starts)
        return
    low, high = starts[0], starts[0]
    for start in starts[1:]:
        low, high = jnp.minimum(low, start), jnp.maximum(high, start)
    first = last = jnp.int32(0)
    for bound in bounds:
        first = first + (low >= bound).astype(jnp.int32)
        last = last + (high >= bound).astype(jnp.int32)

    def bank(k):
        base = sum(pool.units[:k])
        refs = [source.refs[k] for source in sources]
        return lambda: issue(refs, [start - base for start in starts])

    branches = [bank(k) for k in range(len(pool.refs))] + [mixed]
    lax.switch(jnp.where(first == last, first, len(pool.refs)), branches)


@dataclasses.dataclass(frozen=True)
class _Rows:
    refs: tuple[Any, ...]
    branch: Any
    row: Any
    size: int
    rest: tuple
    local: Any
    sem: Any
    into: bool

    def _copy(self, ref, start):
        window = ref.at[(pl.ds(start, self.size), *self.rest)]
        return _descriptor(window, self.local, self.sem, self.into)

    def start(self, priority: int = 0) -> None:
        if isinstance(self.branch, int):
            self._copy(self.refs[self.branch], self.row).start(priority=priority)
            return

        def branch(ref):
            return lambda: self._copy(ref, self.row).start(priority=priority)

        lax.switch(self.branch, [branch(ref) for ref in self.refs])

    def wait(self) -> None:
        self._copy(self.refs[0], 0).wait()


def _bounds(units: tuple[int, ...]) -> tuple[int, ...]:
    out, total = [], 0
    for n in units[:-1]:
        total += n
        out.append(total)
    return tuple(out)


def _where(flag, a, b):
    if isinstance(flag, bool):
        return a if flag else b
    return lax.select(flag, a, b)


def _descriptor(window, local, sem, into: bool):
    if into:
        return pltpu.make_async_copy(local, window, sem)
    return pltpu.make_async_copy(window, local, sem)


@dataclasses.dataclass(frozen=True)
class _Selected:
    refs: tuple[Any, ...]
    branch: Any
    lead: tuple
    index: tuple
    local: Any
    sem: Any
    into: bool

    def _copy(self, ref):
        return _descriptor(
            ref.at[(*self.lead, *self.index)], self.local, self.sem, self.into
        )

    def start(self, priority: int = 0) -> None:
        if isinstance(self.branch, int):
            self._copy(self.refs[self.branch]).start(priority=priority)
            return

        def branch(ref):
            return lambda: self._copy(ref).start(priority=priority)

        lax.switch(self.branch, [branch(ref) for ref in self.refs])

    def wait(self) -> None:
        zero = (0,) * len(self.lead)
        window = self.refs[0].at[(*zero, *self.index)]
        _descriptor(window, self.local, self.sem, self.into).wait()
