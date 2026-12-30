"""Device-resident staged block tables with delta uploads.

`stage_block_table_uploads` packs every KV cache group's block-table rows into
one flat int32 buffer and uploads it on each metadata walk. At long context
that buffer is large (DeepSeek-V4.1 at 100k context, 51 groups, 16 requests:
`s32[2166208]`, 8.67 MB per rank per step). Pin memory is unsupported on TPU,
so the copy is synchronous on the host and it sits on the decode critical
path. Yet between two decode steps only a handful of entries change: one new
block id each time a request crosses a block boundary in some group.

`BlockTableDeltaStager` keeps the last uploaded packed buffer on device, plus a
host mirror of its contents, for each staging layout. On the next walk with the
same layout it diffs only the rows that may have changed against the mirror.
It uploads the changed `(index, value)` pairs as one fixed-size
`int32[tables, 2, DELTA_CAPACITY]` tensor and scatters them into the device
copy. A walk with no changes uploads nothing. A walk with more changes than
`DELTA_CAPACITY`, or with a new layout, falls back to the full upload.

Rows that may have changed are found through per-row version counters. They
are installed on each upstream `BlockTable` by swapping its class for a
subclass whose row mutators (`append_row` / `add_row` / `clear_row` /
`move_row` / `swap_row` / `clear`) bump the counters. Those methods are the
only writers of the host table: no `vllm_torchtpu` code writes it directly.
`TPU_VERIFY_INCREMENTAL_BLOCK_TABLE=1` rechecks the whole table every step.

The device tensor is only ever read by `_staged_walk_products_compiled`, whose
outputs are fresh buffers, so reusing it across steps is safe. Those outputs
are only read too, so the next walk hands them out again (`cached_products`),
and a delta goes into them rather than into the packed buffer they were split
from: every pass over these tables moves tens of MB (DeepSeek-V4.1 decode at
48 requests: 19.7 MB, 13-16 us), and scattering into the tables takes one
where a scatter into the buffer and a new split took three. The scatter
program is functional, so no table is written in place.
"""

from __future__ import annotations

import itertools
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from vllm_torchtpu import envs
from vllm_torchtpu.compilation.direct_call import DirectCompiled

# Changed entries one delta upload carries. Larger walks take the full path.
# 128 requests crossing a block boundary together in every one of 51 groups is
# 6528 entries.
DELTA_CAPACITY = 8192
# With TPU_BLOCK_TABLE_DELTA_BUCKETS, an upload is padded only to the first of
# these that holds it: a steady decode step changes tens of entries, admitting a
# long prompt more than 512, and the scatter's cost follows its padded length
# (v7x: 28 us at 512, 230 us at 8192).
DELTA_BUCKETS = (64, 512, 2048, 4096, DELTA_CAPACITY)


def _delta_capacity(count: int) -> int:
    if not envs.TPU_BLOCK_TABLE_DELTA_BUCKETS:
        return DELTA_CAPACITY
    return next(size for size in DELTA_BUCKETS if size >= count)


# Staging layouts kept on device (target walk, drafter walk, chunk offsets).
MAX_LAYOUTS = 4
# Appends a tracked table remembers (`_append_log`); a walk whose snapshot is
# older than the retained ones diffs its rows instead. A walk reads at most two
# entries per live request (`try_stage`), so this covers max_num_seqs up to 128.
APPEND_LOG_CAPACITY = 256

_token_counter = itertools.count(1)
_tracked_classes: dict[type, type] = {}


def _versioned_subclass(base: type) -> type:
    """A subclass of `base` whose row mutators record what they changed.

    `_row_version[row]` bumps on every mutation. `_row_rewrite[row]` is set to
    the new version by every mutation other than `append_row`, which only
    writes columns `[num_blocks_per_row[row], ...)`. So a row whose version
    moved past a snapshot but whose rewrite did not changed only in the
    columns between the snapshot's and the current `num_blocks_per_row`.

    Every append is also logged as `(row, first column, end column)` and every
    other mutation counted in `_bt_rewrites`, so a walk that saw only appends
    since its snapshot reads the new entries off the log instead of diffing.
    """
    cls = _tracked_classes.get(base)
    if cls is not None:
        return cls

    class _Versioned(base):  # type: ignore[valid-type, misc]
        def _rewrote(self, rows):
            self._bt_mutations += 1
            self._bt_rewrites += 1
            self._row_version[rows] += 1
            self._row_rewrite[rows] = self._row_version[rows]

        def append_row(self, block_ids, row_idx):
            first = int(self.num_blocks_per_row[row_idx])
            super().append_row(block_ids, row_idx)
            self._bt_mutations += 1
            self._row_version[row_idx] += 1
            log = self._append_log
            log.append((row_idx, first, int(self.num_blocks_per_row[row_idx])))
            if len(log) > 2 * APPEND_LOG_CAPACITY:
                del log[:APPEND_LOG_CAPACITY]
                self._append_base += APPEND_LOG_CAPACITY

        def add_row(self, block_ids, row_idx):
            # Upstream keeps the old row's tail here and in `move_row`; zero
            # it, so `try_stage` need not read past a row's block count.
            super().clear_row(row_idx)
            super().add_row(block_ids, row_idx)
            self._rewrote(row_idx)

        def clear_row(self, row_idx):
            super().clear_row(row_idx)
            self._rewrote(row_idx)

        def move_row(self, src, tgt):
            if src != tgt:
                super().clear_row(tgt)
            super().move_row(src, tgt)
            self._rewrote([src, tgt])

        def swap_row(self, src, tgt):
            super().swap_row(src, tgt)
            self._rewrote([src, tgt])

        def clear(self):
            super().clear()
            self._rewrote(slice(None))

    _Versioned.__name__ = f"Versioned{base.__name__}"
    _Versioned.__qualname__ = _Versioned.__name__
    _tracked_classes[base] = _Versioned
    return _Versioned


def _host_array(block_table: Any) -> np.ndarray:
    """The numpy view of `block_table`'s host tensor, made once per tensor."""
    cpu = block_table.get_cpu_tensor()
    cached = block_table.__dict__.get("_bt_host")
    if cached is None or cached[0] is not cpu:
        cached = block_table._bt_host = (cpu, cpu.numpy())
    return cached[1]


def ensure_tracked(block_table: Any) -> int:
    """Install row-version tracking on `block_table`; return its identity token.

    The token, not `id()`, keys staging layouts, so a re-created block table
    (KV cache re-initialization) can never alias a stale device copy.
    """
    token = getattr(block_table, "_bt_delta_token", None)
    if token is None:
        num_rows = block_table.get_cpu_tensor().shape[0]
        block_table._row_version = np.zeros(num_rows, dtype=np.int64)
        block_table._row_rewrite = np.zeros(num_rows, dtype=np.int64)
        block_table._bt_mutations = 0
        block_table._bt_rewrites = 0
        block_table._append_log = []
        block_table._append_base = 0
        block_table.__class__ = _versioned_subclass(type(block_table))
        token = next(_token_counter)
        block_table._bt_delta_token = token
    return token


def _apply_block_table_delta(
    update: torch.Tensor, *tables: torch.Tensor
) -> tuple[torch.Tensor, ...]:
    """Each table with `table[update[i, 0]] = update[i, 1]`, as new tensors.

    Padding slots rewrite the table's first entry with the value it holds
    after the update, so duplicate indices always carry identical values and
    the scatter result is order-independent.
    """
    return tuple(
        table.index_put((index.to(torch.int64),), value)
        for table, (index, value) in zip(
            tables, (pairs.unbind() for pairs in update.unbind()), strict=True
        )
    )


_apply_block_table_delta_compiled = DirectCompiled(
    _apply_block_table_delta, backend="tpu"
)


def apply_block_table_delta(
    update: torch.Tensor, *tables: torch.Tensor
) -> tuple[torch.Tensor, ...]:
    if tables[0].device.type == "tpu":
        return _apply_block_table_delta_compiled(update, *tables)
    return _apply_block_table_delta(update, *tables)


def _pack_update(
    index: np.ndarray, value: np.ndarray, starts: np.ndarray, mirror: np.ndarray
) -> np.ndarray:
    """`_apply_block_table_delta`'s `[tables, 2, capacity]` update for changed
    entries of the packed buffer, whose table i begins at `starts[i]`.
    `mirror` already holds the new values."""
    owner = np.searchsorted(starts, index, side="right") - 1
    order = np.argsort(owner, kind="stable")
    owner = owner[order]
    counts = np.bincount(owner, minlength=starts.size)
    slot = np.arange(owner.size) - (np.cumsum(counts) - counts)[owner]
    update = np.zeros(
        (starts.size, 2, _delta_capacity(int(counts.max()))), dtype=np.int32
    )
    update[:, 1] = mirror[starts][:, None]
    update[owner, 0, slot] = index[order] - starts[owner]
    update[owner, 1, slot] = value[order]
    return update


@dataclass
class _EntryState:
    """What the device copy holds for one group's region."""

    offset: int
    num_blocks: int  # row width (target_num_blocks)
    active_cols: int  # columns copied from the host table; zeros beyond
    num_reqs: int  # live rows; rows past this are zeros
    versions: np.ndarray  # source-row versions at upload, length num_reqs
    nblocks: np.ndarray  # source-row num_blocks_per_row at upload
    mutations: int  # source table's total mutation count at upload
    rewrites: int  # source table's non-append mutation count at upload
    log_end: int  # source table's append-log position at upload


@dataclass
class _Layout:
    # The packed buffer. Deltas stop updating it once `products` holds its
    # tables; from then on it only identifies them (`cached_products`).
    dev: torch.Tensor
    # int32, equal to the packed `products`, or without them to `dev`.
    mirror: np.ndarray
    entries: list[_EntryState]
    # (source buffer, split geometry, tables) of a table-only products program.
    products: tuple[torch.Tensor, tuple, tuple[torch.Tensor, ...]] | None = None


class BlockTableDeltaStager:
    """Per-runner cache of device-resident staged block tables."""

    def __init__(self) -> None:
        self._layouts: OrderedDict[tuple, _Layout] = OrderedDict()
        self._zero_update: dict[tuple[torch.device, int, int], torch.Tensor] = {}
        self.num_full = 0
        self.num_delta = 0
        self.num_reuse = 0
        # Group regions staged from the append log rather than a row diff.
        self.num_logged = 0

    @staticmethod
    def layout_key(
        entries: list[tuple[int, Any, int]], num_reqs_padded: int, start_index: int
    ) -> tuple:
        return (
            tuple((gid, ensure_tracked(bt), tnb) for gid, bt, tnb in entries),
            num_reqs_padded,
            start_index,
        )

    def try_stage(
        self,
        key: tuple,
        ctx: Any,
        entries: list[tuple[int, Any, int]],
        builders: list[Any],
        num_reqs_padded: int,
        upload: Callable[[torch.Tensor], torch.Tensor],
    ) -> torch.Tensor | None:
        """The up-to-date device copy for `key`, or None for a full upload.

        `upload` moves the host delta to the device without waiting for the
        copy (the walk's `stage_h2d_upload`): a blocking copy holds the step's
        host thread for the transfer's round trip on every walk that changes a
        block table.
        """
        layout = self._layouts.get(key)
        if layout is None:
            return None
        start, num_reqs = ctx.start_index, ctx.num_reqs
        end = start + num_reqs
        idx: list[int] = []
        vals: list[int] = []
        # Changed runs of a joining or leaving request, thousands of entries.
        runs: list[tuple[np.ndarray, np.ndarray]] = []
        count = 0
        for builder, (_, bt, tnb), st in zip(
            builders, entries, layout.entries, strict=True
        ):
            active_cols = builder._active_block_table_columns(ctx, tnb)
            mutations = bt._bt_mutations
            if (
                mutations == st.mutations
                and active_cols == st.active_cols
                and num_reqs == st.num_reqs
            ):
                continue
            log_end = bt._append_base + len(bt._append_log)
            if (
                bt._bt_rewrites == st.rewrites
                and st.log_end >= bt._append_base
                # A layout walked rarely (another padding or chunk) would scan
                # many entries per group; its row diff is cheaper.
                and log_end - st.log_end <= 2 * num_reqs
                and active_cols == st.active_cols
                and num_reqs == st.num_reqs
            ):
                # Only appends since the snapshot: stage the logged columns.
                source = None
                for row, first, last in bt._append_log[st.log_end - bt._append_base :]:
                    r = row - start
                    lo, hi = min(first, active_cols), min(last, active_cols)
                    if not 0 <= r < num_reqs or hi <= lo:
                        continue
                    if source is None:
                        source = _host_array(bt)
                    base = st.offset + r * tnb
                    if hi - lo == 1:  # one new block: skip the slice round trip
                        value = int(source[row, lo])
                        layout.mirror[base + lo] = value
                        idx.append(base + lo)
                        vals.append(value)
                    else:
                        new_row = source[row, lo:hi]
                        layout.mirror[base + lo : base + hi] = new_row
                        idx.extend(range(base + lo, base + hi))
                        vals.extend(new_row.tolist())
                    st.versions[r] = bt._row_version[row]
                    st.nblocks[r] = last
                st.mutations = mutations
                st.log_end = log_end
                self.num_logged += 1
                if len(idx) + count > DELTA_CAPACITY:
                    del self._layouts[key]
                    return None
                continue
            versions = bt._row_version[start:end]
            nblocks = bt.num_blocks_per_row[start:end]
            region = layout.mirror[st.offset : st.offset + num_reqs_padded * tnb]
            mirror = region.reshape(num_reqs_padded, tnb)
            source = bt.get_cpu_tensor().numpy()[start:end]
            span = max(num_reqs, st.num_reqs)
            common = min(num_reqs, st.num_reqs)
            stale = versions[:common] != st.versions[:common]
            rewritten = bt._row_rewrite[start : start + common] > st.versions[:common]
            full_rows = np.concatenate(
                [np.flatnonzero(rewritten), np.arange(common, span)]
            )
            if active_cols != st.active_cols:
                # The longest request crossed a power of two. Only rows holding
                # blocks past the narrower width differ there: comparing every
                # row took 11 ms at 557k context, with all EP ranks waiting.
                narrow = min(active_cols, st.active_cols)
                stale |= np.maximum(nblocks[:common], st.nblocks[:common]) > narrow
            app_rows = np.flatnonzero(stale & ~rewritten).tolist()
            width = max(active_cols, st.active_cols)
            for row in full_rows.tolist():
                # Rows rewritten in place, or entering / leaving the live range:
                # compare their whole active width against the mirror. Row by
                # row: numpy's nonzero takes 3 to 12 times as long in 2-D.
                expected = np.zeros(width, dtype=np.int32)
                if row < num_reqs:
                    expected[:active_cols] = source[row, :active_cols]
                cols = np.flatnonzero(expected != mirror[row, :width])
                new = expected[cols]
                mirror[row, cols] = new
                runs.append((st.offset + row * tnb + cols, new))
                count += new.size
            for row in app_rows:
                # Append-only since the snapshot: only the columns between what
                # the device copy holds and what it should hold changed.
                held = min(int(st.nblocks[row]), st.active_cols)
                want = min(int(nblocks[row]), active_cols)
                lo, hi = min(held, want), max(held, want)
                if hi == lo:
                    continue
                base = st.offset + row * tnb
                new_row = source[row, lo:hi] if want > held else np.zeros(hi - lo, int)
                mirror[row, lo:hi] = new_row
                runs.append((np.arange(base + lo, base + hi), new_row))
                count += hi - lo
            if len(idx) + count > DELTA_CAPACITY:
                # The mirror is partially updated; rebuild from scratch.
                del self._layouts[key]
                return None
            st.active_cols = active_cols
            st.num_reqs = num_reqs
            st.versions = versions.copy()
            st.nblocks = nblocks.copy()
            st.mutations = mutations
            st.rewrites = bt._bt_rewrites
            st.log_end = log_end
        self._layouts.move_to_end(key)
        runs.append((np.array(idx, dtype=np.int64), np.array(vals, dtype=np.int64)))
        count += len(idx)
        if count:
            index, value = (np.concatenate(side) for side in zip(*runs, strict=True))
            source, geom, tables = layout.products or (None, ((0,),), (layout.dev,))
            starts = np.array([start for start, *_ in geom], dtype=np.int64)
            update = _pack_update(index, value, starts, layout.mirror)
            tables = apply_block_table_delta(upload(torch.from_numpy(update)), *tables)
            if source is None:
                (layout.dev,) = tables
            else:
                layout.products = (source, geom, tables)
            self.num_delta += 1
        else:
            self.num_reuse += 1
        return layout.dev

    def record_full(
        self,
        key: tuple,
        ctx: Any,
        entries: list[tuple[int, Any, int]],
        builders: list[Any],
        num_reqs_padded: int,
        flat: torch.Tensor,
        staged_dev: torch.Tensor,
    ) -> None:
        """Remember a full upload so the next walk can send a delta."""
        start, num_reqs = ctx.start_index, ctx.num_reqs
        states: list[_EntryState] = []
        offset = 0
        for builder, (_, bt, tnb) in zip(builders, entries, strict=True):
            states.append(
                _EntryState(
                    offset,
                    tnb,
                    builder._active_block_table_columns(ctx, tnb),
                    num_reqs,
                    bt._row_version[start : start + num_reqs].copy(),
                    bt.num_blocks_per_row[start : start + num_reqs].copy(),
                    bt._bt_mutations,
                    bt._bt_rewrites,
                    bt._append_base + len(bt._append_log),
                )
            )
            offset += num_reqs_padded * tnb
        if staged_dev.device.type == "cpu":
            # `.to()` on a CPU device returns the shared host scratch itself,
            # which the next full upload overwrites.
            staged_dev = staged_dev.clone()
        self._layouts[key] = _Layout(staged_dev, flat.numpy().copy(), states)
        self._layouts.move_to_end(key)
        while len(self._layouts) > MAX_LAYOUTS:
            self._layouts.popitem(last=False)
        self.num_full += 1

    def cached_products(
        self, key: tuple, staged_dev: torch.Tensor, geom: tuple
    ) -> tuple[torch.Tensor, ...] | None:
        """The tables split from `staged_dev`, with every delta since, if the
        products program has run."""
        layout = self._layouts.get(key)
        if layout is None or layout.products is None:
            return None
        source, kept_geom, outputs = layout.products
        if source is not staged_dev or kept_geom != geom:
            return None
        return outputs

    def keep_products(
        self,
        key: tuple,
        staged_dev: torch.Tensor,
        geom: tuple,
        outputs: tuple[torch.Tensor, ...],
    ) -> None:
        """Remember the current device copy's tables; deltas now go to them."""
        layout = self._layouts.get(key)
        if layout is not None and layout.dev is staged_dev:
            layout.products = (staged_dev, geom, outputs)

    def warm(self, *tables: torch.Tensor) -> None:
        """Compile the scatter into these tables during dummy runs, whose
        tables are all zeros (no-op update)."""
        device = tables[0].device
        sizes = (
            DELTA_BUCKETS if envs.TPU_BLOCK_TABLE_DELTA_BUCKETS else (DELTA_CAPACITY,)
        )
        for size in sizes:
            key = (device, len(tables), size)
            zero = self._zero_update.get(key)
            if zero is None:
                zero = torch.zeros((len(tables), 2, size), dtype=torch.int32).to(device)
                self._zero_update[key] = zero
            apply_block_table_delta(zero, *tables)

    def verify(self, key: tuple, expected_flat: torch.Tensor) -> None:
        """Raise unless the mirror and the device copy equal `expected_flat`."""
        layout = self._layouts[key]
        expected = expected_flat.numpy()
        if not np.array_equal(layout.mirror, expected):
            bad = np.flatnonzero(layout.mirror != expected)
            raise RuntimeError(
                f"incremental block table mirror diverged at {bad.size} entries "
                f"(first {bad[:8].tolist()})"
            )
        tables = (layout.dev,) if layout.products is None else layout.products[2]
        device_copy = np.concatenate([t.cpu().numpy().reshape(-1) for t in tables])
        if not np.array_equal(device_copy, expected):
            bad = np.flatnonzero(device_copy != expected)
            raise RuntimeError(
                f"incremental block table device copy diverged at {bad.size} "
                f"entries (first {bad[:8].tolist()})"
            )


def get_stager(runner: Any) -> BlockTableDeltaStager:
    stager = getattr(runner, "_block_table_delta_stager", None)
    if not isinstance(stager, BlockTableDeltaStager):
        stager = BlockTableDeltaStager()
        runner._block_table_delta_stager = stager
    return stager
