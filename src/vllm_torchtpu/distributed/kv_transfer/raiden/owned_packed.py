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
"""Packed request-owned target transfer (default off).

A request-owned Stage-3 chunk of a MiniMax M3 pipeline producer moves its
target KV (kv / idx / scale of every layer) under one tag per layer array:
the controller plans one schedule entry per (tag, destination page), 180 x
128 per 16k chunk. With ``kv_connector_extra_config["stage3_target_packed"]``
(both peers; needs ``owned_shadow_slots`` with ``owned_shadow_flat`` on the
producer) the target moves as one byte row per page instead:

* producer: each stage's shadow copy-out writes its target pages into one
  bytes row per page (`raiden_staging.StagingBuffer`, a bitcast byte
  container: every page's raw bytes, no conversion) and registers the rows
  under one tag, `TAG_MM3_OWN_PACKED`. The row of a stage is its part of
  the full-model target row (`target_row_entries`), shipped as a few
  contiguous segments per page to the request owner (unit 0);
* decode: every rank registers a landing bytes buffer under the same tag
  (``stage3_target_packed_rows`` rows of the full target row). A chunk's
  target part lands in landing rows (`TargetLanding`); when it completes,
  the owner unpacks the rows into its per-layer KV pages (the same bitcast
  in reverse) and the rows are freed once every rank retired them.

The DSpark draft part is unchanged. Bytes are copied, never converted, so
the round trip is bit-exact.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from vllm_torchtpu.distributed.kv_transfer.raiden.byte_spans import (
    PackedRowSegment,
    PoolSpanRegistration,
    lower_packed_pipeline_spans,
)
from vllm_torchtpu.distributed.kv_transfer.raiden.pool_manifest import (
    ManifestError,
    PoolManifest,
    _nbytes,
    build_packed_pool_manifest,
    minimax_m3_packed_row,
)
from vllm_torchtpu.distributed.kv_transfer.raiden.tags import class_tag, is_draft_tag

STAGE3_TARGET_PACKED_KEY = "stage3_target_packed"
STAGE3_TARGET_PACKED_ROWS_KEY = "stage3_target_packed_rows"
# The packed target pool tag (one pool per side).
TAG_MM3_OWN_PACKED = "mm3.own.packed"
_LAYER_NAME = "minimax_m3.own_packed_target"
# Landing HBM by default: this many whole pull chunks of rows (the
# decode's default owned chunk window per source controller, 2, paced by
# the landing budget, plus unchunked loads within one chunk, submitted
# unpaced, plus the slack `landing_split` loses to a divisor of the row).
DEFAULT_LANDING_CHUNKS = 5


def parse_stage3_target_packed(extra_config: Mapping[str, Any] | None) -> bool:
    """``stage3_target_packed`` (both peers; False when absent)."""
    if not extra_config:
        return False
    value = extra_config.get(STAGE3_TARGET_PACKED_KEY)
    if value is None or value == "":
        return False
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in ("1", "true", "yes", "on"):
        return True
    if text in ("0", "false", "no", "off"):
        return False
    raise ValueError(f"{STAGE3_TARGET_PACKED_KEY} must be a boolean, got {value!r}")


def parse_stage3_target_packed_rows(extra_config: Mapping[str, Any] | None) -> int:
    """``stage3_target_packed_rows`` (decode; 0 when absent: the default of
    `DEFAULT_LANDING_CHUNKS` pull chunks)."""
    if not extra_config:
        return 0
    value = extra_config.get(STAGE3_TARGET_PACKED_ROWS_KEY)
    if value is None or value == "":
        return 0
    if isinstance(value, bool):
        raise ValueError(f"{STAGE3_TARGET_PACKED_ROWS_KEY} must be an integer")
    try:
        rows = int(value)
    except (TypeError, ValueError):
        raise ValueError(
            f"{STAGE3_TARGET_PACKED_ROWS_KEY} must be an integer, got {value!r}"
        ) from None
    if rows < 0 or str(rows) != str(value).strip():
        raise ValueError(
            f"{STAGE3_TARGET_PACKED_ROWS_KEY} must be a non-negative integer, "
            f"got {value!r}"
        )
    return rows


# -- manifests -----------------------------------------------------------------


def target_pool_indices(manifest: PoolManifest) -> list[int]:
    """Indices of the target (non-draft) pools, in manifest order. Each must
    be the only pool of its storage and page it whole by major row, so a
    page is ``nbytes // num_blocks`` contiguous bytes of the storage."""
    users: dict[int, int] = {}
    for pool in manifest.pools:
        users[pool.storage_index] = users.get(pool.storage_index, 0) + 1
    out = []
    for i, pool in enumerate(manifest.pools):
        if is_draft_tag(pool.tag):
            continue
        storage = manifest.storages[pool.storage_index]
        nbytes = _nbytes(storage)
        if (
            users[pool.storage_index] != 1
            or int(pool.base_offset_bytes) != 0
            or int(pool.num_blocks) <= 0
            or int(storage.shape[0]) % int(pool.num_blocks)
            or int(pool.block_stride_bytes) * int(pool.num_blocks) != nbytes
        ):
            raise ManifestError(
                f"{STAGE3_TARGET_PACKED_KEY} needs target pool {pool.tag} to own "
                f"its storage and page it whole: {pool.num_blocks} blocks of "
                f"{pool.block_stride_bytes} B at {pool.base_offset_bytes} over "
                f"{tuple(storage.shape)} ({nbytes} B)"
            )
        out.append(i)
    if not out:
        raise ManifestError(f"{STAGE3_TARGET_PACKED_KEY}: no target pools")
    return out


def pool_row_keys(
    manifest: PoolManifest, indices: Sequence[int]
) -> list[tuple[str, str, int]]:
    """``(class tag, layer name, page bytes)`` of pools ``indices``."""
    return [
        (
            class_tag(manifest.pools[i].tag),
            str(manifest.pools[i].layer_name),
            int(manifest.pools[i].block_stride_bytes),
        )
        for i in indices
    ]


def target_row_entries(
    pools: Sequence[tuple[str, str, int]],
) -> tuple[tuple[Any, ...], int, int]:
    """The full-model target row over ``pools`` (every stage's target pools):
    `rpm.minimax_m3_packed_row`, class-major. Returns ``(entries,
    payload_bytes, row_bytes)``."""
    if any(tag not in _TARGET_CLASS_TAGS for tag, _, _ in pools):
        raise ManifestError(f"non-target pool in the packed target row: {pools}")
    return minimax_m3_packed_row(pools)


def _target_class_tags() -> frozenset[str]:
    from vllm_torchtpu.distributed.kv_transfer.raiden.tags import (
        TAG_MM3_IDX,
        TAG_MM3_KV,
        TAG_MM3_SCALE,
    )

    return frozenset((TAG_MM3_KV, TAG_MM3_IDX, TAG_MM3_SCALE))


_TARGET_CLASS_TAGS = _target_class_tags()


def ordered_target_pools(manifest: PoolManifest, indices: Sequence[int]) -> list[int]:
    """Pools ``indices`` in row order (`target_row_entries` of their own
    keys): the order their pages sit in this engine's bytes row."""
    keys = pool_row_keys(manifest, indices)
    entries, _, _ = target_row_entries(keys)
    by_name = {key[1]: i for key, i in zip(keys, indices, strict=True)}
    return [by_name[entry.layer_name] for entry in entries]


def stage_segments(
    *,
    local: Sequence[tuple[str, str, int]],
    local_offsets: Sequence[int],
    entries: Sequence[Any],
    payload_bytes: int,
    row_bytes: int,
) -> tuple[PackedRowSegment, ...]:
    """This engine's pages (``local`` at ``local_offsets`` of its row) as
    contiguous runs of the full row ``entries``, plus the row's tile padding
    from the engine holding the row's last page, so the destination row is
    written whole."""
    if len(local) != len(local_offsets):
        raise ValueError("local pools and offsets disagree in length")
    where = {entry.layer_name: entry for entry in entries}
    pairs = []
    for (tag, name, page), src in zip(local, local_offsets, strict=True):
        entry = where.get(name)
        if entry is None or entry.tag != tag or int(entry.page_bytes) != int(page):
            raise ManifestError(
                f"pool {name!r} ({tag}, {page} B) is not in the full target row"
            )
        pairs.append((int(entry.offset_bytes), int(src), int(page)))
    segments: list[PackedRowSegment] = []
    for dst, src, size in sorted(pairs):
        last = segments[-1] if segments else None
        if (
            last is not None
            and last.src_offset_bytes + last.size_bytes == src
            and last.dst_offset_bytes + last.size_bytes == dst
        ):
            segments[-1] = PackedRowSegment(
                last.src_offset_bytes, last.dst_offset_bytes, last.size_bytes + size
            )
        else:
            segments.append(PackedRowSegment(src, dst, size))
    if entries and entries[-1].layer_name in {name for _, name, _ in local}:
        pad = int(row_bytes) - int(payload_bytes)
        if pad > 0:
            segments.append(PackedRowSegment(0, int(payload_bytes), pad))
    return tuple(segments)


def drop_pools(
    manifest: PoolManifest, indices: Sequence[int]
) -> tuple[PoolManifest, list[int]]:
    """The manifest without pools ``indices`` and their storages (each the
    pool's own, `target_pool_indices`), and the kept storages' old indices."""
    drop = set(int(i) for i in indices)
    dropped_storages = {manifest.pools[i].storage_index for i in drop}
    kept = [s for s in range(len(manifest.storages)) if s not in dropped_storages]
    remap = {old: new for new, old in enumerate(kept)}
    pools = [
        dataclasses.replace(pool, storage_index=remap[pool.storage_index])
        for i, pool in enumerate(manifest.pools)
        if i not in drop
    ]
    return (
        PoolManifest(
            binding=manifest.binding,
            storages=[manifest.storages[s] for s in kept],
            pools=pools,
        ),
        kept,
    )


def append_bytes_pool(
    manifest: PoolManifest,
    *,
    tensor: Any,
    rows: int,
    row_bytes: int,
) -> PoolManifest:
    """``manifest`` plus the packed target pool: ``rows`` bytes rows of
    ``row_bytes`` in ``tensor`` (int8 ``(rows, row_bytes // 128, 128)``),
    live over the whole row, tagged `TAG_MM3_OWN_PACKED`."""
    packed = build_packed_pool_manifest(
        tag=TAG_MM3_OWN_PACKED,
        layer_name=_LAYER_NAME,
        staging_tensor=tensor,
        staging_rows=int(rows),
        row_bytes=int(row_bytes),
    )
    base = len(manifest.storages)
    pools = list(manifest.pools) + [
        dataclasses.replace(pool, storage_index=base + pool.storage_index)
        for pool in packed.pools
    ]
    return PoolManifest(
        binding=manifest.binding,
        storages=list(manifest.storages) + list(packed.storages),
        pools=pools,
    )


def prepend_bytes_pool(
    manifest: PoolManifest,
    *,
    tensor: Any,
    rows: int,
    row_bytes: int,
) -> PoolManifest:
    """`append_bytes_pool` with the packed target pool as storage 0.

    A producer's pipeline stages all register `TAG_MM3_OWN_PACKED`, and the
    native controller requires one source geometry for a tag across ranks;
    only the last stage also holds draft storages, so the packed pool takes
    the same (first) storage position on every stage."""
    packed = build_packed_pool_manifest(
        tag=TAG_MM3_OWN_PACKED,
        layer_name=_LAYER_NAME,
        staging_tensor=tensor,
        staging_rows=int(rows),
        row_bytes=int(row_bytes),
    )
    shift = len(packed.storages)
    pools = list(packed.pools) + [
        dataclasses.replace(pool, storage_index=shift + pool.storage_index)
        for pool in manifest.pools
    ]
    return PoolManifest(
        binding=manifest.binding,
        storages=list(packed.storages) + list(manifest.storages),
        pools=pools,
    )


def landing_split(row_bytes: int, num_blocks: int, budget_rows: int) -> int:
    """Blocks per landing page: the native engine holds one block-id space,
    so the landing storage has the KV's ``num_blocks`` blocks of
    ``row_bytes // k`` bytes and a page takes ``k`` consecutive blocks.
    The smallest ``k`` dividing the row into whole staging tiles whose
    landing (``num_blocks * row_bytes // k``) fits ``budget_rows`` rows.
    """
    from vllm_torchtpu.offload.raiden_staging import STAGING_ROW_ALIGN_BYTES

    row_bytes, num_blocks = int(row_bytes), int(num_blocks)
    budget_rows = int(budget_rows)
    if row_bytes <= 0 or row_bytes % STAGING_ROW_ALIGN_BYTES:
        raise ValueError(f"target row of {row_bytes} B is not whole staging tiles")
    if num_blocks <= 0 or budget_rows <= 0:
        raise ValueError(
            f"target landing needs blocks and rows: {num_blocks}, {budget_rows}"
        )
    tiles = row_bytes // STAGING_ROW_ALIGN_BYTES
    least = -(-num_blocks // budget_rows)
    for k in range(max(1, least), min(tiles, num_blocks) + 1):
        if tiles % k == 0:
            return k
    raise ValueError(
        f"no split of a {row_bytes} B target row over {num_blocks} landing "
        f"blocks fits {budget_rows} rows"
    )


def landing_blocks(rows: Sequence[int], split: int) -> list[int]:
    """The landing blocks of landing pages ``rows`` (``split`` blocks per
    page, consecutive): the decode's destination blocks of a target part."""
    k = int(split)
    return [int(r) * k + i for r in rows for i in range(k)]


# -- lowering ------------------------------------------------------------------


def lower_owned_packed_target_spans(
    *,
    num_tokens: int,
    page_tokens: int,
    block_ids: Sequence[int],
    segments: Sequence[PackedRowSegment],
    dst_row_bytes: int,
    owner_unit: int = 0,
) -> PoolSpanRegistration:
    """A stage's bytes rows (one per page) into the owner's landing rows:
    page ``j`` at request-global offset ``j * dst_row_bytes`` of the owner
    (``dst_space_version=1``), one span per segment."""
    reg = lower_packed_pipeline_spans(
        tag=TAG_MM3_OWN_PACKED,
        num_tokens=num_tokens,
        page_tokens=page_tokens,
        block_ids=block_ids,
        dst_dcp_size=1,
        dst_row_bytes=dst_row_bytes,
        segments=segments,
    )
    return dataclasses.replace(
        reg,
        spans=tuple(
            dataclasses.replace(span, dst_unit_ordinal=int(owner_unit))
            for span in reg.spans
        ),
    )


def target_packed_fingerprint(
    base_payload: Mapping[str, Any] | str,
    *,
    entries: Sequence[Any],
    row_bytes: int,
) -> tuple[str, dict[str, Any]]:
    """The layout fingerprint with the full target row folded in (both peers
    compute the same row)."""
    from vllm_torchtpu.distributed.kv_transfer.raiden.layout_fingerprint import (
        canonical_layout_fingerprint,
    )

    payload = {
        "base": base_payload,
        STAGE3_TARGET_PACKED_KEY: {
            "row_bytes": int(row_bytes),
            "row": [
                [e.tag, e.layer_name, int(e.page_bytes), int(e.offset_bytes)]
                for e in entries
            ],
        },
    }
    return canonical_layout_fingerprint(payload), payload


# -- decode landing ------------------------------------------------------------


@dataclasses.dataclass
class _Landing:
    rows: list[int]
    pages: list[int]
    draft_part: str
    owner: bool
    # Request pages before ``pages[0]`` (a decode-local prefix): the
    # scheduler/chunk planner already sliced ``pages`` to suffix-only, and
    # the transfer clips the prefix at the source via dst_skip_bytes, so
    # every landing row holds a suffix page and MUST be unpacked.
    prefix_pages: int = 0


class TargetLanding:
    """Landing rows of the decode's packed target parts (one per rank, every
    rank allocating alike: rank 0 alone submits a load with its rows).

    `take` gives a target part its rows; the part's native terminal reaches
    the owner only, which unpacks (`finish` with ``copy``); every other rank
    retires the rows at the sibling draft part's terminal
    (`retire_for_draft`). Rows return to the free list only when every rank
    retired them (`free_common`), so the free lists stay identical."""

    def __init__(self, rows: int) -> None:
        if rows <= 0:
            raise ValueError(f"target landing rows must be positive, got {rows}")
        self.num_rows = int(rows)
        self.free: list[int] = list(range(self.num_rows))
        self.held: dict[str, _Landing] = {}
        self.retired: dict[str, list[int]] = {}
        # The unpack's device fence per retired part: the native receiver
        # writes the rows outside the device stream, so a row is free only
        # once the unpack that reads it has run.
        self.fences: dict[str, Any] = {}
        self._by_draft: dict[str, str] = {}

    def num_free(self) -> int:
        return len(self.free)

    def take(
        self,
        part_id: str,
        pages: Sequence[int],
        *,
        draft_part: str,
        owner: bool,
        prefix_pages: int = 0,
    ) -> list[int]:
        """Rows for ``pages`` (the destination pages the transfer writes:
        the request's pages after a ``prefix_pages`` decode-local prefix),
        every one unpacked at the part's terminal."""
        pages = [int(p) for p in pages]
        prefix_pages = max(0, int(prefix_pages))
        if len(set(pages)) != len(pages):
            raise ValueError(f"target part {part_id} repeats a destination page")
        entry = self.held.get(part_id)
        if (
            entry is not None
            and entry.pages == pages
            and entry.prefix_pages == prefix_pages
        ):
            return list(entry.rows)  # a restage keeps its rows
        self.finish(part_id, None)  # a resubmit
        if len(pages) > len(self.free):
            raise RuntimeError(
                f"target landing: {len(self.free)} rows free, part {part_id} "
                f"needs {len(pages)}"
            )
        rows = self.free[len(self.free) - len(pages) :] if pages else []
        del self.free[len(self.free) - len(pages) :]
        self.held[part_id] = _Landing(
            list(rows), pages, draft_part, bool(owner), prefix_pages
        )
        self._by_draft[draft_part] = part_id
        return list(rows)

    def finish(
        self,
        part_id: str,
        unpack: Callable[[Sequence[int], Sequence[int]], None] | None,
        fence: Callable[[], Any] | None = None,
    ) -> bool:
        """A target part's terminal: ``unpack(rows, pages)`` (a completed
        part; None: failed) and retire its rows, fenced by ``fence()``
        after the unpack. Returns whether it held rows."""
        entry = self.held.pop(part_id, None)
        if entry is None:
            return False
        self._by_draft.pop(entry.draft_part, None)
        try:
            if unpack is not None and entry.rows:
                unpack(entry.rows, entry.pages)
                if fence is not None:
                    self.fences[part_id] = fence()
        finally:
            self.retired.setdefault(part_id, []).extend(entry.rows)
        return True

    def finish_batch(
        self,
        part_ids: Sequence[str],
        unpack: Callable[[Sequence[int], Sequence[int]], None] | None,
        fence: Callable[[], Any] | None = None,
    ) -> int:
        """Coalesces multiple completed target parts into minimal
        disjoint-page ``unpack(rows, pages)`` calls and shared ``fence()``
        events, retiring every popped part's rows."""
        entries: list[tuple[str, _Landing]] = []
        for pid in part_ids:
            entry = self.held.pop(pid, None)
            if entry is None:
                continue
            self._by_draft.pop(entry.draft_part, None)
            entries.append((pid, entry))
        if not entries:
            return 0
        try:
            if unpack is not None:
                # StagingBuffer.unpack requires unique destination pages per
                # call; group parts greedily into disjoint-page waves (almost
                # always a single wave).
                waves: list[tuple[list[str], list[int], list[int], set[int]]] = []
                for pid, entry in entries:
                    if not entry.rows:
                        continue
                    page_set = set(entry.pages)
                    placed = False
                    for w_pids, w_rows, w_pages, w_seen in waves:
                        if w_seen.isdisjoint(page_set):
                            w_pids.append(pid)
                            w_rows.extend(entry.rows)
                            w_pages.extend(entry.pages)
                            w_seen.update(page_set)
                            placed = True
                            break
                    if not placed:
                        waves.append(
                            ([pid], list(entry.rows), list(entry.pages), page_set)
                        )
                for w_pids, w_rows, w_pages, _ in waves:
                    unpack(w_rows, w_pages)
                    if fence is not None:
                        ev = fence()
                        for pid in w_pids:
                            self.fences[pid] = ev
        finally:
            for pid, entry in entries:
                self.retired.setdefault(pid, []).extend(entry.rows)
        return len(entries)

    def retire_for_draft(self, draft_part: str) -> bool:
        """The draft part's terminal on a rank that does not own the request:
        retire its sibling target part's rows (nothing lands here)."""
        part_id = self._by_draft.get(draft_part)
        if part_id is None:
            return False
        entry = self.held.get(part_id)
        if entry is None or entry.owner:
            return False
        return self.finish(part_id, None)

    def ready(self, is_retired: Callable[[Any], bool]) -> set[str]:
        """Retired parts whose unpack fence (if any) has retired."""
        out = set()
        for part in self.retired:
            fence = self.fences.get(part)
            if fence is None or is_retired(fence):
                self.fences.pop(part, None)
                out.add(part)
        return out

    def free_common(self, common: set[str]) -> int:
        """Frees the rows of parts every rank retired (``common``), in part
        ID order; returns the rows freed. Prepends freed rows so `take` (which
        pops from the tail) rotates through the landing buffer in FIFO order
        instead of immediately reusing just-unpacked rows."""
        freed = 0
        for part in sorted(common):
            rows = self.retired.pop(part, None)
            if rows:
                self.free[:0] = rows
                freed += len(rows)
        return freed
