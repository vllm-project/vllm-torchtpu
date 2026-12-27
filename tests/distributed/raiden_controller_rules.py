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
"""CPU model of the Raiden pool-reshard controller's preconditions.

The tpu_sync controller (``pool_reshard_planner.cc``,
``request_block_registry.cc``) refuses a transfer on the TPU only. This
module re-states its checks over plain data so a contract test can show a
producer registration set and the decode's transfers pass them before a
TPU run. Each check names its message in the native library.

Registration: ``{"req_id", "uuid", "unit", "block_ids", "pool_spans": [{"tag",
"declared_bytes", "dst_space_version", "spans": [[dst_unit_ordinal,
dst_offset, size, src_ordinal, src_offset, count, src_stride, dst_stride]]}]}``
(the dump format of ``pp8_contract_dump._registrations``; for
``dst_space_version`` 0 the span list carries ``dst_block_index`` as an
extra ninth field).

Transfer: ``{"req_id", "uuid", "src_units", "dst_units", "tags",
"dst_blocks", "dst_counts"}``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any


class ControllerRuleError(AssertionError):
    pass


def _fail(rule: str, msg: str) -> None:
    raise ControllerRuleError(f"[{rule}] {msg}")


def check_registration(reg: Mapping[str, Any]) -> None:
    """request_block_registry.cc checks of one producer registration."""
    if not reg["req_id"]:
        _fail("D1", "req_id must not be empty")
    if int(reg["uuid"]) <= 0:
        _fail("D1", "uuid must be positive")
    block_ids = list(reg["block_ids"])
    if any(b < 0 for b in block_ids):
        _fail("D1", "block_ids must be non-negative")
    if len(set(block_ids)) != len(block_ids):
        _fail("D1", "block_ids must not contain duplicates")
    pools = list(reg["pool_spans"])
    if pools and not block_ids:
        _fail("D13", f"{reg['req_id']}: spans without block ids")
    tags = [p["tag"] for p in pools]
    if len(set(tags)) != len(tags):
        _fail("D3", f"duplicate pool span registration tag: {tags}")
    for pool in pools:
        if not pool["tag"]:
            _fail("D3", "pool span registration tag must not be empty")
        total = 0
        for span in pool["spans"]:
            unit, _off, size, src, _soff, count, _ss, _ds = span[:8]
            if size <= 0 or count <= 0:
                _fail("D4", f"{pool['tag']}: size/count must be positive: {span}")
            if unit is not None and unit < -1:
                _fail("D5", f"{pool['tag']}: dst_unit_ordinal {unit}")
            if not 0 <= src < len(block_ids):
                _fail(
                    "D6",
                    f"byte span ordinal {src} is outside the registration's "
                    f"{len(block_ids)} block ids ({pool['tag']})",
                )
            total += size * count
        if total != int(pool["declared_bytes"]):
            _fail(
                "D8",
                f"{pool['tag']}: declared_bytes {pool['declared_bytes']} "
                f"disagrees with the span sum {total}",
            )


def _span_extents(span: Sequence[Any], live: int, version: int) -> list[tuple[int, int]]:
    """Destination byte extents [lo, hi) of one span in the tag's
    request-global destination space (block b at b * live)."""
    _unit, off, size, _src, _soff, count, _ss, ds = span[:8]
    base = 0
    if version == 0:
        blk = span[8] if len(span) > 8 else 0
        base = blk * live
        if off + size > live:
            _fail("C5", f"span exceeds its destination block live bytes: {span}")
    out = []
    for i in range(count):
        lo = base + off + i * ds
        out.append((lo, lo + size))
    return out


def check_transfer(
    transfer: Mapping[str, Any],
    registrations: Sequence[Mapping[str, Any]],
    dst_live: Mapping[str, int],
) -> None:
    """Coordinator + planner checks of one transfer over the producer
    registrations of its ``req_id``; ``dst_live`` maps each tag to its
    destination page live bytes."""
    dst_units = list(transfer["dst_units"])
    src_units = list(transfer["src_units"])
    tags = list(transfer["tags"])
    blocks = list(transfer["dst_blocks"])
    counts = list(transfer["dst_counts"])
    if not dst_units or not src_units:
        _fail("A1", "src_units / dst_units must not be empty")
    if len(set(map(repr, dst_units))) != len(dst_units):
        _fail("A2", f"dst_units must not contain duplicates: {dst_units}")
    if len(set(map(repr, src_units))) != len(src_units):
        _fail("A2", "src_units must not contain duplicates")
    if int(transfer["uuid"]) <= 0 or not transfer["req_id"]:
        _fail("A3", "uuid must be positive and req_id non-empty")
    if not tags:
        _fail("A5", "transfer_pool_tags must name at least one pool tag")
    if len(set(tags)) != len(tags):
        _fail("A5", f"transfer_pool_tags must not repeat tags; got {tags}")
    if len(counts) != len(tags):
        _fail("A6", "dst_block_counts must align 1:1 with transfer_pool_tags")
    if any(c <= 0 for c in counts) or sum(counts) != len(blocks):
        _fail("A6", f"dst_block_counts must be positive and sum to {len(blocks)}")
    if not blocks or any(b < 0 for b in blocks):
        _fail("A7", "dst_device_block_ids must be non-empty and non-negative")
    per_tag: dict[str, list[int]] = {}
    i = 0
    for tag, count in zip(tags, counts, strict=True):
        per_tag[tag] = blocks[i : i + count]
        i += count
        if len(set(per_tag[tag])) != count:
            _fail("A7", f"dst_device_block_ids for tag {tag} must not contain duplicates")

    regs = [r for r in registrations if r["req_id"] == transfer["req_id"]]
    if any(int(r["uuid"]) != int(transfer["uuid"]) for r in regs):
        _fail("D12", f"registration uuid differs from the transfer's for {transfer['req_id']}")
    units = [r["unit"] for r in regs]
    if sorted(map(repr, units)) != sorted(map(repr, src_units)):
        _fail(
            "D14/D15",
            f"{transfer['req_id']}: registering units {units} != src_units {src_units}",
        )
    for reg in regs:
        check_registration(reg)

    for tag in tags:
        live = int(dst_live[tag])
        count = len(per_tag[tag])
        pools = [p for r in regs for p in r["pool_spans"] if p["tag"] == tag]
        if not pools:
            _fail("C1", f"No byte-span declarations are registered for tag {tag}")
        cover: dict[int, list[tuple[int, int]]] = {u: [] for u in range(len(dst_units))}
        for pool in pools:
            version = int(pool["dst_space_version"])
            for span in pool["spans"]:
                unit = span[0]
                targets = range(len(dst_units)) if unit in (None, -1) else [unit]
                for u in targets:
                    if not 0 <= u < len(dst_units):
                        _fail(
                            "C2",
                            f"Byte span dst_unit_ordinal {u} exceeds the transfer's "
                            f"{len(dst_units)} destination units for tag {tag}",
                        )
                    for lo, hi in _span_extents(span, live, version):
                        if version == 1 and hi > count * live:
                            _fail(
                                "C3",
                                f"Byte span destination index {(hi - 1) // live} "
                                f"exceeds the transfer's {count} destination "
                                f"blocks for tag {tag}",
                            )
                        cover[u].append((lo, hi))
        shapes = {}
        for u, extents in cover.items():
            if not extents:
                _fail(
                    "C6/C7",
                    f"Destination block index 0 has no declared coverage for "
                    f"tag {tag!r} at destination unit {u}",
                )
            merged: list[list[int]] = []
            for lo, hi in sorted(extents):
                if merged and lo < merged[-1][1]:
                    _fail("C10", f"tag {tag} unit {u}: overlapping coverage at {lo}")
                if merged and lo == merged[-1][1]:
                    merged[-1][1] = hi
                else:
                    merged.append([lo, hi])
            for b in range(count):
                lo_b, hi_b = b * live, (b + 1) * live
                got = sum(
                    max(0, min(hi, hi_b) - max(lo, lo_b)) for lo, hi in merged
                )
                if got == 0:
                    _fail(
                        "C7",
                        f"Destination block index {b} has no declared coverage "
                        f"for tag {tag!r} at destination unit {u}",
                    )
                if got < live and b != count - 1:
                    _fail(
                        "C8",
                        f"tag {tag} unit {u}: destination block index {b} is covered "
                        f"to {got} live bytes; only the final block may be partial",
                    )
            shapes[u] = tuple(map(tuple, merged))
        if len(set(shapes.values())) != 1:
            bad = next(u for u in shapes if shapes[u] != shapes[0])
            _fail(
                "C9",
                f"Destination units must share uniform coverage extents for tag "
                f"{tag}; destination unit {bad} differs from destination unit 0",
            )


def check_transfers(
    transfers: Sequence[Mapping[str, Any]],
    registrations: Sequence[Mapping[str, Any]],
    dst_live: Mapping[str, int],
) -> None:
    """Every transfer of one request, plus the claim rules across them."""
    ids = [t["req_id"] for t in transfers]
    if len(set(ids)) != len(ids):
        _fail(
            "D11",
            f"Request block registration is already claimed for req_id: {ids}",
        )
    for transfer in transfers:
        check_transfer(transfer, registrations, dst_live)
    claimed = set(ids)
    orphan = {r["req_id"] for r in registrations if r["pool_spans"]} - claimed
    if orphan:
        _fail("D-ttl", f"registrations no transfer claims (TTL-only): {sorted(orphan)}")
