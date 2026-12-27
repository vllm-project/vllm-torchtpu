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
"""Request-owned shadow copy-out (default off).

A request-owned Stage-3 send registers byte spans over the producer's live
KV pools, so the decode's reads hold those buffers: every later in-place
write to them (the forward's KV writes) waits behind the reads, and the
producer's stream stalls with the TensorCore idle. With
``kv_connector_extra_config["owned_shadow_slots"] = S`` (both peers) the
producer instead copies each owned chunk's pages into one of ``S`` shadow
slots and registers the slot's buffers, never the live pools:

* each shadow array has its live pool's trailing page shape and dtype, with
  ``R`` rows (``owned_shadow_rows``, by default one pull chunk's pages), so a
  page's raw HBM bytes, XLA tiling included, are those of the live page and
  the span lowering is unchanged;
* the producer's manifest holds only shadow storages, all of major dimension
  ``R`` (the native engine wraps each storage as a full view of its buffer at
  one major dimension); slot ``s`` registers its pools under
  ``tags.shadow_slot_tag(tag, s)``;
* chunk ``k`` of a request rides slot ``(base + k) % S``, ``base`` assigned
  per request by the producer's scheduler and carried in the transfer
  parameters (``owned_shadow_slot``), so the decode pulls the slot's tags;
* the decode aliases every pool under every slot's tags (same storage,
  offsets and blocks).

With ``owned_shadow_flat`` (both peers) the slots are instead row ranges of
one shadow array per live storage (``S * R`` rows) under the plain tags:
slot ``s`` is rows ``s * R .. s * R + R - 1`` and a registration names its
rows, so the decode pulls the plain tags whatever the slot. The producer
then gives each chunk any free slot (oldest queued chunk first) instead of
a fixed one, and no transfer parameter carries a slot.
"""

from __future__ import annotations

import dataclasses
import functools
import time
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from vllm_torchtpu.distributed.kv_transfer.raiden.pool_manifest import (
    ManifestError,
    PoolManifest,
    _element_size,
    _nbytes,
)
from vllm_torchtpu.distributed.kv_transfer.raiden.tags import (
    OWNED_SHADOW_MAX_SLOTS,
    shadow_slot_tag,
    shadow_tag_slot,
)

OWNED_SHADOW_SLOTS_KEY = "owned_shadow_slots"
OWNED_SHADOW_ROWS_KEY = "owned_shadow_rows"
OWNED_SHADOW_REQ_WINDOW_KEY = "owned_shadow_req_window"
OWNED_SHADOW_FLAT_KEY = "owned_shadow_flat"
OWNED_SHADOW_OPEN_RESERVE_KEY = "owned_shadow_open_reserve"
OWNED_SHADOW_REQ_CAP_KEY = "owned_shadow_req_cap"
OWNED_SHADOW_FINISH_ORDER_KEY = "owned_shadow_finish_order"
OWNED_SHADOW_LOCKSTEP_KEY = "owned_shadow_lockstep"
OWNED_SHADOW_LOCKSTEP_GROUPS_KEY = "owned_shadow_lockstep_groups"
# kv_connector_extra_config key on the producer's scheduler output (transfer
# parameters): the request's base shadow slot.
OWNED_SHADOW_SLOT_PARAM = "owned_shadow_slot"


def _parse_count(extra_config: Mapping[str, Any], key: str) -> int:
    value = extra_config.get(key)
    if value is None or value == "":
        return 0
    if isinstance(value, bool):
        raise ValueError(f"{key} must be an integer, got {value!r}")
    try:
        count = int(value)
    except (TypeError, ValueError):
        raise ValueError(f"{key} must be an integer, got {value!r}") from None
    if count < 0 or str(count) != str(value).strip():
        raise ValueError(f"{key} must be a non-negative integer, got {value!r}")
    return count


def parse_owned_shadow_slots(extra_config: Mapping[str, Any] | None) -> int:
    """``owned_shadow_slots`` (0 when absent: off)."""
    if not extra_config:
        return 0
    slots = _parse_count(extra_config, OWNED_SHADOW_SLOTS_KEY)
    if slots > OWNED_SHADOW_MAX_SLOTS:
        raise ValueError(
            f"{OWNED_SHADOW_SLOTS_KEY}={slots} exceeds {OWNED_SHADOW_MAX_SLOTS}"
        )
    return slots


def parse_owned_shadow_rows(extra_config: Mapping[str, Any] | None) -> int:
    """``owned_shadow_rows`` (0 when absent: one pull chunk's pages)."""
    if not extra_config:
        return 0
    return _parse_count(extra_config, OWNED_SHADOW_ROWS_KEY)


def parse_owned_shadow_req_window(extra_config: Mapping[str, Any] | None) -> int:
    """``owned_shadow_req_window`` (producer; 0 when absent: off): only the
    chunks of this many oldest requests with chunks still waiting may take
    shadow slots. The decode pulls oldest first, so no slot is held by
    a request the decode has not reached while an older one waits for that
    slot."""
    if not extra_config:
        return 0
    return _parse_count(extra_config, OWNED_SHADOW_REQ_WINDOW_KEY)


def parse_owned_shadow_open_reserve(extra_config: Mapping[str, Any] | None) -> int:
    """``owned_shadow_open_reserve`` (producer, flat slots; 0 when absent:
    off): a chunk of a request the scheduler has not finished takes a slot
    only while more than this many slots stay free, and finished requests'
    chunks take slots first. The decode learns of a request only at its
    finish, so an open request's slots wait for it; without the reserve one
    long prompt (more chunks than slots) can hold every slot while the
    finished requests' chunks pin the KV its prefill needs."""
    if not extra_config:
        return 0
    return _parse_count(extra_config, OWNED_SHADOW_OPEN_RESERVE_KEY)


def parse_owned_shadow_req_cap(extra_config: Mapping[str, Any] | None) -> int:
    """``owned_shadow_req_cap`` (producer, flat slots; 0 when absent: off):
    one request holds at most this many slots. The decode admits a request
    only once its KV fits, so a long prompt holding every slot can wait for
    decode KV that the decode's deferred loads hold while they wait for
    slots."""
    if not extra_config:
        return 0
    return _parse_count(extra_config, OWNED_SHADOW_REQ_CAP_KEY)


def parse_owned_shadow_finish_order(extra_config: Mapping[str, Any] | None) -> bool:
    """``owned_shadow_finish_order`` (producer, flat slots; False when
    absent): queued chunks take free slots in the order their requests
    finished (the order the decode seats them), then the open requests'
    chunks, oldest first. Without it a younger request finished early can
    hold slots the decode's seated, older requests wait for."""
    return _parse_bool(extra_config, OWNED_SHADOW_FINISH_ORDER_KEY)


def parse_owned_shadow_lockstep(extra_config: Mapping[str, Any] | None) -> bool:
    """``owned_shadow_lockstep`` (producer, flat slots; False when absent;
    implies ``owned_shadow_finish_order``): every PP stage starts the same
    chunks in the same order. Only finished requests' chunks take slots, in
    (finish rank, chunk) order, and a chunk that cannot start (not ready or
    no free slot) stops every later one. Each stage decides alone, so with
    skipping (reserve, cap, open requests, a not-ready chunk) the stages can
    fill their slots with different chunks; the decode pulls a chunk only
    once every stage registered it, and none frees a slot."""
    return _parse_bool(extra_config, OWNED_SHADOW_LOCKSTEP_KEY)


def parse_owned_shadow_lockstep_groups(extra_config: Mapping[str, Any] | None) -> int:
    """``owned_shadow_lockstep_groups`` (producer, with owned_shadow_lockstep;
    1 when absent or 0): the slots split into that many equal groups and a
    finished request takes only the slots of group ``finish rank % groups``.
    Each group is its own lockstep queue (the assignment depends only on the
    finish order, so the PP stages agree), so a head request the decode
    cannot seat yet blocks only its group, not every slot."""
    if not extra_config:
        return 1
    return max(1, _parse_count(extra_config, OWNED_SHADOW_LOCKSTEP_GROUPS_KEY))


def parse_owned_shadow_flat(extra_config: Mapping[str, Any] | None) -> bool:
    """``owned_shadow_flat`` (both peers; False when absent): slots are row
    ranges of one array per storage under the plain tags, assigned per
    chunk from the free slots."""
    return _parse_bool(extra_config, OWNED_SHADOW_FLAT_KEY)


def _parse_bool(extra_config: Mapping[str, Any] | None, key: str) -> bool:
    if not extra_config:
        return False
    value = extra_config.get(key)
    if value is None or value == "":
        return False
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in ("1", "true", "yes", "on"):
        return True
    if text in ("0", "false", "no", "off"):
        return False
    raise ValueError(f"{key} must be a boolean, got {value!r}")


def chunk_slot(base: int, k: int, slots: int) -> int:
    """The shadow slot of chunk ``k`` of a request with base slot ``base``
    (both peers)."""
    if slots <= 0:
        raise ValueError(f"owned shadow slots must be positive, got {slots}")
    return (int(base) + int(k)) % slots


def shadow_slot_tags(tags: Sequence[str], slot: int) -> list[str]:
    """The tags of ``tags`` (plain or any slot's) in shadow slot ``slot``."""
    return [shadow_slot_tag(shadow_tag_slot(t)[0], slot) for t in tags]


def tags_of_slot(tags: Sequence[str], slot: int) -> list[str]:
    """The tags of ``tags`` that name shadow slot ``slot``, in order."""
    return [t for t in tags if shadow_tag_slot(t)[1] == slot]


def check_shadow_sources(manifest: PoolManifest) -> None:
    """Every pool must page its storage by major row (block ``b`` = row
    ``b``, the row its block stride) so a shadow of ``R`` rows holds ``R``
    of its pages at the same offsets."""
    for pool in manifest.pools:
        storage = manifest.storages[pool.storage_index]
        rows = int(storage.shape[0])
        nbytes = _nbytes(storage)
        if (
            int(pool.num_blocks) != rows
            or rows <= 0
            or nbytes % rows
            or int(pool.block_stride_bytes) != nbytes // rows
        ):
            raise ManifestError(
                f"owned shadow copy-out needs pool {pool.tag} to page its "
                f"storage by major row: {pool.num_blocks} blocks of "
                f"{pool.block_stride_bytes} B over {tuple(storage.shape)} "
                f"({nbytes} B)"
            )


def shadow_shape(storage: Any, rows: int) -> tuple[int, ...]:
    return (int(rows), *(int(d) for d in storage.shape[1:]))


def allocate_shadow_storages(
    storages: Sequence[Any],
    *,
    rows: int,
    slots: int,
    alloc: Callable[[tuple[int, ...], Any, Any], Any] | None = None,
) -> list[list[Any]]:
    """``slots`` sets of shadow arrays, one per storage: ``(rows,
    *storage.shape[1:])`` of the storage's dtype, each its own buffer."""
    if rows <= 0 or slots <= 0:
        raise ValueError(f"owned shadow rows/slots must be positive: {rows}/{slots}")
    if alloc is None:
        import torch

        def alloc(shape, dtype, device):
            return torch.zeros(shape, dtype=dtype, device=device)

    return [
        [
            alloc(shadow_shape(storage, rows), storage.dtype, storage.device)
            for storage in storages
        ]
        for _ in range(slots)
    ]


def build_shadow_manifest(
    manifest: PoolManifest, shadows: Sequence[Sequence[Any]]
) -> PoolManifest:
    """The producer's manifest over shadow slots: storages = every slot's
    shadow arrays (slot-major), pools = each live pool per slot over its
    slot's shadow of the pool's storage, ``num_blocks`` = the shadow rows,
    tagged ``shadow_slot_tag(tag, slot)``. Offsets and strides are the live
    pool's (a shadow row is a live row's bytes)."""
    check_shadow_sources(manifest)
    count = len(manifest.storages)
    if not shadows:
        raise ManifestError("owned shadow copy-out needs at least one slot")
    rows: set[int] = set()
    for slot, arrays in enumerate(shadows):
        if len(arrays) != count:
            raise ManifestError(
                f"shadow slot {slot} has {len(arrays)} arrays for {count} storages"
            )
        for live, shadow in zip(manifest.storages, arrays, strict=True):
            shape = tuple(int(d) for d in shadow.shape)
            if (
                shape[1:] != tuple(int(d) for d in live.shape[1:])
                or getattr(shadow, "dtype", None) != getattr(live, "dtype", None)
                or _element_size(shadow) != _element_size(live)
            ):
                raise ManifestError(
                    f"shadow {shape} {getattr(shadow, 'dtype', None)} does not "
                    f"page like its storage {tuple(live.shape)} "
                    f"{getattr(live, 'dtype', None)}"
                )
            rows.add(shape[0])
    if len(rows) != 1:
        raise ManifestError(f"shadow arrays disagree on rows: {sorted(rows)}")
    (num_rows,) = rows
    storages = [shadow for arrays in shadows for shadow in arrays]
    pools = [
        dataclasses.replace(
            pool,
            tag=shadow_slot_tag(pool.tag, slot),
            storage_index=slot * count + pool.storage_index,
            num_blocks=num_rows,
        )
        for slot in range(len(shadows))
        for pool in manifest.pools
    ]
    return PoolManifest(binding=manifest.binding, storages=storages, pools=pools)


def alias_shadow_slots(manifest: PoolManifest, slots: int) -> PoolManifest:
    """The decode's manifest: every pool (target, draft slab or owner pools,
    whatever the manifest holds) also under each further slot's tags, over
    the same storage, offsets and blocks. Storages are unchanged."""
    if slots <= 0:
        raise ManifestError(f"owned shadow slots must be positive, got {slots}")
    pools = list(manifest.pools) + [
        dataclasses.replace(pool, tag=shadow_slot_tag(pool.tag, slot))
        for slot in range(1, slots)
        for pool in manifest.pools
    ]
    return PoolManifest(
        binding=manifest.binding, storages=manifest.storages, pools=pools
    )


def remap_registrations(
    registrations: Sequence[Any], slot: int, *, row0: int = 0
) -> list[Any]:
    """Span registrations lowered over live block ids, re-pointed at shadow
    slot ``slot``: the slot's tag and rows ``row0..row0+n-1`` (the spans
    address block ordinals, so they stay as lowered). Flat slots: slot 0's
    (plain) tag and ``row0`` the slot's first row."""
    out = []
    for reg in registrations:
        out.append(
            dataclasses.replace(
                reg,
                tag=shadow_slot_tag(shadow_tag_slot(reg.tag)[0], slot),
                block_ids=tuple(range(row0, row0 + len(reg.block_ids))),
            )
        )
    return out


@dataclasses.dataclass
class _HeldSlot:
    key: str
    part_ids: tuple[str, ...]
    # The register job has not completed on the step thread yet: its parts
    # may not be in the registered sends.
    registering: bool = True
    taken_t: float = dataclasses.field(default_factory=time.monotonic)
    uuid: int = 0
    group: int = 0
    k: int = -1


class OwnedShadowSlots:
    """Slot ownership of the producer's shadow copy-out (step thread only).

    A slot is taken by one chunk (its parts) and freed by `sweep` once its
    register job completed and none of its parts is still registered."""

    def __init__(self, slots: int, rows: int) -> None:
        if slots <= 0 or rows <= 0:
            raise ValueError(
                f"owned shadow slots/rows must be positive: {slots}/{rows}"
            )
        self.num_slots = int(slots)
        self.rows = int(rows)
        self.held: dict[int, _HeldSlot] = {}

    def is_free(self, slot: int) -> bool:
        return slot not in self.held

    def num_free(self) -> int:
        return self.num_slots - len(self.held)

    def first_free(self, lo: int = 0, hi: int | None = None) -> int | None:
        """The lowest free slot (of ``[lo, hi)``), else None."""
        for slot in range(lo, self.num_slots if hi is None else hi):
            if slot not in self.held:
                return slot
        return None

    def take(
        self,
        slot: int,
        key: str,
        part_ids: Sequence[str],
        *,
        uuid: int = 0,
        group: int = 0,
        k: int = -1,
    ) -> None:
        if not 0 <= slot < self.num_slots:
            raise ValueError(f"owned shadow slot {slot} outside {self.num_slots}")
        if slot in self.held:
            raise RuntimeError(
                f"owned shadow slot {slot} is held by {self.held[slot].key}"
            )
        self.held[slot] = _HeldSlot(
            key=key,
            part_ids=tuple(part_ids),
            uuid=int(uuid),
            group=int(group),
            k=int(k),
        )

    def registered(self, slot: int, key: str) -> None:
        held = self.held.get(slot)
        if held is not None and held.key == key:
            held.registering = False

    def sweep(self, is_live: Callable[[str], bool]) -> list[int]:
        """Frees every slot whose job completed and whose parts are all
        gone (``is_live(part_id)`` False); returns the freed slots."""
        freed = [
            slot
            for slot, held in self.held.items()
            if not held.registering and not any(is_live(p) for p in held.part_ids)
        ]
        for slot in freed:
            del self.held[slot]
        return freed


# -- device copy ---------------------------------------------------------------


@functools.cache
def _gather_program(signature: str, slot_pools: tuple[int, ...] = ()):
    """``shadow[dst[i]] = live[src[i]]`` over every (shadow, live) pair as
    one program, donating the shadows only (torch_tpu only).

    With ``slot_pools`` (pp_draft_kv_window side caches), those live arrays
    take an extra index operand ``slot_src`` (side slots from
    `WorkerDraftWindow.pack_slots`) instead of ``src``."""
    import jax
    import jax.numpy as jnp
    import torch
    from torch_tpu._internal import pallas

    slot_set = frozenset(slot_pools)
    if slot_set:
        def _gather(shadows, lives, src, dst, slot_src):
            out = [
                shadow.at[dst].set(
                    jnp.take(live, slot_src if i in slot_set else src, axis=0)
                )
                for i, (shadow, live) in enumerate(zip(shadows, lives, strict=True))
            ]
            return out, src[0]

        _gather.__annotations__ = {
            "shadows": list[jax.Array],
            "lives": list[jax.Array],
            "src": jax.Array,
            "dst": jax.Array,
            "slot_src": jax.Array,
            "return": tuple[list[jax.Array], jax.Array],
        }
    else:
        def _gather(shadows, lives, src, dst):
            out = [
                shadow.at[dst].set(jnp.take(live, src, axis=0))
                for shadow, live in zip(shadows, lives, strict=True)
            ]
            return out, src[0]

        # The op reads the signature's annotations; set them as objects (this
        # module's annotations are strings, `from __future__ import annotations`).
        _gather.__annotations__ = {
            "shadows": list[jax.Array],
            "lives": list[jax.Array],
            "src": jax.Array,
            "dst": jax.Array,
            "return": tuple[list[jax.Array], jax.Array],
        }

    op = pallas.jax_op(
        f"pallas::raiden_owned_shadow_gather_{signature}",
        _gather,
        donate_argnums=(0,),
    )

    if slot_set:
        @torch.compile(backend="tpu", fullgraph=True, dynamic=False)
        def run(shadows, lives, src, dst, slot_src):
            new_shadows, marker = op(shadows, lives, src, dst, slot_src)
            for shadow, new_shadow in zip(shadows, new_shadows):
                shadow.copy_(new_shadow)
            return marker
    else:
        @torch.compile(backend="tpu", fullgraph=True, dynamic=False)
        def run(shadows, lives, src, dst):
            # Donation + copy_ writeback, aliased in place (as the packed
            # staging pack): the engine keeps reading the same buffers.
            new_shadows, marker = op(shadows, lives, src, dst)
            for shadow, new_shadow in zip(shadows, new_shadows):
                shadow.copy_(new_shadow)
            return marker

    return run


def gather_signature(
    lives: Sequence[Any], rows: int, slot_pools: Sequence[int] = ()
) -> str:
    import hashlib

    text = ";".join(
        f"{tuple(int(d) for d in t.shape[1:])}:{t.dtype}:{int(t.shape[0])}"
        for t in lives
    )
    if slot_pools:
        text += "|slots=" + ",".join(str(int(i)) for i in slot_pools)
    return f"r{int(rows)}_{hashlib.sha1(text.encode()).hexdigest()[:12]}"


class ShadowGather:
    """Copies live pages into one slot's shadow rows (step thread)."""

    def __init__(
        self,
        lives: Sequence[Any],
        shadows: Sequence[Sequence[Any]],
        *,
        program: Callable[..., Any] | None = None,
        device: Any = None,
        slot_rows: int = 0,
        draft_window: Any = None,
        slot_pools: Sequence[int] | None = None,
    ) -> None:
        self.lives = list(lives)
        self.shadows = [list(arrays) for arrays in shadows]
        self.rows = int(self.shadows[0][0].shape[0]) if self.shadows else 0
        # Flat slots (``slot_rows`` > 0): one set of arrays, slot ``s`` its
        # rows ``s * slot_rows ..``.
        self.slot_rows = int(slot_rows)
        if self.slot_rows and (len(self.shadows) != 1 or self.rows % self.slot_rows):
            raise ValueError(
                f"flat owned shadow needs one array set of a multiple of "
                f"{self.slot_rows} rows, got {len(self.shadows)} of {self.rows}"
            )
        # pp_draft_kv_window: side caches among `lives` (`slot_pools`) are
        # indexed by side slot (`WorkerDraftWindow.pack_slots`), not pool block.
        self.draft_window = None
        if draft_window is None:
            resolved_slots: tuple[int, ...] = ()
        elif slot_pools is None:
            resolved_slots = tuple(
                i for i, p in enumerate(self.lives) if draft_window.is_draft_tensor(p)
            )
        else:
            resolved_slots = tuple(sorted(set(int(i) for i in slot_pools)))
        for idx in resolved_slots:
            if not 0 <= idx < len(self.lives):
                raise ValueError(
                    f"owned shadow slot_pools index {idx} outside 0..{len(self.lives) - 1}"
                )
        self.slot_pools = resolved_slots
        if self.slot_pools:
            self.draft_window = draft_window
        self.device = device if device is not None else self.lives[0].device
        self._program = program

    def _run(self) -> Callable[..., Any]:
        if self._program is None:
            self._program = _gather_program(
                gather_signature(self.lives, self.rows, self.slot_pools),
                self.slot_pools,
            )
        return self._program

    def _indices(self, values: list[int]) -> Any:
        import torch

        return torch.tensor(values, dtype=torch.int32).to(
            self.device, non_blocking=True
        )

    def copy(self, slot: int, blocks: Sequence[int]) -> list[Any]:
        """Shadow slot ``slot`` rows ``0..n-1`` <- live blocks ``blocks``;
        returns the slot's arrays (to fence)."""
        from vllm_torchtpu.offload.raiden_staging import pad_pairs

        blocks = [int(b) for b in blocks]
        limit = self.slot_rows or self.rows
        if len(blocks) > limit:
            raise ValueError(
                f"{len(blocks)} pages exceed the {limit} owned shadow rows"
            )
        if self.slot_rows:
            if not 0 <= slot < self.rows // self.slot_rows:
                raise ValueError(f"owned shadow slot {slot} out of range")
            arrays = self.shadows[0]
            row0 = slot * self.slot_rows
        else:
            arrays = self.shadows[slot]
            row0 = 0
        if not blocks:
            return arrays
        src, dst = pad_pairs(blocks, list(range(row0, row0 + len(blocks))))
        import torch

        extra_args = (
            (self._indices(self.draft_window.pack_slots(src)),)
            if self.draft_window is not None
            else ()
        )
        with torch.no_grad():
            self._run()(
                arrays,
                self.lives,
                self._indices(src),
                self._indices(dst),
                *extra_args,
            )
        return arrays

    def precompile(self) -> None:
        """Compiles every pair bucket up to the rows while quiescent (copies
        block 0 into the rows; shadows hold nothing yet)."""
        from vllm_torchtpu.offload.raiden_staging import bucket_lengths

        limit = self.slot_rows or self.rows
        for n in bucket_lengths(limit):
            # Every slot has the same shapes: one slot compiles them all.
            self.copy(0, [0] * min(n, limit))
