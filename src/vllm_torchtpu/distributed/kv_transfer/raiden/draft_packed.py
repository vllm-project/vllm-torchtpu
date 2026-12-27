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
"""Packed request-owned DSpark draft transfer (default off).

``kv_connector_extra_config["stage3_draft_packed"] = true`` (set on BOTH
peers). A request-owned (DDP3) pull moves the DSpark draft of every draft
layer under one pool tag, `tags.TAG_MM3_DRAFT_PACKED`, instead of one tag per
layer (``mm3.draft.l60.o0`` .. ``mm3.draft.l64.o0`` under
``stage3_draft_single_tag``). The native controller plans one unit per
(tag, destination page), so 5 tags x 128 pages become 1 x 128, and each
(page, head, sub-block) span carries every layer at once.

Layout. A draft page is ``rows`` word rows of ``[packing, width]`` (the
trailing two dims of the cache, one XLA tile each: the layout fingerprint
checks that a row prefix is a byte prefix), split into ``pieces`` equal
pieces of ``piece_rows`` rows:

* producer (pipeline last stage, head-major pages): ``pieces = heads *
  split``, piece ``head * split + k`` = head ``head``'s sub-block ``k``
  (`byte_spans.lower_request_owned_head_major_draft_spans`);
* decode (one rank's draft page): ``pieces = split // head_ranks``, piece
  ``j`` = the rank's ``j``-th sub-block.

A packed row holds piece ``p`` of layer ``l`` at piece slot ``p * layers +
l`` (``[piece][layer][piece_rows, packing, width]``), so the producer's
pieces of every layer for one (head, sub-block) are one contiguous range,
and they land in the decode's packed row at its piece ``j`` of every layer.
The decode unpacks layer ``l`` (every ``layers``-th piece slot from ``l``)
into the layer's page. Every step only moves whole word rows: no dtype
change and no arithmetic on the KV values.

The producer packs while it copies a chunk into its flat shadow slot
(`owned_shadow.ShadowGather`); the decode lands the packed row in a packed
landing buffer (``kv_rank_draft_landing``) and scatters each layer to its
slab view rows when the draft part completes.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Callable, Mapping, Sequence
from typing import Any

STAGE3_DRAFT_PACKED_KEY = "stage3_draft_packed"
# Layer name of the packed draft pool in a manifest.
PACKED_DRAFT_LAYER_NAME = "minimax_m3.draft_packed"


def parse_stage3_draft_packed(extra_config: Mapping[str, Any] | None) -> bool:
    """``stage3_draft_packed`` (False when absent; a boolean)."""
    if not extra_config:
        return False
    value = extra_config.get(STAGE3_DRAFT_PACKED_KEY)
    if value is None or value is False:
        return False
    if value is True:
        return True
    raise ValueError(f"{STAGE3_DRAFT_PACKED_KEY} must be a boolean, got {value!r}")


def page_word_rows(page_shape: Sequence[int]) -> int:
    """Word rows (``[packing, width]`` units) of one draft page."""
    shape = tuple(int(d) for d in page_shape)
    if len(shape) < 3:
        raise ValueError(f"draft page shape {shape} has no word rows")
    return math.prod(shape[:-2])


@dataclasses.dataclass(frozen=True)
class PackedDraftLayout:
    """A packed draft row of ``layers`` pages, each ``pieces`` pieces of
    ``piece_rows`` word rows of ``word_shape`` (``(packing, width)``)."""

    layers: int
    pieces: int
    piece_rows: int
    word_shape: tuple[int, int]

    @property
    def page_rows(self) -> int:
        return self.pieces * self.piece_rows

    @property
    def row_rows(self) -> int:
        return self.layers * self.page_rows

    def row_shape(self) -> tuple[int, int, int]:
        """Trailing shape of a packed row: ``[row_rows, packing, width]``."""
        return (self.row_rows, *self.word_shape)


def packed_draft_layout(
    page_shape: Sequence[int], *, layers: int, pieces: int
) -> PackedDraftLayout:
    """The packed row of ``layers`` draft pages of ``page_shape`` cut into
    ``pieces`` pieces; raises unless a piece is whole word rows."""
    if layers <= 0 or pieces <= 0:
        raise ValueError(f"layers={layers} and pieces={pieces} must be positive")
    shape = tuple(int(d) for d in page_shape)
    rows = page_word_rows(shape)
    if rows % pieces:
        raise ValueError(
            f"a draft page of {rows} word rows {shape} is not {pieces} whole-row "
            "pieces"
        )
    return PackedDraftLayout(
        layers=int(layers),
        pieces=int(pieces),
        piece_rows=rows // pieces,
        word_shape=(shape[-2], shape[-1]),
    )


def pack_pages(
    pages: Sequence[Any],
    layout: PackedDraftLayout,
    *,
    stack: Callable[[Sequence[Any]], Any],
) -> Any:
    """``layers`` arrays of ``n`` draft pages each (``[n, *page]``, layer
    order) -> ``[n, *layout.row_shape()]`` packed rows. ``stack`` stacks
    ``[n, pieces, piece_rows, p, w]`` arrays on a new axis 2 (torch:
    ``torch.stack(xs, dim=2)``, jax: ``jnp.stack(xs, axis=2)``)."""
    if len(pages) != layout.layers:
        raise ValueError(f"{len(pages)} draft layers, packed layout has {layout.layers}")
    n = int(pages[0].shape[0])
    pieces = [
        page.reshape(n, layout.pieces, layout.piece_rows, *layout.word_shape)
        for page in pages
    ]
    return stack(pieces).reshape(n, *layout.row_shape())


def unpack_layer(
    rows: Any, layout: PackedDraftLayout, layer: int, page_shape: Sequence[int]
) -> Any:
    """Layer ``layer``'s pages ``[n, *page_shape]`` of packed rows ``[n,
    *layout.row_shape()]`` (a copy if the backend's slice needs one)."""
    if not 0 <= layer < layout.layers:
        raise ValueError(f"layer {layer} outside {layout.layers} packed layers")
    shape = tuple(int(d) for d in page_shape)
    if page_word_rows(shape) != layout.page_rows or shape[-2:] != layout.word_shape:
        raise ValueError(f"page shape {shape} does not match the packed layout {layout}")
    n = int(rows.shape[0])
    view = rows.reshape(
        n, layout.pieces, layout.layers, layout.piece_rows, *layout.word_shape
    )
    return view[:, :, layer].reshape(n, *shape)


def draft_layer_order(pools: Sequence[Any]) -> list[tuple[int, str, int]]:
    """``(layer index, layer name, storage index)`` of every distinct draft
    layer among ``pools`` (per-layer ``mm3.draft.l<i>`` tags, any owner
    suffix), in layer index order: the packed layer order on both peers."""
    from vllm_torchtpu.distributed.kv_transfer.raiden.tags import (
        TAG_MM3_DRAFT,
        split_layer_tag,
    )

    seen: dict[int, tuple[str, int]] = {}
    for pool in pools:
        cls, index = split_layer_tag(str(pool.tag))
        if cls != TAG_MM3_DRAFT:
            continue
        if index is None:
            raise ValueError(
                f"stage3_draft_packed needs per-layer draft tags, got {pool.tag!r}"
            )
        entry = (str(pool.layer_name), int(pool.storage_index))
        known = seen.setdefault(int(index), entry)
        if known != entry:
            raise ValueError(
                f"draft layer {index} maps to two storages: {known} vs {entry}"
            )
    return [(index, *seen[index]) for index in sorted(seen)]


# -- producer: packed draft shadow (flat owned shadow slots) -------------------


def allocate_packed_draft_shadow(
    lives: Sequence[Any],
    packed_lives: Sequence[int],
    *,
    rows: int,
    pieces: int,
    alloc: Callable[[tuple[int, ...], Any, Any], Any] | None = None,
) -> Any:
    """The producer's packed draft shadow: ``(rows, *layout.row_shape())``
    of the draft dtype, packing the pages of the live draft arrays
    ``packed_lives`` (packed layer order), ``pieces`` pieces per page. The
    draft arrays must agree on page shape and dtype."""
    from vllm_torchtpu.distributed.kv_transfer.raiden.pool_manifest import (
        ManifestError,
    )

    if not packed_lives:
        raise ManifestError("stage3_draft_packed needs draft arrays to pack")
    drafts = [lives[int(i)] for i in packed_lives]
    shapes = {tuple(int(d) for d in t.shape[1:]) for t in drafts}
    dtypes = {str(getattr(t, "dtype", None)) for t in drafts}
    if len(shapes) != 1 or len(dtypes) != 1:
        raise ManifestError(
            "stage3_draft_packed: draft arrays disagree on page shape/dtype: "
            f"{sorted(shapes)} {sorted(dtypes)}"
        )
    layout = packed_draft_layout(next(iter(shapes)), layers=len(drafts), pieces=pieces)
    if alloc is None:
        import torch

        def alloc(shape, dtype, device):
            return torch.zeros(shape, dtype=dtype, device=device)

    return alloc((int(rows), *layout.row_shape()), drafts[0].dtype, drafts[0].device)


def add_packed_draft_pool(manifest: Any, packed: Any, *, tag: str, dtype_tag: str) -> Any:
    """``manifest`` plus one pool over the packed draft array ``packed``
    (appended as the last storage): every row one block, all of its bytes
    live (the page region of `pool_manifest.build_minimax_m3_pool_manifest`)."""
    from vllm_torchtpu.distributed.kv_transfer.raiden.pool_manifest import (
        ManifestError,
        PoolEntry,
        PoolManifest,
        RegionSpec,
        _nbytes,
    )

    rows = int(packed.shape[0])
    nbytes = _nbytes(packed)
    if rows <= 0 or nbytes % rows:
        raise ManifestError(f"packed draft array {tuple(packed.shape)} has no rows")
    stride = nbytes // rows
    pool = PoolEntry(
        tag=tag,
        layer_name=PACKED_DRAFT_LAYER_NAME,
        storage_index=len(manifest.storages),
        base_offset_bytes=0,
        block_stride_bytes=stride,
        num_blocks=rows,
        regions=(
            RegionSpec(
                name="page",
                offset_bytes=0,
                stride_bytes=stride,
                unit_bytes=stride,
                num_units=1,
                units_per_stride=1,
            ),
        ),
        dtype_tag=dtype_tag,
    )
    return PoolManifest(
        binding=manifest.binding,
        storages=[*manifest.storages, packed],
        pools=[*manifest.pools, pool],
    )


def _draft_pack_program(signature: str, num_lives: int, pieces: int):
    """``packed[dst] = pack(live[src] for live in lives)`` as one program,
    donating ``packed`` only (torch_tpu only). ``lives`` are the draft
    arrays in packed layer order, each with its own source index array
    (a pp_draft_kv_window side cache is indexed by side slot)."""
    import jax
    import jax.numpy as jnp
    import torch
    from torch_tpu._internal import pallas

    def _pack(packed, lives, srcs, dst):
        pages = [jnp.take(live, src, axis=0) for live, src in zip(lives, srcs, strict=True)]
        layout = packed_draft_layout(pages[0].shape[1:], layers=len(pages), pieces=pieces)
        rows = pack_pages(pages, layout, stack=lambda xs: jnp.stack(xs, axis=2))
        return packed.at[dst].set(rows), dst[0]

    _pack.__annotations__ = {
        "packed": jax.Array,
        "lives": list[jax.Array],
        "srcs": list[jax.Array],
        "dst": jax.Array,
        "return": tuple[jax.Array, jax.Array],
    }
    op = pallas.jax_op(
        f"pallas::raiden_draft_pack_{signature}", _pack, donate_argnums=(0,)
    )

    @torch.compile(backend="tpu", fullgraph=True, dynamic=False)
    def run(packed, lives, srcs, dst):
        new_packed, marker = op(packed, lives, srcs, dst)
        packed.copy_(new_packed)
        return marker

    del num_lives
    return run


class PackedDraftShadowGather:
    """`owned_shadow.ShadowGather` (flat slots) plus the packed draft rows:
    ``copy`` runs the shadow gather, then packs the same live blocks' draft
    pages of every layer into the same rows of ``packed``, and returns the
    shadow arrays plus ``packed`` (to fence). The shadow gather is unchanged."""

    def __init__(
        self,
        inner: Any,
        packed: Any,
        packed_lives: Sequence[int],
        pieces: int,
        *,
        program: Callable[..., Any] | None = None,
    ) -> None:
        if not getattr(inner, "slot_rows", 0) or len(inner.shadows) != 1:
            raise ValueError("a packed draft shadow needs flat owned shadow slots")
        if int(packed.shape[0]) != int(inner.rows):
            raise ValueError(
                f"packed draft shadow of {int(packed.shape[0])} rows, the shadow "
                f"has {int(inner.rows)}"
            )
        self.inner = inner
        self.packed = packed
        self.packed_lives = tuple(int(i) for i in packed_lives)
        self.pieces = int(pieces)
        if not self.packed_lives or self.pieces <= 0:
            raise ValueError("a packed draft shadow needs its draft arrays and pieces")
        for i in self.packed_lives:
            if not 0 <= i < len(inner.lives):
                raise ValueError(
                    f"packed draft array index {i} outside 0..{len(inner.lives) - 1}"
                )
        self._program = program

    # Pass-through attributes the connector reads from a shadow gather.
    def __getattr__(self, name: str) -> Any:
        return getattr(self.inner, name)

    def _run(self) -> Callable[..., Any]:
        if self._program is None:
            import hashlib

            lives = [self.inner.lives[i] for i in self.packed_lives]
            text = ";".join(
                f"{tuple(int(d) for d in t.shape)}:{t.dtype}" for t in lives
            ) + f"|{self.pieces}|{int(self.packed.shape[0])}"
            if self.inner.slot_pools:
                text += "|slots=" + ",".join(str(i) for i in self.inner.slot_pools)
            sig = hashlib.sha1(text.encode()).hexdigest()[:12]
            self._program = _draft_pack_program(sig, len(lives), self.pieces)
        return self._program

    def copy(self, slot: int, blocks: Sequence[int]) -> list[Any]:
        from vllm_torchtpu.offload.raiden_staging import pad_pairs

        arrays = self.inner.copy(slot, blocks)
        blocks = [int(b) for b in blocks]
        if not blocks:
            return [*arrays, self.packed]
        row0 = int(slot) * int(self.inner.slot_rows)
        src, dst = pad_pairs(blocks, list(range(row0, row0 + len(blocks))))
        slot_src = None
        if self.inner.draft_window is not None and any(
            i in self.inner.slot_pools for i in self.packed_lives
        ):
            slot_src = self.inner.draft_window.pack_slots(src)
        srcs = [
            self.inner._indices(
                slot_src if slot_src is not None and i in self.inner.slot_pools else src
            )
            for i in self.packed_lives
        ]
        import torch

        with torch.no_grad():
            self._run()(
                self.packed,
                [self.inner.lives[i] for i in self.packed_lives],
                srcs,
                self.inner._indices(dst),
            )
        return [*arrays, self.packed]

    def precompile(self) -> None:
        """Compiles every pair bucket of both programs while quiescent."""
        from vllm_torchtpu.offload.raiden_staging import bucket_lengths

        limit = int(self.inner.slot_rows)
        for n in bucket_lengths(limit):
            self.copy(0, [0] * min(n, limit))


class PackedDraftOnlyShadowGather:
    """Flat-slot producer shadow gather for ``stage3_draft_packed`` when no
    unpacked per-layer shadow pools are needed (``stage3_target_packed=True``
    already packed target layers into ``TAG_MM3_OWN_PACKED``).

    Avoids allocating the dead unpacked per-layer draft shadow buffers
    (~5.12 GiB on PP7 at 64 slots) and eliminates the redundant TPU copy into
    those dead buffers, packing directly from live draft arrays into
    ``self.packed``."""

    def __init__(
        self,
        lives: Sequence[Any],
        packed: Any,
        packed_lives: Sequence[int],
        pieces: int,
        *,
        slot_rows: int,
        draft_window: Any = None,
        slot_pools: Sequence[int] | None = None,
        device: Any = None,
        program: Callable[..., Any] | None = None,
    ) -> None:
        self.lives = list(lives)
        self.packed = packed
        self.packed_lives = tuple(int(i) for i in packed_lives)
        self.pieces = int(pieces)
        self.rows = int(packed.shape[0])
        self.slot_rows = int(slot_rows)
        if self.slot_rows <= 0 or self.rows % self.slot_rows:
            raise ValueError(
                f"packed-only draft shadow needs rows ({self.rows}) to be a "
                f"positive multiple of slot_rows ({self.slot_rows})"
            )
        if not self.packed_lives or self.pieces <= 0:
            raise ValueError(
                "packed-only draft shadow needs its draft arrays and pieces"
            )
        for i in self.packed_lives:
            if not 0 <= i < len(self.lives):
                raise ValueError(
                    f"packed draft array index {i} outside 0..{len(self.lives) - 1}"
                )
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
                    f"packed draft slot_pools index {idx} outside 0..{len(self.lives) - 1}"
                )
        self.slot_pools = resolved_slots
        if self.slot_pools:
            self.draft_window = draft_window
        self.device = device if device is not None else self.lives[0].device
        self._program = program

    def _indices(self, values: list[int]) -> Any:
        import torch

        return torch.tensor(values, dtype=torch.int32).to(
            self.device, non_blocking=True
        )

    def _run(self) -> Callable[..., Any]:
        if self._program is None:
            import hashlib

            lives = [self.lives[i] for i in self.packed_lives]
            text = ";".join(
                f"{tuple(int(d) for d in t.shape)}:{t.dtype}" for t in lives
            ) + f"|{self.pieces}|{self.rows}"
            if self.slot_pools:
                text += "|slots=" + ",".join(str(i) for i in self.slot_pools)
            sig = hashlib.sha1(text.encode()).hexdigest()[:12]
            self._program = _draft_pack_program(sig, len(lives), self.pieces)
        return self._program

    def copy(self, slot: int, blocks: Sequence[int]) -> list[Any]:
        from vllm_torchtpu.offload.raiden_staging import pad_pairs

        blocks = [int(b) for b in blocks]
        if len(blocks) > self.slot_rows:
            raise ValueError(
                f"{len(blocks)} pages exceed the {self.slot_rows} owned shadow rows"
            )
        if not 0 <= int(slot) < self.rows // self.slot_rows:
            raise ValueError(f"owned shadow slot {slot} out of range")
        if not blocks:
            return [self.packed]
        row0 = int(slot) * self.slot_rows
        src, dst = pad_pairs(blocks, list(range(row0, row0 + len(blocks))))
        slot_src = None
        if self.draft_window is not None and any(
            i in self.slot_pools for i in self.packed_lives
        ):
            slot_src = self.draft_window.pack_slots(src)
        srcs = [
            self._indices(
                slot_src if slot_src is not None and i in self.slot_pools else src
            )
            for i in self.packed_lives
        ]
        import torch

        with torch.no_grad():
            self._run()(
                self.packed,
                [self.lives[i] for i in self.packed_lives],
                srcs,
                self._indices(dst),
            )
        return [self.packed]

    def precompile(self) -> None:
        """Compiles every pair bucket while quiescent."""
        from vllm_torchtpu.offload.raiden_staging import bucket_lengths

        limit = self.slot_rows
        for n in bucket_lengths(limit):
            self.copy(0, [0] * min(n, limit))
