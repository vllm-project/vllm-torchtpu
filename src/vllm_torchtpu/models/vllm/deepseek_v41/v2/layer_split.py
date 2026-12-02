# SPDX-License-Identifier: Apache-2.0
"""Layer-split placement for the DeepSeek-V4.1 shared word-row KV pool (pure python, no torch).

Upstream vLLM lays a hybrid model's KV out block-outer (BLHNC): every cache group's layers are
packed side by side inside one block, and all groups alias the same bytes from offset 0. That is
safe because the shared BlockPool never gives one block id to two groups at once. The result is
one physical pool of ``num_blocks x bytes_per_block``. SparseCore cannot address a single tensor
past 16 GiB, so under Raiden (one storage per pool) the KV is capped at one SparseCore bank.

A layer split keeps block id ``b`` meaning the same thing everywhere, but places each group's
layers into ``n`` buffers. Every buffer is block-outer with a common block stride ``S``, and each
group's layers are cut into ``n`` contiguous chunks (original order). Inside a buffer every
group's chunk again starts near byte 0, so the cross-group aliasing is unchanged. A chunk is
shifted down by a multiple of ``align``, which keeps each page's offset residue mod ``align``
(and so every power-of-two alignment up to ``align`` that the kernels and the Raiden manifest
check: SWA pair 2048 B, owner row 512 B, half-plane index rows, ...). Every layer still has one
owner tensor, so per-layer kernels and the Raiden manifest (one storage per pool entry) are
unaffected.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import NamedTuple


class LayerPage(NamedTuple):
    name: str
    offset_bytes: int  # byte offset of the layer's page inside the original block
    page_bytes: int    # live bytes of one page


class LayerSplitPlan(NamedTuple):
    num_buffers: int
    block_stride_bytes: int           # common stride S of every buffer
    placement: dict[str, tuple[int, int]]  # layer -> (buffer index, new offset in block)
    original_stride_bytes: int

    @property
    def bytes_per_block(self) -> int:
        """Total bytes per block across all buffers (vs ``original_stride_bytes``)."""
        return self.num_buffers * self.block_stride_bytes


def _split_contiguous(pages: Sequence[LayerPage], n: int, align: int) -> list[list[LayerPage]]:
    """Cut ``pages`` (original order) into at most ``n`` contiguous chunks with balanced bytes.

    Cuts are only made before a page whose original offset is a multiple of ``align``, so every
    chunk starts on an aligned byte and moves down by a whole number of ``align`` units with no
    padding. A group with no aligned cut point stays whole (in buffer 0).
    """
    if n <= 1 or len(pages) <= 1:
        return [list(pages)] + [[] for _ in range(n - 1)]
    start = pages[0].offset_bytes
    end = pages[-1].offset_bytes + pages[-1].page_bytes
    total = end - start
    candidates = [i for i in range(1, len(pages)) if pages[i].offset_bytes % align == 0]
    cuts: list[int] = []
    for k in range(1, n):
        target = start + total * k / n
        options = [i for i in candidates if not cuts or i > cuts[-1]]
        if not options:
            break
        best = min(options, key=lambda i: abs(pages[i].offset_bytes - target))
        cuts.append(best)
    bounds = [0, *cuts, len(pages)]
    chunks = [list(pages[a:b]) for a, b in zip(bounds, bounds[1:])]
    return chunks + [[] for _ in range(n - len(chunks))]


def plan_layer_split(
    groups: Sequence[Sequence[LayerPage]],
    original_stride_bytes: int,
    num_buffers: int,
    *,
    align: int = 1 << 17,
) -> LayerSplitPlan:
    """Place every layer of every cache group into one of ``num_buffers`` block-outer buffers.

    Args:
        groups: Per KV cache group, its layers' pages inside the original block.
        original_stride_bytes: Bytes per block of the original single pool.
        num_buffers: Buffers to split into (>= 1; 1 returns the original placement).
        align: Offset alignment preserved for every page (power of two). The default 128 KiB is
            DSv4.1's block-stride unit (lcm of the 64 KiB SWA page and 256 x 512 B rows).

    Returns:
        The plan. ``block_stride_bytes`` is a multiple of ``align``.
    """
    if num_buffers < 1:
        raise ValueError("num_buffers must be >= 1")
    if align & (align - 1):
        raise ValueError("align must be a power of two")
    placement: dict[str, tuple[int, int]] = {}
    stride = 0
    for pages in groups:
        ordered = sorted(pages, key=lambda p: p.offset_bytes)
        for prev, cur in zip(ordered, ordered[1:]):
            if prev.offset_bytes + prev.page_bytes > cur.offset_bytes:
                raise ValueError(f"layers {prev.name} and {cur.name} overlap inside one group")
        chunks = _split_contiguous(ordered, num_buffers, align) if num_buffers > 1 else [ordered]
        for k, chunk in enumerate(chunks):
            if not chunk:
                continue
            base = chunk[0].offset_bytes // align * align
            for page in chunk:
                new_off = page.offset_bytes - base
                placement[page.name] = (k, new_off)
                stride = max(stride, new_off + page.page_bytes)
    if num_buffers == 1:
        stride = original_stride_bytes
    stride = -(-stride // align) * align
    return LayerSplitPlan(num_buffers, stride, placement, original_stride_bytes)


def check_plan(groups: Sequence[Sequence[LayerPage]], plan: LayerSplitPlan, align: int = 1 << 17) -> None:
    """Raise if any two layers of one group overlap in one buffer, a page leaves the block, or an
    offset loses its residue mod ``align``."""
    for pages in groups:
        by_buffer: dict[int, list[tuple[int, int, str]]] = {}
        for page in pages:
            k, off = plan.placement[page.name]
            if off % align != page.offset_bytes % align:
                raise ValueError(f"{page.name}: offset residue changed")
            if off < 0 or off + page.page_bytes > plan.block_stride_bytes:
                raise ValueError(f"{page.name}: page leaves the block")
            by_buffer.setdefault(k, []).append((off, off + page.page_bytes, page.name))
        for ranges in by_buffer.values():
            ranges.sort()
            for (a0, a1, an), (b0, b1, bn) in zip(ranges, ranges[1:]):
                if a1 > b0:
                    raise ValueError(f"{an} and {bn} overlap")
