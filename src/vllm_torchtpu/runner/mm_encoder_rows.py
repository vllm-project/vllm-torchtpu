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
"""Encoder outputs kept as row handles into their encoder batch's output.

vLLM keeps each multimodal item's encoder output as its own tensor, sliced
out of the encoder batch, re-sliced per scheduled token range, concatenated
per step and gathered into the token embeddings. On TPU every one of those
ops takes its shape from the items' token counts, so each new image layout
compiles them again.

Here an item is the batch output it came from plus its row indices there
(`EncoderRows`); slicing a token range slices the row indices on the host.
A step's embeddings are gathers by host-built indices (`EncoderEmbeds.gather`),
whose programs take their shapes from encoder budgets and token buckets only,
compiled at warm-up. Nothing is copied when an output is cached, and the batch
output lives exactly as long as an item of it is in vLLM's encoder cache,
where a shared table would copy every output into it once more.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
import torch

from vllm_torchtpu.utils import synchronize_tensors

# Uploads a host tensor without blocking, keeping it alive until the device
# has read it (the runner's `stage_h2d_upload`).
Upload = Callable[[torch.Tensor], torch.Tensor]


class EncoderRows:
    """Rows of one encoder batch output: an item, or a token range of one."""

    # vLLM tags each item it gathers with its `modality`.
    __slots__ = ("modality", "rows", "source")
    ndim = 2

    def __init__(self, source: torch.Tensor, rows: np.ndarray) -> None:
        self.source = source
        self.rows = rows

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, key: slice) -> EncoderRows:
        if not isinstance(key, slice):
            raise TypeError("EncoderRows supports slices only")
        return EncoderRows(self.source, self.rows[key])

    @property
    def shape(self) -> tuple[int, int]:
        return (len(self.rows), self.source.shape[1])

    def tensor(self, upload: Upload) -> torch.Tensor:
        """These rows as a tensor of their own (for layout-shaped consumers)."""
        return self.source[upload(torch.from_numpy(self.rows))]


def split_batch_output(
    output: torch.Tensor, lengths: Sequence[int]
) -> list[EncoderRows]:
    """The consecutive items of an encoder batch output, as row handles."""
    items, start = [], 0
    for n in lengths:
        items.append(EncoderRows(output, np.arange(start, start + n, dtype=np.int64)))
        start += n
    return items


class EncoderEmbeds:
    """A step's multimodal embeddings in token order, as row handles.

    Slicing gives a token range; `gather` materializes it at a token bucket.
    """

    def __init__(self, parts: Sequence[EncoderRows]) -> None:
        self.parts = list(parts)
        self.bounds = np.cumsum([0] + [len(p) for p in self.parts])

    def __len__(self) -> int:
        return int(self.bounds[-1])

    def __getitem__(self, key: slice) -> EncoderEmbeds:
        start, stop, step = key.indices(len(self))
        assert step == 1
        parts = []
        bounds = zip(self.parts, self.bounds[:-1], self.bounds[1:], strict=True)
        for part, lo, hi in bounds:
            a, b = max(start, lo), min(stop, hi)
            if a < b:
                parts.append(part[a - lo : b - lo])
        return EncoderEmbeds(parts)

    def gather(self, num_rows: int, max_rows: int, upload: Upload) -> torch.Tensor:
        """The embeddings in `num_rows` rows: these first, then rows the merge
        does not read (it reads only the first `len(self)`).

        Rows of one batch output are one gather, which fuses into the merge: a
        program per (encoder budget, token bucket). Rows of several are
        gathered output by output into `max_rows` rows (the largest token
        bucket), each its own program per encoder budget, then sliced into the
        merge: a program per token bucket. No program depends on how many
        outputs a step reads.
        """
        spans: dict[int, tuple[torch.Tensor, list[tuple[int, np.ndarray]]]] = {}
        offset = 0
        for part in self.parts:
            spans.setdefault(id(part.source), (part.source, []))[1].append(
                (offset, part.rows)
            )
            offset += len(part)

        def index(
            at: list[tuple[int, np.ndarray]], size: int, fill: int
        ) -> torch.Tensor:
            table = np.full(size, fill, dtype=np.int64)
            for start, rows in at:
                table[start : start + len(rows)] = rows
            return upload(torch.from_numpy(table))

        if len(spans) == 1:
            ((source, at),) = spans.values()
            return source[index(at, num_rows, 0)]
        out: torch.Tensor | None = None
        # Steps of at most 3072 rows gather into 3072 rows rather than
        # `max_rows`, so small steps do not pay for the largest bucket.
        scatter_rows = 3072 if num_rows <= 3072 else max_rows
        for source, at in spans.values():
            picks = index(at, scatter_rows, -1)
            rows = source[picks.clamp(min=0)]
            out = (
                rows
                if out is None
                else torch.where((picks >= 0).unsqueeze(-1), rows, out)
            )
            synchronize_tensors([out], wait=False)
        assert out is not None
        return out[:num_rows]


class ShardedHaloVideoEmbeds:
    """Video embeddings split across TP=2 ranks with an H-row boundary halo.

    With chunk-parallel ViT each rank encodes half of a video's chunks. Instead
    of all-gathering the full embedding tensor, each rank keeps its own half
    plus ``H`` boundary rows from its peer:
      - TP0 holds global rows ``[0, half_n + H)`` (``window_offset=0``)
      - TP1 holds global rows ``[half_n - H, 2 * half_n)``
        (``window_offset=half_n - H``)
    This is enough when sequence-parallel prefill splits the prompt near the
    middle of the video, and moves only ``2 * H`` rows over ICI.

    Supports slicing (a view over ``[start, stop)``), a rank-invariant check
    that the SP split fits the windows (``can_serve_sp_split``), and
    ``materialize_full()`` (a collective) for consumers that need every row.
    """

    __slots__ = (
        "modality",
        "window",
        "window_offset",
        "half_n",
        "halo",
        "total_rows",
        "start",
        "stop",
        "tp_group",
        "rank",
        "_full_cache",
    )
    ndim = 2

    def __init__(
        self,
        *,
        window: torch.Tensor,
        window_offset: int,
        half_n: int,
        halo: int,
        total_rows: int,
        tp_group: Any,
        rank: int,
        start: int = 0,
        stop: int | None = None,
        modality: str = "video",
        _full_cache: list[torch.Tensor] | None = None,
    ) -> None:
        self.window = window
        self.window_offset = window_offset
        self.half_n = half_n
        self.halo = halo
        self.total_rows = total_rows
        self.tp_group = tp_group
        self.rank = rank
        self.start = start
        self.stop = total_rows if stop is None else stop
        self.modality = modality
        self._full_cache = _full_cache if _full_cache is not None else []

    def __len__(self) -> int:
        return max(0, self.stop - self.start)

    @property
    def shape(self) -> tuple[int, int]:
        return (len(self), int(self.window.shape[1]))

    @property
    def dtype(self) -> torch.dtype:
        return self.window.dtype

    @property
    def device(self) -> torch.device:
        return self.window.device

    def __getitem__(self, key: slice) -> ShardedHaloVideoEmbeds:
        if not isinstance(key, slice):
            raise TypeError("ShardedHaloVideoEmbeds supports slices only")
        rel_start, rel_stop, step = key.indices(len(self))
        if step != 1:
            raise ValueError("ShardedHaloVideoEmbeds requires slice step == 1")
        return ShardedHaloVideoEmbeds(
            window=self.window,
            window_offset=self.window_offset,
            half_n=self.half_n,
            halo=self.halo,
            total_rows=self.total_rows,
            tp_group=self.tp_group,
            rank=self.rank,
            start=self.start + rel_start,
            stop=self.start + rel_stop,
            modality=self.modality,
            _full_cache=self._full_cache,
        )

    def can_serve_sp_split(self, mm_prefix_0: int, mm_total: int) -> bool:
        """Rank-invariant check that both ranks' own-half vision tokens fit in
        their windows."""
        if mm_total != len(self) or mm_prefix_0 < 0 or mm_prefix_0 > mm_total:
            return False
        g_start = self.start
        g_split = self.start + mm_prefix_0
        g_end = self.start + mm_total
        tp0_ok = (g_start >= 0) and (g_split <= self.half_n + self.halo)
        tp1_ok = (g_split >= self.half_n - self.halo) and (g_end <= self.total_rows)
        return tp0_ok and tp1_ok

    def build_local_gather_indices(
        self,
        is_mm_embed_cpu: torch.Tensor,
        full_tokens: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Build CPU ``(own_mask[half_tok], own_local_idx[half_tok])`` for this
        TP rank's sequence-parallel half.

        Every True position in ``own_mask`` maps to its exact row in
        ``self.window``; False positions map to index 0 (masked out by
        ``torch.where``).
        """
        half_tok = full_tokens // 2
        if is_mm_embed_cpu.shape[0] < full_tokens:
            padded = torch.zeros(full_tokens, dtype=torch.bool)
            padded[: is_mm_embed_cpu.shape[0]] = is_mm_embed_cpu.bool()
        else:
            padded = is_mm_embed_cpu[:full_tokens].bool()
        mm_prefix_0 = int(padded[:half_tok].sum().item())
        own_mask = padded[
            self.rank * half_tok : (self.rank + 1) * half_tok
        ].contiguous()
        base_global = self.start + (0 if self.rank == 0 else mm_prefix_0)
        # Exclusive rank-local mm ordinal for each True position in own_mask.
        own_ord = torch.cumsum(own_mask.to(torch.int64), dim=0) - 1
        local_idx = (base_global + own_ord - self.window_offset).to(torch.int32)
        local_idx = torch.where(own_mask, local_idx, torch.zeros_like(local_idx))
        return own_mask, local_idx.contiguous()

    def build_compact_text_indices(
        self,
        full_mm_cpu: torch.Tensor,
        full_tokens: int,
        k_text: int = 512,
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        """Build rank-invariant compact text gather indices for SP-local halo.

        When the total number of non-multimodal positions in ``full_mm_cpu``
        satisfies ``0 < num_non_mm <= k_text`` (e.g. a 16-frame video prompt
        with a few hundred text tokens), returns
        ``(compact_src_idx[k_text], own_text_idx[half_tok])`` so
        ``VocabParallelEmbedding`` runs on ``[k_text]`` instead of
        ``[full_tokens]`` rows while still reading device token IDs (so
        async-scheduled substitutions are kept). Both TP ranks make the same
        decision and receive identical ``compact_src_idx``.
        """
        non_mm_pos = torch.nonzero(~full_mm_cpu, as_tuple=False).squeeze(-1)
        num_non_mm = int(non_mm_pos.numel())
        if num_non_mm <= 0 or num_non_mm > k_text:
            return None
        half_tok = full_tokens // 2
        compact_src = torch.full(
            (k_text,), int(non_mm_pos[0].item()), dtype=torch.int32
        )
        compact_src[:num_non_mm] = non_mm_pos.to(torch.int32)
        text_ord_full = torch.cumsum((~full_mm_cpu).to(torch.int64), dim=0) - 1
        lo = self.rank * half_tok
        hi = lo + half_tok
        own_mask = full_mm_cpu[lo:hi]
        own_text_ord = text_ord_full[lo:hi]
        own_text_idx = torch.where(
            own_mask, torch.zeros_like(own_text_ord), own_text_ord
        ).to(torch.int32)
        return compact_src.contiguous(), own_text_idx.contiguous()

    def can_use_pallas_merge(
        self,
        full_mm_cpu: torch.Tensor,
        full_tokens: int,
        bm: int = 128,
        w_chunk: int = 136,
    ) -> bool:
        """Rank-invariant check that every bm-row tile on both ranks fits in
        one 8-aligned ``w_chunk``-row slice of ``self.window`` (required by
        the Pallas merge kernel).
        """
        w_rows = int(self.window.shape[0])
        m_sp = full_tokens // 2
        if (
            full_tokens <= 0
            or (full_tokens % 2) != 0
            or w_rows < w_chunk
            or (w_rows % 8) != 0
            or m_sp <= 0
            or (m_sp % bm) != 0
        ):
            return False
        nt = m_sp // bm
        mm_prefix_0 = int(full_mm_cpu[:m_sp].bool().sum().item())
        for r in (0, 1):
            base_global = self.start + (0 if r == 0 else mm_prefix_0)
            win_off = 0 if r == 0 else (self.half_n - self.halo)
            mask_r = full_mm_cpu[r * m_sp : (r + 1) * m_sp].bool()
            ord_r = torch.cumsum(mask_r.to(torch.int64), dim=0) - 1
            idx_r = torch.where(
                mask_r, base_global + ord_r - win_off, torch.zeros_like(ord_r)
            )
            msk_2d = mask_r.reshape(nt, bm)
            idx_2d = idx_r.reshape(nt, bm)
            has_mm = msk_2d.any(dim=1)
            if not bool(has_mm.any().item()):
                continue
            big = torch.full_like(idx_2d, w_rows)
            neg = torch.full_like(idx_2d, -1)
            i_min = torch.where(msk_2d, idx_2d, big).min(dim=1).values
            i_max = torch.where(msk_2d, idx_2d, neg).max(dim=1).values
            mm_min = i_min[has_mm]
            mm_max = i_max[has_mm]
            if not bool((mm_min >= 0).all().item() and (mm_max < w_rows).all().item()):
                return False
            mm_base = torch.clamp((mm_min // 8) * 8, max=w_rows - w_chunk)
            if not bool(
                (mm_min >= mm_base).all().item()
                and (mm_max < mm_base + w_chunk).all().item()
            ):
                return False
        return True

    def materialize_full(self) -> torch.Tensor:
        """Collective fallback: all-gather the full ``[total_rows, D]`` tensor
        (both TP ranks must call it identically)."""
        if not self._full_cache:
            own_local = (
                self.window[: self.half_n]
                if self.rank == 0
                else self.window[self.halo :]
            ).contiguous()
            synchronize_tensors(own_local, wait=False)
            full = self.tp_group.all_gather(own_local, dim=0)
            synchronize_tensors(full, wait=False)
            self._full_cache.append(full)
        return self._full_cache[0][self.start : self.stop]
