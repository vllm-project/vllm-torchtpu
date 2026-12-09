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
"""Serving-artifact pool layout and in-graph control builders for Qwen4Exp.

Maps the TPU Serving Artifact Contract v1's two allocators onto the 1 KiB FP8
carrier row format (`float8_e4m3fn [n, 128, 1, 4, 256]`) that Qwen4Exp's
megakernel, QSA, GDN, and PLE kernels address:

- ``qsa_pool`` (paged, leading dim ``num_blocks``): per 128-token block, one
  kernel block per paired main-KV group (6 pairs for 12 target QSA layers) and
  one per packed compressed-key group (2 groups of up to 8 layers each).
- ``state_pool`` (recurrent, leading dim ``num_state_slots``): per slot, 36 GDN
  layers (4 kernel blocks = 1 manager block each), 12 QSA raw-key rings (1
  kernel block each), and 2 PLE blocks (180 rows of BF16 conv state + spare
  rows holding per-slot 3-gram token history ``ngram_context``), padded to
  whole 4-block manager blocks (160 kernel blocks per slot).
- ``mtp_pool`` (paged, leading dim ``num_blocks``): for the MTP draft layer, 3
  kernel blocks per 128-token page (main KV, compressed keys, raw-key ring).
"""

from __future__ import annotations

import dataclasses
import math

import torch

KB = 128  # Kernel block rows (128 tokens / rows per kernel block).
ROW_SHAPE = (1, 4, 256)  # One 1 KiB carrier row in FP8.
MANAGER_BLOCKS = 4  # Kernel blocks per 512-row manager block (GDN state).
COMPRESS_RATIO = 4  # QSA indexer key compression ratio.
PLE_CONV_ROWS = 180  # PLE conv state [9, 10240] BF16 = 180 x 1 KiB rows.
NGRAM_HISTORY_ROW = PLE_CONV_ROWS  # Spare row inside the 2-block PLE region.
T_VERIFY_DEFAULT = 4


@dataclasses.dataclass(frozen=True)
class Qwen4ExpPoolLayout:
    """Geometry of Qwen4Exp's paged and recurrent state pools per TP rank."""

    block_tokens: int = 128
    n_qsa: int = 12
    n_gdn: int = 36
    comp_pack: int = 8
    ple_rows: int = PLE_CONV_ROWS

    def __post_init__(self) -> None:
        if self.block_tokens % KB != 0:
            raise ValueError(
                f"block_tokens ({self.block_tokens}) must be a multiple of {KB}"
            )

    @property
    def nb(self) -> int:
        return self.block_tokens // KB

    @property
    def pairs(self) -> int:
        return math.ceil(self.n_qsa / 2)

    @property
    def comp_groups(self) -> int:
        return math.ceil(self.n_qsa / self.comp_pack)

    @property
    def kpb(self) -> int:
        """Kernel blocks per paged block in ``qsa_pool``."""
        return self.nb * (self.pairs + self.comp_groups)

    def qsa_shape(self, num_blocks: int) -> tuple[int, ...]:
        return (num_blocks, self.kpb, KB, *ROW_SHAPE)

    def main_region(self, qsa_idx: int) -> int:
        return qsa_idx // 2

    def main_slot(self, qsa_idx: int) -> int:
        return qsa_idx % 2

    def comp_region(self, qsa_idx: int) -> int:
        return self.pairs + qsa_idx // self.comp_pack

    def comp_slot(self, qsa_idx: int) -> int:
        return qsa_idx % self.comp_pack

    @property
    def ring_kb0(self) -> int:
        return self.n_gdn * MANAGER_BLOCKS

    @property
    def ple_kb0(self) -> int:
        return self.ring_kb0 + self.n_qsa

    @property
    def ple_mb0(self) -> int:
        assert self.ple_kb0 % MANAGER_BLOCKS == 0, (
            f"ple_kb0 ({self.ple_kb0}) must align to MANAGER_BLOCKS ({MANAGER_BLOCKS})"
        )
        return self.ple_kb0 // MANAGER_BLOCKS

    @property
    def slot_kb(self) -> int:
        """Kernel blocks per recurrent state slot (multiple of MANAGER_BLOCKS)."""
        # Reserve space for PLE conv rows + 1 spare row for ngram_context.
        ple_blocks = math.ceil((self.ple_rows + 1) / KB)
        used = self.ple_kb0 + ple_blocks
        return math.ceil(used / MANAGER_BLOCKS) * MANAGER_BLOCKS

    @property
    def slot_mb(self) -> int:
        return self.slot_kb // MANAGER_BLOCKS

    def state_shape(self, num_state_slots: int) -> tuple[int, ...]:
        return (num_state_slots, self.slot_kb, KB, *ROW_SHAPE)

    def mtp_shape(self, num_blocks: int) -> tuple[int, ...]:
        """Paged pool for the single MTP QSA layer: main KV, comp K, ring."""
        return (num_blocks, self.nb * 3, KB, *ROW_SHAPE)

    @staticmethod
    def kernel_view(pool: torch.Tensor) -> torch.Tensor:
        return pool.view(-1, KB, *ROW_SHAPE)

    @staticmethod
    def manager_view(pool: torch.Tensor) -> torch.Tensor:
        """512-row manager-block view expected by pooled GDN and pooled PLE ops."""
        return pool.view(-1, KB * MANAGER_BLOCKS, *ROW_SHAPE)

    def main_table(self, block_tables: torch.Tensor, qsa_idx: int) -> torch.Tensor:
        """``[S, P * nb]`` kernel block ids for QSA layer ``qsa_idx`` main KV."""
        bt = block_tables.to(torch.int32)
        p_cols = bt.shape[1]
        c = torch.arange(p_cols * self.nb, dtype=torch.int32, device=bt.device)
        return (
            bt[:, c // self.nb] * self.kpb
            + self.main_region(qsa_idx) * self.nb
            + (c % self.nb)
        )

    def comp_table(self, block_tables: torch.Tensor, qsa_idx: int) -> torch.Tensor:
        """``[S, P * nb]`` kernel block ids for QSA layer ``qsa_idx`` compressed K."""
        bt = block_tables.to(torch.int32)
        p_cols = bt.shape[1]
        c = torch.arange(p_cols * self.nb, dtype=torch.int32, device=bt.device)
        return (
            bt[:, c // self.nb] * self.kpb
            + self.comp_region(qsa_idx) * self.nb
            + (c % self.nb)
        )

    def ring_ids(self, state_indices: torch.Tensor, qsa_idx: int) -> torch.Tensor:
        """``[S, 1]`` kernel block id for QSA layer ``qsa_idx`` raw-key ring."""
        return (
            state_indices.to(torch.int32) * self.slot_kb + self.ring_kb0 + qsa_idx
        ).unsqueeze(1)

    def gdn_state_blocks(
        self, state_indices: torch.Tensor, gdn_idx: int
    ) -> torch.Tensor:
        """Manager-block ids in ``state_pool`` for GDN layer ``gdn_idx``."""
        return state_indices.to(torch.int32) * self.slot_mb + gdn_idx

    def ple_block_ids(self, state_indices: torch.Tensor) -> torch.Tensor:
        """Manager-block id (512-row block) in ``state_pool`` of each slot's PLE region."""
        return state_indices.to(torch.int32) * self.slot_mb + self.ple_mb0

    def mtp_tables(
        self,
        block_tables: torch.Tensor,
        state_indices: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """``(ring_ids, main_table, comp_table)`` for the MTP draft layer.

        When ``state_indices`` is provided, each request's ``raw_ring`` is
        indexed by its private recurrent state slot so concurrent requests
        sharing a prefix-cached ``block_tables[:, 0]`` never clobber each
        other's ring buffer.
        """
        bt = block_tables.to(torch.int32)
        p_cols = bt.shape[1]
        c = torch.arange(p_cols * self.nb, dtype=torch.int32, device=bt.device)
        kpb = self.nb * 3
        base = bt[:, c // self.nb] * kpb + (c % self.nb)
        main = base
        comp = base + self.nb
        ring_blocks = (
            state_indices.to(torch.int32) if state_indices is not None else bt[:, 0]
        )
        ring = (ring_blocks * kpb + 2 * self.nb).unsqueeze(1)
        return ring, main, comp


def _ngram_slot_loc(
    layout: Qwen4ExpPoolLayout, slots: torch.Tensor
) -> tuple[torch.Tensor, int]:
    """Kernel-block index and row-within-block for each slot's ngram_context."""
    kb_off = NGRAM_HISTORY_ROW // KB
    row_in_kb = NGRAM_HISTORY_ROW % KB
    kb_ids = slots.to(torch.int32) * layout.slot_kb + layout.ple_kb0 + kb_off
    return kb_ids, row_in_kb


def _resolve_read_slots(
    state_indices: torch.Tensor,
    ckpt_indices: torch.Tensor | None,
    slot_read_offsets: torch.Tensor | None,
) -> torch.Tensor:
    """Per-request slot holding the last accepted state before this step."""
    si = state_indices.to(torch.int32)
    if ckpt_indices is None or slot_read_offsets is None:
        return si
    ckpt = ckpt_indices.to(torch.int32)
    ro = slot_read_offsets.to(torch.int32)
    s_len = ckpt.shape[0]
    row = torch.arange(s_len, dtype=torch.int32, device=ckpt.device)
    offs = ro[ckpt[:, 0]].clamp(0, ckpt.shape[1] - 1)
    return ckpt[row, offs]


def read_ngram_context(
    state_pool: torch.Tensor,
    layout: Qwen4ExpPoolLayout,
    state_indices: torch.Tensor,
    kv_lens: torch.Tensor,
    ckpt_indices: torch.Tensor | None = None,
    slot_read_offsets: torch.Tensor | None = None,
    ngram_width: int = 2,
) -> torch.Tensor:
    """Reads ``[max_num_seqs, ngram_width]`` int32 token history from ``state_pool``.

    Requests with ``kv_lens == 0`` (fresh prompts) receive zeros regardless of
    stale bytes in their slot.
    """
    read_slots = _resolve_read_slots(state_indices, ckpt_indices, slot_read_offsets)
    kb_ids, row_in_kb = _ngram_slot_loc(layout, read_slots)
    view = layout.kernel_view(state_pool)
    # Each carrier row is 1024 bytes = 256 int32s; store ngram_width int32s at offset 0.
    row_bytes = view[kb_ids, row_in_kb].reshape(read_slots.shape[0], -1)
    raw_i32 = row_bytes[:, : ngram_width * 4].contiguous().view(torch.int32)
    has_ctx = (kv_lens.to(torch.int32) > 0).unsqueeze(1)
    return torch.where(has_ctx, raw_i32, torch.zeros_like(raw_i32))


def write_ngram_context(
    state_pool: torch.Tensor,
    layout: Qwen4ExpPoolLayout,
    input_ids: torch.Tensor,
    query_start_loc: torch.Tensor,
    prev_ngram: torch.Tensor,
    state_indices: torch.Tensor,
    ckpt_indices: torch.Tensor | None = None,
) -> torch.Tensor:
    """Updates per-slot ``ngram_context`` in ``state_pool`` for the next step.

    When ``ckpt_indices`` is provided (speculative verification with window W),
    writes the 2-token history after prefix length ``t + 1`` into checkpoint slot
    ``ckpt_indices[r, t]`` for each ``t`` in ``0..W-1`` so rollback after partial
    draft rejection restores the exact n-gram context.
    """
    ids = input_ids.to(torch.int32)
    qsl = query_start_loc.to(torch.int32)
    prev = prev_ngram.to(torch.int32)
    n_req = state_indices.shape[0]
    w_ng = prev.shape[1]
    assert w_ng == 2, f"Expected ngram_width=2, got {w_ng}"
    b_len = ids.shape[0]

    starts = qsl[:-1]
    ends = qsl[1:]
    q_lens = ends - starts
    live = q_lens > 0

    def _history_at_offset(offset_from_start: torch.Tensor) -> torch.Tensor:
        """2-token history ending at ``starts + offset_from_start`` (exclusive)."""
        # For offset k >= 1: last token is ids[start + k - 1];
        # second-to-last is ids[start + k - 2] if k >= 2 else prev[:, 1].
        idx1 = (starts + offset_from_start - 1).clamp(0, b_len - 1)
        idx0 = (starts + offset_from_start - 2).clamp(0, b_len - 1)
        t1 = torch.where(offset_from_start >= 1, ids[idx1], prev[:, 1])
        t0 = torch.where(
            offset_from_start >= 2,
            ids[idx0],
            torch.where(offset_from_start == 1, prev[:, 1], prev[:, 0]),
        )
        return torch.stack([t0, t1], dim=1)

    view = layout.kernel_view(state_pool)
    flat_shape = view.shape
    kb_ids_main, row_in_kb = _ngram_slot_loc(layout, state_indices)

    def _scatter_history(
        cur_view: torch.Tensor,
        slots: torch.Tensor,
        hist: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        kb_ids, r_idx = _ngram_slot_loc(layout, slots)
        safe_kb = torch.where(mask, kb_ids, torch.zeros_like(kb_ids))
        hist_bytes = hist.to(torch.int32).contiguous().view(cur_view.dtype)
        # Preserve existing bytes in the row beyond the first 8 bytes.
        existing = cur_view[safe_kb, r_idx].reshape(n_req, -1)
        updated = torch.cat([hist_bytes, existing[:, w_ng * 4 :]], dim=1).reshape(
            n_req, *ROW_SHAPE
        )
        new_row = torch.where(
            mask.reshape(n_req, 1, 1, 1), updated, cur_view[safe_kb, r_idx]
        )
        out = cur_view.clone()
        out[safe_kb, r_idx] = new_row
        return out

    # Always write final chunk history to the primary state slot.
    final_hist = _history_at_offset(q_lens)
    view = _scatter_history(view, state_indices, final_hist, live)

    # For speculative verification, also write per-step checkpoints to ckpt_indices.
    if ckpt_indices is not None:
        ckpt = ckpt_indices.to(torch.int32)
        window = ckpt.shape[1]
        for t in range(window):
            step_len = torch.full_like(q_lens, t + 1)
            step_mask = live & (q_lens >= (t + 1)) & (ckpt[:, t] > 0)
            step_hist = _history_at_offset(step_len)
            view = _scatter_history(view, ckpt[:, t], step_hist, step_mask)

    return view.reshape(state_pool.shape)


def wholestep_eligible(
    query_start_loc: torch.Tensor,
    kv_lens: torch.Tensor,
    *,
    bucket_size: int,
    max_cap: int = 262144,
    t_verify: int = T_VERIFY_DEFAULT,
) -> torch.Tensor:
    """Returns scalar int32 ``1`` iff the batch can run the whole-step megakernel.

    Conditions match ``MegakernelPath.eligible``:
    - every live request verifies exactly ``t_verify`` tokens;
    - live requests are packed contiguously from row 0;
    - ``0 < num_live <= bucket_size // t_verify``;
    - every live request's ``kv_lens <= max_cap``.
    """
    qsl = query_start_loc.to(torch.int32)
    q_len = qsl[1:] - qsl[:-1]
    live = q_len > 0
    n_live = live.to(torch.int32).sum()
    idx = torch.arange(q_len.shape[0], dtype=torch.int32, device=qsl.device)
    max_reqs = bucket_size // t_verify
    ok = torch.all(torch.where(live, q_len == t_verify, torch.ones_like(live)))
    ok = ok & torch.all(live == (idx < n_live))
    ok = ok & (n_live > 0) & (n_live <= max_reqs)
    ok = ok & torch.all(
        torch.where(live, kv_lens.to(torch.int32), torch.zeros_like(q_len)) <= max_cap
    )
    return ok.to(torch.int32)
