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
  kernel block each), and 2 PLE blocks (180 rows of BF16 conv state), padded to
  whole 4-block manager blocks (160 kernel blocks per slot).
- ``ngram_pool`` (recurrent, leading dim ``num_state_slots``): dedicated
  ``int32 [num_state_slots, 2]`` table holding per-slot 3-gram token history
  ``ngram_context`` (kept separate from the multi-GiB ``state_pool`` so XLA
  never materializes full-pool HBM relayout copies to read or update 8 bytes).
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
NGRAM_WIDTH = 2  # Previous token ids per slot for 3-gram PLE hashing.
T_VERIFY_DEFAULT = 4


@dataclasses.dataclass(frozen=True)
class Qwen4ExpPoolLayout:
    """Geometry of Qwen4Exp's paged and recurrent state pools per TP rank."""

    block_tokens: int = 128
    n_qsa: int = 12
    n_gdn: int = 36
    comp_pack: int = 8
    ple_rows: int = PLE_CONV_ROWS
    main_kv_dcp: int = 1
    compressed_dcp: bool = False
    mtp_kv_dcp: bool = False
    mtp_main_kv_only: bool = False

    def __post_init__(self) -> None:
        if self.block_tokens % KB != 0:
            raise ValueError(
                f"block_tokens ({self.block_tokens}) must be a multiple of {KB}"
            )
        if self.main_kv_dcp not in (1, 2):
            raise ValueError(f"main_kv_dcp must be 1 or 2, got {self.main_kv_dcp}")
        if self.main_kv_dcp == 1 and (self.compressed_dcp or self.mtp_kv_dcp):
            raise ValueError("compressed_dcp and mtp_kv_dcp require main_kv_dcp > 1")
        if self.compressed_dcp and not self.mtp_kv_dcp:
            raise ValueError("compressed_dcp requires mtp_kv_dcp")

    @property
    def comp_subpages(self) -> int:
        """Physical ``block_tokens`` sub-pages per logical page for compressed K."""
        return 1 if (self.main_kv_dcp == 1 or self.compressed_dcp) else self.main_kv_dcp

    @property
    def mtp_main_subpages(self) -> int:
        """Physical ``block_tokens`` sub-pages per logical page for MTP main KV."""
        return 1 if (self.main_kv_dcp == 1 or self.mtp_kv_dcp) else self.main_kv_dcp

    @property
    def mtp_mb_per_page(self) -> int:
        """Manager blocks per logical page in ``mtp_pool``."""
        if self.mtp_main_kv_only:
            return self.mtp_main_subpages
        return self.mtp_main_subpages + self.comp_subpages + 1

    @property
    def logical_block_tokens(self) -> int:
        """Logical tokens per block-table entry (``block_tokens * main_kv_dcp``)."""
        return self.block_tokens * self.main_kv_dcp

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
        return self.nb * (self.pairs + self.comp_groups * self.comp_subpages)

    def qsa_shape(self, num_blocks: int) -> tuple[int, ...]:
        return (num_blocks, self.kpb, KB, *ROW_SHAPE)

    def main_region(self, qsa_idx: int) -> int:
        return qsa_idx // 2

    def main_slot(self, qsa_idx: int) -> int:
        return qsa_idx % 2

    def comp_region(self, qsa_idx: int) -> int:
        return self.pairs + (qsa_idx // self.comp_pack) * self.comp_subpages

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
        ple_blocks = math.ceil(self.ple_rows / KB)
        used = self.ple_kb0 + ple_blocks
        return math.ceil(used / MANAGER_BLOCKS) * MANAGER_BLOCKS

    @property
    def slot_mb(self) -> int:
        return self.slot_kb // MANAGER_BLOCKS

    @property
    def unified_slot_mb(self) -> int:
        """Manager blocks (512-row blocks) per recurrent slot in unified mode.

        Layout inside one recurrent slot: ``n_gdn`` GDN layers, then ``n_qsa``
        QSA raw-key rings, then ``ceil(ple_rows / 512)`` PLE blocks.
        """
        ple_mb = math.ceil(self.ple_rows / (KB * MANAGER_BLOCKS))
        return self.n_gdn + self.n_qsa + ple_mb

    @property
    def pages_per_slot(self) -> int:
        """Number of unified pages per recurrent state slot."""
        return math.ceil(self.unified_slot_mb / self.mb_per_page)

    @property
    def mb_per_page(self) -> int:
        """Manager blocks (512-row blocks) per unified page."""
        assert self.kpb % MANAGER_BLOCKS == 0, (
            f"kpb ({self.kpb}) must be divisible by MANAGER_BLOCKS ({MANAGER_BLOCKS})"
        )
        return self.kpb // MANAGER_BLOCKS

    def state_shape(self, num_state_slots: int) -> tuple[int, ...]:
        return (num_state_slots, self.slot_kb, KB, *ROW_SHAPE)

    @staticmethod
    def ngram_shape(
        num_state_slots: int, ngram_width: int = NGRAM_WIDTH
    ) -> tuple[int, ...]:
        """Dedicated recurrent state holding per-slot int32 ``ngram_context``."""
        return (num_state_slots, ngram_width)

    def mtp_shape(self, num_blocks: int) -> tuple[int, ...]:
        """Paged pool for the single MTP QSA layer: main KV, comp K, ring."""
        return (num_blocks, self.nb * self.mtp_mb_per_page, KB, *ROW_SHAPE)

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

    def unified_main_table(
        self, block_tables: torch.Tensor, qsa_idx: int
    ) -> torch.Tensor:
        """``[S, P]`` 512-row manager-block ids in ``unified_pool`` for QSA main KV."""
        bt = block_tables.to(torch.int32)
        return bt * self.mb_per_page + self.main_region(qsa_idx)

    def unified_comp_table(
        self, block_tables: torch.Tensor, qsa_idx: int
    ) -> torch.Tensor:
        """``[S, P * comp_subpages]`` 512-row manager-block ids for QSA compressed K."""
        bt = block_tables.to(torch.int32)
        base = bt * self.mb_per_page + self.comp_region(qsa_idx)
        if self.comp_subpages == 1:
            return base
        offs = torch.arange(self.comp_subpages, dtype=torch.int32, device=bt.device)
        return (base.unsqueeze(-1) + offs).reshape(bt.shape[0], -1)

    def unified_gdn_state_blocks(
        self, slot_blocks: torch.Tensor, gdn_idx: int
    ) -> torch.Tensor:
        """Manager-block ids in ``unified_pool`` for GDN layer ``gdn_idx``.

        ``slot_blocks`` has shape ``[..., P]`` of physical page IDs in
        ``0..num_blocks-1``.
        """
        sb = slot_blocks.to(torch.int32)
        page = sb[..., gdn_idx // self.mb_per_page]
        return page * self.mb_per_page + (gdn_idx % self.mb_per_page)

    def unified_ring_ids(self, slot_blocks: torch.Tensor, qsa_idx: int) -> torch.Tensor:
        """``[..., 1]`` manager-block id in ``unified_pool`` for QSA raw-key ring."""
        sb = slot_blocks.to(torch.int32)
        mb_off = self.n_gdn + qsa_idx
        page = sb[..., mb_off // self.mb_per_page]
        return (page * self.mb_per_page + (mb_off % self.mb_per_page)).unsqueeze(-1)

    def unified_ple_block_ids(self, slot_blocks: torch.Tensor) -> torch.Tensor:
        """Manager-block id in ``unified_pool`` of each slot's PLE region."""
        sb = slot_blocks.to(torch.int32)
        mb_off = self.n_gdn + self.n_qsa
        page = sb[..., mb_off // self.mb_per_page]
        return page * self.mb_per_page + (mb_off % self.mb_per_page)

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
        if self.mtp_main_kv_only:
            main = bt[:, c // self.nb] * self.nb + (c % self.nb)
            ring = torch.zeros((bt.shape[0], 1), dtype=torch.int32, device=bt.device)
            return ring, main, main
        kpb = self.nb * 3
        base = bt[:, c // self.nb] * kpb + (c % self.nb)
        main = base
        comp = base + self.nb
        ring_blocks = (
            state_indices.to(torch.int32) if state_indices is not None else bt[:, 0]
        )
        ring = (ring_blocks * kpb + 2 * self.nb).unsqueeze(1)
        return ring, main, comp

    def unified_mtp_tables(
        self,
        block_tables: torch.Tensor,
        state_indices: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """``(ring_ids, main_table, comp_table)`` of 512-row manager blocks for MTP.

        When ``nb == MANAGER_BLOCKS`` (512 physical rows per rank per page),
        ``mtp_pool`` has ``mtp_mb_per_page`` 512-row manager blocks per logical
        page: ``mtp_main_subpages`` for main KV, ``comp_subpages`` for
        compressed K, and 1 for the raw-key ring.
        """
        if self.nb != MANAGER_BLOCKS:
            raise ValueError(
                f"unified_mtp_tables requires nb == {MANAGER_BLOCKS} "
                f"(512 physical rows per page), got nb={self.nb}"
            )
        bt = block_tables.to(torch.int32)
        stride = self.mtp_mb_per_page
        if self.mtp_main_subpages == 1:
            main = bt * stride
        else:
            main_offs = torch.arange(
                self.mtp_main_subpages, dtype=torch.int32, device=bt.device
            )
            main = ((bt * stride).unsqueeze(-1) + main_offs).reshape(bt.shape[0], -1)
        if self.mtp_main_kv_only:
            ring = torch.zeros((bt.shape[0], 1), dtype=torch.int32, device=bt.device)
            return ring, main, main
        comp_base = bt * stride + self.mtp_main_subpages
        if self.comp_subpages == 1:
            comp = comp_base
        else:
            comp_offs = torch.arange(
                self.comp_subpages, dtype=torch.int32, device=bt.device
            )
            comp = (comp_base.unsqueeze(-1) + comp_offs).reshape(bt.shape[0], -1)
        ring_blocks = (
            state_indices.to(torch.int32) if state_indices is not None else bt[:, 0]
        )
        ring_off = self.mtp_main_subpages + self.comp_subpages
        ring = (ring_blocks * stride + ring_off).unsqueeze(1)
        return ring, main, comp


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
    ngram_pool: torch.Tensor,
    state_indices: torch.Tensor,
    kv_lens: torch.Tensor,
    ckpt_indices: torch.Tensor | None = None,
    slot_read_offsets: torch.Tensor | None = None,
) -> torch.Tensor:
    """Reads ``[max_num_seqs, ngram_width]`` int32 token history from ``ngram_pool``.

    Requests with ``kv_lens == 0`` (fresh prompts) receive zeros regardless of
    stale values in their slot.
    """
    read_slots = _resolve_read_slots(
        state_indices, ckpt_indices, slot_read_offsets
    ).clamp(0, ngram_pool.shape[0] - 1)
    raw_i32 = ngram_pool[read_slots].to(torch.int32)
    has_ctx = (kv_lens.to(torch.int32) > 0).unsqueeze(1)
    return torch.where(has_ctx, raw_i32, torch.zeros_like(raw_i32))


def write_ngram_context(
    ngram_pool: torch.Tensor,
    input_ids: torch.Tensor,
    query_start_loc: torch.Tensor,
    prev_ngram: torch.Tensor,
    state_indices: torch.Tensor,
    ckpt_indices: torch.Tensor | None = None,
) -> torch.Tensor:
    """Updates per-slot ``ngram_context`` in ``ngram_pool`` for the next step.

    When ``ckpt_indices`` is provided (speculative verification with window W),
    writes the 2-token history after prefix length ``t + 1`` into checkpoint slot
    ``ckpt_indices[r, t]`` for each ``t`` in ``0..W-1`` so rollback after partial
    draft rejection restores the exact n-gram context.
    """
    ids = input_ids.to(torch.int32)
    qsl = query_start_loc.to(torch.int32)
    prev = prev_ngram.to(torch.int32)
    w_ng = prev.shape[1]
    assert w_ng == NGRAM_WIDTH, f"Expected ngram_width={NGRAM_WIDTH}, got {w_ng}"
    b_len = ids.shape[0]
    n_slots = ngram_pool.shape[0]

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

    def _scatter_history(
        cur_pool: torch.Tensor,
        slots: torch.Tensor,
        hist: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        safe_slots = torch.where(
            mask,
            slots.to(torch.int32).clamp(0, n_slots - 1),
            torch.zeros_like(slots, dtype=torch.int32),
        )
        new_row = torch.where(
            mask.unsqueeze(1), hist.to(cur_pool.dtype), cur_pool[safe_slots]
        )
        out = cur_pool.clone()
        out[safe_slots] = new_row
        return out

    # Always write final chunk history to the primary state slot.
    final_hist = _history_at_offset(q_lens)
    cur = _scatter_history(ngram_pool, state_indices, final_hist, live)

    # For speculative verification, also write per-step checkpoints to ckpt_indices.
    if ckpt_indices is not None:
        ckpt = ckpt_indices.to(torch.int32)
        window = ckpt.shape[1]
        for t in range(window):
            step_len = torch.full_like(q_lens, t + 1)
            step_mask = live & (q_lens >= (t + 1)) & (ckpt[:, t] > 0)
            step_hist = _history_at_offset(step_len)
            cur = _scatter_history(cur, ckpt[:, t], step_hist, step_mask)

    return cur


def read_ngram_context_unified(
    ngram_pool: torch.Tensor,
    slot_blocks: torch.Tensor,
    kv_lens: torch.Tensor,
    ckpt_blocks: torch.Tensor | None = None,
    slot_read_offsets: torch.Tensor | None = None,
) -> torch.Tensor:
    """Reads ``[max_num_seqs, ngram_width]`` int32 token history from unified pool.

    ``ngram_pool`` has shape ``(num_blocks, 2)`` and is indexed by each slot's
    primary physical block ``slot_blocks[..., 0]``.
    """
    primary_blocks = slot_blocks[..., 0]
    ckpt_primary = ckpt_blocks[..., 0] if ckpt_blocks is not None else None
    return read_ngram_context(
        ngram_pool, primary_blocks, kv_lens, ckpt_primary, slot_read_offsets
    )


def write_ngram_context_unified(
    ngram_pool: torch.Tensor,
    input_ids: torch.Tensor,
    query_start_loc: torch.Tensor,
    prev_ngram: torch.Tensor,
    slot_blocks: torch.Tensor,
    ckpt_blocks: torch.Tensor | None = None,
) -> torch.Tensor:
    """Updates per-slot ``ngram_context`` in unified ``ngram_pool``."""
    primary_blocks = slot_blocks[..., 0]
    ckpt_primary = ckpt_blocks[..., 0] if ckpt_blocks is not None else None
    return write_ngram_context(
        ngram_pool, input_ids, query_start_loc, prev_ngram, primary_blocks, ckpt_primary
    )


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
