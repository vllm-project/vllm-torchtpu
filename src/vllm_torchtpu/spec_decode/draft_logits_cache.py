# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Google LLC
"""Persistent TPU cache for per-request pre-temperature DSpark draft logits."""

from __future__ import annotations

from collections.abc import Collection, Iterable
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

from vllm_torchtpu.layers.core.attention_metadata import stage_h2d_upload
from vllm_torchtpu.utils import effective_max_num_reqs, synchronize_tensors

if TYPE_CHECKING:
    from vllm.v1.spec_decode.metadata import SpecDecodeMetadata

    from vllm_torchtpu.spec_decode.dflash import DraftChunkInputs


@torch.compile(backend="tpu", fullgraph=True, dynamic=False)
def _write_draft_logits_chunk(
    table: torch.Tensor,
    src_rows: torch.Tensor,
    write_mask: torch.Tensor,
    chunk_logits: torch.Tensor,
) -> None:
    """Update `table` rows in-place from `[padded_reqs, K, V]` draft logits.

    Uses a coalesced row gather + masked select instead of `index_copy_`,
    which avoids XLA's slow scatter lowering on TPU (~8x faster at B=48).
    """
    flat_updates = chunk_logits.reshape(-1, table.shape[-1])
    gathered = torch.index_select(flat_updates, 0, src_rows)
    table.copy_(torch.where(write_mask.unsqueeze(-1), gathered, table))


@torch.compile(backend="tpu", fullgraph=True, dynamic=False)
def _gather_draft_logits_rows(
    table: torch.Tensor,
    row_indices: torch.Tensor,
) -> torch.Tensor:
    """Gather `[num_tokens, V]` draft logits from the 2D persistent table."""
    return torch.index_select(table, 0, row_indices)


class DraftLogitsCache:
    """Fixed-shape TPU table caching pre-temperature draft logits across steps.

    Layout is 2D `[capacity * K + 1, vocab_size]` so both writes and gathers
    index rows natively without any table-sized XLA layout reshape:
    - rows `0 .. capacity * K - 1`: `K` draft positions per request slot;
    - row `capacity * K` (`sink_row`): immutable zero row for missing/greedy
      verification rows (`has_draft_logits=False`).
    """

    @staticmethod
    def is_enabled(spec_config: Any) -> bool:
        """True when speculative decoding caches per-step draft logits."""
        return (
            spec_config is not None
            and spec_config.method == "dspark"
            and spec_config.draft_sample_method == "probabilistic"
        )

    @classmethod
    def estimate_hbm_reserve_bytes(cls, vllm_config: Any) -> int:
        """Estimate post-profile HBM needed by this cache and draft Gumbel noise.

        Uses the same `MIN_NUM_SEQS` floor as `TPUModelRunner.max_num_reqs` so
        the KV budget matches the actual table and per-step noise shapes.
        """
        spec = vllm_config.speculative_config
        if not cls.is_enabled(spec):
            return 0
        capacity = effective_max_num_reqs(vllm_config.scheduler_config.max_num_seqs)
        k = int(spec.num_speculative_tokens)
        vocab_size = int(vllm_config.model_config.get_vocab_size())
        dtype_bytes = vllm_config.model_config.dtype.itemsize
        table_bytes = (capacity * k + 1) * vocab_size * dtype_bytes
        noise_bytes = capacity * k * vocab_size * 4
        return int(table_bytes + noise_bytes)

    def __init__(self, runner: Any, num_spec_tokens: int) -> None:
        self.runner = runner
        self.k = num_spec_tokens
        self._slot_map: dict[str, int] = {}
        self._table: torch.Tensor | None = None

    @property
    def capacity(self) -> int:
        return self.runner.max_num_reqs

    @property
    def sink_row(self) -> int:
        return self.capacity * self.k

    @property
    def table_rows(self) -> int:
        return self.capacity * self.k + 1

    def ensure_allocated(self) -> torch.Tensor:
        if self._table is None:
            runner = self.runner
            self._table = torch.zeros(
                (self.table_rows, runner.vocab_size),
                dtype=runner._hidden_states_dtype,
                device=runner.device,
            )
        return self._table

    def clear(self) -> None:
        self._slot_map.clear()

    def drop(self, req_ids: Iterable[str]) -> None:
        if not self._slot_map:
            return
        for req_id in req_ids:
            self._slot_map.pop(req_id, None)

    def prune_missing(self, live_req_ids: Collection[str]) -> None:
        if not self._slot_map:
            return
        stale = [rid for rid in self._slot_map if rid not in live_req_ids]
        self.drop(stale)

    def store_chunks(
        self,
        chunks: list[DraftChunkInputs],
        draft_logits_chunks: list[torch.Tensor | None],
        discard_req_indices: list[int],
        *,
        keep_existing_only: bool = False,
    ) -> None:
        """Update live request slots in-place from proposed draft chunks.

        Requests in the current batch that were drafted greedily or discarded
        have any stale entries dropped. Paused live requests not in this batch
        keep their existing slots untouched with zero copying.
        """
        runner = self.runner
        req_ids = runner.input_batch.req_ids
        all_batch_ids = {
            req_ids[chunk.start_index + r]
            for chunk in chunks
            for r in range(chunk.num_reqs)
            if req_ids[chunk.start_index + r] is not None
        }
        live_requests = runner.requests
        self._slot_map = {
            rid: slot
            for rid, slot in self._slot_map.items()
            if rid not in all_batch_ids and rid in live_requests
        }
        if keep_existing_only:
            return

        discard_set = set(discard_req_indices)
        proposed_rows: list[tuple[str, int, int]] = []
        for chunk_idx, chunk in enumerate(chunks):
            for row_idx in range(chunk.num_reqs):
                batch_idx = chunk.start_index + row_idx
                if batch_idx in discard_set:
                    continue
                req_id = req_ids[batch_idx]
                if req_id is not None:
                    proposed_rows.append((req_id, chunk_idx, row_idx))
        if not proposed_rows:
            return

        used_slots = set(self._slot_map.values())
        free_slots = [s for s in range(self.capacity) if s not in used_slots]
        assert len(free_slots) >= len(proposed_rows), (
            f"Draft logits cache overflow: {len(self._slot_map)} surviving + "
            f"{len(proposed_rows)} proposed > capacity {self.capacity}"
        )

        per_chunk: list[list[tuple[int, int]]] = [[] for _ in range(len(chunks))]
        for (req_id, chunk_idx, row_idx), slot in zip(proposed_rows, free_slots):
            self._slot_map[req_id] = slot
            per_chunk[chunk_idx].append((row_idx, slot))

        table = self.ensure_allocated()
        k = self.k
        table_rows = self.table_rows
        for chunk_logits, assignments in zip(draft_logits_chunks, per_chunk):
            if chunk_logits is None or not assignments:
                continue
            src_rows = np.zeros(table_rows, dtype=np.int32)
            write_mask = np.zeros(table_rows, dtype=np.bool_)
            for row_idx, slot in assignments:
                src_rows[slot * k : (slot + 1) * k] = np.arange(
                    row_idx * k, (row_idx + 1) * k, dtype=np.int32
                )
                write_mask[slot * k : (slot + 1) * k] = True
            src_rows_tpu = stage_h2d_upload(runner, torch.from_numpy(src_rows))
            write_mask_tpu = stage_h2d_upload(runner, torch.from_numpy(write_mask))
            _write_draft_logits_chunk(table, src_rows_tpu, write_mask_tpu, chunk_logits)

    def gather_chunk(
        self,
        md: SpecDecodeMetadata,
        cur_start_idx: int,
        cur_end_idx: int,
        num_tokens: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Gather cached draft logits aligned to `target_logits` for one chunk.

        Always returns `[num_tokens, V]` and `[num_tokens]` (using the immutable
        zero sink row with `has_draft_logits=False` when a request has no cached
        entry) so verification dispatches one precompiled graph shape.
        """
        runner = self.runner
        table = self.ensure_allocated()
        k = self.k
        row_indices = np.full(num_tokens, self.sink_row, dtype=np.int32)
        has_logits = np.zeros(num_tokens, dtype=np.bool_)
        if self._slot_map:
            req_ids = runner.input_batch.req_ids
            num_reqs = cur_end_idx - cur_start_idx
            draft_lengths = md.draft_lengths_cpu[:num_reqs]
            cursor = 0
            for local_idx in range(num_reqs):
                length = int(draft_lengths[local_idx])
                if length <= 0:
                    continue
                req_id = req_ids[cur_start_idx + local_idx]
                slot = self._slot_map.pop(req_id, None) if req_id is not None else None
                if slot is not None:
                    base = slot * k
                    usable = min(length, k)
                    row_indices[cursor : cursor + usable] = np.arange(
                        base, base + usable, dtype=np.int32
                    )
                    has_logits[cursor : cursor + usable] = True
                cursor += length
        row_indices_tpu = stage_h2d_upload(runner, torch.from_numpy(row_indices))
        has_logits_tpu = stage_h2d_upload(runner, torch.from_numpy(has_logits))
        gathered = _gather_draft_logits_rows(table, row_indices_tpu)
        return gathered, has_logits_tpu

    def precompile_write(self, draft_logits: torch.Tensor) -> None:
        table = self.ensure_allocated()
        src_rows = torch.zeros(
            (self.table_rows,),
            dtype=torch.int32,
            device=self.runner.device,
        )
        write_mask = torch.zeros(
            (self.table_rows,),
            dtype=torch.bool,
            device=self.runner.device,
        )
        _write_draft_logits_chunk(table, src_rows, write_mask, draft_logits)
        synchronize_tensors(table, wait=True)

    def precompile_gather(self, num_tokens: int) -> tuple[torch.Tensor, torch.Tensor]:
        table = self.ensure_allocated()
        row_indices = torch.full(
            (num_tokens,), self.sink_row, dtype=torch.int32, device=self.runner.device
        )
        gathered = _gather_draft_logits_rows(table, row_indices)
        has_logits = torch.zeros(
            num_tokens, dtype=torch.bool, device=self.runner.device
        )
        synchronize_tensors(gathered, wait=True)
        return gathered, has_logits
