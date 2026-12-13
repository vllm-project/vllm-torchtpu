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

# Provenance: copied from src/vllm_torchtpu/models/vllm/qwen4_exp/ple_storage.py at
# 4a4cc20b972cdc4d4ede6d991da5ea863d0c4a08.
#   Owned by models/qwen4_exp from this copy on.
"""PLE storage extensions using the common table and checkpoint shard loader."""

from collections.abc import Callable

import numpy as np
import torch
import torch.nn.functional as F
from vllm.distributed import GroupCoordinator
from vllm.models.qwen4_exp.common.ngram_embedding import Qwen4ExpPLEEmbeddingMethod
from vllm.models.qwen4_exp.common.ple import PLEShardOverlap

from . import envs, plan
from .ops.ple_op import (
    build_decode_op,
    build_raw_lookup_op,
)
from .ple import Qwen4ExpPLETable


def compute_ple_shard_overlap(
    *, checkpoint_start: int, checkpoint_rows: int, tp_start: int, tp_end: int
) -> PLEShardOverlap | None:
    """Overlap of a checkpoint row shard and one TP vocabulary range.

    vLLM 0.33 keeps this as `PLEVocabParallelEmbedding._compute_shard_overlap`;
    the PLE tables here do not derive from that class.
    """
    if checkpoint_start < 0 or checkpoint_rows < 0:
        raise ValueError("checkpoint shard bounds must be non-negative")
    if tp_start < 0 or tp_end < tp_start:
        raise ValueError("invalid TP vocabulary range")
    overlap_start = max(checkpoint_start, tp_start)
    overlap_end = min(checkpoint_start + checkpoint_rows, tp_end)
    if overlap_start >= overlap_end:
        return None
    return PLEShardOverlap(
        source_start=overlap_start - checkpoint_start,
        destination_start=overlap_start - tp_start,
        row_count=overlap_end - overlap_start,
    )


class ResidentPLETable(Qwen4ExpPLETable):
    """Load CPU rows through upstream, then transfer one compact encoded table."""

    weight: torch.nn.Parameter
    table: torch.Tensor

    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
        *,
        embedding_method: Qwen4ExpPLEEmbeddingMethod,
        padding_size: int,
        prefix: str,
        parallel_group: GroupCoordinator | None = None,
    ) -> None:
        if num_embeddings >= 2**31:
            raise ValueError("PLE row indices must fit int32")
        self._loaded_ranges: set[tuple[int, int]] = set()
        self._owned_ranges: list[tuple[int, int]] = []
        self._finalized = False
        self._decode: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] | None = None
        super().__init__(
            num_embeddings,
            embedding_dim,
            embedding_method=embedding_method,
            padding_size=padding_size,
            prefix=prefix,
            parallel_group=parallel_group,
        )
        if self.output_dtype != torch.bfloat16:
            raise ValueError("Compact PLE storage requires BF16 model activations")
        self.register_buffer("table", torch.empty(0, dtype=torch.uint8))
        # This shard's first row, an operand of the lookup (see build_raw_lookup_op).
        self.register_buffer("vocab_start", torch.zeros(1, dtype=torch.int32))
        self._raw_lookup: (
            Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor] | None
        ) = None

    def allocate_embedding_weight(
        self, num_embeddings: int, embedding_dim: int, dtype: torch.dtype
    ) -> torch.Tensor:
        if num_embeddings * embedding_dim // 128 >= 2**31:
            raise ValueError("PLE compact segment indices must fit int32")
        if dtype not in (torch.bfloat16, torch.float8_e4m3fn):
            raise ValueError(
                "Compact PLE storage requires BF16 or FP8 checkpoint weights"
            )
        self.storage_dtype = dtype
        if envs.VLLM_TPU_PLE_FAST_DMA_PREFETCH:
            n_elems = num_embeddings * embedding_dim
            tile_elems = (16 if dtype == torch.bfloat16 else 32) * 128
            pad_elems = (-n_elems) % tile_elems
            if pad_elems:
                buf = torch.empty(n_elems + pad_elems, dtype=dtype, device="cpu")
                buf[n_elems:].zero_()
                return buf[:n_elems].view(num_embeddings, embedding_dim)
        return torch.empty(num_embeddings, embedding_dim, dtype=dtype, device="cpu")

    def _apply(self, fn, recurse=True):
        # The loader owns CPU storage until finalize_weights. A model-wide
        # device move must not copy a second, padded embedding table to HBM.
        weight = self._parameters.pop("weight")
        try:
            return super()._apply(fn, recurse)
        finally:
            self._parameters["weight"] = weight

    def weight_loader(
        self,
        param: torch.Tensor,
        loaded_weight: torch.Tensor,
        checkpoint_start: int | None = None,
    ) -> None:
        if self._finalized:
            raise ValueError("PLE table is already finalized")
        if checkpoint_start is None:
            raise NotImplementedError(
                "PLE table loading requires checkpoint row offsets"
            )
        if loaded_weight.dtype != self.storage_dtype:
            raise ValueError("PLE checkpoint dtype must match its embedding method")
        key = (checkpoint_start, loaded_weight.shape[0])
        if key in self._loaded_ranges:
            raise ValueError("Duplicate PLE checkpoint row range")
        self._copy_checkpoint(param, loaded_weight, checkpoint_start)
        overlap = compute_ple_shard_overlap(
            checkpoint_start=checkpoint_start,
            checkpoint_rows=loaded_weight.shape[0],
            tp_start=self.shard_indices.org_vocab_start_index,
            tp_end=self.shard_indices.org_vocab_end_index,
        )
        if overlap is not None:
            self._owned_ranges.append(
                (
                    overlap.destination_start,
                    overlap.destination_start + overlap.row_count,
                )
            )
        self._loaded_ranges.add(key)

    def _copy_checkpoint(self, param, loaded_weight, checkpoint_start):
        super().weight_loader(param, loaded_weight, checkpoint_start)

    def finalize_weights(self) -> None:
        if self._finalized:
            return
        end = 0
        for start, stop in sorted(self._owned_ranges):
            if start > end:
                raise ValueError("Missing PLE checkpoint rows")
            end = max(end, stop)
        if end != self.shard_indices.num_org_elements:
            raise ValueError("Missing PLE checkpoint rows")
        self.embedding_method.process_weights_after_loading(self)
        self._finish_storage()
        self._decode = build_decode_op()
        self._finalized = True

    def _finish_storage(self) -> None:
        if self.weight.numel() % 128:
            raise ValueError("Compact PLE table must fill 128-element storage segments")
        carrier = torch.int16 if self.storage_dtype == torch.bfloat16 else torch.uint8
        reshaped = self.weight.detach().view(carrier).reshape(-1, 128)
        if envs.VLLM_TPU_PLE_FAST_DMA_PREFETCH:
            tile_rows = 16 if carrier == torch.int16 else 32
            rem_rows = (-reshaped.shape[0]) % tile_rows
            if rem_rows:
                need_bytes = (
                    (reshaped.shape[0] + rem_rows) * 128 * reshaped.element_size()
                )
                if (
                    self.weight.storage_offset() == 0
                    and self.weight.is_contiguous()
                    and self.weight.untyped_storage().nbytes() >= need_bytes
                ):
                    reshaped = torch.empty(
                        0, dtype=carrier, device=self.weight.device
                    ).set_(
                        self.weight.untyped_storage(),
                        0,
                        (reshaped.shape[0] + rem_rows, 128),
                    )
                else:
                    reshaped = F.pad(reshaped, (0, 0, 0, rem_rows))
        self.table = reshaped.to(self.table.device)
        self.weight.data = torch.empty(0, dtype=self.storage_dtype, device="cpu")
        self.vocab_start = torch.tensor(
            [self.shard_indices.org_vocab_start_index],
            dtype=torch.int32,
            device=self.table.device,
        )
        from vllm_torchtpu.models.qwen4_exp.experimental import hixglue as _hxg

        extra_kw: dict[str, int | bool] = {}
        if envs.VLLM_TPU_PLE_SKIP_EMPTY_CHUNKS:
            extra_kw["skip_empty"] = True
        min_rows = _hxg.ple_min_rows(
            int(getattr(envs, "VLLM_TPU_PLE_LOOKUP_CHUNK_MIN_ROWS", 0)),
            envs.VLLM_TPU_PLE_LOOKUP_CHUNK_TOKENS,
            _hxg.rank_of(self),
        )
        if min_rows:
            extra_kw["min_rows"] = min_rows
        if envs.VLLM_TPU_PLE_FAST_DMA_PREFETCH:
            extra_kw["fast_dma"] = True
        self._raw_lookup = build_raw_lookup_op(
            self.shard_indices.num_org_elements,
            self.embedding_dim,
            envs.VLLM_TPU_PLE_LOOKUP_CHUNK_TOKENS,
            envs.VLLM_TPU_PLE_OWNED_GATHER_PCT,
            **extra_kw,
        )

    def lookup_raw(self, ids: torch.Tensor) -> torch.Tensor:
        assert self._finalized and self._raw_lookup is not None
        return self._raw_lookup(self.table, ids, self.vocab_start)

    def decode(self, raw: torch.Tensor) -> torch.Tensor:
        assert self._finalized and self._decode is not None
        if self.storage_dtype == torch.bfloat16:
            scale = raw.new_ones((), dtype=self.output_dtype)
        else:
            scale = self.get_parameter("weight_scale")
        return self._decode(raw, scale)

    def local_rows(self, ids: torch.Tensor) -> torch.Tensor:
        rows = self.decode(self.lookup_raw(ids))
        return rows.reshape(*ids.shape, self.embedding_dim)


class HostPLETable(ResidentPLETable):
    """Keep checkpoint bytes on CPU; the host lookup reads them in place."""

    def _finish_storage(self) -> None:
        # The table stays in the CPU weight; nothing moves to the device.
        pass

    def lookup_host(self, ids: torch.Tensor) -> torch.Tensor:
        assert self._finalized
        indices = ids.numpy().reshape(-1)
        start = self.shard_indices.org_vocab_start_index
        end = self.shard_indices.org_vocab_end_index
        dtype = np.int16 if self.storage_dtype == torch.bfloat16 else np.uint8
        if plan.value("VLLM_TPU_PLE_HOST_FAST_LOOKUP"):
            raw = self._lookup_into_buffer(indices, start, end, dtype)
        else:
            owned = (indices >= start) & (indices < end)
            output = np.empty((indices.size, self.embedding_dim), dtype=dtype)
            table = (
                self.weight.detach()
                .view(torch.int16 if dtype == np.int16 else torch.uint8)
                .numpy()
            )
            self._take_rows(table, indices - start, output)
            output[~owned] = 0
            raw = torch.from_numpy(output)
        if self.storage_dtype != torch.bfloat16:
            raw = raw.view(torch.int8)
        return raw.reshape(*ids.shape[:-1], ids.shape[-1] * self.embedding_dim)

    def _lookup_into_buffer(
        self, indices: np.ndarray, start: int, end: int, dtype
    ) -> torch.Tensor:
        """The same rows, gathered into one of two reused (pinned if possible)
        host buffers, so the step allocates nothing and the device copy can
        start without staging. Two buffers alternate: a step's lookup runs
        only after the previous step's forward, and so its copy, has run."""
        n = indices.size
        bufs = self.__dict__.setdefault("_lookup_bufs", [None, None])
        slot = self.__dict__.get("_lookup_slot", 0)
        self._lookup_slot = slot ^ 1
        buf = bufs[slot]
        if buf is None or buf.shape[0] < n:
            rows = max(n, 2 * (buf.shape[0] if buf is not None else 0))
            carrier = torch.int16 if dtype == np.int16 else torch.uint8
            try:
                buf = torch.empty(
                    (rows, self.embedding_dim), dtype=carrier, pin_memory=True
                )
            except RuntimeError:
                buf = torch.empty((rows, self.embedding_dim), dtype=carrier)
            bufs[slot] = buf
        out_t = buf[:n]
        output = out_t.numpy()
        local = indices - start
        table = self.__dict__.get("_np_table")
        if table is None:
            table = self.weight.detach().view(buf.dtype).numpy()
            self._np_table = table
        self._take_rows(table, local, output)
        stray = (local < 0) | (local >= end - start)
        if stray.any():
            output[stray] = 0
        return out_t

    def _take_rows(
        self, table: np.ndarray, rows: np.ndarray, output: np.ndarray
    ) -> None:
        np.take(table, rows, axis=0, out=output, mode="clip")

    def lookup_raw(self, ids: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError("Host PLE requires the explicit host lookup boundary")

    def close(self) -> None:
        self.weight.data = torch.empty(
            0, dtype=self.storage_dtype, device=self.weight.device
        )
        self._finalized = False
