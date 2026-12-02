# SPDX-License-Identifier: Apache-2.0
"""PLE storage extensions using the common table and checkpoint shard loader."""

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, wait
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from vllm.distributed import GroupCoordinator
from vllm.models.qwen4_exp.common.ngram_embedding import Qwen4ExpPLEEmbeddingMethod
from vllm.models.qwen4_exp.common.ple import compute_ple_shard_overlap

from vllm_torchtpu import envs
from vllm_torchtpu.kernels.qwen4_exp.ple import head_embed_rows_supports, head_window
from vllm_torchtpu.layers.adapter.custom_ops.ple_op import (
    build_decode_op,
    build_head_embed_rows_op,
    build_raw_lookup_op,
)

from .ple import Qwen4ExpPLETable
from .ple_host import SharedPLETable

# VLLM_TPU_PLE_HOST_GATHER_WORKERS: rows each extra gather worker must cover.
_GATHER_ROWS_PER_WORKER = 1 << 14


@dataclass(frozen=True)
class SharedPLEOptions:
    directory: Path
    key: str
    identity: dict[str, object]
    participants: int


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
        self._head_rows: tuple[tuple[int, int], ...] | None = None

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

    def finalize_weights(
        self, head_rows: tuple[tuple[int, int], ...] | None = None
    ) -> None:
        """``head_rows``: the row range each lookup id column hashes into (see
        ``resident_lookup_raw``), which lets a shard gather only its columns."""
        if self._finalized:
            return
        self._head_rows = head_rows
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
        self.table = (
            self.weight.detach().view(carrier).reshape(-1, 128).to(self.table.device)
        )
        self.weight.data = torch.empty(0, dtype=self.storage_dtype, device="cpu")
        self.vocab_start = torch.tensor(
            [self.shard_indices.org_vocab_start_index],
            dtype=torch.int32,
            device=self.table.device,
        )
        self._raw_lookup = build_raw_lookup_op(
            self.shard_indices.num_org_elements,
            self.embedding_dim,
            envs.VLLM_TPU_PLE_LOOKUP_CHUNK_TOKENS,
            envs.VLLM_TPU_PLE_OWNED_GATHER_PCT,
            self._head_rows,
        )

    def lookup_raw(self, ids: torch.Tensor) -> torch.Tensor:
        assert self._finalized and self._raw_lookup is not None
        return self._raw_lookup(self.table, ids, self.vocab_start)

    def bind_hashed_lookup(self, ngram: tuple) -> None:
        """Register ``lookup_raw_hashed`` (``build_raw_lookup_op``'s ``ngram``)."""
        assert self._finalized
        self._hashed_lookup = build_raw_lookup_op(
            self.shard_indices.num_org_elements,
            self.embedding_dim,
            envs.VLLM_TPU_PLE_LOOKUP_CHUNK_TOKENS,
            envs.VLLM_TPU_PLE_OWNED_GATHER_PCT,
            self._head_rows,
            ngram,
        )
        # VLLM_TPU_MK_HEAD_EMBED_ROWS: the head-window lookup of an FP8 table
        # together with the token embedding's rows.
        self._head_embed_rows = (
            build_head_embed_rows_op(
                self.shard_indices.num_org_elements,
                self.embedding_dim,
                self._head_rows,
                ngram,
            )
            if envs.VLLM_TPU_MK_HEAD_EMBED_ROWS
            and self.storage_dtype == torch.float8_e4m3fn
            and head_embed_rows_supports(self.table.shape[0], self.embedding_dim)
            and head_window(self._head_rows, self.shard_indices.num_org_elements)
            is not None
            else None
        )

    @property
    def has_hashed_lookup(self) -> bool:
        return getattr(self, "_hashed_lookup", None) is not None

    @property
    def has_head_embed_rows(self) -> bool:
        return getattr(self, "_head_embed_rows", None) is not None

    def head_embed_rows(
        self,
        embedding: torch.Tensor,
        bounds: tuple[torch.Tensor, ...],
        input_ids: torch.Tensor,
        starts: torch.Tensor,
        context: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """(the token embedding's masked rows of the BF16 shard ``embedding``,
        ``lookup_raw_hashed``) in one op; ``bounds`` are the int32 scalars
        ``get_masked_input_and_mask`` takes after the ids."""
        assert self.has_head_embed_rows
        return self._head_embed_rows(
            self.table,
            embedding,
            input_ids.to(torch.int32),
            starts.to(torch.int32),
            context.to(torch.int32),
            self.vocab_start,
            *bounds,
        )

    def lookup_raw_hashed(
        self, input_ids: torch.Tensor, starts: torch.Tensor, context: torch.Tensor
    ) -> torch.Tensor:
        """``lookup_raw`` of the step's n-gram ids, hashed in the same op: tokens
        from ``starts[-1]`` on get no row."""
        assert self.has_hashed_lookup
        return self._hashed_lookup(
            self.table,
            input_ids.to(torch.int32),
            starts.to(torch.int32),
            context.to(torch.int32),
            self.vocab_start,
        )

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
    """Keep checkpoint bytes on CPU, optionally in one sealed shared mapping."""

    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
        *,
        embedding_method: Qwen4ExpPLEEmbeddingMethod,
        padding_size: int,
        prefix: str,
        parallel_group: GroupCoordinator | None = None,
        shared: SharedPLEOptions | None = None,
    ) -> None:
        self._shared_options = shared
        self._shared_table: SharedPLETable | None = None
        super().__init__(
            num_embeddings,
            embedding_dim,
            embedding_method=embedding_method,
            padding_size=padding_size,
            prefix=prefix,
            parallel_group=parallel_group,
        )

    def allocate_embedding_weight(
        self, num_embeddings: int, embedding_dim: int, dtype: torch.dtype
    ) -> torch.Tensor:
        if dtype not in (torch.bfloat16, torch.float8_e4m3fn):
            raise ValueError(
                "Compact PLE storage requires BF16 or FP8 checkpoint weights"
            )
        self.storage_dtype = dtype
        options = self._shared_options
        if options is None:
            return super().allocate_embedding_weight(
                num_embeddings, embedding_dim, dtype
            )
        prototype = torch.empty((), dtype=dtype, device="cpu")
        self._shared_table = SharedPLETable(
            directory=options.directory,
            key=options.key,
            identity=dict(
                options.identity,
                dtype=str(dtype),
                rows=num_embeddings,
                head_dim=embedding_dim,
                start=self.shard_indices.org_vocab_start_index,
            ),
            nbytes=num_embeddings * embedding_dim * prototype.element_size(),
            participants=options.participants,
        )
        # No per-process staging allocation and no persistent writable view:
        # each loader call borrows the mapping, allowing finish() to seal it.
        return torch.empty(num_embeddings, embedding_dim, dtype=dtype, device="meta")

    def _copy_checkpoint(self, param, loaded_weight, checkpoint_start):
        table = self._shared_table
        if table is None:
            return super()._copy_checkpoint(param, loaded_weight, checkpoint_start)
        if table.is_writer:
            with table.writable_buffer() as buffer:
                destination = torch.frombuffer(
                    buffer, dtype=self.storage_dtype
                ).reshape(self.num_embeddings_per_partition, self.embedding_dim)
                try:
                    super()._copy_checkpoint(
                        destination, loaded_weight, checkpoint_start
                    )
                finally:
                    del destination

    def _finish_storage(self) -> None:
        if self._shared_table is not None:
            scale = (
                None
                if self.storage_dtype == torch.bfloat16
                else float(self.get_parameter("weight_scale").detach().cpu().item())
            )
            self._shared_table.finish(metadata={"scale": scale})

    def lookup_host(self, ids: torch.Tensor) -> torch.Tensor:
        assert self._finalized
        indices = ids.numpy().reshape(-1)
        start = self.shard_indices.org_vocab_start_index
        end = self.shard_indices.org_vocab_end_index
        dtype = np.int16 if self.storage_dtype == torch.bfloat16 else np.uint8
        if envs.VLLM_TPU_PLE_HOST_FAST_LOOKUP:
            raw = self._lookup_into_buffer(indices, start, end, dtype)
        else:
            owned = (indices >= start) & (indices < end)
            output = np.empty((indices.size, self.embedding_dim), dtype=dtype)
            if self._shared_table is None:
                table = (
                    self.weight.detach()
                    .view(torch.int16 if dtype == np.int16 else torch.uint8)
                    .numpy()
                )
                self._take_rows(table, indices - start, output)
            else:
                with self._shared_table.buffer() as buffer:
                    table = np.frombuffer(buffer, dtype=dtype).reshape(
                        -1, self.embedding_dim
                    )
                    self._take_rows(table, indices - start, output)
                    del table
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
        if self._shared_table is None:
            table = self.__dict__.get("_np_table")
            if table is None:
                table = self.weight.detach().view(buf.dtype).numpy()
                self._np_table = table
            self._take_rows(table, local, output)
        else:
            with self._shared_table.buffer() as buffer:
                table = np.frombuffer(buffer, dtype=dtype).reshape(
                    -1, self.embedding_dim
                )
                self._take_rows(table, local, output)
                del table
        stray = (local < 0) | (local >= end - start)
        if stray.any():
            output[stray] = 0
        return out_t

    def _take_rows(
        self, table: np.ndarray, rows: np.ndarray, output: np.ndarray
    ) -> None:
        """``np.take(table, rows, out=output, mode="clip")``, split over up to
        VLLM_TPU_PLE_HOST_GATHER_WORKERS threads (disjoint output ranges) for
        large prefill lookups. Small lookups stay serial."""
        max_workers = envs.VLLM_TPU_PLE_HOST_GATHER_WORKERS
        workers = min(max_workers, rows.size // _GATHER_ROWS_PER_WORKER)
        if workers <= 1:
            np.take(table, rows, axis=0, out=output, mode="clip")
            return
        pool = self.__dict__.get("_gather_pool")
        if pool is None:
            pool = ThreadPoolExecutor(
                max_workers=max_workers, thread_name_prefix="q4exp-ple-gather"
            )
            self._gather_pool = pool
        bounds = np.linspace(0, rows.size, workers + 1, dtype=np.int64)

        def take(index):
            start, end = bounds[index], bounds[index + 1]
            np.take(table, rows[start:end], axis=0, out=output[start:end], mode="clip")

        pending = [pool.submit(take, index) for index in range(workers)]
        try:
            for future in pending:
                future.result()
        finally:
            # Every task finishes before the caller releases a borrowed view.
            wait(pending)

    def lookup_raw(self, ids: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError("Host PLE requires the explicit host lookup boundary")

    def close(self) -> None:
        pool = self.__dict__.pop("_gather_pool", None)
        if pool is not None:
            pool.shutdown(wait=True, cancel_futures=True)
        if self._shared_table is not None:
            self._shared_table.close()
        self.weight.data = torch.empty(
            0, dtype=self.storage_dtype, device=self.weight.device
        )
        self._finalized = False
