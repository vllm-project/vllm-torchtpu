"""Upstream Engram hashing, request history and TPU embedding lookup.

Shared by the v1 and v2 DeepSeek V4.1 implementations. Each implementation
subclasses ``NgramHashState`` to bind its own slot-cache write op and, when
its SWA cache module differs, the cache lifetime in ``ensure_cache``.
"""

import functools
import mmap
import tempfile
from collections.abc import Callable
from contextlib import ExitStack
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, NamedTuple, cast

import jax
import numpy as np
import torch
from vllm.config import get_current_vllm_config_or_none
from vllm.models.deepseek_v41.common import engram as upstream
from vllm.models.deepseek_v41.common.mm_preprocess import (
    IMAGE_SENTINEL_BASE_ID,
    image_sentinel_mask,
)

from vllm_torchtpu import envs
from vllm_torchtpu.compilation.direct_call import DirectCompiled
from vllm_torchtpu.kernels import row_pair_gather
from vllm_torchtpu.kernels.deepseek_v41 import engram_rows
from vllm_torchtpu.kernels.engram_hash import engram_hash, engram_prep, hash_tables
from vllm_torchtpu.layers.adapter import token_padding
from vllm_torchtpu.layers.adapter.custom_ops.packed_suffix_op import packed_suffix
from vllm_torchtpu.layers.adapter.upstream_bindings import (
    bind_device_ops,
    device_hooks,
)
from vllm_torchtpu.layers.core import table_lookup
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.model_loader_patches import register_row_slice

from ..config import engram_cpu_offload
from .host_exchange import start_exchange_rows
from .host_gather import PairedRowGather, gather_weight_scale

if TYPE_CHECKING:
    from .host_transfer import PreparedEngramUpload

logger = init_logger(__name__)


class NgramHashState(upstream.NgramHashState):
    """Keep upstream tokenizer/layout/cache lifetime; replace Triton hashing."""

    def write_cache(
        self,
        cache: torch.Tensor,
        slots: torch.Tensor,
        values: torch.Tensor,
        valid: torch.Tensor,
    ) -> None:
        """Write mapped token ids into the slot cache; bound per implementation."""
        raise NotImplementedError

    def write_token_ids(
        self,
        cache: torch.Tensor,
        slots: torch.Tensor,
        input_ids: torch.Tensor,
        dead_mask: torch.Tensor | None,
    ) -> None:
        """Map ``input_ids`` and write them at int32 ``slots`` (-1: skip).

        A None ``dead_mask`` means image-sentinel ids, derived in the write.
        """
        raise NotImplementedError

    def ensure_cache(self) -> bool:
        if torch.compiler.is_compiling():
            # The outer CausalLM initializes the cache before tracing.
            # Layer views inside the graph are temporary Python tensor objects;
            # comparing their weakrefs must not reset persistent token history.
            return (
                self._cache is not None
                if self.use_slot_cache
                else self.swa_cache_module.kv_cache.numel() > 0
            )
        kv_cache = self.swa_cache_module.kv_cache
        if self.use_slot_cache and kv_cache.numel():
            # Hybrid allocation can grow the physical SWA page beyond the
            # block size copied at model construction. Match the bound view
            # used by slot_mapping and block_table before upstream sizes its
            # generated-token history cache.
            block_size = kv_cache.shape[1]
            if self.block_size != block_size:
                self.block_size = block_size
                self._kv_cache_ref = None
        return super().ensure_cache()

    def forward(
        self,
        input_ids,
        positions,
        query_start_loc,
        dead_mask,
        lookback_token_ids,
        lookback_dead_mask,
        slot_mapping,
        block_table,
    ):
        count = input_ids.numel()
        layers, ngram = self.multipliers.shape
        if count == 0:
            return input_ids.new_empty(
                (0, layers, (ngram - 1) * self.primes.shape[-1]), dtype=torch.int32
            )
        if slot_mapping is not None:
            slot_mapping = slot_mapping[:count]
        # None masks: derive them from the ids where each is consumed, so no
        # shared mask program runs ahead of this call (fused hash only).
        masks_from_ids = dead_mask is None
        if masks_from_ids != (lookback_dead_mask is None) or (
            masks_from_ids and not self.fuses_dead_masks(input_ids)
        ):
            raise ValueError("Engram dead masks may be omitted only together, fused")
        if self.use_slot_cache:
            assert self._cache is not None and slot_mapping is not None
            if (
                envs.TPU_DEEPSEEK_V41_ENGRAM_INT32_SLOT_WRITE
                and input_ids.device.type != "cpu"
            ):
                self.write_token_ids(self._cache, slot_mapping, input_ids, dead_mask)
            else:
                mapped = self.token_map[input_ids.long()].masked_fill(
                    image_sentinel_mask(input_ids) if masks_from_ids else dead_mask,
                    upstream.DEAD_ID,
                )
                valid = slot_mapping >= 0
                self.write_cache(self._cache, slot_mapping, mapped, valid)

        def fallback(past, reqs, window):
            if not self.use_slot_cache:
                return torch.full_like(window, self.pad_id)
            assert self._cache is not None
            logical = past.clamp(
                min=0, max=block_table.shape[1] * self.block_size - 1
            ).long()
            blocks = block_table[reqs, logical // self.block_size].long()
            slots = (blocks * self.block_size + logical % self.block_size).clamp(
                min=0, max=self._cache.numel() - 1
            )
            return self._cache[slots]

        if self.uses_fused_hash(input_ids):
            return self._fused_hash(
                input_ids,
                positions,
                query_start_loc,
                dead_mask,
                lookback_token_ids,
                lookback_dead_mask,
                block_table,
            )
        tables = (self.token_map, self.multipliers, self.primes, self.offsets)
        return self._hash(
            tables,
            input_ids,
            positions,
            query_start_loc,
            dead_mask,
            lookback_token_ids,
            lookback_dead_mask,
            fallback,
        )

    def uses_fused_hash(self, input_ids: torch.Tensor) -> bool:
        return (
            envs.TPU_DEEPSEEK_V41_ENGRAM_FUSED_HASH and input_ids.device.type != "cpu"
        )

    def fuses_dead_masks(self, input_ids: torch.Tensor) -> bool:
        """Whether ``forward`` takes None dead masks (ENGRAM_MASKS_IN_HASH)."""
        return envs.TPU_DEEPSEEK_V41_ENGRAM_MASKS_IN_HASH and self.uses_fused_hash(
            input_ids
        )

    def _fused_hash_tables(self) -> tuple[int, tuple[torch.Tensor, ...]]:
        """(pad id, device limbs/primes/offsets), built once."""
        fused = getattr(self, "_fused_tables", None)
        if fused is None:
            pad_id = int(self.pad_id)
            token_map, multipliers, primes, offsets = (
                np.asarray(t.to("cpu"), dtype=np.int64)
                for t in (self.token_map, self.multipliers, self.primes, self.offsets)
            )
            limbs, primes, offsets = hash_tables(
                token_map, multipliers, primes, offsets, pad_id
            )
            device = self.token_map.device
            tables = tuple(
                torch.from_numpy(t).to(device) for t in (limbs, primes, offsets)
            )
            fused = self._fused_tables = (pad_id, tables)
        return fused

    def fused_prep(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        query_start_loc: torch.Tensor,
        lookback_token_ids: torch.Tensor,
        block_tables: torch.Tensor,
        num_reqs: int,
        rows_per_page: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Slot write and hash of a decode step in one op call: (hashes, keep).

        Equals ``forward`` with the slots of the v2 ``engram_cache_slots``,
        dead masks derived from the ids (ENGRAM_MASKS_IN_HASH) and the int32
        slot write, plus ``~image_sentinel_mask(input_ids)``. One op call
        instead of five separately dispatched programs.
        """
        args = self._fused_prep_args(
            input_ids,
            positions,
            query_start_loc,
            lookback_token_ids,
            block_tables,
            num_reqs,
            rows_per_page,
        )
        if torch.compiler.is_compiling():
            # Traced into a compiled stage: the stage is the program.
            cache, hashes, keep = _fused_prep_op()(*args)
            self._cache.copy_(cache)
            return hashes, keep
        return _fused_prep_program(embed=False)(*args)

    def fused_prep_and_embed(
        self, embedding: torch.Tensor, *prep_args
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """``fused_prep(*prep_args)`` and the rows of ``embedding`` at its
        input ids (the step's token embeddings), from one compiled program."""
        assert not torch.compiler.is_compiling()
        args = self._fused_prep_args(*prep_args)
        return _fused_prep_program(embed=True)(embedding, *args)

    def _fused_prep_args(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        query_start_loc: torch.Tensor,
        lookback_token_ids: torch.Tensor,
        block_tables: torch.Tensor,
        num_reqs: int,
        rows_per_page: int,
    ) -> tuple:
        assert self.use_slot_cache and self._cache is not None
        assert self._cache.numel() < 2**31 and rows_per_page == self.block_size
        pad_id, tables = self._fused_hash_tables()
        args = (
            self.token_map,
            *tables,
            self._cache,
            input_ids,
            positions,
            query_start_loc,
            lookback_token_ids,
            block_tables,
            num_reqs,
            self.lookback_depth,
            self.block_size,
            pad_id,
            upstream.DEAD_ID,
            IMAGE_SENTINEL_BASE_ID,
            bool(envs.TPU_DEEPSEEK_V41_ENGRAM_TILE_SCATTER),
            bool(envs.TPU_DEEPSEEK_V41_ENGRAM_PREP_KERNEL),
        )
        return args

    def _fused_hash(
        self,
        input_ids,
        positions,
        query_start_loc,
        dead_mask,
        lookback_token_ids,
        lookback_dead_mask,
        block_table,
    ):
        """``_hash`` as one fused program (kernels/engram_hash.py)."""
        pad_id, tables = self._fused_hash_tables()
        use_cache = bool(self.use_slot_cache)
        if use_cache:
            assert self._cache is not None and block_table is not None
            cache, table, block_size = self._cache, block_table, self.block_size
        else:
            # Unused operands; the static use_cache drops their reads.
            cache, table, block_size = input_ids, lookback_token_ids, 1
        input_ids, lookback_token_ids = input_ids.int(), lookback_token_ids.int()
        sentinel = -1
        if dead_mask is None:
            # The op derives both masks from the ids; the mask operands are unread.
            sentinel = IMAGE_SENTINEL_BASE_ID
            dead_mask, lookback_dead_mask = input_ids, lookback_token_ids
        return _fused_hash_op()(
            self.token_map,
            *tables,
            input_ids,
            positions.int(),
            query_start_loc.int(),
            dead_mask,
            lookback_token_ids,
            lookback_dead_mask,
            cache,
            table.int(),
            self.lookback_depth,
            block_size,
            pad_id,
            upstream.DEAD_ID,
            use_cache,
            sentinel,
        )

    def hash_on_host(
        self,
        input_ids,
        positions,
        query_start_loc,
        dead_mask,
        lookback_token_ids,
        lookback_dead_mask,
    ):
        """``forward`` on CPU tensors, for steps whose tokens are all prompt.

        Every n-gram source of a real prompt row is then either in the chunk
        or in ``lookback_token_ids`` (the runner fills it from the prompt), so
        the generated-token slot cache is never consulted and is not written:
        prompt history is always re-supplied by lookback, and decode steps
        (which do need the cache) keep the device path. Padded rows read
        ``pad_id`` here instead of an arbitrary cache slot; their outputs are
        never consumed. Integer math, so hashes equal the device path's.
        """
        count = input_ids.numel()
        layers, ngram = self.multipliers.shape
        if count == 0:
            return input_ids.new_empty(
                (0, layers, (ngram - 1) * self.primes.shape[-1]), dtype=torch.int32
            )
        tables = getattr(self, "_host_tables", None)
        if tables is None:
            tables = tuple(
                np.asarray(t.to("cpu"), dtype=np.int64)
                for t in (self.token_map, self.multipliers, self.primes, self.offsets)
            )
            self._host_tables = tables
        token_map_np, mult_np, primes_np, offsets_np = tables
        ids_np = np.asarray(input_ids, dtype=np.int64)
        pos_np = np.asarray(positions, dtype=np.int64)
        qsl_np = np.asarray(query_start_loc, dtype=np.int64)
        dead_np = np.asarray(dead_mask, dtype=np.bool_)
        lb_np = np.asarray(lookback_token_ids, dtype=np.int64)
        lb_dead_np = np.asarray(lookback_dead_mask, dtype=np.bool_)
        rows = np.arange(count, dtype=np.int64)
        reqs = np.minimum(
            np.searchsorted(qsl_np[1:], rows, side="right"),
            lb_np.shape[0] - 1,
        )
        starts = np.minimum(qsl_np[reqs], count - 1)
        chunk_positions = pos_np[starts]
        shifts = np.arange(ngram, dtype=np.int64)
        past = pos_np[:, None] - shifts
        in_chunk = past >= chunk_positions[:, None]
        indices = np.maximum(rows[:, None] - shifts, 0)
        mapped_batch = token_map_np[ids_np].copy()
        mapped_batch[dead_np] = upstream.DEAD_ID
        batch = mapped_batch[indices]
        cols = chunk_positions[:, None] - 1 - past
        in_window = (~in_chunk) & (cols >= 0) & (cols < self.lookback_depth)
        cols_clamped = np.clip(cols, 0, self.lookback_depth - 1)
        reqs_col = reqs[:, None]
        window_ids = lb_np[reqs_col, cols_clamped]
        known = in_window & (window_ids >= 0)
        mapped_lb = token_map_np[np.maximum(lb_np, 0)].copy()
        mapped_lb[lb_dead_np] = upstream.DEAD_ID
        window = mapped_lb[reqs_col, cols_clamped]
        source = np.where(in_chunk, batch, np.where(known, window, int(self.pad_id)))
        blocked = np.cumsum((past < 0) | (source == upstream.DEAD_ID), axis=1) > 0
        source = np.where(blocked, int(self.pad_id), source)
        terms = source[:, None, :] * mult_np[None, :, :]
        rolled = np.bitwise_xor.accumulate(terms, axis=2)[:, :, 1:]
        hashed = (rolled[:, :, :, None] % primes_np[None, :, :, :]).reshape(
            count, layers, -1
        ) + offsets_np[None, :, :]
        return torch.from_numpy(np.ascontiguousarray(hashed, dtype=np.int32))

    def _hash(
        self,
        tables,
        input_ids,
        positions,
        query_start_loc,
        dead_mask,
        lookback_token_ids,
        lookback_dead_mask,
        fallback,
    ):
        token_map, multipliers, primes, offsets = tables
        count = input_ids.numel()
        _, ngram = multipliers.shape
        dev = input_ids.device
        rows = torch.arange(count, device=dev)
        reqs = table_lookup.bucketize_right(rows, query_start_loc[1:]).clamp(
            max=lookback_token_ids.shape[0] - 1
        )
        starts = table_lookup.take(query_start_loc, reqs).long().clamp(max=count - 1)
        chunk_positions = positions[starts]
        shifts = torch.arange(ngram, device=dev)
        past = positions[:, None] - shifts
        in_chunk = past >= chunk_positions[:, None]
        indices = (rows[:, None] - shifts).clamp(min=0)
        mapped_batch = token_map[input_ids.long()].masked_fill(
            dead_mask, upstream.DEAD_ID
        )
        batch = mapped_batch[indices]
        cols = chunk_positions[:, None] - 1 - past
        in_window = ~in_chunk & (cols >= 0) & (cols < self.lookback_depth)
        cols = cols.clamp(min=0, max=self.lookback_depth - 1).long()
        reqs_col = reqs[:, None]
        window_ids = lookback_token_ids[reqs_col, cols]
        known = in_window & (window_ids >= 0)
        mapped_lookback = token_map[lookback_token_ids.clamp(min=0).long()].masked_fill(
            lookback_dead_mask, upstream.DEAD_ID
        )
        window = mapped_lookback[reqs_col, cols]
        if self.lookback_depth >= ngram - 1:
            # The fallback is read only where ~in_chunk: then past is
            # chunk_position - 1 - cols with cols < ngram - 1 <= lookback_depth,
            # so every row reads one of its request's lookback_depth slots.
            # Read those [requests, lookback_depth] slots once instead of one
            # per (token, shift); rows that discard the fallback differ only
            # in the discarded value.
            num_reqs = lookback_token_ids.shape[0]
            req_ids = torch.arange(num_reqs, device=dev)
            # Request r's first row; a slice, not a per-request gather.
            first = query_start_loc[:num_reqs]
            req_past = positions[first.long().clamp(max=count - 1)][:, None] - (
                1 + torch.arange(self.lookback_depth, device=dev)
            )
            table = fallback(req_past, req_ids[:, None], req_past.to(window.dtype))
            missing = table[reqs_col, cols]
        else:
            missing = fallback(past, reqs_col, window)
        source = torch.where(
            in_chunk, batch, torch.where(known, window, missing)
        ).long()
        blocked = ((past < 0) | (source == upstream.DEAD_ID)).cumsum(dim=1) > 0
        source = source.masked_fill(blocked, self.pad_id)
        terms = source[:, None, :] * multipliers[None, :, :]
        rolling = terms[:, :, 0]
        rolling_steps = []
        for shift in range(1, ngram):
            rolling = rolling ^ terms[:, :, shift]
            rolling_steps.append(rolling)
        rolled = torch.stack(rolling_steps, dim=2)
        hashed = (rolled[:, :, :, None] % primes[None, :, :, :]).flatten(2) + offsets[
            None, :, :
        ]
        return hashed.to(torch.int32)


_FUSED_HASH_OP = None


def _fused_hash_op():
    """Torch op for ``engram_hash``: 12 arrays, then 6 static arguments."""
    global _FUSED_HASH_OP
    if _FUSED_HASH_OP is None:
        from jax.sharding import PartitionSpec as P
        from torch_tpu._internal import pallas

        from vllm_torchtpu.models.vllm.vllm_model_wrapper_context import (
            get_pallas_op_mesh,
        )

        # jax_op requires every argument named and annotated.
        def call(
            token_map: jax.Array,
            limbs: jax.Array,
            primes: jax.Array,
            offsets: jax.Array,
            input_ids: jax.Array,
            positions: jax.Array,
            query_start_loc: jax.Array,
            dead_mask: jax.Array,
            lookback_token_ids: jax.Array,
            lookback_dead_mask: jax.Array,
            cache: jax.Array,
            block_table: jax.Array,
            lookback_depth: int,
            block_size: int,
            pad_id: int,
            dead_id: int,
            use_cache: bool,
            sentinel: int,
        ) -> jax.Array:
            return engram_hash(
                token_map,
                limbs,
                primes,
                offsets,
                input_ids,
                positions,
                query_start_loc,
                dead_mask,
                lookback_token_ids,
                lookback_dead_mask,
                cache,
                block_table,
                lookback_depth=lookback_depth,
                block_size=block_size,
                pad_id=pad_id,
                dead_id=dead_id,
                use_cache=use_cache,
                sentinel=None if sentinel < 0 else sentinel,
            )

        op = pallas.jax_op(
            "pallas::dsv41_engram_fused_hash",
            call,
            mesh=get_pallas_op_mesh(),
            input_partition_specs=cast(
                tuple[tuple[str, ...], ...], (P(),) * 12 + (None,) * 6
            ),
        )
        op.register_fake(
            lambda token_map,
            limbs,
            primes,
            offsets,
            input_ids,
            *_: input_ids.new_empty(
                (input_ids.shape[0], limbs.shape[0], offsets.shape[1]),
                dtype=torch.int32,
            )
        )
        _FUSED_HASH_OP = op
    return _FUSED_HASH_OP


_GATE_OPS: dict[bool, Any] = {}


def initialize_engram_gate() -> None:
    """Register the ``engram_gate`` ops (unmasked, masked) outside any trace;
    models with Engram layers call this at init."""
    if _GATE_OPS:
        return
    from jax.sharding import PartitionSpec as P
    from torch_tpu._internal import pallas

    from vllm_torchtpu.kernels.deepseek_v41.engram_gate import engram_gate
    from vllm_torchtpu.models.vllm.vllm_model_wrapper_context import (
        get_pallas_op_mesh,
    )

    # jax_op requires every argument named and annotated.
    def gate(
        hidden: jax.Array,
        kv: jax.Array,
        q_weight: jax.Array,
        k_weight: jax.Array,
        eps: float,
        clamp: float,
    ) -> jax.Array:
        return engram_gate(hidden, kv, q_weight, k_weight, eps=eps, clamp=clamp)

    def masked_gate(
        hidden: jax.Array,
        kv: jax.Array,
        q_weight: jax.Array,
        k_weight: jax.Array,
        token_mask: jax.Array,
        eps: float,
        clamp: float,
    ) -> jax.Array:
        return engram_gate(
            hidden, kv, q_weight, k_weight, token_mask, eps=eps, clamp=clamp
        )

    for masked, fn in ((False, gate), (True, masked_gate)):
        arrays = 5 if masked else 4
        op = pallas.jax_op(
            "pallas::dsv41_engram_gate" + ("_masked" if masked else ""),
            fn,
            mesh=get_pallas_op_mesh(),
            input_partition_specs=cast(
                tuple[tuple[str, ...], ...], (P(),) * arrays + (None,) * 2
            ),
        )
        op.register_fake(lambda hidden, *_: torch.empty_like(hidden))
        _GATE_OPS[masked] = op
    # Registered here, outside any trace, with the gate ops.
    _staged_rows_op()


_STAGED_ROWS_OP = None


def _staged_rows_op():
    """Torch op for ``engram_rows.staged_rows``: the staged words, 3 statics."""
    global _STAGED_ROWS_OP
    if _STAGED_ROWS_OP is None:
        from jax.sharding import PartitionSpec as P
        from torch_tpu._internal import pallas

        from vllm_torchtpu.kernels.deepseek_v41.engram_rows import staged_rows
        from vllm_torchtpu.models.vllm.vllm_model_wrapper_context import (
            get_pallas_op_mesh,
        )

        # jax_op requires every argument named and annotated.
        def rows(words: jax.Array, cols: int, dim: int, block: int) -> jax.Array:
            return staged_rows(words, cols=cols, dim=dim, block=block)

        op = pallas.jax_op(
            "pallas::dsv41_engram_staged_rows",
            rows,
            mesh=get_pallas_op_mesh(),
            input_partition_specs=cast(
                tuple[tuple[str, ...], ...], (P(),) + (None,) * 3
            ),
        )
        op.register_fake(
            lambda words, cols, dim, block: words.new_empty(
                (words.shape[0], cols * dim), dtype=torch.bfloat16
            )
        )
        _STAGED_ROWS_OP = op
    return _STAGED_ROWS_OP


_FUSED_PREP_OP = None


def _fused_prep_op():
    """Torch op for ``engram_prep``: 10 arrays (the cache donated), 8 statics."""
    global _FUSED_PREP_OP
    if _FUSED_PREP_OP is None:
        from jax.sharding import PartitionSpec as P
        from torch_tpu._internal import pallas

        from vllm_torchtpu.models.vllm.vllm_model_wrapper_context import (
            get_pallas_op_mesh,
            get_vllm_model_wrapper_context,
        )

        mesh = get_vllm_model_wrapper_context().mesh

        def call(
            token_map: jax.Array,
            limbs: jax.Array,
            primes: jax.Array,
            offsets: jax.Array,
            cache: jax.Array,
            input_ids: jax.Array,
            positions: jax.Array,
            query_start_loc: jax.Array,
            lookback_token_ids: jax.Array,
            block_tables: jax.Array,
            num_reqs: int,
            lookback_depth: int,
            block_size: int,
            pad_id: int,
            dead_id: int,
            sentinel: int,
            tiles: bool,
            kernel: bool,
        ) -> tuple[jax.Array, jax.Array, jax.Array]:
            prep = functools.partial(
                engram_prep,
                num_reqs=num_reqs,
                lookback_depth=lookback_depth,
                block_size=block_size,
                pad_id=pad_id,
                dead_id=dead_id,
                sentinel=sentinel,
                tiles=tiles,
                kernel=kernel,
            )
            # The tile scatter is a Pallas call: manual partitioning, one
            # replica per device.
            return jax.shard_map(
                prep,
                mesh=mesh,
                in_specs=(P(),) * 10,
                out_specs=(P(), P(), P()),
                check_vma=False,
            )(
                token_map,
                limbs,
                primes,
                offsets,
                cache,
                input_ids,
                positions,
                query_start_loc,
                lookback_token_ids,
                block_tables,
            )

        op = pallas.jax_op(
            "pallas::dsv41_engram_fused_prep",
            call,
            donate_argnums=(4,),
            mesh=get_pallas_op_mesh(),
            input_partition_specs=cast(
                tuple[tuple[str, ...], ...], (P(),) * 10 + (None,) * 8
            ),
        )
        op.register_fake(
            lambda token_map, limbs, primes, offsets, cache, input_ids, *_: (
                torch.empty_like(cache),
                input_ids.new_empty(
                    (input_ids.shape[0], limbs.shape[0], offsets.shape[1]),
                    dtype=torch.int32,
                ),
                torch.empty_like(input_ids, dtype=torch.bool),
            )
        )
        _FUSED_PREP_OP = op
    return _FUSED_PREP_OP


_ROW_PAIR_GATHER_OP = None


def _row_pair_gather_op():
    """Torch op for ``row_pair_gather.gather_rows`` (embedding rows by DMA), or
    None when TPU_DEEPSEEK_V41_EMBED_ROW_DMA is off."""
    global _ROW_PAIR_GATHER_OP
    if _ROW_PAIR_GATHER_OP is None and envs.TPU_DEEPSEEK_V41_EMBED_ROW_DMA:
        from jax.sharding import PartitionSpec as P
        from torch_tpu._internal import pallas

        from vllm_torchtpu.models.vllm.vllm_model_wrapper_context import (
            get_pallas_op_mesh,
        )

        # jax_op requires every argument named and annotated.
        def rows(table: jax.Array, ids: jax.Array) -> jax.Array:
            return row_pair_gather.gather_rows(table, ids)

        op = pallas.jax_op(
            "pallas::dsv41_embedding_row_pairs",
            rows,
            mesh=get_pallas_op_mesh(),
            input_partition_specs=cast(tuple[tuple[str, ...], ...], (P(), P())),
        )
        op.register_fake(
            lambda table, ids: table.new_empty((ids.shape[0], table.shape[1]))
        )
        _ROW_PAIR_GATHER_OP = op
    return _ROW_PAIR_GATHER_OP


_FUSED_PREP_PROGRAMS: dict[bool, DirectCompiled] = {}


def _fused_prep_program(embed: bool) -> DirectCompiled:
    """``_fused_prep_op`` and the slot-cache write-back as one compiled program;
    with ``embed``, also the embedding rows of its input ids (the program then
    takes the embedding table first and returns the rows third).

    Called eagerly, the op re-validates and re-keys its arguments in Python
    on every decode step; a compiled program called directly does not.
    """
    program = _FUSED_PREP_PROGRAMS.get(embed)
    if program is None:
        op = _fused_prep_op()
        rows_op = _row_pair_gather_op() if embed else None

        def prep(token_map, limbs, primes, offsets, cache, *args):
            new_cache, hashes, keep = op(
                token_map, limbs, primes, offsets, cache, *args
            )
            cache.copy_(new_cache)
            return hashes, keep

        def prep_and_embed(embedding, token_map, limbs, primes, offsets, cache, *args):
            hashes, keep = prep(token_map, limbs, primes, offsets, cache, *args)
            input_ids = args[0]
            if (
                rows_op is not None
                and embedding.dtype == torch.bfloat16
                and row_pair_gather.supports(*embedding.shape, input_ids.shape[0])
            ):
                rows = rows_op(embedding, input_ids)
            else:
                rows = torch.nn.functional.embedding(input_ids.long(), embedding)
            return hashes, keep, rows

        program = DirectCompiled(prep_and_embed if embed else prep, backend="tpu")
        _FUSED_PREP_PROGRAMS[embed] = program
    return program


_EMBEDDING_ROWS_PROGRAM: DirectCompiled | None = None


def embedding_rows(embedding: torch.Tensor, input_ids: torch.Tensor) -> torch.Tensor:
    """The rows of ``embedding`` at ``input_ids``, from one compiled program:
    the out-of-graph token embedding of a step that does not take the fused
    Engram prep, by row-pair DMA where it applies, as the prep program does."""
    global _EMBEDDING_ROWS_PROGRAM
    if _EMBEDDING_ROWS_PROGRAM is None:
        rows_op = _row_pair_gather_op()

        def rows(embedding, input_ids):
            if (
                rows_op is not None
                and embedding.dtype == torch.bfloat16
                and row_pair_gather.supports(*embedding.shape, input_ids.shape[0])
            ):
                return rows_op(embedding, input_ids)
            return torch.nn.functional.embedding(input_ids.long(), embedding)

        _EMBEDDING_ROWS_PROGRAM = DirectCompiled(rows, backend="tpu")
    return _EMBEDDING_ROWS_PROGRAM(embedding, input_ids)


def _load_local_rows(param: torch.Tensor, loaded_weight: torch.Tensor) -> None:
    """Upstream's head-shard loader for a tensor holding only this rank's rows."""
    if param.dtype == torch.uint8 or loaded_weight.dtype == torch.float8_e8m0fnu:
        loaded_weight = loaded_weight.view(torch.uint8)
    else:
        loaded_weight = loaded_weight.to(param.dtype)
    assert loaded_weight.shape == param.shape, (
        f"engram shard {tuple(loaded_weight.shape)} does not fit param "
        f"{tuple(param.shape)}"
    )
    param.data.copy_(loaded_weight)


def _shared_row_range(num_rows: int, group) -> tuple[int, int]:
    """First row and row count this EDP rank loads into a shared table."""
    chunk = -(-num_rows // group.world_size)
    start = min(group.rank_in_group * chunk, num_rows)
    return start, min(chunk, num_rows - start)


class DPSharedEngramStorage(upstream.DPSharedEngramStorage):
    """Upstream's /dev/shm table shared by a node-local DP group, for TPU.

    TPU lookups gather on the host (``gather_raw``), so the mapping needs
    neither CUDA registration nor an accelerator view. Each EDP rank loads a
    disjoint row range; the barrier after every tensor publishes all ranges.
    """

    def _allocate(self, num_bytes: int) -> torch.Tensor:
        group = self.group
        with ExitStack() as stack:
            path = error = None
            if group.rank_in_group == 0:
                try:
                    upstream.check_shm_free_space(
                        num_bytes, upstream.SHM_PATH, allocation_name="Engram tables"
                    )
                    backing_file = stack.enter_context(
                        tempfile.NamedTemporaryFile(
                            prefix="vllm_engram_", dir=upstream.SHM_PATH
                        )
                    )
                    backing_file.truncate(num_bytes)
                    path = backing_file.name
                except Exception as exc:
                    error = f"{type(exc).__name__}: {exc}"
            path, error = group.broadcast_object((path, error))
            if error is not None:
                raise RuntimeError(
                    "Engram shared-memory creation failed on EDP rank 0: " + error
                )

            tensor = None
            try:
                with open(path, "r+b") as file:
                    mapping = mmap.mmap(file.fileno(), num_bytes, flags=mmap.MAP_SHARED)
                # The tensor keeps the array, and the array the mapping.
                tensor = torch.from_numpy(np.frombuffer(mapping, dtype=np.uint8))
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"

            # Also fences peer mappings before the leader unlinks the file.
            errors: list[str | None] = [None] * group.world_size
            torch.distributed.all_gather_object(errors, error, group=group.cpu_group)
            failures = "; ".join(
                f"EDP rank {rank}: {error}"
                for rank, error in enumerate(errors)
                if error is not None
            )
            if failures:
                raise RuntimeError(
                    "Engram shared-memory initialization failed: " + failures
                )
            assert tensor is not None
            return tensor

    def load_weight(
        self, param: torch.nn.Parameter, loaded_weight: torch.Tensor
    ) -> None:
        start, rows = _shared_row_range(param.shape[0], self.group)
        if loaded_weight.shape[0] != rows:
            # A full table, rather than the row slice the Run:AI stream
            # registered for this rank (see Engram._create_embedding).
            loaded_weight = loaded_weight.narrow(
                0, param.engram_vocab_start + start, rows
            )
        _load_local_rows(param.data.narrow(0, start, rows), loaded_weight)
        # Every rank loads each tensor once, so barrier counts match.
        torch.distributed.barrier(group=self.group.cpu_group)

    def get_views(
        self, weight: torch.Tensor, scales: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if (weight.data_ptr(), scales.data_ptr()) != (
            self.weight.data_ptr(),
            self.weight_scale_inv.data_ptr(),
        ):
            raise RuntimeError("Shared Engram parameter storage must not be replaced")
        return self.weight, self.weight_scale_inv


class HeadShard(NamedTuple):
    """One rank's hash heads and their global table rows, over ``node_size`` ranks."""

    node_size: int
    head_start: int
    part_cols: int
    vocab_start: int
    vocab_end: int


class ParallelEngramEmbedding(upstream.ParallelEngramEmbedding):
    """Reuse upstream head sharding and checkpoint loaders; support Host DRAM."""

    @staticmethod
    def _weight_loader(param, loaded_weight):
        loader = upstream.ParallelEngramEmbedding._weight_loader
        if loaded_weight.shape[0] == param.shape[0]:
            # Already this rank's rows: the sharded Run:AI stream fetches only
            # them (see Engram._create_embedding). A full table has as many
            # rows only with a single shard, where both loaders agree.
            loader = _load_local_rows
        if param.device.type != "tpu":
            return loader(param, loaded_weight)
        from vllm_torchtpu.model_loader_patches import ExpertParamStager

        # Reuse upstream's shard selection and scale-byte interpretation.
        # A host stand-in detaches the shard from the giant mapped table;
        # the existing TPU stager bounds uploads and synchronizes publication.
        stager = ExpertParamStager()
        loader(stager.host_param(param), loaded_weight)
        stager.flush(param)

    def __init__(
        self,
        num_embeddings: int,
        dim: int,
        head_sizes: tuple[int, ...],
        *args,
        cpu_offload: bool | None = None,
        dp_shared_memory: bool = False,
        **kwargs,
    ):
        self.head_sizes = tuple(head_sizes)
        # Upstream's own `cpu_offload` means a pinned table read through UVA
        # (CUDA only) and it resets the attribute in `__init__`; keep it False
        # and track the TPU host table separately.
        if cpu_offload is None:
            config = get_current_vllm_config_or_none()
            cpu_offload = (
                engram_cpu_offload(config)
                if config is not None
                else envs.TPU_DEEPSEEK_V41_ENGRAM_CPU_OFFLOAD
            )
        self.host_offload = bool(cpu_offload)
        # Co-located DP replicas map one host table from /dev/shm and each
        # looks up only its own tokens, so heads stay TP-sharded only.
        self.tpu_dp_shared_memory = bool(dp_shared_memory)
        if self.tpu_dp_shared_memory and not self.host_offload:
            raise ValueError("dp_shared_memory requires Engram CPU offload")
        # Upstream asks for the SM count solely to size its Triton lookup grid.
        # The TPU lookup below does not use that launch property.
        with device_hooks(
            torch.cuda,
            get_device_properties=lambda _: SimpleNamespace(multi_processor_count=0),
        ):
            super().__init__(
                num_embeddings, dim, head_sizes, *args, cpu_offload=False, **kwargs
            )
        if self.tpu_dp_shared_memory:
            self.dp_size = 1
        upstream.set_weight_attrs(self.weight, {"dummy_weight_value": 1.0})
        if self.weight_scale_inv is not None:
            upstream.set_weight_attrs(
                self.weight_scale_inv, {"dummy_weight_value": 127}
            )

    def _get_shard_info(self) -> tuple[int, int]:
        if self.tpu_dp_shared_memory:
            return self.tp_size, upstream.get_tensor_model_parallel_rank()
        return super()._get_shard_info()

    @property
    def node_size(self) -> int:
        """Ranks of the node-local Engram DP group the heads shard over (1: none)."""
        if not self.tpu_dp_shared_memory:
            return self.dp_size
        group = upstream.get_engram_dp_group()
        return group.world_size if group is not None else 1

    def node_head_shard(self) -> HeadShard:
        """This rank's head shard over the node-local Engram DP group.

        A head-sharded host table holds exactly this shard. A DP-shared table
        holds every head; the shard is then the one upstream's head sharding
        would give this rank over the group (``engram_hbm`` serves it from HBM).
        """
        if not self.tpu_dp_shared_memory:
            return HeadShard(
                self.dp_size,
                self.head_start,
                self.part_n_hash_cols,
                self.vocab_start_idx,
                self.vocab_end_idx,
            )
        group = upstream.get_engram_dp_group()
        assert group is not None  # dp_shared_memory requires one (see __init__)
        part_cols = -(-self.n_hash_cols // group.world_size)
        # Upstream's head-sharding precondition: every rank holds a head.
        assert (group.world_size - 1) * part_cols < self.n_hash_cols
        head_start = group.rank_in_group * part_cols
        return HeadShard(
            group.world_size,
            head_start,
            part_cols,
            sum(self.head_sizes[:head_start]),
            sum(self.head_sizes[: head_start + part_cols]),
        )

    def _allocate_weights(self) -> tuple[torch.Tensor, torch.Tensor]:
        if self.tpu_dp_shared_memory:
            group = upstream.get_engram_dp_group()
            if group is None or group.world_size <= 1:
                raise ValueError(
                    "dp_shared_memory requires a node-local Engram DP group "
                    "with size > 1"
                )
            storage = DPSharedEngramStorage(
                self.part_num_embeddings, self.dim, self.block_size, group
            )
            self._shared_memory = storage
            self._weight_loader = storage.load_weight
            return storage.weight, storage.weight_scale_inv
        if not self.host_offload:
            return super()._allocate_weights()
        return (
            torch.empty(
                self.part_num_embeddings,
                self.dim,
                dtype=torch.float8_e4m3fn,
                device="cpu",
            ),
            torch.empty(
                self.part_num_embeddings,
                self.dim // self.block_size,
                dtype=torch.uint8,
                device="cpu",
            ),
        )

    def lookup(self, indices, out, background=False):
        weight, scales = self._storage()
        work_device = weight.device
        if indices.device != work_device:
            indices = indices.to(work_device)
        heads = (
            torch.arange(self.part_n_hash_cols, device=work_device) + self.head_start
        )
        selected = indices[:, heads.clamp(max=self.n_hash_cols - 1)].long()
        valid = (
            (heads < self.n_hash_cols)[None, :]
            & (selected >= self.vocab_start_idx)
            & (selected < self.vocab_end_idx)
        )
        rows = (selected - self.vocab_start_idx).clamp(
            min=0, max=self.part_num_embeddings - 1
        )
        values = weight[rows].float()
        scale = (
            (scales[rows].float() - 127).exp2().repeat_interleave(self.block_size, -1)
        )
        out.copy_((values * scale).masked_fill(~valid[:, :, None], 0).to(out.dtype))

    def raw_gatherer(self, raw_out, scale_out) -> Callable[[torch.Tensor], None]:
        """``gather_raw`` into these outputs, for a staging buffer refilled every
        step. A DP-shared host table needs no row masking, so its checks and
        array views are made here once."""
        weight, scales = self._storage()
        if (
            self.tpu_dp_shared_memory
            and self.tp_size == 1
            and weight.device.type == "cpu"
        ):
            return PairedRowGather(
                weight.view(torch.uint8),
                scales,
                raw_out.view(-1, self.dim),
                scale_out.view(-1, self.dim // self.block_size),
            )
        return lambda indices: self.gather_raw(indices, raw_out, scale_out)

    def gather_raw(self, indices, raw_out, scale_out):
        """Gather local heads' raw FP8 bytes and E8M0 scale bytes (no dequant).

        ``raw_out`` is ``[T, local_heads, dim]`` uint8 and ``scale_out`` is
        ``[T, local_heads, dim // block_size]`` uint8, both on the table's
        device. Rows outside this shard (or padded heads) get the
        ``_INVALID_SCALE`` sentinel in every scale block; their raw bytes are
        left as gathered (masking them too cost ~11 ms per 8192-token step on
        the host). ``dequant_fp8_rows`` maps sentinel blocks to +0,
        exactly the zero rows that ``lookup`` writes for them.
        Unsharded shared tables require in-range hash IDs.
        """
        weight, scales = self._storage()
        if self.tpu_dp_shared_memory and self.tp_size == 1:
            rows = indices
            valid = None
        else:
            work_device = weight.device
            heads_cache = getattr(self, "_gather_heads_cache", None)
            if heads_cache is None or heads_cache[0].device != work_device:
                heads = (
                    torch.arange(self.part_n_hash_cols, device=work_device)
                    + self.head_start
                )
                heads_cache = (
                    heads.clamp(max=self.n_hash_cols - 1),
                    (heads < self.n_hash_cols)[None, :],
                )
                self._gather_heads_cache = heads_cache
            heads_clamped, heads_valid = heads_cache
            selected = indices[:, heads_clamped].long()
            valid = (
                heads_valid
                & (selected >= self.vocab_start_idx)
                & (selected < self.vocab_end_idx)
            )
            rows = (selected - self.vocab_start_idx).clamp(
                min=0, max=self.part_num_embeddings - 1
            )
        raw_rows = raw_out.view(-1, self.dim)
        scale_rows = scale_out.view(-1, self.dim // self.block_size)
        if weight.device.type == "cpu":
            gather_weight_scale(
                weight.view(torch.uint8),
                scales,
                rows,
                raw_rows,
                scale_rows,
            )
        else:
            flat = rows.flatten()
            torch.index_select(weight.view(torch.uint8), 0, flat, out=raw_rows)
            torch.index_select(scales, 0, flat, out=scale_rows)
        if valid is not None and not bool(valid.all()):
            scale_out.masked_fill_(~valid[:, :, None], _INVALID_SCALE)


# E8M0 scale byte for 2**0. Scale bytes encode 2**(byte - 127).
_UNIT_SCALE = 127
# E8M0 byte 255 is NaN and never appears in a real table; staging uses it to
# mark rows outside the shard, padded heads and the unused tail.
_INVALID_SCALE = 255


def dequant_fp8_rows(raw, scale, block_size):
    """``[..., dim]`` FP8 bytes x ``[..., dim // block_size]`` E8M0 bytes -> bf16.

    Matches ``ParallelEngramEmbedding.lookup``'s ``values.float() *
    exp2(scale - 127)`` rounded once to bf16. The power of two is built from
    its float32 exponent bits (``byte << 23``), which is exact for bytes
    1..254 and does not depend on the backend's ``exp2`` accuracy; the product
    of a float32 and a power of two is then exact, so only the final bf16
    rounding remains. Byte 0 (2**-127, a float32 subnormal) maps to 0.
    Byte 255 (``_INVALID_SCALE``) yields +0 whatever the raw bytes are,
    including FP8 NaN.
    """
    values = raw.view(torch.float8_e4m3fn).float()
    power = (scale.to(torch.int32) << 23).view(torch.float32)
    power = power.repeat_interleave(block_size, -1)
    invalid = (scale == _INVALID_SCALE).repeat_interleave(block_size, -1)
    return torch.where(invalid, 0.0, values * power).to(torch.bfloat16)


def _unpack_bytes(words, num_bytes):
    """Little-endian bytes of int32 ``words`` (1-D) -> first ``num_bytes`` uint8.

    Inverse of the host's ``uint8_buffer.view(torch.int32)`` on a
    little-endian host. Staging crosses H2D as 1-D int32 because TorchTPU only
    takes the fast linearizer path for 1-D 32-bit tensors.
    """
    shifts = torch.arange(0, 32, 8, dtype=torch.int32, device=words.device)
    unpacked = (words.unsqueeze(-1) >> shifts) & 0xFF
    return unpacked.to(torch.uint8).reshape(-1)[:num_bytes]


def _gather_engram_rows(rows, dim):
    # Retain the existing 128-lane width alignment for narrow fixtures.
    # This does not fix the native Engram NaN: it also reproduces at width
    # 128, while an isolated 3-D BF16 gather passes. Released heads are 256.
    width = rows.shape[-1]
    padding = (-width) % 128
    if padding:
        rows = torch.nn.functional.pad(rows, (0, padding))
    result = upstream.tensor_model_parallel_all_gather(rows, dim=dim)
    return result[..., :width].contiguous() if padding else result


class Engram(upstream.Engram):
    """Inherit projections, staging and collective head gather from upstream."""

    # Upstream's embed with the TPU row gather; ``embed`` adds the HBM path.
    _device_embed = bind_device_ops(
        upstream.Engram.embed, tensor_model_parallel_all_gather=_gather_engram_rows
    )

    def _create_embedding(self, layout, layer_hash_index):
        vllm_config = get_current_vllm_config_or_none()
        engram_config = getattr(vllm_config, "engram_config", None)
        dp_shared_memory = bool(getattr(engram_config, "dp_shared_memory", False))
        embedding = ParallelEngramEmbedding(
            layout.num_embeddings[layer_hash_index],
            layout.head_dim,
            tuple(size for order in layout.primes[layer_hash_index] for size in order),
            dp_shared_memory=dp_shared_memory,
        )
        # Each table is ~98 GB in one tensor, over the Run:AI streamer's
        # per-tensor memory limit, and a rank keeps only its heads' rows.
        # A DP-shared table is loaded by its EDP ranks in disjoint ranges.
        start, rows = 0, embedding.part_num_embeddings
        if dp_shared_memory:
            start, rows = _shared_row_range(rows, upstream.get_engram_dp_group())
        layer_id = layout.layer_ids[layer_hash_index]
        for leaf in ("weight", "scale"):
            if rows:
                register_row_slice(
                    f"layers.{layer_id}.engram.embed.{leaf}",
                    embedding.vocab_start_idx + start,
                    rows,
                )
        return embedding

    def _init_staging(self, max_tokens: int, head_dim: int) -> None:
        if not self.embed_tokens.host_offload:
            super()._init_staging(max_tokens, head_dim)
        else:
            # Packed host staging replaces the upstream BF16 device buffer.
            self._prefetch_stream = None
            self._prefetch_done = None
        self._staged_raw: torch.Tensor | None = None
        self._active_raw: torch.Tensor | None = None
        self._staged_by_tokens: dict[int, torch.Tensor] = {}
        self._staged_views_by_tokens: dict[int, torch.Tensor] = {}
        self._prepared_uploads: dict[int, list[PreparedEngramUpload]] | None = None
        self._active_upload: PreparedEngramUpload | None = None
        # The next start_prepared_embeddings's slot, picked ahead of its hashes.
        self._reserved_upload: PreparedEngramUpload | None = None
        # Each upload slot's row gather into its host words (raw_gatherer).
        self._slot_gathers: dict[
            PreparedEngramUpload, Callable[[torch.Tensor], None]
        ] = {}
        # TPU_DEEPSEEK_V41_ENGRAM_HBM state (``engram_hbm``), set on first use.
        self._uses_hbm: bool | None = None
        self._hbm_table: tuple | None = None
        # The lookup op, built with the table (it builds the EP mesh, a
        # collective that must not run first inside a trace).
        self._hbm_op = None
        self._hbm_after_op = None
        # TPU_DEEPSEEK_V41_ENGRAM_COLUMN_PARALLEL (``engram_columns``), built
        # after the weights are processed (``shard_wkv_columns``).
        self._wkv_columns_op = None
        if getattr(self.embed_tokens, "host_offload", False):
            # Host DRAM tables: the host only gathers raw FP8 bytes and scale
            # bytes (a memcpy-bound index_select); dequantization runs inside
            # the compiled graph (`_ready_rows`). Dequantizing on the host cost
            # ~86 ms/layer per 8192-token chunk single-threaded vs ~16 ms for the
            # raw gather.
            # Both buffers cross H2D packed into a single 1-D int32 tensor per
            # layer (`_unpack_bytes`): a 3-D uint8 `copy_()` takes TorchTPU's
            # slow XlaLinearize path (~9.75 vs ~0.59 ms/layer),
            # and packing raw + scale halves PJRT H2D transfers per step.
            cols = self.embed_tokens.part_n_hash_cols * self.embed_tokens.dp_size
            blocks = head_dim // self.embed_tokens.block_size
            assert head_dim % 4 == 0, head_dim
            raw_words_per_tok = (cols * head_dim) // 4
            scale_words_per_tok = -(-(cols * blocks) // 4)
            words_per_tok = raw_words_per_tok + scale_words_per_tok
            self._host_packed_buf = torch.zeros(
                max_tokens * words_per_tok * 4, dtype=torch.uint8, device="cpu"
            )
            self._host_raw = self._host_packed_buf[
                : max_tokens * raw_words_per_tok * 4
            ].view(max_tokens, cols, head_dim)
            scale_bytes = max_tokens * cols * blocks
            self._host_scale_buf = self._host_packed_buf[
                max_tokens * raw_words_per_tok * 4 :
            ]
            self._host_scale_buf.fill_(_INVALID_SCALE)
            self._host_scale = self._host_scale_buf[:scale_bytes].view(
                max_tokens, cols, blocks
            )
            self._staged_raw = torch.zeros(
                max_tokens * words_per_tok, dtype=torch.int32
            )
            # -1 is four `_INVALID_SCALE` bytes, matching `_host_scale_buf`.
            self._staged_raw[max_tokens * raw_words_per_tok :].fill_(-1)
            self._staged_by_tokens[max_tokens] = self._staged_raw
            self._active_raw = self._staged_views(max_tokens)
            self._prepared_uploads = {}

    def _reserve_upload(self, num_tokens: int) -> "PreparedEngramUpload":
        from .host_transfer import PreparedEngramUpload

        uploads = cast(dict[int, list[PreparedEngramUpload]], self._prepared_uploads)
        for tokens, slots in uploads.items():
            if tokens != num_tokens:
                for slot in slots:
                    slot.release_consumers()
        slots = uploads.get(num_tokens)
        if slots is None:
            cols, dim = self._host_raw.shape[1:]
            blocks = dim // self.embed_tokens.block_size
            words_per_tok = cols * dim // 4 + -(-(cols * blocks) // 4)
            device = cast(torch.Tensor, self._staged_raw).device
            # The stage reads the slot as [tokens, words] (``_staged_views``).
            shape = (num_tokens, words_per_tok)
            slots = [PreparedEngramUpload(shape, device) for _ in range(2)]
            uploads[num_tokens] = slots
            logger.info(
                "[DSV41] raw_dma Engram: layer=%d tokens=%d slots=2 bytes=%d",
                self.layer_hash_index,
                num_tokens,
                slots[0].host_buffer.size_bytes,
            )
        return next(slot for slot in slots if slot is not self._active_upload)

    def reserve_prepared_upload(self, num_tokens: int) -> None:
        """Pick and free the upload slot of the next ``num_tokens``-row staging.

        It depends on the token count only, so a caller may do it before the
        step's hashes reach the host; ``start_prepared_embeddings`` then fills it.
        """
        if num_tokens > self._host_raw.shape[0]:
            raise ValueError("Engram hashes exceed the configured staging capacity")
        upload = self._reserve_upload(num_tokens)
        upload.acquire()
        upload.release_consumers()
        self._reserved_upload = upload

    def drop_reserved_upload(self) -> None:
        self._reserved_upload = None

    def start_prepared_embeddings(
        self, hash_ids: torch.Tensor
    ) -> "PreparedEngramUpload":
        num_tokens = hash_ids.shape[0]
        if self._reserved_upload is None:
            self.reserve_prepared_upload(num_tokens)
        upload, self._reserved_upload = self._reserved_upload, None
        assert upload is not None
        if upload.device.shape[0] != num_tokens:
            raise ValueError("The reserved Engram slot holds another token count")
        packed = upload.acquire().view(torch.uint8)
        gather = self._slot_gathers.get(upload)
        if gather is None:
            # A slot's host words outlive it; only the gather writes its rows.
            cols, dim = self._host_raw.shape[1:]
            blocks = dim // self.embed_tokens.block_size
            raw_bytes = num_tokens * cols * dim
            scale_bytes = num_tokens * cols * blocks
            raw = packed[:raw_bytes].view(num_tokens, cols, dim)
            scales = packed[raw_bytes : raw_bytes + scale_bytes].view(
                num_tokens, cols, blocks
            )
            packed[raw_bytes + scale_bytes :].fill_(_INVALID_SCALE)
            gather = self._slot_gathers[upload] = self.embed_tokens.raw_gatherer(
                raw, scales
            )
        gather(hash_ids)
        upload.start()
        return upload

    def activate_prepared_embeddings(
        self, num_tokens: int, upload: "PreparedEngramUpload"
    ) -> None:
        upload.activate()
        self._active_upload = upload
        self._staged_by_tokens[num_tokens] = upload.device
        self._staged_views_by_tokens.pop(num_tokens, None)
        self._active_raw = self._staged_views(num_tokens)

    def _staged_views(self, num_tokens: int) -> torch.Tensor:
        view = self._staged_views_by_tokens.get(num_tokens)
        if view is None:
            _, cols, head_dim = self._host_raw.shape
            blocks = self._host_scale.shape[-1]
            raw_words_per_tok = (cols * head_dim) // 4
            scale_words_per_tok = -(-(cols * blocks) // 4)
            staged = self._staged_by_tokens[num_tokens]
            shape = (num_tokens, raw_words_per_tok + scale_words_per_tok)
            # An upload slot already has this shape; viewing it again would
            # make a new tensor that the device materializes on every step.
            view = staged if staged.shape == shape else staged.view(shape)
            if num_tokens >= 2:
                torch._dynamo.mark_dynamic(view, 0)
            self._staged_views_by_tokens[num_tokens] = view
        return view

    def prepare_embeddings(self, hash_ids: torch.Tensor) -> None:
        """Look up rows, redistribute local tokens, and upload packed data."""
        if self._staged_raw is None:
            super().prepare_embeddings(hash_ids)
            return
        if self.uses_hbm_lookup:
            # Rows are looked up inside the compiled stage (``embed``).
            return
        dp_size = self.embed_tokens.dp_size
        num_tokens, remainder = divmod(hash_ids.shape[0], dp_size)
        if remainder or num_tokens > self._host_raw.shape[0]:
            raise ValueError("Engram hashes exceed the configured DP staging slots")
        _, cols, head_dim = self._host_raw.shape
        blocks = self._host_scale.shape[-1]
        raw_words = num_tokens * ((cols * head_dim) // 4)
        scale_bytes = num_tokens * cols * blocks
        scale_words = num_tokens * (-(-(cols * blocks) // 4))
        if not num_tokens:
            self._active_upload = None
            self._active_raw = self._staged_raw[:0].view(
                0, cols * head_dim // 4 + -(-(cols * blocks) // 4)
            )
            return
        # Scale rows follow this call's raw prefix, not the maximum-capacity raw region.
        self._host_scale_buf = self._host_packed_buf[
            raw_words * 4 : (raw_words + scale_words) * 4
        ]
        self._host_scale = self._host_scale_buf[:scale_bytes].view(
            num_tokens, cols, blocks
        )
        if dp_size > 1:
            # Lookup and redistribution stay on CPU. A device all-gather
            # here would materialize DP copies of every replica's rows.
            cols = self.embed_tokens.part_n_hash_cols
            raw = torch.empty(
                (hash_ids.shape[0], cols, self._host_raw.shape[-1]),
                dtype=torch.uint8,
                device="cpu",
            )
            scales = torch.empty(
                (hash_ids.shape[0], cols, self._host_scale.shape[-1]),
                dtype=torch.uint8,
                device="cpu",
            )
            self.embed_tokens.gather_raw(hash_ids, raw, scales)
            group = upstream.get_engram_dp_group()
            assert group is not None and group.world_size == dp_size
            exchange = start_exchange_rows(raw, scales, group.cpu_group, dp_size)
            raw, scales = exchange.wait()
            self._host_raw[:num_tokens].copy_(raw)
            self._host_scale[:num_tokens].copy_(scales)
        else:
            self.embed_tokens.gather_raw(
                hash_ids, self._host_raw[:num_tokens], self._host_scale[:num_tokens]
            )
        if scale_words * 4 > scale_bytes:
            self._host_scale_buf[scale_bytes : scale_words * 4].fill_(_INVALID_SCALE)
        host_words = self._host_packed_buf.view(torch.int32)
        upload = self._reserve_upload(num_tokens)
        upload.copy_from(host_words[: raw_words + scale_words])
        self.activate_prepared_embeddings(num_tokens, upload)

    @property
    def uses_hbm_lookup(self) -> bool:
        """``TPU_DEEPSEEK_V41_ENGRAM_HBM``: rows come from the HBM copy of the host
        head shard through ``engram_hbm`` instead of the host exchange.
        Decided once, after staging and the EP group exist."""
        if self._uses_hbm is None:
            from .engram_hbm import should_use_hbm_lookup

            emb = self.embed_tokens
            self._uses_hbm = should_use_hbm_lookup(
                staged_raw=self._staged_raw,
                dp_size=emb.node_size,
                layer_hash_index=int(self.layer_hash_index),
                dp_shared=emb.tpu_dp_shared_memory,
            )
        return self._uses_hbm

    def upload_hbm_table(self):
        """Copy this rank's head shard of the host table to HBM once; returns
        (table, scales, shard metadata, rows per rank)."""
        if self._hbm_table is not None:
            return self._hbm_table
        from vllm_torchtpu.distributed.ep_mesh import ep_mesh_index

        from .engram_hbm import build_lookup_op, gather_shard_meta, upload_table

        emb = self.embed_tokens
        shard = emb.node_head_shard()
        weight, scales = emb._storage()
        # Host rows start at the table's own first row (vocab_start_idx).
        local = slice(
            shard.vocab_start - emb.vocab_start_idx,
            shard.vocab_end - emb.vocab_start_idx,
        )
        weight, scales = weight[local], scales[local]
        meta = gather_shard_meta(
            shard.head_start, shard.vocab_start, shard.vocab_end, int(weight.shape[0])
        )
        rows = max(m[3] for m in meta)
        device = cast(torch.Tensor, self._staged_raw).device
        table, table_scales = upload_table(weight, scales, device, rows)
        self._hbm_table = (table, table_scales, meta, rows)
        # Buffers, so the compiled stage that calls the lookup takes them as
        # module state; non-persistent, so they never enter the state dict.
        self.register_buffer("_hbm_raw_table", table, persistent=False)
        self.register_buffer("_hbm_scale_table", table_scales, persistent=False)
        self.register_buffer(
            "_hbm_rank_index",
            torch.tensor(
                [[cast(int, ep_mesh_index())]], dtype=torch.int32, device=device
            ),
            persistent=False,
        )
        self._hbm_op, self._hbm_after_op = (
            build_lookup_op(
                int(self.layer_hash_index),
                int(emb.n_hash_cols),
                shard.part_cols,
                rows,
                int(self._host_raw.shape[-1]),
                int(emb.block_size),
                shard.node_size,
                meta,
                after,
            )
            for after in (False, True)
        )
        logger.info(
            "[DSV41] Engram HBM table: layer=%d rows/rank=%d bytes=%d",
            self.layer_hash_index,
            rows,
            table.numel() + table_scales.numel(),
        )
        return self._hbm_table

    def _hbm_lookup(self, hash_ids: torch.Tensor, after: torch.Tensor | None = None):
        """This step's rows, looked up from HBM inside the compiled stage.

        ``hash_ids`` [T, C] are the real device hashes the model passes into
        the stage. Under DP+EP lockstep every rank runs the same token bucket,
        so ``T`` is already the DP-wide size the lookup's collectives need.
        Padding rows (``token_padding``) are marked, so the lookup spreads their
        gather over distinct table rows and returns zeros for them. With
        ``after`` [T, ...], returns ``(rows, after)``, the rows dequantized
        only once ``after`` exists (``engram_hbm.make_lookup``) and left flat,
        [T, cols * dim].
        """
        from .engram_hbm import PADDING_HASH

        assert self._hbm_op is not None, "upload_hbm_table() runs at load"
        hash_ids = hash_ids.to(torch.int32)
        padded = token_padding.local_padding_rows(hash_ids.shape[0])
        if padded is not None:
            hash_ids = hash_ids.masked_fill(padded[:, None], PADDING_HASH)
        tables = (self._hbm_raw_table, self._hbm_scale_table, self._hbm_rank_index)
        dim = self._hbm_raw_table.shape[-1]
        if after is None:
            return self._hbm_op(hash_ids, *tables).unflatten(-1, (-1, dim))
        assert self._hbm_after_op is not None
        return self._hbm_after_op(hash_ids, *tables, after)

    def shard_wkv_columns(self) -> None:
        """Keep this rank's column slice of the processed ``wkv`` weight, split
        over the ranks of its chip, and project decode steps on it
        (``engram_columns``)."""
        from vllm_torchtpu.distributed.ep_mesh import ep_mesh_index, get_ep_group
        from vllm_torchtpu.layers.adapter.linear_common import WEIGHT_FLIPPED_ATTR

        from .engram_columns import build_projection_op, column_slice

        assert self._wkv_columns_op is None, "wkv columns are sliced once"
        wkv = self.wkv
        weight, scale = wkv.weight, wkv.weight_scale
        group = get_ep_group()
        index, slices = (
            column_slice(cast(int, ep_mesh_index())) if group is not None else (0, 1)
        )
        reasons = [
            reason
            for reason, bad in (
                ("there is no expert-parallel group", group is None),
                ("tensor parallelism is > 1", self.embed_tokens.tp_size != 1),
                (
                    "wkv is not a bias-free (k, n) FP8 weight with per-column scales",
                    weight.dtype != torch.float8_e4m3fn
                    or not getattr(wkv, WEIGHT_FLIPPED_ATTR, False)
                    or scale.shape != (weight.shape[1],)
                    or wkv.bias is not None,
                ),
                (
                    f"wkv's {weight.shape[1]} columns do not split {slices} ways",
                    weight.shape[1] % slices != 0,
                ),
            )
            if bad
        ]
        if reasons:
            raise ValueError(
                "TPU_DEEPSEEK_V41_ENGRAM_COLUMN_PARALLEL=1 cannot apply: "
                + "; ".join(reasons)
            )
        shard = weight.shape[1] // slices
        start = index * shard
        cols = torch.empty(
            (weight.shape[0], shard), dtype=weight.dtype, device=weight.device
        ).copy_(weight[:, start : start + shard])
        col_scale = scale[start : start + shard].reshape(1, shard).clone()
        # Buffers, so the compiled stage takes them as module state;
        # non-persistent, so they never enter the state dict.
        self.register_buffer("_wkv_cols", cols, persistent=False)
        self.register_buffer("_wkv_col_scale", col_scale, persistent=False)
        self._wkv_columns_op = build_projection_op(int(weight.shape[1]))

    def _project_kv(self, x: torch.Tensor) -> torch.Tensor:
        if self._wkv_columns_op is None:
            return self.wkv(x)
        return self._wkv_columns_op(
            x,
            self.wkv.weight,
            self.wkv.weight_scale.reshape(1, -1),
            self._wkv_cols,
            self._wkv_col_scale,
        )

    def _defers_hbm_projection(self, hidden_states: torch.Tensor) -> bool:
        """Whether the K/V projection of this step's HBM rows waits for the
        layer's input streams: on HBM lookups that exchange rows apart from
        their scales (``engram_hbm.MERGED_EXCHANGE_MAX_TOKENS``)."""
        from .engram_hbm import MERGED_EXCHANGE_MAX_TOKENS

        return (
            self._staged_raw is not None
            and self.uses_hbm_lookup
            and self._hbm_after_op is not None
            and not self.use_sequence_parallel
            and hidden_states.device.type == "tpu"
            and hidden_states.shape[0] > MERGED_EXCHANGE_MAX_TOKENS
        )

    def _rows_for(self, hash_ids: torch.Tensor) -> torch.Tensor:
        if self._staged_raw is not None and self.uses_hbm_lookup:
            return self._hbm_lookup(hash_ids)
        return self._ready_rows(hash_ids.shape[0])

    def embed(self, hash_ids: torch.Tensor) -> torch.Tensor:
        if self._staged_raw is not None and self.uses_hbm_lookup:
            return self._hbm_lookup(hash_ids)[:, : self.embed_tokens.n_hash_cols]
        return self._device_embed(hash_ids)

    def _ready_rows(self, num_tokens: int) -> torch.Tensor:
        if self._staged_raw is None:
            return super()._ready_rows(num_tokens)
        local_num_tokens = num_tokens
        assert self._active_raw is not None
        num_tokens = self._active_raw.shape[0]
        _, cols, head_dim = self._host_raw.shape
        blocks = self._host_scale.shape[-1]
        raw_words_per_tok = (cols * head_dim) // 4
        scale_words_per_tok = -(-(cols * blocks) // 4)
        block_size = self.embed_tokens.block_size
        if (
            envs.TPU_DEEPSEEK_V41_ENGRAM_ROWS_KERNEL
            and self._active_raw.device.type == "tpu"
            and engram_rows.supports(cols, head_dim, block_size, num_tokens)
        ):
            rows = _staged_rows_op()(self._active_raw, cols, head_dim, block_size)
            return rows.view(num_tokens, cols, head_dim)[:local_num_tokens]
        raw_bytes = num_tokens * cols * head_dim
        scale_bytes = num_tokens * cols * blocks
        words = self._active_raw.flatten()
        raw = _unpack_bytes(words[: num_tokens * raw_words_per_tok], raw_bytes)
        scale_words = packed_suffix(words, num_tokens * scale_words_per_tok)
        scale = _unpack_bytes(scale_words.flatten(), scale_bytes)
        return dequant_fp8_rows(
            raw.reshape(num_tokens, cols, head_dim),
            scale.reshape(num_tokens, cols, blocks),
            self.embed_tokens.block_size,
        )[:local_num_tokens]

    def _sp_embed(self, hash_ids):
        """Rows for this rank's SP token chunk with all hash heads.

        Each rank stages ``[T, local_heads, dim]`` rows for every token. A
        token-axis all-gather yields ``[tp, T_pad, local_heads, dim]`` whose
        rank-major head order matches upstream's non-SP ``dim=1`` gather.
        """
        rows = self._rows_for(hash_ids)
        cols = self.embed_tokens.n_hash_cols
        tp = self.embed_tokens.tp_size
        num_tokens = rows.shape[0]
        chunk = -(-num_tokens // tp)
        rank = upstream.get_tensor_model_parallel_rank()
        if tp == 1:
            return rows[:, :cols]
        pad = chunk * tp - num_tokens
        if pad:
            rows = torch.nn.functional.pad(rows, (0, 0, 0, 0, 0, pad))
        gathered = _gather_engram_rows(rows, dim=0).unflatten(0, (tp, chunk * tp))
        local = gathered[:, rank * chunk : (rank + 1) * chunk]
        return local.transpose(0, 1).flatten(1, 2)[:, :cols]

    def forward(self, hidden_states, hash_ids, token_mask=None):
        flat_streams = None
        if self.use_sequence_parallel:
            tp = self.embed_tokens.tp_size
            chunk = -(-hash_ids.shape[0] // tp)
            assert hidden_states.shape[0] == chunk, (hidden_states.shape, chunk)
            if token_mask is not None:
                # Padded SP rows keep the gate shut.
                pad = chunk * tp - token_mask.shape[0]
                token_mask = torch.cat([token_mask, token_mask.new_zeros(pad)])
                rank = upstream.get_tensor_model_parallel_rank()
                token_mask = token_mask[rank * chunk : (rank + 1) * chunk]
            embedded = self._sp_embed(hash_ids)
        elif self._defers_hbm_projection(hidden_states):
            # The rows' exchange is bandwidth-bound at prefill buckets; its
            # rows dequantized and projected only once this layer's input
            # streams exist, it lands behind the previous layer's work instead
            # of being waited for ahead of it. Rows and streams stay flat from
            # the lookup to the projection and the gate: a view between them
            # cost XLA relayouts of each (55 us for the streams in a 3-D view).
            rows, flat_streams = self._hbm_lookup(
                hash_ids, after=hidden_states.flatten(1)
            )
            used = self.embed_tokens.n_hash_cols * self._hbm_raw_table.shape[-1]
            kv = self._project_kv(rows if rows.shape[-1] == used else rows[:, :used])
            hidden_states = flat_streams.view_as(hidden_states)
        else:
            embedded = self.embed(hash_ids)
        if flat_streams is None:
            kv = self._project_kv(embedded.flatten(-2))
        if (
            envs.TPU_DEEPSEEK_V41_ENGRAM_PALLAS_GATE
            and _GATE_OPS
            and hidden_states.device.type == "tpu"
            and hidden_states.dtype == torch.bfloat16
            and hidden_states.shape[0] > 0
            and self.dim % 128 == 0
        ):
            # One pass over the flat streams instead of XLA's FP32 [T, M, D] passes.
            if flat_streams is None:
                flat_streams = hidden_states.flatten(1)
            args = (flat_streams, kv, self.q_weight, self.k_weight)
            if token_mask is not None:
                args += (token_mask,)
            out = _GATE_OPS[token_mask is not None](
                *args, float(self.eps), float(self.clamp_value)
            )
            return out.view_as(hidden_states)
        keys = (
            kv[:, : self.hc_mult * self.dim]
            .unflatten(-1, (self.hc_mult, self.dim))
            .float()
        )
        values = kv[:, self.hc_mult * self.dim :].float()
        hidden = hidden_states.float()
        dot = (hidden * self.q_weight * self.k_weight * keys).sum(-1)
        dot *= torch.rsqrt(hidden.square().mean(-1) + self.eps)
        dot *= torch.rsqrt(keys.square().mean(-1) + self.eps) * self.dim**-0.5
        gate_input = dot.abs().clamp(min=self.clamp_value).sqrt()
        gate = torch.where(dot < 0, -gate_input, gate_input).sigmoid()
        if token_mask is not None:
            gate = gate * token_mask[:, None]
        return (hidden + gate[:, :, None] * values[:, None, :]).to(hidden_states.dtype)
