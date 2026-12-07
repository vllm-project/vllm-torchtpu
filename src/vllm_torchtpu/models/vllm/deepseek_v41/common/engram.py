"""Upstream Engram hashing, request history and TPU embedding lookup.

Shared by the v1 and v2 DeepSeek V4.1 implementations. Each implementation
subclasses ``NgramHashState`` to bind its own slot-cache write op and, when
its SWA cache module differs, the cache lifetime in ``ensure_cache``.
"""

import functools
from collections.abc import Callable
from dataclasses import dataclass
from types import SimpleNamespace
from typing import cast

import jax
import jax.numpy as jnp
import numpy as np
import torch
from jax import lax
from jax.sharding import PartitionSpec as P
from vllm.config import get_current_vllm_config_or_none
from vllm.models.deepseek_v41.common import engram as upstream
from vllm.models.deepseek_v41.common.mm_preprocess import (
    IMAGE_SENTINEL_BASE_ID,
    image_sentinel_mask,
)

from vllm_torchtpu import envs
from vllm_torchtpu.distributed.ep_mesh import EP_AXIS_NAME, build_ep_mesh
from vllm_torchtpu.kernels.engram_hash import engram_hash, engram_prep, hash_tables
from vllm_torchtpu.kernels.host_row_channel import ROW_BYTES, ROW_WORDS
from vllm_torchtpu.layers.adapter.custom_ops._host_row_native import advise_hugepages
from vllm_torchtpu.layers.adapter.custom_ops.host_row_channel_op import (
    HostRowChannel,
    IssuedRowTicket,
    TransferringRowTicket,
)
from vllm_torchtpu.layers.adapter.upstream_bindings import (
    bind_device_ops,
    device_hooks,
)
from vllm_torchtpu.layers.core import table_lookup
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.model_loader_patches import register_row_slice

from ..config import engram_cpu_offload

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
        ready = super().ensure_cache()
        if ready and self.uses_fused_hash(self.token_map):
            self._fused_hash_tables()
            _fused_hash_op()
            _fused_prep_op()
        return ready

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
        pad_id = getattr(self, "_fused_pad_id", None)
        if pad_id is None:
            pad_id = int(self.pad_id)
            token_map, multipliers, primes, offsets = (
                np.asarray(t.to("cpu"), dtype=np.int64)
                for t in (self.token_map, self.multipliers, self.primes, self.offsets)
            )
            limbs_np, primes_np, offsets_np = hash_tables(
                token_map, multipliers, primes, offsets, pad_id
            )
            device = self.token_map.device
            self.register_buffer(
                "_fused_limbs",
                torch.from_numpy(limbs_np).to(device),
                persistent=False,
            )
            self.register_buffer(
                "_fused_primes",
                torch.from_numpy(primes_np).to(device),
                persistent=False,
            )
            self.register_buffer(
                "_fused_offsets",
                torch.from_numpy(offsets_np).to(device),
                persistent=False,
            )
            self._fused_pad_id = pad_id
        return (
            pad_id,
            (
                cast(torch.Tensor, self._fused_limbs),
                cast(torch.Tensor, self._fused_primes),
                cast(torch.Tensor, self._fused_offsets),
            ),
        )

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
        assert self.use_slot_cache and self._cache is not None
        assert self._cache.numel() < 2**31 and rows_per_page == self.block_size
        pad_id, tables = self._fused_hash_tables()
        cache, hashes, keep = _fused_prep_op()(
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
        )
        self._cache.copy_(cache)
        return hashes, keep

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


_FUSED_PREP_OP = None


def _fused_prep_op():
    """Torch op for ``engram_prep``: 10 arrays (the cache donated), 7 statics."""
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
                tuple[tuple[str, ...], ...], (P(),) * 10 + (None,) * 7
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


class ParallelEngramEmbedding(upstream.ParallelEngramEmbedding):
    """Reuse upstream head sharding and checkpoint loaders; support Host DRAM.

    Host-offloaded shards keep 256-byte FP8 rows in THP-advised CPU memory and
    serve lookups through ``HostRowChannel`` (``Engram.prefetch_host``) or, for
    ``TPU_DEEPSEEK_V41_ENGRAM_HBM`` layers, an HBM copy (``engram_hbm.py``).
    """

    max_shard_embeddings: int | None = None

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

    def __init__(self, *args, cpu_offload: bool | None = None, **kwargs):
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
        kwargs.pop("dp_shared_memory", None)
        # Upstream asks for the SM count solely to size its Triton lookup grid.
        # The TPU lookup below does not use that launch property.
        with (
            device_hooks(
                torch.cuda,
                get_device_properties=lambda _: SimpleNamespace(
                    multi_processor_count=0
                ),
            ),
            device_hooks(torch.accelerator, current_device_index=lambda: 0),
        ):
            super().__init__(*args, cpu_offload=False, **kwargs)
        if (
            len(args) >= 3
            and isinstance(args[2], tuple)
            and hasattr(self, "tp_size")
            and hasattr(self, "dp_size")
            and hasattr(self, "part_n_hash_cols")
        ):
            head_sizes = tuple(int(s) for s in args[2])
            num_shards = int(self.tp_size) * int(self.dp_size)
            part_cols = int(self.part_n_hash_cols)
            padded = head_sizes + (0,) * (num_shards * part_cols - len(head_sizes))
            self.max_shard_embeddings = max(
                sum(padded[s * part_cols : (s + 1) * part_cols])
                for s in range(num_shards)
            )
        upstream.set_weight_attrs(self.weight, {"dummy_weight_value": 1.0})
        if self.weight_scale_inv is not None:
            upstream.set_weight_attrs(
                self.weight_scale_inv, {"dummy_weight_value": 127}
            )

    def _allocate_weights(self) -> tuple[torch.Tensor, torch.Tensor]:
        if not self.host_offload:
            return super()._allocate_weights()
        weight = torch.empty(
            self.part_num_embeddings,
            self.dim,
            dtype=torch.float8_e4m3fn,
            device="cpu",
        )
        # Advise MADV_HUGEPAGE before weight loading faults the 12.3 GiB table
        # so Linux allocates 2 MiB transparent hugepages on first touch.
        advise_hugepages(weight)
        scales = torch.empty(
            self.part_num_embeddings,
            self.dim // self.block_size,
            dtype=torch.uint8,
            device="cpu",
        )
        return weight, scales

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


def _pack_bytes_le(byte_tensor: torch.Tensor) -> torch.Tensor:
    assert byte_tensor.dtype == torch.uint8 and byte_tensor.shape[-1] % 4 == 0
    words = byte_tensor.unflatten(-1, (byte_tensor.shape[-1] // 4, 4)).to(torch.int32)
    shifts = torch.arange(0, 32, 8, dtype=torch.int32, device=byte_tensor.device)
    return (words << shifts).sum(dim=-1, dtype=torch.int32)


def _unpack_words_le(words: torch.Tensor) -> torch.Tensor:
    shifts = torch.arange(0, 32, 8, dtype=torch.int32, device=words.device)
    return ((words.unsqueeze(-1) >> shifts) & 0xFF).to(torch.uint8).flatten(-2)


_DP_COLLECTIVE_OPS: dict[
    int,
    tuple[
        Callable[[torch.Tensor], torch.Tensor],
        Callable[[torch.Tensor], torch.Tensor],
    ],
] = {}


def _dp_collective_ops(
    dp_size: int,
) -> tuple[
    Callable[[torch.Tensor], torch.Tensor],
    Callable[[torch.Tensor], torch.Tensor],
]:
    if dp_size in _DP_COLLECTIVE_OPS:
        return _DP_COLLECTIVE_OPS[dp_size]
    from torch_tpu._internal.pallas import jax_op

    mesh = build_ep_mesh(axis_name=EP_AXIS_NAME)
    if mesh is None or mesh.size % dp_size != 0:
        raise RuntimeError(
            f"DP-sharded Engram requires an EP mesh divisible by dp_size={dp_size}"
        )
    groups = (
        [list(range(g, g + dp_size)) for g in range(0, mesh.size, dp_size)]
        if mesh.size > dp_size
        else None
    )
    sharded = P(EP_AXIS_NAME)

    def _gather_local(x: jax.Array) -> jax.Array:
        # Use broadcast + all_to_all rather than lax.all_gather so serving's
        # --xla_tpu_sparse_core_all_gather_offload_min_size_in_bytes=0 does not
        # offload this small int32 collective to SparseCore.
        copies = jnp.broadcast_to(x[None], (dp_size, *x.shape)).reshape(
            dp_size * x.shape[0], *x.shape[1:]
        )
        return lax.all_to_all(
            copies,
            EP_AXIS_NAME,
            split_axis=0,
            concat_axis=0,
            tiled=True,
            axis_index_groups=groups,
        )

    def _wrap(fn):
        return lambda x: jax.shard_map(
            fn, mesh=mesh, in_specs=sharded, out_specs=sharded, check_vma=False
        )(x)

    # pyrefly: ignore[no-matching-overload]
    gather_op = jax_op(
        f"engram_pipeline::gather_hashes_dp{dp_size}",
        _wrap(_gather_local),
        mesh=mesh,
        input_partition_specs=(sharded,),
        output_partition_specs=(sharded,),
    )
    gather_op.register_fake(lambda h: h.new_empty((h.shape[0] * dp_size, *h.shape[1:])))

    # pyrefly: ignore[no-matching-overload]
    exchange_op = jax_op(
        f"engram_pipeline::exchange_rows_dp{dp_size}",
        _wrap(
            lambda x: lax.all_to_all(
                x,
                EP_AXIS_NAME,
                split_axis=0,
                concat_axis=1,
                tiled=True,
                axis_index_groups=groups,
            )
        ),
        mesh=mesh,
        input_partition_specs=(sharded,),
        output_partition_specs=(sharded,),
    )
    exchange_op.register_fake(
        lambda p: p.new_empty((p.shape[0] // dp_size, p.shape[1] * dp_size, p.shape[2]))
    )

    _DP_COLLECTIVE_OPS[dp_size] = (gather_op, exchange_op)
    return gather_op, exchange_op


def gather_dp_engram_hashes(hashes: torch.Tensor, dp_size: int) -> torch.Tensor:
    if dp_size <= 1:
        return hashes
    if hashes.device.type != "tpu":
        raise NotImplementedError(
            "DP-sharded Engram pipeline exchange requires TPU tensors"
        )
    return _dp_collective_ops(dp_size)[0](hashes)


@dataclass(eq=False)
class _HostPrefetchState:
    ticket: IssuedRowTicket | TransferringRowTicket
    clamped_rows: torch.Tensor
    valid_mask: torch.Tensor


class Engram(upstream.Engram):
    """Inherit projections, staging and collective head gather from upstream."""

    _host_channel: HostRowChannel | None
    _host_prefetch: _HostPrefetchState | None = None
    _host_scales: torch.Tensor
    _shard_interval: torch.Tensor

    # Upstream's embed with the TPU row gather; ``embed`` adds the HBM path.
    _device_embed = bind_device_ops(
        upstream.Engram.embed, tensor_model_parallel_all_gather=_gather_engram_rows
    )

    def _create_embedding(self, layout, layer_hash_index):
        embedding = ParallelEngramEmbedding(
            layout.num_embeddings[layer_hash_index],
            layout.head_dim,
            tuple(size for order in layout.primes[layer_hash_index] for size in order),
        )
        # Each table is ~98 GB in one tensor, over the Run:AI streamer's
        # per-tensor memory limit, and a rank keeps only its heads' rows.
        rows = embedding.part_num_embeddings
        layer_id = layout.layer_ids[layer_hash_index]
        for leaf in ("weight", "scale"):
            if rows:
                register_row_slice(
                    f"layers.{layer_id}.engram.embed.{leaf}",
                    embedding.vocab_start_idx,
                    rows,
                )
        return embedding

    def _init_staging(self, max_tokens: int, head_dim: int) -> None:
        vllm_config = get_current_vllm_config_or_none()
        if vllm_config is not None and vllm_config.compilation_config is not None:
            compile_sizes = [
                int(s)
                for s in (vllm_config.compilation_config.compile_sizes or ())
                if isinstance(s, int)
            ]
            if compile_sizes:
                max_tokens = max(max_tokens, *compile_sizes)
        self._host_max_tokens = int(max_tokens)
        if not getattr(self.embed_tokens, "host_offload", False):
            super()._init_staging(max_tokens, head_dim)
        else:
            # Host-offloaded tables are served through HostRowChannel or HBM.
            self._prefetch_stream = None
            self._prefetch_done = None
        self._uses_hbm: bool | None = None
        self._hbm_table: tuple | None = None
        self._hbm_op = None
        self._host_channel = None
        self._host_prefetch = None

    @property
    def uses_hbm_lookup(self) -> bool:
        """``TPU_DEEPSEEK_V41_ENGRAM_HBM``: rows come from the HBM copy of the host
        head shard through ``engram_hbm`` instead of the host pipeline.
        Decided once, after staging and the EP group exist."""
        if self._uses_hbm is None:
            from .engram_hbm import should_use_hbm_lookup

            self._uses_hbm = should_use_hbm_lookup(
                host_offload=bool(getattr(self.embed_tokens, "host_offload", False)),
                dp_size=int(self.embed_tokens.dp_size),
                layer_hash_index=int(self.layer_hash_index),
            )
        return self._uses_hbm

    @property
    def uses_host_channel(self) -> bool:
        return getattr(self, "_host_channel", None) is not None

    @property
    def has_pending_host_prefetch(self) -> bool:
        return self._host_prefetch is not None

    @property
    def has_issued_host_prefetch(self) -> bool:
        return self._host_prefetch is not None and isinstance(
            self._host_prefetch.ticket, IssuedRowTicket
        )

    def close_host_channel(self) -> None:
        channel = getattr(self, "_host_channel", None)
        if channel is not None:
            channel.close()
            self._host_channel = None
            self._host_prefetch = None

    def publish_host_table(
        self,
        *,
        device: torch.device | str | None = None,
        rank: int = 0,
    ) -> bool:
        """Upload the HBM copy or initialize ``HostRowChannel`` for Host lookups."""
        if not getattr(self.embed_tokens, "host_offload", False):
            return False
        if self.uses_hbm_lookup:
            self.upload_hbm_table(device=device)
            return False
        if getattr(self, "_host_channel", None) is None:
            emb = cast(ParallelEngramEmbedding, self.embed_tokens)
            weight, scales = emb._storage()
            raw_weight = weight.data.view(torch.uint8)
            if (
                raw_weight.ndim != 2
                or raw_weight.shape[1] != ROW_BYTES
                or scales.data.ndim != 2
                or scales.data.shape[0] != raw_weight.shape[0]
                or scales.data.shape[1] <= 0
                or ROW_BYTES % scales.data.shape[1] != 0
            ):
                raise ValueError(
                    f"Incompatible Host Engram weight {tuple(raw_weight.shape)} "
                    f"and scale {tuple(scales.data.shape)}"
                )
            num_rows = int(raw_weight.shape[0])
            padded_rows = (
                num_rows
                if emb.max_shard_embeddings is None
                else int(emb.max_shard_embeddings)
            )
            scale_blocks = int(scales.data.shape[1])
            scales_view = scales.data.view(torch.uint8)
            if padded_rows > num_rows:
                scales_src = torch.full(
                    (padded_rows, scale_blocks), _INVALID_SCALE, dtype=torch.uint8
                )
                scales_src[:num_rows].copy_(scales_view)
            else:
                scales_src = scales_view.contiguous()

            target_device = (
                self.q_weight.device if device is None else torch.device(device)
            )
            scales_hbm = scales_src.to(device=target_device)
            del scales_src
            shard_interval = torch.tensor(
                [int(emb.head_start), int(emb.vocab_start_idx), num_rows],
                dtype=torch.int64,
                device=target_device,
            )
            dp_size = int(emb.dp_size)
            if target_device.type == "tpu":
                from torch_tpu._internal import sync

                sync.synchronize([scales_hbm, shard_interval], wait=True)
                if dp_size > 1:
                    _dp_collective_ops(dp_size)

            self.register_buffer("_host_scales", scales_hbm, persistent=False)
            # Keep rank-specific shard bounds in a buffer placeholder rather than
            # Python int literals so every DP rank compiles an identical FX graph.
            self.register_buffer("_shard_interval", shard_interval, persistent=False)
            self._host_channel = HostRowChannel(
                raw_weight.contiguous(),
                max_rows=self._host_max_tokens * dp_size * int(emb.part_n_hash_cols),
                device=target_device,
                rank=rank,
            )
            logger.info(
                "[DSV41] Engram Host pipeline table: layer=%d heads=[%d, %d) "
                "rows=%d (padded=%d) max_tokens=%d scales_hbm_mib=%.1f",
                self.layer_hash_index,
                emb.head_start,
                emb.head_start + emb.part_n_hash_cols,
                num_rows,
                padded_rows,
                self._host_max_tokens,
                scales_hbm.nbytes / (1024**2),
            )
        return True

    def _select_local_rows(
        self, hash_ids: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        emb = cast(ParallelEngramEmbedding, self.embed_tokens)
        head_start, vocab_start, vocab_count = (
            self._shard_interval[0],
            self._shard_interval[1],
            self._shard_interval[2],
        )
        local_heads = int(emb.part_n_hash_cols)
        n_hash_cols = int(emb.n_hash_cols)
        heads = (
            torch.arange(local_heads, device=hash_ids.device, dtype=torch.int64)
            + head_start
        )
        selected = hash_ids[:, heads.clamp(max=n_hash_cols - 1)].to(torch.int64)
        valid = (
            (heads < n_hash_cols).unsqueeze(0)
            & (selected >= vocab_start)
            & (selected < vocab_start + vocab_count)
        )
        return torch.where(valid, selected - vocab_start, 0).to(torch.int32), valid

    def prefetch_host(
        self, hash_ids: torch.Tensor, *, before: torch.Tensor
    ) -> torch.Tensor:
        """Stage 0: dispatch Host row gather before compute Window 1."""
        channel = getattr(self, "_host_channel", None)
        if channel is None:
            raise RuntimeError(
                "prefetch_host called without an initialized Host channel"
            )
        if self._host_prefetch is not None:
            raise RuntimeError(
                "prefetch_host called while a prefetch is already pending"
            )
        if hash_ids.ndim != 2:
            raise ValueError(
                f"Engram.prefetch_host expects 2-D hashes, got {tuple(hash_ids.shape)}"
            )
        clamped, valid = self._select_local_rows(hash_ids)
        ticket, ordered = channel.issue(clamped.reshape(-1), before=before)
        self._host_prefetch = _HostPrefetchState(ticket, clamped, valid)
        return ordered

    def prefetch_h2d(self, *, after: torch.Tensor) -> torch.Tensor:
        """Stage 1: confirm Host gather completion and launch HOST -> HBM DMA."""
        state = self._host_prefetch
        if state is None:
            raise RuntimeError("prefetch_h2d called before prefetch_host()")
        if not isinstance(state.ticket, IssuedRowTicket):
            raise RuntimeError("prefetch_h2d called more than once for one step")
        xfer, ordered = state.ticket.start_h2d(after=after)
        self._host_prefetch = _HostPrefetchState(
            xfer, state.clamped_rows, state.valid_mask
        )
        return ordered

    def _finish_host_prefetch(
        self, *, after: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        state = self._host_prefetch
        self._host_prefetch = None
        if state is None:
            raise RuntimeError(
                "Host-offloaded Engram forward called before prefetch_host()"
            )
        ticket = state.ticket
        if isinstance(ticket, IssuedRowTicket):
            ticket, after = ticket.start_h2d(after=after)
        raw_words, ordered = ticket.wait(after=after)

        emb = cast(ParallelEngramEmbedding, self.embed_tokens)
        local_heads = int(emb.part_n_hash_cols)
        n_hash_cols = int(emb.n_hash_cols)
        dp_size = int(emb.dp_size)
        block_size = int(emb.block_size)
        scale_blocks = int(self._host_scales.shape[1])

        raw_words_3d = raw_words.reshape(
            state.clamped_rows.shape[0], local_heads, ROW_WORDS
        )
        local_scales = self._host_scales[state.clamped_rows.to(torch.int64)]
        masked_scales = torch.where(
            state.valid_mask.unsqueeze(-1),
            local_scales,
            torch.full_like(local_scales, _INVALID_SCALE),
        )
        if dp_size > 1:
            pad_bytes = (-scale_blocks) % 4
            if pad_bytes:
                masked_scales = torch.nn.functional.pad(
                    masked_scales, (0, pad_bytes), value=_INVALID_SCALE
                )
            packed = torch.cat((raw_words_3d, _pack_bytes_le(masked_scales)), dim=-1)
            exchanged = _dp_collective_ops(dp_size)[1](packed)[:, :n_hash_cols]
            raw_bytes = _unpack_words_le(exchanged[..., :ROW_WORDS])
            scales = _unpack_words_le(exchanged[..., ROW_WORDS:])[..., :scale_blocks]
            return dequant_fp8_rows(raw_bytes, scales, block_size), ordered
        return (
            dequant_fp8_rows(_unpack_words_le(raw_words_3d), masked_scales, block_size),
            ordered,
        )

    def upload_hbm_table(self, *, device: torch.device | str | None = None):
        """Copy this rank's host head shard to HBM once; returns
        (table, scales, shard metadata, rows per rank)."""
        if self._hbm_table is not None:
            return self._hbm_table
        from vllm_torchtpu.distributed.ep_mesh import ep_mesh_index

        from .engram_hbm import build_lookup_op, gather_shard_meta, upload_table

        emb = self.embed_tokens
        weight, scales = emb._storage()
        meta = gather_shard_meta(
            int(emb.head_start),
            int(emb.vocab_start_idx),
            int(emb.vocab_end_idx),
            int(weight.shape[0]),
        )
        rows = max(m[3] for m in meta)
        target_device = self.q_weight.device if device is None else torch.device(device)
        table, table_scales = upload_table(weight, scales, target_device, rows)
        self._hbm_table = (table, table_scales, meta, rows)
        # Buffers, so the compiled stage that calls the lookup takes them as
        # module state; non-persistent, so they never enter the state dict.
        self.register_buffer("_hbm_raw_table", table, persistent=False)
        self.register_buffer("_hbm_scale_table", table_scales, persistent=False)
        self.register_buffer(
            "_hbm_rank_index",
            torch.tensor(
                [[cast(int, ep_mesh_index())]],
                dtype=torch.int32,
                device=target_device,
            ),
            persistent=False,
        )
        self._hbm_op = build_lookup_op(
            int(self.layer_hash_index),
            int(emb.n_hash_cols),
            int(emb.part_n_hash_cols),
            rows,
            int(emb.dim),
            int(emb.block_size),
            int(emb.dp_size),
            meta,
        )
        logger.info(
            "[DSV41] Engram HBM table: layer=%d rows/rank=%d bytes=%d",
            self.layer_hash_index,
            rows,
            table.numel() + table_scales.numel(),
        )
        return self._hbm_table

    def _hbm_lookup(self, hash_ids: torch.Tensor) -> torch.Tensor:
        """This step's rows, looked up from HBM inside the compiled stage."""
        assert self._hbm_op is not None, "upload_hbm_table() runs at load"
        return self._hbm_op(
            hash_ids.to(torch.int32),
            self._hbm_raw_table,
            self._hbm_scale_table,
            self._hbm_rank_index,
        )

    def _rows_for(self, hash_ids: torch.Tensor) -> torch.Tensor:
        if getattr(self.embed_tokens, "host_offload", False) and self.uses_hbm_lookup:
            return self._hbm_lookup(hash_ids)
        return self._ready_rows(hash_ids.shape[0])

    def embed(self, hash_ids: torch.Tensor) -> torch.Tensor:
        if getattr(self.embed_tokens, "host_offload", False) and self.uses_hbm_lookup:
            return self._hbm_lookup(hash_ids)[:, : self.embed_tokens.n_hash_cols]
        return self._device_embed(hash_ids)

    def _sp_embed_from_rows(self, rows: torch.Tensor) -> torch.Tensor:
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

    def _sp_embed(self, hash_ids):
        """Rows for this rank's SP token chunk with all hash heads."""
        return Engram._sp_embed_from_rows(self, Engram._rows_for(self, hash_ids))

    def forward(self, hidden_states, hash_ids, token_mask=None):
        host_rows: torch.Tensor | None = None
        if self.uses_host_channel:
            host_rows, hidden_states = self._finish_host_prefetch(after=hidden_states)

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
            embedded = (
                self._sp_embed_from_rows(host_rows)
                if host_rows is not None
                else self._sp_embed(hash_ids)
            )
        elif host_rows is not None:
            embedded = host_rows[:, : self.embed_tokens.n_hash_cols]
        else:
            embedded = self.embed(hash_ids)
        kv = self.wkv(embedded.flatten(-2))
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
