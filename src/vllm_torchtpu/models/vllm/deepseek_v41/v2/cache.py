"""V4.1 paged cache allocation, row addressing and mutation."""

import math
from dataclasses import dataclass, field
from typing import Any, Protocol, cast

import jax
import torch
from vllm.v1.worker.utils import allocate_kv_cache as allocate_upstream_kv_cache

from vllm_torchtpu import envs
from vllm_torchtpu.kernels.deepseek_v4.csa_cache_layout import ROW_WORDS
from vllm_torchtpu.kernels.deepseek_v41.tile_scatter import tile_scatter

ROW_BYTES = ROW_WORDS * 4
# CSA2 reads and publishes BF16 SWA in 64-token word-pool pages (64 KiB).
SWA_PAGE_TOKENS = 64
SWA_PAGE_BYTES = SWA_PAGE_TOKENS * 512 * 2


def block_stride_alignment(block_size: int) -> int:
    """Block stride unit declared by every V4.1 cache spec.

    CSA2 addresses SWA pages and ratio-1 FP8 main pages (one 512-byte record
    per token) in whole pages, so the shared block stride is a multiple of
    both. One value for every spec keeps the cache groups mergeable.
    """
    return math.lcm(SWA_PAGE_BYTES, block_size * ROW_BYTES)


# TPU7x SparseCore hardware addressing limit: a single HBM tensor passed to
# SparseCore (`csa_gather` on the shared `int32[rows, 128]` main KV pool) must
# not exceed 16 GiB (1 << 34 = 17,179,869,184 bytes). Leave 64 MiB of page
# alignment headroom below 16 GiB when sizing the shared backing pool.
SPARSECORE_MAX_POOL_BYTES = (16 << 30) - (64 << 20)
SPARSECORE_MAX_POOL_BANKS = 2
SPARSECORE_MIN_SECOND_BANK_BYTES = SPARSECORE_MAX_POOL_BYTES // 4

RawCachePool = torch.Tensor | tuple[torch.Tensor, torch.Tensor]


def uses_csa2_scale_companion(vllm_config) -> bool:
    return "DeepseekV41ForCausalLM" in (
        vllm_config.model_config.hf_config.architectures or []
    ) and str(vllm_config.cache_config.cache_dtype).startswith("fp8")


def reserve_scale_companion(vllm_config, available: int, *, auto: bool = False) -> int:
    """Leave room for the CSA2 FP32 scale companion (one scale per 512-byte
    pool row) and cap at SparseCore's 2-bank pool limit.

    Under the Raiden KV manager the two banks split each block by page offset
    (`_raiden_layer_banks`), so they are equal and any pool past one bank
    splits, but only for an explicit `--kv-cache-memory-bytes`.
    """
    if not uses_csa2_scale_companion(vllm_config):
        return available
    if auto and available > 0:
        # Keep five fractional budget bits: rounding loses less than 1/32
        # while small HBM measurement changes share the same compiled KV shape.
        # At 32--64 GiB this gives 1-GiB steps, before reserving scale bytes.
        quantum = 1 << max(0, available.bit_length() - 6)
        available = available // quantum * quantum
    main_budget = available * (ROW_BYTES // 4) // (ROW_BYTES // 4 + 1)
    if envs.TPU_USE_RAIDEN_KV_CACHE_MANAGER:
        # The profile run's free HBM does not cover the warm-up peak once
        # the pool grows past one bank (on the DSv4.1 P/D prefill at
        # utilization 0.85, ~0.6 GiB would be left), so only an explicit
        # budget takes the second bank.
        if auto:
            return min(main_budget, SPARSECORE_MAX_POOL_BYTES)
    elif main_budget < SPARSECORE_MAX_POOL_BYTES + SPARSECORE_MIN_SECOND_BANK_BYTES:
        return min(main_budget, SPARSECORE_MAX_POOL_BYTES)
    return min(
        main_budget,
        SPARSECORE_MAX_POOL_BANKS * SPARSECORE_MAX_POOL_BYTES,
    )


@dataclass
class MaterializedNativeKVCache:
    kv_caches: dict[str, torch.Tensor]
    raw_tensors: list[torch.Tensor]
    native_raw_cache: dict[str, RawCachePool] = field(default_factory=dict)
    native_cache_layouts: dict[str, tuple] = field(default_factory=dict)
    scale_pools: dict[str, RawCachePool] = field(default_factory=dict)
    # (family, bank, num_banks) of each raw tensor: a family is one unsplit
    # pool (or its scale companion); the Raiden offset banks of a pool past
    # one SparseCore bank are banks 0 and 1 of one family. Empty when a
    # layer's pages span tensors (banks split by block id).
    raw_banks: tuple[tuple[int, int, int], ...] = ()
    # Attention modules resolved to the CSA2 kernels. Their SWA companions are
    # written in token pairs (`write_swa_word_pool`): tokens 2p and 2p + 1 of
    # a page share four 512-byte word rows, not two 1024-byte token rows.
    csa2_layers: frozenset[str] = frozenset()
    # SWA cache layers whose module carries `_tpu_swa_words=True`: the exact
    # per-layer flag `PagedCacheRows.write` branches on. With an FP8 KV cache
    # every V4.1 layer sets it; other layers write token-major 1024-byte rows.
    swa_word_layers: frozenset[str] = frozenset()


def native_cache_view(raw, shape, dtype, block_stride_bytes, offset_bytes):
    """Express a native block-compact view with compositional view operations.

    Unlike as_strided followed by a dtype view, these operations can be
    functionalized when a compiled model mutates several views of one pool.
    """
    page_offset = offset_bytes % block_stride_bytes
    pool_offset = offset_bytes - page_offset
    page_bytes = math.prod(shape[1:]) * dtype.itemsize
    pages = raw[pool_offset : pool_offset + shape[0] * block_stride_bytes].reshape(
        shape[0], block_stride_bytes
    )
    return pages[:, page_offset : page_offset + page_bytes].view(dtype).reshape(shape)


def _raiden_layer_banks(
    kv_cache_config, views, block_stride_bytes: int
) -> dict[str, tuple[int, int]]:
    """(bank, page 0 offset in the bank) of every layer of a two-bank pool.

    Bank b holds bytes [b * half, (b + 1) * half) of every block, half being
    half the block stride, so each layer's pages sit in one bank tensor at
    stride half. Raiden needs this: it describes each layer as one pool
    inside one storage, and a split by block id would give a layer two.
    Cache groups draw disjoint block ids, so overlaid groups split
    independently of one another; within a group no page may cross half.
    """
    specs = {}
    for group in kv_cache_config.kv_cache_groups:
        per_layer = getattr(group.kv_cache_spec, "kv_cache_specs", None)
        for name in group.layer_names:
            specs[name] = per_layer[name] if per_layer else group.kv_cache_spec
    half, odd = divmod(block_stride_bytes, 2)
    # Shifting a page down by `half` keeps it on a multiple of its own size,
    # which CSA2's whole-page addressing needs (`block_stride_alignment`).
    alignment = math.lcm(
        *(getattr(specs[name], "block_stride_alignment", None) or 1 for name in views)
    )
    hint = "; pass a --kv-cache-memory-bytes of at most one SparseCore bank"
    if odd or half % alignment:
        raise ValueError(
            f"Block stride {block_stride_bytes} does not split into two banks "
            f"aligned to {alignment} bytes{hint}"
        )
    banks = {}
    for name, view in views.items():
        itemsize = view.element_size()
        if view.stride(0) * itemsize != block_stride_bytes:
            raise ValueError(
                f"KV cache layer {name} pages at stride "
                f"{view.stride(0) * itemsize}, not the block stride "
                f"{block_stride_bytes}: two banks need a block-outer layout{hint}"
            )
        start = view.storage_offset() * itemsize
        page_bytes = max(
            specs[name].page_size_bytes, math.prod(view.shape[1:]) * itemsize
        )
        bank = start // half
        if bank >= SPARSECORE_MAX_POOL_BANKS or start + page_bytes > (bank + 1) * half:
            raise ValueError(
                f"KV cache layer {name} page [{start}, {start + page_bytes}) "
                f"crosses the bank boundary at {half} bytes{hint}"
            )
        banks[name] = (bank, start - bank * half)
    return banks


def materialize_upstream_kv_cache(
    kv_cache_config,
    device,
    layout,
    *,
    word_rows=False,
    csa2_layers: frozenset[str] = frozenset(),
    swa_word_layers: frozenset[str] = frozenset(),
) -> MaterializedNativeKVCache:
    """Keep upstream placements, with one TPU input per shared physical region."""
    from vllm_torchtpu.kv_cache_materializer import layer_to_pool_index

    views = allocate_upstream_kv_cache(kv_cache_config, torch.device("meta"), layout)
    if not views:
        return MaterializedNativeKVCache({}, [])
    sizes = {tensor.size for tensor in kv_cache_config.kv_cache_tensors}
    assert len(sizes) == 1
    backing_bytes = sizes.pop()
    if layout.is_layer_compact:
        # Reuse the same physical-region split as the hybrid attention/Mamba
        # path. Overlaid groups keep one owner, while unrelated layers no
        # longer functionalize mutations of the entire model cache.
        pool_indices = layer_to_pool_index(kv_cache_config)
        pool_bytes = kv_cache_config.num_blocks * max(
            group.kv_cache_spec.page_size_bytes
            for group in kv_cache_config.kv_cache_groups
        )
    else:
        pool_indices = dict.fromkeys(views, 0)
        pool_bytes = backing_bytes
    # Use DSV4's native 128-word rows at the kernel boundary. Allocate
    # in that layout: reshaping a flat byte pool inside XLA copies the
    # entire pool on every read, even when only a few rows are requested.
    if word_rows:
        assert pool_bytes % ROW_BYTES == 0, pool_bytes
    num_pools = backing_bytes // pool_bytes
    split_banks = word_rows and pool_bytes > SPARSECORE_MAX_POOL_BYTES
    offset_banks = split_banks and envs.TPU_USE_RAIDEN_KV_CACHE_MANAGER
    if offset_banks:
        # Banks split by page offset: every layer stays in one tensor.
        if num_pools != 1:
            raise ValueError(
                "Raiden two-bank KV pools need one block-outer pool; "
                f"got {num_pools} pools under layout {layout.name}"
            )
        block_stride_bytes = pool_bytes // kv_cache_config.num_blocks
        bank_stride = block_stride_bytes // 2
        assert bank_stride % ROW_BYTES == 0, bank_stride
        placements = {
            name: (bank, bank_stride, offset)
            for name, (bank, offset) in _raiden_layer_banks(
                kv_cache_config, views, block_stride_bytes
            ).items()
        }
        pool_indices = {name: bank for name, (bank, _, _) in placements.items()}
        pool_bytes = bank_stride * kv_cache_config.num_blocks
        num_pools = SPARSECORE_MAX_POOL_BANKS
        if pool_bytes > SPARSECORE_MAX_POOL_BYTES:
            raise ValueError(
                f"KV pool bank of {pool_bytes} bytes exceeds one SparseCore bank; "
                "pass a --kv-cache-memory-bytes of at most two banks"
            )
    else:
        # Per layer: (pool index, page stride, page 0 offset in that pool).
        placements = {
            name: (
                pool_indices[name],
                view.stride(0) * view.element_size(),
                view.storage_offset() * view.element_size()
                - pool_indices[name] * pool_bytes,
            )
            for name, view in views.items()
        }
    if split_banks and not offset_banks:
        # Banks split by block id: a layer's pages span both tensors.
        num_blocks = kv_cache_config.num_blocks
        block_stride_bytes = pool_bytes // num_blocks
        block_rows = block_stride_bytes // ROW_BYTES
        lo_blocks = SPARSECORE_MAX_POOL_BYTES // block_stride_bytes
        hi_blocks = num_blocks - lo_blocks
        lo_rows = lo_blocks * block_rows
        hi_rows = hi_blocks * block_rows
        assert max(lo_rows, hi_rows) * ROW_BYTES <= SPARSECORE_MAX_POOL_BYTES
        pool_owners: list[RawCachePool] = [
            (
                torch.zeros((lo_rows, ROW_WORDS), dtype=torch.int32, device=device),
                torch.zeros((hi_rows, ROW_WORDS), dtype=torch.int32, device=device),
            )
            for _ in range(num_pools)
        ]
        raw_tensors = [
            bank
            for pair in cast(list[tuple[torch.Tensor, torch.Tensor]], pool_owners)
            for bank in pair
        ]
        raw_banks: tuple[tuple[int, int, int], ...] = ()
    else:
        pool_rows = pool_bytes // ROW_BYTES
        if word_rows and envs.TPU_USE_RAIDEN_KV_CACHE_MANAGER:
            # Pad the leading row dimension to a multiple of 1024 so 1D FP32
            # CSA2 scale companions (which TPU tiles to 1024 elements) have
            # zero device-side tile padding and satisfy Raiden's
            # `physical_size % major_dim_size == 0` invariant for any block count.
            pool_rows = ((pool_rows + 1023) // 1024) * 1024
        raw_tensors = [
            torch.zeros(
                (pool_rows, ROW_WORDS) if word_rows else (pool_bytes,),
                dtype=torch.int32 if word_rows else torch.int8,
                device=device,
            )
            for _ in range(num_pools)
        ]
        pool_owners = list(raw_tensors)
        raw_banks = tuple(
            (0, index, num_pools) if offset_banks else (index, 0, 1)
            for index in range(num_pools)
        )
    caches = {}
    native_raw_cache: dict[str, RawCachePool] = {}
    native_cache_layouts = {}
    for name, view in views.items():
        assert view.ndim == 4 and view.shape[1] == 1
        assert view.stride(-1) == 1 and view.stride(-2) == view.shape[-1]
        pool_index, stride_bytes, offset_bytes = placements[name]
        owner = pool_owners[pool_index]
        native_raw_cache[name] = owner
        native_cache_layouts[name] = (
            (view.shape[0], *view.shape[2:]),
            view.dtype,
            stride_bytes,
            offset_bytes,
        )
        if isinstance(owner, tuple):
            single_page = native_cache_view(
                owner[0].view(torch.int8).flatten(),
                (1, *view.shape[1:]),
                view.dtype,
                stride_bytes,
                offset_bytes % stride_bytes,
            )
            caches[name] = single_page.expand(tuple(view.shape))
        else:
            caches[name] = native_cache_view(
                owner.view(torch.int8).flatten(),
                tuple(view.shape),
                view.dtype,
                stride_bytes,
                offset_bytes,
            )
    # FP8 main KV layers (512-byte CSA2 records) keep one FP32 scale per pool
    # row in a companion, budgeted by `reserve_scale_companion`. The indexer
    # has its own 132-byte FP8 record (including scale), so it must not
    # receive a scale companion.
    fp8_layers = [
        name
        for name, view in views.items()
        if view.dtype == torch.uint8 and view.shape[-1] == ROW_BYTES
    ]
    scale_pools: dict[str, RawCachePool] = {}
    if fp8_layers:
        assert word_rows

        def scale_owner(owner):
            if isinstance(owner, tuple):
                return tuple(
                    torch.zeros((bank.shape[0],), dtype=torch.float32, device=device)
                    for bank in owner
                )
            return torch.zeros((owner.shape[0],), dtype=torch.float32, device=device)

        scale_owners = [scale_owner(owner) for owner in pool_owners]
        scale_pools = {name: scale_owners[pool_indices[name]] for name in fp8_layers}
        raw_tensors += [
            bank
            for owner in scale_owners
            for bank in (owner if isinstance(owner, tuple) else (owner,))
        ]
        if raw_banks:
            # The scale companions mirror their pools, one family above them.
            families = 1 + max(family for family, _, _ in raw_banks)
            raw_banks += tuple(
                (families + family, bank, banks) for family, bank, banks in raw_banks
            )
    return MaterializedNativeKVCache(
        kv_caches=caches,
        raw_tensors=raw_tensors,
        native_raw_cache=native_raw_cache,
        native_cache_layouts=native_cache_layouts,
        scale_pools=scale_pools,
        raw_banks=raw_banks,
        csa2_layers=frozenset(csa2_layers),
        swa_word_layers=frozenset(swa_word_layers),
    )


_read_values_op = None
_read_values_2bank_op = None
_write_op = None
_write_tiles_op = None
_write_values_op = None
_write_values_after_op = None
_encode_csa2_op = None


class _CacheBinding(Protocol):
    def bind_kv_cache(self, cache: Any) -> None: ...


class PagedCacheRows:
    """Map upstream pages to physical record indices, as in DSV4.

    The shared owner stays in DSV4's native int32[..., 128] layout. Only
    gathered records are reinterpreted. Byte geometry is converted once to
    record units, before any device arithmetic or int32 index conversion.
    """

    def __init__(
        self,
        raw,
        layout,
        scale=None,
        swa_words=False,
    ):
        self.scale, self.scale_hi = scale if isinstance(scale, tuple) else (scale, None)
        self.swa_words = swa_words
        if isinstance(raw, tuple):
            if len(raw) != 2:
                raise ValueError("Split native cache requires exactly two banks")
            self.raw, self.raw_hi = raw
        else:
            self.raw, self.raw_hi = raw, None
        self.shape, self.dtype, stride_bytes, offset_bytes = layout
        self.row_bytes = math.prod(self.shape[2:]) * self.dtype.itemsize
        banks = (self.raw,) if self.raw_hi is None else (self.raw, self.raw_hi)
        if any(
            bank.dtype != torch.int32 or bank.ndim != 2 or bank.shape[1] != ROW_WORDS
            for bank in banks
        ):
            raise ValueError("Native cache requires DSV4 int32[..., 128] word rows")
        if self.dtype not in (torch.bfloat16, torch.float32, torch.uint8):
            raise ValueError("Native cache records must be BF16, FP32 or FP8 bytes")
        if self.dtype == torch.uint8 and self.scale is None:
            raise ValueError("FP8 records are one pool row plus a CSA2 scale")
        if self.row_bytes % 4 or (
            self.row_bytes % ROW_BYTES and ROW_BYTES % self.row_bytes
        ):
            raise ValueError("Cache records must divide or be a multiple of 512 bytes")
        if (
            stride_bytes % self.row_bytes
            or offset_bytes % self.row_bytes
            or self.raw.nbytes % self.row_bytes
        ):
            raise ValueError("Cache pages must be record-aligned")
        self.total_rows = self.raw.shape[0] + (
            0 if self.raw_hi is None else self.raw_hi.shape[0]
        )
        total_bytes = self.raw.nbytes + (
            0 if self.raw_hi is None else self.raw_hi.nbytes
        )
        if (
            max(self.total_rows, total_bytes // self.row_bytes)
            > torch.iinfo(torch.int32).max
        ):
            raise ValueError("Native cache row counts must fit int32")
        self.bank_records = self.raw.nbytes // self.row_bytes
        self.page_stride = stride_bytes // self.row_bytes
        self.row_offset = offset_bytes // self.row_bytes
        if self.scale is not None:
            if self.dtype != torch.uint8 or self.row_bytes != ROW_BYTES:
                raise ValueError("CSA2 scale companion requires 512-byte main records")
            scale_banks = (
                (self.scale,) if self.scale_hi is None else (self.scale, self.scale_hi)
            )
            if len(scale_banks) != len(banks) or any(
                s.dtype != torch.float32 or s.shape != b.shape[:1]
                for b, s in zip(banks, scale_banks)
            ):
                raise ValueError("CSA2 scales must match each physical main owner")
        if self.swa_words and (
            self.dtype != torch.bfloat16
            or self.row_bytes != 1024
            or self.row_offset % self.shape[1]
            or self.page_stride % self.shape[1]
            or any(bank.shape[0] % (2 * self.shape[1]) for bank in banks)
        ):
            raise ValueError("CSA2 SWA owners must preserve whole word-row pages")

    def numel(self):
        return math.prod(self.shape)

    def row_indices(self, slots):
        return (
            self.row_offset
            + slots // self.shape[1] * self.page_stride
            + slots % self.shape[1]
        )

    def pages(self, block_table):
        """``block_table`` as pages of ``shape[1]`` raw rows, or None if unaligned.

        Page ``p`` is raw rows ``[p * shape[1], (p + 1) * shape[1])``.
        """
        rows = self.shape[1]
        if (
            rows % 4
            or self.row_offset % rows
            or self.page_stride % rows
            or self.raw.shape[0] % rows
            or (self.raw_hi is not None and self.raw_hi.shape[0] % rows)
        ):
            return None
        return block_table * (self.page_stride // rows) + self.row_offset // rows

    def copy_raw(self, updated):
        if self.raw_hi is None:
            self.raw.copy_(updated)
        else:
            updated_lo, updated_hi = updated
            self.raw.copy_(updated_lo)
            self.raw_hi.copy_(updated_hi)

    def __getitem__(self, indices):
        blocks, rows = indices
        records = self.row_indices(blocks * self.shape[1] + rows)
        read_records = records // 2 if self.swa_words else records
        row_bytes = self.row_bytes * (2 if self.swa_words else 1)
        bank_records = self.bank_records // (2 if self.swa_words else 1)
        if self.raw.device.type == "cpu":
            pool = self.raw.view(torch.int8).reshape(-1, row_bytes)
            if self.raw_hi is None:
                selected = pool[read_records.long()]
            else:
                pool_hi = self.raw_hi.view(torch.int8).reshape(-1, row_bytes)
                rec = read_records.long()
                in_hi = rec >= bank_records
                lo_idx = rec.masked_fill(in_hi, 0)
                hi_idx = (rec - bank_records).masked_fill(~in_hi, 0)
                selected = torch.where(
                    in_hi.unsqueeze(-1), pool_hi[hi_idx], pool[lo_idx]
                )
            values = selected.contiguous().view(self.dtype)
            if self.swa_words:
                values = values.reshape(*records.shape, 512, 2).gather(
                    -1, (records % 2)[..., None, None].expand(*records.shape, 512, 1)
                )
            return values.reshape(*records.shape, *self.shape[2:])
        elem_count = row_bytes // self.dtype.itemsize
        is_fp32 = self.dtype == torch.float32
        if self.raw_hi is None:
            assert _read_values_op is not None
            gathered = _read_values_op(
                self.raw,
                read_records.flatten().int(),
                elem_count,
                is_fp32,
            )
        else:
            assert _read_values_2bank_op is not None
            gathered = _read_values_2bank_op(
                self.raw,
                self.raw_hi,
                read_records.flatten().int(),
                elem_count,
                is_fp32,
            )
        if self.swa_words:
            gathered = gathered.reshape(*records.shape, 512, 2).gather(
                -1, (records % 2)[..., None, None].expand(*records.shape, 512, 1)
            )
        return gathered.reshape(*records.shape, *self.shape[2:])

    def write(self, slots, values, after=None):
        """``after`` (optional) must be computed before the in-place write."""
        records = self.row_indices(slots.clamp(min=0)).masked_fill(slots < 0, -1)
        if self.swa_words and self.raw.device.type != "cpu":
            if after is not None:
                raise NotImplementedError(
                    "CSA2 SWA publication does not accept deferred-write dependencies"
                )
            from .csa2_adapter import publish_swa

            publish_swa(self, records, values.to(torch.bfloat16).reshape(-1, 512))
            return
        if self.dtype == torch.uint8:
            self._write_fp8(records, values)
            return
        values = values.to(self.dtype).reshape(
            slots.shape[0], self.row_bytes // self.dtype.itemsize
        )
        if self.raw.device.type == "cpu":
            if self.swa_words:
                bits = values.view(torch.int16).to(torch.int32).bitwise_and(65535)
                base = 0
                for bank in (
                    (self.raw,) if self.raw_hi is None else (self.raw, self.raw_hi)
                ):
                    pairs = bank.reshape(-1, 512)
                    capacity = bank.shape[0] // 2
                    for parity in (0, 1):
                        valid = (
                            (records >= max(base, self.shape[1]))
                            & (records < base + capacity)
                            & (records % 2 == parity)
                        )
                        indices = (records[valid] - base) // 2
                        shift = parity * 16
                        mask = 65535 if parity == 0 else -65536
                        pairs[indices] = (pairs[indices] & ~mask) | (
                            bits[valid] << shift
                        )
                    base += capacity
                return
            pool = self.raw.view(torch.int8).reshape(-1, self.row_bytes)
            valid = (slots >= 0) & (
                True if self.raw_hi is None else (records < self.bank_records)
            )
            pool.index_copy_(
                0, records[valid].long(), values[valid].contiguous().view(torch.int8)
            )
            if self.raw_hi is not None:
                pool_hi = self.raw_hi.view(torch.int8).reshape(-1, self.row_bytes)
                valid_hi = (slots >= 0) & (records >= self.bank_records)
                pool_hi.index_copy_(
                    0,
                    (records[valid_hi] - self.bank_records).long(),
                    values[valid_hi].contiguous().view(torch.int8),
                )
            return
        rec_lo = records.int()
        if after is not None:
            assert _write_values_after_op is not None
            self.raw.copy_(_write_values_after_op(self.raw, rec_lo, values, after))
            if self.raw_hi is not None:
                rec_hi = torch.where(
                    rec_lo >= self.bank_records, rec_lo - self.bank_records, -1
                )
                self.raw_hi.copy_(
                    _write_values_after_op(self.raw_hi, rec_hi, values, after)
                )
        else:
            assert _write_values_op is not None
            self.raw.copy_(_write_values_op(self.raw, rec_lo, values))
            if self.raw_hi is not None:
                rec_hi = torch.where(
                    rec_lo >= self.bank_records, rec_lo - self.bank_records, -1
                )
                self.raw_hi.copy_(_write_values_op(self.raw_hi, rec_hi, values))

    def _write_fp8(self, records, values):
        """CSA2-encode post-RoPE BF16 latents into word rows and FP32 scales.

        The unfused writers (TP > 1) publish the same format as the fused
        compressor, so every attention path reads one cache layout.
        """
        assert self.scale is not None
        latent = values.to(torch.bfloat16).reshape(-1, 512)
        if self.raw.device.type == "cpu":
            import numpy as np

            from vllm_torchtpu.kernels.deepseek_v41.csa2.cache import encode_csa2_kv

            words, scales = (
                torch.from_numpy(np.array(array))
                for array in encode_csa2_kv(
                    jax.numpy.asarray(latent.float().numpy(), jax.numpy.bfloat16)
                )
            )
            base = 0
            for raw, scale in (
                ((self.raw, self.scale),)
                if self.raw_hi is None
                else ((self.raw, self.scale), (self.raw_hi, self.scale_hi))
            ):
                assert scale is not None
                valid = (records >= base) & (records < base + raw.shape[0])
                rows = (records[valid] - base).long()
                raw.index_copy_(0, rows, words[valid])
                scale.index_copy_(0, rows, scales[valid])
                base += raw.shape[0]
            return
        from .csa2_adapter import publish_main

        assert _encode_csa2_op is not None
        words, scales = _encode_csa2_op(latent)
        publish_main(self, records, words, scales)


class NativeCacheView:
    """Expose each shared physical pool once, deriving layer views in the graph."""

    tpu_native_kv = True

    @property
    def kv_cache(self):
        raw = getattr(self, "_tpu_raw_cache", None)
        if torch.compiler.is_compiling() and raw is not None:
            return PagedCacheRows(
                raw,
                self._tpu_cache_layout,
                getattr(self, "_tpu_scale_pool", None),
                getattr(self, "_tpu_swa_words", False),
            )
        return self._bound_cache

    @kv_cache.setter
    def kv_cache(self, cache):
        self._bound_cache = cache

    def bind_kv_cache(self, cache, *, raw_cache=None, layout=None, scale_pool=None):
        cast(_CacheBinding, super()).bind_kv_cache(cache)
        self._tpu_raw_cache = raw_cache
        self._tpu_scale_pool = scale_pool
        if layout is not None:
            self._tpu_cache_layout = layout
            return
        raw_tensor = raw_cache[0] if isinstance(raw_cache, tuple) else raw_cache
        if raw_tensor is not None and raw_tensor.device.type != "cpu":
            raise ValueError("TPU native caches require explicit allocator layout")
        view = self._bound_cache
        self._tpu_cache_layout = (
            tuple(view.shape),
            view.dtype,
            view.stride(0) * view.element_size(),
            view.storage_offset() * view.element_size(),
        )


def _scatter_rows(cache: jax.Array, slots: jax.Array, values: jax.Array) -> jax.Array:
    import jax.numpy as jnp

    # Invalid/padded tokens must drop their write, not alias the last row.
    rows = cache.reshape((-1, *values.shape[1:]))
    slots = jnp.where(slots >= 0, slots, rows.shape[0])
    return rows.at[slots].set(values, mode="drop").reshape(cache.shape)


def _has_hi_bank(cache) -> bool:
    return "raw_hi" in getattr(cache, "__dict__", {}) and cache.raw_hi is not None


def _cache_num_rows(cache: jax.Array | tuple[jax.Array, jax.Array]) -> int:
    import jax.numpy as jnp

    if isinstance(cache, tuple):
        cache_lo, cache_hi = cache
        assert cache_lo.dtype == cache_hi.dtype == jnp.int32
        assert cache_lo.shape[1] == cache_hi.shape[1] == ROW_WORDS
        return cache_lo.shape[0] + cache_hi.shape[0]
    assert cache.dtype == jnp.int32 and cache.shape[1] == ROW_WORDS
    return cache.shape[0]


def _gather_raw_rows(
    cache: jax.Array | tuple[jax.Array, jax.Array], indices: jax.Array
) -> jax.Array:
    import jax.numpy as jnp

    if not isinstance(cache, tuple):
        return cache[indices]
    cache_lo, cache_hi = cache
    lo_rows = cache_lo.shape[0]
    hi_rows = cache_hi.shape[0]
    in_hi = indices >= lo_rows
    spread = jnp.arange(indices.size, dtype=indices.dtype).reshape(indices.shape)
    idx_lo = jnp.where(in_hi, spread % lo_rows, indices)
    idx_hi = jnp.where(in_hi, indices - lo_rows, spread % hi_rows)
    return jnp.where(in_hi[..., None], cache_hi[idx_hi], cache_lo[idx_lo])


def _gather_words(cache, records, record_words):
    import jax.numpy as jnp

    _cache_num_rows(cache)
    if record_words >= ROW_WORDS:
        chunks = record_words // ROW_WORDS
        indices = (records[:, None] * chunks + jnp.arange(chunks)[None]).reshape(-1)
        return _gather_raw_rows(cache, indices).reshape(records.size, record_words)
    # Like DSV4's packed RoPE records, several records can share a word row.
    # Select contiguous segments; a per-element dynamic gather is costly on TPU.
    per_row = ROW_WORDS // record_words
    words = _gather_raw_rows(cache, records // per_row)
    selected = words[:, :record_words]
    for segment in range(1, per_row):
        selected = jnp.where(
            (records % per_row == segment)[:, None],
            words[:, segment * record_words : (segment + 1) * record_words],
            selected,
        )
    return selected


def _permute(x: jax.Array, source: jax.Array) -> jax.Array:
    """``x[..., source]`` as an exact 0/1 matmul (finite ``x``; subnormals flush).

    Lane-stride slices and lane gathers are slow on TPU; the MXU is not.
    """
    import jax.numpy as jnp

    permutation = (jnp.arange(x.shape[-1])[:, None] == source[None]).astype(x.dtype)
    return jnp.einsum(
        "...d,de->...e",
        x,
        permutation,
        precision=jax.lax.Precision.HIGHEST,
        preferred_element_type=jnp.float32,
    ).astype(x.dtype)


def piece_order(elements: int) -> jax.Array:
    """Element order of `gather_cache_pieces`: per word row, even then odd."""
    import jax.numpy as jnp

    width = min(elements // 2, ROW_WORDS)
    return jnp.concatenate(
        [
            start + 2 * jnp.arange(width) + parity
            for start in range(0, elements, 2 * width)
            for parity in (0, 1)
        ]
    )


def split_halves(x: jax.Array) -> jax.Array:
    """Reorder the last axis as `piece_order` (``split`` reads)."""
    return _permute(x, piece_order(x.shape[-1]))


def merge_halves(x: jax.Array) -> jax.Array:
    """Inverse of `split_halves`."""
    import jax.numpy as jnp

    return _permute(x, jnp.argsort(piece_order(x.shape[-1])))


def split_pieces(x: jax.Array, pieces: int) -> jax.Array:
    """Reorder the last axis into ``[pieces, *x.shape[:-1], d // pieces]``.

    Placing ``pieces`` on the leading axis instead of the second-to-last axis
    preserves ``(heads, 128)`` as the minor dimensions on TPU, avoiding 5D
    sublane-padded ``(..., pieces=4, 128)`` reshapes (~5.95 ms/chunk).
    """
    import jax.numpy as jnp

    dim = x.shape[-1]
    order = piece_order(dim)
    perm = (jnp.arange(dim)[:, None] == order[None]).reshape(dim, pieces, dim // pieces)
    return jnp.einsum(
        "...d,dpe->p...e",
        x,
        perm.astype(x.dtype),
        precision=jax.lax.Precision.HIGHEST,
        preferred_element_type=jnp.float32,
    ).astype(x.dtype)


def merge_pieces(x: jax.Array) -> jax.Array:
    """Inverse of `split_pieces`, contracting leading ``pieces`` into the last axis."""
    import jax.numpy as jnp

    pieces = x.shape[0]
    piece_dim = x.shape[-1]
    dim = pieces * piece_dim
    order = piece_order(dim)
    perm = (jnp.arange(dim)[:, None] == order[None]).reshape(dim, pieces, piece_dim)
    return jnp.einsum(
        "p...e,dpe->...d",
        x,
        perm.astype(x.dtype),
        precision=jax.lax.Precision.HIGHEST,
        preferred_element_type=jnp.float32,
    ).astype(x.dtype)


def _valid_records(cache, records, record_words):
    import jax.numpy as jnp

    total_rows = _cache_num_rows(cache)
    spread = jnp.arange(records.size, dtype=records.dtype).reshape(records.shape)
    spread %= total_rows * ROW_WORDS // record_words
    return jnp.where(records >= 0, records, spread)


def _gather_records(cache, records, record_words):
    return _gather_words(
        cache, _valid_records(cache, records, record_words), record_words
    )


def _split_words(words: jax.Array) -> tuple[jax.Array, jax.Array]:
    import jax.numpy as jnp

    def bf16(bits):
        return jax.lax.bitcast_convert_type(bits, jnp.float32).astype(jnp.bfloat16)

    return bf16(words << 16), bf16(words & jnp.int32(-65536))


def gather_cache_pieces(
    cache: jax.Array | tuple[jax.Array, jax.Array],
    records: jax.Array,
    elements: int,
) -> jax.Array:
    """BF16 records as stacked ``[pieces, n, width]`` in `piece_order`.

    See `gather_cache_values`. Records spanning several word rows are read
    word-row-major in one gather (``[rows, n, 128]`` needs no relayout, unlike
    an interleaved ``[2n, 128] -> [n, 256]``; one gather stays on SparseCore).
    """
    import jax.numpy as jnp

    record_words = elements // 2
    if record_words <= ROW_WORDS:
        return jnp.stack(_split_words(_gather_records(cache, records, record_words)))
    chunks = record_words // ROW_WORDS
    records = _valid_records(cache, records, record_words) * chunks
    rows = (records[None] + jnp.arange(chunks, dtype=records.dtype)[:, None]).reshape(
        -1
    )
    words = _gather_raw_rows(cache, rows).reshape(chunks, records.size, ROW_WORDS)
    from vllm_torchtpu.kernels.experimental import decode_preparation as prep

    if prep.admit(
        "cache_unpack",
        None if chunks == 2 else f"{chunks} word rows per record, kernel 2",
        tokens=records.size,
        buckets=prep.CACHE_UNPACK_RECORDS,
    ):
        return prep.unpack_cache_words(words)
    even, odd = _split_words(words)
    return jnp.stack([even, odd], axis=1).reshape(2 * chunks, records.size, ROW_WORDS)


def gather_cache_values(
    cache: jax.Array,
    records: jax.Array,
    elements: int,
    fp32: bool = False,
    split: bool = False,
) -> jax.Array:
    """Read physical records without flattening or converting the whole pool.

    Negative records are invalid and return arbitrary rows; callers mask them.
    They read distinct rows: clamping them all to row 0 serializes the
    SparseCore gather on the repeated index (padded decode, short top-k).
    ``split`` returns BF16 elements reordered as `piece_order` (see
    `split_halves`), which needs no lane gather.
    """
    import jax.numpy as jnp

    if split:
        if elements // 2 <= ROW_WORDS:
            words = _gather_records(cache, records, elements // 2)
            return jnp.concatenate(_split_words(words), axis=1)
        return jnp.concatenate(
            list(gather_cache_pieces(cache, records, elements)), axis=1
        )
    record_words = elements if fp32 else elements // 2
    words = _gather_records(cache, records, record_words)
    if fp32:
        return jax.lax.bitcast_convert_type(words, jnp.float32)
    # Keep the consumer's final shape; rank-increasing bitcasts add TPU padding.
    columns = jnp.arange(elements)[None]
    selected = jnp.take_along_axis(words, columns // 2, axis=1)
    bits = (selected >> ((columns % 2) * 16)) << 16
    return jax.lax.bitcast_convert_type(bits, jnp.float32).astype(jnp.bfloat16)


def initialize_cache_ops():
    from .csa2_adapter import initialize_csa2_ops

    initialize_csa2_ops()
    global _read_values_op, _read_values_2bank_op, _write_op, _write_values_op
    global _write_tiles_op
    global _encode_csa2_op, _write_values_after_op
    if _write_op is not None:
        return
    from jax.sharding import PartitionSpec as P
    from torch_tpu._internal import pallas

    from vllm_torchtpu.models.vllm.vllm_model_wrapper_context import (
        get_pallas_op_mesh,
        get_vllm_model_wrapper_context,
    )

    def read_cache_values(
        cache: jax.Array,
        records: jax.Array,
        elements: int,
        fp32: bool = False,
    ) -> jax.Array:
        return gather_cache_values(cache, records, elements, fp32)

    _read_values_op = pallas.jax_op(
        "pallas::dsv41v2_cache_read_values",
        read_cache_values,
        mesh=get_pallas_op_mesh(),
        input_partition_specs=cast(tuple[tuple[str, ...], ...], (P(), P(), None, None)),
    )
    _read_values_op.register_fake(
        lambda cache, records, elements, fp32=False: cache.new_empty(
            (records.numel(), elements), dtype=torch.float32 if fp32 else torch.bfloat16
        )
    )

    def read_cache_values_2bank(
        cache_lo: jax.Array,
        cache_hi: jax.Array,
        records: jax.Array,
        elements: int,
        fp32: bool = False,
    ) -> jax.Array:
        return gather_cache_values(
            cast(Any, (cache_lo, cache_hi)),
            records,
            elements,
            fp32,
        )

    _read_values_2bank_op = pallas.jax_op(
        "pallas::dsv41v2_cache_read_values_2bank",
        read_cache_values_2bank,
        mesh=get_pallas_op_mesh(),
        input_partition_specs=cast(
            tuple[tuple[str, ...], ...], (P(), P(), P(), None, None)
        ),
    )
    _read_values_2bank_op.register_fake(
        lambda cache_lo, cache_hi, records, elements, fp32=False: cache_lo.new_empty(
            (records.numel(), elements), dtype=torch.float32 if fp32 else torch.bfloat16
        )
    )

    _write_op = pallas.jax_op(
        "pallas::dsv41v2_cache_write",
        _scatter_rows,
        donate_argnums=(0,),
        mesh=get_pallas_op_mesh(),
        input_partition_specs=cast(tuple[tuple[str, ...], ...], (P(), P(), P())),
    )
    _write_op.register_fake(lambda cache, slots, values: torch.empty_like(cache))
    mesh = get_vllm_model_wrapper_context().mesh
    _write_tiles_op = pallas.jax_op(
        "pallas::dsv41v2_cache_write_tiles",
        jax.shard_map(
            tile_scatter,
            mesh=mesh,
            in_specs=(P(), P(), P()),
            out_specs=P(),
            check_vma=False,
        ),
        donate_argnums=(0,),
        mesh=get_pallas_op_mesh(),
        input_partition_specs=cast(tuple[tuple[str, ...], ...], (P(), P(), P())),
    )
    _write_tiles_op.register_fake(lambda cache, slots, values: torch.empty_like(cache))
    # Pallas DMA runs independently on each device's replicated cache.
    # Mosaic calls require explicit manual partitioning on a multi-device mesh.
    write_values = jax.shard_map(
        scatter_cache_values,
        mesh=mesh,
        in_specs=(P(), P(), P()),
        out_specs=P(),
        check_vma=False,
    )
    _write_values_op = pallas.jax_op(
        "pallas::dsv41v2_cache_write_values",
        write_values,
        donate_argnums=(0,),
        mesh=get_pallas_op_mesh(),
        input_partition_specs=cast(tuple[tuple[str, ...], ...], (P(), P(), P())),
    )
    _write_values_op.register_fake(
        lambda cache, records, values: torch.empty_like(cache)
    )

    def write_values_after(
        cache: jax.Array, records: jax.Array, values: jax.Array, after: jax.Array
    ) -> jax.Array:
        # An in-place write that may overlap an async gather of the old pool
        # makes XLA copy the whole pool first; finish the gather instead.
        cache, _ = jax.lax.optimization_barrier((cache, after))
        return write_values(cache, records, values)

    _write_values_after_op = pallas.jax_op(
        "pallas::dsv41v2_cache_write_values_after",
        write_values_after,
        donate_argnums=(0,),
        mesh=get_pallas_op_mesh(),
        input_partition_specs=cast(tuple[tuple[str, ...], ...], (P(), P(), P(), P())),
    )
    _write_values_after_op.register_fake(
        lambda cache, records, values, after: torch.empty_like(cache)
    )

    from vllm_torchtpu.kernels.deepseek_v41.csa2.cache import encode_csa2_kv

    _encode_csa2_op = pallas.jax_op(
        "pallas::dsv41v2_encode_csa2_kv",
        encode_csa2_kv,
        mesh=get_pallas_op_mesh(),
        input_partition_specs=cast(tuple[tuple[str, ...], ...], (P(),)),
    )
    _encode_csa2_op.register_fake(
        lambda latent: (
            latent.new_empty((latent.shape[0], ROW_WORDS), dtype=torch.int32),
            latent.new_empty((latent.shape[0],), dtype=torch.float32),
        )
    )


def write_cache(cache, slots, values, valid, after=None):
    """Valid destinations must be unique; invalid rows have no side effects.

    ``after``: a value (e.g. rows read from ``cache``) to finish first.
    """
    count = values.shape[0]
    slots, valid = slots[:count], valid[:count]
    slots = slots.masked_fill(~valid, -1).long()
    if isinstance(cache, PagedCacheRows):
        cache.write(slots, values, after)
        return
    if cache.device.type == "cpu":
        selected = slots[valid]
        if cache.ndim == values.ndim:
            cache.index_copy_(0, selected, values[valid])
        else:
            cache.index_put_(
                (selected // cache.shape[1], selected % cache.shape[1]), values[valid]
            )
    else:
        assert _write_op is not None
        cache.copy_(_write_op(cache, slots.int(), values))


def write_cache_slots(cache, slots, values):
    """`write_cache` for int32 ``slots`` already holding -1 where invalid."""
    assert slots.dtype == torch.int32 and cache.device.type != "cpu"
    assert _write_op is not None and _write_tiles_op is not None
    op = _write_tiles_op if envs.TPU_DEEPSEEK_V41_ENGRAM_TILE_SCATTER else _write_op
    cache.copy_(op(cache, slots, values))


def merge_sub_rows(
    cache: jax.Array, records: jax.Array, values: jax.Array
) -> tuple[jax.Array, jax.Array]:
    """Turn unique sub-row records into full word-row writes.

    Each valid record yields its row: the current row with every segment
    written in this batch replaced. Records sharing a row yield identical
    rows, so writing them in any order is equivalent to the lane scatter.
    Returns ``(row records, int32 [n, ROW_WORDS])``; invalid records stay -1.
    """
    import jax.numpy as jnp

    width = values.shape[1]
    per_row = ROW_WORDS // width
    valid = (records >= 0) & (records < cache.shape[0] * per_row)
    rows = jnp.where(valid, records // per_row, -1)
    segments = records % per_row
    merged = cache[jnp.maximum(rows, 0)]
    # [n, n]: which batch records land in each record's row. Batches are a
    # step's tokens (<= max_num_batched_tokens), so this stays small.
    same_row = (rows[:, None] == rows[None, :]) & valid[:, None] & valid[None, :]
    pieces = []
    for segment in range(per_row):
        writers = same_row & (segments[None, :] == segment)
        source = jnp.take(values, jnp.argmax(writers, axis=1), axis=0)
        pieces.append(
            jnp.where(
                writers.any(axis=1)[:, None],
                source,
                merged[:, segment * width : (segment + 1) * width],
            )
        )
    return rows, jnp.concatenate(pieces, axis=1)


def _pack_bf16_words(values: jax.Array) -> jax.Array:
    """Pack BF16 ``[n, 2 * width]`` into int32 ``[n, width]`` via `split_halves`.

    A direct ``bitcast_convert_type(values.reshape(n, -1, 2), int32)`` lowers on
    TPU to stride-2 lane slices ``[0:511:2]`` and ``[1:512:2]`` (~6.0 ms/chunk
    across 21 SWA/compressor writes). Reordering via `split_halves` (MXU 0/1
    matmul) places even and odd elements into contiguous 128-lane halves first.
    """
    import jax.numpy as jnp

    half_width = min(values.shape[1] // 2, ROW_WORDS)
    split = split_halves(values).reshape(values.shape[0], -1, 2, half_width)
    even = jax.lax.bitcast_convert_type(
        split[:, :, 0, :].astype(jnp.float32), jnp.int32
    )
    odd = jax.lax.bitcast_convert_type(split[:, :, 1, :].astype(jnp.float32), jnp.int32)
    return (jax.lax.shift_right_logical(even, 16) | (odd & jnp.int32(-65536))).reshape(
        values.shape[0], values.shape[1] // 2
    )


def _sparse_core_rows() -> bool:
    """Whole-row TPU writes run on SparseCore when the chip has one."""
    from jax.experimental.pallas import tpu as pltpu

    # Check the device, not only the backend name: host-traced TPU branches
    # have no TPU device kind to query.
    return (
        jax.devices()[0].platform == "tpu"
        and pltpu.get_tpu_info().sparse_core is not None
    )


def scatter_cache_values(
    cache: jax.Array,
    records: jax.Array,
    values: jax.Array,
) -> jax.Array:
    """Write unique physical records, preserving the shared owner and padding.

    Full word rows use aliased row DMAs, on SparseCore when available, else a
    TensorCore kernel. Sub-row writes use independent (row, lane) coordinates,
    so two records sharing a row cannot overwrite each other through
    concurrent read/modify/write of the entire word row.
    """
    import jax.numpy as jnp

    assert values.dtype in (jnp.bfloat16, jnp.float32, jnp.int32)
    if isinstance(cache, tuple):
        cache_lo, cache_hi = cache
        record_words = (
            values.shape[1] // 2 if values.dtype == jnp.bfloat16 else values.shape[1]
        )
        bank_records = cache_lo.shape[0] * ROW_WORDS // record_words
        records_lo = jnp.where(records < bank_records, records, -1)
        records_hi = jnp.where(records >= bank_records, records - bank_records, -1)
        return cast(
            Any,
            (
                scatter_cache_values(cache_lo, records_lo, values),
                scatter_cache_values(cache_hi, records_hi, values),
            ),
        )
    assert cache.dtype == jnp.int32 and cache.ndim == 2 and cache.shape[1] == ROW_WORDS
    if not values.shape[0]:
        return cache
    words = (
        values
        if values.dtype == jnp.int32
        else (
            _pack_bf16_words(values)
            if (
                values.dtype == jnp.bfloat16
                and jax.default_backend() == "tpu"
                and values.shape[1] >= 2 * ROW_WORDS
                and values.shape[1] % (2 * ROW_WORDS) == 0
            )
            else jax.lax.bitcast_convert_type(
                values.reshape(values.shape[0], -1, 2)
                if values.dtype == jnp.bfloat16
                else values,
                jnp.int32,
            )
        )
    )
    width = words.shape[1]
    if width < ROW_WORDS and jax.default_backend() == "tpu":
        # An elementwise (row, lane) scatter is slow on TPU. Rebuild whole word
        # rows instead and reuse the full-row DMA below.
        records, words = merge_sub_rows(cache, records, words)
        width = ROW_WORDS
    if width < ROW_WORDS or jax.default_backend() != "tpu":
        columns = jnp.arange(width)[None]
        if width < ROW_WORDS:
            per_row = ROW_WORDS // width
            rows = records[:, None] // per_row
            lanes = (records[:, None] % per_row) * width + columns
        else:
            rows = records[:, None] * (width // ROW_WORDS) + columns // ROW_WORDS
            lanes = jnp.broadcast_to(columns % ROW_WORDS, rows.shape)
        rows = jnp.where(records[:, None] >= 0, rows, cache.shape[0])
        return cache.at[rows, lanes].set(words, mode="drop")

    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    chunks = width // ROW_WORDS
    if _sparse_core_rows():
        from vllm_torchtpu.kernels.deepseek_v41.cache_write import write_cache_rows

        # Record r owns word rows [r * chunks, (r + 1) * chunks).
        valid = (records >= 0) & (records < cache.shape[0] // chunks)
        rows = jnp.where(
            valid[:, None],
            records[:, None] * chunks + jnp.arange(chunks, dtype=jnp.int32),
            -1,
        )
        return write_cache_rows(cache, rows.reshape(-1), words.reshape(-1, ROW_WORDS))
    # Records per grid step whose row DMAs are in flight together. A serial
    # start/wait per 512 B row is DMA-latency bound.
    block = 64
    count = records.shape[0]
    records = jnp.pad(records, (0, -count % block), constant_values=-1)

    def kernel(record_ref, values_ref, _input_ref, output_ref, sem):
        def copies(index):
            token = pl.program_id(0) * block + index
            record = record_ref[token]
            return (record >= 0) & (record < cache.shape[0] // chunks), [
                pltpu.make_async_copy(
                    values_ref.at[
                        pl.ds((token * chunks + chunk) * ROW_WORDS, ROW_WORDS)
                    ],
                    output_ref.at[record * chunks + chunk, :],
                    sem,
                )
                for chunk in range(chunks)
            ]

        def run(method):
            def body(index, carry):
                valid, row_copies = copies(index)

                @pl.when(valid)
                def _():
                    for copy in row_copies:
                        getattr(copy, method)()

                return carry

            jax.lax.fori_loop(0, block, body, 0)

        run("start")
        run("wait")

    return pl.pallas_call(
        kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(records.shape[0] // block,),
            in_specs=[pl.BlockSpec(memory_space=pltpu.HBM)] * 2,
            out_specs=pl.BlockSpec(memory_space=pltpu.HBM),
            scratch_shapes=[pltpu.SemaphoreType.DMA],
        ),
        out_shape=jax.ShapeDtypeStruct(cache.shape, cache.dtype),
        input_output_aliases={2: 0},
        # Flatten only the small update batch. A partial DMA from a tiled 2D
        # source can straddle its padded minor dimension; the cache stays 2D.
    )(records, words.reshape(-1), cache)
