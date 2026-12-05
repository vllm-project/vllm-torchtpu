# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DeepSeek-V4.1's KV caches as the v2 model allocates them, for the program.

The v2 cache layers (``NativeCacheView``) live in shared physical pools of
512-byte rows (``int32 [rows, 128]``). A pool above SparseCore's single-tensor
limit is split into two banks: a record at or past the low bank's end lives in
the high bank, at its address minus the low bank's records. Every block of a
pool holds one page of each layer sharing it, at a fixed row offset in the
block. :func:`bind` reads each layer's pool, page geometry and (FP8 main KV)
FP32 scale companion as the v2 model bound them, checks them against the v2
formats with the model's own validators, and hands the program one
:class:`LayerCache` per layer.

Record formats (v2, FP8 KV):

* ``SWA``: the sliding window's BF16 latent rows, 1024 bytes a token, in
  64-token pages whatever ``--block-size`` is.
* ``COMPRESSED``: a KV-source layer's compressed records, one 512-byte FP8
  (E4M3) record per token group with one FP32 scale per record in the scale
  companion (``--kv-cache-dtype fp8``), or 1024-byte BF16 records.
* ``INDEX_KEYS``: the indexer's FP8 keys, 132 bytes a record, as transposed
  feature-major pages of ``page_size`` records (``PackedFP8Layout``).
* ``COMPRESSOR_STATE``: a ratio-2 compressor's FP32 ``[kv | score]`` ring.
"""

from __future__ import annotations

import dataclasses
import enum
from collections.abc import Mapping
from typing import Any

import torch

ROW_BYTES = 512
ROW_WORDS = 128


class CacheKind(enum.Enum):
    SWA = "swa"
    COMPRESSED = "compressed"
    INDEX_KEYS = "index_keys"
    COMPRESSOR_STATE = "compressor_state"


@dataclasses.dataclass(frozen=True)
class CacheGeometry:
    """Where one layer's records sit in its pool (plain values, for kernels).

    A block's page holds ``records_per_block`` records of ``record_bytes``
    (``record_shape`` each, ``record_dtype``); block ``b``'s page starts at
    pool row ``block_offset_rows + b * block_stride_rows``. Rows at or past
    ``bank_rows`` are in the high bank (``banks`` is 1 or 2)."""

    kind: CacheKind
    blocks: int
    records_per_block: int
    record_shape: tuple[int, ...]
    record_dtype: str
    record_bytes: int
    block_stride_rows: int
    block_offset_rows: int
    bank_rows: int
    banks: int
    # FP32 scale companion: one scale per pool row (COMPRESSED FP8 records).
    scaled: bool = False

    @property
    def page_rows(self) -> int:
        """Pool rows one block's page occupies."""
        if self.kind is CacheKind.INDEX_KEYS:
            return -(-33 * self.records_per_block // ROW_WORDS)
        return -(-self.records_per_block * self.record_bytes // ROW_BYTES)


@dataclasses.dataclass(frozen=True)
class LayerCache:
    """One layer's bound cache: its pool banks (``int32 [rows, 128]``, low
    first), their FP32 scale companions (``float32 [rows]``, empty when the
    records carry no scale) and its geometry."""

    name: str
    geometry: CacheGeometry
    banks: tuple[torch.Tensor, ...]
    scales: tuple[torch.Tensor, ...] = ()


def _kinds() -> tuple[tuple[type, CacheKind], ...]:
    from vllm_torchtpu.models.vllm.deepseek_v41.v2.attention import (
        CompressorStateCache,
        DeepseekV41Attention,
        SWACache,
    )
    from vllm_torchtpu.models.vllm.deepseek_v41.v2.indexer_cache import IndexerCache

    return (
        (SWACache, CacheKind.SWA),
        (IndexerCache, CacheKind.INDEX_KEYS),
        (CompressorStateCache, CacheKind.COMPRESSOR_STATE),
        (DeepseekV41Attention, CacheKind.COMPRESSED),
    )


def _banks(raw: Any) -> tuple[torch.Tensor, ...]:
    from vllm_torchtpu.models.vllm.deepseek_v41.v2.cache import (
        SPARSECORE_MAX_POOL_BANKS,
        SPARSECORE_MAX_POOL_BYTES,
    )

    banks = tuple(raw) if isinstance(raw, tuple | list) else (raw,)
    if not 1 <= len(banks) <= SPARSECORE_MAX_POOL_BANKS or any(
        not isinstance(bank, torch.Tensor)
        or bank.dtype != torch.int32
        or bank.ndim != 2
        or bank.shape[1] != ROW_WORDS
        or bank.nbytes > SPARSECORE_MAX_POOL_BYTES
        for bank in banks
    ):
        raise NotImplementedError(
            "the DeepSeek-V4.1 megakernel reads the v2 native pools: one or two "
            f"int32 [rows, {ROW_WORDS}] banks of at most "
            f"{SPARSECORE_MAX_POOL_BYTES} bytes; got "
            f"{[(tuple(b.shape), b.dtype) for b in banks]}"
        )
    return banks


def _layer_cache(name: str, layer: Any, kind: CacheKind) -> LayerCache:
    from vllm_torchtpu.models.vllm.deepseek_v41.v2.cache import (
        SWA_PAGE_TOKENS,
        PagedCacheRows,
    )
    from vllm_torchtpu.models.vllm.deepseek_v41.v2.indexer_cache import (
        PackedFP8IndexCacheRows,
    )

    raw = getattr(layer, "_tpu_raw_cache", None)
    layout = getattr(layer, "_tpu_cache_layout", None)
    if raw is None or layout is None:
        raise NotImplementedError(
            f"{name} has no native pool bound: the megakernel needs the v2 "
            "cache allocator (TPU_DEEPSEEK_V41_IMPL=v2)"
        )
    banks = _banks(raw)
    scale = getattr(layer, "_tpu_scale_pool", None)
    scales = () if scale is None else _scales(scale)
    if kind is CacheKind.INDEX_KEYS:
        rows = PackedFP8IndexCacheRows(raw, layout)
        geometry = CacheGeometry(
            kind=kind,
            blocks=rows.layout.pages,
            records_per_block=rows.layout.page_size,
            record_shape=(132,),
            record_dtype="uint8",
            record_bytes=132,
            block_stride_rows=rows.layout.page_stride,
            block_offset_rows=rows.layout.page_offset,
            bank_rows=int(banks[0].shape[0]),
            banks=len(banks),
        )
        if scales:
            raise NotImplementedError(f"{name}: index keys carry their own scales")
        return LayerCache(name, geometry, banks)
    rows = PagedCacheRows(raw, layout, scale, getattr(layer, "_tpu_swa_words", False))
    record_bytes = rows.row_bytes
    geometry = CacheGeometry(
        kind=kind,
        blocks=int(rows.shape[0]),
        records_per_block=int(rows.shape[1]),
        record_shape=tuple(int(d) for d in rows.shape[2:]),
        record_dtype=str(rows.dtype).removeprefix("torch."),
        record_bytes=record_bytes,
        block_stride_rows=rows.page_stride * record_bytes // ROW_BYTES,
        block_offset_rows=rows.row_offset * record_bytes // ROW_BYTES,
        bank_rows=int(banks[0].shape[0]),
        banks=len(banks),
        scaled=bool(scales),
    )
    expected = {
        CacheKind.SWA: (("bfloat16",), (1024,)),
        CacheKind.COMPRESSED: (("uint8", "bfloat16"), (ROW_BYTES, 1024)),
        CacheKind.COMPRESSOR_STATE: (("float32",), None),
    }[kind]
    if geometry.record_dtype not in expected[0] or (
        expected[1] is not None and record_bytes not in expected[1]
    ):
        raise NotImplementedError(
            f"{name}: {kind.value} records of {record_bytes} bytes "
            f"{geometry.record_dtype} are not a v2 format"
        )
    if kind is CacheKind.SWA and geometry.records_per_block != SWA_PAGE_TOKENS:
        raise NotImplementedError(
            f"{name}: SWA pages hold {SWA_PAGE_TOKENS} tokens in the v2 cache, "
            f"not {geometry.records_per_block}"
        )
    if (geometry.record_dtype == "uint8") != geometry.scaled:
        raise NotImplementedError(
            f"{name}: FP8 compressed records need their FP32 scale companion "
            "and BF16 records have none"
        )
    return LayerCache(name, geometry, banks, scales)


def _scales(scale: Any) -> tuple[torch.Tensor, ...]:
    scales = tuple(scale) if isinstance(scale, tuple | list) else (scale,)
    if any(s.dtype != torch.float32 or s.ndim != 1 for s in scales):
        raise NotImplementedError("CSA2 scale companions are float32 [rows] banks")
    return scales


def bind(layers: Mapping[str, Any]) -> dict[str, LayerCache]:
    """Every v2 cache layer of ``layers`` (the attention layers vLLM bound a
    cache to, by name) as a :class:`LayerCache`. Raises on a layer of another
    type and on a geometry that is not the v2 format."""
    kinds = _kinds()
    caches = {}
    for name, layer in layers.items():
        kind = next((k for cls, k in kinds if isinstance(layer, cls)), None)
        if kind is None:
            raise NotImplementedError(
                f"{name} is a {type(layer).__name__}, not a DeepSeek-V4.1 v2 cache "
                "layer"
            )
        caches[name] = _layer_cache(name, layer, kind)
    return caches
