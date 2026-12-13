# SPDX-License-Identifier: Apache-2.0
"""Native byte-span declarations for Stage-3 resharding.

The producer lowers the PCP kernel's token ownership directly to the byte
ranges consumed by Raiden.  GDN state is head-sharded across PCP ranks, so its
declaration similarly lowers each rank's compact local state into the
corresponding head ranges of the full destination state.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Sequence

from .tags import TAG_GDN_CONV, TAG_GDN_SSM, TAG_MLA_ROPE, class_tag

# Default physical granule of the admitted NHD raw TPU FP8 pool layout:
# the HND state carrier can supply its measured word-row width instead.
# Byte ranges
# whose offsets and sizes are whole multiples of this are placement-exact
# under the tiled physical layout, so raw span lowering fails closed on
# anything finer.
_TPU_PHYSICAL_TOKEN_BYTES = 1024


@dataclasses.dataclass(frozen=True)
class PoolByteSpan:
    """One byte copy between a registered source and destination block."""

    src_block_ordinal: int
    src_offset_bytes: int
    dst_block_index: int
    dst_offset_bytes: int
    size_bytes: int
    src_stride_bytes: int = 0
    dst_stride_bytes: int = 0
    count: int = 1
    # Destination work-unit ordinal in the transfer's ``dst_units``.
    # ``None`` broadcasts the span to every destination.
    dst_unit_ordinal: int | None = None


@dataclasses.dataclass(frozen=True)
class PoolSpanRegistration:
    """One rank's byte declarations for one exact pool tag."""

    tag: str
    block_ids: tuple[int, ...]
    spans: tuple[PoolByteSpan, ...]
    declared_bytes: int
    # 0: page-indexed destination spans (state classes). 1: request-global
    # compact destination byte space (FA) — the controller splits at
    # destination pages (T3.4).
    dst_space_version: int = 0


_LAST_VALID_INT_TUPLE: tuple[int, ...] | None = None
_GLM_DCP_IDENTITY_PREFIX_CACHE: dict[
    tuple[int, int | None], tuple[PoolByteSpan, ...]
] = {}
_GLM_DCP_IDENTITY_SLICE_CACHE: dict[
    tuple[int, int, int | None], tuple[PoolByteSpan, ...]
] = {}
_GLM_DCP_IDENTITY_PREFIX_CACHE_MAX = 64
_GLM_DCP_IDENTITY_SLICE_CACHE_MAX = 128
# GLM DCP row spans (`lower_glm_dcp_row_spans`): for a fixed geometry the span of
# chunk c does not depend on the request, so chunks 0..L of any request are the
# first L+1 entries of one growing tuple per geometry; only the padding spans
# past the last chunk (fewer than dst_dcp_size) are built per request.
_GLM_DCP_ROW_PREFIX_CACHE: dict[tuple[int, int, int], tuple[PoolByteSpan, ...]] = {}
_GLM_DCP_ROW_PREFIX_CACHE_MAX = 64


def _glm_dcp_row_span(
    chunk: int,
    src_chunk_index: int,
    chunks_per_page: int,
    chunk_bytes: int,
    dst_dcp_size: int,
) -> PoolByteSpan:
    src_page, src_chunk = divmod(src_chunk_index, chunks_per_page)
    return PoolByteSpan(
        src_block_ordinal=src_page,
        src_offset_bytes=src_chunk * chunk_bytes,
        dst_block_index=0,
        dst_offset_bytes=chunk // dst_dcp_size * chunk_bytes,
        size_bytes=chunk_bytes,
        dst_unit_ordinal=chunk % dst_dcp_size if dst_dcp_size > 1 else None,
    )


def _cached_glm_dcp_row_prefix(
    num_chunks: int, chunks_per_page: int, chunk_bytes: int, dst_dcp_size: int
) -> tuple[PoolByteSpan, ...]:
    """The spans of chunks 0..num_chunks-1 (no padding), from a per-geometry cache."""
    key = (chunks_per_page, chunk_bytes, dst_dcp_size)
    prefix = _GLM_DCP_ROW_PREFIX_CACHE.get(key)
    if prefix is None or len(prefix) < num_chunks:
        start = len(prefix) if prefix is not None else 0
        extra = tuple(
            _glm_dcp_row_span(c, c, chunks_per_page, chunk_bytes, dst_dcp_size)
            for c in range(start, num_chunks)
        )
        prefix = (prefix + extra) if prefix is not None else extra
        if (
            key not in _GLM_DCP_ROW_PREFIX_CACHE
            and len(_GLM_DCP_ROW_PREFIX_CACHE) >= _GLM_DCP_ROW_PREFIX_CACHE_MAX
        ):
            _GLM_DCP_ROW_PREFIX_CACHE.pop(next(iter(_GLM_DCP_ROW_PREFIX_CACHE)))
        _GLM_DCP_ROW_PREFIX_CACHE[key] = prefix
    return prefix if len(prefix) == num_chunks else prefix[:num_chunks]


def _as_block_ids_tuple(block_ids: Sequence[int]) -> tuple[int, ...]:
    global _LAST_VALID_INT_TUPLE
    if block_ids is _LAST_VALID_INT_TUPLE:
        return block_ids
    if type(block_ids) is tuple and all(type(b) is int for b in block_ids):
        _LAST_VALID_INT_TUPLE = block_ids
        return block_ids
    res = tuple(int(block_id) for block_id in block_ids)
    _LAST_VALID_INT_TUPLE = res
    return res


def _cached_glm_dcp_identity_spans(
    num_pages: int,
    live_bytes_per_block: int,
    dst_unit_ord: int | None,
) -> tuple[PoolByteSpan, ...]:
    """Return an immutable cached tuple of GLM DCP-identity PoolByteSpans.

    All ~79 layers of each cache class (mla.nope, mla.rope, dsa.idx) share the
    exact same (live_bytes_per_block, dst_unit_ord) and num_pages per request.
    Because PoolByteSpan is frozen and tuples are immutable, sharing the exact
    span tuple across tags and requests eliminates ~237 * num_pages allocations
    per Prefill registration on every TP rank.
    """
    slice_key = (num_pages, live_bytes_per_block, dst_unit_ord)
    cached_slice = _GLM_DCP_IDENTITY_SLICE_CACHE.get(slice_key)
    if cached_slice is not None:
        return cached_slice
    prefix_key = (live_bytes_per_block, dst_unit_ord)
    prefix = _GLM_DCP_IDENTITY_PREFIX_CACHE.get(prefix_key)
    if prefix is None or len(prefix) < num_pages:
        start = len(prefix) if prefix is not None else 0
        extra = tuple(
            PoolByteSpan(
                page,
                0,
                0,
                page * live_bytes_per_block,
                live_bytes_per_block,
                0,
                0,
                1,
                dst_unit_ord,
            )
            for page in range(start, num_pages)
        )
        prefix = (prefix + extra) if prefix is not None else extra
        if (
            prefix_key not in _GLM_DCP_IDENTITY_PREFIX_CACHE
            and len(_GLM_DCP_IDENTITY_PREFIX_CACHE)
            >= _GLM_DCP_IDENTITY_PREFIX_CACHE_MAX
        ):
            _GLM_DCP_IDENTITY_PREFIX_CACHE.pop(
                next(iter(_GLM_DCP_IDENTITY_PREFIX_CACHE))
            )
        _GLM_DCP_IDENTITY_PREFIX_CACHE[prefix_key] = prefix
    spans = prefix if len(prefix) == num_pages else prefix[:num_pages]
    if len(_GLM_DCP_IDENTITY_SLICE_CACHE) >= _GLM_DCP_IDENTITY_SLICE_CACHE_MAX:
        _GLM_DCP_IDENTITY_SLICE_CACHE.pop(next(iter(_GLM_DCP_IDENTITY_SLICE_CACHE)))
    _GLM_DCP_IDENTITY_SLICE_CACHE[slice_key] = spans
    return spans


def owned_token_ranges(
    *,
    num_tokens: int,
    transfer_rank: int,
    parallelism: int,
    interleave_tokens: int,
) -> list[tuple[int, int]]:
    """Return this producer rank's PCP-owned destination token ranges."""
    from vllm_torchtpu.kernels.experimental.pcp_streaming_rpa import pcp_layout

    if num_tokens <= 0:
        raise ValueError("num_tokens must be positive")
    if parallelism <= 0:
        raise ValueError("parallelism must be positive")
    if not 0 <= transfer_rank < parallelism:
        raise ValueError(
            f"transfer_rank {transfer_rank} is outside parallelism {parallelism}"
        )
    if parallelism == 1:
        return [(0, num_tokens)]
    if interleave_tokens <= 0:
        raise ValueError("interleave_tokens must be positive")
    return list(
        pcp_layout.pcp_query_chunk_ranges(
            num_tokens, 0, transfer_rank, parallelism, interleave_tokens
        )
    )


def lower_fa_spans(
    *,
    num_tokens: int,
    transfer_rank: int,
    parallelism: int,
    interleave_tokens: int,
    page_tokens: int,
    token_bytes: int,
    block_ids: Sequence[int],
) -> PoolSpanRegistration:
    """Lower PCP ownership to source-page / global-destination byte ranges.

    T3.4: spans are destination-page-agnostic — dst offsets address the
    request-global compact live byte space (dst_space_version=1) and the
    controller, which holds the destination manifest, splits them at
    destination page boundaries at plan build. The producer only splits at
    its OWN page boundaries (source geometry it authoritatively knows).
    """
    if page_tokens <= 0:
        raise ValueError("page_tokens must be positive")
    if token_bytes <= 0:
        raise ValueError("token_bytes must be positive")

    ranges = owned_token_ranges(
        num_tokens=num_tokens,
        transfer_rank=transfer_rank,
        parallelism=parallelism,
        interleave_tokens=interleave_tokens,
    )
    spans: list[PoolByteSpan] = []
    local_cursor = 0
    for start, end in ranges:
        cursor = start
        while cursor < end:
            block_ordinal, block_token_offset = divmod(local_cursor, page_tokens)
            source_end = min(end, cursor + page_tokens - block_token_offset)
            spans.append(
                PoolByteSpan(
                    src_block_ordinal=block_ordinal,
                    src_offset_bytes=block_token_offset * token_bytes,
                    dst_block_index=0,
                    dst_offset_bytes=cursor * token_bytes,
                    size_bytes=(source_end - cursor) * token_bytes,
                )
            )
            local_cursor += source_end - cursor
            cursor = source_end

    expected_blocks = (local_cursor + page_tokens - 1) // page_tokens
    if len(block_ids) != expected_blocks:
        raise ValueError(
            "block_ids do not match dense PCP rank packing: "
            f"got {len(block_ids)}, expected {expected_blocks} for "
            f"{local_cursor} owned tokens"
        )
    return PoolSpanRegistration(
        tag="fa",
        block_ids=tuple(int(block_id) for block_id in block_ids),
        spans=tuple(spans),
        declared_bytes=local_cursor * token_bytes,
        dst_space_version=1,
    )


def _region_value(region: object, name: str) -> int | str:
    value = region[name] if isinstance(region, dict) else getattr(region, name)
    return str(value) if name == "name" else int(value)


def lower_gdn_state_shard_spans(
    *,
    tag: str,
    block_id: int,
    transfer_rank: int,
    parallelism: int,
    regions: Sequence[object],
    physical_granule_bytes: int = _TPU_PHYSICAL_TOKEN_BYTES,
) -> PoolSpanRegistration:
    """Lower one rank's GDN head shard into a full destination state.

    Under the QK pair-blocked conv layout the rank-local conv row is
    ``[QK | V]`` where the QK block shares whole pool tokens (Q and K
    row-pairs interleaved) and V is whole-token aligned.  The full-width
    destination stores the rank QK blocks in rank order followed by the
    rank V blocks in rank order, which is exactly the stored order the
    pooled kernel's ``rows_perm`` maps back to logical ``[Q | K | V]``.
    Each rank therefore contributes two contiguous spans per tap; every
    span offset and size is a whole multiple of the physical pool token,
    so the raw (physical-byte) transport moves them placement-exactly.

    SSM state is head-major and whole-token aligned: one contiguous span
    at a rank-dependent destination offset.

    ``regions`` comes from the admitted source pool manifest.  The legacy
    ``gdn_conv_q``/``gdn_conv_k`` vocabulary is rejected: its half-token
    Q/K extents are not placement-exact under the raw tiled layout.

    ``physical_granule_bytes`` describes the common source/destination
    carrier layout. It must be derived from that layout, not from conv or
    SSM dtype: a BF16 typed row can share a physical word with another row.
    """
    if not tag:
        raise ValueError("state pool tag must not be empty")
    if physical_granule_bytes <= 0:
        raise ValueError("physical granule must be positive")
    if block_id < 0:
        raise ValueError("state block id must be non-negative")
    if parallelism <= 0:
        raise ValueError("parallelism must be positive")
    if not 0 <= transfer_rank < parallelism:
        raise ValueError(
            f"transfer_rank {transfer_rank} is outside parallelism {parallelism}"
        )

    is_conv = tag == TAG_GDN_CONV or tag.startswith(f"{TAG_GDN_CONV}.")
    is_ssm = tag == TAG_GDN_SSM or tag.startswith(f"{TAG_GDN_SSM}.")
    if not is_conv and not is_ssm:
        raise ValueError(f"unsupported GDN state tag {tag!r}")

    normalized: dict[str, tuple[int, int, int, int, int]] = {}
    for region in regions:
        name = str(_region_value(region, "name"))
        if name in normalized:
            raise ValueError(f"duplicate GDN state region {name!r} ({tag})")
        values = (
            int(_region_value(region, "offset_bytes")),
            int(_region_value(region, "stride_bytes")),
            int(_region_value(region, "unit_bytes")),
            int(_region_value(region, "num_units")),
            int(_region_value(region, "units_per_stride")),
        )
        if min(values) < 0 or values[2] <= 0 or values[3] <= 0 or values[4] <= 0:
            raise ValueError(f"invalid GDN state region {name!r} ({tag})")
        normalized[name] = values

    if is_ssm:
        if set(normalized) != {"gdn_ssm"}:
            raise ValueError(
                f"GDN SSM layout requires exactly gdn_ssm, got {sorted(normalized)}"
            )
        offset, stride, unit, heads, units_per_stride = normalized["gdn_ssm"]
        packed_head_bytes = unit * units_per_stride
        if offset != 0 or stride != packed_head_bytes:
            raise ValueError(
                "GDN SSM compact layout must be dense and head-major: "
                f"offset={offset}, stride={stride}, "
                f"head_bytes={packed_head_bytes}"
            )
        local_live = heads * packed_head_bytes
        if local_live % physical_granule_bytes:
            raise ValueError(
                "raw TPU GDN SSM shard must contain whole physical tokens: "
                f"bytes={local_live}"
            )
        if (transfer_rank * local_live) % physical_granule_bytes:
            raise ValueError("raw TPU GDN SSM destination must be token aligned")
        return PoolSpanRegistration(
            tag=tag,
            block_ids=(int(block_id),),
            spans=(
                PoolByteSpan(
                    src_block_ordinal=0,
                    src_offset_bytes=0,
                    dst_block_index=0,
                    dst_offset_bytes=transfer_rank * local_live,
                    size_bytes=local_live,
                ),
            ),
            declared_bytes=local_live,
        )

    names = set(normalized)
    if names == {"gdn_conv_qk", "gdn_conv_v"}:
        # QK pair-blocked layout (source transfer degree >= 8): the rank's
        # QK block shares whole pool tokens, so one QK span and one V span
        # per tap are placement-exact.
        qk = normalized["gdn_conv_qk"]
        v = normalized["gdn_conv_v"]
        taps = qk[3]
        if v[3] != taps:
            raise ValueError("GDN conv qk/v regions disagree on tap count")
        segments = (("qk", qk, qk[2] * qk[4]), ("v", v, v[2] * v[4]))
    elif names == {"gdn_conv_q", "gdn_conv_k", "gdn_conv_v"}:
        # Segment-major layout (source transfer degree < 8): each per-rank
        # segment is a whole-token multiple on its own, so the classic one
        # span per segment per tap is placement-exact.  At degree >= 8 the
        # Q/K segments are sub-token and the alignment guard below fails
        # this path closed.
        q = normalized["gdn_conv_q"]
        k = normalized["gdn_conv_k"]
        v = normalized["gdn_conv_v"]
        taps = q[3]
        if k[3] != taps or v[3] != taps:
            raise ValueError("GDN conv q/k/v regions disagree on tap count")
        segments = (("q", q, q[2] * q[4]), ("k", k, k[2] * k[4]), ("v", v, v[2] * v[4]))
    else:
        raise ValueError(
            "GDN conv regions must be {gdn_conv_qk, gdn_conv_v} "
            "(QK pair-blocked layout, TPU_GDN_CONV_QK_PAIR_LAYOUT) or "
            "{gdn_conv_q, gdn_conv_k, gdn_conv_v}: got "
            f"{sorted(names)}"
        )

    local_row_bytes = sum(size for _, _, size in segments)
    expected_offset = 0
    for name, region, size in segments:
        if region[0] != expected_offset:
            raise ValueError(
                "GDN conv compact layout must be dense tap-major: "
                f"{name} offset={region[0]}, expected={expected_offset}"
            )
        if region[1] != local_row_bytes:
            raise ValueError(
                "GDN conv regions must share the tap row stride: "
                f"{name} stride={region[1]}, row={local_row_bytes}"
            )
        expected_offset += size
    dst_row_bytes = parallelism * local_row_bytes
    for name, value in [(name, size) for name, _, size in segments] + [
        ("row", local_row_bytes),
        ("dst_row", dst_row_bytes),
    ]:
        if value % physical_granule_bytes:
            raise ValueError(
                "raw TPU GDN conv extents must be whole physical tokens "
                "(sub-token Q/K segments need the QK pair-blocked layout): "
                f"{name}={value}"
            )

    spans = []
    src_offset = 0
    dst_segment_base = 0
    for _, _, size in segments:
        spans.append(
            PoolByteSpan(
                src_block_ordinal=0,
                src_offset_bytes=src_offset,
                dst_block_index=0,
                dst_offset_bytes=dst_segment_base + transfer_rank * size,
                size_bytes=size,
                src_stride_bytes=local_row_bytes,
                dst_stride_bytes=dst_row_bytes,
                count=taps,
            )
        )
        src_offset += size
        dst_segment_base += parallelism * size
    return PoolSpanRegistration(
        tag=tag,
        block_ids=(int(block_id),),
        spans=tuple(spans),
        declared_bytes=taps * local_row_bytes,
    )


def lower_kda_state_shard_spans(
    *,
    tag: str,
    block_id: int,
    transfer_rank: int,
    parallelism: int,
    dst_shards: int,
    regions: Sequence[object],
) -> PoolSpanRegistration:
    """Concatenate aligned KDA head shards in the rank-blocked pool layout."""
    if not tag:
        raise ValueError("state pool tag must not be empty")
    if block_id < 0:
        raise ValueError("state block id must be non-negative")
    if parallelism <= 0 or not 0 <= transfer_rank < parallelism:
        raise ValueError(
            f"transfer_rank {transfer_rank} is outside parallelism {parallelism}"
        )
    if dst_shards <= 0 or parallelism % dst_shards:
        raise ValueError(
            "destination shards must divide source parallelism: "
            f"parallelism={parallelism}, "
            f"dst_shards={dst_shards}"
        )
    fan_in = parallelism // dst_shards
    dst_rank, rank_in_dst = divmod(transfer_rank, fan_in)

    if tag == TAG_GDN_SSM or tag.startswith(f"{TAG_GDN_SSM}."):
        # SSM is already dense head-major f32, like Qwen's SSM pool.
        registration = lower_gdn_state_shard_spans(
            tag=tag,
            block_id=block_id,
            transfer_rank=rank_in_dst,
            parallelism=fan_in,
            regions=regions,
        )
    elif tag == TAG_GDN_CONV or tag.startswith(f"{TAG_GDN_CONV}."):
        if len(regions) != 1:
            raise ValueError("KDA conv requires one rank-blocked region")
        region = regions[0]
        row_bytes = int(_region_value(region, "unit_bytes"))
        rows = int(_region_value(region, "num_units"))
        if (
            _region_value(region, "name") != "kda_conv_rank_blocks"
            or int(_region_value(region, "offset_bytes")) != 0
            or int(_region_value(region, "stride_bytes")) != row_bytes
            or int(_region_value(region, "units_per_stride")) != 1
            or row_bytes <= 0
            or row_bytes % 4
            or rows <= 0
        ):
            raise ValueError("KDA conv requires aligned rank-blocked rows")
        live_bytes = row_bytes * rows
        registration = PoolSpanRegistration(
            tag,
            (int(block_id),),
            (PoolByteSpan(0, 0, 0, rank_in_dst * live_bytes, live_bytes),),
            live_bytes,
        )
    else:
        raise ValueError(f"unsupported KDA state tag {tag!r}")
    destination_ordinal = dst_rank if dst_shards > 1 else None
    return dataclasses.replace(
        registration,
        spans=tuple(
            dataclasses.replace(span, dst_unit_ordinal=destination_ordinal)
            for span in registration.spans
        ),
    )


def lower_glm_row_spans(
    *,
    tag: str,
    num_tokens: int,
    transfer_rank: int,
    parallelism: int,
    page_tokens: int,
    live_bytes_per_block: int,
    row_bytes: int,
    block_ids: Sequence[int],
) -> PoolSpanRegistration:
    """Lower a TP-replicated GLM cache to round-robin per-page byte spans.

    The caches are replicated, so page ownership is striped round-robin
    across the producer TP ranks. The final page's span is trimmed to whole
    packed rows (``row_bytes`` each).
    """
    if not tag:
        raise ValueError("pool tag must not be empty")
    if num_tokens <= 0:
        raise ValueError("num_tokens must be positive")
    if page_tokens <= 0:
        raise ValueError("page_tokens must be positive")
    if parallelism <= 0:
        raise ValueError("parallelism must be positive")
    if not 0 <= transfer_rank < parallelism:
        raise ValueError(
            f"transfer_rank {transfer_rank} is outside parallelism {parallelism}"
        )
    if row_bytes <= 0 or live_bytes_per_block <= 0:
        raise ValueError("row_bytes and live_bytes_per_block must be positive")
    if live_bytes_per_block % row_bytes:
        raise ValueError(
            "page live bytes must be whole rows: "
            f"live={live_bytes_per_block}, row_bytes={row_bytes}"
        )
    rows_per_page = live_bytes_per_block // row_bytes
    if page_tokens % rows_per_page:
        raise ValueError(
            "page tokens must spread evenly over the page's rows: "
            f"page_tokens={page_tokens}, rows_per_page={rows_per_page}"
        )
    tokens_per_row = page_tokens // rows_per_page

    num_pages = (num_tokens + page_tokens - 1) // page_tokens
    if len(block_ids) != num_pages:
        raise ValueError(
            "block_ids must cover the complete request page set: "
            f"got {len(block_ids)}, expected {num_pages} for "
            f"{num_tokens} tokens at {page_tokens} per page"
        )
    # Full pages, then a tail rounded up to whole rows.
    tail_tokens = num_tokens - (num_pages - 1) * page_tokens
    tail_bytes = ((tail_tokens + tokens_per_row - 1) // tokens_per_row) * row_bytes
    spans = tuple(
        PoolByteSpan(
            src_block_ordinal=page,
            src_offset_bytes=0,
            dst_block_index=0,
            dst_offset_bytes=page * live_bytes_per_block,
            size_bytes=(tail_bytes if page == num_pages - 1 else live_bytes_per_block),
        )
        for page in range(num_pages)
        if page % parallelism == transfer_rank
    )
    return PoolSpanRegistration(
        tag=tag,
        block_ids=tuple(int(block_id) for block_id in block_ids),
        spans=spans,
        declared_bytes=sum(span.size_bytes for span in spans),
        dst_space_version=1,
    )


def glm_dcp_chunk_bytes(
    *,
    page_tokens: int,
    live_bytes_per_block: int,
    row_bytes: int,
    interleave_tokens: int,
) -> int:
    """Bytes of one ``interleave_tokens`` chunk of a packed-row GLM page.

    A chunk must be whole packed rows and must not straddle a page, the same
    constraints the DCP cache writers put on the interleave.
    """
    if page_tokens <= 0:
        raise ValueError("page_tokens must be positive")
    if row_bytes <= 0 or live_bytes_per_block <= 0:
        raise ValueError("row_bytes and live_bytes_per_block must be positive")
    if live_bytes_per_block % row_bytes:
        raise ValueError(
            "page live bytes must be whole rows: "
            f"live={live_bytes_per_block}, row_bytes={row_bytes}"
        )
    rows_per_page = live_bytes_per_block // row_bytes
    if page_tokens % rows_per_page:
        raise ValueError(
            "page tokens must spread evenly over the page's rows: "
            f"page_tokens={page_tokens}, rows_per_page={rows_per_page}"
        )
    tokens_per_row = page_tokens // rows_per_page
    if interleave_tokens <= 0 or page_tokens % interleave_tokens:
        raise ValueError(
            "the DCP interleave must divide the page: "
            f"interleave_tokens={interleave_tokens}, page_tokens={page_tokens}"
        )
    if interleave_tokens % tokens_per_row:
        raise ValueError(
            "the DCP interleave must be whole packed rows: "
            f"interleave_tokens={interleave_tokens}, "
            f"tokens_per_row={tokens_per_row}"
        )
    return interleave_tokens // tokens_per_row * row_bytes


def lower_glm_dcp_row_spans(
    *,
    tag: str,
    num_tokens: int,
    page_tokens: int,
    live_bytes_per_block: int,
    row_bytes: int,
    block_ids: Sequence[int],
    dst_dcp_size: int,
    interleave_tokens: int,
) -> PoolSpanRegistration:
    """Lower a GLM cache holding every token to a DCP-sharded destination."""
    if not tag:
        raise ValueError("pool tag must not be empty")
    if num_tokens <= 0:
        raise ValueError("num_tokens must be positive")
    if dst_dcp_size <= 0:
        raise ValueError("dst_dcp_size must be positive")
    chunk_bytes = glm_dcp_chunk_bytes(
        page_tokens=page_tokens,
        live_bytes_per_block=live_bytes_per_block,
        row_bytes=row_bytes,
        interleave_tokens=interleave_tokens,
    )
    num_pages = (num_tokens + page_tokens - 1) // page_tokens
    if len(block_ids) != num_pages:
        raise ValueError(
            "block_ids must cover the complete request page set: "
            f"got {len(block_ids)}, expected {num_pages} for "
            f"{num_tokens} tokens at {page_tokens} per page"
        )
    chunks_per_page = page_tokens // interleave_tokens
    last_chunk = (num_tokens - 1) // interleave_tokens
    chunks_per_rank = last_chunk // dst_dcp_size + 1
    # Chunks 0..last_chunk come from the per-geometry cache; the chunks that pad
    # the count to a multiple of dst_dcp_size repeat the last chunk's source.
    spans = _cached_glm_dcp_row_prefix(
        last_chunk + 1, chunks_per_page, chunk_bytes, dst_dcp_size
    ) + tuple(
        _glm_dcp_row_span(chunk, last_chunk, chunks_per_page, chunk_bytes, dst_dcp_size)
        for chunk in range(last_chunk + 1, chunks_per_rank * dst_dcp_size)
    )
    return PoolSpanRegistration(
        tag=tag,
        block_ids=_as_block_ids_tuple(block_ids),
        spans=spans,
        declared_bytes=len(spans) * chunk_bytes,
        dst_space_version=1,
    )


def lower_glm_dcp_identity_spans(
    *,
    tag: str,
    num_tokens: int,
    page_tokens: int,
    dcp_size: int,
    dcp_rank: int,
    live_bytes_per_block: int,
    block_ids: Sequence[int],
    dst_unit: int | None = None,
) -> PoolSpanRegistration:
    """Lower one DCP rank's GLM cache to the same rank of the destination.

    Producer and destination run the same TP, DCP size, interleave and page,
    so each holds the same tokens of every scheduler block in the same page
    order. Every page ships whole, including the last one, so every
    destination rank gets the same extent; bytes past the request are never
    read before decode overwrites them. ``dst_unit`` is the destination unit
    (the TP rank) when TP > DCP puts each shard on several ranks; it defaults
    to ``dcp_rank``.
    """
    if not tag:
        raise ValueError("pool tag must not be empty")
    if num_tokens <= 0:
        raise ValueError("num_tokens must be positive")
    if page_tokens <= 0 or live_bytes_per_block <= 0:
        raise ValueError("page_tokens and live_bytes_per_block must be positive")
    if dcp_size <= 0 or not 0 <= dcp_rank < dcp_size:
        raise ValueError(f"dcp_rank {dcp_rank} is outside dcp_size {dcp_size}")
    if dst_unit is not None and (dst_unit < 0 or dst_unit % dcp_size != dcp_rank):
        raise ValueError(
            f"dst_unit {dst_unit} does not hold DCP shard {dcp_rank} of {dcp_size}"
        )
    scheduler_block_tokens = page_tokens * dcp_size
    num_pages = (num_tokens + scheduler_block_tokens - 1) // scheduler_block_tokens
    if len(block_ids) != num_pages:
        raise ValueError(
            "block_ids must cover the complete request scheduler block set: "
            f"got {len(block_ids)}, expected {num_pages} for {num_tokens} "
            f"tokens at {page_tokens} per page and DCP {dcp_size}"
        )
    dst_unit_ord = (
        (dcp_rank if dst_unit is None else dst_unit) if dcp_size > 1 else None
    )
    spans = _cached_glm_dcp_identity_spans(
        num_pages, live_bytes_per_block, dst_unit_ord
    )
    return PoolSpanRegistration(
        tag=tag,
        block_ids=_as_block_ids_tuple(block_ids),
        spans=spans,
        declared_bytes=num_pages * live_bytes_per_block,
        dst_space_version=1,
    )


def lower_dsv4_row_spans(
    *,
    tag: str,
    num_tokens: int,
    transfer_rank: int,
    parallelism: int,
    page_tokens: int,
    live_bytes_per_block: int,
    row_bytes: int,
    block_ids: Sequence[int],
) -> PoolSpanRegistration:
    """Lower one DeepSeek-V4 cache class to round-robin per-page byte spans."""
    if not tag:
        raise ValueError("pool tag must not be empty")
    if num_tokens <= 0:
        raise ValueError("num_tokens must be positive")
    if page_tokens <= 0:
        raise ValueError("page_tokens must be positive")
    if parallelism <= 0:
        raise ValueError("parallelism must be positive")
    if not 0 <= transfer_rank < parallelism:
        raise ValueError(
            f"transfer_rank {transfer_rank} is outside parallelism {parallelism}"
        )
    if row_bytes <= 0 or live_bytes_per_block <= 0:
        raise ValueError("row_bytes and live_bytes_per_block must be positive")
    if live_bytes_per_block % row_bytes:
        raise ValueError(
            "page live bytes must be whole rows: "
            f"live={live_bytes_per_block}, row_bytes={row_bytes}"
        )
    rows_per_page = live_bytes_per_block // row_bytes

    num_pages = (num_tokens + page_tokens - 1) // page_tokens
    if len(block_ids) != num_pages:
        raise ValueError(
            "block_ids must cover the complete request page set: "
            f"got {len(block_ids)}, expected {num_pages} for "
            f"{num_tokens} tokens at {page_tokens} per page"
        )
    tail_tokens = num_tokens - (num_pages - 1) * page_tokens
    tail_rows = -(-tail_tokens * rows_per_page // page_tokens)
    tail_bytes = tail_rows * row_bytes
    spans = tuple(
        PoolByteSpan(
            src_block_ordinal=page,
            src_offset_bytes=0,
            dst_block_index=0,
            dst_offset_bytes=page * live_bytes_per_block,
            size_bytes=(tail_bytes if page == num_pages - 1 else live_bytes_per_block),
        )
        for page in range(num_pages)
        if page % parallelism == transfer_rank
    )
    return PoolSpanRegistration(
        tag=tag,
        block_ids=tuple(int(block_id) for block_id in block_ids),
        spans=spans,
        declared_bytes=sum(span.size_bytes for span in spans),
        dst_space_version=1,
    )


def lower_glm_dcp_page_scatter_spans(
    *,
    tag: str,
    num_tokens: int,
    page_tokens: int,
    src_dcp_size: int,
    src_dcp_rank: int,
    dst_dcp_size: int,
    live_bytes_per_block: int,
    block_ids: Sequence[int],
) -> PoolSpanRegistration:
    """Lower one DCP rank of a pipeline stage to a larger DCP destination.

    Both legs page at their DCP interleave, so a page holds one interleave
    chunk of the request: global page ``g`` sits on source rank
    ``g % src_dcp_size`` at local page ``g // src_dcp_size``, and on
    destination rank ``g % dst_dcp_size`` at local page ``g // dst_dcp_size``.
    Every page ships whole. This rank feeds the destination ranks congruent
    to it modulo ``src_dcp_size``, each with the same number of pages; pages
    past the request repeat this rank's last page, and decode never reads
    them before overwriting them.
    """
    if not tag:
        raise ValueError("pool tag must not be empty")
    if num_tokens <= 0:
        raise ValueError("num_tokens must be positive")
    if page_tokens <= 0 or live_bytes_per_block <= 0:
        raise ValueError("page_tokens and live_bytes_per_block must be positive")
    if src_dcp_size <= 0 or not 0 <= src_dcp_rank < src_dcp_size:
        raise ValueError(
            f"src_dcp_rank {src_dcp_rank} is outside src_dcp_size {src_dcp_size}"
        )
    if dst_dcp_size <= 0 or dst_dcp_size % src_dcp_size:
        raise ValueError(
            "the destination DCP size must be a multiple of the source's: "
            f"dst_dcp_size={dst_dcp_size}, src_dcp_size={src_dcp_size}"
        )
    scheduler_block_tokens = page_tokens * src_dcp_size
    num_blocks = (num_tokens + scheduler_block_tokens - 1) // scheduler_block_tokens
    if len(block_ids) != num_blocks:
        raise ValueError(
            "block_ids must cover the complete request scheduler block set: "
            f"got {len(block_ids)}, expected {num_blocks} for {num_tokens} "
            f"tokens at {page_tokens} per page and DCP {src_dcp_size}"
        )
    last_page = (num_tokens - 1) // page_tokens
    pages_per_dst = last_page // dst_dcp_size + 1
    dst_per_src = dst_dcp_size // src_dcp_size
    spans = []
    for j in range(dst_per_src):
        dst_unit = src_dcp_rank + src_dcp_size * j
        for m in range(pages_per_dst):
            local_page = j + dst_per_src * m
            spans.append(
                PoolByteSpan(
                    src_block_ordinal=min(local_page, num_blocks - 1),
                    src_offset_bytes=0,
                    dst_block_index=0,
                    dst_offset_bytes=m * live_bytes_per_block,
                    size_bytes=live_bytes_per_block,
                    dst_unit_ordinal=dst_unit if dst_dcp_size > 1 else None,
                )
            )
    return PoolSpanRegistration(
        tag=tag,
        block_ids=tuple(int(block_id) for block_id in block_ids),
        spans=tuple(spans),
        declared_bytes=len(spans) * live_bytes_per_block,
        dst_space_version=1,
    )


def _pp_dcp_chunk_bytes(
    *,
    tag: str,
    page_tokens: int,
    live_bytes_per_block: int,
    row_bytes: int,
    interleave_tokens: int,
) -> int:
    """Bytes of one interleave chunk; a SparseCore RoPE row holds its tokens
    in order (16 words each when packed), so a chunk may be part of a row."""
    rows = live_bytes_per_block // row_bytes if row_bytes > 0 else 0
    tokens_per_row = page_tokens // rows if rows > 0 else 0
    if (
        class_tag(tag) == TAG_MLA_ROPE
        and tokens_per_row > interleave_tokens > 0
        and tokens_per_row % interleave_tokens == 0
        and row_bytes % tokens_per_row == 0
    ):
        return interleave_tokens * (row_bytes // tokens_per_row)
    return glm_dcp_chunk_bytes(
        page_tokens=page_tokens,
        live_bytes_per_block=live_bytes_per_block,
        row_bytes=row_bytes,
        interleave_tokens=interleave_tokens,
    )


def lower_glm_pp_dcp_row_spans(
    *,
    tag: str,
    num_tokens: int,
    page_tokens: int,
    src_dcp_size: int,
    src_dcp_rank: int,
    dst_dcp_size: int,
    interleave_tokens: int,
    live_bytes_per_block: int,
    row_bytes: int,
    block_ids: Sequence[int],
) -> PoolSpanRegistration:
    """Lower one DCP rank of a pipeline stage to a larger DCP destination at
    an interleave below the page size.

    Global interleave chunk ``g`` sits on source rank ``g % src_dcp_size`` at
    local chunk ``g // src_dcp_size`` and on destination rank
    ``g % dst_dcp_size`` at local chunk ``g // dst_dcp_size``, so destination
    rank ``src_dcp_rank + src_dcp_size * j`` takes this rank's local chunks
    ``j, j + k, j + 2k, ...`` with ``k = dst_dcp_size // src_dcp_size``. Each
    chunk ships as one span of packed rows. Every destination rank gets the
    same chunk count; chunks past the request repeat this rank's last chunk,
    and decode never reads them before overwriting them.
    """
    if not tag:
        raise ValueError("pool tag must not be empty")
    if num_tokens <= 0:
        raise ValueError("num_tokens must be positive")
    if src_dcp_size <= 0 or not 0 <= src_dcp_rank < src_dcp_size:
        raise ValueError(
            f"src_dcp_rank {src_dcp_rank} is outside src_dcp_size {src_dcp_size}"
        )
    if dst_dcp_size <= 0 or dst_dcp_size % src_dcp_size:
        raise ValueError(
            "the destination DCP size must be a multiple of the source's: "
            f"dst_dcp_size={dst_dcp_size}, src_dcp_size={src_dcp_size}"
        )
    if interleave_tokens <= 0 or page_tokens % interleave_tokens:
        raise ValueError(
            f"interleave_tokens {interleave_tokens} must divide page_tokens "
            f"{page_tokens}"
        )
    chunk_bytes = _pp_dcp_chunk_bytes(
        tag=tag,
        page_tokens=page_tokens,
        live_bytes_per_block=live_bytes_per_block,
        row_bytes=row_bytes,
        interleave_tokens=interleave_tokens,
    )
    scheduler_block_tokens = page_tokens * src_dcp_size
    num_blocks = (num_tokens + scheduler_block_tokens - 1) // scheduler_block_tokens
    if len(block_ids) != num_blocks:
        raise ValueError(
            "block_ids must cover the complete request scheduler block set: "
            f"got {len(block_ids)}, expected {num_blocks} for {num_tokens} "
            f"tokens at {page_tokens} per page and DCP {src_dcp_size}"
        )
    chunks_per_page = page_tokens // interleave_tokens
    last_chunk = (num_tokens - 1) // interleave_tokens
    chunks_per_dst = last_chunk // dst_dcp_size + 1
    local_chunks = (
        (last_chunk - src_dcp_rank) // src_dcp_size + 1
        if src_dcp_rank <= last_chunk
        else 0
    )
    last_local = max(local_chunks - 1, 0)
    dst_per_src = dst_dcp_size // src_dcp_size
    spans = []
    for j in range(dst_per_src):
        dst_unit = src_dcp_rank + src_dcp_size * j
        for m in range(chunks_per_dst):
            local_chunk = min(j + dst_per_src * m, last_local)
            page, chunk_in_page = divmod(local_chunk, chunks_per_page)
            spans.append(
                PoolByteSpan(
                    src_block_ordinal=min(page, num_blocks - 1),
                    src_offset_bytes=chunk_in_page * chunk_bytes,
                    dst_block_index=0,
                    dst_offset_bytes=m * chunk_bytes,
                    size_bytes=chunk_bytes,
                    dst_unit_ordinal=dst_unit if dst_dcp_size > 1 else None,
                )
            )
    return PoolSpanRegistration(
        tag=tag,
        block_ids=tuple(int(block_id) for block_id in block_ids),
        spans=tuple(spans),
        declared_bytes=len(spans) * chunk_bytes,
        dst_space_version=1,
    )
