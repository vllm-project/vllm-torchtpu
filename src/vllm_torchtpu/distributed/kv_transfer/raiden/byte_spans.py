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
"""Native byte-span declarations for Stage-3 resharding.

The producer lowers the PCP kernel's token ownership directly to the byte
ranges consumed by Raiden.  GDN state is head-sharded across PCP ranks, so its
declaration similarly lowers each rank's compact local state into the
corresponding head ranges of the full destination state.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Sequence

from .tags import KDA_RING_TAGS, TAG_GDN_CONV, TAG_GDN_SSM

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

    The rank-local conv row is segment-major, ``[Q_r | K_r | V_r]``.  Rank
    r's Q lands at ``Q_base + r * size`` in the full-width destination row,
    and likewise its K and V, so the destination holds the logical
    ``[Q | K | V]`` the pooled kernel reads, with no permutation after the
    transfer.  Each rank contributes one span per segment per tap; every
    span offset and size must be a whole multiple of the physical pool
    token so the raw (physical-byte) transport moves them
    placement-exactly.  With the unified pool's fp32 conv state this holds
    up to an 8-way head split (Qwen3.5: 2 key heads x 128 x 4 B = 1024 B).

    The QK pair-blocked vocabulary (``gdn_conv_qk``/``gdn_conv_v``) is still
    lowered, but the pool manifest no longer emits it: with fan-in > 1 it
    leaves the QK block rank-grouped, which the pooled kernel cannot read.

    SSM state is head-major and whole-token aligned: one contiguous span
    at a rank-dependent destination offset.

    ``regions`` comes from the admitted source pool manifest.  Sub-token
    segments (for example bf16 conv at an 8-way split) fail closed in the
    whole-token guard below.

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
        # QK pair-blocked layout: the rank's QK block shares whole pool
        # tokens, so one QK span and one V span per tap are placement-exact.
        # The pool manifest rejects it for the unified pool; kept for
        # manifests built elsewhere.
        qk = normalized["gdn_conv_qk"]
        v = normalized["gdn_conv_v"]
        taps = qk[3]
        if v[3] != taps:
            raise ValueError("GDN conv qk/v regions disagree on tap count")
        segments = (("qk", qk, qk[2] * qk[4]), ("v", v, v[2] * v[4]))
    elif names == {"gdn_conv_q", "gdn_conv_k", "gdn_conv_v"}:
        # Segment-major layout: each per-rank segment is a whole-token
        # multiple on its own, so one span per segment per tap is
        # placement-exact.  Sub-token Q/K segments fail closed in the
        # alignment guard below.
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
                "(sub-token Q/K segments are not supported by the unified pool): "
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


# KDA conv rows, and Kimi-K3.1's DSpark ring pools, which move as conv rows do.
_KDA_ROWS_TAGS = (f"{TAG_GDN_CONV}.", *KDA_RING_TAGS)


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
    elif tag == TAG_GDN_CONV or tag.startswith(_KDA_ROWS_TAGS):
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


def lower_kda_state_fanout_spans(
    *,
    tag: str,
    block_id: int,
    transfer_rank: int,
    fan_out: int,
    regions: Sequence[object],
) -> PoolSpanRegistration:
    """Send each of a rank's stacked KDA state blocks to the decode rank it
    belongs to: stacked block g of rank r goes whole to unit ``fan_out * r +
    g``, whose state block has the same layout."""
    if not tag:
        raise ValueError("state pool tag must not be empty")
    if block_id < 0:
        raise ValueError("state block id must be non-negative")
    if transfer_rank < 0:
        raise ValueError("transfer rank must be non-negative")
    if fan_out <= 0:
        raise ValueError("fan_out must be positive")
    if tag == TAG_GDN_SSM or tag.startswith(f"{TAG_GDN_SSM}."):
        expected_name = "gdn_ssm"
    elif tag == TAG_GDN_CONV or tag.startswith(_KDA_ROWS_TAGS):
        expected_name = "kda_conv_rank_blocks"
    else:
        raise ValueError(f"unsupported KDA state tag {tag!r}")
    if len(regions) != 1:
        raise ValueError(f"KDA state fan-out requires one region ({tag})")
    region = regions[0]
    size = int(_region_value(region, "unit_bytes"))
    if (
        _region_value(region, "name") != expected_name
        or int(_region_value(region, "offset_bytes")) != 0
        or int(_region_value(region, "num_units")) != fan_out
        or int(_region_value(region, "units_per_stride")) != 1
        or int(_region_value(region, "stride_bytes")) <= size
        or size <= 0
    ):
        raise ValueError(
            f"KDA state fan-out requires one unit per stacked state block ({tag})"
        )
    spans = tuple(
        PoolByteSpan(
            0, g * size, 0, 0, size, dst_unit_ordinal=fan_out * transfer_rank + g
        )
        for g in range(fan_out)
    )
    return PoolSpanRegistration(tag, (int(block_id),), spans, fan_out * size)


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
    spans = []
    for chunk in range(chunks_per_rank * dst_dcp_size):
        src_page, src_chunk = divmod(min(chunk, last_chunk), chunks_per_page)
        spans.append(
            PoolByteSpan(
                src_block_ordinal=src_page,
                src_offset_bytes=src_chunk * chunk_bytes,
                dst_block_index=0,
                dst_offset_bytes=chunk // dst_dcp_size * chunk_bytes,
                size_bytes=chunk_bytes,
                dst_unit_ordinal=chunk % dst_dcp_size if dst_dcp_size > 1 else None,
            )
        )
    return PoolSpanRegistration(
        tag=tag,
        block_ids=tuple(int(block_id) for block_id in block_ids),
        spans=tuple(spans),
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
) -> PoolSpanRegistration:
    """Lower one DCP rank's GLM cache to the same DCP rank of the destination.

    Producer and destination run the same DCP size, interleave and page size,
    so rank k holds the same tokens of every scheduler block on both sides and
    each page ships whole to the same page slot. Unlike lower_glm_row_spans,
    which trims the tail, the last page ships whole too: its slots past the
    rank's local token count (the whole page on a rank that owns no token of
    the tail block) carry stale bytes from the page's previous occupant. That
    is safe because the consumer reads no slot past its local token count and
    decode overwrites those slots as it appends.
    """
    if not tag:
        raise ValueError("pool tag must not be empty")
    if num_tokens <= 0:
        raise ValueError("num_tokens must be positive")
    if page_tokens <= 0 or live_bytes_per_block <= 0:
        raise ValueError("page_tokens and live_bytes_per_block must be positive")
    if dcp_size <= 1 or not 0 <= dcp_rank < dcp_size:
        raise ValueError(
            "dcp_rank must be in [0, dcp_size) with dcp_size > 1, got "
            f"dcp_rank={dcp_rank}, dcp_size={dcp_size}"
        )
    scheduler_block_tokens = page_tokens * dcp_size
    num_pages = (num_tokens + scheduler_block_tokens - 1) // scheduler_block_tokens
    if len(block_ids) != num_pages:
        raise ValueError(
            "block_ids must cover the complete request scheduler block set: "
            f"got {len(block_ids)}, expected {num_pages} for {num_tokens} "
            f"tokens at {page_tokens} per page and DCP {dcp_size}"
        )
    spans = tuple(
        PoolByteSpan(
            src_block_ordinal=page,
            src_offset_bytes=0,
            dst_block_index=0,
            dst_offset_bytes=page * live_bytes_per_block,
            size_bytes=live_bytes_per_block,
            dst_unit_ordinal=dcp_rank,
        )
        for page in range(num_pages)
    )
    return PoolSpanRegistration(
        tag=tag,
        block_ids=tuple(int(block_id) for block_id in block_ids),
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
    # The SAL indexer cache puts tokens along the lane axis and spreads each
    # token's head-dim + scale across all 33 rows, so a partial page still
    # needs every row.
    tail_rows = (
        rows_per_page
        if tag.startswith("dsv4.idx")
        else -(-tail_tokens * rows_per_page // page_tokens)
    )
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


def lower_dcp_page_spans(
    *,
    tag: str,
    transfer_rank: int,
    live_bytes_per_block: int,
    block_ids: Sequence[int],
    sub_blocks: int = 1,
) -> PoolSpanRegistration:
    """Lower one rank's share of a decode-context-parallel cache.

    Under vLLM decode context parallelism every rank holds a different page
    under each of the request's logical block ids (rank r: global page
    ``N j + r`` at logical block j), so no page is replicated and there is
    nothing to stripe: rank r sends every one of its blocks, whole, to the
    destination unit of the same ordinal, which holds the same share. Spans
    address the request-global compact byte space (block j at ``j *
    live_bytes_per_block``) so the controller can still clip a destination
    prefix hit (``dst_skip_bytes``, whole logical blocks); every destination
    unit is covered over the same extents (full final page included).

    ``sub_blocks``: each source block stacks that many equal destination
    pages, page i of rank r's block j going to unit ``sub_blocks * r + i``
    at its block j (a prefill context-parallel rank whose block holds the
    pages of several decode-context-parallel ranks).
    """
    if not tag:
        raise ValueError("pool tag must not be empty")
    if transfer_rank < 0:
        raise ValueError("transfer rank must be non-negative")
    if live_bytes_per_block <= 0:
        raise ValueError("live_bytes_per_block must be positive")
    if sub_blocks <= 0 or live_bytes_per_block % sub_blocks:
        raise ValueError(
            f"a block of {live_bytes_per_block} live bytes does not split "
            f"into {sub_blocks} destination pages"
        )
    page_bytes = live_bytes_per_block // sub_blocks
    spans = tuple(
        PoolByteSpan(
            src_block_ordinal=j,
            src_offset_bytes=i * page_bytes,
            dst_block_index=0,
            dst_offset_bytes=j * page_bytes,
            size_bytes=page_bytes,
            dst_unit_ordinal=sub_blocks * transfer_rank + i,
        )
        for j in range(len(block_ids))
        for i in range(sub_blocks)
    )
    return PoolSpanRegistration(
        tag=tag,
        block_ids=tuple(int(block_id) for block_id in block_ids),
        spans=spans,
        declared_bytes=len(spans) * page_bytes,
        dst_space_version=1,
    )


def lower_dcp_page_spans_to_dcp(
    *,
    tag: str,
    transfer_rank: int,
    live_bytes_per_block: int,
    block_ids: Sequence[int],
    src_dcp_size: int,
    dst_dcp_size: int,
    dst_units: int,
    num_tokens: int,
    page_tokens: int,
    sub_blocks: int = 1,
) -> PoolSpanRegistration:
    """Lower one rank's share of a decode-context-parallel cache to a
    destination with a smaller DCP degree that divides it.

    Source rank r holds global page ``src_dcp_size * j + r`` at logical
    block j. At the destination, page g belongs to every unit u with
    ``u % dst_dcp_size == g % dst_dcp_size`` (the DCP groups are
    contiguous destination units, so each group holds a full copy), at local page
    ``g // dst_dcp_size`` of its compact byte space. Pages past the
    destination's ``ceil(num_tokens / (page_tokens * dst_dcp_size))``
    blocks are padding and are not sent, so every destination unit is
    covered over the same extents.

    ``sub_blocks``: each source block stacks that many pages (a prefill
    context-parallel rank of a pipeline stage), page i of rank r's block j
    being global page ``src_dcp_size * j + sub_blocks * r + i``;
    ``src_dcp_size`` counts the pages of a logical block and
    ``page_tokens`` a page's tokens.
    """
    if not tag:
        raise ValueError("pool tag must not be empty")
    if live_bytes_per_block <= 0:
        raise ValueError("live_bytes_per_block must be positive")
    if sub_blocks <= 0 or live_bytes_per_block % sub_blocks:
        raise ValueError(
            f"a block of {live_bytes_per_block} live bytes does not split "
            f"into {sub_blocks} destination pages"
        )
    if not 0 <= transfer_rank * sub_blocks < src_dcp_size:
        raise ValueError("transfer rank must be a source DCP rank")
    if src_dcp_size % dst_dcp_size or dst_units % dst_dcp_size:
        raise ValueError(
            "destination DCP size must divide the source DCP size and the "
            "destination unit count"
        )
    page_bytes = live_bytes_per_block // sub_blocks
    dst_blocks = -(-int(num_tokens) // (page_tokens * dst_dcp_size))
    spans = []
    for j in range(len(block_ids)):
        for i in range(sub_blocks):
            page = src_dcp_size * j + sub_blocks * transfer_rank + i
            local = page // dst_dcp_size
            if local >= dst_blocks:
                continue
            for unit in range(page % dst_dcp_size, dst_units, dst_dcp_size):
                spans.append(
                    PoolByteSpan(
                        src_block_ordinal=j,
                        src_offset_bytes=i * page_bytes,
                        dst_block_index=0,
                        dst_offset_bytes=local * page_bytes,
                        size_bytes=page_bytes,
                        dst_unit_ordinal=unit,
                    )
                )
    return PoolSpanRegistration(
        tag=tag,
        block_ids=tuple(int(block_id) for block_id in block_ids),
        spans=tuple(spans),
        declared_bytes=len(spans) * page_bytes,
        dst_space_version=1,
    )
