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
from collections.abc import Mapping, Sequence

from .tags import TAG_GDN_CONV, TAG_GDN_SSM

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


def lower_head_major_dcp_spans(
    *,
    tag: str,
    num_tokens: int,
    page_tokens: int,
    live_bytes_per_block: int,
    num_heads: int,
    block_ids: Sequence[int],
    dst_dcp_size: int,
    dst_head_ranks: int,
) -> PoolSpanRegistration:
    """Lower a head-major cache holding every token and all ``num_heads``
    heads (page ``b``: head ``h``'s tokens of block ``b`` at chunk ``h``) to
    a destination sharding heads and tokens over DCP (`cp_draft_attention`):
    head ``h`` on ranks ``h * dst_head_ranks ..``, global block ``b`` on its
    rank ``b % dst_head_ranks`` at block slot ``(b % dcp) // dst_head_ranks``
    of the page of logical block ``b // dcp``. A destination page holds
    ``dcp // dst_head_ranks == num_heads`` block chunks of one head, the
    bytes of a source page, so every chunk is one span into the destination
    rank's request-global byte space (``dst_space_version=1``). As in
    `lower_glm_dcp_row_spans` every rank receives whole logical blocks: past
    the last source page the last page repeats into slots past the tokens.
    """
    if not tag:
        raise ValueError("pool tag must not be empty")
    if num_tokens <= 0 or page_tokens <= 0:
        raise ValueError("num_tokens and page_tokens must be positive")
    if num_heads <= 0 or live_bytes_per_block % num_heads:
        raise ValueError(
            f"{num_heads} heads do not split a {live_bytes_per_block}-byte page"
        )
    if dst_head_ranks <= 0 or dst_dcp_size % dst_head_ranks:
        raise ValueError(
            f"dst_head_ranks={dst_head_ranks} must divide dst_dcp={dst_dcp_size}"
        )
    if dst_dcp_size // dst_head_ranks != num_heads:
        raise ValueError(
            "a destination page must hold one block per source head: "
            f"dcp={dst_dcp_size} // head_ranks={dst_head_ranks} != "
            f"heads={num_heads}"
        )
    num_pages = (num_tokens + page_tokens - 1) // page_tokens
    if len(block_ids) != num_pages:
        raise ValueError(
            "block_ids must cover the complete request page set: "
            f"got {len(block_ids)}, expected {num_pages} for "
            f"{num_tokens} tokens at {page_tokens} per page"
        )
    chunk_bytes = live_bytes_per_block // num_heads
    logical_blocks = (num_pages + dst_dcp_size - 1) // dst_dcp_size
    spans = []
    for block in range(logical_blocks * dst_dcp_size):
        src_page = min(block, num_pages - 1)
        slot = (
            block // dst_dcp_size * num_heads
            + block % dst_dcp_size // dst_head_ranks
        )
        for head in range(num_heads):
            unit = head * dst_head_ranks + block % dst_head_ranks
            spans.append(
                PoolByteSpan(
                    src_block_ordinal=src_page,
                    src_offset_bytes=head * chunk_bytes,
                    dst_block_index=0,
                    dst_offset_bytes=slot * chunk_bytes,
                    size_bytes=chunk_bytes,
                    dst_unit_ordinal=unit if dst_dcp_size > 1 else None,
                )
            )
    return PoolSpanRegistration(
        tag=tag,
        block_ids=tuple(int(block_id) for block_id in block_ids),
        spans=tuple(spans),
        declared_bytes=len(spans) * chunk_bytes,
        dst_space_version=1,
    )


def lower_symmetric_identity_spans(
    *,
    tag: str,
    num_tokens: int,
    page_tokens: int,
    dcp_size: int,
    transfer_rank: int,
    transfer_parallelism: int,
    live_bytes_per_block: int,
    block_ids: Sequence[int],
) -> PoolSpanRegistration:
    """Lower one symmetric TP/DCP rank's whole pages to the same consumer rank.

    Producer and destination run the same TP, DCP, interleave, and page size,
    so rank ``transfer_rank`` holds identical head/token ownership on both
    sides and each scheduler page ships whole into request-global destination
    byte space (``dst_space_version=1``), enabling per-tag ``dst_skip_bytes``
    prefix clipping on the consumer.
    """
    if not tag:
        raise ValueError("pool tag must not be empty")
    if num_tokens <= 0:
        raise ValueError("num_tokens must be positive")
    if page_tokens <= 0 or live_bytes_per_block <= 0:
        raise ValueError("page_tokens and live_bytes_per_block must be positive")
    if dcp_size <= 0:
        raise ValueError(f"dcp_size must be positive, got {dcp_size}")
    if transfer_parallelism <= 0 or not 0 <= transfer_rank < transfer_parallelism:
        raise ValueError(
            f"transfer_rank={transfer_rank} outside parallelism={transfer_parallelism}"
        )
    scheduler_block_tokens = page_tokens * dcp_size
    num_pages = (num_tokens + scheduler_block_tokens - 1) // scheduler_block_tokens
    if len(block_ids) != num_pages:
        raise ValueError(
            "block_ids must cover the complete request scheduler block set: "
            f"got {len(block_ids)}, expected {num_pages} for {num_tokens} "
            f"tokens at {page_tokens} per page and DCP {dcp_size}"
        )
    dst_unit_ordinal = transfer_rank if transfer_parallelism > 1 else None
    spans = tuple(
        PoolByteSpan(
            src_block_ordinal=page,
            src_offset_bytes=0,
            dst_block_index=0,
            dst_offset_bytes=page * live_bytes_per_block,
            size_bytes=live_bytes_per_block,
            dst_unit_ordinal=dst_unit_ordinal,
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


def lower_request_owned_spans(
    *,
    tag: str,
    num_tokens: int,
    page_tokens: int,
    dcp_size: int,
    transfer_rank: int,
    owner_unit: int,
    live_bytes_per_block: int,
    block_ids: Sequence[int],
) -> PoolSpanRegistration:
    """Lower one DCP producer rank's whole pages to a request-owned destination.

    The producer runs DCP ``dcp_size``: its rank ``transfer_rank`` holds the
    request's 128-token pages ``c`` with ``c % dcp_size == transfer_rank``, its
    local page ``j`` being page ``c = j * dcp_size + transfer_rank``. The
    destination keeps every page of the request on one unit, ``owner_unit``
    (MiniMax-M3 decode_dp_attention: one scheduler block per page), so page
    ``c`` lands at offset ``c * live_bytes_per_block`` of the owner's
    request-global byte space (``dst_space_version=1``); the other units get
    no span of this request.
    """
    if not tag:
        raise ValueError("pool tag must not be empty")
    if num_tokens <= 0 or page_tokens <= 0 or live_bytes_per_block <= 0:
        raise ValueError("num_tokens, page_tokens, live_bytes_per_block must be positive")
    if dcp_size <= 0 or not 0 <= transfer_rank < dcp_size:
        raise ValueError(f"transfer_rank={transfer_rank} outside dcp_size={dcp_size}")
    if owner_unit < 0:
        raise ValueError(f"owner_unit must be >= 0, got {owner_unit}")
    pages = (num_tokens + page_tokens - 1) // page_tokens
    local_pages = (pages - transfer_rank + dcp_size - 1) // dcp_size
    scheduler_blocks = (num_tokens + page_tokens * dcp_size - 1) // (page_tokens * dcp_size)
    if len(block_ids) != scheduler_blocks:
        raise ValueError(
            "block_ids must cover the producer's scheduler blocks: got "
            f"{len(block_ids)}, expected {scheduler_blocks}"
        )
    spans = tuple(
        PoolByteSpan(
            src_block_ordinal=j,
            src_offset_bytes=0,
            dst_block_index=0,
            dst_offset_bytes=(j * dcp_size + transfer_rank) * live_bytes_per_block,
            size_bytes=live_bytes_per_block,
            dst_unit_ordinal=owner_unit,
        )
        for j in range(local_pages)
    )
    return PoolSpanRegistration(
        tag=tag,
        block_ids=tuple(int(b) for b in block_ids),
        spans=spans,
        declared_bytes=local_pages * live_bytes_per_block,
        dst_space_version=1,
    )


def lower_request_owned_draft_spans(
    *,
    tag: str,
    num_tokens: int,
    page_tokens: int,
    src_dcp_size: int,
    transfer_rank: int,
    head_ranks: int,
    split: int,
    live_bytes_per_block: int,
    block_ids: Sequence[int],
    unit_base: int,
) -> PoolSpanRegistration:
    """Lower a DCP producer rank's DSpark draft pages (`cp_draft_attention`)
    to a request-owned decode's tensor-parallel split draft KV.

    Producer: DCP ``src_dcp_size``, ``head_ranks`` ranks per draft KV head;
    rank ``h * head_ranks + j`` holds head ``h`` of the 128-token blocks
    ``b`` with ``b % head_ranks == j``, block ``b`` at slot
    ``(b % dcp) // head_ranks`` of the page of scheduler block ``b // dcp``
    (each slot one block of one head, token-heads in position order).

    Decode (`dflash.draft_kv_tp_split`, DCP 1): every rank keeps every engine
    block id; engine block ``b`` is ``split`` sub-blocks of
    ``page_tokens // split`` tokens, sub-block ``k`` of head ``h`` on rank
    ``h * head_ranks + k % head_ranks`` at slot ``k // head_ranks`` of that
    rank's page ``b``. So each source block slot ships as ``split`` chunks
    to absolute head units ``unit_base + h * head_ranks + k % head_ranks``
    at offset ``b * dst_page + (k // head_ranks) * chunk`` of the unit's
    request-global byte space (``dst_space_version=1``; the destination
    pages are the engine block ids, ``dst_page = chunk * split //
    head_ranks``). As elsewhere, slots past the last token ship whole.
    """
    if not tag:
        raise ValueError("pool tag must not be empty")
    if num_tokens <= 0 or page_tokens <= 0 or live_bytes_per_block <= 0:
        raise ValueError("num_tokens, page_tokens, live_bytes_per_block must be positive")
    if head_ranks <= 0 or src_dcp_size % head_ranks:
        raise ValueError(
            f"head_ranks={head_ranks} must divide src_dcp_size={src_dcp_size}"
        )
    if not 0 <= transfer_rank < src_dcp_size:
        raise ValueError(
            f"transfer_rank={transfer_rank} outside src_dcp_size={src_dcp_size}"
        )
    if split <= 0 or split % head_ranks or page_tokens % split:
        raise ValueError(
            f"split={split} must be a multiple of head_ranks={head_ranks} "
            f"dividing page_tokens={page_tokens}"
        )
    if unit_base < 0:
        raise ValueError(f"unit_base must be >= 0, got {unit_base}")
    slots = src_dcp_size // head_ranks
    if live_bytes_per_block % (slots * split):
        raise ValueError(
            f"a {live_bytes_per_block}-byte draft page is not {slots} slots of "
            f"{split} chunks"
        )
    slot_bytes = live_bytes_per_block // slots
    chunk = slot_bytes // split
    dst_page = chunk * (split // head_ranks)
    pages = (num_tokens + page_tokens - 1) // page_tokens
    scheduler_blocks = (num_tokens + page_tokens * src_dcp_size - 1) // (
        page_tokens * src_dcp_size
    )
    if len(block_ids) != scheduler_blocks:
        raise ValueError(
            "block_ids must cover the producer's scheduler blocks: got "
            f"{len(block_ids)}, expected {scheduler_blocks}"
        )
    head, parity = divmod(transfer_rank, head_ranks)
    spans = []
    for ordinal in range(scheduler_blocks):
        for slot in range(slots):
            block = ordinal * src_dcp_size + slot * head_ranks + parity
            if block >= pages:
                continue
            for k in range(split):
                spans.append(
                    PoolByteSpan(
                        src_block_ordinal=ordinal,
                        src_offset_bytes=slot * slot_bytes + k * chunk,
                        dst_block_index=0,
                        dst_offset_bytes=block * dst_page + k // head_ranks * chunk,
                        size_bytes=chunk,
                        dst_unit_ordinal=unit_base + head * head_ranks + k % head_ranks,
                    )
                )
    return PoolSpanRegistration(
        tag=tag,
        block_ids=tuple(int(b) for b in block_ids),
        spans=tuple(spans),
        declared_bytes=len(spans) * chunk,
        dst_space_version=1,
    )


def lower_request_owned_head_major_draft_spans(
    *,
    tag: str,
    num_tokens: int,
    page_tokens: int,
    num_heads: int,
    head_ranks: int,
    split: int,
    live_bytes_per_block: int,
    block_ids: Sequence[int],
    unit_base: int,
) -> PoolSpanRegistration:
    """Lower a pipeline stage's head-major DSpark draft pages
    (pp_draft_kv_head_major) to a request-owned decode's tensor-parallel
    split draft KV.

    Producer: one stage holding every token and all ``num_heads`` draft KV
    heads, page ``b`` (one 128-token block, one scheduler block) holding
    head ``h``'s tokens at chunk ``h`` -- the bytes of a
    `cp_draft_attention` slot (one block of one head), as
    `lower_head_major_dcp_spans` ships them.

    Decode: as `lower_request_owned_draft_spans`: engine block ``b`` is
    ``split`` sub-blocks; sub-block ``k`` of head ``h`` goes to absolute
    head unit ``unit_base + h * head_ranks + k % head_ranks`` at offset
    ``b * dst_page + (k // head_ranks) * chunk`` of the unit's
    request-global byte space (``dst_space_version=1``), ``chunk`` being
    the sub-block's bytes and ``dst_page = chunk * split // head_ranks``.
    """
    if not tag:
        raise ValueError("pool tag must not be empty")
    if num_tokens <= 0 or page_tokens <= 0 or live_bytes_per_block <= 0:
        raise ValueError("num_tokens, page_tokens, live_bytes_per_block must be positive")
    if num_heads <= 0 or head_ranks <= 0:
        raise ValueError(
            f"num_heads={num_heads} and head_ranks={head_ranks} must be positive"
        )
    if split <= 0 or split % head_ranks or page_tokens % split:
        raise ValueError(
            f"split={split} must be a multiple of head_ranks={head_ranks} "
            f"dividing page_tokens={page_tokens}"
        )
    if unit_base < 0:
        raise ValueError(f"unit_base must be >= 0, got {unit_base}")
    if live_bytes_per_block % (num_heads * split):
        raise ValueError(
            f"a {live_bytes_per_block}-byte draft page is not {num_heads} heads "
            f"of {split} chunks"
        )
    head_bytes = live_bytes_per_block // num_heads
    chunk = head_bytes // split
    dst_page = chunk * (split // head_ranks)
    pages = (num_tokens + page_tokens - 1) // page_tokens
    if len(block_ids) != pages:
        raise ValueError(
            "block_ids must cover the complete request page set: got "
            f"{len(block_ids)}, expected {pages}"
        )
    spans = [
        PoolByteSpan(
            src_block_ordinal=block,
            src_offset_bytes=head * head_bytes + k * chunk,
            dst_block_index=0,
            dst_offset_bytes=block * dst_page + k // head_ranks * chunk,
            size_bytes=chunk,
            dst_unit_ordinal=unit_base + head * head_ranks + k % head_ranks,
        )
        for block in range(pages)
        for head in range(num_heads)
        for k in range(split)
    ]
    return PoolSpanRegistration(
        tag=tag,
        block_ids=tuple(int(b) for b in block_ids),
        spans=tuple(spans),
        declared_bytes=len(spans) * chunk,
        dst_space_version=1,
    )


def lower_request_owned_packed_draft_spans(
    *,
    tag: str,
    num_tokens: int,
    page_tokens: int,
    num_heads: int,
    head_ranks: int,
    split: int,
    layers: int,
    live_bytes_per_block: int,
    block_ids: Sequence[int],
    unit_base: int,
) -> PoolSpanRegistration:
    """`lower_request_owned_head_major_draft_spans` for every draft layer at
    once (stage3_draft_packed, `raiden.draft_packed`).

    Producer: a packed row per page of ``layers`` head-major draft pages,
    ``live_bytes_per_block`` bytes in all, piece ``head * split + k`` of
    layer ``l`` at piece slot ``(head * split + k) * layers + l``: the
    ``layers`` pieces of one (head, sub-block) are one range of ``layers *
    chunk`` bytes. Decode: a packed row of ``layers`` of the rank's draft
    pages (``dst_page = layers * chunk * split // head_ranks``), its piece
    ``j`` of layer ``l`` at piece slot ``j * layers + l``. Each (page, head,
    k) ships as one span to absolute head unit ``unit_base + head *
    head_ranks + k % head_ranks`` at offset ``b * dst_page + (k //
    head_ranks) * layers * chunk`` of the unit's request-global byte space
    (``dst_space_version=1``): ``layers`` times fewer spans, and destination
    pages, than one registration per layer."""
    if not tag:
        raise ValueError("pool tag must not be empty")
    if num_tokens <= 0 or page_tokens <= 0 or live_bytes_per_block <= 0:
        raise ValueError("num_tokens, page_tokens, live_bytes_per_block must be positive")
    if num_heads <= 0 or head_ranks <= 0 or layers <= 0:
        raise ValueError(
            f"num_heads={num_heads}, head_ranks={head_ranks} and layers={layers} "
            "must be positive"
        )
    if split <= 0 or split % head_ranks or page_tokens % split:
        raise ValueError(
            f"split={split} must be a multiple of head_ranks={head_ranks} "
            f"dividing page_tokens={page_tokens}"
        )
    if unit_base < 0:
        raise ValueError(f"unit_base must be >= 0, got {unit_base}")
    if live_bytes_per_block % (layers * num_heads * split):
        raise ValueError(
            f"a {live_bytes_per_block}-byte packed draft row is not {layers} "
            f"layers of {num_heads} heads of {split} chunks"
        )
    chunk = live_bytes_per_block // (layers * num_heads * split)
    piece = layers * chunk
    dst_page = piece * (split // head_ranks)
    pages = (num_tokens + page_tokens - 1) // page_tokens
    if len(block_ids) != pages:
        raise ValueError(
            "block_ids must cover the complete request page set: got "
            f"{len(block_ids)}, expected {pages}"
        )
    spans = [
        PoolByteSpan(
            src_block_ordinal=block,
            src_offset_bytes=(head * split + k) * piece,
            dst_block_index=0,
            dst_offset_bytes=block * dst_page + k // head_ranks * piece,
            size_bytes=piece,
            dst_unit_ordinal=unit_base + head * head_ranks + k % head_ranks,
        )
        for block in range(pages)
        for head in range(num_heads)
        for k in range(split)
    ]
    return PoolSpanRegistration(
        tag=tag,
        block_ids=tuple(int(b) for b in block_ids),
        spans=tuple(spans),
        declared_bytes=len(spans) * piece,
        dst_space_version=1,
    )


def request_owned_destination(
    block_ids: Sequence[int], pages_per_rank: int
) -> tuple[int, list[int]]:
    """Owner unit and owner-local page ids of a request-owned destination's
    blocks (`kv_rank_partitions`, core/partitioned_block_pool.py): engine
    block ``b`` lives on rank ``b // pages_per_rank`` at local page
    ``b % pages_per_rank``, and every block of a request is on one rank."""
    if pages_per_rank <= 0:
        raise ValueError(f"pages_per_rank must be positive, got {pages_per_rank}")
    if not block_ids:
        raise ValueError("a request-owned load needs at least one block")
    owner = int(block_ids[0]) // pages_per_rank
    base = owner * pages_per_rank
    local = [int(b) - base for b in block_ids]
    if any(not 0 <= page < pages_per_rank for page in local):
        raise ValueError(
            f"request blocks span several kv_rank_partitions (owner {owner}, "
            f"{pages_per_rank} pages per rank): {list(block_ids)}"
        )
    return owner, local


def tag_page_skip_bytes(
    *,
    tag_geometry: Mapping[str, tuple[int, int]],
    transfer_tags: Sequence[str],
    skip_tokens: int,
    page_tokens: int,
    dcp_size: int,
) -> list[int]:
    """Per-tag ``dst_skip_bytes`` for a decode-local whole-page prefix hit."""
    if skip_tokens <= 0:
        return [0] * len(transfer_tags)
    if page_tokens <= 0 or dcp_size <= 0:
        raise ValueError(
            f"page_tokens={page_tokens} and dcp_size={dcp_size} must be positive"
        )
    logical_block_tokens = page_tokens * dcp_size
    if skip_tokens % logical_block_tokens != 0:
        raise ValueError(
            "Prefix-aware whole-page load requires skip_tokens aligned to "
            f"page_tokens * dcp_size ({logical_block_tokens}): got {skip_tokens}"
        )
    prefix_pages = skip_tokens // logical_block_tokens
    return [prefix_pages * tag_geometry[tag][0] for tag in transfer_tags]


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
    if dcp_size <= 1 or not 0 <= dcp_rank < dcp_size:
        raise ValueError(
            "dcp_rank must be in [0, dcp_size) with dcp_size > 1, got "
            f"dcp_rank={dcp_rank}, dcp_size={dcp_size}"
        )
    return lower_symmetric_identity_spans(
        tag=tag,
        num_tokens=num_tokens,
        page_tokens=page_tokens,
        dcp_size=dcp_size,
        transfer_rank=dcp_rank,
        transfer_parallelism=dcp_size,
        live_bytes_per_block=live_bytes_per_block,
        block_ids=block_ids,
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


@dataclasses.dataclass(frozen=True)
class PackedRowSegment:
    """``size_bytes`` of a source packed row at ``src_offset_bytes`` landing
    at ``dst_offset_bytes`` of the destination packed row."""

    src_offset_bytes: int
    dst_offset_bytes: int
    size_bytes: int


def lower_packed_pipeline_spans(
    *,
    tag: str,
    num_tokens: int,
    page_tokens: int,
    block_ids: Sequence[int],
    dst_dcp_size: int,
    dst_row_bytes: int,
    segments: Sequence[PackedRowSegment],
    draft_pages: Sequence[PackedRowSegment] = (),
    draft_heads: int = 1,
    draft_head_ranks: int = 1,
) -> PoolSpanRegistration:
    """Lower a pipeline stage's packed rows (one per 128-token page, its own
    layers only) into a DCP destination's packed rows (every layer).

    Page ``b`` lands on destination rank ``b % dst_dcp`` in packed row
    ``b // dst_dcp`` (`lower_glm_dcp_row_spans` with whole-page interleave),
    each ``segments`` entry one span. A head-major draft page in
    ``draft_pages`` splits by head as in `lower_head_major_dcp_spans`: head
    ``h`` of block ``b`` goes to rank ``h * head_ranks + b % head_ranks`` at
    chunk ``(b % dcp) // head_ranks`` of that rank's draft page. Destination
    offsets are request-global (``dst_space_version=1``), so a destination
    prefix skip clips whole packed rows. As there, every rank receives whole
    logical blocks: past the last page the last page repeats.
    """
    if not tag:
        raise ValueError("pool tag must not be empty")
    if num_tokens <= 0 or page_tokens <= 0:
        raise ValueError("num_tokens and page_tokens must be positive")
    if dst_dcp_size <= 0 or dst_row_bytes <= 0:
        raise ValueError("dst_dcp_size and dst_row_bytes must be positive")
    if not segments and not draft_pages:
        raise ValueError("a packed pipeline stage needs at least one segment")
    for seg in segments:
        if (
            seg.size_bytes <= 0
            or seg.src_offset_bytes < 0
            or seg.dst_offset_bytes < 0
            or seg.dst_offset_bytes + seg.size_bytes > dst_row_bytes
        ):
            raise ValueError(f"segment {seg} outside a {dst_row_bytes}-byte row")
    if draft_pages:
        if draft_head_ranks <= 0 or dst_dcp_size % draft_head_ranks:
            raise ValueError(
                f"draft_head_ranks={draft_head_ranks} must divide "
                f"dst_dcp={dst_dcp_size}"
            )
        if dst_dcp_size // draft_head_ranks != draft_heads:
            raise ValueError(
                "a destination draft page must hold one block per source head: "
                f"dcp={dst_dcp_size} // head_ranks={draft_head_ranks} != "
                f"heads={draft_heads}"
            )
        for page in draft_pages:
            if page.size_bytes <= 0 or page.size_bytes % draft_heads:
                raise ValueError(f"{draft_heads} heads do not split draft page {page}")
            if page.dst_offset_bytes + page.size_bytes > dst_row_bytes:
                raise ValueError(
                    f"draft page {page} outside a {dst_row_bytes}-byte row"
                )
    num_pages = (num_tokens + page_tokens - 1) // page_tokens
    if len(block_ids) != num_pages:
        raise ValueError(
            "block_ids must cover the complete request page set: "
            f"got {len(block_ids)}, expected {num_pages} for "
            f"{num_tokens} tokens at {page_tokens} per page"
        )
    logical_blocks = (num_pages + dst_dcp_size - 1) // dst_dcp_size
    multi = dst_dcp_size > 1
    spans: list[PoolByteSpan] = []
    for block in range(logical_blocks * dst_dcp_size):
        src_page = min(block, num_pages - 1)
        row_base = block // dst_dcp_size * dst_row_bytes
        unit = block % dst_dcp_size
        for seg in segments:
            spans.append(
                PoolByteSpan(
                    src_block_ordinal=src_page,
                    src_offset_bytes=seg.src_offset_bytes,
                    dst_block_index=0,
                    dst_offset_bytes=row_base + seg.dst_offset_bytes,
                    size_bytes=seg.size_bytes,
                    dst_unit_ordinal=unit if multi else None,
                )
            )
        chunk_slot = block % dst_dcp_size // draft_head_ranks
        for page in draft_pages:
            chunk = page.size_bytes // draft_heads
            for head in range(draft_heads):
                head_unit = head * draft_head_ranks + block % draft_head_ranks
                spans.append(
                    PoolByteSpan(
                        src_block_ordinal=src_page,
                        src_offset_bytes=page.src_offset_bytes + head * chunk,
                        dst_block_index=0,
                        dst_offset_bytes=(
                            row_base + page.dst_offset_bytes + chunk_slot * chunk
                        ),
                        size_bytes=chunk,
                        dst_unit_ordinal=head_unit if multi else None,
                    )
                )
    return PoolSpanRegistration(
        tag=tag,
        block_ids=tuple(int(block_id) for block_id in block_ids),
        spans=tuple(spans),
        declared_bytes=sum(span.size_bytes for span in spans),
        dst_space_version=1,
    )
