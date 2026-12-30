# Copyright contributors to the vLLM project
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
"""GLM-5.2/5.4 dense indexer adapter built on DSV4.1 packed FP8 v2 + SparseCore top-k.

Reads GLM's existing SEQ_ALONG_LANE (SAL) FP8 index cache
(`uint8[num_pages, 33, 4, page_size]`, UE8M0 scale in field 32 byte 0) with zero
cache copy or relayout.

On the non-fused path (`use_fused=False`, `selector="auto"`), scores with
DSV4.1's `dense_logits_v2` (8-row unpacked MXU tiles for prefill, 6-row packed
multi-fragment scoring + optional fused block maxima + length-aware tail split
for decode), and selects top-k indices via `streaming_topk` (for pipelined
unsharded prefill) or `block_topk` (for decode and DCP), while keeping
`gvr_sparsecore_topk` explicitly selectable via `selector="gvr_sparsecore_topk"`.

When prefill fusion is enabled (`use_fused=True` or `selector="fused"`, enabled
by default via `TPU_GLM_DENSE_INDEXER_FUSED=1` in `VllmTPUSparseAttnIndexer`)
on TPU v7x for unsharded prefill shapes (`dcp_size == 1`, `return_scores=False`,
`tokens > FUSED_PREFILL_MIN_TOKENS`, `chunk_rows is None`), dispatches directly
to the persistent TC+SC `fused_score_and_block_topk` kernel with zero outer
`lax.cond` (per-row `row_lengths` bounding happens natively inside the TC and
SC kernels). Decode buckets (`tokens <= 128` or `dcp_size > 1`) never enter
fused prefill and default to `block_topk` (with opt-in `selector="fused"` or
`selector="gvr_sparsecore_topk"` for DCP decode).
"""

import functools
import inspect

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import xla_metadata
from jax.experimental.pallas import tpu as pltpu
from jax.sharding import PartitionSpec as P

from vllm_torchtpu import envs
from vllm_torchtpu.kernels.deepseek_v4.sparsecore_topk import (
    BITS_NEG_INF,
    sparsecore_topk,
    sparsecore_topk_dcp_merge,
)
from vllm_torchtpu.kernels.deepseek_v4.streamindex_topk import (
    KVLayout,
    dcp_sc_compact,
    streaming_topk,
)
from vllm_torchtpu.kernels.deepseek_v4.streamindex_topk import (
    config as streamidx_config,
)
from vllm_torchtpu.kernels.deepseek_v4.streamindex_topk import (
    metadata as streamidx_metadata,
)
from vllm_torchtpu.kernels.deepseek_v4.streamindex_topk.streamindex_topk import (
    DCP_AXIS_NAME,
    _effective_row_lengths,
)
from vllm_torchtpu.kernels.deepseek_v41.indexer import pipeline_score_topk
from vllm_torchtpu.logger import init_logger

from . import block_topk, fused_score_topk, gvr_sparsecore_topk
from .fp8.cache import PAGE_ROWS, PackedFP8Layout
from .fp8.dense_logits_v2 import fp8_paged_mqa_logits as dense_logits_v2
from .fp8.tuned import topk_reconstruction_threshold

logger = init_logger(__name__)

_VALID_SELECTORS = frozenset(
    {
        "auto",
        "block_topk",
        "streaming_topk",
        "gvr_sparsecore_topk",
        "fused",
        "sparsecore_topk",
    }
)

# Cap live FP32 score buffer per chunk to 1 GiB (256M f32 elements).
_MAX_SCORE_BUFFER_ELEMENTS = 1 << 28
_MAX_CHUNK_ROWS = 128
_DEFAULT_QUERY_SIZE = 6
# Prefill tiles score 8-row query blocks: 8 x 32 heads fill the 256 MXU rows with
# a K=128 contraction instead of the 6-row packed plan's zero-padded K=256.
_PREFILL_QUERY_SIZE = 8
_DEFAULT_BLOCK_SIZE = 8
# v7x dense_logits_v2 requires key_tile % (4 * mxu_column_size) == 0 -> 1024.
_MIN_PAGE_SIZE = 1024
# Default prefill fusion (`use_fused=True`, `selector="auto"`) applies only to
# DCP=1 prefill buckets strictly above this threshold; decode buckets (<= 128
# tokens, including MTP5 T<=64) stay on `block_topk` by default unless DCP
# decode explicitly requests `selector="fused"`.
FUSED_PREFILL_MIN_TOKENS = 128


def _resolve_chunk_rows(
    tokens: int,
    score_width: int,
    chunk_rows: int | None,
) -> int:
    """Choose a query chunk size dividing `tokens` that enables TC/SC overlap
    on prefill buckets while bounding live score HBM."""
    if chunk_rows is not None and 0 < chunk_rows <= tokens and tokens % chunk_rows == 0:
        return chunk_rows
    # Decode buckets (<= 128 rows, e.g. T=48) stay unchunked so cross-request
    # lookahead stays intact and all 32 SparseCore subcores stay fed.
    if tokens <= 128 and tokens * score_width <= _MAX_SCORE_BUFFER_ELEMENTS:
        return tokens
    # Prefill buckets (> 128 rows) always split into >= 2 tiles (up to 128 rows
    # per tile, capped to <= 1 GiB score buffer) so TensorCore scoring and
    # SparseCore top-k overlap across both narrow (64K) and wide (1M) branches.
    # 128-row tiles halve the exposed final-tile top-k at the cost of a small
    # per-tile scoring overhead.
    cap = max(
        1,
        min(
            _MAX_CHUNK_ROWS,
            tokens // 2,
            _MAX_SCORE_BUFFER_ELEMENTS // max(score_width, 1),
        ),
    )
    for cand in range(min(tokens, cap), 0, -1):
        if tokens % cand == 0:
            return cand
    return tokens


def _resolve_query_size(tokens: int, query_size: int | None) -> int:
    """Pick 8-row direct tiles for prefill (>128 tokens) and 6-row packed for decode."""
    if query_size is not None:
        return query_size
    return (
        _PREFILL_QUERY_SIZE
        if tokens > FUSED_PREFILL_MIN_TOKENS
        else _DEFAULT_QUERY_SIZE
    )


def _is_fused_prefill_eligible(
    tokens: int,
    *,
    return_scores: bool,
    chunk_rows: int | None,
) -> bool:
    """Return True when a call is an unchunked DCP1 prefill eligible for fusion."""
    return (
        not return_scores and tokens > FUSED_PREFILL_MIN_TOKENS and chunk_rows is None
    )


def _choose_selector(
    tile_rows: int,
    score_width: int,
    k: int,
    *,
    return_scores: bool,
    pipelined: bool = False,
    block_size: int = _DEFAULT_BLOCK_SIZE,
) -> str | None:
    """Pick the supported SparseCore selector for `(tile_rows, score_width, k)`.

    Under TC/SC pipelined prefill (`pipelined=True`, `return_scores=False`),
    prefer native 2D-f32 `streaming_topk` (falling back to `gvr_sparsecore_topk`
    and `block_topk`): it avoids `block_maxima` overhead on TensorCore while
    hiding all non-final SC tiles behind TC scoring with zero outer `lax.cond`.
    `gvr_sparsecore_topk` remains explicitly selectable via
    `selector="gvr_sparsecore_topk"`. For unchunked decode or DCP2
    (`return_scores=True`), prefer `block_topk`.
    """
    if (
        pipelined
        and not return_scores
        and streaming_topk.is_supported(
            score_width,
            k,
            reconstruct_threshold=topk_reconstruction_threshold(k),
        )
    ):
        return "streaming_topk"
    if (
        pipelined
        and not return_scores
        and gvr_sparsecore_topk.is_supported(
            score_width,
            k,
            return_values=False,
        )
    ):
        return "gvr_sparsecore_topk"
    if block_topk.is_supported(
        tile_rows,
        score_width,
        k,
        block_size,
        given_maxima=True,
        maxima_block=block_size,
        return_scores=return_scores,
    ):
        return "block_topk"
    if not return_scores and streaming_topk.is_supported(
        score_width,
        k,
        reconstruct_threshold=topk_reconstruction_threshold(k),
    ):
        return "streaming_topk"
    return None


def _supports_glm52_dense_indexer_shapes(
    q: jax.Array,
    cache_kv: jax.Array,
    page_indices: jax.Array,
    seq_lens: jax.Array,
    *,
    k: int,
    kv_layout: KVLayout | str,
    dcp_size: int = 1,
) -> tuple[bool, int]:
    """Backend-free shape/layout/dtype contract check. Returns `(ok, score_width)`."""
    if (
        q.ndim != 3
        or q.shape[0] < 1
        or q.shape[1:] != (32, 128)
        or q.dtype != jnp.float8_e4m3fn
    ):
        return False, 0
    if dcp_size > 1 and q.shape[0] % dcp_size != 0:
        return False, 0
    if KVLayout.parse(kv_layout) != KVLayout.SEQ_ALONG_LANE:
        return False, 0
    if (
        cache_kv.ndim != 4
        or cache_kv.dtype != jnp.uint8
        or cache_kv.shape[1] != PAGE_ROWS
        or cache_kv.shape[2] != 4
    ):
        return False, 0
    page_size = int(cache_kv.shape[-1])
    if page_size < _MIN_PAGE_SIZE or (page_size & (page_size - 1)) != 0:
        return False, 0
    if seq_lens.size < 1:
        return False, 0
    pages_per_seq, rem = divmod(int(page_indices.size), int(seq_lens.size))
    if rem != 0 or pages_per_seq < 1:
        return False, 0
    score_width = pages_per_seq * page_size
    if score_width <= k:
        return False, 0
    return True, score_width


def _validate_selector(selector: str) -> None:
    if selector not in _VALID_SELECTORS:
        raise ValueError(
            f"Unknown selector {selector!r}; expected one of "
            f"{sorted(_VALID_SELECTORS)}."
        )


def is_glm52_dense_indexer_target() -> bool:
    """Return True on TPU v7 targets with SparseCore."""
    if jax.default_backend() != "tpu":
        return False
    info = pltpu.get_tpu_info()
    return info.generation == 7 and info.sparse_core is not None


def _is_fused_supported(
    cache_kv: jax.Array,
    tokens: int,
    score_width: int,
    k: int,
    block_size: int,
    *,
    return_scores: bool,
) -> bool:
    num_pages, _, _, page_size = cache_kv.shape
    layout = PackedFP8Layout(int(num_pages), page_size=int(page_size))
    q_size = _resolve_query_size(tokens, None)
    return fused_score_topk.is_supported(
        tokens,
        score_width,
        k,
        block_size,
        0,
        q_size,
        layout,
        return_scores=return_scores,
    )


def supports_glm52_dense_indexer(
    q: jax.Array,
    cache_kv: jax.Array,
    page_indices: jax.Array,
    seq_lens: jax.Array,
    *,
    k: int,
    kv_layout: KVLayout | str,
    dcp_size: int = 1,
    chunk_rows: int | None = None,
    block_size: int = _DEFAULT_BLOCK_SIZE,
    use_fused: bool = False,
    selector: str = "auto",
) -> bool:
    """Return True when the TPU v7x SAL dense-v2 indexer path supports this shape.

    When ``use_fused=True``, checks strictly whether the prefill-only fused
    TC+SC kernel supports the shape (returns False on decode buckets, DCP > 1,
    or when ``chunk_rows`` is set). When ``selector`` is explicitly set,
    validates support for that selector on both DCP1 and DCP > 1 shapes (and
    raises ``ValueError`` on unknown selector names). When ``use_fused=False``
    and ``selector="auto"`` (default), checks the default ``dense_logits_v2`` +
    SparseCore selector path.
    """
    _validate_selector(selector)
    if not is_glm52_dense_indexer_target():
        return False
    ok, score_width = _supports_glm52_dense_indexer_shapes(
        q,
        cache_kv,
        page_indices,
        seq_lens,
        k=k,
        kv_layout=kv_layout,
        dcp_size=dcp_size,
    )
    if not ok:
        return False
    tokens = int(q.shape[0])
    return_scores = dcp_size > 1
    if selector == "fused":
        if chunk_rows is not None or (
            not return_scores and tokens <= FUSED_PREFILL_MIN_TOKENS
        ):
            return False
        return _is_fused_supported(
            cache_kv,
            tokens,
            score_width,
            k,
            block_size,
            return_scores=return_scores,
        )
    if selector == "gvr_sparsecore_topk":
        return gvr_sparsecore_topk.is_supported(
            score_width, k, return_values=return_scores
        )
    if selector == "streaming_topk":
        return not return_scores and streaming_topk.is_supported(
            score_width,
            k,
            reconstruct_threshold=topk_reconstruction_threshold(k),
        )
    if selector == "block_topk":
        tile_rows = _resolve_chunk_rows(tokens, score_width, chunk_rows)
        return block_topk.is_supported(
            tile_rows,
            score_width,
            k,
            block_size,
            given_maxima=True,
            maxima_block=block_size,
            return_scores=return_scores,
        )
    if selector == "sparsecore_topk":
        return True
    if use_fused:
        if not _is_fused_prefill_eligible(
            tokens, return_scores=return_scores, chunk_rows=chunk_rows
        ):
            return False
        return _is_fused_supported(
            cache_kv,
            tokens,
            score_width,
            k,
            block_size,
            return_scores=False,
        )
    tile_rows = _resolve_chunk_rows(tokens, score_width, chunk_rows)
    return (
        _choose_selector(
            tile_rows,
            score_width,
            k,
            return_scores=return_scores,
            pipelined=tile_rows < tokens,
            block_size=block_size,
        )
        is not None
    )


def _decode_row_lengths(
    seq_lens: jax.Array,
    cu_q_lens: jax.Array,
    distribution: jax.Array,
    num_tokens: int,
    num_positions: int,
    cp_rank: jax.Array | int,
    cp_size: int,
    interleave_size: int,
) -> jax.Array:
    """Compute visible lengths without per-token sequence gathers."""
    tokens = jnp.arange(num_tokens, dtype=jnp.int32)
    requests = seq_lens.shape[0]
    start = cu_q_lens[:requests, None]
    stop = cu_q_lens[1 : requests + 1, None]
    active = jnp.arange(requests)[:, None] < distribution[2]
    member = active & (tokens >= start) & (tokens < stop)
    # The unique owner contributes seq_len - (stop - token - 1).
    # Padding has no owner and contributes zero.
    lengths = seq_lens[:, None] - stop + tokens + 1
    visible = jnp.sum(jnp.where(member, lengths, 0), axis=0)
    local = streamidx_metadata.cp_local_length(
        visible, cp_rank, cp_size, interleave_size
    )
    return jnp.minimum(local, num_positions)


def _alloc_fused_group_ids(
    scheduling_group_slot: int | None, count: int
) -> tuple[int, ...]:
    """Allocate `count` deterministic scheduling-group IDs for fused branches."""
    base = (
        streamidx_config.slot_scheduling_group_ids(scheduling_group_slot, count)
        if scheduling_group_slot is not None
        else streamidx_config.reserve_scheduling_group_ids(count)
    )
    return tuple(base + i for i in range(count))


def glm52_dense_indexer_local(
    q: jax.Array,
    indexer_weights: jax.Array,
    cache_kv: jax.Array,
    seq_lens: jax.Array,
    local_page_table: jax.Array,
    cu_q_lens: jax.Array,
    distribution: jax.Array,
    *,
    k: int = 2048,
    cp_rank: jax.Array | int = 0,
    cp_size: int = 1,
    interleave_size: int = 1,
    query_size: int | None = None,
    chunk_rows: int | None = None,
    selector: str = "auto",
    block_size: int = _DEFAULT_BLOCK_SIZE,
    return_scores: bool = False,
    use_fused: bool = False,
    scheduling_group_slot: int | None = None,
) -> jax.Array | tuple[jax.Array, jax.Array]:
    """Rank-local dense scoring and top-k over GLM's SAL FP8 index cache."""
    _validate_selector(selector)
    tokens = q.shape[0]
    if q.shape[1:] != (32, 128):
        raise ValueError(f"GLM-5.2 dense indexer requires [T, 32, 128], got {q.shape}")
    if cache_kv.ndim != 4 or cache_kv.dtype != jnp.uint8:
        raise ValueError(
            f"Expected 4D SAL uint8 cache_kv, got {cache_kv.dtype}{cache_kv.shape}"
        )
    num_pages, _, _, page_size = cache_kv.shape
    score_width = local_page_table.shape[1] * page_size
    layout = PackedFP8Layout(num_pages, page_size=page_size)

    # Limit the membership reduction to one vector tile.
    if (
        return_scores
        and seq_lens.shape[0] <= pltpu.get_tpu_info().num_sublanes
        and tokens <= pltpu.get_tpu_info().num_lanes
    ):
        row_lengths = _decode_row_lengths(
            seq_lens,
            cu_q_lens,
            distribution,
            tokens,
            score_width,
            cp_rank,
            cp_size,
            interleave_size,
        )
    else:
        row_lengths = _effective_row_lengths(
            seq_lens=seq_lens,
            cu_q_lens=cu_q_lens,
            distribution=distribution,
            num_tokens=tokens,
            num_positions=score_width,
            compression_ratio=1,
            cp_rank=cp_rank,
            cp_size=cp_size,
            interleave_c=interleave_size,
        )
    active_tokens = cu_q_lens[distribution[2]].astype(jnp.int32)
    offsets = jnp.minimum(cu_q_lens.astype(jnp.int32), active_tokens)
    offsets = jnp.minimum(offsets, tokens)
    query_offsets = offsets.at[-1].set(tokens)

    weights_f32 = indexer_weights.astype(jnp.float32)
    issue_depth = envs.TPU_DEEPSEEK_V41_INDEXER_ISSUE_DEPTH

    # Opt-in persistent TC+SC fused score + block top-k.
    # Dispatched directly without any outer `lax.cond` (per-row `row_lengths`
    # bounding happens natively inside the TC scorer and SC consumer).
    # `use_fused=True` (with `selector="auto"`) stays prefill-only; explicit
    # `selector="fused"` also supports unchunked DCP decode (`return_scores=True`).
    fused_requested = selector == "fused" or (selector == "auto" and use_fused)
    resolved_q_size = _resolve_query_size(tokens, query_size)
    fused_eligible = (
        selector == "fused" and chunk_rows is None and return_scores
    ) or _is_fused_prefill_eligible(
        tokens, return_scores=return_scores, chunk_rows=chunk_rows
    )
    if (
        fused_requested
        and fused_eligible
        and fused_score_topk.is_supported(
            tokens,
            score_width,
            k,
            block_size,
            0,
            resolved_q_size,
            layout,
            return_scores=return_scores,
        )
    ):
        (gid,) = _alloc_fused_group_ids(scheduling_group_slot, 1)
        with jax.named_scope("glm52_dense_fused_score_topk"):
            return fused_score_topk.fused_score_and_block_topk(
                q,
                cache_kv,
                local_page_table,
                weights_f32,
                row_lengths,
                query_offsets,
                layout=layout,
                topk=k,
                width=score_width,
                query_size=resolved_q_size,
                maxima_block=block_size,
                publish=0,
                skip_short_rows=not return_scores,
                ue8m0_scale=True,
                return_scores=return_scores,
                issue_depth=issue_depth or None,
                scheduling_group_id=gid,
            )

    if selector == "fused":
        raise ValueError(
            "fused_score_and_block_topk is prefill-only (tokens > "
            f"{FUSED_PREFILL_MIN_TOKENS}, return_scores=False, chunk_rows=None) "
            "or unchunked DCP (return_scores=True, chunk_rows=None) "
            f"and unsupported for tokens={tokens}, score_width={score_width}, "
            f"k={k}, return_scores={return_scores}, chunk_rows={chunk_rows}"
        )

    # Default baseline path: untouched dense_logits_v2 + block_topk/streaming_topk.
    q_scale = jnp.ones_like(weights_f32)
    tile_rows = _resolve_chunk_rows(tokens, score_width, chunk_rows)
    num_tiles = tokens // tile_rows
    if query_size is None:
        query_size = _PREFILL_QUERY_SIZE if num_tiles > 1 else _DEFAULT_QUERY_SIZE

    if selector == "auto":
        resolved_selector = _choose_selector(
            tile_rows,
            score_width,
            k,
            return_scores=return_scores,
            pipelined=num_tiles > 1,
            block_size=block_size,
        )
        if resolved_selector is None:
            raise ValueError(
                f"No supported SparseCore selector for tile_rows={tile_rows}, "
                f"score_width={score_width}, k={k}, return_scores={return_scores}"
            )
    else:
        resolved_selector = selector

    use_block = resolved_selector == "block_topk"
    use_gvr = resolved_selector == "gvr_sparsecore_topk"
    use_stream = resolved_selector == "streaming_topk"
    maxima_block = block_size if use_block else 0
    raw_scorer = inspect.unwrap(dense_logits_v2)

    def score(start, group=None):
        kwargs = dict(
            query_start_loc=query_offsets,
            max_model_len=score_width,
            q_scale=q_scale,
            query_size=query_size,
            cache_layout=layout,
            query_start=start,
            query_count=tile_rows,
            reuse_keys=False,
            block_maxima=maxima_block,
            visible_only=True,
            ue8m0_scale=True,
            issue_depth=issue_depth,
            mxu_heads=num_tiles > 1,
        )
        with jax.named_scope("glm52_dense_score"):
            out = raw_scorer(
                q,
                cache_kv,
                weights_f32,
                row_lengths,
                local_page_table,
                **kwargs,
            )
        if group is not None:
            tag = functools.partial(
                xla_metadata.set_xla_metadata, _scheduling_group_id=group
            )
            out = jax.tree.map(tag, out)
        return out

    def select_tile(tile, scored, group=None):
        start = tile * tile_rows
        tile_lengths = (
            row_lengths
            if num_tiles == 1
            else jax.lax.dynamic_slice_in_dim(row_lengths, start, tile_rows)
        )
        with jax.named_scope("glm52_dense_topk"):
            if use_block:
                scores, maxima = scored
                return block_topk.block_topk(
                    scores,
                    tile_lengths,
                    k=k,
                    block_size=block_size,
                    maxima=maxima,
                    maxima_block=block_size,
                    return_scores=return_scores,
                    scheduling_group_id=group,
                )
            if use_gvr:
                if return_scores:
                    values, indices = gvr_sparsecore_topk.sparsecore_topk(
                        scored,
                        k=k,
                        valid_lengths=tile_lengths,
                        exclude_neg_inf=True,
                        return_values=True,
                        scheduling_group_id=group,
                    )
                    return indices, jax.lax.bitcast_convert_type(values, jnp.int32)
                return gvr_sparsecore_topk.sparsecore_topk(
                    scored,
                    k=k,
                    valid_lengths=tile_lengths,
                    exclude_neg_inf=True,
                    return_values=False,
                    scheduling_group_id=group,
                )
            if use_stream:
                if return_scores:
                    raise ValueError("streaming_topk does not support return_scores")
                return streaming_topk.streaming_topk(
                    scored,
                    valid_lengths=tile_lengths,
                    k=k,
                    exclude_neg_inf=True,
                    reconstruct_threshold=topk_reconstruction_threshold(k),
                    unordered=True,
                    scheduling_group_id=group,
                )
            scores_i32 = jax.lax.bitcast_convert_type(scored, jnp.int32)
            return sparsecore_topk(
                scores_i32,
                k,
                row_lengths=tile_lengths,
                write_empty_rows=True,
                scheduling_group_id=group,
                return_scores=return_scores,
            )

    if num_tiles == 1:
        return select_tile(jnp.int32(0), score(jnp.int32(0), None), None)

    out_ids = jnp.full((tokens, k), -1, jnp.int32)
    output = (
        (out_ids, jnp.full((tokens, k), BITS_NEG_INF, jnp.int32))
        if return_scores
        else out_ids
    )
    return pipeline_score_topk(
        num_tiles,
        tile_rows,
        score,
        select_tile,
        output,
        scheduling_group_slot=scheduling_group_slot,
    )


def glm52_dense_indexer(
    q: jax.Array,
    indexer_weights: jax.Array,
    cache_kv: jax.Array,
    seq_lens: jax.Array,
    page_indices: jax.Array,
    cu_q_lens: jax.Array,
    distribution: jax.Array,
    *,
    k: int = 2048,
    query_size: int | None = None,
    chunk_rows: int | None = None,
    selector: str = "auto",
    block_size: int = _DEFAULT_BLOCK_SIZE,
    use_fused: bool = False,
    scheduling_group_slot: int | None = None,
) -> jax.Array:
    """Unsharded (DCP1) GLM-5.2 dense indexer matching `streamindex_topk`'s contract."""
    page_table = page_indices.reshape(seq_lens.shape[0], -1)
    result = glm52_dense_indexer_local(
        q,
        indexer_weights,
        cache_kv,
        seq_lens,
        page_table,
        cu_q_lens,
        distribution,
        k=k,
        cp_rank=0,
        cp_size=1,
        interleave_size=1,
        query_size=query_size,
        chunk_rows=chunk_rows,
        selector=selector,
        block_size=block_size,
        return_scores=False,
        use_fused=use_fused,
        scheduling_group_slot=scheduling_group_slot,
    )
    assert isinstance(result, jax.Array)
    return result


def glm52_dense_indexer_dcp(
    q: jax.Array,
    indexer_weights: jax.Array,
    cache_kv: jax.Array,
    seq_lens: jax.Array,
    page_indices: jax.Array,
    cu_q_lens: jax.Array,
    distribution: jax.Array,
    *,
    mesh: jax.sharding.Mesh,
    k: int = 2048,
    dcp_size: int = 2,
    interleave_size: int = 4,
    query_size: int | None = None,
    chunk_rows: int | None = None,
    selector: str = "auto",
    block_size: int = _DEFAULT_BLOCK_SIZE,
    dcp_axis_name: str = DCP_AXIS_NAME,
    a2a_merge: bool = False,
    a2a_merge_gvr: bool = False,
    scheduling_group_slot: int | None = None,
) -> jax.Array:
    """DCP-sharded GLM-5.2 dense indexer matching `streamindex_topk_dcp`'s contract."""
    if dcp_size <= 1:
        raise ValueError(
            f"glm52_dense_indexer_dcp requires dcp_size > 1, got {dcp_size}"
        )
    if dcp_axis_name not in mesh.axis_names:
        raise ValueError(f"mesh {mesh.axis_names} has no {dcp_axis_name!r} axis")

    def _local(
        q, indexer_weights, cache_kv, seq_lens, page_indices, cu_q_lens, distribution
    ):
        dcp_rank = streamidx_metadata.cp_rank_as_data(dcp_axis_name, dcp_size)
        num_local_pages = jnp.int32(cache_kv.shape[0])
        local_pages = jnp.where(
            page_indices >= 0, jnp.mod(page_indices, num_local_pages), -1
        )
        local_page_table = local_pages.reshape(seq_lens.shape[0], -1)

        idxs, scores = glm52_dense_indexer_local(
            q,
            indexer_weights,
            cache_kv,
            seq_lens,
            local_page_table,
            cu_q_lens,
            distribution,
            k=k,
            cp_rank=dcp_rank,
            cp_size=dcp_size,
            interleave_size=interleave_size,
            query_size=query_size,
            chunk_rows=chunk_rows,
            selector=selector,
            block_size=block_size,
            return_scores=True,
            scheduling_group_slot=scheduling_group_slot,
        )

        with jax.named_scope("glm52_dcp_merge"):
            if a2a_merge:
                scores = lax.all_to_all(
                    scores, dcp_axis_name, split_axis=0, concat_axis=1, tiled=True
                )
                if a2a_merge_gvr and gvr_sparsecore_topk.is_supported(
                    scores.shape[1], k, return_values=False
                ):
                    scores_f32 = jax.lax.bitcast_convert_type(scores, jnp.float32)
                    slots = gvr_sparsecore_topk.sparsecore_topk(
                        scores_f32,
                        k=k,
                        exclude_neg_inf=True,
                        return_values=False,
                    )
                else:
                    if a2a_merge_gvr:
                        logger.warning_once(
                            "TPU_DCP_INDEXER_A2A_MERGE_GVR=1 unsupported for "
                            "merged width=%d, k=%d; falling back to "
                            "sparsecore_topk.",
                            scores.shape[1],
                            k,
                        )
                    slots = sparsecore_topk(
                        scores,
                        k,
                        row_lengths=jnp.full(
                            (scores.shape[0],), scores.shape[1], dtype=jnp.int32
                        ),
                        write_empty_rows=True,
                    )
                slots = lax.all_gather(slots, dcp_axis_name, axis=0, tiled=True)
                return dcp_sc_compact.pack_owned_winners(slots, idxs, dcp_rank)

            scores = lax.all_gather(scores, dcp_axis_name, axis=1, tiled=True)
            return sparsecore_topk_dcp_merge(
                scores,
                idxs,
                k,
                dcp_rank=dcp_rank,
                dcp_size=dcp_size,
            )

    replicated = P()
    return jax.shard_map(
        _local,
        mesh=mesh,
        in_specs=(
            replicated,
            replicated,
            P(dcp_axis_name),
            replicated,
            replicated,
            replicated,
            replicated,
        ),
        out_specs=P(dcp_axis_name),
        check_vma=False,
    )(
        q,
        indexer_weights,
        cache_kv,
        seq_lens,
        page_indices,
        cu_q_lens,
        distribution,
    )
