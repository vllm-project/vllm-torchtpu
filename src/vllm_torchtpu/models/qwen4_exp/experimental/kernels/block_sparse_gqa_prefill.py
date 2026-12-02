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

# Provenance: copied from src/vllm_torchtpu/kernels/qwen4_exp/block_sparse_gqa_prefill.py at
# 5e8bbc8ff07b16beb8b08920ebe5a5a29a294d65.
#   Owned by models/qwen4_exp from this copy on.
"""QSA block-sparse prefill with query-block reuse across paged KV tiles."""

import functools
import math

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.models.qwen4_exp.experimental import envs
from vllm_torchtpu.models.qwen4_exp.experimental.kernels import sorted_search
from vllm_torchtpu.models.qwen4_exp.experimental.kernels.batched_rpa import utils
from vllm_torchtpu.models.qwen4_exp.experimental.kernels.prefill_tiles import (
    PAIRED_PAGE_VMEM_MIB,
)
from vllm_torchtpu.models.qwen4_exp.experimental.kernels.rounding import bf16
from vllm_torchtpu.models.qwen4_exp.experimental.kernels.row_segments import (
    align_row_blocks,
    copy_row_segments,
)

# Served-setup options, set by the model plan through `configure` (defaults:
# the reference env defaults).
_OPTIONS = {
    "VLLM_TPU_QSA_PREFILL_BITSET_OWNED": envs.environment_variables[
        "VLLM_TPU_QSA_PREFILL_BITSET_OWNED"
    ](),
    "VLLM_TPU_QSA_PREFILL_LEAN": envs.environment_variables[
        "VLLM_TPU_QSA_PREFILL_LEAN"
    ](),
    "VLLM_TPU_QSA_PREFILL_LIVE_MASK_PADDED": envs.environment_variables[
        "VLLM_TPU_QSA_PREFILL_LIVE_MASK_PADDED"
    ](),
}


def configure(**options) -> None:
    """Set this module's per-setup options (keys of ``_OPTIONS``)."""
    unknown = set(options) - set(_OPTIONS)
    if unknown:
        raise ValueError(f"unknown options: {sorted(unknown)}")
    _OPTIONS.update(options)


logger = init_logger(__name__)

# Extra query blocks of the intermediate block-aligned prefill layout, for
# steps whose aligned requests overflow the token bucket by a few blocks
# (several prefill chunks). Larger overflows take the worst-case layout.
SPARE_QUERY_BLOCKS = 4


# A Q24 Q256 block keeps 256 x 24 query-head rows of state resident; fewer
# query heads per rank (tensor-parallel shards) afford proportionally longer
# query blocks for the same online-softmax state.
PAIRED_PAGE_MAX_QUERY_ROWS = 256 * 24
# KV tiles spanning several 128-token FP8 mask segments (selection words).
# 2048: main-KV DCP4 over TP8's 512-row pages (one table entry per KV tile).
PAIRED_KV_TILES = (256, 512, 1024, 2048)

# VLLM_TPU_QSA_PREFILL_VPU features (see envs.py) and the set "1" selects.
VPU_FEATURES = ("mask", "qk16", "pv16", "qkfirst")
VPU_DEFAULT = ("mask", "qk16", "pv16")
# Comma-free spellings (recipes pass server env as a comma-separated list).
VPU_PRESETS = {"1": VPU_DEFAULT, "2": VPU_DEFAULT + ("qkfirst",)}
# Query rows per group of the VPU path's unit row order (one BF16 sublane tile
# of queries; two FP32 score vregs per KV segment).
VPU_ROW_GROUP = 16


def vpu_features():
    """Features of the reduced-VPU inner loop requested by the environment."""
    raw = envs.VLLM_TPU_QSA_PREFILL_VPU
    if raw in ("", "0"):
        return ()
    if raw in VPU_PRESETS:
        names = VPU_PRESETS[raw]
    else:
        names = tuple(name.strip() for name in raw.split(",") if name.strip())
    unknown = sorted(set(names) - set(VPU_FEATURES))
    if unknown:
        raise ValueError(f"Unknown VLLM_TPU_QSA_PREFILL_VPU features: {unknown}")
    # The per-segment bits and diagonal-only guards are the path's base.
    names = set(names) | {"mask"}
    return tuple(name for name in VPU_FEATURES if name in names)


LAZY_SOFTMAX_TOKENS = ("nobranch", "noguard", "nostabmax")


def lazy_softmax_features():
    """VLLM_TPU_QSA_PREFILL_LAZY_SOFTMAX as a feature tuple; () when off."""
    raw = envs.VLLM_TPU_QSA_PREFILL_LAZY_SOFTMAX
    if raw in ("", "0"):
        return ()
    names = {name.strip() for name in raw.split(",") if name.strip()} - {"1"}
    unknown = sorted(names - set(LAZY_SOFTMAX_TOKENS))
    if unknown:
        raise ValueError(f"Unknown VLLM_TPU_QSA_PREFILL_LAZY_SOFTMAX tokens: {unknown}")
    return ("on",) + tuple(name for name in LAZY_SOFTMAX_TOKENS if name in names)


# additional-config qwen4_exp.qsa_prefill_bound_stab: the block-sparse
# prefill (LANE_SUM and VPU paths) uses a per-row stabilizer known before the KV walk
# instead of the online row max, so the loop has no row max, no rescale and no
# branch. The stabilizer is a rigorous upper bound of every score of the row,
#   sm * |q_row| * KEY_NORM_BOUND * MARGIN   (keys: GemmaRMSNorm, so
#   |k| <= sqrt(D) * max|1 + w_k|; RoPE is a rotation; MARGIN covers the BF16 /
#   E4M3 roundings), lowered by SHIFT: probabilities stay <= e^SHIFT (sums of
#   37888 owned keys x 448 stay far below FP32 max) and a row keeps full
#   precision while its true max is within 87 - 15 + SHIFT nats of the bound.
#   Rows outside that range are detected from lse and the call is re-run with
#   the online softmax (``block_sparse_gqa_attention``). On the VPU path a
#   block whose bounds are all small runs with a zero stabilizer instead
#   (BOUND_STAB_ZERO_LIMIT), so its rows round differently.
# The bound is set from the loaded weights (``note_key_norm_bound``); None = off.
_KEY_NORM_BOUND = None
BOUND_STAB_MARGIN = 1.1
BOUND_STAB_SHIFT = 60.0
BOUND_STAB_GUARD = -55.0  # rerun when lse - stabilizer < this (log mass)
BOUND_STAB_GUARD_HIGH = 65.0  # rerun when lse - stabilizer > this (bound violated)
# VPU path: a query block whose score bounds are all at most this walks with a
# zero stabilizer (no per-score subtraction): probabilities stay in
# [e^-64, e^64], normal in FP32 and BF16, and 2^20 keys x 448 x e^64 < e^85
# stays below FP32 max.
BOUND_STAB_ZERO_LIMIT = 64.0
# VPU path with the bound stabilizer, one KV head: a query block whose unit
# (tokens x query heads, by KV tile) holds at most this many scores runs as
# one unit per KV tile (TP8: 512 x 3 x 1024, 6 MiB of FP32 scores).
BOUND_UNIT_SCORES = 1536 * 1024


def bound_stab_enabled(env_value: str, config_value) -> bool:
    """VLLM_TPU_QSA_PREFILL_BOUND_STAB ("1" / "0") over the additional-config
    key qwen4_exp.qsa_prefill_bound_stab; neither set: off."""
    env_value = (env_value or "").strip()
    if env_value:
        if env_value not in ("0", "1"):
            raise ValueError(
                f"VLLM_TPU_QSA_PREFILL_BOUND_STAB must be 0 or 1, got {env_value!r}"
            )
        return env_value == "1"
    return bool(config_value)


def note_key_norm_bound(bound: float) -> None:
    """Raise the process-wide key norm bound to ``bound`` (max over layers)."""
    global _KEY_NORM_BOUND
    bound = float(bound)
    if not math.isfinite(bound) or bound <= 0:
        raise ValueError(f"bad QSA key norm bound {bound}")
    _KEY_NORM_BOUND = bound if _KEY_NORM_BOUND is None else max(_KEY_NORM_BOUND, bound)


def key_norm_bound():
    return _KEY_NORM_BOUND


# Per-layer bound: the QSA step (``qsa.produce_kv``) registers sqrt(D) *
# max|1 + w_k| of the layer it is tracing, a traced scalar of that same
# trace, and the prefill attention it then calls reads it. Layers whose keys
# are longer than the target layers' (the MTP draft) get their own bound
# instead of the high guard's online re-run.
_TRACE_BOUND = [None]


def trace_key_norm_bound(k_norm_weight, head_dim):
    """Register this trace's layer bound from its k_norm weight (no-op when off)."""
    if _KEY_NORM_BOUND is None:
        return
    weight = jnp.asarray(k_norm_weight).astype(jnp.float32)
    _TRACE_BOUND[0] = math.sqrt(head_dim) * jnp.max(jnp.abs(1 + weight))


def layer_key_norm_bound():
    """The registered layer bound when it belongs to the current trace, else
    the process-wide bound (a stale tracer from another trace is dropped)."""
    bound = _TRACE_BOUND[0]
    if bound is None:
        return _KEY_NORM_BOUND
    if _visible_in_current_trace(bound):
        return bound
    _TRACE_BOUND[0] = None
    return _KEY_NORM_BOUND


def _visible_in_current_trace(value) -> bool:
    """True when ``value`` is a concrete array, or a tracer of the current
    trace or of one it nests in (so a nested jit / shard_map may close over
    it). Unknown JAX internals count as not visible (the caller then uses the
    process-wide bound, which is always valid)."""
    if not isinstance(value, jax.core.Tracer):
        return True
    try:
        from jax._src import core as jax_core

        trace = jax_core.trace_ctx.trace
        for _ in range(64):
            if trace is None:
                return False
            if value._trace is trace:
                return True
            trace = getattr(trace, "parent_trace", None)
    except Exception:  # noqa: BLE001 - JAX internals moved: stay safe
        return False
    return False


def bound_stabilizer(query, *, k_scale, bound):
    """The rows' stabilizer as the kernel forms it, [T, heads] f32 (``query``
    as passed to the kernel; ``k_scale`` folds into both q and the bound)."""
    head_dim = query.shape[-1]
    q = query.astype(jnp.float32) * (head_dim**-0.5 * k_scale)
    norm = jnp.sqrt(jnp.sum(q * q, axis=-1))
    return norm * (bound * BOUND_STAB_MARGIN / k_scale) - BOUND_STAB_SHIFT


def lane_sum_features():
    """VLLM_TPU_QSA_PREFILL_LANE_SUM as a feature tuple; () when off."""
    raw = envs.VLLM_TPU_QSA_PREFILL_LANE_SUM
    if raw in ("", "0"):
        return ()
    names = {name.strip() for name in raw.split(",") if name.strip()} - {"1"}
    unknown = sorted(names - {"f32mass"})
    if unknown:
        raise ValueError(f"Unknown VLLM_TPU_QSA_PREFILL_LANE_SUM tokens: {unknown}")
    # Default: the mass sums the BF16-rounded probabilities the PV dot uses.
    return ("on",) + (() if "f32mass" in names else ("bf16mass",))


def default_query_tile(query_block):
    """Query subtile used when the tile table does not choose one."""
    return min(query_block, 256)


def bound_kernel_eligible(*, ratio, query_block, query_tile, kv_tile, dcp, cache_dtype):
    """Whether ``_block_sparse_gqa_prefill`` (BF16 io) runs a kernel that can
    use the bound stabilizer: the reduced-VPU path, or the LANE_SUM kernel.
    Mirrors their feature gates: 128-aligned KV tiles; for LANE_SUM, LANE_SUM
    requested, no BF16_MXU split and no lazy softmax."""
    if kv_tile % 128:
        return False
    if ratio * 32 == 128 and vpu_features():
        return True  # the VPU path (it takes no BF16_MXU or lazy softmax)
    if not lane_sum_features():
        return False
    query_tile = query_tile or default_query_tile(query_block)
    bf16_mxu = (
        envs.VLLM_TPU_QSA_PREFILL_BF16_MXU
        and query_tile % 16 == 0
        and cache_dtype in (jnp.float8_e4m3fn, jnp.bfloat16)
    )
    if bf16_mxu:
        return False
    return not (dcp and lazy_softmax_features())


def _compact_active(active):
    """Indices of true entries along the last axis, zero filled.

    Equivalent to ``jnp.nonzero(row, size=row.shape[-1], fill_value=0)[0]``
    per row. ``jnp.nonzero`` lowers to a scatter-add with heavily repeated
    indices (a bincount of the running count), which XLA:TPU expands into a
    TensorCore sort over every mask element. A prefix sum gives each true
    entry its output slot directly; false entries target distinct
    out-of-range slots, so the scatter has unique indices and needs no sort.
    """
    size = active.shape[-1]
    lanes = jnp.arange(size, dtype=jnp.int32)
    slots = jnp.cumsum(active, axis=-1, dtype=jnp.int32) - 1
    slots = jnp.where(active, slots, size + lanes)
    compact = jnp.zeros((*active.shape[:-1], size + size), jnp.int32)
    if active.ndim == 1:
        compact = compact.at[slots].set(lanes, unique_indices=True)
    else:
        rows = jnp.arange(active.shape[0], dtype=jnp.int32)[:, None]
        compact = compact.at[rows, slots].set(
            jnp.broadcast_to(lanes, active.shape), unique_indices=True
        )
    return compact[..., :size]


def _selection_words(blocks, lengths, *, ratio, groups):
    """Per-selection mask word index and bit; invalid entries get -1 and 0.

    The selected groups are the indexer's blocks plus the partial tail group
    of a query whose length is not a multiple of ``ratio``.
    """
    tail = lengths // ratio
    selected = jnp.concatenate((blocks, tail[:, None]), axis=1)
    sel_valid = (blocks >= 0) & (blocks < groups)
    if envs.VLLM_TPU_QSA_PREFILL_TAIL_ALIGN or envs.VLLM_TPU_QSA_PREFILL_ACTIVE_PREFIX:
        sel_valid = sel_valid & (lengths > 0)[:, None]
    valid = jnp.concatenate(
        (
            sel_valid,
            ((lengths > 0) & (lengths % ratio != 0) & (tail < groups))[:, None],
        ),
        axis=1,
    )
    word = jnp.where(valid, selected // 32, -1)
    bit = jnp.where(valid, jnp.int32(1) << (selected % 32), 0)
    return word, bit


def _scatter_bitset(blocks, lengths, *, ratio, groups, words):
    """int32[tokens, words] selection bitset by a per-row scatter-add.

    XLA:TPU sorts every (row, word) index of this scatter because the
    indices repeat; this is the reference for ``_selection_bitset``.
    """
    word, bit = _selection_words(blocks, lengths, ratio=ratio, groups=groups)
    invalid = words + jnp.arange(word.shape[1], dtype=jnp.int32)
    indices = jnp.where(word >= 0, word, invalid[None, :])
    return jax.vmap(
        lambda row, weight: (
            jnp.zeros((words,), jnp.int32).at[row].add(weight, mode="drop")
        )
    )(indices, bit)


def _bitset_kernel(first_ref, end_ref, word_ref, bit_ref, out_ref):
    """Fill one query block's ``[words, width]`` bitset, eight words a step.

    Each step compares every selection of the block against eight word
    indices. Selections sit on sublanes and queries on lanes, so the
    selection reduction is elementwise until one final sublane all-reduce.
    Adding the bits reproduces the scatter-add exactly, duplicates included.
    """
    block = pl.program_id(0)
    rows, width = word_ref.shape[1:]
    out_ref[...] = jnp.zeros(out_ref.shape, jnp.int32)
    sublane = lax.broadcasted_iota(jnp.int32, (8, width), 0)

    def group(index, _):
        base = index * 8

        def accumulate(chunk, accs):
            start = pl.multiple_of(chunk * 8, 8)
            word = word_ref[0, pl.ds(start, 8), :]
            bit = bit_ref[0, pl.ds(start, 8), :]
            return tuple(
                acc + jnp.where(word == base + k, bit, 0) for k, acc in enumerate(accs)
            )

        accs = lax.fori_loop(
            0,
            rows // 8,
            accumulate,
            tuple(jnp.zeros((8, width), jnp.int32) for _ in range(8)),
            unroll=5 if (rows // 8) % 5 == 0 else 1,
        )
        slab = jnp.zeros((8, width), jnp.int32)
        for k, acc in enumerate(accs):
            for shift in (4, 2, 1):
                acc = acc + pltpu.roll(acc, shift, 0)
            slab = jnp.where(sublane == k, acc, slab)
        out_ref[0, pl.ds(pl.multiple_of(base, 8), 8), :] = slab
        return None

    lax.fori_loop(first_ref[block], end_ref[block], group, None)


def _ranged_bitset_kernel(
    first_ref, end_ref, lo_ref, hi_ref, word_ref, bit_ref, out_ref, *, groups
):
    """``_bitset_kernel`` visiting, per eight-word group, only the selection
    chunks ``[lo, hi)`` that can hold one of its words (``_chunk_ranges``).

    A chunk is eight selection rows of the block. Every chunk outside the
    range holds no word of the group, so it would only add zeros: the sums
    are the same integers, added in the same per-chunk order.
    """
    block = pl.program_id(0)
    width = word_ref.shape[2]
    out_ref[...] = jnp.zeros(out_ref.shape, jnp.int32)
    sublane = lax.broadcasted_iota(jnp.int32, (8, width), 0)

    def group(index, _):
        base = index * 8
        entry = block * groups + index

        def accumulate(chunk, accs):
            start = pl.multiple_of(chunk * 8, 8)
            word = word_ref[0, pl.ds(start, 8), :]
            bit = bit_ref[0, pl.ds(start, 8), :]
            return tuple(
                acc + jnp.where(word == base + k, bit, 0) for k, acc in enumerate(accs)
            )

        accs = lax.fori_loop(
            lo_ref[entry],
            hi_ref[entry],
            accumulate,
            tuple(jnp.zeros((8, width), jnp.int32) for _ in range(8)),
        )
        slab = jnp.zeros((8, width), jnp.int32)
        for k, acc in enumerate(accs):
            for shift in (4, 2, 1):
                acc = acc + pltpu.roll(acc, shift, 0)
            slab = jnp.where(sublane == k, acc, slab)
        out_ref[0, pl.ds(pl.multiple_of(base, 8), 8), :] = slab
        return None

    lax.fori_loop(first_ref[block], end_ref[block], group, None)


def _chunk_ranges(word, groups):
    """Per query block and eight-word group, the selection chunks to visit.

    ``word``: int32[blocks, rows, width] laid out for the bitset kernel (-1
    invalid), ``rows`` a multiple of 8. Chunk ``c`` is rows ``[8c, 8c + 8)``.
    Returns flat int32 ``(lo, hi)`` of ``[blocks * groups]``: group ``g``
    needs chunks ``[lo, hi)`` only.

    With ``M`` the running max of each chunk's largest valid word and ``m``
    the running min (from the end) of each chunk's smallest, both are
    nondecreasing, and a chunk holding a word of group ``g`` (``8g <= w <
    8g + 8``) has ``M[c] >= 8g`` and ``m[c] <= 8g + 7``: ``lo`` counts the
    chunks with ``M < 8g``, ``hi`` those with ``m <= 8g + 7``. This holds in
    any selection order; rows sorted by group id (the SparseCore top-k emits
    ascending ids) make the ranges tight.
    """
    nblocks, rows, width = word.shape
    chunks = word.reshape(nblocks, rows // 8, 8 * width)
    largest = jnp.max(chunks, axis=2)
    smallest = jnp.min(jnp.where(chunks >= 0, chunks, jnp.iinfo(jnp.int32).max), axis=2)
    running_max = lax.cummax(largest, axis=1)
    running_min = lax.cummin(smallest, axis=1, reverse=True)
    starts = (jnp.arange(groups, dtype=jnp.int32) * 8)[None, :, None]
    lo = jnp.sum(running_max[:, None, :] < starts, axis=2, dtype=jnp.int32)
    hi = jnp.sum(running_min[:, None, :] <= starts + 7, axis=2, dtype=jnp.int32)
    return lo.reshape(-1), jnp.maximum(hi, lo).reshape(-1)


def _power_of_two(value):
    return value > 0 and value & (value - 1) == 0


# Scalar-prefetched (lo, hi) chunk-range tables of the ranged bitset kernel;
# larger steps keep the full compare loop.
RANGED_BITSET_SMEM_BYTES = 256 * 1024


def _selection_bitset(
    blocks,
    lengths,
    *,
    ratio,
    groups,
    words,
    query_block,
    width,
    interpret=False,
    owned=None,
    ranged=None,
    shift_owned=False,
):
    """int32[blocks, words, width] selection bitset without a scatter.

    ``ranged`` (default VLLM_TPU_QSA_PREFILL_BITSET_RANGED): each eight-word
    group compares only the selection chunks that can hold its words
    (``_chunk_ranges``), O(selections) per block on sorted rows instead of
    O(words x selections). Bit-identical.

    ``owned=(rank, dcp_world, words_per_tile, live_words)``: keep only this
    DCP rank's words, numbered locally (``own_words`` of the global bitset).
    ``shift_owned``: number them with shifts and masks when ``words_per_tile``
    and ``dcp_world`` are powers of two (the same integers for valid words).

    Equals ``_scatter_bitset`` reshaped to query blocks, transposed to
    word-major rows and zero padded to ``width`` query lanes. Each block only
    visits the eight-word groups between its smallest and largest selected
    word, so the cost follows the context length instead of a global sort
    over every selection.
    """
    tokens = blocks.shape[0]
    nblocks = tokens // query_block
    word, bit = _selection_words(blocks, lengths, ratio=ratio, groups=groups)
    if owned is not None:
        rank, world, per_tile, live_words = owned
        if shift_owned and _power_of_two(per_tile) and _power_of_two(world):
            # Valid words are >= 0, where // and % by powers of two are shifts
            # and masks; invalid words (-1) are dropped by ``word >= 0``.
            tile_bits = per_tile.bit_length() - 1
            pair_bits = (per_tile * world).bit_length() - 1
            local = ((word >> pair_bits) << tile_bits) | (word & (per_tile - 1))
            owner = (word >> tile_bits) & (world - 1)
        else:
            local = (word // (per_tile * world)) * per_tile + word % per_tile
            owner = (word // per_tile) % world
        keep = (word >= 0) & (owner == rank) & (local < live_words)
        word = jnp.where(keep, local, -1)
        bit = jnp.where(keep, bit, 0)
    rows = (word.shape[1] + 7) // 8 * 8

    def layout(array, fill):
        array = array.reshape(nblocks, query_block, -1).transpose(0, 2, 1)
        return jnp.pad(
            array,
            ((0, 0), (0, rows - array.shape[1]), (0, width - query_block)),
            constant_values=fill,
        )

    per_block = word.reshape(nblocks, -1)
    lowest = jnp.min(jnp.where(per_block >= 0, per_block, words), axis=1)
    highest = jnp.max(per_block, axis=1)
    first = lowest // 8
    end = jnp.where(highest >= 0, highest // 8 + 1, 0)
    if ranged is None:
        ranged = envs.VLLM_TPU_QSA_PREFILL_BITSET_RANGED
    groups_per_block = words // 8
    if (
        ranged
        and words % 8 == 0
        and (2 * nblocks * groups_per_block * 4 <= RANGED_BITSET_SMEM_BYTES)
    ):
        logger.info_once(
            "QSA prefill selection bitset: ranged kernel on "
            "(VLLM_TPU_QSA_PREFILL_BITSET_RANGED, %d words, %d selection rows)",
            words,
            rows,
        )
        word_layout, bit_layout = layout(word, -1), layout(bit, 0)
        lo, hi = _chunk_ranges(word_layout, groups_per_block)
        return pl.pallas_call(
            functools.partial(_ranged_bitset_kernel, groups=groups_per_block),
            grid_spec=pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=4,
                grid=(nblocks,),
                in_specs=[
                    pl.BlockSpec((1, rows, width), lambda b, *_: (b, 0, 0)),
                    pl.BlockSpec((1, rows, width), lambda b, *_: (b, 0, 0)),
                ],
                out_specs=pl.BlockSpec((1, words, width), lambda b, *_: (b, 0, 0)),
            ),
            compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel",)),
            out_shape=jax.ShapeDtypeStruct((nblocks, words, width), jnp.int32),
            interpret=interpret,
            name="qsa_prefill_selection_bitset_ranged",
        )(first, end, lo, hi, word_layout, bit_layout)
    return pl.pallas_call(
        _bitset_kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=2,
            grid=(nblocks,),
            in_specs=[
                pl.BlockSpec((1, rows, width), lambda b, *_: (b, 0, 0)),
                pl.BlockSpec((1, rows, width), lambda b, *_: (b, 0, 0)),
            ],
            out_specs=pl.BlockSpec((1, words, width), lambda b, *_: (b, 0, 0)),
        ),
        compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel",)),
        out_shape=jax.ShapeDtypeStruct((nblocks, words, width), jnp.int32),
        interpret=interpret,
        name="qsa_prefill_selection_bitset",
    )(first, end, layout(word, -1), layout(bit, 0))


def _kernel(
    table_ref,
    active_tiles_ref,
    active_counts_ref,
    *refs,
    ratio: int,
    kv_tile: int,
    physical_page_size: int,
    pages_per_query: int,
    num_kv_tiles: int,
    head_dim: int,
    sm_scale: float,
    packing: int,
    kv_heads: int,
    q_heads_per_kv: int,
    query_block: int,
    k_scale: float,
    v_scale: float,
    kv_head_offset: int = 0,
    bf16_mxu: bool = False,
    query_tile: int = 256,
    lean: bool = False,
    return_lse: bool = False,
    dcp_world: int = 1,
    vpu: tuple = (),
    page_copies: bool = False,
    lazy: tuple = (),
    lane_sum: tuple = (),
    bound_stab: bool = False,
    carry: bool = False,
    grouped: bool = False,
):
    # DCP: a fourth scalar operand holds this rank; its KV tiles are its owned
    # page-sized blocks only (local tile t is global block t * dcp_world + rank).
    rank_ref = refs[0] if dcp_world > 1 else None
    refs = refs[1:] if dcp_world > 1 else refs
    # VPU path: the next scalar operand holds each block's shortest live
    # length; KV tiles ending at or before it need no causal/written guard.
    min_length_ref = refs[0] if vpu else None
    refs = refs[1:] if vpu else refs
    # Bound stabilizer: the next scalar operand is this layer's key norm
    # bound (FP32 bits in an int32 slot).
    bound_ref = refs[0] if bound_stab else None
    refs = refs[1:] if bound_stab else refs
    query_ref, bitset_ref, lengths_ref, cache_ref, output_ref = refs[:5]
    refs = refs[5:]
    lse_ref = refs[0] if return_lse else None
    refs = refs[1 if return_lse else 0 :]
    kv0_ref, kv1_ref, sem0_ref, sem1_ref, max_ref, mass_ref, accumulator_ref = refs[:7]
    # VLLM_TPU_QSA_PREFILL_LAZY_SOFTMAX: one stabilizer per (query subtile,
    # KV head), lane-replicated; lane-partial masses; per-query "has a
    # visible key" bits for the underflow guard.
    stab_ref, partial_ref, has_key_ref = refs[7:10] if lazy else (None,) * 3
    # VLLM_TPU_QSA_PREFILL_LANE_SUM: per-row masses kept as 128-lane partial
    # sums (rows, 128), reduced across lanes once per query block.
    lane_ref = refs[7] if lane_sum else None
    # carry (VPU path with qkfirst, several units per tile): the last unit of
    # each KV tile (its scores, the selection bits of its query rows and the
    # tile's values), carried into the next tile's body; one slot per tile
    # parity (see compute_tile_vpu).
    carry_score_ref, carry_bits_ref, carry_value_ref = (
        refs[7:10] if carry else (None,) * 3
    )
    bf16_mass = "bf16mass" in lane_sum
    if bound_stab:
        assert (lane_sum or vpu) and not lazy and not bf16_mxu
    block = pl.program_id(0)
    # The model produces BF16 queries.  A BF16 call boundary can avoid a large
    # FP32 input window while preserving the existing FP32 QK accumulation.
    q = (
        query_ref[...]
        .astype(jnp.float32)
        .reshape(query_block, kv_heads, q_heads_per_kv, head_dim)
        .transpose(1, 2, 0, 3)
    )
    # BF16 queries and BF16/FP8 KV values are exact in BF16, so one BF16 MXU
    # pass with FP32 accumulation forms the same QK products as an FP32 dot,
    # which Mosaic runs as a multi-pass FP32 matmul.
    q16 = q.astype(jnp.bfloat16) if bf16_mxu else None
    # The FP32 path folds the softmax and key scales into the queries once per
    # block instead of scaling every score of every visited KV tile.
    score_scale = sm_scale * k_scale
    # VPU path, qk16: BF16 queries are exact in BF16; a power-of-two score
    # scale keeps them exact after folding, otherwise the scores are scaled.
    scale_folded = math.frexp(score_scale)[0] == 0.5
    q16_vpu = (
        (
            query_ref[...]
            .astype(jnp.float32)
            .reshape(query_block, kv_heads, q_heads_per_kv, head_dim)
            .transpose(1, 2, 0, 3)
            * (score_scale if scale_folded else 1.0)
        ).astype(jnp.bfloat16)
        if "qk16" in vpu
        else None
    )
    if not bf16_mxu:
        q = q * score_scale
    positions = lengths_ref[:, 0] - 1
    row = jnp.arange(kv_tile, dtype=jnp.int32)
    count = active_counts_ref[block]

    def active_tile(slot):
        slot = jnp.minimum(slot, num_kv_tiles - 1)
        return active_tiles_ref[block * num_kv_tiles + slot]

    def copy_tiles(tile, kv_ref, sem_ref):
        copies = []
        # One mask word covers ratio * 32 tokens. Split there because a
        # shared pool page may contain an odd number of these segments.
        copy_rows = min(kv_tile, physical_page_size, ratio * 32)
        if page_copies:
            # VLLM_TPU_QSA_PREFILL_PAGE_COPIES: tiles and pages nest, so one
            # copy per page-sized run moves the same rows in fewer DMAs.
            copy_rows = min(kv_tile, physical_page_size)
        for offset in range(0, kv_tile, copy_rows):
            # Local rows: under DCP the tiles walk this rank's own pages.
            logical = tile * kv_tile + offset
            page = logical // physical_page_size
            in_page = logical % physical_page_size
            # An odd final logical page has no second half. Its selection
            # word is zero; repeat a valid DMA address without exposing it.
            address = block * pages_per_query + jnp.minimum(page, pages_per_query - 1)
            physical = table_ref[address]
            destination = (
                kv_ref if copy_rows == kv_tile else kv_ref.at[pl.ds(offset, copy_rows)]
            )
            copies.append(
                pltpu.make_async_copy(
                    cache_ref.at[
                        pl.ds(physical * physical_page_size + in_page, copy_rows)
                    ],
                    destination,
                    sem_ref,
                )
            )
        return copies

    def start_tile(tile, kv_ref, sem_ref):
        for copy in copy_tiles(tile, kv_ref, sem_ref):
            copy.start()

    def wait_tile(tile, kv_ref, sem_ref):
        for copy in copy_tiles(tile, kv_ref, sem_ref):
            copy.wait()

    def split_kv(kv_ref):
        cache_words = kv_ref.bitcast(jnp.uint32).reshape(-1, head_dim)
        pairs = []
        head_axes = kv_ref.shape[1]
        for head_axis in range(head_axes):
            words = utils.strided_load(
                cache_words,
                head_axis,
                kv_tile * head_axes,
                head_axes,
            )
            pairs.extend(
                utils.convert_to_target_bitwidth(
                    words,
                    target_bitwidth=32 // packing,
                    kv_dtype=kv_ref.dtype,
                )
            )
        return pairs

    # Larger query blocks reuse one resident KV tile across query subtiles.
    num_query_tiles = query_block // query_tile
    # grouped (VPU path): a unit's rows are ordered (token group, query head,
    # token) instead of (query head, token), so the selection mask of a group's
    # tokens is one set of vregs that every query head of the group reuses. A
    # row's arithmetic does not depend on its position: bit-identical. The lse
    # leaves in unit-row order; the wrapper puts it back in (token, head) order.
    row_group = VPU_ROW_GROUP if grouped else query_tile
    groups_per_tile = query_tile // row_group

    def to_unit_rows(x):
        """[q_heads_per_kv, query_tile, ...] -> [unit rows, ...]."""
        rest = x.shape[2:]
        x = x.reshape(q_heads_per_kv, groups_per_tile, row_group, *rest)
        return jnp.swapaxes(x, 0, 1).reshape(q_heads_per_kv * query_tile, *rest)

    def from_unit_rows(x):
        """[unit rows, ...] -> [query_tile, q_heads_per_kv, ...]."""
        rest = x.shape[1:]
        x = x.reshape(groups_per_tile, q_heads_per_kv, row_group, *rest)
        return jnp.swapaxes(x, 1, 2).reshape(query_tile, q_heads_per_kv, *rest)

    def init_state():
        # Preserve -inf initialization and all-masked-row guards exactly.
        max_ref[...] = jnp.full(max_ref.shape, -jnp.inf, jnp.float32)
        mass_ref[...] = jnp.zeros(mass_ref.shape, jnp.float32)
        accumulator_ref[...] = jnp.zeros(accumulator_ref.shape, jnp.float32)

    if lane_sum:
        lane_ref[...] = jnp.zeros(lane_ref.shape, jnp.float32)
    if carry:
        # The first tile's carried unit sees no key (all-zero bits) and finite
        # values: its softmax step leaves the state bit-identical.
        carry_bits_ref[1] = jnp.zeros(carry_bits_ref.shape[1:], jnp.int32)
        carry_value_ref[1] = jnp.zeros(carry_value_ref.shape[1:], carry_value_ref.dtype)
    if lazy:
        stab_ref[...] = jnp.full(stab_ref.shape, -jnp.inf, jnp.float32)
        partial_ref[...] = jnp.zeros(partial_ref.shape, jnp.float32)
        has_key_ref[...] = jnp.zeros(has_key_ref.shape, jnp.int32)
        accumulator_ref[...] = jnp.zeros(accumulator_ref.shape, jnp.float32)
    else:
        init_state()
    if bound_stab:
        # q already carries sm * k_scale; cached keys are k / k_scale.
        bound = lax.bitcast_convert_type(bound_ref[0], jnp.float32)
        scale, shift = bound * (BOUND_STAB_MARGIN / k_scale), BOUND_STAB_SHIFT
        shifted = jnp.int32(0)
        for query_tile_index in range(num_query_tiles):
            start = query_tile_index * query_tile
            for head in range(kv_heads):
                rows_q = q[head, :, start : start + query_tile]
                rows_q = (
                    to_unit_rows(rows_q)
                    if grouped
                    else rows_q.reshape(query_tile * q_heads_per_kv, head_dim)
                )
                score_bound = jnp.sqrt(jnp.sum(rows_q * rows_q, axis=1)) * scale
                max_ref[query_tile_index, head, :] = score_bound - shift
                if vpu:
                    shifted = jnp.maximum(
                        shifted,
                        jnp.max(
                            (score_bound > BOUND_STAB_ZERO_LIMIT).astype(jnp.int32)
                        ),
                    )
        if vpu:
            # See BOUND_STAB_ZERO_LIMIT; the interior KV tiles then skip the
            # per-score subtraction (``unshifted``).
            @pl.when(shifted == 0)
            def zero_stabilizer():
                max_ref[...] = jnp.zeros(max_ref.shape, jnp.float32)

    def lazy_update(query_tile_index, head, score, value, tile_visible):
        """Online softmax step with a block-scalar stabilizer.

        ``stab`` only grows, by whole-tile maxima, and only when a tile
        exceeds it by more than LAZY_SOFTMAX_SLACK, so probabilities stay
        below e^slack and the accumulator is rescaled rarely. Masses are
        kept as 128-lane partial sums and reduced once in the epilogue.
        """
        del tile_visible
        # Whole-tile max without per-row lane reductions: fold rows (across
        # vregs) and 128-lane segments elementwise down to one vreg first.
        rows = score.shape[0]
        folded = jnp.max(score.reshape(rows // 8, 8, kv_tile), axis=0)
        lanes = folded[:, :128]
        for offset in range(128, kv_tile, 128):
            lanes = jnp.maximum(lanes, folded[:, offset : offset + 128])
        tile_max = jnp.max(lanes, axis=(0, 1), keepdims=True)
        if "nostabmax" in lazy:  # test-only: price the tile max (wrong output)
            tile_max = jnp.full((1, 1), -jnp.inf, jnp.float32)
        old = stab_ref[query_tile_index, head][:, :1]
        grow = tile_max > old + LAZY_SOFTMAX_SLACK
        if "nobranch" in lazy:
            new = jnp.where(grow, tile_max, old)
            alpha = jnp.where(grow, jnp.exp(old - tile_max), 1.0)
            accumulator_ref[query_tile_index, head] = (
                accumulator_ref[query_tile_index, head] * alpha
            )
            partial_ref[query_tile_index, head] = (
                partial_ref[query_tile_index, head] * alpha
            )
            stab_ref[query_tile_index, head] = jnp.broadcast_to(new, (1, 128))
        else:

            @pl.when(jnp.max(grow.astype(jnp.int32)) > 0)
            def rescale():
                # exp(-inf) = 0 clears nothing but zeros on the first raise.
                alpha = jnp.exp(old - tile_max)
                accumulator_ref[query_tile_index, head] = (
                    accumulator_ref[query_tile_index, head] * alpha
                )
                partial_ref[query_tile_index, head] = (
                    partial_ref[query_tile_index, head] * alpha
                )
                stab_ref[query_tile_index, head] = jnp.broadcast_to(tile_max, (1, 128))

            new = stab_ref[query_tile_index, head][:, :1]
        finite = jnp.where(jnp.isneginf(new), 0.0, new)
        prob = jnp.exp(score - finite)
        weighted = lax.dot(
            prob,
            value,
            dimension_numbers=(([1], [0]), ([], [])),
            preferred_element_type=jnp.float32,
        )
        accumulator_ref[query_tile_index, head] = (
            accumulator_ref[query_tile_index, head] + weighted
        )
        lane_sum = prob[:, :128]
        for offset in range(128, kv_tile, 128):
            lane_sum = lane_sum + prob[:, offset : offset + 128]
        partial_ref[query_tile_index, head] = (
            partial_ref[query_tile_index, head] + lane_sum
        )

    def compute_tile(tile, kv_ref, lazy_pass=False):
        logical = tile * kv_tile
        if dcp_world > 1:
            # Global token position of this owned block (masks, causality).
            logical = (tile * dcp_world + rank_ref[0]) * kv_tile
        # Dynamic scalar indexing must address a native 128-wide row.  Keep
        # query bits on that row and slice the statically known live prefix.
        # Query blocks longer than 256 rows store one bitset per 256 rows.
        parts = bitset_ref.shape[0]
        live = query_block // parts
        pieces = []
        for part in range(parts):
            tile_words = kv_tile // (ratio * 32)
            if tile_words > 1:
                # Select integer words before extracting bits. A select between
                # two bool matrices forces an unsupported Mosaic i1->i8 layout.
                word = bitset_ref[part, tile_words * tile, :live][:, None]
                for index in range(1, tile_words):
                    word = jnp.where(
                        row[None, :] < index * ratio * 32,
                        word,
                        bitset_ref[part, tile_words * tile + index, :live][:, None],
                    )
                pieces.append(((word >> ((row // ratio) % 32)[None, :]) & 1) != 0)
            else:
                word = bitset_ref[part, tile, :live]
                group_in_tile = row // ratio
                pieces.append(((word[:, None] >> group_in_tile[None, :]) & 1) != 0)
        visible = pieces[0] if parts == 1 else jnp.concatenate(pieces, axis=0)
        visible &= logical + row[None, :] <= positions[:, None]
        if lazy_pass and "noguard" not in lazy:
            seen = visible[:, :128]
            for offset in range(128, kv_tile, 128):
                seen = seen | visible[:, offset : offset + 128]
            has_key_ref[...] = has_key_ref[...] | seen.astype(jnp.int32)
        written = logical + lax.broadcasted_iota(
            jnp.int32, (kv_tile, head_dim), 0
        ) < jnp.max(lengths_ref[:, 0])
        # Decode each KV head once per tile; every query subtile reuses it.
        key_values = []
        for key, value in split_kv(kv_ref)[kv_head_offset : kv_head_offset + kv_heads]:
            if kv_ref.dtype == jnp.float8_e4m3fn:
                key = key.astype(jnp.float32)
                value = value.astype(jnp.float32)
                # A key only reaches visible (written, finite) scores through
                # the mask select below, so lean skips its guard. Values keep
                # theirs: a masked probability is 0, and 0 x NaN is NaN.
                if not lean:
                    key = jnp.where(jnp.isfinite(key) & written, key, 0)
                value = jnp.where(jnp.isfinite(value) & written, value, 0)
            else:
                key = jnp.where(written, key, 0)
                value = jnp.where(written, value, 0)
            if bf16_mxu:
                key = key.astype(jnp.bfloat16)
                value = value.astype(jnp.bfloat16)
            elif bf16_mass:
                value = value.astype(jnp.bfloat16)  # FP8 values: exact
            key_values.append((key, value))
        for query_tile_index in range(num_query_tiles):
            start = query_tile_index * query_tile
            tile_visible = visible[start : start + query_tile]
            for head, (key, value) in enumerate(key_values):
                if not lazy_pass:
                    m = max_ref[query_tile_index, head, :]
                    if not lane_sum:
                        mass = mass_ref[query_tile_index, head, :]
                    acc = accumulator_ref[query_tile_index, head, :, :]
                rows = query_tile * q_heads_per_kv
                if bf16_mxu:
                    assert q16 is not None
                    query = q16[head, :, start : start + query_tile].reshape(
                        rows, head_dim
                    )
                else:
                    query = q[head, :, start : start + query_tile].reshape(
                        rows, head_dim
                    )
                score = lax.dot(
                    query,
                    key,
                    dimension_numbers=(([1], [1]), ([], [])),
                    preferred_element_type=jnp.float32,
                )
                row_visible = jnp.broadcast_to(
                    tile_visible[None, :, :],
                    (q_heads_per_kv, query_tile, kv_tile),
                ).reshape(rows, kv_tile)
                score = jnp.where(
                    row_visible,
                    score * score_scale if bf16_mxu else score,
                    -jnp.inf,
                )
                if lazy_pass:
                    lazy_update(query_tile_index, head, score, value, tile_visible)
                    continue
                if bound_stab:
                    prob = jnp.exp(score - m[:, None])
                    mass_terms = prob
                    if bf16_mass:
                        prob = prob.astype(jnp.bfloat16)
                        mass_terms = prob.astype(jnp.float32)
                    weighted = lax.dot(
                        prob,
                        value,
                        dimension_numbers=(([1], [0]), ([], [])),
                        preferred_element_type=jnp.float32,
                    )
                    lanes = mass_terms[:, :128]
                    for offset in range(128, kv_tile, 128):
                        lanes = lanes + mass_terms[:, offset : offset + 128]
                    lane_ref[query_tile_index, head] = (
                        lane_ref[query_tile_index, head] + lanes
                    )
                    accumulator_ref[query_tile_index, head, :, :] = acc + weighted
                    continue
                next_m = jnp.maximum(m, jnp.max(score, axis=1))
                finite_m = jnp.where(jnp.isneginf(next_m), 0.0, next_m)
                prob = jnp.exp(score - finite_m[:, None])
                alpha = jnp.where(jnp.isneginf(next_m), 1.0, jnp.exp(m - next_m))
                if bf16_mxu:
                    # Values are exact in BF16; split the FP32 probabilities
                    # into two BF16 terms (about 16 mantissa bits), i.e. the
                    # BF16x3 product without its zero value-residual pass.
                    value16 = value
                    high = prob.astype(jnp.bfloat16)
                    low = (prob - high.astype(jnp.float32)).astype(jnp.bfloat16)
                    weighted = lax.dot(
                        high,
                        value16,
                        dimension_numbers=(([1], [0]), ([], [])),
                        preferred_element_type=jnp.float32,
                    ) + lax.dot(
                        low,
                        value16,
                        dimension_numbers=(([1], [0]), ([], [])),
                        preferred_element_type=jnp.float32,
                    )
                elif lane_sum:
                    # The PV dot rounds probabilities to BF16 (one MXU pass);
                    # bf16mass sums those same rounded values.
                    mass_terms = prob
                    if bf16_mass:
                        prob = prob.astype(jnp.bfloat16)
                        mass_terms = prob.astype(jnp.float32)
                    weighted = lax.dot(
                        prob,
                        value,
                        dimension_numbers=(([1], [0]), ([], [])),
                        preferred_element_type=jnp.float32,
                    )
                else:
                    weighted = lax.dot(
                        prob,
                        value,
                        dimension_numbers=(([1], [0]), ([], [])),
                        preferred_element_type=jnp.float32,
                    )
                max_ref[query_tile_index, head, :] = next_m
                if lane_sum:
                    alpha_column = alpha[:, None]
                    lanes = mass_terms[:, :128]
                    for offset in range(128, kv_tile, 128):
                        lanes = lanes + mass_terms[:, offset : offset + 128]
                    lane_ref[query_tile_index, head] = (
                        lane_ref[query_tile_index, head] * alpha_column + lanes
                    )
                    accumulator_ref[query_tile_index, head, :, :] = (
                        acc * alpha_column + weighted
                    )
                    continue
                mass_ref[query_tile_index, head, :] = mass * alpha + jnp.sum(
                    prob, axis=1
                )
                accumulator_ref[query_tile_index, head, :, :] = (
                    acc * alpha[:, None] + weighted
                )

    rows = query_tile * q_heads_per_kv
    if vpu:
        # Each unit's query rows in unit order, built once per query block.
        source = q16_vpu if "qk16" in vpu else q
        unit_queries = [
            [
                to_unit_rows(source[head, :, start : start + query_tile])
                for head in range(kv_heads)
            ]
            for start in range(0, query_block, query_tile)
        ]

    def attend(query_tile_index, head, score, tile_visible, value, unshifted=False):
        """One unit's online-softmax step over this KV tile."""
        m = max_ref[query_tile_index, head, :]
        mass = mass_ref[query_tile_index, head, :]
        acc = accumulator_ref[query_tile_index, head, :, :]
        if "qk16" in vpu and not scale_folded:
            score = score * score_scale
        row_visible = jnp.broadcast_to(
            tile_visible.reshape(groups_per_tile, 1, row_group, kv_tile),
            (groups_per_tile, q_heads_per_kv, row_group, kv_tile),
        ).reshape(rows, kv_tile)
        score = jnp.where(row_visible, score, -jnp.inf)
        if bound_stab:
            # The row's stabilizer was set before the walk (max_ref): no row
            # max, no rescale.
            prob = jnp.exp(score if unshifted else score - m[:, None])
            prob_sum = jnp.sum(prob, axis=1)
            if "pv16" in vpu:
                prob = prob.astype(jnp.bfloat16)
            weighted = lax.dot(
                prob,
                value,
                dimension_numbers=(([1], [0]), ([], [])),
                preferred_element_type=jnp.float32,
            )
            mass_ref[query_tile_index, head, :] = mass + prob_sum
            accumulator_ref[query_tile_index, head, :, :] = acc + weighted
            return
        next_m = jnp.maximum(m, jnp.max(score, axis=1))
        finite_m = jnp.where(jnp.isneginf(next_m), 0.0, next_m)
        alpha = jnp.where(jnp.isneginf(next_m), 1.0, jnp.exp(m - next_m))
        prob = jnp.exp(score - finite_m[:, None])
        prob_sum = jnp.sum(prob, axis=1)
        if "pv16" in vpu:
            # Mosaic already feeds an FP32 dot to the MXU as one BF16
            # pass (bit-identical on v7x); casting here only skips the
            # FP32 operand relayout.
            prob = prob.astype(jnp.bfloat16)
        weighted = lax.dot(
            prob,
            value,
            dimension_numbers=(([1], [0]), ([], [])),
            preferred_element_type=jnp.float32,
        )
        max_ref[query_tile_index, head, :] = next_m
        mass_ref[query_tile_index, head, :] = mass * alpha + prob_sum
        accumulator_ref[query_tile_index, head, :, :] = acc * alpha[:, None] + weighted

    def compute_tile_vpu(tile, kv_ref, boundary, parity, unshifted):
        """compute_tile with less vector work per score (VLLM_TPU_QSA_PREFILL_VPU).

        Each 128-key segment of a KV tile is covered by one selection word, so
        the bits come from one lane-broadcast shift per segment instead of a
        select chain over the whole tile. Only a ``boundary`` tile (one that
        reaches the block's shortest live length) needs the causal and
        written guards.
        """
        logical = tile * kv_tile
        if dcp_world > 1:
            logical = (tile * dcp_world + rank_ref[0]) * kv_tile
        parts = bitset_ref.shape[0]
        live = query_block // parts
        tile_words = kv_tile // (ratio * 32)
        # Move bit (lane // ratio) of the segment's word to the sign bit.
        shift = 31 - lax.broadcasted_iota(jnp.int32, (1, ratio * 32), 1) // ratio
        part_bits = []
        for part in range(parts):
            segments = [
                bitset_ref[part, tile_words * tile + index, :live][:, None] << shift
                for index in range(tile_words)
            ]
            part_bits.append(
                segments[0] if tile_words == 1 else jnp.concatenate(segments, axis=1)
            )
        bits = part_bits[0] if parts == 1 else jnp.concatenate(part_bits, axis=0)
        if boundary:
            bits = jnp.where(logical + row[None, :] <= positions[:, None], bits, 0)
            written = logical + lax.broadcasted_iota(
                jnp.int32, (kv_tile, head_dim), 0
            ) < jnp.max(lengths_ref[:, 0])
        pv16 = "pv16" in vpu
        key_values = []
        for key, value in split_kv(kv_ref)[kv_head_offset : kv_head_offset + kv_heads]:
            if kv_ref.dtype == jnp.float8_e4m3fn:
                key = key.astype(jnp.float32)
                value = value.astype(jnp.float32)
                if not lean:
                    guard = jnp.isfinite(key)
                    key = jnp.where(guard & written if boundary else guard, key, 0)
                guard = jnp.isfinite(value)
                value = jnp.where(guard & written if boundary else guard, value, 0)
            elif boundary:
                key = jnp.where(written, key, 0)
                value = jnp.where(written, value, 0)
            if "qk16" in vpu:
                key = key.astype(jnp.bfloat16)
            if pv16:
                value = value.astype(jnp.bfloat16)
            key_values.append((key, value))

        def qk(query_tile_index, head, key):
            return lax.dot(
                unit_queries[query_tile_index][head],
                key,
                dimension_numbers=(([1], [1]), ([], [])),
                preferred_element_type=jnp.float32,
            )

        def unit_bits(query_tile_index):
            start = query_tile_index * query_tile
            return bits[start : start + query_tile]

        units = [
            (query_tile_index, head)
            for query_tile_index in range(num_query_tiles)
            for head in range(len(key_values))
        ]
        if carry:
            # qkfirst across tiles: this tile's first QK is issued next to the
            # previous tile's last unit, whose scores were kept, and each QK
            # runs one unit ahead of the softmax; the last unit's scores are
            # kept for the next tile. Every unit still takes its tiles in
            # order with the same operands: bit-identical.
            scores = {0: qk(*units[0], key_values[units[0][1]][0])}
            attend(
                *units[-1],
                carry_score_ref[1 - parity],
                carry_bits_ref[1 - parity] < 0,
                carry_value_ref[1 - parity],
                unshifted,
            )
            for index, (query_tile_index, head) in enumerate(units[:-1]):
                ahead = units[index + 1]
                scores[index + 1] = qk(*ahead, key_values[ahead[1]][0])
                attend(
                    query_tile_index,
                    head,
                    scores.pop(index),
                    unit_bits(query_tile_index) < 0,
                    key_values[head][1],
                    unshifted,
                )
            carry_score_ref[parity] = scores.pop(len(units) - 1)
            carry_bits_ref[parity] = unit_bits(units[-1][0])
            carried_value = key_values[units[-1][1]][1]
            assert carried_value.dtype == carry_value_ref.dtype
            carry_value_ref[parity] = carried_value
            return

        # qkfirst: issue the next (subtile, head)'s QK before this one's
        # softmax and PV, so the QK matmuls do not queue behind them. One
        # unit of lookahead keeps at most two score tiles live (VMEM).
        early = {}

        def issue(index):
            if index < len(units) and units[index] not in early:
                query_tile_index, head = units[index]
                early[units[index]] = qk(query_tile_index, head, key_values[head][0])

        for index, (query_tile_index, head) in enumerate(units):
            if "qkfirst" in vpu:
                issue(index)
                issue(index + 1)
                score = early.pop(units[index])
            else:
                score = qk(query_tile_index, head, key_values[head][0])
            attend(
                query_tile_index,
                head,
                score,
                unit_bits(query_tile_index) < 0,
                key_values[head][1],
                unshifted,
            )

    if vpu:
        min_length = min_length_ref[block]

        def compute_tile(tile, kv_ref):  # noqa: F811 (the VPU path's tile)
            end = tile * kv_tile + kv_tile
            if dcp_world > 1:
                end = (tile * dcp_world + rank_ref[0]) * kv_tile + kv_tile

            parity = 0 if kv_ref is kv0_ref else 1

            @pl.when(end <= min_length)
            def interior():
                if not bound_stab:
                    compute_tile_vpu(tile, kv_ref, False, parity, False)
                    return
                # Boundary tiles and the drained carry subtract the (zero)
                # stabilizer: only the interior tiles get a second body.
                for unshifted in (False, True):
                    pl.when((shifted == 0) == unshifted)(
                        functools.partial(
                            compute_tile_vpu, tile, kv_ref, False, parity, unshifted
                        )
                    )

            @pl.when(end > min_length)
            def boundary():
                compute_tile_vpu(tile, kv_ref, True, parity, False)

    def run_tiles(tile_fn):
        # Tile slot i always lands in kv{i % 2}: the VPU path's carry keys its
        # slots on that parity, and its drain on count % 2.
        @pl.when(count > 0)
        def prefetch_first():
            start_tile(active_tile(0), kv0_ref, sem0_ref)

        @pl.when(count > 1)
        def prefetch_second():
            start_tile(active_tile(1), kv1_ref, sem1_ref)

        def pair_step(pair, _):
            slot = pair * 2
            tile = active_tile(slot)
            wait_tile(tile, kv0_ref, sem0_ref)
            tile_fn(tile, kv0_ref)

            @pl.when(slot + 2 < count)
            def prefetch_next_even():
                start_tile(active_tile(slot + 2), kv0_ref, sem0_ref)

            tile = active_tile(slot + 1)
            wait_tile(tile, kv1_ref, sem1_ref)
            tile_fn(tile, kv1_ref)

            @pl.when(slot + 3 < count)
            def prefetch_next_odd():
                start_tile(active_tile(slot + 3), kv1_ref, sem1_ref)

            return None

        lax.fori_loop(0, count // 2, pair_step, None)

        @pl.when(count % 2 != 0)
        def consume_odd():
            tile = active_tile(count - 1)
            wait_tile(tile, kv0_ref, sem0_ref)
            tile_fn(tile, kv0_ref)

    def finalize(state):
        """Write output (and lse) from ``state(q_tile, head, field)``."""
        output_tiles = []
        for query_tile_index in range(num_query_tiles):
            heads = []
            for head in range(kv_heads):
                mass = state(query_tile_index, head, "mass")
                acc = accumulator_ref[query_tile_index, head, :, :]
                # The value scale is applied once here, not per KV tile.
                scaled = acc * (v_scale / jnp.where(mass == 0, 1, mass))[:, None]
                heads.append(
                    from_unit_rows(scaled)
                    if grouped
                    else scaled.reshape(q_heads_per_kv, query_tile, head_dim).transpose(
                        1, 0, 2
                    )
                )
            output_tiles.append(jnp.concatenate(heads, axis=1))
        output_ref[...] = jnp.concatenate(output_tiles, axis=0).astype(output_ref.dtype)
        if return_lse:
            # Natural-log sum of the scaled scores; -inf for a row with no key.
            lse_tiles = []
            for query_tile_index in range(num_query_tiles):
                heads = []
                for head in range(kv_heads):
                    m = state(query_tile_index, head, "max")
                    mass = state(query_tile_index, head, "mass")
                    lse = jnp.where(
                        mass > 0, m + jnp.log(jnp.where(mass > 0, mass, 1)), -jnp.inf
                    )
                    if grouped:
                        lse_ref[0, query_tile_index * kv_heads + head, :] = lse
                    else:
                        heads.append(lse.reshape(q_heads_per_kv, query_tile).T)
                if not grouped:
                    lse_tiles.append(jnp.concatenate(heads, axis=1))
            if not grouped:
                lse_ref[...] = jnp.concatenate(lse_tiles, axis=0)

    def row_state(query_tile_index, head, field):
        if lane_sum and field == "mass":
            return jnp.sum(lane_ref[query_tile_index, head], axis=1)
        ref = max_ref if field == "max" else mass_ref
        return ref[query_tile_index, head, :]

    if not lazy:
        run_tiles(compute_tile)
        if carry:
            # The last tile's carried unit: tile parity (count - 1) % 2.
            last_query_tile, last_head = num_query_tiles - 1, kv_heads - 1
            for parity in (0, 1):

                @pl.when(count % 2 == 1 - parity)
                def drain(parity=parity):
                    attend(
                        last_query_tile,
                        last_head,
                        carry_score_ref[parity],
                        carry_bits_ref[parity] < 0,
                        carry_value_ref[parity],
                    )

        finalize(row_state)
        return

    run_tiles(functools.partial(compute_tile, lazy_pass=True))

    def lazy_state(query_tile_index, head, field):
        if field == "mass":
            return jnp.sum(partial_ref[query_tile_index, head], axis=1)
        stab = jnp.max(stab_ref[query_tile_index, head])
        return jnp.full((query_tile * q_heads_per_kv,), stab, jnp.float32)

    # Underflow guard: a row with a visible key whose largest lane partial is
    # under e^-40 (so its mass is under 128 e^-40) may have lost
    # probabilities to underflow below the shared stabilizer; recompute the
    # whole block with the per-row softmax. Conservative (never misses).
    if "noguard" in lazy:
        fallback = jnp.int32(0)
    else:
        fallback = jnp.int32(0)
        for query_tile_index in range(num_query_tiles):
            start = query_tile_index * query_tile
            has_key = (
                jnp.max(has_key_ref[start : start + query_tile], axis=1, keepdims=True)
                > 0
            )
            for head in range(kv_heads):
                lanes = partial_ref[query_tile_index, head].reshape(
                    q_heads_per_kv, query_tile, 128
                )
                for q_head in range(q_heads_per_kv):
                    largest = jnp.max(lanes[q_head], axis=1, keepdims=True)
                    low = has_key & (largest < LAZY_SOFTMAX_UNDERFLOW)
                    fallback = jnp.maximum(fallback, jnp.max(low.astype(jnp.int32)))

    @pl.when(fallback == 0)
    def lazy_epilogue():
        finalize(lazy_state)

    @pl.when(fallback != 0)
    def exact_fallback():
        init_state()
        run_tiles(compute_tile)
        finalize(row_state)


# VLLM_TPU_QSA_PREFILL_LAZY_SOFTMAX: a tile raises the stabilizer only when
# its maximum exceeds it by more than this (probabilities stay <= e^8), and a
# row whose largest lane-partial mass is under e^-40 triggers the fallback
# (then every dropped probability is under e^-36 of the row's largest: at
# most 37888 owned keys x e^-36.8 ~ 4e-12 of its mass).
LAZY_SOFTMAX_SLACK = 8.0
LAZY_SOFTMAX_UNDERFLOW = math.exp(-40.0)


# Soft cap on one step's selection bitset, for the resident prefix tier.
METADATA_BITSET_TARGET_BYTES = 16 * 1024**2
_WORD_BITS = 32
_NATIVE_ALIGN = 128


def _metadata_prefix_pages(
    tokens: int,
    selected_groups: int,
    ratio: int,
    page_size: int,
    full_pages: int,
    kv_tile: int,
) -> int:
    """Smallest page prefix covering the step's queries and its selections."""
    if min(tokens, selected_groups, ratio, page_size, full_pages, kv_tile) <= 0:
        return full_pages
    if kv_tile % (ratio * _WORD_BITS):
        return full_pages
    pages = min(
        full_pages, (max(tokens, selected_groups * ratio) + page_size - 1) // page_size
    )
    safe_tokens = pages * page_size // kv_tile * kv_tile
    if safe_tokens < ratio or safe_tokens > jnp.iinfo(jnp.int32).max:
        return full_pages
    return pages


def _metadata_resident_pages(
    tokens: int,
    query_block: int,
    ratio: int,
    page_size: int,
    full_pages: int,
    kv_tile: int,
    target_bytes: int = METADATA_BITSET_TARGET_BYTES,
) -> int:
    """Largest page prefix whose padded selection bitset fits target_bytes."""
    if min(tokens, query_block, ratio, page_size, full_pages, kv_tile) <= 0:
        return full_pages
    if kv_tile % (ratio * _WORD_BITS) or target_bytes <= 0:
        return full_pages
    nblocks = (tokens + query_block - 1) // query_block
    native_width = (query_block + _NATIVE_ALIGN - 1) // _NATIVE_ALIGN * _NATIVE_ALIGN
    word_budget = target_bytes // (nblocks * native_width * 4)
    word_budget = word_budget // _NATIVE_ALIGN * _NATIVE_ALIGN
    tiles = word_budget // (kv_tile // (ratio * _WORD_BITS))
    pages = min(full_pages, tiles * kv_tile // page_size)
    safe_tokens = pages * page_size // kv_tile * kv_tile
    if safe_tokens < ratio or safe_tokens > jnp.iinfo(jnp.int32).max:
        return full_pages
    return pages


def _metadata_prefix_fits(blocks, lengths, *, ratio, full_groups, prefix_groups):
    """Every valid selection and causal length lies inside the prefix."""
    return jnp.all(
        (blocks < 0) | (blocks >= full_groups) | (blocks < prefix_groups)
    ) & jnp.all((lengths >= 0) & (lengths <= prefix_groups * ratio))


def _metadata_prefix_dispatch(
    run, blocks, lengths, page_table, *, tokens, query_block, ratio, page_size, kv_tile
):
    """``run(table)`` on the smallest certified page prefix of ``page_table``.

    Two tiers: the step's own extent (queries and selection budget), then the
    largest prefix whose bitset stays under METADATA_BITSET_TARGET_BYTES; the
    full table otherwise. Outputs are identical across tiers.
    """
    full_pages = page_table.shape[1]
    small_pages = _metadata_prefix_pages(
        tokens, blocks.shape[1], ratio, page_size, full_pages, kv_tile
    )
    resident_pages = _metadata_resident_pages(
        tokens, query_block, ratio, page_size, full_pages, kv_tile
    )

    def fits(pages):
        # A visited KV tile is DMAed in full, including its masked token rows.
        return _metadata_prefix_fits(
            blocks,
            lengths,
            ratio=ratio,
            full_groups=full_pages * page_size // ratio,
            prefix_groups=pages * page_size // kv_tile * kv_tile // ratio,
        )

    def fallback(_):
        if not small_pages < resident_pages < full_pages:
            return run(page_table)
        return lax.cond(
            fits(resident_pages),
            lambda _: run(page_table[:, :resident_pages]),
            lambda _: run(page_table),
            None,
        )

    if small_pages >= full_pages:
        return fallback(None)
    return lax.cond(
        fits(small_pages),
        lambda _: run(page_table[:, :small_pages]),
        fallback,
        None,
    )


def _block_page_table(page_table, nblocks: int, query_block: int):
    """Accept either per-block ``[nblocks, P]`` or per-token ``[tokens, P]`` tables."""
    if page_table.shape[0] == nblocks:
        return page_table
    return page_table.reshape(nblocks, query_block, -1)[:, 0]


def _tail_aligned_block_sources(starts, offsets, real, rows, max_tokens, query_block):
    """Block-head source indices ``[max_tokens // query_block]`` for ``page_table``."""
    dest = jnp.arange(0, max_tokens, query_block, dtype=jnp.int32)
    requests = real.shape[0]
    if dest.shape[0] * requests <= 4096:
        req = jnp.sum(offsets[1:][None, :] <= dest[:, None], axis=1, dtype=jnp.int32)
    else:
        req = sorted_search.searchsorted(offsets[1:], dest, side="right").astype(
            jnp.int32
        )
    req = jnp.minimum(req, requests - 1)
    position = dest - offsets[req]
    source = starts[req] + position
    filled = (
        (dest < offsets[-1])
        & (position < real[req])
        & (source < starts[-1])
        & (source < rows)
    )
    return jnp.clip(source, 0, max(rows - 1, 0)).astype(jnp.int32), filled


@functools.partial(
    jax.jit,
    static_argnames=(
        "ratio",
        "kv_heads",
        "query_block",
        "kv_tile",
        "k_scale",
        "v_scale",
        "bf16_io",
        "kv_head_offset",
        "query_tile",
        "return_lse",
        "dcp_world",
        "dcp_interleave",
        "ascending",
        "bound_stab",
    ),
)
def block_sparse_gqa_prefill(
    query,
    blocks,
    lengths,
    page_table,
    cache,
    *,
    ratio: int,
    kv_heads: int,
    query_block: int = 32,
    kv_tile: int = 128,
    k_scale: float = 1.0,
    v_scale: float = 1.0,
    bf16_io: bool = False,
    kv_head_offset: int = 0,
    query_tile: int | None = None,
    return_lse: bool = False,
    dcp_rank=None,
    dcp_world: int = 1,
    dcp_interleave: int = 0,
    block_bits=None,
    ascending: bool = False,
    bound_stab: bool = False,
    key_norm_bound=None,
):
    """``_block_sparse_gqa_prefill``, optionally on a bounded page-table prefix.

    VLLM_TPU_QSA_PREFILL_PREFIX_PAGES: when every selected group and causal
    length of the step fits a page prefix, build the selection metadata over
    that prefix instead of the whole max_model_len table (bit-identical: the
    same KV tiles are visited; rows outside the prefix were empty anyway).
    """

    def run(table):
        return _block_sparse_gqa_prefill(
            query,
            blocks,
            lengths,
            table,
            cache,
            ratio=ratio,
            kv_heads=kv_heads,
            query_block=query_block,
            kv_tile=kv_tile,
            k_scale=k_scale,
            v_scale=v_scale,
            bf16_io=bf16_io,
            kv_head_offset=kv_head_offset,
            query_tile=query_tile,
            return_lse=return_lse,
            dcp_rank=dcp_rank,
            dcp_world=dcp_world,
            dcp_interleave=dcp_interleave,
            **({"block_bits": block_bits} if block_bits is not None else {}),
            **({"ascending": True} if ascending else {}),
            **({"bound_stab": True} if bound_stab else {}),
            **(
                {"key_norm_bound": key_norm_bound} if key_norm_bound is not None else {}
            ),
        )

    # A precomputed bitset (the union walk's shared fallback) is laid out over
    # the whole table: no prefix dispatch.
    if (
        not envs.VLLM_TPU_QSA_PREFILL_PREFIX_PAGES
        or dcp_rank is not None
        or block_bits is not None
    ):
        return run(page_table)
    return _metadata_prefix_dispatch(
        run,
        blocks,
        lengths,
        page_table,
        tokens=len(query),
        query_block=query_block,
        ratio=ratio,
        page_size=cache.shape[1],
        kv_tile=kv_tile,
    )


def _block_sparse_gqa_prefill(
    query,
    blocks,
    lengths,
    page_table,
    cache,
    *,
    ratio: int,
    kv_heads: int,
    query_block: int = 32,
    kv_tile: int = 128,
    k_scale: float = 1.0,
    v_scale: float = 1.0,
    bf16_io: bool = False,
    kv_head_offset: int = 0,
    query_tile: int | None = None,
    return_lse: bool = False,
    dcp_rank=None,
    dcp_world: int = 1,
    dcp_interleave: int = 0,
    block_bits=None,
    ascending: bool = False,
    bound_stab: bool = False,
    key_norm_bound=None,
):
    """Run exact selected-group attention with query-block KV reuse.

    ``block_bits``: this step's selection bitset, already built by the caller
    in ``_selection_bitset``'s layout ([blocks, words, native width]; one
    256-row part, no DCP, the bitset kernel on). The union walk's shared
    fallback passes its plan's bits.

    ``return_lse``: also return lse [tokens, heads] (natural log of the scaled
    scores' sum, -inf for a row with no key); the output is then f32.
    ``dcp_rank`` (int32[1]) / ``dcp_world``: main-KV decode context parallel.
    A table entry covers ``dcp_world * page`` tokens; this rank attends the
    tokens with ``(t // page) % dcp_world == dcp_rank``, held in the entry's
    page at row ``t % page``. The KV tiles walk only those owned units
    (``kv_tile`` equal to the ownership unit, or ``dcp_world`` times it), so
    no other rank's rows are fetched and the tile size does not grow with
    ``dcp_world``.

    ``dcp_interleave`` (tokens, a multiple of ``ratio * 32`` dividing the
    page; 0 = one page): ownership alternates in units of that many tokens
    instead, ``(t // I) % dcp_world``, at row ``(o // (I * D)) * I + o % I``
    of the entry's page (``o = t % (D * page)``, ``qsa_rpa.dcp_owner_row``).

    ``ascending``: each row's valid selections are in ascending order (only
    a speed hint: VLLM_TPU_QSA_PREFILL_LEAN_WRAPPER takes the ranged bitset
    loop on it; the bits are the same in any order).

    ``kv_head_offset`` skips that many KV heads of each cache row: a paired
    main KV page stores a second layer's head after the first layer's.
    ``query_tile`` is the query subtile that shares one decoded KV tile; it
    defaults to ``default_query_tile``. The VPU path with the bound
    stabilizer replaces it with the whole query block when the unit fits
    BOUND_UNIT_SCORES.
    """
    tokens, query_heads, head_dim = query.shape
    pages, physical_page_size, head_axis, packing, cache_dim = cache.shape
    if tokens % query_block or query_block % 8:
        raise ValueError("Token rows must form aligned query blocks")
    dcp = dcp_rank is not None
    interleave = dcp_interleave or physical_page_size
    if dcp and (physical_page_size % interleave or interleave % (ratio * 32)):
        raise ValueError("DCP interleave must divide the page in whole selection words")
    if dcp and kv_tile == dcp_world * interleave:
        # Normalize global-entry KV tile size to this rank's owned unit.
        kv_tile = interleave
    paired_pages = (
        kv_tile in PAIRED_KV_TILES and physical_page_size % 128 == 0 and ratio == 4
    )
    if paired_pages:
        if (
            head_dim != 256
            or cache.dtype != jnp.float8_e4m3fn
            or query_block % 128
            or query_block * query_heads > PAIRED_PAGE_MAX_QUERY_ROWS
            or not bf16_io
        ):
            raise ValueError(
                "Paired pages require BF16 D256 queries, an FP8 cache and a "
                "128-aligned query block within the measured state footprint"
            )
    elif kv_tile // ratio != 32 or max(physical_page_size, kv_tile) % min(
        physical_page_size, kv_tile
    ):
        raise ValueError(
            "Each KV tile must use one selection word or two FP8 mask segments"
        )
    if query_heads % kv_heads or cache_dim < head_dim:
        raise ValueError("QSA query and KV geometry is inconsistent")
    if kv_head_offset and (
        kv_head_offset < 0 or (kv_head_offset + kv_heads) * 2 > head_axis * packing
    ):
        raise ValueError("KV head offset exceeds the cache row's head slots")
    original_head_dim = head_dim
    query = jnp.pad(query, ((0, 0), (0, 0), (0, cache_dim - head_dim)))
    head_dim = cache_dim
    if packing != (2 if cache.dtype == jnp.bfloat16 else 4):
        raise ValueError("Cache packing does not match its dtype")

    if dcp and kv_tile != interleave:
        raise ValueError("DCP prefill needs one owned interleave unit per KV tile")
    if dcp and not paired_pages and kv_tile != ratio * 32:
        raise ValueError(
            "DCP prefill needs paired pages or one selection word per KV tile"
        )
    # Selection groups / words over the request's global token range; under
    # DCP the kernel walks only this rank's owned units, so its tiles and
    # bitset words are the owned ones (`owned_word_ids`).
    groups = page_table.shape[1] * physical_page_size * dcp_world // ratio
    words_per_tile = kv_tile // (ratio * 32)
    global_words = (
        (((groups * ratio + kv_tile - 1) // kv_tile) * words_per_tile + 127) // 128
    ) * 128
    num_kv_tiles = (
        page_table.shape[1] * (physical_page_size // interleave)
        if dcp
        else (groups * ratio + kv_tile - 1) // kv_tile
    )
    words = ((num_kv_tiles * words_per_tile + 127) // 128) * 128
    nblocks = tokens // query_block
    native_query_width = ((query_block + 127) // 128) * 128
    # Blocks longer than 256 rows keep one [words, 256] bitset per 256 rows,
    # bounding the bitset kernel's lane width and VMEM windows.
    if query_block > 256 and query_block % 256:
        raise ValueError("Query blocks above 256 rows must be 256-aligned")
    parts = max(1, query_block // 256)
    part_width = native_query_width // parts
    if dcp:
        # Local word w (tile w // words_per_tile of this rank's pages) is
        # global word (tile * dcp_world + rank) * words_per_tile + w % ...
        rank = jnp.asarray(dcp_rank, jnp.int32).reshape(-1)[0]
        local = jnp.arange(words, dtype=jnp.int32)
        owned_word_ids = (
            (local // words_per_tile) * dcp_world + rank
        ) * words_per_tile + local % words_per_tile
        owned_word_live = (local < num_kv_tiles * words_per_tile) & (
            owned_word_ids < global_words
        )
        owned_word_ids = jnp.minimum(owned_word_ids, global_words - 1)

        def own_words(bits, axis):
            taken = jnp.take(bits, owned_word_ids, axis=axis)
            shape = [1] * bits.ndim
            shape[axis] = words
            return jnp.where(owned_word_live.reshape(shape), taken, 0)

    # VLLM_TPU_QSA_PREFILL_BITSET_OWNED: the bitset kernel numbers this rank's
    # words itself, so the global bitset, its relayout copy and the owned-word
    # gather drop out (bit-identical).
    #
    # VLLM_TPU_QSA_PREFILL_LEAN_WRAPPER: under DCP the owned bitset kernel,
    # numbered with shifts, and, on ascending rows, the ranged compare loop,
    # which visits only the chunks holding each word group
    # (bit-identical; the metadata outside the KV loop drops from about 1.5
    # to 0.6 ms per 8K-row call at 76K context).
    lean_wrapper = dcp and envs.VLLM_TPU_QSA_PREFILL_LEAN_WRAPPER
    owned_kernel = dcp and (
        _OPTIONS["VLLM_TPU_QSA_PREFILL_BITSET_OWNED"] or lean_wrapper
    )
    if block_bits is not None:
        if dcp or parts != 1 or not envs.VLLM_TPU_QSA_PREFILL_BITSET_KERNEL:
            raise ValueError(
                "a precomputed bitset needs one 256-row part, no DCP and the bitset kernel"
            )
        if tuple(block_bits.shape) != (nblocks, words, part_width):
            raise ValueError(
                f"block_bits {block_bits.shape} != {(nblocks, words, part_width)}"
            )
    if envs.VLLM_TPU_QSA_PREFILL_BITSET_KERNEL:
        if block_bits is not None:
            block_bits_native = block_bits
        else:
            block_bits_native = _selection_bitset(
                blocks,
                lengths,
                ratio=ratio,
                groups=groups,
                words=global_words if dcp and not owned_kernel else words,
                query_block=query_block // parts,
                width=part_width,
                **(
                    {
                        "owned": (
                            rank,
                            dcp_world,
                            words_per_tile,
                            num_kv_tiles * words_per_tile,
                        )
                    }
                    if owned_kernel
                    else {}
                ),
                **({"shift_owned": True} if lean_wrapper else {}),
                # Unordered rows make every chunk range span the block, which is
                # slower than the full compare loop: ranged on ascending rows only.
                **({"ranged": True} if lean_wrapper and ascending else {}),
            )
            if dcp and not owned_kernel:
                block_bits_native = own_words(block_bits_native, 1)
        part_bits = block_bits_native.reshape(nblocks, parts, words, part_width)
        if paired_pages:
            active = jnp.any(
                part_bits[:, :, : words_per_tile * num_kv_tiles].reshape(
                    nblocks, parts, num_kv_tiles, words_per_tile * part_width
                )
                != 0,
                axis=(1, 3),
            )
        else:
            active = jnp.any(part_bits[:, :, :num_kv_tiles] != 0, axis=(1, 3))
        active_tiles = _compact_active(active)
        active_counts = jnp.sum(active, axis=1, dtype=jnp.int32)
        table = _block_page_table(page_table, nblocks, query_block)
    elif (
        not dcp
        and paired_pages
        and query_block == 256
        and tokens * words * 4 >= 16 * 1024**2
    ):
        batch = 8
        while batch > 1 and batch * query_block * words * 4 >= 16 * 1024**2:
            batch //= 2
        table, active_tiles, active_counts, block_bits_native = (
            _prepare_metadata_bounded(
                blocks,
                lengths,
                page_table,
                ratio=ratio,
                query_block=query_block,
                kv_tile=kv_tile,
                physical_page_size=physical_page_size,
                batch_size=batch,
            )
        )
    else:
        bitset = _scatter_bitset(
            blocks,
            lengths,
            ratio=ratio,
            groups=groups,
            words=global_words if dcp else words,
        )
        if dcp:
            bitset = own_words(bitset, 1)

        nblocks = tokens // query_block
        block_bits = bitset.reshape(nblocks, query_block, words)
        if paired_pages:
            active = jnp.any(
                block_bits[:, :, : words_per_tile * num_kv_tiles].reshape(
                    nblocks, query_block, num_kv_tiles, words_per_tile
                )
                != 0,
                axis=(1, 3),
            )
        else:
            active = jnp.any(block_bits[:, :, :num_kv_tiles] != 0, axis=1)
        native_query_width = ((query_block + 127) // 128) * 128
        block_bits_native = jnp.pad(
            block_bits.transpose(0, 2, 1),
            ((0, 0), (0, 0), (0, native_query_width - query_block)),
        )
        active_tiles = _compact_active(active)
        active_counts = jnp.sum(active, axis=1, dtype=jnp.int32)
        table = _block_page_table(page_table, nblocks, query_block)
    if parts > 1 and not envs.VLLM_TPU_QSA_PREFILL_BITSET_KERNEL:
        block_bits_native = (
            block_bits_native.reshape(nblocks, words, parts, part_width)
            .transpose(0, 2, 1, 3)
            .reshape(nblocks * parts, words, part_width)
        )

    if query_tile is None:
        query_tile = default_query_tile(query_block)
    if query_block % query_tile or query_tile % 8:
        raise ValueError("Query subtiles must evenly split the query block")
    # VLLM_TPU_QSA_PREFILL_VPU: the per-segment bits need one 128-key
    # selection word per lane row (ratio 4); BF16 operands need BF16 queries.
    vpu = vpu_features() if ratio * 32 == 128 and bf16_io else ()
    if (
        bound_stab
        and key_norm_bound is not None
        and vpu
        and kv_heads == 1
        and query_block * query_heads * kv_tile <= BOUND_UNIT_SCORES
    ):
        # The bound stabilizer leaves no row max or rescale between KV tiles,
        # so the whole query block is one unit per tile: one QK, softmax and
        # PV whose rows the scheduler streams through the MXU and VPU
        # together. Each row's arithmetic is unchanged up to the FP32
        # summation order Mosaic picks for the taller PV dot.
        query_tile = query_block
    if query_tile % 16:
        vpu = tuple(name for name in vpu if name == "mask")
    if vpu:
        logger.info_once(
            "QSA sparse prefill VPU path on: features=%s, query subtile %d "
            "(VLLM_TPU_QSA_PREFILL_VPU=%s)",
            ",".join(vpu),
            query_tile,
            envs.VLLM_TPU_QSA_PREFILL_VPU,
        )
        live_lengths = jnp.where(lengths > 0, lengths, jnp.iinfo(jnp.int32).max)
        min_lengths = jnp.min(
            live_lengths.reshape(nblocks, query_block), axis=1
        ).astype(jnp.int32)
    # VLLM_TPU_QSA_PREFILL_PAGE_COPIES needs KV tiles and pages that nest.
    page_copies = (
        envs.VLLM_TPU_QSA_PREFILL_PAGE_COPIES
        and physical_page_size % (ratio * 32) == 0
        and (kv_tile % physical_page_size == 0 or physical_page_size % kv_tile == 0)
    )
    if page_copies:
        logger.info_once(
            "QSA sparse prefill page-sized KV copies on "
            "(VLLM_TPU_QSA_PREFILL_PAGE_COPIES, %d-row pages, %d-row tiles)",
            physical_page_size,
            kv_tile,
        )
    bf16_mxu = (
        not vpu
        and envs.VLLM_TPU_QSA_PREFILL_BF16_MXU
        and bf16_io
        and query_tile % 16 == 0
        and cache.dtype in (jnp.float8_e4m3fn, jnp.bfloat16)
    )
    state_shape = (
        query_block // query_tile,
        kv_heads,
        query_tile * (query_heads // kv_heads),
    )
    lazy = lazy_softmax_features() if dcp and not vpu and not bf16_mxu else ()
    if lazy and kv_tile % 128:
        lazy = ()
    # The bound stabilizer runs on the LANE_SUM path (or the VPU path), DCP
    # or replicated, so both prefill routes round the same probabilities.
    lane_sum = (
        lane_sum_features()
        if (dcp or (bound_stab and key_norm_bound is not None))
        and not vpu
        and not bf16_mxu
        and not lazy
        and kv_tile % 128 == 0
        else ()
    )
    if lane_sum:
        logger.info_once(
            "QSA sparse DCP prefill lane-partial masses on: %s "
            "(VLLM_TPU_QSA_PREFILL_LANE_SUM=%s)",
            ",".join(lane_sum),
            envs.VLLM_TPU_QSA_PREFILL_LANE_SUM,
        )
    use_bound = bool(bound_stab and (lane_sum or vpu) and key_norm_bound is not None)
    if use_bound:
        logger.info_once(
            "QSA sparse prefill bound stabilizer on: per-layer key norm bound "
            "(process max %s), margin %.2f, shift %.0f "
            "(VLLM_TPU_QSA_PREFILL_BOUND_STAB / qsa_prefill_bound_stab)",
            _KEY_NORM_BOUND,
            BOUND_STAB_MARGIN,
            BOUND_STAB_SHIFT,
        )
    if lazy:
        logger.info_once(
            "QSA sparse DCP prefill lazy softmax on: %s "
            "(VLLM_TPU_QSA_PREFILL_LAZY_SOFTMAX=%s)",
            ",".join(lazy),
            envs.VLLM_TPU_QSA_PREFILL_LAZY_SOFTMAX,
        )
    # VPU path with qkfirst: overlap each KV tile's first QK with the previous
    # tile's last unit (see _kernel's carry).
    carry = "qkfirst" in vpu and state_shape[0] * kv_heads > 1
    # VPU path: unit rows in token-group order (see _kernel's grouped).
    grouped = bool(vpu) and query_tile % VPU_ROW_GROUP == 0
    num_units = state_shape[0] * kv_heads
    lse_spec, lse_shape = (
        (
            pl.BlockSpec((1, num_units, state_shape[2]), lambda b, *_: (b, 0, 0)),
            (nblocks, num_units, state_shape[2]),
        )
        if grouped
        else (
            pl.BlockSpec((query_block, query_heads), lambda b, *_: (b, 0)),
            (tokens, query_heads),
        )
    )
    out_spec = pl.BlockSpec(
        (query_block, query_heads, head_dim),
        lambda b, *_: (b, 0, 0),
    )
    output = pl.pallas_call(
        functools.partial(
            _kernel,
            ratio=ratio,
            kv_tile=kv_tile,
            physical_page_size=physical_page_size,
            pages_per_query=page_table.shape[1],
            num_kv_tiles=num_kv_tiles,
            head_dim=head_dim,
            sm_scale=original_head_dim**-0.5,
            packing=packing,
            kv_heads=kv_heads,
            q_heads_per_kv=query_heads // kv_heads,
            query_block=query_block,
            k_scale=k_scale,
            v_scale=v_scale,
            **({"kv_head_offset": kv_head_offset} if kv_head_offset else {}),
            **({"bf16_mxu": True} if bf16_mxu else {}),
            query_tile=query_tile,
            **({"lean": True} if _OPTIONS["VLLM_TPU_QSA_PREFILL_LEAN"] else {}),
            **({"return_lse": True} if return_lse else {}),
            **({"dcp_world": dcp_world} if dcp else {}),
            **({"vpu": vpu} if vpu else {}),
            **({"page_copies": True} if page_copies else {}),
            **({"lazy": lazy} if lazy else {}),
            **({"lane_sum": lane_sum} if lane_sum else {}),
            **({"bound_stab": True} if use_bound else {}),
            **({"carry": True} if carry else {}),
            **({"grouped": True} if grouped else {}),
        ),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=3 + int(dcp) + int(bool(vpu)) + int(use_bound),
            grid=(nblocks,),
            in_specs=[
                pl.BlockSpec(
                    (query_block, query_heads, head_dim),
                    lambda b, *_: (b, 0, 0),
                ),
                pl.BlockSpec(
                    (parts, words, part_width),
                    lambda b, *_: (b, 0, 0),
                ),
                pl.BlockSpec((query_block, 1), lambda b, *_: (b, 0)),
                pl.BlockSpec(memory_space=pltpu.HBM),
            ],
            out_specs=([out_spec, lse_spec] if return_lse else out_spec),
            scratch_shapes=[
                pltpu.VMEM((kv_tile, head_axis, packing, head_dim), cache.dtype),
                pltpu.VMEM((kv_tile, head_axis, packing, head_dim), cache.dtype),
                pltpu.SemaphoreType.DMA,
                pltpu.SemaphoreType.DMA,
                pltpu.VMEM(state_shape, jnp.float32),
                pltpu.VMEM(state_shape, jnp.float32),
                pltpu.VMEM((*state_shape, head_dim), jnp.float32),
            ]
            + (
                [
                    pltpu.VMEM((*state_shape[:2], 1, 128), jnp.float32),
                    pltpu.VMEM((*state_shape, 128), jnp.float32),
                    pltpu.VMEM((query_block, 128), jnp.int32),
                ]
                if lazy
                else []
            )
            + ([pltpu.VMEM((*state_shape, 128), jnp.float32)] if lane_sum else [])
            + (
                [
                    pltpu.VMEM((2, state_shape[2], kv_tile), jnp.float32),
                    pltpu.VMEM((2, query_tile, kv_tile), jnp.int32),
                    pltpu.VMEM(
                        (2, kv_tile, head_dim),
                        jnp.bfloat16
                        if "pv16" in vpu or cache.dtype == jnp.bfloat16
                        else jnp.float32,
                    ),
                ]
                if carry
                else []
            ),
        ),
        # B128 retains two B64 FP32 online-softmax states so one resident KV
        # tile can serve twice as many queries.  The compiled production
        # kernel needs about 40.44 MB at the full T8192 production shape, just
        # above the effective limit produced by a 36 MiB setting.
        # Paired pages need 61.13 MiB at Q256 on v7; the tuned allowance
        # remains below its 64 MiB per core. Preserve the KV128 budgets.
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary",),
            vmem_limit_bytes=(
                PAIRED_PAGE_VMEM_MIB.get(
                    query_block, max(PAIRED_PAGE_VMEM_MIB.values())
                )
                if paired_pages
                else 61
                if query_block > 128
                else 38
                if query_block > 64
                else 32
            )
            * 1024**2,
            disable_bounds_checks=True,
        ),
        out_shape=(
            [
                jax.ShapeDtypeStruct(query.shape, jnp.float32),
                jax.ShapeDtypeStruct(lse_shape, jnp.float32),
            ]
            if return_lse
            else jax.ShapeDtypeStruct(
                query.shape, jnp.bfloat16 if bf16_io else jnp.float32
            )
        ),
        name=(
            "general_qsub256_state_ref_sparse_gqa_prefill_paired_pages"
            if paired_pages
            else "general_qsub256_state_ref_sparse_gqa_prefill"
        ),
    )(
        table.reshape(-1),
        active_tiles.reshape(-1),
        active_counts,
        *([jnp.asarray(dcp_rank, jnp.int32).reshape(1)] if dcp else []),
        *([min_lengths] if vpu else []),
        *(
            [
                lax.bitcast_convert_type(
                    jnp.asarray(key_norm_bound, jnp.float32).reshape(1), jnp.int32
                )
            ]
            if use_bound
            else []
        ),
        query.astype(jnp.bfloat16 if bf16_io else jnp.float32),
        block_bits_native,
        lengths[:, None],
        cache.reshape(pages * physical_page_size, head_axis, packing, head_dim),
    )
    if return_lse:
        lse = output[1]
        if grouped:
            # [blocks, (subtile, KV head), (group, query head, token)] ->
            # [tokens, (KV head, query head)].
            q_heads_per_kv = query_heads // kv_heads
            lse = (
                lse.reshape(
                    nblocks,
                    query_block // query_tile,
                    kv_heads,
                    query_tile // VPU_ROW_GROUP,
                    q_heads_per_kv,
                    VPU_ROW_GROUP,
                )
                .transpose(0, 1, 3, 5, 2, 4)
                .reshape(tokens, query_heads)
            )
        return output[0][:, :, :original_head_dim], lse
    return output[:, :, :original_head_dim]


def _aligned_block_sources(starts, offsets, real, rows, query_block, max_tokens):
    """Source of each block of the block-aligned row placement, for a gather.

    Token ``i`` of request ``r`` (``starts[r] <= i < starts[r + 1]``) goes to
    aligned row ``offsets[r] + i - starts[r]``; rows at or past ``max_tokens``
    are dropped. Every request starts on a query-block boundary, so aligned
    block ``b`` holds rows of one request only: tokens ``first[b] + j`` for
    ``j < count[b]``, then fill rows. Returns ``(first, count)``, int32
    ``[max_tokens // query_block]``. Same placement as the
    ``.at[slots].set(mode="drop")`` scatter (``starts[0] == 0``, sorted
    ``starts``), so tensors aligned row by row from it are bit-identical (the
    VLLM_TPU_QSA_PREFILL_ALIGN_DMA page table only on the rows the core reads,
    see ``align_table`` in ``block_sparse_gqa_attention``).
    """
    assert max_tokens % query_block == 0, (max_tokens, query_block)
    block = jnp.arange(max_tokens // query_block, dtype=jnp.int32) * query_block
    requests = real.shape[0]
    req = jnp.sum(offsets[1:][None, :] <= block[:, None], axis=1, dtype=jnp.int32)
    req = jnp.minimum(req, requests - 1)
    position = block - offsets[req]
    first = starts[req] + position
    count = jnp.minimum(real[req] - position, rows - first)
    return first, jnp.clip(count, 0, query_block)


def _gather_aligned_blocks(array, first, count, query_block, fill):
    """``array`` in the block-aligned layout: one ``query_block``-row slice per
    block (``_aligned_block_sources``), rows past ``count`` set to ``fill``.

    XLA runs a slice per block as a streaming copy; a per-row scatter or
    gather of the same rows runs element-serial (scatter_fusion
    bf16[8192,3,256]: 0.97 ms per QSA layer)."""
    rows = array.shape[0]
    # Pad so a block near the end never has its slice start clamped.
    padded = jnp.pad(array, [(0, query_block)] + [(0, 0)] * (array.ndim - 1))
    tiles = jax.vmap(lambda s: lax.dynamic_slice_in_dim(padded, s, query_block))(
        jnp.clip(first, 0, rows)
    )
    keep = jnp.arange(query_block, dtype=jnp.int32)[None, :] < count[:, None]
    keep = keep.reshape(*keep.shape, *([1] * (array.ndim - 1)))
    tiles = jnp.where(keep, tiles, jnp.asarray(fill, array.dtype))
    return tiles.reshape(-1, *array.shape[1:])


def block_sparse_gqa_attention(
    query,
    gate,
    blocks,
    lengths,
    page_table,
    cache,
    starts,
    *,
    kv_heads: int,
    ratio: int,
    k_scale: float = 1.0,
    v_scale: float = 1.0,
    query_block: int = 32,
    kv_tile: int = 128,
    kv_head_offset: int = 0,
    query_tile: int | None = None,
    dcp=None,
    return_lse: bool = False,
    ascending: bool = False,
):
    """Align requests, share KV tiles, then restore the original token order.

    With ``return_lse`` returns ``(out, lse, cache)``: ``out`` f32, normalized
    and not gated, ``lse`` [tokens, heads] (-inf for an empty row). ``dcp =
    (rank int32[1], D)``: attend this rank's owned main-KV rows (see
    ``block_sparse_gqa_prefill``)."""
    real = starts[1:] - starts[:-1]
    offset = {"kv_head_offset": kv_head_offset} if kv_head_offset else {}
    if query_tile is not None:
        offset["query_tile"] = query_tile
    if return_lse:
        offset["return_lse"] = True
    if dcp is not None:
        offset["dcp_rank"], offset["dcp_world"] = dcp[0], dcp[1]
        if len(dcp) > 2 and dcp[2]:
            offset["dcp_interleave"] = dcp[2]
    if ascending:
        offset["ascending"] = True

    tail_align = envs.VLLM_TPU_QSA_PREFILL_TAIL_ALIGN
    active_prefix = envs.VLLM_TPU_QSA_PREFILL_ACTIVE_PREFIX
    tail_mask = tail_align or active_prefix
    tok_valid = jnp.arange(len(query), dtype=jnp.int32) < starts[-1]

    def guarded_output(output, extra):
        # Only the bound guard reads lse: the caller keeps bf16(out), so cast
        # before any row copy (copy_row_segments of the f32 out from HBM took
        # ~1 ms at 8192 rows; of the bf16 cast, 7 us).
        if extra.get("return_lse") and not return_lse:
            return output[0].astype(jnp.bfloat16), output[1]
        return output

    def run_aligned(_, extra):
        call_opts = {**offset, **extra}
        if not tail_mask:
            output = block_sparse_gqa_prefill(
                query,
                blocks,
                lengths,
                page_table,
                cache,
                ratio=ratio,
                kv_heads=kv_heads,
                query_block=query_block,
                kv_tile=kv_tile,
                k_scale=k_scale,
                v_scale=v_scale,
                bf16_io=True,
                **call_opts,
            )
            return guarded_output(output, extra)
        aligned_lengths = jnp.where(tok_valid, lengths, 0)
        need_lse = bool(call_opts.get("return_lse", return_lse))

        def call_prefix(sub_len: int):
            if sub_len == 0:
                if need_lse:
                    return guarded_output(
                        (
                            jnp.zeros(query.shape, jnp.float32),
                            jnp.full(query.shape[:2], -jnp.inf, jnp.float32),
                        ),
                        extra,
                    )
                return jnp.zeros(query.shape, jnp.bfloat16)
            sub_table = (
                page_table[:sub_len:query_block] if tail_align else page_table[:sub_len]
            )
            res = block_sparse_gqa_prefill(
                query[:sub_len],
                blocks[:sub_len],
                aligned_lengths[:sub_len],
                sub_table,
                cache,
                ratio=ratio,
                kv_heads=kv_heads,
                query_block=query_block,
                kv_tile=kv_tile,
                k_scale=k_scale,
                v_scale=v_scale,
                bf16_io=True,
                **call_opts,
            )
            res = guarded_output(res, extra)
            if sub_len == len(query):
                return res
            pad = len(query) - sub_len
            if need_lse:
                return (
                    jnp.pad(res[0], ((0, pad), (0, 0), (0, 0)), constant_values=0),
                    jnp.pad(res[1], ((0, pad), (0, 0)), constant_values=-jnp.inf),
                )
            return jnp.pad(res, ((0, pad), (0, 0), (0, 0)), constant_values=0)

        if active_prefix:
            nblocks = len(query) // query_block
            tiers = sorted(
                {
                    0,
                    (nblocks // 4) * query_block,
                    (nblocks // 2) * query_block,
                    len(query),
                }
            )
            if len(tiers) > 1:
                tier_idx = jnp.sum(starts[-1] > jnp.asarray(tiers[:-1], jnp.int32))
                return lax.switch(
                    tier_idx,
                    [functools.partial(lambda n, _: call_prefix(n), n) for n in tiers],
                    None,
                )
        return call_prefix(len(query))

    padded = ((real + query_block - 1) // query_block) * query_block
    offsets = jnp.concatenate((jnp.zeros((1,), jnp.int32), jnp.cumsum(padded)))
    # Each request starts on a query-block boundary, so a block never spans
    # two requests (the kernel shares one page-table row and one KV tile list
    # per block). In the worst case every request wastes query_block - 1 rows.
    worst_tokens = (
        (len(query) + (query_block - 1) * (len(starts) - 1) + query_block - 1)
        // query_block
        * query_block
    )
    # Usually the block-aligned layout still fits the step's own token
    # bucket: a single prefill chunk wastes < query_block rows, and empty
    # rows of the bucket absorb that. A few more blocks cover a few chunks.
    # Padding to the worst case would double an 8192-token step.
    bucket_tokens = (len(query) + query_block - 1) // query_block * query_block
    sizes = sorted(
        {
            min(bucket_tokens + extra * query_block, worst_tokens)
            for extra in (0, SPARE_QUERY_BLOCKS, worst_tokens)
        }
    )

    def run_with_padding(max_tokens, extra):
        req = sorted_search.searchsorted(
            starts[1:], jnp.arange(len(query)), side="right"
        )
        req = jnp.minimum(req, len(real) - 1)
        positions = jnp.arange(len(query)) - starts[req]
        valid = jnp.arange(len(query)) < starts[-1]
        slots = jnp.where(valid, offsets[req] + positions, max_tokens)

        dma = envs.VLLM_TPU_QSA_PREFILL_ALIGN_DMA
        if dma or envs.VLLM_TPU_QSA_PREFILL_ALIGN_GATHER:
            first, count = _aligned_block_sources(
                starts, offsets, real, len(query), query_block, max_tokens
            )

        def align(array, fill):
            shape = (max_tokens, *array.shape[1:])
            if dma and array.ndim >= 3:
                block_rows = jnp.arange(len(first), dtype=jnp.int32) * query_block
                return copy_row_segments(
                    array,
                    jnp.full(shape, fill, array.dtype),
                    first,
                    block_rows,
                    count,
                    max_length=query_block,
                )
            if dma:
                return align_row_blocks(
                    array, first, count, block=query_block, fill=fill
                )
            if envs.VLLM_TPU_QSA_PREFILL_ALIGN_GATHER:
                return _gather_aligned_blocks(array, first, count, query_block, fill)
            return jnp.full(shape, fill, array.dtype).at[slots].set(array, mode="drop")

        def align_table(table):
            if not dma:
                if tail_align:
                    b_src, b_fill = _tail_aligned_block_sources(
                        starts, offsets, real, len(query), max_tokens, query_block
                    )
                    return jnp.where(
                        b_fill[:, None],
                        jnp.take(
                            table,
                            jnp.minimum(b_src, max(table.shape[0] - 1, 0)),
                            axis=0,
                        ),
                        jnp.asarray(0, table.dtype),
                    )
                return align(table, 0)
            # The core reads one page-table row per query block, its first
            # (``_block_page_table`` in _block_sparse_gqa_prefill and
            # _prepare_metadata_bounded): give every row of a block that row,
            # 0 for an empty block. A core reading other rows must drop this.
            rows = table[jnp.clip(first, 0, len(table) - 1)]
            rows = jnp.where((count > 0)[:, None], rows, 0)
            shape = (len(first), query_block, table.shape[1])
            return jnp.broadcast_to(rows[:, None], shape).reshape(max_tokens, -1)

        back = jnp.minimum(slots, max_tokens - 1)

        def realign(rows):
            if dma and rows.ndim >= 3:
                # Each request's rows back to its tokens; the rest read row
                # max_tokens - 1, as ``back`` does.
                rest = jnp.broadcast_to(
                    rows[max_tokens - 1], (len(query), *rows.shape[1:])
                )
                count = jnp.minimum(real, max_tokens - offsets[:-1])
                count = jnp.clip(jnp.minimum(count, len(query) - starts[:-1]), 0)
                return copy_row_segments(
                    rows, rest, offsets[:-1], starts[:-1], count, max_length=len(query)
                )
            return rows[back]

        output = block_sparse_gqa_prefill(
            align(query, 0),
            align(blocks, -1),
            align(lengths, 0),
            align_table(page_table),
            cache,
            ratio=ratio,
            kv_heads=kv_heads,
            query_block=query_block,
            kv_tile=kv_tile,
            k_scale=k_scale,
            v_scale=v_scale,
            bf16_io=True,
            **{**offset, **extra},
        )
        output = guarded_output(output, extra)
        if extra.get("return_lse", return_lse):
            out, lse = realign(output[0]), realign(output[1])
            if mask_in_padding:
                # Tokens past the step's rows read the last aligned row, which
                # can be a real one: mask them here.
                out = jnp.where(live[:, None, None], out, 0)
                lse = jnp.where(live[:, None], lse, -jnp.inf)
            return out, lse
        return realign(output)

    live = ((lengths > 0) & tok_valid) if tail_mask else (lengths > 0)
    # VLLM_TPU_QSA_PREFILL_LIVE_MASK_PADDED: only the padded layouts mask
    # dead rows. In the aligned layout a row with length 0 sees no key, so the
    # kernel already gives it out 0 and lse -inf (bit-identical, one f32
    # [T, heads, D] select less per call).
    mask_in_padding = return_lse and _OPTIONS["VLLM_TPU_QSA_PREFILL_LIVE_MASK_PADDED"]

    # All lax.switch branches are traced. A statically unaligned total cannot
    # enter run_aligned, whose core rejects its shape before execution.
    def routed(extra):
        branches = [
            functools.partial(lambda n, _: run_with_padding(n, extra), n) for n in sizes
        ]
        route = jnp.sum(offsets[-1] > jnp.asarray(sizes[:-1], jnp.int32))
        if len(query) % query_block == 0:
            branches.insert(0, functools.partial(run_aligned, extra=extra))
            if tail_align:
                aligned_ok = (
                    (starts[0] == 0)
                    & (starts[-1] <= len(query))
                    & jnp.all(
                        (real == 0) | ((real > 0) & (starts[:-1] % query_block == 0))
                    )
                )
            else:
                aligned_ok = jnp.all(real % query_block == 0)
            route = jnp.where(aligned_ok, 0, route + 1)
        return (
            branches[0](None)
            if len(branches) == 1
            else lax.switch(route, branches, None)
        )

    if _KEY_NORM_BOUND is not None and bound_kernel_eligible(
        ratio=ratio,
        query_block=query_block,
        query_tile=query_tile,
        kv_tile=kv_tile,
        dcp=dcp is not None,
        cache_dtype=cache.dtype,
    ):
        # This layer's bound when the QSA step registered one in this trace
        # (``trace_key_norm_bound``), else the process-wide target bound.
        bound = layer_key_norm_bound()
        # VLLM_TPU_QSA_PREFILL_BOUND_STAB (see BOUND_STAB_*): the
        # bound-stabilized kernel on both prefill routes (DCP and replicated),
        # always with lse for the guard. The call re-runs with the online
        # softmax when any row's mass leaves the full-precision range (log
        # mass under BOUND_STAB_GUARD or over BOUND_STAB_GUARD_HIGH, or not
        # finite), or a row with a visible key got none.
        out_b, lse = routed(
            {"bound_stab": True, "return_lse": True, "key_norm_bound": bound}
        )
        stab = bound_stabilizer(query, k_scale=k_scale, bound=bound)
        live_rows = live[:, None]
        if dcp is not None:
            interleave = dcp[2] if len(dcp) > 2 and dcp[2] else cache.shape[1]
            group = jnp.where(blocks >= 0, blocks, 0)
            visible = (blocks >= 0) & (
                (group * ratio // interleave) % dcp[1] == dcp[0][0]
            )
        else:
            visible = blocks >= 0
        has_key = live_rows & jnp.any(visible, axis=1)[:, None]
        # A row runs with stabilizer stab or 0 (BOUND_STAB_ZERO_LIMIT): the
        # low guard takes the larger.
        low = (
            live_rows
            & jnp.isfinite(lse)
            & (lse - jnp.maximum(stab, 0) < BOUND_STAB_GUARD)
        )
        lost = has_key & jnp.isneginf(lse)
        # A layer whose keys exceed the bound (not one that noted it) can only
        # push probabilities up: e^65 x 448 x 37888 < FP32 max, so rows under
        # the high guard cannot have overflowed; rows above it re-run.
        high = live_rows & (
            jnp.isnan(lse) | jnp.isposinf(lse) | (lse - stab > BOUND_STAB_GUARD_HIGH)
        )
        rerun = jnp.any(low | lost | high)
        # Without return_lse out_b is already bf16(out) (guarded_output), the
        # values the kernel writes without lse.
        output = (out_b, lse) if return_lse else out_b
        output = lax.cond(rerun, lambda o: routed({}), lambda o: o, output)
    else:
        output = routed({})
    if mask_in_padding:
        out, lse = output
        return out, lse, cache
    if return_lse:
        out, lse = output
        return (
            jnp.where(live[:, None, None], out, 0),
            jnp.where(live[:, None], lse, -jnp.inf),
            cache,
        )
    output = bf16(
        bf16(output).astype(jnp.float32)
        * bf16(jax.nn.sigmoid(gate.astype(jnp.float32))).astype(jnp.float32)
    )
    return jnp.where(live[:, None, None], output, 0), cache


@functools.partial(
    jax.jit,
    static_argnames=(
        "ratio",
        "query_block",
        "kv_tile",
        "physical_page_size",
        "batch_size",
    ),
)
def _prepare_metadata_bounded(
    blocks,
    lengths,
    page_table,
    *,
    ratio=4,
    query_block=256,
    kv_tile=256,
    physical_page_size=1664,
    batch_size=1,
):
    tokens = blocks.shape[0]
    assert tokens % query_block == 0
    groups = page_table.shape[1] * physical_page_size // ratio
    num_kv_tiles = (groups * ratio + kv_tile - 1) // kv_tile
    words_per_tile = kv_tile // (ratio * 32)
    words = ((num_kv_tiles * words_per_tile + 127) // 128) * 128
    paired_pages = (
        kv_tile in PAIRED_KV_TILES and physical_page_size % 128 == 0 and ratio == 4
    )
    native_query_width = ((query_block + 127) // 128) * 128
    nblocks = tokens // query_block

    def one(inputs):
        selected_blocks, live_lengths = inputs
        tail = live_lengths // ratio
        selected = jnp.concatenate((selected_blocks, tail[:, None]), axis=1)
        sel_valid = (selected_blocks >= 0) & (selected_blocks < groups)
        if (
            envs.VLLM_TPU_QSA_PREFILL_TAIL_ALIGN
            or envs.VLLM_TPU_QSA_PREFILL_ACTIVE_PREFIX
        ):
            sel_valid = sel_valid & (live_lengths > 0)[:, None]
        valid = jnp.concatenate(
            (
                sel_valid,
                ((live_lengths > 0) & (live_lengths % ratio != 0) & (tail < groups))[
                    :, None
                ],
            ),
            axis=1,
        )
        invalid = words + jnp.arange(blocks.shape[1] + 1, dtype=jnp.int32)
        indices = jnp.where(valid, selected // 32, invalid[None, :])
        weights = jnp.where(valid, jnp.int32(1) << (selected % 32), 0)
        bits = jax.vmap(
            lambda row, weight: jnp.zeros((words,), jnp.int32)
            .at[row]
            .add(weight, mode="drop")
        )(indices, weights)
        if paired_pages:
            active = jnp.any(
                bits[:, : words_per_tile * num_kv_tiles].reshape(
                    query_block, num_kv_tiles, words_per_tile
                )
                != 0,
                axis=(0, 2),
            )
        else:
            active = jnp.any(bits[:, :num_kv_tiles] != 0, axis=0)
        native_bits = jnp.pad(bits.T, ((0, 0), (0, native_query_width - query_block)))
        tiles = _compact_active(active)
        count = jnp.sum(active, dtype=jnp.int32)
        return tiles, count, native_bits

    active_tiles, active_counts, native_bits = lax.map(
        one,
        (
            blocks.reshape(nblocks, query_block, -1),
            lengths.reshape(nblocks, query_block),
        ),
        batch_size=batch_size,
    )
    table = _block_page_table(page_table, nblocks, query_block)
    return table, active_tiles, active_counts, native_bits
