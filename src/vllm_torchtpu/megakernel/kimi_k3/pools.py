# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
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
"""vLLM's unified pools as the K3 programs see them (P/D over the Raiden KV
connector).

Each ``KVCacheTensor`` is one raw pool of ``layout.cache_layout()`` blocks,
shared by one MLA layer and three KDA layers: MLA latent pages and, in a KDA
group's state block, the layer's state (rows 0-76 recurrent, 77-80 conv taps)
and the draft-ring rows (81-115), heads in vLLM TP-rank order. Kimi-K3.1 packs
each pool's third KDA state into its partners' blocks (:func:`kda_state_segments`)
and keeps the draft ring in memory of their block ids that no layer uses
(:func:`ring_sites`). The prefill
program writes them; the decoder reads the latent pages in place and imports a
request's KDA state (into its private slot) and draft ring (:class:`KdaImporter`),
writing the state back at the block boundaries of a recompute.
"""

from __future__ import annotations

import dataclasses
import functools
import os
import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import torch
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from jax.sharding import Mesh
from jax.sharding import PartitionSpec as P

from vllm_torchtpu.kernels import typed_ldst
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.megakernel.kimi_k3.kernels.dsa_cache import index_block_shape
from vllm_torchtpu.megakernel.kimi_k3.layout import (  # noqa: F401
    CONV_HEAD_ROWS,
    CONV_TAPS,
    HEAD_DIM,
    KDA_HEADS,
    LAYOUT,
    RING_POOL_LAYER,
    RING_POOL_PAGES,
    STAGE_SPLIT,
    cache_layout,
    ring_pool_pages,
    ring_pool_rows,
    ring_pool_slots,
)
from vllm_torchtpu.megakernel.kimi_k3.program import TP_SIZE

logger = init_logger(__name__)

MESH_AXIS = "tp"
MLA_LAYERS = len(LAYOUT.attention_layers)
KDA_LAYERS = len(LAYOUT.state_layers)
SSM_ROWS = LAYOUT.region("recurrent").rows
CONV_ROWS = LAYOUT.region("conv").rows
DRAFT_ROW0 = LAYOUT.region("draft").first_row
DRAFT_ROWS = LAYOUT.region("draft").rows
_MLA_INDEX = {layer: m for m, layer in enumerate(LAYOUT.attention_layers)}
_KDA_INDEX = {layer: k for k, layer in enumerate(LAYOUT.state_layers)}
_LAYER_RE = re.compile(r"\.layers\.(\d+)\.")


def layer_index(name: str) -> int:
    match = _LAYER_RE.search(name)
    if match is None:
        raise ValueError(f"cannot find a layer index in module name {name!r}")
    return int(match.group(1))


def mla_state_index(layer: int) -> int:
    """Position of model layer ``layer`` on the kernel's MLA axis."""
    return _MLA_INDEX[layer]


def kda_state_index(layer: int) -> int:
    """Position of model layer ``layer`` on the kernel's KDA axis."""
    return _KDA_INDEX[layer]


def group_slots(num_slots: int, groups: int) -> int:
    """A rank's KDA slots per held head shard: under attention DP each group
    allocates its own share ``n - 1`` of the ``num_slots - 1`` request slots
    (group ``g``: slots ``g (n - 1) + 1 .. (g + 1) (n - 1)``), which its ranks
    hold at bank entries ``1 .. n - 1``, after the null slot 0."""
    return -(-(num_slots - 1) // groups) + 1


class SlotMap:
    """Host-side request-id -> private KDA slot allocation; slot 0 is the null
    slot. Under attention DP a request's slot is in its group's share
    (:func:`group_slots`)."""

    def __init__(self, num_slots: int, groups: int = 1) -> None:
        share = group_slots(num_slots, groups) - 1
        self._free = [
            list(range(min((g + 1) * share, num_slots - 1), g * share, -1))
            for g in range(groups)
        ]
        self._share = share
        self._slots: dict[str, int] = {}

    def __contains__(self, req_id: str) -> bool:
        return req_id in self._slots

    def group(self, req_id: str) -> int | None:
        slot = self._slots.get(req_id)
        return None if slot is None else (slot - 1) // self._share

    def allocate(self, req_id: str, group: int = 0) -> int:
        if req_id in self._slots:
            return self._slots[req_id]
        if not self._free[group]:
            raise RuntimeError(
                "K3 decode: no free KDA slot (more live requests than --max-num-seqs?)"
            )
        slot = self._free[group].pop()
        self._slots[req_id] = slot
        return slot

    def release(self, req_ids) -> None:
        for req_id in req_ids:
            slot = self._slots.pop(req_id, None)
            if slot is not None:
                self._free[(slot - 1) // self._share].append(slot)


def _raw_tensor(kv_cache: Any) -> torch.Tensor:
    if isinstance(kv_cache, (list, tuple)):
        if len(kv_cache) != 1:
            raise ValueError("expected a single raw pool per layer")
        return kv_cache[0]
    return kv_cache


def is_mla_layer(layer: int) -> bool:
    """K3's full-attention (MLA) layers: every fourth, and the last."""
    return layer in _MLA_INDEX


# vLLM numbers a speculator's layers after the target's: the MLA DSpark
# draft's latent layers are 93.. (MLA pools of the target's MLA group).
DRAFT_LAYER0 = MLA_LAYERS + KDA_LAYERS


def draft_raw_pools(caches: Mapping[str, Any]) -> list[torch.Tensor]:
    """The MLA DSpark draft layers' pools (layers ``DRAFT_LAYER0`` on, in
    order), or none."""
    layers = sorted(
        (layer_index(name), cache)
        for name, cache in caches.items()
        if layer_index(name) >= DRAFT_LAYER0
    )
    return [_raw_tensor(cache) for _, cache in layers]


# Kimi-K3.1's index-key cache: one block-major tensor bound under every MLA
# layer's index-cache name (as a unified pool is under its four layers).
INDEX_CACHE = ".self_attn.indexer.k_cache"


def index_raw_cache(caches: Mapping[str, Any]) -> torch.Tensor | None:
    """The index-key cache ``[blocks, 24, tokens + 32, 128]`` (block ``b``'s
    page of kernel MLA layer ``m`` at ``[b, m]``), or None (Kimi-K3)."""
    found = {
        mla_state_index(layer_index(name)): _raw_tensor(cache)
        for name, cache in caches.items()
        if name.endswith(INDEX_CACHE)
    }
    if not found:
        return None
    # One object, not just one storage: the decoder adopts each step's cache
    # into it in place (set_), which other views of the storage would miss.
    tensors = {id(tensor): tensor for tensor in found.values()}
    if len(found) != MLA_LAYERS or len(tensors) != 1:
        raise RuntimeError(
            f"expected one index-key cache under all {MLA_LAYERS} MLA layers, "
            f"found {len(found)} layers over {len(tensors)} tensors"
        )
    (tensor,) = tensors.values()
    if tensor.dim() != 4 or tensor.shape[1] != MLA_LAYERS:
        raise RuntimeError(
            f"the index-key cache must be [blocks, {MLA_LAYERS}, rows, 128], "
            f"not {tuple(tensor.shape)}"
        )
    return tensor


def index_cache_names(names: Iterable[str]) -> list[str]:
    """The index-key cache names among ``names``, by layer."""
    return sorted((n for n in names if n.endswith(INDEX_CACHE)), key=layer_index)


def index_cache_rows(block_size: int, kv_cache_dtype: str) -> int:
    """Rows of one MLA layer's index page in a ``block_size``-token block:
    the decoder's page (its tokens then 32 scale rows) for each decode page
    the block holds -- one on the decoder, ``STAGE_SPLIT`` on a prefill stage."""
    page = cache_layout(kv_cache_dtype).tokens_per_block
    if block_size not in (page, STAGE_SPLIT * page):
        raise ValueError(
            f"index pages fill {page}- or {STAGE_SPLIT * page}-token blocks, "
            f"not {block_size}"
        )
    return block_size // page * index_block_shape(page)[0]


def allocate_index_cache(
    num_blocks: int,
    names: Sequence[str],
    block_size: int,
    kv_cache_dtype: str,
    device: Any,
) -> dict[str, torch.Tensor]:
    """One zeroed ``[num_blocks, len(names), rows, 128]`` uint8 index-key
    cache under every name (layer slot = the name's order by layer)."""
    ordered = index_cache_names(names)
    rows = index_cache_rows(block_size, kv_cache_dtype)
    tensor = torch.zeros(
        (num_blocks, len(ordered), rows, 128), dtype=torch.uint8, device=device
    )
    return {name: tensor for name in ordered}


def index_block_budget(
    available_bytes: int,
    block_bytes: int,
    layers: int,
    block_size: int,
    kv_cache_dtype: str,
) -> int:
    """Blocks that fit ``available_bytes`` when a block takes ``block_bytes``
    of unified pages and the index pages of ``layers`` MLA layers."""
    index_bytes = index_cache_rows(block_size, kv_cache_dtype) * 128
    return int(available_bytes) // (int(block_bytes) + layers * index_bytes)


def stage_index_cache(
    caches: Mapping[str, Any], mla_layers: Sequence[int]
) -> torch.Tensor | None:
    """A prefill stage's index-key cache ``[blocks, len(mla_layers), rows,
    128]`` (slot ``j``: the stage's ``j``-th MLA layer), or None (Kimi-K3)."""
    held = set(mla_layers)
    found = {
        layer_index(name): _raw_tensor(cache)
        for name, cache in caches.items()
        if name.endswith(INDEX_CACHE) and layer_index(name) in held
    }
    if not found:
        return None
    # One object, as index_raw_cache: the stage adopts its copies with set_.
    tensors = {id(tensor): tensor for tensor in found.values()}
    if len(found) != len(held) or len(tensors) != 1:
        raise RuntimeError(
            f"expected one index-key cache under the stage's {len(held)} MLA "
            f"layers, found {len(found)} layers over {len(tensors)} tensors"
        )
    (tensor,) = tensors.values()
    if tensor.dim() != 4 or tensor.shape[1] != len(held):
        raise RuntimeError(
            f"the stage's index-key cache must be [blocks, {len(held)}, rows, "
            f"128], not {tuple(tensor.shape)}"
        )
    return tensor


def bind_raw_pools(
    caches: Mapping[str, Any],
    kv_cache_dtype: str | None = None,
) -> tuple[
    list[torch.Tensor],
    list[int],
    list[int],
    list[str],
    list[str],
    tuple[tuple[StateSegment, ...], ...],
]:
    """vLLM's unified-pool tensors (``caches``: layer name -> KV cache
    tensor) and which one each layer lives in.

    Returns ``(raw_pools, mla_raw, kda_raw, mla_layer_names,
    kda_layer_names, kda_segments)``: the distinct pools, the pool index of
    kernel MLA layer ``m`` and of each KDA layer with a KV cache group (all 69,
    or with packed KDA states the layers that hold blocks), the layers' names
    in kernel order, and where each of the 69 KDA states is
    (:func:`kda_state_segments`).
    """
    raw_pools: list[torch.Tensor] = []
    index_of_ptr: dict[int, int] = {}

    def index_of(tensor: torch.Tensor) -> int:
        key = tensor.data_ptr()
        if key not in index_of_ptr:
            index_of_ptr[key] = len(raw_pools)
            raw_pools.append(tensor)
        return index_of_ptr[key]

    layers = sorted(
        (layer_index(name), name, cache)
        for name, cache in caches.items()
        # draft layers: draft_raw_pools; index keys: index_raw_cache
        if layer_index(name) < DRAFT_LAYER0 and not name.endswith(INDEX_CACHE)
    )
    mla = [(layer, name, cache) for layer, name, cache in layers if is_mla_layer(layer)]
    kda = [
        (layer, name, cache) for layer, name, cache in layers if not is_mla_layer(layer)
    ]
    if len(mla) != MLA_LAYERS:
        raise RuntimeError(f"expected {MLA_LAYERS} MLA layers, found {len(mla)}")
    mla_raw, mla_names = [0] * MLA_LAYERS, [""] * MLA_LAYERS
    for layer, name, cache in mla:
        mla_raw[mla_state_index(layer)] = index_of(_raw_tensor(cache))
        mla_names[mla_state_index(layer)] = name
    kda_raw = [index_of(_raw_tensor(cache)) for _, _, cache in kda]
    kda_names = [name for _, name, _ in kda]
    kda_segments = kda_state_segments(
        LAYOUT.state_layers,
        [(layer, raw) for (layer, _, _), raw in zip(kda, kda_raw, strict=True)],
    )
    if len({tuple(t.shape) for t in raw_pools}) != 1:
        raise NotImplementedError(
            f"the unified pools differ in shape: {[tuple(t.shape) for t in raw_pools]}"
        )
    cache_layout(kv_cache_dtype or str(raw_pools[0].dtype)).check(raw_pools)
    return raw_pools, mla_raw, kda_raw, mla_names, kda_names, kda_segments


def tp_rank_permutation(tp_rank: int, position: int) -> list[tuple[int, int]] | None:
    """``(source, destination)`` mesh positions that bring the KDA head shard
    of TP rank ``q`` -- what the KV connector ships between devices of equal
    TP rank -- to mesh position ``q``, whose kernel rank owns those heads;
    None when the two orders coincide. A prefill writing the pool uses the
    inverse (each pair swapped). A collective over the default process group
    (one process per device)."""
    import torch

    gathered: list[Any] = [None] * torch.distributed.get_world_size()
    torch.distributed.all_gather_object(gathered, (int(tp_rank), int(position)))
    position_of_tp = {int(t): int(p) for t, p in gathered}
    if (
        sorted(position_of_tp) != list(range(TP_SIZE))
        or len(set(position_of_tp.values())) != TP_SIZE
    ):
        raise RuntimeError(
            f"K3 kernels: cannot map TP ranks onto the kernel mesh: {position_of_tp}"
        )
    perm = [(position_of_tp[q], q) for q in range(TP_SIZE)]
    return None if all(src == dst for src, dst in perm) else perm


def kda_blocks_at_length(
    block_tables: Sequence[np.ndarray],
    kda_groups: Sequence[tuple[int, int]],
    seq_len: int,
) -> np.ndarray:
    """Per KDA layer (``kda_groups``: its KV cache group and block size), the
    state block of a request ``seq_len`` tokens long: the block holding
    position ``seq_len - 1``, as vLLM's metadata builders pick the block a
    step writes; the null block for an empty request. int32, one per KDA layer
    with a KV cache group."""
    if seq_len <= 0:
        return np.zeros(len(kda_groups), np.int32)
    return np.array(
        [
            block_tables[g][
                min(max((seq_len - 1) // size, 0), len(block_tables[g]) - 1)
            ]
            for g, size in kda_groups
        ],
        np.int32,
    )


# The packed rows start at a multiple of 4 past a state's rows: the region
# kernels move an unaligned row range in chunks of gcd(first row, rows) rows.
PACKED_ROW0 = 84
PACKED_FIRST_ROWS = LAYOUT.block_shape[0] - PACKED_ROW0


def is_packed_kda_layer(layer: int) -> bool:
    """Whether KDA layer ``layer`` is its pool's third. Kimi-K3.1 gives it no
    KV cache group: its state lives in rows ``PACKED_ROW0`` on of the blocks of
    its two pool partners (KDA layers ``3p`` and ``3p + 1``)."""
    return kda_state_index(layer) % 3 == 2


@dataclasses.dataclass(frozen=True)
class StateSegment:
    """Rows ``state_row .. state_row + rows - 1`` of a KDA layer's state
    (recurrent then conv rows) at rows ``pool_row`` on of the state block of
    held layer ``column`` in pool ``raw``."""

    column: int
    raw: int
    pool_row: int
    state_row: int
    rows: int


def kda_state_segments(
    kda_layers: Sequence[int], held: Sequence[tuple[int, int]]
) -> tuple[tuple[StateSegment, ...], ...]:
    """Per KDA layer of ``kda_layers``, where its state is. ``held`` lists the
    layers with a KV cache group, ``(layer, pool)``, in block-column order:
    all of ``kda_layers``, or with packed states all but each pool's third. A
    packed layer splits across its partners' free rows: recurrent rows
    ``0 .. PACKED_FIRST_ROWS - 1`` in the first's, the conv taps then the rest
    of the recurrent rows in the second's."""
    held_layers = [layer for layer, _ in held]
    packed = [layer for layer in kda_layers if not is_packed_kda_layer(layer)]
    if held_layers not in (list(kda_layers), packed):
        raise RuntimeError(
            f"KDA layers with a KV cache: {held_layers}; expected all of "
            f"{list(kda_layers)} or, with packed states, {packed}"
        )
    column = {layer: (c, raw) for c, (layer, raw) in enumerate(held)}
    state_rows = SSM_ROWS + CONV_ROWS
    second = SSM_ROWS - PACKED_FIRST_ROWS
    segments: list[tuple[StateSegment, ...]] = []
    for layer in kda_layers:
        if layer in column:
            c, raw = column[layer]
            segments.append((StateSegment(c, raw, 0, 0, state_rows),))
            continue
        base = kda_state_index(layer) - 2
        (ca, raw_a), (cb, raw_b) = (
            column[LAYOUT.state_layers[base]],
            column[LAYOUT.state_layers[base + 1]],
        )
        segments.append(
            (
                StateSegment(ca, raw_a, PACKED_ROW0, 0, PACKED_FIRST_ROWS),
                StateSegment(
                    cb, raw_b, PACKED_ROW0 + CONV_ROWS, PACKED_FIRST_ROWS, second
                ),
                StateSegment(cb, raw_b, PACKED_ROW0, SSM_ROWS, CONV_ROWS),
            )
        )
    return tuple(segments)


def state_pieces(
    segments: Sequence[StateSegment], first: int, rows: int
) -> list[tuple[StateSegment, int, int]]:
    """``(segment, pool row, rows)`` covering state rows ``first .. first +
    rows - 1`` in order."""
    pieces = []
    for segment in segments:
        lo = max(first, segment.state_row)
        hi = min(first + rows, segment.state_row + segment.rows)
        if lo < hi:
            pieces.append((segment, segment.pool_row + lo - segment.state_row, hi - lo))
    return pieces


def gather_state(
    raws: Sequence[Any],
    segments: Sequence[StateSegment],
    ids_of: Callable[[int], Any],
    first: int,
    rows: int,
    **kwargs: Any,
) -> Any:
    """State rows ``first .. first + rows - 1`` of a KDA layer (``segments``)
    through ``pool_adapters.gather_region``; ``ids_of(column)``: the decode
    block ids of that held layer's blocks."""
    from vllm_torchtpu.kernels import pool_adapters

    parts = [
        pool_adapters.gather_region(
            raws[segment.raw], ids_of(segment.column), tok0=row, ntok=n, **kwargs
        )
        for segment, row, n in state_pieces(segments, first, rows)
    ]
    return parts[0] if len(parts) == 1 else jnp.concatenate(parts, axis=1)


def scatter_state(
    raws: list,
    segments: Sequence[StateSegment],
    ids_of: Callable[[int], Any],
    values: Any,
    first: int,
    rows: int,
    **kwargs: Any,
) -> None:
    """Writes ``values`` (``[n, k]``: ``gather_state`` 's values for the same
    rows flattened per block, the end padding optional) into ``raws`` in place
    of state rows ``first .. first + rows - 1``."""
    from vllm_torchtpu.kernels import pool_adapters

    pieces = []
    for segment, row, n in state_pieces(segments, first, rows):
        ids = ids_of(segment.column)
        shape = jax.eval_shape(
            lambda raw=raws[segment.raw], ids=ids, row=row, n=n: (
                pool_adapters.gather_region(raw, ids, tok0=row, ntok=n, **kwargs)
            )
        ).shape
        pieces.append((segment, ids, row, n, shape, int(np.prod(shape[1:]))))
    values = jnp.pad(
        values, ((0, 0), (0, sum(piece[-1] for piece in pieces) - values.shape[1]))
    )
    at = 0
    for segment, ids, row, n, shape, size in pieces:
        raws[segment.raw] = pool_adapters.scatter_region(
            raws[segment.raw],
            values[:, at : at + size].reshape(shape),
            ids,
            tok0=row,
            ntok=n,
        )
        at += size


def read_kda_state(
    raws: Sequence[Any], segments: Sequence[StateSegment], ids_of: Callable[[int], Any]
) -> tuple[Any, Any]:
    """(inside an op) A KDA layer's state (``segments``) per block:
    ``(recurrent, taps)``, ``[n, k]`` float32 recurrent rows ``HEAD_DIM`` lanes
    wide and ``[n, k]`` bfloat16 conv taps, each followed by padding."""
    recurrent = gather_state(
        raws,
        segments,
        ids_of,
        0,
        SSM_ROWS,
        out_dtype=jnp.float32,
        out_lanes=HEAD_DIM,
    )
    taps = gather_state(
        raws, segments, ids_of, SSM_ROWS, CONV_ROWS, out_dtype=jnp.bfloat16
    )
    return recurrent.reshape(recurrent.shape[0], -1), taps.reshape(taps.shape[0], -1)


def write_kda_state(
    raws: list,
    segments: Sequence[StateSegment],
    ids_of: Callable[[int], Any],
    recurrent: Any,
    taps: Any,
) -> None:
    """(inside an op) Writes a KDA layer's state (``read_kda_state`` 's
    ``recurrent`` and ``taps``, the padding optional) into ``raws``."""
    scatter_state(
        raws,
        segments,
        ids_of,
        recurrent,
        0,
        SSM_ROWS,
        out_dtype=jnp.float32,
        out_lanes=HEAD_DIM,
    )
    scatter_state(
        raws, segments, ids_of, taps, SSM_ROWS, CONV_ROWS, out_dtype=jnp.bfloat16
    )


def join_fused() -> bool:
    """``K3_JOIN_FUSED=1``: a request's import reads its states in one kernel
    (:func:`read_kda_states`) and, with a DSpark ring, is one op
    (:meth:`KdaImporter.import_join`)."""
    return os.environ.get("K3_JOIN_FUSED", "") not in ("", "0")


# Layers whose state reads are in flight at once in read_kda_states.
STATE_READ_SLOTS = 4


def _states_kernel(ids_ref, *refs, plan, first_columns, num_raw, lane_split):
    """read_kda_states' kernel: layer ``l``'s rows DMA'd into VMEM slot ``l %
    STATE_READ_SLOTS`` while earlier layers are converted and written out."""
    raws = refs[:num_raw]
    rec_hbm, tap_hbm, rec_src, tap_src, rec_buf, tap_buf, in_sems, out_sems = refs[
        num_raw:
    ]
    layers, slots = len(plan), STATE_READ_SLOTS

    def reads(layer):
        slot, srcs = layer % slots, (rec_src, tap_src)
        return [
            pltpu.make_async_copy(
                raws[raw].at[ids_ref[column], pl.ds(pool_row, rows)],
                srcs[kind].at[slot, pl.ds(row, rows)],
                in_sems.at[slot, i],
            )
            for i, (kind, raw, column, pool_row, row, rows) in enumerate(plan[layer])
        ]

    def writes(layer):
        slot = layer % slots
        return [
            pltpu.make_async_copy(
                rec_buf.at[slot], rec_hbm.at[layer], out_sems.at[slot, 0]
            ),
            pltpu.make_async_copy(
                tap_buf.at[slot], tap_hbm.at[layer], out_sems.at[slot, 1]
            ),
        ]

    for layer in range(min(slots, layers)):
        for copy in reads(layer):
            copy.start()
    for layer in range(layers):
        slot = layer % slots
        for copy in reads(layer):
            copy.wait()
        if layer >= slots:
            for copy in writes(layer - slots):
                copy.wait()
        # Block 0 is padding, not a stored state (KdaImporter._read_layers).
        stored = ids_ref[first_columns[layer]] != 0
        rec = typed_ldst.load_typed(
            rec_src.at[slot], view_dtype=jnp.float32, lane_split=lane_split
        )[: rec_buf.shape[1]]
        rec_buf[slot] = jnp.where(stored, rec, jnp.zeros_like(rec))
        taps = typed_ldst.load_typed(tap_src.at[slot], view_dtype=jnp.bfloat16)
        tap_buf[slot] = jnp.where(stored, taps, jnp.zeros_like(taps))
        for copy in writes(layer):
            copy.start()
        if layer + slots < layers:
            for copy in reads(layer + slots):
                copy.start()
    for layer in range(max(layers - slots, 0), layers):
        for copy in writes(layer):
            copy.wait()


def read_kda_states(
    raws: Sequence[Any], kda_segments: Sequence[Sequence[StateSegment]], ids: Any
) -> tuple[Any, Any]:
    """(inside an op) Every KDA layer's state in one kernel: ``(taps [layers,
    8, lanes] bfloat16, recurrent [layers, KDA_HEADS * HEAD_DIM, HEAD_DIM]
    float32)``, :func:`read_kda_state` 's bytes (zero for a null first block);
    ``ids``: int32, one block id per held column first."""
    plan = []
    for segments in kda_segments:
        pieces = []
        for kind, first, rows in ((0, 0, SSM_ROWS), (1, SSM_ROWS, CONV_ROWS)):
            row = 0
            for segment, pool_row, n in state_pieces(segments, first, rows):
                pieces.append((kind, segment.raw, segment.column, pool_row, row, n))
                row += n
        plan.append(tuple(pieces))
    payload, lanes = tuple(raws[0].shape[2:]), raws[0].shape[-1]
    layers, slots = len(plan), STATE_READ_SLOTS
    return pl.pallas_call(
        functools.partial(
            _states_kernel,
            plan=tuple(plan),
            first_columns=tuple(segments[0].column for segments in kda_segments),
            num_raw=len(raws),
            lane_split=lanes // HEAD_DIM,
        ),
        out_shape=(
            jax.ShapeDtypeStruct((layers, KDA_HEADS * HEAD_DIM, HEAD_DIM), jnp.float32),
            jax.ShapeDtypeStruct((layers, 2 * CONV_ROWS, lanes), jnp.bfloat16),
        ),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            in_specs=[pl.BlockSpec(memory_space=pltpu.HBM)] * len(raws),
            out_specs=(pl.BlockSpec(memory_space=pltpu.HBM),) * 2,
            scratch_shapes=[
                pltpu.VMEM((slots, SSM_ROWS, *payload), raws[0].dtype),
                pltpu.VMEM((slots, CONV_ROWS, *payload), raws[0].dtype),
                pltpu.VMEM((slots, KDA_HEADS * HEAD_DIM, HEAD_DIM), jnp.float32),
                pltpu.VMEM((slots, 2 * CONV_ROWS, lanes), jnp.bfloat16),
                pltpu.SemaphoreType.DMA((slots, max(map(len, plan)))),
                pltpu.SemaphoreType.DMA((slots, 2)),
            ],
        ),
    )(ids, *raws)


def kda_blocks_at_column(
    block_tables: Sequence[np.ndarray],
    kda_groups: Sequence[tuple[int, int]],
    column: int,
) -> np.ndarray:
    """Per KDA layer, the block in column ``column`` of its group's table. In
    vLLM's hybrid ``align`` mode column ``p`` holds the state after ``(p + 1)
    * block_size`` tokens -- where a prefix-cache hit of ``C`` tokens left it
    (column ``C // block_size - 1``). int32, one per KDA layer with a KV cache
    group."""
    return np.array([block_tables[g][column] for g, _ in kda_groups], np.int32)


INDEX_ROW_BYTES = 128
RING_ROW_INDEX_ROWS = 4 * LAYOUT.block_shape[-1] // INDEX_ROW_BYTES  # per pool row
# With packed KDA states the ring leaves the draft rows for memory of the two
# KDA block ids of a checkpoint that no layer uses (the last pipeline stage's):
# the block of the last pool, whose only layer (MLA layer 92) takes MLA block
# ids, and the index-key pages of MLA layers 75-91. A pool block keeps its
# last row out: the KV transfer moves a strict part of a stacked state block.
RING_POOL_ROWS = LAYOUT.block_shape[0] - 1
RING_INDEX_SLOTS = tuple(range(MLA_LAYERS - 6, MLA_LAYERS - 1))


def ring_index_rows(index_page_rows: int) -> int:
    """Rows of an ``index_page_rows``-row index-key page that hold the ring:
    whole ring rows (pool rows) from the page's start."""
    return index_page_rows // RING_ROW_INDEX_ROWS * RING_ROW_INDEX_ROWS


def ring_pool_raw(mla_raw: Sequence[int], kda_raw: Sequence[int]) -> int:
    """The raw pool of the last MLA layer, which must hold no KDA layer."""
    raw = mla_raw[-1]
    if raw in kda_raw:
        raise RuntimeError(
            f"the pool of MLA layer {RING_POOL_LAYER} holds KDA layers; it cannot "
            "carry the DSpark ring"
        )
    return raw


@dataclasses.dataclass(frozen=True)
class RingSite:
    """Packed ring rows ``ring_row .. ring_row + rows - 1`` (a rank's half,
    ``kernels.dspark.pack_ring`` as pool rows) in the block of block column
    ``column``: rows ``first`` on of raw pool ``raw``, or with ``raw`` None the
    index-key page of MLA slot ``first``."""

    column: int
    raw: int | None
    first: int
    ring_row: int
    rows: int


def ring_sites(
    kda_raw: Sequence[int],
    column_groups: Sequence[int],
    packed: bool,
    last_raw: int,
    slots: Sequence[int],
    index_page_rows: int,
    dspark: Any,
    c: Any,
    pool_slots: int = 0,
) -> tuple[RingSite, ...]:
    """Where a request's DSpark ring (draft config ``c``) is. Unpacked KDA
    states: the draft rows of the blocks of the last ``RING_STATE_LAYERS``
    block columns (``kda_raw``: their pools); with ``pool_slots`` (a PP8
    prefill's last stage and the decodes it feeds, :func:`ring_pool_slots`)
    the first that many slots are in pool ``last_raw`` instead, rows
    ``DRAFT_ROWS * i`` on of the block of the first held ring column ``g``
    (:func:`ring_pool_pages`). Packed: block columns 0 and 1
    (``column_groups``: each column's KV cache group) give rows 0 ..
    ``RING_POOL_ROWS - 1`` of pool ``last_raw``'s block, then the ring rows of
    the index-key pages (``index_page_rows`` rows) of MLA slots ``slots``.
    Raises unless the sites hold the rows a reader uses."""
    if not packed:
        held = dspark.RING_STATE_LAYERS - pool_slots
        first = len(kda_raw) - held
        sites = []
        if pool_slots:
            ring_pool_raw([last_raw], kda_raw)
            for g, page_slots in enumerate(ring_pool_pages(pool_slots)):
                sites += [
                    RingSite(
                        first + g, last_raw, i * DRAFT_ROWS, j * DRAFT_ROWS, DRAFT_ROWS
                    )
                    for i, j in enumerate(page_slots)
                ]
        sites += [
            RingSite(
                first + j,
                kda_raw[first + j],
                DRAFT_ROW0,
                (pool_slots + j) * DRAFT_ROWS,
                DRAFT_ROWS,
            )
            for j in range(held)
        ]
        sites.sort(key=lambda site: site.ring_row)
    else:
        if pool_slots:
            raise NotImplementedError("packed KDA states keep no ring pool slots")
        if column_groups[0] == column_groups[1] or last_raw in kda_raw:
            raise NotImplementedError(
                "packed KDA states keep the DSpark ring at the block ids of two KV "
                f"cache groups in a pool without KDA layers, not groups "
                f"{list(column_groups[:2])} in pool {last_raw}"
            )
        per_page = index_page_rows // RING_ROW_INDEX_ROWS
        sites = [
            RingSite(column, last_raw, 0, column * RING_POOL_ROWS, RING_POOL_ROWS)
            for column in (0, 1)
        ]
        for column in (0, 1):
            for slot in slots:
                row = sites[-1].ring_row + sites[-1].rows
                sites.append(RingSite(column, None, slot, row, per_page))
    used, held = dspark.ring_rows(c) // 2 + 1, sites[-1].ring_row + sites[-1].rows
    if used > held:
        raise NotImplementedError(
            f"the DSpark ring uses {used} rows; its sites hold {held}"
        )
    return tuple(sites)


def pool_ring_sites(
    kda_raw: Sequence[int],
    kda_segments: Sequence[Any],
    column_groups: Sequence[int],
    mla_raw: Sequence[int],
    index: Any,
    c: Any,
    pool_slots: int = 0,
) -> tuple[RingSite, ...]:
    """:func:`ring_sites` of the decoder's layout (the decoder's and the TP32
    prefill's pools: ``bind_raw_pools`` 's ``kda_raw`` and ``kda_segments``,
    the index-key cache ``index``)."""
    from vllm_torchtpu.megakernel.kimi_k3.program import kernel_modules

    (dspark,) = kernel_modules("dspark")
    packed = len(kda_raw) != len(kda_segments)
    return ring_sites(
        kda_raw,
        column_groups,
        packed,
        mla_raw[MLA_LAYERS - 1],
        RING_INDEX_SLOTS,
        int(index.shape[2]) if packed else 0,
        dspark,
        c,
        pool_slots,
    )


def _index_rows(index, ids, split: int):
    """Index-key cache ``[blocks, slots, split * P, 128]`` addresses of decode
    blocks ``ids`` (``split`` per block): ``(block, first row)``."""
    page_rows = index.shape[2] // split
    return ids // split, ids % split * page_rows


def _fp8_ring_key() -> tuple:
    """Export key suffix of an op over the FP8 ring (none for BF16)."""
    from vllm_torchtpu.megakernel.kimi_k3.config import active

    return ("fp8_ring",) if active().draft_ring_fp8 else ()


def write_ring(raws: list, index, sites, packed, ids_of, split: int = 1):
    """(inside an op) packed rings ``[n, rows, lanes]`` (bf16 lanes, or the
    FP8 ring's int32 words: ``kernels.dspark.pack_ring_fp8``) into ``sites``
    (``ids_of(column)``: the ``n`` decode block ids, ``split`` per KV cache
    block); rows past the sites' capacity are padding and stay out. Index-key
    sites leave the null page as it is. Returns ``(raws, index)``."""
    from vllm_torchtpu.kernels import pool_adapters

    n = packed.shape[0]
    for site in sites:
        rows = site.rows
        values, ids = (
            packed[:, site.ring_row : site.ring_row + rows],
            ids_of(site.column),
        )
        if site.raw is not None:
            shape = jax.eval_shape(
                lambda raw=raws[site.raw], ids=ids, rows=rows, first=site.first: (
                    pool_adapters.gather_region(
                        raw, ids, tok0=first, ntok=rows, out_dtype=packed.dtype
                    )
                )
            ).shape
            raws[site.raw] = pool_adapters.scatter_region(
                raws[site.raw],
                values.reshape(n, *shape[1:]),
                ids,
                tok0=site.first,
                ntok=rows,
            )
            continue
        null = ids // split == 0
        data = jax.lax.bitcast_convert_type(values, jnp.uint8).reshape(
            n, 1, 1, -1, INDEX_ROW_BYTES
        )
        blocks, firsts = _index_rows(index, ids, split)

        def write(
            i,
            index,
            data=data,
            slot=site.first,
            blocks=blocks,
            firsts=firsts,
            null=null,
        ):
            start = (blocks[i], slot, firsts[i], 0)
            kept = jax.lax.dynamic_slice(index, start, data.shape[1:])
            return jax.lax.dynamic_update_slice(
                index, jnp.where(null[i], kept, data[i]), start
            )

        # In turn: a scatter over the index-key cache holds a temp its size.
        index = jax.lax.fori_loop(0, n, write, index)
    return raws, index


def read_ring(
    raws, index, sites, ids_of, rows: int, split: int = 1, dtype=jnp.bfloat16
):
    """(inside an op) ``write_ring`` 's rings back: ``[n, rows, lanes]``
    ``dtype`` (bf16, or int32 for the FP8 ring), zero past the sites'
    capacity."""
    from vllm_torchtpu.kernels import pool_adapters

    parts = []
    for site in sites:
        ids = ids_of(site.column)
        if site.raw is not None:
            part = pool_adapters.gather_region(
                raws[site.raw],
                ids,
                tok0=site.first,
                ntok=site.rows,
                out_dtype=dtype,
            )
        else:
            blocks, firsts = _index_rows(index, ids, split)
            size = site.rows * RING_ROW_INDEX_ROWS
            part = jax.vmap(
                lambda block, first, slot=site.first, size=size: jax.lax.dynamic_slice(
                    index, (block, slot, first, 0), (1, 1, size, INDEX_ROW_BYTES)
                )
            )(blocks, firsts)
            part = jax.lax.bitcast_convert_type(
                part.reshape(ids.shape[0], site.rows, -1, jnp.dtype(dtype).itemsize),
                dtype,
            )
        parts.append(part.reshape(ids.shape[0], site.rows, -1))
    out = jnp.concatenate(parts, axis=1)[:, :rows]
    return jnp.pad(out, ((0, 0), (0, rows - out.shape[1]), (0, 0)))


class KdaImporter:
    """Copies a request's 69 KDA states from their unified-pool blocks into
    its private slot (the decoder's first step of a transferred request), and
    back into blocks (a recompute's block boundaries)."""

    def __init__(
        self,
        mesh: Mesh,
        state_perm: list[tuple[int, int]] | None = None,
        attention_dp: int = 1,
        num_slots: int = 0,
        fused: bool = False,
    ) -> None:
        # Fused: the states read in one kernel (read_kda_states) and a request's
        # whole import one op (import_join).
        self.fused = bool(fused)
        # (source, destination) mesh positions: a device's pool holds its
        # vLLM TP rank's head shard, the kernel rank at mesh position p owns
        # heads 3p..3p+2 (:func:`tp_rank_permutation`). None: the orders
        # coincide.
        self._state_perm = (
            None
            if state_perm is None
            else tuple((int(a), int(b)) for a, b in state_perm)
        )
        self._mesh = mesh
        # Attention DP: mesh position p holds the head shards p % G + k G
        # (G = 32 / attention_dp), shard k's state at bank entry s + k n for
        # its group's slot s of n (:func:`group_slots`).
        self._attention_dp = int(attention_dp)
        self._num_slots = int(num_slots)
        self.raw_pools: list[torch.Tensor] = []
        self.mla_raw: list[int] = []  # kernel MLA axis -> raw pool index
        self.kda_raw: list[int] = []  # kernel KDA axis -> raw pool index
        self.mla_layer_names: list[str] = []  # kernel MLA axis -> layer name
        self.kda_layer_names: list[str] = []  # held KDA layers -> layer name
        self.segments: tuple[tuple[StateSegment, ...], ...] = ()  # KDA axis
        self.index: torch.Tensor | None = None  # the index-key cache
        # Ring slots the producer keeps in the last MLA layer's pool
        # (ring_pool_slots; 0: all in the KDA blocks' draft rows).
        self.ring_pool_slots = 0
        self.ring_sites: tuple[RingSite, ...] = ()  # the DSpark ring's
        self._op: Any = None
        self._export_op: Any = None
        self._ring_op: Any = None
        self._join_op: Any = None

    def bind(self, caches: Mapping[str, Any], kv_cache_dtype: str = "auto") -> int:
        """Collect the distinct raw pools and each layer's pool; returns num_blocks."""
        (
            self.raw_pools,
            self.mla_raw,
            self.kda_raw,
            self.mla_layer_names,
            self.kda_layer_names,
            self.segments,
        ) = bind_raw_pools(caches, kv_cache_dtype)
        self.index = index_raw_cache(caches)
        return int(self.raw_pools[0].shape[0])

    def _import_body(self) -> Callable[..., tuple[Any, Any]]:
        """``(conv, recurrent, raws, kda_blocks, slot) -> (conv, recurrent)``
        (inside an op, per rank): the states in ``kda_blocks`` into ``slot``."""
        kda_segments, perm, fused = self.segments, self._state_perm, self.fused
        dp, num_slots = self._attention_dp, self._num_slots
        share = group_slots(num_slots, dp) - 1
        world = self._mesh.size
        group = world // dp

        def body(conv, recurrent, raws, kda_blocks, slot):
            if fused:
                recurrent_state, taps = read_kda_states(raws, kda_segments, kda_blocks)
                taps = taps.reshape(len(kda_segments), -1)
                taps = taps[:, : CONV_TAPS * 3 * KDA_HEADS * HEAD_DIM].reshape(
                    -1, CONV_TAPS, 3, KDA_HEADS, HEAD_DIM
                )
                conv_state = jnp.pad(
                    taps,
                    ((0, 0), (0, 0), (0, 0), (0, CONV_HEAD_ROWS - KDA_HEADS), (0, 0)),
                ).astype(conv.dtype)
                recurrent_state = recurrent_state.reshape(
                    -1, KDA_HEADS, HEAD_DIM, HEAD_DIM
                ).astype(recurrent.dtype)
            else:
                conv_state, recurrent_state = self._read_layers(
                    raws, kda_blocks, conv.dtype, recurrent.dtype
                )
            if perm is not None:
                conv_state = jax.lax.ppermute(conv_state, MESH_AXIS, perm)
                recurrent_state = jax.lax.ppermute(recurrent_state, MESH_AXIS, perm)
            rank = jax.lax.axis_index(MESH_AXIS)
            local = slot[0]
            if dp > 1:
                # Only the request's group holds its slot; the other groups'
                # ranks write their null slot.
                owner = (slot[0] - 1) // share
                local = jnp.where(owner == rank // group, slot[0] - owner * share, 0)
            for shift in range(dp):
                # Shard (p + shift G) mod 32 from its mesh position: held
                # shard k of this rank.
                pairs = [(q, (q - shift * group) % world) for q in range(world)]
                conv_k, recurrent_k = (
                    (conv_state, recurrent_state)
                    if shift == 0
                    else (
                        jax.lax.ppermute(conv_state, MESH_AXIS, pairs),
                        jax.lax.ppermute(recurrent_state, MESH_AXIS, pairs),
                    )
                )
                k = (rank + shift * group) % world // group
                index = local + k * (share + 1)
                conv = jax.lax.dynamic_update_index_in_dim(conv, conv_k, index, axis=0)
                recurrent = jax.lax.dynamic_update_index_in_dim(
                    recurrent, recurrent_k, index, axis=0
                )
            return conv, recurrent

        return body

    def _read_layers(self, raws, kda_blocks, conv_dtype, recurrent_dtype):
        """(inside an op) The stacked ``(conv, recurrent)`` states, layer by layer."""
        conv_rows, recurrent_rows = [], []

        def ids_of(column):
            return kda_blocks[column : column + 1]

        for segments in self.segments:
            ssm, taps = read_kda_state(raws, segments, ids_of)
            # Block 0 is padding, not a stored KDA state. FP8 pools
            # are uninitialized, and warmup also writes MLA latents to
            # their null blocks; neither byte pattern is valid SSM data.
            stored = ids_of(segments[0].column)[0] != 0
            ssm = jnp.where(stored, ssm, jnp.zeros_like(ssm))
            recurrent_rows.append(
                ssm[0, : KDA_HEADS * HEAD_DIM * HEAD_DIM].reshape(
                    KDA_HEADS, HEAD_DIM, HEAD_DIM
                )
            )
            taps = jnp.where(stored, taps, jnp.zeros_like(taps))
            taps = taps[0, : CONV_TAPS * 3 * KDA_HEADS * HEAD_DIM]
            conv_rows.append(
                jnp.pad(
                    taps.reshape(CONV_TAPS, 3, KDA_HEADS, HEAD_DIM),
                    ((0, 0), (0, 0), (0, CONV_HEAD_ROWS - KDA_HEADS), (0, 0)),
                )
            )
        return (
            jnp.stack(conv_rows).astype(conv_dtype),
            jnp.stack(recurrent_rows).astype(recurrent_dtype),
        )

    def _build(self) -> Any:
        if self._op is not None:
            return self._op
        from vllm_torchtpu.megakernel.bridge import register_op

        num_raw, kda_raw = len(self.raw_pools), tuple(self.kda_raw)
        import_body = self._import_body()

        def body(conv, recurrent, *args):
            conv, recurrent = import_body(
                conv[0], recurrent[0], args[:num_raw], *args[num_raw:]
            )
            return conv[None], recurrent[None]

        fused = "_fused" if self.fused else ""
        self._op = register_op(
            f"pallas::k3_decode_import_kda{fused}_r{num_raw}",
            self._mesh,
            body,
            (P(MESH_AXIS),) * (2 + num_raw) + (P(), P()),
            (P(MESH_AXIS),) * 2,
            donate_argnums=(0, 1),
            export_key=repr(
                (
                    "import_kda",
                    kda_raw,
                    self._state_perm,
                    self._attention_dp,
                    self._num_slots,
                )
                + (("fused",) if self.fused else ())
            ),
        )
        return self._op

    def import_state(
        self,
        conv: torch.Tensor,
        recurrent: torch.Tensor,
        kda_blocks: torch.Tensor,
        slot: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """The states in ``kda_blocks`` (int32, one per KDA layer with a KV
        cache group) into ``slot``; returns the updated ``(conv, recurrent)``
        slot arrays."""
        slot_tensor = torch.tensor([slot], dtype=torch.int32).to("tpu")
        return self._build()(
            conv,
            recurrent,
            *self.raw_pools,
            kda_blocks.to(torch.int32).contiguous(),
            slot_tensor,
        )

    def _build_export(self) -> Any:
        if self._export_op is not None:
            return self._export_op
        from vllm_torchtpu.megakernel.bridge import register_op

        num_raw, kda_raw = len(self.raw_pools), tuple(self.kda_raw)
        kda_segments = self.segments
        perm = (
            None
            if self._state_perm is None
            else tuple((b, a) for a, b in self._state_perm)
        )
        dp, num_slots = self._attention_dp, self._num_slots
        share = group_slots(num_slots, dp) - 1
        world = self._mesh.size
        group = world // dp

        def body(conv, recurrent, *args):
            conv, recurrent = conv[0], recurrent[0]
            raws, (kda_blocks, slot) = list(args[:num_raw]), args[num_raw:]
            rank = jax.lax.axis_index(MESH_AXIS)
            owner = (slot[0] - 1) // share if dp > 1 else 0
            local = slot[0] - owner * share

            def held(shift):
                # Held shard (p + shift G) mod 32 of mesh position p.
                k = (rank + shift * group) % world // group
                index = local + k * (share + 1)
                return (
                    jax.lax.dynamic_index_in_dim(conv, index, keepdims=False),
                    jax.lax.dynamic_index_in_dim(recurrent, index, keepdims=False),
                )

            conv_state, recurrent_state = held(0)
            for shift in range(1, dp):
                # The import's placement reversed: each shard back to its mesh
                # position, from the rank of the request's group holding it.
                pairs = [(q, (q + shift * group) % world) for q in range(world)]
                conv_k, recurrent_k = (
                    jax.lax.ppermute(state, MESH_AXIS, pairs) for state in held(shift)
                )
                sender = (rank - shift * group) % world // group == owner
                conv_state = jnp.where(sender, conv_k, conv_state)
                recurrent_state = jnp.where(sender, recurrent_k, recurrent_state)
            if perm is not None:
                conv_state = jax.lax.ppermute(conv_state, MESH_AXIS, perm)
                recurrent_state = jax.lax.ppermute(recurrent_state, MESH_AXIS, perm)

            def ids_of(column):
                return kda_blocks[column : column + 1]

            for k, segments in enumerate(kda_segments):
                write_kda_state(
                    raws,
                    segments,
                    ids_of,
                    recurrent_state[k].astype(jnp.float32).reshape(1, -1),
                    conv_state[k, :, :, :KDA_HEADS].astype(jnp.bfloat16).reshape(1, -1),
                )
            return tuple(raws)

        self._export_op = register_op(
            f"pallas::k3_decode_export_kda_r{num_raw}",
            self._mesh,
            body,
            (P(MESH_AXIS),) * (2 + num_raw) + (P(), P()),
            (P(MESH_AXIS),) * num_raw,
            donate_argnums=tuple(range(2, 2 + num_raw)),
            export_key=repr(("export_kda", kda_raw, perm, dp, num_slots)),
        )
        return self._export_op

    def export_state(
        self,
        conv: torch.Tensor,
        recurrent: torch.Tensor,
        kda_blocks: np.ndarray,
        slot: int,
    ) -> None:
        """``slot``'s states into ``kda_blocks`` (int32, one per KDA layer with a
        KV cache group), in place."""
        pools = self._build_export()(
            conv,
            recurrent,
            *self.raw_pools,
            torch.from_numpy(np.asarray(kda_blocks, np.int32)).to("tpu"),
            torch.tensor([slot], dtype=torch.int32).to("tpu"),
        )
        for old, fresh in zip(self.raw_pools, pools, strict=True):
            if fresh is not old:
                old.set_(fresh)  # keep vLLM's and the connector's tensor identity

    def _ring_body(self, draft_config: Any) -> Callable[..., tuple[Any, Any]]:
        """``(raws, index, kda_blocks, length) -> (ring, meta)`` (inside an op,
        per rank): :meth:`import_ring` 's ring, ``[layers, window, 128]`` bf16
        or the FP8 ring (``kernels.dspark.ring_cache_shape``, uint8) with
        ``KernelConfig.draft_ring_fp8``."""
        from vllm_torchtpu.megakernel.kimi_k3.config import active
        from vllm_torchtpu.megakernel.kimi_k3.program import kernel_modules

        (dspark,) = kernel_modules("dspark")
        perm, c, sites = self._state_perm, draft_config, self.ring_sites
        shape = (dspark.RING_STATE_LAYERS, dspark.RING_BLOCK_ROWS, -1)
        fp8 = active().draft_ring_fp8

        def body(raws, index, kda_blocks, length):
            packed = read_ring(
                raws,
                index,
                sites,
                lambda column: kda_blocks[column : column + 1],
                dspark.RING_STATE_LAYERS * dspark.RING_BLOCK_ROWS,
                dtype=jnp.int32 if fp8 else jnp.bfloat16,
            )[0].reshape(shape)
            if perm is not None:  # pools hold TP-rank order (see the KDA import)
                packed = jax.lax.ppermute(packed, MESH_AXIS, perm)
            parity = jax.lax.axis_index(MESH_AXIS) % 2
            unpack = dspark.unpack_ring_fp8 if fp8 else dspark.unpack_ring
            return unpack(
                c, packed, dspark.ring_partner(packed, MESH_AXIS), parity, length[0]
            )

        return body

    def import_ring(
        self, draft_config: Any, kda_blocks: torch.Tensor, length: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """A transferred request's DSpark draft ring from ``ring_sites``
        (:func:`pool_ring_sites`; ``kda_blocks``: the request's state blocks,
        one per KDA layer with a KV cache group): ``(cache [1, layers, window,
        128] this rank's KV head, positions [1, window])`` -- all ``-1`` (a
        cold ring) unless the prefill wrote a ring for ``length`` tokens
        there."""
        packed = len(self.kda_raw) != len(self.segments)
        pools = self.raw_pools + ([self.index] if packed else [])
        if self._ring_op is None:
            from vllm_torchtpu.megakernel.bridge import register_op
            from vllm_torchtpu.megakernel.kimi_k3.program import kernel_modules

            (dspark,) = kernel_modules("dspark")
            num_raw, num_pools, perm = len(self.raw_pools), len(pools), self._state_perm
            c, sites = draft_config, self.ring_sites
            ring_body = self._ring_body(c)

            def body(*args):
                raws, (kda_blocks, length) = args[:num_raw], args[num_pools:]
                index = args[num_raw] if num_pools > num_raw else None
                ring, meta = ring_body(raws, index, kda_blocks, length)
                return ring[None], dspark.ring_positions(c, meta)[None]

            self._ring_op = register_op(
                f"pallas::k3_decode_import_ring_r{num_pools}",
                self._mesh,
                body,
                (P(MESH_AXIS),) * num_pools + (P(), P()),
                (P(MESH_AXIS), P()),
                export_key=repr(
                    ("import_ring", sites, perm, dataclasses.astuple(c))
                    + _fp8_ring_key()
                ),
            )
        return self._ring_op(
            *pools,
            kda_blocks.to(torch.int32).contiguous(),
            torch.tensor([length], dtype=torch.int32).to("tpu"),
        )

    def import_join(
        self,
        conv: torch.Tensor,
        recurrent: torch.Tensor,
        draft_config: Any,
        kda_blocks: np.ndarray,
        slot: int,
        length: int,
        vector_lanes: tuple[int, int],
        dp2: bool,
    ) -> tuple[torch.Tensor, ...]:
        """A request's whole import in one op from one host transfer: its KDA
        states into ``slot`` (:meth:`import_state`), its ring
        (:meth:`import_ring`; in the DP2 draft's layout when ``dp2``:
        ``dspark_dp2.ring_to_dp2``) and the fresh draft vector
        (``DsparkDraft._vector`` of anchor 0; ``vector_lanes``: its anchor
        rows and bonus lane). Returns ``(conv, recurrent, cache, positions,
        vector)``."""
        packed = len(self.kda_raw) != len(self.segments)
        pools = self.raw_pools + ([self.index] if packed else [])
        if self._join_op is None:
            from vllm_torchtpu.megakernel.bridge import register_op
            from vllm_torchtpu.megakernel.kimi_k3.program import kernel_modules

            dspark, dspark_dp2 = kernel_modules("dspark", "dspark_dp2")
            num_raw, num_pools = len(self.raw_pools), len(pools)
            columns, c = len(kda_blocks), draft_config
            import_body, ring_body = self._import_body(), self._ring_body(c)
            rows, bonus = vector_lanes

            def body(conv, recurrent, *args):
                raws, ids = args[:num_raw], args[num_pools]
                index = args[num_raw] if num_pools > num_raw else None
                kda_blocks, slot = ids[:columns], ids[columns : columns + 1]
                length, anchor = ids[columns + 1 : columns + 2], ids[columns + 2]
                conv, recurrent = import_body(
                    conv[0], recurrent[0], raws, kda_blocks, slot
                )
                ring, meta = ring_body(raws, index, kda_blocks, length)
                ring = ring[None]
                if dp2:
                    ring = dspark_dp2.ring_to_dp2(ring, MESH_AXIS)
                vector = jnp.full((1, 128), -1, jnp.int32)
                vector = vector.at[0, : rows - 1].set(anchor).at[0, bonus].set(anchor)
                positions = dspark.ring_positions(c, meta)[None]
                return conv[None], recurrent[None], ring, positions, vector

            self._join_op = register_op(
                f"pallas::k3_decode_import_join_r{num_pools}",
                self._mesh,
                body,
                (P(MESH_AXIS),) * (2 + num_pools) + (P(),),
                (P(MESH_AXIS),) * 3 + (P(), P()),
                donate_argnums=(0, 1),
                export_key=repr(
                    (
                        "import_join",
                        tuple(self.kda_raw),
                        self.ring_sites,
                        self._state_perm,
                        self._attention_dp,
                        self._num_slots,
                        dataclasses.astuple(c),
                        vector_lanes,
                        dp2,
                    )
                    + _fp8_ring_key()
                ),
            )
        ids = np.concatenate(
            (np.asarray(kda_blocks, np.int32), np.array([slot, length, 0], np.int32))
        )
        return self._join_op(conv, recurrent, *pools, torch.from_numpy(ids).to("tpu"))
