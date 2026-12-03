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
"""Kimi-K3 prefill: the sequence-parallel prefill stack over vLLM's unified pools.

:class:`KimiPrefiller` (the prefill role's :class:`MegakernelProgram`) computes
every scheduled prompt chunk into vLLM's unified pools for the KV connector:

* **Windows.** A step's rows are cut into pieces of at most the largest window
  (:func:`plan_pieces`); the i-th pieces of all rows are packed, up to
  :data:`SLOTS` sequences (at most one per page of the window) at
  page-aligned offsets, into windows run in order
  (:func:`pack_windows`) through the ``first`` (embedding + layers 0-3),
  ``group`` (eight layers per call) and ``final`` (layer 92 + logits) ops.
* **Context parallel over the pool** (DCP 32): rank ``r`` holds a sequence's
  global pages ``k`` with ``k % 32 == r``; MLA layers attend each rank's share
  of the cached prefixes, merged across ranks, and each rank writes the new
  pages it owns.
* **KDA state** stays in memory per request (:class:`_Request`), or comes from
  the block vLLM's ``align`` mode keeps at a prefix-cache hit (:func:`skips_step`
  covers ``align``-mode splits).
* **First tokens** are chosen in an op from the finished prompts' last-token
  logits, with the decoder's in-op sampling.
"""

from __future__ import annotations

import dataclasses
import itertools
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import ml_dtypes
import numpy as np
import torch
from jax.sharding import PartitionSpec as P

from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.megakernel.bridge import (
    hbm,
    kernel_mesh,
    materialize,
    register_global_op,
    register_op,
    report_load_stats,
    stream_to_device,
)
from vllm_torchtpu.megakernel.config import MegakernelEngineConfig
from vllm_torchtpu.megakernel.kimi_k3.config import active as active_config
from vllm_torchtpu.megakernel.kimi_k3.layout import NUM_LAYERS
from vllm_torchtpu.megakernel.kimi_k3.pools import (
    KDA_LAYERS,
    MLA_LAYERS,
    RingSite,
    StateSegment,
    bind_raw_pools,
    draft_raw_pools,
    index_raw_cache,
    kda_blocks_at_column,
    kda_blocks_at_length,
    pool_ring_sites,
    read_kda_state,
    read_ring,
    tp_rank_permutation,
    write_kda_state,
    write_ring,
)
from vllm_torchtpu.megakernel.kimi_k3.program import (
    DCP_SIZE,
    HIDDEN_SIZE,
    TP_SIZE,
    VOCAB,
    kernel_modules,
)
from vllm_torchtpu.megakernel.program import (
    KVGroup,
    RequestInput,
    StepInput,
    StepOutput,
)

logger = init_logger(__name__)

AXIS = "k3_sp"
WINDOWS = (512, 1024, 2048, 4096, 8192)
PAGE_TOKENS = 256
SLOTS = 16  # sequences per window, at most (and at most one per page)
GROUP_PAIRS = 11  # regular 8-layer groups: layers 4..91
COPY_PAIRS = 8  # copy-on-write block copies per PoolWriter.copy_blocks call


def _copy_order(pairs: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """``pairs`` in an order that copies in turn as if all sources were read
    first: a pair runs before any pair that overwrites its source."""
    pending = [pair for pair in pairs if pair[0] != pair[1]]
    ordered = []
    while pending:
        ready = [
            pair
            for pair in pending
            if not any(other[0] == pair[1] for other in pending if other != pair)
        ]
        if not ready:
            raise RuntimeError(f"K3 prefill: block copies form a cycle: {pending}")
        ordered += ready
        pending = [pair for pair in pending if pair not in ready]
    return ordered


def _stack_options() -> dict[str, str]:
    """The compiler options of the prefill's stack ops: XLA's deduplicated
    calls off, and XLA effort O2 with ``KernelConfig.mla_sparse_prefill``
    ``rows``."""
    # As decode_no_hlo_calls does for the decoder.
    options = {"xla_tpu_enable_deduplicated_calls": "DISABLED"}
    if active_config().mla_sparse_prefill == "rows":
        options |= {"xla_optimization_level": "O2", "xla_memory_fitting_level": "O2"}
    return options


def _stack_call(op: Any, *args: Any) -> Any:
    """``op(*args)`` with the stack ops' compiler options captured when the graph is materialized."""
    options = _stack_options()
    from torch_tpu._internal.compiler_options import custom_compiler_options
    from torch_tpu._internal.sync import synchronize

    with custom_compiler_options(options):
        outputs = op(*args)
        synchronize(list(outputs), wait=False)
    return outputs


def live_slots(used: int, slots: int) -> int:
    """The sequence slots a window's pool writes cover: ``used`` rounded up
    to a power of two, at most the window's ``slots`` (one compiled write
    per size; slots past it are unused and their states are not written)."""
    return min(slots, 1 << max(used - 1, 0).bit_length())


def write_sizes(slots: int) -> tuple[int, ...]:
    """Every :func:`live_slots` size of a window with ``slots`` slots."""
    return tuple(sorted({live_slots(n, slots) for n in range(1, slots + 1)}))


def _device_i32(values) -> torch.Tensor:
    return torch.tensor(values, dtype=torch.int32).to("tpu")


def _zeros_i32(n: int) -> torch.Tensor:
    return torch.zeros(n, dtype=torch.int32).to("tpu")


def _rank_zeros_i32(n: int) -> torch.Tensor:
    return torch.zeros((1, n), dtype=torch.int32).to("tpu")


def _as_float(bits):
    return jax.lax.bitcast_convert_type(bits, jnp.float32)


def prefill_windows(max_num_batched_tokens: int, max_model_len: int) -> tuple[int, ...]:
    """The windows to compile: those up to the step budget (at least the
    smallest), up to the smallest one holding ``--max-model-len``."""
    windows = [w for w in WINDOWS if w <= max(WINDOWS[0], max_num_batched_tokens)]
    holding = [w for w in windows if w >= max_model_len]
    return tuple(w for w in windows if w < max_model_len) + (
        (min(holding),) if holding else ()
    )


@dataclasses.dataclass(frozen=True)
class Piece:
    """Tokens ``[start, end)`` of one request computed in one packed window;
    ``stop`` (a skipped step's end in ``(start, end]``) is where the window
    also checkpoints the KDA state, ``None`` for no checkpoint."""

    row: int
    start: int
    end: int
    stop: int | None = None
    page_tokens: int = PAGE_TOKENS

    @property
    def length(self) -> int:
        return self.end - self.start

    @property
    def rows(self) -> int:  # window rows taken, padding to the next sequence included
        return -(-self.length // self.page_tokens) * self.page_tokens


def skips_step(
    computed: int, end: int, prompt: int, start: int, largest: int, block: int
) -> bool:
    """Whether a step scheduling a request's tokens ``[computed, end)`` of
    ``prompt`` is skipped (no token): its state is at ``start`` and the rest
    of the prompt fits the ``largest`` window. Never when the step completes
    a ``block``-token logical block: vLLM's KV offloading stores that block
    (its pages and the boundary KDA state) behind this step's device work,
    so a later computing step would write them after the host copy was
    taken, and a hit restores the stale bytes."""
    if end >= prompt or prompt - start > largest:
        return False
    return end // block == computed // block


def plan_pieces(
    row: int,
    start: int,
    end: int,
    stops: list[int],
    largest: int,
    page_tokens: int = PAGE_TOKENS,
) -> list[Piece]:
    """Split a request's tokens ``[start, end)`` (``start`` block-aligned)
    into pieces of at most ``largest`` tokens, each with at most one
    checkpoint: a piece holding more than one of ``stops`` ends at the first.
    Consecutive pieces must run in consecutive windows (each reads the pages
    and state the previous one wrote)."""
    pieces, stops = [], sorted(e for e in stops if start < e < end)
    while start < end:
        stop = min(start + largest, end)
        inside = [e for e in stops if start < e <= stop]
        if len(inside) > 1:
            stop = inside[0]
        checkpoint = next((e for e in inside if e <= stop), None)
        pieces.append(Piece(row, start, stop, checkpoint, page_tokens))
        start = stop
    return pieces


def pack_windows(
    pieces: list[Piece], windows: tuple[int, ...], slots: int, capacity: int
) -> list[tuple[int, list[tuple[Piece, int]]]]:
    """Greedy, in order: ``pieces`` (at most one per request, each at most
    the largest window) into windows of at most ``slots`` sequences, each at
    a page-aligned offset, whose cached prefixes (the tokens before each
    piece) fit ``capacity``. Returns ``(window size, [(piece, offset)])`` per
    window, the size the smallest compiled one holding its last sequence."""
    largest, packed, members, offset, prefix = windows[-1], [], [], 0, 0

    def close():
        extent = members[-1][1] + members[-1][0].length
        packed.append((min(w for w in windows if w >= extent), list(members)))

    for piece in pieces:
        if piece.length > largest:
            raise ValueError(
                f"piece of {piece.length} tokens is longer than "
                f"the {largest}-token window"
            )
        cached = -(-piece.start // piece.page_tokens) * piece.page_tokens
        if members and (
            len(members) == slots
            or offset + piece.length > largest
            or prefix + cached > capacity
        ):
            close()
            members, offset, prefix = [], 0, 0
        members.append((piece, offset))
        offset += piece.rows
        prefix += cached
    if members:
        close()
    return packed


def arena_groups(cached: Sequence[int], capacity: int, page: int) -> list[list[int]]:
    """Consecutive groups of a window's sequences (their cached prefix
    tokens ``cached``, in window order) whose prefixes, each rounded up to
    whole ``page``-token pages, fit one ``capacity``-token arena."""
    groups: list[list[int]] = [[]]
    room = capacity
    for index, tokens in enumerate(cached):
        need = -(-tokens // page) * page
        if need > capacity:
            raise ValueError(
                f"a {tokens}-token prefix exceeds the {capacity}-token arena"
            )
        if need > room and groups[-1]:
            groups.append([])
            room = capacity
        groups[-1].append(index)
        room -= need
    return groups


def group_descriptor(
    window: int, count: int, members, group: Sequence[int]
) -> list[int]:
    """The window descriptor (offsets, lengths, checkpoints, bases, cached
    tokens) of one arena group: its sequences as in the window, their
    prefixes end to end from 0, the other sequences without rows or prefix."""
    offsets, lengths, bases, cached, base = [], [], [], [], 0
    for index, (piece, offset) in enumerate(members):
        inside = index in group
        offsets.append(offset)
        lengths.append(piece.length if inside else 0)
        bases.append(base)
        cached.append(piece.start if inside else 0)
        base += piece.start if inside else 0
    unused = count - len(members)
    return (
        offsets
        + [window] * unused
        + lengths
        + [0] * unused
        + [0] * count
        + bases
        + [base] * unused
        + cached
        + [0] * unused
    )


# Expert families follow the first (layers 1..3), eleven regular groups, and
# final layer. Keeping those resident banks separate avoids addressing a 92-layer
# expert operand in every fused MoE call. No padding or device-side copies.
_EXPERT_FAMILIES = ("expert_gu", "expert_gus", "expert_down", "expert_ds")
_EXPERT_BANK_SIZES = (3,) + (8,) * 11 + (1,)


def _bank_expert_weights(iterator):
    """Stream checkpoint parts into exactly one resident copy of each expert."""
    state: dict[str, list[Any]] = {}
    for group, name, value in iterator:
        family, marker, suffix = name.partition("@")
        if group != "moe" or family not in _EXPERT_FAMILIES:
            yield group, name, value
            continue
        part, parts = map(int, suffix.split("/")) if marker else (0, 1)
        entry = state.setdefault(family, [0, 0, 0, None])
        expected_part, bank, used, buffer = entry
        if part != expected_part:
            raise ValueError(f"Out-of-order expert checkpoint part: {name}")
        offset = 0
        while offset < value.shape[0]:
            if bank == len(_EXPERT_BANK_SIZES):
                raise ValueError(f"Too many expert layers for {family}")
            capacity = _EXPERT_BANK_SIZES[bank]
            if buffer is None:
                buffer = np.empty((capacity, *value.shape[1:]), dtype=value.dtype)
            count = min(capacity - used, value.shape[0] - offset)
            buffer[used : used + count] = value[offset : offset + count]
            used += count
            offset += count
            if used == capacity:
                yield group, f"{family}#bank{bank}", buffer
                bank, used, buffer = bank + 1, 0, None
        state[family] = [part + 1, bank, used, buffer]
        if part + 1 == parts and (bank != len(_EXPERT_BANK_SIZES) or used):
            raise ValueError(f"Incomplete expert checkpoint: {family}")
    if set(state) != set(_EXPERT_FAMILIES) or any(
        bank != len(_EXPERT_BANK_SIZES) or used for _, bank, used, _ in state.values()
    ):
        raise ValueError("Missing expert checkpoint parts")


class PrefillProgram:
    """The prefill stack's device weights and packed-window ops.

    :meth:`run_packed` prefills a window of up to :meth:`window_slots`
    sequences, each continuing a prefix whose pages are spread over the
    ranks' pools (context parallel attention); ``capacity`` is the most
    tokens a window's prefixes may hold in all.
    """

    def __init__(
        self,
        windows: tuple[int, ...],
        capacity: int,
        slots: int,
        page_tokens: int = PAGE_TOKENS,
        dsa: Any = None,
        synthetic_indexer: tuple[str, int] | None = None,
    ) -> None:
        """``dsa``: Kimi-K3.1's ``DsaConfig``; its MLA layers key the window
        and attend each row's selected tokens, with the pre-shard's indexer
        weights or the ``synthetic_indexer`` ``(mode, seed)``'s."""
        if dsa is None and synthetic_indexer is not None:
            raise ValueError("K3 prefill: a synthetic indexer is Kimi-K3.1's")
        self.dsa, self.synthetic_indexer = dsa, synthetic_indexer
        self.rope_probe = (
            synthetic_indexer is not None and synthetic_indexer[0] == "rope-probe"
        )
        self.windows = tuple(sorted(int(w) for w in windows))
        self.capacity, self.slots = int(capacity), int(slots)
        self.page_tokens = int(page_tokens)
        self._kernels, self._rank_loader = kernel_modules(
            "prefill_megakernel", "rank_loader"
        )
        self.mesh, self.rank = kernel_mesh(AXIS, TP_SIZE)
        loader = self._rank_loader
        self.names = {
            "io": loader.PREFILL_IO,
            "common": loader.PREFILL_COMMON,
            "kda": loader.PREFILL_KDA,
            "mla": loader.PREFILL_MLA,
            "moe": tuple(self._kernels.MOE_FAMILIES),
        }
        indexer: tuple[str, ...] = ()
        if dsa is not None:
            from vllm_torchtpu.megakernel.kimi_k3.dsa import STAGE_DSA_FAMILIES

            self.names["dsa"] = STAGE_DSA_FAMILIES
            indexer = ("dsa",)
        # The weight groups the group ops and the final op take.
        self.group_weights = ("common", "kda", "mla", "moe", *indexer)
        self.final_weights = ("io", "common", "mla", "moe", *indexer)
        self.weights: dict[str, dict[str, torch.Tensor]] = {}
        self._expert_banks: list[dict[str, torch.Tensor]] = []
        self._ops: dict[Any, dict[str, Any]] = {}
        self._pairs: list[torch.Tensor] = []
        self._state_ops: dict[tuple[str, int], Any] = {}

    # ------------------------------------------------------------ weights
    def load_weights(
        self, presharded, shared: Mapping[str, torch.Tensor] | None = None
    ) -> None:
        """Stream this rank's weights; families in ``shared`` (the decoder's
        device tensors, ``rank_loader.prefill_shared_families``) are used as
        they are. Shared experts (EP8) stay one 92-layer family, unbanked."""
        cache = presharded / "prefill-sp-cache"
        shared = dict(shared or {})
        output_ranks = None
        if active_config().kda_output_group:
            groups = self._kernels.kda_output_groups(
                list(self.mesh.devices.flat), active_config().kda_output_group
            )
            output_ranks = tuple(
                int(r) for r in groups[:, np.argwhere(groups == self.rank)[0, 1]]
            )
        iterator = self._rank_loader.iter_prefill_rank(
            presharded,
            cache,
            self.rank,
            skip=frozenset(shared),
            kda_output_ranks=output_ranks,
        )
        self._expert_banks = []
        if not set(_EXPERT_FAMILIES) <= set(shared):
            self._expert_banks = [{} for _ in _EXPERT_BANK_SIZES]
            iterator = _bank_expert_weights(iterator)
        if self.dsa is not None:
            iterator = itertools.chain(iterator, self._indexer(presharded))

        def store(group, name, tensor):
            family, marker, index = name.partition("#bank")
            if marker:
                bank = int(index)
                self._expert_banks[bank][family] = tensor
                # The default dictionary retains handles to bank zero so common
                # shape/introspection code still sees every named family.
                if bank != 0:
                    return
                name = family
            self.weights.setdefault(group, {})[name] = tensor

        stats = stream_to_device(iterator, store)
        for group, names in self.names.items():
            for name in names:
                if name in shared:
                    self.weights.setdefault(group, {})[name] = shared[name]
        if self._expert_banks and any(
            set(bank) != set(_EXPERT_FAMILIES) for bank in self._expert_banks
        ):
            raise RuntimeError("K3 prefill: incomplete resident expert banks")
        for group, names in self.names.items():
            missing = [n for n in names if n not in self.weights.get(group, {})]
            if missing:
                raise RuntimeError(f"K3 prefill: missing {group} weights {missing}")
        materialize(
            self._expert_banks[-1]["expert_ds"]
            if self._expert_banks
            else self.weights["moe"]["expert_ds"]
        )
        if self.rank == 0:
            experts = (
                "the decoder's EP8"
                if not self._expert_banks
                else "prefill layout"
                if self._rank_loader.prefill_expert_dir(presharded, self.rank)
                else "regrouped"
            )
            logger.info(
                "K3 prefill: rank 0 weights resident (%.1f GiB, experts %s) in "
                "%.1f s from %s; HBM %s",
                stats["gib"],
                experts,
                stats["wall"],
                presharded,
                hbm(self.rank),
            )
        report_load_stats("prefill", self.rank, stats)

    def _indexer(self, presharded):
        """Kimi-K3.1's indexer families of all 24 MLA layers (``[24, ...]``,
        every head on every rank): the pre-shard's or the synthetic ones."""
        from vllm_torchtpu.megakernel.kimi_k3.dsa import (
            STAGE_DSA_FAMILIES,
            stage_synthetic_indexer,
        )

        if self.synthetic_indexer is not None:
            mode, seed = self.synthetic_indexer
            families = stage_synthetic_indexer(
                mode, seed, range(MLA_LAYERS), 1536, 7168, ml_dtypes.bfloat16
            )
        else:
            families = self._rank_loader.stage_indexer(presharded, 0, MLA_LAYERS)
        for name in STAGE_DSA_FAMILIES:
            yield "dsa", name, families[name]

    def _flat(self, *groups: str, expert_bank: int = 0) -> list[torch.Tensor]:
        experts = self._expert_banks[expert_bank] if self._expert_banks else {}
        return [
            experts[n] if g == "moe" and n in experts else self.weights[g][n]
            for g in groups
            for n in self.names[g]
        ]

    def _unflat(self, args, *groups: str) -> tuple[dict, list]:
        out, index = {}, 0
        for group in groups:
            out[group] = {n: args[index + i] for i, n in enumerate(self.names[group])}
            index += len(self.names[group])
        return out, list(args[index:])

    def _count(self, *groups: str) -> int:
        return sum(len(self.names[g]) for g in groups)

    def window_slots(self, window: int) -> int:
        """The sequence slots a window's ops are compiled for: ``slots``, or
        fewer when the window holds fewer pages (each sequence starts a
        page), so a small window carries no state for slots it never fills."""
        return max(1, min(self.slots, window // self.page_tokens))

    # ------------------------------------------------------------ ops
    #
    # Sequence s of a window occupies rows [offset_s, offset_s + length_s),
    # offsets ascending multiples of the page size; other rows carry token
    # id -1. The int32 [5 * slots] descriptor is offsets | lengths |
    # checkpoint positions (relative to each sequence's start, multiples of
    # 128) | prefix bases | prefix lengths (the whole prefixes laid end to
    # end; each rank's share travels in the CP operands, see
    # prefill_megakernel.CpPrefix).

    def _build(self, window: int) -> dict[str, Any]:
        if window in self._ops:
            return self._ops[window]
        if window not in self.windows:
            raise ValueError(f"K3 prefill: window {window} is not among {self.windows}")
        mesh, ops, kernels = self.mesh, {}, self._kernels
        count = self.window_slots(window)
        sharded, replicated = P(AXIS), P()
        indexer = dict(dsa=self.dsa, rope_probe=self.rope_probe)
        embedding = self._kernels.make_embedding_sp(mesh, seq_len=window)
        first = self._kernels.make_prefill_stack_sp_indexed(
            mesh,
            seq_len=window,
            depth=4,
            mla_flash_tile=256,
            unroll=True,
            segments=count,
            prefix_capacity=self.capacity,
            tap_layer=3,  # the MLA DSpark draft's aux layer 3
            **indexer,
        )
        regular = self._kernels.make_regular_group8_sp_indexed(
            mesh,
            seq_len=window,
            mla_flash_tile=256,
            segments=count,
            prefix_capacity=self.capacity,
            **indexer,
        )
        final = self._kernels.make_final_mla_sp_indexed(
            mesh,
            seq_len=window,
            mla_flash_tile=256,
            segments=count,
            prefix_capacity=self.capacity,
            **indexer,
        )
        logits_op = self._kernels.make_prefill_logits_sp(
            mesh, seq_len=window, layers=NUM_LAYERS, segments=count
        )
        weight_groups = self.group_weights
        indexed = self.dsa is not None
        mla_states = 3 if indexed else 1  # latents (, key bytes, exponents)
        index_operands = 1 if indexed else 0  # the index-key cache
        state_sharding = jax.sharding.NamedSharding(mesh, sharded)

        def zeros(shape, dtype):
            # Rank-leading states: shard them, or XLA may replicate them.
            return jax.lax.with_sharding_constraint(
                jnp.zeros((32, *shape), dtype), state_sharding
            )

        def prefix_specs(pools: int):
            """Specs of an op's prefix operands: its MLA layers' pools, then
            this rank's prefix ids and the local bases/counts."""
            return (sharded,) * (pools + 2)

        def split(args, pools: int):
            """``(arena, index cache operands, the rest)``."""
            rest = args[pools + 2 :]
            return (
                kernels.CpPrefix(tuple(args[:pools]), args[pools], args[pools + 1]),
                tuple(rest[:index_operands]),
                rest[index_operands:],
            )

        def mla_families(w):
            return {**w["mla"], **w.get("dsa", {})}

        def run_first(tokens, length, segments, rec, hist, *args):
            arena, index, args = split(args, 1)
            w, _ = self._unflat(args, "io", *weight_groups)
            hidden = embedding(tokens, w["io"]["embedding"], length)
            mla_state = (zeros((MLA_LAYERS, window, 576), jnp.bfloat16),)
            if indexed:
                mla_state += (
                    zeros((MLA_LAYERS, window, 128), jnp.uint8),
                    zeros((MLA_LAYERS, window), jnp.uint8),
                )
            rec_at = zeros((KDA_LAYERS, count, 3, 128, 128), jnp.float32)
            hist_at = zeros((KDA_LAYERS, count, 3, 3, 3, 128), jnp.bfloat16)
            prefix, blocks, kda_state, mla_state, tap = first(
                hidden,
                w["common"],
                w["kda"],
                mla_families(w),
                w["moe"],
                (rec, hist, rec_at, hist_at),
                mla_state,
                length,
                segment_desc=segments,
                arena=arena,
                index_cache=index,
            )
            return (prefix, blocks, *kda_state, *mla_state, tap)

        # prefix, blocks, rec, hist, rec_at, hist_at, then the MLA states
        state_specs = (sharded,) * (6 + mla_states)
        name = f"k3_prefill_packed{count}c" + ("_dsa" if indexed else "")
        ops["first"] = register_global_op(
            self._op_name(f"{name}_first", window),
            mesh,
            run_first,
            (sharded,)
            + (replicated,) * 2
            + (sharded,) * 2
            + prefix_specs(1)
            + (sharded,) * index_operands
            + (sharded,) * self._count("io", *weight_groups),
            state_specs + (sharded,),  # then the stream entering layer 3
            donate_argnums=(3, 4),
            export_key=self._export_key(f"{name}_first", window),
        )

        def run_group(prefix, blocks, rec, hist, rec_at, hist_at, *args):
            mla_state, args = args[:mla_states], args[mla_states:]
            length, pair, segments, *args = args
            arena, index, args = split(args, 2)
            w, _ = self._unflat(args, *weight_groups)
            prefix, blocks, kda_state, mla_state, middle, tap = regular(
                prefix,
                blocks,
                w["common"],
                w["kda"],
                mla_families(w),
                w["moe"],
                (rec, hist, rec_at, hist_at),
                tuple(mla_state),
                length,
                pair,
                segment_desc=segments,
                arena=arena,
                index_cache=index,
            )
            return (prefix, blocks, *kda_state, *mla_state, middle, tap)

        ops["group"] = register_global_op(
            self._op_name(f"{name}_group8", window),
            mesh,
            run_group,
            state_specs
            + (replicated,) * 3
            + prefix_specs(2)
            + (sharded,) * index_operands
            + (sharded,) * self._count(*weight_groups),
            # then the streams between its two groups and entering its last
            # group's third layer
            state_specs + (sharded,) * 2,
            donate_argnums=tuple(range(len(state_specs))),
            export_key=self._export_key(f"{name}_group", window),
        )

        def run_final(prefix, blocks, *args):
            mla_state, args = args[:mla_states], args[mla_states:]
            length, segments, *args = args
            arena, index, args = split(args, 1)
            w, _ = self._unflat(args, *self.final_weights)
            prefix, blocks, mla_state = final(
                prefix,
                blocks,
                w["common"],
                mla_families(w),
                w["moe"],
                tuple(mla_state),
                length,
                segment_desc=segments,
                arena=arena,
                index_cache=index,
            )
            logits = logits_op(
                prefix,
                blocks,
                w["io"]["output_res"],
                w["io"]["final_norm"],
                w["io"]["lm_head"],
                segments,
            )
            # Full vocabulary on every rank, gathered in a manual region.
            logits = jax.shard_map(
                lambda part: jax.lax.all_gather(part[0], AXIS, axis=1, tiled=True),
                mesh=mesh,
                in_specs=(sharded,),
                out_specs=replicated,
                check_vma=False,
            )(logits)
            return (logits, *mla_state)

        ops["final"] = register_global_op(
            self._op_name(f"{name}_final", window),
            mesh,
            run_final,
            (sharded,) * (2 + mla_states)
            + (replicated,) * 2
            + prefix_specs(1)
            + (sharded,) * index_operands
            + (sharded,) * self._count(*self.final_weights),
            (replicated,) + (sharded,) * mla_states,
            donate_argnums=tuple(range(2 + mla_states)),
            export_key=self._export_key(f"{name}_final", window),
        )
        if not self._pairs:
            self._pairs = [
                torch.tensor([pair], dtype=torch.int32).to("tpu")
                for pair in range(GROUP_PAIRS)
            ]
        self._ops[window] = ops
        return ops

    def _op_name(self, base: str, window: int) -> str:
        return f"pallas::{base}_w{window}_c{self.capacity}"

    def _export_key(self, op: str, window: int) -> str:
        """The static configuration a window op's trace bakes in (export cache)."""
        return repr(
            (
                "prefill",
                "moe-bank8" if self._expert_banks else "moe-global",
                op,
                window,
                self.capacity,
                sorted((g, tuple(n)) for g, n in self.names.items()),
            )
        )

    @staticmethod
    def stream_sources(layers: Sequence[int]) -> dict[int, tuple[str, int]]:
        """Where :meth:`run_packed` takes the residual stream entering each of
        ``layers``: ``("first", 0)`` the first op's tap (layer 3), and of group
        pair ``p`` (groups ``2p + 1`` and ``2p + 2``, layers ``8p + 4`` ..
        ``8p + 11``) ``("input", p)`` the stream entering it (copied, as the
        pair op donates it), ``("middle", p)`` the stream between its groups
        and ``("tap", p)`` the stream entering its last group's third layer;
        ``("final", 0)`` the stream entering the final op (layer 92)."""
        sources = {}
        for layer in layers:
            pair, offset = divmod(layer - 4, 8)
            if layer == 3:
                sources[layer] = ("first", 0)
            elif layer == NUM_LAYERS - 1:
                sources[layer] = ("final", 0)
            elif 0 <= pair < GROUP_PAIRS and offset in (0, 4, 6):
                sources[layer] = ({0: "input", 4: "middle", 6: "tap"}[offset], pair)
            else:
                raise NotImplementedError(
                    f"K3 prefill: no op exposes the stream entering layer {layer}"
                )
        return sources

    def _stream_copy_op(self, window: int) -> Any:
        key = ("stream_copy", window)
        if key not in self._state_ops:
            self._state_ops[key] = register_op(
                f"pallas::k3_prefill_stream_copy_w{window}",
                self.mesh,
                lambda stream: (stream * jnp.ones((), stream.dtype),),
                (P(AXIS),),
                (P(AXIS),),
                export_key=repr(("stream_copy", window)),
            )
        return self._state_ops[key]

    def run_packed(
        self,
        shard: torch.Tensor,
        extent: torch.Tensor,
        segments: torch.Tensor,
        recurrent: torch.Tensor,
        conv: torch.Tensor,
        pools: list[torch.Tensor],
        ids: torch.Tensor,
        local: torch.Tensor,
        ring: Any = None,
        index: torch.Tensor | None = None,
        taps: Sequence[int] = (),
    ):
        """Prefill a packed window: ``shard`` [1, W/32] this rank's token
        ids (its SP stripes, :meth:`sp_order`), ``extent`` [1] the end of
        the last sequence, ``segments`` the descriptor,
        ``recurrent``/``conv`` [1, 69, slots, ...] the incoming KDA states
        (donated; ``slots`` the window's :meth:`window_slots`), ``pools`` the
        24 MLA layers' unified pools (MLA layer m's at m), ``ids`` [1, 1 +
        ...] this rank's prefix page count then its prefix pages end to end
        and ``local`` [1, 2 * slots] each sequence's base and token count in
        them. Returns ``(logits [slots, VOCAB], latents [1, 24, W, 576],
        recurrent, conv, recurrent_at, conv_at)`` (the states after each
        sequence and at its checkpoint).
        ``ring(blocks, prefix, middle, streams)`` (the DSpark ring's update or
        the MLA draft's context latents, if any) runs on the residual streams
        before the final op consumes them; ``streams`` maps each of ``taps``
        to this rank's rows of the stream entering it (:meth:`stream_sources`).
        With ``dsa``, ``index`` is the decode-layout index-key cache (read
        only) and the window's key bytes ``[1, 24, W, 128]`` and exponents
        ``[1, 24, W]`` follow the returned states."""
        if (self.dsa is None) != (index is None):
            raise ValueError(
                "K3 prefill: Kimi-K3.1 runs with its index-key cache, Kimi-K3 without"
            )
        window = int(shard.shape[-1]) * 32
        ops = self._build(window)
        tail = (ids, local) + (() if index is None else (index,))
        wanted = self.stream_sources(taps)
        streams: dict[int, torch.Tensor] = {}

        def keep(kind: str, pair: int, stream: torch.Tensor) -> None:
            for layer, source in wanted.items():
                if source == (kind, pair):
                    streams[layer] = stream

        *state, tap3 = _stack_call(
            ops["first"],
            shard,
            extent,
            segments,
            recurrent,
            conv,
            pools[0],
            *tail,
            *self._flat("io", *self.group_weights),
        )
        keep("first", 0, tap3)
        middle = None
        for p, pair in enumerate(self._pairs):
            if ("input", p) in wanted.values():
                keep("input", p, self._stream_copy_op(window)(state[0])[0])
            *state, middle, tap = _stack_call(
                ops["group"],
                *state,
                extent,
                pair,
                segments,
                pools[2 * p + 1],
                pools[2 * p + 2],
                *tail,
                *self._flat(*self.group_weights, expert_bank=p + 1),
            )
            keep("middle", p, middle)
            keep("tap", p, tap)
        prefix, blocks, rec, hist, rec_at, hist_at, *mla_state = state
        keep("final", 0, prefix)
        if ring is not None:
            ring(blocks, prefix, middle, streams)
        logits, latents, *keys = _stack_call(
            ops["final"],
            prefix,
            blocks,
            *mla_state,
            extent,
            segments,
            pools[MLA_LAYERS - 1],
            *tail,
            *self._flat(*self.final_weights, expert_bank=12),
        )
        return (logits, latents, rec, hist, rec_at, hist_at, *keys)

    def zero_state(self) -> tuple[torch.Tensor, torch.Tensor]:
        """One sequence's zero KDA states, ``[1, 69, ...]``."""
        return (
            torch.zeros(
                (1, KDA_LAYERS, 3, 128, 128), dtype=torch.float32, device="tpu"
            ),
            torch.zeros(
                (1, KDA_LAYERS, 3, 3, 3, 128), dtype=torch.bfloat16, device="tpu"
            ),
        )

    def _state_op(self, kind: str, count: int):
        key = (kind, count)
        if key not in self._state_ops:
            if kind == "stack":

                def body(*states):
                    return (
                        jnp.stack(states[:count], axis=2),
                        jnp.stack(states[count:], axis=2),
                    )

                specs = ((P(AXIS),) * 2 * count, (P(AXIS),) * 2)
            else:

                def body(recurrent, conv):
                    return (
                        *(recurrent[:, :, s] for s in range(count)),
                        *(conv[:, :, s] for s in range(count)),
                    )

                specs = ((P(AXIS),) * 2, (P(AXIS),) * 2 * count)
            self._state_ops[key] = register_op(
                f"pallas::k3_prefill_{kind}_states_{count}",
                self.mesh,
                body,
                *specs,
                export_key=repr(("states", kind, count)),
            )
        return self._state_ops[key]

    def sp_order(self, window: int) -> np.ndarray:
        """The window's token indices in rank-major SP ownership order (each
        rank holds 64-row stripes of every 2048-token block; one window / 32-row
        stripe under 2048 tokens)."""
        return self._kernels.sp_order(window)

    def stack_states(
        self, states: list[tuple[torch.Tensor, torch.Tensor]]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Sequences' ``[1, 69, ...]`` KDA states -> the packed ``[1, 69, n,
        ...]`` incoming states of :meth:`run_packed` (new tensors: only op
        outputs reach an op, as torch views would compile new executables)."""
        return tuple(
            self._state_op("stack", len(states))(
                *(r for r, _ in states), *(c for _, c in states)
            )
        )

    def split_states(
        self, recurrent: torch.Tensor, conv: torch.Tensor
    ) -> list[tuple[torch.Tensor, torch.Tensor]]:
        """The inverse of :meth:`stack_states`."""
        count = int(recurrent.shape[2])
        out = self._state_op("split", count)(recurrent, conv)
        return list(zip(out[:count], out[count:]))


def _own_pages(table):
    """``(pages, count)``: the window pages this rank writes (the rest of its
    ``table`` aims at the null block), in the first ``count`` slots. Kimi-K3.1's
    commits loop over these; Kimi-K3's over every page of ``table``."""
    return (
        jnp.nonzero(table, size=table.shape[0], fill_value=0)[0].astype(jnp.int32),
        jnp.sum(table != 0).astype(jnp.int32),
    )


class PoolWriter:
    """Writes packed windows' latent pages and KDA states into vLLM's unified
    pools, and reads KDA states back (a prefix hit's).

    ``raw_pools`` are the distinct pool tensors (``layout.cache_layout()``);
    ``mla_raw[m]`` / ``kda_raw[c]`` index them for MLA layer ``m`` and the
    ``c``-th KDA layer with a KV cache group, and ``kda_segments`` place each
    KDA state in those layers' blocks (``pools.bind_raw_pools``). KDA heads
    are written in vLLM TP-rank order (``state_perm``, from the kernel's mesh
    order) and read back in mesh order. ``index``: Kimi-K3.1's index-key cache
    (``pools.index_raw_cache``, the decoder's layout), written with the
    latents and copied with the pools' blocks.
    """

    def __init__(
        self,
        mesh,
        rank: int,
        raw_pools: list[torch.Tensor],
        mla_raw: list[int],
        kda_raw: list[int],
        state_perm: list[tuple[int, int]] | None,
        index: torch.Tensor | None = None,
        *,
        kda_segments: Sequence[tuple[StateSegment, ...]],
    ) -> None:
        self.mesh, self.rank = mesh, rank
        self.raw_pools = raw_pools
        from vllm_torchtpu.megakernel.kimi_k3.kernels.dsa_cache import index_block_shape
        from vllm_torchtpu.megakernel.kimi_k3.layout import cache_layout

        self.layout = cache_layout(str(raw_pools[0].dtype))
        self.index = index
        if index is not None:
            shape = (
                raw_pools[0].shape[0],
                MLA_LAYERS,
                *index_block_shape(self.layout.tokens_per_block),
            )
            if tuple(index.shape) != shape or index.dtype != torch.uint8:
                raise RuntimeError(
                    f"K3 prefill: expected the index-key cache {shape} uint8; found "
                    f"{tuple(index.shape)} {index.dtype}"
                )
        self.mla_raw, self._kda_raw = tuple(mla_raw), tuple(kda_raw)
        # Block columns per sequence: one per KDA layer with a KV cache group.
        self.kda_columns = len(self._kda_raw)
        self._kda_segments = tuple(kda_segments)
        # Where each sequence's DSpark ring is (pools.pool_ring_sites).
        self.ring_sites: tuple[RingSite, ...] = ()
        self._perm = (
            None
            if state_perm is None
            else tuple((int(a), int(b)) for a, b in state_perm)
        )
        self._ops: dict[Any, Any] = {}

    def mla_pools(self) -> list[torch.Tensor]:
        """The 24 MLA layers' pools, MLA layer m's at m."""
        return [self.raw_pools[self.mla_raw[m]] for m in range(MLA_LAYERS)]

    def _pools(self) -> list[torch.Tensor]:
        """The tensors a block copy covers: the unified pools, then the
        index-key cache (its axis 0 is the block id too)."""
        return self.raw_pools + ([] if self.index is None else [self.index])

    def _adopt(self, new, olds=None) -> list[torch.Tensor]:
        new = [new] if isinstance(new, torch.Tensor) else list(new)
        for old, fresh in zip(olds or self.raw_pools, new, strict=True):
            if fresh is not old:
                # Donated in place: keep the connector's tensor identity.
                old.set_(fresh)
        return self.raw_pools

    def copy_blocks(self, pairs: list[tuple[int, int]]) -> list[torch.Tensor]:
        """Block ``dst`` of every pool becomes a copy of block ``src``: vLLM's
        copy-on-write for a prefix hit ending inside a cached block (each rank
        copies its own slice of the shared block id). ``COPY_PAIRS`` pairs
        per call; spare slots copy the null block onto itself."""
        for first in range(0, len(pairs), COPY_PAIRS):
            chunk = list(pairs[first : first + COPY_PAIRS])
            if self.index is not None:
                chunk = _copy_order(chunk)
            chunk += [(0, 0)] * (COPY_PAIRS - len(chunk))
            source = torch.tensor([a for a, _ in chunk], dtype=torch.int32).to("tpu")
            destination = torch.tensor([b for _, b in chunk], dtype=torch.int32).to(
                "tpu"
            )
            self._adopt(
                self._copy_op()(*self._pools(), source, destination), self._pools()
            )
        return self.raw_pools

    def _copy_op(self) -> Any:
        if "copy" not in self._ops:
            num_raw = len(self._pools())
            # A scatter over the uint8 index-key cache holds a program temp the
            # size of that cache (about 15% of the KV bytes); copying the pairs
            # in turn holds none.
            in_turn = self.index is not None

            def body(*args):
                raws, source, destination = (
                    args[:num_raw],
                    args[num_raw],
                    args[num_raw + 1],
                )
                if not in_turn:
                    return tuple(raw.at[destination].set(raw[source]) for raw in raws)
                return jax.lax.fori_loop(
                    0,
                    COPY_PAIRS,
                    lambda i, raws: tuple(
                        jax.lax.dynamic_update_index_in_dim(
                            raw, raw[source[i]], destination[i], 0
                        )
                        for raw in raws
                    ),
                    raws,
                )

            self._ops["copy"] = register_op(
                f"pallas::k3_prefill_copy_blocks_r{num_raw}",
                self.mesh,
                body,
                (P(AXIS),) * num_raw + (P(), P()),
                (P(AXIS),) * num_raw,
                donate_argnums=tuple(range(num_raw)),
                export_key=repr(("copy_blocks", num_raw, COPY_PAIRS, in_turn)),
            )
        return self._ops["copy"]

    def _write_kda(self, raws: list, recurrent, conv, kda_blocks, count: int) -> list:
        """(inside an op) ``count`` sequences' KDA states, ``[69, count,
        ...]``, into ``kda_blocks`` ``[count * kda_columns]`` (each sequence's
        blocks in turn; unused sequences aim at the null block)."""
        blocks = kda_blocks.reshape(count, self.kda_columns)
        for k, segments in enumerate(self._kda_segments):
            write_kda_state(
                raws,
                segments,
                lambda c: blocks[:, c],
                recurrent[k].reshape(count, -1),
                conv[k].reshape(count, -1).astype(jnp.bfloat16),
            )
        return raws

    def write_packed(
        self,
        latents,
        recurrent,
        conv,
        recurrent_at,
        conv_at,
        table: torch.Tensor,
        kda_blocks: torch.Tensor,
        blocks_at: torch.Tensor,
        rings: tuple[list, list] | None = None,
        keys: Sequence[torch.Tensor] = (),
    ) -> list[torch.Tensor]:
        """A packed window's writes (:meth:`PrefillProgram.run_packed`'s
        outputs): window page ``p``'s latent rows (with ``keys``, Kimi-K3.1's
        key bytes and exponents, its index page too) into block ``table[0, p]``
        (``[1, W / page]``, this rank's own table: the null block for pages it
        does not own or not to write), then sequence ``s``'s KDA states at its
        checkpoint into ``blocks_at[s * C:(s + 1) * C]`` and its final ones
        into ``kda_blocks[s * C:...]`` (``C``: ``kda_columns``). Only the
        first ``len(kda_blocks) // C`` slots' states are written
        (:func:`live_slots`: the window's used ones, rounded up); the rest of
        the window's slots are unused. ``rings``: each of those sequences'
        DSpark ring ``(cache, meta)`` after the window and at its checkpoint
        (:meth:`PrefillRing.update`), written with the states."""
        window, slots = int(latents.shape[2]), int(recurrent.shape[2])
        count = int(kda_blocks.shape[0]) // self.kda_columns
        self._adopt(
            self._write_op(window, slots, count)(
                latents,
                recurrent,
                conv,
                recurrent_at,
                conv_at,
                *self.raw_pools,
                table,
                kda_blocks,
                blocks_at,
            )
        )
        if keys:
            if self.index is None:
                raise RuntimeError("K3 prefill: index keys without an index-key cache")
            self._adopt(self._index_op(window)(*keys, self.index, table), [self.index])
        if rings is not None:
            after, at = rings
            self._write_rings(at[:count], blocks_at)
            self._write_rings(after[:count], kda_blocks)
        return self.raw_pools

    def _index_op(self, window: int) -> Any:
        """``(key bytes [1, 24, W, 128], exponents [1, 24, W], index, table) ->
        index``: window page ``p``'s index page into ``index[table[p], m]``
        (``dsa_prefill.commit_index_pages``)."""
        key = ("index", window)
        if key not in self._ops:
            from vllm_torchtpu.megakernel.kimi_k3.kernels import dsa_prefill

            page_tokens = self.layout.tokens_per_block

            def body(key_bytes, exponents, index, table):
                return (
                    dsa_prefill.commit_index_pages(
                        index,
                        key_bytes[0],
                        exponents[0],
                        table[0],
                        page_tokens,
                        own_pages=_own_pages(table[0]),
                    ),
                )

            self._ops[key] = register_op(
                f"pallas::k3_prefill_write_index_w{window}",
                self.mesh,
                body,
                (P(AXIS),) * 4,
                (P(AXIS),),
                donate_argnums=(2,),
                export_key=repr(("write_index", window, page_tokens)),
            )
        return self._ops[key]

    def _write_op(self, window: int, slots: int, count: int) -> Any:
        """:meth:`write_packed`'s op for a ``window`` of ``slots`` sequence
        slots writing the first ``count`` of them."""
        key = ("write", window, slots, count)
        if key not in self._ops:
            num_raw, mla_raw, perm, pages = (
                len(self.raw_pools),
                self.mla_raw,
                self._perm,
                window // self.layout.tokens_per_block,
            )

            def body(latents, recurrent, conv, recurrent_at, conv_at, *rest):
                raws = list(rest[:num_raw])
                table, kda_blocks, blocks_at = rest[num_raw:]
                table = table[0]
                latents = latents[0]
                # The live slots only: unused ones would go to the null block.
                recurrent, conv, recurrent_at, conv_at = (
                    x[0, :, :count] for x in (recurrent, conv, recurrent_at, conv_at)
                )
                if perm is not None:
                    recurrent, conv, recurrent_at, conv_at = (
                        jax.lax.ppermute(x, AXIS, perm)
                        for x in (recurrent, conv, recurrent_at, conv_at)
                    )
                own = None if self.index is None else _own_pages(table)
                for m in range(MLA_LAYERS):
                    index = mla_raw[m]
                    rows = (
                        jnp.pad(latents[m], ((0, 0), (0, 64)))
                        .astype(raws[index].dtype)
                        .reshape(pages, *self.layout.block_shape)
                    )

                    def write_page(i, pool, rows=rows):
                        p = i if own is None else own[0][i]
                        return jax.lax.dynamic_update_index_in_dim(
                            pool,
                            jax.lax.dynamic_index_in_dim(rows, p, keepdims=False),
                            table[p],
                            axis=0,
                        )

                    raws[index] = jax.lax.fori_loop(
                        0, pages if own is None else own[1], write_page, raws[index]
                    )
                # Checkpoints first (a sequence without one aims it at the null block).
                raws = self._write_kda(raws, recurrent_at, conv_at, blocks_at, count)
                raws = self._write_kda(raws, recurrent, conv, kda_blocks, count)
                return tuple(raws)

            self._ops[key] = register_op(
                f"pallas::k3_prefill_write_pool_packed{slots}_{count}_r{num_raw}_w{window}_ranked",
                self.mesh,
                body,
                (P(AXIS),) * (6 + num_raw) + (P(),) * 2,
                (P(AXIS),) * num_raw,
                donate_argnums=tuple(range(5, 5 + num_raw)),
                export_key=repr(
                    (
                        "write_pool_packed",
                        self.layout,
                        window,
                        slots,
                        count,
                        self.mla_raw,
                        self._kda_raw,
                        self._perm,
                    )
                ),
            )
        return self._ops[key]

    def _write_rings(self, rings: list, blocks: torch.Tensor) -> list[torch.Tensor]:
        """Each sequence's DSpark ring ``(cache, meta)`` into ``ring_sites``
        (``blocks`` ``[n * kda_columns]``). Its own op: with the window's other
        writes, 16 sequences' rings would exceed the 64 arguments a torch op
        takes."""
        return self._adopt(
            self._rings_op(len(rings))(
                *self._ring_pools(),
                blocks,
                *(cache for cache, _ in rings),
                *(meta for _, meta in rings),
            ),
            self._ring_pools(),
        )

    def _ring_pools(self) -> list[torch.Tensor]:
        """The tensors the DSpark rings' sites are in: the unified pools, and
        with packed KDA states the index-key cache."""
        if self.kda_columns == len(self._kda_segments):
            return self.raw_pools
        return self._pools()

    def _rings_op(self, count: int) -> Any:
        key = ("write_rings", count)
        if key not in self._ops:
            num_raw, perm = len(self.raw_pools), self._perm
            num_pools = len(self._ring_pools())
            columns, sites = self.kda_columns, self.ring_sites
            (dspark,) = kernel_modules("dspark")
            fp8 = active_config().draft_ring_fp8

            def body(*args):
                raws = list(args[:num_raw])
                index = args[num_raw] if num_pools > num_raw else None
                blocks = args[num_pools].reshape(count, columns)
                caches = args[num_pools + 1 : num_pools + 1 + count]
                metas = args[num_pools + 1 + count :]
                caches = jnp.stack([cache[0] for cache in caches])
                parity = jax.lax.axis_index(AXIS) % 2  # kernel rank order
                packed = dspark.pack_ring_halves(caches, jnp.stack(metas), parity, fp8)
                if perm is not None:
                    packed = jax.lax.ppermute(packed, AXIS, perm)
                raws, index = write_ring(
                    raws,
                    index,
                    sites,
                    packed.reshape(count, -1, packed.shape[-1]),
                    lambda column: blocks[:, column],
                )
                return (*raws, *([] if index is None else [index]))

            self._ops[key] = register_op(
                f"pallas::k3_prefill_write_rings{count}_r{num_pools}_halves",
                self.mesh,
                body,
                (P(AXIS),) * num_pools + (P(),) + (P(AXIS),) * count + (P(),) * count,
                (P(AXIS),) * num_pools,
                donate_argnums=tuple(range(num_pools)),
                export_key=repr(
                    ("write_rings", self.layout, count, sites, self._perm)
                    + (("fp8_ring",) if fp8 else ())
                ),
            )
        return self._ops[key]

    def read_rings(
        self, draft_config: Any, kda_blocks: torch.Tensor, lengths: list[int]
    ) -> list[tuple[torch.Tensor, torch.Tensor]]:
        """The DSpark rings at the sites of ``kda_blocks`` (``[n *
        kda_columns]``, a prefix hit's state blocks per sequence) for
        ``lengths`` tokens, in mesh order: ``(cache, meta)`` per sequence --
        an empty ring covering the length where the blocks hold none for it."""
        sequences = len(lengths)
        out = self._read_rings_op(draft_config, sequences)(
            *self._ring_pools(),
            kda_blocks,
            torch.tensor(lengths, dtype=torch.int32).to("tpu"),
        )
        return list(zip(out[:sequences], out[sequences:], strict=True))

    def _read_rings_op(self, draft_config: Any, sequences: int) -> Any:
        key = ("read_rings", sequences)
        if key not in self._ops:
            (dspark,) = kernel_modules("dspark")
            num_raw, c = len(self.raw_pools), draft_config
            num_pools = len(self._ring_pools())
            columns, sites = self.kda_columns, self.ring_sites
            shape = (sequences, dspark.RING_STATE_LAYERS, dspark.RING_BLOCK_ROWS, -1)
            fp8 = active_config().draft_ring_fp8
            perm = (
                None
                if self._perm is None
                else tuple((dst, src) for src, dst in self._perm)
            )

            def body(*args):
                raws = args[:num_raw]
                index = args[num_raw] if num_pools > num_raw else None
                blocks = args[num_pools].reshape(sequences, columns)
                lengths = args[num_pools + 1]
                packed = read_ring(
                    raws,
                    index,
                    sites,
                    lambda column: blocks[:, column],
                    dspark.RING_STATE_LAYERS * dspark.RING_BLOCK_ROWS,
                    dtype=jnp.int32 if fp8 else jnp.bfloat16,
                ).reshape(shape)
                if perm is not None:
                    packed = jax.lax.ppermute(packed, AXIS, perm)
                partner = dspark.ring_partner(packed, AXIS)
                parity = jax.lax.axis_index(AXIS) % 2
                out = [
                    dspark.unpack_ring_bf16(
                        c, packed[s], partner[s], parity, lengths[s], fp8=fp8
                    )
                    for s in range(sequences)
                ]
                caches = jnp.stack([cache for cache, _ in out])
                return (
                    *(caches[s][None] for s in range(sequences)),
                    *(meta for _, meta in out),
                )

            self._ops[key] = register_op(
                f"pallas::k3_prefill_read_rings_r{num_pools}_s{sequences}",
                self.mesh,
                body,
                (P(AXIS),) * num_pools + (P(), P()),
                (P(AXIS),) * sequences + (P(),) * sequences,
                export_key=repr(
                    ("read_rings", sequences, sites, perm, dataclasses.astuple(c))
                    + (("fp8_ring",) if fp8 else ())
                ),
            )
        return self._ops[key]

    def read_states(
        self, kda_blocks: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """KDA states: ``kda_blocks`` ``[n * kda_columns]`` (each sequence's
        blocks in turn) -> ``[1, 69, n, ...]`` recurrent and conv states in
        mesh order."""
        sequences = int(kda_blocks.shape[0]) // self.kda_columns
        recurrent, conv = self._read_states_op(sequences)(*self.raw_pools, kda_blocks)
        return recurrent, conv

    def _read_states_op(self, sequences: int) -> Any:
        key = ("read", sequences)
        if key not in self._ops:
            num_raw, kda_segments = len(self.raw_pools), self._kda_segments
            columns = self.kda_columns
            perm = (
                None
                if self._perm is None
                else tuple((dst, src) for src, dst in self._perm)
            )

            def body(*args):
                raws, blocks = (
                    args[:num_raw],
                    args[num_raw].reshape(sequences, columns),
                )
                recurrent, conv = [], []
                for segments in kda_segments:
                    ssm, taps = read_kda_state(raws, segments, lambda c: blocks[:, c])
                    recurrent.append(ssm[:, : 3 * 128 * 128].reshape(-1, 3, 128, 128))
                    conv.append(taps[:, : 3 * 3 * 3 * 128].reshape(-1, 3, 3, 3, 128))
                recurrent, conv = jnp.stack(recurrent), jnp.stack(conv)
                if perm is not None:
                    recurrent = jax.lax.ppermute(recurrent, AXIS, perm)
                    conv = jax.lax.ppermute(conv, AXIS, perm)
                return recurrent[None], conv[None]

            self._ops[key] = register_op(
                f"pallas::k3_prefill_read_states_r{num_raw}_s{sequences}",
                self.mesh,
                body,
                (P(AXIS),) * num_raw + (P(),),
                (P(AXIS),) * 2,
                export_key=repr(("read_states", sequences, self._kda_raw, perm)),
            )
        return self._ops[key]


@dataclasses.dataclass
class _Request:
    """A request between its scheduler steps. Its earlier tokens' MLA pages
    are in the pool (the request owns them for its life); its KDA state is
    kept here -- vLLM's ``align`` mode frees a step's state block two steps
    later, before a skipped step's successor would read it."""

    req_id: str
    # tokens computed before its first step: their pages are in the pool already
    first_cached: int
    start: int  # tokens computed so far (block-aligned until the prompt is done)
    # KDA state after ``start``, [1, 69, ...]; None: zero.
    state: tuple[torch.Tensor, torch.Tensor] | None = None
    # Skipped partial steps: (end, KDA state blocks vLLM assigned the state after
    # ``end``).
    skipped: list = dataclasses.field(default_factory=list)
    # The DSpark ring after ``start`` (draft_ring.PrefillRing): (cache, meta).
    ring: tuple[torch.Tensor, torch.Tensor] | None = None


class KimiPrefiller:
    """The prefill role's program (:class:`MegakernelProgram`; see the module
    docstring)."""

    def __init__(
        self,
        config: MegakernelEngineConfig,
        presharded: Path,
        draft_checkpoint: Path | None = None,
        *,
        tp_rank: int,
    ) -> None:
        self.config = config
        self.page_tokens = config.block_size
        self.presharded = Path(presharded)
        self.cp_rank = tp_rank % config.decode_context_parallel_size
        budget = config.max_num_batched_tokens
        windows = prefill_windows(budget, config.max_model_len)
        # The most prefix tokens a window's sequences may hold in all (a
        # multiple of 4096), and a rank's share of them: 1/32 plus a page of
        # rounding slack per sequence, in multiples of 1024.
        capacity = max(windows[-1], -(-config.max_model_len // 4096) * 4096)
        self.cp_capacity = (
            -(-(capacity // DCP_SIZE + SLOTS * self.page_tokens) // 1024) * 1024
        )
        self.slots = min(config.max_num_seqs, SLOTS)
        self.program = PrefillProgram(
            windows,
            capacity,
            self.slots,
            self.page_tokens,
            dsa=config.dsa,
            synthetic_indexer=config.synthetic_indexer,
        )
        self.rank = self.program.rank
        self._requests: dict[str, _Request] = {}
        self._zero_pair: tuple[torch.Tensor, torch.Tensor] | None = None
        self._writer: PoolWriter | None = None
        # The pool on the device of TP rank q must hold kernel rank q's KDA
        # heads: the inverse of the decode importer's permutation.
        perm = tp_rank_permutation(tp_rank, self.rank)
        self._state_perm = None if perm is None else [(dst, src) for src, dst in perm]
        self._mla_group = 0
        self._kda_groups: list[tuple[int, int]] = []
        self._zero_logits: torch.Tensor | None = None
        self._loaded = False
        # With the DSpark speculator: each request's draft ring, computed from
        # the windows' residual streams and written with its KDA state.
        self.ring = None
        # With the MLA DSpark draft (Inferact/Kimi-K3-DSpark): each window's
        # draft context latents, written to the draft's KV cache layers.
        self.draft_latents = None
        if draft_checkpoint is not None:
            (mla,) = kernel_modules("dspark_mla")
            if mla.is_mla_draft(Path(draft_checkpoint)):
                from vllm_torchtpu.megakernel.kimi_k3.draft_mla_prefill import (
                    PrefillDraftLatents,
                )

                self.draft_latents = PrefillDraftLatents(
                    self.program.mesh,
                    self.rank,
                    AXIS,
                    Path(draft_checkpoint),
                    self.presharded,
                    config.max_model_len,
                )
                self.program.stream_sources(self.draft_latents.tapped)
            else:
                from vllm_torchtpu.megakernel.kimi_k3.draft_ring import PrefillRing

                self.ring = PrefillRing(
                    self.program.mesh,
                    self.rank,
                    AXIS,
                    draft_checkpoint,
                    self.presharded,
                )

    def _taps(self) -> tuple[int, ...]:
        """The layers whose entering streams the draft's latents or ring read."""
        if self.draft_latents is not None:
            return self.draft_latents.tapped
        return () if self.ring is None else self.ring.tapped

    def load_weights(self, shared: Mapping[str, torch.Tensor] | None = None) -> None:
        """Load once; ``shared``: device tensors to use instead of reading
        those families (see :meth:`PrefillProgram.load_weights`)."""
        if self._loaded:
            return
        started = time.perf_counter()
        self.program.load_weights(self.presharded, shared)
        if self.ring is not None:
            self.ring.load_weights()
        if self.draft_latents is not None:
            self.draft_latents.load_weights()
        self._loaded = True
        if self.rank == 0:
            logger.info(
                "K3 prefill: weights resident in %.1f s",
                time.perf_counter() - started,
            )

    def bind_kv_caches(
        self, caches: Mapping[str, torch.Tensor], groups: Sequence[KVGroup]
    ) -> None:
        """Write vLLM's unified pools; ``groups`` say which block-table row
        holds a request's MLA pages and where each KDA layer's state blocks
        are."""
        self.load_weights()
        raw_pools, mla_raw, kda_raw, mla_names, kda_names, kda_segments = (
            bind_raw_pools(caches, self.config.kv_cache_dtype)
        )
        index = index_raw_cache(caches)
        if (index is None) != (self.config.dsa is None):
            raise RuntimeError(
                "K3 prefill: Kimi-K3.1 needs its index-key cache, Kimi-K3 has none"
            )
        self._writer = PoolWriter(
            self.program.mesh,
            self.rank,
            raw_pools,
            mla_raw,
            kda_raw,
            self._state_perm,
            index,
            kda_segments=kda_segments,
        )
        if self.draft_latents is not None:
            self.draft_latents.bind(draft_raw_pools(caches))
        of = {name: g for g, group in enumerate(groups) for name in group.layer_names}
        mla_groups = {of[n] for n in mla_names if n in of}
        if len(mla_groups) != 1:
            raise RuntimeError(
                "K3 prefill: the MLA layers are in "
                f"KV cache groups {sorted(mla_groups)}"
            )
        self._mla_group = mla_groups.pop()
        missing = [n for n in kda_names if n not in of]
        if missing:
            raise RuntimeError(
                f"K3 prefill: KDA layers {missing[:3]}... are in no KV cache group"
            )
        self._kda_groups = [(of[n], int(groups[of[n]].block_size)) for n in kda_names]
        if self.ring is not None:
            self._writer.ring_sites = pool_ring_sites(
                kda_raw,
                kda_segments,
                [g for g, _ in self._kda_groups],
                mla_raw,
                index,
                self.ring.config,
            )

    def _zeros(self) -> torch.Tensor:
        if self._zero_logits is None:
            self._zero_logits = torch.zeros((1, VOCAB), dtype=torch.float32).to("tpu")
        return self._zero_logits

    # ------------------------------------------------------------ steps
    def step(self, step_input: StepInput) -> StepOutput:
        """One prefill step. Requests that finish their prompt get their first
        token, chosen in the op (``[requests, 1]``; -1 for the others)."""
        if self._writer is None:
            raise RuntimeError(
                "K3 prefill: a request arrived before the KV pools were bound"
            )
        rows, copies = step_input.requests, step_input.copies
        if copies:
            # vLLM's copy-on-write block copies (a prefix hit ending inside a
            # cached block gets a private copy of it), before the windows that
            # read the copies as their prefix.
            pairs = [(int(src), int(dst)) for src, dst in copies]
            self._writer.copy_blocks(pairs)
            if self.draft_latents is not None:
                self.draft_latents.copy_blocks(pairs, COPY_PAIRS)
        for req in step_input.finished:
            self._requests.pop(req, None)
        largest = self.program.windows[-1]
        work, hits = [], []
        for i, row in enumerate(rows):
            if row.scheduled <= 0:
                continue
            req, total, cached, prompt = (
                row.req_id,
                row.end,
                row.computed,
                row.num_prompt_tokens,
            )
            state = self._requests.get(req)
            expected = (
                None
                if state is None
                else (state.skipped[-1][0] if state.skipped else state.start)
            )
            if state is None or cached != expected:
                # New (or resumed after preemption): from a block-aligned hit, else
                # from token 0.
                state = _Request(
                    req, cached, cached if cached % self.page_tokens == 0 else 0
                )
                self._requests[req] = state
                if state.start:
                    hits.append((i, state))
            if skips_step(
                cached, total, prompt, state.start, largest, self.page_tokens * DCP_SIZE
            ):
                state.skipped.append(
                    (
                        total,
                        self._blocks(
                            kda_blocks_at_length(
                                row.block_tables, self._kda_groups, total
                            )
                        ),
                    )
                )
                continue
            stops = dict(state.skipped)
            state.skipped = []
            work.append(
                (
                    i,
                    state,
                    plan_pieces(
                        i, state.start, total, list(stops), largest, self.page_tokens
                    ),
                    stops,
                    total >= prompt,
                )
            )
        self._read_hit_states(rows, hits)
        logits: dict[int, torch.Tensor] = {}
        by_row = {i: (state, stops) for i, state, _, stops, _ in work}
        for wave in range(max((len(pieces) for _, _, pieces, _, _ in work), default=0)):
            pieces = [p[wave] for _, _, p, _, _ in work if len(p) > wave]
            last = {i for i, _, p, _, _ in work if len(p) == wave + 1}
            for window, members in pack_windows(
                pieces, self.program.windows, self.slots, self.program.capacity
            ):
                out = self._run_window(rows, by_row, window, members)
                for s, (piece, _) in enumerate(members):
                    if piece.row in last:
                        logits[piece.row] = out[s : s + 1]
        done = {i for i, _, _, _, finishes in work if finishes}
        for i, state, _, _, finishes in work:
            if finishes:
                del self._requests[state.req_id]
        return StepOutput(self._first_tokens(rows, logits, done))

    def _blocks(self, values: np.ndarray) -> torch.Tensor:
        return torch.from_numpy(np.ascontiguousarray(values, np.int32)).to("tpu")

    def _first_tokens(
        self,
        rows: Sequence[RequestInput],
        logits: dict[int, torch.Tensor],
        done: set[int],
    ) -> torch.Tensor:
        """The first token of each row that finished its prompt (``[rows,
        1]``, -1 elsewhere), chosen by :meth:`_sampler_op` on the rows'
        logits (padded to ``max_num_seqs`` rows: one compiled op)."""
        count = self.config.max_num_seqs
        if len(rows) > count:
            raise RuntimeError(
                f"K3 prefill: {len(rows)} rows exceed max_num_seqs {count}"
            )
        stacked = torch.cat(
            [logits.get(i, self._zeros()) for i in range(len(rows))]
            + [self._zeros()] * (count - len(rows))
        )
        params = np.zeros((count, 5), np.int32)
        params[:, 1] = np.float32(1).view(np.int32)
        for i, row in enumerate(rows):
            temperature, top_p, top_k, seed = row.sampling.as_tuple()
            params[i] = (
                np.float32(temperature).view(np.int32),
                np.float32(top_p).view(np.int32),
                top_k,
                seed & 0x7FFFFFFF,
                max(row.end - 1, 0),
            )
        sampled = any(row.sampling.temperature > 0 for row in rows)
        (tokens,) = self._sampler_op(sampled)(
            stacked, torch.from_numpy(params).to("tpu")
        )
        keep = torch.tensor([i in done for i in range(count)], dtype=torch.bool).to(
            "tpu"
        )
        return torch.where(keep, tokens, torch.full_like(tokens, -1))[
            : max(len(rows), 1), None
        ]

    def _sampler_op(self, sampled: bool) -> Any:
        """``(logits [n, VOCAB] replicated, params [n, 5]) -> tokens [n]``:
        greedy, or with ``sampled`` each row with a temperature drawn from
        its distribution (the decoder's in-op sampling, :mod:`sampling`, on
        its ``tp`` mesh: the same devices in the same order)."""
        key = ("sampler", sampled)
        if key in self.program._ops:
            return self.program._ops[key]
        from vllm_torchtpu.megakernel.kimi_k3 import sampling

        width = VOCAB // TP_SIZE

        def body(logits, params):
            rank = jax.lax.axis_index(sampling.AXIS)
            local = jax.lax.dynamic_slice_in_dim(logits, rank * width, width, axis=1)
            chosen = sampling.greedy(local)
            if sampled:
                temperature, top_p = _as_float(params[:, 0]), _as_float(params[:, 1])
                draws = sampling.sample_rows(
                    local,
                    jnp.where(temperature > 0, temperature, 1.0),
                    top_p,
                    params[:, 2],
                    params[:, 3],
                    params[:, 4],
                )
                chosen = jnp.where(temperature > 0, draws, chosen)
            return (chosen.astype(jnp.int32),)

        name = f"pallas::k3_prefill_first_token{'_sampled' if sampled else ''}"
        self.program._ops[key] = register_op(
            name,
            kernel_mesh(sampling.AXIS, TP_SIZE)[0],
            body,
            (P(), P()),
            (P(),),
            export_key=repr(key),
        )
        return self.program._ops[key]

    def _read_hit_states(self, rows: Sequence[RequestInput], hits: list) -> None:
        """The KDA states at new requests' prefix-cache hits, from the blocks
        vLLM's ``align`` mode keeps for them (up to ``slots`` per read)."""
        for first in range(0, len(hits), self.slots):
            chunk = hits[first : first + self.slots]
            blocks = [
                self._blocks(
                    kda_blocks_at_column(
                        rows[i].block_tables,
                        self._kda_groups,
                        state.start // self.page_tokens - 1,
                    )
                )
                for i, state in chunk
            ]
            blocks += [self._zero_blocks()] * (self.slots - len(chunk))
            recurrent, conv = self._writer.read_states(torch.cat(blocks))
            for (_, state), pair in zip(
                chunk, self.program.split_states(recurrent, conv)
            ):
                state.state = pair
            if self.ring is not None:
                assert self._writer is not None
                lengths = [state.start for _, state in chunk]
                lengths += [0] * (self.slots - len(chunk))
                rings = self._writer.read_rings(
                    self.ring.config, torch.cat(blocks), lengths
                )
                for (_, state), ring in zip(chunk, rings, strict=False):
                    state.ring = ring

    def _zero_blocks(self) -> torch.Tensor:
        return torch.zeros(len(self._kda_groups), dtype=torch.int32).to("tpu")

    def _zero_state(self) -> tuple[torch.Tensor, torch.Tensor]:
        # Only ever an input of stack_states (not donated): one pair serves all.
        if self._zero_pair is None:
            self._zero_pair = self.program.zero_state()
        return self._zero_pair

    def _run_window(
        self, rows: Sequence[RequestInput], by_row, window: int, members
    ) -> torch.Tensor:
        """One packed window: run it on the members' prefixes, write each
        member's pages (from its first uncached one) and KDA states (final,
        and at its checkpoint), keep its state. Returns the ``[slots,
        VOCAB]`` logits (the window's slots)."""
        count, local = self.program.window_slots(window), window // 32
        tokens = np.full(window, -1, np.int32)
        offsets, lengths, checkpoints, bases, cached = [], [], [], [], []
        states, finals, ats = [], [], []
        base = 0
        for piece, offset in members:
            state, stops = by_row[piece.row]
            if piece.start % self.page_tokens:
                # Its window pages would land shifted in the pool: corrupt caches.
                raise RuntimeError(
                    f"K3 prefill: request {state.req_id} continues mid-page at "
                    f"token {piece.start}; windows need page-aligned chunks "
                    "(vllm_torchtpu's Mamba split patch aligns them)"
                )
            row = rows[piece.row]
            tokens[offset : offset + piece.length] = np.asarray(
                row.token_ids[piece.start : piece.end], np.int32
            )
            offsets.append(offset)
            lengths.append(piece.length)
            checkpoints.append(0 if piece.stop is None else piece.stop - piece.start)
            bases.append(base)
            cached.append(piece.start)
            base += piece.start // self.page_tokens * self.page_tokens
            states.append(
                state.state if state.state is not None else self._zero_state()
            )
            finals.append(
                self._blocks(
                    kda_blocks_at_length(row.block_tables, self._kda_groups, row.end)
                )
            )
            ats.append(self._zero_blocks() if piece.stop is None else stops[piece.stop])
        unused = count - len(members)
        offsets += [window] * unused
        lengths += [0] * unused
        checkpoints += [0] * unused
        bases += [base] * unused
        cached += [0] * unused
        states += [self._zero_state()] * unused
        # The pool writes cover the live slots only (live_slots).
        live = live_slots(len(members), count)
        finals += [self._zero_blocks()] * (live - len(members))
        ats += [self._zero_blocks()] * (live - len(members))
        ids, local_bases, write_table = self._cp_operands(rows, by_row, window, members)
        order = self.program.sp_order(window)  # the ranks' rows, rank-major
        ring_hook, ring_out = None, {}
        if self.draft_latents is not None:
            draft_positions = np.full(window, -1, np.int32)
            for piece, offset in members:
                draft_positions[offset : offset + piece.length] = np.arange(
                    piece.start, piece.end
                )

            def ring_hook(blocks, prefix, middle, streams):
                assert self.draft_latents is not None
                ring_out["draft"] = self.draft_latents.latents(
                    window, blocks, streams, draft_positions, order
                )

        if self.ring is not None:
            positions = np.full(window, -1, np.int32)
            sequences = np.full(window, -1, np.int32)
            ends, stops, rings = [], [], []
            for s, (piece, offset) in enumerate(members):
                state, _ = by_row[piece.row]
                positions[offset : offset + piece.length] = np.arange(
                    piece.start, piece.end
                )
                sequences[offset : offset + piece.length] = s
                ends.append(piece.end)
                stops.append(-1 if piece.stop is None else piece.stop)
                if state.ring is None:
                    state.ring = self.ring.empty(piece.start)
                rings.append(state.ring)
            ends += [-1] * unused
            stops += [-1] * unused
            rings += [self.ring.zero()] * unused
            # The ring update takes rows in ownership order.
            positions, sequences = positions[order], sequences[order]

            def ring_hook(blocks, prefix, middle, streams):
                ring_out["after"], ring_out["at"] = self.ring.update(
                    blocks, streams, positions, sequences, ends, stops, rings
                )

        recurrent, conv = self.program.stack_states(states)
        shard = (
            torch.from_numpy(tokens[order[self.rank * local : (self.rank + 1) * local]])
            .unsqueeze(0)
            .to("tpu")
        )
        extent = members[-1][1] + members[-1][0].length
        logits, latents, recurrent, conv, recurrent_at, conv_at, *keys = (
            self.program.run_packed(
                shard,
                _device_i32([extent]),
                _device_i32(offsets + lengths + checkpoints + bases + cached),
                recurrent,
                conv,
                self._writer.mla_pools(),
                ids,
                local_bases,
                ring_hook,
                index=self._writer.index,
                taps=self._taps(),
            )
        )
        self._writer.write_packed(
            latents,
            recurrent,
            conv,
            recurrent_at,
            conv_at,
            write_table,
            torch.cat(finals),
            torch.cat(ats),
            (ring_out["after"], ring_out["at"]) if "after" in ring_out else None,
            keys=keys,
        )
        if "draft" in ring_out:
            assert self.draft_latents is not None and self._writer is not None
            self.draft_latents.write(
                ring_out["draft"], write_table, self._writer.layout.block_shape
            )
        for s, ((piece, _), pair) in enumerate(
            zip(members, self.program.split_states(recurrent, conv))
        ):
            state, _ = by_row[piece.row]
            state.state, state.start = pair, piece.end
            if "after" in ring_out:
                state.ring = ring_out["after"][s]
        if self.rank == 0:
            logger.info(
                "K3 prefill: packed %d-token window: %s",
                window,
                ", ".join(
                    f"{by_row[p.row][0].req_id} {p.start}..{p.end - 1}@{o}"
                    + ("" if p.stop is None else f" ckpt {p.stop}")
                    for p, o in members
                ),
            )
        return logits

    def _cp_operands(
        self, rows: Sequence[RequestInput], by_row, window: int, members
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """This rank's context parallel operands for a packed window: its own
        prefix pages end to end (``[1, 1 + cp_capacity / page]``: count, then
        the block ids of global pages k with ``k % 32 == cp_rank``, at logical
        block ``k // 32``), each sequence's base and token count in that list
        (``[1, 2 * slots]``, the window's slots), and its page table for the
        window's writes (``[1, W / page]``: the pages it owns, the null block
        elsewhere)."""
        cp, rank = DCP_SIZE, self.cp_rank
        own, bases, counts, cursor = [], [], [], 0
        table = [0] * (window // self.page_tokens)
        for piece, offset in members:
            state, _ = by_row[piece.row]
            row = rows[piece.row].block_tables[self._mla_group]
            first = piece.start // self.page_tokens
            # Prefix pages: all whole.
            owned = [int(row[k // cp]) for k in range(rank, first, cp)]
            bases.append(cursor)
            counts.append(len(owned) * self.page_tokens)
            own += owned
            cursor += len(owned) * self.page_tokens
            # Cached pages: not rewritten.
            skip = max(state.first_cached - piece.start, 0) // self.page_tokens
            for p in range(skip, piece.rows // self.page_tokens):
                if (first + p) % cp == rank:
                    table[offset // self.page_tokens + p] = int(row[(first + p) // cp])
        unused = self.program.window_slots(window) - len(members)
        if cursor > self.cp_capacity:
            raise RuntimeError(
                f"K3 prefill: this rank's prefix share {cursor} "
                f"exceeds {self.cp_capacity}"
            )
        ids = [len(own)] + own + [0] * (self.cp_capacity // self.page_tokens - len(own))
        local = bases + [cursor] * unused + counts + [0] * unused
        # [1, n]: the rank axis the op bodies strip
        return _device_i32([ids]), _device_i32([local]), _device_i32([table])

    def compilation_calls(self) -> list:
        """The programs :meth:`warmup` runs, on shape-only operands (the
        weights and pools as they are): every window's stack ops, state
        stack/split, draft-ring update and pool writes, then the hit-state
        and ring reads, the block copy and the first-token samplers."""
        from vllm_torchtpu.megakernel.compilation import CompileCall

        program, writer, ring = self.program, self._writer, self.ring
        assert writer is not None
        pools, mla = tuple(writer.raw_pools), writer.mla_pools()
        calls, ring_writes = [], set()

        def i32(*shape):
            return torch.empty(shape, dtype=torch.int32)

        def add(op, operands, priority=0, stack=False):
            options = _stack_options() if stack else {}
            calls.append(CompileCall(op, tuple(operands), options, priority=priority))

        cache = None  # a draft ring's cache, [1, layers, window, 128] per rank
        if ring is not None:
            c = ring.config
            cache = torch.empty(
                (1, c.layers, c.window, 2 * c.head_dim), dtype=torch.bfloat16
            )
        for window in program.windows:
            count, rows = program.window_slots(window), window // 32
            ops = program._build(window)
            # Per rank: the residual streams, the packed KDA states and latents.
            stream = torch.empty((1, rows, HIDDEN_SIZE), dtype=torch.bfloat16)
            blocks = torch.empty((1, 8, rows, HIDDEN_SIZE), dtype=torch.bfloat16)
            recurrent = torch.empty(
                (1, KDA_LAYERS, count, 3, 128, 128), dtype=torch.float32
            )
            conv = torch.empty(
                (1, KDA_LAYERS, count, 3, 3, 3, 128), dtype=torch.bfloat16
            )
            latents = torch.empty((1, MLA_LAYERS, window, 576), dtype=torch.bfloat16)
            keys = ()  # Kimi-K3.1's window key bytes and exponents
            if program.dsa is not None:
                keys = (
                    torch.empty((1, MLA_LAYERS, window, 128), dtype=torch.uint8),
                    torch.empty((1, MLA_LAYERS, window), dtype=torch.uint8),
                )
            state = (stream, blocks, recurrent, conv, recurrent, conv, latents, *keys)
            extent, segments = i32(1), i32(5 * count)
            tail = (i32(1, 1 + self.cp_capacity // self.page_tokens), i32(1, 2 * count))
            tail += () if writer.index is None else (writer.index,)
            add(
                ops["first"],
                (
                    i32(1, rows),
                    extent,
                    segments,
                    recurrent,
                    conv,
                    mla[0],
                    *tail,
                    *program._flat("io", *program.group_weights),
                ),
                priority=window,
                stack=True,
            )
            add(
                ops["group"],
                (
                    *state,
                    extent,
                    i32(1),
                    segments,
                    mla[1],
                    mla[2],
                    *tail,
                    *program._flat(*program.group_weights, expert_bank=1),
                ),
                priority=window,
                stack=True,
            )
            add(
                ops["final"],
                (
                    stream,
                    blocks,
                    latents,
                    *keys,
                    extent,
                    segments,
                    mla[MLA_LAYERS - 1],
                    *tail,
                    *program._flat(*program.final_weights, expert_bank=12),
                ),
                priority=window,
                stack=True,
            )
            if keys:
                add(
                    writer._index_op(window),
                    (*keys, writer.index, i32(1, window // self.page_tokens)),
                )
            one = (recurrent[:, :, 0], conv[:, :, 0])
            add(
                program._state_op("stack", count), (one[0],) * count + (one[1],) * count
            )
            add(program._state_op("split", count), (recurrent, conv))
            if any(
                kind == "input"
                for kind, _ in program.stream_sources(self._taps()).values()
            ):
                add(program._stream_copy_op(window), (stream,))
            if ring is not None:
                add(
                    ring._update_op(window, count),
                    (
                        blocks,
                        *(stream,) * len(ring.tapped),
                        i32(window),
                        i32(window),
                        i32(count),
                        i32(count),
                        *ring.weights,
                        *(cache,) * count,
                        *(i32(2),) * count,
                    ),
                )
            for live in write_sizes(count):
                add(
                    writer._write_op(window, count, live),
                    (
                        latents,
                        recurrent,
                        conv,
                        recurrent,
                        conv,
                        *pools,
                        i32(1, window // self.page_tokens),
                        i32(live * writer.kda_columns),
                        i32(live * writer.kda_columns),
                    ),
                )
                if ring is not None and live not in ring_writes:  # shared by windows
                    ring_writes.add(live)
                    add(
                        writer._rings_op(live),
                        (
                            *writer._ring_pools(),
                            i32(live * writer.kda_columns),
                            *(cache,) * live,
                            *(i32(2),) * live,
                        ),
                    )
        hit = i32(self.slots * writer.kda_columns)
        add(writer._read_states_op(self.slots), (*pools, hit))
        if ring is not None:
            add(
                writer._read_rings_op(ring.config, self.slots),
                (*writer._ring_pools(), hit, i32(self.slots)),
            )
        add(writer._copy_op(), (*writer._pools(), i32(COPY_PAIRS), i32(COPY_PAIRS)))
        logits = torch.empty((self.config.max_num_seqs, VOCAB), dtype=torch.float32)
        for sampled in (False, True):
            add(self._sampler_op(sampled), (logits, i32(self.config.max_num_seqs, 5)))
        return calls

    def _precompile(self) -> None:
        """Trace :meth:`compilation_calls` spread over the workers and compile
        them concurrently (``megakernel.compilation``), so the warmup that
        follows only runs them."""
        from vllm_torchtpu.megakernel.compilation import compile_ops
        from vllm_torchtpu.megakernel.export_cache import prepare_distributed

        started = time.perf_counter()
        calls = self.compilation_calls()
        calls.sort(key=lambda call: call.priority, reverse=True)
        prepare_distributed(calls)
        compile_ops(calls)
        if self.rank == 0:
            logger.info(
                "K3 prefill: precompiled %d programs in %.1f s",
                len(calls),
                time.perf_counter() - started,
            )

    def warmup(self) -> None:
        """Compile every window's program and write, the hit-state read, the
        state stack/split, the block copy and the first-token samplers
        (:meth:`_precompile`), then run each once (the issue order is the same
        on every rank, which the communicating kernels need)."""
        writer = self._writer
        if writer is None:
            raise RuntimeError("K3 prefill: bind the KV caches before warming up")
        started = time.perf_counter()
        self._precompile()
        outputs = []
        for window in self.program.windows:
            count = self.program.window_slots(window)
            desc = (
                [0] + [window] * (count - 1) + [1] + [0] * (count - 1) + [0] * 3 * count
            )
            recurrent, conv = self.program.stack_states(
                [self.program.zero_state() for _ in range(count)]
            )
            ring_hook, ring_out = None, {}
            if self.ring is not None:
                none = np.full(window, -1, np.int32)

                def ring_hook(
                    blocks,
                    prefix,
                    middle,
                    streams,
                    none=none,
                    ring_out=ring_out,
                    count=count,
                ):
                    ring_out["after"], ring_out["at"] = self.ring.update(
                        blocks,
                        streams,
                        none,
                        none,
                        [-1] * count,
                        [-1] * count,
                        [self.ring.zero()] * count,
                    )

            if self.draft_latents is not None:
                order = self.program.sp_order(window)

                def ring_hook(
                    blocks,
                    prefix,
                    middle,
                    streams,
                    window=window,
                    order=order,
                    ring_out=ring_out,
                ):
                    assert self.draft_latents is not None
                    ring_out["draft"] = self.draft_latents.latents(
                        window,
                        blocks,
                        streams,
                        np.full(window, -1, np.int32),
                        order,
                    )

            logits, latents, recurrent, conv, recurrent_at, conv_at, *keys = (
                self.program.run_packed(
                    torch.zeros((1, window // 32), dtype=torch.int32).to("tpu"),
                    _device_i32([1]),
                    _device_i32(desc),
                    recurrent,
                    conv,
                    writer.mla_pools(),
                    _rank_zeros_i32(1 + self.cp_capacity // self.page_tokens),
                    _rank_zeros_i32(2 * count),
                    ring_hook,
                    index=writer.index,
                    taps=self._taps(),
                )
            )
            outputs += [logits, self.program.split_states(recurrent, conv)[0][0]]
            for live in write_sizes(count):
                writer.write_packed(
                    latents,
                    recurrent,
                    conv,
                    recurrent_at,
                    conv_at,
                    _rank_zeros_i32(window // self.page_tokens),
                    _zeros_i32(live * writer.kda_columns),
                    _zeros_i32(live * writer.kda_columns),
                    (ring_out["after"], ring_out["at"])
                    if "after" in ring_out
                    else None,
                    keys=keys,
                )
            if "draft" in ring_out:
                assert self.draft_latents is not None
                self.draft_latents.write(
                    ring_out["draft"],
                    _rank_zeros_i32(window // self.page_tokens),
                    writer.layout.block_shape,
                )
        count = self.slots  # a hit-state read's sequences (_read_hit_states)
        outputs.append(writer.read_states(_zeros_i32(count * writer.kda_columns))[0])
        if self.ring is not None:
            outputs.append(
                writer.read_rings(
                    self.ring.config,
                    _zeros_i32(count * writer.kda_columns),
                    [0] * count,
                )[0][0]
            )
        # Copy-on-write prefix hits (the null block onto itself).
        writer.copy_blocks([(0, 0)])
        if self.draft_latents is not None:
            self.draft_latents.copy_blocks([(0, 0)], COPY_PAIRS)
        stacked = torch.zeros(
            (self.config.max_num_seqs, VOCAB), dtype=torch.float32
        ).to("tpu")
        params = torch.zeros((self.config.max_num_seqs, 5), dtype=torch.int32).to("tpu")
        for sampled in (False, True):
            outputs.append(self._sampler_op(sampled)(stacked, params)[0])
        for tensor in outputs:
            materialize(tensor)
        materialize(writer.raw_pools[0])
        if self.rank == 0:
            logger.info(
                "K3 prefill: windows %s warm in %.1f s; HBM %s",
                list(self.program.windows),
                time.perf_counter() - started,
                hbm(self.rank),
            )
