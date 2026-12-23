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
"""Runs the TP group's large reduce-scatters in a ring-friendly device order.

XLA's reduce-scatter (on the SparseCore or the TensorCore alike) slows down
twofold when its replica group's order makes a bidirectional ring over the
members cross some chip-to-chip link twice in one direction. The group's order
is the TP ranks', which follow the slice's host order, and that need not follow
the torus: on a 2x2x4 tpu7x slice whose hosts come up as z-planes [3, 0, 2, 1]
a bf16 [2048, 8192] reduce-scatter takes 359 us, against 180-188 us for every
order that loads no link twice (12 orders measured; all-gathers and
all-reduces of that size do not depend on the order).

When the TP group's own order loads a link twice, the reduce-scatter runs over
a second group holding the same ranks with whole hosts reordered so that none
is, and its input's row blocks are permuted to match: every rank still gets
the rows it owns. `TPUModelRunner.load_model` arms it once per process
(TPU_RING_ORDERED_REDUCE_SCATTER).
"""

import itertools
from collections.abc import Sequence
from typing import Any, NamedTuple

import numpy as np
import torch

import vllm_torchtpu.envs as envs
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

# Below this many input bytes per rank a reduce-scatter keeps the TP group's
# order: the 2x slowdown was measured at 32 MiB, and the MTP drafter's
# decode-sized calls, traced once for every bucket, cannot branch on size.
MIN_BYTES = 4 << 20
# Host orders searched: (runs - 1)! permutations.
_MAX_RUNS = 8


def ring_link_load(chips: Sequence[tuple[int, ...]]) -> int:
    """The most ring segments any directed chip-to-chip link carries when a
    bidirectional ring visits `chips` (torus coordinates) in order.

    Each segment is routed one axis at a time in axis order, with no
    wraparound link (a 2x2x4 slice has none). Consecutive members on one chip
    cross no link.
    """
    load: dict[tuple[tuple[int, ...], tuple[int, ...]], int] = {}
    n = len(chips)
    for i in range(n):
        a, b = tuple(chips[i]), tuple(chips[(i + 1) % n])
        for src, dst in ((a, b), (b, a)):
            cur = list(src)
            for axis in range(len(cur)):
                while cur[axis] != dst[axis]:
                    nxt = list(cur)
                    nxt[axis] += 1 if dst[axis] > cur[axis] else -1
                    link = (tuple(cur), tuple(nxt))
                    load[link] = load.get(link, 0) + 1
                    cur = nxt
    return max(load.values(), default=0)


def ring_friendly_order(chips: Sequence[tuple[int, ...]]) -> tuple[int, ...] | None:
    """Member order (index of the member at each ring position) whose ring
    loads no link twice, or None when reordering hosts cannot give one.

    The members' own order comes back when it already qualifies. Otherwise
    whole runs of consecutive members on one z-plane (one host of a 2x2xN
    slice) move, in their own order, and the first run stays first.
    """
    identity = tuple(range(len(chips)))
    if ring_link_load(chips) <= 1:
        return identity
    runs: list[list[int]] = []
    for i, chip in enumerate(chips):
        if runs and chips[runs[-1][-1]][-1] == chip[-1]:
            runs[-1].append(i)
        else:
            runs.append([i])
    if len(runs) > _MAX_RUNS:
        return None
    for rest in itertools.permutations(runs[1:]):
        order = tuple(itertools.chain(runs[0], *rest))
        if ring_link_load([chips[i] for i in order]) <= 1:
            return order
    return None


class _Armed(NamedTuple):
    ranks: tuple[int, ...]  # the TP group's ranks, in its order
    group: Any  # the same ranks in ring order
    order: tuple[int, ...]  # TP group position at each ring position


_ARMED: _Armed | None = None
# Arming runs at most once per engine.
_DONE = False


def _unsupported_world_reason(tp: Any) -> str | None:
    import torch.distributed as dist

    if int(tp.world_size) != int(dist.get_world_size()):
        # new_group is collective over the world: every rank must decide alike.
        return "the TP group does not span the whole torch.distributed world"
    return None


def unsupported_topology_reason(devices: Sequence[Any]) -> str | None:
    """Why `ring_link_load` does not model the slice of `devices`, or None.

    It was checked on 2x2x4 tpu7x, whose chips have no wraparound link; a
    2x2 plane has no link that could wrap, and a line of up to 4 chips is
    taken to have none either.
    """
    if any(getattr(d, "coords", None) is None for d in devices):
        return "the devices have no torus coordinates"
    extents = [len({int(d.coords[a]) for d in devices}) for a in range(3)]
    if extents[0] > 2 or extents[1] > 2 or extents[2] > 4:
        return f"chip extents {extents} are not 2x2xN with N <= 4"
    return None


def _block_runs(order: Sequence[int]) -> list[tuple[int, int]]:
    """`order` as (first block, block count) runs of consecutive blocks."""
    runs: list[tuple[int, int]] = []
    for b in order:
        if runs and runs[-1][0] + runs[-1][1] == b:
            runs[-1] = (runs[-1][0], runs[-1][1] + 1)
        else:
            runs.append((b, 1))
    return runs


def _ring_reduce_scatter(armed: _Armed, x: torch.Tensor) -> torch.Tensor:
    rows = x.shape[0] // len(armed.order)
    # Ring position k receives row block k; it is TP rank order[k], whose rows
    # are block order[k]. Whole hosts move, so the permutation is a
    # concatenation of a few slices, fixed in the trace as the group is.
    permuted = torch.cat(
        [x.narrow(0, b * rows, n * rows) for b, n in _block_runs(armed.order)]
    )
    out = torch.empty((rows, *x.shape[1:]), dtype=x.dtype, device=x.device)
    torch.distributed.reduce_scatter_tensor(out, permuted, group=armed.group)
    return out


def _selftest(armed: _Armed, index: int, device: torch.device, hidden: int) -> bool:
    """A reduce-scatter of integer partials whose sums are exact in bf16 and
    differ by rank, row and column block; whether this rank got its rows."""
    n = len(armed.ranks)
    rows = np.arange(n * 64)[:, None]
    cols = np.arange(hidden)[None, :] // 128
    parts = np.stack(
        [((d + 1) * 3 + rows * 5 + cols * 7) % 11 - 5 for d in range(n)]
    ).astype(np.float32)
    mine = torch.from_numpy(parts[index]).to(torch.bfloat16).to(device)
    out = _ring_reduce_scatter(armed, mine).to(torch.float32).cpu().numpy()
    return bool(np.array_equal(out, parts.sum(0)[index * 64 : (index + 1) * 64]))


def prebuild_ring_reduce_scatter(device: torch.device, hidden_size: int) -> bool:
    """Returns whether the TP group's reduce-scatters are reordered. Call once
    on every rank, outside Dynamo, after the model loads: it runs
    collectives."""
    global _ARMED, _DONE
    if _DONE:
        return _ARMED is not None
    _DONE = True
    if not envs.TPU_RING_ORDERED_REDUCE_SCATTER:
        return False
    from vllm.distributed import parallel_state

    from vllm_torchtpu.distributed.ep_mesh import (
        device_attributes,
        record_device_placement,
    )
    from vllm_torchtpu.distributed.hier_reduce_scatter import (
        _agreed_reason,
        _gather_reasons,
    )
    from vllm_torchtpu.distributed.mesh_utils import get_cp_group_layout

    tp = parallel_state.get_tp_group()
    if int(tp.world_size) <= 2:
        return False
    reason = _agreed_reason(_unsupported_world_reason(tp))
    if reason is not None:
        logger.info_once("TP reduce-scatters keep the TP group's order: %s.", reason)
        return False
    layout = get_cp_group_layout(tp)
    # The ring order is compiled into the programs, so the compile cache keys
    # on the placement it was derived from.
    record_device_placement(layout.ranks, layout.device_ids)
    devices = device_attributes(layout.device_ids)
    if (reason := unsupported_topology_reason(devices)) is not None:
        logger.info_once("TP reduce-scatters keep the TP group's order: %s.", reason)
        return False
    chips = [tuple(int(c) for c in d.coords) for d in devices]
    order = ring_friendly_order(chips)
    if order is None or order == tuple(range(len(chips))):
        logger.info(
            "TP reduce-scatters keep the TP group's order: its ring over chips %s %s.",
            chips,
            "loads no link twice" if order else "cannot be fixed by host order",
        )
        return False
    ranks = tuple(int(r) for r in tp.ranks)
    # sort_ranks=False, or new_group sorts the ranks back into the TP order.
    group = torch.distributed.new_group([ranks[e] for e in order], sort_ranks=False)
    armed = _Armed(ranks=ranks, group=group, order=order)
    ok = _selftest(armed, int(tp.rank_in_group), device, hidden_size)
    seen = _gather_reasons(None if ok else f"TP rank {tp.rank_in_group} got wrong rows")
    if any(seen):
        raise RuntimeError(f"ring_reduce_scatter: the self-test failed: {seen}")
    _ARMED = armed
    logger.info(
        "TP reduce-scatters of at least %d bytes run in ring order %s (chips %s) "
        "instead of the TP group's.",
        MIN_BYTES,
        order,
        [chips[i] for i in order],
    )
    return True


def reset() -> None:
    """Forget the armed group, so the next engine arms again."""
    global _ARMED, _DONE
    _ARMED, _DONE = None, False


def ring_reduce_scatter(ranks: Any, x: torch.Tensor, dim: int) -> torch.Tensor | None:
    """`x` reduce-scattered along `dim` over the group of `ranks` in its armed
    ring order, or None when that group is not armed, `dim` is not the first
    or does not split into the group's blocks, or the call is smaller than
    MIN_BYTES or in a trace that cannot branch on its size."""
    from vllm_torchtpu.compilation import shape_variants

    armed = _ARMED
    if armed is None or tuple(int(r) for r in ranks) != armed.ranks:
        return None
    if dim % x.dim() != 0 or not shape_variants.can_branch_on_token_count():
        return None
    if x.shape[0] % len(armed.order):
        return None
    if x.numel() * x.element_size() < MIN_BYTES:
        return None
    return _ring_reduce_scatter(armed, x)
