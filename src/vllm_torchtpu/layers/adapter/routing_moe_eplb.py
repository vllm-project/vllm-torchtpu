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
"""Dynamic expert load balancing for the routing MoE op
(TPU_ROUTING_MOE_EPLB_STEPS=N).

Every device of the EP group streams the weights of each of its experts that
a token picked, once per row tile, and the routing_gmm call ends when the
busiest device is done. Some experts are picked far more often than others,
and with the checkpoint's contiguous placement several of them can share a
device group. The routing MoE op counts, on device, the weight slices each
expert costs its group: one per call that picks it at replicated-token
(decode) steps, one per row tile at token-sharded (prefill) steps. After N
steps, then at doubling intervals up to 16 N, this module moves experts
between the EP groups so that each group's share of both evens out:

  * the counts are read on every rank, which counts the same tokens, so every
    rank derives the same moves without exchanging anything;
  * a move swaps two experts of two groups (`swap_plan`): the devices of the
    two groups exchange the experts' weight slices over ICI in rounds of a
    fixed set of group pairings (`routing_moe._swap_slots_fn`), and every
    rank swaps the two experts' router rows, so the router's logit k stays
    the score of whatever expert the kernel serves in slot k.

The experts, the router scores and the picks are unchanged: only which
device computes an expert moves. The swap op takes each expert parameter
donated, so XLA can update the moved slots in place rather than copy the
parameter. As with a static placement
(expert_placement.py), an exact tie between two experts' router scores can
break the other way once they trade slots.
"""

import dataclasses
import time

import numpy as np
import torch

from vllm_torchtpu import envs
from vllm_torchtpu.layers.adapter.linear_common import WEIGHT_FLIPPED_ATTR
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.utils import synchronize_device, synchronize_tensors

logger = init_logger(__name__)

# The buffer a balanced layer counts its load in: int32 whole 128-lane rows
# (`new_counts`), the layer's [2, experts] from its first row (ROW_ATTR) on,
# entry [kind, k] the weight slices the device group of kernel slot k streamed
# for the expert in it, over replicated-token (decode) calls (kind 0) and
# token-sharded calls (kind 1). Every balanced layer of a model shares one
# buffer (`setup`): the ops update it in place, so a forward threads it
# through its layers and writes it back once, not once per layer.
STREAMS_ATTR = "_routing_moe_eplb_streams"
# int32 [1]: the layer's first row in STREAMS_ATTR.
ROW_ATTR = "_routing_moe_eplb_row"
# Lanes of a counts row: the dispatch kernel updates them in place, one lane
# per expert, so the buffer needs no relayout on the way in or out.
_LANES = 128
# Each rebalance keeps this share of the load counted before it: about two
# intervals of history, so placement follows a change of traffic within a few
# rebalances (slower as the intervals grow: the load is stable).
_DECAY = 0.5
# A rebalance stops once the heaviest group is this close to the mean: on
# AgentX hit counts, swaps past it chase counting noise (each later rebalance
# kept moving ~30 experts per layer for no gain in a replay of the policy).
_TOLERANCE = 0.02
# Nor is a swap taken that lowers the weighted sum of squared relative group
# loads by less than this (a load 1% off its mean adds 1e-4).
_MIN_GAIN = 1e-3


def router_expert_axis(gate: torch.nn.Module, experts: int) -> int:
    """The axis of the router weight that indexes the experts: 1 once TPU's
    linear method stored it [hidden, experts], else 0. Raises for a router
    holding any other tensor that numbers the experts (a bias, the fp32
    router's bf16x3 split), which a swap would leave behind."""
    others = [n for n, _ in gate.named_parameters() if n != "weight"]
    if others or getattr(gate, "_bf16x3_weight", None) is not None:
        raise ValueError(
            f"TPU_ROUTING_MOE_EPLB_STEPS: router {type(gate).__name__} also holds "
            f"{others or ['_bf16x3_weight']}, which expert swaps do not renumber"
        )
    weight = gate.weight
    axis = 1 if getattr(gate, WEIGHT_FLIPPED_ATTR, False) else 0
    if weight.dim() != 2 or weight.shape[axis] != experts:
        raise ValueError(
            f"TPU_ROUTING_MOE_EPLB_STEPS: router weight {tuple(weight.shape)} has "
            f"no axis {axis} of {experts} experts"
        )
    return axis


def permute_router(gate: torch.nn.Module, axis: int, order: torch.Tensor) -> None:
    """Renumber the router so its logit k scores the expert that was in
    slot order[k]."""
    weight = gate.weight
    # One whole-tensor copy: slice writes into a device tensor leak on this
    # backend (expert_placement.permute_routers).
    weight.data.copy_(weight.data.index_select(axis, order))


@dataclasses.dataclass
class _Layer:
    layer: torch.nn.Module
    gate: torch.nn.Module
    gate_axis: int
    # The index of the layer's model among setup's models.
    model: int
    # The layer's first row in its counts (ROW_ATTR, kept on the host).
    row: int
    # Entry k: the checkpoint expert in kernel slot k.
    slot_expert: np.ndarray
    load: np.ndarray
    last_counts: np.ndarray


_layers: list[_Layer] = []
# Whether warm-up is over (`start`): steps before it are not counted.
_started = False
_steps = 0
# The step of the next rebalance and the steps since the last one.
_next = 0
_interval = 0
# Rebalances come at doubling intervals, from N steps up to this many N: the
# routing's load is stable, and each rebalance pauses serving to plan and move.
_MAX_INTERVALS = 16


def swap_plan(slot_load: np.ndarray, groups: int, max_swaps: int):
    """Swaps [(k1, k2)] of kernel slots in different groups that even out the
    groups' loads, until every load is within _TOLERANCE of its mean; at most
    max_swaps. slot_load [kinds, experts] (or [experts]): per kind of step,
    the load of the expert in slot k, whose group is k // (experts / groups),
    in weight slices streamed. Each swap lowers the most the sum over kinds
    of the kind's total times its groups' squared loads relative to their
    mean, taken from the heaviest group by that weighted measure."""
    load = np.atleast_2d(slot_load).astype(np.float64)
    kinds, experts = load.shape
    per = experts // groups
    total = load.sum(1)
    live = total > 0
    if not live.any():
        return []
    # Each kind relative to its mean group load, weighted by its total.
    load = load[live] * (groups / total[live, None])
    weight = total[live, None, None] / total[live].sum()
    swaps = []
    for _ in range(max_swaps):
        g = load.reshape(-1, groups, per).sum(2)
        if g.max() <= 1 + _TOLERANCE:
            break
        heavy = (weight[:, :, 0] * g).sum(0)
        hi = int(np.argmax(heavy))
        # Moving d = a_i - b_j from group hi to group lo lowers a kind's sum of
        # squares by 2 d (g_hi - g_lo) - 2 d^2; [lo, i, j] over every group.
        blocks = load.reshape(-1, groups, per)
        d = blocks[:, hi, None, :, None] - blocks[:, :, None, :]
        gap = (g[:, hi, None] - g)[:, :, None, None]
        gain = (weight[:, :, :, None] * 2 * d * (gap - d)).sum(0)
        gain[heavy >= heavy[hi]] = -np.inf
        lo, i, j = np.unravel_index(np.argmax(gain), gain.shape)
        best_gain = gain[lo, i, j]
        best = (hi * per + int(i), int(lo) * per + int(j)) if best_gain > 0 else None
        if best is None or best_gain < _MIN_GAIN:
            break
        k1, k2 = best
        load[:, [k1, k2]] = load[:, [k2, k1]]
        swaps.append(best)
    return swaps


def schedule(swaps, groups: int, per_group: int, masks: tuple[int, ...]):
    """Place the swaps in rounds of the repeating group pairings `masks`
    (round r pairs group g with g ^ masks[r % len(masks)]), each after every
    earlier swap that moves one of its slots. Returns (slots, active)
    [rounds, groups]: the slot each group sends and takes back in place."""
    slots, active = [], []
    busy: dict[int, int] = {}  # slot -> last round that moved it
    for k1, k2 in swaps:
        g1, g2 = k1 // per_group, k2 // per_group
        r = max(busy.get(k1, -1), busy.get(k2, -1)) + 1
        while True:
            while r >= len(slots):
                slots.append(np.zeros(groups, np.int32))
                active.append(np.zeros(groups, np.int32))
            if masks[r % len(masks)] == g1 ^ g2 and not (
                active[r][g1] or active[r][g2]
            ):
                break
            r += 1
        slots[r][g1], slots[r][g2] = k1 % per_group, k2 % per_group
        active[r][g1] = active[r][g2] = 1
        busy[k1] = busy[k2] = r
    if not slots:
        return np.zeros((0, groups), np.int32), np.zeros((0, groups), np.int32)
    return np.stack(slots), np.stack(active)


def layer_rows(experts: int) -> int:
    """The counts rows of a layer of `experts`, a multiple of 128."""
    return 2 * experts // _LANES


def new_counts(experts: int, device, layers: int = 1) -> torch.Tensor:
    """Zero counts (`STREAMS_ATTR`) for `layers` layers of `experts`."""
    return torch.zeros(
        layers * layer_rows(experts), _LANES, dtype=torch.int32, device=device
    )


def register_counts(layer, counts: torch.Tensor, row: int) -> None:
    """Count the layer's load in `counts` from row `row` on."""
    # The kernels address the rows from a traced operand: a row past the
    # buffer would be a DMA out of it, not an error. The token-sharded op
    # also needs whole layers' rows (routing_moe `_moe_fn`).
    rows = layer_rows(layer.global_num_experts)
    if row < 0 or row % rows or row + rows > counts.shape[0]:
        raise ValueError(
            f"counts rows {row}.. of a {layer.global_num_experts}-expert layer "
            f"are not a whole layer's rows of a buffer of {counts.shape[0]} rows"
        )
    layer.register_buffer(STREAMS_ATTR, counts, persistent=False)
    layer.register_buffer(
        ROW_ATTR,
        torch.tensor([row], dtype=torch.int32, device=counts.device),
        persistent=False,
    )


def counted_operands(layer) -> tuple[torch.Tensor, ...]:
    """The operands a balanced layer's routing MoE op takes after
    ep_shard_idx: its counts and its first row in them; the op returns the
    counts updated after its result (routing_moe `_counted`). None for a
    layer that is not balanced."""
    counts = getattr(layer, STREAMS_ATTR, None)
    return () if counts is None else (counts, getattr(layer, ROW_ATTR))


def keep_counts(layer, out):
    """The result of a call given `counted_operands(layer)`, the counts it
    returned stored back in the layer's buffer. Inside the compiled
    forward."""
    counts = getattr(layer, STREAMS_ATTR, None)
    if counts is None:
        return out
    *rows, updated = out
    counts.copy_(updated)
    return rows[0] if len(rows) == 1 else tuple(rows)


def setup(models) -> None:
    """Collect the routing MoE layers whose ops count (routing_moe's
    prebuild gave them counts), and compile the swap, before serving. A
    no-op unless TPU_ROUTING_MOE_EPLB_STEPS is set."""
    global _started, _steps, _next, _interval
    _layers.clear()
    _started = False
    _steps = 0
    _next = _interval = envs.TPU_ROUTING_MOE_EPLB_STEPS
    if envs.TPU_ROUTING_MOE_EPLB_STEPS <= 0:
        return
    from vllm_torchtpu.layers.adapter import routing_moe
    from vllm_torchtpu.layers.adapter.custom_ops.moe_runner import VllmMoERunner

    seen = set()

    for index, model in enumerate(models):
        if model is None:
            continue
        for runner in model.modules():
            if not isinstance(runner, VllmMoERunner):
                continue
            layer = runner.routed_experts
            if getattr(layer, STREAMS_ATTR, None) is None or id(layer) in seen:
                continue
            seen.add(id(layer))
            if runner.gate is None:
                raise ValueError(
                    f"TPU_ROUTING_MOE_EPLB_STEPS: {layer.layer_name} has no router"
                )
            experts = layer.global_num_experts
            if _layers and experts != _layers[0].layer.global_num_experts:
                # A model's layers share one counts buffer, layer_rows(experts)
                # rows each (`_share_counts`).
                raise ValueError(
                    f"TPU_ROUTING_MOE_EPLB_STEPS: {layer.layer_name} has {experts} "
                    f"experts, {_layers[0].layer.layer_name} "
                    f"{_layers[0].layer.global_num_experts}"
                )
            gate_axis = router_expert_axis(runner.gate, experts)
            _layers.append(
                _Layer(
                    layer=layer,
                    gate=runner.gate,
                    gate_axis=gate_axis,
                    model=index,
                    row=0,
                    slot_expert=np.arange(experts),
                    load=np.zeros((2, experts)),
                    last_counts=np.zeros((2, experts), np.int64),
                )
            )
    if not _layers:
        logger.warning(
            "TPU_ROUTING_MOE_EPLB_STEPS=%d: no MoE layer whose experts it can move",
            envs.TPU_ROUTING_MOE_EPLB_STEPS,
        )
    else:
        _share_counts()
        # Compile the swap of every group pairing and the router permutation
        # now, and run each pairing's trade of two slots there and back, so
        # every collective runs before serving.
        groups, masks = routing_moe.swap_groups(_layers[0].layer)
        per = _layers[0].layer.global_num_experts // groups
        trades = [(0, mask * per) for mask in masks]
        with _issued_one_by_one():
            _permute_counts([(_layers[0], _apply(_layers[0], trades))])
            _permute_counts([(_layers[0], _apply(_layers[0], trades[::-1]))])
            # Each model's buffer has its own shape: compile every renumbering.
            firsts = {e.model: e for e in reversed(_layers)}.values()
            _permute_counts(
                [(e, np.arange(e.layer.global_num_experts)) for e in firsts]
            )
        logger.info(
            "Routing MoE expert balancing: %d layers, after %d steps then at "
            "doubling intervals, up to %d swaps per layer",
            len(_layers),
            envs.TPU_ROUTING_MOE_EPLB_STEPS,
            envs.TPU_ROUTING_MOE_EPLB_SWAPS,
        )


def _issued_one_by_one():
    """Run a rebalance's eager ops as they are issued (DEFER_NEVER). Fused
    (the serving default, DEFER_AND_FUSE), a layer's swap rounds and router
    renumbering form one program whose make-up depends on which pairings the
    plan uses, compiled in the middle of serving the first time it occurs;
    one by one, every program is a single op of a fixed shape, compiled in
    `setup`."""
    from torch.tpu import EagerMode, set_eager_mode

    return set_eager_mode(EagerMode.DEFER_NEVER)


def _share_counts() -> None:
    """One counts buffer per model for all its balanced layers, before the
    forward is compiled."""
    for model in sorted({e.model for e in _layers}):
        entries = [e for e in _layers if e.model == model]
        experts = entries[0].layer.global_num_experts
        counts = new_counts(experts, entries[0].layer.w13_weight.device, len(entries))
        for i, entry in enumerate(entries):
            entry.row = i * layer_rows(experts)
            register_counts(entry.layer, counts, entry.row)


def _counts_of(entry: _Layer) -> tuple[torch.Tensor, int]:
    """The entry's counts buffer and its first row in it."""
    return getattr(entry.layer, STREAMS_ATTR), entry.row


def _permute_counts(moves) -> None:
    """Renumber the counts of each (entry, order) of `moves` as `_apply`
    renumbered its experts: one gather per buffer."""
    by_buffer: dict[int, tuple[torch.Tensor, np.ndarray]] = {}
    for entry, order in moves:
        counts, row = _counts_of(entry)
        if id(counts) not in by_buffer:
            by_buffer[id(counts)] = (counts, np.arange(counts.numel()))
        index = by_buffer[id(counts)][1]
        experts = entry.layer.global_num_experts
        start = row * _LANES
        segment = index[start : start + 2 * experts].reshape(2, experts)
        segment[:] = segment[:, order]
    for counts, index in by_buffer.values():
        moved = torch.tensor(index, dtype=torch.int32, device=counts.device)
        counts.copy_(counts.view(-1).index_select(0, moved).view(counts.shape))
        synchronize_tensors([counts])


def _apply(entry: _Layer, swaps) -> np.ndarray:
    """Make `swaps` on the layer's experts and router; returns the slot
    order for `_permute_counts`."""
    from vllm_torchtpu.layers.adapter import routing_moe

    layer = entry.layer
    groups, masks = routing_moe.swap_groups(layer)
    per = layer.global_num_experts // groups
    slots, active = schedule(swaps, groups, per, masks)
    routing_moe.swap_expert_slots(layer, slots, active)
    order = np.arange(layer.global_num_experts)
    for k1, k2 in swaps:
        order[k1], order[k2] = order[k2], order[k1]
    entry.slot_expert = entry.slot_expert[order]
    entry.load = entry.load[:, order]
    entry.last_counts = entry.last_counts[:, order]
    index = torch.tensor(order, dtype=torch.int32, device=entry.gate.weight.device)
    permute_router(entry.gate, entry.gate_axis, index)
    # Wait for this layer's swaps here, in the same place on every rank, so
    # their collectives cannot interleave with a later program's.
    synchronize_tensors(
        [
            layer.w13_weight,
            layer.w2_weight,
            layer.w13_weight_scale_inv,
            layer.w2_weight_scale_inv,
            entry.gate.weight,
        ]
    )
    return order


def _read_counts() -> np.ndarray:
    """Every balanced layer's device counts [layers, 2, experts], one copy per
    buffer."""
    host = {}
    rows = []
    for entry in _layers:
        counts, row = _counts_of(entry)
        if id(counts) not in host:
            host[id(counts)] = counts.cpu().numpy().view(np.uint32).astype(np.int64)
        experts = entry.layer.global_num_experts
        rows.append(host[id(counts)][row : row + layer_rows(experts)].reshape(2, -1))
    return np.stack(rows)


def start() -> None:
    """After warm-up, on every rank: count steps and picks from here on (the
    warm-up's are dummy)."""
    global _started
    if not _layers:
        return
    for entry, counts in zip(_layers, _read_counts()):
        entry.last_counts = counts
    _started = True


def step() -> None:
    """Once per scheduled forward on every rank, after warm-up: rebalance after
    N steps, then at doubling intervals up to _MAX_INTERVALS N."""
    global _steps, _next, _interval
    if not _started:
        return
    _steps += 1
    if _steps < _next:
        return
    _interval = min(2 * _interval, _MAX_INTERVALS * envs.TPU_ROUTING_MOE_EPLB_STEPS)
    _next = _steps + _interval
    from vllm_torchtpu.layers.adapter import routing_moe

    moved = 0
    start = time.perf_counter()
    # Nothing of the steps before may still run beside the swaps' collectives.
    synchronize_device()
    renumbered = []
    with _issued_one_by_one():
        for entry, counts in zip(_layers, _read_counts()):
            # Exact across the int32 wrap of the device counts.
            delta = (counts - entry.last_counts) % (1 << 32)
            entry.last_counts = counts
            entry.load = _DECAY * entry.load + delta
            groups, _ = routing_moe.swap_groups(entry.layer)
            swaps = swap_plan(entry.load, groups, envs.TPU_ROUTING_MOE_EPLB_SWAPS)
            if swaps:
                renumbered.append((entry, _apply(entry, swaps)))
                moved += len(swaps)
        _permute_counts(renumbered)
    synchronize_device()
    logger.info(
        "Routing MoE expert balancing at step %d: %d swaps in %.2f s",
        _steps,
        moved,
        time.perf_counter() - start,
    )
