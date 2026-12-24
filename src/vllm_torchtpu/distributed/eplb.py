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
"""TPU_EPLB=1: online expert load balancing for expert-parallel FP8 MoE layers.

Under expert parallelism every EP rank computes the routed experts it holds
for the tokens of all ranks, and the combine's reduce-scatter waits for the
rank with the most routed rows. The server measures each expert's load from
the traffic it serves and periodically moves experts between ranks so that
the busiest rank carries less; nothing is read from a file.

* Slots. A layer holds `experts / ep + TPU_EPLB_EXTRA_SLOTS` physical slots
  per rank; slot `r * slots + j` is slot j of EP rank r. Extra slots hold
  copies of busy experts (allocated at load, so they come out of the KV
  cache).
* Routing. Top-k still picks logical experts from the unchanged router, so
  the choice, the weights and their order are the model's. The ids are then
  mapped to physical slots through a per-layer table (`route_to_slots`); an
  expert with several copies sends token row t to copy `t % copies`. Each
  layer also counts the logical experts it routed, in a device buffer.
* Rebalance. At the DP lockstep point, at the same engine step on every rank
  (`on_step`), the ranks drain the device, sum their counts, plan the same
  placement from them (distributed/eplb_plan.py), move the expert weights
  with one ragged all-to-all per tensor over the EP mesh, and update the
  tables. Tables and weights are graph inputs, so nothing recompiles.

Moving an expert changes which rank adds its term into a token's output, so
the reduce-scatter sums the same terms in another order: outputs match the
unbalanced model within rounding, not bit for bit.
"""

import re
import time

import numpy as np
import torch

from vllm_torchtpu import envs
from vllm_torchtpu.distributed import eplb_plan
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

SLOTS_ATTR = "_eplb_log2phys"
COPIES_ATTR = "_eplb_copies"
LOAD_ATTR = "_eplb_load"
_EXPERT_TENSORS = (
    "w13_weight",
    "w2_weight",
    "w13_weight_scale_inv",
    "w2_weight_scale_inv",
)
_LAYER_RE = re.compile(r"(?:^|\.)layers\.(\d+)\.")
# Weight of the previous windows' load in the next plan.
_DECAY = 0.5


def enabled() -> bool:
    return envs.TPU_EPLB


def _max_copies(ep: int) -> int:
    return ep if envs.TPU_EPLB_EXTRA_SLOTS > 0 else 1


def prepare_layer(layer) -> None:
    """Give an EP MoE layer its physical slots and routing tables. Call from
    process_weights_after_loading, after the expert weights are final and
    before `_experts_start` is read.

    Load-time placement: rank r keeps the checkpoint's contiguous block in
    its first `experts / ep` slots and copies of its own first experts in the
    extra ones, so no copy leaves its rank until the first rebalance.
    """
    from vllm_torchtpu.distributed.ep_mesh import ep_device_ids
    from vllm_torchtpu.utils import synchronize_tensors

    config = layer.moe_config
    ep, rank = config.ep_size, config.ep_rank
    num_experts = layer.global_num_experts
    per_rank = num_experts // ep
    extra = envs.TPU_EPLB_EXTRA_SLOTS
    if num_experts % ep or extra > per_rank:
        raise ValueError(
            f"TPU_EPLB: {layer.layer_name} has {num_experts} experts over {ep} "
            f"ranks and asks {extra} extra slots per rank"
        )
    # The other MoE paths route inside their own kernels and never see the
    # slot table.
    other_paths = {
        "USE_MOE_FUSED_EP_KERNEL": envs.USE_MOE_FUSED_EP_KERNEL,
        "MOE_FUSED_EP_KERNEL_IMPL": envs.MOE_FUSED_EP_KERNEL_IMPL,
        "TPU_USE_ROUTING_MOE": envs.TPU_USE_ROUTING_MOE,
        "USE_MOE_TP_DECODE_KERNEL": envs.USE_MOE_TP_DECODE_KERNEL,
        "FUSED_MOE_DECODE_KERNEL": envs.FUSED_MOE_DECODE_KERNEL,
        "TPU_EXPERT_PLACEMENT": envs.TPU_EXPERT_PLACEMENT,
        # Splits each chip's experts over its TensorCores: EP ranks are chips.
        "TPU_MOE_HIERARCHICAL_EP": envs.TPU_MOE_HIERARCHICAL_EP,
    }
    clash = [name for name, value in other_paths.items() if value]
    # Only the expert tensors below move; a per-expert bias would not.
    clash += [n for n in ("w13_bias", "w2_bias") if getattr(layer, n, None) is not None]
    if clash:
        raise ValueError(f"TPU_EPLB does not combine with {clash}")
    # Records the EP device placement before anything compiles
    # (ep_device_placement_key); the rebalancer builds its mesh from it.
    ep_device_ids()
    device = layer.w13_weight.device
    if extra:
        for name in _EXPERT_TENSORS:
            t = getattr(layer, name)
            setattr(
                layer,
                name,
                torch.nn.Parameter(
                    torch.cat([t.data, t.data[:extra]]), requires_grad=False
                ),
            )
        synchronize_tensors([getattr(layer, n) for n in _EXPERT_TENSORS])
    log2phys, copies = eplb_plan.replica_table(
        initial_placement(num_experts, ep, extra), num_experts, _max_copies(ep)
    )
    table = torch.from_numpy(log2phys if log2phys.shape[1] > 1 else log2phys[:, 0])
    layer.register_buffer(SLOTS_ATTR, table.to(device), persistent=False)
    layer.register_buffer(
        COPIES_ATTR, torch.from_numpy(copies).to(device), persistent=False
    )
    layer.register_buffer(
        LOAD_ATTR,
        torch.zeros(num_experts, dtype=torch.int32, device=device),
        persistent=False,
    )
    # Rank-derived, so runtime data rather than a constant
    # (moe_routing.register_experts_start_buffer).
    layer.register_buffer(
        "_experts_start",
        torch.tensor(rank * (per_rank + extra), dtype=torch.int32, device=device),
        persistent=False,
    )


def initial_placement(num_experts: int, ep: int, extra: int) -> np.ndarray:
    per_rank = num_experts // ep
    return np.array(
        [
            r * per_rank + j % per_rank
            for r in range(ep)
            for j in range(per_rank + extra)
        ],
        np.int64,
    )


def route_to_slots(
    layer, topk_ids: torch.Tensor, topk_weights: torch.Tensor
) -> torch.Tensor:
    """Count this rank's routed logical experts and map them to physical
    slots; identity for a layer `prepare_layer` did not arm. Routes with a
    zero weight (padding rows under TPU_MOE_SKIP_PADDED_TOKENS) cost no
    expert work and are not counted."""
    table = getattr(layer, SLOTS_ATTR, None)
    if table is None:
        return topk_ids
    load = getattr(layer, LOAD_ATTR)
    experts = torch.arange(load.shape[0], dtype=topk_ids.dtype, device=topk_ids.device)
    # One-hot sums rather than a scatter-add or a gather: [T * k, E] compares
    # and selects are cheap on the vector units, while a scatter with repeated
    # indices or a gather of T * k table entries runs serially (~50 us per
    # layer for 8192 ids on tpu7x).
    onehot = topk_ids.reshape(-1, 1) == experts
    routed = onehot & (topk_weights.reshape(-1, 1) != 0)
    load.add_(routed.sum(0, dtype=torch.int32))
    picked = onehot.to(torch.int32)
    if table.dim() == 1:
        slots = (picked * table).sum(-1, dtype=torch.int32)
    else:
        # Token row t takes copy t % copies of its expert.
        rows = torch.arange(topk_ids.shape[0], device=topk_ids.device)
        row = rows.repeat_interleave(topk_ids.shape[1])
        copies = (picked * getattr(layer, COPIES_ATTR)).sum(-1)
        copy = torch.remainder(row, copies)
        pick_copy = copy.unsqueeze(1) == torch.arange(
            table.shape[1], device=topk_ids.device
        )
        # [T * k, E] x [E, copies]: every slot id of the picked expert, then
        # the row's copy among them. A TPU f32 matmul may run as one bf16
        # pass, exact only for integers up to 256, so the ids go through it
        # as two base-256 digits.
        hot = picked.to(torch.float32)
        per_copy = (hot @ (table // 256).to(torch.float32)) * 256 + (
            hot @ (table % 256).to(torch.float32)
        )
        slots = (per_copy * pick_copy).sum(-1).to(torch.int32)
    return slots.reshape(topk_ids.shape)


def _layer_index(layer) -> int:
    m = _LAYER_RE.search(layer.layer_name)
    if m is None:
        raise ValueError(f"TPU_EPLB: no layer index in {layer.layer_name!r}")
    return int(m.group(1))


def _exchange_fn(axis_name: str, mesh):
    """JAX body installing one `eplb_plan.Exchange` on one [slots, ...]
    expert tensor, per EP shard."""
    import jax
    import jax.numpy as jnp
    from jax import lax
    from jax.sharding import PartitionSpec

    def body(w, send_idx, in_off, send_sz, out_off, recv_sz, final_idx):
        dtype = w.dtype
        # Bits, not values: a 1-byte float crosses the collective as int8.
        if jnp.dtype(dtype).itemsize == 1 and dtype != jnp.int8:
            w = lax.bitcast_convert_type(w, jnp.int8)
        send = jnp.take(w, send_idx[0], axis=0)
        # A rank receives at most one row per slot.
        recv = lax.ragged_all_to_all(
            send,
            jnp.zeros_like(w),
            in_off[0],
            send_sz[0],
            out_off[0],
            recv_sz[0],
            axis_name=axis_name,
        )
        # Rows of [w; recv] without materializing the concatenation.
        idx = final_idx[0]
        slots = w.shape[0]
        new = jnp.where(
            (idx < slots).reshape((-1,) + (1,) * (w.ndim - 1)),
            jnp.take(w, jnp.minimum(idx, slots - 1), axis=0),
            jnp.take(recv, jnp.maximum(idx - slots, 0), axis=0),
        )
        return new if new.dtype == dtype else lax.bitcast_convert_type(new, dtype)

    spec = PartitionSpec(axis_name)

    # jax_op reads these annotations to type the operands, so they must be
    # objects, not strings (no `from __future__ import annotations` here).
    def exchange(
        w: jax.Array,
        send_idx: jax.Array,
        in_off: jax.Array,
        send_sz: jax.Array,
        out_off: jax.Array,
        recv_sz: jax.Array,
        final_idx: jax.Array,
    ) -> jax.Array:
        return jax.shard_map(
            body, mesh=mesh, in_specs=(spec,) * 7, out_specs=spec, check_vma=False
        )(w, send_idx, in_off, send_sz, out_off, recv_sz, final_idx)

    return exchange


class Rebalancer:
    """Owns the placement of every armed MoE layer of one model."""

    def __init__(self, layers: dict[int, torch.nn.Module]):
        from vllm_torchtpu.distributed.ep_mesh import (
            build_ep_mesh,
            ep_mesh_index,
            ep_rank_order,
            get_ep_group,
        )

        self.layers = layers
        any_layer = next(iter(layers.values()))
        config = any_layer.moe_config
        self.ep = config.ep_size
        self.num_experts = any_layer.global_num_experts
        self.slots = self.num_experts // self.ep + envs.TPU_EPLB_EXTRA_SLOTS
        self.max_copies = _max_copies(self.ep)
        mesh = build_ep_mesh()
        self.mesh_order = tuple(int(r) for r in ep_rank_order())
        self.mesh_index = int(ep_mesh_index())
        self.cpu_group = get_ep_group().cpu_group
        # Without copies a rank sends each of its slots at most once; with
        # them, the one holder of a busy expert may feed several ranks.
        self.buf = self.slots if self.max_copies == 1 else 2 * self.slots
        initial = initial_placement(
            self.num_experts, self.ep, envs.TPU_EPLB_EXTRA_SLOTS
        )
        self.placement = {lid: initial.copy() for lid in layers}
        self.window = {lid: np.zeros(self.num_experts) for lid in layers}
        self._mesh = mesh
        self._ops: dict[tuple, object] = {}
        self.steps = 0
        # Rebalance early and often while the traffic mix settles, then
        # less: the gap starts at the first step and doubles up to the cap.
        self.next_at = self.gap = max(1, envs.TPU_EPLB_FIRST_STEP)
        self.epoch = 0
        logger.info(
            "TPU_EPLB armed: %d MoE layers, %d experts over %d EP ranks, %d slots "
            "per rank, first rebalance at step %d, gaps doubling to %d steps",
            len(layers),
            self.num_experts,
            self.ep,
            self.slots,
            self.next_at,
            envs.TPU_EPLB_INTERVAL,
        )
        self._warm_up()

    def _exchange_op(self, t: torch.Tensor):
        """The exchange for one local expert-tensor shape and dtype."""
        from jax.sharding import PartitionSpec
        from torch.tpu.pallas import jax_op

        from vllm_torchtpu.distributed.ep_mesh import EP_AXIS_NAME

        key = (tuple(t.shape), t.dtype)
        op = self._ops.get(key)
        if op is None:
            spec = PartitionSpec(EP_AXIS_NAME)
            op = jax_op(
                f"pallas::tpu_eplb_exchange_{len(self._ops)}",
                _exchange_fn(EP_AXIS_NAME, self._mesh),
                mesh=self._mesh,
                input_partition_specs=(spec,) * 7,
                output_partition_specs=spec,
            )
            # The exchange returns the tensor it was given, re-slotted.
            op.register_fake(lambda w, *_operands: torch.empty_like(w))
            self._ops[key] = op
        return op

    def _operands(self, x: eplb_plan.Exchange, device) -> list[torch.Tensor]:
        return [
            torch.from_numpy(a).reshape(1, -1).to(device)
            for a in x.operands(self.mesh_index)
        ]

    def _install(self, layer, x: eplb_plan.Exchange) -> None:
        from vllm_torchtpu.utils import synchronize_tensors

        operands = self._operands(x, layer.w13_weight.device)
        for name in _EXPERT_TENSORS:
            t = getattr(layer, name)
            new = self._exchange_op(t)(t, *operands)
            # One whole-tensor copy into the parameter the compiled graphs
            # read: a fresh Parameter would recompile them.
            with torch.no_grad():
                t.copy_(new)
            del new
            synchronize_tensors([t])

    def _warm_up(self) -> None:
        """Compile the exchange programs at load rather than in the first
        rebalance: an identity exchange, on every rank at the same point."""
        t0 = time.perf_counter()
        lid, layer = next(iter(self.layers.items()))
        same = self.placement[lid]
        x = eplb_plan.plan_exchange(same, same, self.ep, self.buf, self.mesh_order)
        assert x is not None and x.moved == 0
        self._install(layer, x)
        logger.info("TPU_EPLB exchange compiled in %.1f s", time.perf_counter() - t0)

    def on_step(self, min_tokens_across_dp: int) -> None:
        """Once per engine step on every DP rank, before the step's device
        work; rebalances when due and every rank has tokens to serve."""
        if self.steps == 0:
            # Count served traffic only, not the warmup's dummy batches.
            for layer in self.layers.values():
                getattr(layer, LOAD_ATTR).zero_()
        self.steps += 1
        if self.steps >= self.next_at and min_tokens_across_dp > 0:
            self.gap = min(2 * self.gap, envs.TPU_EPLB_INTERVAL)
            self.next_at = self.steps + self.gap
            self.rebalance()

    def _read_loads(self) -> dict[int, np.ndarray]:
        lids = sorted(self.layers)
        local = torch.stack(
            [getattr(self.layers[lid], LOAD_ATTR) for lid in lids]
        ).cpu()
        total = local.to(torch.int64)
        torch.distributed.all_reduce(total, group=self.cpu_group)
        for lid in lids:
            getattr(self.layers[lid], LOAD_ATTR).zero_()
        return {lid: total[i].numpy() for i, lid in enumerate(lids)}

    def rebalance(self) -> None:
        from vllm_torchtpu.utils import synchronize_tensors

        t0 = time.perf_counter()
        # Drain this rank's queued work (a busy rank's input prep), so the
        # exchange programs below hold the same ops on every rank.
        synchronize_tensors()
        loads = self._read_loads()
        moved_layers = moved_slots = skipped = 0
        before, after = [], []
        for lid, load in loads.items():
            window = self.window[lid] + load
            self.window[lid] = _DECAY * window
            new, old_ratio, new_ratio = eplb_plan.plan_layer(
                window,
                self.placement[lid],
                self.ep,
                self.max_copies,
                envs.TPU_EPLB_MIN_GAIN,
            )
            x = None
            if new is not None:
                x = eplb_plan.plan_exchange(
                    self.placement[lid], new, self.ep, self.buf, self.mesh_order
                )
                skipped += x is None
            before.append(old_ratio)
            if x is None:
                after.append(old_ratio)
                continue
            layer = self.layers[lid]
            self._install(layer, x)
            log2phys, copies = eplb_plan.replica_table(
                new, self.num_experts, self.max_copies
            )
            table = getattr(layer, SLOTS_ATTR)
            table.copy_(
                torch.from_numpy(log2phys).reshape(table.shape).to(table.device)
            )
            counts = getattr(layer, COPIES_ATTR)
            counts.copy_(torch.from_numpy(copies).to(counts.device))
            self.placement[lid] = new
            after.append(new_ratio)
            moved_layers += 1
            moved_slots += x.moved
        synchronize_tensors()
        self.epoch += 1
        logger.info(
            "TPU_EPLB rebalance %d at step %d: %d/%d layers moved (%d slots, %d "
            "over the send buffer kept), busiest rank / mean load %.3f -> %.3f "
            "(mean over layers), %.0f ms",
            self.epoch,
            self.steps,
            moved_layers,
            len(loads),
            moved_slots,
            skipped,
            float(np.mean(before)),
            float(np.mean(after)),
            (time.perf_counter() - t0) * 1e3,
        )


def create(model: torch.nn.Module, dp_lockstep: bool) -> Rebalancer | None:
    """The rebalancer of `model`'s armed layers, or None with TPU_EPLB off.
    Call on every rank once the model has loaded: it compiles collectives."""
    if not enabled():
        return None
    if not dp_lockstep:
        # Rebalances run at the DP lockstep point (_dp_coordinated_step).
        raise ValueError("TPU_EPLB needs data parallelism with expert parallelism")
    layers = {
        _layer_index(m): m
        for m in model.modules()
        if getattr(m, SLOTS_ATTR, None) is not None
    }
    if not layers:
        raise RuntimeError("TPU_EPLB=1, but no MoE layer took expert-parallel slots")
    return Rebalancer(layers)
