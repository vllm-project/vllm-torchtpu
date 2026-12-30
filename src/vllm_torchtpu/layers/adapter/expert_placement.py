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
"""TPU_EXPERT_PLACEMENT=<json>: a static expert placement for expert parallelism.

The file names, per MoE layer, which global experts each EP rank holds and in
what slot order:

    {"experts": 384, "shards": 16,
     "layers": {"3": [[17, 250, ...24 ids...], ...16 ranks...],
                "7": [[94, 13, ...24 ids...], ...16 ranks...], ...}}

A listed layer is either:
  * A PERMUTATION (`extra_per_rank == 0`, default): one list per EP rank, each
    holding `experts / shards` experts, and every expert appears exactly once.
    Placement only moves experts between ranks; it adds no extra expert
    weights or memory. `permute_routers` renumbers the router into slot order,
    and every MoE kernel then sees an ordinary layer whose experts sit in
    contiguous blocks, so no kernel and no compiled program changes. Only an
    exact tie between two experts' selection scores can resolve differently,
    since top-k breaks ties by index.
  * A REPLICA TABLE (`extra_per_rank > 0`, built with `--extra-per-rank` in
    `vllm_torchtpu.tools.build_expert_placement`): each rank holds
    `experts / shards + extra_per_rank` distinct experts (up to `shards`
    replicas of hot experts across ranks), increasing per-rank expert weight
    memory proportionally to `(experts / shards + extra_per_rank) /
    (experts / shards)`. Replica layers leave their routers unrenumbered and
    remap routed expert ids to physical slots at runtime in `moe_routing.route`
    via `to_slots` (`pallas::eplb_to_slots`). Replica placement currently runs
    only on NVFP4 MoE layers' grouped-matmul path (`VllmNvfp4MoEMethod`):
    `fused_moe_ep` stands down, `adaptive_fused_moe` raises, and other quant
    methods or gateless runners whose routing bypasses `moe_routing.route` fail
    at load in `apply`.

Layers that are not listed keep the checkpoint's contiguous blocks.
`vllm_torchtpu.tools.build_expert_placement` builds a table from the routing
counts that `moe_routing_counts.py` records.

A placed layer's weights are indexed by slot: expert `ranks[r][j]` becomes
slot `r * (experts / shards + extra_per_rank) + j`.
  * `apply` points the layer's expert map at the placement before the weights
    load, so vLLM's weight loader and the fetch-time expert filter put expert
    `ranks[r][j]` in slot j of rank r;
  * for permutations (`extra_per_rank == 0`), `permute_routers` renumbers the
    router the same way once they have loaded: the gate's rows (and bias),
    `e_score_correction_bias`, and the expert ids in a hash-routed layer's
    table.
Both run for every model, drafters included, with no code in the model: the
TPU MoE runner calls `apply` for each layer it builds, and the model-loader
patch calls `permute_routers` between a loader writing the checkpoint and
post-processing it. A layer qualifies when its MoE runner computes the router
logits from a gate it holds and (for permutations) selects among single
experts rather than groups of them (DeepSeek-V4, GLM-5 and Qwen3-MoE, for
example).
"""

import functools
import json
import re
import subprocess
from dataclasses import dataclass, field

import numpy as np
import torch
from torch.tpu import pallas as _tpu_pallas

from vllm_torchtpu import envs
from vllm_torchtpu.kernels.eplb_to_slots import (
    eplb_to_slots as _eplb_to_slots_jax,
)
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)


def _fake_eplb_to_slots(
    topk_ids: torch.Tensor,
    _slot_table: torch.Tensor,
    _rep_counts: torch.Tensor,
) -> torch.Tensor:
    return torch.empty(topk_ids.shape, dtype=torch.int32, device=topk_ids.device)


# Registered at import (never lazily) so Dynamo traces cleanly inside MoE forward.
_eplb_to_slots_op = _tpu_pallas.jax_op("pallas::eplb_to_slots", _eplb_to_slots_jax)
_eplb_to_slots_op.register_fake(_fake_eplb_to_slots)

# `model.layers.7.ffn.experts` (a module prefix) and `layers.7.ffn.experts.3.w1`
# (a checkpoint tensor) both name layer 7.
_LAYER_RE = re.compile(r"(?:^|\.)layers\.(\d+)\.")
# A drafter's MoE layer i is layer n + i of an n-layer target. A DSpark
# drafter builds it as module `layers.{n + i}` from the checkpoint's
# `mtp.{i}.*` tensors; Qwen3.5 and Qwen3-Next MTP name both the module and the
# tensors `mtp.layers.{i}.*`.
_DRAFTER_RE = re.compile(r"(?:^|\.)mtp\.(?:layers\.)?(\d+)\.")
# A stalled GCS or metadata endpoint must not hang model init on every rank.
_GCS_READ_TIMEOUT_S = 120

# The attribute a placed RoutedExperts layer holds its slot order under:
# entry s is the checkpoint's id of the expert in slot s (permutations only,
# also marking router-permutation eligibility).
EXPERT_ORDER_ATTR = "_tpu_expert_order"
# Checkpoint expert id per physical slot for replica layers (kept separate from
# EXPERT_ORDER_ATTR so permute_routers skips replica layers).
_SLOT_EXPERTS_ATTR = "_tpu_slot_experts"
# Set on a placed RoutedExperts layer once its router is in slot order.
ROUTER_RENUMBERED_ATTR = "_tpu_router_renumbered"
_HOST_SLOT_TABLE = "_tpu_expert_slot_table_host"
_HOST_REP_COUNTS = "_tpu_expert_rep_counts_host"
_HOST_NUM_SLOTS = "_tpu_expert_num_slots_host"

# Layer index -> the EP rank whose slots this process's expert map holds, for
# every layer whose expert map follows the placement. The fetch-time filter
# consults the placement only for these, and at exactly that rank, so it keeps
# what the expert map loads by construction (under hierarchical EP the rank is
# the chip's, not the one the dp/pcp/tp formula gives), and a layer the
# placement was never applied to keeps the default filter.
_APPLIED_LAYERS: dict[int, int] = {}
# The placed layers whose router `permute_routers` has renumbered.
_PERMUTED_LAYERS: set[int] = set()
# Placed layers using EPLB replica tables (routed ids remapped at runtime).
_REPLICA_LAYERS: set[int] = set()


@dataclass(frozen=True)
class Placement:
    experts: int
    shards: int
    layers: dict[int, tuple[tuple[int, ...], ...]]
    extra_per_rank: int = 0
    slot_tables: dict[int, tuple[np.ndarray, np.ndarray]] = field(
        default_factory=dict, repr=False, compare=False
    )

    def has_replicas(self, layer: int) -> bool:
        return layer in self.slot_tables

    def num_slots(self) -> int:
        return self.experts + self.shards * self.extra_per_rank

    def ranks(self, layer: int) -> tuple[tuple[int, ...], ...] | None:
        """Per rank, the global experts it holds in slot order; None if unlisted."""
        return self.layers.get(layer)

    def slot_order(self, layer: int) -> tuple[int, ...]:
        """Entry s: the expert in slot s, r * (experts / shards) + j."""
        return tuple(e for held in self.layers[layer] for e in held)

    def slot_table(self, layer: int) -> list[int]:
        """Entry e: the slot holding expert e."""
        slot = [0] * self.experts
        for s, e in enumerate(self.slot_order(layer)):
            slot[e] = s
        return slot


def parse(table: dict, source: str = "<dict>") -> Placement:
    """Validate a placement table: each listed layer permutes its experts over
    the ranks, or replicates hot experts when ``extra_per_rank > 0``."""
    experts = int(table["experts"])
    shards = int(table["shards"])
    extra_per_rank = int(table.get("extra_per_rank", 0))
    if experts <= 0 or shards <= 0:
        raise ValueError(
            f"expert placement {source}: experts and shards must be positive, "
            f"not {experts} and {shards}"
        )
    if extra_per_rank < 0:
        raise ValueError(
            f"expert placement {source}: extra_per_rank must be non-negative, "
            f"not {extra_per_rank}"
        )
    if experts % shards:
        raise ValueError(
            f"expert placement {source}: {experts} experts do not divide over "
            f"{shards} ranks"
        )
    per_rank = experts // shards + extra_per_rank
    layers = {}
    slot_tables: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for key, ranks in table["layers"].items():
        try:
            layer = int(key)
        except ValueError:
            raise ValueError(
                f"expert placement {source}: layer key {key!r} is not a layer index"
            ) from None
        if layer < 0:
            raise ValueError(f"expert placement {source}: layer {key} is negative")
        if layer in layers:
            raise ValueError(
                f"expert placement {source}: layer {layer} is listed twice"
            )
        if len(ranks) != shards or any(len(held) != per_rank for held in ranks):
            raise ValueError(
                f"expert placement {source}: layer {key} must list {shards} "
                f"ranks of {per_rank} experts each"
            )
        ranks = tuple(tuple(int(e) for e in held) for held in ranks)
        if extra_per_rank == 0:
            if sorted(e for held in ranks for e in held) != list(range(experts)):
                raise ValueError(
                    f"expert placement {source}: layer {key} must hold each of "
                    f"the {experts} experts exactly once"
                )
        else:
            by_expert: list[list[int]] = [[] for _ in range(experts)]
            for r, held in enumerate(ranks):
                if len(set(held)) != per_rank:
                    raise ValueError(
                        f"expert placement {source}: layer {key} rank {r} holds "
                        "duplicate experts"
                    )
                for j, e in enumerate(held):
                    if e < 0 or e >= experts:
                        raise ValueError(
                            f"expert placement {source}: layer {key} has "
                            f"out-of-range expert {e}"
                        )
                    by_expert[e].append(r * per_rank + j)
            if not all(by_expert):
                raise ValueError(
                    f"expert placement {source}: layer {key} omits experts"
                )
            rep_counts = np.array([len(s) for s in by_expert], dtype=np.int32)
            slot_table = np.full((experts, int(rep_counts.max())), -1, dtype=np.int32)
            for e, slots_e in enumerate(by_expert):
                slot_table[e, : len(slots_e)] = slots_e
            slot_tables[layer] = (slot_table, rep_counts)
        layers[layer] = ranks
    return Placement(
        experts=experts,
        shards=shards,
        layers=layers,
        extra_per_rank=extra_per_rank,
        slot_tables=slot_tables,
    )


def _read(uri: str) -> str:
    if uri.startswith("gs://"):
        try:
            return subprocess.run(
                ["gcloud", "storage", "cat", uri],
                check=True,
                capture_output=True,
                text=True,
                timeout=_GCS_READ_TIMEOUT_S,
            ).stdout
        except FileNotFoundError as e:
            raise RuntimeError(
                f"TPU_EXPERT_PLACEMENT={uri} is read with the gcloud CLI, which "
                "this image does not have; copy the table to a local path"
            ) from e
        except subprocess.TimeoutExpired as e:
            raise RuntimeError(
                f"TPU_EXPERT_PLACEMENT={uri}: gcloud storage cat timed out after "
                f"{_GCS_READ_TIMEOUT_S} s"
            ) from e
        except subprocess.CalledProcessError as e:
            raise RuntimeError(
                f"TPU_EXPERT_PLACEMENT={uri}: gcloud storage cat failed: "
                f"{e.stderr.strip()}"
            ) from e
    with open(uri) as f:
        return f.read()


def _unique_keys(pairs: list[tuple[str, object]]) -> dict[str, object]:
    """A JSON object as a dict, refusing a key it repeats (json.loads would
    silently keep the last)."""
    seen = set()
    for key, _ in pairs:
        if key in seen:
            raise ValueError(f"key {key!r} appears twice")
        seen.add(key)
    return dict(pairs)


@functools.cache
def _load(path: str) -> Placement:
    """The table, read once per process: the expert maps, the fetch filter and
    the routers all follow the same read, even if the file is rewritten."""
    try:
        table = json.loads(_read(path), object_pairs_hook=_unique_keys)
    except ValueError as e:  # also json.JSONDecodeError
        raise ValueError(f"expert placement {path}: {e}") from e
    return parse(table, path)


def reset_model_state() -> None:
    """Forget the layers placed so far and the target's depth, so a second
    model load in the process starts from nothing; the table read is kept."""
    _target_layers.cache_clear()
    _APPLIED_LAYERS.clear()
    _PERMUTED_LAYERS.clear()
    _REPLICA_LAYERS.clear()


def clear_cache() -> None:
    """Forget every table read so far, for a caller that rewrites one, and
    every model's placement state."""
    _load.cache_clear()
    reset_model_state()


def current() -> Placement | None:
    """The process's placement, or None when TPU_EXPERT_PLACEMENT is unset."""
    value = envs.TPU_EXPERT_PLACEMENT
    return _load(value) if value else None


def compile_key_factor() -> dict[str, object] | None:
    """Compile-cache descriptor for replica placement (None if unplaced/perm)."""
    placement = current()
    if placement is None or placement.extra_per_rank == 0:
        return None
    return {
        "extra_per_rank": placement.extra_per_rank,
        "slot_tables": {
            layer: list(table.shape)
            for layer, (table, _) in sorted(placement.slot_tables.items())
        },
    }


def layer_index(name: str) -> int | None:
    """The table layer a module prefix or checkpoint tensor name belongs to:
    its decoder layer, or n + i for a drafter's MoE layer i (an n-layer
    target)."""
    drafter = _DRAFTER_RE.search(name)
    if drafter is not None:
        return _target_layers() + int(drafter.group(1))
    m = _LAYER_RE.search(name)
    return int(m.group(1)) if m else None


def placed_ranks(name: str) -> tuple[tuple[int, ...], ...] | None:
    """The placement of the layer `name` belongs to, or None if it has none."""
    placement = current()
    layer = layer_index(name)
    if placement is None or layer is None:
        return None
    return placement.ranks(layer)


def has_applied_layers() -> bool:
    return bool(_APPLIED_LAYERS)


def fetch_filter_ids(name: str) -> frozenset[int] | None:
    """The experts the fetch-time filter keeps for this tensor's layer.

    None defers to the default contiguous filter: either there is no
    placement for the layer, or it was not applied to it. Otherwise the
    experts of the EP rank `apply` built the layer's expert map for, so the
    fetch and the expert map cannot pick different ranks.
    """
    layer = layer_index(name)
    placement = current()
    if placement is None or layer is None or layer not in _APPLIED_LAYERS:
        return None
    ranks = placement.ranks(layer)
    if ranks is None:
        return None
    return frozenset(ranks[_APPLIED_LAYERS[layer]])


def _unsupported_routing(runner, *, replica: bool = False) -> str | None:
    """Why placement cannot preserve this layer's routing, if it cannot.

    Permutations renumber the router, so the runner must hold the gate and
    select among single experts rather than contiguous groups or via a custom
    routing function. Replica layers remap routed ids inside
    `moe_routing.route()`, so grouped top-k and custom routing functions are
    allowed, while gateless runners whose routing bypasses `route()` are
    still refused.
    """
    layer = runner.routed_experts
    if runner.gate is None:
        return "computes its router logits outside the MoE layer"
    if not replica:
        if layer.use_grouped_topk and (layer.num_expert_group or 1) > 1:
            return "selects its experts in groups of contiguous expert ids"
        if layer.custom_routing_function is not None:
            return "routes with a custom routing function"
    return None


def num_slots(layer) -> int | None:
    """Physical slot count (including EPLB replicas) if replica-placed, else None."""
    return getattr(layer, _HOST_NUM_SLOTS, None)


def local_num_experts_override(layer, default_local: int) -> int:
    """Return expanded local expert count before weight allocation for replicas."""
    placement = current()
    if placement is None or placement.extra_per_rank == 0:
        return default_local
    name = str(getattr(layer, "layer_name", ""))
    layer_idx = layer_index(name)
    if layer_idx is None:
        return default_local
    ranks = placement.ranks(layer_idx)
    if ranks is None or not placement.has_replicas(layer_idx):
        return default_local
    parallel = layer.moe_config.moe_parallel_config
    if not parallel.use_ep or parallel.ep_size != placement.shards:
        raise ValueError(
            f"{name}: replica placement is for EP {placement.shards}, layer has "
            f"use_ep={parallel.use_ep}, ep_size={parallel.ep_size}"
        )
    return len(ranks[0])


def unplaceable_reason(runner) -> str | None:
    """Why no table can name this MoE layer or keep its routing, or None: a
    table names it by its layer index, and renumbering its experts must keep
    its routing. `apply` checks the layer's expert map at load."""
    if layer_index(runner.routed_experts.layer_name) is None:
        return "has no layer index"
    return _unsupported_routing(runner)


def apply(runner) -> bool:
    """Point a MoE layer's expert map at its placement; True if it is placed.

    Called for every MoE layer by the TPU MoE runner's constructor: before the
    weights load, whatever the layer's quant method and kernel. The router is
    renumbered to match after the load, by `permute_routers`.
    """
    placement = current()
    if placement is None:
        return False
    layer = runner.routed_experts
    name = layer.layer_name
    layer_idx = layer_index(name)
    ranks = placed_ranks(name)
    if layer_idx is None or ranks is None:
        return False
    manager = layer.expert_map_manager
    if manager.global_num_experts != placement.experts or manager.ep_size != (
        placement.shards
    ):
        raise ValueError(
            f"expert placement {envs.TPU_EXPERT_PLACEMENT} is for "
            f"{placement.shards} ranks x {placement.experts} experts; "
            f"{name} has {manager.ep_size} x {manager.global_num_experts}"
        )
    if manager.num_fused_shared_experts or manager.expert_mask is not None:
        raise ValueError(
            f"expert placement: {name} fuses shared experts into its expert "
            "map, which a placement does not describe"
        )
    if (
        layer.moe_config.moe_parallel_config.enable_eplb
        or manager.placement_strategy != "linear"
    ):
        raise ValueError(
            f"expert placement: vLLM already places {name}'s experts "
            f"(EPLB or {manager.placement_strategy!r} placement)"
        )
    is_replica = placement.has_replicas(layer_idx)
    unsupported = _unsupported_routing(runner, replica=is_replica)
    if unsupported is not None:
        why = (
            "so its routed expert ids may bypass moe_routing.route()"
            if is_replica
            else "so renumbering its experts would change which ones its tokens select"
        )
        raise ValueError(f"expert placement: {name} {unsupported}, {why}")
    _target_layers()  # cached under the model config, for the loader's threads
    rank = manager.ep_rank
    held = ranks[rank]
    if is_replica:
        w13 = getattr(layer, "w13_weight", None)
        allocated = w13.shape[0] if w13 is not None else manager.local_num_experts
        if allocated != len(held):
            raise ValueError(
                f"expert placement: {name} allocated {allocated} local experts "
                f"on rank {rank}, replica placement needs {len(held)}"
            )
    elif len(held) != manager.local_num_experts:
        # A permutation keeps every rank's expert count, so only the map moves.
        raise ValueError(
            f"expert placement: {name} holds {manager.local_num_experts} "
            f"experts on rank {rank}, the placement {len(held)}"
        )
    # Built on the host: the runner is built under the target device, where
    # the scatter would run on the chip and cost a host sync per layer.
    expert_map = torch.full((placement.experts,), -1, dtype=torch.int32, device="cpu")
    expert_map[list(held)] = torch.arange(len(held), dtype=torch.int32, device="cpu")
    # A single shard leaves no expert map to take the device from.
    device = (
        manager.expert_map.device
        if manager.expert_map is not None
        else torch.get_default_device()
    )
    manager._expert_map = expert_map.to(device)
    layer.update_expert_map_info()
    if is_replica:
        slot_table, rep_counts = placement.slot_tables[layer_idx]
        setattr(layer, _HOST_SLOT_TABLE, slot_table)
        setattr(layer, _HOST_REP_COUNTS, rep_counts)
        setattr(layer, _HOST_NUM_SLOTS, placement.num_slots())
        setattr(layer, _SLOT_EXPERTS_ATTR, placement.slot_order(layer_idx))
        _REPLICA_LAYERS.add(layer_idx)
    else:
        setattr(layer, EXPERT_ORDER_ATTR, placement.slot_order(layer_idx))
    _APPLIED_LAYERS[layer_idx] = rank
    logger.info_once(
        "Expert placement %s applied: rank %d of %d, %d placed layers",
        envs.TPU_EXPERT_PLACEMENT,
        rank,
        placement.shards,
        len(placement.layers),
    )
    return True


@functools.cache
def _target_layers() -> int:
    from vllm.config import get_current_vllm_config

    # hf_text_config: a multimodal config (Qwen3.5-MoE, for example) keeps
    # num_hidden_layers on its text config.
    model_config = get_current_vllm_config().model_config
    return model_config.hf_text_config.num_hidden_layers


def expert_order(layer) -> tuple[int, ...] | None:
    """A permutation-placed layer's slot order (entry s: expert in slot s), or None."""
    return getattr(layer, EXPERT_ORDER_ATTR, None)


def slot_experts(layer) -> tuple[int, ...] | None:
    """Checkpoint expert id for every physical slot on any placed layer, or None."""
    order = expert_order(layer)
    if order is not None:
        return order
    return getattr(layer, _SLOT_EXPERTS_ATTR, None)


def _router_tensors(runner) -> list[tuple[str, torch.Tensor]]:
    """The tensors that number a layer's experts, as (kind, tensor): "rows"
    for one indexed by expert along dim 0, "ids" for one holding expert ids."""
    layer = runner.routed_experts
    gate = runner.gate
    tensors = [("rows", gate.weight)]
    if getattr(gate, "bias", None) is not None:
        tensors.append(("rows", gate.bias))
    if layer.e_score_correction_bias is not None:
        tensors.append(("rows", layer.e_score_correction_bias))
    # The table the TPU MoE path routes hash layers with (moe_routing).
    if getattr(layer, "hash_indices_table", None) is not None:
        tensors.append(("ids", layer.hash_indices_table))
    # One entry per tensor, so none is permuted twice: a model may pass its
    # gate's own bias as the score bias (vLLM's K2 Horizon does).
    tensors = list({id(t): (kind, t) for kind, t in tensors}.values())
    known = {id(t) for _, t in tensors}
    other = [n for n, p in gate.named_parameters() if id(p) not in known]
    if other:
        raise ValueError(
            f"expert placement: {layer.layer_name}'s gate also holds {other}, "
            "which renumbering its experts does not cover"
        )
    experts = layer.global_num_experts
    shapes = [tuple(t.shape) for kind, t in tensors if kind == "rows"]
    if any(shape[0] != experts for shape in shapes):
        raise ValueError(
            f"expert placement: {layer.layer_name}'s router tensors {shapes} "
            f"are not all indexed by its {experts} experts"
        )
    return tensors


def permute_routers(model: torch.nn.Module) -> None:
    """Renumber the routers of `model`'s placed MoE layers into slot order.

    The model-loader patch calls this for every model a loader builds, the
    drafter included, once the checkpoint is written and before
    process_weights_after_loading stages anything from the router. Each
    layer's router is renumbered once: a layer already in slot order is left
    alone, so a second call cannot permute it twice.
    """
    if not _APPLIED_LAYERS:
        return
    renumbered = 0
    for module in model.modules():
        layer = getattr(module, "routed_experts", None)
        order = None if layer is None else expert_order(layer)
        if layer is None or order is None:
            continue
        if getattr(layer, ROUTER_RENUMBERED_ATTR, False):
            continue
        tensors = _router_tensors(module)
        rows = torch.tensor(order, dtype=torch.long)
        slots = torch.empty_like(rows)
        slots[rows] = torch.arange(len(order))
        for kind, tensor in tensors:
            host = tensor.data.to("cpu")
            permuted = host[rows] if kind == "rows" else slots[host.long()]
            # One whole-tensor copy: slice writes into a device tensor leak on
            # this backend (see _HostStagedParams in the DeepSeek-V4 model).
            tensor.data.copy_(permuted.to(host.dtype))
        setattr(layer, ROUTER_RENUMBERED_ATTR, True)
        index = layer_index(layer.layer_name)
        assert index is not None  # `apply` placed the layer by its index
        _PERMUTED_LAYERS.add(index)
        renumbered += 1
    if renumbered:
        logger.info(
            "Expert placement: renumbered the routers of %d placed MoE layers.",
            renumbered,
        )


def check_routers_permuted() -> None:
    """Refuse to serve a placed layer whose router was never renumbered: its
    experts sit in slot order, so its router would pick the wrong ones. Call
    once every model of the process has loaded."""
    missing = sorted(set(_APPLIED_LAYERS) - _PERMUTED_LAYERS - _REPLICA_LAYERS)
    if missing:
        raise RuntimeError(
            f"TPU_EXPERT_PLACEMENT={envs.TPU_EXPERT_PLACEMENT} placed the "
            f"experts of MoE layers {missing}, but their routers were never "
            "renumbered: the model was loaded without passing through "
            "vLLM's process_weights_after_loading, where the model-loader "
            "patch calls expert_placement.permute_routers"
        )
    placement = current()
    unused = sorted(set(placement.layers) - set(_APPLIED_LAYERS)) if placement else []
    if unused:
        logger.warning(
            "TPU_EXPERT_PLACEMENT=%s lists layers %s, which have no MoE layer "
            "in this process: another pipeline stage's, or a table built for "
            "another model",
            envs.TPU_EXPERT_PLACEMENT,
            unused,
        )


def register_slots_buffer(layer, *, device: torch.device) -> None:
    """Register EPLB replica LUT buffers (None when not replica-placed)."""
    slot_table = getattr(layer, _HOST_SLOT_TABLE, None)
    rep_counts = getattr(layer, _HOST_REP_COUNTS, None)
    tbl_buf = (
        None
        if slot_table is None
        else torch.from_numpy(slot_table.astype(np.int32, copy=True)).to(device)
    )
    rep_buf = (
        None
        if rep_counts is None
        else torch.from_numpy(rep_counts.astype(np.int32, copy=True)).to(device)
    )
    layer.register_buffer("_expert_slot_table", tbl_buf, persistent=False)
    layer.register_buffer("_expert_rep_counts", rep_buf, persistent=False)


def to_slots(layer, topk_ids: torch.Tensor) -> torch.Tensor:
    """Routed expert ids -> physical slots (negative ids stay as they are)."""
    table = getattr(layer, "_expert_slot_table", None)
    rep_counts = getattr(layer, "_expert_rep_counts", None)
    if table is None or rep_counts is None:
        return topk_ids
    if (
        _eplb_to_slots_op is not None
        and topk_ids.device.type == "tpu"
        and topk_ids.ndim == 2
        and table.shape[1] < 128
    ):
        return _eplb_to_slots_op(topk_ids.to(torch.int32), table, rep_counts).to(
            topk_ids.dtype
        )
    safe = topk_ids.clamp(min=0, max=table.shape[0] - 1).to(torch.long)
    reps = rep_counts[safe]
    if topk_ids.ndim == 2:
        t_idx = torch.arange(
            topk_ids.shape[0], device=topk_ids.device, dtype=torch.int32
        )[:, None]
        k_idx = torch.arange(
            topk_ids.shape[1], device=topk_ids.device, dtype=torch.int32
        )[None, :]
        pick = (t_idx + k_idx) % reps
    else:
        pick = (
            torch.arange(
                topk_ids.numel(), device=topk_ids.device, dtype=torch.int32
            ).reshape(topk_ids.shape)
            % reps
        )
    placed = table[safe, pick.to(torch.long)]
    valid = (topk_ids >= 0) & (topk_ids < table.shape[0])
    return torch.where(valid, placed, torch.where(topk_ids >= 0, -1, topk_ids)).to(
        topk_ids.dtype
    )
