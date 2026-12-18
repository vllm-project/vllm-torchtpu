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

A listed layer is a PERMUTATION of its experts in its first experts / shards
slots per rank (24 above), where every expert appears exactly once. Optionally,
a table may specify ``"copies_per_rank": C`` (default 0) so each rank appends
``C`` trailing copy slots holding redundant copies of other ranks' primaries
(up to ``REPLICA_INSTANCES`` total instances per expert across distinct ranks).
Layers that are not listed keep the checkpoint's contiguous blocks.

A placed layer is renumbered at load: expert `ranks[r][j]` becomes expert
`r * (experts / shards) + j`, its SLOT.
  * `apply` points the layer's expert map at the placement before the weights
    load, so vLLM's weight loader and the fetch-time expert filter put expert
    `ranks[r][j]` in slot j of rank r;
  * `permute_routers` renumbers the router the same way once they have
    loaded: the gate's rows (and bias), `e_score_correction_bias`, and the
    expert ids in a hash-routed layer's table.
Both run for every model, drafters included, with no code in the model: the
TPU MoE runner calls `apply` for each layer it builds, and the model-loader
patch calls `permute_routers` between a loader writing the checkpoint and
post-processing it. A layer qualifies when its MoE runner computes the router
logits from a gate it holds and selects among single experts rather than
groups of them (DeepSeek-V4, GLM-5 and Qwen3-MoE, for example).

For permutation-only tables (``copies_per_rank == 0``), every MoE kernel sees
an ordinary layer whose experts sit in contiguous blocks, so no kernel and no
compiled program changes. Tables with ``copies_per_rank > 0`` append trailing
copy slots per rank, require NVFP4 Ragged A2A (``TPU_MOE_RAGGED_A2A=1``), and
split compilation cache keys via ``Placement.copy_compile_digest()``. The
router computes the same scores in slot order, so tokens select the same
experts with the same weights. Only an exact tie between two experts' selection
scores can resolve differently, since top-k breaks ties by index. With bf16
router logits such ties are common enough that greedy outputs drift from the
unplaced model's within a few dozen tokens; a tie carries no router preference,
so quality does not move.
"""

from __future__ import annotations

import functools
import hashlib
import importlib
import inspect
import json
import re
import subprocess
import sys
import threading
import types
from dataclasses import dataclass
from typing import Literal, Protocol, cast

import numpy as np
import torch

from vllm_torchtpu import envs, sync_host_expert_map_cache
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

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

# The attribute a placed RoutedExperts layer holds its primary slot order under:
# entry s is the checkpoint's id of the primary expert in slot s.
EXPERT_ORDER_ATTR = "_tpu_expert_order"
# Set on a placed RoutedExperts layer once its router is in slot order.
ROUTER_RENUMBERED_ATTR = "_tpu_router_renumbered"

_COPY_SLOT_HOOK_ATTR = "_tpu_copy_slot_hook"
_COPY_SLOT_ORIG_FACTORY_ATTR = "_tpu_copy_slot_orig_factory"
_FACTORY_NAME = "FusedMoEFactory"
_CALC_MAPS_NAME = "_calculate_expert_maps"
_EXPERT_MAP_ATTR = "_expert_map"
_LOCAL_EXPERTS_ATTR = "_local_num_experts"


class _FactoryLocalState(threading.local):
    """Thread-local layer prefix captured while ``FusedMoEFactory`` builds a layer."""

    prefix: str = ""


_FACTORY_STATE = _FactoryLocalState()

# Layer index -> the EP rank whose slots this process's expert map holds, for
# every layer whose expert map follows the placement. The fetch-time filter
# consults the placement only for these, and at exactly that rank, so it keeps
# what the expert map loads by construction (under hierarchical EP the rank is
# the chip's, not the one the dp/pcp/tp formula gives), and a layer the
# placement was never applied to keeps the default filter.
_APPLIED_LAYERS: dict[int, int] = {}
# The placed layers whose router `permute_routers` has renumbered.
_PERMUTED_LAYERS: set[int] = set()


class _ExchangePlanModule(Protocol):
    """Minimal protocol for lazily imported ``exchange_plan`` helpers."""

    REPLICA_GROUPS: int
    REPLICA_INSTANCES: int
    REPLICA_PLAN_MAX_RANKS: int
    REPLICA_PLAN_SLOTS: int
    REPLICA_RANK_INSTANCES: int
    REPLICA_TABLE_ROWS: int

    def replica_plan_supported(self, ep_size: int, slots_per_rank: int) -> bool:
        """Return whether ``(ep_size, slots_per_rank)`` fits the replica table."""

    def replica_plan_table(
        self, replicas: np.ndarray, *, slots_per_rank: int, ep_size: int
    ) -> np.ndarray:
        """Build the ``[40, 128]`` int32 replica lookup table."""


def _exchange_plan_module() -> _ExchangePlanModule:
    """Import ``exchange_plan`` lazily to keep host/permutation paths JAX-free."""
    # Deferred: exchange_plan imports JAX/Pallas at module top.
    return cast(
        "_ExchangePlanModule",
        importlib.import_module("vllm_torchtpu.kernels.ragged_a2a.exchange_plan"),
    )


@dataclass(frozen=True)
class Placement:
    """Validated per-layer expert placement with optional trailing copy slots."""

    experts: int
    shards: int
    layers: dict[int, tuple[tuple[int, ...], ...]]
    copies_per_rank: int = 0

    @property
    def per_rank(self) -> int:
        """Primary expert slots hosted per EP rank (``experts // shards``)."""
        return self.experts // self.shards

    @property
    def slots_per_rank(self) -> int:
        """Total physical slots per EP rank (primaries followed by copies)."""
        return self.per_rank + self.copies_per_rank

    @property
    def placed_layers(self) -> tuple[int, ...]:
        """Sorted layer indices listed in this placement table."""
        return tuple(sorted(self.layers))

    def ranks(self, layer: int) -> tuple[tuple[int, ...], ...] | None:
        """Per rank, the global experts it holds in slot order; None if unlisted."""
        return self.layers.get(layer)

    def primary_order(self, layer: int) -> tuple[int, ...]:
        """Return primary checkpoint expert IDs in router slot order ``0..E-1``.

        Args:
            layer: Placed layer index.

        Returns:
            Tuple of length ``experts`` holding the first ``per_rank`` entries
            of each rank in rank order.
        """
        per_rank = self.per_rank
        return tuple(
            expert for held in self.layers[layer] for expert in held[:per_rank]
        )

    def slot_order(self, layer: int) -> tuple[int, ...]:
        """Return all checkpoint expert IDs in physical weight-load slot order.

        Args:
            layer: Placed layer index.

        Returns:
            Tuple of length ``shards * slots_per_rank`` spanning every rank's
            primaries followed by its trailing copy slots.
        """
        return tuple(expert for held in self.layers[layer] for expert in held)

    def slot_table(self, layer: int) -> list[int]:
        """Entry e: the primary slot holding expert e."""
        slot = [0] * self.experts
        for primary_slot, expert in enumerate(self.primary_order(layer)):
            slot[expert] = primary_slot
        return slot

    def replica_slots_array(self, layer: int) -> np.ndarray:
        """Build the ``[3, shards * copies_per_rank]`` int32 replica slot table.

        Row 0 holds each copy slot's own physical slot, row 1 holds its
        primary's physical slot, and row 2 holds its 1-based contiguous replica
        index among that primary's copies.

        Args:
            layer: Placed layer index.

        Returns:
            Int32 NumPy array of shape ``(3, shards * copies_per_rank)``.
        """
        copies = self.copies_per_rank
        if copies == 0:
            exchange_plan = _exchange_plan_module()
            return np.empty((int(exchange_plan.REPLICA_TABLE_ROWS), 0), dtype=np.int32)
        per_rank = self.per_rank
        slots_per_rank = self.slots_per_rank
        primary_phys = {
            expert: (primary_slot // per_rank) * slots_per_rank
            + (primary_slot % per_rank)
            for primary_slot, expert in enumerate(self.primary_order(layer))
        }
        own_slots: list[int] = []
        prim_slots: list[int] = []
        replica_indices: list[int] = []
        seen: dict[int, int] = {}
        for rank_idx, held in enumerate(self.layers[layer]):
            base_slot = rank_idx * slots_per_rank + per_rank
            for copy_offset, expert in enumerate(held[per_rank:]):
                own_slots.append(base_slot + copy_offset)
                prim_slots.append(primary_phys[expert])
                next_idx = seen.get(expert, 0) + 1
                seen[expert] = next_idx
                replica_indices.append(next_idx)
        return np.asarray([own_slots, prim_slots, replica_indices], dtype=np.int32)

    def replica_plan_refusal_reason(self, layer: int) -> str | None:
        """Return why ``replica_plan_table`` cannot encode ``layer``, or None.

        Checks the ``exchange_plan.replica_plan_table`` capacity bounds without
        raising: ``replica_plan_supported(shards, slots_per_rank)``, distinct
        replicated expert count ``<= REPLICA_GROUPS``, and replicated instances
        hosted on any single rank ``<= REPLICA_RANK_INSTANCES``.

        Args:
            layer: Placed layer index.

        Returns:
            Descriptive refusal string if ``layer`` exceeds table limits, else None.
        """
        exchange_plan = _exchange_plan_module()
        num_slots = self.shards * self.slots_per_rank
        if not exchange_plan.replica_plan_supported(self.shards, self.slots_per_rank):
            return (
                f"{num_slots} slots over {self.shards} ranks: the balanced "
                f"replica choice takes at most {exchange_plan.REPLICA_PLAN_SLOTS} "
                f"slots and {exchange_plan.REPLICA_PLAN_MAX_RANKS} ranks"
            )
        per_rank = self.per_rank
        replicated_experts = {
            expert for held in self.layers[layer] for expert in held[per_rank:]
        }
        max_groups = int(exchange_plan.REPLICA_GROUPS)
        if len(replicated_experts) > max_groups:
            return (
                f"{len(replicated_experts)} replicated experts over {num_slots} "
                f"slots and {self.shards} ranks: the balanced replica choice "
                f"takes at most {max_groups} replicated experts"
            )
        max_per_rank = int(exchange_plan.REPLICA_RANK_INSTANCES)
        for rank_idx, held in enumerate(self.layers[layer]):
            rank_instances = sum(1 for expert in held if expert in replicated_experts)
            if rank_instances > max_per_rank:
                return (
                    f"rank {rank_idx} holds {rank_instances} instances of "
                    "replicated experts; the balanced replica choice takes at "
                    f"most {max_per_rank}"
                )
        return None

    def replica_plan_for_layer(self, layer: int) -> np.ndarray:
        """Build the ``[40, 128]`` int32 ``exchange_plan`` replica table.

        Args:
            layer: Placed layer index.

        Returns:
            Int32 replica plan lookup table consumed by ``exchange_plan``.
        """
        exchange_plan = _exchange_plan_module()
        return exchange_plan.replica_plan_table(
            self.replica_slots_array(layer),
            slots_per_rank=self.slots_per_rank,
            ep_size=self.shards,
        )

    def copy_compile_digest(self) -> str:
        """Compute a canonical SHA-256 digest for copy-slot compile cache keys.

        Captures table geometry, placed layer indices, and per-layer
        ``replica_plan_table`` buildability (arm-time mesh/top-k balance
        factors such as DP, TP, and top-k are hashed separately by vLLM's
        compile config). Same-geometry tables with matching plan-table
        buildability reuse compiled executables while plan-table fallbacks
        split cleanly.

        Returns:
            Hexadecimal SHA-256 digest string.
        """
        replica_plan_buildable = [
            self.replica_plan_refusal_reason(layer_idx) is None
            for layer_idx in self.placed_layers
        ]
        payload = {
            "experts": self.experts,
            "shards": self.shards,
            "copies_per_rank": self.copies_per_rank,
            "placed_layers": list(self.placed_layers),
            "replica_plan_buildable": replica_plan_buildable,
        }
        encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
        return hashlib.sha256(encoded).hexdigest()


def _check_copies(
    source: str,
    layer_key: str,
    ranks: tuple[tuple[int, ...], ...],
    experts: int,
    per_rank: int,
) -> None:
    """Validate trailing copy slots on one layer.

    Each copy must name a valid expert ID in ``0..experts - 1``, no rank may
    hold two instances of the same expert (primary + copy or duplicate copies),
    and total instances (primary + copies) per expert must not exceed
    ``REPLICA_INSTANCES``.

    Args:
        source: Human-readable placement source path for error context.
        layer_key: Original layer key string from the JSON object.
        ranks: Per-rank tuples of length ``per_rank + copies_per_rank``.
        experts: Total logical experts in the layer.
        per_rank: Primary expert count per EP rank.

    Raises:
        ValueError: If any copy ID is out of range, duplicates a slot on the
            same rank, or exceeds ``REPLICA_INSTANCES`` total instances.
    """
    exchange_plan = _exchange_plan_module()
    max_instances = int(exchange_plan.REPLICA_INSTANCES)
    instance_counts = dict.fromkeys(range(experts), 1)
    for rank_idx, held in enumerate(ranks):
        primaries = set(held[:per_rank])
        seen_on_rank = set(primaries)
        for expert in held[per_rank:]:
            if not 0 <= expert < experts:
                msg = (
                    f"expert placement {source}: layer {layer_key} rank {rank_idx} "
                    f"copies expert {expert}, outside 0..{experts - 1}"
                )
                raise ValueError(msg)
            if expert in primaries:
                msg = (
                    f"expert placement {source}: layer {layer_key} rank {rank_idx} "
                    f"copies its own primary expert {expert}"
                )
                raise ValueError(msg)
            if expert in seen_on_rank:
                msg = (
                    f"expert placement {source}: layer {layer_key} rank {rank_idx} "
                    f"holds duplicate copy of expert {expert}"
                )
                raise ValueError(msg)
            seen_on_rank.add(expert)
            instance_counts[expert] += 1
            if instance_counts[expert] > max_instances:
                msg = (
                    f"expert placement {source}: layer {layer_key} expert {expert} "
                    f"has {instance_counts[expert]} instances, exceeding limit "
                    f"{max_instances}"
                )
                raise ValueError(msg)


def _parse_layer_ranks(
    source: str,
    layer_key: str,
    raw_ranks: object,
    shards: int,
    slots_per_rank: int,
) -> tuple[tuple[int, ...], ...]:
    """Validate and convert one layer's per-rank expert slot lists.

    Rejects non-sequence containers and boolean entries (which JSON/Python
    otherwise coerce to ``0``/``1``).

    Args:
        source: Placement source path for error messages.
        layer_key: Original layer key string from the JSON object.
        raw_ranks: Raw ``layers[layer_key]`` value.
        shards: Expected number of EP ranks.
        slots_per_rank: Expected slot count per rank (primaries + copies).

    Returns:
        Tuple of per-rank expert ID tuples.

    Raises:
        ValueError: If container shapes or element types are invalid.
    """
    if type(raw_ranks) not in (list, tuple):
        msg = (
            f"expert placement {source}: layer {layer_key} must list {shards} "
            f"ranks of {slots_per_rank} experts each"
        )
        raise ValueError(msg)
    rank_seq = cast("list[object] | tuple[object, ...]", raw_ranks)
    if len(rank_seq) != shards:
        msg = (
            f"expert placement {source}: layer {layer_key} must list {shards} "
            f"ranks of {slots_per_rank} experts each"
        )
        raise ValueError(msg)
    parsed: list[tuple[int, ...]] = []
    for raw_held in rank_seq:
        if type(raw_held) not in (list, tuple):
            msg = (
                f"expert placement {source}: layer {layer_key} must list {shards} "
                f"ranks of {slots_per_rank} experts each"
            )
            raise ValueError(msg)
        held = cast("list[object] | tuple[object, ...]", raw_held)
        if len(held) != slots_per_rank:
            msg = (
                f"expert placement {source}: layer {layer_key} must list {shards} "
                f"ranks of {slots_per_rank} experts each"
            )
            raise ValueError(msg)
        if any(type(expert) is not int for expert in held):
            msg = (
                f"expert placement {source}: layer {layer_key} must contain "
                "integer expert IDs"
            )
            raise ValueError(msg)
        parsed.append(tuple(cast("tuple[int, ...]", tuple(held))))
    return tuple(parsed)


def parse(table: dict, source: str = "<dict>") -> Placement:
    """Validate a placement table with optional trailing copy slots per rank."""
    if type(table) is not dict:
        msg = f"expert placement {source}: root must be a JSON object"
        raise ValueError(msg)
    raw_experts = table["experts"]
    raw_shards = table["shards"]
    if type(raw_experts) is not int or type(raw_shards) is not int:
        msg = (
            f"expert placement {source}: experts and shards must be integers, "
            f"not {raw_experts!r} and {raw_shards!r}"
        )
        raise ValueError(msg)
    experts = raw_experts
    shards = raw_shards
    if experts <= 0 or shards <= 0:
        raise ValueError(
            f"expert placement {source}: experts and shards must be positive, "
            f"not {experts} and {shards}"
        )
    if experts % shards:
        raise ValueError(
            f"expert placement {source}: {experts} experts do not divide over "
            f"{shards} ranks"
        )
    per_rank = experts // shards
    copies = table.get("copies_per_rank", 0)
    if type(copies) is not int or copies < 0:
        msg = (
            f"expert placement {source}: copies_per_rank must be a non-negative "
            f"integer, not {copies!r}"
        )
        raise ValueError(msg)
    raw_layers = table["layers"]
    if type(raw_layers) is not dict:
        msg = f"expert placement {source}: layers must be a JSON object"
        raise ValueError(msg)
    slots_per_rank = per_rank + copies
    layers: dict[int, tuple[tuple[int, ...], ...]] = {}
    for key, raw_ranks in raw_layers.items():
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
        ranks = _parse_layer_ranks(source, str(key), raw_ranks, shards, slots_per_rank)
        if sorted(e for held in ranks for e in held[:per_rank]) != list(range(experts)):
            raise ValueError(
                f"expert placement {source}: layer {key} must hold each of the "
                f"{experts} experts exactly once"
            )
        if copies > 0:
            _check_copies(source, str(key), ranks, experts, per_rank)
        layers[layer] = ranks
    return Placement(
        experts=experts,
        shards=shards,
        layers=layers,
        copies_per_rank=copies,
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


def clear_cache() -> None:
    """Forget every table read so far, for a caller that rewrites one, and
    every model's placement state."""
    _load.cache_clear()
    reset_model_state()


def current() -> Placement | None:
    """The process's placement, or None when TPU_EXPERT_PLACEMENT is unset."""
    value = envs.TPU_EXPERT_PLACEMENT
    return _load(value) if value else None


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


class _NamedLayer(Protocol):
    """Minimal protocol for a MoE layer exposing ``layer_name``."""

    layer_name: str


class _CopyMapManager(Protocol):
    """Minimal protocol for vLLM's ``ExpertMapManager`` during copy sizing."""

    use_ep: bool
    ep_size: int
    ep_rank: int
    global_num_experts: int
    num_fused_shared_experts: int
    expert_map: torch.Tensor | None


class _ReplicaParallelConfig(Protocol):
    """Minimal protocol for a MoE layer's parallel config."""

    use_ep: bool
    tp_size: int


class _ReplicaMoEConfig(Protocol):
    """Minimal protocol for a MoE layer's ``FusedMoEConfig``."""

    is_sequence_parallel: bool
    pcp_size: int
    has_bias: bool
    experts_per_token: int
    moe_parallel_config: _ReplicaParallelConfig


class _ReplicaQuantMethod(Protocol):
    """Minimal protocol for a MoE quant method."""

    supports_expert_replicas: bool
    allow_fused_ep: bool
    min_replica_requant_block_size: int | None


class _ReplicaLayer(Protocol):
    """Minimal protocol for a MoE layer validated for copy slots."""

    moe_config: _ReplicaMoEConfig
    quant_method: _ReplicaQuantMethod | None


class _ReplicaRunner(Protocol):
    """Minimal protocol for a MoE runner validated for copy slots."""

    routed_experts: _ReplicaLayer


def applied_layer_placement(layer: _NamedLayer) -> tuple[Placement, int, int] | None:
    """Return ``(placement, layer_idx, ep_rank)`` when ``apply`` placed ``layer``.

    Args:
        layer: RoutedExperts module inspected after ``apply`` ran.

    Returns:
        Tuple ``(placement, layer_idx, ep_rank)`` if ``layer`` is placed,
        otherwise ``None``.
    """
    if not _APPLIED_LAYERS:
        return None
    placement = current()
    if placement is None:
        return None
    idx = layer_index(str(layer.layer_name))
    if idx is None or idx not in _APPLIED_LAYERS:
        return None
    if placement.ranks(idx) is None:
        return None
    return placement, idx, _APPLIED_LAYERS[idx]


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


def _unsupported_routing(runner) -> str | None:
    """Why renumbering this layer's experts would change its routing, if it
    would: the router must take its logits from a gate the runner holds and
    choose among single experts, not contiguous groups of them."""
    layer = runner.routed_experts
    if runner.gate is None:
        return "computes its router logits outside the MoE layer"
    if layer.use_grouped_topk and (layer.num_expert_group or 1) > 1:
        return "selects its experts in groups of contiguous expert ids"
    if layer.custom_routing_function is not None:
        return "routes with a custom routing function"
    return None


def require_ragged_a2a_for_copies(name: str, copies_per_rank: int) -> None:
    """Fail closed when copy slots are configured without ``TPU_MOE_RAGGED_A2A=1``."""
    if copies_per_rank > 0 and not envs.TPU_MOE_RAGGED_A2A:
        msg = (
            f"expert placement: {name} configures {copies_per_rank} "
            "copy slot(s) per rank, which requires TPU_MOE_RAGGED_A2A=1"
        )
        raise ValueError(msg)


def _validate_replica_quant_method(layer: _ReplicaLayer, name: str) -> None:
    """Reject layers whose quant method does not serve Ragged A2A copy slots.

    Args:
        layer: RoutedExperts layer being placed.
        name: Layer prefix for error messages.

    Raises:
        ValueError: If ``layer`` lacks a replica-capable quant method,
            disables fused EP kernels, or violates its minimum weight block size.
    """
    quant_method = layer.quant_method
    if quant_method is None:
        msg = (
            f"expert placement: {name} has no quant_method; copy slots require "
            "a replica-capable Ragged A2A quant method"
        )
        raise ValueError(msg)
    # Deferred: nvfp4 imports expert_placement at module top (cycle).
    nvfp4_mod = importlib.import_module(
        "vllm_torchtpu.layers.adapter.quantization.nvfp4"
    )
    is_supported = isinstance(quant_method, nvfp4_mod.VllmNvfp4MoEMethod) and bool(
        quant_method.supports_expert_replicas
    )
    if not is_supported:
        msg = (
            f"expert placement: {name} quant method "
            f"{type(quant_method).__name__} does not support Ragged A2A copy slots"
        )
        raise ValueError(msg)
    if not quant_method.allow_fused_ep:
        msg = (
            f"expert placement: {name} quant method disables fused EP "
            "(allow_fused_ep=False), so copy slots cannot be served"
        )
        raise ValueError(msg)
    min_requant_block = quant_method.min_replica_requant_block_size
    requant_block = envs.MOE_REQUANTIZE_BLOCK_SIZE
    if min_requant_block is not None and (
        requant_block is None or int(requant_block) < int(min_requant_block)
    ):
        msg = (
            f"expert placement: {name} quant method "
            f"{type(quant_method).__name__} requires "
            f"MOE_REQUANTIZE_BLOCK_SIZE >= {int(min_requant_block)} "
            f"for copy slots (got {requant_block!r})"
        )
        raise ValueError(msg)


def _validate_replica_runtime_env(name: str, placement: Placement) -> None:
    """Verify copy-slot-specific flags and packed physical slot bounds."""
    require_ragged_a2a_for_copies(name, placement.copies_per_rank)
    if envs.MOE_FUSED_EP_KERNEL_IMPL is not None:
        msg = (
            f"expert placement: {name} copy slots conflict with "
            f"MOE_FUSED_EP_KERNEL_IMPL={envs.MOE_FUSED_EP_KERNEL_IMPL!r}"
        )
        raise ValueError(msg)
    if envs.USE_MOE_FUSED_EP_KERNEL:
        msg = (
            f"expert placement: {name} copy slots conflict with "
            "USE_MOE_FUSED_EP_KERNEL=1"
        )
        raise ValueError(msg)
    # Deferred: ragged_a2a_moe imports expert_placement at module top (cycle).
    ragged_mod = importlib.import_module("vllm_torchtpu.layers.adapter.ragged_a2a_moe")
    ragged_mod.check_ragged_a2a_pipelined_conflict()
    # Deferred: core.ragged_a2a imports JAX/Pallas kernels at module top.
    core_ragged = importlib.import_module("vllm_torchtpu.layers.core.ragged_a2a")
    total_slots = placement.shards * placement.slots_per_rank
    if not core_ragged.packed_slots_fit(total_slots):
        msg = (
            f"expert placement: {name} physical slot count {total_slots} exceeds "
            f"packed Ragged A2A route limit {core_ragged.MAX_PACKED_SLOTS}"
        )
        raise ValueError(msg)


def _validate_replica_layer(
    runner: _ReplicaRunner, name: str, placement: Placement
) -> None:
    """Fail closed when copy slots target a layer that cannot arm Ragged A2A.

    Args:
        runner: MoE runner being initialized by ``apply``.
        name: Layer prefix for error messages.
        placement: Active validated placement with ``copies_per_rank > 0``.

    Raises:
        NotImplementedError: If pipelined chunked collectives are enabled.
        ValueError: If ``TPU_MOE_RAGGED_A2A`` is off or any Ragged A2A invariant fails.
    """
    _validate_replica_runtime_env(name, placement)
    layer = runner.routed_experts
    _validate_replica_quant_method(layer, name)
    # Deferred: keep module import free of vllm.config and parity helpers.
    vllm_config_mod = importlib.import_module("vllm.config")
    parity_mod = importlib.import_module("vllm_torchtpu.moe_reference_parity")
    topk_weights_float32 = bool(
        parity_mod.get_moe_reference_parity(
            vllm_config_mod.get_current_vllm_config_or_none()
        ).topk_weights_float32
    )
    # Deferred: ragged_a2a_moe imports expert_placement at module top (cycle).
    ragged_mod = importlib.import_module("vllm_torchtpu.layers.adapter.ragged_a2a_moe")
    admission = ragged_mod.admission_from_layer(
        layer,
        has_bias=bool(layer.moe_config.has_bias),
        topk_weights_float32=topk_weights_float32,
        allow_fused_ep=True,
    )
    reason = ragged_mod.ragged_a2a_refusal_reason(layer, admission)
    if reason is not None:
        msg = (
            f"expert placement: {name} cannot arm Ragged A2A for copy slots ({reason})"
        )
        raise ValueError(msg)


def _warm_target_layers() -> None:
    """Cache target depth on the main thread when a model config is active."""
    # Deferred: keep module import free of vllm.config.
    vllm_config_mod = importlib.import_module("vllm.config")
    cfg = vllm_config_mod.get_current_vllm_config_or_none()
    if cfg is not None and cfg.model_config is not None:
        _target_layers()


def _write_expert_map(
    manager: _CopyMapManager,
    num_experts: int,
    held: tuple[int, ...],
    *,
    update_local_count: bool = False,
) -> None:
    """Build a host expert map for ``held`` and assign it onto ``manager``."""
    # Built on the host: the runner is built under the target device, where
    # the scatter would run on the chip and cost a host sync per layer.
    expert_map = torch.full((num_experts,), -1, dtype=torch.int32, device="cpu")
    expert_map[list(held)] = torch.arange(len(held), dtype=torch.int32, device="cpu")
    # A single shard leaves no expert map to take the device from.
    existing = manager.expert_map
    device = existing.device if existing is not None else torch.get_default_device()
    device_map = expert_map.to(device)
    setattr(manager, _EXPERT_MAP_ATTR, device_map)
    if update_local_count:
        setattr(manager, _LOCAL_EXPERTS_ATTR, len(held))
    sync_host_expert_map_cache(manager, device_map, expert_map)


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
    unsupported = _unsupported_routing(runner)
    if unsupported is not None:
        raise ValueError(
            f"expert placement: {name} {unsupported}, so renumbering its "
            "experts would change which ones its tokens select"
        )
    if placement.copies_per_rank > 0:
        _validate_replica_layer(runner, name, placement)
    _warm_target_layers()  # cached under the model config, for the loader's threads
    rank = manager.ep_rank
    held = ranks[rank]
    if len(held) != manager.local_num_experts:
        # A permutation keeps every rank's expert count, so only the map moves;
        # copy slots add to it, which install_copy_slot_hook sizes before load.
        raise ValueError(
            f"expert placement: {name} holds {manager.local_num_experts} "
            f"experts on rank {rank}, the placement {len(held)}"
        )
    _write_expert_map(manager, placement.experts, held)
    layer.update_expert_map_info()
    setattr(layer, EXPERT_ORDER_ATTR, placement.primary_order(layer_idx))
    _APPLIED_LAYERS[layer_idx] = rank
    logger.info_once(
        "Expert placement %s applied: rank %d of %d, %d placed layers",
        envs.TPU_EXPERT_PLACEMENT,
        rank,
        placement.shards,
        len(placement.layers),
    )
    return True


def _size_copy_slots(manager: _CopyMapManager, prefix: str) -> None:
    """Size a placed layer's local slot count and expert map before weight alloc.

    Args:
        manager: ``ExpertMapManager`` whose maps were just computed by vLLM.
        prefix: Layer prefix captured from ``FusedMoEFactory``.

    Raises:
        ValueError: If the active placement table's mesh disagrees with
            ``manager`` or ``manager`` fuses shared experts into its map.
    """
    if not envs.TPU_MOE_RAGGED_A2A:
        return
    placement = current()
    if (
        placement is None
        or not placement.copies_per_rank
        or not prefix
        or not manager.use_ep
    ):
        return
    ranks = placed_ranks(prefix)
    if ranks is None:
        return
    if (
        manager.ep_size != placement.shards
        or manager.global_num_experts != placement.experts
    ):
        msg = (
            f"expert placement {envs.TPU_EXPERT_PLACEMENT} is for "
            f"{placement.shards} ranks x {placement.experts} experts; {prefix} "
            f"has {manager.ep_size} x {manager.global_num_experts}"
        )
        raise ValueError(msg)
    if int(manager.num_fused_shared_experts) > 0:
        msg = (
            f"expert placement: {prefix} fuses shared experts into its expert "
            "map, which copy slots do not support"
        )
        raise ValueError(msg)
    held = ranks[manager.ep_rank]
    _write_expert_map(manager, placement.experts, held, update_local_count=True)


def _rebind_factory_aliases(original_factory: object, wrapped_factory: object) -> None:
    """Rebind module-level ``FusedMoEFactory`` aliases to ``wrapped_factory``."""
    for module in list(sys.modules.values()):
        if (
            isinstance(module, types.ModuleType)
            and vars(module).get(_FACTORY_NAME) is original_factory
        ):
            setattr(module, _FACTORY_NAME, wrapped_factory)


def refresh_copy_slot_hook() -> None:
    """Rebind late-imported ``FusedMoEFactory`` references to the active hook."""
    # Deferred: patch-registry callbacks load vLLM layers only when active.
    fused_layer = importlib.import_module("vllm.model_executor.layers.fused_moe.layer")
    wrapped_factory = getattr(fused_layer, _FACTORY_NAME, None)
    original_factory = getattr(wrapped_factory, _COPY_SLOT_ORIG_FACTORY_ATTR, None)
    if wrapped_factory is None or original_factory is None:
        return
    fused_pkg = importlib.import_module("vllm.model_executor.layers.fused_moe")
    if getattr(fused_pkg, _FACTORY_NAME, None) is original_factory:
        setattr(fused_pkg, _FACTORY_NAME, wrapped_factory)
    _rebind_factory_aliases(original_factory, wrapped_factory)


def install_copy_slot_hook() -> Literal[False] | None:
    """Install the idempotent factory hook allocating trailing copy slots.

    Returns ``False`` when ``TPU_EXPERT_PLACEMENT`` or ``TPU_MOE_RAGGED_A2A``
    is unset so ``patch_registry`` retries at ``worker_init`` after Ray env
    sync, and ``None`` once the hook is active. Defers reading the placement
    table until ``_size_copy_slots`` runs so platform activation performs no
    file or GCS I/O, and always refreshes ``sys.modules`` factory aliases.

    Returns:
        ``None`` once the copy-slot hook is active, or ``False`` to retry later.
    """
    if not (envs.TPU_EXPERT_PLACEMENT and envs.TPU_MOE_RAGGED_A2A):
        return False
    # Deferred: patch-registry callbacks load vLLM layers only when active.
    fused_pkg = importlib.import_module("vllm.model_executor.layers.fused_moe")
    emm = importlib.import_module(
        "vllm.model_executor.layers.fused_moe.expert_map_manager"
    )
    fused_layer = importlib.import_module("vllm.model_executor.layers.fused_moe.layer")

    original_calc = getattr(emm.ExpertMapManager, _CALC_MAPS_NAME)
    if not bool(getattr(original_calc, _COPY_SLOT_HOOK_ATTR, False)):
        original_factory = fused_layer.FusedMoEFactory
        signature = inspect.signature(original_factory)

        @functools.wraps(original_factory)
        def wrapped_factory(*args: object, **kwargs: object) -> object:
            """Capture the layer prefix while ``FusedMoEFactory`` builds the layer."""
            bound = signature.bind_partial(*args, **kwargs)
            prev_prefix = _FACTORY_STATE.prefix
            _FACTORY_STATE.prefix = str(bound.arguments.get("prefix", "") or "")
            try:
                return original_factory(*args, **kwargs)
            finally:
                _FACTORY_STATE.prefix = prev_prefix

        @functools.wraps(original_calc)
        def wrapped_calculate_expert_maps(self: _CopyMapManager) -> None:
            """Run upstream map calculation, then extend placed copy slots."""
            original_calc(self)
            _size_copy_slots(self, _FACTORY_STATE.prefix)

        setattr(wrapped_factory, _COPY_SLOT_ORIG_FACTORY_ATTR, original_factory)
        setattr(wrapped_calculate_expert_maps, _COPY_SLOT_HOOK_ATTR, True)
        setattr(fused_layer, _FACTORY_NAME, wrapped_factory)
        setattr(fused_pkg, _FACTORY_NAME, wrapped_factory)
        setattr(emm.ExpertMapManager, _CALC_MAPS_NAME, wrapped_calculate_expert_maps)
        logger.info(
            "Installed expert placement copy-slot hook for %s.",
            envs.TPU_EXPERT_PLACEMENT,
        )
    refresh_copy_slot_hook()
    return None


@functools.cache
def _target_layers() -> int:
    from vllm.config import get_current_vllm_config

    # hf_text_config: a multimodal config (Qwen3.5-MoE, for example) keeps
    # num_hidden_layers on its text config.
    model_config = get_current_vllm_config().model_config
    return model_config.hf_text_config.num_hidden_layers


def expert_order(layer) -> tuple[int, ...] | None:
    """A placed layer's slot order (entry s: the expert in slot s), or None."""
    return getattr(layer, EXPERT_ORDER_ATTR, None)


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
    missing = sorted(set(_APPLIED_LAYERS) - _PERMUTED_LAYERS)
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
