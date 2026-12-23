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
"""Sharding and staging helpers for installing converted RL weights.

This module has zero top-level JAX imports (``resolve_sharding_coords`` lazily
imports ``vllm_torchtpu.utils`` when called) and owns manifest sharding
extraction, ``stripes`` vs. worker coordinate checks, contiguous rank slicing,
exact parameter key/shape/dtype validation, and canonical tied-key consistency
checks so ``TPUWorker`` stays thin.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import torch

from vllm_torchtpu.weight_sync.weight_conversion import (
    TMP_KEY_PREFIX,
    validate_manifest,
)

__all__ = [
    "EXPERT_ORDER_ATTR",
    "PlacedParamSpec",
    "ShardingCoords",
    "collect_placed_param_specs",
    "extract_sharding_map",
    "install_converted_weights",
    "resolve_sharding_coords",
    "slice_tensor_for_shard",
    "stage_converted_weights",
    "validate_stripes",
]

# Mirrored from layers/adapter/expert_placement.py and linear_common.py to keep
# weight_sync free of top-level JAX / torch_tpu imports.
EXPERT_ORDER_ATTR = "_tpu_expert_order"
_WEIGHT_FLIPPED_ATTR = "_tpu_weight_flipped"


@dataclass(frozen=True)
class PlacedParamSpec:
    """Expert-placement metadata for a parameter on a placed MoE layer.

    Attributes:
        kind: ``"router"`` for replicated router tensors (``gate.weight``,
            ``gate.bias``, ``e_score_correction_bias``) or ``"expert"`` for
            parameters owned by a placed ``RoutedExperts`` module.
        order: Physical slot order (entry ``s`` is the logical checkpoint
            expert id that sits in physical slot ``s``).
        expert_dim: Axis indexed by expert id (0 for standard tensors, 1 for
            PWAL-flipped ``gate.weight``).
    """

    kind: str
    order: tuple[int, ...]
    expert_dim: int = 0


def collect_placed_param_specs(
    model: torch.nn.Module,
) -> dict[str, PlacedParamSpec]:
    """Discover parameters belonging to MoE layers placed by ``TPU_EXPERT_PLACEMENT``.

    Returns ``{param_name: PlacedParamSpec}`` for every router tensor
    (``gate.weight``, ``gate.bias``, ``e_score_correction_bias``) and every
    direct parameter of a placed ``RoutedExperts`` module (``w13_weight``,
    ``w2_weight``, and any quantized expert scale parameters).
    """
    names_by_param_id: dict[int, list[str]] = {}
    for pname, param in model.named_parameters(remove_duplicate=False):
        names_by_param_id.setdefault(id(param), []).append(pname)

    specs: dict[str, PlacedParamSpec] = {}
    seen_routed_ids: set[int] = set()

    def _register_routed(routed: torch.nn.Module, gate: torch.nn.Module | None) -> None:
        raw_order = getattr(routed, EXPERT_ORDER_ATTR, None)
        if raw_order is None or id(routed) in seen_routed_ids:
            return
        seen_routed_ids.add(id(routed))
        order = tuple(int(e) for e in raw_order)
        num_experts = len(order)

        router_ids: set[int] = set()
        if gate is not None:
            gate_w = getattr(gate, "weight", None)
            if isinstance(gate_w, torch.nn.Parameter):
                dim = 1 if bool(getattr(gate, _WEIGHT_FLIPPED_ATTR, False)) else 0
                if gate_w.ndim <= dim or gate_w.shape[dim] != num_experts:
                    raise ValueError(
                        f"Placed router gate.weight shape {tuple(gate_w.shape)} "
                        f"does not match {num_experts} experts on axis {dim}."
                    )
                router_ids.add(id(gate_w))
                for pname in names_by_param_id.get(id(gate_w), ()):
                    specs[pname] = PlacedParamSpec("router", order, dim)
            gate_b = getattr(gate, "bias", None)
            if isinstance(gate_b, torch.nn.Parameter):
                if gate_b.ndim < 1 or gate_b.shape[0] != num_experts:
                    raise ValueError(
                        f"Placed router gate.bias shape {tuple(gate_b.shape)} "
                        f"does not match {num_experts} experts."
                    )
                router_ids.add(id(gate_b))
                for pname in names_by_param_id.get(id(gate_b), ()):
                    specs[pname] = PlacedParamSpec("router", order, 0)

        e_bias = getattr(routed, "e_score_correction_bias", None)
        if isinstance(e_bias, torch.nn.Parameter) and id(e_bias) not in router_ids:
            if e_bias.ndim < 1 or e_bias.shape[0] != num_experts:
                raise ValueError(
                    "Placed router e_score_correction_bias shape "
                    f"{tuple(e_bias.shape)} does not match {num_experts} experts."
                )
            router_ids.add(id(e_bias))
            for pname in names_by_param_id.get(id(e_bias), ()):
                specs[pname] = PlacedParamSpec("router", order, 0)

        for _, param in routed.named_parameters(recurse=False):
            if id(param) in router_ids:
                continue
            for pname in names_by_param_id.get(id(param), ()):
                specs[pname] = PlacedParamSpec("expert", order, 0)

    # First pass: MoE runners holding both `routed_experts` and `gate`.
    for module in model.modules():
        routed = getattr(module, "routed_experts", None)
        if isinstance(routed, torch.nn.Module):
            _register_routed(routed, getattr(module, "gate", None))

    # Second pass: standalone placed RoutedExperts modules (e.g. unit tests).
    for module in model.modules():
        if getattr(module, EXPERT_ORDER_ATTR, None) is not None:
            _register_routed(module, None)

    return specs


@dataclass(frozen=True)
class ShardingCoords:
    """Local ``(rank, world_size)`` coordinates for ``tp/dp/ep/moe_tp``."""

    tp_rank: int = 0
    tp_size: int = 1
    dp_rank: int = 0
    dp_size: int = 1
    ep_rank: int = 0
    ep_size: int = 1
    moe_tp_rank: int = 0
    moe_tp_size: int = 1

    def as_axis_map(self) -> dict[str, tuple[int, int]]:
        return {
            "tp": (self.tp_rank, self.tp_size),
            "ep": (self.ep_rank, self.ep_size),
            "moe_tp": (self.moe_tp_rank, self.moe_tp_size),
        }


def resolve_sharding_coords(
    *,
    parallel_config: Any,
    tp_rank: int,
    tp_size: int,
    dp_rank: int = 0,
    dp_size: int = 1,
    ep_group: Any = None,
) -> ShardingCoords:
    """Single source of truth for worker ``ShardingCoords`` (lazy utils import)."""
    from vllm_torchtpu.utils import ep_rank as compute_ep_rank
    from vllm_torchtpu.utils import get_dp_size

    eff_dp_size = max(int(dp_size), int(get_dp_size(parallel_config)))
    eff_dp_rank = 0 if eff_dp_size <= 1 else int(dp_rank)
    if parallel_config.enable_expert_parallel:
        if ep_group is None:
            raise ValueError("ep_group is required when enable_expert_parallel is True")
        ep_size = int(ep_group.world_size)
        ep_rank = int(ep_group.rank_in_group)
        moe_tp_size = max(1, (eff_dp_size * int(tp_size)) // ep_size)
        global_rank = compute_ep_rank(
            dp_rank=eff_dp_rank, tp_rank=int(tp_rank), tp_size=int(tp_size)
        )
        moe_tp_rank = global_rank % moe_tp_size
    else:
        ep_size, ep_rank = 1, 0
        moe_tp_size, moe_tp_rank = int(tp_size), int(tp_rank)
    return ShardingCoords(
        tp_rank=int(tp_rank),
        tp_size=int(tp_size),
        dp_rank=eff_dp_rank,
        dp_size=eff_dp_size,
        ep_rank=ep_rank,
        ep_size=ep_size,
        moe_tp_rank=moe_tp_rank,
        moe_tp_size=moe_tp_size,
    )


def extract_sharding_map(
    manifest: Mapping[str, Any],
) -> dict[str, list[str | None] | None]:
    """Extract ``target_key -> sharding`` from a validated manifest dict.

    Propagates sharding specs from primary keys to tied alias keys declared in
    ``manifest["tied_keys"]`` when the alias has no explicit rule of its own.
    """
    sharding_by_key: dict[str, list[str | None] | None] = {}
    for rule in manifest["rules"]:
        rule_sharding = rule.get("sharding")
        for target_key in rule["target_keys"]:
            if target_key.startswith(TMP_KEY_PREFIX):
                continue
            sharding_by_key[target_key] = rule_sharding

    for pair in manifest.get("tied_keys") or []:
        src_key, dst_key = pair[0], pair[1]
        if dst_key not in sharding_by_key and src_key in sharding_by_key:
            sharding_by_key[dst_key] = sharding_by_key[src_key]

    return sharding_by_key


def slice_tensor_for_shard(
    name: str,
    tensor: torch.Tensor,
    sharding: list[str | None] | None,
    coords: ShardingCoords | Mapping[str, tuple[int, int]],
) -> torch.Tensor:
    """Slice a global converted tensor contiguously down to a worker's shard."""
    axis_map = coords.as_axis_map() if isinstance(coords, ShardingCoords) else coords
    effective_sharding = [None] * tensor.ndim if sharding is None else list(sharding)
    if len(effective_sharding) != tensor.ndim:
        raise ValueError(
            f"Sharding rank mismatch for parameter {name!r}: "
            f"sharding={effective_sharding!r} vs tensor ndim={tensor.ndim}"
        )

    result = tensor
    for dim, axis_name in enumerate(effective_sharding):
        if axis_name is None:
            continue
        if axis_name not in axis_map:
            raise ValueError(
                f"Unsupported sharding axis {axis_name!r} for parameter {name!r}"
            )
        rank, world_size = axis_map[axis_name]
        if world_size < 1 or not (0 <= rank < world_size):
            raise ValueError(
                f"Invalid {axis_name} sharding coordinates for parameter "
                f"{name!r}: rank={rank}, world_size={world_size}"
            )
        if world_size == 1:
            continue

        dim_size = result.shape[dim]
        if dim_size % world_size != 0:
            raise ValueError(
                f"Parameter {name!r} dim {dim} size {dim_size} is not "
                f"divisible by {axis_name} world_size={world_size}"
            )
        shard_size = dim_size // world_size
        result = result.narrow(dim, rank * shard_size, shard_size)

    return result


def _validate_shard_matches_param(
    key: str,
    param: torch.nn.Parameter,
    shard: torch.Tensor,
    global_tensor: torch.Tensor,
    sharding: list[str | None] | None,
) -> None:
    if tuple(shard.shape) != tuple(param.shape):
        raise ValueError(
            f"Shape mismatch for parameter {key!r}: "
            f"expected {tuple(param.shape)}, got {tuple(shard.shape)} "
            f"(global {tuple(global_tensor.shape)}, sharding={sharding!r})"
        )
    if shard.dtype != param.dtype:
        raise ValueError(
            f"Dtype mismatch for parameter {key!r}: "
            f"expected {param.dtype}, got {shard.dtype}"
        )


def validate_stripes(
    manifest: Mapping[str, Any],
    coords: ShardingCoords | Mapping[str, tuple[int, int]],
) -> None:
    """Fail fast when declared manifest ``stripes`` disagree with ``coords``."""
    stripes = manifest.get("stripes") or {}
    axis_map = coords.as_axis_map() if isinstance(coords, ShardingCoords) else coords
    for axis_name in ("tp", "ep", "moe_tp"):
        stripe_key = f"{axis_name}_size"
        if stripe_key not in stripes or axis_name not in axis_map:
            continue
        declared = int(stripes[stripe_key])
        _, actual = axis_map[axis_name]
        if declared != int(actual):
            raise ValueError(
                f"Manifest stripe {stripe_key}={declared} does not match "
                f"worker {axis_name} world_size={actual}"
            )


def stage_converted_weights(
    model: torch.nn.Module,
    converted_weights: Mapping[str, torch.Tensor],
    manifest_json: str,
    coords: ShardingCoords | Mapping[str, tuple[int, int]],
) -> list[tuple[torch.nn.Parameter, torch.Tensor]]:
    """Validate and slice all converted tensors before any in-place mutation.

    Iterates in canonical ``model.named_parameters(remove_duplicate=True)``
    order so every unique parameter is staged deterministically from its
    primary key. Any additional tied-parameter alias present in
    ``converted_weights`` is sliced, validated for shape/dtype, and verified to
    equal the primary parameter's shard (raising ``ValueError`` on mismatch).
    """
    manifest = validate_manifest(manifest_json)
    validate_stripes(manifest, coords)
    sharding_by_key = extract_sharding_map(manifest)

    unique_params = dict(model.named_parameters(remove_duplicate=True))
    all_params = dict(model.named_parameters(remove_duplicate=False))

    provided_keys = set(converted_weights.keys())
    missing_keys = sorted(set(unique_params.keys()) - provided_keys)
    unexpected_keys = sorted(provided_keys - set(all_params.keys()))
    if missing_keys or unexpected_keys:
        details: list[str] = []
        if missing_keys:
            details.append(f"missing={missing_keys}")
        if unexpected_keys:
            details.append(f"unexpected={unexpected_keys}")
        raise ValueError(
            "Converted weights keys do not match live model parameters: "
            + ", ".join(details)
        )

    placed_specs = collect_placed_param_specs(model)
    axis_map = coords.as_axis_map() if isinstance(coords, ShardingCoords) else coords

    def _slice_and_validate(key: str, param: torch.nn.Parameter) -> torch.Tensor:
        if key not in sharding_by_key:
            raise ValueError(
                f"Parameter {key!r} is missing a rule/sharding entry in manifest"
            )
        tensor = converted_weights[key]
        sharding = sharding_by_key[key]
        placed = placed_specs.get(key)
        if placed is None:
            shard = slice_tensor_for_shard(key, tensor, sharding, coords)
        elif placed.kind == "router":
            shard = slice_tensor_for_shard(key, tensor, sharding, coords)
            idx = torch.tensor(placed.order, dtype=torch.long, device=shard.device)
            shard = shard.index_select(placed.expert_dim, idx)
        else:
            eff_sharding = [None] * tensor.ndim if sharding is None else list(sharding)
            if eff_sharding and eff_sharding[0] == "ep":
                ep_rank, ep_size = axis_map["ep"]
                if ep_size < 1 or not (0 <= ep_rank < ep_size):
                    raise ValueError(
                        f"Invalid ep sharding coordinates for parameter {key!r}: "
                        f"rank={ep_rank}, world_size={ep_size}"
                    )
                if tensor.shape[0] % ep_size != 0:
                    raise ValueError(
                        f"Parameter {key!r} dim 0 size {tensor.shape[0]} is not "
                        f"divisible by ep world_size={ep_size}"
                    )
                local_e = tensor.shape[0] // ep_size
                held = placed.order[ep_rank * local_e : (ep_rank + 1) * local_e]
                idx = torch.tensor(held, dtype=torch.long, device=tensor.device)
                eff_sharding[0] = None
                shard = slice_tensor_for_shard(
                    key, tensor.index_select(0, idx), eff_sharding, coords
                )
            else:
                idx = torch.tensor(placed.order, dtype=torch.long, device=tensor.device)
                shard = slice_tensor_for_shard(
                    key, tensor.index_select(0, idx), sharding, coords
                )
        _validate_shard_matches_param(key, param, shard, tensor, sharding)
        return shard

    staged: list[tuple[torch.nn.Parameter, torch.Tensor]] = []
    primary_by_param_id: dict[int, tuple[str, torch.Tensor]] = {}

    for key, param in unique_params.items():
        shard = _slice_and_validate(key, param)
        primary_by_param_id[id(param)] = (key, shard)
        staged.append((param, shard))

    for alias_key in sorted(provided_keys - set(unique_params.keys())):
        param = all_params[alias_key]
        alias_shard = _slice_and_validate(alias_key, param)
        primary_key, primary_shard = primary_by_param_id[id(param)]
        if not torch.equal(alias_shard, primary_shard):
            raise ValueError(
                f"Tied parameter alias {alias_key!r} does not match primary "
                f"parameter {primary_key!r}"
            )

    return staged


def install_converted_weights(
    model: torch.nn.Module,
    converted_weights: Mapping[str, torch.Tensor] | str | os.PathLike[str],
    manifest_json: str,
    coords: ShardingCoords | Mapping[str, tuple[int, int]],
) -> None:
    """Validate, slice, and copy converted CPU weights into live parameters.

    Accepts either an in-memory ``Mapping[str, torch.Tensor]`` or a path to a
    ``.safetensors`` file on disk (loaded on CPU). Copies each shard in place
    without re-running ``load_weights()`` or ``process_weights_after_loading()``
    and synchronizes each TPU parameter inside the loop so HBM does not hold a
    second full copy of the model weights.
    """
    if isinstance(converted_weights, (str, os.PathLike)):
        from safetensors.torch import load_file  # pyrefly: ignore[missing-import]

        weights: Mapping[str, torch.Tensor] = load_file(
            os.fspath(converted_weights), device="cpu"
        )
    else:
        weights = converted_weights

    staged = stage_converted_weights(model, weights, manifest_json, coords)
    if not staged:
        return

    sync_fn = None
    with torch.no_grad():
        for param, shard in staged:
            param.data.copy_(shard.contiguous())
            if param.data.device.type == "tpu":
                if sync_fn is None:
                    from vllm_torchtpu.utils import synchronize_tensors

                    sync_fn = synchronize_tensors
                sync_fn([param.data], wait=True)
