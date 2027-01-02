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
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import torch

from vllm_torchtpu.additional_config_flags import FOLD_GEMMA_RMSNORM_WEIGHT_KEY
from vllm_torchtpu.weight_sync.weight_conversion import (
    TMP_KEY_PREFIX,
    validate_manifest,
)

__all__ = [
    "ShardingCoords",
    "extract_sharding_map",
    "install_converted_weights",
    "reject_pre_folded_norms",
    "resolve_sharding_coords",
    "slice_tensor_for_shard",
    "stage_converted_weights",
    "validate_stripes",
]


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


def reject_pre_folded_norms(model: torch.nn.Module) -> None:
    """Fail closed before weight sync if any TpuGemmaRMSNorm is pre-folded."""
    if "vllm_torchtpu.layers.adapter.layernorm" not in sys.modules:
        return
    from vllm_torchtpu.layers.adapter.layernorm import TpuGemmaRMSNorm

    for mod_name, mod in model.named_modules():
        if isinstance(mod, TpuGemmaRMSNorm) and mod._fold_weight:
            raise NotImplementedError(
                f"{mod_name or '<root>'!r}: weight_sync cannot update "
                "pre-folded TpuGemmaRMSNorm weights in place; unset "
                f"additional_config[{FOLD_GEMMA_RMSNORM_WEIGHT_KEY!r}]."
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
    reject_pre_folded_norms(model)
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

    def _slice_and_validate(key: str, param: torch.nn.Parameter) -> torch.Tensor:
        if key not in sharding_by_key:
            raise ValueError(
                f"Parameter {key!r} is missing a rule/sharding entry in manifest"
            )
        tensor = converted_weights[key]
        shard = slice_tensor_for_shard(key, tensor, sharding_by_key[key], coords)
        _validate_shard_matches_param(key, param, shard, tensor, sharding_by_key[key])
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
    reject_pre_folded_norms(model)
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
