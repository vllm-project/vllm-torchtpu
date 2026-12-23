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
"""Raiden (`tpu_sync`) in-place RL weight synchronization for `TPUWorker`.

Derives per-parameter shard layouts directly from the declarative
``weight_mapping`` manifest (``manifest_generator.generate_manifest_dict``),
reusing ``extract_sharding_map`` and ``validate_stripes`` from
``weight_installer.py``, binds live post-load PyTorch TPU ``nn.Parameter``
buffers to ``tpu_sync.api.torch.weight_synchronizer.WeightSynchronizer``,
publishes ``WorkUnitMetadata`` with NUMA-local NIC striping, and integrates
with vLLM's ``WeightTransferEngine`` lifecycle via
:class:`RaidenWeightTransferEngine`.
"""

from __future__ import annotations

import math
import numbers
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch
from vllm.distributed.weight_transfer.base import (
    WeightTransferEngine,
    WeightTransferInitInfo,
    WeightTransferUpdateInfo,
)
from vllm.utils.network_utils import get_ip

from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.weight_sync.manifest_generator import (
    ALLOWED_SYNC_DTYPES,
    generate_manifest_dict,
)
from vllm_torchtpu.weight_sync.weight_conversion import (
    TMP_KEY_PREFIX,
    validate_manifest,
)
from vllm_torchtpu.weight_sync.weight_installer import (
    PlacedParamSpec,
    ShardingCoords,
    collect_placed_param_specs,
    extract_sharding_map,
    validate_stripes,
)

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.config.weight_transfer import WeightTransferConfig

__all__ = [
    "BoundVariable",
    "DEFAULT_RAIDEN_PARALLELISM",
    "DELTA_PATCH_SUFFIX",
    "RAIDEN_RL_AUTO_H2D_KEY",
    "RAIDEN_RL_BIND_IP_KEY",
    "RAIDEN_RL_PARALLELISM_KEY",
    "RAIDEN_RL_VERIFY_WEIGHTS_KEY",
    "RAIDEN_WEIGHT_TRANSFER_BACKEND",
    "RaidenSyncConfig",
    "RaidenWeightTransferEngine",
    "RaidenWeightTransferInitInfo",
    "RaidenWeightTransferUpdateInfo",
    "RaidenWorkerSync",
    "collect_variables_from_manifest",
    "get_raiden_sync_config",
    "weight_mesh_shapes",
]

DOMAIN_EP = "ep"
DOMAIN_TP = "tp"
DOMAIN_REPLICATED = "replicated"

DEFAULT_RAIDEN_PARALLELISM = 4
RAIDEN_WEIGHT_TRANSFER_BACKEND = "raiden"

RAIDEN_RL_AUTO_H2D_KEY = "tpu_raiden_rl_auto_h2d"
RAIDEN_RL_PARALLELISM_KEY = "tpu_raiden_rl_parallelism"
RAIDEN_RL_BIND_IP_KEY = "tpu_raiden_rl_bind_ip"
RAIDEN_RL_VERIFY_WEIGHTS_KEY = "tpu_raiden_rl_verify_weights"

# Appended to a weight's name to name its delta patch variable.
DELTA_PATCH_SUFFIX = "#delta_patch"

_DELTA_LAYER_SPEC_KEYS = frozenset({"capacity", "trainer_shards"})
_UINT32_MAX = (1 << 32) - 1
_INT64_MAX = (1 << 63) - 1

# Receiver-side `get_metrics()` keys surfaced as normalized round timings.
_ROUND_METRIC_KEYS: tuple[tuple[str, str], ...] = (
    ("last_h2h_recv_span_ms", "h2h_recv_span_ms"),
    ("last_h2d_active_ms", "h2d_active_ms"),
    ("last_h2d_span_ms", "h2d_span_ms"),
    ("last_h2d_work_ms", "h2d_work_ms"),
    ("last_h2d_time_ms", "h2d_tail_ms"),
    ("last_delta_validate_ms", "delta_validate_ms"),
    ("last_delta_apply_ms", "delta_apply_ms"),
    ("last_delta_h2d_ms", "delta_h2d_ms"),
)

logger = init_logger(__name__)

_ws_lib: Any = None

_WILDCARD_HOSTS = frozenset(
    {"", "0.0.0.0", "127.0.0.1", "::", "[::]", "::1", "[::1]", "*"}
)
_DP_AXIS = "dp"
_TP_AXIS = "tp"
_EP_COMBINED_AXIS = "dp,tp"


@dataclass(frozen=True)
class RaidenSyncConfig:
    """Validated RL Raiden weight-sync defaults from ``additional_config``."""

    auto_h2d: bool = True
    parallelism: int | None = None
    bind_ip: str | None = None
    verify_weights: bool = False


def get_raiden_sync_config(vllm_config: Any) -> RaidenSyncConfig:
    """Parse RL Raiden weight-sync keys from ``vllm_config.additional_config``."""
    raw = getattr(vllm_config, "additional_config", None)
    if not isinstance(raw, Mapping):
        return RaidenSyncConfig()

    auto_h2d = raw.get(RAIDEN_RL_AUTO_H2D_KEY, True)
    if not isinstance(auto_h2d, bool):
        raise ValueError(
            f"additional_config[{RAIDEN_RL_AUTO_H2D_KEY!r}] must be a bool, "
            f"got {auto_h2d!r}"
        )

    parallelism = raw.get(RAIDEN_RL_PARALLELISM_KEY)
    if parallelism is not None and (
        not isinstance(parallelism, int)
        or isinstance(parallelism, bool)
        or parallelism < 1
    ):
        raise ValueError(
            f"additional_config[{RAIDEN_RL_PARALLELISM_KEY!r}] must be an "
            f"int >= 1, got {parallelism!r}"
        )

    bind_ip = raw.get(RAIDEN_RL_BIND_IP_KEY)
    if bind_ip is not None:
        if not isinstance(bind_ip, str):
            raise ValueError(
                f"additional_config[{RAIDEN_RL_BIND_IP_KEY!r}] must be a str, "
                f"got {bind_ip!r}"
            )
        bind_ip = bind_ip.strip() or None

    verify_weights = raw.get(RAIDEN_RL_VERIFY_WEIGHTS_KEY, False)
    if not isinstance(verify_weights, bool):
        raise ValueError(
            f"additional_config[{RAIDEN_RL_VERIFY_WEIGHTS_KEY!r}] must be a bool, "
            f"got {verify_weights!r}"
        )

    return RaidenSyncConfig(
        auto_h2d=auto_h2d,
        parallelism=parallelism,
        bind_ip=bind_ip,
        verify_weights=verify_weights,
    )


@dataclass(frozen=True)
class BoundVariable:
    """Live TPU parameter bound to Raiden with its manifest-derived shard layout."""

    name: str
    tensor: torch.Tensor
    shard_dim: int | None
    num_shards: int
    shard_domain: str
    global_shape: tuple[int, ...]

    @classmethod
    def create(
        cls,
        *,
        name: str,
        tensor: torch.Tensor,
        shard_dim: int | None = None,
        num_shards: int = 1,
        shard_domain: str = DOMAIN_REPLICATED,
    ) -> BoundVariable:
        if shard_dim is None or num_shards <= 1:
            shard_dim = None
            num_shards = 1
            shard_domain = DOMAIN_REPLICATED
        global_shape = [int(d) for d in tensor.shape]
        if shard_dim is not None:
            global_shape[shard_dim] *= num_shards
        return cls(
            name=name,
            tensor=tensor,
            shard_dim=shard_dim,
            num_shards=num_shards,
            shard_domain=shard_domain,
            global_shape=tuple(global_shape),
        )


def collect_variables_from_manifest(
    model: torch.nn.Module,
    manifest: Mapping[str, Any] | str | None = None,
    *,
    coords: ShardingCoords | None = None,
    parallel_config: Any = None,
    model_config: Any = None,
    vllm_config: Any = None,
    tp_size: int | None = None,
    dp_size: int | None = None,
    ep_size: int | None = None,
) -> list[BoundVariable]:
    """Derive bindable Raiden variables directly from the weight_mapping manifest.

    Uses ``extract_sharding_map`` and (when ``coords`` is provided)
    ``validate_stripes`` from ``weight_installer.py`` so sharding extraction and
    mesh validation share one implementation with ``apply_converted_weights``.
    """
    if manifest is None:
        eff_tp = (
            tp_size if tp_size is not None else (coords.tp_size if coords else None)
        )
        eff_dp = (
            dp_size if dp_size is not None else (coords.dp_size if coords else None)
        )
        eff_ep = (
            ep_size
            if ep_size is not None
            else (coords.ep_size if coords is not None and coords.ep_size > 1 else None)
        )
        manifest_dict = generate_manifest_dict(
            model,
            parallel_config=parallel_config,
            model_config=model_config,
            vllm_config=vllm_config,
            tp_size=eff_tp,
            dp_size=eff_dp,
            ep_size=eff_ep,
        )
    else:
        manifest_dict = validate_manifest(manifest)

    if coords is not None:
        validate_stripes(manifest_dict, coords)

    sharding_by_key = extract_sharding_map(manifest_dict)
    tied_aliases = {
        pair[1] for pair in (manifest_dict.get("tied_keys") or []) if len(pair) >= 2
    }

    params_by_name = dict(model.named_parameters(remove_duplicate=False))
    stripes = manifest_dict["stripes"]
    tp_stripe = int(stripes.get("tp_size", 1))
    ep_stripe = int(stripes.get("ep_size", 1))
    moe_tp_stripe = int(stripes.get("moe_tp_size", tp_stripe))

    # Synchronize all TPU parameters once before reading data_ptr() / binding.
    # Lazy import keeps `vllm_torchtpu.weight_sync` free of top-level JAX imports.
    tpu_tensors = [
        p.data
        for _, p in model.named_parameters(remove_duplicate=True)
        if p.data.device.type == "tpu"
    ]
    if tpu_tensors:
        from vllm_torchtpu.utils import synchronize_tensors

        synchronize_tensors(tpu_tensors)

    # Detect duplicate non-temporary target keys across rules before deduping
    # tied aliases.
    rule_targets_seen: set[str] = set()
    for rule in manifest_dict["rules"]:
        for k in rule["target_keys"]:
            if k.startswith(TMP_KEY_PREFIX):
                continue
            if not k:
                raise ValueError("Manifest contains an empty target parameter key.")
            if k in rule_targets_seen:
                raise ValueError(f"Duplicate manifest target key {k!r}.")
            rule_targets_seen.add(k)

    out: list[BoundVariable] = []
    seen_ptrs: dict[int, str] = {}
    for target_key, raw_sharding in sharding_by_key.items():
        if target_key.startswith(TMP_KEY_PREFIX):
            continue
        if target_key in tied_aliases and target_key not in rule_targets_seen:
            continue
        if target_key not in params_by_name:
            raise KeyError(
                f"Manifest target key {target_key!r} not found in model parameters."
            )

        param = params_by_name[target_key]
        raw = param.data if isinstance(param, torch.nn.Parameter) else param
        sharding: list[str | None] = (
            [None] * raw.dim() if raw_sharding is None else list(raw_sharding)
        )
        sharded_axes = [(i, ax) for i, ax in enumerate(sharding) if ax is not None]
        if len(sharded_axes) > 1:
            raise NotImplementedError(
                f"{target_key}: multi-axis sharding {sharding} is not "
                "supported by Raiden (expected at most one sharded axis)."
            )
        if len(sharding) != raw.dim():
            raise ValueError(
                f"{target_key}: manifest sharding rank {len(sharding)} != "
                f"tensor rank {raw.dim()}."
            )

        ptr = raw.data_ptr()
        if ptr != 0 and ptr in seen_ptrs:
            logger.info_once(
                "[raiden_sync] Skipping tied parameter %s sharing buffer with %s.",
                target_key,
                seen_ptrs[ptr],
            )
            continue

        if sharded_axes:
            shard_dim, axis_name = sharded_axes[0]
            if axis_name == DOMAIN_EP:
                shard_domain = DOMAIN_EP
                num_shards = ep_stripe
            elif axis_name == DOMAIN_TP:
                shard_domain = DOMAIN_TP
                num_shards = tp_stripe
            elif axis_name == "moe_tp":
                shard_domain = DOMAIN_TP
                num_shards = moe_tp_stripe
            else:
                raise NotImplementedError(
                    f"{target_key}: unsupported manifest sharding axis {axis_name!r}."
                )
        else:
            shard_dim = None
            shard_domain = DOMAIN_REPLICATED
            num_shards = 1

        var = BoundVariable.create(
            name=target_key,
            tensor=raw,
            shard_dim=shard_dim,
            num_shards=num_shards,
            shard_domain=shard_domain,
        )
        if ptr != 0:
            seen_ptrs[ptr] = var.name
        out.append(var)

    out.sort(key=lambda v: v.name)
    return out


def _get_ws_lib() -> Any:
    global _ws_lib
    if _ws_lib is None:
        from tpu_sync.api.torch import (  # pyrefly: ignore[missing-import]
            weight_synchronizer as ws_mod,
        )

        _ws_lib = ws_mod
    return _ws_lib


def _format_host(host: str) -> str:
    host = host.strip()
    if ":" in host and not (host.startswith("[") and host.endswith("]")):
        return f"[{host}]"
    return host


def local_ip(bind_ip: str | None = None) -> str:
    return _format_host(bind_ip if bind_ip else get_ip())


def _routable_endpoint(addr: str, fallback_host: str | Callable[[], str]) -> str:
    host, sep, port = addr.rpartition(":")
    if not sep:
        return addr
    if host in _WILDCARD_HOSTS:
        resolved = fallback_host() if callable(fallback_host) else fallback_host
        return f"{_format_host(resolved)}:{port}"
    return f"{_format_host(host)}:{port}"


def _endpoint_host(addr: str) -> str:
    host, sep, _ = addr.rpartition(":")
    return _format_host(host) if sep else ""


def _validate_topology(tp_rank: int, tp_size: int, dp_rank: int, dp_size: int) -> None:
    if tp_size < 1 or dp_size < 1:
        raise ValueError(
            f"tp_size and dp_size must be >= 1, got tp_size={tp_size}, "
            f"dp_size={dp_size}."
        )
    if not (0 <= tp_rank < tp_size):
        raise ValueError(
            f"tp_rank must satisfy 0 <= tp_rank < tp_size ({tp_size}), got {tp_rank}."
        )
    if not (0 <= dp_rank < dp_size):
        raise ValueError(
            f"dp_rank must satisfy 0 <= dp_rank < dp_size ({dp_size}), got {dp_rank}."
        )


def _check_bindable(var: BoundVariable) -> None:
    t = var.tensor
    if t.device.type != "tpu":
        raise ValueError(f"{var.name}: expected TPU tensor, got device={t.device}")
    if t.dtype not in ALLOWED_SYNC_DTYPES:
        raise ValueError(f"{var.name}: unsupported tensor dtype {t.dtype}.")
    if not t.is_contiguous() or t.storage_offset() != 0:
        raise ValueError(
            f"{var.name}: expected contiguous root view (offset={t.storage_offset()})"
        )
    if t.dim() < 1 or t.numel() == 0:
        raise ValueError(f"{var.name}: empty or 0-D tensor {tuple(t.shape)}")
    if t.data_ptr() == 0:
        raise ValueError(f"{var.name}: unmaterialized tensor (data_ptr=0)")


def _require_delta_int(value: Any, name: str, *, min_value: int, max_value: int) -> int:
    """Check that value is an int (not bool) within [min_value, max_value]."""
    if isinstance(value, bool) or not isinstance(value, numbers.Integral):
        raise ValueError(
            f"{name} must be an int (not bool), got {type(value).__name__}: {value!r}"
        )
    int_value = int(value)
    if int_value < min_value or int_value > max_value:
        raise ValueError(
            f"{name} must be in [{min_value}, {max_value}], got {int_value}"
        )
    return int_value


def _parse_delta_layer_spec(delta_name: str, spec: Any) -> tuple[int, list[int]]:
    """Validate a single delta_layers entry and return (capacity, trainer_shards)."""
    if not isinstance(spec, Mapping):
        raise ValueError(
            f"delta_layers[{delta_name!r}]: spec must be a mapping, got "
            f"{type(spec).__name__}"
        )
    keys = set(spec.keys())
    if keys != _DELTA_LAYER_SPEC_KEYS:
        missing = sorted(_DELTA_LAYER_SPEC_KEYS - keys, key=repr)
        extra = sorted(keys - _DELTA_LAYER_SPEC_KEYS, key=repr)
        raise ValueError(
            f"delta_layers[{delta_name!r}]: invalid keys "
            f"(missing={missing}, unexpected={extra})"
        )
    capacity = _require_delta_int(
        spec["capacity"],
        f"delta_layers[{delta_name!r}]['capacity']",
        min_value=1,
        max_value=_UINT32_MAX,
    )
    raw_shards = spec["trainer_shards"]
    if isinstance(raw_shards, (str, bytes, bytearray)) or not isinstance(
        raw_shards, Sequence
    ):
        raise ValueError(
            f"delta_layers[{delta_name!r}]['trainer_shards'] must be a "
            f"sequence of ints, got {type(raw_shards).__name__}"
        )
    if not raw_shards:
        raise ValueError(
            f"delta_layers[{delta_name!r}]['trainer_shards'] must be non-empty"
        )
    trainer_shards = [
        _require_delta_int(
            n,
            f"delta_layers[{delta_name!r}]['trainer_shards'][{dim_idx}]",
            min_value=1,
            max_value=_INT64_MAX,
        )
        for dim_idx, n in enumerate(raw_shards)
    ]
    return capacity, trainer_shards


def _normalize_delta_layers(
    delta_layers: Mapping[str, Any] | None,
) -> dict[str, dict[str, Any]]:
    """Validate and copy a delta_layers mapping (None becomes {})."""
    if delta_layers is None:
        return {}
    if not isinstance(delta_layers, Mapping):
        raise ValueError(
            f"delta_layers must be a mapping or None, got {type(delta_layers).__name__}"
        )
    normalized: dict[str, dict[str, Any]] = {}
    for delta_name, spec in delta_layers.items():
        if not isinstance(delta_name, str) or not delta_name:
            raise ValueError(
                f"delta_layers keys must be non-empty strings, got {delta_name!r}"
            )
        capacity, trainer_shards = _parse_delta_layer_spec(delta_name, spec)
        normalized[delta_name] = {
            "capacity": capacity,
            "trainer_shards": trainer_shards,
        }
    return normalized


def _shard_offsets(var: BoundVariable, shard_index: int) -> list[int]:
    """Return this worker's starting offset along each dimension of var."""
    offsets = [0] * len(var.global_shape)
    if var.shard_dim is not None:
        offsets[var.shard_dim] = shard_index * int(var.tensor.shape[var.shard_dim])
    return offsets


def _resolve_delta_layers(
    job_name: str,
    delta_layers: Mapping[str, dict[str, Any]],
    variables: Sequence[BoundVariable],
    shard_indices: Sequence[int],
) -> dict[int, dict[str, Any]]:
    """Map exact bound parameter names in ``delta_layers`` to layer indices.

    Raises ``RuntimeError`` on unbound names, unsupported element sizes,
    rank/divisibility mismatches, or local slices that split a trainer shard.
    """
    exact_index = {v.name: idx for idx, v in enumerate(variables)}

    native: dict[int, dict[str, Any]] = {}
    missing: list[str] = []
    for delta_name, spec in delta_layers.items():
        idx = exact_index.get(delta_name)
        if idx is None:
            missing.append(delta_name)
            continue
        var = variables[idx]
        elem_size = var.tensor.element_size()
        if elem_size not in (1, 2):
            raise RuntimeError(
                f"{job_name}: delta_layers[{delta_name!r}] has element_size="
                f"{elem_size} ({var.tensor.dtype}); delta sync requires 1- or "
                "2-byte elements."
            )
        global_shape = [int(d) for d in var.global_shape]
        local_shape = [int(d) for d in var.tensor.shape]
        trainer_shards = list(spec["trainer_shards"])
        if len(trainer_shards) != len(global_shape):
            raise RuntimeError(
                f"{job_name}: delta_layers[{delta_name!r}]['trainer_shards']="
                f"{trainer_shards} has rank {len(trainer_shards)}, "
                f"but bound weight {var.name!r} has rank {len(global_shape)} "
                f"(global shape {global_shape})."
            )
        offsets = _shard_offsets(var, shard_indices[idx])
        for dim_idx, (gdim, ldim, off, nshards) in enumerate(
            zip(global_shape, local_shape, offsets, trainer_shards, strict=True)
        ):
            if gdim % nshards != 0:
                raise RuntimeError(
                    f"{job_name}: delta_layers[{delta_name!r}]['trainer_shards']"
                    f"[{dim_idx}]={nshards} does not evenly divide global dim "
                    f"{gdim} (global shape {global_shape})."
                )
            shard_extent = gdim // nshards
            if off % shard_extent != 0 or ldim % shard_extent != 0:
                raise RuntimeError(
                    f"{job_name}: delta_layers[{delta_name!r}] local slice "
                    f"[{off}:{off + ldim}] on dim {dim_idx} splits trainer "
                    f"shard extent {shard_extent} (global={gdim}, "
                    f"trainer_shards={nshards})."
                )
        native[idx] = {
            "patch_capacity": spec["capacity"],
            "sender_shards": trainer_shards,
            "global_shape": global_shape,
            "shard_offsets": [offsets],
        }
    if missing:
        raise RuntimeError(
            f"{job_name}: delta_layers names weights that are not bound: "
            f"{sorted(missing)}"
        )
    return native


def _variable_mesh_shape(var: BoundVariable) -> list[int]:
    mesh_shape = [1] * len(var.global_shape)
    if var.shard_dim is not None:
        mesh_shape[var.shard_dim] = var.num_shards
    return mesh_shape


def weight_mesh_shapes(
    model: torch.nn.Module,
    *,
    coords: ShardingCoords | None = None,
    parallel_config: Any = None,
    model_config: Any = None,
    vllm_config: Any = None,
) -> dict[str, list[int]]:
    """Return {parameter_name: mesh_shape} for all bindable weights.

    Read-only: uses the weight manifest without initializing tpu_sync, so the
    orchestrator can align trainer sharding before the first sync round.
    """
    variables = collect_variables_from_manifest(
        model,
        coords=coords,
        parallel_config=parallel_config,
        model_config=model_config,
        vllm_config=vllm_config,
    )
    return {v.name: _variable_mesh_shape(v) for v in variables}


_FP4_PACKED_DTYPE = getattr(torch, "float4_e2m1fn_x2", None)


@dataclass(frozen=True)
class _EpPermutePlan:
    """Precomputed uneven ``all_to_all_single`` schedule for one EP rank."""

    ep_size: int
    ep_rank: int
    send_indices: tuple[int, ...]
    send_splits: tuple[int, ...]
    recv_splits: tuple[int, ...]
    recv_reorder: tuple[int, ...]


@dataclass(frozen=True)
class _PlacementAction:
    """One post-H2D in-place permutation for a placed MoE parameter."""

    name: str
    tensor: torch.Tensor
    dim: int
    order: tuple[int, ...]
    ep_plan: _EpPermutePlan | None = None


def _build_ep_permute_plan(
    order: tuple[int, ...], ep_size: int, ep_rank: int
) -> _EpPermutePlan:
    """Compute send/recv splits and local index permutations for one EP rank.

    After Raiden H2D finishes, EP rank ``r`` holds logical experts
    ``[r * local_e .. (r + 1) * local_e - 1]``. After this plan executes, rank
    ``r`` holds ``order[r * local_e : (r + 1) * local_e]`` in slot order.
    """
    num_experts = len(order)
    if ep_size < 1 or not (0 <= ep_rank < ep_size):
        raise ValueError(
            f"Invalid EP coordinates for expert placement: ep_rank={ep_rank}, "
            f"ep_size={ep_size}."
        )
    if num_experts % ep_size != 0:
        raise ValueError(
            f"Expert placement order length {num_experts} is not divisible "
            f"by ep_size={ep_size}."
        )
    local_e = num_experts // ep_size
    slot_of = [0] * num_experts
    for slot, expert in enumerate(order):
        slot_of[expert] = slot

    send_entries: list[tuple[int, int, int]] = []
    send_splits = [0] * ep_size
    base = ep_rank * local_e
    for j in range(local_e):
        slot = slot_of[base + j]
        dst_rank = slot // local_e
        send_splits[dst_rank] += 1
        send_entries.append((dst_rank, slot, j))
    send_entries.sort()
    send_indices = tuple(j for _, _, j in send_entries)

    held = order[base : base + local_e]
    recv_splits = [0] * ep_size
    by_src: list[list[int]] = [[] for _ in range(ep_size)]
    for dst_local, expert in enumerate(held):
        src_rank = expert // local_e
        recv_splits[src_rank] += 1
        by_src[src_rank].append(dst_local)
    arrival_dst_locals = [d for bucket in by_src for d in bucket]
    recv_reorder = [0] * local_e
    for arrival_pos, dst_local in enumerate(arrival_dst_locals):
        recv_reorder[dst_local] = arrival_pos

    return _EpPermutePlan(
        ep_size=ep_size,
        ep_rank=ep_rank,
        send_indices=send_indices,
        send_splits=tuple(send_splits),
        recv_splits=tuple(recv_splits),
        recv_reorder=tuple(recv_reorder),
    )


def _as_permute_view(t: torch.Tensor) -> tuple[torch.Tensor, bool]:
    """Return a tensor view safe for ``index_select`` / ``all_to_all_single``.

    Packed 4-bit ``float4_e2m1fn_x2`` tensors are converted/viewed as ``uint8``
    bytes with the same leading expert axis and restored before copying back.
    """
    if _FP4_PACKED_DTYPE is not None and t.dtype == _FP4_PACKED_DTYPE:
        if t.device.type == "tpu":
            try:
                from vllm_torchtpu.layers.adapter.fused_moe import (
                    fp4_to_packed_bytes,
                )

                return fp4_to_packed_bytes(t), True
            except ImportError:
                pass
        return t.view(torch.uint8), True
    return t, False


def _restore_from_permute_view(
    t: torch.Tensor, target: torch.Tensor, used_byte_view: bool
) -> torch.Tensor:
    if not used_byte_view:
        return t
    if target.device.type == "tpu":
        try:
            from vllm_torchtpu.layers.adapter.fused_moe import (
                packed_bytes_to_fp4,
            )

            return packed_bytes_to_fp4(t)
        except ImportError:
            pass
    return t.view(target.dtype)


def _permute_tensor_local_inplace(
    tensor: torch.Tensor, dim: int, order: tuple[int, ...]
) -> None:
    """Permute ``tensor`` along ``dim`` in place, preserving ``data_ptr()``."""
    work, used_byte_view = _as_permute_view(tensor)
    idx = torch.tensor(order, dtype=torch.long, device=work.device)
    permuted = work.index_select(dim, idx)
    tensor.copy_(_restore_from_permute_view(permuted, tensor, used_byte_view))


def _permute_tensor_ep_inplace(
    tensor: torch.Tensor, plan: _EpPermutePlan, ep_group: Any
) -> None:
    """Redistribute dim-0 experts across EP ranks in place (keeps ``data_ptr()``)."""
    work, used_byte_view = _as_permute_view(tensor)
    send_idx = torch.tensor(plan.send_indices, dtype=torch.long, device=work.device)
    send_buf = work.index_select(0, send_idx).contiguous()
    recv_buf = torch.empty_like(send_buf)
    if callable(ep_group):
        ep_group(
            recv_buf,
            send_buf,
            list(plan.recv_splits),
            list(plan.send_splits),
        )
    else:
        pg = getattr(ep_group, "device_group", ep_group)
        torch.distributed.all_to_all_single(
            recv_buf,
            send_buf,
            output_split_sizes=list(plan.recv_splits),
            input_split_sizes=list(plan.send_splits),
            group=pg,
        )
    recv_idx = torch.tensor(plan.recv_reorder, dtype=torch.long, device=work.device)
    final_work = recv_buf.index_select(0, recv_idx)
    tensor.copy_(_restore_from_permute_view(final_work, tensor, used_byte_view))


def _build_placement_actions(
    model: torch.nn.Module,
    variables: Sequence[BoundVariable],
    shard_index_fn: Callable[[BoundVariable], int],
    *,
    ep_rank: int,
) -> list[_PlacementAction]:
    """Build post-H2D permutation actions for every bound placed MoE parameter."""
    placed_specs: dict[str, PlacedParamSpec] = collect_placed_param_specs(model)
    if not placed_specs:
        return []

    actions: list[_PlacementAction] = []
    for var in variables:
        spec = placed_specs.get(var.name)
        if spec is None:
            continue
        num_experts = len(spec.order)
        if spec.order == tuple(range(num_experts)):
            continue
        if spec.kind == "router":
            if var.shard_dim is not None:
                raise NotImplementedError(
                    f"{var.name}: sharded router tensor (shard_dim={var.shard_dim}) "
                    "is not supported with TPU_EXPERT_PLACEMENT."
                )
            actions.append(
                _PlacementAction(
                    name=var.name,
                    tensor=var.tensor,
                    dim=spec.expert_dim,
                    order=spec.order,
                )
            )
        else:
            if var.global_shape[0] != num_experts:
                raise ValueError(
                    f"{var.name}: global expert count {var.global_shape[0]} != "
                    f"placement length {num_experts}."
                )
            if var.shard_domain == DOMAIN_EP and var.num_shards > 1:
                if var.shard_dim != 0:
                    raise NotImplementedError(
                        f"{var.name}: EP-sharded placed expert must shard dim 0, "
                        f"got shard_dim={var.shard_dim}."
                    )
                raiden_rank = shard_index_fn(var)
                if raiden_rank != ep_rank:
                    raise RuntimeError(
                        f"{var.name}: Raiden EP shard index {raiden_rank} != "
                        f"worker ep_rank {ep_rank}; cannot apply TPU_EXPERT_PLACEMENT."
                    )
                actions.append(
                    _PlacementAction(
                        name=var.name,
                        tensor=var.tensor,
                        dim=0,
                        order=spec.order,
                        ep_plan=_build_ep_permute_plan(
                            spec.order, var.num_shards, ep_rank
                        ),
                    )
                )
            elif var.tensor.shape[0] == num_experts:
                actions.append(
                    _PlacementAction(
                        name=var.name,
                        tensor=var.tensor,
                        dim=0,
                        order=spec.order,
                    )
                )
            else:
                raise NotImplementedError(
                    f"{var.name}: placed expert with local dim 0={var.tensor.shape[0]} "
                    f"!= {num_experts} and shard_domain={var.shard_domain!r} "
                    "is not supported."
                )
    return actions


class RaidenWorkerSync:
    """Per-worker live parameter binding and metadata publisher for Raiden."""

    def __init__(
        self,
        job_name: str,
        *,
        worker_index: int = 0,
        coords: ShardingCoords | None = None,
        tp_rank: int = 0,
        tp_size: int = 1,
        dp_rank: int = 0,
        dp_size: int = 1,
        parallelism: int = DEFAULT_RAIDEN_PARALLELISM,
        bind_ip: str | None = None,
        auto_h2d: bool = True,
        delta_layers: Mapping[str, Any] | None = None,
        ep_group: Any = None,
    ) -> None:
        """Initialize a per-worker Raiden sync handle.

        Pass ``delta_layers`` (exact parameter names) to opt into delta sync;
        ``None`` or ``{}`` keeps delta sync off.
        """
        self.job_name = job_name
        self._delta_layers: dict[str, dict[str, Any]] = _normalize_delta_layers(
            delta_layers
        )
        self.worker_index = int(worker_index)
        if self.worker_index < 0:
            raise ValueError(f"worker_index must be >= 0, got {self.worker_index}.")
        if coords is not None:
            self.coords = coords
        else:
            self.coords = ShardingCoords(
                tp_rank=int(tp_rank),
                tp_size=int(tp_size),
                dp_rank=int(dp_rank),
                dp_size=int(dp_size),
                ep_rank=0,
                ep_size=1,
                moe_tp_rank=int(tp_rank),
                moe_tp_size=int(tp_size),
            )
        self.tp_rank = self.coords.tp_rank
        self.tp_size = self.coords.tp_size
        self.dp_rank = self.coords.dp_rank
        self.dp_size = self.coords.dp_size
        _validate_topology(self.tp_rank, self.tp_size, self.dp_rank, self.dp_size)

        if (
            not isinstance(parallelism, int)
            or isinstance(parallelism, bool)
            or parallelism < 1
        ):
            raise ValueError(f"parallelism must be >= 1, got {parallelism!r}.")
        self._parallelism = parallelism
        self._bind_ip: str | None = (bind_ip or "").strip() or None
        self._auto_h2d = bool(auto_h2d)
        self.variables: list[BoundVariable] = []
        self._bound_model: torch.nn.Module | None = None
        self._bound_ptrs: list[int] = []
        self._bound_specs: list[tuple[tuple[int, ...], torch.dtype]] = []
        self._placement_actions: list[_PlacementAction] = []
        self._ep_group: Any = ep_group
        self._sync: Any = None

    @property
    def auto_h2d(self) -> bool:
        return self._auto_h2d

    @property
    def delta_enabled(self) -> bool:
        return bool(self._delta_layers)

    @property
    def delta_layers(self) -> dict[str, dict[str, Any]]:
        return {
            k: {
                "capacity": v["capacity"],
                "trainer_shards": list(v["trainer_shards"]),
            }
            for k, v in self._delta_layers.items()
        }

    def _shard_index(self, var: BoundVariable) -> int:
        """Return this worker's global shard index for var (0 if replicated)."""
        if var.shard_dim is None:
            return 0
        if var.shard_domain == DOMAIN_EP:
            from vllm_torchtpu.utils import ep_rank as compute_ep_rank

            return compute_ep_rank(
                dp_rank=self.dp_rank, tp_rank=self.tp_rank, tp_size=self.tp_size
            )
        return self.tp_rank

    def _resolve(
        self,
        delta_layers: Mapping[str, dict[str, Any]],
        variables: Sequence[BoundVariable],
    ) -> dict[int, dict[str, Any]]:
        return _resolve_delta_layers(
            self.job_name,
            delta_layers,
            variables,
            [self._shard_index(v) for v in variables],
        )

    def resolve_delta_layers(
        self, delta_layers: Mapping[str, Any] | None
    ) -> dict[int, dict[str, Any]]:
        """Validate and resolve delta_layers against the currently bound variables.

        Does not modify the underlying synchronizer. Returns {} if not yet bound.
        """
        normalized = _normalize_delta_layers(delta_layers)
        if not self.variables:
            return {}
        return self._resolve(normalized, self.variables)

    def _same_delta_layers(self, delta_layers: Mapping[str, Any]) -> bool:
        """Return True if delta_layers resolves to the same config as this binding."""
        normalized = _normalize_delta_layers(delta_layers)
        if not self.variables:
            return normalized == self._delta_layers
        try:
            requested = self._resolve(normalized, self.variables)
        except RuntimeError:
            return False
        return requested == self._resolve(self._delta_layers, self.variables)

    def matches_binding(
        self,
        *,
        job_name: str,
        worker_index: int,
        coords: ShardingCoords | None = None,
        tp_rank: int | None = None,
        tp_size: int | None = None,
        dp_rank: int | None = None,
        dp_size: int | None = None,
        parallelism: int,
        bind_ip: str | None = None,
        auto_h2d: bool = True,
        delta_layers: Mapping[str, Any] | None = None,
    ) -> bool:
        """Return True if this binding can be reused for the given parameters.

        ``delta_layers=None`` keeps the current delta config; an explicit
        mapping (including ``{}``) must resolve to the same layers and options.
        """
        norm_bind_ip = (bind_ip or "").strip() or None
        if delta_layers is not None and not self._same_delta_layers(delta_layers):
            return False
        if coords is not None:
            target_coords = coords
        else:
            eff_tp = self.tp_size if tp_size is None else int(tp_size)
            eff_tp_rank = self.tp_rank if tp_rank is None else int(tp_rank)
            eff_dp = self.dp_size if dp_size is None else int(dp_size)
            eff_dp_rank = self.dp_rank if dp_rank is None else int(dp_rank)
            target_coords = ShardingCoords(
                tp_rank=eff_tp_rank,
                tp_size=eff_tp,
                dp_rank=eff_dp_rank,
                dp_size=eff_dp,
                ep_rank=self.coords.ep_rank,
                ep_size=self.coords.ep_size,
                moe_tp_rank=self.coords.moe_tp_rank,
                moe_tp_size=self.coords.moe_tp_size,
            )
        return (
            self.job_name,
            self.worker_index,
            self.coords,
            self._parallelism,
            self._bind_ip,
            self._auto_h2d,
        ) == (
            job_name,
            int(worker_index),
            target_coords,
            int(parallelism),
            norm_bind_ip,
            bool(auto_h2d),
        )

    @property
    def bound(self) -> bool:
        return self._sync is not None and bool(self.variables)

    def bind(
        self,
        model: torch.nn.Module,
        *,
        manifest: Mapping[str, Any] | str | None = None,
        parallel_config: Any = None,
        model_config: Any = None,
        vllm_config: Any = None,
    ) -> None:
        """Bind model parameters on this TPU worker to a 1-chip synchronizer."""
        ws_lib = _get_ws_lib()

        variables = collect_variables_from_manifest(
            model,
            manifest=manifest,
            coords=self.coords,
            parallel_config=parallel_config,
            model_config=model_config,
            vllm_config=vllm_config,
        )
        ep_size_phys = self.dp_size * self.tp_size
        for v in variables:
            _check_bindable(v)
            if v.shard_dim is not None:
                expected = ep_size_phys if v.shard_domain == DOMAIN_EP else self.tp_size
                if v.num_shards != expected:
                    raise NotImplementedError(
                        f"{v.name}: Raiden requires {v.shard_domain.upper()} shard "
                        f"count {expected} (dp={self.dp_size}, tp={self.tp_size}), "
                        f"got {v.num_shards}."
                    )
        tensors = [v.tensor for v in variables]

        nbytes = sum(t.numel() * t.element_size() for t in tensors)
        ptrs = [t.data_ptr() for t in tensors]
        specs = [(tuple(t.shape), t.dtype) for t in tensors]
        placement_actions = _build_placement_actions(
            model,
            variables,
            self._shard_index,
            ep_rank=self.coords.ep_rank,
        )
        # Resolve delta_layers before tearing down any existing synchronizer so
        # a bad spec fails cleanly. Only pass the kwarg when enabled to stay
        # compatible with older tpu_sync wheels.
        delta_kwargs: dict[str, Any] = {}
        if self._delta_layers:
            placed_names = {a.name for a in placement_actions}
            delta_placed = sorted(placed_names & set(self._delta_layers))
            if delta_placed:
                raise NotImplementedError(
                    f"{self.job_name}: delta_layers is not supported for "
                    f"TPU_EXPERT_PLACEMENT parameters {delta_placed} (post-H2D "
                    "placement permutes bound buffers into physical slot order)."
                )
            delta_kwargs["delta_layers"] = self._resolve(self._delta_layers, variables)
        if self._sync is not None and specs != self._bound_specs:
            self.shutdown()

        if self._sync is None:
            logger.info(
                "[raiden_sync] %s[dp=%d/%d,tp=%d/%d]: binding %d weight tensors "
                "(%.2f GiB local, %d delta-encoded).",
                self.job_name,
                self.dp_rank,
                self.dp_size,
                self.tp_rank,
                self.tp_size,
                len(tensors),
                nbytes / 2**30,
                len(delta_kwargs.get("delta_layers", ())),
            )
            self._sync = ws_lib.WeightSynchronizer(
                [[t] for t in tensors],
                local_port=0,
                parallelism=self._parallelism,
                listener_port=0,
                bind_ip=self._bind_ip.strip("[]") if self._bind_ip else None,
                # Safe only while serving is paused before trainer H2H begins
                # and synced before resume. Note: with auto_h2d=True (default),
                # tpu_sync may DMA as soon as H2H finishes, so the orchestrator
                # must pause inference before starting a weight update.
                unsafe_skip_buffer_lock=True,
                auto_h2d=self._auto_h2d,
                # Local 1-chip synchronizer uses local shard index [0]; global
                # [ep_rank]/[tp_rank] indices are published in variable_dicts().
                global_shard_indices=[0],
                **delta_kwargs,
            )
            if delta_kwargs:
                patch_bytes = sum(
                    sum(int(s) for s in info["segments_per_shard"])
                    * int(info["segment_words"])
                    * 4
                    for info in self._sync.delta_patch_layers()
                )
                logger.info(
                    "[raiden_sync] %s[dp=%d/%d,tp=%d/%d]: allocated %d host "
                    "delta patch buffer(s) (%.2f MiB).",
                    self.job_name,
                    self.dp_rank,
                    self.dp_size,
                    self.tp_rank,
                    self.tp_size,
                    len(delta_kwargs["delta_layers"]),
                    patch_bytes / 2**20,
                )
        elif ptrs != self._bound_ptrs:
            logger.info(
                "[raiden_sync] %s[dp=%d/%d,tp=%d/%d]: re-binding %d tensors "
                "(%.2f GiB).",
                self.job_name,
                self.dp_rank,
                self.dp_size,
                self.tp_rank,
                self.tp_size,
                len(tensors),
                nbytes / 2**30,
            )
            self._sync.bind_weights([[t] for t in tensors])
        self.variables = variables
        self._bound_model = model
        self._bound_ptrs = ptrs
        self._bound_specs = specs
        self._placement_actions = placement_actions

    def shutdown(self) -> None:
        sync = self._sync
        self._sync = None
        self.variables = []
        self._bound_model = None
        self._bound_ptrs = []
        self._bound_specs = []
        self._placement_actions = []
        if sync is not None:
            sync.shutdown()

    def _require(self, op: str) -> Any:
        if self._sync is None:
            raise RuntimeError(f"{self.job_name}: bind() must run before {op}.")
        return self._sync

    def check_bound_ptrs_unchanged(self) -> None:
        self._require("check_bound_ptrs_unchanged()")
        params_by_name = (
            dict(self._bound_model.named_parameters(remove_duplicate=False))
            if self._bound_model is not None
            else {}
        )
        for v, expected_ptr in zip(self.variables, self._bound_ptrs, strict=True):
            tensor_ptr = v.tensor.data_ptr()
            if self._bound_model is not None:
                live_obj = params_by_name.get(v.name)
                if live_obj is None:
                    raise RuntimeError(
                        f"{self.job_name}: bound parameter {v.name!r} is no longer "
                        "present on the model; re-run "
                        "init_weight_transfer_engine() / bind() before updating."
                    )
                live_ptr = (
                    live_obj.data
                    if isinstance(live_obj, torch.nn.Parameter)
                    else live_obj
                ).data_ptr()
            else:
                live_ptr = tensor_ptr
            if tensor_ptr != expected_ptr or live_ptr != expected_ptr:
                cur = live_ptr if live_ptr != expected_ptr else tensor_ptr
                raise RuntimeError(
                    f"{self.job_name}: parameter {v.name!r} storage pointer changed "
                    f"since bind() (bound={expected_ptr:#x}, current={cur:#x}); "
                    "re-run init_weight_transfer_engine() / bind() before updating."
                )

    def _resolve_ep_group(self) -> Any:
        if self._ep_group is not None:
            return self._ep_group
        from vllm.distributed.parallel_state import get_ep_group

        return get_ep_group().device_group

    def _apply_expert_placement(self) -> None:
        """Permute placed MoE routers and experts in place after Raiden H2D."""
        if not self._placement_actions:
            return
        ep_group: Any = None
        with torch.no_grad():
            for action in self._placement_actions:
                if action.ep_plan is not None:
                    if ep_group is None:
                        ep_group = self._resolve_ep_group()
                    _permute_tensor_ep_inplace(action.tensor, action.ep_plan, ep_group)
                else:
                    _permute_tensor_local_inplace(
                        action.tensor, action.dim, action.order
                    )

    def h2d(self, uuid: int) -> None:
        sync = self._require("h2d()")
        if (
            not isinstance(uuid, int)
            or isinstance(uuid, bool)
            or not (0 < uuid < 2**64)
        ):
            raise ValueError(
                f"{self.job_name}: h2d() requires integer uuid in (0, 2**64), "
                f"got {uuid!r}."
            )
        self.check_bound_ptrs_unchanged()
        t0 = time.monotonic()
        sync.wait_for_transfer_completion(uuid)
        if not self._auto_h2d:
            sync.h2d()
        # Whole-device sync is required: PyTorch tensor events do not track
        # out-of-band Raiden DMA writes, so synchronize_tensors would not cover them.
        from vllm_torchtpu.utils import synchronize_device

        synchronize_device()
        if self._placement_actions:
            self._apply_expert_placement()
            synchronize_device()
        logger.info(
            "[raiden_sync] %s: h2d complete in %.2fs (uuid=%s).",
            self.job_name,
            time.monotonic() - t0,
            uuid,
        )

    @staticmethod
    def _extract_round_metrics(raw: Mapping[str, Any]) -> dict[str, float]:
        out: dict[str, float] = {}
        for src_key, dst_key in _ROUND_METRIC_KEYS:
            val = raw.get(src_key)
            if (
                isinstance(val, numbers.Real)
                and not isinstance(val, bool)
                and math.isfinite(val)
            ):
                out[dst_key] = float(val)
        return out

    def metrics(self) -> dict[str, Any]:
        """Raw ``tpu_sync.get_metrics()`` merged with finite round timings."""
        if self._sync is None:
            return {}
        raw = dict(self._sync.get_metrics())
        raw.update(self._extract_round_metrics(raw))
        return raw

    def checksums(self, sample: int = 3) -> dict[str, float | int]:
        if not self.variables:
            return {
                "__grand_total__": 0.0,
                "__tensor_count__": 0,
                "__element_count__": 0,
            }
        per_tensor = (
            torch.stack(
                [
                    v.tensor.detach().abs().sum(dtype=torch.float32)
                    for v in self.variables
                ]
            )
            .cpu()
            .tolist()
        )
        out: dict[str, float | int] = {
            v.name: float(val)
            for v, val in zip(self.variables[:sample], per_tensor[:sample])
        }
        out["__grand_total__"] = float(math.fsum(per_tensor))
        out["__tensor_count__"] = len(self.variables)
        out["__element_count__"] = int(sum(v.tensor.numel() for v in self.variables))
        return out

    def describe(self) -> str:
        lines = [
            f"{self.job_name}[dp={self.dp_rank}/{self.dp_size},"
            f"tp={self.tp_rank}/{self.tp_size}] {len(self.variables)} variables"
            f" ({len(self._delta_layers)} delta-encoded)"
        ]
        for v in self.variables:
            lines.append(
                f"  {v.name}: local={tuple(v.tensor.shape)} global={v.global_shape} "
                f"domain={v.shard_domain} dim={v.shard_dim} dtype={v.tensor.dtype}"
            )
        return "\n".join(lines)

    def variable_dicts(self) -> list[dict[str, Any]]:
        ep_axis = _EP_COMBINED_AXIS if self.dp_size > 1 else _TP_AXIS
        out: list[dict[str, Any]] = []
        for idx, v in enumerate(self.variables):
            ndim = len(v.global_shape)
            mesh_shape = _variable_mesh_shape(v)
            sharding_spec = [""] * ndim
            if v.shard_dim is not None:
                sharding_spec[v.shard_dim] = (
                    ep_axis if v.shard_domain == DOMAIN_EP else _TP_AXIS
                )
            out.append(
                {
                    "name": v.name,
                    "shape": list(v.global_shape),
                    "mesh_shape": mesh_shape,
                    # XLA minor-to-major layout order expected by tpu_sync.
                    "layout": list(reversed(range(ndim))),
                    "item_size": v.tensor.element_size(),
                    "layer_idx": idx,
                    "sharding_spec": sharding_spec,
                    "global_shard_indices": [self._shard_index(v)],
                }
            )
        return out

    def _patch_variables(self, variables: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Build registration metadata for delta patch layers (empty when off).

        Each patch variable has shape ``trainer_shards + [segment_words]``
        (uint32) and follows the parent weight's sharding so each device
        receives the segments covering its local shard.
        """
        if not self._delta_layers or self._sync is None:
            return []
        native = self._resolve(self._delta_layers, self.variables)
        patch_variables: list[dict[str, Any]] = []
        for info in self._sync.delta_patch_layers():
            weight_idx = int(info["weight_layer_idx"])
            weight = variables[weight_idx]
            rank = len(weight["shape"])
            patch_variables.append(
                {
                    "name": weight["name"] + DELTA_PATCH_SUFFIX,
                    "shape": list(native[weight_idx]["sender_shards"])
                    + [int(info["segment_words"])],
                    "mesh_shape": list(weight["mesh_shape"]) + [1],
                    "layout": list(reversed(range(rank + 1))),
                    "item_size": 4,
                    "layer_idx": int(info["patch_layer_idx"]),
                    "sharding_spec": list(weight["sharding_spec"]) + [""],
                    "global_shard_indices": list(weight["global_shard_indices"]),
                }
            )
        return patch_variables

    def metadata_dict(self) -> dict[str, Any]:
        """Wire-safe registration metadata shaped for `WorkUnitMetadata.from_dict`."""
        sync = self._require("metadata_dict()")
        num_shards = int(sync.num_shards)
        candidates_per_shard: list[list[str]] = [[] for _ in range(num_shards)]
        fallback_host: str | None = (
            _format_host(self._bind_ip) if self._bind_ip else None
        )

        def _fallback() -> str:
            nonlocal fallback_host
            if fallback_host is None:
                fallback_host = local_ip()
            return fallback_host

        for ep in sync.get_local_endpoints():
            raw_addr = str(ep.get("endpoint", "")).strip()
            if not raw_addr:
                continue
            addr = _routable_endpoint(raw_addr, _fallback)
            for s in ep.get("shards", []):
                s_idx = int(s)
                if 0 <= s_idx < num_shards and addr not in candidates_per_shard[s_idx]:
                    candidates_per_shard[s_idx].append(addr)

        from vllm_torchtpu.utils import ep_rank as compute_ep_rank

        replica_rank = (
            self.worker_index * self.dp_size * self.tp_size
            + compute_ep_rank(
                dp_rank=self.dp_rank, tp_rank=self.tp_rank, tp_size=self.tp_size
            )
        )
        # Round-robin replicas across candidate NUMA-local NIC endpoints.
        shards_list = [
            cands[(replica_rank + s_idx) % len(cands)]
            if cands
            else f"{_fallback()}:{sync.local_port}"
            for s_idx, cands in enumerate(candidates_per_shard)
        ]
        control_host = (
            _endpoint_host(shards_list[0]) if shards_list else ""
        ) or _fallback()
        variables = self.variable_dicts()
        variables += self._patch_variables(variables)
        for var in variables:
            if len(var["global_shard_indices"]) != len(shards_list):
                raise RuntimeError(
                    f"{self.job_name}: variable {var['name']!r} publishes "
                    f"{len(var['global_shard_indices'])} global_shard_indices "
                    f"for {len(shards_list)} local shard(s)."
                )
        return {
            "unit": {"job_name": self.job_name, "job_replica_id": str(replica_rank)},
            "control_plane_rpc_address": (
                f"{control_host}:{sync.listener_port}" if sync.listener_port else ""
            ),
            "shards": shards_list,
            "mesh_shape": [self.dp_size, self.tp_size]
            if self.dp_size > 1
            else [self.tp_size],
            "mesh_axes": [_DP_AXIS, _TP_AXIS] if self.dp_size > 1 else [_TP_AXIS],
            "variables": variables,
        }


@dataclass
class RaidenWeightTransferInitInfo(WeightTransferInitInfo):
    """Worker-side initialization info for the Raiden (``tpu_sync``) backend."""

    worker_index: int = 0
    parallelism: int | None = None
    job_name: str = "rollout"
    auto_h2d: bool | None = None
    bind_ip: str | None = None
    verify_weights: bool | None = None
    # Optional delta sync config (see RaidenWorkerSync). None keeps the
    # existing config on re-init; a different mapping (including {}) recreates
    # the synchronizer.
    delta_layers: Mapping[str, Any] | None = None


@dataclass
class RaidenWeightTransferUpdateInfo(WeightTransferUpdateInfo):
    """Per-round weight update info for the Raiden (``tpu_sync``) backend."""

    uuid: int
    verify_weights: bool | None = None


class RaidenWeightTransferEngine(
    WeightTransferEngine[RaidenWeightTransferInitInfo, RaidenWeightTransferUpdateInfo]
):
    """vLLM ``WeightTransferEngine`` backed by Raiden ``RaidenWorkerSync``.

    Owns the Raiden synchronizer binding, per-session lifecycle flags,
    pre-update pointer-drift check, and H2D commit/verification state so
    ``TPUWorker`` stays a thin delegator.
    """

    init_info_cls = RaidenWeightTransferInitInfo
    update_info_cls = RaidenWeightTransferUpdateInfo
    supports_draft_weight_update: bool = False

    def __init__(
        self,
        config: WeightTransferConfig,
        vllm_config: VllmConfig,
        device: torch.device,
        model: torch.nn.Module,
    ) -> None:
        super().__init__(config, vllm_config, device, model)
        self._sync: RaidenWorkerSync | None = None
        self._coords: ShardingCoords | None = None
        self._verify_weights: bool = False
        self._weight_update_active: bool = False
        self._h2d_completed_in_session: bool = False
        self._weight_update_failed: bool = False
        self._last_checksums: dict[str, float | int] = {}
        self._last_delta_layers: dict[str, dict[str, Any]] | None = None

    def set_sharding_coords(self, coords: ShardingCoords) -> None:
        """Record worker-resolved sharding coordinates prior to binding."""
        self._coords = coords

    @property
    def weight_update_active(self) -> bool:
        return self._weight_update_active

    @property
    def has_incomplete_weight_update(self) -> bool:
        return self._weight_update_active or self._weight_update_failed

    @property
    def last_checksums(self) -> dict[str, float | int]:
        """Post-H2D checksums from the most recent verified update."""
        return dict(self._last_checksums)

    def _require_sync(self, op: str) -> RaidenWorkerSync:
        if self._sync is None:
            raise RuntimeError(f"init_weight_transfer_engine must run before {op}.")
        return self._sync

    def init_transfer_engine(self, init_info: RaidenWeightTransferInitInfo) -> None:
        """Bind (or rebind) live TPU parameters to Raiden ``WeightSynchronizer``."""
        if self._weight_update_active:
            raise RuntimeError(
                "Cannot bind or recreate Raiden synchronizer during an active "
                "weight update; call finish_weight_update first."
            )

        raiden_cfg = get_raiden_sync_config(self.vllm_config)
        if init_info.parallelism is not None:
            if (
                isinstance(init_info.parallelism, bool)
                or not isinstance(init_info.parallelism, int)
                or init_info.parallelism < 1
            ):
                raise ValueError(
                    "init_info.parallelism must be a positive integer, "
                    f"got {init_info.parallelism!r}."
                )
            eff_parallelism = init_info.parallelism
        else:
            eff_parallelism = (
                raiden_cfg.parallelism
                if raiden_cfg.parallelism is not None
                else DEFAULT_RAIDEN_PARALLELISM
            )
        eff_auto_h2d = (
            raiden_cfg.auto_h2d
            if init_info.auto_h2d is None
            else bool(init_info.auto_h2d)
        )
        eff_bind_ip = (
            raiden_cfg.bind_ip if init_info.bind_ip is None else init_info.bind_ip
        )
        eff_verify = (
            raiden_cfg.verify_weights
            if init_info.verify_weights is None
            else bool(init_info.verify_weights)
        )
        coords = self._coords
        if coords is None:
            raise RuntimeError(
                "set_sharding_coords must run before init_transfer_engine."
            )

        sync = self._sync
        # Validate delta_layers before tearing down the existing synchronizer.
        delta_layers = init_info.delta_layers
        if delta_layers is not None:
            if sync is not None:
                sync.resolve_delta_layers(delta_layers)
            else:
                _normalize_delta_layers(delta_layers)
        elif sync is not None and sync.delta_enabled:
            # Keep the existing delta config when delta_layers is omitted.
            delta_layers = sync.delta_layers
        elif self._last_delta_layers is not None:
            # Restore the last bound delta config across a failed rebind retry.
            delta_layers = self._last_delta_layers

        if sync is not None and not sync.matches_binding(
            job_name=init_info.job_name,
            worker_index=int(init_info.worker_index),
            coords=coords,
            parallelism=eff_parallelism,
            bind_ip=eff_bind_ip,
            auto_h2d=eff_auto_h2d,
            delta_layers=init_info.delta_layers,
        ):
            self._sync = None
            sync.shutdown()
            sync = None

        created = sync is None
        if created:
            # Omit delta_layers when unset to preserve the legacy constructor call.
            sync_kwargs: dict[str, Any] = {}
            if delta_layers is not None:
                sync_kwargs["delta_layers"] = delta_layers
            sync = RaidenWorkerSync(
                job_name=init_info.job_name,
                worker_index=int(init_info.worker_index),
                coords=coords,
                parallelism=eff_parallelism,
                bind_ip=eff_bind_ip,
                auto_h2d=eff_auto_h2d,
                **sync_kwargs,
            )
        assert sync is not None

        try:
            sync.bind(
                self.model,
                parallel_config=self.parallel_config,
                model_config=self.model_config,
                vllm_config=self.vllm_config,
            )
            sync.metadata_dict()
        except Exception:
            if created:
                sync.shutdown()
            raise

        self._sync = sync
        self._last_delta_layers = sync.delta_layers if sync.delta_enabled else None
        self._verify_weights = eff_verify
        self._weight_update_failed = False
        if eff_verify:
            logger.info_once("[raiden_sync] Bound variables:\n%s", sync.describe())

    def start_weight_update(self) -> None:
        """Validate bound pointers and open an in-place Raiden weight update session.

        Checks parameter storage pointers *before* opening the session so
        pointer drift fails cleanly (allowing immediate rebind via
        ``init_weight_transfer_engine``) and before ``auto_h2d=True`` DMA can
        write to stale addresses.
        """
        if self._weight_update_active:
            logger.warning(
                "[raiden_sync] start_weight_update called while already active; "
                "continuing idempotently."
            )
            return
        sync = self._require_sync("start_weight_update")
        sync.check_bound_ptrs_unchanged()
        self._weight_update_active = True
        self._h2d_completed_in_session = False
        self._last_checksums = {}

    def update_weights(self, update_info: dict[str, Any]) -> None:
        """Wait for transfer completion and commit H2D for ``update_info['uuid']``."""
        if not self._weight_update_active:
            raise RuntimeError(
                "start_weight_update must be called before update_weights."
            )
        typed_update_info = self.parse_update_info(update_info)
        self.receive_weights(typed_update_info)

    def receive_weights(self, update_info: RaidenWeightTransferUpdateInfo) -> None:
        """Commit one Raiden transfer generation (``uuid``) into live TPU buffers."""
        if not self._weight_update_active:
            raise RuntimeError(
                "start_weight_update must be called before update_weights."
            )
        sync = self._require_sync("update_weights")
        try:
            sync.h2d(uuid=update_info.uuid)
        except Exception:
            self._weight_update_failed = True
            raise
        self._weight_update_failed = False
        self._h2d_completed_in_session = True
        should_verify = (
            self._verify_weights
            if update_info.verify_weights is None
            else bool(update_info.verify_weights)
        )
        if should_verify:
            self._last_checksums = dict(sync.checksums())
            logger.info(
                "[raiden_sync] Post-H2D checksums (uuid=%s): %s",
                update_info.uuid,
                self._last_checksums,
            )
        else:
            self._last_checksums = {}

    def finish_weight_update(self) -> None:
        """Close the active Raiden weight update session.

        Refuses to close after a failed ``update_weights()``. Also refuses to
        close without a completed ``update_weights()`` when ``auto_h2d=True``,
        because ``tpu_sync`` may already have written live parameters out of
        band during H2H. Pre-H2D aborts without ``update_weights()`` are
        permitted only when ``auto_h2d=False``.
        """
        if self._weight_update_failed:
            raise RuntimeError(
                "Cannot finish weight update after a failed update_weights(); live "
                "parameters may be partially updated. Retry update_weights() or "
                "restart/reload the worker."
            )
        if not self._weight_update_active:
            logger.warning(
                "[raiden_sync] finish_weight_update called without an active "
                "session; ignoring idempotently."
            )
            return
        if (
            not self._h2d_completed_in_session
            and self._sync is not None
            and self._sync.auto_h2d
        ):
            raise RuntimeError(
                "Cannot finish weight update without update_weights() when "
                "auto_h2d=True: tpu_sync may have already written live parameters "
                "out of band. Call update_weights(uuid) to commit or set "
                "auto_h2d=False for explicit abortable H2H + H2D."
            )
        self._weight_update_active = False
        self._h2d_completed_in_session = False

    def metadata_dict(self) -> dict[str, Any]:
        return self._require_sync("get_weight_transfer_metadata").metadata_dict()

    def metrics(self) -> dict[str, Any]:
        return self._require_sync("get_weight_transfer_metrics").metrics()

    def shutdown(self) -> None:
        sync = self._sync
        self._sync = None
        self._verify_weights = False
        self._weight_update_active = False
        self._h2d_completed_in_session = False
        self._weight_update_failed = False
        self._last_checksums = {}
        self._last_delta_layers = None
        if sync is not None:
            sync.shutdown()
