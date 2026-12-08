# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Raiden (`tpu_sync`) in-place RL weight synchronization for `TPUWorker`.

Derives per-parameter shard layouts directly from the declarative
``weight_mapping`` manifest (``manifest_generator.generate_manifest_dict``),
binds live post-load PyTorch TPU ``nn.Parameter`` buffers to
``tpu_sync.api.torch.weight_synchronizer.WeightSynchronizer``, publishes
``WorkUnitMetadata`` with NUMA-local NIC striping, and commits incoming weight
generations in place on ``h2d(uuid)``.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

import torch
from vllm.utils.network_utils import get_ip

from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.weight_sync.manifest_generator import (
    FP4_PACKED_DTYPE,
    SYNCABLE_DTYPES,
    generate_manifest_dict,
)
from vllm_torchtpu.weight_sync.weight_conversion import (
    TMP_KEY_PREFIX,
    validate_manifest,
)

__all__ = [
    "BoundVariable",
    "DEFAULT_RAIDEN_PARALLELISM",
    "RAIDEN_RL_AUTO_H2D_KEY",
    "RAIDEN_RL_BIND_IP_KEY",
    "RAIDEN_RL_PARALLELISM_KEY",
    "RAIDEN_RL_VERIFY_WEIGHTS_KEY",
    "RaidenSyncConfig",
    "RaidenWorkerSync",
    "collect_variables_from_manifest",
    "get_raiden_sync_config",
]

DOMAIN_EP = "ep"
DOMAIN_TP = "tp"
DOMAIN_REPLICATED = "replicated"

DEFAULT_RAIDEN_PARALLELISM = 4

RAIDEN_RL_AUTO_H2D_KEY = "tpu_raiden_rl_auto_h2d"
RAIDEN_RL_PARALLELISM_KEY = "tpu_raiden_rl_parallelism"
RAIDEN_RL_BIND_IP_KEY = "tpu_raiden_rl_bind_ip"
RAIDEN_RL_VERIFY_WEIGHTS_KEY = "tpu_raiden_rl_verify_weights"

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
            f"additional_config[{RAIDEN_RL_VERIFY_WEIGHTS_KEY!r}] must be a "
            f"bool, got {verify_weights!r}"
        )

    return RaidenSyncConfig(
        auto_h2d=auto_h2d,
        parallelism=parallelism,
        bind_ip=bind_ip,
        verify_weights=verify_weights,
    )


@dataclass
class BoundVariable:
    """Live TPU parameter bound to Raiden with its manifest-derived shard layout."""

    name: str
    tensor: torch.Tensor
    shard_dim: int | None
    num_shards: int
    shard_domain: str
    global_shape: tuple[int, ...]
    # True when `tensor` is a uint8 staging buffer for an fp4 parameter (see
    # `_stage_fp4`): Raiden writes the staging bytes, `finalize_staged` copies
    # them into the parameter.
    staged_fp4: bool = False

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
    parallel_config: Any = None,
    model_config: Any = None,
    vllm_config: Any = None,
    tp_size: int | None = None,
    dp_size: int | None = None,
    ep_size: int | None = None,
) -> list[BoundVariable]:
    """Derive bindable Raiden variables directly from the weight_mapping manifest."""
    if manifest is None:
        manifest_dict = generate_manifest_dict(
            model,
            parallel_config=parallel_config,
            model_config=model_config,
            vllm_config=vllm_config,
            tp_size=tp_size,
            dp_size=dp_size,
            ep_size=ep_size,
        )
    else:
        manifest_dict = validate_manifest(manifest)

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

    out: list[BoundVariable] = []
    seen_ptrs: dict[int, str] = {}
    seen_names: dict[str, str] = {}

    for rule in manifest_dict["rules"]:
        real_targets = [
            k for k in rule["target_keys"] if not k.startswith(TMP_KEY_PREFIX)
        ]
        if not real_targets:
            continue
        sharding: list[str | None] = rule.get("sharding") or []
        sharded_axes = [(i, ax) for i, ax in enumerate(sharding) if ax is not None]
        if len(sharded_axes) > 1:
            raise NotImplementedError(
                f"{real_targets}: multi-axis sharding {sharding} is not "
                "supported by Raiden (expected at most one sharded axis)."
            )

        for target_key in real_targets:
            if target_key not in params_by_name:
                raise KeyError(
                    f"Manifest target key {target_key!r} not found in model parameters."
                )
            param = params_by_name[target_key]
            raw = param.data if isinstance(param, torch.nn.Parameter) else param
            if len(sharding) != raw.dim():
                raise ValueError(
                    f"{target_key}: manifest sharding rank {len(sharding)} != "
                    f"tensor rank {raw.dim()}."
                )

            if not target_key:
                raise ValueError("Manifest contains an empty target parameter key.")
            ptr = raw.data_ptr()
            if ptr != 0 and ptr in seen_ptrs:
                logger.info_once(
                    "[raiden_sync] Skipping tied parameter %s sharing buffer with %s.",
                    target_key,
                    seen_ptrs[ptr],
                )
                continue
            if target_key in seen_names:
                raise ValueError(f"Duplicate manifest target key {target_key!r}.")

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
                        f"{target_key}: unsupported manifest sharding axis "
                        f"{axis_name!r}."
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
            seen_names[var.name] = target_key
            out.append(var)

    out.sort(key=lambda v: v.name)
    return out


# |e2m1| for each 4-bit code; the sign is bit 3.
_FP4_ABS_VALUES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0) * 2


def _fp4_bytes_l1_sum(b: torch.Tensor) -> torch.Tensor:
    """float32 L1 sum of the fp4 values held in packed uint8 bytes.

    Sums the logical (unpacked, unscaled) 4-bit values, as tunix's
    `compute_checksums(packed_4bit=...)` does for the float8 byte view a
    source publishes, so source and destination totals compare.
    """
    if b.device.type != "tpu":
        codes = b.reshape(-1).to(torch.int64)
        lut = torch.tensor(_FP4_ABS_VALUES, dtype=torch.float64)
        total = lut[codes & 0x0F].sum() + lut[codes >> 4].sum()
        return total.to(torch.float32)
    # Lazy: keeps this package free of torch_tpu / JAX imports.
    from vllm_torchtpu.layers.adapter.fused_moe import (
        packed_fp4_bytes_l1_sum_torch,
    )

    return packed_fp4_bytes_l1_sum_torch(b)


def _fp4_to_bytes(t: torch.Tensor) -> torch.Tensor:
    """`float4_e2m1fn_x2` [..., N/2] -> uint8 [..., N/2] (same bytes), in a
    buffer of its own."""
    if t.device.type != "tpu":
        return t.view(torch.uint8).clone()
    from vllm_torchtpu.layers.adapter.fused_moe import fp4_to_packed_bytes_torch

    return fp4_to_packed_bytes_torch(t)


def _bytes_to_fp4(b: torch.Tensor) -> torch.Tensor:
    if b.device.type != "tpu":
        return b.clone().view(FP4_PACKED_DTYPE)
    from vllm_torchtpu.layers.adapter.fused_moe import packed_bytes_to_fp4_torch

    return packed_bytes_to_fp4_torch(b)


def _stage_fp4(
    variables: list[BoundVariable],
    previous: list[BoundVariable] | None = None,
) -> list[BoundVariable]:
    """Swap each fp4 variable's tensor for a uint8 staging buffer.

    torch_tpu backs a `float4_e2m1fn_x2` tensor with a storage that reports
    twice its bytes, which tpu_sync refuses to bind ("does not span its entire
    base storage"). A uint8 buffer with the same [.., N/2] bytes spans its
    storage and matches what the source publishes for a 4-bit leaf (its
    float8 byte view), so Raiden binds that instead.

    A re-bind reuses the staging buffers in `previous` (same name and shape)
    so their pointers, and the Raiden binding, stay put. Their bytes already
    equal the parameter's: `finalize_staged` builds the parameter from them.
    """
    reuse = {
        v.name: v.tensor
        for v in previous or ()
        if v.staged_fp4 and v.tensor.data_ptr() != 0
    }
    out = []
    for v in variables:
        if v.tensor.dtype == FP4_PACKED_DTYPE:
            staging = reuse.get(v.name)
            if staging is None or tuple(staging.shape) != tuple(v.tensor.shape):
                staging = _fp4_to_bytes(v.tensor)
            v = BoundVariable(
                name=v.name,
                tensor=staging,
                shard_dim=v.shard_dim,
                num_shards=v.num_shards,
                shard_domain=v.shard_domain,
                global_shape=v.global_shape,
                staged_fp4=True,
            )
        out.append(v)
    return out


def _l1_sum(v: BoundVariable, param: torch.Tensor | None = None) -> torch.Tensor:
    """L1 of what the model serves: for a staged fp4 variable, the installed
    parameter (its bytes), not the staging buffer Raiden writes."""
    if v.staged_fp4:
        src = v.tensor if param is None else _fp4_to_bytes(param.detach())
        return _fp4_bytes_l1_sum(src.detach())
    return v.tensor.detach().abs().sum(dtype=torch.float32)


def _logical_numel(v: BoundVariable) -> int:
    """Element count, with two fp4 values per staged byte."""
    return v.tensor.numel() * (2 if v.staged_fp4 else 1)


_DIGEST_MOD = 65521
_DIGEST_LAYERS = (0, 39)
_DIGEST_LEAVES = (
    "w13_weight",
    "w2_weight",
    "w13_weight_scale_inv",
    "w2_weight_scale_inv",
)
# Twice the signed e2m1 value of each 4-bit code (integers, so sums are exact).
_E2M1_X2 = (0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12)


def _position_digest(
    values: Any, offset: int, *, doubled: bool
) -> tuple[float, float, int]:
    """(L1, P, n) of flat `values` at global flat offset `offset`:
    L1 = sum |v|, P = sum ((i % 65521) + 1) * v over global index i."""
    import numpy as np

    n = int(values.size)
    w = (np.arange(offset, offset + n, dtype=np.int64) % _DIGEST_MOD) + 1
    if doubled:  # int64 values holding 2 * v: exact
        l1 = float(np.abs(values).sum()) / 2
        pos = float(int((w * values).sum())) / 2
    else:
        v = values.astype(np.float64)
        l1 = float(np.abs(v).sum())
        pos = float((w * v).sum())
    return l1, pos, n


def _unpack_fp4_x2(b: Any) -> Any:
    """uint8 bytes [..., N/2] -> int64 2 * e2m1 values [..., N], low nibble
    first (even N)."""
    import numpy as np

    lut = np.asarray(_E2M1_X2, dtype=np.int64)
    return np.stack([lut[b & 0x0F], lut[b >> 4]], axis=-1).reshape(
        *b.shape[:-1], b.shape[-1] * 2
    )


def _get_ws_lib() -> Any:
    global _ws_lib
    if _ws_lib is None:
        from tpu_sync.api.torch import weight_synchronizer as ws_mod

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
    return "" if (not sep or host in _WILDCARD_HOSTS) else _format_host(host)


def _validate_topology(tp_rank: int, tp_size: int, dp_rank: int, dp_size: int) -> None:
    if tp_size < 1 or dp_size < 1:
        raise ValueError(
            f"tp_size and dp_size must be >= 1, got ({tp_size}, {dp_size})."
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
    allowed = {torch.uint8} if var.staged_fp4 else SYNCABLE_DTYPES
    if t.dtype not in allowed:
        raise ValueError(f"{var.name}: unsupported tensor dtype {t.dtype}.")
    if not t.is_contiguous() or t.storage_offset() != 0:
        raise ValueError(
            f"{var.name}: expected contiguous root view (offset={t.storage_offset()})"
        )
    if t.dim() < 1 or t.numel() == 0:
        raise ValueError(f"{var.name}: empty or 0-D tensor {tuple(t.shape)}")
    if t.data_ptr() == 0:
        raise ValueError(f"{var.name}: unmaterialized tensor (data_ptr=0)")


class RaidenWorkerSync:
    """Per-worker live parameter binding and metadata publisher for Raiden."""

    def __init__(
        self,
        job_name: str,
        *,
        worker_index: int = 0,
        tp_rank: int = 0,
        tp_size: int = 1,
        dp_rank: int = 0,
        dp_size: int = 1,
        parallelism: int = DEFAULT_RAIDEN_PARALLELISM,
        bind_ip: str | None = None,
        auto_h2d: bool = True,
    ) -> None:
        self.job_name = job_name
        self.worker_index = int(worker_index)
        if self.worker_index < 0:
            raise ValueError(f"worker_index must be >= 0, got {self.worker_index}.")
        self.tp_rank = int(tp_rank)
        self.tp_size = int(tp_size)
        self.dp_rank = int(dp_rank)
        self.dp_size = int(dp_size)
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
        self._installs = 0
        self._bound_specs: list[tuple[tuple[int, ...], torch.dtype]] = []
        self._sync: Any = None

    def matches_binding(
        self,
        *,
        job_name: str,
        worker_index: int,
        tp_rank: int,
        tp_size: int,
        dp_rank: int,
        dp_size: int,
        parallelism: int,
        bind_ip: str | None = None,
        auto_h2d: bool = True,
    ) -> bool:
        norm_bind_ip = (bind_ip or "").strip() or None
        return (
            self.job_name,
            self.worker_index,
            self.tp_rank,
            self.tp_size,
            self.dp_rank,
            self.dp_size,
            self._parallelism,
            self._bind_ip,
            self._auto_h2d,
        ) == (
            job_name,
            int(worker_index),
            int(tp_rank),
            int(tp_size),
            int(dp_rank),
            int(dp_size),
            int(parallelism),
            norm_bind_ip,
            bool(auto_h2d),
        )

    @property
    def bound(self) -> bool:
        return self._sync is not None and bool(self.variables)

    def _validate_variable_shards(self, variables: list[BoundVariable]) -> None:
        ep_size_phys = self.dp_size * self.tp_size
        for v in variables:
            if v.shard_dim is None:
                continue
            expected = ep_size_phys if v.shard_domain == DOMAIN_EP else self.tp_size
            if v.num_shards != expected:
                raise NotImplementedError(
                    f"{v.name}: {v.shard_domain.upper()} shard count {v.num_shards} "
                    f"does not match worker size {expected} "
                    f"(dp={self.dp_size}, tp={self.tp_size})."
                )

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
            parallel_config=parallel_config,
            model_config=model_config,
            vllm_config=vllm_config,
            tp_size=self.tp_size,
            dp_size=self.dp_size,
        )
        variables = _stage_fp4(variables, self.variables)
        for v in variables:
            _check_bindable(v)
        self._validate_variable_shards(variables)
        tensors = [v.tensor for v in variables]

        nbytes = sum(t.numel() * t.element_size() for t in tensors)
        ptrs = [t.data_ptr() for t in tensors]
        specs = [(tuple(t.shape), t.dtype) for t in tensors]
        if self._sync is not None and specs != self._bound_specs:
            self.shutdown()

        if self._sync is None:
            logger.info(
                "[raiden_sync] %s[dp=%d/%d,tp=%d/%d]: binding %d weight tensors "
                "(%.2f GiB local).",
                self.job_name,
                self.dp_rank,
                self.dp_size,
                self.tp_rank,
                self.tp_size,
                len(tensors),
                nbytes / 2**30,
            )
            self._sync = ws_lib.WeightSynchronizer(
                [[t] for t in tensors],
                local_port=0,
                parallelism=self._parallelism,
                listener_port=0,
                bind_ip=self._bind_ip.strip("[]") if self._bind_ip else None,
                # Safe only while serving is paused before trainer H2H begins
                # and synced before resume. Note: with auto_h2d=True (default),
                # tpu_sync may DMA as soon as H2H finishes (before raiden_h2d()
                # checks _weight_update_active), so the orchestrator must pause
                # inference prior to triggering trainer transfer.
                unsafe_skip_buffer_lock=True,
                auto_h2d=self._auto_h2d,
                # Local 1-chip synchronizer uses local shard index [0]; global
                # [ep_rank]/[tp_rank] indices are published in variable_dicts().
                global_shard_indices=[0],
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

    def shutdown(self) -> None:
        sync = self._sync
        self._sync = None
        self.variables = []
        self._bound_model = None
        self._bound_ptrs = []
        self._bound_specs = []
        if sync is not None:
            sync.shutdown()

    def _require(self, op: str) -> Any:
        if self._sync is None:
            raise RuntimeError(f"{self.job_name}: bind() must run before {op}.")
        return self._sync

    def _check_bound_ptrs_unchanged(self) -> None:
        params_by_name = (
            dict(self._bound_model.named_parameters(remove_duplicate=False))
            if self._bound_model is not None
            else {}
        )
        for v, expected_ptr in zip(self.variables, self._bound_ptrs, strict=True):
            tensor_ptr = v.tensor.data_ptr()
            # Raiden owns only a staged fp4 parameter's staging buffer;
            # `finalize_staged` copies it into the parameter.
            live_obj = None if v.staged_fp4 else params_by_name.get(v.name)
            live_ptr = (
                (
                    live_obj.data
                    if isinstance(live_obj, torch.nn.Parameter)
                    else live_obj
                ).data_ptr()
                if live_obj is not None
                else tensor_ptr
            )
            if tensor_ptr != expected_ptr or live_ptr != expected_ptr:
                cur = live_ptr if live_ptr != expected_ptr else tensor_ptr
                raise RuntimeError(
                    f"{self.job_name}: parameter {v.name!r} storage pointer changed "
                    f"since bind() (bound={expected_ptr:#x}, current={cur:#x}); "
                    "call bind() again before h2d()."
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
        self._check_bound_ptrs_unchanged()
        t0 = time.monotonic()
        sync.wait_for_transfer_completion(uuid)
        if not self._auto_h2d:
            sync.h2d()
        # Whole-device sync is required: PyTorch tensor events do not track
        # out-of-band Raiden DMA writes, so synchronize_tensors would not cover them.
        from vllm_torchtpu.utils import synchronize_device

        synchronize_device()
        self.finalize_staged()
        logger.info(
            "[raiden_sync] %s: h2d complete in %.2fs (uuid=%s).",
            self.job_name,
            time.monotonic() - t0,
            uuid,
        )

    def finalize_staged(self, *, max_retries: int = 3) -> None:
        """Install the staged fp4 bytes into their parameters.

        Runs after the h2d wait and device sync, and again from
        `finish_weight_update`, before serving resumes. The staging bytes are
        converted to `float4_e2m1fn_x2` and copied into each parameter in
        place, so parameters keep their storage. The staging buffers Raiden
        writes do not move, so the binding stays valid.

        Raiden writes the staging buffers out of band, so after installing,
        the parameter bytes are compared with the staging bytes on device; a
        mismatch (a DMA still landing) is re-installed, and raises if it
        persists.
        """
        staged = [v for v in self.variables if v.staged_fp4]
        if not staged:
            return
        if self._bound_model is None:
            raise RuntimeError(f"{self.job_name}: no bound model to finalize.")
        t0 = time.monotonic()
        pending = staged
        retries = 0
        while True:
            self._install_staged(pending)
            pending = self._staged_mismatches(pending)
            if not pending:
                break
            if retries >= max_retries:
                raise RuntimeError(
                    f"{self.job_name}: {len(pending)} fp4 parameters still differ "
                    f"from their staging bytes after {retries} retries "
                    f"(e.g. {pending[0].name})."
                )
            retries += 1
            from vllm_torchtpu.utils import synchronize_device

            synchronize_device()
            time.sleep(0.05 * retries)
        log = logger.warning if retries else logger.info
        self._installs += 1
        log(
            "[raiden_sync] %s: installed %d staged fp4 tensors in %.3fs (%d retries).",
            self.job_name,
            len(staged),
            time.monotonic() - t0,
            retries,
        )

    def log_expert_digests(self, tag: str) -> None:
        """Log position-sensitive digests of layers 0 and 39's routed experts,
        read back from the installed parameters (VTT_RAIDEN_DIGEST=1).

        Per local EP shard, with its global expert offset: fp4 weights over
        their logical (unpacked, unscaled) values, scales as stored; global
        row-major flat index. Sum the ranks to compare with the source.
        """
        if self._bound_model is None:
            return
        from vllm_torchtpu.utils import ep_rank as compute_ep_rank

        ep_rank = compute_ep_rank(
            dp_rank=self.dp_rank, tp_rank=self.tp_rank, tp_size=self.tp_size
        )
        params = dict(self._bound_model.named_parameters(remove_duplicate=False))
        for name, p in params.items():
            leaf = name.rsplit(".", 1)[-1]
            if leaf not in _DIGEST_LEAVES or ".routed_experts." not in name:
                continue
            if not any(f".layers.{i}.mlp." in name for i in _DIGEST_LAYERS):
                continue
            t = p.detach()
            if t.dtype == FP4_PACKED_DTYPE:
                vals = _unpack_fp4_x2(_fp4_to_bytes(t).cpu().numpy())
                doubled = True
            else:
                vals = t.float().cpu().numpy()
                doubled = False
            e_loc = vals.shape[0]
            per_expert = int(vals[0].size)
            e0 = ep_rank * e_loc
            l1, pos, n = _position_digest(
                vals.reshape(-1), e0 * per_expert, doubled=doubled
            )
            logger.info(
                "[raiden_digest] tag=%s install=%d ep_rank=%d e0=%d %s full "
                "L1=%.17g P=%.17g n=%d",
                tag,
                self._installs,
                ep_rank,
                e0,
                name,
                l1,
                pos,
                n,
            )
            if e0 == 0:
                l1, pos, n = _position_digest(vals[0].reshape(-1), 0, doubled=doubled)
                logger.info(
                    "[raiden_digest] tag=%s install=%d ep_rank=%d e0=0 %s "
                    "expert0 L1=%.17g P=%.17g n=%d",
                    tag,
                    self._installs,
                    ep_rank,
                    name,
                    l1,
                    pos,
                    n,
                )

    def dump_installed(self, root: str, *, round_index: int, scope: str = "all") -> str:
        """Write this rank's bound tensors, as installed, to
        `<root>/round<N>/rank<tp_rank>.pt` plus a JSON manifest (debug).

        Staged fp4 experts are read back from the parameter (uint8 bytes of
        `float4_e2m1fn_x2`, low nibble = even N); others as stored. With scope
        "experts", only routed experts, their scales and the non-layer tensors
        (embeddings, lm_head, final norm) are written.
        """
        import json
        import os

        if self._bound_model is None:
            raise RuntimeError(f"{self.job_name}: bind() must run before a dump.")
        out_dir = os.path.join(root, f"round{round_index}")
        os.makedirs(out_dir, exist_ok=True)
        params = dict(self._bound_model.named_parameters(remove_duplicate=False))
        tensors: dict[str, torch.Tensor] = {}
        entries = []
        t0 = time.monotonic()
        for v in self.variables:
            if scope == "experts" and not (
                ".routed_experts." in v.name or ".layers." not in v.name
            ):
                continue
            param = params.get(v.name)
            src = v.tensor if param is None else param.detach()
            if src.dtype == FP4_PACKED_DTYPE:
                data = _fp4_to_bytes(src).cpu()
                kind = "fp4_x2_bytes"
            else:
                data = src.cpu()
                kind = "raw"
            tensors[v.name] = data.contiguous()
            entries.append(
                {
                    "name": v.name,
                    "kind": kind,
                    "dtype": str(data.dtype),
                    "param_dtype": str(src.dtype),
                    "shape": list(data.shape),
                    "global_shape": list(v.global_shape),
                    "shard_dim": v.shard_dim,
                    "num_shards": v.num_shards,
                    "shard_domain": v.shard_domain,
                    "staged_fp4": v.staged_fp4,
                }
            )
        from vllm_torchtpu.utils import ep_rank as compute_ep_rank

        manifest = {
            "job_name": self.job_name,
            "round": round_index,
            "scope": scope,
            "tp_rank": self.tp_rank,
            "tp_size": self.tp_size,
            "dp_rank": self.dp_rank,
            "dp_size": self.dp_size,
            "ep_rank": compute_ep_rank(
                dp_rank=self.dp_rank, tp_rank=self.tp_rank, tp_size=self.tp_size
            ),
            "tensors": entries,
        }
        base = os.path.join(out_dir, f"rank{self.tp_rank}")
        torch.save(tensors, base + ".pt.tmp")
        os.replace(base + ".pt.tmp", base + ".pt")
        with open(base + ".json", "w") as f:
            json.dump(manifest, f, indent=1)
        logger.warning(
            "[raiden_dump] %s: wrote %d tensors (round %d) to %s.pt in %.1fs.",
            self.job_name,
            len(entries),
            round_index,
            base,
            time.monotonic() - t0,
        )
        return base

    def load_dump(self, path: str) -> int:
        """Install a `dump_installed` rank file into the bound model (debug).
        Returns the number of tensors installed."""
        if self._bound_model is None:
            raise RuntimeError(f"{self.job_name}: bind() must run before a load.")
        tensors = torch.load(path, map_location="cpu")
        params = dict(self._bound_model.named_parameters(remove_duplicate=False))
        n = 0
        with torch.no_grad():
            for name, data in tensors.items():
                param = params[name]
                if param.dtype == FP4_PACKED_DTYPE:
                    new = _bytes_to_fp4(data.to(param.device))
                else:
                    new = data.to(device=param.device, dtype=param.dtype)
                if tuple(new.shape) != tuple(param.shape):
                    raise RuntimeError(
                        f"{name}: dump {tuple(new.shape)} != "
                        f"param {tuple(param.shape)}."
                    )
                if param.device.type == "tpu" or param.dtype != FP4_PACKED_DTYPE:
                    param.data.copy_(new)
                else:
                    param.data.view(torch.uint8).copy_(new.view(torch.uint8))
                n += 1
        if any(p.device.type == "tpu" for p in params.values()):
            from vllm_torchtpu.utils import synchronize_device

            synchronize_device()
        return n

    def _install_staged(self, staged: list[BoundVariable]) -> None:
        assert self._bound_model is not None
        params = dict(self._bound_model.named_parameters(remove_duplicate=False))
        updated = []
        with torch.no_grad():
            for v in staged:
                param = params[v.name]
                new = _bytes_to_fp4(v.tensor)
                if tuple(new.shape) != tuple(param.shape) or new.dtype != param.dtype:
                    raise RuntimeError(
                        f"{v.name}: staged fp4 {tuple(new.shape)} {new.dtype} != "
                        f"parameter {tuple(param.shape)} {param.dtype}."
                    )
                # In place: the parameter keeps its storage, so nothing that
                # holds it (or its device buffer) can go stale, and no
                # parameter-sized buffers are freed and reused every round.
                ptr = param.data_ptr()
                if param.device.type == "tpu":
                    param.data.copy_(new)
                else:  # CPU has no fp4 copy kernel; same bytes via uint8.
                    param.data.view(torch.uint8).copy_(new.view(torch.uint8))
                if param.data_ptr() != ptr:
                    raise RuntimeError(f"{v.name}: in-place fp4 install moved storage.")
                updated.append(param.data)
        if any(t.device.type == "tpu" for t in updated):
            from vllm_torchtpu.utils import synchronize_tensors

            synchronize_tensors(updated, wait=True)

    def _staged_mismatches(self, staged: list[BoundVariable]) -> list[BoundVariable]:
        """Staged variables whose parameter bytes differ from the staging."""
        assert self._bound_model is not None
        params = dict(self._bound_model.named_parameters(remove_duplicate=False))
        with torch.no_grad():
            return [
                v
                for v in staged
                if not torch.equal(_fp4_to_bytes(params[v.name].data), v.tensor)
            ]

    def metrics(self) -> dict[str, Any]:
        return dict(self._sync.get_metrics()) if self._sync is not None else {}

    def checksums(self, sample: int = 3) -> dict[str, float | int]:
        if not self.variables:
            return {
                "__grand_total__": 0.0,
                "__tensor_count__": 0,
                "__element_count__": 0,
            }
        params = (
            dict(self._bound_model.named_parameters(remove_duplicate=False))
            if self._bound_model is not None
            else {}
        )
        per_tensor = (
            torch.stack([_l1_sum(v, params.get(v.name)) for v in self.variables])
            .cpu()
            .tolist()
        )
        out: dict[str, float | int] = {
            v.name: float(val)
            for v, val in zip(self.variables[:sample], per_tensor[:sample])
        }
        out["__grand_total__"] = float(math.fsum(per_tensor))
        out["__tensor_count__"] = len(self.variables)
        # tunix counts a 4-bit byte view as two values per element.
        out["__element_count__"] = int(sum(_logical_numel(v) for v in self.variables))
        return out

    def describe(self) -> str:
        lines = [
            f"{self.job_name}[dp={self.dp_rank}/{self.dp_size},"
            f"tp={self.tp_rank}/{self.tp_size}] {len(self.variables)} variables"
        ]
        for v in self.variables:
            lines.append(
                f"  {v.name}: local={tuple(v.tensor.shape)} global={v.global_shape} "
                f"domain={v.shard_domain} dim={v.shard_dim} dtype={v.tensor.dtype}"
            )
        return "\n".join(lines)

    def variable_dicts(self) -> list[dict[str, Any]]:
        from vllm_torchtpu.utils import ep_rank as compute_ep_rank

        ep_rank = compute_ep_rank(
            dp_rank=self.dp_rank, tp_rank=self.tp_rank, tp_size=self.tp_size
        )
        ep_axis = _EP_COMBINED_AXIS if self.dp_size > 1 else _TP_AXIS
        out: list[dict[str, Any]] = []
        for idx, v in enumerate(self.variables):
            ndim = len(v.global_shape)
            mesh_shape = [1] * ndim
            sharding_spec = [""] * ndim
            global_shard_indices = [0]
            if v.shard_dim is not None:
                mesh_shape[v.shard_dim] = v.num_shards
                if v.shard_domain == DOMAIN_EP:
                    sharding_spec[v.shard_dim] = ep_axis
                    global_shard_indices = [ep_rank]
                else:
                    sharding_spec[v.shard_dim] = _TP_AXIS
                    global_shard_indices = [self.tp_rank]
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
                    "global_shard_indices": global_shard_indices,
                }
            )
        return out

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
