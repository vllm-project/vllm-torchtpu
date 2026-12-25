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
"""Load-time configurable FP8 for selected unquantized TPU Linear layers."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from fnmatch import fnmatchcase
from typing import TYPE_CHECKING, Any, cast

import torch
from vllm.config import VllmConfig
from vllm.model_executor.layers.quantization.base_config import QuantizationConfig

from vllm_torchtpu.layers.adapter.linear_common import KEEP_VLLM_LAYOUT_ATTR
from vllm_torchtpu.layers.adapter.quantization.configs import VllmQuantConfig
from vllm_torchtpu.layers.core.quantization import _safe_inverse_scale, quantize_tensor
from vllm_torchtpu.logger import init_logger

if TYPE_CHECKING:
    from collections.abc import Sequence

    from vllm.model_executor.models.utils import WeightsMapper

    from vllm_torchtpu.layers.adapter.quantization.configs import TpuLinear
    from vllm_torchtpu.layers.adapter.quantization.fp8 import VllmFp8LinearMethodTPU


logger = init_logger(__name__)


def _validate_w8a16_max_rows(value: object, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{field_name} must be a non-negative integer")
    return value


@dataclass
class OnlineFp8Policy:
    targets: list[str]
    exclude: list[str]
    weight_scheme: str = "per_channel"
    weight_block_size: tuple[int, int] | None = None
    w8a16_max_rows: int | None = None
    w8a16_max_rows_overrides: dict[str, int] = field(default_factory=dict)
    matched: set[str] = field(default_factory=set)
    matched_w8a16_overrides: set[str] = field(default_factory=set)
    selected: dict[str, list[str]] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, value: dict[str, Any] | None) -> OnlineFp8Policy | None:
        if value is None:
            return None
        if not isinstance(value, dict):
            raise ValueError("tpu_online_fp8 must be an object")
        unknown = set(value) - {
            "enabled",
            "weight_scheme",
            "weight_block_size",
            "w8a16_max_rows",
            "w8a16_max_rows_overrides",
            "targets",
            "exclude",
        }
        if unknown:
            raise ValueError(f"Unknown tpu_online_fp8 fields: {sorted(unknown)}")
        enabled = value.get("enabled", False)
        if not isinstance(enabled, bool):
            raise ValueError("tpu_online_fp8.enabled must be a boolean")
        if not enabled:
            return None
        scheme = value.get("weight_scheme", "per_channel")
        if scheme not in ("per_channel", "per_tensor", "per_block"):
            raise ValueError(
                "tpu_online_fp8.weight_scheme must be "
                "per_channel, per_tensor, or per_block"
            )
        block = value.get("weight_block_size")
        if scheme == "per_block":
            if (
                not isinstance(block, list)
                or len(block) != 2
                or any(type(v) is not int or v <= 0 for v in block)
            ):
                raise ValueError(
                    "tpu_online_fp8.weight_block_size requires "
                    "two positive integers [N_out, K_in]"
                )
            if block[1] % 128:
                raise ValueError(
                    "Online FP8 K block size must be a multiple "
                    "of 128 for TPU projection kernels"
                )
            block = tuple(block)
        elif "weight_block_size" in value:
            raise ValueError("weight_block_size is only valid for per_block")
        w8a16_max_rows = (
            _validate_w8a16_max_rows(
                value["w8a16_max_rows"], "tpu_online_fp8.w8a16_max_rows"
            )
            if "w8a16_max_rows" in value
            else None
        )
        raw_overrides = value.get("w8a16_max_rows_overrides", {})
        if not isinstance(raw_overrides, dict):
            raise ValueError(
                "tpu_online_fp8.w8a16_max_rows_overrides must be an object "
                "mapping exact names or fnmatch patterns to non-negative integers"
            )
        w8a16_max_rows_overrides: dict[str, int] = {}
        for pattern, max_rows in raw_overrides.items():
            if not isinstance(pattern, str) or not pattern or pattern.startswith("re:"):
                raise ValueError(
                    "tpu_online_fp8.w8a16_max_rows_overrides keys must be "
                    "nonempty exact names or fnmatch patterns"
                )
            w8a16_max_rows_overrides[pattern] = _validate_w8a16_max_rows(
                max_rows, f"tpu_online_fp8.w8a16_max_rows_overrides[{pattern!r}]"
            )
        if scheme == "per_block" and (
            (w8a16_max_rows or 0) > 0
            or any(v > 0 for v in w8a16_max_rows_overrides.values())
        ):
            raise ValueError(
                "tpu_online_fp8.w8a16_max_rows and w8a16_max_rows_overrides must be "
                "0 or omitted for per_block: blockwise FP8 weights always run W8A8"
            )
        targets = value.get("targets", [])
        exclude = value.get("exclude", [])
        for name, patterns in (("targets", targets), ("exclude", exclude)):
            if not isinstance(patterns, list) or any(
                not isinstance(p, str) or not p or p.startswith("re:") for p in patterns
            ):
                raise ValueError(
                    f"tpu_online_fp8.{name} requires a list of "
                    "nonempty exact names or fnmatch patterns"
                )
        if not targets:
            raise ValueError("tpu_online_fp8.targets must not be empty")
        return cls(
            list(dict.fromkeys(targets)),
            list(dict.fromkeys(exclude)),
            scheme,
            block,
            w8a16_max_rows=w8a16_max_rows,
            w8a16_max_rows_overrides=w8a16_max_rows_overrides,
        )

    def apply_mapper(self, mapper: WeightsMapper) -> None:
        self.targets = mapper.apply_list(self.targets)
        self.exclude = mapper.apply_list(self.exclude)
        if not self.w8a16_max_rows_overrides:
            return
        remapped: dict[str, int] = {}
        for pattern, max_rows in self.w8a16_max_rows_overrides.items():
            for mapped in mapper.apply_list([pattern]):
                if mapped in remapped and remapped[mapped] != max_rows:
                    raise ValueError(
                        "Conflicting tpu_online_fp8.w8a16_max_rows_overrides "
                        f"after weight-name mapping for {mapped!r}: "
                        f"{remapped[mapped]} vs {max_rows}"
                    )
                remapped[mapped] = max_rows
        self.w8a16_max_rows_overrides = remapped

    def select(
        self, prefix: str, packed_mapping: dict[str, list[str]]
    ) -> tuple[bool, list[str]]:
        parent, _, leaf = prefix.rpartition(".")
        aliases = [
            f"{parent}.{part}" if parent else part
            for part in packed_mapping.get(leaf, [leaf])
        ]
        choices = []
        for alias in aliases:
            names = (prefix, alias)
            hits = {p for p in self.targets if any(fnmatchcase(n, p) for n in names)}
            self.matched.update(hits)
            excluded = any(fnmatchcase(n, p) for n in names for p in self.exclude)
            choices.append(bool(hits) and not excluded)
        if any(choices) and not all(choices):
            raise ValueError(
                f"Partial fused-layer online FP8 selection: {prefix}; "
                f"select or exclude all of {aliases}"
            )
        return all(choices), aliases

    def resolve_w8a16_max_rows(self, prefix: str, aliases: Sequence[str]) -> int | None:
        """Return the configured w8a16_max_rows for a selected layer, or None.

        Overlapping patterns with different values raise rather than depending
        on JSON key order, matching `VllmConfig.compute_hash`'s sorted keys.
        """
        if not self.w8a16_max_rows_overrides:
            return self.w8a16_max_rows
        alias_values: list[int | None] = []
        alias_hits: dict[str, dict[str, int]] = {}
        for alias in aliases:
            names = (prefix, alias)
            hits = {
                pattern: max_rows
                for pattern, max_rows in self.w8a16_max_rows_overrides.items()
                if any(fnmatchcase(n, pattern) for n in names)
            }
            self.matched_w8a16_overrides.update(hits)
            distinct = set(hits.values())
            if len(distinct) > 1:
                raise ValueError(
                    f"Conflicting w8a16_max_rows_overrides for {prefix}: "
                    f"{dict(sorted(hits.items()))}"
                )
            alias_values.append(next(iter(distinct)) if distinct else None)
            if hits:
                alias_hits[alias] = dict(sorted(hits.items()))
        if len(set(alias_values)) > 1:
            raise ValueError(
                "Conflicting or partial fused-layer w8a16_max_rows_overrides "
                f"for {prefix}: {alias_hits}; match all of {list(aliases)} "
                "with the same value"
            )
        override = alias_values[0] if alias_values else None
        return self.w8a16_max_rows if override is None else override


def attach_online_fp8[QuantConfigT: QuantizationConfig | None](
    config: QuantConfigT, vllm_config: VllmConfig
) -> QuantConfigT:
    """Keep the checkpoint config intact; attach independent per-model state."""
    policy = OnlineFp8Policy.from_dict(
        cast("dict[str, Any]", vllm_config.additional_config).get("tpu_online_fp8")
    )
    if policy is not None:
        if not isinstance(config, VllmQuantConfig) or config.get_name() not in (
            "fp8",
            "modelopt_fp4",
            "modelopt_mixed",
        ):
            raise ValueError(
                "tpu_online_fp8 supports FP8 and ModelOpt NVFP4/MIXED_PRECISION "
                "checkpoint configurations"
            )
        config.online_fp8_policy = policy
    return config


def map_online_fp8(config: VllmQuantConfig, mapper: WeightsMapper) -> None:
    policy = config.online_fp8_policy
    if policy is not None:
        policy.apply_mapper(mapper)


def validate_online_fp8(
    model: torch.nn.Module, config: QuantizationConfig | None
) -> None:
    """Audit once after loading, before compilation or accepting requests."""
    if not isinstance(config, VllmQuantConfig):
        return
    policy = config.online_fp8_policy
    if policy is None:
        return
    validated = set()
    for name, layer in model.named_modules():
        prefix = getattr(layer, "prefix", name)
        selected, aliases = policy.select(prefix, config.packed_modules_mapping)
        if not selected:
            continue
        method = getattr(layer, "quant_method", None)
        if not getattr(method, "online_fp8", False):
            raise ValueError(
                f"Online FP8 target {prefix} bypassed quantization "
                "dispatch or is an unsupported module"
            )
        if not getattr(layer, "_tpu_online_fp8_processed", False):
            raise ValueError(f"Online FP8 target {prefix} was not processed")
        layer = cast("TpuLinear", layer)
        method = cast("VllmFp8LinearMethodTPU", method)
        weight, scale = layer.weight, layer.weight_scale
        keep_layout = getattr(layer, KEEP_VLLM_LAYOUT_ATTR, False)
        n_out = weight.shape[0] if keep_layout else weight.shape[1]
        k_in = weight.shape[1] if keep_layout else weight.shape[0]
        if policy.weight_scheme == "per_tensor":
            expected_shape = (1,)
            expected_block = (n_out, k_in)
        elif policy.weight_scheme == "per_block":
            assert policy.weight_block_size is not None
            block_n, block_k = policy.weight_block_size
            if n_out % block_n or k_in % block_k:
                raise ValueError(f"Invalid online FP8 block size for {prefix}")
            expected_shape = (1, k_in // block_k, 1, n_out)
            expected_block = (block_n, block_k)
        else:
            expected_shape = (n_out,)
            expected_block = (1, k_in)
        if (
            weight.dtype != torch.float8_e4m3fn
            or scale.dtype != torch.float32
            or scale.shape != expected_shape
            or layer.weight_block_size != expected_block
        ):
            raise ValueError(f"Invalid online FP8 runtime format for {prefix}")
        expected_w8a16 = policy.resolve_w8a16_max_rows(prefix, aliases)
        if policy.weight_scheme == "per_block":
            expected_w8a16 = 0
        actual_w8a16 = method.w8a16_max_rows
        if expected_w8a16 is not None and actual_w8a16 != expected_w8a16:
            raise ValueError(
                f"Invalid online FP8 w8a16_max_rows for {prefix}: "
                f"expected {expected_w8a16}, got {actual_w8a16}"
            )
        validated.add(prefix)
        logger.info(
            "TPU online FP8: %s",
            json.dumps(
                {
                    "module": prefix,
                    "checkpoint_aliases": aliases,
                    "checkpoint_dtype": "bfloat16",
                    "runtime_dtype": "float8_e4m3fn",
                    "weight_shape": list(weight.shape),
                    "scale_shape": list(scale.shape),
                    "weight_scheme": policy.weight_scheme,
                    "weight_block_size": list(expected_block),
                    "w8a16_max_rows": actual_w8a16,
                    "converted": True,
                }
            ),
        )
    unmatched = set(policy.targets) - policy.matched
    unmatched_overrides = (
        set(policy.w8a16_max_rows_overrides) - policy.matched_w8a16_overrides
    )
    missing = set(policy.selected) - validated
    if unmatched or unmatched_overrides or missing or not validated:
        raise ValueError(
            "Invalid online FP8 selection: "
            f"unmatched targets={sorted(unmatched)}, "
            f"unmatched w8a16_max_rows_overrides={sorted(unmatched_overrides)}, "
            f"unprocessed modules={sorted(missing)}, "
            f"converted={len(validated)}"
        )
    logger.info("TPU online FP8 validated %d runtime Linear layers", len(validated))


def quantize_online_fp8(
    weight: torch.Tensor, policy: OnlineFp8Policy
) -> tuple[torch.Tensor, torch.Tensor, tuple[int, int]]:
    """Quantize a loaded local [N, K] shard; expand only scales along N."""
    n_out, k_in = weight.shape
    scheme = policy.weight_scheme
    weight = weight.to(torch.float32)
    if scheme == "per_tensor":
        # Keep the matrix layout: flattening tens of millions of elements
        # into one TPU lane dimension makes load-time compilation expensive.
        abs_max = weight.abs().amax(dim=1, keepdim=True).amax(dim=0, keepdim=True)
        scale = abs_max * torch.tensor(
            1.0 / 448, dtype=torch.float32, device=weight.device
        )
        quantized = (weight * _safe_inverse_scale(scale)).clamp(-448, 448)
        return quantized.to(torch.float8_e4m3fn), scale.reshape(1), (n_out, k_in)
    if scheme == "per_channel":
        quantized, scale = quantize_tensor(weight, torch.float8_e4m3fn)
        return quantized, scale.reshape(n_out), (1, k_in)
    assert policy.weight_block_size is not None
    block_n, block_k = policy.weight_block_size
    if n_out % block_n or k_in % block_k:
        raise ValueError(
            f"Online FP8 block {policy.weight_block_size} must divide local "
            f"weight shape {(n_out, k_in)} after tensor-parallel sharding"
        )
    grid = weight.reshape(n_out // block_n, block_n, k_in // block_k, block_k).permute(
        0, 2, 1, 3
    )
    quantized, scale = quantize_tensor(
        grid.reshape(n_out // block_n, k_in // block_k, -1), torch.float8_e4m3fn
    )
    quantized = quantized.reshape(grid.shape).permute(0, 2, 1, 3).reshape(n_out, k_in)
    scale = scale.squeeze(-1).repeat_interleave(block_n, dim=0)
    scale = scale.t().unsqueeze(0).unsqueeze(2).contiguous()
    return quantized, scale, (block_n, block_k)
