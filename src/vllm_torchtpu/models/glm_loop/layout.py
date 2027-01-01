# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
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
"""GLM-Loop expanded-slot layout helpers (adapted from upstream vLLM PR #77220).

Changes from upstream vLLM PR #77220:
* Adds TPU-friendly ``compute_glm_loop_damp_beta`` avoiding ``AtenRmsNormAutograd``
  symbolic-shape issues under TorchDynamo/torch_tpu.
* Adds ``index_topk_pattern`` expansion, ``model.language_model.`` quantization
  exclusion expansion, strict ``indexer_types`` validation, and folded PP4
  stage-phase schedules.

A GLM-Loop checkpoint stores ``P + L + C`` physical decoder layers and executes
``P + K * L + C`` effective layer slots:

* prelude slots ``0 .. P-1``               -> physical ``0 .. P-1``
* cycle ``0`` slots ``P .. P+L-1``         -> physical ``P .. P+L-1``
* cycle ``1..K-1`` slots                   -> share physical ``P .. P+L-1``
* coda slots ``P+K*L .. P+K*L+C-1``        -> physical ``P+L .. P+L+C-1``
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from copy import deepcopy
from dataclasses import dataclass

import torch
import torch.nn as nn

GLM_LOOP_REQUIRED_INDEX_TOPK = 2048
GLM_LOOP_WINDOW_GRANULARITY = 128

# vLLM counts effective slots. Each folded PP4 middle stage owns both visits to
# the same physical layers so it can reuse its weights and index tables.
_GLM_LOOP_PP4_PHASES: dict[int, tuple[tuple[tuple[int, ...], ...], ...]] = {
    18: (
        ((0, 1, 2, 3),),
        ((4, 5), (10, 11)),
        ((6, 7, 8, 9), (12, 13, 14, 15)),
        ((16, 17),),
    ),
    106: (
        (tuple(range(26)),),
        (tuple(range(26, 40)), tuple(range(54, 68))),
        (tuple(range(40, 54)), tuple(range(68, 82))),
        (tuple(range(82, 106)),),
    ),
}

_VALID_INDEXER_TYPES = ("full", "shared")
_LAYER_RE = re.compile(r"^model\.layers\.(\d+)\.(.+)$")
_GATE_RE = re.compile(r"^(?:model\.)?loop_region_gate_1_(\d+)\.(weight|bias)$")
_EXCLUSION_LAYER_RE = re.compile(r"^(model\.)?(language_model\.)?layers\.(\d+)(\..*)?$")


def glm_loop_pp4_phases(
    rank: int, effective_layers: int
) -> tuple[tuple[int, ...], ...]:
    """Return effective slots in execution order on one folded PP4 stage."""
    return _GLM_LOOP_PP4_PHASES[effective_layers][rank]


def glm_loop_pp4_partition(effective_layers: int) -> tuple[int, ...]:
    """Return per-stage effective slot counts for folded PP4."""
    return tuple(
        sum(map(len, phases)) for phases in _GLM_LOOP_PP4_PHASES[effective_layers]
    )


def strip_language_model_prefix(name: str) -> str:
    """Rewrite ``model.language_model.*`` checkpoint keys to ``model.*``."""
    if name.startswith("model.language_model."):
        return "model." + name[len("model.language_model.") :]
    return name


def normalize_glm_loop_weight_name(name: str) -> str:
    """Normalize GLM-Loop checkpoint key prefixes and indexer projection names."""
    name = strip_language_model_prefix(name)
    if ".self_attn.indexers_proj." in name:
        name = name.replace(
            ".self_attn.indexers_proj.", ".self_attn.indexer.weights_proj."
        )
    return name


@dataclass(frozen=True)
class GlmLoopLayout:
    """Frozen effective-slot layout derived once from model config fields."""

    prelude_layers: int
    loop_layers: int
    cycles: int
    coda_layers: int
    physical_layers: int
    effective_layers: int
    first_cycle_start: int
    cycle_starts: tuple[int, ...]
    first_coda_slot: int
    effective_to_physical: tuple[int, ...]
    alias_pairs: tuple[tuple[int, int], ...]
    region_boundaries: tuple[int, ...]

    @property
    def first_loop_end(self) -> int:
        return self.first_cycle_start + self.loop_layers

    @property
    def coda_shift(self) -> int:
        """Coda checkpoint layers are shifted by ``(K - 1) * L`` on load."""
        return (self.cycles - 1) * self.loop_layers

    def is_cycle0_slot(self, slot: int) -> bool:
        return self.first_cycle_start <= slot < self.first_loop_end

    def cycle_index(self, slot: int) -> int:
        """0-based cycle owning ``slot`` (valid for loop slots)."""
        return (slot - self.first_cycle_start) // self.loop_layers


def _validate_glm_loop_config(config) -> tuple[int, int, int, int]:
    prelude = config.loop_prelude_layers
    loop_layers = config.loop_layers
    cycles = config.loop_cycles
    coda = config.loop_coda_layers
    if not (isinstance(prelude, int) and prelude >= 0):
        raise ValueError(f"loop_prelude_layers must be an int >= 0, got {prelude!r}")
    if not (isinstance(loop_layers, int) and loop_layers > 0):
        raise ValueError(f"loop_layers must be an int > 0, got {loop_layers!r}")
    if not (isinstance(cycles, int) and cycles >= 2):
        raise ValueError(f"loop_cycles must be an int >= 2, got {cycles!r}")
    if not (isinstance(coda, int) and coda >= 0):
        raise ValueError(f"loop_coda_layers must be an int >= 0, got {coda!r}")
    if config.loop_swa_window <= 0:
        raise ValueError(
            "GLM LoopLM requires loop_swa_window > 0 for the dual-bank "
            f"attention, got {config.loop_swa_window!r}"
        )
    return prelude, loop_layers, cycles, coda


def resolve_glm_loop_layout(config) -> GlmLoopLayout:
    """Build a ``GlmLoopLayout`` from config fields without mutating it."""
    prelude, loop_layers, cycles, coda = _validate_glm_loop_config(config)
    effective_layers = prelude + cycles * loop_layers + coda
    cycle_starts = tuple(prelude + cycle * loop_layers for cycle in range(cycles))
    first_coda_slot = prelude + cycles * loop_layers

    effective_to_physical = []
    for slot in range(effective_layers):
        if slot < prelude:
            effective_to_physical.append(slot)
        elif slot < first_coda_slot:
            effective_to_physical.append(prelude + (slot - prelude) % loop_layers)
        else:
            effective_to_physical.append(slot - (cycles - 1) * loop_layers)

    return GlmLoopLayout(
        prelude_layers=prelude,
        loop_layers=loop_layers,
        cycles=cycles,
        coda_layers=coda,
        physical_layers=prelude + loop_layers + coda,
        effective_layers=effective_layers,
        first_cycle_start=prelude,
        cycle_starts=cycle_starts,
        first_coda_slot=first_coda_slot,
        effective_to_physical=tuple(effective_to_physical),
        alias_pairs=tuple(
            (cycle_starts[cycle] + offset, prelude + offset)
            for cycle in range(1, cycles)
            for offset in range(loop_layers)
        ),
        region_boundaries=cycle_starts + (first_coda_slot,),
    )


def _expand_quantization_exclusions(config, layout: GlmLoopLayout) -> None:
    quant_config = getattr(config, "quantization_config", None)
    if not isinstance(quant_config, dict):
        return
    quant_config = deepcopy(quant_config)
    for key in ("ignored_layers", "modules_to_not_convert"):
        entries = quant_config.get(key)
        if not entries:
            continue
        expanded: list[str] = []
        for name in entries:
            match = _EXCLUSION_LAYER_RE.match(name)
            if match is None:
                expanded.append(name)
                stripped = strip_language_model_prefix(name)
                if stripped != name:
                    expanded.append(stripped)
                continue
            prefix, lang_prefix, physical, suffix = match.groups()
            phys_idx = int(physical)
            if phys_idx >= layout.physical_layers:
                expanded.append(name)
                continue
            for slot, source in enumerate(layout.effective_to_physical):
                if source == phys_idx:
                    expanded.append(f"{prefix or ''}layers.{slot}{suffix or ''}")
                    if lang_prefix:
                        expanded.append(
                            f"{prefix or ''}{lang_prefix}layers.{slot}{suffix or ''}"
                        )
        quant_config[key] = list(dict.fromkeys(expanded))
    config.quantization_config = quant_config


def expand_glm_loop_config(config) -> GlmLoopLayout:
    """Expand a physical GLM-Loop HF text config in place (idempotent).

    Rewrites ``num_hidden_layers`` to the effective slot count, records
    ``loop_physical_num_hidden_layers``, derives ``index_topk_pattern``, and
    maps per-layer quantization exclusions onto every effective slot.
    """
    layout = resolve_glm_loop_layout(config)
    indexer_types = getattr(config, "indexer_types", None)
    if indexer_types is None:
        physical = "F" * layout.physical_layers
    else:
        if len(indexer_types) != layout.physical_layers:
            raise ValueError(
                f"indexer_types length {len(indexer_types)} != physical "
                f"layers {layout.physical_layers}"
            )
        physical_tokens: list[str] = []
        for idx, token in enumerate(indexer_types):
            if token not in _VALID_INDEXER_TYPES:
                raise ValueError(
                    f"indexer_types[{idx}]={token!r} must be one of "
                    f"{_VALID_INDEXER_TYPES}"
                )
            physical_tokens.append("F" if token == "full" else "S")
        physical = "".join(physical_tokens)

    if getattr(config, "loop_physical_num_hidden_layers", None) is None:
        if config.num_hidden_layers != layout.physical_layers:
            raise ValueError(
                f"num_hidden_layers={config.num_hidden_layers} does not match "
                f"loop_prelude_layers + loop_layers + loop_coda_layers = "
                f"{layout.physical_layers}"
            )
        config.loop_physical_num_hidden_layers = layout.physical_layers
        _expand_quantization_exclusions(config, layout)

    config.num_hidden_layers = layout.effective_layers
    config.index_topk_pattern = (
        physical[: layout.first_loop_end]
        + "S" * layout.coda_shift
        + physical[layout.first_loop_end :]
    )
    return layout


def remap_glm_loop_weight_name(name: str, layout: GlmLoopLayout) -> str | None:
    """Rewrite one physical checkpoint key into the effective-slot namespace.

    Returns ``None`` for target-side MTP/NextN keys (physical layer id at or
    beyond ``physical_layers``); they must be dropped before the coda shift,
    otherwise a physical MTP layer would masquerade as a later-cycle slot.
    """
    layer_match = _LAYER_RE.match(name)
    if layer_match is not None:
        layer_id = int(layer_match.group(1))
        if layer_id >= layout.physical_layers:
            return None
        if layer_id >= layout.first_loop_end:
            return f"model.layers.{layer_id + layout.coda_shift}.{layer_match.group(2)}"
        return name

    gate_match = _GATE_RE.match(name)
    if gate_match is not None:
        gate_index, param = gate_match.groups()
        return f"model.loop_damp_gates.{gate_index}.{param}"
    return name


def check_glm_loop_gate_weights(
    layout: GlmLoopLayout, weight_names: Iterable[str]
) -> None:
    """Require every trained cycle gate, including both weight and bias."""
    expected = {
        f"model.loop_damp_gates.{cycle}.{param}"
        for cycle in range(layout.cycles)
        for param in ("weight", "bias")
    }
    missing = expected.difference(weight_names)
    if missing:
        raise RuntimeError(
            f"GLM LoopLM checkpoint is missing damp gates: {sorted(missing)}"
        )


def compute_glm_loop_damp_beta(
    gate: nn.Module, cycle_input: torch.Tensor
) -> torch.Tensor:
    """Per-token ``beta = sigmoid(gate(rms_norm(x)))``.

    Matches parameter-free ``F.rms_norm(x, (H,), eps=None)``: FP32 arithmetic
    and epsilon for BF16, FP16 and FP32 inputs, and FP64 arithmetic and epsilon
    for FP64 inputs. The explicit decomposition avoids ``AtenRmsNormAutograd``
    symbolic-shape ``numel()`` errors with TorchDynamo and torch_tpu.
    """
    x = cycle_input if cycle_input.dtype == torch.float64 else cycle_input.float()
    eps = torch.finfo(x.dtype).eps
    inv_rms = torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + eps)
    gate_input = (x * inv_rms).to(cycle_input.dtype)
    return torch.sigmoid(gate(gate_input))
