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
"""GLM-5.4 expanded-slot layout helpers (Route A, adapted from vLLM PR #77220).

A GLM-5.4 checkpoint stores ``P + L + C`` physical decoder layers and is
executed as ``P + K * L + C`` effective layer slots:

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

_LAYER_RE = re.compile(r"^model\.layers\.(\d+)\.(.+)$")
_GATE_RE = re.compile(r"^loop_region_gate_1_(\d+)\.(weight|bias)$")
_EXCLUSION_LAYER_RE = re.compile(r"^(model\.)?(language_model\.)?layers\.(\d+)(\..*)?$")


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


@dataclass(frozen=True)
class GlmLoopPPHop:
    """One directed hand-off edge in a looping pipeline schedule."""

    channel_id: int
    src_stage: int
    src_pass: int
    dst_stage: int
    dst_pass: int
    carries_topk: bool
    carries_cycle_input: bool


@dataclass(frozen=True)
class GlmLoopPPPlan:
    """Pipeline stage partitioning and looping route for GLM-5.4.

    For ``pp_size == 1``, stage 0 owns all effective slots in a single pass.
    For ``pp_size >= 4`` (e.g. PP4: ``PP0 -> PP1 -> PP2 -> PP1 -> PP2 -> PP3``):
    - ``PP0`` owns prelude slots ``0 .. P-1`` (1 pass).
    - ``PP1 .. PP_{pp_size-2}`` split the ``L`` physical loop layers evenly and
      execute ``K`` passes (one per loop cycle), co-locating each physical
      layer's Cycle 0 Full KV, Top-K indices, and Cycle 1..K-1 SWA KV on the
      same stage.
    - ``PP_{pp_size-1}`` owns coda slots ``P+K*L .. P+K*L+C-1`` (1 pass).
    """

    layout: GlmLoopLayout
    pp_size: int
    pp_rank: int
    stage_passes: tuple[tuple[int, int], ...]
    all_stage_passes: tuple[tuple[tuple[int, int], ...], ...]
    hop_route: tuple[tuple[int, int], ...]
    hops: tuple[GlmLoopPPHop, ...]

    @property
    def is_looping_pp(self) -> bool:
        return self.pp_size > 1

    @property
    def is_first_stage(self) -> bool:
        return self.pp_rank == 0

    @property
    def is_last_stage(self) -> bool:
        return self.pp_rank == self.pp_size - 1

    @property
    def is_loop_stage(self) -> bool:
        return self.pp_size > 1 and 0 < self.pp_rank < self.pp_size - 1

    @property
    def is_first_loop_stage(self) -> bool:
        return self.pp_size > 1 and self.pp_rank == 1

    @property
    def is_last_loop_stage(self) -> bool:
        return self.pp_size > 1 and self.pp_rank == self.pp_size - 2

    @property
    def num_passes(self) -> int:
        return len(self.stage_passes)

    @property
    def owned_slots(self) -> tuple[int, ...]:
        slots: list[int] = []
        for start, end in self.stage_passes:
            slots.extend(range(start, end))
        return tuple(slots)

    def incoming_hop(self, pass_idx: int) -> GlmLoopPPHop | None:
        for hop in self.hops:
            if hop.dst_stage == self.pp_rank and hop.dst_pass == pass_idx:
                return hop
        return None

    def outgoing_hop(self, pass_idx: int) -> GlmLoopPPHop | None:
        for hop in self.hops:
            if hop.src_stage == self.pp_rank and hop.src_pass == pass_idx:
                return hop
        return None


def _split_evenly(total: int, parts: int) -> tuple[tuple[int, int], ...]:
    base, rem = divmod(total, parts)
    ranges: list[tuple[int, int]] = []
    cur = 0
    for idx in range(parts):
        size = base + (1 if idx < rem else 0)
        ranges.append((cur, cur + size))
        cur += size
    return tuple(ranges)


def resolve_glm_loop_pp_plan(
    layout: GlmLoopLayout,
    pp_size: int,
    pp_rank: int,
    index_topk_pattern: str | None = None,
) -> GlmLoopPPPlan:
    """Derive the looping pipeline stage plan for ``(pp_size, pp_rank)``."""
    if not (isinstance(pp_size, int) and pp_size >= 1):
        raise ValueError(f"pp_size must be an int >= 1, got {pp_size!r}")
    if not (0 <= pp_rank < pp_size):
        raise ValueError(f"pp_rank={pp_rank} out of range for pp_size={pp_size}")

    if pp_size == 1:
        passes = ((0, layout.effective_layers),)
        return GlmLoopPPPlan(
            layout=layout,
            pp_size=1,
            pp_rank=0,
            stage_passes=passes,
            all_stage_passes=(passes,),
            hop_route=((0, 0),),
            hops=(),
        )

    if pp_size < 4:
        raise NotImplementedError(
            "GLM LoopLM looping pipeline parallelism requires pp_size >= 4 "
            "(e.g. PP4: PP0 -> PP1 -> PP2 -> PP1 -> PP2 -> PP3), "
            f"got pp_size={pp_size}."
        )
    num_loop_stages = pp_size - 2
    if layout.prelude_layers < 1:
        raise ValueError(
            "Looping PP requires loop_prelude_layers >= 1 for PP0, "
            f"got {layout.prelude_layers}."
        )
    if layout.coda_layers < 1:
        raise ValueError(
            "Looping PP requires loop_coda_layers >= 1 for the last PP stage, "
            f"got {layout.coda_layers}."
        )
    if layout.loop_layers < num_loop_stages:
        raise ValueError(
            f"Looping PP{pp_size} requires loop_layers >= {num_loop_stages}, "
            f"got loop_layers={layout.loop_layers}."
        )

    loop_splits = _split_evenly(layout.loop_layers, num_loop_stages)
    all_passes: list[tuple[tuple[int, int], ...]] = [((0, layout.prelude_layers),)]
    for local_start, local_end in loop_splits:
        stage_p = tuple(
            (cycle_start + local_start, cycle_start + local_end)
            for cycle_start in layout.cycle_starts
        )
        all_passes.append(stage_p)
    all_passes.append(((layout.first_coda_slot, layout.effective_layers),))
    all_stage_passes = tuple(all_passes)

    route: list[tuple[int, int]] = [(0, 0)]
    for cycle in range(layout.cycles):
        for stage in range(1, pp_size - 1):
            route.append((stage, cycle))
    route.append((pp_size - 1, 0))
    hop_route = tuple(route)

    pattern = index_topk_pattern or ("F" * layout.effective_layers)
    if len(pattern) != layout.effective_layers:
        raise ValueError(
            f"index_topk_pattern length {len(pattern)} != "
            f"effective_layers {layout.effective_layers}"
        )

    hops: list[GlmLoopPPHop] = []
    last_cycle = layout.cycles - 1
    for ch_id, ((src_stage, src_pass), (dst_stage, dst_pass)) in enumerate(
        zip(hop_route[:-1], hop_route[1:])
    ):
        dst_first_slot = all_stage_passes[dst_stage][dst_pass][0]
        # Only Cycle 0 (and Coda) stages can inherit an active Top-K table from
        # the previous stage when their first slot is 'S'. Later cycles on loop
        # stages always reuse their own locally saved Cycle 0 Top-K tables.
        dst_is_loop_later_cycle = (0 < dst_stage < pp_size - 1) and dst_pass > 0
        carries_topk = (not dst_is_loop_later_cycle) and (
            pattern[dst_first_slot] == "S"
        )
        # Final cycle's entry hidden state must reach the last loop stage so it
        # can apply the final damp gate before handing off to the coda stage.
        carries_cycle_input = (
            src_pass == last_cycle
            and dst_pass == last_cycle
            and 0 < src_stage < pp_size - 1
            and 0 < dst_stage < pp_size - 1
        )
        hops.append(
            GlmLoopPPHop(
                channel_id=ch_id,
                src_stage=src_stage,
                src_pass=src_pass,
                dst_stage=dst_stage,
                dst_pass=dst_pass,
                carries_topk=carries_topk,
                carries_cycle_input=carries_cycle_input,
            )
        )

    return GlmLoopPPPlan(
        layout=layout,
        pp_size=pp_size,
        pp_rank=pp_rank,
        stage_passes=all_stage_passes[pp_rank],
        all_stage_passes=all_stage_passes,
        hop_route=hop_route,
        hops=tuple(hops),
    )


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
                if name.startswith("model.language_model."):
                    expanded.append("model." + name[len("model.language_model.") :])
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
    """Expand a physical GLM-5.4 HF text config in place (idempotent).

    Rewrites ``num_hidden_layers`` to the effective slot count, records
    ``loop_physical_num_hidden_layers``, derives ``index_topk_pattern``, and
    maps per-layer quantization exclusions onto every effective slot.
    """
    layout = resolve_glm_loop_layout(config)
    indexer_types = getattr(config, "indexer_types", None)
    if indexer_types is None:
        indexer_types = ["full"] * layout.physical_layers
    physical = "".join("F" if kind == "full" else "S" for kind in indexer_types)
    recorded = getattr(config, "loop_physical_num_hidden_layers", None)
    if recorded is None:
        if config.num_hidden_layers != layout.physical_layers:
            raise ValueError(
                "num_hidden_layers does not match the physical LoopLM layout: "
                f"num_hidden_layers={config.num_hidden_layers}, expected "
                f"P + L + C = {layout.physical_layers}"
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
    beyond ``physical_layers``); they must be dropped BEFORE the coda shift,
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

    Matches PyTorch's parameter-free ``F.rms_norm(x, (H,), eps=None)``
    (Megatron training reference & vLLM PR #77220) using explicit FP32
    ``rsqrt(mean(x^2) + finfo(dtype).eps)`` so TorchDynamo + torch_tpu do not
    hit ``AtenRmsNormAutograd`` symbolic-shape ``numel()`` errors.
    """
    eps = torch.finfo(cycle_input.dtype).eps
    x_fp32 = cycle_input.float()
    inv_rms = torch.rsqrt(x_fp32.square().mean(dim=-1, keepdim=True) + eps)
    gate_input = (x_fp32 * inv_rms).to(cycle_input.dtype)
    return torch.sigmoid(gate(gate_input))
