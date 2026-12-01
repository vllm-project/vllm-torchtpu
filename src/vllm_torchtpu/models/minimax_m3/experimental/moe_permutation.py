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
"""Static per-layer expert relabeling for EP MoE (``TPU_MOE_EXPERT_PERMUTATION``).

Under linear expert parallelism rank ``r`` holds slots ``[r * L, (r + 1) * L)``.
Which experts share a rank decides how evenly a step's routed work splits: a
decode grouped matmul costs its rank one weight read per distinct expert hit,
a prefill one costs its routed rows, and the EP collective after the layer
waits for the busiest rank. In checkpoint order, hot experts can share a rank.

A table gives, per MoE layer, the slot of every checkpoint expert. The model
loads expert ``e``'s weights into slot ``perm[e]`` and reorders the router's
output rows (gate weight, routing bias) the same way, so the router emits slot
ids directly and nothing changes at run time. The layer computes the same
function; only which rank evaluates each expert changes, and with it the
grouping of the cross-rank sum (and which of two exactly tied router scores
wins, top-k breaking ties by index).

Table: ``{"L<layer index>": [slot of expert 0, slot of expert 1, ...], ...}``;
keys starting with ``_`` are comments. Layers without an entry keep identity.
"""

from __future__ import annotations

import functools
import json
import os
import re
from typing import Any

from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.models.minimax_m3.experimental import envs

logger = init_logger(__name__)

_BUILTIN_DIR = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "moe_placements"
)
_BUILTIN_ALIASES = {"minimax_m31_agentx_perm": "minimax_m31_agentx_perm_r5"}
_LAYER_RE = re.compile(r"(?:^|\.)layers\.(\d+)\.")

ENABLED: bool = bool(envs.TPU_MOE_EXPERT_PERMUTATION.strip())
# Set by a model whose load_weights applies the table (slot() for expert
# weights, rows_to_slots() for router rows). The EP weight filter applies it to
# any model, so another model would fetch its slots' experts into checkpoint
# rows.
_model_applies = False


def model_applies_permutation() -> None:
    global _model_applies
    _model_applies = True


def _read(spec: str) -> dict[str, Any]:
    spec = spec.strip()
    if spec.startswith("builtin:"):
        name = spec.split(":", 1)[1]
        # moe_placements/<name>.json of this name is the GMM EP path's table
        # (VLLM_TPU_MOE_EXPERT_PERMUTATION, "moe<i>" keys); under
        # TPU_MOE_EXPERT_PERMUTATION it names the same table as its _r5 file.
        name = _BUILTIN_ALIASES.get(name, name)
        path = os.path.join(_BUILTIN_DIR, name + ".json")
    else:
        path = os.path.expanduser(spec)
    with open(path) as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise ValueError(f"TPU_MOE_EXPERT_PERMUTATION={spec!r}: not a JSON object")
    return {k: v for k, v in data.items() if not k.startswith("_")}


def parse_table(data: dict[str, Any]) -> dict[int, tuple[int, ...]]:
    """``{"L<i>": [slots]}`` -> ``{i: slots}``, each checked to be a permutation."""
    out: dict[int, tuple[int, ...]] = {}
    for key, slots in data.items():
        if not (key.startswith("L") and key[1:].isdigit()):
            raise ValueError(f"expert permutation key {key!r} is not L<layer index>")
        perm = tuple(int(s) for s in slots)
        if sorted(perm) != list(range(len(perm))):
            raise ValueError(
                f"expert permutation {key} is not a permutation of 0..{len(perm) - 1}"
            )
        out[int(key[1:])] = perm
    return out


@functools.cache
def table() -> dict[int, tuple[int, ...]]:
    if not ENABLED:
        return {}
    if not _model_applies:
        raise ValueError(
            "TPU_MOE_EXPERT_PERMUTATION is set, but this model does not apply "
            "it when loading weights (supported: MiniMax-M3); unset it"
        )
    if envs.VLLM_TPU_MOE_REDUNDANT_EXPERTS:
        # Redundant-expert placements name checkpoint experts; under a
        # permutation the router emits slots instead.
        raise ValueError(
            "TPU_MOE_EXPERT_PERMUTATION and VLLM_TPU_MOE_REDUNDANT_EXPERTS "
            "cannot be combined"
        )
    if envs.VLLM_TPU_MOE_EXPERT_PERMUTATION.strip():
        # The GMM EP path's own permutation (layers/adapter/moe_permute.py)
        # relabels the same experts; applying both would compose two tables.
        raise ValueError(
            "TPU_MOE_EXPERT_PERMUTATION and VLLM_TPU_MOE_EXPERT_PERMUTATION "
            "cannot be combined"
        )
    out = parse_table(_read(envs.TPU_MOE_EXPERT_PERMUTATION))
    logger.info(
        "TPU_MOE_EXPERT_PERMUTATION=%s: %d MoE layers load their experts "
        "into permuted slots",
        envs.TPU_MOE_EXPERT_PERMUTATION,
        len(out),
    )
    return out


def layer_index(name: str) -> int | None:
    m = _LAYER_RE.search(name)
    return int(m.group(1)) if m else None


def for_layer(name: str, num_experts: int | None = None) -> tuple[int, ...] | None:
    """Slots of the checkpoint experts of the layer ``name`` belongs to, or None."""
    idx = layer_index(name)
    perm = table().get(idx) if idx is not None else None
    if perm is not None and num_experts is not None and len(perm) != num_experts:
        raise ValueError(
            f"expert permutation L{idx} has {len(perm)} entries; "
            f"the layer has {num_experts} experts"
        )
    return perm


def slot(name: str, expert_id: int, num_experts: int | None = None) -> int:
    """Slot that checkpoint expert ``expert_id`` of the layer ``name`` loads into."""
    perm = for_layer(name, num_experts)
    if perm is None:
        return expert_id
    if not 0 <= expert_id < len(perm):
        raise ValueError(
            f"expert {expert_id} of {name} is outside its {len(perm)}-entry "
            "expert permutation; fix the TPU_MOE_EXPERT_PERMUTATION table"
        )
    return perm[expert_id]


def rows_to_slots(name: str, rows: Any) -> Any:
    """Reorder a per-expert tensor (router weight ``[E, H]``, routing bias
    ``[E]``) of the layer ``name`` from checkpoint order to slot order."""
    perm = for_layer(name, int(rows.shape[0]))
    if perm is None:
        return rows
    inverse = [0] * len(perm)
    for expert, s in enumerate(perm):
        inverse[s] = expert
    return rows[inverse]
