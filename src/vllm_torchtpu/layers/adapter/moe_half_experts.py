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
"""Half-expert units for the redundant-expert EP MoE path
(``VLLM_TPU_MOE_HALF_EXPERTS``).

A decode step's EP all-reduce waits for the rank that streams the most expert
weights, and a rank's load comes in whole experts. Here every routed expert's
intermediate columns are two units of half the width: unit A of expert slot
``p`` stays on ``p``'s rank, unit B sits on another rank given per layer by a
table, and the replica slots of ``moe_redundant`` hold unit copies (two per
whole-expert slot, so HBM is unchanged). A pick routes to both of its units
with the pick's weight; the expert's output is the sum of the two units'
down projections, added in the EP all-reduce with the rest (the same math,
summed in a different grouping: one more bf16 rounding of each half's output).

Units under linear EP: ``L`` expert slots per rank, ``2L`` units, unit ``u`` on
rank ``u // 2L``. A(p) = ``(p // L) * 2L + p % L``, B(p) = ``(b // L) * 2L + L +
b % L`` with ``b = table["b"][p]``. ``moe_redundant``'s placement then covers
the ``2E`` units (``table["rep"]``: unit of replica slot ``j`` of rank ``r`` at
``r * slots + j``), so ``experts_start``, the slot map and the move walk need
no change beyond counting units. The routing kernel (``moe_route_select``)
maps picks to units; the gate_up weights are stored in the streamed kernels'
merged layout (``gmm_decode_stream.merge_gate_up``), which serves every
decode step through the folded MoE kernel.

Table: ``{"L<layer index>": {"b": [...], "rep": [...]}, ...}``, keys starting
with ``_`` are comments; every layer with a redundant placement needs one.
"""

from __future__ import annotations

import contextlib
import functools
import json
import os
from dataclasses import dataclass
from typing import Any

import jax
import torch

from vllm_torchtpu import envs
from vllm_torchtpu.layers.adapter import moe_redundant
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

SPEC: str = str(envs.VLLM_TPU_MOE_HALF_EXPERTS or "").strip()
ENABLED: bool = bool(SPEC) and moe_redundant.ENABLED
if SPEC and not ENABLED:
    logger.warning(
        "VLLM_TPU_MOE_HALF_EXPERTS=%s ignored: units live in the redundant-expert "
        "slots (VLLM_TPU_MOE_REDUNDANT_EXPERTS=0)",
        SPEC,
    )

_BUILTIN_DIR = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "moe_placements"
)
_LANES = 128


@dataclass(frozen=True)
class HalfPlan:
    """One layer's unit layout: ``b[p]`` is expert slot ``p``'s B rank-slot
    (rank ``b[p] // L``), ``units`` the replica placement over ``2E`` units."""

    b: tuple[int, ...]
    units: moe_redundant.LayerPlacement

    @property
    def experts_per_rank(self) -> int:
        return len(self.b) // self.units.ep

    def a_unit(self, p: int) -> int:
        n = self.experts_per_rank
        return (p // n) * 2 * n + p % n

    def b_unit(self, p: int) -> int:
        n = self.experts_per_rank
        return (self.b[p] // n) * 2 * n + n + self.b[p] % n

    def unit(self, p: int, half: int) -> int:
        return self.b_unit(p) if half else self.a_unit(p)

    def unit_expert(self) -> list[int]:
        """Expert slot of every unit."""
        out = [-1] * (2 * len(self.b))
        for p in range(len(self.b)):
            out[self.a_unit(p)] = p
            out[self.b_unit(p)] = p
        return out

    def local_slots(self, rank: int, p: int, half: int) -> list[int]:
        """Local slots of ``rank`` that hold unit (p, half): native, copies."""
        u = self.unit(p, half)
        plan = self.units
        out = [u % plan.local_native] if u // plan.local_native == rank else []
        for j in range(plan.slots):
            if plan.rep_logical[rank * plan.slots + j] == u:
                out.append(plan.local_native + j)
        return out


def build_plan(entry: Any, num_experts: int, ep: int, slots: int) -> HalfPlan:
    """``entry`` (a table layer: {"b": [...], "rep": [...]}) checked against
    ``num_experts`` expert slots over ``ep`` ranks with ``slots`` whole-expert
    replica slots per rank (``2 * slots`` unit slots)."""
    b = tuple(int(x) for x in entry["b"])
    n = num_experts // ep
    if sorted(b) != list(range(num_experts)):
        raise ValueError(
            f"half-expert table: b is not a permutation of 0..{num_experts - 1}"
        )
    for p, q in enumerate(b):
        if q // n == p // n:
            raise ValueError(f"half-expert table: expert {p}'s B unit on its own rank")
    units = moe_redundant.explicit_placement(
        2 * num_experts, ep, 2 * slots, entry["rep"]
    )
    return HalfPlan(b, units)


def _load_source() -> dict[str, Any]:
    path = SPEC
    if path.startswith("builtin:"):
        path = os.path.join(_BUILTIN_DIR, path.split(":", 1)[1] + ".json")
    with open(os.path.expanduser(path)) as f:
        data = json.load(f)
    return {k: v for k, v in data.items() if not k.startswith("_")}


_source: dict[str, Any] | None = None


def prepare(
    layer: Any, num_experts: int, hidden: int, intermediate: int
) -> tuple[int, int]:
    """(local experts, intermediate columns) of the layer's expert weights:
    with a half-unit table, the units' (all unit slots, intermediate / 2),
    and the layer's replica placement becomes the units'. Call from
    ``create_weights`` after ``moe_redundant.prepare``."""
    plan = layer.__dict__.get("_rx_plan") if ENABLED else None
    if plan is None:
        return num_experts, intermediate
    if not moe_redundant.MOVES or plan.num_logical != _LANES or intermediate % 2:
        raise ValueError(
            "VLLM_TPU_MOE_HALF_EXPERTS needs TPU_MOE_REPLICA_ASSIGN_MOVES=1, "
            f"{_LANES} experts and an even intermediate size"
        )
    _check_fold_envelope(hidden, intermediate)
    global _source
    if _source is None:
        _source = _load_source()
    key = moe_redundant.layer_key(str(getattr(layer, "layer_name", "") or ""))
    if key not in _source:
        raise ValueError(
            f"VLLM_TPU_MOE_HALF_EXPERTS={SPEC!r}: no entry for layer {key}"
        )
    half = build_plan(_source[key], plan.num_logical, plan.ep, plan.slots)
    layer._rx_plan = half.units
    layer._half_plan = half
    logger.info_once(
        "VLLM_TPU_MOE_HALF_EXPERTS=%s on: %d experts as %d units of %d columns, "
        "%d unit slots per rank",
        SPEC,
        plan.num_logical,
        half.units.num_logical,
        intermediate // 2,
        half.units.slots_total,
    )
    return half.units.slots_total, intermediate // 2


def _check_fold_envelope(hidden: int, intermediate: int) -> None:
    """Units store gate_up only in the streamed kernels' merged layout, so
    every MoE step must take the folded decode kernel: refuse a config where
    one cannot (the grouped matmul would reject the weights at warm-up)."""
    from vllm.config import get_current_vllm_config

    from vllm_torchtpu.kernels.megablox.gmm_v2 import _decode_stream_spec
    from vllm_torchtpu.layers.core import fused_moe_gmm as fmg

    max_tokens = int(get_current_vllm_config().scheduler_config.max_num_batched_tokens)
    why = []
    if hidden != 2 * intermediate:
        why.append(f"hidden {hidden} != 2 x intermediate {intermediate}")
    if _decode_stream_spec() is None or fmg._fold_spec() is None:
        why.append("TPU_GMM_V2_DECODE_STREAM and TPU_MOE_DECODE_STREAM_FOLD_COMBINE")
    if not fmg._ROUTE_PLAN_KERNEL or fmg._fold_small_max_tokens() <= 0:
        why.append(
            "TPU_MOE_ROUTE_PLAN_KERNEL=1 and "
            "TPU_MOE_DECODE_STREAM_FOLD_SMALL_MAX_TOKENS (buckets below 128 fold "
            "through the route plan)"
        )
    if max_tokens > fmg._fold_max_tokens():
        why.append(
            f"max_num_batched_tokens {max_tokens} <= "
            f"TPU_MOE_DECODE_STREAM_FOLD_MAX_TOKENS ({fmg._fold_max_tokens()})"
        )
    if envs.TPU_MOE_TP_DENSE_FP4_MAX_TOKENS or envs.TPU_MOE_DUAL_LAYOUT_MAX_TOKENS:
        why.append(
            "TPU_MOE_TP_DENSE_FP4_MAX_TOKENS / TPU_MOE_DUAL_LAYOUT_MAX_TOKENS off"
        )
    if (
        envs.TPU_MINIMAX_M3_SHARED_IN_COMBINE
        and max_tokens >= envs.TPU_MINIMAX_M3_SHARED_IN_COMBINE_MIN_TOKENS
    ):
        why.append(
            "TPU_MINIMAX_M3_SHARED_IN_COMBINE_MIN_TOKENS above max_num_batched_tokens"
            " (the TensorCore shared-expert combine does not fold)"
        )
    if why:
        raise ValueError("VLLM_TPU_MOE_HALF_EXPERTS needs " + "; ".join(why))


def plan_of(layer: Any) -> HalfPlan | None:
    return layer.__dict__.get("_half_plan")


def routes(layer: Any, topk: int) -> int:
    """Routes per token of the layer's expert kernel: two units per pick."""
    return 2 * topk if plan_of(layer) is not None else topk


def copies(layer: Any) -> int:
    """Unit copies of the layer (moe_route_select's ``halves``), 0 without units."""
    half = plan_of(layer)
    return 0 if half is None else len(half.units.rep_logical)


def moves_table(half: HalfPlan) -> torch.Tensor:
    """``[4, 128]`` int32: row 0 the B unit of each expert slot; rows 1-3 each
    unit copy's (expert slot, unit, physical slot), in ``moves_table``'s move
    order (replica slot j of every rank before slot j + 1 of any)."""
    plan = half.units
    if len(half.b) != _LANES or len(plan.rep_logical) > _LANES:
        raise ValueError("half-expert moves table: 128 experts, at most 128 copies")
    expert = half.unit_expert()
    tab = torch.zeros((4, _LANES), dtype=torch.int32)
    tab[0] = torch.tensor([half.b_unit(p) for p in range(_LANES)], dtype=torch.int32)
    i = 0
    for j in range(plan.slots):
        for r in range(plan.ep):
            idx = r * plan.slots + j
            u = plan.rep_logical[idx]
            tab[1, i], tab[2, i], tab[3, i] = expert[u], u, plan.alt_physical(idx)
            i += 1
    return tab


def install(layer: Any) -> None:
    """Replace ``moe_redundant.install``'s move table with the units' one.
    Call right after it."""
    half = plan_of(layer)
    if half is None:
        return
    layer.register_buffer(
        "_rx_moves", moves_table(half).to(layer.w13_weight.device), persistent=False
    )


def to_native_units(
    layer: Any, ids: torch.Tensor, weights: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Routes ``[T, K]`` of expert slots (``-1`` none) as ``[T, 2K]`` physical
    unit slots on the units' native copies (the routing chain's map, for steps
    the routing kernel does not take; any copy computes the same values)."""
    half = plan_of(layer)
    plan = half.units
    n = half.experts_per_rank
    valid = ids >= 0
    p = ids.clamp(min=0).to(torch.int32)
    a_phys = (p // n) * plan.slots_total + p % n
    b_unit = layer._rx_moves[0].to(torch.int32)[p]
    b_phys = (
        b_unit // plan.local_native
    ) * plan.slots_total + b_unit % plan.local_native
    neg = torch.full_like(a_phys, -1)
    phys = torch.cat(
        [torch.where(valid, a_phys, neg), torch.where(valid, b_phys, neg)], 1
    )
    return phys, torch.cat([weights, weights], 1)


@contextlib.contextmanager
def _local_slot(layer: Any, slot: int):
    layer.__dict__["_map_global_expert_id_to_local_expert_id"] = lambda _gid: slot
    try:
        yield
    finally:
        layer.__dict__.pop("_map_global_expert_id_to_local_expert_id", None)


def half_of(loaded: torch.Tensor, shard_id: str, half: int) -> torch.Tensor:
    """Half ``half`` of one checkpoint expert tensor's intermediate columns:
    rows of w1 / w3 (and their block scales), columns of w2 (and its scales);
    per-expert scalars as they are."""
    if loaded.dim() < 2:
        return loaded
    dim = 1 if shard_id == "w2" else 0
    size = loaded.shape[dim] // 2
    return loaded.narrow(dim, half * size, size)


def wrap_weight_loaders(layer: Any) -> bool:
    """Make the expert parameters' loaders write each checkpoint expert's two
    halves into this rank's slots of its units (native and copies). Returns
    whether the layer has units (``moe_redundant.wrap_weight_loaders`` then
    stays off it)."""
    half = plan_of(layer)
    if half is None:
        return False
    rank = int(layer.moe_config.ep_rank)
    loaded: dict[str, set[int]] = {}
    layer._rx_loaded = loaded
    native = half.units.local_native
    for pname, param in list(layer.named_parameters(recurse=False)):
        if not pname.startswith(("w13_", "w2_")):
            continue
        orig = getattr(param, "weight_loader", None)
        if orig is None or getattr(orig, "_half_wrapped", False):
            continue

        def loader(
            param,
            loaded_weight,
            weight_name,
            shard_id,
            expert_id,
            return_success=False,
            _orig=orig,
            _pname=pname,
        ):
            ok = False
            for h in (0, 1):
                piece = half_of(loaded_weight, shard_id, h)
                for slot in half.local_slots(rank, int(expert_id), h):
                    with _local_slot(layer, slot):
                        done = _orig(
                            param,
                            piece,
                            weight_name,
                            shard_id,
                            moe_redundant._REPLICA_ID_BASE + slot,
                            return_success=True,
                        )
                    if done and slot >= native:
                        loaded.setdefault(_pname, set()).add(slot)
                    ok = ok or bool(done)
            return ok if return_success else None

        loader._half_wrapped = True
        param.weight_loader = loader
    return True


def merge_weights(layer: Any, weights: tuple) -> tuple:
    """The prepared ``(w13, w2, w13_scale, w2_scale)`` with w13 and its scales
    in ``gmm_decode_stream.merge_gate_up``'s layout for the decode stream's
    chunk rows (TPU_GMM_V2_DECODE_STREAM); unchanged without units."""
    if plan_of(layer) is None:
        return weights
    from vllm_torchtpu.kernels.megablox.gmm_v2 import _decode_stream_spec

    spec = _decode_stream_spec()
    if spec is None:
        raise ValueError("VLLM_TPU_MOE_HALF_EXPERTS needs TPU_GMM_V2_DECODE_STREAM")
    w13, w2, s13, s2 = weights
    if s13.dim() != 4:
        raise ValueError(
            f"half-expert units: w13 scales {tuple(s13.shape)} are not [E, K/qb, 1, N]"
        )
    chunk = spec[0]
    qb = w13.shape[1] // s13.shape[1]
    w13m, s13m = _merge_op(chunk, qb)(w13, s13)
    return w13m, w2, s13m, s2


_merge_ops: dict[tuple[int, int], Any] = {}


def _merge_op(chunk: int, qb: int):
    """The load-time layout change as a torch op (one per shape key: an op
    name serves one closure)."""
    op = _merge_ops.get((chunk, qb))
    if op is None:
        from torch_tpu._internal import pallas

        op = pallas.jax_op(
            f"pallas::moe_half_merge_c{chunk}_q{qb}",
            functools.partial(_merge_jax, chunk=chunk, qb=qb),
        )
        _merge_ops[(chunk, qb)] = op
    return op


def _merge_jax(
    w: jax.Array, s: jax.Array, *, chunk: int, qb: int
) -> tuple[jax.Array, jax.Array]:
    from vllm_torchtpu.kernels.megablox import gmm_decode_stream as gds
    from vllm_torchtpu.kernels.megablox import scale_pairs

    packed = scale_pairs.is_packed(s)
    sf = scale_pairs.unpack(s) if packed else s
    sm = gds.merge_gate_up(sf, chunk // qb)
    return gds.merge_gate_up(w, chunk), scale_pairs.pack(sm) if packed else sm
