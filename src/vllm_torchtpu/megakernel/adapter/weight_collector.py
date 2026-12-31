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
"""MoE / library-geometry weight helpers: the per-layer expert-copy table
(`extract_ecopy_layer`), the EP -> TP expert reshard and the TP MoE flags.

The generic weight source (`TorchArrayOps`, `VLLMWeightSource`,
`load_vllm_weights`) lives in `weight_source` and `find_backbone` in
`backbone`; both are re-exported here for convenience.
"""

from __future__ import annotations

from collections.abc import Mapping
from contextlib import suppress
from typing import Any, Protocol, runtime_checkable

import torch

from vllm_torchtpu.megakernel.adapter.weight_source import (
    KEEP_VLLM_LAYOUT_ATTR,
    WEIGHT_FLIPPED_ATTR,
    TorchArrayOps,
    VLLMWeightSource,
    _expert_scale,
    _get_attr_or_scale_variant,
    _need,
    _own,
    _unwrap_experts,
    find_backbone,
    get_routed_experts,
    load_vllm_weights,
)
from vllm_torchtpu.megakernel.core import planner
from vllm_torchtpu.megakernel.core.exec_spec import ExecSpec


@runtime_checkable
class ExpertCopyPlacement(Protocol):
    """Protocol for an EPLB expert-copy placement manifest."""

    def layer_index(self, prefix: str) -> int | None: ...
    def has_copies(self) -> bool: ...
    def slots(self) -> int: ...
    def global_count(self) -> int: ...
    def shards(self) -> int: ...
    def data(self) -> Mapping[str, Any]: ...
    def cores(self, layer_idx: int) -> Any: ...


def _try_set(obj: Any, name: str, value: Any) -> None:
    """Set an existing optional attribute on `obj`, skipping read-only properties."""
    if hasattr(obj, name):
        with suppress(AttributeError):
            setattr(obj, name, value)


def extract_ecopy_layer(
    layer_idx: int | None,
    layer: Any,
    g: Any,
    ex: ExecSpec,
    dev: torch.device | None,
    *,
    expert_placement: Any = None,
    experts_path: str = "mlp.experts",
) -> torch.Tensor | None:
    """Build the `[E]` `float32` `ecopy` descriptor vector for `smalls['ecopy']`.

    Returns `None` when no explicit `_ecopy`, `_ecopy_cores`, or matching
    `expert_placement` manifest is present on the module, so `smalls['ecopy']`
    remains all zeros (primary-only routing).
    """
    er = g.ER(ex.R)
    ew = g.EW(ex.R)
    if g.moe_tp or g.e_slots <= er:
        return None
    cur: Any = layer
    for attr in experts_path.split("."):
        cur = getattr(cur, attr, None)
        if cur is None:
            break
    routed = _unwrap_experts(cur)
    if routed is not None:
        ec_buf = getattr(routed, "_ecopy", None)
        if ec_buf is not None:
            return ec_buf.to(device=dev, dtype=torch.float32).reshape(g.E)
        ec_cores = getattr(routed, "_ecopy_cores", None)
        if ec_cores is not None:
            return torch.tensor(
                planner.encode_ecopy(g.E, er, ew, g.moe_tp, ec_cores),
                dtype=torch.float32,
                device=dev,
            )
        if expert_placement is None:
            expert_placement = getattr(routed, "_expert_placement", None)
    if isinstance(expert_placement, ExpertCopyPlacement):
        if layer_idx is None and routed is not None:
            prefix = getattr(routed, "layer_name", "") or ""
            layer_idx = expert_placement.layer_index(prefix)
        if (
            layer_idx is not None
            and expert_placement.has_copies()
            and expert_placement.slots() == ew
            and expert_placement.global_count() == g.E
            and expert_placement.shards() == ex.R
            and str(layer_idx) in expert_placement.data().get("layers", {})
        ):
            cores = expert_placement.cores(layer_idx)
            return torch.tensor(
                planner.encode_ecopy(g.E, er, ew, g.moe_tp, cores),
                dtype=torch.float32,
                device=dev,
            )
    return None


_GMM_LANE_ALIGN = 128


def _validate_ep_to_tp_shapes(
    w13: torch.Tensor,
    w2: torch.Tensor,
    tp_rank: int,
    g: Any,
    ex: ExecSpec,
    *,
    expected_e: int,
    allow_extra_experts: bool = False,
) -> int:
    """Validate `tp_rank`, 128-lane gate/up alignment, and EP expert shapes.

    Both FP8 (`layers/adapter/quantization/fp8.py`) and BF16
    (`layers/adapter/quantization/unquantized.py`) pad each `w13` gate/up half
    to 128 lanes when `I % 128 != 0`, and `kernels/megablox/gmm_v2.py` requires
    `size_n = 2 * (I // R)` divisible by `2 * 128` for fused activations.
    """
    _need(
        0 <= tp_rank < ex.R,
        f"tp_rank={tp_rank} must be in [0, {ex.R})",
    )
    _need(
        g.I > 0 and g.I % _GMM_LANE_ALIGN == 0,
        f"intermediate size I={g.I} must be a positive multiple of "
        f"{_GMM_LANE_ALIGN} (unaligned gate/up halves are padded in EP layout)",
    )
    _need(
        g.I % ex.R == 0,
        f"intermediate size I={g.I} must be divisible by R={ex.R}",
    )
    ir = g.I // ex.R
    _need(
        ir % _GMM_LANE_ALIGN == 0,
        f"TP shard intermediate size I // R = {ir} (I={g.I}, R={ex.R}) must be "
        f"a multiple of {_GMM_LANE_ALIGN} for fused-activation GMM",
    )
    for name, t, tail in (
        ("w13", w13, (g.H, 2 * g.I)),
        ("w2", w2, (g.I, g.H)),
    ):
        e_ok = t.ndim == 3 and (
            t.shape[0] >= expected_e
            if allow_extra_experts
            else t.shape[0] == expected_e
        )
        e_desc = f">={expected_e}" if allow_extra_experts else f"{expected_e}"
        _need(
            e_ok and tuple(t.shape[1:]) == tail,
            f"EP {name} has shape {tuple(t.shape)}, "
            f"expected ({e_desc}, {tail[0]}, {tail[1]})",
        )
    return ir


def reshard_experts_ep_to_tp_local(
    w13_all: torch.Tensor,
    w2_all: torch.Tensor,
    s13_all: torch.Tensor | None,
    s2_all: torch.Tensor | None,
    tp_rank: int,
    g: Any,
    ex: ExecSpec,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """Slice global `E`-expert weights/scales into `tp_rank`'s TP-sharded tensors
    (scales `None` for bf16 experts)."""
    ir = _validate_ep_to_tp_shapes(w13_all, w2_all, tp_rank, g, ex, expected_e=g.E)
    _need(
        (s13_all is None) == (s2_all is None),
        "s13_all and s2_all must either both be provided or both be None",
    )
    s13_flat: torch.Tensor | None = None
    s2_flat: torch.Tensor | None = None
    if s13_all is not None:
        assert s2_all is not None
        s13_flat = _expert_scale(s13_all, w13_all, "s13_all").float()
        s2_flat = _expert_scale(s2_all, w2_all, "s2_all").float()

    g0 = tp_rank * ir
    u0 = g.I + tp_rank * ir
    w13_tp = _own(
        torch.cat([w13_all[:, :, g0 : g0 + ir], w13_all[:, :, u0 : u0 + ir]], dim=-1)
    )
    w2_tp = _own(w2_all[:, g0 : g0 + ir, :])
    if s13_flat is None:
        return w13_tp, w2_tp, None, None
    assert s2_flat is not None
    s13_tp = _own(
        torch.cat(
            [s13_flat[:, g0 : g0 + ir], s13_flat[:, u0 : u0 + ir]], dim=-1
        ).reshape(g.E, 1, 1, 2 * ir)
    )
    s2_tp = _own(s2_flat.reshape(g.E, 1, 1, g.H))
    return w13_tp, w2_tp, s13_tp, s2_tp


def apply_tp_moe_flags(experts: Any, *, prebuild_moe_fn: Any = None) -> None:
    """Update a `FusedMoE` module's flags after in-place EP->TP resharding."""
    targets = [experts]
    routed = getattr(experts, "routed_experts", None)
    if routed is not None and routed is not experts:
        targets.append(routed)
    for tgt in targets:
        moe_cfg = getattr(tgt, "moe_config", None)
        if moe_cfg is not None:
            p_cfg = getattr(moe_cfg, "moe_parallel_config", None)
            if p_cfg is not None:
                # Write load-bearing FusedMoEParallelConfig fields directly so a
                # schema change or frozen dataclass fails fast instead of leaving
                # EP routing active on TP-resharded weights. Keep `sp_size` /
                # `is_sequence_parallel` intact: under TPU_MOE_SEQUENCE_PARALLEL=1
                # each rank still passes a distinct N // tp_size token shard, so
                # MoERunner must still all-gather before TP GMM and reduce-scatter.
                p_cfg.use_ep = False
                if p_cfg.ep_size > 1 and p_cfg.tp_size == 1:
                    p_cfg.tp_size = p_cfg.ep_size
                    p_cfg.tp_rank = p_cfg.ep_rank
                    p_cfg.ep_size = 1
                    p_cfg.ep_rank = 0
            # Read-only @property on real vLLM FusedMoEConfig (delegates to p_cfg).
            _try_set(moe_cfg, "use_ep", False)
        for buf in ("_experts_start", "_expert_map", "expert_mask"):
            if buf in getattr(tgt, "_buffers", {}):
                tgt.register_buffer(buf, None, persistent=False)
            else:
                _try_set(tgt, buf, None)
        # Disarm EP fused decode runner dispatch (`fused_moe_decode.RUNNER_ARMED_ATTR`).
        _try_set(tgt, "_fused_moe_decode_armed", False)
        if hasattr(tgt, "global_num_experts"):
            _try_set(tgt, "local_num_experts", tgt.global_num_experts)
        primary_qm: Any = None
        for qm_attr in ("quant_method", "_quant_method"):
            qm = getattr(tgt, qm_attr, None)
            if qm is not None:
                if primary_qm is None:
                    primary_qm = qm
                # Clear all EP-only / decode-armed ops so stock fallback uses
                # TP GMM with its TP all-reduce:
                # - `_fused_moe_ep_op` (`layers/adapter/fused_moe_ep.py`)
                # - `_use_adaptive_fused_moe` (`quantization/{fp8,nvfp4}.py`)
                # - `_adaptive_fused_moe_op` (`adaptive_fused_moe/vllm_adapter.py`)
                # - `_routing_moe_op` (`layers/adapter/routing_moe.py`)
                # - `_fused_moe_decode_op` / `_fused_moe_decode_qm_static_dispatch`
                #   (`layers/adapter/fused_moe_decode.py`)
                _try_set(qm, "_fused_moe_ep_op", None)
                _try_set(qm, "_use_adaptive_fused_moe", False)
                _try_set(qm, "_adaptive_fused_moe_op", None)
                _try_set(qm, "_routing_moe_op", None)
                _try_set(qm, "_fused_moe_decode_op", None)
                _try_set(qm, "_fused_moe_decode_qm_static_dispatch", False)
        act_val = getattr(primary_qm, "_tpu_activation_str", None)
        if act_val is None and hasattr(tgt, "activation"):
            act_val = getattr(tgt.activation, "value", tgt.activation)
        if (
            prebuild_moe_fn is not None
            and moe_cfg is not None
            and hasattr(moe_cfg, "experts_per_token")
            and act_val is not None
        ):
            prebuild_kw: dict[str, Any] = {
                "topk": moe_cfg.experts_per_token,
                "activation": act_val,
                "use_ep": False,
                "topk_weights_float32": bool(
                    getattr(primary_qm, "_tpu_topk_weights_float32", False)
                ),
            }
            skip_padded = getattr(primary_qm, "_skip_padded_tokens", None)
            if skip_padded is not None:
                prebuild_kw["skip_padded_tokens"] = bool(skip_padded)
                prebuild_kw["has_row_info"] = bool(skip_padded)
            prebuild_moe_fn(**prebuild_kw)


def _expert_scale_attr(experts: Any, weight: str) -> str:
    found = _get_attr_or_scale_variant(experts, f"{weight}_scale_inv")
    _need(
        found is not None and isinstance(found[1], torch.Tensor),
        f"FP8 experts are missing {weight}_scale (or _scale_inv)",
    )
    assert found is not None
    return found[0]


def reshard_layer_experts_ep_to_tp(
    mlp: Any,
    tp_rank: int,
    g: Any,
    ex: ExecSpec,
    *,
    all_gather_fn: Any = None,
    prebuild_moe_fn: Any = None,
) -> None:
    """Reshard `mlp.experts` from EP (`[ER, H, 2*I]`) to TP (`[E, H, 2*IR]`)."""
    experts = get_routed_experts(mlp)
    er = g.ER(ex.R)
    _validate_ep_to_tp_shapes(
        experts.w13_weight.data,
        experts.w2_weight.data,
        tp_rank,
        g,
        ex,
        expected_e=er,
        allow_extra_experts=True,
    )
    w13_ep = experts.w13_weight.data[:er].contiguous()
    w2_ep = experts.w2_weight.data[:er].contiguous()

    # Accept only fp8 (with scales) or bf16 (without scales).
    _need(
        w13_ep.dtype == w2_ep.dtype,
        f"w13/w2 expert dtypes differ ({w13_ep.dtype} vs {w2_ep.dtype})",
    )
    _need(
        w13_ep.dtype in (torch.float8_e4m3fn, torch.bfloat16),
        f"reshard_layer_experts_ep_to_tp supports float8_e4m3fn or bfloat16 "
        f"experts, got {w13_ep.dtype}",
    )
    fp8 = w13_ep.dtype == torch.float8_e4m3fn
    s13_attr = s2_attr = ""
    s13_ep = s2_ep = None
    if fp8:
        s13_attr = _expert_scale_attr(experts, "w13_weight")
        s2_attr = _expert_scale_attr(experts, "w2_weight")
        s13_ep = _expert_scale(
            getattr(experts, s13_attr).data, experts.w13_weight, "w13_weight"
        )[:er].contiguous()
        s2_ep = _expert_scale(
            getattr(experts, s2_attr).data, experts.w2_weight, "w2_weight"
        )[:er].contiguous()
    else:
        for w_name in ("w13_weight", "w2_weight"):
            found = _get_attr_or_scale_variant(experts, f"{w_name}_scale_inv")
            _need(
                found is None or not isinstance(found[1], torch.Tensor),
                f"bfloat16 experts must not carry {w_name} scales",
            )

    if all_gather_fn is None:
        _need(
            ex.R == 1,
            "all_gather_fn must be provided to reshard_layer_experts_ep_to_tp "
            "when R > 1",
        )
        w13_all, w2_all, s13_all, s2_all = w13_ep, w2_ep, s13_ep, s2_ep
    else:
        w13_all = all_gather_fn(w13_ep)
        w2_all = all_gather_fn(w2_ep)
        s13_all = all_gather_fn(s13_ep) if fp8 else None
        s2_all = all_gather_fn(s2_ep) if fp8 else None

    w13_tp, w2_tp, s13_tp, s2_tp = reshard_experts_ep_to_tp_local(
        w13_all, w2_all, s13_all, s2_all, tp_rank=tp_rank, g=g, ex=ex
    )
    del w13_all, w2_all, s13_all, s2_all
    del w13_ep, w2_ep, s13_ep, s2_ep

    experts.w13_weight = torch.nn.Parameter(w13_tp, requires_grad=False)
    experts.w2_weight = torch.nn.Parameter(w2_tp, requires_grad=False)
    synced = [experts.w13_weight, experts.w2_weight]
    if s13_tp is not None and s2_tp is not None:
        s13_new_param = torch.nn.Parameter(s13_tp, requires_grad=False)
        s2_new_param = torch.nn.Parameter(s2_tp, requires_grad=False)
        setattr(experts, s13_attr, s13_new_param)
        setattr(experts, s2_attr, s2_new_param)
        synced += [s13_new_param, s2_new_param]

    if w13_tp.device.type == "tpu":
        from torch_tpu._internal import sync

        sync.synchronize(tensors=synced, wait=True)

    apply_tp_moe_flags(
        getattr(mlp, "experts", experts), prebuild_moe_fn=prebuild_moe_fn
    )


__all__ = [
    "ExpertCopyPlacement",
    "KEEP_VLLM_LAYOUT_ATTR",
    "TorchArrayOps",
    "VLLMWeightSource",
    "WEIGHT_FLIPPED_ATTR",
    "apply_tp_moe_flags",
    "extract_ecopy_layer",
    "find_backbone",
    "get_routed_experts",
    "load_vllm_weights",
    "reshard_experts_ep_to_tp_local",
    "reshard_layer_experts_ep_to_tp",
]
