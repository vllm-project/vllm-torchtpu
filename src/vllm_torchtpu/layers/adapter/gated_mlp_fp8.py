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
"""Torch adapter for the fused Pallas gated-MLP activation + dynamic FP8 quant op."""

import ast
import functools
import importlib
import inspect
import textwrap
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, NamedTuple, cast

import jax.experimental.pallas.tpu as pltpu
import torch
import torch.nn as nn
from torch_tpu._internal import pallas
from vllm.config import get_current_vllm_config_or_none
from vllm.distributed import tensor_model_parallel_all_reduce
from vllm.model_executor.layers.activation import GeluAndMul, SiluAndMul
from vllm.model_executor.layers.linear import (
    MergedColumnParallelLinear,
    RowParallelLinear,
)

from vllm_torchtpu import additional_config_flags, envs
from vllm_torchtpu.kernels.gated_mlp_fp8 import (
    LANE_ALIGN,
    GatedActivationKind,
    fused_gated_act_fp8_matmul,
)
from vllm_torchtpu.layers.adapter.linear import defers_bias
from vllm_torchtpu.layers.adapter.linear_common import KEEP_VLLM_LAYOUT_ATTR
from vllm_torchtpu.layers.adapter.quantization.fp8 import VllmFp8LinearMethodTPU
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.tpu_info import get_chip_version

if TYPE_CHECKING:
    from vllm.config import ModelConfig, VllmConfig

logger = init_logger(__name__)


class _GatedMLPTarget(NamedTuple):
    architectures: frozenset[str]
    module: str
    class_name: str


class _FusedDownProj(NamedTuple):
    act_kind: int
    act_fn: nn.Module
    down_proj: RowParallelLinear
    w8a16_max_rows: int
    tp_size: int
    tp_rank: int
    reduce_results: bool
    gate_up_proj: nn.Module | None = None


# Restricted to Gemma4MLP on Gemma4ForCausalLM where end-to-end serving, GSM8K
# accuracy, and greedy parity are validated on TPU v7x.
_ALLOWED_GATED_MLP_TARGETS: tuple[_GatedMLPTarget, ...] = (
    _GatedMLPTarget(
        architectures=frozenset({"Gemma4ForCausalLM"}),
        module="vllm.model_executor.models.gemma4",
        class_name="Gemma4MLP",
    ),
)


def _fake_fused_gated_act_fp8_matmul(
    gate_up: torch.Tensor,
    w_q: torch.Tensor,
    w_s: torch.Tensor,
    act_kind: int = int(GatedActivationKind.GELU_TANH),
    w8a16_max_rows: int = 0,
    vmem_capacity_bytes: int = 0,
) -> torch.Tensor:
    del w_s, act_kind, w8a16_max_rows, vmem_capacity_bytes
    return torch.empty(
        gate_up.shape[0],
        w_q.shape[-1],
        dtype=gate_up.dtype,
        device=gate_up.device,
    )


# Registered at import time rather than lazily behind a Lock because Dynamo
# traces through MLP forward under fullgraph compilation (same pattern as router_topk).
_fp8_op = pallas.jax_op(
    "pallas::fused_gated_act_fp8_matmul", fused_gated_act_fp8_matmul
)
_fp8_op.register_fake(_fake_fused_gated_act_fp8_matmul)


_ACT_GELU_TANH = int(GatedActivationKind.GELU_TANH)
_ACT_SILU = int(GatedActivationKind.SILU)


def _resolve_act_kind(act_fn: nn.Module) -> int | None:
    if type(act_fn) is GeluAndMul:
        if act_fn.approximate == "tanh":
            return _ACT_GELU_TANH
        # Exact GeLU lowers to erfc, which Pallas TPU lowering does not implement.
        return None
    if type(act_fn) is SiluAndMul:
        return _ACT_SILU
    return None


def _is_standard_unpack_call(
    stmt: ast.stmt, self_name: str, attr_name: str, arg_name: str
) -> str | None:
    """Matches ``lhs, _ = self.<attr_name>(<arg_name>)`` and returns ``lhs``."""
    if not isinstance(stmt, ast.Assign) or len(stmt.targets) != 1:
        return None
    target = stmt.targets[0]
    if not isinstance(target, ast.Tuple) or len(target.elts) != 2:
        return None
    lhs, ignored = target.elts
    if not isinstance(lhs, ast.Name) or not isinstance(ignored, ast.Name):
        return None
    if ignored.id != "_":
        return None
    call = stmt.value
    if (
        not isinstance(call, ast.Call)
        or len(call.args) != 1
        or call.keywords
        or not isinstance(call.args[0], ast.Name)
        or call.args[0].id != arg_name
    ):
        return None
    func = call.func
    if (
        not isinstance(func, ast.Attribute)
        or func.attr != attr_name
        or not isinstance(func.value, ast.Name)
        or func.value.id != self_name
    ):
        return None
    return lhs.id


def _matches_standard_gated_mlp_forward(fn: Callable) -> bool:
    """True iff ``fn`` is strictly ``gate_up, _ = self.gate_up_proj(x);
    x = self.act_fn(gate_up); x, _ = self.down_proj(x); return x``."""
    try:
        src = textwrap.dedent(inspect.getsource(fn))
        tree = ast.parse(src)
    except (OSError, TypeError, SyntaxError):
        return False

    if len(tree.body) != 1 or not isinstance(tree.body[0], ast.FunctionDef):
        return False
    fdef = tree.body[0]
    if len(fdef.args.args) != 2 or fdef.args.vararg or fdef.args.kwarg:
        return False
    self_name = fdef.args.args[0].arg
    in_name = fdef.args.args[1].arg

    body = fdef.body
    if (
        body
        and isinstance(body[0], ast.Expr)
        and isinstance(body[0].value, ast.Constant)
        and isinstance(body[0].value.value, str)
    ):
        body = body[1:]
    if len(body) != 4:
        return False

    v_gate_up = _is_standard_unpack_call(body[0], self_name, "gate_up_proj", in_name)
    if v_gate_up is None:
        return False

    stmt1 = body[1]
    if (
        not isinstance(stmt1, ast.Assign)
        or len(stmt1.targets) != 1
        or not isinstance(stmt1.targets[0], ast.Name)
    ):
        return False
    v_act = stmt1.targets[0].id
    call1 = stmt1.value
    if (
        not isinstance(call1, ast.Call)
        or len(call1.args) != 1
        or call1.keywords
        or not isinstance(call1.args[0], ast.Name)
        or call1.args[0].id != v_gate_up
        or not isinstance(call1.func, ast.Attribute)
        or call1.func.attr != "act_fn"
        or not isinstance(call1.func.value, ast.Name)
        or call1.func.value.id != self_name
    ):
        return False

    v_out = _is_standard_unpack_call(body[2], self_name, "down_proj", v_act)
    if v_out is None:
        return False

    stmt3 = body[3]
    return (
        isinstance(stmt3, ast.Return)
        and isinstance(stmt3.value, ast.Name)
        and stmt3.value.id == v_out
    )


# Upstream Gemma4MTP (vllm/model_executor/models/gemma4_mtp.py) constructs
# Gemma4MultiTokenPredictor(..., prefix=maybe_prefix(prefix, "draft_model")),
# giving drafter MLPs prefix "draft_model.layers.{i}.mlp.down_proj".
_DRAFTER_PREFIX = "draft_model."


def _log_fallback_once(reason: str) -> None:
    # Skip under TorchDynamo symbolic tracing, which rejects custom Logger
    # methods under fullgraph=True (see moe_routing).
    if not torch.compiler.is_compiling():
        logger.info_once("Skipping TPU fused gated-MLP FP8: %s", reason)


def _resolve_fused_down_proj(
    act_fn: nn.Module, down_proj: nn.Module
) -> _FusedDownProj | str:
    """Validate static layer/weight properties once and return resolved params."""
    act_kind = _resolve_act_kind(act_fn)
    if act_kind is None:
        return f"unsupported activation {type(act_fn).__name__}"
    if not isinstance(down_proj, RowParallelLinear):
        return f"down_proj is {type(down_proj).__name__}, expected RowParallelLinear"
    if down_proj.prefix.startswith(_DRAFTER_PREFIX):
        return "drafter prefix (draft_model.*) excluded"
    quant_method = down_proj.quant_method
    if not isinstance(quant_method, VllmFp8LinearMethodTPU):
        return f"unsupported quant_method {type(quant_method).__name__}"
    weight = getattr(down_proj, "weight", None)
    weight_scale = getattr(down_proj, "weight_scale", None)
    if (
        weight is None
        or weight_scale is None
        or not isinstance(weight, torch.Tensor)
        or not isinstance(weight_scale, torch.Tensor)
    ):
        return "missing down_proj weight or weight_scale"
    if not down_proj.input_is_parallel:
        return "down_proj.input_is_parallel is False"
    if down_proj.return_bias is False:
        return "down_proj.return_bias is False"
    if down_proj.skip_bias_add:
        return "down_proj.skip_bias_add is True"
    if getattr(down_proj, KEEP_VLLM_LAYOUT_ATTR, False):
        return f"down_proj has {KEEP_VLLM_LAYOUT_ATTR}=True"
    if (
        weight.ndim != 2
        or weight.shape[0] < LANE_ALIGN
        or weight.shape[0] % LANE_ALIGN != 0
    ):
        return f"unsupported down_proj weight shape {tuple(weight.shape)}"
    if weight.dtype != torch.float8_e4m3fn:
        return f"unsupported down_proj weight dtype {weight.dtype}"
    if weight_scale.ndim != 1 or weight_scale.shape[0] not in (1, weight.shape[1]):
        return (
            "non-channel/tensor down_proj weight_scale shape "
            f"{tuple(weight_scale.shape)}"
        )
    return _FusedDownProj(
        act_kind=act_kind,
        act_fn=act_fn,
        down_proj=down_proj,
        w8a16_max_rows=int(quant_method.w8a16_max_rows),
        tp_size=int(down_proj.tp_size),
        tp_rank=int(down_proj.tp_rank),
        reduce_results=bool(down_proj.reduce_results),
    )


def _run_unfused_act_down(
    gate_up: torch.Tensor, act_fn: nn.Module, down_proj: nn.Module
) -> torch.Tensor:
    act_out = act_fn(gate_up)
    res = down_proj(act_out)
    return res[0] if isinstance(res, tuple) else res


def _run_fused_or_fallback(
    gate_up: torch.Tensor,
    act_fn: nn.Module,
    down_proj: RowParallelLinear,
    spec: _FusedDownProj,
    vmem_capacity_bytes: int,
) -> torch.Tensor:
    weight = cast("torch.Tensor", down_proj.weight)
    weight_scale = cast("torch.Tensor", down_proj.weight_scale)
    if (
        gate_up.device.type != "tpu"
        or gate_up.dtype != torch.bfloat16
        or gate_up.shape[-1] != 2 * weight.shape[0]
    ):
        _log_fallback_once(
            f"incompatible gate_up (device={gate_up.device.type}, "
            f"dtype={gate_up.dtype}, shape={tuple(gate_up.shape)})"
        )
        return _run_unfused_act_down(gate_up, act_fn, down_proj)

    orig_out_shape = (*gate_up.shape[:-1], weight.shape[1])
    gate_up_2d = gate_up.reshape(-1, gate_up.shape[-1])
    out_2d = _fp8_op(
        gate_up_2d,
        weight,
        weight_scale,
        spec.act_kind,
        spec.w8a16_max_rows,
        vmem_capacity_bytes,
    )
    out = out_2d.reshape(orig_out_shape)
    if spec.reduce_results and spec.tp_size > 1:
        out = tensor_model_parallel_all_reduce(out)
    bias = down_proj.bias
    # Always add bias after the TP all-reduce when defers_bias(down_proj) is True
    # so per-rank FX graphs stay identical (matching TpuRowParallelLinear).
    if bias is not None and (defers_bias(down_proj) or spec.tp_rank == 0):
        out = out + bias
    return out


_SPEC_ATTR = "_tpu_fused_gated_mlp_spec"
_UNSET = object()


def _resolve_mlp_spec(mlp: nn.Module) -> _FusedDownProj | str:
    gate_up_proj = mlp.gate_up_proj
    act_fn = mlp.act_fn
    down_proj = mlp.down_proj
    if type(gate_up_proj) is not MergedColumnParallelLinear:
        return (
            f"gate_up_proj is {type(gate_up_proj).__name__}, "
            "expected MergedColumnParallelLinear"
        )
    if not isinstance(act_fn, nn.Module) or not isinstance(down_proj, nn.Module):
        return "act_fn or down_proj is not an nn.Module"
    spec_or_reason = _resolve_fused_down_proj(act_fn, down_proj)
    if isinstance(spec_or_reason, str):
        return spec_or_reason
    return spec_or_reason._replace(gate_up_proj=gate_up_proj)


def prepare_fused_gated_mlp_modules(model: nn.Module) -> int:
    """Resolve and cache static fused-MLP eligibility once after weights load.

    Runs outside TorchDynamo compilation so ``info_once`` fallback diagnostics
    always fire in normal serving and the traced forward reads only the cached
    ``_FusedDownProj`` (or ``None``).
    """
    fused_count = 0
    for module in model.modules():
        if not getattr(type(module).forward, "_tpu_fused_gated_mlp", False):
            continue
        spec_or_reason = _resolve_mlp_spec(module)
        if isinstance(spec_or_reason, str):
            setattr(module, _SPEC_ATTR, None)
            logger.info_once("Skipping TPU fused gated-MLP FP8: %s", spec_or_reason)
        else:
            setattr(module, _SPEC_ATTR, spec_or_reason)
            fused_count += 1
    return fused_count


def _hook_process_weights_after_loading() -> None:
    """Resolve patched MLP specs once right after model weights are processed."""
    from vllm.model_executor.model_loader import base_loader

    orig_process = base_loader.process_weights_after_loading
    if getattr(orig_process, "_tpu_resolves_fused_gated_mlp", False):
        return

    @functools.wraps(orig_process)
    def process_weights_after_loading(model, model_config, target_device):
        result = orig_process(model, model_config, target_device)
        prepare_fused_gated_mlp_modules(model)
        return result

    cast("Any", process_weights_after_loading)._tpu_resolves_fused_gated_mlp = True
    base_loader.process_weights_after_loading = process_weights_after_loading


def _make_fused_mlp_forward(
    orig_forward: Callable, vmem_capacity_bytes: int
) -> Callable:
    @functools.wraps(orig_forward)
    def _fused_forward(self: nn.Module, x: torch.Tensor) -> torch.Tensor:
        cached = getattr(self, _SPEC_ATTR, _UNSET)
        if cached is _UNSET:
            spec_or_reason = _resolve_mlp_spec(self)
            if isinstance(spec_or_reason, str):
                _log_fallback_once(spec_or_reason)
                return orig_forward(self, x)
            spec = spec_or_reason
        elif cached is None:
            return orig_forward(self, x)
        else:
            spec = cast("_FusedDownProj", cached)
            if (
                self.gate_up_proj is not spec.gate_up_proj
                or self.act_fn is not spec.act_fn
                or self.down_proj is not spec.down_proj
            ):
                _log_fallback_once(
                    "MLP submodules replaced after weight load (e.g. LoRA)"
                )
                return orig_forward(self, x)

        gate_up_proj = cast("nn.Module", self.gate_up_proj)
        gate_up, _ = gate_up_proj(x)
        return _run_fused_or_fallback(
            gate_up, spec.act_fn, spec.down_proj, spec, vmem_capacity_bytes
        )

    cast("Any", _fused_forward)._tpu_fused_gated_mlp = True
    return _fused_forward


def maybe_patch_gated_mlp(
    model_config: "ModelConfig | None" = None,
    vllm_config: "VllmConfig | None" = None,
) -> bool | None:
    """Patches allowlisted dense gated-MLP classes (``Gemma4MLP``) on TPU v7x."""
    if vllm_config is None:
        vllm_config = get_current_vllm_config_or_none()
    if not additional_config_flags.additional_config_bool(
        vllm_config, additional_config_flags.FUSED_GATED_MLP_FP8_KEY
    ):
        return False
    if model_config is None:
        return False
    chip_version = get_chip_version()
    if chip_version != pltpu.ChipVersion.TPU_7X:
        logger.warning_once(
            "tpu_fused_gated_mlp_fp8 is enabled, but chip_version=%s is not "
            "TPU_7X; keeping unfused gated MLP.",
            chip_version,
        )
        return None
    if model_config.quantization is None and not envs.QUANTIZE_ON_LOAD_PREFIXES:
        logger.warning_once(
            "tpu_fused_gated_mlp_fp8 is enabled, but model_config.quantization=%r "
            "and QUANTIZE_ON_LOAD_PREFIXES is unset; keeping unfused gated MLP.",
            model_config.quantization,
        )
        return False

    archs = set(model_config.architectures or ())
    matched_targets = [
        target for target in _ALLOWED_GATED_MLP_TARGETS if archs & target.architectures
    ]
    if not matched_targets:
        logger.warning_once(
            "tpu_fused_gated_mlp_fp8 is enabled, but architectures=%r are not "
            "allowlisted; keeping unfused gated MLP.",
            tuple(sorted(archs)),
        )
        return False

    # Query static chip VMEM once outside Dynamo tracing so the compiled forward
    # path sees a plain integer constant rather than calling into tpu_info.
    vmem_capacity_bytes = int(
        pltpu.get_tpu_info_for_chip(pltpu.ChipVersion.TPU_7X, 1).vmem_capacity_bytes
    )

    patched_names: list[str] = []
    for target in matched_targets:
        mod = importlib.import_module(target.module)
        cls = getattr(mod, target.class_name, None)
        if cls is None:
            logger.warning_once(
                "Skipping TPU fused gated-MLP patch: %s.%s not found.",
                target.module,
                target.class_name,
            )
            continue
        fwd = cls.__dict__.get("forward")
        if fwd is None:
            logger.warning_once(
                "Skipping TPU fused gated-MLP patch: %s.%s defines no forward.",
                target.module,
                target.class_name,
            )
            continue
        if getattr(fwd, "_tpu_fused_gated_mlp", False):
            continue
        if not _matches_standard_gated_mlp_forward(fwd):
            logger.warning(
                "Skipping TPU fused gated-MLP patch for %s.%s: "
                "forward signature changed.",
                target.module,
                target.class_name,
            )
            continue
        cls.forward = _make_fused_mlp_forward(fwd, vmem_capacity_bytes)  # type: ignore[method-assign]
        patched_names.append(f"{target.module}.{target.class_name}")

    if patched_names:
        _hook_process_weights_after_loading()
        logger.info(
            "Applied TPU patch: fused Pallas gated-MLP activation+FP8 (%s)",
            ", ".join(patched_names),
        )
    return None
