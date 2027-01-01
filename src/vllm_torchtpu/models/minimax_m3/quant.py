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
"""MiniMax M3 checkpoint quantization: MXFP8 linears, NVFP4 routed experts.

The checkpoint's `quant_method: mxfp8` config also carries the routed experts'
compressed-tensors NVFP4 scheme (`moe_quant_algo`). The target model's MXFP8
linears stay e4m3 with one power-of-two scale per output channel
(`requantize_mxfp8_per_channel`), which halves the weight bytes every decode
step streams; the DSpark draft's linears are dequantized to bf16, which its
column-parallel matmuls read raw (with TPU_MINIMAX_M3_FP8_DRAFT_LINEARS its
MLP linears stay e4m3 too). The experts reuse the TPU NVFP4 MoE path
after renaming the compressed-tensors tensors to ModelOpt's.
"""

import dataclasses
import math
from typing import Any

import jax
import jax.numpy as jnp
import torch
from torch_tpu._internal import pallas
from vllm.model_executor.layers.fused_moe import RoutedExperts
from vllm.model_executor.layers.linear import (
    LinearBase,
    LinearMethodBase,
    register_weight_loader_v2_supported_method,
)
from vllm.model_executor.layers.quantization import register_quantization_config
from vllm.model_executor.layers.quantization.base_config import QuantizeMethodBase
from vllm.model_executor.parameter import ModelWeightParameter
from vllm.model_executor.utils import replace_parameter

import vllm_torchtpu.envs as envs
from vllm_torchtpu.models.minimax_m3.fp8_split import (
    split_e4m3_dot_matmul,
    split_e4m3_matmul,
)
from vllm_torchtpu.layers.adapter.linear_common import (
    KEEP_VLLM_LAYOUT_ATTR,
    WEIGHT_FLIPPED_ATTR,
    _get_quantized_matmul_op,
    quantized_matmul,
)
from vllm_torchtpu.layers.adapter.quantization.nvfp4 import (
    VllmNvfp4Config,
    VllmNvfp4MoEMethod,
)
from vllm_torchtpu.layers.adapter.quantization.unquantized import (
    VllmUnquantizedFusedMoEMethod,
    VllmUnquantizedLinearMethod,
)
from vllm_torchtpu.layers.core.quant_methods import get_tpu_quant_method
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.models.minimax_m3 import norm_hoist, sp_local_shared, sp_o_proj
from vllm_torchtpu.models.minimax_m3.kernels import e4m3_dot
from vllm_torchtpu.utils import synchronize_tensors

logger = init_logger(__name__)

# From this many rows the matmul is MXU-bound and XLA's dot runs slower on an
# in-fusion e4m3 -> bf16 convert (o_proj +7%, dense up +16% at 8192 rows,
# measured) than on a bf16 copy materialized first.
_UPCAST_MIN_ROWS = 4096


def _upcast_e4m3(w: jax.Array) -> jax.Array:
    return jax.lax.optimization_barrier(w.astype(jnp.bfloat16))


# Built at import: torch_tpu cannot create a jax_op inside a traced forward.
_materialized_bf16 = pallas.jax_op("pallas::minimax_m3_upcast_e4m3", _upcast_e4m3)
_materialized_bf16.register_fake(lambda w: torch.empty_like(w, dtype=torch.bfloat16))


# Built at import: torch_tpu cannot create a jax_op inside a traced forward.
_split_e4m3 = pallas.jax_op("pallas::minimax_m3_split_e4m3_matmul", split_e4m3_matmul)
_split_e4m3.register_fake(
    lambda x, w, s: torch.empty(
        (*x.shape[:-1], w.shape[-1]), dtype=x.dtype, device=x.device
    )
)
# TPU_MINIMAX_M3_FP8_SPLIT_BF16: the same op with the split done in bf16.
def _split_e4m3_bf16_matmul(x: jax.Array, w: jax.Array, w_scale: jax.Array) -> jax.Array:
    return split_e4m3_matmul(x, w, w_scale, bf16=True)


_split_e4m3_bf16 = pallas.jax_op(
    "pallas::minimax_m3_split_e4m3_bf16_matmul", _split_e4m3_bf16_matmul
)
_split_e4m3_bf16.register_fake(
    lambda x, w, s: torch.empty(
        (*x.shape[:-1], w.shape[-1]), dtype=x.dtype, device=x.device
    )
)


# TPU_MINIMAX_M3_FP8_SPLIT_QKV_VMEM: the qkv projection's terms and dot in one
# kernel that reads the weight from VMEM (`kernels.e4m3_dot`), which XLA
# stages ahead of the call.
def _split_e4m3_vmem_matmul(x: jax.Array, w: jax.Array, w_scale: jax.Array) -> jax.Array:
    return split_e4m3_dot_matmul(x, w, w_scale, e4m3_dot.split_dot)


_split_e4m3_vmem = pallas.jax_op(
    "pallas::minimax_m3_split_e4m3_vmem", _split_e4m3_vmem_matmul
)
_split_e4m3_vmem.register_fake(
    lambda x, w, s: torch.empty(
        (*x.shape[:-1], w.shape[-1]), dtype=x.dtype, device=x.device
    )
)


def _linear_ranges(spec: str) -> list[tuple[str, int, int]]:
    """(module-name suffix, min rows, max rows) per entry of a
    ``name[@lo-hi],...`` list (an open end of ``lo-hi`` is unbounded; ";"
    also separates entries, for comma-separated env lists)."""
    out = []
    for entry in spec.replace(";", ",").split(","):
        name, _, rows = entry.strip().partition("@")
        if not name:
            continue
        lo, _, hi = rows.partition("-")
        out.append((name, int(lo) if lo else 0, int(hi) if hi else 1 << 30))
    return out


def _kernel_plan(layer: torch.nn.Module) -> str:
    """The row ranges in which TPU_MINIMAX_M3_FP8_SPLIT_VMEM_LINEARS gives this
    linear the VMEM-weight split dot, as ``lo-hi;...`` ("" for none). Rows
    are matched inside the op, where each token bucket's row count is static:
    comparing the traced row count against several ranges here would
    specialize the dynamic token dimension."""
    prefix = layer.__dict__.get("prefix", "")
    plan = [
        f"{lo}-{hi}"
        for name, lo, hi in _linear_ranges(envs.TPU_MINIMAX_M3_FP8_SPLIT_VMEM_LINEARS)
        if prefix.endswith(name)
    ]
    if plan and envs.TPU_MINIMAX_M3_FP8_SPLIT_QKV_VMEM and prefix.endswith("qkv_proj"):
        # A planned qkv_proj keeps the QKV flag's VMEM dot in its other buckets.
        plan.append(f"0-{1 << 30}")
    return ";".join(plan)


def _planned_split_matmul(
    x: jax.Array,
    w: jax.Array,
    w_scale: jax.Array,
    plan: str,
    bf16: bool,
    stream: bool = False,
) -> jax.Array:
    """`split_e4m3_matmul` through the VMEM-weight split dot when a row range
    of `plan` (`_kernel_plan`) holds this bucket and the call fits its VMEM
    limit, with `stream` through the streamed split dot when it does not,
    else the XLA split (`bf16`: TPU_MINIMAX_M3_FP8_SPLIT_BF16). Same e4m3
    terms either way."""
    k, n = w.shape
    rows = math.prod(x.shape[:-1])
    if plan_holds(plan, rows):
        if e4m3_dot.vmem_limit_bytes(rows, k, n) <= e4m3_dot.MAX_VMEM_LIMIT:
            return split_e4m3_dot_matmul(x, w, w_scale, e4m3_dot.split_dot)
        if stream and e4m3_dot.split_dot_streamed_applies(rows, k, n):
            dot = e4m3_dot.split_dot_streamed
            return split_e4m3_dot_matmul(x, w, w_scale, dot)
    return split_e4m3_matmul(x, w, w_scale, bf16=bf16)


# One op per distinct plan, built when the weights load: torch_tpu cannot
# create a jax_op inside a traced forward.
_PLANNED_OPS: dict[tuple[str, bool], Any] = {}
# Module attribute (set outside parameters) holding a linear's kernel plan.
_PLAN_ATTR = "_minimax_m3_split_plan"
# Module attribute: True on a linear whose planned split dot streams its
# weight from HBM in column blocks where the whole weight does not fit VMEM
# (a group-KV qkv_proj, TPU_MINIMAX_M3_DCP_GROUP_KV_PROJ); other linears fall
# back to the XLA split there.
STREAM_WIDE_ATTR = "_minimax_m3_stream_wide"


def _planned_op(plan: str, stream: bool = False):
    if (plan, stream) not in _PLANNED_OPS:
        bf16 = envs.TPU_MINIMAX_M3_FP8_SPLIT_BF16

        def matmul(x: jax.Array, w: jax.Array, w_scale: jax.Array) -> jax.Array:
            return _planned_split_matmul(x, w, w_scale, plan, bf16, stream)

        op = pallas.jax_op(
            f"pallas::minimax_m3_split_e4m3_planned_{len(_PLANNED_OPS)}", matmul
        )
        op.register_fake(
            lambda x, w, s: torch.empty(
                (*x.shape[:-1], w.shape[-1]), dtype=x.dtype, device=x.device
            )
        )
        _PLANNED_OPS[plan, stream] = op
    return _PLANNED_OPS[plan, stream]


# Module attribute (set outside parameters) holding a linear's widening plan:
# (row ranges as ``lo-hi;...``, smallest lo, largest hi).
_WIDEN_ATTR = "_minimax_m3_widen_plan"
# One op per distinct widening plan (and its deferred-norm form), built when
# the weights load.
_WIDEN_OPS: dict[str, Any] = {}
_WIDEN_NORM_OPS: dict[str, Any] = {}


def _widen_plan(layer: torch.nn.Module) -> tuple[str, int, int] | None:
    """The row ranges in which TPU_MINIMAX_M3_FP8_WIDEN_LINEARS gives this
    linear the VMEM-widening matmul, with their hull, capped below the
    buckets that materialize a bf16 weight copy (`_UPCAST_MIN_ROWS`). Rows
    are matched inside the op (`widen_planned_matmul`), as in
    `_kernel_plan`; `apply` compares the traced row count with the hull."""
    prefix = layer.__dict__.get("prefix", "")
    spans = [
        (lo, min(hi, _UPCAST_MIN_ROWS - 1))
        for name, lo, hi in _linear_ranges(envs.TPU_MINIMAX_M3_FP8_WIDEN_LINEARS)
        if prefix.endswith(name)
    ]
    if not spans:
        return None
    plan = ";".join(f"{lo}-{hi}" for lo, hi in spans)
    return plan, min(lo for lo, _ in spans), max(hi for _, hi in spans)


# Module attribute: the (smallest lo, largest hi) rows in which
# TPU_MINIMAX_M3_FP8_SPLIT_SKIP_LINEARS keeps this linear off the split.
_SPLIT_SKIP_ATTR = "_minimax_m3_split_skip"


def _split_skip_hull(layer: torch.nn.Module) -> tuple[int, int] | None:
    """The hull of ``layer``'s TPU_MINIMAX_M3_FP8_SPLIT_SKIP_LINEARS ranges."""
    prefix = layer.__dict__.get("prefix", "")
    spans = [
        (lo, hi)
        for name, lo, hi in _linear_ranges(envs.TPU_MINIMAX_M3_FP8_SPLIT_SKIP_LINEARS)
        if prefix.endswith(name)
    ]
    if not spans:
        return None
    return min(lo for lo, _ in spans), max(hi for _, hi in spans)


def plan_holds(plan: str, rows: int) -> bool:
    """Whether a row range (``lo-hi;...``) of a widening plan holds ``rows``."""
    spans = (span.partition("-") for span in plan.split(";"))
    return any(int(lo) <= rows <= int(hi) for lo, _, hi in spans)


def widen_matmul_kernel(plan: str, rows: int, k: int, n: int) -> bool:
    """Whether `widen_planned_matmul` runs `e4m3_dot.widen_matmul` on rows x
    [k, n]: a row range of `plan` holds the bucket and the call fits its VMEM
    limit."""
    return plan_holds(plan, rows) and e4m3_dot.widen_matmul_applies(rows, k, n)


def widen_norm_matmul_kernel(plan: str, rows: int, k: int, n: int) -> bool:
    """`widen_matmul_kernel` of `widen_norm_planned_matmul`'s kernel."""
    return plan_holds(plan, rows) and e4m3_dot.widen_norm_matmul_applies(rows, k, n)


def _fp8_w8a8_applies(rows: int) -> bool:
    """Whether `rows` falls inside the opt-in
    `[TPU_MINIMAX_M3_FP8_W8A8_MIN_ROWS, TPU_MINIMAX_M3_FP8_W8A8_MAX_ROWS]`
    dynamic FP8 e4m3fn x e4m3fn MXU range (default `max_rows = 0`: off)."""
    hi = envs.TPU_MINIMAX_M3_FP8_W8A8_MAX_ROWS
    return hi > 0 and max(1, envs.TPU_MINIMAX_M3_FP8_W8A8_MIN_ROWS) <= rows <= hi


def _w8a8_vmem_matmul(x: jax.Array, w: jax.Array, w_scale: jax.Array) -> jax.Array:
    k, n = w.shape
    rows = math.prod(x.shape[:-1])
    out = e4m3_dot.w8a8_matmul(x.reshape(rows, k), w, w_scale.astype(x.dtype))
    return out.reshape(*x.shape[:-1], n)


_w8a8_vmem = pallas.jax_op("pallas::minimax_m3_w8a8_vmem", _w8a8_vmem_matmul)
_w8a8_vmem.register_fake(
    lambda x, w, s: torch.empty(
        (*x.shape[:-1], w.shape[-1]), dtype=x.dtype, device=x.device
    )
)


def widen_planned_matmul(
    x: jax.Array, w: jax.Array, w_scale: jax.Array, plan: str
) -> jax.Array:
    """``apply``'s bf16 path, ``x @ bf16(w) * w_scale``, through
    `e4m3_dot.widen_matmul` where `widen_matmul_kernel`. Same bits either way."""
    k, n = w.shape
    rows = math.prod(x.shape[:-1])
    w_scale = w_scale.astype(x.dtype)
    if widen_matmul_kernel(plan, rows, k, n):
        out = e4m3_dot.widen_matmul(x.reshape(rows, k), w, w_scale)
        return out.reshape(*x.shape[:-1], n)
    return jnp.dot(x, w.astype(x.dtype)) * w_scale


def _widen_op(plan: str):
    if plan not in _WIDEN_OPS:

        def matmul(x: jax.Array, w: jax.Array, w_scale: jax.Array) -> jax.Array:
            return widen_planned_matmul(x, w, w_scale, plan)

        op = pallas.jax_op(f"pallas::minimax_m3_widen_e4m3_{len(_WIDEN_OPS)}", matmul)
        op.register_fake(
            lambda x, w, s: torch.empty(
                (*x.shape[:-1], w.shape[-1]), dtype=x.dtype, device=x.device
            )
        )
        _WIDEN_OPS[plan] = op
    return _WIDEN_OPS[plan]


@dataclasses.dataclass
class NormedRows:
    """Rows a GemmaRMSNorm normalizes, left to the consuming linear's kernel
    (`add_norm_deferred`): the residual-stream ``rows`` [T, K], each row's
    ``inv_rms`` [T] (f32) and the norm's f32 ``weight`` (``1 + w``) [K]."""

    rows: torch.Tensor
    inv_rms: torch.Tensor
    weight: torch.Tensor


def add_norm_deferred(
    x: torch.Tensor, residual: torch.Tensor, norm: torch.nn.Module
) -> tuple[NormedRows, torch.Tensor]:
    """``norm(x, residual)`` (the `tpu` IR provider's fused_add_rms_norm,
    layers/adapter/ir_ops.py) up to its final multiplies, which the
    consuming linear applies in its kernel (`widen_norm_applies`): the new
    residual is the rounded sum, its FP32 mean square gives the rows'
    inverse RMS."""
    residual = (x.to(torch.float32) + residual.to(torch.float32)).to(x.dtype)
    r = residual.to(torch.float32)
    inv_rms = torch.rsqrt(r.pow(2).mean(dim=-1) + norm.variance_epsilon)
    return NormedRows(residual, inv_rms, norm_hoist.gemma_weight(norm)), residual


def _split_takes(layer: torch.nn.Module, rows: int) -> bool:
    """Whether `apply` runs ``layer``'s bf16 rows of this bucket split-e4m3:
    the TPU_MINIMAX_M3_FP8_SPLIT_* buckets, except those inside the hull of
    the linear's TPU_MINIMAX_M3_FP8_WIDEN_LINEARS plan, which take the bf16
    path's math (the widening op, as above the split). Only the hull is
    compared with the traced row count (`_widen_plan`), and likewise the hull
    of TPU_MINIMAX_M3_FP8_SPLIT_SKIP_LINEARS, which keeps the bf16 path."""
    if not (
        max(1, envs.TPU_MINIMAX_M3_FP8_SPLIT_MIN_ROWS)
        <= rows
        <= envs.TPU_MINIMAX_M3_FP8_SPLIT_MAX_ROWS
    ):
        return False
    skip = layer.__dict__.get(_SPLIT_SKIP_ATTR)
    if skip is not None and skip[0] <= rows <= skip[1]:
        return False
    widen = layer.__dict__.get(_WIDEN_ATTR)
    return widen is None or not widen[1] <= rows <= widen[2]


def widen_norm_applies(layer: torch.nn.Module, rows: int) -> bool:
    """Whether ``layer`` (a qkv_proj) takes `NormedRows` at this bucket: an
    e4m3 linear whose TPU_MINIMAX_M3_FP8_WIDEN_LINEARS plan holds the bucket,
    outside the buckets `apply` gives another path (split, W8A8, fp8 cast)."""
    widen = layer.__dict__.get(_WIDEN_ATTR)
    return (
        widen is not None
        and not _split_takes(layer, rows)
        and not _fp8_w8a8_applies(rows)
        and widen[1] <= rows <= widen[2]
        and not _fp8_cast_applies(layer, rows)
    )


def widen_plan(layer: torch.nn.Module) -> str | None:
    """``layer``'s TPU_MINIMAX_M3_FP8_WIDEN_LINEARS row plan, if it has one."""
    widen = layer.__dict__.get(_WIDEN_ATTR)
    return widen[0] if widen else None


def widen_norm_kernel_applies(layer: torch.nn.Module, rows: int) -> bool:
    """Whether ``apply_normed_rows`` runs ``layer`` (a qkv_proj) on this bucket
    as `e4m3_dot.widen_norm_matmul` (`widen_norm_planned_matmul`'s kernel
    branch)."""
    if not widen_norm_applies(layer, rows):
        return False
    k, n = sp_o_proj.local_weight(layer).shape
    return widen_norm_matmul_kernel(layer.__dict__[_WIDEN_ATTR][0], rows, k, n)


def widen_kernel_applies(layer: torch.nn.Module, rows: int) -> bool:
    """Whether ``apply`` runs ``layer`` (an e4m3 linear without bias) on bf16
    rows of this bucket as `e4m3_dot.widen_matmul` (`widen_planned_matmul`'s
    kernel branch)."""
    if (
        layer.weight.dtype != torch.float8_e4m3fn
        or layer._parameters.get("bias") is not None
        or not widen_norm_applies(layer, rows)
    ):
        return False
    k, n = sp_o_proj.local_weight(layer).shape
    return widen_matmul_kernel(layer.__dict__[_WIDEN_ATTR][0], rows, k, n)


def widen_norm_planned_matmul(
    r: jax.Array,
    inv_rms: jax.Array,
    weight: jax.Array,
    w: jax.Array,
    w_scale: jax.Array,
    plan: str,
) -> jax.Array:
    """`widen_planned_matmul` of `NormedRows`, normalized in
    `e4m3_dot.widen_norm_matmul` where it fits, else first in XLA."""
    k, n = w.shape
    w_scale = w_scale.astype(r.dtype)
    if widen_norm_matmul_kernel(plan, r.shape[0], k, n):
        return e4m3_dot.widen_norm_matmul(r, inv_rms, weight, w, w_scale)
    x = (r.astype(jnp.float32) * inv_rms[:, None] * weight).astype(r.dtype)
    return widen_planned_matmul(x, w, w_scale, plan)


def _widen_norm_op(plan: str):
    if plan not in _WIDEN_NORM_OPS:

        def matmul(
            r: jax.Array,
            inv_rms: jax.Array,
            weight: jax.Array,
            w: jax.Array,
            w_scale: jax.Array,
        ) -> jax.Array:
            return widen_norm_planned_matmul(r, inv_rms, weight, w, w_scale, plan)

        op = pallas.jax_op(
            f"pallas::minimax_m3_widen_norm_e4m3_{len(_WIDEN_NORM_OPS)}", matmul
        )
        op.register_fake(
            lambda r, inv, g, w, s: torch.empty(
                (r.shape[0], w.shape[-1]), dtype=r.dtype, device=r.device
            )
        )
        _WIDEN_NORM_OPS[plan] = op
    return _WIDEN_NORM_OPS[plan]



def _vmem_dot_applies(layer: torch.nn.Module, w8: torch.Tensor, rows: int) -> bool:
    """TPU_MINIMAX_M3_FP8_SPLIT_QKV_VMEM on a qkv_proj whose call fits the
    cheap VMEM limit: the 9 MiB TP8 qkv weight fits at every decode bucket,
    TP2's 36 MiB never does."""
    if not envs.TPU_MINIMAX_M3_FP8_SPLIT_QKV_VMEM or w8.dim() != 2:
        return False
    k, n = w8.shape
    return getattr(layer, "prefix", "").endswith(
        "qkv_proj"
    ) and e4m3_dot.vmem_limit_bytes(rows, k, n) <= e4m3_dot.MAX_VMEM_LIMIT


def _e4m3_rows_matmul(
    q: jax.Array, row_scale: jax.Array, w: jax.Array, w_scale: jax.Array
) -> jax.Array:
    """e4m3 rows ``q`` [T, K] with f32 row scales [T, 1] times the e4m3 weight
    [K, N] with its per-channel scale [N]: one e4m3 x e4m3 dot, f32 accumulate,
    bf16 [T, N] (TPU_MINIMAX_M3_SP_E4M3_QKV)."""
    acc = jax.lax.dot(q, w, preferred_element_type=jnp.float32)
    return (acc * row_scale * w_scale.astype(jnp.float32)).astype(jnp.bfloat16)


_e4m3_matmul = pallas.jax_op("pallas::minimax_m3_e4m3_rows_matmul", _e4m3_rows_matmul)
_e4m3_matmul.register_fake(
    lambda q, row_scale, w, w_scale: q.new_empty(
        (q.shape[0], w.shape[1]), dtype=torch.bfloat16
    )
)


_E4M3_MAX = 448.0


def _fp8_cast_matmul(x: jax.Array, w: jax.Array, scale: jax.Array) -> jax.Array:
    """``bf16(e4m3(clip(x)) @ w * scale)`` with f32 accumulation: no
    per-token scale, so the cast is elementwise and fuses into x's producer."""
    if x.dtype == jnp.float8_e4m3fn:
        x8 = x
    else:
        x8 = jnp.clip(x, -_E4M3_MAX, _E4M3_MAX).astype(jnp.float8_e4m3fn)
    acc = jax.lax.dot_general(
        x8, w, (((x.ndim - 1,), (0,)), ((), ())), preferred_element_type=jnp.float32
    )
    return (acc * scale.astype(jnp.float32).reshape(-1)).astype(jnp.bfloat16)


_fp8_cast_linear = pallas.jax_op("pallas::minimax_m3_fp8_cast_linear", _fp8_cast_matmul)
_fp8_cast_linear.register_fake(
    lambda x, w, scale: torch.empty(
        (*x.shape[:-1], w.shape[1]), dtype=torch.bfloat16, device=x.device
    )
)


def _fp8_cast_applies(layer: torch.nn.Module, rows: int) -> bool:
    min_rows = envs.TPU_MINIMAX_M3_FP8_CAST_MIN_ROWS
    if not min_rows or rows < min_rows:
        return False
    prefix = layer.__dict__.get("prefix", "")
    skip = [s for s in envs.TPU_MINIMAX_M3_FP8_CAST_SKIP.split(",") if s]
    return not any(prefix.endswith(s) for s in skip)


def fp8_norm_applies(qkv_proj: torch.nn.Module, rows: int) -> bool:
    """TPU_MINIMAX_M3_FP8_CAST_NORM: the input RMSNorm emits e4m3 for a qkv
    projection that casts its activations at this bucket."""
    return (
        envs.TPU_MINIMAX_M3_FP8_CAST_NORM
        and isinstance(getattr(qkv_proj, "quant_method", None), MiniMaxM3Mxfp8LinearMethod)
        and qkv_proj.weight.dtype == torch.float8_e4m3fn
        and _fp8_cast_applies(qkv_proj, rows)
    )


def fused_add_rms_norm_e4m3(
    x: torch.Tensor,
    residual: torch.Tensor,
    gemma_weight: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """GemmaRMSNorm's fused add + norm (the `tpu` IR provider's rounding
    points: residual rounded to the activation dtype, FP32 norm, output
    rounded to it) with the output cast to e4m3 (clamped) in the same
    expression, so XLA writes the e4m3 activation once instead of a bf16
    copy that a second pass re-reads (the IR op is a fusion boundary)."""
    orig_dtype = x.dtype
    residual = (x.to(torch.float32) + residual.to(torch.float32)).to(orig_dtype)
    r = residual.to(torch.float32)
    out = r * torch.rsqrt(r.pow(2).mean(dim=-1, keepdim=True) + eps)
    out = (out * (gemma_weight.to(torch.float32) + 1.0)).to(orig_dtype)
    return out.clamp(-_E4M3_MAX, _E4M3_MAX).to(torch.float8_e4m3fn), residual


QUANT_METHOD = "mxfp8"
MXFP8_BLOCK = 32
_E8M0_BIAS = 127
_NVFP4_GROUP = 16
# The TPU MoE kernels hard-code SwiGLU-OAI's (alpha, limit, beta).
_KERNEL_SWIGLU = (1.702, 7.0, 1.0)

# The DSpark draft's quantization config names its modules
# `language_model.model.dspark.<module>`; the draft model builds them as
# `model.<module>`.
_DSPARK_PREFIX = ("language_model.model.dspark.", "model.")

# Compressed-tensors NVFP4 expert tensor suffix -> ModelOpt parameter suffix.
CT_TO_MODELOPT_EXPERT_SUFFIX = {
    ".weight_packed": ".weight",
    ".weight_global_scale": ".weight_scale_2",
    ".input_global_scale": ".input_scale",
}


def dequantize_mxfp8(weight: torch.Tensor, scale_e8m0: torch.Tensor) -> torch.Tensor:
    """``weight[n, k] * 2 ** (scale[n, k // 32] - 127)`` in bf16."""
    out_dim, in_dim = weight.shape
    scale = torch.exp2(scale_e8m0.to(torch.float32) - _E8M0_BIAS)
    w = weight.to(torch.float32).view(out_dim, in_dim // MXFP8_BLOCK, MXFP8_BLOCK)
    return (w * scale.unsqueeze(-1)).view(out_dim, in_dim).to(torch.bfloat16)


def requantize_mxfp8_per_channel(
    weight: torch.Tensor, scale_e8m0: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """MXFP8 ``weight[n, k]`` (e4m3, e8m0 scale per ``[1, 32]`` block) as e4m3
    ``[k, n]`` times a power-of-two scale per output channel, plus how many
    elements changed value.

    Each block is shifted by a power of two onto its channel's largest block
    scale, so an element is exact unless the shift takes it below e4m3's
    normal range; a matmul against it, rounded once and scaled by a power of
    two, then equals the bf16 dequantized matmul."""
    out_dim, in_dim = weight.shape
    exp = scale_e8m0.to(torch.int32)
    top = exp.amax(dim=1, keepdim=True)
    shift = torch.exp2((exp - top).to(torch.float32))
    w = weight.to(torch.float32).view(out_dim, in_dim // MXFP8_BLOCK, MXFP8_BLOCK)
    w = (w * shift.unsqueeze(-1)).view(out_dim, in_dim)
    w8 = w.to(torch.float8_e4m3fn)
    changed = int((w8.to(torch.float32) != w).sum().item())
    channel_scale = torch.exp2(top.squeeze(1).to(torch.float32) - _E8M0_BIAS)
    return w8.transpose(0, 1).contiguous(), channel_scale, changed


@register_weight_loader_v2_supported_method
class MiniMaxM3Mxfp8LinearMethod(LinearMethodBase):
    """Loads e4m3 weights with ``[1, 32]`` e8m0 scales. With ``keep_fp8`` a
    bias-free linear runs on e4m3 weights with a per-channel power-of-two
    scale (``requantize_mxfp8_per_channel``); otherwise on bf16."""

    def __init__(self, keep_fp8: bool = False) -> None:
        super().__init__()
        self.keep_fp8 = keep_fp8

    def create_weights(
        self,
        layer: torch.nn.Module,
        input_size_per_partition: int,
        output_partition_sizes: list[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs: Any,
    ) -> None:
        if input_size_per_partition % MXFP8_BLOCK:
            raise ValueError(
                f"MXFP8 needs the per-rank input size ({input_size_per_partition}) "
                f"to be a multiple of {MXFP8_BLOCK}; use a smaller tensor parallel "
                "size."
            )
        output_size_per_partition = sum(output_partition_sizes)
        weight_loader = extra_weight_attrs["weight_loader"]
        layer.logical_widths = output_partition_sizes
        layer.register_parameter(
            "weight",
            ModelWeightParameter(
                data=torch.empty(
                    output_size_per_partition,
                    input_size_per_partition,
                    dtype=torch.float8_e4m3fn,
                ),
                input_dim=1,
                output_dim=0,
                weight_loader=weight_loader,
            ),
        )
        layer.register_parameter(
            "weight_scale",
            ModelWeightParameter(
                data=torch.empty(
                    output_size_per_partition,
                    input_size_per_partition // MXFP8_BLOCK,
                    dtype=torch.uint8,
                ),
                input_dim=1,
                output_dim=0,
                weight_loader=weight_loader,
            ),
        )

    def _runs_fp8(self, layer: torch.nn.Module) -> bool:
        return (
            self.keep_fp8
            and getattr(layer, "bias", None) is None
            and not getattr(layer, KEEP_VLLM_LAYOUT_ATTR, False)
        )

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        if not self._runs_fp8(layer):
            weight = dequantize_mxfp8(layer.weight.data, layer.weight_scale.data)
            del layer.weight_scale
            replace_parameter(
                layer, "weight", torch.nn.Parameter(weight, requires_grad=False)
            )
            VllmUnquantizedLinearMethod().process_weights_after_loading(layer)
            return
        weight, scale, changed = requantize_mxfp8_per_channel(
            layer.weight.data, layer.weight_scale.data
        )
        replace_parameter(
            layer, "weight", torch.nn.Parameter(weight, requires_grad=False)
        )
        replace_parameter(
            layer,
            "weight_scale",
            torch.nn.Parameter(scale.to(torch.bfloat16), requires_grad=False),
        )
        setattr(layer, WEIGHT_FLIPPED_ATTR, True)
        if weight.device.type == "tpu":
            synchronize_tensors([layer.weight, layer.weight_scale])
        if getattr(layer, sp_o_proj.PREPARE_ATTR, False):
            # Only o_proj modules marked by TPU_MINIMAX_M3_SP_A2A_OPROJ.
            sp_o_proj.prepare(layer)
        if getattr(layer, sp_local_shared.PREPARE_ATTR, False):
            # Only shared-expert linears marked by TPU_MINIMAX_M3_SP_LOCAL_SHARED.
            sp_local_shared.prepare(layer)
        plan = _kernel_plan(layer)
        stream = layer.__dict__.get(STREAM_WIDE_ATTR, False)
        if plan:
            _planned_op(plan, stream)
            layer.__dict__[_PLAN_ATTR] = plan
            logger.info_once("MiniMax M3 split-e4m3 kernel plan %s", plan)
        widen = _widen_plan(layer)
        if widen:
            _widen_op(widen[0])
            _widen_norm_op(widen[0])
            layer.__dict__[_WIDEN_ATTR] = widen
            logger.info_once("MiniMax M3 e4m3 widening matmul plan %s", widen[0])
        skip = _split_skip_hull(layer)
        if skip:
            layer.__dict__[_SPLIT_SKIP_ATTR] = skip
            logger.info_once("MiniMax M3 split-e4m3 skipped at rows %d-%d", *skip)
        logger.info_once(
            "MXFP8 linears run on e4m3 weights with per-channel power-of-two scales."
        )
        if envs.TPU_MINIMAX_M3_FP8_W8A8_MAX_ROWS:
            # Build the op here: its lazy builder takes a lock, which Dynamo
            # cannot trace inside the forward.
            _get_quantized_matmul_op()
            logger.info_once(
                "MXFP8 linears run W8A8 (per-token e4m3 activations, fp8 MXU) "
                "for token buckets of %d..%d rows "
                "(TPU_MINIMAX_M3_FP8_W8A8_MIN_ROWS/MAX_ROWS).",
                max(1, envs.TPU_MINIMAX_M3_FP8_W8A8_MIN_ROWS),
                envs.TPU_MINIMAX_M3_FP8_W8A8_MAX_ROWS,
            )
        if envs.TPU_MINIMAX_M3_FP8_SPLIT_MAX_ROWS:
            logger.info_once(
                "TPU_MINIMAX_M3_FP8_SPLIT_MAX_ROWS=%d: MXFP8 linears run split-e4m3 "
                "activations x e4m3 weights (fp8 MXU) for token buckets of %d..%d rows.",
                envs.TPU_MINIMAX_M3_FP8_SPLIT_MAX_ROWS,
                max(1, envs.TPU_MINIMAX_M3_FP8_SPLIT_MIN_ROWS),
                envs.TPU_MINIMAX_M3_FP8_SPLIT_MAX_ROWS,
            )
        if envs.TPU_MINIMAX_M3_FP8_CAST_MIN_ROWS:
            logger.info_once(
                "TPU_MINIMAX_M3_FP8_CAST_MIN_ROWS=%d: MXFP8 linears cast "
                "activations to e4m3 (unscaled) and run fp8 x fp8 for token "
                "buckets of >= %d rows, except %s.",
                envs.TPU_MINIMAX_M3_FP8_CAST_MIN_ROWS,
                envs.TPU_MINIMAX_M3_FP8_CAST_MIN_ROWS,
                envs.TPU_MINIMAX_M3_FP8_CAST_SKIP or "none",
            )
            if envs.TPU_MINIMAX_M3_FP8_CAST_NORM:
                logger.info_once(
                    "TPU_MINIMAX_M3_FP8_CAST_NORM=1: input RMSNorms emit e4m3 for "
                    "casting qkv projections."
                )
        logger.debug(
            "MXFP8 linear %s kept e4m3: %d of %d elements below e4m3's normal "
            "range after the block shift.",
            str(tuple(weight.shape)),
            changed,
            weight.numel(),
        )

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if layer.weight.dtype != torch.float8_e4m3fn:
            return VllmUnquantizedLinearMethod().apply(layer, x, bias)
        # The weight itself unless replicated (TPU_MINIMAX_M3_SP_A2A_OPROJ=
        # replicate, TPU_MINIMAX_M3_SP_LOCAL_SHARED).
        w8 = sp_o_proj.local_weight(layer)
        w_scale = sp_local_shared.local_scale(layer)
        rows = math.prod(x.shape[:-1])
        if _fp8_w8a8_applies(rows) and x.dtype == torch.bfloat16:
            # Rows are static at trace time, so each bucket picks one path.
            # Wide linears (N >= 1024: qkv_proj, o_proj, dense MLP, shared down)
            # and small-batch buckets (rows <= 256) run the VMEM-staged Pallas
            # FP8 W8A8 kernel; narrow large-batch linears (e.g.
            # shared_experts.gate_up N=768 at T>=448) stay on XLA's
            # quantized_matmul so it fuses with SwiGLU-OAI.
            if (
                w8.dim() == 2
                and (w8.shape[1] >= 1024 or rows <= 256)
                and e4m3_dot.w8a8_matmul_applies(rows, w8.shape[0], w8.shape[1])
            ):
                return _w8a8_vmem(x, w8, w_scale)
            return quantized_matmul(x, w8, w_scale)
        if x.dtype == torch.bfloat16 and _split_takes(layer, rows):
            plan = layer.__dict__.get(_PLAN_ATTR) if w8.dim() == 2 else None
            if plan:
                stream = layer.__dict__.get(STREAM_WIDE_ATTR, False)
                return _PLANNED_OPS[plan, stream](x, w8, w_scale)
            if _vmem_dot_applies(layer, w8, rows):
                return _split_e4m3_vmem(x, w8, w_scale)
            if envs.TPU_MINIMAX_M3_FP8_SPLIT_BF16:
                return _split_e4m3_bf16(x, w8, w_scale)
            return _split_e4m3(x, w8, w_scale)
        if x.dtype == torch.float8_e4m3fn:
            # Already cast by its producer (fused_add_rms_norm_e4m3).
            return _fp8_cast_linear(x, w8, w_scale)
        if x.dtype == torch.bfloat16 and _fp8_cast_applies(layer, rows):
            if envs.TPU_MINIMAX_M3_FP8_CAST_IN_TORCH:
                # Cast outside the jax_op, so XLA can fuse it into x's
                # producer (the op boundary kept it a separate pass).
                x = x.clamp(-_E4M3_MAX, _E4M3_MAX).to(torch.float8_e4m3fn)
            return _fp8_cast_linear(x, w8, w_scale)
        widen = layer.__dict__.get(_WIDEN_ATTR) if w8.dim() == 2 else None
        if widen and widen[1] <= rows <= widen[2] and x.dtype == torch.bfloat16:
            return _WIDEN_OPS[widen[0]](x, w8, w_scale)
        if rows >= _UPCAST_MIN_ROWS and x.dtype == torch.bfloat16:
            weight = _materialized_bf16(w8)
        else:
            weight = w8.to(x.dtype)
        # The scale is a power of two, so this rounds once, like x @ bf16(W).
        return torch.matmul(x, weight) * w_scale

    def apply_normed_rows(self, layer: torch.nn.Module, x: NormedRows) -> torch.Tensor:
        """``apply`` of the rows `x` normalizes to, in the widening kernel
        (only where `widen_norm_applies`)."""
        plan = layer.__dict__[_WIDEN_ATTR][0]
        w8 = sp_o_proj.local_weight(layer)
        op = _WIDEN_NORM_OPS[plan]
        return op(x.rows, x.inv_rms, x.weight, w8, sp_local_shared.local_scale(layer))

    def apply_e4m3_rows(
        self,
        layer: torch.nn.Module,
        q: torch.Tensor,
        row_scale: torch.Tensor,
        cols: slice | None = None,
        weights: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """``apply`` of the rows ``q * row_scale`` (e4m3 [T, K], f32 [T, 1]),
        as an e4m3 x e4m3 matmul when the weight is e4m3 (an SP step's e4m3
        all-gather, TPU_MINIMAX_M3_SP_E4M3_QKV). ``cols`` (e4m3 weights
        only) computes just those output columns, each as in the full
        product. ``weights``: `e4m3_weights` views taken by the caller."""
        if layer.weight.dtype != torch.float8_e4m3fn:
            if cols is not None or weights is not None:
                raise ValueError("output columns and weight views need an e4m3 weight")
            return self.apply(layer, (q.float() * row_scale).to(torch.bfloat16))
        if weights is None:
            w8 = sp_o_proj.local_weight(layer)
            w_scale = sp_local_shared.local_scale(layer)
        else:
            w8, w_scale = weights
        if cols is not None:
            w8, w_scale = w8[:, cols], w_scale[cols]
        return _e4m3_matmul(q, row_scale, w8, w_scale)

    @staticmethod
    def e4m3_weights(layer: torch.nn.Module) -> tuple[torch.Tensor, torch.Tensor]:
        """Views of (this rank's e4m3 weight [K, N], per-channel scale [N])
        that `apply_e4m3_rows` contracts, read in that order: a caller that
        must read them earlier than that call (graph input order) passes
        these as its ``weights``."""
        w8 = sp_o_proj.local_weight(layer)
        w_scale = sp_local_shared.local_scale(layer)
        return w8.view(w8.shape), w_scale.view(w_scale.shape)


class MiniMaxM3Nvfp4MoEMethod(VllmNvfp4MoEMethod):
    """Compressed-tensors NVFP4 experts on the TPU NVFP4 MoE path.

    The model loader renames the tensors with `CT_TO_MODELOPT_EXPERT_SUFFIX`.
    Compressed-tensors stores the reciprocal of ModelOpt's per-tensor weight
    scale, so it is inverted before the shared preparation runs.
    """

    def _resolve_tpu_activation(self, layer: torch.nn.Module) -> str:
        if layer.activation.value != "swigluoai_uninterleave":
            raise NotImplementedError(
                f"MiniMax M3 experts use swigluoai_uninterleave, got {layer.activation}"
            )
        moe = layer.moe_config
        swiglu = (moe.swiglu_alpha, moe.swiglu_limit, moe.swiglu_beta)
        if swiglu != _KERNEL_SWIGLU:
            raise NotImplementedError(
                f"TPU MoE kernels implement SwiGLU-OAI (alpha, limit, beta)="
                f"{_KERNEL_SWIGLU}, got {swiglu}."
            )
        # The kernels' "swigluoai" reads w13 as [gate half; up half], which is
        # this checkpoint's layout already.
        return "swigluoai"

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        for name in ("w13_weight_scale_2", "w2_weight_scale_2"):
            param = getattr(layer, name)
            param.data = torch.reciprocal(param.data)
        if layer.w13_weight_scale_2.device.type == "tpu":
            synchronize_tensors([layer.w13_weight_scale_2, layer.w2_weight_scale_2])
        super().process_weights_after_loading(layer)


@register_quantization_config(get_tpu_quant_method(QUANT_METHOD))
class MiniMaxM3QuantConfig(VllmNvfp4Config):
    """TPU config for the checkpoint's ``quant_method: mxfp8`` block."""

    # Whether bias-free MXFP8 linears stay e4m3 (set by from_config).
    fp8_linears: bool = False
    # The DSpark draft's config (set by from_config). With
    # TPU_MINIMAX_M3_FP8_DRAFT_LINEARS only its MLP linears stay e4m3: at its
    # few rows the in-fusion e4m3 -> bf16 convert bounds the matmul, so the
    # small qkv/o_proj ran slower in e4m3 while gate_up/down ran faster.
    is_draft: bool = False

    @classmethod
    def get_name(cls) -> str:
        return QUANT_METHOD

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "MiniMaxM3QuantConfig":
        expected = {
            "weight_block_size": [1, MXFP8_BLOCK],
            "activation_scheme": "dynamic",
            "moe_quant_algo": "NVFP4",
            "moe_quant_format": "nvfp4-pack-quantized",
            "group_size": _NVFP4_GROUP,
        }
        got = {key: config.get(key) for key in expected}
        if got != expected:
            raise NotImplementedError(
                f"MiniMax M3 TPU quantization supports {expected}, got {got}."
            )
        old, new = _DSPARK_PREFIX
        ignored = config.get("ignored_layers") or []
        exclude_modules = [
            new + name.removeprefix(old) if name.startswith(old) else name
            for name in ignored
        ]
        quant_config = cls(
            quant_method="NVFP4",
            is_checkpoint_nvfp4_serialized=True,
            exclude_modules=exclude_modules,
            group_size=_NVFP4_GROUP,
        )
        # The draft checkpoint names its modules under the dspark prefix.
        quant_config.is_draft = any(name.startswith(old) for name in ignored)
        quant_config.fp8_linears = envs.TPU_MINIMAX_M3_FP8_LINEARS and (
            envs.TPU_MINIMAX_M3_FP8_DRAFT_LINEARS or not quant_config.is_draft
        )
        return quant_config

    def _get_checkpoint_quant_method(
        self, layer: torch.nn.Module, prefix: str
    ) -> QuantizeMethodBase | None:
        excluded = self.is_layer_excluded(prefix)
        if isinstance(layer, LinearBase):
            if excluded:
                return VllmUnquantizedLinearMethod()
            keep_fp8 = self.fp8_linears and (not self.is_draft or ".mlp." in prefix)
            return MiniMaxM3Mxfp8LinearMethod(keep_fp8)
        if isinstance(layer, RoutedExperts):
            if excluded:
                return VllmUnquantizedFusedMoEMethod(self.get_moe_config(layer))
            return MiniMaxM3Nvfp4MoEMethod(self, self.get_moe_config(layer))
        return None
