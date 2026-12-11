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
"""``TPU_FUSED_ADD_RMSNORM``: prefill-sized add + RMSNorm as one Pallas pass.

At prefill/mixed token counts XLA splits ``fused_add_rms_norm`` into a row
reduction and an apply pass that re-reads both inputs (and recomputes the
add), so each norm moves 1.5x the bytes it needs (6 tensors instead of 4).
``TpuRMSNorm`` sends these calls to ``kernels/fused_add_rmsnorm``, which reads
``x``/``residual`` once and writes ``y``/``residual`` once. Calls below the
measured crossover (``kernels/fused_add_rmsnorm_tuned_rows.py``), calls
without a residual, and decode batches keep the upstream path.

The kernel rounds like vLLM's ``native`` provider of ``fused_add_rms_norm``.
On TPU the default provider is ``tpu`` (``layers/adapter/ir_ops.py``), which
rounds at other points. So the routing is active only when ``native`` is the
first provider in the op's priority list; otherwise prefill and decode steps
would use different rounding.

``register()`` installs ``TpuRMSNorm`` in place of vLLM's ``RMSNorm``.
``layers/__init__.py`` calls it only when the variable is set, so the default
model builds the stock ``RMSNorm`` class.
"""

import functools
from threading import Lock

import jax
import torch
from torch_tpu._internal import pallas
from vllm import ir
from vllm.model_executor.custom_op import op_registry_oot
from vllm.model_executor.layers.layernorm import RMSNorm

from vllm_torchtpu import envs
from vllm_torchtpu.kernels import fused_add_rmsnorm as kernel
from vllm_torchtpu.kernels.fused_add_rmsnorm_tuned_rows import (
    MIN_ROWS_WITH_RESIDUAL,
    TunedRowsKey,
)
from vllm_torchtpu.kernels.quantized_matmul.tuned_block_sizes import get_tpu_version
from vllm_torchtpu.layers.adapter.linear_common import PREQUANT_ATTR, PrequantSlot
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

# Norms at most this wide are not looked up: the kernel did not gain at hidden
# 2048 (see kernels/fused_add_rmsnorm_tuned_rows.py), and the q/kv latent
# norms of MLA models (hidden 2048 and 512) fall in this range.
_MAX_HIDDEN_WITHOUT_GAIN = 2048

_ops: dict[float, object] = {}
_ops_lock = Lock()


def _get_op(eps: float):
    """Build (once, at model construction -- outside Dynamo) the torch op."""
    key = float(eps)
    op = _ops.get(key)
    if op is not None:
        return op
    with _ops_lock:
        op = _ops.get(key)
        if op is not None:
            return op
        tag = f"{key:.3e}".replace(".", "p").replace("-", "m").replace("+", "")

        def fn(
            x: jax.Array, residual: jax.Array, weight: jax.Array
        ) -> tuple[jax.Array, jax.Array]:
            return kernel.fused_add_rms_norm(x, residual, weight, eps=key)

        def fake(x, residual, weight):
            return torch.empty_like(x), torch.empty_like(residual)

        op = pallas.jax_op(f"pallas::fused_add_rmsnorm_r1_{tag}", fn)
        op.register_fake(fake)
        _ops[key] = op
        return op


@functools.cache
def _tpu_version() -> int:
    return get_tpu_version()


def _min_rows(hidden: int, dtype: torch.dtype) -> int | None:
    """Returns the tuned smallest row count, or None when vLLM's path is kept.

    Args:
        hidden: Size of the normalized (last) dimension.
        dtype: Activation dtype; the norm's weight has the same dtype.

    Returns:
        The smallest row count from which the kernel is faster than XLA for a
        call with a residual, or None when the table has no entry.
    """
    if hidden <= _MAX_HIDDEN_WITHOUT_GAIN:
        return None
    key = TunedRowsKey(_tpu_version(), hidden, str(dtype).removeprefix("torch."))
    min_rows = MIN_ROWS_WITH_RESIDUAL.get(key)
    if min_rows is None:
        logger.warning_once(
            "TPU_FUSED_ADD_RMSNORM: no tuned row count for %s; this RMSNorm keeps "
            "vLLM's path. Add an entry to kernels/fused_add_rmsnorm_tuned_rows.py.",
            key,
        )
    return min_rows


def _native_is_active() -> bool:
    """Returns whether ``fused_add_rms_norm`` currently dispatches to ``native``.

    The worker installs the priority list before it builds the model. An empty
    list also dispatches to ``native``. The check assumes that the first
    provider in the list accepts every argument, which holds for the ``tpu``
    and ``native`` providers.
    """
    priority = ir.ops.fused_add_rms_norm.get_priority()
    return not priority or priority[0] == "native"


_quant_ops: dict[tuple[float, bool], object] = {}


def _get_quant_op(eps: float, emit_y: bool):
    """The add + RMSNorm + per-row fp8 quant torch op (built at arming)."""
    key = (float(eps), emit_y)
    op = _quant_ops.get(key)
    if op is not None:
        return op
    with _ops_lock:
        op = _quant_ops.get(key)
        if op is not None:
            return op
        tag = f"{float(eps):.3e}".replace(".", "p").replace("-", "m").replace("+", "")

        def fn(
            x: jax.Array, residual: jax.Array, weight: jax.Array
        ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
            y, y_q, scale, new_res = kernel.fused_add_rms_norm_quant(
                x, residual, weight, eps=float(eps), emit_y=emit_y
            )
            if y is None:
                # No second consumer: y is dead and XLA drops this. Kept so a
                # consumer nobody paired still reads correct values.
                y = kernel.reference(x, residual, weight, float(eps))[0]
            return y, y_q, scale, new_res

        def fake(x, residual, weight):
            return (
                torch.empty_like(x),
                torch.empty(x.shape, dtype=torch.float8_e4m3fn, device=x.device),
                torch.empty((x.shape[0], 1), dtype=torch.float32, device=x.device),
                torch.empty_like(residual),
            )

        op = pallas.jax_op(f"pallas::fused_add_rmsnorm_quant_y{int(emit_y)}_{tag}", fn)
        op.register_fake(fake)
        _quant_ops[key] = op
        return op


def _per_channel_fp8_linear(linear) -> bool:
    from vllm.lora.layers import BaseLayerWithLoRA

    from vllm_torchtpu.layers.adapter.quantization.fp8 import VllmFp8LinearMethodTPU

    if isinstance(linear, BaseLayerWithLoRA):
        # The wrapper forwards quant_method, weight and weight_scale to its
        # base_layer, but apply() receives base_layer, which would not hold
        # the slot. The LoRA delta also reads y. Keep these linears unpaired.
        return False

    qm = getattr(linear, "quant_method", None)
    w = getattr(linear, "weight", None)
    s = getattr(linear, "weight_scale", None)
    return (
        isinstance(qm, VllmFp8LinearMethodTPU)
        and w is not None
        and w.dtype == torch.float8_e4m3fn
        and s is not None
        and s.dim() == 1
        and getattr(linear, "bias", None) is None
    )


def _pair(norm, linear, emit_y: bool) -> bool:
    if not isinstance(norm, TpuRMSNorm) or not norm._pallas_ok:
        return False
    if not _per_channel_fp8_linear(linear):
        return False
    if linear.quant_method.w8a16_max_rows >= norm._min_rows:
        # Buckets the norm's Pallas path takes would run the linear as W8A16
        # (no activation quant), so the prequantized input would change it.
        return False
    if not kernel.supports_quant(
        kernel.DEFAULT_BLOCK_ROWS, norm.hidden_size, emit_y=emit_y
    ):
        # The row rules of supports_quant() are those of supports(), which the
        # norm's forward already checks, and its VMEM estimate does not depend
        # on the row count. So this check at load covers every call. Example:
        # hidden 7168 fits without y (58.5 MiB) but not with y (65.5 MiB).
        return False
    # Both ops are built here, at load, outside Dynamo: the forward only calls them.
    from vllm_torchtpu.layers.adapter.linear_common import get_prequantized_matmul_op

    get_prequantized_matmul_op()
    slot = PrequantSlot()
    norm._prequant_slot = slot
    norm._op_quant = _get_quant_op(norm.variance_epsilon, emit_y)
    setattr(linear, PREQUANT_ATTR, slot)
    return True


def arm_prequant(model: torch.nn.Module) -> int:
    """TPU_FUSED_ADD_RMSNORM_QUANT: pair each decoder layer's residual-stream
    norms with the per-channel FP8 linear that reads their output; returns the
    number of pairs.

    - ``input_layernorm`` -> the MLA ``fused_qkv_a_proj``. ``y`` is still
      written when the indexer (``wk_weights_proj``) or ``g_proj`` reads it.
    - ``post_attention_layernorm`` -> a dense MLP's ``gate_up_proj``. MoE
      layers are left alone: their router reads ``y`` and the fused MoE ops
      quantize with their own numerics.

    Call on the target model only (the drafter's norms stay upstream).
    """
    from vllm_torchtpu.layers.adapter.custom_ops.mla_attention_op import (
        VllmTPUMultiHeadLatentAttentionWrapper,
    )

    n = 0
    for layer in model.modules():
        ln_in = getattr(layer, "input_layernorm", None)
        ln_post = getattr(layer, "post_attention_layernorm", None)
        attn = getattr(layer, "self_attn", None)
        mlp = getattr(layer, "mlp", None)
        if (
            ln_in is None
            or attn is None
            or getattr(layer, "use_sequence_parallel_moe", False)
        ):
            continue
        wrappers = [
            m
            for m in attn.modules()
            if isinstance(m, VllmTPUMultiHeadLatentAttentionWrapper)
        ]
        if len(wrappers) == 1:
            w = wrappers[0]
            if (
                w.kimi_preprocess is None
                and w.q_lora_rank is not None
                and w.fused_qkv_a_proj is not None
            ):
                emit_y = w.indexer is not None or w.g_proj is not None
                n += _pair(ln_in, w.fused_qkv_a_proj, emit_y)
        if (
            mlp is not None
            and getattr(mlp, "gate_up_proj", None) is not None
            and getattr(mlp, "experts", None) is None
        ):
            n += _pair(ln_post, mlp.gate_up_proj, False)
    return n


def keep_upstream_path(model: torch.nn.Module) -> int:
    """Pin every TpuRMSNorm in ``model`` to the upstream path; returns the count.

    For modules traced once for all token buckets (the spec-decode draft
    model): the token-count branch in ``forward`` would specialize their graph.
    """
    n = 0
    for m in model.modules():
        if isinstance(m, TpuRMSNorm) and m._pallas_ok:
            m._pallas_ok = False
            n += 1
    return n


class TpuRMSNorm(RMSNorm):
    """RMSNorm whose prefill-sized add + norm calls run the one-pass Pallas kernel."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._min_rows = None
        if (
            envs.TPU_FUSED_ADD_RMSNORM
            and self.has_weight
            and self.variance_size_override is None
        ):
            self._min_rows = _min_rows(self.hidden_size, self.weight.dtype)
        self._pallas_ok = self._min_rows is not None
        # TPU_FUSED_ADD_RMSNORM_QUANT: set by arm_prequant.
        self._prequant_slot = None
        self._op_quant = None
        if self._pallas_ok and not _native_is_active():
            logger.warning_once(
                "TPU_FUSED_ADD_RMSNORM has no effect: the kernel rounds like the "
                "'native' provider of fused_add_rms_norm, and the active priority "
                'is %s. Set --kernel-config \'{"ir_op_priority": '
                '{"fused_add_rms_norm": "native"}}\' to use it.',
                ",".join(ir.ops.fused_add_rms_norm.get_priority()),
            )
            self._pallas_ok = False
        if self._pallas_ok:
            self._op_res = _get_op(self.variance_epsilon)

    def _use_pallas(self, x: torch.Tensor, residual: torch.Tensor | None) -> bool:
        if not self._pallas_ok or residual is None or x.device.type != "tpu":
            return False
        if x.dtype != self.weight.dtype or x.shape[-1] != self.hidden_size:
            return False
        if not (x.is_contiguous() and residual.is_contiguous()):
            return False
        if residual.dtype != x.dtype or residual.shape != x.shape:
            return False
        rows = x.numel() // self.hidden_size
        return rows >= self._min_rows and kernel.supports(rows, self.hidden_size)

    def forward(self, x: torch.Tensor, residual: torch.Tensor | None = None):
        if not self._use_pallas(x, residual):
            return super().forward(x, residual)
        if self._prequant_slot is not None and x.dim() == 2:
            # The same rows predicate as the plain Pallas path above: no new
            # token-count branch. The paired linear takes (y_q, scale) when its
            # input is this y.
            y, y_q, scale, new_res = self._op_quant(x, residual, self.weight.data)
            self._prequant_slot.value = (y, y_q, scale)
            return y, new_res
        if x.dim() == 2:
            # No view ops on the 2-D residual stream: a view the backend
            # lowers as a relayout would cost a full pass at these sizes.
            return self._op_res(x, residual, self.weight.data)
        shape = x.shape
        y, new_res = self._op_res(
            x.reshape(-1, self.hidden_size),
            residual.reshape(-1, self.hidden_size),
            self.weight.data,
        )
        return y.reshape(shape), new_res.reshape(shape)


def register() -> None:
    """Install ``TpuRMSNorm`` in place of vLLM's ``RMSNorm`` for models built later.

    Idempotent. Call it before the model is constructed.
    """
    if op_registry_oot.get(RMSNorm.__name__) is TpuRMSNorm:
        return
    RMSNorm.register_oot(TpuRMSNorm)
