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
"""``TPU_FUSED_ADD_RMSNORM``: prefill-sized RMSNorm as one Pallas pass.

At prefill/mixed token counts XLA splits ``fused_add_rms_norm`` into a row
reduction and an apply pass that re-reads both inputs (and recomputes the
add), so each norm moves ~1.75x the bytes it needs. Rows at or above
``TPU_FUSED_ADD_RMSNORM_MIN_TOKENS`` go to ``kernels/fused_add_rmsnorm``,
which reads ``x``/``residual`` once and writes ``y``/``residual`` once. Smaller
(decode) batches keep the upstream path untouched.

Imported only when the flag is set, so the flag-off model builds the stock
``RMSNorm`` class.
"""

import contextlib
import os
from collections.abc import Callable
from threading import Lock
from typing import Any, cast

import jax
import torch
from torch_tpu._internal import pallas
from vllm.model_executor.layers.layernorm import RMSNorm

from vllm_torchtpu import envs
from vllm_torchtpu.kernels import fused_add_rmsnorm as kernel
from vllm_torchtpu.kernels import fused_norm_qkva_prefill, fused_oproj_rmsnorm
from vllm_torchtpu.kernels.quantized_matmul import fp8_skinny
from vllm_torchtpu.layers.adapter.linear_common import (
    FP8_PALLAS_N_ATTR,
    FP8_PALLAS_WEIGHT,
    KEEP_VLLM_LAYOUT_ATTR,
    PREQUANT_ATTR,
    NormQkvaOutput,
    PrequantSlot,
)
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.utils import fresh_buffer

logger = init_logger(__name__)

_ops: dict[tuple[float, bool], Callable[..., Any]] = {}
_ops_lock = Lock()


def _env_bool(name: str) -> bool:
    return os.getenv(name, "").strip().lower() in ("1", "true", "yes", "on")


def _slice_rows() -> int:
    """TPU_FUSED_ADD_RMSNORM_SLICES: the kernels' ``slice_rows``."""
    return kernel.SLICE_ROWS if envs.TPU_FUSED_ADD_RMSNORM_SLICES else 0


def _get_op(eps: float, has_residual: bool) -> Callable[..., Any]:
    """Build (once, at model construction -- outside Dynamo) the torch op."""
    key = (float(eps), has_residual)
    op = _ops.get(key)
    if op is not None:
        return op
    with _ops_lock:
        op = _ops.get(key)
        if op is not None:
            return op
        tag = f"{float(eps):.3e}".replace(".", "p").replace("-", "m").replace("+", "")
        slice_rows = _slice_rows()
        if has_residual:

            def fn(
                x: jax.Array, residual: jax.Array, weight: jax.Array
            ) -> tuple[jax.Array, jax.Array]:
                return kernel.fused_add_rms_norm(
                    x, residual, weight, eps=float(eps), slice_rows=slice_rows
                )

            def fake(x, residual, weight):
                return torch.empty_like(x), torch.empty_like(residual)

        else:

            def fn(x: jax.Array, weight: jax.Array) -> jax.Array:
                return kernel.fused_add_rms_norm(
                    x, None, weight, eps=float(eps), slice_rows=slice_rows
                )

            def fake(x, weight):
                return torch.empty_like(x)

        op = pallas.jax_op(f"pallas::fused_add_rmsnorm_r{int(has_residual)}_{tag}", fn)
        op.register_fake(fake)
        _ops[key] = op
        return op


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
        slice_rows = _slice_rows()

        def fn(
            x: jax.Array, residual: jax.Array, weight: jax.Array
        ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
            y, y_q, scale, new_res = kernel.fused_add_rms_norm_quant(
                x,
                residual,
                weight,
                eps=float(eps),
                emit_y=emit_y,
                slice_rows=slice_rows,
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


_norm_qkva_prefill_ops: dict[tuple[float, bool, int], object] = {}


def _get_norm_qkva_prefill_op(eps: float, emit_y: bool, kv_cols: int):
    """The TPU_PREFILL_NORM_QKVA torch op (built at arming): returns
    ``(y, qkv, new_residual)``, then with ``kv_cols`` the trailing ``kv_cols``
    columns of ``qkv`` as their own array; ``y`` is a placeholder without
    ``emit_y``."""
    key = (float(eps), emit_y, kv_cols)
    op = _norm_qkva_prefill_ops.get(key)
    if op is not None:
        return op
    with _ops_lock:
        op = _norm_qkva_prefill_ops.get(key)
        if op is not None:
            return op
        tag = f"{float(eps):.3e}".replace(".", "p").replace("-", "m").replace("+", "")

        def fn(
            x: jax.Array,
            residual: jax.Array,
            ln_w: jax.Array,
            w_q: jax.Array,
            w_s: jax.Array,
        ) -> tuple[jax.Array, ...]:
            y, qkv, new_res, kv = fused_norm_qkva_prefill.fused_norm_qkva_prefill(
                x,
                residual,
                ln_w,
                w_q,
                w_s,
                eps=float(eps),
                emit_y=emit_y,
                kv_cols=kv_cols,
            )
            if y is None:
                # No second consumer: y is dead and XLA drops this.
                y = kernel.reference(x, residual, ln_w.reshape(-1), float(eps))[0]
            return (y, qkv, new_res) if kv is None else (y, qkv, new_res, kv)

        def fake(x, residual, ln_w, w_q, w_s):
            outs = (
                torch.empty_like(x),
                x.new_empty((x.shape[0], w_q.shape[1])),
                torch.empty_like(residual),
            )
            if kv_cols:
                outs += (x.new_empty((x.shape[0], kv_cols)),)
            return outs

        op = pallas.jax_op(
            f"pallas::norm_qkva_prefill_y{int(emit_y)}_kv{kv_cols}_{tag}", fn
        )
        op.register_fake(fake)
        _norm_qkva_prefill_ops[key] = op
        return op


def _per_channel_fp8_linear(linear) -> bool:
    from vllm_torchtpu.layers.adapter.quantization.fp8 import VllmFp8LinearMethodTPU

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


def _pair(
    norm, linear, emit_y: bool, fuse_projection: bool = False, kv_cols: int = 0
) -> bool:
    if not isinstance(norm, TpuRMSNorm) or not norm._pallas_ok:
        return False
    if not _per_channel_fp8_linear(linear):
        return False
    if getattr(linear, FP8_PALLAS_WEIGHT, None) is not None:
        # Its unpaired path lifts the padded kernel copy, the paired one would
        # not: the two sides of the rows branch must lift the same buffers.
        return False
    # Both ops are built here, at load, outside Dynamo: the forward only calls them.
    from vllm_torchtpu.layers.adapter.linear_common import get_prequantized_matmul_op

    get_prequantized_matmul_op()
    slot = PrequantSlot()
    norm._prequant_slot = slot
    norm._op_quant = _get_quant_op(norm.variance_epsilon, emit_y)
    setattr(linear, PREQUANT_ATTR, slot)
    if fuse_projection and envs.TPU_PREFILL_NORM_QKVA:
        # Never the module: the weight as an alias, the scale and the norm
        # weight as the kernel's [1, n] rows. The unfused buckets retain them.
        # A row that is a view of the 1-D vector would be re-materialized by
        # its own program before every forward, so each row gets a buffer.
        w, s = linear.weight.detach(), linear.weight_scale.detach()
        norm.register_buffer("_nqp_w", w, persistent=False)
        norm.register_buffer(
            "_nqp_ws", fresh_buffer(s.reshape(1, -1)), persistent=False
        )
        norm.register_buffer(
            "_nqp_lnw",
            fresh_buffer(norm.weight.detach().reshape(1, -1)),
            persistent=False,
        )
        norm._op_nqp = _get_norm_qkva_prefill_op(norm.variance_epsilon, emit_y, kv_cols)
        norm._nqp_emit_y = emit_y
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
    global _retain_buffers
    from vllm_torchtpu.layers.adapter.attention import (
        _retain_buffers as retain_buffers,
    )
    from vllm_torchtpu.layers.adapter.custom_ops.mla_attention_op import (
        VllmTPUMultiHeadLatentAttentionWrapper,
    )

    _retain_buffers = retain_buffers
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
                n += _pair(
                    ln_in,
                    w.fused_qkv_a_proj,
                    emit_y,
                    fuse_projection=True,
                    kv_cols=w.pack_latent_tail_cols(),
                )
        if (
            mlp is not None
            and getattr(mlp, "gate_up_proj", None) is not None
            and getattr(mlp, "experts", None) is None
        ):
            n += _pair(ln_post, mlp.gate_up_proj, False)
    return n


_quant_moe_ops: dict[float, object] = {}


def _get_quant_moe_op(eps: float):
    """The add + RMSNorm op that also emits the stage-A MoE prefill kernel's
    fp8 rows and scales (TPU_FUSED_ADD_RMSNORM_QUANT_MOE; built at arming)."""
    key = float(eps)
    op = _quant_moe_ops.get(key)
    if op is not None:
        return op
    with _ops_lock:
        op = _quant_moe_ops.get(key)
        if op is not None:
            return op
        tag = f"{float(eps):.3e}".replace(".", "p").replace("-", "m").replace("+", "")
        slice_rows = _slice_rows()

        def fn(
            x: jax.Array, residual: jax.Array, weight: jax.Array
        ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
            return kernel.fused_add_rms_norm_quant_moe(
                x, residual, weight, eps=float(eps), slice_rows=slice_rows
            )

        def fake(x, residual, weight):
            return (torch.empty_like(x), *_quant_moe_fake(x, residual))

        op = pallas.jax_op(f"pallas::fused_add_rmsnorm_quant_moe_{tag}", fn)
        op.register_fake(fake)
        _quant_moe_ops[key] = op
        return op


def _quant_moe_fake(x, residual):
    rows, hidden = x.shape
    return (
        torch.empty(
            (rows, hidden // 128, 128), dtype=torch.float8_e4m3fn, device=x.device
        ),
        torch.empty((rows,), dtype=torch.float32, device=x.device),
        torch.empty_like(residual),
    )


_quant_moe_shared_ops: dict[float, object] = {}


def _get_quant_moe_shared_op(eps: float):
    """``_get_quant_moe_op``'s op that also emits the shared expert's fp8
    activation, ``quantize_tensor(y)`` (built at arming). Returns ``(y, x_q,
    x_scale, y_q, y_scale, new_residual)``."""
    key = float(eps)
    op = _quant_moe_shared_ops.get(key)
    if op is not None:
        return op
    with _ops_lock:
        op = _quant_moe_shared_ops.get(key)
        if op is not None:
            return op
        tag = f"{float(eps):.3e}".replace(".", "p").replace("-", "m").replace("+", "")

        def fn(
            x: jax.Array, residual: jax.Array, weight: jax.Array
        ) -> tuple[jax.Array, ...]:
            return kernel.fused_add_rms_norm_quant_moe_shared(
                x, residual, weight, eps=float(eps), slice_rows=kernel.SLICE_ROWS
            )

        def fake(x, residual, weight):
            x_q, x_scale, new_res = _quant_moe_fake(x, residual)
            return (
                torch.empty_like(x),
                x_q,
                x_scale,
                torch.empty(x.shape, dtype=torch.float8_e4m3fn, device=x.device),
                torch.empty((x.shape[0], 1), dtype=torch.float32, device=x.device),
                new_res,
            )

        op = pallas.jax_op(f"pallas::fused_add_rmsnorm_quant_moe_shared_{tag}", fn)
        op.register_fake(fake)
        _quant_moe_shared_ops[key] = op
        return op


def _shared_expert_linear(runner):
    """The ``gate_up_proj`` of the shared expert the runner runs, when it is
    the per-channel FP8 XLA linear a norm can feed pre-quantized rows; else
    None (no shared expert, or an op took it over)."""
    shared = getattr(runner, "shared_experts", None)
    linear = getattr(getattr(shared, "_layer", None), "gate_up_proj", None)
    if (
        linear is None
        or not _per_channel_fp8_linear(linear)
        or getattr(linear, FP8_PALLAS_WEIGHT, None) is not None
        or getattr(linear, PREQUANT_ATTR, None) is not None
    ):
        return None
    return linear


_quant_moe_router_ops: dict[float, object] = {}


def _get_quant_moe_router_op(eps: float):
    """``_get_quant_moe_op``'s op that also computes the router logits from
    its own y (TPU_FUSED_ADD_RMSNORM_SLICES=2; built at arming). Returns
    ``(y, x_q, x_scale, new_residual, logits)``; the kernel does not write y,
    and the y returned here is dead unless something besides the gate reads
    it, so XLA drops it."""
    key = float(eps)
    op = _quant_moe_router_ops.get(key)
    if op is not None:
        return op
    with _ops_lock:
        op = _quant_moe_router_ops.get(key)
        if op is not None:
            return op
        tag = f"{float(eps):.3e}".replace(".", "p").replace("-", "m").replace("+", "")
        slice_rows = _slice_rows()

        def fn(
            x: jax.Array, residual: jax.Array, weight: jax.Array, gate: jax.Array
        ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
            _, x_q, x_scale, new_res, logits = kernel.fused_add_rms_norm_quant_moe(
                x, residual, weight, gate, eps=float(eps), slice_rows=slice_rows
            )
            y = kernel.reference(x, residual, weight, float(eps))[0]
            return y, x_q, x_scale, new_res, logits

        def fake(x, residual, weight, gate):
            return (
                torch.empty_like(x),
                *_quant_moe_fake(x, residual),
                torch.empty(
                    (x.shape[0], gate.shape[0]), dtype=x.dtype, device=x.device
                ),
            )

        op = pallas.jax_op(f"pallas::fused_add_rmsnorm_quant_moe_router_{tag}", fn)
        op.register_fake(fake)
        _quant_moe_router_ops[key] = op
        return op


def _router_gate(runner, hidden: int):
    """The runner's gate when it is the plain bf16 ``F.linear`` the router
    variant reproduces: no bias, no fused shared-expert gate, the stock
    unquantized method on the ``[experts, hidden]`` weight, and none of the
    GPU-only GEMM tiers. None otherwise."""
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod

    gate = runner.gate
    if gate is None or getattr(runner, "_fse_fuse_gate", False):
        return None
    weight = getattr(gate, "weight", None)
    if (
        type(getattr(gate, "quant_method", None)) is not UnquantizedLinearMethod
        or getattr(gate, "bias", None) is not None
        or weight is None
        or weight.dtype != torch.bfloat16
        or weight.dim() != 2
        or weight.shape[1] != hidden
        or weight.shape[0] % 128
    ):
        return None
    gpu_tiers = (
        "allow_ll_bf16_gemm",
        "allow_fp32_router_gemm",
        "allow_bf16x3_router_gemm",
        "allow_cublas_router_gemm",
    )
    if any(getattr(gate, name, False) for name in gpu_tiers):
        return None
    return gate


def _read_router_logits(gate, slot: PrequantSlot) -> None:
    """Makes ``gate`` return the logits its norm left in ``slot``, converted
    to the gate's output dtype as its own matmul output is, and empty the
    slot. The norm fills it on every path, so no trace reads the gate's own
    weight; with an empty slot the gate runs as before."""
    upstream = gate.forward
    out_dtype = getattr(gate, "out_dtype", None)

    def forward(x: torch.Tensor):
        logits = slot.value
        if logits is None:
            return upstream(x)
        slot.value = None
        if out_dtype is not None and logits.dtype != out_dtype:
            logits = logits.to(out_dtype)
        return logits, None

    gate.forward = forward


def arm_prequant_moe(model: torch.nn.Module) -> int:
    """TPU_FUSED_ADD_RMSNORM_QUANT_MOE: pair each MoE layer's
    post_attention_layernorm with its moe_tp_decode-armed experts, so on the
    norm's Pallas (prefill-sized) branch the norm emits the stage-A prefill
    kernel's own fp8 rows and scales and the op skips its quantization. The
    bf16 y is still returned (the router reads it). Returns the pair count.

    Call after moe_tp_decode.arm, on the target model only (the drafter's
    norms stay upstream). Pairs only where every bucket the norm's Pallas
    branch takes (`rows > bucket_gate_edge(_min_rows)`) is above the op's
    prefill cut-over, so a filled slot always meets the prefill kernel. A
    FUSED_MOE_PREFILL_NVFP4_ONE_CORE op is paired on its one-core buckets
    only (`rows > cut-over`), and there the norm also emits the fp8 rows of
    the shared expert the runner runs beside it.

    TPU_FUSED_ADD_RMSNORM_SLICES=2: where the runner's gate is the plain bf16
    matmul, the norm also takes an alias of the gate weight as its own buffer
    (it never holds the gate module) and leaves the router logits in a slot
    the gate returns instead of computing them: from its kernel on the Pallas
    branch, from the gate's own ``F.linear`` on y otherwise. Every trace then
    lifts the weight under the norm's name, on both sides of the token-count
    branch."""
    from vllm.model_executor.layers.fused_moe.runner.moe_runner import MoERunner

    from vllm_torchtpu.layers.adapter import moe_prefill_one_core, moe_tp_decode_nvfp4
    from vllm_torchtpu.layers.adapter.linear_common import get_prequantized_matmul_op
    from vllm_torchtpu.layers.adapter.moe_tp_decode import (
        PREQUANT_MOE_ATTR,
        arm_prequant_op,
    )

    n = routed = shared = 0
    for layer in model.modules():
        ln_post = getattr(layer, "post_attention_layernorm", None)
        mlp = getattr(layer, "mlp", None)
        if not isinstance(ln_post, TpuRMSNorm) or not ln_post._pallas_ok or mlp is None:
            continue
        if ln_post._prequant_slot is not None or ln_post._prequant_moe_slot is not None:
            continue  # already paired with a dense linear or MoE op
        runners = [m for m in mlp.modules() if isinstance(m, MoERunner)]
        if len(runners) != 1:
            continue
        experts = runners[0].routed_experts
        cut_over = arm_prequant_op(experts)
        if cut_over is None:
            cut_over = moe_tp_decode_nvfp4.arm_prequant_op(experts)
        one_core = None
        if cut_over is None:
            # The one-core op takes the rows on any bucket, so the norm's own
            # `rows > cut_over` test may split its Pallas buckets.
            one_core = moe_prefill_one_core.arm_prequant_op(experts)
        if one_core is not None:
            cut_over = one_core
        elif cut_over is None or (
            not envs.TPU_PREFILL_SEQ_PARALLEL
            and envs.bucket_gate_edge(ln_post._min_rows) < cut_over
        ):
            continue
        ln_post._op_quant_moe = _get_quant_moe_op(ln_post.variance_epsilon)
        ln_post._prequant_moe_cut_over = cut_over
        slot = PrequantSlot()
        ln_post._prequant_moe_slot = slot
        setattr(experts, PREQUANT_MOE_ATTR, slot)
        n += 1
        if one_core is not None:
            # The runner runs the shared expert on y too: the norm also emits
            # its fp8 rows. The gate stays on y: the kernel's own logits are
            # not bitwise the XLA gate's (its f32 sum order differs).
            shared_linear = _shared_expert_linear(runners[0])
            if shared_linear is not None:
                get_prequantized_matmul_op()
                ln_post._op_quant_moe = _get_quant_moe_shared_op(
                    ln_post.variance_epsilon
                )
                ln_post._prequant_shared_slot = PrequantSlot()
                setattr(shared_linear, PREQUANT_ATTR, ln_post._prequant_shared_slot)
                shared += 1
            continue
        if envs.TPU_FUSED_ADD_RMSNORM_SLICES >= 2:
            gate = _router_gate(runners[0], ln_post.hidden_size)
            if gate is not None:
                ln_post.register_buffer(
                    "_router_weight", gate.weight.detach(), persistent=False
                )
                ln_post._op_quant_moe = _get_quant_moe_router_op(
                    ln_post.variance_epsilon
                )
                ln_post._router_slot = PrequantSlot()
                _read_router_logits(gate, ln_post._router_slot)
                routed += 1
    if envs.TPU_FUSED_ADD_RMSNORM_SLICES >= 2:
        logger.info(
            "TPU_FUSED_ADD_RMSNORM_SLICES=2: %d of %d MoE norms compute their "
            "router logits",
            routed,
            n,
        )
    if shared:
        logger.info(
            "TPU_FUSED_ADD_RMSNORM_QUANT_MOE: %d of %d MoE norms also feed their "
            "shared expert's fp8 rows",
            shared,
            n,
        )
    return n


_norm_qkva_ops: dict[tuple, object] = {}
# The sequence-parallel prefill runs its layers on each core's share of the
# step's rows, so a norm there sees 64 rows or fewer of a long step; its
# attention wrapper projects those rows itself (the token split's gather).
_norm_qkva_off = False


@contextlib.contextmanager
def norm_qkva_off():
    """TPU_FUSED_NORM_QKVA's fused prologue stays off inside this block."""
    global _norm_qkva_off
    previous, _norm_qkva_off = _norm_qkva_off, True
    try:
        yield
    finally:
        _norm_qkva_off = previous


# `attention._retain_buffers`, bound at arming (outside Dynamo).
_retain_buffers: Callable[..., torch.Tensor] | None = None


def _get_norm_qkva_op(
    eps: float,
    q_eps: float,
    kv_eps: float,
    q_rank: int,
    kv_rank: int,
    emit_q8: bool,
    emit_y: bool = True,
    emit_qc: bool = True,
    q_scale_lanes: bool = False,
):
    """The TPU_FUSED_NORM_QKVA torch op (built at arming): returns
    ``(y, new_residual, [q_c,] kv_c_normed, k_pe)`` and with ``emit_q8``
    ``(q_c_fp8, q_c_scale)``."""
    from vllm_torchtpu.kernels import fused_norm_qkva

    key = (
        float(eps),
        float(q_eps),
        float(kv_eps),
        q_rank,
        kv_rank,
        emit_q8,
        emit_y,
        emit_qc,
        q_scale_lanes,
    )
    op = _norm_qkva_ops.get(key)
    if op is not None:
        return op
    with _ops_lock:
        op = _norm_qkva_ops.get(key)
        if op is not None:
            return op
        tag = "_".join(
            f"{e:.3e}".replace(".", "p").replace("-", "m").replace("+", "")
            for e in key[:3]
        )
        qs_cols = fused_norm_qkva.Q_SCALE_LANES if (emit_q8 and q_scale_lanes) else 1

        def fn(
            x: jax.Array,
            residual: jax.Array,
            ln_w: jax.Array,
            w_q: jax.Array,
            w_s: jax.Array,
            qa_w: jax.Array,
            kva_w: jax.Array,
        ):
            outs = fused_norm_qkva.fused_norm_qkva(
                x,
                residual,
                ln_w,
                w_q,
                w_s,
                qa_w,
                kva_w,
                eps=float(eps),
                q_eps=float(q_eps),
                kv_eps=float(kv_eps),
                q_rank=q_rank,
                kv_rank=kv_rank,
                emit_q8=emit_q8,
                emit_y=emit_y,
                emit_qc=emit_qc,
                q_scale_lanes=q_scale_lanes,
            )
            y_slot = outs[0] if emit_y else outs[1]
            tail = outs[3:] if not emit_qc else outs[2:]
            return (y_slot, outs[1], *tail)

        # jax_op takes a fixed-length tuple return, not tuple[jax.Array, ...].
        n_ret = 2 + (1 if emit_qc else 0) + 2 + (2 if emit_q8 else 0)
        fn.__annotations__["return"] = {
            5: tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array],
            6: tuple[
                jax.Array,
                jax.Array,
                jax.Array,
                jax.Array,
                jax.Array,
                jax.Array,
            ],
            7: tuple[
                jax.Array,
                jax.Array,
                jax.Array,
                jax.Array,
                jax.Array,
                jax.Array,
                jax.Array,
            ],
        }[n_ret]

        def fake(x, residual, ln_w, w_q, w_s, qa_w, kva_w):
            rows = x.shape[0]
            rope = w_q.shape[1] - q_rank - kv_rank
            outs = [
                torch.empty_like(x),
                torch.empty_like(residual),
            ]
            if emit_qc:
                outs.append(x.new_empty((rows, q_rank)))
            outs.append(x.new_empty((rows, kv_rank)))
            outs.append(x.new_empty((rows, rope)))
            if emit_q8:
                outs.append(
                    torch.empty((rows, q_rank), dtype=w_q.dtype, device=x.device)
                )
                outs.append(
                    torch.empty((rows, qs_cols), dtype=torch.float32, device=x.device)
                )
            return tuple(outs)

        y_tag = "" if emit_y else "_noy"
        qc_tag = "" if emit_qc else "_noqc"
        qs_tag = f"_qs{qs_cols}" if qs_cols > 1 else ""
        op = pallas.jax_op(
            f"pallas::fused_norm_qkva_r{q_rank}_{kv_rank}_q{int(emit_q8)}{y_tag}{qc_tag}{qs_tag}_{tag}",
            fn,
        )
        op.register_fake(fake)
        _norm_qkva_ops[key] = op
        return op


def _plain_norm(norm) -> bool:
    w = getattr(norm, "weight", None)
    return (
        norm is not None
        and getattr(norm, "has_weight", False)
        and getattr(norm, "variance_size_override", None) is None
        and w is not None
        and w.dtype == torch.bfloat16
    )


def _plain_fp8_weight(linear, prequant_ok: bool) -> bool:
    """A per-channel FP8 linear whose every call is ``xla_quantized_matmul``
    (or ``fp8_skinny``, or with a PREQUANT slot ``xla_prequantized_matmul``)
    on its own canonical ``[k, n]`` weight."""
    return (
        _per_channel_fp8_linear(linear)
        and getattr(linear, FP8_PALLAS_WEIGHT, None) is None
        and not getattr(linear, KEEP_VLLM_LAYOUT_ATTR, False)
        and (prequant_ok or getattr(linear, PREQUANT_ATTR, None) is None)
    )


def arm_norm_qkva(model: torch.nn.Module) -> int:
    """TPU_FUSED_NORM_QKVA: pair each decoder layer's ``input_layernorm`` with
    its MLA wrapper, so at decode buckets (at most ``fused_norm_qkva.MAX_ROWS``
    rows) the norm runs ``kernels/fused_norm_qkva`` -- the add + RMSNorm,
    ``fused_qkv_a_proj`` and the q_a / kv_a latent norms in one call -- and
    leaves ``(q_c, kv_c_normed, k_pe)`` in a slot the wrapper reads instead of
    running the three ops. Returns the pair count.

    The norm holds aliases of the four weights it reads (the projection's
    weight and scale, the two latent norm weights), never the modules. Both
    sides of the rows branch lift both sets: the side that does not read a set
    retains it (``attention._retain_buffers``), so the warmup can hand buckets
    between the traces.

    Where the wrapper calls ``q_b_proj`` itself (no q_b-overlap indexer), the
    norm also emits q_c's fp8 quant above 16 rows (where ``fp8_skinny`` stops
    and q_b runs ``xla_quantized_matmul``), handed to ``q_b_proj`` through its
    PREQUANT slot: the q_b amax and convert passes go away, bit for bit.

    Call on the target model only (the drafter is traced once for every
    bucket and cannot branch on rows), after the post-load hooks (the rope
    permutation replaces the projection's parameters).
    """
    global _retain_buffers
    from vllm_torchtpu.kernels import fused_norm_qkva
    from vllm_torchtpu.layers.adapter.attention import (
        _retain_buffers as retain_buffers,
    )
    from vllm_torchtpu.layers.adapter.custom_ops.mla_attention_op import (
        VllmTPUMultiHeadLatentAttentionWrapper,
    )
    from vllm_torchtpu.layers.adapter.linear_common import get_prequantized_matmul_op

    max_rows = fused_norm_qkva.MAX_ROWS
    _retain_buffers = retain_buffers
    if (
        _env_bool("TPU_DECODE_FUSED_QB_ABSORB_CHIP_PAIRS")
        and envs.TPU_DECODE_FUSED_QB_ABSORB_MIN_TOKENS > 0
    ):
        from vllm_torchtpu.layers.adapter.custom_ops.mla_attention_op import (
            arm_decode_qb_absorb_pairs,
        )

        n_qbp = arm_decode_qb_absorb_pairs(model)
        logger.info(
            "TPU_DECODE_FUSED_QB_ABSORB_CHIP_PAIRS: %d MLA wrappers run "
            "2-way intra-chip sharded q_b_proj + absorb_q",
            n_qbp,
        )
    n = 0
    for layer in model.modules():
        ln_in = getattr(layer, "input_layernorm", None)
        attn = getattr(layer, "self_attn", None)
        if (
            not isinstance(ln_in, TpuRMSNorm)
            or attn is None
            or getattr(layer, "use_sequence_parallel_moe", False)
            or not _plain_norm(ln_in)
        ):
            continue
        wrappers = [
            m
            for m in attn.modules()
            if isinstance(m, VllmTPUMultiHeadLatentAttentionWrapper)
        ]
        if len(wrappers) != 1:
            continue
        w = wrappers[0]
        qkv = w.fused_qkv_a_proj
        if (
            w.kimi_preprocess is not None
            or w.q_lora_rank is None
            or qkv is None
            or w.gate_is_fused
            or not _plain_norm(w.q_a_layernorm)
            or not _plain_norm(w.kv_a_layernorm)
            # TPU_FUSED_ADD_RMSNORM_QUANT's slot (prefill rows) may be on it.
            or not _plain_fp8_weight(qkv, prequant_ok=True)
            or getattr(qkv, FP8_PALLAS_N_ATTR, None) is not None
        ):
            continue
        q_norm, kv_norm = w.q_a_layernorm, w.kv_a_layernorm
        assert q_norm is not None and kv_norm is not None
        weight = cast(torch.Tensor, qkv.weight)
        q_rank, kv_rank = w.q_lora_rank, w.kv_lora_rank
        rope = w.qk_rope_head_dim
        hidden = ln_in.hidden_size
        if tuple(weight.shape) != (
            hidden,
            q_rank + kv_rank + rope,
        ) or not fused_norm_qkva.supports(
            max_rows, hidden, weight.shape[1], q_rank, kv_rank, rope
        ):
            continue
        # The layers whose wrapper runs q_b_proj itself (the forward's
        # non-overlap branch).
        direct_qb = not w.qb_overlap or bool(
            envs.TPU_QB_OVERLAP_HONORS_SKIP_TOPK and w.skip_topk
        )
        qb_slot = None
        if direct_qb and _plain_fp8_weight(w.q_b_proj, prequant_ok=False):
            get_prequantized_matmul_op()
            qb_slot = PrequantSlot()
            setattr(w.q_b_proj, PREQUANT_ATTR, qb_slot)
        ln_in.register_buffer("_nq_w", weight.detach(), persistent=False)
        # The kernel reads the vectors as [1, n] rows. A 1-D vector's layout is
        # tiled by 1024, so reshaping it per call is a real relayout: 0.6 us
        # each where XLA puts the result in HBM (16- and 32-row programs).
        # Rows built once here need none.
        for name, t in (
            ("_nq_lnw", ln_in.weight),
            ("_nq_ws", cast(torch.Tensor, qkv.weight_scale).float()),
            ("_nq_qa", cast(torch.Tensor, q_norm.weight)),
            ("_nq_kva", cast(torch.Tensor, kv_norm.weight)),
        ):
            ln_in.register_buffer(
                name, t.detach().reshape(1, -1).clone(), persistent=False
            )
        emit_y = (
            True
            if not _env_bool("TPU_FUSED_NORM_QKVA_SKIP_DEAD_Y")
            else (w._reads_indexer_keys() or w.g_proj is not None)
        )
        skip_qc_ok = (
            qb_slot is not None
            and getattr(w, "_qb_pairs_op_pq", None) is not None
            and not w._reads_indexer_keys()
        )
        ln_in._nq_emit_y = emit_y
        ln_in._nq_skip_qc_ok = skip_qc_ok
        ops_map: dict[tuple[bool, bool], Any] = {
            (False, False): _get_norm_qkva_op(
                ln_in.variance_epsilon,
                cast(float, q_norm.variance_epsilon),
                cast(float, kv_norm.variance_epsilon),
                q_rank,
                kv_rank,
                False,
                emit_y=emit_y,
            )
        }
        if qb_slot is not None:
            ops_map[(True, False)] = _get_norm_qkva_op(
                ln_in.variance_epsilon,
                cast(float, q_norm.variance_epsilon),
                cast(float, kv_norm.variance_epsilon),
                q_rank,
                kv_rank,
                True,
                emit_y=emit_y,
            )
            if skip_qc_ok:
                ops_map[(True, True)] = _get_norm_qkva_op(
                    ln_in.variance_epsilon,
                    cast(float, q_norm.variance_epsilon),
                    cast(float, kv_norm.variance_epsilon),
                    q_rank,
                    kv_rank,
                    True,
                    emit_y=emit_y,
                    emit_qc=False,
                    q_scale_lanes=True,
                )
        ln_in._nq_ops = ops_map
        ln_in._nq_max_rows = max_rows
        slot = PrequantSlot()
        ln_in._nq_slot = slot
        w._nq_slot = slot
        w._nq_qb_slot = qb_slot
        n += 1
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


class OprojNormSlot:
    """TPU_PREFILL_OPROJ_NORM's hand-off from an MLA wrapper to its layer's
    post-attention norm: the bucket rule both sides follow (plain ints, set at
    arming) and o_proj's fp8 rows, which the wrapper leaves here instead of
    running o_proj. A plain object, as ``PrequantSlot``."""

    __slots__ = ("value", "min_tokens", "k", "n")

    def __init__(self, min_tokens: int, k: int, n: int) -> None:
        self.value = None
        self.min_tokens = min_tokens
        self.k = k
        self.n = n

    def takes(self, tokens: int) -> bool:
        return (
            tokens > self.min_tokens
            and fused_oproj_rmsnorm.can_use_oproj_add_rms_norm_quant_moe_shared(
                tokens, self.k, self.n
            )
        )


_oproj_norm_ops: dict[float, object] = {}


def _get_oproj_norm_op(eps: float):
    """The o_proj + add + RMSNorm + quants op of TPU_PREFILL_OPROJ_NORM (built
    at arming). Returns ``_get_quant_moe_shared_op``'s outputs."""
    key = float(eps)
    op = _oproj_norm_ops.get(key)
    if op is not None:
        return op
    with _ops_lock:
        op = _oproj_norm_ops.get(key)
        if op is not None:
            return op
        tag = f"{float(eps):.3e}".replace(".", "p").replace("-", "m").replace("+", "")

        def fn(
            x_q: jax.Array,
            x_scale: jax.Array,
            w_o: jax.Array,
            s_o: jax.Array,
            residual: jax.Array,
            weight: jax.Array,
        ) -> tuple[jax.Array, ...]:
            return fused_oproj_rmsnorm.oproj_add_rms_norm_quant_moe_shared(
                x_q, x_scale, w_o, s_o, residual, weight, eps=float(eps)
            )

        def fake(x_q, x_scale, w_o, s_o, residual, weight):
            x_q_moe, x_scale_moe, new_res = _quant_moe_fake(residual, residual)
            return (
                torch.empty_like(residual),
                x_q_moe,
                x_scale_moe,
                torch.empty(
                    residual.shape, dtype=torch.float8_e4m3fn, device=residual.device
                ),
                torch.empty(
                    (residual.shape[0], 1), dtype=torch.float32, device=residual.device
                ),
                new_res,
            )

        op = pallas.jax_op(f"pallas::oproj_add_rmsnorm_quant_moe_shared_{tag}", fn)
        op.register_fake(fake)
        _oproj_norm_ops[key] = op
        return op


def arm_oproj_norm(model: torch.nn.Module) -> int:
    """TPU_PREFILL_OPROJ_NORM: pair each decoder layer's MLA wrapper with its
    post-attention norm where the norm feeds the routed and shared experts
    (``_get_quant_moe_shared_op``) and the wrapper's prefill buckets run
    TPU_PREFILL_UV_QUANT_OPROJ. On the buckets both take the wrapper returns
    after the uv quant, and the norm runs o_proj inside its own kernel. The
    norm holds aliases of o_proj's weight and scale, never the module.

    Call after ``arm_prequant_moe``, on the target model only. Returns the
    pair count."""
    global _retain_buffers
    from vllm.model_executor.models.deepseek_v2 import DeepseekV2DecoderLayer

    from vllm_torchtpu.layers.adapter.attention import (
        _retain_buffers as retain_buffers,
    )
    from vllm_torchtpu.layers.adapter.custom_ops.mla_attention_op import (
        UV_QUANT_MIN_TOKENS,
        VllmTPUMultiHeadLatentAttentionWrapper,
    )
    from vllm_torchtpu.layers.adapter.linear_common import is_xla_fp8_projection

    _retain_buffers = retain_buffers
    n = 0
    for layer in model.modules():
        ln_post = getattr(layer, "post_attention_layernorm", None)
        attn = getattr(layer, "self_attn", None)
        # The wrapper's placeholder output is safe only where the norm, with
        # a residual, is its one reader: DeepseekV2DecoderLayer.forward.
        if (
            not isinstance(layer, DeepseekV2DecoderLayer)
            or not isinstance(ln_post, TpuRMSNorm)
            or attn is None
            or ln_post._prequant_shared_slot is None
            or ln_post._prequant_moe_slot is None
            or ln_post._router_slot is not None
        ):
            continue
        wrappers = [
            m
            for m in attn.modules()
            if isinstance(m, VllmTPUMultiHeadLatentAttentionWrapper)
        ]
        if len(wrappers) != 1:
            continue
        o_proj = wrappers[0].o_proj
        if (
            not is_xla_fp8_projection(o_proj)
            or getattr(o_proj, "tp_size", 1) != 1
            or o_proj.weight.shape[1] != ln_post.hidden_size
        ):
            continue
        min_tokens = max(
            envs.bucket_gate_edge(ln_post._min_rows),
            envs.bucket_gate_edge(UV_QUANT_MIN_TOKENS),
            ln_post._prequant_moe_cut_over,
        )
        w, s = o_proj.weight, o_proj.weight_scale
        slot = OprojNormSlot(min_tokens, w.shape[0], w.shape[1])
        ln_post.register_buffer("_oproj_w", w.detach(), persistent=False)
        ln_post.register_buffer("_oproj_ws", s.detach(), persistent=False)
        ln_post._op_oproj_norm = _get_oproj_norm_op(ln_post.variance_epsilon)
        ln_post._oproj_norm_slot = slot
        wrappers[0]._oproj_norm_slot = slot
        n += 1
    return n


@RMSNorm.register_oot
class TpuRMSNorm(RMSNorm):
    """RMSNorm whose prefill-sized calls run the one-pass Pallas kernel."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._min_rows = max(
            envs.TPU_FUSED_ADD_RMSNORM_MIN_TOKENS, kernel.DEFAULT_BLOCK_ROWS
        )
        self._pallas_ok = (
            self.has_weight
            and self.variance_size_override is None
            and self.hidden_size % 128 == 0
            # Only the residual-stream norms: the small q/kv latent norms read
            # strided slices XLA fuses into their neighbours.
            and self.hidden_size >= envs.TPU_FUSED_ADD_RMSNORM_MIN_HIDDEN
        )
        # TPU_FUSED_ADD_RMSNORM_QUANT: set by arm_prequant.
        self._prequant_slot = None
        self._op_quant = None
        # TPU_PREFILL_NORM_QKVA: set by arm_prequant.
        self._op_nqp = None
        self._nqp_emit_y = False
        # TPU_FUSED_ADD_RMSNORM_QUANT_MOE: set by arm_prequant_moe.
        self._prequant_moe_slot = None
        self._prequant_moe_cut_over = 0
        self._op_quant_moe = None
        self._router_slot = None
        self._prequant_shared_slot = None
        # TPU_PREFILL_OPROJ_NORM: set by arm_oproj_norm.
        self._oproj_norm_slot = None
        self._op_oproj_norm = None
        # TPU_FUSED_NORM_QKVA: set by arm_norm_qkva.
        self._nq_slot = None
        self._nq_ops: dict[Any, Any] = {}
        self._nq_max_rows = 0
        self._nq_skip_qc_ok = False
        if self._pallas_ok:
            self._op_res = _get_op(self.variance_epsilon, True)
            self._op_nores = _get_op(self.variance_epsilon, False)

    def _use_pallas(self, x: torch.Tensor, residual: torch.Tensor | None) -> bool:
        if not self._pallas_ok or x.device.type != "tpu":
            return False
        if x.dtype != self.weight.dtype or x.shape[-1] != self.hidden_size:
            return False
        if not x.is_contiguous():
            return False
        if residual is not None and (
            residual.dtype != x.dtype
            or residual.shape != x.shape
            or not residual.is_contiguous()
        ):
            return False
        rows = x.numel() // self.hidden_size
        # Cap rule: `rows > edge` (the bucket below `_min_rows`).
        return rows > envs.bucket_gate_edge(self._min_rows) and kernel.supports(
            rows, self.hidden_size
        )

    def forward(self, x: torch.Tensor, residual: torch.Tensor | None = None):
        out = self._forward(x, residual)
        if self._op_nqp is not None:
            # TPU_PREFILL_NORM_QKVA: every bucket lifts the fused path's aliases.
            assert _retain_buffers is not None
            nqp = (self._nqp_lnw, self._nqp_w, self._nqp_ws)
            if residual is None:
                out = _retain_buffers(out, *nqp)
            elif self._nqp_emit_y:
                out = (_retain_buffers(out[0], *nqp), out[1])
            else:  # y is dead without emit_y: lift on the new residual
                out = (out[0], _retain_buffers(out[1], *nqp))
        if self._router_slot is not None and self._router_slot.value is None:
            y = out if residual is None else out[0]
            self._router_slot.value = torch.nn.functional.linear(
                y, cast(torch.Tensor, self._router_weight)
            )
        return out

    def _norm_qkva_applies(
        self, x: torch.Tensor, residual: torch.Tensor | None
    ) -> bool:
        """TPU_FUSED_NORM_QKVA's rows branch: decode buckets (`T <= cap`, a
        power of 2), below every Pallas norm bucket."""
        return (
            self._nq_slot is not None
            and not _norm_qkva_off
            and residual is not None
            and x.dim() == 2
            and x.device.type == "tpu"
            and x.dtype == torch.bfloat16
            and residual.dtype == x.dtype
            and residual.shape == x.shape
            and x.shape[-1] == self.hidden_size
            and x.shape[0] <= self._nq_max_rows
            and not self._use_pallas(x, residual)
        )

    def _nq_buffers(self) -> tuple[torch.Tensor, ...]:
        return cast(
            tuple[torch.Tensor, ...],
            (self._nq_lnw, self._nq_w, self._nq_ws, self._nq_qa, self._nq_kva),
        )

    def _forward(self, x: torch.Tensor, residual: torch.Tensor | None):
        if self._oproj_norm_slot is not None:
            return self._forward_oproj_norm(x, residual)
        if self._nq_slot is not None:
            if self._norm_qkva_applies(x, residual):
                assert residual is not None
                # q_c's fp8 quant only where q_b_proj runs its XLA matmul.
                emit_q8 = (True, False) in self._nq_ops and x.shape[0] > fp8_skinny.MAX_M
                decode_qb_min = envs.TPU_DECODE_FUSED_QB_ABSORB_MIN_TOKENS
                skip_qc = (
                    emit_q8
                    and getattr(self, "_nq_skip_qc_ok", False)
                    and (True, True) in self._nq_ops
                    and decode_qb_min > 0
                    and x.shape[0] > envs.bucket_gate_edge(decode_qb_min)
                    and x.shape[0] <= 128
                    and x.shape[0] % 16 == 0
                )
                outs = self._nq_ops[(emit_q8, skip_qc)](
                    x,
                    residual,
                    self._nq_lnw,
                    self._nq_w,
                    self._nq_ws,
                    self._nq_qa,
                    self._nq_kva,
                )
                self._nq_slot.value = (
                    (None, *outs[2:]) if skip_qc else tuple(outs[2:])
                )
                # The unfused side reads the norm's own weight; lift it here too.
                assert _retain_buffers is not None
                if getattr(self, "_nq_emit_y", True):
                    return _retain_buffers(outs[0], self.weight), outs[1]
                return outs[0], _retain_buffers(outs[1], self.weight)
            out = self._forward_unfused(x, residual)
            # The other side of the rows branch reads these; lift them here too.
            assert _retain_buffers is not None
            if residual is None:
                return _retain_buffers(out, *self._nq_buffers())
            y, new_res = out
            y = _retain_buffers(y, *self._nq_buffers())
            return y, new_res
        return self._forward_unfused(x, residual)

    def _forward_oproj_norm(self, x: torch.Tensor, residual: torch.Tensor | None):
        """TPU_PREFILL_OPROJ_NORM: where the attention wrapper left o_proj's fp8
        rows in the slot, run o_proj with this norm (``x`` is a placeholder);
        elsewhere the unfused path. Both sides lift the o_proj weight aliases."""
        assert residual is not None and _retain_buffers is not None
        slot = cast(OprojNormSlot, self._oproj_norm_slot)
        fused, slot.value = slot.value, None
        w_o = cast(torch.Tensor, self._oproj_w)
        s_o = cast(torch.Tensor, self._oproj_ws)
        if fused is None:
            y, new_res = self._forward_unfused(x, residual)
            return _retain_buffers(y, w_o, s_o), new_res
        x_q, x_scale = fused
        assert self._op_oproj_norm is not None
        y, mx_q, mx_scale, y_q, y_scale, new_res = self._op_oproj_norm(
            x_q, x_scale, w_o, s_o, residual, self.weight.data
        )
        cast(PrequantSlot, self._prequant_shared_slot).value = (y_q, y_scale)
        cast(PrequantSlot, self._prequant_moe_slot).value = (mx_q, mx_scale)
        return y, new_res

    def _forward_norm_qkva_prefill(self, x: torch.Tensor, residual: torch.Tensor):
        """TPU_PREFILL_NORM_QKVA: the norm and its paired projection in one
        kernel, on the Pallas norm's buckets (``supports`` is the same rows
        rule); the projection's output goes through the PREQUANT slot."""
        assert fused_norm_qkva_prefill.supports(x.shape[0], x.shape[1])
        assert self._op_nqp is not None and self._prequant_slot is not None
        y, qkv, new_res, *kv = self._op_nqp(
            x,
            residual,
            cast(torch.Tensor, self._nqp_lnw),
            cast(torch.Tensor, self._nqp_w),
            cast(torch.Tensor, self._nqp_ws),
        )
        self._prequant_slot.value = NormQkvaOutput(qkv, kv[0] if kv else None)
        # The unfused side reads the norm's own weight; lift it here too, on
        # a live output (without emit_y, y is dead).
        assert _retain_buffers is not None
        if self._nqp_emit_y:
            return _retain_buffers(y, self.weight), new_res
        return y, _retain_buffers(new_res, self.weight)

    def _forward_unfused(self, x: torch.Tensor, residual: torch.Tensor | None):
        if not self._use_pallas(x, residual):
            return super().forward(x, residual)
        if self._prequant_slot is not None and residual is not None and x.dim() == 2:
            # The same rows predicate as the plain Pallas path above: no new
            # token-count branch. The paired linear takes (y_q, scale).
            if self._op_nqp is not None:
                return self._forward_norm_qkva_prefill(x, residual)
            assert self._op_quant is not None
            y, y_q, scale, new_res = self._op_quant(x, residual, self.weight.data)
            self._prequant_slot.value = (y_q, scale)
            return y, new_res
        if (
            self._prequant_moe_slot is not None
            and residual is not None
            and x.dim() == 2
            and (_norm_qkva_off or x.shape[0] > self._prequant_moe_cut_over)
        ):
            # Same rows predicate again. The paired MoE op takes (x_q, x_scale)
            # on its stage-A prefill kernel; y still feeds the router, unless
            # the norm computed the router logits for the gate.
            assert self._op_quant_moe is not None
            if self._prequant_shared_slot is not None:
                y, x_q, x_scale, y_q, y_scale, new_res = self._op_quant_moe(
                    x, residual, self.weight.data
                )
                self._prequant_shared_slot.value = (y_q, y_scale)
            elif self._router_slot is not None:
                y, x_q, x_scale, new_res, logits = self._op_quant_moe(
                    x, residual, self.weight.data, self._router_weight
                )
                self._router_slot.value = logits
            else:
                y, x_q, x_scale, new_res = self._op_quant_moe(
                    x, residual, self.weight.data
                )
            self._prequant_moe_slot.value = (x_q, x_scale)
            return y, new_res
        if x.dim() == 2:
            # No view ops on the 2-D residual stream: a view the backend
            # lowers as a relayout would cost a full pass at these sizes.
            if residual is None:
                return self._op_nores(x, self.weight.data)
            return self._op_res(x, residual, self.weight.data)
        shape = x.shape
        x2 = x.reshape(-1, self.hidden_size)
        if residual is None:
            return self._op_nores(x2, self.weight.data).reshape(shape)
        y, new_res = self._op_res(
            x2, residual.reshape(-1, self.hidden_size), self.weight.data
        )
        return y.reshape(shape), new_res.reshape(shape)
