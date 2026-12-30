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
import inspect
from collections.abc import Callable
from threading import Lock
from typing import Any, cast

import jax
import torch
from torch_tpu._internal import pallas
from vllm.model_executor.layers.layernorm import RMSNorm

from vllm_torchtpu import envs
from vllm_torchtpu.kernels import fused_add_rmsnorm as kernel
from vllm_torchtpu.kernels.quantized_matmul import fp8_skinny
from vllm_torchtpu.layers.adapter.linear_common import (
    FP8_PALLAS_N_ATTR,
    FP8_PALLAS_WEIGHT,
    KEEP_VLLM_LAYOUT_ATTR,
    PREQUANT_ATTR,
    PrequantSlot,
)
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

_ops: dict[tuple[float, bool], Callable[..., Any]] = {}
_ops_lock = Lock()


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


def _pair(norm, linear, emit_y: bool) -> bool:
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


_quant_moe_shared_parts_ops: dict[tuple[float, int], object] = {}


def _get_quant_moe_shared_parts_op(eps: float, parts: int):
    """``_get_quant_moe_shared_op``'s op on ``x`` given as ``parts`` equal row
    blocks (``kernel.fused_add_rms_norm_quant_moe_shared_parts``): takes
    ``(p0, ..., p{parts - 1}, residual, weight)``, returns the same outputs.
    Built at arming (``arm_oproj_parts``)."""
    key = (float(eps), parts)
    op = _quant_moe_shared_parts_ops.get(key)
    if op is not None:
        return op
    with _ops_lock:
        op = _quant_moe_shared_parts_ops.get(key)
        if op is not None:
            return op
        tag = f"{float(eps):.3e}".replace(".", "p").replace("-", "m").replace("+", "")

        def fn(*args: jax.Array) -> tuple[jax.Array, ...]:
            *xs, residual, weight = args
            return kernel.fused_add_rms_norm_quant_moe_shared_parts(
                tuple(xs),
                residual,
                weight,
                eps=float(eps),
                slice_rows=kernel.SLICE_ROWS,
            )

        def fake(*args):
            *_, residual, _weight = args
            x_q, x_scale, new_res = _quant_moe_fake(residual, residual)
            return (
                torch.empty_like(residual),
                x_q,
                x_scale,
                torch.empty(
                    residual.shape, dtype=torch.float8_e4m3fn, device=residual.device
                ),
                torch.empty(
                    (residual.shape[0], 1), dtype=torch.float32, device=residual.device
                ),
                new_res,
            )

        # A torch custom op takes no varargs: name every part.
        names = [f"p{i}" for i in range(parts)] + ["residual", "weight"]
        for f, ann in ((fn, jax.Array), (fake, torch.Tensor)):
            f.__signature__ = inspect.Signature(  # pyrefly: ignore[missing-attribute]
                [
                    inspect.Parameter(
                        n, inspect.Parameter.POSITIONAL_OR_KEYWORD, annotation=ann
                    )
                    for n in names
                ],
                return_annotation=tuple[ann, ...],
            )
        op = pallas.jax_op(
            f"pallas::fused_add_rmsnorm_quant_moe_shared_p{parts}_{tag}", fn
        )
        op.register_fake(fake)
        _quant_moe_shared_parts_ops[key] = op
        return op


# The part counts the chunked o_proj assembles (mla_attention_op._ROWS_IN_PLACE).
OPROJ_PARTS = (4, 8)


class OprojPartsSlot:
    """Hands a post-attention norm its ``x`` as the row parts the MLA's
    chunked o_proj all-reduces (TPU_PREFILL_OPROJ_AR_CHUNKS), on the buckets
    where the norm reads them unassembled: ``rows > min_rows``, part rows a
    multiple of the kernel's tile (``takes``). A plain object, as
    PrequantSlot: the attention never holds the norm."""

    __slots__ = ("value", "min_rows", "hidden")

    def __init__(self, min_rows: int, hidden: int) -> None:
        self.value: tuple[torch.Tensor, ...] | None = None
        self.min_rows = min_rows
        self.hidden = hidden

    def takes(self, rows: int, parts: int) -> bool:
        return (
            parts in OPROJ_PARTS
            and rows > self.min_rows
            and kernel.supports(rows, self.hidden)
            and (rows // parts) % kernel.DEFAULT_BLOCK_ROWS == 0
        )


def arm_oproj_parts(model: torch.nn.Module) -> int:
    """TPU_PREFILL_OPROJ_PARTS_NORM: pair each post-attention norm that emits
    the one-core MoE and shared-expert fp8 rows (``arm_prequant_moe``) with its
    layer's MLA wrapper whose o_proj takes the chunked V-space merge
    (``arm_oproj_prequant``, TPU_PREFILL_OPROJ_AR_CHUNKS >= 4), so on the
    norm's MoE-quant buckets the wrapper hands it the all-reduced o_proj parts
    and the norm reads each tile from its part: the parts are never assembled
    into one ``[rows, hidden]`` buffer. Call after both. Returns the pairs."""
    from vllm.model_executor.models.deepseek_v2 import DeepseekV2DecoderLayer

    from vllm_torchtpu.layers.adapter.cp_mla_attention import (
        OPROJ_PREQUANT_DTYPE_ATTR,
    )
    from vllm_torchtpu.layers.adapter.custom_ops.mla_attention_op import (
        OPROJ_PARTS_SLOT_ATTR,
        VllmTPUMultiHeadLatentAttentionWrapper,
    )

    if (
        not envs.TPU_PREFILL_OPROJ_PARTS_NORM
        or min(OPROJ_PARTS) > envs.TPU_PREFILL_OPROJ_AR_CHUNKS
    ):
        return 0
    n = 0
    for layer in model.modules():
        ln_post = getattr(layer, "post_attention_layernorm", None)
        attn = getattr(layer, "self_attn", None)
        # The attention output must reach the norm untouched, as
        # DeepseekV2DecoderLayer passes it (except at float16, where it
        # rescales it in between).
        if (
            not isinstance(layer, DeepseekV2DecoderLayer)
            or not isinstance(ln_post, TpuRMSNorm)
            or attn is None
            or ln_post.weight.dtype != torch.bfloat16
            or ln_post._prequant_moe_slot is None
            or ln_post._prequant_shared_slot is None
        ):
            continue
        wrappers = [
            m
            for m in attn.modules()
            if isinstance(m, VllmTPUMultiHeadLatentAttentionWrapper)
            and getattr(m.mla_attn, OPROJ_PREQUANT_DTYPE_ATTR, None) is not None
        ]
        # Without o_proj's own reduction the layer may reduce-scatter the
        # attention output before the norm: x is then not the parts.
        if len(wrappers) != 1 or not wrappers[0].o_proj.reduce_results:
            continue
        ln_post._op_quant_moe_parts = {
            parts: _get_quant_moe_shared_parts_op(ln_post.variance_epsilon, parts)
            for parts in OPROJ_PARTS
        }
        # Every bucket above this takes the norm's MoE-quant branch.
        min_rows = max(
            envs.bucket_gate_edge(ln_post._min_rows), ln_post._prequant_moe_cut_over
        )
        slot = OprojPartsSlot(min_rows, ln_post.hidden_size)
        ln_post._oproj_parts_slot = slot
        setattr(wrappers[0], OPROJ_PARTS_SLOT_ATTR, slot)
        n += 1
    return n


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
    the shared expert the runner runs beside it. Where no MoE op takes the
    rows, the norm is paired with the shared expert's ``gate_up_proj`` alone,
    as ``arm_prequant`` pairs a dense layer's.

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

    n = routed = shared = shared_only = 0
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
        elif cut_over is None:
            # No MoE op takes the norm's fp8 rows (the generic fused MoE): the
            # norm still emits its shared expert's, as it does for a dense
            # layer's gate_up_proj, and y still feeds the router and experts.
            # Not under FUSED_MOE_DECODE_KERNEL: its arming, after this one,
            # takes the shared expert of exactly these layers into its op.
            shared_linear = _shared_expert_linear(runners[0])
            if (
                not envs.FUSED_MOE_DECODE_KERNEL
                and shared_linear is not None
                and _pair(ln_post, shared_linear, True)
            ):
                shared_only += 1
            continue
        elif (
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
    if shared_only:
        logger.info(
            "TPU_FUSED_ADD_RMSNORM_QUANT_MOE: %d MoE norms feed only their shared "
            "expert's fp8 rows (no MoE op takes the routed rows)",
            shared_only,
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
        envs.TPU_DECODE_FUSED_QB_ABSORB_CHIP_PAIRS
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
            # Built on the host and moved over, so the device tensor gets a
            # native [1, n] layout: on torch-tpu 0.3.0 a device-side reshape +
            # clone keeps a strided view that is re-laid out (an eager
            # as_strided launch) on every forward.
            ln_in.register_buffer(
                name,
                t.detach().cpu().reshape(1, -1).contiguous().to(t.device),
                persistent=False,
            )
        emit_y = (
            True
            if not envs.TPU_FUSED_NORM_QKVA_SKIP_DEAD_Y
            else (w._reads_indexer_keys() or w.g_proj is not None)
        )
        skip_qc_ok = (
            qb_slot is not None
            and getattr(w, "_qb_pairs_op_pq", None) is not None
            and not w._reads_indexer_keys()
        )
        setattr(ln_in, "_nq_emit_y", emit_y)  # noqa: B010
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


def arm_next_qkva(model: torch.nn.Module) -> int:
    """TPU_GLMMK_S5A_PREFETCH_QKVA (default off): MoE layer L also runs layer
    L+1's fused_norm_qkva, its kernel prefetching the first
    ``moe_tp_decode_nvfp4.S5A_SLABS`` K-slabs of layer L+1's qkv_a weight into
    VMEM during its all-reduce epilogue. Target model only, after arm_norm_qkva
    and the NVFP4 MoE arm. Above ``S5A_MAX_KERNEL_M`` kernel rows the hand-off
    is not taken and layer L+1 runs its own norm_qkva. Returns the hand-offs
    (74 on GLM-5.2: MoE layers 3..76 -> layers 4..77)."""
    if not envs.TPU_GLMMK_S5A_PREFETCH_QKVA:
        return 0
    from vllm_torchtpu.kernels import fused_norm_qkva
    from vllm_torchtpu.layers.adapter import moe_tp_decode_nvfp4 as nvfp4
    from vllm_torchtpu.layers.adapter.custom_ops.mla_attention_op import (
        VllmTPUMultiHeadLatentAttentionWrapper,
    )

    layers = getattr(getattr(model, "model", model), "layers", None)
    if layers is None:
        return 0
    n = 0
    for i in range(len(layers) - 1):
        lay, nxt = layers[i], layers[i + 1]
        post_ln = getattr(lay, "post_attention_layernorm", None)
        ln_in1 = getattr(nxt, "input_layernorm", None)
        mlp, attn1 = getattr(lay, "mlp", None), getattr(nxt, "self_attn", None)
        if (
            not isinstance(post_ln, TpuRMSNorm)
            or not isinstance(ln_in1, TpuRMSNorm)
            or ln_in1._nq_slot is None
            or mlp is None
            or attn1 is None
        ):
            continue
        experts = [
            m
            for m in mlp.modules()
            if getattr(getattr(m, "quant_method", None), nvfp4._OP_ATTR, None)
            is not None
        ]
        wrappers = [
            m
            for m in attn1.modules()
            if isinstance(m, VllmTPUMultiHeadLatentAttentionWrapper)
        ]
        if len(experts) != 1 or len(wrappers) != 1:
            continue
        ex, w = experts[0], wrappers[0]
        qkva_statics = {
            "eps": (
                float(ln_in1.variance_epsilon),
                float(cast(float, w.q_a_layernorm.variance_epsilon)),
                float(cast(float, w.kv_a_layernorm.variance_epsilon)),
            ),
            "ranks": (
                int(cast(int, w.q_lora_rank)),
                int(w.kv_lora_rank),
                int(w.qk_rope_head_dim),
            ),
            "tile_k": int(fused_norm_qkva.TILE_K),
            "emit_y": bool(getattr(ln_in1, "_nq_emit_y", True)),
            "slabs": int(nvfp4.S5A_SLABS),
        }
        if not nvfp4.arm_next_qkva_op(ex, qkva_statics):
            continue
        # Aliases (same storage), never module references (PrequantSlot rule).
        for name, t in (
            ("_next_qkva_lnw", ln_in1._nq_lnw),
            ("_next_qkva_w", ln_in1._nq_w),
            ("_next_qkva_ws", ln_in1._nq_ws),
            ("_next_qkva_qa", ln_in1._nq_qa),
            ("_next_qkva_kva", ln_in1._nq_kva),
        ):
            ex.register_buffer(name, cast(torch.Tensor, t), persistent=False)
        # Above the prefetch's kernel row bound the MoE takes its plain op
        # (moe_tp_decode._forward_armed) and layer L+1 runs its own norm_qkva.
        ex._next_qkva_max_rows = min(int(ln_in1._nq_max_rows), nvfp4.S5A_MAX_KERNEL_M)
        ex._next_qkva_q8_max = (
            fp8_skinny.MAX_M if (True, False) in ln_in1._nq_ops else None
        )
        ex._next_qkva_slot = ln_in1._nq_slot
        resid_slot = PrequantSlot()
        ex._next_qkva_resid_slot = resid_slot
        ln_in1._next_qkva_resid_slot = resid_slot
        rin_slot = PrequantSlot()
        ex._next_qkva_rin_slot = rin_slot
        post_ln._next_qkva_rin_slot = rin_slot
        n += 1
    logger.info(
        "TPU_GLMMK_S5A_PREFETCH_QKVA: %d MoE -> next-layer norm_qkva hand-offs, "
        "%d slabs prefetched up to %d kernel rows",
        n,
        nvfp4.S5A_SLABS,
        nvfp4.S5A_MAX_KERNEL_M,
    )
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
        # TPU_FUSED_ADD_RMSNORM_QUANT_MOE: set by arm_prequant_moe.
        self._prequant_moe_slot = None
        self._prequant_moe_cut_over = 0
        self._op_quant_moe = None
        self._router_slot = None
        self._prequant_shared_slot = None
        # TPU_PREFILL_OPROJ_PARTS_NORM: set by arm_oproj_parts.
        self._oproj_parts_slot: OprojPartsSlot | None = None
        self._op_quant_moe_parts: dict[int, Any] = {}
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
        # TPU_GLMMK_S5A_PREFETCH_QKVA: layer L's post_attention_layernorm hands
        # residual_L to its MoE (the attribute exists only when arm_next_qkva
        # armed this norm).
        rin = getattr(self, "_next_qkva_rin_slot", None)
        if rin is not None and residual is not None:
            rin.value = out[1]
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
        # TPU_GLMMK_S5A_PREFETCH_QKVA: layer L's MoE already ran this norm's
        # fused_norm_qkva and filled `_nq_slot`; the attribute exists only when
        # armed.
        hand_off = getattr(self, "_next_qkva_resid_slot", None)
        if hand_off is not None and hand_off.value is not None:
            y1, resid1 = hand_off.value
            hand_off.value = None
            if self._norm_qkva_applies(x, residual) and not (
                (True, False) in self._nq_ops and x.shape[0] > fp8_skinny.MAX_M
            ):
                # Both sides of the rows branch lift the same buffers.
                assert _retain_buffers is not None
                bufs = (self.weight, *self._nq_buffers())
                if getattr(self, "_nq_emit_y", True):
                    return _retain_buffers(y1, *bufs), resid1
                return resid1, _retain_buffers(resid1, *bufs)
            # This norm would not take the plain op: drop the hand-off and run
            # its own path (same bits; only time is lost).
            assert self._nq_slot is not None
            self._nq_slot.value = None
        if self._nq_slot is not None:
            if self._norm_qkva_applies(x, residual):
                assert residual is not None
                # q_c's fp8 quant only where q_b_proj runs its XLA matmul.
                emit_q8 = (True, False) in self._nq_ops and x.shape[
                    0
                ] > fp8_skinny.MAX_M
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
                self._nq_slot.value = (None, *outs[2:]) if skip_qc else tuple(outs[2:])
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

    def _forward_parts(
        self, parts: tuple[torch.Tensor, ...], residual: torch.Tensor | None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """``_forward_unfused``'s MoE-quant branch (with the shared expert's
        rows) on ``x = concatenate(parts)``, reading each tile from its part."""
        assert self._oproj_parts_slot is not None and residual is not None
        assert self._oproj_parts_slot.takes(residual.shape[0], len(parts))
        assert self._prequant_moe_slot is not None
        assert self._prequant_shared_slot is not None
        assert self._use_pallas(residual, residual)
        op = self._op_quant_moe_parts[len(parts)]
        y, x_q, x_scale, y_q, y_scale, new_res = op(*parts, residual, self.weight.data)
        self._prequant_shared_slot.value = (y_q, y_scale)
        self._prequant_moe_slot.value = (x_q, x_scale)
        return y, new_res

    def _forward_unfused(self, x: torch.Tensor, residual: torch.Tensor | None):
        parts_slot = self._oproj_parts_slot
        if parts_slot is not None and parts_slot.value is not None:
            # The MLA left x as its o_proj parts (it decided by
            # parts_slot.takes); x itself is a placeholder nobody reads.
            parts, parts_slot.value = parts_slot.value, None
            return self._forward_parts(parts, residual)
        if not self._use_pallas(x, residual):
            return super().forward(x, residual)
        if self._prequant_slot is not None and residual is not None and x.dim() == 2:
            # The same rows predicate as the plain Pallas path above: no new
            # token-count branch. The paired linear takes (y_q, scale).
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
