# Copyright 2026 Google LLC
# SPDX-License-Identifier: Apache-2.0
"""Torch bridge for the one-core W4A8 build of fused_moe_prefill_nvfp4.

Behind ``FUSED_MOE_PREFILL_NVFP4_ONE_CORE`` (default off). On an admitted MoE
layer, ``VllmFp8MoEMethodTPU.apply_monolithic`` hands the routed experts to one
op instead of ``fused_moe_gmm``. The op's body branches on the static token
count of the bucket being compiled:

  - ``T > envs.bucket_gate_edge(FUSED_MOE_PREFILL_NVFP4_ONE_CORE_MIN_TOKENS)``:
    ``fused_moe_prefill_nvfp4_one_core`` (whole experts on one core, W4A8:
    per-row FP8 activations, FP4 weights, a local combine);
  - otherwise: ``fused_moe_func`` with the statics ``fused_moe_gmm`` uses, so
    those buckets compute what they compute without the flag.

The op gets what ``fused_moe_gmm`` gets: the routed top-k weights as routing
returns them and ``routed_scale`` 1.0, so the routed scaling factor stays with
the runner, which applies it to the output of either branch. The shared expert
stays on the runner too.

A layer is admitted at load (``arm_moe_prefill_one_core``) when every routed
expert is on this rank (no EP, or EP of size 1 as ``TPU_MOE_EP_TP_SIZE`` leaves
it when it spans the whole TP group) and it runs no PCP or SP, its MoE path does
not own collectives, it has no routed biases, its activation is SiLU, its routed
experts are unpacked K-major FP4 (``float4_e2m1fn_x2``) with 4D float32 block
scales, and the kernel's own admission accepts its shapes. Under TP > 1 each
rank holds an I-slice of every expert, so the op returns this rank's partial
sum, which the runner all-reduces over TP (or, with DP folded into the MoE TP
size, combines) as it does ``fused_moe_gmm``'s. Each rank keeps TP1's per-row
intermediate requant per I-chunk (the kernel's admission requires ``i_chunk`` to
divide the local I); the cross-rank sum is the runner's BF16 all-reduce. The
admission reads the layer's tensors and parallel config, not the
requantization record or the requantization flags.
"""

import collections
import functools
from typing import Any

import jax
import jax.numpy as jnp
import torch
from torch_tpu._internal import pallas

import vllm_torchtpu.envs as envs
from vllm_torchtpu.layers.core.fused_moe_gmm import (
    fused_moe_func,
    resolve_onehot_permute_threshold,
)
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

_OP_ATTR = "_moe_prefill_one_core_op"
# TPU_FUSED_ADD_RMSNORM_QUANT_MOE: the op that takes the paired norm's fp8 rows,
# built from the (gate_edge, statics) admission recorded under _STATICS_ATTR.
_OP_PREQUANT_ATTR = "_moe_prefill_one_core_op_prequant"
_STATICS_ATTR = "_moe_prefill_one_core_statics"
# The kernel's admission does not depend on the token count beyond T > 0 (its
# VMEM plan uses the static maximum tile), so one probe size serves all buckets.
_ADMISSION_PROBE_TOKENS = 4096

_OPS: dict[tuple, Any] = {}
_op_counter = 0

# Per process (one pipeline stage): admission tallies, and the token counts the
# op body has been traced at.
_admission: dict[str, Any] = {
    "armed": 0,
    "seen": 0,
    "refused": collections.Counter(),
    "logged": None,
}
_traced_tokens: set[int] = set()
_trace_count = 0


def _prefill_kernel():
    from vllm_torchtpu.kernels.experimental import fused_moe_prefill_nvfp4

    return fused_moe_prefill_nvfp4


def _sds(t: torch.Tensor):
    from vllm_torchtpu.layers.adapter.moe_tp_decode import _sds as tensor_sds

    return tensor_sds(t)


def _gmm_statics(*, topk: int, activation: str, use_ep: bool = False) -> dict[str, Any]:
    """The statics ``fused_moe_gmm`` builds its op with, for a layer with
    unpacked FP4 weights (``rhs_quant_dtype`` None); ``use_ep`` as it derives it
    (the layer has an ``experts_start``)."""
    return {
        "topk": topk,
        "activation": activation,
        "use_ep": use_ep,
        "use_sparse_core": envs.USE_MOE_SPARSE_CORE,
        "onehot_moe_permute_threshold": resolve_onehot_permute_threshold(),
        "rhs_quant_dtype": None,
        "skip_padded_tokens": envs.TPU_MOE_SKIP_PADDED_TOKENS,
        "onehot_sortfree": envs.TPU_MOE_ONEHOT_SORTFREE,
    }


def _note_trace(tokens: int, gate_edge: int) -> None:
    """Runs in the op's body, which JAX traces when the op is lowered, outside
    the model's Dynamo trace. So the stage's admission tally is logged here, at
    the first trace and again if it changed (a drafter loaded later), and each
    new token count once."""
    global _trace_count
    _trace_count += 1
    _log_admission()
    if tokens in _traced_tokens:
        return
    _traced_tokens.add(tokens)
    logger.info(
        "one-core MoE prefill: new op shape T=%d (%s); shapes so far %s, traces %d",
        tokens,
        "one-core W4A8" if tokens > gate_edge else "GMM",
        sorted(_traced_tokens),
        _trace_count,
    )


def _op_body(
    x: jax.Array,
    w1: jax.Array,
    w2: jax.Array,
    w1_scale: jax.Array,
    w2_scale: jax.Array,
    topk_weights: jax.Array,
    topk_ids: jax.Array,
    experts_start: jax.Array,
    *,
    gate_edge: int,
    topk: int,
    activation: str,
    use_ep: bool,
    use_sparse_core: bool,
    onehot_moe_permute_threshold: int,
    rhs_quant_dtype: jnp.dtype | None,
    skip_padded_tokens: bool,
    onehot_sortfree: bool | None,
) -> jax.Array:
    # pallas.jax_op builds a torch custom op from this signature, and refuses
    # an operand without a type annotation. Every keyword is a static of the
    # op: on the device, torch_tpu's pallas call exports the function with
    # jax.export, which hashes each static, so each one is a hashable value of
    # its own, bound as fused_moe.py binds fused_moe_func's (a dict of them is
    # not hashable).
    tokens = x.shape[0]
    _note_trace(tokens, gate_edge)
    if tokens > gate_edge:
        return _prefill_kernel().fused_moe_prefill_nvfp4_one_core(
            x, w1, w2, w1_scale, w2_scale, topk_weights, topk_ids
        )
    return fused_moe_func(
        x,
        w1,
        w2,
        w1_scale,
        w2_scale,
        None,
        None,
        topk_weights,
        topk_ids,
        experts_start,
        topk=topk,
        activation=activation,
        use_ep=use_ep,
        use_sparse_core=use_sparse_core,
        onehot_moe_permute_threshold=onehot_moe_permute_threshold,
        rhs_quant_dtype=rhs_quant_dtype,
        skip_padded_tokens=skip_padded_tokens,
        onehot_sortfree=onehot_sortfree,
    )


def _op_body_prequant(
    x: jax.Array,
    x_q: jax.Array,
    x_scale: jax.Array,
    w1: jax.Array,
    w2: jax.Array,
    w1_scale: jax.Array,
    w2_scale: jax.Array,
    topk_weights: jax.Array,
    topk_ids: jax.Array,
    experts_start: jax.Array,
    *,
    gate_edge: int,
    topk: int,
    activation: str,
    use_ep: bool,
    use_sparse_core: bool,
    onehot_moe_permute_threshold: int,
    rhs_quant_dtype: jnp.dtype | None,
    skip_padded_tokens: bool,
    onehot_sortfree: bool | None,
) -> jax.Array:
    """``_op_body`` on rows quantized upstream: ``(x_q, x_scale)`` are
    ``_quantize_rows(x)`` bit for bit (the paired norm's kernel), so the
    one-core branch skips its own quantization. The GMM branch reads ``x``."""
    tokens = x.shape[0]
    if tokens <= gate_edge:
        return _op_body(
            x,
            w1,
            w2,
            w1_scale,
            w2_scale,
            topk_weights,
            topk_ids,
            experts_start,
            gate_edge=gate_edge,
            topk=topk,
            activation=activation,
            use_ep=use_ep,
            use_sparse_core=use_sparse_core,
            onehot_moe_permute_threshold=onehot_moe_permute_threshold,
            rhs_quant_dtype=rhs_quant_dtype,
            skip_padded_tokens=skip_padded_tokens,
            onehot_sortfree=onehot_sortfree,
        )
    _note_trace(tokens, gate_edge)
    return _prefill_kernel().fused_moe_prefill_nvfp4_one_core(
        x, w1, w2, w1_scale, w2_scale, topk_weights, topk_ids, x_q=x_q, x_scale=x_scale
    )


def _get_op(gate_edge: int, gmm_statics: dict[str, Any], prequant: bool = False):
    global _op_counter
    key = (
        gate_edge,
        prequant,
        tuple(sorted(gmm_statics.items(), key=lambda kv: kv[0])),
    )
    op = _OPS.get(key)
    if op is not None:
        return op
    op = pallas.jax_op(
        f"pallas::fused_moe_prefill_one_core{'_prequant' * prequant}_{_op_counter}",
        functools.partial(
            _op_body_prequant if prequant else _op_body,
            gate_edge=gate_edge,
            **gmm_statics,
        ),
    )
    _op_counter += 1

    # vLLM traces the token dimension as dynamic, so the default fake would
    # pin it; the output has the shape of the hidden states.
    def _fake(hidden_states, *args, **kwargs):
        return torch.empty_like(hidden_states)

    op.register_fake(_fake)
    _OPS[key] = op
    return op


def admission_refusal(quant_method: Any, layer: Any, *, activation: str) -> str | None:
    """``None`` if the one-core op can serve ``layer``, else the reason."""
    from vllm_torchtpu.layers.adapter.pipelined_fused_moe import (
        enable_pipelined_collective_and_compute,
    )

    if getattr(quant_method, "_use_adaptive_fused_moe", False):
        return "the adaptive fused MoE serves this layer"
    pc = layer.moe_config.moe_parallel_config
    if pc.use_ep and pc.ep_size != 1:
        return f"needs every routed expert on this rank (ep {pc.ep_size})"
    pcp, sp = getattr(pc, "pcp_size", 1), getattr(pc, "sp_size", 1)
    if pcp != 1 or sp != 1:
        return f"needs no PCP / SP (pcp {pcp}, sp {sp})"
    if enable_pipelined_collective_and_compute() or envs.TPU_MOE_FP8_ALL_GATHER:
        return "the MoE path owns its collectives"
    if activation != "silu":
        return f"activation {activation!r} (the kernel runs silu)"
    if (
        getattr(layer, "w13_bias", None) is not None
        or getattr(layer, "w2_bias", None) is not None
    ):
        return "routed expert biases"
    w13, w2 = layer.w13_weight, layer.w2_weight
    fp4_x2 = getattr(torch, "float4_e2m1fn_x2", None)
    if fp4_x2 is None or w13.dtype != fp4_x2 or w2.dtype != fp4_x2:
        return (
            f"routed experts are {w13.dtype} / {w2.dtype}, not unpacked K-major "
            "FP4 (float4_e2m1fn_x2)"
        )
    s13 = getattr(layer, "w13_weight_scale_inv", None)
    s2 = getattr(layer, "w2_weight_scale_inv", None)
    if s13 is None or s2 is None:
        return "missing w13_weight_scale_inv / w2_weight_scale_inv"
    if s13.dtype != torch.float32 or s2.dtype != torch.float32:
        return f"block scales are {s13.dtype} / {s2.dtype}, not float32"
    if s13.dim() != 4 or s2.dim() != 4:
        return f"block scales are {s13.dim()}D / {s2.dim()}D, not 4D"

    topk = layer.moe_config.experts_per_token
    hidden = _sds(w13).shape[1]
    tokens = _ADMISSION_PROBE_TOKENS
    try:
        return _prefill_kernel().fused_moe_prefill_nvfp4_one_core_unsupported_reason(
            jax.ShapeDtypeStruct((tokens, hidden), jnp.bfloat16),
            _sds(w13),
            _sds(w2),
            _sds(s13),
            _sds(s2),
            jax.ShapeDtypeStruct((tokens, topk), jnp.bfloat16),
            jax.ShapeDtypeStruct((tokens, topk), jnp.int32),
        )
    except Exception as exc:  # noqa: BLE001 - a refusal, not a load failure
        return f"kernel admission raised {type(exc).__name__}: {exc}"


def arm_moe_prefill_one_core(quant_method: Any, layer: Any, *, activation: str) -> bool:
    """Admit ``layer`` and build its op, or record the refusal. Called once per
    MoE layer at load, outside tracing."""
    _admission["seen"] += 1
    reason = admission_refusal(quant_method, layer, activation=activation)
    if reason is not None:
        _admission["refused"][reason] += 1
        setattr(quant_method, _OP_ATTR, None)
        logger.warning(
            "one-core MoE prefill: MoE layer refused (%d refused, %d armed so far): %s",
            sum(_admission["refused"].values()),
            _admission["armed"],
            reason,
        )
        return False
    gate_edge = envs.bucket_gate_edge(envs.FUSED_MOE_PREFILL_NVFP4_ONE_CORE_MIN_TOKENS)
    statics = _gmm_statics(
        topk=layer.moe_config.experts_per_token,
        activation=activation,
        use_ep=layer.moe_config.moe_parallel_config.use_ep,
    )
    setattr(quant_method, _OP_ATTR, _get_op(gate_edge, statics))
    setattr(quant_method, _STATICS_ATTR, (gate_edge, statics))
    _admission["armed"] += 1
    return True


def _taken_before_one_core(quant_method: Any) -> bool:
    """Whether an op that ``apply_monolithic`` dispatches ahead of the one-core
    branch also armed this layer (they arm after it, at load or later, and can
    hold TP layers too): its rows then never reach the one-core op."""
    from vllm_torchtpu.layers.adapter.fused_moe_ep import fused_moe_ep_supported
    from vllm_torchtpu.layers.adapter.moe_tp_decode import moe_tp_decode_supported
    from vllm_torchtpu.layers.adapter.moe_tp_decode_nvfp4 import (
        moe_tp_decode_nvfp4_supported,
    )

    return (
        fused_moe_ep_supported(quant_method)
        or moe_tp_decode_supported(quant_method)
        or moe_tp_decode_nvfp4_supported(quant_method)
    )


def arm_prequant_op(layer: Any) -> int | None:
    """``TPU_FUSED_ADD_RMSNORM_QUANT_MOE``: build (at load, outside Dynamo) the
    op of an armed layer that takes its norm's fp8 rows. Returns the token
    count above which it runs the one-core kernel on them, or ``None`` when
    the layer is not armed, or another MoE op takes it first."""
    method = layer.quant_method
    if not moe_prefill_one_core_supported(method) or _taken_before_one_core(method):
        return None
    gate_edge, statics = getattr(method, _STATICS_ATTR)
    setattr(method, _OP_PREQUANT_ATTR, _get_op(gate_edge, statics, prequant=True))
    return gate_edge


def _log_admission() -> None:
    state = (
        _admission["armed"],
        _admission["seen"],
        tuple(sorted(_admission["refused"].items())),
    )
    if state == _admission["logged"]:
        return
    _admission["logged"] = state
    armed, seen, _ = state
    log = logger.info if armed or not seen else logger.warning
    log(
        "one-core MoE prefill: armed %d/%d MoE layers (one-core W4A8 at T > %d); "
        "refused: %s",
        armed,
        seen,
        envs.bucket_gate_edge(envs.FUSED_MOE_PREFILL_NVFP4_ONE_CORE_MIN_TOKENS),
        dict(_admission["refused"]) or "none",
    )


def moe_prefill_one_core_supported(quant_method: Any) -> bool:
    """Whether admission gave this layer's quant method the op. An attribute
    read only: it runs inside the model's Dynamo trace, where a logger call is
    not traceable under ``fullgraph=True``. Refusals are logged at load and the
    tally from the op's body."""
    return getattr(quant_method, _OP_ATTR, None) is not None


def moe_prefill_one_core(
    quant_method: Any,
    layer: Any,
    x: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
) -> torch.Tensor:
    """The routed experts of an armed layer, for the runner to scale and add to
    the shared expert, as ``fused_moe_gmm``'s output is."""
    from vllm_torchtpu.layers.adapter.moe_tp_decode import PREQUANT_MOE_ATTR

    experts_start = getattr(layer, "_experts_start", None)
    if experts_start is None:
        # A non-EP layer's GMM branch runs with use_ep False and never reads it,
        # but the op needs a tensor to keep a fixed arity, as fused_moe_gmm does.
        experts_start = torch.zeros((), dtype=torch.int32, device=x.device)
    # TPU_FUSED_ADD_RMSNORM_QUANT_MOE: the norm that produced `x` left this
    # op's own row quantization of it, on the one-core buckets.
    slot = getattr(layer, PREQUANT_MOE_ATTR, None)
    prequant = None if slot is None else slot.value
    if prequant is not None:
        assert slot is not None
        slot.value = None
        return getattr(quant_method, _OP_PREQUANT_ATTR)(
            x,
            *prequant,
            layer.w13_weight,
            layer.w2_weight,
            layer.w13_weight_scale_inv,
            layer.w2_weight_scale_inv,
            topk_weights,
            topk_ids,
            experts_start,
        )
    op = getattr(quant_method, _OP_ATTR)
    return op(
        x,
        layer.w13_weight,
        layer.w2_weight,
        layer.w13_weight_scale_inv,
        layer.w2_weight_scale_inv,
        topk_weights,
        topk_ids,
        experts_start,
    )
