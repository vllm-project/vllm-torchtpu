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

With ``FUSED_MOE_PREFILL_NVFP4_ONE_CORE_SHARED_DOWN`` an admitted layer's op
also owns the shared expert's down projection and the runner's ``shared +
routed_scaling_factor * routed`` (``arm_shared_down``, after load): the bridge
runs the shared expert's gate/up and activation as the runner would, the op
takes their output, and on the one-core buckets the routed combine and the down
projection run as one kernel (``combine_shared_down``); elsewhere the op adds
the runner's sum itself, so every bucket returns the layer's output.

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
import dataclasses
import functools
from typing import Any

import jax
import jax.numpy as jnp
import torch
from torch_tpu._internal import pallas

import vllm_torchtpu.envs as envs
from vllm_torchtpu.kernels.quantized_matmul.util import (
    quantize_tensor,
    xla_prequantized_matmul,
)
from vllm_torchtpu.layers.adapter.linear_common import (
    FP8_PALLAS_N_ATTR,
    PREQUANT_ATTR,
    _quantized_matmul_jax,
    is_xla_fp8_projection,
)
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
# FUSED_MOE_PREFILL_NVFP4_ONE_CORE_SHARED_DOWN: on the routed layer, the shared
# expert it took over (a _SharedDown); on its quant method, the ops that take
# the shared intermediate (plain and prequant).
_SHARED_ATTR = "_moe_prefill_one_core_shared"
_OP_SHARED_ATTR = "_moe_prefill_one_core_op_shared"
_OP_SHARED_PREQUANT_ATTR = "_moe_prefill_one_core_op_shared_prequant"
# FUSED_MOE_PREFILL_NVFP4_ONE_CORE_SHARED_GATE_UP: the prequant op that also
# runs the shared expert's gate/up projection from the norm's shared fp8 rows.
_OP_SHARED_GATE_UP_ATTR = "_moe_prefill_one_core_op_shared_gate_up"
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


def _one_kernel_tail(tokens: int, topk: int, hidden: int, inter: int) -> bool:
    """Whether a one-core bucket's combine and shared down projection run as
    one ``combine_shared_down`` call: that kernel takes the shapes, and the
    combine it replaces is one flat call over all tokens (the one-core build's
    ``whole`` combine), whose per-token sum it reproduces."""
    from vllm_torchtpu.kernels.experimental.fused_moe_prefill import (
        fused_moe_prefill_kernel_v2 as prefill_v2,
    )
    from vllm_torchtpu.kernels.experimental.fused_moe_prefill_nvfp4 import (
        combine_shared_down,
    )

    return (
        bool(prefill_v2.combine_step_tokens(tokens))
        and combine_shared_down.unsupported_reason(tokens, topk, hidden, inter) is None
    )


def _shared_mid(
    x_q: jax.Array, x_scale: jax.Array, w13: jax.Array, w13_scale: jax.Array
) -> jax.Array:
    """The shared expert's intermediate from the norm's fp8 rows, as the runner
    computes it: its gate_up_proj (``xla_prequantized_matmul``) and SiluAndMul."""
    from vllm_torchtpu.kernels.experimental.fused_moe_prefill_nvfp4 import (
        shared_gate_up,
    )

    gate_up = xla_prequantized_matmul(x_q, x_scale, w13, w13_scale, jnp.bfloat16)
    inter = w13.shape[1] // 2
    return shared_gate_up.silu_and_mul(gate_up[:, :inter], gate_up[:, inter:])


def _shared_body(
    x: jax.Array,
    prequant: tuple[jax.Array, jax.Array] | None,
    mid: jax.Array | None,
    w2s: jax.Array,
    w2s_scale: jax.Array,
    w1: jax.Array,
    w2: jax.Array,
    w1_scale: jax.Array,
    w2_scale: jax.Array,
    topk_weights: jax.Array,
    topk_ids: jax.Array,
    experts_start: jax.Array,
    *,
    routed_scale: float,
    gate_edge: int,
    gate_up: tuple[jax.Array, ...] | None = None,
    **gmm_statics: Any,
) -> jax.Array:
    """The layer's output, ``shared + routed_scale * routed``, where shared is
    the shared expert's down projection of its intermediate ``mid`` (the
    runner's ``down_proj``: ``xla_quantized_matmul``). With ``gate_up`` (the
    norm's shared rows and the gate/up weight) the op computes ``mid`` itself."""
    tokens, hidden = x.shape
    topk, inter = topk_ids.shape[1], w2s.shape[0]
    if tokens > gate_edge and _one_kernel_tail(tokens, topk, hidden, inter):
        from vllm_torchtpu.kernels.experimental.fused_moe_prefill_nvfp4 import (
            combine_shared_down,
        )

        _note_trace(tokens, gate_edge)
        rows = {} if prequant is None else {"x_q": prequant[0], "x_scale": prequant[1]}
        slab, slab_row, coeff = _prefill_kernel().fused_moe_prefill_nvfp4_one_core(
            x,
            w1,
            w2,
            w1_scale,
            w2_scale,
            topk_weights,
            topk_ids,
            return_slab=True,
            **rows,
        )
        if gate_up is None:
            mid_q, mid_scale = quantize_tensor(mid, w2s.dtype)
        else:
            from vllm_torchtpu.kernels.experimental.fused_moe_prefill_nvfp4 import (
                shared_gate_up,
            )

            if shared_gate_up.unsupported_reason(tokens, hidden, inter) is None:
                mid_q, mid_scale = shared_gate_up.shared_gate_up_quant(*gate_up)
            else:
                # A bucket the gate/up kernel's row tiles do not divide: the
                # chain it reproduces, bit for bit.
                mid_q, mid_scale = quantize_tensor(_shared_mid(*gate_up), w2s.dtype)
        return combine_shared_down.build(
            tokens=tokens,
            topk=topk,
            hidden=hidden,
            inter=inter,
            routed_scale=routed_scale,
        )(slab, coeff, slab_row, mid_q, mid_scale, w2s, w2s_scale)
    if mid is None:
        assert gate_up is not None
        mid = _shared_mid(*gate_up)
    routed_args = (w1, w2, w1_scale, w2_scale, topk_weights, topk_ids, experts_start)
    if prequant is None:
        routed = _op_body(x, *routed_args, gate_edge=gate_edge, **gmm_statics)
    else:
        routed = _op_body_prequant(
            x, *prequant, *routed_args, gate_edge=gate_edge, **gmm_statics
        )
    shared = _quantized_matmul_jax(mid, w2s, w2s_scale)
    return shared + routed * jnp.asarray(routed_scale, routed.dtype)


def _op_body_shared(
    x: jax.Array,
    mid: jax.Array,
    w2s: jax.Array,
    w2s_scale: jax.Array,
    w1: jax.Array,
    w2: jax.Array,
    w1_scale: jax.Array,
    w2_scale: jax.Array,
    topk_weights: jax.Array,
    topk_ids: jax.Array,
    experts_start: jax.Array,
    *,
    gate_edge: int,
    routed_scale: float,
    topk: int,
    activation: str,
    use_ep: bool,
    use_sparse_core: bool,
    onehot_moe_permute_threshold: int,
    rhs_quant_dtype: jnp.dtype | None,
    skip_padded_tokens: bool,
    onehot_sortfree: bool | None,
) -> jax.Array:
    """``_shared_body`` on rows the op quantizes itself."""
    return _shared_body(
        x,
        None,
        mid,
        w2s,
        w2s_scale,
        w1,
        w2,
        w1_scale,
        w2_scale,
        topk_weights,
        topk_ids,
        experts_start,
        gate_edge=gate_edge,
        routed_scale=routed_scale,
        topk=topk,
        activation=activation,
        use_ep=use_ep,
        use_sparse_core=use_sparse_core,
        onehot_moe_permute_threshold=onehot_moe_permute_threshold,
        rhs_quant_dtype=rhs_quant_dtype,
        skip_padded_tokens=skip_padded_tokens,
        onehot_sortfree=onehot_sortfree,
    )


def _op_body_shared_prequant(
    x: jax.Array,
    x_q: jax.Array,
    x_scale: jax.Array,
    mid: jax.Array,
    w2s: jax.Array,
    w2s_scale: jax.Array,
    w1: jax.Array,
    w2: jax.Array,
    w1_scale: jax.Array,
    w2_scale: jax.Array,
    topk_weights: jax.Array,
    topk_ids: jax.Array,
    experts_start: jax.Array,
    *,
    gate_edge: int,
    routed_scale: float,
    topk: int,
    activation: str,
    use_ep: bool,
    use_sparse_core: bool,
    onehot_moe_permute_threshold: int,
    rhs_quant_dtype: jnp.dtype | None,
    skip_padded_tokens: bool,
    onehot_sortfree: bool | None,
) -> jax.Array:
    """``_shared_body`` on the paired norm's rows (``_op_body_prequant``)."""
    return _shared_body(
        x,
        (x_q, x_scale),
        mid,
        w2s,
        w2s_scale,
        w1,
        w2,
        w1_scale,
        w2_scale,
        topk_weights,
        topk_ids,
        experts_start,
        gate_edge=gate_edge,
        routed_scale=routed_scale,
        topk=topk,
        activation=activation,
        use_ep=use_ep,
        use_sparse_core=use_sparse_core,
        onehot_moe_permute_threshold=onehot_moe_permute_threshold,
        rhs_quant_dtype=rhs_quant_dtype,
        skip_padded_tokens=skip_padded_tokens,
        onehot_sortfree=onehot_sortfree,
    )


def _op_body_shared_gate_up(
    x: jax.Array,
    x_q: jax.Array,
    x_scale: jax.Array,
    shared_x_q: jax.Array,
    shared_x_scale: jax.Array,
    w13s: jax.Array,
    w13s_scale: jax.Array,
    w2s: jax.Array,
    w2s_scale: jax.Array,
    w1: jax.Array,
    w2: jax.Array,
    w1_scale: jax.Array,
    w2_scale: jax.Array,
    topk_weights: jax.Array,
    topk_ids: jax.Array,
    experts_start: jax.Array,
    *,
    gate_edge: int,
    routed_scale: float,
    topk: int,
    activation: str,
    use_ep: bool,
    use_sparse_core: bool,
    onehot_moe_permute_threshold: int,
    rhs_quant_dtype: jnp.dtype | None,
    skip_padded_tokens: bool,
    onehot_sortfree: bool | None,
) -> jax.Array:
    """``_op_body_shared_prequant`` that also runs the shared expert's gate/up
    projection on the norm's shared fp8 rows."""
    return _shared_body(
        x,
        (x_q, x_scale),
        None,
        w2s,
        w2s_scale,
        w1,
        w2,
        w1_scale,
        w2_scale,
        topk_weights,
        topk_ids,
        experts_start,
        gate_up=(shared_x_q, shared_x_scale, w13s, w13s_scale),
        gate_edge=gate_edge,
        routed_scale=routed_scale,
        topk=topk,
        activation=activation,
        use_ep=use_ep,
        use_sparse_core=use_sparse_core,
        onehot_moe_permute_threshold=onehot_moe_permute_threshold,
        rhs_quant_dtype=rhs_quant_dtype,
        skip_padded_tokens=skip_padded_tokens,
        onehot_sortfree=onehot_sortfree,
    )


def _get_op(
    gate_edge: int,
    gmm_statics: dict[str, Any],
    prequant: bool = False,
    routed_scale: float | None = None,
    gate_up: bool = False,
):
    """The op of these statics. ``routed_scale`` set: the op that owns the
    shared expert's down projection and the runner's sum
    (FUSED_MOE_PREFILL_NVFP4_ONE_CORE_SHARED_DOWN); ``gate_up``: and its
    gate/up projection (FUSED_MOE_PREFILL_NVFP4_ONE_CORE_SHARED_GATE_UP)."""
    global _op_counter
    assert not gate_up or (prequant and routed_scale is not None)
    key = (
        gate_edge,
        prequant,
        routed_scale,
        gate_up,
        tuple(sorted(gmm_statics.items(), key=lambda kv: kv[0])),
    )
    op = _OPS.get(key)
    if op is not None:
        return op
    shared = routed_scale is not None
    body = {
        (False, False): _op_body,
        (True, False): _op_body_prequant,
        (False, True): _op_body_shared,
        (True, True): _op_body_shared_prequant,
    }[(prequant, shared)]
    if gate_up:
        body = _op_body_shared_gate_up
    extra = {"routed_scale": routed_scale} if shared else {}
    op = pallas.jax_op(
        f"pallas::fused_moe_prefill_one_core{'_prequant' * prequant}"
        f"{'_shared' * shared}{'_gate_up' * gate_up}_{_op_counter}",
        functools.partial(body, gate_edge=gate_edge, **gmm_statics, **extra),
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
    the shared expert, as ``fused_moe_gmm``'s output is; or, on a layer
    ``arm_shared_down`` armed, the layer's output (``shared +
    routed_scaling_factor * routed``)."""
    from vllm_torchtpu.layers.adapter.moe_tp_decode import PREQUANT_MOE_ATTR

    experts_start = getattr(layer, "_experts_start", None)
    if experts_start is None:
        # A non-EP layer's GMM branch runs with use_ep False and never reads it,
        # but the op needs a tensor to keep a fixed arity, as fused_moe_gmm does.
        experts_start = torch.zeros((), dtype=torch.int32, device=x.device)
    routed = (
        layer.w13_weight,
        layer.w2_weight,
        layer.w13_weight_scale_inv,
        layer.w2_weight_scale_inv,
        topk_weights,
        topk_ids,
        experts_start,
    )
    shared: _SharedDown | None = getattr(layer, _SHARED_ATTR, None)
    head: tuple = ()
    op_attr = _OP_SHARED_PREQUANT_ATTR
    if shared is not None:
        down = shared.mlp.down_proj
        gate_up_proj = shared.mlp.gate_up_proj
        rows = None if shared.gate_up_slot is None else shared.gate_up_slot.value
        if rows is not None:
            # SHARED_GATE_UP: the op takes the norm's shared fp8 rows itself.
            shared.gate_up_slot.value = None
            head = (*rows, gate_up_proj.weight, gate_up_proj.weight_scale)
            head += (down.weight, down.weight_scale)
            op_attr = _OP_SHARED_GATE_UP_ATTR
        else:
            # The shared expert up to its down projection, as the runner runs
            # it (DeepseekV2MLP.forward); its gate_up_proj takes the norm's fp8
            # rows from its own slot when the norm left them.
            gate_up, _ = gate_up_proj(x)
            head = (shared.mlp.act_fn(gate_up), down.weight, down.weight_scale)
    # TPU_FUSED_ADD_RMSNORM_QUANT_MOE: the norm that produced `x` left this
    # op's own row quantization of it, on the one-core buckets.
    slot = getattr(layer, PREQUANT_MOE_ATTR, None)
    prequant = None if slot is None else slot.value
    if prequant is not None:
        assert slot is not None
        slot.value = None
        op = getattr(quant_method, op_attr if head else _OP_PREQUANT_ATTR)
        return op(x, *prequant, *head, *routed)
    # The norm leaves the shared rows only beside the op's own (one pass).
    assert op_attr != _OP_SHARED_GATE_UP_ATTR
    op = getattr(quant_method, _OP_SHARED_ATTR if head else _OP_ATTR)
    return op(x, *head, *routed)


@dataclasses.dataclass(frozen=True)
class _SharedDown:
    """The shared expert ``arm_shared_down`` took from the runner. A plain
    object, so the routed layer holds the module without registering it as a
    submodule of its own. ``gate_up_slot``: its gate_up_proj's PrequantSlot,
    when the op runs that projection itself (SHARED_GATE_UP)."""

    mlp: Any
    gate_up_slot: Any = None


def shared_down_refusal(runner: Any) -> str | None:
    """None if ``arm_shared_down`` can take ``runner``'s shared expert into its
    one-core op, else the reason."""
    from vllm_torchtpu.layers.adapter.fused_moe_decode import (
        _shared_mlp_is_ungated_silu,
    )

    layer = runner.routed_experts
    if not moe_prefill_one_core_supported(layer.quant_method):
        return "the layer is not armed for the one-core op"
    mlp = getattr(getattr(runner, "_shared_experts", None), "_layer", None)
    if mlp is None:
        return "no shared expert on the runner"
    if not _shared_mlp_is_ungated_silu(mlp):
        return f"shared expert {type(mlp).__name__} is not an ungated SiLU MLP"
    down = mlp.down_proj
    if (
        not is_xla_fp8_projection(down)
        or getattr(down, FP8_PALLAS_N_ATTR, None) is not None
        or getattr(down, PREQUANT_ATTR, None) is not None
    ):
        return "the shared down projection is not a plain per-channel fp8 XLA linear"
    if getattr(down, "tp_size", 1) != 1 and getattr(down, "reduce_results", True):
        # Under TP the op returns this rank's partial of shared + routed, which
        # the runner all-reduces as it does the pair today.
        return "the sharded shared down projection reduces its own output"
    if float(getattr(layer, "routed_scaling_factor", 1.0)) != 1.0:
        return "the routed layer scales its own weights"
    if (
        runner.routed_input_transform is not None
        or runner.routed_output_transform is not None
        or runner.shared_expert_gate is not None
        or getattr(runner.moe_config, "is_sequence_parallel", False)
    ):
        return "the runner transforms, gates or splits the experts' rows"
    if getattr(runner.moe_config, "dp_size", 1) != 1:
        # The runner would gather the op's rows over DP and sum its output back
        # (naive dispatch/combine), counting the shared expert dp_size times.
        return f"data parallel (dp {runner.moe_config.dp_size})"
    scale = float(runner.routed_scaling_factor)
    if float(torch.tensor(scale, dtype=torch.bfloat16)) != scale:
        return f"routed_scaling_factor {scale} is not exact in bf16"
    if getattr(runner.moe_config, "in_dtype", None) == torch.float16:
        return "fp16 activations (the runner scales the shared output instead)"
    topk = layer.moe_config.experts_per_token
    inter, hidden = (int(n) for n in down.weight.shape)
    if not _one_kernel_tail(_ADMISSION_PROBE_TOKENS, topk, hidden, inter):
        return f"combine_shared_down does not take T={_ADMISSION_PROBE_TOKENS}"
    return None


def gate_up_refusal(mlp: Any, quant_method: Any) -> str | None:
    """None if the one-core op can also run ``mlp``'s gate/up projection
    (FUSED_MOE_PREFILL_NVFP4_ONE_CORE_SHARED_GATE_UP), else the reason."""
    from vllm_torchtpu.kernels.experimental.fused_moe_prefill_nvfp4 import (
        shared_gate_up,
    )

    if not envs.FUSED_MOE_PREFILL_NVFP4_ONE_CORE_SHARED_GATE_UP:
        return "FUSED_MOE_PREFILL_NVFP4_ONE_CORE_SHARED_GATE_UP is off"
    if getattr(quant_method, _OP_PREQUANT_ATTR, None) is None:
        return "the op takes no norm rows (TPU_FUSED_ADD_RMSNORM_QUANT_MOE)"
    gate_up = mlp.gate_up_proj
    if getattr(gate_up, PREQUANT_ATTR, None) is None:
        return "the norm leaves no fp8 rows for the shared gate_up_proj"
    # A TP slice is fine: the op runs this rank's gate and up columns.
    if not is_xla_fp8_projection(gate_up):
        return "the shared gate_up_proj is not a plain per-channel fp8 XLA linear"
    hidden, width = (int(n) for n in gate_up.weight.shape)
    if width != 2 * int(mlp.down_proj.weight.shape[0]):
        return f"gate_up width {width} is not twice the down projection's rows"
    return shared_gate_up.unsupported_reason(
        _ADMISSION_PROBE_TOKENS, hidden, width // 2
    )


def _take_shared_expert(runner: Any) -> str | None:
    """Give ``runner``'s shared expert and routed scale to its layer's one-core
    op (``shared_down_refusal`` passed). Returns why the op does not also run
    its gate/up projection, or None when it does."""
    layer = runner.routed_experts
    method = layer.quant_method
    gate_edge, statics = getattr(method, _STATICS_ATTR)
    scale = float(runner.routed_scaling_factor)
    setattr(method, _OP_SHARED_ATTR, _get_op(gate_edge, statics, False, scale))
    if getattr(method, _OP_PREQUANT_ATTR, None) is not None:
        setattr(
            method,
            _OP_SHARED_PREQUANT_ATTR,
            _get_op(gate_edge, statics, True, scale),
        )
    mlp = runner._shared_experts._layer
    gate_up_slot = None
    gate_up_reason = gate_up_refusal(mlp, method)
    if gate_up_reason is None:
        setattr(
            method,
            _OP_SHARED_GATE_UP_ATTR,
            _get_op(gate_edge, statics, True, scale, gate_up=True),
        )
        gate_up_slot = getattr(mlp.gate_up_proj, PREQUANT_ATTR)
    setattr(layer, _SHARED_ATTR, _SharedDown(mlp, gate_up_slot))
    runner._shared_experts = None
    runner._forward_entry = runner._select_forward()
    runner.routed_scaling_factor = 1.0
    return gate_up_reason


def arm_shared_down(model: torch.nn.Module) -> int:
    """FUSED_MOE_PREFILL_NVFP4_ONE_CORE_SHARED_DOWN: hand each one-core layer's
    shared expert to its op (after load and after ``rmsnorm.arm_prequant_moe``,
    which pairs the shared gate_up_proj with its norm). The runner is then told
    it has no shared expert and a routed scale of 1.0, as moe_tp_decode's
    arming does, since the op returns the layer's output. Returns the count."""
    from vllm.model_executor.layers.fused_moe.runner.moe_runner import MoERunner

    armed, refused = 0, collections.Counter()
    gate_up, gate_up_refused = 0, collections.Counter()
    for runner in model.modules():
        if not isinstance(runner, MoERunner):
            continue
        reason = shared_down_refusal(runner)
        if reason is not None:
            refused[reason] += 1
            continue
        reason = _take_shared_expert(runner)
        armed += 1
        if reason is None:
            gate_up += 1
        else:
            gate_up_refused[reason] += 1
    log = logger.info if armed or not refused else logger.warning
    log(
        "one-core MoE prefill: %d layers own their shared expert's down "
        "projection (combine_shared_down at T > %d); refused: %s; %d also its "
        "gate/up projection (shared_gate_up); not: %s",
        armed,
        envs.bucket_gate_edge(envs.FUSED_MOE_PREFILL_NVFP4_ONE_CORE_MIN_TOKENS),
        dict(refused) or "none",
        gate_up,
        dict(gate_up_refused) or "none",
    )
    return armed
