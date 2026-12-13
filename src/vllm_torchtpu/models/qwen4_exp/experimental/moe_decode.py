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
# Provenance: copied from src/vllm_torchtpu/layers/adapter/fused_moe_decode.py at
# 7d62e73201948ae35d23dbb6574ed14d5917784e,
# then #2624 (53e2d0ce8e) and #3219 (e57555be64) applied to the copy.
#   Owned by models/qwen4_exp from this copy on.
"""Serve a MoE layer's decode steps with the fused MoE decode kernel.

Under MoE tensor parallelism vLLM computes the shared expert separately, adds
it to the routed output and all-reduces the sum. Expert parallelism with TP
attention (DP 1) ends the same way, so its layers are served too, each rank
with its own expert range. An eligible layer runs this model's copy of
``fused_moe_decode`` (experimental/kernels/fused_moe_decode) under shard_map
over the mesh for up to ``MAX_TOKENS`` (256) tokens:
shared + routed experts and the all-reduce in one Pallas call per rank.

The model wires two entry points: ``arm_model`` once per loaded model (target
and draft) and ``fused_moe_decode_forward`` at the top of the MoE method's
forward, which returns the armed layer's output or None.

Arming happens once after the model is loaded (``arm_model``), when
the shared expert's linears have their final FP8 per-channel layout. For an
armed layer the runner is told it has no shared expert (the kernel owns it),
and ``MoERunner._fused_output_is_reduced`` reports True (see ``VllmMoERunner``
in ``layers/adapter/custom_ops/moe_runner.py``), so vLLM issues neither the
shared MLP nor any all-reduce. Above the token cap the same exported program
computes what the runner would have with the kernel off: the regular GMM MoE
(``fused_moe_func``, as the GMM custom op calls it), the shared expert and one
all-reduce of their sum. The token count is static there, so the branch costs
nothing at run time; branching in torch instead gives the two sides different
graph inputs, which vLLM's per-bucket specialization of one traced graph
refuses (``compilation.shape_variants``).

Two shared-expert conventions are served, each as vLLM's MoERunner computes it
with the kernel off: a shared expert gated by sigmoid(x . w_g) (Qwen3.5,
``expert_gate``) or an ungated ``DeepseekV2MLP`` (GLM-5.2). A
``runner.routed_scaling_factor`` (GLM-5.2: 2.5) scales the ROUTED output only,
before the shared output is added (``_maybe_apply_routed_scale_to_output``);
the op applies it the same way, and arming sets the runner's factor to 1.0,
since the runner would otherwise scale the op's shared + routed sum. A shared
expert the checkpoint leaves unquantized (Qwen3.8-Flash: BF16, TP slice of 80)
is served in BF16, its slice zero-padded to 128 at arming.

An armed layer takes precedence over the adaptive fused EP kernel
(MOE_FUSED_EP_KERNEL_IMPL=adaptive): the caller runs
``fused_moe_decode_forward`` before any other MoE path. Arming logs, per model,
how many layers it declined and why. It arms only while
``FUSED_MOE_DECODE_KERNEL`` is set (the served reference's switch; the shared
adapter declines these layers), and declines a layer moe_tp_decode armed.


With ``FUSED_MOE_DECODE_KERNEL_PADDING_MASK=1`` the target model's armed
layers also take over the two padded-row masks around them: the decoder
layer's zeroing of the MoE input (``kernel_masks_padding``) and
``zero_routing_weights_for_padding``. The op takes this rank's real-row count
from the TPU_MOE_SKIP_PADDED_TOKENS mask as a third column of its rank operand;
the kernel reads rows from that count on as zero hidden states with zero route
weights, and above the token cap the GMM path masks them in XLA first. In the
ALL sequence layout (DP 1, PCP 1) the count equals the decoder layer's
``query_start_loc[-1]``, so the output is bitwise the masked layer's.

Every rank must arm the same layers: the kernel's collectives start at entry,
and a rank serving a layer with the GMM path leaves its peers waiting. Arming
compares a signature across the EP group and raises on any mismatch.
"""

import functools
import os
from collections.abc import Sequence
from typing import Any, cast

import jax
import jax.numpy as jnp
import torch
from jax.experimental.pallas import tpu as pltpu
from jax.sharding import PartitionSpec
from torch_tpu._internal.pallas import jax_op

import vllm_torchtpu.envs as shared_envs  # experimental-env-read: shared switches
from vllm_torchtpu.distributed.ep_mesh import EP_AXIS_NAME, build_ep_mesh, ep_mesh_index
from vllm_torchtpu.layers.adapter import moe_routing, token_padding
from vllm_torchtpu.layers.adapter.linear_common import _quantized_matmul_jax
from vllm_torchtpu.layers.core.fused_moe_gmm import (
    fused_moe_func,
    quantize_to_native_fp4_kmajor,
    resolve_onehot_permute_threshold,
)
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.utils import synchronize_tensors

from . import envs
from .kernels.fused_moe_decode import fused_moe_decode as _kernel_body
from .kernels.fused_moe_decode import plan_weight_ring, vmem_bytes
from .kernels.fused_moe_decode.kernel import (
    _AR2D_RANKS,
    _MAX_SCOPED_VMEM_BYTES,
    ROUTED_BLOCK,
    ar2d_applies,
    routed_tile_rows,
)
from .ops.router_topk_fast import route_with_fast_topk

logger = init_logger(__name__)

# The op lives on the quant method under a name of this model's own, so the
# shared fused_moe_decode adapter never sees a layer this copy armed.
_OP_ATTR = "_qwen38_fused_moe_decode_op"
# Read by the shared VllmMoERunner._fused_output_is_reduced: an armed layer
# reduces shared + routed itself. Same name as the shared adapter's on purpose.
_RUNNER_ARMED_ATTR = "_fused_moe_decode_armed"
# On an armed runner and its quant method: the op masks the padded rows itself.
_PADDING_MASK_ATTR = "_fused_moe_decode_padding_mask"
# The shared expert's tensors become non-persistent buffers of the routed layer,
# so they stay module state Dynamo traces like any weight (a tensor reached
# through a plain attribute makes traces of the same graph disagree on inputs).
_SHARED_BUFFERS = (
    "_q38_fmd_w1s",
    "_q38_fmd_s1s",
    "_q38_fmd_w2s",
    "_q38_fmd_s2s",
    "_q38_fmd_wg",
)
# One exported program per distinct closure; the mesh never enters a traced
# frame (ops are built at arming time and only looked up in forward).
_OPS: dict[tuple, Any] = {}
# FUSED_MOE_DECODE_KERNEL_PRIME_EARLY: not registered in envs.py, so an unset
# key leaves compile-cache factors unchanged; tpu_compiler keys it only when set.
PRIME_EARLY_ENV = "FUSED_MOE_DECODE_KERNEL_PRIME_EARLY"


def prime_early_enabled() -> bool:
    """FUSED_MOE_DECODE_KERNEL_PRIME_EARLY: unset, "" or "0" off; "1" on; any
    other value raises (fail-closed)."""
    v = os.environ.get(PRIME_EARLY_ENV, "").strip()
    if v in ("", "0"):
        return False
    if v == "1":
        return True
    raise ValueError(f"{PRIME_EARLY_ENV}={v!r}: want unset, 0 or 1")


# FUSED_MOE_DECODE_KERNEL_AR2D_CHECK: not registered in envs.py; tpu_compiler
# keys it only when it is on, so the default leaves every compile key unchanged.
AR2D_CHECK_ENV = "FUSED_MOE_DECODE_KERNEL_AR2D_CHECK"


def ar2d_check_enabled() -> bool:
    """FUSED_MOE_DECODE_KERNEL_AR2D_CHECK: at arming, check that AR2D's partners
    (mesh indices me ^ 1, me ^ 2, me ^ 4) are each device's chip mate and its
    chip's two direct ICI neighbours, and arm without AR2D when they are not.
    Unset, "" or "0" off; "1" on; anything else raises."""
    return envs.env_strict_bool(AR2D_CHECK_ENV)()


# VLLM_TPU_FP4_DECODE_EXPERTS=1 requantizes the target model's armed experts
# at arming from FP8 to FP4 e2m1 (per-output-channel f32 scales = absmax / 6).
# The kernel streams fp4 weights at half the bytes and widens to e4m3 at the
# MXU feed (W4A8); above the token cap the GMM path widens to e4m3.
FP4_ENGAGED = "Fused MoE decode FP4_DECODE_EXPERTS engaged"
_FP4_OPS: dict[tuple, Any] = {}


def fp4_experts_requested() -> bool:
    """VLLM_TPU_FP4_DECODE_EXPERTS (default off; registered in envs.py)."""
    return bool(
        shared_envs.VLLM_TPU_FP4_DECODE_EXPERTS  # experimental-env-read: shared switch
    )


# Token cap of the kernel path (served 256); larger steps run the GMM MoE.
MAX_TOKENS = 256
# Minimum token count for non-pipelined routed-row compaction.
_COMPACT_MIN_TOKENS = 256
# Per rank [[mesh index, first global expert]]: the kernel addresses peers by
# mesh index, and the expert range follows vLLM's EP placement, which is not
# tied to mesh order.
_RANK_BUFFER: Any = None
_RANK_BUFFER_START = 0
_RANK_BUFFER_INDEX: int | None = None


def is_armed(quant_method: Any) -> bool:
    return getattr(quant_method, _OP_ATTR, None) is not None


# VLLM_TPU_HXS_LEAN_DRAFT: set on the quant method of an armed draft layer.
_LEAN_DRAFT_ATTR = "_q38_hxs_lean_draft"


def zero_rows_routing(x: torch.Tensor, topk_weights: torch.Tensor) -> torch.Tensor:
    """Top-k weights of all-zero input rows set to 0.

    The drafter zeroes its pad rows before the MoE, so experts reached only by
    pad rows leave the kernel's active set (no weight DMA, no matmul). A live
    row keeps its weights and the kernel visits the remaining experts in the
    same order, so its output is unchanged (an expert dropped here added +0.0
    to it). Pad rows get the shared expert only; their outputs are unused.
    """
    keep = (x != 0).any(dim=-1, keepdim=True)
    return torch.where(keep, topk_weights, torch.zeros_like(topk_weights))


def mark_lean_draft(draft: torch.nn.Module) -> int:
    """Mark the draft's armed MoE layers for `zero_rows_routing`; returns how
    many (read at trace time by `fused_moe_decode_forward`)."""
    from . import hxsmall

    marked: set[int] = set()
    for module in draft.modules():
        method = getattr(module, "quant_method", None)
        if method is not None and is_armed(method) and id(method) not in marked:
            setattr(method, _LEAN_DRAFT_ATTR, True)
            marked.add(id(method))
    if marked:
        hxsmall.engage(
            "VLLM_TPU_HXS_LEAN_DRAFT",
            f"draft MoE: {len(marked)} armed layer(s) route all-zero (pad) rows "
            "nowhere",
        )
    return len(marked)


def fused_moe_decode_masks_padding(quant_method: Any) -> bool:
    """Whether the armed op zeroes padded rows' route weights itself
    (FUSED_MOE_DECODE_KERNEL_PADDING_MASK)."""
    return getattr(quant_method, _PADDING_MASK_ATTR, False)


def kernel_masks_padding(moe_block: Any) -> bool:
    """Whether the MoE block's runner (its `experts`, as vLLM's MoE blocks name
    the MoERunner) is armed with FUSED_MOE_DECODE_KERNEL_PADDING_MASK, so the
    caller may pass padded rows unmasked. The runner is then the block's only
    consumer of its input: arming requires the runner to own the shared expert."""
    return getattr(getattr(moe_block, "experts", None), _PADDING_MASK_ATTR, False)


def _gmm_layer(
    x,
    w1,
    w2,
    w1_scale,
    w2_scale,
    shared_w1,
    shared_w1_scale,
    shared_w2,
    shared_w2_scale,
    shared_gate_weight,
    tw,
    ti,
    start,
    *,
    topk,
    shared_gated,
    routed_scale,
):
    """Above the cap: the layer as the runner computes it with the kernel off,
    shared expert + routed GMM MoE (scaled by routed_scale), all-reduced. Per
    rank, inside shard_map."""
    routed = fused_moe_func(
        x,
        w1,
        w2,
        w1_scale,
        w2_scale,
        None,
        None,
        tw,
        ti,
        jnp.zeros((), jnp.int32) if start is None else start,
        topk=topk,
        activation="silu",
        use_ep=start is not None,
        use_sparse_core=True,
        onehot_moe_permute_threshold=resolve_onehot_permute_threshold(),
        rhs_quant_dtype=None,
        skip_padded_tokens=True,
    )
    if routed_scale != 1.0:
        routed = routed * routed_scale
    # Qwen2MoeMLP.forward: FP8 (or, unquantized in the checkpoint, BF16)
    # gate_up / down linears, SiluAndMul, and the sigmoid of the replicated
    # expert_gate linear (DeepseekV2MLP: no gate).
    i_s = shared_w2.shape[0]
    if shared_w1.dtype == jnp.bfloat16:
        gate_up = jnp.dot(x, shared_w1)
        shared = jnp.dot(
            (jax.nn.silu(gate_up[:, :i_s]) * gate_up[:, i_s:]).astype(x.dtype),
            shared_w2,
        )
    else:
        gate_up = _quantized_matmul_jax(x, shared_w1, shared_w1_scale.reshape(-1))
        shared = _quantized_matmul_jax(
            jax.nn.silu(gate_up[:, :i_s]) * gate_up[:, i_s:],
            shared_w2,
            shared_w2_scale.reshape(-1),
        )
    if shared_gated:
        shared = (
            jax.nn.sigmoid(
                jnp.dot(x, shared_gate_weight.reshape(-1, 1).astype(x.dtype))
            )
            * shared
        )
    return jax.lax.psum(shared + routed, EP_AXIS_NAME)


_FAST_STEP_COMPACT_MAX_TOKENS = 128


def _fast_step_compact_rows(experts: int) -> int | None:
    """Smallest pipelined ``compact_rows`` in ``(8, 16)`` satisfying the
    kernel's ``experts <= 128 and (experts * R) % 128 == 0`` tile invariant."""
    if experts <= 0 or experts > 128:
        return None
    for r in (8, 16):
        if (experts * r) % 128 == 0:
            return r
    return None


def _layer(
    rank,
    x,
    w1,
    w2,
    w1_scale,
    w2_scale,
    shared_w1,
    shared_w1_scale,
    shared_w2,
    shared_w2_scale,
    shared_gate_weight,
    tw,
    ti,
    *,
    n_ranks,
    topk,
    expert_parallel,
    max_tokens,
    shared_gated=True,
    routed_scale=1.0,
    fold="off",
    routed_min=0,
    routed_pipeline=False,
    ar2d_min=0,
    exact_width=False,
    padding_mask=False,
    compact_rows=0,
    compact_pipe_min=0,
    compact_pipe_rows=32,
    compact_small_rows=0,
    prime_early=False,
    ar_h8=None,
    ring_buffers=0,
    fast_block_table=False,
    routed_tile_override=0,
    fp8_packed_gather=False,
    fp8_packed_scales=False,
    compact_prequant=False,
    mtp_fast_step=False,
    row53_fast=False,
):
    """Per-rank body of the op: the kernel up to `max_tokens`, GMM MoE above.
    An ungated layer still passes its placeholder shared_gate_weight operand
    (fixed op arity); shared_gated=False ignores it. With fold, kernel calls of
    at least routed_min padded rows (0: none) run the kernel's routed mode;
    otherwise compact_pipe_min / compact_rows enable routed-row compaction.
    padding_mask (needs fold): rank is [1, 3], rank[0, 2] the real-row count;
    rows from it on are computed as zero hidden states with zero route weights.
    ar_h8 (MFC-AR, VLLM_TPU_MOE_DECODE_AR_H8_MIN_ROWS; None = off) is
    moe_ar_h8.config(): kernel buckets it engages emit the kernel's partial
    (partial_sum; AR2D off there) and H8 or an XLA psum
    (VLLM_TPU_MOE_DECODE_AR_REDUCE) reduces it in the same program; other
    buckets are unchanged."""
    start = rank[0, 1] if expert_parallel else None
    if x.shape[0] > max_tokens:
        if padding_mask:
            # The decoder layer's mask and zero_routing_weights_for_padding.
            keep = (jnp.arange(x.shape[0]) < rank[0, 2])[:, None]
            x = jnp.where(keep, x, jnp.zeros_like(x))
            tw = jnp.where(keep, tw, jnp.zeros_like(tw))
        if w1.dtype == jnp.float4_e2m1fn:
            # GMM path runs the fp4 values widened to e4m3 (exact) with same scales.
            w1, w2 = w1.astype(jnp.float8_e4m3fn), w2.astype(jnp.float8_e4m3fn)
        return _gmm_layer(
            x,
            w1,
            w2,
            w1_scale,
            w2_scale,
            shared_w1,
            shared_w1_scale,
            shared_w2,
            shared_w2_scale,
            shared_gate_weight,
            tw,
            ti,
            start,
            topk=topk,
            shared_gated=shared_gated,
            routed_scale=routed_scale,
        )
    # Trace-time, once per token bucket: the evidence that the kernel serves
    # this shape, and in which mode (the kernel's name carries it too).
    ib, nb = plan_weight_ring(
        x.shape[0] + (-x.shape[0]) % 16,
        x.shape[1],
        w2.shape[1],
        shared_w2.shape[0],
        w2.shape[0],
        n_ranks,
        w1.dtype,
    )
    m = x.shape[0] + (-x.shape[0]) % 16
    tile_rows = routed_tile_override or routed_tile_rows(m)
    routed = (
        (
            (ROUTED_BLOCK, tile_rows, "vmem", True, True)
            if routed_pipeline
            else (ROUTED_BLOCK, tile_rows)
        )
        if fold != "off" and ib is None and 0 < routed_min <= m
        else None
    )
    compact = None
    pipe = False
    auto_compact = False
    if routed is None and compact_small_rows and x.shape[0] <= compact_small_rows:
        if fold != "off" and ib is None:
            compact, pipe = compact_small_rows, True
        else:
            logger.info(
                "Fused MoE decode compact_small_rows=%d not applied at %d tokens "
                "(needs folded whole-expert mode: fold=%s, ib=%s)",
                compact_small_rows,
                x.shape[0],
                fold,
                ib,
            )
    elif routed is None and compact_pipe_min and x.shape[0] >= compact_pipe_min:
        if fold != "off" and ib is None:
            compact, pipe = compact_pipe_rows, True
        else:
            logger.info(
                "Fused MoE decode compact_pipe rows=%d not applied at %d tokens "
                "(needs folded whole-expert mode: fold=%s, ib=%s)",
                compact_pipe_rows,
                x.shape[0],
                fold,
                ib,
            )
    elif routed is None and compact_rows and x.shape[0] >= _COMPACT_MIN_TOKENS:
        if fold != "off" and ib is None:
            compact = compact_rows
        else:
            logger.info(
                "Fused MoE decode compact_rows=%d not applied at %d tokens "
                "(needs folded whole-expert mode: fold=%s, ib=%s)",
                compact_rows,
                x.shape[0],
                fold,
                ib,
            )
    elif (
        routed is None
        and mtp_fast_step
        and x.shape[0] <= _FAST_STEP_COMPACT_MAX_TOKENS
        and fold != "off"
        and ib is None
    ):
        auto_r = _fast_step_compact_rows(int(w2.shape[0]))
        if auto_r is not None:
            compact, pipe, auto_compact = auto_r, True, True
    ar2d = ar2d_applies(m, x.shape[1], n_ranks, ar2d_min, whole_experts=ib is None)
    pe = {"prime_early": True} if prime_early else {}
    ps = False
    if ar_h8 is not None:
        from .collectives import moe_ar_h8

        ps = moe_ar_h8.engaged(x.shape[0], x.shape[1], x.dtype, ar_h8)
    if ps:
        # MFC-AR: the kernel call runs no exchange; the reduce follows it.
        ar2d = False
        pe["partial_sum"] = True
        logger.info(
            "q38 MFC-AR engaged for %d tokens: fused MoE decode emits its partial "
            "(partial_sum, no in-kernel all-reduce); %s reduces it (wire %s, %s=%d)",
            x.shape[0],
            "XLA psum" if ar_h8[1] == "xla" else "H8",
            ar_h8[1],
            "VLLM_TPU_MOE_DECODE_AR_H8_MIN_ROWS",
            ar_h8[0],
        )
    if prime_early:
        logger.info("Fused MoE decode PRIME-EARLY engaged for %d tokens", x.shape[0])
    if ring_buffers:
        pe["max_buffers"] = ring_buffers
        ib, nb = plan_weight_ring(
            m,
            x.shape[1],
            w2.shape[1],
            shared_w2.shape[0],
            w2.shape[0],
            n_ranks,
            w1.dtype,
            max_buffers=ring_buffers,
            partial_sum=ps,
            ar2d=ar2d,
            exact_width=exact_width,
            routed=routed,
            compact_rows=compact,
            compact_pipe=pipe,
            fold=fold != "off",
            shared_dtype=shared_w1.dtype,
            pad=bool((-x.shape[0]) % 16),
            fp8_packed_gather=fp8_packed_gather,
            fp8_packed_scales=fp8_packed_scales,
            compact_prequant=compact_prequant,
            row53_fast=row53_fast,
        )
        if auto_compact and ib is not None:
            compact, pipe = None, False
            ib, nb = plan_weight_ring(
                m,
                x.shape[1],
                w2.shape[1],
                shared_w2.shape[0],
                w2.shape[0],
                n_ranks,
                w1.dtype,
                max_buffers=ring_buffers,
                partial_sum=ps,
                ar2d=ar2d,
                exact_width=exact_width,
                routed=routed,
                compact_rows=None,
                compact_pipe=False,
                fold=fold != "off",
                shared_dtype=shared_w1.dtype,
                pad=bool((-x.shape[0]) % 16),
                fp8_packed_gather=fp8_packed_gather,
                fp8_packed_scales=fp8_packed_scales,
                compact_prequant=compact_prequant,
                row53_fast=row53_fast,
            )
    if fast_block_table and routed is not None:
        pe["fast_block_table"] = True
    if fp8_packed_gather and routed is not None:
        pe["fp8_packed_gather"] = True
    if fp8_packed_scales and routed is not None:
        pe["fp8_packed_scales"] = True
    if compact_prequant and pipe:
        pe["compact_prequant"] = True
    if row53_fast:
        pe["row53_fast"] = True
    if routed is not None:
        pipe_sfx = " pipelined" if len(routed) > 4 and routed[4] else ""
        pack_sfx = " fp8_packed" if fp8_packed_gather else ""
        pscl_sfx = (
            " fp8_pscl" if (fp8_packed_gather and fp8_packed_scales) else ""
        )
        mode_desc = (
            f"routed block {routed[0]} tile {routed[1]}{pipe_sfx}{pack_sfx}{pscl_sfx}"
        )
    elif compact:
        cpq_sfx = " prequant" if (pipe and compact_prequant) else ""
        mode_desc = (
            f"compact_rows {compact} pipelined{cpq_sfx}"
            if pipe
            else f"compact_rows {compact}"
        )
    else:
        mode_desc = "dense"
    logger.info(
        "Fused MoE decode kernel traced for %d tokens (%s, ring %d, %s, %s)",
        x.shape[0],
        "whole experts" if ib is None else f"blocked ib={ib}",
        nb,
        mode_desc,
        "partial exit (MFC-AR)"
        if ps
        else ("AR2D exchange" if ar2d else "all-to-all exchange"),
    )
    if fold != "off":
        # Operands as stored: per-call reshapes are XLA ops of their own.
        out = _kernel_body(
            rank,
            x,
            w1,
            w2,
            w1_scale,
            w2_scale,
            shared_w1,
            shared_w1_scale,
            shared_w2,
            shared_w2_scale,
            shared_gate_weight if shared_gated else None,
            tw,
            ti,
            n_ranks=n_ranks,
            expert_start="rank" if expert_parallel else None,
            routed_scale=routed_scale,
            fold=True,
            gate_in_kernel=fold == "kernel",
            routed=routed,
            ar2d_min_tokens=ar2d_min,
            exact_width=exact_width,
            valid_rows=padding_mask,
            **({"compact_rows": compact} if compact else {}),
            **({"compact_pipe": True} if pipe else {}),
            **pe,
        )
        return _mfcar_reduce(out, ar_h8) if ps else out
    assert not padding_mask, "padding_mask needs fold"
    out = _kernel_body(
        rank,
        x,
        w1,
        w2,
        w1_scale,
        w2_scale,
        shared_w1,
        shared_w1_scale,
        shared_w2,
        shared_w2_scale,
        shared_gate_weight if shared_gated else None,
        tw,
        ti,
        n_ranks=n_ranks,
        expert_start="rank" if expert_parallel else None,
        routed_scale=routed_scale,
        ar2d_min_tokens=ar2d_min,
        exact_width=exact_width,
        **pe,
    )
    return _mfcar_reduce(out, ar_h8) if ps else out


def _mfcar_reduce(out, ar_h8):
    """MFC-AR: this rank's all-reduce of the kernel's [tokens, H] bf16
    partial (H8 or XLA psum per ar_h8), over the EP axis."""
    from .collectives import moe_ar_h8

    return moe_ar_h8.reduce_partial(out, axis=EP_AXIS_NAME, cfg=ar_h8)


def _build_op(
    mesh,
    n_ranks: int,
    topk: int,
    expert_parallel: bool,
    max_tokens: int,
    shared_gated: bool = True,
    routed_scale: float = 1.0,
    padding_mask: bool = False,
    fp4: bool = False,
    ar_h8: tuple | None = None,
    ar2d: bool = True,
):
    """The op for one closure. ``ar_h8`` (MFC-AR) is _mfcar_config(mesh),
    computed once at arming; None (the default, flag unset) leaves the key and
    the closure exactly as without MFC-AR. ``ar2d`` False (_ar2d_allowed
    declined it) takes the all-to-all exchange at every row count."""
    fold = envs.FUSED_MOE_DECODE_KERNEL_FOLD
    routed_min = envs.FUSED_MOE_DECODE_KERNEL_ROUTED_MIN_TOKENS
    routed_pipeline = bool(envs.FUSED_MOE_DECODE_KERNEL_ROUTED_PIPELINE)
    ar2d_min = envs.FUSED_MOE_DECODE_KERNEL_AR2D_MIN_TOKENS if ar2d else 0
    exact_width = envs.FUSED_MOE_DECODE_EXACT_WIDTH
    compact_rows = envs.FUSED_MOE_DECODE_COMPACT_ROWS
    pipe_min = envs.FUSED_MOE_DECODE_COMPACT_PIPE
    pipe_rows = envs.FUSED_MOE_DECODE_COMPACT_PIPE_ROWS
    small_rows = envs.FUSED_MOE_DECODE_COMPACT_SMALL_ROWS
    prime_early = prime_early_enabled()
    ring_buffers = envs.FUSED_MOE_DECODE_WEIGHT_RING_BUFFERS
    fast_block_table = bool(envs.FUSED_MOE_DECODE_FAST_BLOCK_TABLE)
    routed_tile_override = envs.FUSED_MOE_DECODE_ROUTED_TILE_ROWS
    fp8_packed_gather = bool(envs.FUSED_MOE_DECODE_FP8_PACKED_GATHER)
    fp8_packed_scales = bool(envs.FUSED_MOE_DECODE_FP8_PACKED_SCALES)
    compact_prequant = bool(envs.FUSED_MOE_DECODE_COMPACT_PREQUANT)
    ring10_fit = bool(envs.FUSED_MOE_DECODE_RING10_FIT)
    mtp_fast_step = bool(envs.VLLM_TPU_MTP_FAST_STEP)
    row53_fast = bool(envs.VLLM_TPU_C128_ROW53_FAST)
    if compact_rows < 0 or compact_rows % 16:
        raise ValueError(
            "FUSED_MOE_DECODE_COMPACT_ROWS must be 0 or a positive multiple of "
            f"16, got {compact_rows}"
        )
    if pipe_min and (pipe_rows <= 0 or pipe_rows % 16):
        raise ValueError(
            "FUSED_MOE_DECODE_COMPACT_PIPE_ROWS must be a positive multiple of 16 "
            f"when FUSED_MOE_DECODE_COMPACT_PIPE is set, got {pipe_rows}"
        )
    if small_rows and (small_rows <= 0 or small_rows % 8):
        raise ValueError(
            "FUSED_MOE_DECODE_COMPACT_SMALL_ROWS must be 0 or a positive multiple "
            f"of 8, got {small_rows}"
        )
    if routed_tile_override and (
        routed_tile_override < 32 or routed_tile_override % 32
    ):
        raise ValueError(
            "FUSED_MOE_DECODE_ROUTED_TILE_ROWS must be 0 or a multiple of 32 "
            f"(>= 32), got {routed_tile_override}"
        )
    key: tuple[Any, ...] = (
        id(mesh),
        n_ranks,
        topk,
        expert_parallel,
        max_tokens,
        shared_gated,
        routed_scale,
        fold,
        routed_min,
        ar2d_min,
        exact_width,
        padding_mask,
        fp4,
    )
    if compact_rows:
        key = key + (("compact_rows", compact_rows),)
    if pipe_min:
        key = key + (("compact_pipe", pipe_min, pipe_rows),)
    if small_rows:
        key = key + (("compact_small_rows", small_rows),)
    if prime_early:
        key = key + (("prime_early",),)
    if routed_pipeline:
        key = key + (("routed_pipeline",),)
    if ring_buffers:
        key = key + (("weight_ring_buffers", ring_buffers),)
    if fast_block_table:
        key = key + (("fast_block_table",),)
    if routed_tile_override:
        key = key + (("routed_tile_rows", routed_tile_override),)
    if ar_h8 is not None:
        key = key + (("q38_mfcar",) + ar_h8,)
    if fp8_packed_gather:
        key = key + (("fp8_packed_gather",),)
    if fp8_packed_scales:
        key = key + (("fp8_packed_scales",),)
    if compact_prequant:
        key = key + (("compact_prequant",),)
    if ring10_fit:
        key = key + (("ring10_fit",),)
    if mtp_fast_step:
        key = key + (("mtp_fast_step",),)
    if row53_fast:
        key = key + (("row53_fast",),)
    op = _OPS.get(key)
    if op is not None:
        return op
    spec = PartitionSpec(EP_AXIS_NAME)
    local = functools.partial(
        _layer,
        n_ranks=n_ranks,
        topk=topk,
        expert_parallel=expert_parallel,
        max_tokens=max_tokens,
        shared_gated=shared_gated,
        routed_scale=routed_scale,
        fold=fold,
        routed_min=routed_min,
        **({"routed_pipeline": True} if routed_pipeline else {}),
        ar2d_min=ar2d_min,
        exact_width=exact_width,
        padding_mask=padding_mask,
        **({"compact_rows": compact_rows} if compact_rows else {}),
        **(
            {"compact_pipe_min": pipe_min, "compact_pipe_rows": pipe_rows}
            if pipe_min
            else {}
        ),
        **({"compact_small_rows": small_rows} if small_rows else {}),
        **({"prime_early": True} if prime_early else {}),
        **({"ring_buffers": ring_buffers} if ring_buffers else {}),
        **({"fast_block_table": True} if fast_block_table else {}),
        **(
            {"routed_tile_override": routed_tile_override}
            if routed_tile_override
            else {}
        ),
        **({} if ar_h8 is None else {"ar_h8": ar_h8}),
        **({"fp8_packed_gather": True} if fp8_packed_gather else {}),
        **({"fp8_packed_scales": True} if fp8_packed_scales else {}),
        **({"compact_prequant": True} if compact_prequant else {}),
        **({"mtp_fast_step": True} if mtp_fast_step else {}),
        **({"row53_fast": True} if row53_fast else {}),
    )
    if prime_early:
        logger.info(
            "Fused MoE decode PRIME-EARLY ARMED: %s=1 "
            "(weight ring primed before the prologue)",
            PRIME_EARLY_ENV,
        )

    # torch_tpu infers static arguments from annotations: every operand is a
    # jax.Array. Per-rank operands are sharded on axis 0; the gate is replicated.
    def fn(
        x: jax.Array,
        w1: jax.Array,
        w2: jax.Array,
        w1_scale: jax.Array,
        w2_scale: jax.Array,
        shared_w1: jax.Array,
        shared_w1_scale: jax.Array,
        shared_w2: jax.Array,
        shared_w2_scale: jax.Array,
        shared_gate_weight: jax.Array,
        tw: jax.Array,
        ti: jax.Array,
        rank: jax.Array,
    ) -> jax.Array:
        body = jax.shard_map(
            lambda *a: local(a[-1], *a[:-1]),
            mesh=mesh,
            in_specs=(spec,) * 9 + (PartitionSpec(), spec, spec, spec),
            out_specs=spec,
            check_vma=False,
        )
        return body(
            x,
            w1,
            w2,
            w1_scale,
            w2_scale,
            shared_w1,
            shared_w1_scale,
            shared_w2,
            shared_w2_scale,
            shared_gate_weight,
            tw,
            ti.astype(jnp.int32),
            rank,
        )

    name = "pallas::qwen4_exp_fused_moe_decode"
    if _OPS:
        name = f"pallas::qwen4_exp_fused_moe_decode_{len(_OPS)}"
    # torch_tpu types the partition specs as tuples of axis names, but takes
    # (and fused_moe_ep passes) jax PartitionSpecs.
    # pyrefly: ignore[no-matching-overload]
    op = jax_op(
        name,
        fn,
        mesh=mesh,
        input_partition_specs=(spec,) * 9 + (PartitionSpec(), spec, spec, spec),
        output_partition_specs=spec,
    )

    def _fake(x, *_args, **_kwargs):
        return torch.empty_like(x)

    op.register_fake(_fake)
    _OPS[key] = op
    return op


def _mfcar_config(mesh) -> tuple | None:
    """MFC-AR's static config for this EP mesh (moe_ar_h8.config: N, wire,
    H8 pairs, H8 row cap), or None when VLLM_TPU_MOE_DECODE_AR_H8_MIN_ROWS is
    unset or 0 (then nothing is imported). Raises when it is set but cannot
    apply (reducer h8 without VLLM_TPU_DECODE_TP_AR)."""
    if not envs.VLLM_TPU_MOE_DECODE_AR_H8_MIN_ROWS:
        return None
    from .collectives import moe_ar_h8

    return (
        moe_ar_h8.config(_mesh_device_ids(mesh))
        if moe_ar_h8.reducer() == "h8"
        else moe_ar_h8.config(())
    )


def _mesh_device_ids(mesh) -> tuple[int, ...]:
    """MFC-AR: the EP mesh's TPU device ids in mesh order (H8's chip pairs),
    from the mesh's devices, or, for devices without an id, as the decode
    all-reduce op takes them (ep_device_ids in _ep_mesh_order)."""
    seen = tuple(getattr(d, "id", None) for d in mesh.devices.flat)
    if all(i is not None for i in seen):
        return tuple(int(i) for i in seen)
    from vllm_torchtpu.distributed.ep_mesh import _ep_mesh_order, ep_device_ids

    unordered = ep_device_ids()
    if unordered is None:
        raise RuntimeError(
            "VLLM_TPU_MOE_DECODE_AR_H8_MIN_ROWS set but EP is off (no EP device ids)"
        )
    return tuple(int(unordered[e]) for e in _ep_mesh_order(unordered))


def ar2d_partners(device_ids: Sequence[int]) -> tuple[tuple[int, int, int], ...]:
    """AR2D's partner device ids (mate, x, y) at each EP mesh index."""
    # kernel._ar2d_exchange pairs mesh index ``me`` with ``me ^ 1``, ``me ^ 2``
    # and ``me ^ 4``; ``device_ids`` are the global TPU device ids in mesh
    # order.
    ids = tuple(int(d) for d in device_ids)
    return tuple((ids[me ^ 1], ids[me ^ 2], ids[me ^ 4]) for me in range(len(ids)))


def ar2d_partner_problem(device_ids: Sequence[int]) -> str | None:
    """Why AR2D's partners are not the chip mate and two ICI neighbours, or
    None when they are."""
    # Device ``d`` is core ``d % 2`` of chip ``d // 2``. Chip ``c`` of the
    # 2x2x1 tray sits at ``(c & 1, c >> 1)``: its direct neighbours are
    # ``c ^ 1`` and ``c ^ 2``, and ``c ^ 3`` is the diagonal. The mesh-index
    # partners match that only while the EP mesh is in device-id order.
    ids = tuple(int(d) for d in device_ids)
    if len(ids) != _AR2D_RANKS or len(set(ids)) != len(ids):
        return f"EP mesh device ids {ids} are not {_AR2D_RANKS} distinct devices"
    if sorted(d // 2 for d in ids) != sorted(c for c in range(4) for _ in range(2)):
        return f"EP mesh device ids {ids} are not 4 chips x 2 cores"
    for me, (mate, x, y) in enumerate(ar2d_partners(ids)):
        chip = ids[me] // 2
        if mate // 2 != chip:
            return (
                f"mesh {me} (device {ids[me]}): mate device {mate} is on chip "
                f"{mate // 2}, not {chip}"
            )
        if {x // 2 ^ chip, y // 2 ^ chip} != {1, 2}:
            return (
                f"mesh {me} (device {ids[me]}, chip {chip}): x/y partners devices "
                f"{x}, {y} on chips {x // 2}, {y // 2}, not the direct neighbours "
                f"{chip ^ 1}, {chip ^ 2}"
            )
    return None


def _ep_mesh_device_ids() -> tuple[int, ...] | None:
    """The EP mesh's global device ids in mesh order, or None when EP is off."""
    from vllm_torchtpu.distributed.ep_mesh import ep_device_ids, ep_rank_order

    # Both gather over the EP group: every rank arms in the same order.
    device_ids, order = ep_device_ids(), ep_rank_order()
    if device_ids is None or order is None:
        return None
    return tuple(int(device_ids[e]) for e in order)


def _ar2d_allowed(n_ranks: int, what: str) -> bool:
    """Whether the layers may take AR2D, from its partners' placement
    (FUSED_MOE_DECODE_KERNEL_AR2D_CHECK; always True when the check is off)."""
    if (
        not ar2d_check_enabled()
        or envs.FUSED_MOE_DECODE_KERNEL_AR2D_MIN_TOKENS <= 0
        or n_ranks != _AR2D_RANKS
    ):
        return True
    device_ids = _ep_mesh_device_ids()
    if device_ids is None:
        problem, partners = "no EP group device ids", None
    else:
        problem, partners = ar2d_partner_problem(device_ids), ar2d_partners(device_ids)
    if problem is not None:
        logger.warning(
            "Fused MoE decode kernel: AR2D declined for the %s (all-to-all "
            "exchange instead): %s; mesh device ids %s, partners (mate, x, y) by "
            "mesh index %s",
            what,
            problem,
            device_ids,
            partners,
        )
        return False
    logger.info(
        "Fused MoE decode kernel: AR2D partners of the %s checked: mesh device "
        "ids %s, partners (mate, x, y) by mesh index %s",
        what,
        device_ids,
        partners,
    )
    return True


def _shared_mlp_is_ungated_silu(mlp) -> bool:
    """A shared expert with no gate of its own: gate_up -> SiluAndMul -> down
    (vLLM's DeepseekV2MLP, GLM-5.2's shared expert), nothing else in forward."""
    from vllm.model_executor.layers.activation import SiluAndMul

    return (
        type(mlp).__name__ == "DeepseekV2MLP"
        and isinstance(getattr(mlp, "act_fn", None), SiluAndMul)
        and getattr(mlp, "expert_gate", None) is None
    )


def pad_shared_intermediate(
    w1: torch.Tensor, w2: torch.Tensor, i_pad: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Zero-pad a shared-expert slice's intermediate size to i_pad: w1 [h, 2 i_s]
    (gate | up) to [h, 2 i_pad] (gate | 0 | up | 0), w2 [i_s, h] to [i_pad, h].
    Exact: a padded column has gate = up = 0, so SiLU(0) * 0 = 0 meets a zero
    row of w2. The kernel slices gate and up at lane-aligned offsets only
    (Qwen3.8-Flash at TP8: i_s = 640 / 8 = 80, padded to 128)."""
    h, two_i_s = w1.shape
    i_s = two_i_s // 2
    if i_pad == i_s:
        return w1, w2
    pad1 = w1.new_zeros((h, i_pad - i_s))
    w1 = torch.cat([w1[:, :i_s], pad1, w1[:, i_s:], pad1], dim=1).contiguous()
    w2 = torch.cat([w2, w2.new_zeros((i_pad - i_s, w2.shape[1]))], dim=0)
    return w1, w2.contiguous()


def _is_flipped_bf16_linear(linear) -> bool:
    """An unquantized linear stored K-major ([in, out]) by
    VllmUnquantizedLinearMethod: BF16 weight, no scale, no bias."""
    from vllm_torchtpu.layers.adapter.linear_common import WEIGHT_FLIPPED_ATTR

    weight = getattr(linear, "weight", None)
    return (
        weight is not None
        and weight.dtype == torch.bfloat16
        and weight.dim() == 2
        and getattr(linear, WEIGHT_FLIPPED_ATTR, False)
        and getattr(linear, "weight_scale", None) is None
        and getattr(linear, "weight_scale_inv", None) is None
        and getattr(linear, "bias", None) is None
    )


def _shared_slice(runner, why: list | None = None) -> tuple | None:
    """This rank's shared-expert tensors in the kernel's layout, or None (with
    the reason appended to `why`). The last entry, the gate weight, is None for
    an ungated shared expert.

    Two storage layouts: FP8 per-channel (K-major weight, 1-D scale), handed
    over as stored; or BF16 (unquantized in the checkpoint, Qwen3.8-Flash),
    copied with its intermediate zero-padded to a multiple of 128 and unit
    scales the kernel ignores."""
    why = [] if why is None else why
    shared = getattr(runner, "_shared_experts", None)
    mlp = getattr(shared, "_layer", None)
    if mlp is None:
        why.append("no shared expert module")
        return None
    gate_up = getattr(mlp, "gate_up_proj", None)
    down = getattr(mlp, "down_proj", None)
    gate = getattr(mlp, "expert_gate", None)
    if gate_up is None or down is None:
        why.append(f"shared expert {type(mlp).__name__} has no gate_up/down_proj")
        return None
    if gate is None and not _shared_mlp_is_ungated_silu(mlp):
        why.append(f"ungated shared expert {type(mlp).__name__} not DeepseekV2MLP")
        return None
    shared_gate_weight = None if gate is None else getattr(gate, "weight", None)
    if gate is not None and (
        shared_gate_weight is None
        or getattr(gate, "bias", None) is not None
        or shared_gate_weight.dim() != 2
        or 1 not in tuple(shared_gate_weight.shape)
    ):
        why.append(
            "shared expert gate not a bias-free [1, h] / [h, 1] linear: "
            f"{None if shared_gate_weight is None else tuple(shared_gate_weight.shape)}"
        )
        return None
    if _is_flipped_bf16_linear(gate_up) and _is_flipped_bf16_linear(down):
        w1, w2 = gate_up.weight.data, down.weight.data
        i_s = w2.shape[0]
        if tuple(w1.shape) != (w2.shape[1], 2 * i_s):
            why.append(f"BF16 shared expert shapes {tuple(w1.shape)} {tuple(w2.shape)}")
            return None
        w1, w2 = pad_shared_intermediate(w1, w2, -(-i_s // 128) * 128)
        return (
            w1,
            torch.ones(w1.shape[1], dtype=torch.float32, device=w1.device),
            w2,
            torch.ones(w2.shape[1], dtype=torch.float32, device=w1.device),
            None if shared_gate_weight is None else shared_gate_weight.data,
        )
    shared_w1, shared_w1_scale = (
        getattr(gate_up, "weight", None),
        getattr(gate_up, "weight_scale", None),
    )
    shared_w2, shared_w2_scale = (
        getattr(down, "weight", None),
        getattr(down, "weight_scale", None),
    )
    if (
        shared_w1 is None
        or shared_w1_scale is None
        or shared_w2 is None
        or shared_w2_scale is None
    ):
        why.append(
            "shared expert neither FP8 with weight_scale nor flipped BF16 "
            f"(gate_up {getattr(shared_w1, 'dtype', None)})"
        )
        return None
    # Per-channel FP8 linears are stored K-major ([in, out]) with a 1-D scale.
    if (
        shared_w1_scale.dim() != 1
        or shared_w2_scale.dim() != 1
        or shared_w1.dtype != torch.float8_e4m3fn
    ):
        why.append(
            f"shared expert FP8 scales not per-channel ({shared_w1.dtype}, "
            f"scale {tuple(shared_w1_scale.shape)} / {tuple(shared_w2_scale.shape)})"
        )
        return None
    # Hand over the parameters themselves, never torch views of them: a view
    # passed to the op is re-materialized by an eager as_strided program on
    # every call (measured: one per layer per step, ~48 us of host dispatch
    # each). The kernel's [1, N] / [H, 1] shapes are made inside the program.
    return (
        shared_w1.data,
        shared_w1_scale.data,
        shared_w2.data,
        shared_w2_scale.data,
        None if shared_gate_weight is None else shared_gate_weight.data,
    )


def _admit(
    runner, n_ranks: int, why: list | None = None
) -> tuple[tuple, bool, float] | None:
    """(shared-expert tensors, expert_parallel, routed scale) for an eligible
    layer, else None, with the reason appended to `why`."""
    why = [] if why is None else why
    result = _admit_checked(runner, n_ranks, why)
    if result is None and not why:
        why.append("unknown")
    return result


def _admit_checked(runner, n_ranks: int, why: list) -> tuple[tuple, bool, float] | None:
    from vllm.distributed import get_tensor_model_parallel_world_size

    from vllm_torchtpu.layers.adapter.quantization.fp8 import VllmFp8MoEMethodTPU

    cfg = runner.moe_config
    par = cfg.moe_parallel_config
    qm = runner._quant_method
    layer = runner.routed_experts
    expert_parallel = bool(par.use_ep)
    if expert_parallel:
        sharded_ok = par.ep_size == n_ranks and par.dp_size == 1
    else:
        sharded_ok = par.tp_size == n_ranks
    # TP attention over the whole mesh: every rank holds every token and one
    # shared-expert slice, and MoERunner runs no DP/PCP collective after the op.
    tp_world = get_tensor_model_parallel_world_size()
    sharded_ok = sharded_ok and tp_world == n_ranks
    if not isinstance(qm, VllmFp8MoEMethodTPU):
        why.append(f"quant method {type(qm).__name__}")
        return None
    from vllm_torchtpu.layers.adapter.moe_tp_decode import moe_tp_decode_supported

    if moe_tp_decode_supported(qm):
        # moe_tp_decode stands down only for the shared FUSED_MOE_DECODE_KERNEL.
        why.append("armed by moe_tp_decode")
        return None
    if not sharded_ok:
        why.append(
            f"parallelism (use_ep {expert_parallel}, ep {par.ep_size}, dp "
            f"{par.dp_size}, moe tp {par.tp_size}, tp world {tp_world}, mesh "
            f"{n_ranks})"
        )
        return None
    if qm._tpu_activation_str != "silu":
        why.append(f"activation {qm._tpu_activation_str}")
        return None
    if getattr(layer, "w13_bias", None) is not None or (
        getattr(layer, "w2_bias", None) is not None
    ):
        why.append("expert bias")
        return None
    if getattr(cfg, "is_sequence_parallel", False) or getattr(
        cfg, "skip_final_all_reduce", False
    ):
        why.append("sequence parallel / skip_final_all_reduce")
        return None
    if (
        runner.routed_input_transform is not None
        or runner.routed_output_transform is not None
    ):
        why.append("routed input/output transform")
        return None
    if runner.shared_expert_gate is not None:
        # The gate lives on the runner only when the model fuses or replicates
        # its shared expert outside the runner; not served.
        why.append("runner-level shared_expert_gate")
        return None
    routed_scale = float(getattr(runner, "routed_scaling_factor", 1.0))
    if routed_scale != 1.0 and getattr(cfg, "in_dtype", None) == torch.float16:
        # FP16: vLLM divides the shared output instead; not mirrored here.
        why.append("routed scale under FP16")
        return None
    shared = _shared_slice(runner, why)
    if shared is None:
        return None
    shared_w1, _, shared_w2, _, shared_gate_weight = shared
    w1, w2 = layer.w13_weight, layer.w2_weight
    w1_scale, w2_scale = layer.w13_weight_scale_inv, layer.w2_weight_scale_inv
    e, h, two_i = w1.shape
    i = two_i // 2
    i_s = shared_w2.shape[0]  # the shared expert is a TP slice, even under EP
    # The kernel pads the all-reduce chunk (h / n_ranks) to whole lanes itself.
    if (
        w1.dtype != torch.float8_e4m3fn
        or tuple(w2.shape) != (e, i, h)
        or tuple(w1_scale.shape) != (e, 1, 1, two_i)
        or tuple(w2_scale.shape) != (e, 1, 1, h)
        or i % 128
        or h % 512
        or i_s % 128
        or i_s > i
        or tuple(shared_w1.shape) != (h, 2 * i_s)
        or (shared_gate_weight is not None and shared_gate_weight.numel() != h)
    ):
        why.append(
            f"shapes (w13 {tuple(w1.shape)} {w1.dtype}, w2 {tuple(w2.shape)}, "
            f"scales {tuple(w1_scale.shape)} / {tuple(w2_scale.shape)}, shared w1 "
            f"{tuple(shared_w1.shape)}, i_s {i_s})"
        )
        return None
    return shared, expert_parallel, routed_scale


def _check_vmem(max_tokens: int, layer, i_s: int, n_ranks: int) -> None:
    """Refuse a token cap the kernel cannot be built for, at arming rather than
    as a Mosaic VMEM error when the first bucket above it compiles."""
    e, h, two_i = layer.w13_weight.shape
    weight_dtype = jnp.dtype(str(layer.w13_weight.dtype).removeprefix("torch."))
    m = max_tokens + (-max_tokens) % 16
    routed_min = envs.FUSED_MOE_DECODE_KERNEL_ROUTED_MIN_TOKENS
    routed_pipeline = bool(envs.FUSED_MOE_DECODE_KERNEL_ROUTED_PIPELINE)
    routed_tile_override = envs.FUSED_MOE_DECODE_ROUTED_TILE_ROWS
    if routed_tile_override and (
        routed_tile_override < 32 or routed_tile_override % 32
    ):
        raise ValueError(
            "FUSED_MOE_DECODE_ROUTED_TILE_ROWS must be 0 or a multiple of 32 "
            f"(>= 32), got {routed_tile_override}"
        )
    tile_rows = routed_tile_override or routed_tile_rows(m)
    routed = (
        (
            (ROUTED_BLOCK, tile_rows, "vmem", True, True)
            if routed_pipeline
            else (ROUTED_BLOCK, tile_rows)
        )
        if envs.FUSED_MOE_DECODE_KERNEL_FOLD != "off" and 0 < routed_min <= m
        else None
    )
    ring_buffers = envs.FUSED_MOE_DECODE_WEIGHT_RING_BUFFERS
    compact_rows = envs.FUSED_MOE_DECODE_COMPACT_ROWS
    pipe_min = envs.FUSED_MOE_DECODE_COMPACT_PIPE
    pipe_rows = envs.FUSED_MOE_DECODE_COMPACT_PIPE_ROWS
    small_rows = envs.FUSED_MOE_DECODE_COMPACT_SMALL_ROWS
    if small_rows and (small_rows <= 0 or small_rows % 8):
        raise ValueError(
            "FUSED_MOE_DECODE_COMPACT_SMALL_ROWS must be 0 or a positive multiple "
            f"of 8, got {small_rows}"
        )
    compact: int | None = None
    pipe = False
    if (
        routed is None
        and small_rows
        and max_tokens <= small_rows
        and envs.FUSED_MOE_DECODE_KERNEL_FOLD != "off"
    ):
        compact, pipe = small_rows, True
    elif (
        routed is None
        and pipe_min
        and max_tokens >= pipe_min
        and envs.FUSED_MOE_DECODE_KERNEL_FOLD != "off"
    ):
        compact, pipe = pipe_rows, True
    elif (
        routed is None
        and compact_rows
        and max_tokens >= _COMPACT_MIN_TOKENS
        and envs.FUSED_MOE_DECODE_KERNEL_FOLD != "off"
    ):
        compact = compact_rows
    elif (
        routed is None
        and envs.VLLM_TPU_MTP_FAST_STEP
        and max_tokens <= _FAST_STEP_COMPACT_MAX_TOKENS
        and envs.FUSED_MOE_DECODE_KERNEL_FOLD != "off"
    ):
        ib_base, _ = plan_weight_ring(
            m, h, two_i // 2, i_s, e, n_ranks, weight_dtype
        )
        if ib_base is None:
            auto_r = _fast_step_compact_rows(int(e))
            if auto_r is not None:
                compact, pipe = auto_r, True
    have = pltpu.get_tpu_info().vmem_capacity_bytes
    if ring_buffers > 0:
        have = min(have, _MAX_SCOPED_VMEM_BYTES)
    need = vmem_bytes(
        max_tokens,
        h,
        two_i // 2,
        i_s,
        e,
        n_ranks,
        weight_dtype,
        routed=routed,
        ar2d_min_tokens=envs.FUSED_MOE_DECODE_KERNEL_AR2D_MIN_TOKENS,
        **(
            {
                "max_buffers": ring_buffers,
                "exact_width": bool(envs.FUSED_MOE_DECODE_EXACT_WIDTH),
                "compact_rows": compact,
                "compact_pipe": pipe,
                "fold": envs.FUSED_MOE_DECODE_KERNEL_FOLD != "off",
                "fp8_packed_gather": bool(
                    envs.FUSED_MOE_DECODE_FP8_PACKED_GATHER
                ),
                "fp8_packed_scales": bool(
                    envs.FUSED_MOE_DECODE_FP8_PACKED_SCALES
                ),
                "compact_prequant": bool(
                    envs.FUSED_MOE_DECODE_COMPACT_PREQUANT
                ),
            }
            if ring_buffers > 0
            else {}
        ),
    )
    if (
        need > have
        and compact is not None
        and envs.VLLM_TPU_MTP_FAST_STEP
        and not compact_rows
        and not (small_rows and max_tokens <= small_rows)
        and not (pipe_min and max_tokens >= pipe_min)
    ):
        # _layer falls back to dense when auto-selected compact_rows exceeds
        # whole-expert VMEM under ring_buffers.
        need = vmem_bytes(
            max_tokens,
            h,
            two_i // 2,
            i_s,
            e,
            n_ranks,
            weight_dtype,
            routed=routed,
            ar2d_min_tokens=envs.FUSED_MOE_DECODE_KERNEL_AR2D_MIN_TOKENS,
            **(
                {
                    "max_buffers": ring_buffers,
                    "exact_width": bool(envs.FUSED_MOE_DECODE_EXACT_WIDTH),
                    "compact_rows": None,
                    "compact_pipe": False,
                    "fold": envs.FUSED_MOE_DECODE_KERNEL_FOLD != "off",
                    "fp8_packed_gather": bool(
                        envs.FUSED_MOE_DECODE_FP8_PACKED_GATHER
                    ),
                    "fp8_packed_scales": bool(
                        envs.FUSED_MOE_DECODE_FP8_PACKED_SCALES
                    ),
                    "compact_prequant": bool(
                        envs.FUSED_MOE_DECODE_COMPACT_PREQUANT
                    ),
                }
                if ring_buffers > 0
                else {}
            ),
        )
    if need > have:
        raise ValueError(
            f"Fused MoE decode token cap {max_tokens} needs "
            f"{need / 2**20:.1f} MiB of VMEM for this layer (experts {e}, "
            f"hidden {h}, intermediate {two_i // 2}, {n_ranks} ranks) and the "
            f"TPU has {have / 2**20:.1f} MiB; lower MAX_TOKENS."
        )


def _check_same_arming_on_every_rank(signature: tuple, what: str) -> None:
    """Raise unless every EP rank computed the same arming signature: a rank
    that serves a layer with the GMM path while its peers run the kernel hangs
    the slice, so failing at load with every rank's answer is the safe outcome."""
    from vllm_torchtpu.distributed.ep_mesh import get_ep_group

    group = get_ep_group()
    if group is None:
        return
    gathered: list = [None] * int(group.world_size)
    torch.distributed.all_gather_object(gathered, signature, group=group.cpu_group)
    if any(g != gathered[0] for g in gathered):
        summary = sorted({(len(g[1]), str(g)[:120]) for g in gathered})
        raise RuntimeError(
            f"fused MoE decode kernel ({what}): EP ranks disagree on which layers "
            f"to arm; refusing to serve a collective kernel on some ranks only: "
            f"{summary}"
        )


def _padding_mask_declined() -> str | None:
    """Why FUSED_MOE_DECODE_KERNEL_PADDING_MASK cannot apply, or None."""
    if envs.FUSED_MOE_DECODE_KERNEL_FOLD == "off":
        return "needs FUSED_MOE_DECODE_KERNEL_FOLD"
    if (
        not shared_envs.TPU_MOE_SKIP_PADDED_TOKENS  # experimental-env-read: shared
        or token_padding._padding_state is None
    ):
        return "needs TPU_MOE_SKIP_PADDED_TOKENS=1 (the real-row count is its mask's)"
    from vllm.distributed.parallel_state import get_dp_group

    from vllm_torchtpu.distributed.pcp import get_pcp_group

    for name, group in (("DP", get_dp_group()), ("PCP", get_pcp_group())):
        if group is not None and int(group.world_size) > 1:
            # zero_routing_weights_for_padding gathers the ranks' masks there.
            return f"{name} {int(group.world_size)} > 1"
    return None


def _fp4_requant_local(w, s):
    """One rank's FP8 experts [e, K, N] with per-output-channel f32 scales
    [e, 1, 1, N] -> FP4 e2m1 [e, K, N] and fresh per-output-channel scales
    [e, 1, 1, N] = absmax / 6 of the float32 dequantization."""
    f = w.astype(jnp.float32) * s.astype(jnp.float32).reshape(
        s.shape[0], 1, s.shape[-1]
    )
    return quantize_to_native_fp4_kmajor(f, block=w.shape[1], pack=False)


def _fp4_requant_fn(mesh):
    """Requantization over the EP mesh: every rank converts its own experts."""
    spec = PartitionSpec(EP_AXIS_NAME)

    def fn(w: jax.Array, s: jax.Array) -> tuple[jax.Array, jax.Array]:
        return jax.shard_map(
            _fp4_requant_local,
            mesh=mesh,
            in_specs=(spec, spec),
            out_specs=(spec, spec),
            check_vma=False,
        )(w, s)

    return fn


def _requantize_fp4(layer, mesh) -> None:
    """Replace an armed layer's FP8 experts and scales by FP4 ones."""
    spec = PartitionSpec(EP_AXIS_NAME)
    out = {}
    for name in ("w13", "w2"):
        key = (id(mesh), name)
        op = _FP4_OPS.get(key)
        if op is None:
            # pyrefly: ignore[no-matching-overload]
            op = jax_op(
                f"pallas::q38_fp4d_requant_{name}"
                + (f"_{len(_FP4_OPS)}" if _FP4_OPS else ""),
                _fp4_requant_fn(mesh),
                mesh=mesh,
                input_partition_specs=(spec, spec),
                output_partition_specs=(spec, spec),
            )
            _FP4_OPS[key] = op
        out[name] = op(
            getattr(layer, f"{name}_weight"), getattr(layer, f"{name}_weight_scale_inv")
        )
    layer.w13_weight = torch.nn.Parameter(out["w13"][0], requires_grad=False)
    layer.w13_weight_scale_inv = torch.nn.Parameter(out["w13"][1], requires_grad=False)
    layer.w2_weight = torch.nn.Parameter(out["w2"][0], requires_grad=False)
    layer.w2_weight_scale_inv = torch.nn.Parameter(out["w2"][1], requires_grad=False)
    if layer.w13_weight.device.type == "tpu":
        synchronize_tensors(
            [
                layer.w13_weight,
                layer.w13_weight_scale_inv,
                layer.w2_weight,
                layer.w2_weight_scale_inv,
            ]
        )
    from .kernels.adaptive_fused_moe import vllm_adapter as adaptive_moe

    adaptive_moe.cache_channel_scales_2d(
        layer, layer.w13_weight_scale_inv, layer.w2_weight_scale_inv
    )


def arm_model(
    model: torch.nn.Module,
    what: str = "model",
    padding_mask: bool = False,
    fp4_experts: bool = False,
) -> int:
    """Arm every eligible MoE layer of `model` (target or draft); returns how
    many were armed. padding_mask: the layers also mask padded rows themselves
    (FUSED_MOE_DECODE_KERNEL_PADDING_MASK), where _padding_mask_declined allows.

    Call once per loaded model, after its weights have their final layout.
    Collective over the EP group when EP is on: every rank must call it."""
    if not shared_envs.FUSED_MOE_DECODE_KERNEL:  # experimental-env-read: shared switch
        # The served reference's switch: unset, no layer is armed.
        return 0
    from vllm.model_executor.layers.fused_moe.runner.moe_runner import MoERunner

    runners = [m for m in model.modules() if isinstance(m, MoERunner)]
    if not runners:
        return 0
    try:
        mesh = build_ep_mesh()
    except Exception as exc:  # refuse rather than serve a wrong reduction
        logger.warning("Fused MoE decode kernel not armed: no mesh (%s)", exc)
        mesh = None
    n_ranks = mesh.shape[EP_AXIS_NAME] if mesh is not None else 0
    global _RANK_BUFFER, _RANK_BUFFER_START, _RANK_BUFFER_INDEX
    # experimental-env-read: shared switch
    max_tokens = shared_envs.FUSED_MOE_DECODE_KERNEL_MAX_TOKENS
    if max_tokens < 1:
        raise ValueError(
            f"FUSED_MOE_DECODE_KERNEL_MAX_TOKENS={max_tokens}: must be >= 1."
        )
    plan = []
    rejected: dict[str, int] = {}
    for runner in runners if mesh is not None else ():
        why: list = []
        admitted = _admit(runner, n_ranks, why)
        if admitted is not None:
            plan.append((runner, *admitted))
        else:
            reason = "; ".join(why)
            rejected[reason] = rejected.get(reason, 0) + 1
            logger.debug(
                "Fused MoE decode kernel: %s not armed: %s",
                getattr(runner, "layer_name", "?"),
                reason,
            )
    for reason, count in rejected.items():
        logger.info(
            "Fused MoE decode kernel declined %d MoE layer(s) of the %s: %s",
            count,
            what,
            reason,
        )
    signature = (
        n_ranks,
        tuple(
            (getattr(r, "layer_name", "?"), ep, shared[4] is not None, scale)
            for r, shared, ep, scale in plan
        ),
    )
    _check_same_arming_on_every_rank(signature, what)
    if padding_mask and plan:
        declined = _padding_mask_declined()
        if declined is not None:
            logger.info(
                "Fused MoE decode kernel: padding mask not taken over for the %s: %s",
                what,
                declined,
            )
            padding_mask = False
    # MFC-AR: once per arming (fail-closed: a set flag that cannot apply raises
    # here, on every rank).
    ar_h8 = _mfcar_config(mesh) if mesh is not None else None
    ar2d = _ar2d_allowed(n_ranks, what) if plan else True
    armed = 0
    fp4_layers = 0
    for runner, shared, expert_parallel, routed_scale in plan:
        layer = runner.routed_experts
        w13_weight = cast(torch.Tensor, layer.w13_weight)
        _check_vmem(max_tokens, layer, shared[2].shape[0], n_ranks)
        if fp4_experts:
            _requantize_fp4(layer, mesh)
            w13_weight = cast(torch.Tensor, layer.w13_weight)
            fp4_layers += 1
        start = moe_routing.get_experts_start(layer) or 0
        if _RANK_BUFFER is None:
            _RANK_BUFFER_INDEX = ep_mesh_index()
            _RANK_BUFFER = torch.tensor(
                [[_RANK_BUFFER_INDEX, start]],
                dtype=torch.int32,
                device=w13_weight.device,
            )
            _RANK_BUFFER_START = start
        elif start != _RANK_BUFFER_START:
            # A collective kernel must arm on every rank or none.
            raise RuntimeError(
                "fused MoE decode kernel: layers on this rank start at different "
                f"experts ({_RANK_BUFFER_START} vs {start})"
            )
        shared_gated = shared[4] is not None
        if not shared_gated:
            # Placeholder for the op's fixed gate operand; the program ignores it.
            shared = (
                *shared[:4],
                torch.zeros(
                    (1, w13_weight.shape[1]),
                    dtype=torch.bfloat16,
                    device=w13_weight.device,
                ),
            )
        setattr(
            runner._quant_method,
            _OP_ATTR,
            _build_op(
                mesh,
                n_ranks,
                layer.moe_config.experts_per_token,
                expert_parallel,
                max_tokens,
                shared_gated,
                routed_scale,
                padding_mask,
                fp4=fp4_experts,
                **({} if ar_h8 is None else {"ar_h8": ar_h8}),
                ar2d=ar2d,
            ),
        )
        setattr(runner._quant_method, _PADDING_MASK_ATTR, padding_mask)
        for name, tensor in zip(_SHARED_BUFFERS, shared):
            layer.register_buffer(name, tensor, persistent=False)
        runner._shared_experts = None
        # The op scales the routed experts only; the runner would scale the
        # op's shared + routed sum.
        runner.routed_scaling_factor = 1.0
        runner._forward_entry = runner._select_forward()
        object.__setattr__(runner, _RUNNER_ARMED_ATTR, True)
        object.__setattr__(runner, _PADDING_MASK_ATTR, padding_mask)
        armed += 1
    # Every rank logs: the evidence that all ranks armed the same layers.
    logger.info(
        "Armed the fused MoE decode kernel on %d of %d MoE layers of the %s "
        "(ep_mesh_index %s, experts_start %s, %d ranks, shared gate %s, "
        "routed_scale %s, up to %d tokens; GMM MoE above; padding mask %s)",
        armed,
        len(runners),
        what,
        _RANK_BUFFER_INDEX if armed else None,
        _RANK_BUFFER_START if armed else None,
        n_ranks,
        sorted({s[2] for s in signature[1]}),
        sorted({s[3] for s in signature[1]}),
        max_tokens,
        "in the op" if padding_mask and armed else "outside",
    )
    if armed and ar_h8 is not None:
        logger.info(
            "q38 MFC-AR ARMED (%s): VLLM_TPU_MOE_DECODE_AR_H8_MIN_ROWS=%d: "
            "fused MoE decode buckets of at least %d tokens (%s) emit the "
            "kernel's partial and %s reduces it in the same op (wire %s, "
            "pairs %s); smaller buckets keep the in-kernel all-reduce",
            what,
            ar_h8[0],
            ar_h8[0],
            "any row count"
            if ar_h8[1] == "xla"
            else (
                f"that H8 takes with PAD16: 1..{ar_h8[3]}"
                if len(ar_h8) > 4 and ar_h8[4]
                else f"that H8 takes: a multiple of 16, at most {ar_h8[3]}"
            ),
            "an XLA psum" if ar_h8[1] == "xla" else "H8",
            ar_h8[1],
            ar_h8[2],
        )
    if fp4_experts:
        logger.info(
            "%s: %d of %d armed MoE layers of the %s requantized FP8 -> FP4 e2m1 "
            "(per-output-channel f32 scales; W4A8 in the kernel; pid %d)",
            FP4_ENGAGED,
            fp4_layers,
            armed,
            what,
            os.getpid(),
        )
    return armed


def _run_armed(
    quant_method: Any, layer: Any, x: torch.Tensor, topk_weights, topk_ids
) -> torch.Tensor:
    """Forward for an armed layer: the all-reduced (shared + routed) output.

    One torch op for every token count; above the cap the exported program
    runs the GMM MoE path (with its own all-reduce), so an armed layer always
    returns the reduced sum.
    """
    shared_w1, shared_w1_scale, shared_w2, shared_w2_scale, shared_gate_weight = (
        getattr(layer, name) for name in _SHARED_BUFFERS
    )
    op = getattr(quant_method, _OP_ATTR)
    rank = _RANK_BUFFER
    if fused_moe_decode_masks_padding(quant_method):
        # The same two ops in every layer, so XLA's CSE leaves one per step.
        count = token_padding.local_valid_count(x.shape[0])
        rank = torch.cat([rank, count.view(1, 1)], dim=1)
    return op(
        x,
        layer.w13_weight,
        layer.w2_weight,
        layer.w13_weight_scale_inv,
        layer.w2_weight_scale_inv,
        shared_w1,
        shared_w1_scale,
        shared_w2,
        shared_w2_scale,
        shared_gate_weight,
        topk_weights,
        topk_ids,
        rank,
    )


def fused_moe_decode_forward(
    method: Any, layer: Any, x: torch.Tensor, router_logits: torch.Tensor
) -> torch.Tensor | None:
    """The armed layer's output, or None when `method` is not armed.

    Armed: replicated tokens in, the all-reduced shared + routed sum out (above
    the token cap the same op runs the GMM MoE). Call it before any other MoE
    path, so an armed layer also takes precedence over the adaptive fused EP
    kernel."""
    if not is_armed(method):
        return None
    if envs.VLLM_TPU_ROUTER_TOPK_FAST:
        topk_weights, topk_ids = route_with_fast_topk(
            layer, x, router_logits, fallback_route_fn=moe_routing.route
        )
    else:
        topk_weights, topk_ids = moe_routing.route(layer, x, router_logits)
    if not fused_moe_decode_masks_padding(method):
        # With FUSED_MOE_DECODE_KERNEL_PADDING_MASK the op zeroes the padded
        # rows' weights itself.
        topk_ids, topk_weights = token_padding.zero_routing_weights_for_padding(
            topk_ids, topk_weights, is_local_tensor=False
        )
    if getattr(method, _LEAN_DRAFT_ATTR, False):
        topk_weights = zero_rows_routing(x, topk_weights)
    return _run_armed(method, layer, x, topk_weights, topk_ids)
