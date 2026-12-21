# Copyright 2026 Google LLC
# SPDX-License-Identifier: Apache-2.0
"""Serve a MoE layer's decode steps with the fused MoE decode kernel.

Under MoE tensor parallelism vLLM computes the shared expert separately, adds
it to the routed output and all-reduces the sum. Expert parallelism with TP
attention (DP 1) ends the same way, so its layers are served too, each rank
with its own expert range. With ``FUSED_MOE_DECODE_KERNEL=1`` an eligible
layer runs ``fused_moe_decode`` under shard_map over the mesh for up to
``FUSED_MOE_DECODE_KERNEL_MAX_TOKENS`` tokens: shared + routed experts and the
all-reduce in one Pallas call per rank.

Arming happens once after the model is loaded (``arm_fused_moe_decode``), when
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
(MOE_FUSED_EP_KERNEL_IMPL=adaptive) in VllmFp8MoEMethodTPU.apply_monolithic.
Arming logs, per model, how many layers it declined and why.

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

from dataclasses import dataclass
import functools
from typing import Any, cast

import jax
import jax.numpy as jnp
import torch
from jax.experimental.pallas import tpu as pltpu
from jax.sharding import PartitionSpec
from torch_tpu._internal.pallas import jax_op

import vllm_torchtpu.envs as envs
from vllm_torchtpu.distributed.ep_mesh import EP_AXIS_NAME, build_ep_mesh, ep_mesh_index
from vllm_torchtpu.kernels.experimental.fused_moe_decode import (
    fused_moe_decode as _kernel_body,
)
from vllm_torchtpu.kernels.experimental.fused_moe_decode import (
    plan_weight_ring,
    vmem_bytes,
)
from vllm_torchtpu.kernels.experimental.fused_moe_decode.fused_moe_decode_kernel import (
    ROUTED_BLOCK,
    ar2d_applies,
    routed_tile_rows,
)
from vllm_torchtpu.layers.adapter import token_padding
from vllm_torchtpu.layers.adapter.linear_common import _quantized_matmul_jax
from vllm_torchtpu.layers.core.fused_moe_gmm import (
    fused_moe_func,
    resolve_onehot_permute_threshold,
)
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

FUSED_MOE_DECODE_OP_ATTR = "_fused_moe_decode_op"
_RUNNER_ARMED_ATTR = "_fused_moe_decode_armed"
# On an armed runner and its quant method: the op masks the padded rows itself.
_PADDING_MASK_ATTR = "_fused_moe_decode_padding_mask"
# On an armed quant method: buckets above max_tokens dispatch to adaptive_fused_moe.
_ADAPTIVE_ABOVE_CAP_ATTR = "_fused_moe_decode_adaptive_above_cap"


@dataclass(frozen=True)
class AdaptiveAboveCap:
    """Configuration for dispatching > max_tokens buckets to adaptive_fused_moe."""

    renormalize: bool
    mesh_expert_order: tuple[int, ...] | None
    token_replica_groups: tuple[tuple[int, ...], ...] | None

# The shared expert's tensors become non-persistent buffers of the routed layer,
# so they stay module state Dynamo traces like any weight (a tensor reached
# through a plain attribute makes traces of the same graph disagree on inputs).
_SHARED_BUFFERS = (
    "_fmd_w1s",
    "_fmd_s1s",
    "_fmd_w2s",
    "_fmd_s2s",
    "_fmd_wg",
)
# One exported program per distinct closure; the mesh never enters a traced
# frame (ops are built at arming time and only looked up in forward).
_OPS: dict[tuple, Any] = {}
# Per rank [[mesh index, first global expert]]: the kernel addresses peers by
# mesh index, and the expert range follows vLLM's EP placement, which is not
# tied to mesh order.
_RANK_BUFFER: Any = None
_RANK_BUFFER_START = 0
_RANK_BUFFER_INDEX: int | None = None


def fused_moe_decode_supported(quant_method: Any) -> bool:
    return getattr(quant_method, FUSED_MOE_DECODE_OP_ATTR, None) is not None


def fused_moe_decode_masks_padding(quant_method: Any) -> bool:
    """Whether the armed op zeroes padded rows' route weights itself
    (FUSED_MOE_DECODE_KERNEL_PADDING_MASK)."""
    return getattr(quant_method, _PADDING_MASK_ATTR, False)


def fused_moe_decode_adaptive_above_cap(quant_method: Any) -> bool:
    """Whether the armed op serves buckets above max_tokens with adaptive_fused_moe."""
    return getattr(quant_method, _ADAPTIVE_ABOVE_CAP_ATTR, False)


def kernel_masks_padding(moe_block: Any) -> bool:
    """Whether the MoE block's runner (its `experts`, as vLLM's MoE blocks name
    the MoERunner) is armed with FUSED_MOE_DECODE_KERNEL_PADDING_MASK, so the
    caller may pass padded rows unmasked. The runner is then the block's only
    consumer of its input: arming requires the runner to own the shared expert."""
    return getattr(getattr(moe_block, "experts", None), _PADDING_MASK_ATTR, False)


def _shared_expert_jax(
    x,
    shared_w1,
    shared_w1_scale,
    shared_w2,
    shared_w2_scale,
    shared_gate_weight,
    *,
    shared_gated: bool,
):
    """Per-rank TP slice of the shared expert (FP8 per-channel or padded BF16)."""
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
    return shared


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
        use_sparse_core=envs.USE_MOE_SPARSE_CORE,
        onehot_moe_permute_threshold=resolve_onehot_permute_threshold(),
        rhs_quant_dtype=None,
        skip_padded_tokens=envs.TPU_MOE_SKIP_PADDED_TOKENS,
    )
    if routed_scale != 1.0:
        routed = routed * routed_scale
    shared = _shared_expert_jax(
        x,
        shared_w1,
        shared_w1_scale,
        shared_w2,
        shared_w2_scale,
        shared_gate_weight,
        shared_gated=shared_gated,
    )
    return jax.lax.psum(shared + routed, EP_AXIS_NAME)


def _adaptive_above_cap_call(
    mesh,
    x: jax.Array,
    w1: jax.Array,
    w2: jax.Array,
    w1_scale_2d: jax.Array,
    w2_scale_2d: jax.Array,
    shared_w1: jax.Array,
    shared_w1_scale: jax.Array,
    shared_w2: jax.Array,
    shared_w2_scale: jax.Array,
    shared_gate_weight: jax.Array,
    router_logits: jax.Array,
    rank: jax.Array,
    *,
    topk: int,
    shared_gated: bool,
    routed_scale: float,
    padding_mask: bool,
    adaptive_cfg: AdaptiveAboveCap,
) -> jax.Array:
    """Above the cap when adaptive_fused_moe is armed: token-replica-split
    adaptive EP routed experts plus the all-reduced TP shared expert."""
    from vllm_torchtpu.kernels.experimental import (
        adaptive_fused_moe as adaptive_kernel,
    )
    from vllm_torchtpu.kernels.experimental.adaptive_fused_moe import (
        vllm_adapter as adaptive_moe,
    )

    spec = PartitionSpec(EP_AXIS_NAME)

    def _prepare(x_l, gating_l, rank_l):
        gating_f32 = gating_l.astype(jnp.float32)
        if padding_mask:
            keep = (jnp.arange(x_l.shape[0]) < rank_l[0, 2])[:, None]
            x_l = jnp.where(keep, x_l, jnp.zeros_like(x_l))
            gating_f32 = jnp.where(keep, gating_f32, jnp.nan)
        return x_l, gating_f32, rank_l[:, :1]

    x_masked, gating_f32, rank_1x1 = jax.shard_map(
        _prepare,
        mesh=mesh,
        in_specs=(spec, spec, spec),
        out_specs=(spec, spec, spec),
        check_vma=False,
    )(x, router_logits, rank)
    routed = adaptive_kernel.adaptive_fused_moe(
        x_masked,
        w1,
        w2,
        w1_scale_2d,
        w2_scale_2d,
        gating_f32,
        rank=rank_1x1,
        topk=topk,
        renormalize=adaptive_cfg.renormalize,
        mesh=mesh,
        capacity=adaptive_moe._TILE_M,
        block=None,
        ragged_stride=None,
        weight_format=adaptive_moe.host.WeightFormat.FP8,
        rhs_qb=None,
        act_fn="silu",
        mesh_ep_ranks=adaptive_cfg.mesh_expert_order,
        token_replica_groups=adaptive_cfg.token_replica_groups,
    )

    def _combine_shared(x_l, sw1_l, ss1_l, sw2_l, ss2_l, sgate, routed_l):
        if routed_scale != 1.0:
            routed_l = routed_l * routed_scale
        shared = _shared_expert_jax(
            x_l,
            sw1_l,
            ss1_l,
            sw2_l,
            ss2_l,
            sgate,
            shared_gated=shared_gated,
        )
        return jax.lax.psum(shared, EP_AXIS_NAME) + routed_l

    return jax.shard_map(
        _combine_shared,
        mesh=mesh,
        in_specs=(spec, spec, spec, spec, spec, PartitionSpec(), spec),
        out_specs=spec,
        check_vma=False,
    )(
        x_masked,
        shared_w1,
        shared_w1_scale,
        shared_w2,
        shared_w2_scale,
        shared_gate_weight,
        routed,
    )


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
    ar2d_min=0,
    exact_width=False,
    padding_mask=False,
):
    """Per-rank body of the op: the kernel up to `max_tokens`, GMM MoE above.
    An ungated layer still passes its placeholder shared_gate_weight operand
    (fixed op arity); shared_gated=False ignores it. With fold, kernel calls of
    at least routed_min padded rows (0: none) run the kernel's routed mode.
    padding_mask (needs fold): rank is [1, 3], rank[0, 2] the real-row count;
    rows from it on are computed as zero hidden states with zero route weights."""
    start = rank[0, 1] if expert_parallel else None
    if x.shape[0] > max_tokens:
        if padding_mask:
            # The decoder layer's mask and zero_routing_weights_for_padding.
            keep = (jnp.arange(x.shape[0]) < rank[0, 2])[:, None]
            x = jnp.where(keep, x, jnp.zeros_like(x))
            tw = jnp.where(keep, tw, jnp.zeros_like(tw))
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
    routed = (
        (ROUTED_BLOCK, routed_tile_rows(m))
        if fold != "off" and ib is None and 0 < routed_min <= m
        else None
    )
    ar2d = ar2d_applies(m, x.shape[1], n_ranks, ar2d_min, whole_experts=ib is None)
    logger.info(
        "Fused MoE decode kernel traced for %d tokens (%s, ring %d, %s, %s)",
        x.shape[0],
        "whole experts" if ib is None else f"blocked ib={ib}",
        nb,
        "dense" if routed is None else f"routed block {routed[0]} tile {routed[1]}",
        "AR2D exchange" if ar2d else "all-to-all exchange",
    )
    if fold != "off":
        # Operands as stored: per-call reshapes are XLA ops of their own.
        return _kernel_body(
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
        )
    assert not padding_mask, "padding_mask needs fold"
    return _kernel_body(
        rank[0, :1],
        x,
        w1,
        w2,
        w1_scale,
        w2_scale,
        shared_w1,
        shared_w1_scale.reshape(1, -1),
        shared_w2,
        shared_w2_scale.reshape(1, -1),
        shared_gate_weight.reshape(-1, 1) if shared_gated else None,
        tw,
        ti,
        n_ranks=n_ranks,
        expert_start=start,
        routed_scale=routed_scale,
        ar2d_min_tokens=ar2d_min,
        exact_width=exact_width,
    )


def _build_op(
    mesh,
    n_ranks: int,
    topk: int,
    expert_parallel: bool,
    max_tokens: int,
    shared_gated: bool = True,
    routed_scale: float = 1.0,
    padding_mask: bool = False,
    adaptive_above_cap: AdaptiveAboveCap | None = None,
):
    fold = envs.FUSED_MOE_DECODE_KERNEL_FOLD
    routed_min = envs.FUSED_MOE_DECODE_KERNEL_ROUTED_MIN_TOKENS
    ar2d_min = envs.FUSED_MOE_DECODE_KERNEL_AR2D_MIN_TOKENS
    exact_width = envs.FUSED_MOE_DECODE_EXACT_WIDTH
    key = (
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
        adaptive_above_cap,
    )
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
        ar2d_min=ar2d_min,
        exact_width=exact_width,
        padding_mask=padding_mask,
    )

    # torch_tpu infers static arguments from annotations: every operand is a
    # jax.Array. Per-rank operands are sharded on axis 0; the gate is replicated.
    if adaptive_above_cap is not None:

        def fn_adaptive(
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
            router_logits: jax.Array,
            w1_scale_2d: jax.Array,
            w2_scale_2d: jax.Array,
            rank: jax.Array,
        ) -> jax.Array:
            if x.shape[0] // n_ranks > max_tokens:
                return _adaptive_above_cap_call(
                    mesh,
                    x,
                    w1,
                    w2,
                    w1_scale_2d,
                    w2_scale_2d,
                    shared_w1,
                    shared_w1_scale,
                    shared_w2,
                    shared_w2_scale,
                    shared_gate_weight,
                    router_logits,
                    rank,
                    topk=topk,
                    shared_gated=shared_gated,
                    routed_scale=routed_scale,
                    padding_mask=padding_mask,
                    adaptive_cfg=adaptive_above_cap,
                )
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

        target_fn: Any = fn_adaptive
        in_specs: tuple[PartitionSpec, ...] = (
            (spec,) * 9 + (PartitionSpec(),) + (spec,) * 6
        )
    else:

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

        target_fn = fn
        in_specs = (spec,) * 9 + (PartitionSpec(), spec, spec, spec)

    name = "pallas::fused_moe_decode" + (f"_{len(_OPS)}" if _OPS else "")
    # torch_tpu types the partition specs as tuples of axis names, but takes
    # (and fused_moe_ep passes) jax PartitionSpecs.
    # pyrefly: ignore[no-matching-overload]
    op = jax_op(
        name,
        target_fn,
        mesh=mesh,
        input_partition_specs=in_specs,
        output_partition_specs=spec,
    )

    def _fake(x, *_args, **_kwargs):
        return torch.empty_like(x)

    op.register_fake(_fake)
    _OPS[key] = op
    return op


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
    routed = (
        (ROUTED_BLOCK, routed_tile_rows(m))
        if envs.FUSED_MOE_DECODE_KERNEL_FOLD != "off" and 0 < routed_min <= m
        else None
    )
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
    )
    have = pltpu.get_tpu_info().vmem_capacity_bytes
    if need > have:
        raise ValueError(
            f"FUSED_MOE_DECODE_KERNEL_MAX_TOKENS={max_tokens} needs "
            f"{need / 2**20:.1f} MiB of VMEM for this layer (experts {e}, "
            f"hidden {h}, intermediate {two_i // 2}, {n_ranks} ranks) and the "
            f"TPU has {have / 2**20:.1f} MiB; lower it."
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


def _resolve_adaptive_above_cap(
    runner,
    *,
    n_ranks: int,
    expert_parallel: bool,
    routed_scale: float,
    what: str,
) -> AdaptiveAboveCap | None:
    """Return AdaptiveAboveCap when an armed target-model layer has
    adaptive_fused_moe prebuilt with cached 2-D channel scales, else None."""
    if (
        not envs.FUSED_MOE_DECODE_ADAPTIVE_ABOVE_CAP
        or what != "target model"
        or not expert_parallel
        or routed_scale != 1.0
    ):
        return None
    if (
        envs.VLLM_TPU_QSA_PREFILL_REPLICATED_TOKEN_SHARD
        and int(envs.VLLM_TPU_QSA_MAIN_KV_DCP) <= 1
    ):
        from vllm_torchtpu.models.vllm.qwen4_exp.sequence_parallel import (
            replicated_token_shard_enabled,
        )

        if replicated_token_shard_enabled():
            # Qwen4ExpBackboneRP on DCP=1 (c1..c16) runs token-sharded QSA
            # selection all_gather_into_tensor (256 KiB at 512 rows) alongside
            # SparseCoreTopK; pairing that graph with TokenReplicaLayout.restore
            # lax.all_gather in adaptive_fused_moe halts SparseCore 3 at 512
            # tokens. Keep DCP=1 intermediate buckets (384, 512) on _gmm_layer
            # while >=1024 takes Qwen4ExpBackboneSP (_adaptive_fused_moe_op_sp).
            return None
    from vllm_torchtpu.distributed.ep_mesh import ep_token_replica_groups
    from vllm_torchtpu.kernels.experimental.adaptive_fused_moe import (
        vllm_adapter as adaptive_moe,
    )

    qm = runner._quant_method
    if not adaptive_moe.adaptive_fused_moe_supported(qm):
        return None
    layer = runner.routed_experts
    w1_2d, w2_2d = (
        getattr(layer, name, None) for name in adaptive_moe.CHANNEL_SCALE_2D_ATTRS
    )
    if (
        not isinstance(w1_2d, torch.Tensor)
        or not isinstance(w2_2d, torch.Tensor)
        or w1_2d.ndim != 2
        or w2_2d.ndim != 2
    ):
        return None
    return AdaptiveAboveCap(
        renormalize=bool(getattr(layer, "renormalize", True)),
        mesh_expert_order=adaptive_moe._mesh_expert_order(n_ranks),
        token_replica_groups=ep_token_replica_groups(is_sequence_parallel=False),
    )


def _padding_mask_declined() -> str | None:
    """Why FUSED_MOE_DECODE_KERNEL_PADDING_MASK cannot apply, or None."""
    if envs.FUSED_MOE_DECODE_KERNEL_FOLD == "off":
        return "needs FUSED_MOE_DECODE_KERNEL_FOLD"
    if not envs.TPU_MOE_SKIP_PADDED_TOKENS or token_padding._padding_state is None:
        return "needs TPU_MOE_SKIP_PADDED_TOKENS=1 (the real-row count is its mask's)"
    from vllm.distributed.parallel_state import get_dp_group

    from vllm_torchtpu.distributed.pcp import get_pcp_group

    for name, group in (("DP", get_dp_group()), ("PCP", get_pcp_group())):
        if group is not None and int(group.world_size) > 1:
            # zero_routing_weights_for_padding gathers the ranks' masks there.
            return f"{name} {int(group.world_size)} > 1"
    return None


def arm_fused_moe_decode(
    model: torch.nn.Module, what: str = "model", padding_mask: bool = False
) -> int:
    """Arm every eligible MoE layer of `model`; returns how many were armed.
    padding_mask: the layers also mask padded rows themselves
    (FUSED_MOE_DECODE_KERNEL_PADDING_MASK), where _padding_mask_declined allows.

    Collective over the EP group when EP is on: every rank must call it."""
    if not envs.FUSED_MOE_DECODE_KERNEL:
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
    from vllm_torchtpu.layers.adapter.moe_routing import get_experts_start

    max_tokens = envs.FUSED_MOE_DECODE_KERNEL_MAX_TOKENS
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
            shared_tensors, ep, scale = admitted
            adaptive_cfg = _resolve_adaptive_above_cap(
                runner,
                n_ranks=n_ranks,
                expert_parallel=ep,
                routed_scale=scale,
                what=what,
            )
            plan.append((runner, shared_tensors, ep, scale, adaptive_cfg))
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
            (
                getattr(r, "layer_name", "?"),
                ep,
                shared[4] is not None,
                scale,
                adaptive_cfg is not None,
            )
            for r, shared, ep, scale, adaptive_cfg in plan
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
    armed = 0
    adaptive_armed = 0
    for runner, shared, expert_parallel, routed_scale, adaptive_cfg in plan:
        layer = runner.routed_experts
        w13_weight = cast(torch.Tensor, layer.w13_weight)
        _check_vmem(max_tokens, layer, shared[2].shape[0], n_ranks)
        start = get_experts_start(layer) or 0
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
            FUSED_MOE_DECODE_OP_ATTR,
            _build_op(
                mesh,
                n_ranks,
                layer.moe_config.experts_per_token,
                expert_parallel,
                max_tokens,
                shared_gated,
                routed_scale,
                padding_mask,
                adaptive_above_cap=adaptive_cfg,
            ),
        )
        setattr(runner._quant_method, _PADDING_MASK_ATTR, padding_mask)
        setattr(
            runner._quant_method,
            _ADAPTIVE_ABOVE_CAP_ATTR,
            adaptive_cfg is not None,
        )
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
        if adaptive_cfg is not None:
            adaptive_armed += 1
    above_cap_desc = (
        "adaptive MoE above"
        if armed and adaptive_armed == armed
        else f"adaptive MoE above on {adaptive_armed}/{armed}"
        if adaptive_armed
        else "GMM MoE above"
    )
    # Every rank logs: the evidence that all ranks armed the same layers.
    logger.info(
        "Armed the fused MoE decode kernel on %d of %d MoE layers of the %s "
        "(ep_mesh_index %s, experts_start %s, %d ranks, shared gate %s, "
        "routed_scale %s, up to %d tokens; %s; padding mask %s)",
        armed,
        len(runners),
        what,
        _RANK_BUFFER_INDEX if armed else None,
        _RANK_BUFFER_START if armed else None,
        n_ranks,
        sorted({s[2] for s in signature[1]}),
        sorted({s[3] for s in signature[1]}),
        max_tokens,
        above_cap_desc,
        "in the op" if padding_mask and armed else "outside",
    )
    return armed


def fused_moe_decode(
    quant_method: Any,
    layer: Any,
    x: torch.Tensor,
    topk_weights,
    topk_ids,
    *,
    router_logits: torch.Tensor | None = None,
) -> torch.Tensor:
    """Forward for an armed layer: the all-reduced (shared + routed) output.

    One torch op for every token count; above the cap the exported program
    runs adaptive_fused_moe (when armed on the layer) or the GMM MoE path, so
    an armed layer always returns the reduced sum.
    """
    shared_w1, shared_w1_scale, shared_w2, shared_w2_scale, shared_gate_weight = (
        getattr(layer, name) for name in _SHARED_BUFFERS
    )
    op = getattr(quant_method, FUSED_MOE_DECODE_OP_ATTR)
    rank = _RANK_BUFFER
    if fused_moe_decode_masks_padding(quant_method):
        # The same two ops in every layer, so XLA's CSE leaves one per step.
        count = token_padding.local_valid_count(x.shape[0])
        rank = torch.cat([rank, count.view(1, 1)], dim=1)
    if fused_moe_decode_adaptive_above_cap(quant_method):
        assert router_logits is not None, (
            "router_logits is required when adaptive_above_cap is armed"
        )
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
            router_logits,
            layer.w13_channel_scale_2d,
            layer.w2_channel_scale_2d,
            rank,
        )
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


def arm_runner_models(model_runner: Any) -> int:
    """Arm the target model and, when it is a separate module, the drafter's
    model (the MTP layer). Called once after the drafter has loaded, when every
    module has its final weight layout. The drafter keeps the padded-row masks
    outside the op: its row-evaluated forwards mask by row index, and its
    padding mask is the target step's unless VLLM_TPU_MTP_DRAFT_PADDING_MASK."""
    armed = arm_fused_moe_decode(
        model_runner.model,
        "target model",
        padding_mask=envs.FUSED_MOE_DECODE_KERNEL_PADDING_MASK,
    )
    # Read the attribute, not the runner's `_async_drafter` property: that
    # property asserts a drafter exists, so it raises for runs without
    # speculative decoding instead of returning a default.
    drafter = getattr(model_runner, "drafter", None)
    draft = getattr(drafter, "draft_model", None) or getattr(drafter, "model", None)
    if isinstance(draft, torch.nn.Module) and draft is not model_runner.model:
        armed += arm_fused_moe_decode(draft, "draft model")
    return armed
