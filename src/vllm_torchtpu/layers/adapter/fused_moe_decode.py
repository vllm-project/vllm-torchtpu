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
    _hc_lowrank_pad,
    ar2d_applies,
    hc_combine_jax,
    hc_combine_mix_jax,
    hc_epilogue_vmem_bytes,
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
        use_sparse_core=envs.USE_MOE_SPARSE_CORE,
        onehot_moe_permute_threshold=resolve_onehot_permute_threshold(),
        rhs_quant_dtype=None,
        skip_padded_tokens=envs.TPU_MOE_SKIP_PADDED_TOKENS,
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
    routed_pipe=False,
    adaptive_tile32=False,
    ar2d_min=0,
    ar2d_any16=False,
    exact_width=False,
    padding_mask=False,
    vmem_fit_ring=False,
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
    m = x.shape[0] + (-x.shape[0]) % 16
    routed_cand = (
        (
            (ROUTED_BLOCK, routed_tile_rows(m), "table", True, routed_pipe, adaptive_tile32)
            if (routed_pipe or adaptive_tile32)
            else (ROUTED_BLOCK, routed_tile_rows(m))
        )
        if fold != "off" and 0 < routed_min <= m
        else None
    )
    ib, nb = plan_weight_ring(
        m,
        x.shape[1],
        w2.shape[1],
        shared_w2.shape[0],
        w2.shape[0],
        n_ranks,
        w1.dtype,
        vmem_fit_ring=vmem_fit_ring,
        routed=routed_cand,
        ar2d_min_tokens=ar2d_min,
        ar2d_any16=ar2d_any16,
    )
    routed = routed_cand if ib is None else None
    ar2d = ar2d_applies(
        m, x.shape[1], n_ranks, ar2d_min, whole_experts=ib is None, any16=ar2d_any16
    )
    logger.info(
        "Fused MoE decode kernel traced for %d tokens (%s, ring %d, %s, %s)",
        x.shape[0],
        "whole experts" if ib is None else f"blocked ib={ib}",
        nb,
        "dense"
        if routed is None
        else (
            f"routed block {routed[0]} tile {routed[1]}"
            + (" pipe" if routed_pipe else "")
            + (" tile32" if adaptive_tile32 else "")
        ),
        ("AR2D-any16 exchange" if ar2d_any16 and m % 64 else "AR2D exchange")
        if ar2d
        else "all-to-all exchange",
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
            ar2d_any16=ar2d_any16,
            exact_width=exact_width,
            valid_rows=padding_mask,
            vmem_fit_ring=vmem_fit_ring,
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
        ar2d_any16=ar2d_any16,
        exact_width=exact_width,
        vmem_fit_ring=vmem_fit_ring,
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
):
    fold = envs.FUSED_MOE_DECODE_KERNEL_FOLD
    routed_min = envs.FUSED_MOE_DECODE_KERNEL_ROUTED_MIN_TOKENS
    routed_pipe = envs.FUSED_MOE_DECODE_KERNEL_ROUTED_PIPE
    adaptive_tile32 = envs.FUSED_MOE_DECODE_KERNEL_ADAPTIVE_TILE32
    ar2d_min = envs.FUSED_MOE_DECODE_KERNEL_AR2D_MIN_TOKENS
    ar2d_any16 = envs.FUSED_MOE_DECODE_KERNEL_AR2D_ANY16
    exact_width = envs.FUSED_MOE_DECODE_EXACT_WIDTH
    vmem_fit_ring = envs.FUSED_MOE_DECODE_KERNEL_VMEM_FIT_RING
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
        routed_pipe,
        adaptive_tile32,
        ar2d_min,
        ar2d_any16,
        exact_width,
        padding_mask,
        vmem_fit_ring,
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
        routed_pipe=routed_pipe,
        adaptive_tile32=adaptive_tile32,
        ar2d_min=ar2d_min,
        ar2d_any16=ar2d_any16,
        exact_width=exact_width,
        padding_mask=padding_mask,
        vmem_fit_ring=vmem_fit_ring,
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

    name = "pallas::fused_moe_decode" + (f"_{len(_OPS)}" if _OPS else "")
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
    routed_pipe = envs.FUSED_MOE_DECODE_KERNEL_ROUTED_PIPE
    adaptive_tile32 = envs.FUSED_MOE_DECODE_KERNEL_ADAPTIVE_TILE32
    routed = (
        (
            (ROUTED_BLOCK, routed_tile_rows(m), "table", True, routed_pipe, adaptive_tile32)
            if (routed_pipe or adaptive_tile32)
            else (ROUTED_BLOCK, routed_tile_rows(m))
        )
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
        ar2d_any16=envs.FUSED_MOE_DECODE_KERNEL_AR2D_ANY16,
        vmem_fit_ring=envs.FUSED_MOE_DECODE_KERNEL_VMEM_FIT_RING,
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
    armed = 0
    for runner, shared, expert_parallel, routed_scale in plan:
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
        object.__setattr__(runner, "_fmd_routed_scale", routed_scale)
        object.__setattr__(runner, "_fmd_shared_gated", shared_gated)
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
    return armed


def fused_moe_decode(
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
    op = getattr(quant_method, FUSED_MOE_DECODE_OP_ATTR)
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




# ---------------------------------------------------------------------------
# FUSED_MOE_DECODE_FUSE_HC (Wave 8A DD1): fuse post-MoE HC combine / combine_mix
# into fused_moe_decode's epilogue on Qwen4ExpDecoderLayer.

_HC_OP_ATTR = "_fmd_hc_op"
_HC_MODE_ATTR = "_fmd_hc_mode"
_HC_NEXT_INJ_ATTR = "_fmd_hc_next_inject"
_HC_BRANCHES_ATTR = "_fmd_hc_branches"
_HC_BUFFERS_CMIX = ("_fmd_hc_w", "_fmd_hc_down", "_fmd_hc_up_t")
_HC_BUFFERS_CMIX_INJ = ("_fmd_hc_w", "_fmd_hc_down", "_fmd_hc_up_t", "_fmd_hc_injw")
_HC_OPS: dict[tuple, Any] = {}


def fused_moe_decode_hc_mode(decoder_layer: Any) -> str | None:
    """'combine_mix', 'combine_only', or None when FUSED_MOE_DECODE_FUSE_HC is not armed."""
    return getattr(decoder_layer, _HC_MODE_ATTR, None)


def _layer_hc(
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
    h_prev,
    prev_inj,
    *hc_weights,
    n_ranks,
    topk,
    expert_parallel,
    max_tokens,
    shared_gated=True,
    routed_scale=1.0,
    fold="kernel",
    routed_min=0,
    routed_pipe=False,
    adaptive_tile32=False,
    ar2d_min=0,
    ar2d_any16=False,
    exact_width=False,
    padding_mask=False,
    vmem_fit_ring=False,
    hc_mode="combine_mix",
    hc_branches=4,
    hc_lowrank_pad=384,
    hc_eps=1e-6,
    hc_next_inject=True,
):
    """Per-rank body of the HC-fused MoE decode op: Pallas kernel up to
    `max_tokens`, GMM MoE + pure-JAX HC fallback above (same graph signature)."""
    start = rank[0, 1] if expert_parallel else None
    if x.shape[0] > max_tokens:
        if padding_mask:
            keep = (jnp.arange(x.shape[0]) < rank[0, 2])[:, None]
            x = jnp.where(keep, x, jnp.zeros_like(x))
            tw = jnp.where(keep, tw, jnp.zeros_like(tw))
        moe_out = _gmm_layer(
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
        if hc_mode == "combine_only":
            return hc_combine_jax(h_prev, moe_out, prev_inj, branches=hc_branches)
        hc_w, hc_down, hc_up_t = hc_weights[0], hc_weights[1], hc_weights[2]
        hc_injw = hc_weights[3] if hc_next_inject else None
        mixed, h_next, next_inj = hc_combine_mix_jax(
            h_prev,
            moe_out,
            prev_inj,
            hc_w,
            hc_down,
            hc_up_t,
            hc_injw,
            branches=hc_branches,
            eps=hc_eps,
        )
        return (mixed, h_next, next_inj) if hc_next_inject else (mixed, h_next)

    m = x.shape[0] + (-x.shape[0]) % 16
    routed_cand = (
        (
            (ROUTED_BLOCK, routed_tile_rows(m), "table", True, routed_pipe, adaptive_tile32)
            if (routed_pipe or adaptive_tile32)
            else (ROUTED_BLOCK, routed_tile_rows(m))
        )
        if fold != "off" and 0 < routed_min <= m
        else None
    )
    routed = routed_cand if routed_cand is not None and m % ROUTED_BLOCK == 0 else None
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
        ar2d_any16=ar2d_any16,
        exact_width=exact_width,
        valid_rows=padding_mask,
        vmem_fit_ring=True,
        hc_config=(hc_mode, hc_branches, hc_lowrank_pad, hc_eps, hc_next_inject),
        hc_args=(h_prev, prev_inj, *hc_weights),
    )


def _build_hc_op(
    mesh,
    n_ranks: int,
    topk: int,
    expert_parallel: bool,
    max_tokens: int,
    shared_gated: bool,
    routed_scale: float,
    padding_mask: bool,
    hc_mode: str,
    hc_branches: int,
    hc_lowrank_pad: int,
    hc_eps: float,
    hc_next_inject: bool,
):
    fold = envs.FUSED_MOE_DECODE_KERNEL_FOLD
    routed_min = envs.FUSED_MOE_DECODE_KERNEL_ROUTED_MIN_TOKENS
    routed_pipe = envs.FUSED_MOE_DECODE_KERNEL_ROUTED_PIPE
    adaptive_tile32 = envs.FUSED_MOE_DECODE_KERNEL_ADAPTIVE_TILE32
    ar2d_min = envs.FUSED_MOE_DECODE_KERNEL_AR2D_MIN_TOKENS
    ar2d_any16 = envs.FUSED_MOE_DECODE_KERNEL_AR2D_ANY16
    exact_width = envs.FUSED_MOE_DECODE_EXACT_WIDTH
    vmem_fit_ring = envs.FUSED_MOE_DECODE_KERNEL_VMEM_FIT_RING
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
        routed_pipe,
        adaptive_tile32,
        ar2d_min,
        ar2d_any16,
        exact_width,
        padding_mask,
        vmem_fit_ring,
        hc_mode,
        hc_branches,
        hc_lowrank_pad,
        hc_eps,
        hc_next_inject,
    )
    op = _HC_OPS.get(key)
    if op is not None:
        return op
    spec = PartitionSpec(EP_AXIS_NAME)
    rep = PartitionSpec()
    local = functools.partial(
        _layer_hc,
        n_ranks=n_ranks,
        topk=topk,
        expert_parallel=expert_parallel,
        max_tokens=max_tokens,
        shared_gated=shared_gated,
        routed_scale=routed_scale,
        fold=fold,
        routed_min=routed_min,
        routed_pipe=routed_pipe,
        adaptive_tile32=adaptive_tile32,
        ar2d_min=ar2d_min,
        ar2d_any16=ar2d_any16,
        exact_width=exact_width,
        padding_mask=padding_mask,
        vmem_fit_ring=vmem_fit_ring,
        hc_mode=hc_mode,
        hc_branches=hc_branches,
        hc_lowrank_pad=hc_lowrank_pad,
        hc_eps=hc_eps,
        hc_next_inject=hc_next_inject,
    )
    # Per-rank MoE operands (sharded on axis 0) + replicated gate + sharded tw/ti/rank
    # + replicated HC inputs/weights (identical on every TP rank).
    base_in = (spec,) * 9 + (rep, spec, spec, spec)
    name = f"pallas::fused_moe_decode_hc_{hc_mode}" + (
        f"_{len(_HC_OPS)}" if _HC_OPS else ""
    )

    if hc_mode == "combine_only":
        in_specs = base_in + (rep, rep)
        out_specs = rep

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
            h_prev: jax.Array,
            prev_inj: jax.Array,
        ) -> jax.Array:
            body = jax.shard_map(
                lambda *a: local(a[12], *a[:12], a[13], a[14]),
                mesh=mesh,
                in_specs=in_specs,
                out_specs=out_specs,
                check_vma=False,
            )
            return body(
                x, w1, w2, w1_scale, w2_scale,
                shared_w1, shared_w1_scale, shared_w2, shared_w2_scale,
                shared_gate_weight, tw, ti.astype(jnp.int32), rank,
                h_prev, prev_inj,
            )

        op = jax_op(name, fn, mesh=mesh, input_partition_specs=in_specs, output_partition_specs=out_specs)
        op.register_fake(lambda x, *a: torch.empty_like(a[12]))
    elif hc_next_inject:
        in_specs = base_in + (rep, rep, rep, rep, rep, rep)
        out_specs = (rep, rep, rep)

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
            h_prev: jax.Array,
            prev_inj: jax.Array,
            hc_w: jax.Array,
            hc_down: jax.Array,
            hc_up_t: jax.Array,
            hc_injw: jax.Array,
        ) -> tuple[jax.Array, jax.Array, jax.Array]:
            body = jax.shard_map(
                lambda *a: local(a[12], *a[:12], a[13], a[14], a[15], a[16], a[17], a[18]),
                mesh=mesh,
                in_specs=in_specs,
                out_specs=out_specs,
                check_vma=False,
            )
            return body(
                x, w1, w2, w1_scale, w2_scale,
                shared_w1, shared_w1_scale, shared_w2, shared_w2_scale,
                shared_gate_weight, tw, ti.astype(jnp.int32), rank,
                h_prev, prev_inj, hc_w, hc_down, hc_up_t, hc_injw,
            )

        op = jax_op(name, fn, mesh=mesh, input_partition_specs=in_specs, output_partition_specs=out_specs)
        op.register_fake(lambda x, *a: (torch.empty_like(x), torch.empty_like(a[12]), torch.empty_like(a[13])))
    else:
        in_specs = base_in + (rep, rep, rep, rep, rep)
        out_specs = (rep, rep)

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
            h_prev: jax.Array,
            prev_inj: jax.Array,
            hc_w: jax.Array,
            hc_down: jax.Array,
            hc_up_t: jax.Array,
        ) -> tuple[jax.Array, jax.Array]:
            body = jax.shard_map(
                lambda *a: local(a[12], *a[:12], a[13], a[14], a[15], a[16], a[17]),
                mesh=mesh,
                in_specs=in_specs,
                out_specs=out_specs,
                check_vma=False,
            )
            return body(
                x, w1, w2, w1_scale, w2_scale,
                shared_w1, shared_w1_scale, shared_w2, shared_w2_scale,
                shared_gate_weight, tw, ti.astype(jnp.int32), rank,
                h_prev, prev_inj, hc_w, hc_down, hc_up_t,
            )

        op = jax_op(name, fn, mesh=mesh, input_partition_specs=in_specs, output_partition_specs=out_specs)
        op.register_fake(lambda x, *a: (torch.empty_like(x), torch.empty_like(a[12])))

    _HC_OPS[key] = op
    return op


def _pack_hc_weights(next_hc: Any, branches: int, hidden: int, next_inject: bool):
    """Pre-pack next_hc's weights into contiguous owned buffers for HBM DMA
    (no torch views -> zero per-step execute_as_strided copies)."""
    # hc_norm.weight [branches * H] -> [16, H] BF16 (16-sublane BF16 tile aligned)
    w_raw = next_hc.hc_norm.weight.data.reshape(branches, hidden)
    hc_w = torch.zeros((16, hidden), dtype=torch.bfloat16, device=w_raw.device)
    hc_w[:branches].copy_(w_raw)

    # down [lowrank, branches * H] -> [branches, lowrank_pad, H] BF16
    down_raw = next_hc.input_mix_weight_down.weight.data
    lowrank = int(down_raw.shape[0])
    lr_pad = _hc_lowrank_pad(lowrank)
    hc_down = torch.zeros(
        (branches, lr_pad, hidden), dtype=torch.bfloat16, device=down_raw.device
    )
    hc_down[:, :lowrank, :].copy_(
        down_raw.reshape(lowrank, branches, hidden).transpose(0, 1)
    )

    # up [branches * H, lowrank] -> [branches, lowrank_pad, H] BF16
    up_raw = next_hc.input_mix_weight_up.weight.data
    hc_up_t = torch.zeros(
        (branches, lr_pad, hidden), dtype=torch.bfloat16, device=up_raw.device
    )
    hc_up_t[:, :lowrank, :].copy_(
        up_raw.reshape(branches, hidden, lowrank).transpose(1, 2)
    )

    # Fresh host-round-trip-free owned contiguous tensors (created via torch.zeros).
    if not next_inject:
        return lr_pad, (hc_w, hc_down, hc_up_t)

    # block_inject_weight [branches, branches * H] -> [branches (src b), 16 (dst j), H]
    inj_raw = next_hc.block_inject_weight.weight.data
    hc_injw = torch.zeros(
        (branches, 16, hidden), dtype=torch.bfloat16, device=inj_raw.device
    )
    hc_injw[:, :branches, :].copy_(
        inj_raw.reshape(branches, branches, hidden).transpose(0, 1)
    )
    return lr_pad, (hc_w, hc_down, hc_up_t, hc_injw)


def _hc_eligible(next_hc: Any, branches: int, hidden: int) -> bool:
    if next_hc is None:
        return False
    cfg = getattr(next_hc, "config", None)
    if not getattr(cfg, "hc_per_branch_norm", False):
        return False
    if getattr(next_hc, "hc_count", 0) != branches or getattr(next_hc, "hidden_size", 0) != hidden:
        return False
    w = getattr(getattr(next_hc, "hc_norm", None), "weight", None)
    down = getattr(getattr(next_hc, "input_mix_weight_down", None), "weight", None)
    up = getattr(getattr(next_hc, "input_mix_weight_up", None), "weight", None)
    if w is None or down is None or up is None:
        return False
    if w.dtype != torch.bfloat16 or down.dtype != torch.bfloat16 or up.dtype != torch.bfloat16:
        return False
    if hasattr(next_hc, "block_inject_weight"):
        iw = getattr(next_hc.block_inject_weight, "weight", None)
        if iw is None or iw.dtype != torch.bfloat16:
            return False
    return True


def arm_fused_moe_decode_hc(model: torch.nn.Module) -> int:
    """Arm FUSED_MOE_DECODE_FUSE_HC on eligible Qwen4ExpDecoderLayer modules of
    the target model (after arm_fused_moe_decode has armed their MoE runners)."""
    if not (envs.FUSED_MOE_DECODE_KERNEL and envs.FUSED_MOE_DECODE_FUSE_HC):
        return 0
    if envs.FUSED_MOE_DECODE_KERNEL_FOLD == "off":
        logger.info("FUSED_MOE_DECODE_FUSE_HC skipped: requires FUSED_MOE_DECODE_KERNEL_FOLD != off")
        return 0
    backbone = getattr(model, "model", None)
    layers = getattr(backbone, "layers", None)
    stage = getattr(backbone, "stage", None)
    if layers is None or stage is None:
        return 0
    stage_list = list(stage)
    try:
        mesh = build_ep_mesh()
    except Exception:
        return 0
    n_ranks = mesh.shape[EP_AXIS_NAME]
    max_tokens = envs.FUSED_MOE_DECODE_KERNEL_MAX_TOKENS
    armed_cmix = 0
    armed_comb = 0
    for pos, idx in enumerate(stage_list):
        dec = layers[idx]
        mlp = getattr(dec, "mlp", None)
        mlp_hc = getattr(dec, "mlp_hyper_connection", None)
        runner = getattr(mlp, "experts", None)
        if (
            mlp is None
            or mlp_hc is None
            or runner is None
            or not getattr(runner, _RUNNER_ARMED_ATTR, False)
            or getattr(mlp, "replicate_shared_expert", False)
            or getattr(runner, "_fse_fuse_gate", False)
            or getattr(runner, "do_naive_dispatch_combine", False)
            or getattr(runner, "routed_input_transform", None) is not None
            or getattr(runner, "routed_output_transform", None) is not None
            or int(getattr(runner.moe_config, "pcp_size", 1)) != 1
            or not hasattr(mlp_hc, "block_inject_weight")
        ):
            continue
        layer = runner.routed_experts
        qm = runner._quant_method
        branches = int(mlp_hc.hc_count)
        hidden = int(mlp_hc.hidden_size)
        if hidden % 512 or branches != 4:
            continue
        if pos + 1 < len(stage_list):
            following = layers[stage_list[pos + 1]]
            if getattr(following, "ple", None) is None:
                hc_mode = "combine_mix"
                next_hc = getattr(following, "attn_hyper_connection", None)
            else:
                hc_mode = "combine_only"
                next_hc = None
        elif getattr(backbone, "last_stage", False):
            hc_mode = "combine_mix"
            next_hc = getattr(backbone, "hyper_connection_mixer", None)
        else:
            hc_mode = "combine_only"
            next_hc = None

        if hc_mode == "combine_mix" and not _hc_eligible(next_hc, branches, hidden):
            hc_mode = "combine_only"
            next_hc = None

        next_inject = bool(next_hc is not None and hasattr(next_hc, "block_inject_weight"))
        if hc_mode == "combine_mix":
            lr_pad, packed = _pack_hc_weights(next_hc, branches, hidden, next_inject)
            eps = float(next_hc.hc_norm.variance_epsilon)
            buf_names = _HC_BUFFERS_CMIX_INJ if next_inject else _HC_BUFFERS_CMIX
            for bname, buf in zip(buf_names, packed):
                layer.register_buffer(bname, buf, persistent=False)
        else:
            lr_pad = 0
            eps = 1e-6

        shared_gated = bool(
            getattr(runner, "_fmd_shared_gated", getattr(mlp, "shared_expert_gate", None) is not None)
        )
        routed_scale = float(getattr(runner, "_fmd_routed_scale", 1.0))
        expert_parallel = bool(runner.moe_config.moe_parallel_config.use_ep)
        padding_mask = fused_moe_decode_masks_padding(qm)
        op = _build_hc_op(
            mesh,
            n_ranks,
            layer.moe_config.experts_per_token,
            expert_parallel,
            max_tokens,
            shared_gated,
            routed_scale,
            padding_mask,
            hc_mode,
            branches,
            lr_pad,
            eps,
            next_inject,
        )
        setattr(dec, _HC_OP_ATTR, op)
        setattr(dec, _HC_MODE_ATTR, hc_mode)
        setattr(dec, _HC_NEXT_INJ_ATTR, next_inject)
        setattr(dec, _HC_BRANCHES_ATTR, branches)
        if hc_mode == "combine_mix":
            armed_cmix += 1
        else:
            armed_comb += 1
    total = armed_cmix + armed_comb
    if total:
        logger.info(
            "Armed FUSED_MOE_DECODE_FUSE_HC on %d layers (%d combine_mix, %d combine_only, up to %d tokens)",
            total,
            armed_cmix,
            armed_comb,
            max_tokens,
        )
    return total


def fused_moe_decode_hc(
    decoder_layer: Any,
    x: torch.Tensor,
    h_prev: torch.Tensor,
    prev_inj: torch.Tensor,
):
    """Run armed MoE + fused HC epilogue on `decoder_layer`.

    Returns:
      - combine_only: h_next [T, hc*H]
      - combine_mix (next_inject=True): (next_mixed [T, H], (h_next [T, hc*H], next_inj [T, hc]))
      - combine_mix (next_inject=False): (next_mixed [T, H], (h_next [T, hc*H], None))
    """
    from vllm_torchtpu.layers.adapter import moe_routing

    runner = decoder_layer.mlp.experts
    layer = runner.routed_experts
    qm = runner._quant_method
    if runner.gate is not None:
        router_logits, _ = runner.gate(x)
    else:
        router_logits, _ = decoder_layer.mlp.gate(x)
    topk_weights, topk_ids = moe_routing.route(layer, x, router_logits)
    if envs.TPU_MOE_SKIP_PADDED_TOKENS and not fused_moe_decode_masks_padding(qm):
        topk_ids, topk_weights = token_padding.zero_routing_weights_for_padding(
            topk_ids, topk_weights, is_local_tensor=False
        )
    shared_w1, shared_w1_scale, shared_w2, shared_w2_scale, shared_gate_weight = (
        getattr(layer, name) for name in _SHARED_BUFFERS
    )
    rank = _RANK_BUFFER
    if fused_moe_decode_masks_padding(qm):
        count = token_padding.local_valid_count(x.shape[0])
        rank = torch.cat([rank, count.view(1, 1)], dim=1)
    op = getattr(decoder_layer, _HC_OP_ATTR)
    hc_mode = getattr(decoder_layer, _HC_MODE_ATTR)
    next_inject = getattr(decoder_layer, _HC_NEXT_INJ_ATTR)
    if hc_mode == "combine_only":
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
            h_prev,
            prev_inj,
        )
    buf_names = _HC_BUFFERS_CMIX_INJ if next_inject else _HC_BUFFERS_CMIX
    hc_bufs = tuple(getattr(layer, name) for name in buf_names)
    res = op(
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
        h_prev,
        prev_inj,
        *hc_bufs,
    )
    if next_inject:
        mixed, h_next, next_inj = res
        return mixed, (h_next, next_inj)
    mixed, h_next = res
    return mixed, (h_next, None)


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
    if armed and envs.FUSED_MOE_DECODE_FUSE_HC:
        arm_fused_moe_decode_hc(model_runner.model)
    # Read the attribute, not the runner's `_async_drafter` property: that
    # property asserts a drafter exists, so it raises for runs without
    # speculative decoding instead of returning a default.
    drafter = getattr(model_runner, "drafter", None)
    draft = getattr(drafter, "draft_model", None) or getattr(drafter, "model", None)
    if isinstance(draft, torch.nn.Module) and draft is not model_runner.model:
        armed += arm_fused_moe_decode(draft, "draft model")
    return armed
