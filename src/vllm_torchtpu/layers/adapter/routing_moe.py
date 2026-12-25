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
"""Torch bridge for tokamax's routing MoE kernel (TPU_USE_ROUTING_MOE=1).

tokamax's routing_moe (tokamax/_src/ops/experimental/routing_moe) all-gathers
the tokens over the EP axis; each device then gathers its experts' token rows
by index and runs gate/up and down. The results are combined by remote scatter
when additional_config["tpu_moe_remote_scatter"] is set, and as the kernel's
default plan picks otherwise:

- remote scatter: each result row goes straight to the device that owns the
  token, which sums the token's top-k rows weighted by the routing weights;
- local mode: each device sums its experts' rows into a partial result for
  every token, and a reduce-scatter combines the partial results.

That is for devices holding their own tokens. When every device holds the
same tokens (DP = 1 without MoE SP), local mode all-reduces the partial
results, and remote scatter is refused.

The experts are picked before the op by the shared router
(moe_routing.route). The whole layer is one op over the EP mesh that takes
this rank's tokens and returns this rank's tokens, built at weight load.

The experts may be FP8 (`float8_e4m3fn`) or FP4 (`float4_e2m1fn`, from
`MOE_REQUANTIZE_WEIGHT_DTYPE=fp4`), both K-major [E, K, N] with fp32 K-block
scales [E, K // block, 1, N]: the layout the GMM path already stores, so the
layer's parameters (and the buffers Raiden weight sync writes into) are
handed to the kernel unchanged. torch carries FP4 as `float4_e2m1fn_x2`
[E, K, N // 2]; the torch_tpu bridge hands JAX the logical `float4_e2m1fn`
[E, K, N]. On TPU v7+ the kernel feeds FP4 weights FP8 activations (W4A8);
for FP4 the activation quantization block defaults to the GMM path's
`min(512, block)` so both kernels round the activations the same way.
"""

import functools
from typing import Any

import jax
import jax.numpy as jnp
import torch
from tokamax._src.ops.experimental.routing_moe.common import spec as tk_spec
from tokamax._src.ops.experimental.routing_moe.gmm import plan as tk_gmm_plan
from tokamax._src.ops.experimental.routing_moe.layer import modular as tk_modular
from tokamax._src.ops.experimental.routing_moe.layer import plan as tk_plan
from tokamax._src.ops.experimental.routing_moe.layer import spec as tk_moe_spec
from torch.tpu import pallas
from vllm.config import get_current_vllm_config_or_none

import vllm_torchtpu.envs as envs
from vllm_torchtpu.additional_config_flags import (
    MOE_REMOTE_SCATTER_KEY,
    additional_config_bool,
    routing_moe_gmm_vmem_fraction,
)
from vllm_torchtpu.distributed.ep_mesh import (
    EP_AXIS_NAME,
    build_ep_mesh,
    ep_mesh_index,
    ep_rank_order,
)
from vllm_torchtpu.layers.adapter import token_padding
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

ROUTING_MOE_OP_NAME = "pallas::routing_moe"

# The attribute prebuild's op is recorded under, on the quant method that owns
# the layer (one per MoE layer).
ROUTING_MOE_OP_ATTR = "_routing_moe_op"

# The layer buffer holding this rank's index in the EP mesh. The kernel takes
# it as data: `lax.axis_index` lowers to `partition-id`, which torch_tpu's
# jax.export bridge rejects.
ROUTING_MOE_EP_SHARD_IDX_ATTR = "routing_moe_ep_shard_idx"

FP8_WEIGHT_DTYPE = jnp.dtype(jnp.float8_e4m3fn)
FP4_WEIGHT_DTYPE = jnp.dtype(jnp.float4_e2m1fn)

# The kernel's weight dtype for each torch expert-weight dtype it serves.
_KERNEL_WEIGHT_DTYPES = {
    torch.float8_e4m3fn: FP8_WEIGHT_DTYPE,
    torch.float4_e2m1fn_x2: FP4_WEIGHT_DTYPE,
}

# The block size _moe_spec assumes when the caller does not say (the FP8
# requantization default).
_DEFAULT_SPEC_BLOCK_SIZE = 128


def routing_moe_supported(owner: Any) -> bool:
    """Whether prebuild_routing_moe armed this layer's quant method."""
    return getattr(owner, ROUTING_MOE_OP_ATTR, None) is not None


def unsupported_reason(layer) -> str | None:
    """Why this integration can't run the layer, or None if it can.

    Only what the integration itself doesn't handle; routing is the shared
    router's, and the kernel raises for what it doesn't support.
    """
    if not layer.moe_config.moe_parallel_config.use_ep:
        return "the experts are not expert-parallel"
    if layer.moe_config.pcp_size > 1:
        return "prefill context parallelism isn't wired up here"
    if layer.moe_config.skip_final_all_reduce:
        return "the model reduces the MoE output itself"
    return None


def _relabel_table(order: tuple[int, ...], local_experts: int) -> list[int]:
    """Kernel expert id of each global expert id.

    Mesh index m holds the experts of EP rank order[m], and the kernel reads
    expert id e as mesh index e // local_experts.
    """
    index = {rank: m for m, rank in enumerate(order)}
    return [
        index[g // local_experts] * local_experts + g % local_experts
        for g in range(len(order) * local_experts)
    ]


def _moe_spec(
    mesh,
    activation: str,
    use_sp: bool,
    weight_dtype: jnp.dtype = FP8_WEIGHT_DTYPE,
    block_size: int = _DEFAULT_SPEC_BLOCK_SIZE,
):
    """tokamax's layer spec, which fixes the operands' partition specs.

    Only the partition specs are read, and they depend on the mesh, the token
    layout and the scales' rank (one K block per spec weight, so a w2 scale
    is never split over a TP axis); the weight dtype and K block are the
    layer's own so the spec describes the operands it is built for.
    """

    # Workaround until routing moe is exposed as torch-tpu op in tokamax.
    ep = mesh.shape[EP_AXIS_NAME]
    size = block_size

    def weight(out_size: int, *, fused_gate_up: bool):
        return tk_spec.WeightSpec(
            group_size=ep,
            in_size=size,
            out_size=out_size,
            dtype=jnp.dtype(weight_dtype),
            quant=tk_spec.SubchannelQuantSpec(
                block_size=size, is_replicated_scale=False
            ),
            has_bias=False,
            fused_gate_up=fused_gate_up,
        )

    return tk_moe_spec.RoutingMoESpec.create(
        x=tk_spec.ActivationSpec(
            row_size=ep, col_size=size, dtype=jnp.dtype(jnp.bfloat16), quant=None
        ),
        topk=1,
        w1=weight(2 * size, fused_gate_up=True),
        w2=weight(size, fused_gate_up=False),
        activation=activation,
        mesh=mesh,
        ep_axis=EP_AXIS_NAME,
        tp_axis=None,
        use_sp=use_sp,
        reduce_output=True,
    )


def _moe_fn(mesh, spec, moe_plan, mesh_expert_order: tuple[int, ...] | None):
    """The JAX function _build_op exports, on global operands laid out by
    spec's partition specs."""
    ep = mesh.shape[EP_AXIS_NAME]

    # Every operand is annotated jax.Array: torch_tpu infers static argnums
    # from the signature and refuses an unannotated one.
    def moe(
        x: jax.Array,
        topk_weights: jax.Array,
        topk_ids: jax.Array,
        w1: jax.Array,
        w2: jax.Array,
        w1_scale: jax.Array,
        w2_scale: jax.Array,
        ep_shard_idx: jax.Array,
    ) -> jax.Array:
        if mesh_expert_order is not None:
            relabel = _relabel_table(mesh_expert_order, w1.shape[0] // ep)
            topk_ids = jnp.asarray(relabel, jnp.int32)[topk_ids]
        return tk_modular.routing_moe(
            x,
            topk_weights,
            topk_ids,
            w1,
            w2,
            w1_scale,
            w2_scale,
            None,
            None,
            mesh=mesh,
            activation=spec.activation,
            tp_axis=spec.tp_axis,
            ep_axis=spec.ep_axis,
            use_sp=spec.use_sp,
            reduce_output=spec.reduce_output,
            plan=moe_plan,
            ep_shard_idx=ep_shard_idx,
        )

    return moe


def _moe_plan(
    remote_scatter: bool,
    vmem_fraction: float | None,
    x_quant_block_size: int | None = None,
    w4a16: bool = False,
):
    """The kernel's plan: remote scatter, the routing_gmm VMEM budget and the
    activation numerics when asked for, None to leave every choice to
    tokamax."""
    gmm_fields: dict[str, Any] = {}
    if vmem_fraction is not None:
        gmm_fields.update(vmem_usage_fraction=vmem_fraction)
    if w4a16:
        # bf16 into the MXU for both projections: no activation quantization.
        gmm_fields.update(matmul_dtype=jnp.bfloat16, w2_matmul_dtype=jnp.bfloat16)
    elif x_quant_block_size is not None:
        gmm_fields.update(x_quant_block_size=x_quant_block_size)
    gmm_plan = tk_gmm_plan.RoutingGmmPlan(**gmm_fields) if gmm_fields else None
    if not remote_scatter and gmm_plan is None:
        return None
    return tk_plan.RoutingMoEPlan(
        remote_scatter=True if remote_scatter else None, gmm_plan=gmm_plan
    )


@functools.cache
def _build_op(
    mesh,
    activation: str,
    mesh_expert_order: tuple[int, ...] | None,
    remote_scatter: bool,
    use_sp: bool,
    vmem_fraction: float | None,
    weight_dtype: jnp.dtype = FP8_WEIGHT_DTYPE,
    block_size: int = _DEFAULT_SPEC_BLOCK_SIZE,
    x_quant_block_size: int | None = None,
    w4a16: bool = False,
):
    moe_plan = _moe_plan(remote_scatter, vmem_fraction, x_quant_block_size, w4a16)
    spec = _moe_spec(mesh, activation, use_sp, weight_dtype, block_size)
    # A distinct name per configuration (the mesh and the expert order are the
    # process's EP group's): ops registered under one name share a dispatch
    # entry.
    scatter = "remote" if remote_scatter else "local"
    tokens = "sp" if use_sp else "replicated"
    # An op name can't hold "." or "-": 0.8 reads "_vmem0p8".
    vmem = (
        ""
        if vmem_fraction is None
        else "_vmem" + repr(vmem_fraction).replace(".", "p").replace("-", "m")
    )
    name = f"{ROUTING_MOE_OP_NAME}_{activation}_{scatter}_{tokens}{vmem}"
    if weight_dtype != FP8_WEIGHT_DTYPE:
        lhs = "a16" if w4a16 else f"xq{x_quant_block_size or 0}"
        name += f"_{jnp.dtype(weight_dtype).name}_b{block_size}_{lhs}"
    op = pallas.jax_op(
        name,
        _moe_fn(mesh, spec, moe_plan, mesh_expert_order),
        mesh=mesh,
        input_partition_specs=(
            spec.act_pspec,  # x
            spec.act_pspec,  # topk_weights
            spec.act_pspec,  # topk_ids
            spec.w1_pspec,
            spec.w2_pspec,
            spec.w1_scale_pspec,
            spec.w2_scale_pspec,
            spec.ep_shard_idx_pspec,
        ),
        output_partition_specs=spec.out_pspec,
    )

    # The op returns the rows it was given, so the output shape is known
    # without exporting.
    def _fake(x, *_args, **_kwargs):
        return torch.empty_like(x)

    op.register_fake(_fake)
    return op


def _refusal(reason: str) -> ValueError:
    return ValueError(
        f"routing_moe can't run this MoE layer: {reason}. "
        "Unset TPU_USE_ROUTING_MOE to use another MoE kernel."
    )


def _weight_format(layer) -> tuple[jnp.dtype, int]:
    """The kernel weight dtype and the K block of the layer's scales.

    Both experts must share the dtype and the block, with fp32 scales
    [E, K // block, 1, N] (K is the second axis of both the FP8 and the
    packed-FP4 torch weight).
    """
    dtypes = {layer.w13_weight.dtype, layer.w2_weight.dtype}
    if len(dtypes) != 1:
        raise _refusal(f"the experts mix dtypes {sorted(map(str, dtypes))}")
    (torch_dtype,) = dtypes
    weight_dtype = _KERNEL_WEIGHT_DTYPES.get(torch_dtype)
    if weight_dtype is None:
        raise _refusal(f"its {torch_dtype} experts aren't FP8 or FP4")
    blocks = set()
    for name in ("w13", "w2"):
        weight = getattr(layer, f"{name}_weight")
        scale = getattr(layer, f"{name}_weight_scale_inv", None)
        if scale is None or scale.ndim != 4 or scale.shape[2] != 1:
            raise _refusal(
                f"{name} needs [E, K // block, 1, N] scales, got "
                f"{None if scale is None else tuple(scale.shape)}"
            )
        if scale.dtype != torch.float32:
            raise _refusal(f"{name} scales are {scale.dtype}, not float32")
        size_k, num_blocks = weight.shape[1], scale.shape[1]
        if num_blocks <= 0 or size_k % num_blocks:
            raise _refusal(
                f"{name} K={size_k} doesn't split into {num_blocks} scale blocks"
            )
        if num_blocks > 1:
            blocks.add(size_k // num_blocks)
    if len(blocks) > 1:
        raise _refusal(f"w13 and w2 use different scale blocks {sorted(blocks)}")
    # Per-channel scales (one block per row) have no K block of their own; the
    # spec then keeps the FP8 default.
    block = blocks.pop() if blocks else _DEFAULT_SPEC_BLOCK_SIZE
    return weight_dtype, block


def _fp4_lhs_settings(block_size: int) -> tuple[int | None, bool]:
    """(activation quantization block, W4A16) for FP4 experts.

    Mirrors the GMM path: MOE_FP4_QUANTIZE_LHS=1 quantizes the activations to
    FP8 in min(512, weight block) blocks (W4A8); otherwise they stay bf16.
    """
    if not envs.MOE_FP4_QUANTIZE_LHS:
        return None, True
    return _x_quant_block_override() or min(512, block_size), False


def _x_quant_block_override() -> int | None:
    return envs.TPU_ROUTING_MOE_X_QUANT_BLOCK_SIZE or None


def prebuild_routing_moe(layer, activation: str) -> Any | None:
    """Build the routing MoE op for one layer, or None if TPU_USE_ROUTING_MOE is
    off. Raises for a layer it can't run rather than falling back to another
    backend.

    Called from process_weights_after_loading: resolving the mesh gathers from
    every rank, which a compiled forward can't do.
    """
    if not envs.TPU_USE_ROUTING_MOE:
        return None
    reason = unsupported_reason(layer)
    if reason is not None:
        raise _refusal(reason)
    mesh = build_ep_mesh()
    order = ep_rank_order()
    if mesh is None or order is None:
        raise _refusal("there is no EP group")
    ep = mesh.shape[EP_AXIS_NAME]
    local_experts = layer.w13_weight.shape[0]
    if layer.global_num_experts != local_experts * ep:
        raise _refusal(
            f"{layer.global_num_experts} experts don't split evenly over "
            f"{ep} EP ranks of {local_experts}"
        )
    # tokamax's use_sp=False means every device holds the same tokens, which
    # is so only at DP = 1 without MoE SP. Otherwise each device's rows count
    # as its own: at DP > 1 a TP group's ranks pass the same rows, and each
    # rank's copy is computed.
    moe_config = layer.moe_config
    use_sp = moe_config.dp_size > 1 or moe_config.is_sequence_parallel
    vllm_config = get_current_vllm_config_or_none()
    remote_scatter = additional_config_bool(vllm_config, MOE_REMOTE_SCATTER_KEY)
    vmem_fraction = routing_moe_gmm_vmem_fraction(vllm_config)
    if remote_scatter and not use_sp:
        raise _refusal(
            f"additional_config[{MOE_REMOTE_SCATTER_KEY!r}] needs each device to "
            "hold its own tokens (TPU_MOE_SEQUENCE_PARALLEL or DP > 1)"
        )

    weight_dtype, block_size = _weight_format(layer)
    if weight_dtype == FP4_WEIGHT_DTYPE:
        x_quant_block_size, w4a16 = _fp4_lhs_settings(block_size)
    else:
        x_quant_block_size, w4a16 = _x_quant_block_override(), False

    layer.register_buffer(
        ROUTING_MOE_EP_SHARD_IDX_ATTR,
        torch.tensor(
            [ep_mesh_index()], dtype=torch.int32, device=layer.w13_weight.device
        ),
        persistent=False,
    )
    order = tuple(order)
    logger.info_once(
        "[MoE]: routing_moe over %d devices, %d experts each, %s tokens; %s "
        "scatter; routing_gmm VMEM fraction %s; %s experts, block %d, %s.",
        ep,
        local_experts,
        "per-device" if use_sp else "replicated",
        "remote" if remote_scatter else "default",
        "default" if vmem_fraction is None else vmem_fraction,
        weight_dtype.name,
        block_size,
        "bf16 activations"
        if w4a16
        else f"activation quant block {x_quant_block_size or 'default'}",
    )
    return _build_op(
        mesh,
        activation,
        None if order == tuple(range(ep)) else order,
        remote_scatter,
        use_sp,
        vmem_fraction,
        weight_dtype,
        block_size,
        x_quant_block_size,
        w4a16,
    )


def routing_moe(
    owner: Any,
    layer,
    hidden_states: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
) -> torch.Tensor:
    """Run one MoE layer through the routing MoE op prebuild recorded on
    `owner`, the layer's quant method.

    hidden_states [tokens, hidden] and the router's topk_weights and topk_ids
    [tokens, topk] (global expert ids) are this rank's; the layer holds this
    rank's experts, w13 [E, H, 2I] (gate | up) and w2 [E, I, H], and their
    scales [E, blocks, 1, N]. Returns this rank's [tokens, hidden].
    """

    # Zero out the weights of padded tokens so the kernel can skip them.
    if envs.TPU_MOE_SKIP_PADDED_TOKENS:
        topk_ids, topk_weights = token_padding.zero_routing_weights_for_padding(
            topk_ids,
            topk_weights,
            is_local_tensor=True,
            is_sequence_parallel=layer.moe_config.is_sequence_parallel,
        )
    op = getattr(owner, ROUTING_MOE_OP_ATTR)
    return op(
        hidden_states,
        topk_weights,
        topk_ids.to(torch.int32),
        layer.w13_weight,
        layer.w2_weight,
        layer.w13_weight_scale_inv,
        layer.w2_weight_scale_inv,
        getattr(layer, ROUTING_MOE_EP_SHARD_IDX_ATTR),
    )
