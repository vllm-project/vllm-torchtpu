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
"""

import contextlib
import functools
from typing import Any, cast

import jax
import jax.numpy as jnp
import torch
from tokamax._src.ops.experimental.routing_moe.common import (
    extended_tpu_info as tk_extended_tpu_info,
)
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
from vllm_torchtpu.kernels.routing_moe import (
    dequant_input_pack as _dequant_input_pack,
)
from vllm_torchtpu.kernels.routing_moe import (
    dequant_input_pack_kernel as _dequant_input_pack_kernel,  # noqa: F401
)
from vllm_torchtpu.kernels.routing_moe import (
    make_sparse_output_reduce_kernel as _make_sparse_output_reduce_kernel,
)
from vllm_torchtpu.layers.adapter import token_padding
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

ROUTING_MOE_OP_NAME = "pallas::routing_moe"

# The attribute prebuild's op is recorded under, on the quant method that owns
# the layer (one per MoE layer).
ROUTING_MOE_OP_ATTR = "_routing_moe_op"
ROUTING_MOE_DQ_OP_NAME = "pallas::routing_moe_dequant"
ROUTING_MOE_DQ_OP_ATTR = "_routing_moe_dq_op"

# Active (h_q_tok, h_scale_tok) stack pushed around mlp.experts when
# TPU_MOE_DEQUANT_TO_COMPACT=1 skips eager BF16 dequantization.
_ACTIVE_MOE_PREQUANT: list[tuple[torch.Tensor, torch.Tensor]] = []

# The layer buffer holding this rank's index in the EP mesh. The kernel takes
# it as data: `lax.axis_index` lowers to `partition-id`, which torch_tpu's
# jax.export bridge rejects.
ROUTING_MOE_EP_SHARD_IDX_ATTR = "routing_moe_ep_shard_idx"


# TODO(https://github.com/openxla/tokamax): Replace these trace-time
# module-global attribute patches (`tk_modular.jax`, `tk_modular.combine._kernel`,
# `tk_modular.pack`) with explicit tokamax `RoutingMoEPlan` / `routing_moe`
# parameters.
# Root cause: `tokamax==0.0.20.dev20261218` hardcodes `is_stable=True` for 1-D
# metadata sorting, dense top-k pick DMAs/reductions in `combine._kernel`, and
# BF16-only inputs in `routing_moe` inside `tokamax._src.ops.experimental
# .routing_moe.layer.modular`, leaving no per-call extension hook without
# forking tokamax.
# Removal condition: upgrade to a tokamax release that exposes unstable-sort,
# sparse-combine, and prequantized-input options on `RoutingMoEPlan` /
# `routing_moe`, then delete these context managers and `kernels/routing_moe.py`.


class _FastMetaLaxProxy:
    def __init__(self, orig_lax, hits):
        self._orig = orig_lax
        self._hits = hits

    def sort_key_val(self, keys, values, *args, **kwargs):
        if (
            getattr(keys, "ndim", 0) == 1
            and getattr(values, "ndim", 0) == 1
            and kwargs.get("is_stable", False)
            and getattr(keys, "size", 0) >= 1024
        ):
            kwargs = dict(kwargs)
            kwargs["is_stable"] = False
            self._hits["sort_key_val"] += 1
        return self._orig.sort_key_val(keys, values, *args, **kwargs)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._orig, name)


class _FastMetaJaxProxy:
    def __init__(self, orig_jax, hits):
        self._orig = orig_jax
        self.lax = _FastMetaLaxProxy(orig_jax.lax, hits)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._orig, name)


@contextlib.contextmanager
def _tokamax_fast_metadata_ctx():
    """Temporarily switch sort_key_val to is_stable=False inside tk_modular."""
    orig_jax = getattr(tk_modular, "jax", None)
    if orig_jax is None:
        logger.warning_once(
            "[MoE]: TPU_MOE_FAST_METADATA=1 skipped — tokamax modular.jax is "
            "unavailable (sort_key_val=0)."
        )
        yield
        return
    hits = {"sort_key_val": 0}
    tk_modular.jax = cast(Any, _FastMetaJaxProxy(orig_jax, hits))
    try:
        yield
    finally:
        tk_modular.jax = orig_jax
        if hits["sort_key_val"]:
            logger.info_once(
                "[MoE]: TPU_MOE_FAST_METADATA=1 patched tokamax routing_moe "
                "(sort_key_val=%d).",
                hits["sort_key_val"],
            )
        else:
            logger.warning_once(
                "[MoE]: TPU_MOE_FAST_METADATA=1 saw no matching 1-D "
                "sort_key_val(..., is_stable=True, size>=1024) calls "
                "(sort_key_val=%d).",
                hits["sort_key_val"],
            )


_REQUIRED_OR_CONFIG_ATTRS = (
    "spec",
    "plan",
    "num_topk_weights_buffers",
    "topk_weights_size",
    "topk_weights_record_size",
    "num_batches",
    "in_packing",
    "lanes",
    "acc_chunks",
    "acc_packing",
)


@contextlib.contextmanager
def _tokamax_output_reduce_sparse_ctx():
    """Temporarily replace combine._kernel with sparse span/weight skip."""
    tk_or = getattr(tk_modular, "combine", None)
    orig_kernel = None if tk_or is None else getattr(tk_or, "_kernel", None)
    cfg_mod = None if tk_or is None else getattr(tk_or, "config", None)
    cfg_cls = None if cfg_mod is None else getattr(cfg_mod, "Config", None)
    if (
        tk_or is None
        or orig_kernel is None
        or cfg_cls is None
        or not hasattr(tk_or, "TokenWeights")
        or not hasattr(tk_or, "layout_util")
        or not hasattr(tk_or, "_unpack_quantized_row")
        or not all(
            hasattr(cfg_cls, a) or a in getattr(cfg_cls, "__dataclass_fields__", {})
            for a in _REQUIRED_OR_CONFIG_ATTRS
        )
    ):
        logger.warning_once(
            "[MoE]: TPU_MOE_OUTPUT_REDUCE_SPARSE=1 skipped — tokamax "
            "combine layout incompatible."
        )
        yield
        return
    tk_or._kernel = _make_sparse_output_reduce_kernel(tk_or)
    unpack_fn = getattr(tk_or, "output_reduce_unpack", None)
    clear_cache = getattr(unpack_fn, "clear_cache", None)
    if callable(clear_cache):
        clear_cache()
    try:
        logger.info_once(
            "[MoE]: TPU_MOE_OUTPUT_REDUCE_SPARSE=1 armed sparse output_reduce "
            "(span>0 DMA guard + [k_lo, k_lo+span) nonzero skip)."
        )
        yield
    finally:
        tk_or._kernel = orig_kernel


class _DequantPackProxy:
    def __init__(self, orig_pack, x_q, x_scale, dim_size=None):
        self._orig = orig_pack
        self._x_q = x_q
        self._x_scale = x_scale
        self._dim_size = dim_size

    def input_pack(self, _x, out_format=None, *, plan=None):
        return _dequant_input_pack(
            self._x_q,
            self._x_scale,
            out_format,
            plan=plan,
            dim_size=self._dim_size,
            orig_pack=self._orig,
        )

    def __getattr__(self, name: str) -> Any:
        return getattr(self._orig, name)


@contextlib.contextmanager
def _tokamax_dequant_to_compact_ctx(
    x_q: jax.Array, x_scale: jax.Array, dim_size: int | None = None
):
    """Redirect ``tk_modular.pack.input_pack`` to fused FP8 dequant+pack."""
    orig_pack = tk_modular.pack
    tk_modular.pack = cast(
        Any, _DequantPackProxy(orig_pack, x_q, x_scale, dim_size=dim_size)
    )
    try:
        logger.info_once(
            "[MoE]: TPU_MOE_DEQUANT_TO_COMPACT=1 fused FP8 dequant into "
            "tokamax input_pack."
        )
        yield
    finally:
        tk_modular.pack = orig_pack


@contextlib.contextmanager
def _tokamax_routing_moe_patches(
    *,
    fast_metadata: bool = False,
    sparse_output_reduce: bool = False,
    dequant_inputs: tuple[jax.Array, jax.Array, int | None] | None = None,
):
    """Apply active tokamax ``routing_moe`` trace-time patches for one op."""
    with contextlib.ExitStack() as stack:
        if dequant_inputs is not None:
            x_q, x_scale, dim_size = dequant_inputs
            stack.enter_context(
                _tokamax_dequant_to_compact_ctx(x_q, x_scale, dim_size=dim_size)
            )
        if fast_metadata:
            stack.enter_context(_tokamax_fast_metadata_ctx())
        if sparse_output_reduce:
            stack.enter_context(_tokamax_output_reduce_sparse_ctx())
        yield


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


def _moe_spec(mesh, activation: str, use_sp: bool, *, reduce_output: bool = True):
    """tokamax's layer spec, which fixes the operands' partition specs."""

    # Workaround until routing moe is exposed as torch-tpu op in tokamax.
    ep = mesh.shape[EP_AXIS_NAME]
    size = 128

    def weight(out_size: int, *, fused_gate_up: bool):
        return tk_spec.WeightSpec(
            group_size=ep,
            in_size=size,
            out_size=out_size,
            dtype=jnp.dtype(jnp.float8_e4m3fn),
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
        reduce_output=reduce_output,
    )


def _moe_fn(
    mesh,
    spec,
    moe_plan,
    mesh_expert_order: tuple[int, ...] | None,
    *,
    fast_metadata: bool = False,
    sparse_output_reduce: bool = False,
):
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
        with _tokamax_routing_moe_patches(
            fast_metadata=fast_metadata,
            sparse_output_reduce=sparse_output_reduce,
        ):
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


def _moe_plan(remote_scatter: bool, vmem_fraction: float | None):
    """The kernel's plan: remote scatter and the routing_gmm VMEM budget when
    asked for, None to leave every choice to tokamax."""
    gmm_plan = (
        None
        if vmem_fraction is None
        else tk_gmm_plan.RoutingGmmPlan(vmem_usage_fraction=vmem_fraction)
    )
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
    fast_metadata: bool = False,
    sparse_output_reduce: bool = False,
):
    moe_plan = _moe_plan(remote_scatter, vmem_fraction)
    spec = _moe_spec(mesh, activation, use_sp)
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
    meta = "_fastmeta" if fast_metadata else ""
    sparse = "_sparse" if sparse_output_reduce else ""
    op = pallas.jax_op(
        f"{ROUTING_MOE_OP_NAME}_{activation}_{scatter}_{tokens}{vmem}{meta}{sparse}",
        _moe_fn(
            mesh,
            spec,
            moe_plan,
            mesh_expert_order,
            fast_metadata=fast_metadata,
            sparse_output_reduce=sparse_output_reduce,
        ),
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


def _resolve_routing_moe_layout(layer, vllm_config) -> tuple[bool, bool, float | None]:
    """Compute ``(use_sp, remote_scatter, vmem_fraction)`` for a MoE layer."""
    # tokamax's use_sp=False means every device holds the same tokens, which
    # is so only at DP = 1 without MoE SP. Otherwise each device's rows count
    # as its own: at DP > 1 a TP group's ranks pass the same rows, and each
    # rank's copy is computed.
    moe_config = layer.moe_config
    use_sp = moe_config.dp_size > 1 or moe_config.is_sequence_parallel
    remote_scatter = additional_config_bool(vllm_config, MOE_REMOTE_SCATTER_KEY)
    vmem_fraction = routing_moe_gmm_vmem_fraction(vllm_config)
    if remote_scatter and not use_sp:
        raise _refusal(
            f"additional_config[{MOE_REMOTE_SCATTER_KEY!r}] needs each device to "
            "hold its own tokens (TPU_MOE_SEQUENCE_PARALLEL or DP > 1)"
        )
    return use_sp, remote_scatter, vmem_fraction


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
    vllm_config = get_current_vllm_config_or_none()
    use_sp, remote_scatter, vmem_fraction = _resolve_routing_moe_layout(
        layer, vllm_config
    )
    fast_metadata = bool(envs.TPU_MOE_FAST_METADATA)
    sparse_output_reduce = bool(envs.TPU_MOE_OUTPUT_REDUCE_SPARSE)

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
        "scatter; routing_gmm VMEM fraction %s.",
        ep,
        local_experts,
        "per-device" if use_sp else "replicated",
        "remote" if remote_scatter else "default",
        "default" if vmem_fraction is None else vmem_fraction,
    )
    return _build_op(
        mesh,
        activation,
        None if order == tuple(range(ep)) else order,
        remote_scatter,
        use_sp,
        vmem_fraction,
        fast_metadata,
        sparse_output_reduce,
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


def _moe_dq_fn(
    mesh,
    spec,
    moe_plan,
    mesh_expert_order: tuple[int, ...] | None,
    *,
    hidden_size: int = 0,
    fast_metadata: bool = False,
    sparse_output_reduce: bool = False,
):
    """JAX function for ``routing_moe_dequant`` consuming ``(x_q, x_scale)``."""
    ep = mesh.shape[EP_AXIS_NAME]

    def moe_dq(
        x_q: jax.Array,
        x_scale: jax.Array,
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
        dim_size = hidden_size if hidden_size > 0 else x_q.shape[1]
        x_spec = tk_modular.tensor_spec.ActivationSpec(
            row_size=x_q.shape[0],
            col_size=dim_size,
            dtype=jnp.dtype(jnp.bfloat16),
            quant=None,
        )
        w1_spec = tk_modular.arg.SingleWeightWrapper.create(
            w1, w1_scale, None, fused_gate_up=True
        ).spec
        w2_spec = tk_modular.arg.SingleWeightWrapper.create(w2, w2_scale, None).spec
        moe_spec = tk_modular.moe_spec_lib.RoutingMoESpec.create(
            x=x_spec,
            topk=topk_ids.shape[1],
            w1=w1_spec,
            w2=w2_spec,
            activation=spec.activation,
            mesh=mesh,
            ep_axis=spec.ep_axis,
            tp_axis=spec.tp_axis,
            use_sp=spec.use_sp,
            reduce_output=spec.reduce_output,
        )
        resolved_plan = tk_modular.moe_plan_lib.ResolvedMoEPlan.create(
            moe_plan,
            spec=moe_spec,
            tpu_info=tk_extended_tpu_info.get_extended_tpu_info(mesh=mesh),
        )
        cfg = tk_modular.config.RoutingMoEConfig(spec=moe_spec, plan=resolved_plan)

        def _local_dq(
            xq_loc, xs_loc, tw_loc, tid_loc, w1_loc, w2_loc, w1s_loc, w2s_loc, esi_loc
        ):
            with _tokamax_routing_moe_patches(
                fast_metadata=fast_metadata,
                sparse_output_reduce=sparse_output_reduce,
                dequant_inputs=(xq_loc, xs_loc, dim_size),
            ):
                return tk_modular._routing_moe_local(
                    xq_loc,
                    tw_loc,
                    tid_loc,
                    w1_loc,
                    w2_loc,
                    w1s_loc,
                    w2s_loc,
                    None,
                    None,
                    esi_loc,
                    cfg=cfg,
                )

        return jax.shard_map(
            _local_dq,
            mesh=mesh,
            in_specs=(
                moe_spec.act_pspec,
                moe_spec.act_pspec,
                moe_spec.act_pspec,
                moe_spec.act_pspec,
                moe_spec.w1_pspec,
                moe_spec.w2_pspec,
                moe_spec.w1_scale_pspec,
                moe_spec.w2_scale_pspec,
                moe_spec.ep_shard_idx_pspec,
            ),
            out_specs=moe_spec.out_pspec,
            check_vma=False,
        )(
            x_q,
            x_scale,
            topk_weights,
            topk_ids,
            w1,
            w2,
            w1_scale,
            w2_scale,
            ep_shard_idx,
        )

    return moe_dq


@functools.cache
def _build_dq_op(
    mesh,
    activation: str,
    mesh_expert_order: tuple[int, ...] | None,
    remote_scatter: bool,
    use_sp: bool,
    vmem_fraction: float | None,
    reduce_output: bool = True,
    hidden_size: int = 0,
    fast_metadata: bool = False,
    sparse_output_reduce: bool = False,
):
    moe_plan = _moe_plan(remote_scatter, vmem_fraction)
    spec = _moe_spec(mesh, activation, use_sp, reduce_output=reduce_output)
    scatter = "remote" if remote_scatter else "local"
    tokens = "sp" if use_sp else "replicated"
    reduced = "" if reduce_output else "_unreduced"
    vmem = (
        ""
        if vmem_fraction is None
        else "_vmem" + repr(vmem_fraction).replace(".", "p").replace("-", "m")
    )
    h_tag = f"_h{hidden_size}" if hidden_size > 0 else ""
    meta = "_fastmeta" if fast_metadata else ""
    sparse = "_sparse" if sparse_output_reduce else ""
    op = pallas.jax_op(
        f"{ROUTING_MOE_DQ_OP_NAME}_{activation}_{scatter}_{tokens}{reduced}{vmem}{h_tag}{meta}{sparse}",
        _moe_dq_fn(
            mesh,
            spec,
            moe_plan,
            mesh_expert_order,
            hidden_size=hidden_size,
            fast_metadata=fast_metadata,
            sparse_output_reduce=sparse_output_reduce,
        ),
        mesh=mesh,
        input_partition_specs=(
            spec.act_pspec,
            spec.act_pspec,
            spec.act_pspec,
            spec.act_pspec,
            spec.w1_pspec,
            spec.w2_pspec,
            spec.w1_scale_pspec,
            spec.w2_scale_pspec,
            spec.ep_shard_idx_pspec,
        ),
        output_partition_specs=spec.out_pspec,
    )

    def _fake(x_q, *_args, **_kwargs):
        out_cols = hidden_size if hidden_size > 0 else x_q.shape[1]
        return torch.empty(
            (x_q.shape[0], out_cols), dtype=torch.bfloat16, device=x_q.device
        )

    op.register_fake(_fake)
    return op


def prebuild_routing_moe_dequant(
    layer, activation: str, hidden_size: int = 0
) -> Any | None:
    """Build opt-in fused FP8 dequant+input_pack routing_moe op.

    Staged here as the kernel/bridge base for stacked quant-method wiring
    (PR #5260) and unreduced overlap support (PR #5103,
    ``TPU_ROUTING_MOE_UNREDUCED``).
    """
    if not envs.TPU_MOE_DEQUANT_TO_COMPACT:
        return None
    if not envs.TPU_USE_ROUTING_MOE:
        return None
    if not getattr(envs, "TPU_SHARED_EXPERT_PREQUANT_FP8", True):
        logger.warning_once(
            "[MoE]: TPU_MOE_DEQUANT_TO_COMPACT=1 requires "
            "TPU_SHARED_EXPERT_PREQUANT_FP8=1 so bf16 hidden_states stays "
            "unmaterialized; leaving dequant_to_compact disabled."
        )
        return None
    if not (
        getattr(envs, "TPU_ROUTING_MOE_UNREDUCED", False)
        and getattr(layer, "_tpu_routing_moe_unreduced_overlap", False)
    ):
        logger.info_once(
            "[MoE]: TPU_MOE_DEQUANT_TO_COMPACT=1 inactive — requires "
            "TPU_ROUTING_MOE_UNREDUCED=1 and an unreduced overlap MoE layer."
        )
        return None
    reason = unsupported_reason(layer)
    if reason is not None:
        raise _refusal(reason)
    mesh = build_ep_mesh()
    order = ep_rank_order()
    if mesh is None or order is None:
        return None
    ep = mesh.shape[EP_AXIS_NAME]
    local_experts = layer.w13_weight.shape[0]
    if layer.global_num_experts != local_experts * ep:
        raise _refusal(
            f"{layer.global_num_experts} experts don't split evenly over "
            f"{ep} EP ranks of {local_experts}"
        )
    vllm_config = get_current_vllm_config_or_none()
    use_sp, remote_scatter, vmem_fraction = _resolve_routing_moe_layout(
        layer, vllm_config
    )
    if use_sp:
        raise _refusal(
            "routing_moe_dequant only supports replicated tokens "
            "(DP = 1 without TPU_MOE_SEQUENCE_PARALLEL)"
        )
    if remote_scatter:
        raise _refusal(
            "routing_moe_dequant (reduce_output=False) does not support "
            f"additional_config[{MOE_REMOTE_SCATTER_KEY!r}]"
        )
    fast_metadata = bool(envs.TPU_MOE_FAST_METADATA)
    sparse_output_reduce = bool(envs.TPU_MOE_OUTPUT_REDUCE_SPARSE)
    order_t = tuple(order)
    return _build_dq_op(
        mesh,
        activation,
        None if order_t == tuple(range(ep)) else order_t,
        remote_scatter,
        use_sp,
        vmem_fraction,
        False,
        hidden_size,
        fast_metadata,
        sparse_output_reduce,
    )


def routing_moe_dequant(
    owner: Any,
    layer,
    x_q: torch.Tensor,
    x_scale: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
) -> torch.Tensor:
    """Run one MoE layer through the fused FP8 dequant+compact routing_moe op."""
    if envs.TPU_MOE_SKIP_PADDED_TOKENS:
        topk_ids, topk_weights = token_padding.zero_routing_weights_for_padding(
            topk_ids,
            topk_weights,
            is_local_tensor=True,
            is_sequence_parallel=layer.moe_config.is_sequence_parallel,
        )
    op = getattr(owner, ROUTING_MOE_DQ_OP_ATTR)
    w13_scale = getattr(layer, "w13_weight_scale_inv", None)
    w2_scale = getattr(layer, "w2_weight_scale_inv", None)
    if w13_scale is None or w2_scale is None:
        w13_scale, w2_scale = layer.w13_weight_scale, layer.w2_weight_scale
    return op(
        x_q,
        x_scale,
        topk_weights,
        topk_ids.to(torch.int32),
        layer.w13_weight,
        layer.w2_weight,
        w13_scale,
        w2_scale,
        getattr(layer, ROUTING_MOE_EP_SHARD_IDX_ATTR),
    )
