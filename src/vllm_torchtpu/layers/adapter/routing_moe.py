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
from collections.abc import Callable
from typing import Any, cast

import jax
import jax.numpy as jnp
import torch
from jax import lax
from jax.experimental import hijax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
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


def _sparse_reduce_token(
    input_rows: Any,
    token_weights: Any,
    token: int,
    *,
    cfg: Any,
    unpack_quantized_row: Any,
) -> jax.Array:
    """Reduce only active picks in ``[k_lo, k_lo + span)``, skipping zero weights."""
    input_rows_u32 = input_rows.bitcast(jnp.uint32).reshape(
        cfg.plan.tokens_per_batch, cfg.spec.topk, -1, cfg.lanes
    )
    # `pltpu.bitcast` unpacks `cfg.acc_packing` (2 for bf16) elements per u32
    # word, doubling `cfg.acc_chunks` along axis 0.
    acc_init = jnp.zeros(
        (cfg.acc_chunks * cfg.acc_packing, cfg.lanes), dtype=cfg.plan.acc_dtype
    )
    k_lo = token_weights.k_lo
    span = token_weights.span

    def _add_pick(k: jax.Array, acc_cur: jax.Array) -> jax.Array:
        w_raw = token_weights.weight(k)
        # Skip both +0.0 and -0.0 bf16-packed int32 weights before reading VMEM.
        nz = jnp.bitwise_and(w_raw, jnp.int32(0x7FFF7FFF)) != 0

        def _do_add(a: jax.Array) -> jax.Array:
            row_u32 = input_rows_u32[token, k]
            weight = jnp.broadcast_to(w_raw, (cfg.acc_chunks, cfg.lanes))
            weight = pltpu.bitcast(weight, cfg.plan.acc_dtype)
            if cfg.spec.is_quantized:
                row_u32, scale = unpack_quantized_row(row_u32, cfg=cfg)
                weight = jnp.where(weight != 0, weight * scale, 0)
            input_row = pltpu.bitcast(row_u32, cfg.spec.in_dtype).astype(
                cfg.plan.acc_dtype
            )
            weighted_row = input_row * weight
            weighted_row = jnp.where(weight != 0, weighted_row, 0)
            return a + weighted_row

        return lax.cond(nz, _do_add, lambda a: a, acc_cur)

    return lax.fori_loop(k_lo, k_lo + span, _add_pick, acc_init)


def _make_sparse_output_reduce_kernel(tk_or: Any):
    """Build combine `_kernel` skipping span==0 DMAs and zero weights."""
    TokenWeights = tk_or.TokenWeights
    layout_util = tk_or.layout_util
    unpack_quantized_row = tk_or._unpack_quantized_row

    def _sparse_kernel(
        topk_weights_hbm: hijax.TransformedRef,
        rows_hbm: hijax.TransformedRef,
        out_hbm: hijax.TransformedRef,
        input_buffer: hijax.TransformedRef,
        out_buffer: hijax.TransformedRef,
        relayout_buffer: hijax.TransformedRef,
        topk_weights_smem: hijax.TransformedRef,
        num_rows_fetched_smem: hijax.TransformedRef,
        input_sems: hijax.TransformedRef,
        out_sems: hijax.TransformedRef,
        topk_weights_sems: hijax.TransformedRef,
        *,
        cfg: Any,
    ) -> None:
        input_buffer = pltpu.annotate(input_buffer, no_hazard_no_deps=True)
        out_buffer = pltpu.annotate(out_buffer, no_hazard_no_deps=True)
        rows = rows_hbm.reshape(
            -1, cfg.spec.topk, cfg.spec.chunks, cfg.in_packing, cfg.lanes
        )
        input_buffer_flat = input_buffer.reshape(
            cfg.plan.num_input_buffers,
            -1,
            cfg.spec.chunks,
            cfg.in_packing,
            cfg.lanes,
        )

        def fetch_topk_weights(
            batch: jax.Array | int, weights_slot: jax.Array | int
        ) -> None:
            pltpu.make_async_copy(
                topk_weights_hbm.at[
                    pl.ds(batch * cfg.topk_weights_size, cfg.topk_weights_size)
                ],
                topk_weights_smem.at[
                    pl.ds(
                        weights_slot * cfg.topk_weights_size,
                        cfg.topk_weights_size,
                    )
                ],
                topk_weights_sems.at[weights_slot],
            ).start()

        def wait_topk_weights(weights_slot: jax.Array | int) -> None:
            copied = topk_weights_smem.at[
                pl.ds(weights_slot * cfg.topk_weights_size, cfg.topk_weights_size)
            ]
            pltpu.make_async_copy(
                copied, copied, topk_weights_sems.at[weights_slot]
            ).wait()

        def token_weights_at(weights_slot: jax.Array | int, token: int) -> Any:
            pos = weights_slot * cfg.topk_weights_size
            pos += token * cfg.topk_weights_record_size
            return TokenWeights(topk_weights_smem, pos)

        def fetch_token_rows(
            batch: jax.Array | int,
            weights_slot: jax.Array | int,
            input_slot: jax.Array | int,
            token: int,
        ) -> jax.Array:
            token_weights = token_weights_at(weights_slot, token)
            k_lo, span = token_weights.k_lo, token_weights.span

            @pl.when(span > 0)
            def _():
                pltpu.make_async_copy(
                    rows.at[
                        batch * cfg.plan.tokens_per_batch + token,
                        pl.ds(k_lo, span),
                    ],
                    input_buffer.at[input_slot, token, pl.ds(k_lo, span)],
                    input_sems.at[input_slot],
                ).start()

            return span

        for b in range(cfg.plan.num_input_buffers):
            fetch_topk_weights(b, b)
        for b in range(cfg.plan.num_input_buffers - 1):
            wait_topk_weights(b)
            num_rows_fetched = 0
            for token in range(cfg.plan.tokens_per_batch):
                num_rows_fetched += fetch_token_rows(b, b, b, token)
            num_rows_fetched_smem[b] = num_rows_fetched

        @pl.loop(0, cfg.num_batches)
        def _(batch: jax.Array) -> None:
            num_input_buffers_u32 = jnp.uint32(cfg.plan.num_input_buffers)
            num_weights_buffers_u32 = jnp.uint32(cfg.num_topk_weights_buffers)
            input_slot = lax.rem(batch.astype(jnp.uint32), num_input_buffers_u32)
            weights_slot = lax.rem(batch.astype(jnp.uint32), num_weights_buffers_u32)
            fetch_batch = batch + cfg.plan.num_input_buffers - 1
            fetch_input_slot = lax.rem(
                fetch_batch.astype(jnp.uint32), num_input_buffers_u32
            )
            fetch_weights_slot = lax.rem(
                fetch_batch.astype(jnp.uint32), num_weights_buffers_u32
            )
            prefetch_batch = batch + cfg.plan.num_input_buffers
            prefetch_weights_slot = lax.rem(
                prefetch_batch.astype(jnp.uint32), num_weights_buffers_u32
            )

            wait_topk_weights(fetch_weights_slot)

            @pl.when(batch + 1 < cfg.num_batches)
            def _():
                fetch_topk_weights(prefetch_batch, prefetch_weights_slot)

            n_fetched = num_rows_fetched_smem[input_slot]

            @pl.when(n_fetched > 0)
            def _():
                fetched = input_buffer_flat.at[input_slot, pl.ds(0, n_fetched)]
                pltpu.make_async_copy(
                    fetched, fetched, input_sems.at[input_slot]
                ).wait()

            out_wait_rows = jnp.where(
                batch >= cfg.plan.num_input_buffers,
                cfg.plan.tokens_per_batch,
                0,
            )
            pltpu.make_async_copy(
                out_buffer.at[input_slot, pl.ds(0, out_wait_rows)],
                out_buffer.at[input_slot, pl.ds(0, out_wait_rows)],
                out_sems.at[input_slot],
            ).wait()

            input_rows = input_buffer.at[input_slot].reshape(
                cfg.plan.tokens_per_batch,
                cfg.spec.topk,
                cfg.spec.chunks,
                cfg.in_packing,
                cfg.lanes,
            )
            out_rows = out_buffer.at[input_slot]
            num_rows_fetched = 0
            relayout_buffer_u32 = relayout_buffer.bitcast(jnp.uint32).reshape(
                cfg.plan.tokens_per_batch, -1, cfg.lanes
            )
            for token in range(cfg.plan.tokens_per_batch):
                acc = _sparse_reduce_token(
                    input_rows,
                    token_weights_at(weights_slot, token),
                    token,
                    cfg=cfg,
                    unpack_quantized_row=unpack_quantized_row,
                )
                num_rows_fetched += fetch_token_rows(
                    fetch_batch, fetch_weights_slot, fetch_input_slot, token
                )
                acc_u32 = pltpu.bitcast(acc, jnp.uint32)
                relayout_buffer_u32[token, : acc_u32.shape[0]] = acc_u32
            num_rows_fetched_smem[fetch_input_slot] = num_rows_fetched

            relayout_vreg = layout_util.load_compact_to_large(
                relayout_buffer, cfg.spec.hidden_size
            )
            out_rows[...] = relayout_vreg.astype(cfg.spec.out_dtype)

            pltpu.make_async_copy(
                out_buffer.at[input_slot],
                out_hbm.at[
                    pl.ds(
                        batch * cfg.plan.tokens_per_batch,
                        cfg.plan.tokens_per_batch,
                    )
                ],
                out_sems.at[input_slot],
            ).start()

        first_undrained = max(0, cfg.num_batches - cfg.plan.num_input_buffers)
        for b in range(first_undrained, cfg.num_batches):
            out_slot = b % cfg.plan.num_input_buffers
            pltpu.make_async_copy(
                out_buffer.at[out_slot],
                out_hbm.at[
                    pl.ds(
                        b * cfg.plan.tokens_per_batch,
                        cfg.plan.tokens_per_batch,
                    )
                ],
                out_sems.at[out_slot],
            ).wait()

    return _sparse_kernel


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
        with contextlib.ExitStack() as stack:
            if envs.TPU_MOE_FAST_METADATA:
                stack.enter_context(_tokamax_fast_metadata_ctx())
            if envs.TPU_MOE_OUTPUT_REDUCE_SPARSE:
                stack.enter_context(_tokamax_output_reduce_sparse_ctx())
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
    op = pallas.jax_op(
        f"{ROUTING_MOE_OP_NAME}_{activation}_{scatter}_{tokens}{vmem}",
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


def _dequant_input_pack_kernel(
    in_q_hbm_ref: hijax.TransformedRef,
    in_scale_hbm_ref: hijax.TransformedRef,
    out_hbm_ref: hijax.TransformedRef,
    *,
    q_scratch_ref: hijax.TransformedRef,
    scale_scratch_ref: hijax.TransformedRef,
    out_scratch_ref: hijax.TransformedRef,
    send_sem_ref: hijax.TransformedRef,
    recv_sem_ref: hijax.TransformedRef,
    cfg: Any,
) -> None:
    """Double-buffered FP8->BF16 dequant fused with large->compact relayout."""
    tile_rows = cfg.plan.tile_rows
    num_buffers = cfg.plan.num_buffers
    batch_size = cfg.spec.batch_size
    dim_size = cfg.spec.dim_size
    num_sublanes = cfg.tpu_info.num_sublanes

    def num_dma_rows(tile_idx: jax.Array | int, total_rows: int) -> jax.Array | int:
        if total_rows % tile_rows == 0:
            return tile_rows
        return jnp.minimum(tile_rows, total_rows - tile_idx * tile_rows)

    def copy_in(tile_idx: jax.Array | int, slot: jax.Array | int) -> None:
        start_row = tile_idx * tile_rows
        num_rows = num_dma_rows(tile_idx, max(batch_size, tile_rows))
        num_rows = pl.cdiv(num_rows, num_sublanes) * num_sublanes
        q_src = (
            in_q_hbm_ref.at[pl.ds(start_row, num_rows), pl.ds(0, dim_size)]
            if in_q_hbm_ref.shape[1] != dim_size
            else in_q_hbm_ref.at[pl.ds(start_row, num_rows)]
        )
        pltpu.make_async_copy(
            q_src,
            q_scratch_ref.at[slot, pl.ds(0, num_rows)],
            recv_sem_ref.at[slot],
        ).start()
        pltpu.make_async_copy(
            in_scale_hbm_ref.at[pl.ds(start_row, num_rows)],
            scale_scratch_ref.at[slot, pl.ds(0, num_rows)],
            recv_sem_ref.at[slot],
        ).start()

    def wait_in(tile_idx: jax.Array | int, slot: jax.Array | int) -> None:
        num_rows = num_dma_rows(tile_idx, max(batch_size, tile_rows))
        num_rows = pl.cdiv(num_rows, num_sublanes) * num_sublanes
        q_sl = q_scratch_ref.at[slot, pl.ds(0, num_rows)]
        s_sl = scale_scratch_ref.at[slot, pl.ds(0, num_rows)]
        pltpu.make_async_copy(q_sl, q_sl, recv_sem_ref.at[slot]).wait()
        pltpu.make_async_copy(s_sl, s_sl, recv_sem_ref.at[slot]).wait()

    def copy_out(tile_idx: jax.Array | int, slot: jax.Array | int):
        start_row = tile_idx * tile_rows
        num_rows = num_dma_rows(tile_idx, batch_size)
        return pltpu.make_async_copy(
            out_scratch_ref.at[
                slot,
                pl.ds(0, num_rows),
                : cfg.spec.out_spec.num_physical_chunks,
            ],
            out_hbm_ref.at[pl.ds(start_row, num_rows)],
            send_sem_ref.at[slot],
        )

    for slot in range(cfg.num_active_buffers):
        copy_in(slot, slot)

    @pl.loop(0, cfg.num_tiles)
    @jax.named_scope("step")
    def step(tile_idx: jax.Array) -> None:
        slot = tile_idx % num_buffers

        @pl.when(tile_idx >= num_buffers)
        def _():
            copy_out(tile_idx - num_buffers, slot).wait()

        wait_in(tile_idx, slot)
        s_f32 = scale_scratch_ref.at[slot][...]
        out_vmem = out_scratch_ref.at[slot]
        stride, packing, lanes = out_vmem.shape[1:]
        words = out_vmem.bitcast(jnp.uint32).reshape(-1, lanes)
        blocks = dim_size // (lanes * packing)
        q_buf = q_scratch_ref.at[slot]
        for i in range(blocks):
            base = i * lanes * packing
            # Dequantize one 256-col chunk at a time so f32 temporaries stay
            # VREG-resident instead of spilling tile_rows x dim_size x f32 to VMEM.
            q_lo_raw = q_buf[:, pl.ds(base, lanes)]
            q_hi_raw = q_buf[:, pl.ds(base + lanes, lanes)]
            if q_lo_raw.dtype != jnp.float8_e4m3fn:
                q_lo_raw = pltpu.bitcast(q_lo_raw, jnp.float8_e4m3fn)
                q_hi_raw = pltpu.bitcast(q_hi_raw, jnp.float8_e4m3fn)
            q_lo = q_lo_raw.astype(jnp.float32)
            q_hi = q_hi_raw.astype(jnp.float32)
            v_lo = (q_lo * s_f32).astype(cfg.spec.out_dtype)
            v_hi = (q_hi * s_f32).astype(cfg.spec.out_dtype)
            packed_u32 = pltpu.bitcast(jnp.concat([v_lo, v_hi], axis=-1), jnp.uint32)
            for p in range(packing):
                shifted_u32 = jnp.bitwise_right_shift(packed_u32, p * 16)
                repacked = pltpu.pack_elementwise(
                    jnp.split(shifted_u32, packing, axis=-1),
                    packed_dtype=jnp.uint16,
                )
                words[i + p * stride :: stride * packing] = pltpu.bitcast(
                    repacked, jnp.uint32
                )
        copy_out(tile_idx, slot).start(priority=1)

        next_tile_idx = tile_idx + num_buffers

        @pl.when(next_tile_idx < cfg.num_tiles)
        def _():
            copy_in(next_tile_idx, slot)

    for tile_idx in range(cfg.num_tiles - cfg.num_active_buffers, cfg.num_tiles):
        copy_out(tile_idx, tile_idx % num_buffers).wait()


def _dequant_input_pack(
    x_q_u8: jax.Array,
    x_scale_f32: jax.Array,
    out_format: Any = None,
    *,
    plan: Any = None,
    dim_size: int | None = None,
) -> Any:
    """Drop-in replacement for ``tk_modular.pack.input_pack`` reading FP8+scale."""
    tk_pack = tk_modular.pack
    resolved_format = tk_pack.out_format_lib.ResolvedActivationFormat.create(
        out_format,
        default_dtype=jnp.bfloat16,
        default_quant=tk_pack.out_format_lib.ResolvedSubchannel(
            block_size=tk_pack.out_format_lib.tile_size
        ),
    )
    resolved_dim = x_q_u8.shape[1] if dim_size is None else dim_size
    if (
        resolved_format.quant is not None
        or resolved_format.dtype != jnp.bfloat16
        or x_q_u8.ndim != 2
    ):
        x_slice = (
            x_q_u8[:, :resolved_dim] if x_q_u8.shape[1] != resolved_dim else x_q_u8
        )
        x_f8 = jax.lax.bitcast_convert_type(x_slice, jnp.float8_e4m3fn)
        x_bf16 = (x_f8.astype(jnp.float32) * x_scale_f32.astype(jnp.float32)).astype(
            jnp.bfloat16
        )
        return tk_pack.input_pack(x_bf16, out_format, plan=plan)

    batch_size = x_q_u8.shape[0]
    dim_size = resolved_dim
    pack_spec = tk_pack.spec_lib.InputPackSpec.create(
        batch_size=batch_size,
        dim_size=dim_size,
        in_dtype=jnp.bfloat16,
        out_format=resolved_format,
    )
    tpu_info = tk_pack.extended_tpu_info.get_extended_tpu_info()
    resolved_plan = tk_pack.plan_lib.ResolvedInputPackPlan.create(
        plan, spec=pack_spec, tpu_info=tpu_info
    )
    cfg = tk_pack.config.InputPackConfig.create(
        spec=pack_spec, plan=resolved_plan, tpu_info=tpu_info
    )
    tile_rows = cfg.plan.tile_rows
    num_lanes = tpu_info.num_lanes
    # Keep contiguous int8/float8 input untouched (zero HBM bitcast/slice copy):
    # _dequant_input_pack_kernel slices :dim_size inside DMA and bitcasts in VREG.
    x_q_in = (
        x_q_u8
        if x_q_u8.dtype in (jnp.int8, jnp.float8_e4m3fn)
        else jax.lax.bitcast_convert_type(x_q_u8, jnp.int8)
    )
    x_s_2d = jnp.broadcast_to(
        x_scale_f32.reshape(batch_size, 1).astype(jnp.float32),
        (batch_size, num_lanes),
    )
    if batch_size < tile_rows:
        pad = tile_rows - batch_size
        x_q_in = jnp.pad(x_q_in, ((0, pad), (0, 0)))
        x_s_2d = jnp.pad(x_s_2d, ((0, pad), (0, 0)))

    scratch_types = dict(
        q_scratch_ref=pltpu.VMEM(
            (cfg.plan.num_buffers, tile_rows, dim_size), x_q_in.dtype
        ),
        scale_scratch_ref=pltpu.VMEM(
            (cfg.plan.num_buffers, tile_rows, num_lanes), jnp.float32
        ),
        out_scratch_ref=pltpu.VMEM(
            (
                cfg.plan.num_buffers,
                tile_rows,
                tk_pack.plan_lib.vmem_chunks(cfg.spec, tpu_info),
                tk_pack.layout_util.get_packing(cfg.spec.out_dtype),
                num_lanes,
            ),
            cfg.spec.out_dtype,
        ),
        send_sem_ref=pltpu.SemaphoreType.DMA((cfg.plan.num_buffers,)),
        recv_sem_ref=pltpu.SemaphoreType.DMA((cfg.plan.num_buffers,)),
    )
    kernel_fn: Callable[..., Any] = cast(
        Callable[..., Any],
        pl.kernel(
            functools.partial(_dequant_input_pack_kernel, cfg=cfg),
            out_type=jax.ShapeDtypeStruct(
                cfg.spec.out_spec.physical_compact_shape, cfg.spec.out_dtype
            ),
            mesh=pltpu.TensorCoreMesh(axis_name="core", num_cores=1),
            scratch_types=scratch_types,
            compiler_params=pltpu.CompilerParams(
                vmem_limit_bytes=cfg.plan.vmem_limit_bytes,
                disable_bounds_checks=True,
            ),
            name=f"dequant_{cfg.kernel_name}",
        ),
    )
    out = kernel_fn(x_q_in, x_s_2d)
    return tk_modular.arg.ActivationWrapper(
        data=out, scale=None, spec=cfg.spec.out_spec
    )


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


def _moe_dq_fn(
    mesh,
    spec,
    moe_plan,
    mesh_expert_order: tuple[int, ...] | None,
    *,
    hidden_size: int = 0,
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
            with contextlib.ExitStack() as stack:
                stack.enter_context(
                    _tokamax_dequant_to_compact_ctx(xq_loc, xs_loc, dim_size=dim_size)
                )
                if envs.TPU_MOE_FAST_METADATA:
                    stack.enter_context(_tokamax_fast_metadata_ctx())
                if envs.TPU_MOE_OUTPUT_REDUCE_SPARSE:
                    stack.enter_context(_tokamax_output_reduce_sparse_ctx())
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
    op = pallas.jax_op(
        f"{ROUTING_MOE_DQ_OP_NAME}_{activation}_{scatter}_{tokens}{reduced}{vmem}{h_tag}",
        _moe_dq_fn(
            mesh,
            spec,
            moe_plan,
            mesh_expert_order,
            hidden_size=hidden_size,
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
    """Build opt-in fused FP8 dequant+input_pack routing_moe op."""
    if not envs.TPU_MOE_DEQUANT_TO_COMPACT:
        return None
    if not getattr(envs, "TPU_SHARED_EXPERT_PREQUANT_FP8", True):
        logger.warning_once(
            "[MoE]: TPU_MOE_DEQUANT_TO_COMPACT=1 requires "
            "TPU_SHARED_EXPERT_PREQUANT_FP8=1 so bf16 hidden_states stays "
            "unmaterialized; leaving dequant_to_compact disabled."
        )
        return None
    if not envs.TPU_USE_ROUTING_MOE or not (
        getattr(envs, "TPU_ROUTING_MOE_UNREDUCED", False)
        and getattr(layer, "_tpu_routing_moe_unreduced_overlap", False)
    ):
        return None
    mesh = build_ep_mesh()
    order = ep_rank_order()
    if mesh is None or order is None:
        return None
    vllm_config = get_current_vllm_config_or_none()
    ep = mesh.shape[EP_AXIS_NAME]
    return _build_dq_op(
        mesh,
        activation,
        None if tuple(order) == tuple(range(ep)) else tuple(order),
        False,
        False,
        routing_moe_gmm_vmem_fraction(vllm_config),
        False,
        hidden_size,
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
