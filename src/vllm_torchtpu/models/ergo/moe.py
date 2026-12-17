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
"""Ergo MLPs on TPU: the dense leading MLP and the mixture of experts.

Reference: transformers v5.25.0 ``models/ergo/modeling_ergo.py`` (``ErgoMLP``,
``ErgoSharedExpert``, ``ErgoExperts``, ``ErgoTopkRouter``, ``ErgoMoE``).

TPU layout:

- The routed experts are not vLLM ``RoutedExperts``: vLLM v0.34.0's
  ``FusedMoEConfig`` rejects non-gated activations outside CUDA, XPU and ROCm.
  ``ErgoRoutedExperts`` holds this rank's experts in the checkpoint's
  ``[experts, in, out]`` layout, which is also ``gmm_v2``'s, and runs them
  through ``fused_moe_func``'s rows mode: one row per token and expert, so the
  per-expert output norm runs before the weighted sum.
  TODO: Build on ``RoutedExperts`` once upstream admits non-gated activations
  on out-of-tree platforms.
- Experts are sharded by expert parallelism only (linear placement over the
  ``TP * DP`` ranks), never sliced by TP. With DP attention, tokens are
  gathered over DP, the FP32 sums are reduce-scattered over DP and all-reduced
  over TP.
- The shared expert and the dense MLP are TP-sharded column/row linears.
- Routing uses ``moe_routing.select_experts`` on FP32 router logits from a
  scoped ``Precision.HIGHEST`` matmul (``fp32_matmul``).
"""

import inspect
from collections.abc import Callable, Iterable, Sequence
from typing import Any, cast

import jax.numpy as jnp
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import nn
from vllm.config import get_current_vllm_config_or_none
from vllm.distributed import (
    get_dp_group,
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
    get_tp_group,
    tensor_model_parallel_all_reduce,
    tensor_model_parallel_reduce_scatter,
)
from vllm.model_executor.layers.linear import (
    ColumnParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
)
from vllm.model_executor.model_loader.ep_weight_filter import (
    compute_local_expert_ids,
)

from vllm_torchtpu import envs, utils
from vllm_torchtpu.layers.adapter import (
    dense_sequence_parallel,
    moe_routing,
    token_padding,
)
from vllm_torchtpu.layers.adapter.custom_ops.fp32_matmul_op import (
    fp32_matmul,
    prebuild_fp32_matmul_op,
)
from vllm_torchtpu.layers.adapter.fused_moe import (
    fused_moe_gmm,
    load_kmajor_fp4,
    prebuild_fused_moe_kernel,
)
from vllm_torchtpu.layers.adapter.linear_common import (
    KEEP_VLLM_LAYOUT_ATTR,
    WEIGHT_FLIPPED_ATTR,
)
from vllm_torchtpu.layers.adapter.quantization.unquantized import (
    VllmUnquantizedConfig,
    VllmUnquantizedLinearMethod,
)
from vllm_torchtpu.layers.core.quantization import (
    MXFP4_BLOCK_SIZE,
    dequantize_mxfp4_packed,
    e8m0_to_fp32_bits,
    e8m0_to_packed_bf16_bits,
)
from vllm_torchtpu.moe_reference_parity import get_moe_reference_parity

from .config import ErgoConfig
from .layers import ErgoExpertOutputNorm, ErgoSharedExpertNorm, _rms_normalize, relu2
from .ops.ep_all_to_all import build_slot_map_buffer, prebuild_ergo_ep_all_to_all
from .ops.sp_fp8_ag import all_gather_tokens_fp8_wire
from .placement import load_ergo_ep_placement

_ACTIVATION = "relu2_no_mul"


class ErgoMLP(nn.Module):
    """The dense MLP of the leading layers: ``down(relu2(up(x)))``."""

    def __init__(self, config: ErgoConfig, prefix: str):
        super().__init__()
        self.tp_size = get_tensor_model_parallel_world_size()
        dense = VllmUnquantizedConfig()
        self.up = ColumnParallelLinear(
            config.hidden_size,
            config.first_dense_intermediate_size,
            bias=False,
            quant_config=dense,
            prefix=f"{prefix}.up",
        )
        self.down = RowParallelLinear(
            config.first_dense_intermediate_size,
            config.hidden_size,
            bias=False,
            reduce_results=False,
            quant_config=dense,
            prefix=f"{prefix}.down",
        )

    def forward(self, x: torch.Tensor, *, reduce_results: bool = True) -> torch.Tensor:
        partial = self.down(relu2(self.up(x)[0]))[0]
        if reduce_results and self.tp_size > 1:
            return tensor_model_parallel_all_reduce(partial)
        return partial


def reference_expert_rows(
    x: torch.Tensor,
    expert_ids: torch.Tensor,
    up_proj: torch.Tensor,
    down_proj: torch.Tensor,
    first_expert: int,
) -> torch.Tensor:
    """Plain-torch ``[tokens, top_k, hidden]`` outputs of the experts in
    ``up_proj``/``down_proj``, which hold global experts ``first_expert`` on.
    Rows of other experts are zero."""
    tokens, top_k = expert_ids.shape
    local_ids = expert_ids.long() - first_expert
    owned = (local_ids >= 0) & (local_ids < up_proj.shape[0])
    flat_ids = local_ids.clamp(0, up_proj.shape[0] - 1).reshape(-1)
    inputs = x[:, None, :].expand(-1, top_k, -1).reshape(-1, 1, x.shape[-1])
    hidden = torch.bmm(inputs, up_proj.index_select(0, flat_ids))
    activated = relu2(hidden.float()).to(x.dtype)
    rows = torch.bmm(activated, down_proj.index_select(0, flat_ids))
    rows = rows.reshape(tokens, top_k, down_proj.shape[-1])
    return rows.masked_fill(~owned[..., None], 0)


def reference_compact_norm_moe(
    x: torch.Tensor,
    weights: torch.Tensor,
    expert_ids: torch.Tensor,
    up_proj: torch.Tensor,
    down_proj: torch.Tensor,
    first_expert: int,
    expert_output_scale: torch.Tensor,
    expert_output_norm_eps: float,
) -> torch.Tensor:
    """CPU compact-row equivalent of TPU ``moe_gmm`` + per-row output norm."""
    tokens, top_k = expert_ids.shape
    hidden_size = down_proj.shape[-1]
    e_local = up_proj.shape[0]
    flat_ids = (expert_ids.long() - first_expert).reshape(-1)
    flat_w = weights.reshape(-1)
    tok_idx = torch.arange(tokens, device=x.device).repeat_interleave(top_k)
    owned = (flat_ids >= 0) & (flat_ids < e_local)
    active_pos = torch.nonzero(owned, as_tuple=False).squeeze(-1)
    if active_pos.numel() == 0:
        return torch.zeros((tokens, hidden_size), dtype=x.dtype, device=x.device)
    active_exp = flat_ids[active_pos]
    order = torch.argsort(active_exp, stable=True)
    sorted_pos = active_pos[order]
    sorted_exp = active_exp[order]
    sorted_tok = tok_idx[sorted_pos]
    sorted_w = flat_w[sorted_pos]

    x_packed = x[sorted_tok]
    gmm1 = torch.bmm(x_packed[:, None, :], up_proj.index_select(0, sorted_exp)).squeeze(
        1
    )
    act = relu2(gmm1.float()).to(x.dtype)
    gmm2 = torch.bmm(act[:, None, :], down_proj.index_select(0, sorted_exp)).squeeze(1)
    scale_hidden = expert_output_scale.shape[-1]
    normed = (
        _rms_normalize(gmm2[:, :scale_hidden], expert_output_norm_eps)
        * expert_output_scale.float().index_select(0, sorted_exp)
    ).to(x.dtype)
    weighted = normed.float() * sorted_w.float().unsqueeze(-1)
    accum = torch.zeros((tokens, hidden_size), dtype=torch.float32, device=x.device)
    accum.index_add_(0, sorted_tok, weighted)
    return accum.to(x.dtype)


def _mxfp4_to_kernel_scale(
    scale_u8: torch.Tensor, *, packed_bf16: bool | None = None
) -> torch.Tensor:
    """Decode E8M0 ``[E, out, blocks]`` -> ``[E, blocks, 1, out]`` for ``gmm_v2``.

    Returns ``float32`` by default, or ``int32`` pairs of identical ``bfloat16``
    values when ``VLLM_TPU_ERGO_EP_GMM_PACKED_BF16_SCALE`` is enabled.
    """
    use_packed = (
        envs.VLLM_TPU_ERGO_EP_GMM_PACKED_BF16_SCALE
        if packed_bf16 is None
        else packed_bf16
    )
    decoded = (
        e8m0_to_packed_bf16_bits(scale_u8)
        if use_packed
        else e8m0_to_fp32_bits(scale_u8)
    )
    return utils.fresh_buffer(decoded.transpose(-1, -2).contiguous().unsqueeze(-2))


class ErgoRoutedExperts(nn.Module):
    """This EP rank's routed experts, in the checkpoint's stacked layout."""

    def __init__(
        self,
        config: ErgoConfig,
        dtype: torch.dtype,
        *,
        ep_size: int,
        ep_rank: int,
        dp_size: int = 1,
        quantization: str | None = None,
        norm_eps: float | None = None,
        moe_layer_idx: int | None = None,
    ):
        super().__init__()
        if quantization not in (None, "mxfp4"):
            raise NotImplementedError(
                f"Ergo routed experts support BF16 and MXFP4 only, got {quantization!r}"
            )
        self.is_mxfp4 = quantization == "mxfp4"
        self.num_experts = config.num_experts
        self.top_k = config.num_experts_per_tok
        self.use_ep = ep_size > 1
        self.ep_size = ep_size
        self.ep_rank = ep_rank
        self.dp_size = dp_size
        local_ids = compute_local_expert_ids(self.num_experts, ep_size, ep_rank)
        owned = range(self.num_experts) if local_ids is None else sorted(local_ids)
        # fused_moe_func maps global to local ids by subtracting the first one.
        assert list(owned) == list(range(owned[0], owned[-1] + 1))
        placement = load_ergo_ep_placement()
        self.local_expert_order: tuple[int, ...] | None = None
        self.logical_expert_to_slot: tuple[tuple[int, ...], ...] | None = None
        self.num_slots = self.num_experts
        if placement is not None and moe_layer_idx is not None:
            if placement.num_experts != self.num_experts:
                raise ValueError(
                    f"Ergo EP placement expects num_experts={placement.num_experts}, "
                    f"got {self.num_experts}"
                )
            effective_rank = ep_rank if self.use_ep else 0
            self.local_expert_order = placement.rank_expert_order(
                moe_layer_idx, ep_size, effective_rank
            )
            self.logical_expert_to_slot = placement.slot_table_for_layer(moe_layer_idx)
            self.num_slots = placement.num_slots_for_layer(moe_layer_idx)
            local_experts = len(self.local_expert_order)
            self.first_expert = effective_rank * local_experts
        else:
            local_experts = len(owned)
            self.first_expert = owned[0]
        hidden, inter = config.hidden_size, config.moe_intermediate_size
        if self.is_mxfp4:
            if hidden % MXFP4_BLOCK_SIZE or inter % MXFP4_BLOCK_SIZE:
                raise ValueError(
                    f"MXFP4 Ergo experts require hidden_size ({hidden}) and "
                    f"moe_intermediate_size ({inter}) divisible by "
                    f"{MXFP4_BLOCK_SIZE}"
                )
            # Released MXFP4 layout: [E, out, in/2] U8 packed + [E, out, in/32] E8M0.
            self.up_proj = nn.Parameter(
                torch.empty(local_experts, inter, hidden // 2, dtype=torch.uint8),
                requires_grad=False,
            )
            self.down_proj = nn.Parameter(
                torch.empty(local_experts, hidden, inter // 2, dtype=torch.uint8),
                requires_grad=False,
            )
            self.up_proj_scale = nn.Parameter(
                torch.empty(
                    local_experts, inter, hidden // MXFP4_BLOCK_SIZE, dtype=torch.uint8
                ),
                requires_grad=False,
            )
            self.down_proj_scale = nn.Parameter(
                torch.empty(
                    local_experts, hidden, inter // MXFP4_BLOCK_SIZE, dtype=torch.uint8
                ),
                requires_grad=False,
            )
        else:
            self.up_proj = nn.Parameter(
                torch.empty(local_experts, hidden, inter, dtype=dtype),
                requires_grad=False,
            )
            self.down_proj = nn.Parameter(
                torch.empty(local_experts, inter, hidden, dtype=dtype),
                requires_grad=False,
            )
            self.register_parameter("up_proj_scale", None)
            self.register_parameter("down_proj_scale", None)
        # Real tensor data rather than a Python int, so that every EP rank
        # compiles the same program (see register_experts_start_buffer).
        self.register_buffer(
            "experts_start",
            torch.tensor(self.first_expert, dtype=torch.int32),
            persistent=False,
        )
        parity = get_moe_reference_parity(get_current_vllm_config_or_none())
        self.topk_weights_float32 = parity.topk_weights_float32
        self.norm_eps = 1e-6 if norm_eps is None else norm_eps
        self._ep_a2a_op: Callable[..., torch.Tensor] | None = None
        self._ep_a2a_shared_op: (
            Callable[..., tuple[torch.Tensor, torch.Tensor]] | None
        ) = None
        self._ep_a2a_rank: torch.Tensor | None = None
        self._ep_a2a_slot_map: torch.Tensor | None = None
        # Build the MoE custom op outside torch.compile tracing.
        prebuild_fused_moe_kernel(
            topk=self.top_k,
            activation=_ACTIVATION,
            use_ep=self.use_ep,
            rhs_quant_dtype=jnp.float4_e2m1fn if self.is_mxfp4 else None,
            topk_weights_float32=self.topk_weights_float32,
            return_rows=norm_eps is None,
            has_expert_output_scale=norm_eps is not None,
            expert_output_norm_eps=self.norm_eps,
        )

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        """Loads stacked expert tensors holding either every expert or, when
        the loader read only this rank's rows, the local ones."""
        params = dict(self.named_parameters())
        loaded: set[str] = set()
        for name, tensor in weights:
            param = params[name]
            if tensor.shape[0] == self.num_experts and (
                param.shape[0] != self.num_experts
                or self.first_expert != 0
                or self.local_expert_order is not None
            ):
                if self.local_expert_order is not None:
                    tensor = tensor[list(self.local_expert_order)]
                else:
                    tensor = tensor[
                        self.first_expert : self.first_expert + param.shape[0]
                    ]
            if tensor.shape != param.shape:
                raise ValueError(
                    f"Ergo expert tensor {name} has shape {tuple(tensor.shape)}; "
                    f"expected {tuple(param.shape)} for this rank's experts or "
                    f"{(self.num_experts, *param.shape[1:])} for all of them"
                )
            # One upload that replaces the parameter: on TPU an in-place write
            # is a program that rewrites the whole parameter.
            param.data = tensor.to(device=param.device, dtype=param.dtype)
            if param.device.type == "tpu":
                utils.synchronize_tensors([param.data])
            loaded.add(name)
        return loaded

    def process_weights_after_loading(self) -> None:
        """Convert loaded MXFP4 checkpoint weights/scales into gmm_v2 layout."""
        if self.up_proj.device.type != "tpu":
            return
        if self.is_mxfp4 and self.up_proj.dtype == torch.uint8:
            up_scale_param = cast(nn.Parameter, self.up_proj_scale)
            down_scale_param = cast(nn.Parameter, self.down_proj_scale)
            up_weight = load_kmajor_fp4(utils.fresh_buffer(self.up_proj.data))
            down_weight = load_kmajor_fp4(utils.fresh_buffer(self.down_proj.data))
            up_scale = _mxfp4_to_kernel_scale(up_scale_param.data)
            down_scale = _mxfp4_to_kernel_scale(down_scale_param.data)
            self.up_proj = nn.Parameter(up_weight, requires_grad=False)
            self.down_proj = nn.Parameter(down_weight, requires_grad=False)
            self.up_proj_scale = nn.Parameter(up_scale, requires_grad=False)
            self.down_proj_scale = nn.Parameter(down_scale, requires_grad=False)
            utils.synchronize_tensors(
                [
                    self.up_proj.data,
                    self.down_proj.data,
                    self.up_proj_scale.data,
                    self.down_proj_scale.data,
                ]
            )
        if self.use_ep and envs.VLLM_TPU_ERGO_EP_ALL_TO_ALL:
            slot_copies = (
                len(self.logical_expert_to_slot)
                if self.logical_expert_to_slot is not None
                else 1
            )
            prebuild_kw: dict[str, Any] = dict(
                num_experts=self.num_experts,
                topk=self.top_k,
                activation=_ACTIVATION,
                rhs_quant_dtype=jnp.float4_e2m1fn if self.is_mxfp4 else None,
                topk_weights_float32=self.topk_weights_float32,
                expert_output_norm_eps=self.norm_eps,
                has_scales=self.is_mxfp4,
                device=self.up_proj.device,
                use_slot_map_input=self.logical_expert_to_slot is not None,
                num_slots=self.num_slots,
                slot_map_copies=slot_copies,
                dp_size=self.dp_size,
            )
            built = prebuild_ergo_ep_all_to_all(**prebuild_kw)
            if built is not None:
                self._ep_a2a_op, self._ep_a2a_rank = built
                if (
                    envs.VLLM_TPU_ERGO_EP_OVERLAP_SHARED_EXPERT
                    and self.ep_size > self.dp_size
                ):
                    shared_built = prebuild_ergo_ep_all_to_all(
                        **prebuild_kw, include_shared_expert=True
                    )
                    if shared_built is not None:
                        self._ep_a2a_shared_op = shared_built[0]
                if self.logical_expert_to_slot is not None:
                    slot_arg = (
                        self.logical_expert_to_slot[0]
                        if len(self.logical_expert_to_slot) == 1
                        else self.logical_expert_to_slot
                    )
                    self._ep_a2a_slot_map = build_slot_map_buffer(
                        self.ep_size,
                        self.num_experts,
                        slot_arg,
                        self.up_proj.device,
                        num_slots=self.num_slots,
                    )

    def forward(
        self,
        x: torch.Tensor,
        weights: torch.Tensor,
        expert_ids: torch.Tensor,
        *,
        expert_output_scale: torch.Tensor | None = None,
        expert_output_norm_eps: float = 1e-6,
    ) -> torch.Tensor:
        """Either unweighted ``[tokens, top_k, hidden]`` rows (default) or
        compact-normalized weighted ``[tokens, hidden]`` sums."""
        if x.device.type != "tpu":
            if self.is_mxfp4:
                up = dequantize_mxfp4_packed(
                    self.up_proj,
                    cast(nn.Parameter, self.up_proj_scale),
                    axis=-1,
                    out_dtype=x.dtype,
                ).transpose(1, 2)
                down = dequantize_mxfp4_packed(
                    self.down_proj,
                    cast(nn.Parameter, self.down_proj_scale),
                    axis=-1,
                    out_dtype=x.dtype,
                ).transpose(1, 2)
            else:
                up, down = self.up_proj, self.down_proj
            if expert_output_scale is not None:
                return reference_compact_norm_moe(
                    x,
                    weights,
                    expert_ids,
                    up,
                    down,
                    self.first_expert,
                    expert_output_scale,
                    expert_output_norm_eps,
                )
            return reference_expert_rows(x, expert_ids, up, down, self.first_expert)
        return fused_moe_gmm(
            x,
            self.up_proj,
            self.down_proj,
            self.up_proj_scale,
            self.down_proj_scale,
            None,
            None,
            weights,
            expert_ids,
            cast(torch.Tensor, self.experts_start) if self.use_ep else None,
            topk=self.top_k,
            activation=_ACTIVATION,
            rhs_quant_dtype=jnp.float4_e2m1fn if self.is_mxfp4 else None,
            topk_weights_float32=self.topk_weights_float32,
            return_rows=expert_output_scale is None,
            expert_output_scale=expert_output_scale,
            expert_output_norm_eps=expert_output_norm_eps,
        )


_DP_RING_GROUP_CACHE: dict[
    tuple[tuple[tuple[int, ...], ...], str, tuple[tuple[int, ...], ...]], Any
] = {}


def _tpu_device_coords() -> list[tuple[int, int, int, int, int, int]] | None:
    """Per-world-rank ``(slice, x, y, z, core, id)`` coordinates, or None."""
    try:
        from torch_tpu._internal.distributed import tpu_distributed

        attrs = tpu_distributed.global_device_attributes()
    except Exception:
        return None
    if not attrs:
        return None
    coords_list: list[tuple[int, int, int, int, int, int]] = []
    for dev in attrs:
        coords = getattr(dev, "coords", None) or ()
        x = int(coords[0]) if len(coords) > 0 else 0
        y = int(coords[1]) if len(coords) > 1 else 0
        z = int(coords[2]) if len(coords) > 2 else 0
        core = int(dev.core_on_chip) if dev.core_on_chip is not None else 0
        slice_idx = int(dev.slice_index) if dev.slice_index is not None else 0
        coords_list.append((slice_idx, x, y, z, core, int(dev.id)))
    return coords_list


def _serpentine_order(items: list[tuple[tuple[int, ...], int]]) -> list[int]:
    """Order ranks along a recursive serpentine path over torus coordinates."""
    if len(items) <= 1 or not items[0][0]:
        return [rank for _, rank in sorted(items, key=lambda item: item[1])]
    buckets: dict[int, list[tuple[tuple[int, ...], int]]] = {}
    for key, rank in items:
        buckets.setdefault(key[0], []).append((key[1:], rank))
    ordered: list[int] = []
    for idx, coord in enumerate(sorted(buckets)):
        sub = _serpentine_order(buckets[coord])
        if idx % 2 == 1:
            sub.reverse()
        ordered.extend(sub)
    return ordered


def serpentine_dp_ring_order(
    ranks: Sequence[int],
    device_coords: Sequence[tuple[int, int, int, int, int, int]],
) -> list[int]:
    """Reorder a DP subgroup's ``ranks`` into a 1-hop torus ring.

    ``device_coords[rank]`` stores ``(slice_index, x, y, z, core_on_chip, id)``.
    Recursive serpentine traversal gives 1-hop Z order on ``2x2x4`` and a closed
    1-hop Hamiltonian cycle on multi-dimensional ``4x4x8`` DP subgrids.
    """
    return _serpentine_order([(device_coords[int(r)][:5], int(r)) for r in ranks])


def _dp_ring_process_group(
    dp_group: Any | None,
    device_coords: Sequence[tuple[int, int, int, int, int, int]] | None = None,
) -> Any | None:
    """Return a cached ``sort_ranks=False`` DP ring ProcessGroup, or None.

    Leaves ``dp_group.ranks``, ``dp_group.rank_in_group``, and ``dp_group.cpu_group``
    untouched while ensuring ``all_gather``/``reduce_scatter`` follow physical
    1-hop torus neighbors across all ranks in deterministic subgroup order.
    """
    if dp_group is None or int(dp_group.world_size) <= 2:
        return None
    device_group = getattr(dp_group, "device_group", None)
    group_ranks = getattr(dp_group, "group_ranks", None)
    if (
        device_group is None
        or not group_ranks
        or not dist.is_available()
        or not dist.is_initialized()
    ):
        return None
    if "sort_ranks" not in inspect.signature(dist.new_group).parameters:
        return None
    if device_coords is None:
        device_coords = _tpu_device_coords()
    world_size = int(dist.get_world_size())
    if device_coords is None or len(device_coords) < world_size:
        return None

    canonical_groups = tuple(tuple(int(r) for r in group) for group in group_ranks)
    backend = str(dist.get_backend(device_group))
    coords_key = tuple(
        tuple(int(c) for c in c_row) for c_row in device_coords[:world_size]
    )
    cache_key = (canonical_groups, backend, coords_key)
    if cache_key in _DP_RING_GROUP_CACHE:
        return _DP_RING_GROUP_CACHE[cache_key]

    ordered_groups = [
        serpentine_dp_ring_order(ranks, device_coords) for ranks in canonical_groups
    ]
    if all(
        ordered == list(orig) for orig, ordered in zip(canonical_groups, ordered_groups)
    ):
        _DP_RING_GROUP_CACHE[cache_key] = None
        return None

    my_rank = int(dist.get_rank())
    local_pg: Any | None = None
    # Every rank in the world creates subgroups in the exact same order.
    for ring_ranks in ordered_groups:
        pg = dist.new_group(ring_ranks, backend=backend, sort_ranks=False)
        if my_rank in ring_ranks:
            local_pg = pg
    _DP_RING_GROUP_CACHE[cache_key] = local_pg
    return local_pg


def _remap_expert_ids(ids: torch.Tensor, slot_map: torch.Tensor | None) -> torch.Tensor:
    """Map global expert ids to logical slot ids, preserving negative padding.

    ``slot_map`` has shape ``[num_experts]`` or ``[num_copies, num_experts]``.
    When ``num_copies > 1``, routes select copy ``((tok + k) % num_copies)``.
    """
    if slot_map is None:
        return ids
    if slot_map.ndim == 1 or slot_map.shape[0] == 1:
        flat_map = slot_map.reshape(-1)
        n = flat_map.shape[0]
        valid = (ids >= 0) & (ids < n)
        remapped = flat_map[ids.clamp(0, n - 1).long()].to(ids.dtype)
        return torch.where(valid, remapped, ids)
    num_copies, n = slot_map.shape
    t_tokens, topk = ids.shape
    tok_idx = torch.arange(t_tokens, device=ids.device, dtype=torch.long)[:, None]
    k_idx = torch.arange(topk, device=ids.device, dtype=torch.long)[None, :]
    parity = (
        ((tok_idx + k_idx) & 1) if num_copies == 2 else ((tok_idx + k_idx) % num_copies)
    )
    valid = (ids >= 0) & (ids < n)
    remapped = slot_map[parity, ids.clamp(0, n - 1).long()].to(ids.dtype)
    return torch.where(valid, remapped, ids)


def _linear_kn_weight(linear: ColumnParallelLinear | RowParallelLinear) -> torch.Tensor:
    """Return ``linear.weight`` in canonical ``[in, out]`` layout."""
    w = linear.weight
    if getattr(linear, WEIGHT_FLIPPED_ATTR, False) and not getattr(
        linear, KEEP_VLLM_LAYOUT_ATTR, False
    ):
        return w
    return w.t().contiguous()


class ErgoMoE(nn.Module):
    """Routed experts plus the shared expert every token goes through."""

    def __init__(
        self,
        config: ErgoConfig,
        dtype: torch.dtype,
        prefix: str,
        *,
        use_ep: bool,
        quantization: str | None = None,
        moe_layer_idx: int | None = None,
    ):
        super().__init__()
        self.tp_size = tp_size = get_tensor_model_parallel_world_size()
        self.use_ep = use_ep
        dp_group = get_dp_group() if use_ep else None
        dp_size = dp_group.world_size if dp_group is not None else 1
        self.dp_group = dp_group if dp_size > 1 else None
        self.ep_size = ep_size = tp_size * dp_size if use_ep else 1
        self.use_ep_all_to_all = bool(
            use_ep and ep_size > 1 and envs.VLLM_TPU_ERGO_EP_ALL_TO_ALL
        )
        self.dp_ring_pg = (
            _dp_ring_process_group(self.dp_group)
            if (self.dp_group is not None and not self.use_ep_all_to_all)
            else None
        )
        self.register_buffer(
            "tp_rank_buf",
            torch.tensor([get_tensor_model_parallel_rank()], dtype=torch.int32),
            persistent=False,
        )
        self.top_k = config.num_experts_per_tok
        dense = VllmUnquantizedConfig()
        self.gate = ReplicatedLinear(
            config.hidden_size,
            config.num_experts,
            bias=False,
            params_dtype=torch.float32,
            quant_config=dense,
            prefix=f"{prefix}.gate",
        )
        # route() reads the router weight directly, without a quantized matmul.
        if not isinstance(self.gate.quant_method, VllmUnquantizedLinearMethod):
            raise ValueError(
                f"Ergo TPU reads the {prefix}.gate router weight in FP32; "
                "QUANTIZE_ON_LOAD_PREFIXES must not select it"
            )
        self.gate.register_parameter(
            "e_score_correction_bias",
            nn.Parameter(
                torch.empty(config.num_experts, dtype=torch.float32),
                requires_grad=False,
            ),
        )
        # Read by moe_routing.select_experts.
        self.gate.routed_scaling_factor = config.moe_routed_scaling_factor
        # torch's Module.__setattr__ stub only accepts modules and tensors.
        # pyrefly: ignore[bad-argument-type]
        self.gate.use_grouped_topk = False
        # The EP rank of a DP x TP rank, as vLLM's loader and expert map derive it.
        ep_rank = utils.ep_rank(
            dp_rank=dp_group.rank_in_group if dp_group is not None else 0,
            tp_rank=get_tensor_model_parallel_rank(),
            tp_size=tp_size,
        )
        self.experts = ErgoRoutedExperts(
            config,
            dtype,
            ep_size=ep_size,
            ep_rank=ep_rank if use_ep else 0,
            dp_size=dp_size if use_ep else 1,
            quantization=quantization,
            norm_eps=config.rms_norm_eps,
            moe_layer_idx=moe_layer_idx,
        )
        self.expert_output_norm = ErgoExpertOutputNorm(
            config.num_experts,
            config.hidden_size,
            config.rms_norm_eps,
            first_expert=self.experts.first_expert,
            local_num_experts=self.experts.up_proj.shape[0],
            local_expert_order=self.experts.local_expert_order,
        )
        slot_map = self.experts.logical_expert_to_slot
        self.register_buffer(
            "_logical_slot_map",
            torch.tensor(slot_map, dtype=torch.int32) if slot_map is not None else None,
            persistent=False,
        )
        self.shared_up_proj = ColumnParallelLinear(
            config.hidden_size,
            config.shared_intermediate_size,
            bias=False,
            quant_config=dense,
            prefix=f"{prefix}.shared_up_proj",
        )
        self.shared_down_proj = RowParallelLinear(
            config.shared_intermediate_size,
            config.hidden_size,
            bias=False,
            reduce_results=False,
            quant_config=dense,
            prefix=f"{prefix}.shared_down_proj",
        )
        self.shared_expert_output_norm = ErgoSharedExpertNorm(
            config.hidden_size, config.rms_norm_eps
        )
        # Build the router op outside torch.compile tracing.
        prebuild_fp32_matmul_op()

    def route(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """FP32 routing weights and int32 global expert ids for each token."""
        # Expert selection is sensitive to logit rounding; TPU FP32 matmuls
        # otherwise run as BF16 passes.
        logits = fp32_matmul(x, cast(torch.Tensor, self.gate.weight))
        weights, ids = moe_routing.select_experts(
            x.float(),
            logits,
            topk=self.top_k,
            renormalize=True,
            scoring_fn="sigmoid",
            layer=self.gate,
        )
        # The reference rounds the weights to the branch dtype.
        return weights.to(x.dtype).float(), ids

    def _shared_expert_partial(self, x: torch.Tensor) -> torch.Tensor:
        hidden = relu2(self.shared_up_proj(x)[0])
        return self.shared_down_proj(hidden)[0]

    def shared_expert(
        self, x: torch.Tensor, *, apply_norm: bool = True
    ) -> torch.Tensor:
        shared_sum = self._shared_expert_partial(x)
        if self.tp_size > 1:
            shared_sum = tensor_model_parallel_all_reduce(shared_sum.contiguous())
        if not apply_norm:
            return shared_sum.to(x.dtype)
        return self.shared_expert_output_norm(shared_sum)

    def _shared_expert_sp(
        self,
        x_shard: torch.Tensor,
        num_tokens: int | torch.SymInt,
        *,
        apply_norm: bool = True,
    ) -> torch.Tensor:
        x_full = (
            all_gather_tokens_fp8_wire(x_shard, num_tokens)
            if envs.VLLM_TPU_ERGO_SP_FP8_AG
            else dense_sequence_parallel.all_gather_tokens(x_shard, num_tokens)
        )
        shared_sum = tensor_model_parallel_reduce_scatter(
            self._shared_expert_partial(x_full).contiguous(), 0
        )
        if not apply_norm:
            return shared_sum.to(x_shard.dtype)
        return self.shared_expert_output_norm(shared_sum)

    def _dp_all_gather(self, x: torch.Tensor) -> torch.Tensor:
        assert self.dp_group is not None
        if self.dp_ring_pg is not None:
            dp_size = int(self.dp_group.world_size)
            gathered = torch.empty(
                (x.shape[0] * dp_size, *x.shape[1:]),
                dtype=x.dtype,
                device=x.device,
            )
            dist.all_gather_into_tensor(gathered, x.contiguous(), group=self.dp_ring_pg)
            return gathered
        return self.dp_group.all_gather(x, dim=0)

    def _dp_reduce_scatter(self, x: torch.Tensor) -> torch.Tensor:
        assert self.dp_group is not None
        x_contig = x.contiguous()
        if self.dp_ring_pg is not None:
            dp_size = int(self.dp_group.world_size)
            scattered = torch.empty(
                (x_contig.shape[0] // dp_size, *x_contig.shape[1:]),
                dtype=x_contig.dtype,
                device=x_contig.device,
            )
            dist.reduce_scatter_tensor(scattered, x_contig, group=self.dp_ring_pg)
            return scattered
        return self.dp_group.reduce_scatter(x_contig, dim=0)

    def _call_ep_a2a_op(
        self,
        x_shard: torch.Tensor,
        weights: torch.Tensor,
        ids: torch.Tensor,
        *,
        shared_inputs: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    ) -> Any:
        op: Callable[..., Any] | None = (
            self.experts._ep_a2a_shared_op
            if shared_inputs is not None
            else self.experts._ep_a2a_op
        )
        rank_buf = self.experts._ep_a2a_rank
        if op is None or rank_buf is None:
            raise RuntimeError(
                "VLLM_TPU_ERGO_EP_ALL_TO_ALL requires "
                "ErgoRoutedExperts.process_weights_after_loading() before forward"
            )
        extra: tuple[torch.Tensor, ...] = (
            (self.experts._ep_a2a_slot_map,)
            if self.experts._ep_a2a_slot_map is not None
            else ()
        )
        if shared_inputs is not None:
            extra = (*extra, *shared_inputs)
        if self.experts.is_mxfp4:
            return op(
                x_shard,
                self.experts.up_proj,
                self.experts.down_proj,
                cast(torch.Tensor, self.experts.up_proj_scale),
                cast(torch.Tensor, self.experts.down_proj_scale),
                weights,
                ids,
                self.expert_output_norm.scale,
                rank_buf,
                *extra,
            )
        return op(
            x_shard,
            self.experts.up_proj,
            self.experts.down_proj,
            weights,
            ids,
            self.expert_output_norm.scale,
            rank_buf,
            *extra,
        )

    def _cpu_ep_all_to_all(
        self,
        x_shard: torch.Tensor,
        weights: torch.Tensor,
        ids: torch.Tensor,
    ) -> torch.Tensor:
        """CPU All-to-All reference over ``get_ep_group().cpu_group``."""
        from vllm_torchtpu.distributed.ep_mesh import get_ep_group

        ids = _remap_expert_ids(
            ids, cast("torch.Tensor | None", self._logical_slot_map)
        )

        ep_group = get_ep_group()
        cpu_group = (
            getattr(ep_group, "cpu_group", None) if ep_group is not None else None
        )
        if cpu_group is None or not dist.is_initialized():
            raise RuntimeError(
                "CPU VLLM_TPU_ERGO_EP_ALL_TO_ALL requires an initialized "
                "EP cpu_group or test exchange hook"
            )
        ep_size = self.ep_size
        num_slots = self.experts.num_slots
        e_local = self.experts.up_proj.shape[0]
        t_shard, hidden = x_shard.shape
        n_routes = t_shard * self.top_k

        flat_ids = ids.long().reshape(-1)
        valid = (flat_ids >= 0) & (flat_ids < num_slots)
        dst_rank = torch.where(
            valid,
            torch.div(
                flat_ids.clamp(0, num_slots - 1),
                e_local,
                rounding_mode="floor",
            ),
            ep_size,
        )
        perm = torch.argsort(dst_rank, stable=True)
        inv_perm = torch.empty_like(perm)
        inv_perm[perm] = torch.arange(n_routes, device=perm.device)
        sorted_dst = dst_rank[perm]
        send_counts = torch.bincount(sorted_dst, minlength=ep_size + 1)[:ep_size]
        total_send = int(send_counts.sum().item())
        send_splits = send_counts.tolist()

        recv_counts = torch.empty_like(send_counts)
        dist.all_to_all_single(recv_counts, send_counts, group=cpu_group)
        recv_splits = recv_counts.tolist()
        total_recv = int(recv_counts.sum().item())

        pair_tok = torch.arange(n_routes, device=x_shard.device) // self.top_k
        send_x = x_shard[pair_tok[perm[:total_send]]].contiguous()
        send_ids = flat_ids[perm[:total_send]].to(torch.int32).contiguous()
        recv_x = torch.empty(
            (total_recv, hidden), dtype=x_shard.dtype, device=x_shard.device
        )
        recv_ids = torch.empty((total_recv,), dtype=torch.int32, device=x_shard.device)
        dist.all_to_all_single(
            recv_x, send_x, recv_splits, send_splits, group=cpu_group
        )
        dist.all_to_all_single(
            recv_ids, send_ids, recv_splits, send_splits, group=cpu_group
        )

        if total_recv > 0:
            rows = self.experts(
                recv_x,
                torch.ones((total_recv, 1), dtype=weights.dtype),
                recv_ids[:, None],
            )
            normed = (
                self.expert_output_norm(rows, recv_ids[:, None]).squeeze(1).contiguous()
            )
        else:
            normed = torch.empty(
                (0, hidden), dtype=x_shard.dtype, device=x_shard.device
            )

        combine_recv = torch.empty(
            (total_send, hidden), dtype=x_shard.dtype, device=x_shard.device
        )
        dist.all_to_all_single(
            combine_recv, normed, send_splits, recv_splits, group=cpu_group
        )
        combine_full = torch.zeros(
            (n_routes, hidden), dtype=x_shard.dtype, device=x_shard.device
        )
        combine_full[:total_send] = combine_recv
        unpermuted = combine_full[inv_perm].reshape(t_shard, self.top_k, hidden)
        valid_2d = valid.reshape(t_shard, self.top_k)
        unpermuted = unpermuted.masked_fill(~valid_2d[..., None], 0)
        w = (
            weights.float()
            if self.experts.topk_weights_float32
            else weights.to(x_shard.dtype)
        )
        w = w.masked_fill(~valid_2d, 0)
        return (unpermuted * w.unsqueeze(-1)).sum(dim=1).to(x_shard.dtype)

    def _ep_all_to_all_forward(
        self,
        x: torch.Tensor,
        *,
        sequence_parallel: bool = False,
        num_tokens: int | torch.SymInt | None = None,
        return_shared_pair: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        tokens: int | torch.SymInt = (
            num_tokens if sequence_parallel and num_tokens is not None else x.shape[0]
        )
        padding_state = token_padding._padding_state
        # Pad by 1 before slicing so SymPy guards s0 <= max_len + 1 rather than
        # collapsing s0 == max_len when SP already guards s0 >= max_len.
        is_padding = (
            F.pad(padding_state.local_padding_mask, (0, 1))[:tokens]
            if padding_state is not None
            else None
        )
        valid_2d: torch.Tensor | None = None
        tp_rank_buf = cast(torch.Tensor, self.tp_rank_buf)
        if sequence_parallel:
            assert self.tp_size > 1 and num_tokens is not None
            t_shard = x.shape[0]
            if is_padding is not None:
                valid_tok = (
                    (~is_padding)
                    .reshape(self.tp_size, t_shard)
                    .index_select(0, tp_rank_buf)
                    .squeeze(0)
                )
                valid_2d = valid_tok[:, None]
                x_shard = x
            else:
                # Keep the same tp_rank_buf graph placeholder across trace variants.
                x_shard = dense_sequence_parallel.replicated_tokens(
                    x, t_shard, tp_rank_buf
                )
            weights, ids = self.route(x_shard)
        elif self.tp_size > 1:
            t_shard = (tokens + self.tp_size - 1) // self.tp_size
            pad_rows = t_shard * self.tp_size - tokens
            x_padded = F.pad(x, (0, 0, 0, pad_rows)) if pad_rows else x
            x_shard = (
                x_padded.reshape(self.tp_size, t_shard, -1)
                .index_select(0, tp_rank_buf)
                .squeeze(0)
            )
            weights, ids = self.route(x_shard)
            if is_padding is not None or pad_rows:
                if is_padding is not None:
                    valid_full = ~is_padding
                    if pad_rows:
                        pad_false = torch.zeros(
                            pad_rows, device=x.device, dtype=torch.bool
                        )
                        valid_full = torch.cat([valid_full, pad_false], dim=0)
                else:
                    valid_full = (
                        torch.arange(
                            t_shard * self.tp_size,
                            device=x.device,
                            dtype=torch.int32,
                        )
                        < tokens
                    )
                valid_tok = (
                    valid_full.reshape(self.tp_size, t_shard)
                    .index_select(0, tp_rank_buf)
                    .squeeze(0)
                )
                valid_2d = valid_tok[:, None]
        else:
            x_shard = x
            weights, ids = self.route(x_shard)
            if is_padding is not None:
                valid_2d = (~is_padding)[:, None]

        if valid_2d is not None:
            weights = torch.where(valid_2d, weights, torch.zeros_like(weights))
            ids = torch.where(valid_2d, ids, torch.full_like(ids, -1))

        if envs.VLLM_TPU_ERGO_EP_OVERLAP_SHARED_EXPERT and self.tp_size > 1:
            if sequence_parallel:
                x_full = (
                    all_gather_tokens_fp8_wire(x_shard, tokens)
                    if envs.VLLM_TPU_ERGO_SP_FP8_AG
                    else dense_sequence_parallel.all_gather_tokens(x_shard, tokens)
                )
                if x_shard.device.type == "tpu":
                    routed_shard, shared_partial = self._call_ep_a2a_op(
                        x_shard,
                        weights,
                        ids,
                        shared_inputs=(
                            x_full,
                            _linear_kn_weight(self.shared_up_proj),
                            _linear_kn_weight(self.shared_down_proj),
                        ),
                    )
                else:
                    routed_shard = self._cpu_ep_all_to_all(x_shard, weights, ids)
                    shared_partial = self._shared_expert_partial(x_full)
                if (
                    envs.VLLM_TPU_ERGO_EP_INCOND_SHARED_RS
                    and x_shard.device.type == "tpu"
                ):
                    shared_sum = shared_partial
                else:
                    shared_sum = tensor_model_parallel_reduce_scatter(
                        shared_partial.contiguous(), 0
                    )
                if return_shared_pair:
                    return routed_shard.to(x_shard.dtype), shared_sum.to(x_shard.dtype)
                shared_out = self.shared_expert_output_norm(shared_sum)
                return routed_shard.to(x_shard.dtype) + shared_out

            # Match SP's placeholder lift order (`experts.*` before `shared_*`)
            # so non-SP and SP trace variants share one graph_signature.
            routed_shard = (
                self._call_ep_a2a_op(x_shard, weights, ids)
                if x_shard.device.type == "tpu"
                else self._cpu_ep_all_to_all(x_shard, weights, ids)
            )
            routed = get_tp_group().all_gather(routed_shard.contiguous(), dim=0)[
                :tokens
            ]
            if return_shared_pair:
                shared_sum = self.shared_expert(x, apply_norm=False)
                return routed.to(x.dtype), shared_sum
            shared_out = self.shared_expert(x)
            return routed.to(x.dtype) + shared_out

        # Run the independent local/TP shared expert before entering the EP
        # all-to-all barrier so XLA LHS can overlap MXU/TP work with EP comms.
        shared_out = (
            self._shared_expert_sp(x_shard, tokens, apply_norm=not return_shared_pair)
            if sequence_parallel
            else self.shared_expert(x, apply_norm=not return_shared_pair)
        )

        if x_shard.device.type == "tpu":
            routed_shard = self._call_ep_a2a_op(x_shard, weights, ids)
        else:
            routed_shard = self._cpu_ep_all_to_all(x_shard, weights, ids)

        if sequence_parallel or self.tp_size <= 1:
            if return_shared_pair:
                return routed_shard.to(x_shard.dtype), shared_out
            return routed_shard.to(x_shard.dtype) + shared_out
        routed = get_tp_group().all_gather(routed_shard.contiguous(), dim=0)[:tokens]
        if return_shared_pair:
            return routed.to(x.dtype), shared_out
        return routed.to(x.dtype) + shared_out

    def forward(
        self,
        x: torch.Tensor,
        *,
        sequence_parallel: bool = False,
        num_tokens: int | torch.SymInt | None = None,
        return_shared_pair: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if self.use_ep_all_to_all:
            return self._ep_all_to_all_forward(
                x,
                sequence_parallel=sequence_parallel,
                num_tokens=num_tokens,
                return_shared_pair=return_shared_pair,
            )
        full_x = (
            dense_sequence_parallel.all_gather_tokens(x, num_tokens)
            if sequence_parallel and num_tokens is not None
            else x
        )
        # Gather hidden states once across DP and run replicated routing on the
        # gathered batch, avoiding two extra DP collectives for weights/ids.
        routed_x = self._dp_all_gather(full_x) if self.dp_group is not None else full_x
        weights, ids = self.route(routed_x)
        ids = _remap_expert_ids(
            ids, cast("torch.Tensor | None", self._logical_slot_map)
        )
        routed = self.experts(
            routed_x,
            weights,
            ids,
            expert_output_scale=self.expert_output_norm.scale,
            expert_output_norm_eps=self.expert_output_norm.eps,
        )
        if self.dp_group is not None:
            # Scatter in activation dtype (BF16) to halve DP ICI bytes, then
            # upcast to FP32 for the packed TP all-reduce with shared_partial.
            routed = self._dp_reduce_scatter(routed)
        shared_partial = self._shared_expert_partial(full_x)
        if sequence_parallel:
            assert self.tp_size > 1 and num_tokens is not None
            if self.use_ep:
                routed = tensor_model_parallel_reduce_scatter(
                    routed.float().contiguous(), 0
                )
            else:
                routed = dense_sequence_parallel.slice_token_shard(
                    routed,
                    num_tokens,
                    cast(torch.Tensor, self.tp_rank_buf),
                    self.tp_size,
                )
            shared_sum = tensor_model_parallel_reduce_scatter(
                shared_partial.contiguous(), 0
            )
            if return_shared_pair:
                return routed.to(x.dtype), shared_sum.to(x.dtype)
            return routed.to(x.dtype) + self.shared_expert_output_norm(
                shared_sum.to(x.dtype)
            )
        # Pack FP32 routed and shared TP partials into one all-reduce before
        # rounding shared_sum to x.dtype for the nonlinear shared_expert_output_norm.
        if self.tp_size > 1:
            if self.use_ep:
                tokens = full_x.shape[0]
                combined = tensor_model_parallel_all_reduce(
                    torch.cat(
                        [routed.float(), shared_partial.float()], dim=0
                    ).contiguous()
                )
                routed, shared_sum = combined.split(tokens, dim=0)
            else:
                # Keep self.tp_rank_buf lifted across SP and non-SP traces.
                routed = dense_sequence_parallel.replicated_tokens(
                    routed,
                    full_x.shape[0],
                    cast(torch.Tensor, self.tp_rank_buf),
                )
                shared_sum = tensor_model_parallel_all_reduce(
                    shared_partial.contiguous()
                )
        else:
            shared_sum = shared_partial
        if return_shared_pair:
            return routed.to(full_x.dtype), shared_sum.to(full_x.dtype)
        return routed.to(full_x.dtype) + self.shared_expert_output_norm(
            shared_sum.to(full_x.dtype)
        )
