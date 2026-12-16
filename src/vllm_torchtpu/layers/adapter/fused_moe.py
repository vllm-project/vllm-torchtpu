# Copyright 2025 Google LLC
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
"""Torch bridge for fused MoE based on fused_moe_func in fused_moe_gmm."""

import enum
import functools
from collections.abc import Callable
from typing import Any

import torch
from torch_tpu._internal import pallas
from vllm.config import get_current_vllm_config_or_none

import vllm_torchtpu.envs as envs
from vllm_torchtpu.layers.core.fused_moe_gmm import (
    fused_moe_func,
    fused_moe_func_dual_overlap,
    fused_moe_func_dual_overlap_fp8_lhs,
    fused_moe_func_dual_overlap_fp8_lhs_split,
    fused_moe_func_dual_overlap_rgr_state,
    fused_moe_func_dual_overlap_split,
    fused_moe_func_fp8_lhs,
    fused_moe_func_fp8_lhs_split,
    fused_moe_func_overlap,
    fused_moe_func_overlap_fp8_lhs,
    fused_moe_func_overlap_split,
    fused_moe_func_prequant_x,
    fused_moe_func_sorted,
    fused_moe_func_split,
    promote_mxfp4_to_kmajor_fp8,
    quantize_to_native_fp4_kmajor,
    requant_mxfp4_unpack_kmajor,
    requant_unpack_kmajor,
    resolve_onehot_permute_threshold,
    sp_optimization_barrier_pair_jax,
    unpack_fp4_to_e2m1,
)
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.moe_reference_parity import (
    SILU_BF16_KEY,
    get_moe_reference_parity,
)

logger = init_logger(__name__)


_kernel_instance_counter = 0
_sp_opt_barrier_pair_op: Callable | None = None


def prebuild_sp_opt_barrier_pair() -> Callable:
    """Prebuild and cache the 2-tensor ``lax.optimization_barrier`` custom op."""
    global _sp_opt_barrier_pair_op
    if _sp_opt_barrier_pair_op is None:
        op = pallas.jax_op(
            "pallas::ergo_sp_opt_barrier_pair", sp_optimization_barrier_pair_jax
        )
        op.register_fake(
            lambda a, b: (torch.empty_like(a), torch.empty_like(b))
        )
        _sp_opt_barrier_pair_op = op
    return _sp_opt_barrier_pair_op


def sp_optimization_barrier_pair(
    a: torch.Tensor, b: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Enforce zero-copy XLA scheduling dependency across two SP TPU tensors."""
    if a.device.type == "tpu":
        return prebuild_sp_opt_barrier_pair()(a, b)
    return a, b
_fused_moe_kernel_cache: dict[tuple[Any, ...], Callable] = {}
_load_kmajor_fp4_op = None
_requant_kmajor_fp4_ops: dict[int, Callable] = {}
_requant_mxfp4_kmajor_fp4_ops: dict[tuple[int, bool], Callable] = {}
_promote_kmajor_fp8_ops: dict[int, Callable] = {}
_quantize_native_fp4_kmajor_ops: dict[tuple[int, bool], Callable] = {}


def resolve_activation_name(activation: Any) -> str:
    """Plain string for vLLM's MoE activation enum or string."""
    if isinstance(activation, enum.Enum):
        return activation.value
    return activation.value if hasattr(activation, "value") else str(activation)


def resolve_silu_bf16(activation: str, enabled: bool) -> str:
    """Return gmm_v2's "silu_bf16" for "silu" when `enabled`.

    Called once per layer at weight load, outside jit, so the name is a static
    argument of every compiled MoE program and every kernel cache key. The v2
    fused EP, fused decode, TP decode and dense-expert kernels fuse only
    "silu" and decline "silu_bf16" in their admission checks, so the layer
    runs on gmm_v2; the adaptive fused EP kernel raises on it at startup.
    Other activations, including the clamped "silu_and_mul_with_clamp", are
    returned unchanged.
    """
    return "silu_bf16" if enabled and activation == "silu" else activation


def get_fused_moe_activation(activation, moe_config) -> str:
    """Encode vLLM's activation config for the Pallas GMM kernel."""
    activation = resolve_activation_name(activation)
    if activation != "situ":
        return activation

    beta = moe_config.activation_situ_beta
    linear_beta = moe_config.activation_situ_linear_beta
    assert beta is not None
    return f"situ:{beta}:{'none' if linear_beta is None else linear_beta}"


class TpuMoEActivationMixin:
    """Holds the Pallas GMM kernel's activation string for one MoE layer.

    Written by process_weights_after_loading, read by apply_monolithic.
    vLLM builds one quant method per MoE layer, so the method is the right
    owner. Defines no __init__, so it does not disturb the upstream
    __init__s these methods deliberately bypass; mix it in ahead of the
    upstream class.
    """

    _tpu_activation_str: str | None = None
    # additional_config["tpu_moe_topk_weights_float32"], set with the
    # activation at weight load.
    _tpu_topk_weights_float32: bool = False

    def _resolve_tpu_activation(self, layer) -> str:
        """Encode this layer's activation for the kernel.

        Overridden where a method needs a different encoding -- the string
        is not uniformly recomputable from layer.activation.
        """
        return get_fused_moe_activation(layer.activation, layer.moe_config)

    def _set_tpu_activation(self, layer) -> str:
        """Resolve and store; returns it, since callers also use it locally.

        Also applies the MoE reference-parity settings (moe_reference_parity.py).
        Runs at weight load, so the `additional_config` read and the logging
        stay out of the compiled forward.
        """
        parity = get_moe_reference_parity(get_current_vllm_config_or_none())
        self._tpu_topk_weights_float32 = parity.topk_weights_float32
        activation = self._resolve_tpu_activation(layer)
        resolved = resolve_silu_bf16(activation, parity.silu_bf16)
        if resolved != activation:
            logger.info_once(
                "additional_config[%r]=true: SiLU MoE layers run gmm_v2 with "
                "activation 'silu_bf16'; the v2 fused EP, fused decode, TP "
                "decode and dense-expert MoE kernels, which fuse only 'silu', "
                "are not used.",
                SILU_BF16_KEY,
            )
            if envs.TPU_MOE_DENSE_EXPERT_THRESHOLD > 0:
                logger.warning_once(
                    "additional_config[%r]=true turns off the dense-expert MoE "
                    "path that TPU_MOE_DENSE_EXPERT_THRESHOLD=%d selects: "
                    "dense_expert_moe fuses only 'silu'.",
                    SILU_BF16_KEY,
                    envs.TPU_MOE_DENSE_EXPERT_THRESHOLD,
                )
        self._tpu_activation_str = resolved
        return resolved


def load_kmajor_fp4(w_u8: torch.Tensor) -> torch.Tensor:
    """One-time load transform: packed uint8 ``[..., N, K//2]`` -> native
    fp4 ``torch.float4_e2m1fn_x2`` ``[..., K, N]`` (K-major).

    Unpacks (bitcast uint8 -> float4_e2m1fn) and transposes the contracting axis
    to gmm_v2's K-major layout ONCE at load. The result is stored as a native-fp4
    Parameter, so the forward hands it straight to gmm_v2 with no per-forward
    unpack or transpose (which keeps the 480B HBM footprint bounded). Requires
    torch_tpu's native ``torch.float4_e2m1fn_x2`` dtype
    (google-pytorch/torch_tpu#1560).
    """
    global _load_kmajor_fp4_op
    if _load_kmajor_fp4_op is None:
        _load_kmajor_fp4_op = pallas.jax_op(
            "pallas::nvfp4_load_kmajor", unpack_fp4_to_e2m1
        )
    return _load_kmajor_fp4_op(w_u8)


def requant_load_kmajor_fp4(
    w_u8: torch.Tensor, scale_f: torch.Tensor, block: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """W4A8 requant + K-major load in one JAX op (matches tpu-inference). Takes
    the packed uint8 weight ``[..., N, K//2]`` + its fused fp32 block-16 scale
    ``[..., N, K//16]``; returns native-fp4 ``torch.float4_e2m1fn_x2`` ``[...,
    K, N]`` requantized to ``block`` plus the fp32 kernel scale ``[...,
    K//block, 1, N]``. Doing the dequant+requant in JAX (vs torch) avoids
    materializing the dequantized weight on the host and rounds to fp4 with the
    same cast the kernel reads."""
    op = _requant_kmajor_fp4_ops.get(block)
    if op is None:
        op = pallas.jax_op(
            f"pallas::nvfp4_requant_kmajor_b{block}",
            functools.partial(requant_unpack_kmajor, block=block),
        )
        _requant_kmajor_fp4_ops[block] = op
    return op(w_u8, scale_f)


def requant_mxfp4_load_kmajor_fp4(
    w_u8: torch.Tensor,
    scale_u8: torch.Tensor,
    block: int,
    *,
    compact_3d: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Opt-in MXFP4 block-32 -> MSE-optimal ``block >= 128`` native FP4 load op.

    Takes packed MXFP4 ``[..., N, K//2]`` + uint8 UE8M0 ``[..., N, K//32]``;
    returns unpacked K-major ``float4_e2m1fn`` ``[..., K, N]`` + FP32 scale
    ``[..., K//block, 1, N]`` (or 3D ``[..., K//block, N]`` when
    ``compact_3d=True`` for zero-copy W4A8 decode/prefill, W16-Q1b).
    """
    key = (block, bool(compact_3d))
    op = _requant_mxfp4_kmajor_fp4_ops.get(key)
    if op is None:
        suffix = "_3d" if compact_3d else ""
        op = pallas.jax_op(
            f"pallas::mxfp4_requant_kmajor_b{block}{suffix}",
            functools.partial(
                requant_mxfp4_unpack_kmajor, block=block, compact_3d=bool(compact_3d)
            ),
        )
        _requant_mxfp4_kmajor_fp4_ops[key] = op
    return op(w_u8, scale_u8)


def promote_load_kmajor_mxfp4_to_fp8(
    w_u8: torch.Tensor, scale_u8: torch.Tensor, block: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """One-time load transform: packed MXFP4 ``[..., N, K//2]`` + UE8M0
    ``[..., N, K//32]`` -> lossless K-major ``float8_e4m3fn`` ``[..., K, N]``
    + power-of-2 FP32 scale ``[..., K//block, 1, N]`` (``block <= 0`` means
    per-channel ``block = K``). Unlocks native W8A8 FP8 MXU in ``gmm_v2``.
    """
    tag = "pc" if block <= 0 else f"b{block}"
    op = _promote_kmajor_fp8_ops.get(block)
    if op is None:
        op = pallas.jax_op(
            f"pallas::mxfp4_promote_kmajor_fp8_{tag}",
            functools.partial(promote_mxfp4_to_kmajor_fp8, block=block),
        )
        _promote_kmajor_fp8_ops[block] = op
    return op(w_u8, scale_u8)


def quantize_native_fp4_kmajor(
    w: torch.Tensor, block: int, pack: bool = True
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize an already-dequantized, K-major float weight to native FP4.

    ``pack=False`` hands the weight back as ``torch.float4_e2m1fn_x2`` rather
    than packed uint8 -- the form the fused EP MoE kernel takes. The two are
    distinct traced programs with distinct op names, so the cache is keyed on
    both: one qualname serving two closures would silently dispatch to
    whichever registered first.
    """
    key = (block, pack)
    op = _quantize_native_fp4_kmajor_ops.get(key)
    if op is None:
        op = pallas.jax_op(
            f"pallas::nvfp4_quantize_native_kmajor_b{block}"
            f"{'' if pack else '_unpacked'}",
            functools.partial(quantize_to_native_fp4_kmajor, block=block, pack=pack),
        )
        _quantize_native_fp4_kmajor_ops[key] = op
    return op(w)


def _allocate_kernel_instance_id() -> int:
    global _kernel_instance_counter
    kernel_instance_id = _kernel_instance_counter
    _kernel_instance_counter += 1
    return kernel_instance_id


def _build_fused_moe_custom_op(
    *,
    topk: int,
    activation: str,
    use_ep: bool,
    skip_padded_tokens: bool,
    rhs_quant_dtype=None,
    topk_weights_float32: bool = False,
    return_rows: bool = False,
    expert_output_norm_eps: float = 1e-12,
    ep_num_replicas: int = 1,
    ep_size: int = 1,
    has_overlap_tensor: bool = False,
    return_sorted: bool = False,
    has_hidden_scale: bool = False,
    split_output_halves: bool = False,
    return_early_gate: bool = False,
    has_prequant_x: bool = False,
    halfcube_ep8: bool = False,
    return_rgr_state: bool = False,
) -> Callable:
    kernel_instance_id = _allocate_kernel_instance_id()
    op_name = f"pallas::fused_moe_kernel_{kernel_instance_id}"

    # TODO: once the pod's vLLM includes --moe-backend (added upstream in
    # vLLM PR #33807, 2026-03-01; absent in the 0.19.0 we run), register the
    # SparseCore vs plain variants through that selector + the MoE oracle
    # instead of this env flag -- the MoE analog of how #191 moved batched
    # RPA onto --attention-backend CUSTOM. Note MoEBackend has no CUSTOM slot
    # yet, so that also needs an upstream OOT-backend hook.
    use_sparse_core = envs.USE_MOE_SPARSE_CORE

    # Pass experts_start as a runtime tensor rather than static closure arg so every EP
    # rank compiles an identical program.
    # See fa8faaf5 for background on rank-uniform sharding in compiled Pallas graphs.
    if return_sorted:
        if (
            has_overlap_tensor
            or has_hidden_scale
            or split_output_halves
            or return_early_gate
        ):
            raise ValueError(
                "return_sorted=True cannot be combined with overlap_tensor, hidden_scale, split_output_halves, or return_early_gate"
            )
        target_fn: Callable = fused_moe_func_sorted
    elif return_rgr_state:
        if return_rows or not has_overlap_tensor or has_hidden_scale:
            raise ValueError(
                "return_rgr_state=True requires has_overlap_tensor=True, "
                "return_rows=False, and has_hidden_scale=False"
            )
        target_fn = fused_moe_func_dual_overlap_rgr_state
    elif return_early_gate:
        if return_rows or not has_overlap_tensor:
            raise ValueError(
                "return_early_gate=True requires has_overlap_tensor=True and return_rows=False"
            )
        if split_output_halves:
            target_fn = (
                fused_moe_func_dual_overlap_fp8_lhs_split
                if has_hidden_scale
                else fused_moe_func_dual_overlap_split
            )
        else:
            target_fn = (
                fused_moe_func_dual_overlap_fp8_lhs
                if has_hidden_scale
                else fused_moe_func_dual_overlap
            )
    elif split_output_halves:
        if return_rows or (has_hidden_scale and has_overlap_tensor):
            raise ValueError(
                "split_output_halves=True cannot be combined with return_rows or both hidden_scale and overlap_tensor"
            )
        if has_hidden_scale:
            target_fn = fused_moe_func_fp8_lhs_split
        elif has_overlap_tensor:
            target_fn = fused_moe_func_overlap_split
        else:
            target_fn = fused_moe_func_split
    elif has_hidden_scale and has_overlap_tensor:
        target_fn = fused_moe_func_overlap_fp8_lhs
    elif has_hidden_scale:
        target_fn = fused_moe_func_fp8_lhs
    elif has_prequant_x:
        if (
            has_overlap_tensor
            or has_hidden_scale
            or split_output_halves
            or return_early_gate
            or return_rows
        ):
            raise ValueError(
                "has_prequant_x=True cannot be combined with overlap_tensor, hidden_scale, split_output_halves, return_early_gate, or return_rows"
            )
        target_fn = fused_moe_func_prequant_x
    elif has_overlap_tensor:
        target_fn = fused_moe_func_overlap
    else:
        target_fn = fused_moe_func
    wrapped_fn = functools.partial(
        target_fn,
        topk=topk,
        activation=activation,
        use_ep=use_ep,
        use_sparse_core=use_sparse_core,
        onehot_moe_permute_threshold=resolve_onehot_permute_threshold(),
        rhs_quant_dtype=rhs_quant_dtype,
        skip_padded_tokens=skip_padded_tokens,
        topk_weights_float32=topk_weights_float32,
        return_rows=return_rows,
        expert_output_norm_eps=expert_output_norm_eps,
        ep_num_replicas=ep_num_replicas,
        ep_size=ep_size,
        halfcube_ep8=halfcube_ep8,
    )

    fused_moe_kernel_impl = pallas.jax_op(op_name, wrapped_fn)

    # We must overwrite the default fake implementation as vLLM uses dynamic
    # dimensions for the hidden_states.
    def _fake_fused_moe(hidden_states, *args, **kwargs):
        out_dtype = torch.bfloat16 if has_hidden_scale else hidden_states.dtype
        num_tokens, raw_h = hidden_states.shape
        hidden_size = (
            raw_h * 4
            if (has_hidden_scale and hidden_states.dtype == torch.int32)
            else raw_h
        )
        if return_rgr_state:
            padded_num_tokens = num_tokens
            try:
                from jax.experimental.pallas import tpu as pltpu
                from vllm_torchtpu.kernels.sparse_core.ragged_gather_reduce_v3 import (
                    partition_counts as rgr3_partition_counts,
                )

                _, nrp = rgr3_partition_counts(
                    hidden_size // 2, pltpu.get_tpu_info()
                )
                tok_align = nrp * 64
                if isinstance(num_tokens, int) and tok_align > 0:
                    padded_num_tokens = (
                        (num_tokens + tok_align - 1) // tok_align
                    ) * tok_align
            except Exception:
                padded_num_tokens = num_tokens
            m_pad = num_tokens * topk
            route_m_pad = padded_num_tokens * topk
            gmm2_res = hidden_states.new_empty((m_pad, hidden_size), dtype=out_dtype)
            rstd_sorted = hidden_states.new_empty((m_pad,), dtype=torch.float32)
            route_meta = hidden_states.new_empty((route_m_pad,), dtype=torch.int32)
            route_weights = hidden_states.new_empty(
                (route_m_pad,), dtype=torch.float32
            )
            route_counts = hidden_states.new_empty(
                (padded_num_tokens // 4,), dtype=torch.int32
            )
            early_gate = hidden_states.new_empty((1,), dtype=torch.int32)
            return (
                gmm2_res,
                rstd_sorted,
                route_meta,
                route_weights,
                route_counts,
                early_gate,
                torch.empty_like(args[-1]),
            )
        if return_sorted:
            m_pad = num_tokens * topk
            sorted_rows = hidden_states.new_empty((m_pad, hidden_size), dtype=out_dtype)
            route_ids = hidden_states.new_empty((m_pad,), dtype=torch.int32)
            local_count = hidden_states.new_empty((1,), dtype=torch.int32)
            return sorted_rows, route_ids, local_count
        if split_output_halves:
            half = hidden_size // 2
            out0 = hidden_states.new_empty((num_tokens, half), dtype=out_dtype)
            out1 = hidden_states.new_empty((num_tokens, half), dtype=out_dtype)
            if has_overlap_tensor:
                if return_early_gate:
                    early_gate = hidden_states.new_empty((1,), dtype=torch.int32)
                    return out0, out1, early_gate, torch.empty_like(args[-1])
                return out0, out1, torch.empty_like(args[-1])
            return out0, out1
        if return_rows:
            out = hidden_states.new_empty(
                (num_tokens, topk, hidden_size), dtype=out_dtype
            )
        else:
            out = hidden_states.new_empty((num_tokens, hidden_size), dtype=out_dtype)
        if has_overlap_tensor:
            if return_early_gate:
                early_gate = hidden_states.new_empty((1,), dtype=torch.int32)
                return out, early_gate, torch.empty_like(args[-1])
            return out, torch.empty_like(args[-1])
        return out

    fused_moe_kernel_impl.register_fake(_fake_fused_moe)
    return fused_moe_kernel_impl


def _get_fused_moe_custom_op(
    *,
    topk: int,
    activation: str,
    use_ep: bool,
    rhs_quant_dtype=None,
    skip_padded_tokens: bool,
    has_row_info: bool,
    topk_weights_float32: bool = False,
    return_rows: bool = False,
    has_expert_output_norm: bool = False,
    expert_output_norm_eps: float = 1e-12,
    ep_num_replicas: int = 1,
    ep_size: int = 1,
    has_overlap_tensor: bool = False,
    return_sorted: bool = False,
    has_hidden_scale: bool = False,
    split_output_halves: bool = False,
    return_early_gate: bool = False,
    has_prequant_x: bool = False,
    halfcube_ep8: bool = False,
    return_rgr_state: bool = False,
) -> Callable:
    # A custom op is always called with the same operands, so variants that
    # take ``row_info``, ``expert_output_norm_scale``, ``overlap_tensor``,
    # ``hidden_scale``, or ``prequant_x`` are separate ops.
    cache_key = (
        topk,
        activation,
        use_ep,
        rhs_quant_dtype,
        skip_padded_tokens,
        topk_weights_float32,
        has_row_info,
        return_rows,
        has_expert_output_norm,
        float(expert_output_norm_eps) if has_expert_output_norm else 0.0,
        int(ep_num_replicas),
        int(ep_size) if use_ep else 1,
        has_overlap_tensor,
        return_sorted,
        has_hidden_scale,
        split_output_halves,
        return_early_gate,
        has_prequant_x,
        halfcube_ep8,
        return_rgr_state,
    )
    kernel = _fused_moe_kernel_cache.get(cache_key)
    if kernel is None:
        kernel = _build_fused_moe_custom_op(
            topk=topk,
            activation=activation,
            use_ep=use_ep,
            rhs_quant_dtype=rhs_quant_dtype,
            skip_padded_tokens=skip_padded_tokens,
            topk_weights_float32=topk_weights_float32,
            return_rows=return_rows,
            expert_output_norm_eps=expert_output_norm_eps,
            ep_num_replicas=int(ep_num_replicas),
            ep_size=int(ep_size) if use_ep else 1,
            has_overlap_tensor=has_overlap_tensor,
            return_sorted=return_sorted,
            has_hidden_scale=has_hidden_scale,
            split_output_halves=split_output_halves,
            return_early_gate=return_early_gate,
            has_prequant_x=has_prequant_x,
            halfcube_ep8=halfcube_ep8,
            return_rgr_state=return_rgr_state,
        )
        _fused_moe_kernel_cache[cache_key] = kernel
    return kernel


def prebuild_fused_moe_kernel(
    *,
    topk: int,
    activation: str,
    use_ep: bool,
    rhs_quant_dtype=None,
    skip_padded_tokens: bool | None = None,
    topk_weights_float32: bool = False,
    has_row_info: bool = False,
    return_rows: bool = False,
    has_expert_output_norm: bool = False,
    expert_output_norm_eps: float = 1e-12,
    ep_num_replicas: int = 1,
    ep_size: int = 1,
    has_overlap_tensor: bool = False,
    return_sorted: bool = False,
    has_hidden_scale: bool = False,
    split_output_halves: bool = False,
    return_early_gate: bool = False,
    has_prequant_x: bool = False,
    halfcube_ep8: bool = False,
    return_rgr_state: bool = False,
) -> None:
    """Prebuild and cache fused MoE custom op outside compile-time tracing.

    ``has_row_info=True`` prebuilds the op that ``fused_moe_gmm`` calls with a
    ``row_info`` tensor.
    """
    if skip_padded_tokens is None:
        skip_padded_tokens = envs.TPU_MOE_SKIP_PADDED_TOKENS
    _get_fused_moe_custom_op(
        topk=topk,
        activation=activation,
        use_ep=use_ep,
        rhs_quant_dtype=rhs_quant_dtype,
        skip_padded_tokens=skip_padded_tokens,
        has_row_info=has_row_info,
        topk_weights_float32=topk_weights_float32,
        return_rows=return_rows,
        has_expert_output_norm=has_expert_output_norm,
        expert_output_norm_eps=expert_output_norm_eps,
        ep_num_replicas=ep_num_replicas,
        ep_size=ep_size,
        has_overlap_tensor=has_overlap_tensor,
        return_sorted=return_sorted,
        has_hidden_scale=has_hidden_scale,
        split_output_halves=split_output_halves,
        return_early_gate=return_early_gate,
        has_prequant_x=has_prequant_x,
        halfcube_ep8=halfcube_ep8,
        return_rgr_state=return_rgr_state,
    )


def fused_moe_gmm(
    hidden_states: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    w1_scale: torch.Tensor | None,
    w2_scale: torch.Tensor | None,
    w1_bias: torch.Tensor | None,
    w2_bias: torch.Tensor | None,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    experts_start: torch.Tensor | None,
    topk: int,
    activation: str,
    rhs_quant_dtype=None,
    skip_padded_tokens: bool | None = None,
    topk_weights_float32: bool = False,
    row_info: torch.Tensor | None = None,
    return_rows: bool = False,
    expert_output_norm_scale: torch.Tensor | None = None,
    expert_output_norm_eps: float = 1e-12,
    ep_num_replicas: int = 1,
    ep_size: int = 1,
    overlap_tensor: torch.Tensor | None = None,
    return_sorted: bool = False,
    hidden_scale: torch.Tensor | None = None,
    split_output_halves: bool = False,
    return_early_gate: bool = False,
    prequant_x: tuple[torch.Tensor, torch.Tensor] | None = None,
    halfcube_ep8: bool = False,
    return_rgr_state: bool = False,
) -> (
    torch.Tensor
    | tuple[torch.Tensor, torch.Tensor]
    | tuple[torch.Tensor, torch.Tensor, torch.Tensor]
    | tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
    | tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]
):
    """Fused MoE forward pass with precomputed routing.

    With ``skip_padded_tokens`` and a ``row_info`` tensor (1-element int32,
    the valid prefix row count), the kernel excludes padded rows by row index;
    without ``row_info`` it drops routes whose routing weight is zero.

    ``experts_start`` is the first global expert id owned by this shard under
    linear EP placement (or ``None`` for non-EP) -- see
    ``moe_routing.get_experts_start_buffer``. It must be a 0-d int32 tensor
    (a persistent buffer registered once per layer), not a Python int: every
    EP rank owns a different value, and passing it as real tensor data (vs.
    binding it as a Python int into the compiled closure) keeps the compiled
    program identical across ranks. The kernel remaps global ids to local ids
    with an elementwise subtract and masks non-local experts. When present,
    the sparse-core parity path dispatches ragged gather/gather-reduce.

    With ``return_rows`` the result is the unweighted expert rows
    [num_tokens, topk, hidden].

    With ``expert_output_norm_scale`` ([E_local, hidden], float32) per-expert
    FP32 RMSNorm (rounded to ``hidden_states.dtype``) is fused directly after
    the down-projection in sorted expert-major order before unpermute/combine.
    """
    if skip_padded_tokens is None:
        skip_padded_tokens = envs.TPU_MOE_SKIP_PADDED_TOKENS
    use_ep = experts_start is not None
    fused_moe = _get_fused_moe_custom_op(
        topk=topk,
        activation=activation,
        use_ep=use_ep,
        rhs_quant_dtype=rhs_quant_dtype,
        skip_padded_tokens=skip_padded_tokens,
        has_row_info=row_info is not None,
        topk_weights_float32=topk_weights_float32,
        return_rows=return_rows,
        has_expert_output_norm=expert_output_norm_scale is not None,
        expert_output_norm_eps=expert_output_norm_eps,
        ep_num_replicas=ep_num_replicas,
        ep_size=ep_size,
        has_overlap_tensor=overlap_tensor is not None,
        return_sorted=return_sorted,
        has_hidden_scale=hidden_scale is not None,
        split_output_halves=split_output_halves,
        return_early_gate=return_early_gate,
        has_prequant_x=prequant_x is not None,
        halfcube_ep8=halfcube_ep8,
        return_rgr_state=return_rgr_state,
    )
    if experts_start is None:
        # The compiled program for use_ep=False never reads this operand
        # (see the `if use_ep:` guard in fused_moe_func), but the custom op
        # still needs a concrete tensor to call with a fixed arity.
        experts_start = torch.zeros((), dtype=torch.int32, device=hidden_states.device)
    extra_args: tuple[torch.Tensor | None, ...]
    if hidden_scale is not None and overlap_tensor is not None:
        extra_args = (row_info, expert_output_norm_scale, hidden_scale, overlap_tensor)
    elif hidden_scale is not None:
        extra_args = (row_info, expert_output_norm_scale, hidden_scale)
    elif overlap_tensor is not None:
        extra_args = (row_info, expert_output_norm_scale, overlap_tensor)
    elif prequant_x is not None:
        extra_args = (row_info, expert_output_norm_scale, prequant_x[0], prequant_x[1])
    elif expert_output_norm_scale is not None:
        extra_args = (row_info, expert_output_norm_scale)
    elif row_info is not None:
        extra_args = (row_info,)
    else:
        extra_args = ()
    return fused_moe(
        hidden_states,
        w1,
        w2,
        w1_scale,
        w2_scale,
        w1_bias,
        w2_bias,
        topk_weights,
        topk_ids,
        experts_start,
        *extra_args,
    )


_sc_rgr_half_ops: dict[tuple[int, int], Callable] = {}


def _get_sc_rgr_half_op(topk: int, half_idx: int) -> Callable:
    key = (int(topk), int(half_idx))
    op = _sc_rgr_half_ops.get(key)
    if op is None:
        from vllm_torchtpu.kernels.sparse_core.ragged_gather_reduce_v3 import (
            ergo_sc_col_split_h0,
            ragged_gather_reduce_single_half,
        )

        op_name = f"pallas::ergo_sc_rgr_v3_half_{key[1]}_k{key[0]}"
        wrapped = functools.partial(
            ragged_gather_reduce_single_half,
            half_idx=key[1],
            reduce_group_size=key[0],
        )
        op = pallas.jax_op(op_name, wrapped)

        def _fake_sc_rgr_half(
            gmm2_res,
            rstd_sorted,
            route_meta,
            route_weights,
            route_counts,
            gate,
        ):
            num_tokens = gmm2_res.shape[0] // key[0]
            full_hidden = int(gmm2_res.shape[1])
            h0 = ergo_sc_col_split_h0(full_hidden)
            out_hidden = h0 if key[1] == 0 else (full_hidden - h0)
            return gmm2_res.new_empty((num_tokens, out_hidden), dtype=gmm2_res.dtype)

        op.register_fake(_fake_sc_rgr_half)
        _sc_rgr_half_ops[key] = op
    return op


def prebuild_sc_rgr_half_op(*, topk: int, half_idx: int) -> None:
    """Eagerly register ``pallas::ergo_sc_rgr_v3_half_*`` outside ``torch.compile``."""
    _get_sc_rgr_half_op(topk, half_idx)


def sc_ragged_gather_reduce_half(
    gmm2_res: torch.Tensor,
    rstd_sorted: torch.Tensor,
    route_meta: torch.Tensor,
    route_weights: torch.Tensor,
    route_counts: torch.Tensor,
    gate: torch.Tensor,
    *,
    topk: int,
    half_idx: int,
) -> torch.Tensor:
    """Run decoupled single-half SparseCore RGR V3 gated by ``gate``."""
    op = _get_sc_rgr_half_op(topk, half_idx)
    return op(gmm2_res, rstd_sorted, route_meta, route_weights, route_counts, gate)
