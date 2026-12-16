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

import jax
import jax.numpy as jnp
import torch
from jax.sharding import NamedSharding
from jax.sharding import PartitionSpec as P
from torch_tpu._internal import pallas

import vllm_torchtpu.envs as envs
from vllm_torchtpu.kernels.collectives import combine_reduce_scatter as combine_rs
from vllm_torchtpu.layers.core.fused_moe_gmm import (
    TpSlicedExperts,
    fused_moe_func,
    quantize_to_native_fp4_kmajor,
    requant_unpack_kmajor,
    resolve_onehot_permute_threshold,
    unpack_fp4_to_e2m1,
)

_kernel_instance_counter = 0
_fused_moe_kernel_cache: dict[tuple[int, str, bool, Any, bool], Callable] = {}
_load_kmajor_fp4_op = None
_requant_kmajor_fp4_ops: dict[tuple[int, str], Callable] = {}
_quantize_native_fp4_kmajor_ops: dict[tuple[int, bool], Callable] = {}


def _resolve_activation_name(activation: Any) -> str:
    if isinstance(activation, enum.Enum):
        return activation.value
    return activation.value if hasattr(activation, "value") else str(activation)


def get_fused_moe_activation(activation, moe_config) -> str:
    """Encode vLLM's activation config for the Pallas GMM kernel."""
    activation = _resolve_activation_name(activation)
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

    def _resolve_tpu_activation(self, layer) -> str:
        """Encode this layer's activation for the kernel.

        Overridden where a method needs a different encoding -- the string
        is not uniformly recomputable from layer.activation.
        """
        return get_fused_moe_activation(layer.activation, layer.moe_config)

    def _set_tpu_activation(self, layer) -> str:
        """Resolve and store; returns it, since callers also use it locally."""
        self._tpu_activation_str = self._resolve_tpu_activation(layer)
        return self._tpu_activation_str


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
    w_u8: torch.Tensor, scale_f: torch.Tensor, block: int, scale_dtype: str = "float32"
) -> tuple[torch.Tensor, torch.Tensor]:
    """W4A8 requant + K-major load in one JAX op (matches tpu-inference). Takes
    the packed uint8 weight ``[..., N, K//2]`` + its fused fp32 block-16 scale
    ``[..., N, K//16]``; returns native-fp4 ``torch.float4_e2m1fn_x2`` ``[...,
    K, N]`` requantized to ``block`` plus the kernel scale ``[..., K//block,
    1, N]``: fp32, or bf16 pairs (scale_pairs) for ``scale_dtype`` bfloat16.
    Doing the dequant+requant in JAX (vs torch) avoids materializing the
    dequantized weight on the host and rounds to fp4 with the same cast the
    kernel reads."""
    key = (block, scale_dtype)
    op = _requant_kmajor_fp4_ops.get(key)
    if op is None:
        suffix = "" if scale_dtype == "float32" else f"_{scale_dtype}"
        op = pallas.jax_op(
            f"pallas::nvfp4_requant_kmajor_b{block}{suffix}",
            functools.partial(
                requant_unpack_kmajor, block=block, scale_dtype=jnp.dtype(scale_dtype)
            ),
        )
        _requant_kmajor_fp4_ops[key] = op
    return op(w_u8, scale_f)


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


def _op_variant(with_dual: bool, with_plan: bool) -> tuple:
    """The cache-key suffix of the op's extra operands."""
    return (True,) if with_dual else ("plan",) if with_plan else ()


def _build_fused_moe_custom_op(
    *,
    topk: int,
    activation: str,
    use_ep: bool,
    skip_padded_tokens: bool,
    rhs_quant_dtype=None,
    native_experts: int | None = None,
    with_dual: bool = False,
    with_plan: bool = False,
):
    assert not (with_dual and with_plan)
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
    wrapped_fn = functools.partial(
        # TPU_MOE_DUAL_LAYOUT_MAX_TOKENS: the op also takes the TP-sliced
        # experts (dense_fp4_dual), four tensors after the routed operands.
        # moe_route_select: the op also takes the routing kernel's fold plan,
        # four tensors after the routed operands.
        _fused_moe_dual_func
        if with_dual
        else _fused_moe_plan_func
        if with_plan
        else _fused_moe_plain_func,
        topk=topk,
        activation=activation,
        use_ep=use_ep,
        use_sparse_core=use_sparse_core,
        onehot_moe_permute_threshold=resolve_onehot_permute_threshold(),
        rhs_quant_dtype=rhs_quant_dtype,
        skip_padded_tokens=skip_padded_tokens,
        native_experts=native_experts,
    )

    fused_moe_kernel_impl = pallas.jax_op(op_name, wrapped_fn)

    # We must overwrite the default fake implementation as vLLM uses dynamic
    # dimensions for the hidden_states.
    def _fake_fused_moe(hidden_states, *args, **kwargs):
        return torch.empty_like(hidden_states)

    fused_moe_kernel_impl.register_fake(_fake_fused_moe)

    cache_key = (
        topk,
        activation,
        use_ep,
        rhs_quant_dtype,
        skip_padded_tokens,
        native_experts,
    ) + _op_variant(with_dual, with_plan)
    _fused_moe_kernel_cache[cache_key] = fused_moe_kernel_impl
    return fused_moe_kernel_impl


def _get_fused_moe_custom_op(
    *,
    topk: int,
    activation: str,
    use_ep: bool,
    rhs_quant_dtype=None,
    skip_padded_tokens: bool | None = None,
    native_experts: int | None = None,
    with_dual: bool = False,
    with_plan: bool = False,
):
    if skip_padded_tokens is None:
        skip_padded_tokens = envs.TPU_MOE_SKIP_PADDED_TOKENS
    cache_key = (
        topk,
        activation,
        use_ep,
        rhs_quant_dtype,
        skip_padded_tokens,
        native_experts,
    ) + _op_variant(with_dual, with_plan)
    kernel = _fused_moe_kernel_cache.get(cache_key)
    if kernel is not None:
        return kernel
    return _build_fused_moe_custom_op(
        topk=topk,
        activation=activation,
        use_ep=use_ep,
        rhs_quant_dtype=rhs_quant_dtype,
        skip_padded_tokens=skip_padded_tokens,
        native_experts=native_experts,
        with_dual=with_dual,
        with_plan=with_plan,
    )


def prebuild_fused_moe_kernel(
    *,
    topk: int,
    activation: str,
    use_ep: bool,
    rhs_quant_dtype=None,
    skip_padded_tokens: bool | None = None,
    native_experts: int | None = None,
    with_dual: bool = False,
    with_plan: bool = False,
) -> None:
    """Prebuild and cache fused MoE custom op outside compile-time tracing."""
    _get_fused_moe_custom_op(
        topk=topk,
        activation=activation,
        use_ep=use_ep,
        rhs_quant_dtype=rhs_quant_dtype,
        skip_padded_tokens=skip_padded_tokens,
        native_experts=native_experts,
        with_dual=with_dual,
        with_plan=with_plan,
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
    native_experts: int | None = None,
    tp_experts: tuple[torch.Tensor, ...] | None = None,
    fold_plan: tuple[torch.Tensor, ...] | None = None,
) -> torch.Tensor:
    """Fused MoE forward pass with precomputed routing.

    ``tp_experts`` holds the dual layout's TP-sliced experts in
    TpSlicedExperts' order (TPU_MOE_DUAL_LAYOUT_MAX_TOKENS, fused_moe_func);
    None (default) keeps the plain op. ``fold_plan``: the routing kernel's
    fold plan of these ids (moe_route_select, fused_moe_func's ``fold_plan``).

    ``experts_start`` is the first global expert id owned by this shard under
    linear EP placement (or ``None`` for non-EP) -- see
    ``moe_routing.get_experts_start_buffer``. It must be a 0-d int32 tensor
    (a persistent buffer registered once per layer), not a Python int: every
    EP rank owns a different value, and passing it as real tensor data (vs.
    binding it as a Python int into the compiled closure) keeps the compiled
    program identical across ranks. The kernel remaps global ids to local ids
    with an elementwise subtract and masks non-local experts. When present,
    the sparse-core parity path dispatches ragged gather/gather-reduce.
    """
    use_ep = experts_start is not None
    fused_moe = _get_fused_moe_custom_op(
        topk=topk,
        activation=activation,
        use_ep=use_ep,
        rhs_quant_dtype=rhs_quant_dtype,
        skip_padded_tokens=skip_padded_tokens,
        native_experts=native_experts,
        with_dual=tp_experts is not None,
        with_plan=fold_plan is not None,
    )
    if experts_start is None:
        # The compiled program for use_ep=False never reads this operand
        # (see the `if use_ep:` guard in fused_moe_func), but the custom op
        # still needs a concrete tensor to call with a fixed arity.
        experts_start = torch.zeros((), dtype=torch.int32, device=hidden_states.device)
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
        *(tp_experts or ()),
        *(fold_plan or ()),
    )


def _rows_shape(hidden_states: torch.Tensor) -> tuple[int, int]:
    """[T, H] of the shared ops' hidden states: e4m3 rows come as int32
    words [T, H / 4] on SP steps that gather them so (fused_moe_func)."""
    rows, cols = hidden_states.shape
    return rows, cols * (4 if hidden_states.dtype == torch.int32 else 1)


# Shared-expert-in-combine variant (TPU_MINIMAX_M3_SHARED_IN_COMBINE): the op
# also takes the shared expert's activation [T, Ks], its e4m3/bf16 down weight
# [Ks, H] and per-channel scale [H], and returns routed + shared. The hidden
# states may come as e4m3 rows (or their int32 words) with f32 row scales
# [T, 1] (fused_moe_func's hidden_scale); the result is then bf16.
_fused_moe_shared_kernel_cache: dict[tuple, Callable] = {}


def _get_fused_moe_shared_custom_op(
    *,
    topk: int,
    activation: str,
    use_ep: bool,
    rhs_quant_dtype=None,
    skip_padded_tokens: bool | None = None,
    tp_dense: bool = False,
    native_experts: int | None = None,
):
    if skip_padded_tokens is None:
        skip_padded_tokens = envs.TPU_MOE_SKIP_PADDED_TOKENS
    cache_key = (
        topk,
        activation,
        use_ep,
        rhs_quant_dtype,
        skip_padded_tokens,
        tp_dense,
        native_experts,
    )
    op = _fused_moe_shared_kernel_cache.get(cache_key)
    if op is not None:
        return op
    kernel_instance_id = _allocate_kernel_instance_id()
    wrapped_fn = functools.partial(
        _fused_moe_shared_tp_dense_func if tp_dense else _fused_moe_shared_func,
        topk=topk,
        activation=activation,
        use_ep=use_ep,
        use_sparse_core=envs.USE_MOE_SPARSE_CORE,
        onehot_moe_permute_threshold=resolve_onehot_permute_threshold(),
        rhs_quant_dtype=rhs_quant_dtype,
        skip_padded_tokens=skip_padded_tokens,
        native_experts=native_experts,
    )
    op = pallas.jax_op(f"pallas::fused_moe_shared_kernel_{kernel_instance_id}", wrapped_fn)

    def _fake(hidden_states, *args, **kwargs):
        if hidden_states.dtype in (torch.float8_e4m3fn, torch.int32):
            return hidden_states.new_empty(
                _rows_shape(hidden_states), dtype=torch.bfloat16
            )
        return torch.empty_like(hidden_states)

    op.register_fake(_fake)
    _fused_moe_shared_kernel_cache[cache_key] = op
    return op


def _fused_moe_plain_func(
    hidden_states: jax.Array,
    w1: jax.Array,
    w2: jax.Array,
    w1_scale: jax.Array | None,
    w2_scale: jax.Array | None,
    w1_bias: jax.Array | None,
    w2_bias: jax.Array | None,
    topk_weights: jax.Array,
    topk_ids: jax.Array,
    experts_start: jax.Array | None = None,
    topk: int = 1,
    activation: str = "silu",
    use_ep: bool = False,
    use_sparse_core: bool = True,
    onehot_moe_permute_threshold: int = 0,
    rhs_quant_dtype: jnp.dtype | None = None,
    skip_padded_tokens: bool = False,
    native_experts: int | None = None,
) -> jax.Array:
    """`fused_moe_func` without its shared-expert operands: the op's schema
    comes from this signature, and unbound Tensor keywords (shared_act, ...)
    would be kwarg-only Tensor args, which torch custom ops reject."""
    return fused_moe_func(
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
        topk=topk,
        activation=activation,
        use_ep=use_ep,
        use_sparse_core=use_sparse_core,
        onehot_moe_permute_threshold=onehot_moe_permute_threshold,
        rhs_quant_dtype=rhs_quant_dtype,
        skip_padded_tokens=skip_padded_tokens,
        native_experts=native_experts,
    )


def _fused_moe_dual_func(
    hidden_states: jax.Array,
    w1: jax.Array,
    w2: jax.Array,
    w1_scale: jax.Array | None,
    w2_scale: jax.Array | None,
    w1_bias: jax.Array | None,
    w2_bias: jax.Array | None,
    topk_weights: jax.Array,
    topk_ids: jax.Array,
    experts_start: jax.Array | None,
    dual_w1: jax.Array,
    dual_w2: jax.Array,
    dual_s1: jax.Array,
    dual_s2: jax.Array,
    topk: int = 1,
    activation: str = "silu",
    use_ep: bool = False,
    use_sparse_core: bool = True,
    onehot_moe_permute_threshold: int = 0,
    rhs_quant_dtype: jnp.dtype | None = None,
    skip_padded_tokens: bool = False,
    native_experts: int | None = None,
) -> jax.Array:
    """`_fused_moe_plain_func` plus the dual layout's TP-sliced experts
    (TPU_MOE_DUAL_LAYOUT_MAX_TOKENS, layers/adapter/dense_fp4_dual.py)."""
    return fused_moe_func(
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
        topk=topk,
        activation=activation,
        use_ep=use_ep,
        use_sparse_core=use_sparse_core,
        onehot_moe_permute_threshold=onehot_moe_permute_threshold,
        rhs_quant_dtype=rhs_quant_dtype,
        skip_padded_tokens=skip_padded_tokens,
        native_experts=native_experts,
        tp_experts=TpSlicedExperts(dual_w1, dual_w2, dual_s1, dual_s2),
    )


def _fused_moe_plan_func(
    hidden_states: jax.Array,
    w1: jax.Array,
    w2: jax.Array,
    w1_scale: jax.Array | None,
    w2_scale: jax.Array | None,
    w1_bias: jax.Array | None,
    w2_bias: jax.Array | None,
    topk_weights: jax.Array,
    topk_ids: jax.Array,
    experts_start: jax.Array | None,
    plan_group_sizes: jax.Array,
    plan_revert_t: jax.Array,
    plan_weights: jax.Array,
    plan_valid_count: jax.Array,
    topk: int = 1,
    activation: str = "silu",
    use_ep: bool = False,
    use_sparse_core: bool = True,
    onehot_moe_permute_threshold: int = 0,
    rhs_quant_dtype: jnp.dtype | None = None,
    skip_padded_tokens: bool = False,
    native_experts: int | None = None,
) -> jax.Array:
    """`_fused_moe_plain_func` plus the routing kernel's fold plan of
    ``topk_ids`` (moe_route_select, fused_moe_func's ``fold_plan``)."""
    return fused_moe_func(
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
        topk=topk,
        activation=activation,
        use_ep=use_ep,
        use_sparse_core=use_sparse_core,
        onehot_moe_permute_threshold=onehot_moe_permute_threshold,
        rhs_quant_dtype=rhs_quant_dtype,
        skip_padded_tokens=skip_padded_tokens,
        native_experts=native_experts,
        fold_plan=(plan_group_sizes, plan_revert_t, plan_weights, plan_valid_count),
    )


def _fused_moe_shared_func(
    hidden_states: jax.Array,
    w1: jax.Array,
    w2: jax.Array,
    w1_scale: jax.Array | None,
    w2_scale: jax.Array | None,
    topk_weights: jax.Array,
    topk_ids: jax.Array,
    experts_start: jax.Array | None,
    shared_act: jax.Array,
    shared_w: jax.Array,
    shared_scale: jax.Array,
    hidden_scale: jax.Array | None = None,
    topk: int = 1,
    activation: str = "silu",
    use_ep: bool = False,
    use_sparse_core: bool = True,
    onehot_moe_permute_threshold: int = 0,
    rhs_quant_dtype: jnp.dtype | None = None,
    skip_padded_tokens: bool = False,
    native_experts: int | None = None,
) -> jax.Array:
    """The shared-in-combine op's function (annotated: jax_op builds the op
    schema from these annotations)."""
    return fused_moe_func(
        hidden_states,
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
        shared_act=shared_act,
        shared_w=shared_w,
        shared_scale=shared_scale,
        native_experts=native_experts,
        hidden_scale=hidden_scale,
    )


def _fused_moe_shared_tp_dense_func(
    hidden_states: jax.Array,
    w1: jax.Array,
    w2: jax.Array,
    w1_scale: jax.Array | None,
    w2_scale: jax.Array | None,
    topk_weights: jax.Array,
    topk_ids: jax.Array,
    experts_start: jax.Array | None,
    shared_act: jax.Array,
    shared_w: jax.Array,
    shared_scale: jax.Array,
    tp_dense_w: jax.Array,
    tp_dense_s: jax.Array,
    hidden_scale: jax.Array | None = None,
    topk: int = 1,
    activation: str = "silu",
    use_ep: bool = False,
    use_sparse_core: bool = True,
    onehot_moe_permute_threshold: int = 0,
    rhs_quant_dtype: jnp.dtype | None = None,
    skip_padded_tokens: bool = False,
    native_experts: int | None = None,
) -> jax.Array:
    """`_fused_moe_shared_func` for a layer that also holds the TP-dense
    decode copy (TPU_MOE_TP_DENSE_FP4_MAX_TOKENS). The copy is taken and not
    read: the small-bucket trace's MoE op consumes it right after
    experts_start, so this op does too, and both traces' subgraphs take the
    same inputs in the same order -- otherwise the warmup cannot hand the small
    buckets to this (>= SHARED_IN_COMBINE_MIN_TOKENS) trace, which is the one
    left live (ShapeSpecializationError at startup)."""
    del tp_dense_w, tp_dense_s
    return _fused_moe_shared_func(
        hidden_states,
        w1,
        w2,
        w1_scale,
        w2_scale,
        topk_weights,
        topk_ids,
        experts_start,
        shared_act,
        shared_w,
        shared_scale,
        hidden_scale,
        topk=topk,
        activation=activation,
        use_ep=use_ep,
        use_sparse_core=use_sparse_core,
        onehot_moe_permute_threshold=onehot_moe_permute_threshold,
        rhs_quant_dtype=rhs_quant_dtype,
        skip_padded_tokens=skip_padded_tokens,
        native_experts=native_experts,
    )


def prebuild_fused_moe_shared_kernel(**kwargs) -> None:
    """Build the shared-in-combine op outside a traced forward."""
    _get_fused_moe_shared_custom_op(**kwargs)


# The routed experts alone on e4m3 rows (or their int32 words) with f32 row
# scales [T, 1], for an SP step whose shared expert ran on the rank's own rows
# (TPU_MINIMAX_M3_SP_LOCAL_SHARED); the result is bf16.
_fused_moe_rows_kernel_cache: dict[tuple, Callable] = {}


def _fused_moe_rows_func(
    hidden_states: jax.Array,
    w1: jax.Array,
    w2: jax.Array,
    w1_scale: jax.Array | None,
    w2_scale: jax.Array | None,
    topk_weights: jax.Array,
    topk_ids: jax.Array,
    experts_start: jax.Array | None,
    hidden_scale: jax.Array,
    topk: int = 1,
    activation: str = "silu",
    use_ep: bool = False,
    use_sparse_core: bool = True,
    onehot_moe_permute_threshold: int = 0,
    rhs_quant_dtype: jnp.dtype | None = None,
    skip_padded_tokens: bool = False,
    native_experts: int | None = None,
) -> jax.Array:
    """The e4m3-rows op's function (annotated: jax_op builds the op schema
    from these annotations)."""
    return fused_moe_func(
        hidden_states,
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
        native_experts=native_experts,
        hidden_scale=hidden_scale,
    )


def _get_fused_moe_rows_custom_op(
    *,
    topk: int,
    activation: str,
    use_ep: bool,
    rhs_quant_dtype=None,
    skip_padded_tokens: bool | None = None,
    native_experts: int | None = None,
):
    if skip_padded_tokens is None:
        skip_padded_tokens = envs.TPU_MOE_SKIP_PADDED_TOKENS
    cache_key = (
        topk,
        activation,
        use_ep,
        rhs_quant_dtype,
        skip_padded_tokens,
        native_experts,
    )
    op = _fused_moe_rows_kernel_cache.get(cache_key)
    if op is not None:
        return op
    wrapped_fn = functools.partial(
        _fused_moe_rows_func,
        topk=topk,
        activation=activation,
        use_ep=use_ep,
        use_sparse_core=envs.USE_MOE_SPARSE_CORE,
        onehot_moe_permute_threshold=resolve_onehot_permute_threshold(),
        rhs_quant_dtype=rhs_quant_dtype,
        skip_padded_tokens=skip_padded_tokens,
        native_experts=native_experts,
    )
    op = pallas.jax_op(
        f"pallas::fused_moe_rows_kernel_{_allocate_kernel_instance_id()}", wrapped_fn
    )
    op.register_fake(
        lambda hidden_states, *args, **kwargs: hidden_states.new_empty(
            _rows_shape(hidden_states), dtype=torch.bfloat16
        )
    )
    _fused_moe_rows_kernel_cache[cache_key] = op
    return op


def prebuild_fused_moe_rows_kernel(**kwargs) -> None:
    """Build the e4m3-rows op outside a traced forward."""
    _get_fused_moe_rows_custom_op(**kwargs)


def fused_moe_gmm_rows(
    hidden_states: torch.Tensor,
    hidden_scale: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    w1_scale: torch.Tensor | None,
    w2_scale: torch.Tensor | None,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    experts_start: torch.Tensor,
    topk: int,
    activation: str,
    native_experts: int | None = None,
) -> torch.Tensor:
    """``fused_moe_gmm`` (no biases, expert parallel) of e4m3 rows (or their
    int32 words [T, H / 4]) with f32 row scales ``hidden_scale`` [T, 1]
    (fused_moe_func's ``hidden_scale``): bf16 [T, H]."""
    op = _get_fused_moe_rows_custom_op(
        topk=topk, activation=activation, use_ep=True, native_experts=native_experts
    )
    return op(
        hidden_states,
        w1,
        w2,
        w1_scale,
        w2_scale,
        topk_weights,
        topk_ids,
        experts_start,
        hidden_scale,
    )


# Shared-in-combine op fused with the TP row reduce-scatter of its output
# (TPU_MINIMAX_M3_COMBINE_RS, kernels/collectives/combine_reduce_scatter.py):
# the same operands with e4m3 rows (hidden_scale: their f32 [T, 1] row scales)
# plus this rank's mesh index, over the qar_reduce_scatter op's mesh; returns
# this rank's bf16 [T / TP, H] rows of the sum over ranks. Built
# once the reduce-scatter is armed (`prebuild_fused_moe_shared_rs_kernel`),
# outside the traced forward: the build reads the armed numpy layout table,
# which dynamo would trace as a tensor. Keyed on the kernel statics only: the
# reduce-scatter is armed once per process, on one mesh.
_fused_moe_shared_rs_cache: dict[tuple, Callable] = {}
# Operand index of experts_start in the op's signature.
_RS_EXPERTS_START = 7


def _fused_moe_shared_rs_key(
    *,
    topk: int,
    activation: str,
    rhs_quant_dtype=None,
    skip_padded_tokens: bool | None = None,
    tp_dense: bool = False,
    native_experts: int | None = None,
) -> tuple:
    if skip_padded_tokens is None:
        skip_padded_tokens = envs.TPU_MOE_SKIP_PADDED_TOKENS
    return (
        topk,
        activation,
        rhs_quant_dtype,
        skip_padded_tokens,
        tp_dense,
        native_experts,
    )


def prebuild_fused_moe_shared_rs_kernel(armed, *, parts: int, **statics) -> None:
    """Build the fused combine reduce-scatter op for these statics
    (`_fused_moe_shared_rs_key`) over `armed`'s mesh
    (`pallas_all_reduce.qrs_armed_for`)."""
    cache_key = _fused_moe_shared_rs_key(**statics)
    if cache_key in _fused_moe_shared_rs_cache:
        return
    (
        topk,
        activation,
        rhs_quant_dtype,
        skip_padded_tokens,
        tp_dense,
        native_experts,
    ) = cache_key
    spec = combine_rs.RowScatter.of(
        armed.qrs_tab, parts, envs.TPU_MINIMAX_M3_COMBINE_RS_WIRE
    )
    mesh = armed.mesh
    axis = mesh.axis_names[0]
    n = int(mesh.size)
    kw = dict(
        topk=topk,
        activation=activation,
        use_ep=True,
        use_sparse_core=envs.USE_MOE_SPARSE_CORE,
        onehot_moe_permute_threshold=resolve_onehot_permute_threshold(),
        rhs_quant_dtype=rhs_quant_dtype,
        skip_padded_tokens=skip_padded_tokens,
        native_experts=native_experts,
        reduce_scatter=spec,
    )

    def body(
        x,
        w1,
        w2,
        w1_scale,
        w2_scale,
        topk_weights,
        topk_ids,
        experts_start,
        shared_act,
        shared_w,
        shared_scale,
        *rest,
    ):
        # rest: the TP-dense copy (unread, as _fused_moe_shared_tp_dense_func),
        # the row scales and the rank.
        out = fused_moe_func(
            x,
            w1,
            w2,
            w1_scale,
            w2_scale,
            None,
            None,
            topk_weights,
            topk_ids,
            experts_start.reshape(()),
            shared_act=shared_act,
            shared_w=shared_w,
            shared_scale=shared_scale,
            rs_rank=rest[-1],
            hidden_scale=rest[-2],
            **kw,
        )
        hidden = x.shape[1] * (4 if x.dtype == jnp.int32 else 1)  # col words
        if out.shape != (rest[-2].shape[0] // n, hidden):
            raise ValueError(
                f"fused combine reduce-scatter gave {out.shape} for {x.shape}"
            )
        return out

    # Every operand is this rank's tensor (sharded on the mesh axis) except
    # experts_start: a 0-d value that differs per rank and is read, passed as
    # the shared-in-combine op takes it so both ops read the layer's buffers in
    # one order (the warmup hands executables between traces only when they
    # do). Its spec is P() because a 0-d array has no axis to shard; each
    # device still reads its own buffer (tests/models/minimax_m3/
    # test_combine_rs_placeholders.py checks this).
    specs = tuple(
        P() if i == _RS_EXPERTS_START else P(axis) for i in range(13 + 2 * tp_dense)
    )
    sharded = jax.shard_map(
        body, mesh=mesh, in_specs=specs, out_specs=P(axis), check_vma=False
    )

    def put(*args):
        return sharded(
            *(jax.device_put(a, NamedSharding(mesh, sp)) for a, sp in zip(args, specs))
        )

    # torch_tpu reads a jax_op's operand types from its annotations.
    A = jax.Array

    def fn(
        x: A,
        w1: A,
        w2: A,
        w1_scale: A,
        w2_scale: A,
        topk_weights: A,
        topk_ids: A,
        experts_start: A,
        shared_act: A,
        shared_w: A,
        shared_scale: A,
        hidden_scale: A,
        rank: A,
    ) -> A:
        return put(
            x,
            w1,
            w2,
            w1_scale,
            w2_scale,
            topk_weights,
            topk_ids,
            experts_start,
            shared_act,
            shared_w,
            shared_scale,
            hidden_scale,
            rank,
        )

    def fn_tp_dense(
        x: A,
        w1: A,
        w2: A,
        w1_scale: A,
        w2_scale: A,
        topk_weights: A,
        topk_ids: A,
        experts_start: A,
        shared_act: A,
        shared_w: A,
        shared_scale: A,
        tp_dense_w: A,
        tp_dense_s: A,
        hidden_scale: A,
        rank: A,
    ) -> A:
        return put(
            x,
            w1,
            w2,
            w1_scale,
            w2_scale,
            topk_weights,
            topk_ids,
            experts_start,
            shared_act,
            shared_w,
            shared_scale,
            tp_dense_w,
            tp_dense_s,
            hidden_scale,
            rank,
        )

    # pyrefly: ignore[no-matching-overload]
    op = pallas.jax_op(
        f"pallas::fused_moe_shared_rs_kernel_{_allocate_kernel_instance_id()}",
        fn_tp_dense if tp_dense else fn,
        mesh=mesh,
        input_partition_specs=specs,
        output_partition_specs=P(axis),
    )
    op.register_fake(
        lambda x, *args: x.new_empty(
            (_rows_shape(x)[0] // n, _rows_shape(x)[1]), dtype=torch.bfloat16
        )
    )
    _fused_moe_shared_rs_cache[cache_key] = op


def _get_fused_moe_shared_rs_op(**statics) -> Callable:
    op = _fused_moe_shared_rs_cache.get(_fused_moe_shared_rs_key(**statics))
    if op is None:
        raise RuntimeError(
            f"fused combine reduce-scatter op for {statics} was not prebuilt "
            "(prebuild_fused_moe_shared_rs_kernel)"
        )
    return op


def fused_moe_gmm_shared(
    hidden_states: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    w1_scale: torch.Tensor | None,
    w2_scale: torch.Tensor | None,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    experts_start: torch.Tensor | None,
    shared_act: torch.Tensor,
    shared_w: torch.Tensor,
    shared_scale: torch.Tensor,
    topk: int,
    activation: str,
    rhs_quant_dtype=None,
    skip_padded_tokens: bool | None = None,
    tp_dense: tuple[torch.Tensor, torch.Tensor] | None = None,
    native_experts: int | None = None,
    reduce_scatter=None,
    hidden_scale: torch.Tensor | None = None,
) -> torch.Tensor:
    """``fused_moe_gmm`` (no biases) plus the shared expert's down projection
    ``bf16(shared_act @ bf16(shared_w)) * shared_scale``, added with the
    roundings of the separate add (the routed scale is applied to the routing
    weights, so the routed output enters the sum unscaled). ``tp_dense``: the
    layer's TP-dense decode copy (packed weights, scales), passed through
    unread (`_fused_moe_shared_tp_dense_func`). ``reduce_scatter``: the armed
    qar_reduce_scatter record (`pallas_all_reduce.qrs_armed_for`) of an EP
    step: the result is then this rank's reduce-scattered rows of the sum
    over ranks, from one fused combine + reduce-scatter kernel.
    ``hidden_scale``: f32 [T, 1] row scales of e4m3 ``hidden_states`` (or
    their int32 words [T, H / 4], fused_moe_func); the result is bf16."""
    use_ep = experts_start is not None
    if reduce_scatter is not None:
        if not use_ep or hidden_scale is None:
            raise ValueError(
                "the fused combine reduce-scatter needs expert parallelism "
                "and e4m3 rows"
            )
        op = _get_fused_moe_shared_rs_op(
            topk=topk,
            activation=activation,
            rhs_quant_dtype=rhs_quant_dtype,
            skip_padded_tokens=skip_padded_tokens,
            tp_dense=tp_dense is not None,
            native_experts=native_experts,
        )
        return op(
            hidden_states,
            w1,
            w2,
            w1_scale,
            w2_scale,
            topk_weights,
            topk_ids,
            experts_start,
            shared_act,
            shared_w,
            shared_scale,
            *(tp_dense or ()),
            hidden_scale,
            reduce_scatter.rank,
        )
    op = _get_fused_moe_shared_custom_op(
        topk=topk,
        activation=activation,
        use_ep=use_ep,
        rhs_quant_dtype=rhs_quant_dtype,
        skip_padded_tokens=skip_padded_tokens,
        tp_dense=tp_dense is not None,
        native_experts=native_experts,
    )
    if experts_start is None:
        experts_start = torch.zeros((), dtype=torch.int32, device=hidden_states.device)
    return op(
        hidden_states,
        w1,
        w2,
        w1_scale,
        w2_scale,
        topk_weights,
        topk_ids,
        experts_start,
        shared_act,
        shared_w,
        shared_scale,
        *(tp_dense or ()),
        hidden_scale,
    )
