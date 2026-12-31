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
"""Torch bridge for fused MoE based on fused_moe_func in fused_moe_gmm.

Under an expert placement with copy slots (`expert_placement`), the ops take
`num_primary_experts`, so the grouped path serves a rank's primaries and never
its copy slots.
"""

import enum
import functools
import zlib
from collections.abc import Callable, Sequence
from typing import Any

import torch
from torch.tpu import pallas
from vllm.config import get_current_vllm_config_or_none

import vllm_torchtpu.envs as envs
from vllm_torchtpu.layers.adapter import expert_placement, moe_routing
from vllm_torchtpu.layers.core.fused_moe_gmm import (
    GmmFp8MoeSchedule,
    armed_lowtok_max_tokens,
    fused_moe_func,
    gmm_fp8_moe_schedule,
    quantize_nmajor_to_packed_fp4_kmajor,
    quantize_to_native_fp4_kmajor,
    requant_unpack_kmajor,
    resolve_onehot_permute_threshold,
    unpack_fp4_to_e2m1,
    unpack_packed_fp4_kmajor,
)
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.moe_reference_parity import (
    SILU_BF16_KEY,
    get_moe_reference_parity,
)
from vllm_torchtpu.utils import synchronize_tensors

logger = init_logger(__name__)


_kernel_instance_counter = 0
_fused_moe_kernel_cache: dict[
    tuple[
        int,
        str,
        bool,
        Any,
        bool,
        bool,
        bool,
        bool,
        bool,
        int,
        int | None,
        GmmFp8MoeSchedule,
    ],
    Callable,
] = {}
_load_kmajor_fp4_op = None
_requant_kmajor_fp4_ops: dict[int, Callable] = {}
_quantize_native_fp4_kmajor_ops: dict[tuple[int, bool], Callable] = {}
_unpack_packed_fp4_kmajor_op = None
_quantize_nmajor_packed_fp4_ops: dict[int, Callable] = {}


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
    if activation == "swiglustep":
        limit = moe_config.swiglu_limit
        assert limit is not None, "swiglustep requires swiglu_limit"
        return f"swiglustep:{limit}"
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


def quantize_nmajor_to_packed_fp4_kmajor_torch(
    w: torch.Tensor, block: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Float N-major weight ``[..., N, K]`` -> packed uint8 ``[..., K/2, N]``
    and fp32 scale ``[..., K/block, 1, N]``: the output of
    ``quantize_native_fp4_kmajor(w.transpose(-1, -2), block)``, but it
    transposes the packed bytes instead of the float input."""
    op = _quantize_nmajor_packed_fp4_ops.get(block)
    if op is None:
        op = pallas.jax_op(
            f"pallas::fp4_quantize_nmajor_packed_kmajor_b{block}",
            functools.partial(quantize_nmajor_to_packed_fp4_kmajor, block=block),
        )
        _quantize_nmajor_packed_fp4_ops[block] = op
    return op(w)


def unpack_packed_fp4_kmajor_torch(w_u8: torch.Tensor) -> torch.Tensor:
    """Packed uint8 ``[..., K/2, N]`` from ``quantize_native_fp4_kmajor`` or
    ``quantize_nmajor_to_packed_fp4_kmajor_torch`` -> native
    ``torch.float4_e2m1fn_x2`` (logical ``[..., K, N]``).

    torch_tpu cannot concatenate ``float4_e2m1fn_x2`` tensors, so chunked
    load-time requantization joins the packed uint8 chunks and unpacks once.

    TODO(https://github.com/google-pytorch/torch_tpu/issues/7592): drop the
    packed-uint8 join and unpack once torch_tpu supports ``torch.cat`` on
    ``float4_e2m1fn_x2``; then join the fp4 chunks directly.
    """
    global _unpack_packed_fp4_kmajor_op
    if _unpack_packed_fp4_kmajor_op is None:
        _unpack_packed_fp4_kmajor_op = pallas.jax_op(
            "pallas::fp4_unpack_packed_kmajor", unpack_packed_fp4_kmajor
        )
    return _unpack_packed_fp4_kmajor_op(w_u8)


def fill_dummy_fp4_experts(layer, weights: Sequence[torch.Tensor], seed: int) -> None:
    """Fill packed FP4 experts ``[local experts, N, K/2]`` (uint8) with random
    signed E2M1 half-units for ``--load-format dummy``.

    The checkpoint expert in each local slot draws from its own CPU generator,
    seeded by ``seed``, the layer name and the expert id, so it gets the same
    values under any EP size or expert placement. Each weight is generated on
    the host, so no second weight buffer is needed on TPU.
    """
    seed += zlib.crc32(layer.layer_name.encode())
    # The checkpoint expert in each local slot.
    start = moe_routing.get_experts_start(layer) or 0
    slots = range(start, start + weights[0].shape[0])
    order = expert_placement.expert_order(layer)
    experts = slots if order is None else [order[s] for s in slots]
    generators = [
        torch.Generator(device="cpu").manual_seed(seed + e * 104729) for e in experts
    ]
    for weight in weights:
        values = torch.empty(weight.shape, dtype=torch.uint8, device="cpu")
        for i, generator in enumerate(generators):
            torch.randint(0, 256, weight.shape[1:], generator=generator, out=values[i])
        # Each E2M1 nibble is independently +0.5 (1) or -0.5 (9).
        values.bitwise_and_(0x88).bitwise_or_(0x11)
        weight.copy_(values)
        if weight.device.type == "tpu":
            synchronize_tensors([weight])
        # Free this host copy before the next weight allocates its own.
        del values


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
    has_global_scale: bool = False,
    lowtok_max_tokens: int = 0,
    num_primary_experts: int | None = None,
    gmm_schedule: GmmFp8MoeSchedule,
) -> Callable:
    kernel_instance_id = _allocate_kernel_instance_id()
    if has_global_scale:
        op_name = f"pallas::fused_moe_global_scale_{kernel_instance_id}"
    else:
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
        fused_moe_func,
        topk=topk,
        activation=activation,
        use_ep=use_ep,
        use_sparse_core=use_sparse_core,
        onehot_moe_permute_threshold=resolve_onehot_permute_threshold(),
        rhs_quant_dtype=rhs_quant_dtype,
        skip_padded_tokens=skip_padded_tokens,
        topk_weights_float32=topk_weights_float32,
        return_rows=return_rows,
        lowtok_max_tokens=lowtok_max_tokens,
        num_primary_experts=num_primary_experts,
        gmm_rhs_stream=gmm_schedule.rhs_stream,
        gmm_tuned_fp8_moe=gmm_schedule.tuned_fp8_moe,
    )

    fused_moe_kernel_impl = pallas.jax_op(op_name, wrapped_fn)

    # We must overwrite the default fake implementation as vLLM uses dynamic
    # dimensions for the hidden_states.
    def _fake_fused_moe(hidden_states, *args, **kwargs):
        if return_rows:
            num_tokens, hidden_size = hidden_states.shape
            return hidden_states.new_empty((num_tokens, topk, hidden_size))
        return torch.empty_like(hidden_states)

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
    has_global_scale: bool = False,
    num_primary_experts: int | None = None,
) -> Callable:
    # A custom op is always called with the same operands, so the variant that
    # takes ``row_info`` (the BF16 row padding mask) is a separate op.
    # The few-token row cap and the grouped matmul schedule are baked into
    # the op's program, so they are part of the key: an op built before a
    # model rule armed the kernel or set the schedule is not reused.
    lowtok_max_tokens = armed_lowtok_max_tokens()
    gmm_schedule = gmm_fp8_moe_schedule()
    cache_key = (
        topk,
        activation,
        use_ep,
        rhs_quant_dtype,
        skip_padded_tokens,
        topk_weights_float32,
        has_row_info,
        return_rows,
        has_global_scale,
        lowtok_max_tokens,
        num_primary_experts,
        gmm_schedule,
    )
    kernel = _fused_moe_kernel_cache.get(cache_key)
    if kernel is None:
        # Checked when an op is built (at weight load, by prebuild), not on every
        # lookup the compiled forward makes: no op without the bound is built
        # under a table with copies, so no later lookup finds one.
        if use_ep and num_primary_experts is None and expert_placement.has_copies():
            raise ValueError(
                "this expert placement holds copies: the grouped path needs "
                "num_primary_experts, which this quantization method does not "
                "supply"
            )
        kernel = _build_fused_moe_custom_op(
            topk=topk,
            activation=activation,
            use_ep=use_ep,
            rhs_quant_dtype=rhs_quant_dtype,
            skip_padded_tokens=skip_padded_tokens,
            topk_weights_float32=topk_weights_float32,
            return_rows=return_rows,
            has_global_scale=has_global_scale,
            lowtok_max_tokens=lowtok_max_tokens,
            num_primary_experts=num_primary_experts,
            gmm_schedule=gmm_schedule,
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
    has_global_scale: bool = False,
    num_primary_experts: int | None = None,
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
        has_global_scale=has_global_scale,
        num_primary_experts=num_primary_experts,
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
    w1_global_scale: torch.Tensor | None = None,
    w2_global_scale: torch.Tensor | None = None,
    num_primary_experts: int | None = None,
) -> torch.Tensor:
    """Fused MoE forward pass with precomputed routing.

    With ``skip_padded_tokens`` and a ``row_info`` tensor (1-D bool padding
    mask of length ``hidden_states.shape[0]``, ``True`` = padded), the kernel
    excludes padded rows by mask; without ``row_info`` it drops routes whose
    routing weight is zero.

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

    ``num_primary_experts`` bounds the local interval when the weights hold
    copy slots after the primaries (``expert_placement``); ``None`` is the
    full slot count.
    """
    if skip_padded_tokens is None:
        skip_padded_tokens = envs.TPU_MOE_SKIP_PADDED_TOKENS
    if (w1_global_scale is None) != (w2_global_scale is None):
        raise ValueError(
            "w1_global_scale and w2_global_scale must either both be provided "
            "or both be None."
        )
    use_ep = experts_start is not None
    has_global_scale = w1_global_scale is not None
    fused_moe = _get_fused_moe_custom_op(
        topk=topk,
        activation=activation,
        use_ep=use_ep,
        rhs_quant_dtype=rhs_quant_dtype,
        skip_padded_tokens=skip_padded_tokens,
        has_row_info=row_info is not None,
        topk_weights_float32=topk_weights_float32,
        return_rows=return_rows,
        has_global_scale=has_global_scale,
        num_primary_experts=num_primary_experts,
    )
    if experts_start is None:
        # The compiled program for use_ep=False never reads this operand
        # (see the `if use_ep:` guard in fused_moe_func), but the custom op
        # still needs a concrete tensor to call with a fixed arity.
        experts_start = torch.zeros((), dtype=torch.int32, device=hidden_states.device)
    if has_global_scale:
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
            row_info,
            w1_global_scale,
            w2_global_scale,
        )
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
        *(() if row_info is None else (row_info,)),
    )
