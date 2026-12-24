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
"""Torch custom-op bridge for Kimi KDA on the fused conv1d + GDN v3 kernel."""

import math
from collections.abc import Callable, Sequence
from typing import TypeVar

import jax
import jax.numpy as jnp
import torch
from torch.tpu import pallas
from vllm.config import VllmConfig
from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.v1.kv_cache_layout import KVCacheLayout as VllmKVCacheLayout

from vllm_torchtpu import envs as tpu_envs
from vllm_torchtpu.gdn_pool_layout import (
    DEFAULT_POOLED_GDN_CONV_STATE_DTYPE,
    GRANULE_BYTES,
    GRANULE_FP32_WORDS,
    derive_pooled_gdn_state_layout,
    pooled_gdn_conv_state_bytes,
    pooled_gdn_ssm_is_wide,
    pooled_gdn_ssm_state_bytes,
    pooled_gdn_state_itemsize,
)
from vllm_torchtpu.kernels import pool_adapters
from vllm_torchtpu.kernels.gdn.v3 import config as gdn_config
from vllm_torchtpu.kernels.gdn.v3 import wrapper as gdn_wrapper
from vllm_torchtpu.layers.core.attention_metadata import AttentionMetadata
from vllm_torchtpu.layers.core.causal_conv1d import ragged_causal_conv1d
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.utils import fresh_buffer

logger = init_logger(__name__)

_VerifyWindowResult = TypeVar("_VerifyWindowResult")
_KdaOp = Callable[..., torch.Tensor]


def build_kda_ops(
    prefix: str,
    *,
    lower_bound: float | None,
    eps: float,
    vllm_config: VllmConfig,
    num_spec_tokens: int,
    beta_scale: float = 1.0,
) -> tuple[_KdaOp, _KdaOp]:
    """Build the dense and pooled execution paths for a KDA layer."""
    # Both fused ops perform the short convolution, so callers must pass
    # the raw QKV projections without applying a separate convolution.
    dense = build_kimi_dispatched_kda_op(
        prefix,
        lower_bound=lower_bound,
        eps=eps,
        num_spec_tokens=num_spec_tokens,
        beta_scale=beta_scale,
    )
    pooled = build_kimi_pooled_kda_op(
        prefix,
        lower_bound=lower_bound,
        eps=eps,
        vllm_config=vllm_config,
        num_spec_tokens=num_spec_tokens,
        beta_scale=beta_scale,
    )
    return dense, pooled


def get_kda_metadata(prefix: str) -> AttentionMetadata | None:
    if not is_forward_context_available():
        return None
    metadata = get_forward_context().attn_metadata
    if not isinstance(metadata, dict):
        return None
    layer_metadata = metadata[prefix]
    if not isinstance(layer_metadata, AttentionMetadata):
        raise TypeError("KDA received incompatible attention metadata")
    return layer_metadata


def kda_state_shape(
    *,
    num_heads: int,
    head_k_dim: int,
    head_v_dim: int,
    conv_kernel_size: int,
) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
    """Per-rank conv and recurrent state shapes of one KDA layer.

    The conv state is declared in the fused kernel's (taps, 1, q | k | v
    channels) slot layout so XLA does not relayout the whole pool around
    every call.
    """
    return (
        (conv_kernel_size - 1, 1, num_heads * (2 * head_k_dim + head_v_dim)),
        (num_heads, head_k_dim, head_v_dim),
    )


def fold_kda_conv_weights(
    weights: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    shape: tuple[int, ...],
) -> torch.Tensor:
    """Materialize checkpoint conv taps once in the fused kernel's layout."""
    fused = torch.cat(tuple(weight[:, 0, :].t() for weight in weights), dim=1)
    # Without fresh_buffer, torch_tpu replays the lazy cat of views as a
    # tt_jit_as_strided program at the op boundary on every step. As with
    # FP8 w_scale, materialize the weights once in a plain row-major buffer.
    return fresh_buffer(fused.reshape(shape))


def run_kda_attention(
    mixed_qkv: torch.Tensor,
    raw_gate: torch.Tensor,
    beta: torch.Tensor,
    output_gate: torch.Tensor,
    kv_cache: Sequence[torch.Tensor] | None,
    metadata: AttentionMetadata | None,
    *,
    dispatched_op: _KdaOp,
    pooled_op: _KdaOp,
    conv_weight: torch.Tensor,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    norm_weight: torch.Tensor,
) -> torch.Tensor:
    """Dispatch profiling, pooled, or dense KDA; return [tokens, heads * value]."""
    if metadata is None or not kv_cache or kv_cache[0].numel() == 0:
        return torch.zeros_like(output_gate)
    pooled = len(kv_cache) == 1
    if pooled and metadata.use_pcp_streaming:
        raise NotImplementedError(
            "KDA does not support PCP streaming prefill with the unified KV pool"
        )
    state_indices = metadata.mamba_state_indices
    if state_indices is None:
        if not pooled:
            raise NotImplementedError(
                "KDA does not support a KV connector without the unified KV pool "
                "when the connector uses the uniform Mamba layout. "
                "Set TPU_VLLM_ENABLE_UNIFIED_BLOCK_POOL=1."
            )
        raise RuntimeError("KDA requires mamba_state_indices in the attention metadata")

    # Donated state follows the four projections in both custom-op signatures.
    projections = (mixed_qkv, raw_gate, beta, output_gate)
    weights = (conv_weight, a_log, dt_bias, norm_weight)
    step_metadata = (
        metadata.query_start_loc,
        state_indices,
        metadata.seq_lens,
        metadata.request_distribution,
    )
    window_distribution = metadata.mamba_request_distribution
    slot_read_offsets = metadata.mamba_slot_read_offsets
    if pooled:
        return pooled_op(
            *projections,
            kv_cache[0],
            *weights,
            *step_metadata,
            window_distribution,
            slot_read_offsets,
            metadata.mamba_ckpt_indices,
        ).flatten(1)

    sconv_cache, recurrent_cache = kv_cache
    if window_distribution is None:
        window_distribution = metadata.request_distribution
    if slot_read_offsets is None:
        # The non-speculative dense kernel ignores this tensor-only operand.
        slot_read_offsets = state_indices
    return dispatched_op(
        *projections,
        sconv_cache,
        recurrent_cache,
        *weights,
        *step_metadata,
        window_distribution,
        slot_read_offsets,
    ).flatten(1)


def _guard_kda_verify_window(
    num_window_reqs: jax.Array,
    run_verify_window: Callable[[], _VerifyWindowResult],
    skip_verify_window: Callable[[], _VerifyWindowResult],
) -> _VerifyWindowResult:
    """Skip KDA verification when the device-side window is empty."""
    return jax.lax.cond(num_window_reqs > 0, run_verify_window, skip_verify_window)


def kimi_short_conv_scan(
    x: jax.Array,
    conv_state: jax.Array,
    conv_weight: jax.Array,
    query_start_loc: jax.Array,
    state_indices: jax.Array,
    seq_lens: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """Kimi short convolution over a ragged batch, delegating to ``causal_conv1d``."""
    return ragged_causal_conv1d(
        x,
        conv_state,
        conv_weight,
        None,
        query_start_loc,
        state_indices,
        seq_lens=seq_lens,
    )


# ===========================================================================
# Shared KDA helpers
# ===========================================================================


def _gated_output_norm(
    output: jax.Array,  # [num_rows, H, V]
    output_gate: jax.Array,  # [num_rows, H * V] raw gate
    norm_weight: jax.Array,  # [V]
    eps: float,
    activation_dtype,
) -> jax.Array:
    """Per-head ``o_norm`` followed by the sigmoid output gate."""
    output = output.astype(activation_dtype).astype(jnp.float32)
    output *= jax.lax.rsqrt(jnp.mean(output * output, axis=-1, keepdims=True) + eps)
    output = (output * norm_weight.astype(jnp.float32)).astype(activation_dtype)
    return output * jax.nn.sigmoid(output_gate.reshape(output.shape))


def _check_kda_abi(
    mixed_qkv: jax.Array,
    raw_gate: jax.Array,
    beta: jax.Array,
    output_gate: jax.Array,
    a_log: jax.Array,
    dt_bias: jax.Array,
    norm_weight: jax.Array,
    query_start_loc: jax.Array,
    state_indices: jax.Array,
    seq_lens: jax.Array,
    *,
    num_heads: int,
    head_dim: int,
    head_v_dim: int,
) -> None:
    """Validate the KDA operand shapes and dtypes for the given head sizes.

    Like `ragged_kda`'s contract, but the value head may be wider than the
    key head (OLMo 3.5).
    """
    num_tokens, mixed_dim = mixed_qkv.shape
    if mixed_dim != num_heads * (2 * head_dim + head_v_dim):
        raise ValueError("Incompatible KDA activation and head shapes")
    if raw_gate.shape != (num_tokens, num_heads * head_dim):
        raise ValueError("Incompatible KDA gate shape")
    if beta.shape != (num_tokens, num_heads):
        raise ValueError("Incompatible KDA beta shape")
    if output_gate.shape != (num_tokens, num_heads * head_v_dim):
        raise ValueError("Incompatible KDA output-gate shape")
    num_sequences = state_indices.shape[0]
    if a_log.shape != (num_heads,):
        raise ValueError("KDA A_log shape does not match the head count")
    if dt_bias.shape != (num_heads * head_dim,):
        raise ValueError("KDA dt_bias shape does not match the projection")
    if norm_weight.shape != (head_v_dim,):
        raise ValueError("KDA norm weight shape does not match the head size")
    if query_start_loc.shape != (num_sequences + 1,):
        raise ValueError("KDA query starts and state indices disagree")
    if seq_lens.shape != (num_sequences,):
        raise ValueError("KDA sequence lengths and state indices disagree")
    if (
        raw_gate.dtype != mixed_qkv.dtype
        or beta.dtype != mixed_qkv.dtype
        or output_gate.dtype != mixed_qkv.dtype
    ):
        raise TypeError("KDA activations must have one common dtype")
    if a_log.dtype != jnp.float32 or dt_bias.dtype != jnp.float32:
        raise TypeError("KDA A_log and dt_bias must be float32")
    if (
        query_start_loc.dtype != jnp.int32
        or state_indices.dtype != jnp.int32
        or seq_lens.dtype != jnp.int32
    ):
        raise TypeError("KDA metadata tensors must be int32")


def _run_fused_kda(
    mixed_qkv: jax.Array,  # [T, H * (2 * D + V)], pre-convolution
    raw_gate: jax.Array,  # [T, H * D]
    beta: jax.Array,  # [T, H]
    output_gate: jax.Array,  # [T, H * V]
    states: jax.Array | tuple[jax.Array, jax.Array],
    conv_weight: jax.Array,  # [kernel_size, ...], channels in qkv order
    a_log: jax.Array,  # [H]
    dt_bias: jax.Array,  # [H * D]
    norm_weight: jax.Array,  # [V]
    query_start_loc: jax.Array,  # [N + 1]
    state_indices: jax.Array,  # [N]
    seq_lens: jax.Array,  # [N]
    distribution: jax.Array,  # [3] int32: [decode_end, _, mixed_end]
    window_distribution: jax.Array | None,
    slot_read_offsets: jax.Array | None,
    *,
    num_heads: int,
    head_dim: int,
    head_v_dim: int,
    lower_bound: float | None,
    eps: float,
    num_spec_tokens: int,
    beta_scale: float,
    recurrent_dtype: jnp.dtype | None = None,
    conv_dtype: jnp.dtype | None = None,
) -> tuple[jax.Array, jax.Array | tuple[jax.Array, jax.Array]]:
    """Runs fused conv1d + GDN v3 KDA and the output gate on `states`, either
    the dense `(conv, recurrent)` pair or the unified pool (which needs
    `recurrent_dtype` and `conv_dtype`); returns `(output, new_states)`.
    """
    _check_kda_abi(
        mixed_qkv,
        raw_gate,
        beta,
        output_gate,
        a_log,
        dt_bias,
        norm_weight,
        query_start_loc,
        state_indices,
        seq_lens,
        num_heads=num_heads,
        head_dim=head_dim,
        head_v_dim=head_v_dim,
    )
    num_tokens = mixed_qkv.shape[0]
    kernel_size = conv_weight.shape[0]
    if window_distribution is None:
        window_distribution = distribution

    # `mixed_qkv` and `conv_weight` channels are (q, k, v) row-major, which is
    # the kernel's flat `dim` axis, so the reshapes are free.
    conv_weight_flat = conv_weight.reshape(kernel_size, -1)
    conv_weight_flat = jnp.transpose(conv_weight_flat, (1, 0))[:, None]
    read_offsets = None
    if num_spec_tokens > 0:
        if slot_read_offsets is None:
            raise ValueError("slot_read_offsets are required for KDA verify")
        read_offsets = slot_read_offsets[state_indices]

    def run_kernel(states_in, *, batched_only=False, prefill_only=False):
        return gdn_wrapper.fused_conv1d_gdn(
            qkv=mixed_qkv,
            # Raw: the kernel applies sigmoid to `b` and the gate activation
            # to `a` itself.
            b=beta,
            a=raw_gate,
            states=states_in,
            conv_weight=conv_weight_flat,
            # Kimi's short convolution is bias-free.
            conv_bias=None,
            a_log=a_log,
            # Per-channel under KDA, and Mosaic rejects the flat form.
            dt_bias=dt_bias.reshape(num_heads, head_dim),
            query_start_loc=query_start_loc,
            state_indices=state_indices,
            # The batched segment contains both ordinary one-token decodes and
            # K+1 target-verify windows.  Ragged query lengths distinguish the
            # two while the recurrent kernel uses one static window shape.
            distribution=window_distribution,
            seq_lens=seq_lens,
            read_offsets=read_offsets,
            n_kq=num_heads,
            n_v=num_heads,
            d_k=head_dim,
            d_v=head_v_dim,
            kernel_size=kernel_size,
            attention_mode=gdn_config.AttentionMode.KDA,
            gate_lower_bound=lower_bound,
            beta_scale=beta_scale,
            num_spec_tokens=num_spec_tokens,
            batched_only=batched_only,
            prefill_only=prefill_only,
            recurrent_dtype=recurrent_dtype,
            conv_dtype=conv_dtype,
        )

    if num_spec_tokens > 0:
        window_end = window_distribution[0]
        empty_out = jnp.zeros((num_tokens, num_heads * head_v_dim), mixed_qkv.dtype)
        verify_states, verify_out = _guard_kda_verify_window(
            window_end,
            lambda: run_kernel(states, batched_only=True),
            lambda: (states, empty_out),
        )
        first_prefill_token = query_start_loc[window_end]
        total_tokens = jnp.minimum(query_start_loc[-1], num_tokens)
        new_states, prefill_out = jax.lax.cond(
            first_prefill_token < total_tokens,
            lambda: run_kernel(verify_states, prefill_only=True),
            lambda: (verify_states, empty_out),
        )
        out = jnp.where(
            (jnp.arange(num_tokens) < first_prefill_token)[:, None],
            verify_out,
            prefill_out,
        )
    else:
        new_states, out = run_kernel(states)

    output = out.reshape(num_tokens, num_heads, head_v_dim)
    output = _gated_output_norm(output, output_gate, norm_weight, eps, mixed_qkv.dtype)
    return output, new_states


def _build_fused_core(
    lower_bound: float | None,
    eps: float,
    num_spec_tokens: int = 0,
    beta_scale: float = 1.0,
):
    """The same op, on the fused conv1d + GDN v3 kernel.

    The fused kernel replaces the four-stage manual pipeline and
    owns the convolution, silu, q/k L2-norm, the gate activation, beta's
    sigmoid, both recurrences and the state write-back (`_run_fused_kda`).

    Only `_gated_output_norm` stays outside the kernel, since the fused
    kernel has no notion of the output gate.
    """

    def fused_core(
        mixed_qkv: jax.Array,  # [T, H * (2 * D + V)], pre-convolution
        raw_gate: jax.Array,  # [T, H * D]
        beta: jax.Array,  # [T, H]
        output_gate: jax.Array,  # [T, H * V]
        conv_state: jax.Array,  # [num_slots, K - 1, 1, H * (2D + V)] or flat
        recurrent_state: jax.Array,  # [num_slots, H, D, V]
        conv_weight: jax.Array,  # [kernel_size, ...], channels in qkv order
        a_log: jax.Array,  # [H]
        dt_bias: jax.Array,  # [H * D]
        norm_weight: jax.Array,  # [V]
        query_start_loc: jax.Array,  # [N + 1]
        state_indices: jax.Array,  # [N]
        seq_lens: jax.Array,  # [N]
        distribution: jax.Array,  # [3] int32: [decode_end, _, mixed_end]
        window_distribution: jax.Array | None = None,
        slot_read_offsets: jax.Array | None = None,
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        if recurrent_state.dtype != jnp.float32:
            raise TypeError("KDA recurrent state must be float32")
        num_heads, head_dim, head_v_dim = recurrent_state.shape[1:]
        output, (new_conv_state, new_recurrent_state) = _run_fused_kda(
            mixed_qkv,
            raw_gate,
            beta,
            output_gate,
            (conv_state, recurrent_state),
            conv_weight,
            a_log,
            dt_bias,
            norm_weight,
            query_start_loc,
            state_indices,
            seq_lens,
            distribution,
            window_distribution,
            slot_read_offsets,
            num_heads=num_heads,
            head_dim=head_dim,
            head_v_dim=head_v_dim,
            lower_bound=lower_bound,
            eps=eps,
            num_spec_tokens=num_spec_tokens,
            beta_scale=beta_scale,
        )
        return output, new_conv_state, new_recurrent_state

    return fused_core


def build_kimi_dispatched_kda_op(
    prefix: str,
    *,
    lower_bound: float | None,
    eps: float,
    num_spec_tokens: int = 0,
    beta_scale: float = 1.0,
):
    """Build fused KDA with separately guarded speculative and prefill segments."""
    core = _build_fused_core(lower_bound, eps, num_spec_tokens, beta_scale)
    variant = "fused_window" if num_spec_tokens else "fused"
    # The scale is baked into the traced core, and ops dispatch by name.
    if beta_scale != 1.0:
        variant += f"_beta{beta_scale:g}".replace(".", "p")
    logger.info("KDA op %s: using the %s GDN v3 path.", prefix, variant)
    op_name = f"pallas::kimi_dispatched_kda_{variant}_{prefix.replace('.', '_')}"
    dispatched_op = pallas.jax_op(op_name, core, donate_argnums=(4, 5))

    def _fake_dispatched(
        mixed_qkv,
        _raw_gate,
        _beta,
        _output_gate,
        conv_state,
        recurrent_state,
        *args,
        **kwargs,
    ):
        num_heads, head_v_dim = recurrent_state.shape[1], recurrent_state.shape[3]
        output = torch.empty(
            (mixed_qkv.size(0), num_heads, head_v_dim),
            dtype=mixed_qkv.dtype,
            device=mixed_qkv.device,
        )
        return (output, torch.empty_like(conv_state), torch.empty_like(recurrent_state))

    dispatched_op.register_fake(_fake_dispatched)

    def dispatched_impl(
        mixed_qkv: torch.Tensor,
        raw_gate: torch.Tensor,
        beta: torch.Tensor,
        output_gate: torch.Tensor,
        conv_state: torch.Tensor,
        recurrent_state: torch.Tensor,
        conv_weight: torch.Tensor,
        a_log: torch.Tensor,
        dt_bias: torch.Tensor,
        norm_weight: torch.Tensor,
        query_start_loc: torch.Tensor,
        state_indices: torch.Tensor,
        seq_lens: torch.Tensor,
        distribution: torch.Tensor,
        window_distribution: torch.Tensor,
        slot_read_offsets: torch.Tensor,
    ) -> torch.Tensor:
        output, new_conv_state, new_pool = dispatched_op(
            mixed_qkv,
            raw_gate,
            beta,
            output_gate,
            conv_state,
            recurrent_state,
            conv_weight,
            a_log,
            dt_bias,
            norm_weight,
            query_start_loc,
            state_indices,
            seq_lens,
            distribution,
            window_distribution,
            slot_read_offsets,
        )
        conv_state.copy_(new_conv_state)
        recurrent_state.copy_(new_pool)
        return output

    return dispatched_impl


def _run_in_place_pooled_kda(
    mixed_qkv: jax.Array,
    raw_gate: jax.Array,
    beta: jax.Array,
    output_gate: jax.Array,
    pool: jax.Array,
    conv_weight: jax.Array,
    a_log: jax.Array,
    dt_bias: jax.Array,
    norm_weight: jax.Array,
    query_start_loc: jax.Array,
    state_indices: jax.Array,
    seq_lens: jax.Array,
    distribution: jax.Array,
    *,
    manager_rows: int,
    split: int,
    num_heads: int,
    head_k: int,
    head_v: int,
    conv_dtype: jnp.dtype,
    lower_bound: float | None,
    eps: float,
    beta_scale: float,
) -> tuple[jax.Array, jax.Array]:
    """Runs fused KDA in place against the unified pool (value heads > 128).

    The kernel addresses manager blocks (`is_shared=True`) through a free
    reshape of the pool; the recurrent state stays row-major in the pool and
    compact in VMEM (see `memory_ref.create_allocs`).
    """
    expected_packing = 4 // jnp.dtype(pool.dtype).itemsize
    if pool.shape[-2] != expected_packing:
        raise ValueError(
            f"In-place pooled KDA expects packing axis {expected_packing} for "
            f"{pool.dtype}; got shape {tuple(pool.shape)}."
        )
    if pool.shape[0] % split != 0:
        raise ValueError(
            f"Pool block count {pool.shape[0]} is not divisible by split {split}."
        )
    logical_pool = pool.reshape(pool.shape[0] // split, manager_rows, *pool.shape[2:])
    output, new_logical_pool = _run_fused_kda(
        mixed_qkv,
        raw_gate,
        beta,
        output_gate,
        logical_pool,
        conv_weight,
        a_log,
        dt_bias,
        norm_weight,
        query_start_loc,
        state_indices,
        seq_lens,
        distribution,
        None,
        None,
        num_heads=num_heads,
        head_dim=head_k,
        head_v_dim=head_v,
        lower_bound=lower_bound,
        eps=eps,
        num_spec_tokens=0,
        beta_scale=beta_scale,
        recurrent_dtype=jnp.dtype(jnp.float32),
        conv_dtype=conv_dtype,
    )
    assert isinstance(new_logical_pool, jax.Array)
    return output, new_logical_pool.reshape(pool.shape)


def _pooled_kda_core(
    mixed_qkv: jax.Array,
    raw_gate: jax.Array,
    beta: jax.Array,
    output_gate: jax.Array,
    pool: jax.Array,  # (num_blocks, block_size, *payload, lanes)
    conv_weight: jax.Array,
    a_log: jax.Array,
    dt_bias: jax.Array,
    norm_weight: jax.Array,
    query_start_loc: jax.Array,
    state_indices: jax.Array,
    seq_lens: jax.Array,
    distribution: jax.Array,
    window_distribution: jax.Array | None = None,
    slot_read_offsets: jax.Array | None = None,
    ckpt_indices: jax.Array | None = None,
    *,
    lower_bound: float | None,
    eps: float,
    pool_block_tokens: int,
    conv_shard_heads: int | None = None,
    num_spec_tokens: int = 0,
    beta_scale: float = 1.0,
) -> tuple[jax.Array, jax.Array]:
    num_reqs = state_indices.shape[0]
    window = num_spec_tokens + 1
    dense_offsets = None
    identity = 1 + jnp.arange(num_reqs, dtype=jnp.int32) * window
    if num_spec_tokens:
        if slot_read_offsets is None or ckpt_indices is None:
            raise ValueError(
                "Pooled KDA verify requires read offsets and checkpoint indices"
            )
        if ckpt_indices.shape != (num_reqs, window):
            raise ValueError(
                "Pooled KDA checkpoint indices must match the verify window"
            )
    num_heads = a_log.shape[0]
    head_k = dt_bias.shape[0] // num_heads
    # The value head may be wider than the key head.
    head_v = norm_weight.shape[0]
    if num_spec_tokens and pooled_gdn_ssm_is_wide(head_v):
        # Value heads wider than 128 run in place on the pool; its verify-window
        # checkpoint stores have no wide-head test, and no such model serves
        # speculative decoding yet (OLMo 3.5 rejects it).
        raise NotImplementedError(
            "Speculative decoding is not supported on the in-place pooled KDA "
            f"path (value heads wider than {GRANULE_FP32_WORDS}); got {head_v}."
        )
    conv_dim = num_heads * (2 * head_k + head_v)
    kernel_size = conv_weight.shape[0]
    # The pool dtype is the attention KV dtype. The state regions keep the
    # dtypes gdn_pool_layout fixes for every reader of pool bytes (block
    # sizing, the Raiden manifest), so an fp8 pool still holds fp32 conv rows,
    # the only conv dtype the fused kernel accepts.
    conv_dtype = jnp.dtype(DEFAULT_POOLED_GDN_CONV_STATE_DTYPE.removeprefix("torch."))
    conv_elem_bytes = pooled_gdn_state_itemsize(DEFAULT_POOLED_GDN_CONV_STATE_DTYPE)
    tok_bytes = math.prod(pool.shape[2:]) * jnp.dtype(pool.dtype).itemsize
    ssm_bytes = pooled_gdn_ssm_state_bytes(
        num_v_heads=num_heads, head_k_dim=head_k, head_v_dim=head_v
    )
    conv_bytes = pooled_gdn_conv_state_bytes(kernel_size=kernel_size, conv_dim=conv_dim)
    layout = derive_pooled_gdn_state_layout(
        ssm_bytes=ssm_bytes,
        conv_bytes=conv_bytes,
        token_bytes=tok_bytes,
    )
    # Stage-3 stores whole, padded prefill-head shards in rank order; the
    # shard reshapes below assume (3, shard_heads, head_k) channels. Checked
    # before any pool access.
    shard_heads = num_heads if conv_shard_heads is None else conv_shard_heads
    if shard_heads <= 0 or num_heads % shard_heads:
        raise ValueError("KDA conv layout requires whole source head shards")
    conv_shards = num_heads // shard_heads
    if conv_shards > 1 and (head_k != head_v or pooled_gdn_ssm_is_wide(head_v)):
        raise NotImplementedError(
            "The KDA conv rank-block layout requires equal key and value head "
            f"widths of at most {GRANULE_FP32_WORDS}; got {head_k} and {head_v}."
        )
    # state_indices are MANAGER block ids, and the region offsets are
    # manager-block-relative. The pool's shape[1] unit is a pool row: the
    # 4-D MLA pool `(blocks, rows, packing, lanes)` packs `pool.shape[2]`
    # tokens per row, while the 5-D RPA pool
    # `(blocks, tokens, kv_head_groups, packing, lanes)` keeps one token per
    # row (its third dim is KV heads, not tokens). A backend with a fixed
    # kernel block size splits each manager block into `split` consecutive
    # pool blocks — so measure the regions against the manager block and let
    # gather_region/scatter_region remap the ids (`state_indices * split +
    # kb`) through their split branch.
    if pool.ndim == 3:
        if pool_block_tokens % pool.shape[1] != 0:
            raise ValueError(
                "3-D sparse MLA pool block rows must divide manager block "
                f"tokens: {pool_block_tokens} vs {pool.shape[1]}"
            )
        tokens_per_row = pool_block_tokens // pool.shape[1]
    elif pool.ndim == 4:
        tokens_per_row = pool.shape[2]
    elif pool.ndim == 5:
        tokens_per_row = 1
    else:
        raise ValueError(
            "Pooled KDA needs a 3-D sparse MLA, 4-D MLA, or 5-D RPA pool; "
            f"got shape {tuple(pool.shape)}"
        )
    if pool_block_tokens % tokens_per_row != 0:
        raise ValueError(
            "Manager block size is not a whole number of pool "
            f"rows: {pool_block_tokens} tokens at "
            f"{tokens_per_row} tokens/row"
        )
    manager_rows = pool_block_tokens // tokens_per_row
    if manager_rows % pool.shape[1] != 0:
        raise ValueError(
            "Manager block does not split into whole pool "
            f"blocks: {manager_rows} rows vs pool block of "
            f"{pool.shape[1]}"
        )
    split = manager_rows // pool.shape[1]
    if layout.required_tokens > manager_rows:
        raise ValueError(
            "KDA state regions exceed the pool block: "
            f"{layout.required_tokens} > {manager_rows}"
        )

    # Wide value heads (e.g. OLMo 3.5, d_v=512) run in place against the
    # unified pool (GDN v3 holds the state in compact VMEM layout), avoiding
    # per-step gather/scatter. Keep head_v <= 128 on the adapter path so
    # existing Kimi/Bailing conv offsets and Raiden transfer layouts stay
    # unchanged.
    if pooled_gdn_ssm_is_wide(head_v):
        if ssm_bytes % GRANULE_BYTES or conv_bytes % GRANULE_BYTES:
            raise ValueError(
                "In-place pooled KDA requires granule-aligned state sizes; got "
                f"ssm_bytes={ssm_bytes}, conv_bytes={conv_bytes}."
            )
        return _run_in_place_pooled_kda(
            mixed_qkv,
            raw_gate,
            beta,
            output_gate,
            pool,
            conv_weight,
            a_log,
            dt_bias,
            norm_weight,
            query_start_loc,
            state_indices,
            seq_lens,
            distribution,
            manager_rows=manager_rows,
            split=split,
            num_heads=num_heads,
            head_k=head_k,
            head_v=head_v,
            conv_dtype=conv_dtype,
            lower_bound=lower_bound,
            eps=eps,
            beta_scale=beta_scale,
        )

    if num_spec_tokens:
        assert slot_read_offsets is not None and ckpt_indices is not None
        # Manager blocks need not be contiguous. Keep every checkpoint in a
        # contiguous scratch window, including untouched ragged/prefill tails.
        # TODO: follow #889's is_shared=True path and access the unified pool
        # directly via ckpt_indices[s, offset], avoiding per-step gather/scatter
        # and dense checkpoint temporaries.
        num_reqs *= window
        dense_offsets = jnp.zeros(num_reqs + 1, dtype=jnp.int32)
        dense_offsets = dense_offsets.at[identity].set(slot_read_offsets[state_indices])
        state_indices = ckpt_indices.reshape(-1)

    # SSM region [0, ssm_tokens): f32 view with one head_v-wide lane group
    # per typed row, so the leading H * head_k rows are exactly the state.
    ssm_gathered = pool_adapters.gather_region(
        pool,
        state_indices,
        tok0=0,
        ntok=layout.ssm_tokens,
        out_dtype=jnp.float32,
        out_lanes=head_v,
        split=split,
    )
    ssm_rows = num_heads * head_k
    ssm_local = ssm_gathered[:, :ssm_rows, :].reshape(
        num_reqs, num_heads, head_k, head_v
    )

    # Each Stage-3 conv shard occupies whole pool rows, so Raiden can
    # concatenate aligned byte ranges without half-word scatter/gather.
    # Restore logical (taps, qkv, heads, dim) order in the existing pooled
    # adapter, just as Qwen's pair-blocked layout does. Ordinary serving has
    # one shard.
    if layout.conv_tokens % conv_shards:
        raise ValueError("KDA conv shards must occupy whole packed pool rows")
    shard_elems = (kernel_size - 1) * conv_dim // conv_shards
    padded_shard_elems = (
        layout.conv_tokens // conv_shards * tok_bytes // conv_elem_bytes
    )
    if shard_elems > padded_shard_elems:
        raise ValueError("KDA conv shard exceeds its padded pool region")
    conv_gathered = pool_adapters.gather_region(
        pool,
        state_indices,
        tok0=layout.ssm_tokens,
        ntok=layout.conv_tokens,
        out_dtype=conv_dtype,
        split=split,
    )
    conv_local = conv_gathered.reshape(num_reqs, conv_shards, padded_shard_elems)[
        :, :, :shard_elems
    ]
    if conv_shards > 1:
        conv_local = conv_local.reshape(
            num_reqs, conv_shards, kernel_size - 1, 3, shard_heads, head_k
        ).transpose(0, 2, 3, 1, 4, 5)
    conv_local = conv_local.reshape(num_reqs, kernel_size - 1, conv_dim)

    # Dense slot 0 is scratch for the kernel's idempotent null-block writes.
    conv_buf = jnp.concatenate([jnp.zeros_like(conv_local[:1]), conv_local], axis=0)
    ssm_buf = jnp.concatenate([jnp.zeros_like(ssm_local[:1]), ssm_local], axis=0)

    # The fused conv1d + GDN v3 kernel takes the conv state flat
    # [slots, K - 1, H * (2 * head_k + head_v)], channels in (q, k, v)
    # order. Padded and zero-length sequences are safe under identity
    # indices because the kernel gates their state DMAs to zero size rather
    # than redirecting them to the null slot.
    fused_core = _build_fused_core(lower_bound, eps, num_spec_tokens, beta_scale)
    output, new_conv_buf, new_ssm_buf = fused_core(
        mixed_qkv,
        raw_gate,
        beta,
        output_gate,
        conv_buf,
        ssm_buf,
        conv_weight,
        a_log,
        dt_bias,
        norm_weight,
        query_start_loc,
        identity,
        seq_lens,
        distribution,
        window_distribution,
        dense_offsets,
    )

    # Scatter the real slots back; the padding rows/elems of each region are
    # zero-filled so the pool bytes stay deterministic.
    ssm_region_rows = layout.ssm_tokens * tok_bytes // (4 * head_v)
    new_ssm = new_ssm_buf[1:].reshape(num_reqs, ssm_rows, head_v)
    new_ssm = jnp.pad(new_ssm, ((0, 0), (0, ssm_region_rows - ssm_rows), (0, 0)))
    pool = pool_adapters.scatter_region(
        pool, new_ssm, state_indices, tok0=0, ntok=layout.ssm_tokens, split=split
    )

    new_conv = new_conv_buf[1:]
    if conv_shards > 1:
        new_conv = new_conv.reshape(
            num_reqs, kernel_size - 1, 3, conv_shards, shard_heads, head_k
        ).transpose(0, 3, 1, 2, 4, 5)
    new_conv = new_conv.reshape(num_reqs, conv_shards, shard_elems)
    new_conv = jnp.pad(
        new_conv, ((0, 0), (0, 0), (0, padded_shard_elems - shard_elems))
    )
    new_conv = new_conv.reshape(num_reqs, -1, pool.shape[-1])
    pool = pool_adapters.scatter_region(
        pool,
        new_conv,
        state_indices,
        tok0=layout.ssm_tokens,
        ntok=layout.conv_tokens,
        split=split,
    )

    return output, pool


def build_kimi_pooled_kda_op(
    prefix: str,
    *,
    lower_bound: float | None,
    eps: float,
    vllm_config: VllmConfig,
    num_spec_tokens: int = 0,
    beta_scale: float = 1.0,
):
    """Build the KDA op that reads and writes its state through the pool.

    Same torch-level contract as the dense dispatched op, except the two
    state caches are replaced by the single attention-shaped pool buffer.
    The fused conv1d + GDN v3 kernel is the only kernel the pooled path
    supports (the unfused core is not available here). With value heads up
    to 128 wide, the state regions are gathered out of the pool, run through
    the kernel and scattered back. Wider value heads run in place on the pool
    (`_run_in_place_pooled_kda`). The pool stores the recurrent state
    row-major.

    The manager block size (``cache_config.block_size``) lets the op size
    the state regions against the manager block and derive the
    manager->pool-block split for the state-index remap. It is read PER
    CALL, not at build time: the platform's block-size derivation for the
    pool runs after model construction (hybrid layers are built before the
    adjusted value exists), so a value captured at build time is the
    pre-adjustment one (16) and the op would size its regions against the
    wrong manager block.

    Like the dispatched op, it supports a value head wider than the key head
    and a `beta_scale` other than 1.
    """
    conv_shard_heads = None
    if (
        tpu_envs.TPU_USE_RAIDEN_KV_CACHE_MANAGER
        and tpu_envs.TPU_RAIDEN_KIMIK3_ADMISSION
    ):
        total_heads = int(
            vllm_config.model_config.hf_text_config.linear_attn_config["num_heads"]
        )
        source_tp = int(tpu_envs.TPU_RAIDEN_TRANSFER_PARALLELISM)
        if source_tp <= 0 or total_heads % source_tp:
            raise ValueError("KDA conv source TP must divide num_heads")
        conv_shard_heads = total_heads // source_tp

    def pooled_core(
        mixed_qkv: jax.Array,
        raw_gate: jax.Array,
        beta: jax.Array,
        output_gate: jax.Array,
        pool: jax.Array,
        conv_weight: jax.Array,
        a_log: jax.Array,
        dt_bias: jax.Array,
        norm_weight: jax.Array,
        query_start_loc: jax.Array,
        state_indices: jax.Array,
        seq_lens: jax.Array,
        distribution: jax.Array,
        window_distribution: jax.Array | None = None,
        slot_read_offsets: jax.Array | None = None,
        ckpt_indices: jax.Array | None = None,
    ) -> tuple[jax.Array, jax.Array]:
        # Explicit annotated signature: pallas.jax_op's _verify_signature
        # rejects unannotated *args.
        # The op addresses the pool as (blocks, tokens, ...): the HND layout
        # (LBHNC, `VLLM_KV_CACHE_LAYOUT=HND` with the batched RPA backend)
        # puts tokens on the last axis, which the region math would misread.
        if (
            vllm_config.cache_config.get_resolved_kv_cache_layout()
            is VllmKVCacheLayout.LBHNC
        ):
            raise NotImplementedError(
                "Pooled KDA does not support the HND KV cache layout; set "
                "VLLM_KV_CACHE_LAYOUT=NHD or run without the unified KV pool."
            )
        return _pooled_kda_core(
            mixed_qkv,
            raw_gate,
            beta,
            output_gate,
            pool,
            conv_weight,
            a_log,
            dt_bias,
            norm_weight,
            query_start_loc,
            state_indices,
            seq_lens,
            distribution,
            window_distribution,
            slot_read_offsets,
            ckpt_indices,
            lower_bound=lower_bound,
            eps=eps,
            pool_block_tokens=vllm_config.cache_config.block_size,
            conv_shard_heads=conv_shard_heads,
            num_spec_tokens=num_spec_tokens,
            beta_scale=beta_scale,
        )

    # vLLM's compile cache is keyed on the model config and not on the op
    # body, so the kernel variant goes in the op name (see
    # build_kimi_dispatched_kda_op). A pooled program cached from the unfused
    # era would otherwise be served stale.
    op_name = f"pallas::kimi_pooled_kda_fused_{prefix.replace('.', '_')}"
    op_name += f"_conv_{DEFAULT_POOLED_GDN_CONV_STATE_DTYPE.removeprefix('torch.')}"
    if num_spec_tokens:
        op_name += f"_window{num_spec_tokens + 1}"
    if beta_scale != 1.0:
        op_name += f"_beta{beta_scale:g}".replace(".", "p")
    if conv_shard_heads is not None:
        # Stored state order is part of the compiled program, including for
        # decode-local requests and prefix-cache seeds, not just PD loads.
        op_name += f"_conv_rank_blocks_v1_h{conv_shard_heads}"
    pooled_op = pallas.jax_op(op_name, pooled_core, donate_argnums=(4,))

    def _fake_pooled(
        mixed_qkv,
        _raw_gate,
        _beta,
        _output_gate,
        pool,
        _conv_weight,
        a_log,
        _dt_bias,
        norm_weight,
        *args,
        **kwargs,
    ):
        output = torch.empty(
            (mixed_qkv.size(0), a_log.shape[0], norm_weight.shape[0]),
            dtype=mixed_qkv.dtype,
            device=mixed_qkv.device,
        )
        return output, torch.empty_like(pool)

    pooled_op.register_fake(_fake_pooled)

    def pooled_impl(
        mixed_qkv: torch.Tensor,
        raw_gate: torch.Tensor,
        beta: torch.Tensor,
        output_gate: torch.Tensor,
        pool: torch.Tensor,
        conv_weight: torch.Tensor,
        a_log: torch.Tensor,
        dt_bias: torch.Tensor,
        norm_weight: torch.Tensor,
        query_start_loc: torch.Tensor,
        state_indices: torch.Tensor,
        seq_lens: torch.Tensor,
        distribution: torch.Tensor,
        window_distribution: torch.Tensor | None = None,
        slot_read_offsets: torch.Tensor | None = None,
        ckpt_indices: torch.Tensor | None = None,
    ) -> torch.Tensor:
        output, new_pool = pooled_op(
            mixed_qkv,
            raw_gate,
            beta,
            output_gate,
            pool,
            conv_weight,
            a_log,
            dt_bias,
            norm_weight,
            query_start_loc,
            state_indices,
            seq_lens,
            distribution,
            window_distribution,
            slot_read_offsets,
            ckpt_indices,
        )
        pool.copy_(new_pool)
        return output

    return pooled_impl
