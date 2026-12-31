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
"""Pallas direct-ICI hypercube VMEM AllReduce + fused Gemma 4 epilogue.

Replaces XLA's AllReduce + 4 HBM-bound epilogue ops (post_norm, residual add,
next_pre_norm, dynamic per-row FP8 quantization) with a single VMEM-resident
Pallas kernel using async remote DMA hypercube stages (xor 1, 2, 4).

Strictly gated to ``num_tokens <= DIRECT_ICI_MAX_TOKENS`` (``64``): on TPU v7x
(``2x2x1``, TP8), this yields +29% to +36% E2E on Gemma 4 31B Dense and +22% to
+30% E2E on Gemma 4 26B MoE at ``B=1..16``, and hands off to ``hierrs_tc``
above ``B=64`` where large payloads regress.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

DIRECT_ICI_MAX_TOKENS = 64
_SUPPORTED_TP_SIZES = (2, 4, 8)
_FP8_MAX = 448.0
_MIN_SCALE = 1e-12


def is_direct_ici_ar_epilogue_supported(
    num_tokens: int, hidden_size: int, tp_size: int
) -> bool:
    """Whether ``(num_tokens, hidden_size, tp_size)`` fits the direct-ICI gate."""
    return (
        1 <= num_tokens <= DIRECT_ICI_MAX_TOKENS
        and tp_size in _SUPPORTED_TP_SIZES
        and hidden_size > 0
        and hidden_size % 128 == 0
    )


def _pad_rows(num_tokens: int) -> int:
    return max(16, ((num_tokens + 7) // 8) * 8)


def direct_ici_allreduce_epilogue_reference(
    partial: jax.Array,
    residual: jax.Array,
    post_weight: jax.Array,
    next_weight: jax.Array,
    *,
    tp_axis_name: str | None = "tp",
    eps: float = 1e-6,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Exact JAX reference for AllReduce + post_norm + residual + next_norm + FP8."""
    acc = partial.astype(jnp.float32)
    if tp_axis_name is not None:
        acc = lax.psum(acc, tp_axis_name)
    inv_rms1 = lax.rsqrt(jnp.mean(acc * acc, axis=-1, keepdims=True) + eps)
    new_res = (
        residual.astype(jnp.float32)
        + acc * inv_rms1 * post_weight.astype(jnp.float32)[None, :]
    )
    inv_rms2 = lax.rsqrt(jnp.mean(new_res * new_res, axis=-1, keepdims=True) + eps)
    normed2 = new_res * inv_rms2 * next_weight.astype(jnp.float32)[None, :]
    amax = jnp.max(jnp.abs(normed2), axis=-1, keepdims=True)
    scale = jnp.maximum(amax / _FP8_MAX, _MIN_SCALE)
    xq = jnp.clip(normed2 / scale, -_FP8_MAX, _FP8_MAX).astype(jnp.float8_e4m3fn)
    return new_res.astype(jnp.bfloat16), xq, scale.astype(jnp.float32)


def direct_ici_allreduce_epilogue(
    partial: jax.Array,
    residual: jax.Array,
    post_weight: jax.Array,
    next_weight: jax.Array,
    *,
    tp_axis_name: str = "tp",
    tp_size: int = 8,
    eps: float = 1e-6,
    collective_id: int = 0,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Fused Pallas VMEM hypercube AllReduce + post_norm + residual + next_norm + FP8.

    Must be invoked inside ``jax.shard_map`` over ``tp_axis_name`` of size
    ``tp_size`` in ``(2, 4, 8)``.
    """
    b_orig, hidden = partial.shape
    if not is_direct_ici_ar_epilogue_supported(b_orig, hidden, tp_size):
        raise ValueError(
            "direct_ici_allreduce_epilogue requires "
            f"1 <= B <= {DIRECT_ICI_MAX_TOKENS}, "
            f"tp_size in {_SUPPORTED_TP_SIZES}, and hidden % 128 == 0; "
            f"got B={b_orig}, H={hidden}, tp_size={tp_size}"
        )

    b_pad = _pad_rows(b_orig)
    pad_b = b_pad - b_orig
    partial_in = (
        partial if pad_b == 0 else jnp.pad(partial, ((0, pad_b), (0, 0)))
    ).astype(jnp.bfloat16)
    res_in = (
        residual if pad_b == 0 else jnp.pad(residual, ((0, pad_b), (0, 0)))
    ).astype(jnp.bfloat16)
    pw_in = post_weight.astype(jnp.bfloat16)
    nw_in = next_weight.astype(jnp.bfloat16)

    num_stages = tp_size.bit_length() - 1
    xor_masks = tuple(1 << s for s in range(num_stages))

    def _kernel(
        partial_ref,
        res_ref,
        post_w_ref,
        next_w_ref,
        out_res_ref,
        out_xq_ref,
        out_xs_ref,
        scratch_send,
        *stage_scratches,
    ):
        recv_bufs = stage_scratches[:num_stages]
        send_sems = stage_scratches[num_stages : 2 * num_stages]
        recv_sems = stage_scratches[2 * num_stages :]

        dev_id = lax.axis_index(tp_axis_name)
        logical = pl.DeviceIdType.LOGICAL
        barrier = pltpu.get_barrier_semaphore()
        for d in range(tp_size):
            pl.semaphore_signal(barrier, 1, device_id=d, device_id_type=logical)
        pl.semaphore_wait(barrier, tp_size)

        acc = partial_ref[...].astype(jnp.float32)
        for xor_mask, r_buf, s_sem, r_sem in zip(
            xor_masks, recv_bufs, send_sems, recv_sems
        ):
            peer = lax.bitwise_xor(dev_id, jnp.int32(xor_mask))
            scratch_send[...] = acc.astype(jnp.bfloat16)
            copy = pltpu.make_async_remote_copy(
                src_ref=scratch_send,
                dst_ref=r_buf,
                send_sem=s_sem,
                recv_sem=r_sem,
                device_id=peer,
                device_id_type=logical,
            )
            copy.start()
            copy.wait_recv()
            copy.wait_send()
            acc = acc + r_buf[...].astype(jnp.float32)

        pw = post_w_ref[...].astype(jnp.float32)[None, :]
        nw = next_w_ref[...].astype(jnp.float32)[None, :]
        inv_rms1 = lax.rsqrt(jnp.mean(acc * acc, axis=-1, keepdims=True) + eps)
        new_res = res_ref[...].astype(jnp.float32) + acc * inv_rms1 * pw
        out_res_ref[...] = new_res.astype(jnp.bfloat16)

        inv_rms2 = lax.rsqrt(jnp.mean(new_res * new_res, axis=-1, keepdims=True) + eps)
        normed2 = new_res * inv_rms2 * nw
        amax = jnp.max(jnp.abs(normed2), axis=-1, keepdims=True)
        scale = jnp.maximum(amax / _FP8_MAX, _MIN_SCALE)
        out_xq_ref[...] = jnp.clip(normed2 / scale, -_FP8_MAX, _FP8_MAX).astype(
            jnp.float8_e4m3fn
        )
        out_xs_ref[...] = scale.astype(jnp.float32)

    scratch_shapes = (
        pltpu.VMEM((b_pad, hidden), jnp.bfloat16),
        *(pltpu.VMEM((b_pad, hidden), jnp.bfloat16) for _ in range(num_stages)),
        *(pltpu.SemaphoreType.DMA for _ in range(2 * num_stages)),
    )
    out_res, out_xq, out_xs = pl.pallas_call(
        _kernel,
        out_shape=(
            jax.ShapeDtypeStruct((b_pad, hidden), jnp.bfloat16),
            jax.ShapeDtypeStruct((b_pad, hidden), jnp.float8_e4m3fn),
            jax.ShapeDtypeStruct((b_pad, 1), jnp.float32),
        ),
        in_specs=(
            pl.BlockSpec(memory_space=pltpu.VMEM),
            pl.BlockSpec(memory_space=pltpu.VMEM),
            pl.BlockSpec(memory_space=pltpu.VMEM),
            pl.BlockSpec(memory_space=pltpu.VMEM),
        ),
        out_specs=(
            pl.BlockSpec(memory_space=pltpu.VMEM),
            pl.BlockSpec(memory_space=pltpu.VMEM),
            pl.BlockSpec(memory_space=pltpu.VMEM),
        ),
        scratch_shapes=scratch_shapes,
        compiler_params=pltpu.CompilerParams(collective_id=collective_id),
    )(partial_in, res_in, pw_in, nw_in)
    return out_res[:b_orig], out_xq[:b_orig], out_xs[:b_orig]
