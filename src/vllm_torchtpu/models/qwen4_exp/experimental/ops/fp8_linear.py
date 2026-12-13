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
"""Custom-op boundary for the Qwen4Exp FP8 projections (``quant.py``).

``fp8_linear_jax`` is the JAX body of the ``qwen4_exp::fp8_linear`` op: one
FP8 x FP8 ``dot_general`` (W8A8) above the W8A16 row cutoff, or BF16
activations against the FP8 weight (W8A16) at or below it.
"""

from __future__ import annotations

from collections.abc import Callable
from threading import Lock
from typing import Any

import jax
import jax.numpy as jnp
import torch

from .. import envs

try:
    FP8_MAX = float(jnp.finfo(jnp.float8_e4m3fn).max)
    # Smallest absmax a scale is computed from (weight rows and activation
    # tokens). Below it, absmax / FP8_MAX is a float32 subnormal, which the TPU
    # flushes to zero, and FP8_MAX / absmax overflows float32.
    FP8_MIN_AMAX = FP8_MAX * float(jnp.finfo(jnp.float32).tiny)
except Exception:
    import numpy as _np

    FP8_MAX = 448.0
    FP8_MIN_AMAX = FP8_MAX * float(_np.finfo(_np.float32).tiny)


def fp8_linear_jax(
    x: jax.Array,
    w_q: jax.Array,
    w_scale: jax.Array,
    w8a16_max_rows: int = 0,
    w_q_lo: jax.Array | None = None,
    w_scale_lo: jax.Array | None = None,
) -> jax.Array:
    """``x @ dequant(w_q)`` for ``x`` [m, k], ``w_q`` FP8 [k, n], ``w_scale`` [n].

    ``m`` is static at trace time, so each token bucket compiles one branch.
    When ``VLLM_TPU_FP8_LINEAR_PREFILL_HIGH_PREC`` is enabled, prefill buckets
    (``m > w8a16_max_rows``) recover full BF16 mantissa fidelity via dual-FP8
    residual dequantization (when ``w_q_lo`` is supplied) or 2-pass FP8
    activation residual accumulation, while decode buckets (``m <=
    w8a16_max_rows``) read only the 1-byte ``w_q`` tensor (W8A16).
    """
    if x.shape[1] != w_q.shape[0]:
        raise ValueError(
            f"Input hidden dim {x.shape[1]} must match weight hidden dim "
            f"{w_q.shape[0]}."
        )
    dims = (((1,), (0,)), ((), ()))
    if 0 < x.shape[0] <= w8a16_max_rows:
        out = jax.lax.dot_general(
            x, w_q.astype(x.dtype), dims, preferred_element_type=jnp.float32
        )
        return (out * w_scale[None, :]).astype(x.dtype)
    pure_w8a8 = w8a16_max_rows < 0 and bool(envs.VLLM_TPU_MTP_PURE_W8A8_DECODE)
    if envs.VLLM_TPU_FP8_LINEAR_PREFILL_HIGH_PREC and not pure_w8a8:
        if w_q_lo is not None and w_scale_lo is not None:
            w_deq = (
                w_q.astype(jnp.float32) * w_scale[None, :]
                + w_q_lo.astype(jnp.float32) * w_scale_lo[None, :]
            ).astype(x.dtype)
            return jax.lax.dot_general(
                x, w_deq, dims, preferred_element_type=jnp.float32
            ).astype(x.dtype)
        x32 = x.astype(jnp.float32)
        if envs.VLLM_TPU_FP8_LINEAR_FAST_QUANT:
            amax_hi = jnp.max(jnp.abs(x), axis=1, keepdims=True).astype(jnp.float32)
        else:
            amax_hi = jnp.max(jnp.abs(x32), axis=1, keepdims=True)
        s_hi = jnp.maximum(amax_hi, FP8_MIN_AMAX) / FP8_MAX
        x_hi = jnp.clip(x32 / s_hi, -FP8_MAX, FP8_MAX).astype(w_q.dtype)
        r_x = x32 - x_hi.astype(jnp.float32) * s_hi
        s_lo = (
            jnp.maximum(jnp.max(jnp.abs(r_x), axis=1, keepdims=True), FP8_MIN_AMAX)
            / FP8_MAX
        )
        x_lo = jnp.clip(r_x / s_lo, -FP8_MAX, FP8_MAX).astype(w_q.dtype)
        out_hi = (
            jax.lax.dot_general(x_hi, w_q, dims, preferred_element_type=jnp.float32)
            * s_hi
        )
        out_lo = (
            jax.lax.dot_general(x_lo, w_q, dims, preferred_element_type=jnp.float32)
            * s_lo
        )
        return ((out_hi + out_lo) * w_scale[None, :]).astype(x.dtype)
    if envs.VLLM_TPU_FP8_LINEAR_FAST_QUANT or (pure_w8a8 and x.dtype == jnp.bfloat16):
        # Bit-exact BF16 abs+reduce_max skips widening the full [m, k] tensor
        # to f32 before reduction while keeping quantization values bit-exact.
        amax = jnp.max(jnp.abs(x), axis=1, keepdims=True).astype(jnp.float32)
        amax = jnp.maximum(amax, FP8_MIN_AMAX)
        x_q = jnp.clip(
            x.astype(jnp.float32) * (FP8_MAX / amax), -FP8_MAX, FP8_MAX
        ).astype(w_q.dtype)
        out = jax.lax.dot_general(x_q, w_q, dims, preferred_element_type=jnp.float32)
        return (out * (amax / FP8_MAX) * w_scale[None, :]).astype(x.dtype)
    x32 = x.astype(jnp.float32)
    amax = jnp.max(jnp.abs(x32), axis=1, keepdims=True)
    amax = jnp.maximum(amax, FP8_MIN_AMAX)
    x_q = jnp.clip(x32 * (FP8_MAX / amax), -FP8_MAX, FP8_MAX).astype(w_q.dtype)
    out = jax.lax.dot_general(x_q, w_q, dims, preferred_element_type=jnp.float32)
    return (out * (amax / FP8_MAX) * w_scale[None, :]).astype(x.dtype)


def _fp8_linear_single_op_jax(
    x: jax.Array, w_q: jax.Array, w_scale: jax.Array, w8a16_max_rows: int = 0
) -> jax.Array:
    return fp8_linear_jax(x, w_q, w_scale, w8a16_max_rows=w8a16_max_rows)


def mtp_fc_fuse_fp8_jax(
    norm_embeds: jax.Array,
    norm_hidden: jax.Array,
    fc_emb_w_q: jax.Array,
    fc_emb_w_scale: jax.Array,
    fc_hid_w_q: jax.Array,
    fc_hid_w_scale: jax.Array,
    emb_w8a16_max_rows: int = -1,
    hid_w8a16_max_rows: int = -1,
) -> jax.Array:
    """Fuse MTP ``fc_embedding``, ``fc_hidden``, and HC-stream broadcast add.

    Executes both independent W8A8 FP8 projections and the ``[T, hc, H]``
    embedding broadcast add inside one StableHLO computation so intermediate
    ``[T, H]`` and ``[T*hc, H]`` BF16 projection outputs stay in VMEM instead
    of round-tripping through HBM across two custom-call barriers. Preserves
    every BF16/FP8 rounding boundary at 0-ULP parity with unfused execution.
    """
    tokens, hidden = norm_embeds.shape
    if fc_emb_w_q.shape[0] != hidden or fc_hid_w_q.shape[0] != hidden:
        raise ValueError(
            f"MTP fused FC input hidden dim {hidden} must match weight dims "
            f"{fc_emb_w_q.shape[0]} and {fc_hid_w_q.shape[0]}."
        )
    out_dim = fc_hid_w_q.shape[1]
    if fc_emb_w_q.shape[1] != out_dim:
        raise ValueError(
            f"MTP fused FC output dims must match: {fc_emb_w_q.shape[1]} vs {out_dim}."
        )
    if norm_hidden.shape[0] != tokens or norm_hidden.shape[1] % hidden != 0:
        raise ValueError(
            f"MTP fused FC hidden shape {norm_hidden.shape} incompatible with "
            f"norm_embeds shape {norm_embeds.shape}."
        )
    hc_count = norm_hidden.shape[1] // hidden
    emb_proj = fp8_linear_jax(
        norm_embeds,
        fc_emb_w_q,
        fc_emb_w_scale,
        w8a16_max_rows=emb_w8a16_max_rows,
    )
    hid_proj = fp8_linear_jax(
        norm_hidden.reshape(tokens * hc_count, hidden),
        fc_hid_w_q,
        fc_hid_w_scale,
        w8a16_max_rows=hid_w8a16_max_rows,
    )
    fused = hid_proj.reshape(tokens, hc_count, out_dim) + emb_proj[:, None, :]
    return fused.reshape(tokens, hc_count * out_dim)


def fp8_linear_dual_jax(
    x: jax.Array,
    w_q: jax.Array,
    w_scale: jax.Array,
    w_q_lo: jax.Array,
    w_scale_lo: jax.Array,
    w8a16_max_rows: int = 0,
) -> jax.Array:
    """Dual-FP8 custom-op body with non-optional Tensor operands."""
    return fp8_linear_jax(
        x,
        w_q,
        w_scale,
        w8a16_max_rows=w8a16_max_rows,
        w_q_lo=w_q_lo,
        w_scale_lo=w_scale_lo,
    )


def _reduce_logits_top1_jax(
    logits: jax.Array, valid_cols: int = -1, vocab_start: int = 0
) -> jax.Array:
    """Single-pass VMEM ``(max_val_f32, global_id_f32)`` reduction over ``[m, n]``.

    Reduces ``logits`` (already rounded to the LM head's output dtype, e.g.
    ``bfloat16``) and ``int32`` column indices in one variadic
    ``jax.lax.reduce`` so the full ``[m, n]`` logits tensor is never
    materialized to HBM and no ``int64`` ``X64Split`` ops are emitted. Ties
    resolve to the lowest column index (matching ``torch.argmax``). Pass
    ``0 <= valid_cols < n`` to mask padded tail columns to ``-inf``; negative
    or ``>= n`` leaves all ``n`` columns unmasked.
    """
    m, n = logits.shape
    iota = jax.lax.broadcasted_iota(jnp.int32, (m, n), 1)
    vals = logits
    if 0 <= valid_cols < n:
        neg_inf = jnp.asarray(-jnp.inf, dtype=vals.dtype)
        vals = jnp.where(iota < valid_cols, vals, neg_inf)

    def _reducer(
        a: tuple[jax.Array, jax.Array], b: tuple[jax.Array, jax.Array]
    ) -> tuple[jax.Array, jax.Array]:
        va, ia = a
        vb, ib = b
        take_a = (va > vb) | ((va == vb) & (ia <= ib))
        return jnp.where(take_a, va, vb), jnp.where(take_a, ia, ib)

    init_val = jnp.asarray(-jnp.inf, dtype=vals.dtype)
    init_idx = jnp.asarray(n, dtype=jnp.int32)
    best_val, best_idx = jax.lax.reduce(
        (vals, iota), (init_val, init_idx), _reducer, dimensions=(1,)
    )
    global_id = (best_idx + jnp.int32(vocab_start)).astype(jnp.float32)
    return jnp.stack([best_val.astype(jnp.float32), global_id], axis=-1)


def fp8_linear_top1_jax(
    x: jax.Array,
    w_q: jax.Array,
    w_scale: jax.Array,
    valid_cols: int = -1,
    vocab_start: int = 0,
    w8a16_max_rows: int = 0,
) -> jax.Array:
    """Fused W8A8 FP8 LM-head projection + VMEM local top-1 ``[m, 2] float32``."""
    eff_max_rows = (
        -1
        if w8a16_max_rows <= 0 and envs.VLLM_TPU_MTP_PURE_W8A8_DECODE
        else w8a16_max_rows
    )
    logits = _fp8_linear_single_op_jax(x, w_q, w_scale, eff_max_rows)
    return _reduce_logits_top1_jax(logits, valid_cols, vocab_start)


def bf16_linear_top1_jax(
    x: jax.Array,
    w: jax.Array,
    valid_cols: int = -1,
    vocab_start: int = 0,
) -> jax.Array:
    """Fused BF16 hidden-major LM-head projection + VMEM top-1 ``[m, 2] float32``."""
    if x.shape[1] != w.shape[0]:
        raise ValueError(
            f"Input hidden dim {x.shape[1]} must match weight hidden dim "
            f"{w.shape[0]}."
        )
    dims = (((1,), (0,)), ((), ()))
    logits = jax.lax.dot_general(
        x, w, dims, preferred_element_type=jnp.float32
    ).astype(x.dtype)
    return _reduce_logits_top1_jax(logits, valid_cols, vocab_start)


def _cpu_torch_to_jax(t: torch.Tensor) -> jax.Array:
    import ml_dtypes

    tc = t.detach().cpu().contiguous()
    if tc.dtype == torch.bfloat16:
        arr = tc.view(torch.uint16).numpy().view(ml_dtypes.bfloat16)
        return jnp.asarray(arr, dtype=jnp.bfloat16)
    if tc.dtype == torch.float8_e4m3fn:
        arr = tc.view(torch.uint8).numpy().view(ml_dtypes.float8_e4m3fn)
        return jnp.asarray(arr, dtype=jnp.float8_e4m3fn)
    if tc.dtype == torch.float16:
        return jnp.asarray(tc.numpy(), dtype=jnp.float16)
    return jnp.asarray(tc.numpy(), dtype=jnp.float32)


def _cpu_jax_to_torch(a: jax.Array, device: torch.device) -> torch.Tensor:
    import numpy as np

    if a.dtype == jnp.bfloat16:
        u16 = np.array(jax.lax.bitcast_convert_type(a, jnp.uint16), copy=True)
        return torch.from_numpy(u16).view(torch.bfloat16).to(device)
    if a.dtype == jnp.float16:
        return torch.from_numpy(np.array(a, dtype=np.float16, copy=True)).to(device)
    return torch.from_numpy(np.array(a, dtype=np.float32, copy=True)).to(device)


_fp8_linear_op: Callable[..., Any] | None = None
_fp8_linear_dual_op: Callable[..., Any] | None = None
_fp8_linear_top1_op: Callable[..., Any] | None = None
_bf16_linear_top1_op: Callable[..., Any] | None = None
_mtp_fc_fuse_fp8_op: Callable[..., Any] | None = None
_fp8_linear_op_lock = Lock()


def _get_fp8_linear_op() -> Callable[..., Any]:
    global _fp8_linear_op
    op = _fp8_linear_op
    if op is not None:
        return op
    with _fp8_linear_op_lock:
        op = _fp8_linear_op
        if op is None:
            try:
                from torch_tpu._internal import pallas
            except ModuleNotFoundError:

                def _cpu_op(
                    x: torch.Tensor,
                    w_q: torch.Tensor,
                    w_scale: torch.Tensor,
                    w8a16_max_rows: int = 0,
                ) -> torch.Tensor:
                    out = _fp8_linear_single_op_jax(
                        _cpu_torch_to_jax(x),
                        _cpu_torch_to_jax(w_q),
                        _cpu_torch_to_jax(w_scale),
                        w8a16_max_rows,
                    )
                    return _cpu_jax_to_torch(out, x.device)

                _fp8_linear_op = _cpu_op
                return _cpu_op

            op = pallas.jax_op("qwen4_exp::fp8_linear", _fp8_linear_single_op_jax)

            def _fake(
                x: torch.Tensor,
                w_q: torch.Tensor,
                w_scale: torch.Tensor,
                w8a16_max_rows: int = 0,
            ) -> torch.Tensor:
                del w_scale, w8a16_max_rows
                return x.new_empty(x.shape[0], w_q.shape[1])

            op.register_fake(_fake)
            _fp8_linear_op = op
    return op


def _get_fp8_linear_dual_op() -> Callable[..., Any]:
    global _fp8_linear_dual_op
    op = _fp8_linear_dual_op
    if op is not None:
        return op
    with _fp8_linear_op_lock:
        op = _fp8_linear_dual_op
        if op is None:
            try:
                from torch_tpu._internal import pallas
            except ModuleNotFoundError:

                def _cpu_dual_op(
                    x: torch.Tensor,
                    w_q: torch.Tensor,
                    w_scale: torch.Tensor,
                    w_q_lo: torch.Tensor,
                    w_scale_lo: torch.Tensor,
                    w8a16_max_rows: int = 0,
                ) -> torch.Tensor:
                    out = fp8_linear_dual_jax(
                        _cpu_torch_to_jax(x),
                        _cpu_torch_to_jax(w_q),
                        _cpu_torch_to_jax(w_scale),
                        _cpu_torch_to_jax(w_q_lo),
                        _cpu_torch_to_jax(w_scale_lo),
                        w8a16_max_rows,
                    )
                    return _cpu_jax_to_torch(out, x.device)

                _fp8_linear_dual_op = _cpu_dual_op
                return _cpu_dual_op

            op = pallas.jax_op("qwen4_exp::fp8_linear_dual", fp8_linear_dual_jax)

            def _fake_dual(
                x: torch.Tensor,
                w_q: torch.Tensor,
                w_scale: torch.Tensor,
                w_q_lo: torch.Tensor,
                w_scale_lo: torch.Tensor,
                w8a16_max_rows: int = 0,
            ) -> torch.Tensor:
                del w_scale, w_q_lo, w_scale_lo, w8a16_max_rows
                return x.new_empty(x.shape[0], w_q.shape[1])

            op.register_fake(_fake_dual)
            _fp8_linear_dual_op = op
    return op


def _call_fp8_linear(
    op: Callable[..., Any],
    x: torch.Tensor,
    w_q: torch.Tensor,
    w_scale: torch.Tensor,
    w8a16_max_rows: int,
) -> torch.Tensor:
    x_2d = x.reshape(-1, x.shape[-1])
    out = op(x_2d, w_q, w_scale, w8a16_max_rows)
    return out.reshape(*x.shape[:-1], w_q.shape[1])


def _call_fp8_linear_dual(
    op: Callable[..., Any],
    x: torch.Tensor,
    w_q: torch.Tensor,
    w_scale: torch.Tensor,
    w_q_lo: torch.Tensor,
    w_scale_lo: torch.Tensor,
    w8a16_max_rows: int,
) -> torch.Tensor:
    x_2d = x.reshape(-1, x.shape[-1])
    out = op(x_2d, w_q, w_scale, w_q_lo, w_scale_lo, w8a16_max_rows)
    return out.reshape(*x.shape[:-1], w_q.shape[1])


def _get_fp8_linear_top1_op() -> Callable[..., Any]:
    global _fp8_linear_top1_op
    op = _fp8_linear_top1_op
    if op is not None:
        return op
    with _fp8_linear_op_lock:
        op = _fp8_linear_top1_op
        if op is None:
            try:
                from torch_tpu._internal import pallas
            except ModuleNotFoundError:

                def _cpu_op(
                    x: torch.Tensor,
                    w_q: torch.Tensor,
                    w_scale: torch.Tensor,
                    valid_cols: int = -1,
                    vocab_start: int = 0,
                    w8a16_max_rows: int = 0,
                ) -> torch.Tensor:
                    out = fp8_linear_top1_jax(
                        _cpu_torch_to_jax(x),
                        _cpu_torch_to_jax(w_q),
                        _cpu_torch_to_jax(w_scale),
                        valid_cols,
                        vocab_start,
                        w8a16_max_rows,
                    )
                    return _cpu_jax_to_torch(out, x.device)

                _fp8_linear_top1_op = _cpu_op
                return _cpu_op

            op = pallas.jax_op("qwen4_exp::fp8_linear_top1", fp8_linear_top1_jax)

            def _fake(
                x: torch.Tensor,
                w_q: torch.Tensor,
                w_scale: torch.Tensor,
                valid_cols: int = -1,
                vocab_start: int = 0,
                w8a16_max_rows: int = 0,
            ) -> torch.Tensor:
                del w_q, w_scale, valid_cols, vocab_start, w8a16_max_rows
                return x.new_empty((x.shape[0], 2), dtype=torch.float32)

            op.register_fake(_fake)
            _fp8_linear_top1_op = op
    return op


def _get_bf16_linear_top1_op() -> Callable[..., Any]:
    global _bf16_linear_top1_op
    op = _bf16_linear_top1_op
    if op is not None:
        return op
    with _fp8_linear_op_lock:
        op = _bf16_linear_top1_op
        if op is None:
            try:
                from torch_tpu._internal import pallas
            except ModuleNotFoundError:

                def _cpu_op(
                    x: torch.Tensor,
                    w: torch.Tensor,
                    valid_cols: int = -1,
                    vocab_start: int = 0,
                ) -> torch.Tensor:
                    out = bf16_linear_top1_jax(
                        _cpu_torch_to_jax(x),
                        _cpu_torch_to_jax(w),
                        valid_cols,
                        vocab_start,
                    )
                    return _cpu_jax_to_torch(out, x.device)

                _bf16_linear_top1_op = _cpu_op
                return _cpu_op

            op = pallas.jax_op("qwen4_exp::bf16_linear_top1", bf16_linear_top1_jax)

            def _fake(
                x: torch.Tensor,
                w: torch.Tensor,
                valid_cols: int = -1,
                vocab_start: int = 0,
            ) -> torch.Tensor:
                del w, valid_cols, vocab_start
                return x.new_empty((x.shape[0], 2), dtype=torch.float32)

            op.register_fake(_fake)
            _bf16_linear_top1_op = op
    return op


def _call_fp8_linear_top1(
    op: Callable[..., Any],
    x: torch.Tensor,
    w_q: torch.Tensor,
    w_scale: torch.Tensor,
    valid_cols: int,
    vocab_start: int,
    w8a16_max_rows: int = 0,
) -> torch.Tensor:
    x_2d = x.reshape(-1, x.shape[-1])
    return op(x_2d, w_q, w_scale, valid_cols, vocab_start, w8a16_max_rows)


def _call_bf16_linear_top1(
    op: Callable[..., Any],
    x: torch.Tensor,
    w: torch.Tensor,
    valid_cols: int,
    vocab_start: int,
) -> torch.Tensor:
    x_2d = x.reshape(-1, x.shape[-1])
    return op(x_2d, w, valid_cols, vocab_start)


def _get_mtp_fc_fuse_fp8_op() -> Callable[..., Any]:
    global _mtp_fc_fuse_fp8_op
    op = _mtp_fc_fuse_fp8_op
    if op is not None:
        return op
    with _fp8_linear_op_lock:
        op = _mtp_fc_fuse_fp8_op
        if op is None:
            try:
                from torch_tpu._internal import pallas
            except ModuleNotFoundError:

                def _cpu_op(
                    norm_embeds: torch.Tensor,
                    norm_hidden: torch.Tensor,
                    fc_emb_w_q: torch.Tensor,
                    fc_emb_w_scale: torch.Tensor,
                    fc_hid_w_q: torch.Tensor,
                    fc_hid_w_scale: torch.Tensor,
                    emb_w8a16_max_rows: int = -1,
                    hid_w8a16_max_rows: int = -1,
                ) -> torch.Tensor:
                    out = mtp_fc_fuse_fp8_jax(
                        _cpu_torch_to_jax(norm_embeds),
                        _cpu_torch_to_jax(norm_hidden),
                        _cpu_torch_to_jax(fc_emb_w_q),
                        _cpu_torch_to_jax(fc_emb_w_scale),
                        _cpu_torch_to_jax(fc_hid_w_q),
                        _cpu_torch_to_jax(fc_hid_w_scale),
                        emb_w8a16_max_rows,
                        hid_w8a16_max_rows,
                    )
                    return _cpu_jax_to_torch(out, norm_embeds.device)

                _mtp_fc_fuse_fp8_op = _cpu_op
                return _cpu_op

            op = pallas.jax_op("qwen4_exp::mtp_fc_fuse_fp8", mtp_fc_fuse_fp8_jax)

            def _fake(
                norm_embeds: torch.Tensor,
                norm_hidden: torch.Tensor,
                fc_emb_w_q: torch.Tensor,
                fc_emb_w_scale: torch.Tensor,
                fc_hid_w_q: torch.Tensor,
                fc_hid_w_scale: torch.Tensor,
                emb_w8a16_max_rows: int = -1,
                hid_w8a16_max_rows: int = -1,
            ) -> torch.Tensor:
                del fc_emb_w_q, fc_emb_w_scale, fc_hid_w_scale
                del emb_w8a16_max_rows, hid_w8a16_max_rows
                hc_count = norm_hidden.shape[1] // norm_embeds.shape[1]
                return norm_hidden.new_empty(
                    (norm_embeds.shape[0], hc_count * fc_hid_w_q.shape[1])
                )

            op.register_fake(_fake)
            _mtp_fc_fuse_fp8_op = op
    return op


def _call_mtp_fc_fuse_fp8(
    op: Callable[..., Any],
    norm_embeds: torch.Tensor,
    norm_hidden: torch.Tensor,
    fc_emb_w_q: torch.Tensor,
    fc_emb_w_scale: torch.Tensor,
    fc_hid_w_q: torch.Tensor,
    fc_hid_w_scale: torch.Tensor,
    emb_w8a16_max_rows: int = -1,
    hid_w8a16_max_rows: int = -1,
) -> torch.Tensor:
    return op(
        norm_embeds,
        norm_hidden,
        fc_emb_w_q,
        fc_emb_w_scale,
        fc_hid_w_q,
        fc_hid_w_scale,
        emb_w8a16_max_rows,
        hid_w8a16_max_rows,
    )
