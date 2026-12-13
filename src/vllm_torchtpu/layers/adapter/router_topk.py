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
"""Torch bridge for the sort-free MoE router top-k.

On TPU the selection runs as the Pallas kernel in ``kernels/router_topk.py``,
elsewhere as the identical plain-torch algorithm in
``layers/core/rowmax_topk.py``.
"""

import jax
import jax.numpy as jnp
import torch
from torch_tpu._internal import pallas

from vllm_torchtpu import envs
from vllm_torchtpu.kernels.router_topk import (
    router_topk,
    router_topk_biased,
    router_topk_values,
)
from vllm_torchtpu.layers.core.rowmax_topk import rowmax_topk


def _fake_router_topk(scores: torch.Tensor, topk: int):
    rows = scores.shape[0]
    return (
        torch.empty((rows, topk), dtype=torch.float32, device=scores.device),
        torch.empty((rows, topk), dtype=torch.int32, device=scores.device),
    )


# Registered at import, not lazily: this op is called from inside the MoE
# forward, and Dynamo cannot trace a lock-guarded registration there.
_op = pallas.jax_op("pallas::moe_router_topk", router_topk)
_op.register_fake(_fake_router_topk)
_values_op = pallas.jax_op("pallas::moe_router_topk_values", router_topk_values)
_values_op.register_fake(lambda scores, values, topk: _fake_router_topk(scores, topk))


def _fake_router_topk_biased(scores: torch.Tensor, bias: torch.Tensor, topk: int):
    return _fake_router_topk(scores, topk)


_op_biased = pallas.jax_op("pallas::moe_router_topk_biased", router_topk_biased)
_op_biased.register_fake(_fake_router_topk_biased)


# Read at import, outside the compiled forward (as moe_routing._ROUTER_TOPK).
_FUSED_BIAS_MIN_ROWS = int(envs.TPU_ROUTER_TOPK_FUSED_BIAS_MIN_ROWS)


def rowmax_select_biased(
    scores: torch.Tensor, bias: torch.Tensor, topk: int
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """``(scores.gather(ids), ids)`` with ``ids`` the top-k of ``scores +
    bias``, in one kernel pass (TPU_ROUTER_TOPK_FUSED_BIAS_MIN_ROWS); None
    when the call does not qualify (the caller takes the unfused path)."""
    min_rows = _FUSED_BIAS_MIN_ROWS
    if (
        min_rows <= 0
        or scores.device.type != "tpu"
        or scores.dim() != 2
        or scores.shape[0] < min_rows
        or scores.shape[0] % 128
    ):
        return None
    # No print here: this runs under Dynamo (the kernel side logs the proof).
    return _op_biased(scores.float(), bias.float().reshape(-1), topk)


def rowmax_select(scores: torch.Tensor, topk: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Sort-free ``topk`` over the expert axis of ``[rows, experts]`` scores."""
    if scores.device.type != "tpu":
        return rowmax_topk(scores, topk)
    if scores.dim() != 2:
        raise ValueError(
            f"router top-k kernel expects [rows, experts], got {scores.shape}"
        )
    return _op(scores.float(), topk)


def rowmax_select_values(
    scores: torch.Tensor, values: torch.Tensor, topk: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """`rowmax_select` of ``scores`` returning ``values`` (same shape) at the
    picked columns: ``(values.gather(-1, ids), ids)``."""
    if scores.device.type != "tpu":
        _, ids = rowmax_topk(scores, topk)
        return values.gather(-1, ids.long()), ids
    if scores.dim() != 2 or values.shape != scores.shape:
        raise ValueError(
            f"router top-k kernel expects [rows, experts] x2, got {scores.shape},"
            f" {values.shape}"
        )
    return _values_op(scores.float(), values.float(), topk)


# TPU_MOE_ROUTE_GLUE_KERNEL: the router's whole tail in one kernel
# (kernels/moe_route_glue.py). Read at import, outside the compiled forward.
_GLUE = bool(envs.TPU_MOE_ROUTE_GLUE_KERNEL)
_GLUE_MIN_ROWS = int(envs.TPU_MOE_ROUTE_GLUE_MIN_ROWS)
_GLUE_MAX_ROWS = int(envs.TPU_MOE_ROUTE_GLUE_MAX_ROWS)
_GLUE_FLAT_MIN_ROWS = int(envs.TPU_MOE_ROUTE_GLUE_FLAT_MIN_ROWS)
_GLUE_SMALL_MAX_ROWS = int(envs.TPU_MOE_ROUTE_GLUE_SMALL_MAX_ROWS)
_glue_logged: set = set()
# Kernel forms (the ops' ``flat`` static): rows on sublanes, the transposed
# small-T form, the token-major flat form.
_FORM_ROWS, _FORM_FLAT, _FORM_TDEC = 0, 1, 2
_FORM_NAMES = {_FORM_ROWS: "rows", _FORM_FLAT: "flat", _FORM_TDEC: "tdec"}


def _route_glue_jax(
    scores: jax.Array,
    bias: jax.Array,
    topk: int,
    renorm: int,
    scale: float,
    out_f32: int,
    flat: int,
) -> tuple[jax.Array, jax.Array]:
    from vllm_torchtpu.kernels import moe_route_glue

    _log_glue(scores.shape[0], flat, False)
    return moe_route_glue.route_glue(
        scores,
        bias,
        None,
        topk=topk,
        renorm=bool(renorm),
        scale=scale,
        out_dtype=jnp.float32 if out_f32 else jnp.bfloat16,
        form=_FORM_NAMES[flat],
    )


def _route_glue_pad_jax(
    scores: jax.Array,
    bias: jax.Array,
    padded: jax.Array,
    topk: int,
    renorm: int,
    scale: float,
    out_f32: int,
    flat: int,
) -> tuple[jax.Array, jax.Array]:
    from vllm_torchtpu.kernels import moe_route_glue

    _log_glue(scores.shape[0], flat, True)
    return moe_route_glue.route_glue(
        scores,
        bias,
        padded,
        topk=topk,
        renorm=bool(renorm),
        scale=scale,
        out_dtype=jnp.float32 if out_f32 else jnp.bfloat16,
        form=_FORM_NAMES[flat],
    )


def _log_glue(rows: int, flat: int, pad: bool) -> None:
    key = (rows, flat, pad)
    if key not in _glue_logged:
        _glue_logged.add(key)
        print(  # noqa: T201 (traced once per shape; the flag's proof line)
            f"TPU_MOE_ROUTE_GLUE_KERNEL=1: router tail in one kernel ({rows} rows,"
            f" {_FORM_NAMES[flat]} form, padding {'in' if pad else 'not in'} kernel)",
            flush=True,
        )


def _fake_route_glue(scores, bias, topk, renorm, scale, out_f32, flat):
    rows = scores.shape[0]
    return (
        torch.empty(
            (rows, topk),
            dtype=torch.float32 if out_f32 else torch.bfloat16,
            device=scores.device,
        ),
        torch.empty((rows, topk), dtype=torch.int32, device=scores.device),
    )


_glue_op = pallas.jax_op("pallas::moe_route_glue", _route_glue_jax)
_glue_op.register_fake(_fake_route_glue)
_glue_pad_op = pallas.jax_op("pallas::moe_route_glue_pad", _route_glue_pad_jax)
_glue_pad_op.register_fake(
    lambda scores, bias, padded, topk, renorm, scale, out_f32, flat: _fake_route_glue(
        scores, bias, topk, renorm, scale, out_f32, flat
    )
)


def route_glue_applies(
    rows: int, experts: int, topk: int, out_dtype: torch.dtype
) -> bool:
    """Whether TPU_MOE_ROUTE_GLUE_KERNEL takes a ``[rows, experts]`` router
    call (callers also need a score-correction bias and a TPU tensor)."""
    from vllm_torchtpu.kernels import moe_route_glue

    in_window = (
        rows >= _GLUE_MIN_ROWS and (_GLUE_MAX_ROWS <= 0 or rows <= _GLUE_MAX_ROWS)
    ) or (rows <= _GLUE_SMALL_MAX_ROWS)
    return (
        _GLUE
        and in_window
        and out_dtype in (torch.bfloat16, torch.float32)
        and moe_route_glue.supported(rows, experts, topk)
    )


def route_glue_select(
    scores: torch.Tensor,
    bias: torch.Tensor,
    padded: torch.Tensor | None,
    *,
    topk: int,
    renormalize: bool,
    scale: float,
    out_dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``(weights, ids)`` ``[T, topk]`` of the biased router in one kernel:
    ids = top-k of ``scores + bias``; weights = the scores there,
    renormalized, ``* scale``, cast to ``out_dtype`` and zero where ``padded``
    (bool ``[T]``, True = padded row; optional). Callers check
    `route_glue_applies` first."""
    from vllm_torchtpu.kernels import moe_route_glue

    rows, n = scores.shape
    if 0 < _GLUE_FLAT_MIN_ROWS <= rows and moe_route_glue.flat_supported(rows, n, topk):
        flat = _FORM_FLAT
    elif moe_route_glue.tdec_supported(rows, n, topk):
        flat = _FORM_TDEC
    else:
        flat = _FORM_ROWS
    statics = (
        topk,
        int(renormalize),
        float(scale),
        int(out_dtype == torch.float32),
        flat,
    )
    if padded is None:
        return _glue_op(scores.float(), bias.float().reshape(-1), *statics)
    return _glue_pad_op(
        scores.float(), bias.float().reshape(-1), padded.to(torch.int32), *statics
    )
