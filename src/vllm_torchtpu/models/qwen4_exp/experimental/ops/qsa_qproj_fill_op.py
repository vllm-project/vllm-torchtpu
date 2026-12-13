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
"""QSA prefill q_proj fill op (VLLM_TPU_QSA_PREFILL_QPROJ_FILL).

Runs the QSA walk ``q_proj`` of a ragged prefill step as row slices scheduled
inside the prefill indexer's SparseCore top-k windows.

With the no-cond prefill indexer (VLLM_TPU_QSA_PREFILL_INDEXER_NO_COND), a QSA
layer's chunked indexer pins window g -- chunk g's SparseCore top-k, from its
async update to its done -- with XLA scheduling group ``base + g`` (the layer's
static range ``config.layer_scheduling_group_base(prefix)``). Here the matmul
runs as ``chunks - 2`` row slices and slice g carries group ``base + g``, so
the scheduler emits it inside window g.

Every decision on the step's token count is made inside the JAX op from the
concrete row count JAX traces it at, never in the torch forward, avoiding extra
Dynamo guards across buckets.
"""

import jax
import jax.numpy as jnp
import torch
from jax.experimental import xla_metadata
from torch_tpu._internal import pallas

_PRECISION = {
    "medium": jax.lax.Precision.DEFAULT,
    "high": jax.lax.Precision.HIGH,
    "highest": jax.lax.Precision.HIGHEST,
}

# Row alignment of slice starts (one bf16 (8, 128)(2, 1) tile).
_ALIGN = 16

_LOGGED: set = set()
_TRACED: dict = {}


def indexer_chunk(rows: int, chunk_override: int) -> int | None:
    """``pooled_qsa.prefill_indexer_chunk(rows)`` with static chunk override."""
    if chunk_override and chunk_override % 8 == 0 and rows % chunk_override == 0:
        return chunk_override
    return 512 if rows % 512 == 0 else None


def fill_slices(rows: int, slots: int, max_query_len: int, chunk_override: int) -> int:
    """Row slices for a step of ``rows`` tokens, or 0 for no fill.

    Mirrors pooled_qsa's choice of the chunked ragged prefill indexer: the
    ragged path (``rows > slots * max_query_len``), its token chunk and
    ``rows // chunk`` chunks, of which windows ``0 .. chunks - 2`` carry groups.
    The fill takes windows ``0 .. chunks - 3`` and leaves the last grouped
    window to the last chunk's larger scoring. Fewer than 3 chunks: no fill.
    """
    if rows <= slots * max_query_len:
        return 0
    chunk = indexer_chunk(rows, chunk_override)
    if not chunk:
        return 0
    chunks = rows // chunk
    return chunks - 2 if chunks >= 3 else 0


def matmul_precision() -> str:
    """The precision torch_tpu gives F.linear's dot_general (read at build)."""
    from torch_tpu._internal.precision import precision_impl

    get = (
        getattr(precision_impl, "_get_precision", None)
        or precision_impl._get_global_precision
    )
    name = get().name
    return {"DEFAULT": "medium", "HIGH": "high", "HIGHEST": "highest"}[name]


def _log_engaged(rows: int, slices: int, group_base: int, precision: str) -> None:
    """Log once per traced shape, layer group base, and process."""
    key = (rows, slices, group_base, precision)
    if key in _LOGGED:
        return
    _LOGGED.add(key)
    from vllm_torchtpu.logger import init_logger

    init_logger(__name__).info(
        "QSA QPROJ-FILL ENGAGED: %d rows, %d slices, groups %d..%d, precision %s "
        "(VLLM_TPU_QSA_PREFILL_QPROJ_FILL)",
        rows,
        slices,
        group_base,
        group_base + slices - 1,
        precision,
    )


def qproj_fill_jax(
    hidden: jax.Array,
    weight: jax.Array,
    *,
    group_base: int,
    slots: int,
    max_query_len: int,
    chunk_override: int,
    precision: str,
) -> jax.Array:
    """``hidden @ weight.T`` as scheduled row slices when chunks >= 3."""
    rows = hidden.shape[0]
    slices = fill_slices(rows, slots, max_query_len, chunk_override)
    _TRACED[
        (
            int(rows),
            int(slots),
            int(max_query_len),
            int(chunk_override),
            int(group_base),
            str(precision),
        )
    ] = slices
    prec = _PRECISION[precision]
    dims = (((hidden.ndim - 1,), (weight.ndim - 1,)), ((), ()))
    if slices < 1:
        return jax.lax.dot_general(hidden, weight, dims, precision=(prec, prec))
    bounds = [(rows * g // slices) // _ALIGN * _ALIGN for g in range(slices)] + [rows]
    parts = []
    for g in range(slices):
        part = jax.lax.dot_general(
            hidden[bounds[g] : bounds[g + 1]], weight, dims, precision=(prec, prec)
        )
        parts.append(
            xla_metadata.set_xla_metadata(part, _scheduling_group_id=group_base + g)
        )
    _log_engaged(rows, slices, group_base, precision)
    return jnp.concatenate(parts, axis=0)


QPROJ_FILL_OP = pallas.jax_op("qwen4_exp::qsa_qproj_fill", qproj_fill_jax)


@QPROJ_FILL_OP.register_fake
def _fake_qproj_fill(
    hidden, weight, *, group_base, slots, max_query_len, chunk_override, precision
):
    del group_base, slots, max_query_len, chunk_override, precision
    return hidden.new_empty((hidden.shape[0], weight.shape[0]))


def qproj_fill(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    slots: int,
    max_query_len: int,
    *,
    group_base: int,
    chunk_override: int,
    precision: str,
) -> torch.Tensor:
    """Run ``q_proj`` through the scheduled fill custom op."""
    return QPROJ_FILL_OP(
        hidden,
        weight,
        group_base=group_base,
        slots=slots,
        max_query_len=max_query_len,
        chunk_override=chunk_override,
        precision=precision,
    )


def qproj_fill_fp8_jax(
    hidden: jax.Array,
    w_q: jax.Array,
    w_scale: jax.Array,
    *,
    group_base: int,
    slots: int,
    max_query_len: int,
    chunk_override: int,
    w8a16_max_rows: int = 0,
) -> jax.Array:
    """Scheduled FP8 ``q_proj`` fill when ``VLLM_TPU_QSA_LOAD_FP8=1``.

    Runs ``fp8_linear_jax`` per row slice inside the SparseCore top-k windows
    so ``VLLM_TPU_QSA_LOAD_FP8`` and ``VLLM_TPU_QSA_PREFILL_QPROJ_FILL``
    compose bit-identically with full W8A8/W8A16 parity.
    """
    from .fp8_linear import fp8_linear_jax

    rows = hidden.shape[0]
    slices = fill_slices(rows, slots, max_query_len, chunk_override)
    _TRACED[
        (
            int(rows),
            int(slots),
            int(max_query_len),
            int(chunk_override),
            int(group_base),
            "fp8",
        )
    ] = slices
    if slices < 1:
        return fp8_linear_jax(hidden, w_q, w_scale, w8a16_max_rows)
    # Match full-batch W8A8 vs W8A16 selection so sliced output is bit-identical.
    slice_w8a16 = w8a16_max_rows if rows <= w8a16_max_rows else 0
    bounds = [(rows * g // slices) // _ALIGN * _ALIGN for g in range(slices)] + [rows]
    parts = []
    for g in range(slices):
        part = fp8_linear_jax(
            hidden[bounds[g] : bounds[g + 1]], w_q, w_scale, slice_w8a16
        )
        parts.append(
            xla_metadata.set_xla_metadata(part, _scheduling_group_id=group_base + g)
        )
    _log_engaged(rows, slices, group_base, "fp8")
    return jnp.concatenate(parts, axis=0)


QPROJ_FILL_FP8_OP = pallas.jax_op("qwen4_exp::qsa_qproj_fill_fp8", qproj_fill_fp8_jax)


@QPROJ_FILL_FP8_OP.register_fake
def _fake_qproj_fill_fp8(
    hidden,
    w_q,
    w_scale,
    *,
    group_base,
    slots,
    max_query_len,
    chunk_override,
    w8a16_max_rows=0,
):
    del w_scale, group_base, slots, max_query_len, chunk_override, w8a16_max_rows
    return hidden.new_empty((hidden.shape[0], w_q.shape[1]))


def qproj_fill_fp8(
    hidden: torch.Tensor,
    w_q: torch.Tensor,
    w_scale: torch.Tensor,
    slots: int,
    max_query_len: int,
    *,
    group_base: int,
    chunk_override: int,
    w8a16_max_rows: int = 0,
) -> torch.Tensor:
    """Run FP8 ``q_proj`` through the scheduled fill custom op."""
    return QPROJ_FILL_FP8_OP(
        hidden,
        w_q,
        w_scale,
        group_base=group_base,
        slots=slots,
        max_query_len=max_query_len,
        chunk_override=chunk_override,
        w8a16_max_rows=w8a16_max_rows,
    )


def qproj_fill_fp8_dual_jax(
    hidden: jax.Array,
    w_q: jax.Array,
    w_scale: jax.Array,
    w_q_lo: jax.Array,
    w_scale_lo: jax.Array,
    *,
    group_base: int,
    slots: int,
    max_query_len: int,
    chunk_override: int,
    w8a16_max_rows: int = 0,
) -> jax.Array:
    """Scheduled dual-FP8 ``q_proj`` fill for high-precision prefill mode."""
    from .fp8_linear import fp8_linear_dual_jax

    rows = hidden.shape[0]
    slices = fill_slices(rows, slots, max_query_len, chunk_override)
    _TRACED[
        (
            int(rows),
            int(slots),
            int(max_query_len),
            int(chunk_override),
            int(group_base),
            "fp8_dual",
        )
    ] = slices
    if slices < 1:
        return fp8_linear_dual_jax(
            hidden, w_q, w_scale, w_q_lo, w_scale_lo, w8a16_max_rows
        )
    slice_w8a16 = w8a16_max_rows if rows <= w8a16_max_rows else 0
    bounds = [(rows * g // slices) // _ALIGN * _ALIGN for g in range(slices)] + [rows]
    parts = []
    for g in range(slices):
        part = fp8_linear_dual_jax(
            hidden[bounds[g] : bounds[g + 1]],
            w_q,
            w_scale,
            w_q_lo,
            w_scale_lo,
            slice_w8a16,
        )
        parts.append(
            xla_metadata.set_xla_metadata(part, _scheduling_group_id=group_base + g)
        )
    _log_engaged(rows, slices, group_base, "fp8_dual")
    return jnp.concatenate(parts, axis=0)


QPROJ_FILL_FP8_DUAL_OP = pallas.jax_op(
    "qwen4_exp::qsa_qproj_fill_fp8_dual", qproj_fill_fp8_dual_jax
)


@QPROJ_FILL_FP8_DUAL_OP.register_fake
def _fake_qproj_fill_fp8_dual(
    hidden,
    w_q,
    w_scale,
    w_q_lo,
    w_scale_lo,
    *,
    group_base,
    slots,
    max_query_len,
    chunk_override,
    w8a16_max_rows=0,
):
    del (
        w_scale,
        w_q_lo,
        w_scale_lo,
        group_base,
        slots,
        max_query_len,
        chunk_override,
        w8a16_max_rows,
    )
    return hidden.new_empty((hidden.shape[0], w_q.shape[1]))


def qproj_fill_fp8_dual(
    hidden: torch.Tensor,
    w_q: torch.Tensor,
    w_scale: torch.Tensor,
    w_q_lo: torch.Tensor,
    w_scale_lo: torch.Tensor,
    slots: int,
    max_query_len: int,
    *,
    group_base: int,
    chunk_override: int,
    w8a16_max_rows: int = 0,
) -> torch.Tensor:
    """Run dual-FP8 ``q_proj`` through the scheduled fill custom op."""
    return QPROJ_FILL_FP8_DUAL_OP(
        hidden,
        w_q,
        w_scale,
        w_q_lo,
        w_scale_lo,
        group_base=group_base,
        slots=slots,
        max_query_len=max_query_len,
        chunk_override=chunk_override,
        w8a16_max_rows=w8a16_max_rows,
    )
