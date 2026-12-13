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
"""``TPU_PREFILL_NORM_QKVA``: the MLA input norm and ``fused_qkv_a_proj`` of a
prefill step as one Pallas call.

Unfused, ``fused_add_rms_norm_quant`` writes the new residual and the per-row
fp8 ``x_q`` and scale to HBM, then XLA's fp8 dot reads them back. Here the
grid walks row blocks one step out of phase: step ``i`` runs the add +
RMSNorm + quant of block ``i`` and the dot of block ``i - 1``, with the fp8
weight resident in VMEM (DMA'd once, under step 0's norm). ``x_q`` never
leaves VMEM, and the row blocks' HBM traffic streams under the dot.

Numerics are the unfused pair's, bit for bit: the norm is
``fused_add_rmsnorm``'s slice body, and the dot is one whole-K fp8 x fp8 MXU
dot per row block with the served epilogue ``bf16((acc * x_scale) * w_scale)``.
"""

import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels import fused_add_rmsnorm as norm

BLOCK_ROWS = 256


def supports(rows: int, hidden: int, block_rows: int = BLOCK_ROWS) -> bool:
    return (
        rows >= block_rows and rows % block_rows == 0 and hidden % norm.GROUP_COLS == 0
    )


def _kernel(
    *refs,
    eps: float,
    emit_y: bool,
    kv_cols: int,
    q_max: float,
    slice_rows: int,
    n_blocks: int,
):
    x_ref, r_ref, lnw_ref, ws_ref, w_hbm = refs[:5]
    refs = list(refs[5:])
    y_ref = refs.pop(0) if emit_y else None
    ro_ref, o_ref = refs.pop(0), refs.pop(0)
    kv_ref = refs.pop(0) if kv_cols else None
    w_v, xq_v, sc_ref, sum_ref = refs[:4]
    if not emit_y:
        y_ref = refs[4]
    w_sem = refs[-1]
    i = pl.program_id(0)
    w_copy = pltpu.make_async_copy(w_hbm, w_v, w_sem.at[0])

    @pl.when(i == 0)
    def _():
        w_copy.start()

    @pl.when(i == 1)
    def _():
        w_copy.wait()

    # Step i: the norm of block i into x_q slot i % 2, then the dot of block
    # i - 1 from the other slot.
    groups = norm._column_groups(x_ref.shape[1])
    put = i % 2

    def body(start):
        rows = pl.ds(start, slice_rows)
        y_rows = rows if emit_y else slice(None)
        var = norm._slice_mean_square(x_ref, r_ref, ro_ref, sum_ref, rows)
        inv_rms = jax.lax.rsqrt(var + eps)
        peak = None
        for cols in groups:
            y = norm._slice_norm(
                x_ref, sum_ref, lnw_ref, rows, cols, inv_rms, x_ref.dtype
            )
            y_ref[y_rows, cols] = y
            peak = norm._row_peak(peak, jnp.abs(y))
        assert peak is not None
        amax = jnp.max(peak, axis=-1, keepdims=True).astype(jnp.float32)
        scale = norm._shared_row_scale(amax, q_max)
        sc_ref[put, rows, :] = jnp.broadcast_to(scale, (slice_rows, sc_ref.shape[2]))
        for cols in groups:
            xq_v[put, rows, cols] = norm._shared_row_quant(
                y_ref[y_rows, cols], scale, q_max, xq_v.dtype
            )

    @pl.when(i < n_blocks)
    def _():
        norm._for_each_slice(x_ref.shape[0], slice_rows, body)

    @pl.when(i > 0)
    def _():
        take = 1 - put
        acc = jax.lax.dot_general(
            xq_v[take],
            w_v[...],
            (((1,), (1,)), ((), ())),
            preferred_element_type=jnp.float32,
        )
        acc = acc * sc_ref[take, :, 0:1]
        acc = acc * ws_ref[...]
        out = acc.astype(o_ref.dtype)
        o_ref[...] = out
        if kv_ref is not None:
            kv_ref[...] = out[:, out.shape[1] - kv_cols :]


@functools.partial(
    jax.jit, static_argnames=("eps", "emit_y", "kv_cols", "block_rows", "interpret")
)
def fused_norm_qkva_prefill(
    x: jax.Array,
    residual: jax.Array,
    ln_w: jax.Array,
    w_q: jax.Array,
    w_s: jax.Array,
    *,
    eps: float,
    emit_y: bool = False,
    kv_cols: int = 0,
    block_rows: int = BLOCK_ROWS,
    interpret: bool = False,
):
    """Returns ``(y | None, qkv [rows, n] bf16, new_residual, kv | None)``:
    bit for bit ``fused_add_rms_norm_quant`` followed by
    ``xla_prequantized_matmul`` on the ``[hidden, n]`` fp8 weight ``w_q`` with
    per-channel scale ``w_s``. ``kv_cols > 0`` also emits ``qkv[:, -kv_cols:]``
    as its own array, for consumers that want another HBM tiling than the q
    columns' (an XLA relayout copy of all of ``qkv`` otherwise)."""
    rows, hidden = x.shape
    n = w_q.shape[1]
    if (
        not supports(rows, hidden, block_rows)
        or w_q.shape[0] != hidden
        or not 0 <= kv_cols < n
        or (kv_cols and (n - kv_cols) % 128)
    ):
        raise ValueError(f"{x.shape=} {w_q.shape=} {block_rows=} {kv_cols=}")
    slice_rows = norm.SLICE_ROWS
    n_blocks = rows // block_rows
    q_max = float(jnp.finfo(w_q.dtype).max)

    def in_row(i):
        return (jnp.minimum(i, n_blocks - 1), 0)

    def out_row(i):
        return (jnp.maximum(i - 1, 0), 0)

    row_spec = pl.BlockSpec((block_rows, hidden), in_row)
    out_specs = [row_spec] * (2 if emit_y else 1)
    out_specs.append(pl.BlockSpec((block_rows, n), out_row))
    out_shape = [jax.ShapeDtypeStruct((rows, hidden), x.dtype)] * (2 if emit_y else 1)
    out_shape.append(jax.ShapeDtypeStruct((rows, n), jnp.bfloat16))
    if kv_cols:
        out_specs.append(pl.BlockSpec((block_rows, kv_cols), out_row))
        out_shape.append(jax.ShapeDtypeStruct((rows, kv_cols), jnp.bfloat16))
    scratch = [
        pltpu.VMEM((n, hidden), w_q.dtype),
        pltpu.VMEM((2, block_rows, hidden), w_q.dtype),
        pltpu.VMEM((2, block_rows, norm.SCALE_LANES), jnp.float32),
        pltpu.VMEM((slice_rows, hidden), jnp.float32),
    ]
    if not emit_y:
        scratch.append(pltpu.VMEM((slice_rows, hidden), x.dtype))
    scratch.append(pltpu.SemaphoreType.DMA((1,)))
    outs = pl.pallas_call(
        functools.partial(
            _kernel,
            eps=eps,
            emit_y=emit_y,
            kv_cols=kv_cols,
            q_max=q_max,
            slice_rows=slice_rows,
            n_blocks=n_blocks,
        ),
        grid=(n_blocks + 1,),
        in_specs=[
            row_spec,
            row_spec,
            pl.BlockSpec((1, hidden), lambda i: (0, 0)),
            pl.BlockSpec((1, n), lambda i: (0, 0)),
            pl.BlockSpec(memory_space=pl.ANY),
        ],
        out_specs=out_specs,
        out_shape=out_shape,
        scratch_shapes=scratch,
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary",),
            vmem_limit_bytes=60 * 1024 * 1024,
        ),
        name=f"fused_norm_qkva_prefill_y{int(emit_y)}_b{block_rows}_h{hidden}_n{n}"
        + (f"_kv{kv_cols}" if kv_cols else ""),
        interpret=interpret,
    )(
        x,
        residual,
        ln_w.reshape(1, hidden),
        w_s.reshape(1, n).astype(jnp.float32),
        w_q.T,
    )
    kv = outs[-1] if kv_cols else None
    if emit_y:
        return outs[0], outs[2], outs[1], kv
    return None, outs[1], outs[0], kv
