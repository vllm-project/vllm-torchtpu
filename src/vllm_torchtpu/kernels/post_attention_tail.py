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
"""A replicated-token decode layer's post-attention tail as the epilogue of its
staged all-reduce.

After its mixer a Qwen3.5-MoE decode layer all-reduces the out projection's
partial rows, adds the residual and RMS-normalizes (Gemma style: weight + 1),
then computes the router's logits and the shared expert's gate sigmoid(x @
w_sg) from the normalized rows: a handful of small XLA ops, and a router dot
that streams its weight from HBM. The all-reduce kernel moves VMEM blocks over
ICI only, so its core's HBM is idle for its whole exchange; here the kernel
DMAs the router and shared-gate weights into VMEM at entry and, once the sum
is in, computes the tail from VMEM.

The arithmetic is upstream's: the residual add rounds to bf16 and the norm runs
in f32 on the rounded sum (layers/adapter/ir_ops.fused_add_rms_norm, the `tpu`
provider; an `ir_op_priority` override does not reach this kernel); the dots
accumulate in f32 and round to bf16 once. The norm's sum of squares, the
router and shared-gate dots and the sigmoid sum or round in another order
than the XLA ops they replace, so the outputs match those to within rounding,
not bit for bit.
"""

import functools
from collections.abc import Sequence

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.collectives import staged_tp32

# Rows (one bf16 sublane tile) and columns the norm handles per pass.
_STRIP = 16
_NORM_COLS = 1024
# The contraction chunk of the router and shared-gate dots.
_K_CHUNK = 1024
_LANES = 128
# The weights stream on their own DMA queue, as kernels/fused_moe/v2's do, so
# the exchange's copies do not wait behind them.
_WEIGHT_DMA_PRIORITY = 1
# The plain staged all-reduce's limit (of tpu7x's 64 MiB per TensorCore).
VMEM_LIMIT_BYTES = 48 << 20
# Headroom under the limit for Mosaic's own scratch.
_VMEM_SLACK_BYTES = 4 << 20


def _padded(rows: int, cols: int, itemsize: int) -> int:
    sublanes = 8 * max(1, 4 // itemsize)
    return -(-rows // sublanes) * sublanes * -(-cols // _LANES) * _LANES * itemsize


def vmem_bytes(rows: int, hidden: int, experts: int) -> int:
    """VMEM bytes of `all_reduce_tail` at these shapes: the sum and the
    exchange's slots, the outputs' staging and the weights."""
    return (
        _padded(rows, hidden, 2)  # the sum
        + staged_tp32.all_reduce_slot_bytes((rows, hidden), jnp.bfloat16)
        + _padded(rows, hidden, 2)  # the residual, then residual + sum
        + _padded(rows, hidden, 2)  # normalized rows
        + _padded(rows, experts, 2)  # logits
        + _padded(rows, _LANES, 2)  # shared gate
        + _padded(hidden, experts, 2)  # router weight
        + _padded(1, hidden, 2)  # shared gate weight
    )


def fits(rows: int, hidden: int, experts: int) -> bool:
    """Whether `all_reduce_tail` takes these shapes: a partial
    `staged_tp32.all_reduce` takes, row strips, contraction chunks, lane-dense
    logits, and the VMEM in `vmem_bytes`. Plain integer arithmetic."""
    return (
        staged_tp32.all_reduce_fits((rows, hidden), jnp.bfloat16)
        and rows % _STRIP == 0
        and hidden % _NORM_COLS == 0
        and hidden % _K_CHUNK == 0
        and experts % _LANES == 0
        and vmem_bytes(rows, hidden, experts) <= VMEM_LIMIT_BYTES - _VMEM_SLACK_BYTES
    )


def _residual_norm(summed, res_out, normed, weight, eps: float, strips=None):
    """summed + res_out (the residual) rounded to bf16 into res_out, and its
    RMS norm times (weight + 1) into normed; summed is only read. With
    `strips` (a traced count), only the first that many row strips: the
    others' sums are zero, so res_out keeps their residual and normed gets
    zeros (padding tokens: the MoE then adds zero to their residual, which
    stays bounded across layers)."""
    rows, hidden = res_out.shape

    def strip(i, carry):
        r = pl.ds(pl.multiple_of(i * _STRIP, _STRIP), _STRIP)
        ss = jnp.zeros((_STRIP, 1), jnp.float32)
        for c0 in range(0, hidden, _NORM_COLS):
            c = pl.ds(c0, _NORM_COLS)
            new = (
                summed[r, c].astype(jnp.float32) + res_out[r, c].astype(jnp.float32)
            ).astype(res_out.dtype)
            res_out[r, c] = new
            new = new.astype(jnp.float32)
            ss += jnp.sum(new * new, axis=1, keepdims=True)
        inv = jax.lax.rsqrt(ss / hidden + eps)
        for c0 in range(0, hidden, _NORM_COLS):
            c = pl.ds(c0, _NORM_COLS)
            w = weight[c].reshape(1, _NORM_COLS).astype(jnp.float32) + 1.0
            normed[r, c] = (res_out[r, c].astype(jnp.float32) * inv * w).astype(
                normed.dtype
            )
        return carry

    if strips is None:
        jax.lax.fori_loop(0, rows // _STRIP, strip, 0)
        return
    jax.lax.fori_loop(0, strips, strip, 0)

    def keep(i, carry):
        r = pl.ds(pl.multiple_of(i * _STRIP, _STRIP), _STRIP)
        for c0 in range(0, hidden, _NORM_COLS):
            c = pl.ds(c0, _NORM_COLS)
            normed[r, c] = jnp.zeros((_STRIP, _NORM_COLS), normed.dtype)
        return carry

    jax.lax.fori_loop(strips, rows // _STRIP, keep, 0)


def _dot(x, w, n: int):
    """x [rows, hidden] (a ref) @ w(k) [k chunk, n], accumulated in f32 a
    contraction chunk at a time."""
    rows, hidden = x.shape
    acc = jnp.zeros((rows, n), jnp.float32)
    for k0 in range(0, hidden, _K_CHUNK):
        k = pl.ds(k0, _K_CHUNK)
        acc += jnp.dot(x[:, k], w(k), preferred_element_type=jnp.float32)
    return acc


def _shared_gate(x, w):
    """sigmoid(x @ w) [rows, 1] bf16 for x [rows, hidden] and the weight as a
    row w [1, hidden] (refs): the products summed in f32 across lanes."""
    rows, hidden = x.shape
    acc = jnp.zeros((rows, 1), jnp.float32)
    for k0 in range(0, hidden, _K_CHUNK):
        k = pl.ds(k0, _K_CHUNK)
        prod = x[:, k].astype(jnp.float32) * w[:, k].astype(jnp.float32)
        acc += jnp.sum(prod, axis=1, keepdims=True)
    logit = acc.astype(jnp.bfloat16).astype(jnp.float32)
    return (1.0 / (1.0 + jnp.exp(-logit))).astype(jnp.bfloat16)


def _program(
    eps,
    residual,
    weight,
    gate_w_hbm,
    sg_w_hbm,
    gate_w,
    sg_w,
    res,
    normed,
    logits,
    gate,
    sems,
    res_hbm,
    normed_hbm,
    logits_hbm,
    gate_hbm,
    summed,
):
    copies = [
        # The residual, which the sum is then added to in place.
        pltpu.make_async_copy(residual, res, sems.at[0]),
        pltpu.make_async_copy(sg_w_hbm, sg_w, sems.at[1]),
        pltpu.make_async_copy(gate_w_hbm, gate_w, sems.at[2]),
    ]
    copies[0].start()
    for copy in copies[1:]:
        copy.start(priority=_WEIGHT_DMA_PRIORITY)
    # Rows in the lanes that hold valid rows (`staged_tp32.Epilogue`): the
    # others carry padding tokens.
    live = yield
    # Each output goes to HBM as soon as it is final, under the work after it.
    outs = [
        pltpu.make_async_copy(src, dst, sems.at[3 + i])
        for i, (src, dst) in enumerate(
            (
                (res, res_hbm),
                (normed, normed_hbm),
                (gate, gate_hbm),
                (logits, logits_hbm),
            )
        )
    ]
    copies[0].wait()
    _residual_norm(
        summed, res, normed, weight, eps, None if live is None else live // _STRIP
    )
    outs[0].start()
    outs[1].start()
    copies[1].wait()
    gate[...] = jnp.broadcast_to(_shared_gate(normed, sg_w), gate.shape)
    outs[2].start()
    copies[2].wait()
    logits[...] = _dot(normed, lambda k: gate_w[k, :], logits.shape[1]).astype(
        logits.dtype
    )
    outs[3].start()
    for copy in outs:
        copy.wait()


def all_reduce_tail(
    x: jax.Array,
    row: jax.Array,
    residual: jax.Array,
    norm_weight: jax.Array,
    gate_weight: jax.Array,
    shared_gate_weight: jax.Array,
    *,
    eps: float,
    valid_rows: jax.Array | None = None,
) -> Sequence[jax.Array]:
    """The post-attention tail of a decode layer on this rank's partial x
    [rows, hidden] bf16 (`staged_tp32.all_reduce`'s operand; row: its layout
    row): (residual + sum, its RMS norm times (norm_weight + 1), router logits
    [rows, experts], sigmoid(norm @ shared_gate_weight) on every lane of
    [rows, 128]), all bf16. residual [rows, hidden] bf16; norm_weight
    [hidden]; gate_weight [hidden, experts] bf16; shared_gate_weight
    [1, hidden] bf16 (the [hidden, 1] weight as a row). Shapes must pass
    `fits`. Call inside shard_map over the mesh axis. valid_rows: the step's
    token count (`staged_tp32.all_reduce`'s); rows outside the lanes that
    hold its tokens add a zero sum to the residual, and their normalized
    rows are zero (their logits and gate those of zero rows)."""
    rows, hidden = x.shape
    experts = gate_weight.shape[1]
    vmem = pl.BlockSpec(memory_space=pltpu.VMEM)
    hbm = pl.BlockSpec(memory_space=pl.ANY)
    bf16 = jnp.bfloat16
    out_shapes = ((rows, hidden), (rows, hidden), (rows, experts), (rows, _LANES))
    epilogue = staged_tp32.Epilogue(
        operands=(
            pltpu.with_memory_space_constraint(residual, pltpu.HBM),
            norm_weight,
            gate_weight,
            shared_gate_weight,
        ),
        in_specs=(hbm, vmem, hbm, hbm),
        scratch_shapes=(
            pltpu.VMEM((hidden, experts), bf16),
            pltpu.VMEM((1, hidden), bf16),
            pltpu.VMEM((rows, hidden), bf16),  # residual (+ sum)
            pltpu.VMEM((rows, hidden), bf16),  # normalized rows
            pltpu.VMEM((rows, experts), bf16),  # logits
            pltpu.VMEM((rows, _LANES), bf16),  # shared gate
            pltpu.SemaphoreType.DMA((7,)),
        ),
        # In HBM, written by the kernel's own DMAs: XLA copies VMEM outputs
        # out after the kernel, serially (and places unconstrained ones in
        # VMEM).
        out_shapes=tuple(pltpu.HBM(s, bf16) for s in out_shapes),
        out_specs=(hbm,) * len(out_shapes),
        program=functools.partial(_program, eps),
        vmem_limit_bytes=VMEM_LIMIT_BYTES,
        reads_sum_only=True,
    )
    return staged_tp32.all_reduce(
        x,
        row,
        epilogue=epilogue,
        name=f"staged_all_reduce_tail-r_{rows}-h_{hidden}",
        valid_rows=valid_rows,
    )
