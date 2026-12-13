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
"""The prefill o_proj and the post-attention add + RMSNorm + MoE / shared
quant in one kernel (Pallas): ``prequantized_matmul_pallas`` followed by
``fused_add_rms_norm_quant_moe_shared``, bit for bit, without the o_proj
output's round trip through HBM.

Row blocks are outer: each step contracts the whole K of one ``[tm, tn]``
tile exactly as ``fp8_prequant._kernel`` does and stores it, rounded to bf16,
into one of two VMEM row blocks of the o_proj output. The norm's slice body
(``fused_add_rmsnorm._moe_quant_slice``) runs on the previous row block, one
group of slices per step: those steps compile their own copy of the matmul
with the group in the same straight-line code, so its vector work can take
issue slots the MXU stream leaves free; the other steps run the matmul alone.
The last row block's groups run after the last step. Each group's residual
rows are fetched one group ahead and its outputs leave by DMA.
"""

import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels import fused_add_rmsnorm as norm

BLOCK_ROWS = 512
BLOCK_COLS = 512
LANES = 128
# Rows' outputs in flight: a group's outputs are waited for two groups later;
# its residual slot is refilled one group after that.
OUT_SLOTS = 2
RES_SLOTS = 4


def _blocks(t: int, n: int) -> tuple[int, int]:
    tm = BLOCK_ROWS if t % BLOCK_ROWS == 0 else BLOCK_ROWS // 2
    tn = BLOCK_COLS if n % BLOCK_COLS == 0 else LANES
    return tm, tn


def _group_slices(tm: int, n: int, tn: int) -> int:
    """Norm slices per group: each step of a row block runs one group of the
    previous row block, all of them before the row block's last step (which
    waits for the last groups' copies)."""
    per_block = tm // norm.SLICE_ROWS
    return -(-per_block // max(n // tn - 1, 1))


def can_use_oproj_add_rms_norm_quant_moe_shared(
    t: int, k: int, n: int, block_cols: int | None = None
) -> bool:
    """Whether ``[t, k] x [k, n]`` (and the ``[t, n]`` norm after it) fits
    ``oproj_add_rms_norm_quant_moe_shared`` (shapes only: callable at trace
    time of a torch graph)."""
    tm, tn = _blocks(t, n)
    tn = block_cols or tn
    if t % tm or k % LANES or n % norm.GROUP_COLS or n % tn or n // tn < 2:
        return False
    gs = _group_slices(tm, n, tn)
    groups = tm // (gs * norm.SLICE_ROWS)
    return (
        tm % (gs * norm.SLICE_ROWS) == 0
        and groups >= OUT_SLOTS
        and _vmem_bytes(tm, k, n, tn, gs) <= _vmem_limit()
    )


def _vmem_limit() -> int:
    # Sized for tpu7x's 64 MiB per core; a shapes-only gate cannot ask the chip.
    return 62 * 1024 * 1024


def _vmem_bytes(tm: int, k: int, n: int, tn: int, gs: int) -> int:
    """Double-buffered x and w blocks, the f32 tile, the two bf16 o_proj row
    blocks and the group buffers."""
    rows = gs * norm.SLICE_ROWS
    return (
        2 * (tm * k + k * tn)
        + 3 * tm * tn * 4
        + 2 * tm * n * 2
        + (RES_SLOTS + OUT_SLOTS) * rows * n * 2
        + rows * n * 4
    )


def _kernel(
    x_ref,
    w_ref,
    xs_ref,
    ws_ref,
    r_hbm,
    nw_ref,
    y_hbm,
    q_hbm,
    s_hbm,
    sq_hbm,
    ss_hbm,
    ro_hbm,
    h_ref,
    r_ref,
    q_ref,
    s_ref,
    sq_ref,
    ss_ref,
    sum_ref,
    r_sems,
    o_sems,
    *,
    eps: float,
    q_max: float,
    slice_rows: int,
):
    """h_ref: [2, tm, n], the o_proj row blocks; r_ref: [RES_SLOTS, rows, n]
    residual groups (the new residual is written over them); q_ref, s_ref,
    sq_ref, ss_ref: [OUT_SLOTS, rows, ...] output groups; sum_ref:
    [group slices, slice_rows, n]. sems: [RES_SLOTS] for the residual slots,
    [OUT_SLOTS, 6] for the output slots."""
    i, j = pl.program_id(0), pl.program_id(1)
    blocks, steps = pl.num_programs(0), pl.num_programs(1)
    tm, tn = h_ref.shape[1], w_ref.shape[1]
    gs, rows = sum_ref.shape[0], r_ref.shape[1]
    per_block = tm // rows
    total = blocks * per_block

    # Group g is rows [g * rows, (g + 1) * rows) of the output.
    def h_rows(g):
        return h_ref.at[(g // per_block) % 2, pl.ds((g % per_block) * rows, rows)]

    def fetch(g):
        return pltpu.make_async_copy(
            r_hbm.at[pl.ds(g * rows, rows)],
            r_ref.at[g % RES_SLOTS],
            r_sems.at[g % RES_SLOTS],
        )

    def outs(g):
        dst_rows = pl.ds(g * rows, rows)
        o = g % OUT_SLOTS
        return [
            pltpu.make_async_copy(src, dst.at[dst_rows], o_sems.at[o, k])
            for k, (src, dst) in enumerate(
                (
                    (h_rows(g), y_hbm),
                    (r_ref.at[g % RES_SLOTS], ro_hbm),
                    (q_ref.at[o], q_hbm),
                    (s_ref.at[o], s_hbm),
                    (sq_ref.at[o], sq_hbm),
                    (ss_ref.at[o], ss_hbm),
                )
            )
        ]

    def wait_outs(g):
        for copy in outs(g):
            copy.wait()

    def before(g):
        """Waits for the outputs of the group that last used g's output slot,
        refills the residual slot that frees, and waits for g's residual."""

        @pl.when(g % per_block >= OUT_SLOTS)
        def _():
            wait_outs(g - OUT_SLOTS)

        @pl.when(g + 1 < total)
        def _():
            fetch(g + 1).start()

        fetch(g).wait()

    def norm_group(g):
        h = h_rows(g)
        res = r_ref.at[g % RES_SLOTS]
        o = g % OUT_SLOTS
        for c in range(gs):
            norm._moe_quant_slice(
                c * slice_rows,
                x_ref=h,
                r_ref=res,
                w_ref=nw_ref,
                y_ref=h,
                q32=norm._moe_q32(q_ref.at[o]),
                q_dtype=q_ref.dtype,
                s_ref=s_ref.at[o],
                ro_ref=res,
                sum_ref=sum_ref.at[c],
                sq_ref=sq_ref.at[o],
                ss_ref=ss_ref.at[o],
                eps=eps,
                q_max=q_max,
                slice_rows=slice_rows,
            )

    def after(g):
        for copy in outs(g):
            copy.start()

    def matmul_tile():
        acc = jnp.dot(x_ref[...], w_ref[...], preferred_element_type=jnp.float32)
        acc = acc * xs_ref[...]
        return acc * ws_ref[...]

    def store_h(acc):
        h_ref[i % 2, :, pl.ds(pl.multiple_of(j * tn, tn), tn)] = acc.astype(h_ref.dtype)

    @pl.when((i == 0) & (j == 0))
    def _():
        fetch(0).start()

    # The previous row block's last groups leave before this row block's
    # first column tile lands in their buffer, two row blocks on.
    @pl.when((i > 0) & (j == steps - 1))
    def _():
        for c in range(OUT_SLOTS):
            wait_outs(i * per_block - OUT_SLOTS + c)

    # Steps that run a group of the previous row block compile their own copy
    # of the matmul, with the group's norm in the same straight-line code;
    # the other steps run the matmul alone.
    busy = (i > 0) & (j < per_block)

    @pl.when(busy)
    def _():
        g = (i - 1) * per_block + j
        before(g)
        acc = matmul_tile()
        norm_group(g)
        store_h(acc)
        after(g)

    @pl.when(jnp.logical_not(busy))
    def _():
        store_h(matmul_tile())

    @pl.when((i == blocks - 1) & (j == steps - 1))
    def _():
        for c in range(per_block):
            g = i * per_block + c
            before(g)
            norm_group(g)
            after(g)
        for c in range(per_block - OUT_SLOTS, per_block):
            wait_outs(i * per_block + c)


@functools.partial(
    jax.jit,
    static_argnames=("eps", "block_cols", "interpret"),
)
def oproj_add_rms_norm_quant_moe_shared(
    x_q: jax.Array,
    x_scale: jax.Array,
    w_q: jax.Array,
    w_scale: jax.Array,
    residual: jax.Array,
    weight: jax.Array,
    *,
    eps: float,
    block_cols: int | None = None,
    interpret: bool = False,
):
    """x_q: [t, k] fp8; x_scale: [t, 1] f32; w_q: [k, n] fp8; w_scale: [n]
    f32; residual: [t, n] bf16; weight: [n] bf16.

    Returns ``fused_add_rms_norm_quant_moe_shared(h, residual, weight, eps,
    slice_rows=SLICE_ROWS)`` of ``h = prequantized_matmul_pallas(x_q, x_scale,
    w_q, w_scale, bf16)``: ``(y, x_q_moe [t, n / 128, 128], x_scale_moe [t],
    y_q [t, n], y_scale [t, 1], new_residual)``."""
    t, k = x_q.shape
    n = w_q.shape[1]
    if not can_use_oproj_add_rms_norm_quant_moe_shared(t, k, n, block_cols):
        raise ValueError(
            f"oproj_add_rms_norm_quant_moe_shared: unsupported [{t}, {k}] x [{k}, {n}]"
        )
    tm, tn = _blocks(t, n)
    tn = block_cols or tn
    gs = _group_slices(tm, n, tn)
    slice_rows = norm.SLICE_ROWS
    rows = gs * slice_rows
    q_dtype = jnp.float8_e4m3fn
    q_max = float(jnp.finfo(q_dtype).max)
    dtype = residual.dtype
    any_spec = pl.BlockSpec(memory_space=pl.ANY)
    y, x_q_moe, s, y_q, y_scale, new_res = pl.pallas_call(
        functools.partial(
            _kernel,
            eps=eps,
            q_max=q_max,
            slice_rows=slice_rows,
        ),
        grid=(t // tm, n // tn),
        in_specs=[
            pl.BlockSpec((tm, k), lambda i, j: (i, 0)),
            pl.BlockSpec((k, tn), lambda i, j: (0, j)),
            pl.BlockSpec((tm, 1), lambda i, j: (i, 0)),
            pl.BlockSpec((1, tn), lambda i, j: (0, j)),
            any_spec,
            pl.BlockSpec((1, n), lambda i, j: (0, 0)),
        ],
        out_specs=[any_spec] * 6,
        out_shape=[
            jax.ShapeDtypeStruct((t, n), dtype),
            jax.ShapeDtypeStruct((t, n // LANES, LANES), q_dtype),
            jax.ShapeDtypeStruct((t, 1), jnp.float32),
            jax.ShapeDtypeStruct((t, n), q_dtype),
            jax.ShapeDtypeStruct((t, 1), jnp.float32),
            jax.ShapeDtypeStruct((t, n), dtype),
        ],
        scratch_shapes=[
            pltpu.VMEM((2, tm, n), dtype),
            pltpu.VMEM((RES_SLOTS, rows, n), dtype),
            pltpu.VMEM((OUT_SLOTS, rows, n // LANES, LANES), q_dtype),
            pltpu.VMEM((OUT_SLOTS, rows, 1), jnp.float32),
            pltpu.VMEM((OUT_SLOTS, rows, n), q_dtype),
            pltpu.VMEM((OUT_SLOTS, rows, 1), jnp.float32),
            pltpu.VMEM((gs, slice_rows, n), jnp.float32),
            pltpu.SemaphoreType.DMA((RES_SLOTS,)),
            pltpu.SemaphoreType.DMA((OUT_SLOTS, 6)),
        ],
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary", "arbitrary"),
            vmem_limit_bytes=_vmem_limit(),
        ),
        interpret=interpret,
        name=f"fp8_oproj_add_rmsnorm_quant_moe_shared_t{t}_n{n}_k{k}",
    )(
        x_q,
        w_q,
        x_scale,
        w_scale.reshape(1, n).astype(jnp.float32),
        residual,
        weight.reshape(1, n),
    )
    return y, x_q_moe, s.reshape(-1), y_q, y_scale, new_res
