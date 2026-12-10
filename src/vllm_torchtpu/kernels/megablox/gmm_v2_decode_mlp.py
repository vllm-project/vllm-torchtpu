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
"""Decode-sized MoE expert MLP (gate/up, activation, down) in one Pallas call.

For block-32 MXFP4 experts with paired scales (see gmm_v2.PAIRED_SCALE_SHIFT).
At decode each local expert holds a few rows, so the two gmm_v2 calls of an
expert MLP are bound by streaming expert weights, and each call pays its own
launch and exposes its first expert's weight DMA. Here every non-empty
expert's gate/up and down weights stream through double-buffered VMEM slots
in one kernel: the next expert's weights load while this one computes, the
first expert's gate/up weights arrive in column parts so its matmuls start
before the whole tile lands, and the intermediate activations never leave
VMEM. Each expert's arithmetic is gmm_v2's: the same dequantization, MXU
column chunks, fp8/bf16 push split, activation and roundings.
"""

import dataclasses
import functools

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.megablox.gmm_v2 import (
    PAIRED_SCALE_PUSH_DTYPE,
    PAIRED_SCALE_SHIFT,
    apply_act_fn,
    push_chunk_in_fp8,
)

_QUANT_BLOCK = 32
# The first expert's gate/up weights arrive in this many column parts.
_UP_PARTS = 4


@dataclasses.dataclass(frozen=True)
class DecodeMlpConfigs:
    size_m: int  # lhs rows
    size_k: int  # hidden
    size_inter: int  # expert intermediate
    size_n: int  # output columns
    num_groups: int  # local experts
    up_parts: int  # gate/up column parts per expert
    sublane: int  # lhs rows per sublane tile; row windows start on a multiple
    buckets: tuple[int, ...]  # row windows, ascending
    fuse_act: str
    out_dtype: jnp.dtype

    @property
    def part_inter(self) -> int:
        return self.size_inter // self.up_parts

    @property
    def padded_m(self) -> int:
        """Rows of the VMEM lhs/out copies: one window past the last row."""
        return pl.cdiv(self.size_m, self.sublane) * self.sublane + self.buckets[-1]


def _paired_scale_rows(s_ref, block: int, cols: pl.Slice) -> jax.Array:
    """One block's paired scale words, broadcast over a bf16 weight block."""
    words = pltpu.get_tpu_info().num_sublanes
    row = s_ref[pl.ds(block, 1), cols]
    scale = pltpu.bitcast(jnp.broadcast_to(row, (words, row.shape[1])), jnp.bfloat16)
    return jnp.concatenate([scale] * (_QUANT_BLOCK // (2 * words)), axis=0)


def _dequant_matmul(lhs, w_refs, s_refs, col_starts, chunk_ids):
    """gmm_v2's dequantize-before-matmul for one MXU column chunk per id.

    Chunk j concatenates [col_starts[j], +lanes) of every (w_ref, s_ref) pair
    along lanes (gate and up for the fused activation), dequantizes it with
    the paired scales, pushes it as fp8 or bf16 as gmm_v2 does for chunk
    chunk_ids[j], and returns the f32 products concatenated along lanes.
    """
    tpu_info = pltpu.get_tpu_info()
    lanes = tpu_info.mxu_column_size // len(w_refs)
    size_k = w_refs[0].shape[0]
    num_blocks = size_k // _QUANT_BLOCK
    push_fp8 = tpu_info.is_matmul_supported(lhs.dtype, PAIRED_SCALE_PUSH_DTYPE)
    outs = []
    for start, chunk_id in zip(col_starts, chunk_ids):
        cols = pl.ds(start, lanes)
        weight = jnp.concatenate([w[:, cols] for w in w_refs], axis=1)
        scale = jnp.stack(
            [
                jnp.concatenate([_paired_scale_rows(s, b, cols) for s in s_refs], 1)
                for b in range(num_blocks)
            ]
        )
        rhs = weight.astype(lhs.dtype).reshape(scale.shape) * scale
        rhs = rhs.reshape(size_k, -1)
        if push_fp8 and push_chunk_in_fp8(chunk_id):
            rhs = rhs.astype(PAIRED_SCALE_PUSH_DTYPE)
        acc = jnp.zeros((lhs.shape[0], rhs.shape[1]), jnp.float32)
        acc += jnp.matmul(lhs, rhs, preferred_element_type=jnp.float32)
        outs.append(acc)
    return jnp.concatenate(outs, axis=1)


def _kernel(
    group_sizes_ref,  # SMEM int32[num_lhs_groups]
    group_offset_ref,  # SMEM int32[1]
    lhs_hbm,  # [size_m, size_k]
    w1_hbm,  # [num_groups, size_k, 2 * size_inter]: gate | up
    w1_scale_hbm,  # int32 [num_groups, size_k // 32, 1, 2 * size_inter]
    w2_hbm,  # [num_groups, size_inter, size_n]
    w2_scale_hbm,  # int32 [num_groups, size_inter // 32, 1, size_n]
    out_hbm,  # [size_m, size_n]
    lhs_vmem,
    out_vmem,
    w1_vmem,  # [2, size_k, 2 * size_inter]
    w1_scale_vmem,
    w2_vmem,  # [2, size_inter, size_n]
    w2_scale_vmem,
    w1_sems,  # DMA [2, up_parts]
    w2_sems,  # DMA [2]
    io_sem,  # DMA [1]
    groups_smem,  # int32 [num_groups]: non-empty local expert ids, in row order
    rows_smem,  # int32 [num_groups + 1]: their first rows, then the last end
    *,
    cfg: DecodeMlpConfigs,
):
    inter = cfg.size_inter
    part = cfg.part_inter

    def w1_copies(slot, group, p):
        copies = []
        for half in range(2):  # gate, up
            cols = pl.ds(half * inter + p * part, part)
            copies.append(
                pltpu.make_async_copy(
                    w1_hbm.at[group, :, cols],
                    w1_vmem.at[slot, :, cols],
                    w1_sems.at[slot, p],
                )
            )
            copies.append(
                pltpu.make_async_copy(
                    w1_scale_hbm.at[group, :, 0, cols],
                    w1_scale_vmem.at[slot, :, cols],
                    w1_sems.at[slot, p],
                )
            )
        return copies

    def w2_copies(slot, group):
        return [
            pltpu.make_async_copy(w2_hbm.at[group], w2_vmem.at[slot], w2_sems.at[slot]),
            pltpu.make_async_copy(
                w2_scale_hbm.at[group, :, 0], w2_scale_vmem.at[slot], w2_sems.at[slot]
            ),
        ]

    def start_expert(slot, group):
        for p in range(cfg.up_parts):
            for c in w1_copies(slot, group, p):
                c.start()
        for c in w2_copies(slot, group):
            c.start()

    lhs_copy = pltpu.make_async_copy(
        lhs_hbm, lhs_vmem.at[pl.ds(0, cfg.size_m)], io_sem.at[0]
    )
    lhs_copy.start()

    # List the non-empty local experts and their rows; the first one's weights
    # start loading as soon as it is found. Rows of every lhs group count, as
    # gmm_v2's fill_metadata counts them.
    group_offset = group_offset_ref[0]

    def scan(lhs_group, carry):
        num_groups, row = carry
        size = group_sizes_ref[lhs_group]
        group = lhs_group - group_offset
        keep = jnp.logical_and(size > 0, group >= 0)

        @pl.when(keep)
        def _():
            groups_smem[num_groups] = group
            rows_smem[num_groups] = row

            @pl.when(num_groups == 0)
            def _():
                start_expert(0, group)

        return num_groups + keep.astype(jnp.int32), row + size

    num_groups, _ = lax.fori_loop(
        0, group_offset + cfg.num_groups, scan, (jnp.int32(0), jnp.int32(0))
    )

    @pl.when(num_groups > 0)
    def _():
        last = num_groups - 1
        rows_smem[num_groups] = (
            rows_smem[last] + group_sizes_ref[groups_smem[last] + group_offset]
        )

    lhs_copy.wait()

    def expert(i, _):
        slot = i % 2
        m_start = rows_smem[i]
        m_end = rows_smem[i + 1]

        @pl.when(i + 1 < num_groups)
        def _():
            start_expert(1 - slot, groups_smem[i + 1])

        def mlp_window(start, bucket, first):
            """The expert's rows in [start, start + bucket); its weights are
            waited for in the first window."""
            lhs = lhs_vmem[pl.ds(start, bucket)]
            lanes = pltpu.get_tpu_info().mxu_column_size // 2
            w = w1_vmem.at[slot]
            s = w1_scale_vmem.at[slot]
            parts = []
            for p in range(cfg.up_parts):

                @pl.when(first)
                def _(p=p):
                    for c in w1_copies(slot, 0, p):
                        c.wait()

                starts = list(range(p * part, (p + 1) * part, lanes))
                acc = _dequant_matmul(
                    lhs,
                    (w.at[:, pl.ds(0, inter)], w.at[:, pl.ds(inter, inter)]),
                    (s.at[:, pl.ds(0, inter)], s.at[:, pl.ds(inter, inter)]),
                    starts,
                    [c // lanes for c in starts],
                )
                acc = acc * (2.0**-PAIRED_SCALE_SHIFT)
                parts.append(apply_act_fn(acc, cfg.fuse_act).astype(lhs.dtype))
            hidden = jnp.concatenate(parts, axis=1)

            @pl.when(first)
            def _():
                for c in w2_copies(slot, 0):
                    c.wait()

            mxu = pltpu.get_tpu_info().mxu_column_size
            starts = list(range(0, cfg.size_n, mxu))
            acc = _dequant_matmul(
                hidden,
                (w2_vmem.at[slot],),
                (w2_scale_vmem.at[slot],),
                starts,
                [c // mxu for c in starts],
            )
            out = (acc * (2.0**-PAIRED_SCALE_SHIFT)).astype(cfg.out_dtype)
            rows = start + lax.broadcasted_iota(jnp.int32, out.shape, 0)
            mine = jnp.logical_and(m_start <= rows, rows < m_end)
            window = pl.ds(start, bucket)
            out_vmem[window] = jnp.where(mine, out, out_vmem[window])

        # Row windows from the sublane block holding m_start, each run at the
        # smallest bucket that holds its rows.
        sublane = cfg.sublane
        first_row = m_start - m_start % sublane
        num_windows = pl.cdiv(m_end - first_row, cfg.buckets[-1])

        def window(w, _):
            start = pl.multiple_of(first_row + w * cfg.buckets[-1], sublane)
            rows = m_end - start
            branches = [
                functools.partial(mlp_window, start, b, w == 0) for b in cfg.buckets
            ]
            idx = sum((rows > b).astype(jnp.int32) for b in cfg.buckets[:-1])
            lax.switch(idx, branches)

        lax.fori_loop(0, num_windows, window, None)

    lax.fori_loop(0, num_groups, expert, None)

    @pl.when(num_groups > 0)
    def _():
        out_copy = pltpu.make_async_copy(
            out_vmem.at[pl.ds(0, cfg.size_m)], out_hbm, io_sem.at[0]
        )
        # The last op of the kernel: nothing is left to overlap with the copy.
        out_copy.start()
        out_copy.wait()


def decode_mlp_supported(
    lhs: jax.Array,
    w1: jax.Array,
    w1_scale: jax.Array | None,
    w2: jax.Array,
    w2_scale: jax.Array | None,
    vmem_limit_bytes: int | None = None,
) -> bool:
    """Whether gmm_v2_decode_mlp serves these operands within the VMEM limit."""
    if not (
        w1.dtype == w2.dtype == jnp.float4_e2m1fn
        and w1_scale is not None
        and w2_scale is not None
        and w1_scale.dtype == w2_scale.dtype == jnp.int32
        and lhs.dtype == jnp.bfloat16
        and w1.ndim == w2.ndim == 3
    ):
        return False
    num_groups, size_k, size_up = w1.shape
    size_inter, size_n = w2.shape[1:]
    tpu_info = pltpu.get_tpu_info()
    mxu = tpu_info.mxu_column_size
    if not (
        # A gate/up chunk is [gate lanes | up lanes], which apply_act_fn
        # deinterleaves at num_lanes.
        mxu == 2 * tpu_info.num_lanes
        # Each gate/up column part holds whole chunks.
        and size_inter % (_UP_PARTS * tpu_info.num_lanes) == 0
    ):
        return False
    if not (
        lhs.shape[1] == size_k
        and size_up == 2 * size_inter
        and w2.shape[0] == num_groups
        and w1_scale.shape == (num_groups, size_k // _QUANT_BLOCK, 1, size_up)
        and w2_scale.shape == (num_groups, size_inter // _QUANT_BLOCK, 1, size_n)
        and size_k % _QUANT_BLOCK == 0
        and size_inter % mxu == 0
        and size_n % mxu == 0
    ):
        return False
    if vmem_limit_bytes is None:
        vmem_limit_bytes = _default_vmem_limit_bytes()
    return _vmem_bytes(lhs.shape[0], size_k, size_inter, size_n) <= vmem_limit_bytes


def _default_vmem_limit_bytes() -> int:
    return int(pltpu.get_tpu_info().vmem_capacity_bytes * 0.95)


# Dequantized bf16 [size_k, MXU columns] chunks the compiled kernel keeps live,
# fitted to one compile: tpu7x, MiMo-V2.6 expert shapes (hidden 4096,
# intermediate 2048, 32 local experts), 58.5 MiB scoped at m=256 against
# 35.1 MiB of scratch. Unchecked on other shapes and chips.
_LIVE_DEQUANT_CHUNKS = 12


def _vmem_bytes(size_m: int, size_k: int, size_inter: int, size_n: int) -> int:
    """Two slots of fp4 weights with int32 scales, the lhs/out copies and the
    dequantized chunks in flight."""
    padded_m = size_m + 64
    w1 = size_k * 2 * size_inter * (1 / 2 + 4 / _QUANT_BLOCK)
    w2 = size_inter * size_n * (1 / 2 + 4 / _QUANT_BLOCK)
    mxu = pltpu.get_tpu_info().mxu_column_size
    chunks = _LIVE_DEQUANT_CHUNKS * max(size_k, size_inter) * mxu * 2
    return int(2 * (w1 + w2) + 2 * padded_m * (size_k + size_n) + chunks)


@functools.partial(
    jax.jit, static_argnames=["fuse_act", "up_parts", "buckets", "vmem_limit_bytes"]
)
def gmm_v2_decode_mlp(
    lhs: jax.Array,  # [size_m, size_k] bf16, rows grouped by expert
    w1: jax.Array,  # [num_groups, size_k, 2 * size_inter] float4_e2m1fn
    w1_scale: jax.Array,  # paired int32 [num_groups, size_k // 32, 1, 2 * size_inter]
    w2: jax.Array,  # [num_groups, size_inter, size_n] float4_e2m1fn
    w2_scale: jax.Array,  # paired int32 [num_groups, size_inter // 32, 1, size_n]
    group_sizes: jax.Array,  # int32[num_lhs_groups]
    group_offset: jax.Array | None = None,  # int32[1]
    *,
    fuse_act: str,
    up_parts: int = _UP_PARTS,
    buckets: tuple[int, ...] | None = None,
    vmem_limit_bytes: int | None = None,
) -> jax.Array:
    """down(act(gate_up(lhs))) per expert group, as gmm_v2's two calls give.

    Rows past the groups' rows are left unwritten, as gmm_v2 leaves them with
    zero_initialize=False.
    """
    size_m, size_k = lhs.shape
    num_groups, size_inter, size_n = w2.shape
    if group_offset is None:
        group_offset = jnp.zeros((1,), jnp.int32)
    if vmem_limit_bytes is None:
        vmem_limit_bytes = _default_vmem_limit_bytes()
    sublane = pltpu.get_tpu_info().get_sublane_tiling(lhs.dtype)
    cfg = DecodeMlpConfigs(
        size_m=size_m,
        size_k=size_k,
        size_inter=size_inter,
        size_n=size_n,
        num_groups=num_groups,
        up_parts=up_parts,
        sublane=sublane,
        buckets=buckets or (sublane, 2 * sublane),
        fuse_act=fuse_act,
        out_dtype=lhs.dtype,
    )
    hbm = pl.BlockSpec(memory_space=pltpu.HBM)
    return pl.pallas_call(
        functools.partial(_kernel, cfg=cfg),
        out_shape=jax.ShapeDtypeStruct((size_m, size_n), lhs.dtype),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=2,
            in_specs=[hbm] * 5,
            out_specs=hbm,
            scratch_shapes=[
                pltpu.VMEM((cfg.padded_m, size_k), lhs.dtype),
                pltpu.VMEM((cfg.padded_m, size_n), lhs.dtype),
                pltpu.VMEM((2, *w1.shape[1:]), w1.dtype),
                # [blocks, N]: VMEM would pad the size-1 sublane dim 8x.
                pltpu.VMEM((2, size_k // _QUANT_BLOCK, 2 * size_inter), jnp.int32),
                pltpu.VMEM((2, *w2.shape[1:]), w2.dtype),
                pltpu.VMEM((2, size_inter // _QUANT_BLOCK, size_n), jnp.int32),
                pltpu.SemaphoreType.DMA((2, up_parts)),
                pltpu.SemaphoreType.DMA((2,)),
                pltpu.SemaphoreType.DMA((1,)),
                pltpu.SMEM((num_groups,), jnp.int32),
                pltpu.SMEM((num_groups + 1,), jnp.int32),
            ],
        ),
        compiler_params=pltpu.CompilerParams(
            vmem_limit_bytes=vmem_limit_bytes, disable_bounds_checks=True
        ),
        name=(
            f"gmm_v2_decode_mlp-g_{num_groups}-m_{size_m}-k_{size_k}"
            f"-i_{size_inter}-n_{size_n}-act_{fuse_act}"
        ),
    )(group_sizes, group_offset, lhs, w1, w1_scale, w2, w2_scale)
