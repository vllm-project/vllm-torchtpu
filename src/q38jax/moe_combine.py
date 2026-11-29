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
"""MoE combine with the arrival buffer resident in VMEM (Pallas).

The arrival buffer (dense u32 wire rows, 5 x 128 u32 = 2560 fp8 per row, ~27 MB at
t_local 1024) is copied into VMEM by a few large DMAs, then each token's topk rows are
read with vector loads at dynamic sublane offsets. The row-DMA combine paid one DMA
descriptor per (token, k) row (10240 at t_local 1024), which bound it at ~4 ns per row.
"""

from __future__ import annotations

import dataclasses
import functools

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from q38jax.baseline_kernels.moe import host

LANES = 128
TB = 64  # tokens per output step
GROUP = 16  # tokens per output store (bf16 sublane tile)
CHUNK = 16  # tokens per unrolled reduction body
PARITIES = 2
IN_DMAS = 2  # bulk arrival copies; 2 beat 1 / 8 / 32 by 0.4 / 3 / 4 us

SHARED_ROWS = LANES  # tokens per shared-expert dot: one lane row of the gate


@dataclasses.dataclass(frozen=True)
class SharedTail:
    """The shared expert's last matmul, folded into the combine: out = bf16(routed +
    shared), shared = (h @ w2[layer]) * gate; h bf16 [t, F], w2 stacked [L, F, hidden],
    gate f32 [t]."""

    h: jax.Array
    w2: jax.Array
    gate: jax.Array
    layer: int | jax.Array


def _kernel(
    *refs,
    topk: int,
    lane_blocks: int,
    hidden: int,
    steps: int,
    shared: bool,
    in_dmas: int,
):
    tile_rows = -(-lane_blocks // 8) * 8
    it = iter(refs)
    layer_sm = next(it) if shared else None
    pos_hbm, arr_hbm, scl_hbm, w_hbm = next(it), next(it), next(it), next(it)
    h_hbm, w2_hbm, g_hbm = (next(it), next(it), next(it)) if shared else (None,) * 3
    (
        out_hbm,
        arr_vm,
        tile_vm,
        out_vm,
        pos_sm,
        coef_sm,
        scl_vm,
        w_vm,
        in_sems,
        out_sems,
        cf_sems,
    ) = (next(it) for _ in range(11))
    h_vm, w2_vm, g_vm, sh_vm, sh_sems = it if shared else (None,) * 5
    # The row table is DMA'd here, not scalar-prefetched: the arrival copy starts at
    # once.
    cf = [
        pltpu.make_async_copy(src, dst, cf_sems.at[q])
        for q, (src, dst) in enumerate(
            ((scl_hbm, scl_vm), (w_hbm, w_vm), (pos_hbm, pos_sm))
        )
    ]
    for c in cf:
        c.start()
    side = []
    if shared:
        assert layer_sm is not None and sh_sems is not None
        assert w2_hbm is not None and h_hbm is not None and g_hbm is not None
        side = [
            pltpu.make_async_copy(src, dst, sh_sems.at[q])
            for q, (src, dst) in enumerate(
                ((w2_hbm.at[layer_sm[0]], w2_vm), (h_hbm, h_vm), (g_hbm, g_vm))
            )
        ]
        for c in side:
            c.start()
    n = arr_hbm.shape[0]
    part = -(-n // in_dmas // 8) * 8
    copies = []
    for q in range(in_dmas):
        lo, sz = q * part, min(part, n - q * part)
        if sz <= 0:
            break
        copies.append(
            pltpu.make_async_copy(
                arr_hbm.at[pl.ds(lo, sz)], arr_vm.at[pl.ds(lo, sz)], in_sems.at[q]
            )
        )
    for c in copies:
        c.start()
    # coef = row scale * router weight, made here (under the arrival copy) and moved to
    # SMEM.
    for c in cf[:2]:
        c.wait()
    scl_vm[...] = scl_vm[...] * w_vm[...]
    to_smem = pltpu.make_async_copy(scl_vm, coef_sm, cf_sems.at[0])
    to_smem.start()
    if shared:
        # The shared dot runs on the MXU while the arrival copy streams in.
        assert h_vm is not None and w2_vm is not None
        assert g_vm is not None and sh_vm is not None
        for c in side:
            c.wait()
        gate_t = jnp.transpose(g_vm[...])  # column m gates rows m * 128 + lane
        for m in range(h_vm.shape[0] // SHARED_ROWS):
            rs = pl.ds(m * SHARED_ROWS, SHARED_ROWS)
            sh_vm[rs, :] = (
                jnp.dot(h_vm[rs, :], w2_vm[...], preferred_element_type=jnp.float32)
                * gate_t[:, m : m + 1]
            )
    to_smem.wait()
    cf[2].wait()
    for c in copies:
        c.wait()

    def reduce_token(base, i):
        acc = None
        for k in range(topk):
            j = (base + i) * topk + k
            row = arr_vm[pl.ds(pos_sm[j], 8), :]
            row = pltpu.bitcast(row, jnp.float8_e4m3fn)[:lane_blocks]
            term = row.astype(jnp.float32) * coef_sm[j]
            acc = term if acc is None else acc + term
        # f32 rows at a stride of whole tiles: the epilogue reads them back token-major
        # by strided loads, with no relayout.
        tile_vm[pl.ds(pl.multiple_of(i * tile_rows, 8), lane_blocks), :] = acc

    def one_step(step, parity):
        base = step * TB

        @pl.when(step >= PARITIES)
        def _():
            pltpu.make_async_copy(
                out_vm.at[parity], out_vm.at[parity], out_sems.at[parity]
            ).wait()

        def chunk(c, carry):
            for u in range(CHUNK):
                reduce_token(base, c * CHUNK + u)
            return carry

        lax.fori_loop(0, TB // CHUNK, chunk, jnp.int32(0))
        for g in range(TB // GROUP):
            rows = pl.ds(pl.multiple_of(base + g * GROUP, GROUP), GROUP)
            for b in range(lane_blocks):
                lanes = pl.ds(b * LANES, LANES)
                routed = tile_vm[
                    pl.ds(g * GROUP * tile_rows + b, GROUP, stride=tile_rows), :
                ]
                routed = routed.astype(out_vm.dtype)
                if shared:
                    assert sh_vm is not None
                    routed = (routed.astype(jnp.float32) + sh_vm[rows, lanes]).astype(
                        out_vm.dtype
                    )
                out_vm[parity, pl.ds(g * GROUP, GROUP), lanes] = routed
        pltpu.make_async_copy(
            out_vm.at[parity], out_hbm.at[pl.ds(base, TB)], out_sems.at[parity]
        ).start()

    def step_pair(pair, carry):
        for parity in range(PARITIES):
            one_step(pair * PARITIES + parity, parity)
        return carry

    lax.fori_loop(0, steps // PARITIES, step_pair, jnp.int32(0))
    for p in range(PARITIES):
        pltpu.make_async_copy(out_vm.at[p], out_vm.at[p], out_sems.at[p]).wait()


def _gate_rows(t_local: int) -> int:
    """Gate rows of 128 lanes, padded to a whole (8, 128) tile for the in-kernel
    transpose."""
    return -(-t_local // (8 * LANES)) * 8


@functools.cache
def _build(
    t_local: int,
    topk: int,
    hidden: int,
    n_words: int,
    out_dtype: jnp.dtype,
    shared_ff: int,
    interpret: bool,
    in_dmas: int,
):
    words = hidden // (4 * LANES)
    lane_blocks = hidden // LANES
    tile_rows = -(-lane_blocks // 8) * 8
    steps = t_local // TB
    if t_local % (TB * PARITIES) or n_words % words:
        raise ValueError(
            f"t_local {t_local} / arrival words {n_words}: unsupported combine shape"
        )
    shared = shared_ff > 0
    hbm = pl.BlockSpec(memory_space=pl.ANY)
    kern = functools.partial(
        _kernel,
        topk=topk,
        lane_blocks=lane_blocks,
        hidden=hidden,
        steps=steps,
        shared=shared,
        in_dmas=in_dmas,
    )
    pairs = t_local * topk
    scratch = [
        pltpu.VMEM((n_words + 8, LANES), jnp.uint32),
        pltpu.VMEM((TB * tile_rows, LANES), jnp.float32),
        pltpu.VMEM((PARITIES, TB, hidden), out_dtype),
        pltpu.SMEM((pairs,), jnp.int32),
        pltpu.SMEM((pairs,), jnp.float32),
        pltpu.VMEM((pairs,), jnp.float32),
        pltpu.VMEM((pairs,), jnp.float32),
        pltpu.SemaphoreType.DMA((in_dmas,)),
        pltpu.SemaphoreType.DMA((PARITIES,)),
        pltpu.SemaphoreType.DMA((3,)),
    ]
    vmem = (
        (n_words + 8) * LANES * 4
        + TB * tile_rows * LANES * 4
        + PARITIES * TB * hidden * 2
    )
    if shared:
        scratch += [
            pltpu.VMEM((t_local, shared_ff), jnp.bfloat16),
            pltpu.VMEM((shared_ff, hidden), jnp.bfloat16),
            pltpu.VMEM((_gate_rows(t_local), LANES), jnp.float32),
            pltpu.VMEM((t_local, hidden), jnp.float32),
            pltpu.SemaphoreType.DMA((3,)),
        ]
        vmem += (t_local + hidden) * shared_ff * 2 + t_local * hidden * 4
    if vmem > host.vmem_limit():
        raise ValueError(
            f"VMEM combine at t_local {t_local} needs {vmem >> 20} MiB of VMEM; "
            "set Q38JAX_MOE_COMBINE=dma"
        )
    return pl.pallas_call(
        kern,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1 if shared else 0,
            in_specs=[hbm] * (7 if shared else 4),
            out_specs=hbm,
            scratch_shapes=tuple(scratch),
            grid=(),
        ),
        out_shape=jax.ShapeDtypeStruct((t_local, hidden), out_dtype),
        compiler_params=pltpu.CompilerParams(
            vmem_limit_bytes=host.vmem_limit(), disable_bounds_checks=True
        ),
        name=f"moe_vmem_combine_t{t_local}_k{topk}" + ("_shared" if shared else ""),
        interpret=host.interpret_params() if interpret else None,
    )


def vmem_combine(
    arrivals: jax.Array,
    scales: jax.Array,
    weights: jax.Array,
    rows: jax.Array,
    topk: int,
    hidden: int,
    out_dtype: jnp.dtype,
    shared: SharedTail | None = None,
) -> jax.Array:
    """out[t] = sum_k scales[j] * weights[j] * row(arrivals, rows[j]), j = t * topk + k
    (+ the shared tail, see SharedTail). arrivals dense u32 [R * words, 128]; rows are
    u32 row offsets (arrival row * words) inside it."""
    t_local = rows.shape[0] // topk
    call = _build(
        t_local,
        topk,
        hidden,
        arrivals.shape[0],
        jnp.dtype(out_dtype),
        0 if shared is None else shared.h.shape[1],
        host.interpret_params() is not None,
        IN_DMAS,
    )
    tables = (
        rows.astype(jnp.int32),
        arrivals,
        scales.astype(jnp.float32),
        weights.astype(jnp.float32),
    )
    if shared is None:
        return call(*tables)
    if shared.gate.shape != (t_local,) or shared.h.shape[0] != t_local:
        raise ValueError(
            f"shared tail h {shared.h.shape} / gate {shared.gate.shape}, t {t_local}"
        )
    gate = jnp.pad(
        shared.gate.astype(jnp.float32), (0, _gate_rows(t_local) * LANES - t_local)
    )
    return call(
        jnp.full((1,), shared.layer, jnp.int32),
        *tables,
        shared.h.astype(jnp.bfloat16),
        shared.w2,
        gate.reshape(-1, LANES),
    )
