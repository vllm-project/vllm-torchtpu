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
"""Ring-pipelined in-VMEM fused speculative PLE conv + checkpoint scatter.

Gated by ``VLLM_TPU_PLE_SPEC_RING_FOLD`` (default ``False``).

On decode/verify steps (e.g. ``c128`` ``m=256`` = ``64`` requests x ``4``
tokens, ``channels=10240``, ``state_len=9``), stock
``pooled_short_conv_speculative`` executes 6 separate kernels and moves
~365.7 MB across HBM (``read_region`` gather -> 3x ``ple_history_rows`` ->
``short_conv`` -> 2304-row 47.2 MB ``ple_history_rows`` checkpoint gather ->
47.2 MB ``values`` HBM materialization -> ``q38_ple_wrdefer``).  Meanwhile,
``ple_d14_fold`` stages all ``R`` extended windows in VMEM simultaneously
(~36.3 MiB > 24 MiB budget and 320 DMA semaphores at ``m=256``), so it cannot
engage at ``c128``.

This module stages a fixed-depth ring buffer (``ring_depth <= 8`` requests,
~2.03 MiB VMEM and <= 40 DMA semaphores at ``m=256``) in the pool's native
byte layout and pipelines:
  * ``read_ahead`` async HBM->VMEM history reads,
  * in-VMEM 4-tap FP32 dilated short conv (exact same left-to-right tap order
    and BF16 ``_bf16`` rounding boundaries as ``short_conv``), and
  * ``read_ahead * window`` (up to 16) concurrent VMEM->HBM sliding-window
    checkpoint DMAs directly into ``pool``, draining slot ``(r + read_ahead) %
    ring_depth`` before reusing it for the next history prefetch.

Total HBM traffic drops from ~365.7 MB across 6 kernels to ~69.5 MB in a
single ``grid=(1,)`` Pallas kernel with 0-ULP bitwise parity.
"""

from __future__ import annotations

import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels import typed_ldst

from .ple import _bf16
from .ple_d14_fold import fold_geometry

READ_AHEAD = 4
MAX_RING_DEPTH = 2 * READ_AHEAD  # 8 slots: 4 reading/ready + 4 writing
MAX_RING_FOLD_ROWS = 128
VMEM_BUDGET = 24 * 1024 * 1024
VMEM_LIMIT = 32 * 1024 * 1024
_SEEN: set[tuple[int, int, int, int, int]] = set()


def ring_depth_for_rows(rows: int) -> int:
    """Ring slots in VMEM: dedicated per-row slots up to 8, else 8-slot ring."""
    if rows <= 0:
        return 0
    return rows if rows <= MAX_RING_DEPTH else MAX_RING_DEPTH


def ring_vmem_bytes(
    pool, rows: int, window: int, taps: int, state_len: int, channels: int
) -> int:
    """Estimated VMEM footprint of the ring-fold program."""
    itemsize = jnp.dtype(pool.dtype).itemsize
    token_bytes = 1
    for d in pool.shape[2:]:
        token_bytes *= int(d)
    token_bytes *= itemsize
    tpp = 2 * channels // token_bytes
    depth = ring_depth_for_rows(rows)
    enc_bytes = depth * (state_len + window) * tpp * token_bytes
    # Full-step x_ref and pre_ref BF16 blocks + FP32 tap weights.
    io_bytes = 2 * (rows * window * channels * 2) + taps * channels * 4
    return enc_bytes + io_bytes


def ring_fold_applies(
    pool,
    x,
    weight,
    *,
    rows: int,
    window: int,
    dilation: int,
    state_len: int,
) -> bool:
    """Static preconditions for ``uniform_window_conv_ring_fold``."""
    taps = weight.shape[-1]
    return (
        0 < rows <= MAX_RING_FOLD_ROWS
        and window > 0
        and x.shape[0] == rows * window
        and state_len > 0
        and state_len == (taps - 1) * dilation
        and fold_geometry(pool, x.shape[-1], state_len, window) is not None
        and ring_vmem_bytes(pool, rows, window, taps, state_len, x.shape[-1])
        <= VMEM_BUDGET
    )


def _note(token_count: int, rows: int, window: int, tpp: int, depth: int) -> None:
    """Trace-time engagement log line, emitted once per distinct shape."""
    key = (token_count, rows, window, tpp, depth)
    if key in _SEEN:
        return
    _SEEN.add(key)
    import logging

    try:
        from vllm_torchtpu.logger import init_logger

        log = init_logger(__name__)
        log.info(
            "PLE-SPEC-RING-FOLD traced: %d tokens (%d reqs x window %d), "
            "ring_depth=%d (%d pool tokens/pos) in one pipelined Pallas kernel",
            token_count,
            rows,
            window,
            depth,
            tpp,
        )
    except ModuleNotFoundError:
        logging.getLogger(__name__).info(
            "PLE-SPEC-RING-FOLD traced: %d tokens (%d reqs x window %d), "
            "ring_depth=%d (%d pool tokens/pos) in one pipelined Pallas kernel",
            token_count,
            rows,
            window,
            depth,
            tpp,
        )


def _ring_fold_kernel(
    src_ref,
    tgt_ref,
    x_ref,
    w_ref,
    pool_in_ref,
    pool_ref,
    pre_ref,
    enc,
    rsem,
    wsem,
    *,
    rows: int,
    window: int,
    taps: int,
    dilation: int,
    state_len: int,
    tpp: int,
    ring_depth: int,
):
    """Pipelined history-read -> conv -> sliding-checkpoint-write Pallas body.

    ``src_ref[r]``:
      * ``>= 0``: active request with initial state in pool block ``src_ref[r]``
      * ``-1``:   active request without initial state (zero history)
      * ``-2``:   inactive/idle request slot (zero output, no writes)
    """
    ntok = state_len * tpp
    zeros = jnp.zeros(x_ref.shape[2:], jnp.bfloat16)

    def read_dma(r: int, slot: int):
        return pltpu.make_async_copy(
            pool_in_ref.at[src_ref[r], pl.ds(0, ntok)],
            enc.at[slot, pl.ds(0, ntok)],
            rsem.at[slot],
        )

    def write_dma(r: int, slot: int, j: int):
        return pltpu.make_async_copy(
            enc.at[slot, pl.ds((j + 1) * tpp, ntok)],
            pool_ref.at[tgt_ref[r * window + j], pl.ds(0, ntok)],
            wsem.at[slot * window + j],
        )

    def position(slot: int, p: int):
        return enc.at[slot, pl.ds(p * tpp, tpp)]

    def start_read(r: int, slot: int) -> None:
        @pl.when(src_ref[r] >= 0)
        def _sr(*, r=r, slot=slot):
            read_dma(r, slot).start()

    def wait_or_zero_history(r: int, slot: int) -> None:
        @pl.when(src_ref[r] >= 0)
        def _wr(*, r=r, slot=slot):
            read_dma(r, slot).wait()

        @pl.when(src_ref[r] == -1)
        def _zh(*, slot=slot):
            for p in range(state_len):
                typed_ldst.store_typed(position(slot, p), zeros)

    def compute_and_start_writes(r: int, slot: int) -> None:
        @pl.when(src_ref[r] != -2)
        def _comp(*, r=r, slot=slot):
            for j in range(window):
                typed_ldst.store_typed(position(slot, state_len + j), x_ref[r, j])
            for j in range(window):
                acc = jnp.zeros(x_ref.shape[2:], jnp.float32)
                for k in range(taps):
                    v = typed_ldst.load_typed(
                        position(slot, k * dilation + j), view_dtype=jnp.bfloat16
                    )
                    acc = acc + v.astype(jnp.float32) * w_ref[k]
                pre_ref[r, j] = acc.astype(jnp.bfloat16)
            for j in range(window):

                @pl.when(tgt_ref[r * window + j] > 0)
                def _sw(*, r=r, slot=slot, j=j):
                    write_dma(r, slot, j).start()

        @pl.when(src_ref[r] == -2)
        def _idle(*, r=r):
            for j in range(window):
                pre_ref[r, j] = zeros

    def drain_writes(r: int, slot: int) -> None:
        for j in range(window):

            @pl.when((src_ref[r] != -2) & (tgt_ref[r * window + j] > 0))
            def _dw(*, r=r, slot=slot, j=j):
                write_dma(r, slot, j).wait()

    if rows <= MAX_RING_DEPTH:
        # Dedicated slot per request: issue all history reads, overlap VPU
        # compute with checkpoint write launches, then drain all writes.
        for r in range(rows):
            start_read(r, r)
        for r in range(rows):
            wait_or_zero_history(r, r)
            compute_and_start_writes(r, r)
        for r in range(rows):
            drain_writes(r, r)
        return

    # Steady-state 8-slot ring (READ_AHEAD = 4 read-ahead + 4 write-behind):
    # Note that (r - 4) % 8 == (r + 4) % 8, so draining r - 4 frees the exact
    # ring slot needed to prefetch history r + 4 with zero buffer aliasing.
    for r_init in range(READ_AHEAD):
        start_read(r_init, r_init)

    for r in range(rows):
        slot = r % ring_depth
        wait_or_zero_history(r, slot)
        compute_and_start_writes(r, slot)
        pf_slot = (r + READ_AHEAD) % ring_depth
        if r >= READ_AHEAD:
            drain_writes(r - READ_AHEAD, pf_slot)
        if r + READ_AHEAD < rows:
            start_read(r + READ_AHEAD, pf_slot)

    for r_tail in range(rows - READ_AHEAD, rows):
        drain_writes(r_tail, r_tail % ring_depth)


def uniform_window_conv_ring_fold(
    x: jax.Array,
    weight: jax.Array,
    pool: jax.Array,
    starts: jax.Array,
    ids: jax.Array,
    initial: jax.Array,
    read_ids: jax.Array,
    ckpt_ids: jax.Array,
    windowed: jax.Array,
    *,
    dilation: int,
    interpret: bool = False,
) -> tuple[jax.Array, jax.Array]:
    """``(pool, output)`` of ``pooled_short_conv_speculative`` on a uniform
    window ``x.shape[0] == ckpt_ids.shape[0] * ckpt_ids.shape[1]``."""
    token_count, channels = x.shape
    rows, window = ckpt_ids.shape
    taps = weight.shape[-1]
    state_len = (taps - 1) * dilation
    geometry = fold_geometry(pool, channels, state_len, window)
    assert token_count == rows * window and geometry is not None, (
        x.shape,
        ckpt_ids.shape,
        pool.shape,
    )
    tpp, crow = geometry
    lanes = pool.shape[-1]
    ring_depth = ring_depth_for_rows(rows)
    _note(token_count, rows, window, tpp, ring_depth)

    lengths = starts[1:] - starts[:-1]
    active = (ids > 0) & (lengths > 0)
    t = jnp.arange(token_count, dtype=jnp.int32)
    req = t // window
    rel = t % window
    valid = (t < starts[-1]) & active[req]
    win = windowed[req]
    write = valid & jnp.where(win, rel < window, rel == lengths[req] - 1)
    column = jnp.where(win, jnp.clip(rel, 0, window - 1), 0)
    targets = jnp.where(write, ckpt_ids[req, column], 0).astype(jnp.int32)
    source = jnp.where(
        active, jnp.where(initial, jnp.maximum(read_ids, 0), -1), -2
    ).astype(jnp.int32)

    x4 = x.reshape(rows, window, crow, lanes)
    w4 = jnp.transpose(weight).astype(jnp.float32).reshape(taps, crow, lanes)
    kernel = functools.partial(
        _ring_fold_kernel,
        rows=rows,
        window=window,
        taps=taps,
        dilation=dilation,
        state_len=state_len,
        tpp=tpp,
        ring_depth=ring_depth,
    )
    pool_out, pre = pl.pallas_call(
        kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=2,
            grid=(1,),
            in_specs=[
                pl.BlockSpec(
                    (rows, window, crow, lanes), lambda i, s, g: (0, 0, 0, 0)
                ),
                pl.BlockSpec((taps, crow, lanes), lambda i, s, g: (0, 0, 0)),
                pl.BlockSpec(memory_space=pltpu.HBM),
            ],
            out_specs=[
                pl.BlockSpec(memory_space=pltpu.HBM),
                pl.BlockSpec(
                    (rows, window, crow, lanes), lambda i, s, g: (0, 0, 0, 0)
                ),
            ],
            scratch_shapes=[
                pltpu.VMEM(
                    (ring_depth, (state_len + window) * tpp) + tuple(pool.shape[2:]),
                    pool.dtype,
                ),
                pltpu.SemaphoreType.DMA((ring_depth,)),
                pltpu.SemaphoreType.DMA((ring_depth * window,)),
            ],
        ),
        out_shape=[
            jax.ShapeDtypeStruct(pool.shape, pool.dtype),
            jax.ShapeDtypeStruct((rows, window, crow, lanes), jnp.bfloat16),
        ],
        input_output_aliases={4: 0},
        compiler_params=pltpu.CompilerParams(vmem_limit_bytes=VMEM_LIMIT),
        interpret=interpret,
        name=f"q38_ple_spec_ring_fold_d{ring_depth}",
    )(source, targets, x4, w4, pool)

    pre = pre.reshape(token_count, channels)
    output = _bf16(jax.nn.silu(pre.astype(jnp.float32)))
    return pool_out, jnp.where(valid[:, None], output, 0)
