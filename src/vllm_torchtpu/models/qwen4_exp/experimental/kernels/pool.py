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

# Provenance: copied from src/vllm_torchtpu/kernels/qwen4_exp/pool.py
#   at 7083c28a5aa0ce972d675b7a847716b69e29b9a1.
#   Owned by models/qwen4_exp from this copy on.
"""Typed state regions in Qwen4Exp's native attention-shaped pool.

Only requested regions cross HBM. Type reinterpretation and lane reshaping
take place inside Pallas; the persistent pool never gets a typed XLA view.
"""

import math

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels import pool_adapters, typed_ldst

from .. import envs
from ..kernels.cache_regions import (
    region_rows,
)
from ..kernels.history_rows import gather_history_rows, history_row_kernel_enabled
from ..kernels.ple import _bf16, request_rows, short_conv


def read_region(pool, ids, *, elements, dtype, tok0=0):
    ntok, rows = region_rows(pool, elements, dtype)
    values = pool_adapters.gather_region(
        pool,
        jnp.maximum(ids, 0),
        tok0=tok0,
        ntok=ntok,
        out_dtype=dtype,
    )
    return values.reshape(len(ids), rows * pool.shape[-1])[:, :elements]


# Rows one write_region grid step stages: at most this many, in at most this
# many bytes of values (staged twice: the values block and the encoded rows).
WRITE_GROUP_ROWS = 32
WRITE_GROUP_BYTES = 4 << 20


def write_region(pool, values, ids, *, tok0=0, interpret=False):
    """Write unique positive manager IDs; idle/null IDs leave all bytes intact.

    Each grid step stages a group of rows, starts all of their DMAs and then
    waits for them, so the row copies overlap.
    """
    count, elements = values.shape
    ntok, rows = region_rows(pool, elements, values.dtype)
    assert tok0 + ntok <= pool.shape[1], "state region exceeds its manager page"
    lanes = pool.shape[-1]
    if rows * lanes > elements:
        values = jnp.pad(values, ((0, 0), (0, rows * lanes - elements)))
    values = values.reshape(count, rows, lanes)
    payload = tuple(pool.shape[2:])
    row_bytes = rows * lanes * values.dtype.itemsize
    group = max(1, min(count, WRITE_GROUP_ROWS, WRITE_GROUP_BYTES // row_bytes))

    def kernel(indices, source, old, target):
        def copy(*scratch):
            *encoded, semaphores = scratch
            copies = []
            for j in range(group):
                row = pl.program_id(0) * group + j
                block = indices[jnp.minimum(row, count - 1)]
                dma = pltpu.make_async_copy(
                    encoded[j], target.at[block, pl.ds(tok0, ntok)], semaphores.at[j]
                )
                copies.append(((row < count) & (block > 0), dma))
            for j, (write, dma) in enumerate(copies):

                @pl.when(write)
                def start(*, j=j, dma=dma):
                    typed_ldst.store_typed(encoded[j], source[j])
                    dma.start()

            for write, dma in copies:
                pl.when(write)(dma.wait)

        pl.run_scoped(
            copy,
            *[pltpu.VMEM((ntok,) + payload, pool.dtype)] * group,
            pltpu.SemaphoreType.DMA((group,)),
        )

    return pl.pallas_call(
        kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(pl.cdiv(count, group),),
            in_specs=[
                pl.BlockSpec((group, rows, lanes), lambda i, indices: (i, 0, 0)),
                pl.BlockSpec(memory_space=pltpu.HBM),
            ],
            out_specs=pl.BlockSpec(memory_space=pltpu.HBM),
        ),
        out_shape=jax.ShapeDtypeStruct(pool.shape, pool.dtype),
        input_output_aliases={2: 0},
        interpret=interpret,
    )(ids, values, pool)


def write_region_window(
    pool, extended, ids, *, state_len: int, tok0: int = 0, interpret=False
):
    """Write uniform-window checkpoints from ``extended`` ``[R, state_len + W, C]``."""
    rows_req, ext_len, channels = extended.shape
    token_count = ids.shape[0]
    window = ext_len - state_len
    assert token_count == rows_req * window
    if token_count == 0:
        return pool
    elements = state_len * channels
    ntok, rows = region_rows(pool, elements, extended.dtype)
    assert tok0 + ntok <= pool.shape[1], "state region exceeds its manager page"
    lanes = pool.shape[-1]
    ch_rows = channels // lanes
    assert channels % lanes == 0 and ch_rows % 8 == 0 and rows == state_len * ch_rows
    payload = tuple(pool.shape[2:])
    ext3 = extended.reshape(rows_req, ext_len * ch_rows, lanes)
    depth = min(window, 4)

    def kernel(indices, ext_ref, old, target):
        r = pl.program_id(0)

        def copy(*scratch):
            *encoded, semaphores = scratch

            def drain_slot(j: int):
                slot = j % depth
                b_prev = indices[r * window + j]

                @pl.when(b_prev > 0)
                def _w(*, slot=slot, b_prev=b_prev):
                    pltpu.make_async_copy(
                        encoded[slot],
                        target.at[b_prev, pl.ds(tok0, ntok)],
                        semaphores.at[slot],
                    ).wait()

            for j in range(window):
                if j >= depth:
                    drain_slot(j - depth)
                slot = j % depth
                block = indices[r * window + j]

                @pl.when(block > 0)
                def _s(*, j=j, slot=slot, block=block):
                    src = ext_ref[0, pl.ds((j + 1) * ch_rows, rows)]
                    typed_ldst.store_typed(encoded[slot], src)
                    pltpu.make_async_copy(
                        encoded[slot],
                        target.at[block, pl.ds(tok0, ntok)],
                        semaphores.at[slot],
                    ).start()

            for j in range(max(0, window - depth), window):
                drain_slot(j)

        pl.run_scoped(
            copy,
            *[pltpu.VMEM((ntok,) + payload, pool.dtype)] * depth,
            pltpu.SemaphoreType.DMA((depth,)),
        )

    return pl.pallas_call(
        kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(rows_req,),
            in_specs=[
                pl.BlockSpec((1, ext_len * ch_rows, lanes), lambda r, t: (r, 0, 0)),
                pl.BlockSpec(memory_space=pltpu.HBM),
            ],
            out_specs=pl.BlockSpec(memory_space=pltpu.HBM),
        ),
        out_shape=jax.ShapeDtypeStruct(pool.shape, pool.dtype),
        input_output_aliases={2: 0},
        interpret=interpret,
        name="q38_ple_write_window",
    )(ids, ext3, pool)


def window_ring_enabled() -> bool:
    """VLLM_TPU_PLE_WINDOW_RING: deep-ring extended-window PLE checkpoint DMA."""
    return bool(envs.VLLM_TPU_PLE_WINDOW_RING)


def write_region_window_ring(
    pool,
    extended,
    ids,
    *,
    state_len: int,
    tok0: int = 0,
    depth: int = 16,
    interpret: bool = False,
):
    """Stream uniform-window checkpoints directly from ``extended``
    ``[R, state_len + W, C]`` over a continuous cross-request async DMA ring
    (no ``[R*W, state_len*C]`` HBM stack and no per-request DMA drain)."""
    rows_req, ext_len, channels = extended.shape
    token_count = ids.shape[0]
    window = ext_len - state_len
    assert token_count == rows_req * window
    if token_count == 0 or window <= 0:
        return pool
    elements = state_len * channels
    ntok, rows = region_rows(pool, elements, extended.dtype)
    assert tok0 + ntok <= pool.shape[1], "state region exceeds its manager page"
    lanes = pool.shape[-1]
    ch_rows = channels // lanes
    assert channels % lanes == 0 and ch_rows % 8 == 0 and rows == state_len * ch_rows
    payload = tuple(pool.shape[2:])
    ext3 = extended.reshape(rows_req, ext_len * ch_rows, lanes)

    pool_tok_bytes = math.prod(payload) * jnp.dtype(pool.dtype).itemsize
    req_ext_bytes = ext_len * ch_rows * lanes * jnp.dtype(extended.dtype).itemsize
    ckpt_bytes = ntok * pool_tok_bytes
    per_req_vmem = req_ext_bytes + window * ckpt_bytes
    max_req_vmem = max(1, (8 << 20) // max(1, per_req_vmem))
    target_reqs = max(2, -(-max(1, int(depth)) // window))
    req_ring = max(1, min(rows_req, target_reqs, max_req_vmem))
    ring_depth = req_ring * window
    _note_wrdefer(token_count, ntok, ring_depth)

    def kernel(indices, ext_hbm, old, target, ext_vm, encoded, rsem, wsem):
        def read_req(r, r_slot):
            return pltpu.make_async_copy(
                ext_hbm.at[r], ext_vm.at[r_slot], rsem.at[r_slot]
            )

        def write_ckpt(i, w_slot):
            return pltpu.make_async_copy(
                encoded.at[w_slot],
                target.at[indices[i], pl.ds(tok0, ntok)],
                wsem.at[w_slot],
            )

        def step_req(r, r_slot, has_prev):
            @_when(has_prev)
            def _drain():
                base_prev = (r - req_ring) * window
                for j in range(window):
                    w_slot = r_slot * window + j

                    @pl.when(indices[base_prev + j] > 0)
                    def _w(*, base_prev=base_prev, j=j, w_slot=w_slot):
                        write_ckpt(base_prev + j, w_slot).wait()

            read_req(r, r_slot).wait()
            base_cur = r * window
            for j in range(window):
                w_slot = r_slot * window + j

                @pl.when(indices[base_cur + j] > 0)
                def _s(*, base_cur=base_cur, r_slot=r_slot, j=j, w_slot=w_slot):
                    src = ext_vm[r_slot, pl.ds((j + 1) * ch_rows, rows)]
                    typed_ldst.store_typed(encoded.at[w_slot], src)
                    write_ckpt(base_cur + j, w_slot).start()

            @_when(r + req_ring < rows_req)
            def _pf():
                read_req(r + req_ring, r_slot).start()

        for r_init in range(req_ring):
            read_req(r_init, r_init).start()

        full = rows_req // req_ring

        def chunk(c, carry):
            for r_slot in range(req_ring):
                step_req(c * req_ring + r_slot, r_slot, c > 0)
            return carry

        if full > 0:
            jax.lax.fori_loop(0, full, chunk, 0)
        for r_slot in range(rows_req - full * req_ring):
            r_tail = full * req_ring + r_slot
            step_req(r_tail, r_slot, r_tail >= req_ring)
        for r_end in range(rows_req - req_ring, rows_req):
            r_slot = r_end % req_ring
            base_end = r_end * window
            for j in range(window):
                w_slot = r_slot * window + j

                @pl.when(indices[base_end + j] > 0)
                def _w_end(*, base_end=base_end, j=j, w_slot=w_slot):
                    write_ckpt(base_end + j, w_slot).wait()

    return pl.pallas_call(
        kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(1,),
            in_specs=[
                pl.BlockSpec(memory_space=pltpu.HBM),
                pl.BlockSpec(memory_space=pltpu.HBM),
            ],
            out_specs=pl.BlockSpec(memory_space=pltpu.HBM),
            scratch_shapes=[
                pltpu.VMEM((req_ring, ext_len * ch_rows, lanes), extended.dtype),
                pltpu.VMEM((ring_depth, ntok) + payload, pool.dtype),
                pltpu.SemaphoreType.DMA((req_ring,)),
                pltpu.SemaphoreType.DMA((ring_depth,)),
            ],
        ),
        out_shape=jax.ShapeDtypeStruct(pool.shape, pool.dtype),
        input_output_aliases={2: 0},
        interpret=interpret,
        name="q38_ple_write_window_ring",
    )(ids, ext3, pool)


def _can_write_window(
    pool, state_len: int, channels: int, dtype=jnp.bfloat16
) -> bool:
    if wrdefer_depth() and not window_ring_enabled():
        return False
    lanes = pool.shape[-1]
    if channels % lanes or (channels // lanes) % 8:
        return False
    _, rows = region_rows(pool, state_len * channels, dtype)
    return rows == state_len * (channels // lanes)


def pooled_short_conv(
    x: jax.Array,
    weight: jax.Array,
    pool: jax.Array,
    starts: jax.Array,
    ids: jax.Array,
    initial: jax.Array,
    *,
    dilation: int,
    state_len: int,
    past_matmul: bool = False,
) -> tuple[jax.Array, jax.Array]:
    channels = x.shape[-1]
    history = read_region(
        pool, ids, elements=state_len * channels, dtype=jnp.bfloat16
    ).reshape(len(ids), state_len, channels)
    active = (ids > 0) & (starts[1:] > starts[:-1])
    slots = jnp.where(active, jnp.arange(len(ids), dtype=jnp.int32), -1)
    output, updated = short_conv(
        x,
        weight,
        history,
        starts,
        slots,
        initial,
        dilation=dilation,
        request_owned_history=True,
        past_matmul=past_matmul,
    )
    pool = write_region(pool, updated.reshape(len(ids), -1), jnp.where(active, ids, 0))
    return pool, output


def prefill_checkpoint_history(
    x: jax.Array, starts: jax.Array, offsets: jax.Array, state_len: int
) -> jax.Array:
    """``[requests, state_len, channels]``: the ``state_len`` inputs before
    chunk token ``offsets[r]`` of each request, oldest first.

    That is the history ``short_conv`` carries when a chunk ends there. It
    reads only the current chunk, so it needs ``offsets[r] >= state_len``.
    """
    token_count = x.shape[0]
    positions = (
        starts[:-1, None].astype(jnp.int32)
        + offsets.astype(jnp.int32)[:, None]
        - state_len
        + jnp.arange(state_len, dtype=jnp.int32)[None]
    )
    return x[jnp.clip(positions, 0, max(token_count - 1, 0))]


def write_prefill_checkpoint(
    pool: jax.Array,
    x: jax.Array,
    starts: jax.Array,
    offsets: jax.Array,
    ids: jax.Array,
    *,
    state_len: int,
) -> jax.Array:
    """Write each request's history at an internal prefill checkpoint.

    Request ``r`` with ``offsets[r] > 0`` and ``ids[r] > 0`` stores its
    history before chunk token ``offsets[r]`` (``prefill_checkpoint_history``)
    to pool block ``ids[r]`` (VLLM_TPU_MAMBA_TAIL_FOLD). Offsets are whole
    Mamba blocks, far longer than ``state_len``.
    """
    count = ids.shape[0]
    if state_len == 0 or x.shape[0] == 0 or count == 0:
        return pool
    values = prefill_checkpoint_history(x, starts, offsets, state_len)
    write = (offsets >= state_len) & (ids > 0)
    return write_region(pool, values.reshape(count, -1), jnp.where(write, ids, 0))


def speculative_history_windows(
    x: jax.Array,
    history: jax.Array,
    starts: jax.Array,
    initial: jax.Array,
    window: int,
) -> jax.Array:
    """Each request's history after its first ``window`` chunk tokens.

    Entry ``[r, t]`` holds the ``state_len`` inputs ending at chunk token
    ``t`` of request ``r`` (oldest first), reading positions before the chunk
    from ``history`` (zero without initial state), exactly the window
    ``short_conv`` would carry had the chunk ended at token ``t``.
    """
    token_count = x.shape[0]
    state_len = history.shape[1]
    steps = jnp.arange(window, dtype=jnp.int32)[:, None]
    # [window, state_len] chunk-relative source positions.
    positions = steps + 1 - state_len + jnp.arange(state_len, dtype=jnp.int32)[None]
    clipped = jnp.clip(positions + state_len, 0, state_len - 1)
    if history_row_kernel_enabled():
        rows = jnp.arange(history.shape[0], dtype=jnp.int32)[:, None, None]
        past = gather_history_rows(history, rows * state_len + clipped[None])
    else:
        past = history[:, clipped]
    past = jnp.where(initial[:, None, None, None], past, 0)
    current = x[
        jnp.clip(
            starts[:-1, None, None].astype(jnp.int32) + positions[None],
            0,
            max(token_count - 1, 0),
        )
    ]
    return jnp.where((positions >= 0)[None, ..., None], current, past.astype(x.dtype))


def bounded_request_rows(token_count: int, count: int, window: int) -> int:
    """Request rows a uniform-window bucket can fill
    (``VLLM_TPU_PLE_DECODE_BOUNDED``)."""
    return min(count, -(-token_count // window))


_BOUNDED_SEEN: set = set()


def _note_bounded(
    mode: int, token_count: int, count: int, rows: int, window: int
) -> None:
    """Trace-time engagement line, once per traced shape."""
    key = (mode, token_count, count, rows, window)
    if key in _BOUNDED_SEEN:
        return
    _BOUNDED_SEEN.add(key)
    from vllm_torchtpu.logger import init_logger

    init_logger(__name__).info(
        "PLE_DECODE_BOUNDED=%d traced: %d tokens, history for %d of %d "
        "request rows (window %d)%s",
        mode,
        token_count,
        rows,
        count,
        window,
        ", static windows" if mode >= 2 and token_count == rows * window else "",
    )


_UNIFORM_SEEN: set = set()


def uniform_cond_enabled() -> bool:
    """VLLM_TPU_PLE_UNIFORM_COND: device-side uniform-window choice."""
    return bool(envs.VLLM_TPU_PLE_UNIFORM_COND)


def window_write_enabled() -> bool:
    """VLLM_TPU_PLE_WINDOW_WRITE: direct extended-window checkpoint DMA."""
    return bool(envs.VLLM_TPU_PLE_WINDOW_WRITE)


def spec_ring_fold_enabled() -> bool:
    """VLLM_TPU_PLE_SPEC_RING_FOLD: ring-pipelined in-VMEM speculative PLE fold."""
    return bool(envs.VLLM_TPU_PLE_SPEC_RING_FOLD)


def uniform_window_pred(starts: jax.Array, rows: int, window: int) -> jax.Array:
    """True iff every token sits in one of the L <= rows leading rows, each
    holding exactly ``window`` tokens."""
    lengths = starts[1:] - starts[:-1]
    live = starts[-1] // window
    lead = jnp.arange(lengths.shape[0], dtype=starts.dtype) < live
    lead_ok = jnp.all(jnp.where(lead, lengths == window, True))
    tail_ok = jnp.all(jnp.where(lead, True, lengths == 0))
    return (live <= rows) & lead_ok & tail_ok


def _note_uniform(
    kind: str, token_count: int, count: int, rows: int, window: int, why: str = ""
) -> None:
    """Trace-time engagement line, once per traced shape and kind."""
    key = (kind, token_count, count, rows, window, why)
    if key in _UNIFORM_SEEN:
        return
    _UNIFORM_SEEN.add(key)
    from vllm_torchtpu.logger import init_logger

    if kind == "cond":
        init_logger(__name__).info(
            "q38 PLE-UNIFORM-COND traced: %d tokens, device-side cond between the "
            "uniform path (%d of %d request rows, window %d, static slices) and "
            "the stock path",
            token_count,
            rows,
            count,
            window,
        )
    else:
        init_logger(__name__).info(
            "q38 PLE-UNIFORM-COND static fallback: %d tokens, %d request rows, "
            "window %d (%s); stock path, no cond",
            token_count,
            count,
            window,
            why,
        )


def pooled_short_conv_speculative(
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
    state_len: int,
    bounded: int = 0,
    fold: bool = False,
    interpret: bool = False,
) -> tuple[jax.Array, jax.Array]:
    """PLE history with per-position checkpoints for speculative verification.

    Mirrors the pooled GDN state contract. ``read_ids`` is each request's
    checkpoint of its last accepted token (``ckpt_ids[r, read_offset]``).
    Windowed requests (decodes and verify windows, the runner's leading
    segment) write the history after chunk token ``t`` to ``ckpt_ids[r, t]``,
    so the next step resumes from whichever token was accepted last. Other
    requests (prefill/mixed) write their final history to ``ckpt_ids[r, 0]``,
    which is where a read offset of zero points.
    """
    channels = x.shape[-1]
    count, window = ckpt_ids.shape
    token_path = x.shape[0] <= count * window
    if (
        not bounded
        and spec_ring_fold_enabled()
        and not getattr(envs, "VLLM_TPU_PLE_SKIP_IDLE_ROWS", False)
        and window > 0
        and x.shape[0] % window == 0
    ):
        from . import ple_spec_ring_fold

        token_count = x.shape[0]
        rows = token_count // window
        if 0 < rows <= count and ple_spec_ring_fold.ring_fold_applies(
            pool,
            x,
            weight,
            rows=rows,
            window=window,
            dilation=dilation,
            state_len=state_len,
        ):
            starts_t, ids_t, initial_t, read_ids_t, ckpt_ids_t, windowed_t = (
                step_request_rows(
                    token_count, starts, ids, initial, read_ids, ckpt_ids, windowed
                )
            )
            count_t = ckpt_ids_t.shape[0]
            pred = (
                (starts_t[0] == 0)
                & (starts_t[-1] % window == 0)
                & uniform_window_pred(starts_t, rows, window)
            )

            def ring_fold_window(pool_arg):
                return ple_spec_ring_fold.uniform_window_conv_ring_fold(
                    x,
                    weight,
                    pool_arg,
                    starts_t[: rows + 1],
                    ids_t[:rows],
                    initial_t[:rows],
                    read_ids_t[:rows],
                    ckpt_ids_t[:rows],
                    windowed_t[:rows],
                    dilation=dilation,
                    interpret=interpret,
                )

            def stock_fallback(pool_arg):
                lengths = starts_t[1:] - starts_t[:-1]
                active = (ids_t > 0) & (lengths > 0)
                history = read_region(
                    pool_arg,
                    read_ids_t,
                    elements=state_len * channels,
                    dtype=jnp.bfloat16,
                ).reshape(count_t, state_len, channels)
                slots = jnp.where(active, jnp.arange(count_t, dtype=jnp.int32), -1)
                output, _final = short_conv(
                    x,
                    weight,
                    history,
                    starts_t,
                    slots,
                    initial_t,
                    dilation=dilation,
                    request_owned_history=True,
                )
                values, targets = token_checkpoints(
                    x, history, starts_t, initial_t, active, ckpt_ids_t, windowed_t
                )
                return (
                    write_region(pool_arg, values, targets, interpret=interpret),
                    output,
                )

            return jax.lax.cond(pred, ring_fold_window, stock_fallback, pool)
    if not bounded and uniform_cond_enabled():
        token_count = x.shape[0]
        rows = token_count // window
        why = (
            "VLLM_TPU_PLE_SKIP_IDLE_ROWS"
            if getattr(envs, "VLLM_TPU_PLE_SKIP_IDLE_ROWS", False)
            else "T % window != 0"
            if token_count % window
            else "state_len != (taps - 1) * dilation"
            if state_len != (weight.shape[-1] - 1) * dilation
            else "request path (T // window > rows)"
            if not 0 < rows <= count
            else ""
        )
        if why:
            _note_uniform("fallback", token_count, count, rows, window, why)
        else:
            starts, ids, initial, read_ids, ckpt_ids, windowed = step_request_rows(
                token_count, starts, ids, initial, read_ids, ckpt_ids, windowed
            )
            count = ckpt_ids.shape[0]
            _note_uniform("cond", token_count, count, rows, window)
            pred = uniform_window_pred(starts, rows, window)

            if (window_write_enabled() or window_ring_enabled()) and _can_write_window(
                pool, state_len, channels, x.dtype
            ):

                def uniform_window(pool_arg):
                    history = read_region(
                        pool_arg,
                        read_ids[:rows],
                        elements=state_len * channels,
                        dtype=jnp.bfloat16,
                    ).reshape(rows, state_len, channels)
                    output, extended, targets = _uniform_window_conv_extended(
                        x,
                        weight,
                        history,
                        starts[: rows + 1],
                        ids[:rows],
                        initial[:rows],
                        ckpt_ids[:rows],
                        windowed[:rows],
                        dilation=dilation,
                    )
                    if window_ring_enabled():
                        written = write_region_window_ring(
                            pool_arg,
                            extended,
                            targets,
                            state_len=state_len,
                            depth=max(16, wrdefer_depth()),
                        )
                    else:
                        written = write_region_window(
                            pool_arg,
                            extended,
                            targets,
                            state_len=state_len,
                        )
                    return written, output

                def stock_window(pool_arg):
                    lengths = starts[1:] - starts[:-1]
                    active = (ids > 0) & (lengths > 0)
                    history = read_region(
                        pool_arg,
                        read_ids,
                        elements=state_len * channels,
                        dtype=jnp.bfloat16,
                    ).reshape(count, state_len, channels)
                    slots = jnp.where(
                        active, jnp.arange(count, dtype=jnp.int32), -1
                    )
                    output, _final = short_conv(
                        x,
                        weight,
                        history,
                        starts,
                        slots,
                        initial,
                        dilation=dilation,
                        request_owned_history=True,
                    )
                    values, targets = token_checkpoints(
                        x, history, starts, initial, active, ckpt_ids, windowed
                    )
                    return write_region(pool_arg, values, targets), output

                return jax.lax.cond(pred, uniform_window, stock_window, pool)

            def uniform(_):
                history = read_region(
                    pool,
                    read_ids[:rows],
                    elements=state_len * channels,
                    dtype=jnp.bfloat16,
                ).reshape(rows, state_len, channels)
                return uniform_window_conv(
                    x,
                    weight,
                    history,
                    starts[: rows + 1],
                    ids[:rows],
                    initial[:rows],
                    ckpt_ids[:rows],
                    windowed[:rows],
                    dilation=dilation,
                )

            def stock(_):
                lengths = starts[1:] - starts[:-1]
                active = (ids > 0) & (lengths > 0)
                history = read_region(
                    pool,
                    read_ids,
                    elements=state_len * channels,
                    dtype=jnp.bfloat16,
                ).reshape(count, state_len, channels)
                slots = jnp.where(active, jnp.arange(count, dtype=jnp.int32), -1)
                output, _final = short_conv(
                    x,
                    weight,
                    history,
                    starts,
                    slots,
                    initial,
                    dilation=dilation,
                    request_owned_history=True,
                )
                values, targets = token_checkpoints(
                    x, history, starts, initial, active, ckpt_ids, windowed
                )
                return output, values, targets

            output, values, targets = jax.lax.cond(pred, uniform, stock, None)
            return write_region(pool, values, targets), output
    if bounded and token_path:
        rows = bounded_request_rows(x.shape[0], count, window)
        _note_bounded(bounded, x.shape[0], count, rows, window)
        starts, ids, initial = starts[: rows + 1], ids[:rows], initial[:rows]
        read_ids, ckpt_ids, windowed = read_ids[:rows], ckpt_ids[:rows], windowed[:rows]
        count = rows
        if spec_ring_fold_enabled():
            from . import ple_spec_ring_fold

            if ple_spec_ring_fold.ring_fold_applies(
                pool,
                x,
                weight,
                rows=count,
                window=window,
                dilation=dilation,
                state_len=state_len,
            ):
                return ple_spec_ring_fold.uniform_window_conv_ring_fold(
                    x,
                    weight,
                    pool,
                    starts,
                    ids,
                    initial,
                    read_ids,
                    ckpt_ids,
                    windowed,
                    dilation=dilation,
                    interpret=interpret,
                )
        if fold:
            from . import ple_d14_fold

            if ple_d14_fold.fold_applies(
                pool, x, weight, ckpt_ids, dilation=dilation, state_len=state_len
            ):
                return ple_d14_fold.uniform_window_conv_fold(
                    x,
                    weight,
                    pool,
                    starts,
                    ids,
                    initial,
                    read_ids,
                    ckpt_ids,
                    windowed,
                    dilation=dilation,
                )
        if (
            bounded >= 2
            and x.shape[0] == rows * window
            and state_len == (weight.shape[-1] - 1) * dilation
        ):
            history = read_region(
                pool, read_ids, elements=state_len * channels, dtype=jnp.bfloat16
            ).reshape(count, state_len, channels)
            if (window_write_enabled() or window_ring_enabled()) and _can_write_window(
                pool, state_len, channels, x.dtype
            ):
                output, extended, targets = _uniform_window_conv_extended(
                    x,
                    weight,
                    history,
                    starts,
                    ids,
                    initial,
                    ckpt_ids,
                    windowed,
                    dilation=dilation,
                )
                if window_ring_enabled():
                    written = write_region_window_ring(
                        pool,
                        extended,
                        targets,
                        state_len=state_len,
                        depth=max(16, wrdefer_depth()),
                    )
                else:
                    written = write_region_window(
                        pool, extended, targets, state_len=state_len
                    )
                return written, output
            output, values, targets = uniform_window_conv(
                x,
                weight,
                history,
                starts,
                ids,
                initial,
                ckpt_ids,
                windowed,
                dilation=dilation,
            )
            return write_region(pool, values, targets), output
    lengths = starts[1:] - starts[:-1]
    active = (ids > 0) & (lengths > 0)
    history = read_region(
        pool, read_ids, elements=state_len * channels, dtype=jnp.bfloat16
    ).reshape(count, state_len, channels)
    slots = jnp.where(active, jnp.arange(count, dtype=jnp.int32), -1)
    output, final = short_conv(
        x,
        weight,
        history,
        starts,
        slots,
        initial,
        dilation=dilation,
        request_owned_history=True,
    )
    if token_path:
        values, targets = token_checkpoints(
            x, history, starts, initial, active, ckpt_ids, windowed
        )
    else:
        values, targets = request_checkpoints(
            x, history, final, starts, initial, active, ckpt_ids, windowed
        )
    pool = write_region(pool, values, targets)
    return pool, output


def request_checkpoints(x, history, final, starts, initial, active, ckpt_ids, windowed):
    """(values, targets) for every (request, window position) pair."""
    count, window = ckpt_ids.shape
    lengths = starts[1:] - starts[:-1]
    per_token = speculative_history_windows(x, history, starts, initial, window)
    steps = jnp.arange(window, dtype=jnp.int32)[None]
    # Non-windowed requests keep only their final history, in checkpoint 0.
    values = jnp.where(
        windowed[:, None, None, None],
        per_token,
        jnp.broadcast_to(final[:, None], per_token.shape),
    )
    write = active[:, None] & jnp.where(
        windowed[:, None], steps < lengths[:, None], steps == 0
    )
    targets = jnp.where(write, ckpt_ids, 0).reshape(-1)
    return values.reshape(count * window, -1), targets


def token_checkpoints(x, history, starts, initial, active, ckpt_ids, windowed):
    """The same written (target, value) pairs as `request_checkpoints`, one row per
    token.

    A checkpoint is the window ending at one chunk token, so decode and verify
    buckets (T <= count * window) build T rows instead of count * window.
    Windowed tokens past the window are dropped as before; a non-windowed
    request writes its last token's window (its final history) to column 0.
    """
    token_count = x.shape[0]
    count, window = ckpt_ids.shape
    state_len = history.shape[1]
    lengths = starts[1:] - starts[:-1]
    t = jnp.arange(token_count, dtype=jnp.int32)
    req = jnp.minimum(jnp.sum(t[:, None] >= starts[None, 1:], axis=1), count - 1)
    first = request_rows(starts[:-1], req)
    rel = t - first
    positions = (
        rel[:, None] + 1 - state_len + jnp.arange(state_len, dtype=jnp.int32)[None]
    )
    # A row gather from the flat [count * state_len, channels] history: indexing
    # the 3-D history by (request, position) made XLA relayout it and gather
    # slowly (whole call at 16 tokens on v7x: 54 -> 27 us).
    clipped = jnp.clip(positions + state_len, 0, state_len - 1)
    if history_row_kernel_enabled():
        past = gather_history_rows(history, req[:, None] * state_len + clipped)
    else:
        past = history.reshape(count * state_len, -1)[
            req[:, None] * state_len + clipped
        ]
    past = jnp.where(request_rows(initial, req)[:, None, None], past, 0)
    current = x[jnp.clip(first[:, None] + positions, 0, max(token_count - 1, 0))]
    values = jnp.where((positions >= 0)[..., None], current, past.astype(x.dtype))
    win = request_rows(windowed, req)
    write = (
        (t < starts[-1])
        & request_rows(active, req)
        & jnp.where(win, rel < window, rel == request_rows(lengths, req) - 1)
    )
    column = jnp.where(win, jnp.clip(rel, 0, window - 1), 0)
    targets = jnp.where(write, request_rows(ckpt_ids, req, column), 0)
    return values.reshape(token_count, -1), targets


def _uniform_window_conv_extended(
    x, weight, history, starts, ids, initial, ckpt_ids, windowed, *, dilation
):
    """``short_conv`` plus ``extended`` window state & targets for a uniform bucket."""
    token_count, channels = x.shape
    count, window = ckpt_ids.shape
    state_len = history.shape[1]
    taps = weight.shape[-1]
    assert token_count == count * window, (token_count, count, window)
    assert state_len == (taps - 1) * dilation, (state_len, taps, dilation)
    lengths = starts[1:] - starts[:-1]
    active = (ids > 0) & (lengths > 0)
    past = jnp.where(initial[:, None, None], history, jnp.zeros((), history.dtype))
    extended = jnp.concatenate(
        [past.astype(x.dtype), x.reshape(count, window, channels)], axis=1
    )
    accum = jnp.zeros((token_count, channels), jnp.float32)
    for tap in range(taps):
        value = extended[:, tap * dilation : tap * dilation + window].reshape(
            token_count, channels
        )
        accum = accum + value.astype(jnp.float32) * weight[:, tap].astype(jnp.float32)
    pre = _bf16(accum)
    output = _bf16(jax.nn.silu(pre.astype(jnp.float32)))
    t = jnp.arange(token_count, dtype=jnp.int32)
    req = t // window
    rel = t % window
    valid = (t < starts[-1]) & active[req]
    output = jnp.where(valid[:, None], output, 0)

    win = windowed[req]
    write = valid & jnp.where(win, rel < window, rel == lengths[req] - 1)
    column = jnp.where(win, jnp.clip(rel, 0, window - 1), 0)
    targets = jnp.where(write, ckpt_ids[req, column], 0)
    return output, extended, targets


def uniform_window_conv(
    x, weight, history, starts, ids, initial, ckpt_ids, windowed, *, dilation
):
    """``short_conv`` plus ``token_checkpoints`` for a uniform-window bucket."""
    token_count, channels = x.shape
    _count, window = ckpt_ids.shape
    state_len = history.shape[1]
    output, extended, targets = _uniform_window_conv_extended(
        x, weight, history, starts, ids, initial, ckpt_ids, windowed, dilation=dilation
    )
    values = jnp.stack(
        [extended[:, j + 1 : j + 1 + state_len] for j in range(window)], axis=1
    ).reshape(token_count, state_len * channels)
    return output, values, targets


def step_request_rows(token_count, starts, ids, initial, read_ids, ckpt_ids, windowed):
    """Cut per-request inputs to the rows a step of ``token_count`` tokens can use."""
    count = ckpt_ids.shape[0]
    if not 0 < token_count < count:
        return starts, ids, initial, read_ids, ckpt_ids, windowed
    n = token_count
    return (
        starts[: n + 1],
        ids[:n],
        initial[:n],
        read_ids[:n],
        ckpt_ids[:n],
        windowed[:n],
    )


_write_region_stock = write_region
_WRDEFER_SEEN: set = set()


def wrdefer_depth() -> int:
    """``VLLM_TPU_PLE_WRDEFER``: checkpoint DMAs kept in flight (0 = stock writer)."""
    return int(envs.VLLM_TPU_PLE_WRDEFER or "0")


def write_region(pool, values, ids, *, tok0=0, interpret=False):
    """Write unique positive manager IDs; idle/null IDs leave all bytes intact."""
    depth = wrdefer_depth()
    if window_ring_enabled():
        depth = max(16, depth)
    if depth:
        return write_region_ring(
            pool, values, ids, tok0=tok0, depth=depth, interpret=interpret
        )
    return _write_region_stock(pool, values, ids, tok0=tok0, interpret=interpret)


def _note_wrdefer(count: int, ntok: int, depth: int) -> None:
    """Trace-time engagement line, once per traced (rows, region, depth)."""
    key = (count, ntok, depth)
    if key in _WRDEFER_SEEN:
        return
    _WRDEFER_SEEN.add(key)
    from vllm_torchtpu.logger import init_logger

    init_logger(__name__).info(
        "PLE-WRDEFER traced: %d rows x %d pool tokens, %d checkpoint DMAs in flight",
        count,
        ntok,
        depth,
    )


def _when(condition):
    """``pl.when`` accepting a static Python bool."""
    if isinstance(condition, bool):
        return (lambda f: f()) if condition else (lambda f: None)
    return pl.when(condition)


def write_region_ring(pool, values, ids, *, tok0=0, depth=4, interpret=False):
    """``write_region`` with ``depth`` checkpoint DMAs in flight."""
    count, elements = values.shape
    ntok, rows = region_rows(pool, elements, values.dtype)
    assert tok0 + ntok <= pool.shape[1], "state region exceeds its manager page"
    if count == 0:
        return pool
    lanes = pool.shape[-1]
    payload = tuple(pool.shape[2:])
    if window_ring_enabled():
        slot_bytes = (
            rows * lanes * jnp.dtype(values.dtype).itemsize
            + ntok * math.prod(payload) * jnp.dtype(pool.dtype).itemsize
        )
        max_vmem_depth = max(4, (8 << 20) // max(1, slot_bytes))
        depth = min(int(depth), max_vmem_depth)
    depth = max(1, min(int(depth), count))
    if rows * lanes > elements:
        values = jnp.pad(values, ((0, 0), (0, rows * lanes - elements)))
    values = values.reshape(count, rows, lanes)
    _note_wrdefer(count, ntok, depth)

    def kernel(indices, source, old, target, staged, encoded, rsem, wsem):
        def read(i, slot):
            return pltpu.make_async_copy(source.at[i], staged.at[slot], rsem.at[slot])

        def write(i, slot):
            return pltpu.make_async_copy(
                encoded.at[slot],
                target.at[indices[i], pl.ds(tok0, ntok)],
                wsem.at[slot],
            )

        def row(i, slot):
            @_when(i >= depth)
            def _():
                @pl.when(indices[i - depth] > 0)
                def _():
                    write(i - depth, slot).wait()

            @pl.when(indices[i] > 0)
            def _():
                read(i, slot).wait()
                typed_ldst.store_typed(encoded.at[slot], staged[slot])
                write(i, slot).start()

            @_when(i + depth < count)
            def _():
                @pl.when(indices[i + depth] > 0)
                def _():
                    read(i + depth, slot).start()

        for i in range(depth):

            @pl.when(indices[i] > 0)
            def _(*, i=i):
                read(i, i).start()

        def chunk(c, carry):
            for slot in range(depth):
                row(c * depth + slot, slot)
            return carry

        full = count // depth
        jax.lax.fori_loop(0, full, chunk, 0)
        for slot in range(count - full * depth):
            row(full * depth + slot, slot)
        for i in range(count - depth, count):

            @pl.when(indices[i] > 0)
            def _(*, i=i):
                write(i, i % depth).wait()

    return pl.pallas_call(
        kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(1,),
            in_specs=[
                pl.BlockSpec(memory_space=pltpu.HBM),
                pl.BlockSpec(memory_space=pltpu.HBM),
            ],
            out_specs=pl.BlockSpec(memory_space=pltpu.HBM),
            scratch_shapes=[
                pltpu.VMEM((depth, rows, lanes), values.dtype),
                pltpu.VMEM((depth, ntok) + payload, pool.dtype),
                pltpu.SemaphoreType.DMA((depth,)),
                pltpu.SemaphoreType.DMA((depth,)),
            ],
        ),
        out_shape=jax.ShapeDtypeStruct(pool.shape, pool.dtype),
        input_output_aliases={2: 0},
        interpret=interpret,
        name="q38_ple_wrdefer",
    )(ids, values, pool)


_CS_SEEN: set = set()
CS_READ_ROWS = 4


def channel_shard_streams() -> int:
    """``VLLM_TPU_PLE_CHANNEL_SHARD``: HC streams split across TP ranks (0 = off)."""
    return int(envs.VLLM_TPU_PLE_CHANNEL_SHARD or "0")


def stream_geometry(pool, channels: int, streams: int) -> tuple[int, int, int]:
    """(row_tokens, stream_tokens, stream_rows) of a [state_len, channels] BF16
    region."""
    token_bytes = math.prod(pool.shape[2:]) * jnp.dtype(pool.dtype).itemsize
    lanes = pool.shape[-1]
    row_bytes = channels * 2
    if (
        channels % streams
        or row_bytes % (token_bytes * streams)
        or token_bytes % (lanes * 2)
    ):
        raise ValueError(
            f"PLE-CS: {channels} BF16 channels in {streams} streams are not whole "
            f"{token_bytes}-byte pool tokens of {lanes} lanes"
        )
    row_tokens = row_bytes // token_bytes
    stream_tokens = row_tokens // streams
    stream_rows = stream_tokens * token_bytes // (lanes * 2)
    assert stream_rows * lanes == channels // streams, (
        stream_rows,
        lanes,
        channels,
        streams,
    )
    return row_tokens, stream_tokens, stream_rows


def read_region_stream(
    pool, ids, stream, *, state_len, channels, streams, selected=None
):
    """``[len(ids), state_len, channels // streams]`` BF16 for one stream slice."""
    count = ids.shape[0]
    row_tokens, stream_tokens, stream_rows = stream_geometry(pool, channels, streams)
    assert state_len * row_tokens <= pool.shape[1], (
        "state region exceeds its manager page"
    )
    lanes = pool.shape[-1]
    payload = tuple(pool.shape[2:])
    if count == 0:
        return jnp.zeros((0, state_len, channels // streams), jnp.bfloat16)
    per = min(CS_READ_ROWS, count)
    padded = pl.cdiv(count, per) * per
    blocks = jnp.pad(jnp.maximum(ids, 0).astype(jnp.int32), (0, padded - count))
    sel = (
        jnp.ones((count,), jnp.int32)
        if selected is None
        else selected.astype(jnp.int32)
    )
    sel = jnp.pad(sel, (0, padded - count))

    def kernel(blocks_ref, sel_ref, stream_ref, source, out, staged, sem):
        base = pl.program_id(0) * per
        first = stream_ref[0] * stream_tokens

        def copy(j, w):
            return pltpu.make_async_copy(
                source.at[
                    blocks_ref[base + j], pl.ds(w * row_tokens + first, stream_tokens)
                ],
                staged.at[j, w],
                sem,
            )

        for j in range(per):

            @pl.when(sel_ref[base + j] > 0)
            def _(*, j=j):
                for w in range(state_len):
                    copy(j, w).start()

        for j in range(per):

            @pl.when(sel_ref[base + j] > 0)
            def _(*, j=j):
                for w in range(state_len):
                    copy(j, w).wait()

        for j in range(per):

            @pl.when(sel_ref[base + j] > 0)
            def _(*, j=j):
                for w in range(state_len):
                    out[j, w] = typed_ldst.load_typed(
                        staged.at[j, w], view_dtype=jnp.bfloat16
                    )

            @pl.when(sel_ref[base + j] <= 0)
            def _(*, j=j):
                out[j] = jnp.zeros((state_len, stream_rows, lanes), jnp.bfloat16)

    values = pl.pallas_call(
        kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=3,
            grid=(padded // per,),
            in_specs=[pl.BlockSpec(memory_space=pltpu.HBM)],
            out_specs=pl.BlockSpec(
                (per, state_len, stream_rows, lanes), lambda i, *_: (i, 0, 0, 0)
            ),
            scratch_shapes=[
                pltpu.VMEM((per, state_len, stream_tokens) + payload, pool.dtype),
                pltpu.SemaphoreType.DMA,
            ],
        ),
        out_shape=jax.ShapeDtypeStruct(
            (padded, state_len, stream_rows, lanes), jnp.bfloat16
        ),
        name="q38_ple_cs_read",
    )(blocks, sel, stream.astype(jnp.int32).reshape(1), pool)
    return values[:count].reshape(count, state_len, stream_rows * lanes)


def write_region_stream(pool, values, ids, stream, *, state_len, channels, streams):
    """Write one stream's tokens of each id's history region."""
    count, elements = values.shape
    row_tokens, stream_tokens, stream_rows = stream_geometry(pool, channels, streams)
    lanes = pool.shape[-1]
    assert elements == state_len * stream_rows * lanes, (
        elements,
        state_len,
        stream_rows,
    )
    assert state_len * row_tokens <= pool.shape[1], (
        "state region exceeds its manager page"
    )
    if count == 0:
        return pool
    payload = tuple(pool.shape[2:])
    values = values.reshape(count, state_len, stream_rows, lanes)
    stream = stream.astype(jnp.int32).reshape(1)

    def kernel(indices, stream_ref, source, old, target):
        target_id = indices[pl.program_id(0)]

        @pl.when(target_id > 0)
        def store():
            first = stream_ref[0] * stream_tokens

            def copy(encoded, semaphore):
                def dma(w):
                    return pltpu.make_async_copy(
                        encoded.at[w],
                        target.at[
                            target_id, pl.ds(w * row_tokens + first, stream_tokens)
                        ],
                        semaphore,
                    )

                for w in range(state_len):
                    typed_ldst.store_typed(encoded.at[w], source[0, w])
                for w in range(state_len):
                    dma(w).start()
                for w in range(state_len):
                    dma(w).wait()

            pl.run_scoped(
                copy,
                pltpu.VMEM((state_len, stream_tokens) + payload, pool.dtype),
                pltpu.SemaphoreType.DMA,
            )

    block = (1, state_len, stream_rows, lanes)
    return pl.pallas_call(
        kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=2,
            grid=(count,),
            in_specs=[
                pl.BlockSpec(block, lambda i, indices, st: (i, 0, 0, 0)),
                pl.BlockSpec(memory_space=pltpu.HBM),
            ],
            out_specs=pl.BlockSpec(memory_space=pltpu.HBM),
        ),
        out_shape=jax.ShapeDtypeStruct(pool.shape, pool.dtype),
        input_output_aliases={3: 0},
        name="q38_ple_cs_write",
    )(ids, stream, values, pool)


def write_region_stream_ring(
    pool, values, ids, stream, *, state_len, channels, streams, depth=4
):
    """``write_region_stream`` with ``depth`` rows of checkpoint DMAs in flight."""
    count, elements = values.shape
    row_tokens, stream_tokens, stream_rows = stream_geometry(pool, channels, streams)
    lanes = pool.shape[-1]
    assert elements == state_len * stream_rows * lanes, (
        elements,
        state_len,
        stream_rows,
    )
    assert state_len * row_tokens <= pool.shape[1], (
        "state region exceeds its manager page"
    )
    if count == 0:
        return pool
    depth = max(1, min(int(depth), count))
    payload = tuple(pool.shape[2:])
    values = values.reshape(count, state_len, stream_rows, lanes)
    stream = stream.astype(jnp.int32).reshape(1)

    def kernel(indices, stream_ref, source, old, target, staged, encoded, rsem, wsem):
        first = stream_ref[0] * stream_tokens

        def read(i, slot):
            return pltpu.make_async_copy(source.at[i], staged.at[slot], rsem.at[slot])

        def write(i, slot, w):
            return pltpu.make_async_copy(
                encoded.at[slot, w],
                target.at[indices[i], pl.ds(w * row_tokens + first, stream_tokens)],
                wsem.at[slot],
            )

        def wait_writes(i, slot):
            for w in range(state_len):
                write(i, slot, w).wait()

        def row(i, slot):
            @_when(i >= depth)
            def _():
                @pl.when(indices[i - depth] > 0)
                def _():
                    wait_writes(i - depth, slot)

            @pl.when(indices[i] > 0)
            def _():
                read(i, slot).wait()
                for w in range(state_len):
                    typed_ldst.store_typed(encoded.at[slot, w], staged[slot, w])
                for w in range(state_len):
                    write(i, slot, w).start()

            @_when(i + depth < count)
            def _():
                @pl.when(indices[i + depth] > 0)
                def _():
                    read(i + depth, slot).start()

        for i in range(depth):

            @pl.when(indices[i] > 0)
            def _(*, i=i):
                read(i, i).start()

        def chunk(c, carry):
            for slot in range(depth):
                row(c * depth + slot, slot)
            return carry

        full = count // depth
        jax.lax.fori_loop(0, full, chunk, 0)
        for slot in range(count - full * depth):
            row(full * depth + slot, slot)
        for i in range(count - depth, count):

            @pl.when(indices[i] > 0)
            def _(*, i=i):
                wait_writes(i, i % depth)

    return pl.pallas_call(
        kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=2,
            grid=(1,),
            in_specs=[
                pl.BlockSpec(memory_space=pltpu.HBM),
                pl.BlockSpec(memory_space=pltpu.HBM),
            ],
            out_specs=pl.BlockSpec(memory_space=pltpu.HBM),
            scratch_shapes=[
                pltpu.VMEM((depth, state_len, stream_rows, lanes), values.dtype),
                pltpu.VMEM((depth, state_len, stream_tokens) + payload, pool.dtype),
                pltpu.SemaphoreType.DMA((depth,)),
                pltpu.SemaphoreType.DMA((depth,)),
            ],
        ),
        out_shape=jax.ShapeDtypeStruct(pool.shape, pool.dtype),
        input_output_aliases={3: 0},
        name="q38_ple_cs_wrdefer",
    )(ids, stream, values, pool)


def write_region_stream_any(pool, values, ids, stream, **geometry):
    """Select ring or stock stream writer according to ``VLLM_TPU_PLE_WRDEFER``."""
    depth = wrdefer_depth()
    if depth:
        return write_region_stream_ring(
            pool, values, ids, stream, depth=depth, **geometry
        )
    return write_region_stream(pool, values, ids, stream, **geometry)


def _cs_inputs(x, weight, rank, streams, split):
    """Slice (x, weight) to stream ``rank // split`` and return ``(xs, ws, stream,
    part)``."""
    width = x.shape[-1] // streams
    r = rank.astype(jnp.int32).reshape(-1)[0]
    stream, part = r // split, r % split
    xs = jax.lax.dynamic_slice_in_dim(x, stream * width, width, axis=1)
    ws = jax.lax.dynamic_slice_in_dim(weight, stream * width, width, axis=0)
    return xs, ws, stream.reshape(1), part


def _cs_piece(output, part, split):
    """Return this rank's all-gather piece of its stream's output."""
    if split == 1:
        return output
    width = output.shape[-1] // split
    return jax.lax.dynamic_slice_in_dim(output, part * width, width, axis=1)


def _note_cs(kind, token_count, count, channels, streams, split) -> None:
    """Trace-time engagement line, once per traced shape and kind."""
    depth = wrdefer_depth()
    key = (kind, token_count, count, channels, streams, split, depth)
    if key in _CS_SEEN:
        return
    _CS_SEEN.add(key)
    from vllm_torchtpu.logger import init_logger

    init_logger(__name__).info(
        "PLE-CS traced: %s, %d tokens, %d request rows, stream of %d of %d channels, "
        "all-gather piece %d channels, writer %s",
        kind,
        token_count,
        count,
        channels // streams,
        channels,
        channels // (streams * split),
        f"ring depth {depth}" if depth else "stock",
    )


def pooled_short_conv_cs(
    x: jax.Array,
    weight: jax.Array,
    pool: jax.Array,
    starts: jax.Array,
    ids: jax.Array,
    initial: jax.Array,
    rank: jax.Array,
    *,
    dilation: int,
    state_len: int,
    streams: int,
    split: int,
) -> tuple[jax.Array, jax.Array]:
    """``pooled_short_conv`` on stream ``rank // split``
    (``VLLM_TPU_PLE_CHANNEL_SHARD``)."""
    channels = x.shape[-1]
    xs, ws, stream, part = _cs_inputs(x, weight, rank, streams, split)
    geometry = dict(state_len=state_len, channels=channels, streams=streams)
    _note_cs("pooled", x.shape[0], len(ids), channels, streams, split)
    history = read_region_stream(pool, ids, stream, **geometry)
    active = (ids > 0) & (starts[1:] > starts[:-1])
    slots = jnp.where(active, jnp.arange(len(ids), dtype=jnp.int32), -1)
    output, updated = short_conv(
        xs,
        ws,
        history,
        starts,
        slots,
        initial,
        dilation=dilation,
        request_owned_history=True,
    )
    pool = write_region_stream_any(
        pool,
        updated.reshape(len(ids), -1),
        jnp.where(active, ids, 0),
        stream,
        **geometry,
    )
    return pool, _cs_piece(output, part, split)


def pooled_short_conv_speculative_cs(
    x: jax.Array,
    weight: jax.Array,
    pool: jax.Array,
    starts: jax.Array,
    ids: jax.Array,
    initial: jax.Array,
    read_ids: jax.Array,
    ckpt_ids: jax.Array,
    windowed: jax.Array,
    rank: jax.Array,
    *,
    dilation: int,
    state_len: int,
    streams: int,
    split: int,
) -> tuple[jax.Array, jax.Array]:
    """``pooled_short_conv_speculative`` on stream ``rank // split``."""
    channels = x.shape[-1]
    xs, ws, stream, part = _cs_inputs(x, weight, rank, streams, split)
    starts, ids, initial, read_ids, ckpt_ids, windowed = step_request_rows(
        x.shape[0], starts, ids, initial, read_ids, ckpt_ids, windowed
    )
    count, window = ckpt_ids.shape
    lengths = starts[1:] - starts[:-1]
    active = (ids > 0) & (lengths > 0)
    geometry = dict(state_len=state_len, channels=channels, streams=streams)
    token_path = x.shape[0] <= count * window
    _note_cs(
        "speculative token path" if token_path else "speculative request path",
        x.shape[0],
        count,
        channels,
        streams,
        split,
    )
    history = read_region_stream(pool, read_ids, stream, **geometry)
    slots = jnp.where(active, jnp.arange(count, dtype=jnp.int32), -1)
    output, final = short_conv(
        xs,
        ws,
        history,
        starts,
        slots,
        initial,
        dilation=dilation,
        request_owned_history=True,
    )
    if token_path:
        values, targets = token_checkpoints(
            xs, history, starts, initial, active, ckpt_ids, windowed
        )
    else:
        values, targets = request_checkpoints(
            xs, history, final, starts, initial, active, ckpt_ids, windowed
        )
    pool = write_region_stream_any(pool, values, targets, stream, **geometry)
    return pool, _cs_piece(output, part, split)
