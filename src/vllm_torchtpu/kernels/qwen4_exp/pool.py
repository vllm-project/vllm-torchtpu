# SPDX-License-Identifier: Apache-2.0
"""Typed state regions in Qwen4Exp's native attention-shaped pool.

Only requested regions cross HBM. Type reinterpretation and lane reshaping
take place inside Pallas; the persistent pool never gets a typed XLA view.
"""

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels import pool_adapters, typed_ldst
from vllm_torchtpu.kernels.qwen4_exp.cache_regions import region_rows
from vllm_torchtpu.kernels.qwen4_exp.ple import request_rows, short_conv
from vllm_torchtpu.megakernel_runtime.qwen38_glue_cuts import glue_cut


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


def write_region(pool, values, ids, *, tok0=0):
    """Write unique positive manager IDs; idle/null IDs leave all bytes intact.

    VLLM_TPU_GLUE_CUTS=wrdma: each grid step stages a group of rows, starts all of
    their DMAs and then waits for them, so the row copies overlap.
    """
    if not glue_cut("wrdma"):
        return _write_region_rowwise(pool, values, ids, tok0=tok0)
    count, elements = values.shape
    ntok, rows = region_rows(pool, elements, values.dtype)
    assert tok0 + ntok <= pool.shape[1], "state region exceeds its manager page"
    lanes = pool.shape[-1]
    values = jnp.pad(values, ((0, 0), (0, rows * lanes - elements))).reshape(
        count, rows, lanes
    )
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
    )(ids, values, pool)


def _write_region_rowwise(pool, values, ids, *, tok0=0):
    """`write_region` with one row per grid step (the default)."""
    count, elements = values.shape
    ntok, rows = region_rows(pool, elements, values.dtype)
    assert tok0 + ntok <= pool.shape[1], "state region exceeds its manager page"
    lanes = pool.shape[-1]
    values = jnp.pad(values, ((0, 0), (0, rows * lanes - elements))).reshape(
        count, rows, lanes
    )
    payload = tuple(pool.shape[2:])

    def kernel(indices, source, old, target):
        @pl.when(indices[pl.program_id(0)] > 0)
        def store():
            def copy(encoded, semaphore):
                typed_ldst.store_typed(encoded, source[0])
                pltpu.async_copy(
                    encoded,
                    target.at[indices[pl.program_id(0)], pl.ds(tok0, ntok)],
                    semaphore,
                ).wait()

            pl.run_scoped(
                copy, pltpu.VMEM((ntok,) + payload, pool.dtype), pltpu.SemaphoreType.DMA
            )

    return pl.pallas_call(
        kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(count,),
            in_specs=[
                pl.BlockSpec((1, rows, lanes), lambda i, indices: (i, 0, 0)),
                pl.BlockSpec(memory_space=pltpu.HBM),
            ],
            out_specs=pl.BlockSpec(memory_space=pltpu.HBM),
        ),
        out_shape=jax.ShapeDtypeStruct(pool.shape, pool.dtype),
        input_output_aliases={2: 0},
    )(ids, values, pool)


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
    return write_region(
        pool, values.reshape(count, -1), jnp.where(write, ids, 0)
    )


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
    past = history[:, jnp.clip(positions + state_len, 0, state_len - 1)]
    past = jnp.where(initial[:, None, None, None], past, 0)
    current = x[
        jnp.clip(
            starts[:-1, None, None].astype(jnp.int32) + positions[None],
            0,
            max(token_count - 1, 0),
        )
    ]
    return jnp.where((positions >= 0)[None, ..., None], current, past.astype(x.dtype))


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
    history = read_region(
        pool, read_ids, elements=state_len * channels, dtype=jnp.bfloat16
    ).reshape(count, state_len, channels)
    lengths = starts[1:] - starts[:-1]
    active = (ids > 0) & (lengths > 0)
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
    if x.shape[0] <= count * window:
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
    # A row gather from the flat [count * state_len, channels] history: indexing the
    # 3-D history by (request, position) makes XLA relayout it before a slow gather
    # (whole call at 16 tokens on v7x: 54 -> 27 us). Same rows.
    past = history.reshape(count * state_len, -1)[
        req[:, None] * state_len + jnp.clip(positions + state_len, 0, state_len - 1)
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
