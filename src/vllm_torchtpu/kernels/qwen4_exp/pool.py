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
from vllm_torchtpu.kernels.qwen4_exp.ple import (
    request_rows,
    short_conv,
    token_owners,
    token_taps,
    token_windows,
    windowed_conv,
)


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

    Each grid step stages a group of rows, starts all of their DMAs and then
    waits for them, so the row copies overlap.
    """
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
    token_count = x.shape[0]
    count, window = ckpt_ids.shape
    if token_count <= count * window:
        # Derive the step metadata only once x exists. XLA otherwise hoists it
        # (and merges it with the model's own token/request math) ahead of the
        # layers that produce x, and its small results cross those layers
        # through HBM and come back by async copies.
        x, starts, ids, initial, read_ids, ckpt_ids, windowed = (
            jax.lax.optimization_barrier(
                (x, starts, ids, initial, read_ids, ckpt_ids, windowed)
            )
        )
    lengths = starts[1:] - starts[:-1]
    active = (ids > 0) & (lengths > 0)
    if token_count <= count * window:
        # Decode and verify steps: each token reads its own request's history
        # (T rows instead of one per request), and its conv taps and its
        # checkpoint window are gathered from it directly.
        req, first = token_owners(starts, token_count, count)
        history = read_region(
            pool,
            request_rows(read_ids, req),
            elements=state_len * channels,
            dtype=jnp.bfloat16,
        ).reshape(token_count, state_len, channels)
        t = jnp.arange(token_count, dtype=jnp.int32)
        initial_rows = request_rows(initial, req)
        taps = token_taps(
            x,
            history,
            t,
            first,
            initial_rows,
            kernel=weight.shape[-1],
            dilation=dilation,
        )
        valid = (t < starts[-1]) & request_rows(active, req)
        output = windowed_conv(taps, x, weight, valid)
        values, targets = token_checkpoints(
            x, history, starts, initial, active, ckpt_ids, windowed, history_rows=t
        )
    else:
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
        values, targets = request_checkpoints(
            x, history, final, starts, initial, active, ckpt_ids, windowed
        )
    pool = write_region(pool, values, targets)
    return pool, output


def pooled_short_conv_uniform(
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
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """``pooled_short_conv_speculative`` of a uniform verify step: the live
    request rows ``0 .. n - 1`` hold ``W`` tokens each (``starts[q] = W * min(q,
    n)``, ``W`` the checkpoint window), as the megakernel programs serve them
    (``qsa.uniform_token_meta``). Row ``q`` then owns tokens ``q*W .. q*W+W-1``
    statically, and one Pallas call reads each row's history once, assembles
    every token's conv taps and writes its checkpoint windows with all the
    step metadata in scalar memory. The conv itself is ``windowed_conv``'s.
    Also returns int32 [T]: nonzero where the PLE layer keeps the token's row
    (before ``starts[-1]``, with a slot ``ids[req] >= 0``), the mask
    ``Qwen4ExpPooledPLE.forward_with_history`` applies to its output.

    Same outputs and pool bytes as the speculative op on such steps: the taps
    and windows are the same rows (history rows masked by ``initial``), and a
    checkpoint is the history region's raw rows after the token's position
    followed by the encoded rows of the chunk tokens up to it.
    """
    token_count, channels = x.shape
    count, window = ckpt_ids.shape
    distances = [state_len - tap * dilation for tap in range(weight.shape[-1] - 1)]
    ntok, view_rows = region_rows(pool, state_len * channels, jnp.bfloat16)
    lanes = pool.shape[-1]
    # One history step is a whole number of pool token rows.
    step_tok, step_rows = ntok // state_len, channels // lanes
    assert token_count % window == 0 and window <= state_len, (token_count, window)
    assert step_tok * state_len == ntok and step_rows * state_len == view_rows
    assert step_rows * lanes == channels and min(distances) > 0
    rows = min(count, token_count // window)
    payload = tuple(pool.shape[2:])

    def kernel(
        starts_r,
        ids_r,
        initial_r,
        read_r,
        ckpt_r,
        windowed_r,
        x_ref,
        pool_in,
        taps_ref,
        valid_ref,
        kept_ref,
        pool_out,
        history,
        encoded,
        sems,
    ):
        reads = []
        for q in range(rows):
            block = jnp.maximum(read_r[q], 0)
            reads.append(
                pltpu.make_async_copy(
                    pool_in.at[block, pl.ds(0, ntok)], history.at[q], sems.at[q, 0]
                )
            )
            reads[-1].start()
        for t in range(token_count):
            typed_ldst.store_typed(
                encoded.at[pl.ds(t * step_tok, step_tok)],
                x_ref[pl.ds(t, 1), :].reshape(step_rows, lanes),
            )
        for read in reads:
            read.wait()
        end = starts_r[count]
        writes = []
        for q in range(rows):

            @pl.when(initial_r[q] == 0)
            def _(q=q):
                history[q] = jnp.zeros(history.shape[1:], history.dtype)

            length = starts_r[q + 1] - starts_r[q]
            active = (ids_r[q] > 0) & (length > 0)
            slot = ids_r[q] >= 0
            win = windowed_r[q] != 0
            for j in range(window):
                t = q * window + j
                live = (t < end) & active
                valid_ref[t] = live.astype(jnp.int32)
                kept_ref[t] = ((t < end) & slot).astype(jnp.int32)
                for tap, distance in enumerate(distances):
                    if j >= distance:
                        value = x_ref[pl.ds(t - distance, 1), :]
                    else:
                        step = j - distance + state_len
                        value = typed_ldst.load_typed(
                            history.at[q, pl.ds(step * step_tok, step_tok)],
                            view_dtype=jnp.bfloat16,
                        ).reshape(1, channels)
                    taps_ref[tap, pl.ds(t, 1), :] = value
                target = ckpt_r[q, jnp.where(win, j, 0)]
                write = live & jnp.where(win, True, j == length - 1) & (target > 0)
                # The window ending at token j: history steps j+1 .. state_len-1,
                # then this chunk's tokens 0 .. j.
                past = (state_len - j - 1) * step_tok
                copies = [
                    pltpu.make_async_copy(
                        encoded.at[pl.ds(q * window * step_tok, (j + 1) * step_tok)],
                        pool_out.at[target, pl.ds(past, (j + 1) * step_tok)],
                        sems.at[q, 1 + 2 * j],
                    )
                ]
                if past:
                    copies.append(
                        pltpu.make_async_copy(
                            history.at[q, pl.ds(ntok - past, past)],
                            pool_out.at[target, pl.ds(0, past)],
                            sems.at[q, 2 + 2 * j],
                        )
                    )

                @pl.when(write)
                def _(copies=copies):
                    for copy in copies:
                        copy.start()

                writes.append((write, copies))
        for t in range(rows * window, token_count):
            valid_ref[t] = 0
            kept_ref[t] = 0
            taps_ref[:, pl.ds(t, 1), :] = jnp.zeros(
                (len(distances), 1, channels), x.dtype
            )
        for write, copies in writes:

            @pl.when(write)
            def _(copies=copies):
                for copy in copies:
                    copy.wait()

    def whole(shape):
        return pl.BlockSpec(shape, lambda i, *_: (0,) * len(shape))

    any_space = pl.BlockSpec(memory_space=pltpu.HBM)
    taps, valid, kept, pool = pl.pallas_call(
        kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=6,
            grid=(1,),
            in_specs=[whole(x.shape), any_space],
            out_specs=[
                whole((len(distances),) + x.shape),
                pl.BlockSpec(memory_space=pltpu.SMEM),
                pl.BlockSpec(memory_space=pltpu.SMEM),
                any_space,
            ],
            scratch_shapes=[
                pltpu.VMEM((max(rows, 1), ntok) + payload, pool.dtype),
                pltpu.VMEM((token_count * step_tok,) + payload, pool.dtype),
                pltpu.SemaphoreType.DMA((max(rows, 1), 1 + 2 * window)),
            ],
        ),
        out_shape=(
            jax.ShapeDtypeStruct((len(distances),) + x.shape, x.dtype),
            jax.ShapeDtypeStruct((token_count,), jnp.int32),
            jax.ShapeDtypeStruct((token_count,), jnp.int32),
            jax.ShapeDtypeStruct(pool.shape, pool.dtype),
        ),
        input_output_aliases={7: 3},
        name="pooled_short_conv_uniform",
    )(
        starts.astype(jnp.int32),
        ids.astype(jnp.int32),
        initial.astype(jnp.int32),
        read_ids.astype(jnp.int32),
        ckpt_ids.astype(jnp.int32),
        windowed.astype(jnp.int32),
        x,
        pool,
    )
    return pool, windowed_conv(taps, x, weight, valid != 0), kept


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


def token_checkpoints(
    x, history, starts, initial, active, ckpt_ids, windowed, history_rows=None
):
    """The same written (target, value) pairs as `request_checkpoints`, one row per
    token. ``history_rows``: each token's history row (default its request's,
    for per-request ``history``).

    A checkpoint is the window ending at one chunk token, so decode and verify
    buckets (T <= count * window) build T rows instead of count * window.
    Windowed tokens past the window are dropped as before; a non-windowed
    request writes its last token's window (its final history) to column 0.
    """
    token_count = x.shape[0]
    count, window = ckpt_ids.shape
    lengths = starts[1:] - starts[:-1]
    t = jnp.arange(token_count, dtype=jnp.int32)
    req, first = token_owners(starts, token_count, count)
    rel = t - first
    rows = req if history_rows is None else history_rows
    values = token_windows(x, history, rows, first, request_rows(initial, req))
    win = request_rows(windowed, req)
    write = (
        (t < starts[-1])
        & request_rows(active, req)
        & jnp.where(win, rel < window, rel == request_rows(lengths, req) - 1)
    )
    column = jnp.where(win, jnp.clip(rel, 0, window - 1), 0)
    targets = jnp.where(write, request_rows(ckpt_ids, req, column), 0)
    return values.reshape(token_count, -1), targets
