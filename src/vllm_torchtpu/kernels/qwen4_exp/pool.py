# SPDX-License-Identifier: Apache-2.0
"""Typed state regions in Qwen4Exp's native attention-shaped pool.

Only requested regions cross HBM. Type reinterpretation and lane reshaping
take place inside Pallas; the persistent pool never gets a typed XLA view.
"""

import math

import jax
import jax.numpy as jnp
import numpy as np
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
from vllm_torchtpu.kernels.qwen4_exp.ple_gate import stream_dot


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


class _UniformGeometry:
    """Static shapes of a uniform verify step's PLE short conv."""

    def __init__(
        self, token_count, channels, pool, kernel, ckpt_shape, *, dilation, state_len
    ):
        self.count, self.window = ckpt_shape
        self.token_count, self.channels = token_count, channels
        self.state_len = state_len
        self.distances = [state_len - tap * dilation for tap in range(kernel - 1)]
        self.ntok, view_rows = region_rows(pool, state_len * channels, jnp.bfloat16)
        self.lanes = pool.shape[-1]
        # One history step is a whole number of pool token rows.
        self.step_tok, self.step_rows = self.ntok // state_len, channels // self.lanes
        assert token_count % self.window == 0 and self.window <= state_len
        assert self.step_tok * state_len == self.ntok
        assert self.step_rows * state_len == view_rows
        assert self.step_rows * self.lanes == channels and min(self.distances) > 0
        self.rows = min(self.count, token_count // self.window)
        self.payload = tuple(pool.shape[2:])
        self.dtype = pool.dtype

    def scratch(self):
        """History rows, encoded token rows and DMA semaphores."""
        return [
            pltpu.VMEM((max(self.rows, 1), self.ntok) + self.payload, self.dtype),
            pltpu.VMEM((self.token_count * self.step_tok,) + self.payload, self.dtype),
            pltpu.SemaphoreType.DMA((max(self.rows, 1), 1 + 2 * self.window)),
        ]


def _uniform_conv_steps(
    g,
    scalars,
    x_ref,
    pool_in,
    pool_out,
    history,
    encoded,
    sems,
    emit,
    between=None,
    after=None,
    rows_ref=None,
):
    """The body of ``pooled_short_conv_uniform``'s kernel: reads each row's history,
    writes every checkpoint window and calls ``emit(t, taps, live, kept)`` for
    each token in order, with its conv taps ([1, C] values, tap order), whether
    the conv applies (``live``) and whether the PLE layer keeps its row. Tokens
    past the live rows get ``taps=None`` and both flags False. ``between()`` runs
    after the history reads start and before the token rows are encoded,
    ``after()`` after the last ``emit``, while the checkpoint writes fly.
    With ``rows_ref`` ([T, step rows, lanes] BF16 scratch), the token rows are
    kept there in the history's layout and the taps come in it too
    ([step rows, lanes] values): no per-tap relayout to a [1, C] row."""
    starts_r, ids_r, initial_r, read_r, ckpt_r, windowed_r = scalars
    ntok, step_tok, step_rows = g.ntok, g.step_tok, g.step_rows
    reads = []
    for q in range(g.rows):
        block = jnp.maximum(read_r[q], 0)
        reads.append(
            pltpu.make_async_copy(
                pool_in.at[block, pl.ds(0, ntok)], history.at[q], sems.at[q, 0]
            )
        )
        reads[-1].start()
    if between is not None:
        between()
    for t in range(g.token_count):
        row = x_ref[pl.ds(t, 1), :].reshape(step_rows, g.lanes)
        if rows_ref is not None:
            rows_ref[t] = row
        typed_ldst.store_typed(encoded.at[pl.ds(t * step_tok, step_tok)], row)
    for read in reads:
        read.wait()
    end = starts_r[g.count]
    writes = []
    for q in range(g.rows):

        @pl.when(initial_r[q] == 0)
        def _(q=q):
            history[q] = jnp.zeros(history.shape[1:], history.dtype)

        length = starts_r[q + 1] - starts_r[q]
        active = (ids_r[q] > 0) & (length > 0)
        slot = ids_r[q] >= 0
        win = windowed_r[q] != 0
        for j in range(g.window):
            t = q * g.window + j
            live = (t < end) & active
            taps = []
            for distance in g.distances:
                if j >= distance and rows_ref is not None:
                    taps.append(rows_ref[t - distance])
                elif j >= distance:
                    taps.append(x_ref[pl.ds(t - distance, 1), :])
                else:
                    step = j - distance + g.state_len
                    tap = typed_ldst.load_typed(
                        history.at[q, pl.ds(step * step_tok, step_tok)],
                        view_dtype=jnp.bfloat16,
                    )
                    taps.append(tap if rows_ref is not None else tap.reshape(1, -1))
            emit(t, taps, live, (t < end) & slot)
            target = ckpt_r[q, jnp.where(win, j, 0)]
            write = live & jnp.where(win, True, j == length - 1) & (target > 0)
            # The window ending at token j: history steps j+1 .. state_len-1,
            # then this chunk's tokens 0 .. j.
            past = (g.state_len - j - 1) * step_tok
            copies = [
                pltpu.make_async_copy(
                    encoded.at[pl.ds(q * g.window * step_tok, (j + 1) * step_tok)],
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
    for t in range(g.rows * g.window, g.token_count):
        emit(t, None, False, False)
    if after is not None:
        after()
    for write, copies in writes:

        @pl.when(write)
        def _(copies=copies):
            for copy in copies:
                copy.wait()


def _uniform_scalars(starts, ids, initial, read_ids, ckpt_ids, windowed):
    return tuple(
        a.astype(jnp.int32)
        for a in (starts, ids, initial, read_ids, ckpt_ids, windowed)
    )


def _whole(shape):
    return pl.BlockSpec(shape, lambda i, *_: (0,) * len(shape))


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
    g = _UniformGeometry(
        x.shape[0],
        x.shape[1],
        pool,
        weight.shape[-1],
        ckpt_ids.shape,
        dilation=dilation,
        state_len=state_len,
    )
    taps_count = len(g.distances)

    def kernel(*refs):
        scalars, (x_ref, pool_in, taps_ref, valid_ref, kept_ref, pool_out) = (
            refs[:6],
            refs[6:12],
        )

        def emit(t, taps, live, kept):
            valid_ref[t] = jnp.asarray(live).astype(jnp.int32)
            kept_ref[t] = jnp.asarray(kept).astype(jnp.int32)
            if taps is None:
                taps_ref[:, pl.ds(t, 1), :] = jnp.zeros(
                    (taps_count, 1, g.channels), x.dtype
                )
            for tap, value in enumerate(taps or ()):
                taps_ref[tap, pl.ds(t, 1), :] = value

        _uniform_conv_steps(g, scalars, x_ref, pool_in, pool_out, *refs[12:], emit)

    any_space = pl.BlockSpec(memory_space=pltpu.HBM)
    taps, valid, kept, pool = pl.pallas_call(
        kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=6,
            grid=(1,),
            in_specs=[_whole(x.shape), any_space],
            out_specs=[
                _whole((taps_count,) + x.shape),
                pl.BlockSpec(memory_space=pltpu.SMEM),
                pl.BlockSpec(memory_space=pltpu.SMEM),
                any_space,
            ],
            scratch_shapes=g.scratch(),
        ),
        out_shape=(
            jax.ShapeDtypeStruct((taps_count,) + x.shape, x.dtype),
            jax.ShapeDtypeStruct((g.token_count,), jnp.int32),
            jax.ShapeDtypeStruct((g.token_count,), jnp.int32),
            jax.ShapeDtypeStruct(pool.shape, pool.dtype),
        ),
        input_output_aliases={7: 3},
        name="pooled_short_conv_uniform",
    )(*_uniform_scalars(starts, ids, initial, read_ids, ckpt_ids, windowed), x, pool)
    return pool, windowed_conv(taps, x, weight, valid != 0), kept


# The PLE gate's constants as XLA folds them: ``dot / sqrt(hidden)`` becomes a
# product with the BF16 reciprocal and ``clamp_min(1e-6)`` a BF16 maximum.
def _gate_constants(hidden):
    root = np.asarray(math.sqrt(hidden), jnp.bfloat16).astype(np.float32)
    return float(np.asarray(1 / root, jnp.bfloat16)), float(
        np.asarray(1e-6, jnp.bfloat16)
    )


_EPILOGUE_LANES = 512


def _sigmoid_f32(x):
    return 1.0 / (jnp.exp(-x) + 1.0)


def pooled_ple_uniform(
    hidden: jax.Array,
    key: jax.Array,
    key_inv: jax.Array,
    value: jax.Array,
    key_weight: jax.Array,
    query_weight: jax.Array,
    norm_weight: jax.Array,
    conv_weight: jax.Array,
    pool: jax.Array,
    starts: jax.Array,
    ids: jax.Array,
    initial: jax.Array,
    read_ids: jax.Array,
    ckpt_ids: jax.Array,
    windowed: jax.Array,
    *,
    eps: float,
    dilation: int,
    state_len: int,
    _slim_vmem: bool | None = None,
) -> tuple[jax.Array, jax.Array]:
    """The PLE layer of a uniform verify step after its projections, in one call:
    ``(pool, hidden + PLE output)`` as ``Qwen4ExpPooledPLE.forward_with_history``
    (fused gate dot, ``pooled_short_conv_uniform``) and ``apply_ple`` give them.

    ``hidden`` BF16 [T, S*H] (the gate's query and the residual), ``key`` BF16
    [T, S*H] and ``key_inv`` FP32 [T, S] (its per-stream inverse RMS), ``value``
    BF16 [T, H], the three grouped norms' BF16 [S*H] weights (key, query, conv)
    and the conv's BF16 [S*H, kernel] weight; the rest as
    ``pooled_short_conv_uniform`` takes them.

    Same bits as those ops as XLA compiles them: every rounding is where XLA's
    fusions round (it keeps FP32 within a fusion: the gate's scale, root, sign
    and sigmoid; the conv norm's sum of products; the residual's two adds), the
    RMS sums are the lane reductions XLA's reduce performs, and the gate dot is
    ``ple_gate.stream_dot``. The history reads are issued first, so the gate
    math runs under their latency.
    """
    token_count, channels = hidden.shape
    streams = key_inv.shape[1]
    width = channels // streams
    g = _UniformGeometry(
        token_count,
        channels,
        pool,
        conv_weight.shape[-1],
        ckpt_ids.shape,
        dilation=dilation,
        state_len=state_len,
    )
    scale, floor = _gate_constants(width)
    inverse_width = 1.0 / width  # the FP32 constant XLA's mean multiplies by

    def inverse_rms(squares):
        return jax.lax.rsqrt(
            jnp.sum(squares, axis=-1, keepdims=True) * inverse_width + eps
        )

    # Keep token_count <= 64 generated HLO 100% identical; above 64 rows (b96/b128),
    # tile gate/residual in 16-row chunks, reuse h_ref in place for output, and store
    # conv_v as [T, step_rows, lanes] BF16 so b128 fits inside 32 MiB Pallas VMEM
    # (23.82 MiB static vs 28.75 MiB + spill = 33.09 MiB OOM) with 0-ULP bit parity.
    slim_vmem = (token_count > 64) if _slim_vmem is None else _slim_vmem

    def kernel(*refs):
        scalars = refs[:6]
        (h_hbm, k_ref, kinv_ref, v_ref, kw_ref, qw_ref, nw_ref, cw_ref, pool_in) = refs[
            6:15
        ]
        out_hbm, pool_out = refs[15:17]
        if slim_vmem:
            h_ref, io_sems, x_ref, gated_ref, rows_v, conv_v, flags_r = refs[17:24]
            conv_refs = refs[24:]
            h_copy = pltpu.make_async_copy(h_hbm, h_ref, io_sems.at[0])
            out_copy = pltpu.make_async_copy(h_ref, out_hbm, io_sems.at[1])
            h_copy.start()
            # TPU v7x BF16 2D VMEM buffers tile as (16, 128)(2, 1), so any dynamic
            # row offset in @pl.loop must step by a multiple of 16 rows.
            t_tile = 16 if token_count % 16 == 0 else token_count

            def gate_tile(t_slice):
                v = v_ref[t_slice, :]
                v_f32 = v.astype(jnp.float32)
                kinv = kinv_ref[t_slice, :]
                for stream in range(streams):
                    cols = pl.ds(stream * width, width)
                    query = h_ref[t_slice, cols].astype(jnp.float32)
                    dot = stream_dot(
                        k_ref[t_slice, cols].astype(jnp.float32),
                        query,
                        kinv[:, stream : stream + 1],
                        inverse_rms(query * query),
                        kw_ref[cols],
                        qw_ref[cols],
                    )
                    d = dot.astype(jnp.float32) * scale
                    root = jnp.sqrt(jnp.maximum(jnp.abs(d), floor))
                    sig = _sigmoid_f32(root * jnp.sign(d)).astype(jnp.bfloat16)
                    gated = sig * v
                    product = sig.astype(jnp.float32) * v_f32
                    normed = (
                        gated.astype(jnp.float32) * inverse_rms(product * product)
                    ) * (nw_ref[cols].astype(jnp.float32) + 1.0)
                    gated_ref[t_slice, cols] = gated
                    x_ref[t_slice, cols] = normed.astype(jnp.bfloat16)

            def gate():
                h_copy.wait()
                if t_tile == token_count:
                    gate_tile(slice(None))
                else:

                    @pl.loop(0, token_count, step=t_tile)
                    def _(t0):
                        gate_tile(pl.ds(pl.multiple_of(t0, t_tile), t_tile))

            def emit(t, taps, live, kept):
                flags_r[0, t] = jnp.asarray(kept).astype(jnp.int32)
                if taps is None:
                    conv_v[t] = jnp.zeros((g.step_rows, g.lanes), jnp.bfloat16)
                    return
                accum = None
                for tap, value in enumerate([*taps, rows_v[t]]):
                    term = value.astype(jnp.float32) * cw_ref[tap]
                    accum = term if accum is None else accum + term
                pre = accum.astype(jnp.bfloat16).astype(jnp.float32)
                conv = (pre * _sigmoid_f32(pre)).astype(jnp.bfloat16)
                conv_v[t] = jnp.where(live, conv, jnp.zeros_like(conv))

            def residual():
                local_iota = jax.lax.broadcasted_iota(jnp.int32, (t_tile, 1), 0)

                def residual_tile(t0, t_slice):
                    kept = jnp.zeros((t_tile, 1), jnp.bool_)
                    for k in range(t_tile):
                        kept = kept | ((local_iota == k) & (flags_r[0, t0 + k] != 0))
                    for r0 in range(0, g.step_rows, 16):
                        r_cnt = min(16, g.step_rows - r0)
                        epilogue_lanes = r_cnt * g.lanes
                        cols = pl.ds(r0 * g.lanes, epilogue_lanes)
                        c_tile = conv_v[t_slice, pl.ds(r0, r_cnt), :]
                        added = gated_ref[t_slice, cols].astype(
                            jnp.float32
                        ) + c_tile.reshape(t_tile, epilogue_lanes).astype(jnp.float32)
                        h_ref[t_slice, cols] = (
                            h_ref[t_slice, cols].astype(jnp.float32)
                            + jnp.where(kept, added, 0.0)
                        ).astype(jnp.bfloat16)

                if t_tile == token_count:
                    residual_tile(0, slice(None))
                else:

                    @pl.loop(0, token_count, step=t_tile)
                    def _(t0):
                        t0_aligned = pl.multiple_of(t0, t_tile)
                        residual_tile(t0_aligned, pl.ds(t0_aligned, t_tile))

                out_copy.start()
        else:
            h_ref, out_ref, io_sems, x_ref, gated_ref, rows_v, conv_v, flags_r = refs[
                17:25
            ]
            conv_refs = refs[25:]
            # The residual rows move between HBM and VMEM here, under the history reads
            # and the checkpoint writes, instead of as XLA copies around the call.
            h_copy = pltpu.make_async_copy(h_hbm, h_ref, io_sems.at[0])
            out_copy = pltpu.make_async_copy(out_ref, out_hbm, io_sems.at[1])
            h_copy.start()

            def gate():
                h_copy.wait()
                v = v_ref[...]
                v_f32 = v.astype(jnp.float32)
                for stream in range(streams):
                    cols = pl.ds(stream * width, width)
                    query = h_ref[:, cols].astype(jnp.float32)
                    dot = stream_dot(
                        k_ref[:, cols].astype(jnp.float32),
                        query,
                        kinv_ref[:, pl.ds(stream, 1)],
                        inverse_rms(query * query),
                        kw_ref[cols],
                        qw_ref[cols],
                    )
                    d = dot.astype(jnp.float32) * scale
                    root = jnp.sqrt(jnp.maximum(jnp.abs(d), floor))
                    sig = _sigmoid_f32(root * jnp.sign(d)).astype(jnp.bfloat16)
                    gated = sig * v
                    product = sig.astype(jnp.float32) * v_f32
                    normed = (
                        gated.astype(jnp.float32) * inverse_rms(product * product)
                    ) * (nw_ref[cols].astype(jnp.float32) + 1.0)
                    gated_ref[:, cols] = gated
                    x_ref[:, cols] = normed.astype(jnp.bfloat16)

            def emit(t, taps, live, kept):
                # windowed_conv's terms, in the history's layout.
                flags_r[0, t] = jnp.asarray(kept).astype(jnp.int32)
                if taps is None:
                    conv_v[pl.ds(t, 1), :] = jnp.zeros((1, channels), jnp.float32)
                    return
                accum = None
                for tap, value in enumerate([*taps, rows_v[t]]):
                    term = value.astype(jnp.float32) * cw_ref[tap]
                    accum = term if accum is None else accum + term
                pre = accum.astype(jnp.bfloat16).astype(jnp.float32)
                conv = (pre * _sigmoid_f32(pre)).astype(jnp.bfloat16)
                conv = jnp.where(live, conv, jnp.zeros_like(conv))
                # FP32 rows (BF16 values): a BF16 row store rewrites its packed pair.
                conv_v[pl.ds(t, 1), :] = conv.reshape(1, channels).astype(jnp.float32)

            def residual():
                token = jax.lax.broadcasted_iota(jnp.int32, (token_count, 1), 0)
                kept = jnp.zeros((token_count, 1), jnp.bool_)
                for t in range(token_count):
                    kept = kept | ((token == t) & (flags_r[0, t] != 0))

                # Lane blocks keep the live values in registers (elementwise math).
                @pl.loop(0, channels, step=_EPILOGUE_LANES)
                def _(lane):
                    cols = pl.ds(pl.multiple_of(lane, _EPILOGUE_LANES), _EPILOGUE_LANES)
                    added = gated_ref[:, cols].astype(jnp.float32) + conv_v[:, cols]
                    out_ref[:, cols] = (
                        h_ref[:, cols].astype(jnp.float32) + jnp.where(kept, added, 0.0)
                    ).astype(jnp.bfloat16)

                out_copy.start()

        _uniform_conv_steps(
            g,
            scalars,
            x_ref,
            pool_in,
            pool_out,
            *conv_refs,
            emit,
            between=gate,
            after=residual,
            rows_ref=rows_v,
        )
        out_copy.wait()

    any_space = pl.BlockSpec(memory_space=pltpu.HBM)
    operands = (
        key,
        key_inv.astype(jnp.float32),
        value,
        key_weight,
        query_weight,
        norm_weight,
        conv_weight.T.astype(jnp.float32).reshape(-1, g.step_rows, g.lanes),
    )
    scratch = (
        [
            pltpu.VMEM(hidden.shape, hidden.dtype),
            pltpu.SemaphoreType.DMA((2,)),
            pltpu.VMEM(hidden.shape, jnp.bfloat16),
            pltpu.VMEM(hidden.shape, jnp.bfloat16),
            pltpu.VMEM((token_count, g.step_rows, g.lanes), jnp.bfloat16),
            pltpu.VMEM((token_count, g.step_rows, g.lanes), jnp.bfloat16),
            pltpu.SMEM((1, token_count), jnp.int32),
        ]
        if slim_vmem
        else [
            pltpu.VMEM(hidden.shape, hidden.dtype),
            pltpu.VMEM(hidden.shape, hidden.dtype),
            pltpu.SemaphoreType.DMA((2,)),
            pltpu.VMEM(hidden.shape, jnp.bfloat16),
            pltpu.VMEM(hidden.shape, jnp.bfloat16),
            pltpu.VMEM((token_count, g.step_rows, g.lanes), jnp.bfloat16),
            pltpu.VMEM(hidden.shape, jnp.float32),
            pltpu.SMEM((1, token_count), jnp.int32),
        ]
    )
    out, pool = pl.pallas_call(
        kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=6,
            grid=(1,),
            in_specs=[any_space] + [_whole(o.shape) for o in operands] + [any_space],
            out_specs=[any_space, any_space],
            scratch_shapes=scratch + g.scratch(),
        ),
        out_shape=(
            jax.ShapeDtypeStruct(hidden.shape, hidden.dtype),
            jax.ShapeDtypeStruct(pool.shape, pool.dtype),
        ),
        # The output rows alias the residual's buffer (read before they are written);
        # XLA reuses it in place when the residual is dead after the call.
        input_output_aliases={6: 0, 7 + len(operands): 1},
        name="pooled_ple_uniform",
    )(
        *_uniform_scalars(starts, ids, initial, read_ids, ckpt_ids, windowed),
        # In HBM, where the kernel's DMAs read it and write the output rows.
        pltpu.with_memory_space_constraint(hidden, pltpu.HBM),
        *operands,
        pool,
    )
    return pool, out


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
