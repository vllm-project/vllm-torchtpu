# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Split-window Pallas kernels for device-initiated 256-byte Host row gathers."""

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from jax.extend import core
from jax.interpreters import mlir

PAGE_BYTES = 4096
PAGE_WORDS = PAGE_BYTES // 4
ROW_BYTES = 256
ROW_WORDS = ROW_BYTES // 4
STOPPED = -2147483648
DEFAULT_MAX_POLLS = 1 << 22

# Preserve the physical int32 DMA semaphore SSA value across two pallas_calls
# inside one compiled XLA graph without emitting any HLO instruction.
_semaphore_view = core.Primitive("host_row_channel_semaphore_view")
_semaphore_view.def_abstract_eval(lambda aval, *, dtype: aval.update(dtype=dtype))
mlir.register_lowering(_semaphore_view, lambda ctx, value, *, dtype: [value])


def align_page_words(words: int) -> int:
    assert words > 0, f"Host DMA word count must be positive, got {words}"
    return -(-words // PAGE_WORDS) * PAGE_WORDS


def order_after(
    value: jax.Array, signal: jax.Array, runtime_zero: jax.Array
) -> jax.Array:
    """Order ``value`` after ``signal`` via a runtime-zero scalar data edge."""
    zero_delta = (
        signal.reshape(()).astype(jnp.int32)
        * runtime_zero.reshape(()).astype(jnp.int32)
    ).astype(value.dtype)
    return value + zero_delta


def extract_order_signal(value: jax.Array, runtime_zero: jax.Array) -> jax.Array:
    """Derive a runtime-zero int32 scalar dependent on ``value``."""
    assert value.size > 0, "Cannot derive an ordering signal from an empty array"
    first = value.reshape(-1)[0]
    itemsize = value.dtype.itemsize
    if itemsize == 2:
        bits = lax.bitcast_convert_type(first, jnp.uint16).astype(jnp.int32)
    elif itemsize == 4:
        bits = lax.bitcast_convert_type(first, jnp.int32)
    elif itemsize == 1:
        bits = lax.bitcast_convert_type(first, jnp.uint8).astype(jnp.int32)
    else:
        bits = first.astype(jnp.int32)
    return bits * runtime_zero.reshape(()).astype(jnp.int32)


def issue_request(
    payload: jax.Array,
    generation_page: jax.Array,
    host_ids: jax.Array,
    host_request: jax.Array,
) -> jax.Array:
    """Write ``payload`` then ``generation_page`` directly to pinned Host pages."""
    assert payload.ndim == 1 and payload.dtype == jnp.int32
    assert payload.shape[0] % PAGE_WORDS == 0 and payload.shape[0] <= host_ids.shape[0]
    assert generation_page.shape == (PAGE_WORDS,) and generation_page.dtype == jnp.int32
    assert host_request.shape == (PAGE_WORDS,) and host_request.dtype == jnp.int32
    payload_words = payload.shape[0]

    def send_kernel(ids_ref, gen_ref, h_ids_in, h_req_in, receipt_out, sem):
        target_ids = h_ids_in.at[pl.ds(0, payload_words)]
        pltpu.make_async_copy(ids_ref, target_ids, sem).start()
        pltpu.make_async_copy(ids_ref, target_ids, sem).wait()
        pltpu.make_async_copy(gen_ref, h_req_in, sem).start()
        pltpu.make_async_copy(gen_ref, h_req_in, sem).wait()
        pltpu.make_async_copy(gen_ref, receipt_out, sem).start()
        pltpu.make_async_copy(gen_ref, receipt_out, sem).wait()

    return pl.pallas_call(
        send_kernel,
        out_shape=pltpu.HBM((PAGE_WORDS,), jnp.int32),
        in_specs=(
            pl.BlockSpec(memory_space=pltpu.HBM),
            pl.BlockSpec(memory_space=pltpu.HBM),
            pl.BlockSpec(memory_space=pl.HOST),
            pl.BlockSpec(memory_space=pl.HOST),
        ),
        out_specs=pl.BlockSpec(memory_space=pltpu.HBM),
        scratch_shapes=(pltpu.SemaphoreType.DMA,),
        name="host_row_channel_issue",
    )(payload, generation_page, host_ids, host_request)


def poll_and_start_h2d(
    receipt: jax.Array,
    host_response: jax.Array,
    host_rows: jax.Array,
    *,
    words: int,
    max_polls: int = DEFAULT_MAX_POLLS,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Confirm Host completion and start non-blocking ``HOST -> HBM`` DMA."""
    assert words > 0 and words % PAGE_WORDS == 0 and words <= host_rows.shape[0]

    def poll_and_start(
        receipt_ref,
        resp_ref,
        rows_ref,
        status_out,
        dma_sem,
        dest_out,
        expected,
        observed,
        psem,
    ):
        pltpu.make_async_copy(receipt_ref, expected, psem).start()
        pltpu.make_async_copy(receipt_ref, expected, psem).wait()

        def read_once(polls):
            pltpu.make_async_copy(resp_ref, status_out, psem).start()
            pltpu.make_async_copy(resp_ref, status_out, psem).wait()
            pltpu.make_async_copy(status_out, observed, psem).start()
            pltpu.make_async_copy(status_out, observed, psem).wait()
            return polls + 1

        def is_pending(polls):
            ans, gen = observed[0], expected[0]
            done = (ans == gen) | (ans == -gen) | (ans == jnp.int32(STOPPED))
            return ~done & (polls < max_polls)

        polls = lax.while_loop(is_pending, read_once, read_once(jnp.int32(0)))
        observed[1] = polls
        observed[2] = expected[1]
        pltpu.make_async_copy(observed, status_out, psem).start()
        pltpu.make_async_copy(observed, status_out, psem).wait()
        pltpu.make_async_copy(
            rows_ref.at[pl.ds(0, words)],
            dest_out.at[pl.ds(0, words)],
            dma_sem.at[0],
        ).start()

    status_out, semaphore, destination = pl.pallas_call(
        poll_and_start,
        out_shape=(
            pltpu.HBM((PAGE_WORDS,), jnp.int32),
            pltpu.SemaphoreType.DMA((1,)),
            pltpu.HBM(host_rows.shape, host_rows.dtype),
        ),
        in_specs=(
            pl.BlockSpec(memory_space=pltpu.HBM),
            pl.BlockSpec(memory_space=pl.HOST),
            pl.BlockSpec(memory_space=pl.HOST),
        ),
        out_specs=(
            pl.BlockSpec(memory_space=pltpu.HBM),
            pl.BlockSpec(memory_space=pltpu.SEMAPHORE),
            pl.BlockSpec(memory_space=pltpu.HBM),
        ),
        scratch_shapes=(
            pltpu.SMEM((PAGE_WORDS,), jnp.int32),
            pltpu.SMEM((PAGE_WORDS,), jnp.int32),
            pltpu.SemaphoreType.DMA,
        ),
        name="host_row_channel_poll_h2d_start",
    )(receipt, host_response, host_rows)
    return (
        status_out,
        _semaphore_view.bind(semaphore, dtype=jnp.dtype(jnp.int32)),
        destination,
    )


def await_h2d(
    status: jax.Array,
    host_rows: jax.Array,
    semaphore: jax.Array,
    destination: jax.Array,
    *,
    words: int | None = None,
) -> jax.Array:
    """Finish an in-flight ``HOST -> HBM`` DMA and zero-mask failed requests."""
    dma_sem = _semaphore_view.bind(semaphore, dtype=pltpu.SemaphoreType.DMA.dtype)
    copy_words = destination.shape[0] if words is None else words
    assert 0 < copy_words <= destination.shape[0] and copy_words % PAGE_WORDS == 0

    def wait_kernel(rows_ref, sem_ref, target_ref, result_ref):
        del result_ref
        pltpu.make_async_copy(
            rows_ref.at[pl.ds(0, copy_words)],
            target_ref.at[pl.ds(0, copy_words)],
            sem_ref.at[0],
        ).wait()

    completed = pl.pallas_call(
        wait_kernel,
        out_shape=pltpu.HBM(destination.shape, destination.dtype),
        in_specs=(
            pl.BlockSpec(memory_space=pl.HOST),
            pl.BlockSpec(memory_space=pltpu.SEMAPHORE),
            pl.BlockSpec(memory_space=pltpu.HBM),
        ),
        out_specs=pl.BlockSpec(memory_space=pltpu.HBM),
        input_output_aliases={2: 0},
        name="host_row_channel_h2d_wait",
    )(host_rows, dma_sem, destination)
    prefix = completed[:copy_words]
    ok = (status[0] > 0) & (status[1] < DEFAULT_MAX_POLLS)
    return jnp.where(ok, prefix, jnp.zeros_like(prefix))
