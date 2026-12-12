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
"""Standalone tests for Pallas row_copy kernel (CPU interpret and TPU)."""

from __future__ import annotations

import contextlib
import ctypes
import gc
import math
from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax._src.pallas.mosaic.interpret import interpret_pallas_call as ipc
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.ragged_a2a.row_copy import (
    _ROWS_PER_TILE,
    _SEND_VMEM_HEADROOM_BYTES,
    _VMEM_UTILIZATION_LIMIT,
    ROW_LANES,
    ROW_SUBLANES,
    RowCopyOptions,
    copy_send_rows,
    copy_send_rows_fits,
    row_copy_supported,
)

if TYPE_CHECKING:
    from collections.abc import Iterator

# Special bf16 bit patterns: +-0, subnormals, +-Inf, NaNs, min/max normals.
_SPECIAL_BF16_BITS = np.array(
    [
        0x0000,
        0x8000,
        0x0001,
        0x8001,
        0x007F,
        0x807F,
        0x7F80,
        0xFF80,
        0x7FC0,
        0xFFC1,
        0x7F7F,
        0xFF7F,
        0x0080,
        0x8080,
    ],
    dtype=np.uint16,
)
_VMEM_BUDGET_64MIB = 64 << 20
_SPECIAL_FRACTION = 0.01
_DETECT_RACES = pltpu.InterpretParams(detect_races=True, uninitialized_memory="nan")


@pytest.fixture(scope="module", autouse=True)
def _clear_jax_caches_after_module() -> Iterator[None]:
    """Release cached XLA executables and return freed heap memory after module."""
    yield
    jax.clear_caches()
    gc.collect()
    with contextlib.suppress(OSError):
        ctypes.CDLL("libc.so.6").malloc_trim(0)


def _require_tpu() -> None:
    """Fail if the active JAX backend is not TPU."""
    backend = jax.default_backend()
    if backend != "tpu":
        pytest.fail(f"Expected JAX TPU backend, got {backend}.")


def _run_copy_send_rows_checked(
    x: jax.Array,
    index: jax.Array,
    count: jax.Array,
    rows: int,
    *,
    options: RowCopyOptions,
) -> jax.Array:
    """Run ``copy_send_rows`` with fresh interpret state and assert zero races."""
    pltpu.reset_tpu_interpret_mode_state()
    out = jax.block_until_ready(copy_send_rows(x, index, count, rows, options=options))
    assert ipc.races is not None
    assert not ipc.races.races_found
    return out


def _make_special_bf16_rows(
    rng: np.random.Generator, num_rows: int, hidden_size: int
) -> jax.Array:
    """Build bf16 rows with special floating-point bit patterns in 1% of entries.

    Args:
        rng: NumPy random generator.
        num_rows: Row count.
        hidden_size: Hidden dimension width.

    Returns:
        BFloat16 JAX array of shape ``(num_rows, hidden_size)``.
    """
    raw = np.array(
        jnp.asarray(rng.standard_normal((num_rows, hidden_size)), dtype=jnp.bfloat16)
    ).view(np.uint16)
    mask = rng.random(raw.shape) < _SPECIAL_FRACTION
    raw[mask] = rng.choice(_SPECIAL_BF16_BITS, size=int(mask.sum()))
    return jnp.asarray(raw.view(jnp.bfloat16))


def test_row_copy_supported_boundaries() -> None:
    """Verify row_copy_supported checks bf16 dtype and positive 2048 alignment."""
    assert row_copy_supported(jnp.bfloat16, 2048)
    assert row_copy_supported(jnp.bfloat16, 8192)
    assert not row_copy_supported(jnp.bfloat16, 0)
    assert not row_copy_supported(jnp.float32, 2048)
    assert not row_copy_supported(jnp.bfloat16, 2048 - 128)
    assert not row_copy_supported(jnp.bfloat16, 128)


def test_copy_send_rows_fits_boundaries() -> None:
    """Verify copy_send_rows_fits boundaries, monotonicity, and admission parity."""
    num_tokens, hidden, rows = 33, ROW_SUBLANES * ROW_LANES, 48
    padded_tokens = -(-num_tokens // _ROWS_PER_TILE) * _ROWS_PER_TILE
    needed = (padded_tokens + rows) * hidden * 2 + _SEND_VMEM_HEADROOM_BYTES
    exact_budget = math.ceil(needed / _VMEM_UTILIZATION_LIMIT)

    assert copy_send_rows_fits(
        num_tokens, hidden, rows, jnp.bfloat16, vmem_budget_bytes=exact_budget
    )
    assert not copy_send_rows_fits(
        num_tokens, hidden, rows, jnp.bfloat16, vmem_budget_bytes=exact_budget - 1024
    )
    # Monotonicity: smaller shape or larger budget still fits; larger shape or
    # smaller budget stays rejected.
    assert copy_send_rows_fits(
        num_tokens - 16, hidden, rows, jnp.bfloat16, vmem_budget_bytes=exact_budget
    )
    assert copy_send_rows_fits(
        num_tokens, hidden, rows - 1, jnp.bfloat16, vmem_budget_bytes=exact_budget
    )
    assert copy_send_rows_fits(
        num_tokens, hidden, rows, jnp.bfloat16, vmem_budget_bytes=exact_budget + 4096
    )
    assert not copy_send_rows_fits(
        num_tokens + 16, hidden, rows, jnp.bfloat16, vmem_budget_bytes=exact_budget
    )
    assert not copy_send_rows_fits(
        num_tokens, hidden, rows + 1, jnp.bfloat16, vmem_budget_bytes=exact_budget
    )
    assert not copy_send_rows_fits(
        num_tokens, 2 * hidden, rows, jnp.bfloat16, vmem_budget_bytes=exact_budget
    )
    # Admission parity with copy_send_rows at exact_budget vs exact_budget - 1.
    tokens = jnp.zeros((num_tokens, hidden), dtype=jnp.bfloat16)
    idx = jnp.zeros((rows,), dtype=jnp.int32)
    cnt = jnp.asarray([1], dtype=jnp.int32)
    out = copy_send_rows(
        tokens,
        idx,
        cnt,
        rows,
        options=RowCopyOptions(vmem_budget_bytes=exact_budget, interpret=True),
    )
    assert out.shape == (rows, ROW_SUBLANES, hidden // ROW_SUBLANES)
    with pytest.raises(
        ValueError,
        match=(
            f"num_tokens={num_tokens}.*hidden={hidden}.*rows={rows}.*"
            f"do not fit VMEM.*required_bytes={needed}.*budget_cap="
        ),
    ):
        copy_send_rows(
            tokens,
            idx,
            cnt,
            rows,
            options=RowCopyOptions(vmem_budget_bytes=exact_budget - 1, interpret=True),
        )

    assert not copy_send_rows_fits(
        0, hidden, rows, jnp.bfloat16, vmem_budget_bytes=_VMEM_BUDGET_64MIB
    )
    assert not copy_send_rows_fits(
        num_tokens, hidden, 0, jnp.bfloat16, vmem_budget_bytes=_VMEM_BUDGET_64MIB
    )
    assert not copy_send_rows_fits(
        num_tokens, hidden, rows, jnp.float32, vmem_budget_bytes=_VMEM_BUDGET_64MIB
    )
    assert not copy_send_rows_fits(
        num_tokens, 1024, rows, jnp.bfloat16, vmem_budget_bytes=_VMEM_BUDGET_64MIB
    )
    with pytest.raises(ValueError, match="vmem_budget_bytes must be positive"):
        copy_send_rows_fits(num_tokens, hidden, rows, jnp.bfloat16, vmem_budget_bytes=0)
    # Non-positive vmem_budget_bytes must raise even when num_tokens == 0.
    with pytest.raises(ValueError, match="vmem_budget_bytes must be positive"):
        copy_send_rows_fits(0, hidden, rows, jnp.bfloat16, vmem_budget_bytes=0)


@pytest.mark.parametrize("num_tokens", [1, 4, 8, 13, 26, 33])
@pytest.mark.parametrize("count", [0, 1, 7, 16, 33])
def test_copy_send_rows_tight_vmem_budget_and_tail_isolation(
    num_tokens: int, count: int
) -> None:
    """Verify copy_send_rows bit-exact copy, tail isolation, and VMEM budget checks.

    Args:
        num_tokens: Source token count including bs=1 and non-multiples of 16.
        count: Active rows copied into the send buffer.
    """
    hidden_size = 2048
    out_rows = 48
    active_count = min(count, out_rows)
    rng = np.random.default_rng(num_tokens * 100 + count)
    tokens = _make_special_bf16_rows(rng, num_tokens, hidden_size)
    index = rng.integers(0, num_tokens, size=out_rows, dtype=np.int32)
    # Put out-of-range sentinel indices past count to verify tail rows stay unread.
    index[active_count:] = num_tokens + 7

    got = copy_send_rows(
        tokens,
        jnp.asarray(index),
        jnp.asarray([active_count], dtype=jnp.int32),
        out_rows,
        options=RowCopyOptions(vmem_budget_bytes=_VMEM_BUDGET_64MIB, interpret=True),
    )
    assert got.shape == (out_rows, ROW_SUBLANES, hidden_size // ROW_SUBLANES)
    got_bits = np.asarray(got).view(np.uint16)
    want_bits = (
        np.asarray(tokens)
        .view(np.uint16)[index[:active_count]]
        .reshape(active_count, ROW_SUBLANES, hidden_size // ROW_SUBLANES)
    )
    np.testing.assert_array_equal(got_bits[:active_count], want_bits)

    # With finite inputs and uninitialized_memory="nan", rows past count stay NaN.
    finite_tokens = jnp.asarray(
        rng.uniform(-2.0, 2.0, size=(num_tokens, hidden_size)), dtype=jnp.bfloat16
    )
    got_tail = _run_copy_send_rows_checked(
        finite_tokens,
        jnp.asarray(index),
        jnp.asarray([active_count], dtype=jnp.int32),
        out_rows,
        options=RowCopyOptions(
            vmem_budget_bytes=_VMEM_BUDGET_64MIB, interpret=_DETECT_RACES
        ),
    )
    got_tail_bits = np.asarray(got_tail).view(np.uint16)
    want_finite_bits = (
        np.asarray(finite_tokens)
        .view(np.uint16)[index[:active_count]]
        .reshape(active_count, ROW_SUBLANES, hidden_size // ROW_SUBLANES)
    )
    np.testing.assert_array_equal(got_tail_bits[:active_count], want_finite_bits)
    if active_count < out_rows:
        assert np.all(np.isnan(np.asarray(got_tail, dtype=np.float32)[active_count:]))

    # Verify tight explicit VMEM budget fails closed without device mocking.
    tiny_budget = 1024
    with pytest.raises(ValueError, match="do not fit VMEM"):
        copy_send_rows(
            tokens,
            jnp.asarray(index),
            jnp.asarray([active_count], dtype=jnp.int32),
            out_rows,
            options=RowCopyOptions(vmem_budget_bytes=tiny_budget, interpret=True),
        )


@pytest.mark.parametrize("num_tokens", [1, 4, 8, 13, 26, 33])
def test_copy_send_rows_partial_tail_isolates_trailing_nans(num_tokens: int) -> None:
    """Verify partial trailing blocks isolate uninitialized NaNs with race detection.

    Args:
        num_tokens: Token count spanning exact multiples and partial 16-row blocks.
    """
    hidden_size = 2048
    out_rows = 32
    rng = np.random.default_rng(num_tokens * 31)
    tokens = _make_special_bf16_rows(rng, num_tokens, hidden_size)
    send_index = np.arange(out_rows, dtype=np.int32) % num_tokens
    active = min(num_tokens, out_rows)
    send_index[active:] = num_tokens + 11

    opts = RowCopyOptions(vmem_budget_bytes=_VMEM_BUDGET_64MIB, interpret=_DETECT_RACES)
    sent = _run_copy_send_rows_checked(
        tokens,
        jnp.asarray(send_index),
        jnp.asarray([active], dtype=jnp.int32),
        out_rows,
        options=opts,
    )
    got_bits = np.asarray(sent).view(np.uint16)[:active]
    want_bits = (
        np.asarray(tokens)
        .view(np.uint16)[send_index[:active]]
        .reshape(active, ROW_SUBLANES, hidden_size // ROW_SUBLANES)
    )
    np.testing.assert_array_equal(got_bits, want_bits)


@pytest.mark.parametrize(
    ("out_rows", "active_count"), [(80, 0), (80, 75), (80, 80), (144, 135)]
)
def test_copy_send_rows_detect_races_non_multiple_chunk(
    out_rows: int, active_count: int
) -> None:
    """Verify copy_send_rows has zero DMA races across single and multi-chunk spans.

    Args:
        out_rows: Send buffer row capacity including >= 2 full 64-row chunks + tail.
        active_count: Active send rows spanning zero, partial, full, and multi-chunk.
    """
    num_tokens = 33
    hidden_size = 2048
    rng = np.random.default_rng(900 + out_rows + active_count)
    tokens = _make_special_bf16_rows(rng, num_tokens, hidden_size)
    index = rng.integers(0, num_tokens, size=out_rows, dtype=np.int32)
    index[active_count:] = num_tokens + 5

    got = _run_copy_send_rows_checked(
        tokens,
        jnp.asarray(index),
        jnp.asarray([active_count], dtype=jnp.int32),
        out_rows,
        options=RowCopyOptions(
            vmem_budget_bytes=_VMEM_BUDGET_64MIB, interpret=_DETECT_RACES
        ),
    )
    got_bits = np.asarray(got).view(np.uint16)[:active_count]
    want_bits = (
        np.asarray(tokens)
        .view(np.uint16)[index[:active_count]]
        .reshape(active_count, ROW_SUBLANES, hidden_size // ROW_SUBLANES)
    )
    np.testing.assert_array_equal(got_bits, want_bits)


def _assert_rejects_bad_x_and_rows(
    tokens: jax.Array,
    valid_index: jax.Array,
    valid_count: jax.Array,
    out_rows: int,
    *,
    options: RowCopyOptions,
) -> None:
    """Assert ``copy_send_rows`` rejects invalid x rank/shape/dtype and rows."""
    num_tokens, hidden_size = tokens.shape
    with pytest.raises(ValueError, match="2D input"):
        copy_send_rows(
            jnp.zeros((hidden_size,), dtype=jnp.bfloat16),
            valid_index,
            valid_count,
            out_rows,
            options=options,
        )
    with pytest.raises(ValueError, match="2D input"):
        copy_send_rows(
            jnp.zeros((1, num_tokens, hidden_size), dtype=jnp.bfloat16),
            valid_index,
            valid_count,
            out_rows,
            options=options,
        )
    with pytest.raises(ValueError, match="num_tokens > 0"):
        copy_send_rows(
            jnp.zeros((0, hidden_size), dtype=jnp.bfloat16),
            valid_index,
            valid_count,
            out_rows,
            options=options,
        )
    with pytest.raises(ValueError, match="float32"):
        copy_send_rows(
            jnp.zeros((num_tokens, hidden_size), dtype=jnp.float32),
            valid_index,
            valid_count,
            out_rows,
            options=options,
        )
    with pytest.raises(ValueError, match="rows=-5"):
        copy_send_rows(tokens, valid_index, valid_count, -5, options=options)
    with pytest.raises(ValueError, match="rows=0"):
        copy_send_rows(tokens, valid_index, valid_count, 0, options=options)
    with pytest.raises(ValueError, match="1024"):
        copy_send_rows(
            jnp.zeros((num_tokens, 1024), dtype=jnp.bfloat16),
            valid_index,
            valid_count,
            out_rows,
            options=options,
        )


def test_copy_send_rows_rejects_bad_index_count_and_clamps_oob() -> None:
    """Verify index/count admission checks and OOB active index clamping."""
    num_tokens, hidden_size, out_rows = 13, 2048, 16
    rng = np.random.default_rng(77)
    tokens = _make_special_bf16_rows(rng, num_tokens, hidden_size)
    opts = RowCopyOptions(vmem_budget_bytes=_VMEM_BUDGET_64MIB, interpret=_DETECT_RACES)
    valid_index = jnp.zeros((out_rows,), dtype=jnp.int32)
    valid_count = jnp.asarray([4], dtype=jnp.int32)

    _assert_rejects_bad_x_and_rows(
        tokens, valid_index, valid_count, out_rows, options=opts
    )

    # Positive coverage for len(index) > rows: trailing index slots are ignored.
    long_index = np.concatenate(
        [
            np.arange(out_rows, dtype=np.int32) % num_tokens,
            np.full((12,), num_tokens + 99, dtype=np.int32),
        ]
    )
    long_out = _run_copy_send_rows_checked(
        tokens,
        jnp.asarray(long_index),
        jnp.asarray([6], dtype=jnp.int32),
        out_rows,
        options=opts,
    )
    want_long_bits = (
        np.asarray(tokens)
        .view(np.uint16)[long_index[:6]]
        .reshape(6, ROW_SUBLANES, hidden_size // ROW_SUBLANES)
    )
    np.testing.assert_array_equal(
        np.asarray(long_out).view(np.uint16)[:6], want_long_bits
    )

    with pytest.raises(ValueError, match="1D int32 index"):
        copy_send_rows(
            tokens,
            jnp.zeros((1, out_rows), dtype=jnp.int32),
            valid_count,
            out_rows,
            options=opts,
        )
    with pytest.raises(ValueError, match="1D int32 index"):
        copy_send_rows(
            tokens,
            jnp.zeros((out_rows - 1,), dtype=jnp.int32),
            valid_count,
            out_rows,
            options=opts,
        )
    with pytest.raises(ValueError, match="1D int32 index"):
        copy_send_rows(
            tokens,
            jnp.zeros((out_rows,), dtype=jnp.int16),
            valid_count,
            out_rows,
            options=opts,
        )
    with pytest.raises(ValueError, match="int32 count"):
        copy_send_rows(
            tokens, valid_index, jnp.asarray(4, dtype=jnp.int32), out_rows, options=opts
        )
    with pytest.raises(ValueError, match="int32 count"):
        copy_send_rows(
            tokens,
            valid_index,
            jnp.asarray([4, 0], dtype=jnp.int32),
            out_rows,
            options=opts,
        )
    with pytest.raises(ValueError, match="int32 count"):
        copy_send_rows(
            tokens,
            valid_index,
            jnp.asarray([4], dtype=jnp.int16),
            out_rows,
            options=opts,
        )

    # Active out-of-range indices clamp to [0, num_tokens - 1] under no-bounds-checks.
    oob_index = np.zeros((out_rows,), dtype=np.int32)
    oob_index[0] = num_tokens + 5
    oob_index[1] = -3
    oob_index[2] = 5
    got = _run_copy_send_rows_checked(
        tokens,
        jnp.asarray(oob_index),
        jnp.asarray([3], dtype=jnp.int32),
        out_rows,
        options=opts,
    )
    clamped = np.array([num_tokens - 1, 0, 5], dtype=np.int32)
    want_bits = (
        np.asarray(tokens)
        .view(np.uint16)[clamped]
        .reshape(3, ROW_SUBLANES, hidden_size // ROW_SUBLANES)
    )
    np.testing.assert_array_equal(np.asarray(got).view(np.uint16)[:3], want_bits)

    # Negative count clamps to 0 (leaves all rows unwritten) and oversized count
    # clamps to out_rows (copies all out_rows without OOB DMAs).
    finite_tokens = jnp.asarray(
        rng.uniform(-2.0, 2.0, size=(num_tokens, hidden_size)), dtype=jnp.bfloat16
    )
    full_index = np.arange(out_rows, dtype=np.int32) % num_tokens
    got_neg = _run_copy_send_rows_checked(
        finite_tokens,
        jnp.asarray(full_index),
        jnp.asarray([-3], dtype=jnp.int32),
        out_rows,
        options=opts,
    )
    assert np.all(np.isnan(np.asarray(got_neg, dtype=np.float32)))

    got_over = _run_copy_send_rows_checked(
        finite_tokens,
        jnp.asarray(full_index),
        jnp.asarray([out_rows + 5], dtype=jnp.int32),
        out_rows,
        options=opts,
    )
    want_over_bits = (
        np.asarray(finite_tokens)
        .view(np.uint16)[full_index]
        .reshape(out_rows, ROW_SUBLANES, hidden_size // ROW_SUBLANES)
    )
    np.testing.assert_array_equal(np.asarray(got_over).view(np.uint16), want_over_bits)


@pytest.mark.tpu_test
@pytest.mark.parametrize("num_tokens", [1, 13, 26, 96])
@pytest.mark.parametrize("out_rows", [48, 80, 128, 144])
@pytest.mark.parametrize("count", [0, 1, 63, 64, 75, 135])
@pytest.mark.parametrize("hidden_size", [2048, 8192])
def test_copy_send_rows_on_tpu(
    num_tokens: int, out_rows: int, count: int, hidden_size: int
) -> None:
    """Verify compiled TPU copy_send_rows bit-exact copy across shapes and tails.

    Args:
        num_tokens: Source token count including non-multiples of 16.
        out_rows: Send buffer row capacity including non-multiples of 64.
        count: Active send row count.
        hidden_size: Hidden dimension width.
    """
    _require_tpu()
    active_count = min(count, out_rows)
    rng = np.random.default_rng(num_tokens + out_rows + active_count + hidden_size)
    tokens = _make_special_bf16_rows(rng, num_tokens, hidden_size)
    send_index = rng.integers(0, num_tokens, size=out_rows, dtype=np.int32)
    send_index[active_count:] = num_tokens + 7

    sent = copy_send_rows(
        tokens,
        jnp.asarray(send_index),
        jnp.asarray([active_count], dtype=jnp.int32),
        out_rows,
    )
    assert sent.shape == (out_rows, ROW_SUBLANES, hidden_size // ROW_SUBLANES)
    got_bits = np.asarray(sent).view(np.uint16)[:active_count]
    want_bits = (
        np.asarray(tokens)
        .view(np.uint16)[send_index[:active_count]]
        .reshape(active_count, ROW_SUBLANES, hidden_size // ROW_SUBLANES)
    )
    np.testing.assert_array_equal(got_bits, want_bits)


@pytest.mark.tpu_test
@pytest.mark.parametrize("hidden_size", [2048, 8192])
def test_copy_send_rows_near_vmem_boundary_on_tpu(hidden_size: int) -> None:
    """Verify copy_send_rows compiles and runs at the copy_send_rows_fits boundary."""
    _require_tpu()
    budget = int(pltpu.get_tpu_info().vmem_capacity_bytes)
    num_tokens = 128
    padded_tokens = -(-num_tokens // _ROWS_PER_TILE) * _ROWS_PER_TILE
    row_bytes = hidden_size * jnp.dtype(jnp.bfloat16).itemsize
    usable = math.floor(budget * _VMEM_UTILIZATION_LIMIT) - _SEND_VMEM_HEADROOM_BYTES
    max_rows = usable // row_bytes - padded_tokens
    assert max_rows > 0
    assert copy_send_rows_fits(
        num_tokens, hidden_size, max_rows, jnp.bfloat16, vmem_budget_bytes=budget
    )
    assert not copy_send_rows_fits(
        num_tokens,
        hidden_size,
        max_rows + 1,
        jnp.bfloat16,
        vmem_budget_bytes=budget,
    )

    rng = np.random.default_rng(hidden_size)
    tokens = _make_special_bf16_rows(rng, num_tokens, hidden_size)
    send_index = rng.integers(0, num_tokens, size=max_rows, dtype=np.int32)
    sent = copy_send_rows(
        tokens,
        jnp.asarray(send_index),
        jnp.asarray([max_rows], dtype=jnp.int32),
        max_rows,
    )
    assert sent.shape == (max_rows, ROW_SUBLANES, hidden_size // ROW_SUBLANES)
    got_bits = np.asarray(sent).view(np.uint16)
    want_bits = (
        np.asarray(tokens)
        .view(np.uint16)[send_index]
        .reshape(max_rows, ROW_SUBLANES, hidden_size // ROW_SUBLANES)
    )
    np.testing.assert_array_equal(got_bits, want_bits)
