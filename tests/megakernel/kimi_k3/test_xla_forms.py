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
"""The dot form and row sum kernels (CPU, Pallas TPU interpret mode, the MXU
ops emulated): products on operands whose every sum is exact, so any K order
gives the same bits, and row sums in exactly the order ``xla_forms`` states,
on values whose sums depend on it (squares exact, so a CPU multiply-add gives
the same bits). That order itself is XLA's on device."""

import jax.numpy as jnp
import ml_dtypes
import numpy as np
import pytest
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.megakernel.kimi_k3.kernels import xla_forms as xf

pytestmark = pytest.mark.cpu_test


def _fold(block):
    """``xla_forms.fold128`` of ``[r, 128]`` F32 rows, in NumPy."""
    t = block.T
    r = t[0:8].copy()
    for j in range(1, 16):
        r = r + t[8 * j : 8 * j + 8]
    return ((r[0] + r[4]) + (r[2] + r[6])) + ((r[1] + r[5]) + (r[3] + r[7]))


def _window_sums(values, window):
    total = np.zeros(values.shape[0], np.float32)
    for start in range(0, values.shape[1], window):
        tiles = [
            values[:, t : t + 128]
            for t in range(start, min(values.shape[1], start + window), 128)
        ]
        part = tiles[0]
        for tile in tiles[1:]:
            part = part + tile
        total = _fold(part) + total
    return total


def test_dots_match_the_products_and_sum_in_xla_order(emulated_mxu):
    rng = np.random.default_rng(5)
    # 896-deep windows (a 128-deep pass each) and a 256 remainder; 1280 and 768.
    depth = 2048
    # Sparse rows of signed powers of two up to 32 and weights in {-1, 0, 1}:
    # every product is an integer below 4096, its sum exact and its square too.
    x = (
        rng.choice([-1, 1], (xf.ROWS, depth))
        * 2.0 ** rng.integers(0, 6, (xf.ROWS, depth))
        * (rng.random((xf.ROWS, depth)) < 0.2)
    ).astype(ml_dtypes.bfloat16)
    weights = [
        rng.integers(-1, 2, (2, depth, width)).astype(ml_dtypes.bfloat16)
        for width in (384, 512, 128)
    ]
    products = [
        xf.Product(896),
        xf.Product(1280, "squares", 512),
        xf.Product(768, "rounded", 128),
    ]
    with pltpu.force_tpu_interpret_mode():
        (got0, none), (got1, squares_got), (got2, rounded_got) = xf.dots(
            jnp.asarray(x), [jnp.asarray(w) for w in weights], 1, products
        )
    assert none is None
    got = [got0, got1, got2]
    want = [x.astype(np.float32) @ w[1].astype(np.float32) for w in weights]
    for g, w in zip(got, want, strict=True):
        np.testing.assert_array_equal(np.asarray(g), w)
    squares = _window_sums(want[1] * want[1], 512)
    rounded = _window_sums(want[2].astype(ml_dtypes.bfloat16).astype(np.float32), 128)
    np.testing.assert_array_equal(np.asarray(squares_got), squares)
    np.testing.assert_array_equal(np.asarray(rounded_got), rounded)


def test_row_square_sums_sum_in_xla_order():
    rng = np.random.default_rng(6)
    x = rng.standard_normal((256, 3584)) * 2.0 ** rng.integers(-8, 8, (256, 3584))
    x = x.astype(ml_dtypes.bfloat16).astype(
        np.float32
    )  # 8 significant bits: exact squares
    with pltpu.force_tpu_interpret_mode():
        got = xf.row_square_sums(jnp.asarray(x), 1280)
    want = _window_sums(x * x, 1280)
    assert not np.array_equal(want, np.sum(x * x, axis=1, dtype=np.float32))
    np.testing.assert_array_equal(np.asarray(got), want)


def test_split_windows_add_each_part_in_turn(emulated_mxu):
    rng = np.random.default_rng(7)
    depth, width, split_row = 1792, 384, 736  # two 896-deep windows
    passes = [
        (w0 + k0, d)
        for w0 in (0, 896)
        for k0, d in ((0, 256), (256, 256), (512, 256), (768, 128))
    ]
    # One value per row in each MXU pass, of spread magnitudes: each pass's
    # product is exact, so only the order the passes are added in sets the bits.
    x = np.zeros((xf.ROWS, depth), np.float32)
    rows = np.arange(xf.ROWS)
    for k0, d in passes:
        x[rows, k0 + rng.integers(0, d, xf.ROWS)] = rng.standard_normal(
            xf.ROWS
        ) * 2.0 ** rng.integers(-12, 12, xf.ROWS)
    x = x.astype(ml_dtypes.bfloat16)
    w = rng.standard_normal((1, depth, width)).astype(ml_dtypes.bfloat16)

    def form(split):
        total = np.zeros((xf.ROWS, width), np.float32)
        part = None
        for k0, d in passes:
            p = (
                x[:, k0 : k0 + d].astype(np.float64)
                @ w[0, k0 : k0 + d].astype(np.float64)
            ).astype(np.float32)
            part = p if part is None else part + p
            if (k0 + d) % 896 == 0 or (split and (k0 + d) % 896 == 768):
                total, part = total + part, None
        return total

    whole, parts = form(False), form(True)
    want = parts.copy()
    want[:split_row, :256] = whole[:split_row, :256]
    assert not np.array_equal(whole, parts)
    product = xf.Product(
        896, split=768, split_tiles=((0, 256, split_row), (256, width, 0))
    )
    with pltpu.force_tpu_interpret_mode():
        ((got, _),) = xf.dots(jnp.asarray(x), [jnp.asarray(w)], 0, [product])
    np.testing.assert_array_equal(np.asarray(got), want)


def test_dots_take_rows_in_blocks(emulated_mxu):
    rng = np.random.default_rng(8)
    depth, width = 512, 384
    x = rng.integers(-4, 5, (2 * xf.ROWS, depth)).astype(ml_dtypes.bfloat16)
    w = rng.integers(-1, 2, (1, depth, width)).astype(ml_dtypes.bfloat16)
    with pltpu.force_tpu_interpret_mode():
        ((got, _),) = xf.dots(jnp.asarray(x), [jnp.asarray(w)], 0, [xf.Product(depth)])
    want = x.astype(np.float32) @ w[0].astype(np.float32)
    np.testing.assert_array_equal(np.asarray(got), want)


def test_scaled_products_round_in_the_kernel(emulated_mxu):
    rng = np.random.default_rng(9)
    depth, width, scale = 512, 256, 0.18033688
    x = rng.standard_normal((xf.ROWS, depth)).astype(ml_dtypes.bfloat16)
    w = rng.standard_normal((1, depth, width)).astype(ml_dtypes.bfloat16)
    with pltpu.force_tpu_interpret_mode():
        ((plain, _), (scaled, _)) = xf.dots(
            jnp.asarray(x),
            [jnp.asarray(w)] * 2,
            0,
            [xf.Product(depth), xf.Product(depth, scale=scale)],
        )
    assert scaled.dtype == jnp.bfloat16
    want = (plain * np.float32(scale)).astype(jnp.bfloat16)
    np.testing.assert_array_equal(np.asarray(scaled), np.asarray(want))


def test_column_windows_cut_their_own_tiles(emulated_mxu):
    rng = np.random.default_rng(10)
    # Two column windows, each cut into tiles of 256, 256 and 128 columns.
    depth, width, columns = 768, 1280, 640
    # One value per row in each 256-deep pass, of spread magnitudes: each pass's
    # product is exact, so only the order the passes are added in sets the bits.
    x = np.zeros((xf.ROWS, depth), np.float32)
    rows = np.arange(xf.ROWS)
    for k0 in range(0, depth, 256):
        x[rows, k0 + rng.integers(0, 256, xf.ROWS)] = rng.standard_normal(
            xf.ROWS
        ) * 2.0 ** rng.integers(-12, 12, xf.ROWS)
    x = x.astype(ml_dtypes.bfloat16)
    w = rng.standard_normal((1, depth, width)).astype(ml_dtypes.bfloat16)
    p0, p1, p2 = (
        (
            x[:, k0 : k0 + 256].astype(np.float64)
            @ w[0, k0 : k0 + 256].astype(np.float64)
        ).astype(np.float32)
        for k0 in range(0, depth, 256)
    )
    want = (p0 + p1) + p2
    for c0 in (0, columns):  # each window's first tile pops after the first pass
        tile = slice(c0, c0 + 256)
        want[:, tile] = p0[:, tile] + (p1[:, tile] + p2[:, tile])
    assert not np.array_equal(want, (p0 + p1) + p2)
    product = xf.Product(
        depth,
        split=256,
        split_tiles=((0, 256, 0), (columns, columns + 256, 0)),
        columns=columns,
    )
    steps = [(0, 256), (256, 256), (512, 128), (640, 256), (896, 256), (1152, 128)]
    assert product.column_steps(width) == steps
    with pltpu.force_tpu_interpret_mode():
        ((got, _),) = xf.dots(jnp.asarray(x), [jnp.asarray(w)], 0, [product])
    np.testing.assert_array_equal(np.asarray(got), want)
