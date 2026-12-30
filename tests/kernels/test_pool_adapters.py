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
"""TPU roundtrip tests for the unified-pool region adapters."""

import base64
import contextlib
import functools
import re

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax._src.pallas.mosaic.interpret import interpret_pallas_call as ipc
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels import pool_adapters

# The real RPA v3 bf16 layout: (blocks, block_size, heads_x2 // packing,
# kv_packing, padded_head) with packing 2.
NB, BS, KH, PACK, LANES = 4, 64, 2, 2, 128
TOK_BYTES = KH * PACK * LANES * 2  # bf16 pool


def _pool():
    rng = np.random.default_rng(0)
    return jnp.asarray(
        rng.standard_normal((NB, BS, KH, PACK, LANES)), dtype=jnp.bfloat16
    )


@pytest.mark.tpu_test
def test_f32_region_roundtrip_preserves_complement():
    pool = _pool()
    before = np.asarray(pool)
    idx = jnp.asarray([2, 1], dtype=jnp.int32)
    ntok = 32  # f32 region of 32 tokens at block start
    rows = ntok * TOK_BYTES // (4 * LANES)
    rng = np.random.default_rng(1)
    vals = jnp.asarray(rng.standard_normal((2, rows, LANES)), dtype=jnp.float32)

    pool = pool_adapters.scatter_region(pool, vals, idx, tok0=0, ntok=ntok)
    got = pool_adapters.gather_region(
        pool, idx, tok0=0, ntok=ntok, out_dtype=jnp.float32
    )

    np.testing.assert_array_equal(np.asarray(got), np.asarray(vals))
    # Tokens outside the region are untouched.
    after = np.asarray(pool)
    np.testing.assert_array_equal(after[:, ntok:], before[:, ntok:])
    untouched_blocks = [b for b in range(NB) if b not in (1, 2)]
    np.testing.assert_array_equal(after[untouched_blocks], before[untouched_blocks])


@pytest.mark.tpu_test
def test_same_dtype_region_roundtrip():
    pool = _pool()
    idx = jnp.asarray([3, 0], dtype=jnp.int32)
    tok0, ntok = 32, 8  # conv-style slot after the ssm region
    rows = ntok * TOK_BYTES // (2 * LANES)
    rng = np.random.default_rng(2)
    vals = jnp.asarray(rng.standard_normal((2, rows, LANES)), dtype=jnp.bfloat16)

    pool = pool_adapters.scatter_region(pool, vals, idx, tok0=tok0, ntok=ntok)
    got = pool_adapters.gather_region(
        pool, idx, tok0=tok0, ntok=ntok, out_dtype=jnp.bfloat16
    )

    np.testing.assert_array_equal(np.asarray(got), np.asarray(vals))


@pytest.mark.tpu_test
@pytest.mark.parametrize(
    "debug_checks", [False, True], ids=["debug-checks-off", "debug-checks-on"]
)
def test_copy_blocks(debug_checks):
    """With `pl.enable_debug_checks`, the copy kernel also runs `pl.debug_check`
    on every pair. On TPU a check that fires halts the core, so only valid
    pairs run here: a check that fired on them would leave the pool uncopied
    and fail the test."""
    pool = _pool()
    before = np.asarray(pool)
    src = jnp.asarray([0, 2], dtype=jnp.int32)
    dst = jnp.asarray([3, 1], dtype=jnp.int32)

    with pl.enable_debug_checks(debug_checks):
        pool = pool_adapters.copy_blocks(pool, src, dst)

    after = np.asarray(pool)
    np.testing.assert_array_equal(after[3], before[0])
    np.testing.assert_array_equal(after[1], before[2])
    np.testing.assert_array_equal(after[0], before[0])
    np.testing.assert_array_equal(after[2], before[2])


@pytest.mark.parametrize(
    "mode", [pytest.param("tpu", marks=pytest.mark.tpu_test), "interpret"]
)
def test_copy_blocks_multi_skips_noop_pairs_and_oob(mode, monkeypatch):
    """Verify copy_blocks_multi compacts live pairs, skips src==dst pads,
    nulls out-of-range pairs, chunks across staging slots, and copies across
    multiple pools identically on TPU and in race-checked interpret mode."""
    monkeypatch.setattr(pool_adapters, "_COPY_MULTI_MAX_SLOTS", 2)
    interpret = mode == "interpret"
    vmem_budget = (
        pltpu.get_tpu_info_for_chip(pltpu.ChipVersion.TPU_7X, 1).vmem_capacity_bytes
        // 2
        if interpret
        else None
    )
    with (
        jax.default_device(jax.devices("cpu")[0])
        if interpret
        else contextlib.nullcontext()
    ):
        rng = np.random.default_rng(3)
        nb = 40
        pools = [
            jnp.asarray(
                rng.standard_normal((nb, BS, KH, PACK, LANES)), dtype=jnp.bfloat16
            )
            for _ in range(4)
        ]
        before = [np.asarray(p) for p in pools]
        live_src = np.array([2, 5, 11, 20, 7, 13, 19], dtype=np.int32)
        live_dst = np.array([30, 31, 32, 33, 34, 35, 36], dtype=np.int32)
        src = jnp.asarray([2, 0, 5, 4, 99, 11, -1, 20, 7, 1, 13, 19], dtype=jnp.int32)
        dst = jnp.asarray([30, 0, 31, 4, 7, 32, 8, 33, 34, 1, 35, 36], dtype=jnp.int32)
        with (
            pltpu.force_tpu_interpret_mode(pltpu.InterpretParams(detect_races=True))
            if interpret
            else contextlib.nullcontext()
        ):
            out = pool_adapters.copy_blocks_multi(
                pools, src, dst, vmem_budget_bytes=vmem_budget
            )
    for got, want in zip(out, before):
        want = want.copy()
        want[live_dst] = want[live_src]
        np.testing.assert_array_equal(np.asarray(got), want)


@pytest.mark.parametrize("debug_checks", [False, True])
def test_copy_blocks_multi_lowers_for_tpu(debug_checks):
    pools = [jax.ShapeDtypeStruct((64, 16, 2, 2, 128), jnp.bfloat16) for _ in range(3)]
    idx = jax.ShapeDtypeStruct((16,), jnp.int32)
    budget = (
        pltpu.get_tpu_info_for_chip(pltpu.ChipVersion.TPU_7X, 1).vmem_capacity_bytes
        // 2
    )
    message = pool_adapters._replaced_pair_message(64).encode()
    fn = functools.partial(pool_adapters.copy_blocks_multi, vmem_budget_bytes=budget)
    with pl.enable_debug_checks(debug_checks):
        lowered = jax.jit(fn).trace(pools, idx, idx).lower(lowering_platforms=("tpu",))
    text = lowered.as_text()
    assert "callback" not in text
    kernels = [
        (
            name,
            base64.b64decode(
                re.search(r"body\\22: \\22([A-Za-z0-9+/=]+)", cfg).group(1)
            ),
        )
        for cfg, name in re.findall(
            r'backend_config = "(.*?)", kernel_name = "(\w+)"', text
        )
    ]
    assert [name for name, _ in kernels] == ["_copy_multi_kernel"]
    assert (message in kernels[0][1]) == debug_checks


def test_copy_blocks_multi_checks_vmem_budget_and_sets_limit():
    pools = [jax.ShapeDtypeStruct((16, 16, 2, 2, 128), jnp.bfloat16) for _ in range(2)]
    idx = jax.ShapeDtypeStruct((4,), jnp.int32)
    block_bytes = 16 * 2 * 2 * 128 * 2  # 16384 B
    # Exceeding budget for one ping-pong pair raises with the block size.
    too_small = functools.partial(
        pool_adapters.copy_blocks_multi, vmem_budget_bytes=2 * block_bytes - 1
    )
    with pytest.raises(ValueError, match=rf"{block_bytes} bytes"):
        jax.jit(too_small).trace(pools, idx, idx)
    # Fits 1 pair (2 * block_bytes == budget): vmem_limit_bytes is explicitly set.
    budget = 2 * block_bytes
    fn = functools.partial(pool_adapters.copy_blocks_multi, vmem_budget_bytes=budget)
    closed = jax.make_jaxpr(fn)(pools, idx, idx)
    limits = [
        eqn.params["compiler_params"].vmem_limit_bytes
        for eqn in closed.jaxpr.eqns
        if "compiler_params" in eqn.params
    ]
    assert limits == [2 * budget]


@pytest.mark.parametrize(
    "mode", [pytest.param("tpu", marks=pytest.mark.tpu_test), "interpret"]
)
@pytest.mark.parametrize(
    "pairs",
    [
        pytest.param([(10, 11), (11, 20), (0, 0), (12, 13)], id="raw"),
        pytest.param([(5, 6), (4, 5), (0, 0), (12, 13)], id="war"),
        pytest.param([(2, 8), (3, 8), (0, 0), (12, 13)], id="waw"),
        pytest.param([(2, 8), (0, 0), (3, 9), (4, 10)], id="no-overlap"),
    ],
)
def test_copy_blocks_multi_handles_overlapping_pairs(mode, pairs, monkeypatch):
    """Separate RAW, WAR, WAW, and disjoint live pair sets (each padded with
    (0, 0) and spanning >1 chunk, with overlapping pairs placed in the same
    chunk so disabling hazard detection fails raw and waw) copy cleanly with
    no DMA race, matching sequential copy_blocks semantics."""
    monkeypatch.setattr(pool_adapters, "_COPY_MULTI_MAX_SLOTS", 2)
    interpret = mode == "interpret"
    vmem_budget = (
        pltpu.get_tpu_info_for_chip(pltpu.ChipVersion.TPU_7X, 1).vmem_capacity_bytes
        // 2
        if interpret
        else None
    )
    with (
        jax.default_device(jax.devices("cpu")[0])
        if interpret
        else contextlib.nullcontext()
    ):
        rng = np.random.default_rng(11)
        nb = 24
        pools = [
            jnp.asarray(
                rng.standard_normal((nb, BS, KH, PACK, LANES)), dtype=jnp.bfloat16
            )
            for _ in range(3)
        ]
        before = [np.asarray(p) for p in pools]
        src = jnp.asarray([s for s, _ in pairs], dtype=jnp.int32)
        dst = jnp.asarray([d for _, d in pairs], dtype=jnp.int32)
        with (
            pltpu.force_tpu_interpret_mode(pltpu.InterpretParams(detect_races=True))
            if interpret
            else contextlib.nullcontext()
        ):
            out = pool_adapters.copy_blocks_multi(
                pools, src, dst, vmem_budget_bytes=vmem_budget
            )
            jax.block_until_ready(out)
    if interpret:
        assert ipc.races is not None and not ipc.races.races_found
    for got, orig in zip(out, before):
        want = orig.copy()
        for s, d in pairs:
            want[d] = want[s]
        np.testing.assert_array_equal(np.asarray(got), want)


def test_copy_blocks_multi_debug_check_raises_on_the_host():
    """With pl.enable_debug_checks(True) in race-checked interpret mode on CPU,
    valid pairs copy cleanly and out-of-range pairs raise RuntimeError."""
    budget = (
        pltpu.get_tpu_info_for_chip(pltpu.ChipVersion.TPU_7X, 1).vmem_capacity_bytes
        // 2
    )
    copy = jax.jit(
        functools.partial(pool_adapters.copy_blocks_multi, vmem_budget_bytes=budget)
    )
    with (
        jax.default_device(jax.devices("cpu")[0]),
        pl.enable_debug_checks(True),
        pltpu.force_tpu_interpret_mode(pltpu.InterpretParams(detect_races=True)),
    ):
        pools = [_pool(), _pool()]
        before = [np.asarray(p) for p in pools]
        after = copy(
            pools, jnp.asarray([2, 0], jnp.int32), jnp.asarray([3, 0], jnp.int32)
        )
        jax.effects_barrier()
        for got, orig in zip(after, before):
            np.testing.assert_array_equal(np.asarray(got)[3], orig[2])
        with pytest.raises(
            (RuntimeError, jax.errors.JaxRuntimeError),
            match=r"outside \[0, 4\) replaced by the \(0, 0\) padding pair",
        ):
            copy(
                pools,
                jnp.asarray([2, NB], jnp.int32),
                jnp.asarray([3, 1], jnp.int32),
            )
            jax.effects_barrier()


@pytest.mark.tpu_test
@pytest.mark.parametrize(
    "debug_checks", [False, True], ids=["debug-checks-off", "debug-checks-on"]
)
def test_copy_blocks_multi_valid_pairs_on_tpu(debug_checks):
    """Run copy_blocks_multi with valid pairs on TPU with and without debug
    checks, matching test_copy_blocks."""
    pools = [_pool(), _pool(), _pool()]
    before = [np.asarray(p) for p in pools]
    src = jnp.asarray([0, 2], dtype=jnp.int32)
    dst = jnp.asarray([3, 1], dtype=jnp.int32)
    with pl.enable_debug_checks(debug_checks):
        after = pool_adapters.copy_blocks_multi(pools, src, dst)
    for got, orig in zip(after, before):
        arr = np.asarray(got)
        np.testing.assert_array_equal(arr[3], orig[0])
        np.testing.assert_array_equal(arr[1], orig[2])
        np.testing.assert_array_equal(arr[0], orig[0])
        np.testing.assert_array_equal(arr[2], orig[2])


@pytest.mark.parametrize(
    "mode", [pytest.param("tpu", marks=pytest.mark.tpu_test), "interpret"]
)
def test_copy_blocks_replaces_a_pair_outside_the_pool_by_the_null_pair(mode):
    """The real copy kernel, on TPU or in Pallas's TPU interpret mode on the
    host (which raises on a block index outside the pool): each pair that
    joins a live block to an index outside the pool copies nothing. The
    interpret run is pinned to the CPU device, which it needs even where the
    default device is a TPU."""
    interpret = mode == "interpret"
    with (
        jax.default_device(jax.devices("cpu")[0])
        if interpret
        else contextlib.nullcontext()
    ):
        pool = _pool()
        before = np.asarray(pool)
        # Each bad index is joined to a live block, as src and as dst.
        src = jnp.asarray([2, NB, -1, 1, 2**31 - 1, 1], dtype=jnp.int32)
        dst = jnp.asarray([3, 1, 1, NB, 1, -1], dtype=jnp.int32)
        with (
            pltpu.force_tpu_interpret_mode(pltpu.InterpretParams())
            if interpret
            else contextlib.nullcontext()
        ):
            pool = pool_adapters.copy_blocks(pool, src, dst)
        after = np.asarray(pool)

    np.testing.assert_array_equal(after[3], before[2])
    for block in (0, 1, 2):
        np.testing.assert_array_equal(after[block], before[block])


def test_copy_blocks_debug_check_raises_on_the_host():
    """With `pl.enable_debug_checks`, the real kernel under `jax.jit` in
    Pallas's TPU interpret mode on the host: valid pairs copy as without the
    flag, and a pair outside the pool raises. The kernel's `pl.debug_check`
    does nothing in interpret mode; the host callback raises. Pinned to the
    CPU device: on a TPU device the program would take the TPU branch, which
    has no callback."""
    copy = jax.jit(pool_adapters.copy_blocks)
    with (
        jax.default_device(jax.devices("cpu")[0]),
        pl.enable_debug_checks(True),
        pltpu.force_tpu_interpret_mode(pltpu.InterpretParams()),
    ):
        pool = _pool()
        before = np.asarray(pool)
        after = np.asarray(
            copy(pool, jnp.asarray([2, 0], jnp.int32), jnp.asarray([3, 0], jnp.int32))
        )
        jax.effects_barrier()
        np.testing.assert_array_equal(after[3], before[2])
        with pytest.raises(
            (RuntimeError, jax.errors.JaxRuntimeError),
            match=r"outside \[0, 4\) replaced by the \(0, 0\) padding pair",
        ):
            copy(pool, jnp.asarray([2, NB], jnp.int32), jnp.asarray([3, 1], jnp.int32))
            jax.effects_barrier()


@pytest.mark.tpu_test
def test_unaligned_region_gcd_decomposition_roundtrip():
    # tok0=12, ntok=8: 12 % 8 != 0, so the region moves as two aligned
    # 4-token chunks; the bytes round-trip exactly.
    pool = _pool()
    before = np.asarray(pool)
    idx = jnp.asarray([2, 0], dtype=jnp.int32)
    tok0, ntok = 12, 8
    rows = ntok * TOK_BYTES // (4 * LANES)
    rng = np.random.default_rng(7)
    vals = jnp.asarray(rng.standard_normal((2, rows, LANES)), dtype=jnp.float32)

    pool = pool_adapters.scatter_region(pool, vals, idx, tok0=tok0, ntok=ntok)
    got = pool_adapters.gather_region(
        pool, idx, tok0=tok0, ntok=ntok, out_dtype=jnp.float32
    )

    np.testing.assert_array_equal(np.asarray(got), np.asarray(vals))
    after = np.asarray(pool)
    np.testing.assert_array_equal(after[:, :tok0], before[:, :tok0])
    np.testing.assert_array_equal(after[:, tok0 + ntok :], before[:, tok0 + ntok :])


def test_out_of_block_region_rejected():
    pool = _pool()
    idx = jnp.asarray([0], dtype=jnp.int32)
    with pytest.raises(AssertionError):
        pool_adapters.gather_region(pool, idx, tok0=48, ntok=32, out_dtype=jnp.float32)


def test_view_wider_than_pool_lanes_rejected():
    pool = _pool()
    idx = jnp.asarray([0], dtype=jnp.int32)
    with pytest.raises(ValueError, match="wider than the pool"):
        pool_adapters.gather_region(
            pool, idx, tok0=0, ntok=8, out_dtype=jnp.float32, out_lanes=2 * LANES
        )
    vals = jnp.zeros((1, 4, 2 * LANES), jnp.float32)
    with pytest.raises(ValueError, match="wider than the pool"):
        pool_adapters.scatter_region(pool, vals, idx, tok0=0, ntok=8)


@pytest.mark.tpu_test
class TestSidePoolGeometry:
    """The envelope side pool: bf16 (nb, 1, rows, 128), same-dtype payload.

    The side pool is typed bf16 (the conv payload dtype): the adapters'
    cross-dtype bitcast does NOT roundtrip for an int8 pool with bf16
    values at this geometry, so same-dtype access is required here.
    """

    NB, ROWS, LANES = 4, 48, 128

    def _side_pool(self):
        import jax.numpy as jnp

        vals = jnp.arange(self.NB * self.ROWS * self.LANES, dtype=jnp.int32) % 251
        return vals.astype(jnp.bfloat16).reshape(self.NB, 1, self.ROWS, self.LANES)

    def test_bf16_roundtrip_on_side_pool(self):
        import jax.numpy as jnp

        from vllm_torchtpu.kernels import pool_adapters

        pool = self._side_pool()
        idx = jnp.array([2, 1], dtype=jnp.int32)
        got = pool_adapters.gather_region(
            pool, idx, tok0=0, ntok=1, out_dtype=jnp.bfloat16
        )
        assert got.shape == (2, self.ROWS, self.LANES)
        new_vals = got[::-1]
        pool2 = pool_adapters.scatter_region(pool, new_vals, idx, tok0=0, ntok=1)
        got2 = pool_adapters.gather_region(
            pool2, idx, tok0=0, ntok=1, out_dtype=jnp.bfloat16
        )
        assert (got2 == new_vals).all()
        # untouched block intact
        assert (pool2[0] == pool[0]).all()

    def test_copy_blocks_on_side_pool(self):
        import jax.numpy as jnp

        from vllm_torchtpu.kernels import pool_adapters

        pool = self._side_pool()
        src = jnp.array([3, 0], dtype=jnp.int32)
        dst = jnp.array([1, 2], dtype=jnp.int32)
        pool2 = pool_adapters.copy_blocks(pool, src, dst)
        assert (pool2[1] == pool[3]).all()
        assert (pool2[2] == pool[0]).all()
        assert (pool2[0] == pool[0]).all()
        assert (pool2[3] == pool[3]).all()


@pytest.mark.tpu_test
class TestInt8PoolPairs:
    """Adapter dtype pairs an int8-born pool needs: f32 ssm (ratio 4) and
    bf16 conv (ratio 2), at a real in-block geometry (block 512-token
    envelope: payload rows are int8 bytes, lanes 128)."""

    NB, BS, ROWS, LANES = 4, 1, 1024, 128  # 1024 int8 rows = 512 bf16 / 256 f32

    def _pool(self):
        import jax.numpy as jnp

        vals = (
            jnp.arange(self.NB * self.BS * self.ROWS * self.LANES, dtype=jnp.int32)
            % 251
        )
        return vals.astype(jnp.int8).reshape(self.NB, self.BS, self.ROWS, self.LANES)

    def _roundtrip(self, out_dtype, rows_out):
        # Byte-level check (arbitrary bytes make NaNs; float == is unusable):
        # gather blocks [2,1], scatter them back swapped, and assert the
        # int8 bytes of the blocks swapped exactly.
        import jax.numpy as jnp

        from vllm_torchtpu.kernels import pool_adapters

        pool = self._pool()
        idx = jnp.array([2, 1], dtype=jnp.int32)
        got = pool_adapters.gather_region(
            pool, idx, tok0=0, ntok=self.BS, out_dtype=out_dtype
        )
        assert got.shape == (2, rows_out, self.LANES), got.shape
        pool2 = pool_adapters.scatter_region(pool, got[::-1], idx, tok0=0, ntok=self.BS)
        assert (pool2[2] == pool[1]).all()
        assert (pool2[1] == pool[2]).all()
        assert (pool2[0] == pool[0]).all()

    def test_f32_roundtrip_on_int8_pool(self):
        import jax.numpy as jnp

        self._roundtrip(jnp.float32, self.ROWS // 4)

    def test_bf16_roundtrip_on_int8_pool(self):
        import jax.numpy as jnp

        self._roundtrip(jnp.bfloat16, self.ROWS // 2)


@pytest.mark.tpu_test
class TestInt8Pool3D:
    """1-byte pools as 3-D (nb, rows, lanes): the block ref is 2-D, so
    the bitcast follows the old validated sublane convention."""

    NB, ROWS, LANES = 4, 1024, 128

    def _pool(self):
        import jax.numpy as jnp

        vals = jnp.arange(self.NB * self.ROWS * self.LANES, dtype=jnp.int32) % 251
        return vals.astype(jnp.int8).reshape(self.NB, self.ROWS, self.LANES)

    def _roundtrip(self, out_dtype, ratio):
        # Byte-level swap check; float == is unusable on arbitrary bytes.
        import jax.numpy as jnp

        from vllm_torchtpu.kernels import pool_adapters

        pool = self._pool()
        idx = jnp.array([2, 1], dtype=jnp.int32)
        got = pool_adapters.gather_region(
            pool, idx, tok0=0, ntok=self.ROWS, out_dtype=out_dtype
        )
        assert got.shape == (2, self.ROWS // ratio, self.LANES), got.shape
        pool2 = pool_adapters.scatter_region(
            pool, got[::-1], idx, tok0=0, ntok=self.ROWS
        )
        assert (pool2[2] == pool[1]).all()
        assert (pool2[1] == pool[2]).all()
        assert (pool2[0] == pool[0]).all()

    def test_f32_roundtrip_3d(self):
        import jax.numpy as jnp

        self._roundtrip(jnp.float32, 4)

    def test_bf16_roundtrip_3d(self):
        import jax.numpy as jnp

        self._roundtrip(jnp.bfloat16, 2)

    def test_partial_range_f32_3d(self):
        import jax.numpy as jnp

        from vllm_torchtpu.kernels import pool_adapters

        pool = self._pool()
        idx = jnp.array([3], dtype=jnp.int32)
        # second half of the block only; complement must be intact
        half = self.ROWS // 2
        got = pool_adapters.gather_region(
            pool, idx, tok0=half, ntok=half, out_dtype=jnp.float32
        )
        # 1.5f has no NaN issues: safe for float comparison.
        new_vals = jnp.full_like(got, 1.5)
        pool2 = pool_adapters.scatter_region(pool, new_vals, idx, tok0=half, ntok=half)
        assert (pool2[3, :half] == pool[3, :half]).all()
        got2 = pool_adapters.gather_region(
            pool2, idx, tok0=half, ntok=half, out_dtype=jnp.float32
        )
        assert (got2 == new_vals).all()


@pytest.mark.tpu_test
class TestFp8PoolSsmPattern:
    """The fp8-config ssm access: f32 region at tok0=0 (partial range from
    row 0) of a 1-byte 4-D pool — the exact production corner."""

    NB, BS, LANES = 4, 1024, 128

    def test_partial_from_zero_f32_on_fp8_pool(self):
        import jax.numpy as jnp

        from vllm_torchtpu.kernels import pool_adapters

        vals = jnp.arange(self.NB * self.BS * self.LANES, dtype=jnp.int32) % 251
        pool = (
            vals.astype(jnp.int8)
            .reshape(self.NB, self.BS, self.LANES)
            .view(jnp.float8_e4m3fn)
        )
        idx = jnp.array([2], dtype=jnp.int32)
        half = self.BS // 2
        got = pool_adapters.gather_region(
            pool, idx, tok0=0, ntok=half, out_dtype=jnp.float32
        )
        new_vals = jnp.full_like(got, 1.5)
        pool2 = pool_adapters.scatter_region(pool, new_vals, idx, tok0=0, ntok=half)
        got2 = pool_adapters.gather_region(
            pool2, idx, tok0=0, ntok=half, out_dtype=jnp.float32
        )
        assert (got2 == new_vals).all()
        # complement (rows half..BS) byte-intact
        assert (pool2[2, half:].view(jnp.int8) == pool[2, half:].view(jnp.int8)).all()
        assert (pool2[0].view(jnp.int8) == pool[0].view(jnp.int8)).all()


@pytest.mark.tpu_test
class TestLaneSplitGather:
    """out_lanes narrower than pool lanes: the narrowing happens on the ref
    before the load, so the narrow view is the wide view's own row-major
    reshape — wide row ``r`` supplies narrow rows ``[r * k, (r + 1) * k)``
    for ``k = lanes // out_lanes``. Splitting lanes after the load instead
    would cost a lane-crossing relayout."""

    NB, BS, H2P, PACK, LANES = 3, 64, 2, 2, 256
    OUT_LANES = 128

    def _pool(self):
        import jax.numpy as jnp

        n = self.NB * self.BS * self.H2P * self.PACK * self.LANES
        vals = (jnp.arange(n, dtype=jnp.int32) % 253).astype(jnp.bfloat16)
        return vals.reshape(self.NB, self.BS, self.H2P, self.PACK, self.LANES)

    def test_f32_lane_split_matches_reference(self):
        import jax.numpy as jnp

        from vllm_torchtpu.kernels import pool_adapters

        pool = self._pool()
        idx = jnp.array([2, 0], dtype=jnp.int32)
        wide = pool_adapters.gather_region(
            pool, idx, tok0=0, ntok=self.BS, out_dtype=jnp.float32
        )
        narrow = pool_adapters.gather_region(
            pool,
            idx,
            tok0=0,
            ntok=self.BS,
            out_dtype=jnp.float32,
            out_lanes=self.OUT_LANES,
        )
        ref = wide.reshape(wide.shape[0], -1, self.OUT_LANES)
        assert narrow.shape == ref.shape, (narrow.shape, ref.shape)
        assert (narrow.view(jnp.int32) == ref.view(jnp.int32)).all()

    def test_f32_lane_split_scatter_roundtrip(self):
        import jax.numpy as jnp

        from vllm_torchtpu.kernels import pool_adapters

        pool = self._pool()
        idx = jnp.array([1], dtype=jnp.int32)
        narrow = pool_adapters.gather_region(
            pool,
            idx,
            tok0=0,
            ntok=self.BS,
            out_dtype=jnp.float32,
            out_lanes=self.OUT_LANES,
        )
        pool2 = pool_adapters.scatter_region(pool, narrow, idx, tok0=0, ntok=self.BS)
        # writing back exactly what was read must leave bytes unchanged
        assert (pool2.view(jnp.int16) == pool.view(jnp.int16)).all()


@pytest.mark.tpu_test
class TestLaneSplitWindow:
    """out_lanes narrower than pool lanes on the split > 1 window path
    (``_gather_window`` / ``_scatter_window``)."""

    NB, BS, KH, PACK, LANES = 6, 64, 1, 2, 256
    OUT_LANES = 128

    def _pool(self):
        return _arange_pool(
            (self.NB, self.BS, self.KH, self.PACK, self.LANES), jnp.bfloat16
        )

    def _vals(self, num_reqs, ntok):
        # One f32 per pool token row and lane, split into OUT_LANES rows.
        # BF16 values widened to f32, so each word's low half is zero: the
        # pool is BF16, and TPU canonicalizes BF16 NaN payloads and flushes
        # BF16 denormals when it moves the pool, which arbitrary f32 low
        # halves could hit.
        rows = ntok * self.LANES // self.OUT_LANES
        rng = np.random.default_rng(2)
        return jnp.asarray(
            rng.standard_normal((num_reqs, rows, self.OUT_LANES)), dtype=jnp.bfloat16
        ).astype(jnp.float32)

    def test_split_lane_split_matches_per_block_and_roundtrips(self):
        # Manager block = 3 kernel blocks: the window path.
        pool = self._pool()
        mgr = jnp.array([1, 0], dtype=jnp.int32)
        multi = pool_adapters.gather_region(
            pool,
            mgr,
            tok0=0,
            ntok=2 * self.BS,
            out_dtype=jnp.float32,
            out_lanes=self.OUT_LANES,
            split=3,
        )
        singles = jnp.concatenate(
            [
                pool_adapters.gather_region(
                    pool,
                    mgr * 3 + j,
                    tok0=0,
                    ntok=self.BS,
                    out_dtype=jnp.float32,
                    out_lanes=self.OUT_LANES,
                )
                for j in range(2)
            ],
            axis=1,
        )
        assert multi.shape == singles.shape
        assert (multi.view(jnp.int32) == singles.view(jnp.int32)).all()

        vals = self._vals(2, 2 * self.BS)
        pool2 = pool_adapters.scatter_region(
            pool, vals, mgr, tok0=0, ntok=2 * self.BS, split=3
        )
        got = pool_adapters.gather_region(
            pool2,
            mgr,
            tok0=0,
            ntok=2 * self.BS,
            out_dtype=jnp.float32,
            out_lanes=self.OUT_LANES,
            split=3,
        )
        assert (got.view(jnp.int32) == vals.view(jnp.int32)).all()
        # The third kernel block of each manager block is copied through.
        before = np.asarray(pool.view(jnp.int16))
        after = np.asarray(pool2.view(jnp.int16))
        np.testing.assert_array_equal(after[[2, 5]], before[[2, 5]])


@pytest.mark.tpu_test
class TestPartialSelfConsistency:
    """Production needs gather/scatter to be mutual inverses per window
    (linear byte order is NOT the contract — Mosaic bitcast interleaves
    everywhere, full-range included). Map which windows on 1-byte pools
    preserve that: sizes 128/256/512, offsets 0/512, and the two
    compositions."""

    NB, ROWS, LANES = 4, 1024, 128

    def _pool(self):
        import jax.numpy as jnp

        n = self.NB * self.ROWS * self.LANES
        vals = jnp.arange(n, dtype=jnp.int32) % 251
        return vals.astype(jnp.int8).reshape(self.NB, self.ROWS, self.LANES)

    def _scatter_gather_id(self, tok0, ntok):
        # gather∘scatter = id: write known f32 vals, read back
        import jax.numpy as jnp

        from vllm_torchtpu.kernels import pool_adapters

        pool = self._pool()
        idx = jnp.array([2], dtype=jnp.int32)
        rows = (ntok * self.LANES) // 4 // self.LANES
        vals = (jnp.arange(rows * self.LANES, dtype=jnp.float32) + 1.5).reshape(
            1, rows, self.LANES
        )
        pool2 = pool_adapters.scatter_region(pool, vals, idx, tok0=tok0, ntok=ntok)
        got = pool_adapters.gather_region(
            pool2, idx, tok0=tok0, ntok=ntok, out_dtype=jnp.float32
        )
        ok = bool((got == vals).all())
        comp = bool(
            (pool2[2, :tok0] == pool[2, :tok0]).all()
            and (pool2[2, tok0 + ntok :] == pool[2, tok0 + ntok :]).all()
        )
        assert ok and comp, f"tok0={tok0} ntok={ntok} roundtrip={ok} complement={comp}"

    def _gather_scatter_id(self, tok0, ntok):
        # scatter∘gather = id: read, write back, pool bytes unchanged
        import jax.numpy as jnp

        from vllm_torchtpu.kernels import pool_adapters

        pool = self._pool()
        idx = jnp.array([2], dtype=jnp.int32)
        got = pool_adapters.gather_region(
            pool, idx, tok0=tok0, ntok=ntok, out_dtype=jnp.float32
        )
        pool2 = pool_adapters.scatter_region(pool, got, idx, tok0=tok0, ntok=ntok)
        assert bool((pool2 == pool).all()), f"tok0={tok0} ntok={ntok} bytes changed"

    def test_sg_id_w128_t0(self):
        self._scatter_gather_id(0, 128)

    def test_sg_id_w256_t0(self):
        self._scatter_gather_id(0, 256)

    def test_sg_id_w512_t0(self):
        self._scatter_gather_id(0, 512)

    def test_sg_id_w512_t512(self):
        self._scatter_gather_id(512, 512)

    def test_sg_id_w128_t512(self):
        # tok0 % ntok == 0 required: 512 % 128 == 0 ok
        self._scatter_gather_id(512, 128)

    def test_gs_id_w512_t0(self):
        self._gather_scatter_id(0, 512)

    def test_gs_id_w512_t512(self):
        self._gather_scatter_id(512, 512)


def _arange_pool(shape, dtype):
    import math

    n = math.prod(shape)
    return (jnp.arange(n, dtype=jnp.float32) % 251).astype(dtype).reshape(shape)


@pytest.mark.tpu_test
class TestGatherScatterBlocks:
    """split>1: a manager-block token range routes through one DMA window
    per request and equals the per-kernel-block gathers concatenated."""

    def test_split_gather_matches_per_block_gathers(self):
        pool = _arange_pool((12, 16, 2, 128), jnp.bfloat16)
        mgr = jnp.array([0, 1, 2], dtype=jnp.int32)
        multi = pool_adapters.gather_region(
            pool, mgr, tok0=0, ntok=32, out_dtype=jnp.float32, out_lanes=128, split=3
        )
        singles = jnp.concatenate(
            [
                pool_adapters.gather_region(
                    pool,
                    mgr * 3 + j,
                    tok0=0,
                    ntok=16,
                    out_dtype=jnp.float32,
                    out_lanes=128,
                )
                for j in range(2)
            ],
            axis=1,
        )
        assert multi.shape == singles.shape
        assert jnp.array_equal(multi.view(jnp.uint32), singles.view(jnp.uint32))

    def test_split_subblock_region_matches_offset_call(self):
        # a range inside ONE kernel block (the conv shape) routes to the
        # plain path at the kernel-block offset
        pool = _arange_pool((12, 16, 2, 128), jnp.bfloat16)
        mgr = jnp.array([0, 3], dtype=jnp.int32)
        got = pool_adapters.gather_region(
            pool, mgr, tok0=32, ntok=8, out_dtype=jnp.bfloat16, split=3
        )
        want = pool_adapters.gather_region(
            pool, mgr * 3 + 2, tok0=0, ntok=8, out_dtype=jnp.bfloat16
        )
        assert jnp.array_equal(got.view(jnp.uint16), want.view(jnp.uint16))


@pytest.mark.tpu_test
class TestGatherScatterBlocksFp8:
    """fp8 (1-byte) pool with f32 region access — the ratio-4 bitcast on a
    manager-block window (the 397B fp8 serving shape)."""

    def _pool(self):
        # (nb, block, k2p, p, hd): fp8 packing p=4, 5-D like the real cache
        shape = (12, 16, 2, 4, 128)
        import math

        n = math.prod(shape)
        return (
            (jnp.arange(n, dtype=jnp.float32) % 240)
            .astype(jnp.float8_e4m3fn)
            .reshape(shape)
        )

    def test_split_gather_fp8_to_f32_matches_per_block(self):
        pool = self._pool()
        mgr = jnp.array([0, 2], dtype=jnp.int32)
        multi = pool_adapters.gather_region(
            pool, mgr, tok0=0, ntok=32, out_dtype=jnp.float32, out_lanes=128, split=3
        )
        singles = jnp.concatenate(
            [
                pool_adapters.gather_region(
                    pool,
                    mgr * 3 + j,
                    tok0=0,
                    ntok=16,
                    out_dtype=jnp.float32,
                    out_lanes=128,
                )
                for j in range(2)
            ],
            axis=1,
        )
        assert jnp.array_equal(multi.view(jnp.uint32), singles.view(jnp.uint32))

    def test_split_scatter_fp8_roundtrip(self):
        pool = self._pool()
        mgr = jnp.array([1, 3], dtype=jnp.int32)
        vals = pool_adapters.gather_region(
            pool, mgr, tok0=0, ntok=32, out_dtype=jnp.float32, split=3
        )
        new_pool = pool_adapters.scatter_region(
            pool, vals, mgr, tok0=0, ntok=32, split=3
        )
        # pure roundtrip: bytes unchanged everywhere (incl. the
        # copied-through third kernel block of each manager block)
        assert jnp.array_equal(new_pool.view(jnp.uint8), pool.view(jnp.uint8))
