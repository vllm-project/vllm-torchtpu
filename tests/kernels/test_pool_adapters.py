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

import contextlib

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


def _configure_copy_slots(monkeypatch, pool, target_slots: int) -> None:
    monkeypatch.setattr(pool_adapters, "_COPY_RING_MAX_SLOTS", target_slots)
    assert pool_adapters._copy_ring_slots(pool, 8) == target_slots


@pytest.mark.parametrize(
    "mode", [pytest.param("tpu", marks=pytest.mark.tpu_test), "interpret"]
)
@pytest.mark.parametrize(
    "debug_checks", [False, True], ids=["debug-checks-off", "debug-checks-on"]
)
@pytest.mark.parametrize(
    "target_slots", [8, 4, 2, 1], ids=["ring-8", "ring-4", "ring-2", "single"]
)
def test_copy_blocks_skips_noop_pairs_and_preserves_chain_order(
    monkeypatch, mode, debug_checks, target_slots
):
    """Run the real copy kernel (TPU or CPU interpret mode) across padded
    src == dst pairs, overlapping chains, duplicate dst entries, and empty
    inputs across N-slot ring (8, 4, 2) and single-slot paths."""
    interpret = mode == "interpret"
    with (
        jax.default_device(jax.devices("cpu")[0])
        if interpret
        else contextlib.nullcontext()
    ):
        pool = _pool()
        _configure_copy_slots(monkeypatch, pool, target_slots)
        before = np.asarray(pool)
        with (
            pl.enable_debug_checks(debug_checks),
            pltpu.force_tpu_interpret_mode(pltpu.InterpretParams(detect_races=True))
            if interpret
            else contextlib.nullcontext(),
        ):
            # All padded (0, 0) no-ops leave the pool unchanged.
            noop_idx = jnp.zeros((8,), dtype=jnp.int32)
            out_noop = pool_adapters.copy_blocks(pool, noop_idx, noop_idx)
            np.testing.assert_array_equal(np.asarray(out_noop), before)
            if interpret:
                assert ipc.races is not None and not ipc.races.races_found

            # Mixed no-ops + overlapping chain: pool[1]=pool[0], pool[2]=pool[1].
            src = jnp.asarray([0, 0, 1, 3, 2], dtype=jnp.int32)
            dst = jnp.asarray([0, 1, 2, 3, 2], dtype=jnp.int32)
            out = pool_adapters.copy_blocks(pool, src, dst)
            expected = before.copy()
            for s, d in zip(np.asarray(src), np.asarray(dst)):
                expected[d] = expected[s]
            np.testing.assert_array_equal(np.asarray(out), expected)
            if interpret:
                assert ipc.races is not None and not ipc.races.races_found

            # Duplicate dst where later pair is a no-op (2 -> 2) preserves pool[2].
            src_dup = jnp.asarray([0, 2, 2], dtype=jnp.int32)
            dst_dup = jnp.asarray([2, 2, 1], dtype=jnp.int32)
            out_dup = pool_adapters.copy_blocks(pool, src_dup, dst_dup)
            expected_dup = before.copy()
            expected_dup[2] = before[0]
            expected_dup[1] = before[0]
            np.testing.assert_array_equal(np.asarray(out_dup), expected_dup)
            if interpret:
                assert ipc.races is not None and not ipc.races.races_found

            # Empty pair list returns pool untouched (omits pallas_call).
            empty = jnp.zeros((0,), dtype=jnp.int32)
            out_empty = pool_adapters.copy_blocks(pool, empty, empty)
            np.testing.assert_array_equal(np.asarray(out_empty), before)


def _collect_unconditional_prims(jaxpr):
    """Collect primitive names executed unconditionally (including loop bodies,
    excluding conditional `cond` branches)."""
    prims = []
    for eqn in jaxpr.eqns:
        name = eqn.primitive.name
        prims.append(name)
        if name == "scan":
            prims.extend(_collect_unconditional_prims(eqn.params["jaxpr"].jaxpr))
        elif name == "while":
            prims.extend(_collect_unconditional_prims(eqn.params["body_jaxpr"].jaxpr))
    return prims


def _collect_all_prims(jaxpr):
    """Collect all primitive names recursively across sub-jaxprs."""
    prims = []
    for eqn in jaxpr.eqns:
        name = eqn.primitive.name
        prims.append(name)
        if name == "cond":
            for br in eqn.params["branches"]:
                prims.extend(_collect_all_prims(br.jaxpr))
        elif name == "scan":
            prims.extend(_collect_all_prims(eqn.params["jaxpr"].jaxpr))
        elif name == "while":
            for k in ("cond_jaxpr", "body_jaxpr"):
                prims.extend(_collect_all_prims(eqn.params[k].jaxpr))
    return prims


@pytest.mark.parametrize("with_in_pool", [False, True])
@pytest.mark.parametrize(
    ("pool_shape", "expected_slots"),
    [
        ((NB, BS, KH, PACK, LANES), 8),  # 64 KiB -> ring-8
        ((NB, 128, 64, 2, 2, LANES), 4),  # 8 MiB -> ring-4 (32 MiB / 8 MiB)
        ((NB, 128, 128, 4, 2, LANES), 1),  # 32 MiB -> single
    ],
    ids=["small-block", "medium-block", "large-block"],
)
def test_copy_blocks_gates_dmas_on_src_ne_dst_and_skips_empty_launch(
    with_in_pool, pool_shape, expected_slots
):
    """Verify _copy_blocks_unchecked gates all HBM DMAs behind conditionals,
    keeps pl.debug_check unconditional when in_pool is passed, and omits
    pallas_call when na == 0."""
    na = 8
    pool = jax.ShapeDtypeStruct(pool_shape, jnp.bfloat16)
    assert pool_adapters._copy_ring_slots(pool, na) == expected_slots
    src = jnp.zeros((na,), dtype=jnp.int32)
    dst = jnp.zeros((na,), dtype=jnp.int32)
    in_pool = jnp.ones((na,), dtype=jnp.bool_) if with_in_pool else None

    jaxpr = jax.make_jaxpr(pool_adapters._copy_blocks_unchecked)(
        pool, src, dst, in_pool=in_pool
    )
    pallas_eqns = [e for e in jaxpr.jaxpr.eqns if e.primitive.name == "pallas_call"]
    assert len(pallas_eqns) == 1

    kernel_jaxpr = pallas_eqns[0].params["jaxpr"]
    grid = pallas_eqns[0].params["grid_mapping"].grid
    uncond_prims = _collect_unconditional_prims(kernel_jaxpr)
    all_prims = _collect_all_prims(kernel_jaxpr)
    if expected_slots > 1:
        assert grid == (1,)
        assert any(p in uncond_prims for p in ("scan", "while"))
        assert "select_n" not in uncond_prims
        assert all_prims.count("dma_start") > 2
    else:
        assert grid == (na,)
        assert all_prims.count("dma_start") == 2
        assert all_prims.count("dma_wait") == 2
    assert "dma_start" not in uncond_prims
    assert "dma_wait" not in uncond_prims
    assert "dma_start" in all_prims
    assert "dma_wait" in all_prims

    if with_in_pool:
        assert "check" in uncond_prims
    else:
        assert "check" not in all_prims

    empty = jnp.zeros((0,), dtype=jnp.int32)
    empty_in_pool = jnp.zeros((0,), dtype=jnp.bool_) if with_in_pool else None
    empty_jaxpr = jax.make_jaxpr(pool_adapters._copy_blocks_unchecked)(
        pool, empty, empty, in_pool=empty_in_pool
    )
    assert not any(e.primitive.name == "pallas_call" for e in empty_jaxpr.jaxpr.eqns)


@pytest.mark.parametrize("na", [1, 2, 4], ids=["single-slot", "ring-2", "ring-4"])
def test_copy_blocks_unchecked_interpret_skips_oob_noop_and_catches_oob_copy(na):
    """Prove dynamically in CPU interpret mode that src == dst skips the HBM
    DMAs (out-of-range [NB] -> [NB] is untouched and does not raise) while
    src != dst executes the HBM DMA (out-of-range [NB] -> [0] raises)."""
    with (
        jax.default_device(jax.devices("cpu")[0]),
        pltpu.force_tpu_interpret_mode(pltpu.InterpretParams(detect_races=True)),
    ):
        pool = _pool()
        assert pool_adapters._copy_ring_slots(pool, na) == na
        before = np.asarray(pool)
        oob_noop = jnp.full((na,), NB, dtype=jnp.int32)
        out = pool_adapters._copy_blocks_unchecked(pool, oob_noop, oob_noop)
        np.testing.assert_array_equal(np.asarray(out), before)

        oob_src = jnp.asarray([NB] + [0] * (na - 1), dtype=jnp.int32)
        oob_dst = jnp.asarray([0] * na, dtype=jnp.int32)
        with pytest.raises((IndexError, jax.errors.JaxRuntimeError)):
            pool_adapters._copy_blocks_unchecked(pool, oob_src, oob_dst)


@pytest.mark.parametrize(
    "mode", [pytest.param("tpu", marks=pytest.mark.tpu_test), "interpret"]
)
@pytest.mark.parametrize(
    "debug_checks", [False, True], ids=["debug-checks-off", "debug-checks-on"]
)
@pytest.mark.parametrize(
    "target_slots", [8, 4, 2, 1], ids=["ring-8", "ring-4", "ring-2", "single"]
)
def test_copy_blocks_hazards_and_multibatch(
    monkeypatch, mode, debug_checks, target_slots
):
    """Verify exact sequential semantics across ring wrap-around (>8 pairs),
    RAW chains, WAW overwrites, WAR shifts/swaps, RAR broadcasts, and mixed
    random fuzz sequences on N-slot ring (8, 4, 2) and single-slot paths (TPU +
    CPU interpret with detect_races)."""
    interpret = mode == "interpret"
    nb_big = 16
    with (
        jax.default_device(jax.devices("cpu")[0])
        if interpret
        else contextlib.nullcontext()
    ):
        rng = np.random.default_rng(2026)
        pool = jnp.asarray(
            rng.standard_normal((nb_big, BS, KH, PACK, LANES)), dtype=jnp.bfloat16
        )
        _configure_copy_slots(monkeypatch, pool, target_slots)
        before = np.asarray(pool)

        cases = [
            # Multi-batch disjoint + partial tail + interspersed no-ops (> 8 pairs)
            (
                [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 2, 3, 4, 5, 6, 7, 8, 9],
                [15, 14, 13, 12, 11, 10, 9, 8, 8, 9, 7, 6, 2, 5, 4, 3, 2, 1, 0, 9],
            ),
            # Long RAW chain (forces flush on every step)
            (list(range(0, 12)), list(range(1, 13))),
            # WAW overwrites with and without intervening no-ops
            ([0, 1, 2, 3, 4, 5, 6, 7, 8], [2, 2, 2, 2, 5, 2, 5, 2, 5]),
            # WAR reverse shift (every block must receive the OLD neighbor)
            (list(range(1, 14)), list(range(0, 13))),
            # RAR broadcast (same source copied to 10 distinct destinations)
            ([3] * 10, [0, 1, 2, 4, 5, 6, 7, 8, 9, 10]),
            # 3-way swap via temp slot (WAR + RAW within same batch)
            ([0, 1, 3], [3, 0, 1]),
            # Random fuzz with dense hazards and ~1/16 (~6%) no-ops
            (
                rng.integers(0, nb_big, size=36).tolist(),
                rng.integers(0, nb_big, size=36).tolist(),
            ),
        ]

        with (
            pl.enable_debug_checks(debug_checks),
            pltpu.force_tpu_interpret_mode(pltpu.InterpretParams(detect_races=True))
            if interpret
            else contextlib.nullcontext(),
        ):
            for src_list, dst_list in cases:
                src = jnp.asarray(src_list, dtype=jnp.int32)
                dst = jnp.asarray(dst_list, dtype=jnp.int32)
                out = pool_adapters.copy_blocks(pool, src, dst)
                expected = before.copy()
                for s, d in zip(src_list, dst_list):
                    expected[d] = expected[s]
                np.testing.assert_array_equal(np.asarray(out), expected)
                if interpret:
                    assert ipc.races is not None and not ipc.races.races_found


@pytest.mark.parametrize(
    ("shape", "na", "budget", "expected"),
    [
        ((NB, 64, 2, 2, 128), 128, None, 8),  # 64 KiB -> 8
        ((NB, 128, 4, 2, 128), 128, None, 8),  # 256 KiB -> 8
        ((NB, 128, 16, 2, 128), 128, None, 8),  # 1 MiB -> 8
        ((NB, 64, 64, 2, 2, 128), 128, None, 8),  # 4 MiB -> 8 (within 32 MiB)
        ((NB, 128, 64, 2, 2, 128), 128, None, 4),  # 8 MiB -> 4
        ((NB, 64, 128, 4, 2, 128), 128, None, 2),  # 16 MiB -> 2
        ((NB, 128, 128, 4, 2, 128), 128, None, 1),  # 32 MiB -> 1 (single-slot)
        ((NB, 128, 128, 4, 2, 128), 128, 64 << 20, 2),  # 32 MiB w/ 64 MiB -> 2
        ((NB, 64, 2, 2, 128), 3, None, 3),  # capped by na
        ((NB, 64, 2, 2, 128), 2, None, 2),  # 2 pairs -> ring-2
        ((NB, 64, 2, 2, 128), 1, None, 1),  # 1 pair -> single-slot
    ],
)
def test_copy_ring_slots_respects_budget_and_na(shape, na, budget, expected):
    """Verify static ring slot selection across VMEM budget and na."""
    pool = jax.ShapeDtypeStruct(shape, jnp.bfloat16)
    assert (
        pool_adapters._copy_ring_slots(pool, na, vmem_budget_bytes=budget) == expected
    )


@pytest.mark.parametrize(
    "debug_checks", [False, True], ids=["debug-checks-off", "debug-checks-on"]
)
@pytest.mark.parametrize(
    ("pool_shape", "budget", "expected_slots", "expected_vmem_limit"),
    [
        ((NB, 64, 16, 2, 2, LANES), None, 8, None),  # 1 MiB * 8 = 8 MiB
        ((NB, BS, KH, PACK, LANES), 64 << 20, 8, None),  # 64 KiB -> 512 KiB
        ((NB, 64, 32, 2, 2, LANES), None, 8, 64 << 20),  # 2 MiB * 8 = 16 MiB
        ((NB, 48, 64, 2, 2, LANES), None, 8, 64 << 20),  # 3 MiB * 8 = 24 MiB
        ((NB, 64, 64, 2, 2, LANES), None, 8, 64 << 20),  # 4 MiB * 8 = 32 MiB
        ((NB, 128, 64, 2, 2, LANES), 32 << 20, 4, 64 << 20),  # 8 MiB * 4 = 32 MiB
        ((NB, 128, 64, 2, 2, LANES), 64 << 20, 8, 128 << 20),  # 8 MiB * 8 = 64 MiB
        ((NB, 64, 128, 4, 2, LANES), 64 << 20, 4, 128 << 20),  # 16 MiB * 4 = 64 MiB
        ((NB, 128, 128, 4, 2, LANES), 64 << 20, 2, 128 << 20),  # 32 MiB * 2 = 64 MiB
    ],
    ids=[
        "1mib-below-16mib",
        "small-block-64mib-budget",
        "2mib-at-16mib-boundary",
        "3mib-24mib-between-16-and-32",
        "default-32mib-scratch",
        "explicit-32mib-budget",
        "8mib-block-64mib-budget",
        "16mib-block-64mib-budget",
        "32mib-block-64mib-budget",
    ],
)
def test_copy_blocks_sets_compiler_vmem_limit_at_or_above_16mib(
    debug_checks, pool_shape, budget, expected_slots, expected_vmem_limit
):
    """Verify `copy_blocks` forwards `vmem_budget_bytes` (with debug checks off
    and on), allocates `expected_slots` VMEM scratch slots, raises
    CompilerParams.vmem_limit_bytes when ring scratch is at least 16 MiB, and
    lowers cleanly for TPU."""
    pool = jax.ShapeDtypeStruct(pool_shape, jnp.bfloat16)
    src = jnp.zeros((8,), dtype=jnp.int32)
    dst = jnp.zeros((8,), dtype=jnp.int32)
    assert (
        pool_adapters._copy_ring_slots(pool, 8, vmem_budget_bytes=budget)
        == expected_slots
    )
    extra = {} if budget is None else {"vmem_budget_bytes": budget}
    with pl.enable_debug_checks(debug_checks):
        jaxpr = jax.make_jaxpr(
            lambda p, s, d: pool_adapters.copy_blocks(p, s, d, **extra)
        )(pool, src, dst)
        pallas_eqns = [e for e in jaxpr.jaxpr.eqns if e.primitive.name == "pallas_call"]
        assert len(pallas_eqns) == 1
        cp = pallas_eqns[0].params.get("compiler_params")
        actual_limit = cp.vmem_limit_bytes if cp is not None else None
        assert actual_limit == expected_vmem_limit
        vmem_refs = [
            iv
            for iv in pallas_eqns[0].params["jaxpr"].invars
            if getattr(iv.aval, "memory_space", None) == pltpu.VMEM
        ]
        assert len(vmem_refs) == 1
        assert vmem_refs[0].aval.shape == (expected_slots, *pool_shape[1:])
        assert pallas_eqns[0].params["grid_mapping"].grid == (
            (1,) if expected_slots > 1 else (8,)
        )

        lowered = (
            jax.jit(lambda p, s, d: pool_adapters.copy_blocks(p, s, d, **extra))
            .trace(pool, src, dst)
            .lower(lowering_platforms=("tpu",))
        )
        assert "_copy_kernel" in lowered.as_text()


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
