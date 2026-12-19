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
"""Tests for one-shot DMA all-gather collective kernel against lax.all_gather."""

from __future__ import annotations

import contextlib
import ctypes
import dataclasses
import gc
import math
import multiprocessing
import os
import pathlib
from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import lax
from jax._src.pallas.mosaic.interpret import interpret_pallas_call as ipc
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from jax.sharding import Mesh, NamedSharding
from jax.sharding import PartitionSpec as P

from vllm_torchtpu.kernels.collectives.dma_all_gather import (
    DMA_ALL_GATHER_COLLECTIVE_ID,
    dma_all_gather,
)

if TYPE_CHECKING:
    from collections.abc import Iterator
    from multiprocessing.pool import Pool

_SPEC = P("dp", "tp")
_EDGES = np.array([0, -1, 1, -(2**31), 2**31 - 1, -1 << 16, 0x7FFF0000], dtype=np.int32)
_BF16_SPECIAL_BITS = np.array(
    [0x7F7F, 0xFF7F, 0x7F80, 0xFF80, 0x7FC0, 0x0000, 0x8000, 0x0001], dtype=np.uint16
)
_MIX = -1640531535
_WORLD_SIZE = 8
_DEVICE_COUNT_FLAG = "--xla_force_host_platform_device_count"
_CHILD_TIMEOUT_S = 120
_REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]


_DETECT_RACES = pltpu.InterpretParams(detect_races=True)


@dataclasses.dataclass(frozen=True, slots=True)
class _ChainOptions:
    """Parameters for ``_run_chained_gathers``."""

    calls: int
    late_ns: int = 0
    interpret: bool | pltpu.InterpretParams = False


def _build_mesh(dp_size: int, tp_size: int) -> Mesh:
    """Build a 2D (dp, tp) mesh over the first ``dp_size * tp_size`` JAX devices.

    Args:
        dp_size: Data-parallel axis size.
        tp_size: Tensor-parallel axis size.

    Returns:
        Configured ``jax.sharding.Mesh``.
    """
    devices = sorted(jax.devices(), key=lambda dev: dev.id)[: dp_size * tp_size]
    if len(devices) < dp_size * tp_size:
        msg = (
            f"Need {dp_size * tp_size} JAX devices (set "
            f"XLA_FLAGS={_DEVICE_COUNT_FLAG}={_WORLD_SIZE}), "
            f"got {len(devices)}"
        )
        raise RuntimeError(msg)
    return Mesh(np.asarray(devices).reshape(dp_size, tp_size), ("dp", "tp"))


def _make_blocks(
    seed: int, dp_size: int, tp_size: int, shape: tuple[int, ...]
) -> np.ndarray:
    """Generate deterministic int32 routing blocks seeded with edge bit patterns.

    Args:
        seed: Random seed.
        dp_size: DP mesh dimension.
        tp_size: TP mesh dimension.
        shape: Per-rank block shape.

    Returns:
        Int32 array of shape ``(dp_size, tp_size, *shape)``.
    """
    rng = np.random.default_rng(seed)
    blocks = rng.integers(
        -(2**31), 2**31 - 1, size=(dp_size, tp_size, *shape), dtype=np.int32
    )
    flat = blocks.reshape(-1)
    edge_count = min(len(_EDGES), flat.size)
    flat[:edge_count] = _EDGES[:edge_count]
    return blocks


def _make_bf16_blocks(
    seed: int, dp_size: int, tp_size: int, shape: tuple[int, ...]
) -> np.ndarray:
    """Generate deterministic bfloat16 blocks containing special bit patterns.

    Args:
        seed: Random seed.
        dp_size: DP mesh dimension.
        tp_size: TP mesh dimension.
        shape: Per-rank block shape.

    Returns:
        BFloat16 NumPy-compatible array of shape ``(dp_size, tp_size, *shape)``.
    """
    rng = np.random.default_rng(seed)
    vals = np.array(
        jnp.asarray(rng.standard_normal((dp_size, tp_size, *shape)), dtype=jnp.bfloat16)
    )
    bits = vals.view(np.uint16).reshape(-1)
    edge_count = min(len(_BF16_SPECIAL_BITS), bits.size)
    bits[:edge_count] = _BF16_SPECIAL_BITS[:edge_count]
    return vals


def _expected_gather(blocks: np.ndarray, axis: str) -> np.ndarray:
    """Compute host reference all-gather along ``axis``.

    Args:
        blocks: Global array ``(dp, tp, *block_shape)``.
        axis: Mesh axis name (``"dp"`` or ``"tp"``).

    Returns:
        Expected gathered array ``(dp, tp, axis_size, *block_shape)``.
    """
    dp_size, tp_size = blocks.shape[:2]
    axis_size = dp_size if axis == "dp" else tp_size
    out = np.empty((dp_size, tp_size, axis_size, *blocks.shape[2:]), dtype=blocks.dtype)
    for dp_idx in range(dp_size):
        for tp_idx in range(tp_size):
            out[dp_idx, tp_idx] = (
                blocks[:, tp_idx] if axis == "dp" else blocks[dp_idx, :]
            )
    return out


def _gather_both(
    mesh: Mesh,
    axis: str,
    blocks: np.ndarray,
    *,
    collective_id: int = DMA_ALL_GATHER_COLLECTIVE_ID,
    interpret: bool | pltpu.InterpretParams = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Run dma_all_gather and lax.all_gather side by side inside shard_map.

    Args:
        mesh: Active 2D mesh.
        axis: Mesh axis to gather over.
        blocks: Sharded input blocks.
        collective_id: Barrier collective ID passed to ``dma_all_gather``.
        interpret: Whether to run Pallas in CPU interpret mode.

    Returns:
        Pair of ``(dma_output, lax_reference)`` numpy arrays.
    """

    def body(local_shard: jax.Array) -> tuple[jax.Array, jax.Array]:
        """Execute both all-gathers on the local shard."""
        block = local_shard[0, 0]
        got = dma_all_gather(
            block, axis=axis, collective_id=collective_id, interpret=interpret
        )
        return got[None, None], lax.all_gather(block, axis)[None, None]

    mapped = jax.shard_map(
        body,
        mesh=mesh,
        in_specs=(_SPEC,),
        out_specs=(_SPEC, _SPEC),
        check_vma=False,
    )
    sharded = jax.device_put(blocks, NamedSharding(mesh, _SPEC))
    got, ref = jax.block_until_ready(jax.jit(mapped)(sharded))
    return np.asarray(got), np.asarray(ref)


def _delay_block(delay_ns: jax.Array, block: jax.Array) -> jax.Array:
    """Delay one member before returning ``block`` unchanged on TPU.

    Args:
        delay_ns: Single-element int32 nanosecond delay.
        block: Input tensor to copy after waiting.

    Returns:
        Unchanged copy of ``block``.
    """

    def kernel(
        delay_ref: jax.Ref,
        src_hbm: jax.Ref,
        dst_hbm: jax.Ref,
        dma_sem: jax.Ref,
    ) -> None:
        """Optionally stall before issuing the local copy."""

        @pl.when(delay_ref[0] > 0)
        def _wait() -> None:
            """Apply hardware delay."""
            pl.delay(delay_ref[0])

        copy = pltpu.make_async_copy(src_hbm, dst_hbm, dma_sem.at[0])
        copy.start()
        copy.wait()

    space = pl.BlockSpec(memory_space=pl.ANY)
    return pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct(block.shape, block.dtype),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(1,),
            in_specs=[space],
            out_specs=space,
            scratch_shapes=[pltpu.SemaphoreType.DMA((1,))],
        ),
    )(delay_ns, block)


def _run_chained_gathers(
    mesh: Mesh,
    axis: str,
    blocks: np.ndarray,
    *,
    options: _ChainOptions,
) -> np.ndarray:
    """Run back-to-back dma_all_gather calls feeding each round into the next.

    Args:
        mesh: Active 2D mesh.
        axis: Mesh axis to gather over.
        blocks: Initial per-rank blocks.
        options: Round count, optional TPU delay, and CPU interpret toggle.

    Returns:
        Final per-rank blocks after ``options.calls`` rounds.
    """
    num_members = mesh.shape[axis]

    def body(local_shard: jax.Array) -> jax.Array:
        """Iterate ``options.calls`` gathers with cross-rank data dependencies."""
        rank = lax.axis_index(axis)

        def step(round_idx: jax.Array, current: jax.Array) -> jax.Array:
            """Execute one gather round and mix the selected peer block."""
            if options.late_ns:
                hold = jnp.where(
                    lax.rem(round_idx, num_members) == rank, options.late_ns, 0
                )
                current = _delay_block(hold.astype(jnp.int32)[None], current)
            gathered = dma_all_gather(
                current,
                axis=axis,
                interpret=options.interpret,
            )
            peer_idx = lax.rem(rank + round_idx + 1, num_members)
            selected = lax.dynamic_index_in_dim(gathered, peer_idx, keepdims=False)
            return selected ^ (round_idx * jnp.int32(_MIX) + rank)

        return lax.fori_loop(0, options.calls, step, local_shard[0, 0])[None, None]

    mapped = jax.shard_map(
        body, mesh=mesh, in_specs=(_SPEC,), out_specs=_SPEC, check_vma=False
    )
    sharded = jax.device_put(blocks, NamedSharding(mesh, _SPEC))
    return np.asarray(jax.block_until_ready(jax.jit(mapped)(sharded)))


def _chain_host_reference(blocks: np.ndarray, axis: str, calls: int) -> np.ndarray:
    """Compute host numpy reference for ``_run_chained_gathers``.

    Args:
        blocks: Initial per-rank int32 blocks.
        axis: Gather axis (``"dp"`` or ``"tp"``).
        calls: Number of rounds.

    Returns:
        Expected final int32 blocks.
    """
    state = blocks.view(np.uint32).copy()
    if axis == "tp":
        state = state.transpose(1, 0, *range(2, blocks.ndim))
    num_members = state.shape[0]
    for round_idx in range(calls):
        prev = state.copy()
        for member in range(num_members):
            mix = np.uint32((round_idx * _MIX + member) & 0xFFFFFFFF)
            state[member] = prev[(member + round_idx + 1) % num_members] ^ mix
    if axis == "tp":
        state = state.transpose(1, 0, *range(2, blocks.ndim))
    return state.view(np.int32)


def _assert_interpret_race_state(*, used_pallas: bool) -> None:
    """Assert TPU interpret race state after a ``detect_races=True`` call."""
    if used_pallas:
        assert ipc.races is not None
        assert not ipc.races.races_found
    else:
        assert ipc.races is None


def _check_int32_interpret_case(
    dp_size: int, tp_size: int, axis: str, shape: tuple[int, ...]
) -> None:
    """Run one int32 CPU interpret all-gather + chained-gather parity case.

    Args:
        dp_size: DP mesh dimension.
        tp_size: TP mesh dimension.
        axis: Mesh axis to gather over.
        shape: Local block shape (rank >= 2).
    """
    mesh = _build_mesh(dp_size, tp_size)
    blocks = _make_blocks(dp_size * 100 + shape[0], dp_size, tp_size, shape)
    used_pallas = math.prod(shape) > 1
    pltpu.reset_tpu_interpret_mode_state()
    got, ref = _gather_both(mesh, axis, blocks, interpret=_DETECT_RACES)
    _assert_interpret_race_state(used_pallas=used_pallas)
    np.testing.assert_array_equal(ref, _expected_gather(blocks, axis))
    np.testing.assert_array_equal(got, ref)
    pltpu.reset_tpu_interpret_mode_state()
    chained = _run_chained_gathers(
        mesh,
        axis,
        blocks,
        options=_ChainOptions(calls=3, late_ns=0, interpret=_DETECT_RACES),
    )
    _assert_interpret_race_state(used_pallas=used_pallas)
    np.testing.assert_array_equal(chained, _chain_host_reference(blocks, axis, calls=3))


def _check_bf16_interpret_case(
    dp_size: int, tp_size: int, axis: str, shape: tuple[int, ...]
) -> None:
    """Run one bfloat16 CPU interpret all-gather bitwise parity case.

    Args:
        dp_size: DP mesh dimension.
        tp_size: TP mesh dimension.
        axis: Mesh axis to gather over.
        shape: Local block shape (rank >= 2).
    """
    mesh = _build_mesh(dp_size, tp_size)
    blocks = _make_bf16_blocks(dp_size * 50 + shape[1], dp_size, tp_size, shape)
    pltpu.reset_tpu_interpret_mode_state()
    got, ref = _gather_both(mesh, axis, blocks, interpret=_DETECT_RACES)
    _assert_interpret_race_state(used_pallas=math.prod(shape) > 1)
    expected = _expected_gather(blocks, axis)
    np.testing.assert_array_equal(ref.view(np.uint16), expected.view(np.uint16))
    np.testing.assert_array_equal(got.view(np.uint16), ref.view(np.uint16))


def _find_collective_ids(jaxpr: object) -> list[int]:
    """Collect ``compiler_params.collective_id`` values inside a traced Jaxpr."""
    found: list[int] = []
    for eqn in getattr(jaxpr, "eqns", ()):
        compiler_params = eqn.params.get("compiler_params")
        collective_id = getattr(compiler_params, "collective_id", None)
        if collective_id is not None:
            found.append(int(collective_id))
        for param in eqn.params.values():
            sub_jaxpr = getattr(param, "jaxpr", param)
            if hasattr(sub_jaxpr, "eqns"):
                found.extend(_find_collective_ids(sub_jaxpr))
    return found


def _check_explicit_collective_id_case(collective_id: int) -> None:
    """Verify an explicit non-default collective_id runs race-free and lowers intact."""
    dp_size, tp_size, axis, shape = 4, 2, "dp", (4, 8)
    mesh = _build_mesh(dp_size, tp_size)
    blocks = _make_blocks(700 + collective_id, dp_size, tp_size, shape)
    pltpu.reset_tpu_interpret_mode_state()
    got, ref = _gather_both(
        mesh,
        axis,
        blocks,
        collective_id=collective_id,
        interpret=_DETECT_RACES,
    )
    _assert_interpret_race_state(used_pallas=True)
    np.testing.assert_array_equal(ref, _expected_gather(blocks, axis))
    np.testing.assert_array_equal(got, ref)

    def _tpu_body(local_shard: jax.Array) -> jax.Array:
        """Trace TPU pallas_call path to verify collective_id propagation."""
        return dma_all_gather(
            local_shard[0, 0], axis=axis, collective_id=collective_id
        )[None, None]

    mapped = jax.shard_map(
        _tpu_body, mesh=mesh, in_specs=(_SPEC,), out_specs=_SPEC, check_vma=False
    )
    traced = jax.make_jaxpr(mapped)(jnp.asarray(blocks))
    assert _find_collective_ids(traced.jaxpr) == [collective_id]


def _spawn_cpu_pool() -> Pool:
    """Spawn a single-worker pool configured with 8 interpreted CPU devices.

    Returns:
        Spawned multiprocessing pool with ``XLA_FLAGS`` set to 8 host devices.
    """
    flags = [
        flag
        for flag in os.environ.get("XLA_FLAGS", "").split()
        if not flag.startswith(_DEVICE_COUNT_FLAG)
    ]
    py_paths = [str(_REPO_ROOT), str(_REPO_ROOT / "src")]
    existing_pythonpath = os.environ.get("PYTHONPATH")
    if existing_pythonpath:
        py_paths.append(existing_pythonpath)
    ctx = multiprocessing.get_context("spawn")
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("JAX_PLATFORMS", "cpu")
        mp.setenv(
            "XLA_FLAGS", " ".join([*flags, f"{_DEVICE_COUNT_FLAG}={_WORLD_SIZE}"])
        )
        mp.setenv("PYTHONPATH", os.pathsep.join(py_paths))
        return ctx.Pool(processes=1)


@pytest.fixture(scope="module", autouse=True)
def _clear_jax_caches_after_module() -> Iterator[None]:
    """Release cached XLA executables and return freed heap memory after module."""
    yield
    jax.clear_caches()
    gc.collect()
    with contextlib.suppress(OSError):
        ctypes.CDLL("libc.so.6").malloc_trim(0)


@pytest.fixture(scope="module")
def cpu_8dev_pool() -> Iterator[Pool | None]:
    """Provide an 8-device CPU child pool only when the host exposes fewer devices.

    Yields:
        Active worker pool when spawning is required, otherwise ``None`` so
        cases execute directly in-process.
    """
    if len(jax.devices("cpu")) >= _WORLD_SIZE:
        yield None
        return
    pool = _spawn_cpu_pool()
    try:
        yield pool
    finally:
        pool.terminate()
        pool.join()


def _require_eight_tpu_devices() -> None:
    """Fail if fewer than 8 TPU devices are attached."""
    devices = jax.devices()
    if devices[0].platform != "tpu" or len(devices) < _WORLD_SIZE:
        pytest.fail(
            f"Expected at least {_WORLD_SIZE} TPU devices, got "
            f"{len(devices)} on {devices[0].platform}."
        )


@pytest.mark.parametrize(
    ("dp_size", "tp_size", "axis"),
    [
        (3, 1, "dp"),
        (4, 1, "dp"),
        (6, 1, "dp"),
        (8, 1, "dp"),
        (4, 2, "dp"),
        (2, 4, "dp"),
        (2, 4, "tp"),
    ],
)
@pytest.mark.parametrize("shape", [(1, 1), (3, 5), (10, 28), (2, 3, 5)])
def test_dma_all_gather_matches_lax_all_gather(
    dp_size: int,
    tp_size: int,
    axis: str,
    shape: tuple[int, ...],
    cpu_8dev_pool: Pool | None,
) -> None:
    """Verify interpret-mode dma_all_gather matches lax.all_gather across shapes.

    Args:
        dp_size: DP mesh dimension.
        tp_size: TP mesh dimension.
        axis: Mesh axis to gather over.
        shape: Local block shape including bs=1 and odd dimensions.
        cpu_8dev_pool: Optional 8-device CPU child pool for 1-device hosts.
    """
    if cpu_8dev_pool is None:
        _check_int32_interpret_case(dp_size, tp_size, axis, shape)
    else:
        cpu_8dev_pool.apply_async(
            _check_int32_interpret_case, (dp_size, tp_size, axis, shape)
        ).get(timeout=_CHILD_TIMEOUT_S)


@pytest.mark.parametrize(
    ("dp_size", "tp_size", "axis"),
    [(4, 2, "dp"), (2, 4, "tp")],
)
def test_dma_all_gather_bfloat16_matches_lax_all_gather(
    dp_size: int,
    tp_size: int,
    axis: str,
    cpu_8dev_pool: Pool | None,
) -> None:
    """Verify interpret-mode dma_all_gather preserves bfloat16 bit patterns.

    Args:
        dp_size: DP mesh dimension.
        tp_size: TP mesh dimension.
        axis: Mesh axis to gather over.
        cpu_8dev_pool: Optional 8-device CPU child pool for 1-device hosts.
    """
    shape = (4, 16)
    if cpu_8dev_pool is None:
        _check_bf16_interpret_case(dp_size, tp_size, axis, shape)
    else:
        cpu_8dev_pool.apply_async(
            _check_bf16_interpret_case, (dp_size, tp_size, axis, shape)
        ).get(timeout=_CHILD_TIMEOUT_S)


def test_dma_all_gather_single_member_matches_expand_dims() -> None:
    """Verify single-member axis returns x[None] matching lax.all_gather."""
    mesh = _build_mesh(1, 1)
    blocks = _make_blocks(1, 1, 1, (10, 28))
    got, ref = _gather_both(mesh, "dp", blocks, interpret=True)
    np.testing.assert_array_equal(got, blocks[:, :, None, ...])
    np.testing.assert_array_equal(got, ref)


def test_dma_all_gather_explicit_collective_id(cpu_8dev_pool: Pool | None) -> None:
    """Verify an explicit non-default collective_id runs race-free and lowers intact."""
    custom_collective_id = 7
    assert custom_collective_id != DMA_ALL_GATHER_COLLECTIVE_ID
    if cpu_8dev_pool is None:
        _check_explicit_collective_id_case(custom_collective_id)
    else:
        cpu_8dev_pool.apply_async(
            _check_explicit_collective_id_case, (custom_collective_id,)
        ).get(timeout=_CHILD_TIMEOUT_S)


def test_dma_all_gather_rejects_invalid_inputs() -> None:
    """Verify dma_all_gather fails closed on 1D, empty, bad-axis, and bad-ID inputs."""
    assert DMA_ALL_GATHER_COLLECTIVE_ID >= 0
    with pytest.raises(ValueError, match="rank >= 2"):
        dma_all_gather(jnp.zeros((8,), dtype=jnp.int32), axis="dp", interpret=True)
    with pytest.raises(ValueError, match="non-empty array"):
        dma_all_gather(jnp.zeros((0, 4), dtype=jnp.int32), axis="dp", interpret=True)
    with pytest.raises(ValueError, match="axis"):
        dma_all_gather(jnp.zeros((2, 4), dtype=jnp.int32), axis="", interpret=True)
    with pytest.raises(ValueError, match="collective_id"):
        dma_all_gather(
            jnp.zeros((2, 4), dtype=jnp.int32),
            axis="dp",
            collective_id=-1,
            interpret=True,
        )


def _canonicalize_bf16_exp0_u16(arr: np.ndarray) -> np.ndarray:
    """Return uint16 bits with bf16 exponent-0 values (zeros/subnormals) mapped to 0."""
    bits = arr.view(np.uint16)
    return np.where((bits & np.uint16(0x7F80)) == 0, np.uint16(0), bits)


@pytest.mark.multichip
@pytest.mark.parametrize(
    ("dp_size", "tp_size", "axis"),
    [
        (8, 1, "dp"),
        (6, 1, "dp"),
        (3, 1, "dp"),
        (4, 2, "dp"),
        (2, 4, "dp"),
        (2, 4, "tp"),
    ],
)
@pytest.mark.parametrize(
    "shape", [(1, 1), (1, 2), (2, 1), (3, 5), (10, 28), (10, 112), (10, 136)]
)
@pytest.mark.parametrize("dtype", [jnp.int32, jnp.bfloat16])
def test_dma_all_gather_matches_lax_all_gather_on_tpu(
    dp_size: int, tp_size: int, axis: str, shape: tuple[int, int], dtype: jnp.dtype
) -> None:
    """Verify compiled TPU dma_all_gather matches lax.all_gather across dtypes.

    Args:
        dp_size: DP mesh dimension.
        tp_size: TP mesh dimension.
        axis: Mesh axis to gather over.
        shape: Local block shape.
        dtype: Element dtype (int32 or bfloat16).
    """
    _require_eight_tpu_devices()
    seed = dp_size * 100 + shape[1]
    if dtype == jnp.bfloat16:
        blocks = _make_bf16_blocks(seed, dp_size, tp_size, shape)
        got, ref = _gather_both(_build_mesh(dp_size, tp_size), axis, blocks)
        expected = _expected_gather(blocks, axis)
        # XLA TPU bf16 boundary ops around the HBM kernel (layout-changing
        # copies, size-1 all-reduce, and minor-dim reductions) can flush bf16
        # subnormals and canonicalize -0.0; verify exact uint16 bits on all
        # normals, +/-Inf, and NaN, plus exact exponent-0 classification.
        expected_bits = _canonicalize_bf16_exp0_u16(expected)
        np.testing.assert_array_equal(_canonicalize_bf16_exp0_u16(ref), expected_bits)
        np.testing.assert_array_equal(_canonicalize_bf16_exp0_u16(got), expected_bits)
        return
    blocks = _make_blocks(seed, dp_size, tp_size, shape)
    got, ref = _gather_both(_build_mesh(dp_size, tp_size), axis, blocks)
    np.testing.assert_array_equal(ref, _expected_gather(blocks, axis))
    np.testing.assert_array_equal(got, ref)


@pytest.mark.multichip
@pytest.mark.parametrize(
    ("dp_size", "tp_size", "axis", "shape"),
    [(3, 1, "dp", (3, 5)), (4, 2, "dp", (10, 28))],
)
def test_dma_all_gather_uint16_preserves_all_bits_on_tpu(
    dp_size: int, tp_size: int, axis: str, shape: tuple[int, int]
) -> None:
    """Verify 16-bit TPU dma_all_gather preserves raw bit patterns verbatim.

    Args:
        dp_size: DP mesh dimension.
        tp_size: TP mesh dimension.
        axis: Mesh axis to gather over.
        shape: Local block shape.
    """
    _require_eight_tpu_devices()
    blocks = _make_bf16_blocks(dp_size * 100 + shape[1], dp_size, tp_size, shape).view(
        np.uint16
    )
    got, ref = _gather_both(_build_mesh(dp_size, tp_size), axis, blocks)
    expected = _expected_gather(blocks, axis)
    np.testing.assert_array_equal(ref, expected)
    np.testing.assert_array_equal(got, expected)


@pytest.mark.multichip
@pytest.mark.parametrize(
    ("dp_size", "tp_size", "axis"),
    [(8, 1, "dp"), (3, 1, "dp"), (4, 2, "dp"), (2, 4, "tp")],
)
@pytest.mark.parametrize("late_ns", [0, 10_000])
def test_dma_all_gather_back_to_back_with_late_member_on_tpu(
    dp_size: int, tp_size: int, axis: str, late_ns: int
) -> None:
    """Verify 64 chained TPU calls stay synchronized with a delayed peer.

    Args:
        dp_size: DP mesh dimension.
        tp_size: TP mesh dimension.
        axis: Mesh axis to gather over.
        late_ns: Delay injected on one rotating member per round.
    """
    _require_eight_tpu_devices()
    rounds = 64
    blocks = _make_blocks(7 + dp_size, dp_size, tp_size, (10, 112))
    got = _run_chained_gathers(
        _build_mesh(dp_size, tp_size),
        axis,
        blocks,
        options=_ChainOptions(calls=rounds, late_ns=late_ns),
    )
    np.testing.assert_array_equal(
        got, _chain_host_reference(blocks, axis, calls=rounds)
    )
