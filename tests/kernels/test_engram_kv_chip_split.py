# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""TPU_DEEPSEEK_V41_ENGRAM_KV_CHIP_SPLIT gives the per-core wkv projection.

The paired matmul runs on the two TensorCores of each tpu7x chip, so the
parity check needs a tpu7x host's 8 devices and is skipped elsewhere.
"""

import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh, NamedSharding
from jax.sharding import PartitionSpec as P

from vllm_torchtpu.kernels.quantized_matmul import matmul_pair as mp
from vllm_torchtpu.kernels.quantized_matmul.tuned_block_sizes import (
    BUFFERED_MATMUL_TUNING,
)
from vllm_torchtpu.models.vllm.deepseek_v41.common.chip_groups import (
    chip_groups,
    pair_table,
)

WORLD = 8
# Engram wkv: [R, 6144] x [6144, 25600].
K, N = 6144, 25600


def _abstract(tokens, k=K, n=N, w_dtype=jnp.float8_e4m3fn):
    return (
        jax.ShapeDtypeStruct((tokens, k), jnp.bfloat16),
        jax.ShapeDtypeStruct((k, n), w_dtype),
        jax.ShapeDtypeStruct((n,), jnp.float32),
    )


@pytest.mark.cpu_test
@pytest.mark.parametrize(
    "tokens,expected",
    [(1, False), (8, False), (16, True), (24, False), (32, True), (48, False)]
    + [(64, False), (128, False)],
)
@pytest.mark.parametrize("generation", [-1, 7])
def test_pair_envelope(monkeypatch, tokens, expected, generation):
    monkeypatch.setattr(mp, "get_tpu_version", lambda: generation)
    assert mp.is_pair_supported(*_abstract(tokens)) is (expected and generation == 7)
    if generation == 7:
        assert not mp.is_pair_supported(*_abstract(tokens, n=12800))
        assert not mp.is_pair_supported(*_abstract(tokens, w_dtype=jnp.int8))


@pytest.mark.cpu_test
def test_pair_shapes_tile_and_keep_the_xla_path():
    # The pair reproduces xla_quantized_matmul, which _quantized_matmul_jax
    # runs only where the buffered kernel has no entry.
    for (k, n), (width, rows) in mp.MATMUL_PAIR_SHAPES.items():
        assert (n // 2) % width == 0 and width % 128 == 0
        for tokens in rows:
            assert tokens % 16 == 0
            assert (7, tokens, k, n) not in BUFFERED_MATMUL_TUNING


def _on_tpu7x() -> bool:
    return (
        jax.default_backend() == "tpu"
        and len(jax.devices()) >= WORLD
        and mp.get_tpu_version() == 7
    )


def _rows(key, rows, pattern):
    x = jax.random.normal(key, (WORLD * rows, K), jnp.float32)
    if pattern == "zero":
        x = x.at[:rows].set(0)  # an idle core: every row padding
        x = x.at[rows + rows // 2].set(0)
    elif pattern == "mixed":
        scale = jnp.exp(jax.random.uniform(key, (WORLD * rows, 1)) * 8 - 4)
        x = (x * scale).at[2 * rows].set(0)
    return x.astype(jnp.bfloat16)


@functools.cache
def _weights():
    """(w, s): one weight, which every core holds."""
    devices = jax.devices()[:WORLD]
    mesh = Mesh(np.array(devices), ("d",))
    rng = np.random.default_rng(0)
    w = np.clip(rng.standard_normal((K, N), np.float32) * 64, -448, 448)
    w = w.astype(jnp.float8_e4m3fn)
    s = rng.uniform(5e-4, 1.5e-3, (N,)).astype(np.float32)
    return tuple(
        jax.make_array_from_callback(
            (WORLD * a.shape[0],) + a.shape[1:],
            NamedSharding(mesh, P("d")),
            lambda index, a=a: a,
        )
        for a in (w, s)
    )


def _mates_swapped(y, pairs, rows):
    """``y`` with each core's rows exchanged with its chip-mate's."""
    blocks = y.reshape(WORLD, rows, -1)
    return blocks[np.array([mate for mate, _ in pairs])].reshape(y.shape)


# 16 and 32 rows a core pair; 8 and 64 keep the per-core matmul, whose bits
# the pair does not reproduce at 64.
@pytest.mark.parametrize("pattern", ["random", "zero", "mixed"])
@pytest.mark.parametrize("rows", [8, 16, 32, 64])
def test_pairs_match_single_core(rows, pattern):
    if not _on_tpu7x():
        pytest.skip("needs the 8 TensorCores of a tpu7x host")
    from vllm_torchtpu.kernels.quantized_matmul.util import xla_quantized_matmul
    from vllm_torchtpu.layers.adapter import linear_common

    devices = jax.devices()[:WORLD]
    mesh = Mesh(np.array(devices), ("d",))
    pairs = pair_table(chip_groups(devices))
    x = _rows(jax.random.PRNGKey(rows), rows, pattern)
    w, s = _weights()
    spec = P("d")

    def run(local, *args):
        return jax.jit(
            jax.shard_map(
                local,
                mesh=mesh,
                in_specs=(spec,) * len(args),
                out_specs=spec,
                check_vma=False,
            )
        )(*args)

    def paired(x, w, s, rank, chip_pairs=pairs):
        return mp.fp8_matmul_pair(x, w, s, rank, chip_pairs=chip_pairs)

    def bits(y):
        return np.asarray(y.view(jnp.uint16))

    rank = jnp.arange(WORLD, dtype=jnp.int32)
    is_paired = rows in (16, 32)
    # What the wkv linear runs today, per core.
    want = run(linear_common._quantized_matmul_jax, x, w, s)
    assert np.any(np.asarray(want) != 0)
    xla = run(xla_quantized_matmul, x, w, s)
    differ = {"xla": int(np.sum(bits(want) != bits(xla)))}
    # The served call: one core's rows through the single-device jit.
    for core in (0, WORLD - 1):
        device = devices[core]
        single = jax.jit(linear_common._quantized_matmul_jax)(
            *(
                jax.device_put(a, device)
                for a in (
                    x[core * rows : (core + 1) * rows],
                    w.addressable_shards[0].data,
                    s.addressable_shards[0].data,
                )
            )
        )
        rows_of_core = bits(want)[core * rows : (core + 1) * rows]
        differ[f"single_core{core}"] = int(np.sum(bits(single) != rows_of_core))
    # The served op's own sharding: [ranks, 1] mesh indices, 1-D scales.
    op_path = jax.jit(
        functools.partial(
            linear_common.quantized_matmul_pairs, mesh=mesh, chip_pairs=pairs
        )
    )(x, w, s, rank.reshape(WORLD, 1))
    assert op_path.shape == (WORLD * rows, N) and op_path.dtype == jnp.bfloat16
    assert np.isfinite(np.asarray(op_path, np.float32)).all()
    differ["op_path"] = int(np.sum(bits(op_path) != bits(want)))
    graph = str(
        jax.make_jaxpr(
            functools.partial(
                linear_common.quantized_matmul_pairs, mesh=mesh, chip_pairs=pairs
            )
        )(x, w, s, rank.reshape(WORLD, 1))
    )
    assert ("fp8_matmul_pair" in graph) is is_paired
    if is_paired:
        differ["kernel"] = int(np.sum(bits(run(paired, x, w, s, rank)) != bits(want)))
        # Which core of a chip runs which half does not matter.
        relabelled = tuple((mate, 1 - half) for mate, half in pairs)
        flipped = run(functools.partial(paired, chip_pairs=relabelled), x, w, s, rank)
        differ["relabelled"] = int(np.sum(bits(flipped) != bits(want)))
        # A kernel that put a core's rows in its mate's slot, or swapped the
        # halves' columns, would fail these checks: both differ here.
        assert np.any(bits(_mates_swapped(want, pairs, rows)) != bits(want))
        half = N // 2
        swapped = jnp.concatenate([want[:, half:], want[:, :half]], axis=1)
        assert np.any(bits(swapped) != bits(want))
    assert not any(differ.values()), f"differing bf16 values: {differ}"
