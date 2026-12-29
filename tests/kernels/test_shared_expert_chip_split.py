# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""TPU_DEEPSEEK_V41_SHARED_CHIP_SPLIT gives the single-core shared expert.

The paired kernel runs on the two TensorCores of each tpu7x chip, so the
parity check needs a tpu7x host's 8 devices and is skipped elsewhere.
"""

import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh
from jax.sharding import PartitionSpec as P

from vllm_torchtpu.kernels.quantized_matmul import shared_expert as se
from vllm_torchtpu.models.vllm.deepseek_v41.common.chip_groups import (
    chip_groups,
    pair_table,
)

WORLD = 8
HIDDEN, INTER, LIMIT = 5120, 2304, 10.0


def _abstract(tokens, hidden=HIDDEN, inter=INTER):
    return (
        jax.ShapeDtypeStruct((tokens, hidden), jnp.bfloat16),
        jax.ShapeDtypeStruct((hidden, 2 * inter), jnp.float8_e4m3fn),
        jax.ShapeDtypeStruct((2 * inter,), jnp.float32),
        jax.ShapeDtypeStruct((inter, hidden), jnp.float8_e4m3fn),
        jax.ShapeDtypeStruct((hidden,), jnp.float32),
    )


@pytest.mark.cpu_test
@pytest.mark.parametrize(
    "tokens,expected",
    [(1, False), (8, False), (16, True), (24, False), (32, True), (64, False)],
)
@pytest.mark.parametrize("generation", [-1, 7])
def test_pair_envelope(monkeypatch, tokens, expected, generation):
    monkeypatch.setattr(se, "get_tpu_version", lambda: generation)
    assert se.is_pair_supported(*_abstract(tokens)) is (expected and generation == 7)
    if generation == 7:
        assert not se.is_pair_supported(*_abstract(tokens, inter=2560))


@pytest.mark.cpu_test
def test_pair_windows_cover_the_weights_once():
    width, down_width = se.SHARED_EXPERT_TUNING[(7, 16, HIDDEN, INTER)][:2]
    n_up, n_down = INTER // width, HIDDEN // down_width
    halves = se.pair_windows(n_up, n_down)
    assert [w[0] for w in halves] == [(0, (n_up + 1) // 2), ((n_up + 1) // 2, n_up)]
    assert [w[1] for w in halves] == [(0, n_down // 2), (n_down // 2, n_down)]
    # Each core streams the same number of windows, within 2% of half the bytes.
    total = 2 * HIDDEN * INTER + INTER * HIDDEN
    for (u0, u1), (d0, d1) in halves:
        assert (u1 - u0) + (d1 - d0) == (n_up + n_down + 1) // 2
        streamed = (u1 - u0) * 2 * HIDDEN * width + (d1 - d0) * INTER * down_width
        assert abs(streamed / total - 0.5) < 0.02


def _on_tpu7x() -> bool:
    return (
        jax.default_backend() == "tpu"
        and len(jax.devices()) >= WORLD
        and se.get_tpu_version() == 7
    )


def _rows(key, rows, pattern):
    x = jax.random.normal(key, (WORLD * rows, HIDDEN), jnp.float32)
    if pattern == "zero":
        x = x.at[:rows].set(0)  # an idle core: every row padding
        x = x.at[rows + rows // 2].set(0)
    elif pattern == "mixed":
        scale = jnp.exp(jax.random.uniform(key, (WORLD * rows, 1)) * 8 - 4)
        x = (x * scale).at[2 * rows].set(0)
    return x.astype(jnp.bfloat16)


def _mates_swapped(y, pairs, rows):
    """``y`` with each core's rows exchanged with its chip-mate's."""
    blocks = y.reshape(WORLD, rows, -1)
    return blocks[np.array([mate for mate, _ in pairs])].reshape(y.shape)


# 16 and 32 rows a core pair; the others keep their path: XLA's unfused ops,
# whose bits the kernels do not reproduce (1, 3, 8, 24, 64).
@pytest.mark.parametrize("pattern", ["random", "zero", "mixed"])
@pytest.mark.parametrize("rows", [1, 3, 8, 16, 24, se.PAIR_MAX_ROWS, 64])
def test_pairs_match_single_core(rows, pattern):
    if not _on_tpu7x():
        pytest.skip("needs the 8 TensorCores of a tpu7x host")
    devices = jax.devices()[:WORLD]
    mesh = Mesh(np.array(devices), ("d",))
    pairs = pair_table(chip_groups(devices))
    keys = jax.random.split(jax.random.PRNGKey(rows), 5)
    x = _rows(keys[0], rows, pattern)
    w13 = jnp.clip(jax.random.normal(keys[1], (HIDDEN, 2 * INTER)) * 64, -448, 448)
    w2 = jnp.clip(jax.random.normal(keys[2], (INTER, HIDDEN)) * 64, -448, 448)
    s13 = jax.random.uniform(keys[3], (2 * INTER,), minval=5e-4, maxval=1.5e-3)
    s2 = jax.random.uniform(keys[4], (HIDDEN,), minval=5e-4, maxval=1.5e-3)
    # Every core holds the same weights.
    weights = tuple(
        jnp.tile(w, (WORLD,) + (1,) * (w.ndim - 1))
        for w in (
            w13.astype(jnp.float8_e4m3fn),
            s13,
            w2.astype(jnp.float8_e4m3fn),
            s2,
        )
    )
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

    def served(x, w13, s13, w2, s2):
        return se.fp8_swiglu_mlp(x, w13, s13, w2, s2, limit=LIMIT)

    def paired(x, w13, s13, w2, s2, rank, chip_pairs=pairs):
        return se.fp8_swiglu_mlp_pair(
            x, w13, s13, w2, s2, rank, chip_pairs=chip_pairs, limit=LIMIT
        )

    rank = jnp.arange(WORLD, dtype=jnp.int32)
    is_paired = rows in (16, 32)
    graph = str(
        jax.make_jaxpr(functools.partial(paired, rank=rank[:1]))(*_abstract(rows))
    )
    assert ("fused_shared_expert_fp8_pair" in graph) is is_paired
    got = run(paired, x, *weights, rank)
    assert got.shape == (WORLD * rows, HIDDEN) and got.dtype == jnp.bfloat16
    assert np.isfinite(np.asarray(got, np.float32)).all()
    bits = np.asarray(got.view(jnp.uint16))
    # At 16 and 32 rows the served path is the single-core kernel.
    want = run(served, x, *weights)
    assert np.any(np.asarray(want) != 0)
    differ = {"served": int(np.sum(bits != np.asarray(want.view(jnp.uint16))))}
    if is_paired:
        # Which core of a chip runs which half does not matter.
        relabelled = tuple((mate, 1 - half) for mate, half in pairs)
        flipped = run(
            functools.partial(paired, chip_pairs=relabelled), x, *weights, rank
        )
        differ["relabelled"] = int(np.sum(bits != np.asarray(flipped.view(jnp.uint16))))
        # The served op's own sharding: [ranks, 1] mesh indices, 1-D scales.
        from vllm_torchtpu.layers.adapter import linear_common

        op_path = jax.jit(
            functools.partial(
                linear_common.fp8_swiglu_mlp_pairs,
                mesh=mesh,
                chip_pairs=pairs,
                limit=LIMIT,
            )
        )(x, *weights, rank.reshape(WORLD, 1))
        differ["op_path"] = int(np.sum(bits != np.asarray(op_path.view(jnp.uint16))))
        # A kernel that put a core's rows in its mate's slot, or swapped the
        # halves' columns, would fail these checks: both differ here.
        assert np.any(np.asarray(_mates_swapped(want, pairs, rows)) != np.asarray(want))
        half = HIDDEN // 2
        swapped = jnp.concatenate([want[:, half:], want[:, :half]], axis=1)
        assert np.any(np.asarray(swapped) != np.asarray(want))
    assert not any(differ.values()), f"differing bf16 values: {differ}"
