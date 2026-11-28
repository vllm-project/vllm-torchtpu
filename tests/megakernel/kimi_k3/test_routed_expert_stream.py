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
"""The routed expert stream's row paths agree bit for bit (Pallas interpret mode)."""

from types import SimpleNamespace

import numpy as np
import pytest

pytestmark = pytest.mark.cpu_test

SELECTIONS = 16


def _inputs(m, experts, seed):
    """Routes of ``m`` tokens over ``experts`` local experts (an expert takes up to
    every token) and random repacked weights with E8M0 scales near 1, encoded as
    the layout encodes them."""
    from vllm_torchtpu.megakernel.kimi_k3.kernels import routed_expert_layout as layout

    rng = np.random.default_rng(seed)
    pool = rng.choice(layout.EXPERTS, experts, replace=False)
    counts = rng.integers(0, min(experts, 4) + 1, (m, 1)).astype(np.int32)
    selections = rng.choice(layout.EXPERTS, (m, SELECTIONS)).astype(np.int32)
    for t in range(m):
        selections[t, : min(experts, 4)] = rng.choice(
            pool, min(experts, 4), replace=False
        )
    probabilities = rng.random((m, SELECTIONS)).astype(np.float32)
    totals = np.maximum(probabilities[:, :4].sum(1, keepdims=True), 1e-3).astype(
        np.float32
    )
    latent = (rng.standard_normal((m, 4096)) * 3).astype(np.float32)
    gate_up = rng.integers(
        0, 2**32, (layout.EXPERTS, layout.NSL, layout.GU_ROWS, 2 * layout.WS), np.uint64
    )
    down = rng.integers(0, 2**32, (layout.EXPERTS, layout.DN_ROWS, layout.K), np.uint64)
    gate_up, down = gate_up.astype(np.uint32), down.astype(np.uint32)
    gate_up_scales = rng.integers(
        120, 134, (layout.EXPERTS, layout.NSL, layout.GU_BLOCKS, 2 * layout.WS)
    ).astype(np.uint8)
    down_scales = rng.integers(
        120, 134, (layout.EXPERTS, layout.NSL * layout.DN_BLOCKS, layout.K)
    ).astype(np.uint8)
    gate_up[..., layout.K // 8 :, :] = layout._pack_bytes(
        gate_up_scales, layout.GU_SCALE_ROWS
    )
    down[..., layout.NSL * layout.WS // 8 :, :] = layout._pack_exponents(
        down_scales, layout.DN_SCALE_ROWS
    )
    return latent, selections, probabilities, counts, totals, gate_up, down


def _run(
    monkeypatch,
    inputs,
    sixteen_row_passes=False,
    early_setup=False,
    final_groups=False,
    **constants,
):
    """The stream's output bits; with ``final_groups`` also each 4-token group's
    rows as ``final_groups`` handed them over."""
    import jax
    import jax.numpy as jnp
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    from vllm_torchtpu.megakernel.kimi_k3.kernels import routed_expert_layout as layout
    from vllm_torchtpu.megakernel.kimi_k3.kernels import routed_expert_stream as stream

    for name, value in constants.items():
        monkeypatch.setattr(stream, name, value)

    # The interpreter has no stride-0 loads: load the one row, the multiply broadcasts.
    class StrideZeroAsOneRow:
        def __getattr__(self, name):
            return getattr(pl, name)

        def ds(self, start, size=None, stride=None):
            if stride == 0:
                return pl.ds(start, 1)
            return pl.ds(start, size) if stride is None else pl.ds(start, size, stride)

    monkeypatch.setattr(stream, "pl", StrideZeroAsOneRow())
    m, slots = inputs[0].shape[0], stream.SLOTS

    def kernel(
        latent,
        selections,
        probabilities,
        counts,
        totals,
        gate_up_hbm,
        down_hbm,
        out,
        *refs,
    ):
        sent = refs[0] if final_groups else None
        gate_up, down, semaphores = refs[-3:]

        def copy_expert(expert, slot):
            return SimpleNamespace(
                gate_up=pltpu.make_async_copy(
                    gate_up_hbm.at[expert], gate_up.at[slot], semaphores.at[0, slot]
                ),
                down=pltpu.make_async_copy(
                    down_hbm.at[expert], down.at[slot], semaphores.at[1, slot]
                ),
            )

        def hand_over(g, rows):
            sent[pl.ds(g * 4, 4), : layout.K] = rows

        unused = (None,) * 5  # Kimi's loop's accumulators and compact sources
        stream.run_routed_expert_stream(
            latent, selections[...], probabilities[...], counts[...][:, 0],
            totals[...][:, 0], gate_up, None, down, None, out, *unused, copy_expert,
            expert_input_size=layout.K, expert_width=layout.NSL * layout.WS,
            expert_output_size=layout.K, sixteen_row_passes=sixteen_row_passes,
            early_setup=early_setup,
            final_groups=(4, hand_over) if final_groups else None,
        )  # fmt: skip

    vmem, hbm = pl.BlockSpec(memory_space=pltpu.VMEM), pl.BlockSpec(memory_space=pl.ANY)
    call = pl.pallas_call(
        kernel,
        out_shape=[jax.ShapeDtypeStruct((m, 4096), jnp.float32)] * (1 + final_groups),
        in_specs=[vmem] * 5 + [hbm] * 2,
        out_specs=[vmem] * (1 + final_groups),
        scratch_shapes=[
            pltpu.VMEM((slots, layout.NSL, layout.GU_ROWS, 2 * layout.WS), jnp.uint32),
            pltpu.VMEM((slots, layout.DN_ROWS, layout.K), jnp.uint32),
            pltpu.SemaphoreType.DMA((2, slots)),
        ],
        interpret=pltpu.InterpretParams(),
    )
    latent, *rest = inputs
    results = call(jnp.asarray(latent, jnp.bfloat16), *rest)
    outputs = [np.asarray(o).view(np.uint32) for o in results]
    return outputs if final_groups else outputs[0]


@pytest.mark.parametrize("m,experts", [(24, 3), (40, 30)])
def test_gathered_rows_match_the_compact_rows(monkeypatch, m, experts):
    """The gathered path (rows read from the per-token buffer, staged first passes,
    one-row-ahead accumulate) and the compact path (precopied rows) give the same
    bits, with experts of none to ``m`` rows (several 8- and 16-row passes)."""
    inputs = _inputs(m, experts, seed=m)
    compact = _run(monkeypatch, inputs, PRECOPY_MAX=128)
    gathered = _run(monkeypatch, inputs, PRECOPY_MAX=8)
    assert (
        np.isfinite(compact.view(np.float32)).all()
        and np.abs(compact.view(np.float32)).sum() > 0
    )
    np.testing.assert_array_equal(gathered, compact)


@pytest.mark.parametrize("precopy_max", [128, 8])
def test_sixteen_row_passes_match_eight_row_passes(monkeypatch, precopy_max):
    """Paired passes (two 8-row halves under one dot per weight tile, an odd last
    pass alone) give the 8-row passes' bits on both row paths, with experts of 8,
    9 to 16, 17 to 24 and 26 rows."""
    inputs = _inputs(64, 8, seed=20)
    eight = _run(monkeypatch, inputs, PRECOPY_MAX=precopy_max)
    sixteen = _run(
        monkeypatch, inputs, sixteen_row_passes=True, PRECOPY_MAX=precopy_max
    )
    np.testing.assert_array_equal(sixteen, eight)


@pytest.mark.parametrize("precopy_max", [128, 8])
def test_early_setup_keeps_the_bits(monkeypatch, precopy_max):
    """The shortened setup (first loads at the token table, used token rows only,
    split visit order, unrolled row copy) gives the same bits on both row paths,
    with and without paired passes."""
    inputs = _inputs(40, 30, seed=7)
    for sixteen in (False, True):
        base = _run(
            monkeypatch, inputs, sixteen_row_passes=sixteen, PRECOPY_MAX=precopy_max
        )
        early = _run(
            monkeypatch,
            inputs,
            sixteen_row_passes=sixteen,
            early_setup=True,
            PRECOPY_MAX=precopy_max,
        )
        np.testing.assert_array_equal(early, base)


@pytest.mark.parametrize("m", [64, 96, 128])
def test_group_order_sorts_groups_by_their_last_expert(m):
    """final_groups' order: every 4-token group once, by the last local expert
    its tokens picked (-1: none), ties by group."""
    import jax.numpy as jnp

    from vllm_torchtpu.megakernel.kimi_k3.kernels import routed_expert_stream as stream

    class Rows:
        def __init__(self):
            self.rows = np.zeros((8, 128), np.int32)

        def __setitem__(self, index, value):
            self.rows[index] = np.asarray(value)

    rng = np.random.default_rng(m)
    for counts_high in (0, 6):
        selections = rng.integers(0, 112, (m, SELECTIONS)).astype(np.int32)
        counts = rng.integers(0, counts_high + 1, (m,)).astype(np.int32)
        table = Rows()
        stream._group_order(
            m, 4, jnp.asarray(selections), jnp.asarray(counts), table, 1
        )
        picks = [max([-1, *selections[t, : counts[t]]]) for t in range(m)]
        last = np.array(picks).reshape(-1, 4).max(axis=1)
        order = sorted(range(m // 4), key=lambda g: (last[g], g))
        assert table.rows[1, : m // 4].tolist() == order
        assert table.rows[2, : m // 4].tolist() == last[order].tolist()


@pytest.mark.parametrize("rows,width", [(8, 128), (16, 128), (8, 256), (16, 256)])
def test_masked_blocks_hold_each_block_on_its_own_rows(rows, width):
    """_masked_blocks' row group b is the FP8 rows with every lane outside block b
    (32 lanes) zeroed, the same bytes the dot reads block by block."""
    import jax
    import jax.numpy as jnp

    from vllm_torchtpu.megakernel.kimi_k3.kernels import routed_expert_stream as stream

    fp8 = jnp.float8_e4m3fn
    rng = np.random.default_rng(rows + width)
    values = (rng.standard_normal((rows, 512)) * 60).clip(-448, 448)
    values[0, :2] = [0.0, -0.0]
    a = jnp.asarray(values, jnp.float32).astype(fp8)
    off = 128
    blocks = jax.jit(stream._masked_blocks, static_argnums=(1, 2, 3))(
        a, off, width, fp8
    )
    got = np.asarray(blocks).view(np.uint8)
    source = np.asarray(a).view(np.uint8)[:, off : off + width]
    expected = np.zeros((width // 32 * rows, width), np.uint8)
    for b in range(width // 32):
        lanes = slice(32 * b, 32 * (b + 1))
        expected[b * rows : (b + 1) * rows, lanes] = source[:, lanes]
    np.testing.assert_array_equal(got, expected)


@pytest.mark.parametrize("precopy_max", [128, 8])
def test_final_groups_hand_over_the_final_rows(monkeypatch, precopy_max):
    """Each 4-token group is handed over once its rows are final, on both row
    paths: the rows handed over are the stream's output bits, and the output is
    unchanged."""
    from vllm_torchtpu.megakernel.kimi_k3.kernels.routed_expert_layout import K

    inputs = _inputs(40, 30, seed=11)
    base = _run(monkeypatch, inputs, PRECOPY_MAX=precopy_max)
    out, sent = _run(monkeypatch, inputs, final_groups=True, PRECOPY_MAX=precopy_max)
    np.testing.assert_array_equal(out, base)
    np.testing.assert_array_equal(sent[:, :K], base[:, :K])
