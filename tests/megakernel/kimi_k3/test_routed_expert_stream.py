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
    triple_passes=False,
    reduced_visits=False,
    route_picks=None,
    two_row_passes=False,
    quad_passes=False,
    tables_under_latent=False,
    started_loads=0,
    few_row_passes=False,
    planned_sends=False,
    early_gate_up_loads=False,
    copy_pieces=1,
    slots=None,
    narrow_rows=0,
    lead_loads=None,
    lead_after_tables=False,
    **constants,
):
    """The stream's output bits; with ``final_groups`` also each 4-token group's
    rows as ``final_groups`` handed them over. ``route_picks``: the stream's, as
    arrays (passed as VMEM refs). ``copy_pieces``: the decoder's expert loads
    (``make_expert_copies``) of that many DMAs a family. ``slots``: the ring's
    slot count (default ``SLOTS``). ``narrow_rows``, ``lead_loads`` (default
    ``LEAD_LOADS``), ``lead_after_tables``: the stream's."""
    import jax
    import jax.numpy as jnp
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    from vllm_torchtpu.megakernel.kimi_k3.kernels import decode_megakernel as decode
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
    m, slots = inputs[0].shape[0], slots or stream.SLOTS
    n_picks = 0 if route_picks is None else len(route_picks)

    def kernel(
        latent,
        selections,
        probabilities,
        counts,
        totals,
        gate_up_hbm,
        down_hbm,
        *refs,
    ):
        picks, (out, *refs) = refs[:n_picks], refs[n_picks:]
        sent = refs[0] if final_groups else None
        gate_up_ring, down_ring, semaphores = refs[-3:]
        weights = SimpleNamespace(
            expert_gate_up_projection=gate_up_hbm,
            expert_gate_up_projection_vmem=gate_up_ring,
            expert_down_projection=down_hbm,
            expert_down_projection_vmem=down_ring,
            expert_copy_semaphores=semaphores,
        )

        def copy_expert(expert, slot, gate_up=True, down=True):
            if copy_pieces > 1:
                return decode.MixtureOfExpertsWeights.make_expert_copies(
                    weights,
                    expert,
                    slot,
                    gate_up=gate_up,
                    down=down,
                    pieces=copy_pieces,
                )
            return SimpleNamespace(
                gate_up=pltpu.make_async_copy(
                    gate_up_hbm.at[expert],
                    gate_up_ring.at[slot],
                    semaphores.at[slot, 0],
                )
                if gate_up
                else None,
                down=pltpu.make_async_copy(
                    down_hbm.at[expert], down_ring.at[slot], semaphores.at[slot, 2]
                )
                if down
                else None,
            )

        def hand_over(g, rows):
            sent[pl.ds(g * 4, 4), : layout.K] = rows

        unused = (None,) * 5  # Kimi's loop's accumulators and compact sources
        if started_loads:
            stream.start_first_loads(
                selections[...], counts[...][:, 0], copy_expert, started_loads
            )
        stream.run_routed_expert_stream(
            latent, selections[...], probabilities[...], counts[...][:, 0],
            totals[...][:, 0], gate_up_ring, None, down_ring, None, out, *unused,
            copy_expert,
            expert_input_size=layout.K, expert_width=layout.NSL * layout.WS,
            expert_output_size=layout.K, sixteen_row_passes=sixteen_row_passes,
            early_setup=early_setup,
            triple_passes=triple_passes, reduced_visits=reduced_visits,
            route_picks=tuple(picks) if picks else None, two_row_passes=two_row_passes,
            quad_passes=quad_passes,
            tables_under_latent=tables_under_latent,
            started_loads=started_loads,
            few_row_passes=few_row_passes,
            planned_sends=planned_sends,
            early_gate_up_loads=early_gate_up_loads,
            slots=slots,
            narrow_rows=narrow_rows,
            lead_loads=stream.LEAD_LOADS if lead_loads is None else lead_loads,
            lead_after_tables=lead_after_tables,
            final_groups=(4, hand_over) if final_groups else None,
        )  # fmt: skip

    vmem, hbm = pl.BlockSpec(memory_space=pltpu.VMEM), pl.BlockSpec(memory_space=pl.ANY)
    call = pl.pallas_call(
        kernel,
        out_shape=[jax.ShapeDtypeStruct((m, 4096), jnp.float32)] * (1 + final_groups),
        in_specs=[vmem] * 5 + [hbm] * 2 + [vmem] * n_picks,
        out_specs=[vmem] * (1 + final_groups),
        scratch_shapes=[
            pltpu.VMEM((slots, layout.NSL, layout.GU_ROWS, 2 * layout.WS), jnp.uint32),
            pltpu.VMEM((slots, layout.DN_ROWS, layout.K), jnp.uint32),
            pltpu.SemaphoreType.DMA((slots, 4)),  # [slot, 0] gate/up, [slot, 2] down
        ],
        interpret=pltpu.InterpretParams(),
    )
    latent, *rest = inputs
    results = call(jnp.asarray(latent, jnp.bfloat16), *rest, *(route_picks or ()))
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


@pytest.mark.parametrize("experts,seed", [(8, 20), (4, 21)])
@pytest.mark.parametrize("triple_passes", [False, True])
@pytest.mark.parametrize("precopy_max", [128, 8])
def test_sixteen_row_passes_match_eight_row_passes(
    monkeypatch, precopy_max, triple_passes, experts, seed
):
    """Paired passes (two 8-row halves under one dot per weight tile, an odd last
    pass alone or, with triple_passes, joined to the pair before it) give the
    8-row passes' bits on both row paths, with experts of 8, 9 to 16, 17 to 24 and
    26 rows (8 experts) or of 32 to 40 rows (4 experts: a pair, then the
    joined pass)."""
    inputs = _inputs(64, experts, seed=seed)
    eight = _run(monkeypatch, inputs, PRECOPY_MAX=precopy_max)
    sixteen = _run(
        monkeypatch,
        inputs,
        sixteen_row_passes=True,
        triple_passes=triple_passes,
        PRECOPY_MAX=precopy_max,
    )
    np.testing.assert_array_equal(sixteen, eight)


def test_two_row_passes_match_one_and_two_row_passes(monkeypatch):
    """With two_row_passes, the gathered path's 1-row visits run the 2-row pass with
    a padding row and give the 1-row passes' bits (WIDE_ROW_PACK_ROWS=(1, 2), each
    visit a pass of exactly its rows); ROW_PACK_MAX_M=0 puts 40 tokens above the
    1- and 2-row packs, as at 192 and 256 rows."""
    inputs = _inputs(40, 30, seed=11)
    _, selections, _, counts = inputs[:4]
    routes = np.concatenate([selections[t, : counts[t, 0]] for t in range(40)])
    rows = np.bincount(routes)
    assert (rows == 1).any() and (rows == 2).any()  # both visit kinds the pass takes
    common = dict(
        sixteen_row_passes=True, triple_passes=True, PRECOPY_MAX=8, ROW_PACK_MAX_M=0
    )
    exact = _run(monkeypatch, inputs, WIDE_ROW_PACK_ROWS=(1, 2), **common)
    padded = _run(monkeypatch, inputs, two_row_passes=True, **common)
    assert np.abs(exact.view(np.float32)).sum() > 0
    np.testing.assert_array_equal(padded, exact)


def _exact_expert():
    """Stand-ins for the stream's gate/up and down that read a pass's rows, row
    scales and entry with exact arithmetic: the CPU's elementwise code rounds some
    elements of a 32-row pass differently from the same rows of a narrower pass, so
    only exact arithmetic compares pass bookkeeping bit for bit."""
    import jax.numpy as jnp

    from vllm_torchtpu.megakernel.kimi_k3.kernels import routed_expert_layout as layout

    ws, k = layout.WS, layout.K

    def gate_up(lhs, row_scale, ring, scales, slot, entry, stage=None, narrow=False):
        rows = lhs.astype(jnp.float32)[:, entry * ws : (entry + 1) * ws]
        return rows * jnp.where(row_scale > 0.025, 2.0, 1.0)  # about half the rows

    def down(act, ring, scales, slot, entry, stage=None, narrow=False):
        out = jnp.concatenate([act] * -(-k // ws), axis=1)[:, :k]
        return out if stage is None else out.reshape(act.shape[0], k // 128, 128)

    return {"_gate_up_activation": gate_up, "_down": down}


@pytest.mark.parametrize("precopy_max", [128, 8])
def test_quad_passes_match_eight_row_passes(monkeypatch, precopy_max):
    """32-row leading passes take the rows, scales and weights of the 8-row passes
    and accumulate them alike on both row paths, with experts of 64 rows (two 32-row
    passes), 52 (one, then the 24-row pass), 44 (one, then a pair) and 40 (a pair
    and the 24-row pass)."""
    latent, selections, probabilities, counts, totals, gate_up, down = _inputs(
        64, 4, seed=24
    )
    a, b, c, d = selections[0, :4]  # the four local experts
    for t in range(64):
        routes = [a] + [b] * (t < 44) + [c] * (t < 52) + [d] * (t >= 24)
        counts[t, 0] = len(routes)
        selections[t, : len(routes)] = routes
    inputs = (latent, selections, probabilities, counts, totals, gate_up, down)
    exact = _exact_expert()
    eight = _run(monkeypatch, inputs, PRECOPY_MAX=precopy_max, **exact)
    quad = _run(
        monkeypatch,
        inputs,
        sixteen_row_passes=True,
        triple_passes=True,
        quad_passes=True,
        PRECOPY_MAX=precopy_max,
        **exact,
    )
    assert np.abs(eight.view(np.float32)).sum() > 0
    np.testing.assert_array_equal(quad, eight)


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


def test_reduced_visits_keep_the_bits(monkeypatch):
    """The gathered path's early setup with the reduced visit list (its later ring
    loads' experts from the list's lanes) gives the same bits as with the vector one."""
    inputs = _inputs(40, 30, seed=7)
    vector = _run(
        monkeypatch, inputs, sixteen_row_passes=True, early_setup=True, PRECOPY_MAX=8
    )
    reduced = _run(
        monkeypatch, inputs, sixteen_row_passes=True, early_setup=True,
        reduced_visits=True, PRECOPY_MAX=8,
    )  # fmt: skip
    np.testing.assert_array_equal(reduced, vector)


def _as_picks(inputs, seed):
    """The routes of ``inputs`` as the stream's ``route_picks`` (one 128-token half):
    each token's slots at random pick positions in slot order, the picks between them
    local ids it does not own."""
    from vllm_torchtpu.megakernel.kimi_k3.kernels import routed_expert_layout as layout

    _, selections, probabilities, counts, totals = inputs[:5]
    rng = np.random.default_rng(seed)
    m = selections.shape[0]
    local = rng.integers(0, layout.EXPERTS, (SELECTIONS, 128)).astype(np.int32)
    picked = rng.random((SELECTIONS, 128)).astype(np.float32)
    owned = np.zeros((SELECTIONS, 128), np.int32)
    total = np.ones((8, 128), np.float32)
    for t in range(m):
        count = counts[t, 0]
        at = np.sort(rng.choice(SELECTIONS, count, replace=False))
        local[at, t], picked[at, t] = selections[t, :count], probabilities[t, :count]
        owned[at, t] = 1
        total[0, t] = totals[t, 0]
    return local, picked, owned, total


def test_route_picks_keep_the_bits(monkeypatch):
    """The gathered path fed the routes as picks (route_picks) gives the bits of the
    per-token slots."""
    inputs = _inputs(40, 30, seed=7)
    slots = _run(
        monkeypatch, inputs, sixteen_row_passes=True, early_setup=True, PRECOPY_MAX=8
    )
    picks = _run(
        monkeypatch, inputs, sixteen_row_passes=True, early_setup=True,
        route_picks=_as_picks(inputs, seed=3), PRECOPY_MAX=8,
    )  # fmt: skip
    np.testing.assert_array_equal(picks, slots)


def test_group_order_of_route_picks():
    """final_groups' order from the routes as picks (route_picks) is the order the
    per-token slots give."""
    import jax
    import jax.numpy as jnp
    from jax.experimental import pallas as pl

    from vllm_torchtpu.megakernel.kimi_k3.kernels import routed_expert_stream as stream

    m = 40
    inputs = _inputs(m, 30, seed=11)
    _, selections, _, counts, _ = inputs[:5]

    def kernel(selections, counts, *refs):
        picks, (by_slots, by_picks) = refs[:4], refs[4:]
        routes = (m, 4, selections[...], counts[...][:, 0])
        stream._group_order(*routes, by_slots, 0)
        stream._group_order(*routes, by_picks, 0, picks=picks)

    order = jax.ShapeDtypeStruct((8, 128), jnp.int32)
    by_slots, by_picks = pl.pallas_call(kernel, out_shape=[order] * 2, interpret=True)(
        selections, counts, *_as_picks(inputs, seed=5)
    )
    by_slots, by_picks = np.asarray(by_slots)[:2], np.asarray(by_picks)[:2]
    assert len(set(by_slots[1, : m // 4])) > 2
    np.testing.assert_array_equal(by_picks, by_slots)


def test_route_picks_hand_over_the_final_rows(monkeypatch):
    """The gathered path fed the routes as picks hands over each 4-token group's
    final rows, and gives the per-token slots' output bits."""
    from vllm_torchtpu.megakernel.kimi_k3.kernels.routed_expert_layout import K

    inputs = _inputs(40, 30, seed=11)
    base = _run(monkeypatch, inputs, final_groups=True, PRECOPY_MAX=8)[0]
    out, sent = _run(
        monkeypatch, inputs, final_groups=True, route_picks=_as_picks(inputs, seed=5),
        PRECOPY_MAX=8,
    )  # fmt: skip
    np.testing.assert_array_equal(out, base)
    np.testing.assert_array_equal(sent[:, :K], base[:, :K])


@pytest.mark.parametrize("precopy_max", [128, 8])
def test_few_row_passes_keep_the_bits(monkeypatch, precopy_max):
    """Few-row passes without paired passes (the 1- and 2-row visits as passes of
    just their rows, the others as 8-row passes) give the 8-row passes' bits on
    both row paths, with experts of 1, 2 and more rows."""
    inputs = _inputs(40, 30, seed=7)
    selections, counts = inputs[1], inputs[3][:, 0]
    rows = np.bincount(
        np.concatenate([selections[t, : counts[t]] for t in range(40)]), minlength=1
    )
    assert {1, 2} <= set(rows.tolist()) and rows.max() > 2
    options = dict(early_setup=True, tables_under_latent=True, PRECOPY_MAX=precopy_max)
    eight = _run(monkeypatch, inputs, **options)
    few = _run(monkeypatch, inputs, few_row_passes=True, **options)
    np.testing.assert_array_equal(few, eight)


@pytest.mark.parametrize("precopy_max", [128, 8])
def test_tables_under_latent_keep_the_bits(monkeypatch, precopy_max):
    """Waiting the tables' SMEM copy after the quantization (the other ring loads'
    experts from the count row) gives the early setup's bits on both row paths."""
    inputs = _inputs(40, 30, seed=9)
    early = _run(monkeypatch, inputs, early_setup=True, PRECOPY_MAX=precopy_max)
    late = _run(
        monkeypatch,
        inputs,
        early_setup=True,
        tables_under_latent=True,
        PRECOPY_MAX=precopy_max,
    )
    np.testing.assert_array_equal(late, early)


@pytest.mark.parametrize("started_loads", [1, 3])
@pytest.mark.parametrize("precopy_max", [128, 8])
def test_started_loads_keep_the_bits(monkeypatch, precopy_max, started_loads):
    """The first ring loads started from the routes before the stream
    (start_first_loads) load the experts the stream visits first: the early
    setup's bits on both row paths, with and without the late table wait."""
    inputs = _inputs(40, 30, seed=11)
    early = _run(monkeypatch, inputs, early_setup=True, PRECOPY_MAX=precopy_max)
    for late in (False, True):
        started = _run(
            monkeypatch,
            inputs,
            early_setup=True,
            tables_under_latent=late,
            started_loads=started_loads,
            PRECOPY_MAX=precopy_max,
        )
        np.testing.assert_array_equal(started, early)


@pytest.mark.parametrize("m", [72, 192, 256])
def test_token_table_lists_each_experts_tokens(m):
    """The gathered path's token table: row k of expert e its k-th smallest token,
    row m its count, with experts of none to tens of tokens and both halves of the
    batch above 128 tokens."""
    import jax
    import jax.numpy as jnp
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    from vllm_torchtpu.megakernel.kimi_k3.kernels import routed_expert_stream as stream

    experts, rows = stream.EXPERTS, stream._token_rows(m)

    def kernel(selections, probabilities, counts, totals, tokens, weights):
        remaining, counts_row = stream._expert_counts(
            m,
            selections[...],
            probabilities[...],
            counts[...][:, 0],
            totals[...][:, 0],
            weights,
        )
        stream._expert_tables(m, remaining, counts_row, tokens)

    rng = np.random.default_rng(m)
    hot = rng.choice(experts, 4, replace=False)
    selections = rng.integers(0, experts, (m, SELECTIONS)).astype(np.int32)
    for t in range(m):
        selections[t, :4] = rng.choice(np.concatenate([hot, rng.choice(experts, 4)]), 4)
    counts = rng.integers(0, 9, (m, 1)).astype(np.int32)
    probabilities = rng.random((m, SELECTIONS)).astype(np.float32)
    totals = probabilities.sum(1, keepdims=True)
    tokens, _ = pl.pallas_call(
        kernel,
        out_shape=[
            jax.ShapeDtypeStruct((rows, 128), jnp.int32),
            jax.ShapeDtypeStruct((experts, 128 * -(-m // 128)), jnp.float32),
        ],
        interpret=pltpu.InterpretParams(),
    )(selections, probabilities, counts, totals)
    tokens = np.asarray(tokens)
    for e in range(experts):
        picked = [t for t in range(m) if e in selections[t, : counts[t, 0]]]
        assert tokens[m, e] == len(picked)
        assert tokens[: len(picked), e].tolist() == picked


@pytest.mark.parametrize("form", ["_visit_list_vector", "_visit_list_reduced"])
@pytest.mark.parametrize("touched", [0, 1, 37, 112])
def test_visit_list_holds_the_touched_experts(touched, form):
    """The gathered path's vector visit lists: the experts with tokens in ascending id,
    then zeros (a valid id after the last visit), and their number."""
    import jax
    import jax.numpy as jnp
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    from vllm_torchtpu.megakernel.kimi_k3.kernels import routed_expert_stream as stream

    rng = np.random.default_rng(touched)
    ids = np.sort(rng.choice(stream.EXPERTS, touched, replace=False))
    counts = np.zeros((1, 128), np.int32)
    counts[0, ids] = rng.integers(1, 9, touched)
    table = pl.pallas_call(
        lambda counts_row, table: getattr(stream, form)(counts_row[...], table),
        out_shape=jax.ShapeDtypeStruct((8, 128), jnp.int32),
        interpret=pltpu.InterpretParams(),
    )(counts)
    table = np.asarray(table)
    assert table[3].tolist() == [*ids.tolist(), *[0] * (128 - touched)]
    assert (table[5] == touched).all()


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


@pytest.mark.parametrize("rows", [1, 2, 4])
def test_few_row_passes_match_the_eight_row_pass(monkeypatch, rows):
    """_block_dot_rows, its multipliers read from the ring, gives _block_dot's bits
    (scales expanded, 8 rows) on its rows: gate/up and both down entries (entry 1's
    blocks start at multiplier row 12, sublane 4)."""
    import jax
    import jax.numpy as jnp
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    from vllm_torchtpu.megakernel.kimi_k3.kernels import routed_expert_layout as layout
    from vllm_torchtpu.megakernel.kimi_k3.kernels import routed_expert_stream as stream

    class StrideZeroAsOneRow:  # as in _run
        def __getattr__(self, name):
            return getattr(pl, name)

        def ds(self, start, size=None, stride=None):
            if stride == 0:
                return pl.ds(start, 1)
            return pl.ds(start, size) if stride is None else pl.ds(start, size, stride)

    monkeypatch.setattr(stream, "pl", StrideZeroAsOneRow())
    *_, gate_up, down = _inputs(8, 1, seed=rows)
    rng = np.random.default_rng(rows)
    fp8, f32 = jnp.float8_e4m3fn, jnp.float32
    nsl, ws, k = layout.NSL, layout.WS, layout.K
    values = (rng.standard_normal((8, k)) * 40).clip(-448, 448)
    act = jnp.asarray(values, f32).astype(fp8)
    act_down = act[:, :ws]

    def kernel(act, act_down, gate_up, down, eight, few, gu_scales, dn_scales, *stage):
        stream._expand_scales(gate_up, down, gu_scales, dn_scales, 0)
        for e in range(nsl):
            packed = gate_up.at[0, e, pl.ds(0, k // 8), :]
            eight[e, :, : 2 * ws] = stream._block_dot(
                act[...], packed, gu_scales.at[e], k, 2 * ws, dot_tile=128, adt=fp8
            )
            few[e, :, : 2 * ws] = stream._block_dot_rows(
                act[pl.ds(0, rows)], packed, stream._gate_up_scale_tile(gate_up, 0, e),
                k, 2 * ws, adt=fp8, stage=stage,
            )  # fmt: skip
            packed = down.at[0, pl.ds(e * ws // 8, ws // 8), :]
            first = e * layout.DN_BLOCKS
            eight[nsl + e] = stream._block_dot(
                act_down[...], packed, dn_scales, ws, k, dot_tile=256, adt=fp8,
                first_block=first,
            )  # fmt: skip
            few[nsl + e] = stream._block_dot_rows(
                act_down[pl.ds(0, rows)], packed, stream._down_scale_tile(down, 0), ws,
                k, adt=fp8, stage=stage, first_block=first,
            )  # fmt: skip

    vmem = pl.BlockSpec(memory_space=pltpu.VMEM)
    eight, few = pl.pallas_call(
        kernel,
        out_shape=[
            jax.ShapeDtypeStruct((2 * nsl, 8, k), f32),
            jax.ShapeDtypeStruct((2 * nsl, rows, k), f32),
        ],
        in_specs=[vmem] * 4,
        out_specs=[vmem] * 2,
        scratch_shapes=[
            pltpu.VMEM((nsl, stream.GATE_UP_SCALE_ROWS, 2 * ws), f32),
            pltpu.VMEM((stream.DOWN_SCALE_ROWS, k), f32),
            *[pltpu.VMEM((64, 128), f32)] * stream.ROW_STAGE_SLOTS,
        ],
        interpret=pltpu.InterpretParams(),
    )(act, act_down, gate_up[:1], down[:1])
    eight, few = np.asarray(eight)[:, :rows], np.asarray(few)
    width = [2 * ws] * nsl + [k] * nsl  # gate/up fills the first 2 WS columns
    for part, n in enumerate(width):
        got = few[part, :, :n]
        assert np.isfinite(got).all() and np.abs(got).sum() > 0
        np.testing.assert_array_equal(
            got.view(np.uint32), eight[part, :, :n].view(np.uint32)
        )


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


@pytest.mark.parametrize("few_row_passes", [False, True])
def test_planned_sends_hand_over_the_final_rows(monkeypatch, few_row_passes):
    """Compact path: each visit's planned count of final groups hands over the
    same final rows as the checked sends, with the output unchanged."""
    inputs = _inputs(40, 30, seed=13)
    options = dict(
        early_setup=True, tables_under_latent=True, few_row_passes=few_row_passes,
        final_groups=True, PRECOPY_MAX=128,
    )  # fmt: skip
    base = _run(monkeypatch, inputs, **options)
    planned = _run(monkeypatch, inputs, planned_sends=True, **options)
    for got, want in zip(planned, base):
        np.testing.assert_array_equal(got, want)


@pytest.mark.parametrize("precopy_max", [128, 8])
def test_early_gate_up_loads_keep_the_bits(monkeypatch, precopy_max):
    """Refilling a slot's gate/up family before the visit's down dots (single-pass
    visits) gives the few-row passes' bits on both row paths, with experts of 1,
    2 and more rows."""
    inputs = _inputs(40, 30, seed=7)
    options = dict(
        early_setup=True, tables_under_latent=True, few_row_passes=True,
        PRECOPY_MAX=precopy_max,
    )  # fmt: skip
    base = _run(monkeypatch, inputs, **options)
    early = _run(monkeypatch, inputs, early_gate_up_loads=True, **options)
    np.testing.assert_array_equal(early, base)


@pytest.mark.parametrize("precopy_max", [128, 8])
def test_copy_pieces_keep_the_bits(monkeypatch, precopy_max):
    """Expert loads as four DMAs a family (the decoder's make_expert_copies)
    land the same bytes: the one-DMA loads' bits on both row paths, with the
    first ring loads started from the routes."""
    inputs = _inputs(40, 30, seed=11)
    options = dict(
        early_setup=True, tables_under_latent=True, few_row_passes=True,
        started_loads=1, PRECOPY_MAX=precopy_max,
    )  # fmt: skip
    base = _run(monkeypatch, inputs, **options)
    pieces = _run(monkeypatch, inputs, copy_pieces=4, **options)
    np.testing.assert_array_equal(pieces, base)


@pytest.mark.parametrize("precopy_max", [128, 8])
def test_a_deeper_ring_keeps_the_bits(monkeypatch, precopy_max):
    """A ring of four slots (the decoder's STREAM_RING_SLOTS) gives the default
    ring's bits on both row paths, with the gate/up families refilled before the
    down dots and the first ring load started from the routes."""
    inputs = _inputs(40, 30, seed=13)
    options = dict(
        early_setup=True, tables_under_latent=True, few_row_passes=True,
        started_loads=1, early_gate_up_loads=True, PRECOPY_MAX=precopy_max,
    )  # fmt: skip
    base = _run(monkeypatch, inputs, **options)
    deeper = _run(monkeypatch, inputs, slots=4, **options)
    np.testing.assert_array_equal(deeper, base)


@pytest.mark.parametrize("precopy_max", [128, 8])
def test_lead_loads_from_the_count_row_keep_the_bits(monkeypatch, precopy_max):
    """Every slot of a four-slot ring loaded from the count row, before the
    tables (the decoder's STREAM_LEAD_LOADS), after the first ring load started
    from the routes, gives the bits of the later loads on both row paths."""
    inputs = _inputs(40, 30, seed=19)
    options = dict(
        early_setup=True, tables_under_latent=True, few_row_passes=True,
        started_loads=1, early_gate_up_loads=True, slots=4, PRECOPY_MAX=precopy_max,
    )  # fmt: skip
    base = _run(monkeypatch, inputs, **options)
    lead = _run(monkeypatch, inputs, lead_loads=4, **options)
    np.testing.assert_array_equal(lead, base)


def test_lead_loads_after_the_compact_tables_keep_the_bits(monkeypatch):
    """The same lead loads started once the compact tables have read the route
    masks (the decoder's STREAM_LEAD_AFTER_TABLES_SHAPES) give the same bits."""
    inputs = _inputs(40, 30, seed=19)
    options = dict(
        early_setup=True, tables_under_latent=True, few_row_passes=True,
        started_loads=1, early_gate_up_loads=True, slots=4, PRECOPY_MAX=128,
    )  # fmt: skip
    base = _run(monkeypatch, inputs, **options)
    lead = _run(monkeypatch, inputs, lead_loads=4, lead_after_tables=True, **options)
    np.testing.assert_array_equal(lead, base)


@pytest.mark.parametrize("narrow_rows", [0, 2])
@pytest.mark.parametrize("precopy_max", [128, 8])
def test_paired_passes_keep_the_bits_with_early_gate_up_loads_and_four_slots(
    monkeypatch, precopy_max, narrow_rows
):
    """The paired visit body (the B16x4-B32x4 verifies' stream) with its gate/up
    families refilled before the down dots, then also with a ring of four slots,
    gives the default ring's bits on both row paths, with and without narrow
    passes, with experts of 1, 2 and more rows."""
    inputs = _inputs(40, 30, seed=17)
    options = dict(
        early_setup=True, tables_under_latent=True, sixteen_row_passes=True,
        triple_passes=True, narrow_rows=narrow_rows, PRECOPY_MAX=precopy_max,
    )  # fmt: skip
    base = _run(monkeypatch, inputs, **options)
    early = _run(monkeypatch, inputs, early_gate_up_loads=True, **options)
    np.testing.assert_array_equal(early, base)
    deeper = _run(monkeypatch, inputs, early_gate_up_loads=True, slots=4, **options)
    np.testing.assert_array_equal(deeper, base)
