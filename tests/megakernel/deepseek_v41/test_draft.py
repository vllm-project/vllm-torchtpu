# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DSpark draft building blocks: acceptance (interpret mode) and the
non-causal draft attention core against the stock CSA2 kernel (TPU)."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.megakernel.deepseek_v41.kernels import draft

from . import attn_cases as cases
from .helpers import interpret_params
from .references import draft as draft_ref


def _accept_inputs(rng, requests, counts):
    targets = rng.integers(0, draft.VOCAB, (requests, draft.VERIFY)).astype(np.int32)
    drafts = rng.integers(0, draft.VOCAB, (requests, draft.BLOCK)).astype(np.int32)
    for b, a in enumerate(counts):
        drafts[b, :a] = targets[b, :a]
        if a < draft.BLOCK:
            drafts[b, a] = (targets[b, a] + 1) % draft.VOCAB
    first = rng.integers(0, 100_000, requests).astype(np.int32)
    return first, targets.reshape(-1), drafts.reshape(-1)


@pytest.mark.cpu_test
@pytest.mark.parametrize("synthetic", [False, True])
@pytest.mark.parametrize("requests,live", [(1, 1), (4, 3), (8, 8)])
def test_accept_matches_reference(synthetic, requests, live):
    rng = np.random.default_rng(requests * 10 + live)
    counts = rng.integers(0, 6, requests)
    first, targets, drafts = _accept_inputs(rng, requests, counts)
    thresholds = np.zeros(8, np.int32)
    thresholds[:5] = draft.rate_thresholds([0.9, 0.7, 0.6, 0.5, 0.3])
    seed = np.array([11, 3], np.int32)
    call = draft.accept_call(
        requests, synthetic=synthetic, interpret=interpret_params()
    )
    got = np.asarray(
        call(
            jnp.array([1], jnp.int32),
            jnp.array([live], jnp.int32),
            jnp.asarray(first),
            jnp.asarray(targets),
            jnp.asarray(drafts),
            jnp.asarray(thresholds),
            jnp.asarray(seed),
        )
    )
    count, anchor, base, emitted = draft_ref.reference_accept(
        first,
        targets,
        drafts,
        live,
        thresholds=thresholds[:5] if synthetic else None,
        seed=tuple(seed),
    )
    np.testing.assert_array_equal(got[:requests, 0], count)
    np.testing.assert_array_equal(got[:requests, 1], anchor)
    np.testing.assert_array_equal(got[:requests, 2], base)
    np.testing.assert_array_equal(got[:requests, 8:14].reshape(-1), emitted)
    if not synthetic:
        np.testing.assert_array_equal(count[:live], counts[:live])


@pytest.mark.cpu_test
@pytest.mark.parametrize("requests", [1, 8, 13])
def test_carry_rows_match_reference(requests):
    rng = np.random.default_rng(requests)
    g, k = draft.VERIFY, draft.BLOCK
    count = rng.integers(0, k + 1, requests)
    anchor, base = rng.integers(1, 1000, (2, requests))
    drafts = rng.integers(1, 1000, (k, requests))
    prior = rng.integers(1, 1000, (requests, 3))
    mapped = rng.integers(1, 1000, (requests, g))

    def kernel(count_, anchor_, base_, drafts_, prior_, mapped_, out_ref):
        out = {"count": count_, "anchor": anchor_, "base": base_}
        slots = [drafts_.at[pl.ds(i * requests, requests)] for i in range(k)]
        scalars = {"prior": prior_, "mapped": mapped_}
        out_ref[...] = draft._carry_lanes(requests, out, slots, scalars)

    shape = (draft.CARRY * draft.CARRY_LANES // 128, 128)
    call = pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct(shape, jnp.int32),
        in_specs=[pl.BlockSpec(memory_space=pltpu.SMEM)] * 6,
        out_specs=pl.BlockSpec(memory_space=pltpu.MemorySpace.VMEM),
        interpret=interpret_params() or False,
    )
    args = [count, anchor, base, drafts.reshape(-1), prior.reshape(-1)]
    got = call(*(jnp.asarray(a, jnp.int32) for a in (*args, mapped.reshape(-1))))
    got = np.asarray(got).reshape(draft.CARRY, draft.CARRY_LANES)
    want = np.zeros_like(got)
    for b in range(requests):
        seq = np.concatenate([prior[b, ::-1], mapped[b]])  # base - 1 is count + 3
        history = [seq[count[b] + 3 - c] for c in range(3)]
        row = [anchor[b], *drafts[:, b], base[b], *history]
        want[b, : len(row)] = row
    np.testing.assert_array_equal(got, want)


@pytest.mark.cpu_test
@pytest.mark.parametrize("max_position", [8192, 1048576 + 24, 24577])
def test_rope_table_rows_fill_whole_tiles(max_position):
    """A part tile row makes the device layout differ from the kernel's."""
    shape, _ = draft.weight_shapes(draft.DraftSpec(1), max_position)["rope_pairs"]
    assert shape[0] % 8 == 0 and shape[0] >= max_position / 2


@pytest.mark.cpu_test
def test_thresholds_are_the_float_rule():
    rates = np.array([0.0, 1e-7, 0.3, 0.5, 0.71, 1.0], np.float32)
    thresholds = draft.rate_thresholds(rates)
    bits = np.random.default_rng(0).integers(0, 1 << 24, 4096)
    bits = np.concatenate([bits, thresholds - 1, thresholds, [0, (1 << 24) - 1]])
    bits = np.clip(bits, 0, (1 << 24) - 1)
    u = (bits * 2.0**-24).astype(np.float32)
    for rate, threshold in zip(rates, thresholds):
        np.testing.assert_array_equal(bits < threshold, u < rate)


@pytest.mark.cpu_test
def test_uniform_bits_spread():
    bits = np.array(
        [
            int(draft.uniform_bits(jnp.int32(5), jnp.int32(step), b, j))
            for step in range(8)
            for b in range(8)
            for j in range(5)
        ]
    )
    assert bits.min() >= 0 and bits.max() < (1 << 24)
    assert len(np.unique(bits)) == bits.size
    assert 0.35 < (bits / (1 << 24)).mean() < 0.65


@pytest.mark.parametrize("requests,context", [(1, 100), (2, 3000), (8, 70_000)])
def test_draft_core_matches_stock_csa2(requests, context):
    if jax.devices()[0].platform != "tpu":
        pytest.skip("the stock oracle is a TPU kernel")
    from vllm_torchtpu.kernels.deepseek_v41.csa2.cache import prepare_swa_metadata
    from vllm_torchtpu.kernels.deepseek_v41.csa2.csa2 import csa2
    from vllm_torchtpu.megakernel.deepseek_v41.kernels import attn_core

    rows = draft.BLOCK * requests
    base_spec = attn_core.CoreSpec(rows=rows, group=draft.BLOCK, ratio=0, interleave=1)
    case = cases.build_case(base_spec, context, seed=requests)
    rng = np.random.default_rng(requests)
    base = case.positions.reshape(requests, draft.BLOCK)[:, 0]
    accepted = rng.integers(0, 6, requests)
    first = base - accepted - 1
    ctx_pos = (first[:, None] + np.arange(draft.VERIFY)[None, :]).reshape(-1)
    ctx_kv = rng.standard_normal((ctx_pos.size, 512)).astype(jnp.bfloat16)
    # The pool as the stock sees it: context rows, then the block rows.
    pool = np.asarray(case.swa_pool).copy()
    kv_new = np.asarray(case.kv_new)
    for t, p in enumerate(ctx_pos):
        b = t // draft.VERIFY
        cases._write_swa(pool, case.swa_pages[b, p // 64], p % 64, ctx_kv[t])
    for t, p in enumerate(case.positions):
        b = t // draft.BLOCK
        cases._write_swa(pool, case.swa_pages[b, p // 64], p % 64, kv_new[t])
    starts = jnp.arange(requests + 1, dtype=jnp.int32) * draft.BLOCK
    metadata, bounds, _ = prepare_swa_metadata(
        jnp.asarray(case.swa_pages),
        starts,
        jnp.asarray(case.positions),
        jnp.asarray(case.swa_min),
        page_size=64,
        page_stride=64,
        row_offset=0,
        non_causal=True,
    )
    want = np.asarray(
        csa2(
            case.q,
            None,
            None,
            jnp.asarray(pool),
            starts,
            jnp.asarray(case.positions),
            case.sink,
            cases.stock_inverse_rope(case.rope_rows),
            swa_metadata=metadata,
            swa_bounds=bounds,
            scale=512**-0.5,
            bq=6,
        ).astype(jnp.float32)
    )
    spec = draft.DraftCoreSpec(rows=rows, group=draft.BLOCK, ratio=0, interleave=1)
    swa_first = (np.maximum(base - 128, 0) // 64).astype(np.int32)
    cols = np.minimum(
        swa_first[:, None] + np.arange(spec.swa_columns), case.swa_pages.shape[1] - 1
    )
    window = np.take_along_axis(case.swa_pages, cols, axis=1).astype(np.int32)
    call = draft.draft_core_call(spec)
    for rank in (0, 5):
        heads = slice(rank * 8, (rank + 1) * 8)
        got = call(
            jnp.array([1], jnp.int32),
            jnp.asarray(case.positions),
            jnp.array([requests], jnp.int32),
            jnp.asarray(window.reshape(-1)),
            jnp.asarray(swa_first),
            jnp.asarray(case.swa_min),
            jnp.asarray(ctx_pos.astype(np.int32)),
            case.q[:, heads],
            case.kv_new.astype(jnp.float32),
            jnp.asarray(ctx_kv).astype(jnp.float32),
            case.rope_rows,
            case.sink[heads, None],
            case.swa_pool,
        )
        np.testing.assert_array_equal(
            np.asarray(got.astype(jnp.float32)), want[:, heads]
        )
