# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The prefill commit against the reference cache writers (interpret mode
on CPU): a packed window of a middle chunk, a final chunk, a prefix-hit
replay and a one-row piece on a two-bank vLLM pool; every bank row outside
the rows the window commits is unchanged."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.megakernel.deepseek_v41 import prefill_plan as pp
from vllm_torchtpu.megakernel.deepseek_v41.kernels import caches, stack
from vllm_torchtpu.megakernel.deepseek_v41.kernels import prefill_commit as pc

from .helpers import interpret_params
from .references import prefill_commit as prefill_commit_ref

pytestmark = pytest.mark.cpu_test

POOL = stack.BoundPool(
    bank_rows=(16 * 1024, 16 * 1024),
    block_rows=1024,
    records=(256, 384, 512, 0),
    keys=(712, 752, 792, 640),
    rings=(0, 64, 128),
)
LAYERS, ENCODER, DRAFT = 4, 2, 1
SWA_GROUP, RECORD_GROUP, RING_GROUP = 0, 1, 2
BLOCK_COLUMNS = 20


def _window(case):
    if case == "packed":
        chunks = [
            pp.PromptChunk(0, 77, 377, 9000, 9000),  # middle chunk, odd start
            pp.PromptChunk(1, 4000, 4300, 4301, 4301),  # final chunk
            pp.PromptChunk(2, 896, 1096, 1097, 1097, replay_start=896),  # hit 1024
            pp.PromptChunk(3, 301, 302, 303, 303),  # one row, final
        ]
    else:  # one long final piece: whole record and key pages
        chunks = [pp.PromptChunk(0, 512, 1535, 1536, 1536)]
    (window,) = pp.step_windows(chunks, windows=(512, 1024, 2048))
    return window


def _tables(window, rng):
    """Block-table rows per request: the SWA group (64-token pages), the
    compressed group (256-token blocks), the ring group; blocks drawn
    without repeats from the pool's 32 (SWA 1-12, records 13-26, rings
    27-30)."""
    swa_blocks = iter(rng.permutation(np.arange(1, 13)))
    record_blocks = iter(rng.permutation(np.arange(13, 27)))
    ring_blocks = iter(rng.permutation(np.arange(27, 31)))
    tables = {}
    for piece in window.pieces:
        swa = np.zeros(80, np.int32)
        first = pp.swa_write_page(piece)
        for c in range(3):
            if (first + c) * 64 < piece.end:
                swa[first + c] = next(swa_blocks)
        records = np.zeros(BLOCK_COLUMNS, np.int32)
        for c in range(piece.start // 256, (piece.end - 1) // 256 + 1):
            records[c] = next(record_blocks)
        tables[piece.request] = [swa, records, np.array([next(ring_blocks)], np.int32)]
    return tables


def _case(case, seed=0):
    rng = np.random.default_rng(seed)
    window = _window(case)
    tables = _tables(window, rng)
    swa_layers = [pp.SwaLayer(SWA_GROUP, 8, k) for k in range(LAYERS)]
    draft_layers = [pp.SwaLayer(SWA_GROUP, 8, LAYERS + k) for k in range(DRAFT)]
    bound = pp.pool_tables(
        window,
        tables,
        swa_layers,
        draft_layers,
        record_group=RECORD_GROUP,
        ring_group=RING_GROUP,
        block_columns=BLOCK_COLUMNS,
        ring_base=POOL.ring_base,
    )
    spec = pc.CommitSpec(
        window=window.size,
        pool=POOL,
        block_columns=BLOCK_COLUMNS,
        layers=LAYERS,
        encoder_layers=ENCODER,
        draft_layers=DRAFT,
    )
    desc = window.descriptor(ring_base=bound["ring_base"][: len(window.pieces)])
    scalars = {
        "desc": desc.reshape(-1),
        "swa_write": bound["swa_write"].reshape(-1),
        "draft_write": bound["draft_write"].reshape(-1),
        "blocks": bound["blocks"].reshape(-1),
    }
    pools = {}
    for name, (shape, dtype) in spec.pool_shapes().items():
        if dtype == jnp.int32:
            pools[name] = rng.integers(-(2**31), 2**31 - 1, shape, np.int64).astype(
                np.int32
            )
        else:
            pools[name] = rng.standard_normal(shape).astype(np.float32)
    hand = {}
    for name, (shape, dtype) in spec.handoff_shapes().items():
        # Raw bit patterns (NaN payloads included): the commit moves bits.
        bits = rng.integers(0, 2**32, shape, np.uint64).astype(np.uint32)
        if dtype == jnp.bfloat16:
            hand[name] = (bits >> 16).astype(np.uint16).view(jnp.bfloat16)
        elif dtype == jnp.int32:
            hand[name] = bits.view(np.int32)
        else:
            hand[name] = bits.view(np.float32)
    return window, spec, scalars, bound, pools, hand


def _expected(window, spec, bound, pools, hand):
    # On the host: JAX on TPU would canonicalize the NaN payloads of the
    # raw-bit SWA rows.
    with jax.default_device(jax.devices("cpu")[0]):
        return _expected_rows(window, spec, bound, pools, hand)


def _expected_rows(window, spec, bound, pools, hand):
    words = np.concatenate([pools["pool_bank0"], pools["pool_bank1"]])
    scale = np.concatenate([pools["scale_bank0"], pools["scale_bank1"]])
    touched = np.zeros(words.shape, bool)
    scale_touched = np.zeros(scale.shape, bool)
    units = jnp.asarray(words.reshape(-1, 128, 128))
    for layer in range(LAYERS + DRAFT):
        slots, rows = [], []
        for k, piece in enumerate(window.pieces):
            if layer < ENCODER:
                lo = piece.swa_first
            elif layer < LAYERS:
                lo = piece.decoder_swa_first if piece.decoder_length else piece.end
            else:
                lo = piece.draft_first
            first = pp.swa_write_page(piece)
            for p in range(lo, piece.end):
                table = (
                    bound["swa_write"][layer]
                    if layer < LAYERS
                    else bound["draft_write"][layer - LAYERS]
                )
                unit = table[k, p // 64 - first]
                slots.append(unit * 64 + p % 64)
                source = (
                    hand["win_swa"][layer]
                    if layer < LAYERS
                    else hand["draft_swa"][layer - LAYERS]
                )
                rows.append(source[k, p % 128])
                row = unit * 128 + (p % 64) // 2 * 4
                touched[row : row + 4, :] = True
        if slots:
            units = caches.write_swa(
                units, jnp.asarray(slots), jnp.asarray(np.stack(rows))
            )
    words = np.asarray(units).reshape(words.shape).copy()
    for s, ratio in enumerate(pc.RATIOS):
        per = 256 // ratio
        parts = per // 128
        f = {name: None for name in pp.FIELDS_PER_RATIO}
        for k, piece in enumerate(window.pieces):
            lo, hi = piece.records(ratio)
            shift = piece.start // ratio - window.offsets[k] // ratio
            pg, _ = piece.key_pages(ratio)
            pb = window.descriptor()[pp.FIELD[f"pb{ratio}"], k]
            for i in range(lo, hi):
                block = bound["blocks"][k, i // per]
                row = block * POOL.block_rows + POOL.records[s] + i % per
                words[row] = hand[f"win_rec{s}"][i - shift]
                touched[row] = True
                page = hand[f"win_key{s}"][pb + i // per - pg]
                part, lane = (i % per) // 128, i % 128
                scale[row] = page[33 * parts + part, lane].view(np.float32)
                scale_touched[row] = True
                key0 = block * POOL.block_rows + POOL.keys[s]
                for field in range(33):
                    words[key0 + field * parts + part, lane] = page[
                        field * parts + part, lane
                    ]
                    touched[key0 + field * parts + part, lane] = True
        del f
    for s in range(3):
        for k, piece in enumerate(window.pieces):
            for p in range(piece.ring_first, piece.end):
                record = bound["ring_base"][k] + p % 8
                row = POOL.rings[s] + record * 8
                words[row : row + 8] = hand["win_ring"][s, k, p % 8].view(np.int32)
                touched[row : row + 8] = True
    return words, scale, touched, scale_touched


@pytest.mark.parametrize("case", ["packed", "whole"])
def test_commit_writes_the_reference_rows_and_nothing_else(case):
    window, spec, scalars, bound, pools, hand = _case(case)
    call = pc.commit_kernel(spec, interpret=interpret_params())
    names = list(spec.pool_shapes())
    out = call(
        *(jnp.asarray(scalars[n]) for n in pc.SCALARS),
        *(jnp.asarray(pools[n]) for n in names),
        *(jnp.asarray(hand[n]) for n in spec.handoff_shapes()),
    )
    got = {n: np.asarray(v) for n, v in zip(names, out)}
    words, scale, touched, scale_touched = _expected(window, spec, bound, pools, hand)
    got_words = np.concatenate([got["pool_bank0"], got["pool_bank1"]])
    got_scale = np.concatenate([got["scale_bank0"], got["scale_bank1"]])
    before = np.concatenate([pools["pool_bank0"], pools["pool_bank1"]])
    # Rows the reference writes: equal; every other bit as before.
    np.testing.assert_array_equal(got_words[touched], words[touched])
    np.testing.assert_array_equal(got_words[~touched], before[~touched])
    np.testing.assert_array_equal(got_words, words)
    np.testing.assert_array_equal(got_scale.view(np.int32), scale.view(np.int32))
    assert touched.any() and scale_touched.any()
    model, model_scale, _ = prefill_commit_ref.reference_commit(
        spec,
        scalars,
        before,
        np.concatenate([pools["scale_bank0"], pools["scale_bank1"]]),
        hand,
    )
    np.testing.assert_array_equal(got_words, model)
    np.testing.assert_array_equal(got_scale.view(np.int32), model_scale.view(np.int32))


@pytest.mark.parametrize("case", ["packed", "whole"])
def test_reference_commit_matches_the_reference_writers(case):
    """The host model of the commit (``reference_commit``, the dump gate's
    expectation) writes the same pool and marks exactly the rows written."""
    window, spec, scalars, bound, pools, hand = _case(case, seed=1)
    words, scale, touched, _ = _expected(window, spec, bound, pools, hand)
    before = np.concatenate([pools["pool_bank0"], pools["pool_bank1"]])
    before_scale = np.concatenate([pools["scale_bank0"], pools["scale_bank1"]])
    got, got_scale, (written, scale_written) = prefill_commit_ref.reference_commit(
        spec, scalars, before, before_scale, hand
    )
    np.testing.assert_array_equal(got, words)
    np.testing.assert_array_equal(got_scale.view(np.int32), scale.view(np.int32))
    np.testing.assert_array_equal(written != 0, touched)
    changed = (got != before) | (got_scale != before_scale)[:, None]
    assert not (changed & (written == 0) & ~scale_written[:, None]).any()
