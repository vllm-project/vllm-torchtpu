# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The prefill compressor over a packed window on 8 ranks vs its whole-window
reference (records, transported key rows, window key pages, ring entries)."""

import dataclasses

import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.megakernel.deepseek_v41 import prefill_plan as plan
from vllm_torchtpu.megakernel.deepseek_v41.kernels import compressor as cp
from vllm_torchtpu.megakernel.deepseek_v41.kernels import prefill_compressor as pc

from .helpers import interpret_params, rank_mesh
from .references import prefill_compressor as prefill_compressor_ref

pytestmark = pytest.mark.cpu_test

RANKS = 8
BLOCK_COLUMNS = 48
BLOCK_ROWS = 256  # pool rows per block
POOL_BLOCKS = 128
RING_OFFSET = POOL_BLOCKS * BLOCK_ROWS
BANK_ROWS = (64 * BLOCK_ROWS, (POOL_BLOCKS - 64 + 5) * BLOCK_ROWS)  # the ring in bank 1


# The phase runs layer ``(first + i) % layers`` of the stacked weights: the
# real weights sit at layer 1 of 2, reached as (3 + 0) % 2 in one iteration.
CTL = np.array([1, 3], np.int32)


def _stacked(w):
    w = jnp.asarray(w)
    return jnp.stack([jnp.zeros_like(w), w])


def _assert_equal(got, want, msg):
    """Equal up to a few elements: XLA's transcendentals (exp, rsqrt) may
    round a last bit apart between the kernel's row tiles and the reference's
    whole-window arrays (TPU: Mosaic vs XLA; CPU: the host's vector loops,
    which depend on its ISA), moving an FP8 byte now and then. A misplaced
    record, key row or page lane differs in whole rows. The bit gate is the
    stock comparison on TPU."""
    differ = int((np.asarray(got) != np.asarray(want)).sum())
    assert differ <= max(2, got.size // 4096), f"{msg}: {differ} of {got.size} differ"


def _banks(pool):
    """The pool's banks (``BANK_ROWS``)."""
    first = BANK_ROWS[0]
    return [jnp.asarray(pool[:first]), jnp.asarray(pool[first:])]


def _window(size, specs):
    """``specs``: (offset, start, length, replay_start) per piece."""
    pieces, offsets = [], []
    for i, (offset, start, length, replay) in enumerate(specs):
        n = start + length + 1 + 300
        pieces.append(plan.Piece(i, start, start + length, n, n, replay))
        offsets.append(offset)
    return plan.Window(size, tuple(pieces), tuple(offsets), 0, tuple(0 for _ in pieces))


# Pieces: an odd start (ring partner) on rank 0 spanning a stripe edge, an even
# start, a prefix-hit replay piece (no records for its first 128 rows), and a
# piece starting at a stripe edge at an odd position.
WINDOWS = {
    "mixed512": (
        512,
        [(0, 37, 150, 0), (160, 1000, 100, 0), (272, 384, 176, 384), (448, 555, 60, 0)],
    ),
    "one1024": (1024, [(0, 8191, 1024, 0)]),
}


def _inputs(spec, window, rng):
    hidden, width, w_rows = spec.hidden, spec.width, spec.window
    # Two nonzeros (powers of two) per column of both products: the CPU's dot
    # then sums them exactly in any order, so the kernel's row tiles and the
    # reference's whole-window dot agree bit for bit whatever the host's dot
    # blocking (on TPU the stock comparison checks the real products).
    weight = np.zeros((hidden, width), np.float32)
    for j in range(width):
        for row in (j % hidden, (j + hidden // 2 + 1) % hidden):
            weight[row, j] = rng.choice([-1.0, 1.0]) * 2.0 ** int(rng.integers(-5, -1))
    weight = np.asarray(jnp.asarray(weight, jnp.bfloat16))
    norms = cp.pack_norms(rng.uniform(0.5, 1.5, 512), rng.uniform(0.5, 1.5, 128))
    wk_t = np.zeros((128, 512), np.float32)
    for j in range(128):
        wk_t[j, j] = rng.choice([-1.0, 1.0]) * 2.0 ** int(rng.integers(-4, 0))
        wk_t[j, j + 256] = rng.choice([-1.0, 1.0]) * 2.0 ** int(rng.integers(-4, 0))
    wk = cp.pack_wk(wk_t)
    x = np.asarray(jnp.asarray(rng.standard_normal((w_rows, hidden)), jnp.bfloat16))
    angles = rng.uniform(0, 6.3, (w_rows, 32)).astype(np.float32)
    rope = np.concatenate((np.cos(angles), np.sin(angles)), 1).astype(np.float32)
    # The pool as two banks of BLOCK_ROWS-row blocks (key page and record
    # scales at each block's start), the ring records in blocks past them.
    blocks = np.zeros((plan.SLOTS, BLOCK_COLUMNS), np.int32)
    for k in range(len(window.pieces)):
        blocks[k] = rng.permutation(np.arange(1, POOL_BLOCKS))[:BLOCK_COLUMNS]
    ring_states = rng.standard_normal((8 * (plan.SLOTS + 1), width)).astype(np.float32)
    ring_base = (np.arange(plan.SLOTS, dtype=np.int32) + 1) * 8
    key_pool = rng.integers(-(2**31), 2**31 - 1, (sum(BANK_ROWS), 128)).astype(np.int32)
    ring = cp.ring_records(ring_states).view(np.int32)
    key_pool[RING_OFFSET : RING_OFFSET + ring.shape[0]] = ring
    scale_pool = rng.uniform(1e-4, 1.0, sum(BANK_ROWS)).astype(np.float32)
    return (
        weight,
        norms,
        wk,
        x,
        rope,
        key_pool,
        scale_pool,
        blocks,
        ring_states,
        ring_base,
    )


@pytest.mark.parametrize(
    ("ratio", "publication"),
    [(2, False), (1, False), (1, True)],
    ids=["ratio2", "ratio1", "layer20-publication"],
)
@pytest.mark.parametrize("case", sorted(WINDOWS))
def test_matches_window_reference(ratio, publication, case):
    """Layer 20's publication: the input rows are collapsed and normalized
    from the residual (copy-major [W, 4 * hidden]) and the layer-19 pre-mix,
    checked against ``reference_publication`` feeding the plain reference."""
    size, pieces = WINDOWS[case]
    window = _window(size, pieces)
    spec = pc.PrefillCompressorSpec(
        window=size,
        ratio=ratio,
        fields=plan.FIELDS,
        hidden=256,
        key_stride=BLOCK_ROWS,
        rec_stride=BLOCK_ROWS,
        ring_offset=RING_OFFSET,
        block_columns=BLOCK_COLUMNS,
        bank_rows=BANK_ROWS,
        publication=publication,
    )
    rng = np.random.default_rng(ratio * 100 + size)
    weight, norms, wk, x, rope, key_pool, scale_pool, blocks, states, ring_base = (
        _inputs(spec, window, rng)
    )
    if publication:
        scale = np.exp(rng.uniform(-1, 2, (size, 4, 1)))
        resid = rng.standard_normal((size, 4, spec.hidden)) * scale
        resid = np.asarray(jnp.asarray(resid.reshape(size, -1), jnp.bfloat16))
        pre_mix = rng.uniform(0.05, 1.0, (size, 4)).astype(np.float32)
        norm_weight = np.asarray(
            jnp.asarray(rng.uniform(0.3, 2.0, spec.hidden), jnp.bfloat16)
        )
        x = prefill_compressor_ref.reference_publication(
            resid, pre_mix, norm_weight, spec.eps
        )
        x = np.asarray(x)
    desc = window.descriptor(ring_base=ring_base[: len(window.pieces)])
    want = prefill_compressor_ref.reference_window(
        dataclasses.replace(spec, publication=False),
        window,
        x,
        rope,
        weight,
        norms,
        wk,
        key_pool,
        scale_pool,
        blocks,
        states if ratio == 2 else None,
        ring_base if ratio == 2 else None,
    )
    call = pc.prefill_compressor_call(rank_mesh(), spec, interpret=interpret_params())
    args = [
        jnp.asarray(CTL),
        jnp.asarray(desc.reshape(-1)),
        jnp.asarray(blocks.reshape(-1)),
        jnp.asarray(resid if publication else x),
        jnp.asarray(rope),
        _stacked(weight),
        _stacked(norms),
        _stacked(wk),
        *_banks(key_pool),
        *_banks(scale_pool),
    ]
    if publication:
        args += [jnp.asarray(pre_mix), _stacked(norm_weight[None])]
    got = call(*args)
    names = list(spec.out_shapes())
    got = dict(zip(names, (np.asarray(g) for g in got)))
    for rank in range(RANKS):
        rec = got["win_rec"].reshape(RANKS, spec.slots, 128)[rank]
        _assert_equal(rec, want["win_rec"], f"win_rec rank {rank}")
        scale = got["win_rec_scale"].reshape(RANKS, spec.slots // 128, 128)[rank]
        _assert_equal(scale, want["win_rec_scale"], f"win_rec_scale rank {rank}")
        xp = got["xp_key"].reshape(RANKS, spec.slots + 2 * pc.PAD, 128)[rank]
        xp = xp[pc.PAD : pc.PAD + spec.slots]
        _assert_equal(
            xp[:, : pc.SCALE_ROW + 1],
            want["xp_key"][:, : pc.SCALE_ROW + 1],
            f"xp_key rank {rank}",
        )
        pages = got["win_key"].reshape(RANKS, spec.key_pages, spec.key_rows, 128)[rank]
        used = sum(int(v) for v in desc[plan.FIELD[f"pn{ratio}"]])
        _assert_equal(pages[:used], want["win_key"][:used], f"win_key rank {rank}")
        if ratio == 2:
            ring = got["win_ring"].reshape(RANKS, *want["win_ring"].shape)[rank]
            for k, piece in enumerate(window.pieces):
                for p in range(piece.ring_first, piece.end):
                    np.testing.assert_array_equal(
                        ring[k, p % 8],
                        want["win_ring"][k, p % 8],
                        err_msg=f"ring rank {rank} piece {k} position {p}",
                    )
