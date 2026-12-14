# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Block-maximum top-k: ties, masked keys, short rows, forced and published blocks."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.deepseek_v41.index_selection.block_topk import (
    block_topk,
    default_blocks,
    is_supported,
)

K, BLOCK, PUBLISH = 512, 8, 2048
# Empty, at most k, fewer than the scanned blocks' keys (4224), and full rows.
LENGTHS = [0, 1, 7, 511, 512, 513, 4223, 4224, 4225, 5001, 8191, 20000, 49407, 49408]
CASES = [(32, 49408, d) for d in ("random", "relu", "signed_zero", "masked")]
# 1M-token contexts (ratio 2 and 1): rows stream from HBM; the widest is
# unsupported and must fall back.
CASES += [(32, 524288, "random"), (32, 1048576, "masked")]


def _scores(distribution, rows, width, rng):
    scores = rng.normal(size=(rows, width)).astype(np.float32)
    if distribution == "relu":
        scores = np.maximum(scores - 1, 0)  # Most keys tie at zero.
    elif distribution == "signed_zero":
        scores[:] = 0
        scores[:, ::3] = np.float32(-0.0)
    elif distribution == "masked":
        scores[:, (np.arange(width) // 256) % 3 == 1] = -np.inf
    return scores


@pytest.mark.parametrize("publish", [0, PUBLISH])
@pytest.mark.parametrize("rows,width,distribution", [*CASES, (2048, 8192, "random")])
def test_block_topk(rows, width, distribution, publish):
    if jax.default_backend() != "tpu":
        pytest.skip("SparseCore top-k requires TPU")
    if publish and width // BLOCK < publish:
        pytest.skip("Publication needs more blocks than it publishes")
    if not is_supported(rows, width, K, BLOCK):
        pytest.skip("Block maxima of this width do not fit SparseCore VMEM")
    rng = np.random.default_rng(23)
    scores = _scores(distribution, rows, width, rng)
    fixed = rows == 32 and width == LENGTHS[-1]
    lengths = np.resize(LENGTHS, rows) if fixed else rng.integers(0, width + 1, rows)
    lengths = lengths.astype(np.int32)
    scores[np.arange(width)[None, :] >= lengths[:, None]] = -np.inf
    result = block_topk(
        jnp.asarray(scores),
        jnp.asarray(lengths),
        k=K,
        block_size=BLOCK,
        publish=publish,
    )
    selected = np.asarray(result[0] if publish else result)
    for row, length in enumerate(lengths):
        ids, visible = selected[row][selected[row] >= 0], scores[row, :length]
        rest = visible > -np.inf
        assert np.unique(ids).size == ids.size == min(K, rest.sum())
        assert (visible[ids] > -np.inf).all()
        rest[ids] = False
        if ids.size and rest.any():
            assert visible[ids].min() >= visible[rest].max()
        if publish:
            # The highest block maxima in radix order (+0 above -0), the newest
            # visible block forced first, lowest IDs on ties, ascending.
            blocks = scores[row].reshape(-1, BLOCK)
            maxima = blocks.max(-1)
            positive_zero = ((blocks == 0) & ~np.signbit(blocks)).any(-1)
            maxima[(maxima == 0) & positive_zero] = np.float32(0.0)
            maxima[(length - 1) // BLOCK] = np.inf
            blocks = np.flatnonzero(maxima[: -(-length // BLOCK)] > -np.inf)
            values = maxima[blocks]
            order = np.lexsort((blocks, np.signbit(values), -values))[:publish]
            expected = np.full(publish, -1, np.int32)
            expected[: order.size] = np.sort(blocks[order])
            np.testing.assert_array_equal(np.asarray(result[1])[row], expected)


def _block_maxima(scores, block=BLOCK):
    """Block maxima in radix order: a block holding +0 has maximum +0."""
    blocks = scores.reshape(scores.shape[0], -1, block)
    maxima = blocks.max(-1)
    positive_zero = ((blocks == 0) & ~np.signbit(blocks)).any(-1)
    maxima[(maxima == 0) & positive_zero] = np.float32(0.0)
    return maxima


@pytest.mark.parametrize("block,maxima_block", [(BLOCK, None), (2 * BLOCK, BLOCK)])
@pytest.mark.parametrize("publish", [0, PUBLISH])
@pytest.mark.parametrize("rows,width,distribution", CASES[:5])
def test_given_maxima_match_reduced(
    rows, width, distribution, publish, block, maxima_block
):
    if jax.default_backend() != "tpu":
        pytest.skip("SparseCore top-k requires TPU")
    if not (
        is_supported(rows, width, K, block)
        and is_supported(
            rows, width, K, block, given_maxima=True, maxima_block=maxima_block
        )
    ):
        pytest.skip("Block maxima of this width do not fit SparseCore VMEM")
    rng = np.random.default_rng(29)
    scores = _scores(distribution, rows, width, rng)
    lengths = rng.integers(0, width + 1, rows).astype(np.int32)
    lengths[:5] = (0, 1, 513, width, min(width, 49155))
    if not publish:
        # The newest block must not displace one of the k real winners.
        lengths[5] = K * block + 1
        scores[5] = -np.inf
        scores[5, : K * block : block] = 1
    scores[np.arange(width)[None, :] >= lengths[:, None]] = -np.inf
    # Given maxima may be finer than the blocks; block top-k folds them.
    given_block = maxima_block or block
    maxima = _block_maxima(scores, given_block)
    # Maxima of blocks past a row's length are never read.
    starts = np.arange(maxima.shape[1]) * given_block // block * block
    maxima[starts[None, :] >= lengths[:, None]] = np.nan

    def run(**extra):
        return block_topk(
            jnp.asarray(scores),
            jnp.asarray(lengths),
            k=K,
            block_size=block,
            publish=publish,
            **extra,
        )

    reduced = run()
    given = run(maxima=jnp.asarray(maxima), maxima_block=maxima_block)
    for a, b in zip(jax.tree.leaves(reduced), jax.tree.leaves(given)):
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b))


def test_unaligned_publish_uses_fallback():
    if jax.default_backend() != "tpu":
        pytest.skip("SparseCore top-k requires TPU")
    assert not is_supported(96, 49408, K, BLOCK, publish=17)


def test_folded_publication_selects_tokens_from_fine_blocks():
    """Folded 1M selection uses the 8-key IDs and stable FP32 cutoff ties."""
    if jax.default_backend() != "tpu":
        pytest.skip("SparseCore top-k requires TPU")
    width = 1 << 20
    lengths = np.array(
        [0, 1, 513, 4224, 4225, 16385, width // 2 - 1, width // 2 + 9, width],
        np.int32,
    )
    rows = len(lengths)
    if not is_supported(rows, width, K, 16, True, BLOCK, PUBLISH):
        pytest.skip("Folded 1M publication requires enough SparseCore VMEM")
    rng = np.random.default_rng(73)
    scores = rng.integers(-4, 5, (rows, width)).astype(np.float32)
    # Spread the top blocks across both slices and both halves of each parent.
    scores[-1] = rng.normal(size=width)
    scores[-1, -BLOCK:] = -np.inf
    # At 529 visible blocks the weakest (newest) block is forced. Of the
    # other 528 blocks, the largest IDs have the winning token scores.
    scores[4] = -np.inf
    scores[4, :4224:BLOCK] = np.arange(528)
    scores[-3] = -np.inf
    scores[-2, ::3] = -0.0
    scores[np.arange(width)[None, :] >= lengths[:, None]] = -np.inf
    maxima = _block_maxima(scores)
    live = (lengths + BLOCK - 1) // BLOCK
    maxima[np.arange(width // BLOCK)[None, :] >= live[:, None]] = np.nan
    selected, published = map(
        np.asarray,
        block_topk(
            jnp.asarray(scores),
            jnp.asarray(lengths),
            k=K,
            block_size=16,
            maxima=jnp.asarray(maxima),
            maxima_block=BLOCK,
            publish=PUBLISH,
            publish_maxima=True,
        ),
    )

    def expected(values, count):
        ids = np.flatnonzero(values > -np.inf)
        ranked = np.lexsort((ids, np.signbit(values[ids]), -values[ids]))
        result = np.full(count, -1, np.int32)
        winners = ids[ranked[:count]]
        result[: len(winners)] = np.sort(winners)
        return result

    for row, blocks in enumerate(live):
        if blocks:
            maxima[row, blocks - 1] = np.inf
        np.testing.assert_array_equal(
            published[row], expected(maxima[row, :blocks], PUBLISH)
        )
        np.testing.assert_array_equal(
            selected[row], expected(scores[row, : lengths[row]], K)
        )


@pytest.mark.parametrize(
    "width,block_size,given_maxima,publish",
    [
        (49408, BLOCK, False, 0),
        (49408, BLOCK, False, PUBLISH),
        (524288, 16, True, PUBLISH),
    ],
)
def test_skip_short_rows_interleaved_with_long_rows(
    width, block_size, given_maxima, publish
):
    """Short rows (<= k) bypass score/maxima reads even interleaved with long rows."""
    if jax.default_backend() != "tpu":
        pytest.skip("SparseCore Pallas kernel requires TPU")
    rows = 64
    if not is_supported(
        rows,
        width,
        K,
        block_size,
        given_maxima=given_maxima,
        maxima_block=BLOCK if given_maxima else None,
        publish_maxima=publish if given_maxima and publish else 0,
        publish=publish,
    ):
        pytest.skip("Shape exceeds SparseCore VMEM")
    rng = np.random.default_rng(7)
    scores = rng.standard_normal((rows, width), dtype=np.float32)
    short_lens = [0, 1, 7, 8, 64, K - 1, K]
    lengths = np.array(
        [short_lens[i % len(short_lens)] if i % 2 == 0 else 2048 for i in range(rows)],
        dtype=np.int32,
    )
    for row, length in enumerate(lengths):
        scores[row, length:] = -np.inf
    maxima = _block_maxima(scores) if given_maxima else None
    # Poison short-row scores and maxima with NaN to prove they are never read.
    for row, length in enumerate(lengths):
        if length <= K:
            scores[row, :] = np.nan
            if maxima is not None:
                maxima[row, :] = np.nan

    res = block_topk(
        jnp.asarray(scores),
        jnp.asarray(lengths),
        k=K,
        block_size=block_size,
        maxima=jnp.asarray(maxima) if maxima is not None else None,
        maxima_block=BLOCK if given_maxima else None,
        publish=publish,
        publish_maxima=bool(publish) and given_maxima,
        skip_short_rows=True,
    )
    selected, published = map(np.asarray, res) if publish else (np.asarray(res), None)
    for row, length in enumerate(lengths):
        if length <= K:
            exp_sel = np.full(K, -1, np.int32)
            exp_sel[:length] = np.arange(length, dtype=np.int32)
            np.testing.assert_array_equal(selected[row], exp_sel)
            if published is not None:
                nblk = (length + BLOCK - 1) // BLOCK
                exp_pub = np.full(publish, -1, np.int32)
                exp_pub[:nblk] = np.arange(nblk, dtype=np.int32)
                np.testing.assert_array_equal(published[row], exp_pub)
        else:
            ref_vals = scores[row, :length]
            ids = np.flatnonzero(ref_vals > -np.inf)
            ranked = np.lexsort((ids, np.signbit(ref_vals[ids]), -ref_vals[ids]))
            exp_sel = np.sort(ids[ranked[:K]]).astype(np.int32)
            np.testing.assert_array_equal(selected[row], exp_sel)
            if published is not None:
                nblk = (length + BLOCK - 1) // BLOCK
                bm = _block_maxima(scores[row : row + 1])[0, :nblk]
                bm[-1] = np.inf
                bids = np.arange(nblk)
                branked = np.lexsort((bids, np.signbit(bm), -bm))
                exp_pub = np.full(publish, -1, np.int32)
                winners = np.sort(bids[branked[:publish]])
                exp_pub[: len(winners)] = winners
                np.testing.assert_array_equal(published[row], exp_pub)


@pytest.mark.parametrize("publish", [0, 512])
@pytest.mark.parametrize("skip_short_rows", [False, True])
def test_multibatch_k2048_interleaved_lengths(publish, skip_short_rows):
    """Multi-batch Stage-2 gathers and row-to-row maxima prefetch stay exact."""
    if jax.default_backend() != "tpu":
        pytest.skip("SparseCore top-k requires TPU")
    rows, width, k = 96, 131072, 2048
    if not is_supported(
        rows, width, k, BLOCK, given_maxima=True, maxima_block=BLOCK, publish=publish
    ):
        pytest.skip("Shape exceeds SparseCore VMEM")
    sc = pltpu.get_tpu_info().sparse_core
    assert sc is not None
    stride = sc.num_cores * sc.num_subcores
    # Alternate empty/short (<=k), resident-cached, and streamed rows so each
    # subcore transitions across every prefetch state pair over 3 waves.
    pattern = [0, 120000, 2048, 131071, 40960, 131072, 2057, 1]
    lengths = np.array(
        [pattern[(i % stride + i // stride) % len(pattern)] for i in range(rows)],
        dtype=np.int32,
    )
    rng = np.random.default_rng(41)
    scores = rng.standard_normal((rows, width), dtype=np.float32)
    # Put 22-bit collisions and deterministic cutoff ties on long streamed rows.
    assert lengths[1] > k and lengths[3] > k
    base = np.float32(1.5).view(np.uint32)
    scores[1] = (base + rng.integers(0, 1024, size=width, dtype=np.uint32)).view(
        np.float32
    )
    scores[3] = 0.0
    pos_ids = rng.choice(int(lengths[3]), size=k // 2, replace=False)
    scores[3, pos_ids] = rng.uniform(0.5, 2.0, size=k // 2).astype(np.float32)
    for row, length in enumerate(lengths):
        scores[row, length:] = -np.inf
    maxima = _block_maxima(scores, BLOCK)
    scores_in = scores.copy()
    maxima_in = maxima.copy()
    for row, length in enumerate(lengths):
        if skip_short_rows and length <= k:
            scores_in[row, :] = np.nan
            maxima_in[row, :] = np.nan
        else:
            scores_in[row, length:] = np.nan
            maxima_in[row, (length + BLOCK - 1) // BLOCK :] = np.nan

    res = block_topk(
        jnp.asarray(scores_in),
        jnp.asarray(lengths),
        k=k,
        block_size=BLOCK,
        publish=publish,
        maxima=jnp.asarray(maxima_in),
        maxima_block=BLOCK,
        skip_short_rows=skip_short_rows,
    )
    selected, published = map(np.asarray, res) if publish else (np.asarray(res), None)
    for row, length in enumerate(lengths):
        ref_vals = scores[row, :length]
        ids = np.flatnonzero(ref_vals > -np.inf)
        ranked = np.lexsort((ids, np.signbit(ref_vals[ids]), -ref_vals[ids]))
        exp_sel = np.full(k, -1, np.int32)
        winners = np.sort(ids[ranked[:k]])
        exp_sel[: len(winners)] = winners
        np.testing.assert_array_equal(selected[row], exp_sel)
        if published is not None:
            nblk = (length + BLOCK - 1) // BLOCK
            exp_pub = np.full(publish, -1, np.int32)
            if skip_short_rows and length <= k:
                exp_pub[:nblk] = np.arange(nblk, dtype=np.int32)
            elif nblk:
                bm = maxima[row, :nblk].copy()
                bm[-1] = np.inf
                bids = np.flatnonzero(bm > -np.inf)
                branked = np.lexsort((bids, np.signbit(bm[bids]), -bm[bids]))
                pwinners = np.sort(bids[branked[:publish]])
                exp_pub[: len(pwinners)] = pwinners
            np.testing.assert_array_equal(published[row], exp_pub)


def test_default_blocks_reserves_extra_block():
    """default_blocks always reserves +1 block for forced or unmasked tails."""
    assert default_blocks(512, 16) == 528
    assert default_blocks(2048, 16) == 2064


@pytest.mark.parametrize(
    "rows,width,distribution",
    [
        (32, 49408, "random"),
        (32, 49408, "relu"),
        (32, 49408, "signed_zero"),
        (32, 49408, "masked"),
        (32, 49408, "unmasked_tail"),
        (32, 524288, "random"),
    ],
)
def test_block_topk_unpublished_matches_exact_top_k(rows, width, distribution):
    if jax.default_backend() != "tpu":
        pytest.skip("SparseCore top-k requires TPU")
    if not is_supported(rows, width, K, BLOCK):
        pytest.skip("Block maxima of this width do not fit SparseCore VMEM")
    rng = np.random.default_rng(37)
    base_dist = "random" if distribution == "unmasked_tail" else distribution
    scores = _scores(base_dist, rows, width, rng)
    lengths = (
        np.resize(LENGTHS, rows)
        if width == LENGTHS[-1]
        else rng.integers(0, width + 1, rows)
    ).astype(np.int32)
    if distribution == "unmasked_tail":
        lengths[5] = K * BLOCK + 1
        scores[5] = -np.inf
        scores[5, : K * BLOCK : BLOCK] = 1.0
    tail_fill = np.float32(1e6) if distribution == "unmasked_tail" else -np.inf
    scores[np.arange(width)[None, :] >= lengths[:, None]] = tail_fill
    selected = np.asarray(
        block_topk(
            jnp.asarray(scores),
            jnp.asarray(lengths),
            k=K,
            block_size=BLOCK,
            publish=0,
        )
    )
    for row, length in enumerate(lengths):
        positions = np.flatnonzero(scores[row, :length] > -np.inf)
        values = scores[row, positions]
        order = np.lexsort((positions, np.signbit(values), -values))[:K]
        expected = np.full(K, -1, np.int32)
        expected[: order.size] = np.sort(positions[order])
        np.testing.assert_array_equal(selected[row], expected)


def test_folded_publish_equal_to_k_1m():
    """Folded block_topk supports 1M contexts where publish == k == 2048."""
    if jax.default_backend() != "tpu":
        pytest.skip("SparseCore top-k requires TPU")
    rows, width, k, publish, coarse = 32, 1 << 20, 2048, 2048, 2 * BLOCK
    if not is_supported(
        rows,
        width,
        k,
        coarse,
        given_maxima=True,
        maxima_block=BLOCK,
        publish_maxima=publish,
        publish=publish,
    ):
        pytest.skip("1M folded block_topk exceeds SparseCore VMEM")
    rng = np.random.default_rng(53)
    scores = rng.standard_normal((rows, width), dtype=np.float32)
    pattern = [0, 1, 2048, 2049, 16384, 98304, 524288, width - 1]
    lengths = np.array([pattern[i % len(pattern)] for i in range(rows)], dtype=np.int32)
    for row, length in enumerate(lengths):
        scores[row, length:] = -np.inf
    maxima = _block_maxima(scores, BLOCK)
    selected, published = map(
        np.asarray,
        block_topk(
            jnp.asarray(scores),
            jnp.asarray(lengths),
            k=k,
            block_size=coarse,
            maxima=jnp.asarray(maxima),
            maxima_block=BLOCK,
            publish=publish,
            publish_maxima=True,
        ),
    )
    for row in range(len(pattern)):
        length = int(lengths[row])
        ref_vals = scores[row, :length]
        ids = np.flatnonzero(ref_vals > -np.inf)
        ranked = np.lexsort((ids, np.signbit(ref_vals[ids]), -ref_vals[ids]))[:k]
        exp_sel = np.full(k, -1, np.int32)
        exp_sel[: ranked.size] = np.sort(ids[ranked])
        np.testing.assert_array_equal(selected[row], exp_sel)

        exp_pub = np.full(publish, -1, np.int32)
        if length > 0:
            nblk = (length + BLOCK - 1) // BLOCK
            bm = maxima[row, :nblk].copy()
            bm[-1] = np.inf
            bids = np.flatnonzero(bm > -np.inf)
            branked = np.lexsort((bids, np.signbit(bm[bids]), -bm[bids]))[:publish]
            exp_pub[: branked.size] = np.sort(bids[branked])
        np.testing.assert_array_equal(published[row], exp_pub)
