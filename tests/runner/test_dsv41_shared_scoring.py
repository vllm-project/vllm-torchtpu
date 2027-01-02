# SPDX-License-Identifier: Apache-2.0
"""The plan every prefill rank computes for shared index scoring."""

import numpy as np
import pytest

from vllm_torchtpu.kernels.deepseek_v41.index_selection import shared
from vllm_torchtpu.runner import dsv41_shared_scoring as scoring

MASKS = 1, 4, 2


def _batch(rng):
    """A rank's (computed, scheduled) requests, the heaviest last; some ranks are
    idle, some batches are short."""
    rows = rng.choice([0, 130, 1300, 2044], p=[0.1, 0.1, 0.1, 0.7])
    cuts = np.sort(rng.integers(0, rows + 1, rng.integers(0, 4)))
    counts = [int(n) for n in np.diff([0, *cuts, rows]) if n]
    batch = [(int(10 ** rng.uniform(3, 6)), n) for n in counts]
    if (best := scoring.heaviest(batch)) is not None:
        batch[best], batch[-1] = batch[-1], batch[best]
    return batch


def _keys(batch):
    positions = [np.arange(computed, computed + n) for computed, n in batch]
    keys = (np.concatenate([np.zeros(0, int), *positions]) + 1) // shared.KEY_TOKENS
    return np.pad(keys, (0, shared.ROWS - len(keys)))


def test_plan_scores_every_chunk_once_and_every_give_has_its_take():
    rng = np.random.default_rng(0)
    moving = 0
    for _ in range(300):
        batches = [_batch(rng) for _ in range(scoring.RANKS)]
        words = scoring.plan([scoring.facts(b, True) for b in batches], MASKS)
        if not words.any():
            continue
        moving += 1
        assert (words[:, shared.MOVES] == 1).all()
        scored = [[] for _ in batches]  # per rank, key-rows of what it scores
        for rank, (own, batch) in enumerate(zip(words, batches)):
            keys = _keys(batch).reshape(shared.CHUNKS, shared.CHUNK)
            gives, takes = own[shared.GIVE :][:3], own[shared.TAKE :][:3]
            back = own[shared.BACK :][: shared.CHUNKS]
            moved = []
            for lane, mask in enumerate(MASKS):
                peer = words[rank ^ mask]
                assert gives[lane] == peer[shared.TAKE + lane] <= shared.GUESTS
                for guest in range(gives[lane]):
                    chunk = own[shared.FIRST + lane] + guest
                    moved.append(chunk)
                    assert back[chunk] == lane * shared.GUESTS + guest
                    assert peer[shared.KEY_PAGES] == own[shared.KEY_PAGES]
                    scored[rank ^ mask].append(keys[chunk].sum())
            assert np.flatnonzero(back >= 0).tolist() == moved
            assert (takes > 0).sum() <= (0 if moved else 1)
            scored[rank] += [
                keys[c].sum() for c in range(shared.CHUNKS) if c not in moved
            ]
            if moved:  # one request's rows, whose keys are on the pages that travel
                owner = np.repeat(np.arange(len(batch)), [n for _, n in batch])
                owner = np.pad(owner, (0, shared.ROWS - len(owner)), mode="edge")
                rows = owner.reshape(keys.shape)[moved]
                assert (rows == own[shared.ROW]).all()
                assert keys[moved].max() <= own[shared.KEY_PAGES] * 128
                assert own[shared.KEY_PAGES] <= shared.PAGES
            order = own[shared.ORDER :][: shared.CHUNKS].tolist()
            assert sorted(order) == list(range(shared.CHUNKS))
            # The consumer takes row chunk c once two more chunks are selected.
            assert all(order.index(c) <= c + 2 for c in order)
        before = max(_keys(batch).sum() for batch in batches)
        assert max(map(sum, scored)) < before
    assert moving > 100


@pytest.mark.parametrize("veto", ["off", "full"])
def test_one_rank_keeps_every_rank_from_moving(veto):
    batches = [[(600_000, 2044)], *[[(20_000, 2044)]] * 7]
    every = [scoring.facts(batch, True) for batch in batches]
    assert scoring.plan(every, MASKS).any()
    rows = shared.ROWS if veto == "full" else 2044
    every[5] = scoring.facts([(20_000, rows)], veto != "off")
    assert not scoring.plan(every, MASKS).any()


def test_facts_of_the_heaviest_request():
    # 300 rows, then 900 to key 250,450, then 100 rows; no padding in chunk 4.
    batch = [(10, 300), (500_000, 900), (9, 100)]
    assert scoring.heaviest(batch) == 1
    own = scoring.facts(batch, True)
    assert own[:5] == [0, 2, 4, 1, -(-((500_000 + 1024 - 300) // 2) // 128)]
    assert sum(own[5:]) == _keys(batch).sum()
    # Beyond the landing pages, or too short to pay, nothing moves.
    assert scoring.heaviest([(800_000, 900), (9, 100)]) is None
