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
"""TPU_SC_TOPK_ROW_SCHEDULE is bitwise identical to the default SparseCore
top-k: same indices in the same order, same keys.

The schedule only changes which subcore takes which row, and with both bodies
(TPU_SC_TOPK_ONE_SUBCORE_CAPACITY) which body: the longest rows go to the
split body and the rest to the P = 1 body. The schedule itself is built on the
TensorCore before any kernel runs, so its contract (every row in exactly one
slot of one body, with its own length) is checked on CPU.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.deepseek_v4 import sparsecore_topk as sc_topk

K = 2048
N = 131072  # one DCP8 rank's width at --max-model-len 1M
CAPACITY = 2 * sc_topk.MAX_SLICE_WORDS
LANES = sc_topk.LANES


def _parts(buf, words, bodies):
    """{body p: (lengths, rows)} of a schedule buffer, padding cut."""
    out, off = {}, 0
    for p in bodies:
        n = words[p]
        out[p] = (buf[off : off + n - LANES], buf[off + n : off + 2 * n - LANES])
        off += 2 * n
    return out


def _schedule(lengths, b, p, capacity):
    groups = 32 // p
    padded_b = -(-b // groups) * groups
    rows = -(-b // 32) * 32 if capacity else padded_b
    full = np.zeros(rows, np.int32)
    full[:b] = lengths
    buf, words = sc_topk._row_schedule(jnp.asarray(full), b, p, padded_b, capacity)
    bodies = ([1] if p == 1 or capacity else []) + ([p] if p > 1 else [])
    return _parts(np.asarray(buf), words, bodies), padded_b, rows


@pytest.mark.parametrize("seed", range(40))
def test_every_row_lands_in_one_slot_with_its_length(seed):
    rng = np.random.default_rng(seed)
    capacity = int(rng.choice([0, CAPACITY]))
    p = 2 if capacity else int(rng.choice([1, 2]))
    b = int(rng.integers(17, 257))
    lengths = rng.integers(0, N + 1, b) * (rng.random(b) < 0.9)
    if seed % 2:
        lengths = np.minimum(lengths, CAPACITY + 8)
    parts, padded_b, rows = _schedule(lengths, b, p, capacity)
    seen = {}
    for body, (lens, slot_rows) in parts.items():
        assert len(lens) == (rows if body == 1 else padded_b)
        for ln, row in zip(lens, slot_rows):
            if row >= b:
                assert ln == 0
                continue
            assert row not in seen
            seen[row] = body
            assert ln == lengths[row]
    assert sorted(seen) == list(range(b))
    if capacity:
        assert all(seen[r] == p for r in range(b) if lengths[r] > capacity)


def test_long_rows_go_to_the_split_body_in_whole_waves():
    contexts = [37, 55, 59, 63, 65, 83, 88, 88, 99, 104, 121, 121, 131, 143, 147]
    contexts += [185, 197, 214, 373, 514, 577, 718]  # thousands of tokens
    lengths = np.repeat(np.asarray(contexts) * 1000 // 8, 4)
    lengths = np.pad(lengths, (0, 96 - lengths.size))  # padded decode rows
    parts, _, _ = _schedule(lengths, 96, 2, CAPACITY)
    split_lens, _ = parts[2]
    # One wave of the 16 longest rows (the four longest requests), alternating
    # the two cores; the P = 1 body takes everything else.
    longest = np.sort(lengths)[::-1][:16]
    assert sorted(split_lens[:16]) == sorted(longest)
    assert split_lens[0] == split_lens[8] == lengths.max()
    assert not split_lens[16:].any()
    p1_lens, _ = parts[1]
    assert p1_lens.max() == np.sort(lengths)[::-1][16]


def test_one_subcore_load_is_balanced():
    rng = np.random.default_rng(7)
    lengths = np.repeat(rng.integers(2000, 60000, 24), 4)
    parts, _, _ = _schedule(lengths, 96, 1, 0)
    lens, _ = parts[1]
    by_index = np.asarray(lengths).reshape(-1, 32).sum(axis=0).max()
    scheduled = np.asarray(lens).reshape(-1, 32).sum(axis=0).max()
    assert scheduled < by_index
    assert scheduled <= 1.1 * max(lengths.sum() / 32, lengths.max())


def _require_sparsecore():
    try:
        if pltpu.get_tpu_info().sparse_core is not None:
            return
    except Exception:  # noqa: S110
        pass
    pytest.skip("needs SparseCore")


def _same(a, b) -> str | None:
    """None if the outputs are bit-identical, else where they first differ."""
    for i, (x, y) in enumerate(zip(a, b)):
        x, y = np.asarray(x), np.asarray(y)
        d = np.argwhere(x != y)
        if d.size:
            r, c = d[0]
            return (
                f"output {i}: {len(set(d[:, 0]))} rows differ, "
                f"first [{r},{c}] {x[r, c]} != {y[r, c]}"
            )
    return None


def _case(b, longest, seed, n=N):
    """Ragged rows (the decode shape: 4 rows per request) with ties, empty rows
    and a fence of 1e30 after each row's end that would win if a row were read
    past its length."""
    rng = np.random.default_rng(seed)
    lens = np.repeat(rng.integers(0, longest + 1, size=-(-b // 4)), 4)[:b]
    lens = lens.astype(np.int32)
    lens[:6] = [0, 1, K - 1, K, K + 1, longest]
    s = np.full((b, n), -np.inf, np.float32)
    for r, ln in enumerate(lens):
        s[r, :ln] = np.round(np.abs(rng.standard_normal(ln)) * 8) / 8
        s[r, ln : ln + 64] = 1e30
    return jnp.asarray(s), jnp.asarray(lens)


@pytest.mark.tpu_test
@pytest.mark.parametrize("b", [48, 80, 96, 256])
@pytest.mark.parametrize("longest", [CAPACITY // 4, CAPACITY, CAPACITY + 1, N])
def test_row_schedule_is_bitwise_with_both_bodies(b, longest):
    _require_sparsecore()
    scores, lens = _case(b, longest, seed=b + longest)
    kw = dict(return_scores=True, one_subcore_capacity=CAPACITY)
    want = sc_topk.sparsecore_topk(scores, K, lens, row_schedule=False, **kw)
    got = sc_topk.sparsecore_topk(scores, K, lens, row_schedule=True, **kw)
    assert _same(got, want) is None, _same(got, want)


@pytest.mark.tpu_test
@pytest.mark.parametrize("b,n", [(96, 10240), (80, N)], ids=["p1-only", "split-only"])
def test_row_schedule_is_bitwise_with_one_body(b, n):
    _require_sparsecore()
    scores, lens = _case(b, n, seed=b, n=n)
    kw = dict(return_scores=True, one_subcore_capacity=0)
    want = sc_topk.sparsecore_topk(scores, K, lens, row_schedule=False, **kw)
    got = sc_topk.sparsecore_topk(scores, K, lens, row_schedule=True, **kw)
    assert _same(got, want) is None, _same(got, want)


@pytest.mark.tpu_test
def test_kernel_name_shows_the_schedule():
    _require_sparsecore()
    scores = jnp.zeros((96, N), jnp.float32)
    lens = jnp.full((96,), 4096, jnp.int32)

    def text(row_schedule):
        return (
            jax.jit(
                lambda s, ln: sc_topk.sparsecore_topk(
                    s, K, ln, one_subcore_capacity=CAPACITY, row_schedule=row_schedule
                )
            )
            .lower(scores, lens)
            .as_text()
        )

    assert f"sc_topk_direct_b96_n{N}_k{K}_p2_rs_p1upto{CAPACITY}" in text(True)
    assert "_rs" not in text(False)
