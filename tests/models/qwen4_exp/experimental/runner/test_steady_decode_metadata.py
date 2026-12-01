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
"""VLLM_TPU_STEADY_DECODE_METADATA bookkeeping (runner/steady_decode_metadata.py).

Ported from the served reference's tests/runner/test_steady_decode_metadata.py
(the device-free unit tests); mamba geometries carry the branch's fourth
(prefill checkpoint) field.
"""

import random
from types import SimpleNamespace

import numpy as np

from vllm_torchtpu.models.qwen4_exp.experimental.runner import (
    steady_decode_metadata as steady_md,
)


def test_key_rejects_non_steady_chunks():
    ids = ("a", "b")
    four = np.array([4, 4], dtype=np.int32)
    drafts = np.array([3, 3], dtype=np.int32)
    kw = dict(
        start_index=0,
        batch_num_reqs=2,
        use_max_model_len=True,
        target_num_reqs=8,
        padded_num_reqs=8,
        rpa_num_decode_reqs=0,
        num_windowed_reqs=2,
    )
    base = steady_md.steady_decode_key(ids, four, drafts, **kw)
    assert base is not None
    assert base == steady_md.steady_decode_key(ids, four.copy(), drafts.copy(), **kw)
    # Prefill piece: more tokens than drafts + 1.
    assert (
        steady_md.steady_decode_key(ids, np.array([4, 9], np.int32), drafts, **kw)
        is None
    )
    # Second chunk / partial chunk.
    assert (
        steady_md.steady_decode_key(ids, four, drafts, **{**kw, "start_index": 1})
        is None
    )
    assert (
        steady_md.steady_decode_key(ids, four, drafts, **{**kw, "batch_num_reqs": 3})
        is None
    )
    # Reorder, different counts and different buckets change the key.
    assert steady_md.steady_decode_key(("b", "a"), four, drafts, **kw) != base
    fewer = np.array([2, 2], dtype=np.int32)
    assert steady_md.steady_decode_key(ids, fewer + 1, fewer, **kw) != base
    assert (
        steady_md.steady_decode_key(ids, four, drafts, **{**kw, "padded_num_reqs": 16})
        != base
    )
    # Plain decode without speculative decoding.
    ones = np.ones(2, dtype=np.int32)
    assert steady_md.steady_decode_key(ids, ones, None, **kw) is not None
    assert steady_md.steady_decode_key(ids, ones + 1, None, **kw) is None


def test_scheduler_output_is_quiet():
    quiet = SimpleNamespace(
        scheduled_new_reqs=[],
        finished_req_ids=set(),
        scheduled_cached_reqs=SimpleNamespace(resumed_req_ids=set()),
    )
    assert steady_md.scheduler_output_is_quiet(quiet)
    for field, value in (
        ("scheduled_new_reqs", [object()]),
        ("finished_req_ids", {"x"}),
        ("preempted_req_ids", {"x"}),
        ("scheduled_cached_reqs", SimpleNamespace(resumed_req_ids={"x"})),
        (
            "scheduled_cached_reqs",
            SimpleNamespace(resumed_from_preemption=[False, True]),
        ),
    ):
        noisy = SimpleNamespace(**{**vars(quiet), field: value})
        assert not steady_md.scheduler_output_is_quiet(noisy), field


def test_mamba_offsets_stable_matches_brute_force():
    """The endpoint check equals checking every device seq_lens value the two
    bounds allow."""
    rng = random.Random(0)
    for _ in range(2000):
        n = rng.randrange(1, 4)
        margin = rng.randrange(0, 5)
        geom = tuple(
            (0, rng.choice([4, 8, 64]), rng.choice([4, 16, 64]), None)
            for _ in range(rng.randrange(1, 3))
        )
        tail = bytes(rng.randrange(2))
        prev_hi = np.array([rng.randrange(0, 200) for _ in range(n)], dtype=np.int64)
        hi = prev_hi + np.array([rng.randrange(0, 6) for _ in range(n)])
        prev = (prev_hi - margin, prev_hi, tail)
        cur = (hi - margin, hi, tail if rng.random() < 0.95 else b"z")
        expect = cur[2] == tail
        for i in range(n):
            values = range(
                int(min(prev[0][i], cur[0][i])), int(max(prev_hi[i], hi[i])) + 1
            )
            for _, t, bs, _ in geom:
                seen = {(v > 0, min(max((v - 1) // bs, 0), t - 1)) for v in values}
                expect = expect and len(seen) == 1 and min(values) > 0
        assert steady_md.mamba_offsets_stable(prev, cur, geom) == expect


def test_walk_seq_bounds():
    seq = np.array([10, 20, 0, 0, 7], dtype=np.int32)
    lo, hi, tail = steady_md.walk_seq_bounds(seq, 2, 4, margin=4)
    assert lo.tolist() == [6, 16] and hi.tolist() == [10, 20]
    assert tail == np.array([0, 0], dtype=np.int32).tobytes()
