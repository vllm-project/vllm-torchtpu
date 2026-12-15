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
# pyrefly: ignore-errors

# Provenance: copied from src/vllm_torchtpu/kernels/qwen4_exp/topk_stats.py at
# 5e8bbc8ff07b16beb8b08920ebe5a5a29a294d65.
#   Owned by models/qwen4_exp from this copy on.
"""Debug-only QSA top-k statistics from a host callback (`VLLM_TPU_QSA_TOPK_STATS`).

Per selection: the mean run length of each row's selected compressed groups
(consecutive group ids form one run), and for requests with exactly four rows
(MTP K=3 verify) the overlap of adjacent rows and the union size relative to the
sum of the rows' selections (what fetching a request's union once would save).
"""

import jax
import numpy as np

from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

_acc = {
    "calls": 0,
    "rows": 0,
    "runs": 0,
    "picks": 0,
    "pairs": 0,
    "shared": 0,
    "union": 0,
    "sum4": 0,
}


def _record(blocks, lengths, starts, every):
    blocks, lengths, starts = (
        np.asarray(blocks),
        np.asarray(lengths),
        np.asarray(starts),
    )
    a = _acc
    a["calls"] += 1
    sets = []
    for row, length in zip(blocks, lengths):
        g = np.unique(row[row >= 0]) if length > 0 else np.empty(0, row.dtype)
        sets.append(g)
        if len(g):
            a["rows"] += 1
            a["picks"] += len(g)
            a["runs"] += 1 + int(np.count_nonzero(np.diff(g) != 1))
    for r in range(len(starts) - 1):
        lo, hi = int(starts[r]), int(starts[r + 1])
        if (
            hi - lo != 4
            or hi > len(sets)
            or not all(len(sets[i]) for i in range(lo, hi))
        ):
            continue
        for i in range(lo, hi - 1):
            a["pairs"] += len(sets[i])
            a["shared"] += len(np.intersect1d(sets[i], sets[i + 1]))
        a["union"] += len(np.unique(np.concatenate(sets[lo:hi])))
        a["sum4"] += sum(len(sets[i]) for i in range(lo, hi))
    if a["calls"] % every == 0 and a["rows"]:
        logger.info(
            "qsa topk stats calls=%d rows=%d mean_run=%.2f "
            "adj_overlap=%.3f union_over_sum=%.3f",
            a["calls"],
            a["rows"],
            a["picks"] / max(a["runs"], 1),
            a["shared"] / max(a["pairs"], 1),
            a["union"] / max(a["sum4"], 1),
        )


def record(blocks, lengths, starts, every: int) -> None:
    jax.debug.callback(
        lambda b, ln, s: _record(b, ln, s, every), blocks, lengths, starts
    )
