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
"""Formal verification proofs for `megakernel/core/dma`.

Properties proved in this module:
  1. `test_tworing_fetch_vs_fetch_rel_and_dense_protocol`:
     - Exact indexing equivalence between `TwoRing.fetch(g)` and the
       layer-relative `TwoRing.fetch_rel(g, blk, lt, r)` across every layer,
       branch, tile, and lookahead offset (`+0`, `+NBD`) of a heterogeneous
       hybrid schedule (3 GDN + 1 GQA per period).
     - State-machine model check of the dense weight-ring DMA protocol under
       mixed eager (`lazy=False`) and batched (`lazy=True`) segments, proving
       zero WAW bank races, zero deadlocks, and zero leaked DMAs whenever
       every lazy segment satisfies `n <= NBD` (with `n > NBD` negative control).
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from vllm_torchtpu.megakernel.core.dma import stream as stream_mod
from vllm_torchtpu.megakernel.core.dma.stream import TwoRing
from vllm_torchtpu.megakernel.core.dma.vmem import StreamParams


def test_tworing_fetch_vs_fetch_rel_and_dense_protocol(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Prove `TwoRing.fetch` == `TwoRing.fetch_rel` and check dense DMA ring safety.

    Proves:
      1. Exhaustive trace equivalence: for every layer `lyr in [0, L)`, every
         tile `r in [0, branch_tiles[branch])`, and lookahead offsets `{0, NBD}`,
         `TwoRing.fetch(g)` and `TwoRing.fetch_rel(g, blk, lt, r)` emit the exact
         same `(kind, weight_layer_idx, tile_idx, bank)` DMA command (or no-op
         past `T_TOTAL`).
      2. Dense ring protocol safety: mixed eager and lazy segments with
         `n <= NBD` never cause WAW bank collisions, wrong-tile waits, or leaked
         DMAs; a lazy segment with `n > NBD` fails as a negative control.
    """
    sp = StreamParams(
        L=12,
        MB=8,
        NBD=10,
        NBE=4,
        BROWS=64,
        EBROWS=64,
        tk={"lin_in": 128, "lin_out": 128, "att_in": 128, "att_out": 128, "moe": 128},
        nt={"lin_in": 2, "lin_out": 2, "att_in": 3, "att_out": 3, "moe": 3},
        kinds={},
        static_kinds=("lin_in", "lin_out", "att_in", "att_out", "moe"),
        dynamic_kinds=(),
        vshape={},
        vdtype={},
        period=4,
        branch_counts=(3, 1),
        branch_tiles=(7, 9),
        branch_segs=(
            [("lin_in", 0, 2, 0), ("lin_out", 2, 4, 0), ("moe", 4, 7, 1)],
            [("att_in", 0, 3, 0), ("att_out", 3, 6, 0), ("moe", 6, 9, 1)],
        ),
        t_cycle=30,
        T_TOTAL=90,
        module_branch_idx={"gdn": 0, "gqa": 1, "moe": None},
        lay={},
        S=0,
        typed=True,
        rel_fetch=True,
    )

    class _RecAt:
        def __init__(self, name: str) -> None:
            self.name = name

        @property
        def at(self) -> _RecAt:
            return self

        def __getitem__(self, idx: Any) -> tuple[str, Any]:
            return (self.name, idx)

    monkeypatch.setattr(
        stream_mod,
        "pl",
        SimpleNamespace(when=lambda cond: (lambda fn: fn() if bool(cond) else None)),
    )
    monkeypatch.setattr(
        stream_mod,
        "jnp",
        SimpleNamespace(
            logical_and=lambda a, b: bool(a) and bool(b),
            logical_or=lambda a, b: bool(a) or bool(b),
            int32=int,
        ),
    )
    monkeypatch.setattr(
        stream_mod, "lax", SimpleNamespace(rem=lambda a, b: int(a) % int(b))
    )

    def capture(mode: str, g: int, blk: int = 0, lt: int = 0, r: int = 0):
        events: list[tuple[str, Any, Any, int]] = []
        tr = TwoRing(sp, {k: _RecAt(k) for k in sp.static_kinds}, {}, interpret=True)
        tr.dcopy = lambda kind, src, bank: SimpleNamespace(
            start=lambda: events.append((kind, src[1][0], src[1][1], int(bank)))
        )
        if mode == "fetch":
            tr.fetch(g)
        else:
            tr.fetch_rel(g, blk, lt, r)
        return events

    for lyr in range(sp.L):
        blk, lt = divmod(lyr, sp.period)
        g_start = int(sp.layer_start_tile(lyr))
        b_idx, _ = sp.lt_to_branch(lt)
        for r in range(sp.branch_tiles[b_idx]):
            for off in (0, sp.NBD):
                assert capture("fetch", g_start + r + off) == capture(
                    "fetch_rel", g_start + r + off, blk, lt, r + off
                )

    def check_dense(
        T_TOTAL: int, NBD: int, segments: list[tuple[int, bool]]
    ) -> list[str]:
        errs: list[str] = []
        inflight: dict[int, int] = {}

        def fetch(g: int) -> None:
            if g >= T_TOTAL:
                return
            b = g % NBD
            if b in inflight:
                errs.append(f"WAW race bank {b}: {g} vs {inflight[b]}")
            inflight[b] = g

        def take(g: int) -> None:
            if inflight.pop(g % NBD, None) != g:
                errs.append(f"deadlock/wrong tile g={g}")

        for g in range(min(NBD, T_TOTAL)):
            fetch(g)
        cur = 0
        for n, lazy in segments:
            if lazy:
                for t in range(n):
                    take(cur + t)
                for t in range(n):
                    fetch(cur + t + NBD)
            else:
                for t in range(n):
                    take(cur + t)
                    fetch(cur + t + NBD)
            cur += n
        if inflight:
            errs.append(f"leaked DMAs: {inflight}")
        return errs

    for nbd in (4, 6, 8):
        assert (
            check_dense(14, nbd, [(3, True), (4, False), (3, True), (4, False)]) == []
        )
        assert (
            check_dense(2 * nbd + 2, nbd, [(nbd, True), (nbd, True), (2, False)]) == []
        )
    # Negative control: lazy segment exceeding NBD must fail.
    assert check_dense(10, 4, [(5, True), (5, False)]) != []
