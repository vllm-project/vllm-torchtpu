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
"""q38 W0: a program step whose ex.fin flags every live row non-finite is
refused under its own class, "all rows non-finite" (Flash Ruling 204 L945;
runner/w0_check.py ``all_rows_nonfinite``, ``StepWatch.drain``;
runner/w0_step.py ``W0._drain``).

The warm-up layouts come from the spec-decode warmup batch
(tests/runner/test_warmup_block_ids.py): the shared-run layout, where every
KV cache group of request j holds the same ids from ``1 + j * max(nblks)``,
and the layout ``_warmup_spec_batch`` lays. ex.fin is modelled from the
layout, since the numerics do not run on CPU: the rows of a request any of
whose block ids another (request, group) run also holds are flagged
non-finite, as all 132 live rows were on a TPU run with the shared-run
layout. The meta words are the ones that leg read with every row non-finite
(rank 0: 40, 1280, 1; ranks 1-7: 0, 0, 0), and DB1 c1's on finite rows."""

import re
from collections import Counter
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from vllm.utils.math_utils import cdiv

from vllm_torchtpu.runner import w0_check, w0_step
from vllm_torchtpu.runner.tpu_runner import TPUModelRunner
from vllm_torchtpu.runner.w0_check import Schedule

_BLOCK_SIZES = (64, 64, 64, 16, 16, 16, 1024)
_MAMBA_NBLKS = 4
_MAMBA_GROUPS = 3


class _Spec:
    def __init__(self, block_size: int, mamba: bool):
        self.block_size = block_size
        self.mamba = mamba

    def max_num_blocks_per_req(self, vllm_config, max_pos: int) -> int:
        return _MAMBA_NBLKS if self.mamba else cdiv(max_pos, self.block_size)


def _runner(num_blocks: int = 100_000):
    groups = [
        SimpleNamespace(kv_cache_spec=_Spec(bs, i < _MAMBA_GROUPS))
        for i, bs in enumerate(_BLOCK_SIZES)
    ]
    seen = []

    def execute_model(so):
        seen.append(so)
        return None

    runner = SimpleNamespace(
        speculative_config=SimpleNamespace(num_speculative_tokens=3),
        scheduler_config=SimpleNamespace(max_num_seqs=40),
        kv_cache_config=SimpleNamespace(num_blocks=num_blocks, kv_cache_groups=groups),
        max_model_len=8192,
        vllm_config=None,
        _shard_topk=0,
        max_num_tokens=512,
        max_num_reqs=40,
        execute_model=execute_model,
        sample_tokens=lambda _: None,
        take_draft_token_ids=lambda: None,
        _warmup_spec_decode_cleanup=lambda ids: None,
    )
    return runner, seen


def _new_blocks(seen) -> dict[str, tuple]:
    return {r.req_id: r.block_ids for so in seen for r in so.scheduled_new_reqs}


K = 3
W = K + 1
RANKS = 8
# The program's row bucket: 64 requests of W rows.
ROWS = 64 * W
REQS = 33
# a TPU run, warm-up step 1, every live row non-finite.
META_NONFINITE = [[40, 1280, 1]] + [[0, 0, 0]] * (RANKS - 1)
# DB1 c1 (cmp-w0timeout), key 87d7d0dd on finite rows.
META_FINITE = [
    [62, 1072, 1],
    [62, 1072, 1],
    [62, 1104, 1],
    [63, 1104, 1],
    [63, 1104, 1],
    [62, 1120, 1],
    [64, 1120, 1],
    [63, 1088, 1],
]


def _shared_layout(n: int = REQS) -> list[tuple]:
    """The warmup batch's block ids with every group of request j on the same
    run from ``1 + j * max(nblks)``."""
    runner, _ = _runner()
    max_pos = 16 + K * 4
    nblks = [
        g.kv_cache_spec.max_num_blocks_per_req(None, max_pos)
        for g in runner.kv_cache_config.kv_cache_groups
    ]
    nblk = max(nblks)
    return [
        tuple(list(range(1 + j * nblk, 1 + j * nblk + m)) for m in nblks)
        for j in range(n)
    ]


def _batch_layout() -> tuple[list[str], list[tuple]]:
    """The request ids and block ids ``_warmup_spec_batch`` gives a 33-request
    batch."""
    runner, seen = _runner()
    TPUModelRunner._warmup_spec_batch(runner, REQS, 16, short=True)
    blocks = {rid: b for rid, b in _new_blocks(seen).items() if "_mix" not in rid}
    assert len(blocks) == REQS
    return list(blocks), list(blocks.values())


def _overlapping(requests) -> list[int]:
    """The requests any of whose block ids another (request, group) run holds."""
    held = Counter(b for runs in requests for run in runs for b in run)
    return [
        j
        for j, runs in enumerate(requests)
        if any(held[b] > 1 for run in runs for b in run)
    ]


def _fin(requests) -> np.ndarray:
    """ex.fin ([ROWS, 128]) for the layout: lane 1 the live mask, lane 0 set on
    the rows of each request whose blocks overlap another run's."""
    fin = np.zeros((ROWS, 128), np.int32)
    fin[: len(requests) * W, 1] = 1
    for j in _overlapping(requests):
        fin[j * W : (j + 1) * W, 0] = 1
    return fin


def _meta(words) -> np.ndarray:
    meta = np.zeros((8, 128), np.int32)
    meta[0, :3] = words
    return meta


def _drain_ranks(monkeypatch, fin, metas, req_ids, *, fin_live=True, strict=0, step=1):
    """Each rank's W0 drains one warm-up program step; returns the W0s and the
    lines each rank logged."""
    logged = []

    def log(fmt, *a):
        logged.append(fmt % a)

    for level in ("info", "warning", "error"):
        monkeypatch.setattr(w0_step.logger, level, log, raising=False)
    out, lines = [], []
    for rank in range(RANKS):
        w = object.__new__(w0_step.W0)
        w.watch = w0_check.StepWatch(
            fin_live=w0_check.FinLive() if fin_live else None, name_rows=rank == 0
        )
        w.tp = SimpleNamespace(rank_in_group=rank, world_size=RANKS)
        w.refusals = {}
        w.schedule = Schedule(strict=strict)
        w.strict_error = None
        # Every rank reads the same ex.fin, so its own reading stands for the
        # max over the TP group.
        w._any_rank = lambda seen: seen
        meta = torch.from_numpy(_meta(metas[rank]))
        w.watch.push(step, "warmup", req_ids, W, meta, torch.from_numpy(fin))
        logged.clear()
        w._drain()
        lines.append(list(logged))
        out.append(w)
    return out, lines


def _tags(lines) -> list[str]:
    """The watch lines' tags (META, ROWFINITE, ...), in the order logged."""
    tag = re.compile(r"q38 W0 ([A-Z][A-Z -]*?) \w+ step \d+: ")
    return [m.group(1) for m in map(tag.match, lines) if m]


def _flags(live, total, flagged, pads=()):
    v = np.zeros((total, 128), np.int32)
    v[:live, 1] = 1
    v[list(flagged), 0] = 1
    v[list(pads), 0] = 1
    return v


@pytest.mark.parametrize(
    "v, live, want",
    [
        (_flags(8, 16, range(8)), 8, True),
        (_flags(8, 16, ()), 8, False),
        (_flags(8, 16, range(7)), 8, False),
        (_flags(8, 16, range(1, 8)), 8, False),
        # A pad row set is not a live write of the flags.
        (_flags(8, 16, range(8), pads=(12,)), 8, False),
        (_flags(8, 16, ()), 0, False),
        # Every row live.
        (_flags(16, 16, range(16)), 16, True),
        # Flat flags and a count.
        (np.array([1, 1, 1, 0]), 3, True),
        (np.array([1, 0, 1, 0]), 3, False),
        (np.array([8]), 8, True),
        (np.array([7]), 8, False),
        (np.zeros((4, 128), np.int32), 8, False),
    ],
)
def test_all_rows_nonfinite_reads_flags_and_counts(v, live, want):
    assert w0_check.all_rows_nonfinite(v, live) is want


def test_shared_run_layout_is_refused_as_all_rows_nonfinite_on_every_rank(
    monkeypatch,
):
    """The warm-up layout with every group of a request on the same block ids
    flags all 132 live rows: every rank refuses under "all rows non-finite"
    with the count and the step, read ahead of the counters' liveness, which
    still logs META NOT LIVE on ranks 1-7 (L711 as it is)."""
    shared = _shared_layout()
    assert _overlapping(shared) == list(range(REQS))
    req_ids = tuple(f"__spec_warmup_b33_{j}__" for j in range(REQS))
    w0s, lines = _drain_ranks(monkeypatch, _fin(shared), META_NONFINITE, req_ids)
    why = (
        "all rows non-finite at warmup step 1: ex.fin flags all 132 live rows "
        "non-finite"
    )
    for rank, (w, got) in enumerate(zip(w0s, lines)):
        assert w.refusals == {"all_rows_nonfinite": 1}, rank
        assert w.watch.disarmed == why and w.watch.nonfinite_steps == 1
        if rank:
            assert _tags(got) == ["META", "ALL ROWS NON-FINITE", "META NOT LIVE"]
            assert w.watch.meta_dead_steps == 1
        else:
            assert _tags(got) == ["META", "ALL ROWS NON-FINITE", "ROWFINITE"]
            assert any("132 live rows selected out" in ln for ln in got)
        assert any(
            "ALL ROWS NON-FINITE warmup step 1: ex.fin flags all 132 live rows "
            "non-finite"
            in ln
            and ln.endswith(f"(rank {rank})")
            for ln in got
        )
        (refused,) = [ln for ln in got if ln.startswith("q38 W0 REFUSED")]
        assert refused.startswith(
            f"q38 W0 REFUSED (all_rows_nonfinite, rank {rank}): {why}; W0 disarmed"
        )


def test_strict_raises_with_the_class_count_and_step(monkeypatch):
    shared = _shared_layout()
    req_ids = tuple(f"r{j}" for j in range(REQS))
    with pytest.raises(
        RuntimeError,
        match=r"strict, refusal all_rows_nonfinite: all rows non-finite at warmup "
        r"step 1: ex\.fin flags all 132 live rows non-finite",
    ):
        _drain_ranks(monkeypatch, _fin(shared), META_NONFINITE, req_ids, strict=1)


def test_warmup_batch_layout_is_finite_and_gives_no_class(monkeypatch):
    """The layout ``_warmup_spec_batch`` lays holds each id once: no row is
    flagged, meta reads live on every rank, and nothing is refused."""
    req_ids, blocks = _batch_layout()
    assert _overlapping(blocks) == []
    w0s, lines = _drain_ranks(monkeypatch, _fin(blocks), META_FINITE, tuple(req_ids))
    for w, got in zip(w0s, lines):
        assert _tags(got) == ["META"] and len(got) == 1
        assert w.watch.seen is None and w.watch.seen_class is None
        assert w.watch.nonfinite_steps == 0
        assert w.refusals == {} and w.watch.disarmed is None


def test_some_rows_nonfinite_take_the_rowfinite_path(monkeypatch):
    """Requests 5 and 6 on the same blocks flag their 8 rows, not all 132:
    rank 0 names them in ROWFINITE, no rank sees the class, nothing refuses."""
    req_ids, blocks = _batch_layout()
    blocks[6] = blocks[5]
    assert _overlapping(blocks) == [5, 6]
    w0s, lines = _drain_ranks(monkeypatch, _fin(blocks), META_FINITE, tuple(req_ids))
    for rank, (w, got) in enumerate(zip(w0s, lines)):
        assert w.watch.seen is None and w.watch.nonfinite_steps == 0
        assert w.refusals == {} and w.watch.disarmed is None
        if rank == 0:
            assert _tags(got) == ["META", "ROWFINITE"]
            (row,) = [ln for ln in got if "ROWFINITE" in ln]
            assert "8 live rows selected out" in row
            assert req_ids[5] in row and req_ids[6] in row
        else:
            assert _tags(got) == ["META"]


def test_every_rank_reads_ex_fin_without_a_liveness_form(monkeypatch):
    """With no FinLive form in the sidecar every rank still pushes and reads
    ex.fin and refuses under the class (ranks 1-7 name no rows)."""
    shared = _shared_layout()
    req_ids = tuple(f"r{j}" for j in range(REQS))
    w0s, lines = _drain_ranks(
        monkeypatch, _fin(shared), META_NONFINITE, req_ids, fin_live=False
    )
    assert all(w.refusals == {"all_rows_nonfinite": 1} for w in w0s)
    assert all(w.watch.fin_steps == 0 for w in w0s)
    w = object.__new__(w0_step.W0)
    w.other_roles = ["meta", "rowfinite"]
    w.program_steps = 0
    w.k = K
    pushed = []
    w.watch = SimpleNamespace(push=lambda *a: pushed.append(a), fin_live=None)
    d = w0_step.Pending("E", None, 1, "warmup", [10], ("r0",))
    for rank in range(RANKS):
        w.tp = SimpleNamespace(rank_in_group=rank, world_size=RANKS)
        w._watch_push(d, ("m", "s", "x", "sel", "META", "FIN"))
        assert w.watch.name_rows is (rank == 0)
    assert [(a[4], a[5]) for a in pushed] == [("META", "FIN")] * RANKS


def test_a_cause_read_first_keeps_its_class():
    """An ex.fin write that is not live is FIN NOT LIVE, not the class; a
    timed-out poll on the same step stays the named cause."""
    req_ids = tuple(f"r{j}" for j in range(4))
    live = 4 * W
    every = np.ones((ROWS, 128), np.int32)  # lane 0 set on the pad rows too
    watch = w0_check.StepWatch(fin_live=w0_check.FinLive())
    watch.push(2, "serving", req_ids, W, _meta([0, 0, 0]), every)
    got = watch.drain(lambda t: t)
    assert watch.nonfinite_steps == 0 and watch.seen_class == "watch"
    assert watch.seen.startswith("meta not live")
    assert any(ln.startswith("FIN NOT LIVE") for ln in got)
    fin = _flags(live, ROWS, range(live))
    watch = w0_check.StepWatch(fin_live=w0_check.FinLive(), timeout_lane=4)
    meta = _meta([0, 0, 0])
    meta[0, 4] = 2
    watch.push(3, "serving", req_ids, W, meta, fin)
    got = watch.drain(lambda t: t)
    assert [ln.split(" serving step")[0] for ln in got] == [
        "META",
        "TIMEOUT",
        "ALL ROWS NON-FINITE",
        "META NOT LIVE",
        "ROWFINITE",
    ]
    assert watch.seen.startswith("timed-out polls at serving step 3")
    assert watch.seen_class == "watch" and watch.nonfinite_steps == 1
