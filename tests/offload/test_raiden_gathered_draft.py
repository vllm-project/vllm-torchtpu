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
"""Partitioned offload with a drafter, design G (`offload/gathered_draft.py`):
one store per rank whose rows hold the owner's target page and every rank's
share of its draft page, gathered by a TP all-to-all in the staged pack and
scattered back in the unpack.

CPU only. N ranks run as threads, each driving the real worker
`get_transfer_results` / `_pack_parts` / `_run_staging` over the real XLA (or
DMA-interpret) target staging programs and the real gathered-draft programs;
the all-to-all is an in-process N-rank exchange that also refuses sends of
different shapes (on TPU those would hang)."""

import threading
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import torch

from tests.offload import test_raiden_partitioned as tp
from vllm_torchtpu.offload import gathered_draft as gd
from vllm_torchtpu.offload import raiden_staging as rs
from vllm_torchtpu.offload.raiden_connector import (
    RaidenOffloadingConnectorMetadata,
    TPURaidenOffloadingConnector,
)

ROWS = 4
# Target arrays (bpr pages) then two draft arrays ([parts * bpr, *page] views
# of owner-minor bases): an fp8 one and a bf16 one, 4096 + 768 = 4864 B of
# share, slot-padded to 5120.
NT = 3


def _geoms(bpr, parts):
    return [
        ((bpr, 16, 4, 1024), jnp.uint8),
        ((bpr, 17, 4, 128), jnp.uint8),
        ((bpr, 8, 128), jnp.float32),
        ((parts * bpr, 4, 2, 4, 128), jnp.float8_e4m3fn),
        ((parts * bpr, 3, 128), jnp.bfloat16),
    ]


def _random(geoms, seed):
    rng = np.random.default_rng(seed)
    out = []
    for s, d in geoms:
        n = int(np.prod(s)) * jnp.dtype(d).itemsize
        raw = rng.integers(0, 256, size=n, dtype=np.uint8)
        x = jnp.asarray(raw).reshape(
            s + ((jnp.dtype(d).itemsize,) if jnp.dtype(d).itemsize > 1 else ())
        )
        out.append(jax.lax.bitcast_convert_type(x, d) if d != jnp.uint8 else x)
    return out


def _bytes(x):
    return np.asarray(jax.lax.bitcast_convert_type(x, jnp.uint8)).reshape(
        x.shape[0], -1
    )


class Exchange:
    """An in-process all-to-all of N rank threads: ``recv[src] =
    send_src[me]``. Every rank must call it the same number of times with
    the same shape (a mismatch raises on every rank instead of hanging)."""

    def __init__(self, n, timeout=60):
        self.n = n
        self.barrier = threading.Barrier(n, timeout=timeout)
        self.sends = [None] * n
        self.calls = [0] * n

    def for_rank(self, r):
        def exchange(send):
            self.calls[r] += 1
            self.sends[r] = send
            self.barrier.wait()
            shapes = {tuple(s.shape) for s in self.sends}
            dtypes = {str(s.dtype) for s in self.sends}
            try:
                if len(shapes) != 1 or len(dtypes) != 1:
                    raise AssertionError(
                        f"ranks entered the all-to-all with {shapes} {dtypes}"
                    )
                return jnp.stack([self.sends[src][r] for src in range(self.n)])
            finally:
                self.barrier.wait()

        return exchange


class JaxGatherOps:
    """`gathered_draft` ops over a rank's JAX state with the real programs."""

    def __init__(self, layout, state, idx, half=0):
        self.fns = gd.make_gathered_fns(layout, half)
        self.layout, self.state, self.idx = layout, state, idx
        self.tensor = jnp.zeros(layout.shape, jnp.int8)
        self.pools = []

    def gather(self, ids, m):
        out = self.fns["gather"](
            [self.state[i] for i in self.idx], jnp.asarray(ids, jnp.int32)
        )
        assert out.shape == (self.layout.world, m, self.layout.slot_bytes)
        return out

    def place(self, recv, rows):
        self.tensor = self.fns["place"](self.tensor, recv, jnp.asarray(rows, jnp.int32))

    def take(self, rows, m):
        return self.fns["take"](self.tensor, jnp.asarray(rows, jnp.int32))

    def scatter(self, recv, ids):
        out = self.fns["scatter"](
            [self.state[i] for i in self.idx], recv, jnp.asarray(ids, jnp.int32)
        )
        for i, v in zip(self.idx, out):
            self.state[i] = v

    @staticmethod
    def from_host(nested):
        return jnp.asarray(np.asarray(nested, np.uint8).view(np.int8))

    @staticmethod
    def to_host(x):
        return np.asarray(x).view(np.uint8).tolist()


def _ranks(
    parts, bpr, dma=False, exchange=None, rows=ROWS, check=False, gathered=True, rpp=1
):
    """Per rank: (state, connector). The connector is a worker as
    `register_kv_caches` leaves it under G: target staging rows over the 3
    target arrays, gathered rows over the 2 draft arrays. `rpp` ranks per
    partition: ``parts * rpp`` ranks, rank r in partition r // rpp, each
    with its own target bytes (its head share) at the same local blocks."""
    geoms = _geoms(bpr, parts)
    ex = exchange or Exchange(parts * rpp)
    out = []
    for r in range(parts * rpp):
        state = _random(geoms, seed=100 + r)
        target = rs.StagingLayout(
            num_blocks=bpr,
            rows=rows,
            pools=tuple(tp._geom(s, d) for s, d in geoms[:NT]),
            dma=dma,
            wide_pages=dma,
        )
        conn = tp._bare_worker(r, tp._JaxRows(state, list(range(NT)), target, dma))
        conn._ranks_per_partition = rpp
        if gathered:
            lay = gd.GatherLayout(
                parts=parts,
                bpr=bpr,
                rows=rows,
                pools=tuple(tp._geom(s, d) for s, d in geoms[NT:]),
                ranks_per_part=rpp,
            )
            ops = JaxGatherOps(lay, state, list(range(NT, len(geoms))), lay.half(r))
            fn = ex.for_rank(r) if isinstance(ex, Exchange) else ex
            conn._gathered = gd.GatheredDraft(lay, r, ops, fn, check_plans=check)
        out.append((state, conn))
    return out, ex


def _run(ranks, metas):
    """Every rank's get_transfer_results on its meta, concurrently. Returns
    per rank the worker meta or the exception it raised."""
    results = [None] * len(ranks)

    def body(r):
        conn = ranks[r][1]
        conn._connector_metadata = metas[r] if isinstance(metas, list) else metas
        try:
            conn.get_transfer_results(set())
            results[r] = conn.build_connector_worker_meta()
        except BaseException as e:  # noqa: BLE001
            results[r] = e

    with (
        patch("vllm_torchtpu.offload.raiden_connector._enqueue_pool_writes"),
        patch(
            "vllm_torchtpu.offload.raiden_connector._record_fence_event",
            return_value=object(),
        ),
        patch(
            "vllm_torchtpu.offload.raiden_connector._event_is_retired",
            return_value=True,
        ),
    ):
        threads = [threading.Thread(target=body, args=(r,)) for r in range(len(ranks))]
        for t in threads:
            t.start()
        for t in threads:
            t.join(120)
    return results


def _ok(results):
    for r, res in enumerate(results):
        if isinstance(res, BaseException):
            raise res
    return results


def _save_meta(parts_by_owner, job=31):
    """`parts_by_owner[p]` = (blocks, rows): one staged part per owner."""
    packs, owners = {}, {}
    for i, (p, br) in enumerate(sorted(parts_by_owner.items())):
        packs[job * 100 + i] = br
        owners[job * 100 + i] = p
    return RaidenOffloadingConnectorMetadata(
        load_jobs={},
        store_jobs={},
        jobs_to_flush=set(),
        fence_job_ids=set(packs),
        staging_packs=packs,
        staging_partitions=owners,
    )


def _load_meta(parts_by_owner, job=32):
    """`parts_by_owner[p]` = (rows, blocks)."""
    unpacks, owners = {}, {}
    for i, (p, rb) in enumerate(sorted(parts_by_owner.items())):
        unpacks[job * 100 + i] = rb
        owners[job * 100 + i] = p
    return RaidenOffloadingConnectorMetadata(
        load_jobs={},
        store_jobs={},
        jobs_to_flush=set(),
        fence_job_ids=set(),
        staging_unpacks=unpacks,
        staging_partitions=owners,
    )


def _snap(ranks):
    return [[np.array(_bytes(x)) for x in state] for state, _ in ranks]


def _rows_of(conn):
    """The store's view of a rank's rows: (target staging rows, gathered rows)."""
    return (conn._staging.tensor, conn._gathered.ops.tensor)


def _set_rows(conn, row, values):
    conn._staging.tensor = conn._staging.tensor.at[row].set(values[0])
    conn._gathered.ops.tensor = conn._gathered.ops.tensor.at[row].set(values[1])


def _poison(ranks, moves, parts, bpr, rpp=1):
    """Every rank's draft rows of each loaded (owner, local block) and the
    owner's (every owner rank's) target pages there: some other request's
    bytes."""
    for r, (state, _) in enumerate(ranks):
        for owner, (_, dsts) in moves.items():
            for dst in dsts:
                for k in range(NT, len(state)):
                    poison = jnp.full(
                        state[k].shape[1:] + (state[k].dtype.itemsize,), 0x5A, jnp.uint8
                    )
                    if state[k].dtype.itemsize == 1:
                        poison = poison[..., 0]
                    state[k] = (
                        state[k]
                        .at[dst * parts + owner]
                        .set(jax.lax.bitcast_convert_type(poison, state[k].dtype))
                    )
                if r // rpp == owner:
                    for k in range(NT):
                        state[k] = (
                            state[k]
                            .at[dst]
                            .set(jnp.zeros(state[k].shape[1:], state[k].dtype) + 1)
                        )


def _assert_restored(sources, before, after, moves, parts, bpr, src_of=None, rpp=1):
    """`moves[p]` = (src blocks, dst blocks) of owner p (or, with `src_of`,
    owner p's dst blocks come from owner src_of[p]'s src blocks). On every
    rank q, every draft array: base_q[dst, p] holds what base_q[src, src_owner]
    held at the save, every other (block, owner) row is untouched; owner p's
    target pages at dst hold src_owner's pages at src, nothing else moves.
    With `rpp` ranks per partition, owner rank p * rpp + h's target pages
    come from src_owner's rank of the same h (node h of both stores)."""
    src_of = src_of or {p: p for p in moves}
    for q in range(parts * rpp):
        for k in range(NT, len(after[q])):
            changed = set()
            for p, (srcs, dsts) in moves.items():
                for s_, d_ in zip(srcs, dsts):
                    row_d, row_s = d_ * parts + p, s_ * parts + src_of[p]
                    assert np.array_equal(after[q][k][row_d], sources[q][k][row_s]), (
                        f"rank {q} serves stale draft rows (array {k}, owner {p}, block {d_})"
                    )
                    changed.add(row_d)
            keep = [i for i in range(parts * bpr) if i not in changed]
            assert np.array_equal(after[q][k][keep], before[q][k][keep]), (
                f"rank {q} draft rows clobbered (array {k})"
            )
        part, h = divmod(q, rpp)
        for k in range(NT):
            dsts = moves.get(part, ((), ()))
            changed = set()
            for s_, d_ in zip(*dsts):
                src_rank = src_of[part] * rpp + h
                assert np.array_equal(after[q][k][d_], sources[src_rank][k][s_]), (
                    q,
                    k,
                    d_,
                )
                changed.add(d_)
            keep = [i for i in range(bpr) if i not in changed]
            assert np.array_equal(after[q][k][keep], before[q][k][keep]), (q, k)


def _round_trip(
    parts, bpr, moves, dma=False, exchange=None, rows=ROWS, remote=None, rpp=1
):
    """Save `moves[p][0]` of each owner p into its rows 0.., copy each store's
    rows (Raiden's save + load; with `remote` = {dst owner: src owner}, the
    destination owner's rows get the source store's host rows instead), poison
    the destinations, load into `moves[p][1]` from rows `rows - n ..`. With
    `rpp` ranks per partition a store has `rpp` nodes (rank p * rpp + h is
    node h), each holding its own rows at the same row ids; a load or remote
    read copies node h's rows back into node h."""
    ranks, ex = _ranks(parts, bpr, dma, exchange, rows, rpp=rpp)
    sources = _snap(ranks)
    save = {}
    src_owners = set(remote.values()) if remote else set(moves)
    for p in src_owners:
        srcs = (
            moves[p][0]
            if not remote
            else moves[next(d for d, s in remote.items() if s == p)][0]
        )
        save[p] = (list(srcs), list(range(len(srcs))))
    wmetas = _ok(_run(ranks, _save_meta(save)))
    for w in wmetas:
        assert set(w.fenced_jobs) == set(_save_meta(save).fence_job_ids)
    host = {
        (p, h): [
            np.array(t[i])
            for t in _rows_of(ranks[p * rpp + h][1])
            for i in range(len(save[p][0]))
        ]
        for p in save
        for h in range(rpp)
    }
    _poison(ranks, moves, parts, bpr, rpp)
    before = _snap(ranks)
    load = {}
    for p, (srcs, dsts) in moves.items():
        src_p = remote[p] if remote else p
        n = len(srcs)
        dst_rows = list(range(rows - n, rows))
        for h in range(rpp):
            vals = host[(src_p, h)]
            for i, row in enumerate(dst_rows):
                _set_rows(ranks[p * rpp + h][1], row, (vals[i], vals[n + i]))
        load[p] = (dst_rows, list(dsts))
    lmeta = _load_meta(load)
    wmetas = _ok(_run(ranks, lmeta))
    for w in wmetas:
        assert w.unpacked_jobs == {pid: 1 for pid in lmeta.staging_unpacks}
    return sources, before, _snap(ranks), ex


# -- layout ------------------------------------------------------------------------------


def test_layout_slots_rows_and_chunks():
    geoms = _geoms(2, 4)
    lay = gd.GatherLayout(
        parts=4, bpr=2, rows=128, pools=tuple(tp._geom(s, d) for s, d in geoms[NT:])
    )
    assert lay.page_bytes == (4096, 768) and lay.share_bytes == 4864
    assert lay.slot_bytes == 5120 and lay.row_bytes == 4 * 5120
    assert lay.shape == (128, 4 * 5120 // 128, 128) and lay.nbytes == 128 * 4 * 5120
    assert lay.chunk == 128 and lay.sentinel == 8
    # The send buffer of a round stays under the intermediate cap.
    assert gd.chunk_pairs(16, 82_176 + 256, 128) == 128  # MiniMax N=16-ish slot
    assert gd.chunk_pairs(16, 1 << 20, 128) == 32
    assert gd.transient_bytes(4, 5120, 128) == 2 * 4 * 128 * 5120
    with pytest.raises(ValueError, match="owner-minor"):
        gd.GatherLayout(parts=4, bpr=3, rows=4, pools=(tp._geom((8, 128), jnp.uint8),))
    # MiniMax-M3.1 draft at N=8: 5 layers x 4 heads x 128 tokens x 2 x 1 B +
    # 16 B per token, split over 8 ranks.
    assert gd.slot_bytes_for(657_408 // 8) == 82_432


def test_programs_round_trip_and_drop_sentinel_rows():
    parts, bpr, m = 3, 2, 8
    geoms = _geoms(bpr, parts)[NT:]
    lay = gd.GatherLayout(
        parts=parts, bpr=bpr, rows=4, pools=tuple(tp._geom(s, d) for s, d in geoms)
    )
    fns = gd.make_gathered_fns(lay)
    pools = _random(geoms, 1)
    ids = [5, 0] + [5] * (m - 2) + [1] * m + [2, 3] + [2] * (m - 2)
    send = fns["gather"](pools, jnp.asarray(ids, jnp.int32))
    assert send.shape == (parts, m, lay.slot_bytes) and send.dtype == jnp.int8
    region = fns["place"](
        jnp.zeros(lay.shape, jnp.int8),
        send,
        jnp.asarray([3, 1] + [3] * (m - 2), jnp.int32),
    )
    back = fns["take"](region, jnp.asarray([3, 1] + [3] * (m - 2), jnp.int32))
    assert np.array_equal(np.asarray(back), np.asarray(send))
    assert not np.any(np.asarray(region)[[0, 2]])
    # Slot padding is zero.
    assert not np.any(np.asarray(send)[..., lay.share_bytes :])
    # Scatter into zeroed arrays: written rows hold the gathered bytes;
    # the sentinel source (all of source 1's entries) writes nothing.
    sids = ids[:m] + [lay.sentinel] * m + ids[2 * m :]
    out = fns["scatter"](
        [jnp.zeros_like(p) for p in pools], send, jnp.asarray(sids, jnp.int32)
    )
    for k in range(len(pools)):
        o, p_ = _bytes(out[k]), _bytes(pools[k])
        for row in (5, 0, 2, 3):
            assert np.array_equal(o[row], p_[row]), (k, row)
        assert not np.any(o[[1, 4]]), k


def test_plan_validation_is_replicated_and_refuses_what_programs_would():
    lay = gd.GatherLayout(
        parts=3, bpr=4, rows=4, pools=(tp._geom((12, 128), jnp.uint8),)
    )
    ok = gd.make_plan(lay, {2: ([1, 3], [0, 1]), 0: ([0], [2])}, pack=True)
    assert ok.blocks == ((0,), (), (1, 3)) and ok.rows == ((2,), (), (0, 1))
    for bad, match in (
        ({3: ([0], [0])}, "owner 3"),
        ({0: ([0, 1], [0])}, "2 blocks for 1 rows"),
        ({0: ([4], [0])}, "outside 0..3"),
        ({0: ([0], [4])}, "rows"),
        ({1: ([0, 1], [2, 2])}, "row twice"),
    ):
        with pytest.raises(ValueError, match=match):
            gd.make_plan(lay, bad, pack=True)
    with pytest.raises(ValueError, match="block twice"):
        gd.make_plan(lay, {1: ([2, 2], [0, 1])}, pack=False)
    assert gd.make_plan(lay, {1: ([0, 1], [2, 2])}, pack=False).rows[1] == (2, 2)


# -- host round trip: every rank's draft share, byte-exact ---------------------------------


@pytest.mark.parametrize("parts,dma", [(3, False), (3, True), (4, False)])
def test_host_load_restores_every_ranks_draft_share_byte_exact(parts, dma):
    bpr = 3
    moves = {1: ([0, 2], [1, 0])}
    sources, before, after, ex = _round_trip(parts, bpr, moves, dma=dma)
    _assert_restored(sources, before, after, moves, parts, bpr)
    # One all-to-all per pack and per unpack, on every rank.
    assert ex.calls == [2] * parts


def test_many_owners_one_step_padding_and_several_rounds():
    """Four owners in one step with 10 / 0 / 1 / 4 blocks; the round size is
    capped at 8 blocks per owner, so owner 0 takes two rounds and the others
    pad (owner 1 sends nothing). Saved and loaded at new local ids,
    byte-exact on every rank."""
    parts, bpr, rows = 4, 12, 16
    moves = {
        0: (list(range(10)), [11, 10, 9, 8, 7, 6, 5, 4, 3, 2]),
        2: ([5], [7]),
        3: ([0, 1, 2, 3], [3, 2, 1, 0]),
    }
    slot = 5120
    with patch.object(gd, "STAGING_MAX_INTERMEDIATE_BYTES", parts * 8 * slot):
        assert gd.chunk_pairs(parts, slot, rows) == 8
        sources, before, after, ex = _round_trip(parts, bpr, moves, rows=rows)
    _assert_restored(sources, before, after, moves, parts, bpr)
    assert ex.calls == [4] * parts  # two rounds per pack and per unpack


def test_no_exchange_control_serves_stale_draft():
    """Negative control: each rank keeps its own send (no all-to-all), so a
    row holds one rank's shares of several blocks, not every rank's share of
    one: the load serves wrong draft rows."""
    parts, bpr = 3, 3
    moves = {1: ([0, 2], [1, 0])}
    sources, before, after, _ = _round_trip(
        parts, bpr, moves, exchange=lambda send: send
    )
    with pytest.raises(AssertionError, match="serves stale draft rows"):
        _assert_restored(sources, before, after, moves, parts, bpr)


def test_target_only_control_serves_stale_draft():
    """Negative control: without the gathered rows (A1: the owner saves and
    loads its target rows alone) every rank's poisoned draft rows stay."""
    parts, bpr = 3, 3
    ranks, _ = _ranks(parts, bpr, gathered=False)
    sources = _snap(ranks)
    _ok(_run(ranks, _save_meta({1: ([0], [0])})))
    host = [np.array(t) for t in ranks[1][1]._staging.tensor[:1]]
    for state, _ in ranks:
        for k in range(NT, len(state)):
            state[k] = (
                state[k]
                .at[1 * parts + 1]
                .set(jnp.zeros(state[k].shape[1:], state[k].dtype))
            )
    before = _snap(ranks)
    ranks[1][1]._staging.tensor = ranks[1][1]._staging.tensor.at[3].set(host[0])
    _ok(_run(ranks, _load_meta({1: ([3], [1])})))
    with pytest.raises(AssertionError, match="rank 0 serves stale draft rows"):
        _assert_restored(sources, before, _snap(ranks), {1: ([0], [1])}, parts, bpr)


# -- cross-partition (B): a remote read into the owner's rows -----------------------------


@pytest.mark.parametrize(
    "parts,src_owner,dst_owner,dma",
    [(3, 0, 1, False), (3, 0, 1, True), (4, 3, 0, False)],
)
def test_remote_read_restores_every_ranks_share_at_the_new_owner(
    parts, src_owner, dst_owner, dma
):
    """Owner `src_owner` saves; owner `dst_owner` reads the copy with
    read_remote (both arrays of the source store's host row into its own
    rows, at its own row ids) and unpacks at its local ids: on every rank q,
    base_q[dst, dst_owner] == base_q[src, src_owner] (shares are
    position-based), and the target page lands on dst_owner."""
    bpr = 3
    moves = {dst_owner: ([1, 0], [2, 1])}
    sources, before, after, _ = _round_trip(
        parts, bpr, moves, dma=dma, remote={dst_owner: src_owner}
    )
    _assert_restored(
        sources, before, after, moves, parts, bpr, src_of={dst_owner: src_owner}
    )


def test_target_only_remote_read_serves_stale_draft():
    """Negative control: a remote read of the target array alone (the
    gathered row not copied) leaves every rank's draft rows wrong."""
    parts, bpr = 3, 3
    ranks, _ = _ranks(parts, bpr)
    sources = _snap(ranks)
    _ok(_run(ranks, _save_meta({0: ([0], [0])})))
    _poison(ranks, {1: ([0], [1])}, parts, bpr)
    before = _snap(ranks)
    tgt = ranks[1][1]
    tgt._staging.tensor = tgt._staging.tensor.at[3].set(ranks[0][1]._staging.tensor[0])
    _ok(_run(ranks, _load_meta({1: ([3], [1])})))
    with pytest.raises(AssertionError, match="rank 0 serves stale draft rows"):
        _assert_restored(
            sources, before, _snap(ranks), {1: ([0], [1])}, parts, bpr, src_of={1: 0}
        )


# -- collective safety ---------------------------------------------------------------------


def test_bad_plan_raises_on_every_rank_before_any_device_work():
    """A pack writing one row twice (or a part with no owner) raises the
    same error on every rank before the target pack and the all-to-all: no
    rank is left waiting in the collective."""
    parts, bpr = 3, 3
    for meta, match in (
        (_save_meta({2: ([0, 1], [1, 1])}), "row twice"),
        (
            RaidenOffloadingConnectorMetadata(
                load_jobs={},
                store_jobs={},
                jobs_to_flush=set(),
                fence_job_ids={7},
                staging_packs={7: ([0], [0])},
                staging_partitions={},
            ),
            "no owner",
        ),
    ):
        ranks, ex = _ranks(parts, bpr)
        staged = [np.array(c._staging.tensor) for _, c in ranks]
        results = _run(ranks, meta)
        assert all(isinstance(r, ValueError) and match in str(r) for r in results), (
            results
        )
        assert ex.calls == [0] * parts
        assert all(
            np.array_equal(np.array(c._staging.tensor), s)
            for (_, c), s in zip(ranks, staged)
        )
    # Unpack: a block written twice.
    ranks, ex = _ranks(parts, bpr)
    results = _run(ranks, _load_meta({0: ([0, 1], [2, 2])}))
    assert all(isinstance(r, ValueError) and "block twice" in str(r) for r in results)
    assert ex.calls == [0] * parts


def test_every_rank_enters_the_unpack_even_without_own_loads():
    """Under A1 a rank with no own loads acked them at once; with gathered
    rows it must join the all-to-all (it holds a share of every load) and
    acks after its scatter."""
    parts, bpr = 3, 3
    ranks, ex = _ranks(parts, bpr)
    results = _ok(_run(ranks, _load_meta({2: ([0], [1])})))
    assert ex.calls == [1] * parts
    assert all(r.unpacked_jobs == {3200: 1} for r in results)
    assert all(
        len(c._pending_unpacks) == 0 for _, c in ranks
    )  # retired at once (patched)


def test_diverged_plans_raise_on_every_rank_with_the_check():
    """TPU_RAIDEN_GATHERED_DRAFT_CHECK: rank 1 got other metadata; every rank
    sees the digests differ and raises before the data all-to-all."""
    parts, bpr = 3, 3
    ranks, ex = _ranks(parts, bpr, check=True)
    metas = [_save_meta({1: ([0], [0])}) for _ in range(parts)]
    metas[1] = _save_meta({1: ([1], [0])})
    results = _run(ranks, metas)
    assert all(isinstance(r, RuntimeError) and "differs" in str(r) for r in results), (
        results
    )
    assert ex.calls == [1] * parts  # the digest exchange only
    # Same metadata: the check passes and the save runs (2 exchanges).
    ranks, ex = _ranks(parts, bpr, check=True)
    _ok(_run(ranks, _save_meta({1: ([0], [0])})))
    assert ex.calls == [2] * parts


def test_without_gathered_rows_nothing_changes():
    """No drafter: the worker packs and unpacks exactly as A1 (no exchange)."""
    parts, bpr = 3, 3
    ranks, _ = _ranks(parts, bpr, gathered=False)
    results = _ok(_run(ranks, _load_meta({2: ([0], [1])})))
    assert all(r.unpacked_jobs == {3200: 1} for r in results)
    assert [len(c._pending_unpacks) for _, c in ranks] == [0, 0, 0]


# -- the torch ops and the connector's init ------------------------------------------------


def _torch_programs(layout):
    """`TorchGatherOps` programs on CPU torch tensors, through the real JAX
    programs (what torch_tpu's jax_op does on TPU)."""
    fns = gd.make_gathered_fns(layout)

    def j(t):
        return (
            jnp.asarray(t.numpy())
            if t.dtype != torch.bfloat16
            else jnp.asarray(t.view(torch.int16).numpy()).view(jnp.bfloat16)
        )

    def t_(x):
        x = np.asarray(x)
        return torch.from_numpy(x.copy())

    def run_gather(pools, ids):
        return t_(fns["gather"]([j(p) for p in pools], j(ids)))

    def run_place(region, recv, rows):
        region.copy_(t_(fns["place"](j(region), j(recv), j(rows))))

    def run_take(region, rows):
        return t_(fns["take"](j(region), j(rows)))

    def run_scatter(pools, recv, ids):
        for p, o in zip(pools, fns["scatter"]([j(p) for p in pools], j(recv), j(ids))):
            p.copy_(t_(o))

    return run_gather, run_place, run_take, run_scatter


def test_torch_ops_precompile_changes_no_cache_bytes():
    parts, bpr = 4, 2
    pools = [
        torch.from_numpy(
            np.random.default_rng(3).integers(0, 256, (parts * bpr, 2, 128), np.uint8)
        )
    ]
    lay = gd.GatherLayout(
        parts=parts,
        bpr=bpr,
        rows=40,
        pools=(tp._geom((parts * bpr, 2, 128), jnp.uint8),),
    )
    ops = gd.TorchGatherOps(lay, pools, torch.device("cpu"), programs=_torch_programs)
    before = pools[0].clone()
    ops.precompile()  # buckets 8, 32 and 128 (one round covers 40 rows)
    assert torch.equal(pools[0], before)
    assert tuple(ops.tensor.shape) == lay.shape
    send = ops.gather([1] * (parts * 8), 8)
    assert tuple(send.shape) == (parts, 8, lay.slot_bytes)


def test_connector_init_checks_the_tp_group_and_sizes_the_rows():
    from vllm_torchtpu.offload import gathered_draft as gmod

    parts, bpr = 4, 2
    base = torch.zeros(bpr, parts, 2, 2, 2, 4, dtype=torch.uint8)
    view = base.view(parts * bpr, 2, 2, 2, 4)
    fake = SimpleNamespace(_staging_blocks=8, _kv_rank_draft_slabs={"draft.0": base})
    fake._owner_minor_base = MethodType(
        TPURaidenOffloadingConnector._owner_minor_base, fake
    )
    seen = []
    made = []
    synced = []
    with (
        patch.object(gmod, "check_tp_group", lambda n, r, rpp=1: seen.append((n, r))),
        patch.object(
            gmod,
            "TorchGatherOps",
            lambda lay, pools, dev, bases=False, half=0: made.append((pools, bases))
            or SimpleNamespace(
                tensor=torch.zeros(lay.shape, dtype=torch.int8),
                precompile=lambda: None,
                pools=pools,
            ),
        ),
        patch("vllm_torchtpu.utils.synchronize_tensors", synced.extend),
    ):
        g = TPURaidenOffloadingConnector._init_gathered_draft(
            fake, [view], bpr, parts, 2
        )
    # The programs get the owner-minor base, never the view: a write-back
    # through the view would rebuild the storage in the view's shape.
    ((pools, bases),) = made
    assert bases is True and len(pools) == 1 and pools[0] is base
    assert any(t is base for t in synced) and not any(t is view for t in synced)
    assert seen == [(parts, 2)]
    assert g.rank == 2 and g.layout.rows == 8 and g.layout.share_bytes == 32
    assert g.layout.slot_bytes == 512 and g.layout.row_bytes == parts * 512
    assert g.exchange is gd.tp_exchange and g.check_plans is False


def test_tp_group_must_be_the_partitions_in_order():
    with (
        patch(
            "vllm.distributed.parallel_state.get_tensor_model_parallel_world_size",
            return_value=4,
        ),
        patch(
            "vllm.distributed.parallel_state.get_tensor_model_parallel_rank",
            return_value=1,
        ),
    ):
        gd.check_tp_group(4, 1)
        with pytest.raises(ValueError, match="TP group"):
            gd.check_tp_group(4, 2)
        with pytest.raises(ValueError, match="TP group"):
            gd.check_tp_group(8, 1)


# -- R ranks per partition (C2: TP = R * N, owner p = ranks R*p .. R*p+R-1) ---------------


def test_layout_with_two_ranks_per_partition():
    """N = 8 owners, R = 2 (TP 16): the full row has 16 slots, each owner
    rank holds 8 of them (the same row bytes as R = 1 at N = 8), the
    exchange spans 16 ranks, and rank q's slot of owner o sits on rank
    2o + q // 8."""
    parts, bpr, rpp = 8, 2, 2
    pools = (tp._geom((parts * bpr, 2, 128), jnp.uint8),)
    lay = gd.GatherLayout(parts=parts, bpr=bpr, rows=128, pools=pools, ranks_per_part=rpp)
    one = gd.GatherLayout(parts=parts, bpr=bpr, rows=128, pools=pools)
    assert lay.world == 16 and one.world == 8
    assert lay.row_bytes == one.row_bytes == parts * lay.slot_bytes
    assert lay.shape == one.shape and lay.sentinel == one.sentinel == parts * bpr
    assert [lay.half(r) for r in range(16)] == [0, 1] * 8
    for q in range(16):
        for o in range(parts):
            assert lay.slot_holder(q, o) == 2 * o + q // 8
            assert one.slot_holder(q % 8, o) == o
    # R = 1 keeps its signature; R = 2 is another layout.
    assert one.signature() == gd.GatherLayout(
        parts=parts, bpr=bpr, rows=128, pools=pools, ranks_per_part=1
    ).signature()
    assert lay.signature() != one.signature()
    # The send buffer spans the 16 ranks: MiniMax-M3.1's draft split over
    # 16 ranks (41,472 B slots) moves 128 blocks per owner in one round.
    slot16 = gd.slot_bytes_for(657_408 // 16)
    assert slot16 == 41_472
    big = (tp._geom((parts * bpr, slot16), jnp.uint8),)
    lay16 = gd.GatherLayout(parts=parts, bpr=bpr, rows=128, pools=big, ranks_per_part=rpp)
    assert lay16.chunk == 128
    assert gd.transient_bytes(lay16.world, slot16, 128) == 2 * 16 * 128 * slot16
    with pytest.raises(ValueError, match="ranks_per_part"):
        gd.GatherLayout(parts=parts, bpr=bpr, rows=4, pools=pools, ranks_per_part=0)
    with pytest.raises(ValueError, match="rank 16 outside"):
        gd.GatheredDraft(lay, 16, None, None)


def test_programs_place_and_take_only_their_half():
    """R = 2: `place` reads only the senders whose slots this rank holds
    (recv[half * N ..]), and `take` sends its N slots to those senders,
    zeros to the others."""
    parts, bpr, rpp, m = 3, 2, 2, 4
    geoms = _geoms(bpr, parts)[NT:]
    lay = gd.GatherLayout(
        parts=parts,
        bpr=bpr,
        rows=4,
        pools=tuple(tp._geom(s, d) for s, d in geoms),
        ranks_per_part=rpp,
    )
    pools = _random(geoms, 5)
    ids = list(range(lay.world)) * m
    for half in (0, 1):
        fns = gd.make_gathered_fns(lay, half)
        send = fns["gather"](pools, jnp.asarray(ids, jnp.int32))
        assert send.shape == (lay.world, m, lay.slot_bytes)
        rows = jnp.asarray([2, 0, 3, 1], jnp.int32)
        region = fns["place"](jnp.zeros(lay.shape, jnp.int8), send, rows)
        back = np.asarray(fns["take"](region, rows))
        mine = slice(half * parts, (half + 1) * parts)
        assert np.array_equal(back[mine], np.asarray(send)[mine])
        other = np.ones(lay.world, bool)
        other[mine] = False
        assert not np.any(back[other])
    with pytest.raises(ValueError, match="half 2"):
        gd.make_gathered_fns(lay, 2)


class _RecordOps:
    """Records the view rows each gather reads per destination."""

    def __init__(self, layout):
        self.layout, self.gathers, self.places, self.scatters = layout, [], [], []

    def gather(self, ids, m):
        self.gathers.append([ids[d * m : (d + 1) * m] for d in range(self.layout.world)])
        return ("send", m)

    def place(self, recv, rows):
        self.places.append(list(rows))

    def take(self, rows, m):
        return ("take", m)

    def scatter(self, recv, ids):
        m = len(ids) // self.layout.world
        self.scatters.append([ids[d * m : (d + 1) * m] for d in range(self.layout.world)])


def test_all_to_all_destinations_with_two_ranks_per_partition():
    """N = 8, R = 2: rank q's gather puts owner o's blocks in the buffer of
    rank 2o + q // 8 only (the other owner rank gets owner o's block 0,
    which it drops); its scatter takes owner o's blocks from that same rank
    and drops (sentinel) what the other owner rank sends."""
    parts, bpr, rpp = 8, 4, 2
    lay = gd.GatherLayout(
        parts=parts,
        bpr=bpr,
        rows=8,
        pools=(tp._geom((parts * bpr, 2, 128), jnp.uint8),),
        ranks_per_part=rpp,
    )
    blocks = {0: [1, 3], 5: [2], 7: [0, 1, 2]}
    pack = {o: (b, list(range(len(b)))) for o, b in blocks.items()}
    unpack = {o: (b, list(range(len(b)))) for o, b in blocks.items()}
    for q in range(lay.world):
        ops = _RecordOps(lay)
        g = gd.GatheredDraft(lay, q, ops, lambda send: send)
        assert g.part == q // 2 and g.half == q % 2
        assert g.save(g.plan(pack, pack=True))
        assert g.load(g.plan(unpack, pack=False))
        ((sent,),) = [ops.gathers]
        ((got,),) = [ops.scatters]
        m = len(sent[0])
        for d in range(lay.world):
            o = d // rpp
            real = d == lay.slot_holder(q, o) and o in blocks
            want = [j * parts + o for j in blocks[o]] if real else []
            if real:
                assert sent[d][: len(want)] == want, (q, d)
                assert got[d][: len(want)] == want, (q, d)
            else:
                # Junk to a rank that does not hold this slot: owner o's
                # block 0 bytes; and dropped on the way back.
                assert sent[d] == [o] * m, (q, d)
                assert got[d] == [lay.sentinel] * m, (q, d)
        # Only the owner's ranks place into their rows.
        assert len(ops.places) == (1 if q // 2 in blocks else 0)


@pytest.mark.parametrize("parts,dma", [(2, False), (2, True), (3, False)])
def test_two_ranks_per_partition_round_trip_byte_exact(parts, dma):
    """C2: N owners of 2 ranks each (world 2N). Each owner rank saves its own
    target page and its half of the gathered row at the same row ids; a
    load copies node h's rows back to node h; every rank's draft share and
    both owner ranks' target pages come back byte-exact."""
    bpr, rpp = 3, 2
    moves = {1: ([0, 2], [1, 0])}
    sources, before, after, ex = _round_trip(parts, bpr, moves, dma=dma, rpp=rpp)
    _assert_restored(sources, before, after, moves, parts, bpr, rpp=rpp)
    assert ex.calls == [2] * (parts * rpp)


def test_two_ranks_per_partition_nodes_hold_different_bytes_at_same_rows():
    """The world-2 store of an owner: node 0 (rank 2p) and node 1 (rank
    2p + 1) hold their own target bytes and their own half of the gathered
    row at the same row ids. Swapping the nodes on the load (node 0's rows
    into rank 2p + 1) serves stale bytes."""
    parts, bpr, rpp = 2, 3, 2
    ranks, ex = _ranks(parts, bpr, rpp=rpp)
    _ok(_run(ranks, _save_meta({1: ([0, 2], [0, 1])})))
    n0, n1 = (_rows_of(ranks[1 * rpp + h][1]) for h in range(rpp))
    for a, b in zip(n0, n1):
        assert not np.array_equal(np.asarray(a[:2]), np.asarray(b[:2]))
    # Node h's gathered half holds slots h*N .. of the 2N ranks: each slot is
    # that rank's own share of the block (bytes of its draft arrays).
    lay = ranks[0][1]._gathered.layout
    for h, rows in enumerate((n0[1], n1[1])):
        flat = np.asarray(rows).reshape(lay.rows, lay.parts, lay.slot_bytes)
        for k in range(lay.parts):
            q = h * parts + k
            state = ranks[q][0]
            share = np.concatenate(
                [_bytes(state[i])[0 * parts + 1] for i in range(NT, len(state))]
            )
            assert np.array_equal(
                flat[0, k, : lay.share_bytes].view(np.uint8), share
            ), (h, k)

    # Negative control: the load swaps the nodes.
    moves = {1: ([0, 2], [1, 0])}
    sources = _snap(ranks)
    host = {h: [np.array(t[i]) for t in _rows_of(ranks[2 + h][1]) for i in range(2)] for h in range(2)}
    _poison(ranks, moves, parts, bpr, rpp)
    before = _snap(ranks)
    for h in range(2):
        vals = host[1 - h]
        for i, row in enumerate([2, 3]):
            _set_rows(ranks[2 + h][1], row, (vals[i], vals[2 + i]))
    _ok(_run(ranks, _load_meta({1: ([2, 3], [1, 0])})))
    with pytest.raises(AssertionError):
        _assert_restored(sources, before, _snap(ranks), moves, parts, bpr, rpp=rpp)


def test_two_ranks_per_partition_many_owners_and_rounds():
    """N = 4, R = 2 (8 ranks), owners with 10 / 0 / 1 / 4 blocks and the
    round capped at 8 blocks: two rounds, padding, an empty owner."""
    parts, bpr, rows, rpp = 4, 12, 16, 2
    moves = {
        0: (list(range(10)), [11, 10, 9, 8, 7, 6, 5, 4, 3, 2]),
        2: ([5], [7]),
        3: ([0, 1, 2, 3], [3, 2, 1, 0]),
    }
    slot = 5120
    world = parts * rpp
    with patch.object(gd, "STAGING_MAX_INTERMEDIATE_BYTES", world * 8 * slot):
        assert gd.chunk_pairs(world, slot, rows) == 8
        sources, before, after, ex = _round_trip(parts, bpr, moves, rows=rows, rpp=rpp)
    _assert_restored(sources, before, after, moves, parts, bpr, rpp=rpp)
    assert ex.calls == [4] * world


def test_eight_owners_sixteen_ranks_round_trip():
    """The C2 shape itself: N = 8, R = 2, a 16-rank all-to-all."""
    parts, bpr, rpp = 8, 2, 2
    moves = {0: ([1], [0]), 5: ([0, 1], [1, 0]), 7: ([0], [1])}
    sources, before, after, ex = _round_trip(parts, bpr, moves, rows=4, rpp=rpp)
    _assert_restored(sources, before, after, moves, parts, bpr, rpp=rpp)
    assert ex.calls == [2] * 16


@pytest.mark.parametrize("src_owner,dst_owner", [(0, 1), (2, 0)])
def test_two_ranks_per_partition_remote_read(src_owner, dst_owner):
    """B with world-2 stores: owner dst reads owner src's copy (node h into
    node h) and unpacks at its own local ids."""
    parts, bpr, rpp = 3, 3, 2
    moves = {dst_owner: ([1, 0], [2, 1])}
    sources, before, after, _ = _round_trip(
        parts, bpr, moves, remote={dst_owner: src_owner}, rpp=rpp
    )
    _assert_restored(
        sources, before, after, moves, parts, bpr, src_of={dst_owner: src_owner}, rpp=rpp
    )


def test_two_ranks_per_partition_no_exchange_control_is_caught():
    parts, bpr, rpp = 2, 3, 2
    moves = {1: ([0, 2], [1, 0])}
    sources, before, after, _ = _round_trip(
        parts, bpr, moves, exchange=lambda send: send, rpp=rpp
    )
    with pytest.raises(AssertionError, match="serves stale draft rows"):
        _assert_restored(sources, before, after, moves, parts, bpr, rpp=rpp)


def test_two_ranks_per_partition_bad_plan_raises_before_exchange():
    parts, bpr, rpp = 2, 3, 2
    ranks, ex = _ranks(parts, bpr, rpp=rpp)
    results = _run(ranks, _save_meta({1: ([0, 1], [1, 1])}))
    assert all(isinstance(r, ValueError) and "row twice" in str(r) for r in results)
    assert ex.calls == [0] * (parts * rpp)
    # Every rank enters the unpack, even ranks of other owners.
    ranks, ex = _ranks(parts, bpr, rpp=rpp)
    results = _ok(_run(ranks, _load_meta({0: ([0], [1])})))
    assert ex.calls == [1] * (parts * rpp)
    assert all(r.unpacked_jobs == {3200: 1} for r in results)


def test_tp_group_with_two_ranks_per_partition():
    with (
        patch(
            "vllm.distributed.parallel_state.get_tensor_model_parallel_world_size",
            return_value=16,
        ),
        patch(
            "vllm.distributed.parallel_state.get_tensor_model_parallel_rank",
            return_value=5,
        ),
    ):
        gd.check_tp_group(8, 5, 2)
        with pytest.raises(ValueError, match="x 2 ranks each"):
            gd.check_tp_group(8, 4, 2)
        with pytest.raises(ValueError, match="TP group"):
            gd.check_tp_group(8, 5)
        with pytest.raises(ValueError, match="TP group"):
            gd.check_tp_group(4, 5, 2)


def test_connector_init_with_two_ranks_per_partition():
    from vllm_torchtpu.offload import gathered_draft as gmod

    parts, bpr, rpp, rank = 4, 2, 2, 5
    base = torch.zeros(bpr, parts, 2, 2, 2, 4, dtype=torch.uint8)
    view = base.view(parts * bpr, 2, 2, 2, 4)
    fake = SimpleNamespace(
        _staging_blocks=8, _kv_rank_draft_slabs={"draft.0": base}, _ranks_per_partition=rpp
    )
    fake._owner_minor_base = MethodType(
        TPURaidenOffloadingConnector._owner_minor_base, fake
    )
    seen, halves = [], []
    with (
        patch.object(gmod, "check_tp_group", lambda n, r, k=1: seen.append((n, r, k))),
        patch.object(
            gmod,
            "TorchGatherOps",
            lambda lay, pools, dev, bases=False, half=0: halves.append(half)
            or SimpleNamespace(
                tensor=torch.zeros(lay.shape, dtype=torch.int8),
                precompile=lambda: None,
                pools=pools,
            ),
        ),
        patch("vllm_torchtpu.utils.synchronize_tensors", lambda ts: None),
    ):
        g = TPURaidenOffloadingConnector._init_gathered_draft(
            fake, [view], bpr, parts, rank
        )
    assert seen == [(parts, rank, rpp)] and halves == [1]
    assert g.rank == rank and g.part == 2 and g.half == 1
    assert g.layout.world == 8 and g.layout.row_bytes == parts * 512
