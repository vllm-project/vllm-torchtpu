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
"""Offload round trip of a request's target and DSpark draft KV under
partitioned offload with gathered draft rows on the owner-minor bases (G on
bases, `TorchGatherOps(bases=True)`).

CPU only. Eight ranks run as threads through the real worker `_pack_parts` /
`_run_staging`. The draft arrays are torch owner-minor bases ``[bpr, parts,
*page]``, driven by the real `gathered_draft._device_programs(bases=True)`
(its base <-> view reshapes and copy-back), with torch_tpu's ``jax_op`` and
``torch.compile`` replaced by a CPU shim that runs the same JAX function."""

import threading

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import torch

from tests.offload import test_raiden_gathered_draft as g
from tests.offload import test_raiden_partitioned as tp
from vllm_torchtpu.offload import gathered_draft as gd
from vllm_torchtpu.offload import raiden_staging as rs

PARTS, BPR, ROWS = 8, 3, 4
_DTYPES = {
    torch.uint8: jnp.uint8,
    torch.int8: jnp.int8,
    torch.int32: jnp.int32,
    torch.float32: jnp.float32,
    torch.bfloat16: jnp.bfloat16,
    torch.float8_e4m3fn: jnp.float8_e4m3fn,
}
_TORCH = {jnp.dtype(v): k for k, v in _DTYPES.items()}


def _j(x):
    """torch (any dtype) -> jax, bit for bit."""
    if not isinstance(x, torch.Tensor):
        return x
    n = x.element_size()
    raw = jnp.asarray(x.contiguous().reshape(-1).view(torch.uint8).numpy())
    dt = _DTYPES[x.dtype]
    if n == 1:
        return jax.lax.bitcast_convert_type(raw.reshape(x.shape), dt)
    return jax.lax.bitcast_convert_type(raw.reshape(*x.shape, n), dt)


def _t(x):
    """jax -> torch, bit for bit."""
    raw = np.asarray(jax.lax.bitcast_convert_type(x, jnp.uint8)).reshape(-1)
    return torch.from_numpy(raw.copy()).view(_TORCH[x.dtype]).reshape(x.shape)


def _back(out):
    if isinstance(out, list):
        return [_t(o) for o in out]
    if isinstance(out, tuple):
        return tuple(_back(o) for o in out)
    return _t(out)


def _fake_jax_op(name, fn, donate_argnums=()):
    def op(*args):
        jargs = [
            [_j(a) for a in arg] if isinstance(arg, (list, tuple)) else _j(arg)
            for arg in args
        ]
        return _back(fn(*jargs))

    return op


@pytest.fixture
def cpu_device_programs(monkeypatch):
    from torch_tpu._internal import pallas

    names = []

    def jax_op(name, fn, donate_argnums=()):
        names.append(name)
        return _fake_jax_op(name, fn, donate_argnums)

    monkeypatch.setattr(pallas, "jax_op", jax_op)
    monkeypatch.setattr(torch, "compile", lambda **kw: (lambda f: f))
    gd._device_programs.cache_clear()
    yield names
    gd._device_programs.cache_clear()


class _TorchExchange(g.Exchange):
    """`g.Exchange` over torch sends (what `tp_exchange` moves on TPU)."""

    def for_rank(self, r):
        def exchange(send):
            self.calls[r] += 1
            self.sends[r] = send
            self.barrier.wait()
            try:
                shapes = {tuple(s.shape) for s in self.sends}
                assert len(shapes) == 1, f"ranks entered the all-to-all with {shapes}"
                return torch.stack([self.sends[src][r] for src in range(self.n)])
            finally:
                self.barrier.wait()

        return exchange


def _ranks(rpp=1):
    """Per rank: (target state, draft bases, connector), as `register_kv_caches`
    leaves a worker under G on bases. `rpp` ranks per partition: PARTS * rpp
    ranks, rank r in partition r // rpp."""
    geoms = g._geoms(BPR, PARTS)
    ex = _TorchExchange(PARTS * rpp)
    out = []
    for r in range(PARTS * rpp):
        state = g._random(geoms, seed=700 + r)
        target = rs.StagingLayout(
            num_blocks=BPR,
            rows=ROWS,
            pools=tuple(tp._geom(s, d) for s, d in geoms[: g.NT]),
        )
        conn = tp._bare_worker(r, tp._JaxRows(state, list(range(g.NT)), target, False))
        conn._ranks_per_partition = rpp
        lay = gd.GatherLayout(
            parts=PARTS,
            bpr=BPR,
            rows=ROWS,
            pools=tuple(tp._geom(s, d) for s, d in geoms[g.NT :]),
            ranks_per_part=rpp,
        )
        # The model's draft view row j * PARTS + p is base[j, p].
        bases = [
            _t(state[k]).reshape(BPR, PARTS, *state[k].shape[1:])
            for k in range(g.NT, len(geoms))
        ]
        ops = gd.TorchGatherOps(
            lay, bases, torch.device("cpu"), bases=True, half=lay.half(r)
        )
        conn._gathered = gd.GatheredDraft(lay, r, ops, ex.for_rank(r))
        out.append((state, bases, conn))
    return out, ex


def _target_bytes(ranks):
    return [[np.array(g._bytes(x)) for x in st[: g.NT]] for st, _, _ in ranks]


def _draft_bytes(ranks):
    return [
        [b.clone().reshape(-1).view(torch.uint8).numpy().copy() for b in bases]
        for _, bases, _ in ranks
    ]


def _clobber(ranks, moves, rpp=1):
    """Every rank's draft share of each stored (owner, block) and the owner's
    target pages there: some other request's bytes."""
    for r, (state, bases, _) in enumerate(ranks):
        for owner, blocks in moves.items():
            for j in blocks:
                for b in bases:
                    b.view(torch.uint8)[j, owner] = 0x5A
                if r // rpp == owner:
                    for k in range(g.NT):
                        state[k] = state[k].at[j].set(
                            jnp.zeros(state[k].shape[1:], state[k].dtype) + 1
                        )


def _round_trip(moves, load_owner=None, rpp=1):
    """Store `moves[p]` (owner-local blocks of owner p) into rows 0.., then
    check that the store left every rank's draft untouched. Copy each owner's
    rows (Raiden's save and load), clobber the blocks, and load them back from
    rows ROWS - n... `load_owner` (negative control) maps an owner to the
    owner its load is metadata-tagged with."""
    ranks, ex = _ranks(rpp)
    t0, d0 = _target_bytes(ranks), _draft_bytes(ranks)
    save = {p: (list(b), list(range(len(b)))) for p, b in moves.items()}
    g._ok(g._run([(st, c) for st, _, c in ranks], g._save_meta(save)))
    stored = (_target_bytes(ranks), _draft_bytes(ranks))
    # Store p's host rows: node h is rank p * rpp + h, its own rows.
    host = {
        (p, h): (
            [np.array(ranks[p * rpp + h][2]._staging.tensor[i]) for i in range(len(b))],
            [ranks[p * rpp + h][2]._gathered.ops.tensor[i].clone() for i in range(len(b))],
        )
        for p, b in moves.items()
        for h in range(rpp)
    }
    _clobber(ranks, moves, rpp)
    load = {}
    for p, blocks in moves.items():
        n = len(blocks)
        dst_rows = list(range(ROWS - n, ROWS))
        for h in range(rpp):
            conn = ranks[p * rpp + h][2]
            for i, row in enumerate(dst_rows):
                conn._staging.tensor = conn._staging.tensor.at[row].set(
                    host[(p, h)][0][i]
                )
                conn._gathered.ops.tensor[row] = host[(p, h)][1][i]
        load[(load_owner or {}).get(p, p)] = (dst_rows, list(blocks))
    g._ok(g._run([(st, c) for st, _, c in ranks], g._load_meta(load)))
    return (t0, d0), stored, (_target_bytes(ranks), _draft_bytes(ranks)), ranks, ex


def _equal(a, b):
    return all(
        np.array_equal(x, y) for ra, rb in zip(a, b) for x, y in zip(ra, rb)
    )


def test_store_leaves_draft_and_target_alone_and_load_restores_them_bitwise(
    cpu_device_programs,
):
    moves = {2: [0, 2], 5: [1]}
    (t0, d0), (t_st, d_st), (t1, d1), ranks, ex = _round_trip(moves)
    # The real base programs ran (`_device_programs(bases=True)` tags "_b").
    assert cpu_device_programs and all(n.endswith("_b") for n in cpu_device_programs)
    # The store (gather, place) writes only the rows: every rank's draft base
    # and target arrays are bit-identical after it.
    assert _equal(d_st, d0), "the store path wrote into a draft slab"
    assert _equal(t_st, t0), "the store path wrote into a target array"
    # After clobber + load: every rank's draft base and the owners' target
    # pages are byte-equal to the originals (nothing else moved either).
    assert _equal(d1, d0), "draft KV not restored byte-exact"
    assert _equal(t1, t0), "target KV not restored byte-exact"
    # The model's view of each base sees the restored rows: view row
    # j * PARTS + p is base[j, p].
    for _, bases, _ in ranks:
        for b in bases:
            view = b.view(PARTS * BPR, *b.shape[2:])
            for p, blocks in moves.items():
                for j in blocks:
                    assert torch.equal(
                        view[j * PARTS + p].view(torch.uint8),
                        b[j, p].view(torch.uint8),
                    )
    # One all-to-all for the pack and one for the unpack, on every rank.
    assert ex.calls == [2] * PARTS


def test_negative_control_wrong_owner_on_load_is_caught(cpu_device_programs):
    # The load is tagged with another owner: its rows land at owner 3's
    # (block, owner) slots, owner 2's draft stays clobbered.
    moves = {2: [0, 2]}
    (t0, d0), _, (t1, d1), _, _ = _round_trip(moves, load_owner={2: 3})
    assert not _equal(d1, d0)


def test_two_ranks_per_partition_round_trip_bitwise_on_bases(cpu_device_programs):
    """C2 shape on the real base programs: 8 owners x 2 ranks (16-rank
    all-to-all), each owner rank holding its own target bytes and its half
    of the gathered row at the same row ids. Store leaves every cache
    alone; load restores every rank's draft base and both owner ranks'
    target pages bitwise."""
    moves = {2: [0, 2], 5: [1], 7: [2]}
    (t0, d0), (t_st, d_st), (t1, d1), ranks, ex = _round_trip(moves, rpp=2)
    assert cpu_device_programs
    assert {n.rsplit("_", 2)[-2:][0] for n in cpu_device_programs} == {"b"}
    assert {n.rsplit("_", 1)[-1] for n in cpu_device_programs} == {"h0", "h1"}
    assert _equal(d_st, d0) and _equal(t_st, t0)
    assert _equal(d1, d0), "draft KV not restored byte-exact (R = 2)"
    assert _equal(t1, t0), "target KV not restored byte-exact (R = 2)"
    # The two ranks of an owner hold different bytes at the same rows.
    a, b = ranks[4][2]._gathered.ops.tensor, ranks[5][2]._gathered.ops.tensor
    assert not torch.equal(a[:2], b[:2])
    assert ex.calls == [2] * (2 * PARTS)
