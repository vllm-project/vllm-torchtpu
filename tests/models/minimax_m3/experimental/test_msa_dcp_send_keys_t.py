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
"""(CPU, interpret) `msa_dcp.send_candidate_keys_t`: the keys sent straight
from the transposed picks are the bits `send_candidate_words` sends of the
rows the pack and the row runs put together, for one request, several (blocks
shared by requests, windows that start off a vreg), padding tokens and a
window clamped at the picks' end; a shifted run is caught; the rotated form
merges (`merge_candidate_words`' `rotation`) to the same selection; and
(host devices) `_run_split_keys` of `ClassPicks`, whose send kernel copies the
keys to the ranks itself, gives the bits of the rows path."""

import json
import os
import subprocess
import sys
import textwrap

import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.models.minimax_m3.experimental.kernels import msa_dcp

G, BQ, TOPK, SPLIT, RUN, KEY_BITS = 4, 1024, 16, 2, 8, 13


@pytest.fixture(autouse=True)
def _d_tree(monkeypatch):
    """Tests written on the decode tree: its code paths (`d_tree`)."""
    from tests.models.minimax_m3.experimental.d_tree import pin_d_tree

    pin_d_tree(monkeypatch)


def _layout(q_lens, rows):
    """`_class_candidates`' runs of a step's large requests: each request's
    tiles start at its first folded row rounded down to 8 rows."""
    q = np.asarray(q_lens)
    cu = np.concatenate([[0], np.cumsum(q)])
    start = (G * cu[:-1] // 8) * 8
    tiles = -(-(G * cu[1:] - start) // BQ)
    first = np.cumsum(tiles) - tiles
    assert (first[-1] + tiles[-1]) * BQ <= rows
    src = (first * (BQ // G) + cu[:-1] - start // G).astype(np.int32)
    return cu, src, int(tiles.sum()) * BQ


def _picks(rng, rows, rank=0, dcp=8):
    """Transposed picks as the indexer's large class gives them on ``rank``:
    distinct blocks of the rank per row, bf16 scores (few significant bits,
    so keys order them exactly), each row's list in key order (score
    descending, then block ascending), 10% missing."""
    s = rng.standard_normal((TOPK, rows)).astype(np.float32)
    s = (s.view(np.uint32) & np.uint32(0xFFFF0000)).view(np.float32)
    cols = np.argsort(rng.random((64, rows)), axis=0)[:TOPK]
    b = (cols * dcp + rank).astype(np.int32)
    none = rng.random((TOPK, rows)) < 0.1
    s[none], b[none] = -np.inf, -1
    order = np.lexsort((b, -s), axis=0)
    s, b = np.take_along_axis(s, order, 0), np.take_along_axis(b, order, 0)
    return jnp.asarray(s), jnp.asarray(b)


def _keys(s, b, rng=None):
    """The picks' keys; with `rng`, as the dense picks leave a block their rows
    do not see: the empty score's key with the block's own id bits."""
    keys = msa_dcp.list_keys(s, b, KEY_BITS)
    if rng is None:
        return keys
    hidden = msa_dcp.candidate_keys(
        jnp.float32(msa_dcp._NO_SCORE_KEY), jnp.asarray(rng.integers(0, 8000, s.shape)),
        KEY_BITS,
    )
    return jnp.where(s == -jnp.inf, hidden, keys)


def _runs(q_lens, cu, src, max_seqs=8, shift=0):
    pad = max_seqs - len(q_lens)
    lens = np.pad(np.asarray(q_lens, np.int32), (0, pad))
    dst = np.pad(cu[:-1].astype(np.int32), (0, pad), constant_values=cu[-1])
    return tuple(jnp.asarray(x) for x in (np.pad(src, (0, pad)) + shift, lens, dst))


def _valid(cu, num_tokens):
    """Send lanes of tokens some request holds ``[G * SPLIT, TOPK, T / SPLIT]``."""
    p = np.arange(num_tokens // SPLIT)
    tok = ((p // RUN) * SPLIT + np.arange(SPLIT)[:, None]) * RUN + p % RUN
    shape = (G, SPLIT, TOPK, num_tokens // SPLIT)
    return np.broadcast_to((tok < cu[-1])[None, :, None], shape).reshape(G * SPLIT, TOPK, -1)


def _send(q_lens, num_tokens, rows, seed, shift=0):
    rng = np.random.default_rng(seed)
    cu, src, live = _layout(q_lens, rows)
    s, b = _picks(rng, rows)
    runs = _runs(q_lens, cu, src)
    table = msa_dcp.pack_candidates_t(s, b, jnp.int32(live), interpret=True)
    rows_ = msa_dcp.gather_row_runs(table, runs, num_tokens, interpret=True)
    ref = msa_dcp.send_candidate_words(
        rows_, TOPK, SPLIT, interpret=True, run=RUN, key_bits=KEY_BITS
    )
    got = msa_dcp.send_candidate_keys_t(
        _keys(s, b), _runs(q_lens, cu, src, shift=shift), jnp.int32(len(q_lens)),
        num_tokens, G, SPLIT, RUN, KEY_BITS, interpret=True,
    )  # fmt: skip
    return np.asarray(ref), np.asarray(got), _valid(cu, num_tokens)


@pytest.mark.parametrize(
    "q_lens,num_tokens,rows",
    [
        ([1024], 1024, 8 * BQ),  # one request, windows on vreg bounds
        ([300, 511, 213], 1024, 8 * BQ),  # blocks shared by requests
        ([33, 100, 700, 191], 1024, 8 * BQ),
        ([1000, 1047], 2048, 16 * BQ),  # padding tokens, two steps
        ([1500, 900, 1100, 596], 4096, 32 * BQ),
        ([4096], 4096, 20 * BQ),  # the last window clamped at the picks' end
    ],
)
def test_send_keys_t_matches_rows(q_lens, num_tokens, rows):
    ref, got, valid = _send(q_lens, num_tokens, rows, seed=len(q_lens) + num_tokens)
    np.testing.assert_array_equal(np.where(valid, got, 0), np.where(valid, ref, 0))


def test_send_keys_t_catches_a_shifted_run():
    ref, got, valid = _send([300, 511, 213], 1024, 8 * BQ, seed=1, shift=1)
    assert np.any((got != ref) & valid)


def test_send_keys_t_untiled():
    keys = jnp.zeros((TOPK, 8 * BQ), jnp.float32)
    runs = tuple(jnp.zeros((8,), jnp.int32) for _ in range(3))
    args = (keys, runs, jnp.int32(1))
    # A share of 64 tokens is not a whole lane tile.
    assert msa_dcp.send_candidate_keys_t(*args, 128, G, SPLIT, RUN, KEY_BITS) is None


def test_rotated_keys_merge_to_the_same_selection():
    """Every rank sends rotated; each destination's merge undoes its rotation
    (and computes the same buffer slots) after merging the ranks' lists."""
    dcp, q_lens, num_tokens, rows = 8, [300, 1211, 537], 2048, 16 * BQ
    rng = np.random.default_rng(3)
    cu, src, _ = _layout(q_lens, rows)
    runs = _runs(q_lens, cu, src)
    sends = {False: [], True: []}
    for r in range(dcp):
        keys = _keys(*_picks(rng, rows, r, dcp))
        for rotated in sends:
            sends[rotated].append(
                msa_dcp.send_candidate_keys_t(
                    keys, runs, jnp.int32(len(q_lens)), num_tokens, G, SPLIT, RUN,
                    KEY_BITS, rotated=rotated, interpret=True,
                )  # fmt: skip
            )
    part = num_tokens // SPLIT
    base = jnp.asarray(rng.integers(-1, 50, (part,)), jnp.int32)
    kw = dict(slot_base=base, slots=dict(dcp=dcp, replicas=SPLIT, part=64), key_bits=KEY_BITS)
    for k in range(dcp):
        plain = jnp.stack([x[k] for x in sends[False]])
        rotated = jnp.stack([x[k] for x in sends[True]])
        if k:
            assert not np.array_equal(np.asarray(plain), np.asarray(rotated))
        ref = msa_dcp.merge_candidate_words(plain, TOPK, True, **kw)
        got = msa_dcp.merge_candidate_words(
            rotated, TOPK, True, rotation=jnp.int32(k * 128 // dcp), **kw
        )
        np.testing.assert_array_equal(np.asarray(got), np.asarray(ref))


_SPMD = textwrap.dedent(
    """
    import os, sys
    os.environ["XLA_FLAGS"] = "--xla_force_host_platform_device_count=8"
    os.environ["JAX_PLATFORMS"] = "cpu"
    sys.path[:0] = [os.getcwd(), os.path.join(os.getcwd(), "src")]
    import functools, numpy as np, jax, jax.numpy as jnp
    from jax.sharding import NamedSharding, PartitionSpec as P
    from tests.models.minimax_m3.experimental import test_msa_dcp_send_keys_t as t
    from tests.models.minimax_m3.experimental.d_tree import pin_d_tree
    pin_d_tree()
    from vllm_torchtpu.models.minimax_m3.experimental.kernels import msa_dcp, msa_dcp_heads as H

    import json
    dcp = 8
    q_lens, num_tokens, rows = json.loads(sys.argv[1])
    rng = np.random.default_rng(5)
    cu, src, live = t._layout(q_lens, rows)
    runs = t._runs(q_lens, cu, src)
    # The dense picks' keys: blocks a row does not see keep their ids.
    keys = jnp.stack([t._keys(*t._picks(rng, rows, r, dcp), rng) for r in range(dcp)])
    mesh = jax.make_mesh((dcp,), ("d",), devices=jax.devices()[:dcp])
    put = lambda a: jax.device_put(a, NamedSharding(mesh, P("d")))
    part = num_tokens // t.SPLIT
    base = jnp.asarray(rng.integers(-1, 50, (dcp, part)), jnp.int32)
    slots = dict(dcp=dcp, replicas=t.SPLIT, part=64)

    def run(as_rows, exact):
        @jax.jit
        @functools.partial(jax.shard_map, mesh=mesh, in_specs=(P("d"),) * 3,
                           out_specs=P("d"), check_vma=False)
        def f(rank, keys, base):
            c = msa_dcp.ClassPicks(keys[0], jnp.int32(live),
                                   jnp.zeros((8, 128), jnp.float32), runs,
                                   jnp.int32(len(q_lens)), num_tokens, t.G, t.KEY_BITS,
                                   True)
            if as_rows:
                c = msa_dcp.candidate_rows(c)
            out = H._run_split_keys(
                c, jnp.asarray(exact), key_bits=t.KEY_BITS, replicas=t.SPLIT,
                topk=t.TOPK, axis="d", interpret=True, run=t.RUN, slot_base=base[0],
                slots=slots, rank=rank[0])
            return out[None]
        return np.asarray(f(put(jnp.arange(dcp, dtype=jnp.int32)[:, None]), put(keys),
                            put(base)))

    sent = []
    send = msa_dcp.send_candidate_keys_t
    def spy(*a, **kw):
        sent.append((kw["rotated"], kw["exchange"][0]))
        return send(*a, **kw)

    msa_dcp.send_candidate_keys_t = spy
    ref = run(True, True)
    assert not sent, sent
    got = run(False, True)
    assert sent == [(True, "d")], sent
    assert np.array_equal(got, ref), int((got != ref).sum())
    words = run(False, False)
    assert np.array_equal(words, ref), int((words != ref).sum())
    print("OK")
    """
)


@pytest.mark.parametrize(
    "layout",
    [
        ([700, 330, 1018], 2048, 16 * BQ),
        # Four steps of the exchange: both copy slots retire under later steps.
        ([1500, 900, 1100, 596], 4096, 32 * BQ),
    ],
)
def test_run_split_keys_of_class_picks_same_bits(layout):
    """The keys exchange (each rank's send kernel copying to the ranks) merges
    to the bits of the rows path and of the words exchange."""
    r = subprocess.run(
        [sys.executable, "-c", _SPMD, json.dumps(layout)],
        capture_output=True,
        text=True,
        env=dict(os.environ),
        timeout=1800,
    )
    assert r.returncode == 0 and "OK" in r.stdout, r.stdout[-2000:] + r.stderr[-4000:]


_PICKS_SEND = textwrap.dedent(
    """
    import json, os, sys
    os.environ["XLA_FLAGS"] = "--xla_force_host_platform_device_count=8"
    os.environ["JAX_PLATFORMS"] = "cpu"
    sys.path[:0] = [os.getcwd(), os.path.join(os.getcwd(), "src")]
    import functools, numpy as np, jax, jax.numpy as jnp
    from jax.sharding import NamedSharding, PartitionSpec as P
    from tests.models.minimax_m3.experimental import test_msa_dcp_send_keys_t as t
    from tests.models.minimax_m3.experimental.d_tree import pin_d_tree
    pin_d_tree()
    from vllm_torchtpu.models.minimax_m3.experimental.kernels import msa_dcp

    dcp, block_size = 8, 128
    q_lens, prefix, num_tokens, rows, cols, fault = json.loads(sys.argv[1])
    cu, src, live = t._layout(q_lens, rows)
    runs = t._runs(q_lens, cu, src)
    # Each row's positions: its request's prefix and its token (tile rows
    # past the request clip to its last token).
    first = (src - cu[:-1] + (t.G * cu[:-1] // 8) * 8 // t.G) * t.G // t.BQ
    pos = np.zeros(rows, np.int32)
    for q, (n, p0) in enumerate(zip(q_lens, prefix)):
        start = (t.G * cu[q] // 8) * 8
        tiles = -(-(t.G * cu[q + 1] - start) // t.BQ)
        f = start + np.arange(tiles * t.BQ)
        tok = np.clip((f - t.G * cu[q]) // t.G, 0, n - 1)
        pos[first[q] * t.BQ : (first[q] + tiles) * t.BQ] = p0 + tok
    rng = np.random.default_rng(1)
    # bf16 scores up to a row factor (the large class's fp8 tiles).
    z = rng.standard_normal((dcp, cols, rows)).astype(np.float32)
    z = (z.view(np.uint32) & np.uint32(0xFFFF0000)).view(np.float32)
    scores = z * rng.uniform(0.05, 2.0, (dcp, 1, rows)).astype(np.float32)
    mesh = jax.make_mesh((dcp,), ("d",), devices=jax.devices()[:dcp])
    put = lambda a: jax.device_put(a, NamedSharding(mesh, P("d")))
    key_bits = msa_dcp.candidate_key_bits(8, cols * dcp)
    picks = dict(block_size=block_size, topk=t.TOPK, init_blocks=0, local_blocks=1,
                 dcp=dcp, block_rows=t.BQ, transposed_out=True, score_bits=8,
                 keys_out=True, interpret=True,
                 dense=True, column_steps=True)  # the D tree's dense picks

    @jax.jit
    @functools.partial(jax.shard_map, mesh=mesh, in_specs=(P("d"),) * 2,
                       out_specs=(P("d"),) * 2, check_vma=False)
    def f(rank, s):
        r = rank[0]
        num = jnp.int32(len(q_lens))
        exchange = msa_dcp.KeysExchange(r, runs, num, "d", num_tokens, t.G, t.SPLIT,
                                        t.RUN, key_bits, 0)
        keys, _, sent = msa_dcp.local_candidates(
            s[0], jnp.asarray(pos), rank=r, live_rows=jnp.int32(live),
            exchange=exchange, **picks)
        if fault:  # the reference sends rows 4 lanes off
            keys = jnp.roll(keys, 4, axis=1)
        ref = msa_dcp.send_candidate_keys_t(
            keys, runs, num, num_tokens, t.G, t.SPLIT, t.RUN, key_bits,
            key_bits_in=msa_dcp.dense_key_bits(8, cols, dcp), rotated=True,
            exchange=("d", r, 0), interpret=True)
        return sent[None], ref[None]

    sent, ref = f(put(jnp.arange(dcp, dtype=jnp.int32)[:, None]), put(scores))
    print("DIFF", int((np.asarray(sent) != np.asarray(ref)).sum()))
    """
)


@pytest.mark.parametrize(
    "layout",
    [
        # Three requests, the last block's requests sent at the last pick.
        ([700, 330, 1018], [3000, 900, 0], 2048, 16 * BQ, 64),
        # Four send steps, sent as the picks pass their rows.
        ([1500, 900, 1100, 596], [100, 5000, 20000, 0], 4096, 32 * BQ, 64),
    ],
)
@pytest.mark.parametrize("fault", [False, True])
def test_picks_send_the_keys_exchange(layout, fault):
    """`local_candidates`' `exchange` (host devices): every rank's dense picks
    send the keys exchange the send kernel sends of their keys, bit for bit;
    a reference sent from keys 4 lanes off differs."""
    r = subprocess.run(
        [sys.executable, "-c", _PICKS_SEND, json.dumps([*layout, fault])],
        capture_output=True,
        text=True,
        env=dict(os.environ),
        timeout=1800,
    )
    assert r.returncode == 0 and "DIFF" in r.stdout, r.stdout[-2000:] + r.stderr[-4000:]
    diff = int(r.stdout.split("DIFF")[-1])
    assert (diff > 0) if fault else (diff == 0), diff
