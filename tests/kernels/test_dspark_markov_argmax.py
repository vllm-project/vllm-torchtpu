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
"""The fused DSpark Markov kernel against the step-by-step reference.

Runs in TPU interpret mode over 8 simulated CPU devices. Integer inputs keep
every bias and score exact in bf16, so the reference is plain numpy and the
test checks the kernel's control: per-step exchange, rank order, first-index
ties, pad columns past the shard width, and the chain of ``prev`` ids.
"""

import dataclasses
import os

os.environ.setdefault("XLA_FLAGS", "--xla_force_host_platform_device_count=8")

import numpy as np
import pytest

jax = pytest.importorskip("jax")
import jax.numpy as jnp  # noqa: E402
from jax.experimental.pallas import tpu as pltpu  # noqa: E402
from jax.sharding import Mesh, NamedSharding  # noqa: E402
from jax.sharding import PartitionSpec as P  # noqa: E402

from vllm_torchtpu.kernels.collectives import markov_argmax as mk  # noqa: E402

N, K, RD = 8, 3, 256


def _bf16(x):
    return np.asarray(jnp.asarray(x, jnp.float32).astype(jnp.bfloat16).astype(jnp.float32))


def _reference(lg, w1, w2, p0, vs):
    """[rows, K] ids: the model's per-step arithmetic on exact integer data."""
    prev = p0.copy()
    out = []
    for i in range(K):
        e = w1[prev]
        # Exact f32 sums (small multiples of 1/32), rounded to bf16 as the
        # model rounds the bias and the sum.
        bias = _bf16(np.einsum("rk,nvk->nrv", e, w2.reshape(N, vs, RD)))
        scores = _bf16(lg[:, :, i, :] + bias)
        local_max = scores.max(-1)  # [N, rows]
        local_idx = scores.argmax(-1) + np.arange(N)[:, None] * vs
        best = local_max.argmax(0)  # first rank of the largest max
        prev = local_idx[best, np.arange(lg.shape[1])]
        out.append(prev)
    return np.stack(out, 1)


def _inputs(rows, vs, seed, tie_heavy):
    rng = np.random.default_rng(seed)
    vocab = N * vs
    hi = 2 if tie_heavy else 6
    lg = rng.integers(-hi, hi + 1, size=(N, rows, K, vs)).astype(np.float32)
    w1 = (rng.integers(-2, 3, size=(vocab, RD)) / 4).astype(np.float32)
    w2 = (rng.integers(-2, 3, size=(vocab, RD)) / 8).astype(np.float32)
    p0 = rng.integers(0, vocab, size=(rows,)).astype(np.int64)
    return lg, w1, w2, p0


def _run(lg, w1, w2, p0, vs, perm=tuple(range(N)), lanes=False, fast=False):
    """Mesh position d holds vocab shard perm[d]."""
    perm = np.asarray(perm)
    devs = jax.devices()
    if len(devs) < N:
        pytest.skip("needs 8 (simulated) devices")
    mesh = Mesh(np.array(devs[:N]), ("x",))
    vp = mk.padded_vocab(vs)
    w2r = jnp.asarray(w2, jnp.bfloat16).reshape(N, vs, RD)[perm]
    lg = lg[perm]
    # Pad rows hold large values: only the kernel's column mask may hide them.
    w2t = jnp.pad(w2r, ((0, 0), (0, vp - vs), (0, 0)), constant_values=8.0)
    w2t = w2t.transpose(0, 2, 1)

    def body(lg, p0, w1, w2t, rank, start):
        return mk.markov_argmax(
            lg[0], p0[0], w1, w2t[0], rank[0], start[0], N, vs,
            interpret=pltpu.InterpretParams(), lanes=lanes, fast=fast,
        )[None]

    f = jax.jit(
        jax.shard_map(
            body,
            mesh=mesh,
            in_specs=(P("x"), P("x"), P(), P("x"), P("x"), P("x")),
            out_specs=P("x"),
            check_vma=False,
        )
    )

    def put(a, s):
        return jax.device_put(a, NamedSharding(mesh, s))

    rows = lg.shape[1]
    out = f(
        put(jnp.asarray(lg, jnp.bfloat16), P("x")),
        put(jnp.tile(jnp.asarray(p0, jnp.int32)[None], (N, 1)), P("x")),
        put(jnp.asarray(w1, jnp.bfloat16), P()),
        put(w2t, P("x")),
        put(jnp.arange(N, dtype=jnp.int32).reshape(N, 1), P("x")),
        put(jnp.asarray(perm * vs, jnp.int32).reshape(N, 1), P("x")),
    )
    out = np.asarray(out)
    assert out.shape == (N, rows, K)
    return out


@pytest.mark.parametrize(
    "rows,tie_heavy,lanes,fast",
    [(3, False, False, False), (2, True, False, False), (3, False, True, False),
     (2, True, True, False), (19, False, True, False), (3, False, False, True),
     (2, True, False, True), (9, True, False, True), (19, False, False, True)],
)
def test_markov_argmax_matches_reference(rows, tie_heavy, lanes, fast):
    vs = 4000  # padded to 7168: the last tile is partly past the shard
    lg, w1, w2, p0 = _inputs(rows, vs, seed=rows, tie_heavy=tie_heavy)
    out = _run(lg, w1, w2, p0, vs, lanes=lanes, fast=fast)
    ref = _reference(lg, w1, w2, p0, vs)
    assert (out == out[0:1]).all(), "ranks disagree"
    np.testing.assert_array_equal(out[0], ref)


def test_markov_argmax_padded_vocab():
    assert mk.padded_vocab(25008) % mk.TILE_COLS == 0
    assert mk.padded_vocab(25008) - 25008 < mk.TILE_COLS
    assert mk.padded_rows(1) == 16 and mk.padded_rows(17) == 32


@pytest.mark.parametrize("lanes,fast", [(False, False), (True, False), (False, True)])
def test_markov_argmax_ties_go_to_the_lowest_id(lanes, fast):
    """Equal maxima on two ranks and twice within a rank, including one past
    the first bias tile: the lowest global id wins, as torch.argmax picks."""
    vs, rows = 4000, 2
    lg, w1, w2, p0 = _inputs(rows, vs, seed=7, tie_heavy=True)
    lg = np.minimum(lg, 0.0)
    w2[:] = 0.0  # no bias: the planted maxima stay equal
    lg[5, :, :, 2] = 5.0
    lg[3, :, :, 3500] = 5.0
    lg[3, :, :, 3700] = 5.0
    # Shards in a mesh order other than vocab order: ties still go by id.
    perm = (5, 2, 7, 3, 0, 6, 1, 4)
    out = _run(lg, w1, w2, p0, vs, perm=perm, lanes=lanes, fast=fast)
    np.testing.assert_array_equal(out[0], np.full((rows, K), 3 * vs + 3500))
    np.testing.assert_array_equal(out[0], _reference(lg, w1, w2, p0, vs))


def test_arm_selftest_expectation_matches_kernel():
    """The load-time self-test's numpy answer is the kernel's."""
    from vllm_torchtpu.spec_decode.markov_kernel_op import selftest_inputs

    vs = 4000
    lg, w1, w2, p0, expected = selftest_inputs(N, vs, N * vs, RD, K)
    out = _run(lg, w1, w2, p0, vs)
    np.testing.assert_array_equal(out[0], expected)
    np.testing.assert_array_equal(expected, _reference(lg, w1, w2, p0, vs))


@pytest.mark.parametrize("fast", [False, True])
def test_markov_argmax_slots_from_lm_head(fast):
    """The draft LM head written straight into the kernel's layout
    (`lm_head_stream.lm_head_logits_slots`) gives the ids of the request-major
    logits through `markov_argmax`. Integer-valued hidden rows and head keep
    every logit exact."""
    from vllm_torchtpu.kernels import lm_head_stream

    vs, rows, hidden = 4000, 5, 128
    vp = mk.padded_vocab(vs)
    rng = np.random.default_rng(3)
    _, w1, w2, p0 = _inputs(rows, vs, seed=3, tie_heavy=False)
    x = (rng.integers(-2, 3, size=(rows * K, hidden)) / 2).astype(np.float32)
    head = (rng.integers(-2, 3, size=(N * vs, hidden)) / 4).astype(np.float32)
    # [N, rows, K, vs]: each rank's vocab shard of the request-major logits.
    lg = np.einsum("mh,vh->mv", x, head).reshape(rows, K, N, vs).transpose(2, 0, 1, 3)
    want = _run(lg, w1, w2, p0, vs, lanes=True)[0]

    interp = pltpu.InterpretParams()
    head_bf16 = jnp.asarray(head, jnp.bfloat16).reshape(N, vs, hidden)
    w2t = jnp.pad(
        jnp.asarray(w2, jnp.bfloat16).reshape(N, vs, RD), ((0, 0), (0, vp - vs), (0, 0))
    ).transpose(0, 2, 1)
    got = []
    for r in range(N):
        slots = lm_head_stream.lm_head_logits_slots(
            jnp.asarray(x, jnp.bfloat16), head_bf16[r], K, mk.padded_rows(rows), vp,
            bv=1792, interpret=interp,
        )
        np.testing.assert_array_equal(
            np.asarray(slots[:, :rows, :vs], np.float32), lg[r].transpose(1, 0, 2)
        )
        got.append(slots)
    devs = jax.devices()
    mesh = Mesh(np.array(devs[:N]), ("x",))

    def body(slots, p0, w1, w2t, rank, start):
        return mk.markov_argmax_slots(
            slots[0], p0[0], w1, w2t[0], rank[0], start[0], N, vs,
            interpret=interp, lanes=not fast, fast=fast,
        )[None]

    f = jax.jit(
        jax.shard_map(
            body, mesh=mesh,
            in_specs=(P("x"), P("x"), P(), P("x"), P("x"), P("x")),
            out_specs=P("x"), check_vma=False,
        )
    )

    def put(a, s):
        return jax.device_put(a, NamedSharding(mesh, s))

    out = f(
        put(jnp.stack(got), P("x")),
        put(jnp.tile(jnp.asarray(p0, jnp.int32)[None], (N, 1)), P("x")),
        put(jnp.asarray(w1, jnp.bfloat16), P()),
        put(w2t, P("x")),
        put(jnp.arange(N, dtype=jnp.int32).reshape(N, 1), P("x")),
        put(jnp.asarray(np.arange(N) * vs, jnp.int32).reshape(N, 1), P("x")),
    )
    out = np.asarray(out)
    assert (out == out[0:1]).all(), "ranks disagree"
    np.testing.assert_array_equal(out[0], want)


def _real_inputs(rows, vs, seed):
    """Non-integer inputs: bf16 roundings and near-ties everywhere, so any
    change in the values the kernel reads changes some draft id."""
    rng = np.random.default_rng(seed)
    vocab = N * vs
    lg = rng.standard_normal((N, rows, K, vs)).astype(np.float32)
    w1 = (rng.standard_normal((vocab, RD)) * 0.1).astype(np.float32)
    w2 = (rng.standard_normal((vocab, RD)) * 0.1).astype(np.float32)
    p0 = rng.integers(0, vocab, size=(rows,)).astype(np.int64)
    return lg, w1, w2, p0


@pytest.mark.parametrize("rows", [2, 9, 16, mk.MAX_ROWS])
def test_fast_is_bitwise(rows, monkeypatch):
    """TPU_DSPARK_MARKOV_KERNEL_FAST: the same draft ids as the lanes kernel,
    bit for bit, on real-valued inputs (near-ties everywhere) with the shards
    in a permuted mesh order. A fast kernel whose pick reads the max as the
    id (no lane rotation) is caught."""
    vs = 4000
    perm = (5, 2, 7, 3, 0, 6, 1, 4)
    lg, w1, w2, p0 = _real_inputs(rows, vs, seed=100 + rows)
    ref = _run(lg, w1, w2, p0, vs, perm=perm, lanes=True)
    out = _run(lg, w1, w2, p0, vs, perm=perm, fast=True)
    np.testing.assert_array_equal(out, ref)
    assert (out == out[0:1]).all(), "ranks disagree"

    mk._call_fast.cache_clear()
    monkeypatch.setattr(mk.pltpu, "roll", lambda x, shift, axis: x)
    try:
        faulty = _run(lg, w1, w2, p0, vs, perm=perm, fast=True)
    finally:
        mk._call_fast.cache_clear()
    assert not np.array_equal(faulty, ref), "the fault went unseen"


def test_score_keys_pick_the_pair_winner():
    """The fast kernel's key exchange (`score_key` / `key_fields`, rows up to
    KEY_EXCHANGE_MAX_ROWS) picks the same winner as the pair exchange: the
    largest f32 score, equal scores (-0 == +0, -inf ties included) to the
    lowest global id, whatever the order of the shards' starts."""
    rng = np.random.default_rng(7)
    vs = 25008
    vals = np.array([-np.inf, -3.0, -0.0, 0.0, 0.5, 2.0, 7.0], np.float32)
    for trial in range(200):
        starts = rng.permutation(N) * vs
        score = jnp.asarray(rng.choice(vals, size=(N, 16)), jnp.bfloat16)
        score = score.astype(jnp.float32)
        col = jnp.asarray(rng.integers(0, mk.padded_vocab(vs), size=(N, 16)))
        key = mk.score_key(score, col.astype(jnp.float32))
        order, gid = mk.key_fields(key, jnp.asarray(starts)[:, None])
        bo, bg = order[0], gid[0]
        wm, wi = score[0], col[0] + starts[0]
        for s in range(1, N):
            better = (order[s] > bo) | ((order[s] == bo) & (gid[s] < bg))
            bo, bg = jnp.where(better, order[s], bo), jnp.where(better, gid[s], bg)
            ci = col[s] + starts[s]
            take = (score[s] > wm) | ((score[s] == wm) & (ci < wi))
            wm, wi = jnp.where(take, score[s], wm), jnp.where(take, ci, wi)
        np.testing.assert_array_equal(
            np.asarray(bg), np.asarray(wi), err_msg=str(trial)
        )


def test_fast_selftest_refuses_a_differing_kernel():
    """`markov_kernel_op._fast_selftest`, the gate that arms the fast kernel,
    on one rank: the fast kernel passes against the lanes kernel at the rows
    of both its exchanges, and a fast op whose drafts differ in one id is
    refused."""
    torch = pytest.importorskip("torch")
    from vllm_torchtpu.spec_decode import markov_kernel_op as mko

    vs, rd, k = 4000, RD, 3
    vp = mk.padded_vocab(vs)
    mesh = Mesh(np.array(jax.devices()[:1]), ("x",))

    def op(lanes, fast, corrupt=False):
        def body(lg, p0, w1, w2t):
            zero = jnp.zeros((1,), jnp.int32)
            return mk.markov_argmax(
                lg, p0, w1, w2t, zero, zero, 1, vs,
                interpret=pltpu.InterpretParams(), lanes=lanes, fast=fast,
            )

        f = jax.jit(
            jax.shard_map(
                body, mesh=mesh, in_specs=(P(),) * 4, out_specs=P(), check_vma=False
            )
        )

        def call(logits, prev0, w1, w2t, rank, start):
            ids = np.asarray(
                f(
                    jnp.asarray(logits.float().numpy(), jnp.bfloat16),
                    jnp.asarray(prev0.numpy()),
                    jnp.asarray(w1.float().numpy(), jnp.bfloat16),
                    jnp.asarray(w2t.float().numpy(), jnp.bfloat16),
                )
            ).copy()
            if corrupt:
                ids[-1, -1] += 1
            return torch.from_numpy(ids)

        return call

    _, w1, w2, _, _ = mko.selftest_inputs(1, vs, vs, rd, k)
    w2t = torch.zeros((rd, vp), dtype=torch.bfloat16)
    w2t[:, :vs] = torch.from_numpy(w2).T
    one = torch.zeros((1, 1), dtype=torch.int32)
    served = mko.FusedMarkov(
        op(True, False), one, one, torch.from_numpy(w1).to(torch.bfloat16), w2t, vs, k
    )
    fast = dataclasses.replace(served, op=op(False, True))
    assert mko._fast_selftest(served, fast, 0, 1, k)
    faulty = dataclasses.replace(served, op=op(False, True, corrupt=True))
    assert not mko._fast_selftest(served, faulty, 0, 1, k)
