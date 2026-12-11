# SPDX-License-Identifier: Apache-2.0
"""MKB drafter stage: the DSpark greedy Markov chain (markov_argmax, TPU_DSPARK_MARKOV_KERNEL) as a stage with its own
REGULAR barrier semaphore, vs the served call. Pallas TPU interpreter (InterpretParams, remote DMA) over 8 CPU devices;
bitwise (int32 ids), plus the numpy reference so a comparison of two equally wrong calls cannot pass."""

import os

os.environ.setdefault("XLA_FLAGS", "--xla_force_host_platform_device_count=8")

import numpy as np  # noqa: E402
import pytest  # noqa: E402

jax = pytest.importorskip("jax")
import jax.numpy as jnp  # noqa: E402
from jax.experimental.pallas import tpu as pltpu  # noqa: E402
from jax.sharding import Mesh, NamedSharding  # noqa: E402
from jax.sharding import PartitionSpec as P  # noqa: E402

from vllm_torchtpu.kernels.collectives import markov_argmax as mk  # noqa: E402
from vllm_torchtpu.kernels.experimental.mkb import draft_stage_markov as dm  # noqa: E402

N, RD = 8, 256
VS = 4000  # padded to 7168: the last bias tile is partly past the shard


def _bf16(x):
    return np.asarray(jnp.asarray(x, jnp.float32).astype(jnp.bfloat16).astype(jnp.float32))


def _inputs(rows, k, seed, tie_heavy=False):
    """Integer-valued inputs: every bias and score exact in bf16."""
    rng = np.random.default_rng(seed)
    vocab = N * VS
    hi = 2 if tie_heavy else 6
    lg = rng.integers(-hi, hi + 1, size=(N, rows, k, VS)).astype(np.float32)
    w1 = (rng.integers(-2, 3, size=(vocab, RD)) / 4).astype(np.float32)
    w2 = (rng.integers(-2, 3, size=(vocab, RD)) / 8).astype(np.float32)
    p0 = rng.integers(0, vocab, size=(rows,)).astype(np.int64)
    return lg, w1, w2, p0


def _reference(lg, w1, w2, p0):
    prev = p0.copy()
    out = []
    for i in range(lg.shape[2]):
        bias = _bf16(np.einsum("rk,nvk->nrv", w1[prev], w2.reshape(N, VS, RD)))
        scores = _bf16(lg[:, :, i, :] + bias)
        local_idx = scores.argmax(-1) + np.arange(N)[:, None] * VS
        best = scores.max(-1).argmax(0)
        prev = local_idx[best, np.arange(lg.shape[1])]
        out.append(prev)
    return np.stack(out, 1)


def _run(per_rank, lg, w1, w2, p0):
    """per_rank(logits, prev0, w1, w2p, rank, start) -> [rows, k] under shard_map over 8 ranks; [N, rows, k]."""
    devs = jax.devices()
    if len(devs) < N:
        pytest.skip("needs 8 (simulated) devices")
    mesh = Mesh(np.array(devs[:N]), ("x",))
    vp = mk.padded_vocab(VS)
    # Pad rows hold large values: only the kernel's column mask / -inf pad logits may hide them.
    w2p = jnp.pad(jnp.asarray(w2, jnp.bfloat16).reshape(N, VS, RD), ((0, 0), (0, vp - VS), (0, 0)),
                  constant_values=8.0)

    def body(lg_, p0_, w1_, w2p_, rank, start):
        return per_rank(lg_[0], p0_[0], w1_, w2p_[0], rank[0], start[0])[None]

    f = jax.jit(jax.shard_map(body, mesh=mesh, in_specs=(P("x"), P("x"), P(), P("x"), P("x"), P("x")),
                              out_specs=P("x"), check_vma=False))
    put = lambda a, s: jax.device_put(a, NamedSharding(mesh, s))  # noqa: E731
    out = f(put(jnp.asarray(lg, jnp.bfloat16), P("x")),
            put(jnp.tile(jnp.asarray(p0, jnp.int32)[None], (N, 1)), P("x")),
            put(jnp.asarray(w1, jnp.bfloat16), P()),
            put(w2p, P("x")),
            put(jnp.arange(N, dtype=jnp.int32).reshape(N, 1), P("x")),
            put(jnp.asarray(np.arange(N) * VS, jnp.int32).reshape(N, 1), P("x")))
    return np.asarray(out)


def _served(lanes):
    def f(lg, p0, w1, w2p, rank, start):
        return mk.markov_argmax(lg, p0, w1, w2p, rank, start, N, VS, interpret=pltpu.InterpretParams(), lanes=lanes)
    return f


def _staged(lanes):
    def f(lg, p0, w1, w2p, rank, start):
        parts = dm.markov_parts(lg, p0, w1, w2p, rank, start, n=N, vs=VS, lanes=lanes)
        return dm.markov_standalone(parts, interpret=pltpu.InterpretParams())
    return f


# Served config: TPU_DSPARK_MARKOV_KERNEL_LANES=1 (lanes=True), DSpark K = 7 drafts; lanes=False kept as the
# kernel's other served mode. Rows 19 crosses the 16-row sublane tile (rp = 32).
@pytest.mark.parametrize("rows,k,lanes,tie_heavy", [
    (3, 7, True, False),
    (2, 3, True, True),
    (19, 3, True, False),
    (3, 3, False, False),
])
def test_markov_stage_bitwise(rows, k, lanes, tie_heavy):
    lg, w1, w2, p0 = _inputs(rows, k, seed=rows * 10 + k, tie_heavy=tie_heavy)
    try:
        want = _run(_served(lanes), lg, w1, w2, p0)
    except NotImplementedError as e:
        pytest.skip(f"interpreter without remote DMA: {e}")
    got = _run(_staged(lanes), lg, w1, w2, p0)
    assert got.dtype == want.dtype == np.int32 and got.shape == want.shape == (N, rows, k)
    np.testing.assert_array_equal(got, want)
    # Both equal the step-by-step reference on every rank (not two equally wrong calls).
    np.testing.assert_array_equal(got, np.broadcast_to(_reference(lg, w1, w2, p0), got.shape))


def test_markov_stage_fault_control():
    """The comparison can fail: the stage on another anchor (prev0 + 1) or with the ranks' logits shards swapped
    drafts other ids than the served call."""
    rows, k = 3, 3
    lg, w1, w2, p0 = _inputs(rows, k, seed=5)
    want = _run(_served(True), lg, w1, w2, p0)
    assert (_run(_staged(True), lg, w1, w2, (p0 + 1) % (N * VS)) != want).any()
    assert (_run(_staged(True), lg[::-1].copy(), w1, w2, p0) != want).any()


def _parts(lanes=True):
    rows, k = 3, 7
    lg, w1, w2, p0 = _inputs(rows, k, seed=1)
    vp = mk.padded_vocab(VS)
    w2p = jnp.pad(jnp.asarray(w2[:VS], jnp.bfloat16), ((0, vp - VS), (0, 0)))
    return dm.markov_parts(jnp.asarray(lg[0], jnp.bfloat16), jnp.asarray(p0, jnp.int32),
                           jnp.asarray(w1, jnp.bfloat16), w2p, jnp.int32(0), jnp.int32(0), n=N, vs=VS, lanes=lanes)


@pytest.mark.parametrize("lanes", [False, True])
def test_markov_parts_is_served_body(lanes):
    parts = _parts(lanes)
    assert parts["kern"].func is mk.markov_body
    assert parts["kern"].keywords["lanes"] is lanes and parts["kern"].keywords["k"] == 7
    assert mk.BARRIER_OVERRIDE == [None]
    assert parts["out_shape"].shape == (7, 16) and parts["rows"] == 3
    assert [s.shape for s in parts["scalars"]] == [(1,), (1,), (16,)]
    lg = parts["inputs"][0]
    assert lg.shape == (7, 16, mk.padded_vocab(VS))
    if lanes:  # served pad columns: -inf logits
        assert bool(jnp.all(lg[:, :3, VS:] == -jnp.inf))
    # The served call's scratch, same shapes and order.
    kern, scratch = mk._parts(N, 7, 16, mk.padded_vocab(VS), VS, RD, N * VS, jnp.dtype(jnp.bfloat16), 3,
                              frozenset(), lanes)
    assert [str(s) for s in parts["scratch"]] == [str(s) for s in scratch]
    assert kern.keywords == parts["kern"].keywords


def test_markov_stage_parent_has_no_barrier_semaphore():
    """The parent traces with the override: no get_barrier_semaphore in its jaxpr (else it would need a collective
    id and share the call's barrier with other stages); the served call still uses it."""
    parts = _parts()
    text = str(jax.make_jaxpr(lambda: dm.markov_standalone(parts, interpret=False))())
    assert "get_barrier_semaphore" not in text, text[:2000]
    assert mk.BARRIER_OVERRIDE == [None]
    served = str(jax.make_jaxpr(lambda: mk._call(N, 7, 16, mk.padded_vocab(VS), VS, RD, N * VS,
                                                 jnp.dtype(jnp.bfloat16), 3, None, frozenset(), True)(
        *parts["scalars"], *parts["inputs"]))())
    assert "get_barrier_semaphore" in served
