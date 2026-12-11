# SPDX-License-Identifier: Apache-2.0
"""MKB drafter stage 2: the draft pair merge (pair_lse_merge.exchange_block) as a stage with its own REGULAR barrier
semaphore, vs the served call. Pallas TPU interpreter (InterpretParams, remote DMA) over 8 CPU devices; bitwise."""

import os

os.environ.setdefault("XLA_FLAGS", "--xla_force_host_platform_device_count=8")

import numpy as np  # noqa: E402
import pytest  # noqa: E402

jax = pytest.importorskip("jax")
import jax.numpy as jnp  # noqa: E402
from jax.experimental.pallas import tpu as pltpu  # noqa: E402
from jax.sharding import Mesh  # noqa: E402
from jax.sharding import PartitionSpec as P  # noqa: E402

from vllm_torchtpu.kernels.collectives import pair_lse_merge as plm  # noqa: E402
from vllm_torchtpu.kernels.experimental.mkb import draft_stage as ds  # noqa: E402

PAIRS = ((0, 1), (2, 3), (4, 5), (6, 7))
Q_BLOCK = 7  # DSpark K = 7 draft rows per request


@pytest.fixture
def tpu7x(monkeypatch):
    from jax._src import tpu_info
    monkeypatch.setattr(tpu_info, "get_device_kind", lambda: "TPU7x")
    monkeypatch.setattr(tpu_info, "get_num_device_cores", lambda: 1)


def _meta():
    meta = np.zeros((8, 2), np.int32)
    for p in PAIRS:
        for k in range(2):
            meta[p[k]] = (p[1 - k], k)
    return jnp.asarray(meta)


def _inputs(num_reqs, t, seed):
    rng = np.random.default_rng(seed)
    bf = lambda *s, scale=1.0: jnp.asarray(rng.standard_normal((8, *s)) * scale, jnp.bfloat16)  # noqa: E731
    out = bf(t, 16, 128)
    lse = jnp.asarray(rng.standard_normal((8, num_reqs, 1, Q_BLOCK * 16)) * 3, jnp.float32)
    return out, lse, bf(t, 8, 128, scale=0.3), bf(t, 1, 128), bf(t, 1, 128)


def _run(body, args):
    if len(jax.devices()) < 8:
        pytest.skip("needs 8 devices")
    mesh = Mesh(np.array(jax.devices()[:8]), ("x",))
    f = jax.jit(jax.shard_map(body, mesh=mesh, in_specs=(P("x"),) * 6, out_specs=P("x"), check_vma=False))
    got = f(*[a.reshape(8 * a.shape[1], *a.shape[2:]) for a in args])
    return np.asarray(jax.lax.bitcast_convert_type(got, jnp.uint16))


KW = dict(q_block=Q_BLOCK, sm_scale=128 ** -0.5, causal=True, k_scale=0.05, v_scale=0.03,
          cache_dtype=jnp.float8_e4m3fn)


@pytest.mark.parametrize("num_reqs,t", [(1, 8), (2, 16), (3, 24), (4, 32)])
def test_pair_merge_stage_bitwise(tpu7x, num_reqs, t):
    out, lse, q, k, v = _inputs(num_reqs, t, t)
    args = (out, lse, _meta().reshape(8, 1, 2), q, k, v)
    ip = pltpu.InterpretParams()

    def served(o, ls, m, q_, k_, v_):
        return plm.exchange_block(o, ls.reshape(num_reqs, 1, -1), m, q_, k_, v_, interpret=ip, **KW)

    def staged(o, ls, m, q_, k_, v_):
        parts = ds.pair_merge_parts(o, ls.reshape(num_reqs, 1, -1), m, q_, k_, v_, **KW)
        return ds.pair_merge_standalone(parts, interpret=ip)

    try:
        want = _run(served, args)
    except NotImplementedError as e:
        pytest.skip(f"interpreter without remote DMA: {e}")
    got = _run(staged, args)
    np.testing.assert_array_equal(got, want)
    # negative control: another rank's partials (a wrong peer) change the result
    bad = (out[::-1], lse, _meta().reshape(8, 1, 2), q, k, v)
    assert (_run(staged, bad) != want).any()


def test_pair_merge_parts_is_served_body():
    out, lse, q, k, v = _inputs(2, 16, 0)
    parts = ds.pair_merge_parts(out[0], lse[0], _meta()[0], q[0], k[0], v[0], **KW)
    assert parts["kern"].func is plm.block_body
    assert plm.BARRIER_OVERRIDE == [None]
    assert parts["out_shape"].shape == (16, 8, 128)


def test_stage_parent_has_no_barrier_semaphore(tpu7x):
    """The parent traces with the override: no get_barrier_semaphore in its jaxpr (else it would need a collective
    id and share the call's barrier with other stages)."""
    out, lse, q, k, v = _inputs(2, 16, 1)
    parts = ds.pair_merge_parts(out[0], lse[0], _meta()[0], q[0], k[0], v[0], **KW)
    text = str(jax.make_jaxpr(lambda: ds.pair_merge_standalone(parts, interpret=False))())
    assert "get_barrier_semaphore" not in text, text[:2000]
