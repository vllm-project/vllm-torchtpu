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
"""The Pallas group exchange (`tp_all_reduce.group_exchange`) in interpret mode
over 8 CPU devices: every rank gets exactly its group members' blocks."""

import functools

import numpy as np
import pytest

jax = pytest.importorskip("jax")

import jax.numpy as jnp  # noqa: E402
from jax.experimental import pallas as pl  # noqa: E402
from jax.experimental.pallas import tpu as pltpu  # noqa: E402
from jax.sharding import Mesh  # noqa: E402
from jax.sharding import PartitionSpec as P  # noqa: E402

from vllm_torchtpu.kernels.collectives import tp_all_reduce as kernel  # noqa: E402

N = 8


@pytest.fixture
def interpret(monkeypatch):
    if len(jax.devices()) < N:
        pytest.skip("needs XLA_FLAGS=--xla_force_host_platform_device_count=8")
    monkeypatch.setattr(
        kernel.pl,
        "pallas_call",
        functools.partial(pl.pallas_call, interpret=pltpu.InterpretParams()),
    )
    kernel._group_call.cache_clear()
    yield
    kernel._group_call.cache_clear()


def _run(xs, stride, gather):
    mesh = Mesh(np.array(jax.devices()[:N]), ("x",))
    ranks = np.arange(N, dtype=np.int32).reshape(N, 1)
    f = jax.shard_map(
        lambda x, r: kernel.group_exchange(x, r, N, stride, gather),
        mesh=mesh,
        in_specs=(P("x"), P("x")),
        out_specs=P("x"),
        check_vma=False,
    )
    return np.asarray(jax.jit(f)(xs, ranks))


@pytest.mark.parametrize("dtype", [np.float32, jnp.bfloat16])
@pytest.mark.parametrize("stride", [2, 4])
@pytest.mark.parametrize("shape", [(16, 1), (5, 3), (96, 64)])
def test_group_gather(interpret, stride, shape, dtype):
    g = N // stride
    xs = np.arange(N * np.prod(shape), dtype=np.float32).reshape(N, *shape)
    xs = np.asarray(jnp.asarray(xs, dtype))
    out = _run(xs.reshape(N * shape[0], *shape[1:]), stride, True)
    out = out.reshape(N, g * shape[0], *shape[1:])
    for r in range(N):
        members = [r % stride + j * stride for j in range(g)]
        np.testing.assert_array_equal(out[r], np.concatenate([xs[m] for m in members]))


@pytest.mark.parametrize("stride", [2, 4])
@pytest.mark.parametrize("shape", [(96, 1, 128), (24, 128), (5, 3)])
def test_group_gather_bf16(interpret, stride, shape):
    """16-bit blocks travel in their own dtype, bit for bit (finite values:
    interpret mode may canonicalize NaN payloads)."""
    g = N // stride
    vals = np.random.default_rng(stride).standard_normal((N, *shape), np.float32)
    xs = jax.numpy.asarray(vals).astype(jax.numpy.bfloat16)
    bits = np.asarray(jax.lax.bitcast_convert_type(xs, jax.numpy.uint16))
    out = _run(xs.reshape(N * shape[0], *shape[1:]), stride, True)
    assert out.dtype == jax.numpy.bfloat16
    out = jax.lax.bitcast_convert_type(jax.numpy.asarray(out), jax.numpy.uint16)
    out = np.asarray(out).reshape(N, g * shape[0], *shape[1:])
    for r in range(N):
        members = [r % stride + j * stride for j in range(g)]
        want = np.concatenate([bits[m] for m in members])
        np.testing.assert_array_equal(out[r], want)


@pytest.mark.parametrize("stride", [2, 4])
@pytest.mark.parametrize("shape", [(16, 1), (3, 5, 2), (96, 32)])
@pytest.mark.parametrize("dtype", [np.int32, "bf16"])
def test_group_all_to_all(interpret, stride, shape, dtype):
    g = N // stride
    xs = np.arange(N * g * np.prod(shape), dtype=np.int32).reshape(N, g, *shape)
    if dtype == "bf16":  # integers below 256: exact in bf16
        xs = jax.numpy.asarray(xs % 251).astype(jax.numpy.bfloat16)
    out = _run(xs.reshape(N * g, *shape), stride, False).reshape(N, g, *shape)
    xs = np.asarray(xs, np.float32) if dtype == "bf16" else xs
    out = np.asarray(out, np.float32) if dtype == "bf16" else out
    for r in range(N):
        a, b = divmod(r, stride)
        for j in range(g):
            np.testing.assert_array_equal(out[r, j], xs[b + j * stride, a])


@pytest.mark.parametrize("dcp", [2, 4])
def test_index_split_exchange_matches_gather(interpret, dcp):
    """The index-split decode path's two exchanges (ops/msa.py): the group
    gather of the index queries and the group all-to-all of the part
    candidates give what the all-gathers and their selections gave. The path
    takes them with one index head per rank replicated over its DCP group,
    hence one KV head per rank."""
    from vllm_torchtpu.models.minimax_m3.kernels import msa_dcp

    T, D, topk, lanes, kv_heads = 24, 128, 4, N // dcp, 1
    rng = np.random.default_rng(dcp)
    # Index queries: rank r holds head r // dcp (each lane's members alike).
    heads_q = rng.standard_normal((lanes, T, D)).astype(np.float32)
    iq = np.stack([heads_q[r // dcp] for r in range(N)])[:, :, None]  # [N, T, 1, D]
    # The all-gather along dim 1, every dcp-th head.
    want_q = np.concatenate(list(iq), axis=1)[:, ::dcp]
    got = _run(iq.reshape(N * T, 1, D), dcp, True).reshape(N, lanes, T, 1, D)
    for r in range(N):
        np.testing.assert_array_equal(got[r, :, :, 0].transpose(1, 0, 2), want_q)
    # Part candidates: rank r's packed lists [lanes * G, T, 2 * topk].
    H = lanes * kv_heads
    s = -np.sort(-rng.standard_normal((N, H, T, topk)).astype(np.float32), axis=-1)
    b = np.stack([rng.permutation(1000)[:topk] for _ in range(N * H * T)]).reshape(
        N, H, T, topk
    )
    parts = np.concatenate([s, b.astype(np.float32)], axis=-1)
    mine = _run(parts.reshape(N * lanes, kv_heads, T, 2 * topk), dcp, False).reshape(
        N, lanes, kv_heads, T, 2 * topk
    )
    for r in range(N):
        lane, member = divmod(r, dcp)
        old = parts.reshape(lanes, dcp, H, T, 2 * topk)[:, member]
        want = msa_dcp.split_merge(old, lane, kv_heads, topk)
        got = msa_dcp.split_merge(mine[r], 0, kv_heads, topk)
        np.testing.assert_array_equal(np.asarray(got), np.asarray(want))


def _parent(stride, gather, m, w, dtype):
    """A parent kernel holding the exchange as a stage (MKB): own REGULAR barrier semaphore through
    BARRIER_OVERRIDE, local work between start and finish."""
    g = N // stride
    parts = kernel.group_parts(N, stride, gather)

    def body(rank_ref, x_ref, out_ref, y_ref, send, recv, bar):
        kernel.BARRIER_OVERRIDE[0] = bar
        try:
            sends = parts.start(rank_ref, x_ref, out_ref, send, recv)
        finally:
            kernel.BARRIER_OVERRIDE[0] = None
        y_ref[...] = x_ref[...] * 2 if gather else x_ref[0] * 2  # local work under the copies
        parts.finish(rank_ref, out_ref, recv, sends)

    vmem = pl.BlockSpec(memory_space=pltpu.VMEM)
    xshape = (m, w) if gather else (g, m, w)
    call = pl.pallas_call(
        body,
        out_shape=(jax.ShapeDtypeStruct((g, m, w), dtype), jax.ShapeDtypeStruct((m, w), dtype)),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1, in_specs=[vmem], out_specs=(vmem, vmem),
            scratch_shapes=[*parts.scratch, pltpu.SemaphoreType.REGULAR]),
        compiler_params=pltpu.CompilerParams(collective_id=parts.collective_id),
        interpret=pltpu.InterpretParams(),
    )
    return call, xshape


@pytest.mark.parametrize("gather", [True, False])
@pytest.mark.parametrize("stride", [2, 4])
def test_group_parts_stage(interpret, stride, gather):
    """group_parts start / local work / finish in a parent kernel = the served group_exchange, bit for bit."""
    g, m, w = N // stride, 32, 128
    call, xshape = _parent(stride, gather, m, w, jnp.bfloat16)
    vals = np.random.default_rng(7 + stride).standard_normal((N, *xshape), np.float32)
    xs = jnp.asarray(vals).astype(jnp.bfloat16)
    mesh = Mesh(np.array(jax.devices()[:N]), ("x",))
    ranks = np.arange(N, dtype=np.int32).reshape(N, 1)
    f = jax.shard_map(lambda x, r: call(r.reshape(1), x[0]), mesh=mesh, in_specs=(P("x"), P("x")),
                      out_specs=(P("x"), P("x")), check_vma=False)
    out, y = jax.jit(f)(xs, ranks)
    want = _run(xs.reshape(N * xshape[0], *xshape[1:]), stride, gather)
    bits = lambda a: np.asarray(jax.lax.bitcast_convert_type(jnp.asarray(a), jnp.uint16))  # noqa: E731
    np.testing.assert_array_equal(bits(out).reshape(-1), bits(want).reshape(-1))
    local = xs * 2 if gather else xs[:, 0] * 2
    np.testing.assert_array_equal(bits(y).reshape(-1), bits(local).reshape(-1))
