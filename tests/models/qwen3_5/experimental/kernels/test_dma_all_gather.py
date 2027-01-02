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
"""One-shot DMA all-gather kernel against XLA's all-gather: bitwise, back to
back, and with a late member; a member count other than the axis size raises,
and the kernel takes the barrier semaphore it is given.

The kernel runs natively on 8 TPU devices (the `multichip` marker), and in
Pallas' TPU interpret mode, which emulates the remote DMAs and semaphores, on
8 CPU devices in a child process with JAX_PLATFORMS=cpu: the host device count
is fixed when JAX starts its CPU backend, and on a TPU host this process holds
the chips.
"""

import os
import subprocess
import sys

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from jax.sharding import Mesh
from jax.sharding import PartitionSpec as P

from vllm_torchtpu.models.qwen3_5.experimental.kernels.dma_all_gather import (
    dma_all_gather,
)

_SPEC = P("dp", "tp")
# Words a packed route can take at the edges: zero, -1, 1, the int32 extremes,
# the empty route (expert id -1, weight +0.0) and expert 32767 with weight +0.0.
_EDGES = np.array([0, -1, 1, -(2**31), 2**31 - 1, -1 << 16, 0x7FFF0000], np.int32)
# Odd int32 multiplier that makes each call's input depend on the call index.
_MIX = -1640531535


def _mesh(dp, tp):
    devices = sorted(jax.devices(), key=lambda d: d.id)[:8]
    return Mesh(np.asarray(devices).reshape(dp, tp), ("dp", "tp"))


def _blocks(seed, dp, tp, shape):
    rng = np.random.default_rng(seed)
    x = rng.integers(-(2**31), 2**31 - 1, size=(dp, tp) + shape, dtype=np.int32)
    x.reshape(-1)[: len(_EDGES)] = _EDGES
    return x


def _expected(x, axis):
    """Per rank (d, t): the blocks of its group along ``axis``, in order."""
    dp, tp = x.shape[:2]
    out = np.empty((dp, tp, x.shape[0 if axis == "dp" else 1]) + x.shape[2:], x.dtype)
    for d in range(dp):
        for t in range(tp):
            out[d, t] = x[:, t] if axis == "dp" else x[d, :]
    return out


def _gather_both(mesh, axis, x, interpret=False):
    """dma_all_gather and lax.all_gather of every rank's block in one program."""
    n = mesh.shape[axis]

    def body(a):
        a = a[0, 0]
        got = dma_all_gather(
            a, axis=axis, num_members=n, collective_id=0, interpret=interpret
        )
        return got[None, None], lax.all_gather(a, axis)[None, None]

    fn = jax.shard_map(
        body, mesh=mesh, in_specs=(_SPEC,), out_specs=(_SPEC, _SPEC), check_vma=False
    )
    got, ref = jax.jit(fn)(jnp.asarray(x))
    return np.asarray(got), np.asarray(ref)


def _hold(delay_ns, x):
    """``x`` unchanged, after this rank waits ``delay_ns[0]`` ns: a late member."""

    def kernel(delay_ref, x_hbm, o_hbm, sem):
        @pl.when(delay_ref[0] > 0)
        def _():
            pl.delay(delay_ref[0])

        copy = pltpu.make_async_copy(x_hbm, o_hbm, sem.at[0])
        copy.start()
        copy.wait()

    space = pl.BlockSpec(memory_space=pl.ANY)
    return pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct(x.shape, x.dtype),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(1,),
            in_specs=[space],
            out_specs=space,
            scratch_shapes=[pltpu.SemaphoreType.DMA((1,))],
        ),
    )(delay_ns, x)


def _chain(mesh, axis, x, *, calls, late_ns, interpret=False):
    """``calls`` back-to-back gathers: call ``i`` gathers every member's block,
    and member ``m`` takes block ``(m + i + 1) % n`` mixed with ``i`` and ``m``
    as its next block. With ``late_ns``, member ``i % n`` enters call ``i``
    that much later than the others."""
    n = mesh.shape[axis]

    def body(a):
        me = lax.axis_index(axis)

        def step(i, block):
            if late_ns:
                hold = jnp.where(lax.rem(i, n) == me, late_ns, 0)
                block = _hold(hold.astype(jnp.int32)[None], block)
            got = dma_all_gather(
                block, axis=axis, num_members=n, collective_id=0, interpret=interpret
            )
            nxt = lax.dynamic_index_in_dim(got, lax.rem(me + i + 1, n), keepdims=False)
            return nxt ^ (i * jnp.int32(_MIX) + me)

        return lax.fori_loop(0, calls, step, a[0, 0])[None, None]

    fn = jax.shard_map(
        body, mesh=mesh, in_specs=(_SPEC,), out_specs=_SPEC, check_vma=False
    )
    return np.asarray(jax.jit(fn)(jnp.asarray(x)))


def _chain_reference(x, axis, calls):
    """`_chain` on the host, per gather group."""
    blocks = x.view(np.uint32).copy()
    if axis == "tp":
        blocks = blocks.transpose(1, 0, *range(2, x.ndim))
    n = blocks.shape[0]
    for i in range(calls):
        prev = blocks.copy()
        for m in range(n):
            mix = np.uint32((i * _MIX + m) & 0xFFFFFFFF)
            blocks[m] = prev[(m + i + 1) % n] ^ mix
    if axis == "tp":
        blocks = blocks.transpose(1, 0, *range(2, x.ndim))
    return blocks.view(np.int32)


def _require_eight_tpu_devices():
    devices = jax.devices()
    if devices[0].platform != "tpu" or len(devices) < 8:
        pytest.skip("needs 8 TPU devices")


@pytest.mark.timeout(900, method="thread")
@pytest.mark.multichip
@pytest.mark.parametrize(
    "dp,tp,axis", [(8, 1, "dp"), (4, 2, "dp"), (2, 4, "dp"), (2, 4, "tp")]
)
@pytest.mark.parametrize("shape", [(10, 112), (10, 28), (10, 136), (3, 5)])
def test_matches_xla_all_gather(dp, tp, axis, shape):
    _require_eight_tpu_devices()
    x = _blocks(dp * 100 + shape[1], dp, tp, shape)
    got, ref = _gather_both(_mesh(dp, tp), axis, x)
    np.testing.assert_array_equal(ref, _expected(x, axis))
    np.testing.assert_array_equal(got, ref)


@pytest.mark.timeout(900, method="thread")
@pytest.mark.multichip
@pytest.mark.parametrize("dp,tp,axis", [(8, 1, "dp"), (4, 2, "dp"), (2, 4, "tp")])
@pytest.mark.parametrize("late_ns", [0, 10_000])
def test_back_to_back_calls_with_a_late_member(dp, tp, axis, late_ns):
    """64 chained calls, each member's next block taken from its own call's
    output: a block landing in the wrong call or slot changes the result."""
    _require_eight_tpu_devices()
    x = _blocks(7 + dp, dp, tp, (10, 112))
    got = _chain(_mesh(dp, tp), axis, x, calls=64, late_ns=late_ns)
    np.testing.assert_array_equal(got, _chain_reference(x, axis, 64))


_DEVICE_COUNT_FLAG = "--xla_force_host_platform_device_count"


def _interpret_case(dp, tp, axis):
    """The interpreted kernel against XLA's all-gather on 8 CPU devices."""
    x = _blocks(dp, dp, tp, (10, 28))
    mesh = _mesh(dp, tp)
    got, ref = _gather_both(mesh, axis, x, interpret=True)
    np.testing.assert_array_equal(ref, _expected(x, axis))
    np.testing.assert_array_equal(got, ref)
    chained = _chain(mesh, axis, x, calls=3, late_ns=0, interpret=True)
    np.testing.assert_array_equal(chained, _chain_reference(x, axis, 3))


def _run_in_cpu_child(dp, tp, axis):
    """Run `_interpret_case` in a child process with 8 CPU devices."""
    flags = [
        f
        for f in os.environ.get("XLA_FLAGS", "").split()
        if not f.startswith(_DEVICE_COUNT_FLAG)
    ]
    env = dict(
        os.environ,
        JAX_PLATFORMS="cpu",
        XLA_FLAGS=" ".join([*flags, f"{_DEVICE_COUNT_FLAG}=8"]),
    )
    proc = subprocess.run(
        [sys.executable, __file__, str(dp), str(tp), axis],
        env=env,
        capture_output=True,
        text=True,
        timeout=540,
    )
    assert proc.returncode == 0, proc.stdout[-3000:] + proc.stderr[-5000:]


@pytest.mark.parametrize("dp,tp,axis", [(8, 1, "dp"), (2, 4, "dp"), (2, 4, "tp")])
def test_interpret_matches_xla_all_gather(dp, tp, axis):
    _run_in_cpu_child(dp, tp, axis)


@pytest.mark.multichip
def test_one_member_needs_no_kernel():
    if len(jax.devices()) < 8:
        pytest.skip("needs 8 devices")
    x = _blocks(1, 1, 8, (10, 28))
    mesh = _mesh(1, 8)
    got, ref = _gather_both(mesh, "dp", x)
    np.testing.assert_array_equal(got, ref)
    gather = jax.shard_map(
        lambda a: dma_all_gather(a[0, 0], axis="dp", num_members=1, collective_id=0)[
            None, None
        ],
        mesh=mesh,
        in_specs=(_SPEC,),
        out_specs=_SPEC,
        check_vma=False,
    )
    # A kernel lowers to a tpu_custom_call.
    assert "tpu_custom_call" not in jax.jit(gather).lower(jnp.asarray(x)).as_text()


@pytest.mark.parametrize("axis,num_members", [("dp", 1), ("dp", 4), ("tp", 2)])
def test_member_count_other_than_the_axis_size_raises(axis, num_members):
    """On a (dp 2, tp 4) mesh, a ``num_members`` below or above the size of
    ``axis`` raises when the gather is traced."""
    sizes = {"dp": 2, "tp": 4}
    mesh = jax.sharding.AbstractMesh(tuple(sizes.values()), tuple(sizes))

    def body(a):
        got = dma_all_gather(
            a[0, 0], axis=axis, num_members=num_members, collective_id=0, interpret=True
        )
        return got[None, None]

    fn = jax.shard_map(
        body, mesh=mesh, in_specs=(_SPEC,), out_specs=_SPEC, check_vma=False
    )
    message = f"num_members={num_members}, but mesh axis '{axis}' has {sizes[axis]}"
    arg = jax.ShapeDtypeStruct(
        (2, 4, 10, 28), jnp.int32, sharding=jax.sharding.NamedSharding(mesh, _SPEC)
    )
    with pytest.raises(ValueError, match=message):
        jax.jit(fn).trace(arg)


def _pallas_calls(jaxpr):
    """The pallas_call equations of a jaxpr, nested jaxprs included."""
    for eqn in jaxpr.eqns:
        if eqn.primitive.name == "pallas_call":
            yield eqn
        for value in eqn.params.values():
            for sub in value if isinstance(value, (list, tuple)) else (value,):
                # A closed jaxpr carries its jaxpr; a jaxpr carries equations.
                sub = getattr(sub, "jaxpr", sub)
                if hasattr(sub, "eqns"):
                    yield from _pallas_calls(sub)


@pytest.mark.parametrize("collective_id", [2, 6])
def test_kernel_barrier_is_the_given_collective_id(collective_id):
    """Traced on a (dp 2, tp 4) mesh, the gather's one kernel takes the
    ``collective_id`` it is given as its barrier semaphore."""
    sizes = {"dp": 2, "tp": 4}
    mesh = jax.sharding.AbstractMesh(tuple(sizes.values()), tuple(sizes))

    def body(a):
        got = dma_all_gather(
            a[0, 0],
            axis="tp",
            num_members=4,
            collective_id=collective_id,
            interpret=True,
        )
        return got[None, None]

    fn = jax.shard_map(
        body, mesh=mesh, in_specs=(_SPEC,), out_specs=_SPEC, check_vma=False
    )
    arg = jax.ShapeDtypeStruct(
        (2, 4, 10, 28), jnp.int32, sharding=jax.sharding.NamedSharding(mesh, _SPEC)
    )
    jaxpr = jax.jit(fn).trace(arg).jaxpr.jaxpr
    ids = [eqn.params["compiler_params"].collective_id for eqn in _pallas_calls(jaxpr)]
    assert ids == [collective_id]


if __name__ == "__main__":
    # The child process of _run_in_cpu_child: dp tp axis.
    dp, tp, axis = sys.argv[1:]
    _interpret_case(int(dp), int(tp), axis)
