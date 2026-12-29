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
"""The Pallas all-reduce on 8 interpreted CPU devices.

The check runs in a subprocess: the CPU device count is fixed when JAX
starts, and the rest of the session expects one CPU device.
"""

import functools
import os
import subprocess
import sys

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import AbstractDevice, AbstractMesh, NamedSharding
from jax.sharding import PartitionSpec as P

from tests.utils.cost_estimates import kernel_cost_estimates
from vllm_torchtpu.kernels.collectives import all_reduce

_CHECK = """
import functools
import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import Mesh, PartitionSpec as P

from vllm_torchtpu.kernels.collectives import all_reduce

n = 8
mesh = Mesh(np.array(jax.devices()[:n]), ("x",))
# Two-shot splits: 8 column slices, a 2 x 4 grid ([64, 1536] and
# [128, 512]) and a 4 x 2 grid ([128, 256]).
cases = (
    (True, 16, 2048),
    (False, 16, 2048),
    (False, 64, 1536),
    (False, 128, 512),
    (False, 128, 256),
)
assert [all_reduce.two_shot_split(r, c, n) for _, r, c in cases[1:]] == [
    (1, 8),
    (2, 4),
    (2, 4),
    (4, 2),
]
for oneshot, rows, cols in cases:
    x = jax.random.normal(jax.random.key(cols), (n * rows, cols), jnp.float32)
    x = x.astype(jnp.bfloat16)
    total = x.astype(jnp.float32).reshape(n, rows, cols).sum(0)
    want = np.asarray(total.astype(jnp.bfloat16).astype(jnp.float32))
    kernel = functools.partial(
        all_reduce.all_reduce_shard,
        axis_name="x",
        num_devices=n,
        oneshot=oneshot,
        collective_id=0,
        interpret=True,
    )
    run = jax.jit(
        jax.shard_map(
            kernel,
            mesh=mesh,
            in_specs=P("x"),
            out_specs=P("x"),
            check_vma=False,
        )
    )
    got = np.asarray(run(x).astype(jnp.float32)).reshape(n, rows, cols)
    for device in range(n):
        np.testing.assert_array_equal(got[device], want)

# The fused matmul: each device's product rounded as `dense_matmul` rounds
# it with an addend, then summed as the two-shot sums.
nt = (((1,), (1,)), ((), ()))
for rows, k, cols in ((16, 256, 2048), (64, 128, 1536)):
    x = jax.random.normal(jax.random.key(1), (n, rows, k), jnp.float32)
    w = jax.random.normal(jax.random.key(2), (cols, k), jnp.float32) / 16
    addend = jax.random.normal(jax.random.key(3), (n, rows, cols), jnp.float32)
    x, w, addend = (a.astype(jnp.bfloat16) for a in (x, w, addend))
    total = 0
    for device in range(n):
        product = jax.lax.dot_general(
            x[device], w, nt, preferred_element_type=jnp.float32
        ).astype(jnp.bfloat16)
        each = product.astype(jnp.float32) + addend[device].astype(jnp.float32)
        total = total + each.astype(jnp.bfloat16).astype(jnp.float32)
    want = np.asarray(total.astype(jnp.bfloat16).astype(jnp.float32))
    kernel = functools.partial(
        all_reduce.matmul_all_reduce_shard,
        axis_name="x",
        num_devices=n,
        collective_id=0,
        interpret=True,
    )
    run = jax.jit(
        jax.shard_map(
            kernel,
            mesh=mesh,
            in_specs=(P("x"), P(), P("x")),
            out_specs=P("x"),
            check_vma=False,
        )
    )
    got = run(x.reshape(n * rows, k), w, addend.reshape(n * rows, cols))
    got = np.asarray(got.astype(jnp.float32)).reshape(n, rows, cols)
    for device in range(n):
        np.testing.assert_array_equal(got[device], want)

# The ring in the link order of a 2 x 4 grid of devices (not mesh order).
# Its layouts: [32, 2048] in 16 column blocks of 2 row pieces, [32, 8192] in
# 16 column blocks of 4 column pieces, [64, 1536] in 4 x 4 blocks and
# [256, 384] in 16 row blocks, unsplit.
# With a 400 KiB VMEM budget, [64, 2048] is reduced in 2 row chunks and
# [64, 4096] in 4, one ring pass each.
ring = (0, 2, 4, 6, 7, 5, 3, 1)
budget = all_reduce.ring_vmem_budget()
small = 400 * 1024
ring_cases = (
    (32, 2048, budget),
    (32, 8192, budget),
    (64, 1536, budget),
    (256, 384, budget),
    (64, 2048, small),
    (64, 4096, small),
)
assert [all_reduce.ring_layout(r, c, n) for r, c, _ in ring_cases[:4]] == [
    (1, 16, 16, 128, 2),
    (1, 16, 32, 128, 4),
    (4, 4, 16, 384, 1),
    (16, 1, 16, 384, 1),
]
chunks = [all_reduce.ring_chunks(r, c, n, 2, b) for r, c, b in ring_cases]
assert chunks == [1, 1, 1, 1, 2, 4], chunks
for rows, cols, vmem_budget in ring_cases:
    x = jax.random.normal(jax.random.key(rows), (n * rows, cols), jnp.float32)
    x = x.astype(jnp.bfloat16)
    want = np.asarray(x.astype(jnp.float32).reshape(n, rows, cols).sum(0))
    kernel = functools.partial(
        all_reduce.all_reduce_ring_shard,
        axis_name="x",
        num_devices=n,
        ring=ring,
        collective_id=0,
        vmem_budget=vmem_budget,
        interpret=True,
    )
    run = jax.jit(
        jax.shard_map(
            kernel, mesh=mesh, in_specs=P("x"), out_specs=P("x"), check_vma=False
        )
    )
    got = np.asarray(run(x).astype(jnp.float32)).reshape(n, rows, cols)
    for device in range(n):
        np.testing.assert_array_equal(got[device], got[0])
    # Rounded to bf16 at each of the 7 hops, as XLA's ring all-reduce is.
    np.testing.assert_allclose(got[0], want, rtol=0, atol=0.02 * np.abs(want).max())
"""


_CHECK_ROWS = """
import functools
import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from jax.sharding import Mesh, PartitionSpec as P

from vllm_torchtpu.kernels.collectives import all_reduce

n = 8
mesh = Mesh(np.array(jax.devices()[:n]), ("x",))
ring = (0, 2, 4, 6, 7, 5, 3, 1)
# Row blocks of 16 rows unsplit, of 32 rows in 8 column pieces and of 64
# rows in 4 row pieces.
cases = ((256, 384), (512, 1024), (1024, 256))
assert [all_reduce.ring_rows_layout(r, c, n) for r, c in cases] == [
    (16, 1, 16, 384, 1),
    (16, 1, 32, 128, 8),
    (16, 1, 16, 256, 4),
]
assert all_reduce.ring_rows_layout(128, 384, n) is None


def shard(kernel, **kw):
    fn = functools.partial(kernel, axis_name="x", num_devices=n, ring=ring, **kw)
    return jax.jit(
        jax.shard_map(fn, mesh=mesh, in_specs=P("x"), out_specs=P("x"), check_vma=False)
    )


scatter = shard(all_reduce.reduce_scatter_ring_shard, collective_id=0, interpret=True)
gather = shard(all_reduce.all_gather_ring_shard, collective_id=1, interpret=True)
take = shard(all_reduce.take_ring_rows, interpret=True)


def gather_rider(x, rider):
    return all_reduce.all_gather_ring_shard(
        x, "x", n, ring=ring, collective_id=2, interpret=True, rider=rider
    )


pair = jax.jit(
    jax.shard_map(
        gather_rider,
        mesh=mesh,
        in_specs=(P("x"), P("x")),
        out_specs=(P("x"), P("x")),
        check_vma=False,
    )
)
for rows, cols in cases:
    x = jax.random.normal(jax.random.key(rows), (n * rows, cols), jnp.float32)
    x = x.astype(jnp.bfloat16)
    want = np.asarray(x.astype(jnp.float32).reshape(n, rows, cols).sum(0))
    height = rows // (2 * n)
    parts = np.asarray(scatter(x).astype(jnp.float32)).reshape(n, 2 * height, cols)
    whole = gather(scatter(x))
    gathered = np.asarray(whole.astype(jnp.float32)).reshape(n, rows, cols)
    taken = np.asarray(take(whole).astype(jnp.float32)).reshape(n, 2 * height, cols)
    for device in range(n):
        pos = ring.index(device)
        blocks = ((pos + 1) % n, n + (pos - 1) % n)
        mine = np.concatenate([want[b * height : (b + 1) * height] for b in blocks])
        # Rounded to bf16 at each of the 7 hops.
        np.testing.assert_allclose(
            parts[device], mine, rtol=0, atol=0.02 * np.abs(want).max()
        )
        np.testing.assert_array_equal(gathered[device], gathered[0])
        for i, b in enumerate(blocks):
            np.testing.assert_array_equal(
                gathered[device][b * height : (b + 1) * height],
                parts[device][i * height : (i + 1) * height],
            )
        np.testing.assert_array_equal(taken[device], parts[device])
    # A rider of the same rows (int32 bits) rides the gather's ring steps.
    rider = jax.random.randint(
        jax.random.key(cols), (rows, 128), -(2**31), 2**31 - 1, jnp.int32
    )
    with_rider, gathered_rider = pair(scatter(x), rider)
    np.testing.assert_array_equal(np.asarray(with_rider), np.asarray(whole))
    gathered_rider = np.asarray(gathered_rider).reshape(n, rows, 128)
    local = np.asarray(rider).reshape(n, 2 * height, 128)
    for device in range(n):
        pos = ring.index(device)
        for i, b in enumerate(((pos + 1) % n, n + (pos - 1) % n)):
            mine = local[device][i * height : (i + 1) * height]
            for viewer in range(n):
                np.testing.assert_array_equal(
                    gathered_rider[viewer][b * height : (b + 1) * height], mine
                )


# The reduce-scatter of 2 * x, computed in the ring's kernel two row blocks
# at a time from x in HBM.
def doubled_scatter(x):
    rows, cols = x.shape
    block = rows // (2 * n)

    def copies(x_hbm, buf0, buf1, sems, starts, slot):
        for i, start in enumerate(starts):
            yield pltpu.make_async_copy(
                x_hbm.at[pl.ds(start, block)],
                (buf0, buf1)[slot].at[pl.ds(i * block, block)],
                sems.at[slot, i],
            )

    def load(*refs, starts, slot):
        for copy in copies(*refs, starts, slot):
            copy.start()

    def prepare(*refs, starts, slot):
        for copy in copies(*refs, starts, slot):
            copy.wait()

    def finish(*refs, slot, out):
        rows_in = (refs[1], refs[2])[slot][...].astype(jnp.float32)
        out[...] = (2 * rows_in).astype(out.dtype)

    return all_reduce.produce_reduce_scatter_ring_shard(
        load,
        prepare,
        finish,
        (x,),
        (pl.BlockSpec(memory_space=pltpu.HBM),),
        jax.ShapeDtypeStruct(x.shape, x.dtype),
        axis_name="x",
        num_devices=n,
        ring=ring,
        collective_id=3,
        cost_estimate=pl.CostEstimate(flops=0, transcendentals=0, bytes_accessed=0),
        name="doubled_scatter",
        scratch_shapes=[pltpu.VMEM((2 * block, cols), x.dtype)] * 2
        + [pltpu.SemaphoreType.DMA((2, 2))],
        interpret=True,
    )


produced = jax.jit(
    jax.shard_map(
        doubled_scatter, mesh=mesh, in_specs=P("x"), out_specs=P("x"), check_vma=False
    )
)
for rows, cols in cases:
    x = jax.random.normal(jax.random.key(rows + 1), (n * rows, cols), jnp.float32)
    x = x.astype(jnp.bfloat16)
    np.testing.assert_array_equal(
        np.asarray(produced(x).astype(jnp.float32)),
        np.asarray(scatter(2 * x).astype(jnp.float32)),
    )
"""


def _run_on_cpu_devices(script: str) -> None:
    env = {
        **os.environ,
        "JAX_PLATFORMS": "cpu",
        "XLA_FLAGS": "--xla_force_host_platform_device_count=8",
    }
    result = subprocess.run(
        [sys.executable, "-c", script],
        env=env,
        capture_output=True,
        text=True,
        timeout=900,
    )
    assert result.returncode == 0, result.stderr[-4000:]


@pytest.mark.timeout(900)
def test_ring_reduce_scatter_and_all_gather_split_whole_rows():
    """Each device's reduce-scatter rows are its two blocks of the sum; the
    all-gather puts every device's rows back in place on all of them, with a
    rider tensor's rows too, and `take_ring_rows` takes the same rows. A
    reduce-scatter whose kernel computes its input as the ring goes
    (`produce_reduce_scatter_ring_shard`) gives the same rows bit for
    bit."""
    _run_on_cpu_devices(_CHECK_ROWS)


@pytest.mark.parametrize(
    "device_kind, expected",
    [("TPU v6 lite", 48 * 1024 * 1024), ("TPU7x", 24 * 1024 * 1024)],
)
def test_ring_vmem_budget_follows_the_chip(device_kind, expected):
    """3/8 of the chip's VMEM: 48 MiB of a v6e's 128 MiB, 24 MiB of a 7x's
    64 MiB. A host with no TPU plans with a v6e's VMEM."""
    tpu = AbstractDevice(device_kind, 1, "tpu")
    mesh = AbstractMesh((), (), (), abstract_device=tpu)
    with jax.sharding.use_abstract_mesh(mesh):
        assert all_reduce.ring_vmem_budget() == expected
        # The default budget is the chip's: [1024, 15360] bf16 on 8 devices
        # needs 82.5 MiB of buffers unsplit.
        assert all_reduce.ring_chunks(1024, 15360, 8, 2) == all_reduce.ring_chunks(
            1024, 15360, 8, 2, expected
        )
    if jax.default_backend() != "tpu":
        assert all_reduce.ring_vmem_budget() == 48 * 1024 * 1024


@pytest.mark.timeout(900)
def test_all_reduce_matches_sum():
    env = {
        **os.environ,
        "JAX_PLATFORMS": "cpu",
        "XLA_FLAGS": "--xla_force_host_platform_device_count=8",
    }
    result = subprocess.run(
        [sys.executable, "-c", _CHECK],
        env=env,
        capture_output=True,
        text=True,
        timeout=900,
    )
    assert result.returncode == 0, result.stderr[-4000:]


@pytest.mark.parametrize(
    ("kernel", "name", "sends", "summed", "reads"),
    [
        # The whole tensor to each of the 7 others, all of it summed.
        (dict(oneshot=True), "all_reduce_oneshot", 7, 1, 8),
        # 7/8 of it out to scatter and again to gather, 1/8 of it summed.
        (dict(oneshot=False), "all_reduce_twoshot", 7 / 4, 1 / 8, 1),
        (dict(ring=(0, 2, 4, 6, 7, 5, 3, 1)), "all_reduce_ring", 7 / 4, 1 / 8, 1),
    ],
)
def test_all_reduce_estimates_its_sends(kernel, name, sends, summed, reads):
    """Lowered for 8 TPU chips on any backend: an abstract mesh."""
    n, rows, cols = 8, 16, 2048
    fn = all_reduce.all_reduce_shard if "oneshot" in kernel else None
    fn = functools.partial(
        fn or all_reduce.all_reduce_ring_shard,
        axis_name="x",
        num_devices=n,
        collective_id=0,
        **kernel,
    )
    tpu = AbstractDevice("TPU v6 lite", n, "tpu")
    mesh = AbstractMesh((n,), ("x",), abstract_device=tpu)
    x = jax.ShapeDtypeStruct(
        (n * rows, cols), jnp.bfloat16, sharding=NamedSharding(mesh, P("x"))
    )
    run = jax.shard_map(
        fn, mesh=mesh, in_specs=P("x"), out_specs=P("x"), check_vma=False
    )
    got = kernel_cost_estimates(run, x, mesh=mesh)[name]
    size = rows * cols  # one device's tensor
    assert got["flops"] == round((n - 1) * summed * size)
    assert got["remote_bytes_transferred"] == round(sends * 2 * size)
    assert got["bytes_accessed"] == (reads + 1) * 2 * size


def test_matmul_all_reduce_estimates_its_matmul_and_sends():
    """Lowered for 8 TPU chips on any backend: an abstract mesh."""
    n, rows, k, cols = 8, 16, 256, 2048
    tpu = AbstractDevice("TPU v6 lite", n, "tpu")
    mesh = AbstractMesh((n,), ("x",), abstract_device=tpu)

    def operand(shape, spec):
        return jax.ShapeDtypeStruct(
            shape, jnp.bfloat16, sharding=NamedSharding(mesh, spec)
        )

    run = jax.shard_map(
        functools.partial(
            all_reduce.matmul_all_reduce_shard,
            axis_name="x",
            num_devices=n,
            collective_id=0,
        ),
        mesh=mesh,
        in_specs=(P("x"), P(), P("x")),
        out_specs=P("x"),
        check_vma=False,
    )
    args = (
        operand((n * rows, k), P("x")),
        operand((cols, k), P()),
        operand((n * rows, cols), P("x")),
    )
    got = kernel_cost_estimates(run, *args, mesh=mesh)["matmul_all_reduce_twoshot"]
    size = rows * cols  # one device's product
    # The matmul and the addend, then 1/8 of the product summed 8 ways.
    assert got["flops"] == 2 * rows * k * cols + size + (n - 1) * size // n
    assert got["remote_bytes_transferred"] == 2 * (n - 1) * 2 * size // n
    assert got["bytes_accessed"] == 2 * (rows * k + cols * k + 2 * size)


@pytest.mark.multichip
@pytest.mark.parametrize("rows", [16, 128])
def test_matmul_all_reduce_matches_the_matmul_then_the_all_reduce(rows):
    """On 8 TPU chips, bit for bit what `dense_matmul` with the addend and
    then `all_reduce_shard` give."""
    devices = jax.devices()
    if len(devices) < 8 or devices[0].platform != "tpu":
        pytest.skip("needs 8 TPU chips")
    from jax.sharding import Mesh

    from vllm_torchtpu.kernels import dense_matmul

    n, k, cols = 8, 1536, 3072
    mesh = Mesh(np.array(devices[:n]), ("x",))
    keys = jax.random.split(jax.random.key(0), 3)
    x = jax.random.normal(keys[0], (n * rows, k), jnp.bfloat16)
    w = jax.random.normal(keys[1], (cols, k), jnp.bfloat16) / 32
    addend = jax.random.normal(keys[2], (n * rows, cols), jnp.bfloat16)
    common = dict(axis_name="x", num_devices=n, collective_id=0)

    def separate(x, w, addend):
        product = dense_matmul.dense_matmul(x, w, addend)
        return all_reduce.all_reduce_shard(product, oneshot=False, **common)

    def fused(x, w, addend):
        return all_reduce.matmul_all_reduce_shard(x, w, addend, **common)

    def run(fn):
        mapped = jax.shard_map(
            fn,
            mesh=mesh,
            in_specs=(P("x"), P(), P("x")),
            out_specs=P("x"),
            check_vma=False,
        )
        return np.asarray(jax.jit(mapped)(x, w, addend).astype(jnp.float32))

    want = run(separate)
    np.testing.assert_array_equal(run(fused), want)
