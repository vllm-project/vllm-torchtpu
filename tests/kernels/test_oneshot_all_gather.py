# SPDX-License-Identifier: Apache-2.0
"""``oneshot_all_gather`` on a TPU mesh: bit-identical to ``lax.all_gather``
at row counts off the sublane tile, lane widths off the lane tile, and when
called back to back in one program (the case its single barrier must hold
across). Run on a TPU host with at least 2 cores."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import lax
from jax.sharding import Mesh
from jax.sharding import PartitionSpec as P

from vllm_torchtpu.kernels.collectives.oneshot_all_gather import oneshot_all_gather


def _mesh():
    devices = [d for d in jax.devices() if d.platform == "tpu"]
    if len(devices) < 2:
        pytest.skip(f"needs 2 TPU cores, found {len(devices)}")
    n = 8 if len(devices) >= 8 else 2
    return Mesh(np.asarray(devices[:n]), ("tp",))


@pytest.mark.multichip
@pytest.mark.parametrize("shape", [(8, 131), (5, 131), (16, 128), (3, 7), (24, 300)])
@pytest.mark.parametrize("dtype", [jnp.int32, jnp.bfloat16])
def test_matches_xla_all_gather(shape, dtype):
    mesh = _mesh()
    n = mesh.size
    x = jnp.asarray(np.random.default_rng(0).integers(-(2**15), 2**15, (n, *shape)))
    x = (x.astype(jnp.int16).view(jnp.bfloat16) if dtype == jnp.bfloat16 else x).astype(
        dtype
    )

    def body(a):
        a = a[0]
        first = oneshot_all_gather(a, "tp", n)
        # A second call ordered after the first: every rank re-enters the kernel.
        again, _ = lax.optimization_barrier((a, first))
        second = oneshot_all_gather(again, "tp", n)
        return first[None], second[None], lax.all_gather(a, "tp")[None]

    run = jax.jit(
        jax.shard_map(
            body, mesh=mesh, in_specs=P("tp"), out_specs=(P("tp"),) * 3, check_vma=False
        )
    )
    first, second, want = (np.asarray(o) for o in run(x))
    bits = np.int16 if dtype == jnp.bfloat16 else np.int32
    np.testing.assert_array_equal(first.view(bits), want.view(bits))
    np.testing.assert_array_equal(second.view(bits), want.view(bits))
