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
"""`msa_dcp_gather.all_gather` (interpret mode, over 8 CPU devices in a
subprocess) returns `jax.lax.all_gather`'s bits, and its query-head form
`jax.lax.all_gather(q, axis=1, tiled=True)`'s (`msa_dcp_heads._dcp_attend`)."""

import os
import subprocess
import sys

import pytest

ROOT = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
)
KERNEL = os.path.join(
    ROOT, "src/vllm_torchtpu/models/minimax_m3/kernels/msa_dcp_gather.py"
)

_WORKER = r"""
import importlib.util, sys
import jax, jax.numpy as jnp, numpy as np
from jax.sharding import Mesh, PartitionSpec as P

spec = importlib.util.spec_from_file_location("msa_dcp_gather", sys.argv[1])
g = importlib.util.module_from_spec(spec)
spec.loader.exec_module(g)

shape = tuple(int(s) for s in sys.argv[2].split("x"))
dtype = jnp.dtype(sys.argv[3])
dcp = 8
mesh = Mesh(np.array(jax.devices()[:dcp]), ("dcp",))
x = jax.random.normal(jax.random.key(0), (dcp * shape[0], *shape[1:]), jnp.float32)
x = x.astype(dtype)
rank = jnp.arange(dcp, dtype=jnp.int32)
spec = P("dcp")

def run(fn):
    f = jax.shard_map(
        fn, mesh=mesh, in_specs=(spec, spec), out_specs=spec, check_vma=False
    )
    return np.asarray(jax.jit(f)(x, rank).astype(jnp.float32))

ref = run(lambda x, r: jax.lax.all_gather(x, "dcp", axis=0))
got = run(lambda x, r: g.all_gather(x, r[0], axis="dcp", dcp=dcp, interpret=True))
assert got.shape == ref.shape and np.array_equal(got, ref), (got.shape, ref.shape)
if len(shape) == 3:  # query heads [R, Hl, D] -> [R, dcp * Hl, D]
    ref = run(lambda x, r: jax.lax.all_gather(x, "dcp", axis=1, tiled=True))
    got = run(
        lambda x, r: g.all_gather(x, r[0], axis="dcp", dcp=dcp, interpret=True)
        .transpose(1, 0, 2, 3)
        .reshape(x.shape[0], -1, x.shape[2])
    )
    assert got.shape == ref.shape and np.array_equal(got, ref), (got.shape, ref.shape)
print("OK")
"""


@pytest.mark.parametrize(
    "shape,dtype",
    [
        ("1x16x128", "float32"),  # candidates
        ("96x384", "bfloat16"),  # K/V/index-query rows of a Full layer
        ("8x256", "bfloat16"),  # K/V rows of a Shared layer
        ("16x8x128", "bfloat16"),  # query heads
    ],
)
def test_dcp_gather_matches_all_gather(shape, dtype):
    env = dict(
        os.environ,
        JAX_PLATFORMS="cpu",
        XLA_FLAGS="--xla_force_host_platform_device_count=8",
    )
    res = subprocess.run(
        [sys.executable, "-c", _WORKER, KERNEL, shape, dtype],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert res.returncode == 0 and "OK" in res.stdout, res.stderr[-4000:]


def test_token_ranges():
    import importlib.util

    spec = importlib.util.spec_from_file_location("msa_dcp_gather", KERNEL)
    g = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(g)
    assert g.token_ranges("") == {}
    assert g.token_ranges("rows = 352-512, q=1-48") == {
        "rows": (352, 512),
        "q": (1, 48),
    }
    for bad in ("kv=1-2", "rows=352", "rows=a-b", "rows=512-352", "q=1-2,q=3-4"):
        with pytest.raises(ValueError):
            g.token_ranges(bad)
