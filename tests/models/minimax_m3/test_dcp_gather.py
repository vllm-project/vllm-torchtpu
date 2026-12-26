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
`jax.lax.all_gather(q, axis=1, tiled=True)`'s (`msa_dcp_heads._dcp_attend`);
`all_gather_many` returns each operand's gather from one call (the K/V rows
and the query heads of TPU_MINIMAX_M3_DCP_PALLAS_GATHER "kvq", the candidates
and the query heads of "qcand"); both return
the same bits through chip partners (`chip_peers`) on shuffled 4-chip x
2-core mesh orders. The landed collectives take the buffers `rendezvous`
makes for them (traced: interpret mode has no semaphore outputs)."""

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

_MANY_WORKER = r"""
import importlib.util, sys
import jax, jax.numpy as jnp, numpy as np
from jax.sharding import Mesh, PartitionSpec as P

spec = importlib.util.spec_from_file_location("msa_dcp_gather", sys.argv[1])
g = importlib.util.module_from_spec(spec)
spec.loader.exec_module(g)

dcp = 8
mesh = Mesh(np.array(jax.devices()[:dcp]), ("dcp",))
first = tuple(int(s) for s in sys.argv[3].split("x"))
rows = jax.random.normal(jax.random.key(0), (dcp * first[0], *first[1:]), jnp.float32)
rows = rows.astype(jnp.dtype(sys.argv[4]))
q = jax.random.normal(jax.random.key(1), (dcp * 16, 8, 128), jnp.float32)
q = q.astype(jnp.dtype(sys.argv[2]))
rank = jnp.arange(dcp, dtype=jnp.int32)
spec = P("dcp")

def run(fn):
    f = jax.shard_map(
        fn, mesh=mesh, in_specs=(spec,) * 3, out_specs=(spec, spec), check_vma=False
    )
    return [np.asarray(o.astype(jnp.float32)) for o in jax.jit(f)(rows, q, rank)]

ref = run(
    lambda x, q, r: (
        jax.lax.all_gather(x, "dcp", axis=0),
        jax.lax.all_gather(q, "dcp", axis=1, tiled=True),
    )
)

def many(x, q, r):
    parts, q_parts = g.all_gather_many(
        (x, q), r[0], axis="dcp", dcp=dcp, interpret=True
    )
    return parts, q_parts.transpose(1, 0, 2, 3).reshape(q.shape[0], -1, q.shape[2])

got = run(many)
for a, b in zip(got, ref):
    assert a.shape == b.shape and np.array_equal(a, b), (a.shape, b.shape)
print("OK")
"""

_PARTNERS_WORKER = r"""
import importlib.util, random, sys
import jax, jax.numpy as jnp, numpy as np
from jax.sharding import Mesh, PartitionSpec as P

spec = importlib.util.spec_from_file_location("msa_dcp_gather", sys.argv[1])
g = importlib.util.module_from_spec(spec)
spec.loader.exec_module(g)

class Core:
    def __init__(self, chip, core):
        self.coords, self.core_on_chip = (*chip, 0), core

cores = [Core((x, y), k) for x in range(2) for y in range(2) for k in range(2)]
random.Random(int(sys.argv[2])).shuffle(cores)
peers = g.chip_peers(cores)
dcp = 8
mesh = Mesh(np.array(jax.devices()[:dcp]), ("dcp",))
rows = jax.random.normal(jax.random.key(0), (dcp * 24, 384), jnp.float32)
rows = rows.astype(jnp.bfloat16)
q = jax.random.normal(jax.random.key(1), (dcp * 16, 8, 128), jnp.float32)
q = q.astype(jnp.float8_e4m3fn)
rank = jnp.arange(dcp, dtype=jnp.int32)
spec = P("dcp")

def run(fn, n):
    f = jax.shard_map(
        fn, mesh=mesh, in_specs=(spec,) * 3, out_specs=(spec,) * n, check_vma=False
    )
    return [np.asarray(o.astype(jnp.float32)) for o in jax.jit(f)(rows, q, rank)]

ref = run(
    lambda x, q, r: (
        jax.lax.all_gather(x, "dcp", axis=0),
        jax.lax.all_gather(q, "dcp", axis=0),
    ),
    2,
)
got = run(
    lambda x, q, r: g.all_gather_many(
        (x, q), r[0], axis="dcp", dcp=dcp, peers=peers, interpret=True
    ),
    2,
)
got += run(
    lambda x, q, r: (
        g.all_gather(x, r[0], axis="dcp", dcp=dcp, peers=peers, interpret=True),
    ),
    1,
)
for a, b in zip(got, ref + ref[:1]):
    assert a.shape == b.shape and np.array_equal(a, b), (a.shape, b.shape)
print("OK")
"""


_LANDED_WORKER = r"""
import sys
import jax, jax.numpy as jnp, numpy as np
from jax.sharding import Mesh, PartitionSpec as P
from vllm_torchtpu.models.minimax_m3.kernels import msa_dcp_gather as g

# argv[1] is the kernel file (`_run_worker`); this worker imports the package.
dcp, topk, num_tokens = 8, 16, int(sys.argv[3])
mesh = Mesh(np.array(jax.devices()[:dcp]), ("dcp",))
spec = P("dcp")
cands = jax.ShapeDtypeStruct((dcp * num_tokens, 4 * 2 * topk), jnp.float32)
# The heads ride the candidates as e4m3 (`q_gather_fp8`), else gather as bf16.
q_dtype = jnp.float8_e4m3fn if sys.argv[2] == "qcand" else jnp.bfloat16
q = jax.ShapeDtypeStruct((dcp * num_tokens, 8, 128), q_dtype)
rank = jax.ShapeDtypeStruct((dcp,), jnp.int32)

def landed(c, q, r, wrong=False):
    rides = sys.argv[2] == "qcand"  # the query heads ride the candidates
    shapes, dtypes, sems = g.landing_of((c, q) if rides else (c,), dcp)
    if wrong:
        shapes = ((shapes[0][0] + 1, *shapes[0][1:]), *shapes[1:])
    q, landing = g.rendezvous(q, shapes, dtypes, sems, axis="dcp", dcp=dcp)
    if rides:
        return g.all_gather_many((c, q), r[0], axis="dcp", dcp=dcp, landing=landing)
    q_all = jax.lax.all_gather(q, "dcp", axis=1, tiled=True)
    return g.all_gather(c, r[0], axis="dcp", dcp=dcp, landing=landing), q_all

def trace(wrong):
    f = jax.shard_map(
        lambda c, q, r: landed(c, q, r, wrong),
        mesh=mesh,
        in_specs=(spec,) * 3,
        out_specs=(spec, spec),
        check_vma=False,
    )
    return jax.make_jaxpr(f)(cands, q, rank)

text = str(trace(False))
assert "minimax_m3_msa_dcp_rendezvous" in text, text[:2000]
try:
    trace(True)
except ValueError as e:
    assert "landing" in str(e), e
else:
    raise AssertionError("a landing of the wrong shape was taken")
print("OK")
"""


def _run_worker(worker, *args):
    env = dict(
        os.environ,
        JAX_PLATFORMS="cpu",
        XLA_FLAGS="--xla_force_host_platform_device_count=8",
        PYTHONPATH=os.pathsep.join(
            filter(None, (os.path.join(ROOT, "src"), os.environ.get("PYTHONPATH")))
        ),
    )
    return subprocess.run(
        [sys.executable, "-c", worker, KERNEL, *args],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
    )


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
    res = _run_worker(_WORKER, shape, dtype)
    assert res.returncode == 0 and "OK" in res.stdout, res.stderr[-4000:]


@pytest.mark.parametrize("q_dtype", ["bfloat16", "float8_e4m3fn"])
@pytest.mark.parametrize(
    "first,first_dtype",
    [
        ("4x256", "bfloat16"),  # K/V rows ("kvq")
        ("16x128", "float32"),  # candidates ("qcand")
    ],
)
def test_dcp_gather_many_matches_all_gathers(q_dtype, first, first_dtype):
    res = _run_worker(_MANY_WORKER, q_dtype, first, first_dtype)
    assert res.returncode == 0 and "OK" in res.stdout, res.stderr[-4000:]


@pytest.mark.parametrize("seed", [0, 1])
def test_dcp_gather_through_chip_partners(seed):
    res = _run_worker(_PARTNERS_WORKER, str(seed))
    assert res.returncode == 0 and "OK" in res.stdout, res.stderr[-4000:]


@pytest.mark.parametrize(
    "collective,num_tokens",
    [
        ("qcand", 16),
        ("qcand", 48),
        ("gather", 64),
        ("gather", 96),
    ],
)
def test_landed_collectives_take_rendezvous_buffers(collective, num_tokens):
    # Traced only: interpret mode has no semaphore-typed outputs.
    res = _run_worker(_LANDED_WORKER, collective, str(num_tokens))
    assert res.returncode == 0 and "OK" in res.stdout, res.stderr[-4000:]


def _load():
    import importlib.util

    spec = importlib.util.spec_from_file_location("msa_dcp_gather", KERNEL)
    g = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(g)
    return g


def test_chip_peers():
    class Core:
        def __init__(self, chip, core):
            self.coords, self.core_on_chip = (*chip, 0), core

    # tpu7x 2x2x1 id order: two cores a chip, chips (0,0), (1,0), (0,1), (1,1).
    cores = [Core(c, k) for c in ((0, 0), (1, 0), (0, 1), (1, 1)) for k in range(2)]
    peers = _load().chip_peers(cores)
    # Rank 0, chip (0,0): sibling 1, then (1,1) (diagonal), (0,1), (1,0).
    assert peers[0].tolist() == [1, 6, 4, 2]
    for i, row in enumerate(peers.tolist()):
        assert peers[row[0], 0] == i  # siblings pair up
        assert len({i, *row}) == 5  # sibling and partners all distinct
        for p in row[1:]:
            assert cores[p].core_on_chip == cores[i].core_on_chip
    with pytest.raises(ValueError):
        _load().chip_peers(cores[:6])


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
    assert g.token_ranges("kvq=1-48") == {"kvq": (1, 48)}
    assert g.token_ranges("kvq=1-48,skvq=1-96") == {"kvq": (1, 48), "skvq": (1, 96)}
    assert g.token_ranges("q=1-48,qcand=1-48") == {"q": (1, 48), "qcand": (1, 48)}
    for bad in ("kv=1-2", "rows=352", "rows=a-b", "rows=512-352", "q=1-2,q=3-4"):
        with pytest.raises(ValueError):
            g.token_ranges(bad)
