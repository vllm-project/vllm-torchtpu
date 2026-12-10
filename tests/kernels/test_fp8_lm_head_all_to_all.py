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
"""TPU_LM_HEAD_TARGET_FP8_A2A: the fused e4m3 LM head + all-to-all in
interpret mode, bit for bit against `fp8_lm_head` then the all-to-all, and a
deviceless tpu7x 2x2x1 compile at the served shape."""

import os

os.environ.setdefault("XLA_FLAGS", "--xla_force_host_platform_device_count=8")

import numpy as np  # noqa: E402
import pytest  # noqa: E402

jax = pytest.importorskip("jax")
import jax.numpy as jnp  # noqa: E402
from jax.experimental.pallas import tpu as pltpu  # noqa: E402
from jax.sharding import Mesh  # noqa: E402
from jax.sharding import PartitionSpec as P  # noqa: E402

from vllm_torchtpu.kernels import fp8_lm_head as kernel  # noqa: E402

N = 8


def _inputs(rows, hidden, vocab, seed=0):
    rng = np.random.default_rng(seed)
    x = jnp.asarray(rng.standard_normal((N, rows, hidden)), jnp.bfloat16)
    w = jnp.asarray(rng.standard_normal((N, vocab, hidden)) * 50, jnp.float32)
    s = jnp.asarray(rng.random((N, 1, vocab)) * 0.01 + 1e-3, jnp.float32)
    return x, w.astype(jnp.float8_e4m3fn), s


@pytest.mark.parametrize(
    "k,hidden,vocab,block_v",
    [
        (16, 256, 2000, 512),
        (32, 128, 1024, 512),
        (16, 256, 640, 1792),
        (16, 128, 25008, 1792),
    ],
)
def test_interpret_matches_head_then_all_to_all(monkeypatch, k, hidden, vocab, block_v):
    if len(jax.devices()) < N:
        pytest.skip("needs 8 devices (XLA_FLAGS host device count)")
    monkeypatch.setattr(kernel, "BLOCK_V", block_v)
    x, w, s = _inputs(N * k, hidden, vocab)
    mesh = Mesh(np.array(jax.devices()[:N]), ("x",))
    ip = pltpu.InterpretParams()

    def body(x, w, s, r):
        out = kernel.fp8_lm_head_all_to_all(
            x[0], w[0], s[0], r[0], axis="x", n=N, interpret=ip
        )
        return out[None]

    f = jax.jit(
        jax.shard_map(
            body, mesh=mesh, in_specs=(P("x"),) * 4, out_specs=P("x"), check_vma=False
        )
    )
    rank = jnp.arange(N, dtype=jnp.int32).reshape(N, 1)
    got = np.asarray(f(x, w, s, rank)).view(np.uint16)  # [dst, src, k, v_pad]
    assert got.shape[:3] == (N, N, k) and got.shape[3] % 128 == 0
    for src in range(N):
        logits = np.asarray(kernel.fp8_lm_head(x[src], w[src], s[src], interpret=True))
        logits = logits.view(np.uint16).reshape(N, k, vocab)
        for dst in range(N):
            np.testing.assert_array_equal(got[dst, src, :, :vocab], logits[dst])


def test_rejects_unaligned_blocks():
    x = jnp.zeros((N * 14, 128), jnp.bfloat16)
    w = jnp.zeros((256, 128), jnp.float8_e4m3fn)
    with pytest.raises(ValueError):
        kernel.fp8_lm_head_all_to_all(
            x, w, jnp.zeros((1, 256)), jnp.zeros((1,), jnp.int32), axis="x", n=N
        )


@pytest.mark.parametrize("k", [16, 32])
def test_compiles_for_tpu7x(k):
    """Mosaic lowers the fused call for 8 TensorCores (deviceless tpu7x
    2x2x1, hidden 6144, a 25008-row vocab shard)."""
    from jax.experimental import topologies
    from jax.sharding import NamedSharding

    try:
        topo = topologies.get_topology_desc("tpu7x:2x2x1", "tpu")
    except Exception as e:  # no libtpu
        pytest.skip(f"no deviceless tpu7x topology: {e}")
    mesh = Mesh(np.array(topo.devices), ("x",))

    def body(x, w, s, r):
        return kernel.fp8_lm_head_all_to_all(x, w, s, r.reshape(1), axis="x", n=N)

    f = jax.jit(
        jax.shard_map(
            body, mesh=mesh, in_specs=(P("x"),) * 4, out_specs=P("x"), check_vma=False
        )
    )
    sh = NamedSharding(mesh, P("x"))
    args = (
        jax.ShapeDtypeStruct((N * N * k, 6144), jnp.bfloat16, sharding=sh),
        jax.ShapeDtypeStruct((N * 25008, 6144), jnp.float8_e4m3fn, sharding=sh),
        jax.ShapeDtypeStruct((N, 25008), jnp.float32, sharding=sh),
        jax.ShapeDtypeStruct((N, 1), jnp.int32, sharding=sh),
    )
    with jax.sharding.use_abstract_mesh(mesh.abstract_mesh):
        f.lower(*args).compile()
