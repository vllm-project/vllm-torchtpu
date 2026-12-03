# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""TPU_DEEPSEEK_V41_ENGRAM_COLUMN_PARALLEL gives the replicated K/V projection.

The SPMD check needs 8 devices; without them it reruns itself in a subprocess
on 8 forced CPU devices, so it also runs on the CPU lane. On TPU the columns
are split over each chip's TensorCores, as served; forced CPU devices have no
chips, so there they are split over pairs of mesh neighbours.
"""

import os
import subprocess
import sys

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh
from jax.sharding import PartitionSpec as P

from vllm_torchtpu.kernels.quantized_matmul.util import quantize_tensor
from vllm_torchtpu.layers.adapter.linear_common import _quantized_matmul_jax
from vllm_torchtpu.models.vllm.deepseek_v41.common import engram_columns

# The served Engram projection: 24 hash heads x 256 -> 5 x 5120.
WORLD, K, N = 8, 6144, 25600


@pytest.mark.cpu_test
# 64 rows is past MAX_SHARDED_ROWS: it checks that those steps stay replicated.
@pytest.mark.parametrize("rows", [8, 16, 32, 64])
def test_projection_matches_replicated(rows):
    if len(jax.devices()) >= WORLD:
        _check_projection(rows)
        return
    code = (
        "import importlib.util, sys;"
        f"spec = importlib.util.spec_from_file_location('t', {__file__!r});"
        "m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m);"
        f"m._check_projection({rows})"
    )
    env = dict(
        os.environ,
        JAX_PLATFORMS="cpu",
        XLA_FLAGS=f"--xla_force_host_platform_device_count={WORLD}",
    )
    result = subprocess.run(
        [sys.executable, "-c", code], env=env, capture_output=True, text=True
    )
    assert result.returncode == 0, result.stdout[-4000:] + result.stderr[-4000:]


def _check_projection(rows):
    devices = jax.devices()[:WORLD]
    assert len(devices) == WORLD
    mesh = Mesh(np.array(devices), ("d",))
    groups = (
        engram_columns.chip_groups(devices)
        if jax.default_backend() == "tpu"
        else tuple((i, i + 1) for i in range(0, WORLD, 2))
    )
    keys = jax.random.split(jax.random.PRNGKey(rows), 2)
    x = jax.random.normal(keys[0], (WORLD * rows, K)).astype(jnp.bfloat16)
    x = x.at[3].set(0)  # a padded row: scale 1, zero output
    w_q, w_s = quantize_tensor(
        jax.random.normal(keys[1], (N, K)) * 0.02, jnp.float8_e4m3fn
    )
    w, s = w_q.T, w_s.reshape(1, N)  # the runtime (k, n) layout and its scales
    shard = N // len(groups[0])
    index = [next(g for g in groups if r in g).index(r) for r in range(WORLD)]
    w_cols = jnp.concatenate([w[:, i * shard : (i + 1) * shard] for i in index])
    s_cols = jnp.concatenate([s[:, i * shard : (i + 1) * shard] for i in index])
    rows_spec = P("d", None)
    want = jax.jit(
        jax.shard_map(
            lambda x, w, s: _quantized_matmul_jax(x, w, s[0]),
            mesh=mesh,
            in_specs=(rows_spec, P(), P()),
            out_specs=rows_spec,
            check_vma=False,
        )
    )(x, w, s)
    got = jax.jit(engram_columns.make_projection(mesh, groups))(
        x, jnp.tile(w, (WORLD, 1)), jnp.tile(s, (WORLD, 1)), w_cols, s_cols
    )
    assert got.shape == (WORLD * rows, N) and got.dtype == jnp.bfloat16
    np.testing.assert_array_equal(
        np.asarray(got.view(jnp.uint16)), np.asarray(want.view(jnp.uint16))
    )
