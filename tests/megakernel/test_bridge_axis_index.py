# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The SPMD-safe axis_index: XLA-level calls over any shard_map mesh go through
Pallas; calls under a core_map kernel's core axes stay stock; an XLA-level
call under axes no kernel mesh names raises (its stock primitive would lower
to the partition id torch_tpu rejects).

Ported from Inferact/google-vllm-torchtpu-agentx (k31p-agentx)
``tests/megakernel/test_bridge_axis_index.py``."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax._src import core as jax_core
from jax.sharding import Mesh
from jax.sharding import PartitionSpec as P

from vllm_torchtpu.megakernel import bridge

pytestmark = pytest.mark.cpu_test


def _traced(body):
    # A mesh that is not a bridge kernel mesh, as a pipeline stage's.
    mesh = Mesh(np.asarray(jax.devices()[:1]), axis_names=("stage_sp",))
    mapped = jax.shard_map(
        body,
        mesh=mesh,
        in_specs=P("stage_sp"),
        out_specs=P("stage_sp"),
        check_vma=False,
    )
    with bridge.spmd_safe_axis_index():
        return str(jax.make_jaxpr(mapped)(jnp.zeros((1,), jnp.int32)))


def test_axis_index_over_a_stage_mesh_goes_through_pallas():
    jaxpr = _traced(lambda x: x + jax.lax.axis_index("stage_sp"))
    assert jaxpr.count("spmd_safe_axis_index") == 1


def _under(axis: str):
    # jax 0.11 traces a core_map kernel body with its core mesh axes bound
    # next to the enclosing shard_map's.
    def body(x):
        with jax_core.extend_axis_env_nd([(axis, 2)]):
            jax.lax.axis_index(axis)
        return x

    return body


@pytest.mark.parametrize("axis", sorted(bridge.CORE_MAP_AXES))
def test_axis_index_under_core_map_axes_stays_stock(axis):
    assert "spmd_safe_axis_index" not in _traced(_under(axis))


def test_axis_index_under_unknown_axes_raises():
    with pytest.raises(RuntimeError, match=r"count_core.*kernel meshes"):
        _traced(_under("count_core"))
