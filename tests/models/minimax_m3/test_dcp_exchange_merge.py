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
"""TPU_MINIMAX_M3_DCP_EXCHANGE_MERGE_MAX_TOKENS: `msa_dcp.exchange_merge_candidates`
(interpret mode over 8 CPU devices) selects exactly what the all-gather +
`merge_head_candidates` does, on every rank."""

import numpy as np
import pytest

jax = pytest.importorskip("jax")

import jax.numpy as jnp  # noqa: E402
from jax.sharding import Mesh  # noqa: E402
from jax.sharding import PartitionSpec as P  # noqa: E402

from vllm_torchtpu.models.minimax_m3.kernels import msa_dcp  # noqa: E402

from tests.models.minimax_m3.test_dcp_merge_lane_select import _candidates  # noqa: E402

DCP, TOPK, HEADS = 8, 16, 4


def _mesh():
    if len(jax.devices()) < DCP:
        pytest.skip("needs XLA_FLAGS=--xla_force_host_platform_device_count=8")
    # 1-D: the CPU interpreter takes a bare peer index (`msa_dcp_fused._device`).
    return Mesh(np.array(jax.devices()[:DCP]), ("dcp",))


def _run(rows, ties, missing, corrupt=False):
    """Per rank: (exchange selection == gather + merge selection), [DCP]."""
    rng = np.random.default_rng(rows * 5 + int(ties) + int(missing * 10))
    # [dcp, rows, G * 2 * topk]: rank r's packed candidates of every head.
    c = np.concatenate(
        [
            np.asarray(_candidates(rng, DCP, rows, TOPK, ties, missing))
            for _ in range(HEADS)
        ],
        axis=-1,
    )

    def body(x):
        rank = jax.lax.axis_index("dcp")
        ref = msa_dcp.merge_head_candidates(
            jax.lax.all_gather(x, "dcp", axis=0), TOPK, interpret=True
        )
        if corrupt:  # rank 1 drops its best candidate of every head
            best = jnp.arange(x.shape[1]) % (2 * TOPK) == 0
            x = jnp.where((rank == 1) & best, -jnp.inf, x)
        got = msa_dcp.exchange_merge_candidates(
            x, rank, dcp=DCP, topk=TOPK, axis="dcp", interpret=True
        )
        return jnp.all(got == ref)[None]

    f = jax.shard_map(
        body, mesh=_mesh(), in_specs=P("dcp"), out_specs=P("dcp"), check_vma=False
    )
    return np.asarray(jax.jit(f)(jnp.asarray(c.reshape(DCP * rows, -1))))


@pytest.mark.parametrize("rows", [8, 48, 64, 96, 192, 256, 1024])
@pytest.mark.parametrize("ties,missing", [(False, 0.0), (True, 0.3)])
def test_exchange_merge_matches_gather_merge(rows, ties, missing):
    assert msa_dcp.exchange_merge_supported(rows, HEADS * 2 * TOPK, dcp=DCP, topk=TOPK)
    assert _run(rows, ties, missing).all()


def test_exchange_merge_control_is_caught():
    """A rank whose candidates differ changes the selection: the check sees it."""
    assert not _run(192, False, 0.0, corrupt=True).all()


def test_exchange_merge_supported_shapes():
    width = HEADS * 2 * TOPK
    assert not msa_dcp.exchange_merge_supported(1032, width, dcp=DCP, topk=TOPK)
    assert not msa_dcp.exchange_merge_supported(192, width, dcp=2, topk=TOPK)
    assert msa_dcp.exchange_merge_supported(1, width, dcp=DCP, topk=TOPK)
