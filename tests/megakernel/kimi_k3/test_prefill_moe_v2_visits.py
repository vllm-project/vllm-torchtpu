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
"""The v2 visit tables the latent all-gather builds from a core's whole expert
counts (``entry.gather_visit_tables``) equal ``build_visits``' tables of the
first pass's clipped counts, as ``routed_experts_v2`` builds them (Pallas TPU
interpret mode)."""

import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.megakernel.kimi_k3.kernels.prefill_moe.v2 import entry

pytestmark = pytest.mark.cpu_test

LAYER = 5


@pytest.mark.parametrize(
    "capacity,total",
    [(131072, 131072), (131072, 90000), (131072, 40000), (32768, 30000)],
)
def test_gather_visit_tables_match_first_pass_tables(capacity, total):
    rng = np.random.default_rng(total)
    weights = rng.random(entry.NE) ** 3
    counts = np.floor(weights / weights.sum() * total).astype(np.int32)
    counts[rng.integers(entry.NE)] += total - counts.sum()
    shapes, build = entry.gather_visit_tables(capacity)
    smem = pl.BlockSpec(memory_space=pltpu.SMEM)

    def kernel(counts_ref, layer_ref, *refs):
        build(counts_ref, layer_ref[0], refs[:-1], refs[-1])

    end = np.cumsum(counts)
    first = np.clip(end, 0, entry.CHUNK) - np.clip(end - counts, 0, entry.CHUNK)
    with pltpu.force_tpu_interpret_mode(pltpu.InterpretParams()):
        got = pl.pallas_call(
            kernel,
            out_shape=list(shapes),
            in_specs=[smem, smem],
            out_specs=[smem] * len(shapes),
            scratch_shapes=[pltpu.SMEM((4,), jnp.int32)],
        )(jnp.asarray(counts), jnp.full((1,), LAYER, jnp.int32))
        vis, nvs, nv = entry.build_visits(
            min(capacity, entry.CHUNK), jnp.asarray(first), LAYER * entry.NE
        )
    want = [table for rows in entry.RCS for table in vis[rows]] + [nvs, *nv]
    assert len(got) == len(want)
    for g, w in zip(got, want):
        np.testing.assert_array_equal(np.asarray(g), np.asarray(w))
