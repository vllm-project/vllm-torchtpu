# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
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
"""``mixture_norm_resident_body``'s ``chained`` mode, one tile a grid step as
the stage KDA layer calls it, and its ``block_inverses`` modes, against the
whole-loop mode (CPU, Pallas TPU interpret mode)."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.megakernel.kimi_k3.kernels import prefill_megakernel as k

pytestmark = pytest.mark.cpu_test

HIDDEN, TILE = 512, 64


def _chained(active, prefix, blocks, folded, norm):
    tiles = prefix.shape[0] // TILE

    def kernel(active_ref, *refs):
        k.mixture_norm_resident_body(
            active_ref, *refs, tile=TILE, eps=1e-5, chained=pl.program_id(0)
        )

    hbm = pl.BlockSpec(memory_space=pltpu.HBM)
    return pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct(prefix.shape, jnp.bfloat16),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(tiles,),
            in_specs=[hbm] * 4,
            out_specs=hbm,
            scratch_shapes=k.mixture_norm_resident_scratch_shapes(HIDDEN, TILE),
        ),
        interpret=True,
    )(active, prefix, blocks, folded, norm)


@pytest.mark.parametrize(("tokens", "active"), [(64, 3), (128, 8), (192, 1), (320, 5)])
def test_chained_matches_whole_loop(tokens, active):
    rng = np.random.default_rng(tokens + active)
    prefix = jnp.asarray(rng.standard_normal((tokens, HIDDEN)), jnp.bfloat16)
    blocks = jnp.asarray(rng.standard_normal((8, tokens, HIDDEN)), jnp.bfloat16)
    folded = jnp.asarray(rng.standard_normal((1, HIDDEN)) * 0.1, jnp.float32)
    norm = jnp.asarray(rng.standard_normal((1, HIDDEN)), jnp.bfloat16)
    count = jnp.asarray([active], jnp.int32)
    whole = k.make_mixture_norm_tiled(seq_len=tokens, tile=TILE, interpret=True)(
        prefix, blocks, folded, norm, count
    )
    chained = _chained(count, prefix, blocks, folded, norm)
    np.testing.assert_array_equal(
        np.asarray(chained.astype(jnp.float32)), np.asarray(whole.astype(jnp.float32))
    )


@pytest.mark.parametrize(
    ("tokens", "written", "read"), [(128, 4, 4), (256, 8, 3), (192, 1, 1), (128, 5, 0)]
)
def test_read_inverses_match_computed(tokens, written, read):
    """A call that reads the inverse RMS another call wrote over the same
    blocks (at least as many active) gives the same bits as computing it."""
    rng = np.random.default_rng(tokens + written + read)
    blocks = jnp.asarray(rng.standard_normal((8, tokens, HIDDEN)) * 3, jnp.bfloat16)

    def operands(seed, active):
        rows = np.random.default_rng(seed)
        prefix = jnp.asarray(rows.standard_normal((tokens, HIDDEN)), jnp.bfloat16)
        folded = jnp.asarray(rows.standard_normal((1, HIDDEN)) * 0.1, jnp.float32)
        norm = jnp.asarray(rows.standard_normal((1, HIDDEN)), jnp.bfloat16)
        return prefix, blocks, folded, norm, jnp.asarray([active], jnp.int32)

    def build(inverses=None):
        return k.make_mixture_norm_tiled(
            seq_len=tokens, tile=TILE, interpret=True, inverses=inverses
        )

    first = operands(1, written)
    out, inverses = build("write")(*first)
    into, again = build("write")(*first, jnp.zeros_like(first[0]))
    np.testing.assert_array_equal(
        np.asarray(into).view(np.uint16), np.asarray(out).view(np.uint16)
    )
    np.testing.assert_array_equal(np.asarray(again), np.asarray(inverses))
    later = operands(2, read)
    for got, want in (
        (out, build()(*first)),
        (build("read")(*later, inverses), build()(*later)),
    ):
        np.testing.assert_array_equal(
            np.asarray(got).view(np.uint16), np.asarray(want).view(np.uint16)
        )
