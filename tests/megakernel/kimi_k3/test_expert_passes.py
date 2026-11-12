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
"""Sixteen-row overflow passes (``KernelConfig.expert_sixteen_row_pass_shapes``):
two eight-row halves sharing each converted gate/up tile give each half's rows
the bits of its own eight-row projection."""

import numpy as np
import pytest


def test_shared_tile_halves_are_the_eight_row_projections():
    import jax
    import jax.numpy as jnp
    from jax.experimental import pallas as pl

    from vllm_torchtpu.megakernel.kimi_k3.kernels import decode_megakernel

    if jax.devices()[0].platform != "tpu":
        pytest.skip("the pieces form's stride-0 scale loads need a TPU")
    contraction, columns, tile = 1024, 512, 512
    rng = np.random.default_rng(3)
    packed = rng.integers(0, 2**32, (contraction // 8, columns), dtype=np.uint32)
    scales = rng.integers(112, 136, (contraction // 32, columns), dtype=np.uint8)
    rows = (
        rng.standard_normal((2, 8, contraction)).astype(jnp.bfloat16).astype(np.float32)
    )
    out_shape = jax.ShapeDtypeStruct((8, columns), jnp.float32)

    def project(**options):
        def kernel(
            first_ref, second_ref, packed_ref, scales_ref, first_out, second_out
        ):
            if options:
                decode_megakernel._paired_order_expert_gate_up(
                    first_ref,
                    packed_ref,
                    scales_ref,
                    first_out,
                    contraction,
                    tile,
                    pair_pieces=True,
                    second_source=second_ref,
                    second_accumulator=second_out,
                )
                return
            for source, out in ((first_ref, first_out), (second_ref, second_out)):
                decode_megakernel._paired_order_expert_gate_up(
                    source,
                    packed_ref,
                    scales_ref,
                    out,
                    contraction,
                    tile,
                    pair_pieces=True,
                )

        return [
            np.asarray(result)
            for result in pl.pallas_call(kernel, out_shape=(out_shape, out_shape))(
                jnp.asarray(rows[0]),
                jnp.asarray(rows[1]),
                jnp.asarray(packed),
                jnp.asarray(scales),
            )
        ]

    want, got = project(), project(shared=True)
    assert np.isfinite(want[0]).all() and np.abs(want[0]).max() > 0
    for half in range(2):
        np.testing.assert_array_equal(
            got[half].view(np.uint32), want[half].view(np.uint32)
        )
