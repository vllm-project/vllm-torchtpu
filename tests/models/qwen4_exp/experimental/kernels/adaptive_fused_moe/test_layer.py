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
"""The model's adaptive fused MoE layer copy on the eight-way slice.

Its one change is the optional leading-axis all-gather of the FP8 activations,
which must be bit-exact against the token-axis gather and the replicated
routing plan; and the kernel copy's prefill tail-tile rungs, which must match
the default build bit for bit. Reuses the shared kernel test's fixtures and
helpers.
"""

import jax
import numpy as np
import pytest

from tests.kernels.experimental.adaptive_fused_moe.test_kernel import (
    BF16_RELATIVE_BOUND,
    BF16_TOKEN_BOUND,
    CAPACITY,
    SMALL,
    _dense_reference,
    _make_inputs,
    _make_weights,
    _mesh,
    _relative_l2,
    _require_eight_devices,  # noqa: F401  (module fixture: skips off the slice)
    _worst_token_relative_l2,
)
from vllm_torchtpu.kernels.experimental.adaptive_fused_moe import WeightFormat
from vllm_torchtpu.models.qwen4_exp.experimental.kernels.adaptive_fused_moe.layer import (  # noqa: E501
    adaptive_fused_moe,
)

pytestmark = pytest.mark.multichip


@pytest.mark.parametrize("ag_lead_axis", [False, True])
def test_leading_axis_gather_matches_the_replicated_plan(ag_lead_axis):
    mesh = _mesh()
    w1, w2, w1_scale, w2_scale = _make_weights(
        mesh,
        20,
        hidden=SMALL["hidden"],
        inter=SMALL["inter"],
        e_total=SMALL["e_total"],
        weight_format=WeightFormat.FP8,
    )
    x, gating = _make_inputs(
        mesh,
        21,
        tokens=SMALL["tokens"],
        hidden=SMALL["hidden"],
        e_total=SMALL["e_total"],
    )
    common = dict(
        topk=SMALL["topk"],
        renormalize=True,
        mesh=mesh,
        capacity=CAPACITY,
        weight_format=WeightFormat.FP8,
    )
    from vllm_torchtpu.kernels.fused_moe.v2 import fused_ep_moe_v2

    replicated = fused_ep_moe_v2(
        x, w1, w2, w1_scale, w2_scale, gating, sharded_plan=False, **common
    )
    sharded = adaptive_fused_moe(
        x, w1, w2, w1_scale, w2_scale, gating, ag_lead_axis=ag_lead_axis, **common
    )
    np.testing.assert_array_equal(np.asarray(sharded), np.asarray(replicated))


def test_prefill_rungs_on_a_prefill_sized_build_match_the_default_bit_for_bit(
    monkeypatch,
):
    """MOE_ADAPTIVE_PREFILL_RUNGS on a prefill-sized build (every expert's rows
    span several tiles, so the tail tiles are short): the tail tiles take the
    rung heights through the slab commit path, and the output equals the
    default build's output bit for bit. The rung build also holds the
    dense-reference bands."""
    from vllm_torchtpu.models.qwen4_exp.experimental.kernels.adaptive_fused_moe import (  # noqa: E501
        kernel,
        layer,
    )

    ladders = []
    rungs = kernel.tile_height_rungs

    def recording_rungs(*args, **kwargs):
        ladders.append(rungs(*args, **kwargs))
        return ladders[-1]

    monkeypatch.setattr(kernel, "tile_height_rungs", recording_rungs)
    mesh = _mesh()
    dims = dict(hidden=SMALL["hidden"], inter=SMALL["inter"], e_total=SMALL["e_total"])
    w1, w2, w1_scale, w2_scale = _make_weights(
        mesh, 0, weight_format=WeightFormat.BF16, **dims
    )
    # 4096 tokens x top-4 put ~16k rows on the slab, past the 8 x 4 x 128 rows
    # where a build stops being decode-sized; ~512 rows per expert at a
    # 128-row tile leave most experts a short tail tile.
    x, gating = _make_inputs(
        mesh, 1, tokens=4096, hidden=dims["hidden"], e_total=dims["e_total"]
    )

    def run(prefill_rungs):
        monkeypatch.setitem(layer._OPTIONS, "MOE_ADAPTIVE_PREFILL_RUNGS", prefill_rungs)
        # Both caches go, so each run builds (and records) its ladder: the
        # layer's shard_map closes over the kernel built when it was cached,
        # and its key has no option.
        monkeypatch.setattr(kernel, "_BUILD_CACHE", {})
        monkeypatch.setattr(layer, "_LAYER_SM_CACHE", {})
        jax.clear_caches()  # the layer must build its kernel again
        return adaptive_fused_moe(
            x,
            w1,
            w2,
            w1_scale,
            w2_scale,
            gating,
            topk=SMALL["topk"],
            renormalize=True,
            mesh=mesh,
            capacity=CAPACITY,
            weight_format=WeightFormat.BF16,
        )

    default_out = np.asarray(run(False))
    rung_out = np.asarray(run(True))
    # The default build keeps the single full height at this size; the rung
    # build emits a ladder of tail heights.
    assert len(ladders) == 2, ladders
    assert ladders[0] == (CAPACITY,) and len(ladders[1]) > 1, ladders
    np.testing.assert_array_equal(rung_out, default_out)

    want = _dense_reference(
        mesh, x, w1, w2, w1_scale, w2_scale, gating, topk=SMALL["topk"]
    )
    assert _relative_l2(rung_out, want) < BF16_RELATIVE_BOUND
    assert _worst_token_relative_l2(rung_out, want) < BF16_TOKEN_BOUND
    jax.clear_caches()
