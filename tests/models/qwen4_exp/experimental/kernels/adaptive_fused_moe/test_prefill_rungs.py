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
"""Tail-tile height rungs on prefill-sized builds in the model-owned adaptive
fused EP MoE kernel copy (build arg ``prefill_rungs``, default off), and the
layer passing the plan's MOE_ADAPTIVE_PREFILL_RUNGS to it."""

import inspect

import pytest
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.models.qwen4_exp.experimental.kernels.adaptive_fused_moe import (  # noqa: E501
    kernel,
    layer,
)

TILE_M, G_LOCAL, EP = 256, 4, 8
LADDER = tuple(range(TILE_M // kernel.HEIGHT_RUNGS, TILE_M + 1, TILE_M // 4))


def test_prefill_rungs_default_off():
    for fn in (kernel.tile_height_rungs, kernel._build_fused_ep_moe_kernel):
        assert inspect.signature(fn).parameters["prefill_rungs"].default is False


@pytest.mark.parametrize("prefill_rungs", [False, True])
def test_decode_sized_builds_keep_their_rungs(prefill_rungs):
    rows_alloc = EP * G_LOCAL * TILE_M  # every expert's rows fit one tile
    got = kernel.tile_height_rungs(TILE_M, rows_alloc, G_LOCAL, EP, prefill_rungs)
    assert got == LADDER


def test_prefill_sized_builds_get_rungs_only_when_asked():
    rows_alloc = EP * G_LOCAL * TILE_M + 1  # an expert spans several tiles
    assert kernel.tile_height_rungs(TILE_M, rows_alloc, G_LOCAL, EP) == (TILE_M,)
    got = kernel.tile_height_rungs(TILE_M, rows_alloc, G_LOCAL, EP, True)
    assert got == LADDER
    assert got[-1] == TILE_M
    assert all(step % kernel.ROWBLK == 0 for step in got)


class _Stop(Exception):
    pass


@pytest.mark.parametrize("prefill_rungs", [False, True])
def test_builder_forwards_prefill_rungs(monkeypatch, prefill_rungs):
    """The kernel builder hands its argument to the rung choice (the build
    stops right there)."""
    seen = []

    def recording(tile_m, rows_alloc, g_local, ep, prefill_rungs=False):
        seen.append(prefill_rungs)
        raise _Stop

    monkeypatch.setattr(kernel, "tile_height_rungs", recording)
    monkeypatch.setattr(
        pltpu,
        "get_tpu_info",
        lambda: pltpu.get_tpu_info_for_chip(pltpu.ChipVersion.TPU_7X, 1),
    )
    with pytest.raises(_Stop):
        kernel._build_fused_ep_moe_kernel(
            g_local=G_LOCAL,
            capacity=128,
            hidden=1024,
            inter=512,
            ep=EP,
            ragged_rows_alloc=EP * G_LOCAL * 128 * 4,
            prefill_rungs=prefill_rungs,
        )
    assert seen == [prefill_rungs]


def test_layer_builds_with_the_model_owned_kernel():
    assert layer.build_fused_ep_moe_kernel is kernel.build_fused_ep_moe_kernel
    assert layer._OPTIONS["MOE_ADAPTIVE_PREFILL_RUNGS"] is False
