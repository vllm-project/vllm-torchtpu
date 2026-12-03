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
"""The push kernel's tile-height ladder and its env knob, checked on CPU.

The kernel emits one FFN body per rung and runs, per tile, the rung with
`below < live_rows <= rung`, so a ladder is only correct if those intervals
partition every live row count a tile can hold.
"""

import pytest

pytest.importorskip("jax")

from vllm_torchtpu import envs  # noqa: E402
from vllm_torchtpu.kernels.experimental.push_fused_moe.kernel import (  # noqa: E402
    tile_height_rungs,
)
from vllm_torchtpu.kernels.fused_moe.v2.host import ROWBLK  # noqa: E402

pytestmark = pytest.mark.cpu_test

LADDER_ENV = "MOE_FUSED_EP_PUSH_HEIGHT_RUNGS_LADDER"


@pytest.mark.parametrize(
    "tile_m,override,ladder,want",
    [
        (128, 0, (), (64, 128)),  # the default HEIGHT_RUNGS = 2
        (128, 4, (), (32, 64, 96, 128)),
        (128, 1, (), (128,)),
        (128, 0, (32, 64, 128), (32, 64, 128)),
        (128, 0, [32, 64, 128], (32, 64, 128)),
        (128, 0, (128,), (128,)),
        (128, 0, (2, 128), (2, 128)),
        (64, 0, (), (32, 64)),
        (64, 0, (32, 64), (32, 64)),
        (32, 0, (), (16, 32)),
    ],
)
def test_ladders(tile_m, override, ladder, want):
    assert tile_height_rungs(tile_m, override, ladder) == want


@pytest.mark.parametrize(
    "tile_m,ladder",
    [
        (128, (32, 64)),  # does not end at tile_m
        (128, (32, 64, 128, 256)),  # past tile_m
        (64, (32, 64, 128)),
        (128, (33, 64, 128)),  # not a whole number of ROWBLK
        (128, (64, 32, 128)),  # unsorted
        (128, (32, 32, 128)),  # duplicate
        (128, (0, 128)),
        (128, (-32, 128)),
    ],
)
def test_bad_ladders_are_refused(tile_m, ladder):
    with pytest.raises(ValueError, match="tile-height ladder"):
        tile_height_rungs(tile_m, 0, ladder)


def test_ladder_and_override_together_are_refused():
    with pytest.raises(ValueError, match="both set"):
        tile_height_rungs(128, 4, (32, 64, 128))


@pytest.mark.parametrize(
    "tile_m,override,ladder",
    [
        (128, 0, ()),
        (128, 4, ()),
        (128, 0, (32, 64, 128)),
        (128, 0, (2, 128)),
        (64, 0, (32, 64)),
    ],
)
def test_rungs_partition_every_live_row_count(tile_m, override, ladder):
    """The kernel's predicate picks exactly one rung, the smallest that
    covers the tile's rows, for every live row count in [ROWBLK, tile_m]."""
    rungs = tile_height_rungs(tile_m, override, ladder)
    for live in range(ROWBLK, tile_m + 1, ROWBLK):
        hits = [
            rung
            for i, rung in enumerate(rungs)
            if (rungs[i - 1] if i else 0) < live <= rung
        ]
        assert hits == [min(r for r in rungs if r >= live)], (rungs, live)


@pytest.mark.parametrize(
    "value,want",
    [
        (None, ()),
        ("", ()),
        ("32,64,128", (32, 64, 128)),
        (" 32, 64 ,128 ", (32, 64, 128)),
        ("32,64,128,", (32, 64, 128)),
        ("128", (128,)),
    ],
)
def test_ladder_env_parses_comma_separated_rows(monkeypatch, value, want):
    if value is None:
        monkeypatch.delenv(LADDER_ENV, raising=False)
    else:
        monkeypatch.setenv(LADDER_ENV, value)
    # The registry getter, which a module attribute set by another test
    # cannot shadow the way it shadows envs.__getattr__.
    assert envs.environment_variables[LADDER_ENV]() == want


def test_ladder_env_rejects_non_integers(monkeypatch):
    monkeypatch.setenv(LADDER_ENV, "32,sixty-four,128")
    with pytest.raises(ValueError):
        envs.environment_variables[LADDER_ENV]()


def test_ladder_env_joins_the_compile_cache_key():
    """It changes the compiled kernel, so it must not be ignored by the
    compile-cache key."""
    from vllm_torchtpu.compilation.tpu_compiler import _TPU_COMPILE_ENV_IGNORED

    assert LADDER_ENV in envs.environment_variables
    assert LADDER_ENV not in _TPU_COMPILE_ENV_IGNORED


def test_ladder_env_is_propagated_to_workers():
    """Every worker builds the kernel, so every worker must see the ladder."""
    from vllm_torchtpu.platforms.tpu_platform import TpuPlatform

    assert LADDER_ENV in TpuPlatform.additional_env_vars
