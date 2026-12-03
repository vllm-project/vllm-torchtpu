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
"""VLLM_TPU_MK_MOE_TOPK_LANES: the whole-step BUCKET_TUNE gets `moe.topk_lanes` at
b4..b48 only when set, and one EP MoE layer is bitwise the same with the Batcher lane
top-k as with the ten cross-lane max reductions (interpret mode, CPU)."""

from __future__ import annotations

import os
import subprocess
import sys

import numpy as np
import pytest

from vllm_torchtpu import envs

_PROBE = (
    "import json; from vllm_torchtpu.megakernel_runtime import qwen38_wholestep_call as w; "
    "print('TUNE', json.dumps({b: w.BUCKET_TUNE.get(b, {}) for b in (4, 8, 16, 24, 32, 48, 64)}))"
)


def _tune(**env: str) -> dict:
    import json

    e = {k: v for k, v in os.environ.items() if not k.startswith("VLLM_TPU_MK_")}
    e.update(env, JAX_PLATFORMS="cpu")
    r = subprocess.run(
        [sys.executable, "-c", _PROBE], env=e, capture_output=True, text=True, timeout=600
    )
    assert r.returncode == 0, r.stderr[-4000:]
    return {int(k): v for k, v in json.loads(r.stdout.split("TUNE", 1)[1]).items()}


def test_topk_lanes_bucket_tune():
    assert "VLLM_TPU_MK_MOE_TOPK_LANES" in envs.environment_variables
    off = _tune()
    assert not any("moe.topk_lanes" in v for v in off.values())
    on = _tune(VLLM_TPU_MK_MOE_TOPK_LANES="1")
    for b in (4, 8, 16, 24, 32, 48):
        assert on[b].get("moe.topk_lanes") is True, b
        assert {k: v for k, v in on[b].items() if k != "moe.topk_lanes"} == off[b], b
    assert on[64] == off[64]
    # WIDE adds rel_fetch to b48 / b64 without dropping the lane top-k.
    both = _tune(VLLM_TPU_MK_MOE_TOPK_LANES="1", VLLM_TPU_MK_BUCKET_TUNE_WIDE="1")
    assert both[48] == {"moe.topk_lanes": True, "rel_fetch": True}
    assert both[64] == {"rel_fetch": True}
    assert _tune(VLLM_TPU_MK_BUCKET_TUNE_WIDE="1")[48] == {"rel_fetch": True}


def _compare(B: int, hot: bool, dedup_vec: bool) -> None:
    from tests.megakernel.test_moe_rowbucket import _run

    off, mp0, _ = _run(B, False, hot, dedup_vec=dedup_vec, topk_lanes=False)
    on, mp1, _ = _run(B, False, hot, dedup_vec=dedup_vec, topk_lanes=True)
    assert mp0.topk_lanes is False and mp1.topk_lanes is True
    assert np.isfinite(off.astype(np.float32)).all()
    np.testing.assert_array_equal(on.view(np.uint16), off.view(np.uint16))


@pytest.mark.slow
@pytest.mark.parametrize(
    "B,hot,dedup_vec", [(4, False, False), (16, False, True), (32, True, True)]
)
def test_topk_lanes_layer_bitwise(B: int, hot: bool, dedup_vec: bool):
    """One EP MoE layer (R=2, PIPE_EP) in interpret mode, lane top-k off vs on."""
    flags = os.environ.get("XLA_FLAGS", "")
    env = dict(
        os.environ,
        JAX_PLATFORMS="cpu",
        XLA_FLAGS=(
            f"{flags} --xla_allow_excess_precision=false --xla_cpu_max_isa=AVX"
        ).strip(),
    )
    code = (
        "from tests.megakernel.test_moe_topk_lanes_flag import _compare; "
        f"_compare({B}, {hot}, {dedup_vec}); print('OK')"
    )
    r = subprocess.run(
        [sys.executable, "-c", code], env=env, capture_output=True, text=True,
        timeout=1800,
    )
    assert r.returncode == 0 and "OK" in r.stdout, r.stdout[-3000:] + r.stderr[-6000:]
