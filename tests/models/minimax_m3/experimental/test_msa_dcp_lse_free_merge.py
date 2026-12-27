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
"""The lse-free DCP heads merge (`msa_dcp_heads._merge_partials_lse_free`,
taken under a score bound): on a DCP mesh of CPU devices (Pallas interpret,
a subprocess) it matches an f64 reference about as closely as the LSE
all-gather merge; and when it applies."""

import os
import subprocess
import sys

import pytest

ROOT = os.path.dirname(
    os.path.dirname(
        os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    )
)
_WORKER = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "dcp_lse_free_merge_spmd.py"
)


@pytest.fixture(autouse=True)
def _d_tree(monkeypatch):
    """Tests written on the decode tree: its code paths (`d_tree`)."""
    from tests.models.minimax_m3.experimental.d_tree import pin_d_tree

    pin_d_tree(monkeypatch)


@pytest.mark.parametrize(
    "dcp,tokens,precision",
    [
        ("4", "64", "bf16"),
        ("8", "192", "bf16"),
        ("8", "16", "bf16"),
        ("8", "128", "f32"),
    ],
)
def test_lse_free_merge_matches_reference(dcp, tokens, precision):
    env = dict(
        os.environ,
        JAX_PLATFORMS="cpu",
        XLA_FLAGS="--xla_force_host_platform_device_count=8",
        PYTHONPATH=f"{ROOT}:{ROOT}/src",
    )
    res = subprocess.run(
        [sys.executable, _WORKER, dcp, tokens, precision],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=1800,
    )
    assert res.returncode == 0 and "OK" in res.stdout, res.stderr[-4000:]


def test_lse_free_merge_applies(monkeypatch):
    import jax.numpy as jnp

    from vllm_torchtpu.models.minimax_m3.experimental.kernels import (
        msa_attention_lse,
        msa_dcp_heads,
    )

    out = jnp.zeros((64, 192, 128), jnp.bfloat16)
    monkeypatch.setattr(msa_attention_lse, "SCORE_BOUND", None)
    assert not msa_dcp_heads.lse_free_merge_applies(out)  # no bound: the gather
    monkeypatch.setattr(msa_attention_lse, "SCORE_BOUND", 76.7)
    assert msa_dcp_heads.lse_free_merge_applies(out)
    assert not msa_dcp_heads.lse_free_merge_applies(out[:, :24])  # rows % 16
    monkeypatch.setattr(msa_attention_lse, "SCORE_BOUND", 85.0)
    assert not msa_dcp_heads.lse_free_merge_applies(out)  # e^lse may overflow
