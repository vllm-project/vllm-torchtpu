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
"""The model's decode fusion policy over `decode_preparation.admit`."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.models.deepseek_v41.experimental.kernels import decode_fusion
from vllm_torchtpu.models.deepseek_v41.experimental.kernels import (
    decode_preparation as prep,
)

BUCKETS = frozenset({96, 288})


@pytest.fixture(autouse=True)
def tpu(monkeypatch):
    monkeypatch.setattr(decode_fusion, "_mode", prep.FusionMode.AUTO)
    monkeypatch.setattr(decode_fusion, "_mode_used", False)
    monkeypatch.setattr(jax, "default_backend", lambda: "tpu")


def test_admit_uses_the_configured_mode():
    assert decode_fusion.admit("r", None, tokens=288, buckets=BUCKETS)
    decode_fusion._mode_used = False
    decode_fusion.configure("off")
    assert not decode_fusion.admit("r", None, tokens=288, buckets=BUCKETS)
    decode_fusion._mode_used = False
    decode_fusion.configure("require")
    with pytest.raises(NotImplementedError, match="page size 32"):
        decode_fusion.admit("r", "page size 32", tokens=288, buckets=BUCKETS)


def test_configure_is_frozen_after_trace():
    assert decode_fusion.mode() is prep.FusionMode.AUTO
    decode_fusion.configure("auto")  # same mode is fine
    with pytest.raises(RuntimeError, match="already auto"):
        decode_fusion.configure("off")


def test_prefix_sum_matches_cumsum():
    a = jnp.asarray(np.random.default_rng(0).integers(0, 5, (3, 37)), jnp.int32)
    np.testing.assert_array_equal(
        decode_fusion.prefix_sum(a, axis=1), np.cumsum(np.asarray(a), axis=1)
    )
