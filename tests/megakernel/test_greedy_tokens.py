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
"""`greedy_tokens`: the rank pick equals argmax over ranks + a gather of the index."""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.megakernel.wholestep.tail import greedy_tokens


def _argmax_pick(top: np.ndarray, R: int, M: int) -> np.ndarray:
    t = jnp.asarray(top).reshape(R, M, 128)
    best = jnp.argmax(t[:, :, 0], axis=0)
    return np.asarray(jnp.take_along_axis(t[:, :, 1], best[None], axis=0)[0])


@pytest.mark.parametrize("seed", range(40))
def test_greedy_tokens_matches_argmax(seed: int) -> None:
    R, M = 8, 16
    rng = np.random.default_rng(seed)
    top = np.zeros((R * M, 128), np.float32)
    vals = rng.integers(0, 4, size=(R, M)).astype(np.float32)  # many ties
    if seed % 3 == 0:
        vals[rng.random((R, M)) < 0.2] = np.nan
    if seed % 5 == 0:
        vals[rng.random((R, M)) < 0.1] = -np.inf
    top[:, 0] = vals.reshape(-1)
    top[:, 1] = rng.integers(0, 248320, size=R * M).astype(np.float32)
    got = np.asarray(greedy_tokens(jnp.asarray(top), R, M))
    assert got.dtype == np.int32
    np.testing.assert_array_equal(got, _argmax_pick(top, R, M).astype(np.int32))
