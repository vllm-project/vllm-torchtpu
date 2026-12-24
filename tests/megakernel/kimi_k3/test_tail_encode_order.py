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
"""The in-stream routed tail's encode order (decode_megakernel._tail_encode_places)
is a stable sort of the units by their last local expert, as the per-visit
encode stage walks it."""

import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.megakernel.kimi_k3.kernels import decode_megakernel

pytestmark = pytest.mark.cpu_test


@pytest.mark.parametrize("units", [24, 32])
def test_tail_encode_places_sort_the_units_stably(units):
    rng = np.random.default_rng(units)
    for _ in range(16):
        # Few distinct experts: many ties; -1 is a unit no local route reaches.
        lasts = rng.choice([-1, 0, 5, 63, 111], units).astype(np.int32)
        places = decode_megakernel._tail_encode_places([jnp.int32(v) for v in lasts])
        order = np.argsort(lasts, kind="stable")
        np.testing.assert_array_equal(np.asarray(places)[order], np.arange(units))
