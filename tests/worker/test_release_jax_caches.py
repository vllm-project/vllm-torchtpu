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
"""release_jax_caches drops JAX's caches once, after warm-up."""

import jax
import jax.numpy as jnp

from vllm_torchtpu.worker import tpu_worker


def test_release_empties_jit_cache_and_retrace_still_works():
    @jax.jit
    def f(x):
        return x * 2 + 1

    x = jnp.arange(8)
    f(x)
    assert f._cache_size() == 1
    tpu_worker._release_jax_caches()
    assert f._cache_size() == 0
    assert (f(x) == x * 2 + 1).all()  # re-traced on demand
    assert f._cache_size() == 1
