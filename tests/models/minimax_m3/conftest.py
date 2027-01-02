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
"""The MiniMax M3 tests run with no tier settings (every setting at its
parser default), as the tier's tests ran with none of the served flags set;
a test sets the ones it needs with ``monkeypatch.setitem(settings.ACTIVE,
...)``. Cleared at import too, so module-level reads at collection see the
same.

Each test module also drops JAX's compile caches when it finishes: the CPU
CI shard runs these modules in one pytest process ahead of other model
tests, and the cached executables of every interpret-mode kernel and fake
trace would otherwise stay live to the end of the shard."""

import contextlib
import ctypes
import gc

import jax
import pytest
import torch._dynamo

from vllm_torchtpu.models.minimax_m3.experimental import settings

settings.ACTIVE.clear()


@pytest.fixture(autouse=True)
def _no_tier_settings():
    saved = dict(settings.ACTIVE)
    settings.ACTIVE.clear()
    yield
    settings.ACTIVE.clear()
    settings.ACTIVE.update(saved)


@pytest.fixture(autouse=True, scope="module")
def _free_compile_caches():
    yield
    jax.clear_caches()
    torch._dynamo.reset()
    gc.collect()
    # Hand freed arenas back to the OS so the shard's RSS falls too.
    with contextlib.suppress(OSError, AttributeError):
        ctypes.CDLL("libc.so.6").malloc_trim(0)
