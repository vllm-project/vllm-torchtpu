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
"""TPU_TIGHT_VMEM probes (`vllm_torchtpu.kernels.tight_vmem`)."""

import jax
import jax.numpy as jnp
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels import tight_vmem


def test_probe_drops_semaphore_outputs():
    # A call that hands its DMA semaphores to the next one returns them; a
    # probe's program cannot output them.
    for sem in (pltpu.SemaphoreType.DMA((2,)), pltpu.SemaphoreType.REGULAR((2,))):
        assert tight_vmem._is_semaphore(sem.get_array_aval())
    for dtype in (jnp.float32, jnp.int32, jnp.bfloat16):
        assert not tight_vmem._is_semaphore(jax.ShapeDtypeStruct((2,), dtype))
