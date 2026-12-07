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
"""Pin a Pallas operand that the kernel DMAs itself to HBM.

A ``BlockSpec(memory_space=HBM / ANY)`` is only the kernel's view of an
operand. XLA places the operand by its aval memory space, so memory-space
assignment can still move it to VMEM: an HBM -> VMEM copy-start/copy-done
right before the custom call, then the kernel's own DMA reads VMEM. When the
copy is exposed it is pure waste (the DSpark Markov ``w2p``, 12.85 MB, ~4.7 us
per step; the MSA decode block table shared by block_scores and the fused DCP
attention). The constraint changes placement only, never a value.

TPU_HBM_PIN_OPERANDS=1 turns the pins on (default off; the DCP-2 serving
points set it).
"""

import jax
from jax.experimental.pallas import tpu as pltpu
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

# Log once at module import (eager)
from vllm_torchtpu import envs as _envs
if _envs.TPU_HBM_PIN_OPERANDS:
    logger.info_once(
        "hbm_pin: TPU_HBM_PIN_OPERANDS=1: HBM memory-space constraints ON for Pallas"
        " operands that kernels DMA (Markov w2p, decode block table)"
    )
else:
    logger.info_once(
        "hbm_pin: TPU_HBM_PIN_OPERANDS=0: HBM memory-space constraints OFF"
    )


def pin_hbm(x: jax.Array) -> jax.Array:
    """``x`` constrained to HBM (identity on values); ``x`` when the flag is off."""
    from vllm_torchtpu import envs

    if not envs.TPU_HBM_PIN_OPERANDS:
        return x
    return pltpu.with_memory_space_constraint(x, pltpu.HBM)
