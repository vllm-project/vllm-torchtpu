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
"""e4m3 x e4m3 -> f32 dot of a few activation rows against a whole e4m3
weight held in VMEM, for the decode split-e4m3 qkv projection (`fp8_split`).

XLA compiles the decode qkv dot as one fusion that copies the whole weight
from HBM into VMEM and only then runs the MXU over it. Asking for the weight
in VMEM instead lets XLA stage it with an async copy that its scheduler
starts under earlier ops, so the call itself only runs the matmul.
"""

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

# Head room over the operands for Mosaic's internal scratch.
_VMEM_MARGIN = 8 << 20
# Largest VMEM limit `vmem_dot` asks for: above 32 MiB a pallas_call's limit
# costs time per call (`kernels/tight_vmem.py`).
MAX_VMEM_LIMIT = 32 << 20


def vmem_limit_bytes(m: int, k: int, n: int) -> int:
    """VMEM limit of `vmem_dot` for e4m3 ``[m, k] x [k, n]`` -> f32 ``[m, n]``."""
    return m * k + k * n + m * n * 4 + _VMEM_MARGIN


def _kernel(lhs_ref, w_ref, y_ref):
    y_ref[...] = jnp.dot(lhs_ref[...], w_ref[...], preferred_element_type=jnp.float32)


@jax.jit
def vmem_dot(lhs: jax.Array, w: jax.Array) -> jax.Array:
    """f32 ``lhs @ w`` for e4m3 ``lhs [M, K]`` and ``w [K, N]``, both in VMEM."""
    m, k = lhs.shape
    n = w.shape[1]
    vmem = pl.BlockSpec(memory_space=pltpu.VMEM)
    return pl.pallas_call(
        _kernel,
        in_specs=[vmem, vmem],
        out_specs=vmem,
        out_shape=jax.ShapeDtypeStruct((m, n), jnp.float32),
        compiler_params=pltpu.CompilerParams(
            vmem_limit_bytes=vmem_limit_bytes(m, k, n)
        ),
        name="minimax_m3_e4m3_vmem_dot",
    )(lhs, w)
