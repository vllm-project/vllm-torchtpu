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
"""The split-e4m3 terms of a few activation rows contracted against a whole
e4m3 weight held in VMEM, for the decode qkv projection (`fp8_split`).

XLA compiles the decode qkv dot as one fusion that copies the whole weight
from HBM into VMEM and only then runs the MXU over it. Asking for the weight
in VMEM instead lets XLA stage it with an async copy that its scheduler
starts under earlier ops, so the call itself only runs the matmul. The
kernel also forms the ``[hi; lo]`` terms from the rows, which XLA otherwise
writes out in two small fusions of their own.
"""

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

# Head room over the operands for Mosaic's internal scratch.
_VMEM_MARGIN = 8 << 20
# Largest VMEM limit `split_dot` asks for: above 32 MiB a pallas_call's limit
# costs time per call (`kernels/tight_vmem.py`).
MAX_VMEM_LIMIT = 32 << 20
# The low term's scale; must equal `fp8_split._SPLIT_LO` (kernels/ stays JAX-only).
_SPLIT_LO = 16.0


def vmem_limit_bytes(rows: int, k: int, n: int) -> int:
    """VMEM limit of `split_dot` for ``rows`` bf16 rows of ``k`` and an e4m3
    ``[k, n]`` weight: the rows, the stacked f32 ``x / s`` and low term, the
    e4m3 terms, the weight and the f32 ``[2 * rows, n]`` result."""
    return rows * k * (2 + 8 + 8 + 2) + k * n + 2 * rows * n * 4 + _VMEM_MARGIN


def _kernel(x_ref, s_ref, w_ref, y_ref):
    rows = x_ref.shape[0]
    # As `fp8_split.xla_split_dot`: hi = e4m3(x / s), lo = e4m3((x / s - hi) * 16).
    xs = x_ref[...].astype(jnp.float32) / s_ref[...].reshape(rows, 1)
    xs = jnp.concatenate([xs, xs], axis=0)
    lo = (xs - xs.astype(jnp.float8_e4m3fn).astype(jnp.float32)) * _SPLIT_LO
    is_hi = jax.lax.broadcasted_iota(jnp.int32, xs.shape, 0) < rows
    terms = jnp.where(is_hi, xs, lo).astype(jnp.float8_e4m3fn)
    y_ref[...] = jnp.dot(terms, w_ref[...], preferred_element_type=jnp.float32)


@jax.jit
def split_dot(x: jax.Array, s: jax.Array, w: jax.Array) -> jax.Array:
    """f32 ``[hi; lo] @ w`` for rows ``x [T, K]``, their power-of-two scales
    ``s [T, 1]`` and an e4m3 ``w [K, N]``; every operand in VMEM."""
    rows, k = x.shape
    n = w.shape[1]
    vmem = pl.BlockSpec(memory_space=pltpu.VMEM)
    return pl.pallas_call(
        _kernel,
        in_specs=[vmem, vmem, vmem],
        out_specs=vmem,
        out_shape=jax.ShapeDtypeStruct((2 * rows, n), jnp.float32),
        compiler_params=pltpu.CompilerParams(
            vmem_limit_bytes=vmem_limit_bytes(rows, k, n)
        ),
        name="minimax_m3_split_e4m3_dot",
    )(x, s.reshape(rows), w)
