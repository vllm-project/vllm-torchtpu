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
"""Per-head gated RMSNorm fused with dynamic per-row FP8 quantization.

For attention output ``o`` [T, H, D] and gate ``z`` [T, H * D]:
``y[t, h] = o[t, h] * rsqrt(mean(o[t, h] ** 2) + eps) * w * silu(z[t, h])``,
rounded to ``o.dtype`` as ``RMSNormGated`` returns it, then quantized per row
with ``quantize_block``, the function the FP8 linear's activation quantization
calls. Returns ``(q [T, H * D], scale [T, 1] float32)``.

Decode-sized steps run one Pallas call whose operands and results stay in
VMEM, so it reads ``z`` in the projection's row layout (no head-major
relayout of the gate) and writes rows the following matmul reads from VMEM.
Larger steps take the same math in XLA.
"""

import functools

import jax
import jax.experimental.pallas as pl
import jax.experimental.pallas.tpu as pltpu
import jax.numpy as jnp

from vllm_torchtpu.kernels.quantized_matmul.util import quantize_block

# Largest step (T * H * D elements) the VMEM-resident kernel takes; larger steps
# run in XLA. Compile-checked for tpu7x at T = 8..256 with H = 8, and at the same
# size with H = 16 and 32.
PALLAS_MAX_ELEMENTS = 256 * 8 * 128
_SUBLANES = 8
_LANES = 128


def _gated_norm(o, z, w, eps):
    """``RMSNormGated`` (per-head groups, norm before a silu gate) in float32."""
    x = o.astype(jnp.float32)
    var = jnp.mean(jnp.square(x), axis=-1, keepdims=True)
    x = x * jax.lax.rsqrt(var + eps) * w
    zf = z.astype(jnp.float32)
    return x * (zf * jax.nn.sigmoid(zf))


def reference(o, z, w, eps, quant_dtype=jnp.float8_e4m3fn):
    """The XLA path: the kernel's math; per-head sums may reduce in another order."""
    t, h, d = o.shape
    y = _gated_norm(o, z.reshape(t, h, d), w, eps).astype(o.dtype)
    q, scale = quantize_block(y.reshape(t, h * d), axis=1, target_dtype=quant_dtype)
    return q, scale.astype(jnp.float32)


def _kernel(o_ref, z_ref, w_ref, q_ref, s_ref, xn_ref, *, eps):
    t, h, d = o_ref.shape
    x = o_ref[...].astype(jnp.float32).reshape(t * h, d)
    var = jnp.mean(jnp.square(x), axis=-1, keepdims=True)
    xn_ref[...] = x * jax.lax.rsqrt(var + eps) * w_ref[...]
    cols = []
    for head in range(h):
        # Rows head, head + h, ... of the [T * H, D] view are head `head` of
        # every token: a strided sublane read instead of a relayout.
        xn = xn_ref[pl.ds(head, t, stride=h), :]
        zf = z_ref[:, head * d : (head + 1) * d].astype(jnp.float32)
        cols.append(xn * (zf * jax.nn.sigmoid(zf)))
    # Quantized in o's dtype, as the unfused FP8 linear quantizes the norm's
    # output, so only the per-head sums' order differs from that path.
    y = jnp.concatenate(cols, axis=1).astype(o_ref.dtype)
    q, scale = quantize_block(y, axis=1, target_dtype=q_ref.dtype)
    q_ref[...] = q
    # Lane-broadcast [T, 128] store; the caller slices column 0.
    s_ref[...] = jnp.broadcast_to(scale.astype(jnp.float32), s_ref.shape)


def _use_pallas(t, h, d):
    return (
        t * h * d <= PALLAS_MAX_ELEMENTS
        and t % _SUBLANES == 0
        and h % _SUBLANES == 0
        and d % _LANES == 0
    )


def gated_rmsnorm_fp8(o, z, w, eps, quant_dtype=jnp.float8_e4m3fn, interpret=False):
    """o: [T, H, D] bf16; z: [T, H * D] bf16; w: [D] float32 multiplier.
    `interpret` runs the Pallas call in interpret mode (CPU tests)."""
    t, h, d = o.shape
    if z.shape != (t, h * d) or w.shape != (d,):
        raise ValueError(
            f"gated_rmsnorm_fp8 expects z [{t}, {h * d}] and w [{d}], got "
            f"z {z.shape} and w {w.shape}"
        )
    if not _use_pallas(t, h, d):
        return reference(o, z, w, eps, quant_dtype)
    vmem = pl.BlockSpec(memory_space=pltpu.VMEM)
    q, s_wide = pl.pallas_call(
        functools.partial(_kernel, eps=float(eps)),
        out_shape=[
            jax.ShapeDtypeStruct((t, h * d), quant_dtype),
            jax.ShapeDtypeStruct((t, _LANES), jnp.float32),
        ],
        in_specs=[vmem, vmem, vmem],
        out_specs=[vmem, vmem],
        scratch_shapes=[pltpu.VMEM((t * h, d), jnp.float32)],
        name="gated_rmsnorm_fp8",
        interpret=interpret,
    )(o, z, w.reshape(1, d).astype(jnp.float32))
    return q, s_wide[:, :1]
