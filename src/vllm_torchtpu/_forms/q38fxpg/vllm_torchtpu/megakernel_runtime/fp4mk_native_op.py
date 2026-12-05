# SPDX-License-Identifier: Apache-2.0
"""q38 FP4MK-ASFIX v1.2: the JAX side of `weight_collector.fp4mk_native`, the one-time load transform that gives the
FP4 megakernel expert weights their OWN native-fp4 buffers (instead of the dtype view `q.view(float4_e2m1fn_x2)`, which
torch_tpu re-materialized as a tt_jit as_strided program before every decode step: ~103 ms per step in T32v J-f).

This module deliberately has NO `from __future__ import annotations`. torch_tpu's `pallas.jax_op` verifies the JAX
function's signature when the op is built and accepts only jax.Array / POD annotations (a string annotation is resolved
in the defining module's globals). weight_collector.py has the future import and no module-level `jax`; its
`(w_u8: Any) -> Any` was rejected on TPU (T33q q38-mkasfix-r1-c16-f j-5473cd73: 'ValueError: Invalid signature for
JAX function'). Here the annotations are the `jax.Array` object itself, as in layers/core/fused_moe_gmm.py
`unpack_fp4_to_e2m1`, which layers/adapter/fused_moe.py builds into the load-time op `pallas::nvfp4_load_kmajor` the
same way (cached once, no register_fake: a load-time op is called eagerly and never traced).
"""

import jax
import jax.numpy as jnp


def fp4mk_native_jax(w_u8: jax.Array) -> jax.Array:
    """uint8 e2m1 codes `[..., N // 2]` (two per byte, element 2j in the LOW nibble) -> native `float4_e2m1fn`
    `[..., N]`: fused_moe_gmm.unpack_fp4_to_e2m1 without its transpose (the FP4MK codes are already K-major).
    torch_tpu hands a float4_e2m1fn `[..., N]` result back as torch.float4_e2m1fn_x2 `[..., N // 2]` (two values per
    byte, last dim halved; distributed/sharded_jax_op._placeholder reproduces that rule), i.e. the shape of the codes."""
    fp4 = jax.lax.bitcast_convert_type(w_u8, jnp.float4_e2m1fn)  # [..., N // 2, 2]
    return fp4.reshape(*w_u8.shape[:-1], -1)  # [..., N]
