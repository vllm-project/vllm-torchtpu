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
"""One pass over a sequence-parallel token shard: residual add, Gemma RMSNorm
and per-row e4m3 quantization of the normed rows for the next all-gather.

``shard [S, H]`` bf16 plus a bf16 update ``[S, H]`` (a reduce-scatter
output). Outputs the new residual (bf16), the normed rows as e4m3 and their
per-row scale ``amax / 448``. Rounding points follow model.py's unfused
chain: the residual sum rounds to bf16, the norm runs in f32 (the TPU
``rms_norm`` provider) and rounds to bf16 before the amax and quantization;
the quantization multiplies by the scale's reciprocal, so a rare element can
land one e4m3 step from the unfused ``x / scale``.
As XLA fusions the chain re-read the shard three times (add + stats, amax,
quantize: 31.8 us per 1024-row shard against ~12 us for one pass, tpu7x).
"""

import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

FP8 = jnp.float8_e4m3fn
FP8_MAX = 448.0
BLOCK_ROWS = 128
# Rows of one e4m3 output tile: a block shorter than the shard keeps whole ones.
_ROW_TILE = 32


def _legacy() -> bool:
    from vllm_torchtpu import envs

    return bool(envs.TPU_MINIMAX_M3_SP_PREFILL_LEGACY)


def step_rows(rows: int, max_rows: int = BLOCK_ROWS) -> int | None:
    """Rows of one grid step over a ``rows``-row shard: all of them up to
    ``max_rows``, else the largest divisor of ``rows`` up to ``max_rows`` in
    whole e4m3 tiles (a 480-row SP piece: 96); None when none divides.
    TPU_MINIMAX_M3_SP_PREFILL_LEGACY: ``max_rows`` itself or nothing."""
    if rows <= max_rows:
        return rows
    if _legacy():
        return max_rows if rows % max_rows == 0 else None
    for tm in range(max_rows - max_rows % _ROW_TILE, 0, -_ROW_TILE):
        if rows % tm == 0:
            return tm
    return None


def _kernel_legacy(eps, shard_ref, upd_ref, w_ref, res_ref, normed_ref, scale_ref):
    """`_kernel` in the DCP-2 points' form (TPU_MINIMAX_M3_SP_PREFILL_LEGACY):
    the residual summed in f32, the scale from the bf16 rows' amax."""
    r = shard_ref[...].astype(jnp.float32) + upd_ref[...].astype(jnp.float32)
    r = r.astype(jnp.bfloat16)
    res_ref[...] = r
    rf = r.astype(jnp.float32)
    var = jnp.mean(rf * rf, axis=-1, keepdims=True)
    normed = (rf * jax.lax.rsqrt(var + eps) * w_ref[...]).astype(jnp.bfloat16)
    nf = normed.astype(jnp.float32)
    scale = jnp.maximum(jnp.max(jnp.abs(nf), axis=-1, keepdims=True), 1e-12) / FP8_MAX
    normed_ref[...] = (nf * (1.0 / scale)).astype(FP8)
    scale_ref[...] = scale


def _kernel(eps, shard_ref, upd_ref, w_ref, res_ref, normed_ref, scale_ref):
    # bf16(f32 sum) rounds twice, which equals one rounding when the wider
    # format has at least 2 * 8 + 2 significand bits (f32: 24): a bf16 add.
    r = shard_ref[...] + upd_ref[...]
    res_ref[...] = r
    rf = r.astype(jnp.float32)
    var = jnp.mean(rf * rf, axis=-1, keepdims=True)
    normed = rf * jax.lax.rsqrt(var + eps) * w_ref[...]
    nf = normed.astype(jnp.bfloat16).astype(jnp.float32)
    # Rounding is monotonic: the bf16 of the f32 amax is the amax of the bf16 rows.
    amax = jnp.max(jnp.abs(normed), axis=-1, keepdims=True)
    amax = amax.astype(jnp.bfloat16).astype(jnp.float32)
    scale = jnp.maximum(amax, 1e-12) / FP8_MAX
    normed_ref[...] = (nf * (1.0 / scale)).astype(FP8)
    scale_ref[...] = scale


@functools.partial(jax.jit, static_argnames=("eps", "block_rows", "interpret"))
def add_norm_quant(
    shard: jax.Array,
    update: jax.Array,
    weight: jax.Array,
    *,
    eps: float,
    block_rows: int = BLOCK_ROWS,
    interpret: bool = False,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """(shard + update, e4m3 rows of rms_norm(shard + update) * weight, their
    f32 scales [S, 1]). ``weight`` is the f32 Gemma weight (1 + w), ``[H]``."""
    rows, hidden = shard.shape
    tm = step_rows(rows, block_rows)
    assert tm is not None, (rows, block_rows)
    row = pl.BlockSpec((tm, hidden), lambda i: (i, 0))
    col = pl.BlockSpec((tm, 1), lambda i: (i, 0))
    w_spec = pl.BlockSpec((1, hidden), lambda i: (0, 0))
    return pl.pallas_call(
        functools.partial(_kernel_legacy if _legacy() else _kernel, eps),
        grid=(rows // tm,),
        in_specs=[row, row, w_spec],
        out_specs=[row, row, col],
        out_shape=[
            jax.ShapeDtypeStruct((rows, hidden), jnp.bfloat16),
            jax.ShapeDtypeStruct((rows, hidden), FP8),
            jax.ShapeDtypeStruct((rows, 1), jnp.float32),
        ],
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel",), vmem_limit_bytes=48 << 20
        ),
        interpret=interpret,
    )(shard, update, weight.reshape(1, hidden).astype(jnp.float32))
