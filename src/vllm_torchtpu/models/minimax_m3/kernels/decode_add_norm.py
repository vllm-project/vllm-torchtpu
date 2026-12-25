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
"""A decode step's residual add + Gemma RMSNorm in one pass over rows held in
VMEM (TPU_MINIMAX_M3_DECODE_ADD_NORM).

``x [T, H]`` and ``residual [T, H]`` bf16, ``weight [H]`` the f32 Gemma weight
(``1 + w``). Returns the normed rows and the new residual, both bf16, with the
`tpu` IR provider's rounding points (layers/adapter/ir_ops.py
``fused_add_rms_norm``): the sum rounds to bf16 and that rounded sum is
normalized in f32 and rounded once. The f32 mean square is a different sum
order than XLA's reduce, so a rare element can round one bf16 step apart.

XLA runs this as two fusions per layer (sum + mean square, then the normalize),
each a full pass over the rows; at the 96-row decode bucket the second one
costs several times its standalone time in the 60-layer program.
"""

import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

# 16 bf16 rows are one packed sublane tile; 1024 lanes keep a block's f32 sum
# of squares and operands well inside the vreg file.
ROW_BLOCK = 16
LANE_CHUNK = 1024
# Every operand is held whole in VMEM and the row blocks are unrolled: a
# decode-sized step only.
MAX_ROWS = 256
# The decoder layer's norms the kernel can stand in for.
NORMS = ("input_layernorm", "post_attention_layernorm")


def _kernel(eps, res_hbm, x_ref, r_ref, w_ref, normed_ref, res_out, *scratch):
    """``res_hbm``: ``res_out`` is in HBM; each row block's sum goes to a VMEM
    scratch and is copied out while the next blocks compute."""
    res_ref, sem = scratch if res_hbm else (res_out, None)
    rows, hidden = x_ref.shape
    chunks = [pl.ds(c * LANE_CHUNK, LANE_CHUNK) for c in range(hidden // LANE_CHUNK)]

    def copy_out(rs):
        return pltpu.make_async_copy(res_ref.at[rs], res_out.at[rs], sem)

    def block(i, carry):
        rs = pl.ds(pl.multiple_of(i * ROW_BLOCK, ROW_BLOCK), ROW_BLOCK)
        acc = jnp.zeros((ROW_BLOCK, LANE_CHUNK), jnp.float32)
        for cs in chunks:
            s = x_ref[rs, cs].astype(jnp.float32) + r_ref[rs, cs].astype(jnp.float32)
            s = s.astype(jnp.bfloat16)
            res_ref[rs, cs] = s
            sf = s.astype(jnp.float32)
            acc = acc + sf * sf
        if res_hbm:
            copy_out(rs).start()
        inv = jax.lax.rsqrt(jnp.sum(acc, axis=-1, keepdims=True) / hidden + eps)
        for cs in chunks:
            sf = res_ref[rs, cs].astype(jnp.float32)
            normed_ref[rs, cs] = (sf * inv * w_ref[:, cs]).astype(jnp.bfloat16)
        return carry

    blocks = rows // ROW_BLOCK
    jax.lax.fori_loop(0, blocks, block, 0, unroll=True)
    if res_hbm:
        for _ in range(blocks):  # every block's copy has the same size
            copy_out(pl.ds(0, ROW_BLOCK)).wait()


def applies(rows: int, hidden: int) -> bool:
    """Whether `add_norm` takes a ``[rows, hidden]`` step."""
    return rows <= MAX_ROWS and rows % ROW_BLOCK == 0 and hidden % LANE_CHUNK == 0


def parse_spec(spec: str) -> dict[str, tuple[int, int]]:
    """TPU_MINIMAX_M3_DECODE_ADD_NORM (``name@lo-hi`` entries, "," or ";"
    separated, ``name`` one of `NORMS`) as {norm name: (lo, hi)} token ranges.

    ``lo < hi <= MAX_ROWS``: the forward compares the traced token count with
    the range, and a single-size range (``lo == hi``) would specialize the
    dynamic token dimension to one value, which the compile refuses."""
    out = {}
    for entry in spec.replace(";", ",").split(","):
        entry = entry.strip()
        if not entry:
            continue
        name, at, span = entry.partition("@")
        lo, dash, hi = span.partition("-")
        ok = name in NORMS and at and dash and lo.isdigit() and hi.isdigit()
        if not ok or not int(lo) < int(hi) <= MAX_ROWS:
            raise ValueError(
                f"TPU_MINIMAX_M3_DECODE_ADD_NORM entry {entry!r} is not name@lo-hi "
                f"with name in {NORMS} and lo < hi <= {MAX_ROWS}"
            )
        out[name] = (int(lo), int(hi))
    return out


@functools.partial(jax.jit, static_argnames=("eps", "residual_to_hbm", "interpret"))
def add_norm(
    x: jax.Array,
    residual: jax.Array,
    weight: jax.Array,
    *,
    eps: float,
    residual_to_hbm: bool = False,
    interpret: bool = False,
) -> tuple[jax.Array, jax.Array]:
    """(rms_norm(bf16(x + residual)) * weight, bf16(x + residual)), every
    operand in VMEM; with ``residual_to_hbm`` the new residual is written to
    HBM by the kernel itself (XLA would evict it there across the MoE)."""
    rows, hidden = x.shape
    assert applies(rows, hidden), (rows, hidden)
    vmem = pl.BlockSpec(memory_space=pltpu.VMEM)
    row_bytes = rows * hidden * 2
    res_spec, scratch = vmem, []
    if residual_to_hbm:
        res_spec = pl.BlockSpec(memory_space=pl.ANY)
        scratch = [pltpu.VMEM((rows, hidden), jnp.bfloat16), pltpu.SemaphoreType.DMA]
    return pl.pallas_call(
        functools.partial(_kernel, eps, residual_to_hbm),
        in_specs=[vmem, vmem, vmem],
        out_specs=[vmem, res_spec],
        scratch_shapes=scratch,
        out_shape=[jax.ShapeDtypeStruct((rows, hidden), jnp.bfloat16)] * 2,
        compiler_params=pltpu.CompilerParams(
            vmem_limit_bytes=4 * row_bytes + (8 << 20)
        ),
        interpret=interpret,
        name="minimax_m3_decode_add_norm",
    )(x, residual, weight.reshape(1, hidden).astype(jnp.float32))
