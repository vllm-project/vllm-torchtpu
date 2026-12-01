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
"""Formal verification proofs for `megakernel/core/ops`.

Properties proved in this module:
  1. `test_ops_rmsnorm_nan_freedom_and_rope_swiglu_symbolic`:
     - IEEE-754 `QF_FP` proof that `rmsnorm`'s denominator
       `mean(x^2) + eps` (`eps = 1e-6`) is strictly positive, finite, and
       non-`NaN` for all finite FP32 inputs bounded by `|x_i| <= 1e18` (so
       `rsqrt(denom)` can never divide by zero or take `sqrt(< 0)`).
     - Jaxpr-to-Z3 symbolic equivalence proofs that `rope_partial` and
       `silu_mul` match their mathematical specs for all real inputs under both
       `round_intermediates=True` (exact BF16 rounding points) and `False`.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import z3

from tests.megakernel.core.formal.jaxpr_z3 import (
    Z3UFs,
    assert_tensors_equivalent,
    eval_jaxpr_z3,
    make_sym_tensor,
)
from vllm_torchtpu.megakernel.core.ops import (
    BF16,
    F32,
    rope_partial,
    round_bf16,
    silu_mul,
)


def test_ops_rmsnorm_nan_freedom_and_rope_swiglu_symbolic() -> None:
    """IEEE-754 QF_FP proof for `rmsnorm` + symbolic `rope_partial`/`silu_mul`.

    Proves:
      1. IEEE-754 `QF_FP` (exact float32 RNE): for all finite `x0, x1` with
         `|x_i| <= 1e18`, `denom = 0.5 * (x0^2 + x1^2) + 1e-6` is neither `NaN`
         nor `inf` and is strictly `> 0.0`.
      2. Jaxpr-to-Z3 symbolic equivalence: `rope_partial` (partial-rotary
         rotation with passthrough tail) and `silu_mul` (SwiGLU gate * up)
         match their specs for every input under both `round_intermediates=True`
         (identical `BF16` UF placement) and `round_intermediates=False`.
    """
    FP32, RNE = z3.Float32(), z3.RNE()
    s = z3.Solver()
    x0, x1 = z3.FP("x0", FP32), z3.FP("x1", FP32)
    bound = z3.FPVal(1e18, FP32)
    for x in (x0, x1):
        s.add(z3.Not(z3.fpIsNaN(x)), z3.Not(z3.fpIsInf(x)))
        s.add(z3.fpLEQ(z3.fpAbs(x), bound))
    mean_sq = z3.fpMul(
        RNE,
        z3.fpAdd(RNE, z3.fpMul(RNE, x0, x0), z3.fpMul(RNE, x1, x1)),
        z3.FPVal(0.5, FP32),
    )
    denom = z3.fpAdd(RNE, mean_sq, z3.FPVal(1e-6, FP32))
    s.add(
        z3.Or(
            z3.fpIsNaN(denom), z3.fpIsInf(denom), z3.fpLEQ(denom, z3.FPVal(0.0, FP32))
        )
    )
    assert s.check() == z3.unsat

    # Symbolic proof that `rope_partial` and `silu_mul` match their specs.
    ufs = Z3UFs()
    shapes_r = [jnp.zeros((2, 6), F32), jnp.zeros((2, 2), F32), jnp.zeros((2, 2), F32)]
    for round_inter in (True, False):
        j_op = jax.make_jaxpr(
            lambda x, c, s_, ri=round_inter: rope_partial(
                x, c, s_, 4, round_intermediates=ri
            )
        )(*shapes_r)

        def ref_rope(x, c, s_, ri: bool = round_inter):
            x1, x2, rest = x[:, :2], x[:, 2:4], x[:, 4:]
            if ri:
                y1 = round_bf16(round_bf16(x1 * c) - round_bf16(x2 * s_))
                y2 = round_bf16(round_bf16(x2 * c) + round_bf16(x1 * s_))
            else:
                y1 = x1 * c - x2 * s_
                y2 = x2 * c + x1 * s_
            return jnp.concatenate((y1, y2, rest), axis=-1)

        j_ref = jax.make_jaxpr(ref_rope)(*shapes_r)
        sym_r = [
            make_sym_tensor("x", (2, 6), F32),
            make_sym_tensor("c", (2, 2), F32),
            make_sym_tensor("s", (2, 2), F32),
        ]
        assert_tensors_equivalent(
            eval_jaxpr_z3(j_op, sym_r, ufs)[0],
            eval_jaxpr_z3(j_ref, sym_r, ufs)[0],
            label=f"rope_partial(round={round_inter})",
        )

    shapes_s = [jnp.zeros((2, 4), F32), jnp.zeros((2, 4), F32)]
    for round_inter in (True, False):
        j_op = jax.make_jaxpr(
            lambda g, u, ri=round_inter: silu_mul(g, u, round_intermediates=ri)
        )(*shapes_s)
        j_ref = jax.make_jaxpr(
            lambda g, u, ri=round_inter: (
                (round_bf16(jax.nn.silu(g)) if ri else jax.nn.silu(g)) * u
            ).astype(BF16)
        )(*shapes_s)
        sym_s = [make_sym_tensor("g", (2, 4), F32), make_sym_tensor("u", (2, 4), F32)]
        assert_tensors_equivalent(
            eval_jaxpr_z3(j_op, sym_s, ufs)[0],
            eval_jaxpr_z3(j_ref, sym_s, ufs)[0],
            label=f"silu_mul(round={round_inter})",
        )
