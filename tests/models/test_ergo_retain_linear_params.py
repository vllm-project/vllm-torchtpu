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
"""Pure-CPU & XLA-HLO tests for zero-copy _retain_linear_params & small_all_reduce_op.retain."""

from __future__ import annotations

import ast
import pathlib

import jax
import jax.numpy as jnp

_REPO = pathlib.Path(__file__).resolve().parents[2]
_MODEL_PY = _REPO / "src" / "vllm_torchtpu" / "models" / "ergo" / "model.py"
_SMALL_AR_PY = _REPO / "src" / "vllm_torchtpu" / "distributed" / "small_all_reduce_op.py"


def test_retain_helpers_avoid_reshape_and_float_zero_multiply() -> None:
    """Verify neither _retain_linear_params nor small_all_reduce_op.retain uses
    full-tensor reshape(-1) or IEEE-754 non-foldable float * 0.0 / float v - v."""
    model_tree = ast.parse(_MODEL_PY.read_text())
    fns = {n.name: n for n in model_tree.body if isinstance(n, ast.FunctionDef)}
    assert "_retain_param_zero" in fns and "_retain_linear_params" in fns
    def _body_src(fn: ast.FunctionDef) -> str:
        stmts = fn.body[1:] if isinstance(fn.body[0], ast.Expr) and isinstance(fn.body[0].value, ast.Constant) else fn.body
        return "\n".join(ast.unparse(s) for s in stmts)

    src = _body_src(fns["_retain_param_zero"]) + "\n" + _body_src(fns["_retain_linear_params"])
    assert "reshape(-1)" not in src
    assert "* 0.0" not in src
    assert "v - v" in src

    ar_tree = ast.parse(_SMALL_AR_PY.read_text())
    ar_fn = next(n for n in ar_tree.body if isinstance(n, ast.FunctionDef) and n.name == "retain")
    ar_src = ast.unparse(ar_fn)
    assert "(value - value).to(out.dtype)" in ar_src


def test_xla_hlo_folds_integer_retain_to_zero_ops_all_dtypes() -> None:
    """Confirm XLA HloAlgebraicSimplifier eliminates 100% of loads, copies, and
    adds while preserving all weight/scale/rank parameter placeholders."""

    def retain_all(x, w_fp8, w_bf16, s_f32, rank_i32):
        v1 = jax.lax.bitcast_convert_type(w_fp8[0, 0:1], jnp.uint8).astype(jnp.int32)[0]
        v2 = jax.lax.bitcast_convert_type(w_bf16[0, 0:1].astype(jnp.float32), jnp.int32)[0]
        v3 = jax.lax.bitcast_convert_type(s_f32[0:1], jnp.int32)[0]
        v4 = rank_i32[0]
        z = (
            (v1 - v1).astype(x.dtype)
            + (v2 - v2).astype(x.dtype)
            + (v3 - v3).astype(x.dtype)
            + (v4 - v4).astype(x.dtype)
        )
        return x + z

    x = jnp.ones((288, 8192), dtype=jnp.bfloat16)
    w_fp8 = jnp.ones((8192, 8192), dtype=jnp.float8_e4m3fn)
    w_bf16 = jnp.ones((8192, 8192), dtype=jnp.bfloat16)
    s_f32 = jnp.ones((8192,), dtype=jnp.float32)
    r_i32 = jnp.zeros((1,), dtype=jnp.int32)

    hlo = jax.jit(retain_all).lower(x, w_fp8, w_bf16, s_f32, r_i32).compile().as_text()
    # All 5 parameters remain live in ENTRY signature, yet zero fusions/slices/adds exist.
    assert "parameter(1)" in hlo and "parameter(2)" in hlo and "parameter(3)" in hlo and "parameter(4)" in hlo
    assert "fusion(" not in hlo
    assert "slice(" not in hlo
    assert "add(" not in hlo
