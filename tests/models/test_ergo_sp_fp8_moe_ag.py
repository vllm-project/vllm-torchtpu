"""Unit tests for ERGO_SP_FP8_MOE_AG and fp8_linear_op dequantization."""
from __future__ import annotations

import ast
import pathlib
import sys
import types

import jax
import jax.numpy as jnp
import numpy as np
import pytest

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
_SRC_ROOT = _REPO_ROOT / "src"
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))


def _ensure_lightweight_pkg_stubs() -> None:
    try:
        import torch  # noqa: F401
        return
    except ImportError:
        pass
    for pkg_name, pkg_path in [
        ("vllm_torchtpu", _SRC_ROOT / "vllm_torchtpu"),
        ("vllm_torchtpu.kernels", _SRC_ROOT / "vllm_torchtpu" / "kernels"),
        (
            "vllm_torchtpu.kernels.quantized_matmul",
            _SRC_ROOT / "vllm_torchtpu" / "kernels" / "quantized_matmul",
        ),
    ]:
        if pkg_name not in sys.modules:
            mod = types.ModuleType(pkg_name)
            mod.__path__ = [str(pkg_path)]
            sys.modules[pkg_name] = mod


_ensure_lightweight_pkg_stubs()

from vllm_torchtpu.kernels.quantized_matmul.util import (  # noqa: E402
    quantize_tensor,
    xla_prequantized_matmul,
)


def _quantize_fp8_activations_ref(x: jax.Array) -> tuple[jax.Array, jax.Array]:
    x_q, x_scale = quantize_tensor(x, jnp.float8_e4m3fn)
    return jax.lax.bitcast_convert_type(x_q, jnp.uint8), x_scale


def _dequantize_fp8_activations_ref(x_q: jax.Array, x_scale: jax.Array) -> jax.Array:
    x_q_fp8 = jax.lax.bitcast_convert_type(x_q, jnp.float8_e4m3fn)
    return (x_q_fp8.astype(jnp.float32) * x_scale).astype(jnp.bfloat16)


def test_fp8_quantize_dequantize_roundtrip_parity() -> None:
    """Verify per-row E4M3FN quantize->dequantize preserves Ergo RMSNorm activations."""
    rng = np.random.default_rng(123)
    # Typical RMSNorm'd hidden states + zero rows (padded) + mild outliers.
    x = rng.standard_normal((64, 512)).astype(np.float32)
    x /= np.sqrt(np.mean(x**2, axis=-1, keepdims=True) + 1e-12)
    x[0] = 0.0  # all-zero padded row must stay finite 0
    x[1, 0] = 15.0  # outlier channel
    x_bf16 = jnp.asarray(x, dtype=jnp.bfloat16)

    x_q, x_scale = _quantize_fp8_activations_ref(x_bf16)
    assert x_q.dtype == jnp.uint8 and x_q.shape == x_bf16.shape
    assert x_scale.dtype == jnp.float32 and x_scale.shape == (64, 1)

    x_rec = _dequantize_fp8_activations_ref(x_q, x_scale)
    assert x_rec.dtype == jnp.bfloat16 and x_rec.shape == x_bf16.shape

    rec_np = np.asarray(x_rec, dtype=np.float64)
    ref_np = np.asarray(x_bf16, dtype=np.float64)
    assert np.all(np.isfinite(rec_np))
    np.testing.assert_array_equal(rec_np[0], 0.0)

    cos = float(
        np.dot(ref_np.ravel(), rec_np.ravel())
        / (np.linalg.norm(ref_np) * np.linalg.norm(rec_np))
    )
    rel_l2 = float(np.linalg.norm(rec_np - ref_np) / np.linalg.norm(ref_np))
    assert cos >= 0.9994, f"cos={cos}, rel_l2={rel_l2}"
    assert rel_l2 <= 0.035, f"cos={cos}, rel_l2={rel_l2}"

    # Verify pre-quantized matmul matches dequantized matmul closely.
    w_f32 = rng.standard_normal((512, 256)).astype(np.float32) * 0.05
    w_q, w_scale = quantize_tensor(jnp.asarray(w_f32, dtype=jnp.bfloat16), jnp.float8_e4m3fn, dim=0)
    w_scale_1d = w_scale.reshape(-1)
    y_preq = xla_prequantized_matmul(
        jax.lax.bitcast_convert_type(x_q, jnp.float8_e4m3fn),
        x_scale,
        w_q,
        w_scale_1d,
        out_dtype=jnp.bfloat16,
    )
    y_ref = (x_rec.astype(jnp.float32) @ (w_q.astype(jnp.float32) * w_scale_1d[None, :])).astype(
        jnp.bfloat16
    )
    np.testing.assert_allclose(
        np.asarray(y_preq, dtype=np.float32),
        np.asarray(y_ref, dtype=np.float32),
        rtol=2e-2,
        atol=2e-2,
    )


def test_fp8_linear_op_signatures_non_union() -> None:
    """Guard against #2507: all pallas.jax_op JAX targets in fp8_linear_op.py
    must have concrete non-Union parameter and return annotations."""
    op_path = _SRC_ROOT / "vllm_torchtpu" / "layers" / "adapter" / "custom_ops" / "fp8_linear_op.py"
    tree = ast.parse(op_path.read_text())
    targets = {
        "_quantize_fp8_activations_jax",
        "_dequantize_fp8_activations_jax",
        "_prequantized_fp8_matmul_jax",
    }
    found = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name in targets:
            found[node.name] = node
    assert set(found) == targets
    for name, node in found.items():
        assert node.returns is not None, f"{name} missing return annotation"
        ret_src = ast.unparse(node.returns)
        assert "|" not in ret_src and "Union" not in ret_src, f"{name} Union return: {ret_src}"
        for arg in node.args.args:
            assert arg.annotation is not None, f"{name} arg {arg.arg} missing annotation"
            arg_src = ast.unparse(arg.annotation)
            assert "|" not in arg_src and "Union" not in arg_src


def test_model_sp_fp8_moe_ag_wiring() -> None:
    """Verify ERGO_SP_FP8_MOE_AG defaults off, routes on BF16 x_sp before quant,
    and arms fp8_linear_op cleanly."""
    model_src = (_SRC_ROOT / "vllm_torchtpu" / "models" / "ergo" / "model.py").read_text()
    assert '_env_bool("ERGO_SP_FP8_MOE_AG", False)' in model_src
    # Confirm self.route(x_sp) appears before quantize_fp8_activations inside _sp_fp8_moe_ag branch.
    idx_branch = model_src.index('if getattr(self, "_sp_fp8_moe_ag", False):')
    snippet = model_src[idx_branch : idx_branch + 1000]
    assert snippet.index("self.route(x_sp)") < snippet.index("quantize_fp8_activations(x_sp)")
    assert "dequantize_fp8_activations(" in model_src
    assert "_shared_expert_prequant(" in model_src
