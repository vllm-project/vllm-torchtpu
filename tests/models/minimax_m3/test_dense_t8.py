# SPDX-License-Identifier: Apache-2.0
"""TPU_MINIMAX_M3_DENSE_T8_MODE: few-row e4m3 linears in one Pallas kernel
(kernels/fp8_rows.py, interpret mode on CPU).

- "split": bitwise the XLA split with the exact power-of-two scale
  (TPU_MINIMAX_M3_FP8_SPLIT_BF16's math) on CPU, and within bf16 rounding of
  an f64 oracle.
- "bf16": x @ bf16(w), within bf16 rounding of the oracle.
- Flag off: `apply` routing is unchanged (needs torch_tpu, else skipped)."""

import functools
import importlib.util
import pathlib

import jax
import jax.numpy as jnp
import numpy as np
import pytest

_ROOT = pathlib.Path(__file__).parents[3] / "src/vllm_torchtpu/models/minimax_m3"


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, _ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


fp8_rows = _load("fp8_rows_t8", "kernels/fp8_rows.py")
fp8_split = _load("fp8_split_t8", "fp8_split.py")

# Served per-core shapes (TP8): qkv, o_proj, shared gate_up, shared down.
SHAPES = [(6144, 1536), (1024, 6144), (6144, 768), (384, 6144)]


def _act(rows, k, seed):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((rows, k)).astype(np.float32)
    x[:, rng.choice(k, 24, replace=False)] *= 60.0
    x[0] = 0.0
    if rows > 2:
        x[1] *= 1e-6
        x[2] = rng.standard_normal(k) * 3000.0
    return jnp.asarray(x, jnp.bfloat16)


def _w(k, n, seed):
    rng = np.random.default_rng(seed)
    w = jnp.asarray(rng.standard_normal((k, n)) * 40.0, jnp.float8_e4m3fn)
    s = jnp.asarray(2.0 ** rng.integers(-12, -7, n), jnp.bfloat16)
    return w, s


def _kernel(mode, x, w, ws):
    return fp8_rows.e4m3_rows_matmul(x, w, ws, mode=mode, interpret=True)


def _u16(a):
    return np.asarray(jax.lax.bitcast_convert_type(a, jnp.uint16))


def _oracle(x, w, ws):
    return (np.asarray(x, np.float64) @ np.asarray(w, np.float64)) * np.asarray(ws, np.float64)


def _rel(a, b):
    live = np.abs(b).sum(axis=1) > 0
    return np.linalg.norm(np.asarray(a, np.float64)[live] - b[live]) / np.linalg.norm(b[live])


@pytest.mark.parametrize("rows", [8, 16, 24, 32])
@pytest.mark.parametrize("k,n", SHAPES[:2])
def test_split_bitwise_vs_xla_exact_split(rows, k, n):
    x = _act(rows, k, rows + k)
    w, ws = _w(k, n, rows)
    ref = jax.jit(functools.partial(fp8_split.split_e4m3_matmul, bf16=True))(x, w, ws)
    np.testing.assert_array_equal(_u16(ref), _u16(_kernel("split", x, w, ws)))


@pytest.mark.parametrize("rows", [8, 32])
@pytest.mark.parametrize("k,n", SHAPES)
@pytest.mark.parametrize("vmem", [False, True])
@pytest.mark.parametrize("mode", fp8_rows.MODES)
def test_vs_oracle(mode, vmem, rows, k, n):
    """Within bf16 output rounding of the f64 oracle, and no further than the
    served XLA split (default flags)."""
    x = _act(rows, k, 7 * rows + n)
    w, ws = _w(k, n, n)
    oracle = _oracle(x, w, ws)
    got = np.asarray(fp8_rows.e4m3_rows_matmul(x, w, ws, mode=mode, vmem=vmem, interpret=True), np.float64)
    served = np.asarray(jax.jit(fp8_split.split_e4m3_matmul)(x, w, ws), np.float64)
    assert _rel(got, oracle) < 4e-3
    assert _rel(got, oracle) <= _rel(served, oracle) * 1.05 + 1e-6, (_rel(got, oracle), _rel(served, oracle))


def test_pow2_ceil_exact():
    q = jnp.asarray([1e-30, 0.25, 0.3, 1.0, 1.0000001, 3.0, 448.0, 7e20], jnp.float32)
    got = np.asarray(fp8_rows._pow2_ceil(q))
    np.testing.assert_array_equal(got, np.asarray(fp8_split._pow2_scale(q * 448.0)))
    np.testing.assert_array_equal(got, 2.0 ** np.ceil(np.log2(np.asarray(q, np.float64))))


def test_mutation_detected(monkeypatch):
    """Dropping the residual term (single e4m3 term) is caught by the oracle
    bound the kernel passes."""
    k, n, rows = 512, 384, 8  # a shape no other test compiles (jit cache)
    x = _act(rows, k, 3)
    w, ws = _w(k, n, 3)
    oracle = _oracle(x, w, ws)
    monkeypatch.setattr(fp8_rows, "_SPLIT_LO", 1e-30)  # lo term flushed to 0: hi only
    bad = np.asarray(_kernel("split", x, w, ws), np.float64)
    assert not (_rel(bad, oracle) < 4e-3)


def test_routing_flag_off_and_on(monkeypatch):
    torch = pytest.importorskip("torch")
    pytest.importorskip("torch_tpu")
    from vllm_torchtpu import envs
    from vllm_torchtpu.models.minimax_m3 import quant

    layer = torch.nn.Module()
    layer.prefix = "model.layers.3.self_attn.qkv_proj"
    monkeypatch.setattr(envs, "TPU_MINIMAX_M3_DENSE_T8_MODE", "")
    assert quant._t8_mode(layer, 8) == ""
    monkeypatch.setattr(envs, "TPU_MINIMAX_M3_DENSE_T8_MODE", "split")
    monkeypatch.setattr(envs, "TPU_MINIMAX_M3_DENSE_T8_MAX_ROWS", 32)
    monkeypatch.setattr(envs, "TPU_MINIMAX_M3_DENSE_T8_LINEARS", "")
    assert quant._t8_mode(layer, 8) == "split"
    assert quant._t8_mode(layer, 48) == ""
    monkeypatch.setattr(envs, "TPU_MINIMAX_M3_DENSE_T8_LINEARS", "o_proj")
    assert quant._t8_mode(layer, 8) == ""


@pytest.mark.parametrize("rows", [8, 24])
def test_split_vmem_and_blocked_bitwise(rows):
    """Whole-VMEM, one-block and multi-block column tilings give the same bits."""
    k, n = 1024, 6144
    x = _act(rows, k, 11 + rows)
    w, ws = _w(k, n, 11)
    f = functools.partial(fp8_rows.e4m3_rows_matmul, mode="split", interpret=True)
    a = f(x, w, ws)
    np.testing.assert_array_equal(_u16(a), _u16(f(x, w, ws, vmem=True)))
    np.testing.assert_array_equal(_u16(a), _u16(f(x, w, ws, block_n=1536)))


def test_default_block_n():
    assert fp8_rows.default_block_n(6144, 1536) == 256
    assert fp8_rows.default_block_n(1024, 6144) == 1536
    assert fp8_rows.default_block_n(6144, 768) == 256
    assert 6144 % fp8_rows.default_block_n(1536, 6144) == 0
