"""Unit tests for 2D (M, N)-tiled streaming W8A8 FP8 matmul (e4m3_dot.w8a8_dot_stream)."""

from __future__ import annotations

import math
import os
import types

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.kernels.quantized_matmul.util import xla_quantized_matmul
from vllm_torchtpu.models.minimax_m3.experimental.kernels import e4m3_dot


@pytest.mark.parametrize("rows", [64, 96, 128, 192, 256, 384, 512, 640, 768, 896, 1024])
@pytest.mark.parametrize("k,n", [(6144, 9856), (8192, 6144)])
def test_w8a8_tile_covers_all_ddp3_decode_buckets(rows: int, k: int, n: int):
    tile = e4m3_dot.w8a8_dot_stream_tile(rows, k, n)
    assert tile is not None, f"No (bm, bn) tile found for ({rows}, {k}, {n})"
    bm, bn = tile
    assert rows % bm == 0 and bm % 8 == 0
    assert n % bn == 0
    assert e4m3_dot.w8a8_dot_stream_vmem_bytes(rows, k, bm, bn) <= e4m3_dot._W8A8_MAX_VMEM


@pytest.mark.parametrize(
    "rows,k,n,bm,bn",
    [
        (16, 256, 512, 16, 256),  # bm == rows (1D N-tiled)
        (32, 256, 512, 16, 256),  # bm < rows (2D M+N-tiled)
        (256, 128, 256, 128, 256),  # multi-strip quant (bm == strip)
        (256, 128, 512, 256, 256),  # multi-strip quant (bm > strip=128)
    ],
)
def test_w8a8_dot_stream_interpret_parity(rows: int, k: int, n: int, bm: int, bn: int):
    rng = np.random.default_rng(123 + rows + bm)
    x_np = rng.standard_normal((rows, k)).astype(np.float32) * 3.0
    # Adversarial rows: all-zeros row and large outlier row (dynamic range > 448).
    x_np[0, :] = 0.0
    x_np[-1, :] *= 300.0
    w_np = np.clip(rng.standard_normal((k, n)).astype(np.float32) * 50.0, -448.0, 448.0)
    ws_np = (2.0 ** rng.integers(-6, 3, size=(n,))).astype(np.float32)

    x = jnp.asarray(x_np, dtype=jnp.bfloat16)
    w = jnp.asarray(w_np, dtype=jnp.float8_e4m3fn)
    ws = jnp.asarray(ws_np, dtype=jnp.bfloat16)

    got = e4m3_dot.w8a8_dot_stream(x, w, ws, bm, bn, interpret=True)
    ref = xla_quantized_matmul(x, w, ws, quantize_activation=True)

    g = np.asarray(got, dtype=np.float32)
    r = np.asarray(ref, dtype=np.float32)
    assert np.isfinite(g).all()
    assert np.all(g[0] == 0.0), "Zero input row must produce exact zero output row"
    cos = float(np.dot(g.ravel(), r.ravel()) / (np.linalg.norm(g) * np.linalg.norm(r)))
    sqnr = 10.0 * math.log10(np.mean(r**2) / max(float(np.mean((g - r) ** 2)), 1e-30))
    assert cos >= 0.99999, f"CosSim vs xla_quantized_matmul too low: {cos}"
    assert sqnr >= 45.0, f"SQNR vs xla_quantized_matmul too low: {sqnr:.2f} dB"


def test_quant_dp_w8a8_env_gate_positive_and_negative(monkeypatch):
    from vllm_torchtpu.models.minimax_m3.experimental import plan as model_plan
    from vllm_torchtpu.models.minimax_m3.experimental import quant

    layer = types.SimpleNamespace(prefix="layers.0.self_attn.qkv_proj")
    layer.__dict__[quant.DP_REPLICATED_ATTR] = True
    non_dp_layer = types.SimpleNamespace(prefix="layers.0.mlp.gate_up_proj")

    calls: list[str] = []
    monkeypatch.setattr(
        quant,
        "_w8a8_e4m3_stream_matmul",
        lambda x, w, s: (calls.append("w8a8"), jnp.zeros((x.shape[0], w.shape[1]), jnp.bfloat16))[1],
    )
    monkeypatch.setattr(
        quant,
        "split_e4m3_matmul",
        lambda x, w, s, **kw: (calls.append("split"), jnp.zeros((x.shape[0], w.shape[1]), jnp.bfloat16))[1],
    )

    x64 = jnp.zeros((64, 256), jnp.bfloat16)
    x256 = jnp.zeros((256, 256), jnp.bfloat16)
    w = jnp.zeros((256, 512), jnp.float8_e4m3fn)
    ws = jnp.ones((512,), jnp.bfloat16)

    monkeypatch.setattr(
        model_plan,
        "value",
        lambda k: {
            "fp8_w8a8_max_rows": 0,
            "fp8_cast_min_rows": 0,
            "fp8_split_min_rows": 1,
            "fp8_split_max_rows": 96,
            "fp8_split_bf16": True,
            "fp8_split_vmem_linears": "",
            "fp8_widen_linears": "",
            "fp8_split_qkv_vmem": False,
        }[k],
    )
    # Negative control: env unset / 0 must NOT invoke w8a8.
    monkeypatch.delenv("TPU_MINIMAX_M3_DP_W8A8_MIN_ROWS", raising=False)
    fn_off = quant.e4m3_bucket_fn(layer)
    calls.clear()
    fn_off(x256, w, ws)
    assert calls == [], f"Expected BF16 fallback when env=0, got {calls}"

    # Positive control: env=128 routes T>=128 on DP layer to w8a8, T=64 stays split.
    monkeypatch.setenv("TPU_MINIMAX_M3_DP_W8A8_MIN_ROWS", "128")
    fn_on = quant.e4m3_bucket_fn(layer)
    calls.clear()
    fn_on(x64, w, ws)
    assert calls == ["split"], f"Expected split_dot_stream at T=64, got {calls}"
    calls.clear()
    fn_on(x256, w, ws)
    assert calls == ["w8a8"]

    # Negative control: non-DP layer stays untouched even when env=128.
    fn_non_dp = quant.e4m3_bucket_fn(non_dp_layer)
    calls.clear()
    fn_non_dp(x256, w, ws)
    assert calls == []
