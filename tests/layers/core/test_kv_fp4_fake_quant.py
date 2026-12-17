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
"""CPU tests for the fake per-tensor FP4 KV cache (TPU_KV_FP4_FAKE_QUANT)."""

import json
import math
import types

import ml_dtypes
import numpy as np
import pytest
import torch

from vllm_torchtpu.layers.core import kv_fp4_fake_quant as fq


def _e2m1_reference(x: np.ndarray, scale: float) -> np.ndarray:
    """Hardware-style cast: saturate to +-6, round-to-nearest-even onto e2m1."""
    y = np.clip(x.astype(np.float32) / np.float32(scale), -6.0, 6.0)
    return y.astype(ml_dtypes.float4_e2m1fn).astype(np.float32) * np.float32(scale)


@pytest.mark.parametrize("scale", [1.0, 0.37, 12.5])
def test_fake_quantize_matches_float4_e2m1_cast(scale):
    grid = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], np.float32)
    # Every grid point, every midpoint (ties), points just off the midpoints,
    # out-of-range values and a dense random sweep.
    mids = (grid[1:] + grid[:-1]) / 2
    special = np.concatenate([grid, mids, mids + 1e-3, mids - 1e-3, [7.0, 100.0]])
    rng = np.random.default_rng(0)
    vals = np.concatenate([special, -special, rng.uniform(-8, 8, 20000)])
    x = (vals * scale).astype(np.float32)
    got = fq.fake_quantize_fp4_e2m1(torch.from_numpy(x), scale).numpy()
    np.testing.assert_array_equal(got, _e2m1_reference(x, scale))


def test_fake_quantize_keeps_dtype():
    x = torch.randn(4, 2, 128, dtype=torch.bfloat16)
    assert fq.fake_quantize_fp4_e2m1(x, 0.5).dtype == torch.bfloat16


@pytest.mark.parametrize("n", [64, 128, 256])
def test_hadamard_is_orthogonal_and_self_inverse(n):
    h = fq._hadamard_torch(n, torch.empty(()))
    np.testing.assert_array_equal(h.numpy(), fq._hadamard_np(n))
    x = torch.randn(32, n)
    y = fq.hadamard_rotate(x, h)
    torch.testing.assert_close(fq.hadamard_rotate(y, h), x, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(y.norm(dim=-1), x.norm(dim=-1), atol=1e-4, rtol=1e-5)


def test_hadamard_rejects_non_power_of_two():
    with pytest.raises(ValueError, match="power-of-two"):
        fq._hadamard_np(96)


def test_hadamard_fake_quant_equals_rotated_cache():
    """q . k_fq equals the score of a cache holding e2m1(H k) with H q."""
    torch.manual_seed(0)
    n, s = 128, 0.4
    q = torch.randn(8, n)
    k = torch.randn(16, n)
    v = torch.randn(16, n)
    k_fq, v_fq = fq.apply(fq.KvFp4State(fq.MODE_HADAMARD, s, s), k, v)
    h = fq._hadamard_torch(n, k)
    hk_q = fq.fake_quantize_fp4_e2m1(fq.hadamard_rotate(k, h), s)
    hv_q = fq.fake_quantize_fp4_e2m1(fq.hadamard_rotate(v, h), s)
    torch.testing.assert_close(
        q @ k_fq.T, fq.hadamard_rotate(q, h) @ hk_q.T, atol=1e-4, rtol=1e-4
    )
    p = torch.softmax(q @ k_fq.T, dim=-1)
    torch.testing.assert_close(
        p @ v_fq, fq.hadamard_rotate(p @ hv_q, h), atol=1e-4, rtol=1e-4
    )


def test_hadamard_lowers_error_on_outlier_channels():
    """Per-tensor FP4 with an outlier channel: rotation spreads the outlier."""
    torch.manual_seed(0)
    n = 128
    k = torch.randn(4096, 4, n)
    k[..., 3] *= 40.0  # one massive channel, as in post-RoPE keys
    h = fq._hadamard_torch(n, k)
    s_naive = k.abs().max().item() / fq.FP4_E2M1_MAX
    s_rot = fq.hadamard_rotate(k, h).abs().max().item() / fq.FP4_E2M1_MAX
    naive, _ = fq.fake_quantize_kv(fq.MODE_PER_TENSOR, k, k, s_naive, s_naive)
    rot, _ = fq.fake_quantize_kv(fq.MODE_HADAMARD, k, k, s_rot, s_rot)

    def rel_err(a):
        return ((a - k).norm() / k.norm()).item()

    assert rel_err(rot) < 0.5 * rel_err(naive)


def _layer(name="model.layers.0.self_attn.attn", k=1.0, v=1.0):
    return types.SimpleNamespace(layer_name=name, _k_scale_float=k, _v_scale_float=v)


def test_scales_from_calibration_file(tmp_path, monkeypatch):
    path = tmp_path / "scales.json"
    stats = {"k_amax": 12.0, "v_amax": 3.0, "hk_amax": 6.0, "hv_amax": 1.5}
    path.write_text(json.dumps({"layers": {"model.layers.0.self_attn.attn": stats}}))
    monkeypatch.setenv("TPU_KV_FP4_SCALES", str(path))
    fq._load_scales.cache_clear()
    assert fq.layer_fp4_scales(fq.MODE_PER_TENSOR, _layer()) == pytest.approx(
        (2.0, 0.5)
    )
    assert fq.layer_fp4_scales(fq.MODE_HADAMARD, _layer()) == pytest.approx((1.0, 0.25))
    with pytest.raises(KeyError, match="no entry"):
        fq.layer_fp4_scales(fq.MODE_PER_TENSOR, _layer("other"))


def test_scales_fall_back_to_fp8_scale(monkeypatch):
    monkeypatch.delenv("TPU_KV_FP4_SCALES", raising=False)
    k, v = fq.layer_fp4_scales(fq.MODE_PER_TENSOR, _layer(k=0.03, v=0.06))
    assert k == pytest.approx(0.03 * 448 / 6)
    assert v == pytest.approx(0.06 * 448 / 6)


def test_resolve_mode(monkeypatch):
    monkeypatch.delenv("TPU_KV_FP4_CALIBRATE", raising=False)
    monkeypatch.delenv("TPU_KV_FP4_FAKE_QUANT", raising=False)
    assert fq.resolve_mode() is None
    monkeypatch.setenv("TPU_KV_FP4_FAKE_QUANT", "Hadamard")
    assert fq.resolve_mode() == fq.MODE_HADAMARD
    monkeypatch.setenv("TPU_KV_FP4_CALIBRATE", "/tmp/x")
    with pytest.raises(ValueError, match="unset"):
        fq.resolve_mode()
    monkeypatch.delenv("TPU_KV_FP4_FAKE_QUANT")
    assert fq.resolve_mode() == fq.MODE_CALIBRATE


def test_calibration_accumulates_dumps_and_merges(tmp_path, monkeypatch):
    monkeypatch.setattr(fq, "_calib_buffers", {})
    monkeypatch.setattr(fq, "_layer_device", lambda layer: torch.device("cpu"))
    state = fq.prepare(fq.MODE_CALIBRATE, types.SimpleNamespace(layer_name="a"))
    gen = torch.Generator().manual_seed(0)
    ks = [torch.randn(5, 2, 64, generator=gen) for _ in range(2)]
    vs = [3 * torch.randn(7, 2, 64, generator=gen) for _ in range(2)]
    ks[1][3, 1, 7] = 40.0  # outlier in the second step
    for k, v in zip(ks, vs):
        k_out, v_out = fq.apply(state, k, v)
        assert k_out is k and v_out is v  # calibration does not touch K/V
    k = torch.cat(ks).reshape(-1, 64).double()
    v = torch.cat(vs).reshape(-1, 64).double()
    h = torch.from_numpy(fq._hadamard_np(64)).double() / 8.0
    expect = [
        k.abs().max(),
        v.abs().max(),
        (k @ h).abs().max(),
        (v @ h).abs().max(),
        (k * k).sum(),
        (v * v).sum(),
        k.numel(),
    ]
    got = state.calib_stats.tolist()
    assert got == pytest.approx([float(x) for x in expect], rel=1e-5)

    written = fq.dump_calibration(str(tmp_path / "calib"))
    other = tmp_path / "calib.other.json"
    other.write_text(
        json.dumps(
            {"layers": {"a": dict(zip(fq.STAT_NAMES, [1.0, 99.0, 0, 0, 0, 0, 10.0]))}}
        )
    )
    merged = fq.merge_calibration_files([written, str(other)])["layers"]["a"]
    assert merged["k_amax"] == pytest.approx(40.0)
    assert merged["v_amax"] == 99.0
    assert merged["hk_amax"] == pytest.approx(got[2])
    assert merged["count"] == got[6] + 10.0
    assert merged["k_rms"] == pytest.approx(math.sqrt(got[4] / (got[6] + 10.0)))

    ext = fq.KvFp4CalibrationWorkerExtension()
    assert ext.kv_fp4_calibration_reset() == 1
    assert state.calib_stats.tolist() == [0.0] * len(fq.STAT_NAMES)


def _write_checkpoint(path, tensors, model_type):
    from safetensors.torch import save_file

    save_file(
        {k: v.clone().contiguous() for k, v in tensors.items()},
        str(path / "model.safetensors"),
    )
    (path / "config.json").write_text(json.dumps({"model_type": model_type}))


@pytest.mark.parametrize("gemma", [False, True])
def test_weight_sigmas_from_checkpoint(tmp_path, gemma):
    gen = torch.Generator().manual_seed(0)
    hidden, d_out, head = 64, 32, 16
    g_in = torch.rand(hidden, generator=gen) + 0.5
    g_k = torch.rand(head, generator=gen) + 0.5
    w_v = torch.randn(d_out, hidden, generator=gen)
    w_k = torch.randn(d_out, hidden, generator=gen)
    # Layer 1: block-fp8-style v_proj (weight * weight_scale_inv per 16x16 block)
    # and no QK-norm, so sigma_K falls back to the k_proj formula.
    block = torch.tensor([[2.0, 0.5, 1.0, 4.0], [0.25, 1.0, 3.0, 1.0]])
    stored = (lambda t: t - 1.0) if gemma else (lambda t: t)
    tensors = {
        "model.layers.0.input_layernorm.weight": stored(g_in),
        "model.layers.0.self_attn.k_norm.weight": stored(g_k),
        "model.layers.0.self_attn.v_proj.weight": w_v,
        "model.layers.1.input_layernorm.weight": stored(g_in),
        "model.layers.1.self_attn.k_proj.weight": w_k,
        "model.layers.1.self_attn.v_proj.weight": w_v,
        "model.layers.1.self_attn.v_proj.weight_scale_inv": block,
        "mtp.layers.0.self_attn.v_proj.weight": w_v,
        "vision_tower.encoder.layers.0.self_attn.v_proj.weight": w_k,
    }
    _write_checkpoint(tmp_path, tensors, "qwen3_5_moe_text" if gemma else "qwen3_moe")
    fq._checkpoint_weight_sigmas.cache_clear()
    sig = fq._checkpoint_weight_sigmas(str(tmp_path))
    assert sorted(sig) == [0, 1]

    def fro(w):
        m = w * g_in[None, :]
        return float(torch.sqrt((m * m).sum() / m.shape[0]))

    w_v_deq = w_v * block.repeat_interleave(16, 0).repeat_interleave(16, 1)
    assert sig[0][0] == pytest.approx(float(torch.sqrt((g_k * g_k).mean())), rel=1e-5)
    assert sig[0][1] == pytest.approx(fro(w_v), rel=1e-5)
    assert sig[1][0] == pytest.approx(fro(w_k), rel=1e-5)
    assert sig[1][1] == pytest.approx(fro(w_v_deq), rel=1e-5)


def test_weight_sigma_predicts_rotated_std():
    # The rule's premise: after RMSNorm with weight g, the normalized Hadamard
    # rotation of a (mostly isotropic) head vector has per-coordinate std rms(g).
    gen = torch.Generator().manual_seed(0)
    n = 128
    g = torch.rand(n, generator=gen) + 0.5
    x = torch.randn(4096, n, generator=gen)
    k = g * x / x.pow(2).mean(-1, keepdim=True).sqrt()
    h = torch.from_numpy(fq._hadamard_np(n))
    hk = fq.hadamard_rotate(k, h)
    assert hk.std().item() == pytest.approx(torch.sqrt((g * g).mean()).item(), rel=0.02)


def test_weight_sigmas_bias_fused_qkv_and_no_prenorm(tmp_path):
    gen = torch.Generator().manual_seed(1)
    hidden, heads, kv_heads, head_dim = 64, 4, 2, 16
    q, kv = heads * head_dim, kv_heads * head_dim
    g_in = torch.rand(hidden, generator=gen) + 0.5
    w_qkv = torch.randn(q + 2 * kv, hidden, generator=gen)
    b_qkv = torch.randn(q + 2 * kv, generator=gen)
    w_v = torch.randn(kv, hidden, generator=gen)
    b_v = torch.randn(kv, generator=gen)
    emb = torch.randn(100, hidden, generator=gen) * 0.3
    g_post = torch.rand(hidden, generator=gen) + 0.5
    g_k = torch.rand(kv, generator=gen) + 0.5
    tensors = {
        # Layer 0: pre-norm, fused qkv with bias (Phi-3 / Qwen2 style).
        "model.layers.0.input_layernorm.weight": g_in,
        "model.layers.0.self_attn.qkv_proj.weight": w_qkv,
        "model.layers.0.self_attn.qkv_proj.bias": b_qkv,
        # Layers 1, 2: no pre-attention norm (OLMo2): the residual stream's mean
        # square comes from the embeddings and the post-block norms.
        "model.embed_tokens.weight": emb,
        "model.layers.1.self_attn.k_norm.weight": g_k,
        "model.layers.1.self_attn.v_proj.weight": w_v,
        "model.layers.1.self_attn.v_proj.bias": b_v,
        "model.layers.1.post_attention_layernorm.weight": g_post,
        "model.layers.1.post_feedforward_layernorm.weight": g_post,
        "model.layers.2.self_attn.k_norm.weight": g_k,
        "model.layers.2.self_attn.v_proj.weight": w_v,
    }
    from safetensors.torch import save_file

    save_file(
        {k: v.clone().contiguous() for k, v in tensors.items()},
        str(tmp_path / "model.safetensors"),
    )
    cfg = {
        "model_type": "phi3",
        "num_attention_heads": heads,
        "num_key_value_heads": kv_heads,
        "hidden_size": hidden,
    }
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    fq._checkpoint_weight_sigmas.cache_clear()
    sig = fq._checkpoint_weight_sigmas(str(tmp_path))

    def lin(w, b, m2):
        return float(
            torch.sqrt(((w * w) * m2).sum() + (0 if b is None else (b * b).sum()))
            / w.shape[0] ** 0.5
        )

    assert sig[0][0] == pytest.approx(
        lin(w_qkv[q : q + kv], b_qkv[q : q + kv], g_in**2), rel=1e-5
    )
    assert sig[0][1] == pytest.approx(
        lin(w_qkv[q + kv :], b_qkv[q + kv :], g_in**2), rel=1e-5
    )
    res1 = float((emb * emb).sum(1).mean()) / hidden
    res2 = res1 + 2 * float((g_post * g_post).mean())
    assert sig[1][0] == pytest.approx(float(torch.sqrt((g_k * g_k).mean())), rel=1e-5)
    assert sig[1][1] == pytest.approx(lin(w_v, b_v, res1), rel=1e-5)
    assert sig[2][1] == pytest.approx(lin(w_v, None, res2), rel=1e-5)


def test_merge_clip_sigmas_scales_are_loaded(tmp_path, monkeypatch):
    stats = {
        "k_amax": 9.0,
        "v_amax": 7.0,
        "hk_amax": 5.0,
        "hv_amax": 4.0,
        "k_sumsq": 400.0,
        "v_sumsq": 100.0,
        "count": 100.0,
    }
    src = tmp_path / "calib.1.json"
    src.write_text(json.dumps({"layers": {"model.layers.0.self_attn.attn": stats}}))
    out = tmp_path / "scales.json"
    assert fq._main(["merge", str(out), str(src), "--clip-sigmas", "4"]) == 0
    entry = json.loads(out.read_text())["layers"]["model.layers.0.self_attn.attn"]
    assert entry["k_scale"] == pytest.approx(4 / 6 * 2.0)
    assert entry["v_scale"] == pytest.approx(4 / 6 * 1.0)
    monkeypatch.setattr(fq.envs, "TPU_KV_FP4_SCALES", str(out))
    layer = type("L", (), {"layer_name": "model.layers.0.self_attn.attn"})()
    assert fq.layer_fp4_scales(fq.MODE_HADAMARD, layer) == pytest.approx(
        (4 / 6 * 2.0, 4 / 6 * 1.0)
    )


def test_hadamard_token_mode_uses_per_token_scales():
    gen = torch.Generator().manual_seed(2)
    k = torch.randn(64, 2, 32, generator=gen) * torch.logspace(-2, 1, 64)[:, None, None]
    v = torch.randn(64, 2, 32, generator=gen)
    qk, qv = fq.fake_quantize_kv(fq.MODE_HADAMARD_TOKEN, k, v, 0.0, 0.0)
    # Per-token scales: the relative error is the same for tiny and large tokens.
    rel = ((qk - k).pow(2).sum((1, 2)) / k.pow(2).sum((1, 2))).sqrt()
    assert rel.max() < 0.25
    assert rel[:8].mean().item() == pytest.approx(rel[-8:].mean().item(), rel=0.6)
    assert qv.shape == v.shape and qk.dtype == k.dtype


def test_sink_tokens_are_kept_exact(monkeypatch):
    gen = torch.Generator().manual_seed(3)
    k = torch.randn(6, 2, 16, generator=gen)
    v = torch.randn(6, 2, 16, generator=gen)
    positions = torch.tensor([0, 1, 2, 0, 1, 7, 0, 0])  # two requests + padding
    state = fq.KvFp4State(fq.MODE_HADAMARD, 0.3, 0.3, sink_tokens=1)
    qk, qv = fq.apply(state, k, v, positions)
    sink = positions[:6] == 0
    assert torch.equal(qk[sink], k[sink]) and torch.equal(qv[sink], v[sink])
    assert not torch.equal(qk[~sink], k[~sink])
    # Without positions (or with sink_tokens=0) everything is quantized.
    qk0, _ = fq.apply(fq.KvFp4State(fq.MODE_HADAMARD, 0.3, 0.3), k, v, positions)
    assert not torch.equal(qk0[sink], k[sink])
