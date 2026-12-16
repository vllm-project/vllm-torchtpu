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
"""Tests for the zero-kernel-change ``--kv-cache-dtype fp8_hadamard`` path."""

from __future__ import annotations

import time
from types import SimpleNamespace
from unittest.mock import patch

import jax
import numpy as np
import pytest
import torch
import vllm.config.cache as vllm_cache
from vllm.config import DeviceConfig, VllmConfig, set_current_vllm_config
from vllm.v1.attention.backends.utils import resolve_kv_cache_layout

from vllm_torchtpu import dtype_utils
from vllm_torchtpu.layers.adapter import attention
from vllm_torchtpu.layers.adapter.attention import (
    PallasAttentionBackend,
    PallasAttentionBackendImpl,
    PallasBatchedRPAAttentionBackend,
    _pallas_rpa_kernel_local,
)
from vllm_torchtpu.layers.core.attention_metadata import AttentionMetadata
from vllm_torchtpu.models.vllm.vllm_model_wrapper_context import (
    set_vllm_model_wrapper_context,
)
from vllm_torchtpu.platforms.tpu_platform import TpuPlatform

BF16 = torch.bfloat16
FP8 = torch.float8_e4m3fn


@pytest.fixture
def cpu_vllm_config():
    """Current vLLM config pinned to CPU for unit tests."""
    config = VllmConfig(device_config=DeviceConfig(device="cpu"))
    resolve_kv_cache_layout(config, [["LBNHC", "LBHNC"]])
    with set_current_vllm_config(config):
        yield config


def _make_impl(
    kv_cache_dtype: str,
    *,
    num_heads: int = 8,
    num_kv_heads: int = 2,
    head_size: int = 128,
    kv_sharing_target_layer_name: int | None = None,
) -> PallasAttentionBackendImpl:
    return PallasAttentionBackendImpl(
        num_heads=num_heads,
        head_size=head_size,
        scale=head_size**-0.5,
        num_kv_heads=num_kv_heads,
        alibi_slopes=None,
        sliding_window=None,
        kv_cache_dtype=kv_cache_dtype,
        kv_sharing_target_layer_name=kv_sharing_target_layer_name,
    )


def _causal_gqa_reference(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    scale: float,
    *,
    k_scale: float = 1.0,
    v_scale: float = 1.0,
) -> torch.Tensor:
    """Reference causal GQA attention in float32, returning ``q.dtype``."""
    q_f = q.float()
    k_f = k.float() * k_scale
    v_f = v.float() * v_scale
    num_heads = q_f.shape[1]
    num_kv_heads = k_f.shape[1]
    rep = num_heads // num_kv_heads
    if rep > 1:
        k_f = k_f.repeat_interleave(rep, dim=1)
        v_f = v_f.repeat_interleave(rep, dim=1)
    scores = torch.einsum("qhd,khd->hqk", q_f, k_f) * scale
    seq_len = q_f.shape[0]
    mask = torch.triu(
        torch.ones(seq_len, seq_len, dtype=torch.bool, device=q.device), diagonal=1
    )
    scores = scores.masked_fill(mask.unsqueeze(0), float("-inf"))
    weights = torch.softmax(scores, dim=-1)
    out = torch.einsum("hqk,khd->qhd", weights, v_f)
    return out.to(q.dtype)


def _make_outlier_qkv(
    rng: np.random.Generator,
    seq_len: int,
    num_heads: int,
    num_kv_heads: int,
    head_size: int,
    outlier_scale: float = 120.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Synthetic Q/K/V with strong channel-wise outliers typical of LLMs."""
    q = rng.normal(0.0, 0.5, (seq_len, num_heads, head_size)).astype(np.float32)
    k = rng.normal(0.0, 0.5, (seq_len, num_kv_heads, head_size)).astype(np.float32)
    v = rng.normal(0.0, 0.5, (seq_len, num_kv_heads, head_size)).astype(np.float32)
    # Inject massive channel-wise outliers (consistent channel sign, matching
    # LLM massive-activation channels) on two fixed channels of K and V,
    # keeping Q small on those channels so softmax remains well-conditioned.
    for idx, ch in enumerate((3, 47)):
        sign = 1.0 if idx % 2 == 0 else -1.0
        q[:, :, ch] *= 0.01
        k[:, :, ch] += sign * outlier_scale
        v[:, :, ch] += sign * outlier_scale
    return (
        torch.from_numpy(q).to(BF16),
        torch.from_numpy(k).to(BF16),
        torch.from_numpy(v).to(BF16),
    )


def test_fp8_hadamard_dtype_registration():
    assert dtype_utils.to_torch_dtype("fp8_hadamard") is FP8
    assert attention._is_fp8_kv_cache_dtype("fp8_hadamard")
    assert attention._is_fp8_hadamard_kv_cache_dtype("fp8_hadamard")
    assert attention._is_fp8_hadamard_kv_cache_dtype(" FP8_HADAMARD ")
    assert not attention._is_fp8_hadamard_kv_cache_dtype("fp8")
    assert not attention._is_fp8_hadamard_kv_cache_dtype("fp8_e4m3")
    assert not attention._is_fp8_hadamard_kv_cache_dtype("bfloat16")

    assert "fp8_hadamard" in PallasAttentionBackend.supported_kv_cache_dtypes
    assert "fp8_hadamard" in PallasBatchedRPAAttentionBackend.supported_kv_cache_dtypes
    assert TpuPlatform.is_kv_cache_dtype_supported("fp8_hadamard", None)

    shape_fp8 = PallasAttentionBackend.get_kv_cache_shape(4, 16, 2, 128, "fp8_e4m3")
    shape_had = PallasAttentionBackend.get_kv_cache_shape(4, 16, 2, 128, "fp8_hadamard")
    assert shape_had == shape_fp8

    dtype_utils.register_builtin_kv_cache_dtypes()
    is_known = getattr(vllm_cache, "is_known_kv_cache_dtype", None)
    if is_known is not None:
        assert is_known("fp8_hadamard")
        assert (
            vllm_cache.CacheConfig(cache_dtype="fp8_hadamard").cache_dtype
            == "fp8_hadamard"
        )


@pytest.mark.parametrize("bad_head_size", [80, 96, 192])
def test_fp8_hadamard_rejects_non_power_of_two_head_dim(cpu_vllm_config, bad_head_size):
    with pytest.raises(ValueError, match="power-of-two"):
        _make_impl("fp8_hadamard", head_size=bad_head_size)


@pytest.mark.parametrize("head_size", [64, 128, 256])
def test_fp8_hadamard_accepts_power_of_two_head_dim(cpu_vllm_config, head_size):
    impl = _make_impl("fp8_hadamard", head_size=head_size)
    assert impl.use_hadamard_kv is True
    assert impl.kv_cache_quantized_dtype is FP8


def _run_cpu_mock_forward(
    impl: PallasAttentionBackendImpl,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    *,
    k_scale: float = 1.0,
    v_scale: float = 1.0,
    output: torch.Tensor | None = None,
) -> torch.Tensor:
    q_len = query.shape[0]
    cache_dtype = impl.kv_cache_quantized_dtype or BF16
    kv_cache = torch.zeros(
        PallasAttentionBackend.get_kv_cache_shape(
            2, 16, impl.num_kv_heads, impl.head_size, cache_dtype
        ),
        dtype=cache_dtype,
    )
    metadata = AttentionMetadata(
        input_positions=torch.arange(q_len, dtype=torch.int32),
        block_tables=torch.zeros(1, dtype=torch.int32),
        seq_lens=torch.tensor([q_len], dtype=torch.int32),
        query_start_loc=torch.tensor([0, q_len], dtype=torch.int32),
        request_distribution=torch.tensor([0, 0, 1], dtype=torch.int32),
    )
    layer = SimpleNamespace(_k_scale_float=k_scale, _v_scale_float=v_scale)

    def fake_rpa(_kv_cache, q_in, k_in, v_in, *_args):
        return _causal_gqa_reference(
            q_in,
            k_in,
            v_in,
            impl.scale,
            k_scale=k_scale if impl.kv_cache_quantized_dtype else 1.0,
            v_scale=v_scale if impl.kv_cache_quantized_dtype else 1.0,
        )

    with (
        patch.object(
            PallasAttentionBackendImpl, "_build_rpa_kernel", return_value=fake_rpa
        ),
        patch(
            "vllm_torchtpu.layers.adapter.attention.synchronize_tensors",
            lambda *_args, **_kwargs: None,
        ),
        set_vllm_model_wrapper_context(mesh=SimpleNamespace()),
    ):
        return impl.forward(
            layer=layer,
            query=query,
            key=key,
            value=value,
            kv_cache=kv_cache,
            attn_metadata=metadata,
            output=output,
        )


def test_fp8_hadamard_cpu_parity_and_outlier_improvement(cpu_vllm_config):
    rng = np.random.default_rng(42)
    seq_len, num_heads, num_kv_heads, head_size = 24, 8, 2, 128

    # 1) Well-behaved Gaussian inputs: fp8_hadamard matches BF16 closely.
    q_g = torch.from_numpy(
        rng.normal(0.0, 0.5, (seq_len, num_heads, head_size)).astype(np.float32)
    ).to(BF16)
    k_g = torch.from_numpy(
        rng.normal(0.0, 0.5, (seq_len, num_kv_heads, head_size)).astype(np.float32)
    ).to(BF16)
    v_g = torch.from_numpy(
        rng.normal(0.0, 0.5, (seq_len, num_kv_heads, head_size)).astype(np.float32)
    ).to(BF16)
    ref_g = _causal_gqa_reference(q_g, k_g, v_g, head_size**-0.5).float()

    impl_had = _make_impl(
        "fp8_hadamard",
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        head_size=head_size,
    )
    out_had_g = _run_cpu_mock_forward(impl_had, q_g, k_g, v_g, k_scale=1.0, v_scale=1.0)
    rel_l2_g = (
        torch.linalg.norm(out_had_g.float() - ref_g) / torch.linalg.norm(ref_g)
    ).item()
    assert rel_l2_g < 0.05

    # Also verify 2D input + in-place output buffer.
    out_buf = torch.empty(seq_len, num_heads * head_size, dtype=BF16)
    out_2d = _run_cpu_mock_forward(
        impl_had,
        q_g.reshape(seq_len, num_heads * head_size),
        k_g.reshape(seq_len, num_kv_heads * head_size),
        v_g.reshape(seq_len, num_kv_heads * head_size),
        k_scale=1.0,
        v_scale=1.0,
        output=out_buf,
    )
    assert out_2d.shape == (seq_len, num_heads * head_size)
    torch.testing.assert_close(out_2d, out_buf)
    torch.testing.assert_close(out_2d.view_as(out_had_g), out_had_g)

    # 2) Outlier-heavy inputs with per-tensor scale=1.0 (uncalibrated default):
    # stock fp8 saturates/degrades on huge channel outliers, whereas Hadamard
    # spreads energy across all head_dim coordinates so FP8 preserves accuracy.
    q_o, k_o, v_o = _make_outlier_qkv(
        rng, seq_len, num_heads, num_kv_heads, head_size, outlier_scale=600.0
    )
    ref_o = _causal_gqa_reference(q_o, k_o, v_o, head_size**-0.5).float()

    impl_fp8 = _make_impl(
        "fp8",
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        head_size=head_size,
    )
    out_fp8_o = _run_cpu_mock_forward(impl_fp8, q_o, k_o, v_o, k_scale=1.0, v_scale=1.0)
    out_had_o = _run_cpu_mock_forward(impl_had, q_o, k_o, v_o, k_scale=1.0, v_scale=1.0)

    err_fp8 = (
        torch.linalg.norm(out_fp8_o.float() - ref_o) / torch.linalg.norm(ref_o)
    ).item()
    err_had = (
        torch.linalg.norm(out_had_o.float() - ref_o) / torch.linalg.norm(ref_o)
    ).item()
    assert err_had < err_fp8 * 0.3, (
        f"Expected fp8_hadamard rel_l2 ({err_had:.4f}) << stock fp8 ({err_fp8:.4f})"
    )


def _tpu_local_impl(
    kv_cache_dtype: str,
    *,
    num_heads: int,
    num_kv_heads: int,
    head_size: int,
    op_suffix: str,
) -> PallasAttentionBackendImpl:
    impl = PallasAttentionBackendImpl(
        num_heads=num_heads,
        head_size=head_size,
        scale=head_size**-0.5,
        num_kv_heads=num_kv_heads,
        alibi_slopes=None,
        sliding_window=None,
        kv_cache_dtype=kv_cache_dtype,
    )
    impl._kernel_entry = _pallas_rpa_kernel_local  # pyrefly: ignore[read-only]
    impl._kernel_op_prefix = (  # pyrefly: ignore[read-only]
        f"pallas::rpa_kernel_local_fp8_hadamard_{op_suffix}"
    )
    return impl


def _tpu_metadata(
    start: int, length: int, block_table: np.ndarray, *, is_decode: bool = False
) -> AttentionMetadata:
    dist = [1, 1, 1] if is_decode else [0, 0, 1]
    return AttentionMetadata(
        input_positions=torch.arange(start, start + length, dtype=torch.int32).to(
            "tpu"
        ),
        block_tables=torch.from_numpy(block_table).to("tpu"),
        seq_lens=torch.tensor([start + length], dtype=torch.int32).to("tpu"),
        query_start_loc=torch.tensor([0, length], dtype=torch.int32).to("tpu"),
        request_distribution=torch.tensor(dist, dtype=torch.int32).to("tpu"),
    )


def _run_tpu_prefill_and_decode(
    kv_cache_dtype: str,
    query: torch.Tensor,
    keys: torch.Tensor,
    values: torch.Tensor,
    *,
    context_len: int,
    block_size: int,
    k_scale: float,
    v_scale: float,
    op_suffix: str,
    measure_decode_iters: int = 0,
) -> tuple[np.ndarray, float | None]:
    _, num_heads, head_size = query.shape
    num_kv_heads = keys.shape[1]
    total_len = query.shape[0]
    decode_len = total_len - context_len
    pages_per_seq = (total_len + block_size - 1) // block_size + 1
    num_pages = pages_per_seq + 2
    block_table = np.arange(num_pages, dtype=np.int32)[::-1][:pages_per_seq].copy()

    cache_torch_dtype = (
        BF16
        if kv_cache_dtype in ("auto", "bfloat16")
        else dtype_utils.to_torch_dtype(kv_cache_dtype)
    )
    kv_cache = torch.zeros(
        PallasAttentionBackend.get_kv_cache_shape(
            num_pages, block_size, num_kv_heads, head_size, cache_torch_dtype
        ),
        dtype=cache_torch_dtype,
    ).to("tpu")

    impl = _tpu_local_impl(
        kv_cache_dtype,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        head_size=head_size,
        op_suffix=op_suffix,
    )
    layer = SimpleNamespace(_k_scale_float=k_scale, _v_scale_float=v_scale)
    cfg = SimpleNamespace(
        parallel_config=SimpleNamespace(
            tensor_parallel_size=1,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
        )
    )

    q_tpu = query.to("tpu")
    k_tpu = keys.to("tpu")
    v_tpu = values.to("tpu")

    decode_outs = []
    decode_median_us: float | None = None
    with set_vllm_model_wrapper_context(mesh=None, vllm_config=cfg):
        impl.initialize_kernel(layer)
        # Prefill context tokens.
        impl.forward(
            layer,
            q_tpu[:context_len],
            k_tpu[:context_len],
            v_tpu[:context_len],
            kv_cache,
            _tpu_metadata(0, context_len, block_table, is_decode=False),
        )
        # Decode remaining tokens one by one.
        for step in range(decode_len):
            pos = context_len + step
            meta = _tpu_metadata(pos, 1, block_table, is_decode=True)
            out_step = impl.forward(
                layer,
                q_tpu[pos : pos + 1],
                k_tpu[pos : pos + 1],
                v_tpu[pos : pos + 1],
                kv_cache,
                meta,
            )
            decode_outs.append(out_step.cpu().float().numpy())

        if measure_decode_iters > 0:
            # Reuse the last decode slot for steady-state latency measurement.
            last_pos = total_len - 1
            meta = _tpu_metadata(last_pos, 1, block_table, is_decode=True)
            q_one = q_tpu[last_pos : last_pos + 1]
            k_one = k_tpu[last_pos : last_pos + 1]
            v_one = v_tpu[last_pos : last_pos + 1]
            # Warmup
            for _ in range(5):
                out_w = impl.forward(layer, q_one, k_one, v_one, kv_cache, meta)
                _ = out_w.cpu()
            times_us = []
            for _ in range(measure_decode_iters):
                t0 = time.perf_counter()
                out_t = impl.forward(layer, q_one, k_one, v_one, kv_cache, meta)
                _ = out_t.cpu()
                times_us.append((time.perf_counter() - t0) * 1e6)
            decode_median_us = float(np.median(times_us))

    return np.concatenate(decode_outs, axis=0), decode_median_us


@pytest.mark.tpu_test
def test_fp8_hadamard_tpu_rpa_v3_accuracy_and_latency(vllm_config_context):
    if jax.default_backend() != "tpu":
        pytest.skip("the Pallas RPA kernel requires a TPU")

    rng = np.random.default_rng(20261216)
    num_heads, num_kv_heads, head_size = 8, 2, 128
    block_size = 64
    context_len, decode_len = 250, 8
    total_len = context_len + decode_len

    # 1) Gaussian Q/K/V: verify numerical parity with BF16 across page boundaries.
    q_g = torch.from_numpy(
        rng.normal(0.0, 0.5, (total_len, num_heads, head_size)).astype(np.float32)
    ).to(BF16)
    k_g = torch.from_numpy(
        rng.normal(0.0, 0.5, (total_len, num_kv_heads, head_size)).astype(np.float32)
    ).to(BF16)
    v_g = torch.from_numpy(
        rng.normal(0.0, 0.5, (total_len, num_kv_heads, head_size)).astype(np.float32)
    ).to(BF16)

    bf16_g, bf16_us = _run_tpu_prefill_and_decode(
        "bfloat16",
        q_g,
        k_g,
        v_g,
        context_len=context_len,
        block_size=block_size,
        k_scale=0.0,
        v_scale=0.0,
        op_suffix="bf16_g",
        measure_decode_iters=20,
    )
    fp8_g, fp8_us = _run_tpu_prefill_and_decode(
        "fp8",
        q_g,
        k_g,
        v_g,
        context_len=context_len,
        block_size=block_size,
        k_scale=1.0,
        v_scale=1.0,
        op_suffix="fp8_g",
        measure_decode_iters=20,
    )
    had_g, had_us = _run_tpu_prefill_and_decode(
        "fp8_hadamard",
        q_g,
        k_g,
        v_g,
        context_len=context_len,
        block_size=block_size,
        k_scale=1.0,
        v_scale=1.0,
        op_suffix="had_g",
        measure_decode_iters=20,
    )

    rel_l2_fp8_g = float(np.linalg.norm(fp8_g - bf16_g) / np.linalg.norm(bf16_g))
    rel_l2_had_g = float(np.linalg.norm(had_g - bf16_g) / np.linalg.norm(bf16_g))
    assert rel_l2_had_g < 0.05, f"Gaussian fp8_hadamard rel_l2 too high: {rel_l2_had_g}"

    # 2) Outlier-heavy Q/K/V: verify fp8_hadamard beats stock fp8 on real TPU RPA v3.
    q_o, k_o, v_o = _make_outlier_qkv(
        rng, total_len, num_heads, num_kv_heads, head_size, outlier_scale=600.0
    )
    bf16_o, _ = _run_tpu_prefill_and_decode(
        "bfloat16",
        q_o,
        k_o,
        v_o,
        context_len=context_len,
        block_size=block_size,
        k_scale=0.0,
        v_scale=0.0,
        op_suffix="bf16_o",
    )
    fp8_o, _ = _run_tpu_prefill_and_decode(
        "fp8",
        q_o,
        k_o,
        v_o,
        context_len=context_len,
        block_size=block_size,
        k_scale=1.0,
        v_scale=1.0,
        op_suffix="fp8_o",
    )
    had_o, _ = _run_tpu_prefill_and_decode(
        "fp8_hadamard",
        q_o,
        k_o,
        v_o,
        context_len=context_len,
        block_size=block_size,
        k_scale=1.0,
        v_scale=1.0,
        op_suffix="had_o",
    )

    rel_l2_fp8_o = float(np.linalg.norm(fp8_o - bf16_o) / np.linalg.norm(bf16_o))
    rel_l2_had_o = float(np.linalg.norm(had_o - bf16_o) / np.linalg.norm(bf16_o))
    max_abs_fp8_o = float(np.max(np.abs(fp8_o - bf16_o)))
    max_abs_had_o = float(np.max(np.abs(had_o - bf16_o)))

    print(
        f"\n[FP8-Hadamard TPU RPA v3]\n"
        f"  Gaussian rel_l2:  stock_fp8={rel_l2_fp8_g:.5f}, "
        f"fp8_hadamard={rel_l2_had_g:.5f}\n"
        f"  Outlier  rel_l2:  stock_fp8={rel_l2_fp8_o:.5f}, "
        f"fp8_hadamard={rel_l2_had_o:.5f}\n"
        f"  Outlier  max_abs: stock_fp8={max_abs_fp8_o:.4f}, "
        f"fp8_hadamard={max_abs_had_o:.4f}\n"
        f"  Decode median us: bf16={bf16_us:.1f}, "
        f"stock_fp8={fp8_us:.1f}, fp8_hadamard={had_us:.1f}"
    )

    assert rel_l2_had_o < rel_l2_fp8_o * 0.3, (
        f"Expected fp8_hadamard outlier rel_l2 ({rel_l2_had_o:.4f}) "
        f"<< stock fp8 ({rel_l2_fp8_o:.4f})"
    )
