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
"""TPU parity test: Qwen4Exp CoreAttn.BATCHED_RPA (tokamax) vs vendored batched RPA."""

from __future__ import annotations

from types import SimpleNamespace

import jax
import numpy as np
import pytest
import torch
from jax.sharding import Mesh
from vllm.config import DeviceConfig, VllmConfig, set_current_vllm_config
from vllm.v1.attention.backends.utils import resolve_kv_cache_layout
from vllm.v1.kv_cache_layout import KVCacheLayout

from vllm_torchtpu.layers.adapter.attention import (
    PallasAttentionBackend,
    PallasBatchedRPAAttentionBackend,
    PallasBatchedRPAAttentionBackendImpl,
)
from vllm_torchtpu.layers.core.attention_metadata import AttentionMetadata
from vllm_torchtpu.models.qwen4_exp.adapter.dense_attn import (
    batched_rpa_attention,
)
from vllm_torchtpu.models.qwen4_exp.layers.attention.plan import (
    folded_fp8_kv_geometry,
)
from vllm_torchtpu.models.vllm.vllm_model_wrapper_context import (
    set_vllm_model_wrapper_context,
)

pytestmark = pytest.mark.tpu_test


def _make_single_device_mesh() -> Mesh:
    devices = np.array([jax.devices()[0]]).reshape(1, 1, 1)
    return Mesh(devices, ("attn_dp", "expert", "model"))


def _make_vllm_config() -> SimpleNamespace:
    return SimpleNamespace(
        model_config=SimpleNamespace(max_model_len=512),
        parallel_config=SimpleNamespace(
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
            cp_kv_cache_interleave_size=1,
        ),
    )


def _run_vendored_batched_rpa(
    *,
    kv_cache_dtype: str,
    q_cpu: torch.Tensor,
    k_cpu: torch.Tensor,
    v_cpu: torch.Tensor,
    kv_cache_cpu: torch.Tensor,
    seq_lens_cpu: torch.Tensor,
    block_tables_cpu: torch.Tensor,
    query_start_loc_cpu: torch.Tensor,
    distribution_cpu: torch.Tensor,
    k_scale: float = 1.0,
    v_scale: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    num_heads = q_cpu.shape[1]
    num_kv_heads = k_cpu.shape[1]
    head_size = q_cpu.shape[2]

    config = VllmConfig(device_config=DeviceConfig(device="cpu"))
    resolve_kv_cache_layout(config, [["LBNHC", "LBHNC"]])
    device = torch.device("tpu")
    q = q_cpu.to(device)
    k = k_cpu.to(device)
    v = v_cpu.to(device)
    kv_cache = kv_cache_cpu.clone().to(device)
    md = AttentionMetadata(
        input_positions=torch.arange(q_cpu.shape[0], dtype=torch.int32, device=device),
        block_tables=block_tables_cpu.to(device),
        seq_lens=seq_lens_cpu.to(device),
        query_start_loc=query_start_loc_cpu.to(device),
        request_distribution=distribution_cpu.to(device),
    )
    layer = SimpleNamespace(
        _q_scale_float=1.0,
        _k_scale_float=k_scale,
        _v_scale_float=v_scale,
    )
    with (
        set_current_vllm_config(config),
        set_vllm_model_wrapper_context(
            mesh=_make_single_device_mesh(),
            vllm_config=_make_vllm_config(),
        ),
    ):
        impl = PallasBatchedRPAAttentionBackendImpl(
            num_heads=num_heads,
            head_size=head_size,
            scale=head_size**-0.5,
            num_kv_heads=num_kv_heads,
            alibi_slopes=None,
            sliding_window=None,
            kv_cache_dtype=kv_cache_dtype,
        )
        impl.initialize_kernel(layer)
        out = impl.forward(layer, q, k, v, kv_cache, md)
        return out.cpu(), kv_cache.cpu()


@pytest.mark.parametrize(
    ("head_dim", "kv_cache_dtype", "torch_kv_dtype"),
    [
        (256, "bfloat16", torch.bfloat16),
        (128, "bfloat16", torch.bfloat16),
        (128, "fp8", torch.float8_e4m3fn),
    ],
)
def test_qwen4_exp_batched_rpa_matches_vendored_on_tpu(
    head_dim: int, kv_cache_dtype: str, torch_kv_dtype: torch.dtype
) -> None:
    torch.default_generator.manual_seed(0)
    num_q_heads = 8
    num_kv_heads = 1
    page_size = 128
    # Mixed batch: 1 decode sequence (len 64) + 1 prefill sequence (len 128).
    q_lens = [1, 128]
    kv_lens = [64, 128]
    total_q = sum(q_lens)
    pages_per_seq = 2
    num_blocks = len(q_lens) * pages_per_seq + 2

    config = VllmConfig(device_config=DeviceConfig(device="cpu"))
    resolve_kv_cache_layout(config, [["LBNHC", "LBHNC"]])
    with set_current_vllm_config(config):
        kv_shape = PallasBatchedRPAAttentionBackend.get_kv_cache_shape(
            num_blocks=num_blocks,
            block_size=page_size,
            num_kv_heads=num_kv_heads,
            head_size=head_dim,
            cache_dtype_str=kv_cache_dtype,
        )

    q_cpu = torch.randn(total_q, num_q_heads, head_dim).to(torch.bfloat16)
    k_cpu = torch.randn(total_q, num_kv_heads, head_dim).to(torch.bfloat16)
    v_cpu = torch.randn(total_q, num_kv_heads, head_dim).to(torch.bfloat16)
    kv_cache_cpu = torch.randn(kv_shape).to(torch_kv_dtype)
    seq_lens_cpu = torch.tensor(kv_lens, dtype=torch.int32)
    block_tables_cpu = torch.arange(len(q_lens) * pages_per_seq, dtype=torch.int32)
    query_start_loc_cpu = torch.tensor([0, 1, total_q], dtype=torch.int32)
    distribution_cpu = torch.tensor([1, 1, 2], dtype=torch.int32)

    is_fp8 = torch_kv_dtype == torch.float8_e4m3fn
    k_scale = 0.5 if is_fp8 else 1.0
    v_scale = 2.0 if is_fp8 else 1.0

    out_ref, kv_ref = _run_vendored_batched_rpa(
        kv_cache_dtype=kv_cache_dtype,
        q_cpu=q_cpu,
        k_cpu=k_cpu,
        v_cpu=v_cpu,
        kv_cache_cpu=kv_cache_cpu,
        seq_lens_cpu=seq_lens_cpu,
        block_tables_cpu=block_tables_cpu,
        query_start_loc_cpu=query_start_loc_cpu,
        distribution_cpu=distribution_cpu,
        k_scale=k_scale,
        v_scale=v_scale,
    )

    device = torch.device("tpu")
    kv_brpa = kv_cache_cpu.clone().to(device)
    out_brpa = batched_rpa_attention(
        q=q_cpu.to(device),
        k=k_cpu.to(device),
        v=v_cpu.to(device),
        kv_cache=kv_brpa,
        seq_lens=seq_lens_cpu.to(device),
        block_tables=block_tables_cpu.to(device),
        query_start_loc=query_start_loc_cpu.to(device),
        request_distribution=distribution_cpu.to(device),
        sm_scale=head_dim**-0.5,
        k_scale=k_scale if is_fp8 else None,
        v_scale=v_scale if is_fp8 else None,
    ).cpu()
    kv_brpa_cpu = kv_brpa.cpu()

    tol = 1e-2
    torch.testing.assert_close(out_brpa.float(), out_ref.float(), atol=tol, rtol=tol)
    torch.testing.assert_close(kv_brpa_cpu.float(), kv_ref.float(), atol=0.0, rtol=0.0)


def _fold_head_dim(kv: torch.Tensor, num_kv_heads: int, head_dim: int) -> torch.Tensor:
    """Unfolded HEAD_ALONG_SUBLANE fp8 pool -> the lane-folded page.

    Each K/V row of ``head_dim`` lanes splits into ``head_dim // 128`` rows,
    fold-major (all K/V rows' first 128 lanes, then the next 128), in the
    page ``PallasAttentionBackend`` allocates for the folded geometry.
    """
    num_pages, page_size = kv.shape[:2]
    fold = head_dim // 128
    rows = 2 * num_kv_heads
    raw = kv.view(torch.uint8)  # Reshuffle fp8 bytes without casts.
    flat = raw.reshape(num_pages, page_size, -1, kv.shape[-1])[:, :, :rows, :head_dim]
    folded = (
        flat.reshape(num_pages, page_size, rows, fold, 128)
        .permute(0, 1, 3, 2, 4)
        .reshape(num_pages, page_size, fold * rows, 128)
    )
    shape = PallasAttentionBackend.get_kv_cache_shape(
        num_pages, page_size, num_kv_heads * fold, 128, kv.dtype
    )
    pad = shape[2] * shape[3] - fold * rows
    if pad:
        folded = torch.cat(
            [folded, folded.new_zeros(num_pages, page_size, pad, 128)], dim=2
        )
    return folded.reshape(shape).view(kv.dtype)


def test_qwen4_exp_batched_rpa_folded_fp8_matches_vendored_on_tpu() -> None:
    """fp8 head_dim=256 on the folded page vs the vendored kernel unfolded."""
    torch.default_generator.manual_seed(0)
    head_dim = 256
    num_q_heads = 8
    num_kv_heads = 1
    page_size = 128
    q_lens = [1, 128]
    kv_lens = [64, 128]
    total_q = sum(q_lens)
    pages_per_seq = 2
    num_blocks = len(q_lens) * pages_per_seq + 2
    fp8 = torch.float8_e4m3fn

    config = VllmConfig(device_config=DeviceConfig(device="cpu"))
    resolve_kv_cache_layout(config, [["LBNHC", "LBHNC"]])
    with set_current_vllm_config(config):
        unfolded_shape = PallasBatchedRPAAttentionBackend.get_kv_cache_shape(
            num_blocks=num_blocks,
            block_size=page_size,
            num_kv_heads=num_kv_heads,
            head_size=head_dim,
            cache_dtype_str="fp8",
        )
    geometry = folded_fp8_kv_geometry(
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        kv_cache_dtype=fp8,
        kv_layout=KVCacheLayout.LBNHC,
    )
    assert geometry == (2, 128)

    q_cpu = torch.randn(total_q, num_q_heads, head_dim).to(torch.bfloat16)
    k_cpu = torch.randn(total_q, num_kv_heads, head_dim).to(torch.bfloat16)
    v_cpu = torch.randn(total_q, num_kv_heads, head_dim).to(torch.bfloat16)
    kv_unfolded = torch.randn(unfolded_shape).to(fp8)
    kv_folded = _fold_head_dim(kv_unfolded, num_kv_heads, head_dim)
    # The folded page is the one the layer registers for this geometry.
    assert tuple(kv_folded.shape) == PallasAttentionBackend.get_kv_cache_shape(
        num_blocks, page_size, *geometry, fp8
    )
    seq_lens_cpu = torch.tensor(kv_lens, dtype=torch.int32)
    block_tables_cpu = torch.arange(len(q_lens) * pages_per_seq, dtype=torch.int32)
    query_start_loc_cpu = torch.tensor([0, 1, total_q], dtype=torch.int32)
    distribution_cpu = torch.tensor([1, 1, 2], dtype=torch.int32)
    k_scale, v_scale = 0.5, 2.0

    # Independent reference: the vendored kernel on the unfolded page.
    out_ref, kv_ref = _run_vendored_batched_rpa(
        kv_cache_dtype="fp8",
        q_cpu=q_cpu,
        k_cpu=k_cpu,
        v_cpu=v_cpu,
        kv_cache_cpu=kv_unfolded,
        seq_lens_cpu=seq_lens_cpu,
        block_tables_cpu=block_tables_cpu,
        query_start_loc_cpu=query_start_loc_cpu,
        distribution_cpu=distribution_cpu,
        k_scale=k_scale,
        v_scale=v_scale,
    )

    device = torch.device("tpu")
    kv_brpa = kv_folded.clone().to(device)
    out_brpa = batched_rpa_attention(
        q=q_cpu.to(device),
        k=k_cpu.to(device),
        v=v_cpu.to(device),
        kv_cache=kv_brpa,
        seq_lens=seq_lens_cpu.to(device),
        block_tables=block_tables_cpu.to(device),
        query_start_loc=query_start_loc_cpu.to(device),
        request_distribution=distribution_cpu.to(device),
        sm_scale=head_dim**-0.5,
        k_scale=k_scale,
        v_scale=v_scale,
    ).cpu()

    tol = 1e-2
    torch.testing.assert_close(out_brpa.float(), out_ref.float(), atol=tol, rtol=tol)
    # The folded write holds the same K/V bytes as the unfolded reference.
    expected_kv = _fold_head_dim(kv_ref, num_kv_heads, head_dim)
    assert torch.equal(kv_brpa.cpu().view(torch.uint8), expected_kv.view(torch.uint8))
