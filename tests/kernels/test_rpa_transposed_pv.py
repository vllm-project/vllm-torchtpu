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
"""Unit and TPU parity tests for transposed P @ V in RPA v3."""

import contextlib
import re
from types import SimpleNamespace
from unittest import mock

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu import envs
from vllm_torchtpu.kernels.ragged_paged_attention.v3 import kernel as K


def _require_tpu() -> None:
    try:
        backend = jax.default_backend()
    except Exception as exc:  # pragma: no cover - environment dependent
        pytest.fail(f"JAX TPU backend failed to initialize: {exc}")
    if backend != "tpu":
        pytest.skip(f"Requires TPU backend, found {backend!r}.")


# ---------------------------------------------------------------------------
# Pure CPU unit tests (guard predicate, VMEM estimator, tile/wave selection)
# ---------------------------------------------------------------------------


_TPU_7X_INFO = pltpu.get_tpu_info_for_chip(pltpu.ChipVersion.TPU_7X, 1)


@contextlib.contextmanager
def _mock_tpu(version: int, *, tpu_info=None):
    info = _TPU_7X_INFO if tpu_info is None else tpu_info
    with (
        mock.patch.object(K, "get_tpu_version", return_value=version, autospec=True),
        mock.patch.object(K.pltpu, "get_tpu_info", return_value=info, autospec=True),
    ):
        yield


def test_rpa_transposed_pv_env_flag(monkeypatch):
    monkeypatch.delenv("VLLM_TPU_RPA_TRANSPOSED_PV", raising=False)
    assert envs.VLLM_TPU_RPA_TRANSPOSED_PV is False
    monkeypatch.setenv("VLLM_TPU_RPA_TRANSPOSED_PV", "1")
    assert envs.VLLM_TPU_RPA_TRANSPOSED_PV is True
    monkeypatch.setenv("VLLM_TPU_RPA_TRANSPOSED_PV", "0")
    assert envs.VLLM_TPU_RPA_TRANSPOSED_PV is False


_BASE_GUARD_KWARGS = dict(
    tpu_version=6,
    case=K.RpaCase.MIXED,
    head_dim=128,
    q_dtype=jnp.bfloat16,
    kv_dtype=jnp.bfloat16,
    bq_sz=128,
    bq_csz=64,
    bkv_csz=512,
    num_q_heads_per_kv_head=8,
    static_q_len=None,
)


@pytest.mark.parametrize(
    "overrides, expected",
    [
        # Eligible defaults (v6e, MIXED / PREFILL, bf16 / f32).
        ({}, True),
        ({"case": K.RpaCase.PREFILL, "static_q_len": 128}, True),
        ({"q_dtype": jnp.float32, "kv_dtype": jnp.float32}, True),
        # kv_update_only skips attention and must stay on the baseline path.
        ({"kv_update_only": True}, False),
        (
            {
                "tpu_version": 7,
                "bq_sz": 256,
                "bq_csz": 128,
                "kv_update_only": True,
            },
            False,
        ),
        # TPU version guard (enabled on TPU v6e and newer).
        ({"tpu_version": -1}, False),
        ({"tpu_version": 5}, False),
        ({"tpu_version": 7}, True),
        ({"tpu_version": 7, "bq_sz": 256, "bq_csz": 128}, True),
        ({"tpu_version": 8}, True),
        # Small query-block gate on TPU v7+ (n_bq < 1024 falls back; v6e stays
        # enabled).
        (
            {
                "tpu_version": 6,
                "bq_sz": 32,
                "bq_csz": 32,
                "num_q_heads_per_kv_head": 8,
            },
            True,
        ),  # n_bq=256 on v6e
        (
            {
                "tpu_version": 7,
                "bq_sz": 32,
                "bq_csz": 32,
                "num_q_heads_per_kv_head": 8,
            },
            False,
        ),  # n_bq=256 on v7
        (
            {
                "tpu_version": 7,
                "bq_sz": 64,
                "bq_csz": 64,
                "num_q_heads_per_kv_head": 8,
            },
            False,
        ),  # n_bq=512 on v7
        (
            {
                "tpu_version": 7,
                "bq_sz": 128,
                "bq_csz": 128,
                "num_q_heads_per_kv_head": 6,
            },
            False,
        ),  # n_bq=768 on v7
        (
            {
                "tpu_version": 8,
                "bq_sz": 64,
                "bq_csz": 32,
                "num_q_heads_per_kv_head": 8,
            },
            False,
        ),  # n_bq=512 on v8
        (
            {
                "tpu_version": 7,
                "bq_sz": 64,
                "bq_csz": 64,
                "num_q_heads_per_kv_head": 16,
            },
            True,
        ),  # n_bq=1024 on v7 (exact threshold)
        # Decode guard.
        (
            {
                "case": K.RpaCase.DECODE,
                "bq_sz": 1,
                "bq_csz": 1,
                "static_q_len": 1,
            },
            False,
        ),
        ({"case": K.RpaCase.DECODE}, False),
        # Head-dim guard (enabled for head_dim in {128, 256}).
        ({"head_dim": 64}, False),
        ({"head_dim": 256}, True),
        ({"head_dim": 256, "tpu_version": 7}, True),
        ({"head_dim": 256, "kv_dtype": jnp.float8_e4m3fn}, True),
        ({"head_dim": 512}, False),
        # Dtype / out_dtype / FP8 KV guard.
        ({"kv_dtype": jnp.float8_e4m3fn}, True),
        ({"kv_dtype": jnp.float8_e4m3fn, "tpu_version": 7}, True),
        ({"kv_dtype": jnp.float8_e5m2}, False),
        ({"q_dtype": jnp.float32, "kv_dtype": jnp.float8_e4m3fn}, False),
        ({"q_dtype": jnp.float8_e4m3fn, "kv_dtype": jnp.float8_e4m3fn}, False),
        ({"out_dtype": jnp.float16}, False),
        ({"out_dtype": jnp.float32}, False),
        ({"out_dtype": jnp.bfloat16}, True),
        (
            {
                "q_dtype": jnp.float32,
                "kv_dtype": jnp.float32,
                "out_dtype": jnp.float32,
            },
            True,
        ),
        (
            {
                "q_dtype": jnp.float32,
                "kv_dtype": jnp.float32,
                "out_dtype": jnp.bfloat16,
            },
            False,
        ),
        # bkv_csz guard.
        ({"bkv_csz": 128}, False),
        ({"bkv_csz": 256}, True),
        # N_comp = actual_bq_csz * num_q_heads_per_kv_head guard.
        (
            {"bq_sz": 16, "bq_csz": 16, "num_q_heads_per_kv_head": 4},
            False,
        ),  # 64
        (
            {"bq_sz": 32, "bq_csz": 16, "num_q_heads_per_kv_head": 8},
            False,
        ),  # 128
        (
            {"bq_sz": 32, "bq_csz": 32, "num_q_heads_per_kv_head": 6},
            False,
        ),  # 192
        (
            {"bq_sz": 128, "bq_csz": 64, "num_q_heads_per_kv_head": 6},
            False,
        ),  # 384
        (
            {"bq_sz": 64, "bq_csz": 32, "num_q_heads_per_kv_head": 8},
            True,
        ),  # 256
        (
            {"bq_sz": 128, "bq_csz": 128, "num_q_heads_per_kv_head": 6},
            True,
        ),  # 768
        (
            {"bq_sz": 128, "bq_csz": 128, "num_q_heads_per_kv_head": 8},
            True,
        ),  # 1024
        # actual_bq_sz % actual_bq_csz != 0 (via static_q_len clamping).
        ({"case": K.RpaCase.PREFILL, "static_q_len": 96}, False),
        # static_q_len clamping reduces actual_bq_csz and N_comp.
        ({"case": K.RpaCase.PREFILL, "static_q_len": 16}, False),  # N_comp=128
        ({"case": K.RpaCase.PREFILL, "static_q_len": 32}, True),  # N_comp=256
        ({"case": K.RpaCase.PREFILL, "static_q_len": 64}, True),  # N_comp=512
        # Unaligned bq_sz * G with clamped static_q_len.
        (
            {
                "case": K.RpaCase.PREFILL,
                "bq_sz": 100,
                "bq_csz": 100,
                "num_q_heads_per_kv_head": 4,
                "static_q_len": 64,
            },
            False,
        ),
    ],
)
def test_should_use_transposed_pv_guards(overrides, expected):
    kwargs = {**_BASE_GUARD_KWARGS, **overrides}
    assert K._should_use_transposed_pv(**kwargs) is expected


@pytest.mark.parametrize(
    "num_kv_heads, gqa_ratio, bq_sz, bkv_sz",
    [(4, 4, 256, 1024), (8, 8, 128, 1024), (8, 8, 256, 2048)],
)
def test_vmem_estimate_reduction_transposed_pv(num_kv_heads, gqa_ratio, bq_sz, bkv_sz):
    base = K.get_vmem_estimate_bytes(
        num_kv_heads,
        gqa_ratio,
        128,
        bq_sz,
        bkv_sz,
        jnp.bfloat16,
        jnp.bfloat16,
        use_transposed_pv=False,
    )
    transposed = K.get_vmem_estimate_bytes(
        num_kv_heads,
        gqa_ratio,
        128,
        bq_sz,
        bkv_sz,
        jnp.bfloat16,
        jnp.bfloat16,
        use_transposed_pv=True,
    )
    expected_saving = 2 * num_kv_heads * bq_sz * gqa_ratio * (128 - 8) * 4
    assert base - transposed == expected_saving
    assert transposed < base


@pytest.mark.parametrize(
    "num_kv_heads, num_q_heads, max_num_tokens, kv_dtype, case, static_q_len,"
    " kv_update_only, expected_bq",
    [
        # Large bf16 prefills on TPU v7 boost bq_sz when TPV is eligible.
        (2, 32, 16384, jnp.bfloat16, K.RpaCase.MIXED, None, False, (256, 128)),
        (2, 16, 8192, jnp.bfloat16, K.RpaCase.MIXED, None, False, (512, 256)),
        (1, 8, 8192, jnp.bfloat16, K.RpaCase.MIXED, None, False, (512, 256)),
        # Small buckets and small chunk_prefill_size keep base bq_sz.
        (2, 16, 1024, jnp.bfloat16, K.RpaCase.MIXED, None, False, (256, 128)),
        (2, 16, 8192, jnp.bfloat16, K.RpaCase.PREFILL, 512, False, (256, 128)),
        # kv_update_only disables TPV bq_sz boost to stay on upstream defaults.
        (2, 16, 8192, jnp.bfloat16, K.RpaCase.MIXED, None, True, (256, 128)),
        # FP8 KV gets TPV bq_sz boost on large prefills; decode stays unchanged.
        (
            2,
            32,
            16384,
            jnp.float8_e4m3fn,
            K.RpaCase.MIXED,
            None,
            False,
            (256, 128),
        ),
        (
            2,
            16,
            4096,
            jnp.float8_e4m3fn,
            K.RpaCase.MIXED,
            None,
            False,
            (512, 256),
        ),
        (2, 16, 8192, jnp.bfloat16, K.RpaCase.DECODE, 1, False, (1, 1)),
    ],
)
def test_v7_default_block_sizes_tpv_boost(
    num_kv_heads,
    num_q_heads,
    max_num_tokens,
    kv_dtype,
    case,
    static_q_len,
    kv_update_only,
    expected_bq,
):
    """Verifies TPU v7 bq_sz boost triggers only for eligible large prefills."""
    with _mock_tpu(7):
        bs = K.get_default_block_sizes(
            jnp.bfloat16,
            kv_dtype,
            num_q_heads,
            num_kv_heads,
            128,
            128,
            max_num_tokens,
            1,
            max(16, max_num_tokens // 128),
            case=case,
            static_q_len=static_q_len,
            kv_update_only=kv_update_only,
            use_transposed_pv=True,
        )
    assert (bs["bq_sz"], bs["bq_csz"]) == expected_bq


@pytest.mark.parametrize(
    "tpu_version, num_kv_heads, num_q_heads, page_size, max_num_tokens,"
    " pages_per_seq, kv_dtype, case, static_q_len, kv_update_only,"
    " expected_bkv_sz",
    [
        # Long bf16 prefills on TPU v7 within the 44 MiB VMEM budget use 4096.
        (
            7,
            2,
            32,
            128,
            16384,
            128,
            jnp.bfloat16,
            K.RpaCase.MIXED,
            None,
            False,
            4096,
        ),
        (
            7,
            2,
            16,
            128,
            8192,
            64,
            jnp.bfloat16,
            K.RpaCase.MIXED,
            None,
            False,
            4096,
        ),
        (
            7,
            4,
            16,
            128,
            8192,
            64,
            jnp.bfloat16,
            K.RpaCase.MIXED,
            None,
            False,
            4096,
        ),
        (
            7,
            1,
            8,
            128,
            8192,
            64,
            jnp.bfloat16,
            K.RpaCase.MIXED,
            None,
            False,
            4096,
        ),
        (
            7,
            2,
            16,
            128,
            2048,
            64,
            jnp.bfloat16,
            K.RpaCase.PREFILL,
            2048,
            False,
            4096,
        ),
        # kv_update_only keeps baseline bkv_sz=2048.
        (
            7,
            2,
            16,
            128,
            8192,
            64,
            jnp.bfloat16,
            K.RpaCase.MIXED,
            None,
            True,
            2048,
        ),
        # Shorter max_kv (< 8192) keeps bkv_sz=2048 to avoid over-fetching.
        (
            7,
            2,
            16,
            128,
            4096,
            32,
            jnp.bfloat16,
            K.RpaCase.MIXED,
            None,
            False,
            2048,
        ),
        (
            7,
            2,
            16,
            128,
            2048,
            16,
            jnp.bfloat16,
            K.RpaCase.MIXED,
            None,
            False,
            2048,
        ),
        # Small query buckets (< 1024) keep bkv_sz=2048 even with long max_kv.
        (
            7,
            2,
            16,
            128,
            512,
            64,
            jnp.bfloat16,
            K.RpaCase.MIXED,
            None,
            False,
            2048,
        ),
        (
            7,
            2,
            16,
            128,
            8192,
            64,
            jnp.bfloat16,
            K.RpaCase.PREFILL,
            512,
            False,
            2048,
        ),
        # Small page_size (> 32 pages per 4096 block) keeps bkv_sz=2048.
        (
            7,
            2,
            16,
            64,
            8192,
            128,
            jnp.bfloat16,
            K.RpaCase.MIXED,
            None,
            False,
            2048,
        ),
        # High H_kv exceeding the 44 MiB VMEM budget keeps bkv_sz=2048.
        (
            7,
            8,
            64,
            128,
            8192,
            64,
            jnp.bfloat16,
            K.RpaCase.MIXED,
            None,
            False,
            2048,
        ),
        (
            7,
            16,
            64,
            128,
            8192,
            64,
            jnp.bfloat16,
            K.RpaCase.MIXED,
            None,
            False,
            2048,
        ),
        # FP8 KV gets bkv_sz=4096 when eligible; decode and v6e stay unchanged.
        (
            7,
            2,
            32,
            128,
            16384,
            128,
            jnp.float8_e4m3fn,
            K.RpaCase.MIXED,
            None,
            False,
            4096,
        ),
        (
            7,
            2,
            16,
            128,
            4096,
            32,
            jnp.float8_e4m3fn,
            K.RpaCase.MIXED,
            None,
            False,
            2048,
        ),
        (
            7,
            2,
            16,
            128,
            8192,
            64,
            jnp.bfloat16,
            K.RpaCase.DECODE,
            1,
            False,
            8192,
        ),
        (
            6,
            2,
            32,
            128,
            16384,
            128,
            jnp.bfloat16,
            K.RpaCase.MIXED,
            None,
            False,
            1024,
        ),
    ],
)
def test_v7_default_block_sizes_bkv4096_boost(
    tpu_version,
    num_kv_heads,
    num_q_heads,
    page_size,
    max_num_tokens,
    pages_per_seq,
    kv_dtype,
    case,
    static_q_len,
    kv_update_only,
    expected_bkv_sz,
):
    """Verifies TPU v7 bkv_sz=4096 gating on length, page count, and VMEM."""
    with _mock_tpu(tpu_version):
        bs = K.get_default_block_sizes(
            jnp.bfloat16,
            kv_dtype,
            num_q_heads,
            num_kv_heads,
            128,
            page_size,
            max_num_tokens,
            1,
            pages_per_seq,
            case=case,
            static_q_len=static_q_len,
            kv_update_only=kv_update_only,
            use_transposed_pv=True,
        )
    assert bs["bkv_sz"] == expected_bkv_sz


@pytest.mark.parametrize(
    "num_kv_heads, num_q_heads, head_dim, max_num_tokens, pages_per_seq,"
    " kv_dtype, expected_bq, expected_bkv",
    [
        # D=256 BF16 H_kv=2 boosts bq within 44 MiB VMEM (36.5 MiB at bkv=2048)
        # while capping bkv_sz at 2048 (bkv=4096 would be 48.5 MiB > 44 MiB).
        (2, 16, 256, 8192, 64, jnp.bfloat16, (512, 256), 2048),
        (2, 32, 256, 16384, 128, jnp.bfloat16, (256, 128), 2048),
        # D=256 BF16 H_kv=4 exceeds 44 MiB at bkv=4096 (64.5 MiB), stays 2048.
        (4, 16, 256, 8192, 64, jnp.bfloat16, (512, 256), 2048),
        # D=256 BF16 H_kv=1 fits both bq=512 and bkv=4096 (20.25 MiB <= 44 MiB).
        (1, 8, 256, 8192, 64, jnp.bfloat16, (512, 256), 4096),
        # D=256 FP8 KV H_kv=2 fits both bq=512 and bkv=4096 (32.5 MiB <= 44 MiB).
        (2, 16, 256, 8192, 64, jnp.float8_e4m3fn, (512, 256), 4096),
        # Padded actual_head_dim=192 aligns to 256 and shares D=256 guards.
        (2, 16, 192, 8192, 64, jnp.bfloat16, (512, 256), 2048),
        # D=256 BF16 H_kv=8 exceeds 44 MiB, stays at bkv=2048.
        (8, 32, 256, 8192, 64, jnp.bfloat16, (512, 256), 2048),
    ],
)
def test_v7_default_block_sizes_d256_vmem_guards(
    num_kv_heads,
    num_q_heads,
    head_dim,
    max_num_tokens,
    pages_per_seq,
    kv_dtype,
    expected_bq,
    expected_bkv,
):
    """Verifies D=256 VMEM caps prevent OOM while keeping bkv=4096 when safe."""
    with _mock_tpu(7):
        bs = K.get_default_block_sizes(
            jnp.bfloat16,
            kv_dtype,
            num_q_heads,
            num_kv_heads,
            head_dim,
            128,
            max_num_tokens,
            1,
            pages_per_seq,
            case=K.RpaCase.MIXED,
            use_transposed_pv=True,
        )
    assert (bs["bq_sz"], bs["bq_csz"]) == expected_bq
    assert bs["bkv_sz"] == expected_bkv


@pytest.mark.parametrize(
    "q_dtype, tpu_version, max_kv_len, sliding_window, expected",
    [
        (jnp.bfloat16, 6, 32767, None, jnp.int16),
        (jnp.bfloat16, 7, 16384, None, jnp.int16),
        # Exceeding int16.max falls back to int32 to prevent overflow.
        (jnp.bfloat16, 7, 32768, None, jnp.int32),
        # Sliding window forces int32 even within int16 range.
        (jnp.bfloat16, 7, 4096, 256, jnp.int32),
        # FP32 (q_packing == 1) and TPU v5 stay on int32.
        (jnp.float32, 7, 4096, None, jnp.int32),
        (jnp.bfloat16, 5, 4096, None, jnp.int32),
    ],
)
def test_select_tpv_mask_int_dtype(
    q_dtype, tpu_version, max_kv_len, sliding_window, expected
):
    got = K._select_tpv_mask_int_dtype(q_dtype, tpu_version, max_kv_len, sliding_window)
    assert got == expected


def test_tpv_wave_unroll_and_epilogue_selection():
    """Verifies CPU wave-packing, IMEM unroll budget, and D=256 epilogue slicing."""
    # H_kv=2 pairs across KV heads with 256-col micro-tiles.
    cfg_h2 = K._select_tpv_wave_config(
        is_v7_plus=True,
        actual_num_kv_heads=2,
        num_q_heads_per_kv_head=8,
        actual_bq_sz=512,
        actual_bq_csz=256,
        bkv_csz=512,
    )
    assert cfg_h2.kv_heads_per_wave == 2
    assert cfg_h2.q_tiles_per_wave == 1
    assert cfg_h2.sub_bq_csz == 32
    assert cfg_h2.interleave_slots is True

    # H_kv=1 pairs across Q tiles on v7+ and stays single-slot on v6e.
    cfg_h1_v7 = K._select_tpv_wave_config(
        is_v7_plus=True,
        actual_num_kv_heads=1,
        num_q_heads_per_kv_head=8,
        actual_bq_sz=512,
        actual_bq_csz=256,
        bkv_csz=512,
    )
    assert cfg_h1_v7.kv_heads_per_wave == 1
    assert cfg_h1_v7.q_tiles_per_wave == 2
    assert cfg_h1_v7.sub_bq_csz == 32
    assert cfg_h1_v7.single_chunk_wave_count == 8

    cfg_h1_v6 = K._select_tpv_wave_config(
        is_v7_plus=False,
        actual_num_kv_heads=1,
        num_q_heads_per_kv_head=8,
        actual_bq_sz=128,
        actual_bq_csz=64,
        bkv_csz=512,
    )
    assert cfg_h1_v6.kv_heads_per_wave == 1
    assert cfg_h1_v6.q_tiles_per_wave == 1
    assert cfg_h1_v6.interleave_slots is False

    # IMEM-guarded unroll selection: 8x on v7+ D=128, halved to 4x on D=256,
    # capped at 4x on v6e.
    assert (
        K._select_tpv_unroll_factor(
            is_v7_plus=True,
            bkv_sz=4096,
            bkv_csz=512,
            single_chunk_wave_count=8,
            head_dim=128,
        )
        == 8
    )
    assert (
        K._select_tpv_unroll_factor(
            is_v7_plus=True,
            bkv_sz=4096,
            bkv_csz=512,
            single_chunk_wave_count=8,
            head_dim=256,
        )
        == 4
    )
    assert (
        K._select_tpv_unroll_factor(
            is_v7_plus=False,
            bkv_sz=4096,
            bkv_csz=512,
            single_chunk_wave_count=8,
            head_dim=128,
        )
        == 4
    )

    # D=256 epilogue slicing bounds cols to 512 (BF16) and 256 (FP32).
    assert (
        K._select_tpv_epilogue_bq_csz(
            head_dim=128,
            q_packing=2,
            actual_bq_sz=512,
            actual_bq_csz=256,
            num_q_heads_per_kv_head=8,
            num_q_heads_per_kv_head_per_packing=4,
        )
        == 256
    )
    assert (
        K._select_tpv_epilogue_bq_csz(
            head_dim=256,
            q_packing=2,
            actual_bq_sz=512,
            actual_bq_csz=256,
            num_q_heads_per_kv_head=8,
            num_q_heads_per_kv_head_per_packing=4,
        )
        == 64
    )
    assert (
        K._select_tpv_epilogue_bq_csz(
            head_dim=256,
            q_packing=1,
            actual_bq_sz=256,
            actual_bq_csz=128,
            num_q_heads_per_kv_head=8,
            num_q_heads_per_kv_head_per_packing=8,
        )
        == 32
    )


def test_staggered_and_deferred_schedule_invariants():
    """Verifies peak live deferred pv0 <= 1, last-KV-use, and odd-H_kv waves."""
    for pair_kv_heads, h_kv in ((True, 4), (False, 1)):
        s0, s1 = K._build_staggered_streams(
            [0, 1, 2, 3], [0, 32, 64, 96], h_kv, pair_kv_heads=pair_kv_heads
        )
        assert len(s0) == len(s1) > 0
        assert [it.is_merge for it in s0] == [i % 2 == 1 for i in range(len(s0))]
        last_use = K._compute_last_kv_uses(s0, s1)
        seen_last = {}
        pending_sm = [None, None]
        pending_pv = [None, None]
        live_pv0: set[tuple[int, int]] = set()
        peak_live = 0
        for step in range(len(s0) + 3):
            wave = K._staggered_wave_items(s0, s1, step)
            next_sm = [None, None]
            next_pv = [None, None]
            for sid in K._staggered_stream_order(step):
                pv_it = pending_pv[sid]
                if pv_it is not None:
                    key = (pv_it.kv_head_idx, pv_it.bq_start)
                    if pv_it.is_merge:
                        live_pv0.remove(key)
                    else:
                        live_pv0.add(key)
                    peak_live = max(peak_live, len(live_pv0))
                next_pv[sid] = pending_sm[sid]
                qk_it = wave[sid]
                if qk_it is not None:
                    ck = (qk_it.group_idx, qk_it.is_merge, qk_it.kv_head_idx)
                    seen_last[ck] = (step, sid)
                    next_sm[sid] = qk_it
            pending_pv, pending_sm = next_pv, next_sm
        assert not live_pv0 and peak_live == 1
        assert seen_last == last_use

    waves = K._build_deferred_tpv_waves([0, 1], [0, 32], 3, 2)
    assert [w[0].is_merge for w in waves] == [i % 2 == 1 for i in range(len(waves))]
    assert [len(w) for w in waves] == [2, 2, 2, 2, 1, 1, 1, 1]


def test_v7_default_block_sizes_scales_with_vmem_limit():
    """Verifies the TPU v7 boost budget tracks vmem_limit_bytes and chip info."""
    mib = 1024 * 1024
    # 32 MiB * 0.6875 = 22 MiB: blocks H_kv=2, G=8, D=128 bkv=4096 (24.5 MiB).
    with _mock_tpu(7, tpu_info=SimpleNamespace(vmem_capacity_bytes=32 * mib)):
        bs_chip = K.get_default_block_sizes(
            jnp.bfloat16, jnp.bfloat16, 16, 2, 128, 128, 8192, 1, 64,
            case=K.RpaCase.MIXED, use_transposed_pv=True,
        )  # fmt: skip
    assert bs_chip["bkv_sz"] == 2048
    with _mock_tpu(7):
        bs_tight = K.get_default_block_sizes(
            jnp.bfloat16, jnp.bfloat16, 16, 2, 128, 128, 8192, 1, 64,
            case=K.RpaCase.MIXED, use_transposed_pv=True,
            vmem_limit_bytes=32 * mib,
        )  # fmt: skip
        # 80 MiB * 0.6875 = 55 MiB: admits D=256 H_kv=2 bkv=4096 (48.5 MiB).
        bs_wide = K.get_default_block_sizes(
            jnp.bfloat16, jnp.bfloat16, 16, 2, 256, 128, 8192, 1, 64,
            case=K.RpaCase.MIXED, use_transposed_pv=True,
            vmem_limit_bytes=80 * mib,
        )  # fmt: skip
    assert bs_tight["bkv_sz"] == 2048
    assert bs_wide["bkv_sz"] == 4096


def test_get_default_block_sizes_attention_interface_contract():
    """Verifies the 9-positional + case= contract stays unboosted by default."""
    args = (jnp.bfloat16, jnp.bfloat16, 16, 2, 128, 128, 8192, 4, 64)
    with (
        mock.patch.object(K, "get_tpu_version", return_value=7, autospec=True),
        mock.patch.object(
            K.pltpu, "get_tpu_info", side_effect=AssertionError("unexpected call")
        ),
    ):
        bs_off = K.get_default_block_sizes(*args, case=K.RpaCase.MIXED)
    assert set(bs_off) == {"bq_sz", "bkv_sz", "bq_csz", "bkv_csz"}
    assert (bs_off["bq_sz"], bs_off["bq_csz"], bs_off["bkv_sz"]) == (256, 128, 2048)
    with _mock_tpu(7):
        bs_on = K.get_default_block_sizes(
            *args, case=K.RpaCase.MIXED, use_transposed_pv=True
        )
    assert (bs_on["bq_sz"], bs_on["bq_csz"], bs_on["bkv_sz"]) == (512, 256, 4096)


# ---------------------------------------------------------------------------
# TPU numerical parity tests
# ---------------------------------------------------------------------------


def _make_batch(
    q_lens: list[int],
    kv_lens: list[int],
    *,
    num_kv_heads: int,
    num_q_heads: int,
    head_dim: int = 128,
    page_size: int = 128,
    min_pages_per_seq: int = 4,
    min_tokens: int = 256,
    q_dtype=jnp.bfloat16,
    kv_dtype=jnp.bfloat16,
    distribution: tuple[int, int, int] | None = None,
    seed: int = 0,
):
    rng = np.random.default_rng(seed)
    num_seqs = len(q_lens)
    assert len(kv_lens) == num_seqs
    total_q = sum(q_lens)
    max_num_tokens = max(total_q, min_tokens)
    pages_per_seq = max(
        min_pages_per_seq,
        max((kl + page_size - 1) // page_size for kl in kv_lens),
    )
    total_pages = num_seqs * pages_per_seq

    scale = 0.25 if kv_dtype == jnp.float8_e4m3fn else 0.5
    q = jnp.asarray(
        rng.standard_normal((max_num_tokens, num_q_heads, head_dim)) * scale,
        q_dtype,
    )
    k = jnp.asarray(
        rng.standard_normal((max_num_tokens, num_kv_heads, head_dim)) * scale,
        kv_dtype,
    )
    v = jnp.asarray(
        rng.standard_normal((max_num_tokens, num_kv_heads, head_dim)) * scale,
        kv_dtype,
    )

    cache_shape = K.get_kv_cache_shape(
        total_pages, page_size, num_kv_heads, head_dim, kv_dtype
    )
    flat_cache = np.zeros((total_pages * page_size, *cache_shape[2:]), np.float32)

    perm = rng.permutation(total_pages).astype(np.int32)
    for s_idx, (ql, kl) in enumerate(zip(q_lens, kv_lens)):
        hist = kl - ql
        if hist > 0:
            hk = jnp.asarray(
                rng.standard_normal((hist, num_kv_heads, head_dim)) * scale,
                kv_dtype,
            )
            hv = jnp.asarray(
                rng.standard_normal((hist, num_kv_heads, head_dim)) * scale,
                kv_dtype,
            )
            merged = np.asarray(K.merge_kv(hk, hv).astype(jnp.float32))
            seq_pages = perm[s_idx * pages_per_seq : (s_idx + 1) * pages_per_seq]
            pos = np.arange(hist)
            dst = seq_pages[pos // page_size] * page_size + (pos % page_size)
            flat_cache[dst] = merged

    kv_cache = jnp.asarray(flat_cache.reshape(cache_shape), kv_dtype)
    cu_q = np.cumsum([0, *q_lens], dtype=np.int32)
    dist = (
        np.asarray(distribution, dtype=np.int32)
        if distribution is not None
        else np.asarray([0, 0, num_seqs], dtype=np.int32)
    )
    return dict(
        q=q,
        k=k,
        v=v,
        kv_cache=kv_cache,
        kv_lens=jnp.asarray(kv_lens, jnp.int32),
        page_indices=jnp.asarray(perm, jnp.int32),
        cu_q_lens=jnp.asarray(cu_q, jnp.int32),
        distribution=jnp.asarray(dist, jnp.int32),
        total_q=total_q,
    )


_RPA_SCOPE_RE = re.compile(
    r"RPA([dpm])-p_\d+-bq_\d+_\d+-bkv_\d+_\d+"
    r"(?:-sw_\d+)?(?:-kv_update_only)?(-tpv)?"
)


def _lower_rpa_scopes(lowered_text: str, case: K.RpaCase) -> set[tuple[str, bool]]:
    return {
        (m.group(0), m.group(2) == "-tpv")
        for m in _RPA_SCOPE_RE.finditer(lowered_text)
        if m.group(1) == case.symbol
    }


def _assert_tpv_gate(
    batch,
    *,
    case: K.RpaCase,
    expected: bool,
    block_sizes: tuple[int, int, int, int] | None = None,
    static_q_len: int | None = None,
    out_dtype=None,
    kv_update_only: bool = False,
    use_transposed_pv: bool = True,
) -> set[str]:
    """Lowers ragged_paged_attention and asserts the stage's -tpv kernel name."""
    kwargs: dict = {
        "sm_scale": batch["q"].shape[-1] ** -0.5,
        "out_dtype": out_dtype,
        "kv_update_only": kv_update_only,
        "use_transposed_pv": use_transposed_pv,
    }
    if case == K.RpaCase.PREFILL:
        assert static_q_len is not None
        kwargs["chunk_prefill_size"] = static_q_len
    if block_sizes is not None:
        key = {
            K.RpaCase.DECODE: "d_block_sizes",
            K.RpaCase.PREFILL: "p_block_sizes",
            K.RpaCase.MIXED: "m_block_sizes",
        }[case]
        kwargs[key] = block_sizes
    lowered = K.ragged_paged_attention.lower(
        batch["q"],
        batch["k"],
        batch["v"],
        batch["kv_cache"],
        batch["kv_lens"],
        batch["page_indices"],
        batch["cu_q_lens"],
        batch["distribution"],
        **kwargs,
    )
    text = lowered.as_text()
    matches = _lower_rpa_scopes(text, case)
    assert matches, f"No RPA{case.symbol} kernel name found in lowered HLO"
    want = expected and use_transposed_pv and K.get_tpu_version() >= 6
    assert all(is_tpv is want for _, is_tpv in matches), (
        f"Expected RPA{case.symbol} tpv={want}, got {sorted(matches)}"
    )
    return {name for name, _ in matches}


def _assert_parity(
    batch,
    *,
    tol: float = 2e-2,
    rel_l2_tol: float | None = 2e-2,
    skip_kv_update: bool = False,
    use_transposed_pv: bool = True,
    **kwargs,
):
    sm_scale = batch["q"].shape[-1] ** -0.5
    ref_kwargs = {
        k: v
        for k, v in kwargs.items()
        if k not in ("chunk_prefill_size", "m_block_sizes", "p_block_sizes")
    }
    ref_out, ref_kv = K.ref_ragged_paged_attention(
        batch["q"],
        batch["k"],
        batch["v"],
        batch["kv_cache"],
        batch["kv_lens"],
        batch["page_indices"],
        batch["cu_q_lens"],
        batch["distribution"],
        sm_scale=sm_scale,
        skip_kv_update=skip_kv_update,
        **ref_kwargs,
    )
    out, new_kv = K.ragged_paged_attention(
        batch["q"].copy(),
        batch["k"].copy(),
        batch["v"].copy(),
        batch["kv_cache"].copy(),
        batch["kv_lens"],
        batch["page_indices"],
        batch["cu_q_lens"],
        batch["distribution"],
        sm_scale=sm_scale,
        skip_kv_update=skip_kv_update,
        use_transposed_pv=use_transposed_pv,
        **kwargs,
    )
    total_q = batch["total_q"]
    actual = np.asarray(out[:total_q].astype(jnp.float32))
    expected = np.asarray(ref_out.astype(jnp.float32))
    np.testing.assert_allclose(actual, expected, atol=tol, rtol=0)
    if rel_l2_tol is not None:
        denom = max(float(np.linalg.norm(expected)), 1e-12)
        rel_l2 = float(np.linalg.norm(actual - expected)) / denom
        assert rel_l2 <= rel_l2_tol, f"rel_l2={rel_l2:.6f} > {rel_l2_tol}"
    if skip_kv_update:
        np.testing.assert_array_equal(
            np.asarray(new_kv.astype(jnp.float32)),
            np.asarray(batch["kv_cache"].astype(jnp.float32)),
        )
    else:
        np.testing.assert_array_equal(
            np.asarray(new_kv.astype(jnp.float32)),
            np.asarray(ref_kv.astype(jnp.float32)),
        )
    return actual, expected


@pytest.mark.tpu_test
def test_tpu_tpv_dispatch_traces_runner_and_default_off():
    """Proves _TpvKernelRunner is traced only when opted in and eligible."""
    _require_tpu()
    batch = _make_batch(
        [1, 128, 256],
        [512, 640, 1024],
        num_kv_heads=2,
        num_q_heads=16,
        distribution=(1, 2, 3),
        min_tokens=512,
        seed=3,
    )
    args = (
        batch["q"],
        batch["k"],
        batch["v"],
        batch["kv_cache"],
        batch["kv_lens"],
        batch["page_indices"],
        batch["cu_q_lens"],
        batch["distribution"],
    )
    sm_scale = batch["q"].shape[-1] ** -0.5
    on_v6_plus = K.get_tpu_version() >= 6

    def _trace_count(**kwargs) -> tuple[int, str]:
        K.ragged_paged_attention.clear_cache()
        try:
            with mock.patch.object(
                K, "_TpvKernelRunner", wraps=K._TpvKernelRunner
            ) as spy:
                text = K.ragged_paged_attention.lower(
                    *args, sm_scale=sm_scale, **kwargs
                ).as_text()
                return spy.call_count, text
        finally:
            K.ragged_paged_attention.clear_cache()

    # Default (use_transposed_pv omitted) stays on the baseline path.
    count, text = _trace_count(chunk_prefill_size=128)
    assert count == 0
    for case in (K.RpaCase.DECODE, K.RpaCase.PREFILL, K.RpaCase.MIXED):
        scopes = _lower_rpa_scopes(text, case)
        assert scopes and all(not is_tpv for _, is_tpv in scopes)

    # Opted in: PREFILL and MIXED trace _TpvKernelRunner on v6e+; DECODE never does.
    count, text = _trace_count(chunk_prefill_size=128, use_transposed_pv=True)
    assert count == (2 if on_v6_plus else 0)
    assert all(not is_tpv for _, is_tpv in _lower_rpa_scopes(text, K.RpaCase.DECODE))
    for case in (K.RpaCase.PREFILL, K.RpaCase.MIXED):
        scopes = _lower_rpa_scopes(text, case)
        assert scopes and all(is_tpv is on_v6_plus for _, is_tpv in scopes)

    # Ineligible PREFILL (16 * 8 = 128 < 256 cols) stays off TPV; MIXED stays on.
    count, text = _trace_count(chunk_prefill_size=16, use_transposed_pv=True)
    assert count == (1 if on_v6_plus else 0)
    assert all(not is_tpv for _, is_tpv in _lower_rpa_scopes(text, K.RpaCase.PREFILL))
    assert all(
        is_tpv is on_v6_plus for _, is_tpv in _lower_rpa_scopes(text, K.RpaCase.MIXED)
    )

    # kv_update_only and mismatched out_dtype stay off TPV even when opted in.
    # Use float16 (same 16-bit width as bfloat16) because the baseline epilogue
    # bitcasts out_dtype into the q.dtype-sized bo_x2_ref buffer.
    assert _trace_count(use_transposed_pv=True, kv_update_only=True)[0] == 0
    assert _trace_count(use_transposed_pv=True, out_dtype=jnp.float16)[0] == 0


@pytest.mark.tpu_test
def test_tpu_deferred_and_staggered_dispatch():
    """Proves even H_kv traces staggered deferred and odd H_kv uses fallback."""
    _require_tpu()
    if K.get_tpu_version() < 6:
        pytest.skip("TPV requires TPU v6e+.")
    for h_kv, want_staggered in ((2, True), (3, False)):
        batch = _make_batch(
            [256],
            [2560],
            num_kv_heads=h_kv,
            num_q_heads=h_kv * 8,
            min_tokens=256,
            seed=5,
        )
        K.ragged_paged_attention.clear_cache()
        try:
            with (
                mock.patch.object(
                    K._TpvKernelRunner,
                    "_run_staggered_deferred",
                    autospec=True,
                    side_effect=K._TpvKernelRunner._run_staggered_deferred,
                ) as stag_spy,
                mock.patch.object(
                    K, "_build_deferred_tpv_waves", wraps=K._build_deferred_tpv_waves
                ) as fb_spy,
            ):
                K.ragged_paged_attention.lower(
                    batch["q"],
                    batch["k"],
                    batch["v"],
                    batch["kv_cache"],
                    batch["kv_lens"],
                    batch["page_indices"],
                    batch["cu_q_lens"],
                    batch["distribution"],
                    sm_scale=batch["q"].shape[-1] ** -0.5,
                    m_block_sizes=(128, 2048, 64, 512),
                    use_transposed_pv=True,
                )
                assert (stag_spy.call_count > 0) is want_staggered
                assert (fb_spy.call_count > 0) is (not want_staggered)
        finally:
            K.ragged_paged_attention.clear_cache()


@pytest.mark.tpu_test
def test_tpu_prepare_block_sizes_forwards_tpv_args():
    """Proves _prepare_block_sizes forwards TPV gating args and vmem_limit_bytes."""
    _require_tpu()
    batch = _make_batch(
        [1, 128, 256],
        [512, 640, 1024],
        num_kv_heads=2,
        num_q_heads=16,
        distribution=(1, 2, 3),
        min_tokens=512,
        seed=9,
    )
    vmem_limit = 32 * 1024 * 1024
    K.ragged_paged_attention.clear_cache()
    try:
        with mock.patch.object(
            K, "get_default_block_sizes", wraps=K.get_default_block_sizes
        ) as spy:
            K.ragged_paged_attention.lower(
                batch["q"],
                batch["k"],
                batch["v"],
                batch["kv_cache"],
                batch["kv_lens"],
                batch["page_indices"],
                batch["cu_q_lens"],
                batch["distribution"],
                sm_scale=batch["q"].shape[-1] ** -0.5,
                chunk_prefill_size=128,
                out_dtype=jnp.float32,
                kv_update_only=True,
                use_transposed_pv=True,
                vmem_limit_bytes=vmem_limit,
            )
            by_case = {c.kwargs["case"]: c.kwargs for c in spy.call_args_list}
    finally:
        K.ragged_paged_attention.clear_cache()

    expected_static = {
        K.RpaCase.DECODE: 1,
        K.RpaCase.PREFILL: 128,
        K.RpaCase.MIXED: None,
    }
    assert set(by_case) == set(expected_static)
    for case, static_q in expected_static.items():
        kw = by_case[case]
        assert kw["static_q_len"] == static_q
        assert kw["out_dtype"] == jnp.float32
        assert kw["kv_update_only"] is True
        assert kw["use_transposed_pv"] is True
        assert kw["vmem_limit_bytes"] == vmem_limit


@pytest.mark.tpu_test
@pytest.mark.parametrize(
    "q_lens, kv_lens, distribution, chunk_prefill_size",
    [
        # Low-context single MIXED requests inside a large compiled bucket.
        ([16], [64], (0, 0, 1), None),
        ([64], [128], (0, 0, 1), None),
        ([128], [256], (0, 0, 1), None),
        ([128], [512], (0, 0, 1), None),
        # Medium and long context MIXED requests (including multi-bkv_sz
        # interior unmasked 4-chunk/pair unroll + boundary masked transitions).
        ([256], [1024], (0, 0, 1), None),
        ([512], [2048], (0, 0, 1), None),
        ([256], [2560], (0, 0, 1), None),
        # Multi-request MIXED batch (ragged q_lens and kv_lens).
        ([32, 96, 160], [128, 640, 1200], (0, 0, 3), None),
        # PREFILL mode (chunk_prefill_size set), single and multi-request.
        ([256], [256], (0, 1, 1), 256),
        ([128, 128], [512, 1024], (0, 2, 2), 128),
        # Combined DECODE + MIXED batch.
        ([1, 1, 64, 192], [512, 1024, 384, 1024], (2, 2, 4), None),
    ],
)
def test_tpu_parity_contexts_and_modes(
    q_lens, kv_lens, distribution, chunk_prefill_size
):
    _require_tpu()
    batch = _make_batch(
        q_lens,
        kv_lens,
        num_kv_heads=2,
        num_q_heads=16,
        distribution=distribution,
    )
    if distribution[0] > 0:
        _assert_tpv_gate(batch, case=K.RpaCase.DECODE, expected=False, static_q_len=1)
    if chunk_prefill_size is not None:
        _assert_tpv_gate(
            batch,
            case=K.RpaCase.PREFILL,
            expected=True,
            static_q_len=chunk_prefill_size,
        )
    if distribution[2] > distribution[1]:
        _assert_tpv_gate(batch, case=K.RpaCase.MIXED, expected=True)
    _assert_parity(batch, chunk_prefill_size=chunk_prefill_size)


@pytest.mark.tpu_test
@pytest.mark.parametrize(
    "gqa_ratio, m_block_sizes",
    [
        (4, None),
        (8, None),
        (16, None),
        # Non-power-of-2 G=6: default falls back on v6e (N=384) and uses
        # transposed PV on v7+ (N=768, n_bq=1536); explicit (128, 512, 128, 512)
        # exercises N=768 on v6e and the n_bq < 1024 fallback on v7+.
        (6, None),
        (6, (128, 512, 128, 512)),
    ],
)
def test_tpu_parity_gqa_ratios(gqa_ratio, m_block_sizes):
    _require_tpu()
    batch = _make_batch(
        [128, 256],
        [512, 1024],
        num_kv_heads=2,
        num_q_heads=2 * gqa_ratio,
        min_tokens=512,
    )
    tpu_version = K.get_tpu_version()
    if gqa_ratio == 6 and m_block_sizes is None:
        expected_tpv = tpu_version >= 7
    elif gqa_ratio == 6:
        expected_tpv = tpu_version == 6
    else:
        expected_tpv = True
    _assert_tpv_gate(
        batch,
        case=K.RpaCase.MIXED,
        expected=expected_tpv,
        block_sizes=m_block_sizes,
    )
    _assert_parity(batch, m_block_sizes=m_block_sizes)


@pytest.mark.tpu_test
@pytest.mark.parametrize(
    "extra_kwargs",
    [
        {"sliding_window": 256},
        {"soft_cap": 30.0},
        {"sliding_window": 192, "soft_cap": 50.0},
        {"use_causal_mask": False},
        {"skip_kv_update": True},
        {"q_scale": 0.5, "k_scale": 0.75, "v_scale": 1.25},
        {"q_scale": 0.5, "k_scale": 0.75, "v_scale": 1.25, "soft_cap": 30.0},
        {"mask_value": -10.0},
    ],
)
def test_tpu_parity_attention_features(extra_kwargs):
    _require_tpu()
    batch = _make_batch(
        [64, 192],
        [640, 1024],
        num_kv_heads=2,
        num_q_heads=16,
        min_tokens=512,
    )
    if extra_kwargs.get("skip_kv_update"):
        # Populate current positions in cache so skip_kv_update reads valid K/V.
        batch_no_hist = _make_batch(
            [0, 0],
            [640, 1024],
            num_kv_heads=2,
            num_q_heads=16,
            min_tokens=512,
            seed=1,
        )
        batch["kv_cache"] = batch_no_hist["kv_cache"]
        batch["page_indices"] = batch_no_hist["page_indices"]
    _assert_tpv_gate(batch, case=K.RpaCase.MIXED, expected=True)
    _assert_parity(batch, **extra_kwargs)


@pytest.mark.tpu_test
def test_tpu_parity_skip_kv_update_negative_control():
    """Verifies skip_kv_update ignores garbage K/V under TPV and preserves cache."""
    _require_tpu()
    batch = _make_batch(
        [128, 256],
        [640, 1024],
        num_kv_heads=2,
        num_q_heads=16,
        min_tokens=512,
        seed=71,
    )
    cached_batch = _make_batch(
        [0, 0],
        [640, 1024],
        num_kv_heads=2,
        num_q_heads=16,
        min_tokens=512,
        seed=72,
    )
    batch["kv_cache"] = cached_batch["kv_cache"]
    batch["page_indices"] = cached_batch["page_indices"]
    _assert_tpv_gate(batch, case=K.RpaCase.MIXED, expected=True)

    sm_scale = batch["q"].shape[-1] ** -0.5
    skip_out, skip_kv = K.ragged_paged_attention(
        batch["q"].copy(),
        batch["k"].copy(),
        batch["v"].copy(),
        batch["kv_cache"].copy(),
        batch["kv_lens"],
        batch["page_indices"],
        batch["cu_q_lens"],
        batch["distribution"],
        sm_scale=sm_scale,
        skip_kv_update=True,
        use_transposed_pv=True,
    )
    ref_out, _ = K.ref_ragged_paged_attention(
        batch["q"],
        batch["k"],
        batch["v"],
        batch["kv_cache"],
        batch["kv_lens"],
        batch["page_indices"],
        batch["cu_q_lens"],
        batch["distribution"],
        sm_scale=sm_scale,
        skip_kv_update=True,
    )
    # Negative control: running without skip_kv_update overwrites cache & output.
    bad_out, bad_kv = K.ragged_paged_attention(
        batch["q"].copy(),
        batch["k"].copy(),
        batch["v"].copy(),
        batch["kv_cache"].copy(),
        batch["kv_lens"],
        batch["page_indices"],
        batch["cu_q_lens"],
        batch["distribution"],
        sm_scale=sm_scale,
        skip_kv_update=False,
        use_transposed_pv=True,
    )
    total_q = batch["total_q"]
    skip_np = np.asarray(skip_out[:total_q].astype(jnp.float32))
    ref_np = np.asarray(ref_out.astype(jnp.float32))
    bad_np = np.asarray(bad_out[:total_q].astype(jnp.float32))
    np.testing.assert_allclose(skip_np, ref_np, atol=2e-2, rtol=0)
    np.testing.assert_array_equal(
        np.asarray(jax.lax.bitcast_convert_type(skip_kv, jnp.uint8)),
        np.asarray(jax.lax.bitcast_convert_type(batch["kv_cache"], jnp.uint8)),
    )
    assert np.abs(bad_np - ref_np).max() > 2e-2
    assert not np.array_equal(
        np.asarray(jax.lax.bitcast_convert_type(bad_kv, jnp.uint8)),
        np.asarray(jax.lax.bitcast_convert_type(batch["kv_cache"], jnp.uint8)),
    )


@pytest.mark.tpu_test
@pytest.mark.parametrize(
    "kv_dtype, distribution, chunk_prefill_size, sliding_window",
    [
        # BF16 MIXED where normal call uses TPV and kv_update_only stays off TPV.
        (jnp.bfloat16, (0, 0, 2), None, None),
        # FP8 KV MIXED with TPV active on normal path.
        (jnp.float8_e4m3fn, (0, 0, 2), None, None),
        # Combined DECODE + PREFILL + MIXED stages.
        (jnp.bfloat16, (1, 2, 3), 128, None),
        # Sliding window: kv_update_only writes every new token matching ref.
        (jnp.bfloat16, (0, 0, 2), None, 256),
    ],
)
def test_tpu_parity_kv_update_only_with_tpv(
    kv_dtype, distribution, chunk_prefill_size, sliding_window
):
    """Verifies kv_update_only bypasses TPV and produces exact KV cache bytes."""
    _require_tpu()
    q_lens, kv_lens = (
        ([1, 128, 256], [512, 640, 1024])
        if distribution == (1, 2, 3)
        else ([128, 256], [640, 1024])
    )
    batch = _make_batch(
        q_lens,
        kv_lens,
        num_kv_heads=2,
        num_q_heads=16,
        kv_dtype=kv_dtype,
        distribution=distribution,
        min_tokens=512,
        seed=73,
    )
    _assert_tpv_gate(batch, case=K.RpaCase.MIXED, expected=True, kv_update_only=False)
    _assert_tpv_gate(batch, case=K.RpaCase.MIXED, expected=False, kv_update_only=True)

    sm_scale = batch["q"].shape[-1] ** -0.5
    _, kv_only = K.ragged_paged_attention(
        batch["q"].copy(),
        batch["k"].copy(),
        batch["v"].copy(),
        batch["kv_cache"].copy(),
        batch["kv_lens"],
        batch["page_indices"],
        batch["cu_q_lens"],
        batch["distribution"],
        sm_scale=sm_scale,
        sliding_window=sliding_window,
        chunk_prefill_size=chunk_prefill_size,
        kv_update_only=True,
        use_transposed_pv=True,
    )
    if sliding_window is None:
        _, kv_normal = K.ragged_paged_attention(
            batch["q"].copy(),
            batch["k"].copy(),
            batch["v"].copy(),
            batch["kv_cache"].copy(),
            batch["kv_lens"],
            batch["page_indices"],
            batch["cu_q_lens"],
            batch["distribution"],
            sm_scale=sm_scale,
            chunk_prefill_size=chunk_prefill_size,
            kv_update_only=False,
            use_transposed_pv=True,
        )
        want = kv_normal
    else:
        _, want = K.ref_ragged_paged_attention(
            batch["q"],
            batch["k"],
            batch["v"],
            batch["kv_cache"],
            batch["kv_lens"],
            batch["page_indices"],
            batch["cu_q_lens"],
            batch["distribution"],
            sm_scale=sm_scale,
            sliding_window=sliding_window,
            kv_update_only=True,
        )
    np.testing.assert_array_equal(
        np.asarray(jax.lax.bitcast_convert_type(kv_only, jnp.uint8)),
        np.asarray(jax.lax.bitcast_convert_type(want, jnp.uint8)),
    )


@pytest.mark.tpu_test
def test_tpu_parity_sliding_window_even_odd_queries():
    """Regression test for even/odd query parity under sliding_window + soft_cap."""
    _require_tpu()
    batch = _make_batch(
        [128, 256],
        [640, 1024],
        num_kv_heads=2,
        num_q_heads=16,
        min_tokens=512,
        seed=7,
    )
    _assert_tpv_gate(batch, case=K.RpaCase.MIXED, expected=True)
    actual, expected = _assert_parity(
        batch,
        tol=1.5e-2,
        rel_l2_tol=1.5e-2,
        sliding_window=256,
        soft_cap=30.0,
    )
    for parity_idx in (0, 1):
        a_slice = actual[parity_idx::2]
        e_slice = expected[parity_idx::2]
        rel_l2 = float(np.linalg.norm(a_slice - e_slice)) / max(
            float(np.linalg.norm(e_slice)), 1e-12
        )
        assert rel_l2 <= 1.5e-2, f"parity={parity_idx} rel_l2={rel_l2:.6f}"


@pytest.mark.tpu_test
@pytest.mark.parametrize("sliding_window", [None, 256])
def test_tpu_parity_large_context_int32_mask(sliding_window):
    """Covers actual kv_len > int16.max (32800) so int16 mask indices overflow."""
    _require_tpu()
    batch = _make_batch(
        [64],
        [32800],
        num_kv_heads=2,
        num_q_heads=16,
        page_size=128,
        min_pages_per_seq=260,  # 260 * 128 = 33280 > int16.max (32767)
        min_tokens=512,
        seed=79,
    )
    _assert_tpv_gate(batch, case=K.RpaCase.MIXED, expected=True)
    _assert_parity(batch, sliding_window=sliding_window)


@pytest.mark.tpu_test
@pytest.mark.parametrize("num_kv_heads", [1, 2, 3, 4])
def test_tpu_parity_kv_head_counts(num_kv_heads):
    """Covers H_kv=1, H_kv=2, odd H_kv=3, and multi-pair H_kv=4."""
    _require_tpu()
    batch = _make_batch(
        [128, 256],
        [512, 1024],
        num_kv_heads=num_kv_heads,
        num_q_heads=num_kv_heads * 8,
        min_tokens=512,
    )
    _assert_tpv_gate(batch, case=K.RpaCase.MIXED, expected=True)
    _assert_parity(batch)


@pytest.mark.tpu_test
def test_tpu_parity_float32():
    """Covers FP32 path (q_packing=1, exact 1/l normalization in epilogue)."""
    _require_tpu()
    batch = _make_batch(
        [128, 256],
        [512, 1024],
        num_kv_heads=2,
        num_q_heads=16,
        q_dtype=jnp.float32,
        kv_dtype=jnp.float32,
        min_tokens=512,
    )
    _assert_tpv_gate(batch, case=K.RpaCase.MIXED, expected=True, out_dtype=jnp.float32)
    _assert_parity(batch, tol=1e-3, rel_l2_tol=5e-3, out_dtype=jnp.float32)


@pytest.mark.tpu_test
def test_tpu_parity_fp8_kv():
    """Verifies FP8 KV transposed PV parity vs both ref and non-transposed B0."""
    _require_tpu()
    batch = _make_batch(
        [128, 256],
        [512, 1024],
        num_kv_heads=2,
        num_q_heads=16,
        q_dtype=jnp.bfloat16,
        kv_dtype=jnp.float8_e4m3fn,
        min_tokens=512,
    )
    _assert_tpv_gate(batch, case=K.RpaCase.MIXED, expected=True)
    tpv_out, _ = _assert_parity(batch, tol=6e-2, rel_l2_tol=None)
    # Compare directly against non-transposed B0 (same BF16 P precision).
    sm_scale = batch["q"].shape[-1] ** -0.5
    b0_out, b0_kv = K.ragged_paged_attention(
        batch["q"].copy(),
        batch["k"].copy(),
        batch["v"].copy(),
        batch["kv_cache"].copy(),
        batch["kv_lens"],
        batch["page_indices"],
        batch["cu_q_lens"],
        batch["distribution"],
        sm_scale=sm_scale,
        use_transposed_pv=False,
    )
    b0_np = np.asarray(b0_out[: batch["total_q"]].astype(jnp.float32))
    rel_l2 = float(np.linalg.norm(tpv_out - b0_np)) / max(
        float(np.linalg.norm(b0_np)), 1e-12
    )
    assert rel_l2 <= 1e-2, f"FP8 KV TPV vs B0 rel_l2={rel_l2:.6f} > 1e-2"
    tpv_out2, tpv_kv = K.ragged_paged_attention(
        batch["q"].copy(),
        batch["k"].copy(),
        batch["v"].copy(),
        batch["kv_cache"].copy(),
        batch["kv_lens"],
        batch["page_indices"],
        batch["cu_q_lens"],
        batch["distribution"],
        sm_scale=sm_scale,
        use_transposed_pv=True,
    )
    del tpv_out2
    np.testing.assert_array_equal(
        np.asarray(tpv_kv.astype(jnp.float32)),
        np.asarray(b0_kv.astype(jnp.float32)),
    )


@pytest.mark.tpu_test
@pytest.mark.parametrize(
    "scale_kwargs",
    [
        {"k_scale": 0.75, "v_scale": 1.25},
        {"q_scale": 0.5, "k_scale": 0.75, "v_scale": 1.25},
        {"q_scale": 0.5, "k_scale": 0.75, "v_scale": 1.25, "soft_cap": 30.0},
    ],
)
def test_tpu_parity_fp8_kv_scales(scale_kwargs):
    """Covers FP8 KV with unrolled interior chunks, k/v/q scales, and B0 parity."""
    _require_tpu()
    batch = _make_batch(
        [256],
        [2560],
        num_kv_heads=2,
        num_q_heads=16,
        q_dtype=jnp.bfloat16,
        kv_dtype=jnp.float8_e4m3fn,
        min_tokens=512,
        seed=53,
    )
    _assert_tpv_gate(batch, case=K.RpaCase.MIXED, expected=True)
    sm_scale = batch["q"].shape[-1] ** -0.5
    tpv_out, tpv_kv = K.ragged_paged_attention(
        batch["q"].copy(),
        batch["k"].copy(),
        batch["v"].copy(),
        batch["kv_cache"].copy(),
        batch["kv_lens"],
        batch["page_indices"],
        batch["cu_q_lens"],
        batch["distribution"],
        sm_scale=sm_scale,
        use_transposed_pv=True,
        **scale_kwargs,
    )
    b0_out, b0_kv = K.ragged_paged_attention(
        batch["q"].copy(),
        batch["k"].copy(),
        batch["v"].copy(),
        batch["kv_cache"].copy(),
        batch["kv_lens"],
        batch["page_indices"],
        batch["cu_q_lens"],
        batch["distribution"],
        sm_scale=sm_scale,
        use_transposed_pv=False,
        **scale_kwargs,
    )
    actual = np.asarray(tpv_out[: batch["total_q"]].astype(jnp.float32))
    expected = np.asarray(b0_out[: batch["total_q"]].astype(jnp.float32))
    assert np.all(np.isfinite(actual))
    rel_l2 = float(np.linalg.norm(actual - expected)) / max(
        float(np.linalg.norm(expected)), 1e-12
    )
    assert rel_l2 <= 1.5e-2, f"FP8 KV scaled TPV vs B0 rel_l2={rel_l2:.6f}"
    np.testing.assert_array_equal(
        np.asarray(tpv_kv.astype(jnp.float32)),
        np.asarray(b0_kv.astype(jnp.float32)),
    )


@pytest.mark.tpu_test
@pytest.mark.parametrize(
    "head_dim, kv_dtype, num_kv_heads, gqa_ratio, extra_kwargs",
    [
        # Full D=256 BF16 with unrolled interior chunks + boundary masked tail.
        (256, jnp.bfloat16, 2, 8, {}),
        # D=256 BF16 multi-head-pair (H_kv=4, G=4) + epilogue VREG chunking.
        (256, jnp.bfloat16, 4, 4, {}),
        # D=256 BF16 single KV head (H_kv=1, G=8) + soft_cap (picks unroll 4
        # on v7+ since bkv_sz=2048 < 8 * 512, with q_tiles_per_wave=2).
        (256, jnp.bfloat16, 1, 8, {"soft_cap": 30.0}),
        # Padded actual_head_dim=192 -> head_dim=256 BF16.
        (192, jnp.bfloat16, 2, 8, {}),
        # D=256 FP8 KV cache + k/v scales.
        (256, jnp.float8_e4m3fn, 2, 8, {"k_scale": 0.75, "v_scale": 1.25}),
    ],
)
def test_tpu_parity_head_dim_256(
    head_dim, kv_dtype, num_kv_heads, gqa_ratio, extra_kwargs
):
    """Covers head_dim=256 (and padded 192->256) in BF16 and FP8 KV."""
    _require_tpu()
    batch = _make_batch(
        [128, 256],
        [640, 2560],
        num_kv_heads=num_kv_heads,
        num_q_heads=num_kv_heads * gqa_ratio,
        head_dim=head_dim,
        min_tokens=512,
        kv_dtype=kv_dtype,
        seed=59,
    )
    _assert_tpv_gate(batch, case=K.RpaCase.MIXED, expected=True)
    if kv_dtype == jnp.float8_e4m3fn:
        tpv_out, _ = _assert_parity(batch, tol=6e-2, rel_l2_tol=None, **extra_kwargs)
        sm_scale = batch["q"].shape[-1] ** -0.5
        b0_out, _ = K.ragged_paged_attention(
            batch["q"].copy(),
            batch["k"].copy(),
            batch["v"].copy(),
            batch["kv_cache"].copy(),
            batch["kv_lens"],
            batch["page_indices"],
            batch["cu_q_lens"],
            batch["distribution"],
            sm_scale=sm_scale,
            use_transposed_pv=False,
            **extra_kwargs,
        )
        b0_np = np.asarray(b0_out[: batch["total_q"]].astype(jnp.float32))
        rel_l2 = float(np.linalg.norm(tpv_out - b0_np)) / max(
            float(np.linalg.norm(b0_np)), 1e-12
        )
        assert rel_l2 <= 1.5e-2, f"D=256 FP8 KV vs B0 rel_l2={rel_l2:.6f}"
    else:
        _assert_parity(batch, **extra_kwargs)


@pytest.mark.tpu_test
def test_tpu_parity_sliding_window_unmasked_and_masked():
    """Covers both _sw_unmasked (all_unmasked=True) and _sw_masked blocks."""
    _require_tpu()
    # Seq 0 (kv=2560, q=128): bkv_idx=0 (k=0..2047) satisfies all_unmasked=True
    # under sliding_window=3072 on both v6e (bkv_sz=1024) and v7 (bkv_sz=2048),
    # while bkv_idx=1 hits the causal boundary. Seq 1 (kv=3584, q=128) exercises
    # active left-edge sliding-window masking in bkv_idx=0.
    batch = _make_batch(
        [128, 128],
        [2560, 3584],
        num_kv_heads=2,
        num_q_heads=16,
        min_tokens=512,
        seed=11,
    )
    _assert_tpv_gate(batch, case=K.RpaCase.MIXED, expected=True)
    _assert_parity(batch, sliding_window=3072)


@pytest.mark.tpu_test
@pytest.mark.parametrize("gqa_ratio", [8, 6])
def test_tpu_parity_v7_bq_boost(gqa_ratio):
    """Covers TPU v7 default bq_sz=512 boost on G=8 and non-pow2 G=6 (N=1536)."""
    _require_tpu()
    batch = _make_batch(
        [512, 640],
        [2048, 2560],
        num_kv_heads=2,
        num_q_heads=2 * gqa_ratio,
        min_tokens=2048,
        seed=13,
    )
    if K.get_tpu_version() == 7:
        bs = K.get_default_block_sizes(
            jnp.bfloat16,
            jnp.bfloat16,
            2 * gqa_ratio,
            2,
            128,
            128,
            2048,
            2,
            20,
            case=K.RpaCase.MIXED,
            use_transposed_pv=True,
        )
        assert (bs["bq_sz"], bs["bq_csz"]) == (512, 256)
    expected_tpv = not (gqa_ratio == 6 and K.get_tpu_version() == 6)
    scopes = _assert_tpv_gate(batch, case=K.RpaCase.MIXED, expected=expected_tpv)
    if K.get_tpu_version() == 7:
        assert all("-bq_512_256-" in name for name in scopes)
    _assert_parity(batch)


@pytest.mark.tpu_test
def test_tpu_parity_skip_kv_mask():
    """Covers skip_kv_mask=True with use_causal_mask=False and aligned kv_lens."""
    _require_tpu()
    batch = _make_batch(
        [128, 256],
        [512, 2048],
        num_kv_heads=2,
        num_q_heads=16,
        min_tokens=512,
        seed=17,
    )
    _assert_tpv_gate(batch, case=K.RpaCase.MIXED, expected=True)
    _assert_parity(batch, use_causal_mask=False, skip_kv_mask=True)


@pytest.mark.tpu_test
def test_tpu_parity_quad_with_remainder():
    """Covers _group_loop (1 unroll-4 group) + _single_loop (1) + masked tail."""
    _require_tpu()
    block_sizes = (128, 3072, 64, 512)
    batch = _make_batch(
        [128],
        [3072],
        num_kv_heads=2,
        num_q_heads=16,
        min_tokens=256,
        seed=19,
    )
    _assert_tpv_gate(
        batch, case=K.RpaCase.MIXED, expected=True, block_sizes=block_sizes
    )
    _assert_parity(batch, m_block_sizes=block_sizes)


@pytest.mark.tpu_test
def test_tpu_parity_single_wave_interleaved_heads():
    """Covers actual_bq_sz == sub_bq_csz with kv_heads_per_wave=2."""
    _require_tpu()
    batch = _make_batch(
        [16],
        [1024],
        num_kv_heads=2,
        num_q_heads=32,
        distribution=(0, 1, 1),
        min_tokens=512,
        seed=23,
    )
    _assert_tpv_gate(batch, case=K.RpaCase.PREFILL, expected=True, static_q_len=16)
    _assert_parity(batch, chunk_prefill_size=16)


@pytest.mark.tpu_test
@pytest.mark.parametrize(
    "block_sizes, q_len, kv_len, num_kv_heads",
    [
        # waves=4: 1 unroll-8 group on v7+, 2 unroll-4 groups on v6e.
        ((128, 4096, 64, 512), 256, 4608, 2),
        # waves=16: 2 unroll-4 _group_loop iterations on both v6e and v7+.
        ((512, 4096, 256, 512), 512, 4608, 2),
        # H_kv=1 (q_tiles_per_wave=2 on v7+): unroll-8 group plus 2-chunk pair
        # and 1-chunk odd remainder on v7+; 2 unroll-4 groups + singles on v6e.
        ((512, 4096, 256, 512), 512, 6144, 1),
    ],
)
def test_tpu_parity_bkv4096_unroll_groups(block_sizes, q_len, kv_len, num_kv_heads):
    """Covers bkv_sz=4096 unroll-8, multi-iteration unroll-4, and remainders."""
    _require_tpu()
    batch = _make_batch(
        [q_len],
        [kv_len],
        num_kv_heads=num_kv_heads,
        num_q_heads=num_kv_heads * 8,
        min_tokens=q_len,
        seed=29,
    )
    _assert_tpv_gate(
        batch, case=K.RpaCase.MIXED, expected=True, block_sizes=block_sizes
    )
    _assert_parity(batch, m_block_sizes=block_sizes)


@pytest.mark.tpu_test
def test_tpu_parity_deferred_rescale_scales_and_float32():
    """Covers deferred rescale with q/k/v scales and float32 accumulator."""
    _require_tpu()
    batch_bf16 = _make_batch(
        [256],
        [2560],
        num_kv_heads=2,
        num_q_heads=16,
        min_tokens=256,
        seed=31,
    )
    _assert_tpv_gate(batch_bf16, case=K.RpaCase.MIXED, expected=True)
    _assert_parity(batch_bf16, q_scale=0.5, k_scale=0.75, v_scale=1.25)

    batch_f32 = _make_batch(
        [256],
        [2560],
        num_kv_heads=2,
        num_q_heads=16,
        q_dtype=jnp.float32,
        kv_dtype=jnp.float32,
        min_tokens=256,
        seed=37,
    )
    _assert_tpv_gate(
        batch_f32, case=K.RpaCase.MIXED, expected=True, out_dtype=jnp.float32
    )
    _assert_parity(batch_f32, tol=1e-3, rel_l2_tol=5e-3, out_dtype=jnp.float32)


@pytest.mark.tpu_test
def test_tpu_parity_staggered_deferred_multi_head_and_single_q_wave():
    """Covers phase-staggered deferred rescale across head pairs, odd H_kv, Q=1."""
    _require_tpu()
    # H_kv=4 crosses both head-pair and chunk-pair boundaries in _group_loop
    # (n_bq = 256 * 4 = 1024 satisfies the TPU v7+ small-block gate).
    block_sizes_h4 = (256, 2048, 128, 512)
    batch_h4 = _make_batch(
        [256],
        [2560],
        num_kv_heads=4,
        num_q_heads=16,
        min_tokens=256,
        seed=41,
    )
    _assert_tpv_gate(
        batch_h4,
        case=K.RpaCase.MIXED,
        expected=True,
        block_sizes=block_sizes_h4,
    )
    _assert_parity(batch_h4, m_block_sizes=block_sizes_h4)

    # Single query wave per chunk (actual_bq_sz == sub_bq_csz == 16 via
    # chunk_prefill_size=16) with n_bq = 64 * 16 = 1024 in deferred _group_loop.
    block_sizes_q1 = (64, 2048, 32, 512)
    batch_q1 = _make_batch(
        [16],
        [2560],
        num_kv_heads=2,
        num_q_heads=32,
        distribution=(0, 1, 1),
        min_tokens=256,
        seed=43,
    )
    _assert_tpv_gate(
        batch_q1,
        case=K.RpaCase.PREFILL,
        expected=True,
        block_sizes=block_sizes_q1,
        static_q_len=16,
    )
    _assert_parity(batch_q1, chunk_prefill_size=16, p_block_sizes=block_sizes_q1)

    # Odd H_kv=3 exercises clean non-staggered fallback inside deferred rescale.
    block_sizes_h3 = (128, 2048, 64, 512)
    batch_h3 = _make_batch(
        [256],
        [2560],
        num_kv_heads=3,
        num_q_heads=24,
        min_tokens=256,
        seed=47,
    )
    _assert_tpv_gate(
        batch_h3,
        case=K.RpaCase.MIXED,
        expected=True,
        block_sizes=block_sizes_h3,
    )
    _assert_parity(batch_h3, m_block_sizes=block_sizes_h3)


@pytest.mark.tpu_test
def test_tpu_parity_hkv1_staggered_edges():
    """Covers H_kv=1 staggered deferred even Q-tile pair and odd Q-tile fallback."""
    _require_tpu()
    # Minimal even Q-tile pair (num_q_tiles=2 via chunk_prefill_size=64,
    # n_bq = 128 * 8 = 1024, q_tiles_per_wave=2 on v7+) in deferred _group_loop.
    block_sizes_q2 = (128, 2048, 64, 512)
    batch_q2 = _make_batch(
        [64],
        [2560],
        num_kv_heads=1,
        num_q_heads=8,
        distribution=(0, 1, 1),
        min_tokens=256,
        seed=59,
    )
    _assert_tpv_gate(
        batch_q2,
        case=K.RpaCase.PREFILL,
        expected=True,
        block_sizes=block_sizes_q2,
        static_q_len=64,
    )
    _assert_parity(batch_q2, chunk_prefill_size=64, p_block_sizes=block_sizes_q2)

    # Odd Q-tile count (num_q_tiles=3 via chunk_prefill_size=96,
    # n_bq = 128 * 8 = 1024) exercises clean non-staggered fallback.
    block_sizes_q3 = (128, 2048, 32, 512)
    batch_q3 = _make_batch(
        [96],
        [2560],
        num_kv_heads=1,
        num_q_heads=8,
        distribution=(0, 1, 1),
        min_tokens=256,
        seed=61,
    )
    _assert_tpv_gate(
        batch_q3,
        case=K.RpaCase.PREFILL,
        expected=True,
        block_sizes=block_sizes_q3,
        static_q_len=96,
    )
    _assert_parity(batch_q3, chunk_prefill_size=96, p_block_sizes=block_sizes_q3)


@pytest.mark.tpu_test
@pytest.mark.parametrize("q_len", [64, 128])
def test_tpu_parity_small_query_block_v7_gate(q_len):
    """Covers tight small-query blocks: TPV on v6e, non-TPV fallback on v7+."""
    _require_tpu()
    batch = _make_batch(
        [q_len],
        [512],
        num_kv_heads=2,
        num_q_heads=16,
        min_tokens=q_len,
        seed=67,
    )
    _assert_tpv_gate(batch, case=K.RpaCase.MIXED, expected=K.get_tpu_version() == 6)
    _assert_parity(batch)


@pytest.mark.tpu_test
def test_tpu_parity_bundled_tpv():
    """Verifies ragged_paged_attention_bundled with TPV active."""
    _require_tpu()
    batch = _make_batch(
        [128, 256],
        [640, 1024],
        num_kv_heads=2,
        num_q_heads=16,
        min_tokens=512,
        seed=83,
    )
    _assert_tpv_gate(batch, case=K.RpaCase.MIXED, expected=True)
    sm_scale = batch["q"].shape[-1] ** -0.5
    other_layer_cache = jnp.full_like(batch["kv_cache"], 0.25)
    # Bundle layout: [num_pages, num_layers, page_size, K2/p, p, H].
    bundle = jnp.stack([other_layer_cache, batch["kv_cache"]], axis=1)
    bundled_text = K.ragged_paged_attention_bundled.lower(
        batch["q"],
        batch["k"],
        batch["v"],
        bundle,
        jnp.int32(1),
        batch["kv_lens"],
        batch["page_indices"],
        batch["cu_q_lens"],
        batch["distribution"],
        sm_scale=sm_scale,
        use_transposed_pv=True,
    ).as_text()
    bundled_scopes = _lower_rpa_scopes(bundled_text, K.RpaCase.MIXED)
    want_tpv = K.get_tpu_version() >= 6
    assert bundled_scopes and all(t is want_tpv for _, t in bundled_scopes)
    out, new_bundle = K.ragged_paged_attention_bundled(
        batch["q"].copy(),
        batch["k"].copy(),
        batch["v"].copy(),
        bundle.copy(),
        jnp.int32(1),
        batch["kv_lens"],
        batch["page_indices"],
        batch["cu_q_lens"],
        batch["distribution"],
        sm_scale=sm_scale,
        use_transposed_pv=True,
    )
    ref_out, ref_kv = K.ref_ragged_paged_attention(
        batch["q"],
        batch["k"],
        batch["v"],
        batch["kv_cache"],
        batch["kv_lens"],
        batch["page_indices"],
        batch["cu_q_lens"],
        batch["distribution"],
        sm_scale=sm_scale,
    )
    total_q = batch["total_q"]
    actual = np.asarray(out[:total_q].astype(jnp.float32))
    expected = np.asarray(ref_out.astype(jnp.float32))
    np.testing.assert_allclose(actual, expected, atol=2e-2, rtol=0)
    np.testing.assert_array_equal(
        np.asarray(new_bundle[:, 1].astype(jnp.float32)),
        np.asarray(ref_kv.astype(jnp.float32)),
    )
    np.testing.assert_array_equal(
        np.asarray(new_bundle[:, 0].astype(jnp.float32)),
        np.asarray(other_layer_cache.astype(jnp.float32)),
    )
