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
"""Tests for RPA v3 sliding-window default KV block-size capping."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.kernels.ragged_paged_attention.v3 import kernel as rpa_v3
from vllm_torchtpu.kernels.ragged_paged_attention.v3.kernel import (
    RpaCase,
    get_default_block_sizes,
)


def _require_tpu() -> None:
    if jax.default_backend() != "tpu":
        pytest.skip(f"Requires TPU backend, found {jax.default_backend()!r}.")


@pytest.mark.parametrize("tpu_version", [6, 7])
def test_swa_decode_and_prefill_block_sizes_exact(monkeypatch, tpu_version):
    monkeypatch.setattr(rpa_v3, "get_tpu_version", lambda: tpu_version)
    common = dict(
        q_dtype=jnp.bfloat16,
        kv_dtype=jnp.bfloat16,
        actual_num_q_heads=4,
        actual_num_kv_heads=2,
        head_dim=256,
        page_size=128,
        max_num_tokens=128,
        max_num_seqs=64,
        pages_per_seq=256,  # max_kv = 32768
    )

    dec_global = get_default_block_sizes(**common, case=RpaCase.DECODE)
    dec_swa = get_default_block_sizes(
        **common, case=RpaCase.DECODE, sliding_window=1024
    )
    assert dec_global == {"bq_sz": 1, "bkv_sz": 8192, "bq_csz": 1, "bkv_csz": 8192}
    assert dec_swa == {"bq_sz": 1, "bkv_sz": 2048, "bq_csz": 1, "bkv_csz": 1024}

    pre_global = get_default_block_sizes(**common, case=RpaCase.PREFILL)
    pre_swa = get_default_block_sizes(
        **common, case=RpaCase.PREFILL, sliding_window=1024
    )
    if tpu_version == 7:
        assert pre_global["bkv_sz"] == 2048 and pre_global["bkv_csz"] == 512
        assert pre_swa["bkv_sz"] == 1024 and pre_swa["bkv_csz"] == 512
    else:
        assert pre_global["bkv_sz"] == 1024 and pre_global["bkv_csz"] == 512
        assert pre_swa["bkv_sz"] == 1024 and pre_swa["bkv_csz"] == 512

    # Smaller windows exercise both the v6 PREFILL cap and the prefill bkv_csz cap.
    pre_sw768 = get_default_block_sizes(
        **common, case=RpaCase.PREFILL, sliding_window=768
    )
    assert pre_sw768["bkv_sz"] == 512 and pre_sw768["bkv_csz"] == 512
    pre_sw256 = get_default_block_sizes(
        **common, case=RpaCase.PREFILL, sliding_window=256
    )
    assert pre_sw256["bkv_sz"] == 256 and pre_sw256["bkv_csz"] == 256

    # MIXED is left untouched.
    mix_global = get_default_block_sizes(**common, case=RpaCase.MIXED)
    mix_swa = get_default_block_sizes(**common, case=RpaCase.MIXED, sliding_window=1024)
    assert mix_swa == mix_global


def test_ragged_paged_attention_forwards_sliding_window_to_block_sizes(monkeypatch):
    """Checks ragged_paged_attention forwards sliding_window to block sizes."""
    seen: list[tuple[RpaCase, int | None]] = []

    def _spy(*args, **kwargs):
        seen.append((kwargs["case"], kwargs.get("sliding_window")))
        return {"bq_sz": 1, "bkv_sz": 128, "bq_csz": 1, "bkv_csz": 128}

    monkeypatch.setattr(rpa_v3, "get_default_block_sizes", _spy)
    monkeypatch.setattr(rpa_v3, "get_tpu_version", lambda: 7)
    monkeypatch.setattr(rpa_v3.pltpu, "with_memory_space_constraint", lambda x, _ms: x)
    monkeypatch.setattr(
        rpa_v3.pl,
        "pallas_call",
        lambda *a, **kw: (lambda *args: (args[-3], args[-1])),
    )

    page_size, pages_per_seq = 128, 16
    cache_shape = rpa_v3.get_kv_cache_shape(
        pages_per_seq, page_size, 2, 256, jnp.bfloat16
    )
    rpa_v3.ragged_paged_attention.__wrapped__(
        jnp.zeros((1, 4, 256), jnp.bfloat16),
        jnp.zeros((1, 2, 256), jnp.bfloat16),
        jnp.zeros((1, 2, 256), jnp.bfloat16),
        jnp.zeros(cache_shape, jnp.bfloat16),
        jnp.asarray([1024], jnp.int32),
        jnp.arange(pages_per_seq, dtype=jnp.int32),
        jnp.asarray([0, 1], jnp.int32),
        jnp.asarray([1, 1, 1], jnp.int32),
        sliding_window=1024,
        chunk_prefill_size=1,
        vmem_limit_bytes=16 * 1024 * 1024,
    )
    assert seen == [
        (RpaCase.DECODE, 1024),
        (RpaCase.PREFILL, 1024),
        (RpaCase.MIXED, 1024),
    ]


def test_swa_cap_does_not_change_tpu_v5(monkeypatch):
    monkeypatch.setattr(rpa_v3, "get_tpu_version", lambda: 5)
    common = dict(
        q_dtype=jnp.bfloat16,
        kv_dtype=jnp.bfloat16,
        actual_num_q_heads=4,
        actual_num_kv_heads=2,
        head_dim=256,
        page_size=128,
        max_num_tokens=128,
        max_num_seqs=64,
        pages_per_seq=256,
    )
    for case in (RpaCase.DECODE, RpaCase.PREFILL, RpaCase.MIXED):
        for sw in (256, 768, 1024):
            assert get_default_block_sizes(
                **common, case=case, sliding_window=sw
            ) == get_default_block_sizes(**common, case=case)


@pytest.mark.parametrize("tpu_version", [6, 7])
@pytest.mark.parametrize("case", [RpaCase.DECODE, RpaCase.PREFILL, RpaCase.MIXED])
@pytest.mark.parametrize("sliding_window", [512, 768, 1024, 1025, 1100])
@pytest.mark.parametrize("page_size", [64, 128])
@pytest.mark.parametrize("max_kv", [1536, 32768])
def test_swa_block_sizes_preserve_divisibility_and_alignment(
    monkeypatch, tpu_version, case, sliding_window, page_size, max_kv
):
    monkeypatch.setattr(rpa_v3, "get_tpu_version", lambda: tpu_version)
    bs = get_default_block_sizes(
        q_dtype=jnp.bfloat16,
        kv_dtype=jnp.bfloat16,
        actual_num_q_heads=4,
        actual_num_kv_heads=2,
        head_dim=256,
        page_size=page_size,
        max_num_tokens=128,
        max_num_seqs=16,
        pages_per_seq=max_kv // page_size,
        case=case,
        sliding_window=sliding_window,
    )
    assert bs["bkv_sz"] >= page_size
    assert bs["bkv_csz"] >= page_size
    assert bs["bkv_sz"] % page_size == 0
    assert bs["bkv_csz"] % page_size == 0
    assert bs["bkv_csz"] <= bs["bkv_sz"]
    assert bs["bkv_sz"] % bs["bkv_csz"] == 0


@pytest.mark.tpu_test
@pytest.mark.parametrize("stage", ["decode", "prefill", "mixed"])
@pytest.mark.parametrize("sliding_window", [768, 1024])
def test_rpa_v3_default_swa_block_sizes_match_reference(stage, sliding_window):
    """Runs RPA v3 with default SWA block sizes against reference attention."""
    _require_tpu()

    page_size = 128
    # Unaligned kv_len (max_kv = 2048, multiple of 512 for MIXED) so the
    # sliding window crosses a bkv_csz chunk boundary for both sw=768 and 1024.
    kv_len = 1984
    pages_per_seq = -(-kv_len // page_size)
    q_len = 1 if stage == "decode" else 16
    num_q_heads, num_kv_heads, head_dim = 4, 2, 256
    dtype = jnp.bfloat16
    sm_scale = head_dim**-0.5

    rng = np.random.default_rng(0)
    q = jnp.asarray(
        rng.standard_normal((q_len, num_q_heads, head_dim), dtype=np.float32), dtype
    )
    all_k = jnp.asarray(
        rng.standard_normal((kv_len, num_kv_heads, head_dim), dtype=np.float32), dtype
    )
    all_v = jnp.asarray(
        rng.standard_normal((kv_len, num_kv_heads, head_dim), dtype=np.float32), dtype
    )
    cache_shape = rpa_v3.get_kv_cache_shape(
        pages_per_seq, page_size, num_kv_heads, head_dim, dtype
    )
    merged = rpa_v3.merge_kv(all_k[:-q_len], all_v[:-q_len])
    kv_cache = jnp.zeros(cache_shape, dtype)
    flat = kv_cache.reshape(pages_per_seq * page_size, *cache_shape[2:])
    flat = flat.at[: kv_len - q_len].set(merged)
    kv_cache = flat.reshape(cache_shape)

    k_new, v_new = all_k[-q_len:], all_v[-q_len:]
    kv_lens = jnp.asarray([kv_len], jnp.int32)
    page_indices = jnp.arange(pages_per_seq, dtype=jnp.int32)
    cu_q_lens = jnp.asarray([0, q_len], jnp.int32)
    distribution = jnp.asarray(
        {"decode": [1, 1, 1], "prefill": [0, 1, 1], "mixed": [0, 0, 1]}[stage],
        jnp.int32,
    )

    want, _ = rpa_v3.ref_ragged_paged_attention(
        q,
        k_new,
        v_new,
        kv_cache,
        kv_lens,
        page_indices,
        cu_q_lens,
        distribution,
        sm_scale=sm_scale,
        sliding_window=sliding_window,
    )
    want_f32 = np.asarray(want, np.float32)

    out, _ = rpa_v3.ragged_paged_attention(
        q,
        k_new,
        v_new,
        kv_cache,
        kv_lens,
        page_indices,
        cu_q_lens,
        distribution,
        sm_scale=sm_scale,
        sliding_window=sliding_window,
        chunk_prefill_size=q_len if stage == "prefill" else None,
    )
    got_f32 = np.asarray(out, np.float32)
    rel_err = float(np.linalg.norm(got_f32 - want_f32) / np.linalg.norm(want_f32))
    assert rel_err < 2e-2, f"stage={stage} sw={sliding_window} rel_err={rel_err:.4e}"
