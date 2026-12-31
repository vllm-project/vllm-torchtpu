# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests and TPU SparseCore parity tests for CSA2 4-bit TurboQuant."""

from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import torch
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.attention_preprocessing.compress_rope import (
    fused_compress_rope,
)
from vllm_torchtpu.kernels.deepseek_v41.csa2.cache import (
    encode_csa2_kv,
    prepare_swa_metadata,
    publish_csa2_kv,
)
from vllm_torchtpu.kernels.deepseek_v41.csa2.csa2 import csa2
from vllm_torchtpu.kernels.deepseek_v41.csa2.pipeline import csa2_pipeline
from vllm_torchtpu.kernels.deepseek_v41.csa2.turboquant import (
    TQ4_RECORD_WORDS,
    _delta_swap,
    encode_csa2_kv_tq4,
    publish_csa2_kv_tq4,
    rotate_h512,
    unpack_mla_fp8_nibbles_u32,
)
from vllm_torchtpu.kernels.mla.paged_swa import swa_word_pages, write_swa_word_pool
from vllm_torchtpu.models.vllm.deepseek_v41.config import (
    DeepseekV41Config,
    is_kv_tq4_enabled,
    verify_and_update_config,
)
from vllm_torchtpu.models.vllm.deepseek_v41.v2.cache import (
    ROW_BYTES,
    SWA_PAGE_BYTES,
    PagedCacheRows,
    block_stride_alignment,
)


def _cos(a, b) -> float:
    af = np.asarray(a, dtype=np.float32).reshape(-1)
    bf = np.asarray(b, dtype=np.float32).reshape(-1)
    return float(np.dot(af, bf) / (np.linalg.norm(af) * np.linalg.norm(bf) + 1e-12))


def _apply_forward_rope_512(latent: jax.Array, rope_rows: jax.Array) -> jax.Array:
    """Apply forward RoPE to `latent[:, 448:512]` matching `compress_rope.py`."""
    table = rope_rows.astype(jnp.float32)
    cos = jnp.repeat(table[:, :32], 2, axis=1)
    sin = jnp.repeat(table[:, 32:], 2, axis=1) * jnp.where(
        jnp.arange(64) % 2 == 0, -1.0, 1.0
    )
    tail = latent[:, 448:512].astype(jnp.float32)
    partner = tail[:, jnp.arange(64) ^ 1]
    rotated_tail = (tail * cos + partner * sin).astype(jnp.bfloat16)
    nonzero = jnp.any(latent != 0, axis=-1, keepdims=True)
    rotated_tail = jnp.where(nonzero, rotated_tail, jnp.bfloat16(0))
    return jnp.concatenate((latent[:, :448], rotated_tail), axis=-1)


def _mock_vllm_config(
    *,
    kv_tq4: bool = True,
    cache_dtype: str = "fp8",
    kv_transfer_config=None,
    kv_offloading_size: int = 0,
):
    return SimpleNamespace(
        additional_config={"deepseek_v41": {"kv_tq4": kv_tq4}},
        engram_config=SimpleNamespace(cpu_offload=True),
        parallel_config=SimpleNamespace(
            enable_expert_parallel=True, prefill_context_parallel_size=1
        ),
        kernel_config=SimpleNamespace(moe_backend="auto"),
        model_config=SimpleNamespace(hf_config=SimpleNamespace(expert_dtype="fp4")),
        cache_config=SimpleNamespace(
            enable_prefix_caching=True,
            swa_bounded_replay=True,
            cache_dtype=cache_dtype,
            kv_offloading_size=kv_offloading_size,
        ),
        kv_transfer_config=kv_transfer_config,
    )


@pytest.fixture
def sparsecore_device():
    if jax.default_backend() != "tpu":
        pytest.skip("CSA2 TQ4 kernel tests require a TPU with SparseCore")
    if pltpu.get_tpu_info().sparse_core is None:
        pytest.skip("CSA2 TQ4 kernel tests require SparseCore")


@pytest.mark.cpu_test
def test_config_kv_tq4_validation_and_gates(monkeypatch):
    # Env var must not override typed policy.
    monkeypatch.setenv("VLLM_TPU_DSV41_TQ4", "1")
    assert DeepseekV41Config.parse({}).kv_tq4 is False
    assert DeepseekV41Config.from_legacy_env().kv_tq4 is False
    assert is_kv_tq4_enabled(None) is False
    assert is_kv_tq4_enabled(_mock_vllm_config(kv_tq4=False)) is False
    assert is_kv_tq4_enabled(_mock_vllm_config(kv_tq4=True)) is True

    with pytest.raises(TypeError, match="kv_tq4"):
        DeepseekV41Config.parse({"kv_tq4": "yes"})

    # Valid fp8 config passes.
    cfg = _mock_vllm_config(kv_tq4=True, cache_dtype="fp8_e4m3")
    verify_and_update_config(cfg)
    assert cfg.additional_config["deepseek_v41"]["kv_tq4"] is True

    # Non-fp8 cache_dtype fails.
    with pytest.raises(ValueError, match="fp8"):
        verify_and_update_config(_mock_vllm_config(kv_tq4=True, cache_dtype="auto"))

    # kv_transfer_config fails.
    with pytest.raises(ValueError, match="kv_transfer_config"):
        verify_and_update_config(
            _mock_vllm_config(kv_tq4=True, kv_transfer_config=object())
        )

    # KV offloading fails.
    with pytest.raises(ValueError, match="offloading"):
        verify_and_update_config(
            _mock_vllm_config(kv_tq4=True, kv_offloading_size=1024)
        )


@pytest.mark.cpu_test
@pytest.mark.parametrize("block_size", [64, 128, 256])
def test_block_stride_alignment_tq4(block_size):
    fp8_cfg = _mock_vllm_config(kv_tq4=False)
    tq4_cfg = _mock_vllm_config(kv_tq4=True)
    assert block_stride_alignment(block_size, fp8_cfg) == np.lcm(
        SWA_PAGE_BYTES, block_size * ROW_BYTES
    )
    assert block_stride_alignment(block_size, tq4_cfg) == np.lcm(
        SWA_PAGE_BYTES, block_size * (ROW_BYTES // 2)
    )


@pytest.mark.cpu_test
def test_tq4_swar_pack_unpack_roundtrip():
    rng = np.random.default_rng(7)
    n = 16
    base = rng.standard_normal((n, 512)).astype(np.float32) * 0.5
    base[:, rng.choice(512, size=16, replace=False)] *= 6.0
    base[-1] = 0.0  # zero row edge case
    latents = jnp.asarray(base, dtype=jnp.bfloat16)

    words, scales = encode_csa2_kv_tq4(latents)
    assert words.shape == (n, TQ4_RECORD_WORDS)
    assert words.dtype == jnp.int32
    assert scales.shape == (n,)
    assert float(scales[-1]) == 0.0

    # Simulate SparseCore pair-packing `_delta_swap(16, 0xFFFF)` on pairs of rows.
    words_u32 = jax.lax.bitcast_convert_type(words, jnp.uint32)
    packed_rows = []
    for pair in range(n // 2):
        x_sw, y_sw = _delta_swap(
            words_u32[2 * pair], words_u32[2 * pair + 1], 16, jnp.uint32(0x0000FFFF)
        )
        packed_rows.append(jnp.concatenate([x_sw, y_sw], axis=0))
    packed = jnp.stack(packed_rows, axis=0)  # uint32 [n // 2, 128]

    # Simulate csa2.py `main_unpack`: SWAR unpack + TPU sublane bitcast to fp8
    # (pltpu.bitcast unpacks the 4 bytes of each u32 along the row axis, then
    # reshapes (4*R, 128) -> (2*R, 256)).
    fp8_lo, fp8_hi = unpack_mla_fp8_nibbles_u32(packed)
    lo_f32 = (
        jax.lax.bitcast_convert_type(fp8_lo, jnp.float8_e4m3fn)
        .transpose(0, 2, 1)
        .reshape(n, 256)
        .astype(jnp.float32)
    )
    hi_f32 = (
        jax.lax.bitcast_convert_type(fp8_hi, jnp.float8_e4m3fn)
        .transpose(0, 2, 1)
        .reshape(n, 256)
        .astype(jnp.float32)
    )
    decoded_h512 = jnp.concatenate([lo_f32, hi_f32], axis=-1) * scales[:, None]
    expected_h512 = rotate_h512(latents).astype(jnp.float32)

    assert _cos(decoded_h512[:-1], expected_h512[:-1]) > 0.985
    assert float(jnp.max(jnp.abs(decoded_h512[-1]))) == 0.0


@pytest.mark.cpu_test
def test_csa2_tq4_rejects_missing_main_kv():
    q = jnp.zeros((4, 8, 512), jnp.bfloat16)
    swa = jnp.zeros((2, 64, 512), jnp.bfloat16)
    starts = jnp.array([0, 4], jnp.int32)
    positions = jnp.arange(4, dtype=jnp.int32)
    sink = jnp.zeros((8,), jnp.float32)
    rope = jnp.zeros((4, 2, 128), jnp.float32)
    swa_meta = jnp.zeros((1, 4), jnp.int32)
    with pytest.raises(ValueError, match="CSA2 TQ4 requires main_kv"):
        csa2(
            q,
            None,
            None,
            swa,
            starts,
            positions,
            sink,
            rope,
            swa_metadata=swa_meta,
            tq4=True,
        )


@pytest.mark.cpu_test
def test_paged_cache_rows_cpu_tq4_write():
    # 2-bank TQ4 main cache: 8 rows/bank = 16 records/bank = 32 total records.
    raw_lo = torch.zeros((8, 128), dtype=torch.int32)
    raw_hi = torch.zeros((8, 128), dtype=torch.int32)
    scale_lo = torch.zeros((16,), dtype=torch.float32)
    scale_hi = torch.zeros((16,), dtype=torch.float32)
    layout = ((8, 4, 256), torch.uint8, 4 * 256, 0)
    cache = PagedCacheRows((raw_lo, raw_hi), layout, scale=(scale_lo, scale_hi))
    assert cache.is_tq4

    rng = np.random.default_rng(11)
    vals = torch.from_numpy(rng.standard_normal((4, 512)).astype(np.float32)).to(
        torch.bfloat16
    )
    slots = torch.tensor([1, 15, 16, 23], dtype=torch.int32)
    cache.write(slots, vals)

    ref_words, ref_scales = encode_csa2_kv_tq4(
        jnp.asarray(vals.float().numpy(), jnp.bfloat16)
    )
    ref_words_t = torch.from_numpy(np.array(ref_words))
    ref_scales_t = torch.from_numpy(np.array(ref_scales))
    assert torch.equal(raw_lo.view(-1, 64)[1], ref_words_t[0])
    assert torch.equal(raw_lo.view(-1, 64)[15], ref_words_t[1])
    assert torch.equal(raw_hi.view(-1, 64)[0], ref_words_t[2])
    assert torch.equal(raw_hi.view(-1, 64)[7], ref_words_t[3])
    assert torch.allclose(scale_lo[1], ref_scales_t[0])
    assert torch.allclose(scale_hi[0], ref_scales_t[2])

    # CPU SWA cache with swa_tq4=True rotates by H_512 before writing.
    swa_raw = torch.zeros((16, 128), dtype=torch.int32)
    swa_layout = ((2, 4, 512), torch.bfloat16, 4 * 1024, 0)
    swa_cache = PagedCacheRows(swa_raw, swa_layout, swa_words=True, swa_tq4=True)
    swa_slots = torch.tensor([4, 5], dtype=torch.int32)
    swa_cache.write(swa_slots, vals[:2])
    read_back = swa_cache[(torch.tensor([1, 1]), torch.tensor([0, 1]))]
    expected_rot = np.array(
        rotate_h512(jnp.asarray(vals[:2].float().numpy(), jnp.bfloat16)).astype(
            jnp.float32
        )
    )
    assert _cos(read_back.float().numpy(), expected_rot) > 0.9999


@pytest.mark.parametrize("num_banks", [1, 2])
@pytest.mark.parametrize("deep_gather", [False, True])
@pytest.mark.parametrize("non_causal", [False, True])
@pytest.mark.parametrize("has_invalid_selected", [False, True])
def test_csa2_tq4_pipeline_parity(
    sparsecore_device, num_banks, deep_gather, non_causal, has_invalid_selected
):
    from vllm_torchtpu.models.vllm.deepseek_v41.v2.csa2_adapter import _inverse_rope

    rng = np.random.default_rng(42)
    tokens, heads, batch = 48, 64, 8
    n_main = 4096
    n_swa_pages = 64
    page_size = 64

    base = rng.standard_normal((n_main, 512)).astype(np.float32) * 0.5
    base[:, rng.choice(512, size=16, replace=False)] *= 6.0
    main_latents = jnp.asarray(base, dtype=jnp.bfloat16)
    swa_latents = jnp.asarray(
        rng.standard_normal((tokens, 512)).astype(np.float32) * 0.5,
        dtype=jnp.bfloat16,
    )
    q = jnp.asarray(
        rng.standard_normal((tokens, heads, 512)).astype(np.float32) * 0.3,
        dtype=jnp.bfloat16,
    )
    sink = jnp.asarray(
        rng.standard_normal((heads,)).astype(np.float32) * 0.1, dtype=jnp.float32
    )
    angles = rng.uniform(-np.pi, np.pi, size=(tokens, 32)).astype(np.float32)
    rope_rows = jnp.asarray(
        np.concatenate([np.cos(angles), np.sin(angles)], axis=1), dtype=jnp.float32
    )

    starts = jnp.arange(0, tokens + 1, tokens // batch, dtype=jnp.int32)
    positions = jnp.tile(
        jnp.arange(1000, 1000 + tokens // batch, dtype=jnp.int32), batch
    )
    minimum = jnp.zeros((batch,), dtype=jnp.int32)
    block_table = jnp.maximum(
        jnp.arange(batch * 20, dtype=jnp.int32).reshape(batch, 20) % n_swa_pages, 1
    )
    swa_meta, swa_bounds, swa_write_recs = prepare_swa_metadata(
        block_table,
        starts,
        positions,
        minimum,
        page_size=page_size,
        page_stride=page_size,
        row_offset=0,
        non_causal=non_causal,
    )

    fp8_rows_per_bank = n_main // num_banks
    fp8_words_pool = (
        tuple(jnp.zeros((fp8_rows_per_bank, 128), jnp.int32) for _ in range(num_banks))
        if num_banks == 2
        else jnp.zeros((fp8_rows_per_bank, 128), jnp.int32)
    )
    fp8_scales_pool = (
        tuple(jnp.zeros((fp8_rows_per_bank,), jnp.float32) for _ in range(num_banks))
        if num_banks == 2
        else jnp.zeros((fp8_rows_per_bank,), jnp.float32)
    )
    tq4_rows_per_bank = (n_main // 2) // num_banks
    tq4_words_pool = (
        tuple(jnp.zeros((tq4_rows_per_bank, 128), jnp.int32) for _ in range(num_banks))
        if num_banks == 2
        else jnp.zeros((tq4_rows_per_bank, 128), jnp.int32)
    )
    tq4_scales_pool = (
        tuple(
            jnp.zeros((tq4_rows_per_bank * 2,), jnp.float32) for _ in range(num_banks)
        )
        if num_banks == 2
        else jnp.zeros((tq4_rows_per_bank * 2,), jnp.float32)
    )

    rec_ids = jnp.arange(n_main, dtype=jnp.int32)
    fp8_enc_w, fp8_enc_s = encode_csa2_kv(main_latents)
    fp8_words_pool, fp8_scales_pool = publish_csa2_kv(
        fp8_words_pool, fp8_scales_pool, rec_ids, fp8_enc_w, fp8_enc_s
    )
    tq4_enc_w, tq4_enc_s = encode_csa2_kv_tq4(main_latents)
    tq4_words_pool, tq4_scales_pool = publish_csa2_kv_tq4(
        tq4_words_pool, tq4_scales_pool, rec_ids, tq4_enc_w, tq4_enc_s
    )

    swa_pool_fp8 = write_swa_word_pool(
        jnp.zeros((n_swa_pages * page_size * 2, 128), jnp.int32),
        swa_write_recs,
        swa_latents,
        page_size=page_size,
        adjacent=True,
    )
    swa_pool_tq4 = write_swa_word_pool(
        jnp.zeros((n_swa_pages * page_size * 2, 128), jnp.int32),
        swa_write_recs,
        rotate_h512(swa_latents),
        page_size=page_size,
        adjacent=True,
    )

    sel = jnp.asarray(rng.integers(0, n_main, size=(tokens, 512), dtype=np.int32))
    if has_invalid_selected:
        counts = jnp.asarray(rng.integers(32, 480, size=(tokens,), dtype=np.int32))
        sel = jnp.where(jnp.arange(512)[None, :] < counts[:, None], sel, -1)
    else:
        counts = jnp.full((tokens,), 512, dtype=jnp.int32)

    bounds_arg = swa_bounds if non_causal else None
    out_fp8, _, _ = csa2_pipeline(
        q,
        fp8_words_pool,
        fp8_scales_pool,
        sel,
        swa_word_pages(swa_pool_fp8, page_size),
        starts,
        positions,
        sink,
        _inverse_rope(rope_rows),
        swa_meta,
        bounds_arg,
        counts,
        chunk_size=tokens,
        bq=6,
        scale=512**-0.5,
        compress_ratio=2,
        deep_gather=deep_gather,
        tq4=False,
    )
    out_tq4, gw_tq4, _ = csa2_pipeline(
        q,
        tq4_words_pool,
        tq4_scales_pool,
        sel,
        swa_word_pages(swa_pool_tq4, page_size),
        starts,
        positions,
        sink,
        _inverse_rope(rope_rows),
        swa_meta,
        bounds_arg,
        counts,
        chunk_size=tokens,
        bq=6,
        scale=512**-0.5,
        compress_ratio=2,
        deep_gather=deep_gather,
        tq4=True,
    )
    jax.block_until_ready((out_fp8, out_tq4))

    assert gw_tq4.shape == (tokens, 256, 128)
    cos = _cos(out_fp8, out_tq4)
    assert cos >= 0.995, f"Expected cos >= 0.995, got {cos}"


@pytest.mark.parametrize("ratio", [1, 2])
def test_fused_compress_rope_tq4_parity(sparsecore_device, ratio):
    rng = np.random.default_rng(123 + ratio)
    tokens = 48
    x_in = jnp.asarray(
        rng.standard_normal((tokens, 512)).astype(np.float32) * 0.2, jnp.bfloat16
    )
    w_in = jnp.asarray(
        rng.standard_normal((512, ratio * 512)).astype(np.float32) * 0.1, jnp.bfloat16
    )
    g_in = jnp.ones((512,), jnp.bfloat16)
    angles = rng.uniform(-np.pi, np.pi, size=(tokens, 32)).astype(np.float32)
    rope_rows = jnp.asarray(
        np.concatenate([np.cos(angles), np.sin(angles)], axis=1), jnp.float32
    )
    hp_in = jnp.ones((tokens, 1), jnp.int32)
    v_in = jnp.ones((tokens, 1), jnp.int32)

    kwargs = {}
    if ratio == 2:
        kwargs["state"] = jnp.zeros((tokens * 8, 128), jnp.int32)
        kwargs["ring_write"] = jnp.arange(tokens, dtype=jnp.int32)
        kwargs["ring_read"] = jnp.full((tokens,), -1, dtype=jnp.int32)

    lat_f, w_tq4_f, s_tq4_f, _ = fused_compress_rope(
        x_in,
        w_in,
        g_in,
        rope_rows,
        hp_in,
        v_in,
        ratio=ratio,
        eps=1e-6,
        tq4=True,
        **kwargs,
    )
    rotated_ref = _apply_forward_rope_512(lat_f, rope_rows)
    w_tq4_ref, s_tq4_ref = encode_csa2_kv_tq4(rotated_ref)
    jax.block_until_ready((w_tq4_f, s_tq4_f, w_tq4_ref, s_tq4_ref))

    assert w_tq4_f.shape == (tokens, TQ4_RECORD_WORDS)
    assert _cos(s_tq4_f.reshape(-1), s_tq4_ref) > 0.9999
    assert float(jnp.mean(w_tq4_f == w_tq4_ref)) > 0.99
