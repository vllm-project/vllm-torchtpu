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
"""TurboQuant 4-bit latent cache through the GLM-5.2 sparse MLA kernel."""

import os
import subprocess
import sys

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh

from vllm_torchtpu.kernels.mla import kv_cache_utils
from vllm_torchtpu.kernels.mla.kv_cache_utils import (
    KVCacheLayout,
    KVCacheType,
    SparseMLAKVCacheSpec,
)
from vllm_torchtpu.kernels.mla.sparse import kernel as sparse_mla
from vllm_torchtpu.layers.core import attention_interface
from vllm_torchtpu.layers.core import turboquant as tq

NOPE_DIM = 512
ROPE_DIM = 64
PAGE_SIZE = 256
SM_SCALE = (NOPE_DIM + ROPE_DIM) ** -0.5


def _skip_if_not_tpu():
    if jax.devices()[0].platform != "tpu":
        pytest.skip("SparseCore gather requires a TPU")


def _cos(a, b):
    a = np.asarray(a, np.float32).reshape(-1, a.shape[-1])
    b = np.asarray(b, np.float32).reshape(-1, b.shape[-1])
    return np.sum(a * b, -1) / (np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1))


def _rel_l2(a, b):
    af, bf = np.asarray(a, np.float32), np.asarray(b, np.float32)
    return float(np.linalg.norm(af - bf) / (np.linalg.norm(bf) + 1e-12))


def _build(
    rng,
    *,
    query_tokens,
    topk,
    cache_tokens=8192,
    k_scale=1.0,
    num_heads=8,
    page_size=PAGE_SIZE,
):
    pages = cache_tokens // page_size
    tables = tq.make_mla_latent_tables()
    outliers = 1 + 3 * (rng.random(NOPE_DIM) < 0.02)
    latent = jnp.asarray(
        rng.standard_normal((cache_tokens, NOPE_DIM)) * outliers, jnp.bfloat16
    )
    k_pe = jnp.asarray(
        rng.standard_normal((cache_tokens, ROPE_DIM)) / k_scale, jnp.float32
    ).astype(jnp.float8_e4m3fn)
    nope_spec = SparseMLAKVCacheSpec.create(
        KVCacheType.NOPE,
        KVCacheLayout.SPARSECORE,
        pages,
        page_size,
        tq.MLA_TQ_NOPE_BYTES,
    )
    rope_spec = SparseMLAKVCacheSpec.create(
        KVCacheType.ROPE, KVCacheLayout.SPARSECORE, pages, page_size, ROPE_DIM + 2
    )
    page_table = jnp.asarray(rng.permutation(pages).astype(np.int32))
    codes_swapped, rope_row = attention_interface._tq_pack_sparse_mla_latent(
        latent, k_pe, tables
    )
    args = (
        jnp.zeros(nope_spec.shape, nope_spec.jax_dtype),
        jnp.zeros(rope_spec.shape, rope_spec.jax_dtype),
        codes_swapped,
        rope_row,
        jnp.array([cache_tokens], jnp.int32),
        page_table,
        jnp.array([0, cache_tokens], jnp.int32),
    )
    nope, rope = kv_cache_utils.update_sparse_mla_kv_cache(
        *args, nope_spec=nope_spec, rope_spec=rope_spec
    )
    topk_idx = np.stack(
        [
            rng.choice(cache_tokens, size=topk, replace=False)
            for _ in range(query_tokens)
        ]
    ).astype(np.int32)
    q = jnp.asarray(
        rng.normal(size=(query_tokens, num_heads, NOPE_DIM + ROPE_DIM)), jnp.bfloat16
    )
    return dict(
        tables=tables,
        latent=latent,
        k_pe=k_pe,
        rope_row=rope_row,
        nope_spec=nope_spec,
        rope_spec=rope_spec,
        nope=nope,
        rope=rope,
        scatter_args=args,
        page_table=page_table,
        topk=jnp.asarray(topk_idx),
        q=q,
        cu_q_lens=jnp.array([0, query_tokens], jnp.int32),
        distribution=jnp.array([0, 1, 1], jnp.int32),
    )


def _reference(p, latent_rows, k_scale, kv_len=None):
    k = jnp.concatenate(
        [latent_rows.astype(jnp.float32), p["k_pe"].astype(jnp.float32) * k_scale], -1
    )[p["topk"]]
    s = jnp.einsum("thd,tkd->thk", p["q"].astype(jnp.float32), k) * SM_SCALE
    if kv_len is not None:
        s = jnp.where(jnp.arange(s.shape[-1]) < kv_len, s, -jnp.inf)
    return jnp.einsum("thk,tkd->thd", jax.nn.softmax(s, -1), k)[..., :NOPE_DIM]


@pytest.mark.parametrize(
    "module",
    [
        "vllm_torchtpu.kernels.mla.sparse.kernel",
        "vllm_torchtpu.kernels.mla.sparse.turboquant",
        "vllm_torchtpu.kernels.mla.dispatch",
        "vllm_torchtpu.runner.kv_cache_manager",
    ],
)
def test_fresh_interpreter_import(module: str) -> None:
    """Verify sparse MLA and KV cache modules import cleanly in any order."""
    env = {**os.environ, "JAX_PLATFORMS": "cpu"}
    proc = subprocess.run(
        [sys.executable, "-c", f"import {module}"],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


@pytest.mark.tpu_test
def test_scatter_matches_xla_golden():
    _skip_if_not_tpu()
    p = _build(np.random.default_rng(1), query_tokens=16, topk=256, cache_tokens=1024)
    golden = kv_cache_utils.update_sparse_mla_kv_cache_jax(
        *p["scatter_args"], nope_spec=p["nope_spec"], rope_spec=p["rope_spec"]
    )
    np.testing.assert_array_equal(np.asarray(p["nope"]), np.asarray(golden[0]))
    np.testing.assert_array_equal(np.asarray(p["rope"]), np.asarray(golden[1]))


@pytest.mark.tpu_test
@pytest.mark.parametrize(
    ("query_tokens", "topk", "k_scale", "valid_k", "kw"),
    [
        pytest.param(64, 256, 0.75, 200, {}, id="non_split_padded_kscale"),
        pytest.param(16, 2048, 1.0, None, dict(split_q=True), id="decode_split_q"),
        pytest.param(
            64, 2048, 1.0, None, dict(split_q=True, topk_cap=512), id="capped_split_q"
        ),
        pytest.param(
            64,
            2048,
            1.0,
            200,
            dict(split_q=True, topk_cap=512),
            id="capped_split_q_short",
        ),
    ],
)
def test_matches_dequantized_reference(query_tokens, topk, k_scale, valid_k, kw):
    _skip_if_not_tpu()
    p = _build(
        np.random.default_rng(2), query_tokens=query_tokens, topk=topk, k_scale=k_scale
    )
    hadamard = jnp.asarray(p["tables"].hadamard)
    q_nope = tq.rotate(p["q"][..., :NOPE_DIM], hadamard).astype(jnp.bfloat16)
    split_q = kw.get("split_q", False)
    call_kw = {k: v for k, v in kw.items() if k != "split_q"}
    if split_q:
        q, call_kw["q_pe"] = q_nope, p["q"][..., NOPE_DIM:]
    else:
        q = jnp.concatenate([q_nope, p["q"][..., NOPE_DIM:]], -1)
    topk_in = p["topk"].at[:, valid_k:].set(-1) if valid_k else p["topk"]
    out = jax.block_until_ready(
        sparse_mla.sparse_ragged_paged_attention(
            q,
            p["nope"],
            p["rope"],
            topk_in,
            p["page_table"],
            p["cu_q_lens"],
            p["distribution"],
            sm_scale=SM_SCALE,
            k_scale=k_scale,
            cache_layout=sparse_mla.SPARSECORE_CACHE_LAYOUT,
            turboquant=True,
            gather_and_attention_chunk_size=min(64, query_tokens),
            attention_kernel_batch_size=16,
            **call_kw,
        )
    )
    assert not bool(jnp.isnan(out).any())
    if split_q:
        assert out.shape[-1] == NOPE_DIM
    out = tq.rotate(out[..., :NOPE_DIM], hadamard)

    codes, _ = tq.quantize_mla_latent(p["latent"], p["tables"])
    dequant = tq.dequant_mla_latent_ref(
        codes, p["rope_row"][:, tq.MLA_TQ_NORM_BYTE_OFFSET :], p["tables"]
    )
    ref_dq = _reference(p, dequant, k_scale, kv_len=valid_k)
    assert _cos(out, ref_dq).min() > 0.995
    assert _rel_l2(out, ref_dq) < 0.05
    assert _cos(out, _reference(p, p["latent"], k_scale, kv_len=valid_k)).mean() > 0.98


@pytest.mark.tpu_test
@pytest.mark.parametrize(
    ("num_heads", "page_size"),
    [
        pytest.param(12, 1152, id="kimi_k31_tp8_unified_1152"),
        pytest.param(24, 256, id="kimi_k31_tp4_256"),
    ],
)
def test_kimi_k31_shapes_parity(num_heads, page_size):
    """Kimi K3.1 sparse MLA shapes (kv_lora_rank=512, qk_rope_head_dim=64,
    num_heads=96/TP, unified pool block_size=1152) match FP32 dequant ref."""
    _skip_if_not_tpu()
    cache_tokens = page_size * 8
    p = _build(
        np.random.default_rng(31),
        query_tokens=16,
        topk=512,
        cache_tokens=cache_tokens,
        k_scale=1.0,
        num_heads=num_heads,
        page_size=page_size,
    )
    hadamard = jnp.asarray(p["tables"].hadamard)
    q_nope = tq.rotate(p["q"][..., :NOPE_DIM], hadamard).astype(jnp.bfloat16)
    q_pe = p["q"][..., NOPE_DIM:]
    out = jax.block_until_ready(
        sparse_mla.sparse_ragged_paged_attention(
            q_nope,
            p["nope"],
            p["rope"],
            p["topk"],
            p["page_table"],
            p["cu_q_lens"],
            p["distribution"],
            q_pe=q_pe,
            sm_scale=SM_SCALE,
            k_scale=1.0,
            cache_layout=sparse_mla.SPARSECORE_CACHE_LAYOUT,
            turboquant=True,
            gather_and_attention_chunk_size=16,
            attention_kernel_batch_size=16,
        )
    )
    assert not bool(jnp.isnan(out).any())
    assert out.shape == (16, num_heads, NOPE_DIM)
    out = tq.rotate(out, hadamard)

    codes, _ = tq.quantize_mla_latent(p["latent"], p["tables"])
    dequant = tq.dequant_mla_latent_ref(
        codes, p["rope_row"][:, tq.MLA_TQ_NORM_BYTE_OFFSET :], p["tables"]
    )
    ref_dq = _reference(p, dequant, 1.0)
    cos_dq = _cos(out, ref_dq)
    rel_l2_dq = _rel_l2(out, ref_dq)
    cos_fp32 = _cos(out, _reference(p, p["latent"], 1.0))
    print(
        f"[KimiK3.1 H={num_heads} P={page_size}] "
        f"cos_dq_min={cos_dq.min():.6f} rel_l2_dq={rel_l2_dq:.6f} "
        f"cos_fp32_mean={cos_fp32.mean():.6f}"
    )
    assert cos_dq.min() > 0.995
    assert rel_l2_dq < 0.05
    assert cos_fp32.mean() > 0.98


@pytest.mark.tpu_test
def test_sparse_mla_attention_interface_prerotated():
    _skip_if_not_tpu()
    p = _build(
        np.random.default_rng(4),
        query_tokens=64,
        topk=256,
        cache_tokens=512,
        k_scale=0.8,
    )
    mesh = Mesh(np.asarray(jax.devices()[:1]), ("model",))
    ql_nope, q_pe = p["q"][..., :NOPE_DIM], p["q"][..., NOPE_DIM:]
    hadamard = jnp.asarray(p["tables"].hadamard)

    def run(q_in, prerot: bool):
        return attention_interface.sparse_mla_attention(
            q_in,
            q_pe,
            p["latent"][:64],
            p["k_pe"][:64],
            p["nope"],
            p["rope"],
            p["topk"],
            jnp.array([512], jnp.int32),
            p["page_table"],
            jnp.array([0, 64], jnp.int32),
            jnp.array([0, 1, 1], jnp.int32),
            mesh,
            p["nope_spec"],
            p["rope_spec"],
            sm_scale=SM_SCALE,
            k_scale=0.8,
            tq_tables=p["tables"],
            tq_prerotated=prerot,
        )[2]

    out_unrot = run(ql_nope, False)
    out_rot = run(tq.rotate(ql_nope, hadamard).astype(ql_nope.dtype), True)
    rot_back = tq.rotate(out_rot, hadamard)
    assert _cos(out_unrot, rot_back).min() > 0.999
    assert _rel_l2(out_unrot, rot_back) < 0.02


def test_quantize_mla_latent_matches_numpy_argmin_and_swar_levels() -> None:
    """Verify MLA quantizer codes, norm correction, and SWAR FP8 levels."""
    tables = tq.make_mla_latent_tables()
    rng = np.random.default_rng(7)
    x = rng.standard_normal((16, tq.MLA_TQ_LATENT_DIM)).astype(np.float32)
    packed, norm_bytes = tq.quantize_mla_latent(jnp.asarray(x), tables)
    packed_np = np.asarray(packed)

    # Independent NumPy reference: rotate unit vector, nearest centroid.
    x_norm = np.linalg.norm(x, axis=-1, keepdims=True)
    unit = x / (x_norm + 1e-8)
    rot = unit @ tables.hadamard
    pos_c = tables.centroids[8:]
    exp_mag = np.argmin(np.abs(np.abs(rot)[..., None] - pos_c), axis=-1).astype(
        np.uint8
    )
    exp_codes = exp_mag | np.where(rot < 0.0, np.uint8(8), np.uint8(0))
    half = tq.MLA_TQ_LATENT_DIM // 2
    got_lo = packed_np & np.uint8(0x0F)
    got_hi = (packed_np >> np.uint8(4)) & np.uint8(0x0F)
    np.testing.assert_array_equal(got_lo, exp_codes[:, :half])
    np.testing.assert_array_equal(got_hi, exp_codes[:, half:])

    # Independent NumPy norm-correction check on bf16 norm_bytes.
    nb = np.asarray(norm_bytes, dtype=np.uint32)
    got_norm_u32 = ((nb[:, 1] << 8) | nb[:, 0]) << 16
    got_norm = got_norm_u32.view(np.float32)
    exp_c_sq = np.sum(tq._MLA_FP8_POS_LEVELS[exp_mag] ** 2, axis=-1)
    exp_norm = (x_norm[:, 0] / np.sqrt(exp_c_sq + 1e-16)).astype(np.float32)
    np.testing.assert_allclose(got_norm, exp_norm, rtol=1e-2, atol=1e-3)

    # Verify SWAR unpack produces exact +/- _MLA_FP8_POS_LEVELS for distinct nibbles.
    all_codes = np.arange(16, dtype=np.uint8)
    hi_codes = all_codes[::-1]
    packed_u8 = all_codes | (hi_codes << np.uint8(4))
    u32 = jax.lax.bitcast_convert_type(jnp.asarray(packed_u8.reshape(4, 4)), jnp.uint32)
    fp8_lo, fp8_hi = tq.unpack_mla_fp8_nibbles_u32(u32)
    vals_lo = np.asarray(
        jax.lax.bitcast_convert_type(fp8_lo, jnp.float8_e4m3fn), dtype=np.float32
    ).reshape(-1)
    vals_hi = np.asarray(
        jax.lax.bitcast_convert_type(fp8_hi, jnp.float8_e4m3fn), dtype=np.float32
    ).reshape(-1)
    expected_levels = np.concatenate([tq._MLA_FP8_POS_LEVELS, -tq._MLA_FP8_POS_LEVELS])
    np.testing.assert_allclose(vals_lo, expected_levels, atol=0.0, rtol=0.0)
    np.testing.assert_allclose(vals_hi, expected_levels[::-1], atol=0.0, rtol=0.0)


def test_check_turboquant_sparse_mla_config_and_specs(monkeypatch) -> None:
    """Validate sparse MLA TQ config gates, preset helper, fold, and cache specs."""
    from types import SimpleNamespace
    from typing import Any, cast

    import torch
    from torch.nn import Parameter
    from vllm.model_executor.layers.quantization.turboquant.config import (
        TurboQuantConfig,
    )

    from vllm_torchtpu import envs as tpu_envs
    from vllm_torchtpu.kv_cache_spec_normalizer import _is_deepseek_v32_indexer_spec
    from vllm_torchtpu.layers.adapter import turboquant_config as tq_cfg_mod
    from vllm_torchtpu.layers.adapter.attention import PallasMLAttentionBackend
    from vllm_torchtpu.layers.adapter.custom_ops.mla_attention_op import (
        VllmTPUMLAAttention,
    )
    from vllm_torchtpu.layers.adapter.turboquant_config import (
        active_mla_turboquant_preset,
        check_turboquant_sparse_mla_config,
    )

    def _cfg(**ov) -> Any:
        return SimpleNamespace(
            cache_config=SimpleNamespace(
                cache_dtype=ov.get("cache_dtype", "turboquant_4bit_nc"),
                user_specified_block_size=ov.get("user_bs", False),
                block_size=ov.get("block_size", 128),
                kv_cache_dtype_skip_layers=list(ov.get("skip_layers", [])),
                kv_offloading_size=ov.get("kv_offloading_size"),
            ),
            model_config=SimpleNamespace(
                use_mla=ov.get("use_mla", True),
                is_hybrid=False,
                hf_text_config=SimpleNamespace(
                    index_topk=ov.get("index_topk", 2048),
                    kv_lora_rank=ov.get("kv_lora_rank", 512),
                ),
            ),
            parallel_config=SimpleNamespace(
                prefill_context_parallel_size=ov.get("pcp", 1),
                decode_context_parallel_size=ov.get("dcp", 1),
            ),
            kv_transfer_config=ov.get("kv_transfer_config"),
        )

    check_turboquant_sparse_mla_config(_cfg())
    check_turboquant_sparse_mla_config(
        _cfg(
            dcp=2, kv_transfer_config=SimpleNamespace(kv_connector="TPURaidenConnector")
        )
    )
    assert active_mla_turboquant_preset("turboquant_4bit_nc") == "turboquant_4bit_nc"
    assert active_mla_turboquant_preset("fp8") is None
    monkeypatch.setattr(tq_cfg_mod, "get_current_vllm_config_or_none", lambda: _cfg())
    assert active_mla_turboquant_preset("auto") == "turboquant_4bit_nc"
    assert active_mla_turboquant_preset(torch.uint8) == "turboquant_4bit_nc"

    # vLLM auto-added boundary skip layers are stripped; user skip layers still raise.
    monkeypatch.setattr(
        TurboQuantConfig,
        "get_boundary_skip_layers",
        staticmethod(lambda _mc, n=2: ["layers.0", "layers.1"]),
    )
    boundary_cfg = _cfg(skip_layers=["layers.0", "layers.1"])
    check_turboquant_sparse_mla_config(boundary_cfg)
    assert boundary_cfg.cache_config.kv_cache_dtype_skip_layers == []

    for bad_kw, match in [
        (dict(use_mla=False), "sparse"),
        (dict(cache_dtype="turboquant_k8v4"), "supports"),
        (dict(index_topk=None), "index_topk"),
        (dict(kv_lora_rank=256), "kv_lora_rank"),
        (dict(pcp=2), "PCP"),
        (dict(skip_layers=["layers.0", "layers.5"]), "skip_layers"),
        (
            dict(
                kv_transfer_config=SimpleNamespace(kv_connector="OffloadingConnector")
            ),
            "Raiden P/D",
        ),
        (dict(kv_offloading_size=16.0), "kv_offloading_size"),
    ]:
        with pytest.raises(NotImplementedError, match=match):
            check_turboquant_sparse_mla_config(_cfg(**bad_kw))
    with pytest.raises(ValueError, match="multiple of 32"):
        check_turboquant_sparse_mla_config(_cfg(user_bs=True, block_size=48))

    nope_spec, rope_spec = PallasMLAttentionBackend.get_sparse_kv_cache_specs(
        3, 256, 576, "turboquant_4bit_nc"
    )
    assert nope_spec.shape == (3, 128, 128)
    assert rope_spec.shape == (3, 64, 128)
    assert (
        PallasMLAttentionBackend.get_kv_cache_page_size_bytes(
            256, 1, 576, "turboquant_4bit_nc"
        )
        == (256 + 128) * 256
    )
    monkeypatch.setattr(tpu_envs, "TPU_SPARSE_MLA_NOPE_LAYOUT", "tensorcore")
    with pytest.raises(NotImplementedError, match="sparsecore"):
        PallasMLAttentionBackend.get_sparse_kv_cache_specs(
            3, 256, 576, "turboquant_4bit_nc"
        )
    monkeypatch.setattr(tpu_envs, "TPU_SPARSE_MLA_NOPE_LAYOUT", "sparsecore")

    from vllm.v1.kv_cache_interface import MLAAttentionSpec

    tq_spec = MLAAttentionSpec(
        block_size=128,
        num_kv_heads=1,
        head_size=576,
        dtype=torch.uint8,
        cache_dtype_str="turboquant_4bit_nc",
    )
    ctrl_spec = MLAAttentionSpec(
        block_size=128,
        num_kv_heads=1,
        head_size=576,
        dtype=torch.uint8,
        cache_dtype_str="fp8",
    )
    assert not _is_deepseek_v32_indexer_spec(tq_spec)
    assert _is_deepseek_v32_indexer_spec(ctrl_spec)

    # Verify _fold_tq_hadamard preserves (q @ W_UK_T) @ H and (o @ H) @ W_UV.
    mla = VllmTPUMLAAttention.__new__(VllmTPUMLAAttention)
    torch.nn.Module.__init__(mla)
    gen = torch.Generator().manual_seed(0)
    w_uk = torch.randn(2, 16, 512, generator=gen, dtype=torch.float32)
    w_uv = torch.randn(2, 512, 16, generator=gen, dtype=torch.float32)
    mla.W_UK_T = Parameter(w_uk.clone(), requires_grad=False)
    mla.W_UV = Parameter(w_uv.clone(), requires_grad=False)
    mla._tq_weights_rotated = False
    mla._fold_tq_hadamard()
    assert mla._tq_weights_rotated is True
    h = torch.from_numpy(tq.make_mla_latent_tables().hadamard)
    torch.testing.assert_close(mla.W_UK_T.data, w_uk @ h, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(mla.W_UV.data, h @ w_uv, atol=1e-4, rtol=1e-4)

    # Verify sparse_mla_attention_dcp rejects mismatched TQ nope_spec / tq_tables.
    with pytest.raises(ValueError, match="TurboQuant"):
        attention_interface.sparse_mla_attention_dcp(
            jnp.zeros((1, 1, 512), jnp.bfloat16),
            jnp.zeros((1, 1, 64), jnp.bfloat16),
            jnp.zeros((1, 512), jnp.bfloat16),
            jnp.zeros((1, 64), jnp.bfloat16),
            jnp.zeros(nope_spec.shape, jnp.uint32),
            jnp.zeros(rope_spec.shape, jnp.uint32),
            jnp.zeros((2, 1), jnp.int32),
            jnp.zeros((1,), jnp.int32),
            jnp.zeros((1,), jnp.int32),
            jnp.zeros((2,), jnp.int32),
            jnp.zeros((3,), jnp.int32),
            cast(Any, SimpleNamespace(axis_names=("dcp",), shape={"dcp": 2})),
            nope_spec,
            rope_spec,
            dcp_size=2,
            interleave_size=1,
        )


@pytest.mark.tpu_test
def test_sparse_mla_turboquant_dcp_matches_unsharded() -> None:
    """DCP=2 sparse MLA TurboQuant partials + LSE merge match unsharded TQ."""
    from vllm_torchtpu.layers.adapter.attention import PallasMLAttentionBackend

    devices = jax.devices()
    if len(devices) < 2:
        pytest.skip("requires at least 2 TPU devices for DCP=2 test")

    dcp_size, page_size, seq_len, num_heads, topk = 2, 128, 64, 16, 32
    tables = tq.make_mla_latent_tables()
    k1, k2, k3, k4 = jax.random.split(jax.random.PRNGKey(7), 4)
    ql_nope = jax.random.normal(k1, (seq_len, num_heads, 512), jnp.bfloat16) * 0.2
    q_pe = jax.random.normal(k2, (seq_len, num_heads, 64), jnp.bfloat16) * 0.2
    kv_c = jax.random.normal(k3, (seq_len, 512), jnp.bfloat16) * 0.5
    k_pe = (jax.random.normal(k4, (seq_len, 64), jnp.bfloat16) * 0.5).astype(
        jnp.float8_e4m3fn
    )
    global_topk = jnp.broadcast_to(jnp.arange(topk, dtype=jnp.int32), (seq_len, topk))
    seq_lens = jnp.array([seq_len], jnp.int32)
    bt = jnp.array([0], jnp.int32)
    qsl = jnp.array([0, seq_len], jnp.int32)
    req_dist = jnp.array([0, 0, 1], jnp.int32)

    nope_spec, rope_spec = PallasMLAttentionBackend.get_sparse_kv_cache_specs(
        1, page_size, 576, "turboquant_4bit_nc"
    )
    _, _, ref_out = attention_interface.sparse_mla_attention(
        ql_nope,
        q_pe,
        kv_c,
        k_pe,
        jnp.zeros(nope_spec.shape, nope_spec.jax_dtype),
        jnp.zeros(rope_spec.shape, rope_spec.jax_dtype),
        global_topk,
        seq_lens,
        bt,
        qsl,
        req_dist,
        Mesh(np.array([devices[0]]), ("d",)),
        nope_spec,
        rope_spec,
        sm_scale=1.0 / 24.0,
        k_scale=1.0,
        tq_tables=tables,
    )

    local_topks = [
        jnp.broadcast_to(
            jnp.pad(
                jnp.arange(topk // dcp_size, dtype=jnp.int32),
                (0, topk - topk // dcp_size),
                constant_values=-1,
            ),
            (seq_len, topk),
        )
        for _ in range(dcp_size)
    ]
    for tq_prerotated in (False, True):
        q_in = (
            attention_interface._tq_rotate(ql_nope, tables)
            if tq_prerotated
            else ql_nope
        )
        _, _, partial_out, partial_lse = attention_interface.sparse_mla_attention_dcp(
            q_in,
            q_pe,
            kv_c,
            k_pe,
            jnp.zeros(
                (dcp_size * nope_spec.shape[0], *nope_spec.shape[1:]),
                nope_spec.jax_dtype,
            ),
            jnp.zeros(
                (dcp_size * rope_spec.shape[0], *rope_spec.shape[1:]),
                rope_spec.jax_dtype,
            ),
            jnp.concatenate(local_topks, axis=0),
            seq_lens,
            bt,
            qsl,
            req_dist,
            Mesh(np.array(devices[:dcp_size]), ("dcp",)),
            nope_spec,
            rope_spec,
            sm_scale=1.0 / 24.0,
            k_scale=1.0,
            dcp_size=dcp_size,
            interleave_size=4,
            dcp_axis_name="dcp",
            tq_tables=tables,
            tq_prerotated=tq_prerotated,
        )
        p_out = np.asarray(partial_out, np.float32).reshape(
            dcp_size, seq_len, num_heads, 512
        )
        p_lse = np.asarray(partial_lse, np.float32).reshape(
            dcp_size, seq_len, num_heads
        )
        w = np.exp(p_lse - np.max(p_lse, axis=0, keepdims=True))
        merged = np.sum(
            p_out * (w / np.sum(w, axis=0, keepdims=True))[..., None], axis=0
        )
        if tq_prerotated:
            merged = np.asarray(
                attention_interface._tq_rotate(jnp.asarray(merged), tables), np.float32
            )
        np.testing.assert_allclose(
            merged, np.asarray(ref_out, np.float32), atol=2e-2, rtol=2e-2
        )
