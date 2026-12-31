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

import json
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
    rope_4bit=False,
    rope_outlier_mult=1.0,
):
    pages = cache_tokens // PAGE_SIZE
    tables = tq.make_mla_latent_tables()
    rope_tables = tq.make_mla_rope_tables() if rope_4bit else None
    outliers = 1 + 3 * (rng.random(NOPE_DIM) < 0.02)
    latent = jnp.asarray(
        rng.standard_normal((cache_tokens, NOPE_DIM)) * outliers, jnp.bfloat16
    )
    if rope_4bit:
        rope_out = np.ones(ROPE_DIM, dtype=np.float32)
        rope_out[:6] = rope_outlier_mult
        k_pe = jnp.asarray(
            rng.standard_normal((cache_tokens, ROPE_DIM)) * rope_out, jnp.bfloat16
        )
        rope_row_bytes = tq.MLA_TQ_ROPE4_ROW_BYTES
    else:
        k_pe = jnp.asarray(
            rng.standard_normal((cache_tokens, ROPE_DIM)) / k_scale, jnp.float32
        ).astype(jnp.float8_e4m3fn)
        rope_row_bytes = ROPE_DIM + 2
    nope_spec = SparseMLAKVCacheSpec.create(
        KVCacheType.NOPE,
        KVCacheLayout.SPARSECORE,
        pages,
        PAGE_SIZE,
        tq.MLA_TQ_NOPE_BYTES,
    )
    rope_spec = SparseMLAKVCacheSpec.create(
        KVCacheType.ROPE,
        KVCacheLayout.SPARSECORE,
        pages,
        PAGE_SIZE,
        rope_row_bytes,
    )
    page_table = jnp.asarray(rng.permutation(pages).astype(np.int32))
    codes_swapped, rope_row = attention_interface._tq_pack_sparse_mla_latent(
        latent,
        k_pe,
        tables,
        rope_tables=rope_tables,
        rope_4bit=rope_4bit,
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
        rng.normal(size=(query_tokens, 8, NOPE_DIM + ROPE_DIM)), jnp.bfloat16
    )
    return dict(
        tables=tables,
        rope_tables=rope_tables,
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
                    qk_rope_head_dim=ov.get("qk_rope_head_dim", 64),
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
        (dict(qk_rope_head_dim=32), "qk_rope_head_dim"),
        (dict(pcp=2), "PCP"),
        (dict(skip_layers=["layers.0", "layers.5"]), "skip_layers"),
        (
            dict(
                kv_transfer_config=SimpleNamespace(kv_connector="OffloadingConnector")
            ),
            "Raiden P/D",
        ),
        (
            dict(
                kv_transfer_config=SimpleNamespace(
                    kv_connector="TPUMultiConnector",
                    kv_connector_extra_config={
                        "connectors": [
                            {"kv_connector": "TPURaidenConnector"},
                            {"kv_connector": "TPURaidenOffloadingConnector"},
                        ]
                    },
                )
            ),
            "Raiden P/D",
        ),
        (dict(kv_offloading_size=16.0), "kv_offloading_size"),
    ]:
        with pytest.raises(NotImplementedError, match=match):
            check_turboquant_sparse_mla_config(_cfg(**bad_kw))

    # Default TQ384 (TPU_TURBOQUANT_MLA_ROPE4=0): fp8 k_pe (128 B/tok), block_size % 32.
    assert tpu_envs.TPU_TURBOQUANT_MLA_ROPE4 is False
    check_turboquant_sparse_mla_config(_cfg(user_bs=True, block_size=96))
    with pytest.raises(ValueError, match="multiple of 32"):
        check_turboquant_sparse_mla_config(_cfg(user_bs=True, block_size=48))
    nope_spec_384, rope_spec_384 = PallasMLAttentionBackend.get_sparse_kv_cache_specs(
        3, 256, 576, "turboquant_4bit_nc"
    )
    assert nope_spec_384.shape == (3, 128, 128)
    assert rope_spec_384.shape == (3, 64, 128)
    assert rope_spec_384.tokens_per_row == 4
    assert (
        PallasMLAttentionBackend.get_kv_cache_page_size_bytes(
            256, 1, 576, "turboquant_4bit_nc"
        )
        == (256 + 128) * 256
    )

    # Opt-in TQ320 (TPU_TURBOQUANT_MLA_ROPE4=1): block_size must be 32 or % 64 == 0,
    # index_topk must be a positive multiple of 64, and DCP > 1 is not supported yet.
    monkeypatch.setattr(tpu_envs, "TPU_TURBOQUANT_MLA_ROPE4", True)
    for ok_bs in (32, 64, 128, 256):
        check_turboquant_sparse_mla_config(_cfg(user_bs=True, block_size=ok_bs))
    for bad_bs in (16, 48, 96, 160):
        with pytest.raises(ValueError, match="32 or a multiple of 64"):
            check_turboquant_sparse_mla_config(_cfg(user_bs=True, block_size=bad_bs))
    for bad_topk in (0, 32, 96):
        with pytest.raises(ValueError, match="positive multiple of 64"):
            check_turboquant_sparse_mla_config(_cfg(index_topk=bad_topk))
    with pytest.raises(NotImplementedError, match="DCP"):
        check_turboquant_sparse_mla_config(_cfg(dcp=2))
    with pytest.raises(ValueError, match="8 tokens per ROPE row"):
        PallasMLAttentionBackend.get_sparse_kv_cache_specs(
            3, 96, 576, "turboquant_4bit_nc"
        )

    nope_spec, rope_spec = PallasMLAttentionBackend.get_sparse_kv_cache_specs(
        3, 256, 576, "turboquant_4bit_nc"
    )
    assert nope_spec.shape == (3, 128, 128)
    assert rope_spec.shape == (3, 32, 128)
    assert rope_spec.tokens_per_row == 8
    assert (
        PallasMLAttentionBackend.get_kv_cache_page_size_bytes(
            256, 1, 576, "turboquant_4bit_nc"
        )
        == (256 + 64) * 256
    )
    monkeypatch.setattr(tpu_envs, "TPU_TURBOQUANT_MLA_ROPE4", False)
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

    # Verify `process_weights_after_loading` folds H_512 on load and in-place
    # reload (`replace_parameter` mutating `.data` on the same Parameter), is
    # idempotent on direct `_maybe_fold_tq_hadamard` re-entry, and skips
    # non-sparse or non-TurboQuant layers.
    from vllm.model_executor.layers.attention.mla_attention import MLAAttention

    import vllm_torchtpu.layers.adapter.custom_ops.mla_attention_op as mla_op_mod

    mla = object.__new__(VllmTPUMLAAttention)
    torch.nn.Module.__init__(mla)
    mla.use_sparse = True
    mla.indexer = None
    mla.topk_indices_buffer = None
    mla.kv_cache_dtype = "turboquant_4bit_nc"
    mla.kv_b_proj = torch.nn.Module()
    mla.impl = SimpleNamespace(
        _get_kv_scales=lambda _layer: (None, None, None),
        _build_mla_op=lambda _layer, **kw: None,
        _build_sparse_mla_op=lambda _layer: None,
    )
    mla.dcp_q_replicate = False
    mla.prefix = "model.layers.0.self_attn.mla_attn"
    mla._gather_dcp_qrep_weights = lambda: None
    gen = torch.Generator().manual_seed(0)
    w_uk = torch.randn(2, 16, 512, generator=gen, dtype=torch.float32)
    w_uv = torch.randn(2, 512, 16, generator=gen, dtype=torch.float32)
    mla.W_UK_T = Parameter(torch.empty_like(w_uk), requires_grad=False)
    mla.W_UV = Parameter(torch.empty_like(w_uv), requires_grad=False)
    pending_weights = [w_uk, w_uv]

    def _fake_super_load(self) -> None:
        # Simulate vLLM `replace_parameter` mutating `.data` in place.
        self.W_UK_T.data.copy_(pending_weights[0])
        self.W_UV.data.copy_(pending_weights[1])

    real_torch_device = torch.device
    monkeypatch.setattr(MLAAttention, "process_weights_after_loading", _fake_super_load)
    monkeypatch.setattr(mla_op_mod, "should_quantize_on_load", lambda _: False)
    monkeypatch.setattr(mla_op_mod, "fresh_buffer", lambda x: x.clone())
    monkeypatch.setattr(
        torch,
        "device",
        lambda d: real_torch_device("cpu") if d == "tpu" else real_torch_device(d),
    )

    h = torch.from_numpy(tq.make_mla_latent_tables().hadamard)
    # 1. Initial load folds H_512 once.
    mla.process_weights_after_loading()
    assert mla._tq_weights_rotated is True
    torch.testing.assert_close(mla.W_UK_T.data, w_uk @ h, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(mla.W_UV.data, h @ w_uv, atol=1e-4, rtol=1e-4)
    # 2. Direct re-entry leaves weights unchanged (no H @ H undo).
    rotated_uk = mla.W_UK_T.data.clone()
    rotated_uv = mla.W_UV.data.clone()
    mla._maybe_fold_tq_hadamard()
    assert mla._tq_weights_rotated is True
    torch.testing.assert_close(mla.W_UK_T.data, rotated_uk)
    torch.testing.assert_close(mla.W_UV.data, rotated_uv)
    # 3. In-place reload on the same Parameter refolds H_512 cleanly.
    w_uk2 = torch.randn(2, 16, 512, generator=gen, dtype=torch.float32)
    w_uv2 = torch.randn(2, 512, 16, generator=gen, dtype=torch.float32)
    pending_weights[:] = [w_uk2, w_uv2]
    mla.process_weights_after_loading()
    assert mla._tq_weights_rotated is True
    torch.testing.assert_close(mla.W_UK_T.data, w_uk2 @ h, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(mla.W_UV.data, h @ w_uv2, atol=1e-4, rtol=1e-4)
    # 4. Negative cases: non-sparse and non-TurboQuant layers do not fold.
    for use_sparse, dtype in [(False, "turboquant_4bit_nc"), (True, "fp8")]:
        mla.use_sparse = use_sparse
        mla.kv_cache_dtype = dtype
        w_uk_neg = torch.randn(2, 16, 512, generator=gen, dtype=torch.float32)
        w_uv_neg = torch.randn(2, 512, 16, generator=gen, dtype=torch.float32)
        pending_weights[:] = [w_uk_neg, w_uv_neg]
        mla.process_weights_after_loading()
        assert mla._tq_weights_rotated is False
        torch.testing.assert_close(mla.W_UK_T.data, w_uk_neg)
        torch.testing.assert_close(mla.W_UV.data, w_uv_neg)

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

    # Verify sparse_mla_attention_dcp rejects non-4-tokens/row RoPE under TQ.
    rope8_spec = SparseMLAKVCacheSpec.create(
        KVCacheType.ROPE, KVCacheLayout.SPARSECORE, 3, 256, 64
    )
    with pytest.raises(NotImplementedError, match="4 tokens/row"):
        attention_interface.sparse_mla_attention_dcp(
            jnp.zeros((1, 1, 512), jnp.bfloat16),
            jnp.zeros((1, 1, 64), jnp.bfloat16),
            jnp.zeros((1, 512), jnp.bfloat16),
            jnp.zeros((1, 64), jnp.bfloat16),
            jnp.zeros(nope_spec.shape, jnp.uint32),
            jnp.zeros(rope8_spec.shape, jnp.uint32),
            jnp.zeros((2, 1), jnp.int32),
            jnp.zeros((1,), jnp.int32),
            jnp.zeros((1,), jnp.int32),
            jnp.zeros((2,), jnp.int32),
            jnp.zeros((3,), jnp.int32),
            cast(Any, SimpleNamespace(axis_names=("dcp",), shape={"dcp": 2})),
            nope_spec,
            rope8_spec,
            dcp_size=2,
            interleave_size=1,
            tq_tables=tq.make_mla_latent_tables(),
        )


def test_engine_args_create_engine_config_turboquant_sparse_mla(
    monkeypatch, tmp_path, raiden_pd_env
):
    """Real EngineArgs.create_engine_config strips bare-index boundary skip layers
    and admits DCP + Raiden P/D through TpuPlatform.check_and_update_config."""
    from vllm.config.kv_transfer import KVTransferConfig
    from vllm.engine.arg_utils import EngineArgs
    from vllm.model_executor.layers.quantization.turboquant.config import (
        TurboQuantConfig,
    )

    from vllm_torchtpu.platforms.tpu_platform import TpuPlatform

    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "model_type": "deepseek_v3",
                "architectures": ["DeepseekV3ForCausalLM"],
                "hidden_size": 2048,
                "intermediate_size": 4096,
                "num_hidden_layers": 8,
                "num_attention_heads": 16,
                "num_key_value_heads": 16,
                "kv_lora_rank": 512,
                "qk_nope_head_dim": 128,
                "qk_rope_head_dim": 64,
                "v_head_dim": 128,
                "index_topk": 2048,
                "vocab_size": 32000,
                "max_position_embeddings": 8192,
                "torch_dtype": "bfloat16",
            }
        )
    )
    model_dir = str(tmp_path)

    monkeypatch.setattr("vllm.platforms.current_platform", TpuPlatform())
    monkeypatch.setattr(
        TpuPlatform,
        "get_device_name",
        classmethod(lambda cls, device_id=0: "TPU v7x"),
    )
    monkeypatch.setattr(
        TpuPlatform,
        "uses_host_device_handling",
        classmethod(lambda cls: True),
    )
    monkeypatch.setattr(
        TpuPlatform,
        "_prepare_singlehost_tpu_env",
        classmethod(lambda cls, *args, **kwargs: None),
    )
    monkeypatch.setattr("vllm_torchtpu.patch_registry.apply", lambda *a, **kw: None)

    args = EngineArgs(
        model=model_dir,
        dtype="bfloat16",
        max_model_len=8192,
        skip_tokenizer_init=True,
        kv_cache_dtype="turboquant_4bit_nc",
    )
    # Sanity-check that upstream returns bare string indices ("0", "1", ...).
    boundary = TurboQuantConfig.get_boundary_skip_layers(args.create_model_config())
    assert boundary and all(idx.isdigit() for idx in boundary)

    vllm_cfg = args.create_engine_config()
    assert vllm_cfg.cache_config.kv_cache_dtype_skip_layers == []

    bad_args = EngineArgs(
        model=model_dir,
        dtype="bfloat16",
        max_model_len=8192,
        skip_tokenizer_init=True,
        kv_cache_dtype="turboquant_4bit_nc",
        kv_cache_dtype_skip_layers=["3"],
    )
    with pytest.raises(NotImplementedError, match="skip_layers"):
        bad_args.create_engine_config()

    # The `raiden_pd_env` fixture already enables `TPU_RAIDEN_GLM_ADMISSION=1`.
    _ = raiden_pd_env
    dcp_raiden_args = EngineArgs(
        model=model_dir,
        dtype="bfloat16",
        max_model_len=8192,
        skip_tokenizer_init=True,
        kv_cache_dtype="turboquant_4bit_nc",
        tensor_parallel_size=2,
        decode_context_parallel_size=2,
        kv_transfer_config=KVTransferConfig(
            kv_connector="TPURaidenConnector", kv_role="kv_consumer"
        ),
    )
    dcp_cfg = dcp_raiden_args.create_engine_config()
    assert dcp_cfg.parallel_config.decode_context_parallel_size == 2
    assert dcp_cfg.kv_transfer_config.kv_connector == "TPURaidenConnector"
    assert dcp_cfg.cache_config.kv_cache_dtype_skip_layers == []

    bad_offload_args = EngineArgs(
        model=model_dir,
        dtype="bfloat16",
        max_model_len=8192,
        skip_tokenizer_init=True,
        kv_cache_dtype="turboquant_4bit_nc",
        kv_transfer_config=KVTransferConfig(
            kv_connector="TPURaidenOffloadingConnector", kv_role="kv_both"
        ),
    )
    with pytest.raises(NotImplementedError, match="Raiden P/D"):
        bad_offload_args.create_engine_config()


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


def test_quantize_mla_rope_roundtrip_and_outliers() -> None:
    """Verify TurboQuant 4-bit H_64 RoPE quantizer and 64 B/tok spec geometry."""
    rng = np.random.default_rng(11)
    rope_out = np.ones(ROPE_DIM, dtype=np.float32)
    rope_out[:6] = 8.0
    k_pe = jnp.asarray(rng.standard_normal((128, ROPE_DIM)) * rope_out, jnp.float32)
    rope_tables = tq.make_mla_rope_tables()

    packed, scale_bytes = tq.quantize_mla_rope(k_pe, rope_tables)
    assert packed.shape == (128, tq.MLA_TQ_ROPE4_BYTES)
    assert scale_bytes.shape == (128, 2)

    dq = tq.dequant_mla_rope_ref(packed, scale_bytes, rope_tables)
    cos = float(_cos(dq, k_pe).mean())
    assert cos > 0.994, f"H_64 4-bit k_pe cosine too low: {cos}"
    rel_l2 = _rel_l2(dq, k_pe)
    assert rel_l2 < 0.15, f"H_64 4-bit k_pe rel-L2 too high: {rel_l2}"

    # Verify decoded per-token bf16 scale matches NumPy norm-corrected norm
    # (cosine alone is scale-invariant and would miss a wrong scale factor).
    scale_np = np.asarray(scale_bytes, np.uint8)
    decoded_scale = (
        (scale_np[:, 0].astype(np.uint32) | (scale_np[:, 1].astype(np.uint32) << 8))
        << 16
    ).view(np.float32)
    packed_np = np.asarray(packed, np.uint8)
    pos_levels = tq._MLA_FP8_POS_LEVELS
    c_sq = np.sum(
        pos_levels[packed_np & 0x7] ** 2 + pos_levels[(packed_np >> 4) & 0x7] ** 2,
        axis=-1,
    )
    k_norm = np.linalg.norm(np.asarray(k_pe, np.float32), axis=-1)
    expected_scale = k_norm / np.sqrt(c_sq + tq._CENTROID_NORM_EPS)
    np.testing.assert_allclose(decoded_scale, expected_scale, rtol=1e-2)

    rope_spec = SparseMLAKVCacheSpec.create(
        KVCacheType.ROPE,
        KVCacheLayout.SPARSECORE,
        4,
        PAGE_SIZE,
        tq.MLA_TQ_ROPE4_ROW_BYTES,
    )
    assert rope_spec.token_bytes == 64
    assert rope_spec.tokens_per_row == 8
    assert rope_spec.shape == (4, PAGE_SIZE // 8, 128)


def test_tq_rope4_adapter_wiring_and_topk_gate(monkeypatch) -> None:
    """CPU tests for _build_sparse_mla_op, _quantized_kv_latents, and topk."""
    from types import SimpleNamespace

    import torch

    from vllm_torchtpu import envs as tpu_envs
    from vllm_torchtpu.layers.adapter import attention as attn_mod
    from vllm_torchtpu.layers.adapter.attention import (
        PallasMLAttentionBackend,
        PallasMLAttentionBackendImpl,
    )

    monkeypatch.setattr(tpu_envs, "TPU_TURBOQUANT_MLA_ROPE4", True)
    specs_rope4 = PallasMLAttentionBackend.get_sparse_kv_cache_specs(
        2, 256, 576, "turboquant_4bit_nc"
    )
    monkeypatch.setattr(tpu_envs, "TPU_TURBOQUANT_MLA_ROPE4", False)
    specs_fp8 = PallasMLAttentionBackend.get_sparse_kv_cache_specs(
        2, 256, 576, "turboquant_4bit_nc"
    )
    assert specs_rope4[1].tokens_per_row == 8
    assert specs_fp8[1].tokens_per_row == 4

    impl = object.__new__(PallasMLAttentionBackendImpl)
    layer = SimpleNamespace(
        kv_cache_dtype="turboquant_4bit_nc",
        kv_cache_quantized_dtype=torch.uint8,
        _q_scale_float=None,
        _k_scale_float=0.8,
        _v_scale_float=None,
        layer_name="model.layers.0.self_attn.mla_attn",
        kv_lora_rank=NOPE_DIM,
        qk_rope_head_dim=ROPE_DIM,
        scale=SM_SCALE,
        mla_kv_spec=specs_rope4,
    )

    # 1. _quantized_kv_latents follows mla_kv_spec (single source of truth), even
    #    when the env var is flipped to the opposite value after spec allocation.
    kv_c = torch.randn(4, NOPE_DIM, dtype=torch.bfloat16)
    k_pe = torch.randn(4, ROPE_DIM, dtype=torch.bfloat16)
    monkeypatch.setattr(tpu_envs, "TPU_TURBOQUANT_MLA_ROPE4", False)
    layer.mla_kv_spec = specs_rope4
    out_c, out_pe = impl._quantized_kv_latents(layer, kv_c, k_pe)
    assert out_c.dtype == torch.bfloat16
    assert out_pe.dtype == torch.bfloat16
    torch.testing.assert_close(out_pe, k_pe)

    monkeypatch.setattr(tpu_envs, "TPU_TURBOQUANT_MLA_ROPE4", True)
    layer.mla_kv_spec = specs_fp8
    out_c_384, out_pe_384 = impl._quantized_kv_latents(layer, kv_c, k_pe)
    assert out_c_384.dtype == torch.bfloat16
    assert out_pe_384.dtype == torch.float8_e4m3fn

    # 2. _build_sparse_mla_op: even with kv_cache_quantized_dtype=torch.uint8 and
    #    _k_scale_float=0.8, 4-bit RoPE passes k_scale=None; FP8 RoPE passes 0.8.
    captured_calls: list[dict] = []
    captured_core: list = []

    def _fake_sparse_mla_attention(*args, **kwargs):
        captured_calls.append(kwargs)
        return args[4], args[5], args[0]

    def _fake_jax_op(_name, fn, donate_argnums=()):
        del donate_argnums
        captured_core.append(fn)
        return SimpleNamespace(register_fake=lambda _f: None)

    monkeypatch.setattr(
        attn_mod,
        "get_vllm_model_wrapper_context",
        lambda: SimpleNamespace(vllm_config=None, mesh=None),
    )
    monkeypatch.setattr(attn_mod.pallas, "jax_op", _fake_jax_op)
    monkeypatch.setattr(
        attention_interface, "sparse_mla_attention", _fake_sparse_mla_attention
    )

    dummy_args = (None,) * 11
    for specs, env_flag, expected_k_scale in [
        (specs_rope4, False, None),
        (specs_fp8, True, 0.8),
    ]:
        monkeypatch.setattr(tpu_envs, "TPU_TURBOQUANT_MLA_ROPE4", env_flag)
        layer.mla_kv_spec = specs
        captured_calls.clear()
        captured_core.clear()
        impl._build_sparse_mla_op(layer)
        assert len(captured_core) == 1
        captured_core[0](*dummy_args)
        assert len(captured_calls) == 1
        assert captured_calls[0]["k_scale"] == expected_k_scale
        assert captured_calls[0]["tq_tables"] is not None

    # 3. sparse_mla_attention itself clamps dequant_scale to 1.0 under 4-bit RoPE
    #    even when a caller passes k_scale=0.8.
    monkeypatch.undo()
    kernel_calls: list[dict] = []

    def _fake_write_kv(kv_n, kv_r, *args, **kwargs):
        return kv_n, kv_r

    def _fake_rpa(q, *args, **kwargs):
        kernel_calls.append(kwargs)
        return q

    monkeypatch.setattr(
        attention_interface, "sparse_mla_write_kv_shard", _fake_write_kv
    )
    monkeypatch.setattr(
        attention_interface, "sparse_mla_ragged_paged_attention", _fake_rpa
    )
    mesh = Mesh(np.asarray(jax.devices()[:1]), ("model",))
    nope_spec_4, rope_spec_4 = specs_rope4
    attention_interface.sparse_mla_attention(
        jnp.zeros((4, 8, NOPE_DIM), jnp.bfloat16),
        jnp.zeros((4, 8, ROPE_DIM), jnp.bfloat16),
        jnp.zeros((4, NOPE_DIM), jnp.bfloat16),
        jnp.zeros((4, ROPE_DIM), jnp.bfloat16),
        jnp.zeros(nope_spec_4.shape, nope_spec_4.jax_dtype),
        jnp.zeros(rope_spec_4.shape, rope_spec_4.jax_dtype),
        jnp.zeros((4, 64), jnp.int32),
        jnp.array([4], jnp.int32),
        jnp.zeros((2,), jnp.int32),
        jnp.array([0, 4], jnp.int32),
        jnp.array([0, 1, 1], jnp.int32),
        mesh,
        nope_spec_4,
        rope_spec_4,
        sm_scale=SM_SCALE,
        k_scale=0.8,
        tq_tables=tq.make_mla_latent_tables(),
    )
    assert len(kernel_calls) == 1
    assert kernel_calls[0]["k_scale"] == 1.0

    # 4. Kernel gate: tq_rope_4bit requires topk % 64 == 0 (rejects topk=32).
    nope_cache = jnp.zeros((2, 128, 128), jnp.uint32)
    rope_cache = jnp.zeros((2, 32, 128), jnp.uint32)
    q = jnp.zeros((4, 8, NOPE_DIM + ROPE_DIM), jnp.bfloat16)
    bad_topk = jnp.zeros((4, 32), jnp.int32)
    with pytest.raises(ValueError, match="multiple of 64"):
        sparse_mla.sparse_ragged_paged_attention(
            q,
            nope_cache,
            rope_cache,
            bad_topk,
            jnp.zeros((2,), jnp.int32),
            jnp.array([0, 4], jnp.int32),
            jnp.array([0, 1, 1], jnp.int32),
            sm_scale=SM_SCALE,
            k_scale=0.8,
            cache_layout=sparse_mla.SPARSECORE_CACHE_LAYOUT,
            turboquant=True,
        )


@pytest.mark.tpu_test
@pytest.mark.parametrize(
    ("query_tokens", "topk", "valid_k", "kw"),
    [
        pytest.param(16, 2048, None, dict(split_q=True), id="h64_decode_split_q"),
        pytest.param(64, 256, 200, {}, id="h64_non_split_padded"),
        pytest.param(
            64,
            2048,
            None,
            dict(split_q=True, topk_cap=512),
            id="h64_capped_split_q",
        ),
    ],
)
def test_quantmla_rope4_matches_dequantized_reference(query_tokens, topk, valid_k, kw):
    _skip_if_not_tpu()
    p = _build(
        np.random.default_rng(13),
        query_tokens=query_tokens,
        topk=topk,
        rope_4bit=True,
        rope_outlier_mult=8.0,
    )
    assert p["nope_spec"].token_bytes == 256
    assert p["rope_spec"].token_bytes == 64
    assert p["rope_spec"].tokens_per_row == 8
    hadamard = jnp.asarray(p["tables"].hadamard)
    q_nope = tq.rotate(p["q"][..., :NOPE_DIM], hadamard).astype(jnp.bfloat16)
    q_pe = tq.rotate(
        p["q"][..., NOPE_DIM:], jnp.asarray(p["rope_tables"].hadamard)
    ).astype(jnp.bfloat16)
    split_q = kw.get("split_q", False)
    call_kw = {k: v for k, v in kw.items() if k != "split_q"}
    if split_q:
        q, call_kw["q_pe"] = q_nope, q_pe
    else:
        q = jnp.concatenate([q_nope, q_pe], -1)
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
            k_scale=0.8,
            cache_layout=sparse_mla.SPARSECORE_CACHE_LAYOUT,
            turboquant=True,
            gather_and_attention_chunk_size=min(64, query_tokens),
            attention_kernel_batch_size=16,
            **call_kw,
        )
    )
    assert not bool(jnp.isnan(out).any())
    out = tq.rotate(out[..., :NOPE_DIM], hadamard)

    codes, _ = tq.quantize_mla_latent(p["latent"], p["tables"])
    norm_off = tq.MLA_TQ_ROPE4_NORM_BYTE_OFFSET
    scale_off = tq.MLA_TQ_ROPE4_SCALE_BYTE_OFFSET
    dequant_nope = tq.dequant_mla_latent_ref(
        codes, p["rope_row"][:, norm_off : norm_off + 2], p["tables"]
    )
    dequant_rope = tq.dequant_mla_rope_ref(
        p["rope_row"][:, : tq.MLA_TQ_ROPE4_BYTES],
        p["rope_row"][:, scale_off : scale_off + 2],
        p["rope_tables"],
    )
    k_dq = jnp.concatenate([dequant_nope, dequant_rope], -1)[p["topk"]]
    s_dq = jnp.einsum("thd,tkd->thk", p["q"].astype(jnp.float32), k_dq) * SM_SCALE
    if valid_k is not None:
        s_dq = jnp.where(jnp.arange(s_dq.shape[-1]) < valid_k, s_dq, -jnp.inf)
    ref_dq = jnp.einsum("thk,tkd->thd", jax.nn.softmax(s_dq, -1), k_dq)[..., :NOPE_DIM]
    assert _cos(out, ref_dq).min() > 0.999
    assert _rel_l2(out, ref_dq) < 0.03


@pytest.mark.tpu_test
@pytest.mark.parametrize("tq_prerotated", [False, True])
def test_quantmla_rope4_attention_interface(tq_prerotated: bool):
    _skip_if_not_tpu()
    p = _build(
        np.random.default_rng(17),
        query_tokens=64,
        topk=256,
        cache_tokens=512,
        rope_4bit=True,
        rope_outlier_mult=8.0,
    )
    # Zero slots 448..511 before calling sparse_mla_attention so the test proves
    # the fused KV write path populates the last 64 tokens.
    last_page = int(p["page_table"][1])
    nope_cache = p["nope"].at[last_page, (PAGE_SIZE - 64) // 2 :].set(0)
    rope_cache = p["rope"].at[last_page, (PAGE_SIZE - 64) // 8 :].set(0)

    mesh = Mesh(np.asarray(jax.devices()[:1]), ("model",))
    hadamard = jnp.asarray(p["tables"].hadamard)
    ql_nope, q_pe = p["q"][..., :NOPE_DIM], p["q"][..., NOPE_DIM:]
    if tq_prerotated:
        ql_nope = tq.rotate(ql_nope, hadamard).astype(jnp.bfloat16)
    out = attention_interface.sparse_mla_attention(
        ql_nope,
        q_pe,
        p["latent"][-64:],
        p["k_pe"][-64:],
        nope_cache,
        rope_cache,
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
        tq_prerotated=tq_prerotated,
    )[2]
    assert not bool(jnp.isnan(out).any())
    if tq_prerotated:
        out = tq.rotate(out, hadamard)
    ref_bf16 = _reference(p, p["latent"], 1.0)
    cos_bf16 = float(_cos(out, ref_bf16).mean())
    assert cos_bf16 > 0.985
