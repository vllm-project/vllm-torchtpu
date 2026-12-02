# Copyright 2026 Google LLC
# SPDX-License-Identifier: Apache-2.0
"""Interaction and CPU Pallas interpret + race-detector verification for:
1. Sparse MLA `turboquant_4bit_nc` Hadamard-folded `W_UK_T`/`W_UV` + VMEM-fused
   `q_b_proj + absorb_q_head` (`TPU_PREFILL_FUSED_QB_ABSORB=1`) across both
   standalone dense layers and 8-core (`2x2x1`) token-split MoE layers.
2. End-to-end 8-device DCP8 `turboquant_4bit_nc` Sparse MLA partial outputs +
   8-core `lse_reduce_scatter` (`TPU_DCP_MERGE_LSE_RS=1`, `T=512,1024,2048`)
   and single-LSE-AG chunked V-space merge (`T=4096`).
3. 8-core (`2x2x1`) NVFP4 MoE token-split rotated gather + reduce-scatter
   (`TPU_MOE_PREFILL_GATHER_ONCE=1`, `TPU_MOE_PREFILL_ROTATED_COLLECTIVES=1`).
"""

from __future__ import annotations

import functools
import os
import re
import subprocess
import sys
from types import SimpleNamespace
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import torch
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from jax.sharding import Mesh, NamedSharding
from jax.sharding import PartitionSpec as P
from torch.nn import Parameter

from vllm_torchtpu import envs
from vllm_torchtpu.kernels.experimental import (
    lse_reduce_scatter as lrs,
    rotated_collectives,
)
from vllm_torchtpu.kernels.experimental.fused_moe_prefill import (
    fused_moe_prefill_kernel_v2 as prefill_v2,
)
from vllm_torchtpu.kernels.mla import absorb_q as aq
from vllm_torchtpu.kernels.mla import kv_cache_utils
from vllm_torchtpu.kernels.mla.kv_cache_utils import (
    KVCacheLayout,
    KVCacheType,
    SparseMLAKVCacheSpec,
)
from vllm_torchtpu.kernels.mla.sparse import kernel as sparse_kernel
from vllm_torchtpu.kernels.mla.sparse import native_sc_gather
from vllm_torchtpu.kernels.mla.sparse import turboquant as sparse_tq
from vllm_torchtpu.kernels.quantized_matmul.util import (
    quantize_tensor as jax_quantize_tensor,
    xla_prequantized_matmul,
)
from vllm_torchtpu.layers.adapter import cp_mla_attention as cp_mla
from vllm_torchtpu.layers.adapter import moe_tp_decode as fp8_moe_decode
from vllm_torchtpu.layers.adapter import moe_tp_decode_nvfp4 as nvfp4_moe_decode
from vllm_torchtpu.layers.adapter import prefill_token_split
from vllm_torchtpu.layers.adapter.custom_ops import mla_attention_op as mla_op
from vllm_torchtpu.layers.adapter.linear_common import WEIGHT_FLIPPED_ATTR
from vllm_torchtpu.layers.adapter.turboquant_attention import get_mla_latent_tables
from vllm_torchtpu.layers.core import attention_interface
from vllm_torchtpu.layers.core import turboquant as tq

_CPU8_WORKER_ENV = "_TQ_V16_COMBINED_CPU8_WORKER"
N_RANKS = 8


def _tpu7x_info():
    return pltpu.get_tpu_info_for_chip(pltpu.ChipVersion.TPU_7X, 1)


def _install_mock_tpu7x(monkeypatch: pytest.MonkeyPatch) -> None:
    from jax._src.pallas.mosaic import tpu_info as mosaic_tpu_info

    kind = jax.devices()[0].device_kind
    if mosaic_tpu_info.chip_version_from_device_kind(kind) is None:
        monkeypatch.setitem(mosaic_tpu_info.registry, kind, _tpu7x_info)
    if hasattr(mosaic_tpu_info.get_tpu_info, "cache_clear"):
        mosaic_tpu_info.get_tpu_info.cache_clear()
    monkeypatch.setattr(pltpu, "get_tpu_info", _tpu7x_info)
    monkeypatch.setattr(mosaic_tpu_info, "get_tpu_info", _tpu7x_info)
    monkeypatch.setattr(mosaic_tpu_info, "is_tpu_device", lambda: True)
    try:
        from jax._src import tpu_info as jax_tpu_info

        if hasattr(jax_tpu_info.get_tpu_info, "cache_clear"):
            jax_tpu_info.get_tpu_info.cache_clear()
        monkeypatch.setattr(jax_tpu_info, "get_tpu_info", _tpu7x_info)
        if hasattr(jax_tpu_info, "is_tpu_device"):
            monkeypatch.setattr(jax_tpu_info, "is_tpu_device", lambda: True)
    except ImportError:
        pass


def _cpu_tpu_bitcast(x: jax.Array, dtype: Any) -> jax.Array:
    """Emulate TPU sublane-interleaved 32-bit <-> 8-bit VREG bitcast on CPU."""
    dt = jnp.dtype(dtype)
    if dt.itemsize == x.dtype.itemsize:
        return lax.bitcast_convert_type(x, dt)
    if x.dtype.itemsize == 4 and dt.itemsize == 1:
        y = lax.bitcast_convert_type(x, dt)
        return y.transpose(0, 2, 1).reshape(x.shape[0] * 4, x.shape[1])
    raise NotImplementedError((x.dtype, dt))


def _cpu_tpu_roll(x: jax.Array, shift: int, axis: int) -> jax.Array:
    """Emulate `pltpu.roll` (shift elements downward/rightward; roll(x, s) == jnp.roll(x, -s) or +s)."""
    # Note: in Mosaic `pltpu.roll(x, shift, axis=1)` places `src[..., (i + shift) % N]`
    # or `jnp.roll(x, -shift, axis=1)`? Let's verify against `rope_q_block` docstring:
    # `rot(x)[64:96] = x2 = x[96:128]` with `lo = 96`: `(64 + 96) % 128 = 32` vs `(64 - 96) % 128 = 96`!
    # So `pltpu.roll(x, shift, axis)` is `jnp.roll(x, shift, axis=axis)` (`out[i] = x[(i - shift) % 128]`)!
    return jnp.roll(x, shift, axis=axis)


class _MockRef:
    def __init__(self, arr: jax.Array):
        self._arr = arr
        self.at = self

    def __getitem__(self, idx: Any) -> Any:
        if idx is Ellipsis:
            return self._arr
        if isinstance(idx, tuple) and hasattr(idx[0], "start"):
            s0 = slice(int(idx[0].start), int(idx[0].start) + int(idx[0].size))
            return _MockRef(self._arr[s0, idx[1]])
        return _MockRef(self._arr[idx])


def _cos_sim(got: Any, want: Any) -> float:
    g = np.asarray(got, dtype=np.float64).reshape(-1)
    w = np.asarray(want, dtype=np.float64).reshape(-1)
    return float(np.dot(g, w) / (np.linalg.norm(g) * np.linalg.norm(w) + 1e-30))


def _gptj_rope_np(x: np.ndarray, cos: np.ndarray, sin: np.ndarray) -> np.ndarray:
    """Interleaved (GPT-J) RoPE on `[..., 64]` with `cos, sin` `[T, 32]`."""
    x_even = x[..., 0::2].astype(np.float32)
    x_odd = x[..., 1::2].astype(np.float32)
    c = cos[:, None, :] if x.ndim == 3 else cos
    s = sin[:, None, :] if x.ndim == 3 else sin
    out = np.empty_like(x, dtype=np.float32)
    out[..., 0::2] = x_even * c - x_odd * s
    out[..., 1::2] = x_odd * c + x_even * s
    return out


def _neox_rope_bf16_op_by_op(
    x: jnp.ndarray, cos: jnp.ndarray, sin: jnp.ndarray
) -> jnp.ndarray:
    """NeoX half-split RoPE matching TPU XLA's bf16 op-by-op rounding."""
    xf = x.astype(jnp.float32)
    x1, x2 = xf[..., :32], xf[..., 32:64]
    c = cos[:, None, :] if x.ndim == 3 else cos
    s = sin[:, None, :] if x.ndim == 3 else sin
    o1 = (x1 * c).astype(jnp.bfloat16).astype(jnp.float32) - (x2 * s).astype(
        jnp.bfloat16
    ).astype(jnp.float32)
    o2 = (x2 * c).astype(jnp.bfloat16).astype(jnp.float32) + (x1 * s).astype(
        jnp.bfloat16
    ).astype(jnp.float32)
    return jnp.concatenate([o1, o2], axis=-1).astype(jnp.bfloat16)


@pytest.fixture(scope="module")
def _cpu8_worker_run(request: pytest.FixtureRequest) -> bool:
    """Spawn an isolated 8-CPU-device pytest worker when invoked on 1 device."""
    if os.environ.get(_CPU8_WORKER_ENV) == "1" or len(jax.devices("cpu")) >= N_RANKS:
        return True
    targets = [
        f"{__file__}::{item.nodeid.split('::', 1)[1]}"
        for item in request.session.items
        if item.path == request.path and "_cpu8_worker_run" in item.fixturenames
    ]
    assert targets
    flags = re.sub(
        r"--xla_force_host_platform_device_count=\S+",
        "",
        os.environ.get("XLA_FLAGS", ""),
    ).strip()
    env = dict(
        os.environ,
        PYTHONDONTWRITEBYTECODE="1",
        JAX_PLATFORMS="cpu",
        XLA_FLAGS=f"{flags} --xla_force_host_platform_device_count={N_RANKS}".strip(),
    )
    env[_CPU8_WORKER_ENV] = "1"
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-p",
            "no:cacheprovider",
            "-o",
            "addopts=",
            "-q",
            "--tb=short",
            *targets,
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=900,
    )
    if proc.returncode != 0:
        pytest.fail(
            f"8-CPU-device subprocess failed (exit {proc.returncode}):\n"
            f"{proc.stdout[-4000:]}\n{proc.stderr[-4000:]}"
        )
    return False


# --------------------------------------------------------------------------- #
# 1. Weight-load ordering & Hadamard W_UK_T / W_UV + fused_qb_absorb parity
# --------------------------------------------------------------------------- #


def test_sparse_mla_kernel_imports_standalone_without_layers_cycle():
    """Importing `vllm_torchtpu.kernels.mla.sparse.kernel` in a fresh Python
    interpreter before `vllm_torchtpu.layers` must not trigger a circular import
    through `layers/__init__.py -> attention -> attention_interface`."""
    code = (
        "import vllm_torchtpu.kernels.mla.sparse.kernel as k; "
        "assert hasattr(k, 'sparse_ragged_paged_attention'); "
        "assert k._nope_words_and_packing(turboquant=True, sparsecore_layout=True) == (64, 2)"
    )
    res = subprocess.run(
        [sys.executable, "-c", code],
        env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert res.returncode == 0, f"{res.stdout}\n{res.stderr}"


def test_process_weights_hadamard_folding_before_dcp_qrep_and_rope_permute(
    monkeypatch: pytest.MonkeyPatch,
):
    """Verify VllmTPUMLAAttention.process_weights_after_loading folds H_512 into
    W_UK_T and W_UV BEFORE gathering W_UK_T_dcp_qrep and W_UV_dcp_qrep, and runs
    permute_rope_to_half_split AFTER, leaving q_b_proj's nope columns untouched
    so _w_uk_t_for_absorb hands fused_qb_absorb the post-Hadamard W_UK_T_dcp_qrep."""
    monkeypatch.setattr(envs, "TPU_DCP_MLA_UV_BEFORE_MERGE", True)
    monkeypatch.setattr(mla_op, "should_quantize_on_load", lambda prefix: False)
    # Route torch.device("tpu") to cpu for unit testing weight processing on CPU.
    orig_device = torch.device
    monkeypatch.setattr(
        mla_op.torch,
        "device",
        lambda spec: orig_device("cpu") if spec == "tpu" else orig_device(spec),
    )

    g = torch.Generator().manual_seed(101)
    local_heads = 8
    dcp_size = 8
    total_heads = local_heads * dcp_size
    nope_dim, rope_dim, kv_lora, v_dim, q_lora = 192, 64, 512, 256, 256
    head_dim = nope_dim + rope_dim

    w_uk_orig_ranks = [
        torch.randn(local_heads, nope_dim, kv_lora, generator=g, dtype=torch.bfloat16)
        * 0.05
        for _ in range(dcp_size)
    ]
    w_uv_orig_ranks = [
        torch.randn(local_heads, kv_lora, v_dim, generator=g, dtype=torch.bfloat16)
        * 0.05
        for _ in range(dcp_size)
    ]

    h_torch = torch.from_numpy(get_mla_latent_tables().hadamard).to(torch.float32)
    expected_uk_ranks = [
        torch.matmul(w.float(), h_torch).to(torch.bfloat16) for w in w_uk_orig_ranks
    ]
    expected_uv_ranks = [
        torch.matmul(h_torch, w.float()).to(torch.bfloat16) for w in w_uv_orig_ranks
    ]

    class _FakeDCPGroup:
        world_size = dcp_size

        def all_gather(self, t: torch.Tensor, dim: int = 0) -> torch.Tensor:
            # Verify rank 0's tensor arriving at all_gather is ALREADY Hadamard-rotated!
            if t.shape == (local_heads, nope_dim, kv_lora):
                assert torch.equal(t, expected_uk_ranks[0])
                return torch.cat(expected_uk_ranks, dim=dim)
            if t.shape == (local_heads, kv_lora, v_dim):
                assert torch.equal(t, expected_uv_ranks[0])
                return torch.cat(expected_uv_ranks, dim=dim)
            raise AssertionError(f"Unexpected all_gather shape: {t.shape}")

    monkeypatch.setattr(mla_op, "get_dcp_group", lambda: _FakeDCPGroup())

    # Mock upstream MLAAttention.process_weights_after_loading to populate rank 0's
    # unrotated W_UK_T and W_UV, as upstream extracts them from kv_b_proj.
    def fake_super_process(self_attn: Any, act_dtype: torch.dtype) -> None:
        self_attn.W_UK_T = Parameter(w_uk_orig_ranks[0].clone(), requires_grad=False)
        self_attn.W_UV = Parameter(w_uv_orig_ranks[0].clone(), requires_grad=False)

    monkeypatch.setattr(
        mla_op.MLAAttention, "process_weights_after_loading", fake_super_process
    )

    attn = object.__new__(mla_op.VllmTPUMLAAttention)
    torch.nn.Module.__init__(attn)
    attn.prefix = "model.layers.3.self_attn.attn"
    attn.layer_name = attn.prefix
    attn.use_sparse = True
    attn.indexer = None
    attn.topk_indices_buffer = torch.zeros((4, 64), dtype=torch.int32)
    attn.kv_cache_dtype = "turboquant_4bit_nc"
    attn.dcp_q_replicate = True
    attn.kv_b_proj = torch.nn.Module()
    attn.impl = SimpleNamespace(
        dcp_size=dcp_size,
        dcp_interleave_size=4,
        _get_kv_scales=lambda layer: (None, 1.0, None),
        _build_mla_op=lambda *a, **kw: "mla_op",
        _build_sparse_mla_op=lambda *a, **kw: "sparse_op",
        _build_sparse_mla_dcp_op=lambda *a, **kw: ("dcp_op", kw),
    )

    # Set up wrapper with flipped FP8 q_b_proj and fused_qkv_a_proj to verify
    # post_load_hooks ordering and channel permutation invariance on q_nope.
    q_b_proj = torch.nn.Module()
    setattr(q_b_proj, WEIGHT_FLIPPED_ATTR, True)
    w_qb_raw = torch.randn(q_lora, total_heads * head_dim, generator=g).to(
        torch.float8_e4m3fn
    )
    s_qb_raw = torch.rand(total_heads * head_dim, generator=g, dtype=torch.float32)
    q_b_proj.register_parameter("weight", Parameter(w_qb_raw.clone(), False))
    q_b_proj.register_parameter("weight_scale", Parameter(s_qb_raw.clone(), False))

    qkv_a_proj = torch.nn.Module()
    setattr(qkv_a_proj, WEIGHT_FLIPPED_ATTR, True)
    qkv_cols = q_lora + kv_lora + rope_dim
    w_qkva_raw = torch.randn(512, qkv_cols, generator=g).to(torch.float8_e4m3fn)
    s_qkva_raw = torch.rand(qkv_cols, generator=g, dtype=torch.float32)
    qkv_a_proj.register_parameter("weight", Parameter(w_qkva_raw.clone(), False))
    qkv_a_proj.register_parameter("weight_scale", Parameter(s_qkva_raw.clone(), False))

    wrapper = object.__new__(mla_op.VllmTPUMultiHeadLatentAttentionWrapper)
    torch.nn.Module.__init__(wrapper)
    wrapper.num_heads = local_heads
    wrapper.dcp_group_size = dcp_size
    wrapper.dcp_q_replicate = True
    wrapper.qk_nope_head_dim = nope_dim
    wrapper.qk_rope_head_dim = rope_dim
    wrapper.qk_head_dim = head_dim
    wrapper.q_lora_rank = q_lora
    wrapper.kv_lora_rank = kv_lora
    wrapper.q_b_proj = q_b_proj
    wrapper.fused_qkv_a_proj = qkv_a_proj
    wrapper.kimi_preprocess = None
    wrapper._rope_neox_permuted = False
    wrapper.mla_attn = attn

    hook_order: list[bool] = []

    def recorded_hook() -> None:
        # At hook execution time, W_UK_T_dcp_qrep MUST already hold the rotated weights.
        hook_order.append(
            attn._tq_weights_rotated and attn.W_UK_T_dcp_qrep is not None
        )
        wrapper.permute_rope_to_half_split()

    attn.post_load_hooks = [recorded_hook]
    attn.process_weights_after_loading(torch.bfloat16)

    assert hook_order == [True]
    assert attn._tq_weights_rotated is True
    assert wrapper._rope_neox_permuted is True

    w_uk_absorb = mla_op._w_uk_t_for_absorb(attn, dcp_q_replicate=True)
    assert w_uk_absorb is attn.W_UK_T_dcp_qrep
    assert torch.equal(w_uk_absorb, torch.cat(expected_uk_ranks, dim=0))
    assert torch.equal(attn.W_UV_dcp_qrep, torch.cat(expected_uv_ranks, dim=0))

    # Every head's [0:192] q_nope columns in q_b_proj must be 100% untouched by
    # permute_rope_to_half_split, while [192:256] are permuted to [evens, odds].
    w_qb_after = q_b_proj.weight.view(torch.uint8).reshape(q_lora, total_heads, head_dim)
    w_qb_before = w_qb_raw.view(torch.uint8).reshape(q_lora, total_heads, head_dim)
    assert torch.equal(w_qb_after[:, :, :nope_dim], w_qb_before[:, :, :nope_dim])
    expected_pe = torch.cat(
        [
            w_qb_before[:, :, nope_dim : head_dim : 2],
            w_qb_before[:, :, nope_dim + 1 : head_dim : 2],
        ],
        dim=-1,
    )
    assert torch.equal(w_qb_after[:, :, nope_dim:], expected_pe)


def test_standalone_fused_qb_absorb_and_turboquant_mla_pallas_interpret(
    monkeypatch: pytest.MonkeyPatch,
):
    """Explicit CPU Pallas `interpret` + `detect_races=True` parity test for
    standalone dense prefill layers (`_standalone_fused_qb_absorb_jax`) combined
    with `turboquant_4bit_nc` Hadamard-folded `W_UK_T`/`W_UV` and in-kernel
    `rope_q_block` (`pe_narrow=True`)."""
    from jax._src.pallas.mosaic.interpret import interpret_pallas_call

    _install_mock_tpu7x(monkeypatch)
    pallas_call = (
        pl.pallas_call.func if hasattr(pl.pallas_call, "func") else pl.pallas_call
    )
    monkeypatch.setattr(
        pl,
        "pallas_call",
        functools.partial(
            pallas_call, interpret=pltpu.InterpretParams(detect_races=True)
        ),
    )

    tokens = 256
    q_dim = 256
    heads = 8
    nope_dim, rope_dim, head_dim = 192, 64, 256
    kv_lora = 512
    v_dim = 256
    bkv_sz = 64
    kv_len_val = 52
    k_scale = 0.85
    sm_scale = (kv_lora + rope_dim) ** -0.5

    rng = np.random.default_rng(2026)
    tables = tq.make_mla_latent_tables()
    h_mat = jnp.asarray(tables.hadamard, dtype=jnp.float32)

    q_c = jnp.asarray(rng.standard_normal((tokens, q_dim)) * 0.25, jnp.bfloat16)
    w_qb_orig_f32 = jnp.asarray(
        rng.standard_normal((q_dim, heads * head_dim)) * 0.06, jnp.float32
    )
    w_qb_orig, s_qb_orig = jax_quantize_tensor(w_qb_orig_f32, jnp.float8_e4m3fn, dim=0)
    s_qb_orig = s_qb_orig.reshape(-1)

    # Permute q_b_proj's RoPE columns [192:256] per head to NeoX half-split order.
    perm_idx = mla_op.mla_rope_output_index(
        heads * head_dim, rope_dim, period=head_dim, offset=nope_dim, count=heads
    ).numpy()
    w_qb_perm = lax.bitcast_convert_type(
        lax.bitcast_convert_type(w_qb_orig, jnp.uint8)[:, perm_idx], jnp.float8_e4m3fn
    )
    s_qb_perm = s_qb_orig[perm_idx]

    w_uk_orig = jnp.asarray(
        rng.standard_normal((heads, nope_dim, kv_lora)) * 0.05, jnp.bfloat16
    )
    w_uv_orig = jnp.asarray(
        rng.standard_normal((heads, kv_lora, v_dim)) * 0.05, jnp.bfloat16
    )
    w_uk_rot = jnp.einsum(
        "hqd,de->hqe", w_uk_orig.astype(jnp.float32), h_mat
    ).astype(jnp.bfloat16)
    w_uv_rot = jnp.einsum(
        "de,hev->hdv", h_mat, w_uv_orig.astype(jnp.float32)
    ).astype(jnp.bfloat16)

    # 1. Run Pallas `_standalone_fused_qb_absorb_jax` with race detection!
    pltpu.reset_tpu_interpret_mode_state()
    ql_nope_fused, q_pe_tail_fused = jax.block_until_ready(
        jax.jit(mla_op._standalone_fused_qb_absorb_jax)(
            q_c, w_qb_perm, s_qb_perm, w_uk_rot
        )
    )
    if jax.device_count() == 1:
        assert not interpret_pallas_call.races.races_found

    # 2. Unfused `q_b_proj + absorb_q_head` on post-Hadamard `w_uk_rot`: bit-identical!
    q_q, q_s = jax_quantize_tensor(q_c, jnp.float8_e4m3fn)
    q_proj_perm = xla_prequantized_matmul(
        q_q, q_s, w_qb_perm, s_qb_perm, jnp.bfloat16
    )
    pltpu.reset_tpu_interpret_mode_state()
    ql_nope_unfused, q_pe_tail_unfused = jax.block_until_ready(
        aq.absorb_q_head(q_proj_perm, w_uk_rot)
    )
    if jax.device_count() == 1:
        assert not interpret_pallas_call.races.races_found

    np.testing.assert_array_equal(
        np.asarray(ql_nope_fused).view(np.uint16),
        np.asarray(ql_nope_unfused).view(np.uint16),
    )
    np.testing.assert_array_equal(
        np.asarray(q_pe_tail_fused).view(np.uint16),
        np.asarray(q_pe_tail_unfused).view(np.uint16),
    )

    # 3. Feed both fused 128-lane `q_pe_tail_fused` (`pe_narrow=True`) and unfused
    #    256-lane `q_proj_perm.reshape(T, H, 256)` into `rope_q_block` + `tq_split_entry`
    #    and compare against unpermuted GPT-J + unrotated `w_uk_orig` + `_tq_rotate`!
    monkeypatch.setattr(sparse_tq.pltpu, "bitcast", _cpu_tpu_bitcast)
    monkeypatch.setattr(
        sparse_tq.pl, "reciprocal", lambda x, approx=True: jnp.reciprocal(x)
    )
    monkeypatch.setattr(sparse_kernel.pltpu, "roll", _cpu_tpu_roll)

    angles = rng.uniform(-1.0, 1.0, size=(tokens, 32)).astype(np.float32)
    cos = jnp.asarray(np.cos(angles), jnp.bfloat16).astype(jnp.float32)
    sin = jnp.asarray(np.sin(angles), jnp.bfloat16).astype(jnp.float32)
    # Build mla_q_rope_table: row 0 = [cos]*4, row 1 = [-sin, sin, -sin, sin].
    c_row = jnp.concatenate([cos, cos, cos, cos], axis=-1)
    s_row = jnp.concatenate([-sin, sin, -sin, sin], axis=-1)
    q_rope_table = jnp.stack([c_row, s_row], axis=1)

    latent_kv = jnp.asarray(rng.standard_normal((bkv_sz, kv_lora)) * 0.5, jnp.bfloat16)
    k_pe_raw = rng.standard_normal((bkv_sz, rope_dim)).astype(np.float32) * 0.3
    k_pe_gptj = _gptj_rope_np(
        k_pe_raw, np.asarray(cos[:bkv_sz]), np.asarray(sin[:bkv_sz])
    )
    perm_pe = mla_op.mla_rope_half_split_perm(rope_dim).numpy()
    k_pe_neox = jnp.asarray(k_pe_gptj[:, perm_pe] / k_scale, jnp.float32).astype(
        jnp.float8_e4m3fn
    )
    k_pe_gptj_fp8 = jnp.asarray(k_pe_gptj / k_scale, jnp.float32).astype(
        jnp.float8_e4m3fn
    )

    def pack_sc_tile(lat: jax.Array, pe_fp8: jax.Array):
        codes, rope_r = attention_interface._tq_pack_sparse_mla_latent(
            lat, pe_fp8, tables
        )
        nw = kv_cache_utils.pack_tokens(codes, 256)
        rw = kv_cache_utils.pack_tokens(rope_r, 128)
        low_16 = jnp.uint32(0x0000FFFF)
        npairs = [
            jnp.concatenate(
                native_sc_gather._delta_swap(nw[i : i + 1], nw[i + 1 : i + 2], 16, low_16),
                axis=-1,
            )
            for i in range(0, bkv_sz, 2)
        ]
        rquads = [
            jnp.concatenate(
                native_sc_gather.transpose_quad([rw[i + j : i + j + 1] for j in range(4)]),
                axis=-1,
            )
            for i in range(0, bkv_sz, 4)
        ]
        return _MockRef(jnp.concatenate(npairs, 0)), _MockRef(jnp.concatenate(rquads, 0))

    nope_tile_neox, rope_tile_neox = pack_sc_tile(latent_kv, k_pe_neox)
    nope_tile_gptj, rope_tile_gptj = pack_sc_tile(latent_kv, k_pe_gptj_fp8)

    # Check sample tokens across the batch.
    q_proj_orig = xla_prequantized_matmul(
        q_q, q_s, w_qb_orig, s_qb_orig, jnp.bfloat16
    ).reshape(tokens, heads, head_dim)
    q_proj_perm_3d = q_proj_perm.reshape(tokens, heads, head_dim)

    for tok_idx in (0, 37, 129, 255):
        # Fused path (`pe_narrow=True` 128-lane tail):
        q_pe_128_fused = sparse_kernel.rope_q_block(
            q_pe_tail_fused[tok_idx], q_rope_table[tok_idx]
        )
        # Unfused path (256-lane raw head sliced at 128:256):
        q_pe_128_unfused = sparse_kernel.rope_q_block(
            q_proj_perm_3d[tok_idx, :, 128:256], q_rope_table[tok_idx]
        )
        np.testing.assert_array_equal(
            np.asarray(q_pe_128_fused).view(np.uint16),
            np.asarray(q_pe_128_unfused).view(np.uint16),
        )
        # Also verify `rope_q_block` matches explicit NeoX RoPE bit-for-bit!
        want_neox_pe = _neox_rope_bf16_op_by_op(
            q_proj_perm_3d[tok_idx, :, nope_dim:],
            cos[tok_idx],
            sin[tok_idx],
        )
        np.testing.assert_array_equal(
            np.asarray(q_pe_128_fused[:, :64]).view(np.uint16),
            np.asarray(want_neox_pe).view(np.uint16),
        )

        out_fused, l_fused, m_fused = sparse_tq.tq_split_entry(
            nope_tile_neox,
            rope_tile_neox,
            ql_nope_fused[tok_idx],
            q_pe_128_fused,
            jnp.int32(kv_len_val),
            bkv_sz=bkv_sz,
            rope_scale=k_scale,
            sm_scale=sm_scale,
            q_dtype=jnp.bfloat16,
            o_dim=kv_lora,
        )
        out_unfused, l_unfused, m_unfused = sparse_tq.tq_split_entry(
            nope_tile_neox,
            rope_tile_neox,
            ql_nope_unfused[tok_idx],
            q_pe_128_unfused,
            jnp.int32(kv_len_val),
            bkv_sz=bkv_sz,
            rope_scale=k_scale,
            sm_scale=sm_scale,
            q_dtype=jnp.bfloat16,
            o_dim=kv_lora,
        )
        np.testing.assert_array_equal(
            np.asarray(out_fused).view(np.uint16),
            np.asarray(out_unfused).view(np.uint16),
        )
        np.testing.assert_array_equal(np.asarray(l_fused), np.asarray(l_unfused))
        np.testing.assert_array_equal(np.asarray(m_fused), np.asarray(m_unfused))

        # Compare V-projected output against unpermuted GPT-J + unrotated W_UK_T/W_UV
        # + explicit runtime `_tq_rotate`!
        ql_unrot = jnp.einsum(
            "hd,hdk->hk",
            q_proj_orig[tok_idx, :, :nope_dim].astype(jnp.float32),
            w_uk_orig.astype(jnp.float32),
        ).astype(jnp.bfloat16)
        ql_runtime_rot = attention_interface._tq_rotate(ql_unrot[None], tables)[0]
        q_pe_gptj = jnp.asarray(
            _gptj_rope_np(
                np.asarray(q_proj_orig[tok_idx, :, nope_dim:], np.float32),
                np.asarray(cos[tok_idx]),
                np.asarray(sin[tok_idx]),
            ),
            jnp.bfloat16,
        )
        q_pe_gptj_128 = jnp.pad(q_pe_gptj, ((0, 0), (0, 64)))
        out_rt, _, _ = sparse_tq.tq_split_entry(
            nope_tile_gptj,
            rope_tile_gptj,
            ql_runtime_rot,
            q_pe_gptj_128,
            jnp.int32(kv_len_val),
            bkv_sz=bkv_sz,
            rope_scale=k_scale,
            sm_scale=sm_scale,
            q_dtype=jnp.bfloat16,
            o_dim=kv_lora,
        )
        out_rt_unrot = attention_interface._tq_rotate(out_rt[None], tables)[0]
        v_fused = jnp.einsum(
            "hd,hdv->hv", out_fused.astype(jnp.float32), w_uv_rot.astype(jnp.float32)
        )
        v_ref = jnp.einsum(
            "hd,hdv->hv", out_rt_unrot.astype(jnp.float32), w_uv_orig.astype(jnp.float32)
        )
        assert _cos_sim(v_fused, v_ref) > 0.9999


# --------------------------------------------------------------------------- #
# 2. DCP8 TurboQuant V-space merge & single-LSE-AG gate / 4096-token parity
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("min_tokens", [1024, 512])
def test_cp_mla_vspace_and_lse_rs_gates_with_turboquant_prefill_env(
    monkeypatch: pytest.MonkeyPatch, min_tokens: int
):
    """Verify `vspace_fused_applies`, `_merge_chunks`, `_lse_gathered_once`, and
    `lse_rs_applies` across `T = 512, 1024, 2048, 4096` on DCP8 under the combined
    v16 prefill switches, plus 4096-token single-LSE-AG V-space numerical parity
    on Hadamard-rotated `turboquant_4bit_nc` partials."""
    dcp_size = 8
    heads = 64
    local_heads = heads // dcp_size
    kv_lora = 512
    v_dim = 256

    for k, val in {
        "TPU_DCP_MLA_UV_BEFORE_MERGE": True,
        "TPU_DCP_MLA_UV_BEFORE_MERGE_MIN_TOKENS": min_tokens,
        "TPU_DCP_MERGE_VSPACE_FUSED": True,
        "TPU_DCP_MERGE_VSPACE_FUSED_UNCHUNKED": False,
        "TPU_DCP_LSE_MERGE_A2A": True,
        "TPU_DCP_LSE_MERGE_A2A_MAX_TOKENS": 32,
        "TPU_DCP_MERGE_CHUNKED": 8,
        "TPU_DCP_MERGE_CHUNKED_MIN_TOKENS": min_tokens,
        "TPU_DCP_MERGE_CHUNKED_LSE_AG": True,
        "TPU_DCP_MERGE_CHUNKED_LSE_AG_MAX_TOKENS": 4096,
        "TPU_DCP_MERGE_CHUNKED_SMALL": 2,
        "TPU_DCP_MERGE_CHUNKED_SMALL_MAX_TOKENS": 2048,
        "TPU_DCP_MERGE_RS_BF16": 1,
        "TPU_DCP_RS_OUT_PRECISION": True,
        "TPU_DCP_MERGE_LSE_RS": True,
        "TPU_DCP_MERGE_LSE_RS_MAX_TOKENS": 2048,
        "TPU_DCP_MLA_MERGE_PIECES": 0,
    }.items():
        monkeypatch.setattr(cp_mla.envs, k, val, raising=False)

    monkeypatch.setattr(cp_mla, "_LSE_RS_OPS", {False: "plain_op", True: "scaled_op"})
    monkeypatch.setattr(cp_mla, "_LSE_RS_WORLD", dcp_size)
    monkeypatch.setattr(
        cp_mla, "get_dcp_group", lambda: SimpleNamespace(world_size=dcp_size)
    )

    for tok in (512, 1024, 2048):
        if min_tokens == 1024 and tok == 512:
            assert cp_mla._merge_chunks(tok) == 1
            assert not cp_mla.vspace_fused_applies(
                tok, True, num_heads=heads, vdim=v_dim
            )
        else:
            chunks = cp_mla._merge_chunks(tok)
            assert chunks == 2
            assert cp_mla.vspace_fused_applies(tok, True, num_heads=heads, vdim=v_dim)
            assert cp_mla.lse_rs_applies(
                tok, chunks, heads, kv_lora, v_dim, w_bytes=2
            )

    # T = 4096: yields lse_rs (`4096 > 2048` and `chunks == 8 > 4`) to chunked
    # V-space merge with a single up-front LSE all-gather (`_lse_gathered_once`).
    assert cp_mla._lse_gathered_once(4096) is True
    assert cp_mla._merge_chunks(4096) == 8
    assert cp_mla.vspace_fused_applies(4096, True, num_heads=heads, vdim=v_dim) is True
    assert cp_mla.lse_rs_applies(4096, 8, heads, kv_lora, v_dim, w_bytes=2) is False

    # Verify T = 4096 numerical parity on Hadamard-rotated partials + (H @ W_UV)
    # and confirm exactly 1 LSE all-gather per rank (vs 8 without LSE_AG_MAX=4096)!
    rng = np.random.default_rng(4096)
    h_np = get_mla_latent_tables().hadamard.astype(np.float32)
    t_big = 4096
    # Use 8 heads (1/rank) for fast host bmm across all 8 ranks at T=4096 while
    # testing exact chunk=8 single-LSE-AG arithmetic and empty-rank `-inf` masking.
    h_fast, local_fast, v_fast = 8, 1, 64
    orig_partials = rng.standard_normal((dcp_size, t_big, h_fast, kv_lora)).astype(
        np.float32
    ) * 0.2
    rot_partials = torch.from_numpy(orig_partials @ h_np).to(torch.bfloat16)
    # Poison rank 0, rows 0..3 with NaN and LSE = -inf (empty DCP shard!).
    rot_partials[0, :4] = float("nan")
    lses = torch.from_numpy(
        (rng.standard_normal((dcp_size, t_big, h_fast)) * 2.5).astype(np.float32)
    )
    lses[0, :4] = float("-inf")

    w_uv_orig = (rng.standard_normal((h_fast, kv_lora, v_fast)) * 0.05).astype(
        np.float32
    )
    w_uv_rot = torch.from_numpy(
        np.einsum("dc,hcv->hdv", h_np, w_uv_orig)
    ).to(torch.bfloat16)

    ag_calls = [0] * dcp_size
    rs_calls = [0] * dcp_size

    for rank in range(dcp_size):

        class _RankGroup:
            world_size = dcp_size
            rank_in_group = rank

            def all_gather(self, tensor: torch.Tensor, dim: int = 0) -> torch.Tensor:
                ag_calls[rank] += 1
                assert tensor.shape == (1, t_big, h_fast)
                return lses.clone()

            def reduce_scatter(
                self, tensor: torch.Tensor, dim: int = 0
            ) -> torch.Tensor:
                idx = rs_calls[rank]
                rs_calls[rank] += 1
                step = t_big // 8
                sl = slice(idx * step, (idx + 1) * step)
                merged_l = torch.logsumexp(lses[:, sl], dim=0)
                acc = torch.zeros(
                    (h_fast, step, v_fast), dtype=torch.bfloat16
                )
                for r in range(dcp_size):
                    w_r = torch.exp(lses[r, sl] - merged_l).transpose(0, 1).unsqueeze(-1)
                    v_r = torch.bmm(
                        rot_partials[r, sl].transpose(0, 1).float(),
                        w_uv_rot.float(),
                    )
                    op_r = torch.where(w_r > 0, v_r * w_r, torch.zeros_like(v_r)).to(
                        torch.bfloat16
                    )
                    if r == rank:
                        torch.testing.assert_close(tensor, op_r, rtol=0, atol=0)
                    acc = (acc.float() + op_r.float()).to(torch.bfloat16)
                return acc[rank * local_fast : (rank + 1) * local_fast]

        monkeypatch.setattr(cp_mla, "get_dcp_group", lambda g=_RankGroup(): g)
        monkeypatch.setattr(cp_mla, "_retain_rank", lambda x: x)
        got_rank = cp_mla.merge_lse_partials_scatter_heads_vspace(
            rot_partials[rank], lses[rank], w_uv_rot, None, wire_dtype=torch.bfloat16
        )
        assert got_rank.shape == (t_big, local_fast, v_fast)
        assert ag_calls[rank] == 1
        assert rs_calls[rank] == 8

        # Golden in unrotated basis:
        merged_all = torch.logsumexp(lses.double(), dim=0)
        w_all = torch.exp(lses.double() - merged_all).nan_to_num(0.0).numpy()
        lat_gold = np.einsum(
            "dth,dthc->thc", w_all[:, :, rank : rank + 1], orig_partials[:, :, rank : rank + 1]
        )
        v_gold = np.einsum(
            "thc,hcv->thv", lat_gold, w_uv_orig[rank : rank + 1].astype(np.float64)
        )
        assert not torch.isnan(got_rank).any()
        assert _cos_sim(got_rank.float().numpy(), v_gold) > 0.9999


# --------------------------------------------------------------------------- #
# 3. 8-Host-Device Pallas `interpret` + `detect_races=True` End-to-End Suites
# --------------------------------------------------------------------------- #


def _places8():
    return [((x, y, 0), c) for x in range(2) for y in range(2) for c in range(2)]


def test_8core_split_fused_qb_absorb_and_dcp8_turboquant_lse_rs_end_to_end(
    _cpu8_worker_run: bool,
    monkeypatch: pytest.MonkeyPatch,
):
    """End-to-end 8-virtual-CPU-device (`2x2x1`) Pallas `interpret` +
    `detect_races=True` test exercising simultaneously:
      1. 8-core rotated FP8 latent gather + VMEM-fused `q_b_proj + absorb_q_head`
         (`quantized_gather_absorb_fn`) with `turboquant_4bit_nc` Hadamard-folded
         `W_UK_T_dcp_qrep` (`[64, 192, 512]`) and NeoX-permuted `q_b_proj`.
      2. 8-rank DCP interleaved `turboquant_4bit_nc` SparseCore KV cache scatter,
         pair delta-swap + SWAR FP8 nibble unpack, RoPE+norm quad transpose,
         in-kernel `rope_q_block` (`pe_narrow=True` on the 128-lane `q_pe` tail),
         and `tq_split_entry` attention producing `[8, 512, 64, 512]` bf16 partials
         and `[8, 512, 64]` f32 LSEs (including empty ranks with `-inf` LSE and NaN).
      3. 8-core rotated `lse_matmul_reduce_scatter_chunks` (`chunks=2`,
         `chunk_tokens=256`, `detect_races=True`) with Hadamard-folded
         `W_UV_dcp_qrep` (`[64, 512, 256]`) vs both float64 softmax merge ULPs
         and single-rank original-basis golden MLA attention!"""
    if not _cpu8_worker_run:
        return
    from jax._src.pallas.mosaic.interpret import interpret_pallas_call

    _install_mock_tpu7x(monkeypatch)
    pallas_call = (
        pl.pallas_call.func if hasattr(pl.pallas_call, "func") else pl.pallas_call
    )
    monkeypatch.setattr(
        pl,
        "pallas_call",
        functools.partial(
            pallas_call, interpret=pltpu.InterpretParams(detect_races=True)
        ),
    )
    orig_bitcast = pltpu.bitcast
    orig_roll = pltpu.roll
    monkeypatch.setattr(sparse_tq.pltpu, "bitcast", _cpu_tpu_bitcast)
    monkeypatch.setattr(
        sparse_tq.pl, "reciprocal", lambda x, approx=True: jnp.reciprocal(x)
    )
    monkeypatch.setattr(sparse_kernel.pltpu, "roll", _cpu_tpu_roll)

    devs = sorted(jax.devices("cpu"), key=lambda d: d.id)[:N_RANKS]
    mesh8 = Mesh(np.asarray(devs), ("d",))
    dcp_mesh8 = Mesh(np.asarray(devs).reshape(1, N_RANKS), ("lane", "dcp"))
    places = _places8()

    tokens = 512
    rows_per_core = tokens // N_RANKS
    q_dim = 256
    rest_dim = 576  # kv_c_normed (512) + k_pe (64)
    heads = 64
    nope_dim, rope_dim, head_dim = 192, 64, 256
    kv_lora = 512
    v_dim = 256
    sm_scale = (kv_lora + rope_dim) ** -0.5
    k_scale = 0.85

    rng = np.random.default_rng(20261121)
    tables = tq.make_mla_latent_tables()
    h_mat = jnp.asarray(tables.hadamard, dtype=jnp.float32)

    # --- Step 1: 8-core `quantized_gather_absorb_fn` with Hadamard `W_UK_T` ---
    q_local = jnp.asarray(
        rng.standard_normal((N_RANKS * rows_per_core, q_dim)) * 0.25, jnp.bfloat16
    )
    rest_local = jnp.asarray(
        rng.standard_normal((N_RANKS * rows_per_core, rest_dim)) * 0.3, jnp.bfloat16
    )
    w_qb_orig_f32 = jnp.asarray(
        rng.standard_normal((q_dim, heads * head_dim)) * 0.06, jnp.float32
    )
    w_qb_orig, s_qb_orig = jax_quantize_tensor(w_qb_orig_f32, jnp.float8_e4m3fn, dim=0)
    s_qb_orig = s_qb_orig.reshape(-1)
    perm_idx = mla_op.mla_rope_output_index(
        heads * head_dim, rope_dim, period=head_dim, offset=nope_dim, count=heads
    ).numpy()
    w_qb_perm = lax.bitcast_convert_type(
        lax.bitcast_convert_type(w_qb_orig, jnp.uint8)[:, perm_idx], jnp.float8_e4m3fn
    )
    s_qb_perm = s_qb_orig[perm_idx]

    w_idx, s_idx = jax_quantize_tensor(
        jnp.asarray(rng.standard_normal((q_dim, 256)) * 0.05, jnp.float32),
        jnp.float8_e4m3fn,
        dim=0,
    )
    s_idx = s_idx.reshape(-1)

    w_uk_orig = jnp.asarray(
        rng.standard_normal((heads, nope_dim, kv_lora)) * 0.05, jnp.bfloat16
    )
    w_uv_orig = jnp.asarray(
        rng.standard_normal((heads, kv_lora, v_dim)) * 0.05, jnp.bfloat16
    )
    w_uk_rot = jnp.einsum(
        "hqd,de->hqe", w_uk_orig.astype(jnp.float32), h_mat
    ).astype(jnp.bfloat16)
    w_uv_rot = jnp.einsum(
        "de,hev->hdv", h_mat, w_uv_orig.astype(jnp.float32)
    ).astype(jnp.bfloat16)

    def rep(a: jax.Array) -> jax.Array:
        return jnp.tile(a, (N_RANKS,) + (1,) * (a.ndim - 1))

    rank_col = jnp.arange(N_RANKS, dtype=jnp.int32).reshape(N_RANKS, 1)
    absorb_fn, _, _, _, _ = prefill_token_split.quantized_gather_absorb_fn(
        mesh8, places, projections=2, prequant_gather=True
    )
    plain_fn, _, _ = prefill_token_split.quantized_gather_fn(
        mesh8, places, projections=2
    )

    pltpu.reset_tpu_interpret_mode_state()
    ql_nope_sharded, q_pe_tail_sharded, q_idx_sharded, rest_sharded = (
        jax.block_until_ready(
            jax.jit(absorb_fn)(
                q_local,
                rest_local,
                rep(w_qb_perm),
                rep(s_qb_perm),
                rep(w_idx),
                rep(s_idx),
                rep(w_uk_rot),
                rank_col,
            )
        )
    )
    assert not interpret_pallas_call.races.races_found

    pltpu.reset_tpu_interpret_mode_state()
    q_proj_sharded, q_idx_plain, rest_plain = jax.block_until_ready(
        jax.jit(plain_fn)(
            q_local,
            rest_local,
            rep(w_qb_perm),
            rep(s_qb_perm),
            rep(w_idx),
            rep(s_idx),
            rank_col,
        )
    )
    assert not interpret_pallas_call.races.races_found

    # Check rank 0..7 bit-exact parity of `quantized_gather_absorb_fn` vs unfused
    # `quantized_gather_fn` + `absorb_q_head(W_UK_T_rot)`.
    want_ql_nope, want_q_pe_tail = aq.absorb_q_head(q_proj_sharded[:tokens], w_uk_rot)
    for c in range(N_RANKS):
        sl = slice(c * tokens, (c + 1) * tokens)
        np.testing.assert_array_equal(
            np.asarray(ql_nope_sharded[sl]).view(np.uint16),
            np.asarray(want_ql_nope).view(np.uint16),
        )
        np.testing.assert_array_equal(
            np.asarray(q_pe_tail_sharded[sl]).view(np.uint16),
            np.asarray(want_q_pe_tail).view(np.uint16),
        )
        np.testing.assert_array_equal(
            np.asarray(q_idx_sharded[sl]).view(np.uint16),
            np.asarray(q_idx_plain[sl]).view(np.uint16),
        )
        np.testing.assert_array_equal(
            np.asarray(rest_sharded[sl]).view(np.uint16),
            np.asarray(rest_plain[sl]).view(np.uint16),
        )

    # --- Step 2: Scatter 4-bit TurboQuant KV across 8 DCP ranks & attend ---
    ql_nope_rot = ql_nope_sharded[:tokens]
    q_pe_tail = q_pe_tail_sharded[:tokens]
    gathered_rest = rest_sharded[:tokens]
    kv_c_normed = gathered_rest[:, :kv_lora]
    k_pe_raw = np.asarray(gathered_rest[:, kv_lora:], np.float32)

    angles = rng.uniform(-1.0, 1.0, size=(tokens, 32)).astype(np.float32)
    cos = jnp.asarray(np.cos(angles), jnp.bfloat16).astype(jnp.float32)
    sin = jnp.asarray(np.sin(angles), jnp.bfloat16).astype(jnp.float32)
    c_row = jnp.concatenate([cos, cos, cos, cos], axis=-1)
    s_row = jnp.concatenate([-sin, sin, -sin, sin], axis=-1)
    q_rope_table = jnp.stack([c_row, s_row], axis=1)

    k_pe_gptj = _gptj_rope_np(k_pe_raw, np.asarray(cos), np.asarray(sin))
    perm_pe = mla_op.mla_rope_half_split_perm(rope_dim).numpy()
    k_pe_neox_fp8 = jnp.asarray(k_pe_gptj[:, perm_pe] / k_scale, jnp.float32).astype(
        jnp.float8_e4m3fn
    )
    codes_swapped, rope_row = attention_interface._tq_pack_sparse_mla_latent(
        kv_c_normed, k_pe_neox_fp8, tables
    )

    page_size = 256
    interleave_size = 4
    num_pages_per_rank = 2
    nope_spec = SparseMLAKVCacheSpec.create(
        KVCacheType.NOPE, KVCacheLayout.SPARSECORE, num_pages_per_rank, page_size, 256
    )
    rope_spec = SparseMLAKVCacheSpec.create(
        KVCacheType.ROPE, KVCacheLayout.SPARSECORE, num_pages_per_rank, page_size, 66
    )
    seq_lens = jnp.array([tokens], jnp.int32)
    block_tables = jnp.array([0, 1], jnp.int32)
    query_start_loc = jnp.array([0, tokens], jnp.int32)

    rank_caches = [
        kv_cache_utils.update_sparse_mla_kv_cache_dcp_jax(
            jnp.zeros(nope_spec.shape, nope_spec.jax_dtype),
            jnp.zeros(rope_spec.shape, rope_spec.jax_dtype),
            codes_swapped,
            rope_row,
            seq_lens,
            block_tables,
            query_start_loc,
            jnp.int32(r),
            nope_spec=nope_spec,
            rope_spec=rope_spec,
            dcp_size=N_RANKS,
            interleave_size=interleave_size,
        )
        for r in range(N_RANKS)
    ]

    # Build top-k indices (`topk = 32` per token): for tokens 0..7 restrict winners
    # to DCP ranks {0, 3, 6} so the other 5 DCP ranks have `kv_len == 0` -> `-inf`
    # LSE and NaN-poisoned partials!
    topk = 32
    virtual_page_size = page_size * N_RANKS
    cycle = N_RANKS * interleave_size
    subset_positions = np.array(
        [
            p
            for p in range(tokens)
            if ((p % virtual_page_size) % cycle) // interleave_size in (0, 3, 6)
        ],
        dtype=np.int32,
    )
    global_topk = np.empty((tokens, topk), dtype=np.int32)
    for t in range(8):
        global_topk[t] = rng.choice(subset_positions, size=topk, replace=False)
    for t in range(8, tokens):
        global_topk[t] = rng.choice(tokens, size=topk, replace=False)

    # Vectorized per-rank SparseCore pair delta-swap + quad transpose + `tq_split_entry`!
    bkv_sz = 32  # >= max possible winners per rank (<= 32)
    low_16 = jnp.uint32(0x0000FFFF)
    q_pe_roped_128 = jax.vmap(
        lambda pe_t, tab_t: sparse_kernel.rope_q_block(pe_t, tab_t)
    )(q_pe_tail, q_rope_table)

    partials_list = []
    lses_list = []
    for r in range(N_RANKS):
        n_cache, r_cache = rank_caches[r]
        n_flat = n_cache.reshape(-1, 64)
        r_flat = r_cache.reshape(-1, 32)
        local_idx = np.zeros((tokens, bkv_sz), dtype=np.int32)
        kv_lens = np.zeros((tokens,), dtype=np.int32)
        for t in range(tokens):
            owned = []
            for pos in global_topk[t]:
                offset = int(pos) % virtual_page_size
                owner = (offset % cycle) // interleave_size
                if owner == r:
                    vpage = int(pos) // virtual_page_size
                    lpage = int(block_tables[vpage]) % num_pages_per_rank
                    slot = (offset // cycle) * interleave_size + (
                        offset % interleave_size
                    )
                    owned.append(lpage * page_size + slot)
            kv_lens[t] = len(owned)
            if owned:
                local_idx[t, : len(owned)] = owned

        idx_j = jnp.asarray(local_idx)
        kv_lens_j = jnp.asarray(kv_lens, jnp.int32)

        def attend_one_token(idx_row, kv_l, q_n, q_p128, n_f=n_flat, r_f=r_flat):
            n_sel = n_f[idx_row]  # [32, 64]
            x_s, y_s = native_sc_gather._delta_swap(n_sel[0::2], n_sel[1::2], 16, low_16)
            nope_u32 = jnp.concatenate([x_s, y_s], axis=-1)  # [16, 128]
            r_sel = r_f[idx_row]  # [32, 32]
            t_q = native_sc_gather.transpose_quad(
                [r_sel[0::4], r_sel[1::4], r_sel[2::4], r_sel[3::4]]
            )
            rope_u32 = jnp.concatenate(t_q, axis=-1)  # [8, 128]
            out_t, l_t, m_t = sparse_tq.tq_split_entry(
                _MockRef(nope_u32),
                _MockRef(rope_u32),
                q_n,
                q_p128,
                kv_l,
                bkv_sz=bkv_sz,
                rope_scale=k_scale,
                sm_scale=sm_scale,
                q_dtype=jnp.bfloat16,
                o_dim=kv_lora,
            )
            lse_t = jnp.where(kv_l > 0, (m_t + jnp.log(l_t))[:, 0], -jnp.inf)
            out_t = jnp.where(
                kv_l > 0, out_t, jnp.full_like(out_t, jnp.nan)
            )
            return out_t, lse_t

        part_r, lse_r = jax.jit(jax.vmap(attend_one_token))(
            idx_j, kv_lens_j, ql_nope_rot, q_pe_roped_128
        )
        partials_list.append(part_r)
        lses_list.append(lse_r)

    o_ranks = jnp.stack(partials_list, axis=0)  # [8, 512, 64, 512] bf16
    lse_ranks = jnp.stack(lses_list, axis=0)  # [8, 512, 64] f32
    assert bool(jnp.isneginf(lse_ranks[1, :8]).all())
    assert bool(jnp.isnan(o_ranks[1, :8]).all())

    # --- Step 3: Run 8-core `lse_matmul_reduce_scatter_chunks` (`detect_races=True`) ---
    monkeypatch.setattr(pltpu, "bitcast", orig_bitcast)
    monkeypatch.setattr(pltpu, "roll", orig_roll)
    rs_table = jnp.asarray(rotated_collectives.peer_table(places, "reduce_scatter"))
    dcp_spec = P("dcp")
    chunk_tok = 256
    n_chunks = 2

    def lse_rs_body(x_r, lse_r, rk):
        parts = [x_r[0][c * chunk_tok : (c + 1) * chunk_tok] for c in range(n_chunks)]
        parts += parts[-1:] * (4 - n_chunks)
        return lrs.lse_matmul_reduce_scatter_chunks(
            tuple(parts),
            w_uv_rot,
            None,
            lse_r[0],
            rk,
            rs_table,
            axis="dcp",
            other_ids={"lane": 0},
            chunk_tokens=chunk_tok,
            interpret=pltpu.InterpretParams(detect_races=True),
        )[None]

    def put_dcp(a: jax.Array) -> jax.Array:
        return jax.device_put(a, NamedSharding(dcp_mesh8, dcp_spec))

    pltpu.reset_tpu_interpret_mode_state()
    got_merged_hm = jax.block_until_ready(
        jax.jit(
            jax.shard_map(
                lse_rs_body,
                mesh=dcp_mesh8,
                in_specs=(dcp_spec,) * 3,
                out_specs=dcp_spec,
                check_vma=False,
            )
        )(put_dcp(o_ranks), put_dcp(lse_ranks), put_dcp(rank_col))
    )
    assert not interpret_pallas_call.races.races_found

    # `got_merged_hm` is `[8, 8, 512, 256]` (core, local_head, token, v_dim).
    got_np = np.asarray(got_merged_hm, dtype=np.float64)
    assert np.isfinite(got_np).all()

    # Check 3a: <= 6 bf16 ULPs vs float64 softmax merge of `(o_ranks @ w_uv_rot)`.
    o_clean = jnp.where(jnp.isnan(o_ranks), 0.0, o_ranks.astype(jnp.float32))
    proj = np.asarray(
        jnp.einsum(
            "rthc,hcv->rhtv",
            o_clean,
            w_uv_rot.astype(jnp.float32),
            precision=jax.lax.Precision.HIGHEST,
        )
        .astype(jnp.bfloat16)
        .astype(jnp.float32),
        dtype=np.float64,
    )
    lse_ht = np.transpose(np.asarray(lse_ranks, dtype=np.float64), (0, 2, 1))
    top_l = lse_ht.max(axis=0)
    w_sm = np.exp(lse_ht - np.where(np.isfinite(top_l), top_l, 0.0))
    w_sm = np.where(w_sm.sum(0) > 0, w_sm / np.maximum(w_sm.sum(0), 1e-30), 0.0)
    terms = np.where(w_sm[..., None] > 0, proj, 0.0)
    want_merge = (terms * w_sm[..., None]).sum(axis=0)  # [64, 512, 256]
    hb = heads // N_RANKS
    for core in range(N_RANKS):
        hs = slice(core * hb, (core + 1) * hb)
        err = np.abs(got_np[core] - want_merge[hs]) / (
            np.abs(terms[:, hs]).max(axis=0) + 1e-30
        )
        assert int(np.count_nonzero(~(err <= 6 * 2.0**-8))) == 0

    # Check 3b: Full `[512, 64, 256]` output vs single-rank ORIGINAL-BASIS
    # (unrotated W_UK_T, unrotated W_UV, unpermuted GPT-J RoPE, dequantized 4-bit
    # latents AND unquantized BF16 latents)!
    got_full = np.transpose(got_np.reshape(heads, tokens, v_dim), (1, 0, 2))

    # Reconstruct full unpermuted `q_c` in token order (`own_rows` inverse = `gather_rows`).
    q_full = np.asarray(
        jax.jit(
            jax.shard_map(
                lambda x: prefill_v2.gather_rows(x, "d"),
                mesh=mesh8,
                in_specs=(P("d"),),
                out_specs=P("d"),
                check_vma=False,
            )
        )(jax.device_put(q_local, NamedSharding(mesh8, P("d"))))[:tokens]
    )
    q_q_full, q_s_full = jax_quantize_tensor(jnp.asarray(q_full), jnp.float8_e4m3fn)
    q_orig_3d = xla_prequantized_matmul(
        q_q_full, q_s_full, w_qb_orig, s_qb_orig, jnp.bfloat16
    ).reshape(tokens, heads, head_dim)
    ql_nope_unrot = jnp.einsum(
        "thd,hdk->thk",
        q_orig_3d[:, :, :nope_dim].astype(jnp.float32),
        w_uk_orig.astype(jnp.float32),
    )
    q_pe_gptj_all = jnp.asarray(
        _gptj_rope_np(
            np.asarray(q_orig_3d[:, :, nope_dim:], np.float32),
            np.asarray(cos),
            np.asarray(sin),
        ),
        jnp.float32,
    )
    codes_raw, norm_bytes = tq.quantize_mla_latent(kv_c_normed, tables)
    dequant_orig = tq.dequant_mla_latent_ref(codes_raw, norm_bytes, tables)
    k_pe_gptj_deq = (
        jnp.asarray(k_pe_gptj / k_scale, jnp.float32)
        .astype(jnp.float8_e4m3fn)
        .astype(jnp.float32)
        * k_scale
    )

    k_nope_sel = dequant_orig[global_topk]
    k_pe_sel = k_pe_gptj_deq[global_topk]
    s_gold = (
        jnp.einsum("thd,tkd->thk", ql_nope_unrot, k_nope_sel)
        + jnp.einsum("thd,tkd->thk", q_pe_gptj_all, k_pe_sel)
    ) * sm_scale
    p_gold = jax.nn.softmax(s_gold, axis=-1)
    out_gold_deq = jnp.einsum(
        "thd,hdv->thv",
        jnp.einsum("thk,tkd->thd", p_gold, k_nope_sel),
        w_uv_orig.astype(jnp.float32),
    )
    assert _cos_sim(got_full, out_gold_deq) > 0.9999

    # Also compare against unquantized BF16 latents:
    lat_bf16_sel = kv_c_normed.astype(jnp.float32)[global_topk]
    s_bf16 = (
        jnp.einsum("thd,tkd->thk", ql_nope_unrot, lat_bf16_sel)
        + jnp.einsum("thd,tkd->thk", q_pe_gptj_all, k_pe_sel)
    ) * sm_scale
    out_gold_bf16 = jnp.einsum(
        "thd,hdv->thv",
        jnp.einsum("thk,tkd->thd", jax.nn.softmax(s_bf16, axis=-1), lat_bf16_sel),
        w_uv_orig.astype(jnp.float32),
    )
    assert _cos_sim(got_full, out_gold_bf16) > 0.99


@pytest.mark.parametrize("act_mode", ["w4a8", "w4a16"])
def test_8core_nvfp4_moe_split_rotated_gather_and_rs(
    _cpu8_worker_run: bool,
    monkeypatch: pytest.MonkeyPatch,
    act_mode: str,
):
    """Verify 8-core (`2x2x1`) NVFP4 MoE `_split_body` with
    `TPU_MOE_PREFILL_GATHER_ONCE=1` and `TPU_MOE_PREFILL_ROTATED_COLLECTIVES=1`
    matches `_op_body`'s `own_rows` with zero Pallas races and lowers for TPU7x
    without `partition-id`."""
    if not _cpu8_worker_run:
        return
    import importlib.util
    from pathlib import Path

    from jax._src.pallas.mosaic.interpret import interpret_pallas_call
    from vllm_torchtpu.kernels.experimental.fused_moe_prefill_nvfp4 import (
        kernel as nvfp4_kernel,
    )
    from vllm_torchtpu.kernels.fused_moe.v2 import host as v2_host
    from vllm_torchtpu.kernels.fused_moe.v2 import kernel as v2_kernel

    _install_mock_tpu7x(monkeypatch)
    monkeypatch.setattr(envs, "TPU_MOE_PREFILL_GATHER_ONCE", True)
    monkeypatch.setattr(envs, "TPU_MOE_PREFILL_ROTATED_COLLECTIVES", True)
    monkeypatch.setattr(v2_host, "vmem_limit", lambda info=None: 63 << 20)

    devs = sorted(jax.devices("cpu"), key=lambda d: d.id)[:N_RANKS]
    mesh8 = Mesh(np.asarray(devs), ("d",))
    places = _places8()
    rotated = (
        rotated_collectives.peer_table(places, "all_gather"),
        rotated_collectives.peer_table(places, "reduce_scatter"),
        None,
    )

    tokens = 256
    rows = tokens // N_RANKS
    h, e, i, i_s, topk, ep = 512, 16, 256, 128, 4, 2
    el = e // ep
    qb1, bk2 = 512, 256
    fp4_max = 6.0
    fp8_max = float(jnp.finfo(jnp.float8_e4m3fn).max)
    rng = np.random.default_rng(77 if act_mode == "w4a8" else 88)

    def q_fp4(w: np.ndarray, blk: int):
        wb = w.reshape(el, w.shape[1] // blk, blk, w.shape[2])
        sc = np.maximum(np.max(np.abs(wb), axis=2), 1e-12) / fp4_max
        q = jnp.asarray(wb / sc[:, :, None, :], dtype=jnp.float4_e2m1fn).reshape(w.shape)
        return np.asarray(q), sc[:, :, None, :].astype(np.float32)

    def q_fp8(w: np.ndarray):
        sc = np.maximum(np.max(np.abs(w), axis=0), 1e-12) / fp8_max
        q = jnp.asarray(
            np.clip(w / sc[None, :], -fp8_max, fp8_max), dtype=jnp.float8_e4m3fn
        )
        return np.asarray(q), sc.astype(np.float32)

    w1_r, w2_r, s1_r, s2_r, sw1_r, ss1_r, sw2_r, ss2_r = ([] for _ in range(8))
    for _ in range(N_RANKS):
        q1, s1 = q_fp4(
            (rng.standard_normal((el, h, 2 * i)) / np.sqrt(h)).astype(np.float32), qb1
        )
        q2, s2 = q_fp4(
            (rng.standard_normal((el, i, h)) / np.sqrt(i * N_RANKS)).astype(np.float32),
            bk2,
        )
        sq1, ss1 = q_fp8(
            (rng.standard_normal((h, 2 * i_s)) / np.sqrt(h)).astype(np.float32)
        )
        sq2, ss2 = q_fp8(
            (rng.standard_normal((i_s, h)) / np.sqrt(i_s * N_RANKS)).astype(np.float32)
        )
        w1_r.append(q1)
        w2_r.append(q2)
        s1_r.append(s1)
        s2_r.append(s2)
        sw1_r.append(sq1)
        ss1_r.append(ss1)
        sw2_r.append(sq2)
        ss2_r.append(ss2)

    shd = NamedSharding(mesh8, P("d"))
    rep_shd = NamedSharding(mesh8, P())
    tp_per_ep = N_RANKS // ep
    e0 = jax.device_put(
        jnp.asarray(
            [(r // tp_per_ep) * el for r in range(N_RANKS)], dtype=jnp.int32
        ).reshape(N_RANKS, 1),
        shd,
    )
    rank_col = jax.device_put(
        jnp.arange(N_RANKS, dtype=jnp.int32).reshape(N_RANKS, 1), shd
    )
    weights = (
        jax.device_put(jnp.asarray(np.concatenate(w1_r, 0), jnp.float4_e2m1fn), shd),
        jax.device_put(jnp.asarray(np.concatenate(w2_r, 0), jnp.float4_e2m1fn), shd),
        jax.device_put(jnp.asarray(np.concatenate(s1_r, 0), jnp.float32), shd),
        jax.device_put(jnp.asarray(np.concatenate(s2_r, 0), jnp.float32), shd),
        jax.device_put(jnp.asarray(np.concatenate(sw1_r, 0), jnp.float8_e4m3fn), shd),
        jax.device_put(jnp.asarray(np.concatenate(ss1_r, 0), jnp.float32), shd),
        jax.device_put(jnp.asarray(np.concatenate(sw2_r, 0), jnp.float8_e4m3fn), shd),
        jax.device_put(jnp.asarray(np.concatenate(ss2_r, 0), jnp.float32), shd),
    )

    x_full = jnp.asarray(rng.standard_normal((tokens, h)) * 0.25, jnp.bfloat16)
    scores_full = jnp.asarray(rng.standard_normal((tokens, e)), jnp.float32)
    bias = jax.device_put(jnp.zeros((e,), jnp.float32), rep_shd)
    pad_mask = jax.device_put(
        jnp.concatenate([jnp.zeros((tokens - 2,), bool), jnp.ones((66,), bool)]),
        rep_shd,
    )

    statics = nvfp4_moe_decode._OpStatics(
        topk=topk,
        routed_scale=2.5,
        activation="silu",
        use_sparse_core=False,
        onehot_threshold=0,
        use_ep=True,
        prefill_above=96,
        prefill_act_mode=act_mode,  # type: ignore[arg-type]
        w2_n_chunk=h,
    )

    # 1. Verify TPU7x lowering of 8-core `_split_body` has zero `partition-id` BEFORE
    #    patching `pallas_call` to CPU interpret mode!
    monkeypatch.setattr(v2_kernel, "_COMBINE_CACHE", {})
    monkeypatch.setattr(v2_kernel, "_BUILD_CACHE", {})
    nvfp4_kernel.build_expert_kernel_nvfp4.cache_clear()
    prefill_v2.build_combine.cache_clear()
    split_body_tpu = nvfp4_moe_decode._split_body(statics, N_RANKS, "d", rotated)
    specs = (P("d"), P("d"), P(), P()) + (P("d"),) * 10
    sds = jax.ShapeDtypeStruct
    abstract_args = (
        sds((N_RANKS * rows, h), jnp.bfloat16),
        sds((N_RANKS * rows, e), jnp.float32),
        sds((e,), jnp.float32),
        sds((tokens + 64,), jnp.bool_),
        *(sds(w.shape, w.dtype) for w in weights),
        sds((N_RANKS, 1), jnp.int32),
        sds((N_RANKS, 1), jnp.int32),
    )
    hlo_text = (
        jax.jit(
            jax.shard_map(
                split_body_tpu,
                mesh=mesh8,
                in_specs=specs,
                out_specs=P("d"),
                check_vma=False,
            ),
            in_shardings=tuple(NamedSharding(mesh8, s) for s in specs),
            out_shardings=shd,
        )
        .trace(*abstract_args)
        .lower(lowering_platforms=("tpu",))
        .as_text()
    )
    assert "partition_id" not in hlo_text and "partition-id" not in hlo_text

    # 2. Install CPU FP4 expert slab emulator while keeping REAL Pallas 8-core
    #    `row_all_gather` + `rotated_collectives.reduce_scatter` under
    #    `InterpretParams(detect_races=True)`!
    monkeypatch.setattr(v2_kernel, "_COMBINE_CACHE", {})
    monkeypatch.setattr(v2_kernel, "_BUILD_CACHE", {})
    nvfp4_kernel.build_expert_kernel_nvfp4.cache_clear()
    prefill_v2.build_combine.cache_clear()

    nvfp4_test_path = (
        Path(__file__).resolve().parents[2] / "kernels" / "test_fused_moe_prefill_nvfp4.py"
    )
    spec_mod = importlib.util.spec_from_file_location(
        "_nvfp4_prefill_test_helper", nvfp4_test_path
    )
    assert spec_mod is not None and spec_mod.loader is not None
    helper_mod = importlib.util.module_from_spec(spec_mod)
    spec_mod.loader.exec_module(helper_mod)
    helper_mod._install_cpu_expert_emulator(monkeypatch)

    pallas_call = (
        pl.pallas_call.func if hasattr(pl.pallas_call, "func") else pl.pallas_call
    )
    monkeypatch.setattr(
        pl,
        "pallas_call",
        functools.partial(
            pallas_call, interpret=pltpu.InterpretParams(detect_races=True)
        ),
    )
    monkeypatch.setattr(
        fp8_moe_decode,
        "router_select",
        functools.partial(
            fp8_moe_decode.router_select,
            interpret=pltpu.InterpretParams(detect_races=True),
        ),
    )
    monkeypatch.setattr(
        nvfp4_moe_decode.kernel, "can_use_moe_tp_decode_nvfp4", lambda *a, **k: False
    )

    own_fn, _, _ = prefill_token_split.token_fn(mesh8, "own")
    x_rep = jax.device_put(jnp.tile(x_full, (N_RANKS, 1)), shd)
    scores_rep = jax.device_put(jnp.tile(scores_full, (N_RANKS, 1)), shd)
    x_split = own_fn(x_rep, rank_col)
    scores_split = own_fn(scores_rep, rank_col)

    pltpu.reset_tpu_interpret_mode_state()
    got_split = jax.block_until_ready(
        jax.jit(
            jax.shard_map(
                nvfp4_moe_decode._split_body(statics, N_RANKS, "d", rotated),
                mesh=mesh8,
                in_specs=specs,
                out_specs=P("d"),
                check_vma=False,
            )
        )(x_split, scores_split, bias, pad_mask, *weights, rank_col, e0)
    )
    assert not interpret_pallas_call.races.races_found

    pltpu.reset_tpu_interpret_mode_state()
    want_full = jax.block_until_ready(
        jax.jit(
            jax.shard_map(
                nvfp4_moe_decode._op_body(statics, N_RANKS, "d"),
                mesh=mesh8,
                in_specs=specs,
                out_specs=P("d"),
                check_vma=False,
            )
        )(x_rep, scores_rep, bias, pad_mask, *weights, rank_col, e0)
    )
    assert not interpret_pallas_call.races.races_found
    want_own = own_fn(want_full, rank_col)

    got_arr = np.asarray(got_split, dtype=np.float32).reshape(N_RANKS, rows, h)
    want_arr = np.asarray(want_own, dtype=np.float32).reshape(N_RANKS, rows, h)
    assert np.isfinite(got_arr).all()
    assert _cos_sim(got_arr, want_arr) > 0.9999
    np.testing.assert_allclose(got_arr, want_arr, rtol=1e-2, atol=2e-2)


# ---------------------------------------------------------------------------
# 6. Two-pass MTP draft step 0 (`mtp_kv_only` pass 1 + Eagle3 pass 2) on 8
#    virtual CPU devices (`DCP=8, interleave=4`, `turboquant_4bit_nc`)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("prefill_tokens", [1024, 2048, 4096])
def test_8core_mtp_kv_only_two_pass_step0_turboquant_4bit_nc_bit_exact(
    _cpu8_worker_run: bool,
    monkeypatch: pytest.MonkeyPatch,
    prefill_tokens: int,
) -> None:
    """Verify two-pass MTP draft step 0 (`TPU_MTP_PREFILL_KV_ONLY_MIN_TOKENS=1024`)
    under `kv_cache_dtype="turboquant_4bit_nc"` at `P = 1024, 2048, 4096` across
    8 virtual CPU devices (`DCP=8, interleave=4`):

    1. `mtp_kv_only.write_caches_dcp` (tested both with `rank_ids=None` via
       `cp_rank_as_data` and with `rank_ids` operand) writes bit-for-bit
       identical 4-bit codes (`nope`), fp8+norm rows (`rope`), and packed
       indexer-K rows (`idx_cache`) across all 8 DCP shards as the single full
       step-0 pass (`sparse_mla_attention_dcp` + `_cp_scatter_indexer_k`).
    2. Eagle3 pass 2 (`_pass2_attn_metadata` on `p = 8` padded per-request rows,
       with `rejected = 2` verify tail excluded on request 1) reading the 8 DCP
       shards written by pass 1 produces bit-identical (`uint16`/`uint32` 0-ULP)
       `tq_split_entry` partials + LSEs to the single full step-0 pass at
       `[row0, row1]`, and merges cleanly through 8-core Pallas
       `lse_matmul_reduce_scatter_chunks` (`detect_races=True`, `0` races)
       against original-basis unrotated MLA attention (`cosine > 0.9999`).
    """
    if not _cpu8_worker_run:
        return
    import math

    from jax._src.pallas.mosaic.interpret import interpret_pallas_call
    from vllm_torchtpu.distributed.dcp import DCP_LANE_AXIS_NAME
    from vllm_torchtpu.kernels.deepseek_v4.streamindex_topk import (
        DCP_AXIS_NAME,
        KVLayout,
        get_kv_cache_shape,
    )
    from vllm_torchtpu.spec_decode import mtp_kv_only

    _install_mock_tpu7x(monkeypatch)
    devs = sorted(jax.devices("cpu"), key=lambda d: d.id)[:N_RANKS]
    dcp_size = N_RANKS
    interleave_size = 4
    page_size = 256  # local page size per DCP shard (virtual page = 2048)
    idx_page_size = 32
    topk = 32
    num_heads = 64  # qrep heads across 8 DCP ranks (8 fast local heads/rank)
    nope_dim = 192
    lkv_dim = 512
    rope_dim = 64
    v_dim = 256
    idx_width = 129  # 128B fp8 + 1B ue8m0
    k_scale = 0.43
    sm_scale = 1.0 / math.sqrt(nope_dim + rope_dim)

    req0_len = prefill_tokens // 2 - 4
    req1_len = prefill_tokens - req0_len - 2  # 2 trailing padded rows in chunk
    real_tokens = req0_len + req1_len
    rejected0, rejected1 = 0, 2

    virtual_page_size = dcp_size * page_size
    pages_per_req = (max(req0_len, req1_len) + virtual_page_size - 1) // (
        virtual_page_size
    ) + 1
    num_pages = 2 * pages_per_req + 2

    idx_virtual_page = dcp_size * idx_page_size
    idx_pages_per_req = (max(req0_len, req1_len) + idx_virtual_page - 1) // (
        idx_virtual_page
    ) + 1
    num_idx_pages = 2 * idx_pages_per_req + 2

    nope_spec = SparseMLAKVCacheSpec.create(
        KVCacheType.NOPE,
        KVCacheLayout.SPARSECORE,
        num_pages=num_pages,
        page_size=page_size,
        head_dim=tq.MLA_TQ_NOPE_BYTES,
        kv_packing=4,
    )
    rope_spec = SparseMLAKVCacheSpec.create(
        KVCacheType.ROPE,
        KVCacheLayout.SPARSECORE,
        num_pages=num_pages,
        page_size=page_size,
        head_dim=66,
        kv_packing=4,
    )
    idx_shape = get_kv_cache_shape(
        num_idx_pages, idx_page_size, idx_width, KVLayout.HEAD_ALONG_SUBLANE
    )

    dcp_mesh = Mesh(
        np.asarray(devs).reshape(1, dcp_size),
        (DCP_LANE_AXIS_NAME, DCP_AXIS_NAME),
    )
    sharded = NamedSharding(dcp_mesh, P(DCP_AXIS_NAME))
    rank_ids = jax.device_put(jnp.arange(dcp_size, dtype=jnp.int32), sharded)
    tq_tables = tq.make_mla_latent_tables()
    h_mat = jnp.asarray(tq_tables.hadamard, dtype=jnp.float32)

    rng = np.random.default_rng(7000 + prefill_tokens)
    q_nope_orig = jnp.asarray(
        rng.standard_normal((prefill_tokens, num_heads, nope_dim), dtype=np.float32)
        * 0.25,
        dtype=jnp.bfloat16,
    )
    w_uk_orig = jnp.asarray(
        rng.standard_normal((num_heads, nope_dim, lkv_dim), dtype=np.float32)
        / math.sqrt(nope_dim),
        dtype=jnp.bfloat16,
    )
    w_uv_orig = jnp.asarray(
        rng.standard_normal((num_heads, lkv_dim, v_dim), dtype=np.float32)
        / math.sqrt(lkv_dim),
        dtype=jnp.bfloat16,
    )
    w_uk_rot = jnp.matmul(w_uk_orig.astype(jnp.float32), h_mat).astype(jnp.bfloat16)
    w_uv_rot = jnp.matmul(h_mat, w_uv_orig.astype(jnp.float32)).astype(jnp.bfloat16)
    ql_nope_rot = jnp.einsum(
        "thn,hnd->thd", q_nope_orig.astype(jnp.float32), w_uk_rot.astype(jnp.float32)
    ).astype(jnp.bfloat16)

    q_pe_gptj = rng.standard_normal(
        (prefill_tokens, num_heads, rope_dim), dtype=np.float32
    ) * 0.25
    perm_pe = mla_op.mla_rope_half_split_perm(rope_dim).numpy()
    q_pe_neox = jnp.asarray(q_pe_gptj[:, :, perm_pe], dtype=jnp.bfloat16)
    q_pe_128 = jnp.pad(q_pe_neox, ((0, 0), (0, 0), (0, 64)))

    kv_c_bf16 = jnp.asarray(
        rng.standard_normal((prefill_tokens, lkv_dim), dtype=np.float32) * 0.4,
        dtype=jnp.bfloat16,
    )
    k_pe_gptj = rng.standard_normal((prefill_tokens, rope_dim), dtype=np.float32) * 0.3
    k_pe_fp8 = jnp.clip(k_pe_gptj[:, perm_pe] / k_scale, -448.0, 448.0).astype(
        jnp.float8_e4m3fn
    )
    k_packed = jnp.asarray(
        rng.integers(1, 255, size=(prefill_tokens, idx_width), dtype=np.uint8)
    )

    # Causal top-k indices per token within its own sequence.
    topk_np = np.full((prefill_tokens, topk), -1, dtype=np.int32)
    for t in range(req0_len):
        cnt = min(t + 1, topk)
        topk_np[t, :cnt] = np.linspace(0, t, cnt, dtype=np.int32)
    for local_t in range(req1_len):
        t = req0_len + local_t
        cnt = min(local_t + 1, topk)
        topk_np[t, :cnt] = np.linspace(0, local_t, cnt, dtype=np.int32)

    bt_np = np.zeros((4, pages_per_req), dtype=np.int32)
    bt_np[0] = np.arange(1, 1 + pages_per_req, dtype=np.int32)
    bt_np[1] = np.arange(1 + pages_per_req, 1 + 2 * pages_per_req, dtype=np.int32)
    block_tables = jnp.asarray(bt_np.reshape(-1), dtype=jnp.int32)

    idx_bt_np = np.zeros((4, idx_pages_per_req), dtype=np.int32)
    idx_bt_np[0] = np.arange(1, 1 + idx_pages_per_req, dtype=np.int32)
    idx_bt_np[1] = np.arange(
        1 + idx_pages_per_req, 1 + 2 * idx_pages_per_req, dtype=np.int32
    )
    idx_pages = jnp.asarray(idx_bt_np.reshape(-1), dtype=jnp.int32)

    seq_lens = jnp.asarray([req0_len, req1_len, 0, 0], dtype=jnp.int32)
    qsl = jnp.asarray(
        [0, req0_len, real_tokens, real_tokens, real_tokens], dtype=jnp.int32
    )

    monkeypatch.setattr(
        kv_cache_utils,
        "update_sparse_mla_kv_cache_dcp",
        kv_cache_utils.update_sparse_mla_kv_cache_dcp_jax,
    )

    def _fresh_caches():
        return (
            jax.device_put(
                jnp.zeros(
                    (dcp_size * nope_spec.shape[0], *nope_spec.shape[1:]),
                    nope_spec.jax_dtype,
                ),
                sharded,
            ),
            jax.device_put(
                jnp.zeros(
                    (dcp_size * rope_spec.shape[0], *rope_spec.shape[1:]),
                    rope_spec.jax_dtype,
                ),
                sharded,
            ),
            jax.device_put(
                jnp.zeros((dcp_size * idx_shape[0], *idx_shape[1:]), jnp.uint8),
                sharded,
            ),
        )

    # --- Reference: `sparse_mla_attention_dcp`'s exact write half + indexer ---
    nope_ref0, rope_ref0, idx_ref0 = _fresh_caches()

    def _ref_mla_write(nope_, rope_, kv_c_, k_pe_, sl_, bt_, qsl_, rank_):
        kv_c_p, k_pe_p = attention_interface._tq_pack_sparse_mla_latent(
            kv_c_, k_pe_, tq_tables
        )
        return kv_cache_utils.update_sparse_mla_kv_cache_dcp_jax(
            nope_,
            rope_,
            kv_c_p,
            k_pe_p,
            sl_,
            bt_,
            qsl_,
            rank_[0],
            nope_spec=nope_spec,
            rope_spec=rope_spec,
            dcp_size=dcp_size,
            interleave_size=interleave_size,
        )

    nope_ref, rope_ref = jax.jit(
        jax.shard_map(
            _ref_mla_write,
            mesh=dcp_mesh,
            in_specs=(
                P(DCP_AXIS_NAME),
                P(DCP_AXIS_NAME),
                P(None, None),
                P(None, None),
                P(None),
                P(None),
                P(None),
                P(DCP_AXIS_NAME),
            ),
            out_specs=(P(DCP_AXIS_NAME), P(DCP_AXIS_NAME)),
            check_vma=False,
        )
    )(nope_ref0, rope_ref0, kv_c_bf16, k_pe_fp8, seq_lens, block_tables, qsl, rank_ids)
    idx_ref = mla_op._cp_scatter_indexer_k(
        idx_ref0,
        k_packed,
        seq_lens,
        idx_pages,
        qsl,
        mesh=dcp_mesh,
        cp_size=dcp_size,
        interleave_size=interleave_size,
        axis_name=DCP_AXIS_NAME,
        writer="xla",
        rank_ids=rank_ids,
    )
    jax.block_until_ready((nope_ref, rope_ref, idx_ref))

    # --- Candidate Pass 1: `mtp_kv_only.write_caches_dcp` (both rank modes) ---
    for rank_arg in (None, rank_ids):
        nope_c0, rope_c0, idx_c0 = _fresh_caches()
        nope_p1, rope_p1, idx_p1 = mtp_kv_only.write_caches_dcp(
            nope_c0,
            rope_c0,
            idx_c0,
            kv_c_bf16,
            k_pe_fp8,
            k_packed,
            seq_lens,
            block_tables,
            qsl,
            seq_lens,
            idx_pages,
            qsl,
            rank_arg,
            mla_kv_spec=(nope_spec, rope_spec),
            mesh=dcp_mesh,
            dcp_size=dcp_size,
            interleave_size=interleave_size,
            kv_cache_mode="xla",
            tq_tables=tq_tables,
        )
        jax.block_until_ready((nope_p1, rope_p1, idx_p1))
        np.testing.assert_array_equal(
            np.asarray(nope_p1).view(np.uint8), np.asarray(nope_ref).view(np.uint8)
        )
        np.testing.assert_array_equal(
            np.asarray(rope_p1).view(np.uint8), np.asarray(rope_ref).view(np.uint8)
        )
        np.testing.assert_array_equal(np.asarray(idx_p1), np.asarray(idx_ref))

    for shard in np.split(np.asarray(nope_p1).view(np.uint8), dcp_size):
        assert shard.any()
    for shard in np.split(np.asarray(rope_p1).view(np.uint8), dcp_size):
        assert shard.any()
    for shard in np.split(np.asarray(idx_p1), dcp_size):
        assert shard.any()

    # --- Candidate Pass 2: Eagle3 per-request step 0 (`p = 8` padded rows) ---
    # Request 0 accepted end: `row0 = req0_len - 1` (`seq_len = req0_len`).
    # Request 1 accepted end (`rejected = 2`): `row1 = req0_len + req1_len - 3`
    # (`seq_len = req1_len - 2`). Rows 2..7 are loop-bucket padding.
    row0 = req0_len - 1
    row1 = req0_len + (req1_len - rejected1) - 1
    p_bucket = 8
    gather_idx = jnp.asarray([row0, row1] + [0] * (p_bucket - 2), dtype=jnp.int32)
    pass2_seq_lens = jnp.asarray(
        [req0_len - rejected0, req1_len - rejected1, 0, 0], dtype=jnp.int32
    )
    pass2_qsl = jnp.asarray([0, 1, 2, 2, 2], dtype=jnp.int32)

    # Verify Pass 2's cache write on `[row0, row1]` keeps all 8 DCP shards
    # bit-identical (including the 2 rejected tail rows written by Pass 1!).
    nope_p2, rope_p2, _ = mtp_kv_only.write_caches_dcp(
        nope_p1,
        rope_p1,
        idx_p1,
        kv_c_bf16[gather_idx],
        k_pe_fp8[gather_idx],
        k_packed[gather_idx],
        pass2_seq_lens,
        block_tables,
        pass2_qsl,
        pass2_seq_lens,
        idx_pages,
        pass2_qsl,
        rank_ids,
        mla_kv_spec=(nope_spec, rope_spec),
        mesh=dcp_mesh,
        dcp_size=dcp_size,
        interleave_size=interleave_size,
        kv_cache_mode="xla",
        tq_tables=tq_tables,
    )
    jax.block_until_ready((nope_p2, rope_p2))
    np.testing.assert_array_equal(
        np.asarray(nope_p2).view(np.uint8), np.asarray(nope_ref).view(np.uint8)
    )
    np.testing.assert_array_equal(
        np.asarray(rope_p2).view(np.uint8), np.asarray(rope_ref).view(np.uint8)
    )

    # Run `tq_split_entry` across all 8 DCP shards for Pass 2 (`nope_p2/rope_p2`)
    # vs Single-Pass (`nope_ref/rope_ref`), then merge through real 8-core Pallas
    # `lse_matmul_reduce_scatter_chunks` (`detect_races=True`)!
    orig_bitcast = pltpu.bitcast
    orig_roll = pltpu.roll
    monkeypatch.setattr(pltpu, "bitcast", _cpu_tpu_bitcast)
    monkeypatch.setattr(sparse_tq.pltpu, "bitcast", _cpu_tpu_bitcast)
    monkeypatch.setattr(
        sparse_tq.pl, "reciprocal", lambda x, approx=True: jnp.reciprocal(x)
    )
    monkeypatch.setattr(pltpu, "roll", _cpu_tpu_roll)

    cycle = dcp_size * interleave_size
    bkv_sz = 32
    low_16 = jnp.uint32(0x0000FFFF)

    def _attend_rows_from_shards(nope_global: jax.Array, rope_global: jax.Array):
        n_shards = np.split(np.asarray(nope_global), dcp_size, axis=0)
        r_shards = np.split(np.asarray(rope_global), dcp_size, axis=0)
        parts_out, lses_out = [], []
        req_specs = [
            (0, row0, 0, req0_len - 1),
            (1, row1, 1, req1_len - rejected1 - 1),
        ]
        for r in range(dcp_size):
            n_flat = jnp.asarray(n_shards[r]).reshape(-1, 64)
            r_flat = jnp.asarray(r_shards[r]).reshape(-1, 32)
            local_idx = np.zeros((p_bucket, bkv_sz), dtype=np.int32)
            kv_lens = np.zeros((p_bucket,), dtype=np.int32)
            for out_slot, src_row, req_id, max_pos in req_specs:
                owned = []
                for pos in topk_np[src_row]:
                    if pos < 0 or pos > max_pos:
                        continue
                    offset = int(pos) % virtual_page_size
                    owner = (offset % cycle) // interleave_size
                    if owner == r:
                        vpage = int(pos) // virtual_page_size
                        lpage = int(bt_np[req_id, vpage])
                        slot = (offset // cycle) * interleave_size + (
                            offset % interleave_size
                        )
                        owned.append(lpage * page_size + slot)
                kv_lens[out_slot] = len(owned)
                if owned:
                    local_idx[out_slot, : len(owned)] = owned
            # Copy valid queries into padding rows 2..7 with non-empty owned[0]
            # or allow `kv_l == 0 -> -inf` LSE + NaN partial (tests NaN-masking!).
            idx_j = jnp.asarray(local_idx)
            kv_lens_j = jnp.asarray(kv_lens, jnp.int32)

            def _one_tok(idx_row, kv_l, q_n, q_p128, n_f=n_flat, r_f=r_flat):
                n_sel = n_f[idx_row]
                x_s, y_s = native_sc_gather._delta_swap(
                    n_sel[0::2], n_sel[1::2], 16, low_16
                )
                nope_u32 = jnp.concatenate([x_s, y_s], axis=-1)
                r_sel = r_f[idx_row]
                t_q = native_sc_gather.transpose_quad(
                    [r_sel[0::4], r_sel[1::4], r_sel[2::4], r_sel[3::4]]
                )
                rope_u32 = jnp.concatenate(t_q, axis=-1)
                out_t, l_t, m_t = sparse_tq.tq_split_entry(
                    _MockRef(nope_u32),
                    _MockRef(rope_u32),
                    q_n,
                    q_p128,
                    kv_l,
                    bkv_sz=bkv_sz,
                    rope_scale=k_scale,
                    sm_scale=sm_scale,
                    q_dtype=jnp.bfloat16,
                    o_dim=lkv_dim,
                )
                lse_t = jnp.where(kv_l > 0, (m_t + jnp.log(l_t))[:, 0], -jnp.inf)
                out_t = jnp.where(kv_l > 0, out_t, jnp.full_like(out_t, jnp.nan))
                return out_t, lse_t

            p_r, l_r = jax.jit(jax.vmap(_one_tok))(
                idx_j, kv_lens_j, ql_nope_rot[gather_idx], q_pe_128[gather_idx]
            )
            parts_out.append(p_r)
            lses_out.append(l_r)
        return jnp.stack(parts_out, axis=0), jnp.stack(lses_out, axis=0)

    o_p2, lse_p2 = _attend_rows_from_shards(nope_p2, rope_p2)
    o_ref, lse_ref = _attend_rows_from_shards(nope_ref, rope_ref)

    monkeypatch.setattr(pltpu, "bitcast", orig_bitcast)
    monkeypatch.setattr(pltpu, "roll", orig_roll)

    # Bit-exact (`uint16`/`uint32` 0-ULP) per-rank partial + LSE parity!
    np.testing.assert_array_equal(
        np.asarray(o_p2[:, :2]).view(np.uint16),
        np.asarray(o_ref[:, :2]).view(np.uint16),
    )
    np.testing.assert_array_equal(
        np.asarray(lse_p2[:, :2]).view(np.uint32),
        np.asarray(lse_ref[:, :2]).view(np.uint32),
    )

    # Run real 8-core Pallas `lse_matmul_reduce_scatter_chunks` (`detect_races=True`)
    # over the 8 virtual CPU devices!
    rs_table = jnp.asarray(
        rotated_collectives.peer_table(_places8(), "reduce_scatter")
    )
    # Pad `p_bucket = 8` up to `chunk_tok = 64` to exercise the real 8-core kernel.
    chunk_tok = 64
    o_pad = jnp.pad(o_p2, ((0, 0), (0, chunk_tok - p_bucket), (0, 0), (0, 0)))
    lse_pad = jnp.pad(
        lse_p2, ((0, 0), (0, chunk_tok - p_bucket), (0, 0)), constant_values=-jnp.inf
    )

    def _lse_rs_body(x_r, l_r, rk):
        parts = (x_r[0], x_r[0], x_r[0], x_r[0])
        return lrs.lse_matmul_reduce_scatter_chunks(
            parts,
            w_uv_rot,
            None,
            l_r[0],
            rk,
            rs_table,
            axis=DCP_AXIS_NAME,
            other_ids={DCP_LANE_AXIS_NAME: 0},
            chunk_tokens=chunk_tok,
            interpret=pltpu.InterpretParams(detect_races=True),
        )[None]

    pltpu.reset_tpu_interpret_mode_state()
    got_merged_hm = jax.block_until_ready(
        jax.jit(
            jax.shard_map(
                _lse_rs_body,
                mesh=dcp_mesh,
                in_specs=(P(DCP_AXIS_NAME), P(DCP_AXIS_NAME), P(DCP_AXIS_NAME)),
                out_specs=P(DCP_AXIS_NAME),
                check_vma=False,
            )
        )(
            jax.device_put(o_pad, sharded),
            jax.device_put(lse_pad, sharded),
            rank_ids[:, None],
        )
    )
    assert not interpret_pallas_call.races.races_found
    # `got_merged_hm` has shape `[8, 8, 64, 256]` (core, local_head, token, v_dim);
    # slice `:p_bucket` and transpose `(64, p_bucket, 256) -> (p_bucket, 64, 256)`.
    got_v = (
        np.asarray(got_merged_hm, dtype=np.float32)[:, :, :p_bucket, :]
        .reshape(num_heads, p_bucket, v_dim)
        .transpose(1, 0, 2)
    )

    # Compare against original UNROTATED-basis golden MLA (`(q_nope @ W_UK_T)`
    # against unrotated dequantized latents from `tq.dequant_mla_latent_ref`,
    # projected by `W_UV`)!
    codes, norm_bytes = tq.quantize_mla_latent(kv_c_bf16, tq_tables)
    c_unrot_deq = np.asarray(
        tq.dequant_mla_latent_ref(codes, norm_bytes, tq_tables), dtype=np.float32
    )
    k_pe_neox_deq = np.asarray(k_pe_fp8.astype(jnp.float32)) * k_scale
    ql_unrot = np.einsum(
        "thn,hnd->thd",
        np.asarray(q_nope_orig.astype(jnp.float32)),
        np.asarray(w_uk_orig.astype(jnp.float32)),
    )
    qpe_neox_f32 = np.asarray(q_pe_neox.astype(jnp.float32))
    w_uv_orig_f32 = np.asarray(w_uv_orig.astype(jnp.float32))

    for out_slot, (src_row, seq_start, max_causal_pos) in enumerate(
        [(row0, 0, req0_len - 1), (row1, req0_len, req1_len - rejected1 - 1)]
    ):
        sel = topk_np[src_row]
        valid = sel[(sel >= 0) & (sel <= max_causal_pos)]
        assert valid.size > 0
        c_sel = c_unrot_deq[seq_start + valid]
        pe_sel = k_pe_neox_deq[seq_start + valid]
        logits = (
            ql_unrot[src_row] @ c_sel.T + qpe_neox_f32[src_row] @ pe_sel.T
        ) * sm_scale
        logits = logits - np.max(logits, axis=-1, keepdims=True)
        probs = np.exp(logits)
        probs = probs / np.sum(probs, axis=-1, keepdims=True)
        lat_out = probs @ c_sel
        want_v = np.einsum("hd,hdv->hv", lat_out, w_uv_orig_f32)
        assert np.isfinite(got_v[out_slot]).all()
        assert _cos_sim(got_v[out_slot], want_v) > 0.9999
        np.testing.assert_allclose(got_v[out_slot], want_v, rtol=1e-2, atol=2e-2)


def test_8core_mtp_kv_only_model_and_write_op_1024_turboquant_4bit_nc(
    _cpu8_worker_run: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """End-to-end `MtpKvOnlyModel` (`_KvOnlyWriteOp` on `model.layers.78`,
    `dcp_size=8`, `interleave_size=4`, `kv_cache_dtype="turboquant_4bit_nc"`,
    `kv_cache_quantized_dtype=torch.uint8`) execution on `P = 1024` tokens across
    8 virtual CPU devices, verifying bit-for-bit parity across all 8 DCP shards
    against `mla_kv_latents` + `quantize_kv(float8_e4m3fn, k_pe)` +
    `_tq_pack_sparse_mla_latent` + `update_sparse_mla_kv_cache_dcp_jax` +
    `_cp_scatter_indexer_k`.
    """
    if not _cpu8_worker_run:
        return
    import importlib.util
    from pathlib import Path
    from unittest.mock import patch

    import vllm.model_executor.layers.attention.attention as attn_mod
    from vllm_torchtpu.distributed import dcp as dcp_mod
    from vllm_torchtpu.distributed.dcp import DCP_LANE_AXIS_NAME
    from vllm_torchtpu.kernels.deepseek_v4.streamindex_topk import (
        DCP_AXIS_NAME,
        KVLayout,
        get_kv_cache_shape,
    )
    from vllm_torchtpu.kernels.experimental.pcp_streaming_rpa import (
        vllm_adapter as pcp_adapter,
    )
    from vllm_torchtpu.layers.adapter.attention import PallasMLAttentionBackendImpl
    from vllm_torchtpu.layers.core.attention_metadata import AttentionMetadata
    from vllm_torchtpu.layers.core.quantization import quantize_kv
    from vllm_torchtpu.spec_decode import mtp_kv_only

    mla_kv_only_test_path = (
        Path(__file__).resolve().parents[1] / "adapter" / "test_mla_kv_only.py"
    )
    spec_mod = importlib.util.spec_from_file_location(
        "_mla_kv_only_helper", mla_kv_only_test_path
    )
    assert spec_mod is not None and spec_mod.loader is not None
    kv_helper = importlib.util.module_from_spec(spec_mod)
    spec_mod.loader.exec_module(kv_helper)

    devs = sorted(jax.devices("cpu"), key=lambda d: d.id)[:N_RANKS]
    dcp_size = N_RANKS
    interleave_size = 4
    page_size = 32
    lkv_dim = 512
    rope_dim = 64
    idx_width = 129
    p1024 = 1024
    pages_1024 = 16

    dcp_mesh = Mesh(
        np.asarray(devs).reshape(1, dcp_size),
        (DCP_LANE_AXIS_NAME, DCP_AXIS_NAME),
    )
    sharded = NamedSharding(dcp_mesh, P(DCP_AXIS_NAME))
    monkeypatch.setattr(dcp_mod, "get_or_create_dcp_mesh", lambda **_kw: dcp_mesh)
    monkeypatch.setattr(envs, "TPU_DCP_RANK_OPERAND", False)
    monkeypatch.setattr(envs, "VLLM_TPU_INDEXER_KV_CACHE_MODE", "xla")
    monkeypatch.setattr(
        kv_cache_utils,
        "update_sparse_mla_kv_cache_dcp",
        kv_cache_utils.update_sparse_mla_kv_cache_dcp_jax,
    )

    nope_spec = SparseMLAKVCacheSpec.create(
        KVCacheType.NOPE,
        KVCacheLayout.SPARSECORE,
        num_pages=pages_1024,
        page_size=page_size,
        head_dim=tq.MLA_TQ_NOPE_BYTES,
        kv_packing=4,
    )
    rope_spec = SparseMLAKVCacheSpec.create(
        KVCacheType.ROPE,
        KVCacheLayout.SPARSECORE,
        num_pages=pages_1024,
        page_size=page_size,
        head_dim=66,
        kv_packing=4,
    )
    idx_shape = get_kv_cache_shape(
        pages_1024, page_size, idx_width, KVLayout.HEAD_ALONG_SUBLANE
    )

    mtp = kv_helper._supported_mtp()
    w = mtp.model.layers["78"].mtp_block.self_attn.mla_attn
    w.indexer_rope_emb = kv_helper._rope()
    impl = PallasMLAttentionBackendImpl.__new__(PallasMLAttentionBackendImpl)
    impl.dcp_size = dcp_size
    impl.dcp_interleave_size = interleave_size
    idx_torch_sharded = torch.zeros(
        (dcp_size * idx_shape[0], *idx_shape[1:]), dtype=torch.uint8
    )
    w.indexer.indexer_op.dcp_size = dcp_size
    w.indexer.indexer_op.k_cache = SimpleNamespace(
        prefix="model.layers.78.self_attn.indexer.k_cache",
        kv_cache=idx_torch_sharded,
    )
    w.mla_attn = SimpleNamespace(
        layer_name="model.layers.78.mtp_block.self_attn.attn",
        kv_cache_dtype="turboquant_4bit_nc",
        kv_cache_quantized_dtype=torch.uint8,
        _k_scale_float=0.43,
        kv_lora_rank=lkv_dim,
        qk_rope_head_dim=rope_dim,
        mla_kv_spec=(nope_spec, rope_spec),
        impl=impl,
    )
    assert mtp_kv_only.kv_only_unsupported_reason(mtp) is None

    seen_op_names: list[str] = []

    def _cpu_dcp_jax_op(op_name, fn, **_kw):
        seen_op_names.append(op_name)

        class _Bridge:
            def register_fake(self, _f):
                pass

            def __call__(self, nope_t, rope_t, idx_t, kv_c_t, k_pe_t, k_pk_t, *mds):
                nope_j = jax.device_put(
                    jnp.asarray(nope_t.numpy()).view(jnp.uint32), sharded
                )
                rope_j = jax.device_put(
                    jnp.asarray(rope_t.numpy()).view(jnp.uint32), sharded
                )
                idx_j = jax.device_put(jnp.asarray(idx_t.numpy()), sharded)
                kv_c_j = jnp.asarray(kv_c_t.view(torch.uint16).numpy()).view(
                    jnp.bfloat16
                )
                k_pe_j = jnp.asarray(k_pe_t.view(torch.uint8).numpy()).view(
                    jnp.float8_e4m3fn
                )
                k_pk_j = jnp.asarray(k_pk_t.numpy())
                mds_j = [jnp.asarray(m.numpy()) for m in mds]
                n_out, r_out, i_out = fn(
                    nope_j, rope_j, idx_j, kv_c_j, k_pe_j, k_pk_j, *mds_j
                )
                return (
                    torch.from_numpy(np.asarray(n_out).view(np.int32).copy()),
                    torch.from_numpy(np.asarray(r_out).view(np.int32).copy()),
                    torch.from_numpy(np.asarray(i_out).copy()),
                )

        return _Bridge()

    monkeypatch.setattr(pcp_adapter, "pcp_streaming_jax_op", _cpu_dcp_jax_op)
    write_op = mtp_kv_only._KvOnlyWriteOp(w, dcp_mesh)
    assert write_op._is_tq is True
    assert len(seen_op_names) == 1 and seen_op_names[0].endswith("_tq")

    nope_torch = torch.zeros(
        (dcp_size * nope_spec.shape[0], *nope_spec.shape[1:]), dtype=torch.int32
    )
    rope_torch = torch.zeros(
        (dcp_size * rope_spec.shape[0], *rope_spec.shape[1:]), dtype=torch.int32
    )
    md_1024 = AttentionMetadata(
        input_positions=torch.arange(p1024, dtype=torch.int32),
        block_tables=torch.arange(1, 9, dtype=torch.int32),
        seq_lens=torch.tensor([512, 512], dtype=torch.int32),
        query_start_loc=torch.tensor([0, 512, 1024], dtype=torch.int32),
        request_distribution=torch.tensor([0, 2, 2], dtype=torch.int32),
    )
    hidden_1024, pos_1024 = kv_helper._inputs(p1024, seed=42)
    with (
        torch.no_grad(),
        patch.object(
            attn_mod,
            "get_attention_context",
            lambda name: (
                md_1024
                if name == "model.layers.78.mtp_block.self_attn.attn"
                else None,
                None,
                (nope_torch, rope_torch),
                None,
            ),
        ),
        patch.object(
            mtp_kv_only,
            "get_forward_context",
            lambda: SimpleNamespace(
                attn_metadata={"model.layers.78.self_attn.indexer.k_cache": md_1024}
            ),
        ),
    ):
        out_pe = write_op(pos_1024, hidden_1024)
        kv_c_lat, k_pe_lat = mtp_kv_only.mla_kv_latents(w, pos_1024, hidden_1024)
        k_pe_q, _ = quantize_kv(
            torch.float8_e4m3fn, k_pe_lat, value=None, k_scale=0.43
        )
        k_pk_lat = mtp_kv_only.indexer_k_packed(
            w.indexer, hidden_1024, pos_1024, w.indexer_rope_emb
        )

    assert out_pe.shape == (p1024, 1, rope_dim)

    # Verify bit-for-bit parity against per-rank `update_sparse_mla_kv_cache_dcp_jax`!
    tq_tables = tq.make_mla_latent_tables()
    kv_c_j = jnp.asarray(kv_c_lat.view(torch.uint16).numpy()).view(jnp.bfloat16)
    k_pe_j = jnp.asarray(k_pe_q.view(-1, rope_dim).view(torch.uint8).numpy()).view(
        jnp.float8_e4m3fn
    )
    codes_p, rope_p = attention_interface._tq_pack_sparse_mla_latent(
        kv_c_j, k_pe_j, tq_tables
    )
    n_shards_got = np.split(nope_torch.numpy().view(np.uint32), dcp_size, axis=0)
    r_shards_got = np.split(rope_torch.numpy().view(np.uint32), dcp_size, axis=0)
    for r in range(dcp_size):
        want_n, want_r = kv_cache_utils.update_sparse_mla_kv_cache_dcp_jax(
            jnp.zeros(nope_spec.shape, nope_spec.jax_dtype),
            jnp.zeros(rope_spec.shape, rope_spec.jax_dtype),
            codes_p,
            rope_p,
            jnp.asarray([512, 512], jnp.int32),
            jnp.arange(1, 9, dtype=jnp.int32),
            jnp.asarray([0, 512, 1024], jnp.int32),
            jnp.int32(r),
            nope_spec=nope_spec,
            rope_spec=rope_spec,
            dcp_size=dcp_size,
            interleave_size=interleave_size,
        )
        np.testing.assert_array_equal(n_shards_got[r], np.asarray(want_n))
        np.testing.assert_array_equal(r_shards_got[r], np.asarray(want_r))
        assert n_shards_got[r].any()
        assert r_shards_got[r].any()
    want_idx = mla_op._cp_scatter_indexer_k(
        jax.device_put(
            jnp.zeros((dcp_size * idx_shape[0], *idx_shape[1:]), jnp.uint8), sharded
        ),
        jnp.asarray(k_pk_lat.numpy()),
        jnp.asarray([512, 512], jnp.int32),
        jnp.arange(1, 9, dtype=jnp.int32),
        jnp.asarray([0, 512, 1024], jnp.int32),
        mesh=dcp_mesh,
        cp_size=dcp_size,
        interleave_size=interleave_size,
        axis_name=DCP_AXIS_NAME,
        writer="xla",
    )
    np.testing.assert_array_equal(idx_torch_sharded.numpy(), np.asarray(want_idx))


