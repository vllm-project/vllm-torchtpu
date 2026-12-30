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
"""CPU parity and gating tests for TPU_DCP_Q_AG_FP8."""

from __future__ import annotations

import types

import jax.numpy as jnp
import numpy as np
import pytest
import torch

from vllm_torchtpu import envs
from vllm_torchtpu.layers.adapter import cp_attention


class _FakeDcpGroup:
    def __init__(self, world_size: int):
        self.world_size = world_size
        self.calls: list[tuple[torch.dtype, tuple[int, ...], int]] = []

    def all_gather(self, tensor: torch.Tensor, dim: int = 0) -> torch.Tensor:
        self.calls.append((tensor.dtype, tuple(tensor.shape), dim))
        # Replicate across dim while preserving exact bit values.
        return torch.cat([tensor] * self.world_size, dim=dim)


def _run_forward(
    monkeypatch,
    *,
    query: torch.Tensor,
    dcp_world_size: int,
    fp8_mode: str = "all",
    flag: bool,
    direct_flag: bool = False,
    kv_quant_dtype=torch.float8_e4m3fn,
    kv_cache_dtype=torch.float8_e4m3fn,
    k_scale=0.5,
    v_scale=0.25,
):
    monkeypatch.setattr(envs, "TPU_DCP_Q_AG_FP8", flag)
    monkeypatch.setattr(envs, "TPU_DCP_Q_AG_FP8_DIRECT", direct_flag)
    monkeypatch.setattr(envs, "TPU_BATCHED_RPA_FP8_MODE", fp8_mode)
    group = _FakeDcpGroup(dcp_world_size)
    monkeypatch.setattr(cp_attention, "get_dcp_group", lambda: group)
    monkeypatch.setattr(cp_attention, "synchronize_tensors", lambda *a, **kw: None)

    seen: dict[str, object] = {}

    def _cache_kernel(kv_cache, q_ag, *args):
        seen["cache_q"] = q_ag
        lse = torch.zeros(q_ag.shape[:2], dtype=torch.bfloat16)
        out = torch.zeros(q_ag.shape, dtype=torch.bfloat16)
        return out, lse

    def _new_kernel(kv_cache, q_orig, *args):
        seen["new_q"] = q_orig
        lse = torch.zeros(q_orig.shape[:2], dtype=torch.float32)
        return torch.zeros_like(q_orig), lse

    def _build(**kw):
        seen["direct_fp8_q"] = kw.get("direct_fp8_q")
        return _cache_kernel, _new_kernel

    monkeypatch.setattr(
        cp_attention,
        "build_dcp_kernels",
        _build,
    )
    monkeypatch.setattr(
        cp_attention,
        "cp_lse_ag_out_rs",
        lambda out, lse, grp, return_lse=True: (
            out[:, : query.shape[1]],
            lse[:, : query.shape[1]],
        ),
    )

    layer = types.SimpleNamespace(_k_scale_float=k_scale, _v_scale_float=v_scale)
    kv_cache = torch.empty((1,), dtype=kv_cache_dtype)
    meta = types.SimpleNamespace(
        seq_lens=torch.zeros((1,), dtype=torch.int32),
        block_tables=torch.zeros((1,), dtype=torch.int32),
        query_start_loc=torch.zeros((2,), dtype=torch.int32),
        request_distribution=torch.zeros((3,), dtype=torch.int32),
    )
    out = cp_attention.forward_with_dcp(
        layer=layer,
        query=query,
        key=torch.zeros((query.shape[0], 1, query.shape[2]), dtype=query.dtype),
        value=torch.zeros((query.shape[0], 1, query.shape[2]), dtype=query.dtype),
        kv_cache=kv_cache,
        attn_metadata=meta,
        sliding_window=None,
        sm_scale=query.shape[2] ** -0.5,
        logits_soft_cap=None,
        kv_cache_quantized_dtype=kv_quant_dtype,
        dcp_world_size=dcp_world_size,
        dcp_rank=0,
    )
    return group, seen, out


def test_default_env_is_off():
    assert envs.TPU_DCP_Q_AG_FP8 is False


@pytest.mark.parametrize("dcp_world_size", [2, 4])
def test_dcp_q_ag_fp8_matches_e4m3_quantized_query_reference(
    monkeypatch, dcp_world_size
):
    # Cover ties between E4M3FN representable values, tiny subnormals, +/-0.0,
    # exact bounds +/-448.0, and out-of-range values +/-1000.0.
    specials = torch.tensor(
        [
            0.0,
            -0.0,
            1e-4,
            -1e-4,
            2.0**-9,  # smallest E4M3FN subnormal
            2.0**-10,  # halfway tie to 0 / smallest subnormal
            1.0,
            1.0625,  # halfway tie between 1.0 and 1.125
            1.1875,  # halfway tie between 1.125 and 1.25
            448.0,
            -448.0,
            1000.0,
            -1000.0,
            3.5,
            -7.25,
            256.0,
        ],
        dtype=torch.bfloat16,
    )
    query = specials.reshape(2, 1, 8).repeat(1, 2, 1)  # [T=2, H=2, D=8]
    group, seen, out = _run_forward(
        monkeypatch,
        query=query,
        dcp_world_size=dcp_world_size,
        flag=True,
    )
    assert group.calls == [(torch.uint8, tuple(query.shape), 1)]
    assert seen["cache_q"].dtype == torch.bfloat16
    assert out.dtype == torch.bfloat16
    # NEW_TOKENS_ONLY must receive the untouched original BF16 query tensor.
    assert seen["new_q"] is query

    # Verify exact match with lossy E4M3FN clip+cast reference.
    q_np = query.float().numpy()
    jax_fp8 = jnp.clip(jnp.asarray(q_np, dtype=jnp.bfloat16), -448.0, 448.0).astype(
        jnp.float8_e4m3fn
    )
    jax_rt = np.asarray(jax_fp8.astype(jnp.bfloat16).view(jnp.uint16))
    got_per_shard = seen["cache_q"][:, : query.shape[1]].view(torch.uint16).numpy()
    np.testing.assert_array_equal(got_per_shard, jax_rt)
    # Full gathered tensor matches repeating each shard cleanly.
    for r in range(dcp_world_size):
        sl = seen["cache_q"][:, r * query.shape[1] : (r + 1) * query.shape[1]]
        np.testing.assert_array_equal(sl.view(torch.uint16).numpy(), jax_rt)


@pytest.mark.parametrize(
    "fp8_mode,dcp_world_size,flag,query_dtype,kv_quant_dtype,kv_cache_dtype,k_scale",
    [
        (
            "prefill",
            2,
            True,
            torch.bfloat16,
            torch.float8_e4m3fn,
            torch.float8_e4m3fn,
            0.5,
        ),
        ("off", 2, True, torch.bfloat16, torch.float8_e4m3fn, torch.float8_e4m3fn, 0.5),
        ("all", 1, True, torch.bfloat16, torch.float8_e4m3fn, torch.float8_e4m3fn, 0.5),
        (
            "all",
            2,
            False,
            torch.bfloat16,
            torch.float8_e4m3fn,
            torch.float8_e4m3fn,
            0.5,
        ),
        ("all", 2, True, torch.float32, torch.float8_e4m3fn, torch.float8_e4m3fn, 0.5),
        ("all", 2, True, torch.bfloat16, None, torch.bfloat16, None),
        ("all", 2, True, torch.bfloat16, torch.float8_e4m3fn, torch.bfloat16, 0.5),
        (
            "all",
            2,
            True,
            torch.bfloat16,
            torch.float8_e4m3fn,
            torch.float8_e4m3fn,
            torch.ones((1,)),
        ),
    ],
)
def test_dcp_q_ag_fp8_fallbacks_to_bf16_all_gather(
    monkeypatch,
    fp8_mode,
    dcp_world_size,
    flag,
    query_dtype,
    kv_quant_dtype,
    kv_cache_dtype,
    k_scale,
):
    query = torch.randn((2, 2, 8), dtype=query_dtype)
    group, seen, _ = _run_forward(
        monkeypatch,
        query=query,
        dcp_world_size=dcp_world_size,
        fp8_mode=fp8_mode,
        flag=flag,
        kv_quant_dtype=kv_quant_dtype,
        kv_cache_dtype=kv_cache_dtype,
        k_scale=k_scale,
    )
    assert group.calls == [(query_dtype, tuple(query.shape), 1)]
    torch.testing.assert_close(seen["cache_q"][:, : query.shape[1]], query)
    assert seen["new_q"] is query


def test_dcp_q_ag_fp8_direct_passes_uint8_without_bf16_roundtrip(monkeypatch):
    assert envs.TPU_DCP_Q_AG_FP8_DIRECT is False
    specials = torch.tensor(
        [
            0.0,
            -0.0,
            2.0**-9,
            1.0,
            1.0625,
            448.0,
            -448.0,
            1000.0,
            -1000.0,
            3.5,
            -7.25,
            256.0,
            0.5,
            -0.25,
            16.0,
            -32.0,
        ],
        dtype=torch.bfloat16,
    )
    query = specials.reshape(2, 1, 8).repeat(1, 2, 1)
    group, seen, out = _run_forward(
        monkeypatch,
        query=query,
        dcp_world_size=2,
        flag=True,
        direct_flag=True,
    )
    assert group.calls == [(torch.uint8, tuple(query.shape), 1)]
    assert seen["direct_fp8_q"] is True
    assert seen["cache_q"].dtype == torch.uint8
    assert seen["new_q"] is query
    assert out.dtype == torch.bfloat16
    expected_u8 = (
        torch.clamp(query, min=-448.0, max=448.0)
        .to(torch.float8_e4m3fn)
        .view(torch.uint8)
    )
    np.testing.assert_array_equal(
        seen["cache_q"][:, : query.shape[1]].numpy(), expected_u8.numpy()
    )
    # TPU_DCP_Q_AG_FP8_DIRECT=1 without TPU_DCP_Q_AG_FP8=1 raises ValueError.
    with pytest.raises(ValueError, match="TPU_DCP_Q_AG_FP8_DIRECT=1 requires"):
        _run_forward(
            monkeypatch,
            query=query,
            dcp_world_size=2,
            flag=False,
            direct_flag=True,
        )
