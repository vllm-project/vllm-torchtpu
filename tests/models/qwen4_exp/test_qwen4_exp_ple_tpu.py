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
"""TPU tests for Qwen4Exp fused PLE state transfer and chunked layer parity."""

from __future__ import annotations

import math
from types import SimpleNamespace
from typing import cast

import pytest
import torch
import torch.nn.functional as F
from transformers import Qwen4ExpTextConfig
from vllm.config import CacheConfig, DeviceConfig, VllmConfig, set_current_vllm_config
from vllm.forward_context import create_forward_context, override_forward_context
from vllm.model_executor import parameter as vllm_parameter
from vllm.model_executor.layers import linear as vllm_linear
from vllm.model_executor.layers import vocab_parallel_embedding as vpe
from vllm.v1.attention.backends.utils import resolve_kv_cache_layout

from vllm_torchtpu.layers.adapter.custom_ops.mamba_state_copy_op import (
    copy_mamba_state_blocks,
)
from vllm_torchtpu.models.qwen4_exp.adapter.ple import (
    ple_gate_conv,
    read_ngram_context,
)
from vllm_torchtpu.models.qwen4_exp.layers import ple as ple_mod
from vllm_torchtpu.models.qwen4_exp.layers.ple import (
    PLEStateCache,
    Qwen4ExpPLELayer,
)

pytestmark = pytest.mark.tpu_test

_HIDDEN = 128
_HC = 4
_EOS = 248044


def _make_pool(
    num_pages: int,
    dtype: torch.dtype,
    device: torch.device,
    page_tokens: int = 32,
) -> torch.Tensor:
    elem_bytes = dtype.itemsize
    return torch.zeros(
        (num_pages, page_tokens, 1, 4 // elem_bytes, 256), dtype=dtype, device=device
    )


def _ref_shift_right_ignore_eos(
    tokens: torch.Tensor, shift: int, eos: int
) -> torch.Tensor:
    positions = torch.arange(tokens.numel())
    eos_positions = torch.where(tokens == eos, positions, -1)
    previous_eos = torch.cat(
        [eos_positions.new_full((1,), -1), eos_positions.cummax(0).values[:-1]]
    )
    source = positions - shift
    valid = (positions - previous_eos - 1 >= shift) & (source >= 0)
    return torch.where(valid, tokens[source.clamp(min=0)], eos)


def _ref_ngram_ids(
    tokens: torch.Tensor,
    multipliers: torch.Tensor,
    sizes: torch.Tensor,
    offsets: torch.Tensor,
    eos: int,
    heads_per_ngram: int,
) -> torch.Tensor:
    ngram_size = multipliers.numel()
    history = torch.cat([torch.full((ngram_size - 1,), eos), tokens])
    shifted = [
        _ref_shift_right_ignore_eos(history, shift, eos) for shift in range(ngram_size)
    ]
    blocks = []
    for ngram in range(2, ngram_size + 1):
        heads = slice((ngram - 2) * heads_per_ngram, (ngram - 1) * heads_per_ngram)
        mixed = shifted[0] * multipliers[0]
        for index in range(1, ngram):
            mixed = mixed ^ (shifted[index] * multipliers[index])
        blocks.append(mixed.unsqueeze(-1) % sizes[heads] + offsets[heads])
    return torch.cat(blocks, dim=-1)[ngram_size - 1 :]


def _ref_rms_norm(
    x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6
) -> torch.Tensor:
    groups = x.float().unflatten(-1, (_HC, _HIDDEN))
    normed = groups * torch.rsqrt(groups.pow(2).mean(-1, keepdim=True) + eps)
    return normed.flatten(-2) * (1.0 + weight.float())


def _ref_ple(
    ple: Qwen4ExpPLELayer,
    raw_table: torch.Tensor,
    hidden_states: torch.Tensor,
    tokens: torch.Tensor,
) -> torch.Tensor:
    emb_mod = ple.ple_embedding
    ids = _ref_ngram_ids(
        tokens.to(torch.int64),
        emb_mod.layer_multipliers.cpu(),
        emb_mod.ngram_heads_vocab_sizes.cpu(),
        emb_mod.ngram_heads_offsets.cpu(),
        _EOS,
        emb_mod.heads_per_ngram,
    )
    embeddings = raw_table[ids].float().flatten(-2)
    key = _ref_rms_norm(
        embeddings @ ple.key_proj.weight.cpu().float().T, ple.norm_key.weight.cpu()
    )
    query = _ref_rms_norm(hidden_states.cpu().float(), ple.norm_query.weight.cpu())
    gate = (key * query).unflatten(-1, (_HC, _HIDDEN)).sum(-1, keepdim=True)
    gate = gate / math.sqrt(_HIDDEN)
    gate = gate.abs().clamp_min(1e-6).sqrt() * gate.sign()
    value = embeddings @ ple.value_proj.weight.cpu().float().T
    gated = (torch.sigmoid(gate) * value.unsqueeze(-2)).flatten(-2)
    dilation = ple.conv_dilation
    history = (ple.conv1d.weight.shape[-1] - 1) * dilation
    conv_input = F.pad(_ref_rms_norm(gated, ple.norm_conv.weight.cpu()).T, (history, 0))
    conv = F.conv1d(
        conv_input,
        ple.conv1d.weight.cpu().float(),
        groups=_HC * _HIDDEN,
        dilation=dilation,
    )
    return hidden_states.cpu().float() + gated + F.silu(conv.T)


@pytest.mark.parametrize(
    "pool_dtype",
    [torch.bfloat16, torch.float8_e4m3fn],
    ids=["bf16", "fp8"],
)
def test_ple_state_survives_copy_mamba_state_blocks(pool_dtype: torch.dtype) -> None:
    """PLE conv window + int32 n-gram context (including FP8-NaN bytes 0x7F/0xFF)
    survive copy_mamba_state_blocks bit-for-bit on BF16 and FP8 pools."""
    device = torch.device("tpu")
    torch.manual_seed(0)
    hc_hidden = _HC * _HIDDEN
    num_tokens = 64

    key = torch.randn(num_tokens, hc_hidden, dtype=torch.bfloat16, device=device)
    value = torch.randn(num_tokens, _HIDDEN, dtype=torch.bfloat16, device=device)
    hidden = torch.randn(num_tokens, hc_hidden, dtype=torch.bfloat16, device=device)
    # Place BF16 subnormal words (0x0003, 0x0001) and FP8 e4m3fn NaN bytes
    # (0x7F, 0xFF) in the last two tokens stored in the pool's n-gram context.
    tokens = torch.arange(num_tokens, dtype=torch.int32)
    tokens[10] = 0x00030001
    tokens[11] = 0x7FFF00FF
    input_ids = tokens.to(device)

    norm_weights = tuple(
        torch.randn(_HC, _HIDDEN, dtype=torch.bfloat16, device=device) for _ in range(3)
    )
    conv_weight = torch.randn(hc_hidden, 4, dtype=torch.bfloat16, device=device)
    pool = _make_pool(6, pool_dtype, device)

    qsl1 = torch.tensor([0, 12, 12], dtype=torch.int32, device=device)
    blocks1 = torch.tensor([1, 0], dtype=torch.int32, device=device)
    has_hist1 = torch.tensor([False, False], dtype=torch.bool, device=device)

    ple_gate_conv(
        key=key,
        value=value,
        hidden_states=hidden,
        input_ids=input_ids,
        pool=pool,
        block_ids=blocks1,
        has_history=has_hist1,
        query_start_loc=qsl1,
        norm_weights=norm_weights,
        conv_weight=conv_weight,
        pages_per_block=1,
        eos_token_id=_EOS,
        conv_dilation=3,
        rms_norm_eps=1e-6,
    )

    # Copy state block 1 -> block 3 via the runner's mamba block copy op.
    src = torch.tensor([1, 0], dtype=torch.int32, device=device)
    dst = torch.tensor([3, 0], dtype=torch.int32, device=device)
    copy_mamba_state_blocks([pool], src, dst)

    ctx_src = read_ngram_context(
        pool=pool,
        block_ids=torch.tensor([1], dtype=torch.int32, device=device),
        pages_per_block=1,
        hc_hidden=hc_hidden,
    ).cpu()
    ctx_dst = read_ngram_context(
        pool=pool,
        block_ids=torch.tensor([3], dtype=torch.int32, device=device),
        pages_per_block=1,
        hc_hidden=hc_hidden,
    ).cpu()
    assert torch.equal(
        ctx_src, torch.tensor([[0x00030001, 0x7FFF00FF]], dtype=torch.int32)
    )
    assert torch.equal(ctx_dst, ctx_src)

    # Run identical follow-up decode inputs reading from block 1, copied block 3,
    # and no-history block 0; blocks 1 and 3 must match bit-for-bit and differ
    # from the no-history baseline.
    key2 = torch.randn(num_tokens, hc_hidden, dtype=torch.bfloat16)
    val2 = torch.randn(num_tokens, _HIDDEN, dtype=torch.bfloat16)
    hid2 = torch.randn(num_tokens, hc_hidden, dtype=torch.bfloat16)
    key2[1:3] = key2[0]
    val2[1:3] = val2[0]
    hid2[1:3] = hid2[0]
    ids2 = torch.full((num_tokens,), 42, dtype=torch.int32, device=device)
    qsl2 = torch.tensor([0, 1, 2, 3], dtype=torch.int32, device=device)
    out = ple_gate_conv(
        key=key2.to(device),
        value=val2.to(device),
        hidden_states=hid2.to(device),
        input_ids=ids2,
        pool=pool,
        block_ids=torch.tensor([1, 3, 0], dtype=torch.int32, device=device),
        write_block_ids=torch.tensor([4, 5, 0], dtype=torch.int32, device=device),
        has_history=torch.tensor([True, True, False], dtype=torch.bool, device=device),
        query_start_loc=qsl2,
        norm_weights=norm_weights,
        conv_weight=conv_weight,
        pages_per_block=1,
        eos_token_id=_EOS,
        conv_dilation=3,
        rms_norm_eps=1e-6,
    ).cpu()
    assert torch.equal(out[0], out[1])
    assert not torch.equal(out[0], out[2])


@pytest.mark.parametrize(
    ("pool_dtype", "page_tokens"),
    [(torch.bfloat16, 32), (torch.float8_e4m3fn, 16)],
    ids=["bf16-1page", "fp8-2pages"],
)
def test_ple_layer_matches_reference_across_chunked_steps(
    monkeypatch: pytest.MonkeyPatch,
    pool_dtype: torch.dtype,
    page_tokens: int,
) -> None:
    """Full Qwen4ExpPLELayer (packed table + ple_gate_conv + PLEStateCache)
    matches _ref_ple across chunked steps on BF16 and multi-page FP8 pools."""
    for module in (vllm_linear, vllm_parameter, vpe):
        monkeypatch.setattr(module, "get_tensor_model_parallel_rank", lambda: 0)
        monkeypatch.setattr(module, "get_tensor_model_parallel_world_size", lambda: 1)
    monkeypatch.setattr(ple_mod, "tensor_model_parallel_all_reduce", lambda x: x)

    device = torch.device("tpu")
    torch.manual_seed(7)
    cfg = Qwen4ExpTextConfig(
        vocab_size=248320,
        hidden_size=_HIDDEN,
        hc_count=_HC,
        ngram_size=3,
        heads_per_ngram=2,
        ngram_vocab_size_base=64,
        make_ngram_vocab_size_divisible_by=16,
        ple_embed_dim=64,
        ple_conv_kernel_size=4,
        eos_token_id=_EOS,
        seed=1234,
        rms_norm_eps=1e-6,
    )
    vllm_config = VllmConfig(
        device_config=DeviceConfig(device="cpu"),
        cache_config=CacheConfig(block_size=32),
    )
    resolve_kv_cache_layout(vllm_config, [["LBNHC", "LBHNC"]])

    with (
        set_current_vllm_config(vllm_config),
        torch.device("cpu"),
    ):
        prev_dtype = torch.get_default_dtype()
        torch.set_default_dtype(torch.bfloat16)
        try:
            ple = Qwen4ExpPLELayer(cfg, 0, None, prefix="model.layers.1.ple")
            state = PLEStateCache(
                prefix="model.layers.1.ple",
                vllm_config=vllm_config,
                state_spec_layer=cast("PLEStateCache", SimpleNamespace()),
            )
        finally:
            torch.set_default_dtype(prev_dtype)

    with torch.no_grad():
        for p in ple.parameters():
            p.normal_(0.0, 0.25)
    raw_table = ple.ple_embedding.ngram_embedding.weight.detach().clone()

    ple = ple.to(device)
    ple.ple_embedding.ngram_embedding.process_weights_after_loading()
    assert ple.ple_embedding.ngram_embedding._packed_table is not None
    pages_per_block = 32 // page_tokens
    pool = _make_pool(6 * pages_per_block, pool_dtype, device, page_tokens=page_tokens)
    state.kv_cache = (pool,)

    seq0 = torch.tensor(
        [11, 22, 33, 44, _EOS, _EOS, 77, 88, 99, 101, 127, 255], dtype=torch.int32
    )
    seq1 = torch.tensor([_EOS, 6, 7, 8, 9, 10, 11, 12], dtype=torch.int32)
    h0 = torch.randn(seq0.numel(), _HC * _HIDDEN, dtype=torch.bfloat16)
    h1 = torch.randn(seq1.numel(), _HC * _HIDDEN, dtype=torch.bfloat16)

    def _run_step(
        step_ids: list[torch.Tensor],
        step_h: list[torch.Tensor],
        block_ids: list[int],
        seq_lens: list[int],
    ) -> list[torch.Tensor]:
        lens = [t.numel() for t in step_ids]
        total = sum(lens)
        pad = 64 - total
        ids_t = F.pad(torch.cat(step_ids), (0, pad), value=0).to(device)
        h_t = F.pad(torch.cat(step_h, dim=0), (0, 0, 0, pad)).to(device)
        qsl = torch.tensor([0, lens[0], total, total], dtype=torch.int32, device=device)
        md = SimpleNamespace(
            query_start_loc=qsl,
            seq_lens=torch.tensor([*seq_lens, 0], dtype=torch.int32, device=device),
            mamba_state_indices=torch.tensor(
                [*block_ids, 0], dtype=torch.int32, device=device
            ),
            mamba_ckpt_indices=None,
            mamba_prefill_ckpt_offsets=None,
            mamba_prefill_ckpt_indices=None,
        )
        ctx = create_forward_context(
            {"model.layers.1.ple": md}, vllm_config=vllm_config
        )
        with torch.no_grad(), override_forward_context(ctx):
            out = ple(h_t, ids_t, state).cpu()
        return [out[: lens[0]], out[lens[0] : total]]

    # 3 chunked steps splitting right across the EOS boundaries.
    chunks = [((0, 5), (0, 2)), ((5, 6), (2, 6)), ((6, 12), (6, 8))]
    outs0: list[torch.Tensor] = []
    outs1: list[torch.Tensor] = []
    for (s0, e0), (s1, e1) in chunks:
        o0, o1 = _run_step(
            [seq0[s0:e0], seq1[s1:e1]],
            [h0[s0:e0], h1[s1:e1]],
            [1, 2],
            [e0, e1],
        )
        outs0.append(o0)
        outs1.append(o1)

    got0 = torch.cat(outs0, dim=0).float()
    got1 = torch.cat(outs1, dim=0).float()
    ref0 = _ref_ple(ple, raw_table, h0, seq0)
    ref1 = _ref_ple(ple, raw_table, h1, seq1)
    torch.testing.assert_close(got0, ref0, rtol=3e-2, atol=3e-2)
    torch.testing.assert_close(got1, ref1, rtol=3e-2, atol=3e-2)
