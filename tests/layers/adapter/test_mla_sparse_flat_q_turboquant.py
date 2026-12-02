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
"""TPU_MLA_SPARSE_FLAT_Q is a no-op on TurboQuant KV cache layers.

The flag hands the DCP sparse MLA path the 2-D q `[T, H * 256]`. The
TurboQuant kernel loads q per head and fails on that layout, so a layer whose
KV cache is TurboQuant must get the 3-D per-head q, bit for bit what it gets
with the flag off, while an FP8 layer keeps the 2-D q. Checked on the MLA
wrapper's served decode-prologue wiring (query replication, NeoX rope
layout), with the attention layer recording what it is handed.
"""

from unittest.mock import MagicMock

import pytest
import torch

from tests.layers.adapter.test_mla_rope_neox_permute import (
    QK,
    V_DIM,
    _inputs,
    _wrapper,
)
from vllm_torchtpu.layers.adapter import attention as attn_mod
from vllm_torchtpu.layers.adapter.custom_ops.mla_attention_op import (
    VllmMultiHeadLatentAttentionWrapper,
)
from vllm_torchtpu.layers.core.turboquant import TURBOQUANT_KV_CACHE_DTYPES

TOKENS = 16
HEADS = 4
GROUP = 4
TQ_DTYPE = "turboquant_4bit_nc"


def _q_handed(kv_cache_dtype: str, flat_q: bool, monkeypatch) -> tuple:
    """`q_dcp_replicated` the attention layer gets from one decode forward."""
    if flat_q:
        monkeypatch.setenv("TPU_MLA_SPARSE_FLAT_Q", "1")
    else:
        monkeypatch.delenv("TPU_MLA_SPARSE_FLAT_Q", raising=False)
    monkeypatch.setenv("TPU_MLA_SPARSE_SPLIT_Q", "1")
    hidden, positions = _inputs(TOKENS, seed=11)
    w = _wrapper(heads=HEADS, group_size=GROUP, rank_in_group=1)
    w.permute_rope_to_half_split()
    w.decode_prologue = True
    w.mla_attn = MagicMock(return_value=torch.zeros((TOKENS, HEADS * V_DIM)))
    w.mla_attn.kv_cache_dtype = kv_cache_dtype
    # One thread: the flag-on and flag-off forwards are compared bit for bit.
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        VllmMultiHeadLatentAttentionWrapper.forward(
            w, positions=positions, hidden_states=hidden
        )
    finally:
        torch.set_num_threads(threads)
    rep = w.mla_attn.call_args.kwargs.get("q_dcp_replicated")
    assert rep is not None and len(rep) == 3
    return rep


def test_turboquant_layer_gets_per_head_q_with_flag_on(monkeypatch):
    """Flag on, TurboQuant cache: (q_nope, raw q head, table) as 3-D tensors,
    bit-identical to the flag-off operands."""
    on = _q_handed(TQ_DTYPE, True, monkeypatch)
    off = _q_handed(TQ_DTYPE, False, monkeypatch)
    q_nope, q_raw, tab = on
    assert q_nope.dim() == 3 and q_raw.dim() == 3
    assert q_raw.shape == (TOKENS, HEADS * GROUP, QK)
    assert tab.shape == (TOKENS, 2, 128)
    for got, want in zip(on, off):
        assert got.shape == want.shape
        assert torch.equal(got, want)


def test_fp8_layer_keeps_flat_q_with_flag_on(monkeypatch):
    """Positive control: flag on, FP8 cache: both q slots are the same 2-D
    `[T, H * 256]` q, the flag-off raw q head's values unchanged."""
    on = _q_handed("fp8", True, monkeypatch)
    off = _q_handed("fp8", False, monkeypatch)
    q_flat, q_pe_flat, tab = on
    assert q_flat.dim() == 2 and q_pe_flat.dim() == 2
    assert q_flat.shape == (TOKENS, HEADS * GROUP * QK)
    assert torch.equal(q_flat, q_pe_flat)
    assert torch.equal(q_pe_flat, off[1].reshape(TOKENS, -1))
    assert torch.equal(tab, off[2])


def test_turboquant_flag_on_warns_once_per_message(monkeypatch):
    """The ignored flag is reported through `warning_once` (one line per
    process however many layers and buckets trace); FP8 layers stay silent."""
    fake = MagicMock()
    monkeypatch.setattr(attn_mod, "logger", fake)
    _q_handed("fp8", True, monkeypatch)
    assert not fake.warning_once.called
    _q_handed(TQ_DTYPE, True, monkeypatch)
    _q_handed(TQ_DTYPE, True, monkeypatch)
    assert fake.warning_once.called
    assert not fake.warning.called
    calls = {c.args for c in fake.warning_once.call_args_list}
    assert len(calls) == 1
    (args,) = calls
    assert "TPU_MLA_SPARSE_FLAT_Q" in args[0] and args[1] == TQ_DTYPE


@pytest.mark.parametrize("cache_dtype", TURBOQUANT_KV_CACHE_DTYPES)
def test_helper_off_for_every_turboquant_dtype(cache_dtype, monkeypatch):
    monkeypatch.setenv("TPU_MLA_SPARSE_FLAT_Q", "1")
    layer = MagicMock(kv_cache_dtype=cache_dtype)
    assert attn_mod.sparse_flat_q_enabled(layer) is False


@pytest.mark.parametrize("cache_dtype", ["fp8", "fp8_e4m3", "auto", None])
def test_helper_follows_flag_for_other_caches(cache_dtype, monkeypatch):
    layer = MagicMock(kv_cache_dtype=cache_dtype)
    monkeypatch.setenv("TPU_MLA_SPARSE_FLAT_Q", "1")
    assert attn_mod.sparse_flat_q_enabled(layer) is True
    monkeypatch.delenv("TPU_MLA_SPARSE_FLAT_Q", raising=False)
    assert attn_mod.sparse_flat_q_enabled(layer) is False


@pytest.mark.parametrize(
    "cache_dtype",
    ["turboquant_4bit_nc", "fp8", "fp8_e4m3", "fp8_ds_mla", "auto", None],
)
def test_fused_qb_flat_q_helper_enabled_for_mla_turboquant_and_fp8(
    cache_dtype, monkeypatch
):
    """TPU_PREFILL_FUSED_QB_ABSORB_FLAT_Q is enabled on `turboquant_4bit_nc`
    as well as FP8 / auto KV caches without emitting any warning."""
    fake = MagicMock()
    monkeypatch.setattr(attn_mod, "logger", fake)
    layer = MagicMock(kv_cache_dtype=cache_dtype)
    monkeypatch.setenv("TPU_PREFILL_FUSED_QB_ABSORB_FLAT_Q", "1")
    assert attn_mod.fused_qb_flat_q_enabled(layer) is True
    assert not fake.warning_once.called
    monkeypatch.delenv("TPU_PREFILL_FUSED_QB_ABSORB_FLAT_Q", raising=False)
    assert attn_mod.fused_qb_flat_q_enabled(layer) is False


@pytest.mark.parametrize(
    "cache_dtype",
    ["turboquant_k8v4", "turboquant_k3v4_nc", "turboquant_3bit_nc"],
)
def test_fused_qb_flat_q_helper_off_for_non_mla_turboquant_dtypes(
    cache_dtype, monkeypatch
):
    """Non-MLA TurboQuant presets warn once and fall back to 3-D."""
    fake = MagicMock()
    monkeypatch.setattr(attn_mod, "logger", fake)
    layer = MagicMock(kv_cache_dtype=cache_dtype)
    monkeypatch.setenv("TPU_PREFILL_FUSED_QB_ABSORB_FLAT_Q", "1")
    assert attn_mod.fused_qb_flat_q_enabled(layer) is False
    assert fake.warning_once.called


@pytest.mark.parametrize("decode_tokens", [16, 128])
def test_turboquant_decode_unaffected_by_prefill_fused_qb_flat_q(
    decode_tokens, monkeypatch
):
    """Decode buckets (`T <= 128`) on `turboquant_4bit_nc` stay 100% 3-D and
    bit-identical when `TPU_PREFILL_FUSED_QB_ABSORB_FLAT_Q=1`."""
    from vllm.compilation import backends as vllm_compilation_backends

    monkeypatch.setattr(vllm_compilation_backends, "model_tag", "backbone")
    monkeypatch.setenv("TPU_MLA_SPARSE_SPLIT_Q", "1")
    monkeypatch.setenv("TPU_PREFILL_FUSED_QB_ABSORB", "1")
    monkeypatch.setenv("TPU_MLA_ABSORB_Q_FROM_HEAD", "1")

    def run_decode(flat_prefill: bool):
        if flat_prefill:
            monkeypatch.setenv("TPU_PREFILL_FUSED_QB_ABSORB_FLAT_Q", "1")
        else:
            monkeypatch.delenv(
                "TPU_PREFILL_FUSED_QB_ABSORB_FLAT_Q", raising=False
            )
        hidden, positions = _inputs(decode_tokens, seed=29)
        w = _wrapper(heads=HEADS, group_size=GROUP, rank_in_group=0)
        w.permute_rope_to_half_split()
        w.decode_prologue = True
        w.mla_attn = MagicMock(
            return_value=torch.zeros((decode_tokens, HEADS * V_DIM))
        )
        w.mla_attn.kv_cache_dtype = TQ_DTYPE
        w.mla_attn.W_UK_T_dcp_qrep = torch.zeros(HEADS * GROUP, 192, 512)
        w.mla_attn.W_UK_T_dcp_qrep_scale = None
        threads = torch.get_num_threads()
        torch.set_num_threads(1)
        try:
            VllmMultiHeadLatentAttentionWrapper.forward(
                w, positions=positions, hidden_states=hidden
            )
        finally:
            torch.set_num_threads(threads)
        kw = w.mla_attn.call_args.kwargs
        return kw["q_dcp_replicated"], kw["ql_nope_absorbed"]

    rep_on, abs_on = run_decode(True)
    rep_off, abs_off = run_decode(False)
    assert abs_on is None and abs_off is None
    assert rep_on[0].dim() == 3 and rep_on[1].dim() == 3
    for got, want in zip(rep_on, rep_off):
        assert got.shape == want.shape
        assert torch.equal(got, want)


def test_turboquant_prefill_standalone_emits_flat_2d_q(monkeypatch):
    """Prefill (`T = 512 > 128`) on `turboquant_4bit_nc` with
    `TPU_PREFILL_FUSED_QB_ABSORB_FLAT_Q=1` routes standalone prefill through
    `_STANDALONE_FUSED_QB_ABSORB_FLAT_OP` and hands 2-D `ql_nope_absorbed`
    `[T, H * 512]` + 2-D `q` `[T, H * 128]` to `mla_attn` without warning."""
    from types import SimpleNamespace
    from vllm.compilation import backends as vllm_compilation_backends
    from vllm_torchtpu.layers.adapter.custom_ops import mla_attention_op as mao

    tokens = 512
    total_heads = HEADS * GROUP
    fake_log = MagicMock()
    monkeypatch.setattr(attn_mod, "logger", fake_log)
    monkeypatch.setenv("TPU_PREFILL_FUSED_QB_ABSORB", "1")
    monkeypatch.setenv("TPU_PREFILL_FUSED_QB_ABSORB_FLAT_Q", "1")
    monkeypatch.setenv("TPU_MLA_ABSORB_Q_FROM_HEAD", "1")
    monkeypatch.setenv("TPU_MLA_SPARSE_SPLIT_Q", "1")
    monkeypatch.setattr(vllm_compilation_backends, "model_tag", "backbone")

    hidden, positions = _inputs(tokens, seed=37)
    w = _wrapper(heads=HEADS, group_size=GROUP, rank_in_group=0)
    w.permute_rope_to_half_split()
    w.decode_prologue = True
    w.mla_attn = MagicMock(return_value=torch.zeros((tokens, HEADS * V_DIM)))
    w.mla_attn.kv_cache_dtype = TQ_DTYPE
    w.mla_attn.W_UK_T_dcp_qrep = torch.zeros(total_heads, 192, 512)
    w.mla_attn.W_UK_T_dcp_qrep_scale = None
    w.q_b_proj.weight_scale = torch.ones(
        total_heads * QK, dtype=torch.float32
    )

    class _FakeTPUNorm(torch.nn.Module):
        def forward(self, x):
            return SimpleNamespace(
                device=SimpleNamespace(type="tpu"),
                dtype=torch.bfloat16,
                dim=lambda: 2,
                shape=(tokens, x.shape[-1]),
            )

    w.q_a_layernorm = _FakeTPUNorm()
    monkeypatch.setattr(mao, "is_xla_fp8_projection", lambda layer: True)
    flat_calls = []
    monkeypatch.setattr(
        mao,
        "_STANDALONE_FUSED_QB_ABSORB_FLAT_OP",
        lambda qc, wq, sq, wuk: (
            flat_calls.append(qc.shape),
            (
                torch.zeros(tokens, total_heads * 512, dtype=hidden.dtype),
                torch.zeros(tokens, total_heads * 128, dtype=hidden.dtype),
            ),
        )[1],
    )
    monkeypatch.setattr(
        mao,
        "_STANDALONE_FUSED_QB_ABSORB_OP",
        lambda *a: pytest.fail("3-D standalone op should not run on TQ flat Q"),
    )

    VllmMultiHeadLatentAttentionWrapper.forward(
        w, positions=positions, hidden_states=hidden
    )
    assert len(flat_calls) == 1
    assert not fake_log.warning_once.called
    kw = w.mla_attn.call_args.kwargs
    assert kw["ql_nope_absorbed"].shape == (tokens, total_heads * 512)
    q_nope_rep, q_pe_rep, tab_rep = kw["q_dcp_replicated"]
    assert q_nope_rep.shape == (tokens, total_heads * 128)
    assert q_pe_rep.shape == (tokens, total_heads * 128)
    assert tab_rep.shape == (tokens, 2, 128)
