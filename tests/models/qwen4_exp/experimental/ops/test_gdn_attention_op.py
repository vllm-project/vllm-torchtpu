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
"""CPU checks of the model-owned GDN op paths that run without a chip: its
options, the per-forward step metadata memo (VLLM_TPU_GDN_HOIST_METADATA), the
sequence-parallel half metadata, the k-major conv weight
(VLLM_TPU_GDN_CONV_WEIGHT_KMAJOR) and the step kernel metadata limits check
(VLLM_TPU_GDN_STEP_KERNEL_METADATA)."""

import inspect
from types import SimpleNamespace

import pytest
import torch

from vllm_torchtpu.models.qwen4_exp.experimental import gdn
from vllm_torchtpu.models.qwen4_exp.experimental.ops import (
    gdn_attention_op as op,
)

_Layer = op.VllmGatedDeltaNetAttention


def test_configure_rejects_unknown_options():
    with pytest.raises(KeyError, match="unknown gdn_attention_op options"):
        op.configure(NO_SUCH_OPTION=True)


def test_step_metadata_cache_memoizes_per_group_and_kind():
    cache = op.GdnStepMetadataCache()
    group_a, group_b = SimpleNamespace(), SimpleNamespace()
    calls = []

    def build(tag):
        def fn():
            calls.append(tag)
            return (torch.tensor([len(calls)]),)

        return fn

    first = cache.get(group_a, build("a"))
    assert cache.get(group_a, build("a-again")) is first
    assert cache.get(group_b, build("b")) is not first
    kernel = cache.get(group_a, build("a-kernel"), kind="kernel")
    assert kernel is not first
    assert cache.get(group_a, build("x"), kind="kernel") is kernel
    assert calls == ["a", "b", "a-kernel"]


class _SpPlan:
    def __init__(self, resume):
        self.resume = resume

    def gdn(self, attn_metadata, qsl, seq_lens, distribution, g, ckpt_offsets):
        assert g == 1 and ckpt_offsets is None
        return SimpleNamespace(
            resume_from_carry=self.resume,
            query_start_loc=qsl[:2],
            seq_lens=seq_lens[:1],
            distribution=distribution + 1,
        )


def test_half_step_reads_checkpoint_zero_for_carried_requests():
    md = SimpleNamespace(
        query_start_loc=torch.tensor([0, 3, 5]), seq_lens=torch.tensor([7, 9])
    )
    state_indices = torch.tensor([4, 2], dtype=torch.int32)
    offsets = torch.tensor([0, 0, 3, 0, 2, 0])
    dist = torch.tensor([0, 2, 2])
    resume = torch.tensor([True, False])
    half, qsl, seq_lens, got_dist, got = op._half_step(
        (_SpPlan(resume), 1), md, state_indices, dist, offsets
    )
    assert half.resume_from_carry is resume
    assert qsl.tolist() == [0, 3] and seq_lens.tolist() == [7]
    assert got_dist.tolist() == [1, 3, 3]
    # Request 0 (state block 4) continues from the earlier half: offset 0.
    assert got.tolist() == [0, 0, 3, 0, 0, 0]
    assert offsets.tolist() == [0, 0, 3, 0, 2, 0]  # the step's buffer is kept
    *_, unchanged = op._half_step((_SpPlan(None), 1), md, state_indices, dist, offsets)
    assert unchanged is offsets


class _ConvOwner(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1d = torch.nn.Conv1d(6, 6, 4, groups=6, bias=False)


@pytest.mark.parametrize("kmajor", [False, True])
def test_conv_weight_layout_follows_the_option(monkeypatch, kmajor):
    monkeypatch.setitem(op._OPTIONS, "GDN_CONV_WEIGHT_KMAJOR", kmajor)
    layer = _ConvOwner()
    want = layer.conv1d.weight.detach().clone()
    _Layer.process_weights_after_loading(layer)
    torch.testing.assert_close(layer.conv1d.weight.detach(), want)
    got = _Layer._pooled_conv_weight(layer)
    if kmajor:
        assert got.dtype == torch.float32 and got.shape == (4, 1, 6)
        torch.testing.assert_close(got, want.permute(2, 1, 0))
    else:
        assert got is layer.conv1d.weight
        assert not hasattr(layer, "conv_weight_kmajor")


@pytest.mark.parametrize("max_tokens,max_seqs", [(0, 8), (2048, 0), (None, 8)])
def test_step_kernel_metadata_needs_scheduler_limits(monkeypatch, max_tokens, max_seqs):
    scheduler = SimpleNamespace(
        max_num_batched_tokens=max_tokens, max_num_seqs=max_seqs
    )
    monkeypatch.setattr(
        op,
        "get_vllm_model_wrapper_context",
        lambda: SimpleNamespace(
            vllm_config=SimpleNamespace(scheduler_config=scheduler), mesh=None
        ),
    )
    layer = SimpleNamespace(
        num_v_heads=8,
        tp_size=1,
        tp_head_geometry=SimpleNamespace(local_num_kq_heads=4),
        head_k_dim=128,
        head_v_dim=128,
        conv_kernel_size=4,
        get_state_dtype=lambda: (torch.bfloat16, torch.float32),
        _pooled_conv_state_dtype=torch.bfloat16,
        num_spec=0,
    )
    with pytest.raises(ValueError, match="sizes the step metadata"):
        _Layer._build_pooled_gdn_op(layer, kernel_metadata="step")


@pytest.mark.parametrize(
    "layer_cls", [op.VllmGatedDeltaNetAttention, gdn.Qwen4ExpGatedDeltaNetAttention]
)
def test_prepare_input_is_static_with_the_shared_signature(layer_cls):
    # The shared op calls it off the class (no layer bound), as `run` does.
    assert isinstance(
        inspect.getattr_static(layer_cls, "_prepare_pooled_gdn_input"), staticmethod
    )
    assert inspect.signature(layer_cls._prepare_pooled_gdn_input) == inspect.signature(
        op.VllmGatedDeltaNetAttention._prepare_pooled_gdn_input
    )


def test_base_prepare_input_keeps_the_projection():
    qkv = object()
    prepare = op.VllmGatedDeltaNetAttention._prepare_pooled_gdn_input
    assert prepare(qkv, torch.zeros(3), None, 2) is qkv


def test_qwen_prepare_input_sizes_verify_windows(monkeypatch):
    calls = []
    monkeypatch.setattr(
        gdn, "prepare_gdn_input", lambda *args: calls.append(args) or "prepared"
    )
    prepare = gdn.Qwen4ExpGatedDeltaNetAttention._prepare_pooled_gdn_input
    qkv, mesh = object(), object()
    assert prepare(qkv, torch.zeros(5), mesh, 3) == "prepared"
    assert calls == [(qkv, 5 * (3 + 1), mesh)]
