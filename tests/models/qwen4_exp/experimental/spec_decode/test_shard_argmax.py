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
"""VLLM_TPU_DRAFT_SHARD_ARGMAX: the per-shard argmax + candidate all-gather picks
exactly the token the full-logits argmax picks (CPU)."""

import sys
import types

import pytest
import torch
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.vocab_parallel_embedding import (
    VocabParallelEmbedding,
)

from tests.models.qwen4_exp.experimental.qwen38_test_utils import set_features
from vllm_torchtpu.models.qwen4_exp.experimental.spec_decode import shard_argmax
from vllm_torchtpu.models.qwen4_exp.experimental.spec_decode.shard_argmax import (
    combine_candidates,
    greedy_draft_token,
    local_candidates,
)


def _padded(org, tp):
    return -(-org // 64) * 64 + (0 if (-(-org // 64) * 64) % tp == 0 else 64)


def _logits(rows, org, tp, dtype, seed):
    """Small-integer logits (many exact ties, also across shard boundaries),
    huge values in the vocab padding (must never win), some -inf."""
    g = torch.Generator().manual_seed(seed)
    vpad = _padded(org, tp)
    x = torch.randint(-4, 4, (rows, vpad), generator=g).to(dtype)
    x[:, org:] = 1e4  # padding beats everything unless masked
    x[0] = 3  # whole row tied: lowest id wins
    shard = vpad // tp
    x[1] = -5
    x[1, shard - 1] = 7  # tie right at a shard boundary
    x[1, shard] = 7
    x[2, : org // 2] = float("-inf")
    return x


def _sharded_pick(full, org, tp):
    shard = full.shape[-1] // tp
    cands = [
        local_candidates(full[:, r * shard : (r + 1) * shard], r, org)
        for r in range(tp)
    ]
    return combine_candidates(torch.cat(cands, dim=-1))  # all_gather(dim=-1) order


@pytest.mark.parametrize("tp", [2, 4, 8])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("org", [1000, 151936, 64 * 8 + 3])
def test_shard_pick_equals_full_argmax(tp, dtype, org):
    rows = 37 if org < 10000 else 5
    full = _logits(rows, org, tp, dtype, seed=tp * 7 + org)
    want = full[:, :org].argmax(dim=-1).to(torch.int32)
    got = _sharded_pick(full, org, tp)
    assert got.dtype == torch.int32
    torch.testing.assert_close(got, want, rtol=0, atol=0)
    assert int(got[0]) == 0 and int(got[1]) == full.shape[-1] // tp - 1


def test_positive_control_unmasked_padding_would_differ():
    tp, org = 4, 1000
    full = _logits(9, org, tp, torch.float32, seed=1)
    shard = full.shape[-1] // tp
    cands = [
        local_candidates(full[:, r * shard : (r + 1) * shard], r, full.shape[-1])
        for r in range(tp)
    ]  # no padding mask
    assert (
        combine_candidates(torch.cat(cands, -1))[3:] >= org
    ).all()  # rows 0-2 overwrite the padding


class _Head(VocabParallelEmbedding):
    """A vocab-parallel head with only the shard fields `_usable` reads."""

    def __init__(self, tp, rank, vpad, added=0):
        torch.nn.Module.__init__(self)
        self.tp_size, self.tp_rank = tp, rank
        self.shard_indices = VocabParallelEmbedding._get_indices(
            vpad + (tp * 64 if added else 0), vpad, vpad + added, vpad, rank, tp
        )


class _LP(LogitsProcessor):
    def __init__(self, full, tp, rank, org, soft_cap, scale):
        torch.nn.Module.__init__(self)
        self.full, self.tp, self.rank = full, tp, rank
        self.org_vocab_size, self.soft_cap, self.scale = org, soft_cap, scale
        self.logits_as_input, self.use_all_gather = False, True

    def _get_logits(self, hidden, head, bias, skip_gather=False):
        assert skip_gather
        shard = self.full.shape[-1] // self.tp
        return self.full[:, self.rank * shard : (self.rank + 1) * shard]

    def finish(self, x):  # LogitsProcessor.forward's elementwise tail
        if self.soft_cap is not None:
            x = torch.tanh(x / self.soft_cap) * self.soft_cap
        if self.scale != 1.0:
            x = x * self.scale
        return x


@pytest.mark.parametrize("soft_cap,scale", [(None, 1.0), (30.0, 0.5)])
def test_greedy_draft_token_wiring(monkeypatch, soft_cap, scale):
    tp, org = 4, 1000
    full = _logits(11, org, tp, torch.bfloat16, seed=3) * 3
    vpad = full.shape[-1]
    shard = vpad // tp
    set_features(monkeypatch, VLLM_TPU_DRAFT_SHARD_ARGMAX=True)
    monkeypatch.setattr(
        shard_argmax, "get_tensor_model_parallel_world_size", lambda: tp
    )
    for rank in range(tp):
        lp = _LP(full, tp, rank, org, soft_cap, scale)
        others = [
            local_candidates(lp.finish(full[:, r * shard : (r + 1) * shard]), r, org)
            for r in range(tp)
        ]

        def fake_all_gather(cand, dim, rank=rank, others=others):
            assert dim == -1
            torch.testing.assert_close(cand, others[rank], rtol=0, atol=0)
            return torch.cat(others, dim=-1)

        monkeypatch.setattr(
            shard_argmax, "tensor_model_parallel_all_gather", fake_all_gather
        )
        model = types.SimpleNamespace(
            logits_processor=lp, lm_head=_Head(tp, rank, vpad)
        )
        got = greedy_draft_token(model, torch.zeros(11, 8))
        want = lp.finish(full)[:, :org].argmax(dim=-1).to(torch.int32)
        torch.testing.assert_close(got, want, rtol=0, atol=0)


def test_flag_off_uses_compute_logits(monkeypatch):
    set_features(monkeypatch, VLLM_TPU_DRAFT_SHARD_ARGMAX=False)
    logits = torch.tensor([[0.0, 2.0, 2.0, 1.0]])
    model = types.SimpleNamespace(compute_logits=lambda h: logits)
    assert greedy_draft_token(model, torch.zeros(1, 8)).tolist() == [1]


class _HeadModel(torch.nn.Module):
    """A draft with a real vocab-shard weight for VLLM_TPU_DRAFT_LM_HEAD_FP8."""

    def __init__(self, weight, tp, rank, org):
        super().__init__()
        self.lm_head = _Head(tp, rank, weight.shape[0] * tp)
        self.lm_head.weight = weight
        empty = weight.new_zeros(1, weight.shape[0] * tp)
        self.logits_processor = _LP(empty, tp, rank, org, None, 1.0)


def test_fp8_head_attach_and_logits(monkeypatch):
    tp, rank, shard, hidden = 4, 1, 256, 64
    g = torch.Generator().manual_seed(5)
    weight = (torch.randn(shard, hidden, generator=g) * 0.02).to(torch.bfloat16)
    weight[7] = 0  # an all-zero row keeps a finite scale and zero logits
    model = _HeadModel(weight, tp, rank, org=shard * tp)
    monkeypatch.setattr(
        shard_argmax, "get_tensor_model_parallel_world_size", lambda: tp
    )
    set_features(monkeypatch, VLLM_TPU_DRAFT_SHARD_ARGMAX=False)
    assert not shard_argmax.attach_fp8_head(model)
    set_features(monkeypatch, VLLM_TPU_DRAFT_SHARD_ARGMAX=True)
    assert shard_argmax.attach_fp8_head(model)
    assert model.draft_head_fp8.dtype == torch.float8_e4m3fn
    assert model.draft_head_fp8.shape == weight.t().shape
    assert model.draft_head_scale.dtype == torch.float32
    w8 = model.draft_head_fp8.float() * model.draft_head_scale
    torch.testing.assert_close(w8.t(), weight.float(), rtol=0.07, atol=1e-6)
    assert (w8[:, 7] == 0).all()

    def fake_quantized_matmul(x, w_q, w_s):  # the dense FP8 linear's (k, n) contract
        assert w_q.dtype == torch.float8_e4m3fn and w_q.shape == (x.shape[-1], shard)
        assert w_s.shape == (shard,)
        return (x.float() @ (w_q.float() * w_s)).to(x.dtype)

    fake = types.ModuleType("vllm_torchtpu.layers.adapter.linear_common")
    fake.quantized_matmul = fake_quantized_matmul
    monkeypatch.setitem(sys.modules, fake.__name__, fake)
    h = torch.randn(5, hidden, generator=g).to(torch.bfloat16)
    got = shard_argmax._local_logits(model, h).float()
    want = h.float() @ weight.float().t()
    assert (got[:, 7] == 0).all()
    assert (got - want).abs().max() / want.abs().max() < 0.1


def test_fp8_head_refuses_quantized_weights(monkeypatch):
    weight = torch.zeros(256, 64, dtype=torch.float8_e4m3fn)
    model = _HeadModel(weight, 4, 0, org=1024)
    monkeypatch.setattr(shard_argmax, "get_tensor_model_parallel_world_size", lambda: 4)
    set_features(monkeypatch, VLLM_TPU_DRAFT_SHARD_ARGMAX=True)
    assert not shard_argmax.attach_fp8_head(model)


def _usable_model(tp=4, rank=1, added=0, **lp_fields):
    lp = _LP(torch.zeros(1, 1024), tp, rank, 1000, None, 1.0)
    for name, value in lp_fields.items():
        setattr(lp, name, value)
    return types.SimpleNamespace(
        logits_processor=lp, lm_head=_Head(tp, rank, 1024, added)
    )


def test_usable_needs_a_plain_tp_vocab_head(monkeypatch):
    monkeypatch.setattr(shard_argmax, "get_tensor_model_parallel_world_size", lambda: 4)
    assert shard_argmax._usable(_usable_model())
    # Added vocab interleaves a padded block into every shard.
    assert not shard_argmax._usable(_usable_model(added=3))
    assert not shard_argmax._usable(_usable_model(logits_as_input=True))
    assert not shard_argmax._usable(_usable_model(use_all_gather=False))
    # The head must be split over the TP group the candidates are gathered on.
    assert not shard_argmax._usable(_usable_model(tp=2, rank=0))
    monkeypatch.setattr(shard_argmax, "get_tensor_model_parallel_world_size", lambda: 1)
    assert not shard_argmax._usable(_usable_model(tp=1, rank=0))
    # Not a vocab-parallel head / logits processor: the full compute_logits path.
    model = _usable_model()
    model.lm_head = torch.nn.Linear(8, 1024)
    assert not shard_argmax._usable(model)
    model = _usable_model()
    model.logits_processor = torch.nn.Identity()
    assert not shard_argmax._usable(model)
