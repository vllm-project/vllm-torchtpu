# Copyright 2026 The vLLM TorchTPU Authors.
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
"""CPU checks of the fused MTP loop with a two-pass step 0's pass 2 at its
head (VLLM_TPU_MTP_PASS2_IN_FUSED_LOOP): pass 2 runs with the indexer on and
the loop steps with it off, and the tokens equal pass 2 run on its own
followed by the step-0-head loop."""

import pytest
import torch
from torch import nn

from vllm_torchtpu.spec_decode.mtp_fused_loop import _MtpFusedLoop

H, VOCAB = 16, 11


class _Predictor(nn.Module):
    def __init__(self):
        super().__init__()
        self.skip_topk = False

    def set_skip_topk(self, skip: bool) -> None:
        self.skip_topk = skip


class _FakeMtp(nn.Module):
    """A draft layer whose output depends on positions and on skip_topk, and
    that records the skip_topk each call saw."""

    def __init__(self, model: _Predictor, w: torch.Tensor):
        super().__init__()
        self.model = model
        self.w = w
        self.calls: list[tuple[str, bool]] = []

    def forward(
        self, input_ids, positions, hidden_states, it=None, emb=None, *, spec_step_idx=0
    ):
        self.calls.append(("loop", self.model.skip_topk))
        h = torch.tanh(hidden_states @ self.w + positions[:, None].float())
        return h * 2, h

    def compute_logits(self, h):
        return h[:, :VOCAB]


class _FakePass2(nn.Module):
    """Pass 2: eh rows in, (last_hidden, hidden) out; the indexer's top-k
    choice (skip_topk off) changes its output."""

    def __init__(self, mtp: _FakeMtp, w: torch.Tensor):
        super().__init__()
        self.mtp = mtp
        self.w = w

    def forward(
        self, input_ids, positions, hidden_states, it=None, emb=None, *, spec_step_idx=0
    ):
        assert spec_step_idx == 0
        skip = self.mtp.model.skip_topk
        self.mtp.calls.append(("pass2", skip))
        h = torch.sin(hidden_states @ self.w) + (0.0 if skip else 1.0)
        return h * 3, h


def _loop(mtp, pass2, num_steps=2):
    loop = _MtpFusedLoop.__new__(_MtpFusedLoop)
    nn.Module.__init__(loop)
    loop.prefix = "t"
    loop.mtp = mtp
    loop.num_steps = num_steps
    loop.topk_indices_buffer = None
    loop.vocab_parallel_argmax = None
    loop.include_step0_head = True
    loop.pass2_mtp = pass2
    return loop


@pytest.mark.parametrize("p", [1, 4, 8])
def test_pass2_then_loop_matches_two_programs(p):
    g = torch.Generator().manual_seed(p)
    w_loop = torch.randn(H, H, generator=g)
    w_pass2 = torch.randn(H, H, generator=g)
    eh_rows = torch.randn(p, H, generator=g)
    positions = torch.arange(p, dtype=torch.int32) + 5

    model = _Predictor()
    mtp = _FakeMtp(model, w_loop)
    pass2 = _FakePass2(mtp, w_pass2)
    model.set_skip_topk(True)  # the caller's state around the program
    seq_lens = torch.full((p,), 9, dtype=torch.int32)
    fused = _loop(mtp, pass2)(eh_rows, positions, eh_rows, seq_lens)

    # Reference: pass 2 alone (skip_topk off), then the step-0-head loop.
    ref_model = _Predictor()
    ref_mtp = _FakeMtp(ref_model, w_loop)
    ref_pass2 = _FakePass2(ref_mtp, w_pass2)
    ref_model.set_skip_topk(False)
    last_hidden, hidden = ref_pass2(eh_rows, positions, eh_rows)
    ref_model.set_skip_topk(True)
    ref_seq_lens = torch.full((p,), 9, dtype=torch.int32)
    ref = _loop(ref_mtp, None)(last_hidden, positions, hidden, ref_seq_lens)

    assert fused.shape == (p, 3) and fused.dtype == torch.int32
    torch.testing.assert_close(fused, ref)
    torch.testing.assert_close(seq_lens, ref_seq_lens)
    assert mtp.calls == [("pass2", False), ("loop", True), ("loop", True)]
    assert model.skip_topk is True


def test_negative_control_pass2_with_indexer_off_differs():
    """Fault injection: a program that leaves skip_topk on for pass 2 gives
    other tokens, so the check above would catch a broken toggle."""
    g = torch.Generator().manual_seed(0)
    w_loop, w_pass2 = torch.randn(H, H, generator=g), torch.randn(H, H, generator=g)
    eh_rows = torch.randn(4, H, generator=g)
    positions = torch.arange(4, dtype=torch.int32)
    outs = []
    for broken in (False, True):
        model = _Predictor()
        mtp = _FakeMtp(model, w_loop)
        loop = _loop(mtp, _FakePass2(mtp, w_pass2))
        if broken:
            loop._set_skip_topk = lambda skip: None
        model.set_skip_topk(True)
        outs.append(loop(eh_rows, positions, eh_rows, torch.ones(4, dtype=torch.int32)))
    assert not torch.equal(outs[0], outs[1])


def test_pass2_needs_the_step0_head():
    with pytest.raises(ValueError):
        _MtpFusedLoop(
            vllm_config=None,
            mtp=nn.Module(),
            num_steps=2,
            include_step0_head=False,
            pass2_mtp=nn.Module(),
        )


def test_flag_defaults_off(monkeypatch):
    monkeypatch.delenv("VLLM_TPU_MTP_PASS2_IN_FUSED_LOOP", raising=False)
    import vllm_torchtpu.envs as envs

    assert envs.VLLM_TPU_MTP_PASS2_IN_FUSED_LOOP is False
    monkeypatch.setenv("VLLM_TPU_MTP_PASS2_IN_FUSED_LOOP", "1")
    assert envs.VLLM_TPU_MTP_PASS2_IN_FUSED_LOOP is True
