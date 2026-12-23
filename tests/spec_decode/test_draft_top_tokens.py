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
"""`tpu_draft_top_tokens`: fused-loop, fullgraph compile, and proposer tests."""

from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from vllm.model_executor.layers import logits_processor as lp_module
from vllm.model_executor.layers.logits_processor import LogitsProcessor

from tests.runner.test_greedy_top_tokens import _HeadShard, _Owner, _shards
from vllm_torchtpu.additional_config_flags import DRAFT_TOP_TOKENS_KEY
from vllm_torchtpu.runner import greedy_top_tokens
from vllm_torchtpu.spec_decode import eagle3 as e3
from vllm_torchtpu.spec_decode import mtp_fused_loop
from vllm_torchtpu.spec_decode.eagle3 import Eagle3Proposer


class _FakeMtp(torch.nn.Module):
    """An MTP draft whose hidden state moves with the step and ignores the
    input ids, so every rank's forward is the same whatever ids it was fed."""

    def __init__(self, head, vocab, mix):
        super().__init__()
        self.lm_head = head
        with patch.object(
            lp_module,
            "get_current_vllm_config",
            return_value=SimpleNamespace(model_config=None),
        ):
            self.logits_processor = LogitsProcessor(vocab)
        self.mix = mix

    def forward(
        self,
        input_ids,
        positions,
        hidden_states,
        intermediate_tensors=None,
        inputs_embeds=None,
        spec_step_idx=0,
    ):
        return torch.tanh(hidden_states @ self.mix + spec_step_idx).to(
            hidden_states.dtype
        )

    def compute_logits(self, hidden_states, spec_step_idx=0):
        return self.logits_processor(self.lm_head, hidden_states)


def _play_back(run_rank, tp_size, monkeypatch):
    """Runs `run_rank(rank)` on every rank twice: once recording the pair each
    all-gather call contributes, then with every call answered by the
    concatenation of all ranks' pairs. Returns rank 0's second result."""
    recorded: dict[int, list[torch.Tensor]] = {}
    calls = [0]

    def record(pair, dim):
        assert pair.shape[-1] == 2
        recorded.setdefault(calls[0], []).append(pair)
        calls[0] += 1
        return pair.repeat(1, tp_size)

    monkeypatch.setattr(lp_module, "tensor_model_parallel_all_gather", record)
    for rank in range(tp_size):
        calls[0] = 0
        run_rank(rank)
    calls[0] = 0

    def play(pair, dim):
        out = torch.cat(recorded[calls[0]], dim=-1)
        calls[0] += 1
        return out

    monkeypatch.setattr(lp_module, "tensor_model_parallel_all_gather", play)
    return run_rank(0)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("tp_size", [1, 8])
def test_draft_top_token_ids_match_logits_argmax(monkeypatch, dtype, tp_size):
    gen = torch.Generator().manual_seed(7 + tp_size)
    vocab, hidden, rows = 8 * 97, 64, 64
    weight = torch.randn(vocab, hidden, generator=gen).to(dtype)
    hidden_states = torch.randn(rows, hidden, generator=gen).to(dtype)
    shards = _shards(weight, tp_size)

    def run_rank(rank):
        return greedy_top_tokens.top_token_ids(
            _Owner(shards[rank], vocab_size=vocab), hidden_states
        )

    got = _play_back(run_rank, tp_size, monkeypatch)
    want = torch.argmax(hidden_states @ weight.T, dim=-1).to(torch.int32)
    assert got.dtype == torch.int32 and got.shape == (rows,)
    assert torch.equal(got, want)


def test_top_token_ids_and_fused_loop_compile_fullgraph(monkeypatch):
    """`top_token_ids` and `_MtpFusedLoop(..., top_tokens=True)` trace under
    `torch.compile(backend='eager', fullgraph=True)` without graph breaks, and
    `build_mtp_fused_loop(..., top_tokens=True)` forwards `top_tokens=True`."""
    gen = torch.Generator().manual_seed(11)
    vocab, hidden, rows = 64, 16, 8
    weight = torch.randn(vocab, hidden, generator=gen)
    mix = torch.randn(hidden, hidden, generator=gen) / 4
    start_hidden = torch.randn(rows, hidden, generator=gen)
    input_ids = torch.zeros(rows, dtype=torch.int32)
    positions = torch.arange(rows)
    mtp = _FakeMtp(_HeadShard(weight, 0, 1, 0), vocab, mix)

    compiled_top = torch.compile(
        lambda h: greedy_top_tokens.top_token_ids(mtp, h),
        backend="eager",
        fullgraph=True,
    )
    want_ids = torch.argmax(start_hidden @ weight.T, dim=-1).to(torch.int32)
    assert torch.equal(compiled_top(start_hidden), want_ids)

    monkeypatch.setattr(
        mtp_fused_loop,
        "support_torch_compile",
        lambda **_kw: (lambda cls: cls),
    )
    loop = mtp_fused_loop.build_mtp_fused_loop(
        vllm_config=None,
        prefix="p",
        mtp=mtp,
        num_steps=2,
        dynamic_arg_dims={"input_ids": 0},
        top_tokens=True,
    )
    assert loop.top_tokens is True
    compiled_loop = torch.compile(loop, backend="eager", fullgraph=True)
    orig_compute_logits = mtp.compute_logits

    def _forbid_compute_logits(*_args, **_kwargs):
        raise AssertionError("top_tokens=True must not call compute_logits")

    mtp.compute_logits = _forbid_compute_logits
    try:
        got = compiled_loop(
            input_ids, positions, start_hidden, torch.zeros(rows, dtype=torch.int32)
        )
    finally:
        mtp.compute_logits = orig_compute_logits
    want = mtp_fused_loop._MtpFusedLoop(
        vllm_config=None, prefix="p", mtp=mtp, num_steps=2, top_tokens=False
    )(input_ids, positions, start_hidden, torch.zeros(rows, dtype=torch.int32))
    assert len(got) == len(want) == 2
    for g, w in zip(got, want):
        assert g.dtype == torch.int32
        assert torch.equal(g, w)


def test_fused_loop_top_tokens_match_compute_logits_argmax(monkeypatch):
    gen = torch.Generator().manual_seed(3)
    vocab, hidden, rows, tp_size = 8 * 61, 32, 16, 8
    weight = torch.randn(vocab, hidden, generator=gen).to(torch.bfloat16)
    mix = torch.randn(hidden, hidden, generator=gen).to(torch.bfloat16) / 4
    start_hidden = torch.randn(rows, hidden, generator=gen).to(torch.bfloat16)
    input_ids = torch.zeros(rows, dtype=torch.int32)
    positions = torch.arange(rows)
    shards = _shards(weight, tp_size)

    def loop(mtp, top_tokens):
        return mtp_fused_loop._MtpFusedLoop(
            vllm_config=None, prefix="p", mtp=mtp, num_steps=2, top_tokens=top_tokens
        )(input_ids, positions, start_hidden, torch.zeros(rows, dtype=torch.int32))

    def run_rank(rank):
        return loop(_FakeMtp(shards[rank], vocab, mix), top_tokens=True)

    got = _play_back(run_rank, tp_size, monkeypatch)
    want = loop(_FakeMtp(_HeadShard(weight, 0, 1, 0), vocab, mix), top_tokens=False)
    assert len(got) == len(want) == 2
    for g, w in zip(got, want):
        assert g.dtype == torch.int32
        assert torch.equal(g, w)


def _proposer(draft_model, *, enabled: bool = False, dp_lockstep: bool = False):
    proposer = object.__new__(Eagle3Proposer)
    proposer.vllm_config = SimpleNamespace(
        additional_config={DRAFT_TOP_TOKENS_KEY: enabled}
    )
    proposer.draft_model = draft_model
    proposer.runner = SimpleNamespace(_dp_lockstep_enabled=lambda: dp_lockstep)
    proposer._draft_head_owner = None
    return proposer


def test_resolve_draft_head_owner():
    mtp = _FakeMtp(_HeadShard(torch.zeros(8, 2), 0, 1, 0), 8, torch.eye(2))
    assert _proposer(mtp, enabled=False)._resolve_draft_head_owner() is None
    assert _proposer(mtp, enabled=True)._resolve_draft_head_owner() is mtp

    # Rewrites TPU_GREEDY_TOP_TOKENS -> tpu_draft_top_tokens on rejection.
    plain = torch.nn.Linear(2, 2)
    with pytest.raises(NotImplementedError) as exc_info:
        _proposer(plain, enabled=True)._resolve_draft_head_owner()
    assert DRAFT_TOP_TOKENS_KEY in str(exc_info.value)
    assert "TPU_GREEDY_TOP_TOKENS" not in str(exc_info.value)

    # DP lockstep with sharded (tp_size > 1) draft head is rejected, while
    # non-lockstep tensor-parallel draft head is accepted.
    sharded_mtp = _FakeMtp(_HeadShard(torch.zeros(4, 2), 0, 2, 0), 8, torch.eye(2))
    assert (
        _proposer(
            sharded_mtp, enabled=True, dp_lockstep=False
        )._resolve_draft_head_owner()
        is sharded_mtp
    )
    with pytest.raises(NotImplementedError) as dp_exc:
        _proposer(
            sharded_mtp, enabled=True, dp_lockstep=True
        )._resolve_draft_head_owner()
    assert DRAFT_TOP_TOKENS_KEY in str(dp_exc.value)
    assert "TPU_GREEDY_TOP_TOKENS" not in str(dp_exc.value)

    mtp.draft_id_to_target_id = torch.zeros(8, dtype=torch.int64)
    with pytest.raises(NotImplementedError, match="draft_id_to_target_id"):
        _proposer(mtp, enabled=True)._resolve_draft_head_owner()


def test_draft_propose_token_uses_head_owner(monkeypatch):
    """Unwrapped `_draft_propose_token` dispatches to `top_token_ids` when
    `_draft_head_owner` is set instead of calling `draft_model.compute_logits`."""
    mtp = _FakeMtp(_HeadShard(torch.zeros(8, 2), 0, 1, 0), 8, torch.eye(2))
    proposer = _proposer(mtp, enabled=True)
    proposer._draft_head_owner = mtp
    called: list[tuple[object, torch.Tensor]] = []
    expected = torch.tensor([3, 1], dtype=torch.int32)

    def _fake_top_token_ids(owner, hidden):
        called.append((owner, hidden))
        return expected

    monkeypatch.setattr(greedy_top_tokens, "top_token_ids", _fake_top_token_ids)
    raw = Eagle3Proposer._draft_propose_token.__wrapped__.__wrapped__
    hidden = torch.zeros((2, 2))
    got = raw(proposer, hidden)
    assert torch.equal(got, expected)
    assert called == [(mtp, hidden)]


def test_build_mtp_fused_loop_head_owner_branches(monkeypatch):
    """`_build_mtp_fused_loop` passes `top_tokens=True` when the head sits on
    `draft_model`, and skips building the fused loop when it sits on a
    submodule."""
    monkeypatch.setenv("VLLM_TPU_FUSED_DRAFT_LOOP", "1")
    monkeypatch.setattr(e3, "set_model_tag", lambda _tag: nullcontext())
    monkeypatch.setattr(
        e3, "set_vllm_model_wrapper_context", lambda **_kw: nullcontext()
    )
    monkeypatch.setattr(e3, "set_current_vllm_config", lambda _cfg: nullcontext())
    built: list[dict] = []

    def _fake_build(**kwargs):
        built.append(kwargs)
        return object()

    monkeypatch.setattr(mtp_fused_loop, "build_mtp_fused_loop", _fake_build)

    def _make_proposer(draft_model, owner):
        proposer = _proposer(draft_model, enabled=True)
        proposer.speculative_config = SimpleNamespace(
            method="mtp", num_speculative_tokens=3
        )
        proposer.draft_vllm_config = SimpleNamespace()
        proposer.runner = SimpleNamespace(mesh=None, _dp_lockstep_enabled=lambda: False)
        proposer._share_mtp_indices = False
        proposer._mtp_fused_loop = None
        proposer._mtp_fused_loop_warm = True
        proposer._draft_head_owner = owner
        proposer._draft_kv_shared = False
        return proposer

    draft = _FakeMtp(_HeadShard(torch.zeros(8, 2), 0, 1, 0), 8, torch.eye(2))
    draft._dynamic_arg_dims = {"input_ids": 0}

    # Submodule owner: fused loop is skipped.
    sub_owner = torch.nn.Module()
    p_sub = _make_proposer(draft, sub_owner)
    p_sub._build_mtp_fused_loop()
    assert p_sub._mtp_fused_loop is None
    assert built == []

    # Direct owner: fused loop is built with top_tokens=True and distinct prefix.
    p_direct = _make_proposer(draft, draft)
    p_direct._build_mtp_fused_loop()
    assert p_direct._mtp_fused_loop is not None
    assert len(built) == 1
    assert built[0]["top_tokens"] is True
    assert built[0]["prefix"] == "mtp_fused_loop_k3_top_tokens"

    # Flag off (owner=None): fused loop uses top_tokens=False and default prefix.
    p_off = _make_proposer(draft, None)
    p_off._build_mtp_fused_loop()
    assert p_off._mtp_fused_loop is not None
    assert len(built) == 2
    assert built[-1]["top_tokens"] is False
    assert built[-1]["prefix"] == "mtp_fused_loop_k3"
