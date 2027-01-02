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
"""MTP draft step 0 at decode rows: row counts, wrappers, and dispatch."""

import contextlib
import inspect
import types

import numpy as np
import pytest
import torch

from vllm_torchtpu import model_features
from vllm_torchtpu.compilation import bucket_filter
from vllm_torchtpu.spec_decode import eagle3, mtp_loop_model
from vllm_torchtpu.spec_decode.mtp_loop_model import decode_rows_count


@pytest.mark.parametrize(
    "tokens,rows",
    [
        (16, 16),
        (32, 16),
        (64, 16),
        (96, 32),
        (128, 32),
        (160, 48),
        (256, 64),
        (448, 112),
    ],
)
def test_decode_rows_cover_a_pure_decode_step(tokens, rows):
    assert decode_rows_count(tokens, 4) == rows
    assert rows % 16 == 0 and rows * 4 >= tokens and rows <= tokens


class FakeDraft(torch.nn.Module):
    def forward(
        self,
        input_ids,
        positions,
        hidden_states,
        intermediate_tensors=None,
        inputs_embeds=None,
        spec_step_idx=0,
        draft_rows=None,
    ):
        return hidden_states[draft_rows.clamp_min(0)], draft_rows


def _fake_compile(seen):
    def fake_support_torch_compile(*, dynamic_arg_dims):
        seen["dims"] = dict(dynamic_arg_dims)

        def wrap(cls):
            seen["forward"] = cls.forward.__qualname__
            return lambda **kwargs: cls(**kwargs)

        return wrap

    return fake_support_torch_compile


DRAFT_DIMS = {
    "input_ids": 0,
    "positions": 0,
    "hidden_states": 0,
    "intermediate_tensors": 0,
}


def test_step0_wrappers(monkeypatch):
    seen = {}
    monkeypatch.setattr(mtp_loop_model, "support_torch_compile", _fake_compile(seen))
    model = mtp_loop_model.build_mtp_step0_rows_model(
        vllm_config=None,
        prefix="p",
        mtp=FakeDraft(),
        dynamic_arg_dims=DRAFT_DIMS,
        tokens_per_request=4,
    )
    want = {"input_ids": 0, "positions": 0, "hidden_states": 0, "draft_rows": 0}
    tokens = 160
    rows = torch.full((tokens,), -1, dtype=torch.int64)
    rows[:3] = torch.tensor([3, 7, 11])
    hidden = torch.arange(tokens, dtype=torch.float32)[:, None]
    out, used = model.forward(torch.zeros(tokens), torch.zeros(tokens), hidden, rows)
    assert seen["forward"] == "MtpStep0DecodeRows.forward"
    assert used.shape[0] == 48
    assert seen["dims"] == want
    assert out[:3, 0].tolist() == [3.0, 7.0, 11.0]

    with pytest.raises(ValueError, match="tokens_per_request"):
        mtp_loop_model.build_mtp_step0_rows_model(
            vllm_config=None,
            prefix="p",
            mtp=FakeDraft(),
            dynamic_arg_dims=DRAFT_DIMS,
            tokens_per_request=0,
        )


def test_step0_decode_rows_traces_under_torch_compile():
    """`MtpStep0DecodeRows` traces its dynamic `draft_rows` slice cleanly under
    `torch.compile(backend="eager", fullgraph=True)` across token counts."""
    torch._dynamo.reset()
    model = mtp_loop_model.MtpStep0DecodeRows(
        vllm_config=None,
        prefix="p",
        mtp=FakeDraft(),
        tokens_per_request=4,
    )
    compiled = torch.compile(model, backend="eager", fullgraph=True)
    for tokens, want_rows in ((160, 48), (256, 64)):
        rows = torch.full((tokens,), -1, dtype=torch.int64)
        rows[:3] = torch.tensor([3, 7, 11])
        hidden = torch.arange(tokens, dtype=torch.float32)[:, None]
        out, used = compiled(
            torch.zeros(tokens, dtype=torch.int32),
            torch.zeros(tokens, dtype=torch.int32),
            hidden,
            rows,
        )
        assert used.shape[0] == want_rows
        assert out.shape[0] == want_rows
        assert out[:3, 0].tolist() == [3.0, 7.0, 11.0]


def _proposer(capacity=128, decode=True):
    proposer = eagle3.Eagle3Proposer.__new__(eagle3.Eagle3Proposer)
    proposer.runner = types.SimpleNamespace(
        num_reqs_max_model_len=capacity, num_reqs_most_model_len=None
    )
    proposer.speculative_config = types.SimpleNamespace(num_speculative_tokens=3)
    proposer._draft_rows = True
    proposer._decode_rows_model = object() if decode else None
    proposer._decode_rows_warm = False
    proposer._draft_step0_warm = False
    proposer._draft_rows_len = lambda chunk: capacity
    calls = []

    def fake_forward_draft(**kw):
        rows = kw["draft_rows"]
        if rows is not None:
            # Rows past the chunk's requests are -1: no row, zero length.
            real = int((rows >= 0).sum())
            assert rows[:real].tolist() == list(range(real))
            assert (rows[real:] == -1).all(), rows
        calls.append(
            (
                kw["step0_model"],
                None if rows is None else rows.shape[0],
            )
        )
        return "last", "hidden"

    proposer._forward_draft = fake_forward_draft
    return proposer, calls


def _step0(proposer, tokens, num_reqs):
    chunk = types.SimpleNamespace(
        num_reqs=num_reqs,
        pcp_draft_layout=None,
        query_start_loc_np=np.array([0, num_reqs * 4], dtype=np.int32),
    )
    lti = torch.arange(num_reqs, dtype=torch.int64)
    return proposer._forward_draft_step0(
        chunk,
        torch.zeros(tokens, dtype=torch.int32),
        torch.zeros(tokens),
        torch.zeros(tokens, 4),
        np.zeros(num_reqs),
        lti,
    )


def test_decode_step_runs_decode_rows_after_compiling_both():
    proposer, calls = _proposer()
    decode = proposer._decode_rows_model
    _step0(proposer, 256, 64)
    # First call: the capacity-row program once, the decode program twice.
    assert calls == [(None, 128), (decode, 256), (decode, 256)]
    calls.clear()
    _step0(proposer, 128, 32)
    assert calls == [(decode, 128)]


def test_steps_outside_the_decode_bound_keep_capacity_rows():
    proposer, calls = _proposer()
    _step0(proposer, 128, 33)  # more requests than 128 tokens' decode rows
    _step0(proposer, 512, 100)  # decode rows 128 = capacity: no bucket
    # The first call of the capacity-row program runs twice (compile).
    assert calls == [(None, 128)] * 3
    assert not proposer._decode_rows_serves(512)
    assert proposer._decode_rows_serves(448)


def test_flag_off_keeps_capacity_rows():
    proposer, calls = _proposer(decode=False)
    _step0(proposer, 64, 16)
    assert calls == [(None, 128)]


def test_draft_padding_mask(monkeypatch):
    """Rows past the chunk's requests are padding for the draft MoE."""
    from vllm_torchtpu.layers.adapter import token_padding

    state = token_padding.TokenPaddingState.create(256, "cpu")
    state.update(96, 128)  # the target step: 96 real tokens of a 128 bucket
    monkeypatch.setattr(token_padding, "_padding_state", state)
    proposer, _ = _proposer()
    proposer.runner.device = "cpu"
    proposer._forward_draft = eagle3.Eagle3Proposer._forward_draft.__get__(proposer)
    proposer._build_draft_attn_metadata = lambda **_kw: {}
    seen = []

    def fake_run_draft_model(**kw):
        seen.append(state.local_padding_mask.clone())
        return "last", "hidden"

    proposer._run_draft_model = fake_run_draft_model
    # tokens (64) < capacity (128): exercises draft_rows.shape[0] != input_ids.shape[0]
    # on the capacity warm call, then decode_rows_count(64, 4) == 16 twice.
    _step0(proposer, 64, 12)
    assert len(seen) == 3
    for mask, rows in zip(seen, (128, 16, 16)):
        assert not mask[:12].any(), "real rows keep their router weight"
        assert mask[12:rows].all(), "padded draft rows get none"
        assert not mask[rows:].any()
    chunk = types.SimpleNamespace(pcp_draft_layout=None)
    proposer._mark_draft_padding(chunk, 32, 12)  # the loop at p = 32
    assert state.local_padding_mask.nonzero().flatten().tolist() == list(range(12, 32))


def test_resolve_draft_rows_requires_fused_loop_when_k_gt_1(monkeypatch):
    proposer = eagle3.Eagle3Proposer.__new__(eagle3.Eagle3Proposer)
    proposer.runner = types.SimpleNamespace(
        _pcp_enabled=False,
        _dp_lockstep_enabled=lambda: False,
        most_model_len=None,
    )
    proposer._share_mtp_indices = False
    proposer.draft_model = types.SimpleNamespace(supports_draft_rows=True)
    proposer.speculative_config = types.SimpleNamespace(
        method="mtp", num_speculative_tokens=3
    )
    monkeypatch.setattr(
        model_features,
        "_current",
        model_features.SharedFeatures(mtp_draft_rows=True),
    )
    proposer._mtp_fused_loop = None
    assert not proposer._resolve_draft_rows()

    proposer._mtp_fused_loop = object()
    assert proposer._resolve_draft_rows()

    proposer._mtp_fused_loop = None
    proposer.speculative_config.num_speculative_tokens = 1
    assert proposer._resolve_draft_rows()


def test_build_step0_programs_and_run_draft_model_step0_branch(monkeypatch):
    draft = FakeDraft()
    draft.supports_draft_rows = True
    draft._dynamic_arg_dims = dict(DRAFT_DIMS)
    seen = {}
    monkeypatch.setattr(mtp_loop_model, "support_torch_compile", _fake_compile(seen))
    monkeypatch.setattr(
        bucket_filter, "TorchCompileWithNoGuardsWrapper", torch.nn.Module
    )
    monkeypatch.setattr(eagle3, "set_model_tag", lambda _tag: contextlib.nullcontext())
    monkeypatch.setattr(
        eagle3,
        "set_vllm_model_wrapper_context",
        lambda **_kw: contextlib.nullcontext(),
    )
    monkeypatch.setattr(
        eagle3, "set_current_vllm_config", lambda _cfg: contextlib.nullcontext()
    )
    monkeypatch.setattr(
        eagle3, "set_forward_context", lambda *_a, **_kw: contextlib.nullcontext()
    )
    monkeypatch.setattr(
        model_features,
        "_current",
        model_features.SharedFeatures(mtp_draft_rows=True, mtp_draft_decode_rows=True),
    )

    proposer = eagle3.Eagle3Proposer.__new__(eagle3.Eagle3Proposer)
    proposer.runner = types.SimpleNamespace(
        mesh=None,
        num_reqs_max_model_len=128,
        num_reqs_most_model_len=None,
        _dp_num_tokens_across_dp=lambda n: None,
    )
    proposer.draft_vllm_config = None
    proposer.speculative_config = types.SimpleNamespace(
        method="mtp", num_speculative_tokens=3
    )
    proposer.draft_model = draft
    proposer._draft_rows = True
    proposer._decode_rows_model = None
    proposer._mtp_loop_model = None
    proposer._mtp_loop_model_warm = True
    proposer._draft_moe_ctx = lambda: contextlib.nullcontext()

    proposer._build_step0_programs()
    step0_model = proposer._decode_rows_model
    assert step0_model is not None
    assert bucket_filter.is_assigned(step0_model)
    assert bucket_filter.module_serves(step0_model, 448)
    assert not bucket_filter.module_serves(step0_model, 512)

    serving_events = []
    orig_serving = bucket_filter.serving

    @contextlib.contextmanager
    def record_serving(mod):
        serving_events.append(mod)
        with orig_serving(mod):
            yield

    monkeypatch.setattr(bucket_filter, "serving", record_serving)

    tokens = 160
    rows = torch.full((tokens,), -1, dtype=torch.int64)
    rows[:2] = torch.tensor([2, 5])
    hidden = torch.arange(tokens, dtype=torch.float32)[:, None]
    out, used = proposer._run_draft_model(
        input_ids=torch.zeros(tokens, dtype=torch.int32),
        positions=torch.zeros(tokens, dtype=torch.int32),
        target_hidden_states=hidden,
        step_idx=0,
        attn_metadata={},
        draft_rows=rows,
        step0_model=step0_model,
    )
    assert serving_events == [step0_model]
    assert used.shape[0] == 48
    assert out[:2, 0].tolist() == [2.0, 5.0]


def test_draft_gather_positions_1d_and_2d():
    proposer = eagle3.Eagle3Proposer.__new__(eagle3.Eagle3Proposer)
    gather = inspect.unwrap(eagle3.Eagle3Proposer._draft_gather_positions)
    indices = torch.tensor([3, 1, -1], dtype=torch.int64)
    pos_1d = torch.tensor([10, 20, 30, 40], dtype=torch.int32)
    got_1d = gather(proposer, pos_1d, indices)
    assert got_1d.tolist() == [40, 20, 10]

    pos_2d = torch.tensor([[10, 20, 30, 40], [1, 2, 3, 4]], dtype=torch.int32)
    got_2d = gather(proposer, pos_2d, indices)
    assert got_2d.tolist() == [[40, 20, 10], [4, 2, 1]]


def test_draft_target_hidden_size_uses_protocol():
    proposer = eagle3.Eagle3Proposer.__new__(eagle3.Eagle3Proposer)
    proposer.draft_model = types.SimpleNamespace(target_hidden_size=512)
    assert proposer._draft_target_hidden_size() == 512

    proposer.draft_model = types.SimpleNamespace(
        config=types.SimpleNamespace(hidden_size=128)
    )
    assert proposer._draft_target_hidden_size() == 128


def test_build_dp_dummy_draft_uses_target_hidden_size():
    """`_build_dp_dummy_draft` sizes `target_hidden_states` and `loop_hidden`
    with `_draft_target_hidden_size()` while keeping `first_pass_carry` at
    `_draft_hidden_size()`."""
    proposer = eagle3.Eagle3Proposer.__new__(eagle3.Eagle3Proposer)
    proposer._draft_replicated = False
    proposer.speculative_config = types.SimpleNamespace(method="mtp")
    proposer.runner = types.SimpleNamespace(
        _unfenced_h2d_sources=[],
        _registered_h2d_sources=set(),
        _dp_target_bucket=64,
        _dp_step_max_reqs=16,
        num_reqs_max_model_len=16,
        max_num_reqs=16,
        num_tokens_paddings=[16, 32, 64],
        device=torch.device("cpu"),
        _hidden_states_dtype=torch.float32,
        uses_mrope=False,
        pcp_manager=None,
        _dp_lockstep_enabled=lambda: True,
    )
    proposer.draft_model = types.SimpleNamespace(
        config=types.SimpleNamespace(hidden_size=8),
        target_hidden_size=32,
        model=types.SimpleNamespace(use_aux_hidden_state=False),
    )

    dummy = proposer._build_dp_dummy_draft()
    assert dummy.target_hidden_states.shape == (64, 32)
    assert dummy.loop_hidden.shape == (16, 32)
    assert dummy.first_pass_carry.shape == (16, 8)
