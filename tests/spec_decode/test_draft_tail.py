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
"""The propose path's uploads (TPU_DRAFT_ASYNC_UPLOADS) and the draft head's
vocabulary-parallel argmax (TPU_DRAFT_TOP_TOKENS), on CPU.

The compiled draft helpers are replaced by eager equivalents, so these tests
check the host logic and the values, not the TPU programs.
"""

from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch
from vllm.model_executor.layers import logits_processor as lp_module
from vllm.model_executor.layers.logits_processor import LogitsProcessor

from vllm_torchtpu.layers.adapter.dp_vocab_parallel import DP_VOCAB_ATTR
from vllm_torchtpu.spec_decode.eagle3 import DraftChunkInputs, Eagle3Proposer

CPU = torch.device("cpu")


def _proposer(method: str = "mtp", k: int = 3) -> Eagle3Proposer:
    speculative_config = SimpleNamespace(
        draft_tensor_parallel_size=1,
        method=method,
        draft_model_config=None,
        num_speculative_tokens=k,
    )
    vllm_config = SimpleNamespace(
        speculative_config=speculative_config,
        parallel_config=SimpleNamespace(
            tensor_parallel_size=1, pipeline_parallel_size=1
        ),
    )
    return Eagle3Proposer(runner=SimpleNamespace(), vllm_config=vllm_config)


def _staging_runner(**fields) -> SimpleNamespace:
    """The runner fields `stage_h2d_upload` and the propose path read."""
    return SimpleNamespace(
        device=CPU,
        _registered_h2d_sources=set(),
        _unfenced_h2d_sources=[],
        _free_h2d_sources={},
        _dp_lockstep_enabled=lambda: False,
        **fields,
    )


class _CopyRecorder:
    """Records host-to-device copies: `Tensor.to(<device>)` and
    `torch.tensor(..., device=...)`, each with whether it was non-blocking."""

    def __init__(self, monkeypatch):
        self.copies: list[bool] = []
        orig_to = torch.Tensor.to
        orig_tensor = torch.tensor
        recorder = self

        def to(self_, *args, **kwargs):
            target = kwargs.get("device", args[0] if args else None)
            if isinstance(target, (torch.device, str)):
                recorder.copies.append(bool(kwargs.get("non_blocking", False)))
            return orig_to(self_, *args, **kwargs)

        def tensor(*args, **kwargs):
            if kwargs.get("device") is not None:
                recorder.copies.append(False)
            return orig_tensor(*args, **kwargs)

        monkeypatch.setattr(torch.Tensor, "to", to)
        monkeypatch.setattr(torch, "tensor", tensor)

    @property
    def blocking(self) -> int:
        return sum(1 for non_blocking in self.copies if not non_blocking)


def _eager_seed_input_ids(input_ids, last_token_indices, next_token_ids):
    shifted = input_ids
    if input_ids.shape[0] > 1:
        shifted = torch.cat((input_ids[1:], input_ids[-1:]), dim=0)
    return shifted.index_put((last_token_indices,), next_token_ids.to(input_ids.dtype))


def test_draft_upload_flag_off_is_a_plain_copy(monkeypatch):
    monkeypatch.delenv("TPU_DRAFT_ASYNC_UPLOADS", raising=False)
    proposer = _proposer()
    proposer.runner = _staging_runner()
    recorder = _CopyRecorder(monkeypatch)

    out = proposer._draft_upload(torch.tensor([1, 2, 3]), "slot")

    assert out.tolist() == [1, 2, 3]
    assert recorder.blocking == 1
    assert proposer.runner._unfenced_h2d_sources == []
    assert proposer._draft_uploads == {}


def test_draft_upload_reuses_unchanged_values_and_stages_changes(monkeypatch):
    monkeypatch.setenv("TPU_DRAFT_ASYNC_UPLOADS", "1")
    proposer = _proposer()
    proposer.runner = _staging_runner()
    recorder = _CopyRecorder(monkeypatch)

    first = proposer._draft_upload(torch.from_numpy(np.arange(5, dtype=np.int32)), "a")
    again = proposer._draft_upload(torch.from_numpy(np.arange(5, dtype=np.int32)), "a")
    changed = proposer._draft_upload(
        torch.from_numpy(np.arange(1, 6, dtype=np.int32)), "a"
    )
    other_slot = proposer._draft_upload(
        torch.from_numpy(np.arange(5, dtype=np.int32)), "b"
    )
    unslotted = proposer._draft_upload(torch.tensor([7, 8]))

    assert again is first
    assert changed is not first and changed.tolist() == [1, 2, 3, 4, 5]
    assert other_slot is not first and other_slot.tolist() == [0, 1, 2, 3, 4]
    assert unslotted.tolist() == [7, 8]
    # Four uploads, every one non-blocking, each host source kept until the
    # next input-staging fence.
    assert recorder.blocking == 0
    assert len(recorder.copies) == 4
    assert len(proposer.runner._unfenced_h2d_sources) == 4


def _async_chunk(num_reqs: int, width: int) -> DraftChunkInputs:
    tokens = 4 * num_reqs
    qsl = np.arange(0, tokens + 1, 4, dtype=np.int32)
    padded_qsl = np.concatenate([qsl, np.full(width - num_reqs, tokens)])
    return DraftChunkInputs(
        input_ids=torch.arange(tokens, dtype=torch.int32),
        position_ids=torch.arange(tokens, dtype=torch.int32),
        query_start_loc_np=qsl,
        attn_ctx=SimpleNamespace(
            query_start_loc=torch.from_numpy(padded_qsl.astype(np.int32))
        ),
        start_index=0,
        num_reqs=num_reqs,
        aux_hidden_states=None,
        hidden_states=torch.zeros((tokens, 4)),
        draft_lengths=torch.full((width,), 3, dtype=torch.int32),
    )


@pytest.mark.parametrize("discard", [[], [1]])
def test_prepare_draft_inputs_async_padding_has_no_blocking_copy(monkeypatch, discard):
    """The sampler pads the request width (4) past num_reqs (2), the B1 case
    whose `torch.tensor(num_reqs, device=...)` waited for the target forward.
    With the flag the same inputs come back and no copy blocks."""
    next_tokens = torch.tensor(
        [[91, 92, 201, -1], [202, -1, -1, -1], [-1] * 4, [-1] * 4],
        dtype=torch.int32,
    )
    requests = {
        "r1": SimpleNamespace(num_computed_tokens=0, get_token_id=lambda _i: 777)
    }
    results = {}
    for flag in ("0", "1"):
        monkeypatch.setenv("TPU_DRAFT_ASYNC_UPLOADS", flag)
        proposer = _proposer()
        proposer.runner = _staging_runner(
            input_batch=SimpleNamespace(req_ids=["r0", "r1"]),
            requests=requests,
            num_tokens_paddings=[16, 32, 64],
        )
        proposer._draft_seed_input_ids = _eager_seed_input_ids
        with monkeypatch.context() as m:
            recorder = _CopyRecorder(m)
            out = proposer._prepare_draft_inputs(
                _async_chunk(num_reqs=2, width=4),
                sampled_token_ids=None,
                discard_sampled_tokens_req_indices=discard,
                num_rejected_tokens_np=None,
                scheduler_output=SimpleNamespace(num_scheduled_tokens={"r1": 4}),
                next_tokens_device=next_tokens,
            )
        results[flag] = (out, recorder)

    (off_ids, _, off_last, off_rej), off_rec = results["0"]
    (on_ids, _, on_last, on_rej), on_rec = results["1"]
    assert torch.equal(on_ids, off_ids)
    assert torch.equal(on_last, off_last)
    assert torch.equal(on_rej, off_rej)
    assert on_rej.tolist() == [1, 3, 0, 0]
    assert off_rec.blocking >= 1
    assert on_rec.blocking == 0


class _StubDraftModel:
    model = SimpleNamespace(use_aux_hidden_state=False)

    def compute_logits(self, hidden):
        tokens = hidden[:, 0].round().clamp(min=0).to(torch.int64)
        return torch.nn.functional.one_hot(tokens, 512).to(torch.float32)


def _propose_once(proposer, next_tokens, seen_qsl, seen_reqdist):
    return proposer.propose(
        sampled_token_ids=None,
        discard_sampled_tokens_req_indices=[],
        num_rejected_tokens_np=None,
        scheduler_output=SimpleNamespace(num_scheduled_tokens={}),
        return_device=True,
        next_tokens_per_chunk=[next_tokens],
    )


def test_propose_loop_constants_reuse_without_blocking_copies(monkeypatch):
    """Draft loop steps' query_start_loc and request_distribution: the B64
    case whose `.to(device)` waited for the target forward. With the flag they
    upload once, non-blocking, and repeat steps reuse them."""
    monkeypatch.setenv("TPU_DRAFT_ASYNC_UPLOADS", "1")
    num_reqs, k, hidden = 2, 3, 4
    proposer = _proposer(k=k)
    proposer.runner = _staging_runner(
        input_batch=SimpleNamespace(num_reqs=num_reqs),
        num_reqs_max_model_len=8,
        num_reqs_most_model_len=8,
        num_tokens_paddings=[16, 32],
        uses_mrope=False,
    )
    proposer.draft_model = _StubDraftModel()
    chunk = DraftChunkInputs(
        input_ids=torch.zeros(16, dtype=torch.int32),
        position_ids=torch.zeros(16, dtype=torch.int32),
        query_start_loc_np=np.arange(num_reqs + 1, dtype=np.int32),
        attn_ctx=SimpleNamespace(use_max_model_len=True),
        start_index=0,
        num_reqs=num_reqs,
        aux_hidden_states=None,
        hidden_states=torch.zeros((16, hidden)),
    )
    proposer.draft_chunks = [chunk]
    proposer._prepare_draft_inputs = lambda c, *_a, **_k: (
        torch.zeros(16, dtype=torch.int32),
        torch.zeros(16, dtype=torch.int32),
        torch.arange(c.num_reqs),
        torch.zeros(c.num_reqs, dtype=torch.int32),
    )
    proposer._draft_gather_carries = lambda h, pos, last, idx: (
        h[idx],
        pos[idx],
        last[idx],
    )
    proposer._draft_propose_token = (
        lambda h: proposer.draft_model.compute_logits(h).argmax(dim=-1).to(torch.int32)
    )
    seen = []

    def forward_draft(*, chunk, input_ids, step_idx, **kwargs):
        n = input_ids.shape[0]
        last = torch.zeros((n, hidden))
        last[:, 0] = (input_ids + 1).to(torch.float32) if step_idx else 40.0
        if step_idx:
            seen.append(
                (kwargs["loop_query_start_loc"], kwargs["loop_request_distribution"])
            )
        return last, last

    proposer._forward_draft = forward_draft
    next_tokens = torch.zeros((num_reqs, k + 1), dtype=torch.int32)

    with monkeypatch.context() as m:
        recorder = _CopyRecorder(m)
        first = _propose_once(proposer, next_tokens, None, None)
        second = _propose_once(proposer, next_tokens, None, None)

    assert first.tolist() == second.tolist() == [[40, 41, 42]] * num_reqs
    assert recorder.blocking == 0
    qsl, reqdist = seen[0]
    assert qsl.tolist() == [0, 1, 2, 2, 2, 2, 2, 2, 2]
    assert reqdist.tolist() == [num_reqs] * 3
    # Two loop steps a call, two calls: every one reads the first upload.
    assert len(seen) == 2 * (k - 1)
    assert all(q is qsl and r is reqdist for q, r in seen)


class _Head(torch.nn.Module):
    """A one-rank vocab-parallel LM head (the shape get_top_tokens reads)."""

    def __init__(self, weight):
        super().__init__()
        self.weight = weight
        self.tp_size = 1
        self.shard_indices = SimpleNamespace(
            org_vocab_start_index=0, num_org_vocab_padding=0
        )
        self.quant_method = SimpleNamespace(
            apply=lambda layer, x, bias=None: x @ layer.weight.T
        )


class _HeadDraft(torch.nn.Module):
    def __init__(self, weight):
        super().__init__()
        self.lm_head = _Head(weight)
        with patch.object(
            lp_module,
            "get_current_vllm_config",
            return_value=SimpleNamespace(model_config=None),
        ):
            self.logits_processor = LogitsProcessor(weight.shape[0])

    def compute_logits(self, hidden_states):
        return hidden_states @ self.lm_head.weight.T


def _raw_draft_propose_token():
    fn = Eagle3Proposer._draft_propose_token.__wrapped__
    return getattr(fn, "_torchdynamo_orig_callable", fn)


@pytest.mark.parametrize("flag", ["0", "1"])
def test_draft_head_top_tokens_match_full_logits_argmax(monkeypatch, flag):
    monkeypatch.setenv("TPU_DRAFT_TOP_TOKENS", flag)
    gen = torch.Generator().manual_seed(0)
    weight = torch.randn(301, 16, generator=gen)
    hidden = torch.randn(9, 16, generator=gen)
    # Rows 0 and 1 tie two ids; argmax keeps the lower one.
    weight[[40, 200]] = weight[7] * 0 + 50.0
    hidden[0] = hidden[1] = 1.0
    proposer = _proposer()
    proposer.runner = _staging_runner()
    proposer.draft_model = _HeadDraft(weight)

    proposer._resolve_draft_head_owner()
    tokens = _raw_draft_propose_token()(proposer, hidden)

    assert (proposer._draft_head_owner is not None) == (flag == "1")
    assert tokens.dtype == torch.int32
    assert torch.equal(tokens, (hidden @ weight.T).argmax(dim=-1).to(torch.int32))
    assert tokens[0].item() == tokens[1].item() == 40


def test_draft_head_owner_keeps_full_logits_for_mapped_or_dp_heads(monkeypatch):
    monkeypatch.setenv("TPU_DRAFT_TOP_TOKENS", "1")
    weight = torch.randn(32, 8)

    mapped = _proposer(method="eagle3")
    mapped.runner = _staging_runner()
    mapped.draft_model = _HeadDraft(weight)
    mapped.draft_model.draft_id_to_target_id = torch.zeros(32, dtype=torch.int64)
    mapped._resolve_draft_head_owner()
    assert mapped._draft_head_owner is None

    dp_sharded = _proposer()
    dp_sharded.runner = _staging_runner()
    dp_sharded.draft_model = _HeadDraft(weight)
    setattr(dp_sharded.draft_model.lm_head, DP_VOCAB_ATTR, True)
    dp_sharded._resolve_draft_head_owner()
    assert dp_sharded._draft_head_owner is None
