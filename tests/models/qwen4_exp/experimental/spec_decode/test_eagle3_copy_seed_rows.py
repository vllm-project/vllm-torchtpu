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
"""Fused async draft seed extras (draft rows, padded rejected counts) and the
loop-width bootstrap scatter on the model-owned EAGLE/MTP proposer."""

import contextlib
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from tests.models.qwen4_exp.experimental.qwen38_test_utils import set_features
from tests.models.qwen4_exp.experimental.spec_decode.eagle3_copy_utils import (
    make_chunk,
    make_proposer,
)
from vllm_torchtpu.models.qwen4_exp.experimental.spec_decode.eagle3 import (
    _async_draft_seed_impl,
    _async_seed_inputs_impl,
    _maybe_pad_dim0,
)


@pytest.mark.parametrize("p,num_rows", [(4, 6), (8, 4)])
def test_async_seed_inputs_impl_extras_and_bootstrap_pad_parity(p: int, num_rows: int):
    next_tokens = torch.tensor(
        [[11, 12, -1], [21, 22, 23], [0, -1, -1], [0, -1, -1]], dtype=torch.int32
    )
    num_draft = torch.tensor([2, 2, 0, 0], dtype=torch.int32)
    qsl = torch.tensor([0, 3, 6, 6, 6], dtype=torch.int32)
    num_reqs = torch.tensor(2, dtype=torch.int64)
    input_ids = torch.arange(100, 112, dtype=torch.int32)

    # Negative control: num_rows=0 omits extras and returns a 3-tuple.
    out_no_extras = _async_seed_inputs_impl(
        next_tokens, num_draft, qsl, num_reqs, input_ids, p, 0
    )
    assert len(out_no_extras) == 3

    out_extras = _async_seed_inputs_impl(
        next_tokens, num_draft, qsl, num_reqs, input_ids, p, num_rows
    )
    assert len(out_extras) == 5
    ids_e, gather_e, rej_e, rows_e, rej_pad_e = out_extras
    assert torch.equal(ids_e, out_no_extras[0])
    assert torch.equal(gather_e, out_no_extras[1])
    assert torch.equal(rej_e, out_no_extras[2])
    assert rows_e.shape == (num_rows,)
    assert rej_pad_e.shape == (num_rows,)
    if p < num_rows:
        assert torch.equal(rows_e[:p], gather_e)
        assert (rows_e[p:] == -1).all()
    else:
        assert torch.equal(rows_e, gather_e[:num_rows])
    expected_rej = torch.zeros(num_rows, dtype=rej_e.dtype)
    copy_n = min(num_rows, rej_e.shape[0])
    expected_rej[:copy_n] = rej_e[:copy_n]
    assert torch.equal(rej_pad_e, expected_rej)

    # Same values as the eager path: the separate seed, the proposer's seed
    # scatter, and the eager draft-rows / rejected-count pads.
    proposer = make_proposer(draft_tp=1, method="eagle3")
    lti, nti, rej = _async_draft_seed_impl(next_tokens, num_draft, qsl, num_reqs)
    assert torch.equal(ids_e, proposer._draft_seed_input_ids(input_ids, lti, nti))
    assert torch.equal(gather_e, _maybe_pad_dim0(lti[:p], p))
    assert torch.equal(rows_e, proposer._padded_draft_rows(gather_e, num_rows))
    assert torch.equal(rej_pad_e, _maybe_pad_dim0(rej[:num_rows], num_rows))

    # Bootstrap pad parity: repeating the last real (index, token) pair up to p
    # produces bit-identical draft_input_ids to the unpadded [num_reqs] scatter.
    lti_real = torch.tensor([2, 5], dtype=torch.int64)
    nti_real = torch.tensor([777, 888], dtype=torch.int32)
    lti_pad = torch.tensor([2, 5, 5, 5, 5, 5][:p], dtype=torch.int64)
    nti_pad = torch.tensor([777, 888, 888, 888, 888, 888][:p], dtype=torch.int32)
    if lti_pad.shape[0] < p:
        lti_pad = torch.nn.functional.pad(lti_pad, (0, p - lti_pad.shape[0]), value=5)
        nti_pad = torch.nn.functional.pad(nti_pad, (0, p - nti_pad.shape[0]), value=888)
    ref_seeded = proposer._draft_seed_input_ids(input_ids, lti_real, nti_real)
    pad_seeded = proposer._draft_seed_input_ids(input_ids, lti_pad, nti_pad)
    assert torch.equal(pad_seeded, ref_seeded)


@pytest.mark.parametrize(
    "draft_rows,default_layout,expected",
    [(True, True, 6), (True, False, 0), (False, True, 0)],
)
def test_seed_extras_rows_follows_draft_rows_and_layout(
    draft_rows: bool, default_layout: bool, expected: int, monkeypatch
):
    # The served reference's VLLM_TPU_DRAFT_SEED_EXTRAS (on at c1-c32).
    set_features(monkeypatch, VLLM_TPU_DRAFT_SEED_EXTRAS=True)
    proposer = make_proposer(draft_tp=1, method="eagle3")
    proposer._draft_rows = draft_rows
    proposer.runner.num_reqs_max_model_len = 6
    chunk = SimpleNamespace(
        attn_ctx=SimpleNamespace(use_max_model_len=True),
        pcp_draft_layout=None if default_layout else object(),
    )
    assert proposer._seed_extras_rows(chunk) == expected


@pytest.mark.parametrize(
    "pcp_size,max_num_reqs,expected",
    [
        (
            None,
            32,
            [(16, 8), (16, 16), (32, 8), (32, 16), (32, 32)],
        ),
        (
            2,
            32,
            [(32, 8), (32, 16), (32, 32), (64, 8), (64, 16), (64, 32)],
        ),
        (
            2,
            64,
            [(32, 8), (32, 16), (32, 32), (64, 8), (64, 16), (64, 32)],
        ),
    ],
)
def test_precompile_draft_seed_uses_global_buckets_under_pcp_manager(
    pcp_size: int | None,
    max_num_reqs: int,
    expected: list[tuple[int, int]],
    monkeypatch,
):
    monkeypatch.setattr(
        "vllm_torchtpu.models.qwen4_exp.experimental.spec_decode.eagle3.synchronize_tensors",
        lambda *_args: None,
    )

    proposer = make_proposer(draft_tp=1, method="mtp")
    proposer.runner = SimpleNamespace(
        device=torch.device("cpu"),
        num_tokens_paddings=[16, 32],
        num_reqs_paddings=[8, 16, 32],
        max_num_reqs=max_num_reqs,
        pcp_manager=(
            SimpleNamespace(sharding_plan=SimpleNamespace(pcp_size=pcp_size))
            if pcp_size is not None
            else None
        ),
        _precompile_timed=lambda _name: contextlib.nullcontext(),
    )
    seen: list[tuple[int, int]] = []

    def record_seed(ids, lti, nti):
        assert lti.shape == nti.shape
        seen.append((int(ids.shape[0]), int(lti.shape[0])))
        return ids

    proposer._draft_seed_input_ids = record_seed
    proposer._precompile_draft_seed()

    assert seen == expected


@pytest.mark.parametrize(
    "pcp_manager,expected",
    [
        (SimpleNamespace(uses_pcp_streaming=True), True),
        (SimpleNamespace(uses_pcp_streaming=False), False),
        (None, False),
    ],
)
def test_build_dp_dummy_draft_sets_use_pcp_streaming(pcp_manager, expected: bool):
    proposer = make_proposer(draft_tp=1, method="mtp")
    proposer.runner = SimpleNamespace(
        _dp_target_bucket=64,
        _dp_step_max_reqs=16,
        num_reqs_max_model_len=16,
        max_num_reqs=16,
        num_tokens_paddings=[16, 32, 64],
        device=torch.device("cpu"),
        _hidden_states_dtype=torch.float32,
        uses_mrope=False,
        pcp_manager=pcp_manager,
        kv_cache_config=None,
        _dp_lockstep_enabled=lambda: True,
    )
    proposer.draft_model = SimpleNamespace(
        config=SimpleNamespace(hidden_size=8),
        target_hidden_size=8,
        model=SimpleNamespace(use_aux_hidden_state=False),
    )

    dummy = proposer._build_dp_dummy_draft()

    assert dummy.chunk.attn_ctx.use_pcp_streaming is expected


def test_async_seed_warm_keys_clamps_to_max_loop_bucket():
    proposer = make_proposer(draft_tp=1, method="mtp")
    proposer.runner = SimpleNamespace(
        num_tokens_paddings=[16, 32],
        num_reqs_paddings=[8, 16, 32, 64],
        max_num_reqs=64,
        num_reqs_max_model_len=8,
        num_reqs_most_model_len=32,
    )
    assert proposer._async_seed_warm_keys(64, 64) == []
    assert proposer._async_seed_warm_keys(64, 32) == [(32, 9), (32, 33)]
    proposer.runner.num_reqs_paddings = [16, 64]
    assert proposer._async_seed_warm_keys(64, 64) == [(32, 9), (32, 33)]


def test_prepare_draft_inputs_async_plain_chunk_uses_int32_num_draft(monkeypatch):
    """Plain chunks (draft_lengths=None) pass int32 num_draft into
    _async_draft_seed_eager on the async path."""
    import vllm_torchtpu.models.qwen4_exp.experimental.spec_decode.eagle3 as e3

    device = torch.device("cpu")
    proposer = make_proposer(draft_tp=1, method="eagle3")
    proposer.runner = SimpleNamespace(
        input_batch=SimpleNamespace(req_ids=["r0", "r1"]),
        device=device,
        requests={},
        num_tokens_paddings=[16, 32],
        _dp_lockstep_enabled=lambda: False,
    )
    scheduler_output = SimpleNamespace(
        num_scheduled_tokens={}, scheduled_spec_decode_tokens={}
    )
    seen_num_draft: list[tuple[torch.dtype, tuple[int, ...], list[int]]] = []
    real_async_draft_seed_eager = e3._async_draft_seed_eager

    def record_seed_eager(next_tokens, num_draft, query_start_loc, num_reqs, overrides):
        seen_num_draft.append(
            (num_draft.dtype, tuple(num_draft.shape), num_draft.tolist())
        )
        return real_async_draft_seed_eager(
            next_tokens, num_draft, query_start_loc, num_reqs, overrides
        )

    monkeypatch.setattr(e3, "_async_draft_seed_eager", record_seed_eager)
    next_tokens = torch.tensor(
        [[91, 92, 201, -1], [202, -1, -1, -1], [-1, -1, -1, -1], [-1, -1, -1, -1]],
        dtype=torch.int32,
        device=device,
    )
    plain_chunk = make_chunk(
        input_ids=torch.arange(8, dtype=torch.int32, device=device),
        position_ids=torch.arange(8, dtype=torch.int32, device=device),
        query_start_loc_np=np.array([0, 4, 8], dtype=np.int32),
        start_index=0,
        num_reqs=2,
        device=device,
        draft_lengths=None,
        attn_ctx=SimpleNamespace(
            query_start_loc=torch.tensor([0, 4, 8, 8, 8], dtype=torch.int32)
        ),
    )
    _, _, _, plain_rej = proposer._prepare_draft_inputs(
        plain_chunk,
        sampled_token_ids=None,
        discard_sampled_tokens_req_indices=[],
        num_rejected_tokens_np=None,
        scheduler_output=scheduler_output,
        next_tokens_device=next_tokens,
    )
    assert seen_num_draft == [(torch.int32, (4,), [0, 0, 0, 0])]
    assert seen_num_draft[0][0] == torch.int32
    assert plain_rej.tolist() == [0, 0, 0, 0]
