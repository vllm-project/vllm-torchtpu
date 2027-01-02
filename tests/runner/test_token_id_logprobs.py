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
"""CPU unit tests for `SamplingParams.logprob_token_ids` on TPU runner."""

import contextlib
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from vllm.sampling_params import MAX_LOGPROB_TOKEN_IDS

from tests.runner.runner_output_test_utils import (
    _sample_tokens_runner,
    run_sample_tokens,
)
from vllm_torchtpu.runner import token_id_logprobs, tpu_runner
from vllm_torchtpu.runner.tpu_runner import TPUModelRunner, _get_padded_token_len


def test_has_active_and_static_widths():
    assert not token_id_logprobs.has_active({})
    assert not token_id_logprobs.has_active({"r0": [], "r1": []})
    assert token_id_logprobs.has_active({"r0": [], "r1": [7]})

    def batch(max_num_logprobs=None, logprob_token_ids=None):
        return SimpleNamespace(
            max_num_logprobs=max_num_logprobs,
            logprob_token_ids={} if logprob_token_ids is None else logprob_token_ids,
        )

    assert not token_id_logprobs.step_reports_logprobs(batch())
    assert token_id_logprobs.step_reports_logprobs(batch(max_num_logprobs=0))
    assert not token_id_logprobs.step_reports_logprobs(
        batch(max_num_logprobs=0), allow_sampled_raw=True
    )
    assert token_id_logprobs.step_reports_logprobs(
        batch(max_num_logprobs=0),
        allow_sampled_raw=True,
        logprobs_mode="raw_logits",
    )
    assert token_id_logprobs.step_reports_logprobs(
        batch(max_num_logprobs=1), allow_sampled_raw=True
    )
    assert token_id_logprobs.step_reports_logprobs(
        batch(logprob_token_ids={"r0": [7]}), allow_sampled_raw=True
    )

    widths = list(token_id_logprobs.static_widths(20))
    assert widths == [32, max(MAX_LOGPROB_TOKEN_IDS, 20)]
    assert _get_padded_token_len(widths, 2) == 32
    assert _get_padded_token_len(widths, 32) == 32
    assert _get_padded_token_len(widths, 64) == max(MAX_LOGPROB_TOKEN_IDS, 20)
    with pytest.raises(ValueError, match="exceeds the maximum compiled padding"):
        _get_padded_token_len(widths, MAX_LOGPROB_TOKEN_IDS + 1)

    assert token_id_logprobs.static_widths(MAX_LOGPROB_TOKEN_IDS) == (
        MAX_LOGPROB_TOKEN_IDS,
    )


def test_gather_logprobs_for_token_ids_matches_exact_log_softmax():
    torch.manual_seed(0)
    logits = torch.randn((4, 128), dtype=torch.bfloat16)
    # Pick non-argmax tokens (4th highest logit per row) so col 0 & ranks differ.
    sampled = torch.topk(logits, 4, dim=-1).indices[:, 3:4]
    req_ids = ["r0", "r1", None, None]
    lp_map = {"r0": [3, 17], "r1": [5, 19, 42, 100]}

    width = _get_padded_token_len(list(token_id_logprobs.static_widths(20)), 4)
    target_ids = torch.zeros((4, width), dtype=torch.int32)
    valid_mask = torch.zeros((4, 1 + width), dtype=torch.bool)
    use_custom = torch.zeros((4, 1), dtype=torch.bool)
    token_id_logprobs.fill_chunk_inputs(
        target_ids,
        valid_mask,
        use_custom,
        req_ids,
        lp_map,
        num_reqs=2,
        max_logprobs=20,
        include_topk=False,
    )
    assert use_custom[:2].all()
    assert not use_custom[2:].any()

    # Pass flat 1D buffers matching runtime `stage_chunk_inputs` output.
    out = token_id_logprobs.gather_logprobs(
        logits,
        sampled,
        include_topk=False,
        target_token_ids=target_ids.reshape(-1),
        valid_mask=valid_mask.reshape(-1),
    )
    ref = F.log_softmax(logits.to(torch.float32), dim=-1)
    expected_ranks = (logits >= logits.gather(-1, sampled)).sum(
        dim=-1, dtype=torch.int32
    )

    assert out.logprob_token_ids.shape == (4, 1 + width)
    assert out.logprobs.shape == (4, 1 + width)
    assert out.logprob_token_ids[:, 0].tolist() == sampled.squeeze(1).tolist()
    assert torch.allclose(
        out.logprobs[:, 0], ref.gather(-1, sampled).squeeze(1), atol=1e-5
    )
    assert out.selected_token_ranks.tolist() == expected_ranks.tolist()
    assert (out.selected_token_ranks >= 4).all()

    assert out.logprob_token_ids[0, 1:3].tolist() == [3, 17]
    assert torch.allclose(out.logprobs[0, 1:3], ref[0, [3, 17]], atol=1e-5)
    assert torch.isneginf(out.logprobs[0, 3:]).all()

    assert out.logprob_token_ids[1, 1:5].tolist() == [5, 19, 42, 100]
    assert torch.allclose(out.logprobs[1, 1:5], ref[1, [5, 19, 42, 100]], atol=1e-5)
    assert torch.isneginf(out.logprobs[1, 5:]).all()


def test_gather_logprobs_mixed_batch_topk_and_custom():
    torch.manual_seed(7)
    logits = torch.randn((4, 64), dtype=torch.bfloat16)
    # Non-argmax sampled tokens (3rd highest logit per row).
    sampled = torch.topk(logits, 3, dim=-1).indices[:, 2:3]
    req_ids = ["custom_req", "topk_req", None, None]
    lp_map = {"custom_req": [1, 2, 3]}

    max_logprobs = 5
    width = _get_padded_token_len(
        list(token_id_logprobs.static_widths(max_logprobs)), 3
    )
    target_ids = torch.zeros((4, width), dtype=torch.int32)
    valid_mask = torch.zeros((4, 1 + width), dtype=torch.bool)
    use_custom = torch.zeros((4, 1), dtype=torch.bool)
    token_id_logprobs.fill_chunk_inputs(
        target_ids,
        valid_mask,
        use_custom,
        req_ids,
        lp_map,
        num_reqs=2,
        max_logprobs=max_logprobs,
        include_topk=True,
    )
    out = token_id_logprobs.gather_logprobs(
        logits,
        sampled,
        max_logprobs=max_logprobs,
        include_topk=True,
        target_token_ids=target_ids.reshape(-1),
        valid_mask=valid_mask.reshape(-1),
        use_custom=use_custom.reshape(-1),
    )
    ref = F.log_softmax(logits.to(torch.float32), dim=-1)
    expected_ranks = (logits >= logits.gather(-1, sampled)).sum(
        dim=-1, dtype=torch.int32
    )

    assert out.logprob_token_ids[:, 0].tolist() == sampled.squeeze(1).tolist()
    assert torch.allclose(
        out.logprobs[:, 0], ref.gather(-1, sampled).squeeze(1), atol=1e-5
    )
    assert out.selected_token_ranks.tolist() == expected_ranks.tolist()
    assert (out.selected_token_ranks >= 3).all()

    assert out.logprob_token_ids[0, 1:4].tolist() == [1, 2, 3]
    assert torch.allclose(out.logprobs[0, 1:4], ref[0, [1, 2, 3]], atol=1e-5)
    assert torch.isneginf(out.logprobs[0, 4:]).all()

    topk_idx = torch.topk(logits[1], max_logprobs).indices
    assert out.logprob_token_ids[1, 1 : 1 + max_logprobs].tolist() == topk_idx.tolist()
    assert torch.allclose(
        out.logprobs[1, 1 : 1 + max_logprobs], ref[1, topk_idx], atol=1e-5
    )
    assert torch.isneginf(out.logprobs[1, 1 + max_logprobs :]).all()


def test_spec_verify_row_expansion():
    req_ids = ["r0", "r1"]
    lp_map = {"r0": [11, 22], "r1": [33]}
    target_ids = torch.zeros((6, 4), dtype=torch.int32)
    valid_mask = torch.zeros((6, 5), dtype=torch.bool)
    use_custom = torch.zeros((6, 1), dtype=torch.bool)
    token_id_logprobs.fill_chunk_inputs(
        target_ids,
        valid_mask,
        use_custom,
        req_ids,
        lp_map,
        num_reqs=2,
        max_logprobs=4,
        include_topk=False,
        row_starts=np.array([0, 3]),
        row_counts=np.array([3, 2]),
    )
    assert use_custom[:5, 0].all()
    assert not use_custom[5, 0]
    for r in (0, 1, 2):
        assert target_ids[r, :2].tolist() == [11, 22]
        assert valid_mask[r, :3].all() and not valid_mask[r, 3:].any()
    for r in (3, 4):
        assert target_ids[r, :1].tolist() == [33]
        assert valid_mask[r, :2].all() and not valid_mask[r, 2:].any()


def test_sample_tokens_empty_logprob_token_ids_list_is_inactive():
    torch.manual_seed(5)
    logits = torch.randn((4, 64), dtype=torch.bfloat16)
    runner = _sample_tokens_runner([logits], [2])
    runner.input_batch.max_num_logprobs = None
    runner.input_batch.logprob_token_ids = {"r0": []}

    out = run_sample_tokens(runner)
    assert out.logprobs is None


def test_sample_tokens_routes_logprob_token_ids_with_no_topk_and_trims_host_cols():
    torch.manual_seed(11)
    logits = torch.randn((4, 64), dtype=torch.bfloat16)
    runner = _sample_tokens_runner([logits], [2])
    runner.input_batch.max_num_logprobs = None
    runner.input_batch.logprob_token_ids = {"r0": [3, 17], "r1": [5, 19, 42]}

    out = run_sample_tokens(runner)
    assert out.logprobs is not None
    # Host columns are trimmed to 1 + max(len(ids)) = 4 (not compiled width 33).
    assert out.logprobs.logprob_token_ids.shape == (2, 4)
    assert out.logprobs.logprobs.shape == (2, 4)
    ref = F.log_softmax(logits[:2].to(torch.float32), dim=-1)

    assert out.logprobs.logprob_token_ids[0, 1:3].tolist() == [3, 17]
    np.testing.assert_allclose(
        out.logprobs.logprobs[0, 1:3], ref[0, [3, 17]].numpy(), atol=1e-5
    )
    assert np.isneginf(out.logprobs.logprobs[0, 3:]).all()

    assert out.logprobs.logprob_token_ids[1, 1:4].tolist() == [5, 19, 42]
    np.testing.assert_allclose(
        out.logprobs.logprobs[1, 1:4], ref[1, [5, 19, 42]].numpy(), atol=1e-5
    )


def test_sample_tokens_max_num_logprobs_zero_skips_topk_graph():
    torch.manual_seed(13)
    logits = torch.randn((4, 64), dtype=torch.bfloat16)
    called: list[str] = []
    runner = _sample_tokens_runner([logits], [2])
    orig_for_ids = runner.gather_logprobs_for_token_ids
    runner.gather_logprobs_for_token_ids = lambda *a, **kw: (
        called.append("for_ids") or orig_for_ids(*a, **kw)
    )
    runner.gather_logprobs_with_token_ids = lambda *a, **kw: pytest.fail(
        "gather_logprobs_with_token_ids must not run when max_num_logprobs == 0"
    )
    runner.input_batch.max_num_logprobs = 0
    runner.input_batch.num_logprobs = {"r1": 0}
    runner.input_batch.logprob_token_ids = {"r0": [3, 17]}

    out = run_sample_tokens(runner)
    assert called == ["for_ids"]
    assert len(runner._unfenced_h2d_sources) == 2
    assert out.logprobs is not None
    assert out.logprobs.logprob_token_ids.shape == (2, 3)


def test_sample_tokens_custom_req_with_matching_num_logprobs_skips_topk_graph():
    """Upstream vLLM allows setting both logprobs=len(ids) and logprob_token_ids=ids."""
    torch.manual_seed(17)
    logits = torch.randn((4, 64), dtype=torch.bfloat16)
    called: list[str] = []
    runner = _sample_tokens_runner([logits], [2])
    orig_for_ids = runner.gather_logprobs_for_token_ids
    runner.gather_logprobs_for_token_ids = lambda *a, **kw: (
        called.append("for_ids") or orig_for_ids(*a, **kw)
    )
    runner.gather_logprobs_with_token_ids = lambda *a, **kw: pytest.fail(
        "gather_logprobs_with_token_ids must not run when no non-custom req needs top-k"
    )
    runner.input_batch.max_num_logprobs = 2
    runner.input_batch.num_logprobs = {"r0": 2}
    runner.input_batch.logprob_token_ids = {"r0": [3, 17]}

    out = run_sample_tokens(runner)
    assert called == ["for_ids"]
    assert len(runner._unfenced_h2d_sources) == 2
    assert out.logprobs is not None
    assert out.logprobs.logprob_token_ids.shape == (2, 3)


def test_sample_tokens_mixed_batch_topk_and_logprob_token_ids():
    torch.manual_seed(19)
    logits = torch.randn((4, 64), dtype=torch.bfloat16)
    # Keep model_config.max_logprobs != input_batch.max_num_logprobs so code
    # reading the wrong one fails.
    model_max_lp = 6
    batch_max_lp = 4
    runner = _sample_tokens_runner(
        [logits],
        [2],
        model_config=SimpleNamespace(max_logprobs=model_max_lp),
    )
    runner.input_batch.max_num_logprobs = batch_max_lp
    runner.input_batch.num_logprobs = {"r1": batch_max_lp}
    runner.input_batch.logprob_token_ids = {"r0": [2, 9]}

    out = run_sample_tokens(runner)
    assert out.logprobs is not None
    # Host rows are trimmed to 1 + max(len([2, 9]), batch_max_lp=4) = 5.
    assert out.logprobs.logprob_token_ids.shape == (2, 1 + batch_max_lp)
    assert out.logprobs.logprobs.shape == (2, 1 + batch_max_lp)
    ref = F.log_softmax(logits[:2].to(torch.float32), dim=-1)

    # r0: explicit logprob_token_ids
    assert out.logprobs.logprob_token_ids[0, 1:3].tolist() == [2, 9]
    np.testing.assert_allclose(
        out.logprobs.logprobs[0, 1:3], ref[0, [2, 9]].numpy(), atol=1e-5
    )
    assert np.isneginf(out.logprobs.logprobs[0, 3:]).all()

    # r1: top-k gathered for the requested batch_max_lp entries.
    topk_idx = torch.topk(logits[1], batch_max_lp).indices
    assert out.logprobs.logprob_token_ids[1, 1 : 1 + batch_max_lp].tolist() == (
        topk_idx.tolist()
    )
    np.testing.assert_allclose(
        out.logprobs.logprobs[1, 1 : 1 + batch_max_lp],
        ref[1, topk_idx].numpy(),
        atol=1e-5,
    )


def test_sample_tokens_max_logprobs_negative_rejects_mixed_topk_request():
    torch.manual_seed(29)
    logits = torch.randn((4, 64), dtype=torch.bfloat16)
    runner = _sample_tokens_runner(
        [logits],
        [2],
        model_config=SimpleNamespace(max_logprobs=-1),
    )
    runner.input_batch.max_num_logprobs = 3
    runner.input_batch.num_logprobs = {"r1": 3}
    runner.input_batch.logprob_token_ids = {"r0": [2, 9], "r1": []}

    with pytest.raises(NotImplementedError, match="max_logprobs < 0"):
        run_sample_tokens(runner)
    # Rejection happens upfront in plan_step before any H2D staging.
    assert len(runner._unfenced_h2d_sources) == 0

    # Non-custom request with num_logprobs == 0 succeeds without top-k.
    runner_ok = _sample_tokens_runner(
        [logits],
        [2],
        model_config=SimpleNamespace(max_logprobs=-1),
    )
    runner_ok.input_batch.max_num_logprobs = 0
    runner_ok.input_batch.num_logprobs = {"r1": 0}
    runner_ok.input_batch.logprob_token_ids = {"r0": [2, 9], "r1": []}
    out = run_sample_tokens(runner_ok)
    assert out.logprobs is not None
    assert out.logprobs.logprob_token_ids.shape == (2, 3)


def test_sample_tokens_two_chunks_spec_verify_and_plain_with_distinct_lengths():
    torch.manual_seed(23)
    # Chunk 0 (spec verify): r0 has 2 drafts (rows 0..2), r1 has 1 draft (rows 3..4),
    # row 5 padded.
    verify_logits = torch.randn((6, 64), dtype=torch.bfloat16)
    # Chunk 1 (plain chunk in spec step): r2 and r3 at cur_start_idx=2,
    # rows 2..3 padded.
    plain_logits = torch.randn((4, 64), dtype=torch.bfloat16)
    md = SimpleNamespace(
        draft_lengths_cpu=np.array([2, 1], dtype=np.int32),
        draft_lengths=torch.tensor([2, 1], dtype=torch.int32),
        bonus_logits_indices=torch.tensor([2, 4], dtype=torch.int32),
        final_logits_indices=torch.arange(6, dtype=torch.int32),
    )
    # r0 accepts 1 draft + 1 bonus (2 tokens); r1 accepts 0 drafts + 1 bonus (1 token).
    verify_next_tokens = torch.tensor([[10, 11, -1], [12, -1, -1]], dtype=torch.int32)

    runner = _sample_tokens_runner(
        [verify_logits, plain_logits],
        [2, 2],
        speculative_config=SimpleNamespace(method="mtp", num_speculative_tokens=2),
        _sample_spec_verify_chunk=lambda *_args, **_kwargs: verify_next_tokens,
        spec_logprob_row_tokens=TPUModelRunner.spec_logprob_row_tokens.__get__(
            SimpleNamespace()
        ),
    )
    runner.execute_model_state.spec_decode_metadata_list = [md, None]
    runner.execute_model_state.scheduler_output.scheduled_spec_decode_tokens = {
        "r0": [10, 11],
        "r1": [12],
    }
    runner.execute_model_state.scheduler_output.num_scheduled_tokens = {
        "r0": 3,
        "r1": 2,
        "r2": 1,
        "r3": 1,
    }
    runner.requests["r0"].num_tokens = 3
    runner.requests["r1"].num_tokens = 2
    runner.requests["r2"].num_tokens = 1
    runner.requests["r3"].num_tokens = 1
    runner.input_batch.max_num_logprobs = None
    runner.input_batch.logprob_token_ids = {
        "r0": [4, 8],
        "r1": [15, 30, 45],
        "r2": [7],
        "r3": [1, 2, 3, 4, 5],
    }

    out = run_sample_tokens(runner)
    assert out.logprobs is not None
    # r0: 2 tokens, r1: 1 token, r2: 1 token, r3: 1 token -> 5 rows total.
    assert out.logprobs.cu_num_generated_tokens == [0, 2, 3, 4, 5]
    # Host rows trimmed to 1 + max(2, 3, 1, 5) = 6 columns across both chunks.
    assert out.logprobs.logprob_token_ids.shape == (5, 6)
    assert out.logprobs.logprobs.shape == (5, 6)

    ref_verify = F.log_softmax(verify_logits.to(torch.float32), dim=-1)
    ref_plain = F.log_softmax(plain_logits.to(torch.float32), dim=-1)

    # Chunk 0: r0's 2 accepted tokens (verify rows 0 and 1).
    for out_row, logit_row in ((0, 0), (1, 1)):
        assert out.logprobs.logprob_token_ids[out_row, 1:3].tolist() == [4, 8]
        np.testing.assert_allclose(
            out.logprobs.logprobs[out_row, 1:3],
            ref_verify[logit_row, [4, 8]].numpy(),
            atol=1e-5,
        )
        assert np.isneginf(out.logprobs.logprobs[out_row, 3:]).all()

    # Chunk 0: r1's 1 accepted token (verify row 3).
    assert out.logprobs.logprob_token_ids[2, 1:4].tolist() == [15, 30, 45]
    np.testing.assert_allclose(
        out.logprobs.logprobs[2, 1:4],
        ref_verify[3, [15, 30, 45]].numpy(),
        atol=1e-5,
    )
    assert np.isneginf(out.logprobs.logprobs[2, 4:]).all()

    # Chunk 1 (cur_start_idx=2): r2 (plain row 0) and r3 (plain row 1).
    assert out.logprobs.logprob_token_ids[3, 1:2].tolist() == [7]
    np.testing.assert_allclose(
        out.logprobs.logprobs[3, 1:2], ref_plain[0, [7]].numpy(), atol=1e-5
    )
    assert np.isneginf(out.logprobs.logprobs[3, 2:]).all()

    assert out.logprobs.logprob_token_ids[4, 1:6].tolist() == [1, 2, 3, 4, 5]
    np.testing.assert_allclose(
        out.logprobs.logprobs[4, 1:6],
        ref_plain[1, [1, 2, 3, 4, 5]].numpy(),
        atol=1e-5,
    )


def test_step_without_top_logprobs_gathers_the_sampled_token_alone():
    """A step whose requests ask for `logprobs=0` skips the top-k graph, and the
    sampled token's logprob and rank equal the top-k graph's."""
    logits = torch.randn(4, 64, generator=torch.Generator().manual_seed(0))
    tokens = torch.tensor([[3], [10], [63], [0]])
    top_k = token_id_logprobs.gather_logprobs(
        logits, tokens, max_logprobs=5, include_topk=True
    )
    calls: list[str] = []
    runner = SimpleNamespace(
        input_batch=SimpleNamespace(max_num_logprobs=0),
        model_config=SimpleNamespace(max_logprobs=5),
        gather_logprobs=lambda *_args: calls.append("top_k") or top_k,
    )
    sampled_alone = TPUModelRunner.gather_sampled_token_logprobs.__wrapped__.__get__(
        runner
    )
    runner.gather_sampled_token_logprobs = lambda *args: (
        calls.append("sampled") or sampled_alone(*args)
    )
    step = dict(cur_start_idx=0, num_reqs=4, plan=token_id_logprobs.StepPlan())

    alone = token_id_logprobs.gather_chunk_logprobs(runner, logits, tokens, **step)
    runner.input_batch.max_num_logprobs = 5
    assert (
        token_id_logprobs.gather_chunk_logprobs(runner, logits, tokens, **step) is top_k
    )
    runner.input_batch.max_num_logprobs = 0
    runner.model_config.max_logprobs = 0
    assert (
        token_id_logprobs.gather_chunk_logprobs(runner, logits, tokens, **step) is top_k
    )

    assert calls == ["sampled", "top_k", "top_k"]
    assert alone.logprobs.shape == alone.logprob_token_ids.shape == (4, 1)
    assert torch.equal(alone.logprob_token_ids, top_k.logprob_token_ids[:, :1])
    assert torch.equal(alone.logprobs, top_k.logprobs[:, :1])
    assert torch.equal(alone.selected_token_ranks, top_k.selected_token_ranks)


@pytest.mark.parametrize("max_lp", [20, 0, -1])
def test_precompile_sweeps_warm_all_token_id_logprobs_buckets(monkeypatch, max_lp):
    monkeypatch.setattr(tpu_runner, "synchronize_tensors", lambda out: None)
    monkeypatch.delenv("TPU_PARALLEL_PRECOMPILE", raising=False)

    seen_sampled_alone: list[int] = []
    seen_for_ids: list[tuple[int, tuple[int, ...], tuple[int, ...]]] = []
    seen_with_ids: list[
        tuple[int, tuple[int, ...], tuple[int, ...], tuple[int, ...]]
    ] = []
    expected_widths = token_id_logprobs.static_widths(max_lp)

    runner = SimpleNamespace(
        num_reqs_paddings=[8, 16],
        num_tokens_paddings=[16, 32, 64, 128],
        max_num_reqs=16,
        device=torch.device("cpu"),
        model_config=SimpleNamespace(max_logprobs=max_lp),
        speculative_config=SimpleNamespace(num_speculative_tokens=2),
        _precompile_timed=lambda _name: contextlib.nullcontext(),
        _dummy_logits=lambda n: torch.zeros((n, 8)),
        spec_logprob_row_tokens=lambda *_args: torch.zeros(
            (_args[-1].shape[0], 1), dtype=torch.int64
        ),
        gather_logprobs=lambda logits, _toks: SimpleNamespace(logprobs=logits),
        gather_sampled_token_logprobs=lambda logits, _toks: (
            seen_sampled_alone.append(logits.shape[0])
            or SimpleNamespace(logprobs=logits)
        ),
        gather_logprobs_for_token_ids=lambda logits, _toks, ids, mask: (
            seen_for_ids.append((logits.shape[0], tuple(ids.shape), tuple(mask.shape)))
            or SimpleNamespace(logprobs=logits)
        ),
        gather_logprobs_with_token_ids=lambda logits, _toks, ids, mask, uc: (
            seen_with_ids.append(
                (logits.shape[0], tuple(ids.shape), tuple(mask.shape), tuple(uc.shape))
            )
            or SimpleNamespace(logprobs=logits)
        ),
    )
    runner._spec_verify_bucket_reachable = (
        TPUModelRunner._spec_verify_bucket_reachable.__get__(runner)
    )
    runner._max_spec_verify_len = TPUModelRunner._max_spec_verify_len.__get__(runner)

    TPUModelRunner._precompile_gather_logprobs(runner)
    expected_plain_for = [
        (n, (n * w,), (n * (1 + w),)) for n in [8, 16] for w in expected_widths
    ]
    expected_plain_with = (
        [(n, (n * w,), (n * (1 + w),), (n,)) for n in [8, 16] for w in expected_widths]
        if max_lp > 0
        else []
    )
    assert seen_sampled_alone == ([8, 16] if max_lp > 0 else [])
    assert seen_for_ids == expected_plain_for
    assert seen_with_ids == expected_plain_with

    seen_sampled_alone.clear()
    seen_for_ids.clear()
    seen_with_ids.clear()
    TPUModelRunner._precompile_spec_logprobs(runner)
    # With max_num_reqs=16 and k=2, max positions = 48 pads into 16, 32, 64;
    # 128 has prev_num_tokens=64 >= 48 and must be skipped.
    expected_spec_for = [
        (nt, (nt * w,), (nt * (1 + w),)) for nt in [16, 32, 64] for w in expected_widths
    ]
    expected_spec_with = (
        [
            (nt, (nt * w,), (nt * (1 + w),), (nt,))
            for nt in [16, 32, 64]
            for w in expected_widths
        ]
        if max_lp > 0
        else []
    )
    assert seen_sampled_alone == ([16, 32, 64] if max_lp > 0 else [])
    assert seen_for_ids == expected_spec_for
    assert seen_with_ids == expected_spec_with


@pytest.mark.parametrize("include_topk", [False, True])
def test_stage_chunk_inputs_recycles_h2d_buffers(include_topk):
    runner = SimpleNamespace(
        device=torch.device("cpu"),
        _unfenced_h2d_sources=[],
        _fenced_h2d_sources=[],
        _free_h2d_sources={},
        _registered_h2d_sources=set(),
    )
    ids1, mask1, custom1 = token_id_logprobs.stage_chunk_inputs(
        runner,
        ["r0", "r1"],
        {"r0": [7, 9], "r1": [13]},
        num_reqs=2,
        padded_rows=2,
        width=4,
        max_logprobs=4,
        include_topk=include_topk,
    )
    # Returned tensors stay flat 1D to avoid device-side eager .view() programs.
    assert ids1.shape == (8,)
    assert mask1.shape == (10,)
    if include_topk:
        assert custom1 is not None
        assert custom1.shape == (2,)
        assert custom1.tolist() == [True, True]
        assert len(runner._unfenced_h2d_sources) == 3
        first_ptrs = (
            ids1.untyped_storage().data_ptr(),
            mask1.untyped_storage().data_ptr(),
            custom1.untyped_storage().data_ptr(),
        )
    else:
        assert custom1 is None
        assert len(runner._unfenced_h2d_sources) == 2
        first_ptrs = (
            ids1.untyped_storage().data_ptr(),
            mask1.untyped_storage().data_ptr(),
        )

    # Simulate fence completion releasing the buffers back to the free pool.
    for _buf, release_cb in runner._unfenced_h2d_sources:
        release_cb()
    runner._unfenced_h2d_sources.clear()

    # Step 2: r1 drops custom IDs; stale slots and use_custom[1] must zero.
    ids2, mask2, custom2 = token_id_logprobs.stage_chunk_inputs(
        runner,
        ["r0", "r1"],
        {"r0": [11]},
        num_reqs=2,
        padded_rows=2,
        width=4,
        max_logprobs=4,
        include_topk=include_topk,
    )
    if include_topk:
        assert custom2 is not None
        assert (
            ids2.untyped_storage().data_ptr(),
            mask2.untyped_storage().data_ptr(),
            custom2.untyped_storage().data_ptr(),
        ) == first_ptrs
        assert custom2.tolist() == [True, False]
    else:
        assert custom2 is None
        assert (
            ids2.untyped_storage().data_ptr(),
            mask2.untyped_storage().data_ptr(),
        ) == first_ptrs

    ids2_2d = ids2.view(2, 4)
    mask2_2d = mask2.view(2, 5)
    assert ids2_2d[0].tolist() == [11, 0, 0, 0]
    assert ids2_2d[1].tolist() == [0, 0, 0, 0]
    assert mask2_2d[0].tolist() == [True, True, False, False, False]
    if include_topk:
        assert mask2_2d[1].tolist() == [True, True, True, True, True]
    else:
        assert mask2_2d[1].tolist() == [True, False, False, False, False]


def test_plan_step_caps_plain_topk_max_cols():
    """Plain top-k steps cap host columns at `1 + max_num_logprobs`."""
    for max_num, expected_cols in [(None, None), (-1, None), (0, 1), (5, 6)]:
        batch = SimpleNamespace(
            logprob_token_ids={},
            req_ids=["r0"],
            num_reqs=1,
            num_logprobs={"r0": max_num} if max_num is not None else {},
            max_num_logprobs=max_num,
        )
        plan = token_id_logprobs.plan_step(batch, 20, _get_padded_token_len)
        assert plan == token_id_logprobs.StepPlan(max_cols=expected_cols)

    # Inactive custom entry (req not in active slice) falls back to plain cap.
    stale_batch = SimpleNamespace(
        logprob_token_ids={"stale": [1, 2]},
        req_ids=["r0"],
        num_reqs=1,
        num_logprobs={"r0": 3},
        max_num_logprobs=3,
    )
    assert token_id_logprobs.plan_step(
        stale_batch, 20, _get_padded_token_len
    ) == token_id_logprobs.StepPlan(max_cols=4)


def test_sample_tokens_plain_topk_caps_host_columns():
    """Plain top-k `sample_tokens` trims host rows to `1 + max_num_logprobs`."""
    torch.manual_seed(23)
    logits = torch.randn((4, 64), dtype=torch.bfloat16)
    model_max_lp = 6
    batch_max_lp = 4
    runner = _sample_tokens_runner(
        [logits],
        [2],
        model_config=SimpleNamespace(max_logprobs=model_max_lp),
    )
    runner.gather_logprobs = TPUModelRunner.gather_logprobs.__get__(runner)
    runner.input_batch.max_num_logprobs = batch_max_lp
    runner.input_batch.num_logprobs = {"r0": 2, "r1": batch_max_lp}
    runner.input_batch.logprob_token_ids = {}

    out = run_sample_tokens(runner)
    assert out.logprobs is not None
    assert out.logprobs.logprob_token_ids.shape == (2, 1 + batch_max_lp)
    assert out.logprobs.logprobs.shape == (2, 1 + batch_max_lp)
    topk_idx = torch.topk(logits[1], batch_max_lp).indices
    assert out.logprobs.logprob_token_ids[1, 1:].tolist() == topk_idx.tolist()
