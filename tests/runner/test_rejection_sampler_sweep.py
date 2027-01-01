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
"""The rejection-sampler precompile sweep: shape order with and without
TPU_PARALLEL_PRECOMPILE, and why rotating it is safe."""

import contextlib
import functools
from types import SimpleNamespace

import pytest
import torch

from tests.runner.precompile_sweep_checks import ops_outside_aten as _ops_outside_aten
from vllm_torchtpu.layers.adapter.sample import rejection_sampler as rs
from vllm_torchtpu.layers.adapter.sample.top_k_top_p import CANDIDATE_BLOCK
from vllm_torchtpu.runner import tpu_runner
from vllm_torchtpu.runner.tpu_runner import TPUModelRunner

FLAG = "TPU_PARALLEL_PRECOMPILE"
K = 3


class _Sampler:
    """Records the (num_tokens, num_reqs) of each warmup call, read off the
    tensors the sweep built for it."""

    synthetic_mode = False

    def __init__(self):
        self.calls: list[tuple[int, int]] = []
        self.do_sampling_calls: list[bool] = []
        self.verify_row_split = None

    def __call__(self, *, draft_token_ids, num_draft_tokens, **kwargs):
        self.calls.append((draft_token_ids.shape[0], num_draft_tokens.shape[0]))
        self.do_sampling_calls.append(bool(kwargs.get("do_sampling", False)))
        return draft_token_ids


def _logits(dummy_logits, bonus_logits_indices, target_logits_indices):
    return bonus_logits_indices, dummy_logits


def _runner():
    runner = SimpleNamespace(
        _is_async_drafter=True,
        speculative_config=SimpleNamespace(num_speculative_tokens=K),
        rejection_sampler=_Sampler(),
        num_tokens_paddings=[32, 64, 128, 256, 384, 512, 768],
        num_reqs_paddings=[8, 16, 32, 64, 128, 192],
        max_num_reqs=192,
        vocab_size=4,
        _hidden_states_dtype=torch.float32,
        device="cpu",
        spec_bonus_and_target_logits=_logits,
        spec_gather_bonus_and_target_logits=_logits,
        _precompile_timed=lambda name: contextlib.nullcontext(),
        # The greedy top-token verify and top-k candidate warmups are off.
        _greedy_head_owner=None,
        _topk_candidate_blocks=lambda: 0,
        _precompile_synthetic_verify_heads=lambda pairs: None,
        drafter=None,
    )
    runner._spec_verify_bucket_reachable = functools.partial(
        TPUModelRunner._spec_verify_bucket_reachable, runner
    )
    return runner, runner.rejection_sampler.calls


def _sweep(monkeypatch, flag, rank=3):
    monkeypatch.setattr(tpu_runner, "synchronize_tensors", lambda out: None)
    monkeypatch.setenv("LOCAL_RANK", str(rank))
    monkeypatch.delenv("TPU_SPEC_PRECOMPILE_SAMPLER_VARIANTS", raising=False)
    if flag is None:
        monkeypatch.delenv(FLAG, raising=False)
    else:
        monkeypatch.setenv(FLAG, flag)
    runner, calls = _runner()
    TPUModelRunner._precompile_rejection_sampler(runner)  # type: ignore[arg-type]
    # Each warmup shape runs the greedy verify path and the 3 default non-greedy
    # variants (full, no top-k/top-p, top-p only).
    assert calls[::4] == calls[1::4] == calls[2::4] == calls[3::4]
    return calls[::4]


# The reachable (padded_logits_length, padded_num_reqs) pairs for these
# paddings with K=3, in runtime bucket order; max_logits_len is 768.
PAIRS = [
    (32, 8),
    (32, 16),
    (32, 32),
    (64, 16),
    (64, 32),
    (64, 64),
    (128, 32),
    (128, 64),
    (128, 128),
    (256, 64),
    (256, 128),
    (256, 192),
    (384, 128),
    (384, 192),
    (512, 128),
    (512, 192),
    (768, 192),
]


@pytest.mark.parametrize("flag", [None, "0"])
def test_order_is_the_bucket_order_without_the_flag(monkeypatch, flag):
    assert _sweep(monkeypatch, flag) == PAIRS


@pytest.mark.parametrize("rank", [0, 3, 7, 11])
def test_flag_starts_each_local_rank_at_its_share_of_the_sweep(monkeypatch, rank):
    # 8 local ranks per host; a local rank past 8 wraps around.
    start = rank % 8 * len(PAIRS) // 8
    assert _sweep(monkeypatch, "1", rank=rank) == PAIRS[start:] + PAIRS[:start]


@pytest.mark.parametrize("rank", [0, 3, 7])
def test_row_split_shapes_run_last_in_the_same_order(monkeypatch, rank):
    """A synthetic verify whose rows split over the TP ranks samples with a
    token all-gather: every rank warms those shapes after its rotated share,
    in bucket order, so the ranks' collectives line up."""
    split = {64, 192}
    monkeypatch.setattr(tpu_runner, "synchronize_tensors", lambda out: None)
    monkeypatch.setenv("LOCAL_RANK", str(rank))
    monkeypatch.setenv(FLAG, "1")
    monkeypatch.setenv("TPU_SPEC_PRECOMPILE_SYNTHETIC_VERIFY_ONLY", "1")
    monkeypatch.setenv("TPU_SPEC_SYNTHETIC_ONE_ROW_VERIFY", "1")
    monkeypatch.delenv("TPU_SPEC_PRECOMPILE_SAMPLER_VARIANTS", raising=False)
    runner, _ = _runner()
    runner.rejection_sampler.synthetic_mode = True
    runner._synthetic_rows_split = lambda num_reqs: num_reqs in split
    warmed = []

    def synthetic_verify(draft_token_ids, *args):
        warmed.append((draft_token_ids.shape[0], args[3].shape[0]))

    runner._precompile_synthetic_verify = synthetic_verify
    TPUModelRunner._precompile_rejection_sampler(runner)  # type: ignore[arg-type]
    rotated = [p for p in PAIRS if p[1] not in split]
    start = rank * len(rotated) // 8
    assert warmed == (
        rotated[start:] + rotated[:start] + [p for p in PAIRS if p[1] in split]
    )


def _recording(fn, graphs, also=None):
    def record(gm, example_inputs):
        graphs.append(gm)
        if also is not None:
            also.append(gm)
        return gm.forward

    return torch.compile(
        fn._torchdynamo_orig_callable, backend=record, fullgraph=True, dynamic=False
    )


def _no_collectives(*args, **kwargs):
    raise AssertionError("eager collective in the rejection-sampler sweep")


@pytest.mark.parametrize("optional_paths", [False, True])
@pytest.mark.parametrize("synthetic", [False, True])
def test_rotated_sweep_holds_no_collective(monkeypatch, synthetic, optional_paths):
    """Rotation lets ranks reach each shape at different times, so a collective
    anywhere in the sweep would deadlock them. Run the real sweep on CPU, with
    the real rejection sampler and verify preludes recorded as they compile,
    and with torch.distributed's collectives raising if called eagerly.
    optional_paths also warms the greedy top-token verify and the top-k
    candidate sampling path."""
    graphs: list[torch.fx.GraphModule] = []
    sampler_graphs: dict[str, list[torch.fx.GraphModule]] = {}
    for name in (
        "_greedy_rejection_sample_with_segment",
        "_greedy_rejection_sample_from_argmax",
        "_random_rejection_sample_with_segment",
    ):
        sampler_graphs[name] = []
        monkeypatch.setattr(
            rs, name, _recording(getattr(rs, name), graphs, sampler_graphs[name])
        )
    for name in (
        "all_reduce",
        "all_gather",
        "all_gather_into_tensor",
        "reduce_scatter_tensor",
        "all_to_all_single",
        "broadcast",
    ):
        monkeypatch.setattr(torch.distributed, name, _no_collectives)
    monkeypatch.setattr(tpu_runner, "synchronize_tensors", lambda out: None)
    monkeypatch.delenv(FLAG, raising=False)
    monkeypatch.delenv("TPU_SPEC_PRECOMPILE_SAMPLER_VARIANTS", raising=False)

    spec_config = (
        SimpleNamespace(
            rejection_sample_method="synthetic", synthetic_acceptance_rates=[0.5] * K
        )
        if synthetic
        else None
    )
    runner = SimpleNamespace(
        _is_async_drafter=True,
        speculative_config=SimpleNamespace(num_speculative_tokens=K),
        rejection_sampler=rs.RejectionSampler(spec_config, torch.device("cpu")),
        num_tokens_paddings=[8, 16],
        num_reqs_paddings=[2, 4],
        max_num_reqs=4,
        # The top-k candidate path needs whole CANDIDATE_BLOCKs of vocab.
        vocab_size=2 * CANDIDATE_BLOCK if optional_paths else 16,
        _greedy_head_owner=object() if optional_paths else None,
        _hidden_states_dtype=torch.float32,
        device="cpu",
        _precompile_timed=lambda name: contextlib.nullcontext(),
        # No row split: these shapes are all in the rotated share.
        _synthetic_rows_split=lambda num_reqs: False,
        _precompile_synthetic_verify_heads=lambda pairs: None,
        drafter=None,
    )
    runner.spec_bonus_and_target_logits = functools.partial(
        _recording(TPUModelRunner.spec_bonus_and_target_logits, graphs), None
    )
    runner.spec_gather_bonus_and_target_logits = functools.partial(
        _recording(TPUModelRunner.spec_gather_bonus_and_target_logits, graphs), None
    )
    runner._spec_verify_bucket_reachable = functools.partial(
        TPUModelRunner._spec_verify_bucket_reachable, runner
    )
    candidate_calls = []

    def topk_candidate_blocks():
        candidate_calls.append(1)
        return 2 if optional_paths else 0

    runner._topk_candidate_blocks = topk_candidate_blocks
    token_graphs: list[torch.fx.GraphModule] = []
    runner.spec_bonus_and_target_tokens = functools.partial(
        _recording(TPUModelRunner.spec_bonus_and_target_tokens, token_graphs), None
    )
    runner._precompile_top_token_verify = functools.partial(
        TPUModelRunner._precompile_top_token_verify, runner
    )
    torch._dynamo.reset()
    try:
        # Every shape and variant is its own dynamic=False graph; the runner
        # widens Dynamo's limits for that (TPUModelRunner.__init__), which this
        # test skips. config.patch, not monkeypatch.setattr: under pytest 9.2
        # monkeypatch's undo deletes torch config entries for the rest of the
        # session (pytest-dev/pytest#15287).
        with torch._dynamo.config.patch(
            cache_size_limit=1024, accumulated_recompile_limit=1024
        ):
            TPUModelRunner._precompile_rejection_sampler(runner)  # type: ignore[arg-type]
    finally:
        # Drop the recording backend's entries so later tests compile afresh.
        torch._dynamo.reset()

    # Each shape compiles the 3 default random variants (full, no top-k/top-p,
    # top-p only), plus the top-k candidate variant when that path is on.
    shapes = len(sampler_graphs["_greedy_rejection_sample_with_segment"])
    assert shapes > 0
    assert len(sampler_graphs["_random_rejection_sample_with_segment"]) == shapes * (
        4 if optional_paths else 3
    )
    # The optional paths ran only when enabled.
    assert bool(token_graphs) == optional_paths
    assert candidate_calls
    assert [op for gm in graphs + token_graphs for op in _ops_outside_aten(gm)] == []


@torch.library.custom_op("rotation_sweep_test::exchange", mutates_args=())
def _exchange(x: torch.Tensor) -> torch.Tensor:
    return x.clone()


@_exchange.register_fake
def _(x):
    return torch.empty_like(x)


def test_check_flags_a_traced_collective(tmp_path):
    """Positive control on the thing the check exists for: a collective call
    compiled into a graph (one-rank gloo group, so it can trace on CPU). An
    earlier test in the same session may have left a default group up; the
    trace needs only some default group, so reuse it rather than init twice."""
    owns_group = not torch.distributed.is_initialized()
    if owns_group:
        torch.distributed.init_process_group(
            "gloo", init_method=f"file://{tmp_path}/store", rank=0, world_size=1
        )
    try:
        graphs: list[torch.fx.GraphModule] = []

        def record(gm, example_inputs):
            graphs.append(gm)
            return gm.forward

        def reduce(x):
            torch.distributed.all_reduce(x)
            return x + 1

        torch.compile(reduce, backend=record, fullgraph=True)(torch.ones(2))
        assert "_c10d_functional.all_reduce" in _ops_outside_aten(graphs[0])
    finally:
        if owns_group:
            torch.distributed.destroy_process_group()


@pytest.mark.parametrize("keyed_rng", [True, False])
def test_keyed_rng_skips_unreachable_unkeyed_non_greedy_warmup(monkeypatch, keyed_rng):
    """When TPU_SAMPLER_KEYED_RNG is enabled, serving routes non-greedy verify
    to `_sample_real_verify_keyed`, so precompile must skip the unkeyed
    `do_sampling=True` rejection_sampler calls while still warming the prelude
    and keyed verify paths."""
    monkeypatch.setattr(tpu_runner, "synchronize_tensors", lambda out: None)
    monkeypatch.delenv(FLAG, raising=False)
    monkeypatch.delenv("TPU_SPEC_PRECOMPILE_SAMPLER_VARIANTS", raising=False)
    monkeypatch.setenv("TPU_SAMPLER_KEYED_RNG", "1" if keyed_rng else "0")

    runner, _ = _runner()
    gather_calls: list[tuple[int, int]] = []
    keyed_calls: list[tuple[int, int]] = []
    row_scoped_calls: list[tuple[int, int]] = []

    def record_gather(dummy_logits, bonus_logits_indices, target_logits_indices):
        gather_calls.append((dummy_logits.shape[0], bonus_logits_indices.shape[0]))
        return bonus_logits_indices, dummy_logits

    def record_keyed(
        dummy_logits,
        target_logits,
        draft_token_ids,
        segment_ids,
        group_indices,
        draft_lengths,
    ):
        keyed_calls.append((draft_token_ids.shape[0], draft_lengths.shape[0]))

    def record_row_scoped(
        dummy_logits,
        draft_token_ids,
        target_logits_indices,
        segment_ids,
        group_indices,
        draft_lengths,
        bonus_logits_indices,
    ):
        row_scoped_calls.append((draft_token_ids.shape[0], draft_lengths.shape[0]))

    runner.spec_gather_bonus_and_target_logits = record_gather
    runner._precompile_real_verify_keyed = record_keyed
    runner._precompile_verify_row_scoped = record_row_scoped
    runner._topk_candidate_blocks = lambda: 4

    TPUModelRunner._precompile_rejection_sampler(runner)  # type: ignore[arg-type]

    assert gather_calls == PAIRS
    greedy_count = sum(not flag for flag in runner.rejection_sampler.do_sampling_calls)
    unkeyed_non_greedy_count = sum(
        flag for flag in runner.rejection_sampler.do_sampling_calls
    )
    assert greedy_count == len(PAIRS)
    if keyed_rng:
        assert unkeyed_non_greedy_count == 0
        assert keyed_calls == PAIRS
        assert row_scoped_calls == PAIRS
    else:
        assert unkeyed_non_greedy_count == 4 * len(PAIRS)
        assert keyed_calls == []
        assert row_scoped_calls == []


@pytest.mark.parametrize("keyed_rng", [True, False])
@pytest.mark.parametrize("with_grammar", [False, True])
@pytest.mark.parametrize("with_min_tokens", [False, True])
def test_keyed_rng_serving_verify_routes_all_non_greedy_paths(
    monkeypatch, keyed_rng, with_grammar, with_min_tokens
):
    """Under TPU_SAMPLER_KEYED_RNG=1, `_sample_spec_verify_chunk` must route
    every non-greedy real verify (including grammar and min_tokens) to
    `_sample_real_verify_keyed`, never to unkeyed
    `rejection_sampler(..., do_sampling=True)`."""
    monkeypatch.delenv("TPU_SPEC_PRECOMPILE_SAMPLER_VARIANTS", raising=False)
    monkeypatch.setenv("TPU_SAMPLER_KEYED_RNG", "1" if keyed_rng else "0")

    sampler = _Sampler()
    keyed_verify_calls: list[bool] = []
    logits = torch.zeros((4, 8), dtype=torch.float32)
    md = SimpleNamespace(
        draft_token_ids=torch.zeros((4,), dtype=torch.int32),
        draft_lengths=torch.tensor([2, 2], dtype=torch.int32),
        draft_lengths_cpu=torch.tensor([2, 2], dtype=torch.int32),
        bonus_logits_indices=torch.tensor([0, 1], dtype=torch.int32),
        target_logits_indices=torch.tensor([0, 1, 2, 3], dtype=torch.int32),
        segment_ids=torch.tensor([0, 0, 1, 1], dtype=torch.int32),
        group_indices=torch.tensor([0, 2], dtype=torch.int32),
        synthetic_output=None,
        synthetic_verify=None,
        row_scoped_bonus_logits=None,
    )

    def fake_keyed(
        bonus_logits,
        target_logits,
        md_arg,
        grammar_arg,
        start_idx,
        end_idx,
        scheduled_spec_decode_tokens=None,
    ):
        keyed_verify_calls.append(grammar_arg is not None)
        return torch.zeros((2, 1 + K), dtype=torch.int32)

    runner = SimpleNamespace(
        rejection_sampler=sampler,
        speculative_config=SimpleNamespace(num_speculative_tokens=K),
        spec_gather_bonus_and_target_logits=lambda x, b, t: (
            torch.zeros((2, 8)),
            torch.zeros((4, 8)),
        ),
        structured_decoding_manager=SimpleNamespace(
            mask_spec_logits=lambda tl, bl, *args: (tl, bl)
        ),
        _mask_min_tokens=lambda x, rows, min_toks: x,
        _sample_real_verify_keyed=fake_keyed,
        _build_padded_sampling_params=lambda s, e, bl: (
            torch.ones((2, 1)),
            torch.zeros((2, 1), dtype=torch.int32),
            torch.ones((2, 1)),
        ),
        _sampler_topk_candidates=lambda s, e, g: 0,
        _sampler_applies_topk_topp=lambda: True,
        _sampler_applies_top_k=lambda: True,
        sample_from_logits_func=lambda bl, *args, **kwargs: torch.zeros(
            (2, 1), dtype=torch.int32
        ),
        drafter=None,
    )
    runner._keyed_real_verify = functools.partial(
        TPUModelRunner._keyed_real_verify, runner
    )
    runner._verify_draft_probs = functools.partial(
        TPUModelRunner._verify_draft_probs, runner
    )

    grammar_output = SimpleNamespace() if with_grammar else None
    scheduler_output = SimpleNamespace(scheduled_spec_decode_tokens={})
    min_toks = {0: (0, frozenset({1}))} if with_min_tokens else None

    TPUModelRunner._sample_spec_verify_chunk(
        runner,  # type: ignore[arg-type]
        logits=logits,
        md=md,  # type: ignore[arg-type]
        grammar_output=grammar_output,  # type: ignore[arg-type]
        scheduler_output=scheduler_output,  # type: ignore[arg-type]
        cur_start_idx=0,
        cur_end_idx=2,
        all_greedy=False,
        sampling_generator=None,
        min_toks=min_toks,
    )

    if keyed_rng:
        assert keyed_verify_calls == [with_grammar]
        assert sampler.do_sampling_calls == []
    else:
        assert keyed_verify_calls == []
        assert sampler.do_sampling_calls == [True]


def test_check_flags_an_op_outside_aten():
    """Positive control: the check would see a custom op slipped into a graph."""
    graphs: list[torch.fx.GraphModule] = []

    def record(gm, example_inputs):
        graphs.append(gm)
        return gm.forward

    torch.compile(lambda x: _exchange(x) + 1, backend=record, fullgraph=True)(
        torch.ones(2)
    )
    assert _ops_outside_aten(graphs[0]) == ["rotation_sweep_test.exchange.default"]
