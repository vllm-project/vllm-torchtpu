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
import weakref
from types import SimpleNamespace

import pytest
import torch

from tests.runner.precompile_sweep_checks import ops_outside_aten as _ops_outside_aten
from vllm_torchtpu.layers.adapter.sample import rejection_sampler as rs
from vllm_torchtpu.layers.adapter.sample.top_k_top_p import (
    CANDIDATE_BLOCK,
    random_sampler_variants,
)
from vllm_torchtpu.runner import spec_verify_argmax, tpu_runner
from vllm_torchtpu.runner.tpu_runner import TPUModelRunner
from vllm_torchtpu.spec_decode.dspark import DSparkProposer

FLAG = "TPU_PARALLEL_PRECOMPILE"
K = 3


class _Sampler:
    """Records the (num_tokens, num_reqs) of each warmup call, read off the
    tensors the sweep built for it, and the (topk_candidates,
    apply_topk_topp) of each non-greedy one, with the shape and dtype of
    its draft_probs (None without) and the size of its `recover_u`."""

    synthetic_mode = False

    def __init__(self):
        self.calls: list[tuple[int, int]] = []
        self.variants: list[tuple[int, bool]] = []
        self.draft_probs: list[
            tuple[int, tuple[tuple[int, ...], torch.dtype] | None]
        ] = []
        self.recover_u_bytes: list[int] = []

    def __call__(self, *, draft_token_ids, num_draft_tokens, **kwargs):
        self.calls.append((draft_token_ids.shape[0], num_draft_tokens.shape[0]))
        if kwargs.get("do_sampling"):
            self.variants.append(
                (kwargs.get("topk_candidates", 0), kwargs.get("apply_topk_topp", True))
            )
            q = kwargs.get("draft_probs")
            self.draft_probs.append(
                (
                    draft_token_ids.shape[0],
                    None if q is None else (tuple(q.shape), q.dtype),
                )
            )
            u = kwargs["recover_u"]
            self.recover_u_bytes.append(u.numel() * u.element_size())
        return draft_token_ids


def _drafter(probabilistic: bool | None, vocab_size: int = 4):
    """No drafter (None), or a DSpark drafter that drafts greedily or samples
    its drafts; only a sampling one's verify also takes q (draft_probs)."""
    if probabilistic is None:
        return None
    drafter = object.__new__(DSparkProposer)
    drafter.probabilistic = probabilistic
    # Stands in for the q gather the warmup compiles, and records each
    # verify length it is warmed at.
    warmed = []

    def warmup_draft_probs(segment_ids, group_indices):
        n = segment_ids.shape[0]
        assert group_indices.shape == (n,)
        warmed.append(n)
        return torch.zeros((n, vocab_size), dtype=torch.float32)

    drafter.warmup_draft_probs = warmup_draft_probs
    drafter.warmed_q_lengths = warmed
    return drafter


def _logits(dummy_logits, bonus_logits_indices, target_logits_indices):
    return bonus_logits_indices, dummy_logits


def _argmax_ids(dummy_logits, bonus_logits_indices, target_logits_indices):
    return bonus_logits_indices.to(torch.int64), target_logits_indices.to(torch.int64)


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
        spec_gather_bonus_and_target_logits=_logits,
        _precompile_timed=lambda name: contextlib.nullcontext(),
        # The greedy top-token verify, candidate verify and top-k candidate
        # warmups are off, and the drafter is greedy (no draft-probs variants).
        _greedy_head_owner=None,
        _candidate_head=None,
        _topk_candidate_blocks=lambda: 0,
        drafter=None,
        _pp_is_last=True,
        _mtp_prefill_only=False,
    )
    runner._spec_verify_bucket_reachable = functools.partial(
        TPUModelRunner._spec_verify_bucket_reachable, runner
    )
    runner._max_spec_verify_len = functools.partial(
        TPUModelRunner._max_spec_verify_len, runner
    )
    runner._spec_verify_warm_pairs = functools.partial(
        TPUModelRunner._spec_verify_warm_pairs, runner
    )
    return runner, runner.rejection_sampler.calls


def _sweep(monkeypatch, flag, rank=3):
    monkeypatch.setattr(tpu_runner, "synchronize_tensors", lambda out: None)
    monkeypatch.setattr(spec_verify_argmax, "spec_bonus_and_target_argmax", _argmax_ids)
    monkeypatch.setenv("LOCAL_RANK", str(rank))
    if flag is None:
        monkeypatch.delenv(FLAG, raising=False)
    else:
        monkeypatch.setenv(FLAG, flag)
    runner, calls = _runner()
    TPUModelRunner._precompile_rejection_sampler(runner)  # type: ignore[arg-type]
    # Each warmup shape runs the argmax-first greedy verify path, its dense
    # greedy fallback, and the non-greedy path with and without top-k/top-p.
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


@pytest.mark.parametrize(
    "probabilistic", [None, False, True], ids=["no_drafter", "greedy", "sampled"]
)
@pytest.mark.parametrize("blocks", [0, 2])
def test_non_greedy_warmups_are_the_random_sampler_variants(
    monkeypatch, blocks, probabilistic
):
    """Each shape warms the non-greedy verify path once per
    random_sampler_variants entry, the list _precompile_sample_from_logits
    warms too, so a new variant reaches both precompiles. A probabilistic
    drafter warms each variant again with a [num_tokens, vocab] float32 q,
    the q gather_draft_probs returns; a greedy one does not."""
    monkeypatch.setattr(tpu_runner, "synchronize_tensors", lambda out: None)
    monkeypatch.setattr(spec_verify_argmax, "spec_bonus_and_target_argmax", _argmax_ids)
    monkeypatch.delenv(FLAG, raising=False)
    runner, _ = _runner()
    runner._topk_candidate_blocks = lambda: blocks
    runner.drafter = _drafter(probabilistic)
    TPUModelRunner._precompile_rejection_sampler(runner)  # type: ignore[arg-type]
    variants = random_sampler_variants(blocks)
    passes = 2 if probabilistic else 1
    assert runner.rejection_sampler.variants == variants * passes * len(PAIRS)
    expected_q = [
        (n, ((n, runner.vocab_size), torch.float32) if q_pass else None)
        for n, _ in PAIRS
        for q_pass in range(passes)
        for _ in variants
    ]
    assert runner.rejection_sampler.draft_probs == expected_q
    # Only a probabilistic drafter's q gather is warmed, once per verify
    # length.
    if runner.drafter is not None:
        assert runner.drafter.warmed_q_lengths == (
            list(dict.fromkeys(n for n, _ in PAIRS)) if probabilistic else []
        )


@pytest.mark.parametrize(
    ("max_num_reqs", "rows"),
    [
        # max_num_reqs * (K + 1) = 256, below the largest bucket (768).
        (64, 256),
        # 768 = the largest bucket.
        (192, 768),
    ],
)
def test_spec_verify_reserve_is_the_largest_warmed_recover_u(
    monkeypatch, max_num_reqs, rows
):
    """profile_run never verifies, so the KV cache budget must leave room for
    the largest `recover_u` the non-greedy verify warmup allocates."""
    monkeypatch.setattr(tpu_runner, "synchronize_tensors", lambda out: None)
    monkeypatch.setattr(spec_verify_argmax, "spec_bonus_and_target_argmax", _argmax_ids)
    monkeypatch.delenv(FLAG, raising=False)
    runner, _ = _runner()
    # bfloat16 logits, so a reserve sized by the logits dtype would be off.
    runner._hidden_states_dtype = torch.bfloat16
    runner.max_num_reqs = max_num_reqs
    runner.num_reqs_paddings = [
        n for n in runner.num_reqs_paddings if n <= max_num_reqs
    ]
    TPUModelRunner._precompile_rejection_sampler(runner)  # type: ignore[arg-type]
    largest = max(runner.rejection_sampler.recover_u_bytes)
    # The longest verify chunk's rows x vocab_size float32.
    assert largest == rows * runner.vocab_size * 4
    assert TPUModelRunner.spec_verify_hbm_reserve_bytes(runner) == largest  # type: ignore[arg-type]


@pytest.mark.parametrize("flag", [None, "1"])
def test_verify_warmup_holds_one_recover_u_at_a_time(monkeypatch, flag):
    """spec_verify_hbm_reserve_bytes reserves one `recover_u`, so the warmup
    builds it once per length, not per (length, num_reqs) pair, and drops the
    previous length's before building the next length's logits."""
    monkeypatch.setattr(tpu_runner, "synchronize_tensors", lambda out: None)
    monkeypatch.setattr(spec_verify_argmax, "spec_bonus_and_target_argmax", _argmax_ids)
    monkeypatch.setenv("LOCAL_RANK", "3")
    if flag is None:
        monkeypatch.delenv(FLAG, raising=False)
    else:
        monkeypatch.setenv(FLAG, flag)
    runner, _ = _runner()
    # bfloat16 logits, so only `recover_u` is a float32 [rows, vocab] tensor.
    runner._hidden_states_dtype = torch.bfloat16
    built: list[weakref.ref] = []
    live_at_build: list[int] = []
    zeros = torch.zeros

    def tracking_zeros(*args, **kwargs):
        t = zeros(*args, **kwargs)
        if t.dim() == 2 and t.shape[1] == runner.vocab_size:
            # A [rows, vocab] tensor: the logits or `recover_u`.
            live_at_build.append(sum(r() is not None for r in built))
            if t.dtype == torch.float32:
                built.append(weakref.ref(t))
        return t

    monkeypatch.setattr(torch, "zeros", tracking_zeros)
    TPUModelRunner._precompile_rejection_sampler(runner)  # type: ignore[arg-type]

    assert len(built) == len({num_tokens for num_tokens, _ in PAIRS})
    assert live_at_build == [0] * (2 * len(built))


@pytest.mark.parametrize(
    "change",
    [
        {"speculative_config": None},
        {"_pp_is_last": False},
        {"_mtp_prefill_only": True},
    ],
)
def test_spec_verify_reserve_is_zero_where_no_step_verifies(change):
    runner, _ = _runner()
    for name, value in change.items():
        setattr(runner, name, value)
    assert TPUModelRunner.spec_verify_hbm_reserve_bytes(runner) == 0  # type: ignore[arg-type]


class _DtypeSampler(_Sampler):
    """Also records, per call, whether it is the greedy-top-tokens path
    (`target_argmax`) and the dtypes of the verify inputs."""

    def __init__(self):
        super().__init__()
        self.inputs: list[tuple[bool, tuple[torch.dtype, ...]]] = []

    def __call__(self, *, draft_token_ids, num_draft_tokens, **kwargs):
        if not kwargs.get("do_sampling"):
            self.inputs.append(
                (
                    kwargs.get("target_argmax") is not None,
                    (
                        draft_token_ids.dtype,
                        num_draft_tokens.dtype,
                        kwargs["segment_ids"].dtype,
                        kwargs["group_indices"].dtype,
                    ),
                )
            )
        return super().__call__(
            draft_token_ids=draft_token_ids, num_draft_tokens=num_draft_tokens, **kwargs
        )


def test_top_token_verify_sweep_warms_every_verify_shape(monkeypatch):
    """The greedy-top-tokens verify sweep (run by `_precompile_verify` when a
    greedy head owner is set) warms every (padded_logits_length,
    padded_num_reqs) pair of the stock sweep, with the stock greedy path's
    input dtypes and the dtypes `spec_bonus_and_target_tokens` gets at
    serving, so no greedy-top-tokens step compiles while serving."""
    monkeypatch.setattr(tpu_runner, "synchronize_tensors", lambda out: None)
    monkeypatch.setattr(spec_verify_argmax, "spec_bonus_and_target_argmax", _argmax_ids)
    monkeypatch.delenv(FLAG, raising=False)
    runner, _ = _runner()
    runner.rejection_sampler = sampler = _DtypeSampler()
    heads = []

    def tokens(tokens, bonus_logits_indices, target_logits_indices):
        heads.append(
            (
                tokens.shape,
                tokens.dtype,
                bonus_logits_indices.shape[0],
                bonus_logits_indices.dtype,
                target_logits_indices.dtype,
            )
        )
        return bonus_logits_indices, target_logits_indices

    runner.spec_bonus_and_target_tokens = tokens
    runner._precompile_top_token_verify = functools.partial(
        TPUModelRunner._precompile_top_token_verify, runner
    )
    TPUModelRunner._precompile_rejection_sampler(runner)  # type: ignore[arg-type]
    stock_calls = len(sampler.calls)
    stock_inputs = len(sampler.inputs)
    TPUModelRunner._precompile_top_token_verify_sweep(runner)  # type: ignore[arg-type]
    assert sampler.calls[stock_calls:] == PAIRS
    argmax_first_dtypes = {d for top, d in sampler.inputs[:stock_inputs] if top}
    dense_fallback_dtypes = {d for top, d in sampler.inputs[:stock_inputs] if not top}
    top_dtypes = [d for top, d in sampler.inputs[stock_inputs:] if top]
    assert len(dense_fallback_dtypes) == 1
    assert argmax_first_dtypes == dense_fallback_dtypes
    assert len(top_dtypes) == len(PAIRS)
    assert set(top_dtypes) == dense_fallback_dtypes
    assert heads == [
        (torch.Size([n, 1]), torch.int64, r, torch.int32, torch.int32) for n, r in PAIRS
    ]


@pytest.mark.parametrize("has_greedy_head", [False, True])
@pytest.mark.parametrize("synthetic", [False, True])
def test_from_argmax_warmup_has_single_owner_and_no_duplicate_sweep(
    monkeypatch, has_greedy_head, synthetic
):
    """Both verify sweeps warm ``_greedy_rejection_sample_from_argmax`` through
    ``warmup_greedy_verify_from_argmax``, and when ``_greedy_head_owner`` is set
    the stock sweep skips the duplicate from-argmax sampler call while still
    warming ``spec_bonus_and_target_argmax``."""
    monkeypatch.setattr(tpu_runner, "synchronize_tensors", lambda out: None)
    prelude_calls: list[tuple[int, int]] = []

    def argmax_prelude(dummy_logits, bonus_logits_indices, target_logits_indices):
        prelude_calls.append(
            (target_logits_indices.shape[0], bonus_logits_indices.shape[0])
        )
        return (
            bonus_logits_indices.to(torch.int64),
            target_logits_indices.to(torch.int64),
        )

    monkeypatch.setattr(
        spec_verify_argmax, "spec_bonus_and_target_argmax", argmax_prelude
    )
    monkeypatch.delenv(FLAG, raising=False)
    runner, _ = _runner()
    sampler_accept_u: list[torch.Tensor | None] = []

    class _RecordingSampler(_DtypeSampler):
        def __call__(self, **kwargs):
            if (
                not kwargs.get("do_sampling")
                and kwargs.get("target_argmax") is not None
            ):
                sampler_accept_u.append(kwargs["accept_u"])
            return super().__call__(**kwargs)

    runner.rejection_sampler = sampler = _RecordingSampler()
    sampler.synthetic_mode = synthetic
    runner._greedy_head_owner = object() if has_greedy_head else None
    runner.spec_bonus_and_target_tokens = lambda tokens, bonus_idx, target_idx: (
        bonus_idx.to(torch.int64),
        target_idx.to(torch.int64),
    )
    runner._precompile_top_token_verify = functools.partial(
        TPUModelRunner._precompile_top_token_verify, runner
    )

    orig_helper = spec_verify_argmax.warmup_greedy_verify_from_argmax
    helper_calls: list[tuple[int, int]] = []

    def spy_helper(r, **kwargs):
        helper_calls.append(
            (kwargs["target_argmax"].shape[0], kwargs["bonus_token_ids"].shape[0])
        )
        return orig_helper(r, **kwargs)

    monkeypatch.setattr(
        spec_verify_argmax, "warmup_greedy_verify_from_argmax", spy_helper
    )
    runner._precompile_rejection_sampler = functools.partial(
        TPUModelRunner._precompile_rejection_sampler, runner
    )
    runner._precompile_top_token_verify_sweep = functools.partial(
        TPUModelRunner._precompile_top_token_verify_sweep, runner
    )
    TPUModelRunner._precompile_verify(runner)  # type: ignore[arg-type]

    assert prelude_calls == PAIRS
    assert helper_calls == PAIRS
    assert len(sampler_accept_u) == len(PAIRS)
    if synthetic:
        assert all(u is not None and u.dtype == torch.float32 for u in sampler_accept_u)
    else:
        assert all(u is None for u in sampler_accept_u)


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


@pytest.mark.parametrize("probabilistic", [None, True])
@pytest.mark.parametrize("optional_paths", [False, True])
@pytest.mark.parametrize("synthetic", [False, True])
def test_rotated_sweep_holds_no_collective(
    monkeypatch, synthetic, optional_paths, probabilistic
):
    """Rotation lets ranks reach each shape at different times, so a collective
    anywhere in the sweep would deadlock them. Run the real sweep on CPU, with
    the real rejection sampler and verify preludes recorded as they compile,
    and with torch.distributed's collectives raising if called eagerly.
    optional_paths also warms the greedy top-token verify and the top-k
    candidate sampling path. A probabilistic drafter also warms the random
    path with q; its q gather is a CPU stub here, so the sweep covers the
    sampler's graph with q but not the gather's own graph."""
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

    spec_config = (
        SimpleNamespace(
            rejection_sample_method="synthetic", synthetic_acceptance_rates=[0.5] * K
        )
        if synthetic
        else None
    )
    # The top-k candidate path needs whole CANDIDATE_BLOCKs of vocab.
    vocab_size = 2 * CANDIDATE_BLOCK if optional_paths else 16
    runner = SimpleNamespace(
        _is_async_drafter=True,
        speculative_config=SimpleNamespace(num_speculative_tokens=K),
        rejection_sampler=rs.RejectionSampler(spec_config, torch.device("cpu")),
        num_tokens_paddings=[8, 16],
        num_reqs_paddings=[2, 4],
        max_num_reqs=4,
        vocab_size=vocab_size,
        _greedy_head_owner=object() if optional_paths else None,
        drafter=_drafter(probabilistic, vocab_size),
        _hidden_states_dtype=torch.float32,
        device="cpu",
        _precompile_timed=lambda name: contextlib.nullcontext(),
    )
    monkeypatch.setattr(
        spec_verify_argmax,
        "spec_bonus_and_target_argmax",
        _recording(spec_verify_argmax.spec_bonus_and_target_argmax, graphs),
    )
    runner.spec_gather_bonus_and_target_logits = functools.partial(
        _recording(TPUModelRunner.spec_gather_bonus_and_target_logits, graphs), None
    )
    runner._spec_verify_bucket_reachable = functools.partial(
        TPUModelRunner._spec_verify_bucket_reachable, runner
    )
    runner._max_spec_verify_len = functools.partial(
        TPUModelRunner._max_spec_verify_len, runner
    )
    runner._spec_verify_warm_pairs = functools.partial(
        TPUModelRunner._spec_verify_warm_pairs, runner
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
            # _precompile_verify runs this sweep after the stock one when
            # TPU_GREEDY_TOP_TOKENS resolved a greedy head owner.
            if runner._greedy_head_owner is not None:
                TPUModelRunner._precompile_top_token_verify_sweep(runner)  # type: ignore[arg-type]
    finally:
        # Drop the recording backend's entries so later tests compile afresh.
        torch._dynamo.reset()

    # Each shape compiles the random path with and without top-k/top-p, plus
    # the top-k candidate variant when that path is on; each again with q
    # under a probabilistic drafter.
    shapes = len(sampler_graphs["_greedy_rejection_sample_with_segment"])
    assert shapes > 0
    assert len(sampler_graphs["_greedy_rejection_sample_from_argmax"]) == shapes
    variants = 3 if optional_paths else 2
    passes = 2 if probabilistic else 1
    assert len(sampler_graphs["_random_rejection_sample_with_segment"]) == (
        shapes * variants * passes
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
