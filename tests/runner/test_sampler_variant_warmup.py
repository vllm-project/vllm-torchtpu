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
"""TPU_SPEC_PRECOMPILE_SAMPLER_VARIANTS: the synthetic one-row verify warms
only the sampler variants serving can pick, and serving's verify steps then
compile nothing new."""

import contextlib
import functools
from types import SimpleNamespace

import pytest
import torch
from vllm import SamplingParams

from vllm_torchtpu.layers.adapter.sample import rejection_sampler as rs
from vllm_torchtpu.layers.adapter.sample.top_k_top_p import CANDIDATE_BLOCK
from vllm_torchtpu.runner import tpu_runner
from vllm_torchtpu.runner.tpu_runner import (
    SAMPLER_VARIANTS,
    TPUModelRunner,
    default_sampler_variant,
    sampler_variant_name,
)

ENV = "TPU_SPEC_PRECOMPILE_SAMPLER_VARIANTS"
K = 3
VOCAB = 2 * CANDIDATE_BLOCK
BLOCKS = 2

# Default sampling params (generation configs) and the variant a batch on
# them picks. MiniMax-M3.1-Flash ships temperature 1.0, top_p 0.95.
DEFAULTS = [
    ({"temperature": 1.0, "top_p": 0.95}, "top_p"),
    ({}, "no_topk_topp"),
    ({"temperature": 0.0, "top_p": 0.95, "top_k": 20}, "no_topk_topp"),
    ({"temperature": 0.7, "top_k": 1}, "topk_candidates"),
    ({"temperature": 0.7, "top_k": 50, "top_p": 0.9}, "full"),
    ({"top_k": VOCAB}, "no_topk_topp"),
]


def _bind(runner, *names):
    for name in names:
        setattr(runner, name, functools.partial(getattr(TPUModelRunner, name), runner))


def _input_batch(defaults: dict, num_reqs: int):
    """The sampling fields InputBatch.add_request keeps for ``num_reqs``
    requests that all take ``defaults`` (vLLM's own SamplingParams applies
    the greedy rules)."""
    params = SamplingParams(**defaults)
    top_k = params.top_k if 0 < params.top_k < VOCAB else VOCAB
    return SimpleNamespace(
        no_top_k=not (0 < params.top_k < VOCAB),
        no_top_p=not (params.top_p < 1),
        top_k_cpu_tensor=torch.full((num_reqs,), top_k, dtype=torch.int32),
    )


def _runner(defaults: dict, num_reqs: int = 4, blocks: int = BLOCKS):
    runner = SimpleNamespace(
        speculative_config=SimpleNamespace(num_speculative_tokens=K),
        rejection_sampler=rs.RejectionSampler(
            SimpleNamespace(
                rejection_sample_method="synthetic",
                synthetic_acceptance_rates=[0.5] * K,
            ),
            torch.device("cpu"),
        ),
        vocab_size=VOCAB,
        _hidden_states_dtype=torch.float32,
        device="cpu",
        model_config=SimpleNamespace(
            get_diff_sampling_param=lambda: dict(defaults), seed=0
        ),
        input_batch=_input_batch(defaults, num_reqs),
        _topk_candidate_blocks=lambda: blocks,
        _synthetic_rng_counter=None,
        _spec_glue_logged=set(),
        # One rank: the synthetic verify's rows never split over TP ranks.
        _synthetic_row_rank=None,
        _synthetic_rows_split=lambda padded_num_reqs: False,
        drafter=None,
    )
    _bind(
        runner,
        "_warm_sampler_variant_names",
        "_warm_sampler_variants",
        "_note_sampler_variant",
        "_sampler_applies_topk_topp",
        "_sampler_applies_top_k",
        "_sampler_topk_candidates",
        "_get_synthetic_rng_counter",
        "_log_spec_glue_once",
        "_plan_synthetic_verify",
        "_sample_synthetic_verify",
        "_verify_draft_probs",
    )
    return runner


def _served_variant(runner, num_reqs: int) -> str:
    return sampler_variant_name(
        runner._sampler_topk_candidates(0, num_reqs, None),
        runner._sampler_applies_topk_topp(),
        runner._sampler_applies_top_k(),
    )


@pytest.mark.parametrize("defaults,expected", DEFAULTS)
def test_auto_warms_the_variant_default_requests_pick(monkeypatch, defaults, expected):
    monkeypatch.setenv(ENV, "auto")
    assert default_sampler_variant(defaults, VOCAB, BLOCKS) == expected
    runner = _runner(defaults)
    # The runner's own per-step choice on a batch of default requests.
    assert _served_variant(runner, 4) == expected
    assert runner._warm_sampler_variant_names() == (expected,)


def test_unset_warms_every_variant_in_the_old_order(monkeypatch):
    monkeypatch.delenv(ENV, raising=False)
    runner = _runner({"temperature": 1.0, "top_p": 0.95})
    assert runner._warm_sampler_variant_names() == SAMPLER_VARIANTS
    assert runner._warm_sampler_variants() == [
        {},
        {"apply_topk_topp": False},
        {"apply_top_k": False},
        {"topk_candidates": BLOCKS},
    ]
    no_blocks = _runner({}, blocks=0)
    assert no_blocks._warm_sampler_variants() == [
        {},
        {"apply_topk_topp": False},
        {"apply_top_k": False},
    ]


def test_explicit_list_and_unknown_name(monkeypatch):
    monkeypatch.setenv(ENV, "no_topk_topp, top_p")
    runner = _runner({})
    assert runner._warm_sampler_variants() == [
        {"apply_topk_topp": False},
        {"apply_top_k": False},
    ]
    monkeypatch.setenv(ENV, "top_p,bogus")
    with pytest.raises(ValueError, match="bogus"):
        _runner({})._warm_sampler_variant_names()


def _recording(fn, graphs):
    def record(gm, example_inputs):
        graphs.append(gm)
        return gm.forward

    return torch.compile(
        fn._torchdynamo_orig_callable, backend=record, fullgraph=True, dynamic=False
    )


def _warm_then_serve(monkeypatch, env, defaults, num_tokens=16, num_reqs=4):
    """Warm one (padded_logits_length, padded_num_reqs) pair the way
    _precompile_rejection_sampler does, then run serving's verify step on
    inputs built the way SpeculativeDecodingManager builds them. Returns the
    graphs each compiled, by function."""
    if env is None:
        monkeypatch.delenv(ENV, raising=False)
    else:
        monkeypatch.setenv(ENV, env)
    monkeypatch.setenv("TPU_SPEC_SYNTHETIC_INGRAPH_RNG", "1")
    monkeypatch.setattr(tpu_runner, "synchronize_tensors", lambda out: None)
    names = (
        "synthetic_verify_rows",
        "synthetic_verify_rows_rng",
        "synthetic_sample_and_assemble",
        "synthetic_sample_and_assemble_rng",
    )
    graphs = {name: [] for name in names}
    for name in names:
        monkeypatch.setattr(
            tpu_runner, name, _recording(getattr(rs, name), graphs[name])
        )
    runner = _runner(defaults, num_reqs)
    runner._precompile_synthetic_verify = functools.partial(
        TPUModelRunner._precompile_synthetic_verify, runner
    )
    torch._dynamo.reset()
    try:
        with torch._dynamo.config.patch(
            cache_size_limit=1024, accumulated_recompile_limit=1024
        ):
            runner._precompile_synthetic_verify(
                torch.zeros(num_tokens, dtype=torch.int32),
                torch.zeros(num_tokens, dtype=torch.int32),
                torch.zeros(num_tokens, dtype=torch.int64),
                torch.zeros(num_tokens, dtype=torch.int32),
                torch.zeros(num_reqs, dtype=torch.int32),
                torch.zeros(num_reqs, dtype=torch.int32),
                torch.zeros(num_tokens, dtype=torch.float32),
            )
            warmed = {name: len(g) for name, g in graphs.items()}
            # Serving: every metadata tensor is its own int32/int64 upload
            # (speculative_decoding_manager.get_spec_decode_metadata).
            md = SimpleNamespace(
                draft_token_ids=torch.randint(
                    0, VOCAB, (num_tokens,), dtype=torch.int32
                ),
                draft_lengths=torch.full((num_reqs,), K, dtype=torch.int32),
                segment_ids=torch.clamp(
                    torch.arange(num_tokens, dtype=torch.int64) // K, max=num_reqs
                ),
                group_indices=torch.arange(num_tokens, dtype=torch.int32) % K,
                target_logits_indices=torch.arange(num_tokens, dtype=torch.int32),
                bonus_logits_indices=torch.arange(num_reqs, dtype=torch.int32),
                final_logits_indices=torch.arange(num_tokens, dtype=torch.int32),
                synthetic_verify=None,
                synthetic_row_rank=None,
            )
            runner._padded_sampling_params = lambda s, e, n, dtype, device: (
                torch.ones((num_reqs, 1), dtype=torch.float32),
                torch.zeros((num_reqs, 1), dtype=torch.int32),
                torch.full((num_reqs, 1), 0.95, dtype=torch.float32),
            )
            for _ in range(2):
                runner._plan_synthetic_verify(md)
                logits = torch.randn(num_reqs, VOCAB)
                out = runner._sample_synthetic_verify(logits, md, 0, num_reqs, None)
                assert out.shape == (num_reqs, K + 1)
    finally:
        torch._dynamo.reset()
    served = {name: len(g) - warmed[name] for name, g in graphs.items()}
    return warmed, served


MINIMAX = {"temperature": 1.0, "top_p": 0.95}


def test_auto_serving_compiles_nothing_after_warmup(monkeypatch):
    warmed, served = _warm_then_serve(monkeypatch, "auto", MINIMAX)
    # One row selection (on serving's inputs) and the one sampler variant.
    assert warmed == {
        "synthetic_verify_rows": 0,
        "synthetic_verify_rows_rng": 1,
        "synthetic_sample_and_assemble": 0,
        "synthetic_sample_and_assemble_rng": 1,
    }
    assert served == dict.fromkeys(served, 0)


def test_unset_warms_five_programs_and_serving_recompiles_the_rows(monkeypatch):
    """The default sweep (control): both row selections and every sampler
    variant, and the warmed row selection does not serve (its aliased final
    indices fail Dynamo's guard), so serving compiles it again."""
    warmed, served = _warm_then_serve(monkeypatch, None, MINIMAX)
    assert warmed == {
        "synthetic_verify_rows": 1,
        "synthetic_verify_rows_rng": 1,
        "synthetic_sample_and_assemble": 0,
        "synthetic_sample_and_assemble_rng": 4,
    }
    assert served == {
        "synthetic_verify_rows": 0,
        "synthetic_verify_rows_rng": 1,
        "synthetic_sample_and_assemble": 0,
        "synthetic_sample_and_assemble_rng": 0,
    }


def test_wrong_guess_compiles_on_first_use_and_logs(monkeypatch):
    """Requests that override the defaults pick an unwarmed variant: serving
    compiles it once and logs it once."""
    warnings: list[str] = []
    monkeypatch.setattr(
        tpu_runner.logger, "warning", lambda msg, *args: warnings.append(msg % args)
    )
    warmed, served = _warm_then_serve(monkeypatch, "top_p", {})
    assert warmed["synthetic_sample_and_assemble_rng"] == 1
    assert served["synthetic_sample_and_assemble_rng"] == 1
    assert served["synthetic_verify_rows_rng"] == 0
    assert len(warnings) == 1 and "no_topk_topp, not warmed" in warnings[0]


def test_real_verify_keyed_warms_only_configured_variants(monkeypatch):
    """`_precompile_real_verify_keyed` honors `TPU_SPEC_PRECOMPILE_SAMPLER_VARIANTS`
    instead of compiling all 4 sampler variants per bucket."""
    monkeypatch.setattr(tpu_runner, "synchronize_tensors", lambda out: None)
    recorded: list[tuple[int, bool, bool]] = []

    def fake_keyed(
        draft_token_ids,
        target_logits,
        bonus_logits,
        draft_lengths,
        segment_ids,
        group_indices,
        num_spec_tokens,
        temps,
        top_k,
        top_p,
        counter,
        rates,
        synthetic_mode,
        topk_candidates,
        apply_topk_topp,
        apply_top_k,
        *row_split_args,
    ):
        recorded.append((topk_candidates, apply_topk_topp, apply_top_k))
        return torch.zeros((draft_lengths.shape[0], K + 1), dtype=torch.int32), counter

    monkeypatch.setattr(tpu_runner, "random_rejection_sample_keyed", fake_keyed)
    runner = _runner(MINIMAX)
    runner._keyed_row_split_args = lambda logits: ()
    runner._precompile_real_verify_keyed = functools.partial(
        TPUModelRunner._precompile_real_verify_keyed, runner
    )

    dummy_logits = torch.zeros((16, VOCAB))
    args = (
        dummy_logits,
        dummy_logits,
        torch.zeros(16, dtype=torch.int32),
        torch.zeros(16, dtype=torch.int64),
        torch.zeros(16, dtype=torch.int32),
        torch.zeros(4, dtype=torch.int32),
    )

    monkeypatch.setenv(ENV, "auto")
    runner._precompile_real_verify_keyed(*args)
    assert recorded == [(0, True, False)]

    recorded.clear()
    runner._warm_sampler_variant_names_cache = None
    monkeypatch.delenv(ENV, raising=False)
    runner._precompile_real_verify_keyed(*args)
    assert recorded == [
        (0, True, True),
        (0, False, True),
        (0, True, False),
        (BLOCKS, True, True),
    ]


@pytest.mark.parametrize("env_value", [None, "auto"])
@pytest.mark.parametrize("coarse_pad", [False, True])
def test_keyed_sweep_skips_shadowed_full_logits_only_when_env_set_and_covered(
    monkeypatch, env_value, coarse_pad
):
    """When `TPU_SPEC_PRECOMPILE_SAMPLER_VARIANTS` is set and row-scoped verify
    covers a bucket (and coarse-pad does not route pure-decode rows there),
    skip the shadowed full-logits keyed verify and its gather; uncovered and
    coarse-fit target buckets still warm full-logits keyed verify."""
    monkeypatch.setattr(tpu_runner, "synchronize_tensors", lambda out: None)
    monkeypatch.delenv("TPU_PARALLEL_PRECOMPILE", raising=False)
    monkeypatch.setenv("TPU_SAMPLER_KEYED_RNG", "1")
    if env_value is None:
        monkeypatch.delenv(ENV, raising=False)
    else:
        monkeypatch.setenv(ENV, env_value)

    gather_calls: list[tuple[int, int]] = []
    full_keyed_calls: list[tuple[int, int]] = []
    row_scoped_calls: list[tuple[int, int]] = []

    class _FakeSampler:
        synthetic_mode = False
        verify_row_split = None

        def __call__(self, *, draft_token_ids, num_draft_tokens, **kwargs):
            return draft_token_ids

    runner = SimpleNamespace(
        _is_async_drafter=True,
        _is_dspark_pd_producer=False,
        _spec_verify_coarse_pad=coarse_pad,
        speculative_config=SimpleNamespace(num_speculative_tokens=K),
        rejection_sampler=_FakeSampler(),
        drafter=None,
        num_tokens_paddings=[16, 24, 32],
        num_reqs_paddings=[4, 8],
        max_num_reqs=8,
        vocab_size=VOCAB,
        _hidden_states_dtype=torch.float32,
        device="cpu",
        vllm_config=SimpleNamespace(additional_config={}),
        model_config=SimpleNamespace(get_diff_sampling_param=lambda: dict(MINIMAX)),
        spec_bonus_and_target_logits=lambda x, b, t: (b, x),
        spec_gather_bonus_and_target_logits=lambda x, b, t: (
            gather_calls.append((x.shape[0], b.shape[0])) or (b, x)
        ),
        _precompile_timed=lambda name: contextlib.nullcontext(),
        _greedy_head_owner=None,
        _topk_candidate_blocks=lambda: BLOCKS,
        _precompile_synthetic_verify_heads=lambda pairs: None,
    )
    _bind(
        runner,
        "_spec_verify_bucket_reachable",
        "_verify_rows_fits",
        "_warm_sampler_variant_names",
        "_warm_sampler_variants",
    )

    def fake_keyed(
        dummy_logits,
        target_logits,
        draft_token_ids,
        segment_ids,
        group_indices,
        draft_lengths,
    ):
        full_keyed_calls.append((draft_token_ids.shape[0], draft_lengths.shape[0]))

    def fake_row_scoped(
        dummy_logits,
        draft_token_ids,
        target_logits_indices,
        segment_ids,
        group_indices,
        draft_lengths,
        bonus_logits_indices,
    ) -> bool:
        pair = (draft_token_ids.shape[0], draft_lengths.shape[0])
        row_scoped_calls.append(pair)
        # Simulate TP=8: only num_reqs divisible by 8 is covered.
        return pair[1] % 8 == 0

    runner._precompile_real_verify_keyed = fake_keyed
    runner._precompile_verify_row_scoped = fake_row_scoped

    TPUModelRunner._precompile_rejection_sampler(runner)  # type: ignore[arg-type]

    if coarse_pad:
        # Coarse ladder is [8, 16, 32]: fine 16->8 and 24->32 are coarse fits,
        # so 8 and 32 are coarse-fit targets (stay warm even when row-scoped
        # covers them), while (16, 8) is NOT a coarse-fit target and is skipped.
        expected_pairs = [(8, 4), (8, 8), (16, 4), (16, 8), (32, 8)]
        assert row_scoped_calls == expected_pairs
        if env_value == "auto":
            assert full_keyed_calls == [(8, 4), (8, 8), (16, 4), (32, 8)]
            assert gather_calls == [(8, 4), (8, 8), (16, 4), (32, 8)]
        else:
            assert full_keyed_calls == expected_pairs
            assert gather_calls == expected_pairs
    else:
        expected_pairs = [(16, 4), (16, 8), (24, 8), (32, 8)]
        assert row_scoped_calls == expected_pairs
        if env_value == "auto":
            assert full_keyed_calls == [(16, 4)]
            assert gather_calls == [(16, 4)]
        else:
            assert full_keyed_calls == expected_pairs
            assert gather_calls == expected_pairs


def test_precompile_verify_row_scoped_returns_coverage_bool(monkeypatch):
    """Real `_precompile_verify_row_scoped` returns True only when armed and
    the bucket divides cleanly over the TP row split."""
    monkeypatch.setattr(tpu_runner, "synchronize_tensors", lambda out: None)
    keyed_calls: list[tuple[int, int]] = []
    head_calls: list[int] = []

    runner = _runner(MINIMAX)
    runner._verify_row_scoped_armed = lambda: False
    runner._precompile_verify_row_scoped = functools.partial(
        TPUModelRunner._precompile_verify_row_scoped, runner
    )

    def fake_keyed(
        dummy_logits,
        target_logits,
        draft_token_ids,
        segment_ids,
        group_indices,
        draft_lengths,
        bonus_logits=None,
        row_split=None,
    ):
        assert bonus_logits is not None and row_split is not None
        keyed_calls.append((draft_token_ids.shape[0], draft_lengths.shape[0]))

    runner._precompile_real_verify_keyed = fake_keyed
    runner._dummy_final_hidden = lambda n: (torch.zeros((n, 8)), None)

    def fake_verify_head(h, li, ti, bi, rs):
        head_calls.append(h.shape[0])
        return torch.zeros((2, VOCAB)), torch.zeros((1, VOCAB))

    runner.compute_verify_logit_rows = fake_verify_head
    runner.rejection_sampler.row_split_for = lambda n, vocab, has_draft_probs: (
        (torch.tensor([0], dtype=torch.int32), 8) if n % 8 == 0 else ()
    )

    def call_pair(num_tokens: int, num_reqs: int) -> bool:
        return runner._precompile_verify_row_scoped(
            torch.zeros((num_tokens, VOCAB)),
            torch.zeros(num_tokens, dtype=torch.int32),
            torch.zeros(num_tokens, dtype=torch.int32),
            torch.zeros(num_tokens, dtype=torch.int64),
            torch.zeros(num_tokens, dtype=torch.int32),
            torch.zeros(num_reqs, dtype=torch.int32),
            torch.zeros(num_reqs, dtype=torch.int32),
        )

    assert call_pair(16, 8) is False
    runner._verify_row_scoped_armed = lambda: True
    assert call_pair(16, 4) is False
    assert call_pair(12, 8) is False
    assert call_pair(16, 8) is True
    assert head_calls == [16]
    assert keyed_calls == [(16, 8)]


@pytest.mark.parametrize("env_value", [None, "auto"])
def test_unkeyed_verify_precompile_and_serving_note_sampler_variants(
    monkeypatch, env_value
):
    """Unkeyed `do_sampling=True` warmup honors `TPU_SPEC_PRECOMPILE_SAMPLER_VARIANTS`,
    and `_sample_spec_verify_chunk` logs unwarmed/warmed serving variants."""
    monkeypatch.setattr(tpu_runner, "synchronize_tensors", lambda out: None)
    monkeypatch.delenv("TPU_PARALLEL_PRECOMPILE", raising=False)
    monkeypatch.setenv("TPU_SAMPLER_KEYED_RNG", "0")
    if env_value is None:
        monkeypatch.delenv(ENV, raising=False)
    else:
        monkeypatch.setenv(ENV, env_value)

    recorded_variants: list[tuple[int, bool, bool]] = []

    class _FakeSampler:
        synthetic_mode = False
        verify_row_split = None

        def __call__(self, *, draft_token_ids, do_sampling=False, **kwargs):
            if do_sampling:
                recorded_variants.append(
                    (
                        kwargs.get("topk_candidates", 0),
                        kwargs.get("apply_topk_topp", True),
                        kwargs.get("apply_top_k", True),
                    )
                )
            return draft_token_ids

    runner = SimpleNamespace(
        _is_async_drafter=True,
        speculative_config=SimpleNamespace(num_speculative_tokens=K),
        rejection_sampler=_FakeSampler(),
        drafter=None,
        num_tokens_paddings=[16],
        num_reqs_paddings=[4],
        max_num_reqs=4,
        vocab_size=VOCAB,
        _hidden_states_dtype=torch.float32,
        device="cpu",
        model_config=SimpleNamespace(get_diff_sampling_param=lambda: dict(MINIMAX)),
        spec_bonus_and_target_logits=lambda x, b, t: (b, x),
        spec_gather_bonus_and_target_logits=lambda x, b, t: (b, x),
        _precompile_timed=lambda name: contextlib.nullcontext(),
        _greedy_head_owner=None,
        _topk_candidate_blocks=lambda: BLOCKS,
        _precompile_synthetic_verify_heads=lambda pairs: None,
    )
    _bind(
        runner,
        "_spec_verify_bucket_reachable",
        "_warm_sampler_variant_names",
        "_warm_sampler_variants",
        "_note_sampler_variant",
        "_keyed_real_verify",
        "_verify_draft_probs",
    )

    TPUModelRunner._precompile_rejection_sampler(runner)  # type: ignore[arg-type]
    if env_value == "auto":
        assert recorded_variants == [(0, True, False)]
    else:
        assert recorded_variants == [
            (0, True, True),
            (0, False, True),
            (0, True, False),
            (BLOCKS, True, True),
        ]

    if env_value == "auto":
        infos: list[str] = []
        warnings: list[str] = []
        monkeypatch.setattr(
            tpu_runner.logger, "info", lambda msg, *args: infos.append(msg % args)
        )
        monkeypatch.setattr(
            tpu_runner.logger,
            "warning",
            lambda msg, *args: warnings.append(msg % args),
        )
        runner._build_padded_sampling_params = lambda s, e, bl: (
            torch.ones((4, 1)),
            torch.zeros((4, 1), dtype=torch.int32),
            torch.ones((4, 1)),
        )
        runner._sampler_topk_candidates = lambda s, e, g: 0
        runner._sampler_applies_topk_topp = lambda: True
        runner._sampler_applies_top_k = lambda: False
        runner.sample_from_logits_func = lambda *a, **kw: torch.zeros(
            (4, 1), dtype=torch.int32
        )
        md = SimpleNamespace(
            draft_token_ids=torch.zeros(16, dtype=torch.int32),
            draft_lengths=torch.full((4,), K, dtype=torch.int32),
            draft_lengths_cpu=torch.full((4,), K, dtype=torch.int32),
            bonus_logits_indices=torch.zeros(4, dtype=torch.int32),
            target_logits_indices=torch.zeros(16, dtype=torch.int32),
            segment_ids=torch.zeros(16, dtype=torch.int64),
            group_indices=torch.zeros(16, dtype=torch.int32),
            synthetic_output=None,
            synthetic_verify=None,
            row_scoped_bonus_logits=None,
        )
        sched = SimpleNamespace(scheduled_spec_decode_tokens={})
        TPUModelRunner._sample_spec_verify_chunk(
            runner,  # type: ignore[arg-type]
            torch.zeros((16, VOCAB)),
            md,
            None,
            sched,
            0,
            4,
            False,
            None,
        )
        assert any("top_p (warmed)" in msg for msg in infos)
        assert warnings == []


def test_sample_real_verify_keyed_notes_variant(monkeypatch):
    """`_sample_real_verify_keyed` logs warmed vs unwarmed sampler variants."""
    monkeypatch.setenv(ENV, "top_p")
    infos: list[str] = []
    warnings: list[str] = []
    monkeypatch.setattr(
        tpu_runner.logger, "info", lambda msg, *args: infos.append(msg % args)
    )
    monkeypatch.setattr(
        tpu_runner.logger, "warning", lambda msg, *args: warnings.append(msg % args)
    )
    monkeypatch.setattr(
        tpu_runner,
        "random_rejection_sample_keyed",
        lambda *args: (torch.zeros((4, K + 1), dtype=torch.int32), args[10]),
    )

    runner = _runner({})
    runner._keyed_row_split_args = lambda logits: ()
    runner._padded_sampling_params = lambda s, e, n, dtype, device: (
        torch.ones((n, 1), dtype=torch.float32),
        torch.zeros((n, 1), dtype=torch.int32),
        torch.ones((n, 1), dtype=torch.float32),
    )
    runner._sample_real_verify_keyed = functools.partial(
        TPUModelRunner._sample_real_verify_keyed, runner
    )
    md = SimpleNamespace(
        draft_token_ids=torch.zeros(16, dtype=torch.int32),
        draft_lengths=torch.full((4,), K, dtype=torch.int32),
        segment_ids=torch.zeros(16, dtype=torch.int64),
        group_indices=torch.zeros(16, dtype=torch.int32),
    )
    # 1. Unwarmed variant (`no_topk_topp`) logs a warning.
    runner._sample_real_verify_keyed(
        torch.zeros((4, VOCAB)), torch.zeros((16, VOCAB)), md, None, 0, 4
    )
    assert len(warnings) == 1 and "no_topk_topp, not warmed" in warnings[0]
    assert not any("warmed)" in msg for msg in infos)

    # 2. Warmed variant (`top_p`) logs `(warmed)` without a new warning.
    runner.input_batch = _input_batch(MINIMAX, 4)
    runner._sample_real_verify_keyed(
        torch.zeros((4, VOCAB)), torch.zeros((16, VOCAB)), md, None, 0, 4
    )
    assert any("top_p (warmed)" in msg for msg in infos)
    assert len(warnings) == 1
