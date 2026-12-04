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
"""TPU_SPEC_PRECOMPILE_REAL_VERIFY_VARIANTS: the rejection-sampler warm-up
compiles fewer programs under TPU_SAMPLER_KEYED_RNG +
TPU_SAMPLER_KEYED_ROW_SPLIT + TPU_SPEC_VERIFY_ROW_SPLIT_HEAD, still holds
every program serving's verify steps call, and serving's tokens do not
change.

Every sampler program is `torch.compile(dynamic=False)`: one executable per
(input shapes and dtypes, Python constants). The test records that key for
each call the real warm-up sweep makes, so a distinct key is a distinct
executable, then replays serving's verify calls through the real serving
methods and checks each lands on a warmed key."""

import functools
from types import SimpleNamespace

import pytest
import torch

from vllm_torchtpu.layers.adapter.sample import rejection_sampler as rs
from vllm_torchtpu.runner import tpu_runner
from vllm_torchtpu.runner.tpu_runner import TPUModelRunner, _SplitVerifyLogits

K = 7
TP = 8
VOCAB = 256
# The c64 / c48 finals' buckets (TPU_TOKEN_BUCKET_EXTRA=48,96,288,...,6144 on
# the default ladder, max_num_seqs 64): 28 reachable verify pairs at K=7.
TOKEN_PADDINGS = [16, 32, 48, 64, 96, 128, 256, 288, 320, 352, 384, 448, 480,
                  512, 1024, 2048, 4096, 6144, 8192]
REQ_PADDINGS = [8, 16, 32, 64]
# MiniMax-M3.1-Flash's generation config: the "top_p" sampler variant.
DEFAULTS = {"temperature": 1.0, "top_p": 0.95}

# The c64 and c48 finals' sampler env (identical sampler flags).
FINAL_ENV = {
    "TPU_SPEC_PRECOMPILE_SAMPLER_VARIANTS": "auto",
    "TPU_SPEC_WARMUP_FULL_GRID": "1",
    "TPU_SPEC_SYNTHETIC_ONE_ROW_VERIFY": "0",
    "TPU_SPEC_SYNTHETIC_ROW_SPLIT": "0",
    "TPU_SPEC_SYNTHETIC_FULL_VERIFY_SAMPLER": "1",
    "TPU_SPEC_SYNTHETIC_INGRAPH_RNG": "1",
    "TPU_SPEC_VERIFY_ROW_SPLIT": "1",
    "TPU_SPEC_VERIFY_ROW_SPLIT_MIN_ROWS": "32",
    "TPU_SPEC_VERIFY_ROW_SPLIT_HEAD": "1",
    "TPU_SAMPLER_KEYED_RNG": "1",
    "TPU_SAMPLER_KEYED_ROW_SPLIT": "1",
    "TPU_SAMPLER_TOP_P_KERNEL": "1",
    "TPU_SPEC_VERIFY_ROW_SPLIT_BONUS": "0",
}
FLAG = "TPU_SPEC_PRECOMPILE_REAL_VERIFY_VARIANTS"
# c64 v4c: the bonus rows ride the split head's all-to-all too.
BONUS_ENV = {**FINAL_ENV, "TPU_SPEC_VERIFY_ROW_SPLIT_BONUS": "1"}


def _key(name, args, kwargs):
    """What a dynamic=False graph is keyed on: each tensor's shape and dtype,
    every other argument's value."""

    def one(x):
        if isinstance(x, torch.Tensor):
            return ("T", tuple(x.shape), str(x.dtype))
        if isinstance(x, (tuple, list)):
            return tuple(one(y) for y in x)
        return x

    return (name, one(args), tuple(sorted((k, one(v)) for k, v in kwargs.items())))


class _Recorder:
    """Stands in for the compiled programs: records each call's key and runs
    the eager implementation (``run``) or returns a zero output."""

    def __init__(self):
        self.keys: list[tuple] = []

    def wrap(self, name, fn):
        def call(*args, **kwargs):
            self.keys.append(_key(name, args, kwargs))
            return fn(*args, **kwargs)

        return call


def _sampler_out(draft_token_ids, target_logits, num_draft_tokens, *a, **k):
    return torch.zeros((num_draft_tokens.shape[0], K + 1), dtype=torch.int64)


def _input_batch(num_reqs, top_p=0.95, top_k=VOCAB):
    return SimpleNamespace(
        no_top_k=not (0 < top_k < VOCAB),
        no_top_p=not (top_p < 1),
        temperature_cpu_tensor=torch.ones(num_reqs, dtype=torch.float32),
        top_k_cpu_tensor=torch.full((num_reqs,), top_k, dtype=torch.int32),
        top_p_cpu_tensor=torch.full((num_reqs,), top_p, dtype=torch.float32),
    )


def _runner(rec: _Recorder, run_keyed=None):
    runner = SimpleNamespace(
        _is_async_drafter=True,
        speculative_config=SimpleNamespace(num_speculative_tokens=K),
        rejection_sampler=rs.RejectionSampler(
            SimpleNamespace(
                rejection_sample_method="synthetic",
                synthetic_acceptance_rates=[0.6] * K,
            ),
            torch.device("cpu"),
        ),
        num_tokens_paddings=TOKEN_PADDINGS,
        num_reqs_paddings=REQ_PADDINGS,
        max_num_reqs=REQ_PADDINGS[-1],
        vocab_size=VOCAB,
        _hidden_states_dtype=torch.bfloat16,
        device="cpu",
        model_config=SimpleNamespace(
            get_diff_sampling_param=lambda: dict(DEFAULTS),
            get_hidden_size=lambda: 16,
            seed=0,
        ),
        input_batch=_input_batch(REQ_PADDINGS[-1]),
        _precompile_timed=lambda name: __import__("contextlib").nullcontext(),
        _greedy_head_owner=None,
        _topk_candidate_blocks=lambda: 0,
        _synthetic_rng_counter=None,
        _spec_glue_logged=set(),
        _sampling_params_reuse=None,
    )
    runner.rejection_sampler.verify_row_split = (
        torch.tensor([3], dtype=torch.int32),
        TP,
    )
    for name in (
        "_spec_verify_bucket_reachable",
        "_verify_rows_split",
        "_verify_bonus_split",
        "_precompile_split_verify",
        "_precompile_real_verify_keyed",
        "_precompile_synthetic_verify_heads",
        "_keyed_row_split_args",
        "_compiled_call",
        "_keyed_real_verify",
        "_real_verify_variants",
        "_note_real_verify_variant",
        "_note_sampler_variant",
        "_warm_sampler_variant_names",
        "_warm_sampler_variants",
        "_sampler_applies_topk_topp",
        "_sampler_applies_top_k",
        "_sampler_topk_candidates",
        "_get_synthetic_rng_counter",
        "_log_spec_glue_once",
        "_build_padded_sampling_params",
        "_padded_sampling_params",
        "_sample_split_verify",
        "_sample_real_verify_keyed",
    ):
        setattr(runner, name, functools.partial(getattr(TPUModelRunner, name), runner))

    def gather_prelude(name):
        def fn(logits, bonus_idx, target_idx):
            return (
                torch.zeros((bonus_idx.shape[0], VOCAB), dtype=logits.dtype),
                torch.zeros((target_idx.shape[0], VOCAB), dtype=logits.dtype),
            )

        return rec.wrap(name, fn)

    runner.spec_bonus_and_target_logits = gather_prelude("spec_bonus_and_target_logits")
    runner.spec_gather_bonus_and_target_logits = gather_prelude(
        "spec_gather_bonus_and_target_logits"
    )

    def split_head(hidden, final_idx, bonus_idx, target_idx, split_bonus=False):
        # TPU_SPEC_VERIFY_ROW_SPLIT_BONUS: this rank's block of the bonus rows.
        bonus_rows = bonus_idx.shape[0] // TP if split_bonus else bonus_idx.shape[0]
        return (
            torch.zeros((bonus_rows, VOCAB), dtype=hidden.dtype),
            torch.zeros((target_idx.shape[0] // TP, VOCAB), dtype=hidden.dtype),
        )

    runner.compute_verify_logits_split = rec.wrap(
        "compute_verify_logits_split", split_head
    )
    return runner


def _patch_programs(monkeypatch, rec: _Recorder, run_keyed=None):
    monkeypatch.setattr(tpu_runner, "synchronize_tensors", lambda out: None)
    monkeypatch.setattr(
        rs,
        "_greedy_rejection_sample_with_segment",
        rec.wrap("greedy_rejection_sample", _sampler_out),
    )
    monkeypatch.setattr(
        rs,
        "_random_rejection_sample_with_segment",
        rec.wrap("random_rejection_sample", _sampler_out),
    )

    def keyed_zero(draft, target, bonus, lengths, *a, **k):
        return _sampler_out(draft, target, lengths), torch.zeros((), dtype=torch.int32)

    monkeypatch.setattr(
        tpu_runner,
        "random_rejection_sample_keyed",
        rec.wrap("random_rejection_sample_keyed", run_keyed or keyed_zero),
    )


def _set_env(monkeypatch, env: dict, flag: bool | None):
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    if flag is None:
        monkeypatch.delenv(FLAG, raising=False)
    else:
        monkeypatch.setenv(FLAG, "1" if flag else "0")


def _warm(monkeypatch, env, flag, run_keyed=None):
    rec = _Recorder()
    _patch_programs(monkeypatch, rec, run_keyed)
    _set_env(monkeypatch, env, flag)
    runner = _runner(rec)
    TPUModelRunner._precompile_rejection_sampler(runner)  # type: ignore[arg-type]
    return runner, rec


def _counts(keys):
    by: dict[str, set] = {}
    for key in keys:
        by.setdefault(key[0], set()).add(key)
    return {name: len(v) for name, v in sorted(by.items())}


def _without(env, *names):
    return {k: ("0" if k in names else v) for k, v in env.items()}


# Distinct executables of the rejection_sampler warm-up per program, c64/c48
# final env, 28 verify pairs (26 of them split: rows % 8 == 0, rows >= 32).
BEFORE = {
    "compute_verify_logits_split": 26,  # eager in serving; one call per pair
    "greedy_rejection_sample": 28,
    "random_rejection_sample": 28 * 3,
    "random_rejection_sample_keyed": 28 * 3 + 26 * 3,
    "spec_bonus_and_target_logits": 28,
    "spec_gather_bonus_and_target_logits": 28,
}
AFTER = {
    "compute_verify_logits_split": 26,
    "greedy_rejection_sample": 28,
    "random_rejection_sample_keyed": 28 + 26,
    "spec_bonus_and_target_logits": 28,
    "spec_gather_bonus_and_target_logits": 28,
}


@pytest.mark.parametrize("flag", [None, False])
def test_flag_off_warms_what_it_did(monkeypatch, flag):
    _, rec = _warm(monkeypatch, FINAL_ENV, flag)
    assert _counts(rec.keys) == BEFORE
    assert sum(BEFORE.values()) == 356


def test_flag_on_warms_one_variant_and_no_unkeyed_sampler(monkeypatch):
    _, rec = _warm(monkeypatch, FINAL_ENV, True)
    assert _counts(rec.keys) == AFTER
    assert sum(AFTER.values()) == 164


def test_variant_multiplier_by_flag_set(monkeypatch):
    """Root cause table: what each of KEYED_RNG and ROW_SPLIT_HEAD adds per
    verify pair before the fix (all four sampler variants of each
    vocab-wide program), and after."""
    totals = {}
    for label, env in (
        ("final", FINAL_ENV),
        ("no_keyed", _without(FINAL_ENV, "TPU_SAMPLER_KEYED_RNG",
                              "TPU_SAMPLER_KEYED_ROW_SPLIT")),
        ("no_head", _without(FINAL_ENV, "TPU_SPEC_VERIFY_ROW_SPLIT_HEAD")),
    ):
        for flag in (False, True):
            _, rec = _warm(monkeypatch, env, flag)
            totals[label, flag] = sum(_counts(rec.keys).values())
    assert totals == {
        ("final", False): 356,
        ("final", True): 164,
        # Unkeyed: 3 gathered + 3 block variants per split pair.
        ("no_keyed", False): 28 * 6 + 26 * 3 + 26,
        # c32 tree: its unkeyed precompile warms the gathered and the block
        # rejection-sampler variants of every split pair (106 vs 54 at c48);
        # not a served c32 configuration (the split head arm runs keyed).
        ("no_keyed", True): 28 * 4 + 26 + 26 + 52,
        # No split head: keyed on the gathered logits only.
        ("no_head", False): 28 * 9,
        ("no_head", True): 28 * 4,
    }


def _md(num_tokens, num_reqs):
    return SimpleNamespace(
        draft_token_ids=torch.zeros(num_tokens, dtype=torch.int32),
        draft_lengths=torch.zeros(num_reqs, dtype=torch.int32),
        segment_ids=torch.zeros(num_tokens, dtype=torch.int64),
        group_indices=torch.zeros(num_tokens, dtype=torch.int32),
        target_logits_indices=torch.zeros(num_tokens, dtype=torch.int32),
        bonus_logits_indices=torch.zeros(num_reqs, dtype=torch.int32),
    )


def _pairs(runner):
    pairs = []
    for t in TOKEN_PADDINGS:
        for r in REQ_PADDINGS:
            if t <= 512 and runner._spec_verify_bucket_reachable(t, r):
                pairs.append((t, r))
    return pairs


def _serve_keys(runner, rec, pairs, batch_kwargs):
    """Serving's non-greedy verify calls at every pair, through the real
    serving methods: the split head's block when the step takes it
    (`_sample_split_verify`), and the gathered logits otherwise (grammar,
    logprobs, min_tokens steps, unsplit buckets)."""
    served = []
    for num_tokens, num_reqs in pairs:
        n = num_reqs  # any active count in the bucket pads alike
        runner.input_batch = _input_batch(n, **batch_kwargs)
        md = _md(num_tokens, num_reqs)
        bonus = torch.zeros((num_reqs, VOCAB), dtype=torch.bfloat16)
        start = len(rec.keys)
        if runner._verify_rows_split(num_tokens):
            block = torch.zeros((num_tokens // TP, VOCAB), dtype=torch.bfloat16)
            head_bonus = (
                bonus[: num_reqs // TP]
                if runner._verify_bonus_split(num_reqs)
                else bonus
            )
            runner._sample_split_verify(
                _SplitVerifyLogits(head_bonus, block), md, 0, n, None
            )
        gathered = torch.zeros((num_tokens, VOCAB), dtype=torch.bfloat16)
        runner._sample_real_verify_keyed(bonus, gathered, md, None, 0, n)
        served += rec.keys[start:]
    return served


@pytest.mark.parametrize("env", [FINAL_ENV, BONUS_ENV], ids=["final", "bonus"])
@pytest.mark.parametrize("flag", [False, True])
def test_every_served_verify_program_is_warmed(monkeypatch, flag, env):
    """No first-use compile: each served key (default-param requests, the
    AgentX workload's "top_p" variant) is one the warm-up compiled, with
    and without TPU_SPEC_VERIFY_ROW_SPLIT_BONUS."""
    runner, rec = _warm(monkeypatch, env, flag)
    warmed = set(rec.keys)
    pairs = _pairs(runner)
    assert len(pairs) == 28
    served = _serve_keys(runner, rec, pairs, {})
    assert len(served) == 28 + 26
    assert {k[0] for k in served} == {"random_rejection_sample_keyed"}
    assert set(served) <= warmed
    # Path proof: with BONUS the split steps hand the keyed program one
    # rank's bonus block ([reqs / TP, vocab], the third argument).
    bonus_rows = {k[1][2][1][0] for k in served if k[1][1][1][0] < k[1][0][1][0]}
    split_reqs = {r for t, r in pairs if runner._verify_rows_split(t)}
    if env is BONUS_ENV:
        assert bonus_rows == {r // TP for r in split_reqs}
    else:
        assert bonus_rows == split_reqs


def test_poison_a_variant_warm_up_skipped_is_caught(monkeypatch):
    """Positive control: with the flag on, a batch whose requests set top-k
    picks the "full" variant, which was not warmed; the check sees it."""
    runner, rec = _warm(monkeypatch, FINAL_ENV, True)
    warmed = set(rec.keys)
    served = _serve_keys(runner, rec, _pairs(runner), {"top_k": 20})
    assert not set(served) <= warmed
    # With the flag off every variant was warmed, so the same batch is too.
    runner, rec = _warm(monkeypatch, FINAL_ENV, False)
    served = _serve_keys(runner, rec, _pairs(runner), {"top_k": 20})
    assert set(served) <= set(rec.keys)


def _run_keyed_impl(*args, **kwargs):
    return rs._random_rejection_sample_keyed_impl(*args, **kwargs)


def _serve_tokens(monkeypatch, flag, batch_kwargs, poison=False):
    """Warm, then serve one verify step (8 reqs x K drafts) through the
    real keyed program (eager), on random logits. ``poison`` serves with
    the top-p step dropped (the "no_topk_topp" variant's program)."""
    gen = torch.Generator().manual_seed(1)
    runner, rec = _warm(monkeypatch, FINAL_ENV, flag)
    _patch_programs(monkeypatch, rec, run_keyed=_run_keyed_impl)
    runner.input_batch = _input_batch(8, **batch_kwargs)
    if poison:
        runner._sampler_applies_topk_topp = lambda: False
    num_reqs = 8
    num_tokens = num_reqs * K
    md = _md(num_tokens, num_reqs)
    md.draft_lengths.fill_(K)
    md.segment_ids.copy_(torch.arange(num_tokens) // K)
    md.group_indices.copy_((torch.arange(num_tokens) % K).to(torch.int32))
    md.draft_token_ids.copy_(
        torch.randint(0, VOCAB, (num_tokens,), generator=gen).to(torch.int32)
    )
    bonus = torch.randn((num_reqs, VOCAB), generator=gen).to(torch.bfloat16)
    target = torch.randn((num_tokens, VOCAB), generator=gen).to(torch.bfloat16)
    # One rank (rank 0 of 1): the row split is a no-op on a single process.
    runner.rejection_sampler.verify_row_split = None
    monkeypatch.setenv("TPU_SAMPLER_KEYED_ROW_SPLIT", "0")
    out = runner._sample_real_verify_keyed(bonus, target, md, None, 0, num_reqs)
    return out


def test_served_tokens_bitwise_identical_with_flag(monkeypatch):
    """The flag changes only what warm-up compiles: the served program and
    its tokens are bit-identical with it off and on. Poison: serving the
    step on another variant's program changes the tokens, so the comparison
    can see a wrong program."""
    off = _serve_tokens(monkeypatch, False, {"top_p": 0.5})
    on = _serve_tokens(monkeypatch, True, {"top_p": 0.5})
    assert torch.equal(off, on)
    poisoned = _serve_tokens(monkeypatch, True, {"top_p": 0.5}, poison=True)
    assert not torch.equal(off, poisoned)
