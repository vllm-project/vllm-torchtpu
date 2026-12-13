# SPDX-License-Identifier: Apache-2.0
"""TPU_SPEC_WARMUP_FULL_GRID: the spec-decode warmup grid keyed on the
drafter's real draft-forward bucket.

The served MiniMax-M3.1 c48 run (DSpark, K=7, block 7, max_num_seqs 48)
compiled ``_tpu_build_dflash_inputs_*`` (program
``tt_jit_dflash_L1312C0__layout_draft_block_clamp``) mid-serving: the input
builders are keyed on (request pad, token bucket, draft bucket), the draft
bucket uses the fine TPU_DRAFT_BUCKET_STEP buckets (160 / 192 / 224 rows), but
the grid keyed it on the target's token bucket (256 for 20..36 requests), so
no request count in 23..32 was warmed and the 32-pad x {192, 224} builders
compiled at the first mixed step that reached them.
"""

import bisect
import contextlib
import types
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from vllm_torchtpu import envs
from vllm_torchtpu.runner import tpu_runner
from vllm_torchtpu.runner.tpu_runner import TPUModelRunner
from vllm_torchtpu.spec_decode.dflash import DFlashProposer

# S5 c48 (j-1b2acdb7): compile_sizes after TPU_TOKEN_BUCKET_DROP=1024:2048.
C48_PADS = [16, 32, 48, 64, 96, 128, 256, 288, 320, 352, 384, 448, 480, 512]
C48_PADS += [3072, 4096, 5120, 6144, 7168, 7680, 8192]
# The grid the c48 server logged ("spec-decode warmup: bucket grid of 27").
C48_LOGGED_GRID = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 13, 14, 16, 17, 18, 19]
C48_LOGGED_GRID += [32, 33, 36, 37, 40, 41, 42, 44, 45, 46]


def _drafter(runner, block: int, lockstep: bool = False):
    """A DFlash drafter with the real draft-bucket methods."""
    d = SimpleNamespace(runner=runner, block_size=block)
    for name in (
        "_max_chunk_reqs",
        "_draft_token_paddings",
        "_fine_draft_buckets",
        "_get_padded_len",
    ):
        setattr(d, name, types.MethodType(getattr(DFlashProposer, name), d))
    d._dp_lockstep_sharded = lambda: lockstep
    return d


def _runner(K=7, block=7, max_seqs=48, budget=8192, pads=C48_PADS, lockstep=False):
    runner = SimpleNamespace(
        speculative_config=SimpleNamespace(num_speculative_tokens=K),
        scheduler_config=SimpleNamespace(max_num_seqs=max_seqs),
        max_num_reqs=max(max_seqs, tpu_runner.MIN_NUM_SEQS),
        max_num_tokens=budget,
        num_tokens_paddings=list(pads),
        num_reqs_max_model_len=max_seqs,
        num_reqs_most_model_len=None,
        max_model_len=1048576,
    )
    runner.drafter = _drafter(runner, block, lockstep)
    return runner


def _builder_keys_warmed(runner, grid) -> set[tuple]:
    """(request pad, token bucket, draft bucket) of every draft input build
    the bucketed warmup runs (`_warmup_one_spec_request` at nr=1 and
    `_warmup_spec_batch(short, mixed, sweep_token_buckets)` per grid count)."""
    K = runner.speculative_config.num_speculative_tokens
    pads = runner.num_tokens_paddings
    budget = runner.max_num_tokens
    max_seqs = runner.scheduler_config.max_num_seqs
    max_reqs = runner.max_num_reqs
    d = runner.drafter

    def tok(n):
        return pads[bisect.bisect_left(pads, n)]

    def key(n, T):
        return (
            tpu_runner._get_padded_num_reqs_with_upper_limit(n, max_reqs),
            T,
            d._get_padded_len(n * d.block_size),
        )

    P = pads[0]
    keys = {key(1, T) for T in pads}
    for R in grid:
        keys.add(key(R, tok(P * R)))  # the batch's prefill
        keys.add(key(R, tok(R * (1 + K))))  # decode steps
        if max_seqs >= R + 1:
            for T in pads:  # one prefill chunk per token bucket
                if R * (1 + K) < T < budget and T - R * (1 + K) >= P:
                    keys.add(key(R + 1, T))
            if budget - R * (1 + K) >= P:
                keys.add(key(R + 1, budget))
                if max_seqs >= R + 2 and budget - R * (1 + K) >= 2 * P:
                    keys.add(key(R + 2, budget))
    return keys


@pytest.fixture
def full_grid(monkeypatch):
    def set_flag(on: bool):
        monkeypatch.setattr(envs, "TPU_SPEC_WARMUP_FULL_GRID", on, raising=False)

    return set_flag


def test_flag_off_keeps_the_served_grid(full_grid):
    full_grid(False)
    runner = _runner()
    assert TPUModelRunner._spec_warmup_bucket_grid(runner, mixed=True) == (
        C48_LOGGED_GRID
    )


def test_flag_on_adds_the_fine_draft_bucket_counts(full_grid):
    full_grid(True)
    runner = _runner()
    grid = TPUModelRunner._spec_warmup_bucket_grid(runner, mixed=True)
    assert grid == sorted(C48_LOGGED_GRID + [22, 23, 27, 28])


@pytest.mark.parametrize("T", [3072, 4096, 5120, 6144, 7168, 7680, 8192])
@pytest.mark.parametrize("draft", [192, 224])
def test_previously_missed_builders_are_warmed(full_grid, T, draft):
    # The c48 serving-time compiles: 32-request pad, a fine draft bucket, a
    # prefill-sized token bucket.
    missed = (32, T, draft)
    full_grid(False)
    runner = _runner()
    grid_off = TPUModelRunner._spec_warmup_bucket_grid(runner, mixed=True)
    assert missed not in _builder_keys_warmed(runner, grid_off)
    full_grid(True)
    grid_on = TPUModelRunner._spec_warmup_bucket_grid(runner, mixed=True)
    assert missed in _builder_keys_warmed(runner, grid_on)


def test_every_request_pad_and_draft_bucket_pair_is_warmed(full_grid):
    # Each (request pad, draft bucket) a step of n requests can take is in
    # some warmed decode or mixed step, so the prefill-bucket sweep of that
    # grid count reaches every token bucket above its verify tokens.
    full_grid(True)
    runner = _runner()
    grid = TPUModelRunner._spec_warmup_bucket_grid(runner, mixed=True)
    warmed = {(p, d) for p, _, d in _builder_keys_warmed(runner, grid)}
    d = runner.drafter
    for n in range(1, runner.scheduler_config.max_num_seqs + 1):
        pad = tpu_runner._get_padded_num_reqs_with_upper_limit(n, runner.max_num_reqs)
        assert (pad, d._get_padded_len(n * d.block_size)) in warmed, n


def test_lockstep_drafter_keeps_the_default_grid(full_grid):
    full_grid(True)
    runner = _runner(lockstep=True)
    assert TPUModelRunner._spec_warmup_bucket_grid(runner, mixed=True) == (
        C48_LOGGED_GRID
    )


def test_drafter_without_draft_buckets_keeps_the_default_grid(full_grid):
    full_grid(True)
    runner = _runner()
    runner.drafter = SimpleNamespace(block_size=7)
    assert TPUModelRunner._spec_warmup_bucket_grid(runner, mixed=True) == (
        C48_LOGGED_GRID
    )


# The verification run (j-f48fb6b9, flag on) still recompiled the seeded
# builder mid-serving: TORCH_LOGS=recompiles named
# `tensor 'position_ids' size mismatch ... actual 8192` with padded_len / device_seed
# guards failing too, i.e. a prefill-only step of several requests filling the
# budget. The grid's batches prefill at 16 tokens per request, and the nr=1
# sweep reaches 8192 with one request only.


def test_full_budget_prefill_counts_cover_every_pad_and_draft_bucket(full_grid):
    full_grid(True)
    runner = _runner()
    counts = TPUModelRunner._spec_warmup_full_budget_prefill_counts(runner)
    d = runner.drafter
    pads = runner.num_tokens_paddings

    def key(n):
        return (
            tpu_runner._get_padded_num_reqs_with_upper_limit(n, runner.max_num_reqs),
            d._get_padded_len(n * d.block_size),
        )

    assert counts == sorted(set(counts)) and all(n >= 2 for n in counts)
    # One count per pair, and every pair a 2..max_num_seqs prefill-only step
    # can take is in.
    assert len({key(n) for n in counts}) == len(counts)
    assert {key(n) for n in counts} == {key(n) for n in range(2, 49)}
    # Each fills the budget's bucket.
    for n in counts:
        T = n * (runner.max_num_tokens // n)
        assert pads[bisect.bisect_left(pads, T)] == pads[-1]


def _spec_decode_runner(grid, full):
    batch = MagicMock()
    runner = SimpleNamespace(
        enforce_eager=False,
        _is_async_drafter=True,
        input_batch=SimpleNamespace(num_reqs=0),
        num_tokens_paddings=[16, 32, 8192],
        max_model_len=1048576,
        max_num_tokens=8192,
        scheduler_config=SimpleNamespace(max_num_seqs=48, async_scheduling=True),
        drafter=SimpleNamespace(bucketed_drafts=True),
        num_xla_graphs=0,
        _precompile_timed=lambda _label: contextlib.nullcontext(),
        _warmup_one_spec_request=MagicMock(return_value=True),
        _warmup_spec_batch=batch,
        _spec_warmup_bucket_grid=lambda mixed: grid,
        _spec_warmup_full_budget_prefill_counts=lambda: full,
        _warmup_whole_step_sampler_variants=MagicMock(),
    )
    return runner, batch


@pytest.mark.parametrize("on", [False, True])
def test_spec_decode_warmup_runs_full_budget_prefills_only_with_the_flag(on):
    runner, batch = _spec_decode_runner([1, 2], [2, 9])
    with (
        patch.object(envs, "SPEC_WARMUP", True),
        patch.object(envs, "TPU_SPEC_WARMUP_FULL_GRID", on, create=True),
        patch.object(
            tpu_runner,
            "_suspend_kv_transfer_group",
            return_value=contextlib.nullcontext(),
        ),
    ):
        TPUModelRunner._warmup_spec_decode(runner)
    # The bucket-grid branch (bucketed drafts) warms the whole-step sampler
    # variants too, then arms the no-compile gate.
    runner._warmup_whole_step_sampler_variants.assert_called_once_with(16)
    assert runner._whole_step_warm_done is True
    full = [c for c in batch.call_args_list if not c.kwargs.get("mixed")]
    if on:
        assert [(c.args, c.kwargs) for c in full] == [
            ((2, 4096), {"greedy": True, "short": True}),
            ((9, 910), {"greedy": True, "short": True}),
        ]
    else:
        assert full == []
