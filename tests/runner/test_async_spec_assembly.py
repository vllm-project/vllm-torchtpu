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
"""The compiled async-spec assembly, its read-offset variants, their warm-ups,
and the deferred rollback of the previous async step.

On TPU the programs are compiled; here they run their eager bodies (the
module-level functions they compile), on CPU tensors whose ``device`` reads as
a TPU device where the runner checks for one."""

import contextlib
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch

from vllm_torchtpu.compilation.owned_args import static_shape_args_owned
from vllm_torchtpu.runner import tpu_runner
from vllm_torchtpu.runner.tpu_runner import TPUModelRunner
from vllm_torchtpu.runner.tpu_runner_async_output import (
    INVALID_TOKEN_ID,
    AsyncTPUCopyState,
    assemble_prefill_bootstrap_source,
    assemble_spec_next_tokens,
    assemble_spec_source_and_rejected,
    assemble_two_chunks_spec_source_and_rejected,
    compute_num_rejected,
)
from vllm_torchtpu.spec_decode.eagle3 import Eagle3Proposer
from vllm_torchtpu.spec_decode.utils import fit_rows

pytestmark = pytest.mark.cpu_test

K = 3


class _TpuTyped(torch.Tensor):
    """A CPU tensor whose ``device`` reads as a TPU device, so the runner's
    TPU-only assembly branches run on CPU (with the programs' eager bodies)."""

    @property
    def device(self):
        return SimpleNamespace(type="tpu")


def _verify_output():
    """A 4-row rejection output (K = 3): 3, 0 and 1 drafts accepted, one
    padding row."""
    return torch.tensor(
        [
            [10, 11, 12, 13],
            [20, INVALID_TOKEN_ID, INVALID_TOKEN_ID, INVALID_TOKEN_ID],
            [30, 31, INVALID_TOKEN_ID, INVALID_TOKEN_ID],
            [0, INVALID_TOKEN_ID, INVALID_TOKEN_ID, INVALID_TOKEN_ID],
        ],
        dtype=torch.int32,
    )


def _padded_drafts(rows, k=K):
    return 100 * torch.arange(1, rows + 1, dtype=torch.int32).unsqueeze(
        1
    ) + torch.arange(k, dtype=torch.int32)


def _eagle3_drafter_stand_in(**fields):
    """An Eagle3Proposer carrying only the given fields: the runner's compiled
    assembly runs only for a bucketed Eagle3 drafter."""
    drafter = object.__new__(Eagle3Proposer)
    for name, value in fields.items():
        setattr(drafter, name, value)
    return drafter


def _eager_programs(monkeypatch):
    """Every compiled assembly program the runner calls runs its eager body."""
    for name, body in (
        ("_compiled_assemble_spec_and_rejected", assemble_spec_source_and_rejected),
        (
            "_compiled_assemble_two_chunks_spec_and_rejected",
            assemble_two_chunks_spec_source_and_rejected,
        ),
        ("_compiled_assemble_prefill_bootstrap", assemble_prefill_bootstrap_source),
        (
            "_compiled_assemble_spec_rejected_and_read_offsets",
            tpu_runner._assemble_spec_rejected_and_read_offsets_impl,
        ),
        (
            "_compiled_assemble_two_chunks_spec_rejected_and_read_offsets",
            tpu_runner._assemble_two_chunks_spec_rejected_and_read_offsets_impl,
        ),
    ):
        monkeypatch.setattr(tpu_runner, name, body)


def _assembly_runner(drafts_view, padded, *, rows=8, max_num_reqs=8):
    runner = object.__new__(TPUModelRunner)
    runner.device = torch.device("cpu")
    runner.max_num_reqs = max_num_reqs
    runner.speculative_config = SimpleNamespace(num_speculative_tokens=K)
    runner._adaptive_verification = None
    runner._zero_draft_lengths_cache = {}
    runner.mamba_slot_read_offsets = None
    runner._async_spec_source_rows = lambda: rows
    runner.drafter = _eagle3_drafter_stand_in(
        _last_padded_drafts_per_chunk=padded, _last_propose_device_out=drafts_view
    )
    return runner


# ---- the programs' bodies -----------------------------------------------------------


@pytest.mark.parametrize("draft_rows", [2, 4, 8])
@pytest.mark.parametrize("rows", [8, 12])
def test_one_chunk_program_parks_the_eager_assembly(draft_rows, rows):
    """The one-chunk program gives the eager assembly's source and rejected
    counts for the chunk's rows, padded to the parked length (`rows` windows of
    1 + K), for drafts with fewer, as many and more rows than the output."""
    nt = _verify_output()
    drafts = _padded_drafts(draft_rows)
    draft_lengths = torch.tensor([3, 3, 3, 0], dtype=torch.int32)
    src, rejected = assemble_spec_source_and_rejected(nt, drafts, draft_lengths, rows)
    n = nt.shape[0] * (1 + K)
    assert src.shape == (rows * (1 + K),)
    assert torch.equal(src[:n], assemble_spec_next_tokens(nt, fit_rows(drafts, 4)))
    assert not src[n:].any()
    assert rejected.shape == (rows,)
    assert torch.equal(rejected[:4], compute_num_rejected(nt, draft_lengths))
    assert not rejected[4:].any()


@pytest.mark.parametrize("num_groups", [1, 2])
def test_one_chunk_read_offset_program_matches_the_separate_programs(num_groups):
    """The variant that folds in the Mamba read-offset scatter writes the
    offsets main's verify scatter writes and returns the plain program's
    source and counts."""
    nt = _verify_output()
    drafts = _padded_drafts(8)
    draft_lengths = torch.tensor([3, 3, 3, 0], dtype=torch.int32)
    groups = torch.tensor(
        [[5, 7, 9, 0, 0, 0, 0, 0], [11, 13, 15, 0, 0, 0, 0, 0]], dtype=torch.int32
    )
    stacked = groups[0] if num_groups == 1 else groups
    offsets = torch.full((16,), -7, dtype=torch.int32)
    src, rejected = tpu_runner._assemble_spec_rejected_and_read_offsets_impl(
        nt, drafts, draft_lengths, offsets, stacked, 8
    )
    want_offsets = torch.full((16,), -7, dtype=torch.int32)
    tpu_runner._update_read_offsets_verify_impl(want_offsets, stacked, nt)
    assert torch.equal(offsets, want_offsets)
    assert offsets[[5, 7, 9]].tolist() == [3, 0, 1]
    want_src, want_rejected = assemble_spec_source_and_rejected(
        nt, drafts, draft_lengths, 8
    )
    assert torch.equal(src, want_src) and torch.equal(rejected, want_rejected)


def test_two_chunk_read_offset_program_packs_both_chunks_and_scatters_chunk_0():
    """Chunk 0 at request rows [0, B0), chunk 1 at [B0, B0 + B1); only chunk
    0's read offsets are scattered (chunk 1 verified no drafts)."""
    nt0 = torch.tensor(
        [[50, 51, -1, -1], [60, -1, -1, -1], [0, -1, -1, -1], [0, -1, -1, -1]],
        dtype=torch.int32,
    )
    d0 = torch.zeros((8, 3), dtype=torch.int32)
    d0[0] = torch.tensor([501, 502, 503], dtype=torch.int32)
    d0[1] = torch.tensor([601, 602, 603], dtype=torch.int32)
    dl0 = torch.tensor([3, 3, 0, 0], dtype=torch.int32)
    nt1 = torch.tensor(
        [[70, -1, -1, -1], [0, -1, -1, -1], [0, -1, -1, -1], [0, -1, -1, -1]],
        dtype=torch.int32,
    )
    d1 = torch.zeros((8, 3), dtype=torch.int32)
    d1[0] = torch.tensor([701, 702, 703], dtype=torch.int32)
    dl1 = torch.zeros(4, dtype=torch.int32)
    read_offsets = torch.zeros((8,), dtype=torch.int32)
    mamba_idx = torch.tensor([[2, 5, 0, 0]], dtype=torch.int32)
    flat, rejected = (
        tpu_runner._assemble_two_chunks_spec_rejected_and_read_offsets_impl(
            nt0, d0, dl0, nt1, d1, dl1, read_offsets, mamba_idx, 8
        )
    )
    assert flat.shape == (32,) and rejected.shape == (8,)
    assert flat[:4].tolist() == [51, 501, 502, 503]
    assert flat[4:8].tolist() == [60, 601, 602, 603]
    assert flat[16:20].tolist() == [70, 701, 702, 703]
    assert rejected[:2].tolist() == [2, 3] and rejected[4] == 0
    # Accepted counts - 1: two accepted -> 1, one accepted -> 0.
    assert read_offsets[[2, 5]].tolist() == [1, 0]


# ---- the runner's assembly ---------------------------------------------------------


def test_assembly_folds_deferred_read_offsets_into_the_one_chunk_program(
    monkeypatch,
):
    """With deferred Mamba indices, the one-chunk assembly runs the program
    that scatters the read offsets too (not the separate scatter), with the
    general path's source, rejected counts and offsets."""
    _eager_programs(monkeypatch)
    ran = []
    fused = tpu_runner._compiled_assemble_spec_rejected_and_read_offsets

    def recording(*args):
        ran.append("fused")
        return fused(*args)

    def separate(*_args, **_kwargs):
        raise AssertionError("the separate read-offset scatter ran")

    monkeypatch.setattr(
        tpu_runner, "_compiled_assemble_spec_rejected_and_read_offsets", recording
    )
    monkeypatch.setattr(TPUModelRunner, "_update_mamba_slot_read_offsets", separate)
    padded = [_padded_drafts(8)]
    drafts_view = padded[0][:3]
    runner = _assembly_runner(drafts_view, padded)
    runner.mamba_slot_read_offsets = torch.zeros(16, dtype=torch.int32)
    md = SimpleNamespace(
        draft_lengths=torch.tensor([3, 3, 3, 0], dtype=torch.int32),
        draft_lengths_cpu=np.array([3, 3, 3], dtype=np.int32),
    )
    state = SimpleNamespace(num_reqs_list=[3], spec_decode_metadata_list=[md])
    indices = torch.tensor([5, 7, 9, 0, 0, 0, 0, 0], dtype=torch.int32)
    nt = _verify_output()
    chunks, next_idx, rejected, counts = runner._assemble_async_spec_substitution(
        drafts_view,
        [nt.as_subclass(_TpuTyped)],
        state,
        deferred_mamba_indices=[indices],
    )
    assert ran == ["fused"]
    assert runner.mamba_slot_read_offsets[[5, 7, 9]].tolist() == [3, 0, 1]
    assert next_idx == {0: 0, 1: 1, 2: 2} and counts == {0: 3, 1: 3, 2: 3}
    want = assemble_spec_next_tokens(nt, padded[0], 3)
    assert torch.equal(chunks[0][: want.shape[0]], want)
    assert (
        rejected[:3].tolist() == compute_num_rejected(nt, md.draft_lengths[:3]).tolist()
    )


def test_two_chunk_assembly_places_chunk_1_after_chunk_0s_bucket(monkeypatch):
    """A verify chunk and a chunk that verified nothing: one source, chunk 1's
    requests at chunk 0's request bucket onwards, zero rejected drafts for
    them, and no drafts counted for this step."""
    _eager_programs(monkeypatch)
    nt0 = _verify_output()
    nt1 = torch.tensor(
        [[301, -1, -1, -1], [302, -1, -1, -1], [0, -1, -1, -1], [0, -1, -1, -1]],
        dtype=torch.int32,
    )
    padded = [_padded_drafts(8), 7 + _padded_drafts(8)]
    drafts_view = padded[0][:3]
    runner = _assembly_runner(drafts_view, padded)
    md0 = SimpleNamespace(
        draft_lengths=torch.tensor([3, 3, 3, 0], dtype=torch.int32),
        draft_lengths_cpu=np.array([3, 3, 3], dtype=np.int32),
    )
    state = SimpleNamespace(num_reqs_list=[3, 2], spec_decode_metadata_list=[md0, None])
    chunks, next_idx, rejected, counts = runner._assemble_async_spec_substitution(
        drafts_view,
        [nt0.as_subclass(_TpuTyped), nt1.as_subclass(_TpuTyped)],
        state,
    )
    assert len(chunks) == 1 and chunks[0].shape == (8 * (1 + K),)
    assert next_idx == {0: 0, 1: 1, 2: 2, 3: 4, 4: 5}
    assert counts == {0: 3, 1: 3, 2: 3}
    src = chunks[0]
    assert src[16:20].tolist() == [301] + padded[1][0].tolist()
    assert src[20:24].tolist() == [302] + padded[1][1].tolist()
    assert (
        rejected[:3].tolist()
        == compute_num_rejected(nt0, md0.draft_lengths[:3]).tolist()
    )
    assert rejected[4:6].tolist() == [0, 0]


def test_compiled_assembly_parks_at_the_source_rows(monkeypatch):
    """The compiled assembly pads to the length `_park_async_spec_source`
    parks (`_async_spec_source_rows` windows), which can exceed max_num_reqs
    when a step holds several chunks; the parking then has nothing to pad."""
    _eager_programs(monkeypatch)
    padded = [_padded_drafts(8)]
    drafts_view = padded[0][:3]
    runner = _assembly_runner(drafts_view, padded, rows=24, max_num_reqs=8)
    md = SimpleNamespace(
        draft_lengths=torch.tensor([3, 3, 3, 0], dtype=torch.int32),
        draft_lengths_cpu=np.array([3, 3, 3], dtype=np.int32),
    )
    state = SimpleNamespace(num_reqs_list=[3], spec_decode_metadata_list=[md])
    chunks, _, rejected, _ = runner._assemble_async_spec_substitution(
        drafts_view, [_verify_output().as_subclass(_TpuTyped)], state
    )
    assert chunks[0].shape == (24 * (1 + K),) and rejected.shape == (24,)
    parked_src, parked_rejected = TPUModelRunner._park_async_spec_source(
        runner, chunks[0], rejected
    )
    # Nothing to pad: the parked tensors are the assembled ones, value for value.
    assert parked_src.shape == chunks[0].shape and torch.equal(parked_src, chunks[0])
    assert parked_rejected is rejected


@pytest.mark.parametrize("draft_rows", [4, 8])
def test_prefill_bootstrap_program_matches_the_general_bootstrap(
    monkeypatch, draft_rows
):
    """The compiled bootstrap parks each request's sampled token and its
    drafts where the general bootstrap does, with no rejected drafts and no
    drafts counted for this step."""
    _eager_programs(monkeypatch)
    n = 3
    padded = [_padded_drafts(draft_rows)]
    drafts_view = padded[0][:n]
    selected = torch.tensor([[71], [72], [73], [0]], dtype=torch.int64)
    general = _assembly_runner(drafts_view, padded)._assemble_async_prefill_bootstrap(
        drafts_view, [selected], [n]
    )
    fused = _assembly_runner(drafts_view, padded)._assemble_async_prefill_bootstrap(
        drafts_view, [selected.as_subclass(_TpuTyped)], [n]
    )
    assert len(general[0]) == 1 and len(fused[0]) == 1
    assert fused[0][0].shape == (8 * (1 + K),)
    assert fused[1] == general[1] == {0: 0, 1: 1, 2: 2}
    assert fused[3] == general[3] == {0: 0, 1: 0, 2: 0}
    for src, _, _, _ in (general, fused):
        assert [src[0][r * (1 + K) : (r + 1) * (1 + K)].tolist() for r in range(n)] == [
            [71 + r] + padded[0][r].tolist() for r in range(n)
        ]
    assert not general[2].any() and not fused[2].any()


def test_prefill_bootstrap_counts_trimmed_drafts_under_adaptive_verification(
    monkeypatch,
):
    """Under adaptive verification the bootstrap takes the general path, which
    rolls back a draft adaptive verification trimmed as rejected; the compiled
    bootstrap would park zero."""
    _eager_programs(monkeypatch)
    n = 2
    padded = [_padded_drafts(4)]
    drafts_view = padded[0][:n]
    runner = _assembly_runner(drafts_view, padded)
    runner._adaptive_verification = SimpleNamespace(step_trimmed={"a": 2})
    runner.input_batch = SimpleNamespace(req_ids=["a", "b"])
    runner._unfenced_h2d_sources = []
    runner._registered_h2d_sources = set()
    runner._free_h2d_sources = {}
    selected = torch.tensor([[71], [72], [0], [0]], dtype=torch.int64)
    _, _, rejected, _ = runner._assemble_async_prefill_bootstrap(
        drafts_view, [selected.as_subclass(_TpuTyped)], [n]
    )
    assert rejected[:n].tolist() == [2, 0]


def test_fused_assembly_stays_off_under_adaptive_verification():
    """The compiled assembly takes the drafter's padded drafts only when the
    drafts are the drafter's last device output, one block per chunk, and
    adaptive verification is off."""
    drafts = torch.zeros(4, 3)
    padded = [torch.zeros(8, 3)]
    runner = SimpleNamespace(
        drafter=_eagle3_drafter_stand_in(
            _last_propose_device_out=drafts, _last_padded_drafts_per_chunk=padded
        ),
        _adaptive_verification=None,
    )
    runner._drafter_padded_drafts = lambda d, n: TPUModelRunner._drafter_padded_drafts(
        runner, d, n
    )
    fused = TPUModelRunner._fused_assembly_padded_drafts
    assert fused(runner, drafts, 1) is padded
    assert fused(runner, drafts, 2) is None
    assert fused(runner, torch.zeros(4, 3), 1) is None
    runner._adaptive_verification = object()
    assert fused(runner, drafts, 1) is None
    assert TPUModelRunner._drafter_padded_drafts(runner, drafts, 1) is padded
    runner.drafter = SimpleNamespace(
        _last_propose_device_out=drafts, _last_padded_drafts_per_chunk=padded
    )
    assert TPUModelRunner._drafter_padded_drafts(runner, drafts, 1) is None


# ---- the deferred rollback ---------------------------------------------------------


@pytest.mark.parametrize(
    ("async_scheduling", "async_drafter", "sampled", "discarded", "deferred"),
    [
        (True, True, [torch.zeros(1)], [], True),
        (False, True, [torch.zeros(1)], [], False),
        (True, False, [torch.zeros(1)], [], False),
        (True, True, [], [], False),
        (True, True, [torch.zeros(1)], [0], False),
    ],
)
def test_prev_rollback_waits_for_the_drafter_only_on_plain_async_drafter_steps(
    async_scheduling, async_drafter, sampled, discarded, deferred
):
    """The previous step's rollback moves after the drafter dispatch only
    under async scheduling with an async drafter, on a step that sampled
    tokens and discards no request."""
    runner = SimpleNamespace(
        scheduler_config=SimpleNamespace(async_scheduling=async_scheduling),
        _is_async_drafter=async_drafter,
    )
    assert TPUModelRunner._defers_prev_rollback(runner, sampled, discarded) is deferred


def _sample_tokens_events(*, is_async, verify, partial_prefill=False, skips_cat=None):
    """Run the real TPUModelRunner.sample_tokens on the CPU stand-in of
    test_tpu_runner_kv_connector_lifecycle (one MTP request, the drafter's
    propose and the previous step's rollback recorded), and return the events
    and the concat-skip flag the drafter saw when propose was entered."""
    from runner_output_test_utils import _host_copy_state
    from test_tpu_runner_kv_connector_lifecycle import _fake_runner

    events: list[str] = []
    seen_flag: list[bool] = []

    def propose(**_kwargs):
        events.append("draft")
        seen_flag.append(runner.drafter._skip_next_multi_chunk_draft_cat)
        return torch.tensor([[8]]) if is_async else None

    runner = _fake_runner("mtp", is_async, verify, propose)
    runner._modify_prev_results = lambda: events.append("rollback")
    runner.drafter._skip_next_multi_chunk_draft_cat = False
    if partial_prefill:
        # One more prompt token than scheduled: the sampled token is discarded,
        # and the step rewinds the request's generator, if it has one.
        runner.requests["r0"].num_tokens = 2
        runner.input_batch.generators = {}
    if skips_cat is not None:
        runner._skips_multi_chunk_draft_cat = lambda *_a: skips_cat
    with (
        patch(
            "vllm_torchtpu.runner.tpu_runner.has_kv_transfer_group", return_value=False
        ),
        patch.object(
            AsyncTPUCopyState, "from_device_chunks", side_effect=_host_copy_state
        ),
    ):
        TPUModelRunner.sample_tokens(runner, None)
    return events, seen_flag


@pytest.mark.parametrize(
    ("is_async", "partial_prefill", "expected"),
    [
        # Async with an async drafter, nothing discarded: the rollback waits
        # for the drafter's dispatch.
        (True, False, ["draft", "rollback"]),
        # A discarded request: the rollback runs first, as before.
        (True, True, ["rollback", "draft"]),
        # Sync scheduling has no previous async step to roll back.
        (False, False, ["draft"]),
    ],
)
def test_sample_tokens_rolls_back_after_the_drafter_only_when_deferred(
    is_async, partial_prefill, expected
):
    """sample_tokens runs the previous step's rollback after the drafter's
    propose exactly when _defers_prev_rollback holds, and before it otherwise."""
    events, _ = _sample_tokens_events(
        is_async=is_async, verify=False, partial_prefill=partial_prefill
    )
    assert events == expected


@pytest.mark.parametrize("skips_cat", [True, False])
def test_sample_tokens_sets_the_concat_skip_flag_by_the_rule_before_proposing(
    skips_cat,
):
    """On an async spec-verify step, the drafter's flag is set when propose is
    entered exactly when _skips_multi_chunk_draft_cat holds."""
    events, seen_flag = _sample_tokens_events(
        is_async=True, verify=True, skips_cat=skips_cat
    )
    assert events == ["draft", "rollback"]
    assert seen_flag == [skips_cat]


# ---- the warm-ups ------------------------------------------------------------------

_ASSEMBLY_PROGRAMS = (
    "_compiled_assemble_prefill_bootstrap",
    "_compiled_assemble_spec_and_rejected",
    "_compiled_assemble_two_chunks_spec_and_rejected",
)

# A 32-request engine: request buckets 8/16/32, loop buckets 16/32/64.
_LOCKSTEP_FIELDS = dict(
    max_num_reqs=32,
    num_reqs_paddings=[8, 16, 32],
    num_tokens_paddings=[16, 32, 64],
    num_reqs_max_model_len=32,
)


def _sharded_mtp_drafter(runner, lockstep):
    """A TP-sharded Eagle3 drafter on `runner`, under EP-DP lockstep or not."""
    runner._dp_lockstep_enabled = lambda: lockstep
    runner._dp_step_max_reqs = 0
    drafter = object.__new__(Eagle3Proposer)
    drafter.runner = runner
    drafter._draft_replicated = False
    return drafter


def _assembly_warmup_calls(
    monkeypatch, *, async_scheduling=True, eagle3=True, lockstep=False, programs=None
):
    """Run _precompile_async_spec_assembly on a stub runner and record the
    shapes each assembly program was warmed with; `programs` runs the named
    programs in place of the recorder."""
    calls: dict[str, list[tuple]] = {name: [] for name in _ASSEMBLY_PROGRAMS}

    def recorder(name):
        def record(*args):
            calls[name].append(
                tuple(
                    tuple(a.shape) if isinstance(a, torch.Tensor) else a for a in args
                )
            )
            return (torch.zeros(1),)

        return record

    for name in _ASSEMBLY_PROGRAMS:
        monkeypatch.setattr(
            tpu_runner, name, (programs or {}).get(name) or recorder(name)
        )
    monkeypatch.setattr(tpu_runner, "synchronize_tensors", lambda *a, **k: None)
    runner = SimpleNamespace(
        **_LOCKSTEP_FIELDS,
        speculative_config=SimpleNamespace(num_speculative_tokens=K),
        scheduler_config=SimpleNamespace(async_scheduling=async_scheduling),
        device=torch.device("cpu"),
        _async_spec_source_rows=lambda: 32,
        _update_num_xla_graphs=lambda _name: None,
    )
    # The real pass timer, which runs the warm-up under no_grad, as serving.
    runner._precompile_timed = TPUModelRunner._precompile_timed.__get__(runner)
    runner.drafter = (
        _sharded_mtp_drafter(runner, lockstep) if eagle3 else SimpleNamespace()
    )
    TPUModelRunner._precompile_async_spec_assembly(runner)  # type: ignore[arg-type]
    return runner, calls


def _served_assembly_shapes(runner, drafter, lockstep, max_count=None):
    """The shapes the compiled assembly takes while serving: per chunk, its
    request bucket and the drafter's padded draft rows (the program runs when
    the drafts cover the sampled rows); per two-chunk step, both chunks of one
    step, whose request buckets fit max_num_reqs. Under lockstep every step's
    DP-wide largest chunk m is walked, with every chunk of at most m requests.
    `max_count` caps a chunk's requests (a layout's SMEM-capped width)."""
    top = runner.max_num_reqs
    count_cap = top if max_count is None else max_count
    one, two = set(), set()
    for m in range(1, count_cap + 1) if lockstep else [0]:
        runner._dp_step_max_reqs = m
        chunks = set()
        for n in range(1, (m if lockstep else count_cap) + 1):
            shape = (
                tpu_runner._get_padded_num_reqs_with_upper_limit(n, top),
                drafter._loop_bucket(n),
            )
            if shape[1] >= shape[0]:
                chunks.add(shape)
        one |= chunks
        two |= {(c0, c1) for c0 in chunks for c1 in chunks if c0[0] + c1[0] <= top}
    runner._dp_step_max_reqs = 0
    return one, two


@pytest.mark.parametrize("lockstep", [False, True])
def test_assembly_warmup_covers_every_served_shape(monkeypatch, lockstep):
    """Under EP-DP lockstep the drafter pads a chunk's drafts to the loop
    bucket of the step's DP-wide largest chunk, so a chunk pairs with every
    loop bucket from its own up; the warm-up compiles each pair the serving
    assembly takes, at the parked length."""
    runner, calls = _assembly_warmup_calls(monkeypatch, lockstep=lockstep)
    one, two = _served_assembly_shapes(runner, runner.drafter, lockstep)
    if lockstep:
        assert (8, 32) in one and (16, 32) in one
    else:
        assert one == {(8, 16), (16, 16), (32, 32)}
    for name in _ASSEMBLY_PROGRAMS[:2]:
        assert {(c[0][0], c[1][0]) for c in calls[name]} == one, name
        assert {c[-1] for c in calls[name]} == {32}, name
    warmed_two = {
        ((c[0][0], c[1][0]), (c[3][0], c[4][0]))
        for c in calls["_compiled_assemble_two_chunks_spec_and_rejected"]
    }
    assert warmed_two == two


@pytest.mark.parametrize("case", ["sync", "other_drafter"])
def test_assembly_warmup_needs_async_scheduling_and_an_eagle3_drafter(
    monkeypatch, case
):
    _, calls = _assembly_warmup_calls(
        monkeypatch, async_scheduling=case != "sync", eagle3=case != "other_drafter"
    )
    assert all(not c for c in calls.values())


class _StepStopped(Exception):
    pass


class _EntryRunner:
    """A runner stand-in that runs `call` at the entry point's first read of
    it, inside the grad mode the entry point gives its body, then stops."""

    def __init__(self, call):
        self._call = call

    def __getattr__(self, name):
        self._call()
        raise _StepStopped


def _inside(entry, call) -> None:
    """Run `call` inside TPUModelRunner.`entry`, in the grad mode serving gives
    that entry's body."""
    with pytest.raises(_StepStopped):
        getattr(TPUModelRunner, entry)(_EntryRunner(call), None)


def test_the_warmed_assembly_program_serves_without_compiling(monkeypatch):
    """The real one-chunk assembly program, warmed by
    _precompile_async_spec_assembly (under the precompile pass's no_grad) and
    then called from inside sample_tokens: the serving call compiles
    nothing."""
    compiles: list[str] = []

    def backend(gm, example_inputs):
        compiles.append("assembly")
        return gm.forward

    program = static_shape_args_owned(
        torch.compile(
            assemble_spec_source_and_rejected,
            backend=backend,
            fullgraph=True,
            dynamic=False,
        )
    )
    torch._dynamo.reset()
    try:
        with torch._dynamo.config.patch(
            cache_size_limit=1024, accumulated_recompile_limit=1024
        ):
            _assembly_warmup_calls(
                monkeypatch,
                programs={"_compiled_assemble_spec_and_rejected": program},
            )
            warmed = len(compiles)
            assert warmed

            def assemble():
                program(
                    torch.zeros((8, K + 1), dtype=torch.int32),
                    torch.zeros((16, K), dtype=torch.int32),
                    torch.zeros(8, dtype=torch.int32),
                    32,
                )

            _inside("sample_tokens", assemble)
        assert compiles[warmed:] == []
    finally:
        torch._dynamo.reset()


_READ_OFFSET_PROGRAMS = (
    "_reset_read_offsets_compiled",
    "_clear_read_offsets_compiled",
    "_update_read_offsets_verify_compiled",
    "_compiled_assemble_spec_rejected_and_read_offsets",
    "_compiled_assemble_two_chunks_spec_rejected_and_read_offsets",
)


def _read_offset_warmup_calls(monkeypatch, lockstep, async_scheduling, **fields):
    """Run the spec-decode part of _precompile_mamba_rollback_helpers on a
    32-request stub runner (`fields` override its layout) and record each
    read-offset program's argument shapes and dtypes."""
    calls: dict[str, list[tuple]] = {name: [] for name in _READ_OFFSET_PROGRAMS}

    def recorder(name):
        def record(*args):
            calls[name].append(
                tuple(
                    (tuple(a.shape), a.dtype) if isinstance(a, torch.Tensor) else a
                    for a in args
                )
            )
            return (torch.zeros(1), torch.zeros(1))

        return record

    for name in _READ_OFFSET_PROGRAMS:
        monkeypatch.setattr(tpu_runner, name, recorder(name))
    for name in (
        "_rollback_offsets_seed_compiled",
        "_rollback_offsets_migrate_compiled",
    ):
        monkeypatch.setattr(tpu_runner, name, lambda *_a: None)
    monkeypatch.setattr(tpu_runner, "synchronize_tensors", lambda *a, **k: None)
    runner = SimpleNamespace(
        **_LOCKSTEP_FIELDS,
        mamba_slot_read_offsets=torch.zeros(64, dtype=torch.int32),
        _mamba_ckpt_window=1,
        _pool_block_split=1,
        _mamba_copy_plan=[(0, [])],
        kv_cache_config=None,
        speculative_config=SimpleNamespace(num_speculative_tokens=K),
        num_reqs_most_model_len=None,
        scheduler_config=SimpleNamespace(async_scheduling=async_scheduling),
        _read_offset_scratch={},
        _async_spec_source_rows=lambda: 32,
        _bucket_len=TPUModelRunner._bucket_len,
        _precompile_timed=lambda _label: contextlib.nullcontext(),
    )
    for name, value in fields.items():
        setattr(runner, name, value)
    for method in ("_read_offset_reset_scratch", "_precompile_read_offset_programs"):
        setattr(runner, method, getattr(TPUModelRunner, method).__get__(runner))
    runner.drafter = _sharded_mtp_drafter(runner, lockstep)
    TPUModelRunner._precompile_mamba_rollback_helpers(runner)  # type: ignore[arg-type]
    return runner, calls


def _warmed_read_offset_shapes(calls):
    """(rows, draft rows, width) of each one-chunk warm-up, ((rows, draft
    rows), (rows, draft rows), width) of each two-chunk one, and (rows,
    width, dtype) of each verify scatter."""
    one = {
        (c[0][0][0], c[1][0][0], c[4][0][0])
        for c in calls["_compiled_assemble_spec_rejected_and_read_offsets"]
    }
    two = {
        ((c[0][0][0], c[1][0][0]), (c[3][0][0], c[4][0][0]), c[7][0][0])
        for c in calls["_compiled_assemble_two_chunks_spec_rejected_and_read_offsets"]
    }
    verify = {
        (c[2][0][0], c[1][0][0], str(c[2][1]))
        for c in calls["_update_read_offsets_verify_compiled"]
    }
    return one, two, verify


@pytest.mark.parametrize("lockstep", [False, True])
@pytest.mark.parametrize("async_scheduling", [True, False])
def test_read_offset_warmup_covers_every_spec_shape(
    monkeypatch, lockstep, async_scheduling
):
    """The read-offset reset, clear and verify scatters are warmed at every
    batch width, and, under async scheduling with an Eagle3 drafter, the
    assembly programs that fold the read-offset scatter in at every shape the
    serving assembly takes for that width."""
    runner, calls = _read_offset_warmup_calls(monkeypatch, lockstep, async_scheduling)
    widths = [8, 16, 32]
    assert sorted(c[2][0] for c in calls["_reset_read_offsets_compiled"]) == [
        (w,) for w in widths
    ]
    assert sorted(c[1][0] for c in calls["_clear_read_offsets_compiled"]) == [
        (w,) for w in widths
    ]
    warmed_one, warmed_two, warmed_verify = _warmed_read_offset_shapes(calls)
    assert warmed_verify == {
        (b, w, str(dt))
        for w in widths
        for b in widths
        if b <= w
        for dt in (torch.int32, torch.int64)
    }
    one, two = _served_assembly_shapes(runner, runner.drafter, lockstep)
    if not async_scheduling:
        assert not warmed_one and not warmed_two
        return
    assert warmed_one == {(b, p, w) for b, p in one for w in widths if b <= w}
    assert warmed_two == {(c0, c1, w) for c0, c1 in two for w in widths if c0[0] <= w}


@pytest.mark.parametrize("lockstep", [False, True])
@pytest.mark.parametrize(
    ("max_model_len_reqs", "most_model_len_reqs"), [(20, None), (32, 12)]
)
def test_read_offset_warmup_covers_a_width_an_smem_cap_set(
    monkeypatch, lockstep, max_model_len_reqs, most_model_len_reqs
):
    """When the SMEM cap leaves a layout's width below max_num_reqs at a
    count that is not a request bucket (20 or 12 of 32), a chunk of up to that
    many requests has its sampled rows padded to the next request bucket,
    above the width. Every (rows, draft rows, width) the assembly and verify
    scatters take while serving, for each layout's width, is warmed."""
    runner, calls = _read_offset_warmup_calls(
        monkeypatch,
        lockstep,
        True,
        num_reqs_max_model_len=max_model_len_reqs,
        num_reqs_most_model_len=most_model_len_reqs,
    )
    warmed_one, warmed_two, warmed_verify = _warmed_read_offset_shapes(calls)
    top = runner.max_num_reqs
    for width in {max_model_len_reqs, most_model_len_reqs} - {None}:
        rows = {
            tpu_runner._get_padded_num_reqs_with_upper_limit(n, top)
            for n in range(1, width + 1)
        }
        assert max(rows) > width or width == top
        one, two = _served_assembly_shapes(
            runner, runner.drafter, lockstep, max_count=width
        )
        assert {(b, p, width) for b, p in one} <= warmed_one
        assert {(c0, c1, width) for c0, c1 in two} <= warmed_two
        assert {
            (b, width, str(dt)) for b in rows for dt in (torch.int32, torch.int64)
        } <= warmed_verify


def test_the_warmed_read_offset_programs_serve_without_compiling(monkeypatch):
    """The real stack, reset, clear and verify programs, warmed by
    _precompile_mamba_rollback_helpers and then served as a step serves them
    (the reset from execute_model, the clear, verify and stack from
    sample_tokens): no serving call compiles."""
    bases = (
        "_stack_mamba_groups",
        "_reset_read_offsets",
        "_clear_read_offsets",
        "_update_read_offsets_verify",
    )
    compiles: list[str] = []
    for base in bases:

        def backend(gm, example_inputs, base=base):
            compiles.append(base)
            return gm.forward

        program = torch.compile(
            getattr(tpu_runner, f"{base}_impl"),
            backend=backend,
            fullgraph=True,
            dynamic=False,
        )
        # Off TPU the serving wrappers call the impl; both names get the program.
        monkeypatch.setattr(tpu_runner, f"{base}_compiled", program)
        monkeypatch.setattr(tpu_runner, f"{base}_impl", program)
    for name in (
        "_rollback_offsets_seed_compiled",
        "_rollback_offsets_migrate_compiled",
    ):
        monkeypatch.setattr(tpu_runner, name, lambda *_a: None)
    monkeypatch.setattr(tpu_runner, "synchronize_tensors", lambda *a, **k: None)
    width = 16
    # Two mamba groups, so the groups are stacked by a program.
    groups = [torch.zeros(width, dtype=torch.int32) for _ in range(2)]
    runner = SimpleNamespace(
        max_num_reqs=16,
        num_reqs_paddings=[8, 16],
        num_reqs_max_model_len=16,
        num_reqs_most_model_len=None,
        mamba_slot_read_offsets=torch.zeros(64, dtype=torch.int32),
        _mamba_ckpt_window=1,
        _pool_block_split=1,
        _mamba_copy_plan=[(0, []), (1, [])],
        kv_cache_config=None,
        speculative_config=SimpleNamespace(num_speculative_tokens=K),
        scheduler_config=SimpleNamespace(async_scheduling=False),
        drafter=None,
        _read_offset_scratch={},
        _bucket_len=TPUModelRunner._bucket_len,
        _update_num_xla_graphs=lambda _name: None,
        _attn_metadata_builder_ctx=SimpleNamespace(
            mamba_state_indices=None,
            unified_mamba_state_indices=groups,
            _stacked_mamba_groups=None,
            _stacked_mamba_groups_ids=None,
        ),
        input_batch=SimpleNamespace(req_ids=["a", "b"]),
        requests={"a": None, "b": None},
        _mamba_offset_seeded=set(),
        _dp_lockstep_enabled=lambda: False,
    )
    for method in (
        "_precompile_timed",
        "_precompile_read_offset_programs",
        "_read_offset_reset_scratch",
        "_mamba_state_index_groups",
        "_reset_read_offsets_for_new_requests",
        "_update_mamba_slot_read_offsets",
    ):
        setattr(runner, method, getattr(TPUModelRunner, method).__get__(runner))

    def execute_model():
        runner._reset_read_offsets_for_new_requests(0, 2)

    def sample_tokens():
        runner._update_mamba_slot_read_offsets(groups, None)
        for rows in (8, width):
            for dtype in (torch.int32, torch.int64):
                next_tokens = torch.zeros((rows, K + 1), dtype=dtype)
                runner._update_mamba_slot_read_offsets(groups, next_tokens)
        tpu_runner._stack_or_single_mamba_groups(groups)

    torch._dynamo.reset()
    try:
        with torch._dynamo.config.patch(
            cache_size_limit=1024, accumulated_recompile_limit=1024
        ):
            TPUModelRunner._precompile_mamba_rollback_helpers(runner)  # type: ignore[arg-type]
            assert set(compiles) == set(bases), compiles
            warmed = len(compiles)
            _inside("execute_model", execute_model)
            _inside("sample_tokens", sample_tokens)
        assert compiles[warmed:] == []
    finally:
        torch._dynamo.reset()
