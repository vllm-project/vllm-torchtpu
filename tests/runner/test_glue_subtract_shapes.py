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
"""GLUE_FOLD's subtract fold: a closed set of operand shapes, all warmed.

The fold's rejected operand comes from the previous step. With an unbucketed
drafter (MTP) it has the previous step's live request count, so the compiled
subtract took a new key whenever the count changed between steps. The fold now
reads the previous verify's padded rows, or max_num_reqs zeros after a prefill
bootstrap; these tests drive it on CPU with dynamo's eager backend standing in
for the TPU backend and count compiles via dynamo's callback handler.
"""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch._dynamo.callback import callback_handler

import vllm_torchtpu.envs as envs
import vllm_torchtpu.runner.glue_fold as gf
import vllm_torchtpu.runner.tpu_runner as tr
from vllm_torchtpu.runner.tpu_runner_async_output import (
    INVALID_TOKEN_ID,
    compute_num_rejected,
    subtract_num_rejected_rows,
    subtract_num_rejected_tokens,
)
from vllm_torchtpu.spec_decode.utils import fit_rows

K = 3
MAX_REQS = 64
PADDINGS = [16, 32, 48, 64, 80, 96, 112, 128, 160, 192, 224, 256]


def make_runner(max_reqs=MAX_REQS, paddings=PADDINGS, most=None, mrope=False):
    n_tok = paddings[-1]
    runner = SimpleNamespace(
        max_num_reqs=max_reqs,
        num_tokens_paddings=list(paddings),
        num_reqs_max_model_len=max_reqs,
        num_reqs_most_model_len=most,
        seq_lens_cpu=torch.zeros(n_tok, dtype=torch.int32),
        positions_cpu=torch.zeros(n_tok, dtype=torch.int32),
        uses_mrope=mrope,
        device=torch.device("cpu"),
        speculative_config=SimpleNamespace(num_speculative_tokens=K),
    )
    if mrope:
        runner.mrope_positions = SimpleNamespace(
            cpu=torch.zeros((3, n_tok + 1), dtype=torch.int32)
        )
    return runner


@pytest.fixture
def compiles(monkeypatch):
    """The fold's programs built with dynamo's eager backend (static shapes,
    as the TPU backend); yields the list of compiles dynamo reports."""
    monkeypatch.setattr(
        gf,
        "_tpu_compile",
        torch.compile(backend="eager", fullgraph=True, dynamic=False),
    )
    monkeypatch.setattr(gf, "_glue_subtract_compiled", None)
    monkeypatch.setattr(gf, "_glue_subtract_rows_compiled", None)
    monkeypatch.setattr(gf, "_glue_on_tpu", lambda t: True)
    monkeypatch.delenv("VLLM_TPU_GLUE_FOLD_CHECK", raising=False)
    torch._dynamo.reset()
    seen: list = []
    callback = seen.append
    callback_handler.register_end_callback(callback)
    with torch._dynamo.config.patch(
        recompile_limit=1024, accumulated_recompile_limit=1024
    ):
        yield seen
    callback_handler.remove_end_callback(callback)
    torch._dynamo.reset()


def request_counts(seed, n=300):
    """Request counts of consecutive steps: bursts of 4-18 admissions, 1-4
    finishes, single arrivals, and runs at a steady count."""
    rng = np.random.default_rng(seed)
    counts = [1]
    while len(counts) < n:
        cur = counts[-1]
        r = rng.random()
        if r < 0.12:
            cur += int(rng.integers(4, 19))
        elif r < 0.24:
            cur -= int(rng.integers(1, 5))
        elif r < 0.32:
            cur += 1
        counts.append(min(MAX_REQS, max(1, cur)))
    return counts


def verify_rows(rng, n_prev, max_reqs=MAX_REQS):
    """A verify's rejection output and draft lengths at the spec-decode
    metadata's request padding; rows past ``n_prev`` hold junk."""
    rows = tr._get_padded_num_reqs_with_upper_limit(n_prev, max_reqs)
    draft_lengths = torch.zeros(rows, dtype=torch.int32)
    lengths = rng.integers(0, K + 1, n_prev).astype(np.int32)
    draft_lengths[:n_prev] = torch.from_numpy(lengths)
    nt = torch.from_numpy(rng.integers(0, 1000, (rows, K + 1)).astype(np.int32))
    for i in range(n_prev):
        accepted = int(rng.integers(0, int(draft_lengths[i]) + 1))
        nt[i, accepted + 1 :] = INVALID_TOKEN_ID
    return nt, draft_lengths


def step_operands(rng, n_prev, n_cur, paddings=PADDINGS, n_seq=MAX_REQS, mrope=False):
    """The subtract's operands for a step after one with ``n_prev`` requests:
    continuing requests map to distinct source rows, new ones to -1."""
    cont = int(rng.integers(0, min(n_prev, n_cur) + 1))
    src = rng.choice(n_prev, size=cont, replace=False)
    tokens = np.full(n_cur, 1 + K)
    tokens[cont:] = rng.choice([1, 1 + K], size=n_cur - cont)
    n_tok = tr._get_padded_token_len(paddings, int(tokens.sum()))
    seq_idx = torch.full((n_seq,), -1, dtype=torch.int32)
    seq_idx[:cont] = torch.from_numpy(src.astype(np.int32))
    pos_idx = torch.full((n_tok,), -1, dtype=torch.int32)
    acc = 0
    for i in range(n_cur):
        if i < cont:
            pos_idx[acc : acc + tokens[i]] = int(src[i])
        acc += int(tokens[i])
    seq_lens = torch.from_numpy(rng.integers(100, 10000, n_seq).astype(np.int32))
    shape = (3, n_tok) if mrope else (n_tok,)
    positions = torch.from_numpy(rng.integers(100, 10000, shape).astype(np.int32))
    return seq_lens, positions, seq_idx, pos_idx


def drive(runner, counts, seed, call, bootstrap=0.1):
    """Runs ``call(seq_lens, positions, rejected, rows, seq_idx, pos_idx)`` for
    each step after the first and checks it against the stock function on the
    exact rejected vector."""
    rng = np.random.default_rng(seed)
    keys = []
    with torch.no_grad():
        for n_prev, n_cur in zip(counts, counts[1:]):
            nt, draft_lengths = verify_rows(rng, n_prev, runner.max_num_reqs)
            rejected = compute_num_rejected(nt, fit_rows(draft_lengths, n_prev))
            rows = (nt, draft_lengths)
            if rng.random() < bootstrap:
                rejected, rows = torch.zeros(n_prev, dtype=torch.int32), None
            seq_lens, positions, seq_idx, pos_idx = step_operands(
                rng, n_prev, n_cur, runner.num_tokens_paddings, mrope=runner.uses_mrope
            )
            out = call(seq_lens, positions, rejected, rows, seq_idx, pos_idx)
            ref = subtract_num_rejected_tokens(
                seq_lens, positions, rejected, seq_idx, pos_idx
            )
            assert torch.equal(out[0], ref[0]) and torch.equal(out[1], ref[1])
            keys.append((n_prev, positions.shape[-1]))
    return keys


def folded_call(runner):
    def call(seq_lens, positions, rejected, rows, seq_idx, pos_idx):
        gf.glue_park_rejected(runner, rejected, rows)
        return gf.glue_subtract(runner, seq_lens, positions, rejected, seq_idx, pos_idx)

    return call


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_subtract_fold_compiles_nothing_after_warmup(compiles, seed):
    runner = make_runner()
    calls = gf.glue_subtract_warm(runner)
    assert calls == 5 * len(PADDINGS)  # rows 8 / 16 / 32 / 64, and the zero form
    warm = len(compiles)
    assert warm == calls
    counts = request_counts(seed)
    keys = drive(runner, counts, seed, folded_call(runner))
    assert len(compiles) == warm, "the subtract fold compiled while serving"
    assert sum(a != b for a, b in zip(counts, counts[1:])) > 50 and len(set(keys)) > 40


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_control_unfixed_call_compiles_on_each_new_pair(compiles, seed):
    """The unbucketed compiled subtract compiles on every first-seen
    (count, token bucket) pair outside the diagonal warmup sweep."""
    rng = np.random.default_rng(100 + seed)
    old = gf._glue_subtract_fn()
    warmed = set()
    with torch.no_grad():
        for n in range(1, MAX_REQS + 1):
            nt, draft_lengths = verify_rows(rng, n)
            rejected = compute_num_rejected(nt, fit_rows(draft_lengths, n))
            ops = step_operands(rng, n, n)
            old(ops[0], ops[1], rejected, ops[2], ops[3])
            warmed.add((n, ops[1].shape[-1]))
    warm = len(compiles)
    assert warm == len(warmed)

    def call(seq_lens, positions, rejected, rows, seq_idx, pos_idx):
        return old(seq_lens, positions, rejected, seq_idx, pos_idx)

    keys = drive(make_runner(), request_counts(seed), seed, call)
    new_keys = set(keys) - warmed
    assert new_keys, "the sequence must reach unwarmed pairs"
    assert len(compiles) - warm == len(new_keys)


@pytest.mark.parametrize("mrope", [False, True])
@pytest.mark.parametrize("seed", [3, 4])
def test_rows_form_returns_the_unpadded_values(monkeypatch, mrope, seed):
    """subtract_num_rejected_rows on the padded verify rows equals
    subtract_num_rejected_tokens on the exact rejected vector, and
    GLUE_FOLD_CHECK reports 0 mismatches."""
    monkeypatch.setenv("VLLM_TPU_GLUE_FOLD_CHECK", "1000000")
    runner = make_runner(mrope=mrope)

    def call(seq_lens, positions, rejected, rows, seq_idx, pos_idx):
        direct = subtract_num_rejected_rows(
            seq_lens, positions, *rows, seq_idx, pos_idx
        )
        gf.glue_park_rejected(runner, rejected, rows)
        out = gf.glue_subtract(runner, seq_lens, positions, rejected, seq_idx, pos_idx)
        assert torch.equal(direct[0], out[0]) and torch.equal(direct[1], out[1])
        return out

    keys = drive(runner, request_counts(seed, n=200), seed, call, bootstrap=0)
    assert int(runner._glue_check_bad["sub"]) == 0
    assert runner._glue_check_n["sub"] == len(keys)


def test_zero_rejected_reads_max_num_reqs_zeros(monkeypatch):
    """A parked all-zero rejected vector (prefill bootstrap) reaches the
    program as max_num_reqs zeros, reusing the same tensor every step."""
    runner = make_runner()
    rng = np.random.default_rng(5)
    seen = []
    monkeypatch.setattr(gf, "_glue_on_tpu", lambda t: True)
    monkeypatch.setattr(
        gf,
        "_glue_subtract_fn",
        lambda: lambda *a: seen.append(a[2]) or subtract_num_rejected_tokens(*a),
    )
    for n_prev, n_cur in [(7, 9), (12, 3)]:
        seq_lens, positions, seq_idx, pos_idx = step_operands(rng, n_prev, n_cur)
        rejected = torch.zeros(n_prev, dtype=torch.int32)
        gf.glue_park_rejected(runner, rejected, None)
        out = gf.glue_subtract(runner, seq_lens, positions, rejected, seq_idx, pos_idx)
        ref = subtract_num_rejected_tokens(
            seq_lens, positions, rejected, seq_idx, pos_idx
        )
        assert torch.equal(out[0], ref[0]) and torch.equal(out[1], ref[1])
    assert seen[0] is seen[1]
    assert seen[0].shape == (MAX_REQS,) and seen[0].dtype == torch.int32
    assert not seen[0].any()


def test_unparked_rejected_takes_the_vector_form(monkeypatch):
    """A rejected tensor with nothing parked runs the vector form as is."""
    runner = make_runner()
    rng = np.random.default_rng(6)
    nt, draft_lengths = verify_rows(rng, 5)
    gf.glue_park_rejected(
        runner, torch.zeros(5, dtype=torch.int32), (nt, draft_lengths)
    )
    rejected = compute_num_rejected(nt, fit_rows(draft_lengths, 5))
    seen = []
    monkeypatch.setattr(gf, "_glue_on_tpu", lambda t: True)
    monkeypatch.setattr(
        gf, "_glue_subtract_fn", lambda: lambda *a: seen.append(a[2]) or a[:2]
    )
    ops = step_operands(rng, 5, 6)
    gf.glue_subtract(runner, ops[0], ops[1], rejected, ops[2], ops[3])
    assert len(seen) == 1 and seen[0] is rejected


@pytest.mark.parametrize(
    ("max_reqs", "paddings", "most"),
    [
        (MAX_REQS, PADDINGS, None),
        (48, [16, 32, 64, 128, 192], 24),
        (14, [16, 32, 64], None),
    ],
)
def test_warm_shapes_cover_every_shape_a_step_gives(max_reqs, paddings, most):
    """Every operand shape a step can hand the fold is in the warmup list."""
    runner = make_runner(max_reqs, paddings, most)
    seq_lens_lens, token_lens, row_counts, zeros_len = gf.glue_subtract_shapes(runner)
    assert zeros_len == max_reqs
    warmed = {(s, t, r) for s in seq_lens_lens for t in token_lens for r in row_counts}
    warmed |= {(s, t, zeros_len) for s in seq_lens_lens for t in token_lens}
    targets = [max_reqs] + ([most] if most is not None else [])
    reached = set()
    for total in range(1, paddings[-1] + 1):
        n_tok = tr._get_padded_token_len(paddings, total)
        for n_seq in targets:
            reached.add((n_seq, n_tok, max_reqs))
            for n_prev in range(1, max_reqs + 1):
                rows = tr._get_padded_num_reqs_with_upper_limit(n_prev, max_reqs)
                reached.add((n_seq, n_tok, rows))
    assert reached == warmed


def test_assemblers_park_their_rejected_vectors(monkeypatch):
    """The fold's assembler and the stock one park the verify rows with the
    rejected tensor they return; the prefill bootstrap parks it as zeros."""
    monkeypatch.setenv("VLLM_TPU_GLUE_FOLD", "1")
    rng = np.random.default_rng(7)
    n = 5
    nt, draft_lengths = verify_rows(rng, n)
    md = SimpleNamespace(
        draft_lengths=draft_lengths, draft_lengths_cpu=draft_lengths.numpy()
    )
    state = SimpleNamespace(num_reqs_list=[n], spec_decode_metadata_list=[md])
    drafts = torch.from_numpy(rng.integers(0, 1000, (n, K)).astype(np.int32))
    runner = object.__new__(tr.TPUModelRunner)
    runner.speculative_config = SimpleNamespace(num_speculative_tokens=K)
    runner.max_num_reqs = MAX_REQS
    runner._adaptive_verification = None

    rejected = compute_num_rejected(nt, fit_rows(draft_lengths, n))
    bonus = nt[:n, :1]
    runner._glue_post_extras = (nt, rejected, bonus, n)
    folded = gf.glue_assemble(runner, drafts, [nt], state)
    assert folded is not None and folded[2] is rejected
    src = gf.glue_sub_source(runner, rejected)
    assert src[0] is nt and src[1] is draft_lengths

    _chunks, _idx, stock, _counts = runner._assemble_async_spec_substitution(
        drafts, [nt], state
    )
    assert stock is not rejected and torch.equal(stock, rejected)
    src = gf.glue_sub_source(runner, stock)
    assert src[0] is nt and src[1] is draft_lengths
    assert gf.glue_sub_source(runner, rejected) is None

    sampled = torch.from_numpy(rng.integers(0, 1000, (n, 1)).astype(np.int32))
    _chunks, _idx, zeros, _counts = runner._assemble_async_prefill_bootstrap(
        drafts, [sampled], [n]
    )
    assert not zeros.any()
    assert gf.glue_sub_source(runner, zeros) is gf.GLUE_SUB_ZERO


def test_flag_off_is_inert_and_post_verify_returns_offsets(monkeypatch):
    """VLLM_TPU_GLUE_FOLD defaults off without parking state; when invoked,
    glue_post_verify returns per-row read offsets matching the stock scatter."""
    monkeypatch.delenv("VLLM_TPU_GLUE_FOLD", raising=False)
    monkeypatch.delenv("VLLM_TPU_GLUE_FOLD_CHECK", raising=False)
    assert envs.VLLM_TPU_GLUE_FOLD is False
    assert envs.VLLM_TPU_GLUE_FOLD_CHECK == 0

    rng = np.random.default_rng(8)
    n = 5
    nt, draft_lengths = verify_rows(rng, n)
    md = SimpleNamespace(
        draft_lengths=draft_lengths, draft_lengths_cpu=draft_lengths.numpy()
    )
    state = SimpleNamespace(num_reqs_list=[n], spec_decode_metadata_list=[md])
    drafts = torch.from_numpy(rng.integers(0, 1000, (n, K)).astype(np.int32))
    runner = object.__new__(tr.TPUModelRunner)
    runner.speculative_config = SimpleNamespace(num_speculative_tokens=K)
    runner.max_num_reqs = MAX_REQS
    runner._adaptive_verification = None
    runner._assemble_async_spec_substitution(drafts, [nt], state)
    assert "_glue_sub_src" not in runner.__dict__

    monkeypatch.setenv("VLLM_TPU_FUSED_READ_OFFSET_UPDATE", "1")
    post_runner = SimpleNamespace(
        scheduler_config=SimpleNamespace(async_scheduling=True),
        _is_async_drafter=True,
        mamba_slot_read_offsets=torch.zeros(16, dtype=torch.int32),
        _num_reqs_tensor=lambda k: torch.tensor(k, dtype=torch.int64),
        _scheduled_draft_counts=lambda *args: None,
    )
    slots = [torch.arange(1, nt.shape[0] + 1, dtype=torch.int32)]
    ref_buf = torch.zeros(16, dtype=torch.int32)
    ref_offsets = tr._update_read_offsets_impl(
        ref_buf, slots, nt, torch.tensor(n, dtype=torch.int64)
    )
    got_offsets = gf.glue_post_verify(post_runner, slots, nt, n, md, state)
    assert got_offsets is not None
    assert torch.equal(got_offsets, ref_offsets)
    assert torch.equal(post_runner.mamba_slot_read_offsets, ref_buf)
