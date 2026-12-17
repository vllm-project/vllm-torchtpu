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
"""TPU_DSPARK_DRAFT_GLUE_FOLD on CPU: the folded draft program builds the
same draft inputs as the separate input builder (positions from the target's
lengths instead of its token positions), the draft step reads the seq_lens it
writes into the metadata's buffer (Dynamo, functionalized), and a seeded
chunk takes the same inputs. Each with a fault control."""

from types import SimpleNamespace
from unittest import mock

import pytest
import torch

from tests.spec_decode.test_dflash import _make_proposer
from vllm_torchtpu.runner.tpu_runner_async_output import INVALID_TOKEN_ID
from vllm_torchtpu.spec_decode.dflash import DFlashProposer

K = 3  # block 4 (DFlash 1 + K)
MASK = 0


def _proposer():
    p = _make_proposer(draft_tp=1)
    p.speculative_config.num_speculative_tokens = K
    p.runner = SimpleNamespace(
        device=torch.device("cpu"),
        num_tokens_paddings=[8, 16, 32, 64],
        max_num_reqs=16,
        num_reqs_max_model_len=16,
        num_reqs_most_model_len=None,
        _dp_lockstep_enabled=lambda: False,
    )
    return p


def _target_step(seed=0, num_reqs=5, target_rows=16, bucket=64):
    """A target step of `num_reqs` requests: verify windows (1 + K tokens)
    and two prompt chunks, at consistent positions and lengths."""
    g = torch.Generator().manual_seed(seed)
    q_lens = [1 + K, 1 + K, 7, 1 + K, 2][:num_reqs]
    computed = torch.randint(10, 5000, (num_reqs,), generator=g).tolist()
    qsl = [0]
    positions = []
    for q, c in zip(q_lens, computed):
        positions += list(range(c, c + q))
        qsl.append(qsl[-1] + q)
    positions += [0] * (bucket - len(positions))
    qsl += [qsl[-1]] * (target_rows + 1 - len(qsl))
    seq_lens = [c + q for c, q in zip(computed, q_lens)] + [0] * (target_rows - num_reqs)
    rows = 8
    next_tokens = torch.full((rows, K + 1), INVALID_TOKEN_ID, dtype=torch.int32)
    draft_lengths = torch.zeros(rows, dtype=torch.int32)
    for i, q in enumerate(q_lens):
        verify = q == 1 + K
        accepted = int(torch.randint(1, K + 2, (1,), generator=g)) if verify else 1
        next_tokens[i, :accepted] = torch.randint(1, 900, (accepted,), generator=g)
        draft_lengths[i] = K if verify else 0
    return (
        next_tokens,
        torch.tensor(qsl, dtype=torch.int32),
        torch.tensor(positions, dtype=torch.int32),
        torch.tensor(seq_lens, dtype=torch.int32),
        draft_lengths,
        torch.tensor(num_reqs, dtype=torch.int32),
    )


@pytest.mark.parametrize("seed,num_reqs", [(0, 5), (1, 3), (2, 1)])
def test_fold_inputs_equal_the_input_builder(seed, num_reqs):
    p = _proposer()
    nt, qsl, pos, seq_lens, dl, n = _target_step(seed, num_reqs)
    padded_len = 32
    want = p._build_inputs_next_tokens(nt, qsl, pos, dl, n, 4, padded_len, MASK, -1)
    got = p._build_inputs_next_tokens(
        nt, qsl, None, dl, n, 4, padded_len, MASK, -1, target_seq_lens=seq_lens
    )
    for a, b in zip(got, want):
        assert torch.equal(a, b)
    # Fault control: lengths one past the positions are caught.
    bad = p._build_inputs_next_tokens(
        nt, qsl, None, dl, n, 4, padded_len, MASK, -1, target_seq_lens=seq_lens + 1
    )
    assert not torch.equal(bad[1], want[1])


# The toy draft step reads its metadata's seq_lens through a global, as the
# draft layers read the forward context.
_CTX = SimpleNamespace(seq_lens=None)


def _toy_step(self, input_ids, positions, block_size):
    seq_lens = _CTX.seq_lens
    rows = input_ids.shape[0] // block_size
    per_req = seq_lens.repeat_interleave(block_size)[: input_ids.shape[0]]
    hidden = (input_ids * 7 + positions * 3 + per_req).to(torch.float32)
    tokens = hidden.view(rows, block_size)[:, 1:].to(torch.int64) % 1000
    return tokens, hidden


class _ToyProposer(DFlashProposer):
    _dflash_forward_and_sample = _toy_step


def _toy():
    p = _proposer()
    p.__class__ = _ToyProposer
    return p


@pytest.mark.parametrize("seed,num_reqs", [(0, 5), (3, 4)])
def test_folded_program_equals_unfolded_sequence(seed, num_reqs):
    """Folded (one Dynamo program, aot_eager: functionalized buffer write)
    vs the unfolded sequence: input builder, then the draft step with the
    builder's seq_lens in the metadata. Same drafts and hidden states."""
    p = _toy()
    nt, qsl, pos, seq_lens, dl, n = _target_step(seed, num_reqs)
    dist = torch.tensor([0, 0, num_reqs], dtype=torch.int32)
    padded_len = 32
    ids, positions, draft_seq_lens = p._build_inputs_next_tokens(
        nt, qsl, pos, dl, n, 4, padded_len, MASK, -1
    )
    _CTX.seq_lens = draft_seq_lens
    want = _toy_step(p, ids, positions, 4)

    buf = torch.full((padded_len // 4,), -5, dtype=torch.int32)
    _CTX.seq_lens = buf  # the metadata, built before the call, holds the buffer
    p._fold_step_body = p._draft_step_body()
    fn = DFlashProposer._dflash_folded_forward_and_sample._torchdynamo_orig_callable
    torch._dynamo.reset()
    folded = torch.compile(fn, backend="aot_eager", fullgraph=True)
    got = folded(p, nt, qsl, seq_lens, dl, dist, buf, 4, padded_len, MASK, -1)
    for a, b in zip(got, want):
        assert torch.equal(a, b)
    assert torch.equal(buf, draft_seq_lens)

    # Fault control: metadata holding another tensor than the written buffer.
    _CTX.seq_lens = torch.full_like(buf, -5)
    torch._dynamo.reset()
    folded = torch.compile(fn, backend="aot_eager", fullgraph=True)
    bad = folded(p, nt, qsl, seq_lens, dl, dist, buf.clone(), 4, padded_len, MASK, -1)
    assert not torch.equal(bad[1], want[1])
    torch._dynamo.reset()


def test_seeded_chunk_takes_the_seed_builder_inputs():
    """A seeded chunk folded as next tokens [seed, invalid x K] with zero
    draft lengths: the seed builder's inputs on every live row."""
    p = _proposer()
    _, qsl, pos, seq_lens, _, _ = _target_step(4, 5)
    num_reqs = 5
    n = torch.tensor(num_reqs, dtype=torch.int32)
    seed = torch.tensor([11, 22, 33, 44, 55, 0, 0, 0], dtype=torch.int32)
    padded_len = 32
    want = DFlashProposer._tpu_build_dflash_inputs_seed._torchdynamo_orig_callable(
        p, seed, qsl, pos, n, 4, padded_len, MASK
    )
    chunk = SimpleNamespace(num_reqs=num_reqs, draft_lengths=None)
    p._zero_draft_lengths = mock.MagicMock(return_value=torch.zeros(8, dtype=torch.int32))
    nt, dl = p._fold_inputs(chunk, None, seed)
    got = p._build_inputs_next_tokens(
        nt, qsl, None, dl, n, 4, padded_len, MASK, INVALID_TOKEN_ID,
        target_seq_lens=seq_lens,
    )
    live = num_reqs * 4
    assert torch.equal(got[0][:live], want[0][:live])
    assert torch.equal(got[1], want[1])
    assert torch.equal(got[2], want[2])
    # Fault control: a seed shifted by one request is caught.
    nt_bad, _ = p._fold_inputs(chunk, None, torch.roll(seed, 1))
    bad = p._build_inputs_next_tokens(
        nt_bad, qsl, None, dl, n, 4, padded_len, MASK, INVALID_TOKEN_ID,
        target_seq_lens=seq_lens,
    )
    assert not torch.equal(bad[0][:live], want[0][:live])


def test_fold_pairs_cover_every_chunk_size():
    p = _proposer()
    p._max_chunk_reqs = lambda: 16
    pairs = p._fold_pairs()
    assert len(set(pairs)) == len(pairs)
    for num_reqs in range(1, 17):
        assert any(
            pd >= num_reqs * 4 and r >= num_reqs for pd, r in pairs
        ), num_reqs


def test_propose_routes_through_the_fold(monkeypatch):
    """Flag on: propose drafts through the folded step, never the input
    builder; flag off: the unfolded path, never the folded step."""
    from vllm_torchtpu import envs
    from tests.spec_decode.test_dflash import _make_chunk
    import numpy as np

    for flag in (True, False):
        monkeypatch.setattr(envs, "TPU_DSPARK_DRAFT_GLUE_FOLD", flag, raising=False)
        p = _proposer()
        p.runner.input_batch = SimpleNamespace(num_reqs=2)
        p.runner._dp_step_num_chunks = 0
        chunk = _make_chunk(2, 0, torch.device("cpu"), np.array([0, 4, 8]),
                            torch.zeros(8), seq_lens=torch.tensor([20, 30]))
        p.draft_chunks = [chunk]
        p._update_draft_kv_cache_from_target = mock.MagicMock()
        tokens = torch.tensor([[1, 2, 3], [4, 5, 6]])
        p._folded_draft_step = mock.MagicMock(return_value=(tokens, None))
        p._prepare_dflash_inputs = mock.MagicMock(
            return_value=(torch.zeros(8, dtype=torch.int32),) * 2
            + (torch.zeros(2, dtype=torch.int32),)
        )
        p._build_draft_attn_metadata = mock.MagicMock(return_value={})
        p._dflash_forward_and_sample = mock.MagicMock(return_value=(tokens, None))
        p.runner.mesh = None
        p.runner._dp_num_tokens_across_dp = lambda n: None
        monkeypatch.setattr(
            "vllm_torchtpu.spec_decode.dflash.set_forward_context",
            lambda *a, **k: __import__("contextlib").nullcontext(),
        )
        monkeypatch.setattr(
            "vllm_torchtpu.spec_decode.dflash.set_vllm_model_wrapper_context",
            lambda *a, **k: __import__("contextlib").nullcontext(),
        )
        nt = torch.zeros((2, K + 1), dtype=torch.int32)
        out = p.propose(None, [], None, None, return_device=True,
                        next_tokens_per_chunk=[nt])
        assert torch.equal(out[0], tokens)
        assert p._folded_draft_step.called == flag
        assert p._prepare_dflash_inputs.called == (not flag)


@pytest.mark.parametrize("fold", [True, False])
@pytest.mark.parametrize("defer", [True, False])
def test_deferred_kv_writeback_runs_before_the_draft_program(monkeypatch, fold, defer):
    """TPU_HOST_DFLASH_DEFER_KV_WRITEBACK: the context-KV write-back that the
    lean wrapper leaves pending runs after the draft host prep and before the
    draft program (folded) / input build (unfolded); flag off: at once."""
    import contextlib

    import numpy as np

    from tests.spec_decode.test_dflash import _make_chunk
    from vllm_torchtpu import envs
    from vllm_torchtpu.runner import aot_fast_path as fp

    monkeypatch.setattr(envs, "TPU_DSPARK_DRAFT_GLUE_FOLD", fold, raising=False)
    monkeypatch.setenv("TPU_HOST_DFLASH_DEFER_KV_WRITEBACK", "1" if defer else "0")
    events = []
    dst, src = torch.zeros(4), torch.ones(4)

    def kv_update(chunk):
        # What the lean wrapper does with a context-KV call's write-back.
        pending = getattr(fp._DEFER, "pending", None)
        if pending is not None:
            pending.append(([dst], [src]))
        else:
            dst.copy_(src)
        events.append(("kv", float(dst.sum())))

    p = _proposer()
    p.runner.input_batch = SimpleNamespace(num_reqs=2)
    p.runner._dp_step_num_chunks = 0
    chunk = _make_chunk(2, 0, torch.device("cpu"), np.array([0, 4, 8]),
                        torch.zeros(8), seq_lens=torch.tensor([20, 30]))
    p.draft_chunks = [chunk]
    p._update_draft_kv_cache_from_target = kv_update
    tokens = torch.tensor([[1, 2, 3], [4, 5, 6]])
    p.fused_draft_host_prep = lambda c, bs: events.append(("prep", float(dst.sum()))) or (8, None, {})
    p.fold_contexts = lambda md, pl: contextlib.nullcontext()
    p._fold_inputs = lambda c, nt, seed: (nt, torch.zeros(2, dtype=torch.int32))
    p._compiled_call = lambda name, *a: events.append(("draft", float(dst.sum()))) or (tokens, None)
    p._observe_draft_aux = lambda *a: None

    def prepare(*a, **k):
        events.append(("inputs", float(dst.sum())))
        return (torch.zeros(8, dtype=torch.int32),) * 2 + (torch.zeros(2, dtype=torch.int32),)

    p._prepare_dflash_inputs = prepare
    p._build_draft_attn_metadata = mock.MagicMock(return_value={})
    p._dflash_forward_and_sample = lambda *a: events.append(("draft", float(dst.sum()))) or (tokens, None)
    p.runner.mesh = None
    p.runner._dp_num_tokens_across_dp = lambda n: None
    monkeypatch.setattr("vllm_torchtpu.spec_decode.dflash.set_forward_context",
                        lambda *a, **k: contextlib.nullcontext())
    monkeypatch.setattr("vllm_torchtpu.spec_decode.dflash.set_vllm_model_wrapper_context",
                        lambda *a, **k: contextlib.nullcontext())
    nt = torch.zeros((2, K + 1), dtype=torch.int32)
    out = p.propose(None, [], None, None, return_device=True, next_tokens_per_chunk=[nt])
    assert torch.equal(out[0], tokens)
    assert float(dst.sum()) == 4.0  # written either way
    seen = dict(events)
    assert seen["draft"] == 4.0  # the draft program sees the written caches
    if fold:
        # Host prep ran before the write-back only when deferred.
        assert seen["prep"] == (0.0 if defer else 4.0)
    else:
        assert seen["inputs"] == 4.0
    assert seen["kv"] == (0.0 if defer else 4.0)
    assert p.__dict__.get("_pending_kv_writeback") is None
