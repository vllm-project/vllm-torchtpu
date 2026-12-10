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
"""Two-pass MTP draft step 0 (a step 0 with more rows than its loop bucket).

CPU tests of the proposer side: when the two-pass path is taken, the narrowed
pass-2 metadata, and that a propose with the flag on leaves the same draft
tokens, KV / indexer-K caches and IndexShare rows as the single full pass.
The draft is a toy that keeps the property the argument rests on: rows couple
only through a causal read of caches every row writes first.
"""

import contextlib
import dataclasses
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest
import torch

import vllm_torchtpu.spec_decode.eagle3 as e3
from vllm_torchtpu import envs
from vllm_torchtpu.layers.core.attention_metadata import AttentionMetadata
from vllm_torchtpu.spec_decode.eagle3 import DraftChunkInputs, Eagle3Proposer

DRAFT_LAYER = "model.layers.78.mtp_block.self_attn.attn"
HIDDEN = 4
VOCAB = 32
TOPK = 2


def _make_proposer(method: str = "mtp") -> Eagle3Proposer:
    speculative_config = SimpleNamespace(
        draft_tensor_parallel_size=1, method=method, draft_model_config=None
    )
    vllm_config = SimpleNamespace(
        speculative_config=speculative_config,
        parallel_config=SimpleNamespace(tensor_parallel_size=1),
    )
    return Eagle3Proposer(
        runner=mock.MagicMock(_pcp_enabled=False, _mtp_enabled=method == "mtp"),
        vllm_config=vllm_config,
    )


# ---------------------------------------------------------------------------
# Gating
# ---------------------------------------------------------------------------


def _gating_proposer(monkeypatch, *, min_tokens=8, lockstep=False, target_md=True):
    proposer = _make_proposer()
    proposer._mtp_kv_only_model = object()
    proposer._mtp_kv_only_min_tokens = min_tokens
    proposer._dp_lockstep_sharded = lambda: lockstep
    proposer._target_draft_attn_metadata = lambda chunk: (
        {DRAFT_LAYER: object()} if target_md else None
    )
    return proposer


@pytest.mark.parametrize(
    "kwargs, num_tokens, num_rows, expected",
    [
        ({}, 16, 4, True),
        ({}, 8, 4, True),  # exactly the gate
        ({}, 7, 4, False),  # below the gate
        ({"min_tokens": 4}, 4, 4, False),  # nothing to drop: T == p
        ({"min_tokens": 0}, 4096, 16, False),  # pass 1 not built
        ({"lockstep": True}, 16, 4, False),  # EP-DP dummy replay
        ({"target_md": False}, 16, 4, False),  # dummy chunk / no target md
    ],
)
def test_use_kv_only_two_pass_gate(monkeypatch, kwargs, num_tokens, num_rows, expected):
    proposer = _gating_proposer(monkeypatch, **kwargs)
    assert proposer._use_kv_only_two_pass(object(), num_tokens, num_rows) is expected


def test_use_kv_only_two_pass_needs_the_program(monkeypatch):
    proposer = _gating_proposer(monkeypatch)
    proposer._mtp_kv_only_model = None
    assert proposer._use_kv_only_two_pass(object(), 4096, 16) is False


def _build_proposer(monkeypatch, *, method="mtp"):
    proposer = _make_proposer(method)
    proposer.draft_model = object()
    proposer.draft_vllm_config = object()
    proposer.runner = SimpleNamespace(
        _pcp_enabled=False,
        mesh=object(),
        _dp_lockstep_enabled=lambda: False,
        # Loop buckets up to 32 (max_num_reqs 32).
        num_tokens_paddings=[16, 32, 64, 128, 1024, 4096],
        max_num_reqs=32,
    )
    proposer._draft_attn_layer_names = {"mtp.attn", "mtp.indexer.k_cache"}
    return proposer


def _record_logs(monkeypatch):
    logs = []
    for level in ("info", "warning"):
        monkeypatch.setattr(
            e3.logger,
            level,
            lambda msg, *args, _level=level, **kw: logs.append((_level, msg % args)),
        )
    return logs


def _patch_builder(monkeypatch, reason=None, raises=False):
    import vllm_torchtpu.spec_decode.mtp_kv_only as kv_only

    built = []

    class _FakeModel:
        def __init__(self, **kwargs):
            if raises:
                raise RuntimeError("boom")
            built.append(kwargs)

        def cache_layer_names(self):
            return ("mtp.attn", "mtp.indexer.k_cache")

    monkeypatch.setattr(kv_only, "kv_only_unsupported_reason", lambda mtp: reason)
    monkeypatch.setattr(kv_only, "MtpKvOnlyModel", _FakeModel)
    for name in ("set_model_tag", "set_vllm_model_wrapper_context"):
        monkeypatch.setattr(e3, name, lambda *a, **k: contextlib.nullcontext())
    monkeypatch.setattr(
        e3, "set_current_vllm_config", lambda *a, **k: contextlib.nullcontext()
    )
    return built


def test_build_kv_only_model_builds_without_a_switch(monkeypatch):
    """Pass 1 is built for every draft that qualifies; no environment word."""
    proposer = _build_proposer(monkeypatch)
    built = _patch_builder(monkeypatch)
    proposer._build_mtp_kv_only_model()
    assert proposer._mtp_kv_only_model is not None
    assert len(built) == 1
    assert not hasattr(envs, "TPU_MTP_PREFILL_KV_ONLY_MIN_TOKENS")


def test_build_kv_only_model_builds_with_draft_config_and_own_prefix(monkeypatch):
    proposer = _build_proposer(monkeypatch)
    built = _patch_builder(monkeypatch)
    logs = _record_logs(monkeypatch)
    proposer._build_mtp_kv_only_model()
    assert proposer._mtp_kv_only_model is not None
    # One above the largest loop bucket (32 for max_num_reqs 32).
    assert proposer._mtp_kv_only_min_tokens == 33
    assert [lvl for lvl, _ in logs] == ["info"]
    assert ">= 33 tokens" in logs[0][1]
    (kwargs,) = built
    assert kwargs["vllm_config"] is proposer.draft_vllm_config
    assert kwargs["mtp"] is proposer.draft_model
    assert kwargs["mesh"] is proposer.runner.mesh
    assert kwargs["prefix"] == "mtp_prefill_kv_only"


def test_two_pass_gate_is_the_step_shape(monkeypatch):
    """A step 0 no larger than the largest loop bucket keeps the single pass
    (the warmup's single-request specs at those sizes warm the draft at
    p = T); above it, any step with more rows than its loop bucket splits."""
    proposer = _build_proposer(monkeypatch)
    _patch_builder(monkeypatch)
    proposer._build_mtp_kv_only_model()
    proposer._dp_lockstep_sharded = lambda: False
    proposer._target_draft_attn_metadata = lambda chunk: {DRAFT_LAYER: object()}
    assert proposer._use_kv_only_two_pass(object(), 32, 1) is False
    assert proposer._use_kv_only_two_pass(object(), 64, 1) is True
    assert proposer._use_kv_only_two_pass(object(), 64, 64) is False


@pytest.mark.parametrize(
    "setup",
    [
        "eagle3",
        "kv_shared",
        "pcp",
        "lockstep",
        "unsupported",
        "build_fails",
        "not_draft_layers",
    ],
)
def test_build_kv_only_model_refusals_keep_the_single_pass(monkeypatch, setup):
    proposer = _build_proposer(
        monkeypatch, method="eagle3" if setup == "eagle3" else "mtp"
    )
    built = _patch_builder(
        monkeypatch,
        reason="not DSA" if setup == "unsupported" else None,
        raises=setup == "build_fails",
    )
    if setup == "kv_shared":
        proposer._draft_kv_shared = True
    if setup == "pcp":
        proposer.runner._pcp_enabled = True
    if setup == "lockstep":
        proposer._dp_lockstep_sharded = lambda: True
    logs = _record_logs(monkeypatch)
    if setup == "not_draft_layers":
        # The indexer cache is not among the draft's attention layers, so the
        # step-0 metadata pass 1 reads would not carry it.
        proposer._draft_attn_layer_names = {"mtp.attn"}
    proposer._build_mtp_kv_only_model()
    assert proposer._mtp_kv_only_model is None
    assert proposer._mtp_kv_only_min_tokens == 0
    if setup != "not_draft_layers":
        assert built == []
    # The log says why, and never claims the two-pass step 0 is active.
    assert "keeps the single full pass" in logs[-1][1]
    assert not any("runs a KV-only pass" in msg for _, msg in logs)
    if setup == "lockstep":
        assert "EP-DP lockstep" in logs[-1][1]


# ---------------------------------------------------------------------------
# Pass-2 metadata
# ---------------------------------------------------------------------------


def _ctx(seq_lens, qsl, num_reqs, knr):
    seq = np.zeros(knr, dtype=np.int32)
    seq[: len(seq_lens)] = seq_lens
    qsl_full = np.full(knr + 1, qsl[-1], dtype=np.int32)
    qsl_full[: len(qsl)] = qsl
    return SimpleNamespace(
        use_max_model_len=True,
        seq_lens=torch.from_numpy(seq),
        query_start_loc=torch.from_numpy(qsl_full),
        request_distribution=torch.tensor([0, num_reqs, num_reqs], dtype=torch.int32),
        position_ids_override=None,
    )


@pytest.mark.parametrize("async_rejected", [False, True])
def test_pass2_attn_metadata_is_one_query_per_request(async_rejected):
    proposer = _make_proposer()
    knr = 6
    proposer.runner = SimpleNamespace(
        num_reqs_max_model_len=knr, num_reqs_most_model_len=None, device="cpu"
    )
    chunk = SimpleNamespace(
        num_reqs=3, attn_ctx=_ctx([10, 6, 8], [0, 4, 10, 15], 3, knr)
    )
    md = AttentionMetadata(
        input_positions=torch.zeros(16, dtype=torch.int32),
        block_tables=torch.arange(12, dtype=torch.int32),
        seq_lens=chunk.attn_ctx.seq_lens,
        query_start_loc=chunk.attn_ctx.query_start_loc,
        request_distribution=chunk.attn_ctx.request_distribution,
    )
    other = AttentionMetadata(input_positions=torch.zeros(16, dtype=torch.int32))
    target_md = {"a": md, "b": md, "c": other}
    rejected = np.array([2, 0, 0], dtype=np.int32)
    if async_rejected:
        rejected = torch.from_numpy(rejected)

    loop_inputs = proposer._chunk_loop_inputs(chunk, rejected)
    out = proposer._pass2_attn_metadata(chunk, target_md, rejected, loop_inputs)

    assert out["a"] is out["b"]  # shared metadata stays shared
    new = out["a"]
    assert new.block_tables is md.block_tables
    assert new.seq_lens.tolist() == [8, 6, 8, 0, 0, 0]
    assert new.query_start_loc.tolist() == [0, 1, 2, 3, 3, 3, 3]
    assert new.request_distribution.tolist() == [3, 3, 3]
    # The loop steps reuse the same query starts and distribution.
    assert new.query_start_loc is loop_inputs[1]
    assert new.request_distribution is loop_inputs[2]
    # The target's own metadata is untouched.
    assert md.seq_lens is chunk.attn_ctx.seq_lens
    assert md.query_start_loc is chunk.attn_ctx.query_start_loc


def test_save_topk_snapshots_the_front_rows():
    proposer = _make_proposer()
    buf = torch.arange(24, dtype=torch.int32).reshape(6, 4)
    proposer._mtp_topk_buffers = [buf]
    (saved,) = proposer._mtp_save_topk(2)
    assert torch.equal(saved, buf[:2])
    buf.zero_()
    assert saved.sum() > 0  # a copy, not a view


# ---------------------------------------------------------------------------
# Flag on == flag off, on a toy draft
# ---------------------------------------------------------------------------


class _ToyWorld:
    """Per-request caches indexed by absolute position, plus the shared top-k
    table. `write` and `attend` are the only row couplings, as in the MTP
    layer (KV + indexer-K writes, causal sparse attention over them)."""

    def __init__(self, num_reqs: int, max_len: int, prefix_lens):
        g = torch.Generator().manual_seed(0)
        self.kv = torch.zeros(num_reqs, max_len, HIDDEN)
        self.idx = torch.zeros(num_reqs, max_len)
        for r, n in enumerate(prefix_lens):
            self.kv[r, :n] = torch.randn(n, HIDDEN, generator=g)
            self.idx[r, :n] = torch.randn(n, generator=g)
        self.topk_buf = torch.full((32, TOPK), -1, dtype=torch.int32)
        self.md = None
        self.skip_topk = False
        self.step0_rows_seen: list[int] = []
        self.kv_only_rows_seen: list[int] = []

    def rows(self, num_tokens: int, positions: torch.Tensor):
        """(row, request, position) of every row the metadata places."""
        (md,) = {id(m): m for m in self.md.values()}.values()
        qsl = md.query_start_loc.tolist()
        seq_lens = md.seq_lens.tolist()
        num_reqs = int(md.request_distribution[2])
        # The toy's "block table": entry r * PAGES_PER_REQ is request r's
        # batch-wide id, i.e. which cache rows it owns.
        owners = md.block_tables.tolist()
        out = []
        for t in range(num_tokens):
            r = next((r for r in range(num_reqs) if qsl[r] <= t < qsl[r + 1]), None)
            if r is None:
                continue
            pos = seq_lens[r] - (qsl[r + 1] - qsl[r]) + (t - qsl[r])
            # The metadata and the row's own position agree.
            assert pos == int(positions[t]), (t, r, pos, int(positions[t]))
            out.append((t, owners[r * PAGES_PER_REQ], pos))
        return out

    def write(self, input_ids, positions, hidden):
        placed = self.rows(input_ids.shape[0], positions)
        for t, r, pos in placed:
            self.kv[r, pos] = hidden[t] * 0.5 + input_ids[t] * 0.01 + pos * 0.001
            self.idx[r, pos] = hidden[t].sum() + input_ids[t] * 0.1
        return placed

    def forward(self, input_ids, positions, hidden_states, spec_step_idx=0):
        placed = self.write(input_ids, positions, hidden_states)
        out = hidden_states.clone()
        for t, r, pos in placed:
            if self.skip_topk:
                sel = self.topk_buf[t]
            else:
                scores = self.idx[r, : pos + 1]
                k = min(TOPK, pos + 1)
                sel = torch.full((TOPK,), -1, dtype=torch.int32)
                sel[:k] = torch.topk(scores, k).indices.to(torch.int32)
                self.topk_buf[t] = sel
            valid = sel[sel >= 0].long()
            out[t] = (
                hidden_states[t] * 0.9
                + self.kv[r, : pos + 1].mean(dim=0) * 0.3
                + self.kv[r, valid].sum(dim=0) * 0.2
            )
        if spec_step_idx == 0 and not self.skip_topk:
            self.step0_rows_seen.append(input_ids.shape[0])
        return out, out * 2.0


class _ToyMtpModel:
    def __init__(self, world):
        self.world = world

    def set_skip_topk(self, skip):
        self.world.skip_topk = skip

    def compact_topk_indices(self, slot_ids):
        buf = self.world.topk_buf
        buf[: slot_ids.numel()] = buf[slot_ids]


class _ToyDraft:
    def __init__(self, world):
        self.world = world
        self.model = _ToyMtpModel(world)
        g = torch.Generator().manual_seed(1)
        self.head = torch.randn(HIDDEN, VOCAB, generator=g)

    def __call__(self, *, input_ids, positions, hidden_states, spec_step_idx):
        return self.world.forward(input_ids, positions, hidden_states, spec_step_idx)

    def compute_logits(self, hidden):
        return hidden @ self.head


class _ToyLoopProgram:
    """IndexShare's loop-step program: the same forward, run with the
    indexer off (it reads the saved top-k rows)."""

    def __init__(self, world):
        self.world = world

    def __call__(self, *, input_ids, positions, hidden_states, spec_step_idx):
        assert self.world.skip_topk
        return self.world.forward(input_ids, positions, hidden_states, spec_step_idx)


class _ToyFusedLoop:
    """The fused IndexShare program: draft steps 1..K-1 of one chunk in one
    call, indexer off (it reads the rows restored before it), bumping the
    loop metadata's seq_lens in place between steps."""

    def __init__(self, world, proposer, num_steps):
        self.world = world
        self.proposer = proposer
        self.num_steps = num_steps
        self.calls = 0

    def __call__(self, input_ids, positions, hidden_states, seq_lens):
        assert self.world.skip_topk
        self.calls += 1
        tokens = []
        for step in range(1, self.num_steps + 1):
            last_hidden, hidden_states = self.world.forward(
                input_ids, positions, hidden_states, spec_step_idx=step
            )
            input_ids = self.proposer._draft_propose_token(last_hidden)
            tokens.append(input_ids)
            positions = positions + 1
            seq_lens.add_(1)
        return tuple(tokens)


class _ToyFusedDraft:
    """The fused draft program: a two-pass chunk's draft steps 0..K-1 in one
    call, under the pass-2 metadata, bumping its seq_lens in place before each
    later step. It sets skip_topk itself (off at step 0, on after it), as
    `_MtpFusedLoop` does while it traces, so step 0's top-k rows are the rows
    the later steps read."""

    def __init__(self, world, proposer, num_steps, from_fusion=False):
        self.world = world
        self.proposer = proposer
        self.num_steps = num_steps
        # Step 0's hidden_states is the KV-only pass's fused rows.
        self.from_fusion = from_fusion
        self.calls = 0

    def __call__(self, input_ids, positions, hidden_states, seq_lens):
        self.calls += 1
        tokens = []
        if self.from_fusion:
            hidden_states = hidden_states / FUSE
        for step in range(self.num_steps):
            if step > 0:
                positions = positions + 1
                seq_lens.add_(1)
            self.world.skip_topk = step > 0
            last_hidden, hidden_states = self.world.forward(
                input_ids, positions, hidden_states, spec_step_idx=step
            )
            input_ids = self.proposer._draft_propose_token(last_hidden)
            tokens.append(input_ids)
        return tuple(tokens)


# The toy's "fusion" (embedding + eh_proj): a scale the toy layer undoes, so a
# step 0 handed the target rows in place of the fused rows drafts differently.
FUSE = 1.5


class _ToyKvOnly:
    def __init__(self, world):
        self.world = world
        self.calls = 0

    def __call__(self, input_ids, positions, hidden_states):
        self.calls += 1
        placed = self.world.write(input_ids, positions, hidden_states)
        self.world.kv_only_rows_seen.append(len(placed))
        return hidden_states, hidden_states * FUSE

    def cache_layer_names(self):
        return DRAFT_LAYER, DRAFT_LAYER


class _ToyFoldDraft:
    """The fused draft with the KV-only pass inside (`kv_rows`): under the
    pass-2 metadata of the forward context it writes every row with the rows
    metadata it is handed, fuses them, gathers the drafting rows and runs the
    steps of the fused rows program."""

    def __init__(self, world, proposer, num_steps):
        self.world = world
        self.steps = _ToyFusedDraft(world, proposer, num_steps, from_fusion=True)
        self.calls = 0

    def __call__(
        self,
        input_ids,
        positions,
        hidden_states,
        seq_lens,
        *,
        gather_indices,
        rows_seq_lens,
        rows_query_start_loc,
        rows_idx_seq_lens,
        rows_idx_query_start_loc,
    ):
        self.calls += 1
        step_md = self.world.md
        self.world.md = {
            name: dataclasses.replace(
                md, seq_lens=rows_seq_lens, query_start_loc=rows_query_start_loc
            )
            for name, md in step_md.items()
        }
        try:
            placed = self.world.write(input_ids, positions, hidden_states)
        finally:
            self.world.md = step_md
        self.world.kv_only_rows_seen.append(len(placed))
        fused = hidden_states * FUSE
        return self.steps(
            input_ids.index_select(0, gather_indices),
            positions.index_select(0, gather_indices),
            fused.index_select(0, gather_indices),
            seq_lens,
        )


class _Req:
    def __init__(self, tokens, num_computed):
        self.tokens = tokens
        self.num_computed_tokens = num_computed

    def get_token_id(self, i):
        return self.tokens[i]


PAGES_PER_REQ = 4
KNR = 4
GATE = 9


@dataclasses.dataclass
class _ReqSpec:
    rid: str
    context: int
    q_len: int
    rejected: int = 0
    # Sync: the sampled tokens; async: the rejection-sampler row.
    sampled: tuple = ()
    async_row: tuple = (0, -1, -1, -1)
    num_drafts: int = 0
    discard: bool = False


# Chunk 0 (16 padded tokens, at the gate or above -> two-pass), K = 3:
#   r0 verify: context 6, 1 + K = 4 tokens (positions 6..9), 2 drafts rejected;
#   r1 prefill whose prompt completes: 6 tokens (positions 0..5);
#   r2 intermediate prefill chunk: 5 tokens (positions 3..7), discarded.
_CHUNK0 = [
    _ReqSpec("r0", 6, 4, 2, (11, 12), (11, 12, -1, -1), 3),
    _ReqSpec("r1", 0, 6, 0, (13,), (13, -1, -1, -1)),
    _ReqSpec("r2", 3, 5, discard=True),
]
# Chunk 1 (8 tokens, below the gate -> single pass): two verify requests.
_CHUNK1 = [
    _ReqSpec("r3", 4, 4, 1, (21, 22, 23), (21, 22, 23, -1), 3),
    _ReqSpec("r4", 2, 4, 0, (31, 32, 33, 34), (31, 32, 33, 34), 3),
]


def _chunk(specs, start, padded):
    num_reqs = len(specs)
    q_lens = [sp.q_len for sp in specs]
    qsl = np.concatenate([[0], np.cumsum(q_lens)]).astype(np.int32)
    seq_lens = [sp.context + sp.q_len for sp in specs]
    positions = np.zeros(padded, dtype=np.int32)
    for r, sp in enumerate(specs):
        positions[qsl[r] : qsl[r + 1]] = np.arange(sp.context, seq_lens[r])
    real = int(qsl[-1])
    input_ids = np.zeros(padded, dtype=np.int32)
    input_ids[:real] = (np.arange(real) + 5 * start) % 7 + 3
    g = torch.Generator().manual_seed(2 + start)
    hidden = torch.randn(padded, HIDDEN, generator=g)
    owners = np.zeros(KNR * PAGES_PER_REQ, dtype=np.int32)
    owners[: num_reqs * PAGES_PER_REQ : PAGES_PER_REQ] = np.arange(
        start, start + num_reqs
    )
    md = AttentionMetadata(
        input_positions=torch.from_numpy(positions),
        block_tables=torch.from_numpy(owners),
        seq_lens=torch.tensor(seq_lens + [0] * (KNR - num_reqs), dtype=torch.int32),
        query_start_loc=torch.tensor(
            list(qsl) + [qsl[-1]] * (KNR - num_reqs), dtype=torch.int32
        ),
        request_distribution=torch.tensor([0, num_reqs, num_reqs], dtype=torch.int32),
    )
    attn_ctx = SimpleNamespace(
        use_max_model_len=True,
        seq_lens=md.seq_lens,
        query_start_loc=md.query_start_loc,
        request_distribution=md.request_distribution,
        position_ids_override=None,
    )
    return DraftChunkInputs(
        input_ids=torch.from_numpy(input_ids),
        position_ids=torch.from_numpy(positions),
        query_start_loc_np=qsl,
        attn_ctx=attn_ctx,
        start_index=start,
        num_reqs=num_reqs,
        aux_hidden_states=[],
        hidden_states=hidden,
        attn_metadata={DRAFT_LAYER: md, "target.attn": md},
        draft_lengths=torch.tensor([sp.num_drafts for sp in specs], dtype=torch.int32),
    )


def _scenario(mode: str, num_chunks: int):
    chunk_specs = [_CHUNK0, _CHUNK1][:num_chunks]
    specs = [sp for cs in chunk_specs for sp in cs]
    chunks, start = [], 0
    for cs, padded in zip(chunk_specs, (16, 8)):
        chunks.append(_chunk(cs, start, padded))
        start += len(cs)
    requests = {
        sp.rid: _Req(list(range(100, 120)), sp.context) for sp in specs if sp.discard
    }
    kwargs = dict(
        discard_sampled_tokens_req_indices=[
            i for i, sp in enumerate(specs) if sp.discard
        ],
        scheduler_output=SimpleNamespace(
            num_scheduled_tokens={sp.rid: sp.q_len for sp in specs},
            scheduled_spec_decode_tokens={},
        ),
    )
    if mode == "sync":
        kwargs.update(
            sampled_token_ids=[list(sp.sampled) for sp in specs],
            num_rejected_tokens_np=np.array(
                [sp.rejected for sp in specs], dtype=np.int32
            ),
        )
    else:
        # The rejection-sampler rows that give the same seeds and rejections.
        kwargs.update(
            sampled_token_ids=None,
            num_rejected_tokens_np=None,
            next_tokens_per_chunk=[
                torch.tensor([sp.async_row for sp in cs], dtype=torch.int32)
                for cs in chunk_specs
            ],
            return_device=True,
        )
    return chunks, requests, kwargs, [sp.context for sp in specs], specs


# Eagle3Proposer's @torch.compile(backend="tpu") helpers that propose() calls.
_COMPILED_DRAFT_HELPERS = (
    "_draft_seed_input_ids",
    "_draft_combine_hidden_states",
    "_draft_gather_carries",
    "_draft_gather_rows",
    "_draft_propose_token",
)


def _eager_body(method):
    """The Python body under `_static_shape_args(torch.compile(...)(fn))`
    (idempotent: `_run` runs twice per test)."""
    compiled = getattr(method, "__wrapped__", method)
    return getattr(compiled, "_torchdynamo_orig_callable", compiled)


def _run(
    monkeypatch,
    *,
    two_pass: bool,
    mode: str,
    num_chunks: int = 1,
    topk_inplace: bool = True,
    fused: bool = False,
    fused_draft: bool = False,
    fused_rows: bool = False,
    mk_trim: bool = False,
    own_paddings: bool = True,
    fold: bool = False,
    fold_warm: bool = False,
    fold_sizes: frozenset = frozenset({4}),
):
    import torch._dynamo

    from vllm_torchtpu.kernels import partial_kv_update

    torch._dynamo.reset()
    # propose() runs its small helpers in @torch.compile(backend="tpu")
    # regions, which need a TPU device; on the CPU lane run their bodies
    # eagerly (the TPU equality run covers the compiled path).
    for name in _COMPILED_DRAFT_HELPERS:
        if not hasattr(e3.Eagle3Proposer, name):
            continue
        monkeypatch.setattr(
            e3.Eagle3Proposer, name, _eager_body(getattr(e3.Eagle3Proposer, name))
        )
    # TPU_MTP_TOPK_INPLACE: snapshot by gather, restore in place. The Pallas
    # scatter is TPU-only; index_copy_ writes the same rows.
    monkeypatch.setattr(envs, "TPU_MTP_TOPK_INPLACE", topk_inplace)
    monkeypatch.setattr(
        partial_kv_update,
        "pallas_index_copy_",
        lambda buf, ids, rows: buf.index_copy_(0, ids.long(), rows),
    )
    chunks, requests, kwargs, prefix_lens, specs = _scenario(mode, num_chunks)
    world = _ToyWorld(len(specs), 24, prefix_lens)
    K = 3

    proposer = _make_proposer()
    proposer.speculative_config.num_speculative_tokens = K
    proposer.draft_vllm_config = object()
    proposer.runner = SimpleNamespace(
        input_batch=SimpleNamespace(
            num_reqs=len(specs), req_ids=[sp.rid for sp in specs]
        ),
        requests=requests,
        device=torch.device("cpu"),
        num_tokens_paddings=[16, 32] if mk_trim else [4, 8, 16, 32],
        # The decode megakernel adapter's trim (MkEngine.dropped_paddings):
        # the target pads to its 16-row bucket, the drafter keeps 4 and 8.
        _mk_engine=SimpleNamespace(dropped_paddings=[4, 8]) if mk_trim else None,
        max_num_reqs=4,
        num_reqs_max_model_len=KNR,
        num_reqs_most_model_len=None,
        uses_mrope=False,
        mesh=object(),
        _dp_lockstep_enabled=lambda: False,
        _dp_num_tokens_across_dp=lambda n: n,
        _has_mamba_state=False,
        _unified_kv_layout=False,
        # TPU_H2D_REUSE_STEADY's upload (no reuse here: a plain copy).
        _upload_unless_unchanged=lambda slot, host, device=None: host.to("cpu"),
    )
    proposer._draft_attn_layer_names = {DRAFT_LAYER}
    proposer.draft_model = _ToyDraft(world)
    proposer.draft_chunks = chunks
    # IndexShare, on the toy's shared top-k table.
    proposer._share_mtp_indices = True
    proposer._mtp_topk_buffers = [world.topk_buf]
    proposer._mtp_loop_model = _ToyLoopProgram(world)
    proposer._mtp_loop_model_warm = True
    fused_loop = _ToyFusedLoop(world, proposer, K - 1)
    if fused:
        # VLLM_TPU_MTP_FUSED_INDEXSHARE: steps 1..K-1 in one program, fed each
        # chunk's saved step-0 rows.
        proposer._mtp_fused_loop = fused_loop
        proposer._mtp_fused_indexshare = True
        proposer._mtp_fused_loop_sizes = None
        proposer._mtp_fused_loop_warm = False

    kv_only = _ToyKvOnly(world)
    proposer._mtp_kv_only_model = kv_only if two_pass else None
    proposer._mtp_kv_only_min_tokens = GATE if two_pass else 0
    proposer._draft_own_paddings_on = own_paddings
    fused_draft_program = _ToyFusedDraft(world, proposer, K)
    fused_rows_program = _ToyFusedDraft(world, proposer, K, from_fusion=True)
    if fused_draft:
        # A two-pass chunk's steps 0..K-1 in one program.
        proposer._mtp_fused_draft = fused_draft_program
        proposer._mtp_fused_draft_sizes = None
        proposer._mtp_fused_draft_warm = False
        # Step 0 from the KV-only pass's fused rows.
        proposer._mtp_fused_draft_rows = fused_rows_program
        proposer._mtp_fused_draft_rows_warm = False
        proposer._mtp_fused_rows_on = fused_rows
    fold_program = _ToyFoldDraft(world, proposer, K)
    proposer._mtp_fused_draft_fold = {}
    proposer._mtp_fused_draft_fold_warm = set()
    if fold:
        # Chunk 0 (16 rows, 3 requests at p = 4) has a fold program.
        proposer._mtp_fused_draft_fold = {16: (fold_program, fold_sizes)}
        if fold_warm:
            proposer._mtp_fused_draft_fold_warm = {16}

    @contextlib.contextmanager
    def fake_forward_context(attn_metadata, *_a, **_k):
        world.md = attn_metadata
        yield

    monkeypatch.setattr(e3, "set_forward_context", fake_forward_context)
    for name in ("set_model_tag", "set_vllm_model_wrapper_context"):
        monkeypatch.setattr(e3, name, lambda *a, **k: contextlib.nullcontext())

    drafts = proposer.propose(**kwargs)
    if isinstance(drafts, torch.Tensor):
        drafts = drafts.tolist()
    return SimpleNamespace(
        drafts=drafts,
        world=world,
        kv_only_calls=kv_only.calls,
        fused_calls=fused_loop.calls,
        fused_draft_calls=fused_draft_program.calls,
        fused_rows_calls=fused_rows_program.calls,
        fold_calls=fold_program.calls,
    )


@pytest.mark.parametrize("fused", [False, True], ids=["separate", "fused_indexshare"])
@pytest.mark.parametrize("topk_inplace", [True, False], ids=["inplace", "copy"])
@pytest.mark.parametrize("num_chunks", [1, 2])
@pytest.mark.parametrize("mode", ["sync", "async"])
def test_two_pass_step0_matches_the_single_pass(
    monkeypatch, mode, num_chunks, topk_inplace, fused
):
    opts = dict(mode=mode, num_chunks=num_chunks, topk_inplace=topk_inplace)
    ref = _run(monkeypatch, two_pass=False, fused=fused, **opts)
    new = _run(monkeypatch, two_pass=True, fused=fused, **opts)
    if fused:
        # Steps 1..K-1 ran in the program for every chunk (the first call
        # runs it twice: trace, then compiled).
        assert ref.fused_calls == new.fused_calls == num_chunks + 1
        # And match the separate per-step loop.
        sep = _run(monkeypatch, two_pass=False, fused=False, **opts)
        assert new.drafts == sep.drafts
        assert torch.equal(new.world.kv, sep.world.kv)

    # The paths actually differ: one full step 0 on all 16 rows vs a KV-only
    # pass over the 15 real rows and a full pass on p = 4 rows. A second
    # chunk (8 tokens) is below the gate and keeps the single pass.
    assert ref.kv_only_calls == 0
    assert ref.world.step0_rows_seen == [16, 8][:num_chunks]
    assert new.kv_only_calls == 1
    assert new.world.kv_only_rows_seen == [15]
    assert new.world.step0_rows_seen == [4, 8][:num_chunks]

    assert new.drafts == ref.drafts
    # Same cache entries everywhere: prefix, this step's rows (rejected tail
    # included), and the K - 1 loop steps' draft entries.
    assert torch.equal(new.world.kv, ref.world.kv)
    assert torch.equal(new.world.idx, ref.world.idx)
    # The last chunk's per-request top-k rows (IndexShare) are the same.
    num_last = len(_CHUNK0 if num_chunks == 1 else _CHUNK1)
    assert torch.equal(new.world.topk_buf[:num_last], ref.world.topk_buf[:num_last])


def test_two_pass_step0_is_not_taken_below_the_gate(monkeypatch):
    proposer = _make_proposer()
    proposer._mtp_kv_only_model = object()
    proposer._mtp_kv_only_min_tokens = 32
    proposer._dp_lockstep_sharded = lambda: False
    proposer._target_draft_attn_metadata = lambda chunk: {DRAFT_LAYER: object()}
    assert proposer._use_kv_only_two_pass(object(), 16, 4) is False


@pytest.mark.parametrize("fused", [False, True], ids=["separate", "fused_indexshare"])
@pytest.mark.parametrize("num_chunks", [1, 2])
@pytest.mark.parametrize("mode", ["sync", "async"])
def test_fused_draft_matches_the_single_pass(monkeypatch, mode, num_chunks, fused):
    """A two-pass chunk drafted by the fused draft program (steps 0..K-1 in
    one call) leaves the drafts, caches and top-k rows of the single full
    pass and of the two-pass path with separate programs. The second chunk is
    below the gate and keeps the single pass and the loop programs."""
    opts = dict(mode=mode, num_chunks=num_chunks, fused=fused)
    ref = _run(monkeypatch, two_pass=False, **opts)
    sep = _run(monkeypatch, two_pass=True, **opts)
    new = _run(monkeypatch, two_pass=True, fused_draft=True, **opts)
    # Chunk 0 went through the program (traced, then compiled: two calls).
    assert new.fused_draft_calls == 2
    assert new.kv_only_calls == 1
    assert new.world.kv_only_rows_seen == [15]
    # Step 0 ran on p = 4 rows in the program (twice: the warm call repeats).
    assert new.world.step0_rows_seen == [4, 4, 8][: num_chunks + 1]
    # The fused loop ran only for the single-pass chunk.
    if fused:
        assert new.fused_calls == (2 if num_chunks == 2 else 0)
    for other in (ref, sep):
        assert new.drafts == other.drafts
        assert torch.equal(new.world.kv, other.world.kv)
        assert torch.equal(new.world.idx, other.world.idx)
    num_last = len(_CHUNK0 if num_chunks == 1 else _CHUNK1)
    assert torch.equal(new.world.topk_buf[:num_last], ref.world.topk_buf[:num_last])


def test_fused_draft_control_step1_metadata_fails(monkeypatch):
    """Fault injection: handing the program step 1's seq_lens (the fused
    loop's metadata) instead of step 0's places every row one position late,
    which the toy's metadata check refuses, so the equality above rests on
    the pass-2 metadata."""
    real = e3.Eagle3Proposer._pass2_attn_metadata

    def step1_md(self, chunk, target_md, num_rejected, loop_inputs):
        md = real(self, chunk, target_md, num_rejected, loop_inputs)
        (seq_lens,) = {id(m.seq_lens): m.seq_lens for m in md.values()}.values()
        seq_lens.add_(1)
        return md

    monkeypatch.setattr(e3.Eagle3Proposer, "_pass2_attn_metadata", step1_md)
    with pytest.raises(AssertionError):
        _run(monkeypatch, two_pass=True, fused_draft=True, mode="sync", num_chunks=1)


def test_fused_draft_off_runs_the_separate_programs(monkeypatch):
    """`_mtp_fused_draft_on` False (a bench arm) keeps the separate step-0 and
    loop programs on the same build."""
    opts = dict(mode="sync", num_chunks=1)
    ref = _run(monkeypatch, two_pass=False, **opts)
    real_init = e3.Eagle3Proposer.__init__

    def init_off(self, *a, **k):
        real_init(self, *a, **k)
        self._mtp_fused_draft_on = False

    monkeypatch.setattr(e3.Eagle3Proposer, "__init__", init_off)
    off = _run(monkeypatch, two_pass=True, fused_draft=True, **opts)
    assert off.fused_draft_calls == 0
    assert off.drafts == ref.drafts


@pytest.mark.parametrize(
    "setup, rows, default_layout, expected",
    [
        ({}, 4, True, True),
        ({"program": None}, 4, True, False),
        ({"on": False}, 4, True, False),
        ({}, 4, False, False),  # PCP streaming layout: head needs the reduce
        ({"lockstep": True}, 4, True, False),
        ({"sizes": frozenset({8, 16})}, 4, True, False),
        ({"sizes": frozenset({4, 8})}, 4, True, True),
    ],
)
def test_fused_draft_fits(setup, rows, default_layout, expected):
    proposer = _make_proposer()
    proposer._mtp_fused_draft = setup.get("program", object())
    proposer._mtp_fused_draft_on = setup.get("on", True)
    proposer._mtp_fused_draft_sizes = setup.get("sizes")
    proposer.runner = SimpleNamespace(
        _dp_lockstep_enabled=lambda: setup.get("lockstep", False)
    )
    assert proposer._fused_draft_fits(object(), rows, default_layout) is expected


@pytest.mark.parametrize("num_chunks", [1, 2])
@pytest.mark.parametrize("mode", ["sync", "async"])
def test_fused_rows_match_the_single_pass(monkeypatch, mode, num_chunks):
    """Step 0 started from the KV-only pass's fused rows (gathered at the
    drafting rows) drafts and writes what the single full pass does."""
    opts = dict(mode=mode, num_chunks=num_chunks)
    ref = _run(monkeypatch, two_pass=False, **opts)
    new = _run(monkeypatch, two_pass=True, fused_draft=True, fused_rows=True, **opts)
    assert new.fused_rows_calls == 2 and new.fused_draft_calls == 0
    assert new.drafts == ref.drafts
    assert torch.equal(new.world.kv, ref.world.kv)
    assert torch.equal(new.world.idx, ref.world.idx)
    num_last = len(_CHUNK0 if num_chunks == 1 else _CHUNK1)
    assert torch.equal(new.world.topk_buf[:num_last], ref.world.topk_buf[:num_last])


def test_fused_rows_control_target_rows_differ(monkeypatch):
    """Fault injection: a program that starts step 0 from the fused rows but
    is handed the target rows drafts differently, so the equality above rests
    on the proposer passing pass 1's fused rows."""
    opts = dict(mode="sync", num_chunks=1)
    ref = _run(monkeypatch, two_pass=False, **opts)
    real_call = _ToyKvOnly.__call__

    def target_rows(self, input_ids, positions, hidden_states):
        out, _ = real_call(self, input_ids, positions, hidden_states)
        return out, hidden_states

    monkeypatch.setattr(_ToyKvOnly, "__call__", target_rows)
    bad = _run(monkeypatch, two_pass=True, fused_draft=True, fused_rows=True, **opts)
    assert bad.fused_rows_calls == 2
    assert bad.drafts != ref.drafts or not torch.equal(bad.world.kv, ref.world.kv)


@pytest.mark.parametrize("mode", ["sync", "async"])
def test_draft_rows_keep_the_paddings_the_megakernel_left_out(monkeypatch, mode):
    """With the target's paddings trimmed to the megakernel's buckets, the
    drafter still pads its rows to the paddings the adapter left out: chunk 0
    (3 requests) drafts at p = 4, takes the two-pass step 0 and the fused draft
    program, and drafts what the untrimmed run drafts."""
    opts = dict(mode=mode, num_chunks=1)
    ref = _run(monkeypatch, two_pass=False, **opts)
    new = _run(
        monkeypatch,
        two_pass=True,
        fused_draft=True,
        fused_rows=True,
        mk_trim=True,
        **opts,
    )
    assert new.kv_only_calls == 1
    assert new.world.step0_rows_seen == [4, 4]
    assert new.fused_rows_calls == 2
    assert new.drafts == ref.drafts
    assert torch.equal(new.world.kv, ref.world.kv)
    assert torch.equal(new.world.idx, ref.world.idx)


def test_draft_rows_at_the_megakernel_bucket_lose_the_two_pass(monkeypatch):
    """Control: padding the drafter's rows to the trimmed paddings (p = 16 =
    T) skips the two-pass step 0 and the fused draft program, and runs step 0
    on all 16 rows: the served form before `_draft_row_paddings`."""
    opts = dict(mode="sync", num_chunks=1)
    ref = _run(monkeypatch, two_pass=False, **opts)
    off = _run(
        monkeypatch,
        two_pass=True,
        fused_draft=True,
        fused_rows=True,
        mk_trim=True,
        own_paddings=False,
        **opts,
    )
    assert off.kv_only_calls == 0
    assert off.fused_rows_calls == 0 and off.fused_draft_calls == 0
    assert off.world.step0_rows_seen == [16]
    assert off.drafts == ref.drafts


def test_draft_row_paddings():
    proposer = _make_proposer()
    proposer.runner = SimpleNamespace(
        num_tokens_paddings=[32, 64, 128],
        _mk_engine=SimpleNamespace(dropped_paddings=[8, 16]),
        max_num_reqs=8,
        num_reqs_paddings=[8],
    )
    proposer._dp_lockstep_sharded = lambda: False
    assert proposer._draft_row_paddings() == [8, 16, 32, 64, 128]
    assert proposer._loop_bucket(6) == 8
    assert proposer._max_loop_bucket() == 8
    assert proposer._loop_bucket_sizes() == [8]
    proposer._draft_own_paddings_on = False
    assert proposer._loop_bucket(6) == 32
    # No adapter, or an adapter that left nothing out.
    proposer._draft_own_paddings_on = True
    proposer.runner._mk_engine = None
    assert proposer._draft_row_paddings() == [32, 64, 128]
    proposer.runner._mk_engine = SimpleNamespace()
    assert proposer._draft_row_paddings() == [32, 64, 128]


@pytest.mark.parametrize("fold_warm", [False, True], ids=["first", "warm"])
@pytest.mark.parametrize("num_chunks", [1, 2])
@pytest.mark.parametrize("mode", ["sync", "async"])
def test_fold_matches_the_single_pass(monkeypatch, mode, num_chunks, fold_warm):
    """A two-pass chunk drafted by the fold program (KV-only pass, gather and
    steps 0..K-1 in one call) drafts and writes what the single full pass
    does. Its first call also runs the split programs once, so a chunk the
    fold does not take finds them traced; after that only the fold runs."""
    opts = dict(mode=mode, num_chunks=num_chunks)
    ref = _run(monkeypatch, two_pass=False, **opts)
    new = _run(
        monkeypatch,
        two_pass=True,
        fused_draft=True,
        fused_rows=True,
        fold=True,
        fold_warm=fold_warm,
        **opts,
    )
    if fold_warm:
        assert new.fold_calls == 1
        assert new.kv_only_calls == 0 and new.fused_rows_calls == 0
        assert new.world.kv_only_rows_seen == [15]
    else:
        # Split once (KV-only, rows program traced then compiled), then the
        # fold traced then compiled.
        assert new.fold_calls == 2
        assert new.kv_only_calls == 1 and new.fused_rows_calls == 2
        assert new.world.kv_only_rows_seen == [15, 15, 15]
    assert new.fused_draft_calls == 0
    assert new.drafts == ref.drafts
    assert torch.equal(new.world.kv, ref.world.kv)
    assert torch.equal(new.world.idx, ref.world.idx)
    num_last = len(_CHUNK0 if num_chunks == 1 else _CHUNK1)
    assert torch.equal(new.world.topk_buf[:num_last], ref.world.topk_buf[:num_last])


def test_fold_control_pass2_metadata_misplaces_the_rows(monkeypatch):
    """Fault injection: a fold that writes the rows with the forward context's
    metadata (pass 2's, one query per request) instead of the rows metadata
    it is handed places them wrongly, which the toy's metadata check refuses,
    so the equality above rests on the proposer passing the target's step-0
    seq_lens and query_start_loc."""
    real_call = _ToyFoldDraft.__call__

    def context_md(self, input_ids, positions, hidden_states, seq_lens, **kw):
        (md,) = {id(m): m for m in self.world.md.values()}.values()
        kw["rows_seq_lens"] = md.seq_lens
        kw["rows_query_start_loc"] = md.query_start_loc
        return real_call(self, input_ids, positions, hidden_states, seq_lens, **kw)

    monkeypatch.setattr(_ToyFoldDraft, "__call__", context_md)
    with pytest.raises(AssertionError):
        _run(
            monkeypatch,
            two_pass=True,
            fused_draft=True,
            fused_rows=True,
            fold=True,
            fold_warm=True,
            mode="sync",
            num_chunks=1,
        )


def test_fold_off_or_other_shapes_run_the_split_programs(monkeypatch):
    """`_mtp_fused_fold_on` False (a bench arm), or a chunk whose p has no
    fold program at its T, runs the KV-only and fused rows programs."""
    opts = dict(mode="sync", num_chunks=1)
    ref = _run(monkeypatch, two_pass=False, **opts)
    monkeypatch.setattr(e3.Eagle3Proposer, "_mtp_fused_fold_on", False)
    off = _run(
        monkeypatch, two_pass=True, fused_draft=True, fused_rows=True, fold=True, **opts
    )
    monkeypatch.setattr(e3.Eagle3Proposer, "_mtp_fused_fold_on", True)
    assert off.fold_calls == 0 and off.kv_only_calls == 1
    assert off.fused_rows_calls == 2
    assert off.drafts == ref.drafts
    other = _run(
        monkeypatch,
        two_pass=True,
        fused_draft=True,
        fused_rows=True,
        fold=True,
        fold_sizes=frozenset({8}),
        **opts,
    )
    assert other.fold_calls == 0 and other.kv_only_calls == 1
    assert other.drafts == ref.drafts


def test_fused_draft_fold_pairs():
    """Decode-only steps: R requests verify R * (K + 1) rows (padded to a
    token bucket T) and draft on `_loop_bucket(R)` rows; only T above the
    largest loop bucket takes the two-pass step 0."""
    proposer = _make_proposer()
    proposer.speculative_config.num_speculative_tokens = 3
    proposer.runner = SimpleNamespace(
        num_tokens_paddings=[16, 32, 64, 128],
        _mk_engine=SimpleNamespace(dropped_paddings=[4, 8]),
        max_num_reqs=16,
        num_reqs_paddings=[16],
        scheduler_config=SimpleNamespace(max_num_seqs=16),
    )
    proposer._dp_lockstep_sharded = lambda: False
    proposer._mtp_kv_only_min_tokens = proposer._max_loop_bucket() + 1
    assert proposer._mtp_kv_only_min_tokens == 17
    loop_sizes = proposer._loop_bucket_sizes()
    assert loop_sizes == [4, 8, 16]
    # R 1..4: T 16, below the gate; R 5..8: T 32 at p 8; R 9..16: T 64 at p 16.
    assert proposer._fused_draft_fold_pairs(loop_sizes) == {32: {8}, 64: {16}}
    # The 32-row megakernel key: every step pads to 32, p follows R.
    proposer.runner = SimpleNamespace(
        num_tokens_paddings=[32, 64, 128],
        _mk_engine=SimpleNamespace(dropped_paddings=[1, 2, 4, 8, 16]),
        max_num_reqs=8,
        num_reqs_paddings=[8],
        scheduler_config=SimpleNamespace(max_num_seqs=8),
    )
    proposer._mtp_kv_only_min_tokens = proposer._max_loop_bucket() + 1
    loop_sizes = proposer._loop_bucket_sizes()
    assert proposer._fused_draft_fold_pairs(loop_sizes) == {32: {1, 2, 4, 8}}


def test_every_fused_draft_program_takes_the_shard_argmax():
    """Under TPU_SAMPLER_VOCAB_PARALLEL the draft's logits are this rank's
    shard: the fused draft, its rows form and every fold program take the
    fused loop's shard argmax, so no program drafts a plain shard argmax."""
    proposer = _make_proposer()
    proposer._mtp_fused_loop = SimpleNamespace(vocab_parallel_argmax="SHARD")
    proposer._mtp_fused_draft = SimpleNamespace(vocab_parallel_argmax=None)
    proposer._mtp_fused_draft_rows = SimpleNamespace(vocab_parallel_argmax=None)
    folds = [SimpleNamespace(vocab_parallel_argmax=None) for _ in range(2)]
    proposer._mtp_fused_draft_fold = {
        16: (folds[0], frozenset({4})),
        32: (folds[1], frozenset({8})),
    }
    proposer._share_fused_argmax()
    programs = [proposer._mtp_fused_draft, proposer._mtp_fused_draft_rows, *folds]
    assert [p.vocab_parallel_argmax for p in programs] == ["SHARD"] * 4
