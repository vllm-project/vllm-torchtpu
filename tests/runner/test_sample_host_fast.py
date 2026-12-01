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
"""TPU_SAMPLE_HOST_FAST: every lever gives the flag-off results exactly.

Each test drives the real runner / drafter code on CPU twice, flag off and
flag on, over many randomized steps, and compares the outputs bit for bit.
"""

import random
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest
import torch

from vllm_torchtpu.layers.adapter import token_padding
from vllm_torchtpu.layers.adapter.token_padding import TokenPaddingState
from vllm_torchtpu.layers.core.attention_metadata import (
    AttentionMetadataBuilderContext,
    stage_block_table_uploads,
)
from vllm_torchtpu.runner import sample_host_fast
from vllm_torchtpu.runner.tpu_runner import TPUModelRunner
from vllm_torchtpu.runner.tpu_runner_async_output import INVALID_TOKEN_ID
from vllm_torchtpu.spec_decode.dflash import DFlashProposer

FLAG = "TPU_SAMPLE_HOST_FAST"


# ---------------------------------------------------------------- flag parse


def test_flag_parse(monkeypatch):
    for raw in ("", "0", "off"):
        monkeypatch.setenv(FLAG, raw)
        assert not any(sample_host_fast.enabled(x) for x in sample_host_fast.LEVERS)
    for raw in ("1", "all", "ALL"):
        monkeypatch.setenv(FLAG, raw)
        assert all(sample_host_fast.enabled(x) for x in sample_host_fast.BASE_LEVERS)
    monkeypatch.setenv(FLAG, "prev, padmask")
    assert sample_host_fast.enabled("prev") and sample_host_fast.enabled("padmask")
    assert not sample_host_fast.enabled("draftbt")
    monkeypatch.setenv(FLAG, "prev,bogus")
    with pytest.raises(ValueError, match="bogus"):
        sample_host_fast.enabled("prev")


# ------------------------------------------------------- sampling params


class _Batch:
    """The InputBatch fields the sampler driver reads (vLLM keeps numpy
    views of the CPU sampling tensors as ``*_cpu``)."""

    def __init__(self, max_reqs):
        self.temperature_cpu_tensor = torch.empty(max_reqs, dtype=torch.float32)
        self.temperature_cpu = self.temperature_cpu_tensor.numpy()
        self.top_k_cpu_tensor = torch.empty(max_reqs, dtype=torch.int32)
        self.top_k_cpu = self.top_k_cpu_tensor.numpy()
        self.top_p_cpu_tensor = torch.empty(max_reqs, dtype=torch.float32)
        self.top_p_cpu = self.top_p_cpu_tensor.numpy()


def _sampler_runner(batch, vocab, blocks):
    runner = object.__new__(TPUModelRunner)
    runner.input_batch = batch
    runner.vocab_size = vocab
    runner._sampling_params_reuse = None
    runner._topk_candidate_blocks = lambda: blocks
    return runner


def _random_params(rng, batch, n, vocab, change):
    if not change:
        return
    for i in range(n):
        batch.temperature_cpu[i] = rng.choice([0.0, 0.6, 1.0, 1.3])
        batch.top_k_cpu[i] = rng.choice([0, 1, 4, 20, 64, 65, vocab, vocab + 3])
        batch.top_p_cpu[i] = rng.choice([1.0, 0.95, 0.5])


@pytest.mark.parametrize("reuse", [False, True])
def test_sampling_params_and_topk_candidates_bitwise(monkeypatch, reuse):
    monkeypatch.setenv("TPU_HOST_SAMPLING_PARAMS_REUSE", "1" if reuse else "0")
    vocab, blocks, max_reqs = 4096, 128, 64
    rng = random.Random(7)
    batch_off, batch_on = _Batch(max_reqs), _Batch(max_reqs)
    off = _sampler_runner(batch_off, vocab, blocks)
    on = _sampler_runner(batch_on, vocab, blocks)
    for step in range(400):
        n = rng.randint(1, 16)
        start = rng.randint(0, 4)
        end = min(start + n, max_reqs)
        padded = max(8, 1 << (end - start - 1).bit_length())
        change = step < 3 or rng.random() < 0.3
        state = random.getstate()
        _random_params(rng, batch_off, max_reqs, vocab, change)
        batch_on.temperature_cpu[:] = batch_off.temperature_cpu
        batch_on.top_k_cpu[:] = batch_off.top_k_cpu
        batch_on.top_p_cpu[:] = batch_off.top_p_cpu
        del state
        results = []
        for runner, raw in ((off, "0"), (on, "params")):
            monkeypatch.setenv(FLAG, raw)
            params = runner._padded_sampling_params(
                start, end, padded, torch.float32, torch.device("cpu")
            )
            cands = runner._sampler_topk_candidates(start, end, None)
            no_grammar_cands = runner._sampler_topk_candidates(start, end, object())
            results.append((params, cands, no_grammar_cands))
        (p0, c0, g0), (p1, c1, g1) = results
        assert c0 == c1 and g0 == g1 == 0
        for a, b in zip(p0, p1):
            assert a.dtype == b.dtype and a.shape == b.shape
            assert torch.equal(a, b)


def test_sampling_params_np_falls_back_when_views_stale():
    from vllm_torchtpu.runner.tpu_runner import _sampling_params_np

    batch = _Batch(8)
    batch.temperature_cpu_tensor = torch.full((8,), 0.5)  # views now stale
    temps, top_k, _ = _sampling_params_np(batch)
    assert temps.ctypes.data == batch.temperature_cpu_tensor.data_ptr()
    assert top_k.ctypes.data == batch.top_k_cpu_tensor.data_ptr()
    del batch.top_p_cpu
    _sampling_params_np(batch)


# ------------------------------------------------------ _modify_prev_results


def _prev_runner(num_reqs, max_len, rng):
    runner = object.__new__(TPUModelRunner)
    req_ids = [f"r{i}" for i in range(num_reqs)]
    runner.input_batch = SimpleNamespace(
        req_id_to_index={r: i for i, r in enumerate(req_ids)},
        num_tokens_no_spec=np.zeros(num_reqs, dtype=np.int32),
        token_ids_cpu=np.zeros((num_reqs, max_len), dtype=np.int32),
    )
    states = []
    for i, r in enumerate(req_ids):
        base = rng.randint(1, 20)
        states.append(SimpleNamespace(req_id=r, output_token_ids=list(range(base))))
        runner.input_batch.num_tokens_no_spec[i] = base + 8
    return runner, req_ids, states


def _rejection_rows(rng, rows, k, live, holes):
    out = torch.full((rows, 1 + k), INVALID_TOKEN_ID, dtype=torch.int32)
    for r in range(live):
        n = rng.randint(0 if holes else 1, k + 1)
        out[r, :n] = torch.tensor(
            [rng.randint(0, 200000) for _ in range(n)], dtype=torch.int32
        )
        if holes and n < k:
            # Not produced by the rejection sampler; the filter must still
            # match the masked-select path.
            out[r, n + 1] = rng.randint(0, 9)
    return out


@pytest.mark.parametrize("holes", [False, True])
def test_modify_prev_results_bitwise(monkeypatch, holes):
    rng = random.Random(11 + holes)
    k = 7
    for _ in range(150):
        num_reqs = rng.randint(1, 16)
        rows = num_reqs + rng.randint(0, 8)  # padded rows past the batch
        nt = _rejection_rows(rng, rows, k, rows, holes)
        width = 1 if rng.random() < 0.1 else 1 + k
        nt = nt[:, :width].contiguous()
        discard = sorted(rng.sample(range(num_reqs), rng.randint(0, num_reqs)))
        num_draft = {i: rng.randint(k, k) for i in range(num_reqs)}
        seed = rng.random()
        outs = []
        for raw in ("0", "prev"):
            monkeypatch.setenv(FLAG, raw)
            r2 = random.Random(seed)
            runner, req_ids, states = _prev_runner(num_reqs, 64, r2)
            seq = [(i, states[i], 0, req_ids[i]) for i in range(num_reqs)]
            runner._pre_async_results = SimpleNamespace(
                req_ids=req_ids,
                request_seq_lens=seq,
                discard_sampled_tokens_req_indices=list(discard),
                num_draft_per_req=num_draft if width > 1 else None,
                wait_for_copy=lambda nt=nt: nt.clone(),
            )
            runner._modify_prev_results()
            outs.append(
                (
                    [s.output_token_ids for s in states],
                    runner.input_batch.num_tokens_no_spec.copy(),
                    runner.input_batch.token_ids_cpu.copy(),
                )
            )
        (o0, n0, t0), (o1, n1, t1) = outs
        assert o0 == o1
        assert np.array_equal(n0, n1) and np.array_equal(t0, t1)


# ------------------------------------------------------- draft block tables


class _BlockTable:
    def __init__(self, rows, cols, rng):
        self.max_num_blocks_per_req = cols
        self.cpu = torch.tensor(
            [[rng.randint(1, 10000) for _ in range(cols)] for _ in range(rows)],
            dtype=torch.int32,
        )

    def get_cpu_tensor(self):
        return self.cpu


class _Builder:
    def __init__(self, gid, table, most_width):
        self.kv_cache_group_id = gid
        self.is_mamba_group = False
        self._table = table
        self._most_width = most_width

    def _block_table_geometry(self, ctx):
        if ctx.use_max_model_len:
            return self._table, self._table.max_num_blocks_per_req
        return self._table, self._most_width


def _bt_runner(groups):
    """groups: [(gid, layer_names, max_width, most_width)]"""
    rng = random.Random(5)
    attn_groups = []
    for gid, names, width, most in groups:
        table = _BlockTable(32, width, rng)
        attn_groups.append(
            [
                SimpleNamespace(
                    layer_names=names, metadata_builders=[_Builder(gid, table, most)]
                )
            ]
        )
    return SimpleNamespace(
        attn_groups=attn_groups,
        device=torch.device("cpu"),
        _registered_h2d_sources=set(),
        _free_h2d_sources={},
        _unfenced_h2d_sources=[],
        _unified_kv_layout=False,
    )


def _ctx(num_reqs, start, use_max):
    z = torch.zeros(1, dtype=torch.int32)
    return AttentionMetadataBuilderContext(
        num_reqs=num_reqs,
        start_index=start,
        use_max_model_len=use_max,
        seq_lens=torch.zeros(max(num_reqs, 1), dtype=torch.int32),
        query_start_loc=z,
        request_distribution=z,
    )


@pytest.mark.parametrize(
    "groups,draft_layers",
    [
        # Target groups + one draft group.
        (
            [(0, ["t0", "t1"], 16, 8), (1, ["t2"], 4, 4), (2, ["d0"], 16, 8)],
            {"d0"},
        ),
        # Draft mixes window and full attention: two draft groups.
        (
            [(0, ["t0"], 16, 8), (1, ["d0"], 16, 8), (2, ["d1"], 4, 2)],
            {"d0", "d1"},
        ),
        # A single group holds target and draft layers.
        ([(0, ["t0", "d0"], 12, 6)], {"d0"}),
    ],
)
@pytest.mark.parametrize("reuse_tables", ["0", "1"])
def test_draft_tables_cut_from_target_walk_bitwise(
    monkeypatch, groups, draft_layers, reuse_tables
):
    monkeypatch.setenv("TPU_REUSE_UNCHANGED_BLOCK_TABLES", reuse_tables)
    runner = _bt_runner(groups)
    proposer = object.__new__(DFlashProposer)
    proposer.runner = runner
    proposer._draft_attn_layer_names = draft_layers
    draft_gids = {
        g[0].metadata_builders[0].kv_cache_group_id
        for g in runner.attn_groups
        if any(n in draft_layers for n in g[0].layer_names)
    }
    rng = random.Random(3)
    hits = misses = 0
    for _ in range(200):
        num_reqs = rng.randint(1, 16)
        start = rng.randint(0, 32 - num_reqs)
        use_max = rng.random() < 0.5
        target_rows = max(8, 1 << (num_reqs - 1).bit_length())
        draft_rows = rng.choice(
            [num_reqs, target_rows, target_rows + 2, max(num_reqs, 3)]
        )
        # The blocks of some requests change between steps.
        for g in runner.attn_groups:
            t = g[0].metadata_builders[0]._table.cpu
            t[rng.randrange(32), rng.randrange(t.shape[1])] = rng.randint(1, 10000)
        target_ctx = _ctx(num_reqs, start, use_max)
        stage_block_table_uploads(runner, target_ctx, target_rows)
        draft_ctx = _ctx(num_reqs, start, use_max)
        stage_block_table_uploads(runner, draft_ctx, draft_rows, gids=draft_gids)
        chunk = SimpleNamespace(
            attn_ctx=target_ctx, num_reqs=num_reqs, start_index=start
        )
        cut = proposer._target_staged_draft_tables(chunk, draft_rows)
        if draft_rows > target_rows:
            assert cut is None
            misses += 1
            continue
        hits += 1
        assert cut is not None and set(cut) == draft_gids
        for gid in draft_gids:
            ref = draft_ctx.staged_block_tables[gid]
            assert cut[gid].shape == ref.shape and cut[gid].dtype == ref.dtype
            assert torch.equal(cut[gid], ref)
        runner._unfenced_h2d_sources.clear()
    assert hits > 50 and misses > 10


def test_draft_tables_fall_back_without_target_walk():
    runner = _bt_runner([(0, ["t0"], 8, 8), (1, ["d0"], 8, 8)])
    proposer = object.__new__(DFlashProposer)
    proposer.runner = runner
    proposer._draft_attn_layer_names = {"d0"}
    ctx = _ctx(2, 0, True)
    chunk = SimpleNamespace(attn_ctx=ctx, num_reqs=2, start_index=0)
    assert proposer._target_staged_draft_tables(chunk, 8) is None  # not staged
    stage_block_table_uploads(runner, ctx, 8, gids={0})  # draft group absent
    assert proposer._target_staged_draft_tables(chunk, 8) is None
    ctx2 = _ctx(2, 0, True)
    stage_block_table_uploads(runner, ctx2, 8)
    chunk2 = SimpleNamespace(attn_ctx=ctx2, num_reqs=3, start_index=0)
    assert proposer._target_staged_draft_tables(chunk2, 8) is None  # mismatch


def test_build_draft_attn_metadata_uses_cut_tables(monkeypatch):
    """With draftbt the draft walk builds from the cut tables and stages
    nothing; the built metadata matches the flag-off walk's."""
    from vllm_torchtpu.runner import tpu_runner as tr

    runner = _bt_runner([(0, ["t0"], 16, 8), (1, ["d0"], 16, 8)])
    runner._attn_metadata_builder_ctx = None
    staged_calls = []
    real_stage = tr.stage_block_table_uploads

    def counting_stage(*a, **k):
        staged_calls.append(k.get("gids"))
        return real_stage(*a, **k)

    monkeypatch.setattr(tr, "stage_block_table_uploads", counting_stage)

    def build_for_layers(layer_names, num_reqs_padded):
        ctx = runner._attn_metadata_builder_ctx
        if ctx.staged_block_tables is None:
            counting_stage(runner, ctx, num_reqs_padded, gids={1})
        return {"d0": ctx.staged_block_tables[1]}

    runner.build_attention_metadata_for_layers = build_for_layers
    proposer = object.__new__(DFlashProposer)
    proposer.runner = runner
    proposer._draft_attn_layer_names = {"d0"}
    proposer.speculative_config = SimpleNamespace(num_speculative_tokens=7)
    proposer._static_attn_tensors_cache = {}
    target_ctx = _ctx(3, 2, True)
    real_stage(runner, target_ctx, 8)
    chunk = SimpleNamespace(attn_ctx=target_ctx, num_reqs=3, start_index=2)
    out = {}
    for raw in ("0", "draftbt"):
        monkeypatch.setenv(FLAG, raw)
        staged_calls.clear()
        out[raw] = proposer._build_draft_attn_metadata(chunk, 32, torch.zeros(4))
        assert len(staged_calls) == (1 if raw == "0" else 0)
    assert torch.equal(out["0"]["d0"], out["draftbt"]["d0"])
    assert runner._attn_metadata_builder_ctx is None


# -------------------------------------------------------------- padding mask


class _DenseDraft(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.mlp = torch.nn.Linear(4, 4)


class FusedMoE(torch.nn.Module):  # name-only stand-in for a MoE layer
    pass


class _MoEDraft(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.experts = FusedMoE()


def _padmask_proposer(draft_model):
    proposer = object.__new__(DFlashProposer)
    proposer.speculative_config = SimpleNamespace(num_speculative_tokens=3)
    proposer.vllm_config = None
    proposer.draft_model = draft_model
    proposer._draft_has_moe_cache = None
    proposer.runner = SimpleNamespace(
        device=torch.device("cpu"),
        input_batch=SimpleNamespace(num_reqs=2),
        mesh=None,
        max_num_reqs=8,
        _dp_lockstep_enabled=lambda: False,
        _dp_num_tokens_across_dp=lambda num_tokens: None,
        _dp_step_num_chunks=0,
    )
    proposer._draft_replicated = True
    proposer.draft_chunks = [
        SimpleNamespace(
            num_reqs=2,
            start_index=0,
            aux_hidden_states=[torch.zeros((2, 32))],
            attn_ctx=SimpleNamespace(
                request_distribution=torch.tensor([0, 0, 2], dtype=torch.int32)
            ),
        )
    ]
    proposer._update_draft_kv_cache_from_target = mock.MagicMock()
    proposer._prepare_dflash_inputs = mock.MagicMock(
        return_value=(
            torch.zeros(16, dtype=torch.int32),
            torch.zeros(16, dtype=torch.int32),
            torch.zeros(2, dtype=torch.int32),
        )
    )
    proposer._build_draft_attn_metadata = mock.MagicMock(return_value={})
    proposer._dflash_forward_and_sample = lambda ids, pos, bs: (
        torch.zeros((ids.shape[0] // bs, bs - 1), dtype=torch.int64),
        None,
    )
    return proposer


@pytest.mark.parametrize(
    "model,raw,expect_draft_write",
    [
        (_DenseDraft, "0", True),
        (_DenseDraft, "padmask", False),
        (_MoEDraft, "padmask", True),
        (None, "padmask", True),
    ],
)
def test_padmask_skips_only_moe_free_drafts(
    monkeypatch, model, raw, expect_draft_write
):
    monkeypatch.setenv(FLAG, raw)
    monkeypatch.setenv("TPU_HOST_TOKEN_PADDING_REUSE", "1")
    import contextlib

    from vllm_torchtpu.spec_decode import dflash as dflash_module

    monkeypatch.setattr(
        dflash_module, "set_forward_context", lambda *a, **k: contextlib.nullcontext()
    )
    monkeypatch.setattr(
        dflash_module,
        "set_vllm_model_wrapper_context",
        lambda *a, **k: contextlib.nullcontext(),
    )
    proposer = _padmask_proposer(model() if model else None)
    if model is _MoEDraft:
        proposer._draft_has_moe_cache = None
    state = TokenPaddingState.create(32, torch.device("cpu"))
    copies = []
    real_update = state.update

    def counting_update(valid, padded):
        if (valid, padded) != state._written:
            copies.append((valid, padded))  # update() writes the mask
        real_update(valid, padded)

    state.update = counting_update
    token_padding.set_padding_state(state)
    try:
        for _ in range(5):
            token_padding.mark_padding(3, 16)  # target step
            proposer.propose(
                [], [], None, None, return_device=True, device_seed=[torch.zeros(2)]
            )
    finally:
        token_padding.set_padding_state(None)
    # Flag off / MoE: target and drafter rewrite the mask every step; with
    # the lever only the target's first write lands.
    assert len(copies) == (10 if expect_draft_write else 1)


# --------------------------------------------------------------- static


def _static_proposer(paddings, max_reqs, most):
    proposer = object.__new__(DFlashProposer)
    proposer.speculative_config = SimpleNamespace(num_speculative_tokens=7)
    proposer.runner = SimpleNamespace(
        num_tokens_paddings=paddings,
        num_reqs_max_model_len=max_reqs,
        num_reqs_most_model_len=most,
        _dp_lockstep_enabled=lambda: False,
    )
    return proposer


def test_static_padded_len_and_layer_names(monkeypatch):
    paddings = [4, 8, 16, 24, 32, 48, 64, 128, 256]
    for step in ("32", "0"):
        monkeypatch.setenv("TPU_DRAFT_BUCKET_STEP", step)
        p = _static_proposer(paddings, 64, None)
        for target in range(1, 64 * 8 + 1):
            monkeypatch.setenv(FLAG, "0")
            ref = p._get_padded_len(target)
            monkeypatch.setenv(FLAG, "static")
            assert p._get_padded_len(target) == ref
            assert p._get_padded_len(target) == ref
        monkeypatch.setenv(FLAG, "static")
        with pytest.raises(RuntimeError):
            p._get_padded_len(64 * 8 + 1)
    # A changed bucket list invalidates the cache.
    p = _static_proposer([8, 16], 2, None)
    monkeypatch.setenv(FLAG, "static")
    assert p._get_padded_len(9) == 16
    p.runner.num_tokens_paddings = [8, 12, 16]
    assert p._get_padded_len(9) == 12

    layer = mock.MagicMock()
    layer.self_attn.attn.layer_name = "d0"
    proposer = object.__new__(DFlashProposer)
    proposer.draft_model = SimpleNamespace(model=SimpleNamespace(layers=[layer]))
    md = {"d0": object()}
    for raw in ("0", "static", "static"):
        monkeypatch.setenv(FLAG, raw)
        assert proposer._build_draft_layer_metadata(md) == (md["d0"],)

    calls = []
    proposer.runner = SimpleNamespace(
        _dp_lockstep_enabled=lambda: calls.append(1) or False
    )
    proposer._draft_replicated = False
    for _ in range(3):
        assert proposer._dp_lockstep_sharded() is False
    assert len(calls) == 1
    monkeypatch.setenv(FLAG, "0")
    proposer._dp_lockstep_sharded()
    assert len(calls) == 2


# ------------------------------------------------------------- gluefold

import contextlib  # noqa: E402
import dataclasses  # noqa: E402

from vllm_torchtpu.runner import tpu_runner_async_output as tao  # noqa: E402
from vllm_torchtpu.runner.tpu_runner import (  # noqa: E402
    _get_padded_num_reqs_with_upper_limit,
)
from vllm_torchtpu.spec_decode import dflash as dflash_mod  # noqa: E402
from vllm_torchtpu.spec_decode.utils import DraftChunkInputs  # noqa: E402

_K = 7


def _eager(fn):
    return torch.compile(backend="eager", fullgraph=True, dynamic=False)(fn)


def _orig(fn):
    return fn._torchdynamo_orig_callable


@dataclasses.dataclass
class _MD:
    block_tables: torch.Tensor
    seq_lens: torch.Tensor


class _ToyDrafter(DFlashProposer):
    """The real builder and gluefold program around a toy forward (float
    math reading a KV cache the toy KV update writes), compiled with the
    eager backend so CPU traces them the way Dynamo traces the TPU ones."""

    _tpu_build_dflash_inputs_next_tokens = _eager(
        _orig(DFlashProposer._tpu_build_dflash_inputs_next_tokens)
    )

    @_eager
    def _tpu_precompute_and_update_kv_cache(self, hidden_states, positions, md):
        h = hidden_states[0]
        upd = torch.sin(h * positions[:, None].float()) + md[0].block_tables[:1].float()
        self.kv_cache[: h.shape[0]] += upd
        return (h.sum(0),)

    @_eager
    def _dflash_forward_and_sample(self, input_ids, positions, block_size):
        n = input_ids.shape[0] // block_size
        x = (
            input_ids.view(n, block_size).float() * 1.7
            + torch.cos(positions.view(n, block_size).float())
            + self.kv_cache[:n, :block_size]
        ).cumsum(1)
        drafts = (x[:, 1:].abs() * 1000).long() % 150000
        return drafts, x


def _geometry(max_seqs, pads=None, most=False):
    pads = pads or [8, 16, 32, 64, 128, 256]
    max_num_reqs = max(8, max_seqs)
    num_reqs_paddings = sorted(
        {
            _get_padded_num_reqs_with_upper_limit(n, max_num_reqs)
            for n in range(1, max_num_reqs + 1)
        }
    )
    runner = SimpleNamespace(
        device=torch.device("cpu"),
        input_batch=SimpleNamespace(num_reqs=1),
        mesh=None,
        max_num_reqs=max_num_reqs,
        num_reqs_paddings=num_reqs_paddings,
        num_tokens_paddings=pads,
        num_reqs_max_model_len=max_num_reqs,
        num_reqs_most_model_len=None,
        most_model_len=1024 if most else None,
        scheduler_config=SimpleNamespace(max_num_seqs=max_seqs),
        _dp_lockstep_enabled=lambda: False,
        _dp_num_tokens_across_dp=lambda n: None,
        _dp_step_num_chunks=0,
    )
    runner._spec_glue_rejected_len = lambda: max(num_reqs_paddings)
    return runner


def _toy_drafter(monkeypatch):
    monkeypatch.setattr(
        DFlashProposer,
        "_dflash_forward_sample_glue",
        _eager(_orig(DFlashProposer._dflash_forward_sample_glue)),
    )
    for name in ("set_forward_context", "set_vllm_model_wrapper_context"):
        monkeypatch.setattr(dflash_mod, name, lambda *a, **k: contextlib.nullcontext())
    p = object.__new__(_ToyDrafter)
    p.speculative_config = SimpleNamespace(num_speculative_tokens=_K)
    p.vllm_config = None
    p.mask_token_id = 5
    p._max_model_len = 1 << 20
    p._draft_replicated = True
    p._draft_has_moe_cache = False
    p._draft_reads_padding_mask_cache = False
    p._zero_draft_lengths_cache = {}
    p._static_attn_tensors_cache = {}
    p._draft_attn_layer_names = {"d0"}
    layer = SimpleNamespace(
        self_attn=SimpleNamespace(attn=SimpleNamespace(layer_name="d0"))
    )
    p.draft_model = SimpleNamespace(model=SimpleNamespace(layers=[layer]))
    p.kv_cache = torch.zeros(512, 32)
    p.runner = _geometry(16)
    p._build_draft_attn_metadata = lambda chunk, padded_len, seq_lens: {}
    return p


def _toy_step(rng, n):
    rows = _get_padded_num_reqs_with_upper_limit(n, 16)
    bs = _K + 1
    T = max(8, 1 << (n * bs - 1).bit_length())
    qsl = [min(i, n) * bs for i in range(rows + 1)]
    pos = torch.zeros(T, dtype=torch.int32)
    for r in range(n):
        base = rng.randint(10, 5000)
        pos[r * bs : (r + 1) * bs] = torch.arange(base, base + bs, dtype=torch.int32)
    nt = _rejection_rows(rng, rows, _K, n, False)
    draft_lengths = torch.tensor([_K] * n + [0] * (rows - n), dtype=torch.int32)
    chunk = DraftChunkInputs(
        input_ids=None,
        position_ids=pos,
        query_start_loc_np=np.array(qsl[: n + 1], dtype=np.int32),
        attn_ctx=SimpleNamespace(
            query_start_loc=torch.tensor(qsl, dtype=torch.int32),
            use_max_model_len=True,
            position_ids_override=None,
            staged_block_tables=None,
            request_distribution=torch.tensor([n, n, n], dtype=torch.int32),
            num_reqs=n,
            start_index=0,
        ),
        start_index=0,
        num_reqs=n,
        aux_hidden_states=[
            torch.randn(T, 32, generator=torch.Generator().manual_seed(n))
        ],
        draft_lengths=draft_lengths,
    )
    chunk.attn_metadata = {
        "d0": _MD(
            block_tables=torch.arange(rows * 4, dtype=torch.int32),
            seq_lens=torch.ones(rows, dtype=torch.int32),
        )
    }
    md = SimpleNamespace(
        draft_lengths=draft_lengths, draft_lengths_cpu=draft_lengths.numpy()
    )
    return chunk, nt, md, rows


def _glue_runner(drafter):
    runner = object.__new__(TPUModelRunner)
    runner.drafter = drafter
    runner.speculative_config = SimpleNamespace(num_speculative_tokens=_K)
    runner.max_num_reqs = drafter.runner.max_num_reqs
    runner.num_reqs_paddings = drafter.runner.num_reqs_paddings
    runner._log_spec_glue_once = lambda *a: None
    return runner


@pytest.mark.parametrize("nt_dtype", [torch.int32, torch.int64])
def test_gluefold_bitwise_and_replaces(monkeypatch, nt_dtype):
    """Flag off vs gluefold: drafts, substitution source, rejected counts,
    indices and KV writes bitwise, over verify steps and non-verify steps.
    Every forward at a covered bucket runs the gluefold program (the plain
    forward never runs there); int64 next tokens (not the warmed dtype)
    take zero glue inputs plus the separate glue program."""
    monkeypatch.setenv("TPU_SPEC_GLUE_FUSION", "1")
    monkeypatch.setattr(
        tao, "spec_substitution_glue", _eager(tao._spec_substitution_glue_impl)
    )
    torch._dynamo.config.recompile_limit = 256
    drafters = {raw: _toy_drafter(monkeypatch) for raw in ("0", "1+gluefold")}
    on = drafters["1+gluefold"]
    calls = {"plain": 0, "folded": 0}
    inside = {"fold": False}
    real_plain = _ToyDrafter.__dict__["_dflash_forward_and_sample"]
    real_fold = DFlashProposer.__dict__["_dflash_forward_sample_glue"]

    def plain(self, *a):
        if self is on and not inside["fold"]:  # the folded program traces it too
            calls["plain"] += 1
        return real_plain(self, *a)

    def fold(self, *a):
        calls["folded"] += self is on
        inside["fold"] = True
        try:
            return real_fold(self, *a)
        finally:
            inside["fold"] = False

    # Counted through the class (an instance attribute would disable the fold).
    monkeypatch.setattr(_ToyDrafter, "_dflash_forward_and_sample", plain)
    monkeypatch.setattr(_ToyDrafter, "_dflash_forward_sample_glue", fold)
    rng = random.Random(21)
    consumed = 0
    for step, n in enumerate([1, 4, 16, 4, 3, 9, 16, 1, 7, 4, 12, 2]):
        verify = step % 4 != 3
        seed = rng.random()
        outs = []
        for raw, d in drafters.items():
            monkeypatch.setenv(FLAG, raw)
            chunk, nt, md, rows = _toy_step(random.Random(seed), n)
            nt = nt.to(nt_dtype)
            d.runner.input_batch.num_reqs = n
            d.draft_chunks = [chunk]
            runner = _glue_runner(d)
            state = SimpleNamespace(spec_decode_metadata_list=[md], num_reqs_list=[n])
            if raw != "0" and verify:
                d.glue_fold_request = runner._glue_fold_request([nt], state)
            drafts = d.propose(
                None, [], None, None, return_device=True, next_tokens_per_chunk=[nt]
            )
            if raw != "0" and d.folded_glue is not None:
                consumed += 1
            src, idx, rej, ndraft = runner._fused_spec_substitution(
                drafts[0], nt, n, md, True
            )
            outs.append((drafts[0], src[0], rej, d.kv_cache.clone(), idx, ndraft))
        (d0, s0, r0, k0, i0, n0), (d1, s1, r1, k1, i1, n1) = outs
        assert d0.dtype == d1.dtype and torch.equal(d0, d1)
        assert torch.equal(s0, s1) and torch.equal(r0, r1)
        assert torch.equal(k0, k1) and i0 == i1 and n0 == n1
    plan = on._glue_fold_plan()
    assert plan and calls["plain"] == 0  # every toy bucket is covered
    assert calls["folded"] == 12
    assert consumed == (9 if nt_dtype == torch.int32 else 0)


def _precompile_counts(monkeypatch, max_seqs, pads, most, flag):
    """Run DFlashProposer.precompile with the device work stubbed; count
    the plain / gluefold forwards it compiles, by (bucket, use_max)."""
    monkeypatch.setenv(FLAG, flag)
    monkeypatch.setenv("TPU_DRAFT_BUCKET_STEP", "32")
    for name in ("set_forward_context", "set_vllm_model_wrapper_context"):
        monkeypatch.setattr(dflash_mod, name, lambda *a, **k: contextlib.nullcontext())
    monkeypatch.setattr(dflash_mod, "synchronize_tensors", lambda *a, **k: None)
    p = object.__new__(DFlashProposer)
    p.speculative_config = SimpleNamespace(num_speculative_tokens=_K)
    p.vllm_config = None
    p.draft_model = object()
    p.runner = _geometry(max_seqs, pads, most)
    p.runner._precompile_timed = lambda name: contextlib.nullcontext()
    p.runner.max_num_blocks_per_req = 4
    p.runner.num_blocks_per_most_len_req = 2
    if most:
        p.runner.num_reqs_most_model_len = p.runner.max_num_reqs
    p._dummy_precompute_and_update_kv_cache = lambda **kw: None
    p._build_attn_metadata_for_draft = lambda **kw: {}
    seen = {"plain": [], "folded": []}

    def plain(self, ids, pos, bs):
        seen["plain"].append(ids.shape[0])
        return torch.zeros(ids.shape[0] // bs, bs - 1), None

    def fold(self, ids, pos, bs, nt, nd, rows, src_len, rej_len):
        seen["folded"].append((ids.shape[0], rows, tuple(nt.shape)))
        return torch.zeros(ids.shape[0] // bs, bs - 1), None, None, None

    monkeypatch.setattr(DFlashProposer, "_dflash_forward_and_sample", plain)
    monkeypatch.setattr(DFlashProposer, "_dflash_forward_sample_glue", fold)
    p.precompile()
    return p, seen


# c4 / c16 served geometry: token buckets incl. TPU_TOKEN_BUCKET_EXTRA.
_SERVED_PADS = sorted(
    {
        4,
        8,
        16,
        24,
        32,
        48,
        64,
        96,
        128,
        256,
        384,
        512,
        1024,
        1536,
        2048,
        2560,
        3072,
        4096,
        5120,
        6144,
        7168,
        8192,
    }
)


@pytest.mark.parametrize("max_seqs", [4, 16, 64])
@pytest.mark.parametrize("most", [False, True])
def test_gluefold_replaces_plain_forward_executables(monkeypatch, max_seqs, most):
    off, seen_off = _precompile_counts(monkeypatch, max_seqs, _SERVED_PADS, most, "1")
    on, seen_on = _precompile_counts(
        monkeypatch, max_seqs, _SERVED_PADS, most, "1+gluefold"
    )
    counts = on.draft_forward_executables()
    # Replacement: one program per (bucket, variant) either way.
    assert len(seen_off["plain"]) == counts["unfolded_off"] and not seen_off["folded"]
    assert len(seen_on["plain"]) == counts["unfolded"]
    assert len(seen_on["folded"]) == counts["folded"]
    assert counts["unfolded"] + counts["folded"] == counts["unfolded_off"]
    plan = on._glue_fold_plan()
    assert not set(seen_on["plain"]) & set(plan)  # no plain forward where folded
    assert {b for b, _, _ in seen_on["folded"]} == set(plan) & set(seen_off["plain"])
    # Every request count a served single-chunk verify step carries lands
    # on a covered bucket with the rows its sampler pads to.
    for n in range(1, max_seqs + 1):
        bucket = on._get_padded_len(n * on.block_size)
        assert plan.get(bucket) == _get_padded_num_reqs_with_upper_limit(
            n, on.runner.max_num_reqs
        ), (n, bucket, plan)
    print(f"max_seqs={max_seqs} most={most} executables {counts}")


def test_flag_parse_folds_explicit(monkeypatch):
    monkeypatch.setenv(FLAG, "1")
    assert not sample_host_fast.enabled("gluefold")
    monkeypatch.setenv(FLAG, "1+gluefold")
    assert sample_host_fast.enabled("gluefold") and sample_host_fast.enabled("prev")
    monkeypatch.setenv(FLAG, "1+gluefold+kvfold")  # kvfold: accepted, ignored
    assert sample_host_fast.enabled("gluefold")


def test_logs_levers_on_and_first_use_once(monkeypatch, caplog):
    import logging

    from vllm_torchtpu.runner import sample_host_fast as shf

    shf._parse.cache_clear()
    monkeypatch.setattr(shf, "_HIT", set())
    monkeypatch.setenv("TPU_SAMPLE_HOST_FAST", "1+gluefold")
    with caplog.at_level(logging.INFO, logger=shf.logger.name):
        assert shf.enabled("draftbt")
        assert shf.enabled("draftbt")
        assert shf.enabled("gluefold")
        assert not shf.enabled("kvfold")
    text = caplog.text
    assert text.count("levers on") == 1
    assert "'gluefold'" in text and "'padmask'" in text
    assert text.count("lever draftbt reached") == 1
    assert text.count("lever gluefold reached") == 1
    assert "lever kvfold reached" not in text
    shf._parse.cache_clear()
