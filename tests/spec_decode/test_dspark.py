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
import contextlib
import functools
import inspect
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest
import torch

from tests.distributed.tpu_test_utils import run_in_isolated_process
from vllm_torchtpu.layers.adapter.custom_ops import draft_probs_update_op
from vllm_torchtpu.runner.speculative_decoding_manager import (
    SpeculativeDecodingManager,
)
from vllm_torchtpu.runner.tpu_runner import TPUModelRunner
from vllm_torchtpu.spec_decode import dflash as dflash_module
from vllm_torchtpu.spec_decode import dspark as dspark_module
from vllm_torchtpu.spec_decode.dflash import DFlashProposer
from vllm_torchtpu.spec_decode.dspark import DraftMarkovArgmax, DSparkProposer
from vllm_torchtpu.spec_decode.utils import sample_draft_tokens


class _FakeHFConfig:
    """to_dict() reflects attribute writes, like a transformers config."""

    def __init__(self, d):
        self._d = dict(d)

    def to_dict(self):
        out = dict(self._d)
        if hasattr(self, "dflash_config"):
            out["dflash_config"] = self.dflash_config
        return out


def _make_proposer(
    hf_dict, num_speculative_tokens=4, tensor_parallel_size=1, **spec_fields
):
    # The vLLM 0.29 drafting fields at their defaults; tests override them.
    fields = dict(
        draft_tensor_parallel_size=1,
        draft_sample_method="greedy",
        enable_adaptive_verification=False,
        dspark_draft_topk=None,
    )
    fields.update(spec_fields)
    speculative_config = SimpleNamespace(
        num_speculative_tokens=num_speculative_tokens,
        draft_model_config=SimpleNamespace(hf_config=_FakeHFConfig(hf_dict)),
        **fields,
    )
    vllm_config = SimpleNamespace(
        speculative_config=speculative_config,
        model_config=SimpleNamespace(max_model_len=2048),
        compilation_config=SimpleNamespace(
            static_forward_context={
                "model.layers.0.self_attn": mock.MagicMock(),
            },
            fast_moe_cold_start=False,
        ),
        parallel_config=SimpleNamespace(
            data_parallel_size=1,
            tensor_parallel_size=tensor_parallel_size,
            is_moe_model=False,
            use_sequence_parallel_moe=False,
        ),
    )
    runner = mock.MagicMock()
    runner.device = torch.device("cpu")
    return DSparkProposer(runner=runner, vllm_config=vllm_config)


_LAYER_IDS = {"dspark_target_layer_ids": [1, 15, 30]}


def test_noise_resolution_and_dense_block():
    p = _make_proposer(
        {
            "dspark_noise_token_id": 7,
            "dspark_block_size": 4,
            **_LAYER_IDS,
        }
    )
    assert p.mask_token_id == 7
    assert p.sample_from_anchor
    assert p._query_block_size(4) == 4
    # propose() sizes the query block via this property, so the dense
    # override must reach it (K slots, not DFlash's 1 + K).
    assert p.block_size == 4


def test_bonus_anchor_keeps_dflash_layout():
    p = _make_proposer(
        {
            "mask_token_id": 5,
            "sample_from_anchor": False,
            **_LAYER_IDS,
        }
    )
    assert not p.sample_from_anchor
    assert p._query_block_size(4) == 5
    assert p.block_size == 5


@pytest.mark.parametrize(
    "field,value",
    [
        ("dspark_draft_topk", 8),
    ],
)
def test_warns_on_unsupported_drafting_options(field, value):
    with mock.patch("vllm_torchtpu.spec_decode.dspark.logger") as log:
        p = _make_proposer(
            {
                "dspark_noise_token_id": 7,
                "dspark_block_size": 4,
                **_LAYER_IDS,
            },
            **{field: value},
        )
    # Drafting stays over the fixed K-token block.
    assert p.block_size == 4
    log.warning.assert_called_once()
    assert "does not support" in log.warning.call_args.args[0]


@pytest.mark.parametrize("rejection_sample_method", ["standard", "synthetic"])
def test_probabilistic_drafting_under_any_rejection_method(rejection_sample_method):
    # As upstream: synthetic rejection still gets q for its recovery step.
    with mock.patch("vllm_torchtpu.spec_decode.dspark.logger") as log:
        p = _make_proposer(
            {"dspark_noise_token_id": 7, **_LAYER_IDS},
            draft_sample_method="probabilistic",
            rejection_sample_method=rejection_sample_method,
        )
    assert p.probabilistic is True
    # Supported now: no "does not support" warning either way.
    log.warning.assert_not_called()
    assert p._draft_probs_buf is None  # allocated at first use, in precompile


def test_greedy_drafting_is_the_default():
    p = _make_proposer({"dspark_noise_token_id": 7, **_LAYER_IDS})
    assert p.probabilistic is False


def test_sampling_drafter_is_a_dspark_drafter_that_samples():
    """Only a DSpark drafter with probabilistic drafting on makes the verify
    take q; a greedy one, another drafter or none does not."""
    sampling = object.__new__(DSparkProposer)
    sampling.probabilistic = True
    greedy = object.__new__(DSparkProposer)
    greedy.probabilistic = False
    assert dspark_module.sampling_drafter(sampling) is sampling
    assert dspark_module.sampling_drafter(greedy) is None
    assert dspark_module.sampling_drafter(object.__new__(DFlashProposer)) is None
    assert dspark_module.sampling_drafter(mock.MagicMock(probabilistic=True)) is None
    assert dspark_module.sampling_drafter(None) is None


@pytest.fixture(autouse=True)
def _host_draft_probs_write(monkeypatch):
    # The q buffer write is a donating TPU op; on the host, copy the rows.
    def write(buffer, rows, start):
        buffer[int(start[0]) : int(start[0]) + rows.shape[0]] = rows

    monkeypatch.setattr(dspark_module, "write_draft_probs_rows", write)


@pytest.fixture(autouse=True)
def _host_draft_probs_gather(monkeypatch):
    # The q gather is a compiled TPU program; on the host, run its body.
    monkeypatch.setattr(
        dspark_module,
        "_gather_draft_probs",
        inspect.unwrap(dspark_module._gather_draft_probs),
    )


def _verify_md(draft_lengths, paddings=(8, 16)):
    """The verify chunk metadata get_spec_decode_metadata builds for
    requests with these draft counts."""
    runner = mock.MagicMock()
    runner.device = torch.device("cpu")
    runner.arange_np = np.arange(64, dtype=np.int32)
    runner.num_tokens_paddings = list(paddings)
    num_draft_tokens = np.asarray(draft_lengths, dtype=np.int32)
    cu_num_scheduled = np.cumsum(num_draft_tokens + 1, dtype=np.int32)
    runner.input_ids_cpu = torch.zeros(int(cu_num_scheduled[-1]), dtype=torch.int32)
    return SpeculativeDecodingManager(runner).get_spec_decode_metadata(
        num_draft_tokens, cu_num_scheduled, padded_num_reqs=len(draft_lengths)
    )


def _gather(p, req_ids, draft_lengths):
    md = _verify_md(draft_lengths)
    return p.gather_draft_probs(
        req_ids, md.draft_lengths_cpu, md.segment_ids, md.group_indices
    )


def test_draft_probs_update_writes_the_rows_at_start():
    buffer = np.arange(6 * 2 * 3, dtype=np.float32).reshape(6, 2, 3)
    rows = -np.ones((2, 2, 3), dtype=np.float32)
    out = np.asarray(
        draft_probs_update_op._compute_draft_probs_update(
            buffer, rows, np.array([3], dtype=np.int32)
        )
    )
    expected = buffer.copy()
    expected[3:5] = rows
    np.testing.assert_array_equal(out, expected)


def _probabilistic_proposer(num_reqs, K=3, V=5, all_greedy=False, max_num_reqs=12):
    p = _make_proposer(
        {"dspark_noise_token_id": 7, **_LAYER_IDS},
        num_speculative_tokens=K,
        draft_sample_method="probabilistic",
        rejection_sample_method="standard",
    )
    p.vllm_config.model_config.get_vocab_size = lambda: V
    p.vllm_config.model_config.dtype = torch.bfloat16
    p.runner.device = torch.device("cpu")
    p.runner.speculative_config = p.speculative_config
    p.runner._max_spec_verify_len = functools.partial(
        TPUModelRunner._max_spec_verify_len, p.runner
    )
    p.runner.input_batch = SimpleNamespace(
        num_reqs=num_reqs,
        req_ids=[f"r{i}" for i in range(num_reqs)],
        temperature_cpu_tensor=torch.full((num_reqs,), 0.5),
        all_greedy=all_greedy,
    )
    # q buffer: max_num_reqs + 10 rows. 8 requests * 3-token blocks = 24
    # draft tokens pad to the 32-token bucket, so a chunk's q has at most
    # 32 // 3 = 10 rows (K = 3, dense block).
    p.runner.num_tokens_paddings = [16, 32, 64]
    p.runner.max_num_reqs = max_num_reqs
    p.runner.num_reqs_max_model_len = 8
    p.runner.num_reqs_most_model_len = None
    # What stage_h2d_upload touches on the runner.
    p.runner._registered_h2d_sources = set()
    p.runner._unfenced_h2d_sources = []
    p.runner._get_sampling_generator = lambda: None  # no device generator
    return p


def _recording_context(events):
    """A forward context for `_draft_forward` that records entry and exit."""

    @contextlib.contextmanager
    def forward_context():
        events.append("enter")
        yield
        events.append("exit")

    return forward_context


def test_draft_forward_samples_and_records_q_per_chunk():
    K, V = 3, 5
    p = _probabilistic_proposer(num_reqs=3, K=K, V=V)
    # Distinct temperatures, one of them greedy, so each chunk must read
    # its own requests'.
    p.runner.input_batch.temperature_cpu_tensor = torch.tensor([0.5, 0.0, 1.5])
    block_size = p.block_size  # dense layout: K
    # Two chunks: requests [0, 2) and [2, 3); row buckets 4 and 2.
    chunks = [
        SimpleNamespace(start_index=0, num_reqs=2),
        SimpleNamespace(start_index=2, num_reqs=1),
    ]
    rows_per_chunk = [4, 2]
    calls = []
    events = []

    def fake_logits_graph(
        input_ids, positions, block_size, *, return_logits=False, greedy_chain=True
    ):
        assert return_logits, "a sampled batch runs the logits variant"
        assert not greedy_chain, "off EP-DP lockstep it skips the greedy chain"
        events.append("forward")
        return None, None, torch.zeros((input_ids.shape[0], V))

    def fake_sample_graph(logits, input_ids, block_size, temperatures, uniform):
        events.append("sample")
        rows = logits.shape[0] // block_size
        calls.append((rows, temperatures.squeeze(1).tolist(), tuple(uniform.shape)))
        probs = torch.arange(rows * K * V, dtype=torch.float32).view(rows, K, V)
        return torch.zeros((rows, K), dtype=torch.int64), probs

    sampling_inputs = p._draft_sampling_inputs

    def recorded_sampling_inputs(rows, chunk):
        events.append("inputs")
        return sampling_inputs(rows, chunk)

    p._dflash_forward_and_sample = fake_logits_graph
    p._markov_sample_probs = fake_sample_graph
    p._draft_sampling_inputs = recorded_sampling_inputs
    for chunk, rows in zip(chunks, rows_per_chunk):
        ids = torch.zeros(rows * block_size, dtype=torch.int32)
        events.clear()
        out, _ = p._draft_forward(_recording_context(events), ids, ids, chunk)
        assert out.shape == (rows, K)
        # Sampling inputs are built before the forward context, and sampling
        # runs after it.
        assert events == ["inputs", "enter", "forward", "exit", "sample"]
    # Each chunk's temperature upload, then its q's start row, holds its
    # host source until the runner's next input-staging fence.
    staged = [host.tolist() for host, _ in p.runner._unfenced_h2d_sources]
    assert staged == [[0.5, 0.0, 0.0, 0.0], [0], [1.5, 0.0], [2]]

    # Live rows carry the request temperature, padding rows draft greedily;
    # the noise is [K, rows, V] so every Markov step reads a contiguous slice.
    assert calls[0] == (4, [0.5, 0.0, 0.0, 0.0], (K, 4, V))
    assert calls[1] == (2, [1.5, 0.0], (K, 2, V))
    # Each chunk's q starts at the requests drafted before it; chunk 1
    # overwrites chunk 0's padding rows.
    probs = [
        torch.arange(rows * K * V, dtype=torch.float32).view(rows, K, V)
        for rows in rows_per_chunk
    ]
    buffer = p._draft_probs_buf
    assert buffer.shape == (12 + 10, K, V)
    assert torch.equal(buffer[0:2], probs[0][:2])
    assert torch.equal(buffer[2:4], probs[1])
    assert p._draft_probs_rows == {"r0": 0, "r1": 1, "r2": 2}

    # Verify-time gather: request-major, the first n steps of each request,
    # in the verify chunk's order; zero-draft requests take no slots. 2 + 0
    # + 3 drafts and a bonus each make 8 logits, the 8-row bucket.
    staged_before = len(p.runner._unfenced_h2d_sources)
    q = _gather(p, ["r2", "r0", "r1"], [2, 0, 3])
    # r2 -> buffer row 2, steps 0-1; r0 -> none; r1 -> row 1, steps 0-2.
    rows, steps = [2, 2, 1, 1, 1], [0, 1, 0, 1, 2]
    assert torch.equal(q[:5], buffer[rows, steps])
    assert q.shape == (8, V)
    # Padding slots read buffer row 0, step 0: finite.
    assert torch.equal(q[5:], buffer[0, 0].expand(3, V))
    # The only upload is the per-request row table, by position in the
    # chunk; the per-token indices come from the verify metadata.
    ((table, _),) = p.runner._unfenced_h2d_sources[staged_before:]
    assert table.tolist() == [2, 0, 1] + [0] * 10
    # A request this proposer did not draft disables q for the chunk.
    assert _gather(p, ["r9"], [1]) is None
    assert _gather(p, ["r0", "r9"], [1, 1]) is None
    assert _gather(p, ["r0"], [0]) is None


def test_lockstep_greedy_batch_runs_the_sampling_ranks_draft_program():
    # Under EP-DP lockstep an all-greedy batch drafts its greedy tokens with
    # the logits variant, the program a sampling rank runs, and keeps no q.
    p = _probabilistic_proposer(num_reqs=2, all_greedy=True)
    p._dp_lockstep_sharded = lambda: True
    greedy_tokens = torch.tensor([[1, 2, 3], [4, 5, 6]])
    p._dflash_forward_and_sample = mock.MagicMock(
        return_value=(greedy_tokens, None, torch.zeros(1))
    )
    p._markov_sample_probs = mock.MagicMock(side_effect=AssertionError)
    p._draft_sampling_inputs = mock.MagicMock(side_effect=AssertionError)
    chunk = SimpleNamespace(start_index=0, num_reqs=2)
    ids = torch.zeros(2 * p.block_size, dtype=torch.int32)
    events = []
    out, _ = p._draft_forward(_recording_context(events), ids, ids, chunk)
    assert out is greedy_tokens
    assert events == ["enter", "exit"]
    assert p._dflash_forward_and_sample.call_args.kwargs == {"return_logits": True}
    assert p._draft_probs_rows == {}


def test_draft_forward_stays_greedy_for_greedy_batches():
    p = _probabilistic_proposer(num_reqs=2, all_greedy=True)
    greedy_tokens = torch.tensor([[1, 2, 3], [4, 5, 6]])
    p._dflash_forward_and_sample = mock.MagicMock(return_value=(greedy_tokens, None))
    p._markov_sample_probs = mock.MagicMock(side_effect=AssertionError)
    # Nothing to build for greedy drafting.
    p._draft_sampling_inputs = mock.MagicMock(side_effect=AssertionError)
    chunk = SimpleNamespace(start_index=0, num_reqs=2)
    ids = torch.zeros(2 * p.block_size, dtype=torch.int32)
    events = []
    out, aux = p._draft_forward(_recording_context(events), ids, ids, chunk)
    assert out is greedy_tokens
    assert events == ["enter", "exit"]
    assert aux is None
    assert p._dflash_forward_and_sample.call_args.kwargs == {}  # greedy variant
    assert p._draft_probs_rows == {}
    assert _gather(p, ["r0"], [1]) is None


@pytest.mark.parametrize("probabilistic", [True, False])
@pytest.mark.parametrize(
    "max_num_reqs,most_reqs,rows,verify_rows",
    [
        # A chunk's q has the largest draft bucket's rows, not its requests':
        # 10 (see _probabilistic_proposer). Longest verify chunk:
        # 8 * (K + 1) = 32 logits.
        (8, None, 10, 32),
        # Two chunks. Verify: 12 * (K + 1) = 48 logits pad to 64.
        (12, None, 10, 64),
        # Three chunks. Verify: 24 * (K + 1) = 96 logits, clamped to the
        # largest bucket, 64.
        (24, None, 10, 64),
        # A 16-request most-model-len chunk: 48 draft tokens pad to 64, so
        # 64 // 3 = 21 rows. The buffer still holds max_num_reqs requests
        # plus one chunk's padding, not 21 rows for each of the two
        # max-model-len chunks.
        (16, 16, 21, 64),
    ],
)
def test_probabilistic_hbm_reserve_counts_buffer_q_noise_logits_and_gathered_q(
    probabilistic, max_num_reqs, most_reqs, rows, verify_rows
):
    K, V = 3, 5
    p = _probabilistic_proposer(num_reqs=1, K=K, V=V, max_num_reqs=max_num_reqs)
    p.runner.num_reqs_most_model_len = most_reqs
    p.probabilistic = probabilistic
    # float32: the buffer (max_num_reqs + rows), one chunk's q and noise (rows
    # each), one verify chunk's q. bfloat16: one chunk's draft logits, a
    # row per query slot (K slots, dense block).
    q_bytes = 4 * V * (K * (max_num_reqs + 3 * rows) + verify_rows)
    logits_bytes = 2 * V * rows * K
    expected = q_bytes + logits_bytes if probabilistic else 0
    assert p.probabilistic_hbm_reserve_bytes() == expected
    if probabilistic:
        # initialize_kv_cache raising the request caps after the reserve
        # does not grow the buffer past what the reserve counted.
        p.runner.num_reqs_max_model_len = max_num_reqs
        p.runner.num_reqs_most_model_len = max_num_reqs
        assert p._draft_probs_buffer().shape == (max_num_reqs + rows, K, V)


def test_requests_past_the_buffer_keep_no_q():
    # The buffer holds max_num_reqs (8) + 10 rows. Chunks holding more than
    # max_num_reqs requests leave the last one's q out; it verifies one-hot.
    K, V = 3, 5
    p = _probabilistic_proposer(num_reqs=10, K=K, V=V, max_num_reqs=8)
    with mock.patch.object(dspark_module, "logger") as log:
        for start_index, num_reqs in ((0, 8), (8, 1), (9, 1)):
            p._record_draft_probs(
                SimpleNamespace(start_index=start_index, num_reqs=num_reqs),
                torch.ones((10, K, V)),
            )
    log.warning_once.assert_called_once()
    assert p._draft_probs_rows == {f"r{i}": i for i in range(9)}
    assert _gather(p, ["r9"], [1]) is None
    assert _gather(p, ["r8"], [1]) is not None


@pytest.mark.parametrize(
    "bucket,sampled",
    [
        # 32 // 3 = 10 rows, the most the HBM reserve counted: sampled.
        (32, True),
        # 64 // 3 = 21 rows > 10: greedy only.
        (64, False),
    ],
)
def test_draft_buckets_sample_up_to_the_reserved_rows(monkeypatch, bucket, sampled):
    # initialize_kv_cache can raise the request caps after the HBM reserve
    # counted 10-row chunks. A larger draft bucket then drafts greedily, in
    # precompile and in a live step, so the reserve still covers what
    # drafting holds; a bucket at the counted rows still samples.
    K, V = 3, 5
    p = _probabilistic_proposer(num_reqs=24, K=K, V=V, max_num_reqs=24)
    p.probabilistic_hbm_reserve_bytes()
    p.runner.num_reqs_max_model_len = 24  # 72 draft tokens
    assert max(p.draft_forward_buckets()) == 72  # 24 rows
    p._dp_lockstep_sharded = lambda: False
    p.runner.mesh = None
    p.runner._dp_num_tokens_across_dp = lambda num_tokens: None
    p._build_attn_metadata_for_draft = mock.MagicMock(return_value={})
    monkeypatch.setattr(dflash_module, "synchronize_tensors", lambda *a, **k: None)
    warn = mock.MagicMock()
    monkeypatch.setattr(dspark_module.logger, "warning", warn)
    calls = []

    def forward(
        input_ids, positions, block_size, *, return_logits=False, greedy_chain=True
    ):
        tokens = torch.zeros((input_ids.shape[0] // block_size, K), dtype=torch.int64)
        if not return_logits:
            calls.append("greedy")
            return tokens, None
        # "logits-only" skips the greedy chain.
        calls.append("logits" if greedy_chain else "logits-only")
        logits = torch.zeros((input_ids.shape[0], V))
        return (tokens if greedy_chain else None), None, logits

    def sample(logits, input_ids, block_size, temperatures, uniform):
        calls.append("sample")
        rows = logits.shape[0] // block_size
        return torch.zeros((rows, K), dtype=torch.int64), torch.zeros((rows, K, V))

    writes = []
    monkeypatch.setattr(
        dspark_module,
        "write_draft_probs_rows",
        lambda buffer, rows, start: writes.append((rows.shape[0], start.tolist())),
    )
    p._dflash_forward_and_sample = forward
    p._markov_sample_probs = sample
    rows = bucket // p.block_size
    p._dummy_draft_forward(
        num_tokens=bucket, use_max_model_len=True, sync=True, warmup=True
    )
    precompile = ["greedy", "logits-only", "sample"] if sampled else ["greedy"]
    assert calls == precompile
    assert writes == ([(rows, [0])] if sampled else [])
    # A live chunk at that bucket: rows - 1 requests pad to it.
    chunk = SimpleNamespace(start_index=0, num_reqs=rows - 1)
    ids = torch.zeros(rows * p.block_size, dtype=torch.int32)
    p._draft_forward(contextlib.nullcontext, ids, ids, chunk)
    if sampled:
        assert calls == precompile + ["logits-only", "sample"]
        assert writes == [(rows, [0])] * 2
        assert p._draft_probs_rows == {f"r{r}": r for r in range(rows - 1)}
        warn.assert_not_called()
    else:
        assert calls == precompile + ["greedy"]
        assert writes == []
        assert p._draft_probs_rows == {}
        # The fallback says so once, with the reserved and the largest row
        # counts, though precompile and the live step both fell back.
        warn.assert_called_once_with(mock.ANY, 10, 24, 10)


def test_warmup_draft_probs_runs_the_verify_gather(monkeypatch):
    # Precompile warms the compiled gather a verify chunk runs, at the
    # verify length.
    K, V = 3, 5
    p = _probabilistic_proposer(num_reqs=1, K=K, V=V)
    gathers = []
    gather = dspark_module._gather_draft_probs

    def recorded(buffer, request_rows, segment_ids, group_indices):
        gathers.append(
            (tuple(buffer.shape), tuple(request_rows.shape), segment_ids.shape[0])
        )
        return gather(buffer, request_rows, segment_ids, group_indices)

    monkeypatch.setattr(dspark_module, "_gather_draft_probs", recorded)
    q = p.warmup_draft_probs(
        torch.zeros(16, dtype=torch.int64), torch.zeros(16, dtype=torch.int32)
    )
    assert q.shape == (16, V) and q.dtype == torch.float32
    (table, _) = p.runner._unfenced_h2d_sources[-1]
    assert table.tolist() == [0] * 13
    p._draft_probs_rows = {"r0": 0}
    assert _gather(p, ["r0"], [3]) is not None
    # The same shapes but the verify length: the same compiled program.
    assert gathers == [((12 + 10, K, V), (13,), 16), ((12 + 10, K, V), (13,), 8)]


@pytest.mark.parametrize(
    "sync,warmup,lockstep,graphs",
    [
        (True, True, False, ["greedy", "logits-only", "sample"]),
        # Under lockstep no live forward runs the greedy graph, and the
        # sampling forward keeps the greedy chain a padding replay runs.
        (True, True, True, ["logits", "sample"]),
        # Syncing without warmup (profile_draft_ms) runs one graph.
        (True, False, False, ["greedy"]),
        (False, False, False, ["greedy"]),
        (False, False, True, ["logits"]),
    ],
)
def test_dummy_draft_forward_precompiles_the_probabilistic_programs(
    monkeypatch, sync, warmup, lockstep, graphs
):
    # Precompile (warmup) runs the greedy graph, its logits variant and the
    # sampling program, or the first sampled step compiles while serving.
    # A non-warmup forward (profile_draft_ms or padding replay) runs the greedy
    # graph, or under EP-DP lockstep the logits variant a sampling rank runs,
    # so the ranks' programs match.
    K, V = 3, 5
    p = _probabilistic_proposer(num_reqs=1, K=K, V=V)
    p._dp_lockstep_sharded = lambda: lockstep
    p.runner.mesh = None
    p.runner._dp_num_tokens_across_dp = lambda num_tokens: None
    p._build_attn_metadata_for_draft = mock.MagicMock(return_value={})
    monkeypatch.setattr(dflash_module, "synchronize_tensors", lambda *a, **k: None)
    calls = []

    def forward(
        input_ids, positions, block_size, *, return_logits=False, greedy_chain=True
    ):
        tokens = torch.zeros((input_ids.shape[0] // block_size, K), dtype=torch.int64)
        if not return_logits:
            calls.append("greedy")
            return tokens, None
        # "logits-only" skips the greedy chain.
        calls.append("logits" if greedy_chain else "logits-only")
        logits = torch.zeros((input_ids.shape[0], V))
        return (tokens if greedy_chain else None), None, logits

    def sample(logits, input_ids, block_size, temperatures, uniform):
        calls.append("sample")
        rows = logits.shape[0] // block_size
        return torch.zeros((rows, K), dtype=torch.int64), torch.zeros((rows, K, V))

    writes = []
    monkeypatch.setattr(
        dspark_module,
        "write_draft_probs_rows",
        lambda buffer, rows, start: writes.append((rows.shape[0], start.tolist())),
    )
    p._dflash_forward_and_sample = forward
    p._markov_sample_probs = sample
    p._dummy_draft_forward(
        num_tokens=2 * p.block_size,
        use_max_model_len=True,
        sync=sync,
        warmup=warmup,
    )
    assert calls == graphs
    # Precompile also writes the bucket's q to the buffer, which compiles
    # that write; it records no q for any request.
    assert writes == ([(2, [0])] if warmup else [])
    assert p._draft_probs_rows == {}


# The test below runs on the chip in a spawned child, as the LoRA slot write's
# do (test_lora_slot_update_op.py).


def _q_buffer_compiles_per_shape_on_tpu():
    K, V, tpu = 3, 5, "tpu"
    host = torch.zeros((2 * 10, K, V))
    buffer = host.to(tpu)

    def write(rows, start):
        q = torch.randn((rows, K, V))
        host[start : start + rows] = q
        with torch.no_grad():
            draft_probs_update_op.write_draft_probs_rows(
                buffer, q.to(tpu), torch.tensor([start], dtype=torch.int32).to(tpu)
            )

    def gather(request_rows, segment_ids, group_indices):
        return dspark_module._gather_draft_probs(
            buffer,
            torch.tensor(request_rows, dtype=torch.int32).to(tpu),
            torch.tensor(segment_ids, dtype=torch.int64).to(tpu),
            torch.tensor(group_indices, dtype=torch.int32).to(tpu),
        )

    write(4, 0)
    gather([0] * 11, [0] * 8, [0] * 8).cpu()
    torch.accelerator.synchronize()
    compiles = torch.tpu._get_cache_stats().num_compilations
    # Another start row, and another verify chunk of the same length:
    # requests at buffer rows 10 and 1 with 2 and 3 drafts, then padding
    # slots of segment 2.
    write(4, 10)
    segment_ids = [0, 0, 1, 1, 1, 2, 2, 2]
    steps = [0, 1, 0, 1, 2, 0, 0, 0]
    q = gather([10, 1] + [0] * 9, segment_ids, steps)
    torch.accelerator.synchronize()
    assert torch.tpu._get_cache_stats().num_compilations == compiles
    assert torch.equal(buffer.cpu(), host)
    rows = [10, 10, 1, 1, 1, 0, 0, 0]
    assert torch.equal(q.cpu(), host[rows, steps])


@pytest.mark.tpu_test
@pytest.mark.spawns_tpu_workers
def test_q_buffer_write_and_gather_compile_once_per_shape_on_tpu():
    """The buffer write compiles once per chunk size and the gather once per
    verify length, whatever the start row or the rows gathered, and both read
    and write the caller's buffer."""
    run_in_isolated_process(_q_buffer_compiles_per_shape_on_tpu)


def _q_buffer_write_holds_no_second_copy_on_tpu():
    tpu = "tpu"
    # 128 MiB, so a second copy stands out from allocator noise.
    buffer = torch.zeros((16, 8, 1 << 18)).to(tpu)
    rows = torch.ones((2, 8, 1 << 18)).to(tpu)
    starts = [torch.tensor([s], dtype=torch.int32).to(tpu) for s in (0, 8)]
    draft_probs_update_op.write_draft_probs_rows(buffer, rows, starts[0])
    torch.accelerator.synchronize()
    before = torch.accelerator.memory_allocated(tpu)
    torch.accelerator.reset_peak_memory_stats(tpu)
    draft_probs_update_op.write_draft_probs_rows(buffer, rows, starts[1])
    torch.accelerator.synchronize()
    extra = torch.accelerator.max_memory_allocated(tpu) - before
    # A temporary the size of the rows (16 MiB) is allowed; a second buffer
    # (128 MiB) is not.
    assert extra < buffer.nbytes // 2, extra


@pytest.mark.tpu_test
@pytest.mark.spawns_tpu_workers
def test_q_buffer_write_holds_no_second_copy_on_tpu():
    """The buffer is donated, so a write updates it in place instead of
    allocating a new one next to it."""
    run_in_isolated_process(_q_buffer_write_holds_no_second_copy_on_tpu)


def _q_gather_then_write_reads_the_old_rows_on_tpu():
    tpu = "tpu"
    K, V = 8, 1 << 15
    old = torch.rand((32, K, V))
    buffer = torch.zeros((64, K, V)).to(tpu)
    start = torch.tensor([0], dtype=torch.int32).to(tpu)
    draft_probs_update_op.write_draft_probs_rows(buffer, old.to(tpu), start)
    new = torch.ones((32, K, V)).to(tpu)
    rows = torch.arange(32).repeat_interleave(K)
    steps = torch.arange(K).repeat(32)
    request_rows = torch.arange(33, dtype=torch.int32).to(tpu)
    segment_ids, group_indices = rows.to(tpu), steps.to(torch.int32).to(tpu)
    torch.accelerator.synchronize()
    # As a serving step does: the verify gathers q, then the next propose
    # writes over the same rows, with no sync between them.
    q = dspark_module._gather_draft_probs(
        buffer, request_rows, segment_ids, group_indices
    )
    draft_probs_update_op.write_draft_probs_rows(buffer, new, start)
    assert torch.equal(q.cpu(), old[rows, steps])
    assert torch.equal(buffer[:32].cpu(), torch.ones((32, K, V)))


@pytest.mark.tpu_test
@pytest.mark.spawns_tpu_workers
def test_q_gather_then_write_reads_the_old_rows_on_tpu():
    """The donated write runs after a gather from the same buffer issued
    before it, so the verify reads the q it was drafted with."""
    run_in_isolated_process(_q_gather_then_write_reads_the_old_rows_on_tpu)


def test_propose_resets_q():
    p = _probabilistic_proposer(num_reqs=1, all_greedy=False)
    p._draft_probs_rows = {"stale": 0}
    p._draft_probs_next_row = 2
    with mock.patch(
        "vllm_torchtpu.spec_decode.dflash.DFlashProposer.propose", return_value=[]
    ) as base:
        p.propose(None, [], None, None)
    base.assert_called_once()
    assert p._draft_probs_rows == {} and p._draft_probs_next_row == 0


@pytest.mark.parametrize(
    "sample_from_anchor,trained_block,K,query_block",
    [
        (True, 5, 6, 6),  # DeepSeek-V4-Pro-0813 served at K=6
        (True, 7, 4, 4),
        (False, 7, 4, 5),  # bonus-anchor layout keeps 1 + K
    ],
)
def test_k_need_not_match_checkpoint_block(
    sample_from_anchor, trained_block, K, query_block
):
    # The query block follows K whatever block the checkpoint was trained
    # at; the mismatch is allowed but warned about.
    hf = {
        "dspark_noise_token_id": 7,
        "dspark_block_size": trained_block,
        "sample_from_anchor": sample_from_anchor,
        **_LAYER_IDS,
    }
    with mock.patch("vllm_torchtpu.spec_decode.dspark.logger") as log:
        p = _make_proposer(hf, num_speculative_tokens=K)
    assert p.block_size == query_block
    log.warning.assert_called_once()
    assert "trained with block size" in log.warning.call_args.args[0]


@pytest.mark.parametrize(
    "block_key,sample_from_anchor,trained_block,K",
    [
        ("dspark_block_size", True, 4, 4),
        # Speculators-format checkpoints count the bonus anchor in block_size
        # and draft block_size - 1 tokens (e.g. dspark_qwen3_8b_block7, K=6).
        ("block_size", False, 7, 6),
    ],
)
def test_matching_checkpoint_block_does_not_warn(
    block_key, sample_from_anchor, trained_block, K
):
    hf = {
        "dspark_noise_token_id": 7,
        block_key: trained_block,
        "sample_from_anchor": sample_from_anchor,
        **_LAYER_IDS,
    }
    with mock.patch("vllm_torchtpu.spec_decode.dspark.logger") as log:
        _make_proposer(hf, num_speculative_tokens=K)
    log.warning.assert_not_called()


def test_missing_noise_token():
    with pytest.raises(ValueError, match="noise/mask token"):
        _make_proposer({})


def test_missing_target_layer_ids():
    with pytest.raises(ValueError, match="target layer ids"):
        _make_proposer({"dspark_noise_token_id": 7})


def test_target_layer_id_resolution_chain():
    # Aux ids (target + 1) take precedence and are shifted back down.
    p = _make_proposer(
        {
            "dspark_noise_token_id": 7,
            "eagle_aux_hidden_state_layer_ids": [2, 16, 31],
            "dspark_target_layer_ids": [9, 9, 9],
        }
    )
    assert p.dflash_config["target_layer_ids"] == [1, 15, 30]

    # Dense-checkpoint spelling.
    p = _make_proposer(
        {
            "dspark_noise_token_id": 7,
            "target_layer_ids": [3, 7],
        }
    )
    assert p.dflash_config["target_layer_ids"] == [3, 7]

    # An explicit dflash_config wins unchanged.
    p = _make_proposer(
        {
            "dspark_noise_token_id": 7,
            "dflash_config": {"target_layer_ids": [4, 8]},
            "dspark_target_layer_ids": [9, 9],
        }
    )
    assert p.dflash_config["target_layer_ids"] == [4, 8]


def test_no_forced_embedding_sharing():
    # A reduced-vocab DSpark draft owns its lm_head; load_model must honor
    # has_own_embed_tokens / has_own_lm_head instead of force-sharing.
    p = _make_proposer({"dspark_noise_token_id": 7, **_LAYER_IDS})
    assert p._force_share_target_embeddings is False


class _FakeBackbone:
    def __init__(self, confidence_head: bool):
        self.confidence_head = object() if confidence_head else None

    def __call__(self, input_ids, positions):
        rows = torch.arange(input_ids.shape[0], dtype=torch.float32)
        return torch.stack([rows, torch.zeros_like(rows)], dim=1)


class _FakeDraft:
    """A DSpark draft whose outputs name their inputs: hidden row t holds t,
    row t drafts token t + 1, and a confidence is 100 * row + previous token."""

    has_own_lm_head = False
    has_own_embed_tokens = False

    def __init__(self, vocab=16, confidence_head=True):
        self.vocab = vocab
        self.model = _FakeBackbone(confidence_head)

    def compute_draft_logits(self, hidden):
        rows = hidden[:, 0].long()
        return torch.nn.functional.one_hot((rows + 1) % self.vocab, self.vocab).float()

    def markov_embed(self, token_ids):
        return token_ids.float().unsqueeze(1)

    def markov_bias(self, markov_embed):
        return torch.zeros(markov_embed.shape[0], self.vocab)

    def map_draft_to_target(self, draft_ids):
        return draft_ids

    def compute_confidence(self, head_hidden, markov_embed):
        return 100 * head_hidden[:, 0] + markov_embed[:, 0]


@pytest.mark.parametrize(
    "enabled,confidence_head,uses_head,warns",
    [
        (True, True, True, False),
        (True, False, False, True),
        (False, True, False, False),
    ],
)
def test_adaptive_verification_needs_a_confidence_head(
    monkeypatch, enabled, confidence_head, uses_head, warns
):
    with mock.patch("vllm_torchtpu.spec_decode.dspark.logger") as log:
        p = _make_proposer(
            {"dspark_noise_token_id": 7, **_LAYER_IDS},
            enable_adaptive_verification=enabled,
        )
        draft = _FakeDraft(confidence_head=confidence_head)
        monkeypatch.setattr(
            DFlashProposer,
            "load_model",
            lambda self, target_model: setattr(self, "draft_model", draft),
        )
        p.load_model(None)
    assert p.use_confidence_head is uses_head
    assert log.warning.called is warns


def test_adaptive_verification_disabled_under_probabilistic_drafting(monkeypatch):
    # Confidence-head scoring runs inside the greedy draft graph only; the
    # probabilistic graph never computes it, so adaptive verification is
    # disabled rather than silently scored from the wrong tensor.
    with mock.patch("vllm_torchtpu.spec_decode.dspark.logger") as log:
        p = _make_proposer(
            {"dspark_noise_token_id": 7, **_LAYER_IDS},
            enable_adaptive_verification=True,
            draft_sample_method="probabilistic",
        )
        p.vllm_config.model_config.get_vocab_size = lambda: 16
        draft = _FakeDraft(confidence_head=True)
        monkeypatch.setattr(
            DFlashProposer,
            "load_model",
            lambda self, target_model: setattr(self, "draft_model", draft),
        )
        p.load_model(None)
    assert p.probabilistic is True
    assert p.use_confidence_head is False
    log.warning.assert_called_once()
    assert "adaptive verification" in log.warning.call_args.args[0].lower()


def test_reduced_vocab_drafter_keeps_adaptive_verification(monkeypatch):
    # A reduced-vocab drafter falls back to greedy drafting, so it runs the
    # greedy graph and keeps its confidence head.
    with mock.patch("vllm_torchtpu.spec_decode.dspark.logger") as log:
        p = _make_proposer(
            {"dspark_noise_token_id": 7, "draft_vocab_size": 8, **_LAYER_IDS},
            enable_adaptive_verification=True,
            draft_sample_method="probabilistic",
        )
        p.vllm_config.model_config.get_vocab_size = lambda: 16
        draft = _FakeDraft(confidence_head=True)
        monkeypatch.setattr(
            DFlashProposer,
            "load_model",
            lambda self, target_model: setattr(self, "draft_model", draft),
        )
        p.load_model(None)
    assert p.probabilistic is False
    assert p.use_confidence_head is True
    log.warning.assert_called_once()
    assert "full-vocab drafter" in log.warning.call_args.args[0]


@pytest.mark.parametrize(
    "draft_tp,target_tp,probabilistic,warning",
    [
        (1, 2, False, "sharded drafter"),
        (2, 2, True, "adaptive verification"),
    ],
)
def test_replicated_drafter_under_tp_drafts_greedily(
    monkeypatch, draft_tp, target_tp, probabilistic, warning
):
    # Each rank of a replicated drafter keeps its own q while the runner pins
    # the draft tokens to rank 0's, so it drafts greedily (and then keeps
    # adaptive verification); a sharded drafter samples.
    target_logger = (
        "vllm_torchtpu.spec_decode.dflash.logger"
        if warning == "sharded drafter"
        else "vllm_torchtpu.spec_decode.dspark.logger"
    )
    with mock.patch(target_logger) as log:
        p = _make_proposer(
            {"dspark_noise_token_id": 7, **_LAYER_IDS},
            enable_adaptive_verification=True,
            draft_sample_method="probabilistic",
            draft_tensor_parallel_size=draft_tp,
            tensor_parallel_size=target_tp,
        )
        p.vllm_config.model_config.get_vocab_size = lambda: 16
        draft = _FakeDraft(confidence_head=True)
        monkeypatch.setattr(
            DFlashProposer,
            "load_model",
            lambda self, target_model: setattr(self, "draft_model", draft),
        )
        p.load_model(None)
    assert p.probabilistic is probabilistic
    assert p.use_confidence_head is not probabilistic
    log.warning.assert_called_once()
    assert warning in log.warning.call_args.args[0]


class _ChainDraft(_FakeDraft):
    """A Markov bias that favors the token after the previous one, so every
    step depends on the token sampled before it."""

    def markov_bias(self, markov_embed):
        prev = markov_embed[:, 0].long()
        return 2.0 * torch.nn.functional.one_hot((prev + 1) % self.vocab, self.vocab)


@pytest.mark.parametrize("sample_from_anchor", [True, False])
def test_markov_sample_probs_samples_each_step_from_the_previous_sample(
    sample_from_anchor,
):
    K, V, rows = 3, 8, 4
    p = _make_proposer(
        {
            "dspark_noise_token_id": 7,
            "sample_from_anchor": sample_from_anchor,
            **_LAYER_IDS,
        },
        num_speculative_tokens=K,
    )
    p.draft_model = draft = _ChainDraft(vocab=V)
    block = p.block_size
    gen = torch.Generator().manual_seed(0)
    logits = torch.randn(rows * block, V, generator=gen)
    input_ids = torch.randint(0, V, (rows * block,), generator=gen)
    # Rows at T 0.5, 1, 2 and 0 (greedy).
    temperatures = torch.tensor([[0.5], [1.0], [2.0], [0.0]])
    uniform = torch.rand(K, rows, V, generator=gen)

    sample = inspect.unwrap(DSparkProposer._markov_sample_probs)
    tokens, q = sample(p, logits, input_ids, block, temperatures, uniform)

    assert tokens.shape == (rows, K) and q.shape == (rows, K, V)
    logits_3d = logits.view(rows, block, V)
    sample_start = 0 if sample_from_anchor else 1
    prev = input_ids.view(rows, block)[:, 0]
    sampled_off_argmax = False
    for step in range(K):
        step_logits = logits_3d[:, sample_start + step] + draft.markov_bias(
            draft.markov_embed(prev)
        )
        expected_tokens, expected_q = sample_draft_tokens(
            step_logits, temperatures, uniform[step]
        )
        assert torch.equal(tokens[:, step], expected_tokens), step
        assert torch.allclose(q[:, step], expected_q), step
        if step < K - 1:
            sampled_off_argmax |= bool(
                (expected_tokens != step_logits.argmax(dim=-1))[:-1].any()
            )
        prev = tokens[:, step]
    # A sampled row drew a non-argmax token that a later step reads, so a
    # chain fed its greedy token would differ.
    assert sampled_off_argmax


def test_draft_step_scores_each_slot_from_its_hidden_and_previous_token():
    p = _make_proposer(
        {"dspark_noise_token_id": 7, **_LAYER_IDS},
        num_speculative_tokens=3,
    )
    p.draft_model = _FakeDraft()
    forward = DSparkProposer._dflash_forward_and_sample.__wrapped__
    # Two requests of 3 dense slots: anchors 5 and 9, noise 7.
    input_ids = torch.tensor([5, 7, 7, 9, 7, 7])
    positions = torch.zeros(6, dtype=torch.int32)

    _, hidden = forward(p, input_ids, positions, 3)
    assert hidden.shape == (6, 2), "without the head the hidden states pass through"

    # The probabilistic variant drafts the same greedy chain and also hands
    # out the draft logits.
    drafts, hidden, logits = forward(p, input_ids, positions, 3, return_logits=True)
    assert drafts is not None
    assert drafts.tolist() == [[1, 2, 3], [4, 5, 6]]
    assert hidden.shape == (6, 2)
    assert torch.equal(logits, p.draft_model.compute_draft_logits(hidden))
    # Without the chain it hands out the same logits and no drafts.
    drafts, _, chainless_logits = forward(
        p, input_ids, positions, 3, return_logits=True, greedy_chain=False
    )
    assert drafts is None
    assert torch.equal(chainless_logits, logits)

    p.use_confidence_head = True
    drafts, confidence = forward(p, input_ids, positions, 3)
    assert drafts.tolist() == [[1, 2, 3], [4, 5, 6]]
    # Slot 0 follows the anchor, each later slot the token drafted before it.
    assert confidence.tolist() == [[5, 101, 202], [309, 404, 505]]


def test_proposal_confidences_are_taken_once():
    p = _make_proposer({"dspark_noise_token_id": 7, **_LAYER_IDS})
    p.use_confidence_head = True
    first, second = torch.ones(8, 4), torch.zeros(4, 4)
    p._observe_draft_aux(first, 0, SimpleNamespace(start_index=2, num_reqs=3))
    p._observe_draft_aux(second, 1, SimpleNamespace(start_index=5, num_reqs=1))
    taken = p.take_draft_confidences()
    assert taken is not None
    assert taken.chunks == [first, second]
    assert taken.spans == [(2, 3), (5, 1)]
    assert p.take_draft_confidences() is None


def test_a_new_proposal_replaces_untaken_confidences():
    p = _make_proposer({"dspark_noise_token_id": 7, **_LAYER_IDS})
    p.use_confidence_head = True
    p._observe_draft_aux(
        torch.ones(8, 4), 0, SimpleNamespace(start_index=0, num_reqs=8)
    )
    p._observe_draft_aux(
        torch.zeros(4, 4), 0, SimpleNamespace(start_index=1, num_reqs=2)
    )
    taken = p.take_draft_confidences()
    assert taken is not None
    assert taken.spans == [(1, 2)]


def test_draft_aux_is_dropped_without_the_confidence_head():
    p = _make_proposer({"dspark_noise_token_id": 7, **_LAYER_IDS})
    p._observe_draft_aux(
        torch.ones(8, 4), 0, SimpleNamespace(start_index=0, num_reqs=8)
    )
    assert p.take_draft_confidences() is None


class _ShardedFakeDraft(DraftMarkovArgmax, _FakeDraft):
    """_FakeDraft with a token-dependent Markov bias that supplies its own
    Markov argmax, simulating two ranks of half the vocab each."""

    def __init__(self, enable=True, vocab=16):
        super().__init__(vocab)
        self.enable = enable
        self.gathered_calls = 0

    def compute_draft_logits(self, hidden):
        self.gathered_calls += 1
        return self._logits(hidden)

    def _logits(self, hidden):
        rows = hidden[:, 0]
        return torch.cos(rows[:, None] * torch.arange(self.vocab)).round(decimals=1)

    def markov_bias(self, markov_embed):
        self.gathered_calls += 1
        return self._bias(markov_embed)

    def _bias(self, markov_embed):
        return torch.sin(markov_embed * torch.arange(self.vocab)).round(decimals=1)

    def enable_markov_argmax(self):
        return self.enable

    def markov_logits(self, hidden):
        return self._logits(hidden)

    def markov_argmax(self, logits, markov_embed):
        # Each simulated rank reduces its half to (max, global id); the first
        # rank with the largest max wins, as torch.argmax over the full row.
        scores = logits + self._bias(markov_embed)
        half = self.vocab // 2
        maxes, ids = [], []
        for r in range(2):
            local_max, local_idx = scores[:, r * half : (r + 1) * half].max(dim=-1)
            maxes.append(local_max)
            ids.append(local_idx + r * half)
        best = torch.stack(maxes, dim=-1).argmax(dim=-1, keepdim=True)
        return torch.stack(ids, dim=-1).gather(-1, best).squeeze(-1)


class _BiasedFakeDraft(_FakeDraft):
    """_FakeDraft with token-dependent logits and Markov bias, so a draft
    argmax that drops or misapplies the bias gives different drafts."""

    def compute_draft_logits(self, hidden):
        rows = hidden[:, 0]
        return torch.cos(rows[:, None] * torch.arange(self.vocab)).round(decimals=1)

    def markov_bias(self, markov_embed):
        return torch.sin(markov_embed * torch.arange(self.vocab)).round(decimals=1)


class _UnbiasedFakeDraft(_BiasedFakeDraft):
    def markov_bias(self, markov_embed):
        return torch.zeros(markov_embed.shape[0], self.vocab)


class _DefaultArgmaxDraft(DraftMarkovArgmax, _BiasedFakeDraft):
    """Opts in but keeps the mixin's default methods."""

    def enable_markov_argmax(self):
        return True


def _draft_with(
    monkeypatch, draft, sample_from_anchor=True, enable_adaptive_verification=False
):
    p = _make_proposer(
        {
            "dspark_noise_token_id": 7,
            "sample_from_anchor": sample_from_anchor,
            **_LAYER_IDS,
        },
        num_speculative_tokens=4,
        enable_adaptive_verification=enable_adaptive_verification,
    )
    monkeypatch.setattr(
        DFlashProposer,
        "load_model",
        lambda self, target_model: setattr(self, "draft_model", draft),
    )
    p.load_model(None)
    return p


_IDS = torch.tensor([5, 7, 7, 7, 9, 7, 7, 7, 3, 7, 7, 7])
_POSITIONS = torch.zeros(12, dtype=torch.int32)
# The same three requests in the bonus-anchor layout: K = 4 drafts from a
# 1 + K block whose anchor slot is not sampled.
_BONUS_IDS = torch.tensor([5, 7, 7, 7, 7, 9, 7, 7, 7, 7, 3, 7, 7, 7, 7])
_BONUS_POSITIONS = torch.zeros(15, dtype=torch.int32)
# (sample_from_anchor, block_size, input_ids, positions); K = 4 in both.
_LAYOUTS = pytest.mark.parametrize(
    "sample_from_anchor,block_size,ids,positions",
    [(True, 4, _IDS, _POSITIONS), (False, 5, _BONUS_IDS, _BONUS_POSITIONS)],
    ids=["dense", "bonus-anchor"],
)


@_LAYOUTS
@pytest.mark.parametrize("enable", [True, False])
def test_draft_markov_argmax_is_opt_in_and_exact(
    monkeypatch, enable, sample_from_anchor, block_size, ids, positions
):
    forward = DSparkProposer._dflash_forward_and_sample.__wrapped__

    reference = _draft_with(
        monkeypatch, _FakeDraft(), sample_from_anchor=sample_from_anchor
    )
    reference.draft_model = _ShardedFakeDraft(enable=False)
    expected, _ = forward(reference, ids, positions, block_size)
    assert expected.shape == (3, 4)

    draft = _ShardedFakeDraft(enable=enable)
    p = _draft_with(monkeypatch, draft, sample_from_anchor=sample_from_anchor)
    assert p.block_size == block_size
    assert p._draft_markov_argmax is enable
    drafts, _ = forward(p, ids, positions, block_size)
    assert drafts.tolist() == expected.tolist()
    # The drafter's path never calls compute_draft_logits or markov_bias.
    assert (draft.gathered_calls == 0) is enable


def test_default_markov_argmax_matches_the_proposer_path(monkeypatch):
    forward = DSparkProposer._dflash_forward_and_sample.__wrapped__
    expected, _ = forward(
        _draft_with(monkeypatch, _BiasedFakeDraft()), _IDS, _POSITIONS, 4
    )
    unbiased, _ = forward(
        _draft_with(monkeypatch, _UnbiasedFakeDraft()), _IDS, _POSITIONS, 4
    )
    assert unbiased.tolist() != expected.tolist()  # the bias term matters
    p = _draft_with(monkeypatch, _DefaultArgmaxDraft())
    assert p._draft_markov_argmax is True
    drafts, _ = forward(p, _IDS, _POSITIONS, 4)
    assert drafts.tolist() == expected.tolist()


def test_drafts_without_the_mixin_keep_the_proposer_path(monkeypatch):
    p = _draft_with(monkeypatch, _FakeDraft())
    assert p._draft_markov_argmax is False


@_LAYOUTS
@pytest.mark.parametrize("greedy_chain", [True, False])
def test_probabilistic_forward_keeps_the_full_vocab_logits_with_draft_argmax(
    monkeypatch, greedy_chain, sample_from_anchor, block_size, ids, positions
):
    # The draft's Markov argmax serves the greedy graph only: the
    # return_logits forward that probabilistic drafting samples q from keeps
    # compute_draft_logits()'s request-major full-vocab logits and drafts.
    forward = DSparkProposer._dflash_forward_and_sample.__wrapped__
    reference = _draft_with(
        monkeypatch,
        _ShardedFakeDraft(enable=False),
        sample_from_anchor=sample_from_anchor,
    )
    expected = forward(
        reference,
        ids,
        positions,
        block_size,
        return_logits=True,
        greedy_chain=greedy_chain,
    )

    draft = _ShardedFakeDraft(enable=True)
    p = _draft_with(monkeypatch, draft, sample_from_anchor=sample_from_anchor)
    assert p._draft_markov_argmax is True
    drafts, _, logits = forward(
        p, ids, positions, block_size, return_logits=True, greedy_chain=greedy_chain
    )
    assert draft.gathered_calls > 0
    assert logits.shape == (ids.shape[0], draft.vocab)
    torch.testing.assert_close(logits, expected[2])
    if greedy_chain:
        assert drafts.tolist() == expected[0].tolist()
    else:
        assert drafts is None and expected[0] is None


class _EmbedsDraft(_ShardedFakeDraft):
    """Supplies the block's input embeddings (`embeds`; None lets the
    backbone embed) and records the layout the proposer handed over."""

    def __init__(self, embeds=None):
        super().__init__(enable=True)
        self.embeds = embeds
        self.embed_args = None

    def block_input_embeds(self, input_ids, block_size, mask_token_id):
        self.embed_args = (block_size, mask_token_id)
        return self.embeds


class _EmbedsBackbone(_FakeBackbone):
    """Takes the embeds as a third positional parameter of its own name."""

    def __call__(self, input_ids, positions, embeds_any_name=None):
        self.embeds = embeds_any_name
        return super().__call__(input_ids, positions)


# return_logits: the probabilistic forward embeds the block the same way.
@pytest.mark.parametrize("return_logits", [False, True])
def test_draft_input_embeds_reach_the_backbone_positionally(monkeypatch, return_logits):
    embeds = torch.ones(12, 2)
    draft = _EmbedsDraft(embeds)
    draft.model = _EmbedsBackbone(confidence_head=False)
    p = _draft_with(monkeypatch, draft)
    DSparkProposer._dflash_forward_and_sample.__wrapped__(
        p, _IDS, _POSITIONS, 4, return_logits=return_logits
    )
    assert draft.embed_args == (4, p.mask_token_id)
    assert draft.model.embeds is embeds


@_LAYOUTS
def test_draft_input_embeds_none_keeps_the_backbone_embedding(
    monkeypatch, sample_from_anchor, block_size, ids, positions
):
    forward = DSparkProposer._dflash_forward_and_sample.__wrapped__
    expected, _ = forward(
        _draft_with(
            monkeypatch, _ShardedFakeDraft(), sample_from_anchor=sample_from_anchor
        ),
        ids,
        positions,
        block_size,
    )
    draft = _EmbedsDraft(None)
    p = _draft_with(monkeypatch, draft, sample_from_anchor=sample_from_anchor)
    drafts, _ = forward(p, ids, positions, block_size)
    assert draft.embed_args == (block_size, p.mask_token_id)
    assert drafts.tolist() == expected.tolist()


def test_draft_input_embeds_do_not_need_markov_argmax(monkeypatch):
    forward = DSparkProposer._dflash_forward_and_sample.__wrapped__
    expected, _ = forward(
        _draft_with(monkeypatch, _BiasedFakeDraft()), _IDS, _POSITIONS, 4
    )
    embeds = torch.ones(12, 2)
    draft = _EmbedsDraft(embeds)
    draft.enable = False
    draft.model = _EmbedsBackbone(confidence_head=False)
    p = _draft_with(monkeypatch, draft)
    assert p._draft_markov_argmax is False
    drafts, _ = forward(p, _IDS, _POSITIONS, 4)
    # The embeds reach the backbone; the drafts stay on the proposer path.
    assert draft.embed_args == (4, p.mask_token_id)
    assert draft.model.embeds is embeds
    assert draft.gathered_calls > 0
    assert drafts.tolist() == expected.tolist()


def test_drafts_without_the_mixin_keep_the_backbone_embedding(monkeypatch):
    draft = _FakeDraft()
    draft.model = _EmbedsBackbone(confidence_head=False)
    p = _draft_with(monkeypatch, draft)
    DSparkProposer._dflash_forward_and_sample.__wrapped__(p, _IDS, _POSITIONS, 4)
    assert draft.model.embeds is None


class _MarkovChainDraft(_EmbedsDraft):
    """Offers the whole greedy chain (or declines it with None); records what
    the proposer handed over."""

    def __init__(self, chain=True, arm=True):
        super().__init__()
        self.chain, self.arm = chain, arm
        self.armed_k = None
        self.chain_calls = 0

    def enable_markov_chain(self, k):
        self.armed_k = k
        return self.arm

    def markov_chain(self, hidden_states, prev):
        self.chain_calls += 1
        if not self.chain:
            return None
        # The step loop's arithmetic, run here as one call.
        drafts = []
        for i in range(hidden_states.shape[1]):
            embed = self.markov_embed(prev)
            prev = self.markov_argmax(self._logits(hidden_states[:, i]), embed)
            drafts.append(prev)
        return torch.stack(drafts, dim=1) + 1000


@_LAYOUTS
@pytest.mark.parametrize("chain,arm", [(True, True), (False, True), (True, False)])
def test_draft_markov_chain_is_opt_in(
    monkeypatch, chain, arm, sample_from_anchor, block_size, ids, positions
):
    forward = DSparkProposer._dflash_forward_and_sample.__wrapped__
    expected, _ = forward(
        _draft_with(
            monkeypatch, _ShardedFakeDraft(), sample_from_anchor=sample_from_anchor
        ),
        ids,
        positions,
        block_size,
    )
    draft = _MarkovChainDraft(chain=chain, arm=arm)
    p = _draft_with(monkeypatch, draft, sample_from_anchor=sample_from_anchor)
    # The chain is armed with K drafts, not the query block length.
    assert draft.armed_k == p.speculative_config.num_speculative_tokens == 4
    assert p._draft_markov_chain is arm
    drafts, _ = forward(p, ids, positions, block_size)
    # The +1000 marks drafts that came from markov_chain().
    offset = 1000 if chain and arm else 0
    assert (drafts - offset).tolist() == expected.tolist()


@_LAYOUTS
def test_draft_markov_chain_is_not_armed_with_the_confidence_head(
    monkeypatch, sample_from_anchor, block_size, ids, positions
):
    forward = DSparkProposer._dflash_forward_and_sample.__wrapped__
    reference = _draft_with(
        monkeypatch,
        _ShardedFakeDraft(),
        sample_from_anchor=sample_from_anchor,
        enable_adaptive_verification=True,
    )
    assert reference.use_confidence_head is True
    expected, expected_confidence = forward(reference, ids, positions, block_size)
    assert expected_confidence.shape == (3, 4)

    draft = _MarkovChainDraft()
    p = _draft_with(
        monkeypatch,
        draft,
        sample_from_anchor=sample_from_anchor,
        enable_adaptive_verification=True,
    )
    # The step loop scores every slot, so the chain is neither armed nor asked.
    assert p.use_confidence_head is True
    assert p._draft_markov_chain is False
    assert draft.armed_k is None
    drafts, confidence = forward(p, ids, positions, block_size)
    assert draft.chain_calls == 0
    assert drafts.tolist() == expected.tolist()
    assert confidence.tolist() == expected_confidence.tolist()


def test_draft_markov_chain_needs_markov_argmax(monkeypatch):
    draft = _MarkovChainDraft()
    draft.enable = False
    p = _draft_with(monkeypatch, draft)
    assert p._draft_markov_chain is False
    assert draft.armed_k is None


@_LAYOUTS
def test_draft_markov_chain_is_not_asked_by_the_probabilistic_forward(
    monkeypatch, sample_from_anchor, block_size, ids, positions
):
    # The return_logits forward hands back the full-vocab logits that
    # probabilistic drafting samples q from, so an armed chain is not asked.
    forward = DSparkProposer._dflash_forward_and_sample.__wrapped__
    expected = forward(
        _draft_with(
            monkeypatch, _ShardedFakeDraft(), sample_from_anchor=sample_from_anchor
        ),
        ids,
        positions,
        block_size,
        return_logits=True,
    )
    draft = _MarkovChainDraft()
    p = _draft_with(monkeypatch, draft, sample_from_anchor=sample_from_anchor)
    assert p._draft_markov_chain is True
    drafts, _, logits = forward(p, ids, positions, block_size, return_logits=True)
    assert draft.chain_calls == 0
    assert drafts.tolist() == expected[0].tolist()
    torch.testing.assert_close(logits, expected[2])
