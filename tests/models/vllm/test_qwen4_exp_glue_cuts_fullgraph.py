# SPDX-License-Identifier: Apache-2.0
"""VLLM_TPU_GLUE_CUTS torch-side cuts must trace as one graph.

The PLE reads (plelookupsel: token_requests, request_rows, ngram_ids,
ple_speculative_state) run inside the compiled forward, and fused_step_inputs
(inputs32, ngrampack) inside the folded prep program; both compile with
fullgraph=True, so a graph break (for example from reading the flag) fails the
served startup. Each function is compiled with fullgraph=True with the cuts on
(set in the process environment, as served) and off, and must equal its eager
result.
"""

import types

import pytest
import torch

from vllm_torchtpu.models.vllm.qwen4_exp import inputs as qinputs
from vllm_torchtpu.models.vllm.qwen4_exp import model as qmodel
from vllm_torchtpu.models.vllm.qwen4_exp import ple as qple

CUTS = ["", "plelookupsel", "inputs32", "inputs32,ngrampack", "all"]


def _compile(fn):
    torch._dynamo.reset()
    return torch.compile(fn, backend="eager", fullgraph=True, dynamic=False)


def _equal(a, b):
    if isinstance(a, (tuple, list)):
        assert type(a) is type(b) and len(a) == len(b)
        for x, y in zip(a, b, strict=True):
            _equal(x, y)
    elif a is None:
        assert b is None
    else:
        assert a.dtype == b.dtype and torch.equal(a, b)


@pytest.mark.parametrize("cuts", CUTS)
def test_ple_reads_trace_fullgraph(monkeypatch, cuts):
    monkeypatch.setenv("VLLM_TPU_GLUE_CUTS", cuts)
    query_start_loc = torch.tensor([0, 2, 3, 3, 7], dtype=torch.int32)
    num_tokens = 8
    context = torch.randint(0, 1000, (4, 2), dtype=torch.int64)
    input_ids = torch.randint(0, 1000, (num_tokens,), dtype=torch.int64)
    multipliers = torch.tensor(qple.layer_multipliers(248320, 3, 0, 1234))
    sizes = torch.tensor(qple.head_vocab_sizes(20_000_000, 16, 0))
    offsets = torch.cumsum(torch.cat([torch.zeros(1, dtype=sizes.dtype), sizes]), 0)[
        :-1
    ]

    def body(qsl, ids, ctx):
        request, chunk_pos = qple.token_requests(qsl, num_tokens)
        rows = qple.request_rows(ctx, request)
        ngram = qple.ngram_ids(
            ids, ctx, request, chunk_pos, multipliers, sizes, offsets,
            eos_token_id=248044, heads_per_ngram=8,
        )
        return request, chunk_pos, rows, ngram

    args = (query_start_loc, input_ids, context)
    _equal(_compile(body)(*args), body(*args))


@pytest.mark.parametrize("cuts", CUTS)
def test_ple_speculative_state_traces_fullgraph(monkeypatch, cuts):
    monkeypatch.setenv("VLLM_TPU_GLUE_CUTS", cuts)
    offsets = torch.zeros(32, dtype=torch.int32)
    offsets[10], offsets[20] = 2, 3

    metadata = types.SimpleNamespace(
        mamba_ckpt_indices=torch.tensor(
            [[10, 11, 12, 13], [20, 21, 22, 23], [5, 6, 7, 8], [0, 0, 0, 0]]
        ),
        mamba_state_indices=torch.tensor([10, 20, 5, 0]),
        mamba_slot_read_offsets=offsets,
        mamba_request_distribution=torch.tensor([2, 2, 3]),
    )

    def body(m):
        return qmodel.ple_speculative_state(m)

    args = (metadata,)
    _equal(_compile(body)(*args), body(*args))


@pytest.mark.parametrize("window", [False, True])
@pytest.mark.parametrize("cuts", CUTS)
def test_fused_step_inputs_traces_fullgraph(monkeypatch, cuts, window):
    monkeypatch.setenv("VLLM_TPU_GLUE_CUTS", cuts)
    rows, spec_window, ngram_size, num_tokens = 4, 4, 3, 16
    narrow = "inputs32" in cuts or cuts == "all"
    packed = narrow and ("ngrampack" in cuts or cuts == "all")
    dt = torch.int32 if narrow else torch.int64
    width = ngram_size - 1 + spec_window
    starts = torch.tensor([0, 4, 5, 9, 9], dtype=torch.int32)
    seq_lens = torch.tensor([20, 11, 30, 0], dtype=torch.int32)
    state_indices = torch.tensor([3, 1, 0, 2], dtype=torch.int32)
    if window:
        store = torch.randint(0, 1000, (rows, ngram_size - 1 + spec_window - 1 + 1))
        store[:, -1] = torch.tensor([14, 5, 24, 0])
        store = store.to(dt)
    else:
        store = torch.randint(0, 1000, (8, 64), dtype=torch.int32)
    scalars = torch.tensor([0, 3, 1, -1, 0, -1], dtype=dt)
    ids = torch.randint(0, 1000, (num_tokens,), dtype=torch.int32)

    def record():
        n = rows + 3
        if packed:
            return torch.randint(0, 50, (n, width + 2), dtype=dt)
        return (
            torch.randint(0, 1000, (n, width), dtype=dt),
            torch.randint(0, 50, (n,), dtype=dt),
            torch.randint(0, 4, (n,), dtype=dt),
        )

    previous, current = record(), record()

    def body(starts, seq_lens, state_indices, store, scalars, previous, current, ids):
        return qinputs.fused_step_inputs(
            starts, seq_lens, state_indices, store, scalars, previous, current, ids,
            window=window, pooled=False, spec_window=spec_window,
            eos_token_id=7, ngram_size=ngram_size, functional=True,
        )

    args = (starts, seq_lens, state_indices, store, scalars, previous, current, ids)
    _equal(_compile(body)(*args), body(*args))
