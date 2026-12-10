# SPDX-License-Identifier: Apache-2.0
"""Host PLE prefetch (VLLM_TPU_PLE_HOST_PREFETCH): the ids hashed from host
token state equal the ids the model computes on the device, and the lookup ops
hand over offered rows once."""

import importlib
import sys
import types

import numpy as np
import pytest
import torch


def _import_ple():
    target = "vllm_torchtpu.models.qwen4_exp.experimental.ple"
    try:
        return importlib.import_module(target)
    except ModuleNotFoundError as exc:
        # The CPU venv's vLLM has no Qwen4Exp config module; ple.py only
        # annotates with it.
        name = "vllm.transformers_utils.configs.qwen4_exp"
        if exc.name != name:
            raise
        stub = types.ModuleType(name)
        stub.Qwen4ExpTextConfig = type("Qwen4ExpTextConfig", (), {})
        sys.modules[name] = stub
        return importlib.import_module(target)


ple = _import_ple()
from vllm_torchtpu.models.qwen4_exp.experimental.runner.ple_prefetch import (  # noqa: E402, E501
    ngram_ids_host,
    step_lookup_ids,
)

EOS = 7
NGRAM = 3
HEADS = 4
LAYER = 1


def _constants():
    multipliers = torch.tensor(ple.layer_multipliers(151_936, NGRAM, LAYER, 1234))
    sizes = ple.head_vocab_sizes(1_000_003, (NGRAM - 1) * HEADS, LAYER)
    offsets = torch.tensor([sum(sizes[:h]) for h in range(len(sizes))])
    return multipliers, torch.tensor(sizes), offsets


def _device_ids(store, row_start, qsl_padded, seq_lens, num_tokens, input_ids):
    """The model's path: ``inputs.ngram_context_from_store`` over the token
    store, then ``Qwen4ExpPooledPLE._lookup_ids`` (token_requests, ngram_ids,
    -1 past the valid tokens)."""
    multipliers, sizes, offsets = _constants()
    rows = qsl_padded.numel() - 1
    starts = qsl_padded.to(torch.int64)
    context_lens = seq_lens.to(torch.int64) - (starts[1:] - starts[:-1])
    row_ids = (torch.arange(rows) + row_start).clamp(max=store.shape[0] - 1)
    columns = context_lens[:, None] + torch.arange(1 - NGRAM, 0, dtype=torch.int64)
    gathered = store[row_ids[:, None], columns.clamp(min=0)]
    context = torch.where(columns >= 0, gathered.to(torch.int64), EOS)
    request, chunk_pos = ple.token_requests(qsl_padded, num_tokens)
    ids = ple.ngram_ids(
        input_ids,
        context,
        request,
        chunk_pos,
        multipliers,
        sizes,
        offsets,
        eos_token_id=EOS,
        heads_per_ngram=HEADS,
    ).to(torch.int32)
    valid = torch.arange(num_tokens) < qsl_padded[-1]
    return torch.where(valid[:, None], ids, -1)


def test_ngram_ids_host_matches_torch():
    rng = np.random.default_rng(0)
    multipliers, sizes, offsets = _constants()
    tokens = rng.integers(0, 151_936, 300)
    tokens[rng.integers(0, 300, 12)] = EOS
    context = rng.integers(0, 151_936, (5, NGRAM - 1))
    context[1, 1] = EOS
    context[3, 0] = EOS
    request = np.sort(rng.integers(0, 5, 300))
    chunk_pos = np.zeros(300, dtype=np.int64)
    for r in range(5):
        idx = np.nonzero(request == r)[0]
        chunk_pos[idx] = np.arange(idx.size)
    want = ple.ngram_ids(
        torch.from_numpy(tokens),
        torch.from_numpy(context),
        torch.from_numpy(request),
        torch.from_numpy(chunk_pos),
        multipliers,
        sizes,
        offsets,
        eos_token_id=EOS,
        heads_per_ngram=HEADS,
    )
    got = ngram_ids_host(
        tokens,
        context,
        request,
        chunk_pos,
        multipliers.numpy(),
        sizes.numpy(),
        offsets.numpy(),
        eos_token_id=EOS,
        heads_per_ngram=HEADS,
    )
    assert got.dtype == np.int64
    assert np.array_equal(got, want.numpy())


@pytest.mark.parametrize("padded_rows", [0, 3])
def test_step_lookup_ids_matches_device_path(padded_rows):
    rng = np.random.default_rng(1)
    multipliers, sizes, offsets = _constants()
    store = rng.integers(0, 151_936, (9, 400)).astype(np.int32)
    store[4, 99] = EOS  # inside row 4's context window
    store[6, 10] = EOS  # inside row 6's chunk
    row_start = 2
    # Rows 2..6: chunk starts at 0 (no history), 1 (one token), 100, 37, 5.
    computed = np.array([0, 1, 100, 37, 5])
    lens = np.array([30, 12, 50, 1, 40])
    store_rows = store[row_start : row_start + 5]
    input_ids = np.concatenate(
        [store_rows[i, computed[i] : computed[i] + lens[i]] for i in range(5)]
    )
    total = int(lens.sum())
    num_tokens = 256
    qsl = np.concatenate([[0], np.cumsum(lens)]).astype(np.int32)
    seq_lens = (computed + lens).astype(np.int32)
    padded_ids = np.zeros(num_tokens, dtype=np.int32)
    padded_ids[:total] = input_ids
    # The runner pads query_start_loc with the last location and the step's
    # seq_lens with zeros.
    qsl_padded = np.concatenate([qsl, np.full(padded_rows, qsl[-1], np.int32)])
    seq_padded = np.concatenate([seq_lens, np.zeros(padded_rows, np.int32)])
    want = _device_ids(
        torch.from_numpy(store),
        row_start,
        torch.from_numpy(qsl_padded),
        torch.from_numpy(seq_padded),
        num_tokens,
        torch.from_numpy(padded_ids),
    )
    got = step_lookup_ids(
        store,
        row_start,
        qsl,
        seq_padded,
        padded_ids,
        num_tokens,
        multipliers.numpy(),
        sizes.numpy(),
        offsets.numpy(),
        eos_token_id=EOS,
        ngram_size=NGRAM,
        heads_per_ngram=HEADS,
    )
    assert got.dtype == np.int32
    assert got.shape == (num_tokens, (NGRAM - 1) * HEADS)
    assert (got[total:] == -1).all()
    assert np.array_equal(got, want.numpy())


def test_lookup_ops_take_offered_rows_once(monkeypatch):
    from vllm_torchtpu.models.qwen4_exp.experimental import ple_offload

    monkeypatch.setitem(ple_offload._prefetch_check, "left", 1)
    monkeypatch.setitem(ple_offload._prefetch_check, "off", False)
    ids = np.arange(12, dtype=np.int32).reshape(6, 2)
    rows = torch.arange(6 * 8, dtype=torch.int8).reshape(6, 8)
    ple_offload.offer_prefetch("p", rows, ids)
    token = ple_offload.host_lookup_start(torch.from_numpy(ids), "p")
    assert token.numel() == 0
    out = ple_offload.host_lookup_finish(token, torch.zeros(2), 6, 8, True, "p")
    assert torch.equal(out, rows)
    assert not ple_offload.drop_prefetch("p")

    # An offer whose ids differ from the device's is dropped and the prefetch
    # turns off.
    monkeypatch.setitem(ple_offload._prefetch_check, "left", 1)
    ple_offload.offer_prefetch("p", rows, ids)
    assert not ple_offload._check_prefetch("p", torch.from_numpy(ids + 1))
    assert ple_offload._prefetch_check["off"]
    ple_offload.offer_prefetch("p", rows, ids)
    assert not ple_offload.drop_prefetch("p")
