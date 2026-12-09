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
"""The one-hot table lookups equal the gather and bucketize they replace."""

import numpy as np
import pytest
import torch
import torch._dynamo
from torch.fx.experimental.proxy_tensor import make_fx

from tests.model_features_test_utils import turn_on
from vllm_torchtpu import model_features
from vllm_torchtpu.layers.core import table_lookup


def _starts(rng, requests, tokens):
    counts = rng.integers(0, 2 * tokens // requests + 2, requests)
    counts[rng.random(requests) < 0.2] = 0
    return np.minimum(np.concatenate(([0], np.cumsum(counts))), tokens)


def _use_onehot(monkeypatch, onehot):
    if onehot:
        turn_on(monkeypatch, onehot_table_lookup=True)
    else:
        model_features.reset()


def _lookups(rows, starts, table, index):
    return (
        table_lookup.bucketize_right(rows, starts[1:]),
        table_lookup.bucketize_right(rows, starts[1:], out_int32=True),
        table_lookup.take(table, index),
        table_lookup.take(table, index.clamp(min=0)[:, None]),
    )


def _inputs(seed, requests, tokens):
    rng = np.random.default_rng(seed)
    starts = torch.tensor(_starts(rng, requests, tokens), dtype=torch.int32)
    rows = torch.arange(tokens, dtype=torch.int32)
    index = torch.tensor(rng.integers(-requests, requests, tokens))
    table = torch.tensor(rng.integers(-1000, 1000, requests + 1), dtype=torch.int32)
    return rows, starts, table, index


def _assert_equal(ref, new):
    for expected, got in zip(ref, new, strict=True):
        assert expected.dtype == got.dtype and expected.shape == got.shape
        assert torch.equal(expected, got.cpu())


@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize("requests,tokens", [(48, 288), (48, 240), (1, 7), (5, 64)])
def test_onehot_lookups_match_gather_and_bucketize(monkeypatch, seed, requests, tokens):
    inputs = _inputs(seed, requests, tokens)
    _use_onehot(monkeypatch, False)
    ref = _lookups(*inputs)
    _use_onehot(monkeypatch, True)
    _assert_equal(ref, _lookups(*inputs))


@pytest.mark.tpu_test
@pytest.mark.parametrize("onehot", [False, True])
def test_compiled_lookups_on_tpu(monkeypatch, device, onehot):
    inputs = _inputs(0, 48, 288)
    _use_onehot(monkeypatch, False)
    ref = _lookups(*inputs)
    _use_onehot(monkeypatch, onehot)
    torch._dynamo.reset()
    compiled = torch.compile(_lookups, backend="tpu", fullgraph=True, dynamic=False)
    _assert_equal(ref, compiled(*(t.to(device) for t in inputs)))


def _traced_ops(fn, *args):
    graph = make_fx(fn)(*args).graph
    return {str(node.target) for node in graph.nodes if node.op == "call_function"}


@pytest.mark.parametrize("onehot", [False, True])
def test_field_selects_the_lookup_form(monkeypatch, onehot):
    rows, starts, table, index = _inputs(0, 5, 64)
    _use_onehot(monkeypatch, onehot)
    take_ops = _traced_ops(table_lookup.take, table, index.clamp(min=0))
    bucketize_ops = _traced_ops(
        lambda v, b: table_lookup.bucketize_right(v, b), rows, starts[1:]
    )
    assert ("aten.index.Tensor" in take_ops) is not onehot
    assert ("aten.bucketize.Tensor" in bucketize_ops) is not onehot


def test_off_by_default():
    assert not model_features.current().onehot_table_lookup
