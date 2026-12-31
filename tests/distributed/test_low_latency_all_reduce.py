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
"""Tests for when the low-latency TP all-reduce is installed and what it takes.

The kernel itself runs on real collectives in its start-up self-test.
"""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from vllm_torchtpu.distributed import low_latency_all_reduce as llar

HIDDEN = 2048


class _Info:
    num_lanes = 128

    @staticmethod
    def get_sublane_tiling(dtype):
        return 16


class _Group:
    def __init__(self, ranks):
        self.ranks = list(ranks)
        self.world_size = len(self.ranks)


@pytest.fixture
def groups(monkeypatch):
    def install(tp=(0, 1, 2, 3), ep=(0, 1, 2, 3), world=4):
        monkeypatch.setattr(llar.parallel_state, "get_tp_group", lambda: _Group(tp))
        monkeypatch.setattr(
            llar, "get_ep_group", lambda: None if ep is None else _Group(ep)
        )
        monkeypatch.setattr(llar.torch.distributed, "get_world_size", lambda: world)

    return install


def test_supported_layout(groups):
    groups()
    assert llar._unsupported_reason() is None


def test_escape_hatch(groups, monkeypatch):
    groups()
    monkeypatch.setenv("TPU_LOW_LATENCY_ALL_REDUCE", "0")
    assert "is off" in llar._unsupported_reason()


def test_live_rows_knob(monkeypatch):
    assert llar.wants_padding_mask()
    monkeypatch.setenv("TPU_LOW_LATENCY_ALL_REDUCE_LIVE_ROWS", "0")
    assert not llar.wants_padding_mask()
    monkeypatch.delenv("TPU_LOW_LATENCY_ALL_REDUCE_LIVE_ROWS")
    monkeypatch.setenv("TPU_LOW_LATENCY_ALL_REDUCE", "0")
    assert not llar.wants_padding_mask()


def test_the_runner_mask_alone_makes_the_op_take_it(monkeypatch):
    # Without TPU_MOE_SKIP_PADDED_TOKENS nothing else reads the mask: the op
    # itself lifts it at its first call in every trace.
    monkeypatch.delenv("TPU_MOE_SKIP_PADDED_TOKENS", raising=False)
    monkeypatch.setattr(llar.token_padding, "_padding_state", None)
    assert not llar._reads_padding_mask(torch.nn.Module())
    state = SimpleNamespace(local_padding_mask=torch.zeros(8192, dtype=torch.bool))
    monkeypatch.setattr(llar.token_padding, "_padding_state", state)
    assert llar._reads_padding_mask(torch.nn.Module())
    # A mask kept for another reader (mxfp4 MoE): the knob off leaves the op unmasked.
    monkeypatch.setenv("TPU_LOW_LATENCY_ALL_REDUCE_LIVE_ROWS", "0")
    assert not llar._reads_padding_mask(torch.nn.Module())


@pytest.mark.parametrize(
    "kwargs, why",
    [
        ({"tp": (0,), "ep": None, "world": 1}, "one device"),
        ({"ep": None}, "expert parallelism is off"),
        ({"tp": (0, 1), "ep": (0, 1, 2, 3)}, "not the EP ranks"),
        ({"world": 8}, "whole torch.distributed world"),
    ],
)
def test_unsupported_layouts(groups, kwargs, why):
    groups(**kwargs)
    assert why in llar._unsupported_reason()


@pytest.mark.parametrize(
    "n, sizes, hidden, rows",
    [
        (4, [16, 32, 64, 128], 2048, [16, 32, 64]),
        (4, [16, 32, 64, 128], 4096, [16, 32]),
        # 8 ranks: the pair scatter-gather form serves up to 1 MiB
        (8, [16, 32, 64, 128, 256], 2048, [16, 32, 64, 128, 256]),
        (8, [16, 32, 64, 128, 256], 4096, [16, 32, 64, 128]),
        (8, [16, 32, 8192], 4096, [16, 32]),
        # 1600-lane halves are not lane-aligned: no pair form, the butterfly's cap
        (8, [16, 32], 3200, [16]),
        (2, [16, 32, 64, 128, 256], 2048, [16, 32, 64, 128]),
        (4, [4, 8, 16, 48, 64, 128], 2048, [16, 48, 64]),
        (4, [16, 32, 64, 128], 16384, "no compiled bucket"),
        (4, [16, 24, 32, 64], 2048, "does not fit"),
    ],
)
def test_kernel_rows_span_the_buckets_under_the_cutoff(
    monkeypatch, n, sizes, hidden, rows
):
    from jax.experimental.pallas import tpu as pltpu

    monkeypatch.setattr(pltpu, "get_tpu_info", lambda: _Info())
    cfg = SimpleNamespace(compilation_config=SimpleNamespace(compile_sizes=sizes))
    got = llar._kernel_rows(cfg, n, hidden)
    assert got == rows if isinstance(rows, list) else rows in got


class _Op:
    def __init__(self):
        self.calls = []

    def __call__(self, x, *mask):
        self.calls.append((tuple(x.shape), *mask))
        return x


@pytest.fixture
def installed(monkeypatch):
    impl = llar.LowLatencyAllReduce()
    impl._op = _Op()
    impl._rows = (16, 32, 64)
    impl._below = 8
    impl._hidden = HIDDEN
    monkeypatch.setattr(llar.torch.compiler, "is_compiling", lambda: True)
    monkeypatch.setattr(llar.shape_variants, "aot_cache_tag", lambda: "trace0")
    return impl


@pytest.mark.parametrize("rows", [16, 64])
def test_decode_sized_hidden_state_takes_the_kernel(installed, rows):
    x = torch.zeros(rows, HIDDEN, dtype=torch.bfloat16)
    assert installed.all_reduce((0, 1, 2, 3), x) is x
    assert installed._op.calls == [((rows, HIDDEN),)]


@pytest.mark.parametrize("rows", [8, 16, 128])
def test_with_the_padding_mask_the_op_takes_every_bucket(installed, monkeypatch, rows):
    # Every trace then reads the mask at its first all-reduce, in the same order.
    state = SimpleNamespace(local_padding_mask=torch.zeros(8192, dtype=torch.bool))
    monkeypatch.setattr(llar.token_padding, "_padding_state", state)
    installed._masked = True
    x = torch.zeros(rows, HIDDEN, dtype=torch.bfloat16)
    assert installed.all_reduce((0, 1, 2, 3), x) is x
    assert installed._op.calls == [((rows, HIDDEN), state.local_padding_mask)]


@pytest.mark.parametrize(
    "x",
    [
        torch.zeros(128, HIDDEN, dtype=torch.bfloat16),
        torch.zeros(8, HIDDEN, dtype=torch.bfloat16),
        torch.zeros(16, HIDDEN, dtype=torch.float32),
        torch.zeros(16, 1024, dtype=torch.bfloat16),
        torch.zeros(4, 16, HIDDEN, dtype=torch.bfloat16),
    ],
)
def test_other_tensors_keep_vllm_all_reduce(installed, x):
    assert installed.all_reduce((0, 1, 2, 3), x) is None
    assert installed._op.calls == []


@pytest.mark.parametrize(
    "compiling, warmup", [(False, False), (False, True), (True, False)]
)
def test_outside_the_backbone_warmup_keeps_vllm_all_reduce(
    installed, monkeypatch, compiling, warmup
):
    monkeypatch.setattr(llar.torch.compiler, "is_compiling", lambda: compiling)
    monkeypatch.setattr(
        llar.shape_variants, "aot_cache_tag", lambda: "trace0" if warmup else None
    )
    x = torch.zeros(16, HIDDEN, dtype=torch.bfloat16)
    assert installed.all_reduce((0, 1, 2, 3), x) is None
    assert installed._op.calls == []


class _Recording:
    """A token count that records the comparisons made on it, as Dynamo's
    guards would."""

    def __init__(self):
        self.seen = []

    def __gt__(self, other):
        self.seen.append((">", other))
        return False

    def __le__(self, other):
        self.seen.append(("<=", other))
        return False

    def __lt__(self, other):
        self.seen.append(("<", other))
        return False

    def __ge__(self, other):
        self.seen.append((">=", other))
        return False


@pytest.mark.parametrize("below", [None, 8])
def test_a_single_served_bucket_is_bounded_by_its_neighbours(installed, below):
    installed._rows, installed._below = (16,), below
    rows = _Recording()
    x = SimpleNamespace(dtype=torch.bfloat16, shape=(rows, HIDDEN), dim=lambda: 2)
    installed.all_reduce((0, 1, 2, 3), x)
    # Bounds are the served bucket above and the bucket below it, never the
    # served bucket on both sides (that would pin the token count to 16).
    assert rows.seen == [(">", 16)] + ([] if below is None else [("<=", below)])


def test_setup_declines_without_collectives(groups, monkeypatch):
    groups(ep=None)
    monkeypatch.setattr(
        llar, "build_ep_mesh", lambda: pytest.fail("built a mesh after declining")
    )
    cfg = SimpleNamespace(model_config=SimpleNamespace(get_hidden_size=lambda: HIDDEN))
    assert llar.LowLatencyAllReduce().setup(None, cfg, "cpu") is None


@pytest.mark.parametrize(
    "n, m, h, ok",
    [
        (4, 16, 2048, True),
        (8, 64, 4096, True),
        (2, 32, 128, True),
        (3, 16, 2048, False),
        (4, 8, 2048, False),
        (4, 24, 2048, False),
        (4, 16, 2000, False),
    ],
)
def test_butterfly_envelope(n, m, h, ok):
    assert llar.butterfly.supported(n, m, h, _Info()) is ok


@pytest.mark.parametrize("n", [2, 4, 8])
def test_butterfly_selftest_catches_a_missing_rank(n):
    x = llar.butterfly.selftest_inputs(n, 16, 256)
    # Every partial sum of the butterfly is an integer exact in bf16.
    assert np.abs(x).sum(0).max() <= 256
    assert llar.butterfly.selftest_ok(x, x.sum(0), 16)
    assert not llar.butterfly.selftest_ok(x, x[1:].sum(0), 16)
