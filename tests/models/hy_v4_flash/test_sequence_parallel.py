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
"""When Hy4-Flash splits its iHC streams and where block outputs go."""

import jax.numpy as jnp
import pytest
import torch

from vllm_torchtpu.kernels.collectives import all_reduce as all_reduce_kernel
from vllm_torchtpu.models.hy_v4_flash import sequence_parallel


class _Ring:
    """The Pallas all-reduce's row ops, recording their calls."""

    size = 8

    def __init__(self):
        self.calls = []

    def splits_rows(self, rows, cols):
        return rows % 256 == 0

    def reduce_scatter(self, x):
        self.calls.append("scatter")
        return x[: x.shape[0] // 8]

    def all_gather(self, x):
        self.calls.append("gather")
        return x.repeat(8, 1)

    def all_gather_with(self, x, rider):
        self.calls.append("gather with rider")
        return x.repeat(8, 1), rider.repeat(8, 1)

    def take_rows(self, x):
        self.calls.append("take")
        return x[: x.shape[0] // 8]

    def gather_own_rows_if(self, x, flag):
        self.calls.append(("gather own rows", int(flag[0])))
        return x


@pytest.fixture
def ring(monkeypatch):
    ring = _Ring()
    monkeypatch.setattr(sequence_parallel, "installed_pallas_all_reduce", lambda: ring)
    monkeypatch.setattr(
        sequence_parallel.shape_variants, "can_branch_on_token_count", lambda: True
    )
    return ring


@pytest.mark.parametrize(
    ("switch", "tokens", "want"),
    [(True, 512, True), (True, 1024, True), (True, 256, False), (True, 640, False)]
    + [(False, 1024, False)],
)
def test_steps_of_512_tokens_or_more_split_where_the_ring_splits_rows(
    ring, switch, tokens, want
):
    assert sequence_parallel.enabled(switch, tokens, 3072) is want


def test_split_streams_reduce_scatter_and_gather(ring, monkeypatch):
    reduced = []
    monkeypatch.setattr(
        sequence_parallel,
        "tensor_model_parallel_all_reduce",
        lambda t: reduced.append(t) or t,
    )
    x = torch.ones(1024, 16)
    # Unsplit: block outputs are all-reduced, the rest stays as it is.
    assert sequence_parallel.reduce(x) is x and len(reduced) == 1
    assert sequence_parallel.gather(x) is x and sequence_parallel.take(x) is x
    with sequence_parallel.rows(True):
        assert sequence_parallel.active()
        assert sequence_parallel.take(x).shape == (128, 16)
        assert sequence_parallel.reduce(x).shape == (128, 16)
        assert sequence_parallel.gather(x[:128]).shape == (1024, 16)
    assert not sequence_parallel.active()
    assert ring.calls == ["take", "scatter", "gather"] and len(reduced) == 1


def test_the_rows_gather_carries_a_rider_in_one_collective(ring):
    x, rider = torch.ones(128, 16), torch.zeros(128, 128, dtype=torch.int32)
    assert sequence_parallel.gather_with(x, rider) == (x, rider)
    with sequence_parallel.rows(True):
        rows, routing = sequence_parallel.gather_with(x, rider)
    assert rows.shape == (1024, 16) and routing.shape == (1024, 128)
    assert ring.calls == ["gather with rider"]


def test_the_indexpool_rows_follow_the_rings_blocks(ring, monkeypatch):
    # The ranges come from this rank's rows of a probe (device 3 of a ring in
    # mesh order here), once per forward; the words keep their bits through
    # the gather of the rank's rows.
    a, b = (
        int(i) for i in all_reduce_kernel.ring_row_blocks(jnp.int32(3), tuple(range(8)))
    )

    def take_rows(x):
        ring.calls.append("take")
        h = x.shape[0] // 16
        return torch.cat([x[a * h : (a + 1) * h], x[b * h : (b + 1) * h]])

    monkeypatch.setattr(ring, "take_rows", take_rows)
    words = torch.randint(-(2**31), 2**31 - 1, (1024, 1, 256), dtype=torch.int32)
    with sequence_parallel.rows(True):
        ranges = sequence_parallel.row_ranges(1024, torch.device("cpu"))
        assert ranges.tolist() == [64 * a, 64 * a + 64, 64 * b, 64 * b + 64]
        assert sequence_parallel.row_ranges(2048, torch.device("cpu")).tolist() == [
            128 * a,
            128 * a + 128,
            128 * b,
            128 * b + 128,
        ]
        out = sequence_parallel.gather_selected_rows(words, torch.tensor([2]))
    assert torch.equal(out, words)
    with sequence_parallel.rows(True):
        sequence_parallel.row_ranges(1024, torch.device("cpu"))
    assert ring.calls == ["take", ("gather own rows", 2), "take"]
