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
"""In-graph counter uniforms: bits against a uint32 reference, range, TPU."""

import pytest
import torch

from vllm_torchtpu.experimental.export import sampling as export_sampling
from vllm_torchtpu.layers.adapter.sample import counter_uniform


def _py_fmix32(x: int) -> int:
    x &= 0xFFFFFFFF
    x ^= x >> 16
    x = (x * 0x85EBCA6B) & 0xFFFFFFFF
    x ^= x >> 13
    x = (x * 0xC2B2AE35) & 0xFFFFFFFF
    x ^= x >> 16
    return x


def _py_uniform(counter: int, idx: int) -> float:
    k1 = _py_fmix32((counter * 0x9E3779B9) & 0xFFFFFFFF)
    k2 = _py_fmix32((counter ^ 0x5BD1E995) & 0xFFFFFFFF)
    h = _py_fmix32((_py_fmix32(idx ^ k1) + k2) & 0xFFFFFFFF)
    return ((h >> 8) & 0xFFFFFF) * (1.0 / 16777216.0)


@pytest.mark.parametrize("seed", [0, 42, -123456])
def test_counter_uniform_at_matches_the_uint32_reference(seed):
    counter = counter_uniform.initial_counter(seed)
    assert -(1 << 31) <= counter < (1 << 31)
    idxs = [0, 1, 7, 1023, 65537, (1 << 31) - 1]
    got = counter_uniform.counter_uniform_at(
        torch.tensor(counter, dtype=torch.int32), torch.tensor(idxs, dtype=torch.int32)
    )
    expected = torch.tensor([_py_uniform(counter, i) for i in idxs])
    assert torch.equal(got, expected)


def test_counter_uniform_range_determinism_and_uniformity():
    idx = torch.arange(100_000, dtype=torch.int32)
    c0 = torch.tensor(counter_uniform.initial_counter(7), dtype=torch.int32)
    u = counter_uniform.counter_uniform_at(c0, idx)
    assert u.dtype == torch.float32
    assert bool(((u >= 0.0) & (u < 1.0)).all())
    assert torch.equal(u, counter_uniform.counter_uniform_at(c0, idx))
    assert not torch.equal(u, counter_uniform.counter_uniform_at(c0 + 1, idx))
    assert abs(float(u.mean()) - 0.5) < 0.01
    buckets = torch.bincount((u * 16).to(torch.int64), minlength=16)
    assert bool(((buckets - 100_000 / 16).abs() < 400).all())


def test_export_uniform_per_logit_uses_the_shared_finalizer():
    row_u = torch.tensor([0.25, 0.75], dtype=torch.float32)
    seeds = row_u.view(torch.int32).tolist()
    expected = torch.tensor(
        [
            [
                ((_py_fmix32(s ^ ((j * 0x9E3779B9) & 0xFFFFFFFF)) >> 8) & 0xFFFFFF)
                for j in range(16)
            ]
            for s in seeds
        ],
        dtype=torch.float32,
    )
    expected = (expected + 0.5) * (1.0 / (1 << 24))
    assert torch.equal(export_sampling.uniform_per_logit(row_u, 16), expected)


@pytest.mark.tpu_test
def test_tpu_compiled_counter_uniform_at_matches_cpu():
    import torch_tpu  # noqa: F401

    from vllm_torchtpu.utils import synchronize_tensors

    counter = torch.tensor(counter_uniform.initial_counter(77), dtype=torch.int32)
    idx = torch.tensor(
        [[0, 1, 7, 1023], [65537, 131071, 262143, 1048575]], dtype=torch.int32
    )
    cpu_u = counter_uniform.counter_uniform_at(counter, idx)
    compiled = torch.compile(
        counter_uniform.counter_uniform_at, backend="tpu", fullgraph=True, dynamic=False
    )
    tpu = torch.device("tpu")
    tpu_u = compiled(counter.to(tpu), idx.to(tpu))
    synchronize_tensors([tpu_u])
    assert torch.equal(tpu_u.cpu(), cpu_u)
