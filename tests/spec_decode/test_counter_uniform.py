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
"""Unit tests for in-graph counter-based uniform RNG and shared fmix32."""

from __future__ import annotations

import pytest
import torch

from vllm_torchtpu.experimental.export import sampling as export_sampling
from vllm_torchtpu.layers.adapter.sample import counter_uniform


def _counter_uniform(shape: tuple[int, ...], counter: torch.Tensor) -> torch.Tensor:
    """Reference materialized uniform array matching ``counter_uniform_at``."""
    numel = 1
    for d in shape:
        numel *= d
    idx = torch.arange(numel, dtype=torch.int32, device=counter.device)
    return counter_uniform.counter_uniform_at(counter, idx).view(shape)


class TestCounterUniform:
    def test_counter_uniform_range_and_determinism(self):
        c0 = torch.tensor(counter_uniform.initial_counter(42), dtype=torch.int32)
        c1 = torch.tensor(counter_uniform.initial_counter(43), dtype=torch.int32)
        u0 = _counter_uniform((4, 32), c0)
        u0_again = _counter_uniform((4, 32), c0)
        u1 = _counter_uniform((4, 32), c1)
        assert u0.dtype == torch.float32
        assert u0.shape == (4, 32)
        assert torch.all((u0 >= 0.0) & (u0 < 1.0))
        assert torch.equal(u0, u0_again)
        assert not torch.equal(u0, u1)

    def test_counter_uniform_golden_murmur3_and_uniformity(self):
        def py_fmix32(x: int) -> int:
            x &= 0xFFFFFFFF
            x ^= x >> 16
            x = (x * 0x85EBCA6B) & 0xFFFFFFFF
            x ^= x >> 13
            x = (x * 0xC2B2AE35) & 0xFFFFFFFF
            x ^= x >> 16
            return x

        def py_uniform(ctr_val: int, idx: int) -> float:
            k1 = py_fmix32((ctr_val * 0x9E3779B9) & 0xFFFFFFFF)
            k2 = py_fmix32((ctr_val ^ 0x5BD1E995) & 0xFFFFFFFF)
            h = py_fmix32((py_fmix32(idx ^ k1) + k2) & 0xFFFFFFFF)
            return ((h >> 8) & 0xFFFFFF) * (1.0 / 16777216.0)

        for seed in (0, 42, -123456):
            ctr_int = counter_uniform.initial_counter(seed)
            ctr = torch.tensor(ctr_int, dtype=torch.int32)
            idxs = [0, 1, 7, 1023, 65537]
            got = counter_uniform.counter_uniform_at(
                ctr, torch.tensor(idxs, dtype=torch.int32)
            )
            expected = torch.tensor(
                [py_uniform(ctr_int, i) for i in idxs], dtype=torch.float32
            )
            assert torch.equal(got, expected)

        # Verify export_sampling.uniform_per_logit uses the shared fmix32.
        row_u = torch.tensor([0.25, 0.75], dtype=torch.float32)
        got_export = export_sampling.uniform_per_logit(row_u, 16)
        seed_i32 = row_u.view(torch.int32)
        expected_export = torch.tensor(
            [
                [
                    (
                        (
                            py_fmix32(int(s.item()) ^ ((j * 0x9E3779B9) & 0xFFFFFFFF))
                            >> 8
                        )
                        & 0xFFFFFF
                    )
                    for j in range(16)
                ]
                for s in seed_i32
            ],
            dtype=torch.float32,
        )
        expected_export = (expected_export + 0.5) * (1.0 / (1 << 24))
        assert torch.equal(got_export, expected_export)

        # Coarse uniformity check over 100k draws (mean ~ 0.5, 16 equal buckets).
        n = 100_000
        u = _counter_uniform(
            (n,), torch.tensor(counter_uniform.initial_counter(7), dtype=torch.int32)
        )
        assert abs(float(u.mean()) - 0.5) < 0.01
        buckets = torch.bincount((u * 16).to(torch.int64).clamp(max=15), minlength=16)
        expected_per_bucket = n / 16
        assert torch.all((buckets - expected_per_bucket).abs() < 400)

    def test_counter_uniform_at_bitwise_matches_counter_uniform(self):
        ctr = torch.tensor(counter_uniform.vps_initial_counter(7), dtype=torch.int32)
        full = _counter_uniform((256,), ctr)
        idx = torch.tensor([[0, 5, 17, 255], [128, 64, 3, 199]], dtype=torch.int32)
        got = counter_uniform.counter_uniform_at(ctr, idx)
        assert torch.equal(got, full[idx.long()])

    def test_counter_uniform_at_torch_compile_fullgraph(self):
        ctr = torch.tensor(counter_uniform.vps_initial_counter(19), dtype=torch.int32)
        full = _counter_uniform((256,), ctr)
        idx = torch.tensor([[0, 11, 42, 255], [127, 63, 1, 200]], dtype=torch.int32)
        compiled_at = torch.compile(
            counter_uniform.counter_uniform_at, backend="eager", fullgraph=True
        )
        got = compiled_at(ctr, idx)
        assert torch.equal(got, full[idx.long()])

    def test_initial_counter_and_vps_initial_counter_values(self):
        def ref_initial(seed: int) -> int:
            x = (seed * 0x9E3779B9 + 0x7F4A7C15) & 0xFFFFFFFF
            return x - (1 << 32) if x >= (1 << 31) else x

        for seed in (0, 42, -123456, 1 << 31, (1 << 31) + 7, 0xFFFFFFFF):
            c = counter_uniform.initial_counter(seed)
            vc = counter_uniform.vps_initial_counter(seed)
            assert -(1 << 31) <= c < (1 << 31)
            assert -(1 << 31) <= vc < (1 << 31)
            assert c == ref_initial(seed)
            assert vc == ref_initial((seed ^ 0x56505352) & 0xFFFFFFFF)
            assert vc != c

    def test_vps_rng_layout_disjoint_ranges(self):
        ctr = torch.tensor(counter_uniform.vps_initial_counter(123), dtype=torch.int32)
        a0, r0, total = counter_uniform.vps_rng_layout(2, 6, 6, 32)
        assert (a0, r0, total) == (64, 70, 262)
        flat = _counter_uniform((total,), ctr)
        bonus_u = counter_uniform.counter_uniform_at(
            ctr, torch.arange(0, 64, dtype=torch.int32)
        )
        accept_u = counter_uniform.counter_uniform_at(
            ctr, torch.arange(64, 70, dtype=torch.int32)
        )
        recover_u = counter_uniform.counter_uniform_at(
            ctr, torch.arange(70, 262, dtype=torch.int32)
        )
        assert torch.equal(bonus_u, flat[:a0])
        assert torch.equal(accept_u, flat[a0:r0])
        assert torch.equal(recover_u, flat[r0:])

    def test_vps_rng_layout_overflow_raises(self):
        with pytest.raises(ValueError, match="int32"):
            counter_uniform.vps_rng_layout(10000, 100, 10000, 200000)

    @pytest.mark.tpu_test
    def test_tpu_compiled_counter_uniform_at_matches_cpu(self):
        import torch_tpu  # noqa: F401

        from vllm_torchtpu.utils import synchronize_tensors

        tpu = torch.device("tpu")
        ctr = torch.tensor(counter_uniform.vps_initial_counter(77), dtype=torch.int32)
        idx = torch.tensor(
            [[0, 1, 7, 1023], [65537, 131071, 262143, 1048575]], dtype=torch.int32
        )
        with torch.compiler.set_stance("force_eager"):
            cpu_u = counter_uniform.counter_uniform_at(ctr, idx)

        compiled_at = torch.compile(
            counter_uniform.counter_uniform_at,
            backend="tpu",
            fullgraph=True,
            dynamic=False,
        )
        tpu_u = compiled_at(ctr.to(tpu), idx.to(tpu))
        synchronize_tensors([tpu_u])
        assert torch.equal(tpu_u.cpu(), cpu_u)
