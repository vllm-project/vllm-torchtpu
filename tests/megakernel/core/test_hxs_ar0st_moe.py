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
"""Unit tests for MoE early round-0 all-reduce split (`ar0s_supported`) gating."""

from __future__ import annotations

from types import SimpleNamespace

from vllm_torchtpu.megakernel.core.modules.moe.experts import ar0s_supported


def test_ar0st_moe_gates() -> None:
    # Unrolled T13 > 1, no PIPE/PIPE_EP, T2 == 1 with (H // 2) % CH == 0.
    mp_ok = SimpleNamespace(
        unroll=True, T13=2, T2=1, NBE=2, PIPE=False, PIPE_EP=False, H=2560, CH=640
    )
    assert ar0s_supported(mp_ok) is True
    # T2 > 1 requires T2 <= NBE so twin-half etakes do not deadlock on refill.
    assert (
        ar0s_supported(
            SimpleNamespace(
                unroll=True,
                T13=2,
                T2=2,
                NBE=2,
                PIPE=False,
                PIPE_EP=False,
                H=2560,
                CH=512,
            )
        )
        is True
    )
    assert (
        ar0s_supported(
            SimpleNamespace(
                unroll=True,
                T13=2,
                T2=3,
                NBE=2,
                PIPE=False,
                PIPE_EP=False,
                H=2560,
                CH=512,
            )
        )
        is False
    )
    assert (
        ar0s_supported(
            SimpleNamespace(
                unroll=True,
                T13=2,
                T2=3,
                NBE=4,
                PIPE=False,
                PIPE_EP=False,
                H=2560,
                CH=512,
            )
        )
        is True
    )
    assert (
        ar0s_supported(
            SimpleNamespace(
                unroll=True,
                T13=2,
                T2=1,
                NBE=2,
                PIPE=False,
                PIPE_EP=False,
                H=2560,
                CH=384,
            )
        )
        is False
    )
    assert (
        ar0s_supported(
            SimpleNamespace(
                unroll=True,
                T13=2,
                T2=1,
                NBE=2,
                PIPE=True,
                PIPE_EP=False,
                H=2560,
                CH=640,
            )
        )
        is False
    )
    assert (
        ar0s_supported(
            SimpleNamespace(
                unroll=False,
                T13=2,
                T2=1,
                NBE=2,
                PIPE=False,
                PIPE_EP=False,
                H=2560,
                CH=640,
            )
        )
        is False
    )
