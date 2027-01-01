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
"""Helpers shared by the fused EP MoE v2 kernel tests."""

from vllm_torchtpu.kernels.fused_moe.v2 import kernel


def record_pallas_names(monkeypatch):
    """The `name` of every pallas_call the v2 kernels build from here on."""
    names = []
    pallas_call = kernel.pl.pallas_call

    def recording_pallas_call(*a, **kw):
        names.append(kw.get("name", ""))
        return pallas_call(*a, **kw)

    monkeypatch.setattr(kernel.pl, "pallas_call", recording_pallas_call)
    return names
