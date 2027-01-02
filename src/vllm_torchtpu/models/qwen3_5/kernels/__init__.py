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
"""Qwen3.5 kernels.

``gdn/`` holds kernel copies; each file carries a provenance header naming its
source path and commit. The other kernels are Qwen3.5-only Pallas kernels: their
torch custom-op bridges are in ``ops/`` and the rules that turn them on in
``hooks.py``. ``dense_slots.py`` is the dense-slots MoE layer that fused
EP v3 runs at the DP4 x TP2 decode layout
(``fused_moe_ep_v3.QWEN3_5_CONFIG_BY_LAYOUT``)."""
