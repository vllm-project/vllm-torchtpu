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
"""Experimental variants per slot: not served by default, not covered by the
plan snapshots. Each names the implementation it selects as a
``"module:attr"`` target."""

VARIANTS = {
    "attention": {
        # Vectorized XLA attention with the rel_bias Pallas kernel.
        "xla": {
            "op": "vllm_torchtpu.models.inkling.ops.attention:inkling_attention",
        },
    },
    "short_conv": {
        # The kernels/short_conv.py kernels (XLA for shapes they do not tile).
        "pallas": {
            "op": "vllm_torchtpu.models.inkling.ops.sconv:inkling_short_conv",
        },
    },
}
