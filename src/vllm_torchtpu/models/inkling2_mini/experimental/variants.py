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
        # The Pallas rel-bias + sink ragged paged attention (ops.attention entry).
        "pallas_kernel": {
            "op": "vllm_torchtpu.models.inkling2_mini.ops.attention:inkling2_attention",
        },
    },
}
