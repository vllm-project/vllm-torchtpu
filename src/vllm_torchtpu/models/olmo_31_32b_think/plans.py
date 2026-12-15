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
"""Parallel plans as plain data.

`PLANS` must stay a literal: each plan is compared with its reviewed snapshot
under `validation/plan_snapshots/<plan>.json`, so a change to a served layout
shows up in review as a snapshot diff.
"""

PLANS = {
    "tp8": {
        "accelerator": "tpu7x",
        "topology": "2x2x1",
        "tp": 8,
        "dp": 1,
        "ep": 1,
        "pp": 1,
        "enable_expert_parallel": False,
        "kv_cache_dtype": "auto",
        "quantization": None,
        "variant": "default",
    },
}
