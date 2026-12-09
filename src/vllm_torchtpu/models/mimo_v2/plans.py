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
"""Parallel plans as plain data: onboard check-model reads PLANS with ast.literal_eval
and compares each one with validation/plan_snapshots/<plan>.json."""

PLANS = {
    "tp8_ep8": {
        "accelerator": "tpu7x",
        "topology": "2x2x1",
        "tp": 8,
        "dp": 1,
        "ep": 8,
        "pp": 1,
        "enable_expert_parallel": True,
        "kv_cache_dtype": "auto",
        "quantization": "fp8",
        "expert_store_dtype": "mxfp4",
        "variant": "default",
    },
    "tp16_ep16": {
        "accelerator": "tpu7x",
        "topology": "2x2x2",
        "tp": 16,
        "dp": 1,
        "ep": 16,
        "pp": 1,
        "enable_expert_parallel": True,
        "kv_cache_dtype": "auto",
        "quantization": "fp8",
        "expert_store_dtype": "mxfp4",
        "variant": "default",
    },
}
