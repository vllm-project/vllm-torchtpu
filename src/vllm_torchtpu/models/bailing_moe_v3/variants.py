# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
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
"""Supported checkpoints of the family, each served by a plan in `plans.py`."""

VARIANTS = {
    "ling_32_flash": {
        "checkpoint": "inclusionAI/Ling-3.2-flash",
        "architecture": "BailingMoeV3VLForConditionalGeneration",
        "description": (
            "560B FP8 (128x128 blocks): 63 KDA + 9 gated MLA layers, 4 dense, "
            "512 experts top-8 + 1 shared; served text-only"
        ),
        "serve_args": ["--language-model-only"],
    },
    "ling_32_air": {
        "checkpoint": "inclusionAI/Ling-3.2-air",
        "architecture": "BailingMoeV3VLForConditionalGeneration",
        "description": (
            "124B FP8 (128x128 blocks): 35 KDA + 7 gated MLA layers (no q LoRA), "
            "2 dense, 512 experts top-8 + 1 shared; served text-only"
        ),
        "serve_args": ["--language-model-only"],
    },
}
