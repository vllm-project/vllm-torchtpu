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
"""Supported variants: on main, tested, reviewed."""

VARIANTS = {
    "default": {
        "description": (
            "the published checkpoint: text backbone, bf16 qkv (dequantized from"
            " the fused fp8 projection at load), fp8 dense MLP, MXFP4 routed"
            " experts served as native fp4 with block-32 scales, bf16 o_proj"
        ),
    },
}
