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
"""Qwen3.5's value for hybrid-state retention (``core/hybrid_retention.py``)."""

# Qwen3.5's reasoning chat template ends a prompt with the generation prompt
# ``<|im_start|>assistant\n<think>\n``, and the next turn of the conversation
# rewrites the last 4 tokens of it. A Mamba state checkpoint the next turn can
# hit must end at least this many tokens before the prompt does: pass it as
# ``HybridStateRetention(..., safe_tail_offset=SAFE_TAIL_OFFSET)``.
SAFE_TAIL_OFFSET = 4
