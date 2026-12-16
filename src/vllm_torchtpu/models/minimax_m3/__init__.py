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
"""MiniMax M3 model directory (see README.md).

Import-free, so that `models.register_model_directories()` can call
`register` at plugin load in every process, before vLLM selects a model. It
calls it once `minimax_m3` is listed in `models.MODEL_DIRECTORIES` (the model
entry, #3260).
"""


def register() -> None:
    """Nothing to register yet: the model entry fills this in."""
