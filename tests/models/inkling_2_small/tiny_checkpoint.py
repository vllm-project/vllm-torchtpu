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
"""The tiny Inkling2 checkpoint of the Inkling-2-Small tests: Inkling-2-Mini's
(``tests/models/inkling2_mini/reference_checkpoint.py``) as a plain stack,
every expert MXFP8 as in Inkling-2-Small-MXFP8.

Imports torch and the Mini module only, so ``make_hf_reference.py`` builds
the identical tensors in a venv with a newer transformers.
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parents[1] / "inkling2_mini"))
import reference_checkpoint as ref  # noqa: E402

TINY_TEXT_CONFIG = {k: v for k, v in ref.TINY_TEXT_CONFIG.items() if k != "loop_config"}
MXFP8_LAYERS = tuple(range(TINY_TEXT_CONFIG["num_hidden_layers"]))


def make_checkpoint() -> dict[str, torch.Tensor]:
    return ref.make_checkpoint(TINY_TEXT_CONFIG, MXFP8_LAYERS)
