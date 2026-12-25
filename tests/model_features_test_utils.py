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
"""Turn shared features on in a test the way a model directory does.

`turn_on` lists a test model directory in `models.MODEL_DIRECTORIES` whose
`shared_features()` asks for the given features for `TEST_ARCHITECTURE` only,
and configures the process through the real `model_features.configure`. A test
of a feature's on path then goes through the same provider contract as a
served model directory (the real ones live in the model folders).
"""

import sys
import types
from types import SimpleNamespace
from typing import Any

from vllm_torchtpu import model_features, models

TEST_ARCHITECTURE = "_SharedFeaturesTestForCausalLM"
_DIRECTORY = "_shared_features_test_directory"


def turn_on(
    monkeypatch, vllm_config: Any = None, **features: Any
) -> model_features.SharedFeatures:
    """Configure this process with `features` from a listed test directory.

    `vllm_config` defaults to a config of `TEST_ARCHITECTURE`; a real config
    must name that architecture to get the features. Returns
    `model_features.current()`. The autouse conftest fixture resets the
    features after the test, and `monkeypatch` removes the directory.
    """
    package = types.ModuleType(f"{models.__name__}.{_DIRECTORY}")

    def register() -> None:
        pass

    def shared_features(config: Any) -> dict:
        if TEST_ARCHITECTURE not in config.model_config.architectures:
            return {}
        return dict(features)

    package.register = register
    package.shared_features = shared_features
    monkeypatch.setitem(sys.modules, package.__name__, package)
    if _DIRECTORY not in models.MODEL_DIRECTORIES:
        monkeypatch.setattr(
            models, "MODEL_DIRECTORIES", (*models.MODEL_DIRECTORIES, _DIRECTORY)
        )
    if vllm_config is None:
        vllm_config = SimpleNamespace(
            model_config=SimpleNamespace(
                architectures=[TEST_ARCHITECTURE], architecture=TEST_ARCHITECTURE
            )
        )
    model_features.reset()
    model_features.configure(vllm_config)
    return model_features.current()
