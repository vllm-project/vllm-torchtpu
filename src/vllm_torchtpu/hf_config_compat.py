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
"""Version-tolerant helpers for Hugging Face ``PretrainedConfig`` subclasses."""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

import transformers.configuration_utils as _hf_config_utils

if TYPE_CHECKING:
    from transformers.configuration_utils import SubConfigSpec


def sub_config_spec(config_class: type) -> SubConfigSpec:
    """Wrap ``config_class`` in ``SubConfigSpec`` when transformers provides it.

    ``SubConfigSpec`` was added in transformers 5.20.0; older versions wrap
    bare config classes on subclass creation.
    """
    spec_cls = _hf_config_utils.__dict__.get("SubConfigSpec")
    if spec_cls is None:
        return cast("SubConfigSpec", config_class)
    return spec_cls(config_class=config_class)
