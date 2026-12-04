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
# pyrefly: ignore-errors
"""The experimental tier's torch custom-op boundary outside the op wrappers.

`moe_decode.py` and `sample/candidate_sampling.py` build their `jax_op`
through `build_jax_op`, so every custom-op boundary of the tier sits under
`ops/`, which the compile cache key hashes (the two modules themselves are
registered in `hooks.register_runtime`).
"""

from collections.abc import Callable
from typing import Any

from torch_tpu._internal import pallas


def build_jax_op(name: str, fn: Callable[..., Any], **kwargs: Any) -> Any:
    """`torch_tpu`'s `pallas.jax_op(name, fn, **kwargs)`, unchanged."""
    return pallas.jax_op(name, fn, **kwargs)
