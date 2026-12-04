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
through `pallas_op` / `qwen4_exp_op`, so every custom-op boundary of the tier
sits under `ops/`, which the compile cache key hashes (the two modules
themselves are registered in `hooks.register_runtime`). Each builder fixes
the op's namespace prefix as a literal, so the experimental contract check
(`tests/models/test_experimental_contract.py`) can read it.
"""

from collections.abc import Callable
from typing import Any

from torch_tpu._internal import pallas


def pallas_op(op: str, fn: Callable[..., Any], **kwargs: Any) -> Any:
    """`torch_tpu`'s `pallas.jax_op("pallas::qwen4_exp_<op>", fn, **kwargs)`."""
    return pallas.jax_op(f"pallas::qwen4_exp_{op}", fn, **kwargs)


def qwen4_exp_op(op: str, fn: Callable[..., Any], **kwargs: Any) -> Any:
    """`torch_tpu`'s `pallas.jax_op("qwen4_exp::<op>", fn, **kwargs)`."""
    return pallas.jax_op(f"qwen4_exp::{op}", fn, **kwargs)
