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
"""The cost estimates Pallas TPU kernels pass to XLA."""

import json
import re

import jax
from jax.sharding import AbstractMesh, use_abstract_mesh

# A tpu_custom_call's backend config (JSON, escaped in the MLIR text) holds the
# estimate; the op's kernel_name attribute follows it.
_ESTIMATE = re.compile(
    r'\\22cost_estimate\\22: (\{.*?\}).*?kernel_name = "([^"]+)"', re.S
)


def kernel_cost_estimates(
    fn, *args, mesh: AbstractMesh | None = None
) -> dict[str, dict[str, int]]:
    """Each kernel's estimate in the TPU lowering of `fn(*args)`, by kernel
    name: on a TPU backend, or on any backend inside the abstract TPU
    `mesh`."""
    if mesh is None:
        text = jax.jit(fn).lower(*args).as_text()
    else:
        with use_abstract_mesh(mesh):
            lowered = jax.jit(fn).trace(*args).lower(lowering_platforms=("tpu",))
        text = lowered.as_text()
    return {
        name: json.loads(body.replace("\\22", '"').replace("\\0A", ""))
        for body, name in _ESTIMATE.findall(text)
    }
