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
"""Compile-prefix inference for ``support_torch_compile`` modules."""

import torch
from vllm.compilation import backends as vllm_compilation_backends


def infer_compile_prefix(module: torch.nn.Module) -> str | None:
    """Infer a deterministic compile prefix from child modules with `prefix`.

    Models like `Glm4MoeModel` forward `prefix` to children without saving
    `self.prefix`. Stripping `.<rel_path>` recovers the parent prefix, and
    non-backbone `vllm.compilation.backends.model_tag` (e.g. `eagle_head`)
    isolates draft/MTP graphs from the backbone.
    """
    for rel_path, child in module.named_modules():
        child_prefix = getattr(child, "prefix", None)
        suffix = f".{rel_path}"
        if not (
            rel_path
            and isinstance(child_prefix, str)
            and child_prefix.endswith(suffix)
        ):
            continue
        if inferred := child_prefix.removesuffix(suffix):
            tag = vllm_compilation_backends.model_tag
            return inferred if tag == "backbone" else f"{tag}.{inferred}"
    return None
