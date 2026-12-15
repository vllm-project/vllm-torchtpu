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
"""ERNIE-5.5-Flash-Preview (``Ernie5_5_MoeForCausalLM``) on TPU; see README.md.

Kept import-free: ``register()`` runs at plugin load in every process, and the
registry imports ``model`` lazily by its module path.
"""

_PATCH_MODULE = "vllm_torchtpu.models.ernie55.patch"


def register() -> None:
    from vllm.model_executor.models import ModelRegistry
    from vllm.model_executor.models.config import MODELS_CONFIG_MAP

    from vllm_torchtpu import patch_registry
    from vllm_torchtpu.models.ernie55.config import ARCHITECTURE, TPUErnie55Config

    ModelRegistry.register_model(
        ARCHITECTURE, f"vllm_torchtpu.models.ernie55.model:{ARCHITECTURE}"
    )
    MODELS_CONFIG_MAP[ARCHITECTURE] = TPUErnie55Config

    # `patch.py`'s callbacks, once per process; `patch_registry` imports only
    # the standard library. transformers has no ERNIE 5.5 config class, and
    # this module may not import it (tests/models/test_model_directories.py),
    # so `pre_register` registers ours before vLLM reads the checkpoint.
    patches = tuple(
        patch_registry.Patch(f"{_PATCH_MODULE}:{target}", stages, model_config=gated)
        for target, stages, gated in (
            ("register_hf_config", ("pre_register",), False),
            ("maybe_patch_ernie55", ("platform_activation", "model_load"), True),
        )
    )
    registered = {p.target for p in patch_registry.PATCHES}
    new = tuple(p for p in patches if p.target not in registered)
    if new:
        # `apply()` reads the module's PATCHES on every call. The shared
        # literal is inferred as a fixed-length tuple, hence the ignore.
        patch_registry.PATCHES = (  # pyrefly: ignore[bad-assignment]
            *patch_registry.PATCHES,
            *new,
        )
