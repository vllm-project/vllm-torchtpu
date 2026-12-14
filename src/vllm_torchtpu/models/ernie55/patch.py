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
"""TPU patch-registry callbacks of ERNIE 5.5; ``register()`` adds them."""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from vllm.config import ModelConfig


def register_hf_config() -> None:
    """Make `AutoConfig` resolve ERNIE 5.5 before vLLM reads the checkpoint's
    config (``pre_register``). Processes that unpickle the config register it
    when they import ``hf_config``."""
    from vllm_torchtpu.models.ernie55.hf_config import register_ernie55_config

    register_ernie55_config()


def maybe_patch_ernie55(model_config: "ModelConfig | None") -> bool | None:
    """Route ERNIE 5.5's layers to the code under ``models/ernie55/`` before
    the model is built; other architectures keep the shared paths."""
    from vllm_torchtpu.models.ernie55.config import ARCHITECTURE

    if model_config is None or ARCHITECTURE not in (
        getattr(model_config, "architectures", None) or []
    ):
        return False

    from vllm_torchtpu.models.ernie55.adapter import quantization
    from vllm_torchtpu.models.ernie55.kernels import (
        compress_and_store,
        native_sc_gather,
    )

    quantization.register()
    quantization.install()
    compress_and_store.install()
    native_sc_gather.install()
    return None
