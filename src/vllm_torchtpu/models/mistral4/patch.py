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
"""Install Mistral-Small-4's MLA tuned block sizes and FP8 `kv_b_proj`
dequant for its served text architecture only."""

from typing import TYPE_CHECKING

from vllm_torchtpu.logger import init_logger

if TYPE_CHECKING:
    from vllm.config import ModelConfig

logger = init_logger(__name__)


def maybe_patch_mistral4(model_config: "ModelConfig | None" = None) -> bool | None:
    from vllm_torchtpu.models.mistral4.model import TEXT_ARCHITECTURES

    if model_config is None:
        return False
    # Gate on the served text architecture (`hf_text_config`), not the
    # top-level `PixtralForConditionalGeneration` wrapper: real Pixtral
    # vision-language checkpoints resolve to the same top-level architecture
    # but never build an MLA attention layer, so they would never reach
    # kernels/mla_dequant.py's installed method anyway -- this check just
    # keeps the gate precise about which checkpoint family it names.
    text_architectures = tuple(
        getattr(model_config.hf_text_config, "architectures", None) or ()
    )
    if not set(text_architectures) & set(TEXT_ARCHITECTURES):
        return False

    from vllm_torchtpu.models.mistral4.kernels import mla_dequant, mla_tuned_params

    mla_tuned_params.install()
    mla_dequant.install()
    logger.info(
        "Applied TPU patch: Mistral-Small-4 MLA tuned block sizes and FP8 "
        "kv_b_proj dequant."
    )
    return None
