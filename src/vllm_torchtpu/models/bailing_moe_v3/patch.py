# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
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
"""Bailing patches: vLLM 0.34.0 config parsing, TPU KDA layer, routing, MLA blocks."""

import functools
from typing import TYPE_CHECKING, Any

from vllm_torchtpu.models.bailing_moe_v3.model import ARCHITECTURES

if TYPE_CHECKING:
    from vllm.config import ModelConfig


def _text_mrope_section(text_config: Any) -> list[int] | None:
    if isinstance(text_config, dict):
        rope_parameters = text_config.get("rope_parameters") or {}
        section = text_config.get("mrope_section", rope_parameters.get("mrope_section"))
    else:
        section = (getattr(text_config, "rope_parameters", None) or {}).get(
            "mrope_section"
        )
    return None if section is None else list(section)


def backport_vl_config_mrope_section() -> None:
    """Default the VL config's M-RoPE section to the text config's, as vLLM main
    does.

    vLLM 0.34.0 defaults a missing top-level ``mrope_section`` to [12, 10, 10]
    and then rejects a checkpoint whose ``text_config`` sets another section
    (Ling-3.2-flash and -air: [8, 12, 12]), so the config never parses.
    """
    # TODO: Remove once the pinned vLLM includes the upstream default.
    from vllm.transformers_utils.configs import bailing_moe_v3_vl

    config_cls = bailing_moe_v3_vl.BailingMoeV3VLConfig
    if getattr(config_cls.__init__, "_tpu_mrope_backport", False):
        return
    original = config_cls.__init__

    @functools.wraps(original)
    def __init__(self, *, text_config=None, mrope_section=None, **kwargs) -> None:
        if mrope_section is None and text_config is not None:
            mrope_section = _text_mrope_section(text_config)
        original(self, text_config=text_config, mrope_section=mrope_section, **kwargs)

    __init__._tpu_mrope_backport = True  # pyrefly: ignore[missing-attribute]
    config_cls.__init__ = __init__


def maybe_patch_bailing_moe_v3(
    model_config: "ModelConfig | None" = None,
) -> bool | None:
    if model_config is None or model_config.architecture not in ARCHITECTURES:
        return False

    from vllm_torchtpu.models.bailing_moe_v3 import attention  # noqa: F401
    from vllm_torchtpu.models.bailing_moe_v3.adapter import routing
    from vllm_torchtpu.models.bailing_moe_v3.kernels import mla_tuned_params

    # Both run before the model is built (model_load) and first traced.
    routing.install()
    mla_tuned_params.install()
