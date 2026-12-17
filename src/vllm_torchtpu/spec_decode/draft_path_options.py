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
"""Draft-path programs, from ``additional_config["tpu_draft_path"]``.

    --additional-config '{"tpu_draft_path": {"greedy_top_tokens": true}}'

A key left out of the section takes the target model's serving default where
the model has one (it is written into the section at engine start, so every
process reads the same value), else ``False``. A key set in the section is
kept as set. Each field's env key, when set, overrides the field
(``spec_decode/utils.py``). The options change compiled programs, so the
section is part of the compile-cache key. The platform's config check calls
:func:`validate`.
"""

from collections.abc import Mapping
from dataclasses import dataclass, fields
from typing import Any

from vllm_torchtpu import config_section

SECTION = "tpu_draft_path"


@dataclass(frozen=True)
class DraftPathOptions:
    decode_carry: bool = False
    """The runner's batch-1 decode carry (``runner/decode_carry.py``): with
    asynchronous scheduling and ``max_num_seqs == 1``, a steady decode step
    feeds the previous step's corrected device tensors to one compiled
    program instead of uploading input ids, positions and sequence lengths.
    No env key."""

    fast_token_substitution: bool = False
    """The runner's steady-decode upload fast paths
    (``VLLM_TPU_FAST_TOKEN_SUBSTITUTION``)."""

    fused_draft_loop: bool = False
    """An MTP draft's loop steps as one compiled program
    (``VLLM_TPU_FUSED_DRAFT_LOOP``). Never under EP-DP lockstep, nor for a
    draft that shares the target's KV cache."""

    greedy_top_tokens: bool = False
    """The vocabulary-parallel argmax for greedy steps
    (``TPU_GREEDY_TOP_TOKENS``)."""

    quantize_target_lm_head: bool = False
    """The target computes its logits with a W8A8 FP8 copy of its LM head,
    made after the draft binds the BF16 head, which the draft keeps
    (``TPUModelRunner._quantize_target_lm_head``). A quality/speed trade-off;
    no env key."""


def parse(raw: Any) -> DraftPathOptions:
    """The ``tpu_draft_path`` section as options; None gives the defaults.

    Strict: an unknown key, or a value that is not a bool, raises
    ``ValueError`` (``config_section.parse``).
    """
    return config_section.parse(DraftPathOptions, SECTION, raw)


def get(vllm_config: Any) -> DraftPathOptions:
    """The engine's draft-path options (the defaults for a config without an
    ``additional_config``)."""
    additional = getattr(vllm_config, "additional_config", None)
    if not isinstance(additional, dict):
        return DraftPathOptions()
    return parse(additional.get(SECTION))


def validate(vllm_config: Any) -> None:
    """Parse the section while the platform checks the config, so a typo or
    a wrongly typed value fails before the workers start.

    Raises:
      ValueError: the section does not parse.
    """
    get(vllm_config)


def fill_unset(vllm_config: Any, defaults: Mapping[str, bool]) -> None:
    """Write a model's serving defaults into the section, for each key the
    user left out of it; a key the user set keeps its value.

    Raises:
      ValueError: a default names no field, or the user's section is not a
        JSON object.
    """
    names = {f.name for f in fields(DraftPathOptions)}
    unknown = sorted(set(defaults) - names)
    if unknown:
        raise ValueError(f"{SECTION} has no fields {unknown}")
    if not isinstance(vllm_config.additional_config, dict):
        vllm_config.additional_config = {}
    section = vllm_config.additional_config.setdefault(SECTION, {})
    if not isinstance(section, dict):
        raise ValueError(
            f"additional_config.{SECTION} must be a JSON object, "
            f"got {type(section).__name__}"
        )
    for name, value in defaults.items():
        section.setdefault(name, value)
