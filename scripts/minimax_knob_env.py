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
"""``os.environ``-like mapping for the MiniMax M3 benchmark scripts.

MiniMax M3 knobs are model plan slots, not environment variables. The bench
scripts set them like variables (presets, ``--env name=value``, arms); this
mapping routes a knob name (``msa_prefill_block_q``, or its former
``TPU_MINIMAX_M3_MSA_PREFILL_BLOCK_Q`` spelling) to
`plan.pin_value` with the text value, and every other key to ``os.environ``.
"""

import os
from collections.abc import Iterator, MutableMapping

from vllm_torchtpu.models.minimax_m3.experimental import plan as model_plan


def knob_slot(key: str) -> str | None:
    """The knob a key names, or None for a plain environment variable."""
    if key.startswith(model_plan.LEGACY_ENV_PREFIX):
        key = key[len(model_plan.LEGACY_ENV_PREFIX) :].lower()
    return key if key in model_plan.KNOBS else None


class KnobEnviron(MutableMapping):
    def __init__(self) -> None:
        self._text: dict[str, str] = {}  # knob slot -> text it was pinned to

    def __getitem__(self, key: str) -> str:
        slot = knob_slot(key)
        return self._text[slot] if slot else os.environ[key]

    def __setitem__(self, key: str, value: str) -> None:
        slot = knob_slot(key)
        if slot is None:
            os.environ[key] = value
            return
        model_plan.pin_value(slot, value)
        self._text[slot] = value

    def __delitem__(self, key: str) -> None:
        slot = knob_slot(key)
        if slot is None:
            del os.environ[key]
            return
        del self._text[slot]
        model_plan.pin_value(slot, None)

    def __iter__(self) -> Iterator[str]:
        yield from self._text
        yield from os.environ

    def __len__(self) -> int:
        return len(self._text) + len(os.environ)


environ = KnobEnviron()
