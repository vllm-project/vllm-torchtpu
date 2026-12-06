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
"""A new request's prompt as one int32 buffer, packed once in the engine core.

The engine core's input thread packs the prompt while it builds the Request:
the prefix-cache block hasher hashes its bytes (core/block_hash_bytes.py) and
the executor sends it to the workers as one buffer
(executors/tpu_multiproc_executor.py). Converting a list of Python ints costs
~20 ns per token, milliseconds for an agent prompt, so it is done once and kept
on the Request as ``PACKED_PROMPT`` while an executor reads it (``keep()``).
"""

from array import array

# The Request attribute that holds the packed prompt.
PACKED_PROMPT = "_tpu_packed_prompt"

# Tokens converted per call, so the input thread yields the GIL to the engine
# loop between slices.
_PACK_SLICE = 16384

_keeping = False


def keep() -> None:
    """Called by an executor that sends packed prompts to its workers."""
    global _keeping
    _keeping = True


def keeping() -> bool:
    """Whether a packed prompt has a reader once its Request is built."""
    return _keeping


def pack(tokens: list[int]) -> array:
    """``tokens`` as ``array("i")``; raises OverflowError for an id outside int32."""
    packed = array("i")
    for start in range(0, len(tokens), _PACK_SLICE):
        packed.fromlist(tokens[start : start + _PACK_SLICE])
    return packed
