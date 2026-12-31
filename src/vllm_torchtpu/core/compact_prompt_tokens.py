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
"""Ship new requests' prompt ids to the workers as int32 arrays.

Off by default; a model directory turns it on
(``SharedFeatures.compact_new_req_tokens``).

A request's first `NewRequestData` carries its whole prompt as a Python list.
The scheduler output is pickled once in the engine core and unpickled on every
worker, and the worker then copies the list into its `InputBatch` row. Both
steps cost time per token, once per new request, on the worker main thread
right before the step that contains the request's first prefill chunk; with
agentic prompts of 100K-680K tokens the device waits for them.

With the feature on:
- the engine core's input thread (`EngineCore.preprocess_add_request`, which
  runs in parallel with the busy loop) converts each prompt of at least
  ``SharedFeatures.compact_new_req_tokens_min`` tokens to an int32 ndarray,
  once;
- `NewRequestData.from_request` sends that array instead of the list. Pickle
  protocol 5 moves it as one out-of-band buffer, and the worker's
  `token_ids_cpu[row, :n] = ids` becomes a memcpy;
- `CachedRequestState.get_token_id` returns a Python int for array-backed
  prompts, as it does for lists.

The engine core's own `Request.prompt_token_ids` stays a list (block hashing,
the KV connectors and the scheduler read it). Off: nothing is patched.
"""

from __future__ import annotations

import weakref

import numpy as np

from vllm_torchtpu import model_features
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

# The engine core's `Request` -> its int32 prompt array. Written by the input
# thread, read when the request's first `NewRequestData` is built; an entry
# goes away with its request.
_ARRAYS: weakref.WeakKeyDictionary[object, np.ndarray] = weakref.WeakKeyDictionary()


def to_compact(token_ids, min_tokens: int) -> np.ndarray | None:
    """Returns an int32 copy of `token_ids`, or None if too short or too wide."""
    if token_ids is None or len(token_ids) < max(1, min_tokens):
        return None
    try:
        arr = np.asarray(token_ids, dtype=np.int32)
    except (OverflowError, TypeError, ValueError) as e:
        logger.warning_once(
            "Compact prompt tokens: a prompt's ids do not fit an int32 array "
            "(%s: %s); sending them as a list.",
            type(e).__name__,
            str(e),
        )
        return None
    if arr.ndim != 1:
        logger.warning_once(
            "Compact prompt tokens: a prompt's ids form a %d-D array, not 1-D; "
            "sending them as a list.",
            arr.ndim,
        )
        return None
    arr.flags.writeable = False
    return arr


def compact_for(request, prompt_token_ids):
    """The array to send for `request`, if it still matches its prompt."""
    arr = _ARRAYS.get(request)
    if arr is None or prompt_token_ids is None:
        return None
    if prompt_token_ids is not request.prompt_token_ids or len(arr) != len(
        prompt_token_ids
    ):
        logger.info_once(
            "Compact prompt tokens: a request's prompt changed after its "
            "int32 copy was made (e.g. a KV connector trimmed it); "
            "sending it as a list."
        )
        logger.debug(
            "Compact prompt tokens: prompt length changed (%d ids now, %d in copy).",
            len(prompt_token_ids),
            len(arr),
        )
        return None
    return arr


def install_compact_prompt_tokens() -> bool:
    """Installs the three patches when the feature is on.

    Returns False while the feature is off, so the patch registry calls it
    again at the next stage: an earlier stage may have seen a config without
    a model (`model_features.configure` ignores it), and the real config may
    turn the feature on. The registry runs it at most once after that.
    """
    features = model_features.current()
    if not features.compact_new_req_tokens:
        return False
    min_tokens = features.compact_new_req_tokens_min

    from vllm.v1.core.sched.output import NewRequestData
    from vllm.v1.engine.core import EngineCore

    from vllm_torchtpu.runner.vllm_v1.worker.gpu_input_batch import CachedRequestState

    orig_preprocess = EngineCore.preprocess_add_request

    def preprocess_add_request(self, request):
        req, wave = orig_preprocess(self, request)
        arr = to_compact(req.prompt_token_ids, min_tokens)
        if arr is not None:
            _ARRAYS[req] = arr
        return req, wave

    EngineCore.preprocess_add_request = preprocess_add_request

    orig_from_request = NewRequestData.from_request.__func__

    def from_request(cls, request, *args, **kwargs):
        data = orig_from_request(cls, request, *args, **kwargs)
        arr = compact_for(request, data.prompt_token_ids)
        if arr is not None:
            data.prompt_token_ids = arr
        return data

    NewRequestData.from_request = classmethod(from_request)

    orig_get_token_id = CachedRequestState.get_token_id

    def get_token_id(self, idx: int) -> int:
        tok = orig_get_token_id(self, idx)
        return int(tok) if isinstance(tok, np.integer) else tok

    CachedRequestState.get_token_id = get_token_id

    logger.info(
        "Compact prompt tokens: new requests' prompt ids (>= %d tokens) "
        "go to the workers as int32 arrays.",
        min_tokens,
    )
    return True
