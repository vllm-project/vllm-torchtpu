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
"""New requests' prompts and block ids sent to the workers as buffers.

An executor that broadcasts the scheduler output through vLLM's MessageQueue
(`TpuMultiprocExecutor`, `RayDistributedExecutorV2`) calls
`enable_prompt_packing` once and `pack_new_request_prompts` on every step; the
engine core's input thread packs each prompt ahead (`install_prompt_prepack`).
It calls `pack_new_request_block_ids` on every step too.
"""

import threading
import time
import weakref
from array import array
from importlib.metadata import entry_points
from typing import cast

from vllm.config import VllmConfig
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.sample.logits_processor import LOGITSPROCS_GROUP

from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

# Tokens converted per call when packing a prompt (~0.4 ms), so the input
# thread can release the GIL to the engine loop between slices.
_PACK_SLICE = 16384
_MAIN = threading.main_thread()

# Request id -> its prompt packed by `install_prompt_prepack`. The vLLM Request
# holds the array, so an entry lives no longer than its request. Written by the
# engine core's input thread, read by its busy loop. None while prompts are sent
# as lists.
_prepacked: "weakref.WeakValueDictionary[str, array] | None" = None

# (prompt list, its int32 array) that arrived packed (core/packed_prompt_wire.py),
# per thread: the input thread offers it right before vLLM builds the Request.
_offered = threading.local()


def offer_packed(tokens: list[int], packed: array) -> None:
    """Hand ``packed`` (the same ints as ``tokens``) to this thread's next
    ``take_packed(tokens)``."""
    _offered.item = (tokens, packed)


def take_packed(tokens: list[int]) -> array | None:
    """The array offered with this very list object, once; else None."""
    item = getattr(_offered, "item", None)
    if item is None or item[0] is not tokens:
        return None
    _offered.item = None
    return item[1]


def withdraw_packed() -> None:
    """Drop this thread's offer, taken or not."""
    _offered.item = None


def pack_tokens(tokens: list[int], release_gil: bool = False) -> array:
    """`array("i", tokens)`, converted a slice at a time.

    With `release_gil`, for the input thread: the GIL is released between
    slices. Otherwise the thread holds it for the interpreter's whole switch
    interval (5 ms) while the engine loop, which DP lockstep waits for, needs
    it.
    """
    # Never on the engine loop (main thread): a release there hands the GIL to
    # the input thread.
    release_gil = release_gil and threading.current_thread() is not _MAIN
    packed = array("i")
    for start in range(0, len(tokens), _PACK_SLICE):
        if release_gil and start:
            time.sleep(0)
        packed.fromlist(tokens[start : start + _PACK_SLICE])
    return packed


def unpack_tokens(packed: array, release_gil: bool = False) -> list[int]:
    """``packed.tolist()``, converted a slice at a time; ``release_gil`` as
    in `pack_tokens`."""
    release_gil = release_gil and threading.current_thread() is not _MAIN
    tokens: list[int] = []
    for start in range(0, len(packed), _PACK_SLICE):
        if release_gil and start:
            time.sleep(0)
        tokens.extend(packed[start : start + _PACK_SLICE].tolist())
    return tokens


def prompts_packed() -> bool:
    """Whether this engine core's executor sends new prompts packed."""
    return _prepacked is not None


def install_prompt_prepack() -> None:
    """Pack each new request's prompt in the engine core's input thread.

    Packing a whole prompt (prefix-cached part included) costs milliseconds for
    a 100k-token prompt. Done in `execute_model`, it runs on the engine loop
    between scheduling the request and sending the step to the workers, which
    then start that step late; an idle DP rank's late start delays every rank.
    `preprocess_add_request` already runs in the input thread, ahead of the
    loop, for this kind of per-request work; it has no extension point, so it
    is wrapped here. Inert unless an executor packs prompts
    (`enable_prompt_packing`). The packed copy (4 bytes per token) stays on the
    Request until it is freed.
    """
    from vllm.v1.engine.core import EngineCore

    original = EngineCore.preprocess_add_request
    if getattr(original, "_tpu_prompt_prepack", False):
        return

    def preprocess_add_request(self, request):
        req, wave = original(self, request)
        # A resumable (streaming-input) session reuses its request id: each
        # later ADD carries only its chunk, and the scheduler extends the
        # session's prompt. Its prompt is packed when it is scheduled.
        if (
            _prepacked is not None
            and not req.resumable
            and isinstance(req.prompt_token_ids, list)
        ):
            # VLLM_TPU_INCREMENTAL_BLOCK_HASH packed it already for the hash.
            packed = getattr(req, "_tpu_packed_prompt", None)
            if packed is None:
                # VLLM_TPU_PACKED_PROMPT_WIRE: it arrived packed.
                packed = take_packed(req.prompt_token_ids)
            if packed is None or len(packed) != len(req.prompt_token_ids):
                packed = pack_tokens(req.prompt_token_ids, release_gil=True)
            req._tpu_packed_prompt = packed
            _prepacked[req.request_id] = packed
        return req, wave

    preprocess_add_request._tpu_prompt_prepack = True  # type: ignore[attr-defined]
    EngineCore.preprocess_add_request = preprocess_add_request  # type: ignore[method-assign]


def pack_new_request_prompts(scheduler_output: SchedulerOutput) -> None:
    """Turn each new request's `prompt_token_ids` list into an `array("i")`.

    The list is the whole prompt, prefix-cached part included: the broadcast
    pickles it int by int, every worker unpickles it into new int objects, and
    `InputBatch.add_request` converts it back element by element -- milliseconds
    for a 100k-token prompt, on the step that first schedules the request. An
    `array("i")` pickles as one buffer and copies into `token_ids_cpu` as one
    block; indexing it still yields ints. The scheduler's own consumers (KV
    connector metadata) ran in `schedule()`, before this, on the list.
    """
    prepacked = _prepacked if _prepacked is not None else {}
    for new_req in scheduler_output.scheduled_new_reqs:
        packed = prepacked.pop(new_req.req_id, None)
        if not isinstance(new_req.prompt_token_ids, list):
            continue
        prompt = new_req.prompt_token_ids
        n = len(prompt)
        if packed is not None and 0 < n < len(packed) and packed[n - 1] == prompt[-1]:
            # A KV connector dropped the prompt's last tokens after it was
            # packed (the P/D producer stops one token short of the prompt).
            # Only truncation from the end is assumed: no engine-side code
            # shortens a prompt any other way.
            packed = packed[:n]
        if (
            packed is None
            or len(packed) != n
            or (prompt and (packed[0] != prompt[0] or packed[-1] != prompt[-1]))
        ):
            # Not packed ahead (a resumable session, the in-process client
            # without engine_core patches) or the prompt changed after it was
            # packed: pack what is sent.
            packed = pack_tokens(prompt)
        # Deliberately not the declared list[int]: the same ints, sent as one
        # buffer to consumers `_may_pack_prompts` vetted.
        new_req.prompt_token_ids = cast(list[int], packed)


def pack_new_request_block_ids(scheduler_output: SchedulerOutput) -> None:
    """Turn each new request's per-group block-id lists into `array("i")`s.

    A request admitted at a long context carries one id per block in every
    KV cache group (DeepSeek-V4.1 decode at 128k tokens: 8 groups x 500 ids).
    The broadcast pickles each id, every worker unpickles it into a new int,
    and `BlockTable.append_row` writes the row element by element from the
    list. An `array("i")` pickles as one buffer and copies into the table as
    one block. The worker's other use, `extend` with the ids of later steps,
    works on an array alike. The scheduler's own consumers ran in
    `schedule()`, before this, on the lists. Unlike prompts, no gate: block
    ids reach no logits processor or other plugin-facing consumer.
    """
    for new_req in scheduler_output.scheduled_new_reqs:
        block_ids = new_req.block_ids
        if block_ids and isinstance(block_ids[0], list):
            # Deliberately not the declared lists: the same ids, as buffers.
            new_req.block_ids = cast(
                tuple[list[int], ...], tuple(_pack_block_ids(ids) for ids in block_ids)
            )


def _pack_block_ids(ids: list[int]) -> array:
    """`array("i", ids)`, its leading null-block ids (0) filled as zero bytes.

    A sliding-window group's list holds a null placeholder for every block
    below the window, most of it at long context. Counting them and checking
    that they lead the list run in C; any other list is converted as is.
    """
    nulls = ids.count(0)
    if not nulls or any(ids[:nulls]):
        return array("i", ids)
    packed = array("i", bytes(nulls * array("i").itemsize))
    packed.fromlist(ids[nulls:])
    return packed


def _may_pack_prompts(vllm_config: VllmConfig) -> bool:
    """Whether no worker-side consumer can rely on the prompt being a list.

    The worker hands prompts to logits processors, configured or installed as
    plugins, and to the thinking-budget state (`BatchUpdate.added`), which may
    use list semantics: a slice of an array compared with a list is never
    equal, and array + list raises.
    """
    return (
        vllm_config.reasoning_config is None
        and not vllm_config.model_config.logits_processors
        and not entry_points(group=LOGITSPROCS_GROUP)
    )


def enable_prompt_packing(vllm_config: VllmConfig) -> bool:
    """Whether this engine core's executor sends new prompts packed.

    When `_may_pack_prompts` allows it, the input thread starts packing each
    new request's prompt (`install_prompt_prepack`) and the executor sends it
    as that buffer (`pack_new_request_prompts`).
    """
    global _prepacked
    pack = _may_pack_prompts(vllm_config)
    if pack and _prepacked is None:
        _prepacked = weakref.WeakValueDictionary()
    logger.info(
        "New requests' prompts go to the workers as %s.",
        "array('i')" if pack else "lists",
    )
    return pack
