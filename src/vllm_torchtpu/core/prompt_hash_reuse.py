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
"""TPU_REUSE_PROMPT_BLOCK_HASHES: a new request takes the prefix-cache block
hashes of the prompt blocks it shares with a recent request.

The engine core's input thread hashes every full block of a new prompt
(pickle + sha256 per block) before the request is queued. An agent turn's
prompt is the previous turn's prompt plus a short tail, so each turn rehashed
~1.5K blocks of a 200K-token prompt, ~10 ms, while the request waited.

A block's hash depends only on the hash of the block before it, the block's
token ids and its extra keys. For a request without multimodal inputs, LoRA or
prompt embeddings, the only extra key is the cache salt, on the first block.
So two prompts with the same salt and the same first k full blocks of ids have
the same first k hashes: the request takes them from the recent prompt and
vLLM's own hasher computes the rest.

The shared prefix is found on the int32 ids that TPU_COMPACT_PROMPT_WIRE
delivers, with numpy; prompts that came as a list are hashed as before. The
input thread is the only reader and writer of the recent-prompt list.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass

import numpy as np

from vllm_torchtpu import envs
from vllm_torchtpu.core import compact_prompt_tokens
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

_ATTR = "_tpu_recent_prompt_hashes"

# Ids compared per numpy call when measuring a shared prefix; doubles each call.
_FIRST_COMPARED = 4096


def shared_prefix_length(a: np.ndarray, b: np.ndarray) -> int:
    """How many leading ids ``a`` and ``b`` have in common."""
    n = min(len(a), len(b))
    lo, step = 0, _FIRST_COMPARED
    while lo < n:
        hi = min(n, lo + step)
        diff = np.flatnonzero(a[lo:hi] != b[lo:hi])
        if len(diff):
            return lo + int(diff[0])
        lo, step = hi, step * 2
    return n


@dataclass
class _Prompt:
    ids: np.ndarray
    hashes: list
    salt: str | None


class RecentPromptHashes:
    """The block hashes of the most recent prompts, by their ids."""

    def __init__(self, max_prompts: int):
        self._max_prompts = max_prompts
        self._prompts: OrderedDict[int, _Prompt] = OrderedDict()

    def longest_prefix(
        self, ids: np.ndarray, salt: str | None, block_size: int
    ) -> tuple[_Prompt | None, int]:
        """The recent prompt sharing the most full blocks with ``ids``, and how
        many."""
        best, best_blocks = None, 0
        for prompt in reversed(self._prompts.values()):
            if prompt.salt != salt or len(prompt.hashes) <= best_blocks:
                continue
            if not np.array_equal(prompt.ids[:block_size], ids[:block_size]):
                continue
            blocks = min(
                shared_prefix_length(prompt.ids, ids) // block_size, len(prompt.hashes)
            )
            if blocks > best_blocks:
                best, best_blocks = prompt, blocks
        return best, best_blocks

    def add(self, prompt: _Prompt, replaces: _Prompt | None) -> None:
        if replaces is not None:
            self._prompts.pop(id(replaces), None)
        self._prompts[id(prompt)] = prompt
        while len(self._prompts) > self._max_prompts:
            self._prompts.popitem(last=False)


def seeded_block_hasher(hasher, prefix_hashes: list):
    """``hasher`` whose first call returns ``prefix_hashes`` followed by what
    ``hasher`` computes after them; later calls are ``hasher``'s own."""
    pending = [prefix_hashes]

    def seeded(request):
        if not pending:
            return hasher(request)
        prefix = pending.pop()
        hashes = request.block_hashes
        start = len(hashes)
        hashes.extend(prefix)
        try:
            rest = hasher(request)
        finally:
            del hashes[start:]
        return [*prefix, *rest]

    return seeded


def _reusable(request) -> bool:
    """No extra keys besides the cache salt: the inputs of vLLM's
    ``generate_block_hash_extra_keys``."""
    return (
        not request.mm_features
        and request.lora_request is None
        and request.prompt_embeds is None
    )


def install_prompt_hash_reuse() -> None:
    max_prompts = envs.TPU_REUSE_PROMPT_BLOCK_HASHES
    if not max_prompts:
        return

    from vllm.v1.engine.core import EngineCore

    if getattr(EngineCore, "_tpu_prompt_hash_reuse", False):
        return
    if not envs.TPU_COMPACT_PROMPT_WIRE:
        logger.warning(
            "TPU_REUSE_PROMPT_BLOCK_HASHES is inert without TPU_COMPACT_PROMPT_WIRE: "
            "the shared prefix is found on the wire's int32 prompt ids."
        )
        return
    orig_preprocess = EngineCore.preprocess_add_request

    def preprocess_add_request(self, request):
        ids = compact_prompt_tokens.wire_prompt_ids(request)
        hasher = self.request_block_hasher
        if ids is None or hasher is None or not _reusable(request):
            return orig_preprocess(self, request)
        recent = self.__dict__.get(_ATTR)
        if recent is None:
            recent = RecentPromptHashes(max_prompts)
            setattr(self, _ATTR, recent)
        block_size = self.scheduler.hash_block_size
        base, blocks = recent.longest_prefix(ids, request.cache_salt, block_size)
        if blocks:
            self.request_block_hasher = seeded_block_hasher(
                hasher, base.hashes[:blocks]
            )
        try:
            req, wave = orig_preprocess(self, request)
        finally:
            self.request_block_hasher = hasher
        full_blocks = len(ids) // block_size
        if len(req.block_hashes) != full_blocks:
            raise RuntimeError(
                f"TPU_REUSE_PROMPT_BLOCK_HASHES: {len(req.block_hashes)} block "
                f"hashes for {len(ids)} prompt ids at hash block size {block_size}"
            )
        replaces = base if base is not None and blocks == len(base.hashes) else None
        recent.add(_Prompt(ids, list(req.block_hashes), request.cache_salt), replaces)
        return req, wave

    EngineCore.preprocess_add_request = (  # type: ignore[method-assign]
        preprocess_add_request
    )
    EngineCore._tpu_prompt_hash_reuse = True  # type: ignore[attr-defined]
    logger.info(
        "TPU_REUSE_PROMPT_BLOCK_HASHES: new requests take the block hashes of "
        "the prompt blocks they share with the %d most recent prompts.",
        max_prompts,
    )
