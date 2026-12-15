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
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Prime each request's decode stream with a short prompt suffix, as vLLM's
``vllm/v1/engine/detokenizer.py`` did before it primed with the whole prompt.
vLLM v0.35.0 primes with a prompt tail itself (``get_decode_stream_seed``)."""

from collections.abc import Sequence
from typing import Any

from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

REPLACEMENT_CHARACTER = "�"
# The lower bound vLLM used for the suffix.
SHORTEST_SUFFIX = 4
# Bounds the first step's decode to at most 24 tokens.
LONGEST_SUFFIX = 23


def prompt_suffix(
    tokenizer: Any, prompt_token_ids: Sequence[int], skip_special_tokens: bool
) -> Sequence[int]:
    """The shortest suffix of 4 to 23 tokens whose decode (honouring
    `skip_special_tokens`) is not empty and holds no replacement character,
    else the whole prompt. `tokenizer` is a `tokenizers.Tokenizer`."""
    longest = min(len(prompt_token_ids) - 1, LONGEST_SUFFIX)
    for length in range(SHORTEST_SUFFIX, longest + 1):
        suffix = prompt_token_ids[-length:]
        text = tokenizer.decode(suffix, skip_special_tokens=skip_special_tokens)
        if text and REPLACEMENT_CHARACTER not in text:
            return suffix
    return prompt_token_ids


class _PromptSuffixRequest:
    """A request as the detokenizer reads it, with the prompt cut to its
    suffix."""

    def __init__(self, request, prompt_token_ids: Sequence[int]):
        self._request = request
        self.prompt_token_ids = prompt_token_ids

    def __getattr__(self, name):
        return getattr(self._request, name)


# The first vLLM release whose detokenizer primes with a prompt tail.
UPSTREAM_FIX_VERSION = (0, 35)


# TODO(https://github.com/vllm-project/vllm/issues/71728): remove once the
# pinned vLLM is v0.35.0 or later (get_decode_stream_seed).
def patch_detokenizer_prime_suffix() -> bool | None:
    """Prime ``FastIncrementalDetokenizer``'s stream with the prompt suffix
    when a model directory turns on ``SharedFeatures.detok_prime_suffix`` and
    the installed vLLM is older than v0.35.0. Returns False while the field is
    off, so ``patch_registry`` tries again at the next activation."""
    from vllm import version as vllm_version

    from vllm_torchtpu import model_features

    if not model_features.current().detok_prime_suffix:
        return False
    if tuple(vllm_version.__version_tuple__[:2]) >= UPSTREAM_FIX_VERSION:
        logger.info(
            "Detok prime suffix: not applied, vLLM %s primes its decode stream "
            "with a prompt tail",
            vllm_version.__version__,
        )
        return None
    from vllm.v1.engine import detokenizer

    cls = detokenizer.FastIncrementalDetokenizer
    if getattr(cls, "_tpu_prime_suffix", False):
        return
    original_init = cls.__init__

    def __init__(self, tokenizer, request):
        prompt = request.prompt_token_ids
        if prompt is not None:
            suffix = prompt_suffix(
                tokenizer._tokenizer,
                prompt,
                request.sampling_params.skip_special_tokens,
            )
            if len(suffix) < len(prompt):
                request = _PromptSuffixRequest(request, suffix)
        original_init(self, tokenizer, request)

    cls.__init__ = __init__
    cls._tpu_prime_suffix = True
    logger.info(
        "Detok prime suffix: FastIncrementalDetokenizer primes its "
        "decode stream with a prompt suffix of %d to %d tokens",
        SHORTEST_SUFFIX,
        LONGEST_SUFFIX,
    )
