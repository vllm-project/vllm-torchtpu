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
"""Steps of a prompt-only runner (a DSpark PD producer, prefill-only MTP).

vLLM pads a waiting request that has one token left to compute (a full
prefix-cache hit) to ``1 + num_spec_tokens`` rows of placeholder drafts when no
prefill runs ahead of it in the step (``Scheduler.schedule``,
``pad_spec_decode``), so the step can keep a uniform decode shape. A
prompt-only runner proposes no drafts and verifies none: it runs the request's
last prompt token alone and reports that one sampled token. The scheduler then
books every padded draft as rejected (``update_from_output`` rolls
``num_computed_tokens`` and, under async scheduling, the output placeholders
back), as for a verify that accepts nothing. vLLM's spec-decoding stats then
count those K drafts as proposed and rejected, so the leg's acceptance metric
dips on such steps; the output does not change.
"""

from __future__ import annotations

import copy
import dataclasses
from typing import Any

import numpy as np

from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

PLACEHOLDER_DRAFT = -1


def drop_placeholder_drafts(scheduler_output) -> tuple[Any, dict[str, int]]:
    """`scheduler_output` without its placeholder-draft rows, and the number of
    drafts dropped per request.

    The step is a copy (the engine core may share the object in-process and
    reads the drafts back in update_from_output), or the object itself when
    nothing is padded. A request with a real draft keeps it, for the runner to
    refuse.
    """
    spec = scheduler_output.scheduled_spec_decode_tokens
    padded = {
        req_id: len(drafts)
        for req_id, drafts in spec.items()
        if drafts and all(t == PLACEHOLDER_DRAFT for t in drafts)
    }
    if not padded:
        return scheduler_output, {}
    num_scheduled = dict(scheduler_output.num_scheduled_tokens)
    for req_id, num_drafts in padded.items():
        num_scheduled[req_id] -= num_drafts
    kept_spec = {r: d for r, d in spec.items() if r not in padded}
    logger.debug(
        "Prompt-only step: running %d padded request(s) without their %d "
        "placeholder draft rows: %s",
        len(padded),
        sum(padded.values()),
        sorted(padded),
    )
    out = copy.copy(scheduler_output)
    out.num_scheduled_tokens = num_scheduled
    out.total_num_scheduled_tokens = scheduler_output.total_num_scheduled_tokens - sum(
        padded.values()
    )
    out.scheduled_spec_decode_tokens = kept_spec
    return out, padded


def compact_grammar_rows(grammar_output, scheduler_output, padded: dict[str, int]):
    """`grammar_output` with one bitmask row per padded request.

    vLLM builds the bitmask from its own step, in which a padded request still
    has its K placeholder drafts: K + 1 rows (StructuredOutputManager.
    grammar_bitmask), of which row 0 constrains the token after the prompt and
    the rest are permissive. The runner samples that request as a plain final
    prompt token, one row, so keep row 0 and drop the other K.
    """
    if grammar_output is None or not padded:
        return grammar_output
    spec = scheduler_output.scheduled_spec_decode_tokens
    keep: list[int] = []
    row = 0
    for req_id in grammar_output.structured_output_request_ids:
        num_rows = 1 + len(spec.get(req_id, ())) + padded.get(req_id, 0)
        keep.extend([row] if req_id in padded else range(row, row + num_rows))
        row += num_rows
    bitmask_rows = grammar_output.grammar_bitmask.shape[0]
    if row != bitmask_rows:
        raise RuntimeError(
            f"grammar bitmask has {bitmask_rows} rows, expected {row} for "
            f"requests {grammar_output.structured_output_request_ids}"
        )
    return dataclasses.replace(
        grammar_output,
        grammar_bitmask=grammar_output.grammar_bitmask[
            np.asarray(keep, dtype=np.int64)
        ],
    )
