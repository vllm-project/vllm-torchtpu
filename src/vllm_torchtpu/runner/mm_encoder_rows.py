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
"""Encoder outputs kept as row handles into their encoder batch's output.

vLLM keeps each multimodal item's encoder output as its own tensor, sliced
out of the encoder batch, re-sliced per scheduled token range, concatenated
per step and gathered into the token embeddings. On TPU every one of those
ops takes its shape from the items' token counts, so each new image layout
compiles them again.

Here an item is the batch output it came from plus its row indices there
(`EncoderRows`); slicing a token range slices the row indices on the host.
A step's embeddings are gathers by host-built indices (`EncoderEmbeds.gather`),
whose programs take their shapes from encoder budgets and token buckets only,
compiled at warm-up. Nothing is copied when an output is cached, and the batch
output lives exactly as long as an item of it is in vLLM's encoder cache,
where a shared table would copy every output into it once more.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any, Protocol, cast, runtime_checkable

import numpy as np
import torch

from vllm_torchtpu.utils import synchronize_tensors

if TYPE_CHECKING:
    from vllm_torchtpu.runner.tpu_runner import TPUModelRunner

# Uploads a host tensor without blocking, keeping it alive until the device
# has read it (the runner's `stage_h2d_upload`).
Upload = Callable[[torch.Tensor], torch.Tensor]


class EncoderRows:
    """Rows of one encoder batch output: an item, or a token range of one."""

    # vLLM tags each item it gathers with its `modality`.
    __slots__ = ("modality", "rows", "source")
    ndim = 2

    def __init__(self, source: torch.Tensor, rows: np.ndarray) -> None:
        self.source = source
        self.rows = rows

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, key: slice) -> EncoderRows:
        if not isinstance(key, slice):
            raise TypeError("EncoderRows supports slices only")
        return EncoderRows(self.source, self.rows[key])

    @property
    def shape(self) -> tuple[int, int]:
        return (len(self.rows), self.source.shape[1])

    def tensor(self, upload: Upload) -> torch.Tensor:
        """These rows as a tensor of their own (for layout-shaped consumers)."""
        return self.source[upload(torch.from_numpy(self.rows))]


@runtime_checkable
class SupportsFinishWarmupMerge(Protocol):
    """Capability of a model whose embedding merge stages inputs for the
    forward (Qwen3-VL's deepstack embeddings), so a merge run without a
    forward (warm-up, `precompile`) ends
    with this hook."""

    def finish_warmup_merge(self, num_tokens: int) -> None:
        """Read what the merge staged as the forward would, then drop it."""
        ...


class EncoderEmbeds:
    """A step's multimodal embeddings in token order, as row handles.

    Slicing gives a token range; `gather` materializes it at a token bucket.
    Also serves as a cached multi-chunk video item (`ndim = 2`, `.shape`,
    `.modality`, `.tensor`) so chunked videos avoid `torch.cat` across chunks.
    """

    ndim = 2

    def __init__(self, parts: Sequence[EncoderRows]) -> None:
        self.parts = list(parts)
        self.bounds = np.cumsum([0] + [len(p) for p in self.parts])

    def __len__(self) -> int:
        return int(self.bounds[-1])

    @property
    def shape(self) -> tuple[int, int]:
        hidden = self.parts[0].source.shape[1] if self.parts else 0
        return (len(self), hidden)

    def tensor(self, upload: Upload) -> torch.Tensor:
        """Materialize all parts as one contiguous tensor (eager fallback)."""
        if not self.parts:
            return torch.empty((0, 0))
        if len(self.parts) == 1:
            return self.parts[0].tensor(upload)
        return torch.cat([part.tensor(upload) for part in self.parts], dim=0)

    def __getitem__(self, key: slice) -> EncoderEmbeds:
        start, stop, step = key.indices(len(self))
        assert step == 1
        parts = []
        bounds = zip(self.parts, self.bounds[:-1], self.bounds[1:], strict=True)
        for part, lo, hi in bounds:
            a, b = max(start, lo), min(stop, hi)
            if a < b:
                parts.append(part[a - lo : b - lo])
        return EncoderEmbeds(parts)

    def gather(self, num_rows: int, max_rows: int, upload: Upload) -> torch.Tensor:
        """The embeddings in `num_rows` rows: these first, then rows the merge
        does not read (it reads only the first `len(self)`).

        Rows of one batch output are one gather, which fuses into the merge: a
        program per (encoder budget, token bucket). Rows of several are
        gathered output by output into `max_rows` rows (the largest token
        bucket), each its own program per encoder budget, then sliced into the
        merge: a program per token bucket. No program depends on how many
        outputs a step reads.
        """
        spans: dict[int, tuple[torch.Tensor, list[tuple[int, np.ndarray]]]] = {}
        offset = 0
        for part in self.parts:
            spans.setdefault(id(part.source), (part.source, []))[1].append(
                (offset, part.rows)
            )
            offset += len(part)

        def index(
            at: list[tuple[int, np.ndarray]], size: int, fill: int
        ) -> torch.Tensor:
            table = np.full(size, fill, dtype=np.int64)
            for start, rows in at:
                table[start : start + len(rows)] = rows
            return upload(torch.from_numpy(table))

        if len(spans) == 1:
            ((source, at),) = spans.values()
            return source[index(at, num_rows, 0)]
        out: torch.Tensor | None = None
        for source, at in spans.values():
            picks = index(at, max_rows, -1)
            rows = source[picks.clamp(min=0)]
            out = (
                rows
                if out is None
                else torch.where((picks >= 0).unsqueeze(-1), rows, out)
            )
            synchronize_tensors([out], wait=False)
        assert out is not None
        return out[:num_rows]


def concat_embeds(embeds: list, upload: Upload) -> torch.Tensor | EncoderEmbeds:
    """A step's multimodal embeddings in order: row handles when every item is
    an `EncoderRows` or `EncoderEmbeds`, else one tensor."""
    if all(isinstance(e, (EncoderRows, EncoderEmbeds)) for e in embeds):
        parts: list[EncoderRows] = []
        for e in embeds:
            if isinstance(e, EncoderEmbeds):
                parts.extend(e.parts)
            else:
                parts.append(e)
        return EncoderEmbeds(parts)
    return torch.cat(
        [
            e.tensor(upload) if isinstance(e, (EncoderRows, EncoderEmbeds)) else e
            for e in embeds
        ]
    )


# Drafters verified to read only token ids and the target's hidden states,
# never encoder outputs.
_ROW_HANDLE_DRAFTERS = ("ngram", "eagle3")


def disabled_reason(runner: TPUModelRunner) -> str | None:
    """Why encoder outputs stay vLLM's per-item tensors, or None if they are
    row handles. Config and model decide it, so profiling reserves their HBM
    before the encoder's manager exists."""
    from vllm.distributed.ec_transfer import has_ec_transfer

    # Imports this module.
    from vllm_torchtpu.runner.mm_encoder_manager import row_handles_reason

    spec = runner.speculative_config
    if not runner._pp_is_first:
        return "a later pipeline stage embeds no tokens"
    if has_ec_transfer():
        return "an EC connector saves and loads encoder outputs as tensors"
    if spec is not None and spec.method not in _ROW_HANDLE_DRAFTERS:
        return f"the {spec.method} drafter is not verified with row handles"
    return runner._encoder_outside_budget_graphs() or row_handles_reason(
        runner.vllm_config, runner.model
    )


def hbm_reserve_bytes(runner: TPUModelRunner) -> int:
    """HBM row handles may take beyond vLLM's per-item outputs, which the KV
    cache must leave free; 0 without row handles. A cached item keeps an
    output of at most twice its rows (`MMEncoderManager.own_rows`): padding
    under the encoder cache size in output rows."""
    if disabled_reason(runner) is not None:
        return 0
    assert runner.mm_budget is not None
    model: Any = runner.model  # `row_handles_reason` checked encoder replay.
    row = model.get_encoder_cudagraph_config().out_hidden_size
    itemsize = cast(torch.dtype, runner.dtype).itemsize
    return runner.mm_budget.encoder_cache_size * row * itemsize


@torch.no_grad()
def precompile(runner: TPUModelRunner) -> None:
    """Compile the copies of `MMEncoderManager.own_rows` and the embedding
    merge of row handles (`EncoderEmbeds.gather`): with the gather of one
    encoder output fused in, at every encoder budget and token bucket; and for
    several outputs, each one's gather at every budget and the merge of their
    rows at every bucket.

    A separate program for a one-output gather would need a flush of its own,
    which holds the host until the encoder is done.
    """
    # Imports this module.
    from vllm_torchtpu.runner.mm_encoder_manager import MMEncoderManager

    manager = runner.encoder_cudagraph_manager
    if not isinstance(manager, MMEncoderManager) or not manager.row_handles:
        return
    hidden, dtype = manager.config.out_hidden_size, manager.dtype
    one = np.zeros(1, dtype=np.int64)
    finish = (
        runner.model.finish_warmup_merge
        # pyrefly: ignore[unsafe-overlap]
        if isinstance(runner.model, SupportsFinishWarmupMerge)
        else None
    )

    def merge(sources: list[torch.Tensor], num_tokens: int) -> None:
        # A serving chunk's fence discipline: release the previous merge's
        # host sources, fence this one's.
        runner._wait_input_staging_fence()
        is_mm = torch.zeros(num_tokens, dtype=torch.bool)
        is_mm[: len(sources)] = True
        ids = torch.zeros(num_tokens, dtype=torch.int32).to(runner.device)
        parts = [EncoderRows(source, one) for source in sources]
        _, embeds = runner._get_model_inputs(ids, ([EncoderEmbeds(parts)], is_mm))
        assert embeds is not None
        synchronize_tensors([embeds])
        runner._record_input_staging_fence()
        if finish is not None:
            finish(num_tokens)

    def outputs(rows: int, count: int) -> list[torch.Tensor]:
        # Shaped as the budget graph's output, which row handles index.
        return [
            torch.zeros(rows, hidden, dtype=dtype).to(runner.device)
            for _ in range(count)
        ]

    output_rows = sorted(set(manager.output_rows.values()))
    if not output_rows:
        return
    for rows in output_rows:  # `own_rows` copies items of larger outputs.
        for size in (n for n in output_rows if n < rows):
            manager.own_rows(EncoderRows(outputs(rows, 1)[0], np.arange(size)))
    # Two outputs fill two placeholders, which a 1-token bucket lacks.
    shared = [n for n in runner.num_tokens_paddings if n >= 2]
    for rows in output_rows:
        source = outputs(rows, 1)
        for num_tokens in runner.num_tokens_paddings:
            merge(source, num_tokens)
        if shared:
            merge(outputs(rows, 2), shared[0])
    for num_tokens in shared[1:]:
        merge(outputs(output_rows[0], 2), num_tokens)
