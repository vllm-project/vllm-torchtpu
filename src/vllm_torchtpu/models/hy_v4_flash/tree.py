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
"""Hy4-Flash DFly: verify a second draft path in a one-request step's spare
rows (`Settings.dfly_tree`).

At one request, a verify window of `q` tokens fills `q` rows of a token
bucket of at least `2 q`. The drafter also drafts a second path for the
request (`dfly_route.tree_branch`): its chain up to the depth where its
runner-up is likeliest to take over, then the runner-up's continuation. The
step verifies that path in rows `q` to `2 q` as a second request of the same
program, and keeps whichever path the target accepts further.

Both paths write their KV at the same positions, so the second gets its own
copy of the request's current page: page 0, the KV block pool's null block,
which the block manager never gives to a request. The second request's
block table maps the page there. After the forward the target's greedy
tokens (from the drafter's int8 head) score both paths. When the second
accepts more, its rows replace the first's: the hidden states, the input ids
(so the drafts the sampler verifies, the token memory and the Engram carry
follow), the IndexPool selections, and the page, copied back. Greedy
requests only: the choice reads the target's greedy tokens.

The page copies run inside the forward programs, which hold the caches
already (on a v6e-8, a program of its own pays about 15 us of host time per
cache array, 1.6 ms for Hy4-Flash's 108). The backbone's `tree_pages` `[8]` int32
holds four `(source, destination)` page pairs, `(0, 0)` copying nothing.
Pairs 0 and 1 serve the caches the drafter doesn't share: the copy back
that a won step leaves pending, then the step's copy to the scratch page.
Pairs 2 and 3 do the same for the MLA caches of the target layers the
drafter's layers share. The target's forward applies them before its first
layer and clears them (`copy_tree_pages`). The drafter's forward runs right
after a won step and reads the shared caches, so it applies pair 2 first
and clears it: its padding rows then write the null block (`_null_rows`),
and a later copy back would carry those writes into the request's page.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable
from typing import Any

import numpy as np
import torch
from vllm.forward_context import get_forward_context

from vllm_torchtpu.compilation.decorators import tpu_compile
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.models.hy_v4_flash import settings
from vllm_torchtpu.models.hy_v4_flash.kernels.engram_hash import EngramStaging
from vllm_torchtpu.models.hy_v4_flash.ops.page_copy import copy_pages_op
from vllm_torchtpu.runner.tpu_runner_async_output import extract_draft_token_ids

logger = init_logger(__name__)

# The KV block pool's null block: no request holds it.
SCRATCH_PAGE = 0


def check_compaction(bucket: int) -> None:
    """Refuse the SparseCores' DSA KV compaction in the programs of the
    second-path step's `bucket`: with the second request's verify window it
    broke the outputs (sonnet slices at 16k degenerated from the first
    tokens), where the same programs without the second path stay exact."""
    served = settings.active()
    if served.dsa_sc_compact and bucket >= served.dsa_sc_compact_min_tokens:
        raise NotImplementedError(
            f"Hy4-Flash: dfly_tree verifies second paths in {bucket}-token "
            f"programs, which must not compact DSA windows: "
            f"dsa_sc_compact_min_tokens must be above {bucket}"
        )


def copy_tree_pages(plan: torch.Tensor, caches: list[torch.Tensor]) -> None:
    """In a forward: the `(source, destination)` page pairs of `plan` (a
    slice of `tree_pages`) on every one of `caches`, in place, in order."""
    if not caches:
        return
    src = plan[0::2].contiguous()
    dst = plan[1::2].contiguous()
    for cache, new in zip(caches, copy_pages_op(src, dst, caches)):
        cache.copy_(new)


def stage_second_request(
    staging: np.ndarray, layout: EngramStaging, num_tokens: int, q: int
) -> None:
    """Stage the Engram inputs of rows `[q, 2 q)` as a second request that
    repeats the first's (`engram_sources`, `VerifyWindows.stage`): its
    tokens' sources shifted to its rows and lookback, the first's lookback
    and carry fields."""
    orders, reqs = layout.orders, layout.max_reqs
    tokens = staging[: layout.lookback].reshape(orders + 1, layout.max_tokens)
    first = tokens[:orders, :q]
    tokens[:orders, q : 2 * q] = np.where(first < num_tokens, first + q, first + orders)
    tokens[orders, q : 2 * q] = 1
    lookbacks = staging[layout.lookback : layout.requests].reshape(reqs, orders)
    lookbacks[1] = lookbacks[0]
    requests = staging[layout.requests : layout.num_reqs].reshape(2, reqs)
    requests[:, 1] = q
    staging[layout.num_reqs] = 2
    fields = staging[layout.carry :].reshape(-1, reqs)
    fields[:, 1] = fields[:, 0]


def add_second_request(
    input_ids: torch.Tensor,
    positions: torch.Tensor,
    qsl: torch.Tensor,
    seq_lens: torch.Tensor,
    tables: torch.Tensor,
    distribution: torch.Tensor,
    path: torch.Tensor,
    depth: torch.Tensor,
    mask: torch.Tensor | None,
    plan: torch.Tensor,
    *,
    q: int,
    width: int,
    block_size: int,
) -> tuple[torch.Tensor, ...]:
    """Rows `[q, 2 q)` as a second request: the first's bonus, then `path`
    `[1, >= q - 1]`, at the first's positions, unpadded in `mask`; and in
    `plan` the copy of the first's page that holds the window to
    `SCRATCH_PAGE`, which the second's block table maps it to (all in
    place). Returns the step's attention metadata with that request,
    `(query_start_loc, seq_lens, block_tables, request_distribution)`, and
    `[1]` that page. Where the branch's `depth` `[1]` is 0 (no branch),
    the step keeps one request: rows `[q, 2 q)` stay padding and nothing
    is copied."""
    active = depth[0] > 0
    ids = torch.cat([input_ids[:1], path[0, : q - 1].to(input_ids.dtype)])
    input_ids[q : 2 * q].copy_(ids)
    positions[q : 2 * q].copy_(positions[:q])
    if mask is not None:
        mask[q : 2 * q].copy_(torch.logical_not(active).expand(q))
    index = torch.arange(qsl.shape[0], device=qsl.device)
    qsl = torch.where((index >= 2) & active, 2 * q, qsl)
    index = torch.arange(seq_lens.shape[0], device=seq_lens.device)
    seq_lens = torch.where((index == 1) & active, seq_lens[0], seq_lens)
    page = (positions[:1] // block_size).to(torch.int64)
    row = tables[:width]
    main = row.gather(0, page)
    columns = torch.arange(width, device=tables.device)
    shadow = torch.where(columns == page, SCRATCH_PAGE, row)
    tables = torch.cat([row, shadow, tables[2 * width :]])
    source = torch.where(active, main, SCRATCH_PAGE).to(plan.dtype)
    for pair in (1, 3):
        plan[2 * pair : 2 * pair + 1].copy_(source)
        plan[2 * pair + 1 : 2 * pair + 2].fill_(SCRATCH_PAGE)
    # Both windows are static verify windows (`[decode, verify, mixed]` ends).
    step = torch.tensor([0, 1, 1], dtype=distribution.dtype, device=qsl.device)
    step = step * active.to(step.dtype)
    return qsl, seq_lens, tables, distribution + step, main.to(torch.int32)


def keep_the_winner(
    hidden: torch.Tensor,
    input_ids: torch.Tensor,
    mask: torch.Tensor | None,
    main: torch.Tensor,
    snapshots: list[torch.Tensor],
    greedy: torch.Tensor,
    plan: torch.Tensor,
    *,
    q: int,
    skipped: int,
) -> torch.Tensor:
    """Score both windows' drafts against the target's `greedy` tokens `[2
    q]`; where the second accepts more, its rows replace the first's in
    `input_ids` and `snapshots` (in place) and in the returned hidden
    states, and `plan` holds the copy of `SCRATCH_PAGE` back to page `main`
    (else no copy). Rows `[q, 2 q)` go back to padding in `mask`."""
    greedy = greedy.view(2, q)
    drafted = input_ids[: 2 * q].view(2, q)[:, 1:].to(greedy.dtype)
    right = (drafted == greedy[:, :-1]) & (drafted != skipped)
    accepted = torch.cumprod(right.to(torch.int32), dim=1).sum(dim=1)
    win = accepted[1] > accepted[0]
    hidden = torch.cat([torch.where(win, hidden[q : 2 * q], hidden[:q]), hidden[q:]])
    input_ids[:q].copy_(torch.where(win, input_ids[q : 2 * q], input_ids[:q]))
    for snapshot in snapshots:
        snapshot[:q].copy_(torch.where(win, snapshot[q : 2 * q], snapshot[:q]))
    if mask is not None:
        mask[q : 2 * q].fill_(True)
    back = torch.where(win, main, SCRATCH_PAGE).to(plan.dtype)
    plan.fill_(SCRATCH_PAGE)
    for pair in (0, 2):
        plan[2 * pair + 1 : 2 * pair + 2].copy_(back)
    return hidden


def _signature(*tensors: torch.Tensor) -> tuple:
    return tuple((tuple(t.shape), t.dtype) for t in tensors)


class TreeStep:
    """Runs the steps whose one request's second path fits (`path`)."""

    def __init__(
        self,
        runner: Any,
        proposer: Any,
        backbone: Any,
        windows: Any = None,
        layout: EngramStaging | None = None,
    ) -> None:
        """`windows` (`hooks.VerifyWindows`, with the Engram staging's
        `layout`) carries the Engram lookbacks; the step runs its carries
        inside its own two programs, which cost less host time on a v6e-8
        than separate ones."""
        self.q = proposer.speculative_config.num_speculative_tokens + 1
        self.block_size = runner.cache_config.block_size
        self.width = runner.max_num_blocks_per_req
        self._proposer = proposer
        self._skipped = proposer.mask_token_id
        self._windows = windows
        self._layout = layout
        draft = proposer.draft_model
        q, width, block_size = self.q, self.width, self.block_size
        skipped, skipped_id = self._skipped, proposer.skipped_draft_token_id
        assert backbone.tree_pages is not None, "needs Settings.dfly_tree"
        self._plan = backbone.tree_pages
        carry = None if windows is None else windows.op
        lookbacks = (0, 0) if layout is None else (layout.lookback, layout.requests)

        def prepare(
            input_ids, positions, qsl, seq_lens, tables, rd, path, depth, mask,
            plan, staged, carried, rejected,
        ):  # fmt: skip
            if carry is not None:
                lookback, _ = carry(
                    staged, carried, rejected, input_ids.to(torch.int32)
                )
                staged[lookbacks[0] : lookbacks[1]].copy_(lookback)
            return add_second_request(
                input_ids, positions, qsl, seq_lens, tables, rd, path, depth,
                mask, plan, q=q, width=width, block_size=block_size,
            )  # fmt: skip

        def finish(
            hidden, input_ids, mask, main, snapshots: list[torch.Tensor], plan,
            logits_indices, target_indices, staged, carried, rejected,
        ):  # fmt: skip
            greedy = draft.top_tokens(hidden[: 2 * q])
            hidden = keep_the_winner(
                hidden, input_ids, mask, main, snapshots, greedy, plan,
                q=q, skipped=skipped,
            )  # fmt: skip
            drafts = extract_draft_token_ids(
                input_ids, logits_indices, target_indices, skipped_id
            )
            if carry is not None:
                # The windows the next step carries, from the winner's ids.
                _, carried = carry(staged, carried, rejected, input_ids.to(torch.int32))
            return hidden, drafts, carried

        # The input shapes `precompile` compiled for, checked at the first step.
        self._signature: tuple | None = None
        self._checked = False
        self._prepare = tpu_compile(prepare)
        self._finish = tpu_compile(finish)

    @torch.no_grad()
    def precompile(self, runner: Any) -> None:
        """Compile the step's programs before serving (on a v6e, a compile
        mid-serving allocated HBM scratch next to a full KV cache, observed):
        `prepare` and `finish` on zeros shaped like a step's and a plan of
        their own."""
        q, device = self.q, runner.device
        tokens = min(p for p in runner.num_tokens_paddings if p >= 2 * q)
        reqs = runner.num_reqs_max_model_len
        int32 = torch.int32
        input_ids = torch.zeros(tokens, dtype=runner.input_ids_cpu.dtype, device=device)
        positions = torch.zeros(tokens, dtype=runner.positions_cpu.dtype, device=device)
        state = getattr(runner, "_token_padding_state", None)
        mask = None if state is None else state.local_padding_mask.clone()
        plan = torch.zeros_like(self._plan)
        snapshots = [s.clone() for s in self._proposer._snapshots]
        if self._windows is None:
            staged = carried = rejected = torch.zeros(1, dtype=int32, device=device)
        else:
            assert self._layout is not None
            staged = torch.zeros(self._layout.size, dtype=int32, device=device)
            carried, rejected = self._windows.carry_inputs(runner, self._layout, device)
        *_, main = self._prepare(
            input_ids,
            positions,
            torch.zeros(reqs + 1, dtype=int32, device=device),
            torch.zeros(reqs, dtype=int32, device=device),
            torch.zeros(reqs * self.width, dtype=int32, device=device),
            torch.zeros(3, dtype=int32, device=device),
            torch.zeros((1, q - 1), dtype=torch.int64, device=device),
            torch.zeros(1, dtype=int32, device=device),
            mask,
            plan,
            staged,
            carried,
            rejected,
        )
        hidden = torch.zeros(
            (tokens, runner.model_config.get_hidden_size()),
            dtype=runner.model_config.dtype,
            device=device,
        )
        # A one-request step's logits rows: its window's, padded.
        rows = min(p for p in runner._verify_logits_paddings() if p >= q)
        indices = torch.zeros(rows, dtype=int32, device=device)
        self._finish(
            hidden, input_ids, mask, main, snapshots, plan,
            indices, indices, staged, carried, rejected,
        )  # fmt: skip
        self._signature = _signature(input_ids, positions, hidden, indices)
        logger.info("Hy4-Flash DFly tree steps compiled for %d-token buckets", tokens)

    def path(self, runner: Any, num_tokens: int) -> Any:
        """The request's second path (`DFlyProposer.tree_path`) when this
        step is one greedy request's verify window of `q` tokens in a bucket
        of at least `2 q`, under async scheduling, whose window stays in one
        KV page; else None."""
        batch = runner.input_batch
        spec = getattr(runner, "_step_spec_decode_metadata", None)
        q = self.q
        if (
            spec is None
            or not runner.scheduler_config.async_scheduling
            or runner.chunk_start_index != 0
            or batch.num_reqs != 1
            or num_tokens < 2 * q
            or int(runner.query_start_loc_np[1]) != q
            or list(spec.draft_lengths_cpu) != [q - 1]
            or runner._request_distribution_cpu.tolist() != [0, 1, 1]
            or not batch.all_greedy
        ):
            return None
        # The host's position assumes every draft of the last step accepted.
        last = int(runner.positions_np[0]) + q - 1
        if (last - 2 * q + 2) // self.block_size != last // self.block_size:
            return None
        return self._proposer.tree_path(batch.req_ids[0])

    def run(
        self,
        runner: Any,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        path: tuple[torch.Tensor, torch.Tensor],
        forward: Callable[[], tuple[torch.Tensor, Any]],
        staged: torch.Tensor | None,
    ) -> tuple[torch.Tensor, Any]:
        """The step's forward with the second path in rows `[q, 2 q)`, as
        `(hidden_states, aux_hidden_states)` with the winner's in rows
        `[0, q)`. `forward` runs the model; `staged` is the Engram staging
        (`engram_inputs`), whose lookbacks the step carries."""
        context = get_forward_context()
        saved = context.attn_metadata
        assert isinstance(saved, dict), "per-layer attention metadata"
        md = next(iter(saved.values()))
        assert md.block_tables.numel() == md.seq_lens.numel() * self.width
        spec = runner._step_spec_decode_metadata
        if not self._checked:
            self._checked = True
            hidden = torch.empty(
                (input_ids.shape[0], runner.model_config.get_hidden_size()),
                dtype=runner.model_config.dtype,
            )
            got = _signature(input_ids, positions, hidden, spec.final_logits_indices)
            if self._signature != got:
                logger.warning(
                    "Hy4-Flash DFly tree step inputs differ from the precompiled "
                    "ones (%s, not %s): the step compiles now",
                    got,
                    self._signature,
                )
        if self._windows is None:
            staged = carried = rejected = self._plan[:1]
        else:
            assert self._layout is not None and staged is not None
            carried, rejected = self._windows.start_step(
                runner, self._layout, input_ids.device
            )
        state = getattr(runner, "_token_padding_state", None)
        mask = None if state is None else state.local_padding_mask
        qsl, seq_lens, tables, distribution, main = self._prepare(
            input_ids,
            positions,
            md.query_start_loc,
            md.seq_lens,
            md.block_tables,
            md.request_distribution,
            path[1],
            path[0],
            mask,
            self._plan,
            staged,
            carried,
            rejected,
        )
        replaced: dict[int, Any] = {}
        for value in saved.values():
            if id(value) not in replaced:
                replaced[id(value)] = dataclasses.replace(
                    value,
                    query_start_loc=qsl,
                    seq_lens=seq_lens,
                    block_tables=tables,
                    request_distribution=distribution,
                )
        context.attn_metadata = {k: replaced[id(v)] for k, v in saved.items()}
        try:
            hidden, aux = forward()
        finally:
            context.attn_metadata = saved
        hidden, spec.draft_token_ids, carried = self._finish(
            hidden,
            input_ids,
            mask,
            main,
            list(self._proposer._snapshots),
            self._plan,
            spec.final_logits_indices,
            spec.target_logits_indices,
            staged,
            carried,
            rejected,
        )
        if self._windows is not None:
            self._windows.keep(carried)
        return hidden, aux
