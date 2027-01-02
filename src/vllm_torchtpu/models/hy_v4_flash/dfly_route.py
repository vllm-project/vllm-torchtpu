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
"""Which of the DFly drafter's drafts a step verifies.

`route` marks the drafts unlikely to survive as skipped: the target's MoE
routes them nowhere and the sampler verifies no draft from the first skipped
one on. A draft's survival is its estimated chance of acceptance with every
earlier draft's: the product of the acceptance rates of the drafter's first
drafts, each read from a calibration table by the draft's position and the
bucket of its softmax probability.

The table is learned online from the verify outcomes (`calibrate`), as a
test-time state update with no gradient. Every request owns a row of the
route state (`initial_route_state`) that holds its last step's drafts and
their buckets; the next step scores them against its committed tokens (its
accepted drafts and bonus). A draft counts only while every earlier one was
right and the committed tokens reach it, so each rate estimates acceptance
given the drafts before.

`tree_branch` picks the second path a one-request step can verify next to
the routed drafts (`tree.py`).

The last row of the route state is a scratch row for padding rows.

With `Settings.dfly_memory`, `dfly_memory.py` routes instead: it weighs these
drafts against a token memory's, with its own route state and `calibrate`.
"""

from __future__ import annotations

import torch

from vllm_torchtpu.kernels import moe_dense_expert_w8

# Weight of the past in the calibration's running sums, per step with
# outcomes.
DECAY = 0.995
# Probability buckets of the drafter's calibration, and the trials of each
# bucket's prior (at its midpoint: an unseen bucket trusts the drafter).
NUM_BUCKETS = 16
BUCKET_PRIOR_TRIALS = 4.0
# The adaptive skip threshold's cost model, measured for Hy4-Flash FP8 on a
# v6e-8 (TP8 + EP): a step of B requests takes about STEP_US + B *
# STEP_REQUEST_US, and each draft it verifies about VERIFY_TOKEN_US more
# (what skipping saved per skipped draft, at 1 and 8 requests alike). That
# cost is the MoE kernel's: up to `moe_dense_expert_w8.GATHER_ROWS` tokens
# it runs every token through each routed expert, so a draft's routes add
# work. Above, it gathers each expert's tokens into tiles of 128 rows, which
# a few more routes rarely change, and a skipped draft's row still runs the
# rest of the layer: verifying a draft costs about nothing more, so a step
# with more verify rows keeps every draft (at 64 to 128 requests of 1 + 7
# rows, 3 to 5 % more tokens a step at the same step time).
STEP_US = 5800.0
STEP_REQUEST_US = 800.0
VERIFY_TOKEN_US = 50.0


class SlotTable:
    """Host map of request ids to rows of the route state, reused as
    requests finish."""

    def __init__(self, num_slots: int) -> None:
        self.num_slots = num_slots
        self._slot: dict[str, int] = {}
        self._free = list(range(num_slots - 1, -1, -1))

    def rows(self, live: object, req_ids: list[str]) -> tuple[list[int], list[int]]:
        """Each of `req_ids`' rows, and the rows newly given out. Rows of
        requests not in `live` (a container of request ids) are freed
        first."""
        # `live` is any container of request ids.
        # pyrefly: ignore[not-iterable]
        for req_id in [r for r in self._slot if r not in live]:
            self._free.append(self._slot.pop(req_id))
        out, new = [], []
        for req_id in req_ids:
            slot = self._slot.get(req_id)
            if slot is None:
                slot = self._free.pop()
                self._slot[req_id] = slot
                new.append(slot)
            out.append(slot)
        return out, new


def initial_calibration(drafts: int, device: torch.device) -> torch.Tensor:
    """`[drafts, NUM_BUCKETS, 2]` f32 (accepted, trials) running sums at
    each bucket's midpoint."""
    mid = torch.arange(NUM_BUCKETS, dtype=torch.float32, device=device)
    mid = (mid + 0.5) / NUM_BUCKETS
    trials = torch.full_like(mid, BUCKET_PRIOR_TRIALS)
    prior = torch.stack([mid * BUCKET_PRIOR_TRIALS, trials], dim=1)
    return prior.expand(drafts, NUM_BUCKETS, 2).clone()


def initial_route_state(slots: int, drafts: int, device: torch.device):
    """`[slots, 2 * drafts]` int32: each slot's drafts of the last step, then
    their buckets (-1: none), by position, for `calibrate` to score."""
    return torch.full((slots, 2 * drafts), -1, dtype=torch.int32, device=device)


def calibrated(calibration: torch.Tensor, probs: torch.Tensor) -> torch.Tensor:
    """`[rows, D]`: the acceptance rate `calibration` holds for each of
    `probs`' (`[rows, D]`) drafts, by its position and probability bucket."""
    d = probs.shape[1]
    table = calibration[:d, :, 0] / calibration[:d, :, 1]  # [D, B]
    return table.gather(1, bucket_of(probs).to(torch.int64).T).T


def bucket_of(probs: torch.Tensor) -> torch.Tensor:
    """`[rows, D]` int32: the calibration bucket of each of `probs`."""
    return torch.clamp((probs * NUM_BUCKETS).to(torch.int32), 0, NUM_BUCKETS - 1)


def calibrate(
    calibration: torch.Tensor,
    route_state: torch.Tensor,
    row_slots: torch.Tensor,
    truth: torch.Tensor,
    known: torch.Tensor,
    verified: torch.Tensor,
) -> torch.Tensor:
    """`calibration` after scoring each `verified` row's last drafts
    (`route_state[slot]`) against its committed tokens (`truth` `[rows, >=
    K]`, the first `known` of them real): each draft scored adds a trial to
    its position and bucket."""
    state = route_state[row_slots]
    k = state.shape[1] // 2
    drafts, buckets = state.split(k, dim=1)
    truth = truth[:, :k]
    j = torch.arange(k, device=state.device).unsqueeze(0)
    reach = j < known.unsqueeze(1)
    proposed = buckets >= 0
    right = (drafts == truth) & reach & proposed
    md = torch.cumprod(right.to(torch.int32), dim=1).sum(dim=1, keepdim=True)
    seen = verified.unsqueeze(1) & proposed & reach & (j <= md)
    ok = seen & (j < md)
    sums = torch.stack([ok, seen], dim=-1).to(torch.float32).reshape(-1, 2)
    index = (j * NUM_BUCKETS + torch.clamp(buckets, min=0).to(torch.int64)).reshape(-1)
    flat = calibration[:k].reshape(-1, 2)
    flat_prior = initial_calibration(k, calibration.device).reshape(-1, 2)
    flat = accumulate(flat, index, sums, flat_prior)
    return torch.cat([flat.view(k, NUM_BUCKETS, 2), calibration[k:]])


def accumulate(
    sums: torch.Tensor, index: torch.Tensor, added: torch.Tensor, prior: torch.Tensor
) -> torch.Tensor:
    """`[n, 2]` running sums with `added` (`[m, 2]`) at `index` (`[m]`);
    each entry that gains trials first decays towards `prior`."""
    new = torch.zeros_like(sums).index_add(0, index, added)
    gained = new[:, 1:] > 0
    decayed = DECAY * sums + (1 - DECAY) * prior
    return torch.where(gained, decayed + new, sums)


def route(
    drafts: torch.Tensor,
    probs: torch.Tensor,
    calibration: torch.Tensor,
    live: torch.Tensor,
    *,
    skip_below: torch.Tensor,
    skipped_token: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """`(drafts [rows, K], route state [rows, 2 * K])`.

    `drafts` `[rows, K]` holds the drafter's drafts and `probs` `[rows, K]`
    their probabilities. The drafts whose survival is below `skip_below`
    become `skipped_token`. The state holds the drafts and their buckets, as
    `initial_route_state` lays them out, for the next step's `calibrate`.

    `skip_below` 0 adapts the threshold to the step (`live` `[rows]` marks
    its requests): a draft pays when its survival, in tokens, beats what its
    verify time would yield at the step's expected rate, `VERIFY_TOKEN_US *
    tokens / step time`, where `tokens` is the expected accepted drafts and
    bonus tokens of all its requests. At one request writing prose that is
    about 0.015, at 8 requests drafting code about 0.25. A step whose verify
    windows have more rows than the MoE kernel runs densely keeps every
    draft (`GATHER_ROWS`)."""
    k = drafts.shape[1]
    rate = calibrated(calibration, probs.float())
    buckets = bucket_of(probs.float())
    survival = torch.cumprod(rate, dim=1)
    live = live.to(torch.float32)
    tokens_per_step = (live * (1 + survival.sum(dim=1))).sum()
    step_us = STEP_US + STEP_REQUEST_US * live.sum()
    gathered = live.sum() * (1 + k) > moe_dense_expert_w8.GATHER_ROWS
    verify_us = torch.where(gathered, 0.0, VERIFY_TOKEN_US)
    adaptive = verify_us * tokens_per_step / step_us
    keep = survival >= torch.where(skip_below > 0, skip_below, adaptive)
    out = torch.where(keep, drafts, skipped_token)
    state = [drafts.to(torch.int32), buckets.to(torch.int32)]
    return out, torch.cat(state, dim=1)


def tree_branch(
    drafts: torch.Tensor,
    probs: torch.Tensor,
    branch: torch.Tensor,
    branch_probs: torch.Tensor,
    best: torch.Tensor,
    *,
    cut: torch.Tensor,
    skipped_token: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """`(depth [rows] int32, path [rows, K])`: the second path a step can
    verify next to the routed `drafts` `[rows, K]`.

    `probs` `[rows, D]` are the drafter's chain probabilities (the first
    `D <= K` drafts are the drafter's own), and `branch`, `branch_probs`
    `[rows, D]` its branch at depth `best + 1` (`draft_best_branch`), the
    depth most likely to take over from the chain by the drafter's own
    estimate `prod_{i < j} p_i * q_j`. The path holds the chain's first
    `j - 1` drafts, then the branch's drafts while their survival (that
    estimate times the branch's later probabilities) stays at `cut` or
    above, then `skipped_token`. Depth 0, and a path of skipped tokens only,
    where the estimate is below `cut` or the routed chain doesn't verify
    that depth."""
    rows, k = drafts.shape
    d = probs.shape[1]
    # The routed drafts at the drafter's own positions.
    chain = drafts if d == k else drafts[:, :d]
    j = torch.arange(d, device=drafts.device).unsqueeze(0)
    verified = torch.cumprod((chain != skipped_token).to(torch.int32), 1)
    reach = torch.cumprod(
        torch.nn.functional.pad(probs.float()[:, :-1], (1, 0), value=1.0), dim=1
    )
    best = best.view(rows, 1).to(torch.int64)
    later = branch_probs.float()
    score = reach.gather(1, best) * later.gather(1, best)
    score = torch.where(verified.gather(1, best) > 0, score, 0.0)
    survival = score * torch.cumprod(torch.where(j > best, later, 1.0), dim=1)
    keep = (j >= best) & (survival >= cut)
    path = torch.where(j < best, chain, torch.where(keep, branch, -1))
    path = torch.where(path < 0, skipped_token, path).to(drafts.dtype)
    if d < k:
        path = torch.nn.functional.pad(path, (0, k - d), value=skipped_token)
    depth = torch.where(score.squeeze(1) >= cut, best.squeeze(1) + 1, 0)
    # No branch: only skipped tokens, which the target's MoE leaves out.
    path = torch.where(depth.unsqueeze(1) > 0, path, skipped_token)
    return depth.to(torch.int32), path
