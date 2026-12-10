# SPDX-License-Identifier: Apache-2.0
"""q38 W0: the operand guard before low-live served steps of the 32-slot
program (``VLLM_TPU_W0_OPERAND_GUARD``, runner/w0_step.py ``W0._served``).

Before a served step of at most the knob's live requests, each rank reads back
in one device-to-host copy the forward-context tensors the device fill reads:
every QSA owner's block table and seq lens (``OwnerTables.names``), the step's
``context_lens`` and ``valid_tokens``. It then

- checks each owner's block-table entries a live request uses (its first
  ``num_blocks_per_row`` entries, at most the device row's width) against the
  host rows they were uploaded from (``input_batch.block_table`` of the
  owner's KV cache group), and
- takes a digest of the device values the step reads (live count, live
  contexts, the valid-token count, the owners' used entries).

The ranks gather (bad entries, digest) over the TP CPU group. A rank whose
device rows differ from its host rows, or digests that differ between ranks,
leave the step to stock on every rank: rank 0 logs one ``q38 W0 OPERAND GUARD``
line naming the fields and ranks, and its report reads ``declined`` so the
engine core counts the step and keeps W0 on. The read synchronises with the
device, so the guard runs only on steps the knob names; its host time is kept
and logged every ``LOG_EVERY`` guarded steps.
"""

from __future__ import annotations

import collections
import hashlib
import json
import time
from typing import Any

import numpy as np
import torch

from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.runner import w0_check

logger = init_logger(__name__)

LOG_EVERY = 256
TIMES_KEPT = 4096
MISMATCHES_SHOWN = 4


class Guard:
    """The guard's state on one rank: the owners' KV cache groups (found at the
    first guarded step), the counts and the last ``TIMES_KEPT`` host times."""

    def __init__(self) -> None:
        self.groups: dict[str, int] | None = None
        self.steps = 0
        self.declined = 0
        self.us: collections.deque = collections.deque(maxlen=TIMES_KEPT)
        self.last: dict | None = None


def owner_groups(runner: Any, names) -> dict[str, int]:
    """{owner metadata name: its KV cache group index}."""
    want = set(names)
    out = {}
    for g, grp in enumerate(runner.kv_cache_config.kv_cache_groups):
        for n in grp.layer_names:
            if n in want:
                out[n] = g
    return out


def read_device(md: dict, names, kw: dict) -> dict[str, np.ndarray]:
    """The tensors the fill reads, in one device-to-host copy: each owner's
    block table as [its seq lens rows, width], each owner's seq lens, the
    step's context lens and valid tokens."""
    parts = []
    for n in names:
        parts += [("table:" + n, md[n].block_tables), ("seq:" + n, md[n].seq_lens)]
    parts += [("ctx", kw["context_lens"]), ("valid", kw["valid_tokens"])]
    flat = torch.cat([t.reshape(-1).to(torch.int32) for _, t in parts]).cpu().numpy()
    out, at = {}, 0
    for key, t in parts:
        n = int(t.numel())
        out[key] = flat[at : at + n]
        at += n
    for n in names:
        rows = int(out["seq:" + n].shape[0])
        out["table:" + n] = (
            out["table:" + n].reshape(rows, -1)
            if rows
            else out["table:" + n].reshape(0, 0)
        )
    return out


def check_rank(runner: Any, dev: dict, groups: dict, live: int) -> tuple[list, str]:
    """(this rank's mismatches between device and host block-table entries,
    the digest of the device values the step reads)."""
    h = hashlib.blake2b(digest_size=8)
    h.update(np.asarray([live], np.int32).tobytes())
    h.update(np.ascontiguousarray(dev["ctx"][:live]).tobytes())
    h.update(np.asarray([int(dev["valid"].sum())], np.int64).tobytes())
    bad = []
    for n, g in sorted(groups.items()):
        table = dev["table:" + n]
        host_bt = runner.input_batch.block_table[g]
        host = host_bt.get_numpy_array()
        width = int(table.shape[1]) if table.ndim == 2 else 0
        used = np.minimum(np.asarray(host_bt.num_blocks_per_row[:live]), width)
        cols = np.arange(width)[None, :]
        mask = cols < used[:, None]
        d = table[:live, :width]
        hrows = host[:live, :width]
        h.update(np.where(mask, d, -1).astype(np.int32).tobytes())
        diff = mask & (d != hrows)
        if diff.any():
            i, j = (int(x) for x in np.argwhere(diff)[0])
            bad.append(
                f"{n} (group {g}): {int(diff.sum())} entries, first request {i} "
                f"entry {j} device {int(d[i, j])} host {int(hrows[i, j])}"
            )
    return bad, h.hexdigest()


def run(w0: Any, d: Any, kw: dict) -> str | None:
    """The guard on one served step: None to serve it, else the line why
    every rank leaves it to stock (the same on every rank)."""
    from vllm.forward_context import get_forward_context

    g = w0.guard
    t0 = time.perf_counter_ns()
    runner = w0._runner
    names = w0.owners.names
    if g.groups is None:
        g.groups = owner_groups(runner, names)
        if len(g.groups) != len(names) and w0_check_rank0(w0):
            logger.warning(
                "q38 W0 OPERAND GUARD: no KV cache group for owners %s; their "
                "block tables enter the digest only",
                sorted(set(names) - set(g.groups)),
            )
    live = int(d.num_reqs)
    dev = read_device(get_forward_context().attn_metadata, names, kw)
    bad, digest = check_rank(runner, dev, g.groups, live)
    mine = json.dumps({"bad": bad[:MISMATCHES_SHOWN], "digest": digest})
    tp = w0.tp
    got = (
        [mine]
        if tp is None or int(tp.world_size) == 1
        else w0_check.gather_strings(mine, group=tp.cpu_group, world=int(tp.world_size))
    )
    per_rank = [json.loads(x) for x in got]
    digests = {r: p["digest"] for r, p in enumerate(per_rank)}
    worse = {r: p["bad"] for r, p in enumerate(per_rank) if p["bad"]}
    us = (time.perf_counter_ns() - t0) / 1e3
    g.steps += 1
    g.us.append(us)
    g.last = {
        "digest": digest,
        "digests_agree": len(set(digests.values())) == 1,
        "bad_ranks": sorted(worse),
        "us": round(us, 1),
    }
    why = None
    if worse or len(set(digests.values())) > 1:
        g.declined += 1
        flag = None if d.flag is None else list(d.flag)
        why = (
            f"serve step {flag}, live {live}: "
            + (
                "device block-table entries unlike the host rows on ranks "
                + "; ".join(
                    f"rank {r}: {', '.join(b)}" for r, b in sorted(worse.items())
                )
                if worse
                else "device rows equal the host rows on every rank"
            )
            + "; digests by rank "
            + (
                "agree"
                if len(set(digests.values())) == 1
                else str(
                    {
                        v: [r for r in digests if digests[r] == v]
                        for v in set(digests.values())
                    }
                )
            )
        )
        if w0_check_rank0(w0):
            logger.warning(
                "q38 W0 OPERAND GUARD declined (%s program): %s; every rank leaves "
                "the step to stock (W0 stays on)",
                w0.label or "one",
                why,
            )
    if g.steps % LOG_EVERY == 0 and w0_check_rank0(w0):
        logger.info(
            "q38 W0 OPERAND GUARD (%s program): %d steps guarded, %d declined; host "
            "us p50 / p99 / max %s",
            w0.label or "one",
            g.steps,
            g.declined,
            w0_check.percentiles(list(g.us)),
        )
    return why


def w0_check_rank0(w0: Any) -> bool:
    return w0.tp is None or int(w0.tp.rank_in_group) == 0
