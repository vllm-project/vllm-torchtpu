# SPDX-License-Identifier: Apache-2.0
"""q38 W0 (``VLLM_TPU_W0``, default off): the serving conversion of the
whole-step program, common parts (design-wholestep-2 sections 4, 7, 8; Ruling
123 L563 item 1).

On an eligible step (the guard below) the target forward is one step model,
compiled once at 256 rows:

1. the stock front: embedding, layer 0 and layer 1's PLE, exactly as the
   stock forward runs them (layer 0 hands whole streams to layer 1 because
   the HC decode fold never defers into a PLE layer);
2. the table fill (runner/w0_tables.py): the GDN step tables on the device
   from the step's metadata (Compare's ``gdn_fill`` rule), and the operands
   the program's host builder fills, packed into one upload a step and
   sliced here; or, for a program that fills its QSA tables on the device,
   that fill's inputs from the forward context (the QSA owners' block
   tables, each slot's context) with its rotary rows and scales bound once,
   and no host operand;
3. the program, layers 1-47 and the final mixer: one torch op over the EP
   mesh whose JAX entry is Compare's (runner/w0_interface.py), its operands
   bound by role (runner/w0_operands.py). It writes the pool in place
   through its plain operand ref (the engine's one pool tensor bound to
   every pool operand), and returns the streams, the mixed rows and layer
   47's selection sink as its own outputs (Compare's ``owned_rows``);
4. the sink's first ``rows`` rows copied into the sink buffer passed in by
   the donating row update stock layer 47 uses (``update_rows_``).

The stock tail (logits, verify, drafts) reads the returned mixed rows and
streams, and draft step 0 reads the engine's sink. Exactly one executable
holds the program: shadow steps run the same step model with a private sink
buffer.

A program from the token ids (``Binding.start_layer`` 0, the program file's
``start_layer``) holds the embedding, layer 0 and layer 1's PLE itself: the
step model runs no stock front and passes the step's input ids
(``emb_tokens``) and layer 1's PLE n-gram row ids (``ple_ids``, the PLE's
own hash before any DP gather) with the PLE step tables (``ple_read``,
``ple_ckpt``) and GDN tables over 36 layers, layer 0 first; the embedding
share, the PLE table and its scale are read in place. The entry streams
then exist only inside the program: its ex.fin entry lane
(``Program.fin_entry``) flags each row whose layer-1 entry streams are
non-finite, and the step model returns those flags in the entry streams'
place, a row non-finite where flagged, for every reader of the entry
(Flash Ruling 210 L968's judgement). Its shadow steps' stock program is the
whole stock forward from the ids, and their save set adds layer 0's GDN
pages and the PLE checkpoint pages (the rank's stream's history rows).

Guard (host values): one chunk, no embeds, every request K + 1 = 4 rows with
K drafts and in the runner's windowed segment (the PLE and GDN groups'
``mamba_request_distribution[0]`` equal to the live count), 33 to 64
requests (more than half the 256-token budget), every
request with context, and no debug hook that reads inside the forward
(SEL_DUMP, MOE_ROUTE_DUMP, LAYER_DIGEST, DCP_MERGE_CHECK). The verification
mode is not looked at, so real verification goes through. An eligible step
runs in the 256-token, 64-request bucket (M-host's override); steps of 128
rows or fewer keep their own bucket and run stock. The engine may hold more
requests than the program's slots (max_num_seqs above 64): a step of more
live requests than the slots keeps its own bucket and runs stock, or runs a
128-slot program in the 512-row bucket where one is set (``DualW0``).

Modes:

- ``shadow``: the program runs only on shadow steps and serves nothing.
- ``serve``: the program serves eligible steps; refused at arm unless the
  bound program is a package allowed to serve and lowered from the snap
  Compare's walk passed (the test double never is).

Shadow step (gate 3; the first 64 eligible steps, then every 512th): for a
program that fills its QSA tables on the device, its fill exported alone
runs first on the step's own inputs and its tables are compared, bit for
bit, with the host builder's at the true context (class ``fill`` on a
serving step, its overflow word class ``capacity``); the
pool spans the program writes are saved, the step model runs (the stock
front once, the program, its sink rows into the private buffer), the spans
are swapped (the program's bytes into the buffer, the saved bytes back), a stock
program of layers 1-47 and the final mixer compiled at 256 rows runs on the
same streams and serves the step, and the two are compared
(runner/w0_check.py). The compare's bounds are end-state bounds: it detects
binding faults, and four shadow steps carry one planted fault each (a wrong
operand, a wrong table entry, a wrong address, a stale page) that must fail
(Ruling 125 L578). Composition rests on Compare's bit-for-bit walk of the
snap that serves.

Read-back (gate 4; every 512th served step): page 0 and a sample of pages
the step does not write are checksummed before and after the step.

Executable hash (gate 5): logged after warm-up from every rank's compiled
artifacts with the snap the program was lowered from and the snap the walk
passed; ranks that differ decline the program for the process.
"""

from __future__ import annotations

import atexit
import collections
import contextlib
import copy
import dataclasses
import functools
import gc
import json
import os
import time
import traceback
from collections.abc import MutableSequence, Sequence
from typing import Any

import numpy as np
import torch
from torch import nn

from vllm_torchtpu import envs
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.runner import w0_check, w0_guard, w0_ring, w0_standin, w0_tables
from vllm_torchtpu.runner.w0_check import Schedule

logger = init_logger(__name__)

ENV = "VLLM_TPU_W0"
# Drafts calls between two logged page checks (the first call is logged on
# every rank, later ones on rank 0).
DRAFTS_PAGE_LOG_EVERY = 4096
TAG = "model_w0"
STOCK_TAG = "model_w0_stock"
FRONT_TAG = "model_w0_front"
CALL_TAG = "model_w0_call"
_K = 3
_MAX_REQS = 64
_MAX_TOKENS = 256
FIRST_LAYER = 1
# Debug hooks that read inside the forward (design D9).
DEBUG_HOOKS = (
    "VLLM_TPU_QSA_SEL_DUMP",
    "VLLM_TPU_MOE_ROUTE_DUMP",
    "VLLM_TPU_LAYER_DIGEST",
    "VLLM_TPU_QSA_DCP_MERGE_CHECK",
)
# Pages of the read-back's untouched sample besides page 0.
READBACK_SAMPLE = 63
# Rows a shadow step saves of each written GDN page, from row 0: the whole
# page, a superset of the class's rows that keeps every copy tile-aligned.
SAVE_ROWS = 512
LOG_EVERY = 4096


# Roles of operands the program may write in place without a save class: its
# own scratch and the per-step tables and operands the engine lays anew each
# step. Every other operand is live state or persists across steps.
IN_PLACE_PRIVATE = ("scratch", "table:step", "step")

# Why a rank stays out of the program on a step, the classes the ranks agree
# on before any rank enters (Flash Ruling 208 L962), most severe first:
# ``error`` (the rank's work before entry raised), ``watch`` (the drain read
# a refusal: dropped rows, dead counters, non-finite rows, timed-out polls,
# a changed page 0), ``disarmed`` (W0 already
# disarmed on the rank), ``spans`` (a serving shadow step's spans cannot be
# saved and restored), ``capacity`` (the program's tables cannot hold the
# step's live contexts: the program's capacity check, Flash Ruling 213 L986,
# or the overflow word of its device fill run alone on a shadow step), ``fill``
# (a serving shadow step's device fill alone laid tables unlike the host
# builder's at the true context, Flash Ruling 211 L974 (B)).
# ``spans`` and ``capacity`` leave the step to stock (``STEP_CLASSES``, by the
# count each takes); every other class, and ranks at different agreement
# counts (``desync``), keep every rank out for the process.
ENTRY_CLASSES = ("error", "watch", "disarmed", "fill", "spans", "capacity")
STEP_CLASSES = {"spans": "stock:dup_pages", "capacity": "stock:capacity"}
# The entry agreement's word (``W0._agree_entry``): bits of a rank's class
# code, low bits of the agreement number (and of its complement) compared
# across ranks, and bits of each int64 the word is split into.
ENTRY_CODE_BITS = 3
ENTRY_SEQ_BITS = 16
ENTRY_WORD_BITS = 62
# Entry agreements whose host time the counters line reads (the last ones).
ENTRY_TIMES_KEPT = 4096
# Under serve mode a serving shadow step's outcomes after entry that disarm,
# agreed once at its end (``W0._agree_shadow``, Flash Ruling 211 L979): the
# drain's classes (``watch``), the dry run's bound, a failed verdict, any other.
SHADOW_CLASSES = ("watch", "dry_bound", "verdict", "other")

# A served step's per-rank fault summary, int32[SUMMARY_LANES] (``serve_summary``):
# lanes 0-7 the program's meta words (ex.meta row 0: the dropped, timeout,
# marker and fill-over lanes among them where the sidecar's meta_caps names
# them), then ex.fin not live, every judged live row non-finite, the live rows
# flagged non-finite (diagnostic), the planted class and "inputs invalid" (no
# judged live row: every live request holds a row whose entry stream is
# non-finite, Flash Ruling 210 L968).
SUMMARY_LANES = 16
S_FIN, S_NONFINITE, S_ROWFINITE, S_PLANT, S_INVALID = 8, 9, 10, 12, 13
# A planted served-step fault (``VLLM_TPU_W0_PLANT_FAULT``) rides the plant
# operand as [PLANT_FAULT + class code, lane, value, 0]: run-time data, the
# step model's graph the same with and without it.
PLANT_FAULT = 16
FAULT_CLASSES = (
    "dropped",
    "timeout",
    "meta",
    "fill_over",
    "fin",
    "nonfinite",
    "rowfinite",
)


def unsaved_in_place(spec) -> list[str]:
    """The operands of the module's derived write set (``spec.in_place``) no
    save class restores: a pool operand that is no saved class's operand, any
    operand of a role outside ``IN_PLACE_PRIVATE``; all of them where the
    program states no derived write set."""
    if spec.in_place is None:
        return ["(the program states no derived write set)"]
    saved = {c.operand for c in spec.span_classes if c.operand}
    bad = []
    for name, role in spec.in_place:
        if role == "pool":
            if name not in saved:
                bad.append(f"{name} (a pool operand of no save class)")
        elif role not in IN_PLACE_PRIVATE:
            bad.append(f"{name} ({role})")
    return bad


def check_spec(
    spec,
    binding,
    ssm_rows: int,
    conv_rows: int,
    mode: str,
    kv_source=None,
    key_source=None,
    ple_rows: int | None = None,
):
    """The bound program's spec against what this build binds; returns its
    GDN write class. Refused: another write form or GDN m, a write class the
    shadow save cannot restore (the paired KV class without a ``kv_source``
    for its rows per layer pair, the compressed-key class without a
    ``key_source``, the PLE checkpoint class unless its rows are the
    engine's PLE history region, ``ple_rows`` rows from row 0 (None: no PLE
    save); any other class but GDN), GDN regions off
    served's page geometry, a GDN fill whose layers or request slots are not
    the engine's, a GDN m other than 1 without the spare-rows ring (or a ring
    whose rows are not the write class's "ring" region past served's rows), and
    serving a program that is not a walked package allowed to serve."""
    from vllm_torchtpu.runner import w0_interface

    if spec.write_form != w0_interface.WRITE_FORM_PLAIN_REF:
        raise RuntimeError(
            f"{ENV}: write form {spec.write_form!r}; this build binds plain_ref"
        )
    ring = spec.gdn_ring
    if spec.gdn_m != 1 and (ring is None or ring.m != spec.gdn_m):
        raise RuntimeError(
            f"{ENV}: GDN at m {spec.gdn_m} without the spare-rows ring; this build "
            "binds m 1 or the spare-rows ring"
        )

    def saved(c) -> bool:
        if c.name == "qsa_keys":
            return key_source is not None
        if c.name == "ple":
            return ple_rows is not None and c.span_rows == ple_rows
        if c.span_rows is None:
            return False
        if c.name == "qsa_kv":
            return c.unit == "planes" and kv_source is not None
        return c.name == "gdn"

    other = [c.name for c in spec.span_classes if not saved(c)]
    if other:
        raise RuntimeError(
            f"{ENV}: the program writes classes {other} that the shadow steps cannot "
            "save and restore: each needs its written rows as spans of the step "
            "(page, first row, rows) from the tables it takes (qsa_kv: the stacked "
            "qsa_kvrow; qsa_keys: the per-owner key and ring tables of both sets)"
        )
    unsaved = unsaved_in_place(spec)
    if unsaved:
        raise RuntimeError(
            f"{ENV}: the program writes in place {unsaved}, which no shadow save "
            "class restores: a shadow step would advance them twice in live state "
            "(Flash Ruling 141 L670)"
        )
    gdn = [c for c in spec.span_classes if c.name == "gdn"]
    if len(gdn) != 1:
        raise RuntimeError(f"{ENV}: {len(gdn)} GDN write classes")
    (cls,) = gdn
    regions = {name: (lo, hi) for name, lo, hi in cls.regions}
    want = {"state": (0, ssm_rows), "conv": (ssm_rows, ssm_rows + conv_rows)}
    bad = [
        f"{name} {regions.get(name)} != {span}"
        for name, span in want.items()
        if regions.get(name) != span
    ]
    if not cls.span_rows <= SAVE_ROWS or any(
        not 0 <= lo < hi <= cls.span_rows for _, lo, hi in cls.regions
    ):
        bad.append(f"rows {cls.span_rows}, regions {cls.regions}")
    if ring is not None:
        served_end = max(hi for name, _, hi in cls.regions if name != "ring")
        if regions.get("ring") != ring.region or not (
            served_end <= ring.region[0] < ring.region[1] <= cls.span_rows
        ):
            bad.append(
                f"ring {ring.region}: not the class's ring region "
                f"{regions.get('ring')} past served's rows (to {served_end}) and "
                f"within {cls.span_rows}"
            )
    if bad:
        raise RuntimeError(
            f"{ENV}: the GDN write class is off served's page geometry: "
            + "; ".join(bad)
        )
    g = spec.gdn_fill
    if g is None:
        raise RuntimeError(f"{ENV}: the program names no GDN fill")
    if tuple(g.layers) != tuple(binding.gdn_layers) or g.req_cap != binding.requests:
        raise RuntimeError(
            f"{ENV}: the GDN fill's layers {tuple(g.layers)} / request slots "
            f"{g.req_cap} are not the engine's {binding.gdn_layers} / "
            f"{binding.requests}"
        )
    if ring is not None and (ring.rpt != g.rpt or binding.requests % ring.rpt):
        raise RuntimeError(
            f"{ENV}: the ring's tile of {ring.rpt} requests is not the GDN fill's "
            f"{g.rpt} or does not divide {binding.requests} request slots"
        )
    roles = {o.role for o in spec.outputs}
    if mode == "serve" and not {"meta", "rowfinite"} <= roles:
        raise RuntimeError(
            f"{ENV}=serve refused: the program returns no over-cap flag (meta) or "
            "rowfinite count, which serving reads every step (Ruling 131 L615, L616)"
        )
    if mode == "serve" and not (spec.serve_ok and spec.walked()):
        msg = (
            f"{ENV}=serve refused: the bound program (package {spec.package!r}, "
            f"REV {spec.rev!r}, walked snap {spec.walk_snap!r}, serve_ok "
            f"{spec.serve_ok}) is not a walked package allowed to serve"
        )
        if not serve_unwalked():
            raise RuntimeError(msg)
        logger.warning(
            "q38 W0 SERVE UNWALKED (%s=1): %s; serving it anyway", UNWALKED_ENV, msg
        )
    return cls


def check_ring(spec, program, mode: str, schedule: Schedule) -> None:
    """A program with the spare-rows ring against what this build binds for it
    (addendum 2b): F stored beside it (2b P7: every chunk W0 does not take folds
    its scheduled requests' rings first, so every stock reader sees served's
    page), and no shadow step (2b section 7's dry run with every flag set, the
    ring region's compare and F between the dry run and stock are not built
    here: shadow mode and a serve schedule with shadow steps are refused)."""
    if spec.gdn_ring is None:
        return
    bad = []
    if program.fold_export is None:
        bad.append(
            "no F (the program file's 'fold', the fold-only program stored beside "
            "the ring step): a stock step would read states that lag by the ring"
        )
    if mode != "serve" or schedule.first or schedule.every:
        bad.append(
            f"mode {mode!r} with shadow steps first={schedule.first} "
            f"every={schedule.every}: the ring's shadow steps (2b section 7) are not "
            "built; serve with shadow_first=0;shadow_every=0"
        )
    if bad:
        raise RuntimeError(f"{ENV}: the spare-rows GDN ring: " + "; ".join(bad))


# A benchmark leg may serve a program Compare's walk has not passed; every
# such arm logs "q38 W0 SERVE UNWALKED" on each rank.
UNWALKED_ENV = "VLLM_TPU_W0_SERVE_UNWALKED"


def serve_unwalked() -> bool:
    return os.environ.get(UNWALKED_ENV, "") not in ("", "0")


def check_mesh_order(engine_order, program_order) -> None:
    """The program lays each mesh index's rank statics (experts, DCP member,
    row shard, level peers) from the TP rank its build was given at that
    index (Ruling 130 L608); armed only when that order is the engine's EP
    mesh order (``ep_mesh.ep_rank_order``: ascending device id on a tpu7x
    host unless PCP, vLLM's DCP or MOE_FUSED_EP_SORTED_GATHER). A program
    that names no order (the test double) takes any."""
    if program_order is None:
        return
    if tuple(engine_order) != tuple(program_order):
        raise RuntimeError(
            f"{ENV}: the EP mesh holds TP ranks {tuple(engine_order)} at mesh "
            f"indices 0..{len(tuple(engine_order)) - 1}; the program was built for "
            f"{tuple(program_order)} (a host with another order needs its own "
            "module)"
        )


def check_walk_order(mode: str, walk_order, mesh_order) -> None:
    """Serving needs the walk at the engine's EP mesh order (Ruling 131
    L612); shadow mode does not wait on it."""
    if mode == "serve" and tuple(walk_order or ()) != tuple(mesh_order):
        msg = (
            f"{ENV}=serve refused: the walk ran at mesh order {walk_order}, the "
            f"engine's is {tuple(mesh_order)}"
        )
        if not serve_unwalked():
            raise RuntimeError(msg)
        logger.warning(
            "q38 W0 SERVE UNWALKED (%s=1): %s; serving it anyway", UNWALKED_ENV, msg
        )


def check_placement(order, rank: int, mesh_index) -> None:
    """This TP rank's tensors (its experts, pages, packed weights and static
    tables, all made for rank ``rank``) land at its own EP mesh index, which
    the program reads as rank ``order[mesh_index]``; the two must agree."""
    if mesh_index is None or tuple(order)[int(mesh_index)] != rank:
        raise RuntimeError(
            f"{ENV}: TP rank {rank} sits at EP mesh index {mesh_index}, which the "
            f"mesh order {tuple(order)} gives to another rank"
        )


def mesh_layout(mesh, order) -> list[dict]:
    """The EP mesh as the live process holds it (Flash Ruling 144 L687): for
    each mesh index, the rank there (``order``) and its device's id, chip
    coordinates and core, read from the mesh's device objects
    (``mesh_utils.device_chip_coords``; "unavailable" where a device does
    not expose one)."""
    from vllm_torchtpu.distributed.mesh_utils import device_chip_coords

    rows = []
    for m, (dev, coords, core) in enumerate(device_chip_coords(mesh.devices.flat)):
        rows.append(
            {
                "mesh_index": m,
                "rank": int(tuple(order)[m]),
                "device_id": int(dev),
                "coords": list(coords) if isinstance(coords, tuple) else None,
                "core": core if isinstance(core, int) else None,
            }
        )
    return rows


def layout_line(rows) -> str:
    """One line of a layout: mesh index, rank, device id, coordinates, core."""
    return "; ".join(
        f"m{r['mesh_index']} rank {r['rank']} device {r['device_id']} coords "
        f"{tuple(r['coords']) if r.get('coords') is not None else 'unavailable'} "
        f"core {r['core'] if r.get('core') is not None else 'unavailable'}"
        for r in rows
    )


def layout_differences(live, stored) -> list[str]:
    """Where the stored module's bench layout differs from the live one: the
    device of each rank, then the rank at each mesh index. Logged, never
    refused (L687: a difference voids timing comparisons, not values)."""
    if stored is None:
        return ["the stored module records no layout"]
    out = []
    dev_live = {int(r["rank"]): int(r["device_id"]) for r in live}
    dev_stored = {int(r["rank"]): int(r["device_id"]) for r in stored}
    moved = [
        f"rank {k} on device {dev_live.get(k)} live, {dev_stored.get(k)} stored"
        for k in sorted(set(dev_live) | set(dev_stored))
        if dev_live.get(k) != dev_stored.get(k)
    ]
    if moved:
        out.append("rank-to-device differs: " + ", ".join(moved))
    at_live = [int(r["rank"]) for r in sorted(live, key=lambda r: r["mesh_index"])]
    at_stored = [int(r["rank"]) for r in sorted(stored, key=lambda r: r["mesh_index"])]
    if at_live != at_stored:
        out.append(f"rank at each mesh index {at_live} live, {at_stored} stored")
    return out


def mode_and_schedule() -> tuple[str, Schedule]:
    return w0_check.parse_options(envs.VLLM_TPU_W0)


def _rank(tp: Any) -> int:
    """The TP rank for a log line (the process's global rank before the TP
    group is read; -1 outside torch.distributed)."""
    if tp is not None:
        return int(tp.rank_in_group)
    import torch.distributed as dist

    return dist.get_rank() if dist.is_available() and dist.is_initialized() else -1


def debug_hooks_on() -> list[str]:
    return [name for name in DEBUG_HOOKS if getattr(envs, name)]


def classify(
    rows,
    spec_lens,
    k: int,
    *,
    num_chunks: int,
    embeds: bool,
    context_lens,
    hooks,
    max_tokens: int = _MAX_TOKENS,
    min_live: int = _MAX_REQS // 2 + 1,
    windowed: int | None = None,
) -> tuple[str, str | None]:
    """("E", None) for a step W0 takes, else ("stock", reason). A uniform
    step of ``min_live`` requests or more runs in the full bucket.
    ``windowed``: the requests in the runner's windowed segment (1-token
    decodes and verify windows, ``windowed_requests``); a step with any
    other request stays stock (None: not counted)."""
    if hooks:
        return "stock", "debug_hook"
    if windowed is not None and windowed != len(rows):
        return "stock", "not_windowed"
    kind, reason = w0_standin.classify(
        rows,
        spec_lens,
        k,
        num_chunks=num_chunks,
        synthetic=True,
        embeds=embeds,
        max_tokens=max_tokens,
    )
    if kind in ("E", "Lo"):
        kind = "E" if len(rows) >= min_live else "Lo"
    if kind == "E" and len(rows) * (k + 1) > max_tokens:
        return "stock", "slots"
    if kind == "Lo":
        return "stock", "low_rows"
    if kind == "E" and any(int(c) <= 0 for c in context_lens):
        return "stock", "no_state"
    return kind, reason


# The step model and the stock program ----------------------------------------


def ple_lookup_ids(backbone, input_ids, query_start_loc, ngram_context):
    """Layer 1's PLE n-gram row ids of the step (a program from the token
    ids takes them as ``ple_ids``): the PLE's own hash, -1 past the step's
    tokens, before any DP gather."""
    from vllm_torchtpu.models.vllm.qwen4_exp.ple import PLEInputs

    return backbone.layers[FIRST_LAYER].ple.local_lookup_ids(
        PLEInputs(input_ids, query_start_loc, ngram_context), query_start_loc[-1:]
    )


def windowed_requests(req_ids, num_scheduled, spec_tokens) -> int:
    """The requests of the runner's windowed segment (``TPUModelRunner.
    _reorder_batch_for_rpa``: a 1-token decode or a speculative verify
    window), whose count is the step's ``mamba_request_distribution[0]``."""
    return sum(1 for r in req_ids if int(num_scheduled[r]) == 1 or r in spec_tokens)


def front(
    backbone,
    input_ids,
    positions,
    *,
    query_start_loc,
    ngram_context,
    state_slots,
    context_lens,
    valid_tokens,
    main_block_table,
    compressed_block_table,
):
    """The streams entering layer 1's attention mix: embedding, layer 0 and
    layer 1's PLE as ``Qwen4ExpBackbone._forward_impl`` runs them on a
    replicated first-stage step (the host or hoisted PLE lookup first)."""
    from vllm_torchtpu.models.vllm.qwen4_exp.ple import PLEInputs

    layers = backbone.layers
    ple = layers[FIRST_LAYER].ple
    ple_raw = None
    ple_token = None
    ple_inputs = None
    if backbone.host_ple_index is not None:
        ple_inputs = PLEInputs(input_ids, query_start_loc, ngram_context)
        if (
            envs.VLLM_TPU_PLE_HOST_OVERLAP
            and backbone.host_ple_index > backbone.stage.start
        ):
            ple_token = ple.lookup_start(ple_inputs, query_start_loc[-1:])
        else:
            ple_raw = ple.lookup_for_model(ple_inputs, query_start_loc[-1:])
    if envs.VLLM_TPU_PLE_LOOKUP_HOIST and backbone.resident_ple_index is not None:
        ple_raw = ple.lookup_resident(
            PLEInputs(input_ids.to(torch.int64), query_start_loc, ngram_context),
            query_start_loc[-1:],
        )
    hidden = backbone.embed_tokens(input_ids).repeat(1, backbone.hc_count)
    pos64 = positions.to(torch.int64)
    ids64 = input_ids.to(torch.int64)
    hidden = layers[0](
        hidden,
        pos64,
        ids64,
        query_start_loc,
        ngram_context,
        state_slots,
        context_lens,
        valid_tokens,
        main_block_table,
        compressed_block_table,
        ple_raw,
    )
    if ple_token is not None:
        ple_raw = ple.lookup_finish(ple_token, ple_inputs, hidden)
    return layers[FIRST_LAYER].apply_ple(
        hidden,
        ids64,
        query_start_loc,
        ngram_context,
        state_slots,
        context_lens,
        ple_raw,
    )


def stock_rest(backbone, x, input_ids, positions, **kw):
    """Layers 1-47 and the final mixer of ``_forward_impl`` on the streams
    after layer 1's PLE (the caller holds layer 1's PLE off, see
    ``_ple_held_off``); returns (mixed, streams)."""
    return stock_layers(backbone, x, input_ids, positions, start=FIRST_LAYER, **kw)


def stock_from_ids(
    backbone,
    input_ids,
    positions,
    *,
    query_start_loc,
    ngram_context,
    **kw,
):
    """The whole stock forward of a replicated first-stage step from the ids:
    the embedding, then layers 0-47 (layer 1 runs its PLE, its rows looked up
    at the forward's start under ``VLLM_TPU_PLE_LOOKUP_HOIST``) and the final
    mixer, as ``Qwen4ExpBackbone._forward_impl`` runs them on the device-held
    PLE table; returns (mixed, streams)."""
    ple_raw = None
    if envs.VLLM_TPU_PLE_LOOKUP_HOIST and backbone.resident_ple_index is not None:
        from vllm_torchtpu.models.vllm.qwen4_exp.ple import PLEInputs

        ple_raw = backbone.layers[FIRST_LAYER].ple.lookup_resident(
            PLEInputs(input_ids.to(torch.int64), query_start_loc, ngram_context),
            query_start_loc[-1:],
        )
    hidden = backbone.embed_tokens(input_ids).repeat(1, backbone.hc_count)
    return stock_layers(
        backbone,
        hidden,
        input_ids,
        positions,
        start=0,
        ple_raw=ple_raw,
        query_start_loc=query_start_loc,
        ngram_context=ngram_context,
        **kw,
    )


def stock_layers(
    backbone,
    x,
    input_ids,
    positions,
    *,
    start: int,
    ple_raw=None,
    query_start_loc,
    ngram_context,
    state_slots,
    context_lens,
    valid_tokens,
    main_block_table,
    compressed_block_table,
):
    """Layers ``start``-47 and the final mixer of ``_forward_impl`` on the
    streams entering layer ``start`` (``ple_raw``: layer 1's looked-up PLE
    rows, None to look them up inside it); returns (mixed, streams)."""
    layers = backbone.layers
    stage = list(range(start, len(layers)))
    fold = envs.TPU_QWEN4_HC_DECODE_FOLD or envs.TPU_QWEN4_HC_PREFILL_FOLD
    pos64 = positions.to(torch.int64)
    ids64 = input_ids.to(torch.int64)
    pending, hidden = None, x
    for position, index in enumerate(stage):
        layer = layers[index]
        if position + 1 < len(stage):
            defer = fold and layers[stage[position + 1]].ple is None
        else:
            defer = fold and backbone.last_stage
        output = layer(
            hidden,
            pos64,
            ids64,
            query_start_loc,
            ngram_context,
            state_slots,
            context_lens,
            valid_tokens,
            main_block_table,
            compressed_block_table,
            ple_raw if index == FIRST_LAYER else None,
            combine_from=pending,
            defer_combine=defer,
        )
        if defer:
            pending, hidden = (layer.mlp_hyper_connection, *output), None
        else:
            pending, hidden = None, output
    if pending is not None:
        last_hc, last_output, last_residual = pending
        mixed, (hidden, _) = last_hc.combine_mix(
            last_output,
            last_residual,
            backbone.hyper_connection_mixer,
            prefill_fused=False,
            prefill_fold=envs.TPU_QWEN4_HC_PREFILL_FOLD,
        )
    else:
        mixed = backbone.hyper_connection_mixer.mix(hidden)[0]
    return mixed, hidden


@contextlib.contextmanager
def _ple_held_off(layer):
    """Layer 1 without its PLE while the stock program traces and runs: its
    input already carries the PLE addend from the step model's front, and a
    second PLE would write the PLE history twice."""
    saved = layer.ple
    layer.ple = None
    try:
        yield
    finally:
        layer.ple = saved


def require_split_keys(layers) -> None:
    """Refuses a target whose QSA layers keep whole compressed keys on every
    rank: the programs write each rank's owned compressed-key units only
    (w0_tables.KeySource), so the other ranks' copies would go stale."""
    whole = [
        layer.self_attn.prefix
        for layer in layers
        if getattr(layer, "layer_type", None) == "full_attention"
        and not getattr(layer.self_attn, "_compressed_dcp", False)
    ]
    if whole:
        raise RuntimeError(
            f"{ENV}: {len(whole)} QSA layers keep whole compressed keys ({whole[0]} "
            "first); the programs need VLLM_TPU_QSA_COMPRESSED_DCP"
        )


def program_part(module, w0, entry, tables, plant, sink, host_pack, update_rows_):
    """The step past the front and the fill: the planted tables, the entry
    rows (``entry``: the streams after layer 1's PLE, or for a program from
    the token ids (input ids, n-gram row ids)), the program call over the
    operands by role, the sink's rows into ``sink``. Returns (mixed,
    streams, sink rows, *other outputs)."""
    window = w0.k + 1
    tables = w0_tables.plant_tables(tables, plant, window)
    if isinstance(entry, tuple):
        tokens, ple_ids = w0_tables.token_rows(*entry, tables["live"], window, plant)
        rows = {"tokens": tokens, "ple_ids": ple_ids}
    else:
        rows = {"streams": w0_tables.entry_rows(entry, tables["live"], window, plant)}
    args = program_args(
        w0.program.spec,
        rows=rows,
        tables=tables,
        host={} if host_pack is None else w0.host_pack.unpack(host_pack),
        weights={n: getattr(module, a) for n, a in module.w0_names.items()},
        ops=w0.ops,
    )
    check_operands(w0.program, args)
    got = outputs_by_role(w0.program.spec, w0.program_op(args))
    n = got["out_mixed"].shape[0]
    if "sink" in got:
        rows = got["sink"][:n]
        update_rows_(sink, rows)
    else:
        # A program without a qsa.sink output (bound only beside a private
        # sink): the buffer's own rows, which no step writes.
        rows = sink[:n]
    return (got["out_mixed"], got["out_streams"], rows, *got["others"])


def entry_flags(fin: torch.Tensor, lane: int) -> torch.Tensor:
    """A program from the token ids: its ex.fin entry lane as the entry
    streams' stand-in, f32 [rows, 1], NaN on each row the program flags
    (its layer-1 entry streams non-finite), 0 elsewhere."""
    flag = fin.reshape(fin.shape[0], -1)[:, lane : lane + 1]
    return torch.where(
        flag != 0,
        torch.full(flag.shape, float("nan"), dtype=torch.float32, device=fin.device),
        torch.zeros(flag.shape, dtype=torch.float32, device=fin.device),
    )


def serve_summary(
    meta,
    fin,
    x,
    live_rows,
    plant,
    fin_live=None,
    *,
    window: int,
    fin_entry=None,
    ent=None,
) -> torch.Tensor:
    """This rank's fault summary of a step (``SUMMARY_LANES``), on the device:
    reductions and elementwise selects only, so the graph is the same on every
    rank and for every plant value. ``live_rows`` is int32[1]; a judged row is
    a live row of a request (``window`` rows) none of whose live rows holds a
    non-finite entry stream (``x``; for a program from the token ids its
    entry lane ``fin_entry`` of ``ent``, ex.fin where None, as
    ``entry_flags``): a request's later
    rows read its earlier rows' keys and values, so a request holding one is
    left out whole, as on a shadow step (Flash Ruling 210 L968,
    ``w0_check.step_inputs``). An entry lane word other than 0 or 1, or a
    flagged pad row, counts as ex.fin unlike its prediction."""
    dev = x.device
    i32 = torch.int32
    zero = torch.zeros(1, dtype=i32, device=dev)
    head = (
        torch.zeros(8, dtype=i32, device=dev)
        if meta is None
        else meta.reshape(-1)[:8].to(i32)
    )
    n_rows = int(x.shape[0])
    rows = torch.arange(n_rows, dtype=i32, device=dev)
    live = rows < live_rows
    ok = torch.isfinite(x).reshape(n_rows, -1).all(dim=1) | ~live
    reqs = -(-n_rows // window)
    if reqs * window > n_rows:
        ok = torch.cat(
            [ok, torch.ones(reqs * window - n_rows, dtype=torch.bool, device=dev)]
        )
    req_ok = ok.reshape(reqs, window).all(dim=1)
    judged = live & req_ok[:, None].expand(reqs, window).reshape(-1)[:n_rows]
    n_judged = judged.to(i32).sum(dtype=i32).reshape(1)
    fin_bad = nonfinite = flagged_live = zero
    if fin is not None:
        f = fin.reshape(fin.shape[0], -1)
        n = min(int(f.shape[0]), int(x.shape[0]))
        flag, lv, jd = f[:n, 0], live[:n], judged[:n]
        flagged = flag != 0
        nonfinite = ((n_judged > 0) & ~(jd & ~flagged).any().reshape(1)).to(i32)
        flagged_live = (lv & flagged).to(i32).sum(dtype=i32).reshape(1)
        bad = ((flag != 0) & (flag != 1)).any() | (flagged & ~lv).any()
        if fin_live is not None and int(f.shape[1]) > fin_live.lane:
            col = f[:n, fin_live.lane]
            if fin_live.form == "live_count":
                bad = bad | (col[0:1] != live_rows).any()
            else:
                bad = bad | (col != lv.to(col.dtype)).any()
        if fin_entry is not None:
            e = f if ent is None else ent.reshape(ent.shape[0], -1)
            e = e[:n, fin_entry]
            bad = bad | ((e != 0) & (e != 1)).any() | ((e != 0) & ~lv).any()
        fin_bad = bad.reshape(1).to(i32)
    out = torch.cat(
        [head, fin_bad, nonfinite, flagged_live, zero, zero, (n_judged == 0).to(i32)]
        + [zero] * (SUMMARY_LANES - S_INVALID - 1)
    )
    lanes = torch.arange(SUMMARY_LANES, dtype=i32, device=dev)
    fault = plant[0:1] >= PLANT_FAULT
    out = torch.where(fault & (lanes == plant[1:2]), plant[2:3], out)
    return torch.where(fault & (lanes == S_PLANT), plant[0:1] - PLANT_FAULT, out)


def gather_summary(row: torch.Tensor) -> torch.Tensor:
    """Every rank's summary row, [TP ranks, SUMMARY_LANES] in TP rank order,
    gathered inside the step's executable."""
    from vllm.distributed import tensor_model_parallel_all_gather

    return tensor_model_parallel_all_gather(row.reshape(1, -1), 0)


def _hold_weights(module, w0) -> None:
    """The program's packed weights as the module's parameters (the same
    tensors, no copy)."""
    module.w0_names = {}
    for i, (name, t) in enumerate(w0.ops.weights.items()):
        setattr(module, f"w0_w{i}", nn.Parameter(t, requires_grad=False))
        module.w0_names[name] = f"w0_w{i}"


def _step_model_cls():
    from vllm.compilation.decorators import support_torch_compile

    # Imported here, before any trace: the op is built at the module's import.
    from vllm_torchtpu.layers.adapter.custom_ops.rows_update_op import update_rows_

    @support_torch_compile(
        dynamic_arg_dims={
            "input_ids": 0,
            "positions": 0,
            "inputs_embeds": 0,
            "valid_tokens": 0,
        }
    )
    class W0StepModel(nn.Module):
        """The served step: stock front (none for a program from the token
        ids: the ids and the n-gram row ids instead), table fill, the
        program, the sink's rows into ``sink`` (the engine's on served steps,
        a private buffer on shadow steps). Returns the program's mixed rows
        and streams, its entry streams (for the shadow steps' stock program;
        ``entry_flags`` for a program from the token ids), its sink rows, its
        other outputs and every rank's fault summary (``serve_summary``,
        gathered: rank 0's report on a served step reads it)."""

        def __init__(self, *, vllm_config, prefix: str = "", backbone, w0) -> None:
            super().__init__()
            self.prefix = prefix
            self.backbone = backbone
            object.__setattr__(self, "_w0", w0)
            _hold_weights(self, w0)

        def forward(
            self,
            input_ids,
            positions,
            inputs_embeds=None,
            *,
            query_start_loc,
            ngram_context,
            state_slots,
            context_lens,
            valid_tokens,
            main_block_table,
            compressed_block_table,
            plant,
            sink,
            host_pack=None,
            ring=None,
        ):
            w0 = self._w0
            if w0.token_form:
                entry = (
                    input_ids,
                    ple_lookup_ids(
                        self.backbone, input_ids, query_start_loc, ngram_context
                    ),
                )
            else:
                entry = front(
                    self.backbone,
                    input_ids,
                    positions,
                    query_start_loc=query_start_loc,
                    ngram_context=ngram_context,
                    state_slots=state_slots,
                    context_lens=context_lens,
                    valid_tokens=valid_tokens,
                    main_block_table=main_block_table,
                    compressed_block_table=compressed_block_table,
                )
            tables = w0.fill(positions, context_lens, valid_tokens, ring)
            mixed, streams, rows, *others = program_part(
                self, w0, entry, tables, plant, sink, host_pack, update_rows_
            )
            got = dict(zip(w0.other_roles, others))
            ent = got.get(w0.entry_role) if w0.token_form else None
            x = entry_flags(ent, w0.fin_entry) if w0.token_form else entry
            summary = serve_summary(
                got.get("meta"),
                got.get("rowfinite"),
                x,
                tables["live_rows"],
                plant,
                w0.watch.fin_live,
                window=w0.k + 1,
                fin_entry=w0.fin_entry if w0.token_form else None,
                ent=ent if w0.entry_role != "rowfinite" else None,
            )
            return (mixed, streams, x, rows, *others, gather_summary(summary))

    return W0StepModel


def _front_model_cls():
    from vllm.compilation.decorators import support_torch_compile

    @support_torch_compile(
        dynamic_arg_dims={
            "input_ids": 0,
            "positions": 0,
            "inputs_embeds": 0,
            "valid_tokens": 0,
        }
    )
    class W0FrontModel(nn.Module):
        """Shadow steps' pieces: the stock front alone (embedding, layer 0,
        layer 1's PLE), run once a step and shared by both sides."""

        def __init__(self, *, vllm_config, prefix: str = "", backbone) -> None:
            super().__init__()
            self.prefix = prefix
            self.backbone = backbone

        def forward(
            self,
            input_ids,
            positions,
            inputs_embeds=None,
            *,
            query_start_loc,
            ngram_context,
            state_slots,
            context_lens,
            valid_tokens,
            main_block_table,
            compressed_block_table,
        ):
            return front(
                self.backbone,
                input_ids,
                positions,
                query_start_loc=query_start_loc,
                ngram_context=ngram_context,
                state_slots=state_slots,
                context_lens=context_lens,
                valid_tokens=valid_tokens,
                main_block_table=main_block_table,
                compressed_block_table=compressed_block_table,
            )

    return W0FrontModel


def _call_model_cls():
    from vllm.compilation.decorators import support_torch_compile

    from vllm_torchtpu.layers.adapter.custom_ops.rows_update_op import update_rows_

    @support_torch_compile(dynamic_arg_dims={"x": 0})
    class W0CallModel(nn.Module):
        """Shadow steps' pieces: the program call alone on the front's
        streams and the fill's tables (``w0_tables.FILL_ORDER``)."""

        def __init__(self, *, vllm_config, prefix: str = "", w0) -> None:
            super().__init__()
            self.prefix = prefix
            object.__setattr__(self, "_w0", w0)
            _hold_weights(self, w0)

        def forward(
            self,
            x,
            *,
            live,
            ctx,
            positions,
            gdn_page,
            gdn_read,
            gdn_unf,
            gdn_nreq,
            gdn_req0,
            gdn_ntiles,
            live_rows,
            live_rows_d,
            plant,
            sink,
            host_pack=None,
        ):
            from vllm.forward_context import get_forward_context

            tables = {
                "live": live,
                "ctx": ctx,
                "positions": positions,
                "gdn_page": gdn_page,
                "gdn_read": gdn_read,
                "gdn_unf": gdn_unf,
                "gdn_nreq": gdn_nreq,
                "gdn_req0": gdn_req0,
                "gdn_ntiles": gdn_ntiles,
                "live_rows": live_rows,
                "live_rows_d": live_rows_d,
            }
            tables.update(
                self._w0.forward_tables(get_forward_context().attn_metadata, ctx)
            )
            return program_part(
                self, self._w0, x, tables, plant, sink, host_pack, update_rows_
            )

    return W0CallModel


def _stock_model_cls():
    from vllm.compilation.decorators import support_torch_compile

    @support_torch_compile(
        dynamic_arg_dims={
            "x": 0,
            "input_ids": 0,
            "positions": 0,
            "valid_tokens": 0,
        }
    )
    class W0StockModel(nn.Module):
        """Shadow steps: stock layers 1-47 and the final mixer on given
        streams, compiled at 256 rows."""

        def __init__(self, *, vllm_config, prefix: str = "", backbone) -> None:
            super().__init__()
            self.prefix = prefix
            self.backbone = backbone

        def forward(
            self,
            x,
            input_ids,
            positions,
            *,
            query_start_loc,
            ngram_context,
            state_slots,
            context_lens,
            valid_tokens,
            main_block_table,
            compressed_block_table,
        ):
            return stock_rest(
                self.backbone,
                x,
                input_ids,
                positions,
                query_start_loc=query_start_loc,
                ngram_context=ngram_context,
                state_slots=state_slots,
                context_lens=context_lens,
                valid_tokens=valid_tokens,
                main_block_table=main_block_table,
                compressed_block_table=compressed_block_table,
            )

    return W0StockModel


def _stock_ids_model_cls():
    from vllm.compilation.decorators import support_torch_compile

    @support_torch_compile(
        dynamic_arg_dims={
            "input_ids": 0,
            "positions": 0,
            "inputs_embeds": 0,
            "valid_tokens": 0,
        }
    )
    class W0StockIdsModel(nn.Module):
        """Shadow steps of a program from the token ids: the whole stock
        forward from the ids (``stock_from_ids``), compiled at 256 rows."""

        def __init__(self, *, vllm_config, prefix: str = "", backbone) -> None:
            super().__init__()
            self.prefix = prefix
            self.backbone = backbone

        def forward(
            self,
            input_ids,
            positions,
            inputs_embeds=None,
            *,
            query_start_loc,
            ngram_context,
            state_slots,
            context_lens,
            valid_tokens,
            main_block_table,
            compressed_block_table,
        ):
            return stock_from_ids(
                self.backbone,
                input_ids,
                positions,
                query_start_loc=query_start_loc,
                ngram_context=ngram_context,
                state_slots=state_slots,
                context_lens=context_lens,
                valid_tokens=valid_tokens,
                main_block_table=main_block_table,
                compressed_block_table=compressed_block_table,
            )

    return W0StockIdsModel


# The program op ---------------------------------------------------------------


def program_args(spec, *, rows, tables, host, weights, ops) -> list[torch.Tensor]:
    """The operand list in the program's call order, each bound by its role:
    the entry rows (``rows`` by role: the streams, or the ids and the n-gram
    row ids), the engine tensors read in place, the engine's one pool tensor
    for every pool operand,
    the tables (the device fill's, or the host builder's from ``host``, the
    unpacked host pack) at their operands' lengths, the host-filled step
    operands, the step operands laid from the forward context (``tables``
    by name), the bind operands, the packed weights (the step model's
    parameters), the experts in place, the packed statics, the scratch, the
    plants and the zero."""
    from vllm_torchtpu.runner.w0_interface import FILL_FORWARD, FILL_HOST

    args = []
    for o in spec.operands:
        if o.role in ("streams", "tokens", "ple_ids"):
            args.append(rows[o.role])
        elif o.role in ("embed", "ple_table"):
            args.append(ops.inplace[o.name])
        elif o.role == "pool":
            args.append(ops.pools[o.name])
        elif o.role in ("table", "step") and o.fill == FILL_HOST:
            args.append(host[o.name])
        elif o.role == "step" and o.fill == FILL_FORWARD:
            args.append(tables[o.name])
        elif o.role == "bind":
            args.append(ops.bound[o.name])
        elif o.role == "table":
            t = w0_tables.ordered(tables, (o.what or o.name,))[0]
            args.append(w0_tables.fit(t, o.shape[0]) if o.shape else t)
        elif o.role in ("plant", "zero"):
            args.append(ops.fixed[o.name])
        elif o.role == "weight":
            args.append(weights[o.name])
        elif o.role == "expert":
            args.append(ops.experts[o.name])
        elif o.role == "static":
            args.append(ops.static[o.name])
        else:
            args.append(ops.scratch[o.name])
    return args


def check_operands(program, args: Sequence[torch.Tensor]) -> None:
    """Refuses an operand list unlike the program's signature in count, dtype
    or a static dimension, naming each operand: at the program call a
    mismatch shows only as the traversal's "failed to inline functions in
    MLIR module". A dimension counts as different only when it is known to
    differ without a guard, so a symbolic one adds none to the capture; an
    expert the entry reshapes is compared by its leading dimension and
    element count."""
    from torch.fx.experimental.symbolic_shapes import statically_known_true

    from vllm_torchtpu.runner.w0_program import torch_dtype

    def differs(a, b) -> bool:
        return statically_known_true(a != b)

    def count(dims):
        n = 1
        for d in dims:
            n = n * d
        return n

    spec = program.spec
    if len(args) != len(spec.operands):
        raise RuntimeError(
            f"{ENV}: {len(args)} operands for the program's {len(spec.operands)}"
        )
    reshaped = getattr(program, "reshapes", {})
    bad = []
    for o, t in zip(spec.operands, args):
        if o.shape:
            shape, dtype = tuple(o.shape), o.dtype
        else:
            shape, name = program.kernel_shape(o)
            shape, dtype = tuple(shape), torch_dtype(name)
        dims = tuple(t.shape)
        if o.name in reshaped:
            wrong = differs(dims[0], shape[0]) or differs(count(dims), count(shape))
        else:
            wrong = len(dims) != len(shape) or any(
                differs(d, w) for d, w in zip(dims, shape)
            )
        if t.dtype != dtype or wrong:
            bad.append(
                f"{o.name} ({o.role}): {list(dims)} {t.dtype}, the program takes "
                f"{list(shape)} {dtype}"
            )
    if bad:
        raise RuntimeError(
            f"{ENV}: {len(bad)} operands unlike the program's signature: "
            + "; ".join(bad)
        )


def outputs_by_role(spec, outs) -> dict[str, Any]:
    """The call's outputs by role (``spec.outputs`` order): one tensor each
    for the streams, the mixed rows, the sink and, where declared, the meta
    words and the rowfinite count; the ``word`` outputs as a list; and every
    output but the rows and the sink, in order, under ``others``."""
    if len(outs) != len(spec.outputs):
        raise RuntimeError(
            f"W0 program returned {len(outs)} outputs, declares {len(spec.outputs)}"
        )
    got: dict[str, Any] = {"word": [], "others": []}
    for o, t in zip(spec.outputs, outs):
        if o.role not in ("out_streams", "out_mixed", "sink"):
            got["others"].append(t)
        if o.role == "word":
            got["word"].append(t)
        else:
            got[o.role] = t
    return got


def build_program_op(program, mesh, axis: str):
    """The program as one torch op whose single argument is the operand list
    in the program's call order (torch's custom op takes at most 64
    arguments; the 188 experts alone exceed that), over the EP mesh with
    every operand and output sharded on dim 0. No operand is donated or
    aliased: the pool is written by plain ref, and the rows and the sink are
    the call's own outputs."""
    from jax.sharding import PartitionSpec

    from vllm_torchtpu.kernels.closure_op_name import closure_op_name
    from vllm_torchtpu.megakernel_runtime.exported_bridge import (
        make_typed_step_wrapper,
        sharded_jax_callable,
    )

    spec = program.spec
    n_in = len(spec.operands)
    n_out = len(spec.outputs)
    key = (
        mesh,
        axis,
        spec.package,
        spec.rev,
        spec.export_key,
        tuple((o.name, o.role) for o in spec.operands),
        tuple((o.name, o.shape, str(o.dtype)) for o in spec.outputs),
    )
    name = closure_op_name("q38_w0::program", key)
    typed = make_typed_step_wrapper(
        name.replace("::", "_"), program.jax_fn(mesh, axis), n_in, n_out
    )
    pspec = PartitionSpec(axis)
    call = sharded_jax_callable(
        name.replace("q38_w0::", "q38_w0::call_"),
        typed,
        mesh=mesh,
        input_partition_specs=(pspec,) * n_in,
        output_partition_specs=(pspec,) * n_out,
    )

    @torch.library.custom_op(name, mutates_args=())
    def op(args: list[torch.Tensor]) -> list[torch.Tensor]:
        return list(call(*args))

    @op.register_fake
    def _(args):
        return [args[0].new_empty(o.shape, dtype=o.dtype) for o in spec.outputs]

    return op, name


def build_fill_op(fill, mesh, axis: str, ranks: int):
    """A program's device fill exported alone (runner/w0_program.py
    ``FillExport``) as one torch op over the EP mesh, in
    ``build_program_op``'s form: its single argument the inputs in the
    export's call order, every input and output the rank's block on dim 0."""
    from jax.sharding import PartitionSpec

    from vllm_torchtpu.kernels.closure_op_name import closure_op_name
    from vllm_torchtpu.megakernel_runtime.exported_bridge import (
        make_typed_step_wrapper,
        sharded_jax_callable,
    )

    outs = fill.outputs
    n_in, n_out = len(fill.inputs), len(outs)
    key = (
        mesh,
        axis,
        fill.key,
        tuple(fill.inputs),
        tuple((o.name, o.shape, str(o.dtype)) for o in outs),
    )
    name = closure_op_name("q38_w0::fill", key)
    typed = make_typed_step_wrapper(
        name.replace("::", "_"), fill.jax_fn(axis, ranks), n_in, n_out
    )
    pspec = PartitionSpec(axis)
    call = sharded_jax_callable(
        name.replace("q38_w0::", "q38_w0::call_"),
        typed,
        mesh=mesh,
        input_partition_specs=(pspec,) * n_in,
        output_partition_specs=(pspec,) * n_out,
    )

    @torch.library.custom_op(name, mutates_args=())
    def op(args: list[torch.Tensor]) -> list[torch.Tensor]:
        return list(call(*args))

    @op.register_fake
    def _(args):
        return [args[0].new_empty(o.shape, dtype=o.dtype) for o in outs]

    return op, name


def build_fold_op(fold, mesh, axis: str, ranks: int):
    """F (runner/w0_program.py ``FoldExport``) as one torch op over the EP mesh
    in ``build_program_op``'s form: its single argument the inputs in F's call
    order, every input and output the rank's block on dim 0. The pool is
    written by plain ref, as the step's program writes it."""
    from jax.sharding import PartitionSpec

    from vllm_torchtpu.kernels.closure_op_name import closure_op_name
    from vllm_torchtpu.megakernel_runtime.exported_bridge import (
        make_typed_step_wrapper,
        sharded_jax_callable,
    )

    outs = fold.outputs
    n_in, n_out = len(fold.inputs), len(outs)
    key = (
        mesh,
        axis,
        fold.key,
        tuple(fold.inputs),
        tuple((o.name, o.shape, str(o.dtype)) for o in outs),
    )
    name = closure_op_name("q38_w0::fold", key)
    typed = make_typed_step_wrapper(
        name.replace("::", "_"), fold.jax_fn(axis, ranks), n_in, n_out
    )
    pspec = PartitionSpec(axis)
    call = sharded_jax_callable(
        name.replace("q38_w0::", "q38_w0::call_"),
        typed,
        mesh=mesh,
        input_partition_specs=(pspec,) * n_in,
        output_partition_specs=(pspec,) * n_out,
    )

    @torch.library.custom_op(name, mutates_args=())
    def op(args: list[torch.Tensor]) -> list[torch.Tensor]:
        return list(call(*args))

    @op.register_fake
    def _(args):
        return [args[0].new_empty(o.shape, dtype=o.dtype) for o in outs]

    return op, name


@dataclasses.dataclass
class RingCounts:
    """A leg's spare-rows ring counts (note 1 section 4, 2b section 8's
    serving counts): served ring steps; folds a step (sum, largest); folds past
    a tile's open slots (sum, largest a step) and tiles whose guard was taken;
    steps with more than 3 taken tile guards; F runs, the requests they folded
    and the steps W0 left to stock with nothing to fold; of those F runs, the
    ones on steps the other program of a ``DualW0`` was picked for and their
    requests; ring
    steps whose read-offset update did not take the ring (each a lost depth)."""

    steps: int = 0
    folds: int = 0
    folds_max: int = 0
    past_open: int = 0
    past_open_max: int = 0
    tiles_taken: int = 0
    steps_over3: int = 0
    f_runs: int = 0
    f_rows: int = 0
    stock_clean: int = 0
    other_runs: int = 0
    other_rows: int = 0
    update_missed: int = 0

    def add_step(self, fold, n: int, rpt: int, open_slots: int) -> None:
        f = np.asarray(fold[:n]).tolist()
        tiles = [sum(f[t : t + rpt]) for t in range(0, n, rpt)]
        total = sum(tiles)
        past = sum(k - open_slots for k in tiles if k > open_slots)
        taken = sum(k > open_slots for k in tiles)
        self.steps += 1
        self.folds += total
        self.folds_max = max(self.folds_max, total)
        self.past_open += past
        self.past_open_max = max(self.past_open_max, past)
        self.tiles_taken += taken
        self.steps_over3 += taken > 3

    def line(self, viol: int | None) -> str:
        per = max(self.steps, 1)
        return (
            f"ring steps {self.steps}; folds a step mean {self.folds / per:.3f} "
            f"largest {self.folds_max}; past the open slots a step mean "
            f"{self.past_open / per:.4f} largest {self.past_open_max} (note 1: a "
            f"mean above 0.5 goes to the lead); taken tile guards {self.tiles_taken}, "
            f"steps with more than 3 {self.steps_over3}; F runs {self.f_runs} "
            f"({self.f_rows} requests folded; on steps the other program was picked "
            f"for {self.other_runs} runs, {self.other_rows} requests), stock steps "
            f"with no ring to fold {self.stock_clean}; range check (P8) rows outside [c, 4c] "
            f"{'unread' if viol is None else viol}; ring updates missed "
            f"{self.update_missed}"
        )


# Shadow and read-back programs ------------------------------------------------


def _named(fn, name: str):
    import types

    code = fn.__code__.replace(co_name=name)
    return types.FunctionType(
        code, fn.__globals__, name, fn.__defaults__, fn.__closure__
    )


def hbm_info(device: Any) -> tuple[int, int] | None:
    """(used, limit) bytes of the device's HBM, None where the backend does
    not report it (observability only)."""
    try:
        free, limit = torch.accelerator.get_memory_info(device)
    except Exception:  # noqa: BLE001 - a log line, never the serving path
        return None
    return int(limit) - int(free), int(limit)


def hbm_free(device: Any) -> int | None:
    info = hbm_info(device)
    return None if info is None else info[1] - info[0]


def pool_op_donates(local) -> tuple[int, ...] | None:
    """The arguments a pool kernel writes in place (its input_output_aliases),
    donated so that the call and its ``copy_`` writeback update them in place:
    an operand written but not donated is copied whole on every call (the
    pool is 54 GiB a rank at the served size; resource gate B j-23ffe166:
    the swap's HBM temporaries 110.19G of 94.74G). None for a kernel that
    writes no operand."""
    from vllm_torchtpu.kernels import q38_w0_pool as kp

    return {
        kp.gather_spans_local: (1,),
        kp.swap_spans_local: (0, 1),
        kp.copy_spans_local: (0,),
    }.get(local)


def _compile(fn, name: str):
    """A torch.compile'd function with its own code object (so its own
    dynamo cache) and no guards; called only at its warm-up shapes."""
    return torch.compile(
        _named(fn, name),
        backend="tpu",
        fullgraph=True,
        dynamic=False,
        options=w0_standin._no_guards(),
    )


def gdn_spans(pages: torch.Tensor, live: torch.Tensor) -> torch.Tensor:
    """Write-set spans of the GDN class: (layer, request) pages of live
    requests, -1 elsewhere, flattened layer-major."""
    req = torch.arange(pages.shape[1], dtype=torch.int32, device=pages.device)
    return torch.where((req < live)[None, :], pages, -1).reshape(-1)


def untouched_sample(
    table: torch.Tensor,
    ctx: torch.Tensor,
    live: torch.Tensor,
    *,
    requests: int,
    entry_tokens: int,
    k: int,
) -> torch.Tensor:
    """Page 0 and ``k`` main-KV pages the step does not write: entries of
    live requests' block tables wholly before the window's entry (``ctx //
    entry_tokens``), picked in a fixed hashed order; -1 where there are
    fewer."""
    t = table.reshape(requests, -1).to(torch.int32)
    cols = torch.arange(t.shape[1], dtype=torch.int32, device=t.device)
    reqs = torch.arange(requests, dtype=torch.int32, device=t.device)
    past = (cols[None, :] < (ctx[:requests] // entry_tokens)[:, None]) & (reqs < live)[
        :, None
    ]
    flat = t.reshape(-1)
    idx = torch.arange(flat.shape[0], dtype=torch.int64, device=t.device)
    score = torch.where(
        past.reshape(-1), (idx * 2654435761) % 2147483647, torch.full_like(idx, 2**40)
    )
    order = torch.topk(score, k, largest=False).indices
    picked = torch.where(score[order] < 2**40, flat[order], -1)
    return torch.cat(
        [torch.zeros(1, dtype=torch.int32, device=t.device), picked.to(torch.int32)]
    )


def ple_spans(
    ckpt: torch.Tensor,
    live: torch.Tensor,
    first: torch.Tensor,
    requests: int,
    window: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The PLE checkpoint class's spans of a step, one a (request slot,
    verify position, history row), flattened in that order: page
    ``ckpt[q, j]`` and first row ``first[w]`` (the rank's stream's rows of
    history row w) for a live request's positive page, page -1 elsewhere (a
    page <= 0 is written by nobody)."""
    pages = ckpt[:requests, :window].to(torch.int32)
    pages = torch.nn.functional.pad(
        pages, (0, window - pages.shape[1], 0, requests - pages.shape[0])
    )
    req = torch.arange(requests, dtype=torch.int32, device=pages.device)[:, None]
    pages = torch.where((req < live) & (pages > 0), pages, -1)
    h = first.shape[0]
    pages = pages[:, :, None].expand(requests, window, h).reshape(-1)
    rows = first[None, None, :].expand(requests, window, h).reshape(-1)
    return pages, torch.where(pages >= 0, rows, 0)


def save_body(
    gather,
    pool,
    buf,
    indices,
    read_offsets,
    context_lens,
    positions,
    valid_tokens,
    *,
    window: int,
    requests: int,
):
    """Shadow step, before the step model: the write set's spans (the GDN
    pages of live requests, from the same fill the step model runs) copied
    into ``buf``; returns the span pages (-1 unused)."""
    t = w0_tables.fill_tables(
        gdn_state_indices=indices,
        read_offsets=read_offsets,
        context_lens=context_lens,
        positions=positions,
        valid_tokens=valid_tokens,
        window=window,
        requests=requests,
    )
    pages = gdn_spans(t["gdn_page"], t["live"])
    buf.copy_(gather(pool, buf, pages, torch.zeros_like(pages)))
    return pages


def swap_body(swap, pool, buf, pages):
    """Shadow step, after the step model: the program's bytes into ``buf``,
    the saved bytes back into the pool."""
    new_pool, new_buf = swap(pool, buf, pages, torch.zeros_like(pages))
    pool.copy_(new_pool)
    buf.copy_(new_buf)
    return pages[:1]


@dataclasses.dataclass
class KvSave:
    """The shadow steps' save set of the paired KV class: its source, its
    save buffer (one token row a span) and its gather, swap and byte-plane
    compare programs."""

    cls: Any
    source: w0_tables.KvSource
    buf: Any
    save: Any = None
    swap: Any = None
    compare: Any = None


# The compressed-key class's spans (runner/w0_tables.py ``KeySource``) and
# how each of a span's rows is compared (kind, words from 0): a key block's 8
# pair rows, words [0, CK_LANES) as bf16 halves (the rest unwritten); a raw
# ring's rows 0-1, the bf16 raw keys over the whole row, and row 2 the tags,
# exact over the whole row.
KEY_PARTS = (
    ("keys", w0_tables.KEY_BLOCK_ROWS, (("bf16", w0_tables.CK_LANES),) * 8),
    ("rings", w0_tables.RING_ROWS, (("bf16", 256), ("bf16", 256), ("int", 256))),
)


@dataclasses.dataclass
class SpanSave:
    """One part of a class's save set: rows a span, how each row is compared
    (``KEY_PARTS``), its save buffer and its gather, swap and compare
    programs."""

    name: str
    span_rows: int
    row_spec: tuple
    buf: Any
    save: Any = None
    swap: Any = None
    compare: Any = None


@dataclasses.dataclass
class KeySave:
    """The shadow steps' save set of the compressed-key class: its source
    and its parts (key blocks, raw rings) in ``KEY_PARTS`` order."""

    cls: Any
    source: w0_tables.KeySource
    parts: tuple[SpanSave, ...]


def disjoint_spans(
    gdn_pages: np.ndarray,
    kv_pages: np.ndarray,
    kv_rows: np.ndarray,
    more: Sequence[tuple[str, np.ndarray, np.ndarray, int]] = (),
) -> str:
    """Why a shadow step's spans cannot be saved and restored, or "": a GDN
    page twice, a row of the KV spans or of ``more`` ((name, pages, first
    rows, rows a span) of the other classes) saved twice, or such a row on a
    GDN page."""
    g = gdn_pages[gdn_pages >= 0]
    if len(np.unique(g)) != len(g):
        return f"{len(g)} GDN spans hold duplicate pages"
    sets = [("KV", kv_pages, kv_rows, 1), *more]
    rows, names = [], []
    for name, pages, first, n in sets:
        used = pages >= 0
        r = pages[used].astype(np.int64)[:, None] * SAVE_ROWS + first[used][:, None]
        rows.append((r + np.arange(n)[None, :]).reshape(-1))
        names.append(name)
        if np.intersect1d(g, pages[used]).size:
            return f"a {name} row lies on a GDN page"
        if len(np.unique(rows[-1])) != rows[-1].size:
            return f"{int(used.sum())} {name} spans hold duplicate rows"
    every = np.concatenate(rows) if rows else np.zeros(0, np.int64)
    if len(np.unique(every)) != every.size:
        return f"spans of {names} share rows"
    return ""


def check_serve_form(program, host_pack) -> tuple:
    """Refuses serve mode on a program whose steps a served step cannot run
    as the serve design has it: one taking host-filled operands (a served
    step builds no host table; the device fill, Flash Ruling 211 L974), or
    one whose fill spec carries no Compare capacity constants (the core's
    check, L975). Returns the core's capacity description."""
    if host_pack is not None:
        raise RuntimeError(
            f"{ENV}=serve refused: the program takes {len(host_pack.entries)} "
            "host-filled operands; a served step fills its tables on the device"
        )
    fill = program.fill or {}
    consts = {
        c: ((fill.get("qsa") or {}).get(c) or {}).get("capacity")
        for c in program.qsa_kinds
    }
    if not consts or not all(consts.values()):
        raise RuntimeError(
            f"{ENV}=serve refused: the fill spec carries no capacity constants "
            f"for QSA kinds {sorted(consts)} (the core's capacity check)"
        )
    return ("compare", program.conf.root, consts)


def marker_paths(key: str) -> list[str]:
    """The markers of program ``key`` under ``VLLM_TPU_W0_MARKER_DIR``."""
    import glob

    root = envs.VLLM_TPU_W0_MARKER_DIR
    return sorted(glob.glob(os.path.join(root, f"w0-marker-{key}-r*.json")))


def parse_fault(raw: str) -> tuple[int, str, int]:
    """``VLLM_TPU_W0_PLANT_FAULT``: ``<rank>:<class>:<served step>``."""
    rank, cls, step = raw.split(":")
    if cls not in FAULT_CLASSES or int(step) <= 0:
        raise ValueError(
            f"VLLM_TPU_W0_PLANT_FAULT {raw!r}: expected <rank>:<class>:<served "
            f"step>, class one of {FAULT_CLASSES}, step from 1"
        )
    return int(rank), cls, int(step)


@dataclasses.dataclass
class ReportState:
    """Rank 0's report on one step: taken on the main thread when its tokens
    are sampled (``W0.take_report``), finished on the output thread once the
    summary's copy, issued with the tokens' copy, has landed."""

    w0: Any
    seq: int | None
    ran: bool
    armed: bool
    summary: Any = None
    # {program request slots: the core's capacity description}.
    capacity: dict | None = None
    summary_cpu: Any = None
    # Why every rank left the flagged step to stock with W0 kept on.
    declined: str | None = None
    # The served step's (live requests, largest context), None for another.
    live: tuple | None = None

    def start_copy(self) -> None:
        if self.summary is not None:
            self.summary_cpu = self.summary.to("cpu", non_blocking=True)
            self.summary = None

    def finish(self):
        from vllm_torchtpu.core.w0_core import W0Report

        if self.summary is not None:
            self.summary_cpu = self.summary.cpu()
        faults, lines = {}, []
        if self.summary_cpu is not None:
            rows = np.asarray(self.summary_cpu).reshape(-1, SUMMARY_LANES)
            faults, lines = self.w0.summary_faults(self.seq, rows, live=self.live)
        for line in lines:
            logger.warning("q38 W0 %s", line)
        return W0Report(
            self.seq,
            self.ran,
            self.armed,
            faults,
            tuple(lines),
            self.capacity,
            self.declined,
        )


@dataclasses.dataclass
class Pending:
    kind: str
    reason: str | None
    num_reqs: int
    phase: str
    ctx: list[int]
    req_ids: tuple = ()
    # A shadow step's previous-step rejected drafts subtracted from each
    # request's context (``W0._true_context``), empty where none was.
    rejected: tuple = ()
    # A shadow step's device fill compare (``W0._fill_check``) as its gate 3
    # line reads it; "" for a program without a device fill.
    fill: str = ""
    # Serve mode: the core's flag on the step's scheduler output, None or
    # ("serve" | "shadow", sequence number) (core/w0_core.py).
    flag: tuple | None = None
    # A ring program's host operand for an eligible step (int32 [3, requests],
    # ``w0_tables.ring_operand``), None otherwise.
    ring: Any = None


@dataclasses.dataclass
class ShadowPrep:
    """A shadow step's work before entry (``W0._shadow_prepare``): the GDN
    fill inputs, the saved GDN span pages (device; ``gdn_pages`` the host's,
    layer-major over every request slot, -1 where unused), gate 4's sample
    and before-checksums, the host operands with their times and upload, and
    the KV and key spans (host, and device: ``key_dev`` (part, pages, first
    rows, the indices of the spans used, layers) a key part) whose bytes
    the buffers hold."""

    indices: list
    read: Any
    pages: Any
    gdn_pages: np.ndarray
    rb_pages: Any
    rb_before: Any
    arrays: Any
    host_span: tuple[int, int]
    host_pack: Any
    pack_span: tuple[int, int]
    kv_pages: np.ndarray
    kv_rows: np.ndarray
    kv_pages_d: Any
    kv_rows_d: Any
    key_dev: list
    # (part, pages, first rows, layers) a key part, on the host.
    key_spans: list
    # Non-finite f32 words in each GDN region of span 0 (the program's first
    # GDN layer, request 0) as the step reads it, before the dry run.
    gdn0: tuple[int, ...] = ()
    # The wait for the previous step's rejected-draft counts (``_true_context``),
    # None where there was none.
    reject_span: tuple[int, int] | None = None
    # The host builder at the true context (the device fill's oracle) and the
    # fill alone with its read-back, each timed; None without a device fill.
    oracle_span: tuple[int, int] | None = None
    fill_span: tuple[int, int] | None = None
    # A program from the token ids: the PLE checkpoint spans (device pages and
    # first rows) whose bytes the PLE buffer holds, and their pages on the
    # host; None and empty otherwise.
    ple_dev: tuple | None = None
    ple_pages: np.ndarray = dataclasses.field(
        default_factory=lambda: np.zeros(0, np.int32)
    )


class W0:
    """The object in the runner's megakernel slot."""

    takes_model_kwargs = True
    decides_steps = True
    # The model tags holding the program, whose failed compile the compiling
    # rank publishes to its peers (set at bind, ``_build_programs``).
    failure_tags: tuple[str, ...] = ()
    # HBM the operand bind took (bytes), None where the backend does not say.
    bind_bytes: int | None = None
    # Set on every rank by the agreement that kept every rank out of the
    # program for the process (Flash Ruling 208 L962); later steps go to stock
    # without agreeing again.
    entry_off: str | None = None
    # Entry agreements taken, and the last ``ENTRY_TIMES_KEPT`` ones' host
    # time (ns) where the TP group has more than one rank.
    entry_agreements: int = 0
    entry_ns: MutableSequence[int]
    # The scheduler runs ahead of the device (async scheduling): a step's host
    # contexts count every draft of the step before as accepted.
    async_spec: bool = False
    # The program's capacity check of a step's live contexts (set at bind,
    # ``Program.capacity``); None checks nothing.
    capacity_check: Any = None
    # The program's device fill exported alone (``Program.fill_export``), run
    # on shadow steps by ``fill_check_program``; None without one.
    fill_export: Any = None
    # The step operands laid from the forward context: (name, what, shape)
    # each (``forward_tables``).
    forward_ops: tuple = ()
    # Serve mode (core/w0_core.py decides the serving steps): the last flagged
    # step's sequence number and whether every rank ran the program on it, and
    # the gathered summary of the last served step (device), for rank 0's
    # report (``take_report``).
    last: tuple = (None, False)
    summary: Any = None
    # The program rank of each gathered summary row (``gather_summary``: TP
    # rank order).
    summary_order: tuple[int, ...] = ()
    # A serving shadow step's refusals after entry, held for the agreement at
    # its end (``_agree_shadow``); None outside one.
    late: list | None = None
    # This rank's planted served-step fault (the plant operand) and the served
    # step that carries it (``VLLM_TPU_W0_PLANT_FAULT``).
    fault: Any = None
    fault_step: int | None = None
    # (lane, bits by name) of the program's fill-over word in its meta words,
    # None without one.
    fill_over: tuple | None = None
    # ("compare", snapshot root, {QSA kind: constants}): the core's capacity
    # check, on rank 0's first serving report.
    capacity_desc: tuple | None = None
    capacity_sent: bool = False
    # The last served step's (live requests, largest context) for rank 0's
    # report (``take_report``), None after any other step.
    summary_live: tuple | None = None
    # ``VLLM_TPU_W0_LPT_SHARDS``: the request shards an eligible step's batch
    # is balanced over and the leg's counts (``w0_order.OrderCounts``); None
    # leaves the batch order as it stands.
    order: Any = None
    # The fewest live requests of a step W0 takes (``VLLM_TPU_W0_MIN_LIVE``).
    min_live: int = _MAX_REQS // 2 + 1
    # The spare-rows GDN ring (set at bind; ``spec.gdn_ring``): the ring's rule,
    # the host counters (P3), F's op over the EP mesh (P7), the range check's
    # device count (P8) and the leg's ring counts (``RingCounts``). None at m 1.
    ring: Any = None
    ring_c: Any = None
    fold_op: Any = None
    fold_static: dict = {}
    ring_groups_checked: bool = False
    ring_viol: Any = None
    ring_counts: Any = None
    # The program's request slots and rows (slots x the window: the token
    # bucket its steps run in), None for the runner's (``_bucket``), and the
    # model tag its step model compiles under (its stock, front and call
    # programs under the tag plus "_stock", "_front", "_call"). The programs
    # of ``DualW0`` state their own.
    slots: int | None = None
    rows: int | None = None
    tag: str = TAG
    # The program file (``VLLM_TPU_W0_PROGRAM`` for the one program).
    program_file: str = ""
    # "32-slot" or "64-slot" where the process serves two programs.
    label: str = ""
    # The operands of the program bound first in the process: equal packed
    # weights and bind operands are its tensors (``w0_operands.bind``).
    share: Any = None
    # The operand guard's state (``w0_guard``, made at its first step) and
    # why every rank left the last flagged step to stock with W0 kept on.
    guard: Any = None
    declined: str | None = None
    # A program from the token ids (``Binding.token_form``), its ex.fin entry
    # lane and the shadow steps' PLE checkpoint save set (``PleSave``).
    token_form: bool = False
    fin_entry: int | None = None
    entry_role: str = "rowfinite"
    ple: Any = None
    # The cut key's drafts part (runner/w0_drafts.py ``DraftsProgram``), its
    # bound operands and op, None without one; the served step whose drafts
    # it makes (part 0's streams and sink rows, the step's contexts, padding
    # mask and the MTP layer's block-table rows), set by a served step and
    # taken by ``propose_drafts`` in the same step.
    drafts: Any = None
    served_step: tuple | None = None
    drafts_calls: int = 0
    # The drafts calls' summed audit counts (w0_drafts.AUDIT) on the device,
    # and the bounds and meta lanes they are audited against.
    drafts_audit: Any = None
    drafts_pool_pages: int = 0
    drafts_vocab: int = 0
    drafts_marker: tuple | None = None
    drafts_fill_over: tuple | None = None
    drafts_span_clamp: int | None = None
    # The target layers' block tables of the served step (w0_tables
    # OwnerTables.tensors), taken by propose_drafts with served_step; the
    # page size of the part's writes; the calls kept from the part by the
    # page check, by reason.
    owners: Any = None
    served_targets: dict | None = None
    drafts_page: int = 0
    drafts_guarded: dict | None = None
    # ``VLLM_TPU_W0_DRAFTS_PAGE_GUARD`` at bind.
    drafts_page_guard: bool = False
    # The program's sink rows go to a buffer nobody reads (no shared selection).
    private_sink: bool = False

    @property
    def reports(self) -> bool:
        """Whether rank 0 reports each step to the core (serve mode)."""
        return self.mode == "serve"

    def __init__(
        self,
        runner: Any,
        *,
        slots: int | None = None,
        program_file: str | None = None,
        tag: str = TAG,
        min_live: Any = None,
        label: str = "",
    ) -> None:
        """``min_live``: a function giving the fewest live requests
        (``w0_core.min_live_of`` when None), raising ValueError on a bad
        knob."""
        mode, schedule = mode_and_schedule()
        self.mode = mode
        self.slots = slots
        self.rows = None if slots is None else slots * (_K + 1)
        self.tag = tag
        self.label = label
        self.program_file = (
            envs.VLLM_TPU_W0_PROGRAM if program_file is None else program_file
        )
        self.schedule = schedule
        self.k = _K
        self.active = False
        self.pending: Pending | None = None
        self.counts: dict[str, dict[str, int]] = {"warmup": {}, "serving": {}}
        self.eligible = {"warmup": 0, "serving": 0}
        self.served = 0
        self.shadows = 0
        self.verdicts: list[tuple[int, bool, bool]] = []
        self.hash_state = "unchecked"
        self.tp: Any = None
        self.kv: KvSave | None = None
        self.keys: KeySave | None = None
        self.mesh_order: tuple[int, ...] = ()
        self.watch = w0_check.StepWatch(dry_bound_ms=envs.VLLM_TPU_W0_DRY_BOUND_MS)
        # Serving read-backs (gate 4) by verdict: {True: passed, False: failed}.
        self.readbacks = {True: 0, False: 0}
        # Refusals at or after arm by class (Flash Ruling 193 L902), and under
        # ``strict`` the first one's message.
        self.refusals: dict[str, int] = {}
        self.strict_error: str | None = None
        self.times = w0_check.ProgramTimes()
        # Roles of the step model's outputs past the rows and the sink.
        self.other_roles: list[str] = []
        self.program_steps = 0
        # (phase, reason) once W0 failed before arm (Flash Ruling 194 L904):
        # every hook is then inert and stock serves every step.
        self.not_loaded: tuple[str, str] | None = None
        self.entry_ns = collections.deque(maxlen=ENTRY_TIMES_KEPT)
        atexit.register(self.log_counts, "exit")
        spec = runner.speculative_config
        why = []
        if envs.VLLM_TPU_W0_STANDIN:
            why.append("VLLM_TPU_W0_STANDIN is set too")
        if spec is None or spec.method != "mtp" or spec.num_speculative_tokens != _K:
            why.append(f"speculative config {spec!r}: needs MTP with K={_K}")
        # The engine may hold more requests than the program's slots: a step
        # of more live requests than the slots is stock's (``classify``), in
        # its own bucket.
        slots, rows = self._slots(runner), self._rows(runner)
        if int(runner.max_num_reqs) < slots:
            why.append(
                f"max_num_reqs {runner.max_num_reqs} < the program's {slots} "
                "request slots"
            )
        if rows != int(runner.max_num_tokens) and rows not in [
            int(t) for t in runner.num_tokens_paddings
        ]:
            why.append(
                f"no {rows}-token bucket for the program's steps in "
                f"{list(runner.num_tokens_paddings)}"
            )
        if runner._dp_lockstep_enabled():
            why.append("DP lockstep (the token bucket hook is the DP bucket)")
        if runner.parallel_config.pipeline_parallel_size != 1:
            why.append("pipeline parallel")
        from vllm_torchtpu.core.w0_core import min_live_of

        try:
            self.min_live = (min_live or min_live_of)()
        except ValueError as e:
            why.append(str(e))
        parts = int(envs.VLLM_TPU_W0_LPT_SHARDS)
        if parts:
            slots = self._slots(runner)
            if parts < 2 or slots % parts:
                why.append(
                    f"VLLM_TPU_W0_LPT_SHARDS={parts}: not 2 or more shards that "
                    f"divide the program's {slots} request slots"
                )
            else:
                from vllm_torchtpu.runner import w0_order

                self.order = w0_order.OrderCounts(parts)
        if why:
            msg = f"{ENV}={envs.VLLM_TPU_W0!r} set but W0 cannot arm: {'; '.join(why)}"
            if self.schedule.strict:
                raise RuntimeError(msg)
            self._load_failed(
                "init", msg, "W0 allocated nothing on the device", _rank(None)
            )

    def _rows(self, runner) -> int:
        """The rows of the program's steps: its own, or the runner's token
        bucket."""
        return int(runner.max_num_tokens) if self.rows is None else int(self.rows)

    def _slots(self, runner) -> int:
        """The program's request slots: its own, or the runner's request
        count."""
        return int(runner.max_num_reqs) if self.slots is None else int(self.slots)

    # Arming -------------------------------------------------------------------

    def _binding(self, runner):
        from vllm_torchtpu.runner.w0_interface import Binding

        t = runner.model_config.hf_text_config
        sink_owner = self.sink_owner
        return Binding(
            rows=self._rows(runner),
            requests=self._slots(runner),
            window=self.k + 1,
            hidden=int(t.hidden_size),
            hc=int(t.hc_count),
            num_layers=int(t.num_hidden_layers),
            layer_types=tuple(t.layer_types[: int(t.num_hidden_layers)]),
            ratio=int(sink_owner.compress_ratio),
            token_topk=int(sink_owner.token_topk),
            tp=int(self.tp.world_size),
            sink_rows=int(self.sink.shape[0]),
            pool_pages=int(self.pool.shape[0]),
            start_layer=self._start_layer(),
        )

    def _start_layer(self) -> int:
        """The program's first layer: its program file's ``start_layer``, 1
        for the test double."""
        if not self.program_file:
            return FIRST_LAYER
        from vllm_torchtpu.runner.w0_program import start_layer_of

        return start_layer_of(self.program_file)

    def engine_tensor(self, what: str) -> torch.Tensor | None:
        """The engine tensor a program operand read in place names: the
        embedding share, layer 1's PLE storage table, its FP8 scale."""
        backbone = self._runner.model.model
        ple = backbone.layers[FIRST_LAYER].ple
        if what == "model.embed_tokens.weight":
            return backbone.embed_tokens.weight
        if what == f"model.layers.{FIRST_LAYER}.ple":
            return ple.storage.table
        if what == "ple_scale":
            return ple.storage.get_parameter("weight_scale")
        return None

    def bind_and_warmup(self, runner: Any) -> None:
        """Program, operands, op, step model, stock program and the shadow
        programs (capture_model, before the precompile). A failure here, before
        arm, on any rank leaves W0 not loaded on every rank, the ranks agreeing
        on it before any arms (Flash Ruling 208 L962), and stock serving unless
        ``strict`` (Flash Ruling 194 L904, ``_load_failed``)."""
        if self.not_loaded is not None:
            return
        saved = dict(self.__dict__)
        free_start = hbm_free(runner.device)
        err = None
        try:
            self._bind_and_warmup(runner)
        except Exception as e:
            err = e
        cls = None if err is None else self.__dict__.get("_load_phase", "bind")
        tp = self.__dict__.get("tp")
        failed = self._agree_load(tp, cls)
        if not failed:
            return
        if err is None:
            cls = "other_rank"
            why = (
                f"the bind failed on rank(s) {failed} (rank: phase); W0 loads on "
                "every rank or on none"
            )
            if self.schedule.strict:
                raise RuntimeError(f"{ENV} strict, refusal load:{cls}: {why}")
        else:
            if self.schedule.strict:
                raise err
            why = f"{type(err).__name__}: {err}"
            traceback.clear_frames(err.__traceback__)
            err = None
        # Every reference the bind took is dropped (the state before it put
        # back) before the HBM is read, so what W0 still holds is stated.
        self.__dict__.clear()
        self.__dict__.update(saved)
        self.tp = tp
        gc.collect()
        free_now = hbm_free(runner.device)
        held = (
            "HBM not reported"
            if free_start is None or free_now is None
            else f"W0 still holds {(free_start - free_now) / 2**30:.2f} GiB of HBM "
            f"(free {free_start / 2**30:.2f} GiB before the bind, "
            f"{free_now / 2**30:.2f} GiB now)"
        )
        self._load_failed(cls, why, held, _rank(tp))

    def _agree_load(self, tp: Any, cls: str | None) -> dict[int, str]:
        """The ranks whose bind failed, with the phase, the same on every rank
        (an all-gather over the TP CPU group; this rank alone without a TP
        group of more than one rank)."""
        if tp is None or int(tp.world_size) == 1:
            return {} if cls is None else {_rank(tp): cls}
        got = w0_check.gather_strings(
            cls or "", group=tp.cpu_group, world=int(tp.world_size)
        )
        return {r: c for r, c in enumerate(got) if c}

    def _load_failed(self, cls: str, why: str, held: str, rank: int) -> None:
        """W0 not loaded (``cls`` the phase that failed): counted, logged once,
        and inert for the process, so every step is stock's."""
        self.not_loaded = (cls, why)
        self.refusals[f"load:{cls}"] = self.refusals.get(f"load:{cls}", 0) + 1
        self.watch.disarm_for(f"not loaded ({cls}): {why}")
        self.active = False
        logger.error(
            "q38 W0 NOT LOADED (%s, rank %d): %s; stock serves every step; %s",
            cls,
            rank,
            why,
            held,
        )

    def _bind_and_warmup(self, runner: Any) -> None:
        from vllm.distributed import get_tp_group

        from vllm_torchtpu.distributed.ep_mesh import (
            EP_AXIS_NAME,
            build_ep_mesh,
            get_ep_group,
        )
        from vllm_torchtpu.models.vllm.qwen4_exp.pool_layout import main_kv_dcp
        from vllm_torchtpu.runner import w0_interface, w0_operands

        self._load_phase = "mesh"
        tp = get_tp_group()
        self.tp = tp
        ep = get_ep_group()
        if ep is None or sorted(int(r) for r in ep.ranks) != sorted(
            int(r) for r in tp.ranks
        ):
            raise RuntimeError(
                f"{ENV}: the EP group is not the TP group "
                "(the op runs over the EP mesh)"
            )
        mesh = build_ep_mesh()
        if mesh is None or mesh.shape[EP_AXIS_NAME] != int(tp.world_size):
            raise RuntimeError(
                f"{ENV}: EP mesh {None if mesh is None else dict(mesh.shape)}"
            )
        from vllm_torchtpu.distributed.ep_mesh import ep_mesh_index, ep_rank_order

        self.mesh_order = tuple(int(r) for r in ep_rank_order())
        check_placement(self.mesh_order, int(tp.rank_in_group), ep_mesh_index())
        self.layout = mesh_layout(mesh, self.mesh_order)
        self.tp, self.mesh, self.axis = tp, mesh, EP_AXIS_NAME
        # The served steps' host record for a stall (on with the watchdog).
        w0_ring.install(int(tp.rank_in_group))
        self._runner = runner
        self.async_spec = bool(
            runner.scheduler_config.async_scheduling and runner.speculative_config
        )
        self._load_phase = "spec"
        backbone = runner.model.model
        layers = backbone.layers
        if layers[0].ple is not None or layers[FIRST_LAYER].ple is None:
            raise RuntimeError(
                f"{ENV}: needs the PLE on layer {FIRST_LAYER} and not on layer 0"
            )
        if any(layers[i].ple is not None for i in range(FIRST_LAYER + 1, len(layers))):
            raise RuntimeError(f"{ENV}: a PLE past layer {FIRST_LAYER}")
        if backbone.host_ple_index not in (None, FIRST_LAYER):
            raise RuntimeError(f"{ENV}: host PLE on layer {backbone.host_ple_index}")
        if (
            len(backbone.stage) != len(layers)
            or not backbone.first_stage
            or not backbone.last_stage
        ):
            raise RuntimeError(f"{ENV}: needs every layer in one stage")
        require_split_keys(layers)
        # Without VLLM_TPU_QSA_DRAFT_SHARED_SELECTION the step writes the
        # program's sink rows into a private buffer nobody reads.
        self.sink_owner, self.sink, self.private_sink = w0_standin.selection_sink(
            runner.model, self._rows(runner), env=ENV
        )
        self.pool = max(runner.kv_caches, key=lambda t: t.numel())
        if self.pool.dtype != torch.float8_e4m3fn or tuple(self.pool.shape[1:]) != (
            512,
            1,
            4,
            256,
        ):
            raise RuntimeError(
                f"{ENV}: pool {tuple(self.pool.shape)} {self.pool.dtype} is not "
                "f8e4m3fn [pages, 512, 1, 4, 256]"
            )
        from vllm_torchtpu.models.vllm.qwen4_exp.pd_staging import gdn_geometry

        # Served's GDN page geometry at this TP (one 1 KiB token row a word row).
        geo = gdn_geometry(runner.vllm_config, int(tp.world_size), 1024)
        ssm_rows, conv_rows = int(geo.ssm_tokens), int(geo.conv_tokens)
        binding = self._binding(runner)
        self._load_phase = "load"
        program = w0_interface.load_program(
            binding,
            page_rows=512,
            ssm_rows=ssm_rows,
            conv_rows=conv_rows,
            mesh=mesh,
            axis=self.axis,
            program_file=self.program_file,
            mesh_order=self.mesh_order,
        )
        pspec = program.spec
        self._load_phase = "marker"
        self.check_markers(pspec.export_key)
        self._load_phase = "mesh"
        check_mesh_order(self.mesh_order, program.rank_order)
        self.watch.refusal = program.cap_refusal
        self.watch.fin_live = program.fin_live
        self.watch.timeout_lane = program.timeout_lane
        self.watch.marker = program.marker
        self.watch.meta_rows = int(binding.rows)
        self.watch.fill_over = program.fill_over
        self.watch.span_clamp = getattr(program, "span_clamp", None)
        self.capacity_check = program.capacity
        from vllm_torchtpu.runner.w0_program import (
            check_live_tables,
            check_real_chip_arm,
            fake_plugin,
        )

        self._load_phase = "real_chip_arm"
        check_real_chip_arm(program, fake_plugin())
        self._load_phase = "live_tables"
        check_live_tables(program, fake_plugin())
        self._load_phase = "bind"
        if self.watch.dead:
            raise RuntimeError(
                f"{ENV}: a device error in an earlier W0 call: W0 is not armed again "
                "in this process"
            )
        if int(tp.rank_in_group) == 0:
            stored = program.stored_layout
            diff = layout_differences(self.layout, stored)
            logger.info(
                "q38 W0 layout (live process): %s; the stored module's bench layout: "
                "%s; %s",
                layout_line(self.layout),
                layout_line(stored) if stored is not None else "not recorded",
                "; ".join(diff) + " (timing comparisons with the bench void, values "
                "stand)"
                if diff
                else "rank-to-device and mesh order equal",
            )
        self._load_phase = "mesh"
        check_walk_order(self.mode, pspec.walk_order, self.mesh_order)
        self._load_phase = "spec"
        self.token_form = binding.token_form
        ple_rows = self._token_form(backbone, program) if self.token_form else None
        gdn_class = check_spec(
            pspec,
            binding,
            ssm_rows,
            conv_rows,
            self.mode,
            program.kv_source,
            program.key_source,
            ple_rows,
        )
        check_ring(pspec, program, self.mode, self.schedule)
        self.program = program
        device = runner.device
        from vllm_torchtpu.runner.w0_weights import EngineTensors

        tensors = EngineTensors(runner.model, tp)
        qsa0 = layers[binding.qsa_layers[0]].self_attn
        self.main_cache_name = qsa0.main_cache_name
        attns = [layers[i].self_attn for i in binding.qsa_layers]
        self.owners = w0_tables.owner_tables(attns)
        text = runner.model_config.hf_text_config
        self.kv_scales, self.rope_rows = w0_tables.qsa_constants(
            attns, int(attns[0].head_dim * text.partial_rotary_factor)
        )
        self.fill_export = program.fill_export
        self.forward_ops = tuple(
            (o.name, o.what, tuple(o.shape))
            for o in pspec.operands
            if o.fill == w0_interface.FILL_FORWARD
        )
        # The rotary positions the fill's bind operand holds, which the
        # oracle's builder takes too.
        self.fill_positions = next(
            (
                2 * int(o.shape[0])
                for o in pspec.operands
                if o.role == "bind" and o.what == "rope"
            ),
            None,
        )
        free_before = hbm_free(device)
        self._load_phase = "bind"
        self.ops = w0_operands.bind(
            program,
            runner.model,
            device,
            self.pool,
            self.sink,
            rank=int(tp.rank_in_group),
            tensors=tensors,
            constants=(self.kv_scales, self.rope_rows),
            share=self.share,
            engine_tensor=self.engine_tensor,
            private_sink=self.private_sink,
        )
        free_after = hbm_free(device)
        if free_before is not None and free_after is not None:
            self.bind_bytes = free_before - free_after
            logger.info(
                "q38 W0 HBM at bind (rank %d): free %.2f GiB before, %.2f GiB after; "
                "the bind holds %.2f GiB%s",
                int(tp.rank_in_group),
                free_before / 2**30,
                free_after / 2**30,
                (free_before - free_after) / 2**30,
                f" ({self.label} program)" if self.label else "",
            )
        self.weights_info = tensors.info()
        self._load_phase = "drafts"
        self._bind_drafts(runner, program, device, tp)
        self._load_phase = "bind"
        self.other_roles = [
            o.role
            for o in pspec.outputs
            if o.role not in ("out_streams", "out_mixed", "sink")
        ]
        missing = [r for r in ("meta", "rowfinite") if r not in self.other_roles]
        if missing and int(tp.rank_in_group) == 0:
            logger.warning(
                "q38 W0: the program declares no %s output; the over-cap flag "
                "(L615) and the rowfinite count (L616) are not read until it does",
                missing,
            )
        host = pspec.filled(w0_interface.FILL_HOST)
        self.host_pack = w0_tables.HostPack(host) if host else None
        # The fill-over word, parsed by the program from its sidecar's
        # meta_caps (stage 2's ``Program.fill_over``; absent before it).
        self.fill_over = getattr(program, "fill_over", None)
        if self.mode == "serve":
            self._load_phase = "serve"
            self.capacity_desc = check_serve_form(program, self.host_pack)
            self._load_phase = "bind"
        self.gdn_prefixes = [layers[i].linear_attn.prefix for i in binding.gdn_layers]
        self.entry_tokens = max(1, main_kv_dcp()) * 512
        self.binding = binding
        self.program_op, self.op_name = build_program_op(program, mesh, self.axis)
        if pspec.gdn_ring is not None:
            self._load_phase = "ring"
            self._bind_ring(program, layers, binding, device)
            self._load_phase = "bind"
        # Plant operands by kind (w0_tables.PLANT_*): request 0, the first GDN
        # layer of the program, request 1 as the address plant's other page.
        # The stale-page plant is a pool copy before the step (no operand).
        self.plants = {
            kind: w0_standin._upload_i32(v, device)
            for kind, v in (
                (None, [w0_tables.PLANT_NONE, 0, 0, 0]),
                ("operand", [w0_tables.PLANT_OPERAND, 0, 0, 0]),
                ("table", [w0_tables.PLANT_TABLE, 0, 0, 0]),
                ("address", [w0_tables.PLANT_ADDRESS, 0, 0, 1]),
                ("missing", [w0_tables.PLANT_MISSING, 0, 0, 0]),
            )
        }
        self.plants["stale"] = self.plants[None]
        self.plant_off = self.plants[None]
        self.summary_order = tuple(range(int(tp.world_size)))
        self.fault, self.fault_step = self.fault_plant(int(tp.rank_in_group), device)
        # The sink buffer of shadow steps: the step model writes the program's
        # sink rows there, never into the engine's sink, which the stock
        # program writes on those steps. Allocation only; nothing reads it.
        self.shadow_sink = torch.empty_like(self.sink)
        self.gdn_class = gdn_class
        n_spans = len(binding.gdn_layers) * binding.requests
        # Whole pages from row 0 (a superset of the class's rows, every copy
        # tile-aligned). Allocation only: the gather fills every used span.
        self.save_buf = torch.empty(
            (n_spans, SAVE_ROWS, 256), dtype=torch.int32, device=device
        )
        # Page 0 (the null block) as words before a shadow step's dry run and
        # after it, for the page-0 line (``_log_page0``). Allocation only.
        self.page0_bufs = tuple(
            torch.empty((1, SAVE_ROWS, 256), dtype=torch.int32, device=device)
            for _ in range(2)
        )
        self.page0_pages = torch.zeros((1,), dtype=torch.int32, device=device)
        if self.token_form:
            rows = self.ple_stream_rows
            n_ple = binding.requests * binding.window * len(self.ple_first)
            # One span a (request slot, verify position, history row): the
            # rank's stream's rows of that history row. Allocation only.
            self.ple = SpanSave(
                "ple",
                rows,
                (("bf16", 256),) * rows,
                torch.empty((n_ple, rows, 256), dtype=torch.int32, device=device),
            )
            self.ple_first_d = torch.tensor(
                self.ple_first, dtype=torch.int32, device=device
            )
        # The write sets' tables: operands, or the device fill's laid tables.
        laid = () if program.fill_export is None else program.fill_export.laid
        shapes = {o.name: o.shape for o in (*pspec.operands, *laid)}
        key_cls = [c for c in pspec.span_classes if c.name == "qsa_keys"]
        if key_cls:
            src = program.key_source
            cap = src.capacity(shapes)
            self.keys = KeySave(
                key_cls[0],
                src,
                tuple(
                    SpanSave(
                        name,
                        rows,
                        regions,
                        torch.empty((cap, rows, 256), dtype=torch.int32, device=device),
                    )
                    for name, rows, regions in KEY_PARTS
                ),
            )
        kv_cls = [c for c in pspec.span_classes if c.name == "qsa_kv"]
        if kv_cls:
            src = program.kv_source
            n_kv = int(np.prod(shapes[src.kvrow]))
            self.kv = KvSave(
                kv_cls[0],
                src,
                torch.empty((n_kv, 1, 256), dtype=torch.int32, device=device),
            )
        self._build_programs(runner)
        if self.schedule.pieces and int(tp.rank_in_group) == 0:
            logger.warning(
                "q38 W0 pieces=1: shadow steps run the front, the fill and the "
                "program call as programs of their own, timed apart; a second "
                "executable (%s) holds the program, so the one-executable check "
                "of resource gate B is for a run without this option",
                f"{self.tag}_call",
            )
        logger.info(
            "q38 W0 armed: mode %s, schedule %s; program %s (package %s, REV %s, "
            "export key %s, serve_ok %s, write form %s, GDN m %d); op %s over the "
            "EP mesh %s; operands by role %s; pool operands %s bound to the "
            "engine's pool; outputs %s; limits %s; HBM %s; weights %s; host pack "
            "%s; form %s; save buffer %d spans of %d rows (%.2f GiB), compared "
            "regions %s; "
            "pool %s; sink %s; GDN page rows: state %d, conv %d; counters' "
            "liveness %s; capacity %s (a step it refuses is stock's on every rank); "
            "QSA tables %s; live %d to %d requests%s",
            self.mode,
            dataclasses.asdict(self.schedule),
            type(program).__name__,
            pspec.package,
            pspec.rev,
            pspec.export_key,
            pspec.serve_ok,
            pspec.write_form,
            pspec.gdn_m,
            self.op_name,
            tuple(int(d.id) for d in mesh.devices.flat),
            {r: len(pspec.names(r)) for r in w0_interface.ROLES},
            sorted(self.ops.pools),
            [(o.name, o.role) for o in pspec.outputs],
            w0_operands.check_limits(self.ops),
            w0_operands.hbm_line(self.ops, runner.model),
            self.weights_info,
            None
            if self.host_pack is None
            else (len(self.host_pack.entries), self.host_pack.words),
            "from the token ids (layers 0-47; emb_tokens, ple_ids, in place "
            f"{sorted(self.ops.inplace)}, entry lane {self.fin_entry} of "
            f"{self.entry_role}, PLE "
            f"checkpoint spans {self.ple_stream_rows} rows at {self.ple_first})"
            if self.token_form
            else "from layer 1's streams",
            n_spans,
            SAVE_ROWS,
            self.save_buf.numel() * 4 / 2**30,
            gdn_class.regions,
            tuple(self.pool.shape),
            tuple(self.sink.shape),
            ssm_rows,
            conv_rows,
            "meta lanes 0-1 upper bounds, their lower bound at "
            f">= {self.watch.meta_floor_rows} judged rows"
            if program.marker is None
            else f"marker: meta row 0 lane {program.marker[0]} = {program.marker[1]} "
            "every step, and lanes 0-1 upper bounds",
            program.capacity_form,
            "from the host builder (one packed upload a step)"
            if program.fill_export is None
            else "filled on the device inside the step from "
            f"{[(n, w, s) for n, w, s in self.forward_ops]} laid from the forward "
            f"context and {sorted(self.ops.bound)} bound once; shadow steps run the "
            f"fill alone ({program.fill_export.key}) against the host builder at "
            "the true context; fill-over lane "
            + (
                "none"
                if program.fill_over is None
                else f"meta row 0 lane {program.fill_over[0]} bits "
                f"{program.fill_over[1]}"
            )
            + "; span-clamp lane "
            + (
                "none"
                if self.watch.span_clamp is None
                else f"meta row 0 lane {self.watch.span_clamp} (counted and logged, "
                "not refused)"
            ),
            self.min_live,
            binding.requests,
            f"; program {self.label}, {binding.rows} rows, model tag {self.tag}, "
            f"shared with the first program {list(self.ops.shared)}"
            if self.label
            else " (VLLM_TPU_W0_MIN_LIVE)",
        )

    def _bind_ring(self, program, layers, binding, device) -> None:
        """The spare-rows ring's state on this rank: its rule, the host counters,
        F's op and the range check's device count. Refused where a stock GDN
        layer before the program (layer 0) shares a read-offset group with a
        program layer: its word must stay plain r (P6)."""
        self.ring = program.spec.gdn_ring
        self.ring_c = w0_tables.RingCounter()
        self.ring_counts = RingCounts()
        self.ring_viol = torch.zeros(1, dtype=torch.int32, device=device)
        self.ring_host = collections.deque(maxlen=4)
        self.fold = program.fold_export
        self.fold_op, self.fold_name = build_fold_op(
            self.fold, self.mesh, self.axis, binding.tp
        )
        self.fold_shapes = {o.name: tuple(o.shape) for o in program.spec.operands}
        # F's own static pack, laid once (its store's, not the step's).
        self.fold_static = {}
        if self.fold.static is not None:
            pack = self.fold.static_pack(int(self.tp.rank_in_group))
            self.fold_static[self.fold.static[0]] = torch.from_numpy(pack).to(device)
        missing = [
            n
            for n in self.fold.inputs
            if n not in self.ops.pools
            and n not in self.fold_static
            and n not in self.fold_shapes
        ]
        if missing:
            raise RuntimeError(
                f"{ENV}: F takes {missing}, which the step does not bind"
            )
        self.stock_gdn_prefixes = [
            layers[i].linear_attn.prefix
            for i in range(FIRST_LAYER)
            if binding.layer_types[i] == "linear_attention"
        ]
        if int(self.tp.rank_in_group) == 0:
            logger.info(
                "q38 W0 RING armed: m %d, %d requests a tile, %d open fold slots, a "
                "request folds at counter %d at the latest, ring rows %s; words "
                "(d << 2) | r in the %d program GDN layers' read-offset entries, "
                "plain r in layer(s) %s; F %s (paired by %s; inputs %s, outputs %s) "
                "runs before every chunk W0 does not take whose requests hold a ring",
                self.ring.m,
                self.ring.rpt,
                self.ring.open,
                self.ring.c_fold,
                self.ring.region,
                len(self.gdn_prefixes),
                self.stock_gdn_prefixes,
                self.fold.key,
                self.fold.pairing,
                list(self.fold.inputs),
                [(o.name, o.shape) for o in self.fold.outputs],
            )

    def _bind_drafts(self, runner, program, device, tp) -> None:
        """Binds the cut key's drafts part where the program file names one
        (``drafts_module``): loaded paired with part 0, its operands bound
        once (the MTP layer's KV scales and rotary rows, the embedding share
        in place, the packed MTP weights, the MTP layer's experts in place),
        its op built and the drafts call compiled on first use. Absent, the
        stock drafter drafts every step."""
        if not self.program_file:
            return
        from vllm_torchtpu.runner import w0_drafts
        from vllm_torchtpu.runner.w0_program import (
            ProgramFile,
            fill_over_of,
            marker_of,
            program_root,
            span_clamp_of,
        )

        conf = ProgramFile.read(self.program_file, program_root())
        if not conf.drafts_module:
            return
        if self.private_sink:
            raise RuntimeError(
                f"{ENV}: the drafts part attends part 0's qsa.sink (layer 47's "
                "selection) as the MTP draft's; refused without "
                "VLLM_TPU_QSA_DRAFT_SHARED_SELECTION (the draft runs its own selection)"
            )
        # The part reads part 0's outputs by index and is built for the one
        # 64-slot program; with the spare-rows ring or two programs it is not
        # checked.
        if program.spec.gdn_ring is not None or self.label:
            raise RuntimeError(
                f"{ENV}: a drafts part with "
                + (
                    "the spare-rows GDN ring"
                    if program.spec.gdn_ring is not None
                    else f"two programs ({self.label})"
                )
                + " is not built; serve the part with the one 64-slot program "
                "without the ring"
            )
        self.drafts_page_guard = bool(envs.VLLM_TPU_W0_DRAFTS_PAGE_GUARD)
        if getattr(program, "side", None) is None:
            raise RuntimeError(f"{ENV}: a drafts part pairs with a stored part 0 only")
        drafter = getattr(runner, "_async_drafter", None)
        model = getattr(drafter, "draft_model", None)
        if model is None:
            raise RuntimeError(f"{ENV}: a drafts part and no MTP drafter")
        prog = w0_drafts.DraftsProgram.load(
            conf.drafts_module, program, conf.drafts_root, conf.drafts_rev
        )
        attn = model.model.layers[0].self_attn
        text = runner.model_config.hf_text_config
        scales, rope = w0_tables.qsa_constants(
            [attn], int(attn.head_dim * text.partial_rotary_factor)
        )
        self.drafts_ops = w0_drafts.bind(
            prog,
            runner=runner,
            tp=tp,
            device=device,
            pool=self.pool,
            embed=self.engine_tensor("model.embed_tokens.weight"),
            rope=rope,
            scales=scales,
        )
        self.drafts_op, self.drafts_op_name = w0_drafts.build_op(
            prog, self.mesh, self.axis
        )
        self.drafts_main = attn.main_cache_name
        self.drafts_prefix = attn.prefix
        self.drafts = prog
        self.drafts_pool_pages = int(self.pool.shape[0])
        self.drafts_vocab = int(runner.model_config.get_vocab_size())
        self.drafts_marker = marker_of(prog.meta_caps)
        self.drafts_fill_over = fill_over_of(prog.meta_caps)
        self.drafts_span_clamp = span_clamp_of(prog.meta_caps)
        self.drafts_page = prog.page_tokens or int(runner.cache_config.block_size)
        self.drafts_guarded = {}
        self.drafts_step = _compile(self._drafts_body(), "q38_w0_drafts")
        logger.info(
            "q38 W0 drafts part %s (%s, snapshot %s at %s): paired with %s; process "
            "settings apart from the store's %s; %d arguments (%s); uploads %d; MTP "
            "KV group %s; the stock drafter drafts every step it does not serve",
            prog.key,
            conf.drafts_module,
            conf.drafts_root or "part 0's",
            conf.drafts_rev,
            program.spec.export_key,
            [(d["setting"], d["effect"]) for d in prog.settings_report],
            len(prog.operands),
            {r: len(prog.names(r)) for r in w0_drafts.ROLES},
            self.drafts_ops.uploaded,
            self.drafts_main,
        )

    def _drafts_body(self):
        """The drafts call of a served step: the step inputs laid from the
        step's contexts, padding mask and the MTP layer's block-table rows
        (rows past the live count the null block 0), the seeds at the part's
        slots, both audited (``w0_drafts.clean_inputs``), the op over the
        operand list, its drafts audited (``w0_drafts.clean_outputs``);
        returns the drafts, the meta rows and the call's audit counts
        (int32 [len(w0_drafts.AUDIT)])."""
        from vllm_torchtpu.runner import w0_drafts

        prog, ops, op = self.drafts, self.drafts_ops, self.drafts_op
        window, requests = self.k + 1, self.program.spec.binding.requests
        shapes = {o.name: o.shape for o in prog.operands}
        bounds = {
            "pool_pages": self.drafts_pool_pages,
            "vocab": self.drafts_vocab,
            "window": window,
            "k": self.k,
        }
        lanes = {
            "marker": self.drafts_marker,
            "fill_over": self.drafts_fill_over,
            "span_clamp": self.drafts_span_clamp,
        }

        def body(streams, sink, tokens, last, rejected, ctx, valid, table, seq_lens):
            t = w0_tables.live_tables(ctx, valid, window, requests)
            kv_shape = shapes["dqsa_fill_pairs"]
            rows = table.reshape(seq_lens.shape[0], -1)[:requests, : kv_shape[-1]]
            rows = torch.nn.functional.pad(
                rows.to(torch.int32),
                (0, kv_shape[-1] - rows.shape[1], 0, requests - rows.shape[0]),
            )
            req = torch.arange(requests, dtype=torch.int32, device=rows.device)
            rows = torch.where((req < t["live"])[:, None], rows, 0)
            rows, tokens, last, rejected, before = w0_drafts.clean_inputs(
                rows,
                tokens.to(torch.int32),
                w0_drafts.fit_slots(last, requests, True),
                w0_drafts.fit_slots(rejected, requests, False),
                t["live"],
                **bounds,
            )
            steps = {
                "live_rows": w0_tables.fit(t["live_rows"], shapes["live_rows"][0]),
                "qsa_fill_ctx": t["ctx"],
                "dqsa_fill_pairs": rows.reshape(kv_shape),
            }
            seeds = {"dr.tokens": tokens, "dr.last": last, "dr.rejected": rejected}
            args = w0_drafts.call_args(
                prog,
                ops,
                carried={"out.streams": streams, "qsa.sink": sink},
                seeds=seeds,
                steps=steps,
            )
            drafts, meta = op(args)
            drafts, after = w0_drafts.clean_outputs(
                drafts, meta, t["live"], vocab=bounds["vocab"], **lanes
            )
            call = torch.ones(1, dtype=torch.int32, device=before.device)
            return drafts, meta, torch.cat([call, before, after])

        return body

    def _stash_served(self, outs, kw, d: Pending) -> None:
        """A served step's inputs of its drafts (``served_step``): part 0's
        streams and sink rows, the step's contexts and padding mask, and the
        MTP layer's block-table rows from the step's forward context. Warm-up
        steps draft from the part too, so its call compiles and first runs
        before serving traffic (a part with the experts head fix runs
        warm-up's non-finite rows to its end)."""
        if self.drafts is None:
            return
        from vllm.forward_context import get_forward_context

        per_layer = get_forward_context().attn_metadata
        md = per_layer.get(self.drafts_main) or per_layer.get(self.drafts_prefix)
        if md is None:
            raise RuntimeError(
                f"{ENV}: the step's metadata holds no MTP KV group "
                f"{self.drafts_main!r} or layer {self.drafts_prefix!r}"
            )
        self.served_step = (
            outs[1],
            outs[3],
            kw["context_lens"],
            kw["valid_tokens"],
            md.block_tables,
            md.seq_lens,
        )
        self.served_targets = (
            self.owners.tensors(per_layer) if self.owners is not None else {}
        )

    def propose_drafts(
        self, runner, scheduler_output, next_tokens_per_chunk, discard, return_device
    ):
        """The drafts of a W0-served step from the drafts part, in place of
        the stock drafter: the stock seed program's outputs of this step's
        verify (``Eagle3Proposer._prepare_draft_inputs``) and part 0's
        outputs into the part; returns the [num_reqs, K] device drafts, or
        None (every step it did not serve, and without a drafts part), where
        the stock drafter drafts. Every rank takes the same branch: a served
        step is served on every rank."""
        got, self.served_step = self.served_step, None
        if got is None or self.drafts is None:
            return None
        drafter = runner._async_drafter
        chunks = drafter.draft_chunks or []
        if not return_device or next_tokens_per_chunk is None or len(chunks) != 1:
            e = RuntimeError(
                f"{ENV}: a served step's drafts need one chunk with its device "
                f"verify output and the device return ({len(chunks)} chunks, "
                f"device {return_device})"
            )
            self.write_marker("drafts_error", e)
            raise e
        targets, self.served_targets = self.served_targets, None
        check = self._drafts_page_check(got, targets) if self.drafts_page_guard else None
        if check is not None and check.refusal is not None:
            guarded = self.drafts_guarded
            for kind, n in (
                ("table", check.beyond),
                ("pool", check.over),
                ("target", check.shared),
            ):
                if n:
                    guarded[kind] = guarded.get(kind, 0) + 1
            calls = guarded["steps"] = guarded.get("steps", 0) + 1
            if calls <= 5 or calls % 512 == 0:
                logger.warning(
                    "q38 W0 DRAFTS GUARD (rank %d): the stock drafter drafts this "
                    "step, the part's writes are out of bounds (%s): %s; steps "
                    "guarded %d",
                    _rank(self.tp),
                    check.refusal,
                    check.line(),
                    calls,
                )
            return None
        if (
            check is not None
            and self.drafts_calls % DRAFTS_PAGE_LOG_EVERY == 0
            and (self.drafts_calls == 0 or _rank(self.tp) == 0)
        ):
            logger.info(
                "q38 W0 DRAFTS PAGES (rank %d, call %d): %s",
                _rank(self.tp),
                self.drafts_calls,
                check.line(),
            )
        try:
            tokens, _, last, rejected = drafter._prepare_draft_inputs(
                chunks[0],
                None,
                discard,
                None,
                scheduler_output,
                next_tokens_device=next_tokens_per_chunk[0],
                device_seed=None,
            )
            streams, sink, ctx, valid, table, seq_lens = got
            first = self.drafts_calls == 0
            if first:
                t0 = time.perf_counter()
                logger.warning(
                    "q38 W0 DRAFTS first call (rank %d): part %s on a served step "
                    "of %d requests",
                    _rank(self.tp),
                    self.drafts.key,
                    int(runner.input_batch.num_reqs),
                )
            drafts, meta, audit = self.drafts_step(
                streams, sink, tokens, last, rejected, ctx, valid, table, seq_lens
            )
            if self.drafts_audit is None:
                self.drafts_audit = audit.clone()
            else:
                self.drafts_audit.add_(audit)
            if first:
                from vllm_torchtpu.utils import synchronize_tensors

                synchronize_tensors([drafts, meta, audit])
                d = drafts[: int(runner.input_batch.num_reqs)]
                logger.warning(
                    "q38 W0 DRAFTS first call done (rank %d) in %.1f s (compile "
                    "and run): audit %s, drafts in [%d, %d]",
                    _rank(self.tp),
                    time.perf_counter() - t0,
                    self.drafts_audit_counts(),
                    int(d.min()),
                    int(d.max()),
                )
        except Exception as e:
            self.write_marker("drafts_error", e)
            raise
        self.drafts_calls += 1
        self.drafts_meta = meta
        return drafts[: int(runner.input_batch.num_reqs)]

    def _drafts_page_check(self, got: tuple, targets: dict | None):
        """The pages the drafts call of the served step ``got``
        (``served_step``) writes, read on the host (``w0_drafts.page_check``)
        against the pool and the target layers' main-KV and compressed-key
        tables ``targets`` (``served_targets``) of the same step, with the
        live count and contexts the part receives."""
        from vllm_torchtpu.runner import w0_drafts

        _, _, ctx, valid, table, seq_lens = got
        window, requests = self.k + 1, self.program.spec.binding.requests
        t = w0_tables.live_tables(ctx.cpu(), valid.cpu(), window, requests)
        live = int(t["live"])
        rows = table.reshape(seq_lens.shape[0], -1).cpu().numpy()
        kv = set(self.owners.pairs) | set(self.owners.groups) if self.owners else set()
        ids = [
            flat.reshape(sl.shape[0], -1)[:live].cpu().numpy().reshape(-1)
            for name, (flat, sl) in (targets or {}).items()
            if name in kv
        ]
        target_ids = np.unique(np.concatenate(ids)) if ids else np.zeros(0, np.int64)
        return w0_drafts.page_check(
            t["ctx"].cpu().numpy(),
            rows,
            live,
            pool_pages=self.drafts_pool_pages,
            page=self.drafts_page,
            span=window + 2,
            target_ids=target_ids[target_ids != 0],
        )

    def drafts_audit_counts(self) -> dict[str, int]:
        """The drafts calls' summed audit counts by ``w0_drafts.AUDIT`` name
        (a host read of the device sums; empty before the first call)."""
        from vllm_torchtpu.runner import w0_drafts

        if self.drafts_audit is None:
            return {}
        return dict(zip(w0_drafts.AUDIT, (int(v) for v in self.drafts_audit.cpu())))

    def _token_form(self, backbone, program) -> int:
        """Arms a program from the token ids: it needs its ex.fin entry lane,
        the device-held PLE table (no host PLE), the PLE channel shard (its
        pool rows are the stream ops', so stock steps and its steps share one
        pool) and no ``pieces`` (there is no stock front to run apart). Lays
        the PLE checkpoint spans (the rank's stream's rows of each history
        row, ``ple_first``) and the token form's plants; returns the PLE
        history region's rows a page."""
        ple = backbone.layers[FIRST_LAYER].ple
        why = []
        if program.fin_entry is None:
            why.append("the program states no entry lane (fin_entry)")
        if backbone.host_ple_index is not None:
            why.append(f"host PLE on layer {backbone.host_ple_index}")
        if getattr(ple, "_cs", None) is None:
            why.append("VLLM_TPU_PLE_CHANNEL_SHARD is off")
        if self.schedule.pieces:
            why.append("pieces=1 runs a stock front apart; the token form has none")
        if program.spec.gdn_ring is not None:
            why.append("the token form with the spare-rows GDN ring is not checked")
        if why:
            raise RuntimeError(
                f"{ENV}: a program from the token ids cannot arm: {'; '.join(why)}"
            )
        streams, split, rank = ple._cs
        token_bytes = 1024  # one pool token row: [1, 4, 256] f8e4m3fn
        row_bytes = ple.hidden_size * ple.hc_count * 2
        stream_bytes = ple.hidden_size * 2
        if row_bytes % token_bytes or stream_bytes % token_bytes:
            raise RuntimeError(
                f"{ENV}: PLE history rows of {row_bytes} bytes are not whole pool rows"
            )
        row_tokens = row_bytes // token_bytes
        self.ple_stream_rows = stream_bytes // token_bytes
        stream = rank // split
        self.ple_first = tuple(
            row_tokens * w + self.ple_stream_rows * stream
            for w in range(int(ple.conv_state_len))
        )
        self.fin_entry = program.fin_entry
        self.entry_role = program.entry_role
        self.ple_prefix = ple.prefix
        self.schedule = dataclasses.replace(
            self.schedule, kinds=w0_check.TOKEN_PLANT_KINDS
        )
        return int(ple.conv_state_len) * row_tokens

    def _publish_compile_failures(self) -> None:
        """The step model's program is compiled once a host, by the rank that
        owns its range, and the other ranks wait for its artifact
        (compile_all_ranges with peer replay): that rank publishes a failed
        compile, so the others stop waiting at once and W0 is not loaded on
        every rank with its reason (Flash Ruling 195 L907). Only the tags that
        hold the program publish; every stock program waits as before."""
        from vllm_torchtpu.compilation import tpu_compiler

        self.failure_tags = (
            (self.tag, f"{self.tag}_call") if self.schedule.pieces else (self.tag,)
        )
        rank = int(self.tp.rank_in_group)
        plant = None
        if rank == envs.VLLM_TPU_W0_PLANT_COMPILE_FAILURE:
            plant = (
                f"planted W0 compile failure (VLLM_TPU_W0_PLANT_COMPILE_FAILURE="
                f"{rank}): this rank's compile of the program raises in place of "
                "the backend"
            )
            logger.warning(
                "q38 W0 test switch (rank %d): %s; tags %s",
                rank,
                plant,
                self.failure_tags,
            )
        for tag in self.failure_tags:
            tpu_compiler.publish_compile_failures(tag, plant)

    def _build_programs(self, runner: Any) -> None:
        self._publish_compile_failures()
        cfg = copy.copy(runner.vllm_config)
        cc = copy.copy(runner.vllm_config.compilation_config)
        cc.compile_sizes = [int(self.binding.rows)]
        object.__setattr__(cfg, "compilation_config", cc)
        self.cfg = cfg
        tag = self.tag
        with self._contexts(runner, tag):
            self.step_model = _step_model_cls()(
                vllm_config=cfg, prefix=tag, backbone=runner.model.model, w0=self
            )
        with self._contexts(runner, f"{tag}_stock"):
            cls = _stock_ids_model_cls() if self.token_form else _stock_model_cls()
            self.stock_model = cls(
                vllm_config=cfg, prefix=f"{tag}_stock", backbone=runner.model.model
            )
        if self.schedule.pieces:
            with self._contexts(runner, f"{tag}_front"):
                self.front_model = _front_model_cls()(
                    vllm_config=cfg, prefix=f"{tag}_front", backbone=runner.model.model
                )
            with self._contexts(runner, f"{tag}_call"):
                self.call_model = _call_model_cls()(
                    vllm_config=cfg, prefix=f"{tag}_call", w0=self
                )
        from vllm_torchtpu.kernels import q38_w0_pool as kp

        span_rows = SAVE_ROWS
        regions = tuple((lo, hi) for _, lo, hi in self.gdn_class.regions)
        mesh, axis = self.mesh, self.axis
        from jax.sharding import PartitionSpec
        from torch_tpu._internal.pallas import jax_op

        spec = PartitionSpec(axis)

        from vllm_torchtpu.kernels.closure_op_name import closure_op_name

        # A second program's ops (other fake shapes over the same kernels)
        # are named apart from the first's.
        own = () if self.tag == TAG else (self.tag,)

        def op(name, local, n_in, n_out, fake, **static):
            o = jax_op(
                closure_op_name(
                    f"pallas::q38_w0_{name}",
                    (mesh, axis, sorted(static.items()), *own),
                ),
                kp.sharded(local, mesh, axis, n_in, n_out, f8_pool=True, **static),
                donate_argnums=pool_op_donates(local),
                mesh=mesh,
                input_partition_specs=(spec,) * n_in,
                output_partition_specs=spec if n_out == 1 else (spec,) * n_out,
            )
            o.register_fake(fake)
            return o

        gather = op(
            "gather",
            kp.gather_spans_local,
            4,
            1,
            lambda pool, buf, pages, rows: torch.empty_like(buf),
            span_rows=span_rows,
        )
        swap = op(
            "swap",
            kp.swap_spans_local,
            4,
            2,
            lambda pool, buf, pages, rows: (
                torch.empty_like(pool),
                torch.empty_like(buf),
            ),
            span_rows=span_rows,
        )
        copy_op = op(
            "copy",
            kp.copy_spans_local,
            3,
            1,
            lambda pool, src, dst: torch.empty_like(pool),
            span_rows=span_rows,
        )
        n_spans = int(self.save_buf.shape[0])
        compare = op(
            "compare",
            kp.compare_spans_local,
            4,
            1,
            lambda pool, buf, pages, rows: buf.new_empty(
                (-(-n_spans // 8) * 8, kp.STAT_LANES), dtype=torch.float32
            ),
            span_rows=span_rows,
            regions=regions,
        )
        n_sample = READBACK_SAMPLE + 1
        checksum = op(
            "checksum",
            kp.checksum_spans_local,
            3,
            1,
            lambda pool, pages, rows: pages.new_empty(
                (-(-n_sample // 8) * 8, kp.STAT_LANES), dtype=torch.int32
            ),
            span_rows=512,
        )

        model = runner.model
        kw = dict(window=self.k + 1, requests=self.binding.requests)

        def save_program(
            pool, buf, indices, read_offsets, context_lens, positions, valid
        ):
            return save_body(
                gather,
                pool,
                buf,
                indices,
                read_offsets,
                context_lens,
                positions,
                valid,
                **kw,
            )

        def swap_program(pool, buf, pages):
            return swap_body(swap, pool, buf, pages)

        def stale_program(pool, pages):
            # Request 1's page of the first GDN layer over request 0's: both
            # spans are saved, so the swap after the step puts both back.
            pool.copy_(copy_op(pool, pages[1:2], pages[0:1]))
            return pages[:1]

        def compare_program(pool, buf, pages):
            return compare(pool, buf, pages, torch.zeros_like(pages))

        def top1_program(mixed_a, mixed_b):
            return (
                model.compute_logits(mixed_a).argmax(-1).to(torch.int32),
                model.compute_logits(mixed_b).argmax(-1).to(torch.int32),
            )

        entry_tokens = self.entry_tokens

        def sample_program(table, context_lens, valid_tokens):
            live = w0_tables.live_count(valid_tokens, kw["window"])
            return untouched_sample(
                table,
                context_lens,
                live,
                requests=kw["requests"],
                entry_tokens=entry_tokens,
                k=READBACK_SAMPLE,
            )

        def checksum_program(pool, pages):
            return checksum(pool, pages, torch.zeros_like(pages))

        def page0_program(pool, buf, pages):
            buf.copy_(gather(pool, buf, pages, torch.zeros_like(pages)))
            return pages

        g = self.program.spec.gdn_fill

        def fill_program(indices, read_offsets, context_lens, positions, valid):
            t = w0_tables.fill_tables(
                gdn_state_indices=indices,
                read_offsets=read_offsets,
                context_lens=context_lens,
                positions=positions,
                valid_tokens=valid,
                rpt=g.rpt,
                period=g.period,
                **kw,
            )
            return tuple(t[n] for n in w0_tables.FILL_ORDER)

        if self.kv is not None:
            self._build_kv_programs(op)
        if self.keys is not None:
            self._build_key_programs(op)
        if self.ple is not None:
            self._build_ple_programs(op)
        self.save_program = _compile(save_program, "q38_w0_save")
        self.stale_program = _compile(stale_program, "q38_w0_stale")
        self.swap_program = _compile(swap_program, "q38_w0_swap")
        self.compare_program = _compile(compare_program, "q38_w0_compare")
        self.top1_program = _compile(top1_program, "q38_w0_top1")
        self.sample_program = _compile(sample_program, "q38_w0_sample")
        self.checksum_program = _compile(checksum_program, "q38_w0_checksum")
        self.page0_program = _compile(page0_program, "q38_w0_page0")
        self.fill_program = _compile(fill_program, "q38_w0_fill")
        if self.fill_export is not None:
            self._build_fill_check()

    def _build_fill_check(self) -> None:
        """The device fill alone (``fill_export``) over a step's inputs as the
        step model lays them: the live rows table and the contexts
        (``w0_tables.live_tables``), the QSA owners' block tables from the
        forward context (``OwnerTables.on_device``) and the bind operands.
        ``fill_check_program`` takes the contexts, the padding mask, the
        operands bound once that the export takes (the bind operands, and the
        rank's static pack where the fill reads its rank from it) in
        ``fill_bound`` order and each owner's (block table, seq lens) in
        ``owners.names`` order, and returns every output of the export, the
        overflow word last."""
        fill = self.fill_export
        op, self.fill_op_name = build_fill_op(
            fill, self.mesh, self.axis, int(self.tp.world_size)
        )
        owners, names = self.owners, self.owners.names
        window, requests = self.k + 1, self.binding.requests
        widths = {w: s[-1] for _, w, s in self.forward_ops if w != "ctx"}
        shapes = {c["arg"]: c["shape"] for c in fill.side["inputs"]["call_form"]}
        forward = {n: w for n, w, _ in self.forward_ops}
        once = {**self.ops.static, **self.ops.bound}
        bound = [n for n in fill.inputs if n in once]
        self.fill_bound = [once[n] for n in bound]

        def fill_check_program(context_lens, valid_tokens, *rest):
            held = dict(zip(bound, rest[: len(bound)]))
            tabs = rest[len(bound) :]
            held_tabs = {n: (b, sl) for n, b, sl in zip(names, tabs[0::2], tabs[1::2])}
            t = w0_tables.live_tables(context_lens, valid_tokens, window, requests)
            got = owners.on_device(held_tabs, requests, widths)
            got["ctx"] = t["ctx"]
            args = []
            for n in fill.inputs:
                if n in held:
                    args.append(held[n])
                elif n in forward:
                    args.append(got[forward[n]])
                else:
                    args.append(w0_tables.fit(t[n], int(shapes[n][0])))
            return tuple(op(args))

        self.fill_check_program = _compile(fill_check_program, "q38_w0_fillcheck")

    def _build_kv_programs(self, op) -> None:
        """The paired KV class's gather, swap and byte-plane compare over
        one-row spans."""
        from vllm_torchtpu.kernels import q38_w0_pool as kp

        kv = self.kv
        n = int(kv.buf.shape[0])
        planes = tuple(lo for _, lo, _ in kv.cls.regions)
        gather = op(
            "kv_gather",
            kp.gather_spans_local,
            4,
            1,
            lambda pool, buf, pages, rows: torch.empty_like(buf),
            span_rows=1,
        )
        swap = op(
            "kv_swap",
            kp.swap_spans_local,
            4,
            2,
            lambda pool, buf, pages, rows: (
                torch.empty_like(pool),
                torch.empty_like(buf),
            ),
            span_rows=1,
        )
        compare = op(
            "kv_planes",
            kp.compare_planes_local,
            4,
            1,
            lambda pool, buf, pages, rows: buf.new_empty(
                (-(-n // 8) * 8, kp.STAT_LANES), dtype=torch.float32
            ),
            span_rows=1,
            planes=planes,
        )

        def kv_save(pool, buf, pages, rows):
            buf.copy_(gather(pool, buf, pages, rows))
            return pages[:1]

        def kv_swap(pool, buf, pages, rows):
            new_pool, new_buf = swap(pool, buf, pages, rows)
            pool.copy_(new_pool)
            buf.copy_(new_buf)
            return pages[:1]

        def kv_compare(pool, buf, pages, rows):
            return compare(pool, buf, pages, rows)

        kv.save = _compile(kv_save, "q38_w0_kv_save")
        kv.swap = _compile(kv_swap, "q38_w0_kv_swap")
        kv.compare = _compile(kv_compare, "q38_w0_kv_compare")

    def _build_key_programs(self, op) -> None:
        """Each compressed-key part's gather, swap and region compare over its
        spans (``KEY_PARTS``)."""
        from vllm_torchtpu.kernels import q38_w0_pool as kp

        for part in self.keys.parts:
            n = int(part.buf.shape[0])
            rows = part.span_rows
            gather = op(
                f"key_gather_{rows}",
                kp.gather_spans_local,
                4,
                1,
                lambda pool, buf, pages, rows_: torch.empty_like(buf),
                span_rows=rows,
            )
            swap = op(
                f"key_swap_{rows}",
                kp.swap_spans_local,
                4,
                2,
                lambda pool, buf, pages, rows_: (
                    torch.empty_like(pool),
                    torch.empty_like(buf),
                ),
                span_rows=rows,
            )
            compare = op(
                f"key_rows_{rows}",
                kp.compare_rows_local,
                4,
                1,
                lambda pool, buf, pages, rows_, n=n: buf.new_empty(
                    (-(-n // 8) * 8, kp.STAT_LANES), dtype=torch.float32
                ),
                span_rows=rows,
                row_spec=part.row_spec,
            )

            def key_save(pool, buf, pages, rows_, gather=gather):
                buf.copy_(gather(pool, buf, pages, rows_))
                return pages[:1]

            def key_swap(pool, buf, pages, rows_, swap=swap):
                new_pool, new_buf = swap(pool, buf, pages, rows_)
                pool.copy_(new_pool)
                buf.copy_(new_buf)
                return pages[:1]

            def key_compare(pool, buf, pages, rows_, compare=compare):
                return compare(pool, buf, pages, rows_)

            part.save = _compile(key_save, f"q38_w0_{part.name}_save")
            part.swap = _compile(key_swap, f"q38_w0_{part.name}_swap")
            part.compare = _compile(key_compare, f"q38_w0_{part.name}_compare")

    def _build_ple_programs(self, op) -> None:
        """The PLE checkpoint spans' save (spans from the PLE group's
        checkpoint pages of the live requests, ``ple_spans``), swap and bf16
        row compare."""
        from vllm_torchtpu.kernels import q38_w0_pool as kp

        part = self.ple
        n, rows = int(part.buf.shape[0]), part.span_rows
        window = self.k + 1
        requests = self.binding.requests
        gather = op(
            "ple_gather",
            kp.gather_spans_local,
            4,
            1,
            lambda pool, buf, pages, rows_: torch.empty_like(buf),
            span_rows=rows,
        )
        swap = op(
            "ple_swap",
            kp.swap_spans_local,
            4,
            2,
            lambda pool, buf, pages, rows_: (
                torch.empty_like(pool),
                torch.empty_like(buf),
            ),
            span_rows=rows,
        )
        compare = op(
            "ple_rows",
            kp.compare_rows_local,
            4,
            1,
            lambda pool, buf, pages, rows_: buf.new_empty(
                (-(-n // 8) * 8, kp.STAT_LANES), dtype=torch.float32
            ),
            span_rows=rows,
            row_spec=part.row_spec,
        )

        def ple_save(pool, buf, ckpt, valid_tokens, first):
            live = w0_tables.live_count(valid_tokens, window)
            pages, first_rows = ple_spans(ckpt, live, first, requests, window)
            buf.copy_(gather(pool, buf, pages, first_rows))
            return pages, first_rows

        def ple_swap(pool, buf, pages, rows_):
            new_pool, new_buf = swap(pool, buf, pages, rows_)
            pool.copy_(new_pool)
            buf.copy_(new_buf)
            return pages[:1]

        def ple_compare(pool, buf, pages, rows_):
            return compare(pool, buf, pages, rows_)

        part.save = _compile(ple_save, "q38_w0_ple_save")
        part.swap = _compile(ple_swap, "q38_w0_ple_swap")
        part.compare = _compile(ple_compare, "q38_w0_ple_compare")

    def _contexts(self, runner: Any, tag: str):
        """The contexts the runner builds its main model under (model tag,
        wrapper context, current config), with W0's config."""
        from vllm.compilation.backends import set_model_tag
        from vllm.config import set_current_vllm_config

        from vllm_torchtpu.models.vllm.vllm_model_wrapper_context import (
            set_vllm_model_wrapper_context,
        )

        stack = contextlib.ExitStack()
        stack.enter_context(set_model_tag(tag))
        stack.enter_context(
            set_vllm_model_wrapper_context(
                mesh=runner.mesh,
                vllm_config=self.cfg,
                kv_cache_bundle=runner._kv_cache_bundle,
            )
        )
        stack.enter_context(set_current_vllm_config(self.cfg))
        return stack

    # The table fill, traced into the step model -------------------------------

    def fill(
        self, positions, context_lens, valid_tokens, ring=None
    ) -> dict[str, torch.Tensor]:
        """The step's tables (``w0_tables.fill_tables``), with a ring program's
        ring tables from the word the fill reads at each request's page and
        the step's host operand ``ring`` (``w0_tables.ring_tables``)."""
        from vllm.forward_context import get_forward_context

        md = get_forward_context().attn_metadata
        indices = [md[p].mamba_state_indices for p in self.gdn_prefixes]
        g = self.program.spec.gdn_fill
        tables = w0_tables.fill_tables(
            gdn_state_indices=indices,
            read_offsets=md[self.gdn_prefixes[0]].mamba_slot_read_offsets,
            context_lens=context_lens,
            positions=positions,
            valid_tokens=valid_tokens,
            window=self.k + 1,
            requests=self.binding.requests,
            rpt=g.rpt,
            period=g.period,
            ple_state=self.ple_state(md) if self.token_form else None,
        )
        if self.ring is not None:
            tables.update(
                w0_tables.ring_tables(
                    tables["gdn_unf"], ring, tables["live"], self.ring.rpt
                )
            )
        tables.update(self.forward_tables(md, tables["ctx"]))
        return tables

    def ple_state(self, md: dict) -> tuple[torch.Tensor, torch.Tensor]:
        """The PLE group's (read ids, checkpoint pages) of the step, as the
        stock PLE takes them (``model.ple_speculative_state``)."""
        from vllm_torchtpu.models.vllm.qwen4_exp.model import ple_speculative_state

        got = ple_speculative_state(md[self.ple_prefix])
        if got is None:
            raise RuntimeError(f"{ENV}: the PLE group holds no speculative checkpoints")
        read_ids, ckpt, _ = got
        return read_ids, ckpt

    def forward_tables(self, md: dict, ctx: torch.Tensor) -> dict[str, torch.Tensor]:
        """The program's step operands laid from the forward context
        (``forward_ops``) by name: each slot's context ``ctx`` (the fill's, 0
        past the live count) and the QSA owners' block tables at the operands'
        widths (``OwnerTables.on_device``). Traced inside the step model; empty
        for a program without them."""
        if not self.forward_ops:
            return {}
        widths = {w: s[-1] for _, w, s in self.forward_ops if w != "ctx"}
        got = self.owners.on_device(
            self.owners.tensors(md), self.binding.requests, widths
        )
        got["ctx"] = ctx
        return {n: got[w] for n, w, _ in self.forward_ops}

    # The per-step guard ---------------------------------------------------------

    def decide(self, runner: Any, scheduler_output: Any, num_chunks: int) -> None:
        """Classifies the step on host values and applies M-host's 256-row
        bucket to an eligible step."""
        runner._w0_e_step = False
        self.pending = None
        self.served_step = None
        self.last = (None, False)
        if not self.active:
            return
        if self.ring is not None:
            self._ring_keep(runner)
            runner._w0_chunk = None
        num_reqs = int(runner.input_batch.num_reqs)
        req_ids = runner.input_batch.req_ids[:num_reqs]
        sched = scheduler_output.num_scheduled_tokens
        spec = scheduler_output.scheduled_spec_decode_tokens
        ctx = [int(c) for c in runner.input_batch.num_computed_tokens_cpu[:num_reqs]]
        kind, reason = classify(
            [int(sched[r]) for r in req_ids],
            [len(spec.get(r, ())) for r in req_ids],
            self.k,
            num_chunks=num_chunks,
            embeds=bool(runner.supports_mm_inputs),
            context_lens=ctx,
            hooks=debug_hooks_on(),
            max_tokens=self._rows(runner),
            min_live=self.min_live,
            windowed=windowed_requests(req_ids, sched, spec),
        )
        phase = "serving" if runner.__dict__.get("warmup_done", False) else "warmup"
        # Serve mode: the core's flag, set by its schedule() wrapper on the
        # object every rank receives (absent where the core did not stamp it).
        flag = getattr(scheduler_output, "w0", None) if self.mode == "serve" else None
        routed = self.mode == "serve" and phase == "serving"
        if kind == "E" and (flag is not None or not routed):
            rows = self._rows(runner)
            runner._dp_target_bucket = rows
            runner._w0_e_step = True
            runner._w0_e_bucket = (rows, rows // (self.k + 1))
        if flag is not None:
            self.last = (flag[1], False)
        if self.order is not None and runner._w0_e_step and phase == "serving":
            req_ids, ctx = self._balance_order(runner, num_reqs, ctx)
        ring = None
        if self.ring is not None and kind == "E":
            # P3 on the step's final row order (decide runs after the batch's
            # condense and reorder).
            ring = w0_tables.ring_operand(
                self.ring_c.counters(req_ids),
                num_reqs,
                self.ring,
                self.binding.requests,
            )
        self.pending = Pending(
            kind, reason, num_reqs, phase, ctx, tuple(req_ids), flag=flag, ring=ring
        )

    def _balance_order(self, runner, num_reqs: int, ctx: list) -> tuple:
        """``VLLM_TPU_W0_LPT_SHARDS``: the batch's requests swapped whole
        (``InputBatch.swap_states``, as the runner's own reorder before this
        point) so their contexts balance over the program's request shards
        (``w0_order.balance``); the step's request ids and contexts in the
        order the step runs. Every rank computes the same swaps from the same
        batch."""
        from vllm_torchtpu.runner import w0_order

        t0 = time.perf_counter_ns()
        slots, parts = self._slots(runner), self.order.parts
        before = w0_order.shard_loads(ctx, slots, parts)
        swaps = w0_order.balance(ctx, slots, parts)
        batch = runner.input_batch
        for i, j in swaps:
            batch.swap_states(i, j)
        if swaps:
            ctx = [int(c) for c in batch.num_computed_tokens_cpu[:num_reqs]]
        after = w0_order.shard_loads(ctx, slots, parts)
        self.order.add(before, after, len(swaps), time.perf_counter_ns() - t0)
        return batch.req_ids[:num_reqs], ctx

    # The spare-rows ring (addendum 2b P3 / P6 / P7 / P8) -------------------------

    def _ring_keep(self, runner) -> None:
        """Before a step: the last served ring step's read-offset update must
        have taken the ring (``tpu_runner`` pops ``_w0_ring_post``; one left
        means its requests' depths were lost: counted, logged, raised under
        ``strict``); counters of requests gone or reset are dropped."""
        post = runner.__dict__.pop("_w0_ring_post", None)
        if post is not None:
            self.ring_counts.update_missed += 1
            msg = (
                f"{ENV}: a served ring step's read-offset update did not take the "
                "ring (its requests' depths were not advanced)"
            )
            if self.schedule.strict:
                raise RuntimeError(msg)
            logger.error("q38 W0 RING UPDATE MISSED: %s", msg)
        self.ring_c.keep(runner.requests, runner._mamba_offset_seeded)

    def _ring_kw(self, d: Pending) -> dict:
        """The step model's ring operand for a ring program's step (uploaded),
        else nothing."""
        if self.ring is None:
            return {}
        if d.ring is None:
            raise RuntimeError(f"{ENV}: a ring step without its host operand")
        # The host array outlives its copy: the last few stay referenced.
        self.ring_host.append(d.ring)
        return {
            "ring": torch.from_numpy(d.ring).to(self._runner.device, non_blocking=True)
        }

    def _ring_ids(self) -> frozenset:
        """The program GDN layers' state-index tensors of this step (the
        forward context's, the same objects the runner's read-offset update
        takes as groups): the groups whose entries hold the word."""
        from vllm.forward_context import get_forward_context

        md = get_forward_context().attn_metadata
        ids = frozenset(id(md[p].mamba_state_indices) for p in self.gdn_prefixes)
        if not self.ring_groups_checked:
            # The engine's groups are fixed for the process: checked on the
            # first ring step.
            shared = [
                p
                for p in self.stock_gdn_prefixes
                if id(md[p].mamba_state_indices) in ids
            ]
            if shared:
                raise RuntimeError(
                    f"{ENV}: stock GDN layer(s) {shared} share a read-offset group "
                    "with a program layer; their word must stay plain r (P6)"
                )
            self.ring_groups_checked = True
        return ids

    def _ring_served(self, d: Pending, kw: dict) -> None:
        """After a served ring step: the counters (P3), the step's fold counts,
        and the post-verify update's ring (P6, P8): the step's host operand,
        the range check's count and the word groups, which ``tpu_runner`` pops
        in this step's read-offset update."""
        if not kw:
            return
        fold = d.ring[w0_tables.RING_FOLD]
        self.ring_c.commit(d.req_ids, fold)
        self.ring_counts.add_step(fold, d.num_reqs, self.ring.rpt, self.ring.open)
        self._runner._w0_ring_post = (kw["ring"], self.ring_viol, self._ring_ids())

    def _fold_before_stock(self, runner, other: bool = False) -> None:
        """2b P7: before a chunk W0 does not take, F folds the rings of its
        requests whose counter is above 0 (each holds d >= c > 0 rows), their
        words go to depth 0 and their counters to 0. F takes those requests
        alone, compacted into its first slots (fewer pages read). Requests
        outside the chunk keep their rings. ``other``: the chunk goes to the
        other program of a ``DualW0``, which reads plain states as stock does."""
        if not self.ring_c.c:
            return
        chunk = runner.__dict__.get("_w0_chunk")
        if chunk is None:
            raise RuntimeError(
                f"{ENV}: a forward outside the runner's chunk loop while requests "
                "hold rings: no chunk to fold"
            )
        start, n = chunk
        req_ids = list(runner.input_batch.req_ids[start : start + n])
        rows = self.ring_c.pending(req_ids)
        if not rows:
            self.ring_counts.stock_clean += not other
            return
        from vllm.forward_context import get_forward_context

        cap, rpt, k = self.binding.requests, self.ring.rpt, len(rows)
        fold = np.zeros(cap, np.int32)
        fold[:k] = 1
        tab = np.zeros((w0_tables.GDN_RING_ROWS, cap), np.int32)
        tab[w0_tables.RING_FOLD] = fold
        tab[w0_tables.RING_TFOLD] = w0_tables.ring_tfold(fold, k, rpt, cap)
        counters = self.ring_c.counters(req_ids)
        tab[w0_tables.RING_C, :k] = [counters[i] for i in rows]
        md = get_forward_context().attn_metadata
        at = torch.tensor(rows, dtype=torch.long, device=runner.device)
        self._fold_call(
            [md[p].mamba_state_indices.index_select(0, at) for p in self.gdn_prefixes],
            md[self.gdn_prefixes[0]].mamba_slot_read_offsets,
            k,
            torch.from_numpy(tab).to(runner.device),
        )
        self.ring_c.folded(req_ids)
        self.ring_counts.f_runs += 1
        self.ring_counts.f_rows += len(rows)
        if other:
            self.ring_counts.other_runs += 1
            self.ring_counts.other_rows += len(rows)

    def _fold_call(self, indices, read_offsets, n: int, ring) -> None:
        """F over ``n`` requests (``w0_tables.fold_tables``), then the folded
        requests' words at depth 0 (``w0_tables.fold_words``)."""
        g = self.program.spec.gdn_fill
        tables = w0_tables.fold_tables(
            indices,
            read_offsets,
            n,
            ring,
            requests=self.binding.requests,
            rpt=g.rpt,
            period=g.period,
        )
        args = []
        for name in self.fold.inputs:
            if name in self.ops.pools:
                args.append(self.ops.pools[name])
            elif name in self.fold_static:
                args.append(self.fold_static[name])
            else:
                args.append(w0_tables.fit(tables[name], self.fold_shapes[name][0]))
        self.fold_last = self.fold_op(args)
        w0_tables.fold_words(
            read_offsets, tables["gdn_page"], tables["gdn_word"], tables["gdn_fold"]
        )

    def _fold_warm(self, runner) -> None:
        """F once with no request (no flag, null pages), so its program is
        compiled before the first serving switch to stock."""
        cap, rpt = self.binding.requests, self.ring.rpt
        tab = np.zeros((w0_tables.GDN_RING_ROWS, cap), np.int32)
        tab[w0_tables.RING_TFOLD] = rpt
        zeros = torch.zeros(cap, dtype=torch.int32, device=runner.device)
        read = runner.mamba_slot_read_offsets
        self._fold_call(
            [zeros] * len(self.gdn_prefixes),
            read,
            0,
            torch.from_numpy(tab).to(runner.device),
        )

    def _count(self, phase: str, key: str) -> None:
        c = self.counts[phase]
        c[key] = c.get(key, 0) + 1
        if phase == "serving" and sum(c.values()) % LOG_EVERY == 0:
            self.log_counts("steps")

    # Forward ---------------------------------------------------------------------

    def try_forward(
        self,
        runner,
        input_ids,
        positions,
        inputs_embeds,
        intermediate_tensors,
        model_kwargs=None,
    ):
        """The step through W0 (``_try_forward``); with the spare-rows ring, a
        chunk left to stock first has its requests' rings folded (2b P7), on
        every rank alike (the counters follow the same agreed steps)."""
        hit, out = self._try_forward(
            runner,
            input_ids,
            positions,
            inputs_embeds,
            intermediate_tensors,
            model_kwargs,
        )
        if not hit and self.fold_op is not None:
            self._fold_before_stock(runner)
        return hit, out

    def _try_forward(
        self,
        runner,
        input_ids,
        positions,
        inputs_embeds,
        intermediate_tensors,
        model_kwargs=None,
    ):
        d, self.pending = self.pending, None
        if d is None:
            return False, None
        if self.mode == "serve" and d.phase == "serving":
            return self._serve_route(
                runner,
                input_ids,
                positions,
                inputs_embeds,
                intermediate_tensors,
                model_kwargs,
                d,
            )
        if d.kind != "E":
            self._count(d.phase, f"stock:{d.reason}")
            return False, None
        if (
            inputs_embeds is not None
            or intermediate_tensors is not None
            or model_kwargs is None
        ):
            self._count(d.phase, "stock:other")
            return False, None
        rows = int(input_ids.shape[0])
        if rows != self._rows(runner):
            self._count(d.phase, "stock:bucket")
            return False, None
        k = self.eligible[d.phase]
        self.eligible[d.phase] += 1
        shadow = self.schedule.shadow(k) if d.phase == "serving" else k % 2 == 0
        # A ring program serves every eligible step (its shadow steps are not
        # built, ``check_ring``).
        shadow = shadow and self.ring is None
        if self.mode == "shadow" and not shadow:
            self._count(d.phase, "stock:not_shadow")
            return False, None
        if self.hash_state == "differ":
            self._count(d.phase, "stock:hash_differ")
            return False, None
        if self.entry_off is not None:
            self._count(d.phase, "stock:disarmed")
            return False, None
        try:
            return self._program_step(
                runner, input_ids, positions, model_kwargs, d, shadow
            )
        except Exception as e:
            self._step_failed(d.phase, e)
            self._count(
                d.phase,
                "stock:device_error" if self.not_loaded is None else "stock:not_loaded",
            )
            return False, None

    def _step_failed(self, phase: str, e: Exception) -> None:
        """A W0 call that raised (a device error, or a check inside the step):
        W0 is disarmed for the life of the process on this rank, and stock
        serves; under ``strict`` it raises (a refusal, ``_refuse``). Raised
        before entry, the ranks agreed first (``_entered``); raised later, the
        next step's agreement keeps every rank out (``disarmed``). A call whose
        program failed to compile is not loaded (``_compile_failed``)."""
        if self.failure_tags:
            from vllm_torchtpu.compilation import tpu_compiler

            failure = tpu_compiler.take_compile_failure(self.failure_tags)
            if failure is not None:
                self._compile_failed(phase, failure, e)
                return
        self.watch.device_error(f"{type(e).__name__}: {e}")
        if self.schedule.strict:
            self.strict_error = self.strict_error or (
                f"{ENV} strict, refusal step_error at {phase}: {type(e).__name__}: {e}"
            )
            raise e
        self.refusals["step_error"] = self.refusals.get("step_error", 0) + 1
        logger.exception(
            "q38 W0 REFUSED (step_error, %s): disarmed for the life of the process: "
            "%s; stock serves this step and every later one",
            phase,
            self.watch.disarmed,
        )

    def _compile_failed(self, phase: str, failure: Any, e: Exception) -> None:
        """The program did not compile: on this rank, or on the rank that
        compiles it for the host, whose published failure ended this rank's
        wait for the artifact (Flash Ruling 195 L907). Every rank of the host
        takes this path with the compiling rank's class and reason, so W0 is
        not loaded on all of them (Flash Ruling 194 L904's form; the bind
        stays allocated), or under ``strict`` all of them raise."""
        if failure.peer:
            why = (
                f"rank {failure.rank}'s compile of {failure.prefix} ({failure.key}) "
                f"failed, published at {failure.path}: {failure.error}"
            )
        else:
            why = f"compile of {failure.prefix} ({failure.key}) failed: {failure.error}"
        if self.schedule.strict:
            self.watch.disarm_for(f"not loaded ({failure.cls}): {why}")
            self.strict_error = self.strict_error or (
                f"{ENV} strict, refusal load:{failure.cls} at {phase}: {why}"
            )
            raise e
        held = (
            "HBM not reported"
            if self.bind_bytes is None
            else f"W0's bind stays allocated ({self.bind_bytes / 2**30:.2f} GiB "
            "at bind)"
        )
        self._load_failed(failure.cls, why, held, _rank(self.tp))

    def _program_step(self, runner, input_ids, positions, model_kwargs, d, shadow):
        """The step through the program: a shadow step, or a served one with
        its read-back when due; (False, None) when the ranks agreed to stay
        out (``_entered``), stock serving the step on every rank."""
        if shadow:
            out = self._shadow_step(runner, input_ids, positions, model_kwargs, d)
            if out is None:
                return False, None
            self._count(d.phase, "shadow")
            return True, out
        readback = d.phase == "warmup" or self.schedule.readback_due(self.served + 1)

        def prepare():
            if self._capacity(d):
                return None, "capacity"
            pages, before = (
                self._readback_before(model_kwargs) if readback else (None, None)
            )
            return (pages, before, self._host(d)), None

        entered, got = self._entered(d, prepare)
        if not entered:
            return False, None
        pages, before, host = got
        ring = self._ring_kw(d)
        outs = self._step(
            input_ids,
            positions,
            model_kwargs,
            self.plant_off,
            self.sink,
            host,
            **ring,
        )
        self._ring_served(d, ring)
        self._stash_served(outs, model_kwargs, d)
        self._watch_push(d, outs)
        self._served_inputs(d, outs[2])
        self.served += d.phase == "serving"
        if readback:
            self._readback_after(pages, before, d)
        self._count(d.phase, "served")
        return True, (outs[0], outs[1])

    # Serve mode (Flash Ruling 211, design w0servedesign2) ----------------------

    def _serve_route(self, runner, input_ids, positions, embeds, inter, kw, d):
        """A serving step under serve mode, as the core flagged it: None is
        stock's; a flagged step every rank leaves to stock at a check of
        shared inputs or agreed state (rank 0 then reports it did not run),
        else a served or a shadow step. An exception past that point cannot
        be stood down on this rank alone (its peers are in the program's
        collectives): it leaves a marker and raises (Flash Ruling 211 L976)."""
        flag = d.flag
        if flag is None:
            self._count(d.phase, "stock:core" if d.kind == "E" else f"stock:{d.reason}")
            return False, None
        self.last = (flag[1], False)
        why = (
            f"stock:{d.reason}"
            if d.kind != "E"
            else "stock:other"
            if embeds is not None or inter is not None or kw is None
            else "stock:bucket"
            if int(input_ids.shape[0]) != self._rows(runner)
            else "stock:hash_differ"
            if self.hash_state == "differ"
            else "stock:disarmed"
            if self.entry_off is not None or self.watch.disarmed is not None
            else None
        )
        if why:
            self._count(d.phase, why)
            return False, None
        self.eligible[d.phase] += 1
        try:
            if flag[0] == "shadow":
                hit, out = self._serve_shadow(runner, input_ids, positions, kw, d)
            else:
                hit, out = self._served(input_ids, positions, kw, d)
        except Exception as e:
            self.write_marker(f"{flag[0]}_error", e)
            raise
        self.last = (flag[1], hit)
        return hit, out

    def _serve_inputs(self, d: Pending, kw) -> dict:
        """The step model's inputs past the forward's own on a served step:
        none (the fill-form program lays its "step" operands from the forward
        context inside the step model; ``check_serve_form`` refused a program
        with host-filled ones at arm)."""
        return {"host_pack": None}

    def _served(self, input_ids, positions, kw, d: Pending):
        """A "serve" step: the step model alone, with no rank-local refusal,
        host collective, host table, watch push or read-back (S2); its
        gathered summary goes to rank 0's report (S3)."""
        rec = w0_ring.RING
        limit = envs.VLLM_TPU_W0_OPERAND_GUARD
        if (
            limit
            and self.slots is not None
            and self.slots < _MAX_REQS
            and d.num_reqs <= limit
        ):
            if self.guard is None:
                self.guard = w0_guard.Guard()
            why = w0_guard.run(self, d, kw)
            if why is not None:
                self.declined = "operands"
                if rec is not None:
                    rec.record(self, d, declined=why)
                self._count(d.phase, "stock:operands")
                return False, None
        self.program_steps += 1
        plant = self.fault if self.fault_step == self.served + 1 else self.plant_off
        if rec is not None:
            rec.record(self, d)
        ring = self._ring_kw(d)
        outs = self._step(
            input_ids,
            positions,
            kw,
            plant,
            self.sink,
            **self._serve_inputs(d, kw),
            **ring,
        )
        self._ring_served(d, ring)
        self._stash_served(outs, kw, d)
        if rec is not None:
            rec.after_dispatch()
        self.served += 1
        self.summary = outs[-1]
        self.summary_live = (d.num_reqs, max(d.ctx[: d.num_reqs], default=0))
        self._count(d.phase, "served")
        return True, (outs[0], outs[1])

    def _serve_shadow(self, runner, input_ids, positions, kw, d: Pending):
        """A "shadow" step: today's shadow step, stock serving it, with every
        outcome after entry that disarms agreed once at its end (Flash Ruling
        211 L979): the step after it, already flagged, then finds the same
        state on every rank."""
        try:
            out = self._shadow_step(runner, input_ids, positions, kw, d)
        finally:
            late, self.late = self.late, None
        if out is None:
            return False, None
        self._agree_shadow(late or [])
        self._count(d.phase, "shadow")
        return True, out

    def _agree_shadow(self, late: list) -> None:
        """The end of a serving shadow step under serve mode: one class-word
        agreement (``_agree_entry``'s form over ``SHADOW_CLASSES``) of this
        rank's first refusal after entry; any rank's turns W0 off for the
        process on every rank (``entry_off``), and raises under strict."""
        mine = late[0][0] if late else None
        cls = None if mine is None else mine if mine in SHADOW_CLASSES else "watch"
        votes, desync = self._agree_entry(cls, SHADOW_CLASSES)
        if not votes and not desync:
            return
        refused = ", ".join(f"rank {r} {c}" for r, c in sorted(votes.items()))
        if desync:
            refused += f"{'; ' if refused else ''}ranks at different agreement counts"
        self.entry_off = f"refused after serving shadow step {self.shadows}: {refused}"
        self.watch.disarm_for(self.entry_off)
        if mine is None:
            self.refusals["other_rank"] = self.refusals.get("other_rank", 0) + 1
        if _rank(self.tp) <= 0:
            logger.error(
                "q38 W0 SHADOW REFUSED (agreement %d): %s (this rank: %s); W0 off "
                "for the process on every rank; stock serves every later step",
                self.entry_agreements - 1,
                refused,
                late[0][1] if late else "none",
            )
        if self.schedule.strict:
            self.strict_error = self.strict_error or f"{ENV} strict, {self.entry_off}"
            raise RuntimeError(self.strict_error)

    def armed_state(self) -> bool:
        return (
            self.active
            and self.not_loaded is None
            and self.watch.disarmed is None
            and self.entry_off is None
            and self.hash_state != "differ"
        )

    def take_report(self, runner) -> ReportState | None:
        """Rank 0's report state for the step being sampled (serving phase);
        None on every other rank. The capacity constants ride the first."""
        seq, ran = self.last
        summary, self.summary = self.summary, None
        declined, self.declined = self.declined, None
        live, self.summary_live = self.summary_live, None
        self.last = (None, False)
        if _rank(self.tp) > 0 or not runner.__dict__.get("warmup_done", False):
            return None
        cap = None
        if not self.capacity_sent:
            self.capacity_sent = True
            if self.capacity_desc is not None:
                cap = {self.slots or _MAX_REQS: self.capacity_desc}
        return ReportState(
            self,
            seq,
            ran,
            self.armed_state(),
            summary,
            cap,
            declined=declined,
            live=live,
        )

    def summary_faults(
        self, seq, rows: np.ndarray, live: tuple | None = None
    ) -> tuple[dict, list]:
        """Rank 0's reading of a served step's gathered summary, the watch's
        rules over each rank's row (Flash Ruling 211 L978): {program rank:
        class} and the lines to log. The liveness reads the marker lane where
        the program declares one; a row with no judged live row ("inputs
        invalid") is read for the timeout, cap, fill-over and marker lanes
        only. Lane 10 alone refuses nothing, nor does the span-clamp lane: a
        step where any rank's is not 0 is counted and logged with every rank's
        count and the step's request slots (``live``: its live requests and
        largest context)."""
        w = self.watch
        faults, lines = {}, []
        seen = set()
        if w.span_clamp is not None and len(rows):
            by_rank = {
                (self.summary_order[m] if m < len(self.summary_order) else m): int(
                    row[w.span_clamp]
                )
                for m, row in enumerate(rows)
            }
            clamped = sum(by_rank.values())
            if clamped:
                w.add_span_clamp(clamped)
                slots = self.slots or _MAX_REQS
                reqs = (
                    "live requests not recorded"
                    if live is None
                    else f"{live[0]} live of {slots} request slots, largest context "
                    f"{live[1]}"
                )
                lines.append(
                    f"SPAN CLAMP served step {seq}: {clamped} requests x QSA layers "
                    f"had landed slots past the span table (those slots left out), "
                    f"by rank {dict(sorted(by_rank.items()))} (meta row 0 lane "
                    f"{w.span_clamp}); {reqs}; counted, not refused"
                )
        for m, row in enumerate(rows):
            rank = self.summary_order[m] if m < len(self.summary_order) else m
            words, invalid = row[:8], bool(row[S_INVALID])
            cls = why = None
            if w.timeout_lane is not None and row[w.timeout_lane]:
                cls, why = (
                    "timeout",
                    f"{int(row[w.timeout_lane])} timed-out polls since bind",
                )
            elif w.refusal is not None and w.refusal.dropped(words):
                cls, why = "dropped", w.refusal.dropped(words)
            elif self.fill_over is not None and row[self.fill_over[0]]:
                word = int(row[self.fill_over[0]])
                names = [n for n, b in self.fill_over[1].items() if word & int(b)]
                cls, why = "fill_over", f"fill-over word {word} {names}"
            elif dead := w0_check.meta_not_live(
                words,
                w.marker is None and not invalid,
                w.marker,
                bounds=not invalid,
                rows=w.meta_rows,
            ):
                cls, why = "meta", f"meta not live: {dead}"
            elif not invalid and row[S_FIN]:
                cls, why = "fin", "ex.fin unlike the live rows' prediction"
            elif not invalid and row[S_NONFINITE]:
                cls, why = "nonfinite", "every judged live row non-finite"
            planted = int(row[S_PLANT])
            note = (
                f" (planted {FAULT_CLASSES[planted - 1]})"
                if 0 < planted <= len(FAULT_CLASSES)
                else ""
            )
            if cls is not None:
                faults[rank] = cls
                seen.add(cls)
                lines.append(f"SERVED FAULT step {seq}: rank {rank} {cls}: {why}{note}")
            if row[S_ROWFINITE]:
                lines.append(
                    f"ROWFINITE served step {seq}: rank {rank}: "
                    f"{int(row[S_ROWFINITE])} live rows flagged non-finite "
                    f"(diagnostic){note}"
                )
            if rank == 0:
                w.meta_steps += 1
                w.overflow_steps += bool(row[w0_check.META_OVERCAP])
                w.max_entries = max(w.max_entries, int(row[w0_check.META_ENTRIES]))
                w.max_sorted = max(w.max_sorted, int(row[w0_check.META_SORTED]))
                w.rowfinite_steps += bool(row[S_ROWFINITE])
                w.rowfinite_rows += int(row[S_ROWFINITE])
        w.timeout_steps += "timeout" in seen
        w.overcap_steps += "dropped" in seen
        w.meta_dead_steps += "meta" in seen
        w.fin_dead_steps += "fin" in seen
        w.nonfinite_steps += "nonfinite" in seen
        return faults, lines

    def fault_lane(self, cls: str) -> tuple[int, int]:
        """(summary lane, value) that plants a served-step fault of ``cls``,
        in the form this program's words state it."""
        w = self.watch
        if cls == "dropped":
            if w.refusal is not None and w.refusal.dropped_lane is None:
                return w0_check.META_ENTRIES, w.refusal.slots_cap + 1
            lane = w.refusal.dropped_lane if w.refusal is not None else None
            return (w0_check.META_DROPPED if lane is None else lane), 1
        if cls == "timeout" and w.timeout_lane is not None:
            return w.timeout_lane, 1
        if cls == "meta":
            if w.marker is not None:
                return w.marker[0], w.marker[1] + 1
            entries_hi = w0_check.meta_live_bounds(w.meta_rows)[0][1]
            return w0_check.META_ENTRIES, entries_hi + 1
        if cls == "fill_over" and self.fill_over is not None:
            return self.fill_over[0], int(min(self.fill_over[1].values()))
        lanes = {
            "fin": (S_FIN, 1),
            "nonfinite": (S_NONFINITE, 1),
            "rowfinite": (S_ROWFINITE, 3),
        }
        if cls not in lanes:
            raise ValueError(
                f"{ENV}: the program states no lane for a planted {cls} fault"
            )
        return lanes[cls]

    def fault_plant(self, rank: int, device) -> tuple[Any, int | None]:
        """This rank's planted served-step fault (``VLLM_TPU_W0_PLANT_FAULT``)
        as a plant operand, and the served step that carries it."""
        raw = envs.VLLM_TPU_W0_PLANT_FAULT
        if not raw:
            return None, None
        at, cls, step = parse_fault(raw)
        if at != rank:
            return None, None
        lane, value = self.fault_lane(cls)
        logger.warning(
            "q38 W0 test switch (rank %d): served step %d carries a planted %s "
            "fault (summary lane %d = %d)",
            rank,
            step,
            cls,
            lane,
            value,
        )
        code = PLANT_FAULT + FAULT_CLASSES.index(cls) + 1
        return w0_standin._upload_i32([code, lane, value, 0], device), step

    def write_marker(self, cls: str, e: BaseException) -> str | None:
        """Leaves this rank's marker before it raises on a step it cannot
        stand down from alone (Flash Ruling 211 L976): one JSON file a rank,
        ``w0-marker-<key>-r<rank>.json`` under ``VLLM_TPU_W0_MARKER_DIR``,
        written whole (a temporary file renamed over it, flushed and synced).
        Returns its path, None where it could not be written."""
        rank = _rank(self.tp)
        key = self.program.spec.export_key
        root = envs.VLLM_TPU_W0_MARKER_DIR
        path = os.path.join(root, f"w0-marker-{key}-r{rank}.json")
        body = {
            "class": cls,
            "rank": rank,
            "step": self.last[0],
            "key": key,
            "time": time.time(),
            "error": f"{type(e).__name__}: {e}",
        }
        try:
            os.makedirs(root, exist_ok=True)
            tmp = f"{path}.tmp{os.getpid()}"
            with open(tmp, "w") as fh:
                json.dump(body, fh)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp, path)
            fd = os.open(root, os.O_RDONLY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
        except OSError as err:
            logger.error("q38 W0 MARKER NOT WRITTEN (rank %d): %s; %s", rank, err, body)
            return None
        logger.error(
            "q38 W0 MARKER (%s, rank %d, W0 step %s): %s; %s; a process that starts "
            "and finds it does not load W0 until it is removed",
            cls,
            rank,
            body["step"],
            body["error"],
            path,
        )
        return path

    def check_markers(self, key: str) -> None:
        """At arm, before the bind: a marker of this program left by an
        earlier process keeps W0 not loaded on every rank (raised here; the
        load agreement makes it every rank's); under strict it is logged and
        ignored. A restart does not clear it."""
        found = marker_paths(key)
        if not found:
            return
        marks = []
        for path in found:
            try:
                with open(path) as fh:
                    marks.append((float(json.load(fh).get("time", 0)), path))
            except (OSError, ValueError, AttributeError):
                marks.append((float("inf"), path))
        path = min(marks)[1]
        try:
            with open(path) as fh:
                m = json.load(fh)
            what = f"{m.get('class')}, rank {m.get('rank')}, step {m.get('step')}"
        except (OSError, ValueError, AttributeError) as err:
            what = f"unreadable ({err})"
        # The earliest marker is the cause; a peer's later one sits beside it.
        why = f"marker: {what} ({path}; {len(found)} marker files)"
        if self.schedule.strict:
            logger.warning("q38 W0 %s; ignored under strict", why)
            return
        raise RuntimeError(why)

    def _entered(self, d: Pending, prepare) -> tuple[bool, Any]:
        """Whether every rank enters the program on this step, decided the same
        on every rank before any rank enters (Flash Ruling 208 L962): this
        rank reads the last program steps' words (``_drain_read``), then runs
        ``prepare`` (its rank-local work before entry, returning (value,
        refusal class or None)) unless it already holds a class, and the ranks
        agree (``_agree_entry``). Returns (True, the value) when no rank
        refused; else this rank takes the agreed refusal (``_stay_out``) and
        (False, None) is returned, stock serving the step on every rank."""
        cls = err = value = None
        try:
            pending = self.watch.waiting
            self._drain_read()
            if self.watch.disarmed is not None:
                cls = "disarmed"
            elif pending and self.watch.seen is not None:
                cls = "watch"
            else:
                value, cls = prepare()
        except Exception as e:
            cls, err = "error", e
        votes, desync = self._agree_entry(cls)
        if not votes and not desync:
            return True, value
        self._stay_out(d, cls, err, votes, desync)
        return False, None

    def _agree_entry(
        self, cls: str | None, classes: tuple[str, ...] = ENTRY_CLASSES
    ) -> tuple[dict[int, str], bool]:
        """Every rank's refusal class before entry, the same on every rank:
        one bitwise-OR all-reduce over the TP CPU group (gloo) of a word
        holding each rank's class code at its own bits, the low bits of the
        agreement's number and their complement (at the same count on every
        rank their ORs share no bit). Returns ({rank: class} of the ranks that
        refused, whether the ranks are at different counts). One rank alone
        (no TP group of more than one) is its own agreement. A word shorter
        than the group (one int64 at 8 ranks) all-reduces in fewer gloo
        transfers than a vector a rank. ``classes`` names the codes (the
        end of a serving shadow step agrees over ``SHADOW_CLASSES``)."""
        seq = self.entry_agreements
        self.entry_agreements += 1
        tp = self.tp
        if tp is None or int(tp.world_size) == 1:
            rank = 0 if tp is None else int(tp.rank_in_group)
            return ({} if cls is None else {rank: cls}), False
        rank, world = int(tp.rank_in_group), int(tp.world_size)
        import torch.distributed as dist

        t0 = time.perf_counter_ns()
        code = 0 if cls is None else classes.index(cls) + 1
        low = (1 << ENTRY_SEQ_BITS) - 1
        at = ENTRY_CODE_BITS * world
        bits = (
            (code << (ENTRY_CODE_BITS * rank))
            | ((seq & low) << at)
            | ((~seq & low) << (at + ENTRY_SEQ_BITS))
        )
        n = -(-(at + 2 * ENTRY_SEQ_BITS) // ENTRY_WORD_BITS)
        word = (1 << ENTRY_WORD_BITS) - 1
        v = torch.tensor(
            [(bits >> (ENTRY_WORD_BITS * i)) & word for i in range(n)],
            dtype=torch.int64,
        )
        dist.all_reduce(v, op=dist.ReduceOp.BOR, group=tp.cpu_group)
        got = sum(int(x) << (ENTRY_WORD_BITS * i) for i, x in enumerate(v.tolist()))
        self.entry_ns.append(time.perf_counter_ns() - t0)
        mask = (1 << ENTRY_CODE_BITS) - 1
        votes = {
            r: classes[c - 1]
            for r in range(world)
            if (c := (got >> (ENTRY_CODE_BITS * r)) & mask)
        }
        desync = ((got >> at) & (got >> (at + ENTRY_SEQ_BITS)) & low) != 0
        return votes, desync

    def _stay_out(self, d: Pending, cls, err, votes: dict, desync) -> None:
        """This rank's side of an agreed refusal before entry: a step only
        ``STEP_CLASSES`` refused goes to stock (counted ``dup_pages`` for
        ``spans``, ``capacity`` for ``capacity``); any other class or a
        desync keeps every rank out for the process
        (``entry_off``): the rank whose work raised takes it as a step error
        (``_step_failed``), a rank whose drain saw a cause or that sees
        another rank's refuses under the drain's class as ``_drain`` does, a
        ``fill`` vote makes every rank refuse as ``fill``, and every other
        rank not yet disarmed refuses as ``other_rank``. Rank 0
        logs the agreement."""
        # Under serve mode a serving step's spans refusal is the process's
        # (Flash Ruling 211 L979): the step after it is already flagged.
        steps = {
            c: v
            for c, v in STEP_CLASSES.items()
            if not (c == "spans" and self.mode == "serve" and d.phase == "serving")
        }
        process = desync or any(c not in steps for c in votes.values())
        refused = ", ".join(f"rank {r} {c}" for r, c in sorted(votes.items()))
        if desync:
            refused += f"{'; ' if refused else ''}ranks at different agreement counts"
        if self.tp is None or int(self.tp.rank_in_group) == 0:
            logger.warning(
                "q38 W0 ENTRY REFUSED (%s, agreement %d): %s; no rank enters the "
                "program; stock serves %s",
                d.phase,
                self.entry_agreements - 1,
                refused,
                "every later step" if process else "the step",
            )
        if not process:
            step_cls = next(c for c in steps if c in votes.values())
            self._count(d.phase, steps[step_cls])
            return
        self.entry_off = f"refused before entry: {refused}"
        if cls == "error":
            self._count(d.phase, "stock:device_error")
            self._step_failed(d.phase, err)
            return
        self._count(d.phase, "stock:disarmed")
        before = self.watch.disarmed
        if "watch" in votes.values():
            self.watch.disarm(True)
            refusal = self.watch.seen_class or "watch"
        elif "fill" in votes.values():
            self.watch.disarm_for(self.entry_off)
            refusal = "fill"
        else:
            self.watch.disarm_for(self.entry_off)
            refusal = "other_rank"
        if before is None:
            self._refuse(refusal, self.watch.disarmed)

    def _step(self, input_ids, positions, kw, plant, sink, host_pack=None, **ring):
        from vllm_torchtpu.runner import aot_timing

        start = time.perf_counter_ns() if aot_timing.CALLS_ON else 0
        with self._contexts(self._runner, self.tag):
            out = self.step_model(
                input_ids=input_ids,
                positions=positions,
                plant=plant,
                sink=sink,
                host_pack=host_pack,
                **ring,
                **kw,
            )
        if start:
            aot_timing.call_done(f"w0_step_model_{self.label}", start)
        return out

    def _watch_push(self, d: Pending, outs) -> None:
        """The step's meta words and rowfinite count, kept for ``_drain``."""
        self.program_steps += 1
        got = dict(zip(self.other_roles, outs[4:]))
        # Every rank reads its meta words (its experts' counts) and ex.fin,
        # checking its liveness (Flash Ruling 148 L711) and a step with every
        # live row non-finite (Flash Ruling 204 L945); the rowfinite flags are
        # the same on every rank, so rank 0 alone names their rows.
        self.watch.name_rows = self.tp is None or int(self.tp.rank_in_group) == 0
        self.watch.push(
            self.program_steps,
            d.phase,
            d.req_ids,
            self.k + 1,
            got.get("meta"),
            got.get("rowfinite"),
        )

    def _served_inputs(self, d: Pending, x) -> None:
        """Flash Ruling 210 L968 on a served program step the watch reads (the
        warm-up's under serve mode; serving steps read the summary's own
        judged rows, ``serve_summary``): a served step has no stock side to
        say its inputs are invalid, so this rank reads its entry streams
        ``x`` (the stock front's rows the program takes) for the live rows
        holding a non-finite value. Their requests are left out of the watch's
        reading of the step as a shadow step's are (``w0_check.step_inputs``):
        the all-rows-non-finite class, ex.fin's liveness and the rowfinite
        rows read the judged rows alone, and a step with none is not judged
        (the marker, cap, fill-over and timeout lanes, page 0 and the
        read-back are still read). A step whose live requests all have finite
        entry streams is read on all its live rows, as before this reading."""
        window = self.k + 1
        live_rows = d.num_reqs * window
        bad = w0_check.finite_rows(
            [("entry streams", _host(x, live_rows))], None, live_rows
        )["entry streams"]
        inputs = w0_check.step_inputs(bad, live_rows, window)
        if not inputs.excluded.size:
            return
        step = self.program_steps
        self.watch.count_served_inputs(d.phase, inputs)
        reqs = sorted(
            d.req_ids[q] if q < len(d.req_ids) else f"request {q}"
            for q in inputs.excluded.tolist()
        )
        log = logger.warning if d.phase == "serving" else logger.info
        log(
            "q38 W0 INPUTS INVALID (%s, served step, program step %d, rank %d, "
            "live %d): %d live rows hold a non-finite entry stream (rows %s), in "
            "%d requests%s; %s",
            d.phase,
            step,
            _rank(self.tp),
            d.num_reqs,
            int(inputs.invalid.size),
            w0_check.rows_text(inputs.invalid),
            int(inputs.excluded.size),
            "" if inputs.unjudged else f" {reqs}",
            "every live request: the step is not judged (no counters' liveness, "
            "no ex.fin liveness, no all-rows-non-finite class; the marker, cap, "
            "fill-over and timeout lanes, page 0 and the read-back are read)"
            if inputs.unjudged
            else f"the watch reads the other {int(inputs.judged.size)} live rows",
        )
        self.watch.judge(step, d.phase, d.req_ids, window, inputs.judged)

    def _drain_read(self) -> list[str]:
        """Reads the last program steps' words (their programs are enqueued
        before this one, so the reads wait on nothing later) and logs what
        they hold; returns the lines. What this rank saw that disarms is in
        ``watch.seen``."""
        if not self.watch.waiting:
            return []
        lines = self.watch.drain(lambda t: t.cpu().numpy())
        rank = 0 if self.tp is None else int(self.tp.rank_in_group)
        for line in lines:
            plain = line.startswith("META ") and "NOT LIVE" not in line
            log = logger.info if plain else logger.warning
            log("q38 W0 %s (rank %d)", line, rank)
        return lines

    def _drain(self) -> None:
        """``_drain_read``, then disarms the program when any rank's drain
        read a refusal (agreed by ``_any_rank``)."""
        if not self.watch.waiting:
            return
        lines = self._drain_read()
        before = self.watch.disarmed
        self.watch.disarm(self._any_rank(self.watch.seen is not None))
        if self.watch.disarmed is not None and lines:
            logger.error("q38 W0 disarmed: %s", self.watch.disarmed)
        if before is None and self.watch.disarmed is not None:
            self._refuse(self.watch.seen_class or "watch", self.watch.disarmed)

    def _any_rank(self, seen: bool) -> bool:
        """Whether any TP rank saw ``seen`` (a max over the TP CPU group; the
        ranks must disarm together, the program's call is collective). Inside
        a serving shadow step under serve mode this rank's own value: the step
        agrees once at its end (``_agree_shadow``)."""
        if self.late is not None or self.tp is None or int(self.tp.world_size) == 1:
            return seen
        import torch.distributed as dist

        t = torch.tensor([int(seen)], dtype=torch.int32)
        dist.all_reduce(t, op=dist.ReduceOp.MAX, group=self.tp.cpu_group)
        return bool(t.item())

    def _host_arrays(self, d: Pending):
        """The step's host-filled operands from the program's host builder
        (None without any)."""
        if self.host_pack is None:
            return None
        from vllm.forward_context import get_forward_context

        from vllm_torchtpu.runner.w0_interface import HostStep

        tables = self.owners.read(get_forward_context().attn_metadata)
        step = HostStep(
            d.num_reqs,
            tuple(d.ctx),
            **tables,
            rank=int(self.tp.rank_in_group),
            kv_scales=self.kv_scales,
            rope=self.rope_rows,
        )
        return self.program.host_step(step)

    def _upload(self, arrays):
        """The host operands packed and uploaded as one int32 operand."""
        if arrays is None:
            return None
        return torch.from_numpy(self.host_pack.pack(arrays)).to(self._runner.device)

    def _host(self, d: Pending):
        return self._upload(self._host_arrays(d))

    def _shadow_step(self, runner, input_ids, positions, kw, d: Pending):
        """Save (``_shadow_prepare``), the ranks' entry agreement, the step
        model (its sink rows into the private buffer), swap, the stock
        program serving the step, compare; None when the ranks agreed to stay
        out. The program's rows and sink are its returned values; its pool
        writes are by plain ref, which neither torch nor PJRT orders a host
        read after, so the written spans are read only by the compare program
        enqueued after the swap (the device runs programs in order)."""
        from vllm_torchtpu.utils import synchronize_tensors

        self.shadows += d.phase == "serving"
        planted = self.schedule.planted(self.shadows) if d.phase == "serving" else None
        entered, sp = self._entered(d, lambda: self._shadow_prepare(d, positions, kw))
        if not entered:
            return None
        if self.mode == "serve" and d.phase == "serving":
            self.late = []
        pages, rb_pages, rb_before = sp.pages, sp.rb_pages, sp.rb_before
        indices, read, host_pack = sp.indices, sp.read, sp.host_pack
        kv, keys, key_dev = self.kv, self.keys, sp.key_dev
        kv_pages, kv_pages_d, kv_rows_d = sp.kv_pages, sp.kv_pages_d, sp.kv_rows_d
        if planted == "stale":
            self.stale_program(self.pool, pages)
            synchronize_tensors([self.pool])
        times: dict[str, tuple[int, int]] = {}
        if sp.reject_span is not None:
            times["reject"] = sp.reject_span
        if sp.arrays is not None:
            times["host"], times["pack"] = sp.host_span, sp.pack_span
        if sp.oracle_span is not None:
            times["oracle"] = sp.oracle_span
        if sp.fill_span is not None:
            times["fill_e"] = sp.fill_span
        t = time.perf_counter_ns()
        tables = self.fill_program(
            indices, read, kw["context_lens"], positions, kw["valid_tokens"]
        )
        synchronize_tensors(list(tables))
        times["fill"] = (t, time.perf_counter_ns())
        plant = self.plants[planted]
        if self.schedule.pieces:
            outs = self._pieces(
                input_ids, positions, kw, tables, plant, host_pack, times
            )
        else:
            t = time.perf_counter_ns()
            outs = self._step(
                input_ids, positions, kw, plant, self.shadow_sink, host_pack
            )
            times["dispatch"] = (t, time.perf_counter_ns())
            synchronize_tensors(list(outs[:4]))
            times["dry"] = (t, time.perf_counter_ns())
        mixed_w, streams_w, x, sink_w = outs[:4]
        self._watch_push(d, outs)
        self.page0_program(self.pool, self.page0_bufs[1], self.page0_pages)
        self.swap_program(self.pool, self.save_buf, pages)
        if kv is not None:
            kv.swap(self.pool, kv.buf, kv_pages_d, kv_rows_d)
        for part, pd, rd, *_ in key_dev:
            part.swap(self.pool, part.buf, pd, rd)
        if sp.ple_dev is not None:
            self.ple.swap(self.pool, self.ple.buf, *sp.ple_dev)
        synchronize_tensors([self.save_buf, self.pool])
        rb = self._readback_after(rb_pages, rb_before, d, f"shadow step {self.shadows}")
        self._log_page0(d, sp, rb)
        t = time.perf_counter_ns()
        if self.token_form:
            with self._contexts(runner, f"{self.tag}_stock"):
                mixed_s, streams_s = self.stock_model(
                    input_ids=input_ids, positions=positions, **kw
                )
        else:
            with (
                self._contexts(runner, f"{self.tag}_stock"),
                _ple_held_off(runner.model.model.layers[FIRST_LAYER]),
            ):
                mixed_s, streams_s = self.stock_model(
                    x=x, input_ids=input_ids, positions=positions, **kw
                )
        synchronize_tensors([mixed_s, streams_s])
        times["stock"] = (t, time.perf_counter_ns())
        self._log_times(d, times)
        self._bound_dry_run(d, times)
        stats = self.compare_program(self.pool, self.save_buf, pages)
        planes = []
        if kv is not None:
            kv_stats = kv.compare(self.pool, kv.buf, kv_pages_d, kv_rows_d)
            planes.append(
                (
                    kv.cls.name,
                    kv_stats,
                    np.nonzero(kv_pages >= 0)[0],
                    [name for name, _, _ in kv.cls.regions],
                    int(kv.buf.shape[1] * kv.buf.shape[2]),
                )
            )
        key_rows = []
        for (part, pd, rd, at, lay), (_, pages_h, _, _) in zip(key_dev, sp.key_spans):
            key_rows.append(
                (
                    f"{keys.cls.name}.{part.name}",
                    part.compare(self.pool, part.buf, pd, rd),
                    lay,
                    at,
                    tuple(k for k, _ in part.row_spec),
                    pages_h,
                    None,
                )
            )
        if sp.ple_dev is not None:
            ple_pages = sp.ple_pages
            h, w = len(self.ple_first), self.k + 1
            span = np.arange(ple_pages.size)
            key_rows.append(
                (
                    "ple",
                    self.ple.compare(self.pool, self.ple.buf, *sp.ple_dev),
                    (span // h) % w,
                    np.nonzero(ple_pages >= 0)[0],
                    tuple(k for k, _ in self.ple.row_spec),
                    ple_pages,
                    span // (h * w),
                )
            )
        t_w, t_s = self.top1_program(mixed_w, mixed_s)
        sink_s = self.sink
        synchronize_tensors(
            [mixed_w, streams_w, sink_w, mixed_s, streams_s, stats, t_w, t_s, sink_s]
            + [p[1] for p in planes]
            + [k[1] for k in key_rows]
        )
        live_rows = d.num_reqs * (self.k + 1)
        mixed = (_host(mixed_w, live_rows), _host(mixed_s, live_rows))
        streams = (_host(streams_w, live_rows), _host(streams_s, live_rows))
        # Before the drain, whose refusal raises under strict: the line is the
        # step's only reading of stock's side when the watch refuses it.
        finite, bad = self._log_finite(
            d, sp, _host(x, live_rows), mixed, streams, outs, stats, live_rows
        )
        inputs = w0_check.step_inputs(bad["entry streams"], live_rows, self.k + 1)
        inputs = self._judge(d, inputs, bad, finite)
        self._drain()
        # The program's sink row past the step's last (pad request 64's, row
        # 256) has no writer and varies between calls (Flash Ruling 167 L799):
        # the check reads the step's rows only.
        if int(sink_w.shape[0]) > int(self.binding.rows):
            raise RuntimeError(
                f"{ENV}: the sink compare would read {int(sink_w.shape[0])} rows, past "
                f"the step's {int(self.binding.rows)}"
            )
        if inputs.unjudged:
            self._log_unjudged(d, inputs, planted)
            return mixed_s, streams_s
        # Each class's compare stats hold a row per span slot, zeros where the
        # slot is unused: the GDN spans lie layer-major over every request
        # slot and the KV spans pair-major over the table's width, so the
        # used spans are picked by index, not as the first rows. The spans of
        # the requests left out (their slots, their pages) are not compared.
        slots = sp.gdn_pages.size // len(self.gdn_prefixes)
        gdn_at = np.nonzero(
            (sp.gdn_pages >= 0)
            & ~np.isin(np.arange(sp.gdn_pages.size) % slots, inputs.left_out)
        )[0]
        left = (
            self._left_out_pages(d, inputs)
            if inputs.left_out.size and (kv is not None or keys is not None)
            else np.zeros(0, np.int64)
        )

        def kept(pages, at):
            return at[~np.isin(pages[at], left)]

        plane_stats = []
        for n, st, at, nm, b in planes:
            at = kept(sp.kv_pages, at)
            plane_stats.append((n, st.cpu().numpy()[at], int(at.size), nm, b))
        norm_stats = []
        for n, st, ly, at, k, pages_h, req in key_rows:
            # The PLE spans carry their request slot: a left-out request's
            # spans are not compared.
            if req is None:
                at = kept(pages_h, at)
            else:
                at = at[~np.isin(req[at], inputs.left_out)]
            norm_stats.append((n, st.cpu().numpy()[at], ly[at], int(at.size), k))
        verdict = w0_check.shadow_verdict(
            mixed=mixed,
            streams=streams,
            top1=(t_w.cpu().numpy(), t_s.cpu().numpy()),
            # A private sink: the stock step writes no selection to compare.
            sink=None
            if self.private_sink
            else (_host(sink_w, int(sink_w.shape[0])), _host(sink_s, live_rows)),
            written=[
                (
                    "gdn",
                    stats.cpu().numpy()[gdn_at],
                    int(gdn_at.size),
                    w0_check.region_bounds(self.gdn_class.regions),
                )
            ],
            live_rows=live_rows,
            ctx=[c for c in d.ctx for _ in range(self.k + 1)],
            planes=plane_stats,
            row_norms=norm_stats,
            sink_lens=[c + self.k + 1 for c in d.ctx for _ in range(self.k + 1)],
            sink_ratio=self.binding.ratio,
            judged=inputs.judged if inputs.left_out.size else None,
        )
        self._log_shadow(d, verdict, planted, inputs)
        return mixed_s, streams_s

    def _judge(self, d: Pending, inputs, bad: dict, finite: str):
        """Flash Ruling 210 L968 and Flash Ruling 213 L985 on a shadow step, on
        every rank: leaves out the requests with finite entry streams that
        hold a row non-finite on both sides (both non-finite), logs a step
        whose every request has invalid inputs ("inputs invalid", with the
        FINITE counts), one judged with requests left out for their inputs
        (the rows and the requests by name) and the both non-finite requests
        by name (``_log_both``), counts them, and hands the watch the judged
        rows and the row refusals its drain reads: rows with finite entry
        streams non-finite on the program's side alone
        (``ROWS_PROGRAM_ONLY``) or on stock's alone (``ROWS_STOCK_ONLY``).
        Returns the step's inputs with the both non-finite requests left
        out."""
        window = self.k + 1
        step = self.program_steps
        rank = 0 if self.tp is None else int(self.tp.rank_in_group)

        def names(reqs) -> list:
            return [
                d.req_ids[q] if q < len(d.req_ids) else f"request {q}"
                for q in sorted({int(r) for r in reqs})
            ]

        program_only, stock_only, both_rows = w0_check.judged_sides(bad, inputs.judged)
        inputs = w0_check.both_nonfinite(inputs, both_rows)
        left_out = names(inputs.excluded)
        both = names(inputs.both)
        self.watch.count_inputs(d.phase, inputs, left_out, both)
        log = logger.warning if d.phase == "serving" else logger.info
        if inputs.all_invalid:
            log(
                "q38 W0 INPUTS INVALID (%s, shadow %d, program step %d, rank %d, "
                "live %d): every live request holds a row whose entry stream is "
                "non-finite (%s); the step is not judged: no compare, no "
                "counters' liveness, no all-rows-non-finite class; the read-back, "
                "page 0 and the timeout lane are read",
                d.phase,
                self.shadows,
                step,
                rank,
                d.num_reqs,
                finite,
            )
        elif inputs.excluded.size:
            log(
                "q38 W0 ROWS EXCLUDED (%s, shadow %d, program step %d, rank %d, "
                "live %d): %d live rows hold a non-finite entry stream (rows %s), "
                "in %d requests %s; their %d rows and their written state are left "
                "out of the compare on both sides; judged on %d rows of %d requests",
                d.phase,
                self.shadows,
                step,
                rank,
                d.num_reqs,
                int(inputs.invalid.size),
                w0_check.rows_text(inputs.invalid),
                int(inputs.excluded.size),
                left_out,
                int(inputs.excluded.size) * window,
                int(inputs.judged.size),
                d.num_reqs - int(inputs.left_out.size),
            )
        if inputs.both.size:
            self._log_both(d, inputs, both_rows, both, step, rank)
        refusals = []
        program_only, stock_only, _ = w0_check.judged_sides(bad, inputs.judged)
        for cls, rows, label, side in (
            (
                w0_check.ROWS_PROGRAM_ONLY,
                program_only,
                "PROGRAM ONLY",
                "the program's side alone (entry streams and stock finite)",
            ),
            (
                w0_check.ROWS_STOCK_ONLY,
                stock_only,
                "STOCK ONLY",
                "stock's side alone (entry streams and the program finite)",
            ),
        ):
            if not rows.size:
                continue
            what = (
                f"{rows.size} judged rows non-finite on {side} at {d.phase} step {step}"
            )
            refusals.append(
                (
                    cls,
                    what,
                    f"{label} {d.phase} step {step}: {rows.size} judged rows (rows "
                    f"{w0_check.rows_text(rows)}, requests "
                    f"{names(rows // window)}) non-finite on {side}; the program is "
                    "disarmed for the rest of the run",
                )
            )
        self.watch.judge(step, d.phase, d.req_ids, window, inputs.judged, refusals)
        return inputs

    def _log_both(self, d: Pending, inputs, rows, names, step: int, rank: int):
        """The requests left out as both non-finite (Flash Ruling 213 L985):
        expected in warm-up, whose pool is uninitialised past what the warm-up
        wrote; on a serving step a served fault (stock's result non-finite
        from a finite entry stream), logged at warning with the requests by
        name. Neither refuses."""
        rows = np.asarray(rows, np.int64)
        if d.phase == "serving":
            logger.warning(
                "q38 W0 SERVED FAULT both non-finite (serving, shadow %d, program "
                "step %d, rank %d, live %d): %d requests %s hold a row with finite "
                "entry streams whose stock result is non-finite, the program's too "
                "(rows %s); left out of the compare on both sides and of the pass "
                "and fail counts; no refusal",
                self.shadows,
                step,
                rank,
                d.num_reqs,
                int(inputs.both.size),
                names,
                w0_check.rows_text(rows),
            )
            return
        logger.info(
            "q38 W0 BOTH NON-FINITE (%s, shadow %d, program step %d, rank %d, live "
            "%d): %d requests %s hold a row with finite entry streams non-finite on "
            "both stock's and the program's side (rows %s); left out of the compare "
            "on both sides and of the pass and fail counts; expected in warm-up "
            "(the pool is uninitialised past what the warm-up wrote)",
            d.phase,
            self.shadows,
            step,
            rank,
            d.num_reqs,
            int(inputs.both.size),
            names,
            w0_check.rows_text(rows),
        )

    def _left_out_pages(self, d: Pending, inputs) -> np.ndarray:
        """The pool pages a judged step's left-out requests (of either class)
        write through: the pages their QSA owner tables name, less every page
        a judged request's tables name (a table row can hold stale entries
        past its blocks) and page 0 (the pads)."""
        from vllm.forward_context import get_forward_context

        tables = self.owners.read(get_forward_context().attn_metadata)
        left = inputs.left_out
        judged = np.setdiff1d(np.arange(d.num_reqs), left)
        out = [t[:, left].reshape(-1) for t in tables.values()]
        keep = [t[:, judged].reshape(-1) for t in tables.values()]
        return np.setdiff1d(np.concatenate(out), np.concatenate([*keep, [0]]))

    def _log_unjudged(self, d: Pending, inputs, planted: str | None) -> None:
        """A shadow step not judged (Flash Ruling 210 L968): no verdict, so it
        counts neither as a pass nor as a failure, and a plant on it is
        neither caught nor missed."""
        counts = w0_check.gate3_counts(inputs, None)
        if not planted:
            self.watch.count_gate3(d.phase, counts)
        if self.tp is not None and int(self.tp.rank_in_group) != 0:
            return
        why = (
            "inputs invalid"
            if inputs.all_invalid
            else f"no request left to compare ({int(inputs.excluded.size)} inputs "
            f"invalid, {int(inputs.both.size)} both non-finite)"
        )
        logger.info(
            "q38 W0 SHADOW %s (%s, shadow %d, %d requests): gate 3 %s%s; %s, no "
            "compare",
            f"PLANT UNJUDGED ({planted})" if planted else "UNJUDGED",
            d.phase,
            self.shadows,
            d.num_reqs,
            w0_check.gate3_text(counts),
            f"; fill {d.fill}" if d.fill else "",
            why,
        )

    def _shadow_prepare(self, d: Pending, positions, kw):
        """A shadow step's rank-local work before entry: the device's
        contexts, the program's capacity check on them, for a program that
        fills its QSA tables on the device that fill alone against the host
        builder at those contexts (``_fill_check``), the GDN spans saved,
        gate 4's before-checksums, the host operands and the write set (from
        the host builder's tables), the check that its spans can be saved and
        restored, the KV and key spans saved, the host pack uploaded, the
        device queue drained. Returns (``ShadowPrep``, None), (None,
        "capacity") on a step the program's tables cannot hold, (None, "fill")
        on a serving step whose device fill differs from the builder, or
        (None, "spans") on a serving step whose spans cannot be saved and
        restored; the pool is not written."""
        from vllm.forward_context import get_forward_context

        from vllm_torchtpu.utils import synchronize_tensors

        reject_span = self._true_context(d)
        if self._capacity(d):
            return None, "capacity"
        oracle = oracle_span = fill_span = None
        if self.fill_export is not None:
            t = time.perf_counter_ns()
            oracle = self._oracle_arrays(d)
            oracle_span = (t, time.perf_counter_ns())
            cls, fill_span = self._fill_check(d, kw, oracle)
            if cls:
                return None, cls
        md = get_forward_context().attn_metadata
        indices = [md[p].mamba_state_indices for p in self.gdn_prefixes]
        read = md[self.gdn_prefixes[0]].mamba_slot_read_offsets
        pages = self.save_program(
            self.pool,
            self.save_buf,
            indices,
            read,
            kw["context_lens"],
            positions,
            kw["valid_tokens"],
        )
        # Gate 4 on the shadow step: the sampled untouched pages (wholly past
        # each live request's context) before the dry run and after the swap
        # back, before stock runs; a page the program wrote outside its saved
        # set is not swapped back and shows here.
        rb_pages, rb_before = self._readback_before(kw)
        pages_h = pages.cpu().numpy()
        t_host = time.perf_counter_ns()
        arrays = self._host_arrays(d)
        host_span = (t_host, time.perf_counter_ns())
        # The write sets' tables: the host pack's, or the builder's tables the
        # device fill was just checked equal to.
        tabs = arrays if oracle is None else oracle
        kv = self.kv
        kv_pages = kv_rows = np.zeros(0, np.int32)
        kv_pages_d = kv_rows_d = None
        if kv is not None:
            kv_pages, kv_rows = kv.source.spans(tabs)
        keys = self.keys
        key_spans = []
        if keys is not None:
            key_spans = list(zip(keys.parts, keys.source.spans(tabs)))
            key_spans = [(part, (p, r), lay) for part, (p, r, lay) in key_spans]
        more = [(part.name, p, r, part.span_rows) for part, (p, r), _ in key_spans]
        ple_dev, ple_pages = None, np.zeros(0, np.int32)
        if self.ple is not None:
            ple_dev = self.ple.save(
                self.pool,
                self.ple.buf,
                md[self.ple_prefix].mamba_ckpt_indices,
                kw["valid_tokens"],
                self.ple_first_d,
            )
            ple_pages = ple_dev[0].cpu().numpy()
            more.append(
                ("ple", ple_pages, ple_dev[1].cpu().numpy(), self.ple.span_rows)
            )
        why = disjoint_spans(pages_h, kv_pages, kv_rows, more)
        if why and d.phase == "warmup":
            # The warm-up's dummy batches share pages, which hold no request's
            # data yet: the step runs so that every program it needs compiles,
            # and its verdict is not taken (warm-up verdicts never are).
            logger.info(
                "q38 W0 shadow (warmup): %s; the programs run to compile, the "
                "compare is not read",
                why,
            )
        elif why:
            logger.warning(
                "q38 W0 shadow (%s, rank %d): %s; this rank refuses the step "
                "before entry",
                d.phase,
                0 if self.tp is None else int(self.tp.rank_in_group),
                why,
            )
            return None, "spans"
        if kv is not None:
            dev = self._runner.device
            kv_pages_d = torch.from_numpy(kv_pages).to(dev)
            kv_rows_d = torch.from_numpy(kv_rows).to(dev)
            kv.save(self.pool, kv.buf, kv_pages_d, kv_rows_d)
        key_dev = []
        for part, (p, r), lay in key_spans:
            dev = self._runner.device
            pd, rd = torch.from_numpy(p).to(dev), torch.from_numpy(r).to(dev)
            part.save(self.pool, part.buf, pd, rd)
            key_dev.append((part, pd, rd, np.nonzero(p >= 0)[0], lay))
        t_pack = time.perf_counter_ns()
        host_pack = self._upload(arrays)
        pack_span = (t_pack, time.perf_counter_ns())
        self.page0_program(self.pool, self.page0_bufs[0], self.page0_pages)
        # Each program timed from its enqueue to its outputs ready (Ruling 132
        # L620), with the device queue drained before each.
        synchronize_tensors(
            [
                self.save_buf,
                self.pool,
                self.page0_bufs[0],
                *([kv.buf] if kv else []),
                *(k[0].buf for k in key_dev),
                *([self.ple.buf] if self.ple is not None else []),
            ]
        )
        gdn0: tuple[int, ...] = ()
        if pages_h.size and int(pages_h[0]) >= 0:
            gdn0 = tuple(
                w0_check.nonfinite_words(
                    self.save_buf[0].cpu().numpy(),
                    [(lo, hi) for _, lo, hi in self.gdn_class.regions],
                )
            )
        return (
            ShadowPrep(
                indices=indices,
                read=read,
                pages=pages,
                gdn_pages=pages_h,
                rb_pages=rb_pages,
                rb_before=rb_before,
                arrays=arrays,
                host_span=host_span,
                host_pack=host_pack,
                pack_span=pack_span,
                kv_pages=kv_pages,
                kv_rows=kv_rows,
                kv_pages_d=kv_pages_d,
                kv_rows_d=kv_rows_d,
                key_dev=key_dev,
                key_spans=[(part, p, r, lay) for part, (p, r), lay in key_spans],
                gdn0=gdn0,
                reject_span=reject_span,
                oracle_span=oracle_span,
                fill_span=fill_span,
                ple_dev=ple_dev,
                ple_pages=ple_pages,
            ),
            None,
        )

    def _oracle_arrays(self, d: Pending) -> dict[str, np.ndarray]:
        """The host builder's tables at the step's contexts (``d.ctx``, the
        true ones after ``_true_context``) for each table the device fill lays
        (``Program.oracle_step``), over the owners' block tables read on the
        host and the rotary rows the fill's bind operand holds."""
        from vllm.forward_context import get_forward_context

        from vllm_torchtpu.runner.w0_interface import HostStep

        tables = self.owners.read(get_forward_context().attn_metadata)
        rope = self.rope_rows
        if self.fill_positions is not None:
            rope = rope[: self.fill_positions]
        step = HostStep(
            d.num_reqs,
            tuple(d.ctx),
            **tables,
            rank=0 if self.tp is None else int(self.tp.rank_in_group),
            kv_scales=self.kv_scales,
            rope=rope,
        )
        return self.program.oracle_step(step)

    def _fill_check(self, d: Pending, kw, oracle) -> tuple[str | None, tuple]:
        """Runs the program's device fill alone (``fill_export``) on the step's
        own inputs and compares its tables, this rank's, with the host
        builder's at the true context (``oracle``), bit for bit (Flash Ruling
        211 L974 (B)). Returns (the class this rank votes before entry, or
        None; the span of the run and its read-back): the fill's overflow word
        set is ``capacity``, the step left to stock on every rank (Flash
        Ruling 213 L986); a table unlike the builder's is ``fill`` on a
        serving step (W0 off for the process), and on a warm-up step it is
        logged and the step runs (warm-up verdicts are not taken). Every rank
        logs one line a step: the outcome, and the first differing tables with
        their first differing words."""
        from vllm.forward_context import get_forward_context

        from vllm_torchtpu.runner.w0_program import fill_differences

        md = get_forward_context().attn_metadata
        tabs = []
        for n in self.owners.names:
            tabs += [md[n].block_tables, md[n].seq_lens]
        t = time.perf_counter_ns()
        outs = self.fill_check_program(
            kw["context_lens"], kw["valid_tokens"], *self.fill_bound, *tabs
        )
        got = {o.name: x.cpu().numpy() for o, x in zip(self.fill_export.outputs, outs)}
        span = (t, time.perf_counter_ns())
        rank = 0 if self.tp is None else int(self.tp.rank_in_group)
        ctx = float(np.mean(d.ctx)) if d.ctx else 0.0
        where = (
            f"{d.phase}, shadow {self.shadows}, rank {rank}, live {d.num_reqs}, "
            f"mean ctx {ctx:.0f}"
        )
        over = int(np.asarray(got[self.fill_export.over]).reshape(-1)[0])
        if over:
            bits = {} if self.watch.fill_over is None else self.watch.fill_over[1]
            named = ", ".join(w0_check.over_bits(over, bits))
            self.watch.count_fill(d.phase, "over")
            d.fill = f"over {over} ({named})"
            logger.warning(
                "q38 W0 FILL OVER (%s): the device fill alone sets its overflow word "
                "%d (%s) on the step's inputs; this rank refuses the step before "
                "entry, stock runs it (class capacity)",
                where,
                over,
                named,
            )
            return "capacity", span
        names = [o.name for o in self.fill_export.laid]
        diffs = fill_differences(got, oracle, names)
        if not diffs:
            self.watch.count_fill(d.phase, "equal")
            d.fill = f"equal ({len(names)} tables)"
            logger.info(
                "q38 W0 FILL EQUAL (%s): the device fill alone lays its %d tables "
                "equal to the host builder's at the true context, bit for bit; "
                "overflow word 0",
                where,
                len(names),
            )
            return None, span
        self.watch.count_fill(d.phase, "different")
        refuse = d.phase == "serving"
        d.fill = (
            f"different ({len(diffs)} of {len(names)} tables, first "
            f"{diffs[0].partition(':')[0]})"
        )
        logger.warning(
            "q38 W0 FILL DIFFERS (%s): %d of %d tables of the device fill alone "
            "differ from the host builder's at the true context: %s; %s",
            where,
            len(diffs),
            len(names),
            "; ".join(diffs[:6]),
            "this rank refuses the step before entry (class fill: W0 off for the "
            "process)"
            if refuse
            else "warm-up: not a refusal (warm-up verdicts are not taken), the "
            "step runs",
        )
        return ("fill" if refuse else None), span

    def _capacity(self, d: Pending) -> str:
        """Why the program's tables cannot hold the step's live contexts (the
        program's capacity check, Flash Ruling 213 L986: a request that needs
        more than gcap groups, contexts within 4 tokens of the model's length
        limit), or "". The check is the same on every rank; the ranks still
        agree on it before entry (class ``capacity``), stock runs the step on
        every rank, and a later step without the request enters again."""
        if self.capacity_check is None or not d.ctx:
            return ""
        why = self.capacity_check(d.ctx)
        if why:
            top = int(np.argmax(d.ctx))
            logger.warning(
                "q38 W0 CAPACITY (%s, rank %d, live %d): %s (largest context %d, "
                "request %s); this rank refuses the step before entry, stock runs "
                "it",
                d.phase,
                0 if self.tp is None else int(self.tp.rank_in_group),
                d.num_reqs,
                why,
                int(d.ctx[top]),
                d.req_ids[top] if top < len(d.req_ids) else f"request {top}",
            )
        return why

    def _true_context(self, d: Pending) -> tuple[int, int] | None:
        """Sets the shadow step's contexts (``d.ctx``) to the device's (Flash
        Ruling 211 L974 (A)). Under async scheduling with drafts the host's
        computed tokens count every draft of the step before as accepted, and
        the device subtracts each request's rejected drafts from its sequence
        length and positions before the forward (tpu_runner.py,
        ``subtract_num_rejected_tokens``, keyed by ``req_id_to_index_copy``);
        the host builder reads the contexts, so this step waits for the
        previous step's rejected-draft counts (a host copy of
        ``spec_decode_num_rejected_tokens``) and subtracts them the same way,
        under the same condition. Returns the wait's span, None where the
        device corrects nothing."""
        pre = self._runner._pre_async_results if self.async_spec else None
        if (
            pre is None
            or pre.spec_decode_num_rejected_tokens is None
            or not pre.req_id_to_index_copy
        ):
            return None
        t = time.perf_counter_ns()
        counts = pre.spec_decode_num_rejected_tokens.cpu().numpy()
        span = (t, time.perf_counter_ns())
        rejected = []
        for req_id in d.req_ids[: len(d.ctx)]:
            pos = pre.req_id_to_index_copy.get(req_id)
            rejected.append(0 if pos is None else int(counts[pos]))
        rejected += [0] * (len(d.ctx) - len(rejected))
        d.ctx = [c - r for c, r in zip(d.ctx, rejected)]
        d.rejected = tuple(rejected)
        return span

    def _pieces(self, input_ids, positions, kw, tables, plant, host_pack, times):
        """The step model's work as programs of their own, each timed: the
        stock front, then the program call on its streams and the fill's
        tables. Returns the step model's outputs."""
        from vllm_torchtpu.utils import synchronize_tensors

        t = time.perf_counter_ns()
        with self._contexts(self._runner, f"{self.tag}_front"):
            x = self.front_model(input_ids=input_ids, positions=positions, **kw)
        synchronize_tensors([x])
        times["front"] = (t, time.perf_counter_ns())
        t = time.perf_counter_ns()
        with self._contexts(self._runner, f"{self.tag}_call"):
            mixed, streams, rows, *others = self.call_model(
                x=x,
                plant=plant,
                sink=self.shadow_sink,
                host_pack=host_pack,
                **dict(zip(w0_tables.FILL_ORDER, tables)),
            )
        synchronize_tensors([mixed, streams, rows])
        times["call"] = (t, time.perf_counter_ns())
        return (mixed, streams, x, rows, *others)

    # The pieces of a shadow step's line (Ruling 132 L620): key, label.
    TIME_PIECES = (
        (
            "reject",
            "wait for the previous step's rejected-draft counts (the builder's "
            "true context; Flash Ruling 211 L974)",
        ),
        ("host", "W0 host step (owner tables read, Compare's builder; L599)"),
        ("pack", "W0 host pack and upload (L599)"),
        (
            "oracle",
            "W0 host builder at the true context (owner tables read; the device "
            "fill's oracle)",
        ),
        ("fill_e", "W0 device fill alone (the stored fill export) and its read-back"),
        ("front", "stock front (embedding, layer 0, PLE; once, shared)"),
        ("fill", "W0 table fill (alone, no writes)"),
        ("call", "W0 program call alone (dry run, writes restored)"),
        (
            "dispatch",
            "W0 step model call to its return on the host (dispatch; for a device "
            "fill its step inputs from the forward context)",
        ),
        ("dry", "W0 step model dry run (front + fill + program, writes restored)"),
        (
            "stock",
            "stock layers 1-47 + mixer (their in-layer table work included; the "
            "runner's step metadata, built before the forward and read by both "
            "sides, in neither)",
        ),
    )

    def _bound_dry_run(self, d: Pending, times: dict) -> None:
        """Disarms W0 on every rank once a serving shadow step's dry run (the
        step model, or its front and program call apart) took longer than the
        bound on any rank (Flash Ruling 170 L814), a refusal (``_refuse``);
        the step itself completes, stock serving it. The rank over the bound
        logs the step's pieces and its host phases (Flash Ruling 193 L897:
        whether the excess coincided with a host stall)."""
        if d.phase != "serving" or self.watch.dry_bound_ms is None:
            return
        keys = ("dry",) if "dry" in times else ("front", "call")
        ms = sum(times[k][1] - times[k][0] for k in keys) / 1e6
        self.watch.dry_ms.append(ms)
        why = self.watch.dry_run(d.phase, self.shadows, ms)
        if why is not None:
            from vllm_torchtpu.runner import host_phases

            pieces = {k: round((e - b) / 1e6, 3) for k, (b, e) in times.items()}
            phases = host_phases.step_phases()
            logger.warning(
                "q38 W0 DRY RUN OVER BOUND (rank %d): %s; the step's pieces (ms) %s; "
                "host phases (us) %s",
                0 if self.tp is None else int(self.tp.rank_in_group),
                why,
                pieces,
                "not recorded (VLLM_TPU_HOST_PHASES=0)"
                if phases is None
                else f"this step before the forward {phases[0]}, the step before "
                f"{phases[1]}",
            )
        if self._any_rank(why is not None):
            self._refuse("dry_bound", why or "a dry run over its bound on another rank")

    def _log_times(self, d: Pending, times: dict) -> None:
        """One line a shadow step on every rank: each piece's time from
        enqueue to outputs ready (the queue drained before it), raw and as a
        running median over the serving shadow steps past the first
        ``TIMES_SKIP`` calls, with the step's live count and mean context.
        With ``pieces`` the front, fill and program call are apart; without,
        the step model's dry run and the fill alone."""
        from vllm_torchtpu.runner import host_phases

        parts = []
        for key, label in self.TIME_PIECES:
            if key not in times:
                continue
            start, end = times[key]
            host_phases.span(f"w0_{key}", start, end)
            ms = (end - start) / 1e6
            if d.phase == "serving":
                self.times.add(key, ms)
            med, n = self.times.median(key)
            parts.append(
                f"{label} {ms:.3f} ms (median "
                f"{'-' if med is None else f'{med:.3f}'} over {n})"
            )
        ctx = float(np.mean(d.ctx)) if d.ctx else 0.0
        rank = 0 if self.tp is None else int(self.tp.rank_in_group)
        rejected = np.asarray(d.rejected, np.int64)
        logger.info(
            "q38 W0 SHADOW TIMES (%s, shadow %d, rank %d): live %d, mean ctx %.0f "
            "(%s); %s",
            d.phase,
            self.shadows,
            rank,
            d.num_reqs,
            ctx,
            "no rejected-draft counts read"
            if not rejected.size
            else f"{int((rejected > 0).sum())} requests' contexts lowered by "
            f"{int(rejected.sum())} rejected drafts of the step before",
            "; ".join(parts),
        )

    def _log_shadow(self, d: Pending, verdict, planted: str | None, inputs) -> None:
        """A judged shadow step's verdict with gate 3's columns (Flash Ruling
        213 L985): its requests judged and equal or judged and different (the
        verdict places them all), left out for invalid inputs, left out as
        both non-finite."""
        if d.phase == "serving":
            self.verdicts.append((self.shadows, verdict.passed, planted))
        if self.late is not None and not verdict.passed and not planted:
            self.late.append(("verdict", "; ".join(verdict.reasons)))
        counts = w0_check.gate3_counts(inputs, verdict.passed)
        if not planted:
            self.watch.count_gate3(d.phase, counts)
        if self.tp is not None and int(self.tp.rank_in_group) != 0:
            return
        if planted:
            caught = "CAUGHT" if not verdict.passed else "MISSED"
            state = f"PLANT {caught} ({planted})"
        else:
            state = "PASS" if verdict.passed else "FAIL"
        logger.info(
            "q38 W0 SHADOW %s (%s, shadow %d, %d requests): gate 3 %s%s; %s; "
            "metrics %s",
            state,
            d.phase,
            self.shadows,
            d.num_reqs,
            w0_check.gate3_text(counts),
            f"; fill {d.fill}" if d.fill else "",
            "; ".join(verdict.reasons) or "all within bounds",
            verdict.metrics,
        )
        sk = verdict.metrics["sink"]
        if sk is None:
            return
        low = sk["lowest"]
        logger.info(
            "q38 W0 SHADOW SINK (%s, shadow %d): rows equal %.4f; %d rows with at "
            "most %d groups, %d unlike stock's set; %d overlap rows, mean %.4f, "
            "lowest %s; mean by ctx %s",
            d.phase,
            self.shadows,
            sk["rows_equal"],
            sk["exact_rows"],
            w0_check.SINK_EXACT_GROUPS,
            sk["exact_unequal"],
            sk["overlap_rows"],
            sk["mean_overlap"],
            "-"
            if low is None
            else f"{low['overlap']:.4f} (row {low['row']}, ctx {low['ctx']})",
            sk["mean_by_ctx"],
        )

    def _readback_before(self, kw):
        from vllm.forward_context import get_forward_context

        md = get_forward_context().attn_metadata
        table = md[self.main_cache_name].block_tables
        pages = self.sample_program(table, kw["context_lens"], kw["valid_tokens"])
        return pages, self.checksum_program(self.pool, pages)

    def _readback_after(self, pages, before, d: Pending, where: str = ""):
        """Gate 4's verdict on the sampled pages; returns (passed, metrics,
        the sampled pages). Page 0 (the null block) changed by the W0 step is
        a refusal (Flash Ruling 208 L961): this rank's watch holds it for its
        next drain, which the ranks agree on (a shadow step's own drain, or
        the next entry's agreement), so every rank refuses together."""
        after = self.checksum_program(self.pool, pages)
        sampled = pages.cpu().numpy().tolist()
        ok, m = w0_check.readback_verdict(
            before.cpu().numpy(), after.cpu().numpy(), sampled
        )
        if d.phase == "serving":
            self.readbacks[ok] += 1
        if 0 in m["changed_pages"]:
            at = where or f"served step {self.served}"
            self.watch.hold(
                f"page 0 changed at {d.phase} {at}",
                w0_check.PAGE0_CHANGED,
                f"PAGE0 CHANGED {d.phase} {at}: gate 4 reads page 0, the null "
                "block, changed by the W0 step (no step writes it, Flash Ruling "
                "208 L961); the program is disarmed for the rest of the run",
            )
        if self.tp is None or int(self.tp.rank_in_group) == 0:
            logger.info(
                "q38 W0 READBACK %s (%s, %s): %s",
                "PASS" if ok else "FAIL",
                d.phase,
                where or f"served step {self.served}",
                m,
            )
        return ok, m, sampled

    def _log_page0(self, d: Pending, sp: ShadowPrep, readback) -> None:
        """One line a rank on every shadow step (Flash Ruling 208 L963): gate
        4's result on page 0, the null block every request's masked lanes
        read (its checksum after the swap back against before the dry run),
        and the bytes the dry run changed on page 0, by the pool role whose
        write set names the rows: the GDN pool (a span is a whole page), the
        QSA paired KV pool (one row a span), the packed key pool (key blocks
        and rings), and outside every span. A changed page 0 refuses
        (``_readback_after``)."""
        _, m, sampled = readback
        if 0 not in sampled:
            gate4 = "not sampled"
        else:
            gate4 = "FAIL (changed)" if 0 in m["changed_pages"] else "PASS (unchanged)"
        before, after = (b.cpu().numpy() for b in self.page0_bufs)
        rows = int(before.shape[1])
        diff = before.reshape(rows, -1).view(np.uint8) != after.reshape(rows, -1).view(
            np.uint8
        )
        changed = diff.sum(axis=1)
        named = {
            r: np.zeros(rows, bool) for r in ("gdn_pool", "qsa_pool", "qsai_cpool")
        }
        spans = dict.fromkeys(named, 0)
        gdn = int((sp.gdn_pages == 0).sum())
        named["gdn_pool"][:] = gdn > 0
        spans["gdn_pool"] = gdn
        at = sp.kv_pages == 0
        named["qsa_pool"][sp.kv_rows[at]] = True
        spans["qsa_pool"] = int(at.sum())
        for part, pages, first, _ in sp.key_spans:
            at = pages == 0
            for r in first[at].tolist():
                named["qsai_cpool"][r : r + part.span_rows] = True
            spans["qsai_cpool"] += int(at.sum())
        anywhere = np.any(np.stack(list(named.values())), axis=0)
        hit = np.nonzero(changed)[0].tolist()
        runs: list[list[int]] = []
        for r in hit:
            if runs and runs[-1][1] == r - 1:
                runs[-1][1] = r
            else:
                runs.append([r, r])
        text = ", ".join(f"{a}" if a == b else f"{a}-{b}" for a, b in runs[:8])
        logger.info(
            "q38 W0 PAGE0 (%s, shadow %d, program step %d, rank %d, live %d): gate 4 "
            "page 0 %s; the dry run changed %d bytes in %d rows of page 0 (rows "
            "%s); by pool role, bytes changed in the rows its write set names on "
            "page 0 (its spans there): gdn_pool %d (%d), qsa_pool %d (%d), "
            "qsai_cpool %d (%d); outside every span %d",
            d.phase,
            self.shadows,
            self.program_steps,
            0 if self.tp is None else int(self.tp.rank_in_group),
            d.num_reqs,
            gate4,
            int(changed.sum()),
            len(hit),
            (text + (", ..." if len(runs) > 8 else "")) or "none",
            int(changed[named["gdn_pool"]].sum()),
            spans["gdn_pool"],
            int(changed[named["qsa_pool"]].sum()),
            spans["qsa_pool"],
            int(changed[named["qsai_cpool"]].sum()),
            spans["qsai_cpool"],
            int(changed[~anywhere].sum()),
        )

    def _log_finite(
        self, d: Pending, sp: ShadowPrep, x, mixed, streams, outs, stats, rows
    ) -> tuple[str, dict[str, np.ndarray]]:
        """One line a rank on every shadow step: the live rows holding a
        non-finite value in the entry streams both sides take (the stock
        front's), in stock's mixed rows and streams, in the program's, and the
        rows the program's ex.fin flags, with the side they sit on
        (``w0_check.finite_reading``); the GDN layers whose written state is
        non-finite on the program's side and on stock's alone (``stats``, the
        GDN compare's, ``w0_check.gdn_layers_nonfinite``), the first of them
        bounding the layer where the rows first went non-finite; then two
        inputs of the step as they stood before the dry run: page 0's e4m3fn
        NaN codes (the null block every masked lane reads) and the non-finite
        f32 words by region of the first GDN span (the program's first GDN
        layer, request 0). ``x`` is the entry streams' live rows on the host.
        Returns the line's counts with its reading, and the rows by side
        (``w0_check.finite_rows``)."""
        fin = dict(zip(self.other_roles, outs[4:])).get("rowfinite")
        flagged = (
            None if fin is None else w0_check.flagged_rows(fin.cpu().numpy(), rows)
        )
        bad = w0_check.finite_rows(
            [
                ("entry streams", x),
                ("stock mixed", mixed[1]),
                ("stock streams", streams[1]),
                ("program mixed", mixed[0]),
                ("program streams", streams[0]),
            ],
            flagged,
            rows,
        )
        text, reading = w0_check.finite_text(bad, rows)
        n_layers = len(self.gdn_prefixes)
        program, stock = w0_check.gdn_layers_nonfinite(
            stats.cpu().numpy(),
            n_layers,
            int(self.save_buf.shape[0]) // n_layers,
            d.num_reqs,
            len(self.gdn_class.regions),
        )

        def layers(found: list[int]) -> str:
            first = f" (first {self.gdn_prefixes[found[0]]})" if found else ""
            return f"{len(found)} of {n_layers}{first}"

        page0 = self.page0_bufs[0].cpu().numpy()
        gdn0 = ", ".join(
            f"{name} {n}" for (name, _, _), n in zip(self.gdn_class.regions, sp.gdn0)
        )
        logger.info(
            "q38 W0 FINITE (%s, shadow %d, program step %d, rank %d, live %d): %s; "
            "reading: %s; GDN layers whose written state is non-finite: on the "
            "program's side %s, on stock's alone %s; before the dry run, page 0 "
            "holds %d e4m3fn NaN codes (0x7F/0xFF) in %d bytes, the first GDN span "
            "(the program's first GDN layer, request 0) non-finite f32 words by "
            "region: %s",
            d.phase,
            self.shadows,
            self.program_steps,
            0 if self.tp is None else int(self.tp.rank_in_group),
            d.num_reqs,
            text,
            reading,
            layers(program),
            layers(stock),
            w0_check.e4m3_nan_codes(page0),
            int(page0.nbytes),
            gdn0 or "not read",
        )
        return f"{text}; reading: {reading}", bad

    # Warm-up --------------------------------------------------------------------

    def warm_counts(self, runner: Any) -> range:
        """The request counts of the warm-up's E batches: more than half the
        request slots up to all of them (33 to 64), or ``min_live`` to 32 for
        the 32-slot program."""
        slots = self._slots(runner)
        if self.slots is not None and self.slots < _MAX_REQS:
            return range(self.min_live, slots + 1)
        return range(slots // 2 + 1, slots + 1)

    def warmup(self, runner: Any) -> None:
        """After the spec-decode warm-up: W0 on, E batches at every count of
        ``warm_counts`` (a step model call and a shadow step at the program's
        rows, and the read-back), then the executable hash."""
        if self.not_loaded is not None:
            return
        self.active = True
        warmup_batches(runner, self.warm_counts(runner))
        self.after_warmup(runner)

    def after_warmup(self, runner: Any) -> None:
        """The warm-up's end: F compiled (a ring program), the counts, the last
        step's words drained, the timeouts and reset flags, the executable hash
        and the HBM line."""
        if self.fold_op is not None and self.not_loaded is None:
            try:
                self._fold_warm(runner)
            except Exception as e:
                self._step_failed("warmup", e)
            # The warm-up's requests are gone and their pages hold no request's
            # data: their counters and a last step's parked update go with them.
            self.ring_c.c.clear()
            runner.__dict__.pop("_w0_ring_post", None)
        counts = dict(sorted(self.counts["warmup"].items()))
        lab = f" ({self.label} program)" if self.label else ""
        logger.info("q38 W0 warm-up steps %s%s", counts, lab)
        if _rank(self.tp) <= 0:
            logger.info(
                "q38 W0 INPUTS (after warm-up%s): %s", lab, self.watch.inputs_line()
            )
        if self.strict_error is not None:
            raise RuntimeError(self.strict_error)
        if self.not_loaded is not None:
            # The program did not compile (``_compile_failed``; the ranks that
            # waited for its artifact read the compiling rank's published
            # failure and took the same path): no program step ran, so there
            # is nothing to drain, check or hash.
            return
        # A served program step's words wait for the next program step; the
        # warm-up's last one is read here.
        try:
            self._drain()
        except Exception as e:
            self._step_failed("warmup", e)
        self.check_timeouts("after warm-up")
        self.check_reset_flags("after warm-up")
        # A warm-up whose eligible steps all went to stock (a W0 call that
        # raised disarms W0 for the process) compiled nothing to serve.
        none = not any(not k.startswith("stock:") for k in counts)
        if self._any_rank(none):
            self._refuse(
                "warmup_no_step",
                f"{ENV}: the warm-up ran no W0 program step ({counts}); the W0 "
                "shadow lines and spec-decode warm-up errors above say why"
                if none
                else f"{ENV}: the warm-up ran no W0 program step on another rank "
                f"(this rank's steps {counts})",
            )
        self.log_hash()
        info = hbm_info(runner.device)
        if info is not None:
            used, limit = info
            logger.info(
                "q38 W0 HBM after warm-up (rank %d, every bucket and W0's programs "
                "compiled): used %.2f GiB of %.2f GiB, free %.2f GiB",
                0 if self.tp is None else int(self.tp.rank_in_group),
                used / 2**30,
                limit / 2**30,
                (limit - used) / 2**30,
            )

    def _refuse(self, cls: str, why: str) -> None:
        """A refusal at or after arm (Flash Ruling 193 L902: a W0 refusal never
        stops the server), counted by class: under the ``strict`` option it
        raises, so a validation leg fails loudly; otherwise W0 is disarmed
        for the process with ``why`` and stock serves every step."""
        self.refusals[cls] = self.refusals.get(cls, 0) + 1
        before = self.watch.disarmed
        self.watch.disarm_for(why)
        if self.late is not None:
            # Held for the agreement at the end of the serving shadow step.
            self.late.append((cls, why))
            return
        if self.schedule.strict:
            # The runner's spec warm-up logs a failed batch and goes on, so the
            # warm-up raises the first one again at its end.
            msg = f"{ENV} strict, refusal {cls}: {why}"
            self.strict_error = self.strict_error or msg
            raise RuntimeError(msg)
        logger.error(
            "q38 W0 REFUSED (%s, rank %d): %s; %s; stock serves every step",
            cls,
            0 if self.tp is None else int(self.tp.rank_in_group),
            why,
            "W0 disarmed for the process"
            if before is None or before == why
            else f"already disarmed: {before}",
        )

    def check_timeouts(self, when: str) -> None:
        """Refuses to arm when a warm-up program step read timed-out hand-off
        polls (Flash Ruling 190 L887). The warm-up's calls are clean (no plant,
        no cut lane), so a count there is a real timeout, never a baseline. The
        lane is sticky from bind, so the last step read holds every TensorCore
        timeout since then. Read before the reset flags, whose scan of the
        ready buffer also meets its count word."""
        lane = self.watch.timeout_lane
        if lane is None:
            return
        steps, last = self.watch.timeout_steps, self.watch.last_timeout
        if self._any_rank(steps > 0):
            self._refuse(
                "timeout_after_warmup",
                f"{ENV}: timed-out hand-off polls {when}: {steps} program steps on "
                f"this rank read meta[{lane}] non-zero (last {last}, counted since "
                "bind; 0 steps here: another rank read them). The warm-up's calls "
                "are clean, so W0 is not armed (Flash Ruling 190 L887)",
            )
            return
        if self.tp is None or int(self.tp.rank_in_group) == 0:
            logger.info(
                "q38 W0 timed-out polls since bind %s: meta[%d] reads %s",
                when,
                lane,
                "no program step's meta" if last is None else last,
            )

    def check_reset_flags(self, when: str) -> None:
        """Refuses to arm while a protocol-reset flag holds its bad start value
        (Flash Ruling 167 L798: a 1 at a step's start halts a core): the flag's
        polled words where the sidecar names them, else any word. The flags
        are zeros at bind; this reads them where the program is armed for
        serving, never a call. Words at the bad value are named (the first
        eight, their count, the flag's values by count); outside named polled
        words they are logged, not refused."""
        flags = self.program.reset_flags
        rank = 0 if self.tp is None else int(self.tp.rank_in_group)
        bad, stray = [], []
        for name, value, words in flags:
            t = self.ops.scratch.get(name)
            if t is None:
                self._refuse(
                    "reset_flag",
                    f"{ENV}: the program's reset flag {name} is not a scratch operand",
                )
                return
            flat = t.reshape(-1).cpu()
            if words is not None and max(words) >= flat.numel():
                self._refuse(
                    "reset_flag",
                    f"{ENV}: the program's reset flag {name} has {flat.numel()} "
                    f"words, its polled words are {list(words)}",
                )
                return
            at = torch.nonzero(flat == value).reshape(-1)
            if not at.numel():
                continue
            vals, n = torch.unique(flat, return_counts=True)
            what = (
                f"{name}: {at.numel()} words at {value} (words {at[:8].tolist()}; "
                f"values by count {dict(zip(vals.tolist()[:16], n.tolist()[:16]))})"
            )
            if words is None:
                bad.append(what)
                continue
            held = [int(flat[w]) for w in words]
            if value in held:
                bad.append(f"{what}, its polled words {list(words)} at {held}")
            else:
                stray.append(f"{what}, its polled words {list(words)} at {held}")
        if stray:
            logger.warning(
                "q38 W0 reset flags %s (rank %d): %s; outside the polled words, not "
                "refused",
                when,
                rank,
                "; ".join(stray),
            )
        # Every rank reads its own flags; the ranks refuse together.
        if self._any_rank(bool(bad)):
            self._refuse(
                "reset_flag",
                f"{ENV}: reset flags {when}: "
                + ("; ".join(bad) or "a polled word at its bad value on another rank"),
            )
            return
        if flags and rank == 0:
            logger.info(
                "q38 W0 reset flags %s: %s clear (at the polled words where the "
                "sidecar names them)",
                when,
                [f[0] for f in flags],
            )

    def log_hash(self) -> None:
        import vllm.envs as venvs

        root = f"{venvs.VLLM_CACHE_ROOT}/torch_compile_cache"
        rank = int(self.tp.rank_in_group)
        state, value, hashes, files = w0_check.executable_hash(
            root,
            rank,
            self.tag,
            functools.partial(
                w0_check.gather_strings,
                group=self.tp.cpu_group,
                world=int(self.tp.world_size),
            ),
        )
        self.hash_state = state
        spec = self.program.spec
        if rank == 0:
            logger.info(
                "q38 W0 EXECUTABLE HASH %s: %s; snap REV %s, walked snap %s (%s), "
                "package %s, export key %s, EP mesh order %s (program's %s) (per "
                "rank %s; %d artifact files on rank 0; model tag %s)",
                state.upper(),
                value,
                spec.rev,
                spec.walk_snap,
                "walked" if spec.walked() else "NOT WALKED",
                spec.package,
                spec.export_key,
                self.mesh_order,
                self.program.rank_order,
                hashes,
                files,
                self.tag,
            )
        # Flash L870, on every pod (Ruling 193 L897): the ranks past the first
        # replay rank 0's artifact (a hard link to its file), so the step model
        # compiles once on the host; a rank holding its own compile declines W0
        # on every rank (D8).
        import json

        inodes = w0_check.gather_strings(
            json.dumps(w0_check.artifact_inodes(root, rank, self.tag)),
            group=self.tp.cpu_group,
            world=int(self.tp.world_size),
        )
        per_rank = [json.loads(v) for v in inodes]
        artifacts, extra = w0_check.replay_count(per_rank)
        own = w0_check.own_compile_ranks(per_rank)
        if rank == 0:
            logger.info(
                "q38 W0 ARTIFACT REPLAY: %d %s artifacts over %d ranks; %d compiles "
                "past the first (0: every rank links one compiled file); ranks with "
                "their own compile %s",
                artifacts,
                self.tag,
                len(inodes),
                extra,
                own,
            )
        declines = []
        if state == "differ":
            declines.append("the ranks hold different step-model executables")
        if own:
            declines.append(
                f"ranks {own} hold their own compile of the step model ({extra} "
                "compiles past the first; gate 5 reads 0 on every rank past the "
                "first)"
            )
        if state == "unverified" and self.mode == "serve":
            declines.append("W0=serve and no compiled artifact to hash")
        if declines:
            self.hash_state = "differ"
            self._refuse("gate5", "gate 5: " + "; ".join(declines) + "; W0 declined")

    # Counters -----------------------------------------------------------------------

    def log_counts(self, when: str) -> None:
        if _rank(self.tp) > 0:
            return
        bad = [v for v in self.verdicts if not v[1] and not v[2]]
        missed = [v for v in self.verdicts if v[1] and v[2]]
        logger.info(
            "q38 W0 %s: mode %s; serving steps %s; served %d; shadow steps %d "
            "(fail %d, plant missed %d; the serving ones, the first of them the "
            "first compare that counts; warm-up shadow steps %d apart, their "
            "compare not read); read-backs %d passed, %d failed; hash %s; steps "
            "dropping rows at a cap %d "
            "(%s); list1 tile overflow on %d of %d program steps (meta lane 2, "
            "refuses nothing); timed-out polls on %d; dry runs over the %s ms "
            "bound %d (wall ms p50 / p99 / max %s over %d); all rows non-finite on "
            "%d; meta not live on %d; ex.fin not live on %d of %d "
            "checked (%s); rowfinite steps %d (%d rows, diagnostic); the leg's "
            "largest expert-list entries %d, sorted rows %d (rank 0); refusals by "
            "class %s (strict %d); not loaded %s; disarmed %s; entry agreements "
            "%d (host us p50 / p99 / max %s over the last %d), refused for the "
            "process %s%s",
            when,
            self.mode,
            dict(sorted(self.counts["serving"].items())),
            self.served,
            self.shadows,
            len(bad),
            len(missed),
            self.counts["warmup"].get("shadow", 0),
            self.readbacks[True],
            self.readbacks[False],
            self.hash_state,
            self.watch.overcap_steps,
            self.watch.refusal or "no cap form stated: lanes logged only",
            self.watch.overflow_steps,
            self.watch.meta_steps,
            self.watch.timeout_steps,
            self.watch.dry_bound_ms,
            self.watch.dry_over_steps,
            w0_check.percentiles(self.watch.dry_ms),
            len(self.watch.dry_ms),
            self.watch.nonfinite_steps,
            self.watch.meta_dead_steps,
            self.watch.fin_dead_steps,
            self.watch.fin_steps,
            self.watch.fin_live or "no ex.fin",
            self.watch.rowfinite_steps,
            self.watch.rowfinite_rows,
            self.watch.max_entries,
            self.watch.max_sorted,
            dict(sorted(self.refusals.items())),
            self.schedule.strict,
            self.not_loaded,
            self.watch.disarmed,
            self.entry_agreements,
            w0_check.percentiles([ns / 1e3 for ns in self.entry_ns]),
            len(self.entry_ns),
            self.entry_off,
            f"; program {self.label} ({self.tag})" if self.label else "",
        )
        logger.info(
            "q38 W0 INPUTS (%s%s): %s",
            when,
            f", {self.label} program" if self.label else "",
            self.watch.inputs_line(),
        )
        if self.watch.span_clamp is not None:
            logger.info(
                "q38 W0 SPAN CLAMP (%s%s): %s",
                when,
                f", {self.label} program" if self.label else "",
                self.watch.span_clamp_line(),
            )
        if self.order is not None:
            logger.info(
                "q38 W0 BATCH ORDER (%s%s): %s",
                when,
                f", {self.label} program" if self.label else "",
                self.order.line(),
            )
        if self.ring_counts is not None:
            viol = None
            with contextlib.suppress(Exception):
                viol = int(self.ring_viol.cpu()[0])
            logger.info("q38 W0 RING (%s): %s", when, self.ring_counts.line(viol))
        if self.drafts is not None:
            from vllm_torchtpu.runner import w0_drafts

            audit = self.drafts_audit_counts()
            flagged = any(audit.get(n) for n in w0_drafts.REPLACED)
            (logger.warning if flagged else logger.info)(
                "q38 W0 DRAFTS (%s): part %s drafted %d served steps; the stock "
                "drafter drafted every other step; audit %s; page guard %s%s",
                when,
                self.drafts.key,
                self.drafts_calls,
                audit,
                dict(self.drafts_guarded or {}),
                " (entries out of range replaced by 0)" if flagged else "",
            )


class DualW0:
    """Several programs in one process (``VLLM_TPU_W0_PROGRAM_<slots>`` set for
    8, 16, 32 or 128 slots beside the 64-slot ``VLLM_TPU_W0_PROGRAM``): each serves
    the live counts of its band (core/w0_core.py ``programs_of``: a live count
    goes to the smallest program that holds it) in its own token bucket (slots
    x 4 rows). Each is a W0 of its own (model tags, operands, shadow programs,
    watch, counters); the 64-slot one is bound first and every other one takes
    its packed weights and bind operands where their digests are equal. A
    serving step goes to the program whose request slots the core's flag names,
    any other step by its live count. All load or none does; after warm-up a
    program that is not armed keeps the others out too (``entry_off``), so
    rank 0's report reads armed only while every one is and the core's turn-off
    ends all. A program with the spare-rows GDN ring keeps its counters on
    every step and folds its requests' rings before a chunk another program
    takes, as before stock (the others read plain states)."""

    takes_model_kwargs = True
    decides_steps = True

    def __init__(self, runner: Any) -> None:
        from vllm_torchtpu.core.w0_core import band_of, large_programs, small_programs

        def band(slots):
            return lambda: band_of(slots)

        def other(s, f):
            return W0(
                runner,
                slots=s,
                program_file=f,
                tag=f"{TAG}_s{s}",
                min_live=band(s),
                label=f"{s}-slot",
            )

        small = [other(s, f) for s, f in sorted(small_programs().items())]
        large = [other(s, f) for s, f in sorted(large_programs().items())]
        self.big = W0(
            runner, slots=_MAX_REQS, min_live=band(_MAX_REQS), label="64-slot"
        )
        # The smallest program (its floor starts the bands).
        self.small = (small or [self.big])[0]
        self.programs = (*small, self.big, *large)
        self.cur: W0 | None = None
        self.capacity_sent = False
        self.warm = False

    @property
    def reports(self) -> bool:
        return self.big.reports

    def bind_and_warmup(self, runner: Any) -> None:
        """The 64-slot program's bind, then each other one's sharing its
        equal weights and bind operands; a program that did not load leaves
        every other one not loaded too (the same on every rank: each bind's
        failure is agreed over the ranks)."""
        free_start = hbm_free(runner.device)
        self.big.bind_and_warmup(runner)
        for w in self.programs:
            if w is self.big or self.big.not_loaded is not None:
                continue
            if any(x.not_loaded is not None for x in self.programs if x is not w):
                break
            w.share = self.big.ops
            w.bind_and_warmup(runner)
        failed = [w for w in self.programs if w.not_loaded is not None]
        if failed:
            o = failed[0]
            assert o.not_loaded is not None
            for w in self.programs:
                if w.not_loaded is not None:
                    continue
                w._load_failed(
                    "other_program",
                    f"the {o.label} program did not load ({o.not_loaded[0]}: "
                    f"{o.not_loaded[1]}); all programs load or none does",
                    "it was not bound"
                    if "ops" not in w.__dict__
                    else "HBM not reported"
                    if w.bind_bytes is None
                    else f"its bind stays allocated ({w.bind_bytes / 2**30:.2f} GiB)",
                    _rank(w.tp),
                )
            return
        free_end = hbm_free(runner.device)
        parts = []
        for w in self.programs:
            if w is self.big:
                continue
            shared = w.ops.shared
            nbytes = sum(
                t.numel() * t.element_size()
                for n, t in {**w.ops.weights, **w.ops.bound}.items()
                if n in shared
            )
            parts.append(
                f"{w.label} {w0_operands_line(w)}, taking {len(shared)} of its "
                f"{len(w.ops.weights) + len(w.ops.bound)} weights and bind operands "
                f"from the 64-slot one ({nbytes / 2**30:.2f} GiB not laid twice)"
            )
        logger.info(
            "q38 W0 DUAL bind (rank %d): 64-slot %s; %s; HBM free %s before the "
            "binds, %s after",
            _rank(self.big.tp),
            w0_operands_line(self.big),
            "; ".join(parts),
            "not reported" if free_start is None else f"{free_start / 2**30:.2f} GiB",
            "not reported" if free_end is None else f"{free_end / 2**30:.2f} GiB",
        )

    def _pick(self, runner: Any, scheduler_output: Any) -> W0:
        """The program whose slots the core's flag names, else the smallest
        program that holds the step's live count."""
        flag = (
            getattr(scheduler_output, "w0", None) if self.big.mode == "serve" else None
        )
        if flag is not None:
            return next((w for w in self.programs if w.slots == flag[2]), self.big)
        live = int(runner.input_batch.num_reqs)
        return next((w for w in self.programs if live <= w._slots(runner)), self.big)

    def decide(self, runner: Any, scheduler_output: Any, num_chunks: int) -> None:
        w = self._pick(runner, scheduler_output)
        for x in self.programs:
            if x is not w:
                x.pending, x.last = None, (None, False)
                if x.active and x.ring is not None:
                    x._ring_keep(runner)
                    runner._w0_chunk = None
        self.cur = w
        if self.warm:
            self._hold_together()
        w.decide(runner, scheduler_output, num_chunks)

    def _hold_together(self) -> None:
        """After warm-up: a program that is not armed (refused, disarmed,
        hash differs) keeps the other out of every later step."""
        off = [x for x in self.programs if not x.armed_state()]
        if not off:
            return
        o = off[0]
        why = o.entry_off or o.watch.disarmed or o.not_loaded or o.hash_state
        for x in self.programs:
            if x.entry_off is None and x.armed_state():
                x.entry_off = (
                    f"the {o.label} program is not armed ({why}); all programs "
                    "stand down"
                )
                x.watch.disarm_for(x.entry_off)
                if _rank(x.tp) <= 0:
                    logger.error("q38 W0 DUAL (%s program): %s", x.label, x.entry_off)

    def try_forward(
        self,
        runner,
        input_ids,
        positions,
        inputs_embeds,
        intermediate_tensors,
        model_kwargs=None,
    ):
        for x in self.programs:
            if x is not self.cur and x.fold_op is not None:
                x._fold_before_stock(runner, other=self.cur is not None)
        if self.cur is None:
            return False, None
        return self.cur.try_forward(
            runner,
            input_ids,
            positions,
            inputs_embeds,
            intermediate_tensors,
            model_kwargs,
        )

    def take_report(self, runner) -> ReportState | None:
        """Rank 0's report from the program that ran the step, armed only
        while every program is; the first carries every program's capacity
        description."""
        w = self.cur or self.big
        rep = w.take_report(runner)
        for x in self.programs:
            if x is not w:
                x.last, x.summary = (None, False), None
        if rep is None:
            return None
        rep.armed = all(x.armed_state() for x in self.programs)
        rep.capacity = None
        if not self.capacity_sent:
            self.capacity_sent = True
            descs = {x.slots: x.capacity_desc for x in self.programs}
            if all(v is not None for v in descs.values()):
                rep.capacity = descs
        return rep

    def warmup(self, runner: Any) -> None:
        """Every program on, E batches at every count any program takes
        (each step to its program by live count), then each program's
        warm-up end; a program that ends unarmed keeps the others out."""
        if any(w.not_loaded is not None for w in self.programs):
            return
        for w in self.programs:
            w.active = True
        counts = sorted({r for w in self.programs for r in w.warm_counts(runner)})
        warmup_batches(runner, counts)
        self.cur = None
        for w in self.programs:
            if w.not_loaded is None:
                w.after_warmup(runner)
        self.warm = True
        self._hold_together()


def w0_operands_line(w: W0) -> str:
    from vllm_torchtpu.runner import w0_operands

    return f"{w0_operands.hbm_line(w.ops, w._runner.model)}, the bind " + (
        "HBM not reported"
        if w.bind_bytes is None
        else f"{w.bind_bytes / 2**30:.2f} GiB by the free count"
    )


def warmup_batches(runner: Any, counts) -> None:
    """The warm-up's E batches, one a request count of ``counts`` (each a
    prefill and its short decode), with the KV transfer group suspended."""
    from vllm_torchtpu.runner import tpu_runner as tr

    kw = tr._warmup_sampling_kwargs(runner._shard_head_owner is not None)[-1]
    with (
        tr._suspend_kv_transfer_group(),
        runner._precompile_timed("W0"),
        tr._spec_warmup_steps(runner),
    ):
        small = int(runner.num_tokens_paddings[0])
        for r in counts:
            runner._warmup_spec_batch(r, small, short=True, **kw)


def _host(t: torch.Tensor, rows: int) -> np.ndarray:
    return (
        t[:rows].float().cpu().numpy()
        if t.dtype.is_floating_point
        else t[:rows].cpu().numpy()
    )


def maybe_create(runner: Any) -> W0 | DualW0 | None:
    """W0 when the switch is set, else None. A set switch that cannot arm
    gives a W0 that is not loaded (stock serves every step) unless ``strict``
    raises; a switch that does not parse gives None unless it names
    ``strict``."""
    try:
        mode, _ = mode_and_schedule()
    except ValueError as e:
        # The switch itself does not parse: strict only where it asks for it.
        tokens = [p.strip() for p in envs.VLLM_TPU_W0.replace(";", ",").split(",")]
        if any(t.startswith("strict") and t != "strict=0" for t in tokens):
            raise
        logger.error(
            "q38 W0 NOT LOADED (init, rank %d): %s; stock serves every step; W0 "
            "allocated nothing on the device",
            _rank(None),
            e,
        )
        return None
    if mode == "off":
        return None
    from vllm_torchtpu.core.w0_core import large_programs, small_programs

    if small_programs() or large_programs():
        return DualW0(runner)
    return W0(runner, slots=_MAX_REQS)
