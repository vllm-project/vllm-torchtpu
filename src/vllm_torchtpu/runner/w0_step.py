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
rows or fewer keep their own bucket and run stock.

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

import contextlib
import dataclasses
import os
from collections.abc import Iterator, Sequence
from typing import Any

import numpy as np
import torch
from torch import nn

from vllm_torchtpu import envs
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

ENV = "VLLM_TPU_W0"
TAG = "model_w0"
STOCK_TAG = "model_w0_stock"
FRONT_TAG = "model_w0_front"
CALL_TAG = "model_w0_call"
_K = 3
_MAX_REQS = 64
_MAX_TOKENS = 256
_SUPPORTED_MAX_REQS = (32, 64)
FIRST_LAYER = 1


def _classify_uniform(
    rows: Sequence[int],
    spec_lens: Sequence[int],
    k: int,
    *,
    num_chunks: int,
    synthetic: bool,
    embeds: bool,
    max_tokens: int = _MAX_TOKENS,
) -> tuple[str, str | None]:
    """Return ``("E" | "Lo", None)`` for a uniform decode-verify step, else
    ``("stock", reason)``."""
    if embeds:
        return "stock", "embeds"
    if num_chunks != 1 or not synthetic or not rows:
        return "stock", "other"
    width = k + 1
    if any(n > width for n in rows):
        return "stock", "mixed"
    if any(n != width for n in rows):
        return "stock", "one_row" if any(n == 1 for n in rows) else "other"
    if any(n != k for n in spec_lens):
        return "stock", "other"
    if len(rows) * width > max_tokens // 2:
        return "E", None
    return "Lo", None


def _no_guards() -> dict[str, Any]:
    """``torch.compile`` options dropping guards for dedicated fixed-shape functions."""
    fn = getattr(torch.compiler, "skip_all_guards_unsafe", None)
    return {"guard_filter_fn": fn or (lambda guards: [False for _ in guards])}


def _partial_rotary_factor(text: Any) -> float:
    rope_params = getattr(text, "rope_parameters", None)
    if isinstance(rope_params, dict) and "partial_rotary_factor" in rope_params:
        return rope_params["partial_rotary_factor"]
    return text.partial_rotary_factor


def _upload_i32(values: Any, device: Any) -> torch.Tensor:
    """Create an int32 device tensor via host upload (no queued device op)."""
    return torch.from_numpy(np.asarray(values, dtype=np.int32)).to(device)


def device_chip_coords(devices: Any) -> list[tuple[int, Any, Any]]:
    """List ``(device_id, chip_coords, core_on_chip)`` for each mesh device."""
    listed = []
    for device in devices:
        coords = getattr(device, "coords", None)
        core = getattr(device, "core_on_chip", None)
        listed.append(
            (
                int(device.id),
                tuple(coords) if coords is not None else "coords unavailable",
                core if core is not None else "core unavailable",
            )
        )
    return listed


@contextlib.contextmanager
def _spec_warmup_steps(runner: Any) -> Iterator[None]:
    """Mark synthetic spec-decode warmup steps on ``runner``."""
    runner.in_spec_warmup = True
    try:
        yield
    finally:
        runner.in_spec_warmup = False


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
    the engine's, and serving a program that is not a walked package allowed
    to serve."""
    from vllm_torchtpu.runner import w0_interface

    if spec.write_form != w0_interface.WRITE_FORM_PLAIN_REF:
        raise RuntimeError(
            f"{ENV}: write form {spec.write_form!r}; this build binds plain_ref"
        )
    if spec.gdn_m != 1:
        raise RuntimeError(f"{ENV}: GDN at m {spec.gdn_m}; this build binds m 1")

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


# A benchmark leg may serve a program Compare's walk has not passed; every
# such arm logs "q38 W0 SERVE UNWALKED" on each rank.
UNWALKED_ENV = "VLLM_TPU_W0_SERVE_UNWALKED"


def serve_unwalked() -> bool:
    return bool(envs.VLLM_TPU_W0_SERVE_UNWALKED)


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
    (``device_chip_coords``; "unavailable" where a device does
    not expose one)."""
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


def _rank(tp: Any) -> int:
    """The TP rank for a log line (the process's global rank before the TP
    group is read; -1 outside torch.distributed)."""
    if tp is not None:
        return int(tp.rank_in_group)
    import torch.distributed as dist

    return dist.get_rank() if dist.is_available() and dist.is_initialized() else -1


def debug_hooks_on() -> list[str]:
    return [name for name in DEBUG_HOOKS if getattr(envs, name, False)]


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
    kind, reason = _classify_uniform(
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
    from vllm_torchtpu.models.qwen4_exp.experimental.ple import PLEInputs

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
    from vllm_torchtpu.models.qwen4_exp.experimental import plan as qwen4_plan
    from vllm_torchtpu.models.qwen4_exp.experimental.ple import PLEInputs

    layers = backbone.layers
    ple = layers[FIRST_LAYER].ple
    ple_raw = None
    ple_token = None
    ple_inputs = None
    if backbone.host_ple_index is not None:
        ple_inputs = PLEInputs(input_ids, query_start_loc, ngram_context)
        if (
            qwen4_plan.value("VLLM_TPU_PLE_HOST_OVERLAP")
            and backbone.host_ple_index > backbone.stage.start
        ):
            ple_token = ple.lookup_start(ple_inputs, query_start_loc[-1:])
        else:
            ple_raw = ple.lookup_for_model(ple_inputs, query_start_loc[-1:])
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
    the embedding, then layers 0-47 (layer 1 looks up its PLE rows inside it)
    and the final mixer, as ``Qwen4ExpBackbone._forward_impl`` runs them on
    the device-held PLE table; returns (mixed, streams)."""
    hidden = backbone.embed_tokens(input_ids).repeat(1, backbone.hc_count)
    return stock_layers(
        backbone,
        hidden,
        input_ids,
        positions,
        start=0,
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
    from vllm_torchtpu.models.qwen4_exp.experimental import envs as qwen4_envs

    layers = backbone.layers
    stage = list(range(start, len(layers)))
    fold = qwen4_envs.TPU_QWEN4_HC_DECODE_FOLD or qwen4_envs.TPU_QWEN4_HC_PREFILL_FOLD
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
            prefill_fold=qwen4_envs.TPU_QWEN4_HC_PREFILL_FOLD,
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

    from vllm_torchtpu.megakernel.adapter.jax_bridge import sharded_jax_callable
    from vllm_torchtpu.models.qwen4_exp.experimental.kernels.closure_op_name import (
        closure_op_name,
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
    pspec = PartitionSpec(axis)
    call = sharded_jax_callable(
        name.replace("q38_w0::", "q38_w0::call_"),
        program.jax_fn(mesh, axis),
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

    from vllm_torchtpu.megakernel.adapter.jax_bridge import sharded_jax_callable
    from vllm_torchtpu.models.qwen4_exp.experimental.kernels.closure_op_name import (
        closure_op_name,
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
    pspec = PartitionSpec(axis)
    call = sharded_jax_callable(
        name.replace("q38_w0::", "q38_w0::call_"),
        fill.jax_fn(axis, ranks),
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


def _compile(fn, name: str):
    """A torch.compile'd function with its own code object (so its own
    dynamo cache) and no guards; called only at its warm-up shapes."""
    return torch.compile(
        _named(fn, name),
        backend="tpu",
        fullgraph=True,
        dynamic=False,
        options=_no_guards(),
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


def swap_body(swap, pool, buf, pages):
    """Shadow step, after the step model: the program's bytes into ``buf``,
    the saved bytes back into the pool."""
    new_pool, new_buf = swap(pool, buf, pages, torch.zeros_like(pages))
    pool.copy_(new_pool)
    buf.copy_(new_buf)
    return pages[:1]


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


def warmup_batches(runner: Any, counts) -> None:
    """The warm-up's E batches, one a request count of ``counts`` (each a
    prefill and its short decode), with the KV transfer group suspended."""
    from vllm_torchtpu.runner import tpu_runner as tr

    kw = tr._warmup_sampling_kwargs(runner._shard_head_owner is not None)[-1]
    with (
        tr._suspend_kv_transfer_group(),
        runner._precompile_timed("W0"),
        _spec_warmup_steps(runner),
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
