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
"""q38 W0: the serving interface of the whole-step program, in one place.

W0 is Compare's whole-step program: layers 1-47 and the final mixer of
Qwen3.8-Flash in one kernel, entered after the stock front (embedding, layer
0, layer 1's PLE). Everything the engine side (runner/w0_step.py) needs to
know about the program comes from the ``Program`` that ``load_program``
returns (Compare's answers: ~/workspace/tmp/v2-compare/cmp-w0iface/
brief.result.md, sections 1-7, and cmp-w0serve's serve_config,
bottomup/compose/step_serve.py):

- ``spec.operands``: the program's operands in call order, each with its
  role, which says what engine tensor binds it (``ROLES``);
- ``spec.outputs``: what the call returns, each with its output role
  (``OUTPUT_ROLES``): the streams, the mixed rows and layer 47's selection
  sink are the module's own outputs (Compare's ``owned_rows``), returned as
  values; the pool is written in place through its operand ref;
- ``spec.span_classes``: the pool spans it writes, by class, for the shadow
  steps' save and restore;
- ``pack_weights`` / ``expert_tensors`` / ``static_tables``: the operands
  made at bind: Compare's packer applied to the engine's tensors, the stored
  routed-expert tensors read in place, the static tables packed into one
  int32 operand (``pack_static``) that the program unpacks inside its entry;
- ``jax_fn``: its entry, one JAX function over the EP mesh, every operand
  and output the rank's own block (``P(axis)`` on dim 0).

Operand roles:

    streams      in.streams: the streams after layer 1's PLE, pad rows zeroed
                 (a program from layer 1, ``Binding.start_layer`` 1)
    tokens       emb_tokens: the step's input ids, int32 [rows] on every rank,
                 rows past the live rows 0 (a program from the token ids,
                 ``start_layer`` 0: the embedding, layer 0 and layer 1's PLE
                 inside it)
    ple_ids      ple_ids: layer 1's PLE n-gram table rows of every row, int32
                 [rows, heads] on every rank (``Qwen4ExpPooledPLE.
                 local_lookup_ids``: global row ids, -1 past the step's
                 tokens), before any DP gather
    embed        the engine's vocabulary-parallel embedding table, the rank's
                 share, read in place
    ple_table    layer 1's PLE storage table (the rank's compact FP8 rows),
                 read in place
    pool         the engine's unified KV pool, f8e4m3fn [pool_pages, 512, 1,
                 4, 256], plain (never aliased or donated): Compare's call
                 form takes it once and its entry lays it at every pool
                 operand (the GDN served pool, the QSA paired KV pool, the
                 packed key pool), any word view made inside the kernel
    scratch      buffers the kernel writes before it reads: allocated once,
                 zeroed
    table        per-step table: filled on the device by the engine
                 (``FILL_DEVICE``) or by the program's host builder
                 (``FILL_HOST``), at its operand's length
    step         per-step HBM operand: of the host builder (QSA page-table
                 values, rotary rows; ``FILL_HOST``), or, for a program that
                 fills its QSA tables on the device, an input of that fill laid
                 by the step model from the forward context (``FILL_FORWARD``:
                 the QSA owners' block tables, the context lengths)
    bind         an input of the program's device fill laid once at bind from
                 the engine's constants (the QSA rotary rows as the fill reads
                 them, the KV scales), or an engine tensor read in place
                 (``ENGINE_BIND``: the PLE table's scale)
    static       the rank's static tables packed into one int32 operand,
                 made once at bind
    weight       packed non-expert weight, made once at bind
    expert       a stored routed-expert tensor, read in place
    plant        the router's plant, never read under live routing: zeros
    zero         the run-time zero a SparseCore lane step's calls take

Output roles:

    out_streams  out.streams [rows, hc * hidden] bf16: the streams of every
                 row before the last connection's mix; the tail reads it
    out_mixed    out.mixed [rows, hidden] bf16: the mixed rows the head reads
    sink         qsa.sink [rows + 1, token_topk + ratio - 1] s32: layer 47's
                 selection in served's MTP sink format; the row past the
                 step's is never written, so the engine copies the first
                 ``rows`` rows into its sink
    meta         the program's meta words (Compare's ex.meta [8, 128]): row 0
                 lane ``w0_check.META_OVERCAP`` the expert caps' over-cap
                 flag, read every step (Ruling 131 L615), lanes 0 and 1 the
                 most entries and sorted rows a layer took
    rowfinite    the live rows rowfinite selected out of the step (Compare's
                 ex.fin [rows, 128], lane 0 a flag a row; L616)
    entry        a program from the token ids: ex.ent [rows, 128], the lane
                 ``Program.fin_entry`` names 1 on each row whose layer-1
                 entry streams are non-finite (where the program returns the
                 flags apart from ex.fin)
    word         any other output (a small word that keeps the call live, a
                 per-span digest)

Until Compare's Flash wrapper lands (opus-task-cmp-w0serve), ``load_program``
returns ``TestDoubleProgram``: the same roles and call form, rows computed
from the streams and one packed norm, a valid sink selection, no pool
writes, and never allowed to serve. Its operand names follow Compare's laid
list where the role has one (``in.streams``, ``gdn_pool``, ``qsa_pool``,
``qsai_cpool``, ``gdn_page``, ``gdn_unf``; outputs ``out.streams``,
``out.mixed``, ``qsa.sink`` in ``rows_io.OUTPUTS`` order).
"""

from __future__ import annotations

import dataclasses
import functools
from collections.abc import Sequence
from typing import Any, Protocol

import jax
import jax.numpy as jnp
import numpy as np
import torch
from jax import lax

WRITE_FORM_PLAIN_REF = "plain_ref"
ROLES = (
    "streams",
    "pool",
    "scratch",
    "table",
    "static",
    "weight",
    "expert",
    "step",
    "plant",
    "zero",
    "bind",
    "tokens",
    "ple_ids",
    "embed",
    "ple_table",
)
# Per-step row operands the step model lays (one each, or ``streams`` alone).
ROW_ROLES = ("streams", "tokens", "ple_ids")
# Engine tensors read in place, by role: the operand's ``what`` names the
# tensor (``W0.engine_tensor``); never copied.
IN_PLACE_ROLES = ("embed", "ple_table")
# Bind operands that are engine tensors read in place (by ``what``), not made
# by ``Program.bind_arrays``.
ENGINE_BIND = ("ple_scale",)
# Who fills a per-step operand (roles ``table`` and ``step``): the engine's
# device fill inside the step model (runner/w0_tables.py), or the program's
# host builder every step, all of a step's host operands packed into one
# uploaded int32 operand that the step model slices, or (a step operand of a
# program that fills its QSA tables on the device) the step model from the
# forward context, by the input's ``what`` (``FORWARD_INPUTS``).
FILL_DEVICE = "device"
FILL_HOST = "host"
FILL_FORWARD = "forward"
# The inputs of a program's device fill of its QSA tables (Compare's
# ``step_serve.FILL_INPUTS``), by what each holds. Per step, from the forward
# context: each request slot's context before the step, the main-KV pair
# owners' block tables, the compressed-key owner groups' and the raw rings'
# (``w0_tables.OwnerTables.on_device``). Once at bind, from the engine's
# constants: the rotary rows and the KV scales (``Program.bind_arrays``).
FORWARD_INPUTS = ("ctx", "pairs", "keys", "rings")
BIND_INPUTS = ("rope", "scales")
OUTPUT_ROLES = (
    "out_streams",
    "out_mixed",
    "sink",
    "meta",
    "rowfinite",
    "entry",
    "word",
)
ROW_OUTPUT_ROLES = ("out_streams", "out_mixed", "sink")
# The engine's unified KV pool: f8e4m3fn [pages, page tokens, 1, 4, 256].
POOL_PAGE = (512, 1, 4, 256)
POOL_DTYPE = torch.float8_e4m3fn
# The double's sink row past the step's: Compare's is never written; the
# double fills it with this value so a test sees the engine never copies it.
SINK_UNWRITTEN = -2
# Per-step tables the engine's device fill makes (runner/w0_tables.py).
FILLED_TABLES = (
    "live",
    "ctx",
    "positions",
    "gdn_page",
    "gdn_read",
    "gdn_unf",
    "gdn_ntiles",
    "gdn_req0",
    "gdn_nreq",
    "live_rows",
    "live_rows_d",
    "ple_read",
    "ple_ckpt",
)
# Design 4.2's pad contracts and Compare's engine guarantees (cmp-w0iface 5).
PAD_CONTRACTS = (
    "writes: none past the live count; pad table entries never dereferenced",
    "in.streams: pad rows zeroed by the engine before the call",
    "rows: zero after each mixer past the live count",
    "qsa: length 0 past the live count, no table row read",
    "gdn: pad slots read and write nothing; one live count in every count table",
    "sink: -1 in pad rows",
)
# Routed-expert tensors of one layer read in place (MoE runner names) and
# Compare's operand prefixes for them (cmp-w0iface 2.3).
EXPERT_TENSORS = (
    ("w13_weight", "w13"),
    ("w2_weight", "w2"),
    ("w13_weight_scale_inv", "s13"),
    ("w2_weight_scale_inv", "s2"),
)


@dataclasses.dataclass(frozen=True)
class Binding:
    """The served model's geometry the program is bound against."""

    rows: int
    requests: int
    window: int
    hidden: int
    hc: int
    num_layers: int
    layer_types: tuple[str, ...]
    ratio: int
    token_topk: int
    tp: int
    sink_rows: int
    # The engine's pool pages a rank: every pool operand is laid at that many
    # pages (Compare's ``pool_pages``), so the engine binds its one tensor.
    pool_pages: int
    # The program's first layer: 1 takes the streams after layer 1's PLE, 0
    # takes the token ids (the embedding, layer 0 and layer 1's PLE inside).
    start_layer: int = 1

    @property
    def pool_shape(self) -> tuple[int, ...]:
        return (self.pool_pages, *POOL_PAGE)

    @property
    def program_layers(self) -> tuple[int, ...]:
        return tuple(range(self.start_layer, self.num_layers))

    @property
    def token_form(self) -> bool:
        """The program starts from the token ids."""
        return self.start_layer == 0

    @property
    def gdn_layers(self) -> tuple[int, ...]:
        return tuple(
            i for i in self.program_layers if self.layer_types[i] == "linear_attention"
        )

    @property
    def qsa_layers(self) -> tuple[int, ...]:
        return tuple(
            i for i in self.program_layers if self.layer_types[i] == "full_attention"
        )

    @property
    def sink_width(self) -> int:
        return self.token_topk + self.ratio - 1


@dataclasses.dataclass(frozen=True)
class OperandSlot:
    name: str
    role: str
    shape: tuple[int, ...]  # per rank; () when the engine's tensor decides
    dtype: Any  # torch dtype; None when the engine's tensor decides
    fill: str = ""  # FILL_DEVICE, FILL_HOST or FILL_FORWARD (table, step)
    # The device fill input a step or bind operand is (FORWARD_INPUTS,
    # BIND_INPUTS), the engine tensor an in-place operand reads, or the engine
    # table a device-filled table of another name takes (its fill rule's);
    # "" for every other operand.
    what: str = ""


@dataclasses.dataclass(frozen=True)
class OutputSlot:
    name: str
    shape: tuple[int, ...]  # per rank
    dtype: Any
    role: str = "word"


@dataclasses.dataclass(frozen=True)
class SpanClass:
    """Pool rows the program writes, by class: spans of ``span_rows`` rows
    (GDN: each written page's rows from row 0; the paired QSA KV class: one
    token row each). ``unit`` "rows": ``regions`` are named row ranges
    compared as f32 words; "planes": ``regions`` are named byte planes
    ``[lo, hi)`` of every word, compared as e4m3fn codes. A class without
    row spans (``span_rows`` None) cannot be saved. ``operand``: the pool
    operand the class's rows are of (Compare's write-set entry)."""

    name: str
    span_rows: int | None
    regions: tuple[tuple[str, int, int], ...]
    unit: str = "rows"
    operand: str = ""


def paired_planes(ordinal: int) -> tuple[int, int]:
    """The byte planes (K, V) a QSA layer of ``ordinal`` writes in a paired KV
    row ``[K_a, V_a, K_b, V_b]``: ``2 (o % 2)`` and ``2 (o % 2) + 1``; its
    partner (served's pairs 3+7, 11+15, ...) keeps the other half
    (Compare's ``qsa_math.paired_keep``, ``QSACfg.pair_off`` -1)."""
    lo = 2 * (ordinal % 2)
    return lo, lo + 1


def kv_span_class() -> SpanClass:
    """The paired QSA KV class: one token row a span, its four byte planes
    reported apart by the parity of the ordinal that writes them."""
    regions = []
    for parity in ("even", "odd"):
        k, v = paired_planes(0 if parity == "even" else 1)
        regions += [(f"{parity}.K", k, k + 1), (f"{parity}.V", v, v + 1)]
    return SpanClass("qsa_kv", 1, tuple(regions), unit="planes")


@dataclasses.dataclass(frozen=True)
class GdnFill:
    """Constants of the GDN step tables' device fill (Compare's
    ``step_serve.gdn_fill``): the request slots, the core's requests a tile
    and tiles a period, and the program's GDN layers in its order as model
    layers."""

    req_cap: int
    rpt: int
    period: int
    layers: tuple[int, ...]


@dataclasses.dataclass(frozen=True)
class HostStep:
    """What a program's host builder reads for one step: the live requests,
    their context lengths, and the engine's block tables of the QSA owners
    on the host in the program's block order (runner/w0_tables.py
    ``OwnerTables``): ``pair_tables`` int32 [6, R, E] the main-KV pair
    owners, ``key_tables`` [2, R, E] the compressed-key owner groups,
    ``ring_tables`` [12, R, E] each QSA layer's raw ring."""

    num_reqs: int
    ctx: tuple[int, ...]
    pair_tables: np.ndarray | None = None
    key_tables: np.ndarray | None = None
    ring_tables: np.ndarray | None = None
    # The engine's TP rank, the QSA layers' one KV scale pair, and their one
    # rotary table: cos and sin rows [positions, rotary_dim] float32, cos in
    # the first half (runner/w0_tables.py ``qsa_constants``).
    rank: int = 0
    kv_scales: tuple[float, float] = (1.0, 1.0)
    rope: np.ndarray | None = None


@dataclasses.dataclass(frozen=True)
class ProgramSpec:
    binding: Binding
    write_form: str
    operands: tuple[OperandSlot, ...]
    outputs: tuple[OutputSlot, ...]
    pad_contracts: tuple[str, ...]
    span_classes: tuple[SpanClass, ...]
    gdn_m: int
    package: str | None  # Compare's snap path; None for the test double
    rev: str | None  # its serving-roofline commit
    export_key: str | None  # the stored lowered module's key (L293)
    # The snap Compare's bit-for-bit walk (cmp-cutwalk) passed; the engine
    # serves only a program lowered from it (L578).
    walk_snap: str | None
    serve_ok: bool
    gdn_fill: GdnFill | None = None
    # The EP mesh order the walk ran at (Ruling 131 L612: serving needs the
    # walk at the engine's order); None when no walk is named.
    walk_order: tuple[int, ...] | None = None
    # The operands the module writes in place, with their roles (Compare's
    # derived write set; Flash Ruling 141 L670); None when it states none.
    in_place: tuple[tuple[str, str], ...] | None = None

    def walked(self) -> bool:
        """The program was lowered from the snap the walk passed."""
        return self.rev is not None and self.walk_snap == self.rev

    def names(self, role: str) -> tuple[str, ...]:
        return tuple(o.name for o in self.operands if o.role == role)

    def output_names(self, role: str) -> tuple[str, ...]:
        return tuple(o.name for o in self.outputs if o.role == role)

    def filled(self, fill: str) -> tuple[OperandSlot, ...]:
        """The per-step operands (tables and step operands) ``fill`` fills."""
        return tuple(
            o for o in self.operands if o.role in ("table", "step") and o.fill == fill
        )


class Program(Protocol):
    spec: ProgramSpec
    # Operands the weight packer makes by upload at bind; each static operand
    # and the step's host pack are one more (design 4.4 allows 4 in all).
    packer_uploads: int
    # Whether ``host_step`` can fill the program's host-filled operands.
    host_ready: bool
    # Where the paired KV class's rows per layer pair come from
    # (runner/w0_tables.py ``KvSource``); None while there is no such source.
    kv_source: Any
    # Where the compressed-key class's key blocks and rings come from
    # (runner/w0_tables.py ``KeySource``); None while there is no such source.
    key_source: Any
    # The stored module's bench layout (mesh index, rank, device id, coords,
    # core; Flash Ruling 144 L687); None when it records none.
    stored_layout: Any
    # How its meta words show rows dropped at a cap (runner/w0_check.py
    # ``CapRefusal``; Flash Ruling 147 L702); None until its cut states it.
    cap_refusal: Any
    # The value its ex.fin write carries that the engine predicts each step
    # (runner/w0_check.py ``FinLive``; Flash Ruling 148 L711); None for a
    # program that returns no ex.fin.
    fin_live: Any
    # Its protocol-reset flags, (scratch operand, bad start value, the words a
    # poll reads or None for every word) each (Flash Ruling 167 L798); empty
    # when it names none.
    reset_flags: tuple
    # The ex.meta lane counting timed-out hand-off polls (Flash Ruling 170
    # L814); None when its cut names none.
    timeout_lane: Any
    # (ex.meta row 0 lane, value) its liveness marker, written every step
    # whatever the live count (Flash Ruling 213 L985 (ii)); None when its cut
    # declares none.
    marker: tuple[int, int] | None
    # The TP rank the program's statics take at each EP mesh index (Ruling
    # 130 L608); None for a program that depends on no rank order.
    rank_order: tuple[int, ...] | None
    # (ex.meta row 0 lane, {limit: bit}) of the word its device fill sets for a
    # step its tables cannot hold, written every step; None when its cut
    # declares none.
    fill_over: tuple[int, dict[str, int]] | None
    # Its device fill exported alone (runner/w0_program.py ``FillExport``),
    # which shadow steps run and compare with the host builder at the true
    # context; None for a program without one.
    fill_export: Any
    # The lane holding 1 on each row whose layer-1 entry streams are
    # non-finite (a program from the token ids; the summary's entry judgement,
    # Flash Ruling 210 L968's input), of the output of role ``entry_role``
    # (ex.fin's "rowfinite", or "entry"); None for a program that takes them.
    fin_entry: int | None
    entry_role: str

    def pack_weights(self, model: Any, tensors: Any) -> dict[str, torch.Tensor]: ...

    def expert_tensors(self, model: Any) -> dict[str, torch.Tensor]: ...

    def static_tables(self, device: Any, rank: int) -> dict[str, torch.Tensor]: ...

    def host_step(self, step: HostStep) -> dict[str, np.ndarray]: ...

    # The bind operands (role ``bind``) from the engine's QSA rotary rows
    # [positions, rotary dim] float32 (cos then sin) and its KV scale pair,
    # each by its ``what``.
    def bind_arrays(
        self, rope: np.ndarray, scales: tuple[float, float]
    ) -> dict[str, np.ndarray]: ...

    # Why its tables cannot hold a step of the live contexts ``ctx`` (any
    # order), or "" (Flash Ruling 211 L975, Flash Ruling 213 L986), and how
    # it checks that (``capacity_form``, logged at arm).
    def capacity(self, ctx: Sequence[int]) -> str: ...

    capacity_form: str

    def jax_fn(self, mesh: Any, axis: str) -> Any: ...


def gdn_span_class(page_rows: int, ssm_rows: int, conv_rows: int) -> SpanClass:
    """GDN pages at m 1: the whole page, compared as the state, the conv
    window, and the rows after them (log, log_conv, unused)."""
    lo = ssm_rows + conv_rows
    return SpanClass(
        "gdn",
        page_rows,
        (("state", 0, ssm_rows), ("conv", ssm_rows, lo), ("rest", lo, page_rows)),
    )


def expert_names(
    layer_ids: Sequence[int], layer_types: Sequence[str]
) -> list[tuple[int, str, str]]:
    """(layer, MoE runner attribute, operand name) of every routed-expert
    tensor: ``<prefix>:<kind>#<k>`` with kind t0 for GDN layers and t3 for
    QSA layers and ``k`` the layer's index within its kind."""
    out = []
    seen = {"t0": 0, "t3": 0}
    for i in layer_ids:
        kind = "t0" if layer_types[i] == "linear_attention" else "t3"
        for attr, prefix in EXPERT_TENSORS:
            out.append((i, attr, f"{prefix}:{kind}#{seen[kind]}"))
        seen[kind] += 1
    return out


def collect_expert_tensors(
    model: Any, binding: Binding, details: dict[str, tuple[int, str]] | None = None
) -> dict[str, torch.Tensor]:
    """The routed experts' stored tensors of the program's layers by operand
    name, as the parameters themselves (read in place, never copied): by
    each operand's (model layer, Compare prefix) where the program states
    them (``details``), else by ``expert_names``."""
    layers = model.model.layers
    if details is None:
        named = expert_names(binding.program_layers, binding.layer_types)
    else:
        attrs = {prefix: attr for attr, prefix in EXPERT_TENSORS}
        named = [(int(li), attrs[what], name) for name, (li, what) in details.items()]
    return {
        name: getattr(layers[i].mlp.experts.routed_experts, attr)
        for i, attr, name in named
    }


# The static tables, packed ------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class PackedEntry:
    """One static table inside the packed int32 operand: ``shape`` of
    ``dtype`` (a 4-byte type) from word ``offset``."""

    name: str
    offset: int
    shape: tuple[int, ...]
    dtype: str


def pack_static(
    tables: dict[str, np.ndarray],
) -> tuple[np.ndarray, tuple[PackedEntry, ...]]:
    """The static tables as one int32 array (one upload at bind) and the
    layout ``unpack_static`` reads it by; tables of int32 or float32, each
    starting at a multiple of 128 words."""
    words, layout, offset = [], [], 0
    for name, t in tables.items():
        a = np.ascontiguousarray(t)
        if a.dtype not in (np.int32, np.float32):
            raise ValueError(f"static table {name}: dtype {a.dtype}, packs int32/f32")
        flat = a.reshape(-1).view(np.int32)
        pad = -flat.size % 128
        layout.append(PackedEntry(name, offset, tuple(a.shape), a.dtype.name))
        words += [flat, np.zeros(pad, np.int32)]
        offset += flat.size + pad
    out = np.concatenate(words) if words else np.zeros(128, np.int32)
    return out, tuple(layout)


def unpack_static(flat, layout: Sequence[PackedEntry]) -> dict[str, Any]:
    """The tables of ``pack_static`` from the packed operand, inside the
    program's entry: a slice each, bitcast where the table is float32."""
    out = {}
    for e in layout:
        n = int(np.prod(e.shape, dtype=np.int64))
        words = lax.slice(flat, (e.offset,), (e.offset + n,)).reshape(e.shape)
        if e.dtype == "float32":
            words = lax.bitcast_convert_type(words, jnp.float32)
        out[e.name] = words
    return out


# The test double ----------------------------------------------------------------


def _sink_blocks(lengths: jax.Array, rel: jax.Array, ratio: int) -> jax.Array:
    """Groups a row's selection holds: every completed group when at most
    ``rel.shape[1]`` exist (-1 after), else that many strictly increasing
    groups scaled from relative positions ``rel`` in [0, 1)."""
    block_topk = rel.shape[1]
    cnt = lengths // ratio
    j = jnp.arange(block_topk, dtype=jnp.int32)[None, :]
    a = jnp.floor(rel * cnt[:, None].astype(jnp.float32)).astype(jnp.int32)
    c = lax.cummax(a - j, axis=1)
    c = jnp.minimum(c, (cnt - block_topk)[:, None])
    spread = j + c
    every = jnp.where(j < cnt[:, None], j, -1)
    return jnp.where(cnt[:, None] <= block_topk, every, spread).astype(jnp.int32)


def sink_rows(
    positions: jax.Array,
    num_live: jax.Array,
    rel_table: jax.Array,
    counter: jax.Array,
    *,
    ratio: int,
    token_topk: int,
) -> jax.Array:
    """Selection sink rows ``[T, token_topk + ratio - 1]`` in
    ``qsa_rpa.selected_tokens`` layout; rows at or past ``num_live`` are -1."""
    from vllm_torchtpu.models.qwen4_exp.experimental.kernels.qsa_rpa import (
        selected_tokens,
    )

    rows = positions.shape[0]
    i = jnp.arange(rows, dtype=jnp.int32)
    lengths = jnp.where(i < num_live, positions.astype(jnp.int32) + 1, 0)
    rel = jnp.take(rel_table, (i + counter) % rel_table.shape[0], axis=0)
    blocks = _sink_blocks(lengths, rel, ratio)
    return selected_tokens(blocks, lengths, token_topk, ratio).astype(jnp.int32)


def _synthetic_template(width: int) -> np.ndarray:
    """Deterministic sorted relative positions ``[1, width]`` in [0, 1) for the
    test double (avoids shipping a recorded selection archive)."""
    return np.linspace(0.0, 1.0, max(1, width), endpoint=False, dtype=np.float32)[
        None, :
    ]


def double_rows(
    streams,
    norm,
    rel_table,
    positions,
    live,
    *,
    hc: int,
    window: int,
    ratio: int,
    token_topk: int,
):
    """The double's rows: mixed = the mean of the streams times ``norm``,
    streams through, the sink a valid selection of ``rows`` rows; rows past
    the live count zero (-1 in the sink)."""
    rows = streams.shape[0]
    hidden = streams.shape[1] // hc
    live_rows = live[0] * window
    keep = (jnp.arange(rows, dtype=jnp.int32) < live_rows)[:, None]
    x = streams.astype(jnp.float32).reshape(rows, hc, hidden)
    mixed = jnp.mean(x, axis=1) * norm.astype(jnp.float32)[None, :]
    mixed = jnp.where(keep, mixed, 0.0).astype(streams.dtype)
    out_streams = jnp.where(keep, streams, jnp.zeros_like(streams))
    sink = sink_rows(
        positions,
        live_rows,
        rel_table,
        jnp.int32(0),
        ratio=ratio,
        token_topk=token_topk,
    )
    return mixed, out_streams, sink


def _probe(x):
    """A few words of an operand read in place (a slice, no copy), summed."""
    words = lax.slice(x, (0,) * x.ndim, tuple(min(d, 16) for d in x.shape))
    return jnp.nan_to_num(
        jnp.sum(words.astype(jnp.float32)), nan=0.0, posinf=0.0, neginf=0.0
    )


# The pool operands the double's entry lays the one pool argument at, as
# Compare's ``StepServe.jax_fn`` does.
DOUBLE_POOLS = ("gdn_pool", "qsa_pool", "qsai_cpool")
DOUBLE_PROBE = 8


# The double's ex.fin lane of the entry flags (a program from the token ids).
DOUBLE_FIN_ENTRY = 2


def double_token_streams(tokens, vtab, vocab0, *, hc: int):
    """The token form double's entry streams: each row's embedding row where
    the rank's share holds it (zero elsewhere; the double sums nothing over
    ranks), repeated over the ``hc`` streams."""
    local = tokens - vocab0
    owned = (local >= 0) & (local < vtab.shape[0])
    rows = jnp.take(vtab, jnp.clip(local, 0, vtab.shape[0] - 1), axis=0)
    rows = jnp.where(owned[:, None], rows, jnp.zeros_like(rows))
    return jnp.tile(rows, (1, hc))


def _double_local(
    *args,
    names: tuple[str, ...],
    outputs: tuple[str, ...],
    layout: tuple[PackedEntry, ...],
    hc: int,
    window: int,
    ratio: int,
    token_topk: int,
):
    """One member's double step over the arguments in call order; returns
    the outputs in ``outputs`` order. ``probe`` echoes what the bound
    operands held: the live count (gdn_nreq), the host table's first entry,
    gdn_ntiles, the first page, the static rank, the zero word, the plant's
    and the scratch flag's first words; in the token form the first token,
    the first n-gram row id, the first PLE read and checkpoint pages, the
    first page, the static rank, the PLE scale's bits and the PLE table's
    first byte."""
    a = dict(zip(names, args, strict=True))
    for n in DOUBLE_POOLS:
        a[n] = a["pool"]
    static = unpack_static(a["serve:static"], layout)
    live = a["gdn_nreq"][:1]
    if "emb_tokens" in a:
        a["in.streams"] = double_token_streams(
            a["emb_tokens"], a["emb_vtab"], static["vocab0"][0], hc=hc
        )
    probe = sum(_probe(a[n]) for n in DOUBLE_POOLS) + _probe(a["qsa_trq"])
    for n in names:
        if n.startswith(("w13:", "w2:", "s13:", "s2:")):
            probe = probe + _probe(a[n])
    mixed, streams, sel = double_rows(
        a["in.streams"],
        a["norm"],
        static["rel_table"],
        a["positions"],
        live,
        hc=hc,
        window=window,
        ratio=ratio,
        token_topk=token_topk,
    )
    mixed = (mixed.astype(jnp.float32) + probe * 0.0).astype(mixed.dtype)
    past = jnp.full((1, sel.shape[1]), SINK_UNWRITTEN, jnp.int32)
    fin = jnp.zeros((streams.shape[0], 128), jnp.int32)
    if "emb_tokens" in a:
        words = [
            a["emb_tokens"][0],
            a["ple_ids"][0, 0],
            a["ple_read"][0],
            a["ple_ckpt"][0],
            a["gdn_page"][0],
            static["rank"][0],
            lax.bitcast_convert_type(a["ple_scale"].reshape(-1)[0], jnp.int32),
            a["ple_table"][0, 0].astype(jnp.int32),
        ]
        entry = ~jnp.all(jnp.isfinite(a["in.streams"].astype(jnp.float32)), axis=1)
        fin = fin.at[:, DOUBLE_FIN_ENTRY].set(entry.astype(jnp.int32))
    else:
        words = [
            a["gdn_nreq"][0],
            a["qsa_req"][0],
            a["gdn_ntiles"][0],
            a["gdn_page"][0],
            static["rank"][0],
            a["zero"].reshape(-1)[0].astype(jnp.int32),
            a["plant:t0"].reshape(-1)[0],
            a["qsai_tcflag"][0],
        ]
    got = {
        "out.streams": streams,
        "out.mixed": mixed,
        "qsa.sink": jnp.concatenate([sel, past], axis=0),
        "probe": jnp.stack(words).astype(jnp.int32),
        "ex.fin": fin,
        "ex.meta": jnp.zeros((8, 128), jnp.int32),
    }
    return tuple(got[n] for n in outputs)


class TestDoubleProgram:
    """Compare's program until its wrapper is bound: the call form of
    ``StepServe.jax_fn`` (the streams, the one pool argument, the packed
    statics, the step tables, a host-filled table and step operand, a
    weight, the experts, a scratch flag, a plant and the zero), no pool
    writes, never allowed to serve."""

    __test__ = False  # not a pytest class
    packer_uploads = 0  # the norm is computed on the device
    host_ready = True
    kv_source = None
    key_source = None
    stored_layout = None
    cap_refusal = None
    fin_live = None
    reset_flags = ()
    timeout_lane = None
    marker = None
    rank_order = None
    fill_over = None
    fill_export = None
    fin_entry = None
    entry_role = "rowfinite"
    capacity_form = "none (the test double's tables hold any context)"

    def __init__(
        self,
        binding: Binding,
        *,
        page_rows: int,
        ssm_rows: int,
        conv_rows: int,
        vocab_local: int = 16,
        ple_rows: int = 32,
        ple_heads: int = 4,
    ):
        b = binding
        lg = len(b.gdn_layers)
        bf, i32, f32 = torch.bfloat16, torch.int32, torch.float32
        self.vocab_local = vocab_local
        flat, self.layout = pack_static(self._static_tables(b, 0))
        words = int(flat.size)
        dev, host = FILL_DEVICE, FILL_HOST
        if b.token_form:
            # The token form: the ids and the n-gram row ids in, the embedding
            # share, the PLE table and its scale read in place, the PLE step
            # tables filled on the device.
            self.fin_entry = DOUBLE_FIN_ENTRY
            entry = [
                OperandSlot("emb_tokens", "tokens", (b.rows,), i32),
                OperandSlot("ple_ids", "ple_ids", (b.rows, ple_heads), i32),
                OperandSlot(
                    "emb_vtab",
                    "embed",
                    (vocab_local, b.hidden),
                    bf,
                    what="model.embed_tokens.weight",
                ),
                OperandSlot(
                    "ple_table",
                    "ple_table",
                    (ple_rows, 128),
                    torch.uint8,
                    what="model.layers.1.ple",
                ),
                OperandSlot("ple_scale", "bind", (1,), f32, what="ple_scale"),
            ]
            tables = [
                OperandSlot("ple_read", "table", (b.requests,), i32, dev),
                OperandSlot("ple_ckpt", "table", (b.requests * b.window,), i32, dev),
            ]
        else:
            entry = [
                OperandSlot("in.streams", "streams", (b.rows, b.hc * b.hidden), bf)
            ]
            tables = []
        ops = [
            *entry,
            OperandSlot("pool", "pool", b.pool_shape, POOL_DTYPE),
            OperandSlot("serve:static", "static", (words,), i32),
            OperandSlot("gdn_ntiles", "table", (2,), i32, dev),
            OperandSlot("gdn_req0", "table", (2,), i32, dev),
            OperandSlot("gdn_nreq", "table", (2,), i32, dev),
            OperandSlot("gdn_unf", "table", (b.requests,), i32, dev),
            OperandSlot("gdn_page", "table", (lg * b.requests,), i32, dev),
            OperandSlot("positions", "table", (b.rows,), i32, dev),
            *tables,
            OperandSlot("qsa_req", "table", (b.requests,), i32, host),
            OperandSlot("qsa_trq", "step", (b.requests, 4), f32, host),
            OperandSlot("norm", "weight", (b.hidden,), bf),
        ]
        for _, _, name in expert_names(b.program_layers, b.layer_types):
            ops.append(OperandSlot(name, "expert", (), None))
        ops += [
            OperandSlot("qsai_tcflag", "scratch", (1024,), i32),
            OperandSlot("plant:t0", "plant", (lg, 8, 128), i32),
            OperandSlot("zero", "zero", (1,), i32),
        ]
        self.spec = ProgramSpec(
            binding=b,
            write_form=WRITE_FORM_PLAIN_REF,
            operands=tuple(ops),
            outputs=(
                OutputSlot("out.streams", (b.rows, b.hc * b.hidden), bf, "out_streams"),
                OutputSlot("out.mixed", (b.rows, b.hidden), bf, "out_mixed"),
                OutputSlot("qsa.sink", (b.rows + 1, b.sink_width), i32, "sink"),
                OutputSlot("probe", (DOUBLE_PROBE,), i32),
                OutputSlot("ex.fin", (b.rows, 128), i32, "rowfinite"),
                OutputSlot("ex.meta", (8, 128), i32, "meta"),
            ),
            pad_contracts=PAD_CONTRACTS,
            span_classes=(gdn_span_class(page_rows, ssm_rows, conv_rows),),
            gdn_m=1,
            package=None,
            rev=None,
            export_key=None,
            walk_snap=None,
            serve_ok=False,
            gdn_fill=GdnFill(req_cap=b.requests, rpt=2, period=2, layers=b.gdn_layers),
            in_place=(),
        )

    def _static_tables(self, b: Binding, rank: int) -> dict[str, np.ndarray]:
        """The synthetic selection template, the program's layer ids and the
        rank (a table that differs by rank, as Compare's do); in the token
        form the rank's first vocabulary row too."""
        out = {
            "rel_table": _synthetic_template(b.token_topk // b.ratio),
            "layers": np.asarray(b.program_layers, np.int32),
            "rank": np.asarray([rank], np.int32),
        }
        if b.token_form:
            out["vocab0"] = np.asarray([rank * self.vocab_local], np.int32)
        return out

    def pack_weights(self, model: Any, tensors: Any) -> dict[str, torch.Tensor]:
        """The norm (the final mixer's first parameter's leading values, or
        ones) as a fresh device result."""
        b = self.spec.binding
        device = next(model.parameters()).device
        norm = torch.ones(b.hidden, dtype=torch.bfloat16, device=device)
        first = next(iter(model.model.hyper_connection_mixer.parameters()), None)
        if first is not None and first.numel() >= b.hidden:
            norm = first.detach().reshape(-1)[: b.hidden].to(torch.bfloat16) * 1
        return {"norm": norm}

    def expert_tensors(self, model: Any) -> dict[str, torch.Tensor]:
        return collect_expert_tensors(model, self.spec.binding)

    def static_tables(self, device: Any, rank: int) -> dict[str, torch.Tensor]:
        flat, layout = pack_static(self._static_tables(self.spec.binding, rank))
        if layout != self.layout:
            raise ValueError(f"rank {rank}'s static layout differs from rank 0's")
        return {"serve:static": torch.from_numpy(flat).to(device)}

    def capacity(self, ctx: Sequence[int]) -> str:
        return ""

    def bind_arrays(
        self, rope: np.ndarray, scales: tuple[float, float]
    ) -> dict[str, np.ndarray]:
        return {}

    def host_step(self, step: HostStep) -> dict[str, np.ndarray]:
        """The host-filled operands: each live request's context length, and
        rows of it over 1000 as the step operand; zero past the live count."""
        r = self.spec.binding.requests
        req = np.zeros(r, np.int32)
        req[: step.num_reqs] = np.asarray(step.ctx[: step.num_reqs], np.int32)
        trq = np.repeat((req.astype(np.float32) / 1000.0)[:, None], 4, axis=1)
        return {"qsa_req": req, "qsa_trq": trq}

    def jax_fn(self, mesh: Any, axis: str):
        from jax.sharding import PartitionSpec

        b = self.spec.binding
        names = tuple(o.name for o in self.spec.operands)
        outputs = tuple(o.name for o in self.spec.outputs)
        spec = PartitionSpec(axis)
        body = functools.partial(
            _double_local,
            names=names,
            outputs=outputs,
            layout=self.layout,
            hc=b.hc,
            window=b.window,
            ratio=b.ratio,
            token_topk=b.token_topk,
        )

        def fn(*args):
            return jax.shard_map(
                body,
                mesh=mesh,
                in_specs=(spec,) * len(args),
                out_specs=(spec,) * len(outputs),
                check_vma=False,
            )(*args)

        return fn


def load_program(
    binding: Binding,
    *,
    page_rows: int,
    ssm_rows: int,
    conv_rows: int,
    mesh: Any = None,
    axis: str = "",
    program_file: str = "",
    mesh_order: tuple[int, ...] | None = None,
) -> Program:
    """The program to bind: Compare's serving build (``StepServe``) from the
    laid snapshot that ``program_file`` names (runner/w0_program.py; its
    REV, export key and walked snap are logged at arm, and serving needs the
    REV to be the walked snap), else the test double."""
    if program_file:
        from vllm_torchtpu.runner.w0_program import StepServeProgram

        return StepServeProgram.load(
            program_file, binding, mesh=mesh, axis=axis, mesh_order=mesh_order
        )
    return TestDoubleProgram(
        binding, page_rows=page_rows, ssm_rows=ssm_rows, conv_rows=conv_rows
    )


def np_reference_rows(
    streams: np.ndarray, norm: np.ndarray, live: int, *, hc: int, window: int
) -> tuple[np.ndarray, np.ndarray]:
    """Host reference of the double's mixed rows and streams."""
    rows = streams.shape[0]
    x = streams.astype(np.float32).reshape(rows, hc, -1)
    mixed = x.mean(axis=1) * norm.astype(np.float32)[None, :]
    keep = (np.arange(rows) < live * window)[:, None]
    return np.where(keep, mixed, 0.0), np.where(keep, streams, 0)
