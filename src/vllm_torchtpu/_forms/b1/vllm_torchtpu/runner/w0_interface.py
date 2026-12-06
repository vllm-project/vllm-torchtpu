# SPDX-License-Identifier: Apache-2.0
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
    pool         a pool operand: the engine's unified KV pool, f8e4m3fn
                 [pool_pages, 512, 1, 4, 256], plain (never aliased or
                 donated); every pool operand binds that one tensor (the GDN
                 served pool, the QSA paired KV pool, the packed key pool),
                 any word view made inside the kernel
    scratch      rows the kernel writes before it reads: allocated once
    table        per-step table, filled on the device (runner/w0_tables.py)
    static       the static tables packed into one int32 operand, made once
                 at bind
    weight       packed non-expert weight, made once at bind
    expert       a stored routed-expert tensor, read in place

Output roles:

    out_streams  out.streams [rows, hc * hidden] bf16: the streams of every
                 row before the last connection's mix; the tail reads it
    out_mixed    out.mixed [rows, hidden] bf16: the mixed rows the head reads
    sink         qsa.sink [rows + 1, token_topk + ratio - 1] s32: layer 47's
                 selection in served's MTP sink format; the row past the
                 step's is never written, so the engine copies the first
                 ``rows`` rows into its sink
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
)
OUTPUT_ROLES = ("out_streams", "out_mixed", "sink", "word")
ROW_OUTPUT_ROLES = ("out_streams", "out_mixed", "sink")
# The engine's unified KV pool: f8e4m3fn [pages, page tokens, 1, 4, 256].
POOL_PAGE = (512, 1, 4, 256)
POOL_DTYPE = torch.float8_e4m3fn
# The double's sink row past the step's: Compare's is never written; the
# double fills it with this value so a test sees the engine never copies it.
SINK_UNWRITTEN = -2
# Per-step tables the engine fill makes (runner/w0_tables.py). Compare's
# fill spec names the rest (gdn_nreq, gdn_req0, gdn_ntiles, the QSA tables).
FILLED_TABLES = ("live", "ctx", "positions", "gdn_page", "gdn_read", "gdn_unf")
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

    @property
    def pool_shape(self) -> tuple[int, ...]:
        return (self.pool_pages, *POOL_PAGE)

    @property
    def program_layers(self) -> tuple[int, ...]:
        return tuple(range(1, self.num_layers))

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


@dataclasses.dataclass(frozen=True)
class OutputSlot:
    name: str
    shape: tuple[int, ...]  # per rank
    dtype: Any
    role: str = "word"


@dataclasses.dataclass(frozen=True)
class SpanClass:
    """Pool spans of one length the program writes: GDN pages (whole pages)
    or the QSA binding's row classes. ``regions`` are the row ranges the
    shadow compare reports separately."""

    name: str
    span_rows: int
    regions: tuple[tuple[int, int], ...]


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

    def walked(self) -> bool:
        """The program was lowered from the snap the walk passed."""
        return self.rev is not None and self.walk_snap == self.rev

    def names(self, role: str) -> tuple[str, ...]:
        return tuple(o.name for o in self.operands if o.role == role)

    def output_names(self, role: str) -> tuple[str, ...]:
        return tuple(o.name for o in self.outputs if o.role == role)


class Program(Protocol):
    spec: ProgramSpec
    # Operands the weight packer makes by upload at bind; each static operand
    # is one more (design 4.4 allows 4 in all).
    packer_uploads: int

    def pack_weights(self, model: Any) -> dict[str, torch.Tensor]: ...

    def expert_tensors(self, model: Any) -> dict[str, torch.Tensor]: ...

    def static_tables(self, device: Any) -> dict[str, torch.Tensor]: ...

    def jax_fn(self, mesh: Any, axis: str) -> Any: ...


def gdn_span_class(page_rows: int, ssm_rows: int, conv_rows: int) -> SpanClass:
    """GDN pages at m 1: the whole page, compared as the state, the conv
    window, and the rows after them (log, log_conv, unused)."""
    lo = ssm_rows + conv_rows
    return SpanClass(
        "gdn",
        page_rows,
        ((0, ssm_rows), (ssm_rows, lo), (lo, page_rows)),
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


def collect_expert_tensors(model: Any, binding: Binding) -> dict[str, torch.Tensor]:
    """The routed experts' stored tensors of layers 1-47 by operand name, as
    the parameters themselves (read in place, never copied)."""
    layers = model.model.layers
    return {
        name: getattr(layers[i].mlp.experts.routed_experts, attr)
        for i, attr, name in expert_names(binding.program_layers, binding.layer_types)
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
    streams through, the sink a valid selection (M-host's) of ``rows`` rows;
    rows past the live count zero (-1 in the sink)."""
    from vllm_torchtpu.runner.w0_standin import sink_rows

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


def _pool_probe(pool):
    """A few words of a pool operand read in place (a slice, no copy)."""
    words = lax.slice(pool, (0,) * pool.ndim, (1,) * (pool.ndim - 1) + (16,))
    return jnp.nan_to_num(
        jnp.sum(words.astype(jnp.float32)), nan=0.0, posinf=0.0, neginf=0.0
    )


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
    """One member's double step over the operands in call order; returns
    the outputs in ``outputs`` order."""
    a = dict(zip(names, args, strict=True))
    static = unpack_static(a["statics"], layout)
    probe = sum(_pool_probe(a[n]) for n in ("gdn_pool", "qsa_pool", "qsai_cpool"))
    probe = probe + jnp.sum(
        a["gdn_page"][:, :1] + a["gdn_unf"][:1] + a["ctx"][:1] + static["layers"][:1]
    ).astype(jnp.float32)
    for n in names:
        if n.startswith(("w13:", "w2:", "s13:", "s2:")):
            flat = a[n].reshape(-1)[:1].astype(jnp.float32)
            probe = probe + jnp.nan_to_num(flat[0], nan=0.0, posinf=0.0, neginf=0.0)
    mixed, streams, sel = double_rows(
        a["in.streams"],
        a["norm"],
        static["rel_table"],
        a["positions"],
        a["live"],
        hc=hc,
        window=window,
        ratio=ratio,
        token_topk=token_topk,
    )
    mixed = (mixed.astype(jnp.float32) + probe * 0.0).astype(mixed.dtype)
    past = jnp.full((1, sel.shape[1]), SINK_UNWRITTEN, jnp.int32)
    got = {
        "out.streams": streams,
        "out.mixed": mixed,
        "qsa.sink": jnp.concatenate([sel, past], axis=0),
    }
    return tuple(got[n] for n in outputs)


class TestDoubleProgram:
    """Compare's program until its wrapper lands: the roles and call form of
    the interface, no pool writes, never allowed to serve."""

    __test__ = False  # not a pytest class
    packer_uploads = 0  # the norm is computed on the device

    def __init__(
        self, binding: Binding, *, page_rows: int, ssm_rows: int, conv_rows: int
    ):
        b = binding
        lg = len(b.gdn_layers)
        bf, i32 = torch.bfloat16, torch.int32
        self._static, self.layout = pack_static(self._static_tables(b))
        ops = [
            OperandSlot("in.streams", "streams", (b.rows, b.hc * b.hidden), bf),
            OperandSlot("gdn_pool", "pool", b.pool_shape, POOL_DTYPE),
            OperandSlot("qsa_pool", "pool", b.pool_shape, POOL_DTYPE),
            OperandSlot("qsai_cpool", "pool", b.pool_shape, POOL_DTYPE),
            OperandSlot("gdn_page", "table", (lg, b.requests), i32),
            OperandSlot("gdn_unf", "table", (b.requests,), i32),
            OperandSlot("live", "table", (1,), i32),
            OperandSlot("ctx", "table", (b.requests,), i32),
            OperandSlot("positions", "table", (b.rows,), i32),
            OperandSlot("statics", "static", tuple(self._static.shape), i32),
            OperandSlot("norm", "weight", (b.hidden,), bf),
        ]
        for _, _, name in expert_names(b.program_layers, b.layer_types):
            ops.append(OperandSlot(name, "expert", (), None))
        self.spec = ProgramSpec(
            binding=b,
            write_form=WRITE_FORM_PLAIN_REF,
            operands=tuple(ops),
            outputs=(
                OutputSlot("out.streams", (b.rows, b.hc * b.hidden), bf, "out_streams"),
                OutputSlot("out.mixed", (b.rows, b.hidden), bf, "out_mixed"),
                OutputSlot("qsa.sink", (b.rows + 1, b.sink_width), i32, "sink"),
            ),
            pad_contracts=PAD_CONTRACTS,
            span_classes=(gdn_span_class(page_rows, ssm_rows, conv_rows),),
            gdn_m=1,
            package=None,
            rev=None,
            export_key=None,
            walk_snap=None,
            serve_ok=False,
        )

    @staticmethod
    def _static_tables(b: Binding) -> dict[str, np.ndarray]:
        """The selection template M-host's sink reads, and the program's
        layer ids (a stand-in for Compare's layer table)."""
        from vllm_torchtpu.runner.w0_standin import load_template

        return {
            "rel_table": load_template(),
            "layers": np.asarray(b.program_layers, np.int32),
        }

    def pack_weights(self, model: Any) -> dict[str, torch.Tensor]:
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

    def static_tables(self, device: Any) -> dict[str, torch.Tensor]:
        return {"statics": torch.from_numpy(self._static).to(device)}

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
    binding: Binding, *, page_rows: int, ssm_rows: int, conv_rows: int
) -> Program:
    """The program to bind: Compare's Flash wrapper on a pinned snapshot when
    it is installed (its snap, REV, export key and walked snap are logged at
    arm; a bind whose REV or key differs is refused, and serving needs the
    REV to be the walked snap), else the test double."""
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
