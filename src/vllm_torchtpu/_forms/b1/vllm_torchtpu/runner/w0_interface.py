# SPDX-License-Identifier: Apache-2.0
"""q38 W0: the serving interface of the whole-step program, in one place.

W0 is Compare's whole-step program: layers 1-47 and the final mixer of
Qwen3.8-Flash in one kernel, entered after the stock front (embedding, layer
0, layer 1's PLE). Everything the engine side (runner/w0_step.py) needs to
know about the program comes from the ``Program`` that ``load_program``
returns (Compare's answer: ~/workspace/tmp/v2-compare/cmp-w0iface/
brief.result.md, sections 1-7):

- ``spec.operands``: the program's operands in call order, each with its
  role, which says what engine tensor binds it (``ROLES``);
- ``spec.outputs``: what the call returns (under plain-ref writes only small
  words; the rows, the sink and the pool are written through operand refs);
- ``spec.span_classes``: the pool spans it writes, by class, for the shadow
  steps' save and restore;
- ``pack_weights`` / ``expert_tensors`` / ``static_tables``: the operands
  made at bind: Compare's packer applied to the engine's tensors, the stored
  routed-expert tensors read in place, the static tables;
- ``jax_fn``: its entry, one JAX function over the EP mesh, every operand
  and output the rank's own block (``P(axis)`` on dim 0).

Roles:

    streams      in.streams: the streams after layer 1's PLE, pad rows zeroed
    pool         a pool operand: the engine's unified KV pool, plain (never
                 aliased or donated); several operands may bind it
    out_mixed    out.mixed, written by plain ref; the tail reads it
    out_streams  out.streams, written by plain ref; the tail reads it
    sink         qsa.sink, layer 47's selection, written by plain ref
    scratch      rows the kernel writes before it reads: allocated once
    table        per-step table, filled on the device (runner/w0_tables.py)
    static       static table, made once at bind
    weight       packed non-expert weight, made once at bind
    expert       a stored routed-expert tensor, read in place

Until Compare's Flash wrapper lands (opus-task-cmp-w0serve), ``load_program``
returns ``TestDoubleProgram``: the same roles and call form, rows computed
from the streams and one packed norm, a valid sink selection, no pool
writes, and never allowed to serve. Its operand names follow Compare's laid
list where the role has one (``in.streams``, ``gdn_pool``, ``gdn_pool_out``,
``gdn_page``, ``gdn_unf``, ``out.mixed``, ``out.streams``, ``qsa.sink``).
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
    "out_mixed",
    "out_streams",
    "sink",
    "scratch",
    "table",
    "static",
    "weight",
    "expert",
)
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
    shape: tuple[int, ...]  # per rank; () for the pool (the engine's shape)
    dtype: Any  # torch dtype; None for the pool


@dataclasses.dataclass(frozen=True)
class OutputSlot:
    name: str
    shape: tuple[int, ...]
    dtype: Any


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


class Program(Protocol):
    spec: ProgramSpec
    # Operands made by upload at bind (design 4.4 allows 4).
    uploaded_operands: int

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
    streams through, the sink a valid selection (M-host's); rows past the
    live count zero (-1 in the sink)."""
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


def _plain_ref_writer(
    mixed_v, streams_v, sink_v, om_ref, os_ref, sink_ref, done_ref, sem
):
    """Writes the rows into the operand refs (plain-ref, as the program does)
    and one done word."""
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    for src, dst in ((mixed_v, om_ref), (streams_v, os_ref)):
        cp = pltpu.make_async_copy(src, dst, sem)
        cp.start()
        cp.wait()
    rows = sink_v.shape[0]
    cp = pltpu.make_async_copy(sink_v, sink_ref.at[pl.ds(0, rows)], sem)
    cp.start()
    cp.wait()
    done_ref[...] = jnp.ones(done_ref.shape, jnp.int32)


def write_rows_plain_ref(
    mixed, streams, sink_rows_v, out_mixed, out_streams, sink, *, interpret=False
):
    """``out_mixed``, ``out_streams`` and the sink's first rows written
    through their refs (none aliased to an output); returns a done word
    int32 [8, 128] that keeps the call live."""
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    any_ = pl.BlockSpec(memory_space=pl.ANY)
    return pl.pallas_call(
        _plain_ref_writer,
        out_shape=jax.ShapeDtypeStruct((8, 128), jnp.int32),
        in_specs=[any_] * 6,
        out_specs=pl.BlockSpec(memory_space=pltpu.VMEM),
        scratch_shapes=[pltpu.SemaphoreType.DMA(())],
        interpret=interpret,
        name="q38_w0_double_rows",
    )(mixed, streams, sink_rows_v, out_mixed, out_streams, sink)


def _double_local(
    *args, names: tuple[str, ...], hc: int, window: int, ratio: int, token_topk: int
):
    """One member's double step over the operands in call order."""
    a = dict(zip(names, args, strict=True))
    pool = a["gdn_pool"]
    words = lax.slice(pool, (0,) * pool.ndim, (1,) * (pool.ndim - 1) + (16,))
    probe = jnp.nan_to_num(
        jnp.sum(words.astype(jnp.float32)), nan=0.0, posinf=0.0, neginf=0.0
    )
    probe = probe + jnp.sum(
        a["gdn_page"][:, :1] + a["gdn_unf"][:1] + a["ctx"][:1]
    ).astype(jnp.float32)
    for n in names:
        if n.startswith(("w13:", "w2:", "s13:", "s2:")):
            flat = a[n].reshape(-1)[:1].astype(jnp.float32)
            probe = probe + jnp.nan_to_num(flat[0], nan=0.0, posinf=0.0, neginf=0.0)
    mixed, streams, sink = double_rows(
        a["in.streams"],
        a["norm"],
        a["rel_table"],
        a["positions"],
        a["live"],
        hc=hc,
        window=window,
        ratio=ratio,
        token_topk=token_topk,
    )
    mixed = (mixed.astype(jnp.float32) + probe * 0.0).astype(mixed.dtype)
    done = write_rows_plain_ref(
        mixed, streams, sink, a["out.mixed"], a["out.streams"], a["qsa.sink"]
    )
    return (done,)


class TestDoubleProgram:
    """Compare's program until its wrapper lands: the roles and call form of
    the interface, no pool writes, never allowed to serve."""

    __test__ = False  # not a pytest class
    uploaded_operands = 1  # the selection template

    def __init__(
        self, binding: Binding, *, page_rows: int, ssm_rows: int, conv_rows: int
    ):
        b = binding
        lg = len(b.gdn_layers)
        bf, i32 = torch.bfloat16, torch.int32
        ops = [
            OperandSlot("in.streams", "streams", (b.rows, b.hc * b.hidden), bf),
            OperandSlot("gdn_pool", "pool", (), None),
            OperandSlot("gdn_pool_out", "pool", (), None),
            OperandSlot("out.mixed", "out_mixed", (b.rows, b.hidden), bf),
            OperandSlot("out.streams", "out_streams", (b.rows, b.hc * b.hidden), bf),
            OperandSlot("qsa.sink", "sink", (b.sink_rows, b.sink_width), i32),
            OperandSlot("gdn_page", "table", (lg, b.requests), i32),
            OperandSlot("gdn_unf", "table", (b.requests,), i32),
            OperandSlot("live", "table", (1,), i32),
            OperandSlot("ctx", "table", (b.requests,), i32),
            OperandSlot("positions", "table", (b.rows,), i32),
            OperandSlot("norm", "weight", (b.hidden,), bf),
            OperandSlot("rel_table", "weight", (), torch.float32),
        ]
        for _, _, name in expert_names(b.program_layers, b.layer_types):
            ops.append(OperandSlot(name, "expert", (), None))
        self.spec = ProgramSpec(
            binding=b,
            write_form=WRITE_FORM_PLAIN_REF,
            operands=tuple(ops),
            outputs=(OutputSlot("done", (8, 128), i32),),
            pad_contracts=PAD_CONTRACTS,
            span_classes=(gdn_span_class(page_rows, ssm_rows, conv_rows),),
            gdn_m=1,
            package=None,
            rev=None,
            export_key=None,
            walk_snap=None,
            serve_ok=False,
        )

    def pack_weights(self, model: Any) -> dict[str, torch.Tensor]:
        """The norm (the final mixer's first parameter's leading values, or
        ones) as a fresh device result, and the selection template."""
        from vllm_torchtpu.runner.w0_standin import load_template

        b = self.spec.binding
        device = next(model.parameters()).device
        norm = torch.ones(b.hidden, dtype=torch.bfloat16, device=device)
        first = next(iter(model.model.hyper_connection_mixer.parameters()), None)
        if first is not None and first.numel() >= b.hidden:
            norm = first.detach().reshape(-1)[: b.hidden].to(torch.bfloat16) * 1
        tmpl = torch.from_numpy(load_template()).to(device)
        return {"norm": norm, "rel_table": tmpl}

    def expert_tensors(self, model: Any) -> dict[str, torch.Tensor]:
        return collect_expert_tensors(model, self.spec.binding)

    def static_tables(self, device: Any) -> dict[str, torch.Tensor]:
        return {}

    def jax_fn(self, mesh: Any, axis: str):
        from jax.sharding import PartitionSpec

        b = self.spec.binding
        names = tuple(o.name for o in self.spec.operands)
        spec = PartitionSpec(axis)
        body = functools.partial(
            _double_local,
            names=names,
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
                out_specs=(spec,) * len(self.spec.outputs),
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
