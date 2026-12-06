# SPDX-License-Identifier: Apache-2.0
"""q38 W0: Compare's serving build (``bottomup.compose.step_serve.StepServe``)
as the program the engine binds (runner/w0_interface.py ``Program``).

``VLLM_TPU_W0_PROGRAM`` names a JSON file: ``root`` (a laid snapshot of
serving-roofline, imported from there at arm as MiniMax's in-graph call
does), ``rev`` (its commit; a ``REV`` file in the root must agree),
``plan`` and ``step`` (the plan step whose config is built), and
``walk_snap`` (the snap Compare's walk passed, when there is one). The
config is built as Compare's ``serve_config`` lays it, at the engine's
request slots and pool pages.

The spec follows ``StepServe.jax_fn``'s call form one argument for one
operand: ``rows`` -> streams; ``pool`` -> the engine's one pool tensor
(Compare's entry lays it at gdn_pool, qsa_pool and qsai_cpool); the static
pack -> static (the rank's ``pack_static``); a step table -> table, the GDN
core's filled on the device by the engine (``gdn_fill``'s rule) and the QSA
kinds' by the program's host builder; ``step`` -> step (host builder);
``weight`` -> weight (``StepServe.weights`` over runner/w0_weights.py's
``EngineTensors``); ``expert`` -> the engine's stored tensor, reshaped
inside the entry where Compare's array splits a dimension of it (same
dtype, elements and leading dimension); ``scratch``, ``plant``, ``zero`` ->
allocated once. The call returns ``rows_io.OUTPUTS`` (the build's
``owned_rows``).

``host_ready`` is False: Compare's QSA tables and step operands come from its
host builder over its own recorded requests (``qsa.rank_operands`` over
``qsa_step.build``), which takes no engine step yet, so the bind refuses
the program until that entry or a device fill exists. ``serve_ok`` is False:
no stored module and no walked snap are bound yet.
"""

from __future__ import annotations

import dataclasses
import importlib
import json
import os
import sys
from typing import Any

import numpy as np
import torch

from vllm_torchtpu.runner import w0_interface as wi

GDN_STEP_TABLES = ("gdn_ntiles", "gdn_req0", "gdn_nreq", "gdn_unf", "gdn_page")
ROW_OUTPUTS = {
    "out.streams": "out_streams",
    "out.mixed": "out_mixed",
    "qsa.sink": "sink",
}
TORCH_DTYPES = {
    "bfloat16": torch.bfloat16,
    "float32": torch.float32,
    "int32": torch.int32,
    "float8_e4m3fn": torch.float8_e4m3fn,
    "int8": torch.int8,
    "uint8": torch.uint8,
}
# Compare's dtypes the engine holds as another of the same width; the entry
# bitcasts them back.
BITCAST_AS = {"uint32": torch.int32}


class W0ProgramError(RuntimeError):
    pass


@dataclasses.dataclass(frozen=True)
class ProgramFile:
    root: str
    rev: str
    plan: str
    step: str
    walk_snap: str | None = None

    @classmethod
    def read(cls, path: str) -> ProgramFile:
        with open(path) as fh:
            d = json.load(fh)
        missing = [k for k in ("root", "rev", "plan", "step") if not d.get(k)]
        if missing:
            raise W0ProgramError(f"VLLM_TPU_W0_PROGRAM {path}: missing {missing}")
        return cls(
            str(d["root"]),
            str(d["rev"]),
            str(d["plan"]),
            str(d["step"]),
            d.get("walk_snap"),
        )


def import_snapshot(root: str, rev: str):
    """``bottomup.compose.step_serve`` from the laid snapshot at ``root``."""
    if not os.path.isdir(os.path.join(root, "bottomup")):
        raise W0ProgramError(f"{root!r} holds no bottomup package")
    rev_file = os.path.join(root, "REV")
    if os.path.exists(rev_file):
        with open(rev_file) as fh:
            laid = fh.read().strip()
        if not (laid.startswith(rev) or rev.startswith(laid)):
            raise W0ProgramError(
                f"{root}: REV {laid!r}, the program file names {rev!r}"
            )
    if root not in sys.path:
        sys.path.insert(0, root)
    return importlib.import_module("bottomup.compose.step_serve")


def plan_config(plan: str, step: str) -> dict:
    with open(plan) as fh:
        d = json.load(fh)
    for s in d.get("steps", []):
        if s.get("name") == step:
            return dict(s["config"])
    raise W0ProgramError(f"plan {plan}: no step {step!r}")


def dtype_name(dtype: Any) -> str:
    import ml_dtypes  # noqa: F401  (registers bfloat16 and the f8 types)

    return str(np.dtype(dtype))


def torch_dtype(name: str) -> torch.dtype:
    if name in BITCAST_AS:
        return BITCAST_AS[name]
    if name not in TORCH_DTYPES:
        raise W0ProgramError(f"no engine dtype for {name}")
    return TORCH_DTYPES[name]


def to_torch(a: Any, device: Any) -> torch.Tensor:
    """A host array (numpy or jax; bf16 and e4m3 as ml_dtypes) as a fresh
    device tensor: uploaded, then made by a device op, so its buffer's
    history holds no host copy."""
    a = np.ascontiguousarray(np.asarray(a))
    name = a.dtype.name
    if name == "bfloat16":
        t = torch.from_numpy(a.view(np.int16).copy()).view(torch.bfloat16)
    elif name == "float8_e4m3fn":
        t = torch.from_numpy(a.view(np.uint8).copy()).view(torch.float8_e4m3fn)
    else:
        t = torch.from_numpy(a.copy())
    t = t.to(device)
    return t * 1 if t.is_floating_point() else t + 0


class StepServeProgram:
    """Compare's serving build bound by its call form (module docstring)."""

    packer_uploads = 0
    host_ready = False

    @classmethod
    def load(cls, path: str, binding: wi.Binding, *, mesh: Any, axis: str):
        conf = ProgramFile.read(path)
        ss = import_snapshot(conf.root, conf.rev)
        emit = importlib.import_module("bottomup.core.emit")
        cfg = ss.serve_config(
            plan_config(conf.plan, conf.step),
            requests=binding.requests,
            start_layer=1,
            pool_pages=binding.pool_pages,
        )
        serve = ss.StepServe(cfg, ranks=binding.tp)
        return cls(
            serve,
            binding,
            conf=conf,
            static_pack=ss.STATIC_PACK,
            table_len=emit.table_len,
            mesh=mesh,
            axis=axis,
        )

    def __init__(
        self,
        serve: Any,
        binding: wi.Binding,
        *,
        conf: ProgramFile,
        static_pack: str,
        table_len: Any,
        mesh: Any,
        axis: str,
    ) -> None:
        self.serve = serve
        self.conf = conf
        self.members_checked = 0
        self.static_pack = static_pack
        self._table_len = table_len
        self.ranks = list(serve.db.ranks)
        if len(self.ranks) != binding.tp:
            raise W0ProgramError(f"{len(self.ranks)} program ranks for TP {binding.tp}")
        self.inputs = {
            n: (tuple(int(d) for d in shape), dtype_name(dtype))
            for n, shape, dtype in serve.inputs
        }
        self._call, form, want = serve.jax_fn(mesh, axis)
        self.form = [(arg, role, list(names)) for arg, role, names in form]
        self._pack0, self.layout = serve.pack_static(self.ranks[0])
        fill = serve.fill_spec(self.ranks[0])
        self.kernel_shapes: dict[str, tuple[tuple[int, ...], str]] = {}
        self.bitcasts: dict[str, str] = {}
        self.reshapes: dict[str, tuple[int, ...]] = {}
        operands = [
            self._slot(binding, arg, role, names) for arg, role, names in self.form
        ]
        if sorted(want) != sorted(ROW_OUTPUTS):
            raise W0ProgramError(f"the call returns {want}, not {sorted(ROW_OUTPUTS)}")
        b = binding
        shapes = {
            "out.streams": ((b.rows, b.hc * b.hidden), torch.bfloat16),
            "out.mixed": ((b.rows, b.hidden), torch.bfloat16),
            "qsa.sink": ((b.sink_rows, b.sink_width), torch.int32),
        }
        outputs = tuple(
            wi.OutputSlot(n, shapes[n][0], shapes[n][1], ROW_OUTPUTS[n]) for n in want
        )
        g = fill.get("gdn")
        gdn_fill = None
        if g is not None:
            gdn_fill = wi.GdnFill(
                req_cap=int(g["req_cap"]),
                rpt=int(g["rpt"]),
                period=int(g["period"]),
                layers=tuple(int(x) for x in g["layers"]),
            )
        self.spec = wi.ProgramSpec(
            binding=binding,
            write_form=wi.WRITE_FORM_PLAIN_REF,
            operands=tuple(operands),
            outputs=outputs,
            pad_contracts=wi.PAD_CONTRACTS,
            span_classes=tuple(span_class(w) for w in serve.write_set()),
            gdn_m=int(serve.cfg.get("gdn", {}).get("m", 1)),
            package=conf.root,
            rev=conf.rev,
            export_key=None,
            walk_snap=conf.walk_snap,
            serve_ok=False,
            gdn_fill=gdn_fill,
        )

    # The spec ---------------------------------------------------------------------

    def _declared(self, name: str) -> tuple[tuple[int, ...], torch.dtype]:
        shape, dtype = self.inputs[name]
        if dtype in BITCAST_AS:
            self.bitcasts[name] = dtype
        return shape, torch_dtype(dtype)

    def _slot(self, b: wi.Binding, arg: str, role: str, names: list) -> wi.OperandSlot:
        if role == "rows":
            return wi.OperandSlot(arg, "streams", *self._declared(names[0]))
        if role == "pool":
            bad = [
                n for n in names if self.inputs[n] != (b.pool_shape, "float8_e4m3fn")
            ]
            if bad:
                raise W0ProgramError(
                    f"pool operands {[(n, self.inputs[n]) for n in bad]} are not the "
                    f"engine's pool {b.pool_shape} f8e4m3fn"
                )
            return wi.OperandSlot(arg, "pool", b.pool_shape, wi.POOL_DTYPE)
        if role == "table" and arg == self.static_pack:
            return wi.OperandSlot(arg, "static", (int(self._pack0.size),), torch.int32)
        if role == "table":
            fill = wi.FILL_DEVICE if arg in GDN_STEP_TABLES else wi.FILL_HOST
            return wi.OperandSlot(
                arg, "table", (self.step_table_len(arg),), torch.int32, fill
            )
        if role == "step":
            return wi.OperandSlot(arg, "step", *self._declared(arg), wi.FILL_HOST)
        if role in ("weight", "scratch", "plant", "zero"):
            return wi.OperandSlot(arg, role, *self._declared(arg))
        if role == "expert":
            self.kernel_shapes[arg] = self.inputs[arg]
            return wi.OperandSlot(arg, "expert", (), None)
        raise W0ProgramError(
            f"call argument {arg!r} of role {role!r} has no engine binding"
            + (" (a build without owned_rows)" if role == "out" else "")
        )

    def step_table_len(self, name: str) -> int:
        """A step table's operand length, as Compare lays its tables: the
        larger of its entries at rank 0 and its cap, at least the table
        minimum (``emit.table_len``)."""
        t = self.serve.db.tables(0)
        size = int(np.asarray(t[name]).size) if name in t else 0
        cap = max(int(b.table_caps.get(name) or 0) for b in self.serve.builts)
        return int(self._table_len(max(size, cap)))

    # Binding ----------------------------------------------------------------------

    def static_tables(self, device: Any, rank: int) -> dict[str, torch.Tensor]:
        pack, layout = self.serve.pack_static(self.ranks[rank])
        if layout != self.layout:
            raise W0ProgramError(
                f"rank {rank}'s static tables lay out unlike rank 0's, which the "
                "entry slices every rank by"
            )
        return {
            self.static_pack: torch.from_numpy(np.asarray(pack, np.int32)).to(device)
        }

    def pack_weights(self, model: Any, tensors: Any) -> dict[str, torch.Tensor]:
        """Compare's packer over the engine's tensors (``tensors.get``) at
        this rank, each array laid as a fresh device tensor. Before it, each
        folding QSA kind's DCP members (Compare's ``Packer.members``) must be
        the engine's group in its order; after it, the engine's own group q
        rows check the gathered member order (``w0_weights.check_members``)."""
        from vllm_torchtpu.runner.w0_weights import check_members

        device = next(model.parameters()).device
        rank = self.ranks[tensors.rank]
        folds = self.fold_kinds()
        for c, world in folds.items():
            p, group = tensors.members(world)
            want = (p, [self.ranks[r] for r in group])
            got = self.members(c, rank)
            if (int(got[0]), [int(r) for r in got[1]]) != want:
                raise W0ProgramError(
                    f"QSA kind {c}: the program's DCP members {got} are not the "
                    f"engine's {want}"
                )
        got = self.serve.weights(rank, tensors.get)
        if folds:
            layers = model.model.layers
            attn = {li: layers[li].self_attn for li in self.spec.binding.qsa_layers}
            self.members_checked = check_members(tensors, attn, max(folds.values()))
        return {n: to_torch(a, device) for n, a in got.items()}

    def fold_kinds(self) -> dict[str, int]:
        """{QSA kind: its DCP group size} of the kinds whose input projection
        folds the other members' gates in."""
        db = self.serve.db
        return {
            c: int(db.qcfgs[c].world)
            for c, m in db.mixers.items()
            if m == "qsa" and db.folds(c)
        }

    def members(self, c: str, rank: int):
        packer = importlib.import_module("bottomup.compose.step_weights").Packer
        return packer(self.serve).members(c, rank)

    def expert_tensors(self, model: Any) -> dict[str, torch.Tensor]:
        """The engine's stored expert tensors by Compare's names, read in
        place; where Compare's array splits a dimension of the engine's (the
        same dtype, elements and leading dimension), the entry reshapes it."""
        experts = wi.collect_expert_tensors(model, self.spec.binding)
        if set(experts) != set(self.kernel_shapes):
            raise W0ProgramError(
                f"expert operands {sorted(set(self.kernel_shapes) ^ set(experts))[:6]} "
                "differ between the program and the engine"
            )
        bad = []
        for n, t in experts.items():
            shape, dtype = self.kernel_shapes[n]
            same = torch_dtype(dtype) == t.dtype
            if tuple(t.shape) == shape and same:
                continue
            if same and t.numel() == int(np.prod(shape)) and t.shape[0] == shape[0]:
                self.reshapes[n] = shape
                continue
            bad.append(
                f"{n}: engine {tuple(t.shape)} {t.dtype}, program {shape} {dtype}"
            )
        if bad:
            raise W0ProgramError(
                "expert operands not readable in place: " + "; ".join(bad[:6])
            )
        return experts

    def host_step(self, step: wi.HostStep) -> dict[str, np.ndarray]:
        raise W0ProgramError(
            "Compare's QSA host builder takes no engine step (qsa.rank_operands over "
            "qsa_step.build reads the build's recorded requests)"
        )

    def jax_fn(self, mesh: Any, axis: str):
        """Compare's entry with each reshaped expert and each bitcast operand
        given back the form its build declares (per rank; the leading,
        sharded dimension unchanged)."""
        import jax.numpy as jnp
        from jax import lax

        names = [arg for arg, _, _ in self.form]
        reshape = {
            i: self.reshapes[n] for i, n in enumerate(names) if n in self.reshapes
        }
        bitcast = {
            i: self.bitcasts[n] for i, n in enumerate(names) if n in self.bitcasts
        }
        ranks = len(self.ranks)
        call = self._call

        def fn(*args):
            args = list(args)
            for i, shape in reshape.items():
                args[i] = args[i].reshape((ranks * shape[0], *shape[1:]))
            for i, dtype in bitcast.items():
                args[i] = lax.bitcast_convert_type(args[i], jnp.dtype(dtype))
            return tuple(call(*args))

        return fn


def span_class(w: dict) -> wi.SpanClass:
    """A ``StepServe.write_set`` entry as a span class (a class without row
    spans keeps ``span_rows`` None)."""
    regions = tuple(
        (str(n), int(lo), int(hi)) for n, lo, hi in (w.get("regions") or ())
    )
    rows = w.get("span_rows")
    return wi.SpanClass(str(w["class"]), None if rows is None else int(rows), regions)
