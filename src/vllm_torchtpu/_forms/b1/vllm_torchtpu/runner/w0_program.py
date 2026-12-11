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

Paths are named relative to the workspace root, ``TPU_MK_PROGRAM_ROOT``
(the workspace on the VM, the share's mount in a pod): the program file's
``root``, ``plan`` and ``module`` resolve against it (the store's files
sit beside ``module``), and the plan's own inputs stay as the plan names
them, with the root handed to Compare's ``serve_config`` and
``StepServe`` where they take one and set in the process's environment. A
plan that names an absolute path is refused by name.

The spec follows ``StepServe.jax_fn``'s call form one argument for one
operand: ``rows`` -> by the sidecar's role detail, streams, or (a program
from the token ids, the program file's ``start_layer`` 0, which the plan step
must lay) tokens and ple_ids; ``embed`` and ``ple_table`` -> the engine
tensor the detail names, read in place; a ``bind`` operand that is no input
of the device fill -> the engine tensor its detail names (``ENGINE_BIND``:
the PLE table's scale), read in place; ``pool`` -> the engine's one pool tensor
(Compare's entry lays it at gdn_pool, qsa_pool and qsai_cpool); the static
pack -> static (the rank's ``pack_static``); a step table -> table, the GDN
core's filled on the device by the engine (``gdn_fill``'s rule) and the QSA
kinds' by the program's host builder; ``step`` -> step (host builder);
``weight`` -> weight (``StepServe.weights`` over runner/w0_weights.py's
``EngineTensors``); ``expert`` -> the engine's stored tensor, reshaped
inside the entry where Compare's array splits a dimension of it (same
dtype, elements and leading dimension); ``scratch``, ``plant``, ``zero`` ->
allocated once; a routed expert is bound by its sidecar role detail (model
layer, Compare prefix) where the store states one. The call returns
``rows_io.OUTPUTS`` (the build's ``owned_rows``); the sidecar's
``counter_caps`` ``fin_entry`` names ex.fin's lane of entry flags.

Compare's QSA tables and step operands come from its host builder over the
engine's step (``StepServe.qsa_host_step``, compose/qsa_fill.py, from
270165ea2): ``host_ready`` holds where the snapshot has it, and the bind
refuses a program without it. Its tables are per owner, stacked under one
name each in block order (a page table per main-KV pair, one per
compressed-key owner group, the ring pages per layer); the engine hands the
builder its block tables in that order with its TP rank, KV scales and
rotary rows (``HostStep``, runner/w0_tables.py ``OwnerTables`` and
``qsa_constants``), and the operands ride the one packed upload.
``kv_source`` reads the paired KV write set from the stacked ``qsa_kvrow``
(``kv_source_of``), ``key_source`` the key blocks and rings from the
per-owner key and ring tables (``key_source_of``). ``serve_ok`` is False: no
walked snap is bound yet.

A store whose step fills its QSA tables on the device (the fill spec's
``qsa.<kind>.device_fill``, Flash Ruling 211 L974 (B)) takes the fill's
inputs in place of those tables: ``step`` operands the step model lays from
the forward context each step (``FILL_FORWARD``, by the input's ``what``:
the context lengths, the main-KV pair owners', the compressed groups' and
the raw rings' block tables, each padded with zeros or cut to its width),
and ``bind`` operands laid once at bind (``bind_arrays``: Compare's
``packed_rope`` of the engine's rotary rows, the KV scales). No operand is
host-filled. The fill exported alone (``<key>.fill.mlirbc``, its sidecar
``<key>.fill.json``; ``FillExport``) is what shadow steps run to compare its
tables with the host builder's at the true context (``oracle_step``); the
paired KV and key write sets are read from those tables. The fill's
overflow word rides ex.meta's ``fill_over_lane`` (``fill_over_of``).

The stored module (L293): the program file's ``module`` names the sidecar
``<key>.json`` Compare's store writes beside ``<key>.mlirbc``. The step is
then declared only (``StepServe.declared``, no kernel traced), and the call
form, outputs, static layout, fill spec and write set are the sidecar's. At
load its key must be ``export_key`` of its own inputs, and every input the
engine can derive must equal the engine's: the REV, the config, the rank at
each mesh index, the call order and each argument's shape and dtype, the
operand avals, the tables, the libtpu flags the process runs under as it
reads them at load (logged), the jax, jaxlib and libtpu versions, the fori
patch and CMP_TARGET_HARDWARE (``process_fields``; a key without them is
refused), and the parts' signatures only where this process built the parts.
Each rank's static pack is checked against the stored layout when it is
laid. The call runs the stored module (``stored_call``), never a build of
this process.
"""

from __future__ import annotations

import dataclasses
import functools
import importlib
import json
import os
import re
import sys
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
import torch

from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.runner import w0_interface as wi
from vllm_torchtpu.runner import w0_weights as ww

logger = init_logger(__name__)

GDN_STEP_TABLES = ("gdn_ntiles", "gdn_req0", "gdn_nreq", "gdn_unf", "gdn_page")
# Compare's live-row tables under live_reqs (decode.LIVE_ROWS, LIVE_ROWS_D),
# which its pad-row zeroing and ex.fin's live mask read, with the fill rule
# Compare's fill spec names for each (StepServe.live_rows_rules: word 0 the
# live requests x its "q", from 6f0bc30bf). The engine's device fill makes
# them every step (w0_tables.fill_tables: live x window, and live).
LIVE_STEP_TABLES = ("live_rows", "live_rows_d")
LIVE_RULES = {"live_rows": "live_rows", "live_rows_d": "live_reqs"}
# The spare-rows GDN ring's step tables (Compare's ``step_serve._STEP_GDN_RING``
# under its spare form, rule "gdn_ring"): the engine fills them from its
# per-request fold counter and the read-offset word (addendum 2b P3 / P6;
# runner/w0_tables.py ``ring_tables``).
GDN_RING_TABLES = ("gdn_word", "gdn_fold", "gdn_tfold")
# Fill rules of Compare's fill spec the engine's device fill implements
# (runner/w0_tables.py); every other per-step operand is host-filled.
# The PLE step tables of a program from the token ids (w0_tables.fill_tables:
# the PLE group's read checkpoint and its checkpoint pages a verify position).
PLE_STEP_TABLES = ("ple_read", "ple_ckpt")
DEVICE_RULES = ("gdn_fill", "gdn_ring", *LIVE_RULES.values(), *PLE_STEP_TABLES)
# The engine's table a device rule fills, for a step table of another name
# under that rule (a token-form program's ple_live under live_rows).
RULE_TABLES = {
    **{r: t for t, r in LIVE_RULES.items()},
    **{t: t for t in PLE_STEP_TABLES},
}
# The inputs F, the ring's fold-only program (2b P7), may take: the engine's
# pool and the GDN step tables the engine fills for a chunk W0 does not take.
FOLD_INPUTS = ("gdn_page", "gdn_ntiles", "gdn_req0", "gdn_nreq", *GDN_RING_TABLES)
ROW_OUTPUTS = {
    "out.streams": "out_streams",
    "out.mixed": "out_mixed",
    "qsa.sink": "sink",
}
# The serving counters a step returns (Compare's rows_io.FIN / EXMETA, from
# v2-cmp-qsainside c7704f247; Flash Ruling 131 L615, L616): name -> role.
COUNTER_OUTPUTS = {"ex.fin": "rowfinite", "ex.meta": "meta", "ex.ent": "entry"}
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
TORCH_NP = {t: n for n, t in TORCH_DTYPES.items()}


def effective_flags(flags) -> list[str]:
    """``flags`` as libtpu takes them (a later value of a flag replaces an
    earlier one), sorted."""
    last = {}
    for f in flags:
        last[f.split("=", 1)[0]] = f
    return sorted(last.values())


# Flags that only write files (XLA's dumps) and change no compiled program:
# left out of the flags a module is keyed and checked by.
DUMP_FLAG_PREFIXES = ("--xla_dump",)


def libtpu_flags() -> list[str]:
    """The libtpu flags this process runs under: LIBTPU_INIT_ARGS as it reads
    when the module loads, after env_override's import defaults and JAX's
    launch barrier (Ruling 138 L654: the live process, never a file), without
    the dump flags (``DUMP_FLAG_PREFIXES``)."""
    flags = os.environ.get("LIBTPU_INIT_ARGS", "").split()
    return effective_flags([f for f in flags if not f.startswith(DUMP_FLAG_PREFIXES)])


def torch_tpu_version() -> str | None:
    """The installed torch_tpu's version (the engine's op that calls the
    module), None where it is not installed."""
    from importlib import metadata

    try:
        return metadata.version("torch_tpu")
    except metadata.PackageNotFoundError:
        return None


def fori_patch_applied() -> bool:
    """Whether this process lowers Pallas with env_override's fori patch
    (``_patch_jax_pallas_fori_lowering`` sets the sentinel when it applied)."""
    from jax._src.pallas.mosaic import lowering

    return bool(getattr(lowering, "_torchtpu_fori_patch_applied", False))


def process_fields() -> dict[str, Any]:
    """The process settings the stored module's key records and the load
    compares beyond the flags and versions (Ruling 137 L648, L651): the fori
    patch, and the CMP_TARGET_HARDWARE Compare's builder reads in the
    declared load."""
    return {
        "fori_patch": fori_patch_applied(),
        "cmp_target_hardware": os.environ.get("CMP_TARGET_HARDWARE"),
    }


def _norm(x: Any) -> Any:
    """``x`` as JSON keeps it (tuples as lists, keys sorted)."""
    return json.loads(json.dumps(x, sort_keys=True, default=str))


class W0ProgramError(RuntimeError):
    pass


@dataclasses.dataclass(frozen=True)
class ProgramFile:
    root: str
    rev: str
    plan: str
    step: str
    walk_snap: str | None = None
    module: str | None = None
    walk_order: tuple[int, ...] | None = None
    # F's sidecar (``<key>.json`` beside ``<key>.mlirbc``) for a ring module.
    fold: str | None = None
    # The program's first layer (the plan step's ``start_layer``): 1 takes the
    # streams after layer 1's PLE, 0 the token ids.
    start_layer: int = 1
    # The drafts part's stored sidecar (runner/w0_drafts.py), None without
    # one, and the snapshot it was stored at (root and rev; None: part 0's).
    drafts_module: str | None = None
    drafts_root: str | None = None
    drafts_rev: str | None = None

    @classmethod
    def read(cls, path: str, root: str | None = None) -> ProgramFile:
        """The program file, its ``root``, ``plan``, ``module`` and
        ``drafts_module`` resolved against the workspace root ``root`` when
        given (an absolute path stays as it is)."""
        with open(path) as fh:
            d = json.load(fh)
        missing = [k for k in ("root", "rev", "plan", "step") if not d.get(k)]
        if missing:
            raise W0ProgramError(f"VLLM_TPU_W0_PROGRAM {path}: missing {missing}")

        def at(p: str | None) -> str | None:
            return p if p is None or root is None else os.path.join(root, p)

        return cls(
            str(at(str(d["root"]))),
            str(d["rev"]),
            str(at(str(d["plan"]))),
            str(d["step"]),
            d.get("walk_snap"),
            at(d.get("module")),
            tuple(int(r) for r in d["walk_order"]) if d.get("walk_order") else None,
            at(d.get("fold")),
            int(d.get("start_layer", 1)),
            at(d.get("drafts_module")),
            at(d.get("drafts_root")),
            d.get("drafts_rev"),
        )


ROOT_ENV = "TPU_MK_PROGRAM_ROOT"


def program_root() -> str:
    """The workspace root the program's paths are named relative to."""
    from vllm_torchtpu import envs

    root = envs.TPU_MK_PROGRAM_ROOT
    if not root:
        raise W0ProgramError(
            f"{ROOT_ENV} is not set: the program's paths are named relative to the "
            "workspace root (the workspace on the VM, the share's mount in a pod)"
        )
    root = os.path.abspath(os.path.expanduser(root))
    if not os.path.isdir(root):
        raise W0ProgramError(f"{ROOT_ENV} {root!r} is not a directory")
    return root


def absolute_paths(value: Any, name: str = "") -> list[str]:
    """The names (dotted keys, list indices) of every string in ``value``
    that is an absolute or home-relative path."""
    if isinstance(value, str):
        return [name] if value.startswith(("/", "~")) else []
    if isinstance(value, dict):
        return [
            p
            for k, v in value.items()
            for p in absolute_paths(v, f"{name}.{k}" if name else str(k))
        ]
    if isinstance(value, (list, tuple)):
        return [
            p for i, v in enumerate(value) for p in absolute_paths(v, f"{name}[{i}]")
        ]
    return []


def rev_of_root(root: str) -> str | None:
    """The ``REV`` file of a laid snapshot, None where it has none."""
    rev_file = os.path.join(root, "REV")
    if not os.path.exists(rev_file):
        return None
    with open(rev_file) as fh:
        return fh.read().strip()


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
    loaded = sys.modules.get("bottomup")
    if loaded is not None and loaded.__file__ is not None:
        have = os.path.dirname(os.path.dirname(os.path.abspath(loaded.__file__)))
        if os.path.realpath(have) != os.path.realpath(root):
            # One bottomup package a process: a second program (the 32-slot
            # key beside the 64-slot one) runs the snapshot loaded first.
            logger.warning(
                "q38 W0 program snapshot %s (REV %s): the process runs the bottomup "
                "package already loaded from %s; files that differ: %s",
                root,
                rev,
                have,
                snapshot_differences(have, root) or "none",
            )
            return importlib.import_module("bottomup.compose.step_serve")
    if root not in sys.path:
        sys.path.insert(0, root)
    return importlib.import_module("bottomup.compose.step_serve")


def snapshot_differences(a: str, b: str) -> list[str]:
    """The bottomup package's .py files that differ between snapshot roots
    ``a`` and ``b`` (present in one only, or with other bytes)."""

    def files(root):
        base = os.path.join(root, "bottomup")
        out = {}
        for d, _, names in os.walk(base):
            for n in names:
                if n.endswith(".py"):
                    full = os.path.join(d, n)
                    out[os.path.relpath(full, root)] = full
        return out

    fa, fb = files(a), files(b)
    differ = []
    for rel in sorted(set(fa) | set(fb)):
        if rel not in fa or rel not in fb:
            differ.append(rel)
            continue
        with open(fa[rel], "rb") as x, open(fb[rel], "rb") as y:
            if x.read() != y.read():
                differ.append(rel)
    return differ


def start_layer_of(path: str) -> int:
    """The program file's first layer (``ProgramFile.start_layer``), read
    before the bind lays the engine's binding."""
    return ProgramFile.read(path).start_layer


def plan_config(plan: str, step: str) -> dict:
    """The plan step's config; a config naming an absolute path is refused,
    each such entry by name (its inputs are named relative to the workspace
    root)."""
    with open(plan) as fh:
        d = json.load(fh)
    for s in d.get("steps", []):
        if s.get("name") == step:
            bad = absolute_paths(s["config"])
            if bad:
                raise W0ProgramError(
                    f"plan {plan} step {step!r} names absolute paths at {bad}: its "
                    f"inputs are named relative to the workspace root ({ROOT_ENV})"
                )
            return dict(s["config"])
    raise W0ProgramError(f"plan {plan}: no step {step!r}")


def _with_root(fn: Any, root: str) -> dict:
    import inspect

    return {"root": root} if "root" in inspect.signature(fn).parameters else {}


def dtype_name(dtype: Any) -> str:
    import ml_dtypes  # noqa: F401  (registers bfloat16 and the f8 types)

    return str(np.dtype(dtype))


def torch_dtype(name: str) -> torch.dtype:
    if name in BITCAST_AS:
        return BITCAST_AS[name]
    if name not in TORCH_DTYPES:
        raise W0ProgramError(f"no engine dtype for {name}")
    return TORCH_DTYPES[name]


def output_slots(binding: Any, want: Sequence[str], out_avals=None) -> tuple:
    """The call's outputs (``want``, in call order) at each rank's shape: the
    rows and the sink at the binding's, the serving counters at the stored
    module's (``out_avals``, the sidecar's global shapes, dim 0 over the TP
    ranks; a step under 128 rows a rank returns ex.fin at 128 rows a rank).
    The step model is traced at these shapes (the program op's fake), so a
    counter at another shape than the module's is read as a reshaped view of
    its words. A row output unlike the module's is refused, naming it; the
    sink may hold fewer rows than the binding's (its readers take the step's
    first rows)."""
    roles = {**ROW_OUTPUTS, **COUNTER_OUTPUTS}
    unknown = [n for n in want if n not in roles]
    # qsa.sink is optional: a sel_sink 0 store returns no sink (bound only
    # where no MTP draft reads one, w0_operands.check_outputs).
    needed = set(ROW_OUTPUTS) - {"qsa.sink"}
    if not needed <= set(want) or unknown:
        raise W0ProgramError(
            f"the call returns {list(want)}: needs {sorted(needed)}, binds "
            f"also qsa.sink and {sorted(COUNTER_OUTPUTS)}, not {unknown}"
        )
    b = binding
    shapes = {
        "out.streams": ((b.rows, b.hc * b.hidden), torch.bfloat16),
        "out.mixed": ((b.rows, b.hidden), torch.bfloat16),
        "qsa.sink": ((b.sink_rows, b.sink_width), torch.int32),
        # ex.fin: row r lane 0 is 1 where the experts' finite select took a
        # non-finite value out of live row r, and the lane FIN_LIVE_KEY
        # names carries the live rows; ex.meta: row 0 lanes 0-2 the most
        # entries, the most sorted rows a layer took, the over-cap OR.
        "ex.fin": ((b.rows, 128), torch.int32),
        "ex.meta": ((8, 128), torch.int32),
        # ex.ent: a program from the token ids, the entry flags apart from
        # ex.fin (counter_caps fin_entry names its lane).
        "ex.ent": ((b.rows, 128), torch.int32),
    }
    if out_avals is not None:
        if len(out_avals) != len(want):
            raise W0ProgramError(
                f"the stored module returns {len(out_avals)} outputs, the call "
                f"form names {len(want)} ({list(want)})"
            )
        for n, (shape, dtype) in zip(want, out_avals):
            shape = tuple(int(d) for d in shape)
            if not shape or shape[0] % b.tp:
                raise W0ProgramError(
                    f"the stored module's {n} {list(shape)} does not split over "
                    f"{b.tp} ranks on dim 0"
                )
            got = (shape[0] // b.tp, *shape[1:])
            want_shape = tuple(shapes[n][0])
            if n in COUNTER_OUTPUTS:
                shapes[n] = (got, shapes[n][1])
            elif n == "qsa.sink" and got[1:] == want_shape[1:] and got[0] <= want_shape[0]:
                pass
            elif got != want_shape:
                raise W0ProgramError(
                    f"the stored module returns {n} at {list(got)} a rank, the "
                    f"binding lays {list(shapes[n][0])}"
                )
            if torch_dtype(str(dtype)) != shapes[n][1]:
                raise W0ProgramError(
                    f"the stored module returns {n} as {dtype}, the engine reads "
                    f"{shapes[n][1]}"
                )
    return tuple(wi.OutputSlot(n, shapes[n][0], shapes[n][1], roles[n]) for n in want)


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


def array_digest(a: Any) -> str:
    """A host array's dtype, shape and bytes as one digest."""
    import hashlib

    a = np.ascontiguousarray(np.asarray(a))
    h = hashlib.blake2b(digest_size=16)
    h.update(f"{a.dtype.name} {a.shape}".encode())
    h.update(memoryview(a.reshape(-1).view(np.uint8)))
    return h.hexdigest()


class StepServeProgram:
    """Compare's serving build bound by its call form (module docstring)."""

    packer_uploads = 0
    rank_order: tuple[int, ...] | None = None
    fill_export: FillExport | None = None
    fold_export: FoldExport | None = None
    # Each packed weight's ``array_digest`` (``pack_weights``).
    weight_digests: dict[str, str] = {}
    fin_entry: int | None = None
    entry_role = "rowfinite"

    @classmethod
    def load(
        cls,
        path: str,
        binding: wi.Binding,
        *,
        mesh: Any,
        axis: str,
        mesh_order: tuple[int, ...] | None = None,
    ):
        """The program file's plan step built as ``serve_config`` lays it at the
        engine's request slots, pool pages and EP mesh order (the rank at each
        mesh index, an input of the build from v2-cmp-w0serve 8b33b0570)."""
        root = program_root()
        os.environ[ROOT_ENV] = root
        conf = ProgramFile.read(path, root)
        ss = import_snapshot(conf.root, conf.rev)
        emit = importlib.import_module("bottomup.core.emit")
        words = {}
        if mesh_order is not None:
            import inspect

            if "mesh_order" not in inspect.signature(ss.serve_config).parameters:
                raise W0ProgramError(
                    f"{conf.root}: serve_config takes no mesh_order (a build before "
                    "Ruling 130's rank order), the engine's mesh is "
                    f"{tuple(mesh_order)}"
                )
            words["mesh_order"] = list(mesh_order)
        if conf.start_layer != binding.start_layer:
            raise W0ProgramError(
                f"{path}: start_layer {conf.start_layer}, the engine's binding lays "
                f"layers from {binding.start_layer}"
            )
        plan = plan_config(conf.plan, conf.step)
        if int(plan.get("start_layer", conf.start_layer)) != conf.start_layer:
            raise W0ProgramError(
                f"{path}: start_layer {conf.start_layer}, the plan step "
                f"{conf.step!r} lays {plan.get('start_layer')}"
            )
        cfg = ss.serve_config(
            plan,
            requests=binding.requests,
            start_layer=conf.start_layer,
            pool_pages=binding.pool_pages,
            **words,
            **_with_root(ss.serve_config, root),
        )
        # A stored module's step is declared only (no kernel traced, L293),
        # with the built kernels' tables and the call form's inputs from the
        # sidecar where the snapshot's declared takes them (e4d118757).
        if conf.module:
            import inspect

            stored = {}
            if "stored" in inspect.signature(ss.StepServe.declared).parameters:
                stored["stored"] = conf.module
            serve = ss.StepServe.declared(
                cfg,
                ranks=binding.tp,
                **stored,
                **_with_root(ss.StepServe.declared, root),
            )
        else:
            serve = ss.StepServe(
                cfg, ranks=binding.tp, **_with_root(ss.StepServe, root)
            )
        settings = None
        if hasattr(ss, "compare_settings"):
            settings = (ss.process_settings, ss.compare_settings)
        return cls(
            serve,
            binding,
            conf=conf,
            static_pack=ss.STATIC_PACK,
            table_len=emit.table_len,
            mesh=mesh,
            axis=axis,
            export_key=ss.export_key,
            settings=settings,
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
        export_key: Any = None,
        settings: Any = None,
    ) -> None:
        self.serve = serve
        self._settings = settings
        # Compare's host builder over the engine's step (qsa_fill, 270165ea2).
        self.host_ready = hasattr(serve, "qsa_host_step")
        self.qsa_kinds = [c for c, m in serve.db.mixers.items() if m == "qsa"]
        self.conf = conf
        self.members_checked = 0
        self.win_checked = 0
        self.static_pack = static_pack
        self._table_len = table_len
        self.ranks = list(serve.db.ranks)
        if len(self.ranks) != binding.tp:
            raise W0ProgramError(f"{len(self.ranks)} program ranks for TP {binding.tp}")
        self.inputs = {
            n: (tuple(int(d) for d in shape), dtype_name(dtype))
            for n, shape, dtype in serve.inputs
        }
        self.side = None
        if conf.module:
            with open(conf.module) as fh:
                self.side = json.load(fh)
        if self.side is not None:
            # The stored module's call form, outputs, static layout, fill spec
            # and write set as its sidecar records them (Compare's
            # tools/store.py); jax_fn calls the module itself.
            self._call = None
            calls = self.side["inputs"]["call_form"]
            form = [(c["arg"], c["role"], c["operands"]) for c in calls]
            want = list(self.side["outputs"])
            self.layout = {
                n: (int(v[0]), int(v[1]))
                for n, v in self.side["inputs"]["static_layout"].items()
            }
            (pack,) = (c for c in calls if c["arg"] == static_pack)
            self._pack_words = int(pack["shape"][0])
            fill = self.fill = self.side["fill_spec"]
            writes = self.side["write_set"]
        else:
            self._call, form, want = serve.jax_fn(mesh, axis)
            pack0, self.layout = serve.pack_static(self.ranks[0])
            self._pack_words = int(pack0.size)
            fill = self.fill = serve.fill_spec(self.ranks[0])
            writes = serve.write_set()
        self.form = [(arg, role, list(names)) for arg, role, names in form]
        # The device fill of the QSA tables (module docstring): its kind's
        # record, and its inputs {name: (role, what)}.
        self.device_fill = device_fill_of(fill, self.qsa_kinds)
        self.fill_inputs = {
            str(n): (str(v["role"]), str(v["what"]))
            for n, v in (
                (self.device_fill[1].get("inputs") or {}) if self.device_fill else {}
            ).items()
        }
        if self.device_fill is not None:
            if self.side is None:
                raise W0ProgramError(
                    "a device fill of the QSA tables binds from a stored module only"
                )
            if not self.host_ready:
                raise W0ProgramError(
                    "the step fills its QSA tables on the device and the snapshot "
                    "has no host builder (qsa_host_step) to compare the fill with"
                )
            self.fill_export = FillExport.read(
                conf.module,
                self.side,
                self.device_fill[1],
                len(self.ranks),
                static_pack=static_pack,
            )
        self.fill_rules: dict[str, Any] = {}
        self.kernel_shapes: dict[str, tuple[tuple[int, ...], str]] = {}
        self.bitcasts: dict[str, str] = {}
        self.reshapes: dict[str, tuple[int, ...]] = {}
        # Each routed expert's (model layer, Compare prefix) where the sidecar
        # states it (the store's roles).
        self.expert_details: dict[str, tuple[int, str]] = {}
        operands = [
            self._slot(binding, arg, role, names) for arg, role, names in self.form
        ]
        outputs = output_slots(
            binding,
            want,
            None if self.side is None else self.side.get("out_avals"),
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
        self.stored_layout = (self.side or {}).get(LAYOUT_KEY)
        self.cap_refusal = cap_refusal_of((self.side or {}).get(META_CAPS_KEY))
        self.timeout_lane = timeout_lane_of((self.side or {}).get(META_CAPS_KEY))
        self.marker = marker_of((self.side or {}).get(META_CAPS_KEY))
        self.fill_over = fill_over_of((self.side or {}).get(META_CAPS_KEY))
        self.span_clamp = span_clamp_of((self.side or {}).get(META_CAPS_KEY))
        self.fin_live = fin_live_of((self.side or {}).get(FIN_LIVE_KEY))
        self.fin_entry, entry_out = fin_entry_of(self.side)
        if self.fin_entry is None and "ex.ent" in want:
            # ex.ent's form (cmp-flashtok, agreed 12-09): every lane of row r
            # 1 where row r's layer-1 entry streams are non-finite; lane 0 read.
            self.fin_entry, entry_out = 0, "ex.ent"
        self.entry_role = {**ROW_OUTPUTS, **COUNTER_OUTPUTS}.get(entry_out, "rowfinite")
        if self.fin_entry is not None and entry_out not in want:
            raise W0ProgramError(
                f"the sidecar's fin_entry names {entry_out}, which the call does not "
                f"return ({want})"
            )
        self.reset_flags = reset_flags_of((self.side or {}).get(RESET_FLAGS_KEY))
        if self.side is not None and "ex.fin" in want and self.fin_live is None:
            raise W0ProgramError(
                f"the stored module returns ex.fin and its sidecar states no "
                f"{FIN_LIVE_KEY} form: the engine has no value to check its write by "
                "(Flash Ruling 148 L711)"
            )
        # The write sets' tables: the operands, or the device fill's laid
        # tables, which shadow steps read from the host builder.
        sources = list(operands)
        if self.fill_export is not None:
            sources += self.fill_export.laid
        self.kv_source = kv_source_of(sources, writes, binding)
        self.key_source = key_source_of(sources, writes, binding)
        self.module = None
        key = None
        # The rank at each mesh index the build laid its rank statics for
        # (Ruling 130 L608): the stored module's, else the config's, else the
        # identity a build before that rule assumes.
        if hasattr(serve, "rank_order"):
            order = serve.rank_order()
        else:
            order = serve.cfg.get("mesh_order") or range(len(self.ranks))
        self.rank_order = tuple(int(r) for r in order)
        if conf.module:
            key = self.check_export(conf.module, export_key, operands)
        gdn_ring = gdn_ring_of(serve.cfg.get("gdn", {}), gdn_fill, writes, self.form)
        if conf.fold is not None:
            if self.side is None or gdn_ring is None:
                raise W0ProgramError(
                    f"the program file names F ({conf.fold}) for a step without the "
                    "spare-rows ring's stored module"
                )
            self.fold_export = FoldExport.read(
                conf.fold,
                self.side,
                len(self.ranks),
                self.static_pack,
                ring_record=os.path.splitext(conf.module)[0] + ".ringform.json"
                if conf.module
                else None,
            )
        self.spec = wi.ProgramSpec(
            binding=binding,
            write_form=wi.WRITE_FORM_PLAIN_REF,
            operands=tuple(operands),
            outputs=outputs,
            pad_contracts=wi.PAD_CONTRACTS,
            span_classes=tuple(span_class(w) for w in writes),
            gdn_m=int(serve.cfg.get("gdn", {}).get("m", 1)),
            package=conf.root,
            rev=conf.rev,
            export_key=key,
            walk_snap=conf.walk_snap,
            serve_ok=False,
            gdn_fill=gdn_fill,
            walk_order=conf.walk_order,
            in_place=derived_in_place(self.side),
            gdn_ring=gdn_ring,
        )

    # The stored module ---------------------------------------------------------------

    def check_export(self, sidecar: str, export_key: Any, operands) -> str:
        """The stored module's key, checked against its own inputs and against
        everything the engine derives (module docstring); raises with every
        field that differs."""
        with open(sidecar) as fh:
            side = json.load(fh)
        key, stored = side["key"], side["inputs"]
        if export_key(stored) != key:
            raise W0ProgramError(
                f"{sidecar}: key {key} is not export_key of its inputs"
            )
        order = [arg for arg, _, _ in self.form]
        mine = self.serve.export_key_inputs(
            self.conf.rev, flags=libtpu_flags(), order=order
        )
        mine["call_form"] = []
        for o in operands:
            shape, dtype = self.kernel_shape(o)
            mine["call_form"].append(
                {"arg": o.name, "shape": list(shape), "dtype": dtype}
            )
        mine["static_layout"] = {n: list(v) for n, v in self.layout.items()}
        mine.update(process_fields())
        fields = [
            "rev",
            "config",
            "order",
            "avals",
            "tables",
            "jax",
            "jaxlib",
            "libtpu",
        ]
        fields += ["static_layout"] + (["parts"] if self.serve.builts else [])
        if "rank_order" in stored:
            fields.append("rank_order")
            mine.setdefault("rank_order", list(self.rank_order))
        bad = [f for f in fields if _norm(mine.get(f)) != _norm(stored.get(f))]
        detail = [_field_detail(f, mine.get(f), stored.get(f)) for f in bad]
        flags = effective_flags(stored.get("flags") or [])
        if mine["flags"] != flags:
            bad.append("flags")
            engine, module = set(mine["flags"]), set(flags)
            detail.append(
                f"flags only the engine runs: {sorted(engine - module)}, only "
                f"the module's: {sorted(module - engine)}"
            )
        form = [
            {"arg": c["arg"], "shape": list(c["shape"]), "dtype": str(c["dtype"])}
            for c in stored.get("call_form") or []
        ]
        if _norm(form) != _norm(mine["call_form"]):
            bad.append("call_form")
            detail.append(_field_detail("call_form", mine["call_form"], form))
        self.settings_report = []
        if self._settings is not None and "process" in stored:
            # Compare's own reading of the process (step_serve.process_settings)
            # against the store's: a "run" setting that differs refuses.
            read, compare = self._settings
            engine = read(
                " ".join(libtpu_flags()),
                list(self.rank_order),
                torch_tpu=torch_tpu_version(),
            )
            self.settings_report = compare(stored["process"], engine)
            run = [d for d in self.settings_report if d["effect"] == "run"]
            if run:
                bad.append("process")
                detail.append(
                    "process settings: "
                    + "; ".join(
                        f"{d['setting']} the process's {d['engine']!r}, the module's "
                        f"{d['stored']!r}"
                        for d in run
                    )
                )
        for f in process_fields():
            if f not in stored:
                bad.append(f)
                detail.append(
                    f"{f}: absent from the module's key, the process's {mine[f]!r}"
                )
            elif _norm(stored[f]) != _norm(mine[f]):
                bad.append(f)
                detail.append(
                    f"{f}: the process's {mine[f]!r}, the module's {stored[f]!r}"
                )
        logger.info(
            "q38 W0 stored module %s: the process runs libtpu flags %s; fori patch %s; "
            "CMP_TARGET_HARDWARE %s; process settings apart from the store's %s; %s",
            key,
            " ".join(mine["flags"]),
            mine["fori_patch"],
            mine["cmp_target_hardware"],
            [(d["setting"], d["effect"]) for d in self.settings_report],
            f"refused, {bad} differ" if bad else "every key field equal",
        )
        if bad:
            raise W0ProgramError(
                f"the stored module {key} ({sidecar}) was not made from this program: "
                f"{bad} differ; " + "; ".join(d for d in detail if d)
            )
        module = os.path.join(os.path.dirname(sidecar), f"{key}.mlirbc")
        if not os.path.exists(module):
            raise W0ProgramError(f"the stored module {module} is missing")
        check_kernels(self, key, module, fake_plugin())
        if self.fill_export is not None:
            self.fill_export.check_kernels(side)
        self.module = module
        if "rank_order" in stored:
            self.rank_order = tuple(int(r) for r in stored["rank_order"])
        return key

    def kernel_shape(self, o: wi.OperandSlot) -> tuple[tuple[int, ...], str]:
        """The per-rank shape and dtype the program's module takes for operand
        ``o`` (Compare's form: an expert's array, a uint32 word as declared)."""
        if o.role == "expert":
            return self.kernel_shapes[o.name]
        if o.name in self.bitcasts:
            return tuple(o.shape), self.bitcasts[o.name]
        return tuple(o.shape), TORCH_NP[o.dtype]

    # The spec ---------------------------------------------------------------------

    def _declared(self, name: str) -> tuple[tuple[int, ...], torch.dtype]:
        """Operand ``name``'s per-rank shape and engine dtype: the step's
        input, else (an operand only a SparseCore call reads, which the
        kernels' inputs do not list) the stored module's call form."""
        if name in self.inputs:
            shape, dtype = self.inputs[name]
        elif self.side is not None:
            calls = self.side["inputs"]["call_form"]
            (c,) = (c for c in calls if c["arg"] == name)
            shape, dtype = tuple(int(d) for d in c["shape"]), str(c["dtype"])
        else:
            raise W0ProgramError(
                f"operand {name!r} is neither an input of the step nor in a stored "
                "call form"
            )
        if dtype in BITCAST_AS:
            self.bitcasts[name] = dtype
        return shape, torch_dtype(dtype)

    def _detail(self, name: str) -> Any:
        """The sidecar's role detail of operand ``name`` (``roles``: name ->
        [role, detail]), None where it states none."""
        got = ((self.side or {}).get("roles") or {}).get(name)
        return got[1] if got and len(got) > 1 else None

    def _slot(self, b: wi.Binding, arg: str, role: str, names: list) -> wi.OperandSlot:
        if role == "rows":
            # By the role's detail: the streams after layer 1's PLE, or (a
            # program from the token ids) the ids and the n-gram row ids.
            detail = self._detail(names[0]) or {
                "emb_tokens": "tokens",
                "ple_ids": "ple_ids",
            }.get(names[0], "streams")
            if detail not in wi.ROW_ROLES:
                raise W0ProgramError(
                    f"call argument {arg!r}: rows {names[0]!r} of detail {detail!r} "
                    "have no engine binding"
                )
            return wi.OperandSlot(arg, str(detail), *self._declared(names[0]))
        if role in wi.IN_PLACE_ROLES:
            # An engine tensor read in place, named by the role's detail.
            what = self._detail(names[0]) or self._detail(arg) or ""
            return wi.OperandSlot(arg, role, *self._declared(arg), "", str(what))
        if role == "bind" and arg not in self.fill_inputs:
            what = self._detail(arg) or arg
            if what not in wi.ENGINE_BIND:
                raise W0ProgramError(
                    f"call argument {arg!r} of role 'bind' has no engine binding: "
                    f"{what!r} is neither an input of the device fill nor an engine "
                    f"tensor of {wi.ENGINE_BIND}"
                )
            self.fill_rules[arg] = f"engine {what}"
            return wi.OperandSlot(arg, "bind", *self._declared(arg), "", str(what))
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
            return wi.OperandSlot(arg, "static", (self._pack_words,), torch.int32)
        if role == "table":
            # A step table is int32 words, or as the stored call form takes it
            # (qsa_f32 is float32 there).
            dtype = torch.int32
            if self.side is not None:
                calls = self.side["inputs"]["call_form"]
                (c,) = (c for c in calls if c["arg"] == arg)
                dtype = torch_dtype(str(c["dtype"]))
            fill = self.fill_of(arg)
            # A device table of another name under an engine rule is that
            # rule's table (``RULE_TABLES``).
            source = RULE_TABLES.get(self.fill_rules.get(arg), arg)
            return wi.OperandSlot(
                arg,
                "table",
                (self.step_table_len(arg),),
                dtype,
                fill,
                source if fill == wi.FILL_DEVICE and source != arg else "",
            )
        if role in ("step", "bind") and arg in self.fill_inputs:
            # An input of the device fill: a step operand the step model lays
            # from the forward context, a bind operand laid once at bind.
            took, what = self.fill_inputs[arg]
            ok = wi.FORWARD_INPUTS if role == "step" else wi.BIND_INPUTS
            if took != role or what not in ok:
                raise W0ProgramError(
                    f"call argument {arg!r} of role {role!r}: the fill spec's input "
                    f"{what!r} of role {took!r} has no engine binding"
                )
            self.fill_rules[arg] = f"device_fill {what}"
            fill = wi.FILL_FORWARD if role == "step" else ""
            return wi.OperandSlot(arg, role, *self._declared(arg), fill, what)
        if role == "step":
            return wi.OperandSlot(arg, "step", *self._declared(arg), self.fill_of(arg))
        if role in ("weight", "scratch", "plant", "zero"):
            return wi.OperandSlot(arg, role, *self._declared(arg))
        if role == "expert":
            shape, dtype = self.inputs[arg]
            # StepServe from 219804042 takes a routed expert's w13 as the engine
            # holds it and views it at the kernel's split inside jax_fn. A
            # stored module's call form records that shape (engine_shape on a
            # declared step builds the host tables).
            if self.side is not None:
                calls = self.side["inputs"]["call_form"]
                (c,) = (c for c in calls if c["arg"] == arg)
                shape = tuple(int(d) for d in c["shape"])
            elif hasattr(self.serve, "engine_shape"):
                shape = tuple(int(d) for d in self.serve.engine_shape(arg))
            self.kernel_shapes[arg] = (shape, dtype)
            detail = self._detail(arg)
            if detail is not None:
                self.expert_details[arg] = (int(detail[0]), str(detail[1]))
            return wi.OperandSlot(arg, "expert", (), None)
        raise W0ProgramError(
            f"call argument {arg!r} of role {role!r} has no engine binding"
            + (" (a build without owned_rows)" if role == "out" else "")
        )

    def fill_of(self, name: str) -> str:
        """Who fills per-step operand ``name``: the engine's device fill where
        Compare's fill spec names a rule it implements (``DEVICE_RULES``; the
        GDN and live-row tables where a spec names none), else the program's
        host builder. Every rule is kept in ``fill_rules``."""
        entry = (self.fill.get("tables") or {}).get(name) or (
            self.fill.get("operands") or {}
        ).get(name)
        rule = entry.get("rule") if entry else None
        self.fill_rules[name] = rule
        if rule in DEVICE_RULES or (
            rule is None
            and name in GDN_STEP_TABLES + LIVE_STEP_TABLES + PLE_STEP_TABLES
        ):
            return wi.FILL_DEVICE
        return wi.FILL_HOST

    def step_table_len(self, name: str) -> int:
        """A step table's operand length: the stored module's, else as
        Compare lays its tables, the larger of its entries at rank 0 and its
        cap, at least the table minimum (``emit.table_len``)."""
        if self.side is not None:
            calls = self.side["inputs"]["call_form"]
            (c,) = (c for c in calls if c["arg"] == name)
            return int(c["shape"][0])
        t = self.serve.db.tables(0)
        size = int(np.asarray(t[name]).size) if name in t else 0
        cap = max(int(b.table_caps.get(name) or 0) for b in self.serve.builts)
        return int(self._table_len(max(size, cap)))

    # Binding ----------------------------------------------------------------------

    def static_tables(self, device: Any, rank: int) -> dict[str, torch.Tensor]:
        """Rank ``rank``'s static pack as the static operand, at the program's
        layout and words, which the entry slices every rank by: the stored
        module's (``stored_static``), else ``pack_static`` at rank 0's
        layout."""
        if self.side is not None:
            pack, layout = self.stored_static(rank), self.layout
        else:
            pack, layout = self.serve.pack_static(self.ranks[rank])
        layout = {n: (int(v[0]), int(v[1])) for n, v in layout.items()}
        if layout != self.layout or int(np.asarray(pack).size) != self._pack_words:
            raise W0ProgramError(
                f"rank {rank}'s static tables lay out unlike the program's "
                f"({int(np.asarray(pack).size)} words at {layout}, the program "
                f"{self._pack_words} at {self.layout})"
            )
        return {
            self.static_pack: torch.from_numpy(np.asarray(pack, np.int32)).to(device)
        }

    def stored_static(self, rank: int) -> np.ndarray:
        """TP rank ``rank``'s static pack as the store wrote it beside the
        module (``<key>.static.npy``: one row a TP rank, or rank 0's alone).
        The builder's host tables are not run at load: on the VM rank 0's ran
        27 min and grew past 93 GB without finishing."""
        if self.module is None:
            raise W0ProgramError("no stored module is bound")
        path = os.path.splitext(self.module)[0] + ".static.npy"
        if not os.path.exists(path):
            raise W0ProgramError(f"the stored module's static pack {path} is missing")
        packs = np.load(path)
        if packs.ndim == 1:
            if rank != 0:
                raise W0ProgramError(
                    f"{path} holds rank 0's static pack alone, not rank {rank}'s"
                )
            return packs
        return packs[rank]

    def pack_weights(
        self, model: Any, tensors: Any, reuse: dict | None = None
    ) -> dict[str, torch.Tensor]:
        """Compare's packer over the engine's tensors (``tensors.get``) at
        this rank, each array laid as a fresh device tensor, or, where
        ``reuse`` ({name: (digest, tensor)}, another program's packed weights)
        holds the same name with the same ``array_digest``, that program's
        tensor (no upload). Each array's digest is kept in
        ``weight_digests``. Before it, each folding QSA kind's DCP members
        (Compare's ``Packer.members``) must be the engine's group in its
        order; after it, the engine's own group q rows check the gathered
        member order (``w0_weights.check_members``)."""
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
            self.win_checked = self.check_win(got, attn, tensors, folds)
        self.weight_digests = {n: array_digest(a) for n, a in got.items()}
        out = {}
        for n, a in got.items():
            held = (reuse or {}).get(n)
            out[n] = (
                held[1]
                if held is not None and held[0] == self.weight_digests[n]
                else to_torch(a, device)
            )
        return out

    def check_win(self, got: dict, attn: dict, tensors: Any, folds: dict) -> int:
        """Each folding QSA kind's packed in-projection, layer by layer, read
        back to its raw columns (``win_reader``) and checked against the
        engine's rows at Compare's ``qsa_win_columns`` (the other members'
        gates where the fold reads them). Returns the blocks checked."""
        db = self.serve.db
        hidden = self.spec.binding.hidden
        checked = 0
        for c, world in folds.items():
            cfg = db.qcfgs[c]
            p, group = tensors.members(world)
            blocks = self.win_columns(c, p)
            read, form = self.win_reader(c, hidden)
            win = np.asarray(got[f"win:{c}"])
            for o, li in enumerate(self.serve.layers_by_kind[c]):
                rows = ww.win_sources(tensors, attn[li], li, group, cfg.heads, cfg.hd)
                try:
                    checked += ww.check_raw_columns(read(win[o]), blocks, rows, li)
                except ww.W0WeightError as e:
                    raise ww.W0WeightError(f"{e} (win:{c} read {form})") from e
        return checked

    def win_reader(self, c: str, hidden: int):
        """(read, form): ``read`` takes one layer of QSA kind ``c``'s packed
        in-projection (``win:<c>`` at one ordinal, ``[blocks, tk, tn]``) to
        its raw columns ``[hidden, N]``, where Compare's ``qsa_win_columns``
        names its column blocks; ``form`` names the reading. The operand
        holds its N-blocks in the build's order: ``StepServe.win_raw`` reads
        them back where the snapshot has it; else, where DENSE ``in_defer``
        lays the in-projection in two items, block ``j`` holds the raw
        columns of ``db.in_slabs``' run ``j`` at ``tn_in_qsa`` (the blocks
        that hold the index's columns first); else the blocks are in column
        order (``w0_weights.untile``)."""
        serve, db = self.serve, self.serve.db
        if hasattr(serve, "win_raw"):
            return (lambda op: serve.win_raw(c, op)), "by StepServe.win_raw"
        if hasattr(db, "in_defer") and db.in_defer(c):
            runs, _ = db.in_slabs(c, int(db.dense["tn_in_qsa"]))
            first = [int(r[0]) for r in runs]
            return (
                lambda op: ww.raw_columns(op, hidden, runs)
            ), f"at in_slabs' column runs from {first}"
        return (lambda op: ww.untile(op, hidden)), "in column order"

    def win_columns(self, c: str, p: int) -> list:
        sw = importlib.import_module("bottomup.compose.step_weights")
        return sw.qsa_win_columns(self.serve.db.qcfgs[c], p, True)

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
        details = self.expert_details or None
        if details is not None and set(details) != set(self.kernel_shapes):
            raise W0ProgramError(
                "the sidecar states the model layer of "
                f"{len(details)} of {len(self.kernel_shapes)} expert operands"
            )
        experts = wi.collect_expert_tensors(model, self.spec.binding, details)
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

    @functools.cached_property
    def capacity_rule(self) -> tuple[str, Callable[[Sequence[int]], str]]:
        """``capacity_of`` this program, made on first use."""
        return capacity_of(self.serve, self.fill, self.qsa_kinds)

    @property
    def capacity_form(self) -> str:
        return self.capacity_rule[0]

    def capacity(self, ctx: Sequence[int]) -> str:
        """Why the program's tables cannot hold a step of the live contexts
        ``ctx`` (any order), or "" (``capacity_of``)."""
        return self.capacity_rule[1](ctx)

    def bind_arrays(
        self, rope: np.ndarray, scales: tuple[float, float]
    ) -> dict[str, np.ndarray]:
        """The device fill's bind operands from the engine's QSA constants:
        ``rope`` (the rotary rows [positions, rotary dim] float32, cos then
        sin) as Compare's ``packed_rope`` lays its first ``positions`` rows,
        two positions a row (positions the fill spec names: every one a step
        at an admitted context reads), and the KV scale pair [k, v]."""
        out = {}
        for o in self.spec.operands:
            if o.role != "bind" or o.what in wi.ENGINE_BIND:
                continue
            if o.what == "scales":
                out[o.name] = np.asarray(scales, np.float32).reshape(-1)
                continue
            rec = self.device_fill[1] if self.device_fill else {}
            positions = int(rec.get("positions") or 2 * o.shape[0])
            rot = int(o.shape[-1]) // 2
            r = np.asarray(rope, np.float32)
            if r.ndim != 2 or r.shape[1] != rot:
                raise W0ProgramError(
                    f"{o.name}: the engine's rotary rows {r.shape}, the fill reads "
                    f"rotary dim {rot}"
                )
            if r.shape[0] < positions:
                raise W0ProgramError(
                    f"{o.name}: the engine's rotary table holds {r.shape[0]} "
                    f"positions, the fill reads {positions} (a step at an admitted "
                    "context reads up to its context + 3)"
                )
            fk = importlib.import_module("bottomup.templates.qsa_fillk")
            out[o.name] = np.asarray(fk.packed_rope(r[:positions], rot), np.float32)
        return out

    def _builder(self, step: wi.HostStep) -> dict[str, Any]:
        """Compare's builder over the engine's arrays of one step
        (``StepServe.qsa_host_step``: the live contexts, the per-owner block
        tables, the KV scales and the rotary rows), by name."""
        if not self.host_ready:
            raise W0ProgramError(
                "Compare's QSA host builder takes no engine step in this snapshot "
                "(qsa.rank_operands over qsa_step.build reads the build's recorded "
                "requests)"
            )
        if len(self.qsa_kinds) != 1:
            raise W0ProgramError(
                f"QSA kinds {self.qsa_kinds}: the engine's owner tables are one kind's"
            )
        (c,) = self.qsa_kinds
        rope = None
        if step.rope is not None:
            rot = int(step.rope.shape[1])
            want = int(self.serve.db.qcfgs[c].rot)
            if rot != want:
                raise W0ProgramError(
                    f"the engine's rotary dim {rot}, the program's {want}"
                )
            rope = step.rope.reshape(step.rope.shape[0], 2, rot // 2)
        return self.serve.qsa_host_step(
            self.ranks[step.rank],
            step.num_reqs,
            np.asarray(step.ctx, np.int64),
            {c: (step.pair_tables, step.key_tables, step.ring_tables)},
            {c: tuple(step.kv_scales)},
            rope=rope,
        )

    def oracle_step(self, step: wi.HostStep) -> dict[str, np.ndarray]:
        """Each table the device fill lays (``fill_export.laid``) as the host
        builder makes it for one step at the contexts ``step`` holds (the true
        ones on a shadow step), at the fill's dtype: the fill's oracle, and
        the tables the shadow step's write sets are read from."""
        got = self._builder(step)
        out, bad = {}, []
        for o in self.fill_export.laid:
            if o.name not in got:
                bad.append(f"{o.name}: not built")
                continue
            np_dtype = np.float32 if o.dtype == torch.float32 else np.int32
            out[o.name] = np.asarray(got[o.name]).astype(np_dtype, copy=False)
        if bad:
            raise W0ProgramError("Compare's host builder: " + "; ".join(bad))
        return out

    def host_step(self, step: wi.HostStep) -> dict[str, np.ndarray]:
        """The host-filled operands of one step from Compare's builder
        (``_builder``), each laid at its operand's shape: a table flattened and
        padded with zeros to its length, a step operand as it is."""
        got = self._builder(step)
        out, bad = {}, []
        for o in self.spec.filled(wi.FILL_HOST):
            if o.name not in got:
                bad.append(f"{o.name}: not built")
                continue
            np_dtype = np.float32 if o.dtype == torch.float32 else np.int32
            a = np.asarray(got[o.name])
            if o.role == "table":
                flat = a.reshape(-1).astype(np_dtype)
                n = int(np.prod(o.shape))
                if flat.size > n:
                    bad.append(f"{o.name}: {flat.size} entries > its operand's {n}")
                    continue
                out[o.name] = np.pad(flat, (0, n - flat.size)).reshape(o.shape)
            elif tuple(a.shape) != tuple(o.shape):
                bad.append(f"{o.name}: {tuple(a.shape)}, the operand {tuple(o.shape)}")
            else:
                out[o.name] = a.astype(np_dtype)
        if bad:
            raise W0ProgramError("Compare's host builder: " + "; ".join(bad))
        return out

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
        if call is None:
            module, side = self.module, self.side
            if module is None or side is None:
                raise W0ProgramError("no stored module is bound")
            call = stored_call(module, side, axis, ranks)

        def fn(*args):
            args = list(args)
            for i, shape in reshape.items():
                args[i] = args[i].reshape((ranks * shape[0], *shape[1:]))
            for i, dtype in bitcast.items():
                args[i] = lax.bitcast_convert_type(args[i], jnp.dtype(dtype))
            return tuple(call(*args))

        return fn


# MLIR element types of the stored module's signature, as numpy names.
MLIR_DTYPES = {
    "i1": "bool",
    "i8": "int8",
    "ui8": "uint8",
    "i16": "int16",
    "i32": "int32",
    "ui32": "uint32",
    "bf16": "bfloat16",
    "f16": "float16",
    "f32": "float32",
    "f8E4M3FN": "float8_e4m3fn",
}


def capacity_of(
    serve: Any, fill: dict, kinds: Sequence[str]
) -> tuple[str, Callable[[Sequence[int]], str]]:
    """The program's capacity check of a step's live contexts, with what it
    is (Flash Ruling 211 L975, Flash Ruling 213 L986): Compare's
    ``qsa_fill.capacity`` over each QSA kind's constants in the fill spec
    where the snapshot has the function and the spec the constants (stores
    from serving-roofline c8c600d0e); else the rule the snapshot's builder
    raises on in ``qsa_fill.index``, a request's groups over the kind's gcap
    (``gcap_check``)."""
    if not kinds:
        return "none (no QSA kind)", lambda ctx: ""
    qf = importlib.import_module("bottomup.compose.qsa_fill")
    consts = {c: ((fill.get("qsa") or {}).get(c) or {}).get("capacity") for c in kinds}
    if hasattr(qf, "capacity") and all(consts.values()):

        def check(ctx: Sequence[int]) -> str:
            for c in kinds:
                why = qf.capacity(consts[c], ctx)
                if why:
                    return why
            return ""

        return "Compare's qsa_fill.capacity over the fill spec's constants", check
    rules = {
        c: (
            int(serve.db.qcfgs[c].T),
            int(serve.db.qcfgs[c].ratio),
            int(serve.db.qcfgs[c].gcap),
        )
        for c in kinds
    }
    return (
        "the engine's gcap rule ("
        + "; ".join(
            f"{c}: (ctx + {t}) // {r} + 1 groups a request, at most {g}"
            for c, (t, r, g) in rules.items()
        )
        + "): the snapshot's qsa_fill has no capacity or its fill spec no "
        "constants",
        gcap_check(rules),
    )


def gcap_check(rules: dict) -> Callable[[Sequence[int]], str]:
    """The rule Compare's builder raises on in ``qsa_fill.index``: a request
    of context ``ctx`` covers (ctx + T) // ratio + 1 groups, at most its
    kind's gcap; ``rules`` {kind: (T, ratio, gcap)}. Contexts within T of the
    model's length limit need one group past gcap 65,536 at T 4, ratio 4."""

    def check(ctx: Sequence[int]) -> str:
        c = np.asarray(ctx, np.int64).reshape(-1)
        if c.size == 0:
            return ""
        for t, ratio, gcap in rules.values():
            cover = int(((c + t) // ratio + 1).max())
            if cover > gcap:
                return f"gcap: {cover} groups a request over {gcap}"
        return ""

    return check


def _tensor_types(text: str) -> list[tuple[tuple[int, ...], str]]:
    out = []
    for t in re.findall(r"tensor<([^>]*)>", text):
        *dims, elem = t.split("x")
        out.append((tuple(int(d) for d in dims), MLIR_DTYPES.get(elem, elem)))
    return out


DERIVED_WRITE_SET = "derived_write_set"
# The sidecar's statement of how ex.meta shows rows dropped at a cap (Flash
# Ruling 147 L702): {"form": "dropped_lane"[, "lane": n]} (a lane holding
# the rows dropped, w0_check.META_DROPPED by default: Compare's form from the
# cut after d298d153), or {"form": "pre_clamp"} (lanes 0 and 1 as counts
# before the clamp, against "slots_cap" and "sorted_cap").
META_CAPS_KEY = "meta_caps"
# Its forms: one cap form, the timeout lane and the marker lane (a dict, or a
# list of them). The marker lane, {"form": "marker_lane", "lane": n, "value":
# v}: row 0 lane n holds v after every step the stored call ran to its end,
# whatever the live count (Compare's serve_order_copy writes it; Flash Ruling
# 213 L985 (ii)).
# The fill-over lane, {"form": "fill_over_lane", "lane": n, "bits": {limit:
# bit}}: row 0 lane n holds the device fill's overflow word every step, 0
# when the step's contexts fit its tables (a store with a device fill).
# The span-clamp lane, {"form": "span_clamp_lane", "lane": n, "version": 1}:
# row 0 lane n counts the requests whose landed slots passed the QSA span
# table's capacity, summed over the step's QSA layers on the rank (their
# slots past it are left out): a count, never a refusal.
META_FORMS = (
    "pre_clamp",
    "dropped_lane",
    "timeout_lane",
    "marker_lane",
    "fill_over_lane",
    "span_clamp_lane",
)
LANE_FORMS = ("timeout_lane", "marker_lane", "fill_over_lane", "span_clamp_lane")
# The span-clamp lane's form versions this build reads.
SPAN_CLAMP_VERSIONS = (1,)
# The sidecar's statement of the value ex.fin's write carries that the
# engine predicts each step (Flash Ruling 148 L711): {"form": "live_mask"[,
# "lane": n]} (lane n of row r is 1 for each live row, 0 for each pad row;
# lane 1 by default) or {"form": "live_count"[, "lane": n]} (lane n of row 0
# is the live row count).
FIN_LIVE_KEY = "fin_live"
# The sidecar's protocol-reset flags (Flash Ruling 167 L798): [{"operand":
# name, "bad": value[, "word": index][, "polled_words": [index, ...]]}],
# scratch operands that carry a value from one call to the next by design (the
# hand-off flags); a flag holding its bad value when the program is armed would
# halt a core. "polled_words" (else "word") names the words a poll reads (the
# rest of the operand may hold stale lines); with them only those words are
# refused at the bad value, without them every word is. The
# engine zeroes them at bind and refuses to arm while one holds its bad value;
# it neither checks them a call nor saves them on a shadow step.
RESET_FLAGS_KEY = "reset_flags"
FIN_LIVE_FORMS = ("live_mask", "live_count")
# The sidecar's entry lanes ("fin_entry" at its top level beside fin_live, or
# under counter_caps): {"form": "entry_rows", "lane": n[, "output":
# "ex.ent"]}: lane n of row r of ex.fin (or of the returned output it names)
# is 1 where row r's layer-1 entry streams hold a non-finite value, 0
# elsewhere (pad rows 0; a program from the token ids, the summary's entry
# judgement).
COUNTER_CAPS_KEY = "counter_caps"
# The sidecar's bench layout: [{"mesh_index", "rank", "device_id", "coords",
# "core"}] as the store's process placed its ranks (Flash Ruling 144 L687).
LAYOUT_KEY = "layout"
# The sidecar's kernel list (Flash Ruling 170 L813): [{"name", "sha256",
# "bytes", "async_starts"}], each tpu_custom_call of the stored module in
# program order, its config's hash and size, and the async starts its
# deviceless compile holds for it (Compare's kernels.stored_list).
KERNELS_KEY = "kernels"
_KERNEL_NAME = re.compile(r"[^\w.-]")


def module_kernels(blob: bytes) -> list[dict]:
    """[{"name", "sha256", "bytes"}] of each tpu_custom_call op of a stored
    module (its serialized bytes) in program order, read as Compare's store
    lists them."""
    import hashlib

    from jax._src.interpreters import mlir as jmlir
    from jax._src.lib import _jax
    from jax._src.lib.mlir import ir

    out = []
    with jmlir.make_ir_context():
        got = _jax.mlir.deserialize_portable_artifact(blob)
        m = got if isinstance(got, ir.Module) else ir.Module.parse(got)

        def walk(x):
            if x.name == "stablehlo.custom_call" and (
                ir.StringAttr(x.attributes["call_target_name"]).value
                == "tpu_custom_call"
            ):
                a = x.attributes
                cfg = (
                    ir.StringAttr(a["backend_config"]).value_bytes
                    if "backend_config" in a
                    else b""
                )
                name = (
                    _KERNEL_NAME.sub("_", ir.StringAttr(a["kernel_name"]).value)
                    if "kernel_name" in a
                    else "tpu_custom_call"
                )
                out.append(
                    {
                        "name": name,
                        "sha256": hashlib.sha256(cfg).hexdigest(),
                        "bytes": len(cfg),
                    }
                )
            for r in x.regions:
                for b in r.blocks:
                    for y in b.operations:
                        walk(y.operation)

        walk(m.operation)
    return out


# The sidecar's writer of each output lane it declares (Flash L813's class on
# the engine side): [{"output", "lane", "kernel", "sha256"}], the kernel (its
# name and its config's sha256, as the kernel list carries them) whose code
# writes that lane, from the build that made the bytes. Declared lanes: the
# cap form's dropped lane and the timeout lane (ex.meta), and the fin_live
# lane (ex.fin).
LANE_WRITERS_KEY = "lane_writers"


def declared_lanes(program) -> list[tuple[str, int, str]]:
    """(output, lane, what) of each output lane the sidecar's forms declare."""
    out = []
    cap = getattr(program, "cap_refusal", None)
    if cap is not None and cap.dropped_lane is not None:
        out.append(("ex.meta", int(cap.dropped_lane), "the cap form's dropped lane"))
    if getattr(program, "timeout_lane", None) is not None:
        out.append(("ex.meta", int(program.timeout_lane), "the timeout lane"))
    if getattr(program, "marker", None) is not None:
        out.append(("ex.meta", int(program.marker[0]), "the marker lane"))
    if getattr(program, "fill_over", None) is not None:
        out.append(("ex.meta", int(program.fill_over[0]), "the fill-over lane"))
    if getattr(program, "span_clamp", None) is not None:
        out.append(("ex.meta", int(program.span_clamp), "the span-clamp lane"))
    fin = getattr(program, "fin_live", None)
    if fin is not None:
        out.append(("ex.fin", int(fin.lane), f"the fin_live {fin.form} lane"))
    return out


def lanes_unwritten(program, found: list) -> list[str]:
    """Each declared output lane with no writer among the module's kernels: no
    writer record in the sidecar, or one naming a kernel (name and config
    hash) the bytes do not hold."""
    have = {(str(k["name"]), str(k["sha256"])) for k in found}
    writers = (program.side or {}).get(LANE_WRITERS_KEY) or []
    bad = []
    for output, lane, what in declared_lanes(program):
        recs = [
            w
            for w in writers
            if str(w.get("output")) == output and int(w.get("lane", -1)) == lane
        ]
        if not recs:
            bad.append(f"{what} ({output} lane {lane}): no writer named")
            continue
        missing = [
            f"{w.get('kernel')} {str(w.get('sha256'))[:12]}"
            for w in recs
            if (str(w.get("kernel")), str(w.get("sha256"))) not in have
        ]
        if missing:
            bad.append(
                f"{what} ({output} lane {lane}): its writer {missing} is not among the "
                "module's kernels"
            )
    return bad


def kernels_differ(listed: list, found: list) -> list[str]:
    """Each kernel (name and config hash) the module holds fewer or more call
    sites of than the sidecar lists, as "name sha256[:12]: n in the module,
    m listed"; empty when the two agree call for call."""
    import collections

    def count(ks):
        return collections.Counter((str(k["name"]), str(k["sha256"])) for k in ks)

    have, want = count(found), count(listed)
    return [
        f"{n} {h[:12]}: {have[(n, h)]} in the module, {want[(n, h)]} listed"
        for n, h in sorted(set(have) | set(want))
        if have[(n, h)] != want[(n, h)]
    ]


def check_kernels(program, key: str, module: str, fake: bool) -> None:
    """Refuses a stored module whose custom calls differ from its sidecar's
    kernel list, each kernel short or extra named (Flash Ruling 170 L813: a
    module short of a kernel is never armed); a sidecar with no list is
    refused on real chips and logged under the fake plugin (gate B's
    compile)."""
    listed = (program.side or {}).get(KERNELS_KEY)
    if listed is None:
        if not fake:
            raise W0ProgramError(
                f"the stored module {key}'s sidecar names no {KERNELS_KEY} list: its "
                "kernels cannot be checked, not armed on real chips (Flash Ruling 170 "
                "L813)"
            )
        logger.warning(
            "q38 W0 stored module %s: its sidecar names no %s list; the fake "
            "plugin's compile goes on unchecked",
            key,
            KERNELS_KEY,
        )
        return
    with open(module, "rb") as fh:
        found = module_kernels(fh.read())
    bad = kernels_differ(listed, found)
    if bad:
        raise W0ProgramError(
            f"the stored module {key}'s kernels differ from its sidecar's list "
            f"(Flash Ruling 170 L813): " + "; ".join(bad)
        )
    unwritten = lanes_unwritten(program, found)
    if unwritten and not fake:
        raise W0ProgramError(
            f"the stored module {key} declares output lanes no kernel of its bytes "
            "is named to write (a declared lane nothing writes reads 0, a silent "
            "pass): " + "; ".join(unwritten)
        )
    if unwritten:
        logger.warning(
            "q38 W0 stored module %s: declared lanes without a writer in its "
            "kernels (%s); the fake plugin's compile goes on",
            key,
            "; ".join(unwritten),
        )
    logger.info(
        "q38 W0 stored module %s: %d kernels, call for call its sidecar's list (%s)",
        key,
        len(found),
        ", ".join(
            f"{k['name']} async starts {k.get('async_starts', 0)}" for k in listed
        ),
    )


def _meta_forms(spec) -> list[dict]:
    """The sidecar's ``META_CAPS_KEY`` as a list of forms (one dict or a list)."""
    if not spec:
        return []
    forms = [spec] if isinstance(spec, dict) else list(spec)
    for f in forms:
        if f.get("form") not in META_FORMS:
            raise W0ProgramError(
                f"the sidecar's {META_CAPS_KEY} form {f.get('form')!r} is not known"
            )
    return forms


def timeout_lane_of(spec) -> int | None:
    """The ex.meta lane that counts hand-off polls ending at their trip limit
    (Flash Ruling 170 L814; {"form": "timeout_lane", "lane": n} among the
    sidecar's ``META_CAPS_KEY`` forms), None without one."""
    lanes = [int(f["lane"]) for f in _meta_forms(spec) if f["form"] == "timeout_lane"]
    if len(lanes) > 1:
        raise W0ProgramError(
            f"the sidecar's {META_CAPS_KEY} names {len(lanes)} timeout lanes"
        )
    return lanes[0] if lanes else None


def marker_of(spec) -> tuple[int, int] | None:
    """(lane, value) of the ex.meta liveness marker ({"form": "marker_lane",
    "lane": n, "value": v} among the sidecar's ``META_CAPS_KEY`` forms),
    None without one."""
    got = [
        (int(f["lane"]), int(f["value"]))
        for f in _meta_forms(spec)
        if f["form"] == "marker_lane"
    ]
    if len(got) > 1:
        raise W0ProgramError(
            f"the sidecar's {META_CAPS_KEY} names {len(got)} marker lanes"
        )
    return got[0] if got else None


def span_clamp_of(spec) -> int | None:
    """The ex.meta lane counting the step's clamped QSA spans ({"form":
    "span_clamp_lane", "lane": n, "version": v} among the sidecar's
    ``META_CAPS_KEY`` forms), None without one; a version outside
    ``SPAN_CLAMP_VERSIONS`` refuses."""
    got = [f for f in _meta_forms(spec) if f["form"] == "span_clamp_lane"]
    if len(got) > 1:
        raise W0ProgramError(
            f"the sidecar's {META_CAPS_KEY} names {len(got)} span-clamp lanes"
        )
    if not got:
        return None
    version = got[0].get("version", 1)
    if version not in SPAN_CLAMP_VERSIONS:
        raise W0ProgramError(
            f"the sidecar's span_clamp_lane version {version!r} is not one this "
            f"build reads {SPAN_CLAMP_VERSIONS}"
        )
    return int(got[0]["lane"])


def fill_over_of(spec) -> tuple[int, dict[str, int]] | None:
    """(lane, {limit: bit}) of the ex.meta fill-over word ({"form":
    "fill_over_lane", "lane": n, "bits": {...}} among the sidecar's
    ``META_CAPS_KEY`` forms), None without one."""
    got = [
        (int(f["lane"]), {str(k): int(v) for k, v in (f.get("bits") or {}).items()})
        for f in _meta_forms(spec)
        if f["form"] == "fill_over_lane"
    ]
    if len(got) > 1:
        raise W0ProgramError(
            f"the sidecar's {META_CAPS_KEY} names {len(got)} fill-over lanes"
        )
    return got[0] if got else None


def device_fill_of(fill: dict, kinds: Sequence[str]) -> tuple[str, dict] | None:
    """(QSA kind, its ``device_fill`` record) where the fill spec lays the
    kind's tables on the device, None where it lays none; more than one kind
    refuses (the engine's owner tables are one kind's)."""
    got = [
        (c, ((fill.get("qsa") or {}).get(c) or {}).get("device_fill")) for c in kinds
    ]
    got = [(c, d) for c, d in got if d]
    if len(got) > 1:
        raise W0ProgramError(
            f"QSA kinds {[c for c, _ in got]} fill on the device: the engine's "
            "owner tables are one kind's"
        )
    return got[0] if got else None


@dataclasses.dataclass(frozen=True)
class FillExport:
    """A stored program's device fill exported alone (``<key>.fill.mlirbc``
    beside the module, its sidecar ``<key>.fill.json``): the live rows table
    and the fill's inputs in (``inputs``, call order), each operand the fill
    lays and its overflow word out (``outputs``: per-rank shape and dtype, the
    overflow word ``over`` last)."""

    key: str
    module: str
    side: dict
    inputs: tuple[str, ...]
    outputs: tuple[wi.OperandSlot, ...]
    over: str

    @property
    def laid(self) -> tuple[wi.OperandSlot, ...]:
        return tuple(o for o in self.outputs if o.name != self.over)

    @classmethod
    def read(
        cls, sidecar: str, side: dict, record: dict, ranks: int, static_pack: str = ""
    ) -> FillExport:
        """The export the stored module's sidecar ``side`` names
        (``fill_export``), checked against it: made from this key, taking the
        live rows table, the rank's static pack (``static_pack``) where the fill
        reads its program rank from it, and ``record``'s inputs (the device
        fill's) at the module's call-form shapes in the module's rank order,
        returning every operand ``record`` lays and the overflow word, and
        holding the step's own fill kernels (Compare's verdict "SAME")."""
        fe = side.get("fill_export") or {}
        key = str(fe.get("key") or "")
        if not key:
            raise W0ProgramError(
                f"{sidecar}: the step fills its QSA tables on the device and its "
                "sidecar names no fill_export (the fill alone, which shadow steps "
                "compare with the host builder)"
            )
        base = os.path.dirname(sidecar)
        path, module = (os.path.join(base, f"{key}.{e}") for e in ("json", "mlirbc"))
        for f in (path, module):
            if not os.path.exists(f):
                raise W0ProgramError(f"the stored fill export {f} is missing")
        with open(path) as fh:
            fside = json.load(fh)
        bad = []
        if fside.get("fill_of") != side["key"]:
            bad.append(f"made from {fside.get('fill_of')!r}, not {side['key']!r}")
        calls = {c["arg"]: c for c in side["inputs"]["call_form"]}
        want = ["live_rows", *record["inputs"]]
        got = [c["arg"] for c in fside["inputs"]["call_form"]]
        if got not in (want, [want[0], static_pack, *want[1:]]):
            bad.append(
                f"inputs {got}, the fill's {want} (the static pack {static_pack!r} "
                "second where the fill reads its rank from it)"
            )
        for c in fside["inputs"]["call_form"]:
            m = calls.get(c["arg"])
            if m is None or (list(m["shape"]), str(m["dtype"])) != (
                list(c["shape"]),
                str(c["dtype"]),
            ):
                bad.append(
                    f"{c['arg']}: {c['shape']} {c['dtype']}, the module's "
                    + ("none" if m is None else f"{m['shape']} {m['dtype']}")
                )
        if list(fside.get("rank_order") or []) != list(
            side["inputs"].get("rank_order") or []
        ):
            bad.append(
                f"rank order {fside.get('rank_order')}, the module's "
                f"{side['inputs'].get('rank_order')}"
            )
        over = str((record.get("over") or {}).get("word") or "")
        lays = [str(v) for v in (record.get("lays") or {}).values()]
        outs = [str(n) for n in fside.get("outputs") or ()]
        if not over or outs != [*lays, over]:
            bad.append(f"outputs {outs}, the fill lays {lays} and {over!r}")
        if fe.get("kernel_verdict") != "SAME":
            bad.append(
                f"its kernels are not the step's (verdict {fe.get('kernel_verdict')!r})"
            )
        slots = []
        for n, (shape, dtype) in zip(outs, fside.get("out_avals") or ()):
            shape = tuple(int(d) for d in shape)
            if not shape or shape[0] % ranks:
                bad.append(f"output {n} {shape}: not {ranks} ranks' blocks")
                continue
            slots.append(
                wi.OperandSlot(
                    n, "table", (shape[0] // ranks, *shape[1:]), torch_dtype(dtype)
                )
            )
        if len(slots) != len(outs):
            bad.append(
                f"{len(fside.get('out_avals') or ())} out_avals, {len(outs)} outputs"
            )
        if bad:
            raise W0ProgramError(
                f"the stored fill export {path} is not this module's fill: "
                + "; ".join(bad)
            )
        return cls(key, module, fside, tuple(got), tuple(slots), over)

    def check_kernels(self, side: dict) -> None:
        """Its bytes' custom calls against its sidecar's list, and each of them
        among the step's (the module's sidecar list); raises with each that
        differs."""
        with open(self.module, "rb") as fh:
            found = module_kernels(fh.read())
        bad = kernels_differ(self.side.get(KERNELS_KEY) or [], found)
        step = {(str(k["name"]), str(k["sha256"])) for k in side.get(KERNELS_KEY) or ()}
        bad += [
            f"{k['name']} {str(k['sha256'])[:12]}: not a kernel of the step"
            for k in found
            if (str(k["name"]), str(k["sha256"])) not in step
        ]
        if bad:
            raise W0ProgramError(
                f"the stored fill export {self.key}'s kernels: " + "; ".join(bad)
            )

    def jax_fn(self, axis: str, ranks: int):
        call = stored_call(self.module, self.side, axis, ranks)

        def fn(*args):
            return tuple(call(*args))

        return fn


def gdn_ring_of(gdn: dict, fill: wi.GdnFill | None, writes, form) -> wi.GdnRing | None:
    """The spare-rows ring of a step whose GDN config holds ``m`` > 1 under
    ``ring_at`` "spare" (None at m 1, or for another ring form, which the
    engine refuses at arm): its tile from the fill spec's ``gdn`` record, its
    open fold slots, and its page rows from the GDN write class's "ring"
    region. Raises where the call form lacks one of its tables or still takes
    ``gdn_unf``, or the write class names no ring region."""
    m = int(gdn.get("m", 1))
    if m <= 1 or gdn.get("ring_at") != "spare":
        return None
    args = {arg for arg, _, _ in form}
    bad = [f"no {n}" for n in GDN_RING_TABLES if n not in args]
    if "gdn_unf" in args:
        bad.append("gdn_unf, which the spare form does not take")
    if fill is None:
        bad.append("no gdn record in the fill spec")
    (cls,) = [w for w in writes if w["class"] == "gdn"] or [None]
    region = None
    if cls is not None:
        region = next((r for r in cls.get("regions") or () if r[0] == "ring"), None)
    if region is None:
        bad.append("no ring region in the GDN write class")
    if bad:
        raise W0ProgramError(
            f"the step's GDN ring (m {m}, spare rows) is not the form the engine "
            "fills: " + "; ".join(bad)
        )
    return wi.GdnRing(
        m=m,
        rpt=int(fill.rpt),
        open=int(gdn.get("fold_open", 0)),
        region=(int(region[1]), int(region[2])),
        c_fold=m - 1,
    )


class FoldExport:
    """F, the spare-rows ring's fold-only program (2b P7), stored alone (its
    sidecar ``<key>.json``, ``<key>.mlirbc`` and its own static packs
    ``<key>.static.npy`` beside it): for each request whose ``gdn_fold`` is
    set it folds ring rows [0, d) into the state rows of each GDN layer's
    page, written in place through its pool operand as the step writes it; it
    writes no other row and no word. Its inputs are the engine's pool, its own
    static pack and the GDN step tables (``FOLD_INPUTS``), each table as the
    ring step's call form takes it; it returns at least one small output."""

    def __init__(
        self, key, module, side, inputs, outputs, static=None, pairing="fold_of"
    ) -> None:
        self.key = key
        self.module = module
        self.side = side
        self.inputs = inputs
        self.outputs = outputs
        # (its static pack's argument, words a rank) where it takes one.
        self.static = static
        # How F was paired with the ring key: "fold_of" (made for it) or
        # "ring_form <digest>" (``ring_form_digest``).
        self.pairing = pairing

    def static_pack(self, rank: int) -> np.ndarray:
        """TP rank ``rank``'s static pack as F's store wrote it
        (``<key>.static.npy``: one row a TP rank, or rank 0's alone)."""
        path = os.path.splitext(self.module)[0] + ".static.npy"
        packs = np.load(path)
        pack = packs if packs.ndim == 1 else packs[rank]
        if packs.ndim == 1 and rank != 0:
            raise W0ProgramError(
                f"{path} holds rank 0's static pack alone, not rank {rank}'s"
            )
        if self.static is None or int(pack.size) != self.static[1]:
            raise W0ProgramError(
                f"{path}: rank {rank}'s pack of {int(pack.size)} words, F's call form "
                f"takes {self.static}"
            )
        return np.asarray(pack, np.int32)

    @classmethod
    def read(
        cls,
        sidecar: str,
        side: dict,
        ranks: int,
        static_pack: str,
        ring_record: str | None = None,
    ) -> FoldExport:
        """F's sidecar checked against the ring step's ``side``: made for this
        key or for the same ring form (``ring_form_digest``), taking only the
        pool and ``FOLD_INPUTS`` (and the static pack) at the step's call-form
        shapes in the step's rank order, with its module beside it and at
        least one output."""
        module = os.path.splitext(sidecar)[0] + ".mlirbc"
        for f in (sidecar, module):
            if not os.path.exists(f):
                raise W0ProgramError(f"F's stored file {f} is missing")
        with open(sidecar) as fh:
            fside = json.load(fh)
        calls = {c["arg"]: c for c in side["inputs"]["call_form"]}
        pools = {
            c["arg"] for c in side["inputs"]["call_form"] if c.get("role") == "pool"
        }
        bad = []
        pairing = "fold_of"
        if fside.get("fold_of") != side["key"]:
            mine = ring_form_digest(fside.get("ring_form"))
            theirs, where = ring_key_digest(side, ring_record)
            if mine is not None and mine == theirs:
                pairing = f"ring_form {mine[1]} v{mine[0]} ({where})"
            else:
                bad.append(
                    f"made for {fside.get('fold_of')!r}, not {side['key']!r}, and its "
                    f"ring form {mine} is not the ring key's {theirs} ({where})"
                )
        got = [c["arg"] for c in fside["inputs"]["call_form"]]
        static = None
        for c in fside["inputs"]["call_form"]:
            arg = c["arg"]
            if arg not in (*FOLD_INPUTS, static_pack) and arg not in pools:
                bad.append(f"input {arg!r} is not the pool or a GDN step table")
                continue
            if arg == static_pack:
                # F's own pack: its layout and words, not the step's.
                static = (arg, int(c["shape"][0]))
                npy = os.path.splitext(module)[0] + ".static.npy"
                if not os.path.exists(npy):
                    bad.append(f"its static pack {npy} is missing")
                continue
            m = calls.get(arg)
            if m is None or (list(m["shape"]), str(m["dtype"])) != (
                list(c["shape"]),
                str(c["dtype"]),
            ):
                bad.append(
                    f"{arg}: {c['shape']} {c['dtype']}, the step's "
                    + ("none" if m is None else f"{m['shape']} {m['dtype']}")
                )
        if not any(a in pools for a in got):
            bad.append("no pool input")
        order = fside["inputs"].get("rank_order") or fside.get("rank_order") or []
        if list(order) != list(side["inputs"].get("rank_order") or []):
            bad.append(
                f"rank order {order}, the step's {side['inputs'].get('rank_order')}"
            )
        outs = [str(n) for n in fside.get("outputs") or ()]
        avals = list(fside.get("out_avals") or ())
        if any(n.endswith("@") or n in pools for n in outs):
            bad.append(
                f"outputs {outs}: the pool returned (aliased); the engine takes F's "
                "pool written in place through its input, as the step writes it"
            )
        slots = []
        if not outs or len(avals) != len(outs):
            bad.append(
                f"outputs {outs} with {len(avals)} out_avals: needs one at least"
            )
        for n, (shape, dtype) in zip(outs, avals):
            shape = tuple(int(d) for d in shape)
            if not shape or shape[0] % ranks:
                bad.append(f"output {n} {shape}: not {ranks} ranks' blocks")
                continue
            slots.append(
                wi.OutputSlot(n, (shape[0] // ranks, *shape[1:]), torch_dtype(dtype))
            )
        if bad:
            raise W0ProgramError(
                f"F's sidecar {sidecar} is not the ring step's fold program: "
                + "; ".join(bad)
            )
        key = str(fside.get("key") or os.path.basename(os.path.splitext(sidecar)[0]))
        return cls(key, module, fside, tuple(got), tuple(slots), static, pairing)

    def jax_fn(self, axis: str, ranks: int):
        call = stored_call(self.module, self.side, axis, ranks)

        def fn(*args):
            return tuple(call(*args))

        return fn


def ring_form_digest(form) -> tuple[int, str] | None:
    """(version, digest) of a ``ring_form`` record ({"digest", "version",
    "form"}: the GDN page geometry, dims, slots and ring core, the GDN pool
    tensor and the shared GDN tables, digested by Compare's
    ``stored_part.ring_form``), None without one."""
    if not form or not form.get("digest"):
        return None
    return int(form.get("version", 1)), str(form["digest"])


def ring_key_digest(side: dict, record: str | None) -> tuple[tuple | None, str]:
    """The ring key's ring-form (version, digest) and where it was read: its
    sidecar's ``ring_form``, else the record ``record`` computed from its plan
    step (``<key>.ringform.json`` beside the module, naming the key as
    ``ring_key``)."""
    got = ring_form_digest(side.get("ring_form"))
    if got is not None:
        return got, "the ring key's sidecar"
    if record and os.path.exists(record):
        with open(record) as fh:
            rec = json.load(fh)
        if rec.get("ring_key") != side.get("key"):
            return None, f"{record} names ring key {rec.get('ring_key')!r}"
        return ring_form_digest(rec), record
    return None, "no ring form for the ring key"


def fill_differences(
    got: dict[str, np.ndarray], want: dict[str, np.ndarray], names: Sequence[str]
) -> list[str]:
    """Each of ``names`` whose words differ between ``got`` (the device fill's
    tables, this rank's) and ``want`` (the host builder's): a size or dtype
    unlike the builder's, else how many words differ and the first ones by
    index, each side's value; float32 words compared as int32, bit for bit.
    Empty when every table is equal."""
    out = []
    for n in names:
        a, b = got.get(n), want.get(n)
        if a is None or b is None:
            out.append(f"{n}: {'no fill table' if a is None else 'not built'}")
            continue
        a, b = np.ascontiguousarray(a), np.ascontiguousarray(b)
        if a.size != b.size or a.dtype != b.dtype or a.dtype.itemsize != 4:
            out.append(
                f"{n}: the fill's {a.shape} {a.dtype}, the builder's {b.shape} "
                f"{b.dtype}"
            )
            continue
        wa, wb = a.reshape(-1).view(np.int32), b.reshape(-1).view(np.int32)
        at = np.nonzero(wa != wb)[0]
        if not at.size:
            continue
        shape = a.shape if a.ndim > 1 else b.shape
        first = []
        for i in at[:4]:
            idx = np.unravel_index(int(i), shape) if len(shape) > 1 else (int(i),)
            va, vb = a.reshape(-1)[i], b.reshape(-1)[i]
            first.append(f"{list(int(x) for x in idx)} fill {va} builder {vb}")
        out.append(
            f"{n}: {at.size} of {wa.size} words differ, first " + ", ".join(first)
        )
    return out


def cap_refusal_of(spec):
    """The engine's cap test from the sidecar's ``META_CAPS_KEY`` (its cap
    form among the forms it names), None without one (the lanes are then
    logged only); another form refuses."""
    from vllm_torchtpu.runner.w0_check import (
        META_DROPPED,
        SLOTS_CAP,
        SORTED_CAP,
        CapRefusal,
    )

    caps = [f for f in _meta_forms(spec) if f["form"] not in LANE_FORMS]
    if not caps:
        return None
    if len(caps) > 1:
        raise W0ProgramError(
            f"the sidecar's {META_CAPS_KEY} names {len(caps)} cap forms"
        )
    spec = caps[0]
    form = spec.get("form")
    if form == "pre_clamp":
        return CapRefusal(
            int(spec.get("slots_cap", SLOTS_CAP)),
            int(spec.get("sorted_cap", SORTED_CAP)),
        )
    if form == "dropped_lane":
        return CapRefusal(dropped_lane=int(spec.get("lane", META_DROPPED)))
    raise W0ProgramError(f"the sidecar's {META_CAPS_KEY} form {form!r} is not known")


def fake_plugin() -> bool:
    """Whether this process runs on the fake TPU PJRT plugin (servecpu2's
    libfakepjrt.so: resource gate B's CPU compile), never real chips."""
    return os.environ.get("TPU_LIBRARY_PATH", "").endswith("libfakepjrt.so")


def check_real_chip_arm(program, fake: bool) -> None:
    """Refuses to arm a stored module on real chips without its timeout lane
    (Flash Ruling 173 L824: a hand-off poll that reaches its trip limit
    otherwise proceeds silently); the fake plugin's compile is exempt."""
    if fake or getattr(program, "side", None) is None:
        return
    if program.timeout_lane is None:
        raise W0ProgramError(
            f"the stored module's sidecar names no timeout lane ({META_CAPS_KEY} "
            '{"form": "timeout_lane", "lane": n}): not armed on real chips (Flash '
            "Ruling 173 L824)"
        )


def check_live_tables(program, fake: bool) -> None:
    """Refuses to bind a program whose static pack carries a live-row table
    (Flash Ruling 192 L894): the pack is uploaded once at bind, so every step
    would read the live count the program was built at, and at fewer live
    requests the pad rows stay unzeroed and ex.fin's live mask marks them
    live. Under the fake plugin (gate B's compile) that is logged, not
    refused. A live-row step table must be the engine's device fill under its
    rule (``LIVE_RULES``), at rows a request equal to what the fill writes:
    the engine's window for ``live_rows``, 1 for ``live_rows_d``."""
    spec = program.spec
    # A stored or built program's layout is {table: (offset, words)}; the test
    # double's is a tuple of packed entries.
    layout = getattr(program, "layout", None) or ()
    names = {e if isinstance(e, str) else e.name for e in layout}
    step = [
        o
        for o in spec.operands
        if o.role == "table" and (o.what or o.name) in LIVE_STEP_TABLES
    ]
    fill = getattr(program, "fill", None) or {}
    bad = []
    for o in step:
        source = o.what or o.name
        entry = (fill.get("tables") or {}).get(o.name) or {}
        rule = entry.get("rule")
        want = spec.binding.window if source == "live_rows" else 1
        q = entry.get("q", fill.get("q") if source == "live_rows" else 1)
        if o.fill != wi.FILL_DEVICE or rule not in (None, LIVE_RULES[source]):
            bad.append(
                f"{o.name}: fill {o.fill!r} under rule {rule!r}, not the engine's "
                f"device fill (rule {LIVE_RULES[source]!r})"
            )
        elif q is not None and int(q) != want:
            bad.append(
                f"{o.name}: {q} rows a request in the fill spec, the fill's {want}"
            )
    if bad:
        raise W0ProgramError("W0 live-row step tables: " + "; ".join(bad))
    static = sorted(names & set(LIVE_STEP_TABLES))
    if not static:
        return
    where = [
        f"{n} (offset, words) {tuple(layout[n])}" if isinstance(layout, dict) else n
        for n in static
    ]
    why = (
        f"the program {spec.export_key}'s static pack carries {', '.join(where)} "
        "(uploaded once at bind), and its step tables hold "
        f"{[o.name for o in step] or 'no live-row table'}"
    )
    if not fake:
        raise W0ProgramError(
            f"{why}: not bound, a step at fewer live requests than the build's "
            "would read the build's live rows (Flash Ruling 192 L894)"
        )
    logger.warning("q38 W0 %s; the fake plugin's compile goes on", why)


def reset_flags_of(
    spec: list | None,
) -> tuple[tuple[str, int, tuple[int, ...] | None], ...]:
    """The sidecar's protocol-reset flags as (operand, bad start value, the
    words a poll reads or None for every word): an entry's "polled_words",
    else its "word" alone."""
    out = []
    for f in spec or ():
        if not isinstance(f, dict) or "operand" not in f or "bad" not in f:
            raise W0ProgramError(f"the sidecar's {RESET_FLAGS_KEY} entry {f!r}")
        words = f.get("polled_words")
        if words is None and f.get("word") is not None:
            words = [f["word"]]
        if words is not None and (
            not words or any(not isinstance(w, int) or w < 0 for w in words)
        ):
            raise W0ProgramError(f"the sidecar's {RESET_FLAGS_KEY} entry {f!r}")
        out.append(
            (str(f["operand"]), int(f["bad"]), None if words is None else tuple(words))
        )
    return tuple(out)


def fin_live_of(spec: dict | None):
    """The engine's ex.fin prediction from the sidecar's ``FIN_LIVE_KEY``,
    None without one; another form refuses."""
    from vllm_torchtpu.runner.w0_check import FinLive

    if not spec:
        return None
    form = spec.get("form")
    if form not in FIN_LIVE_FORMS:
        raise W0ProgramError(f"the sidecar's {FIN_LIVE_KEY} form {form!r} is not known")
    return FinLive(lane=int(spec.get("lane", 1)), form=form)


def fin_entry_of(side: dict | None) -> tuple[int | None, str]:
    """(the lane of the entry flags, the output holding them: ex.fin unless
    the statement names another) from the sidecar's fin_entry (top level, or
    under ``COUNTER_CAPS_KEY``); (None, "ex.fin") without one; another form
    refuses."""
    side = side or {}
    spec = side.get("fin_entry") or (side.get(COUNTER_CAPS_KEY) or {}).get("fin_entry")
    if not spec:
        return None, "ex.fin"
    if spec.get("form") != "entry_rows":
        raise W0ProgramError(
            f"the sidecar's fin_entry form {spec.get('form')!r} is not known"
        )
    return int(spec["lane"]), str(spec.get("output") or "ex.fin")


def derived_in_place(side: dict | None) -> tuple[tuple[str, str], ...] | None:
    """The operands the stored module writes in place, with their roles
    (``table:static`` / ``table:step`` for a table): the sidecar's derived
    write set (``DERIVED_WRITE_SET``: entries (operand, rows), a pair or a
    dict) and its roles; None without a sidecar or without that set."""
    if side is None or DERIVED_WRITE_SET not in side:
        return None
    roles = side.get("roles") or {}
    out = []
    for e in side[DERIVED_WRITE_SET]:
        name = str(e["operand"] if isinstance(e, dict) else e[0])
        role, detail = (roles.get(name) or ["unknown", None])[:2]
        out.append((name, f"table:{detail}" if role == "table" else str(role)))
    return tuple(out)


def kv_source_of(operands, writes, binding: wi.Binding):
    """The paired KV class's write set source where the program lays
    Compare's per-owner KV tables: a qsa_kv class, ``qsa_kvrow`` stacked one
    block a main-KV pair (at least a word a row each) and ``qsa_kvn``; None
    otherwise (a single kvrow table is one pair's, not every pair's)."""
    from vllm_torchtpu.runner.w0_tables import KvSource

    ops = {o.name: o for o in operands}
    pairs = len(binding.qsa_layers) // 2
    if not any(w["class"] == "qsa_kv" for w in writes):
        return None
    if "qsa_kvrow" not in ops or "qsa_kvn" not in ops or not pairs:
        return None
    words = int(np.prod(ops["qsa_kvrow"].shape))
    if words % pairs or words // pairs < binding.rows:
        return None
    return KvSource("qsa_kvrow", "qsa_kvn", pairs, wi.POOL_PAGE[0])


def key_source_of(operands, writes, binding: wi.Binding):
    """The compressed-key class's write set source where the program lays
    Compare's per-owner key and ring tables for both its table sets (the
    index item's own requests and the other row shards'): a qsa_keys class,
    each set's scal, req, ctab (a block an owner group) and rtab (a block a
    QSA layer), and the DCP world of the paired KV class; None otherwise."""
    from vllm_torchtpu.runner import w0_tables as wt

    ops = {o.name: o for o in operands}
    layers = len(binding.qsa_layers)
    groups = -(-layers // wt.CK_SLOTS)
    if not any(w["class"] == "qsa_keys" for w in writes):
        return None
    worlds = [int(w["dcp_world"]) for w in writes if w.get("dcp_world")]
    sets = tuple(
        wt.KeyTables(f"qsai_{p}scal", f"qsai_{p}req", f"qsai_{p}ctab", f"qsai_{p}rtab")
        for p in ("", "w")
    )

    def words(name):
        return int(np.prod(ops[name].shape)) if name in ops else 0

    for t in sets:
        if not (words(t.scal) and words(t.req)):
            return None
        if not words(t.ctab) or words(t.ctab) % groups:
            return None
        if not words(t.rtab) or words(t.rtab) % layers:
            return None
    if len(set(worlds)) != 1:
        return None
    return wt.KeySource(sets, layers, worlds[0])


def _field_detail(field: str, mine: Any, stored: Any) -> str:
    """What differs in a key field: the names one side alone has, or the
    first entries that differ, for the list fields; "" for the others."""
    if not (isinstance(mine, list) and isinstance(stored, list)):
        return ""
    if field == "call_form":
        a = {c["arg"]: (c["shape"], c["dtype"]) for c in _norm(mine)}
        b = {c["arg"]: (c["shape"], c["dtype"]) for c in _norm(stored)}
    else:
        a = {str(x): x for x in _norm(mine)}
        b = {str(x): x for x in _norm(stored)}
    only_a, only_b = sorted(set(a) - set(b)), sorted(set(b) - set(a))
    other = [f"{n}: engine {a[n]}, module {b[n]}" for n in a if n in b and a[n] != b[n]]
    if not (only_a or only_b or other):
        return f"{field}: the same entries in another order"
    return (
        f"{field}: only the engine's {only_a[:8]}, only the module's {only_b[:8]}"
        + (f", differing {other[:6]}" if other else "")
    )


def main_signature(text: str, n_args: int):
    """([(call argument index, global shape, dtype)] of the arguments the
    module's ``main`` takes, [(global shape, dtype)] of its results), from
    the printed module: an argument's index from its ``loc("args[i]")`` (a
    call of ``*args`` names each so), else its position where ``main``
    takes all ``n_args``; raises otherwise."""
    head = next(ln for ln in text.splitlines() if "func.func public @main(" in ln)
    args_text, _, results_text = head.partition(") -> ")
    found = []
    for seg in args_text.split("%arg")[1:]:
        m = re.search(r'loc\("args\[(\d+)\]"\)', seg)
        found.append((m.group(1) if m else "", *_tensor_types(seg)[0]))
    if all(i for i, _, _ in found):
        args = [(int(i), s, d) for i, s, d in found]
    elif len(found) == n_args:
        args = [(pos, s, d) for pos, (_, s, d) in enumerate(found)]
    else:
        raise W0ProgramError(
            f"the stored module's main takes {len(found)} arguments without "
            f"naming which of the call form's {n_args}"
        )
    return args, _tensor_types(results_text)


def stored_call(
    module: str, side: dict, axis: str, ranks: int, platforms=("tpu",)
) -> Any:
    """The stored module as a function of the call form (L293). The module
    (``<key>.mlirbc``, ``Exported.mlir_module_serialized``) is called through
    an Exported laid out for the call form: each argument the call form's
    (the ranks' blocks on the leading axis, sharded on ``axis``), each
    result the sidecar's ``out_avals`` sharded the same way, the arguments
    the module's ``main`` keeps. Raises where ``main``'s arguments or results
    differ from the call form's or the sidecar's."""
    import jax
    import jax.numpy as jnp
    from jax import export
    from jax.sharding import AbstractMesh, NamedSharding
    from jax.sharding import PartitionSpec as P

    sh = NamedSharding(AbstractMesh((ranks,), (axis,)), P(axis))
    ins = [
        jax.ShapeDtypeStruct(
            (ranks * int(c["shape"][0]), *(int(d) for d in c["shape"][1:])),
            jnp.dtype(c["dtype"]),
            sharding=sh,
        )
        for c in side["inputs"]["call_form"]
    ]
    outs = [(tuple(int(d) for d in s), jnp.dtype(t)) for s, t in side["out_avals"]]

    def layout(*args):
        # Every argument read (so the layout keeps them all), the results
        # zeros of the stored shapes.
        s = jnp.zeros((), jnp.float32)
        for a in args:
            s = s + jnp.sum(a.astype(jnp.float32) * 0)
        return tuple(jnp.zeros(shape, t) + s.astype(t) for shape, t in outs)

    laid = export.export(
        jax.jit(layout, in_shardings=(sh,) * len(ins), out_shardings=(sh,) * len(outs)),
        platforms=platforms,
    )(*ins)
    with open(module, "rb") as fh:
        blob = fh.read()
    exp = dataclasses.replace(
        laid,
        fun_name="w0_" + os.path.splitext(os.path.basename(module))[0],
        mlir_module_serialized=blob,
    )
    args, results = main_signature(exp.mlir_module(), len(ins))
    kept = tuple(i for i, _, _ in args)
    form = [(tuple(a.shape), str(a.dtype)) for a in ins]
    bad = [
        f"argument {i}: module {s} {d}, call form "
        + (f"{form[i][0]} {form[i][1]}" if i < len(form) else "none")
        for i, s, d in args
        if i >= len(form) or (s, d) != form[i]
    ]
    want = [(s, str(t)) for s, t in outs]
    if results != want:
        bad.append(f"results: module {results}, sidecar {want}")
    if bad or list(kept) != sorted(set(kept)):
        raise W0ProgramError(
            f"the stored module {module} does not take the call form: "
            + ("; ".join(bad[:6]) or f"arguments {kept}")
        )
    return dataclasses.replace(exp, module_kept_var_idx=kept).call


def span_class(w: dict) -> wi.SpanClass:
    """A ``StepServe.write_set`` entry as a span class: the paired KV class
    (one token row a span) as its byte planes by the writing ordinal's
    parity; any other as its named row regions (a class without row spans
    keeps ``span_rows`` None)."""
    rows = w.get("span_rows")
    operand = str(w.get("operand") or "")
    if w["class"] == "qsa_kv" and rows == 1:
        return dataclasses.replace(wi.kv_span_class(), operand=operand)
    regions = tuple(
        (str(n), int(lo), int(hi)) for n, lo, hi in (w.get("regions") or ())
    )
    return wi.SpanClass(
        str(w["class"]), None if rows is None else int(rows), regions, operand=operand
    )
