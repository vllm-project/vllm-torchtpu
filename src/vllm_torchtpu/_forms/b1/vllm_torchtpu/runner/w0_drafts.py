# SPDX-License-Identifier: Apache-2.0
"""q38 W0: the drafts part of a W0 cut key (Flash lever (a)): the three MTP
draft passes as one stored program the engine calls after the stock verify
of a W0-served step, in place of the stock drafter
(``Eagle3Proposer.propose``).

The program file's ``drafts_module`` names the part's sidecar (``<key1>.json``
beside ``<key1>.mlirbc``, Compare's ``draft_serve.DraftServe``, its inputs
naming part 0's key) and ``drafts_root`` / ``drafts_rev`` the laid snapshot
it was stored at, which may be another rev than part 0's: Compare's code of
the part (its key, its packer, its process settings) is imported from that
snapshot alone, part 0's package staying in place outside those calls
(``snapshot``). Its call form binds by role:

    carried   part 0's outputs of the same step, as the step model returned
              them: ``out.streams`` (the streams before the last mix) and
              ``qsa.sink`` (layer 47's selection rows)
    seed      the stock seed program's outputs of the step's verify
              (``_async_seed_inputs_impl``): ``dr.tokens`` the draft input
              ids [rows], ``dr.last`` each slot's last accepted row [slots]
              (pad slots the last live slot's), ``dr.rejected`` its rejected
              drafts [slots] (pad slots 0)
    pool      the engine's one pool (the MTP layer's KV pages written in
              place)
    table     each pass's static pack (``serve:static#p<k>``, the store's
              ``<key1>.static#p<k>.npy``, one row a TP rank)
    step      laid from the step's forward context: ``live_rows`` and
              ``qsa_fill_ctx`` as part 0 takes them, ``dqsa_fill_pairs`` the
              MTP layer's KV group block-table rows [1, slots, entries]
    bind      ``dr.embed`` the embedding share read in place, ``dr.fill_rope``
              the rotary rows as part 0's fill packs them, ``dr.fill_scales``
              the MTP layer's KV scale pair
    weight    packed at bind by Compare's packer over the engine's tensors by
              checkpoint name (the MTP layer's ``mtp.*``, the LM head)
    expert    the MTP layer's routed experts, read in place (role detail
              [model layer, prefix]: a model layer past the target's is the
              drafter's MTP layer)
    scratch, plant, zero   allocated once

It returns ``dr.drafts`` [slots, 3] (every rank the same) and ``ex.meta``
[8, 128]. Stock steps (and shadow steps) keep the stock drafter: both write
the MTP layer's KV pages at the same positions in the same layout, so the two
interchange step to step.

Every call is audited on the device (``AUDIT``, ``clean_inputs``,
``clean_outputs``): an entry outside its range reaches neither the part nor
the next step's verify (an out-of-range id or page there is an out-of-bounds
DMA, which halts the TPU), and the counts are summed for the drafts log line.
"""

from __future__ import annotations

import contextlib
import dataclasses
import importlib
import json
import os
import sys
from typing import Any

import numpy as np
import torch

from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

CARRIED = ("out.streams", "qsa.sink")
SEEDS = ("dr.tokens", "dr.last", "dr.rejected")
STATIC_PACK = "serve:static#p"
# Step inputs by name: what each holds.
STEP_INPUTS = {
    "live_rows": "live_rows",
    "qsa_fill_ctx": "ctx",
    "dqsa_fill_pairs": "draft_kv",
}
# Bind inputs by name: the embedding share (read in place), the rotary rows,
# the MTP layer's KV scales.
BIND_INPUTS = {"dr.embed": "embed", "dr.fill_rope": "rope", "dr.fill_scales": "scales"}
OUTPUTS = {"dr.drafts": "drafts", "ex.meta": "meta"}
# A drafts call's audit counts in order: the call; the live slots' entries
# outside their range, each replaced by 0 before the call (block-table entries
# outside the pool, seed ids outside the vocabulary, last rows outside the
# step's rows, rejected counts past K) or after it (draft ids outside the
# vocabulary); the call's meta row 0 missing its marker value, or raising a
# fill-over bit (either one replaces every draft of the call by 0); the QSA
# spans the part clamped to its span table (its span-clamp lane; a count, the
# drafts kept).
AUDIT = (
    "calls",
    "pages",
    "tokens",
    "last",
    "rejected",
    "drafts",
    "marker",
    "fill_over",
    "span_clamp",
)
# The counts that mean an entry was replaced (every AUDIT name but the calls
# and the span clamps).
REPLACED = AUDIT[1:8]
ROLES = (
    "carried",
    "seed",
    "pool",
    "table",
    "step",
    "bind",
    "weight",
    "expert",
    "scratch",
    "plant",
    "zero",
)
PART0_KEY = "part0_key"


class W0DraftsError(RuntimeError):
    pass


@dataclasses.dataclass(frozen=True)
class DraftSlot:
    name: str
    role: str
    shape: tuple[int, ...]
    dtype: torch.dtype
    what: str = ""


@dataclasses.dataclass
class DraftOps:
    """The part's operands bound once: every argument but the carried rows,
    the seeds and the step inputs, by name."""

    fixed: dict[str, torch.Tensor]
    uploaded: int


@contextlib.contextmanager
def snapshot(root: str | None):
    """``bottomup`` imported from the laid snapshot ``root`` while inside
    (None: the package in place); the package in place before is put back
    on leaving, so part 0's objects keep the code they were made with."""
    if root is None:
        yield
        return
    held = {n: m for n, m in sys.modules.items() if n.split(".")[0] == "bottomup"}
    for n in held:
        del sys.modules[n]
    sys.path.insert(0, root)
    try:
        yield
    finally:
        for n in [n for n in sys.modules if n.split(".")[0] == "bottomup"]:
            del sys.modules[n]
        sys.modules.update(held)
        sys.path.remove(root)


def slots_of(
    side: dict, ranks: int
) -> tuple[tuple[DraftSlot, ...], tuple[DraftSlot, ...]]:
    """The call form's arguments and the outputs as slots (an output's shape
    a rank: the sidecar's ``out_avals`` hold the ``ranks`` blocks on dim 0),
    each argument's ``what`` by its name (step and bind inputs) or its role
    detail (an expert's [model layer, prefix] as "layer:prefix")."""
    from vllm_torchtpu.runner.w0_program import torch_dtype

    roles = side.get("roles") or {}
    args, bad = [], []
    for c in side["inputs"]["call_form"]:
        name, role = str(c["arg"]), str(c["role"])
        shape = tuple(int(d) for d in c["shape"])
        dtype = torch_dtype(str(c["dtype"]))
        what = ""
        if role not in ROLES:
            bad.append(f"{name} (role {role!r})")
        elif role == "carried" and name not in CARRIED:
            bad.append(f"{name}: carried rows other than {CARRIED}")
        elif role == "seed" and name not in SEEDS:
            bad.append(f"{name}: a seed other than {SEEDS}")
        elif role == "table" and not name.startswith(STATIC_PACK):
            bad.append(f"{name}: a table other than a pass's static pack")
        elif role == "step":
            what = STEP_INPUTS.get(name, "")
            if not what:
                bad.append(f"{name}: a step input the engine does not lay")
        elif role == "bind":
            what = BIND_INPUTS.get(name, "")
            if not what:
                bad.append(f"{name}: a bind input the engine does not make")
        elif role == "expert":
            detail = (
                roles.get(name) or c.get("operands") and roles.get(c["operands"][0])
            )
            if not detail or len(detail) < 2 or not detail[1]:
                bad.append(f"{name}: an expert without its model layer")
            else:
                layer, prefix = detail[1]
                what = f"{int(layer)}:{prefix}"
        args.append(DraftSlot(name, role, shape, dtype, what))
    outs = []
    for (shape, dtype), name in zip(side["out_avals"], side["outputs"]):
        if name not in OUTPUTS:
            bad.append(f"output {name}")
        if int(shape[0]) % ranks:
            bad.append(f"output {name} {shape} is not {ranks} blocks on dim 0")
        local = (int(shape[0]) // ranks, *(int(d) for d in shape[1:]))
        outs.append(
            DraftSlot(str(name), OUTPUTS.get(name, ""), local, torch_dtype(str(dtype)))
        )
    if bad:
        raise W0DraftsError(
            "the drafts part's call form has no engine binding: " + "; ".join(bad)
        )
    return tuple(args), tuple(outs)


def check_pairing(side: dict, part0_key: str, rev: str | None) -> list[str]:
    """Why the drafts part is not part 0's pair at the snapshot laid for it:
    its key names another part 0, or it was stored at another rev than the
    program file's ``drafts_rev`` (None: part 0's snapshot, not checked
    here)."""
    mine = side["inputs"]
    bad = []
    if str(mine.get(PART0_KEY)) != str(part0_key):
        bad.append(f"it pairs with part 0 {mine.get(PART0_KEY)!r}, not {part0_key!r}")
    if rev is not None and not (
        str(mine.get("rev", "")).startswith(rev) or rev.startswith(str(mine.get("rev")))
    ):
        bad.append(f"stored at rev {mine.get('rev')!r}, the program file lays {rev!r}")
    return bad


class DraftsProgram:
    """The stored drafts part bound by its call form (module docstring)."""

    def __init__(
        self,
        side: dict,
        module: str,
        part0: Any,
        ss: Any,
        path: str = "",
        root: str | None = None,
    ) -> None:
        self.side = side
        self.path = path
        self.module = module
        self.part0 = part0
        self.ss = ss
        self.root = root
        self.ranks = len(part0.ranks)
        self.key = str(side["key"])
        self.operands, self.outputs = slots_of(side, self.ranks)
        self.settings_report: list = []
        self.reshapes: dict[str, tuple[int, ...]] = {}
        self.bitcasts = {
            c["arg"]: str(c["dtype"])
            for c in side["inputs"]["call_form"]
            if str(c["dtype"]) == "uint32"
        }
        self.meta_caps = side.get("meta_caps")
        # Tokens one MTP block-table entry spans in the part's writes: the
        # write set's entry_tokens, else page_tokens x dcp_world (a DCP
        # member's page holds page_tokens rows of each dcp_world x
        # page_tokens span, the engine's VLLM_TPU_QSA_MTP_KV_DCP block); None
        # when the set states neither (the engine's block size).
        spans = {
            int(w["entry_tokens"])
            if "entry_tokens" in w
            else int(w["page_tokens"]) * int(w.get("dcp_world", 1))
            for w in side.get("write_set") or []
            if "entry_tokens" in w or "page_tokens" in w
        }
        if len(spans) > 1:
            raise W0DraftsError(
                f"the part's write set names entry spans {sorted(spans)}"
            )
        self.page_tokens = spans.pop() if spans else None

    @classmethod
    def load(
        cls, path: str, part0: Any, root: str | None = None, rev: str | None = None
    ) -> DraftsProgram:
        """The part from its sidecar ``path``, Compare's code from the snapshot
        ``root`` laid at ``rev`` (None: part 0's): its key from its own
        inputs, paired with the bound part 0 (``check_pairing``), its flags
        the process's, its process settings against the process's (a "run"
        setting that differs refuses, as part 0's), its module present, its
        config naming no absolute path (as part 0's plan config: a pod
        resolves the part's inputs under the workspace root alone)."""
        from vllm_torchtpu.runner.w0_program import (
            ROOT_ENV,
            absolute_paths,
            effective_flags,
            libtpu_flags,
            rev_of_root,
            torch_tpu_version,
        )

        with open(path) as fh:
            side = json.load(fh)
        bad = []
        absolute = absolute_paths(side["inputs"].get("config") or {})
        if absolute:
            bad.append(
                f"its config names absolute paths at {absolute}: its inputs are "
                f"named relative to the workspace root ({ROOT_ENV})"
            )
        if root is not None:
            laid = rev_of_root(root)
            if (
                laid is not None
                and rev is not None
                and not (laid.startswith(rev) or rev.startswith(laid))
            ):
                bad.append(f"{root}: REV {laid!r}, the program file names {rev!r}")
        key = side["key"]
        with snapshot(root):
            ss = importlib.import_module("bottomup.compose.step_serve")
            if ss.export_key(side["inputs"]) != key:
                raise W0DraftsError(
                    f"{path}: key {key} is not export_key of its inputs"
                )
            report = []
            if "process" in side["inputs"] and hasattr(ss, "compare_settings"):
                engine = ss.process_settings(
                    " ".join(libtpu_flags()),
                    list(part0.rank_order),
                    torch_tpu=torch_tpu_version(),
                )
                report = ss.compare_settings(side["inputs"]["process"], engine)
        bad += check_pairing(side, part0.spec.export_key, rev)
        run = [d for d in report if d["effect"] == "run"]
        if run:
            bad.append(
                "process settings: "
                + "; ".join(
                    f"{d['setting']} the process's {d['engine']!r}, the part's "
                    f"{d['stored']!r}"
                    for d in run
                )
            )
        flags = effective_flags(side["inputs"].get("flags") or [])
        if flags != libtpu_flags():
            bad.append(
                "flags only the engine runs: "
                f"{sorted(set(libtpu_flags()) - set(flags))}, "
                f"only the part's: {sorted(set(flags) - set(libtpu_flags()))}"
            )
        module = os.path.join(os.path.dirname(path), f"{key}.mlirbc")
        if not os.path.exists(module):
            bad.append(f"the stored module {module} is missing")
        if bad:
            raise W0DraftsError(
                f"the drafts part {key} ({path}) is refused: " + "; ".join(bad)
            )
        prog = cls(side, module, part0, ss, path, root)
        prog.settings_report = report
        return prog

    def names(self, role: str) -> tuple[str, ...]:
        return tuple(o.name for o in self.operands if o.role == role)

    def static(self, rank: int) -> dict[str, torch.Tensor]:
        """Each pass's static pack of TP rank ``rank``
        (``<key1>.static#p<k>.npy``, one row a TP rank)."""
        out = {}
        for o in self.operands:
            if o.role != "table":
                continue
            k = o.name[len(STATIC_PACK) :]
            path = os.path.splitext(self.module)[0] + f".static#p{k}.npy"
            if not os.path.exists(path):
                raise W0DraftsError(f"the drafts part's static pack {path} is missing")
            packs = np.load(path)
            pack = packs if packs.ndim == 1 else packs[rank]
            if pack.shape != o.shape:
                raise W0DraftsError(
                    f"{o.name}: rank {rank}'s pack {pack.shape}, the call form "
                    f"{o.shape}"
                )
            out[o.name] = torch.from_numpy(np.asarray(pack, np.int32))
        return out

    def experts(
        self, layers: Any, num_layers: int, draft_layers: Any
    ) -> dict[str, torch.Tensor]:
        """The routed experts by role detail, read in place: a model layer
        under ``num_layers`` is the target's, one past it the drafter's MTP
        layer (``draft_layers[layer - num_layers]``); an engine tensor whose
        dimension the module splits is reshaped inside the entry (same
        dtype, elements and leading dimension)."""
        from vllm_torchtpu.runner.w0_interface import EXPERT_TENSORS

        attrs = {prefix: attr for attr, prefix in EXPERT_TENSORS}
        out, bad = {}, []
        for o in self.operands:
            if o.role != "expert":
                continue
            layer, prefix = o.what.split(":", 1)
            li = int(layer)
            owner = layers[li] if li < num_layers else draft_layers[li - num_layers]
            t = getattr(owner.mlp.experts.routed_experts, attrs[prefix])
            if tuple(t.shape) != o.shape:
                if (
                    t.dtype == o.dtype
                    and t.numel() == int(np.prod(o.shape))
                    and (t.shape[0] == o.shape[0])
                ):
                    self.reshapes[o.name] = o.shape
                else:
                    bad.append(
                        f"{o.name}: engine {tuple(t.shape)} {t.dtype}, part {o.shape}"
                    )
                    continue
            out[o.name] = t
        if bad:
            raise W0DraftsError(
                "drafts part experts not readable in place: " + "; ".join(bad)
            )
        return out

    def weights(self, rank: int, get: Any) -> dict[str, np.ndarray]:
        """The packed weights from Compare's packer over the engine's tensors
        (``DraftServe.weights``) at the program rank of TP rank ``rank``."""
        kw = {}
        ws = os.environ.get("TPU_MK_PROGRAM_ROOT")
        if ws:
            kw["root"] = ws
        cfg = self.side["inputs"]["config"]
        with snapshot(self.root):
            cls = importlib.import_module("bottomup.compose.draft_serve").DraftServe
            if not hasattr(cls, "weights") or not hasattr(cls, "declared"):
                raise W0DraftsError(
                    "the snapshot's DraftServe packs no weights from the engine's "
                    "tensors"
                )
            ds = cls.declared(cfg, ranks=self.ranks, stored=self.path, **kw)
            return ds.weights(self.part0.ranks[rank], get)

    def bind_arrays(
        self, rope: np.ndarray, scales: tuple[float, float]
    ) -> dict[str, np.ndarray]:
        """``dr.fill_rope`` as Compare's ``packed_rope`` lays the rotary rows
        (two positions a row) and ``dr.fill_scales`` the MTP layer's scale
        pair."""
        out = {}
        for o in self.operands:
            if o.role != "bind" or o.what == "embed":
                continue
            if o.what == "scales":
                out[o.name] = np.asarray(scales, np.float32).reshape(o.shape)
                continue
            rot = int(o.shape[-1]) // 2
            positions = 2 * int(o.shape[0])
            r = np.asarray(rope, np.float32)
            if r.ndim != 2 or r.shape[1] != rot or r.shape[0] < positions:
                raise W0DraftsError(
                    f"{o.name}: the engine's rotary rows {r.shape}, the part reads "
                    f"{positions} positions of rotary dim {rot}"
                )
            with snapshot(self.root):
                fk = importlib.import_module("bottomup.templates.qsa_fillk")
                rows = fk.packed_rope(r[:positions], rot)
            out[o.name] = np.asarray(rows, np.float32)
        return out

    def jax_fn(self, mesh: Any, axis: str):
        """The stored module as a function of the call form, each reshaped
        expert and each bitcast argument given back its declared form."""
        import jax.numpy as jnp
        from jax import lax

        from vllm_torchtpu.runner.w0_program import stored_call

        ranks = self.ranks
        call = stored_call(self.module, self.side, axis, ranks)
        names = [o.name for o in self.operands]
        reshape = {
            i: self.reshapes[n] for i, n in enumerate(names) if n in self.reshapes
        }
        bitcast = {
            i: self.bitcasts[n] for i, n in enumerate(names) if n in self.bitcasts
        }

        def fn(*args):
            args = list(args)
            for i, shape in reshape.items():
                args[i] = args[i].reshape((ranks * shape[0], *shape[1:]))
            for i, dtype in bitcast.items():
                args[i] = lax.bitcast_convert_type(args[i], jnp.dtype(dtype))
            return tuple(call(*args))

        return fn


def draft_tensors(runner: Any, tp: Any):
    """``get(name, rank)`` over the engine's tensors by checkpoint name for
    the drafts part's packer: ``mtp.*`` from the drafter's MTP model (its
    ``model.*``), every other name from the target."""
    from vllm_torchtpu.runner.w0_weights import EngineTensors

    target = EngineTensors(runner.model, tp)
    draft = EngineTensors(runner._async_drafter.draft_model, tp)

    def get(name: str, rank: int) -> np.ndarray:
        if name.startswith("mtp."):
            return draft.get("model." + name[len("mtp.") :], rank)
        return target.get(name, rank)

    return get, (target, draft)


def bind(
    program: DraftsProgram,
    *,
    runner: Any,
    tp: Any,
    device: Any,
    pool: torch.Tensor,
    embed: torch.Tensor,
    rope: np.ndarray,
    scales: tuple[float, float],
) -> DraftOps:
    """Every argument bound once (``DraftOps``): the pool, each pass's
    static pack, the binds (the embedding share in place, the rotary rows and
    scales uploaded), the packed weights, the experts in place, the scratch,
    plants and zero allocated."""
    from vllm_torchtpu.runner.w0_operands import W0BindError, _is_whole_base
    from vllm_torchtpu.runner.w0_program import to_torch

    rank = int(tp.rank_in_group) if tp is not None else 0
    fixed: dict[str, torch.Tensor] = {}
    for o in program.operands:
        if o.role == "pool":
            if tuple(pool.shape) != o.shape or pool.dtype != o.dtype:
                raise W0BindError(
                    f"drafts part pool {o.shape} {o.dtype}, the engine's "
                    f"{tuple(pool.shape)} {pool.dtype}"
                )
            fixed[o.name] = pool
    fixed.update({n: t.to(device) for n, t in program.static(rank).items()})
    arrays = program.bind_arrays(rope, scales)
    uploaded = len(program.names("table")) + len(arrays)
    for o in program.operands:
        if o.role != "bind":
            continue
        if o.what == "embed":
            if tuple(embed.shape) != o.shape or embed.dtype != o.dtype:
                raise W0BindError(
                    f"{o.name}: the embedding share {tuple(embed.shape)} "
                    f"{embed.dtype}, "
                    f"the part {o.shape} {o.dtype}"
                )
            fixed[o.name] = embed
        else:
            fixed[o.name] = torch.from_numpy(np.ascontiguousarray(arrays[o.name])).to(
                device
            )
    get, _ = draft_tensors(runner, tp)
    packed = program.weights(rank, get)
    want = set(program.names("weight"))
    if set(packed) != want:
        raise W0BindError(
            f"drafts part weights: missing {sorted(want - set(packed))[:8]}, not "
            f"declared {sorted(set(packed) - want)[:8]}"
        )
    for o in program.operands:
        if o.role == "weight":
            # bf16 and e4m3 arrays come as ml_dtypes, which torch.from_numpy
            # does not take; to_torch lays them as fresh device tensors.
            t = to_torch(packed[o.name], device)
            if tuple(t.shape) != o.shape or t.dtype != o.dtype:
                raise W0BindError(
                    f"drafts part weight {o.name}: {tuple(t.shape)} {t.dtype}, the "
                    f"part takes {o.shape} {o.dtype}"
                )
            fixed[o.name] = t
    t_cfg = runner.model_config.hf_text_config
    experts = program.experts(
        runner.model.model.layers,
        int(t_cfg.num_hidden_layers),
        runner._async_drafter.draft_model.model.layers,
    )
    for n, t in experts.items():
        if not _is_whole_base(t):
            raise W0BindError(f"drafts part expert {n} is a view or partial storage")
    fixed.update(experts)
    for o in program.operands:
        if o.role in ("scratch", "plant", "zero"):
            fixed[o.name] = torch.zeros(o.shape, dtype=o.dtype, device=device)
    return DraftOps(fixed=fixed, uploaded=uploaded)


def build_op(program: DraftsProgram, mesh: Any, axis: str):
    """The part as one torch op over the EP mesh, its single argument the
    operand list in the call form's order (as part 0's)."""
    from jax.sharding import PartitionSpec

    from vllm_torchtpu.kernels.closure_op_name import closure_op_name
    from vllm_torchtpu.megakernel_runtime.exported_bridge import (
        make_typed_step_wrapper,
        sharded_jax_callable,
    )

    n_in, n_out = len(program.operands), len(program.outputs)
    key = (mesh, axis, program.key, tuple((o.name, o.role) for o in program.operands))
    name = closure_op_name("q38_w0::drafts", key)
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
    outs = program.outputs

    @torch.library.custom_op(name, mutates_args=())
    def op(args: list[torch.Tensor]) -> list[torch.Tensor]:
        return list(call(*args))

    @op.register_fake
    def _(args):
        return [args[0].new_empty(o.shape, dtype=o.dtype) for o in outs]

    return op, name


def fit_slots(t: torch.Tensor, slots: int, pad_last: bool) -> torch.Tensor:
    """``t`` [n] as int32 [slots]: cut, or padded with its last entry
    (``pad_last``) or zeros."""
    t = t.reshape(-1).to(torch.int32)
    n = int(t.shape[0])
    if n >= slots:
        return t[:slots]
    fill = t[-1:].expand(slots - n) if pad_last else t.new_zeros(slots - n)
    return torch.cat([t, fill])


def clean_inputs(
    rows: torch.Tensor,
    tokens: torch.Tensor,
    last: torch.Tensor,
    rejected: torch.Tensor,
    live: torch.Tensor,
    *,
    pool_pages: int,
    vocab: int,
    window: int,
    k: int,
) -> tuple[torch.Tensor, ...]:
    """The call's block-table rows [slots, entries] and seeds (``dr.tokens``
    [slots x window], ``dr.last`` and ``dr.rejected`` [slots]) with every
    entry outside its range replaced by 0, then the counts of those among the
    ``live`` slots' entries (``AUDIT``'s pages, tokens, last, rejected) as
    int32 [4]. Traced in the drafts call."""
    slot = torch.arange(last.shape[0], device=last.device) < live
    row = torch.arange(tokens.shape[0], device=tokens.device) < live * window
    named = (
        ("pages", rows),
        ("tokens", tokens),
        ("last", last),
        ("rejected", rejected),
    )
    bad = {
        "pages": (rows < 0) | (rows >= pool_pages),
        "tokens": (tokens < 0) | (tokens >= vocab),
        "last": (last < 0) | (last >= tokens.shape[0]),
        "rejected": (rejected < 0) | (rejected > k),
    }
    counts = torch.stack(
        [
            (bad["pages"] & slot[: rows.shape[0], None]).sum(),
            (bad["tokens"] & row).sum(),
            (bad["last"] & slot).sum(),
            (bad["rejected"] & slot).sum(),
        ]
    ).to(torch.int32)
    clean = [torch.where(bad[n], torch.zeros_like(t), t) for n, t in named]
    return (*clean, counts)


def clean_outputs(
    drafts: torch.Tensor,
    meta: torch.Tensor,
    live: torch.Tensor,
    *,
    vocab: int,
    marker: tuple[int, int] | None,
    fill_over: tuple[int, dict] | None,
    span_clamp: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The part's drafts [slots, K] with every id outside the vocabulary
    replaced by 0, and every draft of the call when its meta row 0 misses the
    marker value or raises a fill-over bit; then the counts (``AUDIT``'s
    drafts among the ``live`` slots, marker and fill_over 1 for such a call,
    span_clamp the span-clamp lane's count) as int32 [4]. ``marker`` is
    (lane, value), ``fill_over`` (lane, bits), ``span_clamp`` a lane:
    ``w0_program.marker_of`` / ``fill_over_of`` / ``span_clamp_of`` of the
    sidecar's meta_caps. Traced in the drafts call."""
    slot = torch.arange(drafts.shape[0], device=drafts.device) < live
    bad = (drafts < 0) | (drafts >= vocab)
    row0 = meta.reshape(-1, meta.shape[-1])[0]
    no = torch.zeros((), dtype=torch.bool, device=drafts.device)
    missed = row0[marker[0]] != marker[1] if marker is not None else no
    over = row0[fill_over[0]] != 0 if fill_over is not None else no
    clamped = row0[span_clamp] if span_clamp is not None else no
    counts = torch.stack(
        [
            (bad & slot[:, None]).sum(),
            missed.to(torch.int64),
            over.to(torch.int64),
            clamped.to(torch.int64),
        ]
    ).to(torch.int32)
    drafts = torch.where(bad | missed | over, torch.zeros_like(drafts), drafts)
    return drafts, counts


@dataclasses.dataclass(frozen=True)
class PageCheck:
    """The KV pages one drafts call writes, read on the host before the call:
    the block-table entries of every live slot's write positions [ctx,
    ctx + span) (entry t // page), against the pool's page count and the
    target layers' block tables of the same step."""

    pool_pages: int
    live: int
    max_ctx: int
    max_id: int
    max_slot: int
    entries: int
    beyond: int
    over: int
    zero: int
    shared: int

    @property
    def refusal(self) -> str | None:
        """Why the call must not run, or None: an entry past the table, an id
        past the pool, or an id a target layer's table holds this step (the
        part's writes would land in another group's pages)."""
        why = [
            f"{n} {v}"
            for n, v in (
                ("entries past the table", self.beyond),
                ("ids past the pool", self.over),
                ("ids a target table holds", self.shared),
            )
            if v
        ]
        return "; ".join(why) or None

    def line(self) -> str:
        return (
            f"pool pages {self.pool_pages}; live {self.live}, max ctx {self.max_ctx}; "
            f"largest id {self.max_id} (slot {self.max_slot}) over {self.entries} "
            f"entries; past the table {self.beyond}, past the pool {self.over}, "
            f"null {self.zero}, held by a target table {self.shared}"
        )


def page_check(
    ctx: np.ndarray,
    rows: np.ndarray,
    live: int,
    *,
    pool_pages: int,
    page: int,
    span: int,
    target_ids: np.ndarray,
) -> PageCheck:
    """The page check of one call (``PageCheck``): ``ctx`` each slot's
    context, ``rows`` the MTP group's block-table rows [slots, entries],
    ``span`` the positions past ctx the part writes (its passes write [ctx,
    ctx + q) and up to two rows past them, so q + 2), ``target_ids`` every
    block id the target layers' tables hold for the step's live slots."""
    ctx = np.asarray(ctx, np.int64)[:live]
    rows = np.asarray(rows, np.int64)[:live]
    width = int(rows.shape[1]) if rows.ndim == 2 else 0
    ids, slots, beyond = [], [], 0
    for s in range(live):
        lo, hi = int(ctx[s]) // page, (int(ctx[s]) + span - 1) // page
        beyond += max(0, hi - max(lo, width) + 1)
        for e in range(lo, min(hi, width - 1) + 1):
            ids.append(int(rows[s, e]))
            slots.append(s)
    ids_a = np.asarray(ids, np.int64)
    nonzero = ids_a[ids_a != 0]
    shared = int(np.isin(nonzero, np.asarray(target_ids, np.int64)).sum())
    k = int(np.argmax(ids_a)) if ids else 0
    return PageCheck(
        pool_pages=int(pool_pages),
        live=int(live),
        max_ctx=int(ctx.max()) if live else 0,
        max_id=int(ids_a[k]) if ids else 0,
        max_slot=slots[k] if ids else -1,
        entries=len(ids),
        beyond=int(beyond),
        over=int((ids_a >= pool_pages).sum() + (ids_a < 0).sum()),
        zero=int((ids_a == 0).sum()),
        shared=shared,
    )


def call_args(
    program: DraftsProgram,
    ops: DraftOps,
    *,
    carried: dict[str, torch.Tensor],
    seeds: dict[str, torch.Tensor],
    steps: dict[str, torch.Tensor],
) -> list[torch.Tensor]:
    """The operand list in the call form's order: the carried rows, the
    seeds and the step inputs of the step (by name), every other argument as
    bound."""
    args = []
    for o in program.operands:
        if o.role == "carried":
            args.append(carried[o.name])
        elif o.role == "seed":
            args.append(seeds[o.name])
        elif o.role == "step":
            args.append(steps[o.name])
        else:
            args.append(ops.fixed[o.name])
    return args
