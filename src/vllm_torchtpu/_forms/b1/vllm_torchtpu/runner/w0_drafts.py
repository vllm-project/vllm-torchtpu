# SPDX-License-Identifier: Apache-2.0
"""q38 W0: the drafts part of a W0 cut key (Flash lever (a)): the three MTP
draft passes as one stored program the engine calls after the stock verify
of a W0-served step, in place of the stock drafter
(``Eagle3Proposer.propose``).

The program file's ``drafts_module`` names the part's sidecar (``<key1>.json``
beside ``<key1>.mlirbc``, Compare's ``draft_serve.DraftServe`` stored at part
0's rev, its inputs naming part 0's key). Its call form binds by role:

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
"""

from __future__ import annotations

import dataclasses
import importlib
import json
import os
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
# The stored key's process fields the part must share with part 0's.
SAME_AS_PART0 = ("rev", "jax", "jaxlib", "libtpu", "fori_patch", "cmp_target_hardware")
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


def slots_of(side: dict) -> tuple[tuple[DraftSlot, ...], tuple[DraftSlot, ...]]:
    """The call form's arguments and the outputs as slots, each argument's
    ``what`` by its name (step and bind inputs) or its role detail (an
    expert's [model layer, prefix] as "layer:prefix")."""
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
        outs.append(
            DraftSlot(
                str(name), OUTPUTS.get(name, ""), tuple(shape), torch_dtype(str(dtype))
            )
        )
    if bad:
        raise W0DraftsError(
            "the drafts part's call form has no engine binding: " + "; ".join(bad)
        )
    return tuple(args), tuple(outs)


def check_pairing(side: dict, part0_side: dict, part0_key: str) -> list[str]:
    """Why the drafts part is not part 0's pair: its key names another part
    0, or a process field (rev, versions, fori patch, target) differs from
    part 0's stored key, which the load checked against this process."""
    mine, theirs = side["inputs"], part0_side["inputs"]
    bad = []
    if str(mine.get(PART0_KEY)) != str(part0_key):
        bad.append(f"it pairs with part 0 {mine.get(PART0_KEY)!r}, not {part0_key!r}")
    for f in SAME_AS_PART0:
        if mine.get(f) != theirs.get(f):
            bad.append(f"{f}: {mine.get(f)!r}, part 0's {theirs.get(f)!r}")
    return bad


class DraftsProgram:
    """The stored drafts part bound by its call form (module docstring)."""

    def __init__(
        self, side: dict, module: str, part0: Any, ss: Any, path: str = ""
    ) -> None:
        self.side = side
        self.path = path
        self.module = module
        self.part0 = part0
        self.ss = ss
        self.key = str(side["key"])
        self.operands, self.outputs = slots_of(side)
        self.reshapes: dict[str, tuple[int, ...]] = {}
        self.bitcasts = {
            c["arg"]: str(c["dtype"])
            for c in side["inputs"]["call_form"]
            if str(c["dtype"]) == "uint32"
        }
        self.meta_caps = side.get("meta_caps")

    @classmethod
    def load(cls, path: str, part0: Any) -> DraftsProgram:
        """The part from its sidecar ``path``: its key from its own inputs,
        paired with the bound part 0 (``check_pairing``), its flags the
        process's, its module and static packs present."""
        from vllm_torchtpu.runner.w0_program import effective_flags, libtpu_flags

        with open(path) as fh:
            side = json.load(fh)
        ss = importlib.import_module("bottomup.compose.step_serve")
        key = side["key"]
        if ss.export_key(side["inputs"]) != key:
            raise W0DraftsError(f"{path}: key {key} is not export_key of its inputs")
        bad = check_pairing(side, part0.side, part0.spec.export_key)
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
        return cls(side, module, part0, ss, path)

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
        ds_mod = importlib.import_module("bottomup.compose.draft_serve")
        serve = self.part0.serve
        cls = ds_mod.DraftServe
        if not hasattr(cls, "weights"):
            raise W0DraftsError(
                "the snapshot's DraftServe packs no weights from the engine's tensors"
            )
        kw = {}
        root = os.environ.get("TPU_MK_PROGRAM_ROOT")
        if root:
            kw["root"] = root
        ranks = len(self.part0.ranks)
        if hasattr(cls, "declared"):
            ds = cls.declared(serve.cfg, ranks=ranks, stored=self.path, **kw)
        else:
            ds = cls(serve.cfg, ranks=ranks, declared=True, **kw)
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
            fk = importlib.import_module("bottomup.templates.qsa_fillk")
            out[o.name] = np.asarray(fk.packed_rope(r[:positions], rot), np.float32)
        return out

    def jax_fn(self, mesh: Any, axis: str):
        """The stored module as a function of the call form, each reshaped
        expert and each bitcast argument given back its declared form."""
        import jax.numpy as jnp
        from jax import lax

        from vllm_torchtpu.runner.w0_program import stored_call

        ranks = len(self.part0.ranks)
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
            t = torch.from_numpy(np.ascontiguousarray(packed[o.name])).to(device)
            if tuple(t.shape) != o.shape:
                raise W0BindError(
                    f"drafts part weight {o.name}: {tuple(t.shape)} != {o.shape}"
                )
            fixed[o.name] = t.to(o.dtype) if t.dtype != o.dtype else t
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
