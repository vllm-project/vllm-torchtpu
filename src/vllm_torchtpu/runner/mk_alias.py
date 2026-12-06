# SPDX-License-Identifier: Apache-2.0
"""Buffers the cut step's module takes under more than one operand
(Ruling 292.2).

A listing gate identifies a buffer by its operand slot, so two slots that are
one tensor look like two buffers to it: a kernel that writes through one slot
and reads through the other passes the gate. The wrapper refuses a bind or a
call that passes one buffer as several operands when the module may write any
of them, and records every buffer it passes as several operands, each
read-only.

Host code at the step's lowering, at bind and at the op's first call. It
stays out of the sources an armed start's compile key hashes
(tpu_compiler._MK_RUNTIME_CACHE_KEY_PATHS), so editing it moves no key.
"""

from __future__ import annotations

import importlib
import json
from typing import Any

from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

# Operand roles the module only reads: the experts, the laid weights, the
# engine tensors taken in place, tables and plans and the run-time zero
# (CutOp.RO_ROLES, Ruling 244.4), and the step's rotary trig and grid page
# table, which the engine fills on the device each step for the kernels to
# read (serving-roofline bottomup/compose/mk_serve.py Serve.role).
READ_ONLY_ROLES = frozenset(
    {
        "expert",
        "weight",
        "engine",
        "table",
        "lane_table",
        "plan",
        "zero",
        "trig",
        "gptab",
    }
)
# The role of an engine tensor the step takes in place (Serve.role): the
# engine reads it every step, so the module must never write it.
ENGINE_ROLE = "engine"
# Operand roles the module writes (Serve.role, CutServe.role; design F4): the
# latent pools in place, the index pools through their page writers, the
# step's rows, scratch, a part's staged index records and the caller's gather
# slots. A role in neither set counts as written.
WRITTEN_ROLES = frozenset({"pool", "index", "rows", "scratch", "staging", "slots"})
READ_ONLY = "read-only"
# The builder's module that derives the sidecar's operand_writes from the
# traced step's kernels (serving-roofline bottomup/core/opwrites.py, Ruling
# 295.3).
BUILDER_WRITES = "bottomup.core.opwrites"


def through_placement(closed):
    """Gives the traced step with each operand as the step's kernels take it:
    `closed` (a jaxpr, closed or not) without its top-level device_put eqns,
    every use of a device_put's result reading its operand. CutOp's jit puts
    each operand on its sharding before the step (`placed` in
    CutOp._build_cut_op), and opwrites.record follows an operand through
    views, barriers, refs and sub-programs but not through a device_put."""
    jx = getattr(closed, "jaxpr", closed)
    sub: dict = {}

    def to(v):
        # (a Literal is not hashable and is never a device_put's result)
        return v if type(v).__name__ == "Literal" else sub.get(v, v)

    eqns = []
    for e in jx.eqns:
        if e.primitive.name == "device_put":
            for o, i in zip(e.outvars, e.invars, strict=True):
                sub[o] = to(i)
            continue
        eqns.append(e.replace(invars=[to(v) for v in e.invars]) if sub else e)
    if not sub:
        return closed
    jx = jx.replace(eqns=eqns, outvars=[to(v) for v in jx.outvars])
    return closed.replace(jaxpr=jx) if hasattr(closed, "jaxpr") else jx


def writes_hook(op, inputs: dict[str, Any]):
    """Gives the export's writes hook (mk_export.export_step's `writes`): the
    builder's per-operand writes record of the traced step, for the sidecar's
    "operand_writes", by the operand order and builder revision of the export
    key's `inputs`. None where the builder on the path has no BUILDER_WRITES:
    the sidecar then leaves the field out and operand_writes takes the role
    rules. Which of the two is logged as MK_OPWRITES and kept in
    op.info["operand_writes"]."""
    head = {"rank": op.rank, "rows": op.rows, "key": op.info.get("export_key")}
    try:
        writes = importlib.import_module(BUILDER_WRITES)
    except ModuleNotFoundError as e:
        if not e.name or not (BUILDER_WRITES + ".").startswith(e.name + "."):
            raise
        why = f"the builder has no {BUILDER_WRITES}: role rules"
        op.info["operand_writes"] = why
        logger.info("MK_OPWRITES %s", json.dumps(dict(head, record=None, why=why)))
        return None
    names, rev = list(inputs["order"]), inputs["rev"]

    def hook(closed):
        try:
            rec = writes.record(through_placement(closed), names, rev=rev)
        except Exception as e:  # noqa: BLE001
            # A record the builder could not make leaves the field out, so the
            # role rules judge the export; the bind goes on.
            why = f"the builder's record failed ({type(e).__name__}: {e}): role rules"
            op.info["operand_writes"] = why
            logger.warning(
                "MK_OPWRITES %s", json.dumps(dict(head, record=None, why=why))
            )
            return None
        n = len(rec.get("written") or {})
        op.info["operand_writes"] = (
            f"the build's record (rev {rev}): {n} of {len(names)} operands written"
        )
        logger.info(
            "MK_OPWRITES %s",
            json.dumps(
                dict(
                    head,
                    record="build",
                    rev=rev,
                    kernels=rec.get("kernels"),
                    written=n,
                    operands=len(names),
                ),
                default=str,
            ),
        )
        return rec

    return hook


def operand_writes(roles, side: dict | None) -> dict[str, str]:
    """Gives, by operand name, why the module may write each operand it may
    write; an operand left out is read-only. `roles`: the op's (name, role,
    ...) per operand; `side`: the export's sidecar (mk_export.save's record).

    Written: what the sidecar records (an output named for the operand, bare
    or with "@", a donated position, an own-token, guard or counters flag row,
    a digest's flag rows), and then either the build's per-operand writes
    record (the sidecar's "operand_writes", derived from the kernels' DMA
    records; an operand it leaves out is read-only) or, for an export without
    it, a role in WRITTEN_ROLES and a role in neither role set. Without a
    sidecar that records the operand order, or with one whose order is not
    `roles`', every operand counts as written."""
    names = [r[0] for r in roles]
    inputs = (side or {}).get("inputs") or {}
    order = inputs.get("order")
    if order is None:
        return dict.fromkeys(names, "no export sidecar with the operand order")
    if list(order) != names:
        return dict.fromkeys(
            names, "the export sidecar's operand order is not the bind's"
        )
    have = set(names)
    out: dict[str, str] = {}
    for o in inputs.get("outs") or ():
        base = o[:-1] if o.endswith("@") else o
        if base in have:
            out.setdefault(base, f"the sidecar's output {o!r}")
    for i in inputs.get("donate") or ():
        if not 0 <= int(i) < len(names):
            return dict.fromkeys(
                names, f"the export sidecar donates position {i}, past the operands"
            )
        out.setdefault(names[int(i)], f"the sidecar's donated position {int(i)}")
    flags = (side or {}).get("flag_rows") or {}
    for kind in ("own", "guard", "counter"):
        for n in flags.get(kind) or ():
            if n in have:
                out.setdefault(n, f"the sidecar's {kind} flag row")
    for n, _rows in flags.get("digest") or ():
        if n in have:
            out.setdefault(n, "the sidecar's digest flag rows")
    record = (side or {}).get("operand_writes")
    written: dict = {}
    if record is not None:
        written = record.get("written")
        if not isinstance(written, dict):
            return dict.fromkeys(
                names, "the sidecar's operand_writes has no 'written' map"
            )
        # A step writes its KV pools every call, so a record that marks none
        # of them written did not see the kernels' writes (a walk that stops at
        # a placement, for one); the role rules judge that export instead.
        pools = [n for n, role, *_ in roles if role in ("pool", "index")]
        if pools and not any(n in written for n in pools) or record.get("unrooted"):
            record = None
    if record is not None:
        for n, counts in written.items():
            if n in have:
                tc, sc = (list(counts) + [0, 0])[:2]
                out.setdefault(
                    n, f"the build's writes record ({tc} TC, {sc} SC writes)"
                )
        return out
    for n, role, *_ in roles:
        if n in out:
            continue
        if role in WRITTEN_ROLES:
            out[n] = f"role {role}"
        elif role not in READ_ONLY_ROLES:
            out[n] = f"role {role}, whose write status nothing states"
    return out


def writes_source(roles, side: dict | None) -> str:
    """Names what operand_writes judged the operands by: the build's writes
    record, the role rules (no record, or a record marking no KV pool written),
    or every operand written (no usable operand order or record)."""
    inputs = (side or {}).get("inputs") or {}
    order = inputs.get("order")
    if order is None or list(order) != [r[0] for r in roles]:
        return "all written: no sidecar operand order matching the bind"
    record = (side or {}).get("operand_writes")
    if record is None:
        return "role rules: the sidecar has no operand_writes"
    written = record.get("written")
    if not isinstance(written, dict):
        return "all written: operand_writes has no 'written' map"
    pools = [n for n, role, *_ in roles if role in ("pool", "index")]
    if pools and not any(n in written for n in pools):
        return "role rules: operand_writes marks no KV pool written"
    if record.get("unrooted"):
        return "role rules: operand_writes has unrooted kernel writes"
    return f"writes record (source {record.get('source')}, rev {record.get('rev')})"


def buffer_groups(xs) -> list[list[int]]:
    """Gives the positions of the operands that share one buffer (the same
    storage on the same device, the storage's address as torch_tpu hands the
    op its buffer), each group of two or more in position order. A tensor of
    no bytes shares nothing."""
    by: dict[tuple[str, int], list[int]] = {}
    for i, x in enumerate(xs):
        if x is None:
            continue
        st = x.untyped_storage()
        if st.nbytes() == 0:
            continue
        by.setdefault((str(x.device), int(st.data_ptr())), []).append(i)
    return [g for g in by.values() if len(g) > 1]


def aliases(roles, xs, writes: dict[str, str]) -> list[dict[str, Any]]:
    """Gives every buffer `xs` passes as more than one operand: its shape and
    dtype and each operand's name, role and write status (READ_ONLY, or why
    the module may write it, `writes`)."""
    recs = []
    for g in buffer_groups(xs):
        x = xs[g[0]]
        recs.append(
            {
                "shape": [int(s) for s in x.shape],
                "dtype": str(x.dtype).removeprefix("torch."),
                "operands": [
                    {
                        "name": roles[i][0],
                        "role": roles[i][1],
                        "write": writes.get(roles[i][0], READ_ONLY),
                    }
                    for i in g
                ],
            }
        )
    return recs


def check(roles, xs, writes: dict[str, str], what: str) -> list[dict[str, Any]]:
    """Returns `aliases` of `xs`, refused (ValueError) where the module may
    write any operand of a buffer passed as more than one."""
    recs = aliases(roles, xs, writes)
    bad = []
    for r in recs:
        ops = r["operands"]
        written = [o for o in ops if o["write"] != READ_ONLY]
        if not written:
            continue
        listed = ", ".join(f"{o['name']} ({o['role']})" for o in ops)
        why = "; ".join(f"{o['name']}: {o['write']}" for o in written)
        bad.append(
            f"one {r['dtype']} {r['shape']} buffer is passed as {len(ops)} "
            f"operands, {listed}, and the module may write {why}"
        )
    if bad:
        raise ValueError(
            f"{what}: {'; '.join(bad)}. A write through one of those operands "
            "would be read through another, which a gate that identifies "
            "buffers by operand slot does not see (Ruling 292.2)."
        )
    return recs


def engine_written(roles, writes: dict[str, str]) -> list[str]:
    """The engine tensors taken in place (role ENGINE_ROLE) that the module
    may write by `writes` (operand_writes), each with why."""
    return [
        f"{n}: {writes[n]}"
        for n, role, *_ in roles
        if role == ENGINE_ROLE and n in writes
    ]


def check_engine(roles, writes: dict[str, str], what: str) -> int:
    """Refuses (ValueError) a module that may write an engine tensor it takes
    in place; returns the count of such tensors it only reads."""
    bad = engine_written(roles, writes)
    if bad:
        raise ValueError(
            f"{what}: the module may write {len(bad)} engine tensors it takes in "
            f"place, which the engine reads every step: {'; '.join(bad[:4])}"
        )
    return sum(1 for _n, role, *_ in roles if role == ENGINE_ROLE)


def bind_check(op, args) -> None:
    """The bound operands against the module's writes (`check`), once the
    export's sidecar is known, and the engine tensors taken in place against
    them (`check_engine`); keeps the writes for the first call."""
    op.alias_writes = operand_writes(op.roles, op.export_side)
    rows = op.spec["rows"]
    op.info["engine_read_only"] = check_engine(
        op.roles, op.alias_writes, f"cut step b{rows} rank {op.rank}: bind"
    )
    recs = check(
        op.roles, args, op.alias_writes, f"cut step b{rows} rank {op.rank}: bind"
    )
    op.info["bind_aliases"] = len(recs)


def engine_on() -> bool:
    """TPU_MK_ENGINE_CHECK."""
    from vllm_torchtpu import mk_envs

    return bool(mk_envs.TPU_MK_ENGINE_CHECK)


def first_call(op, xs) -> None:
    """The first call's operands against the module's writes (`check`): its
    buffers passed as more than one operand logged as one MK_ALIASES line and
    kept in op.info["aliases"] for MK_IDENTITY."""
    writes = op.alias_writes
    if writes is None:
        writes = operand_writes(op.roles, op.export_side)
    rows = op.spec["rows"]
    recs = check(op.roles, xs, writes, f"cut step b{rows} rank {op.rank}: call")
    op.info["aliases"] = recs
    check_engine(op.roles, writes, f"cut step b{rows} rank {op.rank}: call")
    live = op.engine_live() if getattr(op, "engine_pos", ()) and engine_on() else None
    if live and live["moved"]:
        raise ValueError(
            f"cut step b{rows} rank {op.rank}: call: {live['moved']} engine "
            f"tensors the bind took in place are no longer the engine's: "
            f"{live['first']}"
        )
    logger.info(
        "MK_ALIASES %s",
        json.dumps(
            {
                "rank": op.rank,
                "rows": rows,
                "tensors": recs,
                "writes_from": writes_source(op.roles, op.export_side),
            },
            sort_keys=True,
        ),
    )
