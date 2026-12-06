# SPDX-License-Identifier: Apache-2.0
"""Bench-side helpers for the decode megakernel adapter (runner/mk_engine.py).

The GLM-5.2 leg bench (glm52_leg_bench.py) calls these. The `*_rpc`
functions run on the workers through collective_rpc; `window` summarizes the
adapter's counts over a measured window from two status reads; `probes` runs
known-answer requests with the adapter on and off.
"""

from __future__ import annotations

import re
import time
from typing import Any


def status_rpc(worker) -> dict:
    eng = worker.model_runner._mk_engine
    if eng is None:
        return {"absent": True, "rank": getattr(worker, "rank", None)}
    return eng.status()


def digest_probe_rpc(worker) -> dict:
    """The bind digests in their device form (mk_program.digest_device over
    every weight and expert operand of each bound op, whole and a weight by
    ordinal: eager programs that stay loaded) against the bind's read-back
    digests (CutOp.digests_bound), with the allocator's statistics and the
    executable cache before and after."""
    import time

    from vllm_torchtpu.runner import mk_program as MP
    from vllm_torchtpu.worker import hbm_account

    eng = worker.model_runner._mk_engine
    rank = getattr(worker, "rank", None)
    if eng is None or eng.unbound:
        return {"absent": True, "rank": rank}
    before = {
        "hbm": hbm_account.allocator_stats(),
        "programs": hbm_account.program_cache(),
    }
    t0 = time.monotonic()
    ops = []
    for op in eng._unique_ops():
        bound = op.digests_bound or {}
        differ, compared = [], 0
        for (name, role, *_r), a in zip(op.roles, op.args):
            if role not in ("weight", "expert") or a is None:
                continue
            d = [MP.digest_device(a)]
            if role == "weight":
                d += [MP.digest_device(a[o]) for o in range(a.shape[0])]
            if name in bound:
                compared += 1
                if bound[name] != d:
                    differ.append(name)
        ops.append({"compared": compared, "bound": len(bound), "differ": differ[:16]})
    s = round(time.monotonic() - t0, 1)
    after = {
        "hbm": hbm_account.allocator_stats(),
        "programs": hbm_account.program_cache(),
    }
    return {"rank": rank, "s": s, "ops": ops, "before": before, "after": after}


def oploop_rearm_rpc(worker, calls: int | None = None) -> dict:
    """MkEngine.oploop_rearm on this rank (every rank at once, between the same
    two steps, so the armed phase runs in the same step on every rank)."""
    eng = worker.model_runner._mk_engine
    if eng is None:
        return {"absent": True, "rank": getattr(worker, "rank", None)}
    return eng.oploop_rearm(calls)


def oploop_arm_rpc(worker, kind: str, n: int) -> dict:
    """MkEngine.oploop_arm on this rank (every rank at once, as
    oploop_rearm_rpc)."""
    eng = worker.model_runner._mk_engine
    if eng is None:
        return {"absent": True, "rank": getattr(worker, "rank", None)}
    return eng.oploop_arm(kind, n)


def compare_rpc(worker, n: int) -> bool:
    eng = worker.model_runner._mk_engine
    if eng is None:
        return False
    eng.compare_next(n)
    return True


def mode_rpc(worker, mk: bool, real: bool | None) -> dict:
    """Switches the adapter and, unless `real` is None, real verification.
    Only while the engine is idle, so that every rank switches between the
    same steps."""
    r = worker.model_runner
    out: dict[str, Any] = {}
    if r._mk_engine is not None:
        r._mk_engine.set_enabled(mk)
        out["mk"] = r._mk_engine.enabled
    # Runners without speculative decoding have no rejection sampler.
    sampler = getattr(r, "rejection_sampler", None)
    if real is not None and sampler is not None and hasattr(sampler, "synthetic_mode"):
        if not hasattr(r, "_mk_synthetic_at_load"):
            r._mk_synthetic_at_load = bool(sampler.synthetic_mode)
        sampler.synthetic_mode = bool(r._mk_synthetic_at_load) and not real
        out["synthetic_mode"] = sampler.synthetic_mode
    return out


def window(before: list[dict], after: list[dict]) -> dict:
    """The adapter's decisions over a window: counts by reason (rank 0) and
    whether every rank counted alike."""

    def delta(b: dict, a: dict) -> dict:
        cb, ca = b.get("counts") or {}, a.get("counts") or {}
        return {
            k: ca.get(k, 0) - cb.get(k, 0)
            for k in sorted(set(ca) | set(cb))
            if ca.get(k, 0) != cb.get(k, 0)
        }

    ds = [delta(b, a) for b, a in zip(before, after)]
    checks = [a.get("table_checks") for a in after]
    return {
        "counts": ds[0] if ds else {},
        "rank_uniform": all(d == ds[0] for d in ds),
        "table_checks_max_rank": {
            k: max((c or {}).get(k, 0) for c in checks)
            for k in ("steps", "pos_mismatch_rows", "write_mismatch_rows", "bad_steps")
        }
        if any(checks)
        else None,
    }


NEEDLE = "7429"


def _probe_prompts() -> list[tuple[str, str]]:
    notes = (
        "The meeting moved to Thursday. Bring the blue folder. "
        "The printer on the third floor is broken. "
        f"The secret code is {NEEDLE}. Lunch is at noon in the small room. "
        "Parking is free after six. "
    )
    return [
        ("count", "1, 2, 3, 4, 5, 6, 7, 8,"),
        ("alpha", "A B C D E F G"),
        (
            "needle",
            "Notes: "
            + notes
            + "\nQuestion: What is the secret code? Repeat it ten times, "
            "separated by spaces.\nAnswer:",
        ),
    ]


def _check(kind: str, text: str) -> bool:
    if kind == "count":
        nums = [int(x) for x in re.findall(r"\d+", text)[:30]]
        return len(nums) >= 20 and nums == list(range(9, 9 + len(nums)))
    if kind == "alpha":
        letters = re.findall(r"\b([A-Z])\b", text)[:15]
        return len(letters) >= 15 and "".join(letters) == "HIJKLMNOPQRSTUV"
    if kind == "needle":
        return text.count(NEEDLE) >= 3
    return False


def probes(eng, SamplingParams, reqs: int = 32, max_tokens: int = 160) -> dict:
    """Known-answer requests, greedy with real verification, `reqs` at once so
    that their verify steps fill the adapter's bucket, once with the adapter
    on and once off. The answers come from the verify steps: a count that
    must continue in order, the alphabet, and a code to repeat."""
    try:
        tok = eng.get_tokenizer()
    except Exception as e:  # noqa: BLE001
        return {"error": f"no tokenizer: {e!r}"[:300]}
    prompts = _probe_prompts()
    sp = SamplingParams(
        temperature=0.0, max_tokens=max_tokens, ignore_eos=True, detokenize=False
    )
    out: dict[str, Any] = {}
    for arm in ("mk", "stock"):
        mode = eng.collective_rpc(mode_rpc, timeout=300, args=(arm == "mk", True))
        s0 = eng.collective_rpc(status_rpc, timeout=300)
        ids = {}
        t0 = time.time()
        for i in range(reqs):
            kind, text = prompts[i % len(prompts)]
            rid = f"probe-{arm}-{i}"
            ids[rid] = kind
            eng.add_request(rid, {"prompt_token_ids": tok.encode(text)}, sp)
        done: dict[str, Any] = {}
        while set(ids) - set(done):
            for o in eng.step():
                if o.finished and o.request_id in ids:
                    done[o.request_id] = o
        s1 = eng.collective_rpc(status_rpc, timeout=300)
        results: dict[str, list] = {}
        texts: dict[str, str] = {}
        for rid, kind in ids.items():
            text = tok.decode(list(done[rid].outputs[0].token_ids))
            results.setdefault(kind, []).append(_check(kind, text))
            texts.setdefault(kind, text[:200])
        out[arm] = {
            "mode": mode[0],
            "wall_s": round(time.time() - t0, 1),
            "pass": {k: f"{sum(v)}/{len(v)}" for k, v in results.items()},
            "all_pass": all(all(v) for v in results.values()),
            "adapter": window(s0, s1),
            "texts": texts,
        }
    eng.collective_rpc(mode_rpc, timeout=300, args=(False, False))
    out["same_texts"] = out["mk"]["texts"] == out["stock"]["texts"]
    return out


def alternate_rpc(worker, orders: list[str], after: int, gap: int) -> dict:
    """Arms the adapter's alternation probes. Only while the engine is idle."""
    eng = worker.model_runner._mk_engine
    if eng is None:
        return {"absent": True}
    return eng.alternate(list(orders), int(after), int(gap))


def alternate_status_rpc(worker) -> dict:
    """The probes' progress; reads host state only, so it may run between
    steps of a busy engine."""
    eng = worker.model_runner._mk_engine
    if eng is None:
        return {"absent": True}
    return eng.alternate_status()


def alternate_results_rpc(worker) -> list[dict]:
    eng = worker.model_runner._mk_engine
    if eng is None:
        return []
    return eng.alternate_results()


def _alt_prompt(i: int, words: int) -> str:
    """A distinct prose prompt of about `words` words: a numbered log whose
    continuation the model predicts well in places and poorly in others, so
    verify steps reject some drafts and accept others."""
    names = ("Ada", "Ben", "Chen", "Dara", "Eli", "Faye", "Gus", "Hana")
    lines = [f"Shift log {i}. Each entry names the person on duty and the task."]
    n = 0
    k = 0
    while n < words:
        who = names[(i + k) % len(names)]
        rack, units = (k * 7 + i) % 97, (k * 13 + 3 * i) % 1000
        line = f"Entry {k}: {who} checked rack {rack} and logged {units} units."
        lines.append(line)
        n += len(line.split())
        k += 1
    lines.append("Continue the log with the next entries.")
    return "\n".join(lines)


def alternate(
    eng,
    SamplingParams,
    *,
    reqs: int = 32,
    words: int = 1500,
    pairs: int = 2,
    after: int = 16,
    gap: int = 4,
    max_steps: int = 4000,
    max_tokens: int = 3000,
    require_op: str | None = None,
) -> dict:
    """The two-step alternation check on the running engine (design 23.1 F5).

    With the engine idle, arms `pairs` probes of each order (megakernel then
    stock, stock then megakernel) on every rank, then serves `reqs` greedy
    requests with real verification, `reqs` at once so that their verify
    steps fill the adapter's bucket, until every probe has run, then aborts
    them. Returns every rank's probe reports and their summary. With
    `require_op`, an adapter running another op is refused before anything
    is armed."""
    from vllm_torchtpu.runner import mk_alternate as MA

    st0 = eng.collective_rpc(status_rpc, timeout=300)
    ops = sorted({str(x.get("op")) for x in st0})
    if require_op is not None and ops != [require_op]:
        return {
            "verdict": "no verdict",
            "error": f"adapter op {ops}, the check needs {require_op}",
        }

    try:
        tok = eng.get_tokenizer()
    except Exception as e:  # noqa: BLE001
        return {"error": f"no tokenizer: {e!r}"[:300]}
    mode = eng.collective_rpc(mode_rpc, timeout=300, args=(True, True))
    orders = ["mk,stock", "stock,mk"] * int(pairs)
    armed = eng.collective_rpc(alternate_rpc, timeout=300, args=(orders, after, gap))
    out: dict[str, Any] = {
        "op": ops,
        # Only the cut step's run is a gate result; any other op proves the
        # probe's mechanics (page copies, restores, the extra forwards).
        "kind": "gate"
        if ops == ["cut"]
        else f"probe check (op {ops}), not a gate result",
        "mode": mode[0],
        "armed": armed[0],
        "orders": orders,
    }
    if not all(a.get("armed") for a in armed):
        out["error"] = f"not armed on every rank: {armed}"
        eng.collective_rpc(mode_rpc, timeout=300, args=(False, False))
        return out
    sp = SamplingParams(
        temperature=0.0, max_tokens=max_tokens, ignore_eos=True, detokenize=False
    )
    ids = []
    for i in range(reqs):
        rid = f"alternate-{i}"
        ids.append(rid)
        eng.add_request(
            rid, {"prompt_token_ids": tok.encode(_alt_prompt(i, words))}, sp
        )
    t0 = time.time()
    steps = 0
    st: list[dict] = []
    finished: set[str] = set()
    while steps < max_steps:
        for o in eng.step():
            if o.finished:
                finished.add(o.request_id)
        steps += 1
        if steps % 4 == 0:
            st = eng.collective_rpc(alternate_status_rpc, timeout=300)
            if all(x.get("finished") for x in st):
                break
        if finished >= set(ids):
            break
    left = [r for r in ids if r not in finished]
    if left:
        eng.abort_request(left)
    while eng.has_unfinished_requests():
        eng.step()
    st = eng.collective_rpc(alternate_status_rpc, timeout=300)
    results = eng.collective_rpc(alternate_results_rpc, timeout=600)
    eng.collective_rpc(mode_rpc, timeout=300, args=(False, False))
    per_rank = [MA.summarize(r) for r in results]
    costs = [[r.get("costs") or {} for r in rank] for rank in results]
    verdicts = {s["verdict"] for s in per_rank}
    out.update(
        steps=steps,
        wall_s=round(time.time() - t0, 1),
        status=st,
        per_rank=per_rank,
        costs=_cost_summary(costs),
        verdict="fail"
        if "fail" in verdicts
        else ("pass" if verdicts == {"pass"} else "no verdict"),
        reports=results,
    )
    return out


def leave(
    eng,
    SamplingParams,
    *,
    reqs: int = 32,
    words: int = 1500,
    base: int = 240,
    stagger: int = 16,
    max_steps: int = 4000,
) -> dict:
    """Requests leaving a full run (ruling 109.1): `reqs` greedy requests
    with real verification, admitted together, request i stopping after
    base + i * stagger tokens, so the running set falls one request at a
    time through the bucket's admitted range and the adapter's tables change
    membership between steps. The adapter's read-backs at chosen live counts
    (TPU_MK_CUT_READBACK_AT) run on those steps. Returns the adapter's
    decisions over the run (counts by reason and bucket, every rank alike),
    its read-backs and the steps."""
    try:
        tok = eng.get_tokenizer()
    except Exception as e:  # noqa: BLE001
        return {"error": f"no tokenizer: {e!r}"[:300]}
    mode = eng.collective_rpc(mode_rpc, timeout=300, args=(True, True))
    before = eng.collective_rpc(status_rpc, timeout=300)
    ids = []
    for i in range(reqs):
        rid = f"leave-{i}"
        ids.append(rid)
        sp = SamplingParams(
            temperature=0.0,
            max_tokens=base + i * stagger,
            ignore_eos=True,
            detokenize=False,
        )
        eng.add_request(
            rid, {"prompt_token_ids": tok.encode(_alt_prompt(100 + i, words))}, sp
        )
    t0 = time.time()
    steps = 0
    finished: set[str] = set()
    running: list[int] = []
    while steps < max_steps and eng.has_unfinished_requests():
        running.append(reqs - len(finished))
        for o in eng.step():
            if o.finished:
                finished.add(o.request_id)
        steps += 1
    left = [r for r in ids if r not in finished]
    if left:
        eng.abort_request(left)
    while eng.has_unfinished_requests():
        eng.step()
    after = eng.collective_rpc(status_rpc, timeout=300)
    eng.collective_rpc(mode_rpc, timeout=300, args=(False, False))
    n0 = len((before[0] or {}).get("readbacks") or [])
    return {
        "mode": mode[0],
        "steps": steps,
        "wall_s": round(time.time() - t0, 1),
        "aborted": len(left),
        "running_at_step": running,
        "window": window(before, after),
        "readbacks": [(x.get("readbacks") or [])[n0:] for x in after],
    }


def _cost_summary(costs: list[list[dict]]) -> dict:
    """The probes' page copies over every rank and probe: the largest take,
    restore and re-read times, snapshot size, restore mismatches, the least
    free HBM seen."""

    def vals(key):
        return [x for rank in costs for c in rank for x in (c.get(key) or [])]

    hbm = [x for x in vals("hbm_free") if x is not None]
    runs = vals("run_s")
    return {
        "probes": sum(len(rank) for rank in costs),
        "take_s_max": max(vals("take_s"), default=None),
        "restore_s_max": max(vals("restore_s"), default=None),
        "verify_s_max": max(vals("verify_s"), default=None),
        "snapshot_bytes_max": max(vals("snapshot_bytes"), default=None),
        "restores": sum(c.get("restores", 0) for rank in costs for c in rank),
        "restore_mismatch_pages": sum(
            c.get("restore_mismatch_pages", 0) for rank in costs for c in rank
        ),
        "run_s_max": {
            p: max((t for q, t in runs if q == p), default=None)
            for p in ("mk", "stock")
        },
        "hbm_free_min": min(hbm, default=None),
    }
