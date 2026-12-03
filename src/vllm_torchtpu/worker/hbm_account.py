"""Per-rank HBM account: allocator statistics and the device tensors behind them.

Enabled by TPU_HBM_ACCOUNT=1. Each snapshot logs one line per rank, prefixed
``HBM_ACCOUNT``, with a JSON body. The allocator fields come from PJRT's
allocator stats as torch_tpu exposes them through ``torch.accelerator``:
``in_use`` is the bytes held by device buffers, ``reserved`` the bytes held by
loaded programs (their code overlays and program-level reserved region; a
program's HLO temp is a buffer allocated per execution and counts in
``in_use`` while it runs), ``allocated`` their sum, and ``limit`` the
allocator's capacity. Free bytes are ``limit - allocated``.

Ranks named in TPU_HBM_ACCOUNT_DETAIL_RANKS also log the parameter table by
name pattern and the largest device tensors that no model, draft model, KV
cache or runner attribute owns.
"""

import collections
import gc
import json
import re
import time
from typing import Any

import torch

from vllm_torchtpu import mk_envs as envs
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

PREFIX = "HBM_ACCOUNT"
_LAYER = re.compile(r"\.(\d+)\.")


def enabled() -> bool:
    return bool(envs.TPU_HBM_ACCOUNT)


def _detail_ranks() -> set[int]:
    raw = envs.TPU_HBM_ACCOUNT_DETAIL_RANKS
    return {int(x) for x in raw.split(",") if x.strip()}


def _dtype(t: torch.Tensor) -> str:
    return str(t.dtype).replace("torch.", "")


def allocator_stats() -> dict[str, Any]:
    out: dict[str, Any] = {}
    try:
        free, limit = torch.accelerator.get_memory_info()
        out["limit"] = int(limit)
        out["free_of_in_use"] = int(free)
    except Exception as e:  # noqa: BLE001
        out["memory_info_error"] = repr(e)
    try:
        s = torch.accelerator.memory_stats()
        out.update(
            in_use=s.get("active_bytes.all.current"),
            peak_in_use=s.get("active_bytes.all.peak"),
            reserved=s.get("reserved_bytes.all.current"),
            peak_reserved=s.get("reserved_bytes.all.peak"),
            allocated=s.get("allocated_bytes.all.current"),
            peak_allocated=s.get("allocated_bytes.all.peak"),
            num_allocs=s.get("allocation.all.current"),
        )
    except Exception as e:  # noqa: BLE001
        out["memory_stats_error"] = repr(e)
    return out


def program_cache() -> dict[str, Any]:
    """This rank's executable cache: entry count and generated code bytes."""
    # torch_tpu registers torch.tpu at import; static checkers do not see it.
    tpu: Any = getattr(torch, "tpu", None)
    out: dict[str, Any] = {}
    try:
        out["entries"] = len(tpu._get_cache_stats().per_entry_stats)
    except Exception as e:  # noqa: BLE001
        out["entries_error"] = repr(e)
    try:
        out["summary"] = tpu._hbm_usage_summary()
    except Exception as e:  # noqa: BLE001
        out["summary_error"] = repr(e)
    return out


def clear_program_cache() -> None:
    """Evicts every executable in this rank's compilation cache."""
    torch.tpu._clear_cache()


def reset_peaks() -> None:
    try:
        torch.accelerator.reset_peak_memory_stats()
    except Exception as e:  # noqa: BLE001
        logger.warning("%s reset_peak_memory_stats failed: %r", PREFIX, e)


def _storage_key(t: torch.Tensor) -> tuple[int, int] | None:
    try:
        st = t.untyped_storage()
        n = st.nbytes()
        return (st._cdata, n) if type(n) is int else None
    except Exception:  # noqa: BLE001
        return None


def _shape(t: torch.Tensor) -> list[int] | None:
    """The tensor's sizes, or None where any is symbolic."""
    try:
        dims = list(t.shape)
    except Exception:  # noqa: BLE001
        return None
    return dims if all(type(d) is int for d in dims) else None


def _is_tpu(t: Any) -> bool:
    """A concrete device tensor: not a fake or symbolic one left by tracing."""
    try:
        if not isinstance(t, torch.Tensor) or t.device.type != "tpu":
            return False
        if type(t).__name__ in ("FakeTensor", "FunctionalTensor"):
            return False
        return _shape(t) is not None
    except Exception:  # noqa: BLE001
        return False


def tensor_group(name: str) -> str:
    """Coarse tensor group of a parameter or buffer name."""
    n = name
    if "embed_tokens" in n:
        return "embedding"
    if "lm_head" in n or n.endswith("shared_head.head.weight"):
        return "lm_head"
    if ".experts." in n or n.endswith("experts") or "w13" in n or ".w2" in n:
        return "routed_experts"
    if "shared_expert" in n:
        return "shared_experts"
    if ".mlp.gate." in n or "e_score_correction" in n or "router" in n:
        return "router"
    if ".mlp." in n:
        return "dense_mlp"
    if "indexer" in n:
        return "dsa_indexer"
    if "rotary" in n or "cos_sin" in n or "rope" in n:
        return "rope_cache"
    if "self_attn" in n or ".attn." in n:
        return "attention"
    if "norm" in n:
        return "norm"
    if "eh_proj" in n or "enorm" in n or "hnorm" in n:
        return "mtp_proj"
    return "other"


Named = list[tuple[str, torch.Tensor]]


def _named_tensors(module: torch.nn.Module | None, prefix: str) -> Named:
    if module is None:
        return []
    out: Named = []
    try:
        for n, p in module.named_parameters(remove_duplicate=False):
            out.append((f"{prefix}{n}", p))
        for n, b in module.named_buffers(remove_duplicate=False):
            out.append((f"{prefix}{n}", b))
    except Exception as e:  # noqa: BLE001
        logger.warning("%s named tensors of %s failed: %r", PREFIX, prefix, e)
    return out


def _attr_tensors(obj: Any, prefix: str) -> Named:
    out: Named = []
    try:
        items = list(vars(obj).items())
    except TypeError:
        return out
    for name, v in items:
        if isinstance(v, torch.nn.Module):
            continue
        if isinstance(v, torch.Tensor):
            out.append((f"{prefix}{name}", v))
        elif isinstance(v, (list, tuple)):
            for x in v[:4096]:
                if isinstance(x, torch.Tensor):
                    out.append((f"{prefix}{name}[]", x))
                elif isinstance(x, (list, tuple)):
                    out.extend(
                        (f"{prefix}{name}[][]", y)
                        for y in x
                        if isinstance(y, torch.Tensor)
                    )
        elif isinstance(v, dict):
            for x in list(v.values())[:4096]:
                if isinstance(x, torch.Tensor):
                    out.append((f"{prefix}{name}{{}}", x))
    return out


def _owners(worker: Any) -> list[tuple[str, str, torch.Tensor]]:
    """(owner, name, tensor) for every device tensor the worker's objects name."""
    runner = getattr(worker, "model_runner", None)
    out: list[tuple[str, str, torch.Tensor]] = []
    if runner is None:
        return out
    model = getattr(runner, "model", None)
    out += [("target", n, t) for n, t in _named_tensors(model, "")]
    drafter = getattr(runner, "drafter", None)
    draft_model = getattr(drafter, "draft_model", None)
    out += [("draft", n, t) for n, t in _named_tensors(draft_model, "")]
    kv = getattr(runner, "kv_caches", None) or []
    for i, c in enumerate(kv):
        if isinstance(c, torch.Tensor):
            out.append(("kv", f"kv_caches[{i}]", c))
        elif isinstance(c, (list, tuple)):
            out += [
                ("kv", f"kv_caches[{i}][]", x) for x in c if isinstance(x, torch.Tensor)
            ]
    out += [("runner", n, t) for n, t in _attr_tensors(runner, "runner.")]
    for attr in ("input_batch", "kv_cache_manager", "rejection_sampler"):
        sub = getattr(runner, attr, None)
        if sub is not None:
            named = _attr_tensors(sub, f"runner.{attr}.")
            out += [("runner", n, t) for n, t in named]
    if drafter is not None:
        out += [("drafter", n, t) for n, t in _attr_tensors(drafter, "drafter.")]
    return [(o, n, t) for o, n, t in out if _is_tpu(t)]


def _scan_unowned(seen: set[int], detail: bool) -> dict[str, Any]:
    """Device tensors reachable through gc that no owner names."""
    t0 = time.time()
    unnamed: dict[int, tuple[int, torch.Tensor]] = {}
    n_obj = 0
    for o in gc.get_objects():
        try:
            if not _is_tpu(o):
                continue
            n_obj += 1
            k = _storage_key(o)
            if k is None or k[0] in seen or k[0] in unnamed:
                continue
            unnamed[k[0]] = (k[1], o)
        except Exception:  # noqa: BLE001
            continue
    res: dict[str, Any] = {
        "tpu_tensor_objects": n_obj,
        "unnamed_storages": len(unnamed),
        "unnamed_bytes": sum(b for b, _ in unnamed.values()),
        "scan_s": round(time.time() - t0, 2),
    }
    if detail:
        top = sorted(unnamed.values(), key=lambda x: -x[0])[:40]
        res["unnamed_top"] = [[b, _shape(t), _dtype(t)] for b, t in top]
        sizes: collections.Counter[tuple[tuple[int, ...], str]] = collections.Counter()
        for b, t in unnamed.values():
            sizes[(tuple(_shape(t) or ()), _dtype(t))] += b
        res["unnamed_by_shape"] = [
            [list(s), d, b] for (s, d), b in sizes.most_common(40)
        ]
    return res


def tensor_account(worker: Any, detail: bool, scan: bool) -> dict[str, Any]:
    """Device bytes by owner and tensor group, each storage counted once."""
    seen: dict[int, tuple[str, str, int, torch.Tensor]] = {}
    for owner, name, t in _owners(worker):
        k = _storage_key(t)
        if k is not None and k[0] not in seen:
            seen[k[0]] = (owner, name, k[1], t)
    by_owner: collections.Counter[str] = collections.Counter()
    by_group: collections.Counter[str] = collections.Counter()
    by_dtype: collections.Counter[str] = collections.Counter()
    pat_count: collections.Counter[str] = collections.Counter()
    pat_bytes: collections.Counter[str] = collections.Counter()
    pat_example: dict[str, tuple[list[int], str]] = {}
    for owner, name, nbytes, t in seen.values():
        by_owner[owner] += nbytes
        if owner in ("target", "draft"):
            by_group[f"{owner}:{tensor_group(name)}"] += nbytes
            by_dtype[f"{owner}:{_dtype(t)}"] += nbytes
            if detail:
                pat = _LAYER.sub(".*.", f"{owner}:{name}")
                pat_count[pat] += 1
                pat_bytes[pat] += nbytes
                pat_example.setdefault(pat, (_shape(t) or [], _dtype(t)))
        elif owner == "kv":
            by_group[f"kv:{_dtype(t)}"] += nbytes
    out: dict[str, Any] = {
        "named_bytes": sum(by_owner.values()),
        "by_owner": dict(by_owner),
        "by_group": dict(sorted(by_group.items())),
        "by_dtype": dict(sorted(by_dtype.items())),
    }
    kv_shapes: collections.Counter[tuple[tuple[int, ...], str]] = collections.Counter()
    for o, _, _, t in seen.values():
        if o == "kv":
            kv_shapes[(tuple(_shape(t) or ()), _dtype(t))] += 1
    out["kv_tensors"] = [[list(s), d, c] for (s, d), c in kv_shapes.items()]
    runner_items = [
        (n, b, _shape(t), _dtype(t))
        for o, n, b, t in seen.values()
        if o in ("runner", "drafter")
    ]
    runner_items.sort(key=lambda x: -x[1])
    out["runner_top"] = runner_items[:40]
    if detail:
        out["patterns"] = [
            [p, pat_count[p], b, *pat_example[p]] for p, b in pat_bytes.most_common()
        ]
    if scan:
        out["scan"] = _scan_unowned(set(seen), detail)
    return out


def snapshot(
    worker: Any,
    tag: str,
    *,
    tensors: bool = False,
    scan: bool = False,
    programs: bool = False,
    reset_peak: bool = False,
    log: bool = True,
) -> dict[str, Any]:
    """Allocator statistics (and optionally the tensor account) of this rank."""
    rank = getattr(worker, "rank", None)
    rec: dict[str, Any] = {"tag": tag, "rank": rank, "t": round(time.time(), 3)}
    rec["alloc"] = allocator_stats()
    if programs:
        rec["programs"] = program_cache()
    if tensors or scan:
        detail = rank in _detail_ranks()
        try:
            rec["tensors"] = tensor_account(worker, detail=detail, scan=scan)
        except Exception as e:  # noqa: BLE001
            rec["tensors_error"] = repr(e)
    if reset_peak:
        reset_peaks()
        rec["peaks_reset"] = True
    if log:
        try:
            body = json.dumps(rec, separators=(",", ":"), default=str)
        except Exception as e:  # noqa: BLE001
            body = json.dumps({"tag": tag, "rank": rank, "log_error": repr(e)})
        logger.info("%s %s", PREFIX, body)
    return rec


def bench_point(worker: Any, tag: str, reset: bool, programs: bool) -> dict[str, Any]:
    """A bench-side snapshot: allocator statistics and program cache, no tensors."""
    rec = snapshot(worker, tag, programs=programs, reset_peak=reset)
    return {"rank": rec["rank"], "alloc": rec["alloc"], "programs": rec.get("programs")}


def bench_clear(worker: Any, tag: str) -> dict[str, Any]:
    """Statistics before and after evicting this rank's executable cache."""
    before = snapshot(worker, tag + "-pre-clear", programs=True)
    t0 = time.time()
    err = None
    try:
        clear_program_cache()
    except Exception as e:  # noqa: BLE001
        err = repr(e)[:300]
    clear_s = round(time.time() - t0, 3)
    after = snapshot(worker, tag + "-post-clear", programs=True)
    return {
        "rank": before["rank"],
        "before": before["alloc"],
        "after": after["alloc"],
        "programs_before": before.get("programs"),
        "programs_after": after.get("programs"),
        "clear_s": clear_s,
        "error": err,
    }
