# SPDX-License-Identifier: Apache-2.0
"""Bench-side driver of the decode-step capture and the layer replay.

The GLM-5.2 leg bench (glm52_leg_bench.py) calls these: `capture_case` arms
and waits for captures of a decode case's steady steps, `manifest` writes the
per-layout manifest, `replay_run` builds an engine-free worker group and runs
`mk_replay.replay_layer` on every rank. The `*_rpc` functions run on the
workers through collective_rpc.
"""

from __future__ import annotations

import contextlib
import json
import os
import time
from typing import Any

from vllm_torchtpu import mk_envs as envs
from vllm_torchtpu.runner import mk_capture, mk_replay


def arm_rpc(
    worker,
    label,
    tokens,
    reqs,
    kv_layers,
    full,
    uri,
    max_wait,
    kv_ranks=None,
    skip=0,
    readback=False,
):
    """Arms one capture on this rank. `kv_ranks` (a list of global ranks, or
    None for every rank) limits the KV pages to those ranks: the ranks of one
    DCP member hold the same pages. `skip`: matching steps passed over first,
    or with `readback` the megakernel read-backs passed over first."""
    if kv_ranks is not None and getattr(worker, "rank", None) not in kv_ranks:
        kv_layers = []
    return mk_capture.arm(
        worker.model_runner,
        label,
        tokens,
        reqs,
        kv_layers,
        full,
        uri,
        max_wait,
        skip,
        readback,
    )


def status_rpc(worker, wait_s=0.0):
    return mk_capture.status(worker.model_runner, wait_s)


def static_rpc(worker, layers):
    """This rank's coordinates and the shapes, dtypes and quantization of the
    parameters a standalone loader has to reproduce (the chosen layers, embedding,
    final norm, LM head,
    the MTP draft's), after process_weights_after_loading."""
    import os
    import re

    import torch
    from vllm.distributed import parallel_state as ps

    r = worker.model_runner
    out: dict[str, Any] = {"pid": os.getpid(), "rank": getattr(worker, "rank", None)}
    groups: tuple[tuple[str, Any], ...] = (
        ("tp", ps.get_tp_group),
        ("dcp", ps.get_dcp_group),
        ("ep", ps.get_ep_group),
    )
    for name, fn in groups:
        try:
            g = fn()
            out[name] = {"rank": int(g.rank_in_group), "size": int(g.world_size)}
        except Exception as e:  # noqa: BLE001
            out[name] = {"error": repr(e)[:120]}
    want = {int(x) for x in layers}
    lre = re.compile(r"(?:^|\.)layers\.(\d+)\.")

    def keep(n):
        m = lre.search(n)
        return (m is None) or int(m.group(1)) in want

    def describe(model, tag):
        params: dict[str, Any] = {}
        for n, p in model.named_parameters(remove_duplicate=False):
            if keep(n):
                params[n] = {"shape": list(p.shape), "dtype": str(p.dtype)}
        for n, b in model.named_buffers(remove_duplicate=False):
            if keep(n):
                params[n] = {
                    "shape": list(b.shape),
                    "dtype": str(b.dtype),
                    "buffer": True,
                }
        extra = {}
        for n, m in model.named_modules():
            if not keep(n + "."):
                continue
            qm = getattr(m, "quant_method", None)
            if qm is not None:
                extra[n] = type(qm).__name__
            for attr, v in vars(m).items():
                if (
                    isinstance(v, torch.Tensor)
                    and attr not in ("weight", "bias")
                    and not attr.startswith("_mk_cap_")
                    and n + "." + attr not in params
                ):
                    params[n + "." + attr] = {
                        "shape": list(v.shape),
                        "dtype": str(v.dtype),
                        "attr": True,
                    }
        return {
            "model_class": type(model).__name__,
            "params": params,
            "quant_methods": extra,
        }

    out["target"] = describe(r.model, "target")
    d = getattr(getattr(r, "drafter", None), "draft_model", None) or getattr(
        getattr(r, "_async_drafter", None), "draft_model", None
    )
    if d is not None:
        out["draft"] = describe(d, "draft")
    return out


def parse_ctx_list(text: str, reqs: int) -> list[int]:
    """Reads a decode case's per-request contexts, 'C1/C2/.../Cn' with n equal
    to the case's request count."""
    ctxs = [int(x) for x in text.split("/")]
    if len(ctxs) != reqs or min(ctxs) <= 0:
        raise ValueError(
            f"context list {text!r}: {len(ctxs)} positive contexts "
            f"for {reqs} requests needed"
        )
    return ctxs


def nested_prompts(
    ctxs: list[int], suffix: int, master: list[int], tokens
) -> tuple[list[list[int]], list[int]]:
    """Builds a decode case's prompts of the given per-request lengths: request
    i is master[:ctxs[i] - suffix] followed by tokens of its own. `master` is
    the longest context less `suffix`, prefilled once beforehand, so every
    request's shared part is a prefix-cache hit and a request computes only its
    own tokens and its partial boundary block. Returns the prompts and each
    request's shared length."""
    prompts, shared = [], []
    for c in ctxs:
        n = max(0, min(len(master), c - max(suffix, 0)))
        prompts.append(master[:n] + tokens(c - n))
        shared.append(n)
    return prompts, shared


def prompts_npz(prefix, own: list, shared: list[int], ids, out_tokens: dict) -> bytes:
    """The case's prompts and the requests' outputs so far, as prompts-c<case>.npz:
    `prefix` (the shared token sequence), `suffix` (each request's own tokens,
    one row a request when they are equally long, else concatenated with
    `suffix_len`), `prefix_len` (each request's length of `prefix`), `req_ids`,
    `out_len`, `out_tokens` (concatenated)."""
    import io

    import numpy as np

    lens = [len(x) for x in own]
    fields = {
        "prefix": np.asarray(prefix, dtype=np.int32),
        "prefix_len": np.asarray(shared, dtype=np.int32),
        "req_ids": np.asarray(ids),
        "out_len": np.asarray(
            [len(out_tokens.get(r, [])) for r in ids], dtype=np.int32
        ),
        "out_tokens": np.concatenate(
            [np.asarray(out_tokens.get(r, []), dtype=np.int32) for r in ids]
        )
        if out_tokens
        else np.zeros(0, np.int32),
    }
    if len(set(lens)) <= 1:
        fields["suffix"] = np.asarray(own, dtype=np.int32).reshape(len(own), -1)
    else:
        fields["suffix"] = np.concatenate([np.asarray(x, dtype=np.int32) for x in own])
        fields["suffix_len"] = np.asarray(lens, dtype=np.int32)
    buf = io.BytesIO()
    np.savez(buf, **fields)
    return buf.getvalue()


def capture_case(a, ci, eng, step, reqs, k1, prefix, ids, last_out) -> dict:
    """Arms a.mk_capture_steps consecutive captures of the next steady steps
    (exactly `reqs` requests, reqs*k1 tokens) and steps the engine until every
    rank has recorded them; writes
    the case's prompts and the requests' outputs so far beside the rank files."""
    uri = a.mk_capture.rstrip("/")
    kv_layers = [int(x) for x in a.mk_capture_kv_layers.split(",") if x.strip()]
    full_cases = {int(x) for x in a.mk_capture_full_cases.split(",") if x.strip()}
    # --mk-capture-kv-ranks: global ranks that write KV pages (default every
    # rank). --mk-capture-full-steps: a full case writes every rank's taps on
    # every armed step, not only the first.
    kv_arg = (getattr(a, "mk_capture_kv_ranks", "") or "").strip()
    kv_ranks = [int(x) for x in kv_arg.split(",") if x.strip()] if kv_arg else None
    every_step = bool(getattr(a, "mk_capture_full_steps", False))

    def is_full(si):
        return ci in full_cases and (si == 0 or every_step)

    labels = [
        f"{a.mk_capture_layout}/{reqs * k1}tok-c{ci}-s{si}"
        for si in range(a.mk_capture_steps)
    ]
    for si, label in enumerate(labels):
        eng.collective_rpc(
            arm_rpc,
            timeout=300,
            args=(
                label,
                reqs * k1,
                reqs,
                kv_layers,
                is_full(si),
                uri,
                64,
                kv_ranks,
            ),
        )
    t0 = time.time()
    n, st = 0, []
    while n < 200:
        step()
        n += 1
        st = eng.collective_rpc(status_rpc, timeout=300, args=(0.0,))
        if all(all(lb in s.get("done", {}) for lb in labels) for s in st):
            break
    out_tokens = {
        rid: list(getattr(last_out[rid].outputs[0], "token_ids", []) or [])
        for rid in ids
        if rid in last_out
    }
    rec: dict[str, Any] = {
        "labels": labels,
        "steps_stepped": n,
        "wall_s": round(time.time() - t0, 1),
        "kv_layers": kv_layers,
        "full": [is_full(si) for si in range(len(labels))],
        "kv_ranks": kv_ranks,
        "ranks": {
            str(s.get("rank")): {lb: s.get("done", {}).get(lb) for lb in labels}
            for s in st
        },
    }
    try:
        shared = getattr(a, "_mk_prefix_lens", None) or {}
        data = prompts_npz(
            prefix,
            [a._mk_prompts[r] for r in ids],
            [shared.get(r, len(prefix)) for r in ids],
            ids,
            out_tokens,
        )
        mk_capture._put(f"{uri}/{a.mk_capture_layout}/prompts-c{ci}.npz", data)
        rec["prompts"] = f"{uri}/{a.mk_capture_layout}/prompts-c{ci}.npz"
    except Exception as e:  # noqa: BLE001
        rec["prompts_error"] = repr(e)[:300]
    print(  # noqa: T201
        f"[glm52] mk capture case {ci}: {json.dumps(rec)[:4000]}", flush=True
    )
    return rec


def manifest(a, eng, cases, serve_args, env: dict[str, str]) -> dict:
    """Waits for every rank's uploads and writes the manifest (paths, shapes,
    dtypes, sizes,
    the tap hashes grouped by rank, engine config, rank coordinates and parameters)."""
    st = eng.collective_rpc(status_rpc, timeout=3900, args=(3600.0,))
    static_layers = [int(x) for x in a.mk_capture_static_layers.split(",") if x.strip()]
    try:
        static = eng.collective_rpc(static_rpc, timeout=600, args=(static_layers,))
    except Exception as e:  # noqa: BLE001
        static = [{"error": repr(e)[:300]}]
    cfg = eng.vllm_config
    pc, cc = cfg.parallel_config, cfg.cache_config
    spec = cfg.speculative_config
    labels = [
        lb for c in cases for lb in ((c.get("mk_capture") or {}).get("labels") or [])
    ]
    agree = {}
    for lb in labels:
        groups: dict[str, dict[str, list[int]]] = {}
        for s in st:
            d = (s.get("done") or {}).get(lb) or {}
            for name, h in (d.get("tap_sha1") or {}).items():
                groups.setdefault(name, {}).setdefault(h, []).append(
                    int(s.get("rank", -1))
                )
        agree[lb] = {
            name: sorted(g.values(), key=len, reverse=True)
            for name, g in groups.items()
        }
    man = {
        "job": env.get("CDK_JOB_ID", ""),
        "image": env.get("BENCH_IMAGE", ""),
        "layout": a.mk_capture_layout,
        "uri": f"{a.mk_capture.rstrip('/')}",
        "serve_args": serve_args,
        "env": {
            k: v
            for k, v in env.items()
            if k.startswith(
                ("TPU_", "VLLM_", "MOE_", "USE_", "FUSED_", "LIBTPU", "XLA_")
            )
        },
        "model": cfg.model_config.model,
        "dtype": str(cfg.model_config.dtype),
        "quantization": str(cfg.model_config.quantization),
        "load_format": str(cfg.load_config.load_format),
        "parallel": {
            "tp": pc.tensor_parallel_size,
            "dcp": pc.decode_context_parallel_size,
            "cp_kv_cache_interleave_size": getattr(
                pc, "cp_kv_cache_interleave_size", None
            ),
            "ep": bool(pc.enable_expert_parallel),
            "world": pc.world_size,
        },
        "cache": {
            "block_size": cc.block_size,
            "num_gpu_blocks": cc.num_gpu_blocks,
            "cache_dtype": str(cc.cache_dtype),
        },
        "spec": {
            "method": getattr(spec, "method", None),
            "k": getattr(spec, "num_speculative_tokens", None),
            "draft_config": repr(getattr(spec, "draft_model_config", None))[:300],
        }
        if spec is not None
        else None,
        "kv_fill": {
            "method": "prefill of the recorded prompt tokens (prompts-c<case>.npz): a "
            "shared prefix per case context, then each request's own suffix; "
            "numpy default_rng(seed) integers in [1000, min(150000, vocab)). A case "
            "with per-request contexts (ctxs) shares one prefix of max(ctxs) - suffix "
            "tokens: request i takes its first prefix_len[i] = ctxs[i] - suffix tokens",
            "seed": a.seed,
            "suffix_tokens": a.suffix_tokens,
        },
        "cases": [
            {
                "ctx": c.get("ctx"),
                "ctxs": c.get("ctxs"),
                "reqs": c.get("reqs"),
                "k": c.get("k"),
                "mk_capture": c.get("mk_capture"),
            }
            for c in cases
        ],
        "rank_status": st,
        "tap_hash_groups": agree,
        "static": static,
    }
    path = os.path.join(a.out_dir, f"manifest-{a.mk_capture_layout}.json")
    with open(path, "w") as f:
        json.dump(man, f, indent=1, default=str)
    try:
        with open(path, "rb") as f:
            mk_capture._put(
                f"{a.mk_capture.rstrip('/')}/{a.mk_capture_layout}/manifest.json",
                f.read(),
            )
    except Exception as e:  # noqa: BLE001
        print(  # noqa: T201
            f"[glm52] manifest upload failed: {e!r}", flush=True
        )
    return {"path": path, "labels": labels}


def replay_rpc(worker, base, layer, reps, modes):
    return mk_replay.replay_layer(
        worker.model_runner, base, int(layer), int(reps), tuple(modes)
    )


def router_rpc(worker, base):
    return mk_replay.replay_router(worker.model_runner, base)


def chain_rpc(worker, base, layers, mode, chain, out_uri):
    return mk_replay.replay_chain(
        worker.model_runner, base, list(layers), mode, bool(chain), out_uri
    )


def parse_chain_runs(text: str, nlayers: int = 78) -> list[tuple[str, bool, list[int]]]:
    """TPU_MK_CHAIN_RUNS: 'MODE:FORM:LAYERS+...' (or ';' between runs where
    the variable is not itself inside a ';' list) with MODE eager or compiled,
    FORM chain (each layer on the previous one's outputs, then the final norm)
    or tf (each layer on its captured inputs), LAYERS 'a-b' or 'a,b,c'."""
    runs = []
    for item in [x.strip() for x in text.replace("+", ";").split(";") if x.strip()]:
        mode, form, lst = item.split(":")
        if mode not in ("eager", "compiled") or form not in ("chain", "tf"):
            raise ValueError(f"chain run {item!r}: MODE eager|compiled, FORM chain|tf")
        if "-" in lst:
            a, b = (int(x) for x in lst.split("-"))
            layers = list(range(a, b + 1))
        else:
            layers = [int(x) for x in lst.split(",") if x.strip()]
        if not layers or min(layers) < 0 or max(layers) >= nlayers:
            raise ValueError(f"chain run {item!r}: layers out of 0..{nlayers - 1}")
        runs.append((mode, form == "chain", layers))
    return runs


def replay_run(a, serve_args, engine_argv) -> dict:
    """Engine-free layer replays: vLLM's executor builds the workers and loads
    the model (no scheduler, no KV cache manager, no bucket compiles); the draft
    is dropped and the model is
    cut to the layers up to the last replayed one."""
    from vllm.config import FaultToleranceConfig
    from vllm.engine.arg_utils import AsyncEngineArgs, EngineArgs
    from vllm.usage.usage_lib import UsageContext
    from vllm.utils.argparse_utils import FlexibleArgumentParser
    from vllm.v1.executor.abstract import Executor

    layers = [int(x) for x in a.mk_replay_layers.split(",") if x.strip()]
    bases = [x.strip().rstrip("/") for x in a.mk_replay.split(",") if x.strip()]
    modes = [x.strip() for x in a.mk_replay_modes.split(",") if x.strip()]
    argv, dropped = engine_argv(serve_args, None)
    out, it = [], iter(argv)
    for tok in it:
        if tok == "--speculative-config":
            next(it)
            continue
        if tok.startswith("--speculative-config="):
            continue
        out.append(tok)
    # A model cut with --hf-overrides num_hidden_layers needs the loader to drop the
    # other layers' tensors, which a hook in the bench process does not reach in Ray
    # workers; the router pass reads every MoE layer's gate, so the whole model loads.
    if getattr(a, "mk_replay_cut", False):
        out += ["--hf-overrides", json.dumps({"num_hidden_layers": max(layers) + 1})]
    print(  # noqa: T201
        f"[glm52] replay engine args: {' '.join(out)}", flush=True
    )
    parser = AsyncEngineArgs.add_cli_args(FlexibleArgumentParser())
    ns, unknown = parser.parse_known_args(out)
    if unknown:
        print(  # noqa: T201
            f"[glm52] WARNING: ignoring serve args the engine does not take: {unknown}",
            flush=True,
        )
    if isinstance(getattr(ns, "fault_tolerance_config", None), dict):
        ns.fault_tolerance_config = FaultToleranceConfig()
    cfg = EngineArgs.from_cli_args(ns).create_engine_config(
        usage_context=UsageContext.LLM_CLASS
    )
    t0 = time.time()
    ex = Executor.get_class(cfg)(cfg)
    load_s = time.time() - t0
    print(  # noqa: T201
        f"[glm52] replay workers ready in {load_s:.0f} s", flush=True
    )
    results: list[dict[str, Any]] = []
    try:
        for base in bases:
            for li in layers:
                ts = time.time()
                try:
                    res = ex.collective_rpc(
                        replay_rpc,
                        timeout=5400,
                        args=(base, li, a.mk_replay_reps, modes),
                    )
                except Exception as e:  # noqa: BLE001
                    import traceback

                    traceback.print_exc()
                    res = [{"error": repr(e)[:1000]}]
                rec = {
                    "base": base,
                    "layer": li,
                    "wall_s": round(time.time() - ts, 1),
                    "ranks": res,
                }
                results.append(rec)
                print(  # noqa: T201
                    f"[glm52] replay {base} L{li}: {json.dumps(rec)[:20000]}",
                    flush=True,
                )
                with open(os.path.join(a.out_dir, "mk_replay.json"), "w") as f:
                    json.dump(results, f, indent=1)
        if getattr(a, "mk_replay_router", False):
            rbases = [
                x.strip().rstrip("/")
                for x in getattr(a, "mk_replay_router_bases", "").split(",")
                if x.strip()
            ] or bases
            for base in rbases:
                try:
                    res = ex.collective_rpc(router_rpc, timeout=3600, args=(base,))
                except Exception as e:  # noqa: BLE001
                    res = [{"error": repr(e)[:1000]}]
                rec = {"base": base, "router": [r for r in res if not r.get("skipped")]}
                results.append(rec)
                print(f"[glm52] router {base}: {json.dumps(rec)[:4000]}", flush=True)  # noqa: T201
                with open(os.path.join(a.out_dir, "mk_replay.json"), "w") as f:
                    json.dump(results, f, indent=1)
        # Stock's own modes over the step (TPU_MK_CHAIN_RUNS), on every
        # replayed capture; rank 0's tables go beside each.
        for (mode, chain, lst), base in [
            (run, b) for run in parse_chain_runs(envs.TPU_MK_CHAIN_RUNS) for b in bases
        ]:
            form = "chain" if chain else "tf"
            uri = f"{base}/chain-{mode}-{form}-L{lst[0]:02d}-{lst[-1]:02d}.npz"
            ts = time.time()
            try:
                res = ex.collective_rpc(
                    chain_rpc, timeout=14400, args=(base, lst, mode, chain, uri)
                )
            except Exception as e:  # noqa: BLE001
                import traceback

                traceback.print_exc()
                res = [{"error": repr(e)[:1000]}]
            rec = {
                "base": base,
                "chain_run": f"{mode}:{form}",
                "layers": lst,
                "wall_s": round(time.time() - ts, 1),
                "ranks": res,
            }
            results.append(rec)
            print(  # noqa: T201
                f"[glm52] chain {mode}:{form} L{lst[0]}-{lst[-1]}: "
                f"{json.dumps(rec)[:20000]}",
                flush=True,
            )
            with open(os.path.join(a.out_dir, "mk_replay.json"), "w") as f:
                json.dump(results, f, indent=1)
    finally:
        with contextlib.suppress(Exception):
            ex.shutdown()
    bad = [
        r
        for r in results
        for x in r.get("ranks", r.get("router", []))
        if "error" in x or x.get("errors")
    ]
    return {
        "mk_replay": results,
        "load_s": round(load_s, 1),
        "cases": [],
        **({"error": f"{len(bad)} replay(s) with errors"} if bad else {}),
    }
