# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Replays one backbone layer of a captured decode step (runner/mk_capture.py).

Runs on every rank of an engine-free worker group (vLLM's executor and
workers with the model loaded, no scheduler, KV cache manager or bucket
compiles), over collective_rpc: loads this rank's capture files, puts the
layer's KV pages into fresh cache tensors of the captured shape, rebuilds the
attention metadata and the padding mask, feeds the captured (hidden, residual)
pair to the served layer module and compares its outputs, and the sub-block
taps on the way, with the captured ones.
"""

from __future__ import annotations

import gc
import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any

import torch

from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.runner import mk_capture
from vllm_torchtpu.runner import mk_tables as MT

logger = init_logger(__name__)


def get_bytes(uri_or_path: str) -> bytes | None:
    """The object's bytes, or None when it does not exist."""
    if not uri_or_path.startswith("gs://"):
        if not os.path.exists(uri_or_path):
            return None
        with open(uri_or_path, "rb") as f:
            return f.read()
    bucket, _, obj = uri_or_path[5:].partition("/")
    url = (
        f"https://storage.googleapis.com/storage/v1/b/{bucket}/o/"
        f"{urllib.parse.quote(obj, safe='')}?alt=media"
    )
    last: Exception | None = None
    for attempt in range(6):
        try:
            req = urllib.request.Request(
                url, headers={"Authorization": f"Bearer {mk_capture._gcs_token()}"}
            )
            with urllib.request.urlopen(req, timeout=1800) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
            last = e
        except (urllib.error.URLError, OSError) as e:
            last = e
        time.sleep(min(30, 2**attempt))
    raise RuntimeError(f"read {uri_or_path} failed: {last!r}")


def load_rank(
    base: str,
    rank: int,
    taps_from: int | None = None,
    names: tuple[str, ...] = ("step", "kv", "taps"),
) -> dict:
    """This rank's capture: the JSON index and the step, taps and kv tensors
    (those of `names`). Taps come from rank `taps_from` when this rank wrote
    only their hashes."""
    from safetensors.torch import load  # pyrefly: ignore

    raw = get_bytes(f"{base}/rank{rank:02d}.json")
    if raw is None:
        raise FileNotFoundError(f"{base}/rank{rank:02d}.json")
    doc = json.loads(raw)
    out: dict[str, Any] = {"doc": doc}
    for name in names:
        data = get_bytes(f"{base}/rank{rank:02d}.{name}.safetensors")
        if data is None and name == "taps" and taps_from is not None:
            data = get_bytes(f"{base}/rank{taps_from:02d}.taps.safetensors")
            out["taps_rank"] = taps_from
        out[name] = load(data) if data is not None else {}
    out.setdefault("taps_rank", rank)
    return out


def _rebuild(skel: Any, tensors: dict, device: Any) -> Any:
    """Inverse of mk_capture.flatten for what a layer reads: tensors (to the
    device unless the field is a host copy), dataclasses, dicts and lists."""
    if isinstance(skel, dict):
        if "tensor" in skel:
            t = tensors[skel["tensor"]]
            return t if skel["tensor"].endswith("_cpu") else t.to(device)
        if skel.get("type") == "AttentionMetadata":
            from vllm_torchtpu.layers.core.attention_metadata import AttentionMetadata

            fields = {
                k: _rebuild(v, tensors, device) for k, v in skel.items() if k != "type"
            }
            late = {
                k: fields.pop(k)
                for k in ("query_start_loc_cpu", "seq_lens_cpu")
                if k in fields
            }
            md = AttentionMetadata(**fields)
            for k, v in late.items():
                setattr(md, k, v)
            return md
        return {k: _rebuild(v, tensors, device) for k, v in skel.items() if k != "type"}
    if isinstance(skel, list):
        return [_rebuild(v, tensors, device) for v in skel]
    return skel


def attn_metadata(rec: dict, device: Any, k: int = 0) -> dict:
    sfx = "" if k == 0 else f"/{k}"
    md = rec["doc"]["step"]["attn_metadata" + sfx]
    objs = [_rebuild(o, rec["step"], device) for o in md["objects"]]
    return {name: objs[i] for name, i in md["layer_to_object"].items()}


def restore_kv(layer: torch.nn.Module, li: int, rec: dict, device: Any) -> dict:
    """Fresh cache tensors of the captured shapes, holding the captured pages,
    bound to the layer's attention modules. Returns what was bound."""
    bound: dict[str, Any] = {}
    for role, m in mk_capture._attn_modules(layer):
        info = rec["doc"]["kv"].get(f"L{li:02d}/{role}")
        if not info or not info.get("tensors"):
            bound[role] = "no captured pages"
            continue
        made = []
        for t in info["tensors"]:
            dtype = getattr(torch, t["dtype"].replace("torch.", ""))
            cache = torch.zeros(t["shape"], dtype=dtype, device=device)
            view = cache.view(torch.uint8) if t["stored_dtype"] != t["dtype"] else cache
            ids = rec["kv"][t["key"] + "/page_ids"].to(torch.int64)
            pages = rec["kv"][t["key"] + "/pages"]
            view[ids.to(device)] = pages.to(device)
            made.append(cache)
        cur = m.kv_cache
        if isinstance(cur, list):
            m.kv_cache = made if len(made) > 1 else [made[0]] * max(1, len(cur))
        elif isinstance(cur, tuple):
            m.kv_cache = tuple(made)
        else:
            m.kv_cache = made[0] if len(made) == 1 else made
        bound[role] = [list(x.shape) for x in made]
    return bound


def errors(got: torch.Tensor, want: torch.Tensor) -> dict:
    """max/mean abs and rel error of got against want (float64)."""
    if not got.is_floating_point():
        eq = got == want
        rows = got.shape[0] if got.dim() else 1
        overlap = []
        for i in range(rows):
            a = set(got[i].tolist()) - {-1}
            b = set(want[i].tolist()) - {-1}
            overlap.append(len(a & b) / max(1, len(b)))
        return {
            "equal_frac": float(eq.float().mean()),
            "set_overlap_min": min(overlap),
            "set_overlap_mean": sum(overlap) / len(overlap),
        }
    g, w = got.double(), want.double()
    d = (g - w).abs()
    scale = w.abs()
    rms = float(w.pow(2).mean().sqrt())
    rel = d / scale.clamp_min(max(rms, 1e-30) * 1e-3)
    return {
        "max_abs": float(d.max()),
        "mean_abs": float(d.mean()),
        "max_rel": float(rel.max()),
        "mean_rel": float(rel.mean()),
        "rel_l2": float(
            d.pow(2).sum().sqrt() / max(float(w.pow(2).sum().sqrt()), 1e-30)
        ),
        "ref_rms": rms,
        "bitwise_equal": bool(torch.equal(got, want)),
    }


def replay_layer(
    runner: Any,
    base: str,
    li: int,
    reps: int = 2,
    modes: tuple[str, ...] = ("eager", "compiled"),
) -> dict:
    """Runs layer `li` on the captured inputs of the capture at `base`; one
    result dict for this rank."""
    from vllm.distributed.parallel_state import get_world_group
    from vllm.forward_context import set_forward_context

    from vllm_torchtpu.layers.adapter import token_padding
    from vllm_torchtpu.models.vllm.vllm_model_wrapper_context import (
        set_vllm_model_wrapper_context,
    )

    t0 = time.time()
    rank = int(get_world_group().rank)
    device = runner.device
    rec = load_rank(base, rank, taps_from=0 if rank < 8 else 8)
    out: dict[str, Any] = {
        "rank": rank,
        "base": base,
        "layer": li,
        "taps_rank": rec["taps_rank"],
        "load_s": round(time.time() - t0, 1),
    }
    model = runner.model
    backbone = mk_capture.find_backbone(model)
    layer = backbone.layers[li]
    tag = f"L{li:02d}"
    taps = rec["taps"]
    n = int(rec["doc"]["step"]["num_tokens"])
    positions = rec["step"]["fwd0/in/positions"].to(device)
    h_in = taps[f"{tag}/h_in"].to(device)
    r_in = taps[f"{tag}/r_in"].to(device) if f"{tag}/r_in" in taps else None
    nxt = f"L{li + 1:02d}"
    want_h = taps.get(f"{nxt}/h_in", taps.get(f"{tag}/h_out"))
    want_r = taps.get(f"{nxt}/r_in", taps.get(f"{tag}/r_out"))
    out["kv"] = restore_kv(layer, li, rec, device)
    md = attn_metadata(rec, device)
    fc = rec["doc"]["step"].get("forward_context") or {}
    slots = _rebuild(fc.get("slot_mapping"), rec["step"], device)
    fc_kwargs = {"slot_mapping": slots} if isinstance(slots, dict) and slots else {}
    ps = token_padding._padding_state
    tp = rec["doc"]["step"].get("token_padding")
    if ps is not None and tp is not None:
        ps.local_padding_mask.copy_(rec["step"]["token_padding/mask"].to(device))
        ps._written = tuple(tp["written"]) if tp.get("written") else None
    # The shared top-k table, as a skip_topk layer finds it: the rows the
    # last full indexer layer wrote this step.
    full = [
        int(s.split("/")[0][1:])
        for s in taps
        if s.endswith("/sel") and int(s.split("/")[0][1:]) < li
    ]
    buf = None
    for m in layer.modules():
        b = getattr(m, "topk_indices_buffer", None)
        if isinstance(b, torch.Tensor):
            buf = b
            break
    if buf is not None and full:
        sel = taps[f"L{max(full):02d}/sel"].to(device)
        buf[: sel.shape[0]].copy_(sel.to(buf.dtype))
        out["shared_topk_from"] = max(full)
    # This layer's sub-block taps, compared below.
    mk_capture.ensure_rows_op()
    mk_capture._patch_classes()
    specs = [
        s
        for s in mk_capture.plan_taps(model, runner.model_config.dtype)
        if s.name.startswith(tag + "/")
    ]
    mk_capture.attach_taps(specs, int(runner.max_num_tokens), device)

    def run_once(fn):
        with (
            set_forward_context(md, runner.vllm_config, num_tokens=n, **fc_kwargs),
            set_vllm_model_wrapper_context(
                mesh=runner.mesh, vllm_config=runner.vllm_config
            ),
            torch.no_grad(),
        ):
            h, r = fn(positions, h_in, r_in)
        return (h.to("cpu"), r.to("cpu"), mk_capture.read_taps(specs, n))

    def eager(p, h, r):
        return layer(p, h, r, None)

    fns = {"eager": eager}
    if "compiled" in modes:
        fns["compiled"] = torch.compile(
            eager, backend="tpu", fullgraph=True, dynamic=False
        )
    runs: dict[str, list] = {}
    for mode in modes:
        runs[mode] = []
        for i in range(reps):
            ts = time.time()
            try:
                runs[mode].append(run_once(fns[mode]))
                out.setdefault("run_s", {})[f"{mode}{i}"] = round(time.time() - ts, 1)
            except Exception as e:  # noqa: BLE001
                logger.exception("mk_replay: %s run %d", mode, i)
                out.setdefault("errors", {})[f"{mode}{i}"] = repr(e)[:800]
                break
    res: dict[str, Any] = {}
    for mode, rs in runs.items():
        for i, (h, r, tp_) in enumerate(rs):
            key = f"{mode}{i}"
            res[key] = {"h_out": errors(h, want_h), "r_out": errors(r, want_r)}
            for name, t in tp_.items():
                if name in taps:
                    res[key][name.split("/")[1]] = errors(t, taps[name])
    # Run-to-run spread of the replay itself: repeat against the first run,
    # and eager against compiled.
    spread = {}
    for mode, rs in runs.items():
        if len(rs) > 1:
            spread[f"{mode}1_vs_{mode}0"] = {
                "h_out": errors(rs[1][0], rs[0][0]),
                "r_out": errors(rs[1][1], rs[0][1]),
            }
    if runs.get("eager") and runs.get("compiled"):
        e0, c0 = runs["eager"][0], runs["compiled"][0]
        spread["compiled0_vs_eager0"] = {
            "h_out": errors(c0[0], e0[0]),
            "r_out": errors(c0[1], e0[1]),
        }
        for name in c0[2]:
            spread["compiled0_vs_eager0"][name.split("/")[1]] = errors(
                c0[2][name], e0[2][name]
            )
    out.update(
        vs_capture=res,
        spread=spread,
        seconds=round(time.time() - t0, 1),
        tokens=n,
        taps=[s.name for s in specs],
    )
    mk_capture.detach_taps(specs)
    return out


def replay_router(runner: Any, base: str, write_ranks: tuple[int, ...] = (0,)) -> dict:
    """Router logits and picks of every MoE layer, from the capture's MoE
    inputs (L<i>/mlp_in) through the served gate, compiled on its own; the
    picks follow moe_tp_decode._route (top-k of sigmoid scores plus the
    correction bias, weights renormalized). Written by `write_ranks` to
    <base>/derived-router-rank<r>.safetensors."""
    from safetensors.torch import save  # pyrefly: ignore
    from vllm.distributed.parallel_state import get_world_group

    t0 = time.time()
    rank = int(get_world_group().rank)
    if rank not in write_ranks:
        return {"rank": rank, "skipped": True}
    device = runner.device
    # (the MoE inputs only: a capture's kv file runs to ~10 GB, which the host
    # holding the loaded model has no room for)
    rec = load_rank(base, rank, taps_from=0, names=("taps",))
    backbone = mk_capture.find_backbone(runner.model)
    torch._dynamo.config.cache_size_limit = max(
        256, torch._dynamo.config.cache_size_limit
    )

    def gate_call(gate, x):
        out = gate(x)
        return out[0] if isinstance(out, tuple) else out

    compiled = torch.compile(gate_call, backend="tpu", fullgraph=True, dynamic=False)
    out: dict[str, torch.Tensor] = {}
    layers = []
    for li, layer in enumerate(backbone.layers):
        mlp: Any = getattr(layer, "mlp", None)
        gate = getattr(mlp, "gate", None)
        x = rec["taps"].get(f"L{li:02d}/mlp_in")
        if gate is None or x is None:
            continue
        top_k = int(mlp.experts.top_k) if hasattr(mlp.experts, "top_k") else 8
        with torch.no_grad():
            logits = compiled(gate, x.to(device)).float()
            scores = torch.sigmoid(logits)
            bias = gate.e_score_correction_bias
            ids = torch.topk(scores + bias.float()[None, :], top_k, dim=-1).indices
            w = torch.gather(scores, 1, ids)
            w = w / w.sum(-1, keepdim=True).clamp_min(1e-20)
        tag = f"L{li:02d}"
        out[f"{tag}/router_logits"] = logits.cpu().contiguous()
        out[f"{tag}/topk_ids"] = ids.to(torch.int32).cpu().contiguous()
        out[f"{tag}/topk_weights"] = w.cpu().contiguous()
        out[f"{tag}/e_score_correction_bias"] = bias.float().cpu().contiguous()
        layers.append(li)
    uri = f"{base}/derived-router-rank{rank:02d}.safetensors"
    where = mk_capture._put(uri, save(out))
    return {
        "rank": rank,
        "layers": layers,
        "uri": where,
        "seconds": round(time.time() - t0, 1),
    }


def _read_range(uri: str, start: int, end: int) -> bytes:
    """Bytes [start, end) of a gs:// object or a local file."""
    if not uri.startswith("gs://"):
        with open(uri, "rb") as f:
            f.seek(start)
            return f.read(end - start)
    bucket, _, obj = uri[5:].partition("/")
    url = (
        f"https://storage.googleapis.com/storage/v1/b/{bucket}/o/"
        f"{urllib.parse.quote(obj, safe='')}?alt=media"
    )
    last: Exception | None = None
    for attempt in range(6):
        try:
            req = urllib.request.Request(
                url,
                headers={
                    "Authorization": f"Bearer {mk_capture._gcs_token()}",
                    "Range": f"bytes={start}-{end - 1}",
                },
            )
            with urllib.request.urlopen(req, timeout=1800) as r:
                data = r.read()
            if len(data) == end - start:
                return data
            last = RuntimeError(f"short read {len(data)} of {end - start}")
        except (urllib.error.URLError, OSError) as e:
            last = e
        time.sleep(min(30, 2**attempt))
    raise RuntimeError(f"read {uri} [{start}, {end}) failed: {last!r}")


class _RemoteST:
    """A safetensors file read tensor by tensor through byte ranges (a
    capture's KV file runs to tens of GB a rank, past a host's disk and
    memory to spare)."""

    DT = {
        "BF16": torch.bfloat16,
        "F16": torch.float16,
        "F32": torch.float32,
        "F64": torch.float64,
        "I64": torch.int64,
        "I32": torch.int32,
        "I16": torch.int16,
        "I8": torch.int8,
        "U8": torch.uint8,
        "BOOL": torch.bool,
        "F8_E4M3": torch.float8_e4m3fn,
        "F8_E5M2": torch.float8_e5m2,
        "U16": torch.uint16,
        "U32": torch.uint32,
        "U64": torch.uint64,
    }

    def __init__(self, uri: str):
        import struct

        self.uri = uri
        n = struct.unpack("<Q", _read_range(uri, 0, 8))[0]
        self.head = json.loads(_read_range(uri, 8, 8 + n))
        self.head.pop("__metadata__", None)
        self.base = 8 + n

    def get_tensor(self, key: str) -> torch.Tensor:
        h = self.head[key]
        a, b = h["data_offsets"]
        raw = bytearray(_read_range(self.uri, self.base + a, self.base + b))
        t = (
            torch.frombuffer(raw, dtype=torch.uint8)
            if b > a
            else torch.zeros(0, dtype=torch.uint8)
        )
        return t.view(self.DT[h["dtype"]]).reshape(h["shape"])


def _member_kv(base: str, rank: int, world: int) -> tuple[dict, Any, int]:
    """The KV pages this rank reads: the file of the first rank of its DCP
    member (rank % dcp) that wrote pages (a capture may write KV from one
    member's ranks only). Returns that rank's index, a reader of its file and
    the rank."""
    doc0 = json.loads(get_bytes(f"{base}/rank00.json") or b"{}")
    dcps = {int(v["dcp_size"]) for v in doc0.get("kv", {}).values() if "dcp_size" in v}
    dcp = dcps.pop() if len(dcps) == 1 else 1
    for r in range(rank % dcp, world, dcp):
        raw = get_bytes(f"{base}/rank{r:02d}.json")
        doc = json.loads(raw) if raw else {}
        if any(v.get("tensors") for v in doc.get("kv", {}).values()):
            return doc, _RemoteST(f"{base}/rank{r:02d}.kv.safetensors"), r
    raise FileNotFoundError(f"no KV file of DCP member {rank % dcp} in {base}")


def _admit_sparse_mla(runner: Any, m: Any, num_blocks: int) -> None:
    """What KV-cache allocation does for a sparse MLA layer before any trace:
    its (nope, rope) cache specs and the masked-dense admission."""
    from vllm_torchtpu.kernels.mla import dispatch as mla_dispatch
    from vllm_torchtpu.layers.adapter.attention import PallasMLAttentionBackend

    spec = m.get_kv_cache_spec(runner.vllm_config)
    specs = PallasMLAttentionBackend.get_sparse_kv_cache_specs(
        num_blocks, spec.block_size, spec.head_size, spec.dtype
    )
    mla_dispatch.admit_layer(runner, m, specs, spec.block_size)
    m.mla_kv_spec = specs


def _bind_kv(
    layer: torch.nn.Module, li: int, doc: dict, kvf: Any, device: Any, runner: Any
) -> list:
    """restore_kv from a member's index and its KV file's reader (one layer's
    pages read), the sparse MLA layers admitted as allocation admits them;
    returns (module, previous kv_cache) pairs to put back."""
    undo = []
    for role, m in mk_capture._attn_modules(layer):
        info = doc["kv"].get(f"L{li:02d}/{role}")
        if not info or not info.get("tensors"):
            continue
        if getattr(m, "use_sparse", False) and not hasattr(m, "mla_kv_spec"):
            _admit_sparse_mla(runner, m, int(info["tensors"][0]["shape"][0]))
        made = []
        for t in info["tensors"]:
            dtype = getattr(torch, t["dtype"].replace("torch.", ""))
            cache = torch.zeros(t["shape"], dtype=dtype, device=device)
            view = cache.view(torch.uint8) if t["stored_dtype"] != t["dtype"] else cache
            ids = kvf.get_tensor(t["key"] + "/page_ids").to(torch.int64)
            pages = kvf.get_tensor(t["key"] + "/pages")
            view[ids.to(device)] = pages.to(device)
            made.append(cache)
        cur = m.kv_cache
        undo.append((m, cur))
        if isinstance(cur, list):
            m.kv_cache = made if len(made) > 1 else [made[0]] * max(1, len(cur))
        elif isinstance(cur, tuple):
            m.kv_cache = tuple(made)
        else:
            m.kv_cache = made[0] if len(made) == 1 else made
    return undo


def _rss_gb() -> float:
    """This process's resident memory in GB (0 where /proc is not there)."""
    try:
        with open("/proc/self/statm") as f:
            return int(f.read().split()[1]) * os.sysconf("SC_PAGE_SIZE") / 1e9
    except OSError:
        return 0.0


def _own_slots(step: dict, rows: int, member: int, dcp: int, num_pages: int) -> list:
    """(row, page, offset) of each live row whose KV slot is on DCP member `member`:
    positions interleave 4 at a time over the `dcp` members, a member's local
    slot is (p // (4 * dcp)) * 4 + p % 4, its page the request's block-table
    entry (mod the cache's pages) for local_slot // 256. A row on the null
    block (mk_tables.NULL_PAGE) writes nothing, as the engine's writer lays it."""
    pos = step["fwd0/in/positions"].to(torch.int64).tolist()
    seq = step["attn_md/0/seq_lens"]
    bt = step["attn_md/0/block_tables"].to(torch.int64).reshape(seq.shape[0], -1)
    cycle = 4 * dcp
    out = []
    for row in range(rows):
        p = int(pos[row])
        if (p // 4) % dcp != member:
            continue
        ls = (p // cycle) * 4 + p % 4
        pg = int(bt[row // 4, ls // 256]) % num_pages
        if pg != MT.NULL_PAGE:
            out.append((row, pg, ls % 256))
    return out


def _e4m3_steps(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Per element, how many e4m3 codes apart two byte tensors are (sign and
    magnitude as an ordinal line through zero)."""

    def ordinal(x):
        x = x.to(torch.int32)
        mag = x & 0x7F
        return torch.where(x >= 0x80, -mag, mag)

    return (ordinal(a) - ordinal(b)).abs()


def _live_requests(qsl: torch.Tensor, rows_a_req: int = 4) -> int:
    """The leading requests of query_start_loc with `rows_a_req` rows each (a
    step padded to its bucket carries entries of no rows past them)."""
    d = (qsl[1:] - qsl[:-1]).tolist()
    n = 0
    while n < len(d) and d[n] == rows_a_req:
        n += 1
    return n


def _req_rel(got: torch.Tensor, want: torch.Tensor, reqs: int, q: int = 4) -> list:
    """Each live request's relative L2 over its q rows (float64)."""
    g, w = got[: reqs * q].double(), want[: reqs * q].double()
    out = []
    for i in range(reqs):
        a, b = g[i * q : (i + 1) * q], w[i * q : (i + 1) * q]
        out.append(
            float(
                (a - b).pow(2).sum().sqrt() / max(float(b.pow(2).sum().sqrt()), 1e-30)
            )
        )
    return out


def _sel_overlap(got: torch.Tensor, want: torch.Tensor, rows: int) -> list:
    """Each row's set overlap of `got`'s indices with `want`'s (-1 is no index)."""
    out = []
    for i in range(rows):
        a = set(got[i].tolist()) - {-1}
        b = set(want[i].tolist()) - {-1}
        out.append(len(a & b) / max(1, len(b)))
    return out


def replay_chain(
    runner: Any,
    base: str,
    layers: list[int],
    mode: str = "eager",
    chain: bool = True,
    out_uri: str | None = None,
) -> dict:
    """Runs the captured step's layers in order through the served layer
    modules in `mode` ("eager" or "compiled"). `chain`: each layer takes the
    previous layer's outputs (layer 0 the captured input), the skip-topk
    layers the last full layer's own selection, and the model's final norm
    runs on the last layer's pair: stock's step in that mode from the step's
    input. Otherwise each layer takes its captured input pair and the captured
    selection (one-layer samples). Every layer reads its captured KV pages
    (after the step, so its own rows are rewritten by the run). Compared with
    the capture: each layer's output pair, each live request's rel L2 of the
    residual sum h + r, each full layer's selection overlap by row, and the
    normed exit. Rank 0 writes the per-request table and the exit rows to
    `out_uri` (npz)."""
    import io

    import numpy as np
    from vllm.distributed.parallel_state import get_world_group
    from vllm.forward_context import set_forward_context

    from vllm_torchtpu.layers.adapter import token_padding
    from vllm_torchtpu.models.vllm.vllm_model_wrapper_context import (
        set_vllm_model_wrapper_context,
    )

    t0 = time.time()
    wg = get_world_group()
    rank, world = int(wg.rank), int(wg.world_size)
    device = runner.device
    rec = load_rank(base, rank, taps_from=0 if rank < 8 else 8, names=("step", "taps"))
    kdoc, kvf, krank = _member_kv(base, rank, world)
    out: dict[str, Any] = {
        "rank": rank,
        "base": base,
        "mode": mode,
        "chain": chain,
        "kv_rank": krank,
        "load_s": round(time.time() - t0, 1),
    }
    model = runner.model
    backbone = mk_capture.find_backbone(model)
    taps = rec["taps"]
    step = rec["step"]
    n = int(rec["doc"]["step"]["num_tokens"])
    reqs = _live_requests(step["attn_md/0/query_start_loc"].to(torch.int64))
    rows = 4 * reqs
    out.update(tokens=n, live_requests=reqs)
    positions = step["fwd0/in/positions"].to(device)
    md = attn_metadata(rec, device)
    fc = rec["doc"]["step"].get("forward_context") or {}
    slots = _rebuild(fc.get("slot_mapping"), step, device)
    fc_kwargs = {"slot_mapping": slots} if isinstance(slots, dict) and slots else {}
    ps = token_padding._padding_state
    tpad = rec["doc"]["step"].get("token_padding")
    if ps is not None and tpad is not None:
        ps.local_padding_mask.copy_(step["token_padding/mask"].to(device))
        ps._written = tuple(tpad["written"]) if tpad.get("written") else None
    mk_capture.ensure_rows_op()
    mk_capture._patch_classes()
    specs_all = mk_capture.plan_taps(model, runner.model_config.dtype)
    buf = None
    for m in model.modules():
        b = getattr(m, "topk_indices_buffer", None)
        if isinstance(b, torch.Tensor):
            buf = b
            break
    torch._dynamo.config.cache_size_limit = max(
        512, torch._dynamo.config.cache_size_limit
    )
    full = sorted(int(s.split("/")[0][1:]) for s in taps if s.endswith("/sel"))
    # (the live rows this rank's DCP member writes, for the written-row statistic:
    # the step's own KV rows in the layer's nope cache before and after the run)
    own = None
    try:
        dcps = {
            int(v["dcp_size"]) for v in kdoc.get("kv", {}).values() if "dcp_size" in v
        }
        info0 = next(
            v
            for v in kdoc["kv"].values()
            if v.get("tensors") and "/mla" in v["tensors"][0]["key"]
        )
        if len(dcps) == 1:
            dcp = dcps.pop()
            own = _own_slots(
                step, rows, rank % dcp, dcp, int(info0["tensors"][0]["shape"][0])
            )
    except (StopIteration, KeyError, ValueError):
        own = None
    h = taps["L00/h_in"].to(device) if 0 in layers else None
    r = None
    own_sel = None
    per_layer = []
    rel_rows = []
    kept: dict[str, Any] = {}
    for li in layers:
        tag = f"L{li:02d}"
        layer = backbone.layers[li]
        if not chain or h is None:
            h = taps[f"{tag}/h_in"].to(device)
            r = taps[f"{tag}/r_in"].to(device) if f"{tag}/r_in" in taps else None
        if buf is not None and li not in full:
            prev = [f for f in full if f < li]
            if chain and own_sel is not None:
                buf[: own_sel.shape[0]].copy_(own_sel.to(buf.dtype))
            elif prev:
                sel = taps[f"L{max(prev):02d}/sel"].to(device)
                buf[: sel.shape[0]].copy_(sel.to(buf.dtype))
        undo = _bind_kv(layer, li, kdoc, kvf, device, runner)
        own_before = None
        pg = of = None
        mla = [m for role, m in mk_capture._attn_modules(layer) if role == "mla"]
        if mla and own is not None:
            kc = mla[0].kv_cache
            nope = kc[0] if isinstance(kc, (list, tuple)) else kc
            if own:
                pg = torch.tensor([x[1] for x in own], device=nope.device)
                of = torch.tensor([x[2] for x in own], device=nope.device)
                own_before = nope[pg, of].contiguous().view(torch.uint8).to("cpu")
        specs = [s for s in specs_all if s.name.startswith(tag + "/")]
        mk_capture.attach_taps(specs, int(runner.max_num_tokens), device)

        def fwd(p, hh, rr, _layer=layer):
            return _layer(p, hh, rr, None)

        fn = (
            torch.compile(fwd, backend="tpu", fullgraph=True, dynamic=False)
            if mode == "compiled"
            else fwd
        )
        ts = time.time()
        with (
            set_forward_context(md, runner.vllm_config, num_tokens=n, **fc_kwargs),
            set_vllm_model_wrapper_context(
                mesh=runner.mesh, vllm_config=runner.vllm_config
            ),
            torch.no_grad(),
        ):
            h2, r2 = fwd(positions, h, r) if fn is fwd else fn(positions, h, r)
        got_taps = mk_capture.read_taps(specs, n)
        run_s = time.time() - ts
        mk_capture.detach_taps(specs)
        written = None
        if own_before is not None and own is not None and pg is not None:
            kc = mla[0].kv_cache
            nope = kc[0] if isinstance(kc, (list, tuple)) else kc
            after = nope[pg, of].contiguous().view(torch.uint8).to("cpu")
            stp = _e4m3_steps(after, own_before)
            written = {
                "rows": [x[0] for x in own],
                "over_one_step": (stp > 1).sum(dim=1).tolist(),
                "max_steps": stp.max(dim=1).values.tolist(),
            }
        for m, cur in undo:
            m.kv_cache = cur
        nxt = f"L{li + 1:02d}"
        want_h = taps.get(f"{nxt}/h_in", taps.get(f"{tag}/h_out"))
        want_r = taps.get(f"{nxt}/r_in", taps.get(f"{tag}/r_out"))
        hc, rc = h2.to("cpu"), r2.to("cpu")
        lrec: dict[str, Any] = {
            "layer": li,
            "run_s": round(run_s, 2),
            "h_out": errors(hc, want_h),
            "r_out": errors(rc, want_r),
        }
        req_rel = _req_rel(
            hc.float() + rc.float(), want_h.float() + want_r.float(), reqs
        )
        lrec["req_rel"] = [round(x, 6) for x in req_rel]
        rel_rows.append(req_rel)
        if not chain and rank == 0:
            # (one-layer samples: each layer's output pair on the live rows, for a read
            # against an oracle on the host)
            kept[f"h_L{li:02d}"] = hc[:rows].contiguous().view(torch.int16).numpy()
            kept[f"r_L{li:02d}"] = rc[:rows].contiguous().view(torch.int16).numpy()
        if f"{tag}/sel" in got_taps and f"{tag}/sel" in taps:
            ov = _sel_overlap(got_taps[f"{tag}/sel"], taps[f"{tag}/sel"], rows)
            lrec["sel_overlap"] = {
                "min": min(ov),
                "mean": sum(ov) / len(ov),
                "rows": [round(x, 5) for x in ov],
            }
            own_sel = got_taps[f"{tag}/sel"].to(device)
        if written is not None:
            lrec["written_nope"] = written
        per_layer.append(lrec)
        h, r = h2, r2
        # (a layer's pages, cache tensors and taps are dropped before the next
        # layer's are read: the host holding the engine has little to spare)
        del undo, got_taps, hc, rc
        gc.collect()
        if rank == 0 and li % 8 == 0:
            logger.info(
                "mk_replay chain: layer %d done, host rss %.1f GB", li, _rss_gb()
            )
    exit_rec: dict[str, Any] | None = None
    if chain and layers and layers[-1] == len(backbone.layers) - 1 and h is not None:
        hl, rl = h, (r if r is not None else torch.zeros_like(h))
        with (
            set_forward_context(md, runner.vllm_config, num_tokens=n, **fc_kwargs),
            set_vllm_model_wrapper_context(
                mesh=runner.mesh, vllm_config=runner.vllm_config
            ),
            torch.no_grad(),
        ):
            normed = backbone.norm(hl, rl)
        normed = (normed[0] if isinstance(normed, tuple) else normed).to("cpu")
        ref = step.get("fwd0/out/0")
        if ref is not None:
            exit_rec = errors(normed[:rows], ref[:rows])
            exit_rec["req_rel"] = [
                round(x, 6) for x in _req_rel(normed.float(), ref.float(), reqs)
            ]
        if rank == 0 and out_uri:
            bio = io.BytesIO()
            np.savez(
                bio,
                normed=normed[:rows].contiguous().view(torch.int16).numpy(),
                h=hl[:rows].to("cpu").contiguous().view(torch.int16).numpy(),
                r=rl[:rows].to("cpu").contiguous().view(torch.int16).numpy(),
                req_rel=np.asarray(rel_rows, np.float64),
                layers=np.asarray(layers, np.int32),
            )
            out["out_uri"] = mk_capture._put(out_uri, bio.getvalue())
    elif rank == 0 and out_uri:
        bio = io.BytesIO()
        np.savez(
            bio,
            req_rel=np.asarray(rel_rows, np.float64),
            layers=np.asarray(layers, np.int32),
            **kept,
        )
        out["out_uri"] = mk_capture._put(out_uri, bio.getvalue())
    out.update(layers=per_layer, exit=exit_rec, seconds=round(time.time() - t0, 1))
    return out
