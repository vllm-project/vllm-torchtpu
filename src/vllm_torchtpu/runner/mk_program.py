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
"""The composed decode program as the decode megakernel adapter's op
(TPU_MK_ENGINE_OP=program).

The op is one Pallas kernel over the 78 decoder layers of a verify step,
built in the engine from a pinned snapshot of serving-roofline
(`bottomup.compose.mk_serve.Serve`) and called as one custom op over the TP
group. Its inputs, by role (`Serve.role`):

- the KV pools: every layer's latent and rotary tensors, the engine's own,
  donated and written in place;
- the routed experts: every MoE layer's w13 and w2 and their scales, the
  engine's own;
- the other weights: copies laid once at bind from the engine's tensors by
  the program's operand rules, the fold's o_proj of the rank's DCP group read
  from a precomputed file (`TPU_MK_PROGRAM_OPROJ`);
- the step's rows: this rank's row share of the residual and the carried
  gather of every row, both from the stock embedding;
- the step's tables and operands that change with the step (page write,
  index tiles and pages, request counts, rotary trig, the grid plan's page
  table), filled on the device from the engine's attention metadata
  (`fill`), and the rank's other tables, laid once at bind;
- scratch buffers the kernel writes before it reads, allocated once.

The op returns the last layer's (hidden, residual) for the stock final norm.
"""

from __future__ import annotations

import ctypes
import gc
import hashlib
import importlib
import json
import os
import re
import sys
import threading
import time
from collections.abc import Callable, Sequence
from typing import Any

import torch

from vllm_torchtpu import mk_envs as envs
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.runner import mk_alias, mk_compose
from vllm_torchtpu.runner import mk_fill_kernel as MFK
from vllm_torchtpu.runner import mk_front as MF
from vllm_torchtpu.runner import mk_tables as MT
from vllm_torchtpu.runner import share_order as SO

logger = init_logger(__name__)

N_SCRATCH = 4
AXIS = "d"
# The context cap mk_serve.CutServe.fill_spec takes when the config names
# none (its mk_ctx_cap).
BUILDER_CTX_CAP = 131072
# The rotary table's name in the buckets' shared lays (lay_rotary); operand
# names never start with "@".
ROTARY_KEY = "@rotary"
# Step tables `fill` lays every step that the builder's mk_serve.STEP_TABLE
# does not name, so its static_tables holds them at the build's contexts: the
# DSA second round's scalars (decode_mla.dsa_tables "dsa2": the member, the
# group and the share's rows, which bound the round's walk and the rows it
# takes in).
WRAPPER_STEP_TABLE = re.compile(r"^dsa2_.+_scal$")
# The packed tables' operands the call lays (bottomup tabpack): the step pack,
# laid every call from the fill's step tables, and the float32 pack.
STEP_PACK = "tabpack:d"
FLOAT_PACK = "tabpack:f"


# The deals of a step's requests over the index shares this wrapper's fill
# lays (mk_tables.ShareScan), by the name the builder records in the export's
# sidecar (serving-roofline bottomup/compose/share_order.py RULES). A bucket's
# fill lays the rule its fill spec names ("share_rule", absent under
# "scan_tiles"), and its bind takes only a key recording that rule.
SHARE_RULES = SO.RULES


def adapter_rule(spec: dict | None) -> str | None:
    """The deal this wrapper's fill lays for the step of fill spec `spec`:
    its "share_rule" (default "scan_tiles") where an index kind splits its
    requests over share ranks, else None."""
    sc = MT.share_scan(spec) if spec is not None else None
    return None if sc is None else sc.rule


def check_share_rule(rule: dict | None, spec: dict | None, rows: int) -> None:
    """Refuses a step whose builder deals its requests over the index shares
    by a rule this wrapper does not implement or its fill does not lay, or
    counts scan tiles at another kg than the fill spec. `rule`: the builder's
    record (CutServe.share_rule: {"rule", "kg"}, under "group_extent" also
    "group" and "readers"; None where no kind splits its index's requests
    over share ranks); `spec`: the op's fill spec."""
    sc = MT.share_scan(spec) if spec is not None else None
    if rule is None:
        if sc is not None:
            raise ValueError(
                f"cut step b{rows}: the builder records no share order, yet its "
                f"index splits requests over share ranks (ireq {sc.ireq})"
            )
        return
    if rule.get("rule") not in SHARE_RULES:
        raise ValueError(
            f"cut step b{rows}: the builder orders requests over the index "
            f"shares by {rule.get('rule')!r}; this wrapper lays {list(SHARE_RULES)}"
        )
    if sc is None or int(rule["kg"]) != sc.kg:
        raise ValueError(
            f"cut step b{rows}: the builder counts scan tiles at kg "
            f"{rule['kg']}, the fill spec at "
            f"{'no split' if sc is None else sc.kg}"
        )
    if rule["rule"] != sc.rule:
        raise ValueError(
            f"cut step b{rows}: the builder records share rule {rule['rule']!r}, "
            f"the fill spec lays {sc.rule!r}"
        )
    if rule["rule"] == SO.RULE_GROUPS:
        if int(rule.get("group", 0)) != SO.GROUP_REQS:
            raise ValueError(
                f"cut step b{rows}: the builder's deal pairs {rule.get('group')} "
                f"requests an 8-row group, this wrapper's {SO.GROUP_REQS}"
            )
        if not isinstance(rule.get("readers"), dict):
            raise ValueError(
                f"cut step b{rows}: the builder records no readers of the share "
                "bounds (share_rule['readers'])"
            )


def share_positions(sv, spec: dict, ranks: int) -> dict[str, list[int]]:
    """Each split index kind's share on every one of the step's `ranks` (the
    fill spec's share_pos), {} where no kind splits its requests over share
    ranks. Under "group_extent" every rank's share is one of the deal's
    shares."""
    sc = MT.share_scan(spec)
    if sc is None:
        return {}
    split = [
        c
        for c, d in spec["dsa"].items()
        if d.get("picks") and int(d["ireq"]) < int(spec["reqs"])
    ]
    specs = [sv.fill_spec(r) for r in range(ranks)]
    out = {c: [int(f["dsa"][c]["share_pos"]) for f in specs] for c in split}
    if sc.rule != SO.RULE:
        for c, ps in out.items():
            if sorted(set(ps)) != list(range(sc.shares)):
                raise ValueError(
                    f"{c}: the ranks' shares {sorted(set(ps))} are not the "
                    f"deal's {sc.shares} shares"
                )
    return out


def builder_share_words():
    """The builder's rule for what each share reader takes under a deal
    (serving-roofline bottomup/compose/decode_mla.py share_words)."""
    return importlib.import_module("bottomup.compose.decode_mla").share_words


def builder_share_order_file() -> str:
    """The program root's rule file (serving-roofline
    bottomup/compose/share_order.py, as the build imports it)."""
    path = importlib.import_module("bottomup.compose.share_order").__file__
    assert path is not None
    return path


def check_share_order_file(rows: int, rank: int) -> dict:
    """Refuses a "group_extent" step whose builder deals by another rule
    file than this wrapper's (runner/share_order.py against the program
    root's, byte for byte): the host's deal and the build's are then one
    implementation. Logs SHARE_ORDER sha256 read (the root's) / expected
    (this wrapper's) on rank 0."""
    with open(SO.__file__, "rb") as f:
        want = hashlib.sha256(f.read()).hexdigest()
    with open(builder_share_order_file(), "rb") as f:
        got = hashlib.sha256(f.read()).hexdigest()
    line = f"SHARE_ORDER sha256 read {got} expected {want}"
    if rank == 0:
        logger.info("cut step b%d: %s", rows, line)
    if got != want:
        raise ValueError(
            f"cut step b{rows}: the program root deals by another share_order.py "
            f"than this wrapper's ({line})"
        )
    return {"read": got, "expected": want}


# The decode prologue's arithmetic forms (the input norm, the fp8 wire and the
# dot of the q_a, latent and rotary key projections), by the name a key
# records: "fused_norm_qkva" is kernels/fused_norm_qkva.py's bf16 x fp8 dot
# accumulated at f32; "xla" is the XLA path's e4m3 x e4m3 product. Stock runs
# the fused one where layers/adapter/rmsnorm.py _norm_qkva_applies holds: the
# input norm takes a residual, TPU_FUSED_ADD_RMSNORM and TPU_FUSED_NORM_QKVA
# armed it (tpu_runner, target model only) and the step has at most its
# MAX_ROWS rows. vLLM calls the norm without a residual at the model's first
# decoder layer and in an MTP block, so a key records the form by layer:
# "first" (the main pass's first layer), "rest" (its later layers) and "draft"
# (an MTP block).
PROLOGUE_FORMS = ("fused_norm_qkva", "xla")
PROLOGUE_LAYERS = ("first", "rest", "draft")


def engine_form(rows: int) -> dict:
    """Gives the decode prologue form stock runs by layer at a bucket of `rows`
    under this process's env, as a key records it."""
    from vllm_torchtpu.kernels import fused_norm_qkva as FNQ

    fused = envs.TPU_FUSED_ADD_RMSNORM and envs.TPU_FUSED_NORM_QKVA
    rest = PROLOGUE_FORMS[0 if fused and rows <= FNQ.MAX_ROWS else 1]
    return {"prologue": {"first": "xla", "rest": rest, "draft": "xla"}}


def builder_form(rows: int) -> dict | None:
    """Gives the decode prologue form the builder's step takes by layer at
    `rows`, or None from a builder that does not name it (serving-roofline
    bottomup/compose/mla.py latent_held; a line without it takes the XLA
    path's product everywhere). A latent_held without `residual` takes one
    form at every layer."""
    import inspect

    mla = importlib.import_module("bottomup.compose.mla")
    held = getattr(mla, "latent_held", None)
    if held is None:
        return None

    def name(h: str) -> str:
        return PROLOGUE_FORMS[0 if h == "bf16" else 1]

    if "residual" in inspect.signature(held).parameters:
        first, rest = held(rows, residual=False), held(rows, residual=True)
    else:
        first = rest = held(rows)
    return {
        "prologue": {"first": name(first), "rest": name(rest), "draft": name(first)}
    }


def check_form(form: dict | None, name: str, rows: int) -> str:
    """Refuses a step built for another decode prologue form than the
    engine's env selects at `rows`, at any layer, and a step whose builder
    records no form unless TPU_MK_CUT_FORM_OLD lists its export key `name`;
    such a key binds as the XLA path's form whatever the engine runs. Gives
    the form bound."""
    engine = engine_form(rows)
    if form is None:
        old = {k.strip() for k in envs.TPU_MK_CUT_FORM_OLD.split(",") if k.strip()}
        if name not in old:
            raise ValueError(
                f"cut step b{rows}: export {name}'s builder records no decode "
                f"prologue form, the engine runs {engine['prologue']}; "
                "TPU_MK_CUT_FORM_OLD lists the keys bound as the XLA path's form"
            )
        if any(v != "xla" for v in engine["prologue"].values()):
            logger.warning(
                "cut step b%d: export %s takes the XLA path's prologue form "
                "(TPU_MK_CUT_FORM_OLD), the engine runs %s",
                rows,
                name,
                engine["prologue"],
            )
        return "xla, unrecorded (TPU_MK_CUT_FORM_OLD)"
    differ = [
        f"{k} {form['prologue'].get(k)} against {engine['prologue'][k]}"
        for k in PROLOGUE_LAYERS
        if form["prologue"].get(k) != engine["prologue"][k]
    ]
    if differ:
        raise ValueError(
            f"cut step b{rows}: the builder's step takes another decode prologue "
            f"form than the engine's env selects (TPU_FUSED_ADD_RMSNORM, "
            f"TPU_FUSED_NORM_QKVA): {'; '.join(differ)}"
        )
    return ", ".join(f"{k} {form['prologue'][k]}" for k in PROLOGUE_LAYERS)


def expected_key(value: str, rows: int | None) -> str | None:
    """The export key TPU_MK_CUT_EXPECT_KEY names for the bucket of `rows`
    ("<rows>:<key>,..."), or None when it names none. A bucket the variable
    leaves out, while it names others, is refused."""
    if not value.strip():
        return None
    keys = {}
    for part in value.split(","):
        r, _, k = part.strip().partition(":")
        if not k:
            raise ValueError(f"TPU_MK_CUT_EXPECT_KEY={value!r}: need <rows>:<key>")
        keys[int(r)] = k
    if rows not in keys:
        raise ValueError(f"TPU_MK_CUT_EXPECT_KEY={value!r} names no key for b{rows}")
    return keys[rows]


def export_folder(root: str) -> str | None:
    """The folder or gs:// prefix the cut step's lowered module is kept in
    (TPU_MK_CUT_EXPORT, default <root>/export), None under "off"."""
    folder = envs.TPU_MK_CUT_EXPORT or os.path.join(root, "export")
    return None if folder == "off" else folder


def writer_form() -> str:
    """The index page writer the step is built with (TPU_MK_CUT_WRITER), the
    stock writer with its source's digest."""
    if envs.TPU_MK_CUT_WRITER != "stock":
        return envs.TPU_MK_CUT_WRITER
    from vllm_torchtpu.kernels.deepseek_v4.streamindex_topk import (
        kv_cache_append as KA,
    )

    with open(KA.__file__, "rb") as f:
        return "stock:" + hashlib.sha256(f.read()).hexdigest()


# The group o_proj file's copy to the host's disk: ranges read at once, and
# each range's bytes.
OPROJ_THREADS = 8
OPROJ_CHUNK = 64 << 20
# A file source (the Exos gcs mount included) is read on one thread in reads of
# this many bytes: on the Exos mount two 64 MiB preads at once, or four 16 MiB
# ones, stall past 100 s, while one reader at 4 MiB runs at 168 MB/s.
LOCAL_CHUNK = 4 << 20
# A GCS read that the service throttles or fails (HTTP 429, 5xx) is tried
# again this many times, after 1, 2, 4 ... s (at most 30 s) and a jitter.
GCS_TRIES = 8
_GCS_RETRY = re.compile(r"HTTPError (429|5\d\d)")


def gcs_retry(fn: Any, tries: int = GCS_TRIES, sleep: Any = time.sleep) -> Any:
    """Calls `fn`, again after a backoff while it fails on a GCS throttle or
    server error, up to `tries` calls; any other error is raised at once."""
    import random

    for i in range(tries):
        try:
            return fn()
        except Exception as e:  # noqa: BLE001
            if i == tries - 1 or not _GCS_RETRY.search(str(e)):
                raise
            delay = min(30.0, 2.0**i) * (1.0 + 0.25 * random.random())
            logger.warning("GCS read failed (%s); retry %d in %.1f s", e, i + 1, delay)
            sleep(delay)
    raise AssertionError("unreachable")


TORCH_DTYPES = {
    "bfloat16": torch.bfloat16,
    "float32": torch.float32,
    "int32": torch.int32,
    "uint32": torch.uint32,
    "float8_e4m3fn": torch.float8_e4m3fn,
    "uint8": torch.uint8,
    "int8": torch.int8,
}
# Torch dtypes whose element holds several of the program's values along the
# last axis (torch_tpu hands a float4_e2m1fn_x2 [..., n] to JAX as
# float4_e2m1fn [..., 2 n]): the values an element holds.
PACKED = {}
if hasattr(torch, "float4_e2m1fn_x2"):
    TORCH_DTYPES["float4_e2m1fn"] = torch.float4_e2m1fn_x2
    PACKED[torch.float4_e2m1fn_x2] = 2


def torch_dtype(dt: Any) -> torch.dtype:
    name = getattr(dt, "name", None) or getattr(dt, "__name__", None) or str(dt)
    name = name.split(".")[-1].strip("'>")
    return TORCH_DTYPES[name]


def tp_ranks() -> int:
    """The step's ranks: the engine's TP group, every rank of which holds a row
    share of the step and runs the program (the mesh, the row shares and the
    flag rows a rank are counted over it)."""
    from vllm.distributed import get_tensor_model_parallel_world_size

    return int(get_tensor_model_parallel_world_size())


def _cpu_device():
    """JAX's CPU device for the build's host arrays, or None where the process
    has no CPU backend."""
    import jax

    try:
        return jax.local_devices(backend="cpu")[0]
    except Exception:  # noqa: BLE001
        return None


def owned_count(
    n: torch.Tensor, member: int | torch.Tensor, dcp: int, il: int
) -> torch.Tensor:
    return MT.owned_count(n, member, dcp, il)


def rank_words(spec: dict, share0: int) -> list[int]:
    """The rank's own values of the step graph, as the words of its rank
    operand (`fill`'s `rank`): the DCP member, the first of the rank's rows
    (`share0`), then each DSA kind's share in the spec's order.

    Laid by the host into an int32 device operand, so that every rank traces
    the same step graph: a rank's values written into the graph as constants
    let the compiler simplify it differently on different ranks (a share-0
    rank's second-round scalars equal its rows item's, for one), and the
    ranks' programs, which meet in the embedding's all-reduce, then differ.
    """
    return [int(spec["member"]), int(share0)] + [
        int(d["share_pos"]) for d in spec["dsa"].values()
    ]


# serving-roofline bottomup/templates/qsa_tiles.py for the DSA kinds' spread lay,
# bound by `bind_tile_spread` before the step's graph is traced: dynamo does not
# trace importlib, so `fill` reads it from here.
_QSA_TILES = None


def bind_tile_spread(spec: dict) -> None:
    """Imports qsa_tiles where the spec's DSA kinds ask for the spread lay."""
    global _QSA_TILES
    if _QSA_TILES is None and any(d.get("spread") for d in spec["dsa"].values()):
        _QSA_TILES = importlib.import_module("bottomup.templates.qsa_tiles")


def rank_operand(spec: dict, share0: int, device) -> torch.Tensor:
    """`rank_words` as the int32 device operand the step graph reads."""
    return torch.tensor(rank_words(spec, share0), dtype=torch.int32).to(device)


def share_rows(x: torch.Tensor, row0: torch.Tensor, n: int) -> torch.Tensor:
    """Rows row0 to row0 + n of `x`, with `row0` an int32 [1] device operand
    (a gather: a slice takes its start as a constant of the graph)."""
    i = row0 + torch.arange(n, device=x.device, dtype=torch.int32)
    return x[torch.clamp(i, 0, x.shape[0] - 1).long()]


def index_dst(
    ctx: torch.Tensor,
    ptab: torch.Tensor,
    n_live: torch.Tensor,
    *,
    T: int,
    member: int | torch.Tensor,
    world: int,
    il: int,
    rows: int,
    cpage: int = 256,
) -> torch.Tensor:
    """The index page writer's destinations, int32 [rows]: step row q T + r
    (position ctx[q] + r of live request q) at page x cpage + slot of the
    member's owned index of that position, -1 where another member owns it
    or the row holds no live request (serving-roofline
    `dsa_pagewrite.dst_rows`; stock's get_dcp_page_and_slot and
    get_dst_rows)."""
    i32 = torch.int32
    t = torch.arange(rows, device=ctx.device, dtype=i32)
    q = t // T
    qc = torch.clamp(q, 0, ctx.shape[0] - 1)
    p = MT.take(ctx.to(i32), qc) + t % T
    mine = ((p // il) % world == member) & (q < n_live) & (q < ctx.shape[0])
    i = owned_count(p, member, world, il)
    col = torch.clamp(i // cpage, 0, ptab.shape[1] - 1)
    # ptab[qc, col]: the row's request's pages, then the column.
    prow = MT.take(ptab.to(i32), qc)
    w = torch.arange(ptab.shape[1], device=ctx.device, dtype=i32)
    page = torch.where(w[None, :] == col[:, None], prow, torch.zeros_like(prow)).sum(
        1, dtype=i32
    )
    return torch.where(mine, page * cpage + i % cpage, torch.full_like(t, -1))


def take_blocks(blocks: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """blocks[b] of a non-negative int32 table [B, P] for b [N] in [0, B)
    (a row past the range reads noughts): a one-hot [N, B] times the
    table's four bytes as bf16, whole numbers under 256 that bf16 holds
    exactly, each output word one product, so every word comes back exact.
    One MXU dot, where a gather of N x P words is a SparseCore call the
    TensorCore waits on (16 us a 4,096-word gather on tpu7x)."""
    B, P = blocks.shape
    k = torch.arange(B, device=b.device, dtype=b.dtype)
    hot = (b[:, None] == k[None, :]).to(torch.bfloat16)
    v = blocks.to(torch.int32)
    parts = torch.cat([v // (256**i) % 256 for i in range(4)], dim=1)
    got = torch.matmul(hot, parts.to(torch.bfloat16)).to(torch.int32)
    out = got[:, :P]
    for i in range(1, 4):
        out = out + got[:, i * P : (i + 1) * P] * (256**i)
    return out


def tile_pages(
    ptab: torch.Tensor, rowq: torch.Tensor, tk: torch.Tensor, pieces: int
) -> torch.Tensor:
    """ptab[rowq[t], clamp(tk[t] x pieces + p, 0, W - 1)] for each tile t and
    piece p, int32 [tiles, pieces]: the index's page of each piece of a
    tile, `ptab` [R, W] the step's non-negative page table. With W a whole
    number of tiles' pieces a tile's pieces are one block of its row
    (`take_blocks`); a tile before the row's first block reads its first
    page, one past its last block its last page, as the clamp has it."""
    R, W = ptab.shape
    if W % pieces:
        col = torch.clamp(
            tk[:, None] * pieces
            + torch.arange(pieces, device=tk.device, dtype=tk.dtype)[None, :],
            0,
            W - 1,
        )
        flat = (rowq[:, None] * W + col).reshape(-1)
        return ptab.reshape(-1)[flat].reshape(-1, pieces)
    nb = W // pieces
    blk = torch.clamp(tk, 0, nb - 1)
    got = take_blocks(ptab.reshape(R * nb, pieces), rowq * nb + blk)
    got = torch.where((tk < 0)[:, None], got[:, :1], got)
    return torch.where((tk >= nb)[:, None], got[:, pieces - 1 :], got)


def s1b_operands(
    ctx: torch.Tensor,
    ptab: torch.Tensor,
    n_live: torch.Tensor,
    *,
    member: int | torch.Tensor,
    world: int,
    il: int,
    d: dict,
    bounds: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """A gathered kind's S1b operands for the step (serving-roofline
    decode_mla.s1b_operands): the member's page table [req_cap, pt_cap], the
    own table (word q T + j the owned index of request q's own position
    ctx[q] + j, -1 where another member owns it or past the live requests;
    word lim_off + q the owned positions before ctx[q]) and the live requests
    in word 0 of 16; where the kind's spec has run-time shares ("shares" S,
    "bound0"), the step's `bounds` (each share's first slot, then the live
    count) in words bound0 .. bound0 + S, where S1b finds a request's
    selection rows."""
    i32 = torch.int32
    dev = ctx.device
    rq, pc, T = d["req_cap"], d["pt_cap"], d["T"]
    # (laid flat, a buffer of its own: a reshape of a [req_cap, pt_cap] table
    # reaches the op as a copy made in front of it, `check_bases`)
    pt = torch.zeros((rq * pc,), dtype=i32, device=dev)
    r_, c_ = min(rq, ptab.shape[0]), min(pc, ptab.shape[1])
    pt.view(rq, pc)[:r_, :c_] = ptab[:r_, :c_].to(i32)
    q = torch.arange(rq, device=dev, dtype=i32)
    live = q < n_live
    cq = torch.where(
        live,
        MT.take(ctx.to(i32), torch.clamp(q, 0, ctx.shape[0] - 1)),
        torch.zeros_like(q),
    )
    p = cq[:, None] + torch.arange(T, device=dev, dtype=i32)[None, :]
    mine = ((p // il) % world == member) & live[:, None]
    idx = (p // (il * world)) * il + p % il
    # Laid by concatenation, no scalar stores: a Python scalar written into a
    # slice reaches torch_tpu's lowering as a lifted constant, read as int64.
    lim_off, words = d["lim_off"], d["own_words"]
    assert rq * T <= lim_off and lim_off + rq <= words, (rq, T, lim_off, words)
    lim = torch.where(live, owned_count(cq, member, world, il), torch.zeros_like(q))
    own = torch.cat(
        [
            torch.where(mine, idx, torch.full_like(idx, -1)).reshape(-1),
            torch.full((lim_off - rq * T,), -1, dtype=i32, device=dev),
            lim.to(i32),
            torch.zeros((words - lim_off - rq,), dtype=i32, device=dev),
        ]
    )
    if "shares" not in d:
        return pt, own, MT.word_vector(16, [(0, n_live)], dev)
    S, b0 = int(d["shares"]), int(d["bound0"])
    if bounds is None or bounds.shape[0] != S + 1:
        raise ValueError(
            f"S1b {d['nreq']}: {S} run-time shares take the step's {S + 1} bounds, "
            f"got {None if bounds is None else tuple(bounds.shape)}"
        )
    assert b0 >= 1 and b0 + S + 1 <= 16, (b0, S)
    nreq = torch.cat(
        [
            n_live.to(i32).reshape(1),
            torch.zeros((b0 - 1,), dtype=i32, device=dev),
            bounds.to(i32),
            torch.zeros((16 - b0 - S - 1,), dtype=i32, device=dev),
        ]
    )
    return pt, own, nreq


def kept_unit_table(
    vis: torch.Tensor,
    nrows: torch.Tensor,
    *,
    irows: int,
    unit: int,
    entries: int,
    kept: int,
    icap: int,
    tail0: int,
    R: int,
    head: int,
    words: int,
) -> torch.Tensor:
    """The DSA kept form's units table of a rank's rows, as the builder lays
    it (serving-roofline qsa_index.kept_unit_table): `vis` each row's visible
    owned keys (the index's rvis), `nrows` [1] the share's rows. The rows the
    threshold's blocks of R cover each take ceil(visible / unit keys) units,
    one at least: an entry (first slot row, visible keys, destination) a
    unit, the destination the row's kept rows for a row of one unit, else the
    unit's place in the row's region past the scores, whose level-2 entry
    reads it into the row's kept rows. Level 1 lists every row's first unit
    first (row r's at entry r), then the later units, each with 1 + its row's
    first entry in word 3; level 1 padded to whole blocks of R, level 2 to
    whole blocks of min(R, 8), with entries over the none region.
    Header: level-1 entries, level-2 entries, rows of more than one unit,
    level-1 entries before the padding, the later units among them.
    int32 [head + words x 2 entries]."""
    dev = vis.device
    i32 = torch.int32
    UK, KS, UR = unit * 1024, kept // 128, 8 * unit
    umax = max(1, icap // UR)
    r = torch.arange(irows, device=dev, dtype=i32)
    v = torch.zeros((irows,), dtype=i32, device=dev)
    n_v = min(irows, vis.shape[0])
    v = torch.cat([vis[:n_v].to(i32), v[n_v:]])
    v = torch.where(r < nrows, v, torch.zeros_like(v))
    blk = torch.clamp((nrows + R - 1) // R * R, max=irows)
    active = r < blk
    nu = torch.where(
        active, torch.clamp((v + UK - 1) // UK, min=1), torch.zeros_like(v)
    )
    multi = active & (nu > 1)
    mi = multi.to(i32)
    # (row r's first unit at entry r, the later units after the blk first ones)
    nl = torch.where(active, nu - 1, torch.zeros_like(nu))
    basel = torch.cumsum(nl, 0, dtype=i32) - nl
    m_idx = torch.cumsum(mi, 0, dtype=i32) - mi
    mcount = mi.sum(dtype=i32).reshape(1)
    n1raw = nu.sum(dtype=i32).reshape(1)
    nlater = nl.sum(dtype=i32).reshape(1)
    n1 = (n1raw + R - 1) // R * R
    # (level 2 in blocks of 8, at most R: qsa_index.kept_unit_block2)
    R2 = min(R, 8)
    n2 = (mcount + R2 - 1) // R2 * R2
    E = 2 * entries
    idx = torch.arange(E + 1, device=dev, dtype=i32)
    pad_on = ((idx >= n1raw) & (idx < n1)) | ((idx >= n1 + mcount) & (idx < n1 + n2))
    zero = torch.zeros_like(idx)
    ent = torch.stack(
        [
            torch.where(pad_on, zero + tail0, zero),
            zero,
            torch.where(pad_on, zero - 1 - tail0, zero),
            zero,
        ],
        dim=1,
    )
    u = torch.arange(umax, device=dev, dtype=i32)
    ok = u[None, :] < nu[:, None]
    src1 = r[:, None] * icap + UR * u[None, :]
    vis1 = torch.where(
        multi[:, None], torch.clamp(v[:, None] - UK * u[None, :], max=UK), v[:, None]
    )
    # (a row of more units' region: its most units' kept rows, at most a unit's,
    # qsa_index.kept_unit_region)
    region = min(UR, icap // UR * KS)
    tb = tail0 + UR + region * m_idx
    dst1 = torch.where(
        multi[:, None], -1 - (tb[:, None] + KS * u[None, :]), (r * KS)[:, None]
    )
    first = u[None, :] == 0
    pos1 = torch.where(
        first, r[:, None] + 0 * u[None, :], blk + basel[:, None] + u[None, :] - 1
    )
    pos1 = torch.where(ok, pos1, torch.full_like(src1, E))
    ref1 = torch.where(first, torch.zeros_like(src1), 1 + r[:, None] + 0 * u[None, :])
    ent = ent.index_put(
        (pos1.reshape(-1),),
        torch.stack([src1, vis1, dst1, ref1], dim=2).reshape(-1, 4),
    )
    pos2 = torch.where(multi, n1 + m_idx, torch.full_like(r, E))
    ent = ent.index_put((pos2,), torch.stack([tb, v, r * KS, nu * KS], dim=1))
    hdr = torch.cat(
        [n1, n2, mcount, n1raw, nlater, torch.zeros((head - 5,), dtype=i32, device=dev)]
    )
    assert words == 4, words
    return torch.cat([hdr, ent[:E].reshape(-1)])


def share_units(
    kunit: dict,
    cq: torch.Tensor,
    valid: torch.Tensor,
    rows_n: torch.Tensor,
    *,
    T: int,
    member: int | torch.Tensor,
    world: int,
    il: int,
    irows: int,
) -> torch.Tensor:
    """An index share's units table (the kept form's `<dsai>_kunit`) from its
    requests' cached lengths `cq` in slot order: each row's visible owned keys
    as the index's prologue counts them (rvis), then `kept_unit_table`.
    `valid` marks the live slots, `rows_n` the share's live rows."""
    tr = torch.arange(1, T + 1, device=cq.device, dtype=torch.int32)
    vis = owned_count(cq[:, None] + tr[None, :], member, world, il)
    vis = torch.where(valid[:, None], vis, torch.zeros_like(vis)).reshape(-1)
    return kept_unit_table(vis, rows_n, irows=irows, **kunit)


def fill(
    spec: dict,
    tables: dict[str, torch.Tensor],
    lens: dict[str, int],
    cos_sin: torch.Tensor,
    pack: int = 1,
    rank: torch.Tensor | None = None,
    trig_rows: int | None = None,
    read_only: frozenset[str] = frozenset(),
) -> dict[str, torch.Tensor]:
    """One rank's step tables and step operands of the program, as torch ops
    on the device, from the adapter's tables (`mk_tables.fill_tables`: the
    page table, cached lengths, row positions, the page write).

    `spec` is `Serve.fill_spec(rank)`; `lens` each table's padded length;
    `trig_rows` the rows the program declares for the kinds' rotary trig
    (`ProgramOp.trig_rows`), past the step's rows where the bucket is under
    the program's row tile;
    `cos_sin` the engine's rotary cache [positions, rot] (cos half, sin half),
    or with `pack` > 1 that cache `pack` positions to a row (`_pack_rotary`);
    `rank` the rank's operand (`rank_operand`), from which the fill takes the
    rank's member and shares, so that the graph is the same on every rank.
    Without it the fill lays one from the spec.
    `read_only` the operands the module never writes (by its writes record,
    mk_alias.operand_writes): kinds whose such operands take the same words
    (the page write tables, the S1b operands, the index destinations) are
    laid one tensor, one output of the step's front piece where each was an
    output of its own with a copy.
    The forms are those of the builder's host tables
    (bottomup/compose/decode_mla.py `dsa_tables`, `dsa_share`, `step_trig`,
    `grid_ptab`; bottomup/templates/qsa_step.py `build_dsa`).
    """
    dev = tables["ctx"].device
    i32 = torch.int32
    sl = spec["slots"]
    T, world, il = spec["T"], spec["world"], spec["il"]
    if rank is None:
        rank = rank_operand(spec, 0, dev)
    # Each of the rank's values is a one-element slice of its operand (see
    # the scalars' note below), never a Python number.
    mem = rank[0:1]
    # An admitted step's sequences are within the build's cap; the clamp only
    # keeps the warm-up's dummy step (sequences at the model's length) inside
    # every capacity the build laid.
    cap = spec["ctx_cap"]
    ctx = torch.clamp(tables["ctx"].to(i32), max=cap - T)
    R = ctx.shape[0]
    # The step's scalars are kept as one-element vectors, not 0-d tensors:
    # torch_tpu's graph lowering takes a 0-d operand of where/minimum as an
    # int64 scalar while the graph's metadata keeps int32.
    n_live = tables["live"][1:2].to(i32)
    # Under "group_extent" each split kind's share takes the step's slots
    # bounds[p] .. bounds[p + 1] - 1 (tables["share_bounds"], the order
    # operand's tail: each share's first slot, then the live count); under
    # "scan_tiles" share p takes the live requests p x ireq onward.
    bounds = None
    if spec.get("share_rule", SO.RULE) != SO.RULE:
        if "share_bounds" not in tables:
            raise ValueError(
                f"share rule {spec['share_rule']!r}: the fill takes the step's "
                "share bounds (tables['share_bounds']), and this step has none"
            )
        bounds = tables["share_bounds"].to(i32)
    out: dict[str, torch.Tensor] = {}

    def pad(name: str, v: torch.Tensor) -> torch.Tensor:
        # (a buffer of its own in every case: a reshape of the adapter's table
        # would reach the op as a copy made in front of it, `check_bases`)
        v = v.reshape(-1).to(i32)
        n = lens[name]
        if v.shape[0] < n:
            return torch.cat([v, torch.zeros(n - v.shape[0], dtype=i32, device=dev)])
        return v.clone()

    def const(x: int) -> torch.Tensor:
        # A factory op, not torch.tensor: torch_tpu's graph lowering takes a
        # constant lifted into the graph as int64 whatever its dtype, while
        # the graph's metadata keeps int32 (the operand then reaches the op
        # as int64).
        return torch.full((), int(x), dtype=i32, device=dev)

    # The step's scalar tables (8 words each) are laid at the end as the rows
    # of one table, a select a word over one iota: one fused op where a
    # vector a table is an op of its own.
    word_rows: list[tuple[str, list[tuple[int, torch.Tensor]]]] = []

    def words(name: str, ws: list[tuple[int, torch.Tensor]]) -> None:
        word_rows.append((name, ws))

    def scal(name: str, **kw) -> None:
        words(name, [(sl[k] if k in sl else spec[k], x) for k, x in kw.items()])

    laid: dict[tuple, Any] = {}

    def once(key: tuple, names: Sequence[str], make: Callable[[], Any]) -> Any:
        # The words `make` lays for operands `names`, laid once for every set
        # of read-only operands that takes them under `key`.
        if not all(n in read_only for n in names):
            return make()
        if key not in laid:
            laid[key] = make()
        return laid[key]

    for p in spec["nl"]:
        for k in ("n", "tok", "row", "ru", "rl", "rr", "iu", "il", "ir"):
            name = f"{p}{k}"
            if name in lens:
                out[name] = once(
                    ("nl", k, lens[name]),
                    [name],
                    lambda name=name, k=k: pad(name, tables[f"nl{k}"]),
                )
    # The own-token patch of the kinds whose page write patches the gathered
    # buffer: its tables, and its counts in words 3-5 of the write's counts.
    nln_patch = None
    if spec.get("nl_patch"):
        nln = tables["nln"].to(i32)
        nw = torch.arange(nln.shape[0], device=dev, dtype=i32)
        gn = torch.nn.functional.pad(tables["nlgn"].to(i32), (3, nln.shape[0] - 6))
        nln_patch = torch.where((nw >= 3) & (nw < 6), gn, nln)
    for p in spec.get("nl_patch", ()):
        for k in ("gj", "gr", "gq", "gqs", "gs"):
            out[f"{p}{k}"] = pad(f"{p}{k}", tables[f"nl{k}"])
        assert nln_patch is not None
        out[f"{p}n"] = pad(f"{p}n", nln_patch)
    for name in spec["gscal"]:
        words(name, [(spec["gscal_nreq"], n_live)])
    # The row quarantine's live rows (word 0): the step's live row count over
    # every rank, the same on each, by which the kernel masks its flag bits
    # (bit i of a rank's row counts only while shard_row0 + i < it); word 1:
    # the call's stamp (mk_tables.stamp, the step program's operand
    # tables["stamp"]), which the kernel writes into the flag row it raises.
    # The build names the table only when it lays the quarantine.
    if spec.get("sum_live"):
        name = spec["sum_live"]
        if "stamp" not in tables:
            raise ValueError(
                f"step table {name!r}: the row quarantine's table takes the "
                "call's stamp (tables['stamp']), and this step has none"
            )
        words(name, [(0, tables["live"][0:1]), (1, tables["stamp"][0:1])])

    # Each DSA kind's share of the step's requests: its first request q0 and
    # its live requests nq.
    shares = []
    for k_dsa, d in enumerate(spec["dsa"].values()):
        ireq = d["ireq"]
        share_pos = rank[2 + k_dsa : 3 + k_dsa]
        if bounds is not None and d["picks"] and ireq < spec["reqs"]:
            nb = bounds.shape[0]
            q0 = bounds[torch.clamp(share_pos, 0, nb - 2).long()]
            nq = torch.clamp(
                bounds[torch.clamp(share_pos + 1, 1, nb - 1).long()] - q0, 0, ireq
            )
        else:
            q0 = share_pos * ireq
            nq = torch.clamp(n_live - q0, 0, ireq)
        shares.append((share_pos, q0, nq))

    # Rotary trig of the step's rows: C = cos, cos, 1; S = -sin, sin, 0. The
    # rows of each DSA kind's share (rows q0 T onward of the step's) are read
    # from the cache in the same gather, at those rows' positions.
    pos = torch.clamp(tables["row_pos"].to(i32), max=cap - 1)
    rows = pos.shape[0]
    share_src = []
    for (_sp, q0, _nq), d in zip(shares, spec["dsa"].values()):
        src = q0 * T + torch.arange(d["ireq"] * T, device=dev, dtype=i32)
        share_src.append((src < rows, torch.clamp(src, 0, rows - 1)))
    pos_all = torch.cat([pos] + [MT.take(pos, src) for _inb, src in share_src])
    cs = rotary_rows(cos_sin, pos_all.long(), pack).float()
    h = cs.shape[1] // 2
    cos, sin = cs[:, :h], cs[:, h:]
    one = torch.ones((cs.shape[0], 128 - 2 * h), dtype=torch.float32, device=dev)
    C_all = torch.cat([cos, cos, one], dim=1).to(torch.bfloat16)
    S_all = torch.cat([-sin, sin, torch.zeros_like(one)], dim=1).to(torch.bfloat16)
    C, S = C_all[:rows], S_all[:rows]
    # (The kinds' trig at the rows the program declares, `trig_rows`: a bucket
    # under the program's row tile takes nought rows past its own, one C and
    # one S for every kind.)
    Ck, Sk = C, S
    if trig_rows is not None and trig_rows > rows:
        z = torch.zeros((trig_rows - rows, 128), dtype=torch.bfloat16, device=dev)
        Ck, Sk = torch.cat([C, z]), torch.cat([S, z])
    for c in spec["trig"]:
        out[f"mla_{c}_trc"], out[f"mla_{c}_trs"] = Ck, Sk

    ptab = tables["ptab"].to(i32)
    gpt = spec["grid_pt"]
    if ptab.shape[1] < gpt:
        gptab = torch.cat(
            [ptab, torch.zeros((R, gpt - ptab.shape[1]), dtype=i32, device=dev)], 1
        )
    else:
        gptab = ptab[:, :gpt].clone()
    for c in spec["trig"]:
        out[f"mla_{c}_gptab"] = gptab

    first_share = rows
    for k_dsa, (c, d) in enumerate(spec["dsa"].items()):
        ireq, ct_cap, cap, kg = d["ireq"], d["ct_cap"], d["itiles_cap"], d["kg"]
        pieces = kg // d["cpage"]
        share_pos, q0, nq = shares[k_dsa]
        j = torch.arange(ireq, device=dev, dtype=i32)
        q = q0 + j
        valid = j < nq
        qc = torch.clamp(q, 0, R - 1)
        cq = torch.where(valid, MT.take(ctx, qc), torch.zeros_like(j))
        # With the index written at the cuts the scan streams cached positions
        # only; the step's own keys come from the staged records.
        owned = owned_count(cq if d.get("own_scan") else cq + T, mem, world, il)
        nt = torch.where(valid, -(-owned // kg), torch.zeros_like(j))
        t_end = MT.cumsum_small(nt)
        t0 = t_end - nt
        nraw = t_end[-1:]
        # The tile table in whole trips of the index's tile loop: the tiles past
        # the requests' are copies of the last one (qsa_index.index_pad_tiles).
        trip = int(d.get("itrip", 1))
        ntiles = (nraw + trip - 1) // trip * trip
        vi = valid.to(i32)
        cw = torch.arange(spec["req_words"], device=dev, dtype=i32)[None, :]
        req = torch.zeros((ireq, spec["req_words"]), dtype=i32, device=dev)
        for slot, v in (
            ("R_ROW0", j * T * vi),
            ("R_CTX", cq),
            ("R_NEW", T * vi),
            ("R_ITILE0", t0 * vi),
            ("R_NITILES", nt),
            ("R_CTAB", q * ct_cap * vi),
        ):
            req = torch.where(cw == sl[slot], v.to(i32)[:, None], req)
        # The tile map with the tiles along the lanes: tile t's request (the
        # requests whose tiles end at or before it) and its tile within it.
        t_all = torch.arange(cap, device=dev, dtype=i32)
        live_t = t_all < ntiles
        t = torch.minimum(t_all, torch.clamp(nraw - 1, min=0))
        tj = (t_end[:, None] <= t[None, :]).to(i32).sum(0, dtype=i32)
        tjc = torch.clamp(tj, 0, ireq - 1)
        tk = t - MT.take(t0, tjc)
        zt = torch.zeros_like(t)
        itile = torch.stack(
            [torch.where(live_t, tjc, zt), torch.where(live_t, tk, zt), zt, zt], dim=1
        )
        pidx = torch.arange(pieces, device=dev, dtype=i32)
        col = tk[:, None] * pieces + pidx[None, :]
        rowq = torch.clamp(q0 + tjc, 0, R - 1)
        pg = tile_pages(ptab, rowq, tk, pieces)
        pg = torch.where(live_t[:, None] & (col < ct_cap), pg, torch.zeros_like(pg))
        if d.get("spread"):
            # The tile tables laid by serving-roofline bottomup/templates/qsa_tiles.py
            # index_tables_spread, the bench's own lay: a tile's pieces past its
            # request's scanned pages and the padding tiles on pages apart from the
            # copies around them; every value kept.
            bind_tile_spread(spec)
            QT = _QSA_TILES
            assert QT is not None
            pages_q = -(-owned // d["cpage"])
            live = QT.tile_live(pages_q[tjc], tk, pieces, torch)
            pg, itile = QT.index_tables_spread(pg, itile, live, nraw, ntiles)
        pi_, pm_, pr_ = d["prefix_i"], d["prefix_m"], d["prefix_r"]
        out[f"{pi_}_req"] = pad(f"{pi_}_req", req)
        out[f"{pi_}_itile"] = pad(f"{pi_}_itile", itile)
        out[f"{pi_}_pgt"] = pad(f"{pi_}_pgt", pg)
        rows_n = nq * T
        scal(
            f"{pi_}_scal",
            S_RANK=mem,
            S_WORLD=const(world),
            S_NREQ=nq,
            S_NITILES=ntiles,
            S_ROWS=rows_n,
            share_row0=q0 * T,
        )
        base = dict(
            S_RANK=mem,
            S_WORLD=const(world),
        )
        m_rows = rows_n
        if d["a2a"]:
            L = d["orows"]
            m_rows = torch.clamp(rows_n - mem * L, 0, L)
        scal(f"{pm_}_scal", S_ROWS=m_rows, **base)
        rkw = dict(base, S_ROWS=rows_n)
        if d["picks"]:
            rkw["share_row0"] = share_pos * d["irows"]
        scal(f"{pr_}_scal", **rkw)
        # The second round walks the share's rows of the index (its keys in at
        # row i icap, the exchange at row i's slots): the rows item's scalars
        # without the picks segment.
        p2_ = d.get("prefix_2", f"dsa2_{c}")
        if f"{p2_}_scal" in lens:
            scal(f"{p2_}_scal", **dict(base, S_ROWS=rows_n))
        if "kunit" in d:
            out[f"{pi_}_kunit"] = pad(
                f"{pi_}_kunit",
                share_units(
                    d["kunit"],
                    cq,
                    valid,
                    rows_n,
                    T=T,
                    member=mem,
                    world=world,
                    il=il,
                    irows=d["irows"],
                ),
            )
        # The share's rows of the trig, nought past the step's rows.
        inb = share_src[k_dsa][0][:, None]
        n_sh = ireq * T
        Cp = C_all[first_share : first_share + n_sh]
        Sp = S_all[first_share : first_share + n_sh]
        first_share += n_sh
        out[f"{pi_}_trc"] = torch.where(inb, Cp, torch.zeros_like(Cp))
        out[f"{pi_}_trs"] = torch.where(inb, Sp, torch.zeros_like(Sp))
    for d in spec.get("s1b", {}).values():
        out[d["pt"]], out[d["own"]], out[d["nreq"]] = once(
            ("s1b",)
            + tuple(
                sorted((k, v) for k, v in d.items() if k not in ("pt", "own", "nreq"))
            ),
            [d["pt"], d["own"], d["nreq"]],
            lambda d=d: s1b_operands(
                ctx, ptab, n_live, member=mem, world=world, il=il, d=d, bounds=bounds
            ),
        )
    for name, d in spec.get("idst", {}).items():
        out[name] = once(
            ("idst", int(d["rows"]), int(d["cpage"])),
            [name],
            lambda d=d: index_dst(
                ctx,
                ptab,
                n_live,
                T=T,
                member=mem,
                world=world,
                il=il,
                rows=d["rows"],
                cpage=d["cpage"],
            ),
        )
    if word_rows:
        wr = torch.arange(len(word_rows), device=dev, dtype=i32)[:, None]
        wc = torch.arange(8, device=dev, dtype=i32)[None, :]
        wt = torch.zeros((len(word_rows), 8), dtype=i32, device=dev)
        for r, (_name, ws) in enumerate(word_rows):
            for w, x in ws:
                wt = torch.where(
                    (wr == r) & (wc == int(w)), x.reshape(1, 1).to(i32), wt
                )
        for r, (name, _ws) in enumerate(word_rows):
            out[name] = pad(name, wt[r])
    return out


# The residual forms the cut step serves (the builder's DecodeBuild.res_form, the
# serve's res_exit): None and "share" / "ahead" on the rank's rows ("res"),
# "whole" on every row of every rank (res.wa, res.wc). A serve record without
# res_form (a builder before it) names its form by its exit alone.
CUT_RES_FORMS = (None, "share", "ahead", "whole")
RES_FORM_OF_EXIT = {None: None, "pair": "share", "normed": "ahead"}
RES_WHOLE = ("res.wa", "res.wc")


def cut_residual(sv, roles) -> tuple:
    """(residual form, pair rows, the position of the row-share residual "res"
    or None) of a cut step's serve record `sv` and operand roles: a form the
    wrapper does not serve (CUT_RES_FORMS), pair rows that disagree with it, or
    "res" present in the whole form (or absent in another) refused by name."""
    # (getattr: a serve record from a builder before res_form / pair_rows names
    # a row-share form by its exit)
    form = getattr(sv, "res_form", RES_FORM_OF_EXIT.get(sv.exit))
    pair_rows = getattr(sv, "pair_rows", "share")
    if form not in CUT_RES_FORMS:
        raise ValueError(
            f"cut step: residual form {form!r} is not one the wrapper serves "
            f"{CUT_RES_FORMS}"
        )
    if (form == "whole") != (pair_rows == "whole"):
        raise ValueError(
            f"cut step: residual form {form!r} with pair rows {pair_rows!r}"
        )
    res_pos = next(
        (i for i, r in enumerate(roles) if r[1] == "rows" and r[2] == "res"), None
    )
    if (res_pos is None) != (form == "whole"):
        raise ValueError(
            f"cut step: residual form {form!r} "
            f"{'without' if res_pos is None else 'with'} the row-share residual 'res'"
        )
    if form == "whole" and {r[2] for r in roles if r[1] == "rows"} & set(
        RES_WHOLE
    ) != set(RES_WHOLE):
        raise ValueError(f"cut step: the whole residual without both of {RES_WHOLE}")
    return form, pair_rows, res_pos


def trig_rows_of(roles) -> int | None:
    """The rows the program declares for the kinds' rotary trig operands
    (`mla_<kind>_trc` / `_trs`, one count for every kind), which `fill` lays
    its trig at; None where the step takes no kind's trig."""
    ns = {
        int(shp[0])
        for name, role, _d, shp, _t in roles
        if role == "trig"
        and name.startswith("mla_")
        and name.endswith(("_trc", "_trs"))
    }
    if len(ns) > 1:
        raise ValueError(f"the kinds' trig at several row counts {sorted(ns)}")
    return next(iter(ns), None)


class ProgramOp:
    """The composed decode program wrapped as the adapter's op."""

    name = "program"
    # The program reads only its tables, but its row share and carried rows
    # are laid for the runner's bucket; padding stays the runner's.
    pads_rows = False
    # Its warm-up step takes the adapter's verify-shaped metadata
    # (mk_engine.WarmStep).
    reads_tables_only = True
    # The rows the program declares for the kinds' rotary trig (`trig_rows_of`,
    # set at bind), which `fill` lays its trig at.
    trig_rows: int | None = None
    # The union's flags reader and the step's flag reader (CutOp); the
    # composed program has neither.
    union: MT.UnionFlags | None = None
    flags: MT.StepFlags | None = None
    # The step's front piece through the fill kernel (CutOp, where the kernel
    # lays its fill spec's forms, mk_front.FrontOp): run_step then lays the
    # tables with it and the op takes its operands from tables["front"].
    front: Any = None
    # The MLA weights the step takes in place as the engine holds them (the
    # config's "mla_engine", decode_mla.ENGINE; CutOp), and each one's wanted
    # digest from the step's own lay (TPU_MK_ENGINE_CHECK, `_weights`).
    engine_set: frozenset = frozenset()
    engine_want: dict | None = None

    def __init__(self) -> None:
        self.root = envs.TPU_MK_PROGRAM_ROOT
        self.config_path = envs.TPU_MK_PROGRAM_CONFIG
        self.oproj = envs.TPU_MK_PROGRAM_OPROJ
        self.serve: Any = None
        self.info: dict[str, Any] = {}

    def scratch_specs(self, max_rows: int) -> list[tuple[tuple[int, ...], torch.dtype]]:
        del max_rows
        return [((1 << 20,), torch.uint8)] * N_SCRATCH

    def refusal(self, backbone: torch.nn.Module) -> str | None:
        if not self.root or not os.path.isdir(self.root):
            return f"TPU_MK_PROGRAM_ROOT {self.root!r} is no folder"
        if not self.config_path or not os.path.exists(self.config_path):
            return f"TPU_MK_PROGRAM_CONFIG {self.config_path!r} is no file"
        if backbone.aux_hidden_state_layers:
            return "aux hidden state layers"
        if len(backbone.layers) != 78:
            return f"{len(backbone.layers)} decoder layers, the program is built for 78"
        return None

    def moe_form_check(self, backbone: torch.nn.Module, cfg: dict) -> None:
        """Refuses an engine whose expert layers are not laid in the expert
        layout the key's config states (mk_moe_form)."""
        from vllm_torchtpu.runner import mk_moe_form as MF

        built = MF.built_form(backbone)
        if built is None:
            self.info["moe_form"] = "no expert layer states its MoE layout"
            return
        key = MF.key_form(cfg, self.config_path)
        why = MF.refusal(key, self.config_path, built, "the expert layers it built")
        if why:
            raise ValueError(why)
        self.info["moe_form"] = f"EP {key[0]} x TP {key[1]}"

    # ------------------------------------------------------------- bind

    def bind(self, backbone, caches, *, runner, geometry=None, cols=None) -> None:
        """Builds the program and lays every input it takes from the engine."""
        import jax
        from vllm.distributed import get_tensor_model_parallel_rank

        from vllm_torchtpu.runner import mk_capture

        t0 = time.monotonic()
        if self.root not in sys.path:
            sys.path.insert(0, self.root)
        os.environ.setdefault("CMP_RECORD_ROOT", "/tmp/cmp-records")
        MS = importlib.import_module("bottomup.compose.mk_serve")

        with open(self.config_path) as f:
            cfg = json.load(f)
        self.moe_form_check(backbone, cfg)
        # The build targets the libtpu this process runs (bottomup.core.libtpu_caps).
        from importlib.metadata import version

        cfg.setdefault("libtpu", version("libtpu"))
        self.info["libtpu"] = cfg["libtpu"]
        share = os.path.join(self.root, "share")
        if os.path.isdir(share):
            self.info["share_links"] = MS.link_share(share)
        self._oproj_begin(int(get_tensor_model_parallel_rank()))
        cpu = _cpu_device()
        with jax.default_device(cpu) if cpu is not None else _null():
            sv = MS.Serve(cfg, ranks=tp_ranks())
        # (getattr: a serve record from a builder before res_form)
        form = getattr(sv, "res_form", None)
        if form == "whole" or form not in CUT_RES_FORMS:
            raise ValueError(
                f"program op: residual form {form!r} is not one it serves (the "
                f"whole residual res.wa / res.wc is the cut step's, "
                f"TPU_MK_ENGINE_OP=cut)"
            )
        self.serve = sv
        self.info["build_s"] = round(time.monotonic() - t0, 1)
        rank = int(get_tensor_model_parallel_rank())
        self.rank = rank
        dev = runner.device
        self.device = dev
        spec = sv.fill_spec(rank)
        bind_tile_spread(spec)
        if geometry is not None and spec["member"] != geometry.member:
            raise ValueError(
                f"the program's DCP member {spec['member']} of rank {rank} is not "
                f"the engine's {geometry.member}"
            )
        self.spec = spec
        st = dict(sv.static_tables(rank))
        self.info["float_tables"] = lay_float_tables(st, table_host_dtypes(sv, rank))
        self.table_lens = {n: int(v.size) for n, v in st.items()}
        self.static = {
            n: torch.from_numpy(v.copy()).to(dev)
            for n, v in st.items()
            if n not in set(sv.step_tables())
        }
        check_float_tables(self.info["float_tables"], self.static)
        if int(st["shard_row0"][0]) != rank * (spec["rows"] // tp_ranks()):
            raise ValueError(
                f"rank {rank}: the program's row share starts at "
                f"{int(st['shard_row0'][0])}"
            )
        self.share0 = int(st["shard_row0"][0])
        self.rank_words = rank_operand(spec, self.share0, dev)

        # The engine's tensors by name (parameters and small buffers).
        named = dict(runner.model.named_parameters(remove_duplicate=False))
        named.update(dict(runner.model.named_buffers(remove_duplicate=False)))
        self.named = named

        # Pools and experts by layer.
        pools: dict[int, dict[str, torch.Tensor]] = {}
        for li, layer in enumerate(
            backbone.layers[backbone.start_layer : backbone.end_layer]
        ):
            d: dict[str, torch.Tensor] = {}
            for role, m in mk_capture._attn_modules(layer):
                ts = mk_capture._kv_tensors(m.kv_cache)
                if role == "mla":
                    d["nope"], d["rope"] = ts[0], ts[1]
                else:
                    d["index"] = ts[0]
            pools[li] = d
        self.pools = pools

        args: list[torch.Tensor | None] = []
        self.roles = []
        donate: list[int] = []
        index_bufs: dict[str, torch.Tensor] = {}
        scratch: dict[str, torch.Tensor] = {}
        wnames = sv.weight_names()
        cpu_t0 = time.monotonic()
        weights = self._weights(sv, rank)
        self.info["weights_s"] = round(time.monotonic() - cpu_t0, 1)
        self.info["weights_bytes"] = int(
            sum(v.numel() * v.element_size() for v in weights.values())
        )
        for i, (n, shp, dt) in enumerate(sv.inputs):
            role, det = sv.role(n)
            tdt = torch_dtype(dt)
            if role == "pool":
                li, what = det
                t = pools[li][what]
                if t.dtype != tdt or _values(t) != _numel(shp):
                    raise ValueError(
                        f"{n}: engine {tuple(t.shape)} {t.dtype}, program {shp} {tdt}"
                    )
                args.append(t)
                donate.append(i)
            elif role == "index" and _fits(pools[det[0]].get("index"), shp, tdt):
                # The index pool in the engine's page form (index_page with
                # engine_operands): the engine's own tensor, in place.
                args.append(pools[det[0]]["index"])
                donate.append(i)
            elif role == "index":
                # The program's own index form (a named deviation until the
                # page form is in): pools apart from the engine's.
                buf = (
                    _zeros(shp, tdt, dev)
                    if det[1] == "cpool"
                    else torch.ones(shp, dtype=tdt, device=dev)
                )
                index_bufs[n] = buf
                args.append(buf)
                donate.append(i)
            elif role == "expert":
                li, what = det
                key = {
                    "w13": "w13_weight",
                    "w2": "w2_weight",
                    "s13": "w13_weight_scale_inv",
                    "s2": "w2_weight_scale_inv",
                }[what]
                t = named[f"model.layers.{li}.mlp.experts.routed_experts.{key}"]
                if t.dtype != tdt or _values(t) != _numel(shp):
                    raise ValueError(
                        f"{n}: engine {tuple(t.shape)} {t.dtype}, program {shp} {tdt}"
                    )
                args.append(t)
            elif role == "weight":
                args.append(weights.pop(n))
            elif role in ("rows", "trig", "gptab"):
                args.append(None)
            else:
                buf = _zeros(shp, tdt, dev)
                scratch[n] = buf
                args.append(buf)
            self.roles.append((n, role, det, shp, tdt))
        if weights:
            raise ValueError(f"weights laid but not taken: {sorted(weights)[:8]}")
        del wnames
        check_bases([r[0] for r in self.roles], args)
        self.args = args
        self.trig_rows = trig_rows_of(self.roles)
        self.donate = donate
        self.index_bufs = index_bufs
        self.scratch_bufs = scratch
        self.n_inputs = len(args)
        rot = backbone.layers[0].self_attn.rotary_emb
        self.cos_sin_host = rot.cos_sin_cache.detach().to("cpu")
        self.cos_sin = _own_rotary(self.cos_sin_host, self.device)
        self.cos_sin_pack = 1
        self._check_trig(sv)
        self._build_op(sv)
        self.info.update(
            bind_s=round(time.monotonic() - t0, 1),
            inputs=len(sv.inputs),
            tables=len(sv.tables),
            outputs=len(sv.outputs),
            donated=len(donate),
            index_deviation_bytes=int(
                sum(v.numel() * v.element_size() for v in index_bufs.values())
            ),
            scratch_bytes=int(
                sum(v.numel() * v.element_size() for v in scratch.values())
            ),
        )
        logger.info("Decode megakernel program bound (rank %d): %s", rank, self.info)

    def _weights(
        self, sv, rank: int, shared: dict | None = None
    ) -> dict[str, torch.Tensor]:
        """The copied weight operands on the device (`Serve.weights` over the
        engine's tensors). Each part's seconds go to info["weights_split"]:
        the DCP group's gather, the wait for the group o_proj (read on a
        thread since bind began, `_oproj_begin`), the lay and the
        device-to-host reads inside it, the host digests and the upload.
        With `shared` (the cut op's buckets, CutOp.bind), an operand whose
        name, shape, dtype and bytes another bucket's bind already laid takes
        that bucket's device tensor."""
        import jax
        import numpy as np
        from vllm.distributed import parallel_state as ps

        split: dict[str, Any] = {}
        named = self.named
        dcp = ps.get_dcp_group()
        members = int(dcp.world_size)
        t0 = time.monotonic()
        tp_of, group = gather_dcp(named, rank, dcp.cpu_group, members)
        split["gather_s"] = round(time.monotonic() - t0, 1)
        mine = set(tp_of)
        d2h = {"s": 0.0, "n": 0, "bytes": 0}

        def get(name: str, r: int):
            if name in group:
                if r in group[name]:
                    return group[name][r]
                return np.zeros_like(next(iter(group[name].values())))
            t = named[name]
            if ".q_b_proj." in name and r not in mine and r != rank:
                return np.zeros(tuple(t.shape), dtype=_np_dtype(t.dtype))
            t1 = time.perf_counter()
            a = _np(t)
            d2h["s"] += time.perf_counter() - t1
            d2h["n"] += 1
            d2h["bytes"] += int(a.nbytes)
            return a

        g = min(mine) // members
        if sorted(mine) != list(range(g * members, (g + 1) * members)):
            raise ValueError(
                f"rank {rank}: DCP group {sorted(mine)} is not {members} consecutive "
                "TP ranks"
            )
        t0 = time.monotonic()
        if "wout" in self.engine_set:
            wo: dict = {}
        else:
            wo, split["oproj_read_s"] = self._oproj_take(g)
            split["oproj_wait_s"] = round(time.monotonic() - t0, 1)
        cpu = _cpu_device()
        t0 = time.monotonic()
        with jax.default_device(cpu) if cpu is not None else _null():
            host = sv.weights(rank, get, lambda li: wo[li])
        split["lay_s"] = round(time.monotonic() - t0, 1)
        # (each laid array's shape, dtype and bytes: the shared lays' key and
        # the bind's digest, CutOp.bind)
        t0 = time.monotonic()
        wd: dict[str, tuple] = {}
        for n in sorted(host):
            a = np.ascontiguousarray(host[n])
            wd[n] = (
                [int(v) for v in a.shape],
                str(a.dtype),
                hashlib.blake2b(
                    a.reshape(-1).view(np.uint8).data, digest_size=16
                ).hexdigest(),
            )
        self._weights_digest = wd
        split["bytes_digest_s"] = round(time.monotonic() - t0, 1)
        self.engine_want = None
        if engine_inputs(sv) and envs.TPU_MK_ENGINE_CHECK:
            # (what each engine tensor taken in place must hold: the step's own
            # lay of it from the same sources, `_engine_content`)
            t0 = time.monotonic()
            want: dict[str, tuple] = {}
            with jax.default_device(cpu) if cpu is not None else _null():
                for li in range(len(sv.db.layer_table)):
                    for n, a in sv.engine_lay(rank, get, li).items():
                        want[n] = (
                            digest_host(a),
                            [int(v) for v in a.shape],
                            a.dtype.name,
                        )
            self.engine_want = want
            split["engine_lay_s"] = round(time.monotonic() - t0, 1)
        split.update(
            d2h_s=round(d2h["s"], 1), d2h_reads=d2h["n"], d2h_bytes=d2h["bytes"]
        )
        if envs.TPU_MK_CUT_DIGESTS and self.device.type != "cpu":
            # (each laid array's digest before its upload, `_digests`)
            t0 = time.monotonic()
            self._weights_host = {n: digest_host(v) for n, v in host.items()}
            split["digest_s"] = round(time.monotonic() - t0, 1)
        lays = kernel_layouts(sv)
        t0 = time.monotonic()
        if shared is None:
            out = {
                n: _laid(_torch(v), self.device, lays.get(n)) for n, v in host.items()
            }
        else:
            out = {}
            reused = laid = 0
            for n, v in host.items():
                a = np.ascontiguousarray(v)
                key = (n, tuple(a.shape), str(a.dtype), wd[n][2])
                if key in shared:
                    out[n] = shared[key]
                    reused += a.nbytes
                else:
                    out[n] = shared[key] = _laid(_torch(a), self.device, lays.get(n))
                    laid += a.nbytes
            self.info["weights_bytes_shared"] = int(reused)
            self.info["weights_bytes_laid"] = int(laid)
        split["upload_s"] = round(time.monotonic() - t0, 1)
        split["upload_bytes"] = int(sum(v.nbytes for v in host.values()))
        self.info["weights_split"] = split
        return out

    def _oproj_begin(self, rank: int) -> None:
        """Starts reading the rank's DCP group's o_proj (`_group_oproj`; the
        group of `members` consecutive TP ranks, which `_weights` checks) on a
        thread, so the read overlaps the build; `_oproj_take` collects it."""
        from vllm.distributed import parallel_state as ps

        self._oproj_pending = None
        if not self.oproj:
            return
        box: dict[str, Any] = {"g": rank // int(ps.get_dcp_group().world_size)}

        def run():
            t = time.monotonic()
            try:
                box["wo"] = self._group_oproj(box["g"])
            except BaseException as e:  # noqa: BLE001 (raised again at the take)
                box["err"] = e
            box["s"] = round(time.monotonic() - t, 1)

        box["thread"] = threading.Thread(target=run, name="mk-oproj", daemon=True)
        box["thread"].start()
        self._oproj_pending = box

    def _oproj_take(self, g: int) -> tuple[dict[int, tuple], float | None]:
        """(group g's o_proj, the thread's read seconds): the read
        `_oproj_begin` started, waited for, or read here where none was
        started for g (seconds None)."""
        box = getattr(self, "_oproj_pending", None)
        self._oproj_pending = None
        if box is None or box["g"] != g:
            return self._group_oproj(g), None
        box["thread"].join()
        if "err" in box:
            raise box["err"]
        return box["wo"], box["s"]

    def _group_oproj(self, g: int) -> dict[int, tuple]:
        """The rank's DCP group's o_proj a layer: (wo e4m3 [hidden, 4096],
        wo_s f32 [hidden]) from `<TPU_MK_PROGRAM_OPROJ>/g<g>.safetensors`."""
        from vllm_torchtpu.runner import mk_export

        gcs = importlib.import_module("bottomup.weights.gcs")
        GE = importlib.import_module("bottomup.weights.glm_engine")

        uri = mk_export.local_gcs(f"{self.oproj.rstrip('/')}/g{g}.safetensors")
        path = f"/tmp/mk-oproj-g{g}.safetensors"
        lock = path + ".lock"
        import fcntl

        # (copied to the host's disk once, by the first of the host's ranks
        # to take the lock, whether the source is gs:// or the Exos mount; the
        # group's other ranks on the host read that copy)
        with open(lock, "w") as lf:
            fcntl.flock(lf, fcntl.LOCK_EX)
            if not os.path.exists(path):
                copy_ranges(uri, path, gcs)
        t = GE.load_safetensors(path)
        return {li: (t[f"L{li:02d}.wo"], t[f"L{li:02d}.wo_s"]) for li in range(78)}

    def _check_trig(self, sv) -> None:
        """Records how far the engine's rotary cache is from the program's
        host trig (`mla_step.rope_rows`, float64 rounded to bf16) at 4,096
        positions spread over the context cap: the entries whose bf16 values
        differ and the largest difference; the op uses the engine's."""
        import numpy as np

        MSTEP = importlib.import_module("bottomup.templates.mla_step")
        n = int(self.cos_sin_host.shape[0])
        pos = np.unique(np.linspace(0, min(n, 131072) - 1, 4096).astype(np.int64))
        C, S = MSTEP.rope_rows(pos, sv.db.geom.mla.rope)
        cs = (
            self.cos_sin_host[torch.from_numpy(pos)]
            .float()
            .to(torch.bfloat16)
            .float()
            .numpy()
        )
        h = cs.shape[1] // 2
        ce = np.concatenate([cs[:, :h], cs[:, :h]], 1)
        se = np.concatenate([-cs[:, h:], cs[:, h:]], 1)
        pc = np.asarray(C, np.float32)[:, : 2 * h]
        ps = np.asarray(S, np.float32)[:, : 2 * h]
        # The host rule in float32: f32 angles (position x inverse frequency),
        # cos / sin, then bf16.
        rot = 2 * h
        inv32 = (
            1.0 / (8e6 ** (np.arange(0, rot, 2, dtype=np.float32) / np.float32(rot)))
        ).astype(np.float32)
        ang32 = pos.astype(np.float32)[:, None] * inv32[None, :]
        c32 = np.asarray(torch.from_numpy(np.cos(ang32)).to(torch.bfloat16).float())
        s32 = np.asarray(torch.from_numpy(np.sin(ang32)).to(torch.bfloat16).float())
        f32: dict[str, Any] = {
            "cos_differ_f32_rule": int((np.concatenate([c32, c32], 1) != ce).sum()),
            "sin_differ_f32_rule": int((np.concatenate([-s32, s32], 1) != se).sum()),
        }
        if self.rank == 0:
            out = os.path.join(
                envs.CDK_OUTPUT_DIR or "/tmp", "mk-rotary-cache-rows.npz"
            )
            try:
                np.savez_compressed(out, positions=pos, rows_bf16=cs.astype(np.float32))
                f32["dump"] = out
            except OSError as e:
                f32["dump_error"] = repr(e)[:200]
        self.info["trig_vs_engine"] = dict(f32) | {
            "positions": int(pos.size),
            "entries": int(pc.size + ps.size),
            "cos_differ": int((pc != ce).sum()),
            "sin_differ": int((ps != se).sum()),
            "cos_max": float(np.abs(pc - ce).max()),
            "sin_max": float(np.abs(ps - se).max()),
            "cache": str(self.cos_sin_host.dtype),
            "cache_shape": list(self.cos_sin_host.shape),
            "cache_pack": self.cos_sin_pack,
        }

    def _build_op(self, sv) -> None:
        """The custom op over the TP group: the program's kernel in a
        shard_map, each input this rank's shard."""
        import jax
        from jax.sharding import NamedSharding
        from jax.sharding import PartitionSpec as P
        from torch_tpu._internal.pallas import get_pallas_mesh
        from torch_tpu._internal.pallas import pallas as pallas_impl

        from vllm_torchtpu.distributed.sharded_jax_op import _callable_cls_and_kwargs

        mesh = get_pallas_mesh(axis_names=(AXIS,), mesh_shape=(tp_ranks(),))
        built = sv.built
        prog_shapes = [shp for _, shp, _ in sv.inputs]
        n_in = len(sv.inputs)
        tnames = list(sv.tables)
        n_all = n_in + len(tnames)
        out_names = list(sv.outputs)
        index_of = {n: i for i, (n, _, _) in enumerate(sv.inputs)}
        keep = []
        for k, n in enumerate(out_names):
            base = n[:-1] if n.endswith("@") else None
            if base is None:
                continue
            i = index_of.get(base)
            if i is None:
                continue
            role = self.roles[i][1]
            if role in ("pool", "index") or base == "res":
                keep.append((k, i))
        self.keep = keep
        eng_shapes: list[Any] = [None] * n_in

        def body(*a):
            xs = []
            for i in range(n_in):
                x = a[i]
                if tuple(x.shape) != prog_shapes[i]:
                    x = x.reshape(prog_shapes[i])
                xs.append(x)
            outs = built.fn(*xs, *a[n_in:])
            res = []
            for k, i in keep:
                y = outs[k]
                shp = eng_shapes[i]
                res.append(
                    y.reshape(shp) if shp is not None and tuple(y.shape) != shp else y
                )
            return tuple(res)

        names = [f"x{i}" for i in range(n_all)]
        src = (
            f"def mk_program({', '.join(n + ': jax.Array' for n in names)}) -> "
            f"tuple[{', '.join(['jax.Array'] * len(keep))}]:\n"
            f"    return _smap({', '.join(names)})\n"
        )
        smap = jax.shard_map(
            body,
            mesh=mesh,
            in_specs=(P(AXIS),) * n_all,
            out_specs=tuple(P(AXIS) for _ in keep),
            check_vma=False,
        )
        ns: dict[str, Any] = {"jax": jax, "_smap": smap}
        exec(compile(src, "<mk_program>", "exec"), ns)  # noqa: S102 - arity is data
        fn = ns["mk_program"]
        for k, i in keep:
            a = self.args[i]
            eng_shapes[i] = tuple(a.shape) if a is not None else None
        donate = tuple(i for i in self.donate)
        out_specs = tuple(P(AXIS) for _ in keep)
        jit_fn = jax.jit(
            fn,
            donate_argnums=donate,
            out_shardings=tuple(NamedSharding(mesh, s) for s in out_specs),
            keep_unused=True,
        )
        trace_key = pallas_impl._get_kernel_invocation_key(
            f"glm_mk_program_{id(fn)}", [], {"donate_argnums": donate, "n": n_all}
        )
        cls, kw = _callable_cls_and_kwargs(out_specs)
        self.callable = cls(
            name="glm_mk_program",
            jit_fn=jit_fn,
            trace_key=trace_key,
            mesh=mesh,
            input_partition_specs=(P(AXIS),) * n_all,
            static_argnums=(),
            donate_argnums=list(donate),
            **kw,
        )
        out_meta = []
        for k, i in keep:
            n, role, det, shp, tdt = self.roles[i]
            a = self.args[i]
            out_meta.append((tuple(a.shape) if a is not None else shp, tdt))
        self.out_meta = out_meta
        callable_ = self.callable

        @torch.library.custom_op("glm_mk::program_b128", mutates_args=())
        def op(xs: list[torch.Tensor]) -> list[torch.Tensor]:
            return list(callable_(*xs))

        @op.register_fake
        def _(xs):
            return [torch.empty(s, dtype=d, device=xs[0].device) for s, d in out_meta]

        self.op = op

    # ------------------------------------------------------------- call

    def __call__(self, backbone, h_cols, h_full, tables, scratch):
        """The 78 layers over the step's rows; (hidden, residual) for the
        stock final norm."""
        from vllm.distributed import tensor_model_parallel_all_gather

        del h_cols, scratch
        sv = self.serve
        dyn = fill(
            self.spec,
            tables,
            self.table_lens,
            self.cos_sin,
            rank=self.rank_words,
            trig_rows=self.trig_rows,
        )
        rows = self.spec["rows"]
        n = rows // tp_ranks()
        xs: list[torch.Tensor] = []
        for (name, role, det, shp, tdt), a in zip(self.roles, self.args):
            if role == "rows":
                if det == "res":
                    x = share_rows(h_full, self.rank_words[1:2], n).to(tdt)
                    if tuple(shp) != tuple(x.shape):
                        x = torch.cat(
                            [
                                x,
                                torch.zeros(
                                    (shp[0] - x.shape[0],) + tuple(shp[1:]),
                                    dtype=tdt,
                                    device=x.device,
                                ),
                            ]
                        )
                else:
                    x = torch.zeros(shp, dtype=tdt, device=h_full.device)
                    x[0, : h_full.shape[0]] = h_full.to(tdt)
            elif role in ("trig", "gptab"):
                x = dyn[name]
            else:
                x = a
            xs.append(x)
        for tn in sv.tables:
            xs.append(dyn[tn] if tn in dyn else self.static[tn])
        outs = self.op(xs)
        res = None
        for (k, i), y in zip(self.keep, outs):
            name, role, det, shp, tdt = self.roles[i]
            if role in ("pool", "index"):
                self.args[i].copy_(y)
            elif name == "res":
                res = y
        assert res is not None
        residual = tensor_model_parallel_all_gather(res[:n].contiguous(), dim=0)
        # Named deviation (ruling 77): the residual sum rounded to bf16 at the
        # step's end, hidden zero, until the program returns the pair.
        hidden = torch.zeros_like(residual)
        return hidden, residual


def _flag_row_count(rows: dict[str, Any]) -> int:
    """A rank's rows of the step's flags output (CutOp._flag_rows)."""
    return (
        int(rows["union"])
        + len(rows["own"])
        + len(rows["guard"])
        + len(rows.get("counter", ()))
        + sum(int(r) for _n, r in rows.get("digest", ()))
        + len(rows.get("quar", ()))
    )


class CutOp(ProgramOp):
    """The cut step (design 23.1, 23.2) as the adapter's op: the parts and the
    SparseCore calls of mk_serve.CutServe as one custom op. The latent and
    index pools are plain operands the calls and the page writers write in
    place (none aliased or returned, so the engine's tensors keep their HBM
    addresses). The op returns the step's pair (CutServe.pair, design 23.3):
    under the "normed" exit the rank's rows through the model's final norm,
    which the step model returns as its output, and the residual; and, where
    the stored step has it, the union's counts rows (MT.UNION_FLAGS), which
    the op keeps for the engine's check after the step (ruling 120.2)."""

    name = "cut"
    reads_tables_only = True
    # The ranks whose read-back maps the op's entry operands as the call takes
    # them and every scratch operand after it (ruling 118.2).
    TAP_RANKS = (0, 5)
    # Armed for one call by `arm_tap`: {"expect": the entry rows entry_rows
    # lays, by operand position (host arrays)}, then "before" and "after".
    tap: dict | None = None
    # Under "group_extent": every split kind's share on every rank
    # (share_positions); the step-table words the share bounds reach (the
    # key's share_rule "readers"), each where the call takes it, {kind:
    # [(reader record, operand position, word in that operand)]}; and, armed
    # for one call by `arm_share_words`, the words that call took.
    share_positions: dict[str, list[int]] = {}
    share_readers: dict | None = None
    words_tap: dict | None = None
    # the read-backs whose rows went to mk-rows-rank<RR>-<n>.npz (every rank,
    # or rank 0 alone with TPU_MK_READBACK_ROWS_ALL=0)
    rows_kept: int = 0
    # The carried gather's short-share layout (_carried_short), None for plain
    # rows.
    carried_short: dict | None = None
    # The union's flags (ruling 120.2): their place among the stored step's
    # outputs (None where the step returns none), its words a row, and the
    # last call's output, this rank's int32 [rows, words], until the engine
    # takes it (take_flags).
    flags_pos: int | None = None
    flag_width: int = MT.FLAG_WORDS
    flags_dev: torch.Tensor | None = None
    # The own-token flags the step's flag rows carry: their operand positions,
    # and each operand's first row at the flag width as a view (None until the
    # first take, empty where an operand is no int32 matrix that wide).
    own_pos: tuple[int, ...] = ()
    own_views: list[torch.Tensor] | None = None
    # The module's executions on this rank: the op's own calls and
    # TPU_MK_CUT_OPLOOP's.
    calls: int = 0
    # TPU_MK_CUT_DIGESTS: the bind check's digests by operand (bind_digests).
    digests_bound: dict | None = None
    # TPU_MK_RO_DIGEST: the read-only operands' digests at bind, and the last
    # check against them (ro_digest_check).
    ro_bind: dict | None = None
    ro_last: dict | None = None
    # Set by the adapter once its warm-up calls are done, so the next call is
    # a served step's.
    served: bool = False
    # Set once the engine reloads its weights after the bind
    # (MkEngine.reload_guard): the copies the bind laid are stale and an eager
    # call is refused.
    reloaded: str | None = None
    # The stacked own copies of the engine's scales the step takes
    # (CutServe.scale_stacks: operand -> the engine tensor of each row).
    scale_rows: dict | None = None
    # The step pack the call lays from the fill's step tables
    # (CutServe.pack_layout's "tabpack:d"; _step_pack).
    step_pack: dict | None = None
    # TPU_MK_CUT_OPLOOP: the phases run so far on this rank, whether the
    # first ones have run, and the calls of one phase armed for the next call
    # (MkEngine.oploop_rearm), and that phase's kind (MkEngine.oploop_arm).
    oploop_phases: int = 0
    oploop_done: bool = False
    oploop_rearm: int = 0
    oploop_kind: str = "loop"
    # The own-token flags the step returns as rows of its flags output
    # (CutServe.own_flag_rows; then no operand is read after the call).
    own_flag_rows: tuple[str, ...] = ()
    own_out: bool = False
    # The DSA index guards the step returns as rows of its flags output after
    # the own-token rows (CutServe.guard_flag_rows, ruling 279), their operand
    # positions (each written only on a hit), and the stored export's sidecar.
    guard_flag_rows: tuple[str, ...] = ()
    guard_pos: tuple[int, ...] = ()
    # The per-lane DSA form's counters the step returns as rows after the
    # guard rows (CutServe.counter_flag_rows, ruling 316 P6) and their operand
    # positions (each owner adds to its operand, so the wrapper clears it);
    # then the selection digests' rows, (operand, rows a rank) each
    # (CutServe.digest_flag_rows, a test switch).
    counter_flag_rows: tuple[str, ...] = ()
    counter_pos: tuple[int, ...] = ()
    digest_flag_rows: tuple[tuple[str, int], ...] = ()
    # The row quarantine's operands the step returns as rows of its flags
    # output after the digest rows (CutServe.quar_flag_rows, spec-rowquar r2
    # part 4) and their operand positions (written only where a norm zeroed a
    # live row, so the wrapper clears them).
    quar_flag_rows: tuple[str, ...] = ()
    quar_pos: tuple[int, ...] = ()
    # The MLA cores' overflow flags ("mla_<kind>_flag"): operands of the step
    # that no row of its flags output carries, so each one's first row is
    # read after the call and the engine's rows take it after the digest
    # rows; the model layers of each one's kind, their operand positions, and
    # each first row at the flag width as a view (None until the first take,
    # empty where an operand is no int32 matrix that wide).
    core_flag_rows: tuple[str, ...] = ()
    core_layers: dict | None = None
    # (the word of each core flag whose kind ORs its layers that holds the
    # raising layer's ordinal: mla_core.flag_or and FLAG_ORDINAL)
    core_ordinals: dict | None = None
    core_pos: tuple[int, ...] = ()
    core_views: list[torch.Tensor] | None = None
    export_meta: dict | None = None
    # The export's sidecar as loaded, or the record the lowering stores; the
    # operands the module may write by it (mk_alias.operand_writes).
    export_side: dict | None = None
    alias_writes: dict | None = None
    # The engine tensors the step takes in place (Serve.role "engine"): their
    # operand positions and the last check that each engine source is still
    # the bound tensor.
    engine_pos: tuple[int, ...] = ()
    engine_last: dict | None = None

    def __init__(self, rows: int | None = None) -> None:
        """`rows`: the bucket this op serves, one op a bucket (design 23.5),
        its config `TPU_MK_PROGRAM_CONFIG` with "{rows}" replaced by it; None:
        the one op of a single bucket, its config the path as given."""
        super().__init__()
        self.rows = rows
        if rows is not None:
            self.config_path = self.config_path.replace("{rows}", str(int(rows)))

    def bind(
        self, backbone, caches, *, runner, geometry=None, cols=None, shared=None
    ) -> None:
        """Builds the cut step and lays every operand it takes. `shared`: the
        weight operands and the rotary table the buckets' ops lay once between
        them (_weights, lay_rotary)."""
        import functools

        import jax
        import numpy as np
        from torch_tpu._internal.pallas import get_pallas_mesh
        from vllm.distributed import get_tensor_model_parallel_rank

        from vllm_torchtpu.kernels.deepseek_v4.streamindex_topk import (
            kv_cache_append as KA,
        )
        from vllm_torchtpu.runner import mk_capture

        t0 = time.monotonic()
        if self.root not in sys.path:
            sys.path.insert(0, self.root)
        os.environ.setdefault("CMP_RECORD_ROOT", "/tmp/cmp-records")
        MS = importlib.import_module("bottomup.compose.mk_serve")
        with open(self.config_path) as f:
            cfg = json.load(f)
        self.moe_form_check(backbone, cfg)
        from importlib.metadata import version

        cfg.setdefault("libtpu", version("libtpu"))
        self.info["libtpu"] = cfg["libtpu"]
        if self.rows is not None and int(cfg.get("rows", 0)) != int(self.rows):
            raise ValueError(
                f"{self.config_path}: the config builds {cfg.get('rows')} rows, "
                f"the bucket is {self.rows}"
            )
        self.cfg = cfg
        if geometry is None:
            raise ValueError("the cut op binds to the engine's table geometry")
        max_model_len = int(runner.vllm_config.model_config.max_model_len)
        # Before the build: the cap and pool the config asks for. After it,
        # the same check on what the build laid.
        why = MT.export_fit_refusal(
            export_cap=int(cfg.get("mk_ctx_cap", BUILDER_CTX_CAP)),
            export_pages=cfg.get("mla_pool_pages"),
            max_model_len=max_model_len,
            engine_pages=int(geometry.num_pages),
            adapter_cap=int(envs.TPU_MK_ENGINE_CTX_CAP),
        )
        if why:
            raise ValueError(f"{self.config_path}: {why}")
        share = os.path.join(self.root, "share")
        if os.path.isdir(share):
            self.info["share_links"] = MS.link_share(share)
        mesh = get_pallas_mesh(axis_names=(AXIS,), mesh_shape=(tp_ranks(),))
        # The program's page writer by default: stock's takes the pool in
        # another layout, which the step then copies at every cut (F5.1).
        writer = None
        if envs.TPU_MK_CUT_WRITER == "stock":
            writer = functools.partial(KA.scatter_rows, kv_layout="seq_along_lane")
        self.info["index_writer"] = envs.TPU_MK_CUT_WRITER
        self.engine_set = engine_set(cfg)
        self.engine_model = runner.model
        if "wout" in self.engine_set:
            # (the o_proj of the rank's own heads in place: no group o_proj)
            self._oproj_pending = None
        else:
            self._oproj_begin(int(get_tensor_model_parallel_rank()))
        cpu = _cpu_device()
        rows = self.rows if self.rows is not None else int(cfg.get("rows", 0))
        with jax.default_device(cpu) if cpu is not None else _null():
            # From this config's entry in the compile cache where one is taken
            # (mk_compose), else composed here; _build_cut_op writes the entry
            # once the export key is known.
            sv, self.composed = mk_compose.compose(
                lambda: MS.CutServe(cfg, mesh, ranks=tp_ranks(), index_writer=writer),
                cfg,
                root=self.root,
                rows=rows,
                ranks=tp_ranks(),
                writer=writer_form(),
                export_folder=export_folder(self.root),
                expect=expected_key(envs.TPU_MK_CUT_EXPECT_KEY, rows),
            )
        self.serve = sv
        self.info["build_s"] = round(time.monotonic() - t0, 1)
        self.info["compose"] = self.composed.record()
        rank = int(get_tensor_model_parallel_rank())
        self.rank = rank
        dev = runner.device
        self.device = dev
        spec = sv.fill_spec(rank)
        bind_tile_spread(spec)
        if spec["member"] != geometry.member:
            raise ValueError(
                f"the step's DCP member {spec['member']} of rank {rank} is not "
                f"the engine's {geometry.member}"
            )
        why = MT.export_fit_refusal(
            export_cap=int(spec["ctx_cap"]),
            export_pages=getattr(sv.db, "mla_pool_pages", None),
            max_model_len=max_model_len,
            engine_pages=int(geometry.num_pages),
            adapter_cap=int(envs.TPU_MK_ENGINE_CTX_CAP),
        )
        if why:
            raise ValueError(f"{self.config_path}: the build: {why}")
        self.spec = spec
        self.share_positions = share_positions(sv, spec, tp_ranks())
        self._union_bind(sv, backbone)
        self._flag_readbacks(sv)
        tabs = dict(sv.static_tables(rank))
        self.info["float_tables"] = lay_float_tables(tabs, table_host_dtypes(sv, rank))
        if sv.runs is not None:
            for k in range(len(sv.builts)):
                tabs.update(sv.part_tables(k))
        self.table_lens = {n: int(np.asarray(v).size) for n, v in tabs.items()}
        # What this rank's bind laid from the compose, digested (MK_COMPOSE_CACHE's
        # bind_digest): the fill spec, the tables, the plan, the row share, the
        # weights' bytes, the engine tensors' wanted lays, the operand roles
        # and the export key. A bind from the compose's entry and one that
        # composed read alike.
        self._bind_h = hashlib.sha256()
        feed_digest(self._bind_h, spec)
        feed_digest(self._bind_h, tabs)
        # (with the tables packed, CutServe.pack_layout: a packed table is laid
        # in its pack alone; the step pack is laid every call, _step_pack)
        lay = getattr(sv, "pack_layout", None)
        packed = set(lay["tables"]) if lay else set()
        self.static = {
            n: torch.from_numpy(np.ascontiguousarray(v)).to(dev)
            for n, v in tabs.items()
            if not MS.STEP_TABLE.match(n.partition("#p")[0])
            and not WRAPPER_STEP_TABLE.match(n.partition("#p")[0])
            and n not in packed
            and n != STEP_PACK
        }
        self.step_pack = self._step_pack_bind(lay, tabs, dev) if lay else None
        # (every packed table's pack, offset and words: a share reader may sit in
        # any pack the call takes, _share_words_bind)
        self.pack_tables = (
            {n: (p, int(off), int(ln)) for n, (p, off, ln) in lay["tables"].items()}
            if lay
            else {}
        )
        # The build's values of the tables the fill lays in their place, beside
        # the fill spec's share, for the record against the per-step values.
        wst = sorted(n for n in tabs if WRAPPER_STEP_TABLE.match(n.split("#p")[0]))
        if wst:
            self.info["wrapper_step_tables"] = {
                "static": {
                    n: np.asarray(tabs[n])[:8].astype(int).tolist() for n in wst
                },
                "share": {
                    c: [int(d["share_pos"]), int(d["ireq"])]
                    for c, d in spec["dsa"].items()
                },
            }
        check_float_tables(
            self.info["float_tables"]
            + ([FLOAT_PACK] if FLOAT_PACK in self.static else []),
            self.static,
        )
        plan_host = sv.plan_arrays(rank)
        feed_digest(self._bind_h, plan_host)
        plan = {
            n: torch.from_numpy(np.ascontiguousarray(v)).to(dev)
            for n, v in plan_host.items()
        }
        if plan:
            # Named deviation: the gathered read's plan is the build's, not the
            # step's, until the calls make it from the selection (S1b).
            self.info["plan"] = "planted"
        self.share0 = (
            int(tabs["shard_row0"][0])
            if "shard_row0" in tabs
            else rank * (spec["rows"] // tp_ranks())
        )
        if not 0 <= self.share0 <= spec["rows"] - spec["rows"] // tp_ranks():
            raise ValueError(
                f"rank {rank}: the row share starts at {self.share0}, past the "
                f"step's {spec['rows']} rows"
            )
        self.rank_words = rank_operand(spec, self.share0, dev)
        self.info["rank_words"] = rank_words(spec, self.share0)
        feed_digest(self._bind_h, [self.share0, self.info["rank_words"]])

        named = dict(runner.model.named_parameters(remove_duplicate=False))
        named.update(dict(runner.model.named_buffers(remove_duplicate=False)))
        self.named = named
        pools: dict[int, dict[str, torch.Tensor]] = {}
        for li, layer in enumerate(
            backbone.layers[backbone.start_layer : backbone.end_layer]
        ):
            d: dict[str, torch.Tensor] = {}
            for role, m in mk_capture._attn_modules(layer):
                ts = mk_capture._kv_tensors(m.kv_cache)
                if role == "mla":
                    d["nope"], d["rope"] = ts[0], ts[1]
                else:
                    d["index"] = ts[0]
            pools[li] = d
        self.pools = pools
        cpu_t0 = time.monotonic()
        # (what `_weights` leaves beside the laid weights: the digests before
        # upload, and each laid array's shape, dtype and bytes digest for the
        # bind's digest; empty where it lays none)
        self._weights_host: dict[str, int] = {}
        self._weights_digest: dict[str, tuple] = {}
        weights = self._weights(sv, rank, shared)
        self.info["weights_s"] = round(time.monotonic() - cpu_t0, 1)
        weights_host = self._weights_host

        outs = set(sv.outs)
        args: list[torch.Tensor | None] = []
        self.roles = []
        donate: list[int] = []
        scratch: dict[str, torch.Tensor] = {}
        viewed: list[str] = []
        engine_pos: list[int] = []
        lays = kernel_layouts(sv)
        self.info["kernel_layouts"] = sorted(lays)
        for i, n in enumerate(sv.order):
            role, det, shp, dt = sv.source(n, tabs)
            tdt = torch_dtype(dt) if dt is not None else None
            x: torch.Tensor | None = None
            if role == "pool":
                li, what = det
                x = pools[li][what]
                if x.dtype != tdt or _values(x) != _numel(shp):
                    raise ValueError(
                        f"{n}: engine {tuple(x.shape)} {x.dtype}, step {shp} {tdt}"
                    )
            elif role == "index":
                x = pools[det[0]].get("index")
                if not _fits(x, shp, tdt):
                    raise ValueError(
                        f"{n}: the cut step takes the index pool in the engine's "
                        f"page form (index_page), not {shp} {tdt}"
                    )
                if n + "@" in outs:
                    donate.append(i)
            elif role == "expert":
                li, what = det
                key = {
                    "w13": "w13_weight",
                    "w2": "w2_weight",
                    "s13": "w13_weight_scale_inv",
                    "s2": "w2_weight_scale_inv",
                }[what]
                x = named[f"model.layers.{li}.mlp.experts.routed_experts.{key}"]
                if x.dtype != tdt or _values(x) != _numel(shp):
                    raise ValueError(
                        f"{n}: engine {tuple(x.shape)} {x.dtype}, step {shp} {tdt}"
                    )
            elif role == "engine":
                # (an MLA weight in place as the engine holds it: the
                # parameter, or the attention module's tensor, Serve.role)
                li, src, _what = det
                x = self._engine_source(src)
                if x is None or x.dtype != tdt or _values(x) != _numel(shp):
                    held = None if x is None else (tuple(x.shape), x.dtype)
                    raise ValueError(
                        f"{n}: the engine's {src} is {held}, the step takes {shp} {tdt}"
                    )
                engine_pos.append(i)
            elif role == "weight":
                x = weights.pop(n)
            elif role == "plan":
                x = plan[n]
            elif role in ("table", "lane_table"):
                x = self.static.get(n)
            elif role in ("rows", "trig", "gptab", "idst", "s1b"):
                x = None
            else:
                # (scratch, staging, slots, plant, zero: buffers the step
                # writes before it reads, allocated once; one the builder
                # declares a layout for, in that layout)
                if n in lays:
                    x = _laid(torch.zeros(shp, dtype=tdt), dev, lays[n])
                else:
                    x = _zeros(shp, tdt, dev)
                scratch[n] = x
            if (
                role in ("pool", "index", "expert", "engine")
                and x is not None
                and _jax_shape(x) != tuple(int(v) for v in shp)
            ):
                # The engine's tensor holds the step's elements in the step's
                # order under another shape: the op reshapes it inside its
                # module, where XLA lays the reshape as a bitcast. A torch view
                # outside is a relayout copy of the tensor every call (an
                # expert's w13 [256, 6144, 256] taken as [256, 48, 128, 256]).
                viewed.append(n)
            args.append(x)
            self.roles.append((n, role, det, shp, tdt))
        if weights:
            raise ValueError(f"weights laid but not taken: {sorted(weights)[:8]}")
        self.info["reshaped_in_op"] = len(viewed)
        feed_digest(
            self._bind_h,
            [
                [n, role, det, list(shp), str(tdt)]
                for n, role, det, shp, tdt in self.roles
            ],
        )
        feed_digest(self._bind_h, [self._weights_digest, self.engine_want])
        check_bases([r[0] for r in self.roles], args)
        self.args = args
        self.trig_rows = trig_rows_of(self.roles)
        self.engine_pos = tuple(engine_pos)
        if engine_pos:
            self.info["engine_operands"] = len(engine_pos)
            self.info["engine_bytes"] = int(
                sum(args[i].numel() * args[i].element_size() for i in engine_pos)
            )
            if envs.TPU_MK_ENGINE_CHECK:
                self._engine_content()
        self.scale_rows = (
            sv.scale_stacks() if hasattr(sv, "scale_stacks") else {}
        ) or None
        if self.scale_rows:
            self._scale_plant()
            self.scale_check("bind")
        self.donate = donate
        self.scratch_bufs = scratch
        self.res_form, self.pair_rows, self.res_pos = cut_residual(sv, self.roles)
        # The carried gather's planted buffer ("plant:" + its name, the build's
        # emit.PLANT_IN): the part that holds the level fills its own buffer from
        # this operand before the first layer reads it, so it takes the carried
        # rows, as the driver lays it (emit.Built._input_array).
        plant_in = importlib.import_module("bottomup.core.emit").PLANT_IN
        self.carried_plant = {
            i
            for i, r in enumerate(self.roles)
            if sv.carried and r[0] == plant_in + sv.carried
        }
        self.carried_short = self._carried_short(sv)
        # (getattr: a serve record from a builder before carried_cols lays rows)
        self.carried_cols = (
            0 if self.carried_short else int(getattr(sv, "carried_cols", 0))
        )
        self.carried_width = int(sv.db.hidden) if self.carried_cols else 0
        if self.carried_cols and self.res_form != "whole":
            raise ValueError(
                f"cut step: the carried gather in column blocks with residual "
                f"form {self.res_form!r}: the row-share residual's column "
                f"shares are not laid"
            )
        self.info["carried"] = (
            "short"
            if self.carried_short
            else f"cols {self.carried_cols}"
            if self.carried_cols
            else "plain"
        )
        rot = backbone.layers[0].self_attn.rotary_emb
        self.cos_sin_host = rot.cos_sin_cache.detach().to("cpu")
        pack = bool(envs.TPU_MK_CUT_ROTARY_PACK)
        self.cos_sin, self.cos_sin_pack, laid, reused = lay_rotary(
            self.cos_sin_host,
            self.device,
            pack,
            shared,
            bf16=bool(envs.TPU_MK_CUT_ROTARY_BF16),
        )
        self.info["rotary_bytes_laid"] = laid
        self.info["rotary_bytes_shared"] = reused
        self.info["rotary_dtype"] = str(self.cos_sin.dtype).removeprefix("torch.")
        if pack and self.device.type != "cpu":
            from torch_tpu._internal.compile import tpu_torch_compile as ttc

            # (the layout the gather in fill reads the table in)
            self.info["rotary_layout"] = list(
                ttc.get_default_layout(self.cos_sin.dtype, list(self.cos_sin.shape))[0]
            )
        self._check_trig(sv)
        if envs.TPU_MK_CUT_DIGESTS:
            self.info["digests"] = self._digests(weights_host)
        self._build_cut_op(sv)
        mk_alias.bind_check(self, args)
        # The front piece through the fill kernel where it lays this step's
        # forms; mk_fill_kernel.refusal names the form it does not, and the
        # step then takes the torch fill.
        consumed = frozenset(r[0] for r in self.roles) | frozenset(
            n for n, _ln in (self.step_pack or {}).get("members", ())
        )
        why = MFK.refusal(self.spec, geometry, rows, consumed)
        self.front = None
        if why is None:
            self.front = MF.FrontOp(
                self.spec,
                self.table_lens,
                geometry,
                rows,
                check=bool(envs.TPU_MK_CUT_TABLE_CHECK),
                stamp=bool(self.spec.get("sum_live")),
            )
            self.front.register()
        self.info["front"] = json.loads(MF.describe(self.front, why))
        logger.info(
            "MK_FRONT %s",
            json.dumps({"rank": rank, "rows": rows, **self.info["front"]}),
        )
        self.info.update(
            bind_s=round(time.monotonic() - t0, 1),
            operands=len(sv.order),
            outputs=len(sv.outs),
            parts=len(sv.builts),
            donated=len(donate),
            scratch_bytes=int(
                sum(v.numel() * v.element_size() for v in scratch.values())
            ),
        )
        DM = importlib.import_module("bottomup.compose.decode_mla")
        QI = importlib.import_module("bottomup.templates.qsa_index")
        # (the staged index records' layout, qsa_index.dsa_stage_records)
        self.stage_rows, self.page_rows = int(QI.STAGE_ROWS), int(QI.DSA_PAGE_ROWS)
        self.stage_slabs = {
            c: int(DM.stage_slabs(sv.db, c))
            for c in sv.kinds
            if DM.is_mla(sv.db, c) and DM.staged(sv.db, c)
        }
        self.exit, self.pair = sv.exit, list(sv.pair)
        self.out_pos = {o: k for k, o in enumerate(sv.outs)}
        self.xn_pos = next(
            (
                i
                for i, r in enumerate(self.roles)
                if self.exit == "normed" and self.pair and r[0] == self.pair[0]
            ),
            None,
        )
        self.info["exit"] = self.exit
        self.info["res_form"] = self.res_form
        self._flags_bind()
        if envs.TPU_MK_RO_DIGEST:
            self.ro_digest_bind()
        feed_digest(
            self._bind_h,
            [
                self.composed.export_key,
                self.stage_slabs,
                self.exit,
                self.pair,
                self.res_form,
                self.pair_rows,
                self.res_pos,
                sorted(self.carried_plant),
                self.carried_cols,
                self.scale_rows,
                self.out_pos,
            ],
        )
        self.info["compose"] = dict(
            self.composed.record(), bind_digest=self._bind_h.hexdigest()[:24]
        )
        logger.info(
            "MK_COMPOSE_CACHE %s",
            json.dumps(
                dict(
                    rank=rank,
                    rows=int(self.spec["rows"]),
                    export_key=self.composed.export_key,
                    **self.info["compose"],
                )
            ),
        )
        logger.info("Decode megakernel cut step bound (rank %d): %s", rank, self.info)
        # Every table and operand is laid: the build goes (see _build_cut_op).
        self.serve = None
        del sv
        gc.collect()
        # (the freed build's pages back to the system: the step's compile
        # comes next, on every worker of the host at once)
        ctypes.CDLL("libc.so.6").malloc_trim(0)

    def _flag_readbacks(self, sv) -> None:
        """What the step's flags output holds after the union's rows and what
        the read-back reads of the own-token patch (design 23.4) and of the
        DSA index guards (ruling 279), taken before the build, whose stored
        step's output and sidecar are checked against them (_union_output)."""
        self.own_rb: dict[str, Any] = (
            sv.own_readback()
            if hasattr(sv, "own_readback")
            else {"flags": [], "slots": [], "buffer": None}
        )
        self.info["own_readback"] = {
            "flags": len(self.own_rb["flags"]),
            "slots": [(e["slot"], e["layer"], e["kind"]) for e in self.own_rb["slots"]],
        }
        self.own_flag_rows = tuple(getattr(sv, "own_flag_rows", ()) or ())
        # (a builder line before the guards has neither: its step returns no
        # guard rows)
        self.guard_rb: dict[str, Any] = (
            sv.guard_readback()
            if hasattr(sv, "guard_readback")
            else {"flags": [], "flag_layers": {}, "words": {}}
        )
        self.guard_flag_rows = tuple(getattr(sv, "guard_flag_rows", ()) or ())
        self.info["guard_rows"] = list(self.guard_flag_rows)
        # (a builder line before the per-lane form has no counters rows, and
        # one before the selection digests no digest rows)
        self.counter_flag_rows = tuple(getattr(sv, "counter_flag_rows", ()) or ())
        self.counter_rb: dict[str, Any] = (
            sv.counter_readback()
            if self.counter_flag_rows
            else {"counters": [], "words": {}}
        )
        self.digest_flag_rows = self._digest_rows(sv)
        if self.counter_flag_rows:
            self.info["counter_rows"] = list(self.counter_flag_rows)
        if self.digest_flag_rows:
            self.info["digest_rows"] = [list(d) for d in self.digest_flag_rows]
        # (a builder line before the row quarantine has no quarantine rows)
        self.quar_flag_rows = tuple(getattr(sv, "quar_flag_rows", ()) or ())
        if self.quar_flag_rows:
            self.info["quar_rows"] = list(self.quar_flag_rows)
        self._core_flags(sv)

    def _core_flags(self, sv) -> None:
        """The MLA cores' overflow flags the step takes as operands
        (decode_mla.names "flag": serving-roofline mla_core writes its test
        of the records' live tiles against the cap there), in the step's kind
        order, with each kind's model layers; none where the step takes no
        such operand."""
        DM = importlib.import_module("bottomup.compose.decode_mla")
        order = set(sv.order)
        names, layers, kinds = [], {}, {}
        for c in sv.kinds:
            if not DM.is_mla(sv.db, c):
                continue
            n = DM.names(c)["flag"]
            if n in order:
                names.append(n)
                layers[n] = [int(x) for x in sv.layers_by_kind[c]]
                kinds[n] = c
        self.core_flag_rows, self.core_layers = tuple(names), layers
        self.core_ordinals = {}
        if not names:
            return
        self.info["core_flag_rows"] = list(names)
        MC = importlib.import_module("bottomup.templates.mla_core")
        # (a builder before the span and grid reads' OR writes every kind's
        # test into every word: no word holds an ordinal)
        flag_or = getattr(MC, "flag_or", None)
        if flag_or is not None:
            self.core_ordinals = {
                n: int(MC.FLAG_ORDINAL)
                for n, c in kinds.items()
                if flag_or(DM.cfg_of(sv.db, c))
            }
        if self.core_ordinals:
            self.info["core_flag_ordinals"] = sorted(self.core_ordinals)

    @staticmethod
    def _digest_rows(sv) -> tuple[tuple[str, int], ...]:
        """The selection digests' operands and each one's rows a rank, in the
        order the step's flags output holds them after the counters rows:
        CutServe.digest_flag_rows and digest_readback's rows, or on a builder
        that names them only on its step function (fn.digest_rows), each
        operand's rows as the build lays it (CutServe.part_ops)."""
        names = getattr(sv, "digest_flag_rows", None)
        if names is None:
            names = getattr(getattr(sv, "fn", None), "digest_rows", ())
        names = [str(n) for n in names or ()]
        if not names:
            return ()
        if hasattr(sv, "digest_readback"):
            rb = sv.digest_readback()
            if list(rb["digests"]) != names:
                raise ValueError(
                    f"digest rows {names} are not the digest read-back's "
                    f"{list(rb['digests'])}"
                )
            per = {n: int(rb["rows"][n]) for n in names}
        else:
            per = {n: int(sv.part_ops[n][0][0]) for n in names}
        return tuple((n, per[n]) for n in names)

    def _union_bind(self, sv, backbone) -> None:
        """The gathered read's tile cap of every MLA kind as the build lays it,
        which is the stored step's (its key holds the builder's rev and the
        config), refused unless it is the bound for the kind's requests
        (ruling 120.1: a cap sized from a step never binds again); and the
        reader of the union's flags where the step returns them
        (`CutServe.flag_rows` labels a rank's rows). A step that runs a union
        call (a kind with S1b operands in the fill spec, `spec["s1b"]`) and
        returns no flags is refused; one with no union call has no reader."""
        DM = importlib.import_module("bottomup.compose.decode_mla")
        db, spec = sv.db, self.spec
        topk = int(backbone.config.index_topk)
        caps, bounds, bad = {}, {}, []
        for c in sv.kinds:
            if not DM.is_mla(db, c) or DM.read_form(db, c) != "gathered":
                continue
            cfg = DM.cfg_of(db, c)
            args = (cfg.req_cap, cfg.T, topk, spec["ctx_cap"], spec["world"])
            split, exact = MT.union_tiles_bound(*args), MT.union_tiles_exact(*args)
            caps[c] = int(cfg.tiles_cap)
            if caps[c] == exact:
                bounds[c] = "exact"
            elif caps[c] == split:
                bounds[c] = "split"
            else:
                bad.append(
                    f"{c}: {caps[c]}, the bound {split} at an even split or "
                    f"{exact} exact ({cfg.req_cap} requests)"
                )
        if bad:
            raise ValueError(
                f"{self.config_path}: the gathered read's tile cap is not a bound "
                f"(ruling 120.1; top-k {topk}, {spec['world']} members): "
                + "; ".join(bad)
            )
        self.info["union_caps"] = caps
        self.info["union_bounds"] = bounds
        if MT.UNION_FLAGS not in sv.outs:
            # (the S1b call lays the bucket from the step's selection and skips
            # a request past the cap; its flag reaches the engine only through
            # this output)
            unioned = sorted(spec.get("s1b", {}))
            if unioned:
                raise ValueError(
                    f"{self.config_path}: the step runs the gathered read's union "
                    f"for kinds {unioned} but returns no {MT.UNION_FLAGS}, so a "
                    "request the union skips would serve undetected (ruling 120.2)"
                )
            self.union = None
            self.info["union_flags"] = None
            logger.info(
                "Decode megakernel cut step (rank %d): the step runs no union "
                "call and returns no union flags",
                self.rank,
            )
            return
        self.union = MT.UnionFlags(sv.flag_rows, caps, spec["world"], ranks=tp_ranks())
        self.info["union_flags"] = len(self.union.labels)

    def _union_output(self, sv, stored) -> int | None:
        """The union flags' place among the stored step's outputs, its out
        aval checked (int32, [ranks x the rows CutServe.flag_rows labels, at
        least the flag word]); None where the step returns none."""
        if self.union is None:
            return None
        k = list(sv.outs).index(MT.UNION_FLAGS)
        av = stored.out_avals[k]
        # (with the own-token flags' rows after the union's where the step
        # returns them, CutServe.own_flag_rows)
        shp = tuple(int(v) for v in av.shape)
        rows = self._flag_rows()
        side = (self.export_meta or {}).get("flag_rows")
        if side is not None and tp_ranks() * _flag_row_count(side) != (
            shp[0] if shp else 0
        ):
            # (a record that does not count its own module's rows is not the
            # module's: the output's rows are checked alone)
            logger.warning(
                "cut step: the export's sidecar records flag rows %s, not the "
                "%s rows of its flags output; checked by the output",
                side,
                list(shp),
            )
            side = None
        if side is not None and side != rows:
            # (the export's own record of its rows: a reader that lays other
            # rows does not bind it)
            raise ValueError(
                f"{MT.UNION_FLAGS}: the export's sidecar records flag rows "
                f"{side}, the builder {rows}"
            )
        n = _flag_row_count(rows)
        if (
            str(av.dtype) != "int32"
            or len(shp) != 2
            or shp[0] != tp_ranks() * n
            or shp[1] <= MT.FLAG_RAISED
        ):
            more = ""
            if "counter" in rows or "digest" in rows:
                n_digest = sum(r for _n, r in rows.get("digest", ()))
                more = (
                    f", {len(rows.get('counter', ()))} counters and {n_digest} "
                    "digest rows after them"
                )
            raise ValueError(
                f"{MT.UNION_FLAGS}: the stored step's output is {list(shp)} "
                f"{av.dtype}, not int32 [{tp_ranks() * n}, > {MT.FLAG_RAISED}] "
                f"({rows['union']} union, {len(rows['own'])} own-token and "
                f"{len(rows['guard'])} guard rows a rank{more})"
            )
        self.flag_width = shp[1]
        return k

    def _flag_rows(self) -> dict[str, Any]:
        """The rows a rank's flags output holds, in order, as the export's
        sidecar records them: the union's counts rows, the own-token flags',
        the guards', and where the step returns them the per-lane counters'
        and the selection digests' ([operand, rows a rank] each)."""
        rows: dict[str, Any] = {
            "union": len(self.union.labels) if self.union is not None else 0,
            "own": list(self.own_flag_rows),
            "guard": list(self.guard_flag_rows),
        }
        if self.counter_flag_rows:
            rows["counter"] = list(self.counter_flag_rows)
        if self.digest_flag_rows:
            rows["digest"] = [[n, r] for n, r in self.digest_flag_rows]
        if self.quar_flag_rows:
            rows["quar"] = list(self.quar_flag_rows)
        return rows

    def _flags_bind(self) -> None:
        """The step's flag reader (MT.StepFlags): the union's rows where the
        step returns them, then each patching kind's own-token flag where
        TPU_MK_CUT_OWN_FLAGS asks, read from its operand after the call; None
        with neither."""
        spec = self.spec
        # Where the step returns the own-token flags as rows of its flags
        # output (CutServe.own_flag_rows), they are read with the union's from
        # that output, every step; else from their operands after the call
        # where TPU_MK_CUT_OWN_FLAGS asks.
        out_rows = list(self.own_flag_rows)
        self.own_out = bool(out_rows)
        if self.own_out and out_rows != list(self.own_rb["flags"]):
            raise ValueError(
                f"own-token flag rows {out_rows} are not the read-back's flags "
                f"{list(self.own_rb['flags'])}"
            )
        names = out_rows or (
            list(self.own_rb["flags"]) if envs.TPU_MK_CUT_OWN_FLAGS else []
        )
        own = None
        if names:
            # (an older build's read-back names no layers: the message gives
            # the ordinal alone)
            layers = self.own_rb.get("flag_layers", {})
            own = MT.OwnFlags(names, layers, spec["world"], ranks=tp_ranks())
            pos = {r[0]: i for i, r in enumerate(self.roles)}
            self.own_pos = tuple(pos[n] for n in names)
        guard = None
        g_names = list(self.guard_flag_rows)
        if g_names:
            if g_names != list(self.guard_rb["flags"]):
                raise ValueError(
                    f"guard rows {g_names} are not the guard read-back's flags "
                    f"{list(self.guard_rb['flags'])}"
                )
            # (the guards' rows follow the own-token rows in the step's flags
            # output, which the reader takes whole only with those rows in it)
            if self.union is None or (names and not self.own_out):
                after = "no union rows" if self.union is None else "its own-token rows"
                raise ValueError(
                    f"guard rows {g_names}: the step returns them after {after}, "
                    "which this reader does not take from the flags output"
                )
            # (a split index's guard records its share's request: the reader
            # names its slot from the rank's share, GuardFlags.hits)
            g_shares = {
                f"{spec['dsa'][c]['prefix_i']}_guard": (int(spec["dsa"][c]["ireq"]), ps)
                for c, ps in self.share_positions.items()
            }
            guard = MT.GuardFlags(
                g_names,
                self.guard_rb.get("flag_layers", {}),
                self.guard_rb.get("words", {}),
                spec["world"],
                ranks=tp_ranks(),
                shares={n: v for n, v in g_shares.items() if n in g_names},
            )
            pos = {r[0]: i for i, r in enumerate(self.roles)}
            missing = [n for n in g_names if n not in pos]
            if missing:
                # (a guard the wrapper cannot clear after the warm-up stays
                # raised from a warm-up hit)
                raise ValueError(f"guard rows {missing}: no operand of the step")
            self.guard_pos = tuple(pos[n] for n in g_names)
        counters = None
        c_names = list(self.counter_flag_rows)
        n_digest = sum(r for _n, r in self.digest_flag_rows)
        # (the counters' and digests' rows follow the guard rows, so the reader
        # takes them as the guards' from the flags output whole)
        if (c_names or n_digest) and (
            self.union is None or (names and not self.own_out)
        ):
            after = "no union rows" if self.union is None else "its own-token rows"
            raise ValueError(
                f"counter rows {c_names} and {n_digest} digest rows: the step "
                f"returns them after {after}, which this reader does not take "
                "from the flags output"
            )
        if c_names:
            if c_names != list(self.counter_rb["counters"]):
                raise ValueError(
                    f"counter rows {c_names} are not the counter read-back's "
                    f"{list(self.counter_rb['counters'])}"
                )
            counters = MT.CounterRows(
                c_names, self.counter_rb["words"], ranks=tp_ranks()
            )
            pos = {r[0]: i for i, r in enumerate(self.roles)}
            missing = [n for n in c_names if n not in pos]
            if missing:
                # (a counter the wrapper cannot clear carries its count into
                # every later step's read)
                raise ValueError(f"counter rows {missing}: no operand of the step")
            self.counter_pos = tuple(pos[n] for n in c_names)
        core = None
        k_names = list(self.core_flag_rows)
        if k_names:
            pos = {r[0]: i for i, r in enumerate(self.roles)}
            missing = [n for n in k_names if n not in pos]
            if missing:
                raise ValueError(f"core flags {missing}: no operand of the step")
            core = MT.CoreFlags(
                k_names,
                self.core_layers or {},
                spec["world"],
                ranks=tp_ranks(),
                ordinals=self.core_ordinals,
            )
            self.core_pos = tuple(pos[n] for n in k_names)
        quar = None
        q_names = list(self.quar_flag_rows)
        if q_names:
            # (the quarantine rows follow the digest rows in the step's flags
            # output, which the reader takes whole only with the union's and
            # the own-token rows in it)
            if self.union is None or (names and not self.own_out):
                after = "no union rows" if self.union is None else "its own-token rows"
                raise ValueError(
                    f"quarantine rows {q_names}: the step returns them after "
                    f"{after}, which this reader does not take from the flags "
                    "output"
                )
            pos = {r[0]: i for i, r in enumerate(self.roles)}
            missing = [n for n in q_names if n not in pos]
            if missing:
                # (a quarantine row the wrapper cannot clear after the warm-up
                # stays raised from a warm-up row)
                raise ValueError(f"quarantine rows {missing}: no operand of the step")
            quar = MT.QuarFlags(q_names, int(spec["rows"]), tp_ranks())
            if self.share0 != self.rank * quar.per_rank:
                # (the reader maps rank r's bit i to row r x rows/ranks + i)
                raise ValueError(
                    f"quarantine rows: rank {self.rank}'s row share starts at "
                    f"{self.share0}, not {self.rank * quar.per_rank}"
                )
            self.quar_pos = tuple(pos[n] for n in q_names)
        if self.union is None and own is None and core is None:
            self.flags = None
            self.info["step_flags"] = None
            return
        if spec["member"] != self.rank % spec["world"]:
            raise ValueError(
                f"rank {self.rank}: DCP member {spec['member']}, the step flags "
                f"reader takes rank % {spec['world']}"
            )
        self.flags = MT.StepFlags(
            self.union, own, self.flag_width, guard, counters, n_digest, core, quar
        )
        self.info["step_flags"] = {"union": self.flags.n_union, "own": len(names)}
        if g_names:
            self.info["step_flags"]["guard"] = len(g_names)
        if c_names:
            self.info["step_flags"]["counter"] = len(c_names)
        if n_digest:
            self.info["step_flags"]["digest"] = n_digest
        if k_names:
            self.info["step_flags"]["core"] = len(k_names)
        if q_names:
            self.info["step_flags"]["quar"] = len(q_names)

    def take_flags(self) -> torch.Tensor:
        """This rank's flag rows of the step (MT.StepFlags): the last call's
        union rows, taken once, then each own-token flag's words read from its
        operand after the call (the patch writes them in place), then each MLA
        core's overflow flag read from its operand after the call."""
        parts = []
        if self.union is not None:
            t, self.flags_dev = self.flags_dev, None
            if t is None:
                raise RuntimeError(
                    "cut op: no union flags from the step (the op's body did not "
                    "run eagerly since the last take)"
                )
            parts.append(t)
        # (with own_out the step's flags output holds the own-token flags'
        # rows after the union's: nothing of them read after the call)
        if not self.own_out:
            if self.own_pos and self.own_views is None:
                self.own_views = self._own_flag_views()
            if self.own_views:
                # (the words past MT.OWN_WORDS are the operand's own, and
                # MT.OwnFlags reads only the first OWN_WORDS)
                parts += self.own_views
            elif self.own_pos:
                own = torch.stack(
                    [
                        self.args[i][0, : MT.OWN_WORDS].to(torch.int32)
                        for i in self.own_pos
                    ]
                )
                parts.append(
                    torch.nn.functional.pad(own, (0, self.flag_width - MT.OWN_WORDS))
                )
        if self.core_pos:
            if self.core_views is None:
                self.core_views = self._own_flag_views(self.core_pos)
            if self.core_views:
                parts += self.core_views
            else:
                core = torch.stack(
                    [self.args[i][0, :1].to(torch.int32) for i in self.core_pos]
                )
                parts.append(torch.nn.functional.pad(core, (0, self.flag_width - 1)))
        return parts[0] if len(parts) == 1 else torch.cat(parts)

    def _own_flag_views(self, at: tuple[int, ...] | None = None) -> list[torch.Tensor]:
        """Each own-token flag operand's (or each operand at positions `at`)
        first row, `flag_width` words, as a view; none where an operand is no
        int32 matrix that wide. The operands keep their buffers for the op's
        life (no index pool is one), so the views stay theirs."""
        views = []
        for i in self.own_pos if at is None else at:
            a = self.args[i]
            if (
                a is None
                or a.dtype != torch.int32
                or a.dim() != 2
                or a.shape[1] < self.flag_width
            ):
                return []
            views.append(a[0:1, : self.flag_width])
        return views

    def clear_own_flags(self) -> None:
        """Zeroes the own-token flags, the guards, the counters, the MLA
        cores' overflow flags and the quarantine rows: the patch, the index
        and the quarantine set one on a miss, a hit or a zeroed row and
        nothing else clears it, so a raised one stays raised (and a count
        stays counted). Each core writes its flag at every layer, so a served
        step overwrites a warm-up's raised core flag before its read either
        way."""
        for i in (
            self.own_pos
            + self.guard_pos
            + self.counter_pos
            + self.core_pos
            + self.quar_pos
        ):
            self.args[i].zero_()

    def clear_counters(self) -> None:
        """Zeroes the per-lane DSA form's counters (ruling 316 P6): each owner
        adds its marked rows to its operand and nothing else clears it, so a
        count left in place is read again by every later step."""
        for i in self.counter_pos:
            self.args[i].zero_()

    def _digests(self, host: dict) -> dict:
        """The bind check on this rank (`bind_digests`): every weight and
        expert operand as the op takes it, read back from the device and
        digested on the host, the weights against their host arrays' digests
        before the upload, and against TPU_MK_CUT_DIGESTS_REF where one is
        given. Keeps the digests by operand (digests_bound)."""
        if self.device.type == "cpu":
            return {"skipped": "not a TPU"}
        rep = bind_digests(
            self.roles, self.args, host, self.rank, envs.TPU_MK_CUT_DIGESTS_REF
        )
        self.digests_bound = rep["digests"]
        return rep["summary"]

    def _build_cut_op(self, sv) -> None:
        """The custom op over the TP group: the cut step's function re-jitted
        with the returned index pools donated."""
        import jax
        from jax.sharding import NamedSharding
        from jax.sharding import PartitionSpec as P
        from torch_tpu._internal.pallas import get_pallas_mesh
        from torch_tpu._internal.pallas import pallas as pallas_impl

        from vllm_torchtpu.distributed.sharded_jax_op import _callable_cls_and_kwargs

        mesh = get_pallas_mesh(axis_names=(AXIS,), mesh_shape=(tp_ranks(),))
        # (None where the compose came from its entry, which keeps no step
        # function: that bind takes the stored module, _lowered_step)
        step = sv.fn.__wrapped__ if sv.fn is not None else None
        n_all = len(sv.order)
        out_specs = tuple(P(AXIS) for _ in sv.outs)
        donate = tuple(self.donate)
        in_sharding = NamedSharding(mesh, P(AXIS))

        reshape_to = {
            i: (int(shp[0]) * tp_ranks(),) + tuple(int(v) for v in shp[1:])
            for i, ((n, role, det, shp, tdt), a) in enumerate(
                zip(self.roles, self.args)
            )
            if a is not None and _jax_shape(a) != tuple(int(v) for v in shp)
        }

        def placed(*a):
            # Each operand on its sharding before the shard_map, as the
            # engine's own mesh ops do: the SPMD partitioner torch_tpu compiles
            # the step with takes the kernels' sharding from these. An operand
            # in the engine's shape takes the step's here (a bitcast).
            if step is None:
                raise ValueError(
                    f"cut step: the compose came from its entry "
                    f"({self.composed.name}), which keeps no step function to "
                    "trace, and the stored module is not taken"
                )
            xs = [jax.device_put(x, in_sharding) for x in a]
            return step(
                *[
                    x.reshape(reshape_to[i]) if i in reshape_to else x
                    for i, x in enumerate(xs)
                ]
            )

        jit_fn = jax.jit(
            placed,
            donate_argnums=donate,
            out_shardings=tuple(NamedSharding(mesh, s) for s in out_specs),
            keep_unused=True,
        )
        avals = []
        for (n, role, det, shp, tdt), a in zip(self.roles, self.args):
            loc = _jax_shape(a) if a is not None else tuple(shp)
            jdt = _jax_dtype(tdt if a is None else a.dtype)
            avals.append(
                jax.ShapeDtypeStruct(
                    (loc[0] * tp_ranks(),) + loc[1:], jdt, sharding=in_sharding
                )
            )
        stored = self._lowered_step(sv, jit_fn, avals, donate)
        self.composed.save(sv, self.info["export_key"])
        self._share_words_bind(self.info.get("share_rule"))
        self.out_meta = [
            ((o.shape[0] // tp_ranks(),) + tuple(o.shape[1:]), torch_dtype(o.dtype))
            for o in stored.out_avals
        ]
        self.flags_pos = fpos = self._union_output(sv, stored)
        trace_key = pallas_impl._get_kernel_invocation_key(
            f"glm_mk_cut_{id(step)}", [], {"donate_argnums": donate, "n": n_all}
        )
        cls, kw = _callable_cls_and_kwargs(out_specs)
        # One custom op and one registered kernel a bucket: vLLM splits each
        # bucket's step at its own op, and torch_tpu keeps a kernel by name.
        b = int(self.spec["rows"])
        op_name = f"glm_mk::cut_b{b}"
        self.info["op_name"] = op_name
        # Run eagerly between the step's compiled pieces (TPU_MK_CUT_SPLIT), the
        # op donates nothing: a donated index pool is invalid afterwards, and
        # the piece after the op copies the op's output back into it. The
        # module aliases those outputs may-alias, so the call then writes
        # fresh buffers.
        self.split_op = op_name if envs.TPU_MK_CUT_SPLIT else None
        self.callable = cls(
            name="glm_mk_cut" if self.rows is None else f"glm_mk_cut_b{b}",
            jit_fn=jit_fn,
            trace_key=trace_key,
            mesh=mesh,
            input_partition_specs=(P(AXIS),) * n_all,
            static_argnums=(),
            donate_argnums=[] if self.split_op else list(donate),
            **kw,
        )
        # The callable lowers jit_fn through jax.export at its first call; the
        # step lowered above (or loaded) is that module.
        self.callable.exported = lambda *a, **k: stored
        self._preregister(stored)
        # The op runs the registered module: the traced function, and through
        # it the build (tens of GB of host memory a rank), go.
        self.callable.jit_fn = None
        index_of = {n: i for i, n in enumerate(sv.order)}
        self.writes_back = [
            (k, index_of[o[:-1]])
            for k, o in enumerate(sv.outs)
            if o.endswith("@") and o[:-1] in index_of
        ]
        callable_ = self.callable
        if (
            envs.TPU_MK_CUT_FAST_CALL
            and type(callable_) is pallas_impl.JaxCallable
            and not callable_.input_output_aliases
        ):
            callable_ = _FastCall(callable_, pallas_impl)
        self.info["fast_call"] = isinstance(callable_, _FastCall)
        if envs.TPU_MK_CUT_COMPILE_SLOTS > 0:
            callable_ = _SlotFirstCall(callable_, envs.TPU_MK_CUT_COMPILE_SLOTS)
            self.info["compile_slots"] = envs.TPU_MK_CUT_COMPILE_SLOTS
        out_meta = self.out_meta
        me = self
        if self.split_op and envs.TPU_MK_CUT_REBIND:
            # In place, as the design has it: the index pools go in donated and
            # each pool's handle takes the op's output buffer (set_), so the
            # engine reads the pool the op wrote and nothing is copied back.
            # The op then returns only the outputs that are no pool.
            self.callable.donate_argnums = list(donate)
            wb = list(self.writes_back)
            kept = [k for k in range(len(out_meta)) if k not in {k_ for k_, _ in wb}]
            self.out_kept = kept
            self.writes_back = []
            logged: list[bool] = []
            alias_checked: list[bool] = []

            @torch.library.custom_op(op_name, mutates_args=("xs",))
            def op(xs: list[torch.Tensor]) -> list[torch.Tensor]:
                if not alias_checked:
                    alias_checked.append(True)
                    mk_alias.first_call(me, xs)
                # The pools are registered with tpu-raiden by HBM address: the
                # donated pool's output must be the pool's own buffer (the
                # module's alias entries), so set_ only refreshes the handle.
                before = [xs[i].untyped_storage().data_ptr() for _, i in wb]
                if me.words_tap is not None:
                    me._share_words_read(xs)
                if me.tap is not None:
                    me._tap_before(xs)
                outs = list(callable_(*xs))
                if fpos is not None:
                    me.flags_dev = outs[fpos]
                if me.tap is not None:
                    me._tap_after(xs)
                moved = [
                    (i, a, outs[k].untyped_storage().data_ptr())
                    for (k, i), a in zip(wb, before)
                    if outs[k].untyped_storage().data_ptr() != a
                ]
                if moved:
                    raise RuntimeError(
                        f"cut op: {len(moved)} index pools came back at another HBM "
                        f"address (operand, before, after): {moved[:4]}"
                    )
                if not logged:
                    logged.append(True)
                    logger.info(
                        "cut op: the %d index pools kept their HBM addresses "
                        "through the call (first: %#x)",
                        len(wb),
                        before[0] if before else 0,
                    )
                for k, i in wb:
                    xs[i].set_(outs[k])
                return [outs[k] for k in kept]

            @op.register_fake
            def _(xs):
                return [
                    torch.empty(
                        out_meta[k][0], dtype=out_meta[k][1], device=xs[0].device
                    )
                    for k in kept
                ]

            self.op = op
            self.info["index_pools"] = "rebound in place"
            return

        self.out_kept = None

        spans_logged: list[bool] = []
        fresh: dict[int, torch.Tensor] = {}
        fresh_layers = set(envs.TPU_MK_CUT_FRESH_LAYERS)
        metered: list[bool] = []
        moe_timed: list[bool] = []
        alias_checked: list[bool] = []

        @torch.library.custom_op(op_name, mutates_args=())
        def op(xs: list[torch.Tensor]) -> list[torch.Tensor]:
            if not alias_checked:
                alias_checked.append(True)
                mk_alias.first_call(me, xs)
            if envs.TPU_MK_CUT_ADDR_LOG and not spans_logged:
                spans_logged.append(True)
                me._log_spans(xs)
                if fresh_layers:
                    fresh.update(me._fresh_experts(xs, fresh_layers))
            if fresh:
                xs = [fresh.get(i, x) for i, x in enumerate(xs)]
            if me.words_tap is not None:
                me._share_words_read(xs)
            if me.tap is not None:
                me._tap_before(xs)
            pre = None
            if envs.TPU_MK_CUT_OPLOOP and me._oploop_due():
                pre = me._oploop_pre(xs)
            outs = list(callable_(*xs))
            me.calls += 1
            if pre is not None:
                me._oploop_after(callable_, xs, outs, pre)
                del pre
            if envs.TPU_MK_CUT_METER and not metered:
                # (after the op's own first call, so its module is loaded)
                metered.append(True)
                me._meter(xs)
            if envs.TPU_MK_CUT_MOEITEM and not moe_timed:
                moe_timed.append(True)
                me._moe_item(xs)
            if fpos is not None:
                # (the op runs eagerly between the step's compiled pieces,
                # TPU_MK_CUT_SPLIT, so these are the call's own buffers)
                me.flags_dev = outs[fpos]
            if me.tap is not None:
                me._tap_after(xs)
            return outs

        @op.register_fake
        def _(xs):
            return [torch.empty(s, dtype=d, device=xs[0].device) for s, d in out_meta]

        self.op = op
        if not self.writes_back:
            self.info["index_pools"] = "written in place"
        else:
            self.info["index_pools"] = "copied back" if self.split_op else "donated"

    # Operand roles TPU_MK_CUT_OPLOOP neither snapshots nor restores: weights,
    # experts and the engine tensors taken in place, which the op only reads
    # (mk_alias.check_engine refuses a module that may write one), and the
    # pools, where the op writes the step's own pages (the same bytes on every
    # call from the same state).
    OPLOOP_KEEP_ROLES = frozenset({"expert", "weight", "engine", "pool", "index"})

    def _oploop_first(self) -> bool:
        """Whether this call is the first served one and phases are set for it
        (TPU_MK_CUT_OPLOOP_CALLS; empty: only armed phases run)."""
        return (
            self.served
            and not self.oploop_done
            and bool(envs.TPU_MK_CUT_OPLOOP_CALLS.strip())
        )

    def _oploop_due(self) -> bool:
        """Whether TPU_MK_CUT_OPLOOP runs phases after this call."""
        return self._oploop_first() or self.oploop_rearm > 0

    def _oploop_pre(self, xs) -> dict[int, torch.Tensor]:
        """Host copies of the operands the op may write in place, taken before
        its own call: every operand but the weights, experts and pools (about
        0.1 GB a rank). Host copies, so finding which ones the call wrote runs
        no device op of its own."""
        return {
            i: x.to("cpu", copy=True)
            for i, (r, x) in enumerate(zip(self.roles, xs))
            if r[1] not in self.OPLOOP_KEEP_ROLES and x is not None
        }

    def _oploop_after(self, call, xs, outs, pre) -> list[dict] | None:
        """TPU_MK_CUT_OPLOOP after one of the op's own calls: the phases of
        TPU_MK_CUT_OPLOOP_CALLS at the first call after the adapter's warm-up
        (a served step's operands; the warm-up runs dummy rows), and one armed
        phase (MkEngine.oploop_rearm) at the first call after arming. `pre`
        holds the operands as the own call took them (_oploop_pre)."""
        if pre is None:
            return None
        if self._oploop_first():
            self.oploop_done = True
            ns = [int(v) for v in envs.TPU_MK_CUT_OPLOOP_CALLS.split(",") if v.strip()]
            return self._oploop(call, xs, outs, ns, pre)
        if self.oploop_rearm > 0:
            n, self.oploop_rearm = self.oploop_rearm, 0
            kind, self.oploop_kind = self.oploop_kind, "loop"
            return self._oploop(call, xs, outs, [n], pre, kind=kind)
        return None

    def _oploop(
        self, call, xs, outs, ns: list[int], pre, kind: str = "loop"
    ) -> list[dict]:
        """The op's module run alone on the operands of one served call
        (TPU_MK_CUT_OPLOOP). The op writes some of its operands in place (the
        residual rows it takes, the gather's records, the own-token flags), so
        before every call the operands its own call changed are put back as
        that call took them, and after the phases as that call left them; the
        pools take the step's own pages again, the same bytes. For each count
        n: n calls, each held until its batch of TPU_MK_CUT_OPLOOP_HOLD calls
        is waited on (a call whose outputs are dropped before it runs is not
        run), then a profile of TPU_MK_CUT_OPLOOP_PROFILE_CALLS calls. The last
        call's outputs are compared with the own call's. Every rank runs the
        same phases, so the module's collectives pair up; each rank logs its
        phases (MK_OPLOOP) and writes them to
        CDK_OUTPUT_DIR/mk-oploop-r<rank>.json.

        `kind` takes the loop apart (an armed phase, MkEngine.oploop_arm):
        "loop" as above; "call", one call with its restore, waited on (the
        call that brings up whatever executable the looped calls take);
        "restore", n restores and no call. Each record carries the allocator's
        account and the executable cache's entry count before and after."""
        import numpy as np
        import torch.distributed as dist

        from vllm_torchtpu.worker import hbm_account

        rank = dist.get_rank() if dist.is_initialized() else 0
        group = None
        if dist.is_initialized():
            from vllm.distributed.parallel_state import get_world_group

            group = get_world_group().cpu_group
        small = min(range(len(outs)), key=lambda k: outs[k].numel())

        def wait(o) -> None:
            # (a call's output reads back once the call has run, and a device
            # runs its calls in order)
            o[small].cpu()

        def barrier() -> None:
            if group is not None:
                dist.barrier(group=group)

        wait(outs)
        changed = _changed_operands({i: xs[i].to("cpu", copy=True) for i in pre}, pre)
        took = {i: pre[i].to(xs[i].device) for i in changed}
        post = {i: xs[i].clone() for i in changed}
        own = [o.to("cpu", copy=True) for o in outs]
        names = [self.roles[i][0] for i in changed]
        restore_bytes = sum(xs[i].numel() * xs[i].element_size() for i in changed)

        def restore() -> None:
            for i in changed:
                xs[i].copy_(took[i])

        def one():
            restore()
            return call(*xs)

        base = call.cal if isinstance(call, _SlotFirstCall) else call
        resolved = base.resolved if isinstance(base, _FastCall) else None
        devices = list(resolved[3]) if resolved else []
        ident = {
            "fingerprint": str(resolved[0]) if resolved else None,
            "device": devices[rank] if rank < len(devices) else None,
            "mesh": devices,
            "restored": names,
            "restored_bytes": restore_bytes,
        }
        hold = max(int(envs.TPU_MK_CUT_OPLOOP_HOLD), 1)
        recs: list[dict] = getattr(self, "oploop_recs", [])
        self.oploop_recs = recs

        def account() -> dict:
            out: dict[str, Any] = {"allocator": hbm_account.allocator_stats()}
            pc = hbm_account.program_cache()
            out["executables"] = pc.get("entries", pc.get("entries_error"))
            out["hbm_summary"] = str(pc.get("summary", pc.get("summary_error")))[:2000]
            return out

        def settle() -> None:
            if changed:
                xs[changed[-1]].reshape(-1)[:1].cpu()

        if kind != "loop":
            before = self.calls
            acc0 = account()
            barrier()
            t0 = time.perf_counter()
            last = None
            n = ns[0] if ns else 0
            if kind == "call":
                last = one()
                wait(last)
                self.calls += 1
            elif kind == "restore":
                for _ in range(n):
                    restore()
                settle()
            else:
                raise ValueError(f"op loop: no phase kind {kind!r}")
            dt = time.perf_counter() - t0
            for i in changed:
                xs[i].copy_(post[i])
            settle()
            tag = "L0" + "abcdefghijklmnopqrstuvwxyz"[self.oploop_phases % 26]
            self.oploop_phases += 1
            rec = {
                "rank": rank,
                "phase": tag,
                "kind": kind,
                "calls": 1 if kind == "call" else 0,
                "restores": n if kind == "restore" else 1,
                "op_calls_before": before,
                **ident,
                "s": dt,
                "same_as_own": _same_outputs(
                    [o.to("cpu", copy=True) for o in last], own
                )
                if last is not None
                else None,
                "account_before": acc0,
                "account_after": account(),
            }
            recs.append(rec)
            logger.info("MK_OPLOOP %s", json.dumps(rec))
            self._oploop_write(recs, rank)
            return recs
        # The restores alone, timed apart from the calls.
        barrier()
        t0 = time.perf_counter()
        for _ in range(20):
            restore()
        settle()
        restore_ms = (time.perf_counter() - t0) / 20 * 1e3
        for n in ns:
            acc0 = account()
            tag = "L0" + "abcdefghijklmnopqrstuvwxyz"[self.oploop_phases % 26]
            self.oploop_phases += 1
            before = self.calls
            barrier()
            t = np.empty(n + 1)
            batches = []
            held: list = []
            last = outs
            t[0] = t_b = time.perf_counter()
            for k in range(n):
                last = one()
                held.append(last)
                t[k + 1] = time.perf_counter()
                if len(held) == hold or k == n - 1:
                    wait(last)
                    t_w = time.perf_counter()
                    batches.append([len(held), (t_w - t_b) / len(held) * 1e3])
                    held = []
                    t_b = t_w
            t_end = t_b
            self.calls += n
            gaps = np.diff(t) * 1e3
            rec = {
                "rank": rank,
                "phase": tag,
                "calls": n,
                "op_calls_before": before,
                **ident,
                "restore_ms": restore_ms,
                "hold": hold,
                "s": t_end - t[0],
                "ms_a_call": (t_end - t[0]) / max(n, 1) * 1e3,
                "enqueue_ms_median": float(np.median(gaps)) if n else None,
                "batch_calls_ms": batches,
                "same_as_own": _same_outputs(
                    [o.to("cpu", copy=True) for o in last], own
                ),
                "kind": "loop",
                "account_before": acc0,
            }
            rec["profile"] = self._oploop_profile(one, wait, barrier, tag, rank)
            rec["account_after"] = account()
            recs.append(rec)
            logger.info("MK_OPLOOP %s", json.dumps(rec))
            self._oploop_write(recs, rank)
        for i in changed:
            xs[i].copy_(post[i])
        settle()
        return recs

    def _oploop_write(self, recs: list[dict], rank: int) -> None:
        path = os.path.join(envs.CDK_OUTPUT_DIR or "/tmp", f"mk-oploop-r{rank}.json")
        try:
            with open(path, "w") as f:
                json.dump(recs, f)
        except OSError:
            pass

    def _oploop_profile(self, one, wait, barrier, tag: str, rank: int):
        """One profile of TPU_MK_CUT_OPLOOP_PROFILE_CALLS calls of `one` (a
        restore and a call) back to back, every call held until the last has
        run, on every rank, with the worker's trace options; the captures of
        the ranks in TPU_MK_CUT_OPLOOP_PROFILE_RANKS stay under
        CDK_OUTPUT_DIR/mk-oploop-xprof/<phase>/rank<rank>, the others' are
        dropped once written."""
        import shutil

        n = envs.TPU_MK_CUT_OPLOOP_PROFILE_CALLS
        if n <= 0:
            return None
        ranks = envs.TPU_MK_CUT_OPLOOP_PROFILE_RANKS.split(",")
        keep = rank in {int(v) for v in ranks if v.strip()}
        root = envs.CDK_OUTPUT_DIR if keep and envs.CDK_OUTPUT_DIR else "/tmp"
        run_dir = os.path.join(root, "mk-oploop-xprof", tag, f"rank{rank}")
        os.makedirs(run_dir, exist_ok=True)
        prof = _oploop_profiler(run_dir)
        before = self.calls
        barrier()
        t0 = time.perf_counter()
        prof.__enter__()
        t1 = time.perf_counter()
        barrier()
        t2 = time.perf_counter()
        held = [one() for _ in range(n)]
        wait(held[-1])
        t3 = time.perf_counter()
        del held
        self.calls += n
        prof.__exit__(None, None, None)
        t4 = time.perf_counter()
        files = sorted(
            os.path.relpath(os.path.join(d, f), run_dir)
            for d, _, fs in os.walk(run_dir)
            for f in fs
        )
        out = {
            "calls": n,
            "op_calls_before": before,
            "start_s": t1 - t0,
            "ms_a_call": (t3 - t2) / n * 1e3,
            "stop_s": t4 - t3,
            "dir": run_dir if keep else None,
            "files": files if keep else len(files),
        }
        if not keep:
            shutil.rmtree(run_dir, ignore_errors=True)
        return out

    def _meter(self, xs, reps: int = 5) -> list[dict]:
        """The HBM read meter on the engine's routed-expert tensors, three arms
        (every rank, ranks 0 and 1, rank 0), each rank logging its own arms
        (TPU_MK_CUT_METER). Each arm runs at two copy counts, c and 4c, and the
        rate is the bytes between them over the time between them, so a cost a
        call that does not grow with the copies (the launch of 16 processes'
        calls at once) drops out. Every call takes another layer's tensor, from
        TPU_MK_CUT_METER_LAYER on, so no two calls have the same operand."""
        import torch.distributed as dist
        from vllm.distributed.parallel_state import get_world_group

        arms = [
            ("all", lambda r: True),
            ("chip0", lambda r: r in (0, 1)),
            ("rank0", lambda r: r == 0),
        ]
        by_what: dict[str, dict[int, torch.Tensor]] = {}
        for (n, role, det, _shp, _tdt), x in zip(self.roles, xs):
            if role == "expert":
                li = int(str(det).strip("()").split(",")[0])
                what = str(det).split(",")[1].strip(" )'")
                by_what.setdefault(what, {})[li] = x
        need = 1 + 2 * reps * len(arms)
        layers = [
            li for li in sorted(by_what["w13"]) if li >= envs.TPU_MK_CUT_METER_LAYER
        ]
        layers = layers[:need]
        if len(layers) < need:
            raise ValueError(f"stream meter: {len(layers)} layers from the first")
        rank = dist.get_rank() if dist.is_initialized() else 0
        group = get_world_group().cpu_group
        recs = []
        for form, what, copies in (("whole", "w13", 8192), ("window", "w2", 65536)):
            ts = by_what[what]
            x0 = ts[layers[0]]
            per = x0.shape[1] * (x0.shape[2] if form == "whole" else 256)
            per *= x0.element_size()
            ops = {c: _meter_op(form, c) for c in (copies, 4 * copies)}
            # (every result is read back, so no call is left unexecuted or
            # still running when the clock stops; both ops compile here, on
            # every rank, so no rank compiles inside an arm)
            for op in ops.values():
                op(x0).cpu()
            for a, (arm, on) in enumerate(arms):
                times = {}
                for k, c in enumerate((copies, 4 * copies)):
                    lo = 1 + (2 * a + k) * reps
                    use = layers[lo : lo + reps]
                    dist.barrier(group=group)
                    if on(rank):
                        t0 = time.perf_counter()
                        got = torch.stack([ops[c](ts[li]) for li in use]).cpu()
                        times[c] = ((time.perf_counter() - t0) / reps, use)
                        if int(got[:, 0, 0].min()) != c:
                            raise RuntimeError(f"stream meter: {got[:, 0, 0].tolist()}")
                    dist.barrier(group=group)
                if on(rank):
                    (t1, u1), (t4, u4) = times[copies], times[4 * copies]
                    rec = {
                        "rank": rank,
                        "form": form,
                        "arm": arm,
                        "copies": [copies, 4 * copies],
                        "layers": [u1, u4],
                        "bytes_a_copy": per,
                        "s_a_call": [t1, t4],
                        "GBps_each": [
                            copies * per / t1 / 1e9,
                            4 * copies * per / t4 / 1e9,
                        ],
                        "GBps_slope": 3 * copies * per / (t4 - t1) / 1e9,
                        "fixed_s": t1 - copies * per * (t4 - t1) / (3 * copies * per),
                    }
                    recs.append(rec)
                    logger.info("MK_METER %s", json.dumps(rec))
        path = os.path.join(envs.CDK_OUTPUT_DIR or "/tmp", f"mk-meter-r{rank}.json")
        try:
            with open(path, "w") as f:
                json.dump(recs, f)
        except OSError:
            pass
        return recs

    def _moe_item(self, xs, calls: int = 5, reps: int = 3) -> list[dict]:
        """One decode MoE layer as a kernel of its own (the file at
        TPU_MK_CUT_MOEITEM, the one the runner runs) on the engine's
        routed-expert tensors of TPU_MK_CUT_MOEITEM_LAYER, over a mesh of the
        step's ranks. Each arm runs at each inner count (the layer repeated inside
        one call), ``calls`` calls back to back ``reps`` times, results read
        back; the time a layer is the slope between inner counts, so the cost
        of a call apart from its layers (every rank's process launching at once) drops
        out. Every call takes rows of its own, uploaded from the host, so no
        two calls have the same operands."""
        import importlib.util

        import jax
        import numpy as np
        import torch.distributed as dist
        from jax.sharding import PartitionSpec as P
        from torch_tpu._internal.pallas import get_pallas_mesh
        from vllm.distributed.parallel_state import get_world_group

        from vllm_torchtpu.distributed.sharded_jax_op import sharded_jax_op

        path = envs.TPU_MK_CUT_MOEITEM
        spec = importlib.util.spec_from_file_location("mk_moe_item", path)
        if spec is None or spec.loader is None:
            raise ValueError(f"moe item: no module at {path}")
        MI = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(MI)
        with open(path, "rb") as f:
            sha1 = hashlib.sha1(f.read()).hexdigest()
        li = envs.TPU_MK_CUT_MOEITEM_LAYER
        ex: dict[str, torch.Tensor] = {}
        for (n, role, det, _shp, _tdt), x in zip(self.roles, xs):
            if role == "expert":
                lj = int(str(det).strip("()").split(",")[0])
                what = str(det).split(",")[1].strip(" )'")
                if lj == li:
                    ex[what] = x
        if sorted(ex) != ["s13", "s2", "w13", "w2"]:
            raise ValueError(f"moe item: layer {li} expert operands {sorted(ex)}")
        dev = ex["w13"].device
        n_exp = int(ex["w13"].shape[0])
        rank = dist.get_rank() if dist.is_initialized() else 0
        group = get_world_group().cpu_group
        rt = np.load(envs.TPU_MK_CUT_MOEITEM_ROUTE)

        def bf16(a) -> torch.Tensor:
            a = np.ascontiguousarray(a)
            if a.dtype == np.uint16:
                return torch.from_numpy(a.view(np.int16)).view(torch.bfloat16).to(dev)
            return torch.from_numpy(a.astype(np.float32)).to(torch.bfloat16).to(dev)

        lr = MI.LR
        mine = np.asarray(rt["x_bf16"]).view(np.uint16)[rank * lr : (rank + 1) * lr]
        gate = bf16(rt["gate_t_bf16"])
        uploads = [0]

        def rows() -> torch.Tensor:
            # (one element set apart a call: the rows differ call to call)
            k = uploads[0]
            uploads[0] += 1
            a = mine.copy()
            a.reshape(-1)[k % a.size] = 0x4479  # bf16 1000.0
            return bf16(a)

        mesh = get_pallas_mesh(axis_names=("d",), mesh_shape=(tp_ranks(),))
        names = ("tab", "x", "gate", "g", "gw", "w13", "w2", "s13", "s2")
        ops: dict = {}

        def op_for(k: int, drop: tuple):
            if (k, drop) not in ops:
                f = MI.build(mesh, e_cap=n_exp, inner=k, drop=drop)

                def fn(tab, x, gate, g, gw, w13, w2, s13, s2):
                    return f(tab, x, gate, g, gw, w13, w2, s13, s2)

                # (jax_op reads the operand types off the signature; this
                # module's annotations are strings under the future import)
                fn.__annotations__ = {v: jax.Array for v in names}
                fn.__annotations__["return"] = jax.Array
                tag = "_".join(drop) or "all"
                ops[(k, drop)] = sharded_jax_op(
                    f"pallas::mk_moe_item_{k}_{tag}",
                    fn,
                    mesh=mesh,
                    input_partition_specs=(P("d"),) * len(names),
                    output_partition_specs=P("d"),
                )
            return ops[(k, drop)]

        routes: dict = {}

        def route(base: str):
            if base not in routes:
                if base == "cap":
                    picks, wts = rt["picks"], rt["weights"]
                else:
                    picks, wts = MI.planted(int(base[1:]), seed=0)
                tab, g, gw, info = MI.tables(picks, wts, n_exp)
                routes[base] = (torch.from_numpy(tab).to(dev), bf16(g), bf16(gw), info)
            return routes[base]

        cuts = {"exch": ("ag", "rs"), "comp": ("compute", "router")}
        inner = [int(v) for v in envs.TPU_MK_CUT_MOEITEM_INNER.split(",")]
        w = (ex["w13"], ex["w2"], ex["s13"], ex["s2"])
        recs = []
        for arm in envs.TPU_MK_CUT_MOEITEM_ARMS.split(","):
            base, *cut = arm.split("-")
            drop = tuple(sorted({p for c in cut for p in cuts.get(c, (c,))}))
            tab, g, gw, info = route(base)
            times = {}
            finite = True
            for k in inner:
                op = op_for(k, drop)
                op(tab, rows(), gate, g, gw, *w).cpu()
                per = []
                for _ in range(reps):
                    dist.barrier(group=group)
                    t0 = time.perf_counter()
                    outs = [op(tab, rows(), gate, g, gw, *w) for _ in range(calls)]
                    got = torch.stack(outs).cpu()
                    per.append((time.perf_counter() - t0) / calls)
                dist.barrier(group=group)
                times[k] = per
                finite = finite and bool(torch.isfinite(got.float()).all())
            med = {k: float(np.median(v)) for k, v in times.items()}
            slopes = {
                f"{a}-{b}": (med[b] - med[a]) / (b - a) * 1e6
                for a, b in zip(inner, inner[1:])
            }
            rec = {
                "rank": rank,
                "arm": arm,
                "drop": list(drop),
                "touched": info["touched"],
                "rows_over_tile": info["rows_over_tile"],
                "layer": li,
                "inner": inner,
                "s_a_call": {str(k): v for k, v in times.items()},
                "layer_us": slopes,
                "finite": finite,
                "item_sha1": sha1,
                "mesh": [int(d.id) for d in mesh.devices.reshape(-1)],
            }
            recs.append(rec)
            logger.info("MK_MOEITEM %s", json.dumps(rec))
        out = os.path.join(envs.CDK_OUTPUT_DIR or "/tmp", f"mk-moeitem-r{rank}.json")
        try:
            with open(out, "w") as f:
                json.dump(recs, f)
        except OSError:
            pass
        return recs

    def _fresh_experts(self, xs, layers) -> dict[int, torch.Tensor]:
        """The routed-expert operands of ``layers`` copied to the host and laid
        again from there, as a host upload lays an array (the same values in the
        client's default layout, in a new allocation); their span records beside
        stock's (TPU_MK_CUT_FRESH_LAYERS)."""
        out: dict[int, torch.Tensor] = {}
        for i, ((n, role, det, _shp, _tdt), x) in enumerate(zip(self.roles, xs)):
            if role != "expert":
                continue
            li = int(str(det).strip("()").split(",")[0])
            if li in layers:
                out[i] = x.cpu().to(x.device)
        if out:
            idx = sorted(out)
            self._log_spans(
                [out[i] for i in idx],
                roles=[self.roles[i] for i in idx],
                tag="fresh",
            )
        return out

    def _log_spans(self, xs, roles=None, tag="") -> None:
        """One line a rank on where the op's operands sit in HBM, the records in
        CDK_OUTPUT_DIR (TPU_MK_CUT_ADDR_LOG)."""
        recs, by_role = operand_spans(self.roles if roles is None else roles, xs)
        rank = os.environ.get("RANK", "?")
        path = os.path.join(
            envs.CDK_OUTPUT_DIR or "/tmp",
            f"mk-operand-spans{'-' + tag if tag else ''}-r{rank}.json",
        )
        try:
            with open(path, "w") as f:
                json.dump({"rank": rank, "by_role": by_role, "operands": recs}, f)
        except OSError as e:
            path = f"not written ({e})"
        logger.info(
            "MK_OPERAND_SPANS%s rank %s weights %s experts %s; records %s",
            f" {tag}" if tag else "",
            rank,
            by_role.get("weight"),
            by_role.get("expert"),
            path,
        )

    def _preregister(self, stored) -> None:
        """Registers the stored module with torch_tpu under a hash of its bytes,
        with the outputs the callable would size, so its first call neither
        prints nor parses the module (gigabytes of text for the full step)."""
        from torch_tpu._internal.pallas import pallas as pallas_impl

        cal = self.callable
        if type(cal) is not pallas_impl.JaxCallable:
            # (another callable class sizes its outputs its own way; it takes
            # the module at its first call)
            return
        blob = stored.mlir_module_serialized
        fp = hashlib.blake2b(blob, digest_size=16).hexdigest()
        pallas_impl.tpu_torch_pallas.register_custom_kernel(
            cal.name, fp, serialized_mlir_module=blob
        )
        proto = [
            torch.empty(
                tuple(a.shape) if a is not None else tuple(shp),
                dtype=a.dtype if a is not None else tdt,
                device="meta",
            )
            for (n, role, det, shp, tdt), a in zip(self.roles, self.args)
        ]
        key = pallas_impl._get_kernel_invocation_key(
            cal.trace_key, proto, {}, cal.static_argnums
        )
        n_out = len(stored.out_avals)
        specs = (
            pallas_impl._normalize_output_partition_specs(
                cal.output_partition_specs, n_out
            )
            or [None] * n_out
        )
        cal.output_shapes[key] = (
            [
                pallas_impl.torch_placeholder(a, mesh=cal.mesh, partition_spec=sp)
                for a, sp in zip(stored.out_avals, specs)
            ],
            stored.out_tree,
        )
        cal.kernel_key_to_mlir_fingerprint[key] = fp
        self.info["registered"] = fp

    def _mixsites_lines(self, name, rec):
        """Rank 0 logs the export's manifest of row-mixing and swallow sites
        (the builder's ``bottomup.core.mixsites`` lines; ``MIXSITES <key>
        UNRECORDED`` where the step was not traced here and its sidecar holds
        none); a builder without the module logs nothing, one without swallow
        sites no swallow line."""
        if self.rank != 0:
            return
        try:
            mx = importlib.import_module("bottomup.core.mixsites")
        except ImportError:
            return
        logger.info("%s", mx.line(name, rec))
        if rec is not None:
            logger.info("%s", mx.why_line(name, rec))
            swallow_line = getattr(mx, "swallow_line", None)
            if swallow_line is not None:
                logger.info("%s", swallow_line(name, rec))
            logger.info("%s", mx.served_gate(rec, name)[1])

    def _share_rule_line(self, rows, read, want, source) -> None:
        """Logs SHARE_RULE read / expected at bind, every bucket: the deal the
        key records (`read`: its sidecar's share_rule record, or the builder's
        where the step is lowered here, which its sidecar then records)
        against the one the bucket's fill spec names (`want`, adapter_rule;
        None for both where the index takes every request), and refuses the
        step where they differ. The bucket's fill then lays the key's rule:
        it is written into the op's fill spec (the builder's spec names only
        "group_extent"), and no env or default picks it."""
        got = None if read is None else read.get("rule")
        self.info["share_rule_bind"] = {"read": got, "expected": want, "from": source}
        line = f"SHARE_RULE read {got} expected {want}"
        if self.rank == 0:
            logger.info("cut step b%d: %s (%s)", rows, line, source)
        if got != want:
            raise ValueError(f"cut step b{rows}: {line} ({source})")
        if got is not None:
            self.spec = {**self.spec, "share_rule": got}

    def _lowered_step(self, sv, jit_fn, avals, donate):
        """The step traced and lowered once, or loaded from the map's export
        folder when an earlier bind of the same step wrote it there."""
        import jax
        import jaxlib

        from vllm_torchtpu.runner import mk_export

        side_off = not sv.db.program.side_effects
        folder = export_folder(self.root)
        # (a builder line before the record of its share order has no
        # share_rule; its order is unknown here, so it is refused)
        rule_of = getattr(sv, "share_rule", None)
        if rule_of is None:
            raise ValueError(
                "cut step: the builder records no share order rule (CutServe."
                "share_rule); this wrapper orders by " + ", ".join(SHARE_RULES)
            )
        rule = rule_of()
        # The bucket's row count: the op's own, or for the one op of a single
        # bucket (rows None) the count its config builds.
        rows = self.rows if self.rows is not None else int(self.cfg.get("rows", 0))
        form = builder_form(rows)
        rev = self.root
        if os.path.isfile(os.path.join(self.root, "REV")):
            with open(os.path.join(self.root, "REV")) as f:
                rev = f.read().strip()
        inputs = {
            "rev": rev,
            "config": self.cfg,
            "writer": envs.TPU_MK_CUT_WRITER,
            "order": list(sv.order),
            "outs": list(sv.outs),
            "avals": [[list(a.shape), str(a.dtype)] for a in avals],
            "donate": list(donate),
            "share_rule": rule,
            "jax": jax.__version__,
            "jaxlib": jaxlib.__version__,
        }
        # A builder that names no form adds nothing here (C3's key 4c812750
        # is the hash of the inputs above).
        if form is not None:
            inputs["arith_form"] = form
        # The layouts the bind lays operands in (`kernel_layouts`): a caller
        # of the stored module lays those operands so (the module itself is
        # the same); none declared adds nothing.
        lays = kernel_layouts(sv)
        if lays:
            inputs["layouts"] = lays
        if envs.TPU_MK_CUT_WRITER == "stock":
            from vllm_torchtpu.kernels.deepseek_v4.streamindex_topk import (
                kv_cache_append as KA,
            )

            with open(KA.__file__, "rb") as f:
                inputs["writer_sha256"] = hashlib.sha256(f.read()).hexdigest()
        name = mk_export.key(inputs)
        self.info["export_key"] = name
        # Whether the export key holds each part's signature ("parts" in its
        # inputs), written in every bind's record: true where the builder
        # signs its parts into the key, false here, where it does not.
        self.info["parts_signed"] = "parts" in inputs
        check_share_rule(rule, self.spec, rows)
        self.info["share_rule"] = rule
        want_rule = adapter_rule(self.spec)
        if want_rule == SO.RULE_GROUPS:
            check_share_order_file(rows, self.rank)
        self.info["arith_form"] = check_form(form, name, rows)
        want = expected_key(envs.TPU_MK_CUT_EXPECT_KEY, rows)
        if want is not None and name != want:
            raise ValueError(
                f"cut step b{rows}: the bind computes export key {name}, "
                f"TPU_MK_CUT_EXPECT_KEY names {want}"
            )
        t = time.monotonic()
        got = mk_export.load(folder, name) if folder else None
        # Without side effects the stored step is taken only when the
        # builder's check passed on the jaxpr it was lowered from.
        taken = got is not None and (
            not side_off or got[1].get("side_effects") == "checked"
        )
        if want is not None and not taken:
            # A named key is one that passed its gates; never lower in its place.
            raise ValueError(
                f"cut step b{rows}: export {name} is not stored (checked) in {folder}"
            )
        if taken:
            assert got is not None
            self.export_meta = self.export_side = got[1]
            # The rule the stored step was lowered under, as its sidecar has it.
            side_rule = got[1].get("inputs", {}).get("share_rule")
            self._share_rule_line(rows, side_rule, want_rule, "sidecar")
            if side_rule != rule:
                raise ValueError(
                    f"cut step b{rows}: export {name}'s sidecar records share "
                    f"rule {side_rule}, the builder {rule}"
                )
            side_form = got[1].get("inputs", {}).get("arith_form")
            if side_form != form:
                raise ValueError(
                    f"cut step b{rows}: export {name}'s sidecar records the "
                    f"prologue form {side_form}, the builder {form}"
                )
            stored = got[0]
            self._mixsites_lines(name, got[1].get("mixsites"))
            self.info["export"] = "loaded"
            self.info["export_load_s"] = round(time.monotonic() - t, 1)
            if side_off:
                self.info["side_effects"] = "off, checked when stored"
            return stored
        self._share_rule_line(rows, rule, want_rule, "builder record")
        check = None
        if side_off:
            # Without side effects XLA may drop or reorder a kernel no output
            # reaches: the builder's check refuses dead, unordered or
            # mergeable kernels in the op as jitted.
            check = importlib.import_module("bottomup.core.sideeffects").require
        writes = mk_alias.writes_hook(self, inputs)
        stored, times, written = mk_export.export_step(jit_fn, avals, check, writes)
        self.info.update(times)
        if side_off:
            self.info["side_effects"] = "off, checked"
        self.info["export"] = "lowered"
        self.export_side = dict(
            times,
            inputs=inputs,
            side_effects="checked" if side_off else "on",
            flag_rows=self._flag_rows(),
        )
        if engine_inputs(sv):
            # (the operands that are the engine's own tensors, and which)
            self.export_side["engine_aliases"] = sv.engine_aliases()
        if getattr(sv, "pack_layout", None):
            # (the packs of the parts' tables: each table's pack, offset, words)
            self.export_side["table_packs"] = sv.pack_layout
        if hasattr(sv, "scale_stacks") and sv.scale_stacks():
            # (each stacked scale copy's rows: the engine tensor each copies)
            self.export_side["scale_stacks"] = sv.scale_stacks()
        if written is not None:
            self.export_side["operand_writes"] = written
        rec = sv.mixsites() if hasattr(sv, "mixsites") else None
        if rec is not None:
            # (the row-mixing sites the step's trace emitted, the builder's manifest:
            # GLM Ruling 438.3)
            self.export_side["mixsites"] = rec
        if hasattr(sv, "beside") and sv.beside():
            # (each call laid beside a part and the rows of the buffer both
            # touch: the order check counts such a pair as ordered only where
            # their rows are disjoint)
            self.export_side["beside"] = sv.beside()
        self._mixsites_lines(name, rec)
        if folder and self.rank == 0:
            try:
                kept = not mk_export.save(folder, name, stored, self.export_side)
                self.info["export"] = (
                    "lowered, the stored one kept" if kept else "lowered, stored"
                )
            except (OSError, RuntimeError) as e:
                # The store saves the next bind's lowering; this bind runs
                # without it.
                logger.warning("cut step: not stored in %s: %s", folder, e)
        return stored

    def __call__(self, backbone, h_cols, h_full, tables, scratch):
        """The 78 layers over the step's rows in 22 parts. Under the "normed"
        exit, the step's output rows (the model's final norm already applied);
        else (hidden, residual) for the stock final norm."""
        del h_cols, scratch
        if self.reloaded is not None and not torch.compiler.is_compiling():
            raise RuntimeError(
                f"{self.reloaded} (cut step b{self.spec['rows']} rank {self.rank})"
            )
        if "front" in tables:
            assert self.front is not None
            dyn = self.front.dyn(
                tables, self.cos_sin, self.cos_sin_pack, self.trig_rows
            )
        else:
            dyn = fill(
                self.spec,
                tables,
                self.table_lens,
                self.cos_sin,
                self.cos_sin_pack,
                self.rank_words,
                trig_rows=self.trig_rows,
                read_only=self.read_only_operands(),
            )
        if self.step_pack is not None:
            dyn[STEP_PACK] = self._step_pack(dyn)
        n = self.spec["rows"] // tp_ranks()
        entry = self.entry_rows(backbone, h_full)
        xs: list[torch.Tensor] = []
        for i, ((name, role, det, shp, tdt), a) in enumerate(
            zip(self.roles, self.args)
        ):
            if i in entry:
                x = entry[i]
            elif role in ("trig", "gptab", "idst", "s1b"):
                x = dyn[name]
            elif role in ("table", "lane_table"):
                x = dyn.get(name, a)
            else:
                x = a
            assert x is not None, name
            xs.append(x)
        if not torch.compiler.is_compiling():
            check_bases([r[0] for r in self.roles], xs)
        outs = self.op(xs)
        for k, i in self.writes_back:
            self.args[i].copy_(outs[k])
        return self._exit(outs, xs, n)

    def _exit(self, outs, xs, n: int):
        """The step's output from the op's outputs `outs` and operands `xs`
        (`n` rows a rank), by the exit and the residual form.

        Every read of a row range here is torch.narrow, never a slice: vLLM
        lays the split op's item reads (operator.getitem on its outputs, and
        on those reads) in the op's own submodule, whose code generation
        (vllm/compilation/codegen.py) takes integer item reads only."""
        from vllm.distributed import tensor_model_parallel_all_gather

        if self.exit == "normed":
            # The returned pair waits on every write of the step (its copies
            # are made after the last call and every index writer's token).
            rows = outs[self.out_pos[self.pair[0]]]
            return tensor_model_parallel_all_gather(
                torch.narrow(rows, 0, 0, n).contiguous(), dim=0
            )
        if self.exit == "pair" and self.pair_rows == "whole":
            # Every row on every rank: the last combine's gathered update in
            # the carried gather's buffer at parity 0, and res.wa.
            rows = self.spec["rows"]
            upd = self._carried_rows(outs[self.out_pos[self.pair[0]]][0], rows)
            res = outs[self.out_pos[self.pair[1]]]
            return upd, torch.narrow(res, 0, 0, rows).contiguous()
        if self.exit == "pair":
            upd = outs[self.out_pos[self.pair[0]]]
            res = outs[self.out_pos[self.pair[1]]]
            return (
                tensor_model_parallel_all_gather(
                    torch.narrow(upd, 0, 0, n).contiguous(), dim=0
                ),
                tensor_model_parallel_all_gather(
                    torch.narrow(res, 0, 0, n).contiguous(), dim=0
                ),
            )
        # The step writes its rows in place into the operand it took; the
        # outputs above order this read after the step's last call.
        res = xs[self.res_pos]
        residual = tensor_model_parallel_all_gather(
            torch.narrow(res, 0, 0, n).contiguous(), dim=0
        )
        # Named deviation (ruling 77): the residual sum rounded to bf16 at the
        # step's end, hidden zero, in a residual form without the pair.
        hidden = torch.zeros_like(residual)
        return hidden, residual

    def _carried_short(self, sv) -> dict | None:
        """The carried gather's layout when its kind's row share is short
        (decode_wire.short: under the levels' least quantum, e.g. 4 or 6 rows
        a rank at 64 or 96 rows over TP16): every member's segment field-major,
        the rows as u32 halves (decode_wire.field_rows_host). None for plain
        rows. The layout taken is checked against the builder's own on a
        random step."""
        import numpy as np

        if not sv.carried:
            return None
        DW = importlib.import_module("bottomup.compose.decode_wire")
        db = sv.db
        c0 = sv.carried.split(":")[0]
        if not DW.short(db, c0):
            return None
        fw = DW.rows_layout(db, c0, False)
        shares = DW.shares(db, c0)
        n = int(fw.rows)
        if (
            fw.small
            or len(fw.big) != 1
            or next(iter(fw.big.values()))[0] != 0
            or any(r0 != m * n or k != n for m, (r0, k) in enumerate(shares))
        ):
            raise NotImplementedError(
                f"the carried gather's short form with record words or uneven "
                f"shares (rows {n}, shares {shares}, small {fw.small})"
            )
        role = next(r for r in self.roles if r[0] == sv.carried)
        if role[4] != torch.uint32:
            raise ValueError(
                f"{sv.carried}: a short share's gather is u32, not {role[4]}"
            )
        self.carried_short = {
            "n": n,
            "nb": int(next(iter(fw.big.values()))[1]),
            "seg": int(fw.seg),
            "members": len(shares),
        }
        rows = torch.randn(
            (len(shares) * n, int(db.hidden)),
            generator=torch.Generator().manual_seed(0),
        ).to(torch.bfloat16)
        ref = np.asarray(DW.field_rows_host(db, c0, rows.float().numpy()), np.uint32)
        mine = self._carried_lay(rows, torch.uint32).view(torch.int32).numpy()
        if mine.shape != ref.shape or not np.array_equal(mine.view(np.uint32), ref):
            raise ValueError(
                f"{sv.carried}: the short layout differs from the builder's "
                f"({mine.shape} against {ref.shape})"
            )
        return self.carried_short

    def _carried_lay(self, rows: torch.Tensor, tdt: torch.dtype) -> torch.Tensor:
        """The step's rows as the carried gather's buffer holds them at parity
        0: as they are, or under a short share every member's segment of the
        rows as u32 halves (word c: column c low, column c + W/2 high,
        packed.to_halves), field-major (block k of a member's rows at segment
        rows k x n, padded to whole tiles)."""
        sh = self.carried_short
        if sh is None and getattr(self, "carried_cols", 0):
            # column blocks [hidden / 128 x T, 128], block b the rows'
            # columns b x 128 .. at rows b x T (decode.col_block)
            t = self.carried_cols
            r = torch.zeros((t, rows.shape[1]), dtype=rows.dtype, device=rows.device)
            k = min(t, rows.shape[0])
            r[:k] = rows[:k]
            w = rows.shape[1] // 128
            return r.reshape(t, w, 128).transpose(0, 1).reshape(w * t, 128).to(tdt)
        if sh is None:
            return rows.to(tdt)
        n, nb, seg, m = sh["n"], sh["nb"], sh["seg"], sh["members"]
        b = rows.to(torch.bfloat16).to(torch.float32).view(torch.int32)
        w2 = b.shape[1] // 2
        words = ((b[:, :w2] >> 16) & 0xFFFF) | (b[:, w2:] & -65536)
        words = words.reshape(m, n, nb, 128).permute(0, 2, 1, 3).reshape(m, nb * n, 128)
        if seg > nb * n:
            words = torch.nn.functional.pad(words, (0, 0, 0, seg - nb * n))
        return words.reshape(m * seg, 128).view(tdt)

    def _carried_rows(self, buf: torch.Tensor, rows: int) -> torch.Tensor:
        """The first `rows` step rows (bf16) of the carried gather's buffer at
        parity 0, `buf` as _carried_lay lays it."""
        sh = self.carried_short
        if sh is None and getattr(self, "carried_cols", 0):
            t = self.carried_cols
            w = self.carried_width // 128
            got = torch.narrow(buf, 0, 0, w * t).reshape(w, t, 128)
            got = got.transpose(0, 1).reshape(t, w * 128).to(torch.bfloat16)
            k = min(t, rows)
            got = torch.narrow(got, 0, 0, k)
            if k < rows:
                got = torch.nn.functional.pad(got, (0, 0, 0, rows - k))
            return got
        if sh is None:
            return torch.narrow(buf, 0, 0, rows).to(torch.bfloat16)
        n, nb, seg, m = sh["n"], sh["nb"], sh["seg"], sh["members"]
        w = torch.narrow(buf, 0, 0, m * seg).view(torch.int32).reshape(m, seg, 128)
        w = torch.narrow(w, 1, 0, nb * n)
        w = w.reshape(m, nb, n, 128).permute(0, 2, 1, 3).reshape(m * n, nb * 128)
        lo = (w << 16).view(torch.float32)
        hi = (w & -65536).view(torch.float32)
        out = torch.cat([lo, hi], dim=1).to(torch.bfloat16)
        return torch.narrow(out, 0, 0, rows)

    def front_tables(
        self, seq_lens, qsl, block_tables, positions, member, stamp
    ) -> dict:
        """The step's tables through the fill kernel (`front`), for run_step."""
        assert self.front is not None
        return self.front.tables(
            seq_lens, qsl, block_tables, positions, member, self.rank_words, stamp
        )

    def read_only_operands(self) -> frozenset[str]:
        """The operands the module never writes, by the writes the bind's
        alias check took (mk_alias.bind_check); none before it."""
        if self.alias_writes is None:
            return frozenset()
        return frozenset(r[0] for r in self.roles if r[0] not in self.alias_writes)

    def entry_rows(self, backbone, h_full) -> dict[int, torch.Tensor]:
        """The step's input rows by operand position: res the rank's raw rows,
        the carried gather every row, and under the "normed" exit (residual
        form "ahead", the norm ahead of the gather) the carried gather and
        res.normed through the first layer's input norm, as the driver lays
        them (_carry_operands, _ahead_rows)."""
        n = self.spec["rows"] // tp_ranks()
        normed = None
        if self.exit == "normed":
            normed = backbone.layers[0].input_layernorm(h_full)
        out: dict[int, torch.Tensor] = {}
        for i, (_name, role, det, shp, tdt) in enumerate(self.roles):
            if role == "rows" or i in self.carried_plant:
                x = torch.zeros(shp, dtype=tdt, device=h_full.device)
                if det == "res":
                    x[:n] = share_rows(h_full, self.rank_words[1:2], n).to(tdt)
                elif det == "res.wc":
                    # (the whole residual before the first layer: the step's
                    # rows on every rank; res.wa starts nought)
                    x[: h_full.shape[0]] = h_full.to(tdt)
                elif det == "res.wa":
                    pass
                else:
                    src = normed if normed is not None else h_full
                    lay = self._carried_lay(src, tdt)
                    x[0, : lay.shape[0]] = lay
                out[i] = x
            elif i == self.xn_pos and normed is not None:
                x = torch.zeros(shp, dtype=tdt, device=h_full.device)
                x[:n] = share_rows(normed, self.rank_words[1:2], n).to(tdt)
                out[i] = x
        return out

    def entry_check(self, backbone, input_ids: torch.Tensor) -> dict:
        """The step's entry rows as entry_rows lays them for these tokens
        (ruling 106): res the rank's raw rows, the carried gather (and
        res.normed) the rows through the first layer's input norm, and the
        ranks' shares of res, gathered, every row in its place."""
        from vllm.distributed import tensor_model_parallel_all_gather

        h = backbone.embed_input_ids(input_ids)
        n = self.spec["rows"] // tp_ranks()
        ent = self.entry_rows(backbone, h)
        rows = h.shape[0]
        out: dict = {"rows": int(rows), "share0": int(self.share0), "n": int(n)}
        if self.rank in self.TAP_RANKS:
            out["_expect"] = {i: _host_bits(x)[0] for i, x in ent.items()}
        normed = backbone.layers[0].input_layernorm(h) if self.exit == "normed" else h
        lay_n, lay_h = normed, h
        if self.carried_short is not None:
            lay_n = self._carried_lay(normed, torch.uint32)
            lay_h = self._carried_lay(h, torch.uint32)
        L = lay_n.shape[0]
        for i, x in ent.items():
            name, role, det = self.roles[i][:3]
            if i in self.carried_plant:
                out["carried_plant_normed"] = bool(
                    torch.equal(x[0, :L], lay_n.to(x.dtype))
                )
            elif role == "rows" and det == "res.wc":
                out["res_wc_raw"] = bool(torch.equal(x[:rows], h.to(x.dtype)))
            elif role == "rows" and det == "res.wa":
                out["res_wa_nought"] = not bool(x.any())
            elif role == "rows" and det == "res":
                out["res_raw"] = bool(
                    torch.equal(x[:n], h[self.share0 : self.share0 + n].to(x.dtype))
                )
                g = tensor_model_parallel_all_gather(x[:n].contiguous(), dim=0)
                out["res_shares_in_place"] = bool(torch.equal(g[:rows], h.to(x.dtype)))
            elif role == "rows":
                out["carried_normed"] = bool(torch.equal(x[0, :L], lay_n.to(x.dtype)))
                out["carried_differs_from_raw"] = not bool(
                    torch.equal(x[0, :L], lay_h.to(x.dtype))
                )
            else:
                out["xn_normed"] = bool(
                    torch.equal(
                        x[:n], normed[self.share0 : self.share0 + n].to(x.dtype)
                    )
                )
        return out

    def _share_words_bind(self, rule: dict | None) -> None:
        """Places each reader of the share bounds (the key's share_rule
        "readers" under "group_extent") among the call's operands: a table
        of its own, or a member of a pack the call takes (the step pack, or
        a static pack such as the one holding the picks extent tables) at its
        offset there. A reader the call does not take, or a word past its
        table, refuses the step."""
        self.share_readers = None
        if rule is None or rule.get("rule") != SO.RULE_GROUPS:
            return
        rows = self.spec["rows"]
        pos = {r[0]: i for i, r in enumerate(self.roles)}
        packed: dict[str, tuple[str, int, int]] = {}
        if self.step_pack is not None and STEP_PACK in pos:
            off = 0
            for n, ln in self.step_pack["members"]:
                packed[n] = (STEP_PACK, off, ln)
                off += ln
        for n, (p, off, ln) in (getattr(self, "pack_tables", None) or {}).items():
            if n not in packed and p in pos:
                packed[n] = (p, off, ln)
        out: dict[str, list] = {}
        bad = []
        for c, recs in sorted(rule["readers"].items()):
            if c not in self.share_positions:
                raise ValueError(
                    f"cut step b{rows}: share readers of kind {c}, which the fill "
                    "spec does not split"
                )
            for r in recs:
                t, w = r["table"], int(r["word"])
                if t in packed and w < packed[t][2]:
                    at = (pos[packed[t][0]], packed[t][1] + w)
                elif t in pos and t not in packed and w < self._operand_words(pos[t]):
                    at = (pos[t], w)
                else:
                    bad.append(f"{t}[{w}]")
                    continue
                out.setdefault(c, []).append((dict(r), *at))
        if bad:
            raise ValueError(
                f"cut step b{rows}: share readers {bad} are no word of the "
                "step's operands or its step pack"
            )
        self.share_readers = out
        self._share_words_fn = builder_share_words()
        self.info["share_readers"] = {c: len(v) for c, v in out.items()}

    def _operand_words(self, i: int) -> int:
        """Elements of the call's operand i on this rank."""
        a = self.args[i]
        return int(a.numel()) if a is not None else _numel(self.roles[i][3])

    def arm_share_words(self) -> None:
        """Arms the next call's read of every share reader's word as the op
        takes it (`_share_words_read`), where the step lays the deal's
        bounds."""
        if self.share_readers:
            self.words_tap = {}

    def _share_words_read(self, xs: list[torch.Tensor]) -> None:
        """Every share reader's word as the op takes it, before the first
        part (host copies, one gather an operand)."""
        tap = self.words_tap
        if tap is None or "read" in tap or not self.share_readers:
            return
        want: dict[int, list[int]] = {}
        for recs in self.share_readers.values():
            for _r, i, k in recs:
                want.setdefault(i, []).append(k)
        got = {}
        for i, ks in want.items():
            idx = torch.tensor(ks, dtype=torch.long, device=xs[i].device)
            vals = xs[i].reshape(-1)[idx].cpu().tolist()
            got.update({(i, k): int(v) for k, v in zip(ks, vals)})
        tap["read"] = got

    def share_words_gate(self, bounds) -> tuple[bool, list[str]]:
        """Each share reader's word the armed call took against what the
        rank's share takes under the step's deal `bounds` (the builder's
        decode_mla.share_words), as SHARE_WORDS lines (read / expected) and
        one SHARE_WORDS_GATE line a kind; False where any differs or the
        call read none. Disarms."""
        tap, self.words_tap = self.words_tap, None
        b = [int(x) for x in bounds]
        if not self.share_readers:
            return True, []
        read = None if tap is None else tap.get("read")
        if read is None:
            return False, [
                f"SHARE_WORDS_GATE rank {self.rank} REFUSED: the call read no "
                f"share words (bounds={b})"
            ]
        ok, lines = True, []
        T = int(self.spec["T"])
        for c, recs in self.share_readers.items():
            p = self.share_positions[c][self.rank]
            want = self._share_words_fn([r for r, _i, _k in recs], b, p, T)
            bad = 0
            for r, i, k in recs:
                t, w = r["table"], int(r["word"])
                got, v = read[(i, k)], want[(t, w)]
                bad += got != v
                lines.append(
                    f"SHARE_WORDS {c} rank {self.rank} share {p} {t}[{w}] read "
                    f"{got} expected {v} {'ok' if got == v else 'DIFFER'}"
                )
            lines.append(
                f"SHARE_WORDS_GATE {c} rank {self.rank} share {p} "
                f"{'PASS' if not bad else 'REFUSED'} readers={len(recs)} "
                f"differ={bad} bounds={b}"
            )
            ok = ok and not bad
        return ok, lines

    def arm_tap(self, expect: dict) -> None:
        """Arms the next call's read of its entry operands (against `expect`,
        the rows entry_rows lays for the step's tokens, by operand position)
        and of every scratch operand after it, on the ranks TAP_RANKS."""
        if self.rank in self.TAP_RANKS:
            self.tap = {"expect": expect}

    def take_tap(self) -> dict | None:
        """The armed call's reads (`_tap_before`, `_tap_after`); disarms."""
        tap, self.tap = self.tap, None
        if tap is None:
            return None
        return {k: v for k, v in tap.items() if k != "expect"}

    def _tap_before(self, xs: list[torch.Tensor]) -> None:
        """The entry operands as the op takes them, before the first part:
        their non-zero map and each against the rows entry_rows lays for the
        step's tokens (bit for bit, by row)."""
        import numpy as np

        tap = self.tap
        if tap is None or "before" in tap:
            return
        rep: dict = {}
        for i, want in tap["expect"].items():
            name = self.roles[i][0]
            got, vals = _host_bits(xs[i])
            ent = _nonzero_map(got, float_bits=vals is not None)
            w = np.ascontiguousarray(want)
            if w.shape == got.shape:
                g2, w2 = got.reshape(got.shape[0], -1), w.reshape(w.shape[0], -1)
                ent["equal_expected"] = bool(np.array_equal(got, w))
                ent["rows_equal_expected"] = int((g2 == w2).all(axis=1).sum())
            else:
                ent["expected_shape"] = list(w.shape)
            if vals is not None:
                v2 = vals.reshape(-1, vals.shape[-1])
                ent["first_values"] = [
                    [float(x) for x in v2[r, :6]] for r in range(min(2, v2.shape[0]))
                ]
            rep[name] = ent
        tap["before"] = rep

    def _tap_after(self, xs: list[torch.Tensor]) -> None:
        """Every scratch operand after the call (the buffers the parts write
        and later parts read): its non-zero map, by row and column block."""
        tap = self.tap
        if tap is None or "after" in tap:
            return
        pos = {r[0]: i for i, r in enumerate(self.roles)}
        rep = {}
        for name in self.scratch_bufs:
            i = pos[name]
            got, vals = _host_bits(xs[i])
            rep[name] = dict(
                _nonzero_map(got, float_bits=vals is not None), role=self.roles[i][1]
            )
        tap["after"] = rep

    def _pool_pages(self, rows: Any, pages: Any = None) -> dict:
        """Host copies of every pool page the step's write rows touch (or the
        pages `pages`): {(layer, what): {page: array}}. Pages are read one by
        one from the engine's tensor itself (a basic slice, never a dtype view
        on the device), never gathered on the device."""
        if pages is None:
            pages = sorted({int(r) // 256 for r in rows if r >= 0})
        return {
            (li, what): {p: _host(t[p]) for p in pages}
            for li, d in self.pools.items()
            for what, t in d.items()
        }

    def readback_begin(self, rows: torch.Tensor, probe: Any = None) -> dict:
        """The read-back's state before a step (design 23.2 check 4): the
        step's write rows on this rank's DCP member (MT.engine_write_rows) and
        the pages they touch in every pool; and the probe pages
        (MT.dummy_write_pages: page 0 and where the step's dummy request
        slots would write), where the step writes nothing but its own rows.
        Under TPU_MK_READBACK_PLACEMENT also every index pool whole, and with
        TPU_MK_READBACK_SENTINEL the step's own slots of every pool are then
        filled with the sentinel."""
        import numpy as np

        r = rows.cpu().numpy().astype(np.int64)
        from vllm_torchtpu.runner.mk_engine import _hbm

        st = {"rows": r, "before": self._pool_pages(r), "hbm_before": _hbm()}
        if probe is not None:
            st["probe_pages"] = sorted(int(p) for p in probe)
            st["probe_before"] = self._pool_pages(r, st["probe_pages"])
        if envs.TPU_MK_READBACK_PLACEMENT:
            # (every index pool whole, for the slots each step changes
            # anywhere in it: readback_end, _placement)
            t0 = time.monotonic()
            st["index_whole"] = {
                li: _host(d["index"]) for li, d in self.pools.items() if "index" in d
            }
            st["whole_s"] = [round(time.monotonic() - t0, 2)]
        byte = _sentinel_byte()
        if byte is not None:
            # (every own slot of every pool filled with the sentinel before the
            # megakernel's step; readback_restore fills them again before
            # stock's)
            own: dict[int, list[int]] = {}
            for d in r:
                if d >= 0:
                    own.setdefault(int(d) // PAGE_SLOTS, []).append(int(d) % PAGE_SLOTS)
            st["sentinel"], st["own_by_page"] = byte, own
            st["sentinel_pages"] = {
                key: {
                    p: _with_slots(key[1], pg, own.get(p, []), byte)
                    for p, pg in pages.items()
                }
                for key, pages in st["before"].items()
            }
            st["sentinel_put"] = self._put_pages(st["sentinel_pages"])
        return st

    def probe_changed(self, st: dict, after_mk: bool = False) -> dict | None:
        """The probe pages' slots that changed outside the step's own write
        rows: against the state before the step (after_mk False; the state
        now is stored as the one after the megakernel), or, with after_mk
        True, what a stock step run next on the same padded step changes
        there: against the state after the megakernel, or against the state
        before the step when readback_restore put the pages back (the state
        now is stored as the one after stock)."""
        import numpy as np

        if "probe_pages" not in st:
            return None
        ref = (
            st["probe_after_mk"]
            if after_mk and not st.get("restored")
            else st["probe_before"]
        )
        now = self._pool_pages(st["rows"], st["probe_pages"])
        st["probe_after_mk" if not after_mk else "probe_stock"] = now
        own = {(int(d) // 256, int(d) % 256) for d in st["rows"] if d >= 0}
        changed = []
        for key, pages in now.items():
            what = key[1]
            for p, pg in pages.items():
                pg0 = ref[key][p]
                if what == "index":
                    diff = (pg != pg0).reshape(pg.shape[0], -1, 256).any(axis=(0, 1))
                elif what == "nope":
                    diff = (pg != pg0).any(axis=1)
                else:
                    diff = (pg.reshape(256, -1) != pg0.reshape(256, -1)).any(axis=1)
                sl = [int(x) for x in np.nonzero(diff)[0] if (p, int(x)) not in own]
                if sl:
                    changed.append([key[0], what, p, len(sl), sl[:4]])
        return {
            "pages": len(st["probe_pages"]),
            "changed": len(changed),
            "first": changed[:6],
        }

    def readback_end(self, st: dict) -> dict:
        """The read-back after the step: in every pool the step's write rows
        changed and every other slot of the touched pages unchanged; the probe
        pages unchanged but for the step's own rows; the index pools of each
        kind's last layer equal the kind's staged records row for row (`st`'s
        "op_row": each batch row's row in the op under the share order), and
        each latent layer
        whose slab the staged buffers still hold holds those rows at its
        write rows (as a set: the slab's order is the scatter's)."""
        import numpy as np

        from vllm_torchtpu.runner.mk_engine import _hbm

        rows = st["rows"]
        own = [(t, int(d)) for t, d in enumerate(rows) if d >= 0]
        after = self._pool_pages(rows)
        rep: dict = {
            "own_rows": len(own),
            "hbm_before": st["hbm_before"],
            "hbm_after": _hbm(),
            "bad": [],
        }
        try:
            rep["hbm_peak_allocated"] = int(torch.accelerator.max_memory_allocated())
        except Exception as e:  # noqa: BLE001 - not every backend keeps it
            rep["hbm_peak_allocated"] = repr(e)[:120]
        changed = {"index": [0, 0], "nope": [0, 0], "rope": [0, 0]}
        untouched_bad = {"index": 0, "nope": 0, "rope": 0}

        def token(what, page, sl):
            if what == "index":
                return page[:, :, sl].reshape(-1)
            if what == "nope":
                return page[sl]
            return page.reshape(256, -1)[sl]

        def blank(what, page, sl):
            q = page.copy()
            if what == "index":
                q[:, :, sl] = 0
            elif what == "nope":
                q[sl] = 0
            else:
                q.reshape(256, -1)[sl] = 0
            return q

        for key, pages in after.items():
            pages0 = st["before"][key]
            what = key[1]
            for p, pg in pages.items():
                sls = [d % 256 for _t, d in own if d // 256 == p]
                pg0 = pages0[p]
                for sl in sls:
                    changed[what][1] += 1
                    changed[what][0] += int(
                        not np.array_equal(token(what, pg, sl), token(what, pg0, sl))
                    )
                b, b0 = pg, pg0
                for sl in sls:
                    b, b0 = blank(what, b, sl), blank(what, b0, sl)
                untouched_bad[what] += int(not np.array_equal(b, b0))
        rep["changed_of_written"] = changed
        rep["touched_pages_other_slots_changed"] = untouched_bad

        # The staged rows against the pools.
        stg = {}
        for i, (name, role, det, shp, tdt) in enumerate(self.roles):
            if role == "staging" or re.match(r"^nl_.+_st[lr]$", name):
                stg[name if role != "staging" else ("sti", det)] = _host(self.args[i])
        exact = {"index": [], "latent": []}
        # index: each kind's last layer, record of step row t at its write row
        last = {}
        for name, role, det, _s, _t in self.roles:
            m = re.match(r"^dsai_(.+)_cpool(?:#(\d+))?$", name)
            if role == "index" and m:
                c, o = m.group(1), int(m.group(2) or 0)
                if c not in last or o > last[c][0]:
                    last[c] = (o, det[0])
        for c, (o, li) in last.items():
            s_ = stg.get(("sti", c))
            if s_ is None:
                continue
            nb, R = s_.shape[0] // self.stage_rows, self.page_rows
            w = (
                s_.reshape(nb, self.stage_rows, 128)[:, :R, :]
                .transpose(0, 2, 1)
                .reshape(nb * 128, R)
            )
            rec = (
                ((w[:, :, None] >> np.array([0, 8, 16, 24], np.uint32)) & 0xFF)
                .astype(np.uint8)
                .reshape(-1, 4 * R)
            )
            pages = after[(li, "index")]
            # (the staged records are in the op's row order: a batch row's
            # slot row under the step's share order)
            op_row = st.get("op_row")
            bad = [
                t
                for t, d in own
                if not np.array_equal(
                    token("index", pages[d // 256], d % 256),
                    rec[t if op_row is None else int(op_row[t])],
                )
            ]
            exact["index"].append(
                {
                    "kind": c,
                    "layer": li,
                    "rows": len(own),
                    "differ": len(bad),
                    "first": bad[:4],
                }
            )
        # latent: the last layer of each slab, as a set of rows
        for name, role, det, _s, _t in self.roles:
            m = re.match(r"^nl_(.+)_nope#(\d+)$", name)
            if role != "pool" or not m:
                continue
            c, o = m.group(1), int(m.group(2))
            slabs = self.stage_slabs.get(c, 0)
            stl = stg.get(f"nl_{c}_stl")
            if not slabs or stl is None:
                continue
            later = [
                int(m2.group(1))
                for n2, *_r in self.roles
                for m2 in [re.match(rf"^nl_{re.escape(c)}_nope#(\d+)$", n2)]
                if m2 and int(m2.group(1)) > o and int(m2.group(1)) % slabs == o % slabs
            ]
            if later:
                continue
            cap = stl.shape[0] // slabs
            s0 = (o % slabs) * cap
            li = det[0]
            want = sorted(map(bytes, stl[s0 : s0 + len(own)]))
            pages = after[(li, "nope")]
            got = sorted(
                bytes(token("nope", pages[d // 256], d % 256)) for _t, d in own
            )
            strr = stg.get(f"nl_{c}_str")
            rw = next(iter(after[(li, "rope")].values())).size // 256 if own else 0
            rope_ok = None
            if strr is not None and own:
                wr = sorted(bytes(x[:rw]) for x in strr[s0 : s0 + len(own)])
                rp = after[(li, "rope")]
                gr = sorted(
                    bytes(token("rope", rp[d // 256], d % 256)) for _t, d in own
                )
                rope_ok = wr == gr
            exact["latent"].append(
                {
                    "kind": c,
                    "ordinal": o,
                    "layer": li,
                    "slab": o % slabs,
                    "nope_equal": want == got,
                    "rope_equal": rope_ok,
                }
            )
        rep["staged_vs_pools"] = exact
        st["after"], st["stg"], st["own"] = after, stg, own
        st["latent"] = [(e["kind"], e["layer"], e["slab"]) for e in exact["latent"]]
        rep["own_group"] = self._own_group(after, own)
        rep["probe"] = self.probe_changed(st)
        if "index_whole" in st:
            t0 = time.monotonic()
            st["index_mk_whole"] = {
                li: _pool_slots_changed(_host(self.pools[li]["index"]), a)
                for li, a in st["index_whole"].items()
            }
            st["whole_s"].append(round(time.monotonic() - t0, 2))
        rep["ok"] = (
            rep["own_group"]["ok"] is not False
            and (rep["probe"] is None or rep["probe"]["changed"] == 0)
            and all(v[0] == v[1] for v in changed.values())
            and not any(untouched_bad.values())
            and all(e["differ"] == 0 for e in exact["index"])
            and all(
                e["nope_equal"] and e["rope_equal"] is not False
                for e in exact["latent"]
            )
            and bool(exact["index"])
            and bool(exact["latent"])
        )
        return rep

    # Operand roles the module only reads (Ruling 244.4): experts, laid
    # weights, the engine tensors taken in place, the laid tables and plans,
    # the run-time zero.
    RO_ROLES = frozenset(
        {"expert", "weight", "engine", "table", "lane_table", "plan", "zero"}
    )

    def _step_pack_bind(self, lay: dict, tabs: dict, dev) -> dict | None:
        """The step pack's members in place order (CutServe.pack_layout:
        each step table's words back to back from word 0, the pack's tail
        nought) and each member's build values, which stand in for a step
        table the fill does not lay; None where the layout has no step pack."""
        import numpy as np

        self.info["table_packs"] = {
            p: {
                "words": int(w),
                "tables": sum(1 for v in lay["tables"].values() if v[0] == p),
            }
            for p, w in lay["packs"].items()
        }
        if STEP_PACK not in lay["packs"]:
            return None
        mem = sorted(
            (int(off), n, int(ln))
            for n, (p, off, ln) in lay["tables"].items()
            if p == STEP_PACK
        )
        end = 0
        for off, n, ln in mem:
            if off != end:
                raise ValueError(
                    f"step pack: {n} at word {off}, the members before end at {end}"
                )
            end += ln
        words = int(lay["packs"][STEP_PACK])
        return {
            "members": [(n, ln) for _off, n, ln in mem],
            "defaults": {
                n: torch.from_numpy(
                    np.ascontiguousarray(np.asarray(tabs[n]).view(np.int32))
                ).to(dev)
                for _off, n, _ln in mem
            },
            "tail": torch.zeros(words - end, dtype=torch.int32, device=dev)
            if words > end
            else None,
            "checked": False,
        }

    def _step_pack(self, dyn: dict) -> torch.Tensor:
        """The step pack of this call: each step table as the fill laid it
        (its build values where the fill lays none), back to back, then the
        pack's tail. The first eager call refuses a member of another length
        or dtype than its place, and logs as STEP_PACK_FILL the members the
        fill laid and those left at their build values."""
        sp = self.step_pack
        assert sp is not None
        parts = []
        for n, _ln in sp["members"]:
            v = dyn.get(n)
            parts.append(sp["defaults"][n] if v is None else v.reshape(-1))
        if not sp["checked"] and not torch.compiler.is_compiling():
            line = {
                "rank": self.rank,
                "members": len(sp["members"]),
                "filled": sum(1 for n, _ln in sp["members"] if n in dyn),
                "build_values": [n for n, _ln in sp["members"] if n not in dyn],
            }
            self.info["step_pack_fill"] = line
            logger.info("STEP_PACK_FILL %s", json.dumps(line))
            bad = [
                (n, tuple(v.shape), str(v.dtype))
                for (n, ln), v in zip(sp["members"], parts)
                if v.numel() != ln or v.dtype != torch.int32
            ]
            if bad:
                raise ValueError(f"step pack: members off their places: {bad[:4]}")
            sp["checked"] = True
        if sp["tail"] is not None:
            parts.append(sp["tail"])
        return torch.cat(parts)

    def _scale_plant(self) -> None:
        """TPU_MK_SCALE_PLANT=<operand>:<row> (the scale check's control):
        that row of the stacked scale copy laid off the engine's by one, so the
        bind's check must refuse it."""
        plant = envs.TPU_MK_SCALE_PLANT
        if not plant:
            return
        name, _, row = plant.rpartition(":")
        pos = next(i for i, r in enumerate(self.roles) if r[0] == name)
        with torch.no_grad():
            x = self.args[pos]
            x[int(row)] = x[int(row)] + 1.0
        self.info["scale_plant"] = plant

    def scale_check(self, when: str) -> dict:
        """Refuses stacked own copies of the engine's scales
        (CutServe.scale_stacks) that do not hold, row by row, the engine's
        tensor each row copies as the engine holds it now. Logged as
        MK_SCALE_COPY."""
        rep: dict[str, Any] = {}
        bad = []
        pos = {r[0]: i for i, r in enumerate(self.roles)}
        for name, srcs in (self.scale_rows or {}).items():
            got = self.args[pos[name]].reshape(len(srcs), -1)
            eng = []
            for src in srcs:
                t = self._engine_source(src)
                if t is None:
                    raise ValueError(f"{name}: the engine holds no {src}")
                eng.append(t.reshape(-1).to(device=got.device, dtype=torch.float32))
            want = torch.stack(eng)
            if tuple(want.shape) != tuple(got.shape):
                raise ValueError(
                    f"{name}: the copy is {tuple(got.shape)}, the engine's rows "
                    f"{tuple(want.shape)}"
                )
            rows = [int(r) for r in (got != want).any(dim=1).nonzero().flatten()]
            rep[name] = {
                "rows": len(srcs),
                "differ": len(rows),
                "first": [srcs[r] for r in rows[:2]],
            }
            bad += [(name, srcs[r]) for r in rows]
        line = {"rank": self.rank, "when": when, "stacks": rep}
        logger.info("MK_SCALE_COPY %s", json.dumps(line))
        self.info["scale_copy"] = {
            n: {k: v[k] for k in ("rows", "differ")} for n, v in rep.items()
        }
        if bad:
            raise ValueError(
                f"cut step b{self.spec['rows']} rank {self.rank}: MK_SCALE_COPY "
                f"{when}: {len(bad)} rows of the stacked scale copies differ from "
                f"the engine's tensors, first {bad[:2]}"
            )
        return rep

    def _engine_source(self, src: str) -> torch.Tensor | None:
        """The engine's tensor `src` as the engine's model holds it now
        (Serve.role "engine": a module path and attribute, a parameter's or
        the attention module's W_UK_T_dcp_qrep, which is no parameter), else
        the parameter of that name at bind; None where neither holds one."""
        path, _, attr = src.rpartition(".")
        try:
            t = getattr(self.engine_model.get_submodule(path), attr, None)
        except AttributeError:
            t = None
        if t is None:
            t = self.named.get(src)
        return t if isinstance(t, torch.Tensor) else None

    def _engine_content(self) -> None:
        """Refuses the bind where an engine tensor taken in place does not
        hold the step's own lay of it (`engine_want`, Serve.engine_lay from
        the sources the copied weights read): the DCP group's heads in
        another order than the step's, a stale or other tensor under the
        name. Each bound tensor is digested on its device as it is."""
        t0 = time.monotonic()
        want = self.engine_want or {}
        bad = []
        for i in self.engine_pos:
            n = self.roles[i][0]
            x = self.args[i]
            got = digest_device(x)
            w = want.get(n)
            if w is None or w[0] != got:
                bad.append(
                    {
                        "operand": n,
                        "source": self.roles[i][2][1],
                        "digest": got,
                        "want": None if w is None else w[0],
                    }
                )
        rep = {
            "rank": self.rank,
            "rows": self.spec["rows"],
            "operands": len(self.engine_pos),
            "differ": len(bad),
            "first": bad[:4],
            "s": round(time.monotonic() - t0, 1),
            # (the step's lays of the engine tensors, every operand's digest)
            "want_digest": hashlib.sha256(
                json.dumps(sorted((n, w[0]) for n, w in want.items())).encode()
            ).hexdigest()[:16],
        }
        self.info["engine_content"] = {
            k: rep[k] for k in ("operands", "differ", "s", "want_digest")
        }
        logger.info("MK_ENGINE_CONTENT %s", json.dumps(rep))
        if bad:
            raise ValueError(
                f"cut step b{self.spec['rows']} rank {self.rank}: {len(bad)} of "
                f"{len(self.engine_pos)} engine tensors taken in place do not hold "
                f"the step's lay of them, first {bad[:2]}"
            )

    def engine_live(self) -> dict | None:
        """Whether each engine source is still the tensor the bind took (the
        same storage on the same device, in the same shape and dtype): an
        engine that replaced one no longer reads what the step reads. Logged
        as MK_ENGINE_LIVE; None without engine tensors."""
        if not self.engine_pos:
            return None
        moved = []
        for i in self.engine_pos:
            n, _role, det = self.roles[i][:3]
            x = self.args[i]
            cur = self._engine_source(det[1])
            if (
                cur is None
                or cur.device != x.device
                or cur.dtype != x.dtype
                or tuple(cur.shape) != tuple(x.shape)
                or cur.untyped_storage().data_ptr() != x.untyped_storage().data_ptr()
            ):
                moved.append(n)
        rep = {
            "calls": int(getattr(self, "calls", 0)),
            "operands": len(self.engine_pos),
            "moved": len(moved),
            "first": moved[:8],
        }
        if self.engine_last is None or self.engine_last != rep:
            logger.info("MK_ENGINE_LIVE %s", json.dumps({"rank": self.rank, **rep}))
        self.engine_last = rep
        return rep

    def _ro_digests(self) -> dict[str, int]:
        """`digest_device` of every bound operand of a role in RO_ROLES, whole,
        by name."""
        return {
            name: digest_device(a)
            for (name, role, *_r), a in zip(self.roles, self.args)
            if role in self.RO_ROLES and a is not None
        }

    def ro_digest_bind(self) -> None:
        """The read-only operands' digests once every operand is laid."""
        t0 = time.monotonic()
        self.ro_bind = self._ro_digests()
        self.info["ro_digest"] = {
            "operands": len(self.ro_bind),
            "bytes": int(
                sum(
                    a.numel() * a.element_size()
                    for (_n, role, *_r), a in zip(self.roles, self.args)
                    if role in self.RO_ROLES and a is not None
                )
            ),
            "s": round(time.monotonic() - t0, 1),
        }

    def ro_digest_check(self) -> dict | None:
        """The read-only operands' digests again, computed as at bind, against
        the bind's: the operands whose digest moved. Taken once per count of
        the op's calls (a check with no call since the last one returns it);
        None without the bind's digests."""
        if self.ro_bind is None:
            return None
        calls = int(getattr(self, "calls", 0))
        if self.ro_last is not None and self.ro_last["calls"] == calls:
            return self.ro_last
        t0 = time.monotonic()
        now = self._ro_digests()
        differ = sorted(
            n for n in set(self.ro_bind) | set(now) if now.get(n) != self.ro_bind.get(n)
        )
        rep = {
            "calls": calls,
            "operands": len(now),
            "n_differ": len(differ),
            "differ": differ[:16],
            "s": round(time.monotonic() - t0, 1),
        }
        logger.info("MK_RO_DIGEST %s", json.dumps({"rank": self.rank, **rep}))
        self.ro_last = rep
        return rep

    def _put_pages(self, put: dict) -> dict:
        """Writes page copies {(layer, pool): {page: array}} into the pools in
        place (mk_alternate.put_pages, the alternation check's page write) and
        reads each page again against its copy."""
        import numpy as np

        from vllm_torchtpu.runner import mk_alternate as MA

        t0 = time.monotonic()
        n = 0
        for (li, what), pages in sorted(put.items()):
            if not pages:
                continue
            pid = np.asarray(sorted(pages), np.int64)
            got = np.stack([pages[int(p)] for p in pid])
            if got.dtype == np.uint32:
                # (the same-width signed form the page write takes,
                # mk_alternate.storage)
                got = got.view(np.int32)
            MA.put_pages(self.pools[li][what], pid, got)
            n += int(pid.size)
        bad = [
            [li, what, p]
            for (li, what), pages in sorted(put.items())
            for p, pg0 in sorted(pages.items())
            if not np.array_equal(_host(self.pools[li][what][p]), pg0)
        ]
        return {
            "pools": sum(1 for v in put.values() if v),
            "pages": n,
            "bad": len(bad),
            "first_bad": bad[:6],
            "s": round(time.monotonic() - t0, 2),
        }

    def readback_restore(self, st: dict) -> dict:
        """Puts back, as readback_begin left them, the pool pages the
        megakernel's step changed among those the read-back holds (the step's
        own pages and the probe pages, and with TPU_MK_READBACK_PLACEMENT the
        index pools whole), so the stock step that follows writes from the
        state the megakernel's step started from: the pages as they were, and
        with TPU_MK_READBACK_SENTINEL every own page with its own slots holding
        the sentinel again."""
        import numpy as np

        put: dict[tuple, dict[int, Any]] = {
            key: dict(pages) for key, pages in st.get("sentinel_pages", {}).items()
        }
        for b, a in (("before", "after"), ("probe_before", "probe_after_mk")):
            if b not in st or a not in st:
                continue
            for key, pages in st[a].items():
                for p, pg in pages.items():
                    pg0 = st[b][key][p]
                    if int(p) not in put.get(key, {}) and not np.array_equal(pg, pg0):
                        put.setdefault(key, {})[int(p)] = pg0
        for li, rows in st.get("index_mk_whole", {}).items():
            for p in sorted({int(r) // PAGE_SLOTS for r in rows}):
                put.setdefault((li, "index"), {}).setdefault(
                    p, st["index_whole"][li][p]
                )
        st["restored"] = True
        return self._put_pages(put)

    def _sentinel_fixup(self, st: dict, stock: dict) -> dict:
        """After the stock step: every own slot that still holds the sentinel
        (stock did not write it) takes back the bytes it held before the
        read-back, so no sentinel stays in a pool the engine reads on."""
        byte, own = st["sentinel"], st["own_by_page"]
        put: dict[tuple, dict[int, Any]] = {}
        left = []
        for key, pages in stock.items():
            for p, pg in pages.items():
                sl = _sentinel_slots(key[1], pg, own.get(p, []), byte)
                if sl:
                    put.setdefault(key, {})[int(p)] = _with_slots(
                        key[1], pg, sl, src=st["before"][key][p]
                    )
                    left += [[key[0], key[1], int(p), x] for x in sl]
        rep = self._put_pages(put) if put else {"pages": 0, "bad": 0}
        return {"slots": len(left), "first": left[:8], "put": rep}

    def _placement(self, st: dict, stock: dict) -> dict:
        """The slots each step wrote from the state the read-back started
        from (the stock step writes from the pages readback_restore put
        back), by pool and layer, held against each other and the step's own
        rows (`_set_row`): every pool on the step's own pages and the probe
        pages, and the index pools whole, with the slots off those pages
        counted. A slot is written when it changed, or with the sentinel, an
        own slot when its sentinel is gone."""
        own = {int(d) for _t, d in st["own"]}
        sets: dict[tuple, list] = {}
        read: dict[tuple, set] = {}
        views = [(st["before"], st["after"], stock)]
        if "probe_stock" in st:
            views.append((st["probe_before"], st["probe_after_mk"], st["probe_stock"]))
        byte = st.get("sentinel")
        own_pp = st.get("own_by_page", {}) if byte is not None else {}
        for b0, a1, s2 in views:
            for key, pages in b0.items():
                seen = read.setdefault(key, set())
                e = sets.setdefault(key, [set(), set()])
                for p, pg0 in pages.items():
                    if p in seen:
                        continue
                    seen.add(p)
                    base = int(p) * PAGE_SLOTS
                    osl = own_pp.get(p, [])
                    for arm, now in ((0, a1[key][p]), (1, s2[key][p])):
                        # (under the sentinel an own slot is written when its
                        # sentinel is gone; any other slot when it changed)
                        w = {int(x) for x in _slots_changed(key[1], now, pg0)}
                        if byte is not None:
                            w = (w - set(osl)) | (
                                set(osl) - set(_sentinel_slots(key[1], now, osl, byte))
                            )
                        e[arm].update(base + x for x in w)
        out: dict = {"index": [], "nope": [], "rope": []}
        first: list = []
        for (li, what), (m, k) in sorted(sets.items()):
            out[what].append(_set_row(li, m, k, own))
            first += [
                [li, what, r // PAGE_SLOTS, r % PAGE_SLOTS, "mk" if r in m else "stock"]
                for r in sorted(m ^ k)[:2]
            ]
        whole = []
        if "index_whole" in st:
            t0 = time.monotonic()
            for li, a0 in st["index_whole"].items():
                k = set(
                    _pool_slots_changed(_host(self.pools[li]["index"]), a0).tolist()
                )
                m = set(st["index_mk_whole"][li].tolist())
                if byte is not None:
                    # (the own slots, all on the own pages, as read there)
                    pm, pk = sets.get((li, "index"), [set(), set()])
                    m = (m - own) | (pm & own)
                    k = (k - own) | (pk & own)
                pages = read.get((li, "index"), set())
                whole.append(
                    _set_row(li, m, k, own)
                    + [
                        sum(1 for r in m if r // PAGE_SLOTS not in pages),
                        sum(1 for r in k if r // PAGE_SLOTS not in pages),
                    ]
                )
                first += [
                    [
                        li,
                        "index_whole",
                        r // PAGE_SLOTS,
                        r % PAGE_SLOTS,
                        "mk" if r in m else "stock",
                    ]
                    for r in sorted(m ^ k)[:2]
                ]
            st["whole_s"].append(round(time.monotonic() - t0, 2))
            del st["index_whole"]
        rows = [r for v in out.values() for r in v] + whole
        return {
            "columns": [
                "layer",
                "mk",
                "stock",
                "mk_not_stock",
                "stock_not_mk",
                "own_not_mk",
                "mk_not_own",
                "own_not_stock",
                "stock_not_own",
            ],
            "pages": out,
            # (the columns, then the changed slots off the read-back's pages:
            # the megakernel's, stock's)
            "index_whole": whole,
            "whole_s": st.get("whole_s"),
            "equal": all(r[3] == 0 and r[4] == 0 for r in rows),
            "first": first[:12],
            "sentinel": byte,
            "sentinel_put": st.get("sentinel_put"),
        }

    def readback_stock(self, st: dict) -> dict:
        """After the stock step that the read-back runs on the same step (it
        writes the step's KV rows again): for each kind's last layer whose
        staged slab the buffers hold, the slab's rows, the rows the
        megakernel's scatter left in the pool and stock's rows, compared
        (slab = pool with both wrong points at the page write or its operands,
        slab right and pool wrong at the scatter), each side's all-zero rows
        counted. Every layer's rows against stock's: rows byte-equal, e4m3
        steps, all-zero rows and rows the step left as they were, the decoded
        rows' relative L2, and the same by request (`_rows_by_request`). Every
        indexer layer's index records against stock's (`_index_rows`). After
        readback_restore, the slots each step changed (`_placement`). On
        every rank (rank 0 alone with TPU_MK_READBACK_ROWS_ALL=0) every layer's
        raw rows (the megakernel's, stock's and the slabs', and each indexer
        layer's index records before the step, the megakernel's and stock's)
        are kept in mk-rows-rank<RR>-<n>.npz, n the read-back's count."""
        import numpy as np

        if "after" not in st:
            return {}
        own = st["own"]
        stock = self._pool_pages(st["rows"])
        out = []
        keep: dict = {}

        def rows(pages, what):
            if what == "nope":
                return np.stack([pages[d // 256][d % 256] for _t, d in own])
            if what == "index":
                return np.stack(
                    [pages[d // 256][:, :, d % 256].reshape(-1) for _t, d in own]
                )
            return np.stack(
                [pages[d // 256].reshape(256, -1)[d % 256] for _t, d in own]
            )

        layers = {li: (c, sl) for c, li, sl in st["latent"]}
        req = np.asarray([t // MT.ROWS_PER_REQ for t, _d in own], np.int64)
        every = sorted(li for li, what in stock if what == "nope")
        for li in every:
            if not own:
                continue
            mk_n, sk_n = (
                rows(st["after"][(li, "nope")], "nope"),
                rows(stock[(li, "nope")], "nope"),
            )
            mk_r, sk_r = (
                rows(st["after"][(li, "rope")], "rope"),
                rows(stock[(li, "rope")], "rope"),
            )
            was_n = rows(st["before"][(li, "nope")], "nope")
            ent: dict = {
                "layer": li,
                "rows": len(own),
                "mk_eq_stock_nope": int((mk_n == sk_n).all(axis=1).sum()),
                "mk_eq_stock_rope": int((mk_r == sk_r).all(axis=1).sum()),
                "zero_rows_mk_nope": int((mk_n == 0).all(axis=1).sum()),
                "zero_rows_stock_nope": int((sk_n == 0).all(axis=1).sum()),
                "zero_rows_mk_rope": int((mk_r == 0).all(axis=1).sum()),
                "unchanged_rows_mk_nope": int((mk_n == was_n).all(axis=1).sum()),
                "nope_steps": _e4m3_steps(mk_n, sk_n),
                "rope_steps": _e4m3_steps(mk_r, sk_r),
                "nope_rel_l2": _e4m3_rel_l2(mk_n, sk_n),
                "rope_rel_l2": _e4m3_rel_l2(mk_r, sk_r),
                "by_request": _rows_by_request(mk_n, sk_n, mk_r, sk_r, was_n, req),
            }
            if st.get("sentinel") is not None:
                b = st["sentinel"]
                for nm, x in (
                    ("mk_nope", mk_n),
                    ("stock_nope", sk_n),
                    ("mk_rope", mk_r),
                    ("stock_rope", sk_r),
                ):
                    u8 = np.ascontiguousarray(x).view(np.uint8).reshape(len(x), -1)
                    ent[f"sentinel_rows_{nm}"] = int((u8 == b).all(axis=1).sum())
            if li <= 3 or li in layers:
                ent.update(
                    bytes_mk_nope=_byte_hist(mk_n),
                    bytes_stock_nope=_byte_hist(sk_n),
                    bytes_mk_rope=_byte_hist(mk_r),
                    bytes_stock_rope=_byte_hist(sk_r),
                )
            slab = None
            if li in layers:
                c, sl = layers[li]
                stl = st["stg"].get(f"nl_{c}_stl")
                if stl is not None:
                    cap = stl.shape[0] // self.stage_slabs[c]
                    slab = stl[sl * cap : sl * cap + len(own)]
                    as_set = lambda x: sorted(map(bytes, x))  # noqa: E731
                    ent.update(
                        kind=c,
                        slab_eq_mk_pool=as_set(slab) == as_set(mk_n),
                        slab_eq_stock=as_set(slab) == as_set(sk_n),
                        zero_rows_slab=int((slab == 0).all(axis=1).sum()),
                        bytes_slab=_byte_hist(slab),
                    )
            out.append(ent)
            if self.rank == 0 or envs.TPU_MK_READBACK_ROWS_ALL:
                keep.update(
                    {
                        f"L{li}_mk_nope": mk_n,
                        f"L{li}_stock_nope": sk_n,
                        f"L{li}_mk_rope": mk_r,
                        f"L{li}_stock_rope": sk_r,
                    }
                )
                if slab is not None:
                    keep[f"L{li}_slab"] = slab
        index = []
        ts = [t for t, _d in own]
        for li in sorted(li for li, what in stock if what == "index"):
            if not own:
                continue
            mk_i = rows(st["after"][(li, "index")], "index")
            sk_i = rows(stock[(li, "index")], "index")
            was_i = rows(st["before"][(li, "index")], "index")
            ent_i = {"layer": li, **_index_rows(mk_i, sk_i, was_i, ts)}
            if st.get("sentinel") is not None:
                b = st["sentinel"]
                ent_i["sentinel_rows_mk"] = int((mk_i == b).all(axis=1).sum())
                ent_i["sentinel_rows_stock"] = int((sk_i == b).all(axis=1).sum())
            index.append(ent_i)
            if self.rank == 0 or envs.TPU_MK_READBACK_ROWS_ALL:
                keep.update(
                    {
                        f"L{li}_mk_index": mk_i,
                        f"L{li}_stock_index": sk_i,
                        f"L{li}_before_index": was_i,
                    }
                )
        res: dict = {"layers": out, "index": index}
        if st.get("restored") and own:
            res["placement"] = self._placement(st, stock)
        if st.get("sentinel") is not None:
            res["sentinel_left"] = self._sentinel_fixup(st, stock)
        if keep:
            keep["own_rows"] = np.asarray(own, np.int64)
            path = os.path.join(
                envs.CDK_OUTPUT_DIR or "/tmp",
                f"mk-rows-rank{self.rank:02d}-{self.rows_kept:02d}.npz",
            )
            self.rows_kept += 1
            np.savez(path, **keep)
        return res

    def _own_group(self, after: dict, own: list) -> dict:
        """The own-token patch as the step left it (design 23.4, ruling
        107.4): each patching kind's flag nought, and in each slot of the
        caller's buffer that a patching layer wrote last
        (CutServe.own_readback), each live request's own group as that
        layer's core read it. The tiles' heads are read from the slot itself
        (S1b's records are its calls' outputs, not an operand the read-back
        can read): each request whose own tokens this member holds has
        exactly one tile whose first rows are the layer's pool rows of those
        tokens in step order, and that tile's rotary row holds their rotary
        keys in the tokens' byte lanes. `ok` is None where the build has no
        patch."""
        import numpy as np

        spec = self.own_rb
        if not spec["flags"]:
            return {"ok": None}
        MC = importlib.import_module("bottomup.templates.mla_core")
        pos = {r[0]: i for i, r in enumerate(self.roles)}
        flags = {
            f: _host(self.args[pos[f]][0, :4]).astype(np.int64).tolist()
            for f in spec["flags"]
        }
        T = self.spec["T"]
        byq: dict[int, list[int]] = {}
        for t, d in own:
            byq.setdefault(t // T, []).append(d)
        out: dict = {"flags": flags, "requests": len(byq), "slots": []}
        buf = self.args[pos[spec["buffer"]]]
        for e in spec["slots"]:
            base, G, tile = e["slot"] * e["slot_rows"], e["gath_rows"], e["tile"]
            tc = e["tiles_cap"]
            # (each tile's first four rows and its first rotary row, two
            # strided slices of the slot)
            slot = buf[base : base + tc * G].reshape(tc, G, -1)
            heads = _host(slot[:, :4, :])
            rots = _host(slot[:, tile, :])
            nope, rope = after[(e["layer"], "nope")], after[(e["layer"], "rope")]
            missing, twice, rot_bad, found = [], [], 0, {}
            for q, ds in sorted(byq.items()):
                want = np.stack([nope[d // 256][d % 256] for d in ds])
                hit = np.nonzero((heads[:, : len(ds)] == want[None]).all(axis=(1, 2)))[
                    0
                ]
                if len(hit) != 1:
                    (missing if not len(hit) else twice).append(q)
                    continue
                found[q] = int(hit[0])
                w16 = np.zeros((4, 16), np.uint32)
                m = np.zeros((4, 64), np.uint8)
                for b, d in enumerate(ds):
                    w16[b] = rope[d // 256].reshape(256, -1)[d % 256]
                    m[b] = 0xFF
                wq, mq = MC.rope_quads(MC.rope_bytes(w16))[0], MC.rope_quads(m)[0]
                rot_bad += int(((rots[hit[0]] ^ wq) & mq).any())
            out["slots"].append(
                {
                    "slot": e["slot"],
                    "layer": e["layer"],
                    "kind": e["kind"],
                    "groups": len(found),
                    "tokens": sum(len(byq[q]) for q in found),
                    "first_tiles": sorted(found.values())[:8],
                    "requests_without_their_group": missing,
                    "requests_at_two_tiles": twice,
                    "rotary_rows_differing": rot_bad,
                }
            )
        out["ok"] = (
            all(not any(f) for f in flags.values())
            and bool(out["slots"])
            and all(
                not s_["requests_without_their_group"]
                and not s_["requests_at_two_tiles"]
                and s_["rotary_rows_differing"] == 0
                for s_ in out["slots"]
            )
        )
        return out


def table_host_dtypes(sv, rank: int) -> dict[str, Any]:
    """The dtype the host gives each of the step's tables on rank `rank`: its
    table on the host (the build's per-rank tables), else the program's static
    of that name, as `Serve.static_tables` takes them."""
    import numpy as np

    host = sv.db.tables(sv.db.ranks.index(rank))
    builts = getattr(sv, "builts", None) or [sv.built]
    out: dict[str, Any] = {}
    for n in sv.tables:
        if n in host:
            out[n] = np.asarray(host[n]).dtype
            continue
        st = next((b.statics[n] for b in builts if n in b.statics), None)
        if st is not None:
            out[n] = np.asarray(st).dtype
    return out


def lay_float_tables(tabs: dict, host_dtypes: dict) -> list[str]:
    """Lays every table the host holds in a floating dtype as float32 in
    `tabs` (in place) and returns their names. `Serve.static_tables` gives such
    a table as its float32 bits viewed as int32, and the operand's dtype is the
    kernel's: a template reads an smem table's entries in the dtype of the
    operand it is given (emit takes smem inputs as tables, TableView reads the
    ref as it is), so an int32 view of the k scale 1.0 reads as 1065353216.
    The driver and the replay pass these tables as float32."""
    import numpy as np

    names = []
    for n in sorted(tabs):
        dt = host_dtypes.get(n)
        if dt is None or np.dtype(dt).kind != "f":
            continue
        v = np.ascontiguousarray(tabs[n])
        if v.dtype == np.float32:
            names.append(n)
            continue
        if v.dtype.itemsize != 4:
            raise ValueError(
                f"table {n}: the host's {np.dtype(dt)} laid as {v.dtype}, not as "
                "its 32-bit words"
            )
        tabs[n] = v.view(np.float32)
        names.append(n)
    return names


def check_float_tables(names: list[str], laid: dict) -> None:
    """Refuses a float table laid in another dtype than float32, naming it:
    the kernel would read its entries' bits as integers."""
    bad = [
        f"{n}: {laid[n].dtype}"
        for n in names
        if n in laid and laid[n].dtype != torch.float32
    ]
    if bad:
        raise ValueError(
            f"{len(bad)} float tables are not laid as float32, so the kernel "
            f"would read their bits as integers: {bad[:8]}"
        )


def _host(t: torch.Tensor):
    """Tensor `t` read to the host as numpy, uint32 kept as uint32: the
    device tensor itself is copied (no dtype view on the device), then viewed
    on the host."""
    import numpy as np

    h = t.cpu()
    if h.dtype == torch.uint32:
        return h.view(torch.int32).numpy().view(np.uint32).copy()
    return h.numpy().copy()


DIGEST_K = 0x9E3779B1
DIGEST_CHUNK = 1 << 24


def feed_digest(h: Any, x: Any) -> None:
    """Feeds `x` to the hash `h` in a form that does not depend on object
    identity: an array by its dtype, shape and bytes, a mapping by sorted
    keys, a sequence in order, a set sorted, anything else by its JSON
    form."""
    import numpy as np

    if isinstance(x, torch.Tensor):
        x = _np(x.detach().to("cpu"))
    if isinstance(x, np.ndarray):
        a = np.ascontiguousarray(x)
        h.update(f"nd:{a.dtype}:{list(a.shape)}:".encode())
        h.update(a.reshape(-1).view(np.uint8).data)
    elif isinstance(x, dict):
        h.update(b"{")
        for k in sorted(x, key=str):
            feed_digest(h, str(k))
            feed_digest(h, x[k])
        h.update(b"}")
    elif isinstance(x, (list, tuple)):
        h.update(b"[")
        for v in x:
            feed_digest(h, v)
        h.update(b"]")
    elif isinstance(x, (set, frozenset)):
        feed_digest(h, sorted(x, key=repr))
    elif hasattr(x, "shape") and hasattr(x, "dtype") and not isinstance(x, type):
        feed_digest(h, np.asarray(x))
    else:
        h.update(json.dumps(x, default=str).encode())


def digest_host(a) -> int:
    """An order-sensitive digest of array `a`'s bytes: over its 32-bit words
    w_i (the bytes zero-padded to a whole word), the sum of
    (w_i ^ (i K)) (i | 1) mod 2**32."""
    import numpy as np

    b = np.ascontiguousarray(a).view(np.uint8).reshape(-1)
    if b.size % 4:
        b = np.concatenate([b, np.zeros(4 - b.size % 4, np.uint8)])
    w = b.view(np.uint32)
    m = min(w.size, DIGEST_CHUNK)
    i, x = np.empty(m, np.uint32), np.empty(m, np.uint32)
    h = 0
    # uint32 arrays wrap mod 2**32 in every product below, and a chunk's
    # terms (below 2**32 each) sum in uint64 without overflow.
    for s0 in range(0, w.size, DIGEST_CHUNK):
        n = min(w.size - s0, DIGEST_CHUNK)
        ic, xc = i[:n], x[:n]
        ic[:] = np.arange(n, dtype=np.uint32)
        ic += np.uint32(s0 & 0xFFFFFFFF)
        np.multiply(ic, np.uint32(DIGEST_K), out=xc)
        xc ^= w[s0 : s0 + n]
        ic |= np.uint32(1)
        xc *= ic
        h = (h + int(xc.sum(dtype=np.uint64))) & 0xFFFFFFFF
    return h


def host_bytes(t: torch.Tensor):
    """Tensor `t`'s bytes on the host in its logical row-major order: a uint8
    array of shape t.shape + (element size,). A device-to-host transfer of the
    tensor as it is, with no device program."""
    h = t.detach().to("cpu").contiguous()
    b = h.reshape(-1).view(torch.uint8).numpy()
    return b.reshape(tuple(t.shape) + (t.element_size(),))


def digests_of(b, by_ordinal: bool) -> list[int]:
    """`digest_host` of the bytes `b` (`host_bytes`) whole and, with
    `by_ordinal`, of each b[o] along the first axis: the values
    `digest_device` gives for the tensor and for each t[o]."""
    d = [digest_host(b)]
    if by_ordinal:
        d += [digest_host(b[o]) for o in range(b.shape[0])]
    return d


def _host_rss() -> dict[str, int]:
    """This process's resident set and its peak (VmRSS, VmHWM), in bytes."""
    out = {}
    try:
        with open("/proc/self/status") as f:
            for line in f:
                k, _, v = line.partition(":")
                if k in ("VmRSS", "VmHWM"):
                    out[k] = int(v.split()[0]) * 1024
    except OSError:
        pass
    return out


def _reset_host_peak() -> bool:
    """Resets this process's VmHWM to its current resident set."""
    try:
        with open("/proc/self/clear_refs", "w") as f:
            f.write("5")
        return True
    except OSError:
        return False


def bind_digests(roles, args, host: dict, rank: int, ref_path: str = "") -> dict:
    """The bind check: every weight and expert operand as the op takes it
    (`args`, `roles` the op's (name, role, ...) entries), read back from its
    device one operand at a time (`host_bytes`, the host copy freed before the
    next read) and digested on the host (`digests_of`), each operand whole and
    a weight (its kind's layers stacked) by ordinal too. A weight's whole
    digest is checked against its host array's before the upload (`host`, by
    name, `digest_host`); the operands are compared with the reference
    digests of the driver's weights dump laid by the same function
    (`ref_path`, a JSON {rank: {operand: [whole, by ordinal...]}}) where one
    is given; all logged (MK_DIGESTS, MK_DIGEST_REF). Raises on a weight whose
    bytes differ from its upload. Returns the summary (the read-back's and the
    digests' seconds, the bytes read, the host resident peak) and the digests
    by operand."""
    t0 = time.monotonic()
    rss0 = _host_rss()
    hwm_reset = _reset_host_peak()
    got: dict[str, list[int]] = {}
    bad = []
    nbytes = big = 0
    d2h_s = digest_s = 0.0
    rss_max = rss0.get("VmRSS", 0)
    for (name, role, *_r), a in zip(roles, args):
        if role not in ("weight", "expert") or a is None:
            continue
        t1 = time.perf_counter()
        b = host_bytes(a)
        t2 = time.perf_counter()
        rss_max = max(rss_max, _host_rss().get("VmRSS", 0))
        got[name] = d = digests_of(b, role == "weight")
        d2h_s += t2 - t1
        digest_s += time.perf_counter() - t2
        nbytes += b.nbytes
        big = max(big, b.nbytes)
        del b
        if role == "weight" and name in host and host[name] != d[0]:
            bad.append(name)
    rss1 = _host_rss()
    logger.info(
        "MK_DIGESTS %s",
        json.dumps({"rank": rank, "digests": got, "upload_differs": bad}),
    )
    if ref_path and os.path.isfile(ref_path):
        with open(ref_path) as f:
            ref = json.load(f).get(str(rank), {})
        # (an entry None: not in the reference; -1 the whole operand, k >= 0
        # its ordinal k)
        differ = {
            n: off
            for n, v in ref.items()
            if n in got
            and (
                off := [
                    o - 1
                    for o, (x, y) in enumerate(zip(got[n], v))
                    if y is not None and x != y
                ]
            )
        }
        logger.info(
            "MK_DIGEST_REF %s",
            json.dumps(
                {
                    "rank": rank,
                    "compared": sorted(n for n in ref if n in got),
                    "not_in_op": sorted(n for n in ref if n not in got),
                    "differ": differ,
                }
            ),
        )
    if bad:
        raise RuntimeError(
            f"cut op: {len(bad)} weight operands differ from their host "
            f"arrays after the upload: {bad[:8]}"
        )
    summary = {
        "operands": len(got),
        "weights_checked": len(host),
        "form": "readback",
        "bytes": int(nbytes),
        "largest_bytes": int(big),
        "d2h_s": round(d2h_s, 1),
        "digest_s": round(digest_s, 1),
        "s": round(time.monotonic() - t0, 1),
        "host_rss_before": rss0.get("VmRSS"),
        "host_rss_after": rss1.get("VmRSS"),
        "host_rss_max_sampled": int(rss_max),
        # (VmHWM since the reset: the whole read-back's resident peak)
        "host_peak": rss1.get("VmHWM") if hwm_reset else None,
    }
    return {"summary": summary, "digests": got}


def digest_device(t: torch.Tensor) -> int:
    """`digest_host` of tensor `t` computed on its device in int32 arithmetic,
    which wraps as the host's mod 2**32 does; the tensor is read as it is (a
    dtype view for the read only), a chunk of words at a time."""
    w = t.reshape(-1).view(torch.uint8)
    n = w.numel()
    if n % 4:
        w = torch.cat([w, torch.zeros(4 - n % 4, dtype=torch.uint8, device=t.device)])
    w = w.view(torch.int32)
    k = torch.tensor(DIGEST_K - (1 << 32), dtype=torch.int32, device=t.device)
    h = torch.zeros((), dtype=torch.int32, device=t.device)
    for s0 in range(0, w.numel(), DIGEST_CHUNK):
        m = min(w.numel(), s0 + DIGEST_CHUNK) - s0
        i = torch.arange(s0, s0 + m, dtype=torch.int32, device=t.device)
        h = h + torch.sum((w[s0 : s0 + m] ^ (i * k)) * (i | 1), dtype=torch.int32)
    return int(h.item()) & 0xFFFFFFFF


def _byte_hist(a) -> dict:
    """The e4m3 bytes of word rows ``a`` counted as 0x00, 0x80 and every other
    value: all 0x00 is a row nothing wrote, 0x00 and 0x80 alone a write of
    signed zeros (a zero input times the norm weight's sign)."""
    import numpy as np

    b = np.ascontiguousarray(a).view(np.uint8)
    z, n = int((b == 0).sum()), int((b == 0x80).sum())
    return {"0x00": z, "0x80": n, "other": int(b.size) - z - n}


def _e4m3_steps(a, b) -> dict:
    """E4m3 bytes `a` against `b` (word rows), element by element, in steps of
    the e4m3 grid (sign and magnitude code as one ordered integer, both zeros
    0): how many differ by one step, by more, and the most."""
    import numpy as np

    def order(v):
        m = (v & 0x7F).astype(np.int16)
        return np.where(v & 0x80, -m, m)

    x = np.ascontiguousarray(a).view(np.uint8)
    y = np.ascontiguousarray(b).view(np.uint8)
    d = np.abs(order(x) - order(y))
    return {
        "elements": int(d.size),
        "one_step": int((d == 1).sum()),
        "over_one_step": int((d > 1).sum()),
        "max_steps": int(d.max()) if d.size else 0,
    }


def _e4m3_values(a):
    """E4m3 (fn) bytes of word rows `a` as float64 values, one row a row; the
    two NaN codes read as 0."""
    import numpy as np

    v = np.arange(256)
    e, m = (v >> 3) & 0xF, (v & 7).astype(np.float64)
    mag = np.where(e == 0, m / 8 * 2.0**-6, (1 + m / 8) * 2.0 ** (e - 7))
    lut = np.where(v & 0x80, -mag, mag)
    lut[(v & 0x7F) == 0x7F] = 0.0
    b = np.ascontiguousarray(a).view(np.uint8).reshape(len(a), -1)
    return lut[b]


def _e4m3_rel_l2(a, b) -> float:
    """Relative L2 of e4m3 rows `a` against `b`, decoded, over all rows."""
    import numpy as np

    x, y = _e4m3_values(a), _e4m3_values(b)
    return round(float(np.linalg.norm(x - y) / max(np.linalg.norm(y), 1e-30)), 5)


def _rows_by_request(mk_n, sk_n, mk_r, sk_r, was_n, req) -> dict:
    """One layer's rows by request (`req`: each own row's request, its step
    row // ROWS_PER_REQ), lists aligned with "req": nope elements one e4m3
    step and more than one step off stock's, rope more than one step off,
    the decoded nope rows' relative L2, and the megakernel's all-zero and
    unchanged nope rows."""
    import numpy as np

    def order(v):
        m = (v & 0x7F).astype(np.int16)
        return np.where(v & 0x80, -m, m)

    def steps(a, b):
        x = np.ascontiguousarray(a).view(np.uint8).reshape(len(a), -1)
        y = np.ascontiguousarray(b).view(np.uint8).reshape(len(b), -1)
        return np.abs(order(x) - order(y))

    dn, dr = steps(mk_n, sk_n), steps(mk_r, sk_r)
    x, y = _e4m3_values(mk_n), _e4m3_values(sk_n)
    zero = (np.ascontiguousarray(mk_n).view(np.uint8).reshape(len(mk_n), -1) == 0).all(
        axis=1
    )
    same = (mk_n == was_n).reshape(len(mk_n), -1).all(axis=1)
    out: dict = {
        k: []
        for k in (
            "req",
            "nope_one",
            "nope_over",
            "rope_over",
            "nope_rel_l2",
            "zero_rows",
            "unchanged_rows",
        )
    }
    for q in sorted(set(req.tolist())):
        m = req == q
        out["req"].append(int(q))
        out["nope_one"].append(int((dn[m] == 1).sum()))
        out["nope_over"].append(int((dn[m] > 1).sum()))
        out["rope_over"].append(int((dr[m] > 1).sum()))
        out["nope_rel_l2"].append(
            round(
                float(np.linalg.norm(x[m] - y[m]) / max(np.linalg.norm(y[m]), 1e-30)), 4
            )
        )
        out["zero_rows"].append(int(zero[m].sum()))
        out["unchanged_rows"].append(int(same[m].sum()))
    return out


# An index pool record (a slot's lane of a seq-along-lane page, kernels/
# deepseek_v4/streamindex_topk/kv_cache_append.py): 128 e4m3 key bytes, the
# key's UE8M0 scale byte (2 ** (byte - 127)), then three bytes the writer
# zeroes.
INDEX_KEY_BYTES = 128
INDEX_SCALE_BYTE = 128
# The e4m3 magnitude codes of a key's largest element next to its scale's
# power-of-two step: 448 (0x7E) just under it, 224 (0x76) just over it at
# twice the scale.
INDEX_EDGE_CODES = (0x76, 0x7E)
# Slots a pool page holds.
PAGE_SLOTS = 256


def _e4m3_order(v):
    """E4m3 bytes `v` as ordered integers (sign and magnitude code, both
    zeros 0)."""
    import numpy as np

    m = (np.asarray(v) & 0x7F).astype(np.int32)
    return np.where(np.asarray(v) & 0x80, -m, m)


def _e4m3_grid():
    """The finite e4m3 (fn) values in ascending order and each one's ordered
    integer (`_e4m3_order`)."""
    import numpy as np

    codes = np.arange(256, dtype=np.uint8)
    codes = codes[(codes & 0x7F) != 0x7F]
    vals = _e4m3_values(codes[None])[0]
    i = np.argsort(vals, kind="stable")
    return vals[i], _e4m3_order(codes[i])


def _index_steps(mk, sk):
    """The key elements of index records `mk` against stock's `sk` (uint8
    [n, >= 129]) in steps of stock's e4m3 grid, [n, 128]: where the two scale
    bytes agree, the codes' ordered distance; where they differ, the
    megakernel's value taken to stock's scale and rounded to the nearest e4m3
    value (clamped at 448), against stock's code."""
    import numpy as np

    km, ks = mk[:, :INDEX_KEY_BYTES], sk[:, :INDEX_KEY_BYTES]
    d = np.abs(_e4m3_order(km) - _e4m3_order(ks))
    other = mk[:, INDEX_SCALE_BYTE] != sk[:, INDEX_SCALE_BYTE]
    if other.any():
        vals, ords = _e4m3_grid()
        shift = mk[other, INDEX_SCALE_BYTE].astype(np.int32) - sk[
            other, INDEX_SCALE_BYTE
        ].astype(np.int32)
        v = np.clip(
            _e4m3_values(km[other]) * np.ldexp(1.0, shift)[:, None], vals[0], vals[-1]
        )
        j = np.clip(np.searchsorted(vals, v), 1, len(vals) - 1)
        j = np.where(np.abs(v - vals[j - 1]) <= np.abs(vals[j] - v), j - 1, j)
        d[other] = np.abs(ords[j] - _e4m3_order(ks[other]))
    return d


def _index_values(rec):
    """Index records (uint8 [n, >= 129]) as float64 keys, [n, 128]: the e4m3
    key times its UE8M0 scale."""
    import numpy as np

    scale = np.ldexp(1.0, rec[:, INDEX_SCALE_BYTE].astype(np.int32) - 127)
    return _e4m3_values(rec[:, :INDEX_KEY_BYTES]) * scale[:, None]


def _index_rows(mk, sk, was, ts) -> dict:
    """One indexer layer's own rows: the megakernel's index records `mk`
    against stock's `sk` (uint8 [n, 132]; `was` the records before the step,
    `ts` each row's step row). Rows byte-equal; rows whose scale byte differs
    (step row, request, the megakernel's byte, stock's); rows whose tail
    bytes differ; key elements one step and more than one step off in
    stock's units (`_index_steps`); the decoded keys' relative L2; all-zero
    and unchanged rows; the rows whose largest key element sits next to the
    scale's power-of-two step on either side (INDEX_EDGE_CODES) apart; and
    the counts by request."""
    import numpy as np

    req = np.asarray(ts, np.int64) // MT.ROWS_PER_REQ
    eq = (mk == sk).all(axis=1)
    sc_m = mk[:, INDEX_SCALE_BYTE].astype(np.int64)
    sc_s = sk[:, INDEX_SCALE_BYTE].astype(np.int64)
    other = sc_m != sc_s
    tail = (mk[:, INDEX_SCALE_BYTE + 1 :] != sk[:, INDEX_SCALE_BYTE + 1 :]).any(axis=1)
    d = _index_steps(mk, sk)
    x, y = _index_values(mk), _index_values(sk)
    top_m = (mk[:, :INDEX_KEY_BYTES] & 0x7F).max(axis=1)
    top_s = (sk[:, :INDEX_KEY_BYTES] & 0x7F).max(axis=1)
    edge = np.isin(top_m, INDEX_EDGE_CODES) | np.isin(top_s, INDEX_EDGE_CODES)

    def listed(mask):
        return [
            [
                int(ts[i]),
                int(req[i]),
                int(sc_m[i]),
                int(sc_s[i]),
                int(top_m[i]),
                int(top_s[i]),
            ]
            for i in np.nonzero(mask)[0][:16]
        ]

    by: dict = {
        k: [] for k in ("req", "rows", "rows_equal", "scale_differ", "one", "over")
    }
    for q in sorted(set(req.tolist())):
        m = req == q
        by["req"].append(int(q))
        by["rows"].append(int(m.sum()))
        by["rows_equal"].append(int(eq[m].sum()))
        by["scale_differ"].append(int(other[m].sum()))
        by["one"].append(int((d[m] == 1).sum()))
        by["over"].append(int((d[m] > 1).sum()))
    return {
        "rows": int(len(mk)),
        "rows_equal": int(eq.sum()),
        "scale_differ": int(other.sum()),
        # (step row, request, megakernel scale byte, stock's, the largest key
        # magnitude codes, the megakernel's and stock's)
        "scale_differ_rows": listed(other),
        "tail_differ": int(tail.sum()),
        "key_steps": {
            "elements": int(d.size),
            "one_step": int((d == 1).sum()),
            "over_one_step": int((d > 1).sum()),
            "max_steps": int(d.max()) if d.size else 0,
        },
        "rel_l2": round(
            float(np.linalg.norm(x - y) / max(np.linalg.norm(y), 1e-30)), 5
        ),
        "zero_rows_mk": int((mk == 0).all(axis=1).sum()),
        "zero_rows_stock": int((sk == 0).all(axis=1).sum()),
        "unchanged_rows_mk": int((mk == was).all(axis=1).sum()),
        "edge": {
            "rows": int(edge.sum()),
            "rows_equal": int(eq[edge].sum()),
            "scale_differ": int(other[edge].sum()),
            "list": listed(edge),
        },
        "by_request": by,
    }


def _slots_changed(what: str, a, b):
    """The slots of one pool page whose record differs between its copies
    `a` and `b`: an index slot's lane, a latent slot's row, a rotary slot's
    16 words."""
    import numpy as np

    if what == "index":
        diff = (a != b).reshape(a.shape[0], -1, a.shape[-1]).any(axis=(0, 1))
    elif what == "nope":
        diff = (a != b).any(axis=1)
    else:
        diff = (a.reshape(PAGE_SLOTS, -1) != b.reshape(PAGE_SLOTS, -1)).any(axis=1)
    return np.nonzero(diff)[0]


def _pool_slots_changed(a, b, chunk: int = 256):
    """Flat rows (page * slots + slot) whose record differs between two
    copies of a whole index pool (u8 [pages, G, 4, slots]), compared `chunk`
    pages at a time."""
    import numpy as np

    out = []
    slots = a.shape[-1]
    for p0 in range(0, a.shape[0], chunk):
        x, y = a[p0 : p0 + chunk], b[p0 : p0 + chunk]
        hit = (x != y).reshape(x.shape[0], -1, slots).any(axis=1)
        pg, sl = np.nonzero(hit)
        out.append((pg.astype(np.int64) + p0) * slots + sl)
    return np.concatenate(out) if out else np.zeros(0, np.int64)


def _set_row(li: int, mk: set, sk: set, own: set) -> list[int]:
    """[layer, slots the megakernel changed, slots stock changed, changed by
    the megakernel alone, by stock alone, own rows the megakernel left, slots
    the megakernel changed outside the own rows, own rows stock left, slots
    stock changed outside the own rows]. An own row an arm left is one that
    arm wrote with the bytes the slot held, or did not write."""
    return [
        li,
        len(mk),
        len(sk),
        len(mk - sk),
        len(sk - mk),
        len(own - mk),
        len(mk - own),
        len(own - sk),
        len(sk - own),
    ]


def _sentinel_byte() -> int | None:
    """The read-back's sentinel byte (TPU_MK_READBACK_SENTINEL, under
    TPU_MK_READBACK_PLACEMENT), or None."""
    v = envs.TPU_MK_READBACK_SENTINEL.strip()
    if not v or not envs.TPU_MK_READBACK_PLACEMENT:
        return None
    return int(v, 16) & 0xFF


def _with_slots(what: str, page, slots, byte: int | None = None, src=None):
    """A copy of one pool page with the records of slots `slots` filled with
    `byte` in every byte, or taken from page copy `src`."""
    import numpy as np

    q = page.copy()
    if len(slots) == 0:
        return q
    sl = np.asarray(slots, np.int64)
    if what == "index":
        q[:, :, sl] = byte if src is None else src[:, :, sl]
    else:
        rows = q.reshape(PAGE_SLOTS, -1)
        if src is None:
            rows.view(np.uint8)[sl] = byte
        else:
            rows[sl] = src.reshape(PAGE_SLOTS, -1)[sl]
    return q


def _sentinel_slots(what: str, page, slots, byte: int) -> list[int]:
    """The slots of `slots` whose record in page copy `page` is `byte` in
    every byte."""
    import numpy as np

    if len(slots) == 0:
        return []
    sl = np.asarray(slots, np.int64)
    if what == "index":
        hit = (page[:, :, sl] == byte).all(axis=(0, 1))
    else:
        rows = np.ascontiguousarray(page).reshape(PAGE_SLOTS, -1).view(np.uint8)[sl]
        hit = (rows == byte).all(axis=1)
    return [int(x) for x, h in zip(sl, hit) if h]


def _host_bits(t: torch.Tensor):
    """Tensor `t` read to the host as its bits (an unsigned integer array of
    the element's width; the device tensor itself is copied, then viewed on
    the host) and, for a floating dtype, its values as float32 (else None)."""
    import numpy as np

    h = t.detach().cpu()
    if h.dtype.is_floating_point:
        vals = h.float().numpy()
        width = {1: torch.uint8, 2: torch.int16, 4: torch.int32, 8: torch.int64}[
            h.element_size()
        ]
        bits = h.view(width).numpy().view(f"u{h.element_size()}").copy()
        return bits, vals
    if h.dtype == torch.uint32:
        return h.view(torch.int32).numpy().view(np.uint32).copy(), None
    return h.numpy().copy(), None


def _nonzero_map(bits, float_bits: bool, block: int = 128, runs: int = 16) -> dict:
    """The non-zero map of array `bits` (`_host_bits`): elements with any bit
    set, and with a magnitude (a float's bits but its sign); for two or more
    dimensions (rows over the last), the rows holding a magnitude, their runs
    [first, end) and the count in each block of `block` columns."""
    import numpy as np

    b = np.ascontiguousarray(bits)
    nz = b != 0
    if float_bits:
        sign = np.array(1 << (8 * b.dtype.itemsize - 1), dtype=b.dtype)
        mag = (b & ~sign) != 0
    else:
        mag = nz
    out: dict = {
        "dtype": str(b.dtype),
        "shape": list(b.shape),
        "numel": int(b.size),
        "nonzero": int(nz.sum()),
        "nonzero_mag": int(mag.sum()),
    }
    if b.ndim >= 2 and b.size:
        m2 = mag.reshape(-1, b.shape[-1])
        r = m2.any(axis=1)
        edges = np.flatnonzero(np.diff(np.concatenate([[0], r.astype(np.int8), [0]])))
        out["rows"] = int(m2.shape[0])
        out["rows_nonzero"] = int(r.sum())
        out["row_runs"] = [
            [int(edges[k]), int(edges[k + 1])]
            for k in range(0, min(len(edges), 2 * runs), 2)
        ]
        cols = b.shape[-1]
        out["col_blocks"] = [
            int(m2[:, c : c + block].sum())
            for c in range(0, min(cols, 64 * block), block)
        ]
    return out


_SPAN_ALIGN = (4096, 2 << 20)


def _plain(layout) -> list:
    """A layout tuple (minor_to_major, tiles, element bits) as JSON lists."""
    return [list(v) if isinstance(v, (list, tuple)) else v for v in layout]


def operand_spans(roles, xs) -> tuple[list[dict], dict]:
    """Where each operand of a call sits and how it is laid: shape, dtype,
    strides, address, bytes, its storage's address and bytes (a tensor that is
    a view of a larger buffer has an offset or a larger storage), the address
    modulo 4 KiB and 2 MiB, and on a TPU the buffer's device layout against the
    client's default for its shape; and by role the counts off each boundary,
    held as views and laid otherwise than the default."""
    recs, by_role = [], {}
    ttc = None
    if any(x.device.type == "tpu" for x in xs):
        from torch_tpu._internal.compile import tpu_torch_compile

        ttc = tpu_torch_compile
    for (n, role, _det, _shp, _tdt), x in zip(roles, xs):
        st = x.untyped_storage()
        nbytes = x.numel() * x.element_size()
        ptr = int(x.data_ptr())
        r = {
            "name": n,
            "role": role,
            "shape": list(x.shape),
            "dtype": str(x.dtype),
            "stride": list(x.stride()),
            "ptr": ptr,
            "bytes": nbytes,
            "storage_ptr": int(st.data_ptr()),
            "storage_bytes": int(st.nbytes()),
            "view": ptr != int(st.data_ptr()) or int(st.nbytes()) != nbytes,
        }
        if ttc is not None and x.device.type == "tpu":
            # (minor_to_major, tiles, element bits) of the buffer, and the
            # client's default for the shape, which a JAX device_put lays
            got = ttc.get_device_layout_if_materialized(x)
            want = ttc.get_default_layout(x.dtype, list(x.shape))
            r["layout"] = None if got is None else _plain(got)
            r["default_layout"] = _plain(want)
            r["default"] = got is not None and tuple(got) == tuple(want)
        for a in _SPAN_ALIGN:
            r[f"mod_{a}"] = ptr % a
        recs.append(r)
        c = by_role.setdefault(
            role,
            {
                "n": 0,
                "bytes": 0,
                "views": 0,
                "off_4096": 0,
                "off_2097152": 0,
                "not_default_layout": 0,
            },
        )
        c["not_default_layout"] += int(r.get("default") is False)
        c["n"] += 1
        c["bytes"] += nbytes
        c["views"] += int(r["view"])
        c["off_4096"] += int(r["mod_4096"] != 0)
        c["off_2097152"] += int(r["mod_2097152"] != 0)
    return recs, by_role


_METER_OPS: dict = {}


def _meter_op(form: str, copies: int):
    """kernels/experimental/stream_meter.py's kernel as a torch_tpu op."""
    key = (form, copies)
    if key not in _METER_OPS:
        import jax
        from torch_tpu._internal.pallas import pallas

        from vllm_torchtpu.kernels.experimental import stream_meter as SM

        def fn(x):
            return SM.stream_meter(x, form=form, copies=copies)

        # (jax_op reads the argument types off the signature; this module's
        # annotations are strings under the future import)
        fn.__annotations__ = {"x": jax.Array, "return": jax.Array}
        op = pallas.jax_op(f"pallas::stream_meter_{form}_{copies}", fn)
        op.register_fake(
            lambda x: torch.empty((1, 128), dtype=torch.int32, device=x.device)
        )
        _METER_OPS[key] = op
    return _METER_OPS[key]


def _bytes(t: torch.Tensor) -> torch.Tensor:
    return t.reshape(-1).view(torch.uint8)


def _changed_operands(
    now: dict[int, torch.Tensor], pre: dict[int, torch.Tensor]
) -> list[int]:
    """The positions whose host copy in `now` differs from the one in `pre`,
    byte for byte."""
    return [i for i in sorted(pre) if not torch.equal(_bytes(now[i]), _bytes(pre[i]))]


def _same_outputs(a, b) -> list[int]:
    """Per output, the bytes of host copy `a` that differ from `b`'s (0:
    equal, -1: another shape)."""
    return [
        int((_bytes(x) != _bytes(y)).sum()) if x.shape == y.shape else -1
        for x, y in zip(a, b)
    ]


def _oploop_profiler(run_dir: str):
    """A torch profiler with the worker's trace options (TpuWorker.profile)
    that writes its capture under run_dir."""
    import torch.profiler
    from torch_tpu._internal.profiler import TpuProfilerConfig

    from vllm_torchtpu.tracing.options import (
        get_default_advanced_opts,
        get_default_standard_opts,
    )

    std = get_default_standard_opts()
    config = TpuProfilerConfig(
        run_dir=run_dir,
        host_tracer_level=std["host_tracer_level"],
        device_tracer_level=std["device_tracer_level"],
        python_tracer_level=std["python_tracer_level"],
        experimental_options=get_default_advanced_opts(),
    )
    return torch.profiler.profile(
        activities=[
            torch.profiler.ProfilerActivity.CPU,
            torch.profiler.ProfilerActivity.PrivateUse1,
        ],
        on_trace_ready=torch.profiler.tensorboard_trace_handler(
            dir_name=run_dir, use_gzip=True
        ),
        experimental_config=config,
    )


class _FastCall:
    """A bound module's torch_tpu kernel run as one compiled executable bound
    at the first call. The first call traces the kernel call once on
    placeholders in torch_tpu's graph-compile mode, compiles it with the
    operands' device layouts and keeps the executable's pre-bound runner;
    every call, the first included, goes to that runner on the calling
    thread. The eager kernel call instead hands torch_tpu's runtime threads a
    traversal of every operand to key, compile-look-up and execute at each
    call (about 1.6 ms of runtime work over the cut op's 933 operands), and
    the step's next compiled launch waits about 1.1 ms of it on the step's
    thread. One op serves one bucket, so its operands' shapes, dtypes and
    layouts never change; the runner rejects an operand list the executable
    does not take. `resolved` keeps what the callable keyed for the bound
    operands (fingerprint, output shapes and tree, the mesh's devices)."""

    def __init__(self, cal, pallas_impl, bind=None) -> None:
        self.cal = cal
        self.pallas_impl = pallas_impl
        self.bind = bind if bind is not None else _bind_compiled_runner
        self.resolved: tuple | None = None
        self.run: Any = None

    def __call__(self, *xs: torch.Tensor):
        if self.run is None:
            if self.cal.static_argnums or any(x is None for x in xs):
                raise ValueError(
                    "cut op fast call: static or None operands; the call keys them"
                )
            self.run = self.bind(self.cal, xs)
            self.resolved = self._resolve(xs)
        tree = self.resolved[2]
        return tree.unflatten(list(self.run(list(xs))))

    def _resolve(self, xs) -> tuple:
        cal, pi = self.cal, self.pallas_impl
        key = pi._get_kernel_invocation_key(cal.trace_key, xs, {}, cal.static_argnums)
        shapes, tree = cal.output_shapes[key]
        devices = (
            [int(d.id) for d in cal.mesh.devices.flat] if cal.mesh is not None else []
        )
        return cal.kernel_key_to_mlir_fingerprint[key], shapes, tree, devices


def _bind_compiled_runner(cal: Any, xs) -> Any:
    """The pre-bound runner of one executable holding `cal`'s kernel call on
    operands shaped and laid out as `xs`: the call traced on placeholders in
    torch_tpu's graph-compile mode (which also registers the kernel with the
    callable's key), compiled with the operands' materialized device layouts
    and the callable's donation, as torch_tpu's own graph compiler does."""
    import jax
    from torch_tpu._internal import execution_mode
    from torch_tpu._internal.compile import compiler as tt_compiler
    from torch_tpu._internal.export import export as tt_export

    tc = tt_compiler.tpu_torch_compile
    layouts = []
    for x in xs:
        lay = tc.get_device_layout_if_materialized(x)
        layouts.append(list(lay) if lay is not None else [])
    mode = execution_mode.EagerMode._INTERNAL_COMPILE_FX_GRAPH
    with tt_export._fx_to_mlir_lock:
        phs = [tc.placeholder_like(x, tt_compiler.is_pinned_host_tensor(x)) for x in xs]
        with execution_mode.set_eager_mode(mode):
            outs = jax.tree_util.tree_leaves(cal(*phs))
        with execution_mode.set_eager_mode(mode):
            result = tc.traverse_and_compile(
                result_tensors=outs,
                argument_tensors=phs,
                build_mlir_module=False,
                argument_layouts=layouts if any(layouts) else [],
                donated_inputs=list(cal.donate_argnums or []),
                module_name=f"{cal.name}_run",
            )
    return tc.make_compiled_runner(result.executable)


class _SlotFirstCall:
    """The op's callable with its first call, where torch_tpu compiles the
    module, run in one of `slots` host-wide slots (lock files in `folder`,
    shared by the host's processes), after returning freed host memory to the
    system: at the context cap the eight compiles of a host at once, beside
    the builds' memory, pass the pod's limit. The call returns once the
    module is enqueued, so a process holding a slot never waits on the others'
    part of the step; the later calls go straight through."""

    def __init__(self, cal: Any, slots: int, folder: str = "/tmp") -> None:
        self.cal = cal
        self.slots = int(slots)
        self.folder = folder
        self.first = True
        self.info: dict[str, Any] = {}

    def __call__(self, *xs: torch.Tensor):
        if not self.first:
            return self.cal(*xs)
        import fcntl
        import gc

        gc.collect()
        try:
            import ctypes

            ctypes.CDLL("libc.so.6").malloc_trim(0)
        except Exception as e:  # noqa: BLE001 - a libc without malloc_trim keeps its memory
            logger.info("malloc_trim unavailable: %r", e)
        t0 = time.monotonic()
        fds = [
            os.open(
                os.path.join(self.folder, f"mk-compile-slot-{k}.lock"),
                os.O_CREAT | os.O_RDWR,
                0o666,
            )
            for k in range(self.slots)
        ]
        held = None
        try:
            while held is None:
                for fd in fds:
                    try:
                        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                        held = fd
                        break
                    except BlockingIOError:
                        continue
                if held is None:
                    time.sleep(1.0)
            t1 = time.monotonic()
            out = self.cal(*xs)
            self.info = {
                "slot_wait_s": round(t1 - t0, 1),
                "first_call_s": round(time.monotonic() - t1, 1),
            }
            logger.info(
                "Decode megakernel cut op: first call in a compile slot %s", self.info
            )
        finally:
            if held is not None:
                fcntl.flock(held, fcntl.LOCK_UN)
            for fd in fds:
                os.close(fd)
        self.first = False
        return out


def rotary_rows(cos_sin: torch.Tensor, pos: torch.Tensor, pack: int) -> torch.Tensor:
    """The rotary cache's rows at positions `pos`, from the cache as laid
    (`pack` 1) or packed `pack` positions to a row (`_pack_rotary`)."""
    if pack <= 1:
        return cos_sin[pos]
    rot = cos_sin.shape[1] // pack
    g = cos_sin[pos // pack]
    sub = (pos % pack).unsqueeze(1)
    out = g[:, :rot]
    for k in range(1, pack):
        out = torch.where(sub == k, g[:, k * rot : (k + 1) * rot], out)
    return out


def _pack_rotary(
    host: torch.Tensor, dtype: torch.dtype = torch.float32
) -> tuple[torch.Tensor, int]:
    """The rotary cache [positions, rot] as `dtype` rows of 128 elements, 128 /
    rot positions a row (rot 64: two), and that count; the cache as it is
    (count 1) where rot does not divide 128. A [positions, 64] float32 device
    tensor is laid position-minor, which the row gather relays whole every
    step; a 128-element row is laid row-major."""
    n, rot = int(host.shape[0]), int(host.shape[1])
    if rot >= 128 or 128 % rot:
        return host.to(dtype).contiguous(), 1
    k = 128 // rot
    h = host.to(dtype)
    if n % k:
        h = torch.cat([h, h.new_zeros((k - n % k, rot))])
    return h.reshape(-1, 128).contiguous(), k


def lay_rotary(
    host: torch.Tensor,
    dev,
    pack: bool,
    shared: dict | None = None,
    bf16: bool = False,
) -> tuple[torch.Tensor, int, int, int]:
    """Lays the rotary table `fill` reads on the device, once for the buckets
    that share it. The table is the engine's cache `host` packed to 128-element
    rows (`_pack_rotary`) when `pack`, else the op's own float32 copy
    (`_own_rotary`); with `bf16` (and `pack`) the rows are bf16, the dtype of
    the engine's cache, which `fill` reads to the same bf16 trig. Returns the
    device table, its positions a row, the bytes laid and the bytes taken from
    `shared`. With `shared` (the cut op's buckets, CutOp.bind), a table that
    another bucket's bind laid with the same shape, dtype and bytes is that
    bucket's tensor: fill only reads it."""
    import numpy as np

    if pack:
        table, k = _pack_rotary(host, torch.bfloat16 if bf16 else torch.float32)
    else:
        table, k = host.float().contiguous(), 1
    nbytes = int(table.numel() * table.element_size())
    if shared is None:
        return table.to(dev), k, nbytes, 0
    words = table.view(torch.int16) if table.dtype == torch.bfloat16 else table
    digest = hashlib.blake2b(
        words.numpy().reshape(-1).view(np.uint8).data, digest_size=16
    ).hexdigest()
    key = (ROTARY_KEY, tuple(table.shape), str(table.dtype), digest)
    if key in shared:
        return shared[key], k, 0, nbytes
    out = shared[key] = table.to(dev)
    return out, k, nbytes, 0


def _own_rotary(host: torch.Tensor, dev) -> torch.Tensor:
    """The rotary cache as the op's own float32 device tensor, made from the
    host copy: the engine's cache lies in a layout that an eager gather
    outside its compiled graphs fails to compile against (XLA's RET_CHECK on
    bf16 T(8,128)E(16) against T(16,128))."""
    return host.float().contiguous().to(dev)


class _null:
    def __enter__(self):
        return None

    def __exit__(self, *a):
        return False


def _zeros(shp, dt: torch.dtype, dev) -> torch.Tensor:
    """Zeros of `dt` in a device buffer of `dt` itself: made on the host for
    the dtypes without a device fill kernel (uint32, float8) and uploaded, as
    the engine makes its pools (kv_cache_manager.allocate_attention_region).
    A device-side dtype view reaches a custom op as a copy torch_tpu makes at
    every call (its as_strided), so the op's writes through its refs would
    never reach the tensor."""
    if dt in (torch.uint32, torch.float8_e4m3fn):
        return torch.zeros(shp, dtype=dt).to(dev)
    return torch.zeros(shp, dtype=dt, device=dev)


def kernel_layouts(sv) -> dict:
    """{operand: [minor_to_major, tiles]}: the layouts the builder declares
    for the operands the bind lays (`CutServe.kernel_layouts`, one rank's
    buffer), {} for a builder that declares none."""
    of = getattr(sv, "kernel_layouts", None)
    return dict(of()) if of is not None else {}


def _laid(t: torch.Tensor, dev, lay) -> torch.Tensor:
    """Host tensor `t` on device `dev`; with `lay` ([minor_to_major, tiles])
    on a TPU, in that layout and with it pinned on the compiled entry
    (`utils._PINNED_ENTRY_LAYOUTS`, by dtype and shape), so XLA copies the
    operand into no other layout before the kernels read it. LayoutContext
    acts on host-to-device transfers only, so `t` comes from the host."""
    if lay is None or dev.type == "cpu":
        return t.to(dev)
    from torch_tpu._internal.device_utils.annotations import (
        LayoutContext,
        TpuLayout,
    )

    from vllm_torchtpu.runner import utils as RU

    m2m, tiles = [int(v) for v in lay[0]], [[int(v) for v in x] for x in lay[1]]
    key = (t.dtype, tuple(t.shape))
    pin = RU._PINNED_ENTRY_LAYOUTS.get(key)
    if pin is not None and list(pin) != m2m:
        raise ValueError(
            f"entry layout of {key} pinned as {pin}; the kernels read it as {m2m}"
        )
    with LayoutContext(TpuLayout(minor_to_major=m2m, tiles=tiles)):
        out = t.to(dev)
    RU._PINNED_ENTRY_LAYOUTS[key] = m2m
    RU._install_entry_layout_pin()
    return out


# Values an element of a packed sub-byte dtype holds. torch_tpu lays such a
# tensor for the device as its unpacked values (a float4_e2m1fn_x2 tensor's
# last dim doubled as f4, csrc/common/layout_utils.cc), and a device storage
# holds one byte a value, so a whole one is that many times the tensor's packed
# bytes; a host storage holds the packed bytes.
PACKED_VALUES = (
    {torch.float4_e2m1fn_x2: 2} if hasattr(torch, "float4_e2m1fn_x2") else {}
)


def _whole_storage_bytes(t: torch.Tensor) -> tuple[int, ...]:
    """The byte counts of a storage that is `t`'s whole base: its packed bytes,
    and for a packed sub-byte dtype (`PACKED_VALUES`) its device count of one
    byte a value."""
    packed = t.numel() * t.element_size()
    return (packed, packed * PACKED_VALUES.get(t.dtype, 1))


def _not_base(t: torch.Tensor) -> str | None:
    """Why torch_tpu would hand tensor `t` to a custom op as a copy rather
    than as its own buffer (its GetBuffer condition: the storage's whole base,
    contiguous, at offset 0, in the base's own dims and dtype), or None. A
    shape view or a slice is caught; a dtype view (`.view(torch.uint32)` of an
    int32 tensor) keeps no `_base` and the whole storage, so it cannot be told
    apart here: the op's own buffers are made in their own dtype (`_zeros`,
    the weights' host copies). A packed sub-byte tensor's whole storage is
    counted as the device holds it (`_whole_storage_bytes`)."""
    if t._base is not None:
        return f"a view of a {t._base.dtype} {tuple(t._base.shape)} tensor"
    if not t.is_contiguous():
        return "not contiguous"
    if t.storage_offset() != 0:
        return f"at storage offset {t.storage_offset()}"
    if t.untyped_storage().nbytes() not in _whole_storage_bytes(t):
        return "a part of its storage"
    return None


def engine_set(cfg: dict) -> frozenset:
    """The MLA weights config `cfg` takes in place as the engine holds them
    (its "mla_engine", decode_mla.ENGINE); empty for a builder without them."""
    DM = importlib.import_module("bottomup.compose.decode_mla")
    if not hasattr(DM, "ENGINE"):
        if cfg.get("mla_engine"):
            raise ValueError(
                "the config takes MLA weights in place (mla_engine), the "
                "builder on the path has no such form"
            )
        return frozenset()
    return DM.option_set(cfg.get("mla_engine"), DM.ENGINE, "mla_engine")


def engine_inputs(sv) -> dict:
    """The step's layered inputs that are engine tensors (Serve.engine_inputs),
    empty for a builder without them."""
    f = getattr(sv, "engine_inputs", None)
    return f() if f is not None else {}


def check_bases(names: list[str], xs: list) -> None:
    """Refuses operands the op would get as copies (`_not_base`), naming them."""
    bad = [
        f"{n}: {why}"
        for n, x in zip(names, xs)
        if x is not None and (why := _not_base(x)) is not None
    ]
    if bad:
        raise RuntimeError(
            f"cut op: {len(bad)} operands are not their own buffers, so the op "
            f"would take copies of them: {bad[:8]}"
        )


def _fits(t: torch.Tensor | None, shp, dt: torch.dtype) -> bool:
    """Whether engine tensor `t` is the kernel's input of shape `shp` and
    dtype `dt` in place (the same dtype and count of values)."""
    return t is not None and t.dtype == dt and _values(t) == _numel(shp)


def _values(t: torch.Tensor) -> int:
    """The program's values tensor `t` holds: its elements, times the values a
    packed element holds (`PACKED`)."""
    return t.numel() * PACKED.get(t.dtype, 1)


def _jax_shape(t: torch.Tensor) -> tuple:
    """Tensor `t`'s shape as JAX takes it: a packed dtype's last axis times the
    values an element holds (`PACKED`)."""
    shp = tuple(int(v) for v in t.shape)
    k = PACKED.get(t.dtype, 1)
    return shp[:-1] + (shp[-1] * k,) if k > 1 and shp else shp


def _jax_dtype(dt: torch.dtype):
    """The numpy (ml_dtypes) dtype JAX takes torch dtype `dt` as: a packed
    float4_e2m1fn_x2 element's values as float4_e2m1fn."""
    if PACKED.get(dt, 1) > 1:
        return importlib.import_module("ml_dtypes").float4_e2m1fn
    return _np(torch.empty(0, dtype=dt)).dtype


def _numel(shp) -> int:
    n = 1
    for s in shp:
        n *= int(s)
    return n


def gather_dcp(
    named: dict[str, torch.Tensor], rank: int, cpu_group, members: int, layers: int = 78
) -> tuple[list[int], dict[str, dict[int, Any]]]:
    """The TP ranks of the rank's DCP group, and every member's W_UK_T and
    W_UV a layer (host arrays by TP rank), over the group's CPU group."""
    tp_of: list[Any] = [None] * members
    torch.distributed.all_gather_object(tp_of, rank, group=cpu_group)
    group: dict[str, dict[int, Any]] = {}
    for li in range(layers):
        for k in ("W_UK_T", "W_UV"):
            name = f"model.layers.{li}.self_attn.mla_attn.mla_attn.{k}"
            host = named[name].detach().to("cpu").contiguous()
            # (as bytes: gloo, the CPU group's backend, refuses bf16 and int16)
            wire = host.view(torch.uint8)
            got = [torch.empty_like(wire) for _ in range(members)]
            torch.distributed.all_gather(got, wire, group=cpu_group)
            for m_ in range(members):
                group.setdefault(name, {})[int(tp_of[m_])] = _np(
                    got[m_].view(host.dtype)
                )
    return [int(x) for x in tp_of], group


def copy_ranges(
    src: str, dst: str, gcs: Any, threads: int = OPROJ_THREADS, chunk: int = OPROJ_CHUNK
) -> int:
    """Copies file or gs:// object `src` to `dst` through `dst`.part, renamed
    into place once whole, and returns the bytes: a gs:// object by ranges of
    `chunk` bytes, `threads` at once (`gcs`: bottomup.weights.gcs); a file on
    one thread in ranges of at most LOCAL_CHUNK bytes."""
    from concurrent.futures import ThreadPoolExecutor

    fd_src = -1
    if src.startswith("gs://"):
        size = int(gcs_retry(lambda: next(s for u, s in gcs.listing(src) if u == src)))

        def read(a: int, b: int) -> bytes:
            return gcs_retry(lambda: gcs.read(src, a, b))

    else:
        size = os.path.getsize(src)
        fd_src = os.open(src, os.O_RDONLY)
        threads, chunk = 1, min(chunk, LOCAL_CHUNK)

        def read(a: int, b: int) -> bytes:
            out = bytearray()
            while len(out) < b - a:
                got = os.pread(fd_src, b - a - len(out), a + len(out))
                if not got:
                    raise OSError(f"{src}: short read at {a + len(out)} of {size}")
                out += got
            return bytes(out)

    part = dst + ".part"
    fd = os.open(part, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
    try:
        os.ftruncate(fd, size)

        def one(a: int) -> int:
            b = min(size, a + chunk)
            data = read(a, b)
            if len(data) != b - a:
                raise OSError(f"{src}: {len(data)} B at {a}, {b - a} asked")
            os.pwrite(fd, data, a)
            return b - a

        with ThreadPoolExecutor(threads) as ex:
            n = sum(ex.map(one, range(0, size, chunk)))
    finally:
        os.close(fd)
        if fd_src >= 0:
            os.close(fd_src)
    os.replace(part, dst)
    return n


def _np_dtype(dt: torch.dtype):
    """The numpy dtype `_np` gives a tensor of torch dtype `dt`."""
    import numpy as np

    ml_dtypes = importlib.import_module("ml_dtypes")
    return {
        torch.bfloat16: np.dtype(ml_dtypes.bfloat16),
        torch.float8_e4m3fn: np.dtype(ml_dtypes.float8_e4m3fn),
        torch.uint32: np.dtype(np.uint32),
    }.get(dt) or torch.empty((), dtype=dt).numpy().dtype


def _np(t: torch.Tensor):
    """A host numpy array of `t` (e4m3 and bf16 as ml_dtypes')."""
    import numpy as np

    ml_dtypes = importlib.import_module("ml_dtypes")
    t = t.detach().to("cpu").contiguous()
    if t.dtype == torch.bfloat16:
        return t.view(torch.int16).numpy().view(ml_dtypes.bfloat16)
    if t.dtype == torch.float8_e4m3fn:
        return t.view(torch.uint8).numpy().view(ml_dtypes.float8_e4m3fn)
    if t.dtype == torch.uint32:
        return t.view(torch.int32).numpy().view(np.uint32)
    return t.numpy()


def _torch(a) -> torch.Tensor:
    """A host torch tensor of numpy array `a` (ml_dtypes' e4m3 and bf16)."""
    import numpy as np

    a = np.ascontiguousarray(a)
    name = a.dtype.name
    if name == "bfloat16":
        return torch.from_numpy(a.view(np.int16).copy()).view(torch.bfloat16)
    if name == "float8_e4m3fn":
        return torch.from_numpy(a.view(np.uint8).copy()).view(torch.float8_e4m3fn)
    if name == "uint32":
        return torch.from_numpy(a.view(np.int32).copy()).view(torch.uint32)
    return torch.from_numpy(a.copy())
