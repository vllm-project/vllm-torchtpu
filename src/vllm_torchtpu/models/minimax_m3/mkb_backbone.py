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
"""TPU_MINIMAX_M3_MK_BACKBONE: the decode megakernel (MKB) call site in the served model.

On a decode step of T <= MAX_TOKENS rows (T % 8 == 0), the MoE decoder layers from the first Kernel A layer to the
last layer run as one MKB call each (kernels/experimental/mkb/layer.layers_call, nl = 1), in place of the served
attention + Kernel A / EP MoE chain:
  - the WS2 step prologue (mkb/prologue.py) runs ONCE per step in its own op and feeds every layer;
  - Kernel A layers (TP-dense copy, mega_moe armed) take layers_call(moe=None); EP layers layers_call(moe=EpMoe);
  - every layer's call also runs the next layer's input norm + qkv projection (qkvn); the last layer runs it on a
    stand-in (its own next-layer operands) and the model's final norm reads the residual stream;
  - the KV / index / scale caches are written in place (write-through, plain inputs, never outputs).
TPU_MINIMAX_M3_MK_BACKBONE_MODE: "full" (attention + MoE, above) or "attn" (Tier A: the call ends after o_proj and
the served MoE path consumes the o_proj partial).
TPU_MINIMAX_M3_MK_BACKBONE_ATTN_KIND (mode attn): "c16" (mkb.layer.layers_call(moe=ATTN), its kernel options from
TRACE_ENV) or "c32split" (the bitwise c32 split layer mkb.c32_layer.c32_split_layer after the c32 step prologue
mkb.c32_prologue, both under the served c32 environment; own prologue / layer op lists C32_*) or "c32ns" (the
bitwise c32 NON-split layer mkb.c32_ns.c32_ns_layer after mkb.c32_ns.ns_prologue, served c32 env with the index
split off; op lists NS_*).
TPU_MINIMAX_M3_MK_BACKBONE_SKIP_TOKENS: decode step sizes of MIN..MAX_TOKENS that stay served (static shape guard).

Compile-range invariant: every trace of the compiled model (the T <= MAX_TOKENS MKB buckets and the served larger
buckets) must take the same graph inputs in the same order. With the flag on, an ANCHOR op at the start of every
forward consumes every module tensor of the MKB layers (and the layout stacks, caches and step buffers they read)
in one canonical order, so each is first used there in every trace, whatever path reads it later.
"""

from __future__ import annotations

import contextlib
import dataclasses
import functools
import os
import re
import time
from collections.abc import Mapping
from typing import Any

import jax
import jax.numpy as jnp
import torch
from jax.sharding import PartitionSpec as P

from vllm_torchtpu import envs
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

F32, BF16, I32 = jnp.float32, jnp.bfloat16, jnp.int32
MAX_TOKENS = int(envs.TPU_MINIMAX_M3_MK_BACKBONE_MAX_TOKENS)
# Smaller decode steps stay served (c32: the MKB attention wins at T48 / T64 only).
MIN_TOKENS = int(envs.TPU_MINIMAX_M3_MK_BACKBONE_MIN_TOKENS)


def skip_tokens(spec: str | None = None) -> frozenset:
    """TPU_MINIMAX_M3_MK_BACKBONE_SKIP_TOKENS ("48" / "48,96"): decode step sizes that stay served."""
    spec = envs.TPU_MINIMAX_M3_MK_BACKBONE_SKIP_TOKENS if spec is None else spec
    try:
        return frozenset(int(x) for x in spec.replace(";", ",").split(",") if x.strip())
    except ValueError as e:
        raise ValueError(f"TPU_MINIMAX_M3_MK_BACKBONE_SKIP_TOKENS={spec!r}: comma-separated token counts") from e


SKIP_TOKENS = skip_tokens()


# The runner's token buckets (arm_route_large records them after arm): the SKIP_TOKENS intervals' bounds.
PADDINGS: dict = {"p": ()}


def skip_windows(skip=None, paddings=None) -> tuple:
    """Each skipped step size s as an open interval (lo, hi) holding no other compile bucket: lo / hi are the
    buckets next to s (none known: s -/+ 8, the decode tile). applies() tests lo < T < hi, never s <= T <= s: on
    the trace at hint T = s the two bounds pin the dynamic token dim to s, a specialization Dynamo refuses
    ("Constraints violated (L['input_ids'].size()[0])"); the open interval's range [lo + 1, hi - 1] does not
    collapse and holds the same buckets (s alone), so the trace still serves only that bucket. Plain loops over
    python ints only: Dynamo runs this inside the trace (no max(..., default=))."""
    skip = SKIP_TOKENS if skip is None else skip
    pads = PADDINGS["p"] if paddings is None else paddings
    return _windows(skip, pads)


def mkb_range_window(lo_tokens=None, hi_tokens=None, paddings=None) -> tuple:
    """MIN_TOKENS..MAX_TOKENS as the open interval (lo, hi) halfway to the buckets next to it (none known: -/+ 8):
    the same compile buckets, non-bucket bounds that cannot pin the dynamic token dim (skip_windows). Plain loops."""
    mn = max(MIN_TOKENS, 1) if lo_tokens is None else lo_tokens
    mx = MAX_TOKENS if hi_tokens is None else hi_tokens
    pads = PADDINGS["p"] if paddings is None else paddings
    lo, hi = mn - 8, mx + 8
    found_lo = found_hi = False
    for p in pads:
        if p < mn and (not found_lo or p > lo):
            lo, found_lo = p, True
        if p > mx and (not found_hi or p < hi):
            hi, found_hi = p, True
    if not found_lo and lo < 0:
        lo = 0
    # halfway to the neighbour buckets (as ws_windows): a bound that is itself a bucket pins T there when another
    # site adds the opposite bound at that bucket (T128: hi = 128 -> T >= 128, msa_dcp_fused.eligible T < 129)
    return (lo + mn) // 2, -(-(mx + hi) // 2)


def _windows(sizes, pads) -> tuple:
    """skip_windows' open intervals (lo, hi) around each of `sizes` between its neighbour buckets in `pads`."""
    out = []
    for s in sorted(sizes):
        lo, hi = s - 8, s + 8
        found_lo = found_hi = False
        for p in pads:
            if p < s and (not found_lo or p > lo):
                lo, found_lo = p, True
            if p > s and (not found_hi or p < hi):
                hi, found_hi = p, True
        out.append((lo, hi))
    return tuple(out)


# ------------------------------------------------------------------------------------------------ the plan table
# TPU_MINIMAX_M3_MK_BACKBONE_PLANS: extra plans next to the main one (MODE / MIN..MAX_TOKENS / SKIP_TOKENS), each
# serving its own decode T window, e.g. c16 "full@8-8": the MODE=full plan (Kernel A + EP layers) at T8 next to a
# MODE=ws main plan (whose c32split prologue cannot serve T < 16). A step runs at most one plan (select): the main
# plan when its window takes T (as before), else the first extra plan whose window takes T. The extra plans are
# armed after the main one, each under plan_scope (its MODE / ATTN_KIND / MIN / MAX / SKIP as the env and module
# globals while its ops are built and traced).
PLANS_ATTR = "_mkb_plans"
EXTRA_MODES = ("full",)  # the modes an extra plan may take (MODE=full: no step prologue shared with the main plan)


@dataclasses.dataclass(frozen=True)
class PlanSpec:
    """One extra plan: its mode and the decode T range [lo, hi] it serves."""

    mode: str
    lo: int
    hi: int

    @property
    def tag(self) -> str:
        """Op-name prefix of the plan's jax_ops (the main plan's names stay unprefixed)."""
        return f"{self.mode}{self.lo}_{self.hi}_"


def plan_specs(spec: str | None = None) -> tuple:
    """TPU_MINIMAX_M3_MK_BACKBONE_PLANS ("full@8-8", "full@8", "full@1-8,full@24-24") -> PlanSpecs sorted by lo.
    Raises ValueError on a malformed item, an unknown mode or an empty range (overlaps: plan_spec_refusals)."""
    spec = envs.TPU_MINIMAX_M3_MK_BACKBONE_PLANS if spec is None else spec
    out = []
    for item in str(spec or "").replace("+", ",").split(","):
        item = item.strip()
        if not item:
            continue
        m = re.fullmatch(r"([a-z0-9]+)@(\d+)(?:-(\d+))?", item)
        if m is None:
            raise ValueError(f"TPU_MINIMAX_M3_MK_BACKBONE_PLANS: bad item {item!r} (<mode>@<lo>-<hi> or <mode>@<T>)")
        mode_, lo = m.group(1), int(m.group(2))
        hi = int(m.group(3)) if m.group(3) is not None else lo
        if mode_ not in EXTRA_MODES:
            raise ValueError(f"TPU_MINIMAX_M3_MK_BACKBONE_PLANS: {item!r}: mode {mode_!r}, one of {EXTRA_MODES}")
        if not 1 <= lo <= hi:
            raise ValueError(f"TPU_MINIMAX_M3_MK_BACKBONE_PLANS: {item!r}: need 1 <= lo <= hi")
        out.append(PlanSpec(mode_, lo, hi))
    return tuple(sorted(out, key=lambda p: (p.lo, p.hi)))


def plan_spec_refusals(specs, *, main_mode: str, min_tokens: int, max_tokens: int, skip) -> list[str]:
    """The extra plans' T ranges against each other and the main plan's MKB set (MIN..MAX_TOKENS minus SKIP_TOKENS,
    none under MODE=layout), on the integers (the compile buckets are not known here: conservative). One line per
    problem; empty = OK."""
    out = []
    specs = sorted(specs, key=lambda p: (p.lo, p.hi))
    for a, b in zip(specs, specs[1:]):
        if b.lo <= a.hi:
            out.append(f"TPU_MINIMAX_M3_MK_BACKBONE_PLANS: {a.mode}@{a.lo}-{a.hi} and {b.mode}@{b.lo}-{b.hi} overlap")
    if main_mode != "layout":
        for p in specs:
            both = [t for t in range(max(p.lo, min_tokens, 1), min(p.hi, max_tokens) + 1) if t not in skip]
            if both:
                out.append(f"TPU_MINIMAX_M3_MK_BACKBONE_PLANS: {p.mode}@{p.lo}-{p.hi} overlaps the main plan's window "
                           f"(MIN..MAX_TOKENS {min_tokens}..{max_tokens}, SKIP_TOKENS {sorted(skip) or '-'}) at T "
                           f"{both[0]}..{both[-1]}")
    return out


def plan_window(lo_tokens: int, hi_tokens: int, paddings=None) -> tuple:
    """An extra plan's T range [lo_tokens, hi_tokens] as an open interval (lo, hi) whose bounds sit halfway between
    the range's outer compile buckets and their neighbours (none known: -/+ 8), as ws_windows' do: the bounds are not
    buckets, so neither this test nor its negation can meet a bucket-valued bound of the main plan's tests (its
    MIN..MAX / SKIP windows) at the trace's hint and pin the dynamic token dim. Plain loops (runs inside the trace)."""
    pads = PADDINGS["p"] if paddings is None else paddings
    a, b = lo_tokens, hi_tokens
    found_a = found_b = False
    for p in pads:
        if p >= lo_tokens and (not found_a or p < a):
            a, found_a = p, True
        if p <= hi_tokens and (not found_b or p > b):
            b, found_b = p, True
    prev, nxt = a - 8, b + 8
    found_p = found_n = False
    for p in pads:
        if p < a and (not found_p or p > prev):
            prev, found_p = p, True
        if p > b and (not found_n or p < nxt):
            nxt, found_n = p, True
    if not found_p and prev < 0:
        prev = 0
    return (prev + a) // 2, -(-(b + nxt) // 2)


def plan_buckets(lo_tokens: int, hi_tokens: int, paddings) -> tuple:
    """The compile buckets an extra plan's window takes (host side)."""
    lo, hi = plan_window(lo_tokens, hi_tokens, paddings)
    return tuple(sorted(int(p) for p in paddings if lo < int(p) < hi))


_SCOPE: dict = {"spec": None}  # plan_scope: the extra plan being armed (its ops are wrapped in its token globals)


@contextlib.contextmanager
def _token_globals(min_tokens: int, max_tokens: int, skip: frozenset):
    """MIN_TOKENS / MAX_TOKENS / SKIP_TOKENS swapped for an extra plan (arm, its ops' trace: pad_tokens())."""
    global MIN_TOKENS, MAX_TOKENS, SKIP_TOKENS
    saved = MIN_TOKENS, MAX_TOKENS, SKIP_TOKENS
    MIN_TOKENS, MAX_TOKENS, SKIP_TOKENS = min_tokens, max_tokens, skip
    try:
        yield
    finally:
        MIN_TOKENS, MAX_TOKENS, SKIP_TOKENS = saved


@contextlib.contextmanager
def plan_scope(spec: PlanSpec):
    """While an extra plan is armed: its mode / ATTN_KIND (c16) / MIN / MAX / SKIP as the env (mode(), attn_kind(),
    envs.*) and the module globals (MIN_TOKENS, MAX_TOKENS, SKIP_TOKENS, pad_tokens()); every jax_op built inside
    is renamed with spec.tag and traced (body and fake) under the same token globals (_jax_op)."""
    over = {"TPU_MINIMAX_M3_MK_BACKBONE_MODE": spec.mode, "TPU_MINIMAX_M3_MK_BACKBONE_ATTN_KIND": "c16",
            "TPU_MINIMAX_M3_MK_BACKBONE_MIN_TOKENS": str(spec.lo),
            "TPU_MINIMAX_M3_MK_BACKBONE_MAX_TOKENS": str(spec.hi), "TPU_MINIMAX_M3_MK_BACKBONE_SKIP_TOKENS": None}
    saved = _SCOPE["spec"]
    _SCOPE["spec"] = spec
    try:
        with env_scope(over), _token_globals(spec.lo, spec.hi, frozenset()):
            yield
    finally:
        _SCOPE["spec"] = saved


def _token_scoped(fn, spec: PlanSpec):
    @functools.wraps(fn)
    def wrapped(*args, **kwargs):
        with _token_globals(spec.lo, spec.hi, frozenset()):
            return fn(*args, **kwargs)

    return wrapped


MODES = ("full", "attn", "layout", "ws")  # ws: c32 whole-step program (mkb/ws_period), layers WS_FIRST..59 in one call
# dcp4: MODE=full c48 / c56 (mkb_c48); MODE=ws c48 / c56 whole-step program calls (mkb_wsd, mkb/ws_dcp4)
ATTN_KINDS = ("c16", "c32split", "c32ns", "dcp4")
C32_KINDS = ("c32split", "c32ns")
PLAN_ATTR = "_mkb_plan"
SMEM_NAMES = ("num_runs", "run_page", "run_lo", "run_hi", "run_tok0", "work", "tile_info", "seq_pages", "nwork",
              "col", "sp")
# Prologue op outputs, in order: the SMEM plan, then the step-shared arrays, then the static-geometry dummies.
PLAN_OUT = SMEM_NAMES + ("cos_sin", "table", "words", "pos", "mask", "pages", "slots", "q_pad", "max_tiles",
                          "idx_pps")
META_IN = ("seq_lens", "block_tables", "query_start_loc", "request_distribution", "positions", "dcp_rank",
           "cos_sin_cache", "is_padding", "kv0", "idx0")
# mkb operand name -> mkb_layout stack name (XLA_STACKS groups, and the EP stacks / MKB-only copies)
_XLA_STACK = dict(o_w="oproj_w", o_s="oproj_s", w1="sh_gu_w", s1="sh_gu_s", w2="sh_dn_w", s2="sh_dn_s")
_EP_STACK = dict(ep_gate="ep_gate", ep_bias="ep_bias", ep_w13="ep_w13", ep_s13="ep_w13s", ep_w2="ep_w2",
                 ep_s2="ep_w2s", ep_rx_moves="ep_rx_moves")
# mkb operand names read from the TPU_MINIMAX_M3_NORM_STACK stacks (norm_hoist._STACKS; f32, Gemma +1 folded), with
# the row multiplier per MKB row (the 6144 norms: two rows per decoder layer, input then post-attention)
_NORM_STACK_MUL = dict(qk_tab=1, norm_w=2, nw2=2)


def _kv_rows(attn: Any, layer_id: int, l0: int) -> tuple:
    """Step D (TPU_MINIMAX_M3_MK_BACKBONE_KV_STACK): the layer's KV caches are rows of the layer-major stacks
    (kv / index [L, ...] row = decoder layer, scale [L / share, ...] row = layer // share); stack offsets mapping the
    call's l0 to them. () with the flag off (per-layer cache operands)."""
    if not envs.TPU_MINIMAX_M3_MK_BACKBONE_KV_STACK:
        return ()
    kv, idx, sc = attn.kv_cache.kv_cache, attn.index_cache.kv_cache, attn.scale_cache.kv_cache
    if kv.numel() == 0 and idx.numel() == 0:
        # arm runs in load_model, before the KV cache manager binds the stacks (the caches are still the empty
        # placeholders): the rows come from the layer ids and the scale share from the env; the stacks' rows are
        # checked by the cache manager's allocation (allocate_layer_kv_stacks)
        share = int(attn._scale_page_share(layer_id))
        return (("kv", layer_id - l0), ("idx", layer_id - l0), ("sc", (1, layer_id - l0, share)))
    if kv.dim() != 5 or idx.dim() != 5 or sc.dim() != 4:
        raise RuntimeError("TPU_MINIMAX_M3_MK_BACKBONE_KV_STACK: the KV caches are not layer-major stacks "
                           f"(kv {list(kv.shape)}, index {list(idx.shape)}, scale {list(sc.shape)})")
    if idx.shape[0] != kv.shape[0] or kv.shape[0] % sc.shape[0]:
        raise RuntimeError(f"TPU_MINIMAX_M3_MK_BACKBONE_KV_STACK: stack rows kv {kv.shape[0]} index {idx.shape[0]} "
                           f"scale {sc.shape[0]}")
    share = kv.shape[0] // sc.shape[0]
    if layer_id >= kv.shape[0]:
        raise RuntimeError(f"TPU_MINIMAX_M3_MK_BACKBONE_KV_STACK: layer {layer_id} past the {kv.shape[0]}-row stack")
    return (("kv", layer_id - l0), ("idx", layer_id - l0), ("sc", (1, layer_id - l0, share)))


def _norm_rows(site_layer: Any, nxt: Any, l0: int, mode: str):
    """(((mkb name, (mul, add)), ...), {mkb name: norm_hoist stack key}) of one site's rows into the norm stacks,
    or ((), {}) when TPU_MINIMAX_M3_NORM_STACK is off / a buffer is not stacked."""
    from vllm_torchtpu.models.minimax_m3 import norm_hoist

    if not getattr(envs, "TPU_MINIMAX_M3_NORM_STACK", False):
        return (), {}
    src = dict(qk_tab=(site_layer.self_attn, norm_hoist.QK_TABLE),
               norm_w=(site_layer.post_attention_layernorm, norm_hoist._WEIGHT),
               nw2=(nxt.input_layernorm, norm_hoist._WEIGHT))
    names = ("qk_tab",) if mode == "attn" else ("qk_tab", "norm_w", "nw2")
    offs, keys = [], {}
    for nm in names:
        mod, buf = src[nm]
        kr = mod.__dict__.get(norm_hoist._ROW, {}).get(buf)
        if kr is None:
            return (), {}
        mul = _NORM_STACK_MUL[nm]
        keys[nm] = kr[0]
        offs.append((nm, (mul, int(kr[1]) - mul * l0)))
    return tuple(offs), keys


WS_FIRST = 4  # MODE=ws: the program's first layer (aligned to the 4-layer scale-row cycle; L0..3 served)


def ws_buckets() -> tuple:
    """MODE=ws: the decode T the whole-step program serves (TPU_MINIMAX_M3_MK_WS_BUCKETS)."""
    return tuple(sorted(int(x) for x in str(envs.TPU_MINIMAX_M3_MK_WS_BUCKETS).replace("+", ",").split(",") if x.strip()))  # "+" or ","


def ws_windows(buckets=None, paddings=None) -> tuple:
    """MODE=ws: each whole-step bucket b as an open interval (lo, hi) whose bounds sit halfway to its neighbour
    compile buckets (none known: b -/+ 8). Bound comparisons keep the symbolic T dynamic, as skip_windows' do. The
    bounds are not buckets: skip_windows' bounds are, so a bucket between a WS bucket and a SKIP bucket (e.g. 40
    between 32 and 48) would otherwise get the guards T >= 40 and T <= 40 and pin the token dim. A trace at hint
    T = b serves bucket b alone, so every WS bucket is a shape variant of its own."""
    pads = PADDINGS["p"] if paddings is None else paddings
    out = []
    for (lo, hi), b in zip(_windows(ws_buckets() if buckets is None else buckets, pads),
                           sorted(ws_buckets() if buckets is None else buckets)):
        out.append(((lo + b) // 2, -(-(b + hi) // 2)))
    return tuple(out)


def ws_pad_map(spec: str | None = None) -> dict:
    """TPU_MINIMAX_M3_MK_WS_PAD ("24:32"): WS bucket -> the larger WS bucket whose whole-step program it runs on
    zero-padded rows (model.forward pads the backbone, ws_pad_target). {} = every WS bucket has its own program."""
    spec = envs.TPU_MINIMAX_M3_MK_WS_PAD if spec is None else spec
    out = {}
    for item in str(spec or "").replace("+", ",").replace(";", ",").split(","):
        item = item.strip()
        if not item:
            continue
        a, sep, b = item.partition(":")
        try:
            if not sep:
                raise ValueError(item)
            out[int(a)] = int(b)
        except ValueError as e:
            raise ValueError(f"TPU_MINIMAX_M3_MK_WS_PAD={spec!r}: src:dst pairs of WS buckets (e.g. 24:32)") from e
    return out


def ws_pad_refusals(pad: dict, buckets) -> list[str]:
    """TPU_MINIMAX_M3_MK_WS_PAD against the WS buckets: src and dst are WS buckets, dst > src, dst has a program
    of its own (no chains). One line per problem; empty = OK."""
    out, bs = [], {int(b) for b in buckets}
    for s, d in sorted(pad.items()):
        if s not in bs or d not in bs:
            out.append(f"TPU_MINIMAX_M3_MK_WS_PAD {s}:{d}: both must be TPU_MINIMAX_M3_MK_WS_BUCKETS ({sorted(bs)})")
        if d <= s:
            out.append(f"TPU_MINIMAX_M3_MK_WS_PAD {s}:{d}: dst must be larger than src")
        if d in pad:
            out.append(f"TPU_MINIMAX_M3_MK_WS_PAD {s}:{d}: dst {d} is itself padded (no chains)")
    return out


def ws_program_buckets() -> tuple:
    """The WS buckets with a whole-step program of their own (ws_buckets minus TPU_MINIMAX_M3_MK_WS_PAD's srcs)."""
    pad = ws_pad_map()
    return tuple(b for b in ws_buckets() if b not in pad)


def ws_pad_target(plan: Any, num_tokens: int) -> int | None:
    """Trace time (model.forward, after select): the static row count a MODE=ws step pads its backbone to (its T is
    in the window of a TPU_MINIMAX_M3_MK_WS_PAD src bucket), else None. Bound comparisons on T only (ws_windows):
    the windows are the ones ws_step already tests, so the trace gets no new guard."""
    if getattr(plan, "mode", None) != "ws":
        return None
    pad = ws_pad_map()
    if not pad:
        return None
    for (lo, hi), b in zip(ws_windows(), ws_buckets()):
        if b in pad and lo < num_tokens < hi:
            return pad[b]
    return None


def ws_pad_rows(plan: Any, rows: int, *xs: torch.Tensor) -> tuple:
    """Each of `xs` ([T, ...], T symbolic) zero-padded to `rows` rows by the plan's pad op (a jax_op: its fake gives
    the static shape, so the trace never allocates from the symbolic T)."""
    op = plan.ws_pad_ops[rows]
    return tuple(op(x) for x in xs)


def ws_unpad_rows(plan: Any, y: torch.Tensor, like: torch.Tensor) -> torch.Tensor:
    """y's first like.shape[0] rows (the inverse of ws_pad_rows; a jax_op, as the pad)."""
    return plan.ws_pad_ops["unpad"](y, like)


def ws_step(plan: Any, num_tokens: int) -> bool:
    """Whether a step applies() already admitted runs the MODE=ws whole-step program: its T is in a WS bucket's
    window. Steps of other T in the MKB window keep the plan's c32 attention path (mode attn behaviour)."""
    if getattr(plan, "mode", None) != "ws":
        return False
    return any(lo < num_tokens < hi for lo, hi in ws_windows())


def ws_applies(model: Any, num_tokens: int) -> bool:
    """applies() and ws_step(): the step runs the whole-step program (host side: tally, warmup check)."""
    plan = chosen_plan(model, num_tokens)
    return plan is not None and ws_step(plan, num_tokens)


def chosen_plan(model: Any, num_tokens: int) -> Any:
    """Host side (tally, warmup checks): the plan the step runs, or None. applies() decides (one call site to patch
    in tests); the plan is the main one unless extra plans exist (then select())."""
    if not applies(model, num_tokens):
        return None
    plans = plans_of(model)
    return select(model, num_tokens) if len(plans) > 1 else (plans[0] if plans else None)


def ws_refusals(buckets, paddings, *, min_tokens: int, max_tokens: int, skip, ops=None,
                route_bound: int | None = None, route_on: bool = True) -> list[str]:
    """MODE=ws arm-time checks on the runner's buckets: every WS bucket is a compile bucket inside the MKB window
    (MIN..MAX_TOKENS, not SKIP_TOKENS) and has its program (`ops`: Plan.ws_ops, None skips), and ROUTE_LARGE is
    active (the program has no large-class fallback: those steps must run at the served bucket). One line per
    problem; empty = OK."""
    out = []
    pads = {int(p) for p in paddings}
    if not buckets:
        out.append("TPU_MINIMAX_M3_MK_WS_BUCKETS is empty")
    for b in buckets:
        if b not in pads:
            out.append(f"WS bucket {b} is not a compile bucket (paddings {sorted(pads)}): its window would hold "
                       "another bucket or none")
        if not max(min_tokens, 1) <= b <= max_tokens or b in skip:
            out.append(f"WS bucket {b} is outside the MKB window (MIN..MAX_TOKENS {min_tokens}..{max_tokens}, "
                       f"SKIP_TOKENS {sorted(skip)})")
        prog = ws_pad_map().get(b, b)  # TPU_MINIMAX_M3_MK_WS_PAD: a src bucket runs dst's program
        if ops is not None and prog not in ops:
            out.append(f"WS bucket {b} has no whole-step program in Plan.ws_ops (built: {sorted(ops)})")
    out += ws_pad_refusals(ws_pad_map(), buckets)
    if route_on and route_bound is None:
        out.append("MODE=ws needs TPU_MINIMAX_M3_MK_BACKBONE_ROUTE_LARGE active (large-class steps routed to the "
                   "served bucket above MAX_TOKENS)")
    return out


def arm_ws(model: Any, paddings, route_bound: int | None) -> tuple:
    """Runner, after arm() and arm_route_large(): MODE=ws checks (ws_refusals, raising) and the log line naming
    the buckets / windows the whole-step program serves. Returns the WS buckets (() when not MODE=ws)."""
    holder = plan_holder(model)
    plan = None if holder is None else plan_of(holder)
    if getattr(plan, "mode", None) != "ws":
        return ()
    buckets = ws_buckets()
    bad = ws_refusals(buckets, paddings, min_tokens=MIN_TOKENS, max_tokens=MAX_TOKENS, skip=SKIP_TOKENS,
                      ops=plan.ws_ops, route_bound=route_bound)
    if bad:
        raise RuntimeError("TPU_MINIMAX_M3_MK_BACKBONE_MODE=ws: " + "; ".join(bad))
    _WS_WARM.clear()
    logger.warning("[mkb] MODE=ws: decode steps of T %s (windows %s) run layers %d.. in the whole-step program "
                   "(padded %s); other T in %d..%d (skip %s) keep the c32 attention path", list(buckets),
                   list(ws_windows()), plan.first, ws_pad_map() or "-", MIN_TOKENS, MAX_TOKENS,
                   sorted(SKIP_TOKENS) or "-")
    return buckets


_WS_WARM: set = set()  # MODE=ws: the WS buckets a warmup forward ran as whole-step steps
_PLAN_WARM: set = set()  # TPU_MINIMAX_M3_MK_BACKBONE_PLANS: (extra plan tag, T) a warmup forward ran on that plan


def note_warmup(model: Any, num_tokens: int) -> None:
    """Runner, inside a warmup forward's context: record a WS bucket the step runs as a whole-step step, and the
    extra plan (if any) a step runs on. select() reads shapes only, so the host answer here is the trace's branch."""
    holder = plan_holder(model)
    if holder is None:
        return
    plan = chosen_plan(holder, num_tokens)
    if plan is None:
        return
    if ws_step(plan, num_tokens):
        _WS_WARM.add(int(num_tokens))
    if getattr(plan, "spec", None) is not None:
        _PLAN_WARM.add((plan.spec.tag, int(num_tokens)))


def check_plans_warmed(model: Any) -> list:
    """The extra plans' compile buckets (plan_buckets over the runner's buckets) no warmup forward ran on their plan,
    as "tag:T" (logged: such a bucket compiles at its first serving step, or the warmup ran it as a prefill-shaped
    step; a warning, not a boot failure)."""
    holder = plan_holder(model)
    missing = []
    for p in (plans_of(holder) if holder is not None else ())[1:]:
        for b in plan_buckets(p.spec.lo, p.spec.hi, PADDINGS["p"]):
            if (p.spec.tag, b) not in _PLAN_WARM:
                missing.append(f"{p.spec.tag}{b}")
    if missing:
        logger.warning("[mkb] TPU_MINIMAX_M3_MK_BACKBONE_PLANS: warmup never ran %s on the extra plan (warmed %s)",
                       missing, sorted(_PLAN_WARM))
    elif holder is not None and len(plans_of(holder)) > 1:
        logger.warning("[mkb] TPU_MINIMAX_M3_MK_BACKBONE_PLANS: warmup compiled the extra plans at %s",
                       sorted(_PLAN_WARM))
    return missing


def check_ws_warmed(model: Any) -> None:
    """Runner, after the warmup ladder: every WS bucket was traced and compiled on the whole-step branch (else its
    first serving step would compile). Raises naming the missing buckets. Also logs the extra plans' unwarmed
    buckets (check_plans_warmed)."""
    holder = plan_holder(model)
    plan = None if holder is None else plan_of(holder)
    check_plans_warmed(model)
    if getattr(plan, "mode", None) != "ws":
        return
    if missing := sorted(set(ws_buckets()) - _WS_WARM):
        raise RuntimeError(f"TPU_MINIMAX_M3_MK_BACKBONE_MODE=ws: warmup never ran WS buckets {missing} on the "
                           f"whole-step branch (warmed {sorted(_WS_WARM)}); their first serving step would compile")
    logger.warning("[mkb] MODE=ws: warmup compiled the whole-step program at T %s", sorted(_WS_WARM))


def mode() -> str:
    m = envs.TPU_MINIMAX_M3_MK_BACKBONE_MODE
    if m not in MODES:
        raise ValueError(f"TPU_MINIMAX_M3_MK_BACKBONE_MODE={m!r}, one of {MODES}")
    return m


def attn_kind() -> str:
    k = envs.TPU_MINIMAX_M3_MK_BACKBONE_ATTN_KIND
    if k not in ATTN_KINDS:
        raise ValueError(f"TPU_MINIMAX_M3_MK_BACKBONE_ATTN_KIND={k!r}, one of {ATTN_KINDS}")
    return k


# ------------------------------------------------------------------------------------------------- jax_op helpers
def _annotated(names: tuple[str, ...], body, nout: int, list_names: tuple[str, ...] = ()):
    """A function of `names` (each annotated jax.Array, or list[jax.Array] for `list_names`: one Tensor[] schema
    argument whatever its length; torch_tpu reads operand types from the annotations) calling body(*args)."""
    ret = "jax.Array" if nout == 1 else f"tuple[{', '.join(['jax.Array'] * nout)}]"
    ann = {n: ("list[jax.Array]" if n in list_names else "jax.Array") for n in names}
    src = f"def fn({', '.join(f'{n}: {ann[n]}' for n in names)}) -> {ret}:\n    return body({', '.join(names)})\n"
    ns: dict = {"jax": jax, "body": body}
    # dont_inherit: real annotation objects, not this module's postponed (string) annotations
    exec(compile(src, "<mkb_backbone>", "exec", dont_inherit=True), ns)  # noqa: S102 (a generated signature only)
    return ns["fn"]


def trace_env() -> dict[str, str | None]:
    """TPU_MINIMAX_M3_MK_BACKBONE_TRACE_ENV ("NAME=value;NAME=;..."): environment the MKB ops are traced under
    (an empty value unsets NAME). The served ops of the same step keep the process environment: e.g. c32 serves
    T > MAX_TOKENS with its split-indexer / fused "ip" options while the MKB attention takes the c16 ones."""
    out: dict[str, str | None] = {}
    for item in envs.TPU_MINIMAX_M3_MK_BACKBONE_TRACE_ENV.split(";"):
        item = item.strip()
        if not item:
            continue
        name, sep, value = item.partition("=")
        if not sep or not name.strip():
            raise ValueError(f"TPU_MINIMAX_M3_MK_BACKBONE_TRACE_ENV: bad item {item!r} (NAME=value)")
        out[name.strip()] = value.strip() or None
    return out


@contextlib.contextmanager
def env_scope(over: dict[str, str | None]):
    """os.environ with `over` applied (None unsets), restored on exit; the envs module cache (if enabled) and the
    frozen globals of the scoped names (freeze_envs) are cleared on entry and exit so envs.* reads see the scope."""
    if not over:
        yield
        return
    saved = {k: os.environ.get(k) for k in over}

    def clear():
        cc = getattr(envs.__getattr__, "cache_clear", None)
        if cc is not None:
            cc()
        # TPU_HOST_ENVS_FREEZE (envs.freeze_envs): a read stores the value as a module global; drop those of the
        # scoped names, so the next read re-evaluates from os.environ (and re-stores if frozen)
        g = vars(envs)
        for k in over:
            if k in envs.environment_variables:
                g.pop(k, None)

    try:
        for k, v in over.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        clear()
        yield
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        clear()


def _scoped(fn, over):
    if not over:
        return fn

    @functools.wraps(fn)
    def wrapped(*args, **kwargs):
        with env_scope(over):
            return fn(*args, **kwargs)

    return wrapped


def _jax_op(name: str, mesh, body, names, in_specs, out_specs, fake, list_names: tuple[str, ...] = (),
            over: dict | None = None):
    """over: the trace environment (None: trace_env(); {}: the process environment, c32split)."""
    from torch_tpu._internal import pallas

    over = trace_env() if over is None else over
    body, fake = _scoped(body, over), _scoped(fake, over)
    spec = _SCOPE["spec"]
    if spec is not None:  # an extra plan's op (plan_scope): its own name, traced under its token globals
        name = name.replace("pallas::minimax_m3_mkb_", "pallas::minimax_m3_mkb_" + spec.tag, 1)
        body, fake = _token_scoped(body, spec), _token_scoped(fake, spec)
    sharded = jax.shard_map(body, mesh=mesh, in_specs=tuple(in_specs), out_specs=out_specs, check_vma=False)
    nout = len(out_specs) if isinstance(out_specs, tuple) else 1
    fn = _annotated(tuple(names), sharded, nout, tuple(list_names))
    # pyrefly: ignore[no-matching-overload]
    op = pallas.jax_op(name, fn, mesh=mesh, input_partition_specs=tuple(in_specs), output_partition_specs=out_specs)
    op.register_fake(fake)
    return op


def _spec(axis, t: torch.Tensor):
    return P() if t.dim() == 0 else P(axis)


# ------------------------------------------------------------------------------------------------------ the plan
@dataclasses.dataclass
class LayerSite:
    """One MKB layer: its decoder layer, segment kind, static scale row0 and the rows into the stacks."""

    idx: int  # decoder id
    layer: Any
    kind: str  # "ka" or "ep"
    row0: int
    l0: int  # the segment's own row (KA: TP-dense row; EP: EP-copy row)
    nxt: Any  # the layer whose input norm + qkv this call runs (the last layer: itself, a stand-in)
    offsets: tuple  # ((mkb name, static stack offset), ...) for the XLA stack groups


@dataclasses.dataclass
class Plan:
    first: int
    sites: list
    mesh: Any
    axis: str
    n: int
    mode: str
    stack: tuple  # mkb STACKABLE names read from the XLA stacks
    prologue_op: Any = None
    ops: dict = dataclasses.field(default_factory=dict)
    aux: tuple = ()
    by_layer: dict = dataclasses.field(default_factory=dict)  # attn mode: attention layer_id -> site
    groups: list = dataclasses.field(default_factory=list)  # full mode: (sites, qkvn) per MKB call
    norm_keys: dict = dataclasses.field(default_factory=dict)  # mkb name -> norm_hoist stack key (NORM_STACK)
    attn_kind: str = "c16"  # mode attn: ATTN_KINDS
    tp_rank: Any = None  # c32ns: the armed Pallas all-reduce's rank tensor (i32 [1, 1], rank-ordered mesh)
    # TPU_MINIMAX_M3_MK_BACKBONE_C32_EP (mkb_c32_ep): the buckets whose EP layers run the MKB EP op, and per EP layer
    # (attention layer_id) its op key in ops
    ep_buckets: tuple = ()
    ep_by_attn: dict = dataclasses.field(default_factory=dict)
    ep_windows: tuple = ()  # (lo, hi) open interval per C32_EP bucket (mkb_c32_ep.windows), set at arm
    # C32_EP ":q" forms (mkb_c32_ep.arm_qkvn): the qkvn buckets, their windows, per qkvn layer its op key
    ep_q_buckets: tuple = ()
    ep_q_windows: tuple = ()
    ep_q_by_attn: dict = dataclasses.field(default_factory=dict)
    # C32_EP_ONECALL (mkb_c32_ep.arm_onecall): the one-call buckets, their windows, per EP layer its one-call op key
    ep1_buckets: tuple = ()
    ep1_windows: tuple = ()
    ep1_by_attn: dict = dataclasses.field(default_factory=dict)
    ar_tab: tuple = ()  # MK_MOE_AR full|ag: the served tp_all_reduce_hier layout table ([7, n] i32 rows), () = flat
    rh_tab: tuple = ()  # MK_MOE_AR rh*: the served tp_all_reduce_rh layout table ([13, n] i32 rows)
    ws_ops: dict = dataclasses.field(default_factory=dict)  # MODE=ws: decode T -> the whole-step program jax_op
    ws_cfg: dict = dataclasses.field(default_factory=dict)  # MODE=ws: first / layers / aux rows (mkb_ws.arm_ws)
    ws_pad_ops: dict = dataclasses.field(default_factory=dict)  # TPU_MINIMAX_M3_MK_WS_PAD: dst -> pad op, "unpad"
    last: int = -1  # TPU_MINIMAX_M3_MK_BACKBONE_SEGMENTS=ka: MKB stops after this layer (qkvn=False), the rest served
    # TPU_MINIMAX_M3_MK_BACKBONE_PLANS: an extra plan's spec (its mode and T range; None: the main plan, whose range is
    # the module globals MIN_TOKENS / MAX_TOKENS / SKIP_TOKENS, read at call time) and its EP moe offset (None: read
    # mkb_layout.stats() at call time, the main plan's form)
    spec: Any = None
    moe_offset: int | None = None
    # TPU_MINIMAX_M3_MK_PLANS_STACKS: (mkb name, mkb_layout group) of the stacks this plan reads in place of the
    # _XLA_STACK group (an extra full plan: the ws copies' weight rows, its own f32 scale copies); () = _XLA_STACK
    stack_groups: tuple = ()


def pad_tokens() -> int:
    """The prologue's static padded T: MAX_TOKENS rounded up to whole 16-row tiles (the fp4 write path). MAX_TOKENS
    may sit between buckets (e.g. 72 with SKIP_TOKENS=48, so the T64 trace's range [64, 72] never collapses to one
    value); read at call time (tests patch MAX_TOKENS)."""
    return -(-MAX_TOKENS // 16) * 16


def plan_of(model: Any) -> Plan | None:
    """The main plan (the one arm() builds from MODE / MIN..MAX_TOKENS / SKIP_TOKENS)."""
    return model.__dict__.get(PLAN_ATTR)


def plans_of(model: Any) -> tuple:
    """Every plan on `model`: the main plan first, then the extra plans (TPU_MINIMAX_M3_MK_BACKBONE_PLANS) in spec
    order. () when not armed."""
    plans = model.__dict__.get(PLANS_ATTR)
    if plans is not None:
        return plans
    plan = plan_of(model)
    return () if plan is None else (plan,)


def plan_range(plan: Any) -> tuple:
    """(min_tokens, max_tokens, skip) of a plan: an extra plan's spec, the module globals for the main plan."""
    spec = getattr(plan, "spec", None)
    if spec is None:
        return MIN_TOKENS, MAX_TOKENS, SKIP_TOKENS
    return spec.lo, spec.hi, frozenset()


def applies(model: Any, num_tokens: int) -> bool:
    """Whether this step runs an MKB plan (a shape guard in the trace): select() found one."""
    return select(model, num_tokens) is not None


def select(model: Any, num_tokens: int) -> Plan | None:
    """The plan this step runs (a shape guard in the trace), or None (served): a decode step with the caches bound
    whose T is in the main plan's window (MIN_TOKENS..MAX_TOKENS rows, not in SKIP_TOKENS) or else in an extra
    plan's (plan_window): pick(), then the cache / decode-step checks."""
    from vllm.forward_context import get_forward_context

    from vllm_torchtpu.models.minimax_m3.kernels import msa_indexer

    plan = pick(model, num_tokens)
    if plan is None:
        return None
    attn = plan.sites[0].layer.self_attn
    md = get_forward_context().attn_metadata
    if not isinstance(md, dict) or attn.kv_cache.kv_cache.numel() == 0:
        return None
    num_seqs = md[attn.kv_cache.prefix].seq_lens.shape[0]
    return None if msa_indexer.is_prefill_step(num_tokens, num_seqs, attn.decode_rows) else plan


def pick(model: Any, num_tokens: int) -> Plan | None:
    """select()'s shape part: the plan whose T window takes num_tokens (main plan first, then the extra plans in spec
    order), or None. Only open-interval bound comparisons on T: never dict[T] or lo <= T <= hi (vLLM traces with the
    token dim dynamic; a guard pair meeting at the trace's hint pins it, tests/.../test_mkb_dynamic_guards.py)."""
    plan = plan_of(model)
    # no T % 8 test: a divisibility guard on the symbolic T would specialize the compile range's trace
    if plan is None or plan.mode == "layout":
        return None
    # the MIN..MAX test as an open interval between the neighbour buckets too: with SKIP_TOKENS next to MIN (c16:
    # MIN 16, skip 24) the trace at T = 16 would get T >= 16 from MIN and T <= 16 from the skip window (pinned)
    lo, hi = mkb_range_window()
    # bound comparisons only, as the window's (the same static shape guard; no data-dependent test); open
    # intervals between the neighbour buckets: an equality would specialize the dynamic token dim (skip_windows)
    if not lo < num_tokens < hi or any(lo < num_tokens < hi for lo, hi in skip_windows()):
        plan = None
        for p in model.__dict__.get(PLANS_ATTR, ())[1:]:
            a, b = plan_window(p.spec.lo, p.spec.hi)
            if a < num_tokens < b:
                plan = p
                break
    return plan


_TALLY: dict = {"mkb": {}, "served": {}, "large": {}, "bumped": {}, "ws": {}, "n": 0}
TALLY_EVERY = 500
# c32_layer.LARGE_CLASS_ROWS == c32_ns.LARGE_CLASS_ROWS (pinned by a test): the most folded index rows of one request
# the c32 MKB layer serves; a request past it is in the indexer's large class (the in-op lax.cond fallback).
LARGE_CLASS_ROWS = 128
_ROUTE: dict = {"on": False}
_HOLDER: dict = {}  # id(runner model) -> the module holding the plan (MiniMaxM3Model, arm()'s `inner`)


def plan_holder(model: Any) -> Any:
    """The module carrying the MKB plan: `model` itself, or (the runner's top-level model) the submodule arm() put
    it on (looked up once per model)."""
    if PLAN_ATTR in model.__dict__:
        return model
    key = id(model)
    if key not in _HOLDER:
        mods = getattr(model, "modules", None)
        _HOLDER[key] = next((m for m in mods() if PLAN_ATTR in m.__dict__), None) if callable(mods) else None
    return _HOLDER[key]


def large_q_bound(plan: Any) -> int | None:
    """The most scheduled tokens (q_len) of one request the armed c32 MKB attention serves without its large-class
    fallback: LARGE_CLASS_ROWS // fold (c32split folds its lanes = n // dcp heads, c32ns 1). None: no such bound
    (not armed, not mode attn / ws, or kind c16). MODE=ws: the c32 attention plan of the non-WS steps; the WS
    program shares the c32split large-class row bound."""
    kind = getattr(plan, "attn_kind", None)
    if kind == "dcp4" and getattr(plan, "mode", None) == "full":
        from vllm_torchtpu.kernels.experimental.mkb import dcp4_layer
        return dcp4_layer.LARGE_Q_BOUND
    if plan is None or getattr(plan, "mode", None) not in ("attn", "ws"):
        return None
    if kind == "c32ns":
        return LARGE_CLASS_ROWS
    if kind == "dcp4":  # the c48 / c56 DCP 4 layer (mkb.dcp4_layer): G = 2 index heads folded per request
        from vllm_torchtpu.kernels.experimental.mkb import dcp4_layer
        return dcp4_layer.LARGE_Q_BOUND
    if kind != "c32split":
        return None
    lanes = next((k[1].lanes for k in getattr(plan, "ops", {}) if isinstance(k, tuple) and len(k) == 2
                  and isinstance(k[1], C32Cfg)), None)
    return LARGE_CLASS_ROWS // lanes if lanes else None


def route_target(paddings, max_tokens: int | None = None) -> int | None:
    """The compile bucket a routed step takes: the smallest of `paddings` above MAX_TOKENS (None: there is none)."""
    top = MAX_TOKENS if max_tokens is None else max_tokens
    return next((int(p) for p in sorted(paddings) if int(p) > top), None)


def route_large_bucket(natural: int, max_q_len: int, paddings, *, bound: int | None, min_tokens: int | None = None,
                       max_tokens: int | None = None, skip: frozenset | None = None) -> int | None:
    """TPU_MINIMAX_M3_MK_BACKBONE_ROUTE_LARGE: the bucket a step of natural (padded) bucket `natural` whose longest
    request schedules `max_q_len` tokens runs at instead, or None (it stays). A step routes when its natural bucket
    is in the MKB window (MIN..MAX_TOKENS, not SKIP_TOKENS) and a request is in the large class (max_q_len > bound):
    it then takes route_target (served, no MKB, no in-op cond). No bucket above MAX_TOKENS: None (the cond stays)."""
    lo = MIN_TOKENS if min_tokens is None else min_tokens
    hi = MAX_TOKENS if max_tokens is None else max_tokens
    sk = SKIP_TOKENS if skip is None else skip
    if bound is None or max_q_len <= bound or not max(lo, 1) <= natural <= hi or natural in sk:
        return None
    return route_target(paddings, hi)


def main_buckets(paddings) -> tuple:
    """The compile buckets the main plan's window takes (MIN..MAX_TOKENS window minus the SKIP windows; host side)."""
    lo, hi = mkb_range_window(paddings=paddings)
    sk = skip_windows(paddings=paddings)
    return tuple(int(p) for p in sorted(paddings) if lo < p < hi and not any(a < p < b for a, b in sk))


def plan_bucket_refusals(plans, paddings) -> list[str]:
    """The plan table on the runner's buckets: every extra plan's window takes at least one compile bucket, none of
    the main plan's, none of another extra plan's. One line per problem; empty = OK."""
    out, taken = [], {}
    main = plans[0] if plans else None
    if main is not None and main.mode != "layout":
        taken = {b: "the main plan" for b in main_buckets(paddings)}
    for p in plans[1:]:
        name = f"{p.spec.mode}@{p.spec.lo}-{p.spec.hi}"
        bs = plan_buckets(p.spec.lo, p.spec.hi, paddings)
        if not bs or not any(p.spec.lo <= b <= p.spec.hi for b in bs):
            out.append(f"{name}: no compile bucket in [{p.spec.lo}, {p.spec.hi}] (buckets {list(paddings)})")
        for b in bs:
            if b in taken:
                out.append(f"{name}: bucket {b} is also {taken[b]}'s")
            taken.setdefault(b, name)
    return out


def plan_table(model: Any) -> str:
    """One line naming each plan and the buckets it takes (PADDINGS)."""
    plans = plans_of(model)
    if not plans:
        return "-"
    pads = PADDINGS["p"]
    rows = [f"main {plans[0].mode}/{plans[0].attn_kind} T {list(main_buckets(pads))}"]
    rows += [f"{p.spec.mode}@{p.spec.lo}-{p.spec.hi} T {list(plan_buckets(p.spec.lo, p.spec.hi, pads))}"
             for p in plans[1:]]
    return "; ".join(rows)


def arm_route_large(model: Any, paddings) -> int | None:
    """Runner, after arm(): whether ROUTE_LARGE routes this model's large-class steps. Returns the large-class
    q_len bound (the runner then routes) or None, logging why not; sets route_large() for the layer traces."""
    _ROUTE["on"] = False
    PADDINGS["p"] = tuple(sorted({int(p) for p in (paddings or ())}))
    holder = plan_holder(model)
    if holder is not None and len(plans_of(holder)) > 1:
        if bad := plan_bucket_refusals(plans_of(holder), PADDINGS["p"]):
            raise RuntimeError("TPU_MINIMAX_M3_MK_BACKBONE_PLANS: " + "; ".join(bad))
        logger.warning("[mkb] plan table over buckets %s: %s", list(PADDINGS["p"]), plan_table(holder))
    main_plan = None if holder is None else plan_of(holder)
    if getattr(main_plan, "attn_kind", None) == "dcp4":
        from vllm_torchtpu.models.minimax_m3 import mkb_c48

        if bad := mkb_c48.bucket_refusals(PADDINGS["p"], MIN_TOKENS, MAX_TOKENS, mkb_c48.group_nl()):
            raise RuntimeError("; ".join(bad))
        if not getattr(envs, "TPU_MINIMAX_M3_MK_BACKBONE_ROUTE_LARGE", False):
            raise RuntimeError("ATTN_KIND=dcp4 needs TPU_MINIMAX_M3_MK_BACKBONE_ROUTE_LARGE=1")
    if not getattr(envs, "TPU_MINIMAX_M3_MK_BACKBONE_ROUTE_LARGE", False):
        return None
    bound = large_q_bound(main_plan)
    target = route_target(paddings)
    if bound is None or target is None:
        logger.warning("[mkb] TPU_MINIMAX_M3_MK_BACKBONE_ROUTE_LARGE=1 inactive: %s; the c32 layer ops keep the "
                       "in-op large-class cond",
                       "no c32 MKB attention plan (mode attn, kind c32split / c32ns)" if bound is None else
                       f"no compile bucket above MAX_TOKENS={MAX_TOKENS} (paddings {sorted(paddings)})")
        return None
    for p in plans_of(holder)[1:]:
        if target in plan_buckets(p.spec.lo, p.spec.hi, paddings):
            # a routed step holds a large-class request: it must run served at the target, not on another plan
            raise RuntimeError(f"TPU_MINIMAX_M3_MK_BACKBONE_ROUTE_LARGE: the route target bucket {target} is in the "
                               f"extra plan {p.spec.mode}@{p.spec.lo}-{p.spec.hi}'s window")
    _ROUTE["on"] = True
    logger.warning("[mkb] TPU_MINIMAX_M3_MK_BACKBONE_ROUTE_LARGE=1: decode steps of T %d..%d (skip %s) with a "
                   "request of more than %d scheduled tokens run at the served bucket %d; the c32 layer ops drop "
                   "the large-class cond", MIN_TOKENS, MAX_TOKENS, sorted(SKIP_TOKENS) or "-", bound, target)
    return bound


def route_large() -> bool:
    """Trace time (c32 layer bodies): every large-class step is routed off the MKB buckets at the host, so the
    layer op may take the small-class MKB branch statically (static_small=True, no in-op lax.cond)."""
    return bool(_ROUTE["on"])


def note_bumped(natural: int) -> None:
    """Runner: one step of natural bucket `natural` routed past MAX_TOKENS (counted in the step tally)."""
    _TALLY["bumped"][natural] = _TALLY["bumped"].get(natural, 0) + 1


def tally(model: Any, num_tokens: int, max_q_len: int | None = None) -> None:
    """Host-side count of the forward steps per padded T, MKB vs served (inside the step's forward context);
    every TALLY_EVERY steps one "[mkb] step tally" line (which buckets an eval / run actually sent to the MKB).
    max_q_len (the step's most scheduled tokens of one request): MKB steps with a large-class request (q_len past
    large_q_bound: the in-op fallback runs) are also counted per T ("large"), and steps ROUTE_LARGE moved off
    their natural bucket per natural T ("bumped", note_bumped)."""
    holder = plan_holder(model)  # the runner passes its top-level model; the plan is on MiniMaxM3Model
    plan = None if holder is None else plan_of(holder)
    if plan is None:
        return
    chosen = chosen_plan(holder, num_tokens)
    mk = chosen is not None
    side = _TALLY["mkb" if mk else "served"]
    side[num_tokens] = side.get(num_tokens, 0) + 1
    if mk and ws_step(chosen, num_tokens):
        _TALLY["ws"][num_tokens] = _TALLY["ws"].get(num_tokens, 0) + 1
    if mk and getattr(chosen, "spec", None) is not None:  # an extra plan (TPU_MINIMAX_M3_MK_BACKBONE_PLANS)
        ex = _TALLY.setdefault("plans", {})
        ex[num_tokens] = ex.get(num_tokens, 0) + 1
    if mk and max_q_len is not None:
        bound = large_q_bound(chosen)
        if bound is not None and max_q_len > bound:
            _TALLY["large"][num_tokens] = _TALLY["large"].get(num_tokens, 0) + 1
    _TALLY["n"] += 1
    if _TALLY["n"] % TALLY_EVERY == 0:
        extra = "".join(f" {k} {dict(sorted(_TALLY[k].items()))}" for k in ("ws", "plans", "large", "bumped")
                        if _TALLY.get(k))
        logger.warning("[mkb] step tally after %d steps: mkb %s served %s%s", _TALLY["n"],
                       dict(sorted(_TALLY["mkb"].items())), dict(sorted(_TALLY["served"].items())), extra)


# ------------------------------------------------------------------------------------------------ env prerequisites
def _on(env: Mapping[str, str], name: str) -> bool:
    return str(env.get(name, "")).strip().lower() in ("1", "true", "yes", "on")


# 62's native fp4 restack (mkb-fp4stack, typed stacks + eager donated put) makes RESTACK=1 fit profile_run.
RESTACK_OK = True


def env_refusals(env: Mapping[str, str], args: str | None = None) -> list[str]:
    """The server-env prerequisites of TPU_MINIMAX_M3_MK_BACKBONE / TPU_MINIMAX_M3_NORM_STACK that `arm` (or the
    first trace / profile_run) would only find on TPU after the weights load, checked on the env alone so a job desc
    can be gated on CPU (mkb/tools/env_gate.py). `args`: the server command / desc text, for the vLLM-argument
    items (KV cache dtype, DCP size); None skips them (arm checks the built model instead). One line per missing
    item; empty = OK."""
    out = []
    if _on(env, "TPU_MINIMAX_M3_MK_BACKBONE") and env.get("TPU_MINIMAX_M3_MK_BACKBONE_ATTN_KIND", "") == "dcp4":
        # the c48 / c56 DCP 4 plan (mkb_c48): its own prerequisites, plus the shared ones below
        from vllm_torchtpu.models.minimax_m3 import mkb_c48

        out += mkb_c48.env_refusals(env, args)
        if not _on(env, "TPU_MINIMAX_M3_NORM_WEIGHT_HOIST"):
            out.append("TPU_MINIMAX_M3_MK_BACKBONE needs TPU_MINIMAX_M3_NORM_WEIGHT_HOIST=1 (the q/k table, hoisted norms)")
        try:
            if int(env.get("TPU_TP_PALLAS_ALL_REDUCE_MAX_BYTES", "") or 0) <= 0:
                out.append("TPU_MINIMAX_M3_MK_BACKBONE needs TPU_TP_PALLAS_ALL_REDUCE_MAX_BYTES > 0 (the Pallas TP "
                           "all-reduce armed on a rank-ordered mesh)")
        except ValueError:
            out.append("TPU_TP_PALLAS_ALL_REDUCE_MAX_BYTES is not an integer")
        if _on(env, "TPU_HOST_PARAMS_AS_GRAPH_ATTRS"):
            out.append("TPU_MINIMAX_M3_MK_BACKBONE needs TPU_HOST_PARAMS_AS_GRAPH_ATTRS off (vLLM piecewise get_attr)")
        if _on(env, "TPU_MINIMAX_M3_MK_BACKBONE_KV_STACK") and (env.get("TPU_MINIMAX_M3_MK_BACKBONE_MODE", "") or
                                                                  "").strip() != "ws":
            out.append("ATTN_KIND=dcp4 MODE=full reads per-layer caches: TPU_MINIMAX_M3_MK_BACKBONE_KV_STACK off")
        if env.get("TPU_MINIMAX_M3_MK_BACKBONE_PLANS", ""):
            out.append("ATTN_KIND=dcp4: no extra plans (TPU_MINIMAX_M3_MK_BACKBONE_PLANS)")
        return out
    if env.get("TPU_MINIMAX_M3_MK_BACKBONE_MODE", "").strip() == "ws" and env.get(
            "TPU_MINIMAX_M3_MK_BACKBONE_RESTACK", "1").strip().lower() in ("0", "false", "off"):
        out.append("MODE=ws needs TPU_MINIMAX_M3_MK_BACKBONE_RESTACK=1: the runner skips mkb_layout.arm under RESTACK=0, "
                   "so the ws stack copies (oproj / qkv / shared / EP) are never built")
    mode_ = env.get("TPU_MINIMAX_M3_MK_BACKBONE_MODE", "full") or "full"
    if env.get("TPU_MINIMAX_M3_MK_BACKBONE_ATTN_KIND", "") in C32_KINDS and \
            env.get("TPU_MINIMAX_M3_SP_A2A_OPROJ", "") == "replicate":
        out.append("ATTN_KIND c32split / c32ns need the 2-D o_proj weight: TPU_MINIMAX_M3_SP_A2A_OPROJ=replicate stores it "
                   "[n, hl, H] (use gather)")
    # local_index_q.refusals on the env (raised at model load otherwise): Kernel A qkvn (T <= MEGA_MOE_MAX_TOKENS)
    # only conflicts on the steps that also take the index split (INDEX_SPLIT_MIN..MAX_TOKENS)
    if (env.get("TPU_MINIMAX_M3_MSA_INDEX_SPLIT_LOCAL_Q", "") or "0") not in ("0", "false", "") and \
            (env.get("TPU_MINIMAX_M3_MSA_INDEX_SPLIT_MAX_TOKENS", "") or "0") != "0":
        from vllm_torchtpu.models.minimax_m3 import local_index_q

        def _int(name):
            try:
                return int(env.get(name, "") or 0)
            except ValueError:
                return 0

        both = local_index_q.qkvn_overlap(_int("TPU_MINIMAX_M3_MEGA_MOE_MAX_TOKENS"),
                                          env.get("TPU_MINIMAX_M3_MEGA_MOE_OPTS", "").split("+"),
                                          _int("TPU_MINIMAX_M3_MSA_INDEX_SPLIT_MIN_TOKENS"),
                                          _int("TPU_MINIMAX_M3_MSA_INDEX_SPLIT_MAX_TOKENS"))
        if both is not None:
            out.append("TPU_MINIMAX_M3_MSA_INDEX_SPLIT_LOCAL_Q: TPU_MINIMAX_M3_MEGA_MOE_OPTS qkvn passes qkv without its rows "
                       f"(T {both[0]}..{both[1]} take both Kernel A qkvn and the index split: raise "
                       "TPU_MINIMAX_M3_MSA_INDEX_SPLIT_MIN_TOKENS above TPU_MINIMAX_M3_MEGA_MOE_MAX_TOKENS)")
        if (env.get("TPU_MINIMAX_M3_FUSED_RESIDUAL_AR", "") or "0") not in ("0", "false"):
            out.append("TPU_MINIMAX_M3_MSA_INDEX_SPLIT_LOCAL_Q: TPU_MINIMAX_M3_FUSED_RESIDUAL_AR passes qkv without its rows")

    def num(name, default=0):
        try:
            return int(env.get(name, "") or default)
        except ValueError:
            return default

    if _on(env, "TPU_MINIMAX_M3_NORM_STACK") and not _on(env, "TPU_MINIMAX_M3_NORM_WEIGHT_HOIST"):
        out.append("TPU_MINIMAX_M3_NORM_STACK needs TPU_MINIMAX_M3_NORM_WEIGHT_HOIST=1 (without it the stacks are "
                   "never built and the flag is silently a no-op)")
    if _on(env, "TPU_SPEC_FUSED_POST_BACKBONE") and num("TPU_DRAFT_PAIR_COLLECTIVE_ID") != 6:
        out.append("TPU_SPEC_FUSED_POST_BACKBONE needs TPU_DRAFT_PAIR_COLLECTIVE_ID=6")
    if not _on(env, "TPU_MINIMAX_M3_MK_BACKBONE") or mode_ == "layout":
        return out
    if not _on(env, "TPU_MINIMAX_M3_NORM_WEIGHT_HOIST"):
        out.append("TPU_MINIMAX_M3_MK_BACKBONE needs TPU_MINIMAX_M3_NORM_WEIGHT_HOIST=1 (the q/k table)")
    if _on(env, "TPU_MINIMAX_M3_MK_BACKBONE_KV_STACK"):
        # recipes spell it KV_OFFLOADING=<kind> or KV_OFFLOAD=true
        offload = env.get("KV_OFFLOADING", "none").strip().lower() not in ("", "none") or _on(env, "KV_OFFLOAD") or (
            args is not None and re.search(r"kv[-_]transfer[-_]config|OffloadingConnector|KV_OFFLOAD=true", args))
        if offload and not _on(env, "TPU_MINIMAX_M3_MK_BACKBONE_KV_STACK_OFFLOAD"):
            out.append("TPU_MINIMAX_M3_MK_BACKBONE_KV_STACK refuses KV offloading (KV_OFFLOADING != none / a KV "
                       "transfer connector) until a Raiden save / restore TPU bitwise smoke of the per-row stack "
                       "registration exists")
    if env.get("TPU_MINIMAX_M3_MK_BACKBONE_SEGMENTS", "all").strip().lower() not in SEGMENTS:
        out.append(f"TPU_MINIMAX_M3_MK_BACKBONE_SEGMENTS must be one of {SEGMENTS}")
    if num("TPU_TP_PALLAS_ALL_REDUCE_MAX_BYTES") <= 0:
        out.append("TPU_MINIMAX_M3_MK_BACKBONE needs TPU_TP_PALLAS_ALL_REDUCE_MAX_BYTES > 0 (the Pallas TP "
                   "all-reduce armed on a rank-ordered mesh)")
    if env.get("TPU_MINIMAX_M3_MK_BACKBONE_XLA_STACKS", "") and mode_ != "ws":
        # MODE=ws stacks them as MKB-only copies (mkb_layout.restack_linears(copy=True)): no property views
        out.append("TPU_MINIMAX_M3_MK_BACKBONE_XLA_STACKS must be empty (o_proj / shared property views pending)")
    if _on(env, "TPU_MINIMAX_M3_MK_SMALL_STACKS") and (mode_ != "full" or env.get(
            "TPU_MINIMAX_M3_MK_BACKBONE_XLA_STACKS", "") or env.get("TPU_MINIMAX_M3_MK_BACKBONE_PLANS", "")):
        out.append("TPU_MINIMAX_M3_MK_SMALL_STACKS needs TPU_MINIMAX_M3_MK_BACKBONE_MODE=full, no XLA_STACKS and no "
                   "PLANS (the attention-only / extra plans read the per-layer scales)")
    if _on(env, "TPU_HOST_PARAMS_AS_GRAPH_ATTRS"):
        out.append("TPU_MINIMAX_M3_MK_BACKBONE needs TPU_HOST_PARAMS_AS_GRAPH_ATTRS off (vLLM piecewise get_attr)")
    if _on(env, "TPU_MINIMAX_M3_MK_BACKBONE_C4_CANDS"):
        fopt = {o.strip() for o in re.split(r"[,+]", env.get("TPU_MINIMAX_M3_DCP_FUSED_DECODE_OPT", "")) if o.strip()}
        if "cs" in fopt:
            out.append("TPU_MINIMAX_M3_MK_BACKBONE_C4_CANDS=1 is the served no-cs (c4) form, but "
                       "TPU_MINIMAX_M3_DCP_FUSED_DECODE_OPT has cs (drop one: the served chain picks in-call)")
        if "ip" in fopt or "ai" in fopt:
            out.append("TPU_MINIMAX_M3_MK_BACKBONE_C4_CANDS needs TPU_MINIMAX_M3_DCP_FUSED_DECODE_OPT without ip / ai")
    if args is not None:
        if not re.search(r"int4_per_token_head", args):
            out.append("TPU_MINIMAX_M3_MK_BACKBONE needs the int4_per_token_head KV cache")
        if not re.search(r"decode[-_]context[-_]parallel[-_]size[= ]+2\b", args):
            out.append("TPU_MINIMAX_M3_MK_BACKBONE needs --decode-context-parallel-size=2")
        if mode_ in ("attn", "ws") and re.search(r"shard[-_]index[-_]cache", args):
            out.append(f"TPU_MINIMAX_M3_MK_BACKBONE_MODE={mode_} refuses a sharded index cache")
    if mode_ == "ws":
        out += ws_env_refusals(env)
    if mode_ not in ("attn", "ws"):
        mega = num("TPU_MINIMAX_M3_MEGA_MOE_MAX_TOKENS")
        if mega <= 0:
            out.append("TPU_MINIMAX_M3_MK_BACKBONE needs TPU_MINIMAX_M3_MEGA_MOE_MAX_TOKENS > 0 (Kernel A layers)")
        elif num("TPU_MINIMAX_M3_MK_BACKBONE_MAX_TOKENS", 32) > mega:
            out.append("TPU_MINIMAX_M3_MK_BACKBONE_MAX_TOKENS must be <= TPU_MINIMAX_M3_MEGA_MOE_MAX_TOKENS (the "
                       "Kernel A segment)")
        opts = {o.strip() for o in re.split(r"[,+]", env.get("TPU_MINIMAX_M3_MEGA_MOE_OPTS", "")) if o.strip()}
        if "qkvn" not in opts:
            out.append("TPU_MINIMAX_M3_MK_BACKBONE needs qkvn in TPU_MINIMAX_M3_MEGA_MOE_OPTS")
        if not RESTACK_OK and env.get("TPU_MINIMAX_M3_MK_BACKBONE_RESTACK", "1").strip().lower() not in (
                "0", "false", "no", "off"):
            out.append("TPU_MINIMAX_M3_MK_BACKBONE needs TPU_MINIMAX_M3_MK_BACKBONE_RESTACK=0 (RESTACK=1, the default, "
                       "OOMs in profile_run until the native fp4 restack lands)")
    elif (kind := env.get("TPU_MINIMAX_M3_MK_BACKBONE_ATTN_KIND", "c16")) in C32_KINDS:
        lo = int(env.get("TPU_MINIMAX_M3_MK_BACKBONE_MIN_TOKENS", "0") or 0)
        hi = int(env.get("TPU_MINIMAX_M3_MK_BACKBONE_MAX_TOKENS", "32") or 32)
        s_lo = max(1, int(env.get("TPU_MINIMAX_M3_MSA_INDEX_SPLIT_MIN_TOKENS", "0") or 0))
        s_hi = int(env.get("TPU_MINIMAX_M3_MSA_INDEX_SPLIT_MAX_TOKENS", "0") or 0)
        lo_run = max(lo, 1)
        if mode_ == "ws":  # TPU_MINIMAX_M3_MK_WS_PAD: padded WS buckets below the split run the c32 path at dst rows
            lo_run = ws_split_lo(env, lo_run, s_lo)
        if kind == "c32split" and (not s_lo <= lo_run or hi > s_hi):
            out.append(f"ATTN_KIND=c32split needs the served split window (TPU_MINIMAX_M3_MSA_INDEX_SPLIT_MIN/MAX_TOKENS "
                       f"= {s_lo}..{s_hi}) to cover MIN..MAX_TOKENS = {lo}..{hi}")
        if kind == "c32ns":
            if s_hi and max(s_lo, lo, 1) <= min(s_hi, hi):
                out.append(f"ATTN_KIND=c32ns needs the served index split (TPU_MINIMAX_M3_MSA_INDEX_SPLIT_MIN/MAX_TOKENS "
                           f"= {s_lo}..{s_hi}) off or outside MIN..MAX_TOKENS = {lo}..{hi} (set "
                           f"TPU_MINIMAX_M3_MSA_INDEX_SPLIT_MAX_TOKENS=0)")
            fmax = num("TPU_MINIMAX_M3_DCP_FUSED_DECODE_MAX_TOKENS")
            if fmax < hi or hi > 256 or (hi > 128 and env.get("TPU_MINIMAX_M3_MSA_DECODE_OPT", "")):
                out.append(f"ATTN_KIND=c32ns needs the served fused DCP call at every T <= MAX_TOKENS={hi} "
                           f"(TPU_MINIMAX_M3_DCP_FUSED_DECODE_MAX_TOKENS={fmax} >= MAX_TOKENS <= 256, no "
                           "TPU_MINIMAX_M3_MSA_DECODE_OPT above 128 rows)")
        if env.get("TPU_MINIMAX_M3_MK_BACKBONE_TRACE_ENV", "") and not _extra_full(env):
            # (with a MODE=full extra plan, TRACE_ENV is that plan's: the c32 ops always trace the process env)
            out.append(f"ATTN_KIND={kind} runs the served kernels: unset TPU_MINIMAX_M3_MK_BACKBONE_TRACE_ENV")
        try:
            skip_tokens(env.get("TPU_MINIMAX_M3_MK_BACKBONE_SKIP_TOKENS", ""))
        except ValueError as e:
            out.append(str(e))
    out += plans_env_refusals(env)
    from vllm_torchtpu.models.minimax_m3 import mkb_c32_ep

    out += mkb_c32_ep.env_refusals(env)
    return out


def _extra_full(env: Mapping[str, str]) -> bool:
    """TPU_MINIMAX_M3_MK_BACKBONE_PLANS has a MODE=full plan (False when it does not parse)."""
    try:
        return any(p.mode == "full" for p in plan_specs(env.get("TPU_MINIMAX_M3_MK_BACKBONE_PLANS", "") or ""))
    except ValueError:
        return False


def plans_env_refusals(env: Mapping[str, str]) -> list[str]:
    """The TPU_MINIMAX_M3_MK_BACKBONE_PLANS items of env_refusals: the spec parses; the windows overlap neither each
    other nor the main plan's (plan_spec_refusals); a MODE=full plan's T are Kernel A steps (MEGA_MOE_MAX_TOKENS
    covers them, qkvn, the TP-dense copy); its EP layers need the replica moves table when the EP experts stay per
    layer (MODE=ws + dual layout: the full plan reads RESTACK=0 style); no C32_EP (main plan attn only)."""
    raw = env.get("TPU_MINIMAX_M3_MK_BACKBONE_PLANS", "") or ""
    if not raw.strip():
        return []
    try:
        specs = plan_specs(raw)
        skip = skip_tokens(env.get("TPU_MINIMAX_M3_MK_BACKBONE_SKIP_TOKENS", "") or "")
        lo = int(env.get("TPU_MINIMAX_M3_MK_BACKBONE_MIN_TOKENS", "0") or 0)
        hi = int(env.get("TPU_MINIMAX_M3_MK_BACKBONE_MAX_TOKENS", "32") or 32)
    except ValueError as e:
        return [str(e)]
    if not specs:
        return []
    out = []
    main_mode = (env.get("TPU_MINIMAX_M3_MK_BACKBONE_MODE", "full") or "full").strip()
    if main_mode == "layout":
        out.append("TPU_MINIMAX_M3_MK_BACKBONE_PLANS needs a main plan (MODE=layout has none)")
    out += plan_spec_refusals(specs, main_mode=main_mode, min_tokens=lo, max_tokens=hi, skip=skip)

    def num(name):
        try:
            return int(env.get(name, "") or 0)
        except ValueError:
            return 0

    full = [p for p in specs if p.mode == "full"]
    if full:
        names = ", ".join(f"full@{p.lo}-{p.hi}" for p in full)
        top = max(p.hi for p in full)
        mega = num("TPU_MINIMAX_M3_MEGA_MOE_MAX_TOKENS")
        if mega <= 0:
            out.append(f"TPU_MINIMAX_M3_MK_BACKBONE_PLANS {names} needs TPU_MINIMAX_M3_MEGA_MOE_MAX_TOKENS > 0 (the Kernel A "
                       "layers)")
        elif top > min(mega, 48):
            out.append(f"TPU_MINIMAX_M3_MK_BACKBONE_PLANS {names}: TPU_MINIMAX_M3_MEGA_MOE_MAX_TOKENS={mega} does not cover "
                       f"T {top} (a MODE=full plan's T must be Kernel A steps, at most 48 rows)")
        opts = {o.strip() for o in re.split(r"[,+]", env.get("TPU_MINIMAX_M3_MEGA_MOE_OPTS", "")) if o.strip()}
        if "qkvn" not in opts:
            out.append(f"TPU_MINIMAX_M3_MK_BACKBONE_PLANS {names} needs qkvn in TPU_MINIMAX_M3_MEGA_MOE_OPTS")
        if num("TPU_MOE_TP_DENSE_FP4_MAX_TOKENS") <= 0:
            out.append(f"TPU_MINIMAX_M3_MK_BACKBONE_PLANS {names} needs TPU_MOE_TP_DENSE_FP4_MAX_TOKENS > 0 (Kernel A's "
                       "TP-dense copy)")
        if main_mode == "ws" and (env.get("TPU_MOE_EXPERT_LAYOUT", "") or "ep").strip().lower() == "dual" and \
                num("VLLM_TPU_MOE_REDUNDANT_EXPERTS") <= 0:
            out.append(f"TPU_MINIMAX_M3_MK_BACKBONE_PLANS {names} under MODE=ws + dual: the full plan's EP layers read "
                       "each layer's replica moves table (VLLM_TPU_MOE_REDUNDANT_EXPERTS > 0)")
    return out


def ws_env_refusals(env: Mapping[str, str]) -> list[str]:
    """The MODE=ws items of env_refusals: the whole-step program reads the KV_STACK rows and the dual-layout TP
    expert copy, has no large-class fallback (ROUTE_LARGE), serves its buckets as shape variants of their own
    (strict key), and replaces the MKB forms it would collide with (C32_EP / one-call, SEGMENTS=ka). The c32
    attention items (ATTN_KIND, split window) are checked as for mode attn: the non-WS steps keep that path."""
    out = []
    if not _on(env, "TPU_MINIMAX_M3_MK_BACKBONE_KV_STACK"):
        out.append("TPU_MINIMAX_M3_MK_BACKBONE_MODE=ws needs TPU_MINIMAX_M3_MK_BACKBONE_KV_STACK=1 (the program reads "
                   "the stacked KV rows)")
    if (env.get("TPU_MOE_EXPERT_LAYOUT", "") or "ep").strip().lower() not in ("ep", "dual"):
        # dual: the program streams the TP copy (v5); ep (default): the EP tail on the restacked EP experts
        out.append("TPU_MINIMAX_M3_MK_BACKBONE_MODE=ws needs TPU_MOE_EXPERT_LAYOUT ep (EP tail) or dual (TP stream)")
    if not _on(env, "TPU_MINIMAX_M3_MK_BACKBONE_ROUTE_LARGE"):
        out.append("TPU_MINIMAX_M3_MK_BACKBONE_MODE=ws needs TPU_MINIMAX_M3_MK_BACKBONE_ROUTE_LARGE=1 (no in-program "
                   "large-class fallback)")
    if not _on(env, "TPU_SHAPE_VARIANTS_STRICT_KEY"):
        out.append("TPU_MINIMAX_M3_MK_BACKBONE_MODE=ws needs TPU_SHAPE_VARIANTS_STRICT_KEY=1 (each WS bucket is a "
                   "trace of its own with its own inputs)")
    if (kind := env.get("TPU_MINIMAX_M3_MK_BACKBONE_ATTN_KIND", "c16") or "c16") != "c32split":
        out.append(f"TPU_MINIMAX_M3_MK_BACKBONE_MODE=ws needs ATTN_KIND=c32split (got {kind!r})")
    for name in ("TPU_MINIMAX_M3_MK_BACKBONE_C32_EP", "TPU_MINIMAX_M3_MK_BACKBONE_C32_EP_ONECALL"):
        if (env.get(name, "") or "").strip():
            out.append(f"TPU_MINIMAX_M3_MK_BACKBONE_MODE=ws refuses {name} (unset it)")
    if (env.get("TPU_MINIMAX_M3_MK_BACKBONE_SEGMENTS", "all") or "all").strip().lower() != "all":
        out.append("TPU_MINIMAX_M3_MK_BACKBONE_MODE=ws refuses TPU_MINIMAX_M3_MK_BACKBONE_SEGMENTS=ka (MODE=full "
                   "Kernel A segments)")
    raw = env.get("TPU_MINIMAX_M3_MK_WS_BUCKETS", "32,64,96")
    try:
        buckets = sorted(int(x) for x in str(raw).replace("+", ",").split(",") if x.strip())
        skip = skip_tokens(env.get("TPU_MINIMAX_M3_MK_BACKBONE_SKIP_TOKENS", ""))
        lo = int(env.get("TPU_MINIMAX_M3_MK_BACKBONE_MIN_TOKENS", "0") or 0)
        hi = int(env.get("TPU_MINIMAX_M3_MK_BACKBONE_MAX_TOKENS", "32") or 32)
    except ValueError as e:
        return out + [f"MODE=ws bucket / window env: {e}"]
    if not buckets:
        out.append("TPU_MINIMAX_M3_MK_WS_BUCKETS is empty")
    for b in buckets:
        if b % 8 or not max(lo, 1) <= b <= hi or b in skip:
            out.append(f"TPU_MINIMAX_M3_MK_WS_BUCKETS: {b} must be a multiple of 8 inside MIN..MAX_TOKENS "
                       f"{lo}..{hi} and not in SKIP_TOKENS {sorted(skip)}")
    try:
        pad = ws_pad_map(env.get("TPU_MINIMAX_M3_MK_WS_PAD", "") or "")
    except ValueError as e:
        return out + [str(e)]
    out += ws_pad_refusals(pad, buckets)
    out += ws_ka_refusals(env)
    out += ws_attn_c4_refusals(env)
    return out


def ws_split_lo(env: Mapping[str, str], lo: int, split_lo: int) -> int:
    """The lowest step rows the c32 split path sees under MODE=ws: split_lo when MIN (lo) and every WS bucket in
    [lo, split_lo) are TPU_MINIMAX_M3_MK_WS_PAD srcs padded to >= split_lo (e.g. 8:16 with a T16 split; those steps
    run the c32 prologue / Tier A at dst rows), else lo (the plain check). A compile bucket in [lo, split_lo) that is
    not a WS bucket is refused at arm (ws_split_pad_refusals: the paddings are known there)."""
    if lo >= split_lo:
        return lo
    try:
        pad = ws_pad_map(env.get("TPU_MINIMAX_M3_MK_WS_PAD", "") or "")
        buckets = {int(x) for x in str(env.get("TPU_MINIMAX_M3_MK_WS_BUCKETS", "32,64,96")).replace("+", ",").split(",")
                   if x.strip()}
    except ValueError:
        return lo  # ws_env_refusals reports the spec
    low = [b for b in buckets if lo <= b < split_lo]
    if lo not in buckets or any(pad.get(b, 0) < split_lo for b in low):
        return lo
    return split_lo


def ws_split_pad_refusals(paddings, min_tokens: int, split_lo: int) -> list[str]:
    """Arm time (MODE=ws): every compile bucket in [MIN_TOKENS, split_lo) must be a TPU_MINIMAX_M3_MK_WS_PAD src padded
    to >= split_lo (the c32 split path takes the split window only from split_lo; T8 / T24 run natively
    with a split window from <= 8); empty = OK."""
    pad = ws_pad_map()
    return [f"MODE=ws: compile bucket {b} is below the index split ({split_lo}) and not padded to it "
            f"(TPU_MINIMAX_M3_MK_WS_PAD {b}:<dst >= {split_lo}>)"
            for b in sorted(int(p) for p in paddings) if min_tokens <= b < split_lo and pad.get(b, 0) < split_lo]


def ws_ka_layers(spec: str | None = None) -> tuple[int, int] | None:
    """TPU_MINIMAX_M3_MK_WS_KA_LAYERS ("4-25", inclusive decoder ids) -> (lo, hi) or None (empty: off)."""
    spec = envs.TPU_MINIMAX_M3_MK_WS_KA_LAYERS if spec is None else spec
    spec = str(spec or "").strip()
    if not spec:
        return None
    a, sep, b = spec.partition("-")
    try:
        if not sep:
            raise ValueError(spec)
        lo, hi = int(a), int(b)
    except ValueError as e:
        raise ValueError(f"TPU_MINIMAX_M3_MK_WS_KA_LAYERS={spec!r}: '<lo>-<hi>' decoder layer ids (e.g. 4-25)") from e
    if hi < lo:
        raise ValueError(f"TPU_MINIMAX_M3_MK_WS_KA_LAYERS={spec!r}: hi < lo")
    return lo, hi


def ws_ka_buckets(spec: str | None = None) -> tuple:
    """TPU_MINIMAX_M3_MK_WS_KA_BUCKETS ("16"): the WS program buckets whose program carries the KA segment."""
    spec = envs.TPU_MINIMAX_M3_MK_WS_KA_BUCKETS if spec is None else spec
    try:
        return tuple(sorted({int(x) for x in str(spec or "").replace("+", ",").split(",") if x.strip()}))
    except ValueError as e:
        raise ValueError(f"TPU_MINIMAX_M3_MK_WS_KA_BUCKETS={spec!r}: WS bucket list (e.g. 16 or 16+32)") from e


def ws_attn_c4_buckets(spec: str | None = None) -> tuple:
    """TPU_MINIMAX_M3_MK_WS_ATTN_C4 ("16+32"): the WS program buckets whose program runs the c4 attention
    (ws_period attn="c4"); () = off."""
    spec = envs.TPU_MINIMAX_M3_MK_WS_ATTN_C4 if spec is None else spec
    try:
        return tuple(sorted({int(x) for x in str(spec or "").replace("+", ",").split(",") if x.strip()}))
    except ValueError as e:
        raise ValueError(f"TPU_MINIMAX_M3_MK_WS_ATTN_C4={spec!r}: WS bucket list (e.g. 16 or 16+32)") from e


# the c4 fused stage's "cs" form takes at most this many rows (msa_dcp_fused.CS_MAX_TOKENS: attn_pos is one 128-row
# slot block)
WS_ATTN_C4_MAX_T = 128


def ws_attn_c4_refusals(env: Mapping[str, str]) -> list[str]:
    """TPU_MINIMAX_M3_MK_WS_ATTN_C4 (the hybrid: c4 attention + the ws Kernel A tail): each listed bucket is a WS
    program bucket (not a TPU_MINIMAX_M3_MK_WS_PAD src), at most WS_ATTN_C4_MAX_T rows; the c4 trace options
    (TPU_MINIMAX_M3_MK_WS_ATTN_C4_FUSED_OPT / _INDEXER_OPT or the defaults) a valid pk form; MKB_WS_C4_ONEBAR /
    MKB_WS_KA_SPLITBAR lists name c4 buckets. Its MoE block is the EP tail (not a KA program) or the all-KA program: arm_ws
    (mkb_ws.c4_arm_refusals) refuses a partial KA segment and the dual tail. Empty: off, nothing checked."""
    try:
        c4 = ws_attn_c4_buckets(env.get("TPU_MINIMAX_M3_MK_WS_ATTN_C4", "") or "")
    except ValueError as e:
        return [str(e)]
    if not c4:
        return []
    out = []
    try:
        wb = {int(x) for x in str(env.get("TPU_MINIMAX_M3_MK_WS_BUCKETS", "32,64,96")).replace("+", ",").split(",")
              if x.strip()}
        pad = ws_pad_map(env.get("TPU_MINIMAX_M3_MK_WS_PAD", "") or "")
    except ValueError as e:
        return [str(e)]
    for b in c4:
        if b not in wb or b in pad:
            out.append(f"TPU_MINIMAX_M3_MK_WS_ATTN_C4: {b} must be a WS bucket with its own program "
                       f"(TPU_MINIMAX_M3_MK_WS_BUCKETS {sorted(wb)}, not a TPU_MINIMAX_M3_MK_WS_PAD src)")
        if b > WS_ATTN_C4_MAX_T:
            out.append(f"TPU_MINIMAX_M3_MK_WS_ATTN_C4: {b} > {WS_ATTN_C4_MAX_T} rows (the fused cs form)")
    # the c4 programs' trace options (the served T > c4 / c32 fused env is not theirs): their own fused OPT must be a
    # valid pk form here, at env check time, not first at trace time
    from vllm_torchtpu.models.minimax_m3 import mkb_ws
    fo = str(env.get("TPU_MINIMAX_M3_MK_WS_ATTN_C4_FUSED_OPT", "") or "").strip() or mkb_ws.C4_FUSED_OPT
    io = str(env.get("TPU_MINIMAX_M3_MK_WS_ATTN_C4_INDEXER_OPT", "") or "").strip() or mkb_ws.C4_INDEXER_OPT
    out += mkb_ws.c4_env_refusals({mkb_ws.FUSED_OPT_ENV: fo, mkb_ws.INDEXER_OPT_ENV: io})
    # TPU_MKB_WS_ATT_ONEBAR does not reach the c4 programs (their fused-round drop is MKB_WS_C4_ONEBAR); the c4-only
    # knobs name c4 buckets
    for name in ("MKB_WS_C4_ONEBAR", "MKB_WS_KA_SPLITBAR"):
        v = str(env.get(name, "0") or "0").strip()
        if v in ("", "0", "1"):
            continue
        try:
            bs = {int(x) for x in v.split("+") if x}
        except ValueError:
            out.append(f"{name}={v!r}: \"1\" or a \"+\" list of T")
            continue
        if bs - set(c4):
            out.append(f"{name}={v!r}: {sorted(bs - set(c4))} not in TPU_MINIMAX_M3_MK_WS_ATTN_C4 {sorted(c4)}")
    return out


def ws_ka_refusals(env: Mapping[str, str]) -> list[str]:
    """The KA segment of the whole-step program (TPU_MINIMAX_M3_MK_WS_KA_LAYERS): the EP tail (no dual), program
    layers only, every one with the TP-dense copy (TPU_MOE_TP_DENSE_FP4_LAYERS / _MAX_TOKENS build the ka_tw / ka_ts
    stacks it reads). TPU_MINIMAX_M3_MEGA_MOE_MAX_TOKENS is deliberately not checked: it gates the served Kernel A op
    (and LOCAL_Q's qkvn x index-split refusal, c16e keeps 8), which the program does not use."""
    try:
        ka = ws_ka_layers(env.get("TPU_MINIMAX_M3_MK_WS_KA_LAYERS", "") or "")
    except ValueError as e:
        return [str(e)]
    if ka is None:
        return []
    out, (lo, hi) = [], ka
    try:
        kb = ws_ka_buckets(env.get("TPU_MINIMAX_M3_MK_WS_KA_BUCKETS", "16"))
        wb = {int(x) for x in str(env.get("TPU_MINIMAX_M3_MK_WS_BUCKETS", "32,64,96")).replace("+", ",").split(",")
              if x.strip()}
        pad = ws_pad_map(env.get("TPU_MINIMAX_M3_MK_WS_PAD", "") or "")
    except ValueError as e:
        return [str(e)]
    if not kb:
        out.append("TPU_MINIMAX_M3_MK_WS_KA_BUCKETS is empty (unset TPU_MINIMAX_M3_MK_WS_KA_LAYERS instead)")
    for b in kb:
        if b not in wb or b in pad:
            out.append(f"TPU_MINIMAX_M3_MK_WS_KA_BUCKETS: {b} must be a WS bucket with its own program "
                       f"(TPU_MINIMAX_M3_MK_WS_BUCKETS {sorted(wb)}, not a TPU_MINIMAX_M3_MK_WS_PAD src)")
    if (env.get("TPU_MOE_EXPERT_LAYOUT", "") or "ep").strip().lower() != "ep":
        out.append("TPU_MINIMAX_M3_MK_WS_KA_LAYERS needs TPU_MOE_EXPERT_LAYOUT=ep (the KA segment sits next to the EP "
                   "tail)")
    if lo < WS_FIRST:
        out.append(f"TPU_MINIMAX_M3_MK_WS_KA_LAYERS {lo}-{hi}: the program starts at layer {WS_FIRST}")
    try:
        dense_max = int(env.get("TPU_MOE_TP_DENSE_FP4_MAX_TOKENS", "") or 0)
        from vllm_torchtpu.layers.adapter import moe_tp_dense
        dense = moe_tp_dense.parse_layers(env.get("TPU_MOE_TP_DENSE_FP4_LAYERS", "") or "")
    except ValueError as e:
        return out + [f"TPU_MINIMAX_M3_MK_WS_KA_LAYERS: {e}"]
    if dense_max <= 0:
        out.append("TPU_MINIMAX_M3_MK_WS_KA_LAYERS needs TPU_MOE_TP_DENSE_FP4_MAX_TOKENS > 0 (the TP-dense copy)")
    if dense is not None and not (dense[0] <= lo and hi < dense[1]):
        out.append(f"TPU_MINIMAX_M3_MK_WS_KA_LAYERS {lo}-{hi} outside TPU_MOE_TP_DENSE_FP4_LAYERS {dense[0]}:{dense[1]} "
                   "(layers without the TP-dense copy)")
    return out


# ------------------------------------------------------------------------------------------------------- arming
def arm(model: Any, vllm_config: Any = None) -> int:
    """After mkb_layout.arm and mega_moe.arm (Kernel A statics, qkvn links, the bf16 router copies). Builds the
    plan and every op (Dynamo cannot build a jax_op inside a traced forward). Returns the MKB layer count."""
    from vllm.distributed import get_tp_group

    from vllm_torchtpu.distributed import pallas_all_reduce
    from vllm_torchtpu.models.minimax_m3.model import MiniMaxM3Model

    if mode() == "layout":
        return 0
    t0 = time.perf_counter()
    if bad := env_refusals(os.environ):
        raise RuntimeError("TPU_MINIMAX_M3_MK_BACKBONE: " + "; ".join(bad))
    if envs.TPU_MINIMAX_M3_MK_BACKBONE_KV_STACK:
        if vllm_config is None:  # arm runs in load_model, outside set_current_vllm_config
            from vllm.config import get_current_vllm_config_or_none

            vllm_config = get_current_vllm_config_or_none()
        ktc = getattr(vllm_config, "kv_transfer_config", None)
        if ktc is not None and getattr(ktc, "kv_connector", None) and not envs.TPU_MINIMAX_M3_MK_BACKBONE_KV_STACK_OFFLOAD:
            raise RuntimeError(f"TPU_MINIMAX_M3_MK_BACKBONE_KV_STACK: refuses the KV connector {ktc.kv_connector} "
                               "until a Raiden save / restore TPU bitwise smoke of the per-row stack registration")
        if ktc is not None and getattr(ktc, "kv_connector", None) == "TPURaidenOffloadingConnector":
            from vllm_torchtpu.offload.raiden_staging import parse_staging_blocks

            if not parse_staging_blocks(getattr(ktc, "kv_connector_extra_config", None) or {}):
                raise RuntimeError("TPU_MINIMAX_M3_MK_BACKBONE_KV_STACK: Raiden offload of the layer-major stacks needs "
                                   "staging rows (kv_connector_extra_config staging_blocks or TPU_RAIDEN_STAGING_BLOCKS > 0); "
                                   "raw transfer refuses a stack row view")
            if not envs.TPU_RAIDEN_STAGING_DMA:
                # The XLA staging pack / unpack take each whole stack as an operand: its program reserved 10.86 GiB
                # per rank at the first offload under c16 dual-layout perf load (RuntimeProgramAllocationFailure).
                # The DMA programs stage the rows in place (c32 KV_STACK perf ran on them).
                raise RuntimeError("TPU_MINIMAX_M3_MK_BACKBONE_KV_STACK: Raiden staging of the layer-major stacks needs "
                                   "TPU_RAIDEN_STAGING_DMA=1 (the XLA staging programs copy whole stacks)")
    inner = next((m for m in model.modules() if isinstance(m, MiniMaxM3Model)), None)
    if inner is None:
        raise RuntimeError("TPU_MINIMAX_M3_MK_BACKBONE: no MiniMaxM3Model")
    tp = get_tp_group()
    armed = pallas_all_reduce.armed_for(tp.ranks)
    if armed is None or not armed.rank_ordered:
        raise RuntimeError("TPU_MINIMAX_M3_MK_BACKBONE: needs the Pallas TP all-reduce armed on a rank-ordered mesh")
    layers = list(inner.layers)
    inner.__dict__.pop(PLANS_ATTR, None)
    n = _arm_main(inner, layers, armed, tp.world_size, t0)
    specs = plan_specs()
    if specs:
        _arm_extra(inner, layers, armed, tp.world_size, specs)
    return n


def _arm_main(inner: Any, layers: list, armed: Any, world: int, t0: float) -> int:
    """The main plan (MODE, MIN..MAX_TOKENS, SKIP_TOKENS) on inner.__dict__[PLAN_ATTR]. Returns its layer count."""
    if mode() == "attn":
        return _arm_attn(inner, layers, armed, world, t0)
    if mode() == "ws" and attn_kind() == "dcp4":  # c48 / c56: layers < FIRST and other T served, WS calls per bucket
        from vllm_torchtpu.models.minimax_m3 import mkb_wsd

        plan = mkb_wsd.arm(inner, layers, armed, world, t0)
        inner.__dict__[PLAN_ATTR] = plan
        prime_anchor_skip(plan.sites)
        return len(plan.sites)
    if mode() == "ws":  # the c32split attn plan (layers < WS_FIRST, other T) + the whole-step program per WS bucket
        from vllm_torchtpu.models.minimax_m3 import mkb_ws

        if attn_kind() != "c32split":
            raise RuntimeError("TPU_MINIMAX_M3_MK_BACKBONE_MODE=ws: needs ATTN_KIND=c32split")
        _arm_attn(inner, layers, armed, world, t0)
        plan = plan_of(inner)
        nl = mkb_ws.arm_ws(plan, layers, armed, world)
        plan.mode, plan.first = "ws", WS_FIRST
        return nl
    if attn_kind() == "dcp4":  # c48 / c56: DCP 4 attention + EP block + next qkv per layer (mkb_c48)
        from vllm_torchtpu.models.minimax_m3 import mkb_c48

        plan = mkb_c48.arm(inner, layers, armed, world, t0)
    else:
        plan = _arm_full(inner, layers, armed, world, t0)
    inner.__dict__[PLAN_ATTR] = plan
    prime_anchor_skip(plan.sites)
    return len(plan.sites)


def _arm_extra(inner: Any, layers: list, armed: Any, world: int, specs: tuple) -> None:
    """TPU_MINIMAX_M3_MK_BACKBONE_PLANS: build each extra plan after the main one, under plan_scope (its MODE /
    ATTN_KIND / token range as env and module globals; its ops renamed with its tag and traced under its globals),
    then inner.__dict__[PLANS_ATTR] = (main, extras...)."""
    main = plan_of(inner)
    if main is None:
        raise RuntimeError("TPU_MINIMAX_M3_MK_BACKBONE_PLANS: no main plan")
    lo, hi, skip = plan_range(main)
    if bad := plan_spec_refusals(specs, main_mode=main.mode, min_tokens=lo, max_tokens=hi, skip=skip):
        raise RuntimeError("; ".join(bad))
    plans = [main]
    for spec in specs:
        t0 = time.perf_counter()
        with plan_scope(spec):
            if spec.mode != "full":
                raise RuntimeError(f"TPU_MINIMAX_M3_MK_BACKBONE_PLANS: mode {spec.mode!r} not armable as an extra plan")
            plan = _arm_full(inner, layers, armed, world, t0)
        plans.append(plan)
    inner.__dict__[PLANS_ATTR] = tuple(plans)
    logger.warning("[mkb] TPU_MINIMAX_M3_MK_BACKBONE_PLANS=%s: main %s (T %d..%d skip %s) + %s",
                   envs.TPU_MINIMAX_M3_MK_BACKBONE_PLANS, main.mode, lo, hi, sorted(skip) or "-",
                   [f"{p.spec.mode}@{p.spec.lo}-{p.spec.hi}: layers {p.first}.., {len(p.ops)} ops" for p in plans[1:]])


def _arm_full(inner: Any, layers: list, armed: Any, world: int, t0: float) -> Plan:
    """MODE=full: the plan of the Kernel A + EP layers from the first Kernel A layer (not stored)."""
    from vllm_torchtpu.layers.adapter import mkb_layout, moe_redundant, moe_tp_dense
    from vllm_torchtpu.models.minimax_m3 import mega_moe, norm_hoist

    ka = [i for i, ly in enumerate(layers) if mega_moe.OP_ATTR in ly.__dict__]
    if not ka:
        raise RuntimeError("TPU_MINIMAX_M3_MK_BACKBONE: no Kernel A layer (TPU_MINIMAX_M3_MEGA_MOE_MAX_TOKENS)")
    if "qkvn" not in mega_moe.options():
        raise RuntimeError("TPU_MINIMAX_M3_MK_BACKBONE: needs TPU_MINIMAX_M3_MEGA_MOE_OPTS qkvn")
    first = ka[0]
    stats = mkb_layout.stats()
    restacked = _restacked()
    moe_offset = int(stats.get("ep_moe_offset") or 0) if restacked else 0
    # an extra plan (plan_scope) reads each layer's own o_proj / shared weights: the XLA stacks a MODE=ws main plan
    # builds are MKB-only copies laid out for its program (scales not f32); a single-plan MODE=full keeps them empty
    if envs.TPU_MINIMAX_M3_MK_SMALL_STACKS and _SCOPE["spec"] is None:
        build_small_stacks(layers[first:])
    if envs.TPU_MINIMAX_M3_MK_ANCHOR_DEDUP:
        n = share_experts_start(layers[first:])
        logger.warning("[mkb] TPU_MINIMAX_M3_MK_ANCHOR_DEDUP: %d MoE layers share one _experts_start", n)
    stack_groups = ()
    if _SCOPE["spec"] is None:
        stack = tuple(n for n, g in _XLA_STACK.items() if mkb_layout.has(g))
    else:
        stack_groups = build_plan_stacks(layers[first:]) if envs.TPU_MINIMAX_M3_MK_PLANS_STACKS else ()
        stack = tuple(n for n, _ in stack_groups)
    groups_of = {**_XLA_STACK, **dict(stack_groups)}
    for n in stack:
        if n in ("o_s", "s1", "s2") and mkb_layout.stack(groups_of[n]).dtype != torch.float32:
            raise RuntimeError(f"TPU_MINIMAX_M3_MK_BACKBONE: stack {groups_of[n]} is not f32")
    sites, norm_keys = [], {}
    for i in range(first, len(layers)):
        ly = layers[i]
        attn = ly.self_attn
        if not getattr(ly, "is_moe_layer", False):
            raise RuntimeError(f"TPU_MINIMAX_M3_MK_BACKBONE: layer {i} after the first Kernel A layer is dense")
        if getattr(attn, norm_hoist.QK_TABLE, None) is None:
            raise RuntimeError("TPU_MINIMAX_M3_MK_BACKBONE: needs TPU_MINIMAX_M3_NORM_WEIGHT_HOIST (the q/k table)")
        if attn.scale_cache is None or attn.dcp_size != 2:
            raise RuntimeError("TPU_MINIMAX_M3_MK_BACKBONE: needs the int4 KV caches with DCP 2")
        routed = ly.block_sparse_moe.experts.routed_experts
        ep_row = mkb_layout.ep_row(routed)
        if restacked and ep_row is None:
            raise RuntimeError(f"TPU_MINIMAX_M3_MK_BACKBONE: layer {i} experts are not restacked")
        # RESTACK=0: the stacked groups go per layer (unstack); l0 only indexes the XLA / norm stacks
        if mega_moe.OP_ATTR in ly.__dict__:
            # TPU_MOE_TP_DENSE_STACK_NATIVE (EP per layer): tw / ts are read in the native stacks at the TP-dense row
            ka_stk = restacked or _ka_native(routed)
            kind, l0 = "ka", (int(mkb_layout.ka_row(routed)) if ka_stk else i - first)
            if not moe_tp_dense.active(routed):
                raise RuntimeError(f"TPU_MINIMAX_M3_MK_BACKBONE: Kernel A layer {i} has no TP-dense copy")
        else:
            kind, l0 = "ep", (int(ep_row) - moe_offset) if restacked else i - first
            if not restacked and moe_redundant.served_table(routed) is None:
                raise RuntimeError(f"TPU_MINIMAX_M3_MK_BACKBONE: EP layer {i} has no replica moves table")
        if sites and sites[-1].kind == "ep" and kind == "ka":
            raise RuntimeError("TPU_MINIMAX_M3_MK_BACKBONE: a Kernel A layer after an EP layer")
        offs = []
        for n in stack:
            mod = attn.o_proj if n in ("o_w", "o_s") else (
                ly.block_sparse_moe.shared_experts.gate_up_proj if n in ("w1", "s1")
                else ly.block_sparse_moe.shared_experts.down_proj)
            offs.append((n, int(_stack_row(mod, groups_of[n])) - l0))
        nxt = layers[i + 1] if i + 1 < len(layers) else ly
        noffs, nkeys = _norm_rows(ly, nxt, l0, "full")
        if noffs and any(norm_keys.setdefault(k, v) != v for k, v in nkeys.items()):
            raise RuntimeError("TPU_MINIMAX_M3_MK_BACKBONE: a norm group spans two norm_hoist stacks")
        sites.append(LayerSite(i, ly, kind, int(attn.scale_row0), l0, nxt, tuple(offs) + noffs + _kv_rows(attn, i, l0)))
    last = _segment_last(sites, envs.TPU_MINIMAX_M3_MK_BACKBONE_SEGMENTS)
    if last >= 0:
        sites = [s for s in sites if s.idx <= last]
        logger.warning("[mkb] TPU_MINIMAX_M3_MK_BACKBONE_SEGMENTS=%s: MKB layers %d..%d, the rest served",
                       envs.TPU_MINIMAX_M3_MK_BACKBONE_SEGMENTS, sites[0].idx, sites[-1].idx)
    plan = Plan(first=first, sites=sites, mesh=armed.mesh, axis=armed.mesh.axis_names[0], n=world,
                mode=mode(), stack=stack, aux=tuple(getattr(inner, "aux_hidden_state_layers", ()) or ()),
                norm_keys=norm_keys, last=last, stack_groups=stack_groups,
                ar_tab=_ar_tab(armed) if any(not mega_moe_kernel_rh(m) for m in moe_ar_map().values()) else (),
                rh_tab=_ar_tab(armed, 6) if any(mega_moe_kernel_rh(m) for m in moe_ar_map().values()) else ())
    if _SCOPE["spec"] is not None:
        plan.spec, plan.moe_offset = _SCOPE["spec"], moe_offset
    if envs.TPU_MINIMAX_M3_MK_PRECAST_SMALL:
        npc = persist_small_f32(list({id(m): m for s in sites for m in (s.layer, s.nxt)}.values()))
        logger.warning("[mkb] TPU_MINIMAX_M3_MK_PRECAST_SMALL: %d small operands precast to f32 at arm", npc)
    plan.prologue_op = _build_prologue_op(plan)
    plan.groups = _groups(sites, set(plan.aux), max(1, int(envs.TPU_MINIMAX_M3_MK_BACKBONE_NL)),
                          nl_ep=int(envs.TPU_MINIMAX_M3_MK_BACKBONE_NL_EP))
    for g in plan.groups:
        key = _group_key(plan, g, moe_offset)
        if key not in plan.ops:
            plan.ops[key] = _build_group_op(plan, g, moe_offset)
    logger.warning("[mkb] TPU_MINIMAX_M3_MK_BACKBONE=1 mode %s: layers %d..%d (%d Kernel A, %d EP) in %d calls %s, "
                   "%d compiled variants, stacks %s, decode T <= %d (T %% 8 == 0); armed in %.1f s", plan.mode, first,
                   len(layers) - 1, sum(s.kind == "ka" for s in sites), sum(s.kind == "ep" for s in sites),
                   len(plan.groups), [f"{g[0][0].idx}-{g[0][-1].idx}{'' if g[1] else '*'}" for g in plan.groups],
                   len(plan.ops), list(stack) or "-", MAX_TOKENS, time.perf_counter() - t0)
    return plan


def mega_moe_kernel_rh(mode: str) -> bool:
    """An rh form ("rh" = "rh_bf16@2", "rh_<bf16|i8|i8rs>[@parts]") of the Kernel A all-reduce."""
    from vllm_torchtpu.kernels.experimental.mega_moe import kernel as mk

    return mk.rh_form(mode) is not None


def moe_ar_map() -> dict:
    """TPU_MINIMAX_M3_MK_MOE_AR "T:mode,..." -> {padded T: mode}, mode full | ag (two-level) | rh (recursive
    halving bf16, 2 parts: the served RH bits) | rh_<bf16|i8|i8rs>[@parts]; unlisted T: flat (the served Kernel A
    form)."""
    out = {}
    for item in str(envs.TPU_MINIMAX_M3_MK_MOE_AR or "").split(","):
        if not item.strip():
            continue
        t, _, mode = item.strip().partition(":")
        try:
            ok = mode in ("full", "ag") or mega_moe_kernel_rh(mode)
        except ValueError:
            ok = False
        if not ok:
            raise ValueError(f"TPU_MINIMAX_M3_MK_MOE_AR={envs.TPU_MINIMAX_M3_MK_MOE_AR!r}: "
                             "T:full|ag|rh|rh_<bf16|i8|i8rs>[@parts],...")
        out[int(t)] = mode
    return out


def moe_ar_at(t: int, c: Any, h: int) -> tuple:
    """(mode, layout table) of a Kernel A / EP call's all-reduces at padded T, or (None, ()) for flat. rh forms come
    back normalized (mega_moe kernel rh_normalize: int8 modes on T % 64 != 0 run bf16, as served)."""
    from vllm_torchtpu.kernels.experimental.mega_moe import kernel as mk

    mode = moe_ar_map().get(int(t))
    if mode is None:
        return None, ()
    rh = mega_moe_kernel_rh(mode)
    tab = c.rh_tab if rh else c.ar_tab
    if not tab:
        raise RuntimeError(f"TPU_MINIMAX_M3_MK_MOE_AR {t}:{mode}: the served {'rh' if rh else 'hier'} all-reduce is "
                           "not armed (no layout table)")
    if rh:
        mode = mk.rh_normalize(mode, mk.padded_rows(int(t)), int(h), c.n)
    return mode, tab


def _ar_tab(armed: Any, at: int = 5) -> tuple:
    """A layout table of the served Pallas all-reduce (op_args 5: the two-level kernel's, 6: the RH kernel's), as
    nested tuples, or () when that kernel is not armed."""
    tab = armed.op_args[at] if len(armed.op_args) > at else None
    return () if tab is None else tuple(tuple(int(x) for x in row) for row in tab)


def _attn_refusal(attn: Any) -> str | None:
    from vllm_torchtpu.models.minimax_m3 import norm_hoist

    if getattr(attn, norm_hoist.QK_TABLE, None) is None:
        return "no q/k norm table (TPU_MINIMAX_M3_NORM_WEIGHT_HOIST)"
    if attn.scale_cache is None or attn.dcp_size != 2:
        return "not the int4 KV caches with DCP 2"
    if getattr(attn, "index_shards", 1) > 1:
        return "sharded index cache"
    return None


def _arm_attn(inner: Any, layers: list, armed: Any, n: int, t0: float) -> int:
    """TPU_MINIMAX_M3_MK_BACKBONE_MODE=attn (Tier A): every qualifying attention layer runs its attention chain
    (q/k norm + rope -> fp4 write -> indexer -> fused DCP attention -> o_proj) as one MKB call; everything else
    (input norms, qkv projections, Kernel A / the served MoE, the residual stream) stays served."""
    from vllm_torchtpu.layers.adapter import mkb_layout

    if attn_kind() in C32_KINDS:
        return _arm_attn_c32(inner, layers, armed, n, t0)
    reasons = {}
    sites, norm_keys = [], {}
    stack = tuple(nm for nm in ("o_w", "o_s") if mkb_layout.has(_XLA_STACK[nm]))
    if "o_s" in stack and mkb_layout.stack("oproj_s").dtype != torch.float32:
        stack = ()
    for i, ly in enumerate(layers):
        why = _attn_refusal(ly.self_attn)
        if why is not None:
            reasons[why] = reasons.get(why, 0) + 1
            continue
        attn = ly.self_attn
        offs = tuple((nm, int(mkb_layout.row(attn.o_proj, _XLA_STACK[nm])) - i) for nm in stack)
        noffs, nkeys = _norm_rows(ly, ly, i, "attn")
        if noffs and any(norm_keys.setdefault(k, v) != v for k, v in nkeys.items()):
            raise RuntimeError("TPU_MINIMAX_M3_MK_BACKBONE_MODE=attn: q/k tables span two norm_hoist stacks")
        sites.append(LayerSite(i, ly, "attn", int(attn.scale_row0), i, ly, offs + noffs + _kv_rows(attn, i, i)))
    if not sites or reasons:
        # one path per step: a partly armed backbone would mix the served and MKB attention in one trace
        raise RuntimeError(f"TPU_MINIMAX_M3_MK_BACKBONE_MODE=attn: layers not armable: {reasons}")
    plan = Plan(first=sites[0].idx, sites=sites, mesh=armed.mesh, axis=armed.mesh.axis_names[0], n=n, mode="attn",
                stack=stack, aux=tuple(getattr(inner, "aux_hidden_state_layers", ()) or ()), norm_keys=norm_keys)
    plan.prologue_op = _build_prologue_op(plan)
    for s in sites:
        key = _site_key(plan, s, 0)
        if key not in plan.ops:
            plan.ops[key] = _build_layer_op(plan, s, key, 0)
    plan.by_layer = {s.layer.self_attn.layer_id: s for s in sites}
    inner.__dict__[PLAN_ATTR] = plan
    prime_anchor_skip(plan.sites)
    logger.warning("[mkb] TPU_MINIMAX_M3_MK_BACKBONE=1 mode attn: attention of layers %d..%d as MKB calls (%d layer "
                   "ops, stacks %s), decode T <= %d (T %% 8 == 0); armed in %.1f s", sites[0].idx, sites[-1].idx,
                   len(plan.ops), list(stack) or "-", MAX_TOKENS, time.perf_counter() - t0)
    return len(sites)


SEGMENTS = ("all", "ka")


def _segment_last(sites: list, segments: str) -> int:
    """TPU_MINIMAX_M3_MK_BACKBONE_SEGMENTS: "all" (-1, every site) or "ka" (the last Kernel A site: the EP segment
    stays served, so MKB is bitwise to served; the served EP path is also faster than the MKB EP body)."""
    segments = (segments or "all").strip().lower()
    if segments not in SEGMENTS:
        raise RuntimeError(f"TPU_MINIMAX_M3_MK_BACKBONE_SEGMENTS={segments!r}: one of {SEGMENTS}")
    if segments == "all":
        return -1
    ka = [s.idx for s in sites if s.kind == "ka"]
    if not ka:
        raise RuntimeError("TPU_MINIMAX_M3_MK_BACKBONE_SEGMENTS=ka: no Kernel A layers")
    return -1 if ka[-1] == sites[-1].idx else ka[-1]


def _groups(sites: list, aux: set, nl_max: int, nl_ep: int = 0) -> list:
    """(sites, qkvn) per MKB call: up to nl_max consecutive layers of one segment, aligned to layer id % nl_max
    (so the scale-row pattern repeats: one compiled variant per segment), a group ending where an aux hidden state
    is read; a segment's last layer before the next segment runs alone with qkvn=False (the served front of the
    next layer follows, bitwise to served). nl_ep > 0 (TPU_MINIMAX_M3_MK_BACKBONE_NL_EP): EP segment groups hold up
    to nl_ep layers with no layer id alignment (fewer calls, one compiled variant per group), still ending at an aux
    layer and before the segment's last layer."""
    segs, out = [], []
    for s in sites:
        if segs and segs[-1][-1].kind == s.kind:
            segs[-1].append(s)
        else:
            segs.append([s])
    for k, seg in enumerate(segs):
        cur = []
        free = nl_ep > 0 and seg[0].kind == "ep"
        nl = nl_ep if free else nl_max
        for j, s in enumerate(seg):
            # a segment's last layer runs alone with qkvn=False: before the next segment (its served front) and
            # the model's last layer (the served final norm; no stand-in next layer, whose norm row would break
            # the group's consecutive stack rows)
            if j == len(seg) - 1:
                if cur:
                    out.append((tuple(cur), True))
                    cur = []
                out.append(((s,), False))
                continue
            cur.append(s)
            if len(cur) == nl or (not free and (s.idx + 1) % nl == 0) or (s.idx + 1) in aux:
                out.append((tuple(cur), True))
                cur = []
        if cur:
            out.append((tuple(cur), True))
    return out


def _group_key(plan: Plan, g: tuple, moe_offset: int) -> tuple:
    sites, qkvn = g
    k0 = _site_key(plan, sites[0], moe_offset)
    for s in sites[1:]:
        if s.offsets != sites[0].offsets:
            raise RuntimeError(f"TPU_MINIMAX_M3_MK_BACKBONE: layers {sites[0].idx}..{s.idx}: stack rows not "
                               "consecutive")
    return k0 + (tuple(s.row0 for s in sites), qkvn, sites[-1].layer is sites[-1].nxt)


def _build_group_op(plan: Plan, g: tuple, moe_offset: int):
    from vllm_torchtpu.kernels.experimental.mkb import layer as ly

    sites, qkvn = g
    c = dataclasses.replace(_site_cfg(plan, sites[0], moe_offset), row0s=tuple(s.row0 for s in sites), qkvn=qkvn)
    wide = c.moe_kind == ly.ATTN or not qkvn
    iq, ir = LAYER_FIXED.index("qkv"), LAYER_FIXED.index("res")

    def fake(*a):
        return (torch.empty_like(a[ir]) if wide else torch.empty_like(a[iq])), torch.empty_like(a[ir])

    return _jax_op(f"pallas::minimax_m3_mkb_{sites[0].kind}{len(sites)}_{len(plan.ops)}", plan.mesh,
                   group_body(c), GROUP_ARGS, group_specs(c), (P(c.axis), P(c.axis)), fake, list_names=GROUP_LISTS)




def _site_key(plan: Plan, s: LayerSite, moe_offset: int) -> tuple:
    from vllm_torchtpu.models.minimax_m3 import mega_moe

    if s.kind == "attn":
        return ("attn", s.row0, s.offsets)
    nxt_norm = s.nxt.input_layernorm
    statics = s.layer.__dict__.get("_mega_moe_statics")
    return (s.kind, plan.mode, s.row0, s.offsets, s.layer is s.nxt, float(nxt_norm.variance_epsilon),
            statics if s.kind == "ka" else None, moe_offset if s.kind == "ep" else 0,
            tuple(mega_moe.options()), tuple(sorted(moe_ar_map().items())))


# --------------------------------------------------------------------------------------------- the anchor op
def _anchor_operands(inner: Any, plan: Plan) -> list[torch.Tensor]:
    """Every tensor an MKB layer or its served counterpart reads from module state, once, in one canonical order:
    per MKB layer its parameters, buffers and caches; then the layout stacks; then the step buffers."""
    from vllm_torchtpu.layers.adapter import mkb_layout
    from vllm_torchtpu.models.minimax_m3 import norm_hoist

    seen, out = set(), []

    def add(t):
        if isinstance(t, torch.Tensor) and id(t) not in seen:
            seen.add(id(t))
            out.append(t)


    # buffers moved into a norm_hoist stack are no longer read: their stack is, below. Every such stack, not only
    # plan.norm_keys' (the stacks the MKB op reads; mode attn: just the q/k tables): the served norms around an attn
    # MKB call read the norm-weight stack, and left to its first read it lands after begin_step's prologue reads
    # (the step metadata) in the MKB trace but before them in the served trace (layer 0's input norm), so the
    # subgraph input lists differ and shape_variants refuses the bucket hand-over (NORM_STACK + c32split:
    # "inputs differ at input 1562 of 1567: int32 (32,) vs float32 (121, 6144)").
    # TPU_MINIMAX_M3_MK_BACKBONE_PLANS: every plan's layers, main plan first then the extra plans in spec order (the
    # same list in every trace, whichever plan the step runs); `seen` keeps each tensor at its first place
    plans = plans_of(inner)
    plans = plans if plans and plans[0] is plan else (plan,)
    sites = [s for p in plans for s in p.sites]
    stacked, stack_keys = set(), {k for p in plans for k in p.norm_keys.values()}
    norm = getattr(inner, "norm", None)
    mods = [m for s in sites for m in s.layer.modules()]
    mods += list(norm.modules()) if isinstance(norm, torch.nn.Module) else []
    for m in mods:
        for n, (key, _) in m.__dict__.get(norm_hoist._ROW, {}).items():
            stack_keys.add(key)
            if m._buffers.get(n) is not None:
                stacked.add(id(m._buffers[n]))
    # TPU_MINIMAX_M3_MK_BACKBONE_ANCHOR_SKIP: per-layer parameters / buffers (by name, fnmatch) that no trace of the
    # model reads stay out of the anchor, so they are no graph input at all (each input is one PJRT argument per
    # call). Every trace builds the same list. A skipped tensor some trace does read becomes an input at its first
    # use in that trace only: the input lists differ and shape_variants raises at warmup (never a wrong program).
    skip = _anchor_skip_names(sites)
    dedup = envs.TPU_MINIMAX_M3_MK_ANCHOR_DEDUP
    for s in sites:
        ly, attn = s.layer, s.layer.self_attn
        unread_id = id(_router_f32_unread(ly)) if dedup else id(None)
        for n, t in ly.named_parameters():
            if n not in skip and id(t) != unread_id:
                add(t)
        for n, t in ly.named_buffers():
            if id(t) not in stacked and n not in skip:
                add(t)
        add(attn.kv_cache.kv_cache)
        add(attn.index_cache.kv_cache)
        add(attn.scale_cache.kv_cache)
    if plan.attn_kind == "dcp4" and envs.TPU_MINIMAX_M3_MK_BACKBONE_KV_STACK:
        # KV_STACK layer rows of every decoder layer (the served layers before the plan's too): the head-parallel
        # prefill path reads a layer's row ahead of the step metadata the decode path reads first, so left to their
        # first use the decode and prefill traces' input lists differ (shape_variants refuses the hand-over)
        for ly in inner.layers:
            add(getattr(getattr(ly, "self_attn", None), "kv_stack_layer_t", None))
    for g in sorted(mkb_layout._STACKS):
        add(mkb_layout._STACKS[g])
    # MODE=ws TPU_MINIMAX_M3_MK_WS_R3_STACKS: the WS op's [R, 1, N] f32 small-stack copies (a trace without the WS op
    # never reads them: unanchored, its subgraph inputs differ from the WS trace's of the same compile range)
    from vllm_torchtpu.models.minimax_m3 import mkb_ws

    for t in mkb_ws.r3_stacks():
        add(t)
    for k in sorted(stack_keys):
        add(norm_hoist._STACKS[k])
    # step buffers the served Kernel A / MoE path reads and the MKB path may not (or reads elsewhere)
    from vllm.distributed import get_tp_group

    from vllm_torchtpu.distributed import pallas_all_reduce
    from vllm_torchtpu.layers.adapter import token_padding

    add(pallas_all_reduce.armed_rank(get_tp_group().ranks))
    state = token_padding._padding_state
    if isinstance(state, token_padding.TokenPaddingState):
        add(state.local_padding_mask)
    return out


def norm_hoist_stacks() -> list:
    """The norm_hoist stacks (a hoisted norm weight / q-k table row is a view of one)."""
    from vllm_torchtpu.models.minimax_m3 import norm_hoist

    return list(norm_hoist._STACKS.values())


def anchor_skip_patterns() -> tuple[str, ...]:
    """TPU_MINIMAX_M3_MK_BACKBONE_ANCHOR_SKIP as fnmatch patterns (empty: anchor everything).

    Separators: ',' or '+' ('+' lets the list live inside a comma-separated EXTRA_SERVER_ENV)."""
    import re

    raw = envs.TPU_MINIMAX_M3_MK_BACKBONE_ANCHOR_SKIP
    return tuple(p.strip() for p in re.split(r"[,+]", raw) if p.strip())


def _skipped(name: str, patterns: tuple[str, ...]) -> bool:
    import fnmatch

    return any(fnmatch.fnmatchcase(name, p) for p in patterns)


# ANCHOR_SKIP patterns -> the per-layer parameter / buffer names they match. Filled outside the trace (arm, or the
# first eager call): fnmatch builds its regex with object() / re, which Dynamo cannot trace, so the traced anchor only
# tests membership in this frozenset.
_ANCHOR_SKIP_NAMES: dict[tuple[str, ...], frozenset] = {}


def prime_anchor_skip(sites) -> frozenset:
    """The names the ANCHOR_SKIP patterns match among the sites' layers' parameters and buffers (cached per pattern
    tuple). Call outside torch.compile (arm)."""
    pats = anchor_skip_patterns()
    if not pats:
        return frozenset()
    names = frozenset(n for s in sites for n, _ in (*s.layer.named_parameters(), *s.layer.named_buffers())
                      if _skipped(n, pats))
    _ANCHOR_SKIP_NAMES[pats] = _ANCHOR_SKIP_NAMES.get(pats, frozenset()) | names
    return _ANCHOR_SKIP_NAMES[pats]


def _anchor_skip_names(sites) -> frozenset:
    pats = anchor_skip_patterns()
    if not pats:
        return frozenset()
    got = _ANCHOR_SKIP_NAMES.get(pats)
    if got is None:
        if torch.compiler.is_compiling():
            raise RuntimeError("TPU_MINIMAX_M3_MK_BACKBONE_ANCHOR_SKIP: patterns not primed at arm (prime_anchor_skip)")
        got = prime_anchor_skip(sites)
    return got


# torch op schemas take at most 64 arguments: the anchor is one op per chunk of operands
ANCHOR_CHUNK = 60


def _anchor_chunks(ts: list) -> list[list]:
    return [ts[i:i + ANCHOR_CHUNK] for i in range(0, len(ts), ANCHOR_CHUNK)]


def _anchor_key(chunk: list) -> tuple:
    return ("anchor", tuple(t.dim() == 0 for t in chunk))


def prebuild_anchor(inner: Any) -> None:
    """Build the anchor jax_ops for the current operand list (after the KV caches are bound: the caches are
    operands). Called from the runner after KV init."""
    plan = plan_of(inner)
    if plan is None:
        return

    def body(*args):
        del args
        return jnp.zeros((1,), I32)

    if plan.ep_by_attn:
        from vllm_torchtpu.models.minimax_m3 import mkb_c32_ep

        if miss := mkb_c32_ep.unanchored(inner, plan, _anchor_operands(inner, plan)):
            raise RuntimeError(f"TPU_MINIMAX_M3_MK_BACKBONE_C32_EP: operands not in the anchor: {miss}")
    if plan.attn_kind == "dcp4":  # every module-state operand of the group ops is first read in the anchor
        from vllm_torchtpu.models.minimax_m3 import mkb_c48, mkb_wsd

        ids = {id(t) for t in _anchor_operands(inner, plan)}
        stack_ids = {id(t) for t in norm_hoist_stacks()}
        opnds = mkb_wsd.operands_of(inner, plan) if plan.mode == "ws" else mkb_c48.operands_of(plan)
        miss = [i for i, t in enumerate(opnds)
                if id(t) not in ids and not (t._base is not None and id(t._base) in stack_ids)]
        if miss:
            raise RuntimeError(f"ATTN_KIND=dcp4: {len(miss)} group-op operands not in the anchor (first {miss[:5]})")
    for chunk in _anchor_chunks(_anchor_operands(inner, plan)):
        key = _anchor_key(chunk)
        if key in plan.ops:
            continue
        names = tuple(f"a{i}" for i in range(len(chunk)))
        specs = tuple(_spec(plan.axis, t) for t in chunk)
        plan.ops[key] = _jax_op(f"pallas::minimax_m3_mkb_anchor_{len(plan.ops)}", plan.mesh, body, names, specs,
                                P(), lambda *a: torch.zeros((1,), dtype=torch.int32, device=a[0].device))


def anchor(inner: Any, positions: torch.Tensor) -> torch.Tensor:
    """positions, after every anchored tensor's first use (values unchanged; the chunks in canonical order).
    Before the KV caches are bound (the profile run) there is no anchor op yet: positions unchanged."""
    plan = plan_of(inner)
    chunks = _anchor_chunks(_anchor_operands(inner, plan))
    ops = [plan.ops.get(_anchor_key(c)) for c in chunks]
    if not chunks or any(op is None for op in ops):
        return positions
    z = None
    for op, c in zip(ops, chunks):
        r = op(*c)
        z = r if z is None else z + r
    return positions + z.to(positions.dtype)[0] * 0


# ------------------------------------------------------------------------------------------- the prologue op
def _prologue_fn(dcp: int, topk: int, decode_rows: int):
    from vllm_torchtpu.kernels.experimental.mkb import prologue
    from vllm_torchtpu.kernels.experimental.mkb.layer_adapter import write_plan

    def fn(seq_lens, block_tables, query_start_loc, request_distribution, positions, dcp_rank, cos_sin_cache,
           is_padding, kv0, idx0):
        # a compile range's buckets need not be whole 8-row tiles (T4 at c16): pad to the next tile, the extra rows
        # past query_start_loc[-1] are invalid (and Kernel A padding rows)
        t = -(-positions.shape[0] // 8) * 8
        positions = jnp.pad(positions, (0, t - positions.shape[0]))
        if is_padding.shape[0] < t:
            is_padding = jnp.pad(is_padding, (0, t - is_padding.shape[0]), constant_values=True)
        if kv0.ndim == 5:  # KV_STACK: one layer's value for the statics (shapes only; the slices are dead)
            kv0, idx0 = kv0[0], idx0[0]
        meta = prologue.StepMeta(seq_lens=seq_lens, block_tables=block_tables, query_start_loc=query_start_loc,
                                 request_distribution=request_distribution, positions=positions.astype(I32),
                                 dcp_rank=dcp_rank, cos_sin_cache=cos_sin_cache, is_padding=is_padding)
        plan = prologue.prologue(meta, T=t, cfg=prologue.PrologueCfg(kv_cache=kv0, index_cache=idx0, dcp=dcp,
                                                                      topk=topk, decode_rows=decode_rows))
        if plan.attn_table.shape != plan.table.shape:
            raise NotImplementedError("mkb: one table for the indexer and the fused call")
        wpl = write_plan(plan, kv0.shape[0], seq_lens.shape[0])
        smem = (*wpl["tables"], plan.work, plan.tile_info, plan.seq_pages, plan.nwork, plan.col, plan.sp)
        return (*smem, plan.cos_sin, plan.table, plan.words, plan.attn_pos,
                plan.ka_valid.astype(F32).reshape(t, 1), wpl["pages"], wpl["slots"],
                jnp.zeros((plan.q_pad,), I32), jnp.zeros((plan.max_tiles,), I32),
                # the indexer group width (DECODE_OPT pages<N>) as a shape, so the layer ops build the same stage
                jnp.zeros((plan.pages_per_step,), I32))

    return fn


def _at_tmax(shapes):
    """The step shapes with T = MAX_TOKENS (every prologue output's size is monotone in T)."""
    shapes = list(shapes)
    i = META_IN.index("positions")
    shapes[i] = jax.ShapeDtypeStruct((pad_tokens(),), shapes[i].dtype)
    return shapes


def prologue_padded(raw):
    """The prologue with every output padded on dim 0 to its size at T = MAX_TOKENS: static shapes, so the op's
    fake never reads the symbolic T (a T-dependent fake specializes the compile range's trace). The layer op
    slices back to this step's sizes."""
    def fn(*args):
        res = raw(*args)
        mx = jax.eval_shape(raw, *_at_tmax(jax.ShapeDtypeStruct(a.shape, a.dtype) for a in args))
        return tuple(jnp.pad(r, ((0, m.shape[0] - r.shape[0]),) + ((0, 0),) * (r.ndim - 1)) for r, m in zip(res, mx))
    return fn


def _build_prologue_op(plan: Plan):
    a0 = plan.sites[0].layer.self_attn
    _, topk, _, _ = a0.msa_config
    raw = _prologue_fn(int(a0.dcp_size), int(topk), int(a0.decode_rows))
    fn = prologue_padded(raw)
    specs = tuple(P(plan.axis) for _ in META_IN)
    out = tuple(P(plan.axis) for _ in PLAN_OUT)
    ipos, ipad = META_IN.index("positions"), META_IN.index("is_padding")

    def fake(*args):
        # positions / is_padding may be T-sized (symbolic): never read their sizes (only T <= MAX_TOKENS matters)
        shapes = [jax.ShapeDtypeStruct((pad_tokens(),) if i in (ipos, ipad) else tuple(int(d) for d in a.shape),
                                       _jdt(a.dtype)) for i, a in enumerate(args)]
        res = jax.eval_shape(raw, *_at_tmax(shapes))
        return tuple(torch.empty(r.shape, dtype=_tdt(r.dtype), device=args[0].device) for r in res)

    return _jax_op("pallas::minimax_m3_mkb_prologue", plan.mesh, fn, META_IN, specs, out, fake)


def _jdt(dt: torch.dtype):
    return jnp.dtype(str(dt).replace("torch.", ""))


def _tdt(dt) -> torch.dtype:
    return getattr(torch, jnp.dtype(dt).name)


# ---------------------------------------------------------------------------------------------- the layer op
def _layer_names(plan: Plan, s: LayerSite):
    from vllm_torchtpu.kernels.experimental.mkb import layer as ly

    moe = ly.ATTN if plan.mode == "attn" else (None if s.kind == "ka" else "ep")
    stack = tuple(n for n, _ in s.offsets) if plan.mode == "full" else tuple(
        n for n, _ in s.offsets if n in ("o_w", "o_s", "qk_tab", "kv", "idx", "sc"))
    unstack = () if moe == ly.ATTN or _restacked() else (ly.STACKED if moe is None else ly.EP_STACKED)
    if moe is None and unstack and _ka_native(s.layer.block_sparse_moe.experts.routed_experts):
        unstack = ()  # TPU_MOE_TP_DENSE_STACK_NATIVE: tw / ts stay the [L, ...] stacks (read at l0 = the TP-dense row)
    per, stk = ly.operand_groups(moe, stack, unstack)
    return moe, stack, per, stk


def _ka_native(routed: Any) -> bool:
    """The layer's TP-dense copy is a row of the stack-native ka_tw / ka_ts stacks (TPU_MOE_TP_DENSE_STACK_NATIVE)."""
    from vllm_torchtpu.layers.adapter import mkb_layout

    return mkb_layout.is_native(mkb_layout.KA_GROUPS[0]) and mkb_layout.ka_row(routed) is not None


def _restacked() -> bool:
    """The restacked layout exists (mkb_layout armed); TPU_MINIMAX_M3_MK_BACKBONE_RESTACK=0: the served per-layer
    layout, each layer's own expert / TP-dense / router tensors go per layer (layers_call unstack=)."""
    from vllm_torchtpu.layers.adapter import mkb_layout

    return mkb_layout.has(mkb_layout.EP_GROUPS[0])


@dataclasses.dataclass(frozen=True)
class SiteCfg:
    """The statics of one layer op (everything else comes from the operands' shapes)."""

    kind: str  # "ka" / "ep"
    moe_kind: Any  # None (Kernel A), "ep", layer.ATTN
    row0: int
    axis: str
    n: int
    hq: int
    d: int
    dcp: int
    sm_scale: float
    topk: int
    from_scores: tuple  # sorted items of the fused call's from_scores dict
    stack: tuple
    per_names: tuple
    stk_names: tuple
    offsets: tuple
    qkvn_eps: float
    opts: frozenset
    topk_e: int
    routed_scale: float
    eps: float
    plus_one: bool
    plus_one2: bool
    moe_offset: int
    interpret: bool = False
    decode_rows: int = 8  # 1 + speculative tokens (the prologue's decode-step check)
    row0s: tuple = ()  # one static scale row0 per layer of the call (nl = len); () = (row0,)
    unstack: tuple = ()  # STACKED / EP_STACKED names passed per layer (RESTACK=0)
    qkvn: bool = True  # False: the call returns (MoE output, residual) for a served front / the final norm
    ar_tab: tuple = ()  # MK_MOE_AR full|ag: Plan.ar_tab (the served hier all-reduce layout table), () = flat only
    rh_tab: tuple = ()  # MK_MOE_AR rh*: Plan.rh_tab
    cands: bool = False  # TPU_MINIMAX_M3_MK_BACKBONE_C4_CANDS: the fused attention in the served candidates form


def _nl(c: SiteCfg) -> int:
    return len(c.row0s) or 1


def _site_cfg(plan: Plan, s: LayerSite, moe_offset: int) -> SiteCfg:
    attn = s.layer.self_attn
    sm_scale, topk, init_blocks, local_blocks = attn.msa_config
    from_scores = dict(init_blocks=int(init_blocks), local_blocks=int(local_blocks),
                       depth=int(envs.TPU_MINIMAX_M3_DCP_CANDIDATES_SLOTS))
    moe_kind, stack, per_names, stk_names = _layer_names(plan, s)
    statics = s.layer.__dict__.get("_mega_moe_statics")
    moe = getattr(s.layer, "block_sparse_moe", None)
    routed = moe.experts.routed_experts if moe is not None else dataclasses.make_dataclass(
        "_NoMoe", [("top_k", int, 0), ("routed_scaling_factor", float, 1.0)])()
    return SiteCfg(
        kind=s.kind, moe_kind=moe_kind, row0=s.row0, axis=plan.axis, n=plan.n, hq=int(attn.num_heads),
        d=int(attn.head_dim), dcp=int(attn.dcp_size), sm_scale=float(sm_scale), topk=int(topk),
        from_scores=tuple(sorted(from_scores.items())), stack=stack, per_names=per_names, stk_names=stk_names,
        offsets=s.offsets, qkvn_eps=float(s.nxt.input_layernorm.variance_epsilon),
        opts=frozenset(statics[-1]) if statics else frozenset(),
        topk_e=int(routed.top_k if hasattr(routed, "top_k") else 4),
        routed_scale=float(routed.routed_scaling_factor),
        eps=float(s.layer.post_attention_layernorm.variance_epsilon),
        plus_one=bool(statics[0]) if statics else False,
        plus_one2=getattr(s.nxt.input_layernorm, "_hoisted_weight_f32", None) is None,
        moe_offset=int(moe_offset), decode_rows=int(attn.decode_rows),
        unstack=tuple(x for x in per_names if x in ("tw", "ts") or x.startswith("ep_")),
        ar_tab=plan.ar_tab if s.kind in ("ka", "ep") else (), rh_tab=plan.rh_tab if s.kind in ("ka", "ep") else (),
        cands=bool(envs.TPU_MINIMAX_M3_MK_BACKBONE_C4_CANDS))


LAYER_FIXED = SMEM_NAMES + ("l0", "qkv", "res", "cos_sin", "table", "words", "pos", "mask", "sl", "bt", "cu", "dr",
                            "hadamard", "pages", "slots", "q_pad", "max_tiles", "idx_pps")


# The op's schema: the fixed operands, then the per-layer operands of every layer as ONE Tensor[] argument and the
# stacks as another (a torch op schema takes at most 64 arguments; nl = 4 has ~100 operands).
GROUP_LISTS = ("pers", "stks")
GROUP_ARGS = LAYER_FIXED + GROUP_LISTS


def group_specs(c: SiteCfg) -> tuple:
    return tuple(P() if nm == "l0" else P(c.axis) for nm in LAYER_FIXED) + (P(c.axis), P(c.axis))


def group_body(c: SiteCfg):
    """layer_body(c) taking (fixed..., per-layer list, stack list)."""
    inner = layer_body(c)

    def body(*args):
        *fixed, pers, stks = args
        return inner(*fixed, *pers, *stks)

    return body


def layer_arg_names(c: SiteCfg) -> tuple:
    return (LAYER_FIXED + tuple(f"p{i}_{x}" for i in range(_nl(c)) for x in c.per_names)
            + tuple(f"s_{x}" for x in c.stk_names))


_LOGGED: set = set()


def _log_avals(c: SiteCfg, args) -> None:
    """Trace time only: one line per op variant and step size with every operand's per-rank aval, for diffing a
    boot's real geometry against the pre-gate AOT list (ws6/aotgate)."""
    key = (c.kind, c.row0s if hasattr(c, "row0s") else c.row0, tuple(tuple(a.shape) for a in args))
    if key in _LOGGED:
        return
    _LOGGED.add(key)
    logger.warning("[mkb-avals] %s row0 %s: %s", c.kind, getattr(c, "row0s", None) or c.row0,
                   " ".join(f"{list(a.shape)}{a.dtype}" for a in args))


def layer_body(c: SiteCfg):
    """The per-rank JAX body of one layer op: layer_arg_names(c) operands -> (next qkv, residual) (Tier A:
    (o_proj partial, residual))."""
    from vllm_torchtpu.kernels.experimental.mkb import (
        attn_stage,
        ep_layer,
        indexer_loop,
    )
    from vllm_torchtpu.kernels import stacked as stacked_ops
    from vllm_torchtpu.kernels.experimental.mkb import layer as ly
    from vllm_torchtpu.kernels.experimental.mkb.layer_adapter import _s_table
    from vllm_torchtpu.models.minimax_m3.kernels import (
        msa_fp4,
        msa_write,
    )
    from vllm_torchtpu.models.minimax_m3.kernels import qk_norm_rope as qnr

    offsets = dict(c.offsets)

    def body(*args):
        _log_avals(c, args)
        it = iter(args)
        smem = {nm: next(it) for nm in SMEM_NAMES}
        l0 = next(it)
        qkv, res, cos_sin, table, words, pos, mask = (next(it) for _ in range(7))
        sl, bt, cu, dr, hadamard, pages, slots, q_pad, max_tiles, idx_pps = (next(it) for _ in range(10))
        nl = _nl(c)
        row0s = c.row0s or (c.row0,)
        pers = [{nm: next(it) for nm in c.per_names} for _ in range(nl)]
        stk = {nm: next(it) for nm in c.stk_names}
        t_real, nq = qkv.shape
        t = -(-t_real // 8) * 8  # the prologue's whole 8-row tiles (padded rows invalid); outputs sliced back
        if t != t_real:
            qkv = jnp.pad(qkv, ((0, t - t_real), (0, 0)))
            res = jnp.pad(res, ((0, t - t_real), (0, 0)))
        # the prologue op pads its outputs to T = MAX_TOKENS sizes: back to this step's
        def cache(pl_, nm):  # a layer's cache (KV_STACK: its abstract per-layer value, the stack row is in-kernel)
            return pl_[nm] if nm in pl_ else stacked_ops.layer_view(stk[nm])
        kv0, idx0 = cache(pers[0], "kv"), cache(pers[0], "idx")
        real = dict(zip(PLAN_OUT, jax.eval_shape(_prologue_fn(c.dcp, c.topk, c.decode_rows), *(
            jax.ShapeDtypeStruct(sh, dt) for sh, dt in (
                (sl.shape, sl.dtype), (bt.shape, bt.dtype), (cu.shape, cu.dtype), ((3,), I32), ((t,), I32),
                (dr.shape, dr.dtype), ((1, cos_sin.shape[1]), cos_sin.dtype), ((t,), jnp.bool_),
                (kv0.shape, kv0.dtype), (idx0.shape, idx0.dtype))))))
        cut = lambda nm, x: x[:real[nm].shape[0]]  # noqa: E731
        smem = {nm: cut(nm, v) for nm, v in smem.items()}
        cos_sin, table, words, pos, mask = (cut(nm, v) for nm, v in (
            ("cos_sin", cos_sin), ("table", table), ("words", words), ("pos", pos), ("mask", mask)))
        pages, slots, q_pad, max_tiles = (cut(nm, v) for nm, v in (
            ("pages", pages), ("slots", slots), ("q_pad", q_pad), ("max_tiles", max_tiles)))
        h = res.shape[1]
        nq_out = nq if c.qkvn else 0
        # norm stacks (TPU_MINIMAX_M3_NORM_STACK): already f32 with the Gemma +1 folded; no in-op cast (a cast of a
        # stack would copy it)
        assert not ("norm_w" in stk and c.plus_one) and not ("nw2" in stk and c.plus_one2), "norm stack needs hoist"
        if "ep_bias" in stk:
            stk["ep_bias"] = stk["ep_bias"].astype(F32).reshape(stk["ep_bias"].shape[0], 1, -1)
        for per in pers:
            _cast_small(per, h, c)
            if "ep_bias" in per:  # unstacked: the layer's bias as the (1, E) f32 row the kernel DMAs
                per["ep_bias"] = per["ep_bias"].reshape(1, -1).astype(F32)
        per = pers[0]
        pps = bt.shape[0] // sl.shape[0]
        max_runs = smem["run_page"].shape[0]
        k0 = jnp.zeros((ly.write_rows(t), 1, c.d), BF16)
        wps, fps, cands = [], [], ()
        for pl_, r0 in zip(pers, row0s):
            kv_l, idx_l, sc_l = (cache(pl_, nm) for nm in ("kv", "idx", "sc"))
            wps.append(msa_write.write_fp4_runs(kv_l, idx_l, sc_l, r0, k0, k0, k0[:, 0], pages,
                                                slots, max_runs=max_runs, parts=True))
            # c.cands: the served c4 candidates form (candidates stage + fused call on candidates), else "cs"
            fp, cands = ly.fused_parts_for(
                dr, kv_l, msa_fp4.with_row0(sc_l, r0), sl, bt, cu, hadamard, t=t, hq=c.hq, d=c.d,
                axis=attn_stage.dcp_partner(c.axis), dcp=c.dcp, sm_scale=c.sm_scale, topk=c.topk,
                from_scores=dict(c.from_scores), cands=c.cands, interpret=c.interpret)
            fps.append(fp)
        idx = cache(per, "idx")
        isc, idx_opts = indexer_loop.stage_config(idx.shape, idx.dtype, table.shape, table.dtype,
                                                  idx_pps.shape[0])
        w1 = per["w1"] if "w1" in per else stk.get("w1")

        def grp(nm):  # a STACKED / EP_STACKED group's one-layer view (stacked: drop the leading L)
            return per[nm] if nm in per else stk[nm][0]
        moe, kp, extra_smem = None, None, []
        # Kernel A / EP: both in-kernel all-reduces flat (the served Kernel A form), two-level or RH (MK_MOE_AR)
        mhier, mtab = (None, ()) if c.moe_kind == ly.ATTN else moe_ar_at(t, c, h)
        if mhier:
            extra_smem = [jnp.asarray(mtab, I32)]
        if c.moe_kind == ly.ATTN:
            moe = ly.ATTN
        elif c.moe_kind == "ep":
            e = int(grp("ep_gate").shape[0])
            moe = ep_layer.ep_stage(n=c.n, t=t, h=h, f=int(grp("ep_w2").shape[-2]), e=e, is2=int(w1.shape[-1]),
                                    num_experts=e, local=e // c.n, groups=int(grp("ep_w13").shape[0]),
                                    num_moves=grp("ep_rx_moves").shape[-1] // 2, rank_axis=c.axis, nq=nq_out,
                                    qkvn_eps=c.qkvn_eps, topk=c.topk_e, routed_scale=c.routed_scale, eps=c.eps,
                                    gate_dtype=grp("ep_gate").dtype, moe_offset=c.moe_offset,
                                    scale_pairs=grp("ep_s13").dtype == jnp.int32,  # MOE_REQUANTIZE_SCALE_DTYPE=bfloat16
                                    interpret=c.interpret, hier=mhier)
        else:
            kp = _ka_parts(n=c.n, t=t, h=h, gate_w=per["gate_w"], w1=w1, tw=grp("tw"), ts=grp("ts"), nq=nq_out,
                           qkvn_eps=c.qkvn_eps, topk=c.topk_e, routed_scale=c.routed_scale, eps=c.eps, opts=c.opts,
                           axis=c.axis, interpret=c.interpret, hier=mhier)
        geom = ly.LayerGeom(t=t, h=h, nq_heads=c.hq, d=c.d, rotary=cos_sin.shape[1], nq=nq, q_pad=q_pad.shape[0],
                            max_tiles=max_tiles.shape[0], pages_per_seq=pps, max_runs=max_runs, e=mk_e(per, stk),
                            is2=int(w1.shape[-1]) if w1 is not None else 0, moe_hier=mhier or "",
                            idx_opts=idx_opts, cands=cands)
        me = jax.lax.axis_index(c.axis).reshape(1).astype(I32) if c.interpret else None
        call = ly.layers_call(geom, nl, write_parts=wps, fused_parts=fps, ka_parts=kp, idx_scratch=isc,
                              interpret=c.interpret, me=me, moe=moe, stack=c.stack,
                              stack_offset={nm: offsets[nm] for nm in c.stack}, qkvn=c.qkvn, unstack=c.unstack)
        partner, factors = (jnp.asarray(m, BF16) for m in qnr._rope_matrices(c.d, cos_sin.shape[1]))
        shared = dict(qkv=qkv, res=res, cos_sin=cos_sin, partner=partner, factors=factors, table=table,
                      words=words, pos=pos, mask=mask, s_table=_s_table(c.interpret))
        q2, r2 = call(*[smem[nm] for nm in SMEM_NAMES], l0, *extra_smem, *[shared[nm] for nm in ly.SHARED],
                      *[pl_[nm] for pl_ in pers for nm in c.per_names], *[stk[nm] for nm in c.stk_names])
        return q2[:t_real], r2[:t_real]

    return body


F32_COPY = "_mkb_f32_"  # TPU_MINIMAX_M3_MK_PRECAST_SMALL: f32 copy buffer prefix on the owning module


def _small_f32_targets(ly: Any) -> list:
    """(module, attribute) of one decoder layer's small operands the MKB call casts to f32 (_cast_small)."""
    attn = ly.self_attn
    out = [(attn.o_proj, "weight_scale"), (attn.qkv_proj, "weight_scale")]
    moe = getattr(ly, "block_sparse_moe", None)
    if moe is not None:
        sh = moe.shared_experts
        out += [(sh.gate_up_proj, "weight_scale"), (sh.down_proj, "weight_scale"), (moe, "e_score_correction_bias")]
    return out


def persist_small_f32(layers: list) -> int:
    """TPU_MINIMAX_M3_MK_PRECAST_SMALL: register an exact f32 copy of each small bf16 operand (non-persistent buffer on
    the owning module; the anchor list reads it in every trace, as the f32 shared-scale copies at c32). Returns the
    count."""
    n = 0
    for ly in layers:
        for mod, nm in _small_f32_targets(ly):
            t = getattr(mod, nm, None)
            if not isinstance(t, torch.Tensor) or t.dtype == torch.float32 or (F32_COPY + nm) in mod._buffers:
                continue
            if nm == "weight_scale" and mod.__dict__.get(SMALL_ROWS):  # read from its SMALL_STACKS row
                continue
            mod.register_buffer(F32_COPY + nm, t.detach().to(torch.float32), persistent=False)
            n += 1
    return n


# TPU_MINIMAX_M3_MK_SMALL_STACKS: mkb name -> the f32 [L, N] MKB-only stack of the module's weight_scale
SMALL_STACKS = {"o_s": "oproj_s", "s1": "sh_gu_s", "s2": "sh_dn_s"}
SMALL_ROWS = "_mkb_small_rows"  # module attribute: {stack group: row} of a SMALL_STACKS copy


def _small_holder(ly: Any, nm: str) -> Any:
    if nm == "o_s":
        return ly.self_attn.o_proj
    sh = ly.block_sparse_moe.shared_experts
    return sh.gate_up_proj if nm == "s1" else sh.down_proj


def build_small_stacks(mkb_layers: list) -> int:
    """TPU_MINIMAX_M3_MK_SMALL_STACKS: stack the MKB layers' o_proj / shared gate_up / shared down weight scales as
    exact f32 MKB-only copies (row r = mkb_layers[r]; the modules keep their bf16 scales for the served path) and
    record each module's row (SMALL_ROWS). The program reads o_s / s1 / s2 at the layer row of these stacks (the
    _XLA_STACK names, [L, N] vector form) instead of one per-layer operand each, and persist_small_f32 skips their
    per-layer copies: 3 x len(mkb_layers) fewer anchor operands, same f32 values. Returns the stacks built."""
    from vllm_torchtpu.layers.adapter import mkb_layout

    n = 0
    for nm, g in SMALL_STACKS.items():
        if mkb_layout.has(g):  # an earlier arm (or XLA_STACKS, refused with this flag) built it
            continue
        mods = [_small_holder(ly, nm) for ly in mkb_layers]
        mkb_layout.restack(g, [(m, "weight_scale") for m in mods], copy=True, cast=torch.float32)
        for r, m in enumerate(mods):
            m.__dict__.setdefault(SMALL_ROWS, {})[g] = r
        n += 1
    return n


# TPU_MINIMAX_M3_MK_PLANS_STACKS(_WEIGHTS): the weights an extra full plan reads from the ws plan's MKB-only copies (XLA_STACKS
# oproj / shared under MODE=ws, the modules' own bf16 / fp8 tensors stacked), and the f32 [L, N] scale copies built for
# it (the ws copies keep the modules' scale dtype; Kernel A / the MKB layer read f32 scale stacks)
PLAN_WEIGHT_STACKS = ("o_w", "w1", "w2")
PLAN_SCALE_STACKS = {"o_s": "pl_oproj_s", "s1": "pl_sh_gu_s", "s2": "pl_sh_dn_s"}


def _linear_holder(ly: Any, nm: str) -> Any:
    """The linear module behind an _XLA_STACK name (o_* o_proj, *1 shared gate_up, *2 shared down)."""
    if nm in ("o_w", "o_s"):
        return ly.self_attn.o_proj
    sh = ly.block_sparse_moe.shared_experts
    return sh.gate_up_proj if nm in ("w1", "s1") else sh.down_proj


def build_plan_stacks(mkb_layers: list, weights: bool | None = None) -> tuple:
    """TPU_MINIMAX_M3_MK_PLANS_STACKS, an extra full plan's stacks: ((mkb name, group), ...) in _XLA_STACK order. Each
    scale gets an exact f32 MKB-only copy (row r = mkb_layers[r], the modules keep their scales). With `weights`
    (default TPU_MINIMAX_M3_MK_PLANS_STACKS_WEIGHTS) a weight also goes in when every MKB layer has a row in the ws copy
    of its group (same tensor values: the copy stacks the module's own weight). Nothing is moved: the served XLA
    readers and the ws program see the same tensors as before."""
    from vllm_torchtpu.layers.adapter import mkb_layout

    if weights is None:
        weights = envs.TPU_MINIMAX_M3_MK_PLANS_STACKS_WEIGHTS
    out = {}
    for nm in PLAN_WEIGHT_STACKS if weights else ():
        g = _XLA_STACK[nm]
        if not mkb_layout.has(g):
            continue
        st = mkb_layout.stack(g)
        mods = [_linear_holder(ly, nm) for ly in mkb_layers]
        if all(mkb_layout.copy_row(m, g) is not None and tuple(st.shape[1:]) == tuple(m.weight.shape)
               and st.dtype == m.weight.dtype for m in mods):
            out[nm] = g
    for nm, g in PLAN_SCALE_STACKS.items():
        if not mkb_layout.has(g):
            mods = [_linear_holder(ly, nm) for ly in mkb_layers]
            mkb_layout.restack(g, [(m, "weight_scale") for m in mods], copy=True, cast=torch.float32)
        out[nm] = g
    stacks = tuple((nm, out[nm]) for nm in _XLA_STACK if nm in out)
    logger.warning("[mkb] TPU_MINIMAX_M3_MK_PLANS_STACKS: extra plan stacks %s", dict(stacks))
    return stacks


def share_experts_start(mkb_layers: list) -> int:
    """TPU_MINIMAX_M3_MK_ANCHOR_DEDUP: register the first MoE layer's routed-expert ``_experts_start`` (rank *
    slots_total, an int32 scalar) on every layer whose own one has the same dtype, shape, device and value (every
    layer under the restacked layout: one slots_total), so the graphs lift one input instead of one per layer
    (Dynamo lifts a tensor reached through several modules once). Same values, the readers unchanged. Returns the
    number of layers sharing it (0: no MoE layer carries one)."""
    first, n = None, 0
    for ly in mkb_layers:
        moe = getattr(ly, "block_sparse_moe", None)
        routed = getattr(getattr(moe, "experts", None), "routed_experts", None)
        t = None if routed is None else routed._buffers.get("_experts_start")
        if t is None:
            continue
        if first is None:
            first, n = t, 1
            continue
        if t is first:
            n += 1
        elif t.dtype == first.dtype and t.shape == first.shape and t.device == first.device and bool(
                torch.equal(t, first)):
            routed._buffers["_experts_start"] = first
            n += 1
    return n


def _router_f32_unread(ly: Any) -> torch.Tensor | None:
    """TPU_MINIMAX_M3_MK_ANCHOR_DEDUP: the layer's f32 router weight when its gate carries the bf16 router copy (then
    the served router, moe.py _router_logits, and Kernel A, mega_moe.router_weight, read the copy and no trace reads
    the f32 weight), else None."""
    from vllm_torchtpu.models.minimax_m3.moe import ROUTER_BF16

    gate = getattr(getattr(ly, "block_sparse_moe", None), "gate", None)
    if gate is None or gate._buffers.get(ROUTER_BF16) is None:
        return None
    return gate._parameters.get("weight")


def _stack_row(mod: Any, group: str) -> int | None:
    """The module's row in an XLA stack group: a restacked row, else a SMALL_STACKS copy row, else its row in an
    MKB-only copy (TPU_MINIMAX_M3_MK_PLANS_STACKS: the ws plan's weight copies, the extra plan's f32 scale copies)."""
    from vllm_torchtpu.layers.adapter import mkb_layout

    r = mkb_layout.row(mod, group)
    if r is None:
        r = mod.__dict__.get(SMALL_ROWS, {}).get(group)
    return mkb_layout.copy_row(mod, group) if r is None else r


def _f32(mod: Any, nm: str):
    """The f32 copy of mod.<nm> when armed (TPU_MINIMAX_M3_MK_PRECAST_SMALL), else mod.<nm>."""
    b = mod._buffers.get(F32_COPY + nm)
    return getattr(mod, nm) if b is None else b


def _cast_small(per: dict, h: int, c: SiteCfg) -> None:
    """In-op casts of one layer's small operands (load-time precast is a later step)."""
    if "qk_tab" in per:
        per["qk_tab"] = per["qk_tab"].astype(F32)
    for nm in ("o_s", "s1", "s2", "sq"):
        if nm in per:
            per[nm] = per[nm].reshape(1, -1).astype(F32)
    if "norm_w" in per:
        per["norm_w"] = per["norm_w"].reshape(1, h).astype(F32) + (1.0 if c.plus_one else 0.0)
    if "nw2" in per:
        per["nw2"] = per["nw2"].reshape(1, h).astype(F32) + (1.0 if c.plus_one2 else 0.0)
    if "bias" in per:
        per["bias"] = per["bias"].reshape(1, -1).astype(F32)


def _build_layer_op(plan: Plan, s: LayerSite, key: tuple, moe_offset: int):
    from vllm_torchtpu.kernels.experimental.mkb import layer as ly

    c = _site_cfg(plan, s, moe_offset)
    names = layer_arg_names(c)
    specs = tuple(P() if nm == "l0" else P(c.axis) for nm in names)
    attn_mode = c.moe_kind == ly.ATTN
    iq, ir = LAYER_FIXED.index("qkv"), LAYER_FIXED.index("res")

    def fake(*a):
        return (torch.empty_like(a[ir]) if attn_mode else torch.empty_like(a[iq])), torch.empty_like(a[ir])

    return _jax_op(f"pallas::minimax_m3_mkb_{s.kind}_{len(plan.ops)}", plan.mesh, layer_body(c), names, specs,
                   (P(c.axis), P(c.axis)), fake)


def mk_e(per, stk) -> int:
    if "gate_w" in per:
        return int(per["gate_w"].shape[0])
    if "ep_gate" in per:
        return int(per["ep_gate"].shape[0])
    if "ep_gate" in stk:
        return int(stk["ep_gate"].shape[1])
    return 0


def _ka_parts(*, n, t, h, gate_w, w1, tw, ts, nq, qkvn_eps, topk, routed_scale, eps, opts, axis, interpret=False,
              hier=None):
    """mega_moe._build(parts=True) with the served op's arguments (models/minimax_m3/mega_moe._jax_body ->
    kernels/experimental/mega_moe/kernel.mega_moe), derived from the operands' shapes."""
    from vllm_torchtpu.kernels.experimental.mega_moe import kernel as mk

    mp = mk.padded_rows(t)
    assert mp == t, (t, mp)
    e = int(gate_w.shape[0])
    _, rows, f2 = tw.shape[-3:]
    bd2_ok = (h // mk.QB) % 2 == 0 and f2 // 2 // mk.QB >= 2
    bd2 = bool(mp >= mk.AUTO_BD2_MIN_ROWS and mp % mk.ROW_PACK != 0) and bd2_ok
    wdma = bool({"wdma", "wdma_bar", "wdma_ar1"} & opts)
    wdma_at = "ar1" if "wdma_ar1" in opts else "bar" if "wdma_bar" in opts else "entry"
    ar_shot = (1 if "shot1" in opts else 0) | (2 if "shot2" in opts else 0)
    copts = frozenset(o for o in ("sdb", "dsc", "dbc") if o in opts)
    return mk._build(n, mp, h, e, topk, int(w1.shape[-1]), int(rows), int(ts.shape[-2]), int(f2), 3, float(eps),
                     float(routed_scale), True, "bf16", bd2, False, None, "swigluoai", jnp.dtype(gate_w.dtype),
                     jnp.dtype(tw.dtype), jnp.dtype(w1.dtype), bool(interpret), None, hier, 1, wdma, ar_shot,
                     bool("gate_pre" in opts), None, 1, axis if "norank" in opts else None, copts, False,
                     wdma_at if wdma else "entry", int(nq), float(qkvn_eps), parts=True)


# ------------------------------------------------------------------------------------------------ the forward
class _Lazy:
    """A module reference resolved on first attribute access."""

    def __init__(self, get):
        self.__dict__["_get"] = get

    def _obj(self):
        if "_o" not in self.__dict__:
            self.__dict__["_o"] = self.__dict__["_get"]()
        return self.__dict__["_o"]

    def __getattr__(self, name):
        return getattr(self._obj(), name)


def _unlazy(x):
    return x._obj() if isinstance(x, _Lazy) else x


def _site_operands(plan: Plan, s: LayerSite, moe_offset: int) -> tuple[dict, dict]:
    """(per-layer, stacked) torch operands of a site, by mkb name."""
    from vllm_torchtpu.layers.adapter import mkb_layout
    from vllm_torchtpu.models.minimax_m3 import mega_moe, norm_hoist

    _, _, per_names, stk_names = _layer_names(plan, s)
    ly_, attn = s.layer, s.layer.self_attn
    # attn sites read none of the MoE / next-layer operands, and a dense decoder layer has no block_sparse_moe:
    # resolve those modules only when a name asks for them
    moe = _Lazy(lambda: ly_.block_sparse_moe)
    shared = _Lazy(lambda: ly_.block_sparse_moe.shared_experts)
    norm = _Lazy(lambda: ly_.post_attention_layernorm)
    nn2 = _Lazy(lambda: s.nxt.input_layernorm)
    nlin = _Lazy(lambda: s.nxt.self_attn.qkv_proj)
    src = dict(
        qk_tab=lambda: norm_hoist._stacked(attn, norm_hoist.QK_TABLE), kv=lambda: attn.kv_cache.kv_cache,
        idx=lambda: attn.index_cache.kv_cache, sc=lambda: attn.scale_cache.kv_cache,
        o_w=lambda: attn.o_proj.weight, o_s=lambda: _f32(attn.o_proj, "weight_scale"),
        norm_w=lambda: norm_hoist._stacked(_unlazy(norm), norm_hoist._WEIGHT) if getattr(norm, norm_hoist._WEIGHT, None)
        is not None else norm.weight,
        bias=lambda: _f32(moe, "e_score_correction_bias"),
        s1=lambda: _f32(shared.gate_up_proj, "weight_scale"), s2=lambda: _f32(shared.down_proj, "weight_scale"),
        w1=lambda: shared.gate_up_proj.weight, w2=lambda: shared.down_proj.weight,
        nw2=lambda: norm_hoist._stacked(_unlazy(nn2), norm_hoist._WEIGHT) if getattr(nn2, norm_hoist._WEIGHT, None)
        is not None else nn2.weight,
        wq=lambda: nlin.weight, sq=lambda: _f32(nlin, "weight_scale"), gate_w=lambda: mega_moe.router_weight(_unlazy(moe)))
    if not _restacked() and s.kind != "attn":  # RESTACK=0: the layer's own stacked-group tensors, per layer
        from vllm_torchtpu.layers.adapter import moe_redundant, moe_tp_dense

        routed = moe.experts.routed_experts
        src.update(ep_gate=lambda: moe.gate.weight, ep_bias=lambda: moe.e_score_correction_bias,
                   ep_w13=lambda: routed.w13_weight, ep_s13=lambda: routed.w13_weight_scale,
                   ep_w2=lambda: routed.w2_weight, ep_s2=lambda: routed.w2_weight_scale,
                   ep_rx_moves=lambda: moe_redundant.served_table(routed),
                   tw=lambda: moe_tp_dense.operands(routed)[0], ts=lambda: moe_tp_dense.operands(routed)[1])
    per = {nm: src[nm]() for nm in per_names}
    stk = {}
    for nm in stk_names:
        if nm in ("tw", "ts"):
            stk[nm] = mkb_layout.stack("ka_" + nm)
        elif nm in _EP_STACK:
            stk[nm] = mkb_layout.stack(_EP_STACK[nm])
        elif nm in ("kv", "idx", "sc"):  # KV_STACK: the layer-major stack itself (every layer's cache is the same)
            stk[nm] = src[nm]()
        elif nm in _NORM_STACK_MUL:
            stk[nm] = norm_hoist._STACKS[plan.norm_keys[nm]]
        else:
            stk[nm] = mkb_layout.stack(dict(plan.stack_groups).get(nm, _XLA_STACK[nm]))
    return per, stk


def forward(inner: Any, positions: torch.Tensor, hidden_states: torch.Tensor, residual: torch.Tensor | None,
            aux_hidden_states: list, step: dict | None = None, plan: Plan | None = None) -> torch.Tensor:
    """Layers plan.first.. of a decode step. `hidden_states` / `residual`: the served stream entering layer
    plan.first (its input norm not yet applied). Returns the model's final normed hidden states. `step`: MODE=ws,
    the step's begin_step dict (prologue tables C32_PLAN_OUT + meta) the layers < first already used; None in the
    other modes. `plan`: the step's plan (select); None = the main plan."""
    from vllm.forward_context import get_forward_context

    from vllm_torchtpu.layers.adapter import mkb_layout
    from vllm_torchtpu.models.minimax_m3 import mega_moe

    plan = plan_of(inner) if plan is None else plan
    if plan.mode == "ws" and plan.attn_kind == "dcp4":
        from vllm_torchtpu.models.minimax_m3 import mkb_wsd

        return mkb_wsd.forward(inner, plan, positions, hidden_states, residual, aux_hidden_states)
    if plan.mode == "ws":
        from vllm_torchtpu.models.minimax_m3 import mkb_ws

        return mkb_ws.forward(inner, plan, step, hidden_states, residual, aux_hidden_states)
    if plan.attn_kind == "dcp4":
        from vllm_torchtpu.models.minimax_m3 import mkb_c48

        return mkb_c48.forward(inner, plan, positions, hidden_states, residual, aux_hidden_states)
    attn0 = plan.sites[0].layer.self_attn
    t = hidden_states.shape[0]
    qkv, residual = _front(plan.sites[0].layer, hidden_states, residual, t)
    md = get_forward_context().attn_metadata[attn0.kv_cache.prefix]
    pad = mega_moe._padding(t, positions.device)
    po = plan.prologue_op(md.seq_lens, md.block_tables, md.query_start_loc, md.request_distribution, positions,
                          attn0.dcp_rank, attn0.rotary_emb._match_cos_sin_cache_dtype(qkv), pad,
                          attn0.kv_cache.kv_cache, attn0.index_cache.kv_cache)
    p = dict(zip(PLAN_OUT, po))
    moe_offset = int(mkb_layout.stats().get("ep_moe_offset") or 0) if plan.moe_offset is None else plan.moe_offset
    res, hidden, front = residual, None, False
    for sites, qkvn in plan.groups:
        s0 = sites[0]
        if front:  # after a qkvn=False call: the served front (input norm + residual add, qkv projection)
            qkv, res = _front(s0.layer, hidden, res, t)
        attn = s0.layer.self_attn
        md_l = get_forward_context().attn_metadata[attn.kv_cache.prefix]
        _, _, per_names, stk_names = _layer_names(plan, s0)
        pers = []
        for s in sites:
            per, stk = _site_operands(plan, s, moe_offset)
            pers.append(per)
        l0 = torch.full((1,), s0.l0, dtype=torch.int32, device=qkv.device)
        op = plan.ops[_group_key(plan, (sites, qkvn), moe_offset)]
        out_a, out_b = op(*[p[nm] for nm in SMEM_NAMES], l0, qkv, res, p["cos_sin"], p["table"], p["words"],
                          p["pos"], p["mask"], md_l.seq_lens, md_l.block_tables, md_l.query_start_loc, attn.dcp_rank,
                          attn.hadamard, p["pages"], p["slots"], p["q_pad"], p["max_tiles"], p["idx_pps"],
                          [per[nm] for per in pers for nm in per_names], [stk[nm] for nm in stk_names])
        if qkvn:
            qkv, res = out_a, out_b
        else:
            hidden, res = out_a, out_b  # (MoE output, residual): the served convention
        front = not qkvn
        if sites[-1].idx + 1 in plan.aux:
            aux_hidden_states.append(res if qkvn else hidden + res)
    if plan.last >= 0:  # SEGMENTS=ka: hand (hidden, residual) back to the served layers after plan.last
        assert front, "TPU_MINIMAX_M3_MK_BACKBONE_SEGMENTS: the last MKB call must be qkvn=False"
        return hidden, res
    if front:
        return inner.norm(hidden, res)[0]
    # The last call's qkv is a stand-in; the stream is the residual (the served final norm adds nothing).
    return inner.norm(res)


def _front(layer: Any, hidden_states: torch.Tensor, residual: torch.Tensor | None, t: int):
    """A layer's served front (MiniMaxM3DecoderLayer.forward): input norm (+ residual add), qkv projection ->
    (qkv, residual)."""
    from vllm_torchtpu.models.minimax_m3 import quant

    attn = layer.self_attn
    if residual is None:
        residual = hidden_states
        hidden_states = layer.input_layernorm(hidden_states)
    elif envs.TPU_MINIMAX_M3_FP8_CAST_NORM and quant.fp8_norm_applies(attn.qkv_proj, t):
        hidden_states, residual = quant.fused_add_rms_norm_e4m3(
            hidden_states, residual, layer.input_layernorm.weight, layer.input_layernorm.variance_epsilon)
    else:
        hidden_states, residual = layer.input_layernorm(hidden_states, residual)
    return attn._qkv(hidden_states), residual


def begin_step(inner: Any, positions: torch.Tensor, like: torch.Tensor, plan: Plan | None = None) -> dict:
    """Tier A (mode attn): the step's prologue, once, for every layer's attention call. `like`: a tensor in the
    activation dtype (the rotary cache is read in it, as the served norm_rope_heads does). `plan`: the step's plan
    (select); None = the main plan."""
    from vllm.forward_context import get_forward_context

    from vllm_torchtpu.models.minimax_m3 import mega_moe

    plan = plan_of(inner) if plan is None else plan
    if plan.attn_kind == "c32ns":
        return _ns_begin_step(plan, positions, like)
    if plan.attn_kind == "c32split":
        return _c32_begin_step(plan, positions, like)
    attn0 = plan.sites[0].layer.self_attn
    t = positions.shape[0]
    md = get_forward_context().attn_metadata[attn0.kv_cache.prefix]
    po = plan.prologue_op(md.seq_lens, md.block_tables, md.query_start_loc, md.request_distribution, positions,
                          attn0.dcp_rank, attn0.rotary_emb._match_cos_sin_cache_dtype(like),
                          mega_moe._padding(t, positions.device), attn0.kv_cache.kv_cache,
                          attn0.index_cache.kv_cache)
    # the call reads (and returns) a residual it does not change in attention-only mode: any [T, H] rows
    # the attn call returns its residual operand unchanged and never reads it: pass the step's own [T, H]
    # activation. Allocating a T-sized tensor lifts the symbolic T as a graph input of the MKB trace only, so
    # its subgraph input list differs from the served trace of the same compile range (shape_variants refuses
    # the bucket hand-over: ShapeSpecializationError, input 1980 SymInt vs int32 (32,)).
    res0 = like
    return {"plan": plan, "p": dict(zip(PLAN_OUT, po)), "res0": res0}


def attn_forward(attn: Any, step: dict, qkv: torch.Tensor) -> torch.Tensor:
    """Tier A: one layer's attention chain as an MKB call -> o_proj output (all-reduced when the o_proj reduces,
    as the served RowParallelLinear does; the partial under Kernel A's _o_proj_partial)."""
    from vllm.distributed import tensor_model_parallel_all_reduce
    from vllm.forward_context import get_forward_context

    plan, p = step["plan"], step["p"]
    if plan.attn_kind in C32_KINDS:
        return _c32_attn_forward(attn, step, qkv)
    s = plan.by_layer[attn.layer_id]
    md = get_forward_context().attn_metadata[attn.kv_cache.prefix]
    per, stk = _site_operands(plan, s, 0)
    _, _, per_names, stk_names = _layer_names(plan, s)
    l0 = torch.full((1,), s.l0, dtype=torch.int32, device=qkv.device)
    op = plan.ops[_site_key(plan, s, 0)]
    partial, _ = op(*[p[nm] for nm in SMEM_NAMES], l0, qkv, step["res0"], p["cos_sin"], p["table"], p["words"],
                    p["pos"], p["mask"], md.seq_lens, md.block_tables, md.query_start_loc, attn.dcp_rank,
                    attn.hadamard, p["pages"], p["slots"], p["q_pad"], p["max_tiles"], p["idx_pps"],
                    *[per[nm] for nm in per_names], *[stk[nm] for nm in stk_names])
    if attn.o_proj.reduce_results:
        partial = tensor_model_parallel_all_reduce(partial)
    return partial


# ------------------------------------------------------------------------- ATTN_KIND=c32split (mode attn, Tier A)
# The c32 served decode attention (ops/msa.py split branch: index-q group gather, write, split candidates, parts
# all-to-all, fused DCP attention with OPT ...+ip) and its o_proj as one bitwise MKB call per layer
# (mkb.c32_layer.c32_split_layer), after one step prologue op (mkb.c32_prologue). Both trace under the process
# (served c32) environment, never TRACE_ENV: their kernels are the served ones.
#
# The indexer's large class: c32_prologue plans the small class and returns small_ok (no request of more than
# c32_prologue.SMALL_ROWS = 128 folded rows = 32 query rows at 4 index heads; the negation of the served
# block_scores' any(is_large), the same on every rank) as the prologue op's last output (i32[1]). A mixed step of
# T 48..224 (T > 32) can carry a request with more rows (a short prompt's prefill tail next to decodes); a host-side flag
# cannot route it (the compiled dispatch bakes Python values at warmup), so the layer op decides in-op:
# c32_layer.c32_split_or_fallback = lax.cond(small_ok, c32_split_layer, the served composition with a write-through
# write). The served attention path of such a step is the same split + fused-ip path (its conditions are static in
# T / S); only the indexer's large class differs.

C32_META_IN = ("seq_lens", "block_tables", "query_start_loc", "request_distribution", "positions", "dcp_rank",
               "dcp_lane", "cos_sin_cache", "hadamard", "kv0", "idx0", "sc0")
# The c32 prologue op's outputs: cos_sin, then the C32Plan data leaves in tree order (small_ok, the last leaf, as
# i32[1]: 1 = no request in the indexer's large class).
C32_PLAN_OUT = ("cos_sin", "vrank", "num_runs", "run_page", "run_lo", "run_hi", "run_tok0", "work", "tile_info",
                "seq_pages", "nwork", "itable", "col_rows", "fold_src", "cand_pos", "fsp_rank", "fsp_z2", "fsp_z1",
                "local_page", "local_limit", "base", "atable", "had", "small_ok")
C32_PER = ("qk_tab", "kv", "idx", "sc", "o_w", "o_s")
# dist (request_distribution): the fallback's split_candidates reads distribution[2]
C32_LAYER_ARGS = C32_PLAN_OUT + ("qkv", "sl", "bt", "cu", "dist") + C32_PER


@dataclasses.dataclass(frozen=True)
class C32Cfg:
    """The statics of one c32split layer op (the rest comes from the operands' shapes)."""

    axis: str
    n: int
    dcp: int
    hq: int
    d: int
    topk: int
    decode_rows: int
    eps: float
    row0: int
    interpret: bool = False
    debug: bool = False  # c32_layer_core + the attention output (CPU interpreter tests)
    # TPU_MINIMAX_M3_MK_BACKBONE_KV_STACK: kv / idx / sc are the layer-major stacks; the op takes one more operand
    # ("lay", the attention's kv_stack_layer_t int32[1]) and reads row lay (scale row lay // sc_share) in the kernel
    kv_stack: bool = False
    sc_share: int = 4

    @property
    def lanes(self) -> int:
        return self.n // self.dcp


def _c32_plan_fn(lanes: int, dcp: int, topk: int, decode_rows: int, q_heads: int):
    """(step meta, C32_META_IN order) -> (cos_sin, C32Plan) of a decode step of T = positions rows."""
    from vllm_torchtpu.kernels.experimental.mkb import c32_prologue

    def fn(seq_lens, block_tables, query_start_loc, request_distribution, positions, dcp_rank, dcp_lane,
           cos_sin_cache, hadamard, kv0, idx0, sc0):
        t = positions.shape[0]
        if kv0.ndim == 5:  # KV_STACK: one layer's value for the statics (shapes only; the slices are dead)
            kv0, idx0, sc0 = kv0[0], idx0[0], sc0[0]
        plan = c32_prologue.c32_prologue(
            seq_lens, block_tables, query_start_loc, request_distribution, hadamard, num_tokens=t, dcp_rank=dcp_rank,
            lane=dcp_lane, lanes=lanes, kv_cache=kv0, index_cache=idx0, scale_cache=sc0, dcp=dcp, topk=topk,
            decode_rows=decode_rows, q_heads=q_heads)
        # attention.norm_rope_heads' rotary rows (as prologue.prologue)
        cos_sin = jnp.take(cos_sin_cache, positions.reshape(-1).astype(I32), axis=0, mode="clip")
        return cos_sin, plan

    return fn


def _c32_prologue_fn(lanes: int, dcp: int, topk: int, decode_rows: int, q_heads: int):
    """The raw c32 prologue op body: C32_META_IN -> C32_PLAN_OUT (this step's sizes)."""
    plan_fn = _c32_plan_fn(lanes, dcp, topk, decode_rows, q_heads)

    def fn(*args):
        cos_sin, plan = plan_fn(*args)
        leaves = jax.tree_util.tree_leaves(plan)
        assert leaves[-1] is plan.small_ok and len(leaves) + 1 == len(C32_PLAN_OUT), len(leaves)
        return (cos_sin, *leaves[:-1], plan.small_ok.astype(I32).reshape(1))

    return fn


def _c32_at_tmax(shapes, meta_in=C32_META_IN):
    shapes = list(shapes)
    i = meta_in.index("positions")
    shapes[i] = jax.ShapeDtypeStruct((pad_tokens(),), shapes[i].dtype)
    return shapes


def c32_prologue_padded(raw, meta_in=C32_META_IN, plan_out=C32_PLAN_OUT):
    """prologue_padded for the c32 outputs: every output padded on EVERY dim (cand_pos [1, lanes] grows on dim 1)
    to its shape at T = MAX_TOKENS; static shapes for the op's fake. A size above the T = MAX_TOKENS one raises at
    trace time (the padded maxes must be static from MAX_TOKENS). meta_in / plan_out: the kind's op lists (c32ns:
    NS_META_IN / NS_PLAN_OUT)."""
    def fn(*args):
        res = raw(*args)
        mx = jax.eval_shape(raw, *_c32_at_tmax((jax.ShapeDtypeStruct(a.shape, a.dtype) for a in args), meta_in))
        out = []
        for nm, r, m in zip(plan_out, res, mx):
            if r.ndim != m.ndim or any(a > b for a, b in zip(r.shape, m.shape)):
                raise ValueError(f"mkb c32 prologue: {nm} {r.shape} exceeds its T={MAX_TOKENS} shape {m.shape}")
            out.append(jnp.pad(r, tuple((0, b - a) for a, b in zip(r.shape, m.shape))))
        return tuple(out)
    return fn


def c32_prologue_shapes(raw, shapes, kind: str, meta_in=C32_META_IN):
    """The c32 / c32ns prologue fake: `raw`'s output shapes at T = MAX_TOKENS (`shapes`: the step's static shapes
    with positions at MAX_TOKENS). The prologue mirrors the served indexer's table-runs decode tiles only, a property
    of the block-table geometry (pages per request = max-model-len / page size / DCP, per split part), not of the
    step: a geometry without them (e.g. --max-model-len 65536 at c32split: 64 pages per part < the 128-page groups)
    can never run this kind, so the fake names the geometry and the remedy instead of the indexer's message."""
    try:
        return jax.eval_shape(raw, *shapes)
    except NotImplementedError as e:
        bt = shapes[meta_in.index("block_tables")].shape[0]
        ns = shapes[meta_in.index("seq_lens")].shape[0]
        raise RuntimeError(
            f"TPU_MINIMAX_M3_MK_BACKBONE_ATTN_KIND={kind}: the block tables ({ns} requests x {bt // max(ns, 1)} "
            f"pages per rank) do not fit the served indexer's table-runs decode tiles the MKB prologue mirrors "
            f"({e}). Serve a larger --max-model-len (c32 served: 1048576; c32split needs >= 131072, 262144 for the "
            f"served pages256 groups; the mkb_ab harness default AB_MAX_MODEL_LEN=65536 is too small)") from e


def _c32_statics(attn: Any, n: int) -> dict:
    _, topk, _, _ = attn.msa_config
    return dict(lanes=n // int(attn.dcp_size), dcp=int(attn.dcp_size), topk=int(topk),
                decode_rows=int(attn.decode_rows), q_heads=int(attn.num_heads))


def build_c32_prologue_op(mesh, axis: str, *, lanes: int, dcp: int, topk: int, decode_rows: int, q_heads: int):
    raw = _c32_prologue_fn(lanes, dcp, topk, decode_rows, q_heads)
    ipos = C32_META_IN.index("positions")

    def fake(*args):
        # positions may be T-sized (symbolic): never read its size
        shapes = [jax.ShapeDtypeStruct((pad_tokens(),) if i == ipos else tuple(int(d) for d in a.shape), _jdt(a.dtype))
                  for i, a in enumerate(args)]
        res = c32_prologue_shapes(raw, shapes, "c32split", C32_META_IN)
        return tuple(torch.empty(r.shape, dtype=_tdt(r.dtype), device=args[0].device) for r in res)

    return _jax_op("pallas::minimax_m3_mkb_c32_prologue", mesh, c32_prologue_padded(raw), C32_META_IN,
                   tuple(P(axis) for _ in C32_META_IN), tuple(P(axis) for _ in C32_PLAN_OUT), fake, over={})


def c32_layer_body(c: C32Cfg):
    """The per-rank body of one c32split layer op: C32_LAYER_ARGS -> o_proj partial xa bf16 [T, H]."""
    core = c32_layer_core(c)

    def body(*args):
        return core(*args)[0]

    return body


def c32_layer_core(c: C32Cfg, tail_fn=None):
    """c32_layer_body with the caches: C32_LAYER_ARGS -> (xa, kv, idx, sc). The caches are written through (the
    inputs, returned as they are) unless c.interpret (the CPU interpreter aliases them: the written copies).
    tail_fn (C32_EP_ONECALL): the body takes extra operands after C32_LAYER_ARGS and returns
    tail_fn(plan, meta3, qkv, cos_sin, qk_tab, kv, idx, sc, o_w, o_s2, s_table, me, geom, extra) instead (the MKB
    branch only: the runner routes large-class steps off the bucket, ROUTE_LARGE)."""
    from vllm_torchtpu.kernels import stacked as stacked_ops
    from vllm_torchtpu.kernels.experimental.mkb import c32_layer
    from vllm_torchtpu.kernels.experimental.mkb.layer_adapter import _s_table

    plan_fn = _c32_plan_fn(c.lanes, c.dcp, c.topk, c.decode_rows, c.hq)

    def body(*args):
        it = iter(args)
        p = {nm: next(it) for nm in C32_PLAN_OUT}
        qkv, sl, bt, cu, dist = (next(it) for _ in range(5))
        per = {nm: next(it) for nm in C32_PER}
        lay = next(it) if c.kv_stack else None
        extra = tuple(it)
        t = qkv.shape[0]
        kv, idx, sc = per["kv"], per["idx"], per["sc"]
        # KV_STACK: the plan's statics from one layer's abstract value
        kv1, idx1, sc1 = (stacked_ops.layer_view(x) for x in (kv, idx, sc)) if c.kv_stack else (kv, idx, sc)
        # the prologue op pads its outputs to T = MAX_TOKENS shapes: back to this step's (and the plan's statics)
        sds = lambda x: jax.ShapeDtypeStruct(x.shape, x.dtype)  # noqa: E731
        cs_real, plan_real = jax.eval_shape(plan_fn, sds(sl), sds(bt), sds(cu), jax.ShapeDtypeStruct((3,), I32),
                                            jax.ShapeDtypeStruct((t,), I32), jax.ShapeDtypeStruct((1,), I32),
                                            jax.ShapeDtypeStruct((1,), I32),
                                            jax.ShapeDtypeStruct((1, p["cos_sin"].shape[1]), p["cos_sin"].dtype),
                                            sds(p["had"]), sds(kv1), sds(idx1), sds(sc1))
        cut = lambda x, r: x[tuple(slice(0, d) for d in r.shape)]  # noqa: E731
        leaves, tree = jax.tree_util.tree_flatten(plan_real)
        vals = [cut(p[nm], r) for nm, r in zip(C32_PLAN_OUT[1:-1], leaves[:-1])]
        small_ok = p["small_ok"].reshape(-1)[0] != 0
        plan = jax.tree_util.tree_unflatten(tree, vals + [small_ok])
        cos_sin = cut(p["cos_sin"], cs_real)
        o_w = per["o_w"]
        # The o_proj weight is in VMEM before the call (XLA prefetches it), so its copy into the layer's buffer is a
        # 6 MiB vector copy run by the core where it starts: at entry it runs under the entry barrier round.
        geom = c32_layer.C32Geom(t=t, h=int(o_w.shape[1]), nq_heads=c.hq, d=c.d, rotary=int(cos_sin.shape[1]),
                                 nq=int(qkv.shape[1]), eps=c.eps, n=c.n, dcp=c.dcp, topk=c.topk, oproj_at="entry")
        # this rank (= lane * dcp + dcp rank on the rank-ordered mesh) from the step plan, not lax.axis_index:
        # a partition-id outside the kernels does not partition in the served GSPMD graph (XLA "partitionId
        # instruction is not supported for SPMD partitioning", c32 arms at the first MKB bucket)
        me = plan.vrank.reshape(1).astype(I32)
        if tail_fn is not None:
            if c.kv_stack:
                raise NotImplementedError("TPU_MINIMAX_M3_MK_BACKBONE_KV_STACK: the C32_EP one-call op")
            return tail_fn(plan, (sl, bt, cu), qkv, cos_sin, per["qk_tab"], kv, idx, sc, o_w,
                           per["o_s"].reshape(1, -1).astype(F32), _s_table(c.interpret), me, geom, extra)
        # small_ok: the MKB layer; else (a request in the indexer's large class) the served composition
        return c32_layer.c32_split_or_fallback(
            plan, (sl, bt, cu, dist), qkv, cos_sin, per["qk_tab"], kv, idx, sc, o_w, per["o_s"],
            _s_table(c.interpret), me, row0=c.row0, geom=geom, interpret=c.interpret, alias_caches=c.interpret,
            debug=c.debug, static_small=route_large(), kv_layer=lay, sc_share=c.sc_share)

    return body


def build_c32_layer_op(mesh, c: C32Cfg, name: str):
    args = C32_LAYER_ARGS + (("lay",) if c.kv_stack else ())
    iq, iw = args.index("qkv"), args.index("o_w")

    def fake(*a):
        return a[iq].new_empty((a[iq].shape[0], a[iw].shape[1]), dtype=torch.bfloat16)

    return _jax_op(name, mesh, c32_layer_body(c), args, tuple(P(c.axis) for _ in args), P(c.axis), fake, over={})


def _c32_step_refusals(n: int, kind: str = "c32split") -> list[str]:
    """Why the c32split / c32ns MKB cannot serve MIN_TOKENS..MAX_TOKENS (empty: it can)."""
    from vllm_torchtpu.layers.adapter import mkb_layout
    from vllm_torchtpu.models.minimax_m3.kernels import msa_dcp_fused

    out, lo, hi = [], MIN_TOKENS, MAX_TOKENS
    if hi < max(lo, 1):
        out.append(f"empty window MIN_TOKENS={lo}..MAX_TOKENS={hi}")
    smin = max(1, int(envs.TPU_MINIMAX_M3_MSA_INDEX_SPLIT_MIN_TOKENS))
    smax = int(envs.TPU_MINIMAX_M3_MSA_INDEX_SPLIT_MAX_TOKENS)
    buckets = [t for t in range(16, hi + 1, 16) if t >= lo]
    if kind == "c32split":
        lo_run = max(lo, 1)
        if mode() == "ws":  # padded WS buckets below the split run the c32 path at dst rows (ws_split_lo, 8:16)
            lo_run = ws_split_lo({"TPU_MINIMAX_M3_MK_WS_PAD": envs.TPU_MINIMAX_M3_MK_WS_PAD,
                                  "TPU_MINIMAX_M3_MK_WS_BUCKETS": envs.TPU_MINIMAX_M3_MK_WS_BUCKETS}, lo_run, smin)
        if not smax or smin > lo_run or hi > smax:
            out.append(f"the served index split (TPU_MINIMAX_M3_MSA_INDEX_SPLIT_MIN/MAX_TOKENS {smin}..{smax}) does "
                       f"not cover {lo}..{hi}")
        no_ip = [t for t in buckets if not msa_dcp_fused.takes_parts(t)]
        if no_ip:
            out.append(f"the served fused call does not take the lanes' parts (OPT ip) at T {no_ip}")
    else:
        # c32ns mirrors the served NON-split path: no T of the window may take the served split branch
        if smax and max(smin, lo, 1) <= min(smax, hi):
            out.append(f"the served index split (TPU_MINIMAX_M3_MSA_INDEX_SPLIT_MIN/MAX_TOKENS {smin}..{smax}) "
                       f"covers part of {lo}..{hi} (c32ns: set TPU_MINIMAX_M3_MSA_INDEX_SPLIT_MAX_TOKENS=0)")
        # the layer's attention is the fused body (c32_ns_layer, its fallback c32_fused_call): the served route
        no_fused = [t for t in buckets if not msa_dcp_fused.eligible(
            t, envs.TPU_MINIMAX_M3_DCP_FUSED_DECODE_MAX_TOKENS, dcp=2, kv_heads=1)]
        if no_fused:
            out.append(f"the served non-split attention is not the fused DCP call (attend_and_merge) at T {no_fused} "
                       "(TPU_MINIMAX_M3_DCP_FUSED_DECODE_MAX_TOKENS)")
    if envs.TPU_MINIMAX_M3_MK_BACKBONE_TRACE_ENV.strip() and not any(p.mode == "full" for p in plan_specs()):
        # a MODE=full extra plan (TPU_MINIMAX_M3_MK_BACKBONE_PLANS) owns TRACE_ENV; the c32 ops trace with over={}
        out.append(f"TPU_MINIMAX_M3_MK_BACKBONE_TRACE_ENV is set (c16 kind only; {kind} traces the served env)")
    # MODE=ws keeps every layer's own o_proj weight (its XLA stacks are MKB-only copies, mkb_layout ws_mode)
    if (mkb_layout.has("oproj_w") or mkb_layout.has("oproj_s")) and mode() != "ws":
        out.append(f"o_proj in the XLA stacks ({kind} reads each layer's own o_proj weight)")
    return out


def _c32_site_refusal(attn: Any, n: int, kind: str = "c32split") -> str | None:
    from vllm_torchtpu.kernels.experimental.mkb import c32_prologue
    from vllm_torchtpu.models.minimax_m3.kernels import msa_indexer

    why = _attn_refusal(attn)
    if why is not None:
        return why
    if kind == "c32split" and getattr(attn, "dcp_lane", None) is None:
        return "no dcp_lane (TPU_MINIMAX_M3_MSA_INDEX_SPLIT_MAX_TOKENS off)"
    if getattr(getattr(attn, "msa_op", None), "index_reuse", False):
        return "MSA index reuse on"
    sm_scale, _, init_blocks, local_blocks = attn.msa_config
    if (int(init_blocks), int(local_blocks)) != (0, 1) or float(sm_scale) != float(attn.head_dim) ** -0.5:
        return f"msa_config {attn.msa_config} (c32_split_layer: init 0, local 1, sm_scale D^-0.5)"
    w = attn.o_proj.weight
    hl = int(attn.num_heads) * int(attn.head_dim)
    if w.dim() != 2 or int(w.shape[0]) != hl or w.dtype != torch.float8_e4m3fn:
        return f"o_proj weight {tuple(w.shape)} {w.dtype} (not 2-D e4m3 [{hl}, H])"
    # the layer mirrors the served o_proj form of every bucket (oproj_stage.served_oproj_form); some are not mirrored
    from vllm_torchtpu.kernels.experimental.mkb import oproj_stage
    for t in range(16, MAX_TOKENS + 1, 16):
        if t < MIN_TOKENS:
            continue
        try:
            oproj_stage.served_oproj_form(t, hl, int(w.shape[1]), getattr(attn.o_proj, "prefix", "o_proj") or "o_proj")
        except NotImplementedError as e:
            return str(e)
    if kind == "c32ns":
        if int(attn.decode_rows) > msa_indexer.DEFAULT_BLOCK_Q:
            return f"decode rows {attn.decode_rows} > {msa_indexer.DEFAULT_BLOCK_Q} (ns_prologue: decode steps only)"
        return None
    if (n // int(attn.dcp_size)) * int(attn.decode_rows) > c32_prologue.SMALL_ROWS:
        return f"decode rows {attn.decode_rows} x {n // int(attn.dcp_size)} lanes > {c32_prologue.SMALL_ROWS}"
    return None


def _arm_attn_c32(inner: Any, layers: list, armed: Any, n: int, t0: float) -> int:
    """ATTN_KIND=c32split / c32ns: every attention layer's c32 split (c32_split_layer) or non-split (c32_ns_layer)
    attention + o_proj as one layer op call (in-op large-class fallback), after one step prologue op."""
    kind = attn_kind()
    name = f"TPU_MINIMAX_M3_MK_BACKBONE_ATTN_KIND={kind}"
    step = _c32_step_refusals(n, kind)
    if step:
        raise RuntimeError(f"{name}: {'; '.join(step)}")
    reasons, sites, norm_keys = {}, [], {}
    for i, ly_ in enumerate(layers):
        why = _c32_site_refusal(ly_.self_attn, n, kind)
        if why is not None:
            reasons[why] = reasons.get(why, 0) + 1
            continue
        # NORM_STACK: the q/k table is read as its stack row; the anchor takes the stack (plan.norm_keys)
        nkeys = _norm_rows(ly_, ly_, i, "attn")[1]
        if any(norm_keys.setdefault(k, v) != v for k, v in nkeys.items()):
            raise RuntimeError(f"{name}: q/k tables span two norm_hoist stacks")
        sites.append(LayerSite(i, ly_, "attn", int(ly_.self_attn.scale_row0), i, ly_, ()))
    if not sites or reasons:
        raise RuntimeError(f"{name}: layers not armable: {reasons}")
    axis = armed.mesh.axis_names[0]
    plan = Plan(first=sites[0].idx, sites=sites, mesh=armed.mesh, axis=axis, n=n, mode="attn", stack=(),
                aux=tuple(getattr(inner, "aux_hidden_state_layers", ()) or ()), norm_keys=norm_keys,
                attn_kind=kind)
    if envs.TPU_MINIMAX_M3_MK_PRECAST_SMALL:
        # the c32 call reads the o_proj scale as its f32 copy: the per-layer in-graph converts go away
        npc = persist_small_f32([s.layer for s in sites])
        logger.warning("[mkb] TPU_MINIMAX_M3_MK_PRECAST_SMALL: %d small operands precast to f32 at arm (c32)", npc)
    a0 = sites[0].layer.self_attn
    st = _c32_statics(a0, n)
    if kind == "c32ns":
        from vllm.distributed import get_tp_group

        from vllm_torchtpu.distributed import pallas_all_reduce

        plan.tp_rank = pallas_all_reduce.armed_rank(get_tp_group().ranks)
        if plan.tp_rank is None:
            raise RuntimeError(f"{name}: the Pallas TP all-reduce is not armed on a rank-ordered mesh (the layer op "
                               "reads this rank from pallas_all_reduce.armed_rank)")
        plan.prologue_op = build_ns_prologue_op(plan.mesh, axis, **{k: v for k, v in st.items() if k != "lanes"})
    else:
        plan.prologue_op = build_c32_prologue_op(plan.mesh, axis, **st)
    build = build_ns_layer_op if kind == "c32ns" else build_c32_layer_op
    tag = "c32ns" if kind == "c32ns" else "c32"
    for s in sites:
        c = _c32_cfg(plan, s)
        key = (kind, c)
        if key not in plan.ops:
            plan.ops[key] = build(plan.mesh, c, f"pallas::minimax_m3_mkb_{tag}_{len(plan.ops)}")
    plan.by_layer = {s.layer.self_attn.layer_id: s for s in sites}
    if kind == "c32split":
        from vllm_torchtpu.models.minimax_m3 import mkb_c32_ep

        mkb_c32_ep.arm(plan, layers, armed, n)  # TPU_MINIMAX_M3_MK_BACKBONE_C32_EP (no-op when empty)
    inner.__dict__[PLAN_ATTR] = plan
    prime_anchor_skip(plan.sites)
    logger.warning("[mkb] TPU_MINIMAX_M3_MK_BACKBONE=1 mode attn kind %s: attention of layers %d..%d as c32 MKB "
                   "calls (%d layer ops), decode T %d..%d skip %s; armed in %.1f s", kind, sites[0].idx,
                   sites[-1].idx, len(plan.ops), MIN_TOKENS, MAX_TOKENS, sorted(SKIP_TOKENS) or "-",
                   time.perf_counter() - t0)
    return len(sites)


def _c32_cfg(plan: Plan, s: LayerSite) -> C32Cfg:
    attn = s.layer.self_attn
    st = _c32_statics(attn, plan.n)
    kvs = _kv_rows(attn, attn.layer_id, attn.layer_id)  # () unless KV_STACK (checks the stacks' rows)
    return C32Cfg(axis=plan.axis, n=plan.n, dcp=st["dcp"], hq=st["q_heads"], d=int(attn.head_dim), topk=st["topk"],
                  decode_rows=st["decode_rows"], eps=float(attn.q_norm.variance_epsilon), row0=s.row0,
                  kv_stack=bool(kvs), sc_share=kvs[2][1][2] if kvs else 4)


def _c32_begin_step(plan: Plan, positions: torch.Tensor, like: torch.Tensor) -> dict:
    from vllm.forward_context import get_forward_context

    attn0 = plan.sites[0].layer.self_attn
    md = get_forward_context().attn_metadata[attn0.kv_cache.prefix]
    po = plan.prologue_op(md.seq_lens, md.block_tables, md.query_start_loc, md.request_distribution, positions,
                          attn0.dcp_rank, attn0.dcp_lane, attn0.rotary_emb._match_cos_sin_cache_dtype(like),
                          attn0.hadamard, attn0.kv_cache.kv_cache, attn0.index_cache.kv_cache,
                          attn0.scale_cache.kv_cache)
    # TPU_MINIMAX_M3_MK_BACKBONE_C32_EP: a static shape guard per bucket (an open interval around it, never an
    # in-graph cond)
    from vllm_torchtpu.models.minimax_m3 import mkb_c32_ep

    c32ep = mkb_c32_ep.on_step(plan, positions.shape[0])
    c32ep_q = c32ep and mkb_c32_ep.on_step_q(plan, positions.shape[0])
    c32ep1 = c32ep and mkb_c32_ep.on_step_1(plan, positions.shape[0])
    return {"plan": plan, "p": dict(zip(C32_PLAN_OUT, po)), "c32ep": c32ep, "c32ep_q": c32ep_q, "c32ep1": c32ep1}


def _c32_attn_forward(attn: Any, step: dict, qkv: torch.Tensor) -> torch.Tensor:
    from vllm.distributed import tensor_model_parallel_all_reduce
    from vllm.forward_context import get_forward_context

    from vllm_torchtpu.models.minimax_m3 import norm_hoist

    plan, p = step["plan"], step["p"]
    s = plan.by_layer[attn.layer_id]
    md = get_forward_context().attn_metadata[attn.kv_cache.prefix]
    op = plan.ops[(plan.attn_kind, _c32_cfg(plan, s))]
    ns = plan.attn_kind == "c32ns"
    out_names = NS_PLAN_OUT if ns else C32_PLAN_OUT
    xa = op(*[p[nm] for nm in out_names], qkv, md.seq_lens, md.block_tables, md.query_start_loc,
            md.request_distribution, *((plan.tp_rank,) if ns else ()), norm_hoist._stacked(attn, norm_hoist.QK_TABLE), attn.kv_cache.kv_cache, attn.index_cache.kv_cache,
            attn.scale_cache.kv_cache, attn.o_proj.weight, _f32(attn.o_proj, "weight_scale"),
            *((attn.kv_stack_layer_t,) if envs.TPU_MINIMAX_M3_MK_BACKBONE_KV_STACK else ()))
    if attn.o_proj.reduce_results:
        xa = tensor_model_parallel_all_reduce(xa)
    return xa


# ------------------------------------------------------------------------- ATTN_KIND=c32ns (mode attn, Tier A)
# The served c32 NON-split decode attention (ops/msa.py with TPU_MINIMAX_M3_MSA_INDEX_SPLIT_MAX_TOKENS=0:
# msa_write_and_candidates_dcp -> rotate_queries -> fused DCP attention over the merged [T, 2K] candidates) and its
# o_proj as one bitwise MKB call per layer (mkb.c32_ns.c32_ns_layer), after one step prologue op (mkb.c32_ns.
# ns_prologue, padded to the T = MAX_TOKENS shapes). Both trace under the process (served c32) environment.
#
# The indexer's large class (non-split: one index head, a request of more than msa_indexer.DEFAULT_BLOCK_Q = 128
# rows; possible at T > 128 on a mixed step): ns_prologue returns small_ok = not any(is_large) of the served class
# plan (the same on every rank) as the prologue op's last output, and the layer op decides in-op:
# c32_ns.c32_ns_or_fallback = lax.cond(small_ok, c32_ns_layer, the served non-split composition with a
# write-through write).

NS_META_IN = ("seq_lens", "block_tables", "query_start_loc", "request_distribution", "positions", "dcp_rank",
              "cos_sin_cache", "hadamard", "kv0", "idx0", "sc0")
# cos_sin, then the NsPlan data leaves in tree order (small_ok last, as i32[1])
NS_PLAN_OUT = ("cos_sin", "rank", "num_runs", "run_page", "run_lo", "run_hi", "run_tok0", "work", "tile_info",
               "seq_pages", "nwork", "itable", "col", "cand_pos", "fsp_rank", "fsp_z2", "fsp_z1", "local_page",
               "local_limit", "base", "atable", "had", "small_ok")
# tp_rank: this rank on the rank-ordered TP mesh (pallas_all_reduce.armed_rank) as an operand: a lax.axis_index in
# the op body outside a kernel lowers to an HLO partition-id, which the served GSPMD graph cannot partition
NS_LAYER_ARGS = NS_PLAN_OUT + ("qkv", "sl", "bt", "cu", "dist", "tp_rank") + C32_PER


def _ns_plan_fn(dcp: int, topk: int, decode_rows: int, q_heads: int):
    """(step meta, NS_META_IN order) -> (cos_sin, NsPlan) of a decode step of T = positions rows."""
    from vllm_torchtpu.kernels.experimental.mkb import c32_ns

    def fn(seq_lens, block_tables, query_start_loc, request_distribution, positions, dcp_rank, cos_sin_cache,
           hadamard, kv0, idx0, sc0):
        t = positions.shape[0]
        plan = c32_ns.ns_prologue(
            seq_lens, block_tables, query_start_loc, request_distribution, hadamard, num_tokens=t, dcp_rank=dcp_rank,
            kv_cache=kv0, index_cache=idx0, scale_cache=sc0, dcp=dcp, topk=topk, decode_rows=decode_rows,
            q_heads=q_heads)
        cos_sin = jnp.take(cos_sin_cache, positions.reshape(-1).astype(I32), axis=0, mode="clip")
        return cos_sin, plan

    return fn


def _ns_prologue_fn(dcp: int, topk: int, decode_rows: int, q_heads: int):
    """The raw c32ns prologue op body: NS_META_IN -> NS_PLAN_OUT (this step's sizes)."""
    plan_fn = _ns_plan_fn(dcp, topk, decode_rows, q_heads)

    def fn(*args):
        cos_sin, plan = plan_fn(*args)
        leaves = jax.tree_util.tree_leaves(plan)
        assert leaves[-1] is plan.small_ok and len(leaves) + 1 == len(NS_PLAN_OUT), len(leaves)
        return (cos_sin, *leaves[:-1], plan.small_ok.astype(I32).reshape(1))

    return fn


def ns_prologue_padded(raw):
    return c32_prologue_padded(raw, NS_META_IN, NS_PLAN_OUT)


def build_ns_prologue_op(mesh, axis: str, *, dcp: int, topk: int, decode_rows: int, q_heads: int):
    raw = _ns_prologue_fn(dcp, topk, decode_rows, q_heads)
    ipos = NS_META_IN.index("positions")

    def fake(*args):
        # positions may be T-sized (symbolic): never read its size
        shapes = [jax.ShapeDtypeStruct((pad_tokens(),) if i == ipos else tuple(int(d) for d in a.shape), _jdt(a.dtype))
                  for i, a in enumerate(args)]
        res = c32_prologue_shapes(raw, shapes, "c32ns", NS_META_IN)
        return tuple(torch.empty(r.shape, dtype=_tdt(r.dtype), device=args[0].device) for r in res)

    return _jax_op("pallas::minimax_m3_mkb_c32ns_prologue", mesh, ns_prologue_padded(raw), NS_META_IN,
                   tuple(P(axis) for _ in NS_META_IN), tuple(P(axis) for _ in NS_PLAN_OUT), fake, over={})


def ns_layer_body(c: C32Cfg):
    """The per-rank body of one c32ns layer op: NS_LAYER_ARGS -> o_proj partial xa bf16 [T, H]."""
    core = ns_layer_core(c)

    def body(*args):
        return core(*args)[0]

    return body


def ns_layer_core(c: C32Cfg):
    """ns_layer_body with the caches: NS_LAYER_ARGS -> (xa, kv, idx, sc[, attn if c.debug]). The caches are written
    through (the inputs, returned as they are) unless c.interpret (the CPU interpreter aliases them)."""
    from vllm_torchtpu.kernels.experimental.mkb import c32_layer, c32_ns
    from vllm_torchtpu.kernels.experimental.mkb.layer_adapter import _s_table

    plan_fn = _ns_plan_fn(c.dcp, c.topk, c.decode_rows, c.hq)

    def body(*args):
        it = iter(args)
        p = {nm: next(it) for nm in NS_PLAN_OUT}
        qkv, sl, bt, cu, dist, tp_rank = (next(it) for _ in range(6))
        per = {nm: next(it) for nm in C32_PER}
        t = qkv.shape[0]
        kv, idx, sc = per["kv"], per["idx"], per["sc"]
        # the prologue op pads its outputs to T = MAX_TOKENS shapes: back to this step's (and the plan's statics)
        sds = lambda x: jax.ShapeDtypeStruct(x.shape, x.dtype)  # noqa: E731
        cs_real, plan_real = jax.eval_shape(plan_fn, sds(sl), sds(bt), sds(cu), jax.ShapeDtypeStruct((3,), I32),
                                            jax.ShapeDtypeStruct((t,), I32), jax.ShapeDtypeStruct((1,), I32),
                                            jax.ShapeDtypeStruct((1, p["cos_sin"].shape[1]), p["cos_sin"].dtype),
                                            sds(p["had"]), sds(kv), sds(idx), sds(sc))
        cut = lambda x, r: x[tuple(slice(0, d) for d in r.shape)]  # noqa: E731
        leaves, tree = jax.tree_util.tree_flatten(plan_real)
        vals = [cut(p[nm], r) for nm, r in zip(NS_PLAN_OUT[1:-1], leaves[:-1])]
        small_ok = p["small_ok"].reshape(-1)[0] != 0
        plan = jax.tree_util.tree_unflatten(tree, vals + [small_ok])
        cos_sin = cut(p["cos_sin"], cs_real)
        o_w = per["o_w"]
        geom = c32_layer.C32Geom(t=t, h=int(o_w.shape[1]), nq_heads=c.hq, d=c.d, rotary=int(cos_sin.shape[1]),
                                 nq=int(qkv.shape[1]), eps=c.eps, n=c.n, dcp=c.dcp, topk=c.topk)
        me = tp_rank.reshape(-1)[:1].astype(I32)  # not lax.axis_index (see NS_LAYER_ARGS)
        # small_ok: the MKB layer; else (a request in the indexer's large class) the served composition
        return c32_ns.c32_ns_or_fallback(
            plan, (sl, bt, cu, dist), qkv, cos_sin, per["qk_tab"], kv, idx, sc, o_w, per["o_s"],
            _s_table(c.interpret), me, row0=c.row0, geom=geom, decode_rows=c.decode_rows, interpret=c.interpret,
            alias_caches=c.interpret, debug=c.debug, static_small=route_large())

    return body


def build_ns_layer_op(mesh, c: C32Cfg, name: str):
    iq, iw = NS_LAYER_ARGS.index("qkv"), NS_LAYER_ARGS.index("o_w")

    def fake(*a):
        return a[iq].new_empty((a[iq].shape[0], a[iw].shape[1]), dtype=torch.bfloat16)

    return _jax_op(name, mesh, ns_layer_body(c), NS_LAYER_ARGS, tuple(P(c.axis) for _ in NS_LAYER_ARGS),
                   P(c.axis), fake, over={})


def _ns_begin_step(plan: Plan, positions: torch.Tensor, like: torch.Tensor) -> dict:
    from vllm.forward_context import get_forward_context

    attn0 = plan.sites[0].layer.self_attn
    md = get_forward_context().attn_metadata[attn0.kv_cache.prefix]
    po = plan.prologue_op(md.seq_lens, md.block_tables, md.query_start_loc, md.request_distribution, positions,
                          attn0.dcp_rank, attn0.rotary_emb._match_cos_sin_cache_dtype(like), attn0.hadamard,
                          attn0.kv_cache.kv_cache, attn0.index_cache.kv_cache, attn0.scale_cache.kv_cache)
    return {"plan": plan, "p": dict(zip(NS_PLAN_OUT, po))}
