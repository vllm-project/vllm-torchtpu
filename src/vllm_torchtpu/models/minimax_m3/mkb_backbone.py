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

Compile-range invariant: every trace of the compiled model (the T <= MAX_TOKENS MKB buckets and the served larger
buckets) must take the same graph inputs in the same order. With the flag on, an ANCHOR op at the start of every
forward consumes every module tensor of the MKB layers (and the layout stacks, caches and step buffers they read)
in one canonical order, so each is first used there in every trace, whatever path reads it later.
"""

from __future__ import annotations

import dataclasses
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
MODES = ("full", "attn", "layout")
PLAN_ATTR = "_mkb_plan"
SMEM_NAMES = ("num_runs", "run_page", "run_lo", "run_hi", "run_tok0", "work", "tile_info", "seq_pages", "nwork",
              "col", "sp")
# Prologue op outputs, in order: the SMEM plan, then the step-shared arrays, then the static-geometry dummies.
PLAN_OUT = SMEM_NAMES + ("cos_sin", "table", "words", "pos", "mask", "pages", "slots", "q_pad", "max_tiles")
META_IN = ("seq_lens", "block_tables", "query_start_loc", "request_distribution", "positions", "dcp_rank",
           "cos_sin_cache", "is_padding", "kv0", "idx0")
# mkb operand name -> mkb_layout stack name (XLA_STACKS groups, and the EP stacks / MKB-only copies)
_XLA_STACK = dict(o_w="oproj_w", o_s="oproj_s", w1="sh_gu_w", s1="sh_gu_s", w2="sh_dn_w", s2="sh_dn_s")
_EP_STACK = dict(ep_gate="ep_gate", ep_bias="ep_bias", ep_w13="ep_w13", ep_s13="ep_w13s", ep_w2="ep_w2",
                 ep_s2="ep_w2s", ep_rx_moves="ep_rx_moves")
# mkb operand names read from the TPU_MINIMAX_M3_NORM_STACK stacks (norm_hoist._STACKS; f32, Gemma +1 folded), with
# the row multiplier per MKB row (the 6144 norms: two rows per decoder layer, input then post-attention)
_NORM_STACK_MUL = dict(qk_tab=1, norm_w=2, nw2=2)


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


def mode() -> str:
    m = envs.TPU_MINIMAX_M3_MK_BACKBONE_MODE
    if m not in MODES:
        raise ValueError(f"TPU_MINIMAX_M3_MK_BACKBONE_MODE={m!r}, one of {MODES}")
    return m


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


def _jax_op(name: str, mesh, body, names, in_specs, out_specs, fake, list_names: tuple[str, ...] = ()):
    from torch_tpu._internal import pallas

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
    kind: str  # "ka", "ep" or "dense" (TPU_MINIMAX_M3_MK_BACKBONE_DENSE: the dense layers before the first KA one)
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
    last: int = -1  # TPU_MINIMAX_M3_MK_BACKBONE_SEGMENTS=ka: MKB stops after this layer (qkvn=False), the rest served
    # dense sites / MK_MOE_AR full|ag: the served tp_all_reduce_hier layout table ([7, n] i32 rows), () = flat
    ar_tab: tuple = ()
    rh_tab: tuple = ()  # MK_MOE_AR rh: the served tp_all_reduce_rh layout table ([13, n] i32 rows)


def plan_of(model: Any) -> Plan | None:
    return model.__dict__.get(PLAN_ATTR)


def applies(model: Any, num_tokens: int) -> bool:
    """Whether this step runs the MKB backbone (a shape guard in the trace): a decode step of whole 8-row tiles
    of at most MAX_TOKENS rows, with the caches bound."""
    from vllm.forward_context import get_forward_context

    from vllm_torchtpu.models.minimax_m3.kernels import msa_indexer

    plan = plan_of(model)
    # no T % 8 test: a divisibility guard on the symbolic T would specialize the compile range's trace
    if plan is None or plan.mode == "layout" or not 0 < num_tokens <= MAX_TOKENS:
        return False
    attn = plan.sites[0].layer.self_attn
    md = get_forward_context().attn_metadata
    if not isinstance(md, dict) or attn.kv_cache.kv_cache.numel() == 0:
        return False
    num_seqs = md[attn.kv_cache.prefix].seq_lens.shape[0]
    return not msa_indexer.is_prefill_step(num_tokens, num_seqs, attn.decode_rows)


_HOLDER: dict = {}
_TALLY: dict = {"mkb": {}, "served": {}, "n": 0}
TALLY_EVERY = 2000


def plan_holder(model: Any) -> Any:
    """The module carrying the MKB plan: ``model`` itself, or (the runner's top-level model) the inner submodule
    arm() put it on (looked up once per model)."""
    if PLAN_ATTR in model.__dict__:
        return model
    key = id(model)
    if key not in _HOLDER:
        mods = getattr(model, "modules", None)
        _HOLDER[key] = next((m for m in mods() if PLAN_ATTR in m.__dict__), None) if callable(mods) else None
    return _HOLDER[key]


def tally(model: Any, num_tokens: int) -> None:
    """Host-side step count by padded token count: MKB vs served (inside the step's forward context, as the
    trace's applies()); one "[mkb] step tally" line every TALLY_EVERY steps."""
    holder = plan_holder(model)
    if holder is None or plan_of(holder) is None:
        return
    side = _TALLY["mkb" if applies(holder, num_tokens) else "served"]
    side[num_tokens] = side.get(num_tokens, 0) + 1
    _TALLY["n"] += 1
    if _TALLY["n"] % TALLY_EVERY == 0:
        m = sum(_TALLY["mkb"].values())
        logger.warning("[mkb] step tally: MKB %d / %d steps (%.1f%%), MKB by T %s, served by T %s", m, _TALLY["n"],
                       100.0 * m / _TALLY["n"], dict(sorted(_TALLY["mkb"].items())),
                       dict(sorted(_TALLY["served"].items())))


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
    mode_ = env.get("TPU_MINIMAX_M3_MK_BACKBONE_MODE", "full") or "full"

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
    if env.get("TPU_MINIMAX_M3_MK_BACKBONE_SEGMENTS", "all").strip().lower() not in SEGMENTS:
        out.append(f"TPU_MINIMAX_M3_MK_BACKBONE_SEGMENTS must be one of {SEGMENTS}")
    if num("TPU_TP_PALLAS_ALL_REDUCE_MAX_BYTES") <= 0:
        out.append("TPU_MINIMAX_M3_MK_BACKBONE needs TPU_TP_PALLAS_ALL_REDUCE_MAX_BYTES > 0 (the Pallas TP "
                   "all-reduce armed on a rank-ordered mesh)")
    if env.get("TPU_MINIMAX_M3_MK_BACKBONE_XLA_STACKS", ""):
        out.append("TPU_MINIMAX_M3_MK_BACKBONE_XLA_STACKS must be empty (o_proj / shared property views pending)")
    if _on(env, "TPU_HOST_PARAMS_AS_GRAPH_ATTRS"):
        out.append("TPU_MINIMAX_M3_MK_BACKBONE needs TPU_HOST_PARAMS_AS_GRAPH_ATTRS off (vLLM piecewise get_attr)")
    if args is not None:
        if not re.search(r"int4_per_token_head", args):
            out.append("TPU_MINIMAX_M3_MK_BACKBONE needs the int4_per_token_head KV cache")
        if not re.search(r"decode[-_]context[-_]parallel[-_]size[= ]+2\b", args):
            out.append("TPU_MINIMAX_M3_MK_BACKBONE needs --decode-context-parallel-size=2")
        if mode_ == "attn" and re.search(r"shard[-_]index[-_]cache", args):
            out.append("TPU_MINIMAX_M3_MK_BACKBONE_MODE=attn refuses a sharded index cache")
    if mode_ != "attn":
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
    if _on(env, "TPU_MINIMAX_M3_MK_BACKBONE_DENSE"):
        out += dense_refusals(env, mode_, num("TPU_MINIMAX_M3_MK_BACKBONE_MAX_TOKENS", 32))
    return out


def dense_refusals(env: Mapping[str, str], mode_: str, max_tokens: int) -> list[str]:
    """TPU_MINIMAX_M3_MK_BACKBONE_DENSE prerequisites: the full mode, and at every decode bucket an in-kernel form
    of the served dense all-reduce (flat / hier; not qar, rh or psum), with the served layer path (no fused
    residual all-reduce)."""
    from vllm_torchtpu.kernels.experimental.mkb import dense_stage

    out = []
    if mode_ != "full":
        out.append("TPU_MINIMAX_M3_MK_BACKBONE_DENSE needs TPU_MINIMAX_M3_MK_BACKBONE_MODE=full")
    if str(env.get("TPU_MINIMAX_M3_FUSED_RESIDUAL_AR", "") or "0").strip().lower() not in ("0", "false", "no", "off"):
        out.append("TPU_MINIMAX_M3_MK_BACKBONE_DENSE needs TPU_MINIMAX_M3_FUSED_RESIDUAL_AR off (the dense call "
                   "runs the served per-layer all-reduces)")
    for t in range(8, max(max_tokens, 8) + 1, 8):
        try:
            dense_stage.served_ar_mode(t, env=env)
        except NotImplementedError as e:
            out.append(f"TPU_MINIMAX_M3_MK_BACKBONE_DENSE: no in-kernel dense all-reduce at T {t}: {e}")
            break
    return out


# ------------------------------------------------------------------------------------------------------- arming
def arm(model: Any) -> int:
    """After mkb_layout.arm and mega_moe.arm (Kernel A statics, qkvn links, the bf16 router copies). Builds the
    plan and every op (Dynamo cannot build a jax_op inside a traced forward). Returns the MKB layer count."""
    from vllm.distributed import get_tp_group

    from vllm_torchtpu.distributed import pallas_all_reduce
    from vllm_torchtpu.layers.adapter import mkb_layout, moe_redundant, moe_tp_dense
    from vllm_torchtpu.models.minimax_m3 import mega_moe, norm_hoist
    from vllm_torchtpu.models.minimax_m3.model import MiniMaxM3Model

    if mode() == "layout":
        return 0
    t0 = time.perf_counter()
    if bad := env_refusals(os.environ):
        raise RuntimeError("TPU_MINIMAX_M3_MK_BACKBONE: " + "; ".join(bad))
    inner = next((m for m in model.modules() if isinstance(m, MiniMaxM3Model)), None)
    if inner is None:
        raise RuntimeError("TPU_MINIMAX_M3_MK_BACKBONE: no MiniMaxM3Model")
    tp = get_tp_group()
    armed = pallas_all_reduce.armed_for(tp.ranks)
    if armed is None or not armed.rank_ordered:
        raise RuntimeError("TPU_MINIMAX_M3_MK_BACKBONE: needs the Pallas TP all-reduce armed on a rank-ordered mesh")
    layers = list(inner.layers)
    if mode() == "attn":
        return _arm_attn(inner, layers, armed, tp.world_size, t0)
    ka = [i for i, ly in enumerate(layers) if mega_moe.OP_ATTR in ly.__dict__]
    if not ka:
        raise RuntimeError("TPU_MINIMAX_M3_MK_BACKBONE: no Kernel A layer (TPU_MINIMAX_M3_MEGA_MOE_MAX_TOKENS)")
    if "qkvn" not in mega_moe.options():
        raise RuntimeError("TPU_MINIMAX_M3_MK_BACKBONE: needs TPU_MINIMAX_M3_MEGA_MOE_OPTS qkvn")
    first = ka[0]
    stats = mkb_layout.stats()
    restacked = _restacked()
    moe_offset = int(stats.get("ep_moe_offset") or 0) if restacked else 0
    stack = tuple(n for n, g in _XLA_STACK.items() if mkb_layout.has(g))
    for n in stack:
        if n in ("o_s", "s1", "s2") and mkb_layout.stack(_XLA_STACK[n]).dtype != torch.float32:
            raise RuntimeError(f"TPU_MINIMAX_M3_MK_BACKBONE: stack {_XLA_STACK[n]} is not f32")
    sites, norm_keys = [], {}
    dense_on = bool(getattr(envs, "TPU_MINIMAX_M3_MK_BACKBONE_DENSE", False))
    if dense_on:
        sites = _dense_sites(layers, first, norm_keys)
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
            kind, l0 = "ka", (int(mkb_layout.ka_row(routed)) if restacked else i - first)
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
            offs.append((n, int(mkb_layout.row(mod, _XLA_STACK[n])) - l0))
        nxt = layers[i + 1] if i + 1 < len(layers) else ly
        noffs, nkeys = _norm_rows(ly, nxt, l0, "full")
        if noffs and any(norm_keys.setdefault(k, v) != v for k, v in nkeys.items()):
            raise RuntimeError("TPU_MINIMAX_M3_MK_BACKBONE: a norm group spans two norm_hoist stacks")
        sites.append(LayerSite(i, ly, kind, int(attn.scale_row0), l0, nxt, tuple(offs) + noffs))
    last = _segment_last(sites, envs.TPU_MINIMAX_M3_MK_BACKBONE_SEGMENTS)
    if last >= 0:
        sites = [s for s in sites if s.idx <= last]
        logger.warning("[mkb] TPU_MINIMAX_M3_MK_BACKBONE_SEGMENTS=%s: MKB layers %d..%d, the rest served",
                       envs.TPU_MINIMAX_M3_MK_BACKBONE_SEGMENTS, sites[0].idx, sites[-1].idx)
    plan = Plan(first=sites[0].idx, sites=sites, mesh=armed.mesh, axis=armed.mesh.axis_names[0], n=tp.world_size,
                mode=mode(), stack=stack, aux=tuple(getattr(inner, "aux_hidden_state_layers", ()) or ()),
                norm_keys=norm_keys, last=last,
                ar_tab=_ar_tab(armed) if dense_on or set(moe_ar_map().values()) - {"rh"} else (),
                rh_tab=_ar_tab(armed, 6) if "rh" in moe_ar_map().values() else ())
    plan.prologue_op = _build_prologue_op(plan)
    plan.groups = _groups(sites, set(plan.aux), max(1, int(envs.TPU_MINIMAX_M3_MK_BACKBONE_NL)))
    for g in plan.groups:
        key = _group_key(plan, g, moe_offset)
        if key not in plan.ops:
            plan.ops[key] = _build_group_op(plan, g, moe_offset)
    inner.__dict__[PLAN_ATTR] = plan
    logger.warning("[mkb] TPU_MINIMAX_M3_MK_BACKBONE=1 mode %s: layers %d..%d (%d Kernel A, %d EP) in %d calls %s, "
                   "%d compiled variants, stacks %s, decode T <= %d (T %% 8 == 0); armed in %.1f s", plan.mode, plan.first,
                   len(layers) - 1, sum(s.kind == "ka" for s in sites), sum(s.kind == "ep" for s in sites),
                   len(plan.groups), [f"{g[0][0].idx}-{g[0][-1].idx}{'' if g[1] else '*'}" for g in plan.groups],
                   len(plan.ops), list(stack) or "-", MAX_TOKENS, time.perf_counter() - t0)
    if dense_on:
        from vllm_torchtpu.kernels.experimental.mkb import dense_stage

        dg = [g for g in plan.groups if g[0][0].kind == "dense"]
        logger.warning("[mkb] TPU_MINIMAX_M3_MK_BACKBONE_DENSE=1: dense layers %d..%d as layers_call(moe=dense) in %d "
                       "calls %s, the last runs layer %d's input norm + qkv in-kernel (qkvn handoff); AR %s",
                       dg[0][0][0].idx, dg[-1][0][-1].idx, len(dg), [f"{g[0][0].idx}-{g[0][-1].idx}" for g in dg],
                       first, {t: dense_stage.served_ar_mode(t, n=plan.n) for t in range(8, MAX_TOKENS + 1, 8)})
    return len(sites)


def _dense_sites(layers: list, first: int, norm_keys: dict) -> list:
    """TPU_MINIMAX_M3_MK_BACKBONE_DENSE: one site per dense layer before the first Kernel A layer (kind "dense",
    l0 = the decoder id: only the norm stacks are read by row)."""
    from vllm_torchtpu.models.minimax_m3 import norm_hoist

    out = []
    for i in range(first):
        ly = layers[i]
        attn = ly.self_attn
        if getattr(ly, "is_moe_layer", False) or getattr(ly, "mlp", None) is None:
            raise RuntimeError(f"TPU_MINIMAX_M3_MK_BACKBONE_DENSE: layer {i} before the first Kernel A layer is not a "
                               "dense MLP layer")
        if getattr(attn, norm_hoist.QK_TABLE, None) is None:
            raise RuntimeError("TPU_MINIMAX_M3_MK_BACKBONE: needs TPU_MINIMAX_M3_NORM_WEIGHT_HOIST (the q/k table)")
        if attn.scale_cache is None or attn.dcp_size != 2:
            raise RuntimeError("TPU_MINIMAX_M3_MK_BACKBONE: needs the int4 KV caches with DCP 2")
        mlp = ly.mlp
        for lin in (mlp.gate_up_proj, mlp.down_proj):
            if lin.weight.dtype != torch.float8_e4m3fn or getattr(lin, "weight_scale", None) is None:
                raise RuntimeError(f"TPU_MINIMAX_M3_MK_BACKBONE_DENSE: layer {i} dense MLP is not e4m3 + scale")
        nxt = layers[i + 1]
        eps = float(ly.post_attention_layernorm.variance_epsilon)
        if float(nxt.input_layernorm.variance_epsilon) != eps:
            raise RuntimeError("TPU_MINIMAX_M3_MK_BACKBONE_DENSE: the two norms of a dense layer differ in eps")
        noffs, nkeys = _norm_rows(ly, nxt, i, "full")
        if noffs and any(norm_keys.setdefault(k, v) != v for k, v in nkeys.items()):
            raise RuntimeError("TPU_MINIMAX_M3_MK_BACKBONE: a norm group spans two norm_hoist stacks")
        out.append(LayerSite(i, ly, "dense", int(attn.scale_row0), i, nxt, noffs))
    return out


def moe_ar_map() -> dict:
    """TPU_MINIMAX_M3_MK_MOE_AR "T:mode,..." -> {padded T: mode}, mode full | ag (two-level) | rh (recursive
    halving, bf16); unlisted T: flat (the served Kernel A form)."""
    out = {}
    for item in str(envs.TPU_MINIMAX_M3_MK_MOE_AR or "").split(","):
        if not item.strip():
            continue
        t, _, mode = item.partition(":")
        if mode not in ("full", "ag", "rh"):
            raise ValueError(f"TPU_MINIMAX_M3_MK_MOE_AR={envs.TPU_MINIMAX_M3_MK_MOE_AR!r}: T:full|ag|rh,...")
        out[int(t)] = mode
    return out


def moe_ar_at(t: int, c: Any) -> tuple:
    """(mode, layout table) of a Kernel A / EP call's all-reduces at padded T, or (None, ()) for flat."""
    mode = moe_ar_map().get(int(t))
    if mode is None:
        return None, ()
    tab = c.rh_tab if mode == "rh" else c.ar_tab
    if not tab:
        raise RuntimeError(f"TPU_MINIMAX_M3_MK_MOE_AR {t}:{mode}: the served {mode} all-reduce is not armed "
                           "(no layout table)")
    return mode, tab


def _ar_tab(armed: Any, at: int = 5) -> tuple:
    """The served Pallas all-reduce's two-level layout table (pallas_all_reduce._hier_table), as nested tuples, or
    () when the hier kernel is not armed (the dense calls then take the flat protocol only)."""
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
        sites.append(LayerSite(i, ly, "attn", int(attn.scale_row0), i, ly, offs + noffs))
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


DENSE_NL_MAX = 3  # layers_call(moe=DENSE) layers per call (the VMEM of the dense weight region, D3)


def _groups(sites: list, aux: set, nl_max: int) -> list:
    """(sites, qkvn) per MKB call: up to nl_max consecutive layers of one segment, aligned to layer id % nl_max
    (so the scale-row pattern repeats: one compiled variant per segment), a group ending where an aux hidden state
    is read; a segment's last layer before the next segment runs alone with qkvn=False (the served front of the
    next layer follows, bitwise to served)."""
    segs, out = [], []
    for s in sites:
        if segs and segs[-1][-1].kind == s.kind:
            segs[-1].append(s)
        else:
            segs.append([s])
    for k, seg in enumerate(segs):
        cur = []
        # dense (layers_call moe=DENSE): at most DENSE_NL_MAX layers per call, always qkvn (its last layer runs the
        # first Kernel A layer's input norm + qkv in-kernel, as served Kernel A layers do for the next layer)
        dense = seg[0].kind == "dense"
        cap = min(nl_max, DENSE_NL_MAX) if dense else nl_max
        for j, s in enumerate(seg):
            # a segment's last layer runs alone with qkvn=False: before the next segment (its served front) and
            # the model's last layer (the served final norm; no stand-in next layer, whose norm row would break
            # the group's consecutive stack rows)
            if j == len(seg) - 1 and not dense:
                if cur:
                    out.append((tuple(cur), True))
                    cur = []
                out.append(((s,), False))
                continue
            cur.append(s)
            if len(cur) == cap or (s.idx + 1) % nl_max == 0 or (s.idx + 1) in aux:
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
    if s.kind == "dense":
        act = s.layer.mlp.act_fn
        return ("dense", plan.mode, s.row0, s.offsets, float(s.layer.post_attention_layernorm.variance_epsilon),
                (act.swiglu_limit, act.alpha, act.beta), plan.ar_tab)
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
    stacked, stack_keys = set(), set(plan.norm_keys.values())
    norm = getattr(inner, "norm", None)
    mods = [m for s in plan.sites for m in s.layer.modules()]
    mods += list(norm.modules()) if isinstance(norm, torch.nn.Module) else []
    for m in mods:
        for n, (key, _) in m.__dict__.get(norm_hoist._ROW, {}).items():
            stack_keys.add(key)
            if m._buffers.get(n) is not None:
                stacked.add(id(m._buffers[n]))
    for s in plan.sites:
        ly, attn = s.layer, s.layer.self_attn
        for _, t in ly.named_parameters():
            add(t)
        for _, t in ly.named_buffers():
            if id(t) not in stacked:
                add(t)
        add(attn.kv_cache.kv_cache)
        add(attn.index_cache.kv_cache)
        add(attn.scale_cache.kv_cache)
    for g in sorted(mkb_layout._STACKS):
        add(mkb_layout._STACKS[g])
    for k in sorted(stack_keys):
        add(norm_hoist._STACKS[k])
    # step buffers the served Kernel A / MoE path reads and the MKB path may not (or reads elsewhere)
    from vllm.distributed import get_tp_group

    from vllm_torchtpu.distributed import pallas_all_reduce
    from vllm_torchtpu.layers.adapter import token_padding

    add(pallas_all_reduce.armed_rank(get_tp_group().ranks))
    state = token_padding._padding_state
    if isinstance(state, token_padding.TokenPaddingState):
        # Appended without the id() dedupe (no other operand is this tensor): a
        # Dynamo-guarded trace (TPU_MINIMAX_M3_WHOLE_STEP) ID-matches what id() reads,
        # and TPU_HOST_TOKEN_PADDING_REUSE points the mask at another tensor per row
        # split and frees the least recent, which dropped the region's programs.
        out.append(state.local_padding_mask)
    return out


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
                jnp.zeros((plan.q_pad,), I32), jnp.zeros((plan.max_tiles,), I32))

    return fn


def _at_tmax(shapes):
    """The step shapes with T = MAX_TOKENS (every prologue output's size is monotone in T)."""
    shapes = list(shapes)
    i = META_IN.index("positions")
    shapes[i] = jax.ShapeDtypeStruct((MAX_TOKENS,), shapes[i].dtype)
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
        shapes = [jax.ShapeDtypeStruct((MAX_TOKENS,) if i in (ipos, ipad) else tuple(int(d) for d in a.shape),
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

    moe = ly.ATTN if plan.mode == "attn" else ly.DENSE if s.kind == "dense" else (None if s.kind == "ka" else "ep")
    stack = tuple(n for n, _ in s.offsets) if plan.mode == "full" else tuple(
        n for n, _ in s.offsets if n in ("o_w", "o_s", "qk_tab"))
    unstack = () if moe in (ly.ATTN, ly.DENSE) or _restacked() else (ly.STACKED if moe is None else ly.EP_STACKED)
    per, stk = ly.operand_groups(moe, stack, unstack)
    return moe, stack, per, stk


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
    swiglu: tuple = ()  # dense: the MLP's SwiGLU-OAI (limit, alpha, beta)
    ar_tab: tuple = ()  # dense / MK_MOE_AR full|ag: Plan.ar_tab (the served hier all-reduce layout table), () = flat only
    rh_tab: tuple = ()  # MK_MOE_AR rh: Plan.rh_tab


def _nl(c: SiteCfg) -> int:
    return len(c.row0s) or 1


def _site_cfg(plan: Plan, s: LayerSite, moe_offset: int) -> SiteCfg:
    attn = s.layer.self_attn
    sm_scale, topk, init_blocks, local_blocks = attn.msa_config
    from_scores = dict(init_blocks=int(init_blocks), local_blocks=int(local_blocks),
                       depth=int(envs.TPU_MINIMAX_M3_DCP_CANDIDATES_SLOTS))
    moe_kind, stack, per_names, stk_names = _layer_names(plan, s)
    if s.kind == "dense":
        act = s.layer.mlp.act_fn
        return SiteCfg(
            kind="dense", moe_kind=moe_kind, row0=s.row0, axis=plan.axis, n=plan.n, hq=int(attn.num_heads),
            d=int(attn.head_dim), dcp=int(attn.dcp_size), sm_scale=float(sm_scale), topk=int(topk),
            from_scores=tuple(sorted(from_scores.items())), stack=stack, per_names=per_names, stk_names=stk_names,
            offsets=s.offsets, qkvn_eps=float(s.nxt.input_layernorm.variance_epsilon), opts=frozenset(), topk_e=0,
            routed_scale=1.0, eps=float(s.layer.post_attention_layernorm.variance_epsilon),
            plus_one=getattr(s.layer.post_attention_layernorm, "_hoisted_weight_f32", None) is None,
            plus_one2=getattr(s.nxt.input_layernorm, "_hoisted_weight_f32", None) is None, moe_offset=0,
            decode_rows=int(attn.decode_rows),
            swiglu=(float(act.swiglu_limit), float(act.alpha), float(act.beta)), ar_tab=plan.ar_tab)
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
        ar_tab=plan.ar_tab if s.kind in ("ka", "ep") else (), rh_tab=plan.rh_tab if s.kind in ("ka", "ep") else ())


LAYER_FIXED = SMEM_NAMES + ("l0", "qkv", "res", "cos_sin", "table", "words", "pos", "mask", "sl", "bt", "cu", "dr",
                            "hadamard", "pages", "slots", "q_pad", "max_tiles")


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
    from vllm_torchtpu.kernels.experimental.mkb import layer as ly
    from vllm_torchtpu.kernels.experimental.mkb.layer_adapter import _s_table
    from vllm_torchtpu.models.minimax_m3.kernels import (
        msa_dcp_fused,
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
        sl, bt, cu, dr, hadamard, pages, slots, q_pad, max_tiles = (next(it) for _ in range(9))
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
        kv0, idx0 = pers[0]["kv"], pers[0]["idx"]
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
        wps, fps = [], []
        for pl_, r0 in zip(pers, row0s):
            wps.append(msa_write.write_fp4_runs(pl_["kv"], pl_["idx"], pl_["sc"], r0, k0, k0, k0[:, 0], pages,
                                                slots, max_runs=max_runs, parts=True))
            fps.append(msa_dcp_fused.fused_attend_and_merge(
                dr, jnp.zeros((c.hq, t, c.d), BF16), pl_["kv"], jnp.zeros((t, 1, pps), F32), sl, bt, cu,
                msa_fp4.with_row0(pl_["sc"], r0), hadamard, axis=attn_stage.dcp_partner(c.axis), dcp=c.dcp,
                sm_scale=c.sm_scale, topk=c.topk, from_scores=dict(c.from_scores), parts=True,
                interpret=c.interpret))
        idx = per["idx"]
        isc = indexer_loop.scratch_shapes(idx.shape, idx.dtype, table.shape, table.dtype)[0]
        w1 = per["w1"] if "w1" in per else stk.get("w1")

        def grp(nm):  # a STACKED / EP_STACKED group's one-layer view (stacked: drop the leading L)
            return per[nm] if nm in per else stk[nm][0]
        moe, kp, dkw, extra_smem = None, None, {}, []
        # Kernel A / EP: both in-kernel all-reduces flat (the served Kernel A form) , two-level or RH (MK_MOE_AR)
        mhier, mtab = (None, ()) if c.moe_kind in (ly.ATTN, ly.DENSE) else moe_ar_at(t, c)
        if mhier:
            dkw = dict(moe_hier=mhier)
            extra_smem = [jnp.asarray(mtab, I32)]
        if c.moe_kind == ly.ATTN:
            moe = ly.ATTN
        elif c.moe_kind == ly.DENSE:
            from vllm_torchtpu.kernels.experimental.mkb import dense_stage

            moe = ly.DENSE
            # the served protocol of this step's all-reduce (pallas_all_reduce._body at the real T rows; the call
            # runs it on the 8-row padded tile, each element summed in the same order)
            ar = dense_stage.served_ar_mode(t_real, h, c.n)
            if ar != "flat" and not c.ar_tab:
                raise RuntimeError(f"mkb dense: served all-reduce {ar} at T {t_real} but no hier layout table")
            dkw = dict(tp=c.n, rank_axis=c.axis, dense_ar=ar, dense_i=int(per["w2"].shape[0]), swiglu=c.swiglu,
                       eps=c.eps)
            tab = c.ar_tab or ((0,) * c.n,) * 7
            extra_smem = [jnp.asarray(tab, I32)]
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
                            max_tiles=max_tiles.shape[0], pages_per_seq=pps, max_runs=max_runs,
                            e=mk_e(per, stk) or (128 if moe == ly.DENSE else 0),
                            is2=int(w1.shape[-1]) if w1 is not None else 0, **dkw)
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
def _site_operands(plan: Plan, s: LayerSite, moe_offset: int) -> tuple[dict, dict]:
    """(per-layer, stacked) torch operands of a site, by mkb name."""
    from vllm_torchtpu.layers.adapter import mkb_layout
    from vllm_torchtpu.models.minimax_m3 import mega_moe, norm_hoist

    _, _, per_names, stk_names = _layer_names(plan, s)
    ly_, attn = s.layer, s.layer.self_attn
    moe = getattr(ly_, "block_sparse_moe", None)
    # dense sites: the MLP's gate_up / down in the shared expert's operand slots (w1 / s1, w2 / s2)
    shared = ly_.mlp if s.kind == "dense" else moe.shared_experts
    norm = ly_.post_attention_layernorm
    nn2 = s.nxt.input_layernorm
    nlin = s.nxt.self_attn.qkv_proj
    src = dict(
        qk_tab=lambda: norm_hoist._stacked(attn, norm_hoist.QK_TABLE), kv=lambda: attn.kv_cache.kv_cache,
        idx=lambda: attn.index_cache.kv_cache, sc=lambda: attn.scale_cache.kv_cache,
        o_w=lambda: attn.o_proj.weight, o_s=lambda: attn.o_proj.weight_scale,
        norm_w=lambda: norm_hoist._stacked(norm, norm_hoist._WEIGHT) if getattr(norm, norm_hoist._WEIGHT, None)
        is not None else norm.weight,
        bias=lambda: moe.e_score_correction_bias,
        s1=lambda: shared.gate_up_proj.weight_scale, s2=lambda: shared.down_proj.weight_scale,
        w1=lambda: shared.gate_up_proj.weight, w2=lambda: shared.down_proj.weight,
        nw2=lambda: norm_hoist._stacked(nn2, norm_hoist._WEIGHT) if getattr(nn2, norm_hoist._WEIGHT, None)
        is not None else nn2.weight,
        wq=lambda: nlin.weight, sq=lambda: nlin.weight_scale, gate_w=lambda: mega_moe.router_weight(moe))
    if not _restacked() and s.kind != "dense":  # RESTACK=0: the layer's own stacked-group tensors, per layer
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
        elif nm in _NORM_STACK_MUL:
            stk[nm] = norm_hoist._STACKS[plan.norm_keys[nm]]
        else:
            stk[nm] = mkb_layout.stack(_XLA_STACK[nm])
    return per, stk


def forward(inner: Any, positions: torch.Tensor, hidden_states: torch.Tensor, residual: torch.Tensor | None,
            aux_hidden_states: list) -> torch.Tensor:
    """Layers plan.first.. of a decode step. `hidden_states` / `residual`: the served stream entering layer
    plan.first (its input norm not yet applied). Returns the model's final normed hidden states."""
    from vllm.forward_context import get_forward_context

    from vllm_torchtpu.layers.adapter import mkb_layout
    from vllm_torchtpu.models.minimax_m3 import mega_moe

    plan = plan_of(inner)
    attn0 = plan.sites[0].layer.self_attn
    t = hidden_states.shape[0]
    qkv, residual = _front(plan.sites[0].layer, hidden_states, residual, t)
    md = get_forward_context().attn_metadata[attn0.kv_cache.prefix]
    pad = mega_moe._padding(t, positions.device)
    po = plan.prologue_op(md.seq_lens, md.block_tables, md.query_start_loc, md.request_distribution, positions,
                          attn0.dcp_rank, attn0.rotary_emb._match_cos_sin_cache_dtype(qkv), pad,
                          attn0.kv_cache.kv_cache, attn0.index_cache.kv_cache)
    p = dict(zip(PLAN_OUT, po))
    moe_offset = int(mkb_layout.stats().get("ep_moe_offset") or 0)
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
                          attn.hadamard, p["pages"], p["slots"], p["q_pad"], p["max_tiles"],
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


def begin_step(inner: Any, positions: torch.Tensor, like: torch.Tensor) -> dict:
    """Tier A (mode attn): the step's prologue, once, for every layer's attention call. `like`: a tensor in the
    activation dtype (the rotary cache is read in it, as the served norm_rope_heads does)."""
    from vllm.forward_context import get_forward_context

    from vllm_torchtpu.models.minimax_m3 import mega_moe

    plan = plan_of(inner)
    attn0 = plan.sites[0].layer.self_attn
    t = positions.shape[0]
    md = get_forward_context().attn_metadata[attn0.kv_cache.prefix]
    po = plan.prologue_op(md.seq_lens, md.block_tables, md.query_start_loc, md.request_distribution, positions,
                          attn0.dcp_rank, attn0.rotary_emb._match_cos_sin_cache_dtype(like),
                          mega_moe._padding(t, positions.device), attn0.kv_cache.kv_cache,
                          attn0.index_cache.kv_cache)
    # the call reads (and returns) a residual it does not change in attention-only mode: any [T, H] rows
    # (an existing [T, H] activation: allocating from the symbolic T would add a SymInt graph input only this trace
    # has, and the compile range's traces would take different inputs)
    res0 = like
    return {"plan": plan, "p": dict(zip(PLAN_OUT, po)), "res0": res0}


def attn_forward(attn: Any, step: dict, qkv: torch.Tensor) -> torch.Tensor:
    """Tier A: one layer's attention chain as an MKB call -> o_proj output (all-reduced when the o_proj reduces,
    as the served RowParallelLinear does; the partial under Kernel A's _o_proj_partial)."""
    from vllm.distributed import tensor_model_parallel_all_reduce
    from vllm.forward_context import get_forward_context

    plan, p = step["plan"], step["p"]
    s = plan.by_layer[attn.layer_id]
    md = get_forward_context().attn_metadata[attn.kv_cache.prefix]
    per, stk = _site_operands(plan, s, 0)
    _, _, per_names, stk_names = _layer_names(plan, s)
    l0 = torch.full((1,), s.l0, dtype=torch.int32, device=qkv.device)
    op = plan.ops[_site_key(plan, s, 0)]
    partial, _ = op(*[p[nm] for nm in SMEM_NAMES], l0, qkv, step["res0"], p["cos_sin"], p["table"], p["words"],
                    p["pos"], p["mask"], md.seq_lens, md.block_tables, md.query_start_loc, attn.dcp_rank,
                    attn.hadamard, p["pages"], p["slots"], p["q_pad"], p["max_tiles"],
                    *[per[nm] for nm in per_names], *[stk[nm] for nm in stk_names])
    if attn.o_proj.reduce_results:
        partial = tensor_model_parallel_all_reduce(partial)
    return partial
