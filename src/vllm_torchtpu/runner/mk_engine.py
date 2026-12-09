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
"""Decode megakernel adapter (TPU_MK_ENGINE).

Runs a verify step through one step program per row bucket instead of the
stock backbone. The program is the stock embedding, one op over the 78 main
layers, and the stock final norm. The op takes the residual stream split by
columns (this rank's hidden / TP columns of every row) beside a gathered copy,
the step's runtime tables, caller-allocated buffers, and returns the last
layer's (hidden, residual) rows, which the stock norm sums and normalizes.

Runner contract (runner/tpu_runner.py):
- `maybe_create` at the end of load_model: None unless TPU_MK_ENGINE is set;
- `warmup` at the end of capture_model: binds the KV caches, allocates the
  op's buffers once (sized for the largest bucket), builds and compiles each
  bucket's program through the dummy forward under no_grad, as serving runs
  it, replays it and counts compiles; no step is admitted before this ends.
  For an op that reads only its tables (`reads_tables_only`) the dummy step's
  tables come from verify-shaped metadata with each request on its own pages
  (`WarmStep`);
- `begin_step` once per execute_model, before the forward: classifies the
  step from the scheduler output (mk_tables.classify_step; identical on every
  rank) and counts every decline under its reason;
- `try_forward` inside forward_model: runs the admitted step's program and
  returns its hidden states, or None for the stock backbone;
- `attach_host_read` in sample_tokens, with the step's sampled-token copy: the
  cut op's flag rows of every rank (the union's counts, ruling 120.2, the
  own-token patch's flags, design 23.4, and the row quarantine's rows with
  layer 0's entry mask, spec-rowquar), copied to the host behind the step,
  are checked once that copy has landed, and a raised flag stops the engine.
  With them, every admitted step's exit: each row's count of finite elements,
  reduced on the device behind the step and copied the same way; a live row
  short of its width (a NaN or an infinity) stops the engine, logged as
  MK_NONFINITE with the bucket and the live count (`_finite_check`). Each
  bucket's warm-up runs the reduction's control and prices it
  (MK_FINITE_CTL, `_finite_warm`).

Where a bucket's op returns the row quarantine's rows, its step program also
applies the kernel's row test to layer 0's rows (mk_tables.entry_quarantine):
a failing row is zeroed before the op lays the rows through the first layer's
input norm, and the step returns the mask of failing live rows beside its
hidden states, which the step's flag read takes.

Each bucket's program is compiled the way vLLM compiles the backbone (vLLM's
compile wrapper, guards dropped, the TPU compiler adaptor), with only that
bucket among its compile sizes and its own folder in the compile cache under
VLLM_CACHE_ROOT, which persists across engine starts. Its graph is static at
the bucket: nothing is marked dynamic. With guards dropped nothing checks the
shapes it runs with, so `try_forward` declines a call whose token or metadata
shapes differ from the warmed ones ('shape').

The runtime tables (mk_tables.fill_tables) are filled inside the program from
the attention metadata on the device. Every call also counts, into a device
buffer, the rows whose table position differs from the runner's positions and
whose page write differs from the engine writer's (mk_tables.check_counts);
`status()` reads it.

With TPU_MK_CUT_SHARE_ORDER, an admitted step's requests reach the cut op's
index shares in the share-balanced order (mk_tables.share_order over each
request's index scan tiles), computed in `begin_step` from the scheduler's
sequence lengths (alike on every rank) and handed to the program as an order
operand: the program lays the step's tokens, positions and metadata in that
order before the tables and puts its output rows back in batch order
(`run_step`). Flags and read-backs name requests by batch index. A key that
deals by "group_extent" (mk_tables.ShareScan.deal: share p from a run-time
first slot, by the index's group work) takes the deal and its share bounds in
that operand; the deal is made again only when a request joins or finishes
(`_step_deal`), and its host time a step is kept (`DealTime`, the
"mk_share_deal" host phase).

`alternate` arms two-step alternation probes (runner/mk_alternate.py): a
megakernel verify step followed by a stock one on the same sequences, and the
reverse, each against the stock path, on admitted steps counted from the
idle engine.

Ops (TPU_MK_ENGINE_OP):
- "standin": the stock decoder layers called inside the op, reading the
  positions from the tables; it reads none of the op's buffers, weights or
  caches through the operand list. It proves the plumbing and has to match
  the stock backbone.
- "program": the composed decode program (runner/mk_program.py).
- "cut": the cut step, 22 parts and their SparseCore calls (design 23.1;
  runner/mk_program.py CutOp).
"""

from __future__ import annotations

import copy
import dataclasses
import hashlib
import json
import os
import threading
import time
from collections import OrderedDict
from typing import Any

import torch

from vllm_torchtpu import mk_envs as envs
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.runner import host_phases, step_record
from vllm_torchtpu.runner import mk_tables as MT
from vllm_torchtpu.runner import share_deal_fast as SDF
from vllm_torchtpu.runner import share_order as SO

logger = init_logger(__name__)

N_SCRATCH = 4
# Column segments of the exit's hidden the read-back's cosine against stock
# is taken over (_exit_rows).
EXIT_SEGMENTS = 8
# A bucket's op facts in `status` (mk_program.CutOp.info).
OP_STATUS_KEYS = (
    "op_name",
    "export_key",
    "registered",
    "bind_s",
    "build_s",
    "weights_s",
    "weights_bytes_laid",
    "weights_bytes_shared",
    "rotary_bytes_laid",
    "rotary_bytes_shared",
    "rotary_dtype",
    "engine_operands",
    "engine_bytes",
    "engine_content",
    "scratch_bytes",
    "index_pools",
    "exit",
    "step_flags",
    "guard_rows",
)


def parse_rows(value: str) -> list[int]:
    rows = sorted({int(x) for x in value.split(",") if x.strip()})
    bad = [r for r in rows if r <= 0 or r % MT.ROWS_PER_REQ]
    if not rows or bad:
        raise ValueError(
            f"TPU_MK_ENGINE_ROWS={value!r}: need positive multiples of "
            f"{MT.ROWS_PER_REQ}"
        )
    return rows


def padded_rows(paddings: list[int], tokens: int) -> int:
    """The runner's token bucket for `tokens` (its `_get_padded_token_len`)."""
    for p in sorted(paddings):
        if p >= tokens:
            return int(p)
    return int(tokens)


def request_views(runner: Any, scheduler_output: Any) -> list[MT.ReqView]:
    """classify_step's view of a scheduler output and the runner's requests."""
    ns = scheduler_output.num_scheduled_tokens
    spec = scheduler_output.scheduled_spec_decode_tokens or {}
    cached = scheduler_output.scheduled_cached_reqs
    sched_computed = dict(zip(cached.req_ids, cached.num_computed_tokens))
    new_ids = {r.req_id for r in scheduler_output.scheduled_new_reqs}
    ib = runner.input_batch
    out = []
    for req_id, n in ns.items():
        i = ib.req_id_to_index[req_id]
        computed = int(ib.num_computed_tokens_cpu[i])
        in_prompt = req_id in new_ids or computed < int(ib.num_prompt_tokens[i])
        upper = int(sched_computed.get(req_id, computed)) + int(n)
        out.append(MT.ReqView(int(n), len(spec.get(req_id) or ()), in_prompt, upper))
    return out


def batch_seqs(runner: Any, scheduler_output: Any) -> list[int] | None:
    """Each scheduled request's sequence length with the step's tokens as the
    scheduler counts them (`request_views`' ctx_upper), by the request's place
    in the input batch, the order the attention metadata lays the requests
    in; None where the scheduled requests are not the batch's first ones."""
    ns = scheduler_output.num_scheduled_tokens
    cached = scheduler_output.scheduled_cached_reqs
    sched_computed = dict(zip(cached.req_ids, cached.num_computed_tokens))
    ib = runner.input_batch
    index, batch_computed = ib.req_id_to_index, ib.num_computed_tokens_cpu
    out: list[int | None] = [None] * len(ns)
    for req_id, n in ns.items():
        i = index[req_id]
        if i >= len(out):
            return None
        computed = sched_computed.get(req_id)
        if computed is None:
            computed = batch_computed[i]
        out[i] = int(computed) + int(n)
    if any(x is None for x in out):
        return None
    return [int(x) for x in out if x is not None]


class StandinOp:
    """The stock decoder layers wrapped as the op."""

    name = "standin"
    # The stock layers read the runner's attention metadata and padding state,
    # which are laid for the runner's own token bucket.
    pads_rows = False
    # The stock layers read every layer's metadata, so the warm-up step keeps
    # the dummy run's.
    reads_tables_only = False
    # No step flags (mk_program.CutOp.flags).
    flags = None
    # No program spec (mk_program.ProgramOp.spec): no index shares to order.
    spec = None
    # No fill kernel (mk_program.ProgramOp.front).
    front = None

    def scratch_specs(self, max_rows: int) -> list[tuple[tuple[int, ...], torch.dtype]]:
        del max_rows
        return [((1 << 20,), torch.uint8)] * N_SCRATCH

    def refusal(self, backbone: torch.nn.Module) -> str | None:
        """Why the stand-in cannot reproduce this backbone's forward, or None."""
        if backbone.aux_hidden_state_layers:
            return "aux hidden state layers"
        if any(layer.use_sequence_parallel_moe for layer in backbone.layers):
            return "sequence-parallel MoE layers"
        # Set only when prefill_token_split arms the backbone.
        if getattr(backbone, "_tpu_token_split", None) is not None:
            return "prefill token split"
        return None

    def bind(self, backbone: torch.nn.Module, caches: list[torch.Tensor], **kw) -> None:
        del backbone, caches, kw

    def __call__(self, backbone, h_cols, h_full, tables, scratch):
        """DeepseekV2Model.forward's layer loop from the embedding, with the
        positions from the tables."""
        del h_cols, scratch
        positions = tables["row_pos"]
        hidden, residual = h_full, None
        for layer in backbone.layers[backbone.start_layer : backbone.end_layer]:
            hidden, residual = layer(positions, hidden, residual, None)
        return hidden, residual


def _program_op():
    from vllm_torchtpu.runner.mk_program import ProgramOp

    return ProgramOp()


def _cut_op():
    from vllm_torchtpu.runner.mk_program import CutOp

    return CutOp()


OPS = {"standin": StandinOp, "program": _program_op, "cut": _cut_op}


def make_ops(op_name: str, rows: list[int]) -> dict[int, Any]:
    """The op of each row bucket. The cut op is built for one row count, so
    each bucket takes its own op and module (design 23.5), its config
    `TPU_MK_PROGRAM_CONFIG` with "{rows}" replaced by the bucket; a config
    path without "{rows}" is the one op of a single bucket. The other ops
    serve every bucket with one instance."""
    if op_name not in OPS:
        raise ValueError(f"TPU_MK_ENGINE_OP={op_name!r}: one of {sorted(OPS)}")
    if op_name == "cut" and ("{rows}" in envs.TPU_MK_PROGRAM_CONFIG or len(rows) > 1):
        from vllm_torchtpu.runner.mk_program import CutOp

        if "{rows}" not in envs.TPU_MK_PROGRAM_CONFIG:
            raise ValueError(
                f"TPU_MK_ENGINE_ROWS={rows}: the cut op takes one config a bucket, "
                f"TPU_MK_PROGRAM_CONFIG={envs.TPU_MK_PROGRAM_CONFIG!r} has no {{rows}}"
            )
        return {r: CutOp(rows=r) for r in rows}
    op = OPS[op_name]()
    return {r: op for r in rows}


_STEP_MODEL_CLS: Any = None


def exporting_connector(kv_transfer_config: Any) -> str | None:
    """The configured KV connector that can export blocks to a store or a
    peer (a producer or both-ways role, an offloading connector, or either
    under a multi-connector), named with its role, or None."""
    if kv_transfer_config is None:
        return None
    name, role = kv_transfer_config.kv_connector, kv_transfer_config.kv_role
    if role in ("kv_producer", "kv_both") or "Offloading" in str(name):
        return f"{name} ({role})"
    extra = kv_transfer_config.kv_connector_extra_config or {}
    for c in extra.get("connectors", ()):
        sub, sub_role = c.get("kv_connector"), c.get("kv_role")
        if sub_role in ("kv_producer", "kv_both") or "Offloading" in str(sub):
            return f"{sub} ({sub_role}) under {name}"
    return None


def _abs_max(named: dict[str, torch.Tensor], name: str) -> float:
    """The largest |value| of the engine's parameter `name`; one the engine
    does not hold raises by name."""
    if name not in named:
        raise ValueError(f"no {name} among the engine's weights")
    return float(named[name].detach().float().abs().max().item())


def activation_inputs(
    named: dict[str, torch.Tensor], config: Any, layers: Any
) -> dict[int, dict[str, tuple[float, dict[str, float], int]]]:
    """Each layer's MLP bound inputs (MT.check_activation_bounds) from the
    weights as the engine holds them on this rank: the post-attention norm's
    max |gain|, and for each MLP kind of the layer (the dense MLP, the routed
    experts, the shared expert) the max of its gate, up and down scales and
    its intermediate size. Gate and up share one scale tensor, so each takes
    the max of both. A layer with no dense MLP and no routed experts, or with
    routed experts and no shared expert where the model has one, raises."""

    def mx(name: str) -> float:
        return _abs_max(named, name)

    shared_n = int(config.n_shared_experts or 0)
    out: dict[int, dict[str, tuple[float, dict[str, float], int]]] = {}
    for li in layers:
        p = f"model.layers.{li}."
        nw = mx(p + "post_attention_layernorm.weight")
        kinds: dict[str, tuple[float, dict[str, float], int]] = {}
        if p + "mlp.gate_up_proj.weight_scale" in named:
            gu = mx(p + "mlp.gate_up_proj.weight_scale")
            down = mx(p + "mlp.down_proj.weight_scale")
            kinds["dense"] = (
                nw,
                {"gate": gu, "up": gu, "down": down},
                int(config.intermediate_size),
            )
        routed = p + "mlp.experts.routed_experts."
        if routed + "w13_weight_scale_inv" in named:
            gu = mx(routed + "w13_weight_scale_inv")
            down = mx(routed + "w2_weight_scale_inv")
            inter = int(config.moe_intermediate_size)
            kinds["routed"] = (nw, {"gate": gu, "up": gu, "down": down}, inter)
            if shared_n:
                gu = mx(p + "mlp.shared_experts.gate_up_proj.weight_scale")
                down = mx(p + "mlp.shared_experts.down_proj.weight_scale")
                kinds["shared"] = (
                    nw,
                    {"gate": gu, "up": gu, "down": down},
                    inter * shared_n,
                )
        if not kinds:
            raise ValueError(
                f"layer {li}: neither a dense MLP's nor routed experts' scales "
                "among the engine's weights"
            )
        out[int(li)] = kinds
    return out


def query_inputs(
    named: dict[str, torch.Tensor], layers: Any, indexed: Any
) -> dict[int, tuple[dict[str, float], dict[str, float]]]:
    """Each layer's query bound inputs (MT.check_query_bounds) from the
    weights as the engine holds them on this rank: the input norm's and the
    q latent norm's max |gain|, and the largest |weight| after its scale of
    the latent projection, q_b and the absorbed W_UK_T, and on a layer in
    `indexed` (the layers with an index pool) of the indexer's wq_b and its
    fused wk and weights_proj. A parameter the layer's chain needs that the
    engine does not hold raises by name."""
    f8 = MT.ACT_F8_MAX
    out: dict[int, tuple[dict[str, float], dict[str, float]]] = {}
    for li in layers:
        p = f"model.layers.{li}."
        a = p + "self_attn."
        uk = a + "mla_attn.mla_attn.W_UK_T"
        gain = {
            "input": _abs_max(named, p + "input_layernorm.weight"),
            "q_a": _abs_max(named, a + "q_a_layernorm.weight"),
        }
        w = {
            "qkv_a": f8 * _abs_max(named, a + "fused_qkv_a_proj.weight_scale"),
            "q_b": f8 * _abs_max(named, a + "q_b_proj.weight_scale"),
            # (W_UK_T quantized on load carries a scale beside it)
            "uk": _abs_max(named, uk)
            * (_abs_max(named, uk + "_scale") if uk + "_scale" in named else 1.0),
        }
        if li in indexed:
            w["wq_b"] = f8 * _abs_max(named, a + "indexer.wq_b.weight_scale")
            w["wk_weights"] = _abs_max(named, a + "indexer.wk_weights_proj.weight")
        out[int(li)] = (gain, w)
    return out


def step_model_class() -> type:
    """The bucket program's module, defined on first use so that importing
    this file needs no vLLM."""
    global _STEP_MODEL_CLS
    if _STEP_MODEL_CLS is not None:
        return _STEP_MODEL_CLS
    from vllm.compilation.decorators import support_torch_compile
    from vllm.config import VllmConfig
    from vllm.forward_context import get_forward_context

    # Nothing is marked dynamic: `inputs_embeds` is the one listed (vLLM needs
    # one) and the adapter never passes it, so the graph is static at the
    # bucket.
    @support_torch_compile(dynamic_arg_dims={"inputs_embeds": 0})
    class MkStepModel(torch.nn.Module):
        """One row bucket's step: embedding, the op, the final norm."""

        def __init__(
            self,
            *,
            vllm_config: VllmConfig,
            prefix: str = "",
            backbone: torch.nn.Module,
            op: Any,
            geometry: MT.TableGeometry,
            rows: int,
            md_layer: str,
            cols: tuple[int, int],
            check_acc: torch.Tensor,
            member: torch.Tensor,
            entry_test: bool = False,
        ) -> None:
            super().__init__()
            del vllm_config
            # Read by the plugin's compile_prefix patch (vllm_torchtpu/__init__.py):
            # the program's own compile-cache folder, named alike on every start.
            self.prefix = prefix
            self.backbone = backbone
            self.op = op
            self.geometry = geometry
            self.rows = rows
            self.md_layer = md_layer
            self.cols = cols
            self.check_acc = check_acc
            # The DCP member as a device operand (MT.member_operand).
            self.member = member
            # Layer 0's entry test of the row quarantine (run_step); such a
            # step also takes the call's stamp operand.
            self.entry_test = entry_test

        def forward(
            self,
            input_ids: torch.Tensor,
            positions: torch.Tensor,
            scratch: list[torch.Tensor],
            order: torch.Tensor | None = None,
            stamp: torch.Tensor | None = None,
            inputs_embeds: torch.Tensor | None = None,
        ) -> torch.Tensor:
            del inputs_embeds
            md = get_forward_context().attn_metadata[self.md_layer]
            return run_step(self, md, input_ids, positions, scratch, order, stamp)

    _STEP_MODEL_CLS = MkStepModel
    return MkStepModel


def run_step(
    step: Any,
    md: Any,
    input_ids: torch.Tensor,
    positions: torch.Tensor,
    scratch: list[torch.Tensor],
    order: torch.Tensor | None = None,
    stamp: torch.Tensor | None = None,
) -> torch.Tensor:
    """A bucket's step (MkStepModel.forward's body): the tables from the
    attention metadata, the embedding, the op and the final norm. With an
    order operand (TPU_MK_CUT_SHARE_ORDER, mk_tables.order_operand) the
    step's tokens, positions and metadata are laid with the requests at their
    share-order slots before the tables, and the output rows put back in
    batch order; an operand longer than the bucket's two request maps carries
    the deal's share bounds after them (tables["share_bounds"]). With the
    step's `entry_test` (the row quarantine) layer 0's
    rows go through mk_tables.entry_quarantine before the op and the step
    returns (rows, the entry mask in slot order); `stamp`, int32 [1], is the
    call's stamp, which the op's fill lays as tables["stamp"]."""
    seq_lens, qsl, block_tables = md.seq_lens, md.query_start_loc, md.block_tables
    if order is not None:
        input_ids, positions, seq_lens, qsl, block_tables = MT.permute_step(
            order, input_ids, positions, seq_lens, qsl, block_tables, step.rows
        )
    R = step.rows // MT.ROWS_PER_REQ
    if step.op.front is not None:
        # The tables, the table check and the op's operands in one kernel
        # (mk_front); its form takes no share bounds (mk_fill_kernel.refusal).
        tables = step.op.front_tables(
            seq_lens, qsl, block_tables, positions, step.member, stamp
        )
        if "check" in tables:
            step.check_acc.add_(tables["check"])
    else:
        tables = MT.fill_tables(
            seq_lens, qsl, block_tables, step.rows, step.geometry, step.member
        )
        if order is not None and order.shape[0] > 2 * R:
            # (under "group_extent" the operand's tail: each share's first
            # slot, then the live count, which the fill's shares read)
            tables["share_bounds"] = order[2 * R :]
        if stamp is not None:
            tables["stamp"] = stamp
        if envs.TPU_MK_CUT_TABLE_CHECK:
            engine_rows = MT.engine_write_rows(
                seq_lens, qsl, block_tables, step.rows, step.geometry, step.member
            )
            step.check_acc.add_(MT.check_counts(tables, positions, engine_rows))
    h = step.backbone.embed_input_ids(input_ids)
    entry = None
    if step.entry_test:
        h, entry = MT.entry_quarantine(h, tables["row_req"])
    h_cols = h[:, step.cols[0] : step.cols[1]]
    got = step.op(step.backbone, h_cols, h, tables, scratch)
    if isinstance(got, torch.Tensor):
        # The op ran the model's final norm (CutOp's "normed" exit): its rows
        # are the step's output.
        out = got
    else:
        hidden, residual = got
        out, _ = step.backbone.norm(hidden, residual)
    if order is not None:
        out = MT.restore_rows(out, order, step.rows)
    return out if entry is None else (out, entry)


@dataclasses.dataclass
class StepRead:
    """What a step's flag read keeps of its own step: its live rows, each
    scheduled request's id by its input batch index, layer 0's entry mask
    with its host copy and the call's stamp (None where the bucket has no row
    quarantine), and the share deal's bounds under "group_extent"."""

    live_rows: int
    req_ids: dict[int, str]
    entry: tuple[torch.Tensor, torch.Tensor] | None = None
    stamp: int | None = None
    bounds: list[int] | None = None


def finite_counts(out: torch.Tensor) -> torch.Tensor:
    """Counts each row's finite elements (int32 [rows]); a row holding a NaN
    or an infinity counts short of its width."""
    return torch.isfinite(out.reshape(out.shape[0], -1)).sum(dim=-1, dtype=torch.int32)


@dataclasses.dataclass
class FiniteRead:
    """What an admitted step's exit read keeps: the bucket, the live
    requests, the step's ordinal among the admitted steps read, the row
    width, and each row's finite count on the device (held until its copy
    lands) with its host copy."""

    bucket: int
    live: int
    step: int
    width: int
    dev: torch.Tensor
    host: torch.Tensor


# Calls of the exit reduction (and its host copy) MK_FINITE_CTL times at each
# bucket's warm-up, with one wait after them.
FINITE_WARM_CALLS = 50
# Bytes past the device's free bytes the release asks for, so the ask fails
# first and the runtime's out-of-memory retry runs (release_device_hold).
RELEASE_ASK_OVER = 64 << 20


@dataclasses.dataclass
class DealTime:
    """Host time the "group_extent" deal adds to the admitted steps (the
    deal or its reuse in begin_step, and the order operand in the call): the
    steps, the deals made (a request joined or finished), and the time in
    ns, in all, of the steps that dealt, and the most of a step."""

    steps: int = 0
    deals: int = 0
    ns: int = 0
    deal_ns: int = 0
    max_ns: int = 0

    def add(self, ns: int, dealt: bool) -> None:
        self.steps += 1
        self.ns += ns
        self.max_ns = max(self.max_ns, ns)
        if dealt:
            self.deals += 1
            self.deal_ns += ns

    def record(self) -> dict[str, Any]:
        """The totals, with the mean host time a step in ms."""
        return {
            "steps": self.steps,
            "deals": self.deals,
            "mean_ms": round(self.ns / self.steps / 1e6, 4) if self.steps else None,
            "deal_mean_ms": round(self.deal_ns / self.deals / 1e6, 4)
            if self.deals
            else None,
            "max_ms": round(self.max_ns / 1e6, 4),
        }


def form_a_refusal(op: Any, page: int) -> str | None:
    """Why the bucket's key does not give form A (spec-rowquar site D:
    every padding slot of the MLA gather reads page 0, the allocator's null
    block, which no block table names and no writer takes), None where it
    does: its builder's gather lacks the zero page (sc_mlagather.ZERO_TOKENS,
    which must fit in the engine's `page`), its config reads the pools other
    than gathered (the span and grid reads take page windows past a request,
    unwritten slots included), or its fill lays no stamp (the step table
    sum_live)."""
    import importlib

    cfg = op.cfg or {}
    if cfg.get("mla_read") != "gathered":
        return f"the key reads the MLA pools {cfg.get('mla_read')!r}, not 'gathered'"
    if not (op.spec or {}).get("sum_live"):
        return "the key's fill lays no stamp (no step table sum_live)"
    try:
        mg = importlib.import_module("bottomup.templates.sc_mlagather")
    except ImportError as e:
        return f"the key's builder has no MLA gather module ({e})"
    # (a builder before form A has no zero page)
    zero = getattr(mg, "ZERO_TOKENS", None)
    if zero is None:
        return "the key's MLA gather reads no zero page (no ZERO_TOKENS)"
    if not 0 < int(zero) <= int(page):
        return (
            f"the key's zero page of {zero} tokens is not within one {page}-token page"
        )
    return None


@dataclasses.dataclass
class Compare:
    left: int = 0
    results: list = dataclasses.field(default_factory=list)


class MkEngine:
    """The adapter: admission, counts, the per-bucket programs."""

    # Alternation probes (`alternate`), armed by a bench between runs.
    probes: Any = None
    # Whether a step may leave request slots of its bucket empty (`__init__`).
    partial: bool | dict[int, bool | frozenset[int]] = True
    _probe_run: bool = False
    # Whether a read-back step has read the cut op's entry and scratch.
    _tapped: bool = False
    # TPU_MK_CUT_READBACK_AT's "<n" bounds not yet taken.
    readback_below: frozenset[int] = frozenset()
    # Whether a bucket's op has step flags (CutOp.flags), and the admitted
    # steps' flag copies not yet checked: (bucket, the gathered rows on the
    # device, their host copy).
    flag_check: bool = False
    _flag_reads: list | None = None
    # The admitted steps' exit reads not yet checked (FiniteRead), each
    # bucket's exit (shape, dtype, device) from its forced warm-up call until
    # `_finite_warm` takes it, each bucket's MK_FINITE_CTL record, and the
    # exit gate's host time over served steps with the steps whose padded rows
    # (only) were not finite.
    _finite_reads: list | None = None
    _exit_like: dict | None = None
    finite_ctl: dict | None = None
    finite_time: dict | None = None
    # Raised DSA index guard rows of served steps, every rank's (_guard_hits).
    guard_hits: int = 0
    # Raised MLA core flags of served steps, a kind a step (_core_hits).
    core_hits: int = 0
    # The per-lane DSA form's counters reader of each bucket whose op has one
    # (MT.CounterRows, ruling 316 P6): it keeps the process's totals.
    counted: dict[int, MT.CounterRows] = {}
    # Admitted steps left to log (TPU_MK_CUT_LAUNCH_LOG), and those logged.
    _launch_left: int = 0
    _launch_n: int = 0
    # The share order (TPU_MK_CUT_SHARE_ORDER): each bucket's index split
    # (bound buckets whose op splits its index's requests over share ranks:
    # the requests a share takes and how a request's scan tiles are
    # counted), and the admitted step's order (the batch request at each
    # slot; None: batch order).
    order_on: bool = False
    share_scan: dict[int, MT.ShareScan] = {}
    _order: list[int] | None = None
    # Under "group_extent": the admitted step's share bounds (each share's
    # first slot, then the live count); the last deal, by (bucket, the live
    # requests' ids), as the request id at each slot and the bounds, kept
    # until a request joins or finishes; whether this step dealt, and the
    # host time begin_step spent on the order; the share order's host time
    # (DealTime); and each bucket whose share words are still to be read at
    # an admitted step ("first", then "partial": the first step whose deal
    # is not the live-prefix shares').
    _bounds: list[int] | None = None
    _deal_memo: tuple | None = None
    _dealt: bool = False
    _order_ns: int = 0
    deal_time: DealTime | None = None
    words_due: dict[int, str] = {}
    # Each share words gate read: {"b<rows>_<first|partial>": {gate, bounds}}.
    share_words: dict[str, dict] = {}
    # The engine's deal law (_share_law: the buckets' one rule, "mixed" on a
    # test leg, None where no index splits) and whether the deal runs
    # compiled (share_deal_fast.warm).
    share_law: str | None = None
    deal_compiled: bool = False
    # The last order computed, by (bucket, scan tiles), and the last order
    # operand laid on the device, by (bucket, order): a step whose tiles or
    # order repeat the last one's reuses them.
    _order_memo: tuple | None = None
    _operand_memo: tuple | None = None
    # The admitted step's requests by input batch index (the order the
    # attention metadata lays them in), and the last call's layer 0 entry mask
    # (run_step) until its flag take.
    _step_ids: dict[int, str] = {}
    _entry: torch.Tensor | None = None
    # The buckets whose op returns the row quarantine's rows, and why the
    # checkpoint's activation bound failed at bind (_quar_bind).
    quar_buckets: frozenset[int] = frozenset()
    bound_why: str | None = None
    # Calls made of each row quarantine bucket's program, from which each
    # call's stamp is taken (mk_tables.stamp), and the last call's stamp
    # until its flag take.
    stamp_calls: dict[int, int]
    _stamp: int | None = None
    # Stage 1's one stamp operand a device (stamp 1), shared by every call.
    _stamp_const: dict[torch.device, torch.Tensor]
    # Stage 2 of the row quarantine (spec-rowquar-adapter r2): on, a
    # quarantined request is ended alone (the ids go out on the step's
    # ModelRunnerOutput, core/row_quarantine.py) instead of stopping the
    # engine; set by the engine core's one RPC (set_quar_stage2), with why it
    # was refused. Requests ended, each logged once (MK_QUAR_END), under the
    # lock: the check runs on the worker's output thread.
    quar_stage2: bool = False
    quar_stage2_why: str | None = None
    quar_ended: int = 0
    _quar_lock = threading.Lock()
    _quar_logged: OrderedDict | None = None
    # The forwards the runner ran (`try_forward` sees each), their count when
    # warmup laid the pools' zero page (None before it and from the first
    # served step on), and the KV cache group of the MLA layers.
    _forwards: int = 0
    _zeroed_at: int | None = None
    _md_group: int = 0

    @classmethod
    def maybe_create(cls, runner: Any) -> MkEngine | None:
        if not envs.TPU_MK_ENGINE:
            return None
        eng = cls(runner)
        logger.info(
            "Decode megakernel adapter: op %s, buckets %s, context cap %d, %s",
            eng.op.name,
            eng.rows,
            eng.ctx_cap,
            "on" if eng.enabled else "off until switched on",
        )
        return eng

    def __init__(self, runner: Any) -> None:
        from vllm_torchtpu.runner import mk_capture

        self.rows = parse_rows(envs.TPU_MK_ENGINE_ROWS)
        self.ctx_cap = int(envs.TPU_MK_ENGINE_CTX_CAP)
        op_name = envs.TPU_MK_ENGINE_OP
        # The op of each bucket (make_ops); `op` the largest bucket's, whose
        # class attributes (name, pads_rows, reads_tables_only) every bucket's
        # op shares.
        self.ops = make_ops(op_name, self.rows)
        self.op = self.ops[max(self.rows)]
        # Whether a step may leave request slots of its bucket empty: an op
        # that pads rows itself, or a cut program whose every bucket's config
        # declares it (`partial_buckets`). Only then are the runner's paddings
        # under the largest bucket left out, which pads a step up to a bucket
        # it does not fill.
        by: dict[int, bool | frozenset[int]] = (
            partial_buckets(self.rows) if op_name == "cut" else {}
        )
        self.partial = (
            True if self.op.pads_rows else (by if any(by.values()) else False)
        )
        if not self.op.pads_rows and self.partial:
            self.dropped_paddings = bucket_paddings(runner, self.rows)
        self.enabled = not envs.TPU_MK_ENGINE_OFF
        self.log_every = int(envs.TPU_MK_ENGINE_LOG_EVERY)
        self.rank = int(getattr(runner, "_profiler_rank", 0))
        self.backbone = mk_capture.find_backbone(runner.model)
        self.unbound: str | None = "not warmed"
        self.counts: dict[str, int] = {}
        # The same counts by the step's scheduled requests: {requests:
        # {reason: steps}} ("mk" for a step the op ran).
        self.by_reqs: dict[int, dict[str, int]] = {}
        self._step_reqs = 0
        self.decisions = 0
        self.calls: dict[int, int] = {}
        self.steps: dict[int, torch.nn.Module] = {}
        self.warm_shapes: dict[int, tuple] = {}
        self.warm: dict[str, Any] = {}
        self.caches: list[torch.Tensor] = []
        self.scratch: list[torch.Tensor] = []
        self.check_acc: torch.Tensor | None = None
        self.member: torch.Tensor | None = None
        self.compare = Compare()
        # The cut op's read-back (TPU_MK_CUT_READBACK): steps left, results.
        self.readback_left = int(envs.TPU_MK_CUT_READBACK) if op_name == "cut" else 0
        # Live request counts whose first admitted step gets a read-back too,
        # and the bounds n ("<n") whose first admitted step below n does.
        at = envs.TPU_MK_CUT_READBACK_AT if op_name == "cut" else []
        self.readback_at = {int(e) for e in at if not e.startswith("<")}
        self.readback_below = frozenset(int(e[1:]) for e in at if e.startswith("<"))
        self._pending_reqs = 0
        self._launch_left = int(envs.TPU_MK_CUT_LAUNCH_LOG)
        self.readbacks: list[dict] = []
        self.geometry: MT.TableGeometry | None = None
        self.md_layer: str | None = None
        self._pending: int | None = None
        self._force: int | None = None
        self.layer_pools: list = []
        self.logits_fn: Any = None
        self._flag_reads = []
        self._finite_reads = []
        self._exit_like = {}
        self.stamp_calls = {}
        self._stamp_const: dict[torch.device, torch.Tensor] = {}
        self.order_on = bool(envs.TPU_MK_CUT_SHARE_ORDER)
        self.share_scan = {}
        self.deal_time = DealTime()
        self.words_due = {}
        # Admitted steps the order ran on, those it moved a request in, and
        # those whose requests were not the input batch's first ones (batch
        # order).
        self.order_counts = {"steps": 0, "moved": 0, "unordered": 0}

    # ------------------------------------------------------------ build

    def _bind(self, runner: Any) -> str | None:
        """Collects the engine's state the programs read; why not, or None."""
        from vllm.distributed import (
            get_tensor_model_parallel_rank,
            get_tensor_model_parallel_world_size,
        )

        from vllm_torchtpu.runner import mk_alternate as MA
        from vllm_torchtpu.runner import mk_capture

        bb = self.backbone
        if bb is None:
            return "no DeepseekV2Model backbone"
        for op in self._unique_ops():
            why = op.refusal(bb)
            if why:
                return why
        if runner.kv_cache_config is None:
            return "no KV cache"
        pc = runner.vllm_config.parallel_config
        if pc.data_parallel_size > 1 or pc.pipeline_parallel_size > 1:
            # (idle data-parallel steps, execute_dummy_batch, and the pipeline
            # chunk profile run stock dummy forwards after warmup, over zero
            # block tables)
            return (
                f"data parallel {pc.data_parallel_size}, pipeline parallel "
                f"{pc.pipeline_parallel_size}: stock dummy forwards after "
                f"warmup write block {MT.NULL_PAGE}, the pools' zero page"
            )
        caches, md_layer, nope = [], None, None
        self.layer_pools = []
        for li, layer in enumerate(bb.layers[bb.start_layer : bb.end_layer]):
            pools: dict[str, torch.Tensor] = {}
            for role, m in mk_capture._attn_modules(layer):
                tensors = mk_capture._kv_tensors(m.kv_cache)
                caches.extend(tensors)
                if role == "mla" and len(tensors) >= 2:
                    pools["nope"], pools["rope"] = tensors[0], tensors[1]
                elif role != "mla" and tensors:
                    pools["index"] = tensors[0]
                if role == "mla" and md_layer is None and tensors:
                    md_layer = getattr(m, "layer_name", None) or getattr(
                        m, "prefix", None
                    )
                    nope = tensors[0]
            self.layer_pools.append(MA.LayerPools(bb.start_layer + li, pools))
        if md_layer is None or nope is None:
            return "no MLA layer with a KV cache"
        cfg = runner.vllm_config
        dcp_rank, dcp_size = mk_capture._dcp()
        self.geometry = MT.TableGeometry.for_cap(
            ctx_cap=self.ctx_cap,
            num_pages=int(nope.shape[0]),
            page=int(cfg.cache_config.block_size),
            dcp=dcp_size,
            interleave=int(cfg.parallel_config.cp_kv_cache_interleave_size),
            member=dcp_rank,
        )
        self.md_layer = md_layer
        groups = [
            g
            for g, grp in enumerate(runner.kv_cache_config.kv_cache_groups)
            if md_layer in grp.layer_names
        ]
        if not groups:
            return f"the MLA layer {md_layer} is in no KV cache group"
        self._md_group = groups[0]
        self.caches = caches
        # The runner's compiled logits (all-gathered over the TP group), for
        # the alternation probes' first-token gate.
        self.logits_fn = runner.compute_logits_from_hidden_states
        hidden = int(bb.config.hidden_size)
        tp, tpr = (
            get_tensor_model_parallel_world_size(),
            get_tensor_model_parallel_rank(),
        )
        self.cols = (tpr * hidden // tp, (tpr + 1) * hidden // tp)
        # The largest bucket first. The cut op's buckets lay each weight and
        # the rotary table once between them (CutOp.bind's `shared`).
        per_bucket = any(
            getattr(op, "rows", None) is not None for op in self.ops.values()
        )
        kw: dict[str, Any] = {"shared": {}} if per_bucket else {}
        # (tpu_worker imports the runner, which imports this module)
        from vllm_torchtpu.worker.tpu_worker import release_compile_host_memory

        for op in self._unique_ops():
            op.bind(
                bb, caches, runner=runner, geometry=self.geometry, cols=self.cols, **kw
            )
            # A bucket's bind composes its program on the host (up to 80 min on
            # GLM-5.2's gw4 decode) and leaves freed heap the next one adds to.
            release_compile_host_memory(
                "after the megakernel b%s bind" % (getattr(op, "rows", None) or "all")
            )
        self.reload_guard(runner.model)
        self.flag_check = any(op.flags is not None for op in self._unique_ops())
        why = self._quar_bind(runner)
        if why is not None:
            return why
        self.counted = {
            r: op.flags.counters
            for r, op in self.ops.items()
            if op.flags is not None and op.flags.counters is not None
        }
        self.share_scan = {}
        scans = self._share_law()
        for r, sc in scans.items():
            if sc.rule != SO.RULE and not self.order_on:
                # (the fill reads the deal's bounds from the order operand)
                raise ValueError(
                    f"b{r}: the key deals its requests over the index shares by "
                    f"{sc.rule!r}, whose share bounds ride the order operand: "
                    "TPU_MK_CUT_SHARE_ORDER=1"
                )
            if self.order_on:
                self.share_scan[r] = sc
        self.words_due = {
            r: "first" for r, sc in self.share_scan.items() if sc.rule != SO.RULE
        }
        if any(sc.rule == SO.RULE_GROUPS for sc in self.share_scan.values()):
            # (the deal compiled here, at bind, and not on a step)
            t0 = time.monotonic()
            self.deal_compiled = SDF.warm()
            if self.rank == 0:
                logger.info(
                    "Decode megakernel adapter: share deal %s in %.1f s",
                    "compiled" if self.deal_compiled else "in Python (no numba)",
                    time.monotonic() - t0,
                )
        self.scratch = [
            torch.empty(shape, dtype=dtype, device=runner.device)
            for shape, dtype in self.op.scratch_specs(max(self.rows))
        ]
        self.check_acc = torch.zeros(8, dtype=torch.int32, device=runner.device)
        self.member = MT.member_operand(self.geometry, runner.device)
        return None

    def reload_guard(self, model: Any) -> str:
        """Refuses the megakernel once the engine reloads its weights (the
        model's load_weights) after the bind: every later step takes the stock
        path (`unbound`) and each op refuses an eager call (CutOp.reloaded),
        since the copies the bind laid from the engine's tensors (the stacked
        q_b and o_proj scales among them) would be read stale. Logged as
        MK_RELOAD. Returns the guard's form."""
        load = getattr(model, "load_weights", None)
        if load is None:
            self.reload_form = "none: the model has no load_weights"
            return self.reload_form
        engine = self

        def guarded(*a, **kw):
            out = load(*a, **kw)
            why = (
                "MK_RELOAD: the engine reloaded its weights after the megakernel's "
                "bind; the copies the bind laid would be stale, so the megakernel "
                "is refused"
            )
            engine.unbound = why
            for op in engine._unique_ops():
                op.reloaded = why
            logger.warning(
                "MK_RELOAD %s",
                json.dumps({"ops": len(engine._unique_ops()), "unbound": why}),
            )
            return out

        model.load_weights = guarded
        self.reload_form = "refuse"
        return self.reload_form

    def reload_refusal(self) -> str | None:
        """The refusal of an op whose engine reloaded its weights after the
        bind (reload_guard), else None."""
        return next(
            (op.reloaded for op in self._unique_ops() if getattr(op, "reloaded", None)),
            None,
        )

    def _quar(self, rows: int) -> bool:
        """Whether the bucket's op returns the row quarantine's rows."""
        return rows in self.quar_buckets

    def _quar_bind(self, runner: Any) -> str | None:
        """Notes the buckets whose op returns the row quarantine's rows and
        zeroes those rows; asserts the checkpoint's activation bound on this
        rank's weights (MT.check_activation_bounds for the MLP,
        MT.check_query_bounds for the query and index query projections, an
        indexer layer being one with an index pool), returning why it failed.
        Logs once whether the instance's KV connector can export blocks: a
        flagged step's blocks, and those of the step in flight behind it, can
        reach a store before the engine stops."""
        self.quar_buckets = frozenset(
            r
            for r, op in self.ops.items()
            if op.flags is not None and op.flags.quar is not None
        )
        self.bound_why = None
        if not self.quar_buckets:
            return None
        for op in self._unique_ops():
            if op.flags is not None and op.flags.quar is not None:
                op.clear_own_flags()
        bb = self.backbone
        cfg = bb.config
        if not envs.TPU_MK_QUAR_BOUND:
            if self.rank == 0:
                logger.warning(
                    "Decode megakernel adapter: row quarantine on buckets %s; "
                    "the checkpoint's activation bound is NOT asserted "
                    "(TPU_MK_QUAR_BOUND=0, for an engine without a checkpoint)",
                    sorted(self.quar_buckets),
                )
            return None
        try:
            named = dict(runner.model.named_parameters(remove_duplicate=False))
            layers = range(bb.start_layer, bb.end_layer)
            worst = MT.check_activation_bounds(
                activation_inputs(named, cfg, layers),
                int(cfg.hidden_size),
                n_pick=int(cfg.num_experts_per_tok),
                route_max=float(cfg.routed_scaling_factor),
            )
            indexed = {lp.layer for lp in self.layer_pools if "index" in lp.pools}
            q_worst = MT.check_query_bounds(
                query_inputs(named, layers, indexed),
                int(cfg.hidden_size),
                int(cfg.q_lora_rank),
                int(cfg.qk_nope_head_dim),
            )
        except ValueError as e:
            self.bound_why = (
                f"rank {self.rank}: the checkpoint's activation bound failed "
                f"(spec-rowquar I11): {e}"
            )
            logger.error("Decode megakernel adapter: %s", self.bound_why)
            return self.bound_why
        if self.rank == 0:
            logger.info(
                "Decode megakernel adapter: row quarantine on buckets %s (a "
                "quarantined row stops the engine); activation bound's worst "
                "ratio to its limit %.3g (layer %s %s %s), the query side's "
                "%.3g (layer %s %s); KV connector that can export blocks: %s",
                sorted(self.quar_buckets),
                *worst,
                *q_worst,
                exporting_connector(runner.vllm_config.kv_transfer_config) or "none",
            )
        return None

    def _share_law(self) -> dict[int, MT.ShareScan]:
        """Each bucket's index split whose index splits its requests over
        share ranks (the deal its key records, CutOp's bind having written it
        into the op's fill spec), with the engine's deal law: the one rule of
        those buckets, logged as SHARE_RULES. Buckets that deal by different
        rules are refused unless TPU_MK_CUT_SHARE_RULES_MIXED names the leg a
        test leg (a leg of record has one deal law)."""
        scans = {}
        for r, op in self.ops.items():
            sc = MT.share_scan(op.spec) if op.spec is not None else None
            if sc is not None:
                scans[r] = sc
        rules = {f"b{r}": sc.rule for r, sc in sorted(scans.items())}
        laws = sorted(set(rules.values()))
        mixed = len(laws) > 1
        self.share_law = laws[0] if len(laws) == 1 else ("mixed" if mixed else None)
        if self.rank == 0 and scans:
            logger.info(
                "Decode megakernel adapter: SHARE_RULES law %s buckets %s%s",
                self.share_law,
                rules,
                " (test leg, TPU_MK_CUT_SHARE_RULES_MIXED)" if mixed else "",
            )
        if mixed and not envs.TPU_MK_CUT_SHARE_RULES_MIXED:
            raise ValueError(
                f"decode megakernel: the buckets deal by different share rules "
                f"{rules}; a leg of record has one deal law "
                "(TPU_MK_CUT_SHARE_RULES_MIXED=1 names a test leg)"
            )
        return scans

    def _ordered(self, rows: int) -> bool:
        """Whether the bucket's step runs in the share order."""
        return rows in self.share_scan

    def _unique_ops(self) -> list:
        """Each distinct op once, the largest bucket's first."""
        out: list = []
        for r in sorted(self.ops, reverse=True):
            if all(self.ops[r] is not o for o in out):
                out.append(self.ops[r])
        return out

    def _prefix(self, rows: int) -> str:
        """The bucket's step model prefix, which names its compile-cache folder."""
        # (the share order changes the program's graph, and the deal's bounds
        # in its order operand change it again: each folder is named apart)
        order = ""
        if self._ordered(rows):
            order = "_order" if self.share_scan[rows].rule == SO.RULE else "_deal"
        return f"glm_mk_{self.ops[rows].name}_b{rows}{order}"

    def _build(self, runner: Any, rows: int) -> torch.nn.Module:
        from vllm.config import set_current_vllm_config

        from vllm_torchtpu.models.vllm.vllm_model_wrapper_context import (
            set_vllm_model_wrapper_context,
        )

        cfg = copy.copy(runner.vllm_config)
        cc = copy.copy(cfg.compilation_config)
        cc.compile_sizes = [rows]
        op = self.ops[rows]
        split = getattr(op, "split_op", None)
        if split:
            # (the op runs between the step's compiled pieces, CutOp.split_op)
            cc.splitting_ops = [split]
        object.__setattr__(cfg, "compilation_config", cc)
        assert self.geometry is not None and self.md_layer is not None
        assert self.check_acc is not None and self.member is not None
        with (
            set_current_vllm_config(cfg),
            set_vllm_model_wrapper_context(mesh=runner.mesh, vllm_config=cfg),
        ):
            return step_model_class()(
                vllm_config=cfg,
                prefix=self._prefix(rows),
                backbone=self.backbone,
                op=op,
                geometry=self.geometry,
                rows=rows,
                md_layer=self.md_layer,
                cols=self.cols,
                check_acc=self.check_acc,
                member=self.member,
                entry_test=self._quar(rows),
            )

    def warmup(self, runner: Any) -> None:
        """Composes every bucket's program, logging its start and end on each rank.

        The MK_COMPOSE lines carry wall-clock UTC, so a leg's log shows how
        long the decode devices sat between the engine's warm-up and the
        first served step."""
        t0 = time.monotonic()
        logger.info(
            "MK_COMPOSE %s",
            json.dumps(
                {
                    "rank": self.rank,
                    "at": "start",
                    "utc": _utc_now(),
                    "buckets": list(self.rows),
                }
            ),
        )
        outcome = "raised"
        try:
            self._compose(runner, t0)
            outcome = "ready" if self.unbound is None else f"unbound: {self.unbound}"
        except BaseException as e:
            # (a worker that dies on the raise takes its traceback with it)
            outcome = f"raised: {type(e).__name__}: {str(e)[:2000]}"
            logger.exception("MK_COMPOSE raised (rank %d)", self.rank)
            raise
        finally:
            logger.info(
                "MK_COMPOSE %s",
                json.dumps(
                    {
                        "rank": self.rank,
                        "at": "end",
                        "utc": _utc_now(),
                        "seconds": round(time.monotonic() - t0, 1),
                        "outcome": outcome,
                    }
                ),
            )

    def _hbm_phase(self, phase: str) -> None:
        """Logs the allocator's bytes and peaks over the compose phase that
        ends here (TPU_HBM_ACCOUNT), then restarts the peaks.

        The first phase, "stock_warm", holds the peaks since the worker's
        kv_post snapshot: the runner's stock compiles and warm-ups. With the
        peaks restarted here, the worker's "ready" snapshot holds only the
        zero page and what follows it."""
        from vllm_torchtpu.worker import hbm_account

        if not hbm_account.enabled():
            return
        s = hbm_account.allocator_stats()
        self.warm.setdefault("hbm_phases", {})[phase] = s
        logger.info(
            "MK_HBM_PHASE %s", json.dumps({"rank": self.rank, "phase": phase, **s})
        )
        hbm_account.reset_peaks()

    def _compose(self, runner: Any, t0: float) -> None:
        """Binds, builds, compiles and replays every bucket's program."""
        self._hbm_phase("stock_warm")
        # What the runner's warm-ups leave loaded (their programs' data and
        # reserved regions) goes before the bind lays the copies, so the
        # bind's low point does not stand on it; those programs load again at
        # their next run.
        self.warm["release"] = release_device_hold(runner.device)
        logger.info(
            "MK_RELEASE %s", json.dumps({"rank": self.rank, **self.warm["release"]})
        )
        self._hbm_phase("release")
        why = self._bind(runner)
        self._hbm_phase("bind")
        # Admission must be alike on every rank: one rank declining a step the
        # others run would leave them waiting in its collectives.
        if not _all_ranks(why is None):
            self.unbound = why or "another rank is not bound"
            logger.warning("Decode megakernel adapter not bound: %s", self.unbound)
            if self.bound_why is not None:
                # (an assert: weights that can overflow a finite row stop the
                # start, after every rank has passed the collective above)
                raise ValueError(self.bound_why)
            return
        # (tpu_worker imports the runner, which imports this module)
        from vllm_torchtpu.worker.tpu_worker import release_compile_host_memory

        for rows in self.rows:
            self.steps[rows] = self._build(runner, rows)
        self._hbm_phase("build")
        g0 = _xla_entries()
        for rows in self.rows:
            t1 = time.monotonic()
            self._dummy(runner, rows)
            self.warm[f"b{rows}_compile_s"] = round(time.monotonic() - t1, 1)
            logger.info(
                "Decode megakernel adapter: b%d compiled and warmed in %.1f s",
                rows,
                time.monotonic() - t1,
            )
            # Each bucket's compile leaves freed heap the next one adds to; on a
            # tpu7x Exos host a TPU halts once MemAvailable runs low (GLM-5.2's gw4
            # decode reached 51 GiB over four buckets with one release before them).
            release_compile_host_memory(f"after the megakernel b{rows} compile")
        g1 = _xla_entries()
        self._hbm_phase("compile_warm")
        for rows in self.rows:
            self._dummy(runner, rows)
        g2 = _xla_entries()
        self._hbm_phase("replay")
        # The pools' zero page (MT.NULL_PAGE), the last act of warmup: every
        # dummy run of any kind is behind it (the runner's stock warmups and
        # this one's, all over zero block tables, so on block 0; this warmup is
        # capture_model's last), and no forward may come between it and the
        # first served step (`begin_step` holds that). From here on the page
        # writers take no row of block 0 (`fill_tables`, `assert_off_null_page`).
        hbm_pre = _hbm()
        zeroed = MT.zero_null_page(self.layer_pools)
        why = MT.null_page_refusal(self.layer_pools)
        if not _all_ranks(why is None):
            self.unbound = why or "another rank's zero page is not zero"
            logger.warning("Decode megakernel adapter not bound: %s", self.unbound)
            return
        self._zeroed_at = self._forwards
        self._log_identity(runner)
        self.warm.update(
            xla_entries_warm=_delta(g0, g1),
            xla_entries_replay=_delta(g1, g2),
            seconds=round(time.monotonic() - t0, 1),
            # (the pools whose block 0 the warmup zeroed and read zero)
            null_page_pools=zeroed,
            # (free HBM before the zero page and after its check: a pool the
            # zeroing moved off its buffer while Raiden holds the old one
            # shows as a drop of at least that pool's bytes)
            hbm_pre_null_page=hbm_pre,
            hbm=_hbm(),
            caches=len(self.caches),
            cache_bytes=sum(t.numel() * t.element_size() for t in self.caches),
            scratch_bytes=sum(t.numel() * t.element_size() for t in self.scratch),
        )
        assert self.check_acc is not None
        self.check_acc.zero_()
        self.counts.clear()
        self.by_reqs.clear()
        self.decisions = 0
        for op in self._unique_ops():
            # (the op's later calls are served steps', TPU_MK_CUT_OPLOOP)
            op.served = True
        self.unbound = None if _all_ranks(True) else "another rank is not warmed"
        (logger.info if not self.warm["xla_entries_replay"] else logger.warning)(
            "Decode megakernel adapter ready (rank %d): %s", self.rank, self.warm
        )

    def _front_settings(self, runner: Any, rows: int) -> dict[str, Any]:
        """The engine settings bucket `rows`'s front graph is traced from."""
        assert self.geometry is not None
        cfg = runner.vllm_config
        return {
            "rows": rows,
            # (the attention metadata's shapes: --max-num-seqs request slots,
            # cdiv(max_model_len, block_size) table entries a request)
            "max_num_seqs": cfg.scheduler_config.max_num_seqs,
            "max_num_reqs": runner.max_num_reqs,
            "max_num_blocks_per_req": runner.max_num_blocks_per_req,
            "max_model_len": cfg.model_config.max_model_len,
            "block_size": cfg.cache_config.block_size,
            # (the rank's member is an operand, not a constant)
            "geometry": {
                f.name: getattr(self.geometry, f.name)
                for f in dataclasses.fields(self.geometry)
                if f.name != "member"
            },
            "share_order": self._ordered(rows),
            **(
                {"share_rule": self.share_scan[rows].rule}
                if self._ordered(rows) and self.share_scan[rows].rule != SO.RULE
                else {}
            ),
            "entry_test": self._quar(rows),
            "table_check": envs.TPU_MK_CUT_TABLE_CHECK,
            "split_op": getattr(self.ops[rows], "split_op", None),
            "tp": cfg.parallel_config.tensor_parallel_size,
        }

    def _log_identity(self, runner: Any) -> None:
        """Logs MK_IDENTITY: the layout, libtpu's flags and each bucket's
        export key, fingerprints and front graph settings, once every bucket's
        programs are compiled or loaded."""
        from vllm_torchtpu.compilation import tpu_compiler

        coords = _gather_coords()
        try:
            buckets = [
                (rows, self.ops[rows], self._prefix(rows))
                for rows in sorted(self.rows, reverse=True)
            ]
            rec = identity(self.rank, buckets, coords, tpu_compiler.ARTIFACTS)
            for b in rec["buckets"]:
                b["front_settings"] = self._front_settings(runner, b["rows"])
            rec["front_settings"] = rec["buckets"][0]["front_settings"]
            rec["front_not_traced"] = {
                n: _front_not_traced_value(n) for n in MK_FRONT_NOT_TRACED
            }
            rec["flags_at_release"] = bool(envs.TPU_MK_CUT_FLAGS_AT_RELEASE)
            rec["libtpu"] = libtpu_identity(
                os.environ.get("TPU_LOG_DIR", "/tmp/tpu_logs"),
                os.getpid(),
                os.environ.get("LIBTPU_INIT_ARGS", ""),
            )
            logger.info("MK_IDENTITY %s", json.dumps(rec, sort_keys=True))
            if not rec["flags_at_release"]:
                logger.warning(
                    "MK_IDENTITY rank %d: TPU_MK_CUT_FLAGS_AT_RELEASE is off, so the "
                    "flag check runs at the step copy's first wait, which can be the "
                    "next step's, and a stopped step's tokens can be released "
                    "before the engine stops",
                    self.rank,
                )
        except Exception as e:  # noqa: BLE001
            # (the line is a record; a start does not fail on it)
            logger.warning("MK_IDENTITY rank %d not logged: %r", self.rank, e)

    def _dummy(self, runner: Any, rows: int) -> None:
        from vllm_torchtpu.utils import synchronize_tensors

        self._force = rows
        step = self.steps[rows]
        if self.op.reads_tables_only:
            # The dummy run's block tables are zeros: every dummy request on
            # page 0, which the stock index writer the op calls does not take
            # (two requests' runs in one 128-lane granule).
            assert self.geometry is not None and self.md_layer is not None
            self.steps[rows] = WarmStep(
                step, self.md_layer, rows, self.geometry.num_pages
            )
        try:
            runner._dummy_run(
                rows,
                runner.num_reqs_max_model_len,
                runner.max_num_blocks_per_req,
                use_max_model_len=True,
            )
        finally:
            self._force = None
            self.steps[rows] = step
        synchronize_tensors(None)
        if self.flag_check:
            self._flags_warm(rows)
        self._finite_warm(rows)

    def _finite_warm(self, rows: int) -> None:
        """The exit gate's control and price at bucket `rows`'s exit shape,
        once, after its first warm-up step (so the replay compiles nothing):
        on a zero exit every row counts its full width; with a NaN planted in
        the first row and an infinity in the last, those rows and no other
        count short; then FINITE_WARM_CALLS reductions with their host copies
        and one wait after them give the host time and the time a call. Logs
        MK_FINITE_CTL and keeps it in `finite_ctl`; a control that reads
        otherwise stops the start."""
        from vllm_torchtpu.utils import synchronize_tensors

        like = (self._exit_like or {}).pop(rows, None)
        if self.finite_ctl is None:
            self.finite_ctl = {}
        if like is None or rows in self.finite_ctl:
            return
        shape, dtype, device = like
        if not dtype.is_floating_point:
            return
        width = 1
        for d in shape[1:]:
            width *= int(d)
        x = torch.zeros(shape, dtype=dtype, device=device)
        clean = finite_counts(x).cpu().tolist()
        p = torch.zeros(shape, dtype=dtype)
        p.view(shape[0], -1)[0, 0] = float("nan")
        p.view(shape[0], -1)[-1, -1] = float("inf")
        planted = finite_counts(p.to(device)).cpu().tolist()
        want = [width] * shape[0]
        want[0] = want[-1] = width - 1
        if shape[0] == 1:
            want = [width - 2]
        held = []
        synchronize_tensors(None)
        t0 = time.perf_counter_ns()
        for _ in range(FINITE_WARM_CALLS):
            n = finite_counts(x)
            held.append((n, n.to("cpu", non_blocking=True)))
        t1 = time.perf_counter_ns()
        synchronize_tensors(None)
        t2 = time.perf_counter_ns()
        rec = {
            "rank": self.rank,
            "bucket": rows,
            "width": width,
            "clean_short": [i for i, c in enumerate(clean) if c != width],
            "planted_short": [i for i, c in enumerate(planted) if c != width],
            "planted_counts_ok": planted == want,
            "pass": clean == [width] * shape[0] and planted == want,
            "calls": FINITE_WARM_CALLS,
            "host_us_a_call": round((t1 - t0) / FINITE_WARM_CALLS / 1e3, 2),
            "us_a_call": round((t2 - t0) / FINITE_WARM_CALLS / 1e3, 2),
        }
        self.finite_ctl[rows] = rec
        (logger.info if rec["pass"] else logger.error)(
            "MK_FINITE_CTL %s", json.dumps(rec)
        )
        if not rec["pass"]:
            raise MT.NonFiniteExit(
                f"decode megakernel b{rows}: the exit gate's control failed on rank "
                f"{self.rank} (a zero exit read short rows {rec['clean_short']}, a "
                f"NaN in row 0 and an infinity in row {shape[0] - 1} read short "
                f"rows {rec['planted_short']}): the gate cannot be read"
            )

    def _flags_warm(self, rows: int) -> None:
        """The warm-up step's flag rows, this rank's, after its sync: a raised
        row is logged and kept in `warm`, not raised (the step runs the dummy
        run's tokens on pages nothing has written). The own-token flags, the
        guards and the counters are cleared after, so a served step reads its
        own; the warm-up's count stays out of the totals."""
        op = self.ops[rows]
        if op.flags is None:
            return
        host = op.take_flags().cpu().numpy()
        bad = op.flags.faults(host, rank=op.rank)
        op.clear_own_flags()
        self.warm[f"b{rows}_flags_raised"] = len(bad)
        if op.flags.guard is not None:
            self.warm[f"b{rows}_guard_hits"] = len(
                op.flags.guard_hits(host, rank=op.rank)
            )
        if op.flags.core is not None:
            self.warm[f"b{rows}_core_flags"] = len(
                op.flags.core_hits(host, rank=op.rank)
            )
        cr = op.flags.counters
        if cr is not None:
            c = op.flags.counter_rows(host, ranks=1)
            self.warm[f"b{rows}_round2"] = int(c[:, :, cr.words["round2"]].sum())
            cr.cleared()
        if bad:
            logger.warning(
                "Decode megakernel adapter (rank %d): the b%d warm-up step raised "
                "flags (not served): %s",
                self.rank,
                rows,
                "; ".join(bad[: MT.UNION_NAMED]),
            )

    # ------------------------------------------------------------ steps

    def set_enabled(self, on: bool) -> None:
        self.enabled = bool(on)

    def begin_step(self, runner: Any, scheduler_output: Any, num_chunks: int) -> None:
        """Decides this step (every rank alike) and counts a decline."""
        if self._flag_reads or self._finite_reads:
            # (an admitted step whose flags or exit no host read took: read
            # them now)
            self.attach_host_read(None)
        self._pending = None
        self._order = None
        self._bounds = None
        self._dealt = False
        self._step_reqs = len(scheduler_output.num_scheduled_tokens)
        if self._zeroed_at is not None:
            # The first served step: no forward ran after warmup's zero page.
            ran, self._zeroed_at = self._forwards - self._zeroed_at, None
            if ran and self.unbound is None:
                self.unbound = (
                    f"{ran} forwards ran after warmup laid block "
                    f"{MT.NULL_PAGE} zero (a dummy run after the megakernel's "
                    "warmup, which writes it)"
                )
                logger.warning("Decode megakernel adapter refused: %s", self.unbound)
        if not self.enabled:
            d = MT.Decision(None, "off", "")
        elif self.unbound is not None or self.reload_refusal() is not None:
            why = self.unbound or self.reload_refusal() or ""
            d = MT.Decision(None, "unbound", why)
        else:
            tokens = int(scheduler_output.total_num_scheduled_tokens)
            d = MT.classify_step(
                request_views(runner, scheduler_output),
                num_chunks=num_chunks,
                has_encoder=bool(scheduler_output.scheduled_encoder_inputs),
                buckets=sorted(self.steps),
                runner_rows=padded_rows(runner.num_tokens_paddings, tokens),
                ctx_cap=self.ctx_cap,
                pads_rows=self.op.pads_rows,
                partial=self.partial,
            )
        self.decisions += 1
        if d.bucket is None:
            self._count(d.reason, d.detail)
        else:
            self._writes_off_null_page(runner, scheduler_output)
            self._pending = d.bucket
            self._pending_reqs = len(scheduler_output.num_scheduled_tokens)
            if self._ordered(d.bucket):
                t0 = time.perf_counter_ns()
                if self.share_scan[d.bucket].rule == SO.RULE:
                    self._order = self._step_order(runner, scheduler_output, d.bucket)
                else:
                    self._order, self._bounds = self._step_deal(
                        runner, scheduler_output, d.bucket
                    )
                self._order_ns = time.perf_counter_ns() - t0
            step_record.code("admit")
            if self._quar(d.bucket):
                ib = runner.input_batch
                self._step_ids = {
                    int(ib.req_id_to_index[r]): r
                    for r in scheduler_output.num_scheduled_tokens
                }
        self._probe_run = self.probes is not None and self.probes.begin(
            d.bucket is not None, d.reason
        )
        self._maybe_log()

    def _writes_off_null_page(self, runner: Any, scheduler_output: Any) -> None:
        """Holds the admitted step's page write and staged scatter off block
        MT.NULL_PAGE: the blocks the host block table (the source of the
        step's tables) names for each request's written positions."""
        g = self.geometry
        assert g is not None
        ib = runner.input_batch
        bt = ib.block_table[self._md_group].get_cpu_tensor().numpy()
        cached = scheduler_output.scheduled_cached_reqs
        sched_computed = dict(zip(cached.req_ids, cached.num_computed_tokens))
        vsize = g.page * g.dcp
        for req_id, n in scheduler_output.num_scheduled_tokens.items():
            i = ib.req_id_to_index[req_id]
            lo = int(sched_computed.get(req_id, ib.num_computed_tokens_cpu[i]))
            blocks = bt[i, lo // vsize : (lo + int(n) - 1) // vsize + 1]
            MT.assert_off_null_page(
                blocks % g.num_pages, f"the step's page write (request {req_id})"
            )

    def _step_order(self, runner: Any, scheduler_output: Any, bucket: int):
        """The admitted step's share order (mk_tables.share_order over the
        requests' index scan tiles from `batch_seqs`), None (batch order)
        where the scheduled requests are not the input batch's first ones."""
        seqs = batch_seqs(runner, scheduler_output)
        self.order_counts["steps"] += 1
        if seqs is None:
            self.order_counts["unordered"] += 1
            return None
        sc = self.share_scan[bucket]
        tiles = sc.tiles(seqs)
        memo = self._order_memo
        if memo is not None and memo[0] == (bucket, tiles):
            order = memo[1]
        else:
            order = MT.share_order(tiles, sc.ireq)
            self._order_memo = ((bucket, tiles), order)
        if order != list(range(len(order))):
            self.order_counts["moved"] += 1
            if self.rank == 0 and self.order_counts["moved"] == 1:
                logger.info(
                    "Decode megakernel adapter: first step in the share order "
                    "(b%d, %d requests, scan tiles %s): slots take %s",
                    bucket,
                    len(order),
                    list(tiles),
                    order,
                )
        return order

    def _step_deal(
        self, runner: Any, scheduler_output: Any, bucket: int
    ) -> tuple[list[int], list[int]]:
        """The admitted step's (order, bounds) under "group_extent": the
        deal of its live requests over the index shares (ShareScan.deal over
        `batch_seqs`), made when the live requests are not the last deal's
        (a request joined or finished) and otherwise the last deal's request
        at each slot, mapped to this step's batch indices. Where the
        scheduled requests are not the input batch's first ones, batch order
        in the live-prefix shares."""
        sc = self.share_scan[bucket]
        ns = scheduler_output.num_scheduled_tokens
        n = len(ns)
        index = runner.input_batch.req_id_to_index
        at = {r: int(index[r]) for r in ns}
        self.order_counts["steps"] += 1
        if any(i >= n for i in at.values()):
            self.order_counts["unordered"] += 1
            return sc.prefix_deal(n)
        key = (bucket, frozenset(at))
        memo = self._deal_memo
        if memo is not None and memo[0] == key:
            slot_ids, bounds = memo[1], memo[2]
        else:
            seqs = batch_seqs(runner, scheduler_output)
            assert seqs is not None
            order, bounds = sc.deal(seqs)
            by_index = {i: r for r, i in at.items()}
            slot_ids = [by_index[i] for i in order]
            self._deal_memo = (key, slot_ids, bounds)
            self._dealt = True
        order = [at[r] for r in slot_ids]
        if order != list(range(n)):
            self.order_counts["moved"] += 1
            if self.rank == 0 and self.order_counts["moved"] == 1:
                logger.info(
                    "Decode megakernel adapter: first step in the share deal "
                    "(b%d, %s, %d requests): slots take %s, share bounds %s",
                    bucket,
                    sc.rule,
                    n,
                    order,
                    bounds,
                )
        return order, list(bounds)

    def _warm_deal(
        self, bucket: int, md: Any
    ) -> tuple[list[int] | None, list[int] | None]:
        """The forced warm-up call's (order, bounds): under "group_extent"
        its verify requests (mk_alternate.warm_metadata: the bucket's request
        slots, at most the metadata's) left in batch order, as `_step_deal`
        deals an unordered step; else batch order (None) and no bounds."""
        sc = self.share_scan.get(bucket)
        if sc is None or sc.rule == SO.RULE:
            return None, None
        live = min(bucket // MT.ROWS_PER_REQ, int(md.seq_lens.shape[0]))
        return sc.prefix_deal(live)

    def _run(self, bucket, input_ids, positions, order, bounds=None) -> torch.Tensor:
        """The bucket's step program on the step's rows; where the share order
        applies, with the order operand of `order` (batch order for None)
        and under "group_extent" the deal's `bounds` after it."""
        cr = self.counted.get(bucket)
        if cr is not None and cr.clear_due():
            # (the counts a check read, zeroed before this call on the step
            # thread: every step taken before reads them, none after)
            self.ops[bucket].clear_counters()
        args: list[torch.Tensor | None] = []
        if self._ordered(bucket):
            t0 = time.perf_counter_ns()
            if self.share_scan[bucket].rule != SO.RULE and bounds is None:
                raise ValueError(
                    f"b{bucket}: a {self.share_scan[bucket].rule!r} step's call "
                    "takes the deal's share bounds"
                )
            key = (
                bucket,
                tuple(order or ()),
                None if bounds is None else tuple(bounds),
            )
            memo = self._operand_memo
            if memo is not None and memo[0] == key:
                dev = memo[1]
            else:
                operand = MT.order_operand(
                    order or [], bucket // MT.ROWS_PER_REQ, bounds
                )
                dev = torch.from_numpy(operand).to(input_ids.device)
                self._operand_memo = (key, dev)
            args.append(dev)
            if self._force is None and bounds is not None:
                ns = self._order_ns + time.perf_counter_ns() - t0
                if self.deal_time is None:
                    self.deal_time = DealTime()
                self.deal_time.add(ns, self._dealt)
                host_phases.nested("mk_share_deal", ns)
        self._stamp = None
        if self._quar(bucket):
            if self.quar_stage2:
                # Stage 2 reads each call's stamp: a fresh operand each call
                # (a call still in flight keeps its own).
                n = self.stamp_calls.get(bucket, 0)
                self.stamp_calls[bucket] = n + 1
                self._stamp = MT.stamp(n)
                st = torch.tensor([self._stamp], dtype=torch.int32).to(input_ids.device)
            else:
                # Stage 1 raises on any bit and reads no stamp, so one constant
                # operand (stamp 1, never written in place) serves every call.
                self._stamp = MT.stamp(0)
                st = self._stamp_const.get(input_ids.device)
                if st is None:
                    st = torch.tensor([self._stamp], dtype=torch.int32).to(
                        input_ids.device
                    )
                    self._stamp_const[input_ids.device] = st
            args += [None] * (1 - len(args)) + [st]
        got = self.steps[bucket](input_ids, positions, self.scratch, *args)
        if isinstance(got, tuple):
            # (a bucket with the row quarantine: its rows and layer 0's entry
            # mask, which the step's flag take reads)
            got, self._entry = got
        return got

    def try_forward(
        self,
        runner: Any,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        inputs_embeds: torch.Tensor | None,
        intermediate_tensors: Any,
    ) -> torch.Tensor | None:
        """The admitted step's hidden states, or None for the stock path."""
        self._forwards += 1
        forced = self._force is not None
        bucket = self._force if forced else self._pending
        probe_run, self._probe_run = self._probe_run and not forced, False
        self._pending = None
        if bucket is None:
            return None
        if (
            inputs_embeds is not None
            or intermediate_tensors is not None
            or input_ids is None
        ):
            self._count("embeds", "inputs_embeds or intermediate tensors")
            if probe_run:
                self.probes.abort("embeds")
            return None
        from vllm.forward_context import get_forward_context

        md = get_forward_context().attn_metadata[self.md_layer]
        got = (
            tuple(input_ids.shape),
            tuple(positions.shape),
            tuple(md.query_start_loc.shape),
            tuple(md.seq_lens.shape),
            tuple(md.block_tables.shape),
        )
        if forced:
            self.warm_shapes.setdefault(bucket, got)
        elif got != self.warm_shapes.get(bucket):
            self._count(
                "shape", f"b{bucket}: {got} != warmed {self.warm_shapes.get(bucket)}"
            )
            if probe_run:
                self.probes.abort("shape")
            return None
        if probe_run:
            out = self._probe_step(runner, bucket, input_ids, positions, md)
            self._count("mk_probe", f"b{bucket}")
            return out
        if forced:
            out = self._run(bucket, input_ids, positions, *self._warm_deal(bucket, md))
            if self._exit_like is None:
                self._exit_like = {}
            self._exit_like[bucket] = (tuple(out.shape), out.dtype, out.device)
            return out
        out = self._mk_step(runner, bucket, input_ids, positions, md)
        self._count("mk", f"b{bucket}")
        self._count(f"mk_b{bucket}", "")
        self.calls[bucket] = self.calls.get(bucket, 0) + 1
        if self.compare.left > 0:
            self.compare.left -= 1
            self._compare(runner, input_ids, positions, out)
        return out

    def _stock(self, runner, input_ids, positions) -> torch.Tensor:
        """The stock backbone's hidden states for the step."""
        ref = runner.model(input_ids=input_ids, positions=positions, inputs_embeds=None)
        if isinstance(ref, (list, tuple)):
            ref = ref[0]
        return ref

    def _probe_step(self, runner, bucket, input_ids, positions, md) -> torch.Tensor:
        """Runs the step through the active alternation probe."""
        probe = self.probes.active
        run = {
            "mk": lambda: self._mk_step(runner, bucket, input_ids, positions, md),
            "stock": lambda: self._stock(runner, input_ids, positions),
        }
        out = probe.step(
            run,
            md.seq_lens,
            md.query_start_loc,
            md.block_tables,
            int(input_ids.shape[0]),
        )
        self.probes.after_step()
        return out

    def alternate(self, orders: list[str], after: int, gap: int) -> dict:
        """Arms the two-step alternation probes (runner/mk_alternate.py), one
        per entry of `orders` ("mk,stock" or "stock,mk"). Arm only while the
        engine is idle, so that every rank counts admitted steps from the
        same step."""
        from vllm_torchtpu.runner import mk_alternate as MA

        if self.unbound is not None:
            return {"armed": False, "unbound": self.unbound}
        assert self.geometry is not None
        member = MA.Member(self.geometry, self.layer_pools)

        def logits(h: torch.Tensor) -> torch.Tensor:
            return self.logits_fn(h)

        def sync() -> None:
            from vllm_torchtpu.utils import synchronize_tensors

            synchronize_tensors(None)

        def factory(order):
            return MA.AlternateProbe(
                [member],
                order,
                logits_fn=logits,
                sync=sync,
                hbm_free=lambda: _hbm().get("free"),
            )

        self.probes = MA.ProbeQueue(
            [o.split(",") for o in orders], factory, after=after, gap=gap
        )
        return {"armed": True, **self.probes.status()}

    def alternate_status(self) -> dict:
        q = self.probes
        if q is None:
            return {"rank": self.rank, "armed": False}
        return {"rank": self.rank, "armed": True, **q.status()}

    def alternate_results(self) -> list[dict]:
        return list(self.probes.done) if self.probes is not None else []

    def _compare(self, runner, input_ids, positions, out) -> torch.Tensor:
        """Runs the stock backbone on the same step and records the difference;
        returns stock's output. The stock pass writes the step's KV again, the
        same rows."""
        ref = runner.model(input_ids=input_ids, positions=positions, inputs_embeds=None)
        if isinstance(ref, (list, tuple)):
            ref = ref[0]
        a, b = out.float(), ref.float()
        diff = (a - b).abs()
        stats = torch.stack(
            [
                diff.max(),
                (out != ref).sum().float(),
                torch.linalg.vector_norm(a - b)
                / torch.linalg.vector_norm(b).clamp_min(1e-30),
                torch.tensor(float(out.numel()), device=out.device),
            ]
        ).cpu()
        self.compare.results.append(
            {
                "max_abs": float(stats[0]),
                "n_diff": int(stats[1]),
                "rel_l2": float(stats[2]),
                "numel": int(stats[3]),
            }
        )
        return ref

    def _exit_rows(self, out, ref, live_reqs) -> dict:
        """The exit against stock's on the same step, row by row: each row's
        relative L2, the live rows over 0.3, and each live row's next token
        (the logits' argmax) against stock's, with stock's margin (its top
        logit over its second) and its gap to the megakernel's pick where the
        two differ. Every rank calls it on the same steps (the logits are
        gathered over the TP group)."""
        import numpy as np

        n = int(out.shape[0])
        live = n if live_reqs is None else min(n, int(live_reqs) * MT.ROWS_PER_REQ)
        a, b = out.float(), ref.float()
        rel = (
            (
                torch.linalg.vector_norm(a - b, dim=-1)
                / torch.linalg.vector_norm(b, dim=-1).clamp_min(1e-30)
            )
            .cpu()
            .numpy()
        )
        # (the logits of the whole bucket, the alternation probe's shape, then
        # its live rows)
        la = self.logits_fn(out).float()[:live]
        lb = self.logits_fn(ref).float()[:live]
        ta = la.argmax(dim=-1)
        top = lb.topk(2, dim=-1)
        tb = top.indices[:, 0]
        margin = top.values[:, 0] - top.values[:, 1]
        gap = top.values[:, 0] - lb.gather(1, ta[:, None])[:, 0]
        ta, tb = ta.cpu().numpy(), tb.cpu().numpy()
        margin, gap = margin.cpu().numpy(), gap.cpu().numpy()
        differ = np.nonzero(ta != tb)[0]
        # (cosine against stock over the live rows by column segment: the
        # hidden's EXIT_SEGMENTS equal column slices, one TP8 rank's share
        # each; a wrong exit reads low on every segment while the live rows'
        # next tokens can still mostly agree)
        h = int(a.shape[-1])
        nseg = EXIT_SEGMENTS if h % EXIT_SEGMENTS == 0 else 1
        if live:
            sa = a[:live].reshape(live, nseg, h // nseg)
            sb = b[:live].reshape(live, nseg, h // nseg)
            cos = (
                (
                    (sa * sb).sum(dim=(0, 2))
                    / (
                        torch.linalg.vector_norm(sa, dim=(0, 2))
                        * torch.linalg.vector_norm(sb, dim=(0, 2))
                    ).clamp_min(1e-30)
                )
                .cpu()
                .numpy()
            )
        else:
            cos = []
        return {
            "rows": n,
            "live_rows": live,
            "rel_l2": [round(float(x), 4) for x in rel],
            "seg_cos": [round(float(x), 4) for x in cos],
            "live_over_0_3": int((rel[:live] > 0.3).sum()),
            "top1_agree": int(live - differ.size),
            "stock_margin_median": round(float(np.median(margin)), 4) if live else None,
            "top1_differ": [
                {
                    "row": int(r),
                    "mk": int(ta[r]),
                    "stock": int(tb[r]),
                    "stock_margin": round(float(margin[r]), 4),
                    "stock_gap_to_mk": round(float(gap[r]), 4),
                    "rel_l2": round(float(rel[r]), 4),
                }
                for r in differ
            ],
        }

    def _words_arm(self, bucket: int, bounds: list[int] | None) -> str | None:
        """Arms the op's read of the share words at the bucket's first
        admitted step under "group_extent", and again at its first step
        whose deal is not the live-prefix shares' (where a reader left on
        p x ireq reads otherwise); which read this step makes, or None."""
        due = self.words_due.get(bucket)
        if due is None or bounds is None:
            return None
        if due == "partial" and bounds == self.share_scan[bucket].prefix_bounds(
            bounds[-1]
        ):
            return None
        self.ops[bucket].arm_share_words()
        return due

    def _words_gate(self, bucket: int, bounds: list[int] | None, which: str) -> None:
        """The share words gate after an armed step (Ruling 511.2 (a)): each
        rank reads the words the op took against what its share takes under
        the step's deal, logs SHARE_WORDS_GATE (rank 0 every word, any rank
        the words that differ) and, where a word differs on any rank, every
        rank refuses the start."""
        from vllm_torchtpu.utils import synchronize_tensors

        assert bounds is not None
        synchronize_tensors(None)
        ok, lines = self.ops[bucket].share_words_gate(bounds)
        for line in lines:
            if self.rank == 0 or "GATE" in line or line.endswith("DIFFER"):
                (logger.info if ok else logger.warning)(
                    "Decode megakernel adapter b%d (%s step): %s", bucket, which, line
                )
        everywhere = _all_ranks(ok)
        partial = bounds != self.share_scan[bucket].prefix_bounds(bounds[-1])
        due = {r: w for r, w in self.words_due.items() if r != bucket}
        if which == "first" and not partial:
            due[bucket] = "partial"
        self.words_due = due
        self.share_words = {
            **self.share_words,
            f"b{bucket}_{which}": {
                "gate": "PASS" if everywhere else "REFUSED",
                "bounds": list(bounds),
            },
        }
        if not everywhere:
            raise ValueError(
                f"decode megakernel b{bucket}: the share words gate refused the "
                f"{which} step's deal {bounds} (SHARE_WORDS_GATE on "
                f"{'this rank' if not ok else 'another rank'})"
            )

    def _mk_step(self, runner, bucket, input_ids, positions, md) -> torch.Tensor:
        """An admitted megakernel step, with the cut op's read-back around it
        while TPU_MK_CUT_READBACK steps are left."""
        live = self._pending_reqs
        below = frozenset(n for n in self.readback_below if live < n)
        at = live in self.readback_at or bool(below)
        order = self._order if self._ordered(bucket) else None
        bounds = self._bounds if self._ordered(bucket) else None
        words = self._words_arm(bucket, bounds)
        if self.readback_left <= 0 and not at:
            t_call = time.time_ns()
            out = self._run(bucket, input_ids, positions, order, bounds)
            t_ret = time.time_ns()
            self._finite_take(bucket, out, live)
            if words:
                self._words_gate(bucket, bounds, words)
            t_done = None
            if envs.TPU_MK_CUT_HOLD_AFTER:
                from vllm_torchtpu.utils import synchronize_tensors

                synchronize_tensors(None)
                t_done = time.time_ns()
            if self._launch_left > 0:
                self._launch_left -= 1
                logger.info(
                    "MK_LAUNCH %s",
                    json.dumps(
                        {
                            "rank": self.rank,
                            "n": self._launch_n,
                            "bucket": bucket,
                            "live": live,
                            "call_ns": t_call,
                            "return_ns": t_ret,
                            "done_ns": t_done,
                        }
                    ),
                )
                self._launch_n += 1
            if self.flag_check:
                self._flags_take(bucket, order)
            return out
        from vllm_torchtpu.runner.mk_program import CutOp

        op = self.ops[bucket]
        assert isinstance(op, CutOp) and self.geometry is not None
        rows = MT.engine_write_rows(
            md.seq_lens, md.query_start_loc, md.block_tables, bucket, self.geometry
        )
        probe = MT.dummy_write_pages(
            md.seq_lens, md.query_start_loc, md.block_tables, bucket, self.geometry
        )
        rb = op.readback_begin(rows, probe)
        ids = input_ids
        if order is not None:
            # (the op takes the rows in slot order: its entry rows from the
            # tokens in that order, its staged rows at each batch row's slot)
            src, back = MT.order_rows(order, bucket)
            ids = input_ids[torch.from_numpy(src).to(input_ids.device)]
            rb["op_row"], rb["order"] = back, list(order)
            if bounds is not None:
                rb["share_bounds"] = list(bounds)
        rb["entry"] = op.entry_check(self.backbone, ids)
        expect = rb["entry"].pop("_expect", None)
        if expect is not None and not self._tapped:
            # (the first read-back step only: the op's entry operands as it
            # takes them and its scratch after it, CutOp.arm_tap)
            op.arm_tap(expect)
            self._tapped = True
        rb["live_reqs"] = live
        if at:
            rb["readback_at"] = [live] * (live in self.readback_at) + [
                f"<{n}" for n in sorted(below)
            ]
        if envs.TPU_MK_CAPTURE:
            from vllm_torchtpu.runner import mk_capture

            mk_capture.readback_begin(runner, input_ids, positions)
        out = self._run(bucket, input_ids, positions, order, bounds)
        self._finite_take(bucket, out, live)
        if words:
            self._words_gate(bucket, bounds, words)
        if self.flag_check:
            self._flags_take(bucket, order)
        if at:
            self.readback_at.discard(live)
            self.readback_below -= below
        else:
            self.readback_left -= 1
        self._readback(op, rb, runner, input_ids, positions, out)
        return out

    def _flags_take(self, bucket: int, order: list[int] | None = None) -> None:
        """The step's flag rows of every rank (one TP all-gather of each rank's
        union and own-token rows, on the device behind the step) and their
        host copy, started without a wait; the step's host read lands it
        (`attach_host_read`). Every rank reads every rank's flags, so the rank
        whose output the engine takes stops on any of them: the worker loop
        only logs an exception raised on another rank. `order`: the step's
        share order, kept with the copy so the check names requests by batch
        index; with it the step's own live rows, request ids and layer 0's
        entry mask (StepRead), for the row quarantine's read."""
        from vllm.distributed import tensor_model_parallel_all_gather

        op = self.ops[bucket]
        if op.flags is None:
            return
        g = tensor_model_parallel_all_gather(op.take_flags(), dim=0)
        assert self._flag_reads is not None
        entry, self._entry = self._entry, None
        stamp, self._stamp = self._stamp, None
        read = StepRead(
            self._pending_reqs * MT.ROWS_PER_REQ,
            self._step_ids,
            None if entry is None else (entry, entry.to("cpu", non_blocking=True)),
            stamp,
            self._bounds if order is not None else None,
        )
        self._flag_reads.append(
            (bucket, g, g.to("cpu", non_blocking=True), order, read)
        )
        cr = self.counted.get(bucket)
        if cr is not None:
            cr.taken()

    def _finite_take(self, bucket: int, out: torch.Tensor, live: int) -> None:
        """The admitted step's exit read: each row's finite count, reduced on
        the device behind the step, and its host copy, started without a
        wait; the step's host read checks it after the flags
        (`attach_host_read`). Each rank reads its own exit, the rows its
        sampler reads. An integer exit holds no NaN or infinity and is not
        read."""
        if not out.is_floating_point():
            return
        t0 = time.perf_counter_ns()
        ft = self.finite_time
        if ft is None:
            ft = self.finite_time = {
                "steps": 0,
                "host_ns": 0,
                "max_ns": 0,
                "pad_nonfinite_steps": 0,
            }
        ft["steps"] += 1
        n = finite_counts(out)
        if self._finite_reads is None:
            self._finite_reads = []
        self._finite_reads.append(
            FiniteRead(
                bucket,
                live,
                ft["steps"],
                out.numel() // max(int(out.shape[0]), 1),
                n,
                n.to("cpu", non_blocking=True),
            )
        )
        ns = time.perf_counter_ns() - t0
        ft["host_ns"] += ns
        ft["max_ns"] = max(ft["max_ns"], ns)

    def _finite_check(self, reads: list) -> None:
        """Raises MT.NonFiniteExit where a live row of an admitted step's
        exit counts short of its width (a NaN or an infinity), after logging
        MK_NONFINITE: the bucket, the live requests and rows, the step's
        ordinal among the steps read, each short row with its non-finite
        element count, the padded rows apart. Short padded rows alone stop
        nothing: they are counted (`finite_time`) and the first such step is
        logged."""
        import numpy as np

        for r in reads:
            counts = r.host.numpy()
            short = np.nonzero(counts < r.width)[0]
            if short.size == 0:
                continue
            live_rows = int(r.live) * MT.ROWS_PER_REQ
            bad = {int(i): int(r.width - counts[i]) for i in short}
            live_bad = {i: v for i, v in bad.items() if i < live_rows}
            rec = {
                "rank": self.rank,
                "bucket": r.bucket,
                "live": int(r.live),
                "live_rows": live_rows,
                "step": r.step,
                "width": r.width,
                "live_rows_nonfinite": len(live_bad),
                "pad_rows_nonfinite": len(bad) - len(live_bad),
                "rows": {str(i): v for i, v in bad.items()},
            }
            if not live_bad:
                ft = self.finite_time
                if ft is not None:
                    ft["pad_nonfinite_steps"] += 1
                    if ft["pad_nonfinite_steps"] == 1:
                        logger.warning("MK_NONFINITE_PAD %s", json.dumps(rec))
                continue
            logger.error("MK_NONFINITE %s", json.dumps(rec))
            first = sorted(live_bad)
            raise MT.NonFiniteExit(
                f"decode megakernel: b{r.bucket} step at {r.live} live "
                f"({live_rows} live rows, step {r.step}): {len(live_bad)} live "
                f"rows of the exit hold a NaN or an infinity (rows "
                f"{first[:16]}{' ...' if len(first) > 16 else ''}, up to "
                f"{max(live_bad.values())} of {r.width} elements a row; rank "
                f"{self.rank}; MK_NONFINITE)"
            )

    def attach_host_read(self, copy_state: Any) -> None:
        """Hands the admitted steps' flag copies and exit reads to the step's
        host read (the sampled tokens' AsyncTPUCopyState): checked after its
        event, which every copy issued before it is behind, where the tokens
        are released (TPU_MK_CUT_FLAGS_AT_RELEASE) or in its first wait, the
        flags first. Without one the device is synchronized and they are
        checked now. Under stage 2 the copy state also takes the ids of the
        requests the check ends (AsyncTPUCopyState.quarantined); a check with
        no copy state has no output to carry them and raises as stage 1
        does."""
        reads = self._flag_reads
        finite = self._finite_reads
        if not reads and not finite:
            return
        self._flag_reads = []
        self._finite_reads = []

        def check(sink: Any = None) -> None:
            if reads:
                self._flags_check(reads, sink)
            if finite:
                self._finite_check(finite)

        if copy_state is None:
            from vllm_torchtpu.utils import synchronize_tensors

            synchronize_tensors(None)
            check()
            return
        hold = (
            copy_state.before_release
            if envs.TPU_MK_CUT_FLAGS_AT_RELEASE
            else copy_state.after_wait
        )
        hold.append(lambda: check(copy_state))

    def _flags_check(self, reads: list, sink: Any = None) -> None:
        """Raises on a raised flag of any rank (MT.StepFlags.check: a union
        that skipped requests, ruling 120.2, an own-token patch that missed
        a request's group, design 23.4, a DSA index guard, an MLA core's
        overflow flag, or the row quarantine); logs each bucket's per-minute
        summary of max live tiles on rank 0. The counters are read first (a
        count stops nothing). Under stage 2, with the step's copy state as
        `sink`, a read of a quarantine bucket with its stamp names the
        quarantined requests instead of raising, and their ids go on
        `sink.quarantined` (_quar_end)."""
        stage2 = sink is not None and self.quar_stage2
        for bucket, _dev, host, order, read in reads:
            flags = self.ops[bucket].flags
            if flags.guard is not None:
                self._guard_hits(bucket, flags, host.numpy(), order, read.bounds)
            if flags.core is not None:
                self._core_hits(bucket, flags, host.numpy())
            if flags.counters is not None:
                self._counters_read(bucket, flags, host.numpy())
            named: list | None = (
                []
                if stage2 and flags.quar is not None and read.stamp is not None
                else None
            )
            line = flags.check(
                host.numpy(),
                f"b{bucket} step",
                order=order,
                live_rows=read.live_rows,
                req_ids=read.req_ids,
                entry=None if read.entry is None else read.entry[1].numpy(),
                stamp=None if named is None else read.stamp,
                quarantined=named,
                bounds=read.bounds,
            )
            if named:
                sink.quarantined.extend(self._quar_end(bucket, named, read.stamp))
            if line is not None and self.rank == 0:
                logger.info("Decode megakernel adapter b%d: %s", bucket, line)
            if envs.TPU_MK_CUT_FLAGS_LOG and self.rank == 0:
                self._flags_log(bucket, flags, host.numpy())

    def _quar_end(self, bucket: int, named: list, stamp: int | None) -> list[str]:
        """The ids of the requests a stage 2 read names (QuarFlags.named's
        records), each counted and logged once on rank 0 as MK_QUAR_END. A
        record without an id raises: it cannot be ended alone."""
        missing = [h for h in named if h["id"] is None]
        if missing:
            raise MT.RowQuarantineDefect(
                f"decode megakernel: the row quarantine named b{bucket} requests "
                f"with no id under stage 2: "
                + "; ".join(MT.QuarFlags.lines(missing, True))
            )
        ids = []
        with self._quar_lock:
            if self._quar_logged is None:
                self._quar_logged = OrderedDict()
            for h in named:
                rid = h["id"]
                ids.append(rid)
                if rid in self._quar_logged:
                    continue
                self._quar_logged[rid] = None
                while len(self._quar_logged) > 1024:
                    self._quar_logged.popitem(last=False)
                self.quar_ended += 1
                if self.rank == 0:
                    first = h["first"]
                    if first != MT.QUAR_ENTRY:
                        first = [first[0], MT.quar_point(first[1])]
                    logger.warning(
                        "MK_QUAR_END %s",
                        json.dumps(
                            {
                                "bucket": bucket,
                                "id": rid,
                                "request": h["request"],
                                "rows": h["rows"],
                                "ranks": h["ranks"],
                                "first": first,
                                "stamp": stamp,
                                "ended": self.quar_ended,
                            }
                        ),
                    )
        return ids

    def _quar_count(self) -> int:
        with self._quar_lock:
            return self.quar_ended

    def set_quar_stage2(self, on: bool, why: str | None = None) -> dict:
        """Turns stage 2 of the row quarantine on or off on this rank, as the
        engine core's one RPC asks (core/row_quarantine.py: the engine core
        has checked its own conditions; `why` is its refusal when `on` is
        False). On holds only where this rank's own conditions hold too
        (quar_stage2_refusal). Logged once; returns the rank's state."""
        if on:
            try:
                why = self.quar_stage2_refusal()
            except Exception as e:  # noqa: BLE001
                # (a condition that cannot be read is not shown: stage 1 holds)
                why = f"the conditions could not be read: {e!r}"
        self.quar_stage2 = bool(on) and why is None
        self.quar_stage2_why = why
        if self.rank == 0:
            logger.warning(
                "Decode megakernel adapter: row quarantine stage %d%s",
                2 if self.quar_stage2 else 1,
                " (a quarantined request is ended alone)"
                if self.quar_stage2
                else f" (a quarantined row stops the engine): {why}",
            )
        return {"rank": self.rank, "on": self.quar_stage2, "why": why}

    def quar_stage2_refusal(self) -> str | None:
        """Why this rank cannot run stage 2, None where it can: a bucket
        with the row quarantine bound, the flags checked where the tokens
        are released, every quarantine bucket's key giving form A
        (form_a_refusal), and page 0 of every pool all zero (page0_nonzero)."""
        if self.unbound is not None:
            return f"the adapter is unbound: {self.unbound}"
        if not self.quar_buckets:
            return "no bucket has the row quarantine"
        if self.bound_why is not None:
            return self.bound_why
        if not envs.TPU_MK_CUT_FLAGS_AT_RELEASE:
            return "TPU_MK_CUT_FLAGS_AT_RELEASE is off"
        assert self.geometry is not None
        for r in sorted(self.quar_buckets):
            why = form_a_refusal(self.ops[r], self.geometry.page)
            if why is not None:
                return f"b{r}: {why}"
        dirty = self.page0_nonzero()
        if dirty:
            some = ", ".join(f"{k} {v}" for k, v in list(dirty.items())[:4])
            return (
                f"page 0 holds non-zero words in {len(dirty)} pools (form A's "
                f"zero page): {some}"
            )
        return None

    def page0_nonzero(self) -> dict[str, int]:
        """Page 0 of each backbone layer's pools on this rank (latent, rotary,
        index): the count of its elements that are not zero, by
        "<layer>.<pool>", for those with any. Form A's contract (spec-rowquar
        site D) is that none has any for the pools' life. One device read
        (MT.null_page_words, the warmup's check)."""
        return {
            f"{li}.{what}": n for li, what, n in MT.null_page_words(self.layer_pools)
        }

    def _guard_hits(
        self, bucket: int, flags: Any, a: Any, order: Any, bounds: Any = None
    ) -> None:
        """Counts the step's raised guard rows (every rank's, as every rank
        reads them) in `guard_hits`, and logs each on rank 0 as MK_GUARD: the
        request, its index row, its visible extent and its tiles' bound. The
        check after stops the step (MT.IndexGuardRaised)."""
        hits = flags.guard_hits(a, order=order, bounds=bounds)
        if not hits:
            return
        self.guard_hits += len(hits)
        if self.rank == 0:
            for h in hits:
                logger.warning(
                    "MK_GUARD %s",
                    json.dumps({"bucket": bucket, "hits": self.guard_hits, **h}),
                )

    def _core_hits(self, bucket: int, flags: Any, a: Any) -> None:
        """Counts the step's raised MLA core flags (every rank's, summed over
        the ranks) in `core_hits`, and logs each raised kind on rank 0 as
        MK_CORE_FLAG: its kind and layers, the ranks that raised it and their
        count. The check after stops the step (MT.CoreFlagRaised)."""
        hits = flags.core_hits(a)
        if not hits:
            return
        self.core_hits += len(hits)
        if self.rank == 0:
            for h in hits:
                logger.warning(
                    "MK_CORE_FLAG %s",
                    json.dumps({"bucket": bucket, "hits": self.core_hits, **h}),
                )

    def _counters_read(self, bucket: int, flags: Any, a: Any) -> None:
        """Adds the step's counts of the per-lane DSA form (every rank's
        counters rows, MT.CounterRows.read: the rows that took the second
        round) to the bucket's totals, which status and MK_COUNTS carry, and
        logs a step with a count on rank 0 as MK_ROUND2. A count is never a
        flag: it raises nothing and the step goes on. The reader asks for the
        operands' clear where the step raised nothing (no guard row's word 0,
        no union or own-token row), which the step thread makes before the
        op's next call."""
        cr = flags.counters
        sums, by, held = cr.read(flags.counter_rows(a), lambda: flags.raised(a))
        if self.rank == 0 and any(sums.values()):
            logger.info(
                "MK_ROUND2 %s",
                json.dumps(
                    {
                        "bucket": bucket,
                        **sums,
                        "by_counter": by,
                        "held": held,
                        "totals": cr.status()["totals"],
                    }
                ),
            )

    def counter_totals(self) -> dict | None:
        """The per-lane DSA form's counts over the process's steps, every
        bucket's summed (each op counted once): by word, and the steps that
        had one; None where no op has counters."""
        if not self.counted:
            return None
        seen: list[Any] = []
        out: dict[str, int] = {"steps": 0}
        for cr in self.counted.values():
            if any(cr is s for s in seen):
                continue
            seen.append(cr)
            st = cr.status()
            out["steps"] += st["steps_counted"]
            for w, v in st["totals"].items():
                out[w] = out.get(w, 0) + v
        return out

    def _flags_log(self, bucket: int, flags: Any, a: Any) -> None:
        """One line a step (TPU_MK_CUT_FLAGS_LOG, rank 0): the op's call count
        and, per union row (an MLA lane call's records block), its live tiles
        and requests summed over the ranks; the rows' labels first. Written to
        local disk and copied to CDK_OUTPUT_DIR/mk-flags-b<bucket>.jsonl every
        30 s by a thread: a write a step on the outputs mount (gcsfuse) holds
        the step for about 130 ms."""
        import os

        if flags is None or flags.union is None:
            return
        logs = self.__dict__.setdefault("_flag_logs", {})
        if bucket not in logs:
            local = f"/tmp/mk-flags-b{bucket}.jsonl"
            f = open(local, "w")  # noqa: SIM115 - held open for the engine's life
            f.write(json.dumps({"labels": flags.union.labels}) + "\n")
            logs[bucket] = f
            dst = os.path.join(envs.CDK_OUTPUT_DIR or "/tmp", os.path.basename(local))
            if dst != local:
                _copy_every(local, dst, f, 30.0)
        u = a.reshape(flags.ranks, flags.rows, a.shape[1])[:, : flags.n_union]
        line = {
            "c": getattr(self.ops[bucket], "calls", None),
            "t": u[:, :, MT.FLAG_TILES].sum(axis=0).tolist(),
            "n": u[:, :, MT.FLAG_NREQ].sum(axis=0).tolist(),
        }
        logs[bucket].write(json.dumps(line) + "\n")

    def _readback(self, op, rb, runner, input_ids, positions, out) -> None:
        """Design 23.2 check 4 after one admitted step: the pools as the op
        left them (CutOp.readback_end), then the step's output against the
        stock backbone on the same step, which writes the step's KV again.
        With TPU_MK_READBACK_PLACEMENT the pages the op changed are put back
        first (CutOp.readback_restore), so stock writes from the same state."""
        from vllm_torchtpu.runner.mk_program import CutOp
        from vllm_torchtpu.utils import synchronize_tensors

        assert isinstance(op, CutOp)
        synchronize_tensors(None)
        rep = op.readback_end(rb)
        rep["entry"] = rb["entry"]
        tap = op.take_tap()
        if tap is not None:
            rep["tap"] = tap
        rep["live_reqs"] = rb.get("live_reqs")
        if "order" in rb:
            rep["order"] = rb["order"]
        if envs.TPU_MK_READBACK_PLACEMENT:
            rep["restore"] = op.readback_restore(rb)
        before = len(self.compare.results)
        ref = self._compare(runner, input_ids, positions, out)
        rep["exit_vs_stock"] = self.compare.results[before:]
        rep["exit_rows"] = self._exit_rows(out, ref, rb.get("live_reqs"))
        # What the stock step on the same padded step changes at the same
        # pages (it writes the step's KV again), and its rows against the
        # megakernel's and the staged slabs.
        synchronize_tensors(None)
        rep["stock_probe"] = op.probe_changed(rb, after_mk=True)
        rep["stock_rows"] = op.readback_stock(rb)
        rep["rank"] = self.rank
        self.readbacks.append(rep)
        logger.info("MK_READBACK %s", json.dumps(rep, default=str))

    def compare_next(self, n: int) -> None:
        self.compare.left = int(n)

    # ------------------------------------------------------------ counts

    def _count(self, why: str, detail: str) -> None:
        first = self.counts.get(why, 0) == 0
        self.counts[why] = self.counts.get(why, 0) + 1
        if not why.startswith("mk_b"):
            by = self.by_reqs.setdefault(self._step_reqs, {})
            by[why] = by.get(why, 0) + 1
            step_record.code(why)
        if self.rank == 0 and first and not why.startswith("mk_b"):
            logger.info(
                "Decode megakernel adapter: first '%s' step (%s)%s",
                why,
                detail,
                "" if why in ("mk", "mk_probe") else ": runs stock",
            )

    def _maybe_log(self) -> None:
        if self.rank == 0 and self.log_every and self.decisions % self.log_every == 0:
            logger.info("Decode megakernel adapter: %s", self.summary())
            # The cumulative counts by reason and by the step's requests, for
            # the share of each request count the op ran; with a per-lane
            # index, the rows that took its second round (ruling 316 P6).
            rec: dict[str, Any] = {
                "decisions": self.decisions,
                "counts": self.counts,
                "by_reqs": {str(n): c for n, c in sorted(self.by_reqs.items())},
            }
            totals = self.counter_totals()
            if totals is not None:
                rec["round2"] = totals
            deal = self._deal_status()
            if deal:
                rec["share_deal"] = deal
            hbm = _serving_hbm()
            if hbm:
                rec["hbm"] = hbm
            logger.info("MK_COUNTS %s", json.dumps(rec, sort_keys=True))

    def _deal_status(self) -> dict[str, Any]:
        """Under "group_extent": each such bucket's rule and share ranks,
        the share order's host time (DealTime) and the share words gates;
        nothing where no bucket deals so."""
        groups = {
            str(r): [v.rule, v.shares]
            for r, v in sorted(self.share_scan.items())
            if v.rule != SO.RULE
        }
        if not groups:
            return {}
        return {
            "rule": groups,
            "law": self.share_law,
            "compiled": self.deal_compiled,
            "host": (self.deal_time or DealTime()).record(),
            "share_words": self.share_words,
        }

    def summary(self) -> str:
        c = {k: v for k, v in self.counts.items() if v}
        mk = c.pop("mk", 0)
        per = {k: c.pop(k) for k in list(c) if k.startswith("mk_b")}
        return f"{self.decisions} decisions, mk {mk} {per}, declined {c or 'none'}"

    def oploop_rearm(self, calls: int | None = None) -> dict:
        """Arms one more TPU_MK_CUT_OPLOOP phase of `calls` calls
        (TPU_MK_CUT_OPLOOP_REARM_CALLS by default) at each op's next call.
        Every rank is armed between the same two steps (oploop_rearm_rpc), so
        the ranks loop together."""
        n = int(calls or envs.TPU_MK_CUT_OPLOOP_REARM_CALLS)
        out: dict[str, Any] = {"rank": self.rank, "calls": n, "armed": []}
        if not envs.TPU_MK_CUT_OPLOOP:
            out["error"] = "TPU_MK_CUT_OPLOOP is off"
            return out
        for op in self._unique_ops():
            op.oploop_rearm = n
            out["armed"].append(getattr(op, "rows", None))
        return out

    def oploop_arm(self, kind: str, n: int) -> dict:
        """oploop_rearm for one phase of a given kind (CutOp._oploop): "loop"
        with n calls, "call" (one call), or "restore" with n restores."""
        if kind not in ("loop", "call", "restore"):
            raise ValueError(f"op loop: no phase kind {kind!r}")
        out = self.oploop_rearm(max(int(n), 1))
        if "error" not in out:
            for op in self._unique_ops():
                op.oploop_kind = kind
            out["kind"] = kind
        return out

    def status(self) -> dict:
        checks = self.check_acc.cpu().tolist() if self.check_acc is not None else None
        return {
            "rank": self.rank,
            "op": self.op.name,
            "enabled": self.enabled,
            "unbound": self.unbound,
            "rows": self.rows,
            "built": sorted(self.steps),
            "ctx_cap": self.ctx_cap,
            "counts": dict(self.counts),
            "by_reqs": {str(n): dict(c) for n, c in sorted(self.by_reqs.items())},
            "decisions": self.decisions,
            "calls": {str(k): v for k, v in self.calls.items()},
            # every execution of each bucket's module: warm-up, served steps
            # and TPU_MK_CUT_OPLOOP's
            "op_calls": {
                str(r): getattr(op, "calls", None) for r, op in sorted(self.ops.items())
            },
            "hbm": _account() if envs.TPU_MK_CUT_OPLOOP else None,
            "table_checks": dict(
                zip(
                    (
                        "steps",
                        "live_rows",
                        "pos_mismatch_rows",
                        "write_mismatch_rows",
                        "bad_steps",
                    ),
                    checks[:5],
                )
            )
            if checks
            else None,
            "compare": list(self.compare.results),
            "readbacks": [
                {
                    "live_reqs": r.get("live_reqs"),
                    "ok": r.get("ok"),
                    "own_group_ok": (r.get("own_group") or {}).get("ok"),
                    "own_rows": r.get("own_rows"),
                    "probe": r.get("probe"),
                    "stock_probe": r.get("stock_probe"),
                    "exit_rel_l2": [
                        c.get("rel_l2") for c in r.get("exit_vs_stock") or []
                    ],
                }
                for r in self.readbacks
            ],
            "warm": dict(self.warm),
            # raised guard rows of served steps over every rank (ruling 279)
            "guard_hits": self.guard_hits,
            # raised MLA core flags of served steps, a kind a step
            "core_hits": self.core_hits,
            # the exit gate's warm-up control and time a call by bucket
            "finite_ctl": {
                str(r): v for r, v in sorted((self.finite_ctl or {}).items())
            },
            # the exit gate over served steps: steps read, host time a step,
            # steps whose padded rows alone were not finite
            "finite": None
            if self.finite_time is None
            else {
                "steps": self.finite_time["steps"],
                "host_us_mean": round(
                    self.finite_time["host_ns"]
                    / max(self.finite_time["steps"], 1)
                    / 1e3,
                    2,
                ),
                "host_us_max": round(self.finite_time["max_ns"] / 1e3, 2),
                "pad_nonfinite_steps": self.finite_time["pad_nonfinite_steps"],
            },
            # the row quarantine's stage (2: a request ended alone), why stage
            # 2 was refused, and the requests it ended
            "quar_stage": 2 if self.quar_stage2 else 1,
            "quar_stage2_why": self.quar_stage2_why,
            "quar_ended": self._quar_count(),
            # the per-lane index's second-round rows over every rank and
            # served step (ruling 316 P6), and each bucket's reader
            "round2": self.counter_totals(),
            "counters": {str(r): cr.status() for r, cr in sorted(self.counted.items())},
            "union": {
                str(r): op.flags.union.status()
                for r, op in sorted(self.ops.items())
                if self.flag_check
                and op.flags is not None
                and op.flags.union is not None
            },
            "ops": {
                str(r): {
                    k: v
                    for k, v in getattr(op, "info", {}).items()
                    if k in OP_STATUS_KEYS
                }
                for r, op in sorted(self.ops.items())
            },
            "share_order": {
                "on": self.order_on,
                "ireq": {str(r): v.ireq for r, v in sorted(self.share_scan.items())},
                "own_scan": {
                    str(r): v.own_scan for r, v in sorted(self.share_scan.items())
                },
                **self.order_counts,
                **self._deal_status(),
            },
            "warm_shapes": {str(k): v for k, v in self.warm_shapes.items()},
            "geometry": dataclasses.asdict(self.geometry) if self.geometry else None,
            # (TPU_MK_RO_DIGEST: each op's read-only operands against their
            # bind digests, after the steps it ran so far)
            "ro_digest": {
                str(r): op.ro_digest_check()
                for r, op in sorted(self.ops.items())
                if getattr(op, "ro_bind", None) is not None
            },
            # (TPU_MK_ENGINE_CHECK: each engine tensor the op takes in place
            # still the engine's, CutOp.engine_live)
            "engine_live": {
                str(r): op.engine_live()
                for r, op in sorted(self.ops.items())
                if getattr(op, "engine_pos", ()) and envs.TPU_MK_ENGINE_CHECK
            },
        }


class WarmStep:
    """A bucket's step program called with the warm-up's own metadata for
    the layer its tables read (mk_alternate.warm_metadata): verify requests
    of 4 rows, each on its own pages."""

    def __init__(self, step: Any, md_layer: str, rows: int, num_pages: int) -> None:
        self.step = step
        self.md_layer = md_layer
        self.rows = rows
        self.num_pages = num_pages

    def __call__(self, input_ids, positions, scratch, *order):
        from vllm.forward_context import get_forward_context

        from vllm_torchtpu.runner import mk_alternate as MA

        fc = get_forward_context()
        saved = fc.attn_metadata
        if not isinstance(saved, dict):
            return self.step(input_ids, positions, scratch, *order)
        md = copy.copy(saved[self.md_layer])
        md.seq_lens, md.query_start_loc, md.block_tables = MA.warm_metadata(
            md.seq_lens, md.query_start_loc, md.block_tables, self.rows, self.num_pages
        )
        fc.attn_metadata = {**saved, self.md_layer: md}
        try:
            return self.step(input_ids, positions, scratch, *order)
        finally:
            fc.attn_metadata = saved


def _utc_now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _all_ranks(ok: bool) -> bool:
    """True on every rank iff `ok` on every rank (the world's CPU group)."""
    from vllm.distributed.parallel_state import get_world_group

    t = torch.tensor([1 if ok else 0], dtype=torch.int32)
    torch.distributed.all_reduce(
        t, op=torch.distributed.ReduceOp.MIN, group=get_world_group().cpu_group
    )
    return bool(t.item())


# What the fingerprints in MK_IDENTITY are. torch_tpu keeps no executable
# fingerprint a process can read (_get_cache_stats().per_entry_stats holds
# compilation_duration, last_read and read_count); libtpu logs "Executable
# fingerprint" only when it compiles, not for a program from its disk caches.
IDENTITY_KINDS = {
    "mk_fp": "MLIR module fingerprint torch_tpu compiles and calls the kernel "
    "under (JaxCallable.kernel_key_to_mlir_fingerprint); with the libtpu flags "
    "and the layout it names the module's executable",
    "front_fp": "_graph_fingerprint of the FX graph the step's first piece's "
    "executable was built from (the saved one when loaded), tpu_compiler.ARTIFACTS: "
    "its code and constants. They carry front_settings: the request slots and "
    "table entries a request of the attention metadata, the table geometry but "
    "the member, the bucket's rows, share order and split, the table check, the "
    "TP size. front_signature_fp: its input shapes and dtypes. front_not_traced: "
    "the KV fold, its wire, the DCP identity, the recompute warm-up and the step "
    "record, which leave the graph as is",
    "executable_fp": "not readable in the process",
    "aliases": "every buffer the bucket's first call passed as more than one "
    "operand, each operand's name, role and write status (mk_alias.first_call; "
    "a written one is refused); null before the op's first call",
    "flags_at_release": "TPU_MK_CUT_FLAGS_AT_RELEASE: the step flags are checked "
    "where the step's tokens are released (off: at the copy's first wait)",
    "libtpu": "argv libtpu logged for this process (its log under TPU_LOG_DIR), "
    "hashed without the slice's addresses and ports; xla_flags_sha: its --xla "
    "entries only; init_args_sha: LIBTPU_INIT_ARGS as libtpu got it",
}
# Engine settings checked not to enter the front graph's trace (the DCP
# identity and the KV fold with its wire are transfer modes of the connector
# and the scheduler, the workers keep every block and the fold's programs are
# graphs of their own; the step record is host code); logged beside
# front_settings so a record compares them too.
MK_FRONT_NOT_TRACED = (
    "TPU_RAIDEN_GLM_DCP_FOLD",
    "TPU_RAIDEN_GLM_DCP_FOLD_WIRE",
    "TPU_RAIDEN_GLM_DCP_IDENTITY",
    "VLLM_TPU_STEP_RECORD",
)


def _front_not_traced_value(name: str) -> Any:
    """A MK_FRONT_NOT_TRACED setting as its registry reads it: the fold's
    switches from fold_envs, the rest from mk_envs."""
    from vllm_torchtpu import fold_envs

    if name in fold_envs.environment_variables:
        return getattr(fold_envs, name)
    return getattr(envs, name)


# libtpu argv entries that differ by process or by run, not by program: the
# slice builder's worker addresses and port, the metrics service's primary.
_ARGV_PER_PROCESS = (
    "--deepsea_slice_builder_worker_addresses",
    "--deepsea_slice_builder_worker_port",
    "--runtime_metric_service_primary",
    "--metrics_aggregation_for_addresses",
)
_LAYOUTS = {0: "dlo", 1: "dhi"}


def identity(
    rank: int,
    buckets: list[tuple[int, Any, str]],
    coords: list[list[int] | None],
    artifacts: dict[tuple[str, str], dict[str, Any]],
) -> dict[str, Any]:
    """The megakernel start's identity on this rank: the layout (where rank 0
    sits: z = 0 dlo, z = 1 dhi), the op's mesh, and for each bucket (rows, op,
    step prefix) its export key, module fingerprint and step pieces."""
    rows_out = []
    mesh: list[int] = []
    for rows, op, prefix in buckets:
        cal = op.callable
        # (another callable class than JaxCallable holds neither)
        m = getattr(cal, "mesh", None)
        if m is not None and not mesh:
            mesh = [int(d.id) for d in m.devices.flat]
        fps = sorted(set(getattr(cal, "kernel_key_to_mlir_fingerprint", {}).values()))
        pieces = {
            key: dict(v)
            for (cache_dir, key), v in sorted(artifacts.items())
            if os.path.basename(os.path.normpath(cache_dir)) == prefix
        }
        front = next((k for k in pieces if k.endswith("subgraph_0")), None)
        rows_out.append(
            {
                "rows": rows,
                "prefix": prefix,
                "export_key": op.info.get("export_key"),
                "aliases": op.info.get("aliases"),
                "mk_fp": fps[0] if len(fps) == 1 else (fps or None),
                "registered": op.info.get("registered"),
                "front_key": front,
                "front_fp": pieces[front]["graph_fp"] if front else None,
                "front_signature_fp": pieces[front].get("signature_fp")
                if front
                else None,
                "front_how": pieces[front]["how"] if front else None,
                "pieces": pieces,
            }
        )
    z0 = coords[0][2] if coords and coords[0] and len(coords[0]) > 2 else None
    first = rows_out[0] if rows_out else {}
    return {
        "rank": rank,
        "layout": "?" if z0 is None else _LAYOUTS.get(z0, "?"),
        "mesh": mesh,
        "device": mesh[rank] if rank < len(mesh) else None,
        "coords": coords[rank] if rank < len(coords) else None,
        "rank0_coords": coords[0] if coords else None,
        "export_key": first.get("export_key"),
        "mk_fp": first.get("mk_fp"),
        "front_fp": first.get("front_fp"),
        "front_signature_fp": first.get("front_signature_fp"),
        "buckets": rows_out,
        "kinds": IDENTITY_KINDS,
    }


def _sha(items: list[str]) -> str:
    return hashlib.sha256("\n".join(items).encode()).hexdigest()[:16]


def libtpu_identity(log_dir: str, pid: int, init_args: str) -> dict[str, Any]:
    """libtpu's flags for this process: the argv it logged at start (its INFO
    log for `pid` in `log_dir`) hashed without the entries that differ by
    process or run, its --xla entries alone, and LIBTPU_INIT_ARGS."""
    import glob
    import re

    out: dict[str, Any] = {
        "init_args_sha": _sha(init_args.split()),
        "init_args_n": len(init_args.split()),
        "source": None,
    }
    pattern = os.path.join(glob.escape(log_dir), f"*.INFO.*.{pid}")
    argv: list[str] = []
    for path in sorted(glob.glob(pattern)):
        with open(path, errors="replace") as f:
            for i, line in enumerate(f):
                m = re.search(r"\] argv\[(\d+)\]: '(.*)'$", line.rstrip("\n"))
                if m:
                    argv.append(m.group(2))
                elif argv or i > 2000:
                    break
        if argv:
            out["source"] = path
            break
    if not argv:
        return out
    kept = [a for a in argv[1:] if a.split("=", 1)[0] not in _ARGV_PER_PROCESS]
    out.update(
        argv_sha=_sha(kept),
        argv_n=len(argv),
        xla_flags_sha=_sha([a for a in kept if a.startswith("--xla_")]),
        dropped=sorted({a.split("=", 1)[0] for a in argv[1:]} & set(_ARGV_PER_PROCESS)),
    )
    return out


def _gather_coords() -> list[list[int] | None]:
    """Each world rank's device coordinates (the runtime's local device
    attributes), gathered over the world's CPU group."""
    from vllm.distributed.parallel_state import get_world_group

    try:
        mine = torch.tpu._get_local_device_attributes().get("coords")
        mine = [int(c) for c in mine] if mine is not None else None
    except Exception:  # noqa: BLE001
        mine = None
    group = get_world_group().cpu_group
    out: list[Any] = [None] * torch.distributed.get_world_size(group)
    torch.distributed.all_gather_object(out, mine, group=group)
    return out


def _xla_entries() -> int | None:
    try:
        return len(torch.tpu._get_cache_stats().per_entry_stats)
    except Exception:  # noqa: BLE001
        return None


def _delta(a: int | None, b: int | None) -> int | None:
    return None if a is None or b is None else b - a


def _copy_every(src: str, dst: str, f: Any, period_s: float) -> None:
    """Copies the file `src` (held open as `f`) to `dst` every `period_s`
    seconds from a daemon thread."""
    import shutil
    import threading

    def run() -> None:
        while True:
            time.sleep(period_s)
            try:
                f.flush()
                shutil.copyfile(src, dst)
            except OSError as e:
                logger.warning("flags log copy to %s failed: %r", dst, e)

    threading.Thread(target=run, name="mk-flags-log-copy", daemon=True).start()


def _account() -> dict:
    """This rank's allocator account and executable cache entry count."""
    from vllm_torchtpu.worker import hbm_account

    pc = hbm_account.program_cache()
    return {
        **hbm_account.allocator_stats(),
        "executables": pc.get("entries", pc.get("entries_error")),
    }


def release_device_hold(device: Any) -> dict:
    """Has the runtime give back what the device holds besides live buffers.

    The ask is one buffer RELEASE_ASK_OVER past the device's free bytes
    (limit less buffers and loaded programs' reserved regions), so it fails
    first; the runtime's out-of-memory retry then defragments the device
    (TpuClient::DefragmentMemory), which unloads every loaded program (its
    data and reserved region) and moves the buffers together, and the retried
    ask lands. The buffer is dropped at once. A program unloaded here loads
    again at its next run. Returns the allocator's bytes before and after; a
    retry that still finds no room leaves the device as the defragment left
    it and is recorded, not raised."""
    from vllm_torchtpu.utils import synchronize_tensors

    def stats() -> dict:
        s = torch.accelerator.memory_stats()
        _free, limit = torch.accelerator.get_memory_info()
        alloc = int(s.get("allocated_bytes.all.current", 0))
        return {
            "allocated": alloc,
            "reserved": int(s.get("reserved_bytes.all.current", 0)),
            "free": int(limit) - alloc,
        }

    try:
        before = stats()
    except Exception as e:  # noqa: BLE001
        return {"error": repr(e)[:200]}
    ask = before["free"] + RELEASE_ASK_OVER
    t0 = time.monotonic()
    out: dict[str, Any] = {"before": before, "ask": ask}
    try:
        # (rows of 1 KiB: no dimension past 2**31 however large the ask)
        probe = torch.zeros((-(-ask // 1024), 1024), dtype=torch.uint8, device=device)
        synchronize_tensors([probe])
        del probe
        synchronize_tensors(None)
        out["landed"] = True
    except Exception as e:  # noqa: BLE001
        out["landed"] = False
        out["why"] = repr(e)[:300]
    out["s"] = round(time.monotonic() - t0, 3)
    try:
        out["after"] = stats()
    except Exception as e:  # noqa: BLE001
        out["after"] = {"error": repr(e)[:200]}
    return out


def _serving_hbm() -> dict:
    """The allocator's bytes now and at their peak since the worker's ready
    snapshot reset the peaks (TPU_HBM_ACCOUNT), with the free bytes at that
    peak: the served steps' high-water mark, programs they load again
    included. Empty without the account."""
    from vllm_torchtpu.worker import hbm_account

    if not hbm_account.enabled():
        return {}
    s = hbm_account.allocator_stats()
    keys = ("allocated", "reserved", "peak_allocated", "peak_in_use", "limit")
    out = {k: s[k] for k in keys if s.get(k) is not None}
    if "limit" in out and "peak_allocated" in out:
        out["free_at_peak"] = out["limit"] - out["peak_allocated"]
    return out


def _hbm() -> dict:
    """This device's free and total HBM after warming, in bytes."""
    try:
        free, total = torch.accelerator.get_memory_info()
        return {"free": int(free), "total": int(total)}
    except Exception as e:  # noqa: BLE001
        return {"error": repr(e)[:200]}


def mk_paddings(paddings: list[int], buckets: list[int]) -> list[int]:
    """The runner's token paddings with each one under the largest bucket
    that is no bucket left out, so a decode step whose rows fit a bucket pads
    to that bucket (the op runs only at a step the runner padded to one of its
    buckets, MT.classify_step "runner_bucket")."""
    top = max(buckets)
    return [p for p in paddings if p >= top or p in buckets]


def partial_buckets(rows: list[int]) -> dict[int, bool | frozenset[int]]:
    """Each bucket's partial steps its key is declared to take: True for
    every live request count, the counts its declaration lists, or False.
    The declaration beside the bucket's program config (TPU_MK_PROGRAM_CONFIG,
    "{rows}" replaced by the bucket, then ".partial.json") lists the key
    TPU_MK_CUT_EXPECT_KEY names for that bucket under "keys", and under
    "live" the counts where only those are taken. The composed program builds
    each request slot of its rows live on the MLA layers, so an empty slot's
    rows run through the step as a request's would; only counts whose
    read-back kept the live rows finite and agreeing with stock are declared
    (written by the key flow, never by hand). The declaration sits beside the
    config, not in it: the config is part of the export key's inputs."""
    from vllm_torchtpu.runner.mk_program import expected_key

    out: dict[int, bool | frozenset[int]] = {r: False for r in rows}
    path = envs.TPU_MK_PROGRAM_CONFIG
    if not path or not envs.TPU_MK_CUT_EXPECT_KEY.strip():
        return out
    for r in rows:
        decl = path.replace("{rows}", str(r))
        decl = (decl[:-5] if decl.endswith(".json") else decl) + ".partial.json"
        if not os.path.isfile(decl):
            continue
        with open(decl) as f:
            d = json.load(f)
        key = f"{r}:{expected_key(envs.TPU_MK_CUT_EXPECT_KEY, r)}"
        if d.get("partial_buckets") is not True or key not in d.get("keys", []):
            continue
        live = (d.get("live") or {}).get(key)
        out[r] = True if live is None else frozenset(int(n) for n in live)
    return out


def bucket_paddings(runner: Any, buckets: list[int]) -> list[int]:
    """Sets the runner's token paddings and compile sizes to mk_paddings of
    them; returns the paddings left out. Runs at load, before any compile."""
    have = [int(p) for p in runner.num_tokens_paddings]
    keep = mk_paddings(have, buckets)
    gone = sorted(set(have) - set(keep))
    if gone:
        runner.num_tokens_paddings = keep
        cc = runner.vllm_config.compilation_config
        cc.compile_sizes = [s for s in cc.compile_sizes if int(s) not in gone]
        logger.info(
            "Decode megakernel adapter: token paddings %s left out (under bucket "
            "%d and no bucket); paddings now %s",
            gone,
            max(buckets),
            keep,
        )
    return gone


def maybe_create(runner: Any) -> MkEngine | None:
    return MkEngine.maybe_create(runner)
