# SPDX-License-Identifier: Apache-2.0
"""q38 W0 (``VLLM_TPU_W0``, default off): the serving conversion of the
whole-step program, common parts (design-wholestep-2 sections 4, 7, 8; Ruling
123 L563 item 1).

On an eligible step (the guard below) the target forward is one step model,
compiled once at 256 rows:

1. the stock front: embedding, layer 0 and layer 1's PLE, exactly as the
   stock forward runs them (layer 0 hands whole streams to layer 1 because
   the HC decode fold never defers into a PLE layer);
2. the table fill (runner/w0_tables.py);
3. the program, layers 1-47 and the final mixer: one torch op over the EP
   mesh whose JAX entry is Compare's (runner/w0_interface.py), its operands
   bound by role (runner/w0_operands.py); the pool, the mixed rows, the
   streams and layer 47's selection sink are operands it writes through
   their plain refs, and the call returns only small words that keep it live.

The stock tail (logits, verify, drafts) reads the mixed rows and the streams
from the buffers the program wrote (two, alternated step by step) and the
sink draft step 0 reads. Exactly one executable holds the program: shadow
steps run the same step model.

Guard (host values): one chunk, no embeds, every request K + 1 = 4 rows with
K drafts, 33 to 64 requests (more than half the 256-token budget), every
request with context, and no debug hook that reads inside the forward
(SEL_DUMP, MOE_ROUTE_DUMP, LAYER_DIGEST, DCP_MERGE_CHECK). The verification
mode is not looked at, so real verification goes through. An eligible step
runs in the 256-token, 64-request bucket (M-host's override); steps of 128
rows or fewer keep their own bucket and run stock.

Modes:

- ``shadow``: the program runs only on shadow steps and serves nothing.
- ``serve``: the program serves eligible steps; refused at arm unless the
  bound program is a package allowed to serve and lowered from the snap
  Compare's walk passed (the test double never is).

Shadow step (gate 3; the first 64 eligible steps, then every 512th): the
pool spans the program writes are saved, the step model runs (the stock
front once, the program, rows and sink into private buffers), the spans are
swapped (the program's bytes into the buffer, the saved bytes back), a stock
program of layers 1-47 and the final mixer compiled at 256 rows runs on the
same streams and serves the step, and the two are compared
(runner/w0_check.py). The compare's bounds are end-state bounds: it detects
binding faults, and four shadow steps carry one planted fault each (a wrong
operand, a wrong table entry, a wrong address, a stale page) that must fail
(Ruling 125 L578). Composition rests on Compare's bit-for-bit walk of the
snap that serves.

Read-back (gate 4; every 512th served step): page 0 and a sample of pages
the step does not write are checksummed before and after the step.

Executable hash (gate 5): logged after warm-up from every rank's compiled
artifacts with the snap the program was lowered from and the snap the walk
passed; ranks that differ decline the program for the process.
"""

from __future__ import annotations

import atexit
import contextlib
import copy
import dataclasses
import functools
from typing import Any

import numpy as np
import torch
from torch import nn

from vllm_torchtpu import envs
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.runner import w0_check, w0_standin, w0_tables
from vllm_torchtpu.runner.w0_check import Schedule

logger = init_logger(__name__)

ENV = "VLLM_TPU_W0"
TAG = "model_w0"
STOCK_TAG = "model_w0_stock"
_K = 3
_MAX_REQS = 64
_MAX_TOKENS = 256
FIRST_LAYER = 1
# Debug hooks that read inside the forward (design D9).
DEBUG_HOOKS = (
    "VLLM_TPU_QSA_SEL_DUMP",
    "VLLM_TPU_MOE_ROUTE_DUMP",
    "VLLM_TPU_LAYER_DIGEST",
    "VLLM_TPU_QSA_DCP_MERGE_CHECK",
)
# Pages of the read-back's untouched sample besides page 0.
READBACK_SAMPLE = 63
LOG_EVERY = 4096


def mode_and_schedule() -> tuple[str, Schedule]:
    return w0_check.parse_options(envs.VLLM_TPU_W0)


def debug_hooks_on() -> list[str]:
    return [name for name in DEBUG_HOOKS if getattr(envs, name)]


def classify(
    rows,
    spec_lens,
    k: int,
    *,
    num_chunks: int,
    embeds: bool,
    context_lens,
    hooks,
    max_tokens: int = _MAX_TOKENS,
) -> tuple[str, str | None]:
    """("E", None) for a step W0 takes, else ("stock", reason)."""
    if hooks:
        return "stock", "debug_hook"
    kind, reason = w0_standin.classify(
        rows,
        spec_lens,
        k,
        num_chunks=num_chunks,
        synthetic=True,
        embeds=embeds,
        max_tokens=max_tokens,
    )
    if kind == "Lo":
        return "stock", "low_rows"
    if kind == "E" and any(int(c) <= 0 for c in context_lens):
        return "stock", "no_state"
    return kind, reason


# The step model and the stock program ----------------------------------------


def front(
    backbone,
    input_ids,
    positions,
    *,
    query_start_loc,
    ngram_context,
    state_slots,
    context_lens,
    valid_tokens,
    main_block_table,
    compressed_block_table,
):
    """The streams entering layer 1's attention mix: embedding, layer 0 and
    layer 1's PLE as ``Qwen4ExpBackbone._forward_impl`` runs them on a
    replicated first-stage step (the host or hoisted PLE lookup first)."""
    from vllm_torchtpu.models.vllm.qwen4_exp.ple import PLEInputs

    layers = backbone.layers
    ple = layers[FIRST_LAYER].ple
    ple_raw = None
    ple_token = None
    ple_inputs = None
    if backbone.host_ple_index is not None:
        ple_inputs = PLEInputs(input_ids, query_start_loc, ngram_context)
        if (
            envs.VLLM_TPU_PLE_HOST_OVERLAP
            and backbone.host_ple_index > backbone.stage.start
        ):
            ple_token = ple.lookup_start(ple_inputs, query_start_loc[-1:])
        else:
            ple_raw = ple.lookup_for_model(ple_inputs, query_start_loc[-1:])
    if envs.VLLM_TPU_PLE_LOOKUP_HOIST and backbone.resident_ple_index is not None:
        ple_raw = ple.lookup_resident(
            PLEInputs(input_ids.to(torch.int64), query_start_loc, ngram_context),
            query_start_loc[-1:],
        )
    hidden = backbone.embed_tokens(input_ids).repeat(1, backbone.hc_count)
    pos64 = positions.to(torch.int64)
    ids64 = input_ids.to(torch.int64)
    hidden = layers[0](
        hidden,
        pos64,
        ids64,
        query_start_loc,
        ngram_context,
        state_slots,
        context_lens,
        valid_tokens,
        main_block_table,
        compressed_block_table,
        ple_raw,
    )
    if ple_token is not None:
        ple_raw = ple.lookup_finish(ple_token, ple_inputs, hidden)
    return layers[FIRST_LAYER].apply_ple(
        hidden,
        ids64,
        query_start_loc,
        ngram_context,
        state_slots,
        context_lens,
        ple_raw,
    )


def stock_rest(
    backbone,
    x,
    input_ids,
    positions,
    *,
    query_start_loc,
    ngram_context,
    state_slots,
    context_lens,
    valid_tokens,
    main_block_table,
    compressed_block_table,
):
    """Layers 1-47 and the final mixer of ``_forward_impl`` on the streams
    after layer 1's PLE (the caller holds layer 1's PLE off, see
    ``_ple_held_off``); returns (mixed, streams)."""
    layers = backbone.layers
    stage = list(range(FIRST_LAYER, len(layers)))
    fold = envs.TPU_QWEN4_HC_DECODE_FOLD or envs.TPU_QWEN4_HC_PREFILL_FOLD
    pos64 = positions.to(torch.int64)
    ids64 = input_ids.to(torch.int64)
    pending, hidden = None, x
    for position, index in enumerate(stage):
        layer = layers[index]
        if position + 1 < len(stage):
            defer = fold and layers[stage[position + 1]].ple is None
        else:
            defer = fold and backbone.last_stage
        output = layer(
            hidden,
            pos64,
            ids64,
            query_start_loc,
            ngram_context,
            state_slots,
            context_lens,
            valid_tokens,
            main_block_table,
            compressed_block_table,
            None,
            combine_from=pending,
            defer_combine=defer,
        )
        if defer:
            pending, hidden = (layer.mlp_hyper_connection, *output), None
        else:
            pending, hidden = None, output
    if pending is not None:
        last_hc, last_output, last_residual = pending
        mixed, (hidden, _) = last_hc.combine_mix(
            last_output,
            last_residual,
            backbone.hyper_connection_mixer,
            prefill_fused=False,
            prefill_fold=envs.TPU_QWEN4_HC_PREFILL_FOLD,
        )
    else:
        mixed = backbone.hyper_connection_mixer.mix(hidden)[0]
    return mixed, hidden


@contextlib.contextmanager
def _ple_held_off(layer):
    """Layer 1 without its PLE while the stock program traces and runs: its
    input already carries the PLE addend from the step model's front, and a
    second PLE would write the PLE history twice."""
    saved = layer.ple
    layer.ple = None
    try:
        yield
    finally:
        layer.ple = saved


def _step_model_cls():
    from vllm.compilation.decorators import support_torch_compile

    @support_torch_compile(
        dynamic_arg_dims={
            "input_ids": 0,
            "positions": 0,
            "inputs_embeds": 0,
            "valid_tokens": 0,
        }
    )
    class W0StepModel(nn.Module):
        """The served step: stock front, table fill, the program. The rows
        and the sink are written by the program through the buffers passed
        in (``out_mixed``, ``out_streams``, ``sink``); the step returns
        them, the program's entry streams (for the shadow steps' stock
        program) and the call's outputs, which keep the call live."""

        def __init__(self, *, vllm_config, prefix: str = "", backbone, w0) -> None:
            super().__init__()
            self.prefix = prefix
            self.backbone = backbone
            object.__setattr__(self, "_w0", w0)
            self.w0_names = {}
            for i, (name, t) in enumerate(w0.ops.weights.items()):
                setattr(self, f"w0_w{i}", nn.Parameter(t, requires_grad=False))
                self.w0_names[name] = f"w0_w{i}"

        def forward(
            self,
            input_ids,
            positions,
            inputs_embeds=None,
            *,
            query_start_loc,
            ngram_context,
            state_slots,
            context_lens,
            valid_tokens,
            main_block_table,
            compressed_block_table,
            plant,
            out_mixed,
            out_streams,
            sink,
        ):
            w0 = self._w0
            x = front(
                self.backbone,
                input_ids,
                positions,
                query_start_loc=query_start_loc,
                ngram_context=ngram_context,
                state_slots=state_slots,
                context_lens=context_lens,
                valid_tokens=valid_tokens,
                main_block_table=main_block_table,
                compressed_block_table=compressed_block_table,
            )
            tables = w0_tables.plant_tables(
                w0.fill(positions, context_lens, valid_tokens), plant, w0.k + 1
            )
            per_step = {
                "streams": w0_tables.entry_rows(x, tables["live"], w0.k + 1, plant),
                "out_mixed": out_mixed,
                "out_streams": out_streams,
                "sink": sink,
            }
            args = []
            for o in w0.program.spec.operands:
                if o.role in per_step:
                    args.append(per_step[o.role])
                elif o.role == "pool":
                    args.append(w0.pool)
                elif o.role == "table":
                    args.append(w0_tables.ordered(tables, (o.name,))[0])
                elif o.role == "weight":
                    args.append(getattr(self, self.w0_names[o.name]))
                elif o.role == "expert":
                    args.append(w0.ops.experts[o.name])
                elif o.role == "static":
                    args.append(w0.ops.static[o.name])
                else:
                    args.append(w0.ops.scratch[o.name])
            outs = w0.program_op(args)
            return (out_mixed, out_streams, x, *outs)

    return W0StepModel


def _stock_model_cls():
    from vllm.compilation.decorators import support_torch_compile

    @support_torch_compile(
        dynamic_arg_dims={
            "x": 0,
            "input_ids": 0,
            "positions": 0,
            "valid_tokens": 0,
        }
    )
    class W0StockModel(nn.Module):
        """Shadow steps: stock layers 1-47 and the final mixer on given
        streams, compiled at 256 rows."""

        def __init__(self, *, vllm_config, prefix: str = "", backbone) -> None:
            super().__init__()
            self.prefix = prefix
            self.backbone = backbone

        def forward(
            self,
            x,
            input_ids,
            positions,
            *,
            query_start_loc,
            ngram_context,
            state_slots,
            context_lens,
            valid_tokens,
            main_block_table,
            compressed_block_table,
        ):
            return stock_rest(
                self.backbone,
                x,
                input_ids,
                positions,
                query_start_loc=query_start_loc,
                ngram_context=ngram_context,
                state_slots=state_slots,
                context_lens=context_lens,
                valid_tokens=valid_tokens,
                main_block_table=main_block_table,
                compressed_block_table=compressed_block_table,
            )

    return W0StockModel


# The program op ---------------------------------------------------------------


def build_program_op(program, mesh, axis: str):
    """The program as one torch op whose single argument is the operand list
    in the program's call order (torch's custom op takes at most 64
    arguments; the 188 experts alone exceed that), over the EP mesh with
    every operand and output sharded on dim 0. No operand is donated or
    aliased: the pool, the rows and the sink are written by plain ref."""
    from jax.sharding import PartitionSpec

    from vllm_torchtpu.kernels.closure_op_name import closure_op_name
    from vllm_torchtpu.megakernel_runtime.exported_bridge import (
        make_typed_step_wrapper,
        sharded_jax_callable,
    )

    spec = program.spec
    n_in = len(spec.operands)
    n_out = len(spec.outputs)
    key = (
        mesh,
        axis,
        spec.package,
        spec.rev,
        spec.export_key,
        tuple((o.name, o.role) for o in spec.operands),
        tuple((o.name, o.shape, str(o.dtype)) for o in spec.outputs),
    )
    name = closure_op_name("q38_w0::program", key)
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

    @torch.library.custom_op(name, mutates_args=())
    def op(args: list[torch.Tensor]) -> list[torch.Tensor]:
        return list(call(*args))

    @op.register_fake
    def _(args):
        return [args[0].new_empty(o.shape, dtype=o.dtype) for o in spec.outputs]

    return op, name


# Shadow and read-back programs ------------------------------------------------


def _named(fn, name: str):
    import types

    code = fn.__code__.replace(co_name=name)
    return types.FunctionType(
        code, fn.__globals__, name, fn.__defaults__, fn.__closure__
    )


def _compile(fn, name: str):
    """A torch.compile'd function with its own code object (so its own
    dynamo cache) and no guards; called only at its warm-up shapes."""
    return torch.compile(
        _named(fn, name),
        backend="tpu",
        fullgraph=True,
        dynamic=False,
        options=w0_standin._no_guards(),
    )


def gdn_spans(pages: torch.Tensor, live: torch.Tensor) -> torch.Tensor:
    """Write-set spans of the GDN class: (layer, request) pages of live
    requests, -1 elsewhere, flattened layer-major."""
    req = torch.arange(pages.shape[1], dtype=torch.int32, device=pages.device)
    return torch.where((req < live)[None, :], pages, -1).reshape(-1)


def untouched_sample(
    table: torch.Tensor,
    ctx: torch.Tensor,
    live: torch.Tensor,
    *,
    requests: int,
    entry_tokens: int,
    k: int,
) -> torch.Tensor:
    """Page 0 and ``k`` main-KV pages the step does not write: entries of
    live requests' block tables wholly before the window's entry (``ctx //
    entry_tokens``), picked in a fixed hashed order; -1 where there are
    fewer."""
    t = table.reshape(requests, -1).to(torch.int32)
    cols = torch.arange(t.shape[1], dtype=torch.int32, device=t.device)
    reqs = torch.arange(requests, dtype=torch.int32, device=t.device)
    past = (cols[None, :] < (ctx[:requests] // entry_tokens)[:, None]) & (reqs < live)[
        :, None
    ]
    flat = t.reshape(-1)
    idx = torch.arange(flat.shape[0], dtype=torch.int64, device=t.device)
    score = torch.where(
        past.reshape(-1), (idx * 2654435761) % 2147483647, torch.full_like(idx, 2**40)
    )
    order = torch.topk(score, k, largest=False).indices
    picked = torch.where(score[order] < 2**40, flat[order], -1)
    return torch.cat(
        [torch.zeros(1, dtype=torch.int32, device=t.device), picked.to(torch.int32)]
    )


def save_body(
    gather,
    pool,
    buf,
    indices,
    read_offsets,
    context_lens,
    positions,
    valid_tokens,
    *,
    window: int,
    requests: int,
):
    """Shadow step, before the step model: the write set's spans (the GDN
    pages of live requests, from the same fill the step model runs) copied
    into ``buf``; returns the span pages (-1 unused)."""
    t = w0_tables.fill_tables(
        gdn_state_indices=indices,
        read_offsets=read_offsets,
        context_lens=context_lens,
        positions=positions,
        valid_tokens=valid_tokens,
        window=window,
        requests=requests,
    )
    pages = gdn_spans(t["gdn_page"], t["live"])
    buf.copy_(gather(pool, buf, pages, torch.zeros_like(pages)))
    return pages


def swap_body(swap, pool, buf, pages):
    """Shadow step, after the step model: the program's bytes into ``buf``,
    the saved bytes back into the pool."""
    new_pool, new_buf = swap(pool, buf, pages, torch.zeros_like(pages))
    pool.copy_(new_pool)
    buf.copy_(new_buf)
    return pages[:1]


@dataclasses.dataclass
class Pending:
    kind: str
    reason: str | None
    num_reqs: int
    phase: str
    ctx: list[int]


class W0:
    """The object in the runner's megakernel slot."""

    takes_model_kwargs = True
    decides_steps = True

    def __init__(self, runner: Any) -> None:
        mode, schedule = mode_and_schedule()
        spec = runner.speculative_config
        why = []
        if envs.VLLM_TPU_W0_STANDIN:
            why.append("VLLM_TPU_W0_STANDIN is set too")
        if spec is None or spec.method != "mtp" or spec.num_speculative_tokens != _K:
            why.append(f"speculative config {spec!r}: needs MTP with K={_K}")
        if int(runner.max_num_reqs) != _MAX_REQS:
            why.append(f"max_num_reqs {runner.max_num_reqs} != {_MAX_REQS}")
        if int(runner.max_num_tokens) != _MAX_TOKENS:
            why.append(f"max_num_tokens {runner.max_num_tokens} != {_MAX_TOKENS}")
        if runner._dp_lockstep_enabled():
            why.append("DP lockstep (the token bucket hook is the DP bucket)")
        if runner.parallel_config.pipeline_parallel_size != 1:
            why.append("pipeline parallel")
        if why:
            raise RuntimeError(
                f"{ENV}={envs.VLLM_TPU_W0!r} set but W0 cannot arm: {'; '.join(why)}"
            )
        self.mode = mode
        self.schedule = schedule
        self.k = _K
        self.active = False
        self.pending: Pending | None = None
        self.counts: dict[str, dict[str, int]] = {"warmup": {}, "serving": {}}
        self.eligible = {"warmup": 0, "serving": 0}
        self.served = 0
        self.parity = 0
        self.shadows = 0
        self.verdicts: list[tuple[int, bool, bool]] = []
        self.hash_state = "unchecked"
        self.tp: Any = None
        atexit.register(self.log_counts, "exit")

    # Arming -------------------------------------------------------------------

    def _binding(self, runner):
        from vllm_torchtpu.runner.w0_interface import Binding

        t = runner.model_config.hf_text_config
        sink_owner = self.sink_owner
        return Binding(
            rows=int(runner.max_num_tokens),
            requests=int(runner.max_num_reqs),
            window=self.k + 1,
            hidden=int(t.hidden_size),
            hc=int(t.hc_count),
            num_layers=int(t.num_hidden_layers),
            layer_types=tuple(t.layer_types[: int(t.num_hidden_layers)]),
            ratio=int(sink_owner.compress_ratio),
            token_topk=int(sink_owner.token_topk),
            tp=int(self.tp.world_size),
        )

    def bind_and_warmup(self, runner: Any) -> None:
        """Program, operands, op, step model, stock program and the shadow
        programs (capture_model, before the precompile)."""
        from vllm.distributed import get_tp_group

        from vllm_torchtpu.distributed.ep_mesh import (
            EP_AXIS_NAME,
            build_ep_mesh,
            get_ep_group,
        )
        from vllm_torchtpu.models.vllm.qwen4_exp.pool_layout import main_kv_dcp
        from vllm_torchtpu.runner import w0_interface, w0_operands

        tp = get_tp_group()
        ep = get_ep_group()
        if ep is None or sorted(int(r) for r in ep.ranks) != sorted(
            int(r) for r in tp.ranks
        ):
            raise RuntimeError(
                f"{ENV}: the EP group is not the TP group "
                "(the op runs over the EP mesh)"
            )
        mesh = build_ep_mesh()
        if mesh is None or mesh.shape[EP_AXIS_NAME] != int(tp.world_size):
            raise RuntimeError(
                f"{ENV}: EP mesh {None if mesh is None else dict(mesh.shape)}"
            )
        self.tp, self.mesh, self.axis = tp, mesh, EP_AXIS_NAME
        self._runner = runner
        backbone = runner.model.model
        layers = backbone.layers
        if layers[0].ple is not None or layers[FIRST_LAYER].ple is None:
            raise RuntimeError(
                f"{ENV}: needs the PLE on layer {FIRST_LAYER} and not on layer 0"
            )
        if any(layers[i].ple is not None for i in range(FIRST_LAYER + 1, len(layers))):
            raise RuntimeError(f"{ENV}: a PLE past layer {FIRST_LAYER}")
        if backbone.host_ple_index not in (None, FIRST_LAYER):
            raise RuntimeError(f"{ENV}: host PLE on layer {backbone.host_ple_index}")
        if (
            len(backbone.stage) != len(layers)
            or not backbone.first_stage
            or not backbone.last_stage
        ):
            raise RuntimeError(f"{ENV}: needs every layer in one stage")
        sinks = [
            m
            for m in runner.model.modules()
            if isinstance(getattr(m, "_selection_sink", None), torch.Tensor)
        ]
        if len(sinks) != 1:
            raise RuntimeError(
                f"{ENV}: {len(sinks)} modules hold a selection sink "
                "(needs VLLM_TPU_QSA_DRAFT_SHARED_SELECTION and one target layer)"
            )
        self.sink_owner = sinks[0]
        self.sink = self.sink_owner._selection_sink
        self.pool = max(runner.kv_caches, key=lambda t: t.numel())
        if self.pool.dtype != torch.float8_e4m3fn or tuple(self.pool.shape[1:]) != (
            512,
            1,
            4,
            256,
        ):
            raise RuntimeError(
                f"{ENV}: pool {tuple(self.pool.shape)} {self.pool.dtype} is not "
                "f8e4m3fn [pages, 512, 1, 4, 256]"
            )
        from vllm_torchtpu.models.vllm.qwen4_exp.pd_staging import gdn_geometry

        # Served's GDN page geometry at this TP (one 1 KiB token row a word row).
        geo = gdn_geometry(runner.vllm_config, int(tp.world_size), 1024)
        ssm_rows, conv_rows = int(geo.ssm_tokens), int(geo.conv_tokens)
        binding = self._binding(runner)
        program = w0_interface.load_program(
            binding, page_rows=512, ssm_rows=ssm_rows, conv_rows=conv_rows
        )
        pspec = program.spec
        if pspec.write_form != w0_interface.WRITE_FORM_PLAIN_REF:
            raise RuntimeError(
                f"{ENV}: write form {pspec.write_form!r}; this build binds plain_ref"
            )
        if pspec.gdn_m != 1:
            raise RuntimeError(f"{ENV}: GDN at m {pspec.gdn_m}; this build binds m 1")
        unknown = [c.name for c in pspec.span_classes if c.name != "gdn"]
        if unknown:
            raise RuntimeError(
                f"{ENV}: the program writes span classes {unknown} that the shadow "
                "steps cannot save and restore yet (the QSA binding adds them)"
            )
        if self.mode == "serve" and not (pspec.serve_ok and pspec.walked()):
            raise RuntimeError(
                f"{ENV}=serve refused: the bound program (package {pspec.package!r}, "
                f"REV {pspec.rev!r}, walked snap {pspec.walk_snap!r}, serve_ok "
                f"{pspec.serve_ok}) is not a walked package allowed to serve"
            )
        self.program = program
        device = runner.device
        self.ops = w0_operands.bind(program, runner.model, device)
        self.gdn_prefixes = [layers[i].linear_attn.prefix for i in binding.gdn_layers]
        qsa0 = layers[binding.qsa_layers[0]].self_attn
        self.main_cache_name = qsa0.main_cache_name
        self.entry_tokens = max(1, main_kv_dcp()) * 512
        self.binding = binding
        self.program_op, self.op_name = build_program_op(program, mesh, self.axis)
        # Plant operands by kind (w0_tables.PLANT_*): request 0, the first GDN
        # layer of the program, request 1 as the address plant's other page.
        # The stale-page plant is a pool copy before the step (no operand).
        self.plants = {
            kind: w0_standin._upload_i32(v, device)
            for kind, v in (
                (None, [w0_tables.PLANT_NONE, 0, 0, 0]),
                ("operand", [w0_tables.PLANT_OPERAND, 0, 0, 0]),
                ("table", [w0_tables.PLANT_TABLE, 0, 0, 0]),
                ("address", [w0_tables.PLANT_ADDRESS, 0, 0, 1]),
            )
        }
        self.plants["stale"] = self.plants[None]
        self.plant_off = self.plants[None]
        # Rows and sink buffers the program writes by plain ref: two for served
        # steps, alternated so a step's rows stay intact while the next step
        # runs, and a private set for shadow steps, whose rows are never served.
        (om,) = (o for o in pspec.operands if o.role == "out_mixed")
        (ost,) = (o for o in pspec.operands if o.role == "out_streams")
        (osk,) = (o for o in pspec.operands if o.role == "sink")
        if tuple(osk.shape) != tuple(self.sink.shape) or osk.dtype != self.sink.dtype:
            raise RuntimeError(
                f"{ENV}: program sink {osk.shape} {osk.dtype} against the "
                f"engine's {tuple(self.sink.shape)} {self.sink.dtype}"
            )
        sets = ("a", "b", "shadow") if self.mode == "serve" else ("shadow",)
        self.rows_bufs = {
            k: (
                torch.empty(om.shape, dtype=om.dtype, device=device),
                torch.empty(ost.shape, dtype=ost.dtype, device=device),
            )
            for k in sets
        }
        self.shadow_sink = torch.empty(osk.shape, dtype=osk.dtype, device=device)
        gdn_class = pspec.span_classes[0]
        self.gdn_class = gdn_class
        n_spans = len(binding.gdn_layers) * binding.requests
        # Allocation only (no device op): the gather fills every used span.
        self.save_buf = torch.empty(
            (n_spans, gdn_class.span_rows, 256), dtype=torch.int32, device=device
        )
        self._build_programs(runner)
        logger.info(
            "q38 W0 armed: mode %s, schedule %s; program %s (package %s, REV %s, "
            "export key %s, serve_ok %s, write form %s, GDN m %d); op %s over the "
            "EP mesh %s; operands by role %s; limits %s; HBM %s; save buffer "
            "%d spans of %d rows (%.2f GiB); pool %s; sink %s; GDN page rows: "
            "state %d, conv %d",
            self.mode,
            dataclasses.asdict(self.schedule),
            type(program).__name__,
            pspec.package,
            pspec.rev,
            pspec.export_key,
            pspec.serve_ok,
            pspec.write_form,
            pspec.gdn_m,
            self.op_name,
            tuple(int(d.id) for d in mesh.devices.flat),
            {r: len(pspec.names(r)) for r in w0_interface.ROLES},
            w0_operands.check_limits(self.ops),
            w0_operands.hbm_line(self.ops, runner.model),
            n_spans,
            gdn_class.span_rows,
            self.save_buf.numel() * 4 / 2**30,
            tuple(self.pool.shape),
            tuple(self.sink.shape),
            ssm_rows,
            conv_rows,
        )

    def _build_programs(self, runner: Any) -> None:
        cfg = copy.copy(runner.vllm_config)
        cc = copy.copy(runner.vllm_config.compilation_config)
        cc.compile_sizes = [int(runner.max_num_tokens)]
        object.__setattr__(cfg, "compilation_config", cc)
        self.cfg = cfg
        with self._contexts(runner, TAG):
            self.step_model = _step_model_cls()(
                vllm_config=cfg, prefix=TAG, backbone=runner.model.model, w0=self
            )
        with self._contexts(runner, STOCK_TAG):
            self.stock_model = _stock_model_cls()(
                vllm_config=cfg, prefix=STOCK_TAG, backbone=runner.model.model
            )
        from vllm_torchtpu.kernels import q38_w0_pool as kp

        span_rows = self.gdn_class.span_rows
        regions = self.gdn_class.regions
        mesh, axis = self.mesh, self.axis
        from jax.sharding import PartitionSpec
        from torch_tpu._internal.pallas import jax_op

        spec = PartitionSpec(axis)

        from vllm_torchtpu.kernels.closure_op_name import closure_op_name

        def op(name, local, n_in, n_out, fake, **static):
            o = jax_op(
                closure_op_name(
                    f"pallas::q38_w0_{name}", (mesh, axis, sorted(static.items()))
                ),
                kp.sharded(local, mesh, axis, n_in, n_out, f8_pool=True, **static),
                mesh=mesh,
                input_partition_specs=(spec,) * n_in,
                output_partition_specs=spec if n_out == 1 else (spec,) * n_out,
            )
            o.register_fake(fake)
            return o

        gather = op(
            "gather",
            kp.gather_spans_local,
            4,
            1,
            lambda pool, buf, pages, rows: torch.empty_like(buf),
            span_rows=span_rows,
        )
        swap = op(
            "swap",
            kp.swap_spans_local,
            4,
            2,
            lambda pool, buf, pages, rows: (
                torch.empty_like(pool),
                torch.empty_like(buf),
            ),
            span_rows=span_rows,
        )
        copy_op = op(
            "copy",
            kp.copy_spans_local,
            3,
            1,
            lambda pool, src, dst: torch.empty_like(pool),
            span_rows=span_rows,
        )
        n_spans = int(self.save_buf.shape[0])
        compare = op(
            "compare",
            kp.compare_spans_local,
            4,
            1,
            lambda pool, buf, pages, rows: buf.new_empty(
                (-(-n_spans // 8) * 8, kp.STAT_LANES), dtype=torch.float32
            ),
            span_rows=span_rows,
            regions=regions,
        )
        n_sample = READBACK_SAMPLE + 1
        checksum = op(
            "checksum",
            kp.checksum_spans_local,
            3,
            1,
            lambda pool, pages, rows: pages.new_empty(
                (-(-n_sample // 8) * 8, kp.STAT_LANES), dtype=torch.int32
            ),
            span_rows=512,
        )

        model = runner.model
        kw = dict(window=self.k + 1, requests=self.binding.requests)

        def save_program(
            pool, buf, indices, read_offsets, context_lens, positions, valid
        ):
            return save_body(
                gather,
                pool,
                buf,
                indices,
                read_offsets,
                context_lens,
                positions,
                valid,
                **kw,
            )

        def swap_program(pool, buf, pages):
            return swap_body(swap, pool, buf, pages)

        def stale_program(pool, pages):
            # Request 1's page of the first GDN layer over request 0's: both
            # spans are saved, so the swap after the step puts both back.
            pool.copy_(copy_op(pool, pages[1:2], pages[0:1]))
            return pages[:1]

        def compare_program(pool, buf, pages):
            return compare(pool, buf, pages, torch.zeros_like(pages))

        def top1_program(mixed_a, mixed_b):
            return (
                model.compute_logits(mixed_a).argmax(-1).to(torch.int32),
                model.compute_logits(mixed_b).argmax(-1).to(torch.int32),
            )

        entry_tokens = self.entry_tokens

        def sample_program(table, context_lens, valid_tokens):
            live = w0_tables.live_count(valid_tokens, kw["window"])
            return untouched_sample(
                table,
                context_lens,
                live,
                requests=kw["requests"],
                entry_tokens=entry_tokens,
                k=READBACK_SAMPLE,
            )

        def checksum_program(pool, pages):
            return checksum(pool, pages, torch.zeros_like(pages))

        def clone_rows_program(mixed, streams, sink):
            return mixed.clone(), streams.clone(), sink.clone()

        def clone_sink_program(sink):
            return sink.clone()

        self.clone_rows_program = _compile(clone_rows_program, "q38_w0_clone_rows")
        self.clone_sink_program = _compile(clone_sink_program, "q38_w0_clone_sink")
        self.save_program = _compile(save_program, "q38_w0_save")
        self.stale_program = _compile(stale_program, "q38_w0_stale")
        self.swap_program = _compile(swap_program, "q38_w0_swap")
        self.compare_program = _compile(compare_program, "q38_w0_compare")
        self.top1_program = _compile(top1_program, "q38_w0_top1")
        self.sample_program = _compile(sample_program, "q38_w0_sample")
        self.checksum_program = _compile(checksum_program, "q38_w0_checksum")

    def _contexts(self, runner: Any, tag: str):
        """The contexts the runner builds its main model under (model tag,
        wrapper context, current config), with W0's config."""
        from vllm.compilation.backends import set_model_tag
        from vllm.config import set_current_vllm_config

        from vllm_torchtpu.models.vllm.vllm_model_wrapper_context import (
            set_vllm_model_wrapper_context,
        )

        stack = contextlib.ExitStack()
        stack.enter_context(set_model_tag(tag))
        stack.enter_context(
            set_vllm_model_wrapper_context(
                mesh=runner.mesh,
                vllm_config=self.cfg,
                kv_cache_bundle=runner._kv_cache_bundle,
            )
        )
        stack.enter_context(set_current_vllm_config(self.cfg))
        return stack

    # The table fill, traced into the step model -------------------------------

    def fill(self, positions, context_lens, valid_tokens) -> dict[str, torch.Tensor]:
        from vllm.forward_context import get_forward_context

        md = get_forward_context().attn_metadata
        indices = [md[p].mamba_state_indices for p in self.gdn_prefixes]
        return w0_tables.fill_tables(
            gdn_state_indices=indices,
            read_offsets=md[self.gdn_prefixes[0]].mamba_slot_read_offsets,
            context_lens=context_lens,
            positions=positions,
            valid_tokens=valid_tokens,
            window=self.k + 1,
            requests=self.binding.requests,
        )

    # The per-step guard ---------------------------------------------------------

    def decide(self, runner: Any, scheduler_output: Any, num_chunks: int) -> None:
        """Classifies the step on host values and applies M-host's 256-row
        bucket to an eligible step."""
        runner._w0_e_step = False
        self.pending = None
        if not self.active:
            return
        num_reqs = int(runner.input_batch.num_reqs)
        req_ids = runner.input_batch.req_ids[:num_reqs]
        sched = scheduler_output.num_scheduled_tokens
        spec = scheduler_output.scheduled_spec_decode_tokens
        ctx = [int(c) for c in runner.input_batch.num_computed_tokens_cpu[:num_reqs]]
        kind, reason = classify(
            [int(sched[r]) for r in req_ids],
            [len(spec.get(r, ())) for r in req_ids],
            self.k,
            num_chunks=num_chunks,
            embeds=bool(runner.supports_mm_inputs),
            context_lens=ctx,
            hooks=debug_hooks_on(),
            max_tokens=int(runner.max_num_tokens),
        )
        if kind == "E":
            runner._dp_target_bucket = int(runner.max_num_tokens)
            runner._w0_e_step = True
        phase = "serving" if runner.__dict__.get("warmup_done", False) else "warmup"
        self.pending = Pending(kind, reason, num_reqs, phase, ctx)

    def _count(self, phase: str, key: str) -> None:
        c = self.counts[phase]
        c[key] = c.get(key, 0) + 1
        if phase == "serving" and sum(c.values()) % LOG_EVERY == 0:
            self.log_counts("steps")

    # Forward ---------------------------------------------------------------------

    def try_forward(
        self,
        runner,
        input_ids,
        positions,
        inputs_embeds,
        intermediate_tensors,
        model_kwargs=None,
    ):
        d, self.pending = self.pending, None
        if d is None:
            return False, None
        if d.kind != "E":
            self._count(d.phase, f"stock:{d.reason}")
            return False, None
        if (
            inputs_embeds is not None
            or intermediate_tensors is not None
            or model_kwargs is None
        ):
            self._count(d.phase, "stock:other")
            return False, None
        rows = int(input_ids.shape[0])
        if rows != int(runner.max_num_tokens):
            self._count(d.phase, "stock:bucket")
            return False, None
        k = self.eligible[d.phase]
        self.eligible[d.phase] += 1
        shadow = self.schedule.shadow(k) if d.phase == "serving" else k % 2 == 0
        if self.mode == "shadow" and not shadow:
            self._count(d.phase, "stock:not_shadow")
            return False, None
        if self.hash_state == "differ":
            self._count(d.phase, "stock:hash_differ")
            return False, None
        if shadow:
            out = self._shadow_step(runner, input_ids, positions, model_kwargs, d)
            if out is None:
                self._count(d.phase, "stock:dup_pages")
                return False, None
            self._count(d.phase, "shadow")
            return True, out
        readback = d.phase == "warmup" or self.schedule.readback_due(self.served + 1)
        before = pages = None
        if readback:
            pages, before = self._readback_before(model_kwargs)
        out_mixed, out_streams = self.rows_bufs["ab"[self.parity]]
        self.parity ^= 1
        self._step(
            input_ids,
            positions,
            model_kwargs,
            self.plant_off,
            out_mixed,
            out_streams,
            self.sink,
        )
        self.served += d.phase == "serving"
        if readback:
            self._readback_after(pages, before, d)
        self._count(d.phase, "served")
        return True, (out_mixed, out_streams)

    def _step(self, input_ids, positions, kw, plant, out_mixed, out_streams, sink):
        with self._contexts(self._runner, TAG):
            return self.step_model(
                input_ids=input_ids,
                positions=positions,
                plant=plant,
                out_mixed=out_mixed,
                out_streams=out_streams,
                sink=sink,
                **kw,
            )

    def _shadow_step(self, runner, input_ids, positions, kw, d: Pending):
        """Save, the step model (rows and sink into the private buffers),
        swap, the stock program serving the step, compare. The program's
        rows are written by plain ref, which neither torch nor PJRT orders a
        host read after, so the host reads only outputs of programs enqueued
        after the step model (the device runs programs in order)."""
        from vllm.forward_context import get_forward_context

        from vllm_torchtpu.utils import synchronize_tensors

        self.shadows += d.phase == "serving"
        planted = self.schedule.planted(self.shadows) if d.phase == "serving" else None
        md = get_forward_context().attn_metadata
        indices = [md[p].mamba_state_indices for p in self.gdn_prefixes]
        read = md[self.gdn_prefixes[0]].mamba_slot_read_offsets
        pages = self.save_program(
            self.pool,
            self.save_buf,
            indices,
            read,
            kw["context_lens"],
            positions,
            kw["valid_tokens"],
        )
        pages_h = pages.cpu().numpy()
        used = pages_h[pages_h >= 0]
        if len(np.unique(used)) != len(used):
            logger.warning(
                "q38 W0 shadow (%s): %d spans hold duplicate pages; stock serves "
                "the step without the program",
                d.phase,
                len(used),
            )
            return None
        if planted == "stale":
            self.stale_program(self.pool, pages)
        om, ost = self.rows_bufs["shadow"]
        outs = self._step(
            input_ids,
            positions,
            kw,
            self.plants[planted],
            om,
            ost,
            self.shadow_sink,
        )
        x = outs[2]
        mixed_w, streams_w, sink_w = self.clone_rows_program(om, ost, self.shadow_sink)
        self.swap_program(self.pool, self.save_buf, pages)
        with (
            self._contexts(runner, STOCK_TAG),
            _ple_held_off(runner.model.model.layers[FIRST_LAYER]),
        ):
            mixed_s, streams_s = self.stock_model(
                x=x, input_ids=input_ids, positions=positions, **kw
            )
        stats = self.compare_program(self.pool, self.save_buf, pages)
        t_w, t_s = self.top1_program(mixed_w, mixed_s)
        sink_s = self.clone_sink_program(self.sink)
        synchronize_tensors(
            [mixed_w, streams_w, sink_w, mixed_s, streams_s, stats, t_w, t_s, sink_s]
        )
        live_rows = d.num_reqs * (self.k + 1)
        verdict = w0_check.shadow_verdict(
            mixed=(_host(mixed_w, live_rows), _host(mixed_s, live_rows)),
            streams=(_host(streams_w, live_rows), _host(streams_s, live_rows)),
            top1=(t_w.cpu().numpy(), t_s.cpu().numpy()),
            sink=(_host(sink_w, live_rows), _host(sink_s, live_rows)),
            written=[
                ("gdn", stats.cpu().numpy(), int(used.size), w0_check.GDN_REGION_BOUNDS)
            ],
            live_rows=live_rows,
            ctx=[c for c in d.ctx for _ in range(self.k + 1)],
        )
        self._log_shadow(d, verdict, planted)
        return mixed_s, streams_s

    def _log_shadow(self, d: Pending, verdict, planted: str | None) -> None:
        if d.phase == "serving":
            self.verdicts.append((self.shadows, verdict.passed, planted))
        if self.tp is not None and int(self.tp.rank_in_group) != 0:
            return
        if planted:
            caught = "CAUGHT" if not verdict.passed else "MISSED"
            state = f"PLANT {caught} ({planted})"
        else:
            state = "PASS" if verdict.passed else "FAIL"
        logger.info(
            "q38 W0 SHADOW %s (%s, shadow %d, %d requests): %s; metrics %s",
            state,
            d.phase,
            self.shadows,
            d.num_reqs,
            "; ".join(verdict.reasons) or "all within bounds",
            verdict.metrics,
        )

    def _readback_before(self, kw):
        from vllm.forward_context import get_forward_context

        md = get_forward_context().attn_metadata
        table = md[self.main_cache_name].block_tables
        pages = self.sample_program(table, kw["context_lens"], kw["valid_tokens"])
        return pages, self.checksum_program(self.pool, pages)

    def _readback_after(self, pages, before, d: Pending) -> None:
        after = self.checksum_program(self.pool, pages)
        ok, m = w0_check.readback_verdict(
            before.cpu().numpy(), after.cpu().numpy(), pages.cpu().numpy().tolist()
        )
        if self.tp is None or int(self.tp.rank_in_group) == 0:
            logger.info(
                "q38 W0 READBACK %s (%s, served step %d): %s",
                "PASS" if ok else "FAIL",
                d.phase,
                self.served,
                m,
            )

    # Warm-up --------------------------------------------------------------------

    def warmup(self, runner: Any) -> None:
        """After the spec-decode warm-up: W0 on, E batches at every count from
        33 to 64 requests (a step model call and a shadow step at 256 rows,
        and the read-back), then the executable hash."""
        from vllm_torchtpu.runner import tpu_runner as tr

        kw = tr._warmup_sampling_kwargs(runner._shard_head_owner is not None)[-1]
        self.active = True
        with (
            tr._suspend_kv_transfer_group(),
            runner._precompile_timed("W0"),
            tr._spec_warmup_steps(runner),
        ):
            reqs = int(runner.max_num_reqs)
            small = int(runner.num_tokens_paddings[0])
            for r in range(reqs // 2 + 1, reqs + 1):
                runner._warmup_spec_batch(r, small, short=True, **kw)
        logger.info(
            "q38 W0 warm-up steps %s", dict(sorted(self.counts["warmup"].items()))
        )
        self.log_hash()

    def log_hash(self) -> None:
        import vllm.envs as venvs

        root = f"{venvs.VLLM_CACHE_ROOT}/torch_compile_cache"
        rank = int(self.tp.rank_in_group)
        state, value, hashes, files = w0_check.executable_hash(
            root,
            rank,
            TAG,
            functools.partial(
                w0_check.gather_strings,
                group=self.tp.cpu_group,
                world=int(self.tp.world_size),
            ),
        )
        self.hash_state = state
        spec = self.program.spec
        if rank == 0:
            logger.info(
                "q38 W0 EXECUTABLE HASH %s: %s; snap REV %s, walked snap %s (%s), "
                "package %s, export key %s (per rank %s; %d artifact files on "
                "rank 0)",
                state.upper(),
                value,
                spec.rev,
                spec.walk_snap,
                "walked" if spec.walked() else "NOT WALKED",
                spec.package,
                spec.export_key,
                hashes,
                files,
            )
        if state == "differ":
            logger.error(
                "q38 W0: the ranks hold different step-model executables; W0 declined"
            )
        if state == "unverified" and self.mode == "serve":
            self.hash_state = "differ"
            logger.error("q38 W0=serve: no compiled artifact to hash; W0 declined")

    # Counters -----------------------------------------------------------------------

    def log_counts(self, when: str) -> None:
        if self.tp is None or int(self.tp.rank_in_group) != 0:
            return
        bad = [v for v in self.verdicts if not v[1] and not v[2]]
        missed = [v for v in self.verdicts if v[1] and v[2]]
        logger.info(
            "q38 W0 %s: mode %s; serving steps %s; served %d; shadow steps %d "
            "(fail %d, plant missed %d); hash %s",
            when,
            self.mode,
            dict(sorted(self.counts["serving"].items())),
            self.served,
            self.shadows,
            len(bad),
            len(missed),
            self.hash_state,
        )


def _host(t: torch.Tensor, rows: int) -> np.ndarray:
    return (
        t[:rows].float().cpu().numpy()
        if t.dtype.is_floating_point
        else t[:rows].cpu().numpy()
    )


def maybe_create(runner: Any) -> W0 | None:
    """W0 when the switch is set, else None; a set switch that cannot arm
    raises."""
    mode, _ = mode_and_schedule()
    if mode == "off":
        return None
    return W0(runner)
