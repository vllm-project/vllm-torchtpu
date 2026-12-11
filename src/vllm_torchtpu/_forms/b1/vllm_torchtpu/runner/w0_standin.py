# SPDX-License-Identifier: Apache-2.0
"""q38 ix M-host (VLLM_TPU_W0_STANDIN=<ms>, default off): a stand-in for the
target forward of uniform verify steps, with a dialed device time.

A what-if for the whole-step design: the engine runs as served, except that
the target forward of every uniform verify step (one chunk, synthetic
verification, K+1 rows for every request) is replaced by one program that

- starts with a scalar all-reduce over the TP group, so no rank starts it
  before the last of the 8 ranks has enqueued it;
- holds every rank busy for the dialed time: a loop of bf16 matmuls whose trip
  count is an operand, calibrated at warm-up against the measured time;
- takes the KV pool as a plain operand of the op (never aliased, donated or
  copied) and reads a few words of it;
- returns the forward's two outputs, the mixed rows and the streams, rolled by
  a step counter out of a bank of rows captured from stock forwards at warm-up;
- writes layer 47's selection sink, which MTP draft step 0 reads, for every
  live row in served's format: 512 distinct groups inside the row's context
  (every group when there are fewer), with the page locality of a recorded
  selection, and -1 after the list and in pad rows. Nothing else is written.

The guard (host values only, decided per step in ``execute_model``):

- E: 33 to 64 requests (more than half the 256-token budget). The step runs
  in the 256-token, 64-request bucket whatever its live count, which is the
  padding a step of 57 to 63 requests already gets: the token bucket through
  the layout planner's raised bucket (``runner._dp_target_bucket``,
  layers/core/sequence_layout.py ``_all_padded_num_tokens``), the spec-decode
  logits length (runner/speculative_decoding_manager.py) and the MTP loop
  bucket (spec_decode/eagle3.py ``_loop_bucket``) through
  ``runner._w0_e_step``. The request pad is 64 for every count from 33 up
  (tpu_runner ``_get_padded_num_reqs_with_upper_limit``).
- Lo: 32 requests or fewer, in the step's own bucket.
- stock: every other step, counted by reason (mixed, one_row, embeds, other).

Dials: E takes the switch's value; a Lo bucket takes the stock forward's time
at that bucket, 14.86 ms less 30 us for every row under 256 (a fit, not a
measurement). One line every 4096 serving steps on TP rank 0 gives the steps
by kind and the dialed and measured time of every bucket.

The legs it serves are what-ifs: their text is garbage and they are never
scored.
"""

from __future__ import annotations

import atexit
import dataclasses
import functools
import os
import time
import types
from collections.abc import Sequence
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import torch
from jax import lax

from vllm_torchtpu import envs
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

ENV = "VLLM_TPU_W0_STANDIN"
# The cell the design is for: K = 3, 64 requests, a 256-token budget.
_K = 3
_MAX_REQS = 64
_MAX_TOKENS = 256
# Lo dial: ws-host's fit of the stock forward on the reference flags.
LO_REF_MS = 14.86
LO_ROW_MS = 0.030
# Serving steps between counter lines.
LOG_EVERY = 4096
# Bank of captured rows, and the stride the step counter rolls it by.
BANK_ROWS = 1024
BANK_STRIDE = 97
# Busy loop: x [LOOP_ROWS, W] @ weight [W, W] per trip, W = the hidden size.
LOOP_ROWS = 256
# Calibration: runs timed per point, points of the fit, tolerance, rounds.
CAL_RUNS = 10
CAL_FRACTIONS = (0.25, 0.5, 0.75, 1.0, 1.25)
CAL_TOL_MS = 0.1
CAL_ROUNDS = 8
# Where nothing can be timed (the fake PJRT compile check): 400 trips add
# under _UNTIMED_MS, and the trip time assumed instead.
_UNTIMED_MS = 0.2
_NOMINAL_TRIP_MS = 0.003
_TEMPLATE = os.path.join(os.path.dirname(__file__), "w0_standin_selection.npz")


def dial_ms() -> float:
    """The switch's value: the E forward time in ms, 0 when unset."""
    return float(envs.VLLM_TPU_W0_STANDIN)


def lo_dial_ms(bucket: int, max_tokens: int = _MAX_TOKENS) -> float:
    """The Lo dial of a token bucket: the stock forward's fitted time there."""
    return LO_REF_MS - LO_ROW_MS * (max_tokens - int(bucket))


def dial_table(
    e_ms: float, buckets: Sequence[int], max_tokens: int = _MAX_TOKENS
) -> dict[int, float]:
    """The dial of every bucket the stand-in serves: E at the full bucket,
    Lo at every bucket of half the budget or less."""
    table = {int(max_tokens): float(e_ms)}
    for b in buckets:
        if int(b) <= max_tokens // 2:
            table[int(b)] = round(lo_dial_ms(int(b), max_tokens), 6)
    return dict(sorted(table.items()))


def classify(
    rows: Sequence[int],
    spec_lens: Sequence[int],
    k: int,
    *,
    num_chunks: int,
    synthetic: bool,
    embeds: bool,
    max_tokens: int = _MAX_TOKENS,
) -> tuple[str, str | None]:
    """("E" | "Lo", None) for a step the stand-in serves, else ("stock",
    reason). ``rows`` and ``spec_lens`` hold each request's scheduled tokens
    and scheduled draft tokens."""
    if embeds:
        return "stock", "embeds"
    if num_chunks != 1 or not synthetic or not rows:
        return "stock", "other"
    width = k + 1
    if any(n > width for n in rows):
        return "stock", "mixed"
    if any(n != width for n in rows):
        return "stock", "one_row" if any(n == 1 for n in rows) else "other"
    if any(n != k for n in spec_lens):
        return "stock", "other"
    if len(rows) * width > max_tokens // 2:
        return "E", None
    return "Lo", None


def e_bin(num_reqs: int) -> str:
    """The counter bin of 8 request counts an E step falls in."""
    lo = (num_reqs - 1) // 8 * 8 + 1
    return f"{lo}-{lo + 7}"


# Selection sink -------------------------------------------------------------


def selection_sink(
    model: torch.nn.Module, rows: int, env: str = ENV
) -> tuple[torch.nn.Module, torch.Tensor, bool]:
    """The target QSA layer whose selection the program's sink output holds
    and the buffer a step writes those rows into: ``(owner, sink, private)``.

    With VLLM_TPU_QSA_DRAFT_SHARED_SELECTION the MTP draft's bound source
    (``bind_shared_selection``, the one module holding ``_selection_sink``).
    Without it the draft runs its own selection and nothing reads the
    program's sink: the target's last QSA layer and a private buffer of the
    shape the shared selection binds (``rows`` + 1 rows of
    ``max_selected_tokens``), written by the step only."""
    sinks = [
        m
        for m in model.modules()
        if isinstance(getattr(m, "_selection_sink", None), torch.Tensor)
    ]
    if len(sinks) > 1:
        raise RuntimeError(
            f"{env}: {len(sinks)} modules hold a selection sink (one target layer at most)"
        )
    if sinks:
        return sinks[0], sinks[0]._selection_sink, False
    backbone = getattr(model, "model", None)
    layers = [
        layer
        for layer in getattr(backbone, "layers", ())
        if getattr(layer, "layer_type", None) == "full_attention"
    ]
    if not layers:
        raise RuntimeError(f"{env}: no target QSA layer holds the program's sink selection")
    owner = layers[-1].self_attn
    sink = torch.full(
        (rows + 1, int(owner.max_selected_tokens)),
        -1,
        dtype=torch.int32,
        device=owner.rope_cache.device,
    )
    return owner, sink, True



def sink_blocks_np(lengths: np.ndarray, rel: np.ndarray, ratio: int) -> np.ndarray:
    """Reference of ``sink_blocks``: groups [rows, rel width] per row of
    causal length ``lengths`` (0 for a pad row)."""
    block_topk = rel.shape[1]
    cnt = (lengths // ratio).astype(np.int64)
    j = np.arange(block_topk, dtype=np.int64)[None, :]
    a = np.floor(rel.astype(np.float32) * cnt[:, None].astype(np.float32)).astype(
        np.int64
    )
    c = np.maximum.accumulate(a - j, axis=1)
    c = np.minimum(c, (cnt - block_topk)[:, None])
    spread = j + c
    every = np.where(j < cnt[:, None], j, -1)
    return np.where(cnt[:, None] <= block_topk, every, spread).astype(np.int32)


def sink_blocks(lengths: jax.Array, rel: jax.Array, ratio: int) -> jax.Array:
    """The groups a row's selection holds: every completed group when there
    are at most ``rel.shape[1]`` of them (-1 after), else that many distinct
    groups, ascending, placed at ``rel`` (relative positions in [0, 1) taken
    from a recorded selection) scaled to the row's completed groups."""
    block_topk = rel.shape[1]
    cnt = lengths // ratio
    j = jnp.arange(block_topk, dtype=jnp.int32)[None, :]
    a = jnp.floor(rel * cnt[:, None].astype(jnp.float32)).astype(jnp.int32)
    # b_j = j + min(cummax(a - j), cnt - k): strictly increasing, in [0, cnt).
    c = lax.cummax(a - j, axis=1)
    c = jnp.minimum(c, (cnt - block_topk)[:, None])
    spread = j + c
    every = jnp.where(j < cnt[:, None], j, -1)
    return jnp.where(cnt[:, None] <= block_topk, every, spread).astype(jnp.int32)


def sink_rows(
    positions: jax.Array,
    num_live: jax.Array,
    rel_table: jax.Array,
    counter: jax.Array,
    *,
    ratio: int,
    token_topk: int,
) -> jax.Array:
    """The selection sink's rows [T, token_topk + ratio - 1] in
    ``qsa_rpa.selected_tokens`` layout; rows at or past ``num_live`` are -1."""
    from vllm_torchtpu.kernels.qwen4_exp.qsa_rpa import selected_tokens

    rows = positions.shape[0]
    i = jnp.arange(rows, dtype=jnp.int32)
    lengths = jnp.where(i < num_live, positions.astype(jnp.int32) + 1, 0)
    rel = jnp.take(rel_table, (i + counter) % rel_table.shape[0], axis=0)
    blocks = sink_blocks(lengths, rel, ratio)
    return selected_tokens(blocks, lengths, token_topk, ratio).astype(jnp.int32)


def load_template() -> np.ndarray:
    """Relative positions [rows, 512] f32 of the recorded selections."""
    with np.load(_TEMPLATE) as z:
        return z["rel_u16"].astype(np.float32) / 65536.0


# The program ----------------------------------------------------------------


def local_body(
    pool,
    nreq,
    counter,
    positions,
    bank_m,
    bank_s,
    rel_table,
    trips,
    weight,
    *,
    axis: str,
    tokens_per_req: int,
    ratio: int,
    token_topk: int,
):
    """One TP member's stand-in step (inside shard_map); every operand is the
    member's own tensor."""
    # A few words of the pool, read in place (a slice of the operand, no copy).
    words = lax.slice(pool, (0,) * pool.ndim, (1,) * (pool.ndim - 1) + (16,))
    words = jnp.nan_to_num(words.reshape(16).astype(jnp.float32), nan=0.0)
    # Every member's enqueue: nothing below starts before the last one's.
    s = lax.psum(jnp.sum(words), axis)
    x0 = jnp.broadcast_to(
        (jnp.tanh(s) * 1e-3 + 1e-2).astype(jnp.bfloat16),
        (LOOP_ROWS, weight.shape[0]),
    )

    def trip(_, x):
        y = jnp.dot(x, weight, preferred_element_type=jnp.float32)
        return jnp.tanh(y).astype(jnp.bfloat16)

    x = lax.fori_loop(jnp.int32(0), trips[0], trip, x0)
    acc = x[0, 0].astype(jnp.float32)

    rows = positions.shape[0]
    c = counter[0]
    i = jnp.arange(rows, dtype=jnp.int32)
    idx = (i + (c % bank_m.shape[0]) * BANK_STRIDE) % bank_m.shape[0]
    mixed = jnp.take(bank_m, idx, axis=0)
    streams = jnp.take(bank_s, idx, axis=0)
    sel = sink_rows(
        positions,
        nreq[0] * tokens_per_req,
        rel_table,
        c,
        ratio=ratio,
        token_topk=token_topk,
    )
    acc, mixed, streams, sel = lax.optimization_barrier((acc, mixed, streams, sel))
    # The counter takes the loop's result, so the loop is never dead code.
    step = jnp.where(jnp.isnan(acc), 2, 1).astype(counter.dtype)
    return mixed, streams, sel, counter + step


def build_op(mesh, axis: str, *, tokens_per_req: int, ratio: int, token_topk: int):
    """The stand-in step as a torch op over the TP (EP) mesh: every operand
    and output is sharded on dim 0, so each member reads and writes its own."""
    from jax.sharding import PartitionSpec
    from torch_tpu._internal.pallas import jax_op

    from vllm_torchtpu.kernels.closure_op_name import closure_op_name

    spec = PartitionSpec(axis)
    body = functools.partial(
        local_body,
        axis=axis,
        tokens_per_req=tokens_per_req,
        ratio=ratio,
        token_topk=token_topk,
    )

    def fn(
        pool: jax.Array,
        nreq: jax.Array,
        counter: jax.Array,
        positions: jax.Array,
        bank_m: jax.Array,
        bank_s: jax.Array,
        rel_table: jax.Array,
        trips: jax.Array,
        weight: jax.Array,
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
        return jax.shard_map(
            body,
            mesh=mesh,
            in_specs=(spec,) * 9,
            out_specs=(spec,) * 4,
            check_vma=False,
        )(pool, nreq, counter, positions, bank_m, bank_s, rel_table, trips, weight)

    name = closure_op_name(
        "pallas::q38_w0_standin", (mesh, axis, tokens_per_req, ratio, token_topk)
    )
    # pyrefly: ignore[no-matching-overload]
    op = jax_op(
        name,
        fn,
        mesh=mesh,
        input_partition_specs=(spec,) * 9,
        output_partition_specs=(spec,) * 4,
    )
    width = token_topk + ratio - 1

    def _fake(pool, nreq, counter, positions, bank_m, bank_s, rel_table, trips, weight):
        rows = positions.shape[0]
        return (
            bank_m.new_empty((rows, bank_m.shape[1])),
            bank_s.new_empty((rows, bank_s.shape[1])),
            positions.new_empty((rows, width), dtype=torch.int32),
            torch.empty_like(counter),
        )

    op.register_fake(_fake)
    return op, name


def _no_guards() -> dict:
    """torch.compile options dropping every guard: each bucket has its own
    function (its own code object, so its own dynamo cache), called only at
    that bucket's shapes."""
    fn = getattr(torch.compiler, "skip_all_guards_unsafe", None)
    return {"guard_filter_fn": fn or (lambda guards: [False for _ in guards])}


def make_impl(op, rows: int):
    """The torch side of one bucket's stand-in step: the op, and the sink's
    rows written in place. The pool goes to the op as a plain operand; a torch
    view of it would be re-laid out whole before the op. Each bucket gets its
    own code object: dynamo caches compiled graphs per code object, and with
    the guards dropped one shared cache would serve the first bucket's graph
    at every bucket."""
    from vllm_torchtpu.layers.adapter.custom_ops.rows_update_op import update_rows_

    def impl(pool, positions, nreq, counter, bank_m, bank_s, rel, trips, weight, sink):
        mixed, streams, sel, counter_out = op(
            pool,
            nreq,
            counter,
            positions.to(torch.int32),
            bank_m,
            bank_s,
            rel,
            trips,
            weight,
        )
        update_rows_(sink, sel)
        return mixed, streams, counter_out

    code = impl.__code__.replace(co_name=f"w0_standin_{rows}")
    return types.FunctionType(
        code, impl.__globals__, code.co_name, impl.__defaults__, impl.__closure__
    )


@dataclasses.dataclass
class Decision:
    kind: str
    reason: str | None
    num_reqs: int
    phase: str


@dataclasses.dataclass
class Dial:
    dial_ms: float
    trips: int
    measured_ms: float | None
    fit: str


class StandIn:
    """The object in the runner's megakernel slot."""

    takes_model_kwargs = False
    decides_steps = True

    def __init__(self, runner: Any) -> None:
        spec = runner.speculative_config
        why = []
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
        if dial_ms() <= 0:
            why.append(f"{ENV}={dial_ms()} is not a positive time")
        if why:
            raise RuntimeError(
                f"{ENV} set but the stand-in cannot arm: {'; '.join(why)}"
            )
        self.k = _K
        self.e_ms = dial_ms()
        self.mode = "off"
        self.pending: Decision | None = None
        self.counts: dict[str, dict[str, int]] = {"warmup": {}, "serving": {}}
        self.steps = {"warmup": 0, "serving": 0}
        self.engaged_logged: set[tuple] = set()
        self.dials: dict[int, Dial] = {}
        self.programs: dict[int, Any] = {}
        self.trips_t: dict[int, torch.Tensor] = {}
        self.nreq_t: dict[int, torch.Tensor] = {}
        self.captured: list[tuple[torch.Tensor, torch.Tensor]] | None = None
        self.observe_next = False
        self.bank_m: torch.Tensor | None = None
        self.bank_s: torch.Tensor | None = None
        self.tp: Any = None
        # Stand-in runs so far: the counter's value on a device that executes.
        self.runs = 0
        atexit.register(self.log_counts, "exit")

    # Arming -----------------------------------------------------------------

    def bind_and_warmup(self, runner: Any) -> None:
        """Mesh, op, sink, pool and the constant operands (capture_model)."""
        from vllm.distributed import get_tp_group

        from vllm_torchtpu.distributed.ep_mesh import (
            EP_AXIS_NAME,
            build_ep_mesh,
            get_ep_group,
        )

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
        self.tp = tp
        owner, self.sink, self.private_sink = selection_sink(
            runner.model, int(runner.max_num_tokens)
        )
        self.ratio = int(owner.compress_ratio)
        self.token_topk = int(owner.token_topk)
        if self.sink.shape[1] != self.token_topk + self.ratio - 1:
            raise RuntimeError(
                f"{ENV}: sink {tuple(self.sink.shape)} does not match "
                "the selection width"
            )
        self.pool = max(runner.kv_caches, key=lambda t: t.numel())
        self.op, self.op_name = build_op(
            mesh,
            EP_AXIS_NAME,
            tokens_per_req=self.k + 1,
            ratio=self.ratio,
            token_topk=self.token_topk,
        )
        device = runner.device
        hidden = int(runner.model_config.hf_text_config.hidden_size)
        rng = np.random.default_rng(20261205)
        w = rng.standard_normal((hidden, hidden), dtype=np.float32) / np.sqrt(hidden)
        self.weight = torch.from_numpy(w).to(torch.bfloat16).to(device)
        tmpl = load_template()
        if tmpl.shape[1] != self.token_topk // self.ratio:
            raise RuntimeError(
                f"{ENV}: template width {tmpl.shape[1]} != "
                f"{self.token_topk // self.ratio} groups"
            )
        self.rel = torch.from_numpy(tmpl).to(device)
        # Uploads, not device ops: an eager op here would join a deferred
        # program of the stock warm-up and change it.
        self.counter = _upload_i32([0], device)
        buckets = [int(b) for b in runner.num_tokens_paddings]
        self.table = dial_table(self.e_ms, buckets, int(runner.max_num_tokens))
        logger.info(
            "q38 W0_STANDIN armed: %s=%.3f ms; E = more than %d rows "
            "(33 to 64 requests) in the %d-token bucket, Lo = %d rows or fewer "
            "in their own bucket; dials (ms) %s; op %s over the EP mesh %s; "
            "pool %s %s; sink %s; selection template %d rows from %s",
            ENV,
            self.e_ms,
            runner.max_num_tokens // 2,
            runner.max_num_tokens,
            runner.max_num_tokens // 2,
            {b: round(v, 3) for b, v in self.table.items()},
            self.op_name,
            tuple(int(d.id) for d in mesh.devices.flat),
            tuple(self.pool.shape),
            self.pool.dtype,
            tuple(self.sink.shape),
            tmpl.shape[0],
            os.path.basename(_TEMPLATE),
        )

    def _nreq(self, n: int, device) -> torch.Tensor:
        t = self.nreq_t.get(n)
        if t is None:
            t = _upload_i32([n], device)
            self.nreq_t[n] = t
        return t

    # The per-step guard -----------------------------------------------------

    def decide(self, runner: Any, scheduler_output: Any, num_chunks: int) -> None:
        """Classifies the step on host values and applies the E bucket."""
        runner._w0_e_step = False
        self.pending = None
        if self.mode == "off":
            return
        num_reqs = int(runner.input_batch.num_reqs)
        req_ids = runner.input_batch.req_ids[:num_reqs]
        sched = scheduler_output.num_scheduled_tokens
        spec = scheduler_output.scheduled_spec_decode_tokens
        sampler = runner.rejection_sampler
        kind, reason = classify(
            [int(sched[r]) for r in req_ids],
            [len(spec.get(r, ())) for r in req_ids],
            self.k,
            num_chunks=num_chunks,
            synthetic=sampler is not None and bool(sampler.synthetic_mode),
            embeds=bool(runner.supports_mm_inputs),
            max_tokens=int(runner.max_num_tokens),
        )
        if kind == "E":
            runner._dp_target_bucket = int(runner.max_num_tokens)
            runner._w0_e_step = True
        # warmup_done is set by the worker after capture_model.
        phase = "serving" if runner.__dict__.get("warmup_done", False) else "warmup"
        self.pending = Decision(kind, reason, num_reqs, phase)

    def _count(self, phase: str, key: str) -> None:
        c = self.counts[phase]
        c[key] = c.get(key, 0) + 1
        self.steps[phase] += 1
        if phase == "serving" and self.steps[phase] % LOG_EVERY == 0:
            self.log_counts("steps")

    def try_forward(
        self, runner, input_ids, positions, inputs_embeds, intermediate_tensors
    ):
        d, self.pending = self.pending, None
        if d is None:
            return False, None
        if d.kind == "stock":
            self._count(d.phase, f"stock:{d.reason}")
            return False, None
        if inputs_embeds is not None or input_ids is None:
            self._count(d.phase, "stock:embeds")
            return False, None
        if intermediate_tensors is not None:
            self._count(d.phase, "stock:other")
            return False, None
        rows = int(input_ids.shape[0])
        if self.mode == "capture":
            self.observe_next = d.kind == "E" and rows == d.num_reqs * (self.k + 1)
            return False, None
        impl = self.programs.get(rows)
        want = int(runner.max_num_tokens) if d.kind == "E" else None
        if impl is None or (want is not None and rows != want):
            self._count(d.phase, "stock:other")
            key = ("missing", rows, d.kind)
            if key not in self.engaged_logged:
                self.engaged_logged.add(key)
                logger.warning(
                    "q38 W0_STANDIN: no program for a %s step at %d rows; "
                    "stock forward",
                    d.kind,
                    rows,
                )
            return False, None
        mixed, streams = self.run(rows, positions, d.num_reqs, runner.device)
        self._count(
            d.phase, f"E:{e_bin(d.num_reqs)}" if d.kind == "E" else f"Lo:{rows}"
        )
        if (d.phase, d.kind, rows) not in self.engaged_logged:
            self.engaged_logged.add((d.phase, d.kind, rows))
            natural = _natural_bucket(
                runner.num_tokens_paddings, d.num_reqs * (self.k + 1)
            )
            logger.info(
                "q38 W0_STANDIN engaged (%s): %s step, %d requests at %d rows "
                "(natural bucket %d), dial %.3f ms",
                d.phase,
                d.kind,
                d.num_reqs,
                rows,
                natural,
                self.dials[rows].dial_ms,
            )
        return True, (mixed, streams)

    def run(self, rows: int, positions, num_reqs: int, device):
        impl = self.programs[rows]
        if getattr(positions, "_dynamo_dynamic_indices", None):
            # A view carries no dynamic-dim stamp (see eagle3._static_shape_args).
            positions = positions[:]
        self.runs += 1
        mixed, streams, self.counter = impl(
            self.pool,
            positions,
            self._nreq(num_reqs, device),
            self.counter,
            self.bank_m,
            self.bank_s,
            self.rel,
            self.trips_t[rows],
            self.weight,
            self.sink,
        )
        return mixed, streams

    def observe(self, out, aux) -> None:
        """A stock forward's outputs: kept for the bank while capturing."""
        if not self.observe_next:
            return
        self.observe_next = False
        if self.captured is not None and isinstance(aux, torch.Tensor):
            self.captured.append((out, aux))

    # Warm-up ----------------------------------------------------------------

    def warmup(self, runner: Any) -> None:
        """After the spec-decode warmup: capture the bank from stock forwards
        of real-weight requests with distinct prompts, compile and calibrate
        every bucket's program, then run warm-up batches with the stand-in on:
        E at every count from 33 to 64 requests (the stock warm-up visits every
        count at its natural bucket; E steps take the full bucket, so the
        programs keyed by the live count compile here and not in serving), and
        Lo at 16 requests."""
        from vllm_torchtpu.runner import tpu_runner as tr

        kw = tr._warmup_sampling_kwargs(runner._shard_head_owner is not None)[-1]
        with (
            tr._suspend_kv_transfer_group(),
            runner._precompile_timed("W0 stand-in"),
            tr._spec_warmup_steps(runner),
        ):
            reqs = int(runner.max_num_reqs)
            prompt_len = int(runner.max_num_tokens)
            rng = np.random.default_rng(1205)
            prompts = rng.integers(100, 50000, size=(reqs, prompt_len)).tolist()
            self.mode = "capture"
            self.captured = []
            runner._warmup_spec_batch(reqs, prompt_len, prompts=prompts, **kw)
            captured, self.captured = self.captured, None
            got = sum(int(m.shape[0]) for m, _ in captured)
            if got < BANK_ROWS:
                raise RuntimeError(
                    f"{ENV}: the bank capture took {got} rows from "
                    f"{len(captured)} steps, needs {BANK_ROWS}"
                )
            self.bank_m = _bank(m for m, _ in captured)
            self.bank_s = _bank(s for _, s in captured)
            logger.info(
                "q38 W0_STANDIN bank: %d rows from %d stock decode steps of %d "
                "requests with distinct prompts of %d tokens; mixed %s %s, "
                "streams %s %s",
                BANK_ROWS,
                len(captured),
                reqs,
                prompt_len,
                tuple(self.bank_m.shape),
                self.bank_m.dtype,
                tuple(self.bank_s.shape),
                self.bank_s.dtype,
            )
            self.calibrate(runner)
            self.mode = "on"
            small = int(runner.num_tokens_paddings[0])
            for r in [*range(reqs // 2 + 1, reqs + 1), 16]:
                runner._warmup_spec_batch(r, small, short=True, **kw)
        logger.info(
            "q38 W0_STANDIN warm-up steps %s",
            dict(sorted(self.counts["warmup"].items())),
        )

    def _timed(self, rows: int, n: int, device, runs: int) -> float:
        """Per-run ms of ``runs`` back-to-back runs at ``n`` trips, the slowest
        TP rank's."""
        from vllm_torchtpu.utils import synchronize_tensors

        self.trips_t[rows] = _upload_i32([n], device)
        pos = _upload_i32([0] * rows, device)
        nreq = rows // (self.k + 1)
        for _ in range(2):
            out = self.run(rows, pos, nreq, device)
        synchronize_tensors([*out, self.counter])
        t0 = time.perf_counter()
        for _ in range(runs):
            out = self.run(rows, pos, nreq, device)
        synchronize_tensors([*out, self.counter])
        ms = torch.tensor(
            [(time.perf_counter() - t0) * 1000.0 / runs], dtype=torch.float64
        )
        torch.distributed.all_reduce(
            ms, op=torch.distributed.ReduceOp.MAX, group=self.tp.cpu_group
        )
        return float(ms.item())

    def calibrate(self, runner: Any) -> None:
        """Compiles each bucket's program and sets its trip count so the
        measured time is within CAL_TOL_MS of the dial."""
        device = runner.device
        for rows, target in self.table.items():
            impl = make_impl(self.op, rows)
            self.programs[rows] = torch.compile(
                impl, backend="tpu", fullgraph=True, dynamic=False, options=_no_guards()
            )
            t0 = self._timed(rows, 0, device, CAL_RUNS)
            t1 = self._timed(rows, 400, device, CAL_RUNS)
            if t1 - t0 < _UNTIMED_MS:
                # 400 trips take over 1 ms on a TensorCore. A device that
                # executes the program advances the counter once a run.
                executed = int(self.counter.cpu()[0]) == self.runs
                if executed:
                    raise RuntimeError(
                        f"{ENV}: bucket {rows}: the program runs but 400 trips "
                        f"took {t1:.4f} ms against {t0:.4f} ms at none"
                    )
                n = max(1, round(target / _NOMINAL_TRIP_MS))
                self.trips_t[rows] = _upload_i32([n], device)
                self.dials[rows] = Dial(target, n, None, "not timed")
                logger.info(
                    "q38 W0_STANDIN bucket %d: dial %.3f ms, trips %d, NOT TIMED: "
                    "400 trips %.4f ms, none %.4f ms, the counter not advanced "
                    "(no device executes, as under the fake PJRT)",
                    rows,
                    target,
                    n,
                    t1,
                    t0,
                )
                continue
            per = (t1 - t0) / 400.0
            if per <= 0:
                raise RuntimeError(
                    f"{ENV}: bucket {rows}: 400 trips took {t1:.3f} ms "
                    f"against {t0:.3f} ms at none"
                )
            guess = max(1.0, (target - t0) / per)
            counts = [max(1, round(f * guess)) for f in CAL_FRACTIONS]
            times = np.array([self._timed(rows, n, device, CAL_RUNS) for n in counts])
            x = np.array(counts, dtype=np.float64)
            slope, icept = np.polyfit(x, times, 1)
            resid = float(np.max(np.abs(times - (icept + slope * x))))
            fit = (
                f"{icept:.4f} ms + {slope * 1000:.4f} us x trips "
                f"(max residual {resid:.4f} ms over trips {counts})"
            )
            if slope <= 0:
                raise RuntimeError(f"{ENV}: bucket {rows}: fit {fit}")
            n = max(1, round((target - icept) / slope))
            measured = self._timed(rows, n, device, CAL_RUNS)
            for _ in range(CAL_ROUNDS):
                if abs(measured - target) <= CAL_TOL_MS:
                    break
                n = max(1, n + round((target - measured) / slope))
                measured = self._timed(rows, n, device, CAL_RUNS)
            if abs(measured - target) > CAL_TOL_MS:
                raise RuntimeError(
                    f"{ENV}: bucket {rows}: measured {measured:.3f} ms at {n} "
                    f"trips, dial {target:.3f} ms; fit {fit}"
                )
            self.trips_t[rows] = _upload_i32([n], device)
            self.dials[rows] = Dial(target, n, measured, fit)
            logger.info(
                "q38 W0_STANDIN bucket %d: dial %.3f ms, measured %.3f ms at %d "
                "trips; fit %s; empty program %.3f ms",
                rows,
                target,
                measured,
                n,
                fit,
                t0,
            )

    # Counters ---------------------------------------------------------------

    def log_counts(self, when: str) -> None:
        if self.tp is None or int(self.tp.rank_in_group) != 0:
            return
        c = self.counts["serving"]
        kinds: dict[str, dict[str, int]] = {"E": {}, "Lo": {}, "stock": {}}
        for key, n in c.items():
            kind, sub = key.split(":", 1)
            kinds[kind][sub] = n
        dials = {
            b: (
                round(d.dial_ms, 3),
                None if d.measured_ms is None else round(d.measured_ms, 3),
                d.trips,
            )
            for b, d in sorted(self.dials.items())
        }
        logger.info(
            "q38 W0_STANDIN %s: serving steps %d; E by requests %s; "
            "Lo by bucket %s; stock by reason %s; "
            "dials (bucket: dialed ms, measured ms, trips) %s",
            when,
            self.steps["serving"],
            dict(sorted(kinds["E"].items())),
            dict(sorted(kinds["Lo"].items(), key=lambda kv: int(kv[0]))),
            dict(sorted(kinds["stock"].items())),
            dials,
        )


def _upload_i32(values, device) -> torch.Tensor:
    """An int32 device tensor by upload (no device op)."""
    return torch.from_numpy(np.asarray(values, dtype=np.int32)).to(device)


def _bank(parts) -> torch.Tensor:
    """The first BANK_ROWS captured rows as one standalone tensor (a view
    would be re-materialized before every run)."""
    from vllm_torchtpu.utils import fresh_buffer

    taken, rows = [], 0
    for t in parts:
        taken.append(t)
        rows += int(t.shape[0])
        if rows >= BANK_ROWS:
            break
    bank = torch.cat(taken)
    return bank if rows == BANK_ROWS else fresh_buffer(bank[:BANK_ROWS])


def _natural_bucket(paddings: Sequence[int], rows: int) -> int:
    for b in paddings:
        if int(b) >= rows:
            return int(b)
    return int(paddings[-1])


def maybe_create(runner: Any) -> StandIn | None:
    """The stand-in when the switch is set, else None; a set switch that
    cannot arm raises."""
    if not dial_ms():
        return None
    return StandIn(runner)
