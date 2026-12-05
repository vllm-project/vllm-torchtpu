# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The prefill program inside the engine: the prompt rows of a split step.

:class:`PrefillEngine` belongs to a :class:`~.decoder.StackDecoder`. At load
it builds the prefill weight operands of its rank
(``prefill_weights.build_for_rank`` and ``decoder_families`` with the stock
arrays, ``context_families`` with the DSpark draft model) as device tensors;
per window size ``(W, R)`` it builds one torch op (``bridge.
register_global_op``): ``prefill_stack.PrefillOps`` built and traced under
``prefill_build.engine()`` running the window's encoder, its decoder when a
prompt ends in the window, and the commit into vLLM's pool banks (donated).
:meth:`PrefillEngine.run` plans a step's windows (``prefill_program.
PrefillProgram``) and runs them in order; each window's host tables come from
the requests and the bound caches, its Engram rows from the rank's host
table shard.
"""

from __future__ import annotations

import concurrent.futures
from collections.abc import Sequence
from typing import Any

import numpy as np

from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.megakernel import bridge
from vllm_torchtpu.megakernel.deepseek_v41 import prefill_plan as pp
from vllm_torchtpu.megakernel.deepseek_v41 import prefill_program as prog
from vllm_torchtpu.megakernel.deepseek_v41 import prefill_stack as ps
from vllm_torchtpu.megakernel.deepseek_v41 import prefill_weights as pw
from vllm_torchtpu.megakernel.deepseek_v41 import program_weights
from vllm_torchtpu.megakernel.program import RequestInput

logger = init_logger(__name__)
# The decode operands the op reads in place, a list of per-layer blobs each.
EXPERTS = ("x_w",)
# Window tables sharded by rank on their leading axis (the rest replicated).
RANKED_TABLES = frozenset(
    {
        "ids",
        "keep",
        "meta",
        "tiles",
        "rope_swa",
        "rope_comp",
        "rope_comp2",
        "row_slots",
        "ends",
        "send",
        "source",
        "dec_slots",
        "dec_rope_own",
    }
)
CONTEXT_RANKED = frozenset({"ctx_main_w", "ctx_main_s"})
# Prefill families the decode program holds packed the same way from the
# same stock arrays (prefill name -> decode operand): the op reads the decode
# operand, checked bit for bit against the prefill's own packing at load.
FROM_DECODE = {
    **{name: name for name in pw.FROM_DECODE},
    "router_w": "router_w",
    "router_b": "router_b",
    "engram_w": "engram_wkv",
    "engram_s": "engram_wkv_s",
    "engram_qk": "engram_qk",
}
# The decoder layers' attention families the decode program holds packed the
# same way (stacked over the model's layers; per rank for the TP8 shards).
DECODER_FROM_DECODE = {
    "dqa_w": "qa_w",
    "dqa_s": "qa_s",
    "dqb_w": "qb_w",
    "dqb_s": "qb_s",
    "dwa": "wa_w",
    "dsa": "wa_s",
    "dwb": "wb_w",
    "dsb": "wb_s",
}
# ... and the DSpark context's families the draft call packs.
AS_DRAFT = {
    "ctx_main_w": "main_w",
    "ctx_main_s": "main_s",
    "ctx_w": "ctx_w",
    "ctx_s": "ctx_s",
}
# The decoder blocks a window runs (every one's program stays resident with
# the largest's transient; a step's finals past the deepest open another
# window).
DECODER_BUCKETS = tuple(b for b in pp.DECODER_BUCKETS if b <= 512)
# PrefillSpec windows are whole 128-row stripes per rank.
STRIPE_ROWS = 128
# Host threads of a window's Engram rows (numpy releases the GIL): hash row
# blocks of HASH_BLOCK rows, the two layers' gathers.
ENGRAM_THREADS = 4
HASH_BLOCK = 512


def window_for(budget: int, ranks: int) -> int:
    """The window size of a step's token budget: the budget rounded up to
    whole stripes per rank (a 512-token budget over 8 ranks: W1024 windows
    holding the same prompt rows)."""
    unit = ranks * STRIPE_ROWS
    return -(-budget // unit) * unit


def _buckets(max_requests: int) -> set[int]:
    """The decoder buckets windows of 1 .. ``max_requests`` final prompts
    take (finals past the deepest bucket's open another window)."""
    per_window = DECODER_BUCKETS[-1] // pp.SWA_WINDOW
    return {
        min(b for b in DECODER_BUCKETS if b >= min(k, per_window) * pp.SWA_WINDOW)
        for k in range(1, max_requests + 1)
    }


def warm_cases(size: int, max_requests: int) -> list[list[tuple[int, int]]]:
    """The warmup's steps, each a list of ``(known tokens, prompt rows)``
    per request: a middle chunk (no decoder rows), then per decoder bucket
    that 1 .. ``max_requests`` final prompts need, that many finals."""
    cases = [[(size + 2 * pp.SWA_WINDOW, size)]]
    for bucket in sorted(_buckets(max_requests)):
        n = min(max_requests, bucket // pp.SWA_WINDOW)
        length = size // n - 8
        cases.append([(length + 1, length)] * n)
    return cases


def warm_windows(size: int, max_requests: int) -> frozenset[tuple[int, int]]:
    """The ``(W, R)`` ops a step of ``W``-row windows can run with up to
    ``max_requests`` requests: no decoder rows, or the smallest bucket
    holding the decoder rows of 1 .. ``max_requests`` prompts (each at most
    one SWA window, at aligned offsets)."""
    return frozenset({(size, 0)} | {(size, b) for b in _buckets(max_requests)})


def _device(value: np.ndarray) -> Any:
    """A host array as one device tensor (BF16 / FP8 by their bits)."""
    import torch

    value = np.ascontiguousarray(value)
    if value.dtype.name == "bfloat16":
        tensor = torch.from_numpy(value.view(np.uint16)).view(torch.bfloat16)
    elif value.dtype.name == "float8_e4m3fn":
        tensor = torch.from_numpy(value.view(np.uint8)).view(torch.float8_e4m3fn)
    else:
        tensor = torch.from_numpy(value)
    return tensor.to("tpu")


def in_use() -> int:
    """Bytes in use on this worker's device."""
    import jax

    return int((jax.local_devices()[0].memory_stats() or {}).get("bytes_in_use", 0))


def _same(operand: Any, value: np.ndarray, to_host, layers=None) -> bool:
    """Whether the decode program's ``operand`` (``[1, ...]``) holds
    ``value`` bit for bit (on the leading-axis entries ``layers``: all by
    default)."""
    if operand is None or tuple(operand.shape) != (1, *value.shape):
        return False
    held = to_host(operand)[0]
    if held.dtype != value.dtype:
        return False
    if layers is not None:
        held, value = held[list(layers)], value[list(layers)]
    a, b = np.ascontiguousarray(held), np.ascontiguousarray(value)
    return bool(np.array_equal(a.view(np.uint8), b.view(np.uint8)))


def _check_as(
    name: str, operands: dict[str, Any], decode_name: str, value: Any, to_host
) -> bool:
    """Raise unless the decode operand ``decode_name`` (``[1, ...]``) holds
    ``value`` bit for bit on their common leading (layer) axis; False when
    the decode program has no such operand."""
    operand = operands.get(decode_name)
    if operand is None:
        return False
    held, value = to_host(operand)[0], np.asarray(value)
    n = min(held.shape[0], value.shape[0]) if held.ndim else 0
    if held.shape[1:] != value.shape[1:] or held.dtype != value.dtype or not n:
        raise ValueError(
            f"prefill {name} {value.shape} {value.dtype} vs decode {decode_name} "
            f"{held.shape} {held.dtype}"
        )
    a, b = np.ascontiguousarray(held[:n]), np.ascontiguousarray(value[:n])
    if not np.array_equal(a.view(np.uint8), b.view(np.uint8)):
        raise ValueError(f"prefill {name} differs from decode {decode_name}")
    return True


def table_layout(tables: dict, names: Sequence[str], ranks: int = 1) -> tuple:
    """Where each of ``names``' tables sits in one int32 buffer: ``(name,
    word offset, words, shape, dtype)`` (``ranks``: a ranked table's rows
    split over the ranks; the buffer holds one rank's block). Every table's
    dtype has 4-byte elements."""
    out, at = [], 0
    for name in names:
        value = tables[name]
        if value.dtype.itemsize != 4:
            raise ValueError(f"window table {name} is {value.dtype}: not 4-byte words")
        shape = (value.shape[0] // ranks, *value.shape[1:])
        words = int(np.prod(shape))
        out.append((name, at, words, shape, value.dtype.str))
        at += words
    return tuple(out)


def pack_tables(tables: dict, layout: tuple, rank: int = 0) -> np.ndarray:
    """``layout``'s tables (a ranked layout: this rank's block of each) as one
    int32 buffer."""
    words = layout[-1][1] + layout[-1][2] if layout else 0
    out = np.empty(words, np.int32)
    for name, at, n, shape, _ in layout:
        block = tables[name][rank * shape[0] : (rank + 1) * shape[0]]
        out[at : at + n] = np.ascontiguousarray(block).view(np.int32).reshape(-1)
    return out


def unpack_tables(buffer: Any, layout: tuple, ranks: int = 1) -> dict:
    """:func:`pack_tables`' tables back from the (global) buffer inside the
    op: a ranked buffer holds every rank's block in turn; each table comes
    back with its rows over the ranks in order."""
    import jax.numpy as jnp
    from jax import lax

    out = {}
    rows = buffer.reshape(ranks, -1)
    for name, at, n, shape, dtype in layout:
        words = rows[:, at : at + n]
        if np.dtype(dtype) != np.int32:
            words = lax.bitcast_convert_type(words, jnp.dtype(dtype))
        out[name] = words.reshape(ranks * shape[0], *shape[1:])
    return out


def engram_repack(mesh: Any, axis: str, window: int) -> Any:
    """Each rank's tight Engram rows of a window-row window
    (prefill_engram_host.exchange_rows(natural=True), [layers, lines,
    128] a rank) -> the exchange layout the stack takes ([layers, ranks,
    rows, 128] a rank: per destination stripe its rows of the rank's
    columns), on the device."""
    import jax
    from jax.sharding import PartitionSpec as P

    from vllm_torchtpu.megakernel.deepseek_v41.kernels import engram, prefill_engram

    ranks = int(mesh.shape[axis])
    rows = window // ranks * (engram.COLUMNS // ranks)
    return jax.shard_map(
        lambda x: prefill_engram.repack_words(x, ranks, rows),
        mesh=mesh,
        in_specs=P(None, axis),
        out_specs=P(None, axis),
        check_vma=False,
    )


class PrefillEngine:
    """The prompt side of a :class:`~.decoder.StackDecoder` (``program``):
    ``checkpoint`` the served model's snapshot directory (the TP 1 loads of
    the row-parallel weights), ``budget`` the engine's token budget per step
    (its windows: :func:`window_for`), ``max_requests`` the requests a step
    holds."""

    def __init__(
        self,
        program: Any,
        checkpoint: str,
        budget: int = 2048,
        max_requests: int = 8,
        ranks: int = 8,
    ) -> None:
        self.program = program
        self.checkpoint = checkpoint
        self.windows = (window_for(budget, ranks),)
        self.max_requests = max_requests
        self.replicated: dict[str, Any] = {}
        self.ranked: dict[str, Any] = {}
        self.from_decode: set[str] = set()
        # Families checked bit for bit against the decode / draft packing.
        self.checked: set[str] = set()
        # The draft spec the context weights are packed for (each rank the
        # main_proj window of its shard).
        self.context_draft: Any = None
        self._ops: dict[tuple[int, int], _WindowOps] = {}
        # The (W, R) ops compiled at warmup; after it no other is built.
        self._warm: frozenset[tuple[int, int]] | None = None
        self._ran = False
        self._program: prog.PrefillProgram | None = None
        self._engram_pool: concurrent.futures.ThreadPoolExecutor | None = None
        self._engram_out: dict[int, np.ndarray] = {}
        self._upload_pool: concurrent.futures.ThreadPoolExecutor | None = None

    # -- load ------------------------------------------------------------------
    def build_weights(self, weights: Any, decode_spec: Any) -> None:
        """The prefill families of this rank from its stock arrays (inside
        the model load, before vLLM sizes the KV cache)."""
        import jax
        from vllm.distributed import get_tp_group

        p = self.program
        ranks = len(p.shards)
        with jax.default_device(jax.local_devices()[0]):
            host = pw.build_for_rank(
                decode_spec,
                weights,
                p.tp_rank,
                get_tp_group().device_group,
                stripe_rows=max(self.windows) // ranks,
                checkpoint=self.checkpoint,
                layers=2 * ps.ENCODER_LAYERS,
            )
        to_host = program_weights.to_host
        for name, decode_name in FROM_DECODE.items():
            if not _same(p.operands.get(decode_name), host[name], to_host):
                raise ValueError(
                    f"prefill {name} differs from the decode operand {decode_name}"
                )
            # Every rank's [1, ...] block holds the same value: the op takes
            # it as a replicated array and drops the unit axis.
            self.replicated[name] = p.operands[decode_name]
            self.from_decode.add(name)
            del host[name]
        decoder = range(
            ps.DECODER_SOURCES[0], ps.DECODER_SOURCES[0] + ps.DECODER_LAYERS
        )
        for name, value in pw.decoder_families(weights).items():
            decode_name = DECODER_FROM_DECODE.get(name)
            if decode_name is not None:
                operand = p.operands.get(decode_name)
                if not _same(operand, value, to_host, layers=decoder):
                    raise ValueError(
                        f"prefill {name} differs from the decode operand {decode_name}"
                    )
                # Replicated: dropped to its value in the op; per rank: this
                # worker's block as the op's ranked operand.
                if name in ps.DECODER_RANKED:
                    self.ranked[name] = operand
                else:
                    self.replicated[name] = operand
                self.from_decode.add(name)
            elif name in ps.DECODER_RANKED:
                self.ranked[name] = _device(value[None])
            else:
                host[name] = value
        self.replicated.update({k: _device(v) for k, v in host.items()})
        self.rope_swa = to_host(weights.layers[0][program_weights.ROPE_CACHE])
        self.rope_compressed = to_host(weights.layers[2][program_weights.ROPE_CACHE])

    def footprint(self) -> dict[str, float]:
        """GiB of this rank's own prefill operands by item (the families read
        from the decode operands excluded)."""
        attn = {*pw.prefill_attn_names(), "sink"}
        items = {
            "encoder attention": lambda k: k in attn,
            "shared expert": lambda k: k.startswith("s_"),
            "router": lambda k: k.startswith("router_"),
            "engram projections": lambda k: k.startswith("engram_"),
            "decoder attention TP8": lambda k: k.startswith("d"),
            "dspark context": lambda k: k.startswith("ctx_"),
        }
        out = dict.fromkeys([*items, "other"], 0.0)
        own = {**self.replicated, **self.ranked}
        for name, tensor in own.items():
            if name in self.from_decode:
                continue
            item = next((i for i, f in items.items() if f(name)), "other")
            out[item] += tensor.numel() * tensor.element_size() / 2**30
        return out

    def build_context(self, draft_model: Any) -> None:
        """The DSpark context update's operands from the stock draft model."""
        from vllm_torchtpu.megakernel.deepseek_v41.kernels import prefill_dspark

        p = self.program
        spec = prefill_dspark.ContextSpec(
            rows=pp.DECODER_BUCKETS[0], ranks=len(p.shards), shard_of_rank=p.shards
        )
        self.context_draft = spec.draft
        to_host = program_weights.to_host
        for name, value in pw.context_families(spec, draft_model, p.rank).items():
            draft_name = AS_DRAFT.get(name)
            if draft_name and _check_as(
                name, p.draft_operands, draft_name, value, to_host
            ):
                self.checked.add(name)
            if name in CONTEXT_RANKED:
                self.ranked[name] = _device(value[None])
            else:
                self.replicated[name] = _device(value)

    # -- run -------------------------------------------------------------------
    def run(self, requests: Sequence[RequestInput]) -> None:
        """Every window of the step's prompt rows (``requests``: their
        ``(computed, scheduled)`` the tokens the prompt side computes), in
        order; the pool banks are replaced by the last commit's."""
        p = self.program
        if self._program is None:
            self._program = prog.PrefillProgram(
                binding=prog.Binding.of(p.bound),
                ranks=len(p.shards),
                rope_swa=self.rope_swa,
                rope_compressed=self.rope_compressed,
                ops_for=self._ops_for,
                place=lambda host: host,
                engram_rows=self._engram_rows_async,
                windows=self.windows,
                decoder_buckets=DECODER_BUCKETS,
            )
        first, before = not self._ran, 0
        if first:
            bridge.materialize(p.bound.banks[0])
            before = in_use()
        pools = [*p.bound.banks, *p.bound.scales]
        pools, _ = self._program.run(requests, weights={}, pool={}, pools=pools)
        for old, fresh in zip(p.bound.banks + p.bound.scales, pools, strict=True):
            if fresh is not old:
                old.set_(fresh)
        if first:
            # The windows write the pool in place: a copy of a bank would hold
            # its size in HBM past the step.
            bridge.materialize(p.bound.banks[0])
            grown = (in_use() - before) / 2**30
            self._ran = True
            if grown >= 0.1:
                raise RuntimeError(
                    f"the first prefill step grew HBM in use by {grown:.2f} GiB "
                    "(the pool banks are written in place)"
                )

    def warm_calls(self) -> tuple[list, list]:
        """The window ops a step can run, as calls to compile from shape-only
        operands (no compile inside waves), and their ``(ops, host tables)``
        for :meth:`warmup`: windows of the largest size with no prompt ending
        in them and with the decoder blocks of final prompts, one case per
        decoder bucket 1 .. ``max_requests`` final prompts need, on fake
        requests whose blocks are all the null block 0."""
        from vllm_torchtpu.megakernel.compilation import CompileCall
        from vllm_torchtpu.megakernel.deepseek_v41 import prefill_engram_host as peh

        p = self.program
        size = max(self.windows)
        calls, seen, runs = [], set(), []
        for case in warm_cases(size, self.max_requests):
            requests = [
                self._fake(i, total, rows) for i, (total, rows) in enumerate(case)
            ]
            (window,) = self._plan(requests)
            if (window.size, window.decoder_size) in seen:
                continue
            seen.add((window.size, window.decoder_size))
            host = prog.window_tables(
                window,
                requests,
                prog.Binding.of(p.bound),
                ranks=len(p.shards),
                rope_swa=self.rope_swa,
                rope_compressed=self.rope_compressed,
            )
            ranks = len(p.shards)
            host["engram_send"] = np.zeros(
                peh.natural_shape(window.size, ranks), np.int32
            )
            ops = self._ops_for(window.size, window.decoder_size)
            pools = [*p.bound.banks, *p.bound.scales]
            operands = ops.operands(host, pools, shapes_only=True)
            calls.append(CompileCall(ops._op, tuple(operands), {}, window.decoder_size))
            runs.append((ops, host))
        missing = warm_windows(size, self.max_requests) - seen
        if missing:
            raise RuntimeError(f"prefill warmup cases miss the windows {missing}")
        self._warm = frozenset(seen)
        return calls, runs

    def warmup(self, runs: Sequence[tuple[_WindowOps, dict]], strict: bool) -> int:
        """Run each of ``runs`` (:meth:`warm_calls`, its calls compiled) once:
        its program then holds its HBM before serving starts."""
        p = self.program
        bridge.materialize(p.bound.banks[0])

        def run_all() -> dict:
            grown = {}
            for ops, host in runs:
                before = in_use()
                pools = [*p.bound.banks, *p.bound.scales]
                out = ops.commit(host, pools, None)
                for old, fresh in zip(p.bound.banks + p.bound.scales, out, strict=True):
                    if fresh is not old:
                        old.set_(fresh)
                bridge.materialize(p.bound.banks[0])
                key = (ops.size, ops.decoder_size)
                grown[key] = round((in_use() - before) / 2**30, 3)
            return grown

        resident = run_all()
        # Run every op again: one that grows now was unloaded to make room
        # for another (too little HBM headroom); serving would reload it.
        again = run_all()
        if p.rank == 0:
            logger.info(
                "DSv4.1 prefill ops resident (GiB) by (W, R): %s; second run %s; %s",
                resident,
                again,
                bridge.hbm(p.rank),
            )
        reloaded = {k: v for k, v in again.items() if abs(v) >= 0.05}
        if reloaded and not strict:
            return int(sum(max(v, 0.0) for v in reloaded.values()) * 2**30)
        if reloaded:
            raise RuntimeError(
                f"prefill ops {sorted(reloaded)} changed HBM in use on their second "
                f"run ({again} GiB; first {resident}): the prefill programs do not "
                "stay resident together; lower gpu_memory_utilization"
            )
        return 0

    def release_ops(self) -> None:
        """Drop the window ops and the program built for the bound pool."""
        self._ops.clear()
        self._program, self._warm, self._ran = None, None, False

    def _plan(self, requests):
        return pp.step_windows(
            pp.prompt_chunks(requests), self.windows, decoder_buckets=DECODER_BUCKETS
        )

    def _fake(self, i: int, total: int, rows: int) -> RequestInput:
        """A request with ``rows`` prompt rows to compute of ``total`` known
        tokens (shapes only)."""
        p = self.program
        tables = tuple(np.zeros(g.table_width, np.int64) for g in p.groups)
        return RequestInput(
            req_id=f"warmup-{i}",
            computed=0,
            scheduled=rows,
            token_ids=np.zeros(total + 8, np.int32),
            num_tokens=total,
            num_prompt_tokens=total,
            block_tables=tables,
        )

    def _engram_rows_async(
        self, window: pp.Window, requests: Sequence[RequestInput]
    ) -> concurrent.futures.Future:
        """:meth:`_engram_rows` uploaded, on a host thread: the window's
        tables are built meanwhile (the rows and the upload are the larger
        part of a window's host work)."""
        if self._upload_pool is None:
            self._upload_pool = concurrent.futures.ThreadPoolExecutor(1)
        return self._upload_pool.submit(
            lambda: _device(self._engram_rows(window, requests))
        )

    def _engram_rows(self, window: pp.Window, requests: Sequence[RequestInput]):
        """This rank's Engram rows of the window (its host table shard), tight
        (``exchange_rows(natural=True)``: the op repacks them)."""
        from vllm_torchtpu.megakernel.deepseek_v41 import host_engram
        from vllm_torchtpu.megakernel.deepseek_v41 import prefill_engram_host as peh
        from vllm_torchtpu.megakernel.deepseek_v41.kernels import (
            prefill_engram,
            stack,
        )

        p = self.program
        ranks = len(p.shards)
        if self._engram_pool is None:
            self._engram_pool = concurrent.futures.ThreadPoolExecutor(ENGRAM_THREADS)
        hashed = peh.window_hashes(
            window,
            [r.token_ids for r in requests],
            p.token_map,
            p.tables,
            pad_id=int(p.text_config.engram_pad_token_id),
            sentinel=p._spec(1).engram.sentinel,
            pool=self._engram_pool,
            block=HASH_BLOCK,
        )
        if not hasattr(self, "_engram_shard"):
            raw = host_engram.stock_layers(p.weights, stack.ENGRAM_LAYERS)
            self._engram_shard = ([r for r, _ in raw], [s for _, s in raw])
        shard = p.shards[p.rank]
        rows = window.size // ranks
        spec = prefill_engram.PrefillEngramSpec(rows=rows, tile=min(128, rows))
        # One buffer per window size, written in place each window (no new
        # host pages per window); the upload copies it out before the next
        # window's rows are gathered (blocking uploads, one window at a time).
        out = self._engram_out.get(window.size)
        if out is None:
            out = np.zeros(peh.natural_shape(window.size, ranks), np.int32)
            self._engram_out[window.size] = out
        return peh.exchange_rows(
            hashed,
            p.tables,
            shard,
            *self._engram_shard,
            ranks,
            spec.tile,
            natural=True,
            pool=self._engram_pool,
            out=out,
        )

    def _ops_for(self, size: int, decoder: int) -> _WindowOps:
        key = (size, decoder)
        if self._warm is not None and key not in self._warm:
            raise RuntimeError(
                f"prefill window (W, R) = {key} was not compiled at warmup "
                f"({sorted(self._warm)})"
            )
        if key not in self._ops:
            self._ops[key] = _WindowOps(self, size, decoder)
        return self._ops[key]


class _WindowOps:
    """One window size's torch op behind ``prefill_program.WindowOps``: the
    encoder and decoder calls only record that they ran; the commit runs the
    whole window (encoder, decoder, commit) as one op."""

    def __init__(self, engine: PrefillEngine, size: int, decoder: int) -> None:
        self.engine, self.size, self.decoder_size = engine, size, decoder
        self._op: Any = None
        # The op's weight operand lists (built once).
        self._weights: list | None = None
        self._layouts: tuple | None = None

    def encoder(self, weights, tables, pool) -> dict:
        return {"tables": tables}

    def decoder(self, enc, weights, tables, pool) -> dict:
        return {"decoder": True}

    def commit(self, tables, pools, enc, dec=None) -> list:
        out = self._op(*self.operands(tables, pools))
        return list(out) if isinstance(out, (tuple, list)) else [out]

    def operands(self, tables: dict, pools: Sequence[Any], shapes_only=False) -> list:
        """The op's operands for a window's host ``tables`` (``shapes_only``:
        empty host tensors of their shapes, to compile from) and the pool
        banks; builds the op at the first call."""
        import torch

        e, p = self.engine, self.engine.program
        ranks = len(p.shards)
        rep_t = sorted(set(tables) - RANKED_TABLES - {"engram_send"})
        rank_t = sorted(k for k in tables if k in RANKED_TABLES)
        # The window's tables as two uploads (the replicated ones, this rank's
        # blocks of the ranked ones), unpacked in the op.
        layouts = (table_layout(tables, rep_t), table_layout(tables, rank_t, ranks))
        nb = len(p.bound.banks)
        if self._op is None:
            self._build(layouts, nb)
        elif layouts != self._layouts:
            raise ValueError(f"window tables changed: {layouts} vs {self._layouts}")

        def put(value):
            if isinstance(value, torch.Tensor):  # uploaded already
                return value
            if not shapes_only:
                return _device(value)
            return torch.from_numpy(np.zeros(value.shape, value.dtype))

        if self._weights is None:
            self._weights = [
                [e.replicated[k] for k in self._w_names],
                [x for k in EXPERTS for x in p.operands[k]],
                [e.ranked[k] for k in self._r_names],
            ]
        return [
            *self._weights,
            put(pack_tables(tables, layouts[0])),
            put(pack_tables(tables, layouts[1], p.rank)),
            put(tables["engram_send"]),
            list(pools[:nb]),
            list(pools[nb:]),
        ]

    def _build(self, layouts: tuple, nb: int) -> None:
        import jax
        from jax.sharding import PartitionSpec as P

        from vllm_torchtpu.megakernel.deepseek_v41.kernels import prefill_build

        e, p = self.engine, self.engine.program
        rep_layout, rank_layout = layouts
        self._layouts = layouts
        ranks = len(p.shards)
        bound = p.bound
        spec = ps.PrefillSpec(
            window=self.size,
            pool=bound.pool,
            decoder=self.decoder_size,
            block_columns=bound.record_columns,
            # A prompt row sees at most max_model_len records (the decode
            # program's max_position adds its verify rows).
            max_position=int(p.config.max_model_len),
            shard_of_rank=tuple(p.shards),
            moe_layers=2 * ps.ENCODER_LAYERS,
            expert_layers=ps.ENCODER_LAYERS,
            draft=bool(p.dspark),
        )
        with prefill_build.engine():
            ops = ps.PrefillOps(p.mesh, spec)
        # Every family the ops place by shard must follow the pairing the
        # engine packs and reads it by (the expert-TP blobs in place, the
        # Engram host columns, the context windows).
        wrong = {k: v for k, v in ps.placements(spec).items() if v != tuple(p.shards)}
        if wrong:
            raise ValueError(
                f"the prefill op places {wrong} by shard; the engine holds {p.shards}"
            )
        if spec.decoder and spec.draft and ops.ctx_spec.draft != e.context_draft:
            raise ValueError(
                "the context op's main_proj windows are not the packed ones: "
                f"{ops.ctx_spec.draft.shard_of_rank} vs "
                f"{getattr(e.context_draft, 'shard_of_rank', None)}"
            )
        self._w_names = sorted(e.replicated)
        self._r_names = sorted(e.ranked)
        w_names, r_names = self._w_names, self._r_names
        lists = {k: len(p.operands[k]) for k in EXPERTS}
        decoder = self.decoder_size > 0
        axis = p.axis
        from_decode = frozenset(e.from_decode)

        def body(ws, xs, rws, reps, ranked, engram_rows, banks, scales):
            w = {k: v[0] if k in from_decode else v for k, v in zip(w_names, ws)}
            w.update(zip(r_names, rws))
            at = 0
            for k in EXPERTS:
                w[k] = list(xs[at : at + lists[k]])
                at += lists[k]
            t = {
                **unpack_tables(reps, rep_layout),
                **unpack_tables(ranked, rank_layout, ranks),
            }
            t["engram_send"] = repack(engram_rows)
            # The op takes and returns each rank's banks as its block (as the
            # decode program's ops do: donated in place); the stack reads them
            # as one replica a rank.
            banks, scales = as_replicas(list(banks)), as_replicas(list(scales))
            pool = {"banks": banks, "scale_banks": scales}
            with prefill_build.engine():
                enc = ops.encoder_op(w, t, pool)
                dec = ops.decoder_op(enc, w, t, pool) if decoder else None
                out = ops.commit_op(t, [*banks, *scales], enc, dec)
            return tuple(as_blocks(list(out)))

        def relabel(src, dst):
            return jax.shard_map(
                lambda xs: list(xs),
                mesh=p.mesh,
                in_specs=(src,),
                out_specs=dst,
                check_vma=False,
            )

        as_replicas, as_blocks = relabel(P(axis), P()), relabel(P(), P(axis))
        repack = engram_repack(p.mesh, axis, self.size)
        specs = (P(), P(axis), P(axis), P(), P(axis), P(None, axis), P(axis), P(axis))
        self._op = bridge.register_global_op(
            f"pallas::dsv41_prefill_w{self.size}_r{self.decoder_size}_b{nb}",
            p.mesh,
            body,
            specs,
            (P(axis),) * (2 * nb),
            donate_argnums=(6, 7),
            list_args=(0, 1, 2, 6, 7),
            # Everything the trace bakes in (the families' shapes and the
            # mesh are the cache's own key); every worker traces the same
            # program, so they share one entry.
            export_key=repr(
                (
                    spec,
                    rep_layout,
                    rank_layout,
                    w_names,
                    r_names,
                    sorted(lists.items()),
                    sorted(from_decode),
                    nb,
                )
            ),
            rank_invariant=True,
        )


__all__ = ["PrefillEngine"]
