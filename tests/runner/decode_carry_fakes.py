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
"""q38 L6 lever carry (runner/decode_carry.py): a CPU engine for its tests.

Drives the real ``_prepare_inputs`` and ``_modify_prev_results`` of either
runner class (``Qwen38Runner``, which serves Qwen4Exp, or the base
``TPUModelRunner``) and the real ``_update_placeholder`` through async
speculative decode steps, with the device side simulated (random rejections,
random draft sources). The runner is the Qwen38Runner shell of
steady_decode_fakes.py, so the real attention-metadata walk runs and yields
the block tables too. Ported from the private branch's
tests_oxpd/q38_l6/l6_carry_harness.py (3b7cd58eaf).

* ``Uploads`` makes every ``Tensor.to(<torch.device>)`` return a copy and counts
  it, in total and per watched host staging buffer. On CPU such a call would
  return the host tensor itself, so a "device" tensor would silently follow
  later host writes and hide a stale reuse; with the copy, a reused upload
  keeps the values it had.
* The compiled programs are replaced by the eager functions they wrap
  (``install_eager_programs``).
* ``Engine.after_prepare`` (optional) runs right after ``_prepare_inputs``:
  test_l6_fskip.py puts execute_model's pre-forward glue and the input-staging
  fence record there.
* ``Engine.step`` returns one digest per output that leaves ``_prepare_inputs``
  for the device: the attention-metadata context, every per-layer metadata
  field (block tables included), positions, the substituted input ids and
  drafts (or the raw ids when the fused program did not run), the logits and
  substitution indices and the spec metadata.
"""

from __future__ import annotations

import hashlib
from types import SimpleNamespace as NS

import numpy as np
import torch

from tests.models.qwen4_exp.experimental.runner import steady_decode_fakes as sdf
from vllm_torchtpu.layers.core.attention_metadata import AttentionMetadata
from vllm_torchtpu.models.qwen4_exp.experimental.runner.runner import Qwen38Runner
from vllm_torchtpu.runner import decode_carry, tpu_runner
from vllm_torchtpu.runner.tpu_runner import TPUModelRunner
from vllm_torchtpu.runner.tpu_runner_async_output import (
    INVALID_TOKEN_ID,
    AsyncPreResults,
    subtract_substitute_extract,
)

K = 3
STRIDE = 1 + K
ATTN_BLOCK = 64
MAMBA_BLOCK = 16
MAX_MODEL_LEN = 4096
PROMPT = 300

# (prepare, modify_prev_results) per runner class.
KINDS = {
    "qwen38": (Qwen38Runner._prepare_inputs, Qwen38Runner._modify_prev_results),
    "base": (TPUModelRunner._prepare_inputs, TPUModelRunner._modify_prev_results),
}


class Uploads:
    """Context manager: ``Tensor.to(<torch.device>)`` copies (like an H2D) and
    is counted, in total (``n``) and per watched host buffer (``by``)."""

    def __init__(self, watched: dict[str, torch.Tensor]):
        self.n = 0
        self.by = dict.fromkeys(watched, 0)
        self._ptrs = {
            name: t.untyped_storage().data_ptr() for name, t in watched.items()
        }

    def __enter__(self):
        self._had = "to" in torch.Tensor.__dict__
        self._prev = torch.Tensor.__dict__.get("to")
        orig = torch.Tensor.to
        me = self

        def to(t, *args, **kwargs):
            out = orig(t, *args, **kwargs)
            dev = args[0] if args else kwargs.get("device")
            if isinstance(dev, torch.device):
                me.n += 1
                ptr = t.untyped_storage().data_ptr()
                for name, p in me._ptrs.items():
                    if p == ptr:
                        me.by[name] += 1
                if out is t:
                    out = t.clone()
            return out

        torch.Tensor.to = to
        return self

    def __exit__(self, *exc):
        if self._had:
            torch.Tensor.to = self._prev
        else:
            del torch.Tensor.to
        return False


def _cpu_index(t: torch.Tensor) -> torch.Tensor:
    # CPU scatter may want int64 indices; the TPU programs take the int32
    # substitution indices as they are. Same values either way.
    return t.long() if t.dtype == torch.int32 else t


def eager_postfwd(*args: torch.Tensor):
    """``subtract_substitute_extract``, the function the compiled
    ``tpu_runner._postfwd_subst_fused`` program wraps."""
    a = list(args)
    a[6] = _cpu_index(a[6])  # cur_input_indices
    return subtract_substitute_extract(*a)


def eager_carry(step_delta: int, *args: torch.Tensor):
    """``carry_subtract_substitute_extract``, the function the compiled
    ``decode_carry.carry_fused`` program wraps."""
    a = list(args)
    a[6] = _cpu_index(a[6])  # cur_input_indices
    return decode_carry.carry_subtract_substitute_extract(step_delta, *a)


def install_eager_programs(monkeypatch) -> None:
    """The compiled post-forward programs -> the eager functions they wrap."""
    monkeypatch.setattr(tpu_runner, "_postfwd_subst_fused", eager_postfwd)
    monkeypatch.setattr(decode_carry, "carry_fused", eager_carry)


def _b(x) -> bytes:
    if x is None:
        return b"None"
    if isinstance(x, torch.Tensor):
        a = x.detach().contiguous().numpy()
    elif isinstance(x, np.ndarray):
        a = np.ascontiguousarray(x)
    elif isinstance(x, (list, tuple)):
        return b"[" + b",".join(_b(v) for v in x) + b"]"
    else:
        return repr(x).encode()
    return f"{a.dtype}{tuple(a.shape)}|".encode() + a.tobytes()


class Engine:
    """One engine's async-spec decode loop over a steady_decode_fakes runner.

    Scheduler model: request r schedules ``1 + nd`` tokens (``nd`` drafts) at
    ``num_computed = previous + previous scheduled - rejected count of the step
    before`` (the scheduler learns a step's rejections one step late), as
    vLLM's async scheduler does with one step in flight. Per step, in the
    worker's order: the step counter (execute_model's hook, only with the lever
    on), ``_prepare_inputs``, then ``_modify_prev_results`` and this step's
    results (sample_tokens).
    """

    def __init__(
        self,
        kind: str,
        *,
        nreq: int,
        seed: int,
        fast_token_substitution: bool = False,
        max_num_reqs: int = 8,
    ):
        self.kind = kind
        self.prepare, self.modify = KINDS[kind]
        r = sdf.make_runner(
            max_num_reqs=max_num_reqs,
            max_model_len=MAX_MODEL_LEN,
            k=K,
            attn_block=ATTN_BLOCK,
            mamba_block=MAMBA_BLOCK,
        )
        r._fast_token_substitution = fast_token_substitution
        r.warmup_done = False
        r._last_sequence_layout_plan = None
        r._cached_query_start_loc = None
        r._cached_logits_indices = None
        r._cached_request_distribution = None
        r.requests = {}
        ib = r.input_batch
        ib.req_id_to_index = {}
        ib.num_tokens_no_spec = np.zeros(max_num_reqs, dtype=np.int32)
        self.r = r
        self.rng = np.random.default_rng(1000 + seed)
        self.n = 0
        self.computed: dict[str, int] = {}
        self.last_rej: dict[str, int] = {}
        self.next_id = 0
        self.uploads: list[int] = []
        self.by: list[dict[str, int]] = []
        # The per-request rejected counts of the results the last
        # _modify_prev_results consumed ({} for a discarded request).
        self.consumed: dict[str, int] = {}
        self._results_rej: dict[str, int] = {}
        # (engine, _prepare_inputs outputs, events) -> None, called right after
        # _prepare_inputs: execute_model's pre-forward glue and fence record
        # (test_l6_fskip.py); None runs neither.
        self.after_prepare = None
        self.watched = {
            "input_ids": r.input_ids_cpu,
            "positions": r.positions_cpu,
            "seq_lens": r.seq_lens_cpu,
            "comb": r._combined_request_distribution_cpu,
        }
        for i in range(nreq):
            self._add(PROMPT + 37 * i)
        self._bootstrap()

    # -- batch edits (applied identically to every run of a seed) --
    def _add(self, computed: int) -> str:
        r, ib = self.r, self.r.input_batch
        rid = f"q{self.next_id}"
        self.next_id += 1
        i = ib.num_reqs
        ib.req_ids.append(rid)
        ib.req_id_to_index[rid] = i
        ib.num_tokens_no_spec[i] = computed  # the prompt is on the host
        ib.token_ids_cpu[i] = self.rng.integers(
            1, 30000, ib.token_ids_cpu.shape[1]
        ).astype(np.int32)
        r.requests[rid] = NS(req_id=rid, output_token_ids=[])
        self.computed[rid] = computed
        return rid

    def _move(self, src: int, dst: int) -> None:
        ib = self.r.input_batch
        rid = ib.req_ids[src]
        ib.req_ids[dst] = rid
        ib.req_id_to_index[rid] = dst
        ib.token_ids_cpu[dst] = ib.token_ids_cpu[src]
        ib.num_tokens_no_spec[dst] = ib.num_tokens_no_spec[src]

    def leave(self, j: int) -> str:
        r, ib = self.r, self.r.input_batch
        rid = ib.req_ids[j]
        last = ib.num_reqs - 1
        if j != last:
            self._move(last, j)
        ib.req_ids.pop()
        del ib.req_id_to_index[rid]
        del r.requests[rid]
        del self.computed[rid]
        return rid

    def swap(self, i: int, j: int) -> None:
        ib = self.r.input_batch
        a, b = ib.req_ids[i], ib.req_ids[j]
        ib.req_ids[i], ib.req_ids[j] = b, a
        ib.req_id_to_index[a], ib.req_id_to_index[b] = j, i
        for arr in (ib.token_ids_cpu, ib.num_tokens_no_spec):
            tmp = arr[i].copy()
            arr[i] = arr[j]
            arr[j] = tmp

    def _sync_tables(self, nsched: dict[str, int]) -> None:
        """Block-table rows covering this step's tokens (attention: one block
        per ATTN_BLOCK tokens; mamba: one per MAMBA_BLOCK plus K checkpoint
        blocks), as steady_decode_fakes.Workload.apply builds them."""
        ib = self.r.input_batch
        for i, rid in enumerate(ib.req_ids):
            end = self.computed[rid] + nsched[rid]
            base = 1000 * (int(rid[1:]) + 1)
            attn_row = list(range(base, base + -(-end // ATTN_BLOCK)))
            n_m = -(-end // MAMBA_BLOCK) + K
            for gid, table in enumerate(ib.block_table):
                row = (
                    attn_row
                    if gid == 0
                    else [v + gid * 100000 for v in range(base, base + n_m)]
                )
                assert len(row) <= table.max_num_blocks_per_req
                cur = table.get_numpy_array()[i]
                if not np.array_equal(cur[: len(row)], row) or cur[len(row) :].any():
                    table.set_row(i, row)
        for i in range(ib.num_reqs, self.r.max_num_reqs):
            for table in ib.block_table:
                if table.get_numpy_array()[i].any():
                    table.set_row(i, [])

    def _bootstrap(self) -> None:
        """The prompts' prefill step: one sampled token each, no drafts."""
        n = self.r.input_batch.num_reqs
        self._results(nd=[0] * n, rej=[0] * n, discard=[], src_pos=list(range(n)))

    def _results(self, *, nd, rej, discard, src_pos) -> None:
        r, ib = self.r, self.r.input_batch
        n = ib.num_reqs
        req_ids = list(ib.req_ids)
        sampled = torch.full((n, STRIDE), INVALID_TOKEN_ID, dtype=torch.int32)
        for i in range(n):
            k = 1 + nd[i] - rej[i]
            sampled[i, :k] = torch.from_numpy(
                self.rng.integers(1, 30000, k).astype(np.int32)
            )
        request_seq_lens = [
            (i, r.requests[rid], 0, rid) for i, rid in enumerate(req_ids)
        ]
        nti = {i: src_pos[i] for i in range(n)}
        ndr = {i: int(nd[i]) for i in range(n)}
        mapping = r._update_placeholder(discard, request_seq_lens, nti, ndr)
        src = self.rng.integers(1, 30000, r.max_num_reqs * STRIDE).astype(np.int32)
        rej_dev = torch.zeros(r.max_num_reqs, dtype=torch.int32)
        for i in range(n):
            rej_dev[src_pos[i]] = int(rej[i])
        r._pre_async_results = AsyncPreResults(
            req_ids=req_ids,
            next_tokens_tpu=torch.from_numpy(src),
            request_seq_lens=request_seq_lens,
            discard_sampled_tokens_req_indices=list(discard),
            req_id_to_index_copy=mapping,
            copy_state=NS(wait=lambda: None, sampled_token_ids_cpu=sampled),
            spec_decode_num_rejected_tokens=rej_dev,
            num_draft_per_req=ndr,
        )
        self._results_rej = {
            rid: int(rej[i]) for i, rid in enumerate(req_ids) if i not in discard
        }

    def step(self, events=()) -> dict[str, bytes]:
        """One engine step; returns {output name: bytes}."""
        ev = set(events)
        r, ib = self.r, self.r.input_batch
        if decode_carry.ENABLED:
            decode_carry.begin_step(r)  # execute_model's hook
            if "skip" in ev:
                # A worker step that ran no _prepare_inputs on this runner.
                decode_carry.begin_step(r)
        join_rid = self._add(PROMPT - 5) if "join" in ev else None
        finished = set()
        if "leave" in ev:
            finished.add(self.leave(0))
        if "swap" in ev:
            self.swap(0, ib.num_reqs - 1)
        if "skew" in ev:
            self.computed[ib.req_ids[0]] += 1
        if "flush" in ev:
            r._pre_async_results = None
        n = ib.num_reqs
        req_ids = list(ib.req_ids)
        nsched, nd = {}, {}
        for i, rid in enumerate(req_ids):
            if rid == join_rid:
                nsched[rid], nd[rid] = 5, 0  # the prompt tail, no drafts
            elif "nonspec" in ev:
                nsched[rid], nd[rid] = 1, 0
            elif "partial" in ev and i == 0:
                nsched[rid], nd[rid] = 2, 1
            else:
                nsched[rid], nd[rid] = STRIDE, K
            ib.num_computed_tokens_cpu[i] = self.computed[rid]
        self._sync_tables(nsched)
        r._dp_target_bucket = max(r.num_tokens_paddings) if "pad" in ev else None
        so = NS(
            total_num_scheduled_tokens=sum(nsched.values()),
            num_scheduled_tokens=dict(nsched),
            scheduled_spec_decode_tokens={
                rid: [0] * nd[rid] for rid in req_ids if nd[rid]
            },
            scheduled_new_reqs=[join_rid] if join_rid is not None else [],
            finished_req_ids=finished,
            scheduled_cached_reqs=NS(resumed_req_ids=set()),
        )
        # [verify / decode][prefill tail]: a joining request is last.
        num_windowed = n - 1 if join_rid is not None else n
        captured = {}
        build = r._build_attention_metadata

        def capture_build(*args, **kwargs):
            out = build(*args, **kwargs)
            captured["metadata"] = _metadata_digest(out[0])
            return out

        r._build_attention_metadata = capture_build
        try:
            with Uploads(self.watched) as up:
                out = self.prepare(r, so, 0, 0, num_windowed)
        finally:
            del r._build_attention_metadata
        self.uploads.append(up.n)
        self.by.append(dict(up.by))
        dig = self._digest(out)
        dig.update(captured["metadata"])
        if self.after_prepare is not None:
            self.after_prepare(self, out, ev)
        r.__dict__.pop("_postfwd_fused_out", None)  # execute_model takes it
        # sample_tokens: roll back the previous results, then park this step's.
        rej = [int(self.rng.integers(0, nd[rid] + 1)) for rid in req_ids]
        self.consumed = (
            dict(self._results_rej) if r._pre_async_results is not None else {}
        )
        self.modify(r)
        discard = [n - 1] if "discard" in ev else []
        src_pos = list(range(n))
        if "remap" in ev:
            src_pos = [(i + 1) % n for i in range(n)]
        self._results(
            nd=[nd[rid] for rid in req_ids], rej=rej, discard=discard, src_pos=src_pos
        )
        for i, rid in enumerate(req_ids):
            self.computed[rid] += nsched[rid] - self.last_rej.get(rid, 0)
        self.last_rej = {rid: rej[i] for i, rid in enumerate(req_ids)}
        r._dp_target_bucket = None
        self.n += 1
        return dig

    def _digest(self, out) -> dict[str, bytes]:
        r = self.r
        (_md, logits, padded_num_reqs, num_reqs, end_index, cur, pre, spec, rm_ids, _p) = (
            out
        )
        ctx = r._attn_metadata_builder_ctx
        fused = r.__dict__.get("_postfwd_fused_out")
        d = {
            "ctx.seq_lens": _b(ctx.seq_lens),
            "ctx.query_start_loc": _b(ctx.query_start_loc),
            "ctx.request_distribution": _b(ctx.request_distribution),
            "ctx.mamba_state_indices": _b(ctx.mamba_state_indices),
            "ctx.mamba_request_distribution": _b(ctx.mamba_request_distribution),
            "ctx.mamba_prefill_ckpt_offsets": _b(ctx.mamba_prefill_ckpt_offsets),
            "ctx.unified_mamba_state_indices": _b(ctx.unified_mamba_state_indices),
            "positions": _b(r.position_ids),
            "logits_indices": _b(logits),
            "counts": _b(np.array([padded_num_reqs, num_reqs, end_index])),
            "cur_input_indices": _b(cur),
            "pre_next_tokens_indices": _b(pre),
            "request_major_input_ids": _b(rm_ids),
        }
        if spec is not None:
            for name in (
                "draft_token_ids",
                "draft_lengths",
                "draft_lengths_cpu",
                "target_logits_indices",
                "bonus_logits_indices",
                "final_logits_indices",
                "segment_ids",
                "group_indices",
                "deferred_draft_token_ids_cpu",
            ):
                d["spec." + name] = _b(getattr(spec, name))
        if fused is not None:
            d["fused"] = _b(np.array([fused[0]]))
            d["input_ids"] = _b(fused[1])
            d["draft_token_ids"] = _b(fused[2])
        else:
            d["raw_input_ids"] = _b(r.input_ids)
        return d


def _metadata_digest(per_layer: dict) -> dict[str, bytes]:
    """Every AttentionMetadata field of every layer (host-only copies
    excluded), taken when the walk returns (STEADY_METADATA_REUSE updates the
    objects in place on a later step)."""
    d = {}
    for layer in sorted(per_layer):
        md = per_layer[layer]
        assert isinstance(md, AttentionMetadata), (layer, type(md))
        for name in AttentionMetadata.__dataclass_fields__:
            if name in ("query_start_loc_cpu", "seq_lens_cpu"):
                continue
            d[f"md.{layer}.{name}"] = _b(getattr(md, name))
    return d


def run(
    kind: str,
    nreq: int,
    steps: int,
    *,
    seed: int,
    events: dict[int, tuple] | None = None,
    on_step=None,
    fast_token_substitution: bool = False,
):
    """Run one engine for `steps` steps; returns (digests, engine)."""
    events = events or {}
    eng = Engine(
        kind, nreq=nreq, seed=seed, fast_token_substitution=fast_token_substitution
    )
    digests = []
    for _ in range(steps):
        if on_step is not None:
            on_step(eng)
        digests.append(eng.step(events.get(eng.n, ())))
    return digests, eng


def digest_all(digests) -> str:
    h = hashlib.sha256()
    for d in digests:
        for k in sorted(d):
            h.update(k.encode())
            h.update(d[k])
    return h.hexdigest()


def first_difference(a, b):
    """(step, name) of the first differing output, or None."""
    if len(a) != len(b):
        return ("len", len(a), len(b))
    for i, (x, y) in enumerate(zip(a, b)):
        if x.keys() != y.keys():
            return (i, "keys", sorted(set(x) ^ set(y)))
        for k in sorted(x):
            if x[k] != y[k]:
                return (i, k)
    return None
