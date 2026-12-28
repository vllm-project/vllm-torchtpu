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
"""Install host-trace wrappers in the EngineCore and worker processes.

Both entry points read ``additional_config["host_trace"]`` from the
``VllmConfig`` the process already holds and return at once when it is
absent, so the default path installs nothing.

* ``install_engine_core(vllm_config, dp_rank)``: runs in the EngineCore
  process before ``EngineCore`` is built (``_run_engine_core_with_tpu_patches``).
  Wraps upstream ``EngineCore`` loop methods at class level and, after
  ``EngineCore.__init__``, the scheduler / executor / connector instance
  methods. pid ``<L>-sched``.
* ``install_worker(vllm_config, rank)``: runs in each worker process
  (``TPUWorker.__init__``). Ranks outside ``ranks`` install nothing. Wraps
  runner, async-output, drafter and KV connector worker methods at class
  level. pid ``<L>-r<rank>``.

Span names are ``<L>.<suffix>`` (L = P/D/E); see HTRACE notes for the list.
"""

from __future__ import annotations

import contextlib
import functools
import json
import logging
from typing import Any

from vllm_torchtpu.tracing import host_trace as ht

logger = logging.getLogger("vllm." + __name__)


def _kv_config_text(vllm_config: Any) -> str:
    kv = getattr(vllm_config, "kv_transfer_config", None)
    if kv is None:
        return ""
    try:
        return json.dumps(
            {
                "c": getattr(kv, "kv_connector", None),
                "x": getattr(kv, "kv_connector_extra_config", None),
            },
            default=str,
        )
    except Exception:
        return str(kv)


def _make_tracer(vllm_config: Any, cfg: ht.HostTraceConfig, who: str, main_tid: str):
    label = cfg.label or ht.role_label(vllm_config)
    tracer = ht.HostTracer(cfg, pid=f"{label}-{who}", main_tid=main_tid)
    tracer.label = label
    ht.set_tracer(tracer)
    return tracer


def _log_installed(tracer: ht.HostTracer, where: str, names: list[str]) -> None:
    cfg = tracer.cfg
    logger.info(
        "host_trace on (%s pid=%s): %d hooks, window=%s, delay=%.0fs, "
        "min_dur=%dus, requests=%s: %s",
        where,
        tracer.pid,
        len(names),
        "whole-run" if cfg.whole_run else f"{cfg.on_s:g}s/{cfg.period_s:g}s",
        cfg.delay_s,
        cfg.min_dur_us,
        cfg.requests,
        ",".join(names),
    )


# ---------------------------------------------------------------------------
# Name helpers (cheap; only called inside active windows)
# ---------------------------------------------------------------------------


def _sched_bucket(so: Any) -> str | None:
    try:
        reqs = len(so.num_scheduled_tokens)
        toks = so.total_num_scheduled_tokens
    except AttributeError:
        return None
    if not toks:
        return "empty"
    return f"b{ht.pow2(reqs)}.t{ht.pow2(toks)}"


def _runner_bucket(self: Any, so: Any, *args: Any, **kwargs: Any) -> str | None:
    return _sched_bucket(so)


def _is_running(request: Any, *args: Any, **kwargs: Any) -> bool:
    status = getattr(request, "status", None)
    return getattr(status, "name", None) == "RUNNING"


def _intake_bucket(self: Any, request: Any, *args: Any, **kwargs: Any) -> str | None:
    ids = getattr(request, "prompt_token_ids", None)
    return f"t{ht.pow2(len(ids))}" if ids else None


# ---------------------------------------------------------------------------
# EngineCore process
# ---------------------------------------------------------------------------


class _EngineState:
    """Request lifecycle and scheduler counters on the EngineCore thread."""

    MAX_TRACKED = 8192

    def __init__(self, tracer: ht.HostTracer) -> None:
        self.t = tracer
        self.req_mode = tracer.cfg.requests
        self.stats = ht.RateLimiter(tracer.cfg.stats_hz)
        self.tags: dict[str, str] = {}
        self.await_tok1: set[str] = set()
        self.req_name = tracer.name("req")
        self.sched_name = tracer.name("sched")

    def _req_on(self) -> bool:
        if self.req_mode == "always":
            return self.t.started()
        if self.req_mode == "window":
            return self.t.active()
        return False

    def _tag(self, req_id: str) -> str:
        tag = self.tags.get(req_id)
        if tag is None:
            tag = ht.req_tag(req_id)
        return tag

    def req_event(self, event: str, req_id: str) -> None:
        self.t.instant(f"{self.req_name}.{event}.{self._tag(req_id)}", "req")

    # Hooks ------------------------------------------------------------------
    def on_add(self, request: Any) -> None:
        if not self._req_on():
            return
        rid = request.request_id
        ext = getattr(request, "external_req_id", None) or rid
        if len(self.tags) > self.MAX_TRACKED:
            self.tags.clear()
        self.tags[rid] = ht.req_tag(ext)
        self.req_event("arrive", rid)

    def on_schedule(self, sched: Any, so: Any) -> None:
        if self._req_on():
            for new in getattr(so, "scheduled_new_reqs", ()) or ():
                rid = new.req_id
                self.req_event("sched", rid)
                if len(self.await_tok1) > self.MAX_TRACKED:
                    self.await_tok1.clear()
                self.await_tok1.add(rid)
            for rid in getattr(so, "finished_req_ids", ()) or ():
                self.req_event("fin", rid)
                self.await_tok1.discard(rid)
                self.tags.pop(rid, None)
        if self.stats.ready(self.t.now_us()) and self.t.active():
            self.emit_counts(sched)

    def emit_counts(self, sched: Any) -> None:
        try:
            running = len(sched.running)
            waiting = getattr(sched, "waiting", ())
            held = getattr(sched, "kv_holding_waiting", ())
            remote = 0
            for q in (waiting, held):
                for r in q:
                    st = getattr(r, "status", None)
                    if st is not None and st.name == "WAITING_FOR_REMOTE_KVS":
                        remote += 1
            name = (
                f"{self.sched_name}.r{running}_w{len(waiting)}_h{len(held)}_k{remote}"
            )
        except Exception:
            return
        self.t.instant(name, "stats")

    def on_update(self, model_output: Any, outputs: Any) -> None:
        if not self._req_on():
            return
        kvo = getattr(model_output, "kv_connector_output", None)
        if kvo is not None:
            for rid in getattr(kvo, "finished_sending", None) or ():
                self.req_event("kvsent", rid)
            for rid in getattr(kvo, "finished_recving", None) or ():
                self.req_event("kvrecv", rid)
        if not self.await_tok1 or not outputs:
            return
        try:
            groups = outputs.values()
        except AttributeError:
            return
        for eco in groups:
            for o in getattr(eco, "outputs", ()) or ():
                rid = o.request_id
                if rid in self.await_tok1 and getattr(o, "new_token_ids", None):
                    self.await_tok1.discard(rid)
                    self.req_event("tok1", rid)

    def on_kv_alloc(self, request: Any, num_external_tokens: int) -> None:
        if num_external_tokens and self._req_on():
            self.req_event("kvreq", request.request_id)

    def on_kv_finished(self, request: Any) -> None:
        if self._req_on():
            self.req_event("kvhold", request.request_id)


def _time_future(fut: Any, name: str, tracer: ht.HostTracer) -> Any:
    """Make ``fut.result()`` emit a wait span when it actually blocks."""
    orig = getattr(fut, "result", None)
    done = getattr(fut, "done", None)
    if orig is None or done is None:
        return fut

    @functools.wraps(orig)
    def result(*args, **kwargs):
        if done() or not tracer.active():
            return orig(*args, **kwargs)
        ts = tracer.now_us()
        try:
            return orig(*args, **kwargs)
        finally:
            tracer.span_end(name, ts, "loop")

    with contextlib.suppress(AttributeError):
        fut.result = result
    return fut


def _wrap_dispatch(executor: Any, attr: str, suffix: str, tracer, names) -> None:
    if tracer.cfg.excluded(suffix):
        return
    fn = getattr(executor, attr, None)
    if fn is None:
        return
    disp = tracer.name(f"{suffix}.disp")
    wait = tracer.name(f"{suffix}.wait")

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        if not tracer.active():
            return fn(*args, **kwargs)
        ts = tracer.now_us()
        out = fn(*args, **kwargs)
        tracer.span_end(disp, ts, "loop")
        return _time_future(out, wait, tracer)

    setattr(executor, attr, wrapper)
    names.append(suffix)


def _instrument_engine_instance(core: Any, tracer: ht.HostTracer, state, cfg_text):
    names: list[str] = []
    sched = getattr(core, "scheduler", None)
    if sched is not None:
        orig_schedule = sched.schedule
        sched_name = tracer.name("sched")
        sched_on = not tracer.cfg.excluded("sched")

        @functools.wraps(orig_schedule)
        def schedule(*args, **kwargs):
            active = sched_on and tracer.active()
            ts = tracer.now_us() if active else 0
            so = orig_schedule(*args, **kwargs)
            try:
                if active:
                    # Bucket in the name: b<pow2 reqs>.t<pow2 tokens>.
                    b = _sched_bucket(so)
                    tracer.span_end(
                        f"{sched_name}.{b}" if b else sched_name, ts, "loop"
                    )
                state.on_schedule(sched, so)
            except Exception:
                logger.debug("host_trace schedule hook failed", exc_info=True)
            return so

        sched.schedule = schedule
        names.append("sched")

        ht.wrap_attr(sched, "update_from_output", "update", names, tid="loop")
        traced_update = sched.update_from_output

        @functools.wraps(traced_update)
        def update_from_output(scheduler_output, model_output, *a, **k):
            out = traced_update(scheduler_output, model_output, *a, **k)
            try:
                state.on_update(model_output, out)
            except Exception:
                logger.debug("host_trace update hook failed", exc_info=True)
            return out

        sched.update_from_output = update_from_output

        orig_add = sched.add_request

        @functools.wraps(orig_add)
        def add_request(request, *a, **k):
            try:
                state.on_add(request)
            except Exception:
                logger.debug("host_trace add hook failed", exc_info=True)
            return orig_add(request, *a, **k)

        sched.add_request = add_request
        ht.wrap_attr(sched, "get_grammar_bitmask", "grammar", names, tid="loop")

        # Admission inside schedule(): the prefix-cache lookup and the
        # allocation of a new request's blocks (running requests' per-step
        # allocations are skipped).
        kvm = getattr(sched, "kv_cache_manager", None)
        if kvm is not None:
            ht.wrap_attr(kvm, "get_computed_blocks", "kvm.hit", names, tid="loop")
            ht.wrap_attr(
                kvm,
                "allocate_slots",
                "kvm.alloc",
                names,
                tid="loop",
                skip_fn=_is_running,
            )
        conn = getattr(sched, "connector", None)
        if conn is not None:
            ht.wrap_attr(conn, "build_connector_meta", "kv.meta", names, tid="loop")
            ht.wrap_attr(conn, "update_connector_output", "kv.upd", names, tid="loop")
            ht.wrap_attr(
                conn, "get_num_new_matched_tokens", "kv.match", names, tid="loop"
            )
            ht.wrap_attr(
                conn, "update_state_after_alloc", "kv.alloc", names, tid="loop"
            )
            orig_alloc = getattr(conn, "update_state_after_alloc", None)
            if orig_alloc is not None:

                @functools.wraps(orig_alloc)
                def update_state_after_alloc(request, blocks, num_ext, *a, **k):
                    with contextlib.suppress(Exception):
                        state.on_kv_alloc(request, num_ext)
                    return orig_alloc(request, blocks, num_ext, *a, **k)

                conn.update_state_after_alloc = update_state_after_alloc
            orig_fin = getattr(conn, "request_finished", None)
            if orig_fin is not None:

                @functools.wraps(orig_fin)
                def request_finished(request, *a, **k):
                    out = orig_fin(request, *a, **k)
                    try:
                        # (delay_free, params): P holds blocks for a KV send.
                        if isinstance(out, tuple) and out and out[0]:
                            state.on_kv_finished(request)
                    except Exception:
                        logger.debug("host_trace kvhold hook failed", exc_info=True)
                    return out

                conn.request_finished = request_finished
    # Block hashes of the whole prompt at intake (input thread); running
    # requests' per-step calls (new full blocks, on the busy loop) are skipped.
    ht.wrap_attr(
        core, "request_block_hasher", "hash", names, tid="input", skip_fn=_is_running
    )
    executor = getattr(core, "model_executor", None)
    if executor is not None:
        _wrap_dispatch(executor, "execute_model", "exec", tracer, names)
        _wrap_dispatch(executor, "sample_tokens", "sample", tracer, names)
        ht.wrap_attr(executor, "take_draft_token_ids", "takedraft", names, tid="loop")
    _wrap_offload_scheduler(cfg_text, tracer, names)
    return names


def _wrap_offload_scheduler(cfg_text: str, tracer, names: list[str]) -> None:
    """Class-level wraps of the KV connector scheduler halves in use."""
    if "TPURaidenOffloadingConnector" in cfg_text:
        try:
            from vllm_torchtpu.offload import raiden_connector as rc
        except Exception:
            rc = None
        if rc is not None:
            cls = rc.TPURaidenOffloadingScheduler
            ht.wrap_attr(cls, "build_connector_meta", "off.meta", names, tid="loop")
            ht.wrap_attr(cls, "update_connector_output", "off.upd", names, tid="loop")
            # The parts of off.meta: the write-back pass (free-queue window
            # scan, store-ahead lookups), the base class's jobs, staging.
            for attr, suffix in (
                ("_write_back_output_blocks", "off.wb"),
                ("_wb_window_blocks", "off.wb.window"),
                ("_wb_store_ahead", "off.wb.ahead"),
                ("_wb_build_partial", "off.wb.jobs"),
                ("_build_staged_meta", "off.staged"),
            ):
                ht.wrap_attr(cls, attr, suffix, names, tid="loop")
            _wrap_defer(cls, tracer, names)
    if "TPURaidenConnector" in cfg_text:
        try:
            from vllm_torchtpu.distributed.kv_transfer import tpu_connector as tc
        except Exception:
            tc = None
        if tc is not None:
            cls = tc.TPURaidenConnectorScheduler
            ht.wrap_attr(cls, "build_connector_meta", "pd.meta", names, tid="loop")
            ht.wrap_attr(cls, "update_connector_output", "pd.upd", names, tid="loop")


def _wrap_defer(cls: type, tracer: ht.HostTracer, names: list[str]) -> None:
    """Rate-limited instant whenever the write-back policy defers a load."""
    fn = cls.__dict__.get("_wb_defer_load")
    if fn is None or tracer.cfg.excluded("off.defer"):
        return
    limiter = ht.RateLimiter(10.0)
    name = tracer.name("off.defer")

    @functools.wraps(fn)
    def _wb_defer_load(self, *args, **kwargs):
        out = fn(self, *args, **kwargs)
        if out and tracer.active() and limiter.ready(tracer.now_us()):
            tracer.instant(name, "loop")
        return out

    cls._wb_defer_load = _wb_defer_load
    names.append("off.defer")


def _patch_engine_core_class(tracer: ht.HostTracer, state, cfg_text) -> list[str]:
    from vllm.v1.engine.core import EngineCore

    names: list[str] = []
    if getattr(EngineCore, "_host_trace_patched", False):
        return names
    ht.wrap_attr(EngineCore, "step", "step", names, tid="loop")
    ht.wrap_attr(EngineCore, "step_with_batch_queue", "stepbq", names, tid="loop")
    ht.wrap_attr(EngineCore, "post_step", "post", names, tid="loop")
    ht.wrap_attr(EngineCore, "_process_aborts_queue", "aborts", names, tid="loop")
    # The input thread decodes each request (one msgpack call over the whole
    # prompt) and prepares it (block hashes, prompt compaction), holding the
    # GIL the busy loop needs. `intake` is bucketed by prompt tokens. The
    # wrap is class-wide, so `decode` also counts this process's other
    # msgpack decodes (utility and coordinator messages), also on tid `input`.
    from vllm.v1.serial_utils import MsgpackDecoder

    ht.wrap_attr(MsgpackDecoder, "decode", "decode", names, tid="input")
    ht.wrap_attr(
        EngineCore,
        "preprocess_add_request",
        "intake",
        names,
        tid="input",
        name_fn=_intake_bucket,
    )
    # Inside `intake`: the int32 conversion of TPU_COMPACT_NEW_REQ_TOKENS (the
    # block hashes are `hash`, wrapped per engine instance).
    from vllm_torchtpu import envs
    from vllm_torchtpu.core import compact_prompt_tokens

    if envs.TPU_COMPACT_NEW_REQ_TOKENS:
        ht.wrap_attr(compact_prompt_tokens, "to_compact", "compact", names, tid="input")

    orig_input = getattr(EngineCore, "_process_input_queue", None)
    if orig_input is not None and not tracer.cfg.excluded("idle"):
        idle = tracer.name("idle")
        inp = tracer.name("input")

        @functools.wraps(orig_input)
        def _process_input_queue(self, *args, **kwargs):
            if not tracer.active():
                return orig_input(self, *args, **kwargs)
            try:
                had_work = self.has_work()
            except Exception:
                had_work = True
            ts = tracer.now_us()
            try:
                return orig_input(self, *args, **kwargs)
            finally:
                # Blocked for work -> idle; else time spent taking requests.
                tracer.span_end(inp if had_work else idle, ts, "loop")

        EngineCore._process_input_queue = _process_input_queue
        names.append("idle")

    orig_init = EngineCore.__init__

    @functools.wraps(orig_init)
    def __init__(self, *args, **kwargs):
        orig_init(self, *args, **kwargs)
        try:
            inst = _instrument_engine_instance(self, tracer, state, cfg_text)
            _log_installed(tracer, "engine-core instance", inst)
        except Exception:
            logger.warning("host_trace: engine instance hooks failed", exc_info=True)

    EngineCore.__init__ = __init__
    EngineCore._host_trace_patched = True
    return names


def install_engine_core(vllm_config: Any, dp_rank: int = 0) -> bool:
    """EngineCore-process entry point; no-op unless host_trace is set."""
    cfg = ht.parse_config(getattr(vllm_config, "additional_config", None))
    if cfg is None or not cfg.engine:
        return False
    dp = getattr(getattr(vllm_config, "parallel_config", None), "data_parallel_size", 1)
    who = "sched" if (dp or 1) <= 1 else f"sched{dp_rank}"
    tracer = _make_tracer(vllm_config, cfg, who, main_tid="loop")
    state = _EngineState(tracer)
    names = _patch_engine_core_class(tracer, state, _kv_config_text(vllm_config))
    if cfg.gc:
        install_gc_spans(tracer)
        names.append("gc")
    _log_installed(tracer, "engine-core", names)
    return True


def install_gc_spans(tracer: ht.HostTracer) -> Any:
    """One span per garbage collection, named ``<label>.gc.g<generation>``."""
    import gc

    start = [0, False]

    def callback(phase: str, info: dict) -> None:
        if phase == "start":
            start[1] = tracer.active()
            start[0] = tracer.now_us() if start[1] else 0
        elif start[1]:
            tracer.span_end(
                tracer.name(f"gc.g{info.get('generation', 0)}"), start[0], "gc"
            )

    gc.callbacks.append(callback)
    return callback


# ---------------------------------------------------------------------------
# Worker process
# ---------------------------------------------------------------------------


class _StageSpan:
    """Wraps a RunnerStageTiming context manager with a host span."""

    __slots__ = ("_cm", "_name", "_t", "_ts")

    def __init__(self, cm: Any, name: str, t: ht.HostTracer) -> None:
        self._cm = cm
        self._name = name
        self._t = t
        self._ts = 0

    def __enter__(self):
        self._ts = self._t.now_us()
        return self._cm.__enter__()

    def __exit__(self, *exc):
        try:
            return self._cm.__exit__(*exc)
        finally:
            self._t.span_end(self._name, self._ts)


def _wrap_stage_timing(tracer: ht.HostTracer, names: list[str]) -> None:
    from vllm_torchtpu.runner.stage_timing import RunnerStageTiming

    if tracer.cfg.excluded("st."):
        return
    cache: dict[str, str] = {}
    for attr in ("stage", "host_stage"):
        orig = getattr(RunnerStageTiming, attr, None)
        if orig is None or getattr(orig, "_host_trace_wrapped", False):
            continue

        def make(orig=orig):
            @functools.wraps(orig)
            def wrapper(self, stage, *args, **kwargs):
                cm = orig(self, stage, *args, **kwargs)
                if not tracer.active():
                    return cm
                name = cache.get(stage)
                if name is None:
                    name = cache[stage] = tracer.name(f"st.{ht.sanitize(stage)}")
                return _StageSpan(cm, name, tracer)

            wrapper._host_trace_wrapped = True
            return wrapper

        setattr(RunnerStageTiming, attr, make())
    names.append("st.*")


def _copy_done(self: Any, *args: Any, **kwargs: Any) -> bool:
    return bool(getattr(self, "completed", False))


def install_worker(vllm_config: Any, rank: int) -> bool:
    """Worker-process entry point; no-op unless host_trace is set and this
    rank is selected."""
    cfg = ht.parse_config(getattr(vllm_config, "additional_config", None))
    if cfg is None or not cfg.rank_enabled(rank):
        return False
    if ht.get_tracer() is not None:
        return True
    tracer = _make_tracer(vllm_config, cfg, f"r{rank}", main_tid="main")
    names: list[str] = []
    w = functools.partial(ht.wrap_attr, installed=names)

    from vllm_torchtpu.runner import tpu_runner_async_output as ao
    from vllm_torchtpu.runner.tpu_runner import TPUModelRunner as R

    # Step structure.
    w(R, "execute_model", "exec", name_fn=_runner_bucket)
    w(R, "_update_states", "upd")
    w(R, "_prepare_inputs", "prep")
    w(R, "_wait_input_staging_fence", "h2dwait")
    w(R, "forward_model", "fwd")
    w(R, "sample_tokens", "sample")
    w(R, "_modify_prev_results", "prevres")
    w(R, "take_draft_token_ids", "takedraft")
    # Spec decode verify.
    w(R, "_sample_synthetic_verify", "verify.syn")
    w(R, "_plan_synthetic_verify", "verify.synacc")
    w(R, "_sample_spec_verify_chunk", "verify.chunk")
    w(R, "_sample_real_verify_keyed", "verify.keyed")
    # KV connector points in the runner.
    w(R, "maybe_setup_kv_connector", "kv.setup")
    w(R, "maybe_wait_for_kv_save", "kv.savewait")
    w(R, "get_finished_kv_transfers", "kv.finished")
    w(R, "kv_connector_no_forward", "kv.nofwd")
    # Device waits and output.
    w(ao.AsyncTPUCopyState, "wait", "d2hwait", skip_fn=_copy_done)
    w(ao.AsyncTPUModelRunnerOutput, "get_output", "getout")
    w(ao.TokenCopyHandoff, "wait", "handoffwait")
    _wrap_stage_timing(tracer, names)
    # Drafter (dspark / dflash).
    try:
        from vllm_torchtpu.spec_decode.dflash import DFlashProposer as F

        w(F, "propose", "draft")
        w(F, "_update_context_kv", "draft.ctxkv")
        w(F, "_dflash_forward_and_sample", "draft.fwd")
        w(F, "_dflash_folded_forward_and_sample", "draft.ffwd")
        w(F, "prepare_prefill_handoff", "draft.handoff")
        from vllm_torchtpu.spec_decode.dspark import DSparkProposer as S

        # DSpark overrides the block forward (Markov sampling in-graph).
        if "_dflash_forward_and_sample" in S.__dict__:
            w(S, "_dflash_forward_and_sample", "draft.fwd")
        w(S, "take_draft_probs", "draft.probs")
    except Exception:
        logger.debug("host_trace: no dflash drafter", exc_info=True)
    # KV connectors in use.
    cfg_text = _kv_config_text(vllm_config)
    if "TPURaidenConnector" in cfg_text:
        from vllm_torchtpu.distributed.kv_transfer import tpu_connector as tc

        K = tc.TPURaidenConnectorWorker
        w(K, "process_send_load", "pd.sendload")
        w(K, "_register_stage3_request_blocks", "pd.register")
        w(K, "_enqueue_and_drain_stage3_packed_sends", "pd.sendq")
        w(K, "_drain_stage3_packed_slot", "pd.drainslot")
        w(K, "_drain_stage3_packed_pending_loads", "pd.drainload")
        w(K, "_submit_stage3_loads", "pd.submit")
        w(K, "_execute_stage3_submit", "pd.exsubmit")
        w(K, "_apply_stage3_submit_outcome", "pd.outcome")
        w(K, "get_finished", "pd.getfin")
        w(K, "_poll_finished", "pd.poll")
        w(K, "_wait_for_recving", "pd.recvwait")
    if "TPURaidenOffloadingConnector" in cfg_text:
        from vllm_torchtpu.offload import raiden_connector as rc

        OC = rc.TPURaidenOffloadingConnector
        w(OC, "start_load_kv", "off.load")
        w(OC, "_run_staging", "off.staging")
        w(OC, "wait_for_save", "off.savewait")
        w(OC, "get_finished", "off.getfin")
        w(OC, "get_transfer_results", "off.xfer")
    if cfg.gc:
        install_gc_spans(tracer)
        names.append("gc")
    _log_installed(tracer, "worker", names)
    return True
