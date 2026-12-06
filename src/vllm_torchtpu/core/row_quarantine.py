# SPDX-License-Identifier: Apache-2.0
"""Row quarantine, stage 2: a request the decode megakernel quarantined is
ended alone with an error, and the engine serves on.

The kernel zeroes a request's non-finite rows and names it in a flag row
(runner/mk_tables.QuarFlags). Under stage 1 the worker's flags check raises
and the engine stops. Under stage 2 the check maps the row's bits, read under
the step's stamp, to request ids and the runner sets them on the step's
`ModelRunnerOutput` as the attribute `QUARANTINED` (runner/mk_engine.py,
runner/tpu_runner_async_output.py). The executor pickles the output whole, so
the attribute reaches the scheduler, where two wraps on the scheduler
instance end each named request:

- `schedule()` keeps, for each step in flight, the scheduled request ids and
  a reference to each one's block list in the KV cache manager. The list is
  extended in place while the request runs and is popped, not cleared, when
  its blocks are freed, so the reference still names every block of the step
  after an abort or a preemption has freed them.
- `update_from_output()`, before the stock method, for each named id not
  already handled for an earlier step: evicts from the prefix-cache table
  every block id of the step's reference and every block id the request holds
  now, then, if the request is known and not finished (running or preempted),
  finishes it with FINISHED_ERROR. The stock method then drops its tokens of
  the step. After it, each request the wrap finished gets one EngineCoreOutput
  with finish reason ERROR on its client's outputs (created where the client
  had none). A request already aborted gets the eviction alone.

The freed blocks go back to the free queue with no hash. A block taken from
the free queue for a new owner loses any hash it had when it is allocated
(BlockPool.get_new_blocks), and with form A on the kernel's key no read takes
a slot its owner has not written into arithmetic, so nothing the named
request wrote is read by another request.

Stage 2 runs only where every condition holds, decided in the engine core,
which holds the scheduler (`engine_refusal`): the wraps installed outermost,
an executor that pickles the whole output, a KV connector read not to export
blocks (none, or TPURaidenConnector as consumer), no offload tier, the flags
checked where the tokens are released, and the allocator's null block at
block 0. The engine core then tells the workers by one RPC
(`TPUWorker.mk_quar_stage2`); each adds its own conditions (form A on every
quarantine bucket's key, page 0 of every pool zero) and a worker that has not
been told, or refused, raises on a quarantine bit as in stage 1. Where any
rank refuses, every rank is told stage 1 and the wraps are taken off.
Switched by TPU_MK_QUAR_STAGE2 (off: nothing here is installed).
"""

from __future__ import annotations

import dataclasses
import json
from typing import Any

from vllm_torchtpu import mk_envs as envs
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

# The attribute of a step's ModelRunnerOutput holding the ids of the
# requests the step's flags check ended.
QUARANTINED = "tpu_quarantined_req_ids"
# The worker method the engine core's RPC calls (worker/tpu_worker.py).
STAGE2_RPC = "mk_quar_stage2"
# KV connectors read not to export a decode request's blocks, by (connector,
# role): the Raiden consumer's request_finished returns (False, None) for
# every status and its save is a no-op.
NON_EXPORTING = frozenset({("TPURaidenConnector", "kv_consumer")})


def set_quarantined(output: Any, ids: list[str]) -> None:
    """Sets the ids of the requests a step ended on its output, each once."""
    setattr(output, QUARANTINED, list(dict.fromkeys(ids)))


def quarantined(output: Any) -> list[str]:
    """The ids of the requests a step's output names as ended."""
    # (set only on the output of a step that ended a request)
    return list(getattr(output, QUARANTINED, None) or ())


@dataclasses.dataclass
class _Step:
    """A step in flight as `schedule()` returned it."""

    # The scheduler output, held so that its id is not reused while the
    # step is kept.
    output: Any
    # Each scheduled request's block lists (one a KV cache group), by
    # reference.
    blocks: dict[str, tuple[list, ...]]
    # Requests ended for an earlier step while this one was in flight.
    done: set[str] = dataclasses.field(default_factory=set)


class RowQuarantineWraps:
    """The two wraps on one engine core's scheduler instance."""

    def __init__(self, core: Any):
        self.core = core
        self.scheduler = core.scheduler
        self.steps: dict[int, _Step] = {}
        self.ended = 0
        self._schedule = self.scheduler.schedule
        self._update = self.scheduler.update_from_output
        # (the instance's own methods before the wraps, None where the class's)
        d = vars(self.scheduler)
        self._before = (d.get("schedule"), d.get("update_from_output"))
        self._wrapped = (self.schedule, self.update_from_output)
        self.scheduler.schedule, self.scheduler.update_from_output = self._wrapped

    def installed(self) -> bool:
        """Whether both wraps are the scheduler's outermost methods."""
        d = vars(self.scheduler)
        return (
            d.get("schedule") is self._wrapped[0]
            and d.get("update_from_output") is self._wrapped[1]
        )

    def uninstall(self) -> None:
        """Puts the scheduler's methods back where the wraps are outermost."""
        if self.installed():
            d = vars(self.scheduler)
            for name, before in zip(("schedule", "update_from_output"), self._before):
                if before is None:
                    del d[name]
                else:
                    d[name] = before
        self.steps = {}

    def schedule(self, *args, **kwargs):
        out = self._schedule(*args, **kwargs)
        reqs = out.num_scheduled_tokens
        if reqs:
            # A step's record is dropped when its result is applied. One whose
            # result never is would stay, so once the records hold 4 times the
            # steps that can be in flight, only those in the batch queue are
            # kept.
            if len(self.steps) >= 4 * self.core.batch_queue_size:
                queue = self.core.batch_queue or ()
                live = {id(entry[1]) for entry in queue}
                self.steps = {k: v for k, v in self.steps.items() if k in live}
            get = self.scheduler.kv_cache_manager.coordinator.get_blocks
            self.steps[id(out)] = _Step(out, {rid: get(rid) for rid in reqs})
        return out

    def update_from_output(self, scheduler_output, model_runner_output, *a, **kw):
        step = self.steps.pop(id(scheduler_output), None)
        ids = quarantined(model_runner_output)
        finished = self._end(scheduler_output, step, ids) if ids else []
        outputs = self._update(scheduler_output, model_runner_output, *a, **kw)
        if finished:
            from vllm.v1.engine import EngineCoreOutput, EngineCoreOutputs

            for req in finished:
                outputs.setdefault(
                    req.client_index, EngineCoreOutputs()
                ).outputs.append(
                    EngineCoreOutput(
                        request_id=req.request_id,
                        new_token_ids=[],
                        finish_reason=req.get_finished_reason(),
                        events=req.take_events(),
                        trace_headers=req.trace_headers,
                    )
                )
        return outputs

    def _end(self, scheduler_output: Any, step: _Step | None, ids: list[str]) -> list:
        """Evicts each named request's blocks and finishes it (module
        docstring); returns the requests finished. A named id the step did
        not schedule, or a step with no record, raises: the ids cannot be
        tied to the step's blocks."""
        from vllm.v1.request import RequestStatus

        sched = self.scheduler
        if step is None or step.output is not scheduler_output:
            raise RuntimeError(
                f"row quarantine stage 2: a step's output ends requests {ids} and "
                "no record of that step's blocks is held"
            )
        manager = sched.kv_cache_manager
        get = manager.coordinator.get_blocks
        finished: list = []
        for rid in dict.fromkeys(ids):
            if rid in step.done:
                continue
            if rid not in step.blocks:
                raise RuntimeError(
                    f"row quarantine stage 2: request {rid} is named by a step that "
                    "did not schedule it"
                )
            evict = {
                b.block_id
                for group in (*step.blocks[rid], *get(rid))
                for b in group
                if not b.is_null
            }
            manager.evict_blocks(evict)
            for later in self.steps.values():
                later.done.add(rid)
            req = sched.requests.get(rid)
            state = "gone" if req is None else req.status.name
            got = []
            if req is not None and not req.is_finished():
                got = sched.finish_requests([rid], RequestStatus.FINISHED_ERROR)
                finished += got
                self.ended += len(got)
            logger.warning(
                "MK_QUAR_FINISH %s",
                json.dumps(
                    {
                        "id": rid,
                        "status": state,
                        "evicted_blocks": len(evict),
                        "finished": bool(got),
                        "ended": self.ended,
                    }
                ),
            )
        return finished


def engine_refusal(core: Any, wraps: RowQuarantineWraps) -> str | None:
    """Why the engine core cannot run stage 2, None where it can (module
    docstring)."""
    from vllm.v1.executor.multiproc_executor import MultiprocExecutor
    from vllm.v1.executor.uniproc_executor import UniProcExecutor

    if not wraps.installed():
        return "the scheduler wraps are not its outermost methods"
    if not isinstance(core.model_executor, (MultiprocExecutor, UniProcExecutor)):
        return (
            f"the executor {type(core.model_executor).__name__} is not read to "
            "carry the step output's attributes"
        )
    cfg = core.vllm_config
    kv = cfg.kv_transfer_config
    if kv is not None:
        if (kv.kv_connector, kv.kv_role) not in NON_EXPORTING:
            return (
                f"the KV connector {kv.kv_connector} ({kv.kv_role}) is not read "
                "not to export blocks"
            )
        extra = kv.kv_connector_extra_config or {}
        offload = sorted(k for k in extra if "offload" in str(k).lower())
        if offload:
            return f"the KV connector's config names an offload tier: {offload}"
    if cfg.cache_config.kv_offloading_size:
        return f"an offload tier is configured ({cfg.cache_config.kv_offloading_size})"
    if not envs.TPU_MK_CUT_FLAGS_AT_RELEASE:
        return "TPU_MK_CUT_FLAGS_AT_RELEASE is off"
    null = core.scheduler.kv_cache_manager.block_pool.null_block
    if null.block_id != 0:
        return f"the null block is block {null.block_id}, not page 0"
    return None


def enable_stage2(core: Any) -> RowQuarantineWraps | None:
    """Installs the wraps, decides stage 2 for the engine core and tells the
    workers by one RPC (a second, to turn every rank off, only where a rank
    refused). Returns the wraps where stage 2 is on, else None with the wraps
    taken off."""
    wraps = RowQuarantineWraps(core)
    why = engine_refusal(core, wraps)
    results = core.model_executor.collective_rpc(STAGE2_RPC, args=(why is None, why))
    if why is None:
        off = [r for r in results if not r.get("on")]
        if off:
            why = "; ".join(f"rank {r.get('rank')}: {r.get('why')}" for r in off[:4])
            if len(off) > 4:
                why += f"; {len(off) - 4} more ranks"
            core.model_executor.collective_rpc(STAGE2_RPC, args=(False, why))
    if why is not None:
        wraps.uninstall()
        logger.warning(
            "TPU_MK_QUAR_STAGE2: row quarantine stage 1 (a quarantined row stops "
            "the engine): %s",
            why,
        )
        return None
    core._tpu_row_quarantine = wraps
    logger.warning(
        "TPU_MK_QUAR_STAGE2: row quarantine stage 2 on %d ranks: a quarantined "
        "request is ended with an error and the engine serves on",
        len(results),
    )
    return wraps


def patch_engine_core_row_quarantine() -> None:
    """Has every engine core decide stage 2 once its scheduler and workers
    exist, when TPU_MK_QUAR_STAGE2 is set. Installed in the engine-core
    process before the engine core is built, after the other patches that
    wrap the scheduler's methods; idempotent."""
    if not envs.TPU_MK_QUAR_STAGE2:
        return
    from vllm.v1.engine.core import EngineCore

    if getattr(EngineCore, "_tpu_row_quarantine_patch", False):
        return
    orig_init = EngineCore.__init__

    def __init__(self, *args, **kwargs):
        orig_init(self, *args, **kwargs)
        enable_stage2(self)

    EngineCore.__init__ = __init__
    EngineCore._tpu_row_quarantine_patch = True
